#include "gpu/page_entries.h"

#include <immintrin.h>
#include <intrin.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"

#define REFS_NOTED 0x80000000u // the tile is in `unmapped`
#define REFS_COUNT 0x7FFFFFFFu

bool page_entries_init(PageEntries* e, u32 tiles) {
    memset(e, 0, sizeof(*e));
    e->refs = (u32*)calloc(tiles ? tiles : 1, sizeof(u32));
    e->tiles = tiles;
    return e->refs != nullptr;
}

void page_entries_free(PageEntries* e) {
    for (u32 i = 0; i < PT_MAX_SEGMENTS; i++)
        free(e->segments[i]);
    free(e->refs);
    free(e->unmapped);
    memset(e, 0, sizeof(*e));
}

bool page_entries_add_segment(PageEntries* e, u32 index) {
    if (e->segments[index])
        return true;
    e->segments[index] = (u32*)calloc(PT_SEGMENT_PAGES, sizeof(u32));
    return e->segments[index] != nullptr;
}

static void note_unmapped(PageEntries* e, u32 tile) {
    if (e->refs[tile] & REFS_NOTED)
        return;
    if (e->unmapped_count == e->unmapped_capacity) {
        u32 capacity = e->unmapped_capacity ? e->unmapped_capacity * 2 : 256;
        u32* grown = (u32*)realloc(e->unmapped, capacity * sizeof(u32));
        if (!grown)
            FATAL("out of memory for GPU page tables");
        e->unmapped = grown;
        e->unmapped_capacity = capacity;
    }
    e->unmapped[e->unmapped_count++] = tile;
    e->refs[tile] |= REFS_NOTED;
}

u32 page_entries_set(PageEntries* e, u32 index, u32 page, u32 entry) {
    u32* at = &e->segments[index][page];
    u32 old = *at;
    *at = entry;
    // Every entry change goes through here, so this is the exact number of pages served as zeros now,
    // not the length of the deferred list (which holds duplicates and pages already promoted).
    if ((old & (PT_ENTRY_VALUE | PT_ENTRY_PARTIAL_WRITE)) == PT_ENTRY_LOGICAL_ZERO)
        e->logical_zero--;
    if ((entry & (PT_ENTRY_VALUE | PT_ENTRY_PARTIAL_WRITE)) == PT_ENTRY_LOGICAL_ZERO)
        e->logical_zero++;
    u32 old_tile = pt_entry_tile(old), tile = pt_entry_tile(entry);
    if (old_tile == tile)
        return old; // the same tile (only writability changed), or none either way
    // Counted up first: a tile moving between two of its own entries never looks unmapped.
    if (tile != PT_NO_TILE && tile < e->tiles)
        e->refs[tile]++;
    if (old_tile != PT_NO_TILE && old_tile < e->tiles && (e->refs[old_tile] & REFS_COUNT) &&
        !(--e->refs[old_tile] & REFS_COUNT))
        note_unmapped(e, old_tile);
    return old;
}

u32 page_entries_refs(const PageEntries* e, u32 tile) {
    return tile < e->tiles ? e->refs[tile] & REFS_COUNT : 0;
}

bool page_entries_next_unmapped(PageEntries* e, u32* tile) {
    while (e->unmapped_count) {
        u32 t = e->unmapped[--e->unmapped_count];
        e->refs[t] &= ~REFS_NOTED;
        if (!(e->refs[t] & REFS_COUNT)) {
            *tile = t;
            return true;
        }
    }
    return false;
}

void page_entries_visit(PageEntries* e, u64 base, u64 size, PageEntryVisitor visit, void* context) {
    if (!size)
        return;
    u64 end = base + size < base ? ~0ull : base + size;
    u64 first = base >> PT_SEGMENT_SHIFT;
    first = first ? first - 1 : 0; // the segment before reaches into the first granule
    u64 last = (end - 1) >> PT_SEGMENT_SHIFT;
    last = last < PT_MAX_SEGMENTS ? last : PT_MAX_SEGMENTS - 1;
    for (u64 index = first; index <= last; index++) {
        if (!e->segments[index])
            continue;
        u64 segment_base = index << PT_SEGMENT_SHIFT;
        u64 lo = base > segment_base ? base : segment_base;
        u64 hi = end < segment_base + PT_SEGMENT_SIZE ? end : segment_base + PT_SEGMENT_SIZE;
        for (u64 va = ALIGN_DOWN(lo, PT_PAGE_SIZE); va < hi; va += PT_PAGE_SIZE)
            visit(context, (u32)index, (u32)((va - segment_base) >> PT_PAGE_SHIFT));
    }
}

static bool detect_pe_avx2() {
    int info[4] = {};
    __cpuid(info, 0);
    if (info[0] < 7)
        return false;
    __cpuid(info, 1);
    if ((info[2] & ((1 << 27) | (1 << 28))) != ((1 << 27) | (1 << 28)))
        return false;
    if ((_xgetbv(0) & 0x6ull) != 0x6ull)
        return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
}

static bool g_pe_avx2 = detect_pe_avx2();

static inline u32 diff_range_scalar(const u32* now, const u32* before, u32 i, u32 end, PageRun* runs, u32 n) {
    while (i < end) {
        while (i + 2 <= end && now[i] == before[i] && now[i + 1] == before[i + 1])
            i += 2;
        while (i < end && now[i] == before[i])
            i++;
        if (i == end)
            break;
        u32 first = i;
        while (i < end && now[i] != before[i])
            i++;
        if (n && runs[n - 1].first + runs[n - 1].count == first)
            runs[n - 1].count += i - first;
        else
            runs[n++] = {first, i - first};
    }
    return n;
}

// AVX2 dword-exact diff over [start, end) where (end - start) is a multiple of 8 (all 4K/64K spans).
static inline u32 diff_range_avx2(const u32* now, const u32* before, u32 start, u32 end, PageRun* runs,
                                  u32 n) {
    u32 i = start;
    bool in_run = false;
    u32 run_first = 0;
    for (; i + 8 <= end; i += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(now + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(before + i));
        __m256i eq = _mm256_cmpeq_epi32(a, b);
        u32 diff_mask = (~(u32)_mm256_movemask_ps(_mm256_castsi256_ps(eq))) & 0xFFu;
        if (!diff_mask) {
            if (in_run) {
                if (n && runs[n - 1].first + runs[n - 1].count == run_first)
                    runs[n - 1].count += i - run_first;
                else
                    runs[n++] = {run_first, i - run_first};
                in_run = false;
            }
            continue;
        }
        if (diff_mask == 0xFFu) {
            if (!in_run) {
                run_first = i;
                in_run = true;
            }
            continue;
        }
        u32 pos = 0;
        while (pos < 8) {
            if (in_run) {
                // Advance while contiguous differing bits continue from `pos`.
                u32 tail = (diff_mask >> pos);
                if (tail & 1u) {
                    u32 eq_tail = (~tail) | (1u << (8u - pos));
                    unsigned long len = 0;
                    _BitScanForward(&len, eq_tail);
                    pos += len;
                    if (pos == 8)
                        break;
                }
                u32 run_end = i + pos;
                if (n && runs[n - 1].first + runs[n - 1].count == run_first)
                    runs[n - 1].count += run_end - run_first;
                else
                    runs[n++] = {run_first, run_end - run_first};
                in_run = false;
            } else {
                u32 tail = diff_mask >> pos;
                if (!tail)
                    break;
                unsigned long off = 0;
                _BitScanForward(&off, tail);
                pos += off;
                run_first = i + pos;
                in_run = true;
            }
        }
    }
    if (in_run) {
        if (n && runs[n - 1].first + runs[n - 1].count == run_first)
            runs[n - 1].count += i - run_first;
        else
            runs[n++] = {run_first, i - run_first};
    }
    return i < end ? diff_range_scalar(now, before, i, end, runs, n) : n;
}

u32 page_diff(const u32* now, const u32* before, PageRun* runs) {
    if (g_pe_avx2)
        return diff_range_avx2(now, before, 0, PT_PAGE_DWORDS, runs, 0);
    return diff_range_scalar(now, before, 0, PT_PAGE_DWORDS, runs, 0);
}

u32 page_diff_masked(const u32* now, const u32* before, u16 mask_4k, PageRun* runs, u16 whole_4k) {
    whole_4k &= mask_4k;
    if (mask_4k == 0xFFFFu && !whole_4k)
        return page_diff(now, before, runs);
    u32 n = 0;
    const u32 dwords_per_4k = 4096 / 4;
    for (u32 hp = 0; hp < 16; hp++) {
        if (!(mask_4k & (1u << hp)))
            continue;
        u32 i = hp * dwords_per_4k;
        u32 end = i + dwords_per_4k;
        if (whole_4k & (1u << hp)) {
            if (n && runs[n - 1].first + runs[n - 1].count == i)
                runs[n - 1].count += dwords_per_4k;
            else
                runs[n++] = {i, dwords_per_4k};
            continue;
        }
        n = g_pe_avx2 ? diff_range_avx2(now, before, i, end, runs, n)
                      : diff_range_scalar(now, before, i, end, runs, n);
    }
    return n;
}
