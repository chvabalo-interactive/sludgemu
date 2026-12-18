#include "gpu/page_entries.h"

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

u32 page_diff(const u32* now, const u32* before, PageRun* runs) {
    u32 n = 0;
    u32 i = 0;
    while (i < PT_PAGE_DWORDS) {
        // Pages mostly match: pairs of dwords compared at once until one differs.
        while (i + 2 <= PT_PAGE_DWORDS && now[i] == before[i] && now[i + 1] == before[i + 1])
            i += 2;
        while (i < PT_PAGE_DWORDS && now[i] == before[i])
            i++;
        if (i == PT_PAGE_DWORDS)
            break;
        u32 first = i;
        while (i < PT_PAGE_DWORDS && now[i] != before[i])
            i++;
        runs[n++] = {first, i - first};
    }
    return n;
}

u32 page_diff_masked(const u32* now, const u32* before, u16 mask_4k, PageRun* runs) {
    if (mask_4k == 0xFFFFu)
        return page_diff(now, before, runs);
    u32 n = 0;
    const u32 dwords_per_4k = 4096 / 4;
    for (u32 hp = 0; hp < 16; hp++) {
        if (!(mask_4k & (1u << hp)))
            continue;
        u32 i = hp * dwords_per_4k;
        u32 end = i + dwords_per_4k;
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
    }
    return n;
}
