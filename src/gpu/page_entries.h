#pragma once

#include <string.h>

#include "common/types.h"

// The GPU page tables' entries (gpu/page_tables.h) and how many of them map each tile of video memory.
//
// Title GPU address space is covered by segments of 4 GiB (less a page) starting every 2 GiB, so every
// page lies in the segment starting in its granule, and all but a granule's last page in the one before
// too; either may map it. (Less a page: graphics debuggers track reserved resources of fewer than 2^32
// bytes only, and capture larger ones whole.) A tile
// belongs to what backs the pages mapping it: a frame of physical memory, which can show at several
// addresses, or a page of other graphics memory. Its count is how many entries map it, through any
// address and either segment; a tile whose last entry goes is noted, so that its owner gives it up once
// nothing maps it again before it looks (frames move between addresses within one batch of mapping
// changes). Entries only change through page_entries_set, which keeps the counts exact. Not thread
// safe: the page tables lock.

#define PT_SEGMENT_SHIFT 31 // segments start every 2 GiB
#define PT_SEGMENT_SIZE  (GiB(4) - KiB(64))
#define PT_PAGE_SHIFT    16 // pages of 64 KiB (MEM_PAGE_SHIFT)
#define PT_PAGE_SIZE     (1ull << PT_PAGE_SHIFT)
#define PT_SEGMENT_PAGES ((u32)(PT_SEGMENT_SIZE >> PT_PAGE_SHIFT))
#define PT_MAX_SEGMENTS  512 // a graphics address space of 1 TiB
#define PT_NO_TILE       0xFFFFFFFFu

// A segment page's entry: 0 until routed, or PREFER_WINDOW when an unrouted page has a hint to prefer a
// coherent GPU window on first GPU translation (no tile allocated and no window opened yet), then the
// tile + 1, or EMPTY where the title maps nothing, or WINDOW where windows over title memory serve the GPU.
// STALE: the title changed what is mapped there; resolved again before the GPU next runs title work. The top
// bit caches that what backs the page is writable (for EMPTY and STALE: that the views there write it), or
// that views writing the page are served as it is (the title made it GPU read-only: they read it).
// PARTIAL_WRITE marks a writable tile whose GPU write views cover only a subset of its 4 KiB host sub-pages,
// so subsequent GPU writes check whether they widen the unit's write sub-page mask.
// PARTIAL_READ marks a tile kept current only for the 4 KiB sub-pages bounded views of it reach (its unit's
// reach, see page_tables.cpp): the rest of the tile is stale, so only a bounded access within the reach is
// served as it is; anything else widens the reach first.
// ROUTE_PIN marks pages an unbounded non-owned consumer baked a desktop address for (raw 64-bit GPU
// pointers via gpu_page_tables_route, or allocator-less fallbacks): they have no explicit lifetime and
// stay armed (EMPTY/STALE) across unmap/remap cycles. Pages reached only by descriptor views, command
// allocator recordings, or buffer resources carry lifetime-scoped view_refs pins and clear to 0 once
// unpinned.
#define PT_ENTRY_PREFER_WINDOW 0x0FFFFFFCu
#define PT_ENTRY_WINDOW        0x0FFFFFFDu
#define PT_ENTRY_EMPTY         0x0FFFFFFEu
#define PT_ENTRY_STALE         0x0FFFFFFFu
#define PT_ENTRY_VALUE         0x0FFFFFFFu // tile + 1 (tiles are far fewer than 2^28) or one of the above
#define PT_ENTRY_PARTIAL_READ  0x10000000u
#define PT_ENTRY_ROUTE_PIN     0x20000000u
#define PT_ENTRY_PARTIAL_WRITE 0x40000000u
#define PT_ENTRY_WRITABLE      0x80000000u
// A page whose placeholder frame has no system memory yet, served as zeros through its unmapped segment
// page (no tile): distinct from EMPTY, which nothing has decided on, so a flush finds the exact pages it
// must promote once the frame gains memory or a tile (see page_tables.cpp deferred zeros).
#define PT_ENTRY_LOGICAL_ZERO  (PT_ENTRY_EMPTY | PT_ENTRY_PARTIAL_WRITE)

// A removed device signals UINT64_MAX; that is not proof the readback ran.
inline bool pt_readback_ready(u64 submission, u64 completed) {
    return submission && completed != UINT64_MAX && completed >= submission;
}

// Only sub-pages reachable by GPU writes can differ. An unknown write extent means the whole tile.
inline bool pt_copyback_complete(bool writers_done, u16 merged, u16 writable, u64 submission, u64 completed) {
    const u16 required = writable ? writable : 0xFFFFu;
    return writers_done && (merged & required) == required && pt_readback_ready(submission, completed);
}

// Giving a taken page back to the CPU (gpu/page_tables.cpp on_taken): the tile's contents must be
// established first - the work that may write it is proven done, the title's page still has a host view,
// and the readback copy of the tile was submitted and completed (a removed device signals UINT64_MAX, which
// is not completion). Anything less keeps ownership with the GPU: no byte is merged into title memory and
// the page stays taken. Being safe to hand back is not the same as being current: pt_copyback_complete also
// needs the merge to cover every sub-page GPU writes, and only that marks a unit HOST_CURRENT.
inline bool pt_handoff_allowed(bool writers_done, bool host_present, u64 submission, u64 completed) {
    return writers_done && host_present && pt_readback_ready(submission, completed);
}

// Giving a page back to the CPU doesn't by itself establish that its contents are current.
inline bool pt_tile_gpu_newer(bool taken, bool writable, bool host_current) {
    return taken || (writable && !host_current);
}

// Whether an entry maps a tile.
inline bool pt_entry_mapped(u32 entry) {
    u32 value = entry & PT_ENTRY_VALUE;
    return entry && value < PT_ENTRY_PREFER_WINDOW;
}

// The tile an entry maps, or PT_NO_TILE.
inline u32 pt_entry_tile(u32 entry) {
    return pt_entry_mapped(entry) ? (entry & PT_ENTRY_VALUE) - 1 : PT_NO_TILE;
}

// Whether the address directory may publish the tile an entry maps: programs reach a page through the
// directory at any offset, so a tile kept current only for part of the page (PARTIAL_READ) isn't.
inline bool pt_entry_publishable(u32 entry) {
    return pt_entry_mapped(entry) && !(entry & PT_ENTRY_PARTIAL_READ);
}

// Whether a route-pinned translation over this page needs no marking: the bit is set, or a window
// serves the page (windows follow mappings themselves, and the bit is preserved across demotion).
inline bool pt_entry_route_satisfied(u32 entry) {
    u32 value = entry & PT_ENTRY_VALUE;
    return (entry & PT_ENTRY_ROUTE_PIN) || value == PT_ENTRY_WINDOW || value == PT_ENTRY_PREFER_WINDOW;
}

struct PageEntries {
    u32* segments[PT_MAX_SEGMENTS]; // per segment, its pages' entries (nullptr until it exists)
    u32* refs;                      // per tile: the entries mapping it; the top bit: in `unmapped`
    u32 tiles;
    u32 logical_zero; // entries that are PT_ENTRY_LOGICAL_ZERO right now (live count, not a list length)
    u32* unmapped; // tiles whose last entry went since they were last looked at
    u32 unmapped_count;
    u32 unmapped_capacity;
};

bool page_entries_init(PageEntries* e, u32 tiles);
void page_entries_free(PageEntries* e);

// Gives segment `index` its entries, all 0. False if out of memory.
bool page_entries_add_segment(PageEntries* e, u32 index);

inline u32 page_entry(const PageEntries* e, u32 index, u32 page) {
    return e->segments[index][page];
}

// Sets the entry of `page` in segment `index` (which exists), counting the tiles the old and the new
// entry map. Returns the old entry.
u32 page_entries_set(PageEntries* e, u32 index, u32 page, u32 entry);

// How many entries map `tile`.
u32 page_entries_refs(const PageEntries* e, u32 tile);

// Takes the next tile noted when its last entry went, if nothing maps it now (tiles mapped again since
// are passed over). A tile is noted again the next time its count drops to 0.
bool page_entries_next_unmapped(PageEntries* e, u32* tile);

// Calls `visit` for every page of [base, base + size) in every existing segment reaching it, each
// (segment, page) once.
typedef void (*PageEntryVisitor)(void* context, u32 index, u32 page);
void page_entries_visit(PageEntries* e, u64 base, u64 size, PageEntryVisitor visit, void* context);

// Changed-dword uploads: a page whose tile GPU work may be writing gets only the dwords the CPU changed,
// found by comparing title memory with a copy of what the tile was last known to hold (gpu/page_tables.cpp).
#define PT_PAGE_DWORDS   ((u32)(PT_PAGE_SIZE / 4))
#define PT_PAGE_MAX_RUNS (PT_PAGE_DWORDS / 2) // changed and unchanged dwords alternating

// Dwords [first, first + count) of a page.
struct PageRun {
    u32 first;
    u32 count;
};

// Finds the runs of dwords in which `now` differs from `before` (pages of PT_PAGE_DWORDS), in order, into
// `runs` (room for PT_PAGE_MAX_RUNS); returns how many. Runs are exact: an unchanged dword between two
// changed ones splits them, since the tile may hold a newer value there.
u32 page_diff(const u32* now, const u32* before, PageRun* runs);

// Like page_diff, restricted to the 4 KiB host sub-pages whose bit is set in `mask_4k` (bit h = bytes
// [h * 4096, (h + 1) * 4096)). Adjacent runs across contiguous selected sub-pages are coalesced. Selected
// sub-pages also set in `whole_4k` are runs whole, whatever `before` holds there (it doesn't know them).
u32 page_diff_masked(const u32* now, const u32* before, u16 mask_4k, PageRun* runs, u16 whole_4k = 0);

// Hierarchical 3-level view-pin counters per 4 GiB segment:
//   l0: per 64 KiB page (PT_SEGMENT_PAGES = 65535 entries)
//   l1: per 1 MiB chunk (16 pages, 4096 entries)
//   l2: per 16 MiB super-chunk (256 pages, 256 entries)
// Exact per-page coverage with at most 92 atomic updates for any span up to 512 MiB.
#define PT_VIEW_REF_L1_SHIFT 4
#define PT_VIEW_REF_L1_PAGES (1u << PT_VIEW_REF_L1_SHIFT)
#define PT_VIEW_REF_L1_COUNT ((PT_SEGMENT_PAGES + PT_VIEW_REF_L1_PAGES - 1) >> PT_VIEW_REF_L1_SHIFT)
#define PT_VIEW_REF_L2_SHIFT 8
#define PT_VIEW_REF_L2_PAGES (1u << PT_VIEW_REF_L2_SHIFT)
#define PT_VIEW_REF_L2_COUNT ((PT_SEGMENT_PAGES + PT_VIEW_REF_L2_PAGES - 1) >> PT_VIEW_REF_L2_SHIFT)

// Decomposes inclusive page range [first, last] (last < PT_SEGMENT_PAGES) into exact non-overlapping
// aligned blocks across l0/l1/l2, invoking `fn(level, index)` for each block.
template <typename Fn> inline void pt_view_ref_walk(u32 first, u32 last, Fn&& fn) {
    u32 p = first;
    while (p <= last) {
        u32 rem = last - p + 1;
        if ((p & (PT_VIEW_REF_L2_PAGES - 1)) == 0 && rem >= PT_VIEW_REF_L2_PAGES) {
            fn(2u, p >> PT_VIEW_REF_L2_SHIFT);
            p += PT_VIEW_REF_L2_PAGES;
        } else if ((p & (PT_VIEW_REF_L1_PAGES - 1)) == 0 && rem >= PT_VIEW_REF_L1_PAGES) {
            fn(1u, p >> PT_VIEW_REF_L1_SHIFT);
            p += PT_VIEW_REF_L1_PAGES;
        } else {
            fn(0u, p);
            p += 1;
        }
    }
}

// Whether two valid single-segment title ranges cover the exact same inclusive 64 KiB page span.
inline bool pt_same_page_span(u64 base_a, u64 bytes_a, u64 base_b, u64 bytes_b) {
    if (!base_a || !bytes_a || !base_b || !bytes_b)
        return false;
    u64 seg_a = base_a >> PT_SEGMENT_SHIFT;
    u64 seg_b = base_b >> PT_SEGMENT_SHIFT;
    if (seg_a != seg_b || seg_a >= PT_MAX_SEGMENTS)
        return false;
    u64 seg_base = seg_a << PT_SEGMENT_SHIFT;
    if (base_a + bytes_a < base_a || base_a + bytes_a > seg_base + PT_SEGMENT_SIZE)
        return false;
    if (base_b + bytes_b < base_b || base_b + bytes_b > seg_base + PT_SEGMENT_SIZE)
        return false;
    u32 first_a = (u32)((base_a - seg_base) >> PT_PAGE_SHIFT);
    u32 last_a = (u32)((base_a + bytes_a - 1 - seg_base) >> PT_PAGE_SHIFT);
    u32 first_b = (u32)((base_b - seg_base) >> PT_PAGE_SHIFT);
    u32 last_b = (u32)((base_b + bytes_b - 1 - seg_base) >> PT_PAGE_SHIFT);
    return first_a == first_b && last_a == last_b;
}

// A single-segment page-aligned title span pinned via view_refs (exact unpin span match required for the
// hierarchical l0/l1/l2 refcount tree: never merge or split stored spans).
struct PtPinSpan {
    u64 base;  // page-aligned title VA
    u64 bytes; // page-aligned non-zero byte span inside segment (base >> PT_SEGMENT_SHIFT)
};

#define PT_PIN_HASH_BUCKETS 32u
#define PT_PIN_HASH_WAYS    4u
#define PT_PIN_HASH_SLOTS   (PT_PIN_HASH_BUCKETS * PT_PIN_HASH_WAYS)

// Whether `outer` covers every 64 KiB page of [address, address + size) in the same page-table segment.
inline bool pt_pin_span_contains(const PtPinSpan& outer, u64 address, u64 size) {
    u64 need = size ? size : 1;
    if (!outer.bytes || address + need < address)
        return false;
    u64 page_base = address & ~(PT_PAGE_SIZE - 1);
    u64 end_raw = address + need;
    if (end_raw > ~0ull - (PT_PAGE_SIZE - 1))
        return false;
    u64 page_end = (end_raw + PT_PAGE_SIZE - 1) & ~(PT_PAGE_SIZE - 1);
    if ((outer.base >> PT_SEGMENT_SHIFT) != (page_base >> PT_SEGMENT_SHIFT))
        return false;
    return outer.base <= page_base && page_end <= outer.base + outer.bytes;
}

inline u32 pt_pin_hash_bucket(u64 page_base) {
    return (u32)(((page_base >> PT_PAGE_SHIFT) * 0x9E3779B97F4A7C15ull) >> 59) & (PT_PIN_HASH_BUCKETS - 1);
}

inline bool pt_pin_cache_contains(const PtPinSpan* spans, u32 count, const u32 hash[PT_PIN_HASH_SLOTS],
                                  u64 address, u64 size) {
    if (!count)
        return false;
    u64 page_base = address & ~(PT_PAGE_SIZE - 1);
    u32 base_slot = pt_pin_hash_bucket(page_base) * PT_PIN_HASH_WAYS;
    for (u32 w = 0; w < PT_PIN_HASH_WAYS; w++) {
        u32 idx = hash[base_slot + w];
        if (idx && idx <= count && pt_pin_span_contains(spans[idx - 1], address, size))
            return true;
    }
    return false;
}

inline void pt_pin_cache_insert(u32 hash[PT_PIN_HASH_SLOTS], u64 page_base, u32 one_based_idx) {
    u32 base_slot = pt_pin_hash_bucket(page_base) * PT_PIN_HASH_WAYS;
    for (u32 w = 0; w < PT_PIN_HASH_WAYS; w++) {
        if (hash[base_slot + w] == one_based_idx)
            return;
    }
    for (u32 w = PT_PIN_HASH_WAYS - 1; w > 0; w--)
        hash[base_slot + w] = hash[base_slot + w - 1];
    hash[base_slot] = one_based_idx;
}

inline void pt_pin_cache_insert_span(u32 hash[PT_PIN_HASH_SLOTS], u64 page_base, u64 page_bytes,
                                     u32 one_based_idx) {
    u64 pages = (page_bytes + PT_PAGE_SIZE - 1) >> PT_PAGE_SHIFT;
    if (pages > 128u)
        pages = 128u;
    for (u64 p = 0; p < pages; p++)
        pt_pin_cache_insert(hash, page_base + (p << PT_PAGE_SHIFT), one_based_idx);
}

// Canonicalizes a valid single-segment range [address, address + bytes) to its inclusive
// 64 KiB page-aligned span [pbase, pbase + pbytes). False if invalid or crossing a segment.
inline bool pt_canonical_span(u64 address, u64 bytes, u64* pbase_out, u64* pbytes_out) {
    if (!address || !bytes)
        return false;
    u64 seg = address >> PT_SEGMENT_SHIFT;
    if (seg >= PT_MAX_SEGMENTS)
        return false;
    u64 seg_base = seg << PT_SEGMENT_SHIFT;
    if (address + bytes < address || address + bytes > seg_base + PT_SEGMENT_SIZE)
        return false;
    u64 pbase = address & ~(PT_PAGE_SIZE - 1);
    u64 end_raw = address + bytes;
    if (end_raw > ~0ull - (PT_PAGE_SIZE - 1))
        return false;
    u64 pend = (end_raw + PT_PAGE_SIZE - 1) & ~(PT_PAGE_SIZE - 1);
    *pbase_out = pbase;
    *pbytes_out = pend - pbase;
    return true;
}

// 16-bit mask of 4 KiB host sub-pages of the 64 KiB page at `page_va` overlapped by [req_va,
// req_va + req_size). `req_size == 0` means the caller doesn't know the byte span (e.g. stale
// re-resolve) -> full 64 KiB mask.
inline u16 pt_subpage_mask_4k(u64 page_va, u64 req_va, u64 req_size) {
    if (!req_size)
        return 0xFFFFu;
    u64 lo = req_va > page_va ? req_va - page_va : 0;
    u64 req_end = req_va + req_size;
    u64 page_end = page_va + PT_PAGE_SIZE;
    u64 hi = req_end < page_end ? req_end - page_va : PT_PAGE_SIZE;
    if (hi <= lo)
        return 0;
    u32 h0 = (u32)(lo >> 12);
    u32 h1 = (u32)((hi - 1) >> 12);
    u32 bits = h1 - h0 + 1;
    return bits >= 16 ? 0xFFFFu : (u16)(((1u << bits) - 1u) << h0);
}

// The next run of set bits of a 4 KiB sub-page mask at or after sub-page `*at`: its first sub-page and
// length, with `*at` moved past it. False once no set bit is left. Iterates a mask's runs in order:
//   for (u32 at = 0, start, count; pt_mask_next_run(mask, &at, &start, &count);) ...
inline bool pt_mask_next_run(u16 mask, u32* at, u32* start, u32* count) {
    u32 hp = *at;
    while (hp < 16 && !(mask & (1u << hp)))
        hp++;
    if (hp >= 16) {
        *at = 16;
        return false;
    }
    *start = hp;
    while (hp < 16 && (mask & (1u << hp)))
        hp++;
    *count = hp - *start;
    *at = hp;
    return true;
}

// The mask of `count` sub-pages from sub-page `start` (a run, as pt_mask_next_run gives it).
inline u16 pt_mask_run_bits(u32 start, u32 count) {
    return count >= 16 ? 0xFFFFu : (u16)(((1u << count) - 1u) << start);
}

// How many sub-pages a mask holds.
inline u32 pt_mask_parts(u16 mask) {
    u32 v = mask;
    v = v - ((v >> 1) & 0x5555u);
    v = (v & 0x3333u) + ((v >> 2) & 0x3333u);
    v = (v + (v >> 4)) & 0x0F0Fu;
    return (v + (v >> 8)) & 0x1Fu;
}

// Write watches laid out over a mask of sub-pages: a watch per run of the mask, cut where `splits` says so
// (bit i, 1..15: a watch starts at sub-page i even where sub-page i - 1 is in the mask too). PT_WATCH_COARSE
// cuts nowhere, a watch per run; PT_WATCH_FINE everywhere, a watch per sub-page. A unit found with
// PT_FINE_MANY_PARTS sub-pages written at once is watched coarse, and one in PT_WATCH_RELEARN flushes that
// find a joined layout written starts over from fine (see Watch layouts in gpu/page_tables.cpp).
#define PT_FINE_MANY_PARTS 8
#define PT_WATCH_RELEARN   32
#define PT_WATCH_COARSE    ((u16)0)
#define PT_WATCH_FINE      ((u16)0xFFFEu)

// The next watch at or after sub-page `*at` as a run, as pt_mask_next_run.
inline bool pt_watch_next(u16 layout, u16 splits, u32* at, u32* start, u32* count) {
    if (!pt_mask_next_run(layout, at, start, count))
        return false;
    for (u32 i = *start + 1; i < *start + *count; i++) {
        if (splits & (1u << i)) {
            *count = i - *start;
            *at = i;
            break;
        }
    }
    return true;
}

// Whether the run of `count` sub-pages from `start` is one watch of a layout (see pt_watch_next).
inline bool pt_watch_in_layout(u16 layout, u16 splits, u32 start, u32 count) {
    u16 bits = pt_mask_run_bits(start, count);
    if ((layout & bits) != bits || (splits & bits & ~(1u << start)))
        return false;
    bool before = start > 0 && (layout & (1u << (start - 1))) && !(splits & (1u << start));
    bool after = start + count < 16 && (layout & (1u << (start + count))) && !(splits & (1u << (start + count)));
    return !before && !after;
}

// The splits a layout goes on with once a flush found `dirty` written (the sub-pages of the watches that
// ended): sub-pages written together share a watch from then on, so the next such write costs one fault,
// not one each. `relearn` starts over from fine instead, so a layout joined for a pattern of writes that
// has passed doesn't keep sending sub-pages nothing wrote.
inline u16 pt_watch_learn(u16 splits, u16 dirty, bool relearn) {
    if (relearn)
        return PT_WATCH_FINE;
    if (pt_mask_parts(dirty) >= PT_FINE_MANY_PARTS)
        return PT_WATCH_COARSE; // rewritten wholesale
    return (u16)(splits & ~(dirty & (dirty << 1)));
}

// Stack-local per-pass pin batch for descriptor mirroring: defers and coalesces view_refs unpins,
// transfers pending unpins directly to matching acquires with zero atomics, and pre-acquires a small
// credit batch on repeat hits to the same single-page span. Entries always match exact page-aligned
// (base, bytes) spans so the hierarchical l0/l1/l2 refcount tree stays exact.
#define PT_PIN_BATCH_SLOTS  64u
#define PT_PIN_BATCH_HASH   128u
#define PT_PIN_BULK_ACQUIRE 16u
#define PT_PIN_CREDIT_MAX   4096u
static_assert(PT_PIN_BATCH_SLOTS < 256u && (PT_PIN_BATCH_HASH & (PT_PIN_BATCH_HASH - 1)) == 0 &&
                  PT_PIN_BATCH_HASH >= PT_PIN_BATCH_SLOTS * 2,
              "PtPinBatch hash table must be power-of-two with <= 50% load factor");

struct PtPinBatchEntry {
    u64 base;
    u64 bytes;
    u32 credits; // live view_refs pins currently owned by this batch for (base, bytes)
};

struct PtPinBatch {
    PtPinBatchEntry entries[PT_PIN_BATCH_SLOTS];
    u8 hash[PT_PIN_BATCH_HASH]; // 1-based entry index (0: empty), cleared lazily on first insert
    u32 count;
    u32 evict;
    bool hash_ready;
};

inline void pt_pin_batch_init(PtPinBatch* b) {
    b->count = 0;
    b->evict = 0;
    b->hash_ready = false;
}

inline u32 pt_pin_batch_hash_idx(u64 pbase, u64 pbytes) {
    u64 h = ((pbase >> PT_PAGE_SHIFT) ^ ((pbytes >> PT_PAGE_SHIFT) * 0x517cc1b727220a95ull)) *
            0x9E3779B97F4A7C15ull;
    return (u32)(h >> 57) & (PT_PIN_BATCH_HASH - 1);
}

inline void pt_pin_batch_hash_insert(PtPinBatch* b, u64 pbase, u64 pbytes, u32 slot) {
    if (!b->hash_ready) {
        memset(b->hash, 0, sizeof(b->hash));
        b->hash_ready = true;
    }
    u32 h = pt_pin_batch_hash_idx(pbase, pbytes);
    while (b->hash[h] != 0)
        h = (h + 1) & (PT_PIN_BATCH_HASH - 1);
    b->hash[h] = (u8)(slot + 1);
}

inline void pt_pin_batch_hash_erase(PtPinBatch* b, u64 pbase, u64 pbytes, u32 slot) {
    if (!b->hash_ready)
        return;
    u8 target = (u8)(slot + 1);
    u32 h = pt_pin_batch_hash_idx(pbase, pbytes);
    while (b->hash[h] != target) {
        if (b->hash[h] == 0)
            return;
        h = (h + 1) & (PT_PIN_BATCH_HASH - 1);
    }
    u32 hole = h;
    u32 cur = (hole + 1) & (PT_PIN_BATCH_HASH - 1);
    while (b->hash[cur] != 0) {
        u32 idx = (u32)b->hash[cur] - 1;
        u32 ideal = pt_pin_batch_hash_idx(b->entries[idx].base, b->entries[idx].bytes);
        if (((cur - ideal) & (PT_PIN_BATCH_HASH - 1)) >= ((cur - hole) & (PT_PIN_BATCH_HASH - 1))) {
            b->hash[hole] = b->hash[cur];
            hole = cur;
        }
        cur = (cur + 1) & (PT_PIN_BATCH_HASH - 1);
    }
    b->hash[hole] = 0;
}

inline u32 pt_pin_batch_find(const PtPinBatch* b, u64 pbase, u64 pbytes) {
    if (!b->count || !b->hash_ready)
        return PT_PIN_BATCH_SLOTS;
    u32 h = pt_pin_batch_hash_idx(pbase, pbytes);
    while (b->hash[h] != 0) {
        u32 idx = (u32)b->hash[h] - 1;
        if (b->entries[idx].base == pbase && b->entries[idx].bytes == pbytes)
            return idx;
        h = (h + 1) & (PT_PIN_BATCH_HASH - 1);
    }
    return PT_PIN_BATCH_SLOTS;
}

inline bool pt_pin_batch_take_credit(PtPinBatch* b, u32 idx) {
    if (idx >= b->count || b->entries[idx].credits == 0)
        return false;
    b->entries[idx].credits--;
    return true;
}

template <typename UnpinFn> inline void pt_pin_batch_flush(PtPinBatch* b, UnpinFn&& unpin) {
    for (u32 i = 0; i < b->count; i++) {
        if (b->entries[i].credits)
            unpin(b->entries[i].base, b->entries[i].bytes, b->entries[i].credits);
    }
    b->count = 0;
    b->evict = 0;
    b->hash_ready = false;
}

template <typename UnpinFn>
inline void pt_pin_batch_release(PtPinBatch* b, u64 pbase, u64 pbytes, UnpinFn&& unpin) {
    u32 idx = pt_pin_batch_find(b, pbase, pbytes);
    if (idx < PT_PIN_BATCH_SLOTS) {
        PtPinBatchEntry& e = b->entries[idx];
        if (e.credits < PT_PIN_CREDIT_MAX) {
            e.credits++;
        } else {
            u32 n = e.credits + 1;
            e.credits = 0;
            unpin(pbase, pbytes, n);
        }
        return;
    }
    u32 slot = PT_PIN_BATCH_SLOTS;
    if (b->count < PT_PIN_BATCH_SLOTS) {
        slot = b->count++;
    } else {
        for (u32 i = 0; i < PT_PIN_BATCH_SLOTS; i++) {
            if (b->entries[i].credits == 0) {
                slot = i;
                break;
            }
        }
        if (slot == PT_PIN_BATCH_SLOTS) {
            slot = b->evict++ & (PT_PIN_BATCH_SLOTS - 1);
            if (b->entries[slot].credits)
                unpin(b->entries[slot].base, b->entries[slot].bytes, b->entries[slot].credits);
        }
        pt_pin_batch_hash_erase(b, b->entries[slot].base, b->entries[slot].bytes, slot);
    }
    b->entries[slot] = {pbase, pbytes, 1};
    pt_pin_batch_hash_insert(b, pbase, pbytes, slot);
}

template <typename UnpinFn>
inline void pt_pin_batch_note_acquired(PtPinBatch* b, u64 pbase, u64 pbytes, u32 extra_credits,
                                       UnpinFn&& unpin) {
    u32 idx = pt_pin_batch_find(b, pbase, pbytes);
    if (idx < PT_PIN_BATCH_SLOTS) {
        PtPinBatchEntry& e = b->entries[idx];
        if (extra_credits) {
            u64 total = (u64)e.credits + extra_credits;
            if (total <= PT_PIN_CREDIT_MAX) {
                e.credits = (u32)total;
            } else {
                u32 flush_n = (u32)(total - PT_PIN_CREDIT_MAX);
                e.credits = PT_PIN_CREDIT_MAX;
                unpin(pbase, pbytes, flush_n);
            }
        }
        return;
    }
    if (!extra_credits && pbytes != PT_PAGE_SIZE)
        return;
    u32 slot = PT_PIN_BATCH_SLOTS;
    if (b->count < PT_PIN_BATCH_SLOTS) {
        slot = b->count++;
    } else {
        for (u32 i = 0; i < PT_PIN_BATCH_SLOTS; i++) {
            if (b->entries[i].credits == 0) {
                slot = i;
                break;
            }
        }
        if (slot == PT_PIN_BATCH_SLOTS) {
            if (!extra_credits)
                return;
            slot = b->evict++ & (PT_PIN_BATCH_SLOTS - 1);
            if (b->entries[slot].credits)
                unpin(b->entries[slot].base, b->entries[slot].bytes, b->entries[slot].credits);
        }
        pt_pin_batch_hash_erase(b, b->entries[slot].base, b->entries[slot].bytes, slot);
    }
    if (extra_credits > PT_PIN_CREDIT_MAX) {
        unpin(pbase, pbytes, extra_credits - PT_PIN_CREDIT_MAX);
        extra_credits = PT_PIN_CREDIT_MAX;
    }
    b->entries[slot] = {pbase, pbytes, extra_credits};
    pt_pin_batch_hash_insert(b, pbase, pbytes, slot);
}

// Whether pending unmapped-tile returns need flush_locked() now (either the in-flight readback
// batch completed or no batch is in flight and the oldest return's retire point is reached).
inline bool pt_returns_actionable(u32 return_count, u64 return_submission, u64 completed, bool ready) {
    if (!return_count)
        return false;
    if (return_submission)
        return completed >= return_submission;
    return ready;
}

// Whether flush() must leave its shared-lock fast path and take g_pt.lock exclusively.
// When `flush_watches` is false (later segments within one submission or backlog drain), concurrent
// watch-end reports in g_pt_watch_inbox don't trigger a flush on their own: any taken page given
// back by on_taken(), translation, remap, device write, or directory update sets `work_pending`.
inline bool pt_flush_needed(bool flush_watches, bool watches_pending, bool work_pending, bool report_due) {
    return work_pending || report_due || (flush_watches && watches_pending);
}

struct PtAliasInfo {
    u64 va;
    bool gpu_accessible;
    bool untracked;
    bool window_overlaps;
    u32 entry0; // page_entry in segment (va >> PT_SEGMENT_SHIFT), or 0
    u32 entry1; // page_entry in overlapping segment ((va >> PT_SEGMENT_SHIFT) - 1), or 0
};

// Returns the unique GPU virtual address mapping `tile` when a physical frame has one active GPU
// mapping (even if also mapped in CPU-only ranges or unrouted GPU pools), or 0 when eager promotion
// would be unsafe (no mapped GPU alias, 2+ mapped GPU aliases, any GPU alias untracked, or any other
// GPU alias routed/windowed).
inline u64 pt_eager_gpu_va(u32 tile, const PtAliasInfo* aliases, u32 count) {
    if (tile == PT_NO_TILE || !aliases || !count)
        return 0;
    u64 mapped_va = 0;
    for (u32 i = 0; i < count; i++) {
        const PtAliasInfo& a = aliases[i];
        if (!a.gpu_accessible)
            continue;
        if (a.untracked)
            return 0;
        u32 t0 = pt_entry_tile(a.entry0);
        u32 t1 = pt_entry_tile(a.entry1);
        bool other_entry0 = a.entry0 != 0 && t0 != tile;
        bool other_entry1 = a.entry1 != 0 && t1 != tile;
        if (other_entry0 || other_entry1)
            return 0;
        if (t0 == tile || t1 == tile) {
            if (mapped_va && mapped_va != a.va)
                return 0;
            mapped_va = a.va;
        } else if (a.window_overlaps) {
            return 0;
        }
    }
    return mapped_va;
}
