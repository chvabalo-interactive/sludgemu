#pragma once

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
#define PT_ENTRY_PREFER_WINDOW 0x3FFFFFFCu
#define PT_ENTRY_WINDOW        0x3FFFFFFDu
#define PT_ENTRY_EMPTY         0x3FFFFFFEu
#define PT_ENTRY_STALE         0x3FFFFFFFu
#define PT_ENTRY_VALUE         0x3FFFFFFFu
#define PT_ENTRY_PARTIAL_WRITE 0x40000000u
#define PT_ENTRY_WRITABLE      0x80000000u

// Whether an entry maps a tile.
inline bool pt_entry_mapped(u32 entry) {
    u32 value = entry & PT_ENTRY_VALUE;
    return entry && value < PT_ENTRY_PREFER_WINDOW;
}

// The tile an entry maps, or PT_NO_TILE.
inline u32 pt_entry_tile(u32 entry) {
    return pt_entry_mapped(entry) ? (entry & PT_ENTRY_VALUE) - 1 : PT_NO_TILE;
}

struct PageEntries {
    u32* segments[PT_MAX_SEGMENTS]; // per segment, its pages' entries (nullptr until it exists)
    u32* refs;                      // per tile: the entries mapping it; the top bit: in `unmapped`
    u32 tiles;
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
// [h * 4096, (h + 1) * 4096)). Adjacent runs across contiguous selected sub-pages are coalesced.
u32 page_diff_masked(const u32* now, const u32* before, u16 mask_4k, PageRun* runs);
