#include "gpu/page_tables.h"
#include "gpu/pix_events.h"

#include <bit>
#include <immintrin.h>
#include <intrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "common/thread_slot.h"
#include "core/memory.h"
#include "gpu/address_directory.h"
#include "gpu/eager_units.h"
#include "gpu/shader_programs.h"
#include "gpu/gpu_ring.h"
#include "gpu/gpu_window.h"
#include "gpu/list_pool.h"
#include "gpu/page_entries.h"
#include "gpu/page_origins.h"
#include "gpu/page_write.h"
#include "gpu/pt_watch_map.h"
#include "gpu/tile_pool.h"

// --- layout ------------------------------------------------------------------------------------------

// Segments and their entries: gpu/page_entries.h.
static_assert(PT_PAGE_SHIFT == MEM_PAGE_SHIFT && PT_NO_TILE == GPU_NO_TILE,
              "page tables and memory disagree");
static_assert((u64)GPU_TILE_MAX_HEAPS * GPU_TILE_HEAP_TILES < PT_ENTRY_PREFER_WINDOW,
              "an entry's value holds tile + 1 below its special values");

// The tile pool is seen through several reserved buffers of fewer than 2^32 bytes each (graphics debuggers
// track only those; see gpu/page_entries.h), a whole number of heaps per buffer.
#define POOL_VIEW_HEAPS ((u32)((GiB(4) - 1) / ((u64)GPU_TILE_HEAP_TILES * GPU_TILE_SIZE)))
#define POOL_VIEW_TILES (POOL_VIEW_HEAPS * GPU_TILE_HEAP_TILES)
#define POOL_VIEWS      ((GPU_TILE_MAX_HEAPS + POOL_VIEW_HEAPS - 1) / POOL_VIEW_HEAPS)

struct Segment {
    ID3D12Resource* volatile buffer;
    u64 desktop_address;
};

// What backs pages: a frame of physical memory (every address showing it), or a page of other graphics
// memory. Units are named by keys: frames by their ID with FRAME_KEY set, other pages by address.
#define FRAME_KEY (1ull << 63)

enum UnitFlags {
    UNIT_DIRTY = 1 << 0,     // title memory is newer than the tile over all of its reach: uploaded at the
                             // next submission (dirty_4k: the sub-pages known newer, see Watch layouts)
    UNIT_WATCHED = 1 << 1,   // noted at `va` for watch reports (armed_4k: which of its watches are armed)
    UNIT_WRITABLE = 1 << 2,  // GPU work may write it
    UNIT_TAKEN = 1 << 3,     // taken from the CPU: GPU work may have written the tile since title memory was
                             // current, so the tile is the newer copy
    UNIT_LISTED = 1 << 4,    // in g_pt.work
    UNIT_CPU = 1 << 5,       // the CPU may access the memory
    UNIT_HOST = 1 << 6,      // its CPU copy has an address of ours too (a frame, a section page): takeable
    UNIT_FRESH = 1 << 7,     // its tile holds nothing written yet
    UNIT_RETURNING = 1 << 8, // nothing maps its tile, which is taken: copied back, then freed (see Return)
    UNIT_GPU_LOCAL = 1 << 9, // MEM_RANGE_GPU_LOCAL (write-combined graphics memory)
    UNIT_ROUTE_SHIFT = 10,
    UNIT_ROUTE_MASK = 7u << 10,
    UNIT_HOST_CURRENT = 1u << 13, // confirmed by copyback or a device overwrite since the last take
    UNIT_HOST_READY = 1u << 14,   // MEM_RANGE_SECTION page confirmed committed at SectionUnits::host_base
    UNIT_SPLITS_SHIFT = 14,       // where its watches are cut (see Watch layouts): bit i of the splits at 14 + i
    UNIT_SPLITS_MASK = 0xFFFEu << 14,
    UNIT_WATCH_NEW = 1u << 30,    // watched coarse since its tile was made: no CPU write found yet
    UNIT_PARKED = 1u << 31,       // in g_pt.parked: a device writes it, nothing to do before that ends
};

enum PtRouteReason : u32 {
    ROUTE_OTHER = 0,
    ROUTE_NO_CPU = 1,
    ROUTE_GPU_LOCAL = 2,
    ROUTE_UNBOUND = 3,
    ROUTE_NONCONTIG = 4,
    ROUTE_ANY_TILED = 5,
    ROUTE_STALE = 6,
};

// The page tables' write watches, apart from other clients' over the same memory.
#define WATCH_CLIENT 1

struct Unit {
    u32 tile; // GPU_NO_TILE until the GPU reaches it
    u32 flags;
    u64 va;        // an address showing it, which watches and taking go through (0: none known)
    const u32* snapshot; // what its tile was last known to hold, once copied back (see Snapshots), or
                         // nullptr; s_zero_tile while the tile is known to hold zeros
    u32 take;      // the take point (g_pt.take_points) of when it was last taken, 0: none
    u16 write_4k;  // 4 KiB host sub-pages within this 64 KiB unit reachable by GPU write views
    u16 taken_4k;  // subset of write_4k currently taken (PAGE_NOACCESS) from the CPU
    u16 reach_4k;  // sub-pages the tile is kept current for (see Reach); write_4k lies within it
    u16 fill_4k;   // sub-pages reach_4k gained since the last flush: stale in the tile until it uploads them
    u16 watch_4k;  // the sub-pages the unit's watches were laid out for (see Watch layouts)
    u16 armed_4k;  // of those, the ones whose watch is armed
    u16 dirty_4k;  // sub-pages whose watch a CPU write ended since the last flush took them
    u16 eager : 11;     // its eager slot + 1 (gpu/eager_units.h), 0 while lazy
    u16 copybacks : 5;  // copies back since `copybacks_since` (counted up to EAGER_COPYBACKS)
    u32 copybacks_since; // GetTickCount64 (low 32 bits) when that count started
};
static_assert(GPU_EAGER_SLOTS < (1u << 11), "Unit::eager holds a slot + 1");
static_assert(sizeof(Unit) == 48, "a Unit per 64 KiB of graphics memory: kept small");

static u16 watch_splits(const Unit* u) {
    return (u16)((u->flags & UNIT_SPLITS_MASK) >> UNIT_SPLITS_SHIFT);
}

static void set_watch_splits(Unit* u, u16 splits) {
    u->flags = (u->flags & ~UNIT_SPLITS_MASK) | ((u32)(splits & PT_WATCH_FINE) << UNIT_SPLITS_SHIFT);
}

// Watch layouts: a unit's watches cover its reach (see Reach), and say which sub-pages the CPU wrote: a
// write ends the watch over it, and the flush uploads (or eager units merge) the sub-pages of the watches
// that ended, dirty_4k, and arms those again. A watch per sub-page (fine) is exactly what the CPU wrote, but
// costs a fault and a protection change per sub-page written; a watch per run of the reach (coarse) costs
// one, and sends the whole run. So the layout follows the writes: a new tile's unit starts coarse and goes
// fine at the first CPU write a flush finds; from then on sub-pages found written together share a watch
// (a title updating a few neighbouring sub-pages every frame faults once for them), and a unit found with
// PT_FINE_MANY_PARTS sub-pages written goes coarse. Joined watches report all their sub-pages whichever was
// written, so joins only ever grow by themselves: one in PT_WATCH_RELEARN flushes that find a joined layout
// written starts it over from fine.
// A new layout's watches are armed in the same batch that ends the old layout's (mem_watch_and_take_batch),
// so no write goes unseen between. UNIT_DIRTY sends the whole reach instead, for the causes that don't say
// which sub-pages changed: a watch armed where none was (what the CPU wrote meanwhile is unknown), device
// writes, and the like.

// Reach: a tile is kept current only for the 4 KiB sub-pages GPU accesses of it reach. Small GPU buffers
// often share a 64 KiB page with title data the GPU never reads; keeping the whole tile current would
// cost a CPU fault (and an upload or merge) for every CPU write to that data. Only bounded accesses can
// leave a tile partial (gpu_translate's `bounded`): those whose desktop work reaches exactly the range
// translated, never anything else of the page. Descriptor buffer views (their desktop views are bounded
// to the range), buffer resources and ranges of them, index and vertex buffers, copies, indirect
// arguments, predication, query resolves and immediate writes are. Every other access (root views,
// programs' own addresses through the address directory, re-resolves) reaches the whole page, so it widens
// the reach to all of it first. A unit's first tile takes the reach of the access that made it; it only
// grows from then on, until the tile goes. Parts that join it go up before any work translated since runs
// (fill_4k); entries naming a partial tile carry PT_ENTRY_PARTIAL_READ, which sends every unbounded
// access, and bounded ones the reach doesn't cover yet, to the locked path that widens it (caches handing
// out addresses without translating hold whole pages only, gpu_page_tables_kept_whole). A unit is watched
// over its reach only (see Watch layouts; eager and taken units included: a taken unit's watches cover its
// taken sub-pages, which lie within the reach, so they are read-only again when given back). GPU writes
// stay within the reach: every write translation, bounded or not, joins the parts it writes to the write
// mask and the reach before the work runs.
// The invariant: nothing writes a tile outside its unit's reach, and nothing reads a tile outside it into
// title memory or into a decision. Takes, copies back, returns and eager merges and flushes all stay
// within it (taken_4k lies within write_4k); the tile's bytes outside it are left over and never looked
// at, and neither are a snapshot's there: sub-pages that join the reach go up whole, never as changed
// dwords against the snapshot. The reach only resets when the tile and its snapshot are discarded.

// Eager units (gpu/eager_units.h): a unit becomes one at its first copy back that waited for GPU work, as
// submissions that may write title pages wait behind it (see GpuPtWriter), or after repeated ones that
// didn't. Only pages where all GPU writes note their dwords qualify (see untracked_page).
#define EAGER_COPYBACKS    4
#define EAGER_COPYBACKS_MS 10000u

// Snapshots: a unit GPU work may have written gets its tile copied back when the CPU reaches it, and from
// then on keeps a copy of what the tile held (updated with what goes up since). Its next upload sends only
// the dwords title memory changed against that copy: GPU work still in flight then (submitted before the
// copy back, or work the copy didn't wait for) may write other dwords of the tile, which a whole page would
// overwrite with older data. A title that rewrites the whole page changes every dword, which is one run.
// Only units copied back have one, they go with the unit's tile, and their count is bounded: past it, a
// unit's uploads are whole pages as before.
//
// A zero copyback needs no buffer of its own: such units share s_zero_tile, and get a private buffer
// when nonzero contents go up into the tile (a title writing part of a cleared page: glyph caches,
// video frames). A tile that goes back to zeros gives its buffer up again. So what is held is the
// snapshots whose pages have contents, not those that were copied back.
#define SNAPSHOT_MAX   2048 // 128 MiB
#define SNAPSHOT_SPARE 32   // freed ones kept for reuse

// Take points: when units are taken, the work handed to the queues so far (gpu_handed_point). Work handed
// later may write them; a copy back waits for that work, not for all of it (see on_taken). One per flush
// that takes anything, kept for the last TAKE_POINTS flushes (an older take waits for all handed work).
#define TAKE_POINTS 64

// A copy back waits at most this long for the work that may have written the page; past it, the tile is
// copied as it is (as before such waits existed), which changed-dword uploads keep safe.
#define TAKE_WAIT_MS 2000

// Counters for the periodic report (at most every REPORT_MS, when something moved).
#define REPORT_MS 10000

struct Counters {
    u64 downloads;     // tiles copied back because the CPU reached a taken page
    u64 taken_faults;  // CPU accesses of taken pages
    u64 watch_faults;  // CPU writes that ended a unit's watch
    u64 unreported_writes; // units taken whose watch a write had ended before its report arrived
    u64 waited;        // copies back that waited for GPU work that may have written the page
    u64 wait_us;       // how long they waited
    u64 wait_timeouts; // waits that gave up
    u64 whole_pages;   // pages uploaded whole
    u64 whole_gpu_local;
    u64 whole_frame;
    u64 whole_by_route[7];
    u64 downloads_by_route[7];
    u64 changed_pages; // pages uploaded as their changed dwords
    u64 changed_dwords;
    u64 changed_runs;
    u64 clipped; // pages GPU write views reach that the title made GPU read-only (resolved for reading)
    u64 promotions; // deferred-zero pages promoted to a tile
    // Shadow validation of a take's backing identity (see on_taken). Counted only: ownership decisions
    // stay where they are; these should never move, and a moving one must be seen rather than assumed.
    u64 waits_checked;     // writer waits whose frame lifetime was revalidated after the wait
    u64 stale_generations; // a frame's allocation lifetime changed while the take waited
    u64 owner_mismatches;  // the handoff's tile is not owned by the unit's key
    u64 mask_mismatches; // taken sub-pages outside the write mask, or the tile mirror disagrees
};

// Writes GPU work makes that translated stores through descriptors don't make (root views, copies,
// clears, resolves, writes on our behalf) note nothing in eager units' bits: the pages they may reach are
// marked here, a bit per 64 KiB page by granule (as the directory), and never made eager. Set without a
// lock (bits only ever get set); translations of descriptors' write views run under
// gpu_page_tables_tracked_writes, which leaves them out.
#define UNTRACKED_GRANULE_WORDS ((1u << (PT_SEGMENT_SHIFT - MEM_PAGE_SHIFT)) / 32)
static volatile long* g_untracked[PT_MAX_SEGMENTS];
static ThreadSlot g_tracked_writes;

// The units of a range of graphics memory outside physical memory, one per page.
struct SectionUnits {
    u64 base;
    u64 size;
    Unit* units;
    u8* host_base;   // cached host view base for MEM_RANGE_SECTION (nullptr until first committed page)
    bool is_section; // true if MEM_RANGE_SECTION (never decommitted before range release)
};

struct PendingMap {
    u32 segment;
    u32 page;
    u32 tile; // GPU_NO_TILE: unmapped
};

struct StalePage {
    u32 segment;
    u32 page;
};

// A placeholder page served as zeros (PT_ENTRY_LOGICAL_ZERO) until its frame gains system memory or a
// tile: the flush walks these pages and promotes the ones whose current page says they should be,
// never the address space. A record names only the page: what it maps now is the identity, so a frame
// freed and handed out again can never be promoted through a stale record, and a page deferred,
// remapped and deferred again before the next scan collapses back to one record.
struct DeferredZero {
    u32 segment;
    u32 page;
};

// A tile nothing maps any more whose unit is taken: GPU work may have written it, so its contents go back
// to title memory (the frame outlives its mappings, as on console) before it goes back to the pool. Once
// the work submitted when it was unmapped is done, a flush copies it to the readback buffer; once that copy
// is done, the next flush writes it into title memory and frees the tile. Mapped again meanwhile, it stays.
#define RETURN_TILES   64 // tiles copied back per batch (the readback buffer's size)
#define RETURN_NO_SLOT 0xFFFFFFFFu

struct Return {
    u64 key;
    u32 tile;
    u32 point; // in g_pt.return_points: the GPU work that may have written it
    u32 slot;  // in the readback buffer while its batch is copied, else RETURN_NO_SLOT
};

#define PT_STAGING_CHUNK MiB(32)

// The synchronous copy back (on_taken): recorded and waited for at once, never pooled.
struct CopyList {
    ID3D12CommandAllocator* allocator;
    ID3D12GraphicsCommandList* list;
    u64 submission;
};

template <typename T> struct Array {
    T* items;
    u32 count;
    u32 capacity;

    void push(const T& item) {
        if (count == capacity) {
            u32 grown = capacity ? capacity * 2 : 256;
            T* p = (T*)realloc(items, grown * sizeof(T));
            if (!p)
                FATAL("out of memory for GPU page tables");
            items = p;
            capacity = grown;
        }
        items[count++] = item;
    }
};

#define HOT_BUCKETS 128

struct HotRegion {
    u64 region;
    u64 sample_va;
    u64 alias_va;
    u32 count;
    u32 wait_ms;
    u32 route;
    u32 flags;
    u32 alias_flags;
    u32 alias_count;
    bool is_frame;
};

struct SegmentViewRefs {
    volatile LONG l0[PT_SEGMENT_PAGES];
    volatile LONG l1[PT_VIEW_REF_L1_COUNT];
    volatile LONG l2[PT_VIEW_REF_L2_COUNT];
};

static struct {
    SRWLOCK lock;
    SRWLOCK download_lock;
    bool live;
    Segment segments[PT_MAX_SEGMENTS];
    u32 active_segments[PT_MAX_SEGMENTS]; // indices of created segments, append-only under g_pt.lock
    volatile long active_segment_count;
    SegmentViewRefs* view_refs[PT_MAX_SEGMENTS]; // hierarchical live persistent buffer view pins (lock-free atomic)
    PageEntries entries; // of every segment, counting the entries mapping each tile
    Unit* frames; // by frame ID
    u32 frame_count;
    Array<SectionUnits> sections; // sorted by base
    u64* tile_owner;              // per pool tile: the key of the unit holding it
    volatile u16* tile_write_4k;  // per pool tile: mirrors Unit::write_4k for lock-free partial-write checks
    volatile u16* tile_reach_4k;  // per pool tile: mirrors Unit::reach_4k for lock-free partial-read checks
    volatile LONG64 tile_reuse_seq; // even/odd seqlock around the mirrors' clearing in free_unit_tile
    // Work for the next submission.
    PtWatchMap watched; // address of each armed watch -> its unit's key (zero-tombstone)
    Array<u64> work;    // unit keys (UNIT_LISTED)
    // Unit keys (UNIT_PARKED) put off because a device was writing their memory. They become work again when
    // device writes finish (see unpark_units), not at every flush: a title streaming has hundreds of such
    // pages at any time, and flushes run many times a frame.
    Array<u64> parked;
    u32 parked_at; // mem_device_writes_finished() before the looks that parked them
    Array<PendingMap> maps;
    // Tiles units let go of: the segments map them until the next flush applies `maps`, so they go back
    // to the pool only once that flush is counted (see release_freed_tiles).
    Array<u32> freed_tiles;
    Array<StalePage> stale;
    Array<DeferredZero> deferred_zeros; // pages served as zeros until their frame gains memory or a tile
    u64 tile_generation;                // bumped on every unit tile allocation (deferred-zero promotion)
    u64 deferred_seen_tiles;            // tile_generation at the last deferred-zero scan
    u64 deferred_seen_bound;            // mem_physical_bind_generation() at the last scan
    u32 deferred_seen_count;            // deferred_zeros.count at the last scan (0xFFFFFFFF: owes a scan)
    u32 deferred_sorted;                // deferred_zeros.count as last sorted (0xFFFFFFFF: owes a sort)
    bool premap;                        // a logical-zero page became a real tile: upload before its mapping
    bool logical_zero;                  // tiled resources tier 2: pages without memory are served as zeros
    Array<u64> directory_pages; // title pages whose way changed: the address directory follows at the flush
    // Tiles going back to title memory (see Return), oldest first.
    Array<Return> returns;
    Array<GpuRetirePoint> return_points;
    u64 return_submission;         // copying the current batch into the readback buffer (0: none)
    ID3D12Resource* return_buffer; // RETURN_TILES tiles of readback memory
    u8* return_mapped;
    // The page tables' compute queue and what runs on it.
    ID3D12CommandQueue* queue;
    u32 slot;
    ID3D12Fence* fence;
    GpuListPool lists; // chunk, final and pack lists, reused once the GPU finished their submission
    CopyList download; // the synchronous copy back (on_taken), waited for at once
    GpuRing staging;
    // Every tile of the pool, for copies: POOL_VIEW_HEAPS heaps per view (see pool_tile).
    ID3D12Resource* pool_views[POOL_VIEWS];
    u32 pool_serials[GPU_TILE_MAX_HEAPS]; // the heaps the views map (gpu_tile_heap_serial; 0: none)
    u32 pool_gen_seen;                    // last gpu_tile_pinned_generation() synced into pool_views
    ID3D12Resource* zeros;                // a tile of zeros (upload heap)
    ID3D12Resource* readback;             // a tile's worth of readback memory
    u8* readback_mapped;
    u64 last_submission; // of page table work, which every title submission waits for
    u64 tiles;           // held by units
    u64 frame_tiles;     // of those, held by frames of physical memory
    u64 returned;        // so far: tiles copied back when nothing mapped them any more
    // Snapshots (see above).
    u32 snapshots; // held by units (bounded by SNAPSHOT_MAX), shared zero page and private buffers alike
    u32 snap_zero; // of those, sharing s_zero_tile: the rest hold a buffer of their own
    u32* spare_snapshots[SNAPSHOT_SPARE];
    u32 spare_count;
    // Take points (see above): take_points[serial % TAKE_POINTS] for the last ones, 0 is none.
    GpuRetirePoint take_points[TAKE_POINTS];
    u32 take_serial;
    u32 joined_flushes; // flushes that found a joined watch layout written (see Watch layouts)
    Counters counters; // so far
    Counters reported; // as of the last report
    u64 report_ms;
    u32 reported_logical_zero; // g_pt.entries.logical_zero as of the last report
    HotRegion hot_up[HOT_BUCKETS];
    HotRegion hot_dl[HOT_BUCKETS];
} g_pt = {SRWLOCK_INIT, SRWLOCK_INIT};

static u32 s_download_before[GPU_TILE_SIZE / 4]; // under g_pt.download_lock
#ifdef SLUDGE_ON_TAKEN_TEST
// --fail-snapshot: the test arms the next snapshot buffer allocation to fail.
bool test_snapshot_oom = false;
#endif
static const u32 s_zero_tile[GPU_TILE_SIZE / 4] = {}; // the snapshot every unit whose tile holds zeros shares
static volatile long g_pt_demote_gen = 1;

u32 gpu_page_tables_demote_generation() {
    return (u32) * (const volatile long*)&g_pt_demote_gen;
}

// Busiest regions, a profiling report (hashed open addressing: only while profiling).
static void hot_note(HotRegion* tbl, u64 va, u64 key, u32 route, u32 wait_ms) {
    if (!prof_enabled())
        return;
    u64 reg = va & ~0xFFFFFull;
    u32 start = (u32)((reg >> 20) * 0x9e3779b9u) & (HOT_BUCKETS - 1);
    u32 empty = HOT_BUCKETS;
    for (u32 k = 0; k < HOT_BUCKETS; k++) {
        u32 i = (start + k) & (HOT_BUCKETS - 1);
        if (tbl[i].count) {
            if (tbl[i].region == reg) {
                tbl[i].count++;
                tbl[i].wait_ms += wait_ms;
                return;
            }
        } else {
            empty = i;
            break;
        }
    }
    if (empty < HOT_BUCKETS) {
        MemRange mr = {};
        u32 flags = va && mem_query_range((const void*)va, &mr) ? mr.flags : 0;
        u64 alias_va = 0;
        u32 alias_flags = 0;
        u32 alias_count = 0;
        if (key & FRAME_KEY) {
            u64 pfn = (key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT;
            u64 vas[8];
            alias_count = mem_frame_addresses(pfn, vas, ARRAY_COUNT(vas));
            for (u32 k = 0; k < alias_count && k < ARRAY_COUNT(vas); k++) {
                if (vas[k] == va)
                    continue;
                MemRange amr = {};
                u32 afl = mem_query_range((const void*)vas[k], &amr) ? amr.flags : 0;
                if (!alias_va || (afl & MEM_RANGE_GPU)) {
                    alias_va = vas[k];
                    alias_flags = afl;
                    if (afl & MEM_RANGE_GPU)
                        break;
                }
            }
        }
        tbl[empty] = {reg,   va,    alias_va,    1,           wait_ms,
                      route, flags, alias_flags, alias_count, (key & FRAME_KEY) != 0};
    }
}

// --- units -------------------------------------------------------------------------------------------

static SectionUnits* find_section(u64 va) {
    u32 lo = 0, hi = g_pt.sections.count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (g_pt.sections.items[mid].base <= va)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == 0)
        return nullptr;
    SectionUnits* s = &g_pt.sections.items[lo - 1];
    return va < s->base + s->size ? s : nullptr;
}

static SectionUnits* add_section(const MemRange& range) {
    Unit* units = (Unit*)calloc(range.size >> MEM_PAGE_SHIFT, sizeof(Unit));
    if (!units)
        FATAL("out of memory for GPU page tables");
    for (u64 i = 0; i < range.size >> MEM_PAGE_SHIFT; i++) {
        units[i].tile = GPU_NO_TILE;
        units[i].va = (u64)range.base + (i << MEM_PAGE_SHIFT);
    }
    SectionUnits entry = {(u64)range.base, range.size, units, nullptr,
                          (range.flags & MEM_RANGE_SECTION) != 0};
    g_pt.sections.push(entry);
    u32 at = g_pt.sections.count - 1;
    while (at > 0 && g_pt.sections.items[at - 1].base > entry.base) {
        g_pt.sections.items[at] = g_pt.sections.items[at - 1];
        at--;
    }
    g_pt.sections.items[at] = entry;
    return &g_pt.sections.items[at];
}

static Unit* unit_of(u64 key) {
    if (key & FRAME_KEY) {
        u64 id = key & ~FRAME_KEY;
        return id < g_pt.frame_count ? &g_pt.frames[id] : nullptr;
    }
    SectionUnits* s = find_section(key);
    return s ? &s->units[(key - s->base) >> MEM_PAGE_SHIFT] : nullptr;
}

static inline Unit* unit_of_cached(u64 key, SectionUnits** last_sec) {
    if (key & FRAME_KEY) {
        u64 id = key & ~FRAME_KEY;
        return id < g_pt.frame_count ? &g_pt.frames[id] : nullptr;
    }
    SectionUnits* s = *last_sec;
    if (!s || key < s->base || key >= s->base + s->size) {
        s = find_section(key);
        *last_sec = s;
    }
    return s ? &s->units[(key - s->base) >> MEM_PAGE_SHIFT] : nullptr;
}

static void list_unit(Unit* u, u64 key) {
    if (u->flags & UNIT_LISTED)
        return;
    u->flags |= UNIT_LISTED;
    g_pt.work.push(key);
}

// --- armed watches by address ------------------------------------------------------------------------

// Notes the unit `key` watched at `va` (replacing what was noted there). Page tables lock held.
static void watched_put(u64 va, u64 key) {
    if (!pt_watch_map_put(&g_pt.watched, va, key))
        FATAL("out of memory for GPU page tables");
}

// The unit noted as watched at `va`, forgotten; 0 if none. Page tables lock held.
static u64 watched_take(u64 va) {
    return pt_watch_map_take(&g_pt.watched, va);
}

// The unit backing title page `va` (in `range`), or nullptr where the title maps nothing; with `create`,
// section units come into being. Page tables lock held exclusively (shared without `create`).
static Unit* unit_at(u64 va, const MemRange& range, bool create, u64* key) {
    if (range.flags & MEM_RANGE_PLACEHOLDER) {
        u64 pfn = MEM_INVALID_PFN;
        if (!mem_frames_at((const void*)va, 1, &pfn) || pfn == MEM_INVALID_PFN)
            return nullptr;
        u64 id = pfn >> MEM_PAGE_NUMBER_SHIFT;
        *key = FRAME_KEY | id;
        // The address is established when a tile is made (resolve_page): a page served as zeros and
        // deferred has no tile yet, and a VA noted here would outlive that mapping with nothing holding it.
        return id < g_pt.frame_count ? &g_pt.frames[id] : nullptr;
    }
    SectionUnits* s = find_section(va);
    if (!s && create)
        s = add_section(range);
    if (!s)
        return nullptr;
    *key = va;
    return &s->units[(va - s->base) >> MEM_PAGE_SHIFT];
}

static Unit* tiled_unit_at(u64 va, u64* key);
static bool pt_watch_inbox_pending();

static bool unit_gpu_newer(const Unit* u) {
    if (!u || u->tile == GPU_NO_TILE)
        return false;
    const u32 host = UNIT_CPU | UNIT_HOST | UNIT_HOST_CURRENT;
    return pt_tile_gpu_newer(u->flags & UNIT_TAKEN, u->flags & UNIT_WRITABLE, (u->flags & host) == host);
}

// Check backing units through every frame alias, under shared g_pt.lock.
static bool range_tiled(u64 address, u64 size, bool gpu_newer_only = false) {
    auto matches = [gpu_newer_only](const Unit& u) {
        return gpu_newer_only ? unit_gpu_newer(&u) : u.tile != GPU_NO_TILE;
    };
    u64 va = ALIGN_DOWN(address, MEM_PAGE_SIZE);
    u64 end = address + size;
    u64 pfns[256];
    while (va < end) {
        MemRange range;
        if (!mem_query_range((const void*)va, &range)) {
            va += MEM_PAGE_SIZE;
            continue;
        }
        u64 range_end = (u64)range.base + range.size;
        u64 stop = end < range_end ? end : range_end;
        if (!(range.flags & (MEM_RANGE_GPU | MEM_RANGE_PLACEHOLDER))) {
            va = ALIGN_UP(stop, MEM_PAGE_SIZE);
            continue;
        }
        if (range.flags & MEM_RANGE_PLACEHOLDER) {
            while (va < stop) {
                u64 rem_pages = ((stop - va) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
                u64 batch = rem_pages < ARRAY_COUNT(pfns) ? rem_pages : ARRAY_COUNT(pfns);
                if (!mem_frames_at((const void*)va, batch, pfns)) {
                    va = ALIGN_UP(stop, MEM_PAGE_SIZE);
                    break;
                }
                for (u64 i = 0; i < batch; i++) {
                    if (pfns[i] == MEM_INVALID_PFN)
                        continue;
                    u64 id = pfns[i] >> MEM_PAGE_NUMBER_SHIFT;
                    if (id < g_pt.frame_count && matches(g_pt.frames[id]))
                        return true;
                }
                va += batch << MEM_PAGE_SHIFT;
            }
        } else {
            SectionUnits* s = find_section(va);
            if (s) {
                u64 first_p = (va - s->base) >> MEM_PAGE_SHIFT;
                u64 last_p = ((stop - s->base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
                u64 sec_pages = s->size >> MEM_PAGE_SHIFT;
                if (last_p > sec_pages)
                    last_p = sec_pages;
                for (u64 p = first_p; p < last_p; p++) {
                    if (matches(s->units[p]))
                        return true;
                }
            }
            va = ALIGN_UP(stop, MEM_PAGE_SIZE);
        }
    }
    return false;
}

static void drop_tile_entries(u32 tile);

// Hands the tiles units let go of back to the pool. Page entries change at once, but the segments' tile
// mappings only at a flush (apply_maps): until then a segment page may still map a freed tile, and work on
// any queue may read or write it there. Called once the flush that unmaps them is counted (or with no
// mapping change pending, when earlier counted flushes did): the pool hands a tile out again only after
// the work counted until now finished, that flush included. Page tables lock held.
static void release_freed_tiles() {
    if (!g_pt.freed_tiles.count)
        return;
    gpu_tiles_free(GPU_TILE_DOMAIN_PT, g_pt.freed_tiles.count, g_pt.freed_tiles.items);
    g_pt.freed_tiles.count = 0;
}

// A private buffer for the unit's snapshot. Zero-fill a new buffer unless the caller overwrites all
// of it. Page tables lock held.
static u32* unit_snapshot_private(Unit* u, bool zero_fill) {
    if (u->snapshot && u->snapshot != s_zero_tile)
        return (u32*)u->snapshot;
    u32* s = nullptr;
#ifdef SLUDGE_ON_TAKEN_TEST
    if (!test_snapshot_oom)
#endif
        s = g_pt.spare_count ? g_pt.spare_snapshots[--g_pt.spare_count] : (u32*)malloc(GPU_TILE_SIZE);
    if (!s) {
        // A unit already holding the shared zero page keeps a snapshot: staging dwords against no
        // buffer would upload stale data over what GPU work wrote, so the process stops. Only a unit
        // with no snapshot yet keeps the old fallback: no snapshot, uploads are whole pages.
        if (u->snapshot == s_zero_tile)
            FATAL("out of memory for a page table snapshot");
        return nullptr;
    }
    if (u->snapshot == s_zero_tile)
        g_pt.snap_zero--;
    if (zero_fill)
        memset(s, 0, GPU_TILE_SIZE);
    u->snapshot = s;
    return s;
}

static void copy_subpages(u8* dst, const u8* src, u16 mask) {
    if (mask == 0xFFFFu) {
        memcpy(dst, src, GPU_TILE_SIZE);
        return;
    }
    for (u32 at = 0, first, count; pt_mask_next_run(mask, &at, &first, &count);)
        memcpy(dst + first * 4096u, src + first * 4096u, count * 4096u);
}

static bool span_is_zero(const u8* ptr, usize bytes) {
    usize i = 0;
#if defined(__AVX2__)
    const __m256i* p = (const __m256i*)ptr;
    const usize vecs = bytes / 32;
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    usize v = 0;
    for (; v + 4 <= vecs; v += 4) {
        acc0 = _mm256_or_si256(acc0, _mm256_or_si256(_mm256_loadu_si256(p + v),
                                                     _mm256_loadu_si256(p + v + 1)));
        acc1 = _mm256_or_si256(acc1, _mm256_or_si256(_mm256_loadu_si256(p + v + 2),
                                                     _mm256_loadu_si256(p + v + 3)));
    }
    for (; v < vecs; v++)
        acc0 = _mm256_or_si256(acc0, _mm256_loadu_si256(p + v));
    __m256i acc = _mm256_or_si256(acc0, acc1);
    if (!_mm256_testz_si256(acc, acc))
        return false;
    i = vecs * 32;
#endif
    u64 tail = 0;
    for (; i + 8 <= bytes; i += 8) {
        u64 w;
        memcpy(&w, ptr + i, 8);
        tail |= w;
    }
    for (; i < bytes; i++)
        tail |= ptr[i];
    return tail == 0;
}

static bool readback_is_zero(u16 mask) {
    if (mask == 0xFFFFu)
        return span_is_zero(g_pt.readback_mapped, GPU_TILE_SIZE);
    for (u32 at = 0, first, count; pt_mask_next_run(mask, &at, &first, &count);)
        if (!span_is_zero(g_pt.readback_mapped + first * 4096u, count * 4096u))
            return false;
    return true;
}

// Update the baseline only where the copyback established it. Outside the reach (or in pending
// fills) pooled tile bytes are irrelevant, and cannot force a snapshot allocation. Past the budget,
// units keep uploading without a snapshot. Page tables lock held.
static void snapshot_copied_back(Unit* u, u16 mask) {
    if (!u->snapshot) {
        if (g_pt.snapshots >= SNAPSHOT_MAX) {
            LOG_W_ONCE("gpu", "%u page table units hold snapshots; further ones upload whole pages",
                       SNAPSHOT_MAX);
            return;
        }
        g_pt.snapshots++;
    }
    if (readback_is_zero(mask)) {
        if (u->snapshot != s_zero_tile) {
            free((u32*)u->snapshot); // a page cleared: the shared page stands for it from now on
            g_pt.snap_zero++;
        }
        u->snapshot = s_zero_tile;
        return;
    }
    // Scattered upload staging copies the whole buffer, even though its write bits exclude unused
    // sub-pages. Keep those bytes initialized if this is a new, partial snapshot.
    u32* s = unit_snapshot_private(u, mask != 0xFFFFu);
    if (!s) {
        // No memory for a brand-new snapshot (an already-held one fails closed above): the unit keeps
        // none and its uploads are whole pages, as before.
        g_pt.snapshots--;
        LOG_W_ONCE("gpu", "no memory for a page table snapshot; uploads of the page are whole pages");
        return;
    }
    copy_subpages((u8*)s, g_pt.readback_mapped, mask);
}

// Drops the unit's snapshot: its next upload is a whole page. A shared zero one has no buffer to give
// back. Page tables lock held.
static void drop_snapshot(Unit* u) {
    if (!u->snapshot)
        return;
    if (u->snapshot == s_zero_tile) {
        g_pt.snap_zero--;
    } else {
        if (g_pt.spare_count < SNAPSHOT_SPARE)
            g_pt.spare_snapshots[g_pt.spare_count++] = (u32*)u->snapshot;
        else
            free((u32*)u->snapshot);
    }
    u->snapshot = nullptr;
    g_pt.snapshots--;
}

#ifdef SLUDGE_ON_TAKEN_TEST
// --fail-snapshot: drives the real materialization of a shared zero snapshot with its allocation made to
// fail, so the process must stop at that gate rather than stage against a snapshot it could not make.
void gpu_page_tables_test_snapshot_oom() {
    AcquireSRWLockExclusive(&g_pt.lock);
    Unit u = {};
    u.snapshot = s_zero_tile;
    g_pt.snapshots++;
    g_pt.snap_zero++;
    test_snapshot_oom = true;
    unit_snapshot_private(&u, true);
    ReleaseSRWLockExclusive(&g_pt.lock);
}

u32 gpu_page_tables_test_entry(u64 address) {
    u64 index = address >> PT_SEGMENT_SHIFT;
    u32 page = (u32)((address - (index << PT_SEGMENT_SHIFT)) >> PT_PAGE_SHIFT);
    AcquireSRWLockShared(&g_pt.lock);
    bool exists = index < PT_MAX_SEGMENTS && g_pt.entries.segments[index];
    u32 entry = exists ? page_entry(&g_pt.entries, (u32)index, page) : 0;
    ReleaseSRWLockShared(&g_pt.lock);
    return entry;
}

void gpu_page_tables_test_units(u32* listed, u32* parked) {
    AcquireSRWLockShared(&g_pt.lock);
    *listed = g_pt.work.count;
    *parked = g_pt.parked.count;
    ReleaseSRWLockShared(&g_pt.lock);
}

void gpu_page_tables_test_serve_stores(bool on) {
    mem_serve_stores(on ? WATCH_CLIENT : 0);
}

void gpu_page_tables_test_end_watch(u64 address, u64 size) {
    mem_unwatch_writes((const void*)address, size, WATCH_CLIENT);
}

bool gpu_page_tables_test_watch_armed(u64 address, u64 size) {
    return mem_write_watch_armed((const void*)address, size, WATCH_CLIENT);
}
#endif

#define PT_EAGER_SLOTS GPU_EAGER_SLOTS

// Eager GPU VA registered with gpu_eager_add() for each live eager slot (indexed by u->eager - 1),
// maintained exclusively under g_pt.lock so aliased frames whose u->va is a CPU-only alias still
// match their exact eager GPU VA on resolve_page() and stale_page().
static u64 g_eager_va[PT_EAGER_SLOTS];

static inline u64 eager_va(const Unit* u) {
    u32 s = u->eager;
    return s && s <= PT_EAGER_SLOTS ? g_eager_va[s - 1u] : ALIGN_DOWN(u->va, MEM_PAGE_SIZE);
}

// A unit made lazy again: its slot carries what work submitted until now writes, until that work is done
// (gpu_eager_remove), and the page tables take it again from the next submission (callers list it).
// Page tables lock held.
static void demote_eager(Unit* u) {
    if (!u->eager)
        return;
    u32 slot = u->eager - 1u;
    if (slot < PT_EAGER_SLOTS)
        g_eager_va[slot] = 0;
    gpu_eager_remove(slot);
    u->eager = 0;
    u->copybacks = 0;
}

static void free_unit_tile(Unit* u) {
    demote_eager(u);
    drop_snapshot(u); // of the tile's contents
    // The reach is the tile's, and the watches laid out for it are gone (the callers end or lost them).
    u->reach_4k = 0;
    u->fill_4k = 0;
    u->watch_4k = 0;
    u->armed_4k = 0;
    u->dirty_4k = 0;
    u->flags &= ~(UNIT_SPLITS_MASK | UNIT_WATCH_NEW);
    if (u->tile == GPU_NO_TILE)
        return;
    // A tile handed to another unit must not stay mapped where this one was: those pages would show the
    // other unit's memory.
    if (page_entries_refs(&g_pt.entries, u->tile))
        drop_tile_entries(u->tile);
    g_pt.freed_tiles.push(u->tile); // still mapped until the next flush (release_freed_tiles)
    if (g_pt.tile_owner[u->tile] & FRAME_KEY)
        g_pt.frame_tiles -= GPU_TILE_SIZE;
    InterlockedIncrement64(&g_pt.tile_reuse_seq); // odd: clearing the mirrors
    g_pt.tile_write_4k[u->tile] = 0;
    g_pt.tile_reach_4k[u->tile] = 0;
    InterlockedIncrement64(&g_pt.tile_reuse_seq); // even: stable
    g_pt.tile_owner[u->tile] = 0;
    u->tile = GPU_NO_TILE;
    g_pt.tiles -= GPU_TILE_SIZE;
}

// 16-bit mask of 4 KiB host sub-pages of the 64 KiB page at `page_va` overlapped by [req_va,
// req_va+req_size). `req_size == 0` means the caller doesn't know the byte span (e.g. stale re-resolve) ->
// full 64 KiB mask.
static inline u16 subpage_mask_4k(u64 page_va, u64 req_va, u64 req_size) {
    return pt_subpage_mask_4k(page_va, req_va, req_size);
}

static void give_subpages(u64 va, u16 mask) {
    if (!va || !mask)
        return;
    if (mask == 0xFFFFu) {
        mem_give_pages((const void*)va, MEM_PAGE_SIZE);
        return;
    }
    u32 hp = 0;
    while (hp < 16) {
        while (hp < 16 && !(mask & (1u << hp)))
            hp++;
        if (hp >= 16)
            break;
        u32 start = hp;
        while (hp < 16 && (mask & (1u << hp)))
            hp++;
        mem_give_pages((const void*)(va + (u64)start * 4096), (u64)(hp - start) * 4096);
    }
}

// The tile is kept current for `parts` too from now on (see Reach): those it wasn't go up at the next
// flush, before any work translated since runs. Returns whether the reach grew; the caller lists the unit
// then. The mirror may be seen before that: as for the write mirror (see mark_writable), a descriptor made
// from it is only used by a submission whose flush takes g_pt.lock after this listing. Page tables lock
// held.
static bool widen_reach(Unit* u, u16 parts) {
    u16 grown = (u16)(parts & ~u->reach_4k);
    if (!grown || u->tile == GPU_NO_TILE)
        return false;
    u->reach_4k |= grown;
    u->fill_4k |= grown;
    if (u->eager)
        gpu_eager_reach(u->eager - 1u, u->reach_4k);
    _WriteBarrier();
    g_pt.tile_reach_4k[u->tile] = u->reach_4k;
    return true;
}

static void mark_writable(Unit* u, u64 key, u16 mask) {
    if (!mask)
        mask = 0xFFFFu;
    bool was_writable = (u->flags & UNIT_WRITABLE) != 0;
    u16 prev_mask = u->write_4k;
    u->write_4k |= mask;
    bool grown = widen_reach(u, u->write_4k); // GPU writes stay within the reach (see Reach)
    // The mirror lets page_ready_fast_at answer without g_pt.lock. It may be seen before the unit is
    // listed below: a descriptor made from it is only used by a submission, and the submission's
    // flush takes g_pt.lock, so it runs after this listing. Between tile frees the mirror only grows
    // (free_unit_tile clears it under the reuse seqlock), so a stale read is a smaller mask and
    // sends the reader to the locked path.
    if (u->tile != GPU_NO_TILE) {
        _WriteBarrier();
        g_pt.tile_write_4k[u->tile] = u->write_4k;
    }
    if (grown)
        list_unit(u, key); // its new parts go up at the next submission
    if (was_writable && u->write_4k == prev_mask)
        return;
    u->flags |= UNIT_WRITABLE;
    if (u->flags & UNIT_CPU)
        list_unit(u, key); // taken from the CPU at the next submission
}

// --- segments ----------------------------------------------------------------------------------------

static bool create_segment(u32 index) {
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = PT_SEGMENT_SIZE;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS; // every view of title memory is one (GpuAddress)
    ID3D12Resource* buffer = nullptr;
    HRESULT hr = gpu_device()->CreateReservedResource2(&desc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                       nullptr, IID_PPV_ARGS(&buffer));
    SegmentViewRefs* refs = (SegmentViewRefs*)calloc(1, sizeof(SegmentViewRefs));
    if (FAILED(hr) || !refs || !page_entries_add_segment(&g_pt.entries, index)) {
        free(refs);
        if (buffer)
            buffer->Release();
        if (!gpu_device_lost(hr))
            LOG_E("gpu", "cannot create the page table segment at 0x%llx (0x%08lx)",
                  (u64)index << PT_SEGMENT_SHIFT, (unsigned long)hr);
        return false;
    }
    gpu_set_name(buffer, "page table segment 0x%llx", (u64)index << PT_SEGMENT_SHIFT);
    Segment& s = g_pt.segments[index];
    g_pt.view_refs[index] = refs;
    s.desktop_address = buffer->GetGPUVirtualAddress();
    // Published last (after entries, view_refs, and desktop_address): lock-free fast path reads s.buffer first.
    InterlockedExchangePointer((void* volatile*)&s.buffer, buffer);
    long seg_pos = g_pt.active_segment_count;
    if ((u32)seg_pos < PT_MAX_SEGMENTS) {
        g_pt.active_segments[seg_pos] = index;
        InterlockedIncrement(&g_pt.active_segment_count);
    }
    return true;
}

// The address directory follows the page at `va` at the next flush. Page tables lock held.
static void directory_mark(u64 va) {
    g_pt.directory_pages.push(va);
}

static u64 page_address(u32 index, u32 page) {
    return ((u64)index << PT_SEGMENT_SHIFT) + ((u64)page << MEM_PAGE_SHIFT);
}

// Sets a segment page's entry (counting the tiles mapped, see gpu/page_entries.h), for the address
// directory and the segment's tile mappings to follow at the next flush. Page tables lock held.
static void set_entry(u32 index, u32 page, u32 entry) {
    directory_mark(page_address(index, page));
    u32 old = page_entries_set(&g_pt.entries, index, page, entry);
    u32 value = entry & PT_ENTRY_VALUE, old_value = old & PT_ENTRY_VALUE;
    // A page served as zeros that now names a tile: its upload initializes that tile and has to be
    // submitted before the mapping names it (see flush_locked).
    if ((old & (PT_ENTRY_VALUE | PT_ENTRY_PARTIAL_WRITE)) == PT_ENTRY_LOGICAL_ZERO &&
        (entry & (PT_ENTRY_VALUE | PT_ENTRY_PARTIAL_WRITE)) != PT_ENTRY_LOGICAL_ZERO &&
        pt_entry_mapped(entry))
        g_pt.premap = true;
    if (value == old_value && (old != 0) == (entry != 0))
        return;
    bool unmapped = (value == 0 || value == PT_ENTRY_EMPTY);
    if (unmapped && !pt_entry_mapped(old) && old_value != PT_ENTRY_STALE)
        return; // nothing was mapped there
    g_pt.maps.push({index, page, unmapped ? GPU_NO_TILE : value - 1});
}

static void view_refs_add(SegmentViewRefs* vr, u32 seg_index, u32 first, u32 last, LONG delta) {
    pt_view_ref_walk(first, last, [&](u32 level, u32 idx) {
        volatile LONG* slot = level == 2 ? &vr->l2[idx] : (level == 1 ? &vr->l1[idx] : &vr->l0[idx]);
        LONG prev = InterlockedExchangeAdd(slot, delta);
        if (delta < 0 && prev + delta < 0)
            LOG_E_ONCE("gpu", "page table view_refs underflow at segment %u level %u idx %u", seg_index,
                       level, idx);
    });
}

static inline bool view_refs_is_pinned(const SegmentViewRefs* vr, u32 page) {
    return vr->l0[page] > 0 || vr->l1[page >> PT_VIEW_REF_L1_SHIFT] > 0 ||
           vr->l2[page >> PT_VIEW_REF_L2_SHIFT] > 0;
}

#ifdef SLUDGE_ON_TAKEN_TEST
// Defined by tests/on_taken_test.cpp: its --fail-page mode makes the next page table tile allocation fail.
extern bool test_fail_page;
#endif

// Resolves segment page `page`: maps it to the tile of what backs it now (giving that a tile), or unmaps
// it. False if the address isn't graphics memory. Running out of video memory for its tile stops the
// process before any entry names a tile: a zero page would let the title run on contents the console
// never had, and callers have nowhere to report it. `bounded`: the access is [req_va, req_va + req_size)
// and nothing more (see Reach); otherwise the tile is kept current whole. Page tables lock held
// exclusively.
static bool resolve_page(u32 index, u32 page, bool writable, u32 route_reason = ROUTE_OTHER, u64 req_va = 0,
                         u64 req_size = 0, bool route_pin = false, bool bounded = false) {
    u64 va = ((u64)index << PT_SEGMENT_SHIFT) + ((u64)page << MEM_PAGE_SHIFT);
    u16 reach = bounded ? subpage_mask_4k(va, req_va, req_size) : 0xFFFFu;
    if (!reach)
        reach = 0xFFFFu;
    MemRange range;
    if (!mem_query_range((const void*)va, &range) || !(range.flags & MEM_RANGE_GPU))
        return false;
    u32 cur_entry = page_entry(&g_pt.entries, index, page);
    u32 pin_bit = (route_pin || (cur_entry & PT_ENTRY_ROUTE_PIN)) ? PT_ENTRY_ROUTE_PIN : 0;
    u64 key = 0;
    Unit* u = unit_at(va, range, true, &key);
    // Unmapped pages keep how the GPU uses them while a persistent view or address-directory route references
    // them; unreferenced pages freed via ROUTE_STALE return to unrouted (0) so recycled streaming VAs are not
    // eagerly re-tiled on subsequent texture mappings.
    u32 empty = PT_ENTRY_EMPTY | (writable ? PT_ENTRY_WRITABLE : 0) | pin_bit;
    // GPU work can't write what the title made GPU read-only (on the console the write faults): views
    // declaring writes there are served for reading, and the unit isn't made writable through this page,
    // so its tile is never taken and copied back for them. The entry still says the views write the page
    // (it is served for them as it is), and a page resolved again checks the protection again.
    bool read_only =
        writable && (range.flags & MEM_RANGE_GPU_READ_ONLY) && mem_gpu_read_only((const void*)va);
    if (read_only)
        g_pt.counters.clipped++;
    if (!u) {
        if (route_reason == ROUTE_STALE && !pin_bit && !view_refs_is_pinned(g_pt.view_refs[index], page)) {
            set_entry(index, page, 0);
            return true;
        }
        set_entry(index, page, empty);
        return true;
    }
    if (u->tile == GPU_NO_TILE) {
        // A placeholder frame with no system memory yet reads as zero: serve it through the unmapped
        // segment page instead of giving it a tile and uploading zeros, and note it so a flush promotes
        // it (uploading what the title wrote before the mapping goes up) once the frame gains memory or
        // a tile. Only pure reads: a GPU write resolves the page to a tile at once.
        if (g_pt.logical_zero && !writable && !read_only && !(u->flags & UNIT_WRITABLE) && (key & FRAME_KEY) &&
            (range.flags & MEM_RANGE_PLACEHOLDER)) {
            u64 pfn = (key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT;
            u32 generation = mem_physical_generation(pfn);
            if (generation && !mem_physical_bound(pfn)) {
                u32 old = page_entry(&g_pt.entries, index, page);
                set_entry(index, page, PT_ENTRY_LOGICAL_ZERO | pin_bit);
                if ((old & (PT_ENTRY_VALUE | PT_ENTRY_PARTIAL_WRITE)) != PT_ENTRY_LOGICAL_ZERO)
                    g_pt.deferred_zeros.push({index, page});
                return true;
            }
        }
        // No video memory for the page: stop before any entry names a tile (a zero page would let the
        // title run on contents the console never had). A frame page the GPU can never write is the
        // churn, so it comes from a frame-read heap: that is a read resolve, or a write resolve on a
        // page the title protects (read_only implies writable: served for reading, its tile never
        // taken). Any tile the GPU may write comes from the other pinned heaps, and a later write
        // upgrade keeps the tile the page already has.
        const bool frame_read = (key & FRAME_KEY) && (!writable || read_only);
#ifdef SLUDGE_ON_TAKEN_TEST
        // The integration test's --fail-page mode injects the failure through this same expression; the
        // short-circuit means no allocation is attempted when it is set.
        const bool fail_page = test_fail_page;
#else
        const bool fail_page = false;
#endif
        if (fail_page || !(frame_read ? gpu_tiles_alloc_frame_read(&u->tile)
                                      : gpu_tiles_alloc(GPU_TILE_DOMAIN_PT, 1, &u->tile)))
            FATAL("out of video memory mapping the page table page at 0x%llx", va);
        g_pt.tile_owner[u->tile] = key;
        g_pt.tiles += GPU_TILE_SIZE;
        g_pt.tile_generation++; // deferred zeros check it for a tile that appeared meanwhile
        if (key & FRAME_KEY)
            g_pt.frame_tiles += GPU_TILE_SIZE;
        // A frame may show at other addresses the CPU reaches (titles write through a CPU view and let
        // the GPU read through another): watching and taking go by the frame, and cover those.
        bool cpu = (range.flags & MEM_RANGE_CPU_ACCESS) || (key & FRAME_KEY);
        bool host = (key & FRAME_KEY) || (range.flags & MEM_RANGE_SECTION);
        bool gpu_local = (range.flags & MEM_RANGE_GPU_LOCAL) != 0;
        u->flags = (u->flags & ~(UNIT_TAKEN | UNIT_WATCHED | UNIT_CPU | UNIT_HOST | UNIT_RETURNING | UNIT_GPU_LOCAL |
                                 UNIT_ROUTE_MASK | UNIT_HOST_CURRENT)) |
                   UNIT_DIRTY | UNIT_FRESH | (cpu ? UNIT_CPU : 0) | (host ? UNIT_HOST : 0) |
                   (gpu_local ? UNIT_GPU_LOCAL : 0) | ((route_reason & 7u) << UNIT_ROUTE_SHIFT);
        u->write_4k = 0;
        u->taken_4k = 0;
        // Memory the CPU can't reach costs no faults: its tile is kept current whole. So is that of a unit
        // GPU work wrote before (it stays writable) while its write extent isn't known again (write_4k 0
        // stands for the whole page, which is taken then).
        u->reach_4k = cpu && !(u->flags & UNIT_WRITABLE) ? reach : 0xFFFFu;
        u->fill_4k = 0;
        u->watch_4k = 0;
        u->armed_4k = 0;
        set_watch_splits(u, PT_WATCH_COARSE); // until the CPU writes it (see Watch layouts)
        u->flags |= UNIT_WATCH_NEW;
        g_pt.tile_reach_4k[u->tile] = u->reach_4k;
        _WriteBarrier(); // before any entry names the tile
        list_unit(u, key);
    } else {
        if (range.flags & MEM_RANGE_GPU_LOCAL)
            u->flags |= UNIT_GPU_LOCAL;
        if ((u->flags & UNIT_CPU) && !(u->flags & UNIT_WATCHED))
            list_unit(u, key); // its watch ended unseen (other frames were mapped where it was): armed again
        if (widen_reach(u, reach))
            list_unit(u, key);
    }
    if (u->eager && (key & FRAME_KEY) && eager_va(u) != va) {
        // The frame shows at another GPU address too: writes there find no eager entry.
        demote_eager(u);
        list_unit(u, key);
    }
    // The address this unit is reached at, now that the page names its tile (a page served as zeros and
    // deferred returns above with none: nothing holds that mapping yet).
    if (!u->va)
        u->va = va;
    if (writable && !read_only)
        mark_writable(u, key, subpage_mask_4k(va, req_va, req_size));
    bool write_served = (u->flags & UNIT_WRITABLE) || read_only;
    bool partial = (u->flags & UNIT_WRITABLE) && !read_only && u->write_4k != 0xFFFFu;
    set_entry(index, page,
              (u->tile + 1) | (write_served ? PT_ENTRY_WRITABLE : 0) |
                  (partial ? PT_ENTRY_PARTIAL_WRITE : 0) |
                  (u->reach_4k != 0xFFFFu ? PT_ENTRY_PARTIAL_READ : 0) | pin_bit);
    return true;
}

static void fill_address(u32 index, u64 address, GpuAddress* out) {
    const Segment& s = g_pt.segments[index];
    u64 offset = address - ((u64)index << PT_SEGMENT_SHIFT);
    out->buffer = s.buffer;
    out->offset = offset;
    out->desktop_address = s.desktop_address + offset;
    out->available = PT_SEGMENT_SIZE - offset;
    out->permanent = true;
}

// Whether the page tables serve page `entry` for `access` as they are.
static bool page_ready(u32 entry, GpuAccess access) {
    u32 value = entry & PT_ENTRY_VALUE;
    if (!entry || value == PT_ENTRY_STALE || value == PT_ENTRY_WINDOW || value == PT_ENTRY_PREFER_WINDOW)
        return false;
    return access == GPU_READ || (entry & PT_ENTRY_WRITABLE);
}

// Lock-free fast-path check for an access of the whole page: partial-write tiles re-enter under g_pt.lock
// on GPU_WRITE so a new write view hitting a different 4 KiB sub-page within the same 64 KiB unit widens
// `write_4k`, and partial-read tiles always do, to widen their reach to the whole page (see Reach).
static bool page_ready_fast(u32 entry, GpuAccess access) {
    if (!page_ready(entry, access) || (entry & PT_ENTRY_PARTIAL_READ))
        return false;
    return access == GPU_READ || !(entry & PT_ENTRY_PARTIAL_WRITE);
}

// Lock-free fast-path check for a request [req_va, req_va + req_size) (`bounded`: that and nothing more of
// the page, see Reach): for PARTIAL_WRITE tiles on GPU_WRITE, and PARTIAL_READ tiles on bounded requests,
// verifies via tile_reuse_seq seqlock that the tile's mirrored write_4k and reach_4k masks already cover
// all 4 KiB sub-pages touched in `page`, avoiding g_pt.lock. An unbounded request of a PARTIAL_READ tile
// takes the lock.
static inline bool page_ready_fast_at(const volatile u32* entries, u32 page, u32 entry, GpuAccess access,
                                      u64 segment_base, u64 req_va, u64 req_size, bool bounded) {
    if (!page_ready(entry, access))
        return false;
    bool check_write = access == GPU_WRITE && (entry & PT_ENTRY_PARTIAL_WRITE);
    bool check_read = (entry & PT_ENTRY_PARTIAL_READ) != 0;
    if (!check_write && !check_read)
        return true;
    if (check_read && !bounded)
        return false;
    u32 tile = pt_entry_tile(entry);
    if (tile >= g_pt.entries.tiles)
        return false;
    u64 page_va = segment_base + ((u64)page << MEM_PAGE_SHIFT);
    u16 need = pt_subpage_mask_4k(page_va, req_va, req_size);
    if (!need)
        return false;
    LONG64 seq1 = *(const volatile LONG64*)&g_pt.tile_reuse_seq;
    if (seq1 & 1)
        return false;
    _ReadBarrier();
    if (entries[page] != entry)
        return false;
    _ReadBarrier();
    u16 w4k = check_write ? g_pt.tile_write_4k[tile] : need;
    u16 r4k = check_read ? g_pt.tile_reach_4k[tile] : need;
    if ((w4k & need) != need || (r4k & need) != need)
        return false;
    _ReadBarrier();
    LONG64 seq2 = *(const volatile LONG64*)&g_pt.tile_reuse_seq;
    return seq2 == seq1;
}

static bool translate(u64 address, u64 size, GpuAccess access, GpuAddress* out, bool* out_page_table,
                      bool reads_window, bool escape_window, bool pin_view = false,
                      bool* out_pt_pinned = nullptr, bool route_pin = false, bool bounded = false);

void gpu_page_tables_tracked_writes(bool on) {
    g_tracked_writes.set(on ? 1 : 0);
}

// Whether writes that note nothing in eager units' bits may reach the page at `va`.
static bool untracked_page(u64 va) {
    u64 granule = va >> PT_SEGMENT_SHIFT;
    const volatile long* bits = granule < PT_MAX_SEGMENTS ? g_untracked[granule] : nullptr;
    u32 page = (u32)((va >> MEM_PAGE_SHIFT) & ((1u << (PT_SEGMENT_SHIFT - MEM_PAGE_SHIFT)) - 1));
    return bits && (bits[page / 32] >> (page % 32) & 1);
}

// Marks the pages of [address, address + size) as reached by writes that note nothing, making units there
// lazy again if they were eager (rarely: only the first such write to a page gets here).
static void note_untracked(u64 address, u64 size) {
    if (!g_pt.live)
        return;
    u64 end = address + (size ? size : 1);
    bool any_new = false;
    for (u64 va = ALIGN_DOWN(address, MEM_PAGE_SIZE); va < end; va += MEM_PAGE_SIZE) {
        u64 granule = va >> PT_SEGMENT_SHIFT;
        if (granule >= PT_MAX_SEGMENTS)
            break;
        volatile long* bits = g_untracked[granule];
        if (!bits) {
            long* made = (long*)calloc(UNTRACKED_GRANULE_WORDS, sizeof(long));
            if (!made)
                return;
            bits = (volatile long*)InterlockedCompareExchangePointer((void* volatile*)&g_untracked[granule], made,
                                                                     nullptr);
            if (bits)
                free(made);
            else
                bits = made;
        }
        u32 page = (u32)((va >> MEM_PAGE_SHIFT) & ((1u << (PT_SEGMENT_SHIFT - MEM_PAGE_SHIFT)) - 1));
        long bit = 1l << (page % 32);
        if (!(bits[page / 32] & bit) && !(InterlockedOr(&bits[page / 32], bit) & bit))
            any_new = true;
    }
    if (!any_new || !gpu_eager_available())
        return;
    AcquireSRWLockExclusive(&g_pt.lock);
    for (u64 va = ALIGN_DOWN(address, MEM_PAGE_SIZE); va < end; va += MEM_PAGE_SIZE) {
        u64 key = 0;
        Unit* u = tiled_unit_at(va, &key);
        if (u && u->eager) {
            demote_eager(u);
            if (u->flags & UNIT_CPU)
                list_unit(u, key);
        }
    }
    ReleaseSRWLockExclusive(&g_pt.lock);
}

void gpu_page_tables_note_untracked(u64 address, u64 size) {
    note_untracked(address, size);
}

bool gpu_translate(u64 address, u64 size, GpuAccess access, GpuAddress* out, bool* out_page_table,
                   bool escape_window, bool reads_window, bool pin_view, bool* out_pt_pinned,
                   bool route_pin, bool bounded) {
    if (access == GPU_WRITE && !g_tracked_writes.get())
        note_untracked(address, size);
    return translate(address, size, access, out, out_page_table, reads_window, escape_window, pin_view,
                     out_pt_pinned, route_pin, bounded);
}

bool gpu_page_tables_view_pin(u64 address, u64 size) {
    if (!g_pt.live)
        return false;
    size = size ? size : 1;
    u64 index = address >> PT_SEGMENT_SHIFT;
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    if (index >= PT_MAX_SEGMENTS || address + size < address ||
        address + size > segment_base + PT_SEGMENT_SIZE)
        return false;
    if (!*(ID3D12Resource* const volatile*)&g_pt.segments[index].buffer)
        return false;
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((address + size - 1 - segment_base) >> MEM_PAGE_SHIFT);
    view_refs_add(g_pt.view_refs[index], (u32)index, first, last, 1);
    return true;
}

void gpu_page_tables_view_unpin_n(u64 address, u64 size, u32 count) {
    if (!g_pt.live || !count)
        return;
    size = size ? size : 1;
    u64 index = address >> PT_SEGMENT_SHIFT;
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    if (index >= PT_MAX_SEGMENTS || address + size < address ||
        address + size > segment_base + PT_SEGMENT_SIZE)
        return;
    if (!*(ID3D12Resource* const volatile*)&g_pt.segments[index].buffer)
        return;
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((address + size - 1 - segment_base) >> MEM_PAGE_SHIFT);
    view_refs_add(g_pt.view_refs[index], (u32)index, first, last, -(LONG)count);
}

void gpu_page_tables_view_unpin(u64 address, u64 size) {
    gpu_page_tables_view_unpin_n(address, size, 1);
}

GpuPtFastKind gpu_page_tables_classify_fast(u64 address, u64 size, GpuAccess access, LONG pin_delta,
                                            GpuAddress* out) {
    if (!g_pt.live || !size)
        return GPU_PT_FAST_UNKNOWN;
    if (access == GPU_WRITE && !g_tracked_writes.get())
        return GPU_PT_FAST_UNKNOWN;
    u64 index = address >> PT_SEGMENT_SHIFT;
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    if (index >= PT_MAX_SEGMENTS || address + size < address ||
        address + size > segment_base + PT_SEGMENT_SIZE)
        return GPU_PT_FAST_UNKNOWN;
    Segment& s = g_pt.segments[index];
    ID3D12Resource* seg_buf = *(ID3D12Resource* const volatile*)&s.buffer;
    if (!seg_buf)
        return GPU_PT_FAST_UNKNOWN;
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((address + size - 1 - segment_base) >> MEM_PAGE_SHIFT);
    const volatile u32* entries = g_pt.entries.segments[index];
    bool ready = true, windowed = true;
    for (u32 p = first; (ready || windowed) && p <= last; p++) {
        u32 entry = entries[p];
        ready = ready && page_ready_fast_at(entries, p, entry, access, segment_base, address, size, false);
        windowed = windowed && (entry & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW;
    }
    if (ready) {
        if (pin_delta > 0) {
            SegmentViewRefs* vr = g_pt.view_refs[index];
            view_refs_add(vr, (u32)index, first, last, pin_delta);
            for (u32 p = first; p <= last; p++) {
                u32 entry = entries[p];
                if (!page_ready_fast_at(entries, p, entry, access, segment_base, address, size, false)) {
                    view_refs_add(vr, (u32)index, first, last, -pin_delta);
                    return GPU_PT_FAST_UNKNOWN;
                }
            }
        }
        u64 offset = address - segment_base;
        out->buffer = seg_buf;
        out->offset = offset;
        out->desktop_address = s.desktop_address + offset;
        out->available = PT_SEGMENT_SIZE - offset;
        out->permanent = true;
        return GPU_PT_FAST_READY;
    }
    return windowed ? GPU_PT_FAST_WINDOW : GPU_PT_FAST_UNKNOWN;
}

bool gpu_page_tables_try_pin(u64 address, u64 size, GpuAccess access, GpuAddress* out) {
    if (!g_pt.live)
        return false;
    if (access == GPU_WRITE && !g_tracked_writes.get())
        note_untracked(address, size);
    size = size ? size : 1;
    u64 index = address >> PT_SEGMENT_SHIFT;
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    if (index >= PT_MAX_SEGMENTS || address + size < address ||
        address + size > segment_base + PT_SEGMENT_SIZE)
        return false;
    Segment& s = g_pt.segments[index];
    ID3D12Resource* seg_buf = *(ID3D12Resource* const volatile*)&s.buffer;
    if (!seg_buf)
        return false;
    SegmentViewRefs* vr = g_pt.view_refs[index];
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((address + size - 1 - segment_base) >> MEM_PAGE_SHIFT);
    view_refs_add(vr, (u32)index, first, last, 1);
    const volatile u32* entries = g_pt.entries.segments[index];
    for (u32 p = first; p <= last; p++) {
        u32 entry = entries[p];
        if (!page_ready_fast_at(entries, p, entry, access, segment_base, address, size, false)) {
            view_refs_add(vr, (u32)index, first, last, -1);
            return false;
        }
    }
    if (out) {
        u64 offset = address - segment_base;
        out->buffer = seg_buf;
        out->offset = offset;
        out->desktop_address = s.desktop_address + offset;
        out->available = PT_SEGMENT_SIZE - offset;
        out->permanent = true;
    }
    return true;
}

void gpu_page_tables_segment_pin(ID3D12Resource* segment_buffer, u64 offset, u64 size, bool add) {
    if (!g_pt.live || !segment_buffer || !size || offset >= PT_SEGMENT_SIZE)
        return;
    u32 n_active = (u32) * (const volatile long*)&g_pt.active_segment_count;
    _ReadBarrier();
    u32 index = PT_MAX_SEGMENTS;
    for (u32 k = 0; k < n_active; k++) {
        u32 seg = g_pt.active_segments[k];
        if (*(ID3D12Resource* const volatile*)&g_pt.segments[seg].buffer == segment_buffer) {
            index = seg;
            break;
        }
    }
    if (index >= PT_MAX_SEGMENTS)
        return;
    u64 end = offset + size;
    if (end < offset || end > PT_SEGMENT_SIZE)
        end = PT_SEGMENT_SIZE;
    u32 first = (u32)(offset >> MEM_PAGE_SHIFT);
    u32 last = (u32)((end - 1) >> MEM_PAGE_SHIFT);
    view_refs_add(g_pt.view_refs[index], index, first, last, add ? 1 : -1);
}

// `reads_window`: memory the CPU uses is windowed for reads too (see gpu_page_tables_route). `bounded`: the
// access reaches [address, address + size) and nothing more of its pages (see Reach).
static bool translate(u64 address, u64 size, GpuAccess access, GpuAddress* out, bool* out_page_table,
                      bool reads_window, bool escape_window, bool pin_view, bool* out_pt_pinned,
                      bool route_pin, bool bounded) {
    if (out_page_table)
        *out_page_table = false;
    if (out_pt_pinned)
        *out_pt_pinned = false;
    bounded = bounded && size != 0; // an access of unknown size reaches the whole page
    size = size ? size : 1;
    u64 index = address >> PT_SEGMENT_SHIFT;
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    if (!g_pt.live || index >= PT_MAX_SEGMENTS || address + size < address ||
        address + size > segment_base + PT_SEGMENT_SIZE) {
        LOG_W_ONCE("gpu", "GPU access 0x%llx+0x%llx is outside the page tables", address, size);
        return false;
    }
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((address + size - 1 - segment_base) >> MEM_PAGE_SHIFT);
    Segment& s = g_pt.segments[index];
    ID3D12Resource* seg_buf = s.buffer;
    bool ready = seg_buf != nullptr, windowed = ready;
    if (ready) {
        const volatile u32* entries = g_pt.entries.segments[index];
        for (u32 p = first; (ready || windowed) && p <= last; p++) {
            u32 entry = entries[p];
            ready = ready &&
                    page_ready_fast_at(entries, p, entry, access, segment_base, address, size, bounded) &&
                    (!route_pin || (entry & PT_ENTRY_ROUTE_PIN));
            windowed = windowed && (entry & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW;
        }
    }
    if (ready) {
        bool fast_ok = true;
        if (pin_view) {
            SegmentViewRefs* vr = g_pt.view_refs[index];
            view_refs_add(vr, (u32)index, first, last, 1);
            // Dekker barrier against stale_page clearing an unreferenced PT_ENTRY_EMPTY to 0:
            // re-read entries after the full atomic barrier; roll back and take g_pt.lock on any change.
            const volatile u32* entries = g_pt.entries.segments[index];
            for (u32 p = first; p <= last; p++) {
                u32 entry = entries[p];
                if (!page_ready_fast_at(entries, p, entry, access, segment_base, address, size, bounded) ||
                    (route_pin && !(entry & PT_ENTRY_ROUTE_PIN))) {
                    fast_ok = false;
                    break;
                }
            }
            if (!fast_ok)
                view_refs_add(vr, (u32)index, first, last, -1);
            else if (out_pt_pinned)
                *out_pt_pinned = true;
        }
        if (fast_ok) {
            u64 offset = address - segment_base;
            out->buffer = seg_buf;
            out->offset = offset;
            out->desktop_address = s.desktop_address + offset;
            out->available = PT_SEGMENT_SIZE - offset;
            out->permanent = true;
            if (out_page_table)
                *out_page_table = true;
            return true;
        }
    }
    if (windowed) {
        // Escaped mode: the exact window returned is marked escaped atomically (incl. first creation);
        // the caller owns the reference. Borrowed mode keeps the lockless snapshot path.
        if (escape_window ? gpu_window_translate_escaped(address, size, false, out)
                          : gpu_translate_contiguous(address, size, false, out))
            return true;
        if (gpu_translate_bound_physical(address, size, false, out))
            return true;
    }

    // Routed once per page, and for good: views made of either kind of address stay valid.
    AcquireSRWLockExclusive(&g_pt.lock);
    bool ok = s.buffer || create_segment((u32)index);
    bool any_tiled = false;
    for (u32 p = first; ok && p <= last; p++)
        any_tiled |= page_entry(&g_pt.entries, (u32)index, p) != 0;
    any_tiled = ok && (any_tiled || range_tiled(address, size));
    // GPU work reads and writes title memory through tiles of video memory: reads of video memory, not
    // of system memory across the bus, which left the GPU waiting on memory most of the time. The CPU gets
    // pages GPU work wrote copied back when it reaches them, and pages it keeps reaching are kept in step
    // with their tiles on the GPU's timeline instead (gpu/eager_units.h).
    u32 route_reason = any_tiled ? ROUTE_ANY_TILED : ROUTE_OTHER;
    u64 bad_va = 0;
    bool crossed_range = false;
    // Pre-validate that [address, address + size) stays within a single graphics memory range before
    // mutating any page (an invalid or oversized access must not route pages of an adjacent range).
    if (ok) {
        MemRange mr;
        if (!mem_query_range((const void*)address, &mr) || !(mr.flags & MEM_RANGE_GPU)) {
            bad_va = segment_base + ((u64)first << MEM_PAGE_SHIFT);
            ok = false;
        } else {
            u64 range_end = (u64)mr.base + mr.size;
            if (address + size > range_end) {
                bad_va = range_end;
                crossed_range = true;
                ok = false;
            }
        }
    }
    for (u32 p = first; ok && p <= last; p++) {
        u32 entry = page_entry(&g_pt.entries, (u32)index, p);
        if (page_ready_fast(entry, access)) {
            if (route_pin && !(entry & PT_ENTRY_ROUTE_PIN))
                page_entries_set(&g_pt.entries, (u32)index, p, entry | PT_ENTRY_ROUTE_PIN);
            continue;
        }
        u32 tile = pt_entry_tile(entry);
        u64 key = tile != GPU_NO_TILE ? g_pt.tile_owner[tile] : 0;
        Unit* u = key && page_ready(entry, access) ? unit_of(key) : nullptr;
        if (u && u->tile == tile) {
            // A partial tile: the writes widen its write mask, and the access its reach (an unbounded one
            // to the whole page); then the entry says what the unit covers now. Other entries naming the
            // tile keep their flags until they are translated again.
            u32 pin_bit = (route_pin || (entry & PT_ENTRY_ROUTE_PIN)) ? PT_ENTRY_ROUTE_PIN : 0;
            u32 next = entry | pin_bit;
            u64 pva = segment_base + ((u64)p << MEM_PAGE_SHIFT);
            u16 mask = subpage_mask_4k(pva, address, size);
            if (widen_reach(u, bounded && mask ? mask : 0xFFFFu))
                list_unit(u, key);
            // Without the partial-write bit a write is served as it is: the unit's writes reach the whole
            // page already, or the title made it GPU read-only (resolve_page), which marks nothing.
            if (access == GPU_WRITE && (entry & PT_ENTRY_PARTIAL_WRITE))
                mark_writable(u, key, mask);
            if (u->write_4k == 0xFFFFu)
                next &= ~PT_ENTRY_PARTIAL_WRITE;
            if (u->reach_4k == 0xFFFFu)
                next &= ~PT_ENTRY_PARTIAL_READ;
            if ((next ^ entry) & (PT_ENTRY_PARTIAL_WRITE | PT_ENTRY_PARTIAL_READ))
                set_entry((u32)index, p, next); // the address directory publishes the page once it's whole
            else if (next != entry)
                page_entries_set(&g_pt.entries, (u32)index, p, next);
            continue;
        }
        // Not served as it is (or a mapped tile whose unit is gone, which resolving maps again).
        ok = resolve_page((u32)index, p, access == GPU_WRITE, route_reason, address, size, route_pin,
                          bounded);
        if (!ok)
            bad_va = segment_base + ((u64)p << MEM_PAGE_SHIFT);
    }
    if (ok) {
        if (pin_view) {
            view_refs_add(g_pt.view_refs[index], (u32)index, first, last, 1);
            if (out_pt_pinned)
                *out_pt_pinned = true;
        }
        fill_address((u32)index, address, out);
        if (out_page_table)
            *out_page_table = true;
    }
    ReleaseSRWLockExclusive(&g_pt.lock);
    if (!ok && bad_va) {
        static volatile long s_invalid_gpu_logs = 0;
        long n = InterlockedIncrement(&s_invalid_gpu_logs);
        if (n <= 16 || (n & (n - 1)) == 0)
            LOG_E("gpu", "GPU access 0x%llx+0x%llx reaches 0x%llx, which %s (count=%ld)", address, size,
                  bad_va, crossed_range ? "crosses past its graphics memory range" : "isn't graphics memory",
                  n);
    }
    return ok;
}

bool gpu_translate_reach(u64 address, u64 reach, GpuAccess access, GpuAddress* out, bool escape_window,
                         bool route_pin, bool* out_page_table, bool pin_view, u64* out_pin_base,
                         u64* out_pin_bytes) {
    if (out_page_table)
        *out_page_table = false;
    if (out_pin_base)
        *out_pin_base = 0;
    if (out_pin_bytes)
        *out_pin_bytes = 0;
    u64 first_page_va = ALIGN_DOWN(address, MEM_PAGE_SIZE);
    bool initial_pt = false;
    bool initial_pinned = false;
    if (!gpu_translate(address, 1, access, out, &initial_pt, escape_window, false, pin_view && reach <= 1,
                       &initial_pinned, route_pin))
        return false;
    if (out_page_table)
        *out_page_table = initial_pt;
    GpuAddress initial = *out; // possible escaped lease, released if a wider translate replaces it
    u64 index = address >> PT_SEGMENT_SHIFT;
    if (reach <= 1 || out->buffer != g_pt.segments[index].buffer) {
        if (initial_pinned) {
            if (out_pin_base)
                *out_pin_base = first_page_va;
            if (out_pin_bytes)
                *out_pin_bytes = MEM_PAGE_SIZE;
        }
        return true; // a window reaches the rest of its block
    }
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    u64 segment_end = segment_base + PT_SEGMENT_SIZE;
    u64 want_end = address + reach;
    if (want_end < address || want_end > segment_end)
        want_end = segment_end;
    want_end = page_origins_reach_end(address, want_end);
    const volatile u32* entries = g_pt.entries.segments[index];
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((want_end - 1 - segment_base) >> MEM_PAGE_SHIFT);
    // Fast lock-free scan: if every page in [address, want_end) up to the first windowed page is already
    // ready for `access`, no page needs resolving and `out` already covers the segment tail without
    // acquiring g_mem.range_lock (mem_query_range) or g_pt.lock.
    bool all_ready = access == GPU_READ || page_ready_fast(entries[first], access);
    u32 ready_last = first;
    for (u32 p = first + 1; all_ready && p <= last; p++) {
        u32 entry = entries[p];
        if ((entry & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW)
            break;
        if (!page_ready_fast(entry, access) || (route_pin && !pt_entry_route_satisfied(entry)))
            all_ready = false;
        else
            ready_last = p;
    }
    if (all_ready) {
        if (!pin_view)
            return true;
        SegmentViewRefs* vr = g_pt.view_refs[index];
        view_refs_add(vr, (u32)index, first, ready_last, 1);
        // Dekker barrier against stale_page clearing an unreferenced PT_ENTRY_EMPTY to 0:
        // verify every page in [first, ready_last] after the atomic increment, rolling back on change.
        bool fast_ok = true;
        for (u32 p = first; p <= ready_last; p++) {
            u32 entry = entries[p];
            if (!page_ready_fast(entry, access) || (route_pin && !pt_entry_route_satisfied(entry))) {
                fast_ok = false;
                break;
            }
        }
        if (fast_ok) {
            if (out_pin_base)
                *out_pin_base = first_page_va;
            if (out_pin_bytes)
                *out_pin_bytes = (u64)(ready_last - first + 1) << MEM_PAGE_SHIFT;
            return true;
        }
        view_refs_add(vr, (u32)index, first, ready_last, -1);
    }
    MemRange range;
    if (!mem_query_range((const void*)address, &range)) {
        if (!pin_view)
            return true;
        if (!gpu_translate(address, 1, access, out, &initial_pt, escape_window, false, true, &initial_pinned,
                           route_pin)) {
            if (escape_window && !initial.permanent && initial.buffer)
                initial.buffer->Release();
            return false;
        }
        if (escape_window && !initial.permanent && initial.buffer != out->buffer && initial.buffer)
            initial.buffer->Release();
        if (out_page_table)
            *out_page_table = initial_pt;
        if (initial_pinned) {
            if (out_pin_base)
                *out_pin_base = first_page_va;
            if (out_pin_bytes)
                *out_pin_bytes = MEM_PAGE_SIZE;
        }
        return true;
    }
    u64 end = want_end;
    u64 range_end = (u64)range.base + range.size;
    end = end < range_end ? end : range_end;
    // Pages windows serve stay theirs (views over them see title memory).
    // `out->buffer == g_pt.segments[index].buffer` above guarantees segment `index` exists and its entry
    // array was published before `s.buffer` (never freed).
    for (u64 va = first_page_va + MEM_PAGE_SIZE; va < end; va += MEM_PAGE_SIZE) {
        u32 page = (u32)((va - (index << PT_SEGMENT_SHIFT)) >> MEM_PAGE_SHIFT);
        if ((entries[page] & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW) {
            end = va;
            break;
        }
    }
    // The reach is a guess and root views have no bounds: writes take whole pages from the view on, as
    // they did before writes were tracked by 4 KiB sub-page, so none past the guess within its last page
    // goes untracked.
    if (access == GPU_WRITE) {
        u64 page_end = ALIGN_UP(end, MEM_PAGE_SIZE);
        end = page_end < range_end ? page_end : range_end;
        end = end < segment_end ? end : segment_end;
    }
    GpuAddress wide;
    bool wide_pt = false;
    bool wide_pinned = false;
    u64 wide_bytes = end > address ? (end - address) : 1;
    bool try_wide =
        (end > address + 1 && (end > first_page_va + MEM_PAGE_SIZE || access == GPU_WRITE)) || pin_view;
    bool wide_ok = try_wide && gpu_translate(address, wide_bytes, access, &wide, &wide_pt, escape_window,
                                             false, pin_view, &wide_pinned, route_pin);
    if (!wide_ok && (access == GPU_WRITE || pin_view)) {
        // At least the rest of the view's first page (or byte 0 for a read pin).
        u64 first_end = first_page_va + MEM_PAGE_SIZE;
        wide_bytes = access == GPU_WRITE ? (first_end - address) : 1;
        wide_ok = gpu_translate(address, wide_bytes, access, &wide, &wide_pt, escape_window, false, pin_view,
                                &wide_pinned, route_pin);
    }
    if (wide_ok) {
        if (escape_window && !initial.permanent && initial.buffer != wide.buffer && initial.buffer)
            initial.buffer->Release();
        *out = wide;
        if (out_page_table)
            *out_page_table = wide_pt;
        if (wide_pinned) {
            u64 pin_end = ALIGN_UP(address + wide_bytes, MEM_PAGE_SIZE);
            if (out_pin_base)
                *out_pin_base = first_page_va;
            if (out_pin_bytes)
                *out_pin_bytes = pin_end - first_page_va;
        }
        return true;
    }
    if (pin_view) {
        if (escape_window && !initial.permanent && initial.buffer)
            initial.buffer->Release();
        return false;
    }
    return true;
}

bool gpu_translate_current_runs(u64 address, u64 size, GpuReadRun* runs, u32 capacity, u32* count,
                                bool* needs_flush, bool allow_window_only) {
    if (count)
        *count = 0;
    if (needs_flush)
        *needs_flush = false;
    size = size ? size : 1;
    if (!runs || !capacity || address + size < address)
        return false;
    const u64 end = address + size;
    const u64 index = address >> PT_SEGMENT_SHIFT;
    const u64 segment_base = index << PT_SEGMENT_SHIFT;
    if (!g_pt.live || index >= PT_MAX_SEGMENTS || end > segment_base + PT_SEGMENT_SIZE)
        return false;
    const u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    const u32 last = (u32)((end - 1 - segment_base) >> MEM_PAGE_SHIFT);
    if (first == last && !allow_window_only) // a split needs at least two pages
        return false;
    MemRange range;
    if (!mem_query_range((const void*)address, &range) ||
        (range.flags & (MEM_RANGE_GPU | MEM_RANGE_PLACEHOLDER)) !=
            (MEM_RANGE_GPU | MEM_RANGE_PLACEHOLDER) ||
        end > (u64)range.base + range.size)
        return false;

    AcquireSRWLockShared(&g_pt.lock);
    auto fail = [&]() -> bool {
        ReleaseSRWLockShared(&g_pt.lock);
        return false;
    };
    const bool have_segment = g_pt.segments[index].buffer != nullptr;
    if (!have_segment && !allow_window_only)
        return fail();

    u32 stored = 0;
    bool any_pt = false, any_window = false, any_newer = false;
    for (u32 p = first; p <= last; p++) {
        const u64 page_va = segment_base + ((u64)p << MEM_PAGE_SHIFT);
        const u64 start = page_va < address ? address : page_va;
        u64 stop = page_va + MEM_PAGE_SIZE;
        if (stop > end)
            stop = end;
        const u64 bytes = stop - start;
        u64 pfn = MEM_INVALID_PFN;
        if (!mem_frames_at((const void*)page_va, 1, &pfn) || pfn == MEM_INVALID_PFN)
            return fail();
        const u32 generation = mem_physical_generation(pfn);
        if (!generation)
            return fail();
        const u64 id = pfn >> MEM_PAGE_NUMBER_SHIFT;
        Unit* u = id < g_pt.frame_count ? &g_pt.frames[id] : nullptr;
        const u32 entry = have_segment ? page_entry(&g_pt.entries, (u32)index, p) : 0;
        GpuReadRun run = {};
        run.bytes = bytes;
        if (u && u->tile != GPU_NO_TILE) {
            const u32 tile = u->tile;
            // A partial tile is stale outside its reach (see Reach): the caller reads the page otherwise.
            if (!have_segment || pt_entry_tile(entry) != tile ||
                g_pt.tile_owner[tile] != (FRAME_KEY | id) || !page_ready(entry, GPU_READ) ||
                (entry & PT_ENTRY_PARTIAL_READ))
                return fail();
            fill_address((u32)index, start, &run.address);
            run.page_table = true;
            any_pt = true;
            any_newer = any_newer || unit_gpu_newer(u);
        } else {
            const u32 value = entry & PT_ENTRY_VALUE;
            const bool windowed = value == PT_ENTRY_WINDOW || value == PT_ENTRY_PREFER_WINDOW;
            if ((value != 0 && !windowed) || mem_any_pending((const void*)start, bytes))
                return fail();
            u8* host = mem_physical_bound_ptr(pfn);
            GpuAddress bound = {};
            if (!host || !gpu_window_open_frame(host, &bound))
                return fail();
            const u64 shift = start - page_va;
            bound.offset += shift;
            bound.desktop_address += shift;
            bound.available -= shift;
            if (bound.available < bytes)
                return fail();
            run.address = bound;
            run.page_table = false;
            any_window = true;
        }
        // The lookup may have slept: the page must still show the same frame, tile or window alike.
        u64 after = MEM_INVALID_PFN;
        if (!mem_frames_at((const void*)page_va, 1, &after) || after != pfn ||
            mem_physical_generation(after) != generation)
            return fail();
        if (stored && runs[stored - 1].page_table == run.page_table &&
            runs[stored - 1].address.buffer == run.address.buffer &&
            runs[stored - 1].address.offset + runs[stored - 1].bytes == run.address.offset &&
            runs[stored - 1].address.desktop_address + runs[stored - 1].bytes ==
                run.address.desktop_address &&
            runs[stored - 1].address.available >= runs[stored - 1].bytes + run.bytes) {
            runs[stored - 1].bytes += run.bytes;
        } else if (stored < capacity) {
            runs[stored++] = run;
        } else {
            return fail();
        }
    }
    const bool mixed = any_pt && any_window && any_newer;
    const bool window_only = !any_pt && any_window && allow_window_only;
    if (!mixed && !window_only)
        return fail();
    if (count)
        *count = stored;
    if (needs_flush)
        *needs_flush = mixed;
    ReleaseSRWLockShared(&g_pt.lock);
    return true;
}

bool gpu_translate_current(u64 address, u64 size, GpuAddress* out, bool* out_page_table, bool allow_ro_pt,
                           bool* out_needs_flush) {
    if (out_page_table)
        *out_page_table = false;
    if (out_needs_flush)
        *out_needs_flush = false;
    size = size ? size : 1;
    u64 index = address >> PT_SEGMENT_SHIFT;
    bool any_gpu_newer = false;
    bool all_mapped = false;
    bool any_dirty = false;
    bool any_zero = false;
    if (g_pt.live && index < PT_MAX_SEGMENTS &&
        address + size <= (index << PT_SEGMENT_SHIFT) + PT_SEGMENT_SIZE) {
        u64 segment_base = index << PT_SEGMENT_SHIFT;
        u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
        u32 last = (u32)((address + size - 1 - segment_base) >> MEM_PAGE_SHIFT);
        AcquireSRWLockShared(&g_pt.lock);
        const Segment& s = g_pt.segments[index];
        all_mapped = s.buffer != nullptr;
        for (u32 p = first; s.buffer && p <= last; p++) {
            u32 entry = page_entry(&g_pt.entries, (u32)index, p);
            // A partial tile is stale outside its reach (see Reach): not read as it is.
            if (!page_ready(entry, GPU_READ) || (entry & PT_ENTRY_PARTIAL_READ)) {
                all_mapped = false;
            } else if ((entry & (PT_ENTRY_VALUE | PT_ENTRY_PARTIAL_WRITE)) == PT_ENTRY_LOGICAL_ZERO) {
                // Served as zeros through the unmapped page until a flush promotes it. Not clean: the
                // frame may have gained system memory (a CPU bind) whose contents the zeros would bypass.
                any_zero = true;
            } else {
                u32 tile = pt_entry_tile(entry);
                if (tile != GPU_NO_TILE) {
                    u64 key = g_pt.tile_owner[tile];
                    const Unit* u = key ? unit_of(key) : nullptr;
                    if (u) {
                        if (unit_gpu_newer(u)) {
                            any_gpu_newer = true;
                            break;
                        }
                        if (u->flags & (UNIT_DIRTY | UNIT_FRESH | UNIT_LISTED | UNIT_PARKED))
                            any_dirty = true;
                    }
                }
            }
        }
        if (!any_gpu_newer && !all_mapped)
            any_gpu_newer = range_tiled(address, size, true);
        if (!any_gpu_newer && allow_ro_pt && all_mapped && !any_dirty && !any_zero &&
            !pt_watch_inbox_pending() && g_pt.maps.count == 0) {
            fill_address((u32)index, address, out);
            if (out_page_table)
                *out_page_table = true;
            ReleaseSRWLockShared(&g_pt.lock);
            return true;
        }
        ReleaseSRWLockShared(&g_pt.lock);
    }
    // Pages served as zeros read right only until the flush promotes one whose frame gained memory or a
    // tile (a CPU bind's contents the zeros would bypass): they are never a clean direct span.
    if (any_gpu_newer || any_zero) {
        bool ok = gpu_translate(address, size, GPU_READ, out, out_page_table);
        if (ok && out_needs_flush && (!out_page_table || *out_page_table))
            *out_needs_flush = true;
        return ok;
    }
    // A window would back frames nothing has written (and pin them for the GPU) only to read zeros: the
    // caller reads title memory itself, taking zeros for them (see mem_any_pending). Nor does it open a
    // physical memory chunk's window, which would pin the whole chunk for good.
    if (mem_any_pending((const void*)address, size))
        return false;
    return gpu_translate_open(address, size, out);
}

bool gpu_page_tables_any_gpu_newer_tile(u64 address, u64 size) {
    if (!g_pt.live || !size)
        return false;
    if (address + size < address)
        return true;
    u64 index = address >> PT_SEGMENT_SHIFT;
    if (index >= PT_MAX_SEGMENTS || address + size > (index << PT_SEGMENT_SHIFT) + PT_SEGMENT_SIZE)
        return false;
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((address + size - 1 - segment_base) >> MEM_PAGE_SHIFT);
    bool any_newer = false;
    AcquireSRWLockShared(&g_pt.lock);
    const Segment& s = g_pt.segments[index];
    for (u32 p = first; s.buffer && !any_newer && p <= last; p++) {
        u32 entry = page_entry(&g_pt.entries, (u32)index, p);
        if (pt_entry_mapped(entry)) {
            u32 tile = pt_entry_tile(entry);
            u64 key = tile != GPU_NO_TILE ? g_pt.tile_owner[tile] : 0;
            if (unit_gpu_newer(key ? unit_of(key) : nullptr))
                any_newer = true;
        }
    }
    if (!any_newer)
        any_newer = range_tiled(address, size, true);
    ReleaseSRWLockShared(&g_pt.lock);
    return any_newer;
}

bool gpu_page_tables_is_window(u64 address, u64 size) {
    if (!g_pt.live || !size)
        return false;
    u64 index = address >> PT_SEGMENT_SHIFT;
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    if (index >= PT_MAX_SEGMENTS || address + size < address ||
        address + size > segment_base + PT_SEGMENT_SIZE)
        return false;
    ID3D12Resource* seg_buf = *(ID3D12Resource* const volatile*)&g_pt.segments[index].buffer;
    if (!seg_buf)
        return false;
    const volatile u32* entries = g_pt.entries.segments[index];
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((address + size - 1 - segment_base) >> MEM_PAGE_SHIFT);
    for (u32 p = first; p <= last; p++) {
        if ((entries[p] & PT_ENTRY_VALUE) != PT_ENTRY_WINDOW)
            return false;
    }
    return true;
}

bool gpu_page_tables_kept_whole(u64 address, u64 size) {
    if (!g_pt.live || !size)
        return true;
    u64 index = address >> PT_SEGMENT_SHIFT;
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    if (index >= PT_MAX_SEGMENTS || address + size < address ||
        address + size > segment_base + PT_SEGMENT_SIZE)
        return false;
    if (!*(ID3D12Resource* const volatile*)&g_pt.segments[index].buffer)
        return true; // nothing of the segment is tiled
    const volatile u32* entries = g_pt.entries.segments[index];
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((address + size - 1 - segment_base) >> MEM_PAGE_SHIFT);
    for (u32 p = first; p <= last; p++) {
        if (entries[p] & PT_ENTRY_PARTIAL_READ)
            return false;
    }
    return true;
}

bool gpu_page_tables_any_tiled(u64 address, u64 size) {
    if (!g_pt.live || !size)
        return false;
    if (address + size < address)
        return true;
    const u64 end = address + size;
    // A page lies in the segment starting in its granule and, except a granule's last page, in the
    // one before; either segment's entry may map its tile (as in directory_update).
    for (u64 va = ALIGN_DOWN(address, MEM_PAGE_SIZE); va < end;) {
        const u64 index = va >> PT_SEGMENT_SHIFT;
        for (u64 k = 0; k < 2 && k <= index; k++) {
            const u64 seg = index - k;
            if (seg >= PT_MAX_SEGMENTS)
                continue;
            if (!*(ID3D12Resource* const volatile*)&g_pt.segments[seg].buffer)
                continue;
            const volatile u32* entries = g_pt.entries.segments[seg];
            if (!entries)
                continue;
            const u64 off = va - (seg << PT_SEGMENT_SHIFT);
            if (off >= PT_SEGMENT_SIZE)
                continue;
            if (pt_entry_mapped(entries[(u32)(off >> MEM_PAGE_SHIFT)]))
                return true;
        }
        if (va > ~0ull - MEM_PAGE_SIZE)
            break;
        va += MEM_PAGE_SIZE;
    }
    return false;
}

bool gpu_page_tables_any_gpu_written(u64 address, u64 size) {
    if (!g_pt.live || !size)
        return false;
    u64 end = address + size;
    if (end < address)
        return true;
    u64 va_start = ALIGN_DOWN(address, MEM_PAGE_SIZE);
    u64 va_end = ALIGN_UP(end, MEM_PAGE_SIZE);
    u64 index = va_start >> PT_SEGMENT_SHIFT;
    if (index >= PT_MAX_SEGMENTS || va_end > (index << PT_SEGMENT_SHIFT) + PT_SEGMENT_SIZE)
        return true;
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    u32 first = (u32)((va_start - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((va_end - 1 - segment_base) >> MEM_PAGE_SHIFT);

    const Segment& seg = g_pt.segments[index];
    if (seg.buffer) {
        const volatile u32* entries = g_pt.entries.segments[index];
        for (u32 p = first; p <= last; p++) {
            u32 entry = entries[p];
            if ((entry & PT_ENTRY_WRITABLE) || (entry & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW)
                return true;
        }
    }
    if (gpu_window_overlaps(va_start, va_end - va_start))
        return true;

    u64 pfns[256];
    for (u64 va = va_start; va < va_end;) {
        MemRange range;
        if (!mem_query_range((const void*)va, &range)) {
            va += MEM_PAGE_SIZE;
            continue;
        }
        u64 range_end = (u64)range.base + range.size;
        u64 stop = va_end < range_end ? va_end : range_end;
        if (!(range.flags & (MEM_RANGE_GPU | MEM_RANGE_PLACEHOLDER))) {
            va = ALIGN_UP(stop, MEM_PAGE_SIZE);
            continue;
        }
        if (range.flags & MEM_RANGE_PLACEHOLDER) {
            while (va < stop) {
                u64 rem_pages = ((stop - va) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
                u64 batch = rem_pages < ARRAY_COUNT(pfns) ? rem_pages : ARRAY_COUNT(pfns);
                if (!mem_frames_at((const void*)va, batch, pfns)) {
                    va = ALIGN_UP(stop, MEM_PAGE_SIZE);
                    break;
                }
                for (u64 i = 0; i < batch; i++) {
                    u64 pfn = pfns[i];
                    if (pfn == MEM_INVALID_PFN)
                        continue;
                    u64 id = pfn >> MEM_PAGE_NUMBER_SHIFT;
                    if (id < g_pt.frame_count &&
                        *(const volatile u32*)&g_pt.frames[id].tile != GPU_NO_TILE &&
                        (*(const volatile u32*)&g_pt.frames[id].flags & UNIT_WRITABLE))
                        return true;
                    // Check whether this bound physical frame has another virtual alias covered by a GPU
                    // window. If its physical chunk has no open GPU window, no alias of the frame can overlap
                    // one.
                    if (u8* host_ptr = mem_physical_bound_ptr(pfn)) {
                        u32 ch = 0;
                        u64 ch_off = 0;
                        if (mem_linear_location(host_ptr, &ch, &ch_off) && gpu_window_chunk_open(ch)) {
                            u64 vas[8];
                            u32 n = mem_frame_addresses(pfn, vas, ARRAY_COUNT(vas));
                            if (n > 1) {
                                u64 page_va = va + (i << MEM_PAGE_SHIFT);
                                for (u32 k = 0; k < n && k < ARRAY_COUNT(vas); k++) {
                                    if (vas[k] != page_va && gpu_window_overlaps(vas[k], MEM_PAGE_SIZE))
                                        return true;
                                }
                            }
                        }
                    }
                }
                va += batch << MEM_PAGE_SHIFT;
            }
        } else {
            bool written = false;
            AcquireSRWLockShared(&g_pt.lock);
            SectionUnits* s = find_section(va);
            if (s) {
                u64 first_p = (va - s->base) >> MEM_PAGE_SHIFT;
                u64 last_p = ((stop - s->base) + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
                u64 sec_pages = s->size >> MEM_PAGE_SHIFT;
                if (last_p > sec_pages)
                    last_p = sec_pages;
                for (u64 p = first_p; p < last_p; p++) {
                    if (s->units[p].tile != GPU_NO_TILE && (s->units[p].flags & UNIT_WRITABLE)) {
                        written = true;
                        break;
                    }
                }
            }
            ReleaseSRWLockShared(&g_pt.lock);
            if (written)
                return true;
            va = ALIGN_UP(stop, MEM_PAGE_SIZE);
        }
    }
    return false;
}

// --- title memory changes ----------------------------------------------------------------------------

struct StaleRange {
    u64 base;
    u64 size;
};

// A page of a range whose mappings changed: if it was resolved, it becomes stale, and the unit it showed
// loses that entry. Watches over units shown in the range ended unreported (other frames are mapped there
// now): they're armed again elsewhere. Page tables lock held.
static void stale_page(void* context, u32 index, u32 page) {
    const StaleRange* r = (const StaleRange*)context;
    u32 entry = page_entry(&g_pt.entries, index, page);
    u32 value = entry & PT_ENTRY_VALUE;
    if (!entry || value == PT_ENTRY_STALE)
        return;
    if (value == PT_ENTRY_PREFER_WINDOW) {
        page_entries_set(&g_pt.entries, index, page, 0);
        return;
    }
    if (value == PT_ENTRY_WINDOW) {
        // Windows follow mappings themselves; the next access routes it again.
        page_entries_set(&g_pt.entries, index, page, 0);
        directory_mark(page_address(index, page));
        return;
    }
    if (value == PT_ENTRY_EMPTY) {
        // A page served as zeros is published in the address directory: a mapping change takes it out
        // again, whether it drops to nothing here or goes stale for the flush below.
        if ((entry & (PT_ENTRY_VALUE | PT_ENTRY_PARTIAL_WRITE)) == PT_ENTRY_LOGICAL_ZERO)
            directory_mark(page_address(index, page));
        if (!(entry & PT_ENTRY_ROUTE_PIN)) {
            // Dekker store-load barrier paired with translate()'s lock-free pin_view increment:
            // clear entry to 0 first, then check view_refs. If a live view pinned it concurrently,
            // restore PT_ENTRY_STALE and resolve at the next flush.
            page_entries_set(&g_pt.entries, index, page, 0);
            MemoryBarrier();
            if (!view_refs_is_pinned(g_pt.view_refs[index], page))
                return;
        }
    } else {
        u64 key = g_pt.tile_owner[value - 1];
        Unit* u = key ? unit_of(key) : nullptr;
        if (u) {
            if (u->eager) {
                u64 eva = eager_va(u);
                if (eva >= r->base && eva < r->base + r->size) {
                    demote_eager(u); // its eager entry names this address
                    if (u->flags & UNIT_CPU)
                        list_unit(u, key);
                }
            }
            if (u->va >= r->base && u->va < r->base + r->size) {
                demote_eager(u); // its entry names this address
                if (u->flags & UNIT_WATCHED)
                    watched_take(u->va);
                u->flags &= ~UNIT_WATCHED;
                u->watch_4k = 0;
                u->armed_4k = 0;
                u->va = 0; // another address is found for it
                if (u->flags & UNIT_CPU)
                    list_unit(u, key);
            }
        }
    }
    // The unit keeps its tile until the flush: resolved again then, the page may show it again.
    page_entries_set(&g_pt.entries, index, page,
                     PT_ENTRY_STALE | (entry & (PT_ENTRY_WRITABLE | PT_ENTRY_ROUTE_PIN)));
    g_pt.stale.push({index, page});
}

// Pages of [start, start + size) in every segment reaching them become stale. Page tables lock held.
static void stale_range(u64 start, u64 size) {
    StaleRange r = {start, size};
    page_entries_visit(&g_pt.entries, start, size, stale_page, &r);
}

static void drop_tile_visit(void* context, u32 index, u32 page) {
    u32 tile = *(const u32*)context;
    u32 entry = page_entry(&g_pt.entries, index, page);
    if (pt_entry_tile(entry) != tile)
        return;
    page_entries_set(&g_pt.entries, index, page,
                     PT_ENTRY_STALE | (entry & (PT_ENTRY_WRITABLE | PT_ENTRY_ROUTE_PIN)));
    g_pt.stale.push({index, page});
}

// Entries still mapping a tile whose unit goes without its memory being unmapped first (frames freed
// while shown at more addresses than looked at) become stale: resolved again at the flush, they map what
// is there then. Walks every segment, so it is the exception. Page tables lock held.
static void drop_tile_entries(u32 tile) {
    LOG_W_ONCE("gpu", "a page table tile is freed while still mapped (frames freed while mapped); its pages "
                      "are resolved again");
    page_entries_visit(&g_pt.entries, 0, (u64)PT_MAX_SEGMENTS << PT_SEGMENT_SHIFT, drop_tile_visit, &tile);
}

// Leaf-locked inbox for MEM_WATCH_ENDED events so VEH page-fault handlers never stall on g_pt.lock.
// Strictly ordered after g_pt.lock when both are held.
struct PtWatchEvent {
    u64 base;
    u64 size;
    u16 served; // dirty 4 KiB parts under still-armed watches; zero for an ended watch
};

static struct {
    SRWLOCK lock;
    PtWatchEvent* items;
    u32 count;
    u32 capacity;
    volatile long pending;
} g_pt_watch_inbox = {SRWLOCK_INIT};

static bool pt_watch_inbox_pending() {
    return g_pt_watch_inbox.pending != 0;
}

static PtWatchEvent* s_pt_watch_drain; // owned exclusively by g_pt.lock
static u32 s_pt_watch_drain_cap;

// The inbox is filled by the exception handler and grown outside it: the drain makes the buffer the next
// swap hands to the inbox at least twice as large as the batch it took (and PT_WATCH_INBOX_MIN), so the
// handler grows it only when a burst outruns the drains.
#define PT_WATCH_INBOX_MIN 4096

static void grow_watch_drain_locked(u32 wanted) {
    if (s_pt_watch_drain_cap >= wanted)
        return;
    PtWatchEvent* grown = (PtWatchEvent*)realloc(s_pt_watch_drain, (usize)wanted * sizeof(PtWatchEvent));
    if (!grown)
        return; // the handler grows the inbox itself then
    s_pt_watch_drain = grown;
    s_pt_watch_drain_cap = wanted;
}

static Unit* tiled_unit_at(u64 va, u64* key);
static u64 watched_take(u64 va);
static void list_unit(Unit* u, u64 key);

// What a watch event says of the units it names. Page tables lock held.
static void apply_watch_event(const PtWatchEvent& e, SectionUnits** last_sec) {
    // A report covers whole watches of a unit's layout (see Watch layouts): a sub-page, a run of them or
    // the whole page. Served stores name one unit with an exact mask, possibly discontiguous.
    for (u64 va = ALIGN_DOWN(e.base, MEM_PAGE_SIZE); va < e.base + e.size; va += MEM_PAGE_SIZE) {
        u64 key = pt_watch_map_get(&g_pt.watched, va);
        if (!key)
            continue;
        Unit* u = unit_of_cached(key, last_sec);
        if (!u || u->tile == GPU_NO_TILE || !(u->flags & UNIT_WATCHED) || u->va != va) {
            if (!e.served)
                watched_take(va); // noted for a unit watched elsewhere since
            continue;
        }
        // The sub-pages of the watch that ended go up (see Watch layouts). The unit stays noted at its
        // address with none of its watches armed: a report of one that ended before its layout changed
        // may still come, and must find it. A served store's sub-page goes up too, its watch still armed.
        u16 parts = e.served ? e.served : subpage_mask_4k(va, e.base, e.size);
        u16 written = (u16)(parts & u->watch_4k);
        if (!e.served)
            u->armed_4k &= (u16)~written;
        u->dirty_4k |= written;
        list_unit(u, key);
        if (!e.served)
            g_pt.counters.watch_faults++;
    }
}

// The served stores reported so far take effect now; reports of ended watches wait for the next drain, in
// their order. For a flush that just took pages: a store served before the take is in title memory only,
// and the taken sub-page must go up with this flush (the take waited for such stores to be reported). Page
// tables lock held.
static void apply_served_stores_locked() {
    if (!g_pt_watch_inbox.pending)
        return;
    SectionUnits* last_sec = nullptr;
    PtWatchEvent served[256];
    for (bool more = true; more;) {
        u32 n = 0;
        more = false;
        AcquireSRWLockExclusive(&g_pt_watch_inbox.lock);
        u32 kept = 0;
        for (u32 i = 0; i < g_pt_watch_inbox.count; i++) {
            const PtWatchEvent e = g_pt_watch_inbox.items[i];
            if (e.served && n < ARRAY_COUNT(served))
                served[n++] = e;
            else
                g_pt_watch_inbox.items[kept++] = e;
            more = more || (e.served && n == ARRAY_COUNT(served));
        }
        g_pt_watch_inbox.count = kept;
        ReleaseSRWLockExclusive(&g_pt_watch_inbox.lock);
        if (!n)
            break; // no served stores drained; skip system-wide FlushProcessWriteBuffers() IPI
        mem_served_reports_taken(); // after they are taken, before the memory is read
        for (u32 i = 0; i < n; i++)
            apply_watch_event(served[i], &last_sec);
    }
}

static void drain_pt_watch_inbox_locked() {
    if (!g_pt_watch_inbox.pending)
        return;
    PtWatchEvent* batch = nullptr;
    u32 n = 0;
    AcquireSRWLockExclusive(&g_pt_watch_inbox.lock);
    if (g_pt_watch_inbox.count) {
        batch = g_pt_watch_inbox.items;
        n = g_pt_watch_inbox.count;
        u32 cap = g_pt_watch_inbox.capacity;
        g_pt_watch_inbox.items = s_pt_watch_drain;
        g_pt_watch_inbox.capacity = s_pt_watch_drain_cap;
        g_pt_watch_inbox.count = 0;
        s_pt_watch_drain = batch;
        s_pt_watch_drain_cap = cap;
    }
    InterlockedExchange(&g_pt_watch_inbox.pending, 0);
    ReleaseSRWLockExclusive(&g_pt_watch_inbox.lock);
    bool any_served = false;
    for (u32 i = 0; i < n; i++) {
        if (batch[i].served) {
            any_served = true;
            break;
        }
    }
    if (any_served)
        mem_served_reports_taken(); // after they are taken, before the memory is read

    SectionUnits* last_sec = nullptr;
    for (u32 i = 0; i < n; i++)
        apply_watch_event(batch[i], &last_sec);
    grow_watch_drain_locked(n * 2 > PT_WATCH_INBOX_MIN ? n * 2 : PT_WATCH_INBOX_MIN);
}

static void mapping_changed_locked(u64 start, u64 size) {
    stale_range(start, size);
    // A range of graphics memory released (and maybe another made at its address since): its units and
    // their tiles go. Nothing maps them any more once all of its pages are stale.
    MemRange range;
    SectionUnits* sec = find_section(start);
    if (sec && (!mem_query_range((const void*)sec->base, &range) || (u64)range.base != sec->base ||
                range.size != sec->size)) {
        stale_range(sec->base, sec->size);
        for (u64 i = 0; i < sec->size >> MEM_PAGE_SHIFT; i++) {
            if (sec->units[i].flags & UNIT_WATCHED)
                watched_take(sec->units[i].va);
            free_unit_tile(&sec->units[i]);
        }
        free(sec->units);
        u32 at = (u32)(sec - g_pt.sections.items);
        memmove(sec, sec + 1, (g_pt.sections.count - at - 1) * sizeof(SectionUnits));
        g_pt.sections.count--;
    }
}

static void on_mapping_changed(const MemChange* changes, u32 count) {
    page_origins_mapped(changes, count);
    if (!g_pt.live)
        return;
    AcquireSRWLockExclusive(&g_pt.lock);
    drain_pt_watch_inbox_locked();
    for (u32 i = 0; i < count; i++)
        mapping_changed_locked((u64)changes[i].base, changes[i].size);
    ReleaseSRWLockExclusive(&g_pt.lock);
}

static void on_frames_freed(u64 count, const u64* pfns) {
    if (!g_pt.live)
        return;
    AcquireSRWLockExclusive(&g_pt.lock);
    drain_pt_watch_inbox_locked();
    for (u64 i = 0; i < count; i++) {
        u64 id = pfns[i] >> MEM_PAGE_NUMBER_SHIFT;
        if (id >= g_pt.frame_count)
            continue;
        Unit& u = g_pt.frames[id];
        if (u.tile != GPU_NO_TILE) {
            // Freed while still mapped: the pages showing it no longer map its tile, which goes to others
            // (free_unit_tile finds entries at further addresses).
            u64 vas[16];
            u32 n = mem_frame_addresses(pfns[i], vas, ARRAY_COUNT(vas));
            for (u32 k = 0; k < n && k < ARRAY_COUNT(vas); k++)
                stale_range(vas[k], MEM_PAGE_SIZE);
        }
        if (u.flags & UNIT_WATCHED)
            watched_take(u.va);
        free_unit_tile(&u);
        u.flags &= UNIT_LISTED | UNIT_PARKED; // a listed key finds nothing to do; a return finds it gone
        u.va = 0;
        u.write_4k = 0;
        u.taken_4k = 0;
    }
    ReleaseSRWLockExclusive(&g_pt.lock);
}

// The unit at `va` if it has a tile. Frames are found through any address showing them, CPU-only views
// included. Page tables lock held.
static Unit* tiled_unit_at(u64 va, u64* key) {
    MemRange range;
    if (!mem_query_range((const void*)va, &range) || !(range.flags & (MEM_RANGE_GPU | MEM_RANGE_PLACEHOLDER)))
        return nullptr;
    Unit* u = unit_at(va, range, false, key);
    return u && u->tile != GPU_NO_TILE ? u : nullptr;
}

// CPU writes to pages with tiles: uploaded at the next submission. Write watches report the range armed
// (several ended at once may come merged into one report), devices what they wrote.
static u64 frame_address(u64 key);

static void on_written(u64 base, u64 size, MemWriteKind kind) {
    if (!g_pt.live)
        return;
    if (kind == MEM_WATCH_ENDED || kind == MEM_STORE_SERVED) {
        // Each served report names one host page. Fold adjacent reports only within the locked
        // inbox: never across an ended watch or the swap that starts a new reporting epoch.
        u16 served = 0;
        if (kind == MEM_STORE_SERVED) {
            u64 page = ALIGN_DOWN(base, MEM_PAGE_SIZE);
            served = subpage_mask_4k(page, base, size);
            base = page;
            size = MEM_PAGE_SIZE;
        }
        AcquireSRWLockExclusive(&g_pt_watch_inbox.lock);
        if (served && g_pt_watch_inbox.count) {
            PtWatchEvent& last = g_pt_watch_inbox.items[g_pt_watch_inbox.count - 1];
            if (last.served && last.base == base) {
                last.served |= served;
                ReleaseSRWLockExclusive(&g_pt_watch_inbox.lock);
                return;
            }
        }
        if (g_pt_watch_inbox.count == g_pt_watch_inbox.capacity) {
            u32 cap = g_pt_watch_inbox.capacity ? g_pt_watch_inbox.capacity * 2 : 256;
            PtWatchEvent* grown =
                (PtWatchEvent*)realloc(g_pt_watch_inbox.items, cap * sizeof(PtWatchEvent));
            if (!grown)
                FATAL("out of memory queuing page table watch events");
            g_pt_watch_inbox.items = grown;
            g_pt_watch_inbox.capacity = cap;
        }
        g_pt_watch_inbox.items[g_pt_watch_inbox.count++] = {base, size, served};
        InterlockedExchange(&g_pt_watch_inbox.pending, 1);
        ReleaseSRWLockExclusive(&g_pt_watch_inbox.lock);
        return;
    }
    AcquireSRWLockExclusive(&g_pt.lock);
    drain_pt_watch_inbox_locked();
    if (kind == MEM_WATCH_DROPPED) {
        // Other memory mapped where a unit's watch was: it is armed again where the unit shows now, and
        // what the CPU wrote meanwhile goes up with it. Found by the watch's address (what is mapped
        // there now is another unit).
        // Any watch of a unit's layout (see Watch layouts) stands for all of them: other memory is mapped
        // over the whole page. The first report resets the unit; the others find it gone.
        u64 page = ALIGN_DOWN(base, MEM_PAGE_SIZE);
        if (size && size <= MEM_PAGE_SIZE && ALIGN_DOWN(base + size - 1, MEM_PAGE_SIZE) == page) {
            u64 key = watched_take(page);
            Unit* u = key ? unit_of(key) : nullptr;
            if (u && (u->flags & UNIT_WATCHED) && u->va == page) {
                u->flags &= ~UNIT_WATCHED;
                u->watch_4k = 0;
                u->armed_4k = 0;
                u->va = 0;
                list_unit(u, key);
            }
        }
    } else if (kind == MEM_DEVICE_WROTE_FRAMES) {
        // A device wrote frames through our view of physical memory, perhaps while no address showed them:
        // their tiles are older now, wherever they're mapped (or will be). A taken one's GPU writes are
        // older than the device's, and a return copying it back would overwrite the device's data.
        u64 first = base >> MEM_PAGE_NUMBER_SHIFT;
        u64 count = (size + MEM_PAGE_SIZE - 1) / MEM_PAGE_SIZE;
        for (u64 id = first; id < first + count && id < g_pt.frame_count; id++) {
            Unit* u = &g_pt.frames[id];
            if (u->tile == GPU_NO_TILE)
                continue;
            u64 key = FRAME_KEY | id;
            if (u->flags & UNIT_TAKEN) {
                u16 mask = u->taken_4k ? u->taken_4k : 0xFFFFu;
                u->flags &= ~UNIT_TAKEN;
                u->taken_4k = 0;
                u64 va = frame_address(key);
                if (va)
                    give_subpages(va, mask);
            }
            drop_snapshot(u); // the device's data goes up whole: it is newer than anything the tile held
            u->flags |= UNIT_DIRTY | UNIT_HOST_CURRENT;
            list_unit(u, key);
        }
    } else {
        for (u64 va = ALIGN_DOWN(base, MEM_PAGE_SIZE); va < base + size; va += MEM_PAGE_SIZE) {
            u64 key = 0;
            Unit* u = tiled_unit_at(va, &key);
            if (!u)
                continue;
            if (u->flags & UNIT_TAKEN) {
                // A device wrote a page the GPU may have written too: the device's data is the newer.
                u16 mask = u->taken_4k ? u->taken_4k : 0xFFFFu;
                u->flags &= ~UNIT_TAKEN;
                u->taken_4k = 0;
                give_subpages(va, mask);
            }
            drop_snapshot(u); // the device's data goes up whole: it is newer than anything the tile held
            u->flags |= UNIT_DIRTY | UNIT_HOST_CURRENT;
            list_unit(u, key);
        }
    }
    ReleaseSRWLockExclusive(&g_pt.lock);
}

// --- the page tables' queue --------------------------------------------------------------------------

// Records into `l`, the synchronous download list, once the GPU is done with its last use. Page tables
// lock held. The pool's lists (chunk, final, pack) wait only past a ceiling: see begin_pooled_list.
static bool begin_list(CopyList& l) {
    HRESULT hr;
    if (!l.list) {
        hr = gpu_device()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&l.allocator));
        if (SUCCEEDED(hr))
            hr = gpu_device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, l.allocator, nullptr,
                                                 IID_PPV_ARGS(&l.list));
    } else {
        gpu_queue_wait(g_pt.slot, l.submission);
        hr = l.allocator->Reset();
        if (SUCCEEDED(hr))
            hr = l.list->Reset(l.allocator, nullptr);
    }
    if (FAILED(hr) && !gpu_device_lost(hr))
        LOG_E("gpu", "cannot record page table work (0x%08lx)", (unsigned long)hr);
    return SUCCEEDED(hr);
}

// Lists of the pool in flight at most. Under the page-table lock a recording grows the pool rather than
// waiting for a busy list, so normal frames never wait; this many in flight means the GPU is far behind
// (or hung on its way to a removal), and growing further would only pile up allocators. Past it the next
// recording waits for the oldest list, as the fixed ring did at 8. The page tables' queue never waits for
// anything, so that wait always ends: with the work done, or with a removal.
#define PT_LISTS_MAX 64

// A removed device completes every fence to UINT64_MAX.
static bool pt_device_removed() {
    return g_pt.fence->GetCompletedValue() == UINT64_MAX;
}

// A list recording page table work, or nullptr when none can be had (out of memory, removed device). The
// callers then record nothing and leave their work pending for the next flush, as without a list before
// the pool. Page tables lock held.
static ID3D12GraphicsCommandList8* begin_pooled_list(u32* entry) {
    u64 completed = g_pt.fence->GetCompletedValue();
    u64 wait = completed == UINT64_MAX ? 0 : reuse_wait_point(&g_pt.lists.order, completed, PT_LISTS_MAX);
    if (wait) {
        LOG_W_ONCE("gpu", "page tables: %u lists in flight; recording waits for the GPU", g_pt.lists.order.count);
        gpu_queue_wait(g_pt.slot, wait);
        completed = g_pt.fence->GetCompletedValue();
    }
    if (completed == UINT64_MAX) {
        // A removed device does not prove that any allocator can be reset: don't try. Reported once.
        gpu_device_lost(DXGI_ERROR_DEVICE_REMOVED);
        return nullptr;
    }
    ID3D12GraphicsCommandList8* list = gpu_list_pool_begin(&g_pt.lists, completed, entry);
    if (!list) // the pool logged why
        LOG_W_ONCE("gpu", "page tables: no command list to record into; the work stays for a later flush");
    return list;
}

// Closes a list begun by begin_pooled_list. What it recorded is already counted as done (snapshots took
// the staged values, returns took their slots, the directory and eager tables their state): a failed
// Close loses it for good, and the mappings that follow would name tiles that never got their contents.
// That is fatal, unless the device is gone and nothing shows any more. False when the list must not be
// submitted.
static bool close_pooled_list(ID3D12GraphicsCommandList8* list, u32 entry, const char* what) {
    HRESULT hr = list->Close();
    if (SUCCEEDED(hr))
        return true;
    gpu_list_pool_discard(&g_pt.lists, entry); // the next begin makes a fresh pair for the entry
    if (!gpu_device_lost(hr))
        FATAL("cannot close the page table %s (0x%08lx): its copies would be lost while the mappings that "
              "follow name their tiles", what, (unsigned long)hr);
    return false;
}

// Maps the heaps of the pool the view doesn't show yet (tiles handed out since). Page tables lock held.
// The pool view holding `tile`, and the tile's offset in it.
static ID3D12Resource* pool_tile(u32 tile, u64* offset) {
    *offset = (u64)(tile % POOL_VIEW_TILES) * GPU_TILE_SIZE;
    return g_pt.pool_views[tile / POOL_VIEW_TILES];
}

// Maps new heaps of the pool into the views, and unmaps those retiring (empty, released once no view maps
// them: gpu_tile_heap_retiring), so the views never name a released heap. A heap a view maps is neither
// released nor replaced before the view unmaps it.
static void map_pool_heaps(u32* unviewed, u32* unviewed_count) {
    u32 gen = gpu_tile_pinned_generation();
    if (gen == g_pt.pool_gen_seen)
        return;
    _ReadBarrier();
    for (u32 h = 0; h < GPU_TILE_MAX_HEAPS; h++) {
        D3D12_TILED_RESOURCE_COORDINATE at = {(h % POOL_VIEW_HEAPS) * GPU_TILE_HEAP_TILES, 0, 0, 0};
        D3D12_TILE_REGION_SIZE region = {GPU_TILE_HEAP_TILES, FALSE, 0, 0, 0};
        ID3D12Resource* view = g_pt.pool_views[h / POOL_VIEW_HEAPS];
        if (g_pt.pool_serials[h]) {
            if (!gpu_tile_heap_retiring(h))
                continue;
            D3D12_TILE_RANGE_FLAGS unmapped = D3D12_TILE_RANGE_FLAG_NULL;
            UINT count = GPU_TILE_HEAP_TILES;
            g_pt.queue->UpdateTileMappings(view, 1, &at, &region, nullptr, 1, &unmapped, nullptr, &count,
                                           D3D12_TILE_MAPPING_FLAG_NONE);
            g_pt.pool_serials[h] = 0;
            if (*unviewed_count < GPU_TILE_MAX_HEAPS)
                unviewed[(*unviewed_count)++] = h;
        }
        if (!gpu_tile_heap_serial(h * GPU_TILE_HEAP_TILES))
            continue; // no heap there (a read without the pool's lock: one made since is mapped next time)
        u32 serial = 0;
        ID3D12Heap* heap = gpu_tile_heap_view(h, &serial);
        if (!heap)
            continue;
        UINT offset = 0, count = GPU_TILE_HEAP_TILES;
        g_pt.queue->UpdateTileMappings(view, 1, &at, &region, heap, 1, nullptr, &offset, &count,
                                       D3D12_TILE_MAPPING_FLAG_NONE);
        g_pt.pool_serials[h] = serial;
    }
    g_pt.pool_gen_seen = gen;
}

static void release_unviewed_heaps(const u32* unviewed, u32* count) {
    for (u32 i = 0; i < *count; i++)
        gpu_tile_heap_unviewed(unviewed[i]);
    *count = 0;
}

// Applies the pending segment mappings, a call per segment and heap. Page tables lock held.
static void apply_maps() {
    static D3D12_TILED_RESOURCE_COORDINATE at[256];
    static D3D12_TILE_REGION_SIZE regions[256];
    static UINT offsets[256], counts[256];
    for (u32 i = 0; i < g_pt.maps.count;) {
        u32 segment = g_pt.maps.items[i].segment;
        u32 tile = g_pt.maps.items[i].tile;
        ID3D12Heap* heap = tile == GPU_NO_TILE ? nullptr : gpu_tile_heap(tile);
        u32 n = 0, tiles = 0, last_page = 0xFFFFFFFFu;
        while (i < g_pt.maps.count && n < 256) {
            const PendingMap& m = g_pt.maps.items[i];
            ID3D12Heap* h = m.tile == GPU_NO_TILE ? nullptr : gpu_tile_heap(m.tile);
            if (m.segment != segment || h != heap)
                break;
            i++;
            if (m.page == last_page)
                continue; // the same map again (maps hold what pages show in the end)
            u32 offset = heap ? gpu_tile_offset(m.tile) : 0;
            // Pages in a row mapped to tiles in a row are one region: the driver's cost goes by region.
            if (n && m.page == last_page + 1 && (!heap || offsets[n - 1] + counts[n - 1] == offset)) {
                regions[n - 1].NumTiles++;
                counts[n - 1]++;
            } else {
                at[n] = {m.page, 0, 0, 0};
                regions[n] = {1, FALSE, 0, 0, 0};
                offsets[n] = offset;
                counts[n] = 1;
                n++;
            }
            tiles++;
            last_page = m.page;
        }
        ID3D12Resource* buffer = g_pt.segments[segment].buffer;
        if (heap) {
            g_pt.queue->UpdateTileMappings(buffer, n, at, regions, heap, n, nullptr, offsets, counts,
                                           D3D12_TILE_MAPPING_FLAG_NONE);
        } else {
            D3D12_TILE_RANGE_FLAGS null_range = D3D12_TILE_RANGE_FLAG_NULL;
            UINT all = tiles;
            g_pt.queue->UpdateTileMappings(buffer, n, at, regions, nullptr, 1, &null_range, nullptr, &all,
                                           D3D12_TILE_MAPPING_FLAG_NONE);
        }
    }
    g_pt.maps.count = 0;
}

static int compare_maps(const void* a, const void* b) {
    const PendingMap* x = (const PendingMap*)a;
    const PendingMap* y = (const PendingMap*)b;
    if (x->segment != y->segment)
        return x->segment < y->segment ? -1 : 1;
    u64 hx = x->tile == GPU_NO_TILE ? 0 : (u64)gpu_tile_heap(x->tile);
    u64 hy = y->tile == GPU_NO_TILE ? 0 : (u64)gpu_tile_heap(y->tile);
    if (hx != hy)
        return hx < hy ? -1 : 1;
    return x->page < y->page ? -1 : x->page > y->page ? 1 : 0; // pages in a row form runs
}

// Where the CPU's copy of a unit is: its frame through the linear view (nullptr while the frame has no
// system memory: it reads zero), or a section page through the section's host view.
static u8* host_page(Unit* u, u64 key, bool bind, SectionUnits** last_sec = nullptr) {
    if (key & FRAME_KEY) {
        u64 pfn = (key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT;
        return bind ? mem_physical_ptr(pfn) : mem_physical_bound_ptr(pfn);
    }
    SectionUnits* s = nullptr;
    if (!bind && (u->flags & (UNIT_HOST | UNIT_HOST_READY)) == (UNIT_HOST | UNIT_HOST_READY)) {
        s = last_sec ? *last_sec : nullptr;
        if (!s || u->va < s->base || u->va >= s->base + s->size) {
            s = find_section(u->va);
            if (last_sec)
                *last_sec = s;
        }
        if (s && s->host_base)
            return s->host_base + (u->va - s->base);
    }
    // Preparing lazy backing can fail under commit pressure. Verify before touching the host view.
    if (bind)
        mem_prepare((const void*)u->va, MEM_PAGE_SIZE);
    u8* host = mem_backing_host_ptr((const void*)u->va, MEM_PAGE_SIZE, false);
    if (host && (u->flags & UNIT_HOST)) {
        if (!s) {
            s = last_sec ? *last_sec : nullptr;
            if (!s || u->va < s->base || u->va >= s->base + s->size) {
                s = find_section(u->va);
                if (last_sec)
                    *last_sec = s;
            }
        }
        if (s && s->is_section) {
            if (!s->host_base)
                s->host_base = host - (u->va - s->base);
            u->flags |= UNIT_HOST_READY;
        }
    }
    return host;
}

// An address showing frame unit `key` now, or 0.
static u64 frame_address(u64 key) {
    u64 va = 0;
    if (!mem_frame_addresses((key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT, &va, 1))
        return 0;
    return va;
}

// Uploads, watches and takes what the listed units need. Watches are armed before title memory is
// read, so a write after the read reports. Page tables lock held.
struct Upload {
    u32 tile;
    const u8* host; // title memory holding the data, or nullptr (zeroed)
    u64 key;
    Unit* u;       // unit backing `key` (valid under exclusive g_pt.lock)
    bool fresh;    // the tile holds nothing written yet
    bool changed;  // only the dwords that differ from the unit's snapshot go up (see Snapshots)
    u32 first_run; // changed or partial upload_mask: its runs in s_runs
    u32 run_count;
    u32 staged_bytes; // bytes staged in g_pt.staging for this unit
    u16 upload_mask;  // 4 KiB sub-pages safe to upload (excludes already-taken GPU-written sub-pages)
    u16 whole_mask;   // of those, sub-pages that just joined the reach: whole, the snapshot doesn't know them
    // A whole page of physical memory whose chunk the GPU reaches in place (gpu_window_open_frame): the
    // copy into the tile reads the chunk's buffer, and nothing is staged.
    ID3D12Resource* window;
    u64 window_offset;
};

struct WorkCandidate {
    Unit* u;
    u64 key;
    u32 op_unwatch; // the ops ending watches of its old layout (see lay_out_watches)
    u32 op_unwatch_count;
    u32 op_watch; // the unit's watch ops (a watch of its layout each, mask in s_op_masks)
    u32 op_watch_count;
    u32 op_take_first;
    u32 op_take_count;
    u16 to_take;
    u16 armed;  // the unit's watches armed before the batch
    u16 relaid; // sub-pages whose watch the batch ends and arms anew (a new layout): nothing went unseen
    bool fresh;
    bool need_watch;
};

// Runs of one page that go up as a copy each; a page with more is written by one dispatch. The dispatch
// stages the whole page and its bits (PAGE_WRITE_STAGED_BYTES), so a few short runs stay copies.
#define PT_COPY_RUNS 64

static Array<Upload> s_uploads; // under the page tables lock
static Array<PageRun> s_runs;   // of changed-dword and partial-subpage uploads
static Array<WorkCandidate> s_candidates;
static Array<MemWatchTakeOp> s_mem_ops;
static bool* s_batch_results; // taken, then watched, per entry of s_mem_ops: process-lifetime scratch
static u32 s_batch_capacity;  // like the arrays around it (grown, never freed)
static Array<u16> s_op_masks;     // 4 KiB sub-pages each entry of s_mem_ops takes or watches
static PageRun s_page_runs[PT_PAGE_MAX_RUNS];

// A take point for units taken by this flush: the work handed to the queues so far (see take points).
// Page tables lock held.
static u32 new_take_point() {
    if (++g_pt.take_serial == 0)
        g_pt.take_serial = 1; // 0 is none
    gpu_handed_point(&g_pt.take_points[g_pt.take_serial % TAKE_POINTS]);
    return g_pt.take_serial;
}

static void push_mem_op(const MemWatchTakeOp& op, u16 mask) {
    s_mem_ops.push(op);
    s_op_masks.push(mask);
}

// Ends the unit's armed watches (see Watch layouts), unreported, in one batch. Page tables lock held.
static void end_armed_watches(Unit* u) {
    MemWatchTakeOp ops[16];
    u32 n = 0;
    u16 splits = watch_splits(u);
    for (u32 at = 0, start, count; pt_watch_next(u->watch_4k, splits, &at, &start, &count);) {
        u16 bits = pt_mask_run_bits(start, count);
        if ((u->armed_4k & bits) == bits)
            ops[n++] = {(const void*)(u->va + (u64)start * 4096), (u64)count * 4096, false, false, true};
    }
    if (n)
        mem_watch_and_take_batch(ops, n, WATCH_CLIENT, nullptr);
    u->armed_4k = 0;
}

// Lays the unit's watches out for its reach as it is now and for what was written (see Watch layouts). The old
// layout's armed watches the new one doesn't have end in this flush's batch, before it arms the new ones.
// Returns the sub-pages whose watch ends so (armed again by the batch, with nothing unseen between). Page
// tables lock held.
static u16 lay_out_watches(Unit* u) {
    u16 old_splits = watch_splits(u), splits = old_splits;
    if (u->dirty_4k) {
        if (u->flags & UNIT_WATCH_NEW) {
            splits = PT_WATCH_FINE; // written at last: which sub-pages, the watches say from now on
            u->flags &= ~UNIT_WATCH_NEW;
        } else {
            bool relearn = old_splits != PT_WATCH_FINE && ++g_pt.joined_flushes % PT_WATCH_RELEARN == 0;
            splits = pt_watch_learn(old_splits, u->dirty_4k, relearn);
        }
    }
    u16 layout = u->reach_4k;
    if (u->watch_4k == layout && splits == old_splits)
        return 0;
    u16 ended = 0;
    for (u32 at = 0, start, count; pt_watch_next(u->watch_4k, old_splits, &at, &start, &count);) {
        u16 bits = pt_mask_run_bits(start, count);
        if ((u->armed_4k & bits) != bits || pt_watch_in_layout(layout, splits, start, count))
            continue; // not armed (its end was reported), or a watch of the new layout as well
        push_mem_op({(const void*)(u->va + (u64)start * 4096), (u64)count * 4096, false, false, true}, bits);
        ended |= bits;
    }
    u->armed_4k &= (u16)~ended;
    u->watch_4k = layout;
    set_watch_splits(u, splits);
    return ended;
}

static u64 prepare_units(u64* work_ticks, u64* diff_ticks) {
    u64 pt0 = work_ticks ? prof_now_qpc() : 0;
    s_uploads.count = 0;
    s_candidates.count = 0;
    s_mem_ops.count = 0;
    s_op_masks.count = 0;
    u32 take = 0; // this flush's take point, once a unit is taken
    bool takes = false; // the batch takes sub-pages
    const bool dev_out = mem_device_writes_outstanding();
    SectionUnits* last_sec = nullptr;
    for (u32 i = 0; i < g_pt.work.count; i++) {
        u64 key = g_pt.work.items[i];
        Unit* u = unit_of_cached(key, &last_sec);
        if (!u)
            continue;
        u->flags &= ~UNIT_LISTED;
        if (u->tile == GPU_NO_TILE || (u->flags & UNIT_RETURNING))
            continue; // nothing to keep in step: no tile, or one nothing maps that goes back to title memory
        if ((key & FRAME_KEY) && !u->va)
            u->va = frame_address(key); // 0 while mapped nowhere: listed again when the GPU reaches it
        bool cpu = (u->flags & UNIT_CPU) && u->va;
        bool fresh = (u->flags & UNIT_FRESH) != 0;
        bool device = dev_out && cpu && mem_device_writes_pending(u->va, MEM_PAGE_SIZE);
        device = device || (dev_out && (key & FRAME_KEY) &&
                            mem_device_writes_pending_frame((key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT));
        if (device) {
            // A device (a file read, DirectStorage) writes it now, which fails on a watched or taken page
            // instead of faulting; its report brings the data. Meanwhile the GPU reads zeros, not
            // whatever the tile held before.
            if (fresh)
                s_uploads.push({u->tile, nullptr, key, u, true, false, 0, 0, 0, 0xFFFFu});
            u->flags &= ~UNIT_FRESH;
            if (!(u->flags & UNIT_PARKED)) {
                u->flags |= UNIT_PARKED;
                g_pt.parked.push(key);
            }
            continue;
        }
        u->flags &= ~UNIT_PARKED;
        bool can_take = cpu && (u->flags & (UNIT_WRITABLE | UNIT_HOST)) == (UNIT_WRITABLE | UNIT_HOST) && !u->eager;
        // Watched over its reach only (see Watch layouts). A taken unit's watches cover its taken sub-pages
        // too (they lie within the reach): they stay armed over them, so given back they are read-only again
        // with nothing to re-arm.
        u32 op_unwatch = s_mem_ops.count;
        u16 relaid = cpu ? lay_out_watches(u) : 0;
        u32 op_unwatch_count = s_mem_ops.count - op_unwatch;
        u16 splits = watch_splits(u);
        bool need_watch = cpu && u->armed_4k != u->watch_4k;
        u16 want_take = can_take ? (u->write_4k ? u->write_4k : 0xFFFFu) : 0;
        u16 to_take = (u16)(want_take & ~u->taken_4k);
        takes = takes || to_take;
        u32 op_watch = s_mem_ops.count;
        u32 op_watch_count = 0;
        u32 op_take_first = 0xFFFFFFFFu;
        u32 op_take_count = 0;
        if (to_take == 0xFFFFu && u->watch_4k == 0xFFFFu && splits == PT_WATCH_COARSE) {
            // Full 64 KiB take of a page watched whole: one combined watch+take op.
            op_watch_count = 1;
            op_take_first = op_watch;
            op_take_count = 1;
            push_mem_op({(const void*)u->va, MEM_PAGE_SIZE, true, true}, 0xFFFFu);
        } else {
            if (to_take || need_watch) {
                // Taking, every watch is named: arming one armed already does nothing, and the batch tells
                // whether an unreported CPU write ended it. Otherwise the watches a write ended (or that
                // were never armed) are armed again.
                for (u32 at = 0, start, count; pt_watch_next(u->watch_4k, splits, &at, &start, &count);) {
                    u16 bits = pt_mask_run_bits(start, count);
                    if (!to_take && (u->armed_4k & bits) == bits)
                        continue;
                    push_mem_op({(const void*)(u->va + (u64)start * 4096), (u64)count * 4096, true, false},
                                bits);
                    op_watch_count++;
                }
            }
            if (to_take) {
                op_take_first = s_mem_ops.count;
                u32 hp = 0;
                while (hp < 16) {
                    while (hp < 16 && !(to_take & (1u << hp)))
                        hp++;
                    if (hp >= 16)
                        break;
                    u32 start = hp;
                    while (hp < 16 && (to_take & (1u << hp)))
                        hp++;
                    u32 bits = hp - start;
                    push_mem_op({(const void*)(u->va + (u64)start * 4096), (u64)bits * 4096, false, true},
                                pt_mask_run_bits(start, bits));
                    op_take_count++;
                }
            }
        }
        s_candidates.push({u, key, op_unwatch, op_unwatch_count, op_watch, op_watch_count, op_take_first,
                           op_take_count, to_take, u->armed_4k, relaid, fresh, need_watch});
    }
    // The batch initializes both result spans, including invalid ops. Match the input's
    // geometric growth without pushing and clearing two booleans per operation.
    if (s_mem_ops.count > s_batch_capacity) {
        s_batch_capacity = s_mem_ops.capacity;
        s_batch_results = (bool*)realloc(s_batch_results, 2 * sizeof(bool) * s_batch_capacity);
        if (!s_batch_results)
            FATAL("out of memory for GPU page tables");
    }
    bool* taken = s_batch_results;
    bool* watched = taken ? taken + s_mem_ops.count : nullptr;
    g_pt.work.count = 0;
    if (s_mem_ops.count)
        mem_watch_and_take_batch(s_mem_ops.items, s_mem_ops.count, WATCH_CLIENT, taken, watched);
    // A store served (see mem_serve_stores) to a sub-page before the batch took it is in title memory only:
    // its report, which the batch waited for, makes the sub-page go up with this flush like one whose
    // watch a write ended. Units the reports name are listed again, for the next flush.
    if (takes)
        apply_served_stores_locked();
    for (u32 i = 0; i < s_candidates.count; i++) {
        const WorkCandidate& c = s_candidates.items[i];
        Unit* u = c.u;
        // A write ends a watch and makes the page writable at once, but its report comes after: a unit
        // whose watch is gone though no report said so was written meanwhile, and is taken now with that
        // write in title memory only. It goes up with this flush (title memory is read after the take),
        // or a later copy back would put the tile's older contents over the write. The batch armed the
        // watch again. Each watch found gone so has its sub-pages go up, as do those of an old layout's watch
        // the batch found gone when it came to end it.
        u16 ended = 0;
        for (u32 k = 0; k < c.op_unwatch_count; k++) {
            if (!watched[c.op_unwatch + k])
                ended |= s_op_masks.items[c.op_unwatch + k];
        }
        if (c.to_take) {
            for (u32 k = 0; k < c.op_watch_count; k++) {
                u16 bits = s_op_masks.items[c.op_watch + k];
                if ((c.armed & bits) == bits && !watched[c.op_watch + k])
                    ended |= bits;
            }
        }
        if (ended) {
            u->dirty_4k |= ended;
            g_pt.counters.unreported_writes++;
        }
        if (c.need_watch) {
            // Armed before title memory is read. What the CPU wrote while nothing watched goes up with it:
            // sub-pages whose watch a write ended are dirty, those joining the reach are filled, and the
            // batch moved those of a new layout over with nothing unseen. Of any other watch armed now
            // nothing is known, so all the reach goes up.
            u16 unknown = (u16)(u->watch_4k & ~c.armed & ~(u->dirty_4k | u->fill_4k | c.relaid));
            watched_put(u->va, c.key);
            u->armed_4k = u->watch_4k;
            u->flags |= UNIT_WATCHED | (unknown ? UNIT_DIRTY : 0);
        }
        // Only untaken 4 KiB sub-pages may be uploaded from title memory; already-taken sub-pages belong to
        // GPU writes until copied back via on_taken. Only the reach goes up (the rest of the tile is never
        // read, see Reach), and sub-pages that just joined it go up whether the CPU wrote them or not; of
        // the rest, those the CPU wrote (all the reach when that isn't known).
        u16 prev_taken = u->taken_4k;
        u16 fill = u->fill_4k;
        u16 parts = (u->flags & UNIT_DIRTY) ? u->reach_4k : (u16)((fill | u->dirty_4k) & u->reach_4k);
        u16 upload_mask = (u16)(parts & ~prev_taken);
        u->fill_4k = 0;
        u->dirty_4k = 0;
        if (parts && u->eager) {
            // The tile takes title memory on the GPU's timeline, leaving out what GPU work wrote that no
            // flush carried yet (gpu/eager_units.h).
            gpu_eager_merge(u->eager - 1u, parts);
        } else if (upload_mask) {
            const u8* host = host_page(u, c.key, false, &last_sec);
            if (!host)
                drop_snapshot(u); // the tile gets zeros, which a snapshot wouldn't know
            // With a snapshot, GPU work may have written the tile since it was copied back.
            bool changed = host && u->snapshot && !c.fresh;
            s_uploads.push({u->tile, host, c.key, u, c.fresh, changed, 0, 0, 0, upload_mask,
                            (u16)(fill & upload_mask)});
        }
        u->flags &= ~(UNIT_DIRTY | UNIT_FRESH);
        // Taken where our own address of its CPU copy lets a download land without touching the title's.
        if (c.to_take) {
            // Only the page tables take pages, and give them back, under their lock: a page taken already
            // means the two disagree, and marking the unit taken would leave nothing to give the page
            // back with (every CPU write after that would stay off the tile).
            u16 newly_taken = 0;
            bool any_failed = false;
            for (u32 k = 0; k < c.op_take_count; k++) {
                if (taken[c.op_take_first + k])
                    newly_taken |= s_op_masks.items[c.op_take_first + k];
                else
                    any_failed = true;
            }
            u->flags &= ~UNIT_HOST_CURRENT;
            if (newly_taken) {
                u->taken_4k |= newly_taken;
                u->flags |= UNIT_TAKEN;
                // Keep the earliest active take point when widening a partially taken unit so on_taken
                // still waits for GPU work submitted after the earlier sub-pages were taken.
                if (!prev_taken) {
                    if (!take)
                        take = new_take_point();
                    u->take = take;
                }
            }
            if (any_failed) {
                LOG_W_ONCE("gpu", "page 0x%llx of a GPU-written unit was taken already; left to the CPU",
                           u->va);
            }
        }
    }
    u64 pt1 = (work_ticks || diff_ticks) ? prof_now_qpc() : 0;
    if (work_ticks)
        *work_ticks += pt1 - pt0;
    // Title memory is read from here on, with the pages taken above taken already: a CPU write to them now
    // faults and waits for the lock, so what is read is what goes up. Changed dwords are found first, to
    // stage exactly what goes up; snapshots change only once it is staged.
    u64 bytes = 0;
    s_runs.count = 0;
    for (u32 i = 0; i < s_uploads.count; i++) {
        Upload& up = s_uploads.items[i];
        up.window = nullptr;
        if (!up.host) {
            up.staged_bytes = 0;
            continue;
        }
        if (!up.changed && up.upload_mask == 0xFFFFu) {
            // The GPU copies the page from title memory itself where it can. It reads the page when the
            // copy runs, which may be after writes that follow this flush: those ended the page's watch,
            // so the page goes up again before any work submitted after them, and work submitted before
            // them reads memory the title was still writing on console too.
            GpuAddress w;
            if ((up.key & FRAME_KEY) && gpu_window_open_frame((void*)up.host, &w) &&
                w.available >= GPU_TILE_SIZE) {
                up.window = w.buffer;
                up.window_offset = w.offset;
                up.staged_bytes = 0;
                continue;
            }
            up.staged_bytes = GPU_TILE_SIZE;
            bytes += GPU_TILE_SIZE;
            continue;
        }
        u32 n = 0;
        if (up.changed) {
            n = page_diff_masked((const u32*)up.host, up.u->snapshot, up.upload_mask, s_page_runs,
                                 up.whole_mask);
        } else {
            u32 hp = 0;
            while (hp < 16) {
                while (hp < 16 && !(up.upload_mask & (1u << hp)))
                    hp++;
                if (hp >= 16)
                    break;
                u32 start = hp;
                while (hp < 16 && (up.upload_mask & (1u << hp)))
                    hp++;
                s_page_runs[n++] = {start * 1024u, (hp - start) * 1024u};
            }
        }
        up.first_run = s_runs.count;
        up.run_count = n;
        u32 run_bytes = 0;
        for (u32 r = 0; r < n; r++) {
            s_runs.push(s_page_runs[r]);
            run_bytes += s_page_runs[r].count * 4;
        }
        up.staged_bytes = n > PT_COPY_RUNS ? PAGE_WRITE_STAGED_BYTES : run_bytes;
        bytes += up.staged_bytes;
    }
    if (diff_ticks)
        *diff_ticks += prof_now_qpc() - pt1;
    return bytes;
}

static int compare_uploads_by_tile(const void* a, const void* b) {
    u32 ta = ((const Upload*)a)->tile;
    u32 tb = ((const Upload*)b)->tile;
    return ta < tb ? -1 : ta > tb ? 1 : 0;
}

static void sort_uploads_by_tile() {
    u32 n = s_uploads.count;
    if (n <= 1)
        return;
    if (n <= 32) {
        for (u32 i = 1; i < n; i++) {
            Upload key = s_uploads.items[i];
            u32 j = i;
            while (j > 0 && s_uploads.items[j - 1].tile > key.tile) {
                s_uploads.items[j] = s_uploads.items[j - 1];
                j--;
            }
            s_uploads.items[j] = key;
        }
    } else {
        qsort(s_uploads.items, n, sizeof(Upload), compare_uploads_by_tile);
    }
}

static bool record_upload_slice(ID3D12GraphicsCommandList* list, u32 start, u32 end, u64 slice_bytes,
                                u64* alloc_ticks, u64* copy_ticks, bool required) {
    if (start >= end)
        return false;
#ifdef SLUDGE_PIX_EVENTS
    // A failed list acquisition still runs the CPU rollback path. Never mark a null list.
    if (list)
        PIXBeginEvent(list, PIX_COLOR_DEFAULT, "SludgeMu/Coherence/Upload pages");
#endif
    u64 pt2 = alloc_ticks ? prof_now_qpc() : 0;
    // One region of the staging ring for this slice: growing the ring retires its buffer, which a list
    // being recorded can't lose.
    u64 at = 0;
    bool staged =
        list && slice_bytes && gpu_ring_alloc(&g_pt.staging, slice_bytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &at);
    if (required)
        for (u32 i = start; i < end; i++) {
            const Upload& up = s_uploads.items[i];
            // A promoted tile is fresh: what goes into it is title memory (staged) or zeros (a null host,
            // which needs no staging). Only title memory that found no staging would leave the tile
            // holding what the pool had; the slice's other uploads may have nothing to send (a page
            // rewritten with the values its snapshot holds).
            if (up.host && up.staged_bytes && !staged)
                FATAL("cannot record the upload of a page promoted from zeros (list %p, host %p, mask %04x, "
                      "%llu KiB): its mapping would name a tile whose contents aren't there", (void*)list,
                      (const void*)up.host, up.upload_mask, slice_bytes >> 10);
        }
    if (list && slice_bytes && !staged)
        LOG_E("gpu", "no staging memory for %llu KiB of title memory; it is uploaded later", slice_bytes >> 10);
    u64 pt3 = (alloc_ticks || copy_ticks) ? prof_now_qpc() : 0;
    if (alloc_ticks)
        *alloc_ticks += pt3 - pt2;
    bool recorded = false;
    bool used_wc = false;
    ID3D12Resource* run_pool = nullptr;
    ID3D12Resource* run_from = nullptr; // the staging ring, or a chunk's buffer
    u64 run_dst = 0, run_src = 0, run_bytes = 0;
    auto flush_whole_run = [&]() {
        if (run_bytes) {
            list->CopyBufferRegion(run_pool, run_dst, run_from, run_src, run_bytes);
            run_pool = nullptr;
            run_bytes = 0;
        }
    };
    // One more whole page from `from` at `src`, joined to the run before it where both ends continue it.
    auto add_whole_page = [&](const Upload& up, ID3D12Resource* pool, u64 dst, ID3D12Resource* from, u64 src) {
        if (run_bytes && run_pool == pool && run_from == from && run_dst + run_bytes == dst &&
            run_src + run_bytes == src) {
            run_bytes += GPU_TILE_SIZE;
        } else {
            flush_whole_run();
            run_pool = pool;
            run_from = from;
            run_dst = dst;
            run_src = src;
            run_bytes = GPU_TILE_SIZE;
        }
        g_pt.counters.whole_pages++;
        u32 up_route = (up.u->flags & UNIT_ROUTE_MASK) >> UNIT_ROUTE_SHIFT;
        if (up.key & FRAME_KEY)
            g_pt.counters.whole_frame++;
        if (up.u->flags & UNIT_GPU_LOCAL)
            g_pt.counters.whole_gpu_local++;
        g_pt.counters.whole_by_route[up_route]++;
        hot_note(g_pt.hot_up, up.u->va, up.key, up_route, 0);
        recorded = true;
    };
    for (u32 i = start; i < end; i++) {
        const Upload& up = s_uploads.items[i];
        u64 dst = 0;
        ID3D12Resource* pool = pool_tile(up.tile, &dst);
        if (up.window && list) {
            add_whole_page(up, pool, dst, up.window, up.window_offset);
            continue;
        }
        // Title memory holds what the unit's snapshot does: nothing goes up, and the unit is done. Without
        // this, a slice with nothing staged sent the unit down the "uploaded later" path below, which gave
        // the pages just taken back to the CPU and listed the unit again at every flush.
        if (up.changed && !up.run_count)
            continue;
        if (up.host && staged && (up.changed || up.upload_mask != 0xFFFFu)) {
            flush_whole_run();
            // The staged dwords are the snapshot's from now on: read once, so both hold the same values.
            // A shared zero snapshot has no buffer yet: it gets a private one, zero-filled, only because
            // dwords go up into it (a page with nothing to send stays shared).
            u32* snapshot =
                up.changed && up.run_count ? unit_snapshot_private(up.u, true) : nullptr;
            bool dispatch = snapshot && up.run_count > PT_COPY_RUNS; // only changed pages have that many
            for (u32 r = up.first_run; r < up.first_run + up.run_count; r++) {
                u64 offset = (u64)s_runs.items[r].first * 4, size = (u64)s_runs.items[r].count * 4;
                g_pt.counters.changed_dwords += size / 4;
                if (snapshot) {
                    // Copy title memory into the cached snapshot first, then stage from the snapshot so we
                    // still read `up.host` once while avoiding CPU reads from write-combined upload memory.
                    memcpy((u8*)snapshot + offset, up.host + offset, size);
                    if (dispatch)
                        continue;
                    mem_copy_wc_nofence(g_pt.staging.mapped + at, (const u8*)snapshot + offset, size);
                } else {
                    mem_copy_wc_nofence(g_pt.staging.mapped + at, up.host + offset, size);
                }
                if (size >= 128)
                    used_wc = true;
                list->CopyBufferRegion(pool, dst + offset, g_pt.staging.buffer, at, size);
                at += size;
            }
            if (dispatch) {
                page_write_stage(g_pt.staging.mapped + at, snapshot, &s_runs.items[up.first_run], up.run_count);
                page_write_record(list, pool->GetGPUVirtualAddress() + dst, g_pt.staging.address + at);
                at += PAGE_WRITE_STAGED_BYTES;
                used_wc = true;
            }
            g_pt.counters.changed_runs += up.run_count;
            g_pt.counters.changed_pages++;
            recorded = recorded || up.run_count;
            continue;
        }
        if (up.host && staged) {
            mem_copy_wc_nofence(g_pt.staging.mapped + at, up.host, GPU_TILE_SIZE);
            used_wc = true;
            add_whole_page(up, pool, dst, g_pt.staging.buffer, at);
            at += GPU_TILE_SIZE;
            continue;
        }
        flush_whole_run();
        // Defined meanwhile: a tile without data yet reads zeros (as does title memory without any), over
        // the sub-pages that go up. One holding data keeps it until its upload, which may hold GPU writes
        // zeros would lose.
        if (list && (!up.host || up.fresh) && up.upload_mask == 0xFFFFu) {
            list->CopyBufferRegion(pool, dst, g_pt.zeros, 0, GPU_TILE_SIZE);
            recorded = true;
        } else if (list && (!up.host || up.fresh)) {
            for (u32 at = 0, start, count; pt_mask_next_run(up.upload_mask, &at, &start, &count);)
                list->CopyBufferRegion(pool, dst + (u64)start * 4096, g_pt.zeros, 0, (u64)count * 4096);
            recorded = up.upload_mask != 0 || recorded;
        }
        if (up.host) {
            // Uploaded later; until then the tile isn't the newer copy for sub-pages just taken this flush.
            Unit* u = up.u;
            if (u->flags & UNIT_TAKEN) {
                u16 give_mask = (u16)(u->taken_4k & up.upload_mask);
                if (give_mask) {
                    u->taken_4k &= (u16)~give_mask;
                    if (!u->taken_4k)
                        u->flags &= ~UNIT_TAKEN;
                    give_subpages(u->va, give_mask);
                }
            }
            u->dirty_4k |= (u16)(up.upload_mask & ~up.whole_mask); // what was to go up, at the next flush
            u->fill_4k |= up.whole_mask;                          // still unknown to its snapshot
            list_unit(u, up.key);
        }
    }
    if (used_wc)
        mem_wc_fence();
    flush_whole_run();
    if (copy_ticks)
        *copy_ticks += prof_now_qpc() - pt3;
#ifdef SLUDGE_PIX_EVENTS
    if (list)
        PIXEndEvent(list);
#endif
    return recorded;
}

// --- tiles nothing maps ------------------------------------------------------------------------------

// Ends what a unit's tile needed (its watch, its pages taken from the CPU) and frees the tile: title
// memory is the only copy from now on, as for memory the GPU never reached. Page tables lock held.
static void release_unit(Unit* u, u64 key) {
    if (u->flags & UNIT_WATCHED) {
        end_armed_watches(u);
        watched_take(u->va);
    }
    if (u->flags & UNIT_TAKEN) {
        // Given back where it shows now. A frame shown nowhere stays taken until it is mapped and touched
        // again: on_taken then finds no tile and gives it back.
        u16 mask = u->taken_4k ? u->taken_4k : 0xFFFFu;
        u64 va = (key & FRAME_KEY) ? frame_address(key) : u->va;
        if (va)
            give_subpages(va, mask);
    }
    free_unit_tile(u);
    u->flags &= UNIT_LISTED | UNIT_PARKED; // a listed key finds nothing to do
    u->write_4k = 0;
    u->taken_4k = 0;
    if (key & FRAME_KEY)
        u->va = 0; // found again where it shows once it gets a tile again
}

// Tiles whose last entry went since the last flush and that nothing maps now. A unit the GPU can't have
// written (not taken) gives its tile up at once; a taken one returns it first (see Return). Memory only
// the GPU reaches keeps its tile: that is all of it, freed with the memory. Page tables lock held.
static void release_unmapped() {
    u32 tile;
    bool point = false;
    while (page_entries_next_unmapped(&g_pt.entries, &tile)) {
        u64 key = g_pt.tile_owner[tile];
        Unit* u = key ? unit_of(key) : nullptr;
        if (!u || u->tile != tile || (u->flags & UNIT_RETURNING) || !(u->flags & UNIT_CPU))
            continue;
        if (!(u->flags & UNIT_TAKEN)) {
            release_unit(u, key);
            continue;
        }
        if (!g_pt.return_buffer)
            continue; // no way back to title memory: the tile stays with its frame (logged at init)
        // The work that may have written it is submitted by now: the title unmapped the memory after the
        // work it ordered before, and later work no longer reaches the tile (this flush unmaps it, and
        // later submissions wait for this flush).
        if (!point) {
            GpuRetirePoint p;
            gpu_retire_point(&p);
            g_pt.return_points.push(p);
            point = true;
        }
        u->flags |= UNIT_RETURNING;
        g_pt.returns.push({key, tile, g_pt.return_points.count - 1, RETURN_NO_SLOT});
    }
}

// Goes through the returns: those mapped again meanwhile stay tiles; those whose title memory became
// current meanwhile (the CPU reached the page, see on_taken, or a device wrote it) are freed; so are
// those of a batch now copied, once the copy is written into title memory. Page tables lock held.
static void review_returns() {
    bool done = g_pt.return_submission && gpu_queue_completed(g_pt.slot) >= g_pt.return_submission;
    // With no returns left, a batch still being copied feeds nobody: the next batch's copies run after it
    // on the same queue.
    if (done || !g_pt.returns.count)
        g_pt.return_submission = 0;
    if (!g_pt.returns.count)
        return;
    u32 kept = 0;
    for (u32 i = 0; i < g_pt.returns.count; i++) {
        Return r = g_pt.returns.items[i];
        Unit* u = unit_of(r.key);
        if (!u || u->tile != r.tile || !(u->flags & UNIT_RETURNING))
            continue; // gone with its memory meanwhile
        if (page_entries_refs(&g_pt.entries, r.tile)) {
            // Mapped again: the tile stays the GPU's copy, kept in step as before.
            u->flags &= ~UNIT_RETURNING;
            list_unit(u, r.key);
            continue;
        }
        if (u->flags & UNIT_TAKEN) {
            if (!done || r.slot == RETURN_NO_SLOT) {
                g_pt.returns.items[kept++] = r; // waiting for the work that may write it, or for its copy
                continue;
            }
            if (u8* host = host_page(u, r.key, true)) {
                const u8* src = g_pt.return_mapped + (u64)r.slot * GPU_TILE_SIZE;
                u16 mask = u->taken_4k ? u->taken_4k : u->reach_4k; // never past the reach (see Reach)
                if (mask == 0xFFFFu) {
                    memcpy(host, src, GPU_TILE_SIZE);
                } else {
                    for (u32 hp = 0; hp < 16; hp++)
                        if (mask & (1u << hp))
                            memcpy(host + hp * 4096, src + hp * 4096, 4096);
                }
            }
            g_pt.returned++;
        }
        release_unit(u, r.key);
    }
    g_pt.returns.count = kept;
    // Retire points older than every return left go (returns are in the order their points were taken).
    u32 first = kept ? g_pt.returns.items[0].point : g_pt.return_points.count;
    if (first && first * 2 >= g_pt.return_points.count) {
        g_pt.return_points.count -= first;
        memmove(g_pt.return_points.items, g_pt.return_points.items + first,
                g_pt.return_points.count * sizeof(GpuRetirePoint));
        for (u32 i = 0; i < kept; i++)
            g_pt.returns.items[i].point -= first;
    }
}

// Whether a batch of returns can be copied now: none is being copied, and the GPU is done with the work
// that may have written the oldest. Page tables lock held.
static bool returns_ready() {
    return g_pt.returns.count && !g_pt.return_submission && g_pt.return_buffer &&
           gpu_retire_point_reached(g_pt.return_points.items[g_pt.returns.items[0].point]);
}

// Records the copies of the next batch of returns into the readback buffer on `list`; returns how many.
// Page tables lock held.
static u32 record_returns(ID3D12GraphicsCommandList* list) {
    if (!returns_ready())
        return 0;
    SLUDGE_PIX_GPU(list, "Coherence/Return tiles");
    u32 n = 0, checked = 0xFFFFFFFFu;
    bool reached = false;
    for (u32 i = 0; i < g_pt.returns.count && n < RETURN_TILES; i++) {
        Return& r = g_pt.returns.items[i];
        if (r.point != checked) {
            checked = r.point;
            reached = gpu_retire_point_reached(g_pt.return_points.items[r.point]);
        }
        if (!reached)
            break; // later returns wait for later work
        u64 src = 0;
        ID3D12Resource* pool = pool_tile(r.tile, &src);
        list->CopyBufferRegion(g_pt.return_buffer, (u64)n * GPU_TILE_SIZE, pool, src, GPU_TILE_SIZE);
        r.slot = n++;
    }
    return n;
}

// Maps what was translated and uploads what the CPU wrote since the last time, on the page tables'
// queue; title work submitted from then on waits for it (g_pt.last_submission). Page tables lock held.
// Where the GPU reads title page `va` now, for the address directory: through a segment page mapped to a
// tile (the segment starting in the page's granule, else the one reaching into it), through a window, or
// nowhere (routed nowhere yet, or nothing mapped there). Page tables lock held.
static void directory_update(u64 va) {
    u64 index = va >> PT_SEGMENT_SHIFT;
    u32 entries[2] = {};
    for (u64 k = 0; k < 2 && k <= index; k++) {
        if (index - k >= PT_MAX_SEGMENTS || !g_pt.segments[index - k].buffer)
            continue;
        const Segment& s = g_pt.segments[index - k];
        u64 offset = va - ((index - k) << PT_SEGMENT_SHIFT);
        if (offset >= PT_SEGMENT_SIZE)
            continue; // a granule's last page: past the end of the segment before
        entries[k] = page_entry(&g_pt.entries, (u32)(index - k), (u32)(offset >> MEM_PAGE_SHIFT));
        // A partial tile (see Reach) isn't published: a read of it misses, which routes it whole
        // (gpu_page_tables_route).
        if (pt_entry_publishable(entries[k])) {
            gpu_directory_set(va, s.buffer, offset);
            return;
        }
    }
    // A page served as zeros has no tile, but its segment page is still where the GPU must read it:
    // publish it, so computed reads find it and read zeros through the unmapped tile.
    for (u64 k = 0; k < 2 && k <= index; k++) {
        if ((entries[k] & (PT_ENTRY_VALUE | PT_ENTRY_PARTIAL_WRITE)) != PT_ENTRY_LOGICAL_ZERO)
            continue;
        if (index - k >= PT_MAX_SEGMENTS || !g_pt.segments[index - k].buffer)
            continue;
        const Segment& s = g_pt.segments[index - k];
        u64 offset = va - ((index - k) << PT_SEGMENT_SHIFT);
        if (offset >= PT_SEGMENT_SIZE)
            continue;
        gpu_directory_set(va, s.buffer, offset);
        return;
    }
    GpuAddress w;
    bool windowed =
        (entries[0] & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW || (entries[1] & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW;
    if (windowed && gpu_window_find(va, &w)) {
        gpu_directory_set(va, w.buffer, w.offset); // the directory view AddRefs the buffer itself
        if (!w.permanent)
            w.buffer->Release(); // find's owned reference
    } else
        gpu_directory_set(va, nullptr, 0);
}

// Programs built through HLSL note nothing for eager units (gpu/eager_units.h): once one is, every eager
// unit is lazy again, before the submission that may run it, and none is made eager any more. Page tables
// lock held.
static void eager_off_after_hlsl() {
    static bool s_off = false;
    if (s_off || !gpu_eager_available() || !shader_programs_built_hlsl())
        return;
    s_off = true;
    LOG_W("gpu", "a program was built through HLSL, whose stores eager units can't follow: pages the CPU keeps "
                 "reaching are copied back for the rest of the run");
    static u64 pages[GPU_EAGER_SLOTS];
    u32 n = gpu_eager_stop(pages, ARRAY_COUNT(pages));
    for (u32 i = 0; i < n; i++) {
        u64 key = 0;
        Unit* u = tiled_unit_at(pages[i], &key);
        if (u && u->eager) {
            demote_eager(u);
            if (u->flags & UNIT_CPU)
                list_unit(u, key);
        }
    }
}

// Placeholder pages served as zeros are promoted once their frame gains system memory or a tile: the
// flush maps them to a tile whose upload (or GPU-written contents) goes into this flush's work the
// same way a stale page's does, so no mapping names a tile before its contents are there. Runs after
// the stale pages resolve, so a page whose writer through another address materialized a tile there
// is promoted from that tile. Walks only the pages deferred since the last scan, and only when
// something could have changed (a tile allocated, a frame bound, or a page deferred): never the
// address space.
static int deferred_zero_order(const void* a, const void* b) {
    const DeferredZero* x = (const DeferredZero*)a;
    const DeferredZero* y = (const DeferredZero*)b;
    if (x->segment != y->segment)
        return x->segment < y->segment ? -1 : 1;
    if (x->page != y->page)
        return x->page < y->page ? -1 : 1;
    return 0;
}

static void promote_deferred_zeros_locked() {
    if (!g_pt.deferred_zeros.count)
        return;
    u64 bound_gen = mem_physical_bind_generation();
    if (g_pt.tile_generation == g_pt.deferred_seen_tiles && bound_gen == g_pt.deferred_seen_bound &&
        g_pt.deferred_zeros.count == g_pt.deferred_seen_count)
        return;
    g_pt.deferred_seen_tiles = g_pt.tile_generation;
    g_pt.deferred_seen_bound = bound_gen;
    // A page deferred, remapped, and deferred again before this scan is one page, not two. Sorting puts
    // the duplicates adjacent so they collapse without a search per deferral, and nothing is appended
    // to (or staled in) the list while it is being walked. Only a new deferral (the list grew since it
    // was last sorted) puts it out of order; a tile made elsewhere is no reason to sort it again.
    if (g_pt.deferred_zeros.count != g_pt.deferred_sorted) {
        qsort(g_pt.deferred_zeros.items, g_pt.deferred_zeros.count, sizeof(DeferredZero), deferred_zero_order);
        g_pt.deferred_sorted = g_pt.deferred_zeros.count;
    }
    u32 n = g_pt.deferred_zeros.count;
    u32 kept = 0;
    for (u32 i = 0; i < n; i++) {
        DeferredZero z = g_pt.deferred_zeros.items[i];
        if (kept && g_pt.deferred_zeros.items[kept - 1].segment == z.segment &&
            g_pt.deferred_zeros.items[kept - 1].page == z.page)
            continue; // the same page deferred again before this scan
        u32 entry = page_entry(&g_pt.entries, z.segment, z.page);
        if ((entry & (PT_ENTRY_VALUE | PT_ENTRY_PARTIAL_WRITE)) != PT_ENTRY_LOGICAL_ZERO)
            continue; // stale, remapped, or promoted since: the page says what it is now
        // The current page is the identity, never a generation remembered at deferral: a bound frame or
        // a tile a writer through another address made promotes it; nothing else does yet.
        u64 key = 0;
        bool tiled = tiled_unit_at(page_address(z.segment, z.page), &key) != nullptr;
        u64 pfn = (key & FRAME_KEY) ? (key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT : 0;
        if (!tiled && !(pfn && mem_physical_bound(pfn))) {
            g_pt.deferred_zeros.items[kept++] = z;
            continue;
        }
        // Map a tile now: its upload (or GPU-written contents) goes into this flush's work like a stale
        // page's. Fail closed when the page can't be resolved: no mapping names a tile that isn't.
        if (resolve_page(z.segment, z.page, (entry & PT_ENTRY_WRITABLE) != 0, ROUTE_OTHER)) {
            // Counted only when the page now names a tile: a resolve that deferred it again (its frame
            // lost its memory meanwhile) promoted nothing.
            if (pt_entry_mapped(page_entry(&g_pt.entries, z.segment, z.page)))
                g_pt.counters.promotions++;
        } else if (!(entry & PT_ENTRY_ROUTE_PIN) &&
                   !view_refs_is_pinned(g_pt.view_refs[z.segment], z.page)) {
            set_entry(z.segment, z.page, 0);
        }
    }
    // resolve_page never defers a page it promotes (bound or tiled), but if one was appended anyway it
    // stays for the next scan rather than being dropped with the compaction.
    u32 total = g_pt.deferred_zeros.count;
    u32 extra = total > n ? total - n : 0;
    if (extra) {
        memmove(&g_pt.deferred_zeros.items[kept], &g_pt.deferred_zeros.items[n],
                (usize)extra * sizeof(DeferredZero));
        kept += extra;
    }
    g_pt.deferred_zeros.count = kept;
    // Records appended during the scan are neither sorted nor checked, and removed ones leave the rest
    // in order: an append leaves the list owing a scan (and a sort), a removal leaves it clean.
    g_pt.deferred_seen_count = extra ? 0xFFFFFFFFu : kept;
    g_pt.deferred_sorted = extra ? 0xFFFFFFFFu : kept;
}

// Whether the flush must run to promote deferred zeros: a tile was allocated, a frame gained system
// memory, or a page was deferred since the last scan. Read under the page tables lock (shared in the
// no-work fast path), like the counters it compares.
static bool deferred_zeros_pending() {
    return g_pt.deferred_zeros.count &&
           (g_pt.tile_generation != g_pt.deferred_seen_tiles ||
            mem_physical_bind_generation() != g_pt.deferred_seen_bound ||
            g_pt.deferred_zeros.count != g_pt.deferred_seen_count);
}

// Whether device writes finished since units were parked. Page tables lock held.
static bool units_unparkable() {
    return g_pt.parked.count && mem_device_writes_finished() != g_pt.parked_at;
}

// Units parked become work again once device writes finished: those writes may have been theirs. The reports
// of what was written come later (on_written, from whichever thread found them finished), and work that needs
// the data may be submitted before. Page tables lock held.
static void unpark_units() {
    u32 finished = mem_device_writes_finished(); // before the looks that may park units again
    if (finished == g_pt.parked_at)
        return;
    g_pt.parked_at = finished;
    for (u32 i = 0; i < g_pt.parked.count; i++) {
        Unit* u = unit_of(g_pt.parked.items[i]);
        if (u && (u->flags & UNIT_PARKED)) {
            u->flags &= ~UNIT_PARKED;
            list_unit(u, g_pt.parked.items[i]);
        }
    }
    g_pt.parked.count = 0;
}

static void flush_locked() {
    unpark_units();
    eager_off_after_hlsl();
    // Windows removed since the last flush (replaced or remapped): their directory entries still
    // name the removed windows' views, so re-mark the pages and this flush rewrites them (dropping
    // the stale views). Drain takes the windows lock under the page-tables lock (translate order).
    {
        u64* removed_spans = nullptr;
        u32 removed_count = 0;
        if (gpu_window_take_removed_spans(&removed_spans, &removed_count)) {
            for (u32 i = 0; i + 1 < removed_count; i += 2) {
                u64 base = ALIGN_DOWN(removed_spans[i], MEM_PAGE_SIZE);
                for (u64 va = base; va < removed_spans[i + 1]; va += MEM_PAGE_SIZE)
                    directory_mark(va);
            }
            free(removed_spans);
        }
    }
    gpu_ring_trim(&g_pt.staging); // what a burst of uploads grew it to goes back (nothing taken yet)
    for (u32 i = 0; i < g_pt.stale.count; i++) {
        const StalePage& p = g_pt.stale.items[i];
        u32 entry = page_entry(&g_pt.entries, p.segment, p.page);
        if ((entry & PT_ENTRY_VALUE) == PT_ENTRY_STALE &&
            !resolve_page(p.segment, p.page, (entry & PT_ENTRY_WRITABLE) != 0, ROUTE_STALE)) {
            // No longer graphics memory: clear back to unrouted unless a live view or route pin holds it.
            if (!(entry & PT_ENTRY_ROUTE_PIN) && !view_refs_is_pinned(g_pt.view_refs[p.segment], p.page))
                set_entry(p.segment, p.page, 0);
            else
                set_entry(p.segment, p.page, PT_ENTRY_EMPTY | (entry & PT_ENTRY_ROUTE_PIN));
        }
    }
    // Placeholder pages served as zeros whose frame gained memory or a tile are mapped now, after the
    // stale pages above resolved (a writer through another address materialized its tile there): their
    // upload is in this flush's list before apply_maps, so no mapping names a tile that isn't there.
    promote_deferred_zeros_locked();
    g_pt.stale.count = 0;
    // With stale pages resolved again, what nothing maps any more is known: a frame the title moved since
    // the last flush shows where it went and keeps its tile.
    review_returns();
    release_unmapped();
    // Entries change on the CPU now and go up with this flush's list, after its mappings and uploads.
    for (u32 i = 0; i < g_pt.directory_pages.count; i++)
        directory_update(g_pt.directory_pages.items[i]);
    g_pt.directory_pages.count = 0;
    bool returning = returns_ready();
    if (!g_pt.work.count && !g_pt.maps.count && !gpu_directory_pending() && !returning && !gpu_eager_pending()) {
        release_freed_tiles(); // no mapping change pending: counted flushes unmapped them already
        return;
    }
    bool prof = prof_enabled();
    u64 work_ticks = 0, diff_ticks = 0, alloc_ticks = 0, copy_ticks = 0, begin_ticks = 0, exec_ticks = 0;
    u64 rec_t0 = prof ? prof_now_qpc() : 0;
    u64 total_bytes = prepare_units(prof ? &work_ticks : nullptr, prof ? &diff_ticks : nullptr);
    sort_uploads_by_tile();
    // A logical-zero page became a real tile this flush: no mapping may name one before its upload is
    // submitted. Every slice goes through the chunk loop and is submitted, even when all uploads would
    // fit the final list.
    bool premap = g_pt.premap;
    u32 upload_pos = 0;
    u64 rem_bytes = total_bytes;
    u32 unviewed[GPU_TILE_MAX_HEAPS];
    u32 unviewed_count = 0;
    // Once a list can't be begun, the rest of this flush records nothing (one failure per flush, not per
    // slice): record_upload_slice without a list gives the pages it took back to the CPU and lists their
    // units again, and the directory, eager tables and returns stay pending, all for the next flush.
    bool can_record = true;
    if (total_bytes > PT_STAGING_CHUNK || premap) {
        // Large upload bursts stream through <= 32 MiB copy lists so g_pt.staging stays within soft_cap
        // and CPU staging overlaps with GPU PCIe DMA.
        map_pool_heaps(unviewed, &unviewed_count);
        while (upload_pos < s_uploads.count) {
            u32 end = upload_pos;
            u64 slice_bytes = 0;
            while (end < s_uploads.count &&
                   (end == upload_pos || slice_bytes + s_uploads.items[end].staged_bytes <= PT_STAGING_CHUNK)) {
                slice_bytes += s_uploads.items[end].staged_bytes;
                end++;
            }
            if (end == s_uploads.count && !premap)
                break; // final slice shares the last list with directory, returns, and maps
            u32 entry = 0;
            u64 b0 = prof ? prof_now_qpc() : 0;
            ID3D12GraphicsCommandList8* cl = can_record ? begin_pooled_list(&entry) : nullptr;
            can_record = cl != nullptr;
            if (prof)
                begin_ticks += prof_now_qpc() - b0;
            // A promoted page's mapping is applied by this flush whatever happens to its upload: without
            // a list it would name a tile holding what the pool had. Only a removed device (nothing
            // shows) gives such pages back like any other.
            if (!cl && premap && !pt_device_removed())
                FATAL("cannot record the upload of a page promoted from zeros: its mapping would name a tile "
                      "whose contents aren't there");
            bool chunk_copied = record_upload_slice(cl, upload_pos, end, slice_bytes,
                                                    prof ? &alloc_ticks : nullptr, prof ? &copy_ticks : nullptr,
                                                    premap && cl);
            bool closed = cl && close_pooled_list(cl, entry, "upload list");
            if (closed && premap && slice_bytes && !chunk_copied)
                FATAL("a page promoted from zeros recorded no upload: its mapping would name a tile whose "
                      "contents aren't there");
            // A slice with nothing recorded (no staging memory: the uploads stay listed for the next
            // flush) is left unsubmitted; the next begin takes the same entry again.
            if (closed && chunk_copied) {
                u64 e0 = prof ? prof_now_qpc() : 0;
                ID3D12CommandList* lists[] = {cl};
                u64 number = gpu_queue_execute(g_pt.queue, g_pt.slot, 1, lists);
                release_unviewed_heaps(unviewed, &unviewed_count);
                if (prof)
                    exec_ticks += prof_now_qpc() - e0;
                gpu_list_pool_submitted(&g_pt.lists, entry, number);
                gpu_ring_submitted(&g_pt.staging, number);
                g_pt.last_submission = number;
            }
            rem_bytes -= slice_bytes;
            upload_pos = end;
        }
    }
    u32 list_entry = 0;
    ID3D12GraphicsCommandList8* l = nullptr;
    bool has_list_work = (upload_pos < s_uploads.count) || gpu_directory_pending() || returning || gpu_eager_pending();
    bool copied = false;
    ID3D12Resource* units_staging = nullptr;
    ID3D12Resource* directory_staging = nullptr;
    u32 returned = 0;
    if (has_list_work) {
        u64 pt_t0 = prof ? prof_now_qpc() : 0;
        l = can_record ? begin_pooled_list(&list_entry) : nullptr;
        u64 pt_t1 = prof ? prof_now_qpc() : 0;
        if (prof)
            begin_ticks += pt_t1 - pt_t0;
        // With premap every upload went through the chunk loop above: none is left for this list.
        copied = record_upload_slice(l, upload_pos, s_uploads.count, rem_bytes,
                                     prof ? &alloc_ticks : nullptr, prof ? &copy_ticks : nullptr, premap && l);
        // The directory takes a second region of the staging ring. Growing the ring for it retires the buffer
        // the units' copies read, so the list holds that buffer until it is submitted.
        units_staging = copied ? g_pt.staging.buffer : nullptr;
        if (units_staging)
            units_staging->AddRef();
        bool dir_copied = l && gpu_directory_record(l, &g_pt.staging);
        copied = dir_copied || copied;
        // The eager units' tables (and merges) take a third region: hold the directory's buffer only if
        // distinct.
        if (dir_copied && g_pt.staging.buffer && g_pt.staging.buffer != units_staging) {
            directory_staging = g_pt.staging.buffer;
            directory_staging->AddRef();
        }
        copied = (l && gpu_eager_record(l, &g_pt.staging)) || copied;
        returned = l ? record_returns(l) : 0;
        copied = copied || returned;
        if (l && !close_pooled_list(l, list_entry, "list")) {
            copied = false; // removed device: nothing to submit
            returned = 0;
        }
    }
    u64 pt_t2 = prof ? prof_now_qpc() : 0;
    if (prof) {
        if (begin_ticks || has_list_work)
            prof_record(PROF_PT_BEGIN_LIST, prof_qpc_to_us(begin_ticks), 0, "gpu", "PTBeginList");
        prof_record(PROF_PT_REC_WORK, prof_qpc_to_us(work_ticks), s_uploads.count);
        prof_record(PROF_PT_REC_DIFF, prof_qpc_to_us(diff_ticks), s_runs.count);
        prof_record(PROF_PT_REC_ALLOC, prof_qpc_to_us(alloc_ticks), total_bytes);
        prof_record(PROF_PT_REC_COPY, prof_qpc_to_us(copy_ticks), total_bytes);
        prof_counter_add(PROF_CNT_UPLOAD_BYTES, total_bytes);
        u64 rec_total = pt_t2 - rec_t0;
        u64 rec_excl = rec_total > (begin_ticks + exec_ticks) ? rec_total - (begin_ticks + exec_ticks) : 0;
        prof_record(PROF_PT_RECORD_UNITS, prof_qpc_to_us(rec_excl), 0, "gpu", "PTRecordUnits");
    }
    if (!copied && !g_pt.maps.count) {
        if (directory_staging)
            directory_staging->Release();
        if (units_staging)
            units_staging->Release();
        if (unviewed_count) {
            g_pt.last_submission = gpu_queue_execute(g_pt.queue, g_pt.slot, 0, nullptr);
            release_unviewed_heaps(unviewed, &unviewed_count);
        }
        g_pt.premap = false; // nothing is mapped: every promoted page's upload was submitted
        release_freed_tiles(); // no mapping change pending: counted flushes unmapped them already
        if (prof && exec_ticks)
            prof_record(PROF_PT_EXECUTE, prof_qpc_to_us(exec_ticks), 0, "gpu", "PTExecute");
        return; // only units waiting for devices
    }
    map_pool_heaps(unviewed, &unviewed_count); // before copies reach new tiles through the view
    // A page changed several times since the last flush has several maps: each maps what the page shows
    // now, so their order doesn't matter.
    for (u32 i = 0; i < g_pt.maps.count; i++) {
        PendingMap& m = g_pt.maps.items[i];
        m.tile = pt_entry_tile(page_entry(&g_pt.entries, m.segment, m.page));
    }
    qsort(g_pt.maps.items, g_pt.maps.count, sizeof(PendingMap), compare_maps);
    apply_maps();
    g_pt.premap = false; // every promoted page's upload was submitted before its mapping
    u64 pt_t3 = prof ? prof_now_qpc() : 0;
    if (prof)
        prof_record(PROF_PT_APPLY_MAPS, prof_qpc_to_us(pt_t3 - pt_t2), 0, "gpu", "PTApplyMaps");
    ID3D12CommandList* lists[] = {l};
    u64 number = gpu_queue_execute(g_pt.queue, g_pt.slot, copied ? 1 : 0, lists); // after the mappings
    release_unviewed_heaps(unviewed, &unviewed_count);
    release_freed_tiles(); // their unmapping is counted now
    if (prof)
        prof_record(PROF_PT_EXECUTE, prof_qpc_to_us(exec_ticks + (prof_now_qpc() - pt_t3)), 0, "gpu",
                    "PTExecute");
    if (units_staging) {
        if (units_staging == g_pt.staging.buffer)
            units_staging->Release();
        else
            gpu_retire(units_staging); // ring grew mid-flush: keep alive past this list
    }
    if (directory_staging) {
        if (directory_staging == g_pt.staging.buffer)
            directory_staging->Release();
        else
            gpu_retire(directory_staging);
    }
    if (copied) {
        gpu_list_pool_submitted(&g_pt.lists, list_entry, number);
        gpu_ring_submitted(&g_pt.staging, number);
    }
    if (returned)
        g_pt.return_submission = number;
    g_pt.last_submission = number;
}

static bool returns_actionable() {
    return pt_returns_actionable(g_pt.returns.count, g_pt.return_submission,
                                 g_pt.return_submission ? gpu_queue_completed(g_pt.slot) : 0,
                                 !g_pt.return_submission && returns_ready());
}

static bool work_pending() {
    return g_pt.work.count || units_unparkable() || g_pt.maps.count || g_pt.freed_tiles.count ||
           g_pt.stale.count || g_pt.directory_pages.count || returns_actionable() ||
           gpu_directory_pending() || gpu_window_removed_pending() || deferred_zeros_pending();
}

static void report_hot(const char* label, const HotRegion* tbl, bool show_wait) {
    if (!prof_enabled())
        return;
    u32 top[4] = {};
    u32 n = 0;
    for (u32 i = 0; i < HOT_BUCKETS; i++) {
        if (!tbl[i].count)
            continue;
        u32 pos = n;
        while (pos > 0 && tbl[i].count > tbl[top[pos - 1]].count) {
            if (pos < 4)
                top[pos] = top[pos - 1];
            pos--;
        }
        if (pos < 4) {
            top[pos] = i;
            if (n < 4)
                n++;
        }
    }
    if (!n)
        return;
    char buf[768];
    int off = 0;
    for (u32 k = 0; k < n && off < (int)sizeof(buf) - 1; k++) {
        const HotRegion& h = tbl[top[k]];
        int w;
        if (show_wait && h.alias_va) {
            w = snprintf(buf + off, sizeof(buf) - (usize)off,
                         "%s0x%llx(cnt=%u wait=%ums r=%u fl=0x%x f=%u ali=0x%llx(fl=0x%x,n=%u))",
                         k ? " " : "", (unsigned long long)h.sample_va, h.count, h.wait_ms, h.route, h.flags,
                         (u32)h.is_frame, (unsigned long long)h.alias_va, h.alias_flags, h.alias_count);
        } else if (show_wait) {
            w = snprintf(buf + off, sizeof(buf) - (usize)off,
                         "%s0x%llx(cnt=%u wait=%ums r=%u fl=0x%x f=%u)", k ? " " : "",
                         (unsigned long long)h.sample_va, h.count, h.wait_ms, h.route, h.flags,
                         (u32)h.is_frame);
        } else if (h.alias_va) {
            w = snprintf(buf + off, sizeof(buf) - (usize)off,
                         "%s0x%llx(cnt=%u r=%u fl=0x%x f=%u ali=0x%llx(fl=0x%x,n=%u))", k ? " " : "",
                         (unsigned long long)h.sample_va, h.count, h.route, h.flags, (u32)h.is_frame,
                         (unsigned long long)h.alias_va, h.alias_flags, h.alias_count);
        } else {
            w = snprintf(buf + off, sizeof(buf) - (usize)off, "%s0x%llx(cnt=%u r=%u fl=0x%x f=%u)",
                         k ? " " : "", (unsigned long long)h.sample_va, h.count, h.route, h.flags,
                         (u32)h.is_frame);
        }
        if (w > 0)
            off += w < (int)sizeof(buf) - off ? w : (int)sizeof(buf) - off - 1;
    }
    LOG_I("gpu", "page tables top %s: %s", label, buf);
}

// Logs what the counters did since the last report: at most every REPORT_MS, and only when something moved.
static void report(const Counters& now, const Counters& then, u64 ms, u32 snapshots, u32 snap_zero,
                   u32 snap_backing, u32 spare, u64 returning_bytes, u64 freed_bytes,
                   u32 logical_zero, u32 logical_zero_then, const HotRegion* hot_up,
                   const HotRegion* hot_dl) {
    if (!memcmp(&now, &then, sizeof(now)) && logical_zero == logical_zero_then)
        return;
    double seconds = (double)ms / 1000.0;
    LOG_I("gpu",
          "page tables, last %.0f s: %llu pages copied back (%.1f/s) after %llu CPU faults on taken pages, "
          "%llu of them waited for GPU work (%llu ms, %llu gave up); %llu CPU writes ended watches (%llu "
          "found by a take before their report); "
          "uploads: %llu whole pages (gpu_local %llu, frames %llu), %llu pages as changed dwords (%llu dwords in %llu runs); %llu pages "
          "GPU write views reach are GPU read-only; snapshots %llu MiB logical (%u shared zero, %u "
          "private), %llu MiB private backing, %llu MiB spare; tiles nothing maps: %llu MiB returning to "
          "title memory, %llu MiB let go "
          "(mapped until the flush that counts their unmapping); shadow %llu stale frame "
          "generations, %llu tile owner mismatches, %llu mask mismatches; "
          "route_up(nocpu/gloc/unbnd/nonctg/tiled/stale=%llu/%llu/%llu/%llu/%llu/%llu) "
          "route_dl(%llu/%llu/%llu/%llu/%llu/%llu); logical-zero entries: %u active (not unique frames), "
          "%llu promotions",
          seconds, now.downloads - then.downloads, (double)(now.downloads - then.downloads) / seconds,
          now.taken_faults - then.taken_faults, now.waited - then.waited, (now.wait_us - then.wait_us) / 1000,
          now.wait_timeouts - then.wait_timeouts, now.watch_faults - then.watch_faults,
          now.unreported_writes - then.unreported_writes,
          now.whole_pages - then.whole_pages, now.whole_gpu_local - then.whole_gpu_local,
          now.whole_frame - then.whole_frame, now.changed_pages - then.changed_pages,
          now.changed_dwords - then.changed_dwords, now.changed_runs - then.changed_runs,
          now.clipped - then.clipped, ((u64)snapshots * GPU_TILE_SIZE) >> 20,
          snap_zero, snap_backing, ((u64)snap_backing * GPU_TILE_SIZE) >> 20,
          ((u64)spare * GPU_TILE_SIZE) >> 20, returning_bytes >> 20, freed_bytes >> 20,
          now.stale_generations - then.stale_generations, now.owner_mismatches - then.owner_mismatches,
          now.mask_mismatches - then.mask_mismatches,
          now.whole_by_route[ROUTE_NO_CPU] - then.whole_by_route[ROUTE_NO_CPU],
          now.whole_by_route[ROUTE_GPU_LOCAL] - then.whole_by_route[ROUTE_GPU_LOCAL],
          now.whole_by_route[ROUTE_UNBOUND] - then.whole_by_route[ROUTE_UNBOUND],
          now.whole_by_route[ROUTE_NONCONTIG] - then.whole_by_route[ROUTE_NONCONTIG],
          now.whole_by_route[ROUTE_ANY_TILED] - then.whole_by_route[ROUTE_ANY_TILED],
          now.whole_by_route[ROUTE_STALE] - then.whole_by_route[ROUTE_STALE],
          now.downloads_by_route[ROUTE_NO_CPU] - then.downloads_by_route[ROUTE_NO_CPU],
          now.downloads_by_route[ROUTE_GPU_LOCAL] - then.downloads_by_route[ROUTE_GPU_LOCAL],
          now.downloads_by_route[ROUTE_UNBOUND] - then.downloads_by_route[ROUTE_UNBOUND],
          now.downloads_by_route[ROUTE_NONCONTIG] - then.downloads_by_route[ROUTE_NONCONTIG],
          now.downloads_by_route[ROUTE_ANY_TILED] - then.downloads_by_route[ROUTE_ANY_TILED],
          now.downloads_by_route[ROUTE_STALE] - then.downloads_by_route[ROUTE_STALE], logical_zero,
          now.promotions - then.promotions);
    if (gpu_eager_available()) {
        EagerStats e;
        gpu_eager_stats(&e);
        if (e.live || e.added || e.removed)
            LOG_I("gpu", "eager units, last %.0f s: %u now, %u made, %u made lazy again; %u merges, %u flushes",
                  seconds, e.live, e.added, e.removed, e.merges, e.flushes);
    }
    report_hot("dl", hot_dl, true);
    report_hot("up", hot_up, false);
}

// Coverage epochs (see gpu_page_tables_epoch). A full flush (polling device writes, draining the watch
// reports) takes the next epoch before it polls, so all a submission that took an older epoch needs was
// there for it to find: device writes finished before the poll, reports pushed and units listed before it
// took the lock (the epoch is taken with a locked increment, ordered after the submission's locked read).
// Once its work is submitted (last_submission set, under the lock) it raises g_pt_covered to its epoch.
// Full flushes may finish out of epoch order, so covered only ever grows.
static volatile LONG64 g_pt_epoch = 1;
static volatile LONG64 g_pt_covered = 0;

static void publish_covered(LONG64 epoch) {
    for (LONG64 seen = g_pt_covered; seen < epoch;) {
        LONG64 prev = InterlockedCompareExchange64(&g_pt_covered, epoch, seen);
        if (prev == seen)
            break;
        seen = prev;
    }
}

u64 gpu_page_tables_epoch() {
    return (u64)InterlockedCompareExchange64(&g_pt_epoch, 0, 0);
}

bool gpu_page_tables_covers(u64 epoch) {
    return epoch && g_pt.live && (u64)InterlockedCompareExchange64(&g_pt_covered, 0, 0) > epoch;
}

// Flushes what is pending and returns the page table work submitted so far. Under the lock: another
// thread's flush may hold what the caller's work needs and not be submitted yet.
static u64 flush(bool poll = true, bool flush_watches = true) {
    LONG64 epoch = poll && flush_watches ? InterlockedIncrement64(&g_pt_epoch) : 0;
    if (poll)
        mem_poll_device_writes(); // writes finished since go up now
    u64 now_ms = GetTickCount64();
    Counters now, then;
    HotRegion hot_up[HOT_BUCKETS];
    HotRegion hot_dl[HOT_BUCKETS];
    u64 ms = 0;
    u32 snapshots = 0;
    u32 snap_zero = 0;
    u32 snap_backing = 0;
    u32 snap_spare = 0;
    u64 returning_bytes = 0;
    u64 freed_bytes = 0;
    u32 logical_zero = 0;
    u32 logical_zero_then = 0;
    u64 lock_t0 = prof_enabled() ? prof_now_qpc() : 0;
    // Fast path: most submissions have no new page-table work and don't need an exclusive lock.
    // Taking g_pt.lock shared still serializes behind any in-flight flush_locked() so callers never
    // read a stale last_submission before a concurrent flush finishes submitting.
    AcquireSRWLockShared(&g_pt.lock);
    u64 lock_ticks = lock_t0 ? (prof_now_qpc() - lock_t0) : 0;
    if (!pt_flush_needed(flush_watches, g_pt_watch_inbox.pending != 0, work_pending(),
                         now_ms - g_pt.report_ms >= REPORT_MS)) {
        u64 last = g_pt.last_submission;
        // Nothing reported, listed or polled is left over: what the epoch covers went up by `last`.
        if (epoch)
            publish_covered(epoch);
        ReleaseSRWLockShared(&g_pt.lock);
        if (lock_t0)
            prof_record(PROF_PT_LOCK_WAIT, prof_qpc_to_us(lock_ticks), 0, "gpu", "PTLockWait");
        return last;
    }
    ReleaseSRWLockShared(&g_pt.lock);
    u64 lock_t1 = lock_t0 ? prof_now_qpc() : 0;
    AcquireSRWLockExclusive(&g_pt.lock);
    if (lock_t0)
        lock_ticks += prof_now_qpc() - lock_t1;
    if (flush_watches || work_pending()) {
        drain_pt_watch_inbox_locked();
        if (work_pending())
            flush_locked();
    }
    if (epoch)
        publish_covered(epoch); // drained and flushed: what it covers went up by last_submission
    u64 last = g_pt.last_submission;
    if (now_ms - g_pt.report_ms >= REPORT_MS) {
        now = g_pt.counters;
        then = g_pt.reported;
        ms = g_pt.report_ms ? now_ms - g_pt.report_ms : REPORT_MS;
        snapshots = g_pt.snapshots;
        snap_zero = g_pt.snap_zero;
        snap_backing = g_pt.snapshots - g_pt.snap_zero;
        snap_spare = g_pt.spare_count;
        // Unmapped tiles held by reason, both exact counts: a return's tile is one nothing maps, going back
        // to title memory; a freed tile is one its unit let go, still mapped until the flush counts it.
        returning_bytes = (u64)g_pt.returns.count * GPU_TILE_SIZE;
        freed_bytes = (u64)g_pt.freed_tiles.count * GPU_TILE_SIZE;
        logical_zero = g_pt.entries.logical_zero;
        logical_zero_then = g_pt.reported_logical_zero;
        g_pt.reported_logical_zero = logical_zero;
        g_pt.reported = g_pt.counters;
        g_pt.report_ms = now_ms;
        // Staging trim on this report cadence too: flush_locked trims it only when page work
        // is pending, so an upload-quiet stretch still bounds its retention here.
        gpu_ring_trim(&g_pt.staging);
        memcpy(hot_up, g_pt.hot_up, sizeof(hot_up));
        memcpy(hot_dl, g_pt.hot_dl, sizeof(hot_dl));
        memset(g_pt.hot_up, 0, sizeof(g_pt.hot_up));
        memset(g_pt.hot_dl, 0, sizeof(g_pt.hot_dl));
    }
    ReleaseSRWLockExclusive(&g_pt.lock);
    if (lock_t0)
        prof_record(PROF_PT_LOCK_WAIT, prof_qpc_to_us(lock_ticks), 0, "gpu", "PTLockWait");
    if (ms)
        report(now, then, ms, snapshots, snap_zero, snap_backing, snap_spare, returning_bytes,
               freed_bytes, logical_zero, logical_zero_then, hot_up, hot_dl);
    return last;
}

static void submit_queue(ID3D12CommandQueue* queue, bool poll, bool flush_watches = true) {
    if (!g_pt.live)
        return;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 last = flush(poll, flush_watches);
    if (last)
        gpu_queue_wait_pt(queue, g_pt.fence, last);
    if (t0)
        prof_record(PROF_PT_SUBMIT, prof_qpc_to_us(prof_now_qpc() - t0), 0, "gpu", "PageTablesSubmit");
}

void gpu_page_tables_submit(ID3D12CommandQueue* queue) {
    submit_queue(queue, true, true);
}

void gpu_page_tables_submit_polled(ID3D12CommandQueue* queue) {
    submit_queue(queue, false, true);
}

void gpu_page_tables_submit_pending(ID3D12CommandQueue* queue) {
    submit_queue(queue, false, false);
}

// --- frame-read tile packing -------------------------------------------------------------------------

// Whole frame-read heaps the pool was asked to evacuate (gpu_page_tables_request_pack); 0: none asked.
// download_lock itself is the admission (a submission holds it shared while it may read the tiles the pack
// moves, on_taken exclusive while it hands a page back), so the pack takes it exclusively instead of
// counting admissions; 0 cancels a request.
static volatile long s_pack_heaps = 0;

void gpu_page_tables_request_pack(u32 heaps) {
    InterlockedExchange(&s_pack_heaps, (long)heaps);
}

void gpu_page_tables_read_begin() {
    AcquireSRWLockShared(&g_pt.download_lock);
}

void gpu_page_tables_read_end() {
    ReleaseSRWLockShared(&g_pt.download_lock);
}

// A frame-read tile the pack may move: a frame's unit holds it, nothing has taken or is returning it, no
// eager slot tracks it, and an entry maps it (the copy's source; a tile no entry maps has no page to copy
// from, and a stale or unpinned page keeps its unit's tile that way). Page tables and pool locks held; only
// page-table state is read, so no other lock is taken under them.
static bool pack_eligible(u32 tile) {
    u64 key = g_pt.tile_owner[tile];
    if (!(key & FRAME_KEY))
        return false;
    Unit* u = unit_of(key);
    if (!u || u->tile != tile)
        return false;
    if (u->flags & (UNIT_TAKEN | UNIT_RETURNING) || u->taken_4k)
        return false;
    if (u->eager)
        return false;
    return page_entries_refs(&g_pt.entries, tile) != 0;
}

// One source heap's move: the destination tile per heap offset, and the first segment page that mapped
// each old tile. The segment's mapping is still the old tile when the copy runs (the mappings follow the
// copy), so that page is the copy's source.
struct PackMove {
    u32 base;
    const u32* to;
    u32* seg;
    u32* page;
    bool rewrite;
};

static void pack_visit(void* context, u32 index, u32 page) {
    PackMove* m = (PackMove*)context;
    u32 entry = page_entry(&g_pt.entries, index, page);
    u32 tile = pt_entry_tile(entry);
    if (tile == PT_NO_TILE || tile < m->base || tile >= m->base + GPU_TILE_HEAP_TILES)
        return;
    u32 off = tile - m->base;
    u32 dest = m->to[off];
    if (dest == GPU_NO_TILE)
        return;
    if (!m->rewrite) {
        if (m->seg[off] == GPU_NO_TILE) {
            m->seg[off] = index;
            m->page[off] = page;
        }
        return;
    }
    // Every entry flag (writability, route pin, partial write and read) follows the page.
    set_entry(index, page, (dest + 1) | (entry & ~PT_ENTRY_VALUE));
}

// The pack proper: both locks held exclusively and no admission outstanding, so nothing may be reading the
// tiles it moves.
static void pack_locked() {
    // Clean mappings only, and nothing in flight: the pack changes entries and applies its own maps, and
    // work still running could read a tile its copies read. Both are checked without waiting.
    if (g_pt.maps.count || g_pt.stale.count || g_pt.freed_tiles.count ||
        gpu_queue_completed(g_pt.slot) < g_pt.last_submission)
        return;
    GpuRetirePoint handed;
    gpu_handed_point(&handed);
    if (gpu_retire_point_wait(handed, 0) != GpuWaitResult::Complete)
        return;
    if (s_pack_heaps <= 0)
        return;
    // The list first, before the pool reserves a move it couldn't undo: without one (out of memory, removed
    // device) the pack is skipped and its request stays recorded. The queue is idle, so the pool reuses a
    // list here and never grows.
    u32 list_entry = 0;
    ID3D12GraphicsCommandList8* l = begin_pooled_list(&list_entry);
    if (!l)
        return;
    // Consume the request only once this attempt can run: a skipped pack leaves the surplus recorded.
    long heaps = InterlockedExchange(&s_pack_heaps, 0);
    // Under the locks, so one pack runs at a time and the scratch arrays are not shared.
    static u32 old_tiles[GPU_TILE_HEAP_TILES], new_tiles[GPU_TILE_HEAP_TILES];
    static u32 to[GPU_TILE_HEAP_TILES], seg[GPU_TILE_HEAP_TILES], page[GPU_TILE_HEAP_TILES];
    u32 count = 0;
    if (heaps <= 0 || !gpu_tiles_pack_frame_reads(pack_eligible, old_tiles, new_tiles, &count) || !count) {
        // Nothing to evacuate now: no repeated scans without new pressure (request consumed). The empty
        // list stays unsubmitted; the next begin takes the same entry again.
        close_pooled_list(l, list_entry, "frame-read tile packing list");
        return;
    }
    u32 base = old_tiles[0] / GPU_TILE_HEAP_TILES * GPU_TILE_HEAP_TILES;
    for (u32 i = 0; i < GPU_TILE_HEAP_TILES; i++) {
        to[i] = GPU_NO_TILE;
        seg[i] = GPU_NO_TILE;
    }
    for (u32 i = 0; i < count; i++)
        to[old_tiles[i] - base] = new_tiles[i];
    // Every alias of a source tile, to the end of the address space (the last segment's tail included).
    PackMove move = {base, to, seg, page, false};
    page_entries_visit(&g_pt.entries, 0, ~0ull, pack_visit, &move);
    for (u32 i = 0; i < count; i++)
        if (seg[old_tiles[i] - base] == GPU_NO_TILE)
            FATAL("a frame-read tile the pool picked has no page-table entry");
    // Both the source and destination heaps are viewed and staying, so the pool views need no change.
    for (u32 i = 0; i < count; i++) {
        u32 off = old_tiles[i] - base;
        u64 dst = 0;
        ID3D12Resource* pool = pool_tile(new_tiles[i], &dst);
        l->CopyBufferRegion(pool, dst, g_pt.segments[seg[off]].buffer,
                            (u64)page[off] << PT_PAGE_SHIFT, GPU_TILE_SIZE);
    }
    // The pool reserved the move already: a lost copy is fatal (close_pooled_list). On a removed device the
    // entries still name the old tiles, which keep their contents; only the reserved destinations leak.
    if (!close_pooled_list(l, list_entry, "frame-read tile packing list"))
        return;
    {
        ID3D12CommandList* lists[] = {l};
        g_pt.last_submission = gpu_queue_execute(g_pt.queue, g_pt.slot, 1, lists);
        gpu_list_pool_submitted(&g_pt.lists, list_entry, g_pt.last_submission);
    }
    // The destinations' owners, units and write mirrors are ready before any entry names them.
    for (u32 i = 0; i < count; i++) {
        u64 key = g_pt.tile_owner[old_tiles[i]];
        Unit* u = key ? unit_of(key) : nullptr;
        if (!u || u->tile != old_tiles[i])
            FATAL("a frame-read tile moved by the pack changed owner");
        InterlockedIncrement64(&g_pt.tile_reuse_seq);
        g_pt.tile_write_4k[new_tiles[i]] = u->write_4k;
        g_pt.tile_reach_4k[new_tiles[i]] = u->reach_4k;
        InterlockedIncrement64(&g_pt.tile_reuse_seq);
        g_pt.tile_owner[new_tiles[i]] = key;
        u->tile = new_tiles[i];
    }
    // The copies (queued before these mappings) read the source pages; now every entry names the
    // destination tiles and the mappings follow on the same queue.
    move.rewrite = true;
    page_entries_visit(&g_pt.entries, 0, ~0ull, pack_visit, &move);
    for (u32 i = 0; i < count; i++)
        if (page_entries_refs(&g_pt.entries, old_tiles[i]))
            FATAL("a frame-read tile the pack moved is still mapped: its pages would show another unit's "
                  "memory");
    if (g_pt.maps.count) {
        qsort(g_pt.maps.items, g_pt.maps.count, sizeof(PendingMap), compare_maps);
        apply_maps();
    }
    // Count the mapping change, then give the source tiles back: the pool reuses a tile only after the
    // work counted here finished, which includes the copies and the unmapping.
    g_pt.last_submission = gpu_queue_execute(g_pt.queue, g_pt.slot, 0, nullptr);
    for (u32 i = 0; i < count; i++) {
        InterlockedIncrement64(&g_pt.tile_reuse_seq);
        g_pt.tile_write_4k[old_tiles[i]] = 0;
        g_pt.tile_reach_4k[old_tiles[i]] = 0;
        InterlockedIncrement64(&g_pt.tile_reuse_seq);
        g_pt.tile_owner[old_tiles[i]] = 0;
    }
    gpu_tiles_free(GPU_TILE_DOMAIN_PT, count, old_tiles);
    if (heaps > 1) // one heap evacuated: a newer sample's request stands, the rest waits for a fresh idle
        InterlockedCompareExchange(&s_pack_heaps, heaps - 1, 0);
}

void gpu_page_tables_pack() {
    if (!g_pt.live || InterlockedCompareExchange(&s_pack_heaps, 0, 0) <= 0)
        return;
    // Exclusive on both, never waiting: download_lock is the admission a submission holds while it may read
    // the tiles the pack moves (on_taken while it hands a page back), g_pt.lock the page tables' own. A held
    // one skips this attempt and leaves the request recorded.
    if (!TryAcquireSRWLockExclusive(&g_pt.download_lock))
        return;
    if (!TryAcquireSRWLockExclusive(&g_pt.lock)) {
        ReleaseSRWLockExclusive(&g_pt.download_lock);
        return;
    }
    pack_locked();
    ReleaseSRWLockExclusive(&g_pt.lock);
    ReleaseSRWLockExclusive(&g_pt.download_lock);
}

GpuPtWriter::GpuPtWriter(ID3D12CommandQueue* queue) {
    held = queue != nullptr;
    if (!held)
        return; // this submission can't write a title page: no admission, no preparation, no delay
    // Shared reader: on_taken() holds this lock exclusively from its writer snapshot through the copy back
    // and the handoff, so a submission that may write the page waits here instead of running into it. The
    // pending flush is this submission's final preparation, after follow_fills and the drain's earlier
    // submit: it re-arms pages on_taken() gave back since, so work reserved before a handback and executed
    // after it runs prepared. Lock order as on_taken()'s: download_lock -> g_pt.lock -> g_submit_lock.
    AcquireSRWLockShared(&g_pt.download_lock);
    gpu_page_tables_submit_pending(queue);
}

GpuPtWriter::~GpuPtWriter() {
    if (held)
        ReleaseSRWLockShared(&g_pt.download_lock);
}

void gpu_page_tables_wait_submitted(ID3D12CommandQueue* queue) {
    if (!g_pt.live)
        return;
    AcquireSRWLockShared(&g_pt.lock);
    u64 last = g_pt.last_submission;
    ReleaseSRWLockShared(&g_pt.lock);
    if (last)
        gpu_queue_wait_pt(queue, g_pt.fence, last);
}

void gpu_page_tables_release() {
    if (!g_pt.live)
        return;
    u64 last = flush();
    if (last && gpu_queue_completed(g_pt.slot) < last)
        gpu_queue_wait(g_pt.slot, last); // the page tables' queue never waits for anything: no deadlock
}

bool gpu_page_tables_route(u64 address) {
    MemRange range;
    if (!g_pt.live || !mem_query_range((const void*)address, &range) || !(range.flags & MEM_RANGE_GPU))
        return false;
    GpuAddress out;
    // Programs reach these pages through addresses they build, which may also write them: windowed as for
    // writes. Probe only: the leased private reference (if any) is released unread.
    bool ok = translate(ALIGN_DOWN(address, MEM_PAGE_SIZE), MEM_PAGE_SIZE, GPU_READ, &out, nullptr, true,
                        false, false, nullptr, true);
    if (ok && !out.permanent && out.buffer)
        out.buffer->Release();
    return ok;
}

// --- taken pages -------------------------------------------------------------------------------------

// A tile copied back into title memory `host`, which held `before` when the copy was made: dwords the copy
// changed take its value unless title memory changed meanwhile, which only a GPU write through a window can
// do while the page is taken (the CPU waits for it, devices fail on it), and that write is the newer one.
// Each dword is replaced atomically, so a write landing during the merge isn't lost either.
static void merge_copied_back(volatile LONG* host, const u32* before, const u32* copy, u16 mask_4k) {
    for (u32 hp = 0; hp < 16; hp++) {
        if (!(mask_4k & (1u << hp)))
            continue;
        u32 base_q = hp * (4096 / 8);
        const u64* b64 = (const u64*)before + base_q;
        const u64* c64 = (const u64*)copy + base_q;
        for (u32 q = 0; q < 4096 / 8; q++) {
            if (b64[q] == c64[q])
                continue;
            u32 i0 = (base_q + q) * 2;
            if (copy[i0] != before[i0])
                InterlockedCompareExchange(&host[i0], (LONG)copy[i0], (LONG)before[i0]);
            u32 i1 = i0 + 1;
            if (copy[i1] != before[i1])
                InterlockedCompareExchange(&host[i1], (LONG)copy[i1], (LONG)before[i1]);
        }
    }
}

// The work that may have written unit `u` and isn't done, within the immutable `boundary`: writers handed to
// the queues up to it since the page was taken (see take points). Work handed before the take was done when
// it was taken, or ran while the CPU had the page. The page tables' own queue doesn't count: the copy back
// runs after its work. `out` takes `boundary`'s numbers, less the queues whose take point is at or after it,
// and is checked with a non-blocking wait: Complete when done, Timeout while work still runs, Removed or
// Failed when that can't be proven (a removed device never counts as done). Page tables lock held. The
// boundary never advances, so a page that changes identity while it is waited for cannot extend the wait
// past the work handed before it was first looked at.
static GpuWaitResult unfinished_writers(const Unit* u, const GpuRetirePoint& boundary, GpuRetirePoint* out) {
    const GpuRetirePoint* from = nullptr;
    if (u->take && g_pt.take_serial - u->take < TAKE_POINTS)
        from = &g_pt.take_points[u->take % TAKE_POINTS];
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        out->generation[q] = boundary.generation[q];
        bool before = from && from->generation[q] == boundary.generation[q] &&
                      boundary.after[q] <= from->after[q];
        out->after[q] = (q == g_pt.slot || before) ? 0 : boundary.after[q];
    }
    return gpu_retire_point_wait(*out, 0);
}

// A wait result for diagnostics, naming the cases apart (a removed device is not a timeout).
static const char* wait_result_name(GpuWaitResult r) {
    switch (r) {
    case GpuWaitResult::Complete:
        return "complete";
    case GpuWaitResult::Timeout:
        return "timed out";
    case GpuWaitResult::Removed:
        return "device removed";
    case GpuWaitResult::Failed:
        return "failed";
    }
    return "unknown";
}

// The CPU reached a page GPU work may have written: its tile comes back to title memory once the work
// handed to the queues since the unit was taken is done.
struct OnTakenProfScope {
    u64 va;
    u64 t0;
    explicit OnTakenProfScope(u64 addr) : va(addr), t0(prof_enabled() ? prof_now_qpc() : 0) {}
    ~OnTakenProfScope() {
        if (t0)
            prof_record(PROF_PT_ON_TAKEN, prof_qpc_to_us(prof_now_qpc() - t0), va, "gpu", "PTOnTaken");
    }
};

// Makes a unit just copied back eager (`contents`: what was copied back, all title memory holds of it now),
// where every GPU write that may reach it notes its dwords: a page with one active GPU mapping (even if the
// physical frame also has CPU-only aliases or unrouted GPU pool aliases), reached by no write that notes
// nothing. Page tables and download locks held.
static void make_eager(Unit* u, u64 key, u64 fault_va, void* host_ptr, const void* contents) {
    if (u->eager || !gpu_eager_available() || u->tile == GPU_NO_TILE || !(u->flags & UNIT_HOST))
        return;
    u64 page = 0;
    u64 window_va = 0;
    bool aliased = false;
    if (key & FRAME_KEY) {
        u64 vas[16];
        u32 n = mem_frame_addresses((key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT, vas, ARRAY_COUNT(vas));
        if (!n || n > ARRAY_COUNT(vas))
            return;
        PtAliasInfo info[16];
        for (u32 k = 0; k < n; k++) {
            u64 v = vas[k];
            MemRange mr = {};
            bool gpu = mem_query_range((const void*)v, &mr) && (mr.flags & MEM_RANGE_GPU) != 0;
            u32 entry0 = 0;
            u32 entry1 = 0;
            bool untracked = false;
            bool win_ov = false;
            if (gpu) {
                u64 seg0 = v >> PT_SEGMENT_SHIFT;
                if (seg0 < PT_MAX_SEGMENTS && g_pt.entries.segments[seg0]) {
                    u32 pg0 = (u32)((v - (seg0 << PT_SEGMENT_SHIFT)) >> MEM_PAGE_SHIFT);
                    entry0 = page_entry(&g_pt.entries, (u32)seg0, pg0);
                }
                if (seg0 > 0 && seg0 - 1 < PT_MAX_SEGMENTS && g_pt.entries.segments[seg0 - 1]) {
                    u64 off1 = v - ((seg0 - 1) << PT_SEGMENT_SHIFT);
                    if (off1 < PT_SEGMENT_SIZE)
                        entry1 = page_entry(&g_pt.entries, (u32)(seg0 - 1), (u32)(off1 >> MEM_PAGE_SHIFT));
                }
                untracked = untracked_page(v);
                win_ov = gpu_window_overlaps(v, MEM_PAGE_SIZE);
            }
            info[k] = {v, gpu, untracked, win_ov, entry0, entry1};
        }
        page = pt_eager_gpu_va(u->tile, info, n);
        if (!page)
            return;
        aliased = n > 1;
        MemRange fmr = {};
        if (fault_va && mem_query_range((const void*)fault_va, &fmr) && (fmr.flags & MEM_RANGE_CPU_ACCESS) &&
            !(fmr.flags & MEM_RANGE_GPU))
            window_va = fault_va;
        else
            window_va = page;
    } else {
        if (!u->va)
            return;
        page = ALIGN_DOWN(u->va, MEM_PAGE_SIZE);
        if (untracked_page(page))
            return;
        window_va = page;
    }
    u64 offset = 0;
    ID3D12Resource* view = pool_tile(u->tile, &offset);
    if (!view)
        return;
    GpuAddress w;
    bool has_window = (key & FRAME_KEY) ? gpu_window_physical_page(host_ptr, window_va, aliased, &w)
                                        : gpu_window_translate_escaped(window_va, MEM_PAGE_SIZE, true, &w);
    if (!has_window)
        return;
    // Sub-pages that joined the reach since the last flush aren't in the tile yet (nor in `contents`): the
    // slot fills them from title memory.
    u32 slot = gpu_eager_add(page, view, offset, w.buffer, w.offset, !w.permanent ? w.buffer : nullptr,
                             contents, (u16)(u->reach_4k & ~u->fill_4k));
    if (slot) {
        if (u->fill_4k)
            gpu_eager_reach(slot - 1u, u->reach_4k);
        u->eager = (u16)slot;
        if (slot <= PT_EAGER_SLOTS)
            g_eager_va[slot - 1u] = page;
    }
    // Where slots run out, the page the CPU left alone the longest gives its slot up, ahead of the units
    // that will ask for one: it is free only once the work that may write that page is done.
    u64 idle_key = 0;
    u64 idle = gpu_eager_idle_page(EAGER_COPYBACKS_MS);
    Unit* idle_unit = idle ? tiled_unit_at(idle, &idle_key) : nullptr;
    if (idle_unit && idle_unit->eager) {
        demote_eager(idle_unit);
        if (idle_unit->flags & UNIT_CPU)
            list_unit(idle_unit, idle_key);
    }
}

#ifdef SLUDGE_ON_TAKEN_TEST
// Test-only hook where the page tables lock is dropped for the writer wait: a submission that may write
// title pages blocks at GpuPtWriter's admission here until the handoff is done. Tests provide the
// definition and enable SLUDGE_ON_TAKEN_TEST.
extern void on_taken_test_boundary();
#endif

static void on_taken(const void* addr) {
    u64 va = ALIGN_DOWN((u64)addr, MEM_PAGE_SIZE);
    OnTakenProfScope taken_prof(va);
    // A device that just wrote the page gives it back with its data (the newer), see on_written.
    mem_poll_device_writes();
    // download_lock is the handoff's reader/writer admission: on_taken holds it exclusively from the writer
    // snapshot through the copy back and the handoff, while a submission that may write title pages takes it
    // shared in GpuPtWriter around its final preparation and execute. It also serializes the one readback
    // buffer. Lock order: download_lock -> g_pt.lock -> g_submit_lock; the page tables' own queue work takes
    // neither shared lock, so nothing here recurses into the admission.
    AcquireSRWLockExclusive(&g_pt.download_lock);
    AcquireSRWLockExclusive(&g_pt.lock);
    drain_pt_watch_inbox_locked();
    g_pt.counters.taken_faults++;
    u64 key = 0;
    Unit* u = tiled_unit_at(va, &key);
    // Handing a taken page back to the CPU proves first that no GPU work that may write it is still
    // running. That work is waited for with only the page tables lock released (the page stays taken and
    // download_lock keeps conflicting submissions out), under one deadline and one fixed boundary, then the
    // page is re-resolved: the wait repeats only when the page changed identity since the snapshot (another
    // key or tile, a new take, or wider write/taken sub-page masks), and even then only for work handed by
    // that boundary, so the horizon stays finite. After a wait that doesn't prove completion (timeout,
    // failed wait or removed device) the page is copied back as it is, and isn't taken for current.
    const u64 deadline = GetTickCount64() + TAKE_WAIT_MS;
    // The one boundary every wait of this handoff filters against, taken under both locks so nothing handed
    // later can be pulled in by a re-wait.
    GpuRetirePoint boundary;
    // A take records all handed work. Compare it to the last potential writer on each queue:
    // independent texture work, presentation and signal-only tails cannot touch the tile.
    gpu_pt_writer_point(&boundary);
    GpuRetirePoint writers;
    GpuWaitResult writers_state = GpuWaitResult::Complete;
    bool frame_replaced = false;
    u64 fault_wait_us = 0;
    for (;;) {
        if (!u || !(u->flags & UNIT_TAKEN)) {
            mem_give_pages((const void*)va, MEM_PAGE_SIZE); // not ours (any more): the access goes on
            ReleaseSRWLockExclusive(&g_pt.lock);
            ReleaseSRWLockExclusive(&g_pt.download_lock);
            return;
        }
        const u32 tile_waited = u->tile;
        const u32 take_waited = u->take;
        const u16 write_waited = u->write_4k;
        const u16 taken_waited = u->taken_4k;
        const u64 key_waited = key;
        writers_state = unfinished_writers(u, boundary, &writers);
        if (writers_state != GpuWaitResult::Timeout)
            break; // done, or removed/failed
        if (GetTickCount64() >= deadline)
            break; // the deadline is spent
        // Shadow of the backing identity, taken only as the lock is dropped for the wait: a frame is named
        // by its page number plus the allocation lifetime of that ID (mem_physical_generation; 0 there
        // means the frame is not allocated, so for a frame key zero is never a valid identity). A section
        // page has no allocation lifetime and stays 0.
        const u32 generation_waited =
            (key_waited & FRAME_KEY)
                ? mem_physical_generation((key_waited & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT)
                : 0;
        ReleaseSRWLockExclusive(&g_pt.lock);
#ifdef SLUDGE_ON_TAKEN_TEST
        on_taken_test_boundary();
#endif
        LARGE_INTEGER t0, t1, freq;
        QueryPerformanceCounter(&t0);
        writers_state = gpu_retire_point_wait(writers, deadline);
        QueryPerformanceCounter(&t1);
        QueryPerformanceFrequency(&freq);
        u64 wait_us = (u64)(t1.QuadPart - t0.QuadPart) * 1000000 / (u64)freq.QuadPart;
        fault_wait_us += wait_us;
        AcquireSRWLockExclusive(&g_pt.lock);
        g_pt.counters.waited++;
        g_pt.counters.wait_us += wait_us;
        g_pt.counters.wait_timeouts += writers_state == GpuWaitResult::Timeout;
        if (writers_state != GpuWaitResult::Complete)
            break; // timeout, failure or removal
        u = tiled_unit_at(va, &key); // re-resolved, never the unit from before the wait
        if (u && (u->flags & UNIT_TAKEN) && key == key_waited && u->tile == tile_waited &&
            u->take == take_waited && u->write_4k == write_waited && u->taken_4k == taken_waited) {
            g_pt.counters.waits_checked++;
            // The unit metadata says this is the same take, but the frame behind the key may have been
            // freed (or freed and handed out again) concurrently with the wait; the free notification
            // is only queued behind g_pt.lock, so the unit can still look unchanged. Compare the frame's
            // allocation lifetime at capture and now: a changed one keeps the tile out of title memory.
            // For a frame key zero means unallocated: zero at either end is invalid, even if both are 0.
            const u32 generation_now =
                (key & FRAME_KEY)
                    ? mem_physical_generation((key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT)
                    : 0;
            const bool stale =
                (key & FRAME_KEY) ? (generation_waited == 0 || generation_now == 0 ||
                                     generation_now != generation_waited)
                                  : generation_now != generation_waited;
            if (stale) {
                frame_replaced = true;
                g_pt.counters.stale_generations++;
                LOG_W_ONCE("gpu", "taken page 0x%llx: its frame's lifetime changed during the wait "
                                  "(0x%x -> 0x%x)", va, generation_waited, generation_now);
            }
            break; // the same page, unchanged: its writers are proven done
        }
    }
    const bool writers_done = writers_state == GpuWaitResult::Complete;
    if (!writers_done) {
        // Slow GPU work is no reason to stop the title: the page is copied back as it is, and stays out
        // of the paths that need the CPU's view to be current (see pt_copyback_complete).
        LOG_W_ONCE("gpu", "a CPU access of a GPU-written page at 0x%llx waited for GPU work that may write "
                          "it (%s); the page is copied back as it is", va, wait_result_name(writers_state));
        u = tiled_unit_at(va, &key); // the lock was dropped for the wait
        if (!u || !(u->flags & UNIT_TAKEN)) {
            mem_give_pages((const void*)va, MEM_PAGE_SIZE);
            ReleaseSRWLockExclusive(&g_pt.lock);
            ReleaseSRWLockExclusive(&g_pt.download_lock);
            return;
        }
    }
    u32 tile = u->tile;
    u->flags &= ~UNIT_HOST_CURRENT;
    const u16 taken_mask = u->taken_4k ? u->taken_4k : u->reach_4k; // never past the reach
    const u16 writable = u->write_4k ? u->write_4k : 0xFFFFu;
    // An eager slot starts from this readback. Its lazy snapshot also outlives eager merges, so keep its
    // existing full-tile baseline if this handoff may promote. The copyback count can only reset below.
    const bool may_promote = (taken_mask & writable) == writable &&
                             ((writers_done && fault_wait_us) || u->copybacks >= EAGER_COPYBACKS - 1);
    const u16 snapshot_mask =
        may_promote ? 0xFFFFu : (u16)((u->reach_4k & ~u->fill_4k) | taken_mask);
    // A frame freed (and maybe handed out again) during the wait holds another owner's memory now: the
    // tile's contents are not merged into it.
    u8* host = frame_replaced ? nullptr : host_page(u, key, true);
    u64 src = 0;
    ID3D12Resource* pool = host ? pool_tile(tile, &src) : nullptr;
    u64 sub = 0, completed = 0;
    HRESULT hr = E_FAIL;
    bool recorded = host && pool && begin_list(g_pt.download);
    if (recorded) {
        copy_subpages((u8*)s_download_before, host, taken_mask);
        // Keep one GPU copy even for sparse reach: only its enclosing span crosses to the readback
        // heap. The CPU never examines holes within that span or stale bytes from earlier downloads.
        u32 first = std::countr_zero((u32)snapshot_mask) * 4096u;
        u32 copy_bytes = std::bit_width((u32)snapshot_mask) * 4096u - first;
        {
            SLUDGE_PIX_GPU(g_pt.download.list, "Coherence/Read back tile");
            g_pt.download.list->CopyBufferRegion(g_pt.readback, first, pool, src + first, copy_bytes);
        }
        hr = g_pt.download.list->Close();
        if (SUCCEEDED(hr)) {
            ID3D12CommandList* lists[] = {g_pt.download.list};
            sub = gpu_queue_execute(g_pt.queue, g_pt.slot, 1, lists);
            g_pt.download.submission = sub;
        }
    }
    // Hold both locks through completion so another submission cannot see a still-taken page and skip
    // taking it while the CPU is about to regain access.
    // The just-submitted copy gets its own bounded wait; only the writer revalidation shares one deadline.
    GpuWaitResult copy_state =
        sub ? gpu_fence_wait(g_pt.fence, sub, GetTickCount64() + TAKE_WAIT_MS) : GpuWaitResult::Failed;
    if (copy_state == GpuWaitResult::Complete)
        completed = g_pt.fence->GetCompletedValue();
    // What the copy brought is merged only when it was recorded, submitted and completed (a removed device
    // signals UINT64_MAX, which is not completion). Without it the CPU reads the page as it was.
    const bool downloaded = host && pt_readback_ready(sub, completed);
    if (host && !downloaded)
        LOG_E("gpu", "page 0x%llx can't be copied back (recorded %d, close 0x%08lx, submitted %llu, completed "
                     "%llu, copy wait %s); the CPU reads it as it was",
              va, recorded ? 1 : 0, (unsigned long)hr, sub, completed, wait_result_name(copy_state));
    u = unit_of(key);
    u16 give_mask = 0xFFFFu;
    if (u && u->tile == tile && (u->flags & UNIT_TAKEN)) {
        // Shadow invariants at the handoff, counted and logged: the tile still belongs to this unit's key,
        // the lock-free write mirror still says what the unit says (g_pt.lock is held exclusive here, which
        // is the only lock that writes either mirror or Unit::write_4k), and the taken sub-pages are within
        // the write mask they were taken under.
        if (tile != GPU_NO_TILE) {
            if (g_pt.tile_owner[tile] != key) {
                g_pt.counters.owner_mismatches++;
                LOG_W_ONCE("gpu", "taken page 0x%llx: its tile is owned by 0x%llx, not by the unit's key", va,
                           g_pt.tile_owner[tile]);
            }
            u16 mirror = g_pt.tile_write_4k[tile];
            if (mirror != u->write_4k) {
                g_pt.counters.mask_mismatches++;
                LOG_W_ONCE("gpu", "taken page 0x%llx: tile write mask 0x%x, unit write mask 0x%x", va,
                           (unsigned)mirror, (unsigned)u->write_4k);
            }
        }
        if (u->taken_4k & ~writable) {
            g_pt.counters.mask_mismatches++;
            LOG_W_ONCE("gpu", "taken page 0x%llx: taken mask 0x%x is not within write mask 0x%x", va,
                       (unsigned)u->taken_4k, (unsigned)writable);
        }
        give_mask = u->taken_4k ? u->taken_4k : 0xFFFFu; // every page taken goes back
        u8* cur_host = downloaded ? host_page(u, key, false) : nullptr;
        if (cur_host) {
            if (prof_enabled())
                prof_counter_add(PROF_CNT_READBACK_BYTES, (u64)pt_mask_parts(taken_mask) * 4096u);
            merge_copied_back((volatile LONG*)cur_host, s_download_before, (const u32*)g_pt.readback_mapped,
                              taken_mask);
            snapshot_copied_back(u, snapshot_mask);
        } else {
            drop_snapshot(u);
        }
        // Safe partial handoff doesn't make the CPU's view current: only a merge covering every sub-page
        // GPU writes, of a page whose writers are proven done, qualifies for HOST_CURRENT.
        if (pt_copyback_complete(writers_done, cur_host ? taken_mask : 0, u->write_4k, sub, completed))
            u->flags |= UNIT_HOST_CURRENT;
        u->flags &= ~UNIT_TAKEN;
        u->taken_4k = 0;
        list_unit(u, key); // taken again at the next submission
        u32 dl_route = (u->flags & UNIT_ROUTE_MASK) >> UNIT_ROUTE_SHIFT;
        g_pt.counters.downloads++;
        g_pt.counters.downloads_by_route[dl_route]++;
        hot_note(g_pt.hot_dl, va, key, dl_route, (u32)(fault_wait_us / 1000));
        // Submissions wait behind this handoff as long as it waits for the GPU, and a page reached while
        // work that may write it runs is mostly reached again within the second: one such wait is enough.
        // Only for a proven, complete copy back.
        bool waited = fault_wait_us && (u->flags & UNIT_HOST_CURRENT);
        u32 now = (u32)GetTickCount64();
        if (now - u->copybacks_since > EAGER_COPYBACKS_MS) {
            u->copybacks_since = now;
            u->copybacks = 0;
        }
        // Work still running may write the tile after the copy: the slot syncs the page once it is done.
        if (u->copybacks < EAGER_COPYBACKS)
            u->copybacks++;
        if ((waited || u->copybacks >= EAGER_COPYBACKS) && cur_host &&
            (taken_mask & writable) == writable)
            make_eager(u, key, va, cur_host, g_pt.readback_mapped);
    }
    if (!u || !(u->flags & UNIT_TAKEN))
        give_subpages(va, give_mask);
    ReleaseSRWLockExclusive(&g_pt.lock);
    ReleaseSRWLockExclusive(&g_pt.download_lock);
}

// A page write views reach whose GPU protection changed: resolved again before the GPU next runs title work
// (see resolve_page). What is mapped there didn't change, so unlike stale_page its unit keeps its address and
// its watch (a section unit's address is never found again, and the watch is still armed). Pages only read
// don't care about the protection. Page tables lock held.
static void protection_stale_page(void*, u32 index, u32 page) {
    u32 entry = page_entry(&g_pt.entries, index, page);
    u32 value = entry & PT_ENTRY_VALUE;
    if (!(entry & PT_ENTRY_WRITABLE) || value == PT_ENTRY_STALE || value == PT_ENTRY_WINDOW)
        return;
    page_entries_set(&g_pt.entries, index, page,
                     PT_ENTRY_STALE | PT_ENTRY_WRITABLE | (entry & PT_ENTRY_ROUTE_PIN));
    g_pt.stale.push({index, page});
}

// GPU protection changed where the title maps memory already: pages resolved under the old one are resolved
// again before the GPU next runs title work (see resolve_page).
static void on_gpu_protection_changed(const u8* base, u64 size) {
    if (!g_pt.live)
        return;
    AcquireSRWLockExclusive(&g_pt.lock);
    page_entries_visit(&g_pt.entries, (u64)base, size, protection_stale_page, nullptr);
    ReleaseSRWLockExclusive(&g_pt.lock);
}

// --- setup -------------------------------------------------------------------------------------------

static ID3D12Resource* create_buffer(D3D12_HEAP_TYPE type, u64 size, const char* name) {
    D3D12_HEAP_PROPERTIES heap = {type};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* buffer = nullptr;
    if (FAILED(gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                      D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0, nullptr,
                                                      IID_PPV_ARGS(&buffer))))
        return nullptr;
    gpu_set_name(buffer, "%s", name);
    return buffer;
}

void gpu_page_tables_init() {
    ID3D12Device13* device = gpu_device();
    if (!device)
        return;
    // Pages of frames without system memory are served as zeros through null tiles, which read as zeros
    // only at tiled resources tier 2: queried once, here, to enable that. Nothing else changes below it.
    D3D12_FEATURE_DATA_D3D12_OPTIONS options = {};
    g_pt.logical_zero =
        SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options))) &&
        options.TiledResourcesTier >= D3D12_TILED_RESOURCES_TIER_2;
    g_tracked_writes.init(); // before any translation reads it
    // A compute queue: eager units' merges are compute passes (gpu/eager_units.h); copies run there too.
    D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_COMPUTE};
    if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g_pt.queue)))) {
        LOG_E("gpu", "cannot create the page table queue");
        return;
    }
    gpu_set_name(g_pt.queue, "page tables");
    g_pt.slot = gpu_queue_register(g_pt.queue);
    g_pt.fence = gpu_queue_fence(g_pt.slot);
    if (!g_pt.fence) {
        g_pt.queue->Release();
        g_pt.queue = nullptr;
        return; // gpu_queue_register logged the failure
    }
    g_pt.lists.type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    g_pt.lists.name = "page tables";
    g_pt.staging.upload = true;
    g_pt.staging.slot = g_pt.slot;
    g_pt.staging.soft_cap = MiB(128);

    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS; // eager units' passes write tiles through them
    HRESULT hr = S_OK;
    for (u32 v = 0; v < POOL_VIEWS && SUCCEEDED(hr); v++) {
        u32 heaps = GPU_TILE_MAX_HEAPS - v * POOL_VIEW_HEAPS;
        heaps = heaps < POOL_VIEW_HEAPS ? heaps : POOL_VIEW_HEAPS;
        desc.Width = (u64)heaps * GPU_TILE_HEAP_TILES * GPU_TILE_SIZE;
        hr = device->CreateReservedResource2(&desc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0, nullptr,
                                             IID_PPV_ARGS(&g_pt.pool_views[v]));
        if (SUCCEEDED(hr))
            gpu_set_name(g_pt.pool_views[v], "page tables: tile pool view %u", v);
    }
    g_pt.zeros = create_buffer(D3D12_HEAP_TYPE_UPLOAD, GPU_TILE_SIZE, "page tables: zeros");
    g_pt.readback = create_buffer(D3D12_HEAP_TYPE_READBACK, GPU_TILE_SIZE, "page tables: readback");
    void* zeros = nullptr;
    if (FAILED(hr) || !g_pt.zeros || !g_pt.readback || FAILED(g_pt.zeros->Map(0, nullptr, &zeros)) ||
        FAILED(g_pt.readback->Map(0, nullptr, (void**)&g_pt.readback_mapped)) || !page_write_init(device)) {
        LOG_E("gpu", "cannot create the page tables' buffers (0x%08lx)", (unsigned long)hr);
        return;
    }
    memset(zeros, 0, GPU_TILE_SIZE);
    // Process-lifetime CPU mappings: register for fault/ownership attribution (never unregistered:
    // these buffers are never destroyed before exit, so their lifetimes stay open-ended).
    mem_audit_register_range(zeros, GPU_TILE_SIZE, MEM_AUDIT_STAGING_RING);
    mem_audit_register_range(g_pt.readback_mapped, GPU_TILE_SIZE, MEM_AUDIT_STAGING_RING);
    // Without it, tiles the GPU may have written stay with their frames once nothing maps them.
    g_pt.return_buffer =
        create_buffer(D3D12_HEAP_TYPE_READBACK, (u64)RETURN_TILES * GPU_TILE_SIZE, "page tables: returns");
    if (g_pt.return_buffer && FAILED(g_pt.return_buffer->Map(0, nullptr, (void**)&g_pt.return_mapped))) {
        g_pt.return_buffer->Release();
        g_pt.return_buffer = nullptr;
    }
    if (g_pt.return_buffer)
        mem_audit_register_range(g_pt.return_mapped, (u64)RETURN_TILES * GPU_TILE_SIZE,
                                 MEM_AUDIT_STAGING_RING);
    if (!g_pt.return_buffer)
        LOG_E("gpu",
              "cannot create the page tables' return buffer; tiles nothing maps that GPU work may have "
              "written are kept");

    g_pt.frame_count = (u32)mem_physical_total_pages();
    g_pt.frames = (Unit*)calloc(g_pt.frame_count, sizeof(Unit));
    g_pt.tile_owner = (u64*)calloc((u64)GPU_TILE_MAX_HEAPS * GPU_TILE_HEAP_TILES, sizeof(u64));
    g_pt.tile_write_4k = (volatile u16*)calloc((u64)GPU_TILE_MAX_HEAPS * GPU_TILE_HEAP_TILES, sizeof(u16));
    g_pt.tile_reach_4k = (volatile u16*)calloc((u64)GPU_TILE_MAX_HEAPS * GPU_TILE_HEAP_TILES, sizeof(u16));
    if (!g_pt.frames || !g_pt.tile_owner || !g_pt.tile_write_4k || !g_pt.tile_reach_4k ||
        !page_entries_init(&g_pt.entries, GPU_TILE_MAX_HEAPS * GPU_TILE_HEAP_TILES))
        FATAL("out of memory for GPU page tables");
    for (u32 i = 0; i < g_pt.frame_count; i++)
        g_pt.frames[i].tile = GPU_NO_TILE;
    mem_add_mapping_listener(on_mapping_changed);
    mem_add_write_listener(on_written, WATCH_CLIENT);
    mem_serve_stores(WATCH_CLIENT);
    mem_set_taken_listener(on_taken);
    mem_set_frames_freed_listener(on_frames_freed);
    mem_set_gpu_protection_listener(on_gpu_protection_changed);
    AcquireSRWLockExclusive(&g_pt_watch_inbox.lock);
    g_pt_watch_inbox.items = (PtWatchEvent*)malloc(PT_WATCH_INBOX_MIN * sizeof(PtWatchEvent));
    g_pt_watch_inbox.capacity = g_pt_watch_inbox.items ? PT_WATCH_INBOX_MIN : 0;
    ReleaseSRWLockExclusive(&g_pt_watch_inbox.lock);
    grow_watch_drain_locked(PT_WATCH_INBOX_MIN); // nothing drains yet
    g_pt.live = true;
}

void gpu_page_tables_usage(PageTableUsage* out) {
    *out = {};
    AcquireSRWLockShared(&g_pt.lock);
    out->tiles = g_pt.tiles;
    out->frame_tiles = g_pt.frame_tiles;
    out->other_tiles = g_pt.tiles - g_pt.frame_tiles;
    out->snapshots = g_pt.snapshots;
    out->snapshot_zero = g_pt.snap_zero;
    out->snapshot_backing = g_pt.snapshots - g_pt.snap_zero;
    out->snapshot_spare = g_pt.spare_count;
    out->deferred_zero_pages = g_pt.entries.logical_zero;
    out->promotions = g_pt.counters.promotions;
    out->downloads = g_pt.counters.downloads;
    out->returned = g_pt.returned;
    out->waits_checked = g_pt.counters.waits_checked;
    out->stale_generations = g_pt.counters.stale_generations;
    out->owner_mismatches = g_pt.counters.owner_mismatches;
    out->mask_mismatches = g_pt.counters.mask_mismatches;
    out->watch_faults = g_pt.counters.watch_faults;
    out->unreported_writes = g_pt.counters.unreported_writes;
    // Tiles of units nothing maps: returns in flight, and memory only the GPU reaches between mappings.
    // Walks the pool, which reports can afford.
    for (u32 t = 0; g_pt.tile_owner && t < g_pt.entries.tiles; t++)
        if (g_pt.tile_owner[t] && !page_entries_refs(&g_pt.entries, t))
            out->unmapped += GPU_TILE_SIZE;
    ReleaseSRWLockShared(&g_pt.lock);
}

#ifdef SLUDGE_ON_TAKEN_TEST
// Test-only: the page tables' own queue, for tests that submit probes on the queue the pool records for.
ID3D12CommandQueue* on_taken_test_pt_queue() {
    return g_pt.queue;
}

// Test-only: the lists the page tables' pool holds, and the ceiling it waits at instead of growing.
u32 on_taken_test_pt_lists(u32* max_lists) {
    if (max_lists)
        *max_lists = PT_LISTS_MAX;
    AcquireSRWLockShared(&g_pt.lock);
    u32 count = g_pt.lists.order.count;
    ReleaseSRWLockShared(&g_pt.lock);
    return count;
}
#endif

void gpu_page_tables_dump() {
    bool locked = TryAcquireSRWLockShared(&g_pt.lock) != 0;
    u64 comp = g_pt.fence ? g_pt.fence->GetCompletedValue() : 0;
    LOG_I("gpu",
          "page tables state%s: live=%d last_sub=%llu completed=%llu work=%u maps=%u stale=%u returns=%u",
          locked ? "" : " (g_pt.lock held)", (int)g_pt.live, (unsigned long long)g_pt.last_submission,
          (unsigned long long)comp, g_pt.work.count, g_pt.maps.count, g_pt.stale.count,
          g_pt.returns.count);
    if (locked)
        ReleaseSRWLockShared(&g_pt.lock);
}
