#include "gpu/page_tables.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/memory.h"
#include "gpu/address_directory.h"
#include "gpu/gpu_ring.h"
#include "gpu/gpu_window.h"
#include "gpu/page_entries.h"
#include "gpu/tile_pool.h"

// --- layout ------------------------------------------------------------------------------------------

// Segments and their entries: gpu/page_entries.h.
static_assert(PT_PAGE_SHIFT == MEM_PAGE_SHIFT && PT_NO_TILE == GPU_NO_TILE,
              "page tables and memory disagree");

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
    UNIT_DIRTY = 1 << 0,     // title memory is newer than the tile: uploaded at the next submission
    UNIT_WATCHED = 1 << 1,   // a write watch over `va` reports CPU writes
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
    u32* snapshot; // what its tile was last known to hold, once copied back (see Snapshots), or nullptr
    u32 take;      // the take point (g_pt.take_points) of when it was last taken, 0: none
    u16 write_4k;  // 4 KiB host sub-pages within this 64 KiB unit reachable by GPU write views
    u16 taken_4k;  // subset of write_4k currently taken (PAGE_NOACCESS) from the CPU
};

// Snapshots: a unit GPU work may have written gets its tile copied back when the CPU reaches it, and from
// then on keeps a copy of what the tile held (updated with what goes up since). Its next upload sends only
// the dwords title memory changed against that copy: GPU work still in flight then (submitted before the
// copy back, or work the copy didn't wait for) may write other dwords of the tile, which a whole page would
// overwrite with older data. A title that rewrites the whole page changes every dword, which is one run.
// Only units copied back have one, they go with the unit's tile, and their count is bounded: past it, a
// unit's uploads are whole pages as before.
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
};

// The units of a range of graphics memory outside physical memory, one per page.
struct SectionUnits {
    u64 base;
    u64 size;
    Unit* units;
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

// Lists recorded for the page tables' queue, reused once the GPU is done with them.
#define COPY_LISTS       8
#define PT_STAGING_CHUNK MiB(32)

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

// Open addressing over page addresses (0: empty slot, 1: removed).
struct WatchMap {
    u64* vas;
    u64* keys;
    u32 capacity; // a power of two, or 0
    u32 used;     // slots not empty, removed ones included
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

static struct {
    SRWLOCK lock;
    SRWLOCK download_lock;
    bool live;
    Segment segments[PT_MAX_SEGMENTS];
    PageEntries entries; // of every segment, counting the entries mapping each tile
    Unit* frames; // by frame ID
    u32 frame_count;
    Array<SectionUnits> sections; // sorted by base
    u64* tile_owner;              // per pool tile: the key of the unit holding it
    // Work for the next submission.
    WatchMap watched; // address of each armed watch -> its unit's key
    Array<u64> work;  // unit keys (UNIT_LISTED)
    Array<PendingMap> maps;
    // Tiles units let go of: the segments map them until the next flush applies `maps`, so they go back
    // to the pool only once that flush is counted (see release_freed_tiles).
    Array<u32> freed_tiles;
    Array<StalePage> stale;
    Array<u64> directory_pages; // title pages whose way changed: the address directory follows at the flush
    // Tiles going back to title memory (see Return), oldest first.
    Array<Return> returns;
    Array<GpuRetirePoint> return_points;
    u64 return_submission;         // copying the current batch into the readback buffer (0: none)
    ID3D12Resource* return_buffer; // RETURN_TILES tiles of readback memory
    u8* return_mapped;
    // The page tables' queue (a copy queue) and what runs on it.
    ID3D12CommandQueue* queue;
    u32 slot;
    ID3D12Fence* fence;
    CopyList lists[COPY_LISTS];
    u32 next_list;
    CopyList download;
    GpuRing staging;
    // Every tile of the pool, for copies: POOL_VIEW_HEAPS heaps per view (see pool_tile).
    ID3D12Resource* pool_views[POOL_VIEWS];
    u32 pool_serials[GPU_TILE_MAX_HEAPS]; // the heaps the views map (gpu_tile_heap_serial; 0: none)
    ID3D12Resource* zeros;                // a tile of zeros (upload heap)
    ID3D12Resource* readback;             // a tile's worth of readback memory
    u8* readback_mapped;
    u64 last_submission; // of page table work, which every title submission waits for
    u64 tiles;           // held by units
    u64 frame_tiles;     // of those, held by frames of physical memory
    u64 returned;        // so far: tiles copied back when nothing mapped them any more
    // Snapshots (see above).
    u32 snapshots; // held by units
    u32* spare_snapshots[SNAPSHOT_SPARE];
    u32 spare_count;
    // Take points (see above): take_points[serial % TAKE_POINTS] for the last ones, 0 is none.
    GpuRetirePoint take_points[TAKE_POINTS];
    u32 take_serial;
    Counters counters; // so far
    Counters reported; // as of the last report
    u64 report_ms;
    HotRegion hot_up[HOT_BUCKETS];
    HotRegion hot_dl[HOT_BUCKETS];
} g_pt = {SRWLOCK_INIT, SRWLOCK_INIT};

static u32 s_download_before[GPU_TILE_SIZE / 4]; // under g_pt.download_lock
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
    SectionUnits entry = {(u64)range.base, range.size, units};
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

static void list_unit(Unit* u, u64 key) {
    if (u->flags & UNIT_LISTED)
        return;
    u->flags |= UNIT_LISTED;
    g_pt.work.push(key);
}

// --- armed watches by address ------------------------------------------------------------------------

#define WATCH_EMPTY   0ull
#define WATCH_REMOVED 1ull

static u32 watch_slot(u64 va, u32 capacity) {
    return (u32)(((va >> MEM_PAGE_SHIFT) * 0x9E3779B97F4A7C15ull) >> 32) & (capacity - 1);
}

static void watched_put(u64 va, u64 key);

static void watched_grow() {
    WatchMap old = g_pt.watched;
    u32 capacity = old.capacity ? old.capacity * 2 : 4096;
    g_pt.watched.vas = (u64*)calloc(capacity, sizeof(u64));
    g_pt.watched.keys = (u64*)malloc(capacity * sizeof(u64));
    if (!g_pt.watched.vas || !g_pt.watched.keys)
        FATAL("out of memory for GPU page tables");
    g_pt.watched.capacity = capacity;
    g_pt.watched.used = 0;
    for (u32 i = 0; i < old.capacity; i++)
        if (old.vas[i] > WATCH_REMOVED)
            watched_put(old.vas[i], old.keys[i]);
    free(old.vas);
    free(old.keys);
}

// Notes the unit `key` watched at `va` (replacing what was noted there). Page tables lock held.
static void watched_put(u64 va, u64 key) {
    if ((g_pt.watched.used + 1) * 2 > g_pt.watched.capacity)
        watched_grow();
    WatchMap& m = g_pt.watched;
    u32 removed = m.capacity;
    for (u32 i = watch_slot(va, m.capacity);; i = (i + 1) & (m.capacity - 1)) {
        if (m.vas[i] == va) {
            m.keys[i] = key;
            return;
        }
        if (m.vas[i] == WATCH_REMOVED && removed == m.capacity)
            removed = i;
        if (m.vas[i] == WATCH_EMPTY) {
            if (removed == m.capacity)
                m.used++;
            else
                i = removed;
            m.vas[i] = va;
            m.keys[i] = key;
            return;
        }
    }
}

// The unit noted as watched at `va`, forgotten; 0 if none. Page tables lock held.
static u64 watched_take(u64 va) {
    WatchMap& m = g_pt.watched;
    if (!m.capacity)
        return 0;
    for (u32 i = watch_slot(va, m.capacity); m.vas[i] != WATCH_EMPTY; i = (i + 1) & (m.capacity - 1)) {
        if (m.vas[i] == va) {
            m.vas[i] = WATCH_REMOVED;
            return m.keys[i];
        }
    }
    return 0;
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
        Unit* u = id < g_pt.frame_count ? &g_pt.frames[id] : nullptr;
        if (u && !u->va)
            u->va = va;
        return u;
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

// Whether what backs any page of [address, address + size) has a tile (optionally matching any of
// `required_flags`): the GPU's copy of it is in video memory, whichever segment or address it was reached
// through. Read-only: safe under shared g_pt.lock.
static bool range_tiled(u64 address, u64 size, u32 required_flags = 0) {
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
                    if (id < g_pt.frame_count && g_pt.frames[id].tile != GPU_NO_TILE &&
                        (!required_flags || (g_pt.frames[id].flags & required_flags)))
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
                    if (s->units[p].tile != GPU_NO_TILE &&
                        (!required_flags || (s->units[p].flags & required_flags)))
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
    gpu_tiles_free(g_pt.freed_tiles.count, g_pt.freed_tiles.items);
    g_pt.freed_tiles.count = 0;
}

// The unit's snapshot, given one if it has none; nullptr past SNAPSHOT_MAX (or without memory). Page
// tables lock held.
static u32* unit_snapshot(Unit* u) {
    if (u->snapshot)
        return u->snapshot;
    if (g_pt.snapshots >= SNAPSHOT_MAX) {
        LOG_W_ONCE("gpu", "%u page table units hold snapshots; further ones upload whole pages",
                   SNAPSHOT_MAX);
        return nullptr;
    }
    u32* s = g_pt.spare_count ? g_pt.spare_snapshots[--g_pt.spare_count] : (u32*)malloc(GPU_TILE_SIZE);
    if (!s)
        return nullptr;
    u->snapshot = s;
    g_pt.snapshots++;
    return s;
}

// Drops the unit's snapshot: its next upload is a whole page. Page tables lock held.
static void drop_snapshot(Unit* u) {
    if (!u->snapshot)
        return;
    if (g_pt.spare_count < SNAPSHOT_SPARE)
        g_pt.spare_snapshots[g_pt.spare_count++] = u->snapshot;
    else
        free(u->snapshot);
    u->snapshot = nullptr;
    g_pt.snapshots--;
}

static void free_unit_tile(Unit* u) {
    drop_snapshot(u); // of the tile's contents
    if (u->tile == GPU_NO_TILE)
        return;
    // A tile handed to another unit must not stay mapped where this one was: those pages would show the
    // other unit's memory.
    if (page_entries_refs(&g_pt.entries, u->tile))
        drop_tile_entries(u->tile);
    g_pt.freed_tiles.push(u->tile); // still mapped until the next flush (release_freed_tiles)
    if (g_pt.tile_owner[u->tile] & FRAME_KEY)
        g_pt.frame_tiles -= GPU_TILE_SIZE;
    g_pt.tile_owner[u->tile] = 0;
    u->tile = GPU_NO_TILE;
    g_pt.tiles -= GPU_TILE_SIZE;
}

// 16-bit mask of 4 KiB host sub-pages of the 64 KiB page at `page_va` overlapped by [req_va,
// req_va+req_size). `req_size == 0` means the caller doesn't know the byte span (e.g. stale re-resolve) ->
// full 64 KiB mask.
static inline u16 subpage_mask_4k(u64 page_va, u64 req_va, u64 req_size) {
    if (!req_size)
        return 0xFFFFu;
    u64 lo = req_va > page_va ? req_va - page_va : 0;
    u64 req_end = req_va + req_size;
    u64 page_end = page_va + MEM_PAGE_SIZE;
    u64 hi = req_end < page_end ? req_end - page_va : MEM_PAGE_SIZE;
    if (hi <= lo)
        return 0;
    u32 h0 = (u32)(lo >> 12);
    u32 h1 = (u32)((hi - 1) >> 12);
    u32 bits = h1 - h0 + 1;
    return bits >= 16 ? 0xFFFFu : (u16)(((1u << bits) - 1u) << h0);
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

static void mark_writable(Unit* u, u64 key, u16 mask) {
    if (!mask)
        mask = 0xFFFFu;
    bool was_writable = (u->flags & UNIT_WRITABLE) != 0;
    u16 prev_mask = u->write_4k;
    u->write_4k |= mask;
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
    if (FAILED(hr) || !page_entries_add_segment(&g_pt.entries, index)) {
        if (buffer)
            buffer->Release();
        if (!gpu_device_lost(hr))
            LOG_E("gpu", "cannot create the page table segment at 0x%llx (0x%08lx)",
                  (u64)index << PT_SEGMENT_SHIFT, (unsigned long)hr);
        return false;
    }
    gpu_set_name(buffer, "page table segment 0x%llx", (u64)index << PT_SEGMENT_SHIFT);
    Segment& s = g_pt.segments[index];
    s.desktop_address = buffer->GetGPUVirtualAddress();
    // Published last (after entries and desktop_address): lock-free fast path reads s.buffer first.
    InterlockedExchangePointer((void* volatile*)&s.buffer, buffer);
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
    if (value == old_value && old)
        return;
    if (value == PT_ENTRY_EMPTY && !pt_entry_mapped(old) && old_value != PT_ENTRY_STALE)
        return; // nothing was mapped there
    g_pt.maps.push({index, page, value == PT_ENTRY_EMPTY ? GPU_NO_TILE : value - 1});
}

// Resolves segment page `page`: maps it to the tile of what backs it now (giving that a tile), or unmaps
// it. False if the address isn't graphics memory. Page tables lock held exclusively.
static bool resolve_page(u32 index, u32 page, bool writable, u32 route_reason = ROUTE_OTHER, u64 req_va = 0,
                         u64 req_size = 0) {
    u64 va = ((u64)index << PT_SEGMENT_SHIFT) + ((u64)page << MEM_PAGE_SHIFT);
    MemRange range;
    if (!mem_query_range((const void*)va, &range) || !(range.flags & MEM_RANGE_GPU))
        return false;
    u64 key = 0;
    Unit* u = unit_at(va, range, true, &key);
    // Unmapped pages keep how the GPU uses them: memory mapped there later is written by the same views.
    u32 empty = PT_ENTRY_EMPTY | (writable ? PT_ENTRY_WRITABLE : 0);
    // GPU work can't write what the title made GPU read-only (on the console the write faults): views
    // declaring writes there are served for reading, and the unit isn't made writable through this page,
    // so its tile is never taken and copied back for them. The entry still says the views write the page
    // (it is served for them as it is), and a page resolved again checks the protection again.
    bool read_only =
        writable && (range.flags & MEM_RANGE_GPU_READ_ONLY) && mem_gpu_read_only((const void*)va);
    if (read_only)
        g_pt.counters.clipped++;
    if (!u) {
        set_entry(index, page, empty);
        return true;
    }
    if (u->tile == GPU_NO_TILE) {
        if (!gpu_tiles_alloc(1, &u->tile)) {
            u->tile = GPU_NO_TILE;
            set_entry(index, page, empty); // without video memory it reads zero (the pool logged why)
            return true;
        }
        g_pt.tile_owner[u->tile] = key;
        g_pt.tiles += GPU_TILE_SIZE;
        if (key & FRAME_KEY)
            g_pt.frame_tiles += GPU_TILE_SIZE;
        // A frame may show at other addresses the CPU reaches (titles write through a CPU view and let
        // the GPU read through another): watching and taking go by the frame, and cover those.
        bool cpu = (range.flags & MEM_RANGE_CPU_ACCESS) || (key & FRAME_KEY);
        bool host = (key & FRAME_KEY) || (range.flags & MEM_RANGE_SECTION);
        bool gpu_local = (range.flags & MEM_RANGE_GPU_LOCAL) != 0;
        u->flags = (u->flags & ~(UNIT_TAKEN | UNIT_WATCHED | UNIT_CPU | UNIT_HOST | UNIT_RETURNING | UNIT_GPU_LOCAL |
                                 UNIT_ROUTE_MASK)) |
                   UNIT_DIRTY | UNIT_FRESH | (cpu ? UNIT_CPU : 0) | (host ? UNIT_HOST : 0) |
                   (gpu_local ? UNIT_GPU_LOCAL : 0) | ((route_reason & 7u) << UNIT_ROUTE_SHIFT);
        u->write_4k = 0;
        u->taken_4k = 0;
        list_unit(u, key);
    } else {
        if (range.flags & MEM_RANGE_GPU_LOCAL)
            u->flags |= UNIT_GPU_LOCAL;
        if ((u->flags & UNIT_CPU) && !(u->flags & UNIT_WATCHED))
            list_unit(u, key); // its watch ended unseen (other frames were mapped where it was): armed again
    }
    if (writable && !read_only)
        mark_writable(u, key, subpage_mask_4k(va, req_va, req_size));
    bool write_served = (u->flags & UNIT_WRITABLE) || read_only;
    bool partial = (u->flags & UNIT_WRITABLE) && !read_only && u->write_4k != 0xFFFFu;
    set_entry(index, page,
              (u->tile + 1) | (write_served ? PT_ENTRY_WRITABLE : 0) |
                  (partial ? PT_ENTRY_PARTIAL_WRITE : 0));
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

// Lock-free fast-path check: partial-write tiles re-enter under g_pt.lock on GPU_WRITE so a new write view
// hitting a different 4 KiB sub-page within the same 64 KiB unit widens `write_4k`.
static bool page_ready_fast(u32 entry, GpuAccess access) {
    if (!page_ready(entry, access))
        return false;
    return access == GPU_READ || !(entry & PT_ENTRY_PARTIAL_WRITE);
}

// Memory both CPU and GPU use is served by windows over title memory (gpu/gpu_window.h) where the GPU
// writes it (memory it only reads gets tiles, see gpu_translate): the GPU writes the CPU's memory in place,
// coherent with its caches line by line, as on console. That is
// the title's coherent graphics allocations (one block of memory each), committed/lazy virtual sections
// with MEM_RANGE_GPU_LOCAL (which already have a dedicated host view and otherwise trigger heavy
// CPU/GPU ping-pong readbacks on tiles), and physical memory something has written. GPU memory gets
// tiles of video memory instead and no system memory: memory the CPU can't access, placeholder or
// reserve-only MEM_RANGE_GPU_LOCAL memory, and physical memory nothing has written yet (render target
// memory, buffers the GPU fills). One page of the first kind is enough: the CPU uses that buffer, and
// tiles under the rest of it would have every CPU access after a GPU write copy the page back (the
// window binds the other frames too, see gpu_translate). Page tables lock held.
// Checks whether a GPU-only placeholder access (`fl=0x3`, without MEM_RANGE_CPU_ACCESS) covers
// contiguous already-bound physical frames in one chunk that have a coherent CPU+GPU (`fl=0x7`) alias,
// and whose chunk window is either already open or within GPU_ALIAS_CHUNK_WINDOW_CAP. Routing such
// accesses directly through the chunk window keeps CPU and GPU coherent in host RAM without triggering
// page-table on_taken GPU-drain stalls or binding any unbound frames.
static bool fl0x3_bound_coherent_alias(u64 address, u64 size) {
    MemBlock blk;
    if (!mem_bound_physical_block((const void*)address, size, &blk))
        return false;
    u32 chunk;
    u64 chunk_off;
    if (!mem_linear_location(blk.host, &chunk, &chunk_off))
        return false;
    if (!gpu_window_chunk_open(chunk) && gpu_window_chunk_count() >= GPU_ALIAS_CHUNK_WINDOW_CAP)
        return false;
    u64 end = address + size;
    bool has_coherent_alias = false;
    for (u64 va = ALIGN_DOWN(address, MEM_PAGE_SIZE); va < end; va += MEM_PAGE_SIZE) {
        MemRange mr;
        if (!mem_query_range((const void*)va, &mr) || !(mr.flags & MEM_RANGE_PLACEHOLDER) ||
            (mr.flags & MEM_RANGE_GPU_LOCAL))
            return false;
        if (!has_coherent_alias) {
            u64 pfn = MEM_INVALID_PFN;
            if (!mem_frames_at((const void*)va, 1, &pfn) || pfn == MEM_INVALID_PFN)
                return false;
            u64 vas[8];
            u32 n = mem_frame_addresses(pfn, vas, ARRAY_COUNT(vas));
            for (u32 k = 0; k < n && k < ARRAY_COUNT(vas); k++) {
                if (vas[k] == va)
                    continue;
                MemRange ar;
                if (mem_query_range((const void*)vas[k], &ar) &&
                    (ar.flags & (MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS)) ==
                        (MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS) &&
                    !(ar.flags & MEM_RANGE_GPU_LOCAL)) {
                    has_coherent_alias = true;
                    break;
                }
            }
        }
        if (has_coherent_alias && end <= (u64)mr.base + mr.size)
            return true;
    }
    return has_coherent_alias;
}

static bool prefers_window_ex(u64 address, u64 size, u32* miss_reason, bool* out_bound_only = nullptr) {
    if (out_bound_only)
        *out_bound_only = false;
    u32 reason = ROUTE_UNBOUND;
    for (u64 va = ALIGN_DOWN(address, MEM_PAGE_SIZE); va < address + size; va += MEM_PAGE_SIZE) {
        MemRange range;
        if (!mem_query_range((const void*)va, &range)) {
            if (miss_reason)
                *miss_reason = ROUTE_NO_CPU;
            return false;
        }
        if (!(range.flags & MEM_RANGE_CPU_ACCESS)) {
            if ((range.flags & MEM_RANGE_PLACEHOLDER) && !(range.flags & MEM_RANGE_GPU_LOCAL) &&
                fl0x3_bound_coherent_alias(address, size)) {
                if (out_bound_only)
                    *out_bound_only = true;
                return true;
            }
            if (miss_reason)
                *miss_reason = ROUTE_NO_CPU;
            return false;
        }
        if (range.flags & MEM_RANGE_GPU_LOCAL) {
            // Virtual sections with GPU_LOCAL (write-combined dynamic/shared pools) already have a
            // separate host section view (`s->host`). Serving them via page-table tiles causes heavy
            // CPU/GPU ping-pong readbacks (`on_taken`) when the title reads or rewrites them. Route
            // committed or lazily-committed sections to GPU windows; keep reserve-only sections with
            // uncommitted holes (and placeholder ranges) on page tables so OpenExistingHeapFromAddress1
            // never sees uncommitted pages.
            if ((range.flags & MEM_RANGE_SECTION) &&
                ((range.flags & MEM_RANGE_LAZY) ||
                 mem_backing_host_ptr(range.base, range.size, false) != nullptr))
                return true;
            if (miss_reason)
                *miss_reason = ROUTE_GPU_LOCAL;
            return false;
        }
        if (!(range.flags & MEM_RANGE_PLACEHOLDER))
            return true;
        u64 pfn = MEM_INVALID_PFN;
        if (mem_frames_at((const void*)va, 1, &pfn) && pfn != MEM_INVALID_PFN && mem_physical_bound(pfn))
            return true;
    }
    if (miss_reason)
        *miss_reason = reason;
    return false;
}

static bool prefers_window(u64 address, u64 size) {
    return prefers_window_ex(address, size, nullptr);
}

static bool translate(u64 address, u64 size, GpuAccess access, GpuAddress* out, bool* out_page_table,
                      bool reads_window, bool escape_window);

bool gpu_translate(u64 address, u64 size, GpuAccess access, GpuAddress* out, bool* out_page_table,
                   bool escape_window, bool reads_window) {
    return translate(address, size, access, out, out_page_table, reads_window, escape_window);
}

// `reads_window`: memory the CPU uses is windowed for reads too (see gpu_page_tables_route).
static bool translate(u64 address, u64 size, GpuAccess access, GpuAddress* out, bool* out_page_table,
                      bool reads_window, bool escape_window) {
    if (out_page_table)
        *out_page_table = false;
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
            ready = ready && page_ready_fast(entry, access);
            windowed = windowed && (entry & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW;
        }
    }
    if (ready) {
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
    bool any_window = false, any_tiled = false, any_prefer_window = false;
    for (u32 p = first; ok && p <= last; p++) {
        u32 entry = page_entry(&g_pt.entries, (u32)index, p);
        u32 value = entry & PT_ENTRY_VALUE;
        any_window |= value == PT_ENTRY_WINDOW;
        any_prefer_window |= value == PT_ENTRY_PREFER_WINDOW;
        any_tiled |= entry && value != PT_ENTRY_WINDOW && value != PT_ENTRY_PREFER_WINDOW;
    }
    any_tiled = ok && (any_tiled || range_tiled(address, size));
    u32 miss_reason = ROUTE_OTHER;
    bool bound_only = false;
    // Memory the CPU uses is windowed where the GPU writes it: GPU writes land in title memory, coherent
    // with the CPU, where tiles would have every CPU access after them copy the page back (and wait for the
    // work that wrote it). Where the GPU only reads it, tiles: reads of video memory instead of system
    // memory across the bus, which leave the GPU waiting on memory most of the time; CPU writes go up at
    // the next submission.
    bool window_access = access == GPU_WRITE || reads_window || any_prefer_window;
    if (!window_access && ok && !any_tiled) {
        // Lazily-committed virtual sections (MEM_RANGE_SECTION | MEM_RANGE_LAZY, e.g. fl=0x35/0x75)
        // back dynamic sub-allocator heaps where titles mix small read-only SRVs and UAVs on the same
        // 64 KiB page (including page 0 before the first UAV is created). Committed non-lazy sections
        // (fl=0x25) and physical placeholder memory (chunks 0..N) keep VRAM tiles for read-only buffers.
        MemRange smr;
        if (mem_query_range((const void*)address, &smr) &&
            (smr.flags & (MEM_RANGE_SECTION | MEM_RANGE_LAZY)) == (MEM_RANGE_SECTION | MEM_RANGE_LAZY) &&
            !(smr.flags & MEM_RANGE_PLACEHOLDER))
            window_access = true;
    }
    bool prefer =
        ok && !any_tiled && window_access && prefers_window_ex(address, size, &miss_reason, &bound_only);
    if (ok && !any_tiled && (any_window || prefer)) {
        GpuAddress w;
        // Pages windowed already bind the rest of the access too: one window keeps every view of them
        // coherent, where page tables would leave earlier views writing title memory behind the tiles.
        // For fl=0x3 bound coherent-alias accesses (`bound_only`), translate strictly via already-bound
        // physical frames so we never call mem_prepare() or bind unbound neighboring frames.
        bool win_ok = bound_only ? gpu_translate_bound_physical(address, size, true, &w)
                                 : escape_window ? gpu_window_translate_escaped(address, size,
                                                                                  prefer || any_window, &w)
                                                 : gpu_translate_contiguous(address, size,
                                                                              prefer || any_window, &w);
        if (win_ok) {
            for (u32 p = first; p <= last; p++) {
                page_entries_set(&g_pt.entries, (u32)index, p,
                                 PT_ENTRY_WINDOW); // was 0, prefer-window, or a window
                directory_mark(page_address((u32)index, p));
            }
            ReleaseSRWLockExclusive(&g_pt.lock);
            *out = w;
            return true;
        }
        // Not one block of memory (frames mapped out of order, aliases): the page tables serve it.
    }
    u32 route_reason = any_tiled ? ROUTE_ANY_TILED : (any_window || prefer) ? ROUTE_NONCONTIG : miss_reason;
    u64 bad_va = 0;
    bool crossed_range = false;
    // Pre-validate that [address, address + size) stays within a single graphics memory range before
    // mutating any page (so an invalid/oversized access crossing into an adjacent independent GPU range
    // never demotes earlier PT_ENTRY_WINDOW pages into tiles).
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
    if (ok && any_window) {
        if (InterlockedIncrement(&g_pt_demote_gen) == 0)
            InterlockedIncrement(&g_pt_demote_gen);
        static volatile long s_mix_logs = 0;
        if (InterlockedIncrement(&s_mix_logs) <= 8)
            LOG_W("gpu",
                  "GPU %s 0x%llx+0x%llx (route=%u) mixes windowed memory with page tables; the page tables "
                  "serve it, and earlier views of the windowed part see title memory",
                  access == GPU_WRITE ? "write" : "read", address, size, route_reason);
    }
    for (u32 p = first; ok && p <= last; p++) {
        u32 entry = page_entry(&g_pt.entries, (u32)index, p);
        if (page_ready_fast(entry, access))
            continue;
        if (page_ready(entry, access)) {
            u32 tile = pt_entry_tile(entry);
            u64 key = tile != GPU_NO_TILE ? g_pt.tile_owner[tile] : 0;
            Unit* u = key ? unit_of(key) : nullptr;
            if (u) {
                u64 pva = segment_base + ((u64)p << MEM_PAGE_SHIFT);
                mark_writable(u, key, subpage_mask_4k(pva, address, size));
                if (u->write_4k == 0xFFFFu)
                    set_entry((u32)index, p, (u->tile + 1) | PT_ENTRY_WRITABLE);
            }
            continue;
        }
        ok = resolve_page((u32)index, p, access == GPU_WRITE, route_reason, address, size);
        if (!ok)
            bad_va = segment_base + ((u64)p << MEM_PAGE_SHIFT);
    }
    if (ok) {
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

bool gpu_translate_reach(u64 address, u64 reach, GpuAccess access, GpuAddress* out, bool escape_window) {
    if (!gpu_translate(address, 1, access, out, nullptr, escape_window))
        return false;
    GpuAddress initial = *out; // possible escaped lease, released if a wider translate replaces it
    u64 index = address >> PT_SEGMENT_SHIFT;
    if (reach <= 1 || out->buffer != g_pt.segments[index].buffer)
        return true; // a window reaches the rest of its block
    u64 segment_base = index << PT_SEGMENT_SHIFT;
    u64 segment_end = segment_base + PT_SEGMENT_SIZE;
    u64 want_end = address + reach;
    if (want_end < address || want_end > segment_end)
        want_end = segment_end;
    const volatile u32* entries = g_pt.entries.segments[index];
    u32 first = (u32)((address - segment_base) >> MEM_PAGE_SHIFT);
    u32 last = (u32)((want_end - 1 - segment_base) >> MEM_PAGE_SHIFT);
    // Fast lock-free scan: if every page in [address, want_end) up to the first windowed page is already
    // ready for `access`, no page needs resolving and `out` already covers the segment tail without
    // acquiring g_mem.range_lock (mem_query_range / prefers_window) or g_pt.lock.
    bool all_ready = access == GPU_READ || page_ready_fast(entries[first], access);
    for (u32 p = first + 1; all_ready && p <= last; p++) {
        u32 entry = entries[p];
        if ((entry & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW)
            break;
        if (!page_ready_fast(entry, access))
            all_ready = false;
    }
    if (all_ready)
        return true;
    MemRange range;
    if (!mem_query_range((const void*)address, &range))
        return true;
    u64 end = want_end;
    u64 range_end = (u64)range.base + range.size;
    end = end < range_end ? end : range_end;
    // Pages windows serve stay theirs (views over them see title memory). So do pages not routed yet that
    // windows would serve (memory the CPU uses), past the first page's worth of bytes the access surely
    // reaches: the rest of the reach is a guess, and routing is for good, so tiles there would leave every
    // CPU access after a GPU write copying the page back.
    // `out->buffer == g_pt.segments[index].buffer` above guarantees segment `index` exists and its entry
    // array was published before `s.buffer` (never freed). `prefers_window` touches no `g_pt` state.
    for (u64 va = ALIGN_DOWN(address, MEM_PAGE_SIZE) + MEM_PAGE_SIZE; va < end; va += MEM_PAGE_SIZE) {
        u32 page = (u32)((va - (index << PT_SEGMENT_SHIFT)) >> MEM_PAGE_SHIFT);
        u32 entry = entries[page];
        u32 val = entry & PT_ENTRY_VALUE;
        bool unrouted = !entry || val == PT_ENTRY_PREFER_WINDOW;
        // Pages tiled for reading that windows would serve for writes are the CPU's too: the guessed
        // reach doesn't make them written by the GPU (only relevant for write views).
        bool cpu_read_tile = access == GPU_WRITE && !unrouted && val != PT_ENTRY_WINDOW &&
                             !(entry & PT_ENTRY_WRITABLE) && prefers_window(va, 1);
        if (val == PT_ENTRY_WINDOW || cpu_read_tile ||
            (unrouted && va >= address + MEM_PAGE_SIZE && prefers_window(va, 1))) {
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
    bool wide_ok = end > address + 1 &&
                   (end > ALIGN_DOWN(address, MEM_PAGE_SIZE) + MEM_PAGE_SIZE || access == GPU_WRITE) &&
                   gpu_translate(address, end - address, access, &wide, nullptr, escape_window);
    if (!wide_ok && access == GPU_WRITE) {
        // At least the rest of the view's first page.
        u64 first_end = ALIGN_DOWN(address, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
        wide_ok = gpu_translate(address, first_end - address, access, &wide, nullptr, escape_window);
    }
    if (wide_ok) {
        if (escape_window && !initial.permanent && initial.buffer != wide.buffer && initial.buffer)
            initial.buffer->Release();
        *out = wide;
    }
    return true;
}

bool gpu_translate_current(u64 address, u64 size, GpuAddress* out, bool* out_page_table, bool allow_ro_pt) {
    if (out_page_table)
        *out_page_table = false;
    size = size ? size : 1;
    u64 index = address >> PT_SEGMENT_SHIFT;
    bool any_writable = false;
    bool all_mapped = false;
    bool any_dirty = false;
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
            if ((entry & PT_ENTRY_WRITABLE) &&
                (pt_entry_mapped(entry) || (entry & PT_ENTRY_VALUE) == PT_ENTRY_STALE)) {
                any_writable = true;
                break;
            }
            if (!page_ready(entry, GPU_READ)) {
                all_mapped = false;
            } else {
                u32 tile = pt_entry_tile(entry);
                if (tile != GPU_NO_TILE) {
                    u64 key = g_pt.tile_owner[tile];
                    const Unit* u = key ? unit_of(key) : nullptr;
                    if (u) {
                        if (u->flags & (UNIT_WRITABLE | UNIT_TAKEN)) {
                            any_writable = true;
                            break;
                        }
                        if (u->flags & (UNIT_DIRTY | UNIT_FRESH | UNIT_LISTED))
                            any_dirty = true;
                    }
                }
            }
        }
        if (!any_writable && !all_mapped)
            any_writable = range_tiled(address, size, UNIT_WRITABLE | UNIT_TAKEN);
        ReleaseSRWLockShared(&g_pt.lock);
    }
    if (any_writable || (allow_ro_pt && all_mapped && !any_dirty))
        return gpu_translate(address, size, GPU_READ, out, out_page_table);
    // A window would back frames nothing has written (and pin them for the GPU) only to read zeros: the
    // caller reads title memory itself, taking zeros for them (see mem_any_pending). Nor does it open a
    // physical memory chunk's window, which would pin the whole chunk for good.
    if (mem_any_pending((const void*)address, size))
        return false;
    return gpu_translate_open(address, size, out);
}

bool gpu_page_tables_any_writable_tile(u64 address, u64 size) {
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
    bool any_writable = false;
    AcquireSRWLockShared(&g_pt.lock);
    const Segment& s = g_pt.segments[index];
    for (u32 p = first; s.buffer && !any_writable && p <= last; p++) {
        u32 entry = page_entry(&g_pt.entries, (u32)index, p);
        any_writable = (entry & PT_ENTRY_WRITABLE) &&
                       (pt_entry_mapped(entry) || (entry & PT_ENTRY_VALUE) == PT_ENTRY_STALE);
    }
    if (!any_writable)
        any_writable = range_tiled(address, size, UNIT_WRITABLE | UNIT_TAKEN);
    ReleaseSRWLockShared(&g_pt.lock);
    return any_writable;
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
    if (value != PT_ENTRY_EMPTY) {
        u64 key = g_pt.tile_owner[value - 1];
        Unit* u = key ? unit_of(key) : nullptr;
        if (u && u->va >= r->base && u->va < r->base + r->size) {
            if (u->flags & UNIT_WATCHED)
                watched_take(u->va);
            u->flags &= ~UNIT_WATCHED;
            u->va = 0; // another address is found for it
            if (u->flags & UNIT_CPU)
                list_unit(u, key);
        }
    }
    // The unit keeps its tile until the flush: resolved again then, the page may show it again.
    page_entries_set(&g_pt.entries, index, page, PT_ENTRY_STALE | (entry & PT_ENTRY_WRITABLE));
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
    page_entries_set(&g_pt.entries, index, page, PT_ENTRY_STALE | (entry & PT_ENTRY_WRITABLE));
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
};

static struct {
    SRWLOCK lock;
    PtWatchEvent* items;
    u32 count;
    u32 capacity;
    volatile long pending;
} g_pt_watch_inbox = {SRWLOCK_INIT};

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

    for (u32 i = 0; i < n; i++) {
        u64 base = batch[i].base;
        u64 size = batch[i].size;
        for (u64 va = ALIGN_UP(base, MEM_PAGE_SIZE); va + MEM_PAGE_SIZE <= base + size; va += MEM_PAGE_SIZE) {
            u64 key = 0;
            Unit* u = tiled_unit_at(va, &key);
            if (u && (u->flags & UNIT_WATCHED) && u->va == va) {
                u->flags = (u->flags & ~UNIT_WATCHED) | UNIT_DIRTY;
                list_unit(u, key);
                watched_take(va);
                g_pt.counters.watch_faults++;
            }
        }
    }
    grow_watch_drain_locked(n * 2 > PT_WATCH_INBOX_MIN ? n * 2 : PT_WATCH_INBOX_MIN);
}

static void on_mapping_changed(const u8* base, u64 size) {
    if (!g_pt.live)
        return;
    AcquireSRWLockExclusive(&g_pt.lock);
    drain_pt_watch_inbox_locked();
    u64 start = (u64)base;
    stale_range(start, size);
    // A range of graphics memory released (and maybe another made at its address since): its units and
    // their tiles go. Nothing maps them any more once all of its pages are stale.
    MemRange range;
    SectionUnits* sec = find_section(start);
    if (sec && (!mem_query_range((const void*)sec->base, &range) || (u64)range.base != sec->base ||
                range.size != sec->size)) {
        stale_range(sec->base, sec->size);
        for (u64 i = 0; i < sec->size >> MEM_PAGE_SHIFT; i++)
            free_unit_tile(&sec->units[i]);
        free(sec->units);
        u32 at = (u32)(sec - g_pt.sections.items);
        memmove(sec, sec + 1, (g_pt.sections.count - at - 1) * sizeof(SectionUnits));
        g_pt.sections.count--;
    }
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
        free_unit_tile(&u);
        u.flags &= UNIT_LISTED; // a listed key finds nothing to do; a return finds it gone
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
    if (kind == MEM_WATCH_ENDED) {
        AcquireSRWLockExclusive(&g_pt_watch_inbox.lock);
        if (g_pt_watch_inbox.count == g_pt_watch_inbox.capacity) {
            u32 cap = g_pt_watch_inbox.capacity ? g_pt_watch_inbox.capacity * 2 : 256;
            PtWatchEvent* grown =
                (PtWatchEvent*)realloc(g_pt_watch_inbox.items, cap * sizeof(PtWatchEvent));
            if (!grown)
                FATAL("out of memory queuing page table watch events");
            g_pt_watch_inbox.items = grown;
            g_pt_watch_inbox.capacity = cap;
        }
        g_pt_watch_inbox.items[g_pt_watch_inbox.count++] = {base, size};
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
        if (size == MEM_PAGE_SIZE && base % MEM_PAGE_SIZE == 0) {
            u64 key = watched_take(base);
            Unit* u = key ? unit_of(key) : nullptr;
            if (u && (u->flags & UNIT_WATCHED) && u->va == base) {
                u->flags &= ~UNIT_WATCHED;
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
            u->flags |= UNIT_DIRTY;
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
            u->flags |= UNIT_DIRTY;
            list_unit(u, key);
        }
    }
    ReleaseSRWLockExclusive(&g_pt.lock);
}

// --- the page tables' queue --------------------------------------------------------------------------

// Records into `l` once the GPU is done with its last use. Page tables lock held.
static bool begin_list(CopyList& l) {
    HRESULT hr;
    if (!l.list) {
        hr = gpu_device()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&l.allocator));
        if (SUCCEEDED(hr))
            hr = gpu_device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, l.allocator, nullptr,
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
static u8* host_page(Unit* u, u64 key, bool bind) {
    if (key & FRAME_KEY) {
        u64 pfn = (key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT;
        return bind ? mem_physical_ptr(pfn) : mem_physical_bound_ptr(pfn);
    }
    return mem_backing_host_ptr((const void*)u->va, MEM_PAGE_SIZE, bind);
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
    bool fresh;    // the tile holds nothing written yet
    bool changed;  // only the dwords that differ from the unit's snapshot go up (see Snapshots)
    u32 first_run; // changed or partial upload_mask: its runs in s_runs
    u32 run_count;
    u32 staged_bytes; // bytes staged in g_pt.staging for this unit
    u16 upload_mask;  // 4 KiB sub-pages safe to upload (excludes already-taken GPU-written sub-pages)
};

struct WorkCandidate {
    Unit* u;
    u64 key;
    u32 op_watch;
    u32 op_take_first;
    u32 op_take_count;
    u16 to_take;
    bool fresh;
    bool need_watch;
};

static Array<Upload> s_uploads; // under the page tables lock
static Array<u64> s_deferred;   // units listed again for the next flush
static Array<PageRun> s_runs;   // of changed-dword and partial-subpage uploads
static Array<WorkCandidate> s_candidates;
static Array<MemWatchTakeOp> s_mem_ops;
static Array<bool> s_taken_out;
static Array<bool> s_watched_out; // whether a unit's watch was still armed when the batch took its page
static Array<u16> s_take_masks;   // 4 KiB sub-page mask per entry of s_mem_ops
static PageRun s_page_runs[PT_PAGE_MAX_RUNS];

// A take point for units taken by this flush: the work handed to the queues so far (see take points).
// Page tables lock held.
static u32 new_take_point() {
    if (++g_pt.take_serial == 0)
        g_pt.take_serial = 1; // 0 is none
    gpu_handed_point(&g_pt.take_points[g_pt.take_serial % TAKE_POINTS]);
    return g_pt.take_serial;
}

static u64 prepare_units(u64* work_ticks, u64* diff_ticks) {
    u64 pt0 = work_ticks ? prof_now_qpc() : 0;
    s_uploads.count = 0;
    s_deferred.count = 0;
    s_candidates.count = 0;
    s_mem_ops.count = 0;
    s_taken_out.count = 0;
    s_watched_out.count = 0;
    s_take_masks.count = 0;
    u32 take = 0; // this flush's take point, once a unit is taken
    for (u32 i = 0; i < g_pt.work.count; i++) {
        u64 key = g_pt.work.items[i];
        Unit* u = unit_of(key);
        if (!u)
            continue;
        u->flags &= ~UNIT_LISTED;
        if (u->tile == GPU_NO_TILE || (u->flags & UNIT_RETURNING))
            continue; // nothing to keep in step: no tile, or one nothing maps that goes back to title memory
        if ((key & FRAME_KEY) && !u->va)
            u->va = frame_address(key); // 0 while mapped nowhere: listed again when the GPU reaches it
        bool cpu = (u->flags & UNIT_CPU) && u->va;
        bool fresh = (u->flags & UNIT_FRESH) != 0;
        bool device = cpu && mem_device_writes_pending(u->va, MEM_PAGE_SIZE);
        device = device || ((key & FRAME_KEY) &&
                            mem_device_writes_pending_frame((key & ~FRAME_KEY) << MEM_PAGE_NUMBER_SHIFT));
        if (device) {
            // A device (a file read, DirectStorage) writes it now, which fails on a watched or taken page
            // instead of faulting; its report brings the data. Meanwhile the GPU reads zeros, not
            // whatever the tile held before.
            if (fresh)
                s_uploads.push({u->tile, nullptr, key, true, false, 0, 0, 0, 0xFFFFu});
            u->flags &= ~UNIT_FRESH;
            s_deferred.push(key);
            continue;
        }
        bool need_watch = cpu && !(u->flags & UNIT_WATCHED);
        bool can_take = cpu && (u->flags & (UNIT_WRITABLE | UNIT_HOST)) == (UNIT_WRITABLE | UNIT_HOST);
        u16 want_take = can_take ? (u->write_4k ? u->write_4k : 0xFFFFu) : 0;
        u16 to_take = (u16)(want_take & ~u->taken_4k);
        u32 op_watch = 0xFFFFFFFFu;
        u32 op_take_first = 0xFFFFFFFFu;
        u32 op_take_count = 0;
        if (to_take == 0xFFFFu) {
            // Full 64 KiB take: single combined watch+take op (exact legacy fast path).
            op_watch = s_mem_ops.count;
            op_take_first = op_watch;
            op_take_count = 1;
            s_mem_ops.push({(const void*)u->va, MEM_PAGE_SIZE, true, true});
            s_taken_out.push(false);
            s_watched_out.push(false);
            s_take_masks.push(0xFFFFu);
        } else {
            if (need_watch || to_take) {
                // Keep the 64 KiB write watch armed on all untaken 4 KiB sub-pages; when `to_take` is
                // non-zero this also reports whether an unreported CPU write ended the watch.
                op_watch = s_mem_ops.count;
                s_mem_ops.push({(const void*)u->va, MEM_PAGE_SIZE, true, false});
                s_taken_out.push(false);
                s_watched_out.push(false);
                s_take_masks.push(0);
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
                    u16 run_mask = bits >= 16 ? 0xFFFFu : (u16)(((1u << bits) - 1u) << start);
                    s_mem_ops.push({(const void*)(u->va + (u64)start * 4096), (u64)bits * 4096, false, true});
                    s_taken_out.push(false);
                    s_watched_out.push(false);
                    s_take_masks.push(run_mask);
                    op_take_count++;
                }
            }
        }
        s_candidates.push({u, key, op_watch, op_take_first, op_take_count, to_take, fresh, need_watch});
    }
    if (s_mem_ops.count)
        mem_watch_and_take_batch(s_mem_ops.items, s_mem_ops.count, WATCH_CLIENT, s_taken_out.items,
                                 s_watched_out.items);
    for (u32 i = 0; i < s_candidates.count; i++) {
        const WorkCandidate& c = s_candidates.items[i];
        Unit* u = c.u;
        // A write ends a watch and makes the page writable at once, but its report comes after: a unit
        // whose watch is gone though no report said so was written meanwhile, and is taken now with that
        // write in title memory only. It goes up with this flush (title memory is read after the take),
        // or a later copy back would put the tile's older contents over the write. The batch armed the
        // watch again.
        if (c.to_take && !c.need_watch && !s_watched_out.items[c.op_watch]) {
            u->flags |= UNIT_DIRTY;
            g_pt.counters.unreported_writes++;
        }
        if (c.need_watch) {
            // Armed before title memory is read: what the CPU wrote while nothing watched goes up with it.
            watched_put(u->va, c.key);
            u->flags |= UNIT_WATCHED | UNIT_DIRTY;
        }
        // Only untaken 4 KiB sub-pages may be uploaded from title memory; already-taken sub-pages belong to
        // GPU writes until copied back via on_taken.
        u16 prev_taken = u->taken_4k;
        u16 upload_mask = (u16)~prev_taken;
        if ((u->flags & UNIT_DIRTY) && upload_mask) {
            const u8* host = host_page(u, c.key, false);
            if (!host)
                drop_snapshot(u); // the tile gets zeros, which a snapshot wouldn't know
            // With a snapshot, GPU work may have written the tile since it was copied back.
            bool changed = host && u->snapshot && !c.fresh;
            s_uploads.push({u->tile, host, c.key, c.fresh, changed, 0, 0, 0, upload_mask});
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
                if (s_taken_out.items[c.op_take_first + k])
                    newly_taken |= s_take_masks.items[c.op_take_first + k];
                else
                    any_failed = true;
            }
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
    g_pt.work.count = 0;
    for (u32 i = 0; i < s_deferred.count; i++)
        list_unit(unit_of(s_deferred.items[i]), s_deferred.items[i]);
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
        if (!up.host) {
            up.staged_bytes = 0;
            continue;
        }
        if (!up.changed && up.upload_mask == 0xFFFFu) {
            up.staged_bytes = GPU_TILE_SIZE;
            bytes += GPU_TILE_SIZE;
            continue;
        }
        u32 n = 0;
        if (up.changed) {
            n = page_diff_masked((const u32*)up.host, unit_of(up.key)->snapshot, up.upload_mask, s_page_runs);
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
        up.staged_bytes = run_bytes;
        bytes += run_bytes;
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
                                u64* alloc_ticks, u64* copy_ticks) {
    if (start >= end)
        return false;
    u64 pt2 = alloc_ticks ? prof_now_qpc() : 0;
    // One region of the staging ring for this slice: growing the ring retires its buffer, which a list
    // being recorded can't lose.
    u64 at = 0;
    bool staged =
        list && slice_bytes && gpu_ring_alloc(&g_pt.staging, slice_bytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &at);
    if (list && slice_bytes && !staged)
        LOG_E("gpu", "no staging memory for %llu KiB of title memory; it is uploaded later", slice_bytes >> 10);
    u64 pt3 = (alloc_ticks || copy_ticks) ? prof_now_qpc() : 0;
    if (alloc_ticks)
        *alloc_ticks += pt3 - pt2;
    bool recorded = false;
    bool used_wc = false;
    ID3D12Resource* run_pool = nullptr;
    u64 run_dst = 0, run_src = 0, run_bytes = 0;
    auto flush_whole_run = [&]() {
        if (run_bytes) {
            list->CopyBufferRegion(run_pool, run_dst, g_pt.staging.buffer, run_src, run_bytes);
            run_pool = nullptr;
            run_bytes = 0;
        }
    };
    for (u32 i = start; i < end; i++) {
        const Upload& up = s_uploads.items[i];
        u64 dst = 0;
        ID3D12Resource* pool = pool_tile(up.tile, &dst);
        if (up.host && staged && (up.changed || up.upload_mask != 0xFFFFu)) {
            flush_whole_run();
            // The staged dwords are the snapshot's from now on: read once, so both hold the same values.
            u32* snapshot = up.changed ? unit_of(up.key)->snapshot : nullptr;
            for (u32 r = up.first_run; r < up.first_run + up.run_count; r++) {
                u64 offset = (u64)s_runs.items[r].first * 4, size = (u64)s_runs.items[r].count * 4;
                if (snapshot) {
                    // Copy title memory into the cached snapshot first, then stage from the snapshot so we
                    // still read `up.host` once while avoiding CPU reads from write-combined upload memory.
                    memcpy((u8*)snapshot + offset, up.host + offset, size);
                    mem_copy_wc_nofence(g_pt.staging.mapped + at, (const u8*)snapshot + offset, size);
                } else {
                    mem_copy_wc_nofence(g_pt.staging.mapped + at, up.host + offset, size);
                }
                if (size >= 128)
                    used_wc = true;
                list->CopyBufferRegion(pool, dst + offset, g_pt.staging.buffer, at, size);
                at += size;
                g_pt.counters.changed_dwords += size / 4;
            }
            g_pt.counters.changed_runs += up.run_count;
            g_pt.counters.changed_pages++;
            recorded = recorded || up.run_count;
            continue;
        }
        if (up.host && staged) {
            mem_copy_wc_nofence(g_pt.staging.mapped + at, up.host, GPU_TILE_SIZE);
            used_wc = true;
            if (run_bytes && run_pool == pool && run_dst + run_bytes == dst && run_src + run_bytes == at) {
                run_bytes += GPU_TILE_SIZE;
            } else {
                flush_whole_run();
                run_pool = pool;
                run_dst = dst;
                run_src = at;
                run_bytes = GPU_TILE_SIZE;
            }
            at += GPU_TILE_SIZE;
            g_pt.counters.whole_pages++;
            Unit* up_u = unit_of(up.key);
            u32 up_route = (up_u->flags & UNIT_ROUTE_MASK) >> UNIT_ROUTE_SHIFT;
            if (up.key & FRAME_KEY)
                g_pt.counters.whole_frame++;
            if (up_u->flags & UNIT_GPU_LOCAL)
                g_pt.counters.whole_gpu_local++;
            g_pt.counters.whole_by_route[up_route]++;
            hot_note(g_pt.hot_up, up_u->va, up.key, up_route, 0);
            recorded = true;
            continue;
        }
        flush_whole_run();
        // Defined meanwhile: a tile without data yet reads zeros (as does title memory without any). One
        // holding data keeps it until its upload, which may hold GPU writes zeros would lose.
        if (list && (!up.host || up.fresh) && up.upload_mask == 0xFFFFu) {
            list->CopyBufferRegion(pool, dst, g_pt.zeros, 0, GPU_TILE_SIZE);
            recorded = true;
        }
        if (up.host) {
            // Uploaded later; until then the tile isn't the newer copy for sub-pages just taken this flush.
            Unit* u = unit_of(up.key);
            if (u->flags & UNIT_TAKEN) {
                u16 give_mask = (u16)(u->taken_4k & up.upload_mask);
                if (give_mask) {
                    u->taken_4k &= (u16)~give_mask;
                    if (!u->taken_4k)
                        u->flags &= ~UNIT_TAKEN;
                    give_subpages(u->va, give_mask);
                }
            }
            u->flags |= UNIT_DIRTY;
            list_unit(u, up.key);
        }
    }
    if (used_wc)
        mem_wc_fence();
    flush_whole_run();
    if (copy_ticks)
        *copy_ticks += prof_now_qpc() - pt3;
    return recorded;
}

// --- tiles nothing maps ------------------------------------------------------------------------------

// Ends what a unit's tile needed (its watch, its pages taken from the CPU) and frees the tile: title
// memory is the only copy from now on, as for memory the GPU never reached. Page tables lock held.
static void release_unit(Unit* u, u64 key) {
    if (u->flags & UNIT_WATCHED) {
        mem_unwatch_writes((const void*)u->va, MEM_PAGE_SIZE, WATCH_CLIENT);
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
    u->flags &= UNIT_LISTED; // a listed key finds nothing to do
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
                u16 mask = u->taken_4k ? u->taken_4k : 0xFFFFu;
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
        if (pt_entry_mapped(entries[k])) {
            gpu_directory_set(va, s.buffer, offset);
            return;
        }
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

static void flush_locked() {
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
            !resolve_page(p.segment, p.page, (entry & PT_ENTRY_WRITABLE) != 0, ROUTE_STALE))
            set_entry(p.segment, p.page, PT_ENTRY_EMPTY); // no longer graphics memory
    }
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
    if (!g_pt.work.count && !g_pt.maps.count && !gpu_directory_pending() && !returning) {
        release_freed_tiles(); // no mapping change pending: counted flushes unmapped them already
        return;
    }
    bool prof = prof_enabled();
    u64 work_ticks = 0, diff_ticks = 0, alloc_ticks = 0, copy_ticks = 0, begin_ticks = 0, exec_ticks = 0;
    u64 rec_t0 = prof ? prof_now_qpc() : 0;
    u64 total_bytes = prepare_units(prof ? &work_ticks : nullptr, prof ? &diff_ticks : nullptr);
    sort_uploads_by_tile();
    u32 upload_pos = 0;
    u32 unviewed[GPU_TILE_MAX_HEAPS];
    u32 unviewed_count = 0;
    if (total_bytes > PT_STAGING_CHUNK) {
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
            if (end == s_uploads.count)
                break; // final slice shares the last list with directory, returns, and maps
            CopyList& cl = g_pt.lists[g_pt.next_list];
            u64 b0 = prof ? prof_now_qpc() : 0;
            bool rec = begin_list(cl);
            if (prof)
                begin_ticks += prof_now_qpc() - b0;
            bool chunk_copied = record_upload_slice(rec ? cl.list : nullptr, upload_pos, end, slice_bytes,
                                                    prof ? &alloc_ticks : nullptr, prof ? &copy_ticks : nullptr);
            if (rec)
                cl.list->Close();
            if (rec && chunk_copied) {
                u64 e0 = prof ? prof_now_qpc() : 0;
                ID3D12CommandList* lists[] = {cl.list};
                u64 number = gpu_queue_execute(g_pt.queue, g_pt.slot, 1, lists);
                release_unviewed_heaps(unviewed, &unviewed_count);
                if (prof)
                    exec_ticks += prof_now_qpc() - e0;
                cl.submission = number;
                gpu_ring_submitted(&g_pt.staging, number);
                g_pt.next_list = (g_pt.next_list + 1) % COPY_LISTS;
                g_pt.last_submission = number;
            }
            upload_pos = end;
        }
    }
    u64 rem_bytes = 0;
    for (u32 i = upload_pos; i < s_uploads.count; i++)
        rem_bytes += s_uploads.items[i].staged_bytes;
    CopyList& l = g_pt.lists[g_pt.next_list];
    bool has_list_work = (upload_pos < s_uploads.count) || gpu_directory_pending() || returning;
    bool recording = false;
    bool copied = false;
    ID3D12Resource* units_staging = nullptr;
    u32 returned = 0;
    if (has_list_work) {
        u64 pt_t0 = prof ? prof_now_qpc() : 0;
        recording = begin_list(l);
        u64 pt_t1 = prof ? prof_now_qpc() : 0;
        if (prof)
            begin_ticks += pt_t1 - pt_t0;
        copied = record_upload_slice(recording ? l.list : nullptr, upload_pos, s_uploads.count, rem_bytes,
                                     prof ? &alloc_ticks : nullptr, prof ? &copy_ticks : nullptr);
        // The directory takes a second region of the staging ring. Growing the ring for it retires the buffer
        // the units' copies read, so the list holds that buffer until it is submitted.
        units_staging = copied ? g_pt.staging.buffer : nullptr;
        if (units_staging)
            units_staging->AddRef();
        copied = (recording && gpu_directory_record(l.list, &g_pt.staging)) || copied;
        returned = recording ? record_returns(l.list) : 0;
        copied = copied || returned;
        if (recording)
            l.list->Close();
    }
    u64 pt_t2 = prof ? prof_now_qpc() : 0;
    if (prof) {
        if (begin_ticks || has_list_work)
            prof_record(PROF_PT_BEGIN_LIST, prof_qpc_to_us(begin_ticks), 0, "gpu", "PTBeginList");
        prof_record(PROF_PT_REC_WORK, prof_qpc_to_us(work_ticks), s_uploads.count);
        prof_record(PROF_PT_REC_DIFF, prof_qpc_to_us(diff_ticks), s_runs.count);
        prof_record(PROF_PT_REC_ALLOC, prof_qpc_to_us(alloc_ticks), total_bytes);
        prof_record(PROF_PT_REC_COPY, prof_qpc_to_us(copy_ticks), total_bytes);
        u64 rec_total = pt_t2 - rec_t0;
        u64 rec_excl = rec_total > (begin_ticks + exec_ticks) ? rec_total - (begin_ticks + exec_ticks) : 0;
        prof_record(PROF_PT_RECORD_UNITS, prof_qpc_to_us(rec_excl), 0, "gpu", "PTRecordUnits");
    }
    if (!copied && !g_pt.maps.count) {
        if (unviewed_count) {
            g_pt.last_submission = gpu_queue_execute(g_pt.queue, g_pt.slot, 0, nullptr);
            release_unviewed_heaps(unviewed, &unviewed_count);
        }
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
    u64 pt_t3 = prof ? prof_now_qpc() : 0;
    if (prof)
        prof_record(PROF_PT_APPLY_MAPS, prof_qpc_to_us(pt_t3 - pt_t2), 0, "gpu", "PTApplyMaps");
    ID3D12CommandList* lists[] = {l.list};
    u64 number = gpu_queue_execute(g_pt.queue, g_pt.slot, copied ? 1 : 0, lists); // after the mappings
    release_unviewed_heaps(unviewed, &unviewed_count);
    release_freed_tiles(); // their unmapping is counted now
    if (prof)
        prof_record(PROF_PT_EXECUTE, prof_qpc_to_us(exec_ticks + (prof_now_qpc() - pt_t3)), 0, "gpu",
                    "PTExecute");
    if (units_staging)
        gpu_retire(units_staging); // released once the GPU is done with the list
    if (copied) {
        l.submission = number;
        gpu_ring_submitted(&g_pt.staging, number);
        g_pt.next_list = (g_pt.next_list + 1) % COPY_LISTS;
    }
    if (returned)
        g_pt.return_submission = number;
    g_pt.last_submission = number;
}

static bool work_pending() {
    return g_pt.work.count || g_pt.maps.count || g_pt.freed_tiles.count || g_pt.stale.count ||
           g_pt.directory_pages.count || g_pt.returns.count || gpu_directory_pending() ||
           gpu_window_removed_pending();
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
static void report(const Counters& now, const Counters& then, u64 ms, u32 snapshots,
                   const HotRegion* hot_up, const HotRegion* hot_dl) {
    if (!memcmp(&now, &then, sizeof(now)))
        return;
    double seconds = (double)ms / 1000.0;
    LOG_I("gpu",
          "page tables, last %.0f s: %llu pages copied back (%.1f/s) after %llu CPU faults on taken pages, "
          "%llu of them waited for GPU work (%llu ms, %llu gave up); %llu CPU writes ended watches (%llu "
          "found by a take before their report); "
          "uploads: %llu whole pages (gpu_local %llu, frames %llu), %llu pages as changed dwords (%llu dwords in %llu runs); %llu pages "
          "GPU write views reach are GPU read-only; snapshots %llu MiB; "
          "route_up(nocpu/gloc/unbnd/nonctg/tiled/stale=%llu/%llu/%llu/%llu/%llu/%llu) "
          "route_dl(%llu/%llu/%llu/%llu/%llu/%llu)",
          seconds, now.downloads - then.downloads, (double)(now.downloads - then.downloads) / seconds,
          now.taken_faults - then.taken_faults, now.waited - then.waited, (now.wait_us - then.wait_us) / 1000,
          now.wait_timeouts - then.wait_timeouts, now.watch_faults - then.watch_faults,
          now.unreported_writes - then.unreported_writes,
          now.whole_pages - then.whole_pages, now.whole_gpu_local - then.whole_gpu_local,
          now.whole_frame - then.whole_frame, now.changed_pages - then.changed_pages,
          now.changed_dwords - then.changed_dwords, now.changed_runs - then.changed_runs,
          now.clipped - then.clipped, ((u64)snapshots * GPU_TILE_SIZE) >> 20,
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
          now.downloads_by_route[ROUTE_STALE] - then.downloads_by_route[ROUTE_STALE]);
    report_hot("dl", hot_dl, true);
    report_hot("up", hot_up, false);
}

// Flushes what is pending and returns the page table work submitted so far. Under the lock: another
// thread's flush may hold what the caller's work needs and not be submitted yet.
static u64 flush(bool poll = true) {
    if (poll)
        mem_poll_device_writes(); // writes finished since go up now
    u64 now_ms = GetTickCount64();
    Counters now, then;
    HotRegion hot_up[HOT_BUCKETS];
    HotRegion hot_dl[HOT_BUCKETS];
    u64 ms = 0;
    u32 snapshots = 0;
    u64 lock_t0 = prof_enabled() ? prof_now_qpc() : 0;
    // Fast path: most submissions have no new page-table work and don't need an exclusive lock.
    // Taking g_pt.lock shared still serializes behind any in-flight flush_locked() so callers never
    // read a stale last_submission before a concurrent flush finishes submitting.
    AcquireSRWLockShared(&g_pt.lock);
    u64 lock_ticks = lock_t0 ? (prof_now_qpc() - lock_t0) : 0;
    if (!g_pt_watch_inbox.pending && !work_pending() && (now_ms - g_pt.report_ms < REPORT_MS)) {
        u64 last = g_pt.last_submission;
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
    drain_pt_watch_inbox_locked();
    if (work_pending())
        flush_locked();
    u64 last = g_pt.last_submission;
    if (now_ms - g_pt.report_ms >= REPORT_MS) {
        now = g_pt.counters;
        then = g_pt.reported;
        ms = g_pt.report_ms ? now_ms - g_pt.report_ms : REPORT_MS;
        snapshots = g_pt.snapshots;
        g_pt.reported = g_pt.counters;
        g_pt.report_ms = now_ms;
        memcpy(hot_up, g_pt.hot_up, sizeof(hot_up));
        memcpy(hot_dl, g_pt.hot_dl, sizeof(hot_dl));
        memset(g_pt.hot_up, 0, sizeof(g_pt.hot_up));
        memset(g_pt.hot_dl, 0, sizeof(g_pt.hot_dl));
    }
    ReleaseSRWLockExclusive(&g_pt.lock);
    if (lock_t0)
        prof_record(PROF_PT_LOCK_WAIT, prof_qpc_to_us(lock_ticks), 0, "gpu", "PTLockWait");
    if (ms)
        report(now, then, ms, snapshots, hot_up, hot_dl);
    return last;
}

static void submit_queue(ID3D12CommandQueue* queue, bool poll) {
    if (!g_pt.live)
        return;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 last = flush(poll);
    if (last)
        gpu_queue_wait_pt(queue, g_pt.fence, last);
    if (t0)
        prof_record(PROF_PT_SUBMIT, prof_qpc_to_us(prof_now_qpc() - t0), 0, "gpu", "PageTablesSubmit");
}

void gpu_page_tables_submit(ID3D12CommandQueue* queue) {
    submit_queue(queue, true);
}

void gpu_page_tables_submit_polled(ID3D12CommandQueue* queue) {
    submit_queue(queue, false);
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
                        false);
    if (ok && !out.permanent && out.buffer)
        out.buffer->Release();
    return ok;
}

void gpu_page_tables_prefer_window(u64 address, u64 size) {
    if (!g_pt.live || !size || address + size < address)
        return;
    MemRange range;
    if (!mem_query_range((const void*)address, &range) || !(range.flags & MEM_RANGE_GPU))
        return;
    // Lazily-committed virtual sections already prefer windows in translate(); no segment or page-entry
    // hint is needed.
    if ((range.flags & (MEM_RANGE_SECTION | MEM_RANGE_LAZY)) == (MEM_RANGE_SECTION | MEM_RANGE_LAZY) &&
        !(range.flags & MEM_RANGE_PLACEHOLDER))
        return;
    u64 end = address + size;
    u64 first_seg = address >> PT_SEGMENT_SHIFT;
    u64 last_seg = (end - 1) >> PT_SEGMENT_SHIFT;
    if (first_seg >= PT_MAX_SEGMENTS)
        return;
    if (last_seg >= PT_MAX_SEGMENTS)
        last_seg = PT_MAX_SEGMENTS - 1;
    // Lock-free skip when the range lies in one already-created segment (with no overlapping preceding
    // segment) and every page is already hinted or routed.
    if (first_seg == last_seg && g_pt.segments[first_seg].buffer != nullptr &&
        (first_seg == 0 || g_pt.segments[first_seg - 1].buffer == nullptr)) {
        u64 seg_base = first_seg << PT_SEGMENT_SHIFT;
        u64 hi = end < seg_base + PT_SEGMENT_SIZE ? end : seg_base + PT_SEGMENT_SIZE;
        if (hi > address) {
            const volatile u32* entries = g_pt.entries.segments[first_seg];
            u32 first = (u32)((address - seg_base) >> MEM_PAGE_SHIFT);
            u32 last = (u32)((hi - 1 - seg_base) >> MEM_PAGE_SHIFT);
            bool any_zero = false;
            for (u32 p = first; p <= last; p++) {
                if (entries[p] == 0) {
                    any_zero = true;
                    break;
                }
            }
            if (!any_zero)
                return;
        }
    }
    AcquireSRWLockExclusive(&g_pt.lock);
    u64 start_seg =
        (first_seg > 0 && g_pt.segments[first_seg - 1].buffer != nullptr) ? first_seg - 1 : first_seg;
    for (u64 seg = start_seg; seg <= last_seg; seg++) {
        u64 seg_base = seg << PT_SEGMENT_SHIFT;
        u64 seg_end = seg_base + PT_SEGMENT_SIZE;
        u64 lo = address > seg_base ? address : seg_base;
        u64 hi = end < seg_end ? end : seg_end;
        if (lo >= hi)
            continue;
        if (seg < first_seg) {
            if (!g_pt.segments[seg].buffer)
                continue;
        } else if (!g_pt.segments[seg].buffer && !create_segment((u32)seg)) {
            continue;
        }
        u32 first = (u32)((lo - seg_base) >> MEM_PAGE_SHIFT);
        u32 last = (u32)((hi - 1 - seg_base) >> MEM_PAGE_SHIFT);
        for (u32 p = first; p <= last; p++) {
            if (page_entry(&g_pt.entries, (u32)seg, p) == 0)
                page_entries_set(&g_pt.entries, (u32)seg, p, PT_ENTRY_PREFER_WINDOW);
        }
    }
    ReleaseSRWLockExclusive(&g_pt.lock);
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

// The work that may have written unit `u` and isn't done: work handed to the queues since it was taken
// (see take points). Work handed before was done when it was taken, or ran while the CPU had the page. The
// page tables' own queue doesn't count: the copy back runs after its work. Page tables lock held.
static bool unfinished_writers(const Unit* u, GpuRetirePoint* out) {
    gpu_handed_point(out);
    const GpuRetirePoint* from = nullptr;
    if (u->take && g_pt.take_serial - u->take < TAKE_POINTS)
        from = &g_pt.take_points[u->take % TAKE_POINTS];
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        bool before = from && from->generation[q] == out->generation[q] && out->after[q] <= from->after[q];
        if (q == g_pt.slot || before)
            out->after[q] = 0;
    }
    return !gpu_retire_point_reached(*out);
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

static void on_taken(const void* addr) {
    u64 va = ALIGN_DOWN((u64)addr, MEM_PAGE_SIZE);
    OnTakenProfScope taken_prof(va);
    // A device that just wrote the page gives it back with its data (the newer), see on_written.
    mem_poll_device_writes();
    AcquireSRWLockExclusive(&g_pt.lock);
    drain_pt_watch_inbox_locked();
    g_pt.counters.taken_faults++;
    u64 key = 0;
    Unit* u = tiled_unit_at(va, &key);
    // Titles read what GPU work wrote after waiting for that work (a fence), so it is mostly done. Work
    // still running that may write the page is waited for without any lock held (the page stays taken, so
    // submissions meanwhile leave the unit alone), and then once only.
    GpuRetirePoint writers;
    u32 fault_wait_ms = 0;
    if (u && (u->flags & UNIT_TAKEN) && unfinished_writers(u, &writers)) {
        ReleaseSRWLockExclusive(&g_pt.lock);
        LARGE_INTEGER t0, t1, freq;
        QueryPerformanceCounter(&t0);
        bool done = gpu_retire_point_wait(writers, TAKE_WAIT_MS);
        QueryPerformanceCounter(&t1);
        QueryPerformanceFrequency(&freq);
        if (!done)
            LOG_W_ONCE("gpu",
                       "a CPU access of a GPU-written page at 0x%llx waited %u ms for GPU work that may "
                       "write it; the page is copied back as it is",
                       va, TAKE_WAIT_MS);
        u64 wait_us = (u64)(t1.QuadPart - t0.QuadPart) * 1000000 / (u64)freq.QuadPart;
        fault_wait_ms = (u32)(wait_us / 1000);
        AcquireSRWLockExclusive(&g_pt.lock);
        g_pt.counters.waited++;
        g_pt.counters.wait_us += wait_us;
        g_pt.counters.wait_timeouts += !done;
        u = tiled_unit_at(va, &key);
    }
    if (!u || !(u->flags & UNIT_TAKEN)) {
        mem_give_pages((const void*)va, MEM_PAGE_SIZE); // not ours (any more): the access goes on
        ReleaseSRWLockExclusive(&g_pt.lock);
        return;
    }
    ReleaseSRWLockExclusive(&g_pt.lock);

    // Readback buffer use is serialized under download_lock (lock order: download_lock -> g_pt.lock).
    AcquireSRWLockExclusive(&g_pt.download_lock);
    AcquireSRWLockExclusive(&g_pt.lock);
    u = tiled_unit_at(va, &key);
    if (!u || !(u->flags & UNIT_TAKEN)) {
        mem_give_pages((const void*)va, MEM_PAGE_SIZE);
        ReleaseSRWLockExclusive(&g_pt.lock);
        ReleaseSRWLockExclusive(&g_pt.download_lock);
        return;
    }
    u32 tile = u->tile;
    u8* host = host_page(u, key, true);
    if (!begin_list(g_pt.download)) {
        LOG_E("gpu", "a GPU-written page at 0x%llx can't be copied back; the CPU reads it as it was", va);
        u16 give_mask = u->taken_4k ? u->taken_4k : 0xFFFFu;
        u->flags &= ~UNIT_TAKEN;
        u->taken_4k = 0;
        drop_snapshot(u);
        list_unit(u, key);
        give_subpages(va, give_mask);
        ReleaseSRWLockExclusive(&g_pt.lock);
        ReleaseSRWLockExclusive(&g_pt.download_lock);
        return;
    }
    if (host)
        memcpy(s_download_before, host, GPU_TILE_SIZE);
    u64 src = 0;
    ID3D12Resource* pool = pool_tile(tile, &src);
    g_pt.download.list->CopyBufferRegion(g_pt.readback, 0, pool, src, GPU_TILE_SIZE);
    g_pt.download.list->Close();
    ID3D12CommandList* lists[] = {g_pt.download.list};
    u64 sub = gpu_queue_execute(g_pt.queue, g_pt.slot, 1, lists);
    g_pt.download.submission = sub;
    // Waited for under the lock: a submission meanwhile would find the unit still taken and leave it alone
    // (no take point), then the page would go back to the CPU without that work's writes.
    gpu_queue_wait(g_pt.slot, sub);
    u = unit_of(key);
    u16 give_mask = 0xFFFFu;
    if (u && u->tile == tile && (u->flags & UNIT_TAKEN)) {
        u16 taken_mask = u->taken_4k ? u->taken_4k : 0xFFFFu;
        give_mask = taken_mask;
        u8* cur_host = host ? host_page(u, key, false) : nullptr;
        if (cur_host) {
            merge_copied_back((volatile LONG*)cur_host, s_download_before, (const u32*)g_pt.readback_mapped,
                              taken_mask);
            if (u32* snapshot = unit_snapshot(u))
                memcpy(snapshot, g_pt.readback_mapped, GPU_TILE_SIZE);
        } else {
            drop_snapshot(u);
        }
        u->flags &= ~UNIT_TAKEN;
        u->taken_4k = 0;
        list_unit(u, key); // taken again at the next submission
        u32 dl_route = (u->flags & UNIT_ROUTE_MASK) >> UNIT_ROUTE_SHIFT;
        g_pt.counters.downloads++;
        g_pt.counters.downloads_by_route[dl_route]++;
        hot_note(g_pt.hot_dl, va, key, dl_route, fault_wait_ms);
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
    page_entries_set(&g_pt.entries, index, page, PT_ENTRY_STALE | PT_ENTRY_WRITABLE);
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
    D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_COPY};
    if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g_pt.queue)))) {
        LOG_E("gpu", "cannot create the page table queue");
        return;
    }
    gpu_set_name(g_pt.queue, "page tables");
    g_pt.slot = gpu_queue_register(g_pt.queue);
    g_pt.fence = gpu_queue_fence(g_pt.slot);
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
        FAILED(g_pt.readback->Map(0, nullptr, (void**)&g_pt.readback_mapped))) {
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
    if (!g_pt.frames || !g_pt.tile_owner ||
        !page_entries_init(&g_pt.entries, GPU_TILE_MAX_HEAPS * GPU_TILE_HEAP_TILES))
        FATAL("out of memory for GPU page tables");
    for (u32 i = 0; i < g_pt.frame_count; i++)
        g_pt.frames[i].tile = GPU_NO_TILE;
    mem_add_mapping_listener(on_mapping_changed);
    mem_add_write_listener(on_written, WATCH_CLIENT);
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
    out->downloads = g_pt.counters.downloads;
    out->returned = g_pt.returned;
    // Tiles of units nothing maps: returns in flight, and memory only the GPU reaches between mappings.
    // Walks the pool, which reports can afford.
    for (u32 t = 0; g_pt.tile_owner && t < g_pt.entries.tiles; t++)
        if (g_pt.tile_owner[t] && !page_entries_refs(&g_pt.entries, t))
            out->unmapped += GPU_TILE_SIZE;
    ReleaseSRWLockShared(&g_pt.lock);
}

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
