#include "hle/d3d12/texture_sync.h"
#include "gpu/pix_events.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/memory.h"
#include "gpu/console_layout.h"
#include "gpu/formats.h"
#include "gpu/gpu.h"
#include "gpu/gpu_window.h"
#include "gpu/list_pool.h"
#include "gpu/texture_untile.h"
#include "gpu/tile_pool.h"
#include "hle/d3d12/placed_targets.h"
#include "hle/d3d12/sync_span_index.h"
#include "hle/d3d12/texture_source_plan.h"

struct TextureTiles;
struct LinearPlan;
struct AddrTemplateEntry;

#define LINEAR_MIN_STRIP_SHIFT MEM_PAGE_SHIFT // 64 KiB (1 physical frame -> single-page watch fast path)
#define LINEAR_MAX_STRIP_SHIFT 19u            // 512 KiB (up to 32 MiB across 64 strips)
#define LINEAR_MAX_STRIPS      64u
#define TEX_STRIP_WATCH_CLIENT 0x54535452u // "TSTR"

struct SyncEntry {
    u64 start;
    u64 end;
    ConsoleResource* resource; // registered while alive (texture_sync_remove before destruction)
    bool dirty;
    bool linear; // laid out for CPU writes: copied by the GPU where the layout allows
    // How its subresources are laid out, for detiling (made at the first upload; plan order).
    ConsoleSubresourceAddressing* addressing;
    SubresourceExtent* extents; // cached console_subresource_extent() per subresource
    AddrTemplateEntry* addr_entry; // non-owning pointer into g_addr_cache (nullptr when addressing_owned)
    LinearPlan* lin_plan;          // lazily built layout + window cache for linear textures (owned)
    bool addressing_owned;      // true if addressing/extents were malloc'd per entry rather than cached
    TextureTiles* tiles; // reserved desktop textures: their tiles (made at the first upload)
    bool loaded;         // a load from title memory was recorded (zeros included)
    u8 last_mark_reason;
    u8 strip_count;       // > 0: watched in (1 << strip_shift)-byte strips under TEX_STRIP_WATCH_CLIENT
    u8 strip_shift;       // power-of-two strip size shift when strip_count > 0
    u8 full_strip_streak; // consecutive uploads dirtying >= 90% of strips (demotes to whole watch at 4)
    u64 dirty_strips;     // bitmask of dirty strips (~0ull = full texture)
    u64 dirty_subs;       // bitmask of dirty subresources for loaded non-linear textures (~0ull = all)
    SyncEntry* pool_next; // freelist link when pooled
    u32 no_direct_win_gen;    // gpu_window_generation() when no_direct_fail == 8 was cached
    u32 tiles_view_first_mip; // cached view_first_mip at last clean update_tiles()
    u32 tiled_idx;            // index in g_sync.tiled_entries, or 0xFFFFFFFFu if absent
    u32 dirty_gen;            // bumped on every mark_entry_dirty_locked (pending compaction validates it)
    u8 no_direct_fail;        // 7 (scattered frames) or 8 (closed physical chunk), else 0 (cleared on MAP)
    bool all_mapped_valid;    // [start, end) verified all-mapped since last overlapping TEX_MARK_MAP
    bool tiles_dirty;         // true when reserved tile mappings need re-checking in update_tiles()
    bool tiles_all_mapped;    // true when last clean update_tiles() ran with all_mapped == true
    bool tiles_any_mapped;    // cached return value of last clean update_tiles()
    bool dormant_dirty;       // placed_view parked with view_slot_refs == 0; wake-up queues full upload
    bool map_pending;         // a TEX_MARK_MAP arrived whose tile unmapping no submit has processed yet
    bool wake_urgent;         // resurrected from dormant: full upload must not wait behind the budget
    bool wake_new;            // transient in-drain marker: newly woken this drain (partition key)
};

struct StripEntryRef {
    u64 start;
    u64 end;
    ConsoleResource* resource;
};

#define HOT_TEX_BUCKETS  64
#define HOT_MARK_BUCKETS 32
#define SYNC_REPORT_MS   10000

struct SyncStats {
    u64 mark_attempts[TEX_MARK_REASON_COUNT];
    u64 marks_new[TEX_MARK_REASON_COUNT];
    u64 uploads_by_reason[TEX_MARK_REASON_COUNT];
    u64 batches;
    u64 batches_cap64;
    u64 detiled_loads;
    u64 linear_copied;
    u64 reserved_loads;
    u64 subresources;
    u64 staged_bytes;
    u64 direct_bytes;
    u64 direct_pt_loads;
    u64 direct_win_loads;
    u64 served_win_bytes; // window-only spans: bytes read from each run's extent (all runs are windows)
    u64 mixed_groups;     // detiled groups read from several backings at once (see MixedGroup)
    u64 mixed_pt_bytes;   // mixed spans: bytes read from page-table runs
    u64 mixed_win_bytes;  // mixed spans: bytes read from window runs
    u64 placed_skipped;
    u64 recycle_reject_pending;
    u64 recycle_reject_compact;
    u64 tiles_lost;
    u64 dormant_parked;
    u64 dormant_woken;
};

struct HotTex {
    u64 start;
    u64 size;
    u64 staged_bytes;
    u32 count;
    u32 width;
    u32 height;
    u16 mips;
    u16 first_mip;
    u32 view_first_mip;
    u8 reserved;
    u8 linear;
    u8 reason;
    u8 dir_fail; // plan_copy_from_title_memory failure reason: 1=dim 2=fmt 3=lay 4=win 5=aln 6=tex
};

struct HotMark {
    u64 region;
    u64 sample_addr;
    u64 max_size;
    u32 calls;
    u32 marked;
    u8 reason;
};

struct TextureTiles;
struct RemovedTexture {
    ID3D12Resource* texture;
    TextureTiles* tiles;
    bool recycle;
};

// Tiles of a group whose title memory went away, unmapped once the work counted before that finished
// (see defer_unmap).
struct PendingUnmap {
    ID3D12Resource* texture; // a reference of its own
    D3D12_TILED_RESOURCE_COORDINATE at;
    u32 count;
    u32 first; // its tiles in g_sync.pending_tiles
    GpuRetirePoint point;
    bool cancelled; // the group was mapped again first: the new mapping replaced these tiles
    bool issued;    // unmapped on the tile queue: goes once that is counted
};

#define TEX_SYNC_STATE_FULL_DIRTY 1L
#define TEX_SYNC_STATE_LOADED     2L
#define TEX_SYNC_STATE_DORMANT    4L
#define TEX_SYNC_STATE_DIRTY      8L // in part or whole

#define FILL_PASSES 64 // upload passes whose submissions are known

template <typename T> struct SyncInbox {
    SRWLOCK lock; // leaf lock; strictly ordered after g_sync.lock when both are held
    T* items;
    u32 count;
    u32 capacity;
    volatile long pending;
    T* drain_buf; // owned exclusively by g_sync.lock
    u32 drain_cap;

    bool push(const T& item) {
        AcquireSRWLockExclusive(&lock);
        if (count == capacity) {
            u32 cap = capacity ? capacity * 2 : 256;
            T* grown = (T*)realloc(items, (usize)cap * sizeof(T));
            if (!grown) {
                ReleaseSRWLockExclusive(&lock);
                return false;
            }
            items = grown;
            capacity = cap;
        }
        items[count++] = item;
        InterlockedExchange(&pending, 1);
        ReleaseSRWLockExclusive(&lock);
        return true;
    }

    u32 drain_locked(T** out) {
        *out = nullptr;
        if (!pending)
            return 0;
        u32 n = 0;
        AcquireSRWLockExclusive(&lock);
        if (count) {
            T* batch = items;
            n = count;
            u32 cap = capacity;
            items = drain_buf;
            capacity = drain_cap;
            count = 0;
            drain_buf = batch;
            drain_cap = cap;
            *out = batch;
        }
        InterlockedExchange(&pending, 0);
        ReleaseSRWLockExclusive(&lock);
        return n;
    }
};

struct AddInboxItem {
    ConsoleResource* resource;
    u64 start;
    u64 end;
    bool linear;
};

struct WatchInboxItem {
    u64 base;
    u64 size;
};

struct MarkResInboxItem {
    ConsoleResource* resource;
    TextureMarkReason reason;
    bool only_if_gpu_written;
    bool wake; // texture_sync_wake_resource resurrection (vs an ordinary resource mark)
};

static SyncInbox<AddInboxItem> g_add_inbox = {SRWLOCK_INIT};
static SyncInbox<WatchInboxItem> g_watch_inbox = {SRWLOCK_INIT};
static SyncInbox<WatchInboxItem> g_strip_watch_inbox = {SRWLOCK_INIT};
static SyncInbox<MarkResInboxItem> g_mark_res_inbox = {SRWLOCK_INIT};

static volatile LONG64 g_sync_wake_gen; // bumped only by successful wake pushes (real resurrections)
struct HostWrittenEntry {
    u64 start;
    u64 end;
    ConsoleResource* resource;
    bool superseded;
};

static struct {
    HostWrittenEntry* entries; // sorted by start; newest first at equal start
    u32 count;
    u32 capacity;
    SRWLOCK lock; // leaf lock; always acquired after g_sync.lock when both are held
} g_host_written = {nullptr, 0, 0, SRWLOCK_INIT};

static u32 host_written_lower_bound_locked(u64 start) {
    u32 lo = 0, hi = g_host_written.count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (g_host_written.entries[mid].start < start)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static void host_written_add_locked(u64 start, u64 end, ConsoleResource* r) {
    AcquireSRWLockExclusive(&g_host_written.lock);
    if (g_host_written.count == g_host_written.capacity) {
        u32 cap = g_host_written.capacity ? g_host_written.capacity * 2 : 64;
        HostWrittenEntry* grown =
            (HostWrittenEntry*)realloc(g_host_written.entries, cap * sizeof(HostWrittenEntry));
        if (!grown)
            FATAL("out of memory tracking host-written textures");
        g_host_written.entries = grown;
        g_host_written.capacity = cap;
    }
    u32 at = host_written_lower_bound_locked(start);
    memmove(&g_host_written.entries[at + 1], &g_host_written.entries[at],
            (g_host_written.count - at) * sizeof(HostWrittenEntry));
    g_host_written.entries[at] = {start, end, r, false};
    g_host_written.count++;
    ReleaseSRWLockExclusive(&g_host_written.lock);
}

static void host_written_remove_locked(ConsoleResource* r) {
    AcquireSRWLockExclusive(&g_host_written.lock);
    for (u32 i = host_written_lower_bound_locked(r->gpu_address);
         i < g_host_written.count && g_host_written.entries[i].start == r->gpu_address; i++) {
        if (g_host_written.entries[i].resource == r) {
            memmove(&g_host_written.entries[i], &g_host_written.entries[i + 1],
                    (g_host_written.count - i - 1) * sizeof(HostWrittenEntry));
            g_host_written.count--;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_host_written.lock);
}

static void host_written_supersede_locked(u64 start, u64 end) {
    AcquireSRWLockExclusive(&g_host_written.lock);
    for (u32 i = host_written_lower_bound_locked(end); i > 0; i--) {
        HostWrittenEntry& e = g_host_written.entries[i - 1];
        if (e.end <= start) {
            if (start - e.start > GiB(4))
                break;
            continue;
        }
        e.superseded = true;
    }
    ReleaseSRWLockExclusive(&g_host_written.lock);
}

#define SYNC_ENTRY_CHUNK 1024u

// Lossless live tile compaction (see compact_draining_tiles_locked): a batch selected on one
// texture_sync_submit runs its copy later, once the handed point taken at selection is reached.
#define COMPACT_MAX_TEXTURES 16u
#define COMPACT_MAX_TILES    128u // pacing budget per batch on the 32 ms cadence
#define COMPACT_BUF_TILES    256u // storage: a single group may exceed the pacing budget alone (== TILE_BATCH)
#define COMPACT_CHECK_MS     250ull
#define COMPACT_PACE_MS      32ull

struct CompactMovedGroup {
    u32 group_idx; // index into the texture's groups (validation re-reads the live group)
    D3D12_TILED_RESOURCE_COORDINATE at;
    u32 count;
    u32 tile_offset; // its new (and snapshot old) tiles in compact_new_tiles/compact_old_tiles
};

struct CompactedTex {
    SyncEntry* entry;
    ConsoleResource* resource;
    ID3D12Resource* tex; // AddRef'd until the remap (or an abort) retires it
    ID3D12Resource* tmp; // reserved clone holding the copies, retired after the remap/abort unmap
    TextureTiles* tiles;
    u32 dirty_gen; // entry's at selection: any mark since aborts the batch instead of copying stale tiles
    u32 first_group;
    u32 group_count;
};

static struct {
    SRWLOCK lock;
    volatile u64 passes;                    // upload passes submitted to the tile queue
    volatile u64 pass_numbers[FILL_PASSES]; // the submission each of the last ones was done with
    SyncSpanIndex span_index; // 2-level sorted block index of live SyncEntry* spans (under lock)
    SyncEntry** pool_chunks;  // stable chunked storage so SyncEntry* pointers never move (under lock)
    u32 pool_chunk_count;
    u32 pool_chunk_cap;
    u32 pool_next_in_chunk;
    SyncEntry* free_entry_head;
    ConsoleResource** dirty_list; // dirty entries in mark order (under lock); count matches dirty
    u32 dirty_list_count;
    u32 dirty_list_capacity;
    u32 dirty_linear; // dirty entries with e.linear (under lock)
    u32 dirty_urgent; // dirty entries with e.resource->host_written (under lock)
    u32 wake_urgent;  // dirty entries resurrected from dormant (under lock)
    volatile long dirty; // entries marked and not uploaded yet
    volatile LONG64 placed_skipped_fast; // lock-free placed-texture skips folded into stats.placed_skipped
    // Removed textures whose tiles are still mapped (with a reference to each texture): the next
    // texture_sync_record unmaps them on the tile queue, and they go after that submission.
    RemovedTexture* removed;
    volatile long removed_count;
    u32 removed_capacity;
    // The tile queue (gpu_tile_queue), where reserved textures' tile mappings change: title queues wait
    // for its submissions (gpu_queue_follow_tiles), so uploads and uses on any queue see the mappings.
    // Without it, textures are whole (texture_sync_tiles).
    ID3D12CommandQueue* tile_queue;
    u32 tile_slot;
    bool tiles_changed; // mapping changes made on it and not counted yet (submit_tile_changes)
    // Unmappings waiting for earlier work (defer_unmap), with their tiles. The tile queue never waits for
    // other queues: every title queue follows it, so one slow queue would hold up all the others.
    PendingUnmap* pending;
    volatile long pending_count;
    u32 pending_capacity;
    u32* pending_tiles;
    u32 pending_tiles_count;
    u32 pending_tiles_capacity;
    // Tiles the changes unmapped: back to the pool once they are counted.
    u32* freed;
    u32 freed_count;
    u32 freed_capacity;
    // Textures GPU copies wrote (texture_sync_host_written): those of the title's with an entry here, alive;
    // and counts for the report (report_refused).
    volatile long host_written_live;
    volatile long host_written_total; // flagged so far, views of placed memory included
    volatile long refused;            // marks of such textures refused (refills of what the copy wrote)
    volatile long refused_cpu;        // of those, CPU writes after the copy (write watches ending)
    volatile long zero_filled;        // never filled from memory: loaded with zeros before the copy
    SyncStats stats;                  // under g_sync.lock
    SyncStats stats_reported;         // under g_sync.lock
    HotTex hot_up[HOT_TEX_BUCKETS];   // under g_sync.lock
    HotMark hot_mark[HOT_MARK_BUCKETS]; // under g_sync.lock
    u64 stats_report_ms;              // under g_sync.lock
    StripEntryRef*
        strip_entries; // sorted by start; subset of entries with strip_count > 0 (under g_sync.lock)
    u32 strip_entry_count;
    u32 strip_entry_capacity;
    u64 max_strip_span;
    volatile long map_epoch; // incremented on every title mapping change (0 = uninitialized / invalid)
    // Dense list of live reserved entries (e->tiles != nullptr) and state for lossless tile compaction.
    // tiled_count and the compact timings are read lock-free (texture_sync_pending, the submit fast
    // path): volatile, like dirty/removed_count above; written only under the lock.
    SyncEntry** tiled_entries;
    GpuTileHeapMask* tiled_heap_masks; // parallel to tiled_entries: bit per heap holding mapped tiles
    volatile long tiled_count;
    u32 tiled_capacity;
    u32 compact_cursor;
    volatile LONG64 compact_last_ms;
    volatile LONG64 compact_pace_ms;
    volatile LONG64 compact_check_ms;
    volatile LONG compact_pending_active; // 1 while a selected batch awaits its point (under lock)
    volatile LONG compact_pending_invalid; // a batch entry was removed since selection (see below)
    GpuRetirePoint compact_point;         // handed point at selection; immutable while active
    CompactedTex compact_batch[COMPACT_MAX_TEXTURES];
    CompactMovedGroup compact_groups[COMPACT_BUF_TILES];
    u32 compact_new_tiles[COMPACT_BUF_TILES];
    u32 compact_old_tiles[COMPACT_BUF_TILES]; // snapshot at selection (validate + free after the remap)
    u32 compact_batch_n;
    u32 compact_new_tiles_n;
    ID3D12GraphicsCommandList8* compact_pending_list; // recorded and closed, submitted at execution
    u32 compact_pending_entry;
    GpuListPool compact_lists;
} g_sync = {SRWLOCK_INIT};

// The mapping epoch as now: caches keyed on it are valid while it hasn't moved.
static inline u32 map_epoch_now() {
    return (u32) * (const volatile long*)&g_sync.map_epoch;
}

static MemWatchTakeOp* s_watch_ops; // under g_sync.lock
static u32 s_watch_ops_cap;
static MemWatchTakeOp* s_strip_watch_ops; // under g_sync.lock
static u32 s_strip_watch_ops_cap;

static ConsoleTextureDesc layout_desc(const D3D12_RESOURCE_DESC1& d);

// Textures traced (SLUDGE_TRACE_TEXTURES=<width>x<height>), or width 0.
static struct {
    u64 width;
    u32 height;
    char dump_dir[260];
    volatile long dumps;
} g_trace;

bool texture_sync_traced(const D3D12_RESOURCE_DESC1& desc) {
    return g_trace.width && desc.Width == g_trace.width && desc.Height == g_trace.height;
}

// Titles map the pages of a texture as they stream its data in; the GPU reads the mapped ones. These
// walk [start, end) in pieces of one page at most, each mapped or not.
static u64 piece_end(u64 at, u64 end) {
    u64 next = ALIGN_DOWN(at, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
    return next < end ? next : end;
}

// Mapped bytes of [start, end) (diagnostics).
static u64 mapped_bytes(u64 start, u64 end) {
    u64 mapped = 0;
    for (u64 at = start; at < end; at = piece_end(at, end))
        if (mem_is_mapped((const void*)at, piece_end(at, end) - at))
            mapped += piece_end(at, end) - at;
    return mapped;
}

// Mapped bytes and those of them that aren't zero: tells "no data yet" from "data the upload loses".
static void trace_contents(const char* what, const SyncEntry& e) {
    u64 nonzero = 0;
    for (u64 at = e.start; at < e.end; at = piece_end(at, e.end)) {
        u64 n = piece_end(at, e.end) - at;
        if (!mem_is_mapped((const void*)at, n))
            continue;
        mem_prepare((const void*)at, n);
        for (u64 i = 0; i < n; i++)
            nonzero += ((const u8*)at)[i] != 0;
    }
    LOG_I("d3d12", "texture trace: %s %p at 0x%llx-0x%llx: %llu of %llu bytes mapped, %llu non-zero", what,
          (void*)e.resource, e.start, e.end, mapped_bytes(e.start, e.end), e.end - e.start, nonzero);
    char unmapped[512];
    u32 used = 0;
    unmapped[0] = 0;
    for (u64 at = e.start; at < e.end && used < sizeof(unmapped) - 32; at = piece_end(at, e.end))
        if (!mem_is_mapped((const void*)at, piece_end(at, e.end) - at))
            used += (u32)snprintf(unmapped + used, sizeof(unmapped) - used, " +0x%llx", at - e.start);
    if (used)
        LOG_I("d3d12", "texture trace: %p unmapped pieces at%s", (void*)e.resource, unmapped);
    if (g_trace.dump_dir[0] && InterlockedIncrement(&g_trace.dumps) <= 64) {
        u64 size = e.end - e.start;
        u8* copy = (u8*)malloc(size);
        if (copy) {
            mem_copy_mapped(copy, (const void*)e.start, size, true);
            char path[400];
            snprintf(path, sizeof(path), "%s/tex_%llx_%03ld.bin", g_trace.dump_dir, e.start, g_trace.dumps);
            FILE* f = fopen(path, "wb");
            if (f) {
                fwrite(copy, 1, size, f);
                fclose(f);
            }
            free(copy);
        }
    }
}

// Detiled data per submission, and title memory staged for it apart (see Load): the rest waits for the
// next one (a texture larger than this goes alone).
#define UPLOAD_BUDGET MiB(32)

bool texture_sync_tracks(const D3D12_RESOURCE_DESC1& desc) {
    const D3D12_RESOURCE_FLAGS written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                         D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && !(desc.Flags & written) &&
           desc.SampleDesc.Count <= 1;
}

// Console layouts store a swizzle mode, one of them linear. A layout left to the runtime is the mode it picks
// (1D textures are linear), as their placement descriptions report it.
static bool linear_layout(const D3D12_RESOURCE_DESC1& desc) {
    u32 layout = console_placement_layout(layout_desc(desc));
    return layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR || console_layout_linear(layout);
}

bool texture_sync_tiles(const D3D12_RESOURCE_DESC1& desc) {
    return g_sync.tile_queue && texture_sync_tracks(desc) && !linear_layout(desc);
}

// The desktop texture's mips: the console texture's from ConsoleResource::first_mip on.
static u32 desktop_mips(const ConsoleResource* r) {
    return (r->desc.MipLevels ? r->desc.MipLevels : 1u) - r->first_mip;
}

// Where a texture's contents end in title memory: its whole layout, or for one holding mips from a
// first one on (see ConsoleResource::first_mip), where those end (console layouts put small mips first).
static u64 contents_end(const ConsoleResource* r, u64 size) {
    if (!r->first_mip)
        return r->gpu_address + size;
    ConsoleTextureLayout layout;
    if (!console_texture_layout(layout_desc(r->desc), &layout) || layout.plane_count != 1)
        return r->gpu_address + size;
    const ConsolePlaneLayout& p = layout.planes[0];
    u32 slices = r->desc.DepthOrArraySize ? r->desc.DepthOrArraySize : 1u;
    u64 end = 0;
    for (u32 s = 0; s < slices; s++) {
        for (u32 m = r->first_mip; m < layout.mip_levels; m++) {
            u64 at = console_subresource_start(p, m, s) + p.mips[m].size;
            end = at > end ? at : end;
        }
    }
    return r->gpu_address + end;
}

static SyncEntry* alloc_sync_entry_locked() {
    if (SyncEntry* e = g_sync.free_entry_head) {
        g_sync.free_entry_head = e->pool_next;
        e->pool_next = nullptr;
        return e;
    }
    if (g_sync.pool_chunk_count == 0 || g_sync.pool_next_in_chunk == SYNC_ENTRY_CHUNK) {
        if (g_sync.pool_chunk_count == g_sync.pool_chunk_cap) {
            u32 cap = g_sync.pool_chunk_cap ? g_sync.pool_chunk_cap * 2 : 16;
            SyncEntry** grown = (SyncEntry**)realloc(g_sync.pool_chunks, (usize)cap * sizeof(SyncEntry*));
            if (!grown)
                return nullptr;
            g_sync.pool_chunks = grown;
            g_sync.pool_chunk_cap = cap;
        }
        SyncEntry* chunk = (SyncEntry*)malloc(SYNC_ENTRY_CHUNK * sizeof(SyncEntry));
        if (!chunk)
            return nullptr;
        g_sync.pool_chunks[g_sync.pool_chunk_count++] = chunk;
        g_sync.pool_next_in_chunk = 0;
    }
    return &g_sync.pool_chunks[g_sync.pool_chunk_count - 1][g_sync.pool_next_in_chunk++];
}

static void free_sync_entry_locked(SyncEntry* e) {
    if (!e)
        return;
    e->pool_next = g_sync.free_entry_head;
    g_sync.free_entry_head = e;
}

static SyncEntry* find_entry_locked(ConsoleResource* r) {
    return r ? r->sync_entry : nullptr;
}

static void tiled_entries_add_locked(SyncEntry* e) {
    if (!e || e->tiled_idx != 0xFFFFFFFFu)
        return;
    if ((u32)g_sync.tiled_count == g_sync.tiled_capacity) {
        u32 cap = g_sync.tiled_capacity ? g_sync.tiled_capacity * 2 : 512;
        SyncEntry** grown_entries = (SyncEntry**)malloc((usize)cap * sizeof(SyncEntry*));
        GpuTileHeapMask* grown_masks = (GpuTileHeapMask*)malloc((usize)cap * sizeof(GpuTileHeapMask));
        if (!grown_entries || !grown_masks) {
            free(grown_entries);
            free(grown_masks);
            // Rendering is unaffected (the entry just never compacts), but say so once: silently
            // skipping it here left a texture that no compaction diagnostic could ever explain.
            LOG_E_ONCE("d3d12", "out of memory tracking a reserved texture for tile compaction; it won't compact");
            return;
        }
        if (g_sync.tiled_count) {
            memcpy(grown_entries, g_sync.tiled_entries, (usize)g_sync.tiled_count * sizeof(SyncEntry*));
            memcpy(grown_masks, g_sync.tiled_heap_masks, (usize)g_sync.tiled_count * sizeof(GpuTileHeapMask));
        }
        free(g_sync.tiled_entries);
        free(g_sync.tiled_heap_masks);
        g_sync.tiled_entries = grown_entries;
        g_sync.tiled_heap_masks = grown_masks;
        g_sync.tiled_capacity = cap;
    }
    u32 idx = (u32)g_sync.tiled_count;
    e->tiled_idx = idx;
    g_sync.tiled_entries[idx] = e;
    gpu_tile_heap_mask_clear(&g_sync.tiled_heap_masks[idx]);
    g_sync.tiled_count = (long)(idx + 1);
}

static void tiled_entries_remove_locked(SyncEntry* e) {
    if (!e || e->tiled_idx == 0xFFFFFFFFu)
        return;
    u32 idx = e->tiled_idx;
    g_sync.tiled_count = g_sync.tiled_count - 1;
    u32 last = (u32)g_sync.tiled_count;
    if (idx != last) {
        SyncEntry* moved = g_sync.tiled_entries[last];
        g_sync.tiled_entries[idx] = moved;
        g_sync.tiled_heap_masks[idx] = g_sync.tiled_heap_masks[last];
        moved->tiled_idx = idx;
    }
    e->tiled_idx = 0xFFFFFFFFu;
}

static void dirty_list_push(ConsoleResource* r) {
    if (g_sync.dirty_list_count == g_sync.dirty_list_capacity) {
        u32 cap = g_sync.dirty_list_capacity ? g_sync.dirty_list_capacity * 2 : 64;
        ConsoleResource** grown = (ConsoleResource**)realloc(g_sync.dirty_list, cap * sizeof(ConsoleResource*));
        if (!grown)
            FATAL("out of memory tracking dirty textures");
        g_sync.dirty_list = grown;
        g_sync.dirty_list_capacity = cap;
    }
    g_sync.dirty_list[g_sync.dirty_list_count++] = r;
}

// Front insertion for woken entries: they are first consumers of the per-submit caps that the
// urgent budget bypass cannot exceed (MAX_UPLOADS, sources). Same growth as dirty_list_push.
static void dirty_list_push_front(ConsoleResource* r) {
    if (g_sync.dirty_list_count == g_sync.dirty_list_capacity) {
        u32 cap = g_sync.dirty_list_capacity ? g_sync.dirty_list_capacity * 2 : 64;
        ConsoleResource** grown = (ConsoleResource**)realloc(g_sync.dirty_list, cap * sizeof(ConsoleResource*));
        if (!grown)
            FATAL("out of memory tracking dirty textures");
        g_sync.dirty_list = grown;
        g_sync.dirty_list_capacity = cap;
    }
    memmove(&g_sync.dirty_list[1], &g_sync.dirty_list[0],
            (usize)g_sync.dirty_list_count * sizeof(ConsoleResource*));
    g_sync.dirty_list[0] = r;
    g_sync.dirty_list_count++;
}

static const char* mark_reason_name(u8 r) {
    static const char* const k_names[TEX_MARK_REASON_COUNT] = {"oth", "add", "map", "dev",
                                                               "wat", "plc", "mip", "cpu"};
    return r < TEX_MARK_REASON_COUNT ? k_names[r] : "?";
}

static void note_hot_up_locked(const SyncEntry& e, u64 staged_bytes = 0, u8 dir_fail = 0) {
    if (!prof_enabled())
        return;
    u32 empty = HOT_TEX_BUCKETS;
    for (u32 i = 0; i < HOT_TEX_BUCKETS; i++) {
        if (g_sync.hot_up[i].count) {
            if (g_sync.hot_up[i].start == e.start) {
                g_sync.hot_up[i].count++;
                g_sync.hot_up[i].staged_bytes += staged_bytes;
                g_sync.hot_up[i].reason = e.last_mark_reason;
                g_sync.hot_up[i].view_first_mip = e.resource->view_first_mip;
                if (dir_fail)
                    g_sync.hot_up[i].dir_fail = dir_fail;
                return;
            }
        } else if (empty == HOT_TEX_BUCKETS) {
            empty = i;
        }
    }
    if (empty < HOT_TEX_BUCKETS) {
        const D3D12_RESOURCE_DESC1& d = e.resource->desc;
        g_sync.hot_up[empty] = {e.start,
                                e.end - e.start,
                                staged_bytes,
                                1,
                                (u32)d.Width,
                                d.Height,
                                d.MipLevels,
                                (u16)e.resource->first_mip,
                                e.resource->view_first_mip,
                                (u8)(e.resource->reserved ? 1 : 0),
                                (u8)(e.linear ? 1 : 0),
                                e.last_mark_reason,
                                dir_fail};
    }
}

static void note_hot_mark_locked(u64 address, u64 size, u8 reason, u32 newly_marked) {
    if (!prof_enabled())
        return;
    u64 reg = address & ~0xFFFFFull;
    u32 empty = HOT_MARK_BUCKETS;
    for (u32 i = 0; i < HOT_MARK_BUCKETS; i++) {
        if (g_sync.hot_mark[i].calls) {
            if (g_sync.hot_mark[i].region == reg && g_sync.hot_mark[i].reason == reason) {
                g_sync.hot_mark[i].calls++;
                g_sync.hot_mark[i].marked += newly_marked;
                if (size > g_sync.hot_mark[i].max_size)
                    g_sync.hot_mark[i].max_size = size;
                return;
            }
        } else if (empty == HOT_MARK_BUCKETS) {
            empty = i;
        }
    }
    if (empty < HOT_MARK_BUCKETS)
        g_sync.hot_mark[empty] = {reg, address, size, 1, newly_marked, reason};
}

struct SyncReportSnapshot {
    SyncStats now;
    SyncStats then;
    HotTex hot_up[HOT_TEX_BUCKETS];
    HotMark hot_mark[HOT_MARK_BUCKETS];
    u64 ms;
};

static bool snapshot_sync_stats_locked(SyncReportSnapshot* out) {
    if (!prof_enabled()) // a profiling report
        return false;
    u64 now_ms = GetTickCount64();
    if (!g_sync.stats_report_ms) {
        g_sync.stats_report_ms = now_ms;
        return false;
    }
    if (now_ms - g_sync.stats_report_ms < SYNC_REPORT_MS)
        return false;
    LONG64 fast_skip = InterlockedExchange64(&g_sync.placed_skipped_fast, 0);
    if (fast_skip)
        g_sync.stats.placed_skipped += (u64)fast_skip;
    out->ms = now_ms - g_sync.stats_report_ms;
    out->now = g_sync.stats;
    out->then = g_sync.stats_reported;
    memcpy(out->hot_up, g_sync.hot_up, sizeof(out->hot_up));
    memcpy(out->hot_mark, g_sync.hot_mark, sizeof(out->hot_mark));
    g_sync.stats_reported = g_sync.stats;
    g_sync.stats_report_ms = now_ms;
    memset(g_sync.hot_up, 0, sizeof(g_sync.hot_up));
    memset(g_sync.hot_mark, 0, sizeof(g_sync.hot_mark));
    return memcmp(&out->now, &out->then, sizeof(SyncStats)) != 0;
}

static void log_sync_stats(const SyncReportSnapshot& s) {
    const SyncStats& a = s.now;
    const SyncStats& b = s.then;
    u64 d_batches = a.batches - b.batches;
    u64 d_cap64 = a.batches_cap64 - b.batches_cap64;
    u64 d_loads = a.detiled_loads - b.detiled_loads;
    u64 d_lin = a.linear_copied - b.linear_copied;
    u64 d_res = a.reserved_loads - b.reserved_loads;
    u64 d_subs = a.subresources - b.subresources;
    u64 d_staged = (a.staged_bytes - b.staged_bytes) >> 20;
    u64 d_direct = (a.direct_bytes - b.direct_bytes) >> 20;
    u64 d_dir_pt = a.direct_pt_loads - b.direct_pt_loads;
    u64 d_dir_win = a.direct_win_loads - b.direct_win_loads;
    u64 d_served_win = a.served_win_bytes - b.served_win_bytes;
    u64 d_mix_groups = a.mixed_groups - b.mixed_groups;
    u64 d_mix_pt = a.mixed_pt_bytes - b.mixed_pt_bytes;
    u64 d_mix_win = a.mixed_win_bytes - b.mixed_win_bytes;
    u64 d_plc_skip = a.placed_skipped - b.placed_skipped;
    u64 d_rec_pend = a.recycle_reject_pending - b.recycle_reject_pending;
    u64 d_rec_comp = a.recycle_reject_compact - b.recycle_reject_compact;
    u64 d_tiles_lost = a.tiles_lost - b.tiles_lost;
    u64 d_dorm_park = a.dormant_parked - b.dormant_parked;
    u64 d_dorm_wake = a.dormant_woken - b.dormant_woken;
    LOG_I("d3d12",
          "texture sync, last %.0f s: batches=%llu (cap=%llu), loads=%llu (res=%llu lin=%llu subs=%llu), "
          "staged=%llu MiB direct=%llu MiB (dir_pt=%llu dir_win=%llu window_only_span=%llu B), "
          "mixed_detile_groups=%llu mixed_spans(pt=%llu B win=%llu B), "
          "plc_skip=%llu pool_rej(pend/comp)=%llu/%llu "
          "tiles_lost=%llu dorm=%llu/%llu; "
          "marks_new(add/map/dev/wat/plc/mip/cpu=%llu/%llu/%llu/%llu/%llu/%llu/%llu); "
          "up_rsn(add/map/dev/wat/plc/mip/cpu=%llu/%llu/%llu/%llu/%llu/%llu/%llu)",
          (double)s.ms / 1000.0, (unsigned long long)d_batches, (unsigned long long)d_cap64,
          (unsigned long long)(d_loads + d_lin), (unsigned long long)d_res, (unsigned long long)d_lin,
          (unsigned long long)d_subs, (unsigned long long)d_staged, (unsigned long long)d_direct,
          (unsigned long long)d_dir_pt, (unsigned long long)d_dir_win, (unsigned long long)d_served_win,
          (unsigned long long)d_mix_groups, (unsigned long long)d_mix_pt, (unsigned long long)d_mix_win,
          (unsigned long long)d_plc_skip, (unsigned long long)d_rec_pend,
          (unsigned long long)d_rec_comp, (unsigned long long)d_tiles_lost,
          (unsigned long long)d_dorm_park, (unsigned long long)d_dorm_wake,
          (unsigned long long)(a.marks_new[TEX_MARK_ADD] - b.marks_new[TEX_MARK_ADD]),
          (unsigned long long)(a.marks_new[TEX_MARK_MAP] - b.marks_new[TEX_MARK_MAP]),
          (unsigned long long)(a.marks_new[TEX_MARK_DEV] - b.marks_new[TEX_MARK_DEV]),
          (unsigned long long)(a.marks_new[TEX_MARK_WATCH] - b.marks_new[TEX_MARK_WATCH]),
          (unsigned long long)(a.marks_new[TEX_MARK_PLACED] - b.marks_new[TEX_MARK_PLACED]),
          (unsigned long long)(a.marks_new[TEX_MARK_MIPS] - b.marks_new[TEX_MARK_MIPS]),
          (unsigned long long)(a.marks_new[TEX_MARK_CPU] - b.marks_new[TEX_MARK_CPU]),
          (unsigned long long)(a.uploads_by_reason[TEX_MARK_ADD] - b.uploads_by_reason[TEX_MARK_ADD]),
          (unsigned long long)(a.uploads_by_reason[TEX_MARK_MAP] - b.uploads_by_reason[TEX_MARK_MAP]),
          (unsigned long long)(a.uploads_by_reason[TEX_MARK_DEV] - b.uploads_by_reason[TEX_MARK_DEV]),
          (unsigned long long)(a.uploads_by_reason[TEX_MARK_WATCH] - b.uploads_by_reason[TEX_MARK_WATCH]),
          (unsigned long long)(a.uploads_by_reason[TEX_MARK_PLACED] - b.uploads_by_reason[TEX_MARK_PLACED]),
          (unsigned long long)(a.uploads_by_reason[TEX_MARK_MIPS] - b.uploads_by_reason[TEX_MARK_MIPS]),
          (unsigned long long)(a.uploads_by_reason[TEX_MARK_CPU] - b.uploads_by_reason[TEX_MARK_CPU]));

    u32 top[4] = {};
    u32 n = 0;
    for (u32 i = 0; i < HOT_TEX_BUCKETS; i++) {
        if (!s.hot_up[i].count)
            continue;
        u32 pos = n;
        while (pos > 0 && s.hot_up[i].count > s.hot_up[top[pos - 1]].count) {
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
    if (n) {
        char buf[768];
        int off = 0;
        for (u32 k = 0; k < n && off < (int)sizeof(buf) - 1; k++) {
            const HotTex& h = s.hot_up[top[k]];
            u32 vm = h.view_first_mip == 0xFFFFFFFFu ? 99u : h.view_first_mip;
            int w = snprintf(buf + off, sizeof(buf) - (usize)off,
                             "%s0x%llx(cnt=%u %ux%u %lluK m=%u fm=%u vm=%u res=%u lin=%u r=%s)",
                             k ? " " : "", (unsigned long long)h.start, h.count, h.width, h.height,
                             (unsigned long long)(h.size >> 10), (u32)h.mips, (u32)h.first_mip, vm,
                             (u32)h.reserved, (u32)h.linear, mark_reason_name(h.reason));
            if (w > 0)
                off += w < (int)sizeof(buf) - off ? w : (int)sizeof(buf) - off - 1;
        }
        LOG_I("d3d12", "texture sync top up: %s", buf);
    }

    u32 stop[4] = {};
    u32 sn = 0;
    for (u32 i = 0; i < HOT_TEX_BUCKETS; i++) {
        if (!s.hot_up[i].staged_bytes)
            continue;
        u32 pos = sn;
        while (pos > 0 && s.hot_up[i].staged_bytes > s.hot_up[stop[pos - 1]].staged_bytes) {
            if (pos < 4)
                stop[pos] = stop[pos - 1];
            pos--;
        }
        if (pos < 4) {
            stop[pos] = i;
            if (sn < 4)
                sn++;
        }
    }
    if (sn) {
        char buf[768];
        int off = 0;
        for (u32 k = 0; k < sn && off < (int)sizeof(buf) - 1; k++) {
            const HotTex& h = s.hot_up[stop[k]];
            int w = snprintf(buf + off, sizeof(buf) - (usize)off,
                             "%s0x%llx(cnt=%u %ux%u %lluK stg=%lluM m=%u lin=%u df=%u r=%s)", k ? " " : "",
                             (unsigned long long)h.start, h.count, h.width, h.height,
                             (unsigned long long)(h.size >> 10), (unsigned long long)(h.staged_bytes >> 20),
                             (u32)h.mips, (u32)h.linear, (u32)h.dir_fail, mark_reason_name(h.reason));
            if (w > 0)
                off += w < (int)sizeof(buf) - off ? w : (int)sizeof(buf) - off - 1;
        }
        LOG_I("d3d12", "texture sync top staged: %s", buf);
    }

    u32 mtop[4] = {};
    u32 mn = 0;
    for (u32 i = 0; i < HOT_MARK_BUCKETS; i++) {
        if (!s.hot_mark[i].calls)
            continue;
        u32 pos = mn;
        while (pos > 0 && s.hot_mark[i].marked > s.hot_mark[mtop[pos - 1]].marked) {
            if (pos < 4)
                mtop[pos] = mtop[pos - 1];
            pos--;
        }
        if (pos < 4) {
            mtop[pos] = i;
            if (mn < 4)
                mn++;
        }
    }
    if (mn) {
        char buf[512];
        int off = 0;
        for (u32 k = 0; k < mn && off < (int)sizeof(buf) - 1; k++) {
            const HotMark& h = s.hot_mark[mtop[k]];
            int w = snprintf(buf + off, sizeof(buf) - (usize)off, "%s0x%llx+%lluK(calls=%u marked=%u r=%s)",
                             k ? " " : "", (unsigned long long)h.sample_addr,
                             (unsigned long long)(h.max_size >> 10), h.calls, h.marked,
                             mark_reason_name(h.reason));
            if (w > 0)
                off += w < (int)sizeof(buf) - off ? w : (int)sizeof(buf) - off - 1;
        }
        LOG_I("d3d12", "texture sync top burst mark: %s", buf);
    }
}

// A partial upload must not suppress a later whole-resource mip or placed-view mark.
static bool fully_dirty(const SyncEntry& e) {
    return e.dirty && e.dirty_subs == ~0ull && e.dirty_strips == ~0ull;
}

static void update_resource_sync_state_locked(const SyncEntry& e) {
    e.resource->sync_state = (fully_dirty(e) ? TEX_SYNC_STATE_FULL_DIRTY : 0L) |
                             (e.dirty ? TEX_SYNC_STATE_DIRTY : 0L) |
                             (e.loaded ? TEX_SYNC_STATE_LOADED : 0L) |
                             (e.dormant_dirty ? TEX_SYNC_STATE_DORMANT : 0L);
}

// Parks an unreferenced placed_view entry (view_slot_refs == 0, lingering only in a ViewRecord grace
// period) out of dirty uploads and write-watch re-arming so reused guest memory doesn't trigger
// wasted staging/detiling. A Dekker store-load barrier (InterlockedExchange on sync_state before
// re-reading view_slot_refs) pairs with InterlockedExchangeAdd in descriptor_heap's on_view_record_ref
// so a concurrent 0->1 resurrection never misses its wake-up. Sync lock held.
static bool try_park_dormant_locked(SyncEntry& e) {
    ConsoleResource* r = e.resource;
    if (!r->placed_view || r->host_written)
        return false;
    if (*(const volatile long*)&r->view_slot_refs > 0)
        return false;
    if (e.dormant_dirty) {
        e.tiles_dirty = true;
        e.tiles_all_mapped = false;
        g_sync.stats.dormant_parked++;
        return true;
    }
    e.dormant_dirty = true;
    e.tiles_dirty = true;
    e.tiles_all_mapped = false;
    e.dirty_gen++;
    long st = (e.loaded ? TEX_SYNC_STATE_LOADED : 0L) | TEX_SYNC_STATE_DORMANT;
    InterlockedExchange(&r->sync_state, st);
    if (*(const volatile long*)&r->view_slot_refs > 0) {
        e.dormant_dirty = false;
        update_resource_sync_state_locked(e);
        return false;
    }
    g_sync.stats.dormant_parked++;
    return true;
}

static u32 strip_lower_bound(u64 start) {
    u32 lo = 0, hi = g_sync.strip_entry_count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (g_sync.strip_entries[mid].start < start)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static void strip_entries_add(u64 start, u64 end, ConsoleResource* r) {
    if (g_sync.strip_entry_count == g_sync.strip_entry_capacity) {
        u32 cap = g_sync.strip_entry_capacity ? g_sync.strip_entry_capacity * 2 : 32;
        StripEntryRef* grown = (StripEntryRef*)realloc(g_sync.strip_entries, cap * sizeof(StripEntryRef));
        if (!grown)
            FATAL("out of memory tracking strip-watched textures");
        g_sync.strip_entries = grown;
        g_sync.strip_entry_capacity = cap;
    }
    u32 at = strip_lower_bound(start);
    memmove(&g_sync.strip_entries[at + 1], &g_sync.strip_entries[at],
            (g_sync.strip_entry_count - at) * sizeof(StripEntryRef));
    g_sync.strip_entries[at] = {start, end, r};
    g_sync.strip_entry_count++;
    u64 span = end - start;
    if (span > g_sync.max_strip_span)
        g_sync.max_strip_span = span;
}

static void strip_entries_remove(ConsoleResource* r) {
    for (u32 i = strip_lower_bound(r->gpu_address);
         i < g_sync.strip_entry_count && g_sync.strip_entries[i].start == r->gpu_address; i++) {
        if (g_sync.strip_entries[i].resource == r) {
            memmove(&g_sync.strip_entries[i], &g_sync.strip_entries[i + 1],
                    (g_sync.strip_entry_count - i - 1) * sizeof(StripEntryRef));
            g_sync.strip_entry_count--;
            return;
        }
    }
}

static u8 compute_strip_layout(const ConsoleResource* r, u64 span, bool linear, u8* shift_out) {
    *shift_out = 0;
    if (!linear || r->reserved || r->first_mip != 0 ||
        r->desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || r->desc.DepthOrArraySize != 1 ||
        r->desc.MipLevels != 1 || span <= (1ull << LINEAR_MIN_STRIP_SHIFT))
        return 0;
    u8 shift = LINEAR_MIN_STRIP_SHIFT;
    while (shift < LINEAR_MAX_STRIP_SHIFT && ((span + (1ull << shift) - 1ull) >> shift) > LINEAR_MAX_STRIPS)
        shift++;
    u64 count = (span + (1ull << shift) - 1ull) >> shift;
    if (count <= 1 || count > LINEAR_MAX_STRIPS)
        return 0;
    *shift_out = shift;
    return (u8)count;
}

static bool mark_entry_dirty_locked(SyncEntry& e, TextureMarkReason reason = TEX_MARK_OTHER,
                                    u64 strip_mask = ~0ull, u64 sub_mask = ~0ull) {
    u8 r = (u8)reason < TEX_MARK_REASON_COUNT ? (u8)reason : (u8)TEX_MARK_OTHER;
    g_sync.stats.mark_attempts[r]++;
    // The one absorb rule for parked entries (the park decision itself is record_uploads'): marks
    // against a dormant entry are dropped — wake-up queues the full upload — except MAP, which must
    // still unmap tiles, so it dirties (keeping dormant_dirty, hence the DORMANT bit and wake-up)
    // and records map_pending for the unmap-only pass in record_uploads.
    if (e.dormant_dirty && reason != TEX_MARK_MAP)
        return false;
    e.dirty_gen++;
    if (reason == TEX_MARK_MAP || reason == TEX_MARK_MIPS || reason == TEX_MARK_ADD) {
        e.tiles_dirty = true;
        e.tiles_all_mapped = false;
    }
    if (reason == TEX_MARK_MAP)
        e.map_pending = true;
    if (reason != TEX_MARK_MAP)
        e.dormant_dirty = false;
    if (e.dirty) {
        e.dirty_strips |= strip_mask;
        e.dirty_subs |= sub_mask;
        update_resource_sync_state_locked(e);
        return false;
    }
    e.dirty = true;
    e.dirty_strips = strip_mask;
    e.dirty_subs = sub_mask;
    update_resource_sync_state_locked(e);
    e.last_mark_reason = r;
    g_sync.stats.marks_new[r]++;
    if (e.linear)
        g_sync.dirty_linear++;
    if (e.resource->host_written)
        g_sync.dirty_urgent++;
    InterlockedIncrement(&g_sync.dirty);
    dirty_list_push(e.resource);
    return true;
}

static void clear_entry_dirty_locked(SyncEntry& e) {
    if (!e.dirty)
        return;
    e.resource->fill_pass = g_sync.passes + 1; // before the state below says it isn't dirty
    e.dirty = false;
    e.dirty_strips = 0;
    e.dirty_subs = 0;
    update_resource_sync_state_locked(e);
    if (e.linear && g_sync.dirty_linear)
        g_sync.dirty_linear--;
    if (e.resource->host_written && g_sync.dirty_urgent)
        g_sync.dirty_urgent--;
    if (e.wake_urgent) {
        e.wake_urgent = false;
        if (g_sync.wake_urgent)
            g_sync.wake_urgent--;
    }
    InterlockedDecrement(&g_sync.dirty);
}

static void dirty_list_remove(ConsoleResource* r) {
    for (u32 i = 0; i < g_sync.dirty_list_count; i++) {
        if (g_sync.dirty_list[i] != r)
            continue;
        memmove(&g_sync.dirty_list[i], &g_sync.dirty_list[i + 1],
                (g_sync.dirty_list_count - i - 1) * sizeof(ConsoleResource*));
        g_sync.dirty_list_count--;
        return;
    }
}

// Restores wake urgency on an entry whose planned upload was undone (Close-failure rollback,
// ring-alloc retry): the clear at plan time already dropped flag+counter, so re-marking alone
// would lose it (host-written urgency re-derives from host_written; wake urgency does not).
// Front position too: this is the rare path, per-entry memmove is fine here.
static void restore_wake_urgent_locked(SyncEntry& e) {
    if (e.wake_urgent)
        return;
    e.wake_urgent = true;
    g_sync.wake_urgent++;
    dirty_list_remove(e.resource);
    dirty_list_push_front(e.resource);
}

// Bounded generation-stamped set deduplicating identical whole-span (start, size) watch ops within one
// record_uploads pass under g_sync.lock. Probes are capped so saturation safely falls through to push.
#define WATCH_DEDUP_SLOTS  1024u
#define WATCH_DEDUP_PROBES 16u
static u64 s_watch_dedup_start[WATCH_DEDUP_SLOTS];
static u64 s_watch_dedup_size[WATCH_DEDUP_SLOTS];
static u32 s_watch_dedup_gen[WATCH_DEDUP_SLOTS];
static u32 s_watch_dedup_epoch = 0;

static void watch_dedup_begin_locked() {
    if (++s_watch_dedup_epoch == 0) {
        memset(s_watch_dedup_gen, 0, sizeof(s_watch_dedup_gen));
        s_watch_dedup_epoch = 1;
    }
}

static u32 watch_dedup_hash(u64 start, u64 size) {
    u64 h = (start >> 8) * 0x9E3779B97F4A7C15ull ^ (size * 0xBF58476D1CE4E5B9ull);
    return (u32)((h ^ (h >> 32)) & (WATCH_DEDUP_SLOTS - 1u));
}

static bool watch_dedup_contains_locked(u64 start, u64 size) {
    u32 slot = watch_dedup_hash(start, size);
    for (u32 p = 0; p < WATCH_DEDUP_PROBES; p++) {
        u32 i = (slot + p) & (WATCH_DEDUP_SLOTS - 1u);
        if (s_watch_dedup_gen[i] != s_watch_dedup_epoch)
            return false;
        if (s_watch_dedup_start[i] == start && s_watch_dedup_size[i] == size)
            return true;
    }
    return false;
}

static void watch_dedup_insert_locked(u64 start, u64 size) {
    u32 slot = watch_dedup_hash(start, size);
    for (u32 p = 0; p < WATCH_DEDUP_PROBES; p++) {
        u32 i = (slot + p) & (WATCH_DEDUP_SLOTS - 1u);
        if (s_watch_dedup_gen[i] != s_watch_dedup_epoch) {
            s_watch_dedup_start[i] = start;
            s_watch_dedup_size[i] = size;
            s_watch_dedup_gen[i] = s_watch_dedup_epoch;
            return;
        }
        if (s_watch_dedup_start[i] == start && s_watch_dedup_size[i] == size)
            return;
    }
}

static void push_watch_op(MemWatchTakeOp** ops, u32* cap_p, u32* count, u64 start, u64 size) {
    if (*count == *cap_p) {
        u32 cap = *cap_p ? *cap_p * 2 : 64;
        MemWatchTakeOp* grown = (MemWatchTakeOp*)realloc(*ops, cap * sizeof(MemWatchTakeOp));
        if (!grown)
            FATAL("out of memory batching texture watches");
        *ops = grown;
        *cap_p = cap;
    }
    (*ops)[(*count)++] = {(const void*)start, size, true, false};
}

static void push_entry_watches(const SyncEntry& e, u64 dirty_strips, u32* watch_count,
                               u32* strip_watch_count) {
    u64 size = e.end - e.start;
    if (!e.strip_count) {
        if (watch_dedup_contains_locked(e.start, size))
            return;
        // Device writes and placed/mip marks on already-loaded textures can leave this watch intact.
        // Query the tracker: a fault or remap may already have removed it before its notification arrives.
        if ((e.last_mark_reason == TEX_MARK_DEV ||
             (e.loaded && (e.last_mark_reason == TEX_MARK_PLACED || e.last_mark_reason == TEX_MARK_MIPS))) &&
            mem_write_watch_armed((const void*)e.start, size))
            return;
        watch_dedup_insert_locked(e.start, size);
        push_watch_op(&s_watch_ops, &s_watch_ops_cap, watch_count, e.start, size);
        return;
    }
    u64 all_mask = e.strip_count >= 64 ? ~0ull : ((1ull << e.strip_count) - 1ull);
    u64 mask = (!e.loaded || dirty_strips == ~0ull) ? all_mask : (dirty_strips & all_mask);
    if (!mask)
        mask = all_mask;
    u64 strip_size = 1ull << e.strip_shift;
    while (mask) {
        unsigned long bit = 0;
        _BitScanForward64(&bit, mask);
        mask &= mask - 1;
        u64 off = (u64)bit << e.strip_shift;
        u64 len = size - off;
        if (len > strip_size)
            len = strip_size;
        push_watch_op(&s_strip_watch_ops, &s_strip_watch_ops_cap, strip_watch_count, e.start + off, len);
    }
}

static void report_refused();

static bool drain_inboxes_locked(u64* refused_base_out = nullptr, u64* refused_size_out = nullptr) {
    AddInboxItem* add_batch = nullptr;
    u32 add_n = g_add_inbox.drain_locked(&add_batch);
    for (u32 i = 0; i < add_n; i++) {
        const AddInboxItem& item = add_batch[i];
        SyncEntry* e = alloc_sync_entry_locked();
        if (!e) {
            LOG_E("d3d12", "out of memory tracking textures; texture at 0x%llx won't get its contents",
                  item.start);
            continue;
        }
        u64 span = item.end - item.start;
        u8 strip_shift = 0;
        u8 strips = compute_strip_layout(item.resource, span, item.linear, &strip_shift);
        *e = {};
        e->start = item.start;
        e->end = item.end;
        e->resource = item.resource;
        e->linear = item.linear;
        e->last_mark_reason = (u8)TEX_MARK_ADD;
        e->strip_count = strips;
        e->strip_shift = strip_shift;
        e->dirty_strips = ~0ull;
        e->dirty_subs = ~0ull;
        e->tiles_view_first_mip = 0xFFFFFFFFu;
        e->tiled_idx = 0xFFFFFFFFu;
        e->tiles_dirty = true;
        if (!sync_span_index_insert(&g_sync.span_index, item.start, item.end, e)) {
            free_sync_entry_locked(e);
            LOG_E("d3d12", "out of memory tracking textures; texture at 0x%llx won't get its contents",
                  item.start);
            continue;
        }
        item.resource->sync_entry = e;
        if (strips > 0)
            strip_entries_add(item.start, item.end, item.resource);
        mark_entry_dirty_locked(*e, TEX_MARK_ADD);
    }

    MarkResInboxItem* mark_batch = nullptr;
    u32 mark_n = g_mark_res_inbox.drain_locked(&mark_batch);
    u32 wake_marked = 0; // unique new wakes this drain, collected into mark_batch[0..wake_marked)
    for (u32 k = 0; k < mark_n; k++) {
        const MarkResInboxItem& item = mark_batch[k];
        ConsoleResource* r = item.resource;
        if (!r || r->host_written)
            continue;
        SyncEntry* e = find_entry_locked(r);
        if (!e)
            continue;
        if (e->dormant_dirty && item.wake) {
            // Resurrected before this drain: full upload, urgent, first in line for the caps.
            // record_uploads alone decides parking; absorbed marks never reach here as dirty.
            e->dormant_dirty = false;
            g_sync.stats.dormant_woken++;
            mark_entry_dirty_locked(*e, item.reason);
            if (!e->wake_urgent) {
                e->wake_urgent = true;
                g_sync.wake_urgent++;
                e->wake_new = true;
                // Collect in inbox order into the consumed batch prefix (wake_marked <= k, and
                // slot k's resource is this same r): unique because the flag transition above
                // gates it — later wake items for this entry find wake_urgent already set.
                mark_batch[wake_marked++].resource = r;
            }
        } else if (e->dormant_dirty && item.reason == TEX_MARK_MAP) {
            mark_entry_dirty_locked(*e, item.reason); // dirties + map_pending, stays dormant
        } else if (e->dormant_dirty) {
            continue; // absorbed by mark_entry_dirty_locked's rule; wake-up queues the full upload
        } else if (!fully_dirty(*e)) {
            if (item.only_if_gpu_written && e->loaded &&
                !gpu_page_tables_any_gpu_written(e->start, e->end - e->start)) {
                g_sync.stats.placed_skipped++;
            } else {
                mark_entry_dirty_locked(*e, item.reason);
            }
        }
    }

    if (wake_marked) {
        // In-place priority: compact non-new entries to the tail (order preserved), then lay
        // the collected new wakes (inbox order) over the front segment. No allocation.
        texture_sync_wake_compact(g_sync.dirty_list, g_sync.dirty_list_count, wake_marked,
                                  [&](u32 i) { return mark_batch[i].resource; },
                                  [](ConsoleResource* r) {
                                      SyncEntry* we = find_entry_locked(r);
                                      if (we && we->wake_new) {
                                          we->wake_new = false;
                                          return true;
                                      }
                                      return false;
                                  });
    }

    bool refused_cpu = false;
    auto note_refused_cpu = [&](u64 base, u64 size) {
        InterlockedIncrement(&g_sync.refused);
        InterlockedIncrement(&g_sync.refused_cpu);
        if (!refused_cpu) {
            refused_cpu = true;
            if (refused_base_out)
                *refused_base_out = base;
            if (refused_size_out)
                *refused_size_out = size;
        }
    };

    WatchInboxItem* watch_batch = nullptr;
    u32 watch_n = g_watch_inbox.drain_locked(&watch_batch);
    for (u32 k = 0; k < watch_n; k++) {
        u64 base = watch_batch[k].base;
        u64 size = watch_batch[k].size;
        sync_span_index_for_each_at_start(&g_sync.span_index, base, [&](const SyncSpanItem& it) {
            SyncEntry& e = *(SyncEntry*)it.payload;
            if (e.end != base + size)
                return;
            // On console this write reaches the memory a GPU copy wrote, and the texture shows both. Desktop
            // has the copy's result in the texture only and can't merge the write into it: the GPU's contents
            // stay (texture_sync_host_written).
            bool refused = e.resource->host_written;
            if (texture_sync_traced(e.resource->desc))
                LOG_I("d3d12", "texture trace: %p marked by its write watch%s", (void*)e.resource,
                      refused ? " (refused: GPU copies wrote it)" : "");
            if (refused) {
                note_refused_cpu(base, size);
            } else {
                mark_entry_dirty_locked(e, TEX_MARK_WATCH);
            }
        });
    }

    WatchInboxItem* strip_batch = nullptr;
    u32 strip_n = g_strip_watch_inbox.drain_locked(&strip_batch);
    for (u32 k = 0; k < strip_n; k++) {
        u64 base = strip_batch[k].base;
        u64 size = strip_batch[k].size;
        u64 end = base + size;
        for (u32 i = strip_lower_bound(end); i > 0; i--) {
            const StripEntryRef& sr = g_sync.strip_entries[i - 1];
            if (sr.end <= base) {
                if (!g_sync.max_strip_span || base - sr.start >= g_sync.max_strip_span)
                    break;
                continue;
            }
            if (base < sr.start || end > sr.end)
                continue;
            SyncEntry* ep = find_entry_locked(sr.resource);
            if (!ep || !ep->strip_count)
                continue;
            SyncEntry& e = *ep;
            u64 strip_size = 1ull << e.strip_shift;
            u64 off = base - e.start;
            if ((off & (strip_size - 1)) != 0)
                continue;
            u32 s = (u32)(off >> e.strip_shift);
            u64 exp_len = e.end - base;
            if (exp_len > strip_size)
                exp_len = strip_size;
            if (s >= e.strip_count || size != exp_len)
                continue;
            bool refused = e.resource->host_written;
            if (texture_sync_traced(e.resource->desc))
                LOG_I("d3d12", "texture trace: %p marked by strip %u write watch%s", (void*)e.resource, s,
                      refused ? " (refused: GPU copies wrote it)" : "");
            if (refused) {
                note_refused_cpu(base, size);
            } else {
                mark_entry_dirty_locked(e, TEX_MARK_WATCH, 1ull << s);
            }
        }
    }
    return refused_cpu;
}

static void report_refused_cpu(bool refused_cpu, u64 base, u64 size) {
    if (!refused_cpu)
        return;
    LOG_W_ONCE("d3d12",
               "the CPU wrote the memory of a texture GPU copies wrote (first at 0x%llx+0x%llx); the "
               "texture keeps what the GPU wrote, without the CPU's write",
               base, size);
    report_refused();
}

void texture_sync_add(ConsoleResource* r) {
    u64 console_bytes = r->console_bytes;
    if (!console_bytes) {
        D3D12_RESOURCE_ALLOCATION_INFO info = console_resource_allocation_info(r->desc);
        if (info.SizeInBytes == UINT64_MAX)
            return;
        console_bytes = info.SizeInBytes;
    }
    // Its memory may hold the contents already; if it isn't mapped yet, the upload is skipped and the
    // mapping marks it again.
    u64 entry_end = contents_end(r, console_bytes);
    u64 span = entry_end - r->gpu_address;
    bool lin = linear_layout(r->desc);
    r->sync_size = span;
    r->sync_state = TEX_SYNC_STATE_FULL_DIRTY | TEX_SYNC_STATE_DIRTY;

    if (!g_add_inbox.push({r, r->gpu_address, entry_end, lin})) {
        LOG_E("d3d12", "out of memory tracking textures; texture at 0x%llx won't get its contents",
              r->gpu_address);
        return;
    }
    texture_sync_note_release();

    if (texture_sync_traced(r->desc)) {
        LOG_I(
            "d3d12",
            "texture trace: added %p at 0x%llx-0x%llx (%llux%u, %u mips, format %d, layout 0x%x, flags 0x%x)",
            (void*)r, r->gpu_address, r->gpu_address + console_bytes, r->desc.Width, r->desc.Height,
            r->desc.MipLevels, r->desc.Format, r->desc.Layout, r->desc.Flags);
        ConsoleTextureLayout layout;
        if (console_texture_layout(layout_desc(r->desc), &layout)) {
            const ConsolePlaneLayout& p = layout.planes[0];
            LOG_I("d3d12", "texture trace: %p layout: plane base 0x%llx, %u standard mips, %u in the tail",
                  (void*)r, p.base_offset, p.standard_mip_count, p.tail_mip_count);
            for (u32 m = 0; m < layout.mip_levels; m++)
                LOG_I(
                    "d3d12",
                    "texture trace: %p mip %u: offset 0x%llx size 0x%llx swizzle %u pitch %u, %ux%u elements "
                    "(padded %ux%u), tail %u at %u,%u",
                    (void*)r, m, p.mips[m].offset, p.mips[m].size, p.mips[m].swizzle_mode,
                    p.mips[m].pitch_pixels, p.mips[m].width, p.mips[m].height, p.mips[m].padded_width,
                    p.mips[m].padded_height, p.mips[m].in_mip_tail, (u32)p.mips[m].tail_x,
                    (u32)p.mips[m].tail_y);
        }
    }
}

static void free_tiles(TextureTiles* t);

static TextureTilesRetire retire_tiles(ID3D12Resource* texture, TextureTiles* t, bool recycle);

// A deferred unmap still to be issued for this texture would unmap a future owner's tiles if the
// texture were recycled first. Issued ones already flushed to the tile queue (their submission is
// in any point taken at handoff), cancelled ones never issue. Sync lock held.
static bool recycle_pending_clear_locked(ID3D12Resource* texture) {
    for (long i = 0; i < g_sync.pending_count; i++) {
        const PendingUnmap& p = g_sync.pending[i];
        if (p.texture == texture && !p.cancelled && !p.issued)
            return false;
    }
    return true;
}

// A selected compaction batch naming this texture holds its own reference and copies from it;
// recycling it now would let the batch read a future owner's tiles. Sync lock held.
static bool recycle_compact_clear_locked(ID3D12Resource* texture) {
    if (!InterlockedCompareExchange(&g_sync.compact_pending_active, 0, 0))
        return true;
    for (u32 i = 0; i != g_sync.compact_batch_n; i++)
        if (g_sync.compact_batch[i].tex == texture)
            return false;
    return true;
}

TextureRemoveResult texture_sync_remove(ConsoleResource* r) {
    TextureRemoveResult result = {TEX_TILES_NONE, false};
    u64 start = 0, size = 0;
    u8 removed_strips = 0;
    u8 removed_strip_shift = 0;
    bool had_tiles = false;
    u64 ref_base = 0, ref_size = 0;
    AcquireSRWLockExclusive(&g_sync.lock);
    bool refused_cpu = drain_inboxes_locked(&ref_base, &ref_size);
    // Recycle snapshot, taken here under the lock: host_written is set under this lock by
    // texture_sync_host_written, and reserved/cast_views/target are fixed at creation.
    bool recycle = r->reserved && !r->host_written && !r->cast_views && !r->target;
    if (SyncEntry* e = r->sync_entry) {
        if (e->dirty) {
            dirty_list_remove(r);
            clear_entry_dirty_locked(*e);
        }
        if (r->host_written && !r->placed_view) {
            host_written_remove_locked(r);
            InterlockedDecrement(&g_sync.host_written_live);
        }
        r->sync_state = 0;
        r->sync_size = 0;
        r->sync_entry = nullptr;
        if (e->addressing_owned) {
            free(e->addressing);
            free(e->extents);
        }
        free(e->lin_plan);
        e->lin_plan = nullptr;
        e->addr_entry = nullptr;
        had_tiles = e->tiles != nullptr;
        // A pending compaction batch naming this entry must never dereference its pooled storage
        // afterwards (by execution time it may serve another texture): invalidate the batch here,
        // while the entry is still live. Validation checks this before touching any entry, and the
        // abort path needs only the stored groups/clones, never the entry.
        for (u32 i = 0; i != g_sync.compact_batch_n; i++)
            if (g_sync.compact_batch[i].entry == e)
                InterlockedExchange(&g_sync.compact_pending_invalid, 1);
        tiled_entries_remove_locked(e);
        result.tiles = retire_tiles(r->texture, e->tiles, recycle);
        result.recycle = recycle;
        start = e->start;
        size = e->end - start;
        removed_strips = e->strip_count;
        removed_strip_shift = e->strip_shift;
        if (removed_strips > 0)
            strip_entries_remove(r);
        sync_span_index_remove(&g_sync.span_index, start, e);
        free_sync_entry_locked(e);
    }
    // The watch armed for this range belongs to every texture over exactly that memory: it ends with the
    // last of them.
    bool shared = false;
    if (size) {
        sync_span_index_for_each_at_start(&g_sync.span_index, start, [&](const SyncSpanItem& it) {
            const SyncEntry* o = (const SyncEntry*)it.payload;
            shared |= o->end - start == size && o->strip_count == removed_strips &&
                      o->strip_shift == removed_strip_shift;
        });
    }
    // Serialize the last unwatch with a same-range replacement checking or arming its watch.
    if (size && !shared && !removed_strips)
        mem_unwatch_writes((const void*)start, size);
    if (result.tiles == TEX_TILES_LOST) {
        result.recycle = false; // tiles stay mapped on the dying texture: it must never be reused
    } else if (result.tiles == TEX_TILES_NONE) {
        // The caller hands the texture to the pool right after this lock is released, so the
        // pending-unmap/compaction checks are judged here, their last chance under the lock.
        result.recycle = recycle && r->texture != nullptr;
        if (result.recycle && !recycle_pending_clear_locked(r->texture)) {
            result.recycle = false;
            g_sync.stats.recycle_reject_pending++;
        } else if (result.recycle && !recycle_compact_clear_locked(r->texture)) {
            result.recycle = false;
            g_sync.stats.recycle_reject_compact++;
        }
    }
    ReleaseSRWLockExclusive(&g_sync.lock);
    if (had_tiles)
        texture_sync_note_release();
    report_refused_cpu(refused_cpu, ref_base, ref_size);
    if (size && !shared && removed_strips) {
        u64 strip_size = 1ull << removed_strip_shift;
        for (u32 s = 0; s < removed_strips; s++) {
            u64 off = (u64)s << removed_strip_shift;
            u64 len = size - off;
            if (len > strip_size)
                len = strip_size;
            mem_unwatch_writes((const void*)(start + off), len, TEX_STRIP_WATCH_CLIENT);
        }
    }
    return result;
}

// Refills refused for textures GPU copies wrote, logged at most every 10 s, when they moved: how often title
// memory would have put back what it held before a copy.
static void report_refused() {
    static volatile long s_reported = 0;
    static volatile LONG64 s_next = 0;
    long refused = g_sync.refused;
    if (refused == s_reported)
        return;
    LONG64 now = (LONG64)GetTickCount64();
    LONG64 next = s_next;
    if (now < next || InterlockedCompareExchange64(&s_next, now + 10000, next) != next)
        return;
    long before = InterlockedExchange(&s_reported, refused);
    LOG_I("d3d12",
          "texture uploads: %ld refills of textures GPU copies wrote refused (+%ld), %ld of them after CPU "
          "writes; %ld textures copied into, %ld filled with zeros first",
          refused, refused - before, (long)g_sync.refused_cpu, (long)g_sync.host_written_total,
          (long)g_sync.zero_filled);
}

static void linear_plan_invalidate_mapping(LinearPlan* lp);

static void mark_range_locked(u64 address, u64 size, TextureMarkReason reason) {
    u64 end = address + size;
    u32 newly_marked = 0;
    sync_span_index_for_each_overlap(&g_sync.span_index, address, end, [&](const SyncSpanItem& it) {
        SyncEntry& e = *(SyncEntry*)it.payload;
        if (reason == TEX_MARK_MAP) {
            e.all_mapped_valid = false;
            e.no_direct_fail = 0;
            if (e.lin_plan)
                linear_plan_invalidate_mapping(e.lin_plan);
        }
        // The memory holds what was there before a GPU copy into the texture (texture_sync_host_written).
        bool refused = e.resource->host_written;
        if (texture_sync_traced(e.resource->desc))
            LOG_I("d3d12", "texture trace: %p marked by 0x%llx+0x%llx%s", (void*)e.resource, address, size,
                  refused ? " (refused: GPU copies wrote it)" : e.dirty ? " (already marked)" : "");
        if (refused) {
            InterlockedIncrement(&g_sync.refused);
        } else {
            u64 sub_mask = ~0ull;
            if ((reason == TEX_MARK_DEV || reason == TEX_MARK_MAP) && e.loaded && !e.linear && e.extents) {
                const D3D12_RESOURCE_DESC1& d = e.resource->desc;
                u32 subresources =
                    desktop_mips(e.resource) *
                    (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : d.DepthOrArraySize);
                sub_mask = tx_dirty_subresource_mask(e.extents, subresources, e.start, e.end, address, end);
                if (reason == TEX_MARK_DEV && sub_mask == 0)
                    return;
            }
            if (mark_entry_dirty_locked(e, reason, ~0ull, sub_mask))
                newly_marked++;
        }
    });
    if (newly_marked >= 16)
        note_hot_mark_locked(address, size, (u8)reason, newly_marked);
}

static void mark_ranges(const MemChange* ranges, u32 count, TextureMarkReason reason) {
    u64 ref_base = 0, ref_size = 0;
    AcquireSRWLockExclusive(&g_sync.lock);
    bool refused_cpu = drain_inboxes_locked(&ref_base, &ref_size);
    for (u32 i = 0; i < count; i++)
        mark_range_locked((u64)ranges[i].base, ranges[i].size, reason);
    ReleaseSRWLockExclusive(&g_sync.lock);
    // Every mark reason can publish new contents to held-back work (watch/placed/mips marks reach
    // here through the inboxes drained above as well as direct calls): bump for all of them.
    texture_sync_note_release();
    report_refused_cpu(refused_cpu, ref_base, ref_size);
    report_refused();
}

void texture_sync_mark(u64 address, u64 size, TextureMarkReason reason) {
    MemChange range = {(const u8*)address, size};
    mark_ranges(&range, 1, reason);
}

void texture_sync_mark_resource(ConsoleResource* r, TextureMarkReason reason, bool only_if_gpu_written) {
    r = console_resource_backing(r);
    if (!r || r->host_written || !texture_sync_tracks(r->desc))
        return;
    long st = *(const volatile long*)&r->sync_state;
    if (st & TEX_SYNC_STATE_FULL_DIRTY)
        return;
    if (only_if_gpu_written && !(st & TEX_SYNC_STATE_DORMANT) && (st & TEX_SYNC_STATE_LOADED) &&
        !gpu_page_tables_any_gpu_written(r->gpu_address, r->sync_size)) {
        InterlockedIncrement64(&g_sync.placed_skipped_fast);
        return;
    }
    // Defer to leaf-locked inbox so recording workers never block behind texture_sync_submit on g_sync.lock.
    // Every tracked resource stays alive until resource_destroy -> texture_sync_remove drains all inboxes.
    if (g_mark_res_inbox.push({r, reason, only_if_gpu_written, false}))
        texture_sync_note_release(); // held-back work may depend on this mark (placed/mips/other)
}

void texture_sync_wake_resource(ConsoleResource* r) {
    r = console_resource_backing(r);
    if (!r || !r->placed_view || r->host_written || !texture_sync_tracks(r->desc))
        return;
    // Caller just updated r->view_slot_refs via InterlockedExchangeAdd (full barrier).
    if (!(*(const volatile long*)&r->sync_state & TEX_SYNC_STATE_DORMANT))
        return;
    if (g_mark_res_inbox.push({r, TEX_MARK_PLACED, false, true})) {
        InterlockedIncrement64(&g_sync_wake_gen);
        texture_sync_note_release();
    }
}

void texture_sync_host_written(ConsoleResource* r) {
    r = console_resource_backing(r);
    if (!r || r->host_written)
        return;
    u64 ref_base = 0, ref_size = 0;
    AcquireSRWLockExclusive(&g_sync.lock);
    bool refused_cpu = drain_inboxes_locked(&ref_base, &ref_size);
    if (!r->host_written) {
        r->host_written = true;
        InterlockedIncrement(&g_sync.host_written_total);
        if (SyncEntry* ep = find_entry_locked(r)) {
            SyncEntry& e = *ep;
            if (!r->placed_view) {
                host_written_add_locked(e.start, e.end, r);
                InterlockedIncrement(&g_sync.host_written_live);
            }
            if (e.dormant_dirty) {
                // Parked entries absorbed their marks; the copy must not lose the guest writes
                // behind them: full urgent upload before it (record_uploads' urgent path), except
                // the never-filled reserved case below, which reads zeros through unmapped tiles.
                e.dormant_dirty = false;
                if (e.loaded || !r->reserved) {
                    bool was_dirty = e.dirty;
                    mark_entry_dirty_locked(e);
                    if (was_dirty)
                        g_sync.dirty_urgent++;
                    texture_sync_note_release();
                    update_resource_sync_state_locked(e);
                } else {
                    if (e.dirty)
                        g_sync.dirty_urgent++;
                    update_resource_sync_state_locked(e);
                }
            } else if (e.dirty) {
                g_sync.dirty_urgent++;
            }
            // Never filled: the load zero-fills it (record_uploads), before the copy's submission runs it.
            if (!e.loaded && !r->reserved && !e.dirty) {
                mark_entry_dirty_locked(e);
                texture_sync_note_release();
            }
            if (texture_sync_traced(r->desc))
                LOG_I("d3d12", "texture trace: %p written by GPU copies%s", (void*)r,
                      e.loaded ? "" : " (never filled from memory)");
        }
    }
    ReleaseSRWLockExclusive(&g_sync.lock);
    report_refused_cpu(refused_cpu, ref_base, ref_size);
}

ConsoleResource* texture_sync_host_written_at(u64 address, const D3D12_RESOURCE_DESC1& desc,
                                              DXGI_FORMAT view_format) {
    if (!g_sync.host_written_live)
        return nullptr;
    ConsoleResource* shown = nullptr;
    u32 view_swizzle = 0;
    bool swizzled = false;
    AcquireSRWLockShared(&g_host_written.lock);
    // Equal starts: the newest first (host_written_add_locked inserts before them).
    for (u32 i = host_written_lower_bound_locked(address);
         !shown && i < g_host_written.count && g_host_written.entries[i].start == address; i++) {
        const HostWrittenEntry& e = g_host_written.entries[i];
        if (e.superseded)
            continue;
        ConsoleResource* r = e.resource;
        if (!swizzled) {
            view_swizzle = placed_target_swizzle(desc);
            swizzled = true;
        }
        // CPU-written texels: the view must lay them out as the texture does.
        if (placed_target_swizzle(r->desc) != view_swizzle)
            continue;
        PlacedTargetMatch m = placed_target_match(r->desc, desc, view_format, nullptr, 0);
        // One being destroyed (released by the title and by every view) is left to go.
        if (m == PLACED_TARGET_SAME && console_try_add_ref(r))
            shown = r;
    }
    ReleaseSRWLockShared(&g_host_written.lock);
    return shown;
}

void texture_sync_supersede(u64 start, u64 end) {
    if (!g_sync.host_written_live)
        return;
    host_written_supersede_locked(start, end);
}

bool texture_sync_trace_overlaps(u64 address, u64 size) {
    if (!g_trace.width)
        return false;
    bool found = false;
    AcquireSRWLockShared(&g_sync.lock);
    sync_span_index_for_each(&g_sync.span_index, [&](const SyncSpanItem& it) {
        if (found)
            return;
        const SyncEntry& e = *(const SyncEntry*)it.payload;
        found = e.start < address + size && e.end > address && texture_sync_traced(e.resource->desc);
    });
    ReleaseSRWLockShared(&g_sync.lock);
    return found;
}

// Traced textures over [base, base + size): which of their pages are mapped now, and to which frames.
static void trace_mapping(const u8* base, u64 size) {
    AcquireSRWLockShared(&g_sync.lock);
    sync_span_index_for_each(&g_sync.span_index, [&](const SyncSpanItem& it) {
        const SyncEntry& e = *(const SyncEntry*)it.payload;
        if (e.start >= (u64)base + size || e.end <= (u64)base || !texture_sync_traced(e.resource->desc))
            return;
        char text[640];
        u32 used = 0;
        text[0] = 0;
        for (u64 at = ALIGN_DOWN(e.start, MEM_PAGE_SIZE); at < e.end && used < sizeof(text) - 40;
             at += MEM_PAGE_SIZE) {
            u64 pfn = MEM_INVALID_PFN;
            mem_frames_at((const void*)at, 1, &pfn);
            used +=
                (u32)snprintf(text + used, sizeof(text) - used, " %llx", pfn == MEM_INVALID_PFN ? 0ull : pfn);
        }
        LOG_I("d3d12", "texture trace: %p remapped by 0x%llx+0x%llx; frames now%s", (void*)e.resource,
              (u64)base, size, text);
    });
    ReleaseSRWLockShared(&g_sync.lock);
}

static void on_mapping_changed(const MemChange* changes, u32 count) {
    if (InterlockedIncrement(&g_sync.map_epoch) == 0)
        InterlockedIncrement(&g_sync.map_epoch);
    for (u32 i = 0; g_trace.width && i < count; i++)
        trace_mapping(changes[i].base, changes[i].size);
    mark_ranges(changes, count, TEX_MARK_MAP);
}

// A device finished writing [base, base + size): every texture there has new contents. A CPU write
// ended the watch over [base, base + size) instead, armed by the textures over exactly that memory
// (see texture_sync_record): textures overlapping it elsewhere have watches of their own, which the
// write ended too if it hit their memory; marking them for this one would upload them whenever a
// neighbour is written.
static void on_written(u64 base, u64 size, MemWriteKind kind) {
    if (g_trace.width && texture_sync_trace_overlaps(base, size))
        LOG_I("d3d12", "texture trace: %s 0x%llx+0x%llx",
              kind == MEM_DEVICE_WROTE ? "device wrote" : "watch ended", base, size);
    if (kind == MEM_DEVICE_WROTE) {
        texture_sync_mark(base, size, TEX_MARK_DEV);
        return;
    }
    if (kind == MEM_WATCH_DROPPED || kind == MEM_DEVICE_WROTE_FRAMES)
        return; // other memory mapped there: the mapping listener marks the textures (frames written show
                // in device writes by address where they're mapped, and in mapping changes where not)
    // Defer MEM_WATCH_ENDED to leaf-locked inbox so VEH page-fault handlers never block on g_sync.lock.
    if (!g_watch_inbox.push({base, size}))
        FATAL("out of memory queuing texture watch events");
    texture_sync_note_release(); // atomic only: safe in the VEH fault path, publishes the watch mark
}

static void on_strip_written(u64 base, u64 size, MemWriteKind kind) {
    if (kind != MEM_WATCH_ENDED || !size)
        return;
    if (!g_strip_watch_inbox.push({base, size}))
        FATAL("out of memory queuing strip texture watch events");
    texture_sync_note_release();
}

void texture_sync_init() {
    char trace[32];
    DWORD n = GetEnvironmentVariableA("SLUDGE_TRACE_TEXTURES", trace, sizeof(trace));
    if (n && n < sizeof(trace)) {
        char* x = nullptr;
        g_trace.width = strtoull(trace, &x, 10);
        g_trace.height = x && *x == 'x' ? (u32)strtoul(x + 1, nullptr, 10) : 0;
        if (!g_trace.height)
            g_trace.width = 0;
        LOG_I("d3d12", "tracing textures of %llux%u", g_trace.width, g_trace.height);
        n = GetEnvironmentVariableA("SLUDGE_TRACE_TEXTURES_DUMP", g_trace.dump_dir, sizeof(g_trace.dump_dir));
        if (n >= sizeof(g_trace.dump_dir))
            g_trace.dump_dir[0] = 0;
    }
    g_sync.tile_queue = gpu_tile_queue(); // (logged if there is none: textures are whole then)
    g_sync.tile_slot = gpu_tile_queue_slot();
    if (g_sync.tile_queue)
        g_sync.compact_lists.type = g_sync.tile_queue->GetDesc().Type;
    g_sync.compact_lists.name = "texture tile compaction";
    InterlockedExchange(&g_sync.map_epoch, 1);
    mem_add_mapping_listener(on_mapping_changed);
    mem_add_write_listener(on_written, 0);
    mem_add_write_listener(on_strip_written, TEX_STRIP_WATCH_CLIENT);
}

u64 texture_sync_fill_point(const ConsoleResource* r) {
    r = console_resource_backing(r);
    if (!g_sync.tile_queue || !r || r->host_written)
        return 0;
    if (r->sync_state & (TEX_SYNC_STATE_DIRTY | TEX_SYNC_STATE_DORMANT))
        return UINT64_MAX;
    u64 pass = r->fill_pass, passes = g_sync.passes;
    if (pass > passes)
        return UINT64_MAX; // being recorded
    if (pass + FILL_PASSES / 2 < passes)
        pass = passes - FILL_PASSES / 2; // a later one: its submission is still known
    return g_sync.pass_numbers[pass % FILL_PASSES];
}

static bool unmaps_due();

static bool any_dirty_ready_locked() {
    if (!g_sync.dirty_list_count)
        return false;
    if (!mem_device_writes_outstanding())
        return true;
    for (u32 i = 0; i < g_sync.dirty_list_count; i++) {
        const SyncEntry* e = find_entry_locked(g_sync.dirty_list[i]);
        if (e && e->dirty && !mem_device_writes_pending(e->start, e->end - e->start))
            return true;
    }
    return false;
}

bool texture_sync_has_dirty() {
    if (g_add_inbox.pending || g_mark_res_inbox.pending || g_watch_inbox.pending ||
        g_strip_watch_inbox.pending)
        return true;
    if (g_sync.dirty == 0)
        return false;
    if (!mem_device_writes_outstanding())
        return true;
    AcquireSRWLockShared(&g_sync.lock);
    bool ready = any_dirty_ready_locked();
    ReleaseSRWLockShared(&g_sync.lock);
    return ready;
}

static volatile LONG64 g_upload_release_gen = 1;

u64 texture_sync_release_gen() {
    return (u64)InterlockedCompareExchange64(&g_upload_release_gen, 0, 0);
}

void texture_sync_note_release() {
    if (InterlockedIncrement64(&g_upload_release_gen) == 0)
        InterlockedIncrement64(&g_upload_release_gen);
}

// Real resurrections only (successful wake pushes): lets queue_execute drain uploads when
// mirroring woke a dormant texture, without doing queue work for unrelated marks.

u64 texture_sync_wake_gen() {
    return (u64)InterlockedCompareExchange64(&g_sync_wake_gen, 0, 0);
}

u32 texture_sync_wake_urgent_count() {
    AcquireSRWLockShared(&g_sync.lock);
    u32 n = g_sync.wake_urgent;
    ReleaseSRWLockShared(&g_sync.lock);
    return n;
}

// Whether a compaction batch is selected and awaiting execution, and whether its retire point is
// reached. Sync lock held (shared or exclusive) for the ready check: compact_point is written under
// the exclusive lock before the batch is published active, so reading it under any lock is stable.
// The one readiness definition, shared by the pending polls and by
// compact_draining_tiles_locked.
static bool compaction_active_lockfree() {
    return InterlockedCompareExchange(&g_sync.compact_pending_active, 0, 0) != 0;
}

static bool compaction_ready_locked() {
    return compaction_active_lockfree() && gpu_retire_point_reached(g_sync.compact_point);
}

// Whether live tile compaction has new selection work a submit should run soon, read lock-free (the
// fast paths in texture_sync_pending and texture_sync_submit): a selected batch is excluded here
// and checked by readiness instead, draining heaps once the pace elapsed, otherwise the periodic
// check that marks sparse heaps draining in the first place. Without readiness in
// texture_sync_pending, an idle title (nothing dirty) never reaches compaction at all, and a
// caller that drained uploads (done_gen) could report everything done while compaction never ran.
static bool compaction_pending_lockfree() {
    if (compaction_active_lockfree())
        return false; // checked under lock against compact_point
    if (gpu_tile_pool_has_draining()) {
        u64 now_ms = GetTickCount64();
        u64 pace = (u64) * (const volatile LONG64*)&g_sync.compact_pace_ms;
        if (!pace)
            pace = COMPACT_PACE_MS;
        return (LONG64)(now_ms - (u64) * (const volatile LONG64*)&g_sync.compact_last_ms) >= (LONG64)pace;
    }
    if (!g_sync.tiled_count)
        return false;
    u64 now_ms = GetTickCount64();
    return (LONG64)(now_ms - (u64)g_sync.compact_check_ms) >= (LONG64)COMPACT_CHECK_MS;
}

static bool compaction_pending() {
    if (compaction_active_lockfree()) {
        AcquireSRWLockShared(&g_sync.lock);
        bool ready = compaction_ready_locked();
        ReleaseSRWLockShared(&g_sync.lock);
        return ready;
    }
    return compaction_pending_lockfree();
}

bool texture_sync_pending() {
    mem_poll_device_writes();
    if (g_sync.removed_count != 0)
        return true;
    if (texture_sync_has_dirty())
        return true;
    if (compaction_pending_lockfree())
        return true;
    bool check_compact = compaction_active_lockfree();
    bool check_unmaps = g_sync.pending_count != 0;
    if (!check_compact && !check_unmaps)
        return false;
    AcquireSRWLockShared(&g_sync.lock);
    bool due = (check_compact && compaction_ready_locked()) ||
               (g_sync.pending_count && unmaps_due());
    ReleaseSRWLockShared(&g_sync.lock);
    return due;
}

// --- uploads -----------------------------------------------------------------------------------------

struct SubresourceCopy {
    u32 mip;
    u32 slice;
    u32 width, height, depth; // in texels, block aligned for the footprint
    u32 dst_y;                // destination Y in texels (non-zero for partial strip uploads)
    u64 row_pitch;
    u64 slice_pitch;
    u64 offset; // in the upload buffer (scratch for detiled, staging for linear_direct)
    // Direct staged-linear source layout (used only when Load::linear_direct is true):
    u64 src_offset;
    u32 src_pitch;
    u32 row_bytes;
    u32 block_rows;
    // Per-subresource source selection for detiled loads (texture_source_plan.h); unused when linear_direct:
    u64 src_addr;   // direct source GPU address of the extent at src_off; 0: staged
    u64 staged_off; // offset in the staging ring of src_off's bytes, or ~0ull when direct
    u64 src_off;    // its group's aligned start, from the texture's start (detile base counts from here)
    u64 src_len;    // its group's length on the lead copy only; 0 on the rest
    u32 mixed;      // detiled: its group's MixedGroup index (several backings), else ~0u
};

// One texture's subresources and where they go in the upload buffer, from `offset` on; with `mapped`
// (reserved textures: per subresource, whether any of its tiles has memory), only those that have.
// False for textures whose desktop format stores texels differently (stand-ins need conversion).
static bool plan_texture(const ConsoleResource* r, const u32* mapped, u64 dirty_subs, SubresourceCopy* copies,
                         u32 capacity, u32* count, u64* offset) {
    const D3D12_RESOURCE_DESC1& d = r->desc;
    FormatInfo console = format_info(d.Format);
    FormatInfo desktop = format_info(format_desktop_resource(d.Format));
    if (!console.bytes_per_element || console.bytes_per_element != desktop.bytes_per_element ||
        console.block_width != desktop.block_width) {
        LOG_W_ONCE("d3d12",
                   "textures of format %d are stored differently on desktop; their contents aren't "
                   "uploaded yet",
                   d.Format);
        return false;
    }
    u32 mips = desktop_mips(r), first = r->first_mip; // desktop mip m is console mip first + m
    u32 slices = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : d.DepthOrArraySize;
    *count = 0;
    for (u32 s = 0; s < slices; s++) {
        for (u32 m = 0; m < mips; m++) {
            u32 sub = s * mips + m;
            if (mapped && !mapped[sub])
                continue;
            if (sub < 64 && !(dirty_subs & (1ull << sub)))
                continue;
            if (*count == capacity)
                return false;
            SubresourceCopy& c = copies[(*count)++];
            u32 w = (u32)(d.Width >> (first + m)), h = d.Height >> (first + m);
            u32 depth =
                d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? d.DepthOrArraySize >> (first + m) : 1;
            w = w ? w : 1;
            h = h ? h : 1;
            depth = depth ? depth : 1;
            u32 bw = (w + console.block_width - 1) / console.block_width;
            u32 bh = (h + console.block_height - 1) / console.block_height;
            c.mip = m;
            c.slice = s;
            c.width = bw * console.block_width;
            c.height = bh * console.block_height;
            c.depth = depth;
            c.dst_y = 0;
            c.row_pitch =
                ALIGN_UP((u64)bw * console.bytes_per_element, (u64)D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            c.slice_pitch = c.row_pitch * bh;
            *offset = ALIGN_UP(*offset, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
            c.offset = *offset;
            *offset += c.slice_pitch * depth;
            c.src_addr = 0;
            c.staged_off = ~0ull;
            c.src_off = 0;
            c.src_len = 0;
            c.mixed = ~0u;
        }
    }
    return true;
}

static ConsoleTextureDesc layout_desc(const D3D12_RESOURCE_DESC1& d) {
    ConsoleTextureDesc t = {};
    t.dimension = d.Dimension;
    t.width = d.Width;
    t.height = d.Height;
    t.depth_or_array_size = d.DepthOrArraySize;
    t.mip_levels = d.MipLevels;
    t.format = d.Format;
    t.sample_count = d.SampleDesc.Count;
    t.layout = d.Layout;
    t.flags = d.Flags;
    return t;
}

// The format buffers copy to plane 0 of a texture in. Formats with stencil have a plane of their own for it,
// so their first one is depth alone.
static DXGI_FORMAT upload_format(DXGI_FORMAT format) {
    DXGI_FORMAT desktop = format_desktop_resource(format);
    return format_info(desktop).kind == FORMAT_KIND_DEPTH_STENCIL ? DXGI_FORMAT_R32_TYPELESS : desktop;
}

static void texture_barrier(ID3D12GraphicsCommandList8* list, ID3D12Resource* texture, bool before_copy,
                            bool dedicated_queue = false) {
    D3D12_TEXTURE_BARRIER b = {};
    if (dedicated_queue) {
        b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
        b.SyncAfter = before_copy ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_NONE;
        b.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
        b.AccessAfter = before_copy ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_NO_ACCESS;
    } else {
        b.SyncBefore = before_copy ? D3D12_BARRIER_SYNC_ALL : D3D12_BARRIER_SYNC_COPY;
        b.SyncAfter = before_copy ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_ALL;
        b.AccessBefore = before_copy ? D3D12_BARRIER_ACCESS_COMMON : D3D12_BARRIER_ACCESS_COPY_DEST;
        b.AccessAfter = before_copy ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_COMMON;
    }
    b.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
    b.LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON;
    b.pResource = texture;
    b.Subresources.IndexOrFirstMipLevel = 0xFFFFFFFF; // all
    D3D12_BARRIER_GROUP g = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    g.pTextureBarriers = &b;
    list->Barrier(1, &g);
}

// Copies from buffers into textures need 512-byte aligned offsets and 256-byte aligned row pitches,
// unless the device lifts that.
static bool unrestricted_copy_pitch() {
    static volatile long s_known = 0; // 1: restricted, 2: unrestricted
    if (!s_known) {
        D3D12_FEATURE_DATA_D3D12_OPTIONS13 o = {};
        bool lifted =
            SUCCEEDED(gpu_device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13, &o, sizeof(o))) &&
            o.UnrestrictedBufferTextureCopyPitchSupported;
        InterlockedExchange(&s_known, lifted ? 2 : 1);
    }
    return s_known == 2;
}

#define TILE_BITMAP_WORDS 64
#define MAX_UPLOADS      256
#define UPLOAD_PARTS      4u   // threads that record a batch at most
#define UPLOAD_PART_MIN   256u // copies worth a thread

// O(1) generation-stamped pointer set for keep_source() under g_sync.lock.
#define SRC_SET_SLOTS 4096u
static ID3D12Resource* s_src_keys[SRC_SET_SLOTS];
static u32 s_src_gen[SRC_SET_SLOTS];
static u32 s_src_epoch = 0;

// O(N) generation-stamped pointer set for duplicate-texture checks under g_sync.lock.
#define DUP_SET_SLOTS 1024u
static ID3D12Resource* s_dup_keys[DUP_SET_SLOTS];
static u32 s_dup_gen[DUP_SET_SLOTS];
static u32 s_dup_epoch = 0;

static u32 ptr_hash(const void* p, u32 mask) {
    return (u32)((((uintptr_t)p >> 4) * 0x9E3779B97F4A7C15ull) >> 32) & mask;
}

static void src_set_insert_locked(ID3D12Resource* resource) {
    for (u32 slot = ptr_hash(resource, SRC_SET_SLOTS - 1);; slot = (slot + 1) & (SRC_SET_SLOTS - 1)) {
        if (s_src_gen[slot] != s_src_epoch) {
            s_src_keys[slot] = resource;
            s_src_gen[slot] = s_src_epoch;
            return;
        }
        if (s_src_keys[slot] == resource)
            return;
    }
}

static void src_set_reset_locked(const TextureUploadSources* sources) {
    if (++s_src_epoch == 0) {
        memset(s_src_gen, 0, sizeof(s_src_gen));
        s_src_epoch = 1;
    }
    for (u32 i = 0; i < sources->count; i++)
        src_set_insert_locked(sources->resources[i]);
}

static void dup_set_begin_locked() {
    if (++s_dup_epoch == 0) {
        memset(s_dup_gen, 0, sizeof(s_dup_gen));
        s_dup_epoch = 1;
    }
}

static bool dup_set_seen_locked(ID3D12Resource* resource) {
    for (u32 slot = ptr_hash(resource, DUP_SET_SLOTS - 1);; slot = (slot + 1) & (DUP_SET_SLOTS - 1)) {
        if (s_dup_gen[slot] != s_dup_epoch) {
            s_dup_keys[slot] = resource;
            s_dup_gen[slot] = s_dup_epoch;
            return false;
        }
        if (s_dup_keys[slot] == resource)
            return true;
    }
}

// Holds a reference to a resource the recorded copies use. False if there is no room for another.
// Sync lock held.
static bool keep_source(TextureUploadSources* sources, ID3D12Resource* resource) {
    for (u32 slot = ptr_hash(resource, SRC_SET_SLOTS - 1);; slot = (slot + 1) & (SRC_SET_SLOTS - 1)) {
        if (s_src_gen[slot] != s_src_epoch) {
            if (sources->count == TEXTURE_UPLOAD_SOURCES - 1)
                return false; // the last entry is for the upload buffer
            resource->AddRef();
            sources->resources[sources->count++] = resource;
            s_src_keys[slot] = resource;
            s_src_gen[slot] = s_src_epoch;
            return true;
        }
        if (s_src_keys[slot] == resource)
            return true;
    }
}

struct LinearMipCopy {
    u32 subresource;
    u32 width, height;
    u32 row_pitch;
    u64 src_offset;         // placement offset in `buffer` (or the load's source)
    u32 dst_y;              // destination Y in texels (non-zero for split run copies)
    u32 dst_x;              // destination X in texels for a row split across runs
    ID3D12Resource* buffer; // per-copy source buffer; null: the load's
};

struct DirectLinearLoad {
    ID3D12Resource* texture;
    ID3D12Resource* src_buffer;
    DXGI_FORMAT format;
    u32 first; // in s_linear_mips
    u32 count;
};

enum class PtDependency { None, Wait, Flush };

// One dirty source requires a flush for the batch, regardless of later clean sources.
static void note_pt_source(PtDependency* dependency, bool needs_flush) {
    if (dependency && *dependency != PtDependency::Flush)
        *dependency = needs_flush ? PtDependency::Flush : PtDependency::Wait;
}

struct LinearMipSpec {
    u32 subresource; // m - first_mip
    u32 width;       // bw * block_width
    u32 height;      // bh * block_height
    u32 src_pitch;   // mip.pitch_bytes
    u32 row_pitch;   // ALIGN_UP(row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
    u32 row_bytes;   // bw * bytes_per_element
    u32 block_rows;  // bh
    u64 src_offset;  // p.base_offset + mip.offset
};

struct LinearPlan {
    u32 layout_gen;
    DXGI_FORMAT desktop_fmt;
    u16 mip_count;
    u8 block_width;
    u8 block_height;
    u8 direct_fail; // layout-invariant failure: 0 (ok), 1 (dim/array), 2 (fmt), 3 (layout), 5 (swizzle/pitch)
    bool staged_ok; // all mips valid for plan_staged_linear
    bool strip_eligible; // layout.mip_levels == 1 && first_mip == 0 && staged_ok
    // Translation through a permanent physical chunk window, cached because those windows live as long
    // as the process. Private windows can be replaced, so they are looked up again on every upload.
    ID3D12Resource* perm_buffer;
    u64 perm_offset;
    u32 perm_win_gen;
    bool has_open_window;
    LinearMipSpec mips[1];
};

// Mixed linear upload planning (plan_copy_from_title_memory): the runs the mixed translation lookup
// returned, their row partitions, and the resulting copies. Under g_sync.lock.
static GpuReadRun s_read_runs[TEXTURE_UPLOAD_SOURCES];
static TxLinearRowRun s_tx_runs[TEXTURE_UPLOAD_SOURCES];
static TxLinearCopy s_run_copies[TEXTURE_UPLOAD_SOURCES]; // one mip's bands, from index 0
// A detile group read from several sources at once (gpu_untile_dispatch_mixed): the shader's run
// cuts and which runs are page-table tiles (the rest are windows), for the upload stats.
struct MixedGroup {
    u32 count;
    u32 pt_mask; // bit i: run i is page-table tiles, else a window
    GpuUntileRun runs[TX_MIXED_RUNS];
};
static_assert(GPU_UNTILE_MIXED_RUNS == TX_MIXED_RUNS, "mixed detile run count");
static MixedGroup s_mixed_groups[MAX_UPLOADS * 16]; // under g_sync.lock
static u32 s_mixed_count;                          // under g_sync.lock
static GpuReadRun s_group_runs[TX_MIXED_RUNS];     // one group's lookup, under g_sync.lock

// Plans a detile group's mixed dispatch: the runs the mixed lookup serves it from (page-table tiles
// that already exist and windows already open), cut at offsets where the group's element reads never
// straddle a run (tx_mixed_runs_plan). False when the group must use the whole-span translation
// instead: no mixed lookup, more than TX_MIXED_RUNS runs, a run whose buffer can't be held for the
// recorded work, a cut a read would straddle, or an addressing the shader's u32 parameters can't take.
// Sync lock held.
static bool plan_mixed_group(const SyncEntry& e, const TxGroup& grp, const TxExtentRef* exts,
                             const SubresourceCopy* copies, u32* out_index, bool* out_flush) {
    if (s_mixed_count >= ARRAY_COUNT(s_mixed_groups))
        return false;
    u32 run_count = 0;
    bool needs_flush = false;
    if (!gpu_translate_current_runs(e.start + grp.off, grp.len, s_group_runs, TX_MIXED_RUNS, &run_count,
                                    &needs_flush) ||
        run_count < 2 || run_count > TX_MIXED_RUNS)
        return false;
    u64 bytes[TX_MIXED_RUNS] = {};
    u64 expect = 0;
    for (u32 i = 0; i < run_count; i++) {
        const GpuReadRun& rr = s_group_runs[i];
        // Only permanent buffers: the dispatch's SRVs must stay valid for the recorded work.
        if (!rr.address.buffer || !rr.address.permanent || !rr.bytes || rr.address.available < rr.bytes ||
            rr.bytes > grp.len - expect)
            return false;
        bytes[i] = rr.bytes;
        expect += rr.bytes;
    }
    if (expect != grp.len)
        return false;
    u32 mips = desktop_mips(e.resource);
    u32 align = 0;
    for (u32 m = grp.begin; m < grp.end; m++) {
        const SubresourceCopy& c = copies[exts[m].copy];
        const ConsoleSubresourceAddressing& a = e.addressing[c.slice * mips + c.mip];
        // Element reads are 4, 8 or 16 bytes (smaller elements read their enclosing dword); the shader
        // picks the run before loading, so cuts are aligned to the widest read and every read starts
        // on a multiple of its own width, keeping each read inside one run. Anything else falls back.
        u32 need = a.bytes_per_element < 4 ? 4 : a.bytes_per_element;
        if (need != 4 && need != 8 && need != 16)
            return false;
        if (a.base < grp.off || a.base - grp.off > 0xFFFFFFFFull || a.slice_stride > 0xFFFFFFFFull)
            return false;
        if ((a.base - grp.off) % need || a.slice_stride % need)
            return false;
        if (a.linear && (a.pitch % need || a.slice_pitch % need))
            return false;
        if (need > align)
            align = need;
    }
    TxMixedRuns plan;
    if (!tx_mixed_runs_plan(bytes, run_count, grp.len, align, &plan))
        return false;
    // The pipeline is made only for a plan already accepted: a setup failure falls back to the
    // whole-span translation instead of recording a dispatch with no pipeline behind it.
    if (!gpu_untile_mixed_ready())
        return false;
    MixedGroup& mg = s_mixed_groups[s_mixed_count];
    mg.count = plan.count;
    mg.pt_mask = 0;
    for (u32 i = 0; i < plan.count; i++) {
        mg.runs[i].source = s_group_runs[i].address.desktop_address;
        mg.runs[i].end = i + 1 < plan.count ? plan.cut[i] : (u32)grp.len;
        if (s_group_runs[i].page_table)
            mg.pt_mask |= 1u << i;
    }
    *out_index = s_mixed_count++;
    if (out_flush)
        *out_flush = needs_flush;
    return true;
}

static void linear_plan_invalidate_mapping(LinearPlan* lp) {
    lp->has_open_window = false;
    lp->perm_buffer = nullptr;
}

// Computes and caches layout-derived linear copy specs on `e` once per console_layout_generation(),
// avoiding repeated 7 KiB ConsoleTextureLayout stack copies and layout-cache locks on hot linear uploads.
// Sync lock held.
static LinearPlan* ensure_linear_plan(SyncEntry& e) {
    u32 gen = console_layout_generation();
    if (e.lin_plan && e.lin_plan->layout_gen == gen)
        return e.lin_plan;
    free(e.lin_plan);
    e.lin_plan = nullptr;

    auto alloc_fail = [&](u8 code) -> LinearPlan* {
        LinearPlan* lp = (LinearPlan*)calloc(1, sizeof(LinearPlan));
        if (!lp)
            return nullptr;
        lp->layout_gen = gen;
        lp->direct_fail = code;
        e.lin_plan = lp;
        return lp;
    };

    const ConsoleResource* r = e.resource;
    const D3D12_RESOURCE_DESC1& d = r->desc;
    if (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || d.DepthOrArraySize != 1)
        return alloc_fail(1);
    DXGI_FORMAT desktop_fmt = format_desktop_resource(d.Format);
    FormatInfo console = format_info(d.Format);
    FormatInfo desktop = format_info(desktop_fmt);
    if (!console.bytes_per_element || console.bytes_per_element != desktop.bytes_per_element ||
        console.block_width != desktop.block_width)
        return alloc_fail(2);
    ConsoleTextureLayout layout;
    if (!console_texture_layout(layout_desc(d), &layout) || layout.plane_count != 1)
        return alloc_fail(3);
    u32 num_mips = layout.mip_levels > r->first_mip ? layout.mip_levels - r->first_mip : 0;
    if (!num_mips)
        return alloc_fail(3);

    usize alloc_size = sizeof(LinearPlan) + (usize)(num_mips - 1) * sizeof(LinearMipSpec);
    LinearPlan* lp = (LinearPlan*)calloc(1, alloc_size);
    if (!lp)
        return nullptr;
    lp->layout_gen = gen;
    lp->desktop_fmt = desktop_fmt;
    lp->mip_count = (u16)num_mips;
    lp->block_width = (u8)console.block_width;
    lp->block_height = (u8)console.block_height;

    const ConsolePlaneLayout& p = layout.planes[0];
    u64 size = e.end - e.start;
    bool unrestricted = unrestricted_copy_pitch();
    bool staged_ok = true;
    u8 direct_fail = 0;
    for (u32 m = r->first_mip; m < layout.mip_levels; m++) {
        const ConsoleMipLayout& mip = p.mips[m];
        u32 w = (u32)(d.Width >> m), h = d.Height >> m;
        u32 bw = ((w ? w : 1) + console.block_width - 1) / console.block_width;
        u32 bh = ((h ? h : 1) + console.block_height - 1) / console.block_height;
        u64 row_bytes = (u64)bw * console.bytes_per_element;
        u64 src_off = p.base_offset + mip.offset;
        if (!console_mode_linear(mip.swizzle_mode)) {
            direct_fail = 5;
            staged_ok = false;
        } else if (!unrestricted && (mip.pitch_bytes % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) != 0) {
            direct_fail = 5;
        }
        if (staged_ok) {
            if (!bh || mip.pitch_bytes < row_bytes ||
                src_off + (u64)(bh - 1) * mip.pitch_bytes + row_bytes > size)
                staged_ok = false;
        }
        LinearMipSpec& ms = lp->mips[m - r->first_mip];
        ms.subresource = m - r->first_mip;
        ms.width = bw * console.block_width;
        ms.height = bh * console.block_height;
        ms.src_pitch = mip.pitch_bytes;
        ms.row_pitch = (u32)ALIGN_UP(row_bytes, (u64)D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        ms.row_bytes = (u32)row_bytes;
        ms.block_rows = bh;
        ms.src_offset = src_off;
    }
    lp->direct_fail = direct_fail;
    lp->staged_ok = staged_ok;
    lp->strip_eligible = layout.mip_levels == 1 && r->first_mip == 0 && staged_ok;
    e.lin_plan = lp;
    return lp;
}

// Plans a linear texture of one array slice to be copied by the GPU straight from title memory through its
// window (batched later so all direct-linear copies in a submission share pre/post barriers). When GPU
// work may have written some of its pages, the mixed lookup first splits it across page-table tiles that
// already exist and windows already open, so one GPU-newer tile doesn't translate (and materialize tiles
// for) the whole span; and when a full translation fails on scattered frames, already-open windows are
// copied directly instead (window-only split) rather than staging the texture.
static bool plan_copy_from_title_memory(SyncEntry& e, u64 size, u32 cur_map_epoch, u32 cur_win_gen,
                                        TextureUploadSources* sources, PtDependency* dependency,
                                        DirectLinearLoad* out, LinearMipCopy* mips_buf, u32 mips_cap,
                                        u32* mips_count, bool* pt_newer_checked_io, bool* pt_has_newer_io,
                                        u8* fail_reason = nullptr, bool* pt_out = nullptr,
                                        u64* served_win_bytes = nullptr, u64* mixed_pt_bytes = nullptr,
                                        u64* mixed_win_bytes = nullptr) {
    auto fail = [&](u8 code) -> bool {
        if (fail_reason)
            *fail_reason = code;
        return false;
    };
    if (served_win_bytes)
        *served_win_bytes = 0;
    if (mixed_pt_bytes)
        *mixed_pt_bytes = 0;
    if (mixed_win_bytes)
        *mixed_win_bytes = 0;
    ConsoleResource* r = e.resource;
    LinearPlan* lp = ensure_linear_plan(e);
    if (!lp)
        return fail(3);
    if (lp->direct_fail)
        return fail(lp->direct_fail);
    u32 num_mips = lp->mip_count;
    if (!num_mips || *mips_count + num_mips > mips_cap)
        return fail(3);

    GpuAddress window = {};
    bool is_pt = false;
    bool pt_needs_flush = false;
    bool have_window = false;
    auto release_win = [&]() {
        if (!window.permanent && window.buffer) {
            window.buffer->Release();
            window.buffer = nullptr;
        }
    };

    // Whether any tile is newer than title memory, which is what makes the whole-span translation below
    // materialize a page-table tile for every page. The caller may already know (its no_direct_fail retry
    // scans once and passes the answer). A window-served range needs the full answer to know the window is
    // safe; without an open window the answer only decides whether to try the mixed lookup first, and a
    // newer tile there always has a mapped page-table page, so the cheap any-tiled test stands in for the
    // full scan (the whole-span translation below scans again when it needs to).
    bool has_newer = false;
    if (*pt_newer_checked_io) {
        has_newer = *pt_has_newer_io;
    } else if (lp->has_open_window || gpu_page_tables_any_tiled(r->gpu_address, size)) {
        has_newer = gpu_page_tables_any_gpu_newer_tile(r->gpu_address, size);
        *pt_newer_checked_io = true;
        *pt_has_newer_io = has_newer;
    }
    if (lp->has_open_window && !has_newer) {
        if (lp->perm_buffer && cur_win_gen && lp->perm_win_gen == cur_win_gen) {
            window.buffer = lp->perm_buffer;
            window.offset = lp->perm_offset;
            window.available = size;
            window.permanent = true;
            have_window = true;
        } else if (gpu_window_find(r->gpu_address, &window)) {
            if (window.available >= size) {
                have_window = true;
                if (window.permanent && cur_win_gen &&
                    map_epoch_now() == cur_map_epoch &&
                    gpu_window_generation() == cur_win_gen) {
                    lp->perm_buffer = window.buffer;
                    lp->perm_offset = window.offset;
                    lp->perm_win_gen = cur_win_gen;
                }
            } else {
                release_win();
            }
        }
    }

    bool unrestricted = unrestricted_copy_pitch();
    // Split direct copies: the run lookup serves copies straight from each run's permanent buffer, so
    // no copy spans a backing boundary. With window_only the lookup also accepts a span held only in
    // already-open windows, where a full direct translation fails on scattered frames; the runs it
    // returns are still classified by their own type below. Only split within rows to avoid
    // materializing tiles for window pages, not to replace a single staged window-only copy.
    auto try_runs = [&](bool window_only) -> bool {
        u32 run_count = 0;
        bool run_flush = false;
        u32 copies_cap = mips_cap - *mips_count;
        // The run buffers are permanent (checked below), so only the destination needs a reference;
        // reserve room for it and the batch's ring buffers like the whole-span path does.
        if (!copies_cap || sources->count + 2 >= TEXTURE_UPLOAD_SOURCES ||
            !gpu_translate_current_runs(r->gpu_address, size, s_read_runs, ARRAY_COUNT(s_read_runs),
                                       &run_count, &run_flush, window_only) ||
            !run_count || run_count > ARRAY_COUNT(s_read_runs))
            return false;
        u64 expect = 0;
        bool runs_ok = true;
        u64 pt_bytes = 0, win_bytes_total = 0;
        for (u32 i = 0; i < run_count; i++) {
            const GpuReadRun& rr = s_read_runs[i];
            if (!rr.address.buffer || !rr.address.permanent || !rr.bytes ||
                rr.address.available < rr.bytes || rr.bytes > size - expect) {
                runs_ok = false;
                break;
            }
            s_tx_runs[i] = {expect, rr.bytes, rr.address.offset};
            if (rr.page_table)
                pt_bytes += rr.bytes;
            else
                win_bytes_total += rr.bytes;
            expect += rr.bytes;
        }
        FormatInfo fmt = format_info(r->desc.Format);
        bool splittable = fmt.kind == FORMAT_KIND_COLOR || fmt.kind == FORMAT_KIND_BLOCK_COMPRESSED;
        u32 split_bytes = pt_bytes && win_bytes_total && splittable ? fmt.bytes_per_element : 0;
        u32 total = 0;
        bool any_pt = false;
        ID3D12Resource* first_buf = nullptr;
        for (u32 k = 0; runs_ok && k < num_mips; k++) {
            const LinearMipSpec& ms = lp->mips[k];
            u32 room = copies_cap - total;
            u32 mcap = room < ARRAY_COUNT(s_run_copies) ? room : ARRAY_COUNT(s_run_copies);
            u32 n = 0;
            if (!mcap || !tx_linear_plan_rows(s_tx_runs, run_count, ms.src_offset, ms.src_pitch,
                                              ms.row_bytes, ms.block_rows, unrestricted, s_run_copies,
                                              mcap, &n, split_bytes)) {
                runs_ok = false;
                break;
            }
            for (u32 c = 0; c < n; c++) {
                const TxLinearCopy& rc = s_run_copies[c];
                const GpuReadRun& rr = s_read_runs[rc.run];
                if (!first_buf)
                    first_buf = rr.address.buffer;
                mips_buf[*mips_count + total + c] = {
                    ms.subresource, rc.width_bytes / fmt.bytes_per_element * lp->block_width,
                    rc.rows * lp->block_height, ms.src_pitch, rc.place, rc.y0 * lp->block_height,
                    rc.x_bytes / fmt.bytes_per_element * lp->block_width, rr.address.buffer};
                if (rr.page_table)
                    any_pt = true;
            }
            total += n;
        }
        if (!runs_ok || expect != size || !total)
            return false;
        u64 unused;
        ID3D12Resource* texture = console_resource_desktop(r, &unused, GPU_READ);
        if (!texture)
            return false;
        keep_source(sources, texture);
        if (any_pt)
            note_pt_source(dependency, run_flush);
        if (pt_out)
            *pt_out = any_pt; // stats count on Close success, not at plan time (see rollback)
        // Classify by the runs actually returned: a span served only by windows is a window-only
        // span; any page-table run makes it mixed. Lengths are each run's extent in the span.
        if (pt_bytes == 0) {
            if (served_win_bytes)
                *served_win_bytes = win_bytes_total;
        } else {
            if (mixed_pt_bytes)
                *mixed_pt_bytes = pt_bytes;
            if (mixed_win_bytes)
                *mixed_win_bytes = win_bytes_total;
        }
        *out = {texture, first_buf, lp->desktop_fmt, *mips_count, total};
        *mips_count += total;
        return true;
    };

    if (!have_window && has_newer && try_runs(false))
        return true;

    if (!have_window) {
        if (!gpu_translate_current(r->gpu_address, size, &window, &is_pt, false, &pt_needs_flush)) {
            lp->has_open_window = false;
            lp->perm_buffer = nullptr;
            // Scattered frames: already-open windows can still be copied directly, one band per
            // window run, instead of staging the whole texture.
            if (try_runs(true))
                return true;
            return fail(4); // not one block of memory for the GPU
        }
        if (!is_pt && cur_map_epoch && cur_win_gen &&
            map_epoch_now() == cur_map_epoch &&
            gpu_window_generation() == cur_win_gen) {
            lp->has_open_window = true;
            lp->perm_win_gen = cur_win_gen;
            if (window.permanent) {
                lp->perm_buffer = window.buffer;
                lp->perm_offset = window.offset;
            } else {
                lp->perm_buffer = nullptr;
                lp->perm_offset = 0;
            }
        } else if (is_pt) {
            lp->has_open_window = false;
            lp->perm_buffer = nullptr;
        }
    }

    if (!unrestricted) {
        for (u32 k = 0; k < num_mips; k++) {
            u64 at = window.offset + lp->mips[k].src_offset;
            if ((at % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT) != 0) {
                release_win();
                return fail(5);
            }
        }
    }
    u64 unused;
    ID3D12Resource* texture = console_resource_desktop(r, &unused, GPU_READ);
    if (!texture || sources->count + 2 >= TEXTURE_UPLOAD_SOURCES) {
        release_win();
        return fail(6);
    }
    if (is_pt)
        note_pt_source(dependency, pt_needs_flush);
    if (pt_out)
        *pt_out = is_pt; // stats count on Close success, not at plan time (see rollback)
    ID3D12Resource* src_buffer = window.buffer;
    keep_source(sources, src_buffer);
    release_win(); // keep_source holds its own reference
    keep_source(sources, texture);
    u32 first = *mips_count;
    for (u32 k = 0; k < num_mips; k++) {
        const LinearMipSpec& ms = lp->mips[k];
        mips_buf[(*mips_count)++] = {ms.subresource, ms.width, ms.height, ms.src_pitch,
                                     window.offset + ms.src_offset};
    }
    *out = {texture, src_buffer, lp->desktop_fmt, first, num_mips};
    return true;
}

// Plans a staged direct-linear copy (staging ring -> texture via CopyTextureRegion, bypassing scratch ring
// and GPU compute untile) for a single-slice linear texture whose pages aren't contiguous in one GPU window.
// When `e.loaded` and `dirty_strips` is a strict subset of a strip-watched single-mip texture, only the
// block rows overlapping dirty strips are staged and copied at `dst_y`.
static bool plan_staged_linear(SyncEntry& e, u64 dirty_strips, SubresourceCopy* copies, u32 cap, u32* count,
                               u64* staged_offset) {
    const ConsoleResource* r = e.resource;
    if (!e.linear || r->reserved)
        return false;
    const LinearPlan* lp = ensure_linear_plan(e);
    if (!lp || !lp->staged_ok || !lp->mip_count)
        return false;
    u64 size = e.end - e.start;
    u64 off = *staged_offset;
    u32 n = 0;

    if (e.loaded && e.strip_count > 0 && dirty_strips != ~0ull && lp->strip_eligible) {
        const LinearMipSpec& ms = lp->mips[0];
        u64 mip_base = ms.src_offset;
        u64 all_mask = e.strip_count >= 64 ? ~0ull : ((1ull << e.strip_count) - 1ull);
        u64 m = dirty_strips & all_mask;
        if (m && m != all_mask) {
            u32 runs_lo[LINEAR_MAX_STRIPS];
            u32 runs_hi[LINEAR_MAX_STRIPS];
            u32 run_n = 0;
            u64 mip_span_end = mip_base + (u64)ms.block_rows * ms.src_pitch;
            u32 s = 0;
            while (s < e.strip_count) {
                if (!((m >> s) & 1ull)) {
                    s++;
                    continue;
                }
                u32 s_lo = s;
                while (s < e.strip_count && ((m >> s) & 1ull))
                    s++;
                u32 s_hi = s;
                u64 b_lo = (u64)s_lo << e.strip_shift;
                u64 b_hi = (u64)s_hi << e.strip_shift;
                if (b_hi > size)
                    b_hi = size;
                if (b_lo < mip_base)
                    b_lo = mip_base;
                if (b_hi > mip_span_end)
                    b_hi = mip_span_end;
                if (b_lo >= b_hi)
                    continue;
                u32 y_first = (u32)((b_lo - mip_base) / ms.src_pitch);
                u32 y_last = (u32)((b_hi - mip_base + ms.src_pitch - 1) / ms.src_pitch);
                if (y_last > ms.block_rows)
                    y_last = ms.block_rows;
                if (y_first >= y_last)
                    continue;
                if (run_n && y_first <= runs_hi[run_n - 1]) {
                    if (y_last > runs_hi[run_n - 1])
                        runs_hi[run_n - 1] = y_last;
                } else {
                    runs_lo[run_n] = y_first;
                    runs_hi[run_n] = y_last;
                    run_n++;
                }
            }
            if (run_n > 0 && run_n <= cap) {
                for (u32 i = 0; i < run_n; i++) {
                    u32 y0 = runs_lo[i], y1 = runs_hi[i];
                    u32 rows = y1 - y0;
                    off = ALIGN_UP(off, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                    SubresourceCopy& c = copies[n++];
                    c.mip = 0;
                    c.slice = 0;
                    c.width = ms.width;
                    c.height = rows * lp->block_height;
                    c.depth = 1;
                    c.dst_y = y0 * lp->block_height;
                    c.row_pitch = ms.row_pitch;
                    c.slice_pitch = (u64)ms.row_pitch * rows;
                    c.offset = off;
                    c.src_offset = mip_base + (u64)y0 * ms.src_pitch;
                    c.src_pitch = ms.src_pitch;
                    c.row_bytes = ms.row_bytes;
                    c.block_rows = rows;
                    off += c.slice_pitch;
                }
                *count = n;
                *staged_offset = ALIGN_UP(off, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                return true;
            }
        }
    }

    if (lp->mip_count > cap)
        return false;
    for (u32 k = 0; k < lp->mip_count; k++) {
        const LinearMipSpec& ms = lp->mips[k];
        off = ALIGN_UP(off, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        SubresourceCopy& c = copies[n++];
        c.mip = ms.subresource;
        c.slice = 0;
        c.width = ms.width;
        c.height = ms.height;
        c.depth = 1;
        c.dst_y = 0;
        c.row_pitch = ms.row_pitch;
        c.slice_pitch = (u64)ms.row_pitch * ms.block_rows;
        c.offset = off;
        c.src_offset = ms.src_offset;
        c.src_pitch = ms.src_pitch;
        c.row_bytes = ms.row_bytes;
        c.block_rows = ms.block_rows;
        c.mixed = ~0u;
        off += c.slice_pitch;
    }
    *count = n;
    *staged_offset = ALIGN_UP(off, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    return true;
}

static D3D12_TEXTURE_BARRIER s_lin_barriers[MAX_UPLOADS]; // under g_sync.lock

static void emit_direct_linear_copies(ID3D12GraphicsCommandList8* list, const DirectLinearLoad* loads,
                                      u32 count, const LinearMipCopy* mips, bool dedicated_queue,
                                      bool more_loads) {
    if (!count)
        return;
    bool has_dup_tex = false;
    if (count > 1) {
        dup_set_begin_locked();
        for (u32 i = 0; i < count; i++) {
            if (dup_set_seen_locked(loads[i].texture)) {
                has_dup_tex = true;
                break;
            }
        }
    }
    if (!has_dup_tex) {
        D3D12_BARRIER_SYNC pre_sync = dedicated_queue ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_ALL;
        D3D12_BARRIER_ACCESS pre_access =
            dedicated_queue ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_COMMON;
        D3D12_TEXTURE_BARRIER* barriers = s_lin_barriers;
        for (u32 i = 0; i < count; i++) {
            D3D12_TEXTURE_BARRIER& b = barriers[i];
            b = {};
            b.SyncBefore = pre_sync;
            b.SyncAfter = D3D12_BARRIER_SYNC_COPY;
            b.AccessBefore = pre_access;
            b.AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST;
            b.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
            b.LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON;
            b.pResource = loads[i].texture;
            b.Subresources.IndexOrFirstMipLevel = 0xFFFFFFFF;
        }
        D3D12_BARRIER_GROUP grp = {D3D12_BARRIER_TYPE_TEXTURE, count};
        grp.pTextureBarriers = barriers;
        list->Barrier(1, &grp);

        for (u32 i = 0; i < count; i++) {
            const DirectLinearLoad& ld = loads[i];
            for (u32 k = 0; k < ld.count; k++) {
                const LinearMipCopy& mc = mips[ld.first + k];
                D3D12_TEXTURE_COPY_LOCATION dst = {ld.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                dst.SubresourceIndex = mc.subresource;
                D3D12_TEXTURE_COPY_LOCATION src = {mc.buffer ? mc.buffer : ld.src_buffer,
                                                   D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
                src.PlacedFootprint.Offset = mc.src_offset;
                src.PlacedFootprint.Footprint = {ld.format, mc.width, mc.height, 1, mc.row_pitch};
                list->CopyTextureRegion(&dst, mc.dst_x, mc.dst_y, 0, &src, nullptr);
            }
        }

        D3D12_BARRIER_SYNC post_sync = !dedicated_queue
                                           ? D3D12_BARRIER_SYNC_ALL
                                           : (more_loads ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_NONE);
        D3D12_BARRIER_ACCESS post_access =
            !dedicated_queue ? D3D12_BARRIER_ACCESS_COMMON
                             : (more_loads ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_NO_ACCESS);
        for (u32 i = 0; i < count; i++) {
            D3D12_TEXTURE_BARRIER& b = barriers[i];
            b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
            b.SyncAfter = post_sync;
            b.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
            b.AccessAfter = post_access;
        }
        list->Barrier(1, &grp);
    } else {
        for (u32 i = 0; i < count; i++) {
            const DirectLinearLoad& ld = loads[i];
            texture_barrier(list, ld.texture, true, dedicated_queue);
            for (u32 k = 0; k < ld.count; k++) {
                const LinearMipCopy& mc = mips[ld.first + k];
                D3D12_TEXTURE_COPY_LOCATION dst = {ld.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                dst.SubresourceIndex = mc.subresource;
                D3D12_TEXTURE_COPY_LOCATION src = {mc.buffer ? mc.buffer : ld.src_buffer,
                                                   D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
                src.PlacedFootprint.Offset = mc.src_offset;
                src.PlacedFootprint.Footprint = {ld.format, mc.width, mc.height, 1, mc.row_pitch};
                list->CopyTextureRegion(&dst, mc.dst_x, mc.dst_y, 0, &src, nullptr);
            }
            texture_barrier(list, ld.texture, false, dedicated_queue);
        }
    }
}

// Console layouts whose addressing was checked against the layout (see
// console_subresource_addressing): textures described the same way skip the check.
#define CHECKED_LAYOUTS 4096
static u64 g_checked[CHECKED_LAYOUTS]; // hashes of descriptions; under g_sync.lock

// Immutable addressing/extent templates keyed by (ConsoleTextureDesc, first_mip, subresources, layout_gen),
// eliminating repeated addrlib + malloc/free churn across textures sharing the same shape. Under g_sync.lock.
struct AddrTemplateKey {
    u32 dimension;
    u64 width;
    u32 height;
    u32 depth_or_array_size;
    u32 mip_levels;
    DXGI_FORMAT format;
    u32 sample_count;
    u32 layout;
    u32 flags;
    u32 first_mip;
    u32 subresources;
    u32 layout_gen;
};

struct TileTemplate;

struct AddrTemplateEntry {
    AddrTemplateKey key;
    ConsoleSubresourceAddressing* addressing;
    SubresourceExtent* extents;
    TileTemplate* tile_tmpl;
    bool valid;
    bool tile_tmpl_failed;
    AddrTemplateEntry* next;
};

#define ADDR_CACHE_BUCKETS 4096u
#define ADDR_CACHE_MAX     4096u

static struct {
    AddrTemplateEntry* buckets[ADDR_CACHE_BUCKETS];
    u32 count;
} g_addr_cache;

static u64 hash_u64_mix(u64 h, u64 v) {
    h ^= v;
    h *= 0x100000001b3ull;
    return h;
}

static u64 desc_hash(const ConsoleTextureDesc& t) {
    u64 h = 0xcbf29ce484222325ull;
    h = hash_u64_mix(h, t.dimension);
    h = hash_u64_mix(h, t.width);
    h = hash_u64_mix(h, ((u64)t.height << 32) | t.depth_or_array_size);
    h = hash_u64_mix(h, ((u64)t.mip_levels << 32) | (u32)t.format);
    h = hash_u64_mix(h, ((u64)t.sample_count << 32) | t.layout);
    h = hash_u64_mix(h, t.flags);
    return h | 1;
}

static u64 addr_template_hash(const AddrTemplateKey& k) {
    u64 h = 0xcbf29ce484222325ull;
    h = hash_u64_mix(h, k.dimension);
    h = hash_u64_mix(h, k.width);
    h = hash_u64_mix(h, ((u64)k.height << 32) | k.depth_or_array_size);
    h = hash_u64_mix(h, ((u64)k.mip_levels << 32) | (u32)k.format);
    h = hash_u64_mix(h, ((u64)k.sample_count << 32) | k.layout);
    h = hash_u64_mix(h, ((u64)k.flags << 32) | k.first_mip);
    h = hash_u64_mix(h, ((u64)k.subresources << 32) | k.layout_gen);
    return h;
}

static bool addr_template_equal(const AddrTemplateKey& a, const AddrTemplateKey& b) {
    return a.dimension == b.dimension && a.width == b.width && a.height == b.height &&
           a.depth_or_array_size == b.depth_or_array_size && a.mip_levels == b.mip_levels &&
           a.format == b.format && a.sample_count == b.sample_count && a.layout == b.layout &&
           a.flags == b.flags && a.first_mip == b.first_mip && a.subresources == b.subresources &&
           a.layout_gen == b.layout_gen;
}

// The addressing of every subresource of a texture, in plan order (slice by slice, mip by mip);
// nullptr (logged) if its layout can't be detiled.
static ConsoleSubresourceAddressing* make_addressing(const ConsoleResource* r, u32 count,
                                                     SubresourceExtent** extents_out, bool* owned_out,
                                                     AddrTemplateEntry** entry_out = nullptr) {
    *owned_out = false;
    if (entry_out)
        *entry_out = nullptr;
    ConsoleTextureDesc t = layout_desc(r->desc);
    AddrTemplateKey key = {};
    key.dimension = t.dimension;
    key.width = t.width;
    key.height = t.height;
    key.depth_or_array_size = t.depth_or_array_size;
    key.mip_levels = t.mip_levels;
    key.format = t.format;
    key.sample_count = t.sample_count;
    key.layout = t.layout;
    key.flags = t.flags;
    key.first_mip = r->first_mip;
    key.subresources = count;
    key.layout_gen = console_layout_generation();
    u32 bucket = (u32)(addr_template_hash(key) >> 32) & (ADDR_CACHE_BUCKETS - 1);
    for (AddrTemplateEntry* e = g_addr_cache.buckets[bucket]; e; e = e->next) {
        if (addr_template_equal(e->key, key)) {
            *extents_out = e->extents;
            *owned_out = false;
            if (entry_out)
                *entry_out = e->valid ? e : nullptr;
            return e->valid ? e->addressing : nullptr;
        }
    }

    ConsoleTextureLayout layout;
    if (!console_texture_layout(t, &layout))
        return nullptr;
    ConsoleSubresourceAddressing* a = (ConsoleSubresourceAddressing*)malloc(count * sizeof(*a));
    if (!a)
        return nullptr;
    u64 h = desc_hash(t);
    u32 slot = (u32)(h >> 40) % CHECKED_LAYOUTS;
    bool checked = g_checked[slot] == h;
    u32 first = r->first_mip, mips = layout.mip_levels - first; // per desktop subresource
    bool ok = true;
    for (u32 i = 0; i < count; i++) {
        // Each mip of the first slice is checked once per kind of texture.
        bool check = !checked && i < mips;
        if (!console_subresource_addressing(t, layout, 0, first + i % mips, i / mips, &a[i], check)) {
            LOG_W_ONCE("d3d12", "textures of format %d in layout 0x%x can't be detiled; they get no contents",
                       t.format, t.layout);
            ok = false;
            break;
        }
    }
    if (!ok) {
        free(a);
        if (g_addr_cache.count < ADDR_CACHE_MAX) {
            AddrTemplateEntry* entry = (AddrTemplateEntry*)malloc(sizeof(AddrTemplateEntry));
            if (entry) {
                *entry = {key, nullptr, nullptr, nullptr, false, false, g_addr_cache.buckets[bucket]};
                g_addr_cache.buckets[bucket] = entry;
                g_addr_cache.count++;
            }
        }
        return nullptr;
    }
    g_checked[slot] = h;
    SubresourceExtent* ext = (SubresourceExtent*)malloc(count * sizeof(*ext));
    if (ext) {
        for (u32 i = 0; i < count; i++)
            console_subresource_extent(a[i], &ext[i].start, &ext[i].end);
    }
    if (g_addr_cache.count < ADDR_CACHE_MAX) {
        AddrTemplateEntry* entry = (AddrTemplateEntry*)malloc(sizeof(AddrTemplateEntry));
        if (entry) {
            *entry = {key, a, ext, nullptr, true, false, g_addr_cache.buckets[bucket]};
            g_addr_cache.buckets[bucket] = entry;
            g_addr_cache.count++;
            *extents_out = ext;
            *owned_out = false;
            if (entry_out)
                *entry_out = entry;
            return a;
        }
    }
    *extents_out = ext;
    *owned_out = true;
    return a;
}

// --- tiles of reserved textures ----------------------------------------------------------------------
//
// A reserved texture's tiles are mapped in groups, each while the title memory its texels come from is
// mapped: a tile of a mip laid out in 64 KiB blocks of the tile's shape reads one page, a tile of
// another mip (small ones, those in the console's mip tail) reads the mip's memory as a whole, and the
// tiles of a slice's packed mips, which desktop D3D12 maps together, read those of all of them.

#define TILE_GROUP_MAPPED        1u
#define TILE_GROUP_UNMAP_PENDING 2u

struct TileGroupTemplate {
    D3D12_TILED_RESOURCE_COORDINATE at; // its first tile
    u32 count;                          // 1, or the tiles of a slice's packed mips
    u32 first;                          // its tiles in TextureTiles::tiles
    u64 source;                         // title memory its texels come from, from the texture's start
    u64 source_size;
};

struct TileTemplate {
    u32 group_count;
    u32 total_tiles;
    u32 mips;
    u32 standard_mips; // the desktop texture's: the mips after them are packed
    D3D12_TILE_SHAPE tile_shape;
    TileGroupTemplate groups[1];
};

struct TextureTiles {
    const TileTemplate* tmpl; // cached in AddrTemplateEntry (shared) or owned when tmpl_owned is true
    bool tmpl_owned;
    u32 group_count;
    u32 mips;
    u32 standard_mips; // the desktop texture's: the mips after them are packed
    D3D12_TILE_SHAPE tile_shape;
    u32* tiles;      // per tile: the pool tile of a mapped group, GPU_NO_TILE otherwise
    u32* mapped;     // per subresource: how many of its groups are mapped
    u8* group_flags; // per group: TILE_GROUP_MAPPED | TILE_GROUP_UNMAP_PENDING
    void* coverage;  // cached page bitmap after group_flags[], compared bytewise (may be unaligned)
};

// Tiles a texture lets go of: still mapped until the tile queue runs the unmapping just added, so they go
// back to the pool once that is counted (submit_tile_changes). Sync lock held.
static void add_freed(const u32* tiles, u32 count) {
    if (g_sync.freed_count + count > g_sync.freed_capacity) {
        u32 capacity = g_sync.freed_capacity ? g_sync.freed_capacity : 256;
        while (capacity < g_sync.freed_count + count)
            capacity *= 2;
        u32* grown = (u32*)realloc(g_sync.freed, capacity * sizeof(u32));
        if (!grown) {
            LOG_E_ONCE("d3d12", "out of memory freeing texture tiles; some are lost");
            return; // lost rather than handed out while work may write them
        }
        g_sync.freed = grown;
        g_sync.freed_capacity = capacity;
    }
    memcpy(g_sync.freed + g_sync.freed_count, tiles, count * sizeof(u32));
    g_sync.freed_count += count;
}

static void free_tiles(TextureTiles* t) {
    if (!t)
        return;
    for (u32 i = 0; i < t->group_count; i++)
        if (t->group_flags[i] & TILE_GROUP_MAPPED)
            gpu_tiles_free(GPU_TILE_DOMAIN_TEXTURE, t->tmpl->groups[i].count,
                           &t->tiles[t->tmpl->groups[i].first]);
    if (t->tmpl_owned)
        free((void*)t->tmpl);
    free(t);
}

// The title memory of a subresource as a whole: [start, end) from the texture's start.
static void subresource_memory(const ConsolePlaneLayout& p, u32 mip, u32 slice, u64* start, u64* end) {
    *start = console_subresource_start(p, mip, slice);
    *end = *start + p.mips[mip].size;
}

// Builds the immutable tile-group template for a reserved texture shape (cached in AddrTemplateEntry).
static TileTemplate* build_tile_template(const SyncEntry& e, ID3D12Resource* texture) {
    const D3D12_RESOURCE_DESC1& d = e.resource->desc;
    u32 mips = desktop_mips(e.resource), base_mip = e.resource->first_mip; // desktop mip m: console base_mip + m
    u32 slices = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : d.DepthOrArraySize;
    u32 subresources = mips * slices;
    ConsoleTextureLayout layout;
    D3D12_SUBRESOURCE_TILING stack_tilings[32];
    D3D12_SUBRESOURCE_TILING* tilings =
        subresources <= ARRAY_COUNT(stack_tilings)
            ? stack_tilings
            : (D3D12_SUBRESOURCE_TILING*)malloc(subresources * sizeof(*tilings));
    auto free_tilings = [&]() {
        if (tilings != stack_tilings)
            free(tilings);
    };
    if (!tilings || !console_texture_layout(layout_desc(d), &layout) || layout.plane_count != 1) {
        free_tilings();
        LOG_W_ONCE("d3d12", "a reserved texture (format %d) can't have its tiles mapped; it reads zeros",
                   d.Format);
        return nullptr;
    }
    const ConsolePlaneLayout& p = layout.planes[0];
    UINT total = 0, tiling_count = subresources;
    D3D12_PACKED_MIP_INFO packed = {};
    D3D12_TILE_SHAPE shape = {};
    gpu_device()->GetResourceTiling(texture, &total, &packed, &shape, &tiling_count, 0, tilings);
    u32 standard = packed.NumStandardMips < mips ? packed.NumStandardMips : mips;
    u32 group_count = 0;
    for (u32 s = 0; s < slices; s++) {
        for (u32 m = 0; m < standard; m++) {
            const D3D12_SUBRESOURCE_TILING& st = tilings[s * mips + m];
            group_count += st.WidthInTiles * st.HeightInTiles * st.DepthInTiles;
        }
        group_count += standard < mips ? 1 : 0;
    }
    usize tmpl_size = sizeof(TileTemplate) + (group_count ? group_count - 1 : 0) * sizeof(TileGroupTemplate);
    TileTemplate* tmpl = (TileTemplate*)malloc(tmpl_size);
    if (!tmpl) {
        free_tilings();
        LOG_E("d3d12", "out of memory for the tiles of a texture at 0x%llx", e.start);
        return nullptr;
    }
    tmpl->group_count = group_count;
    tmpl->total_tiles = total;
    tmpl->mips = mips;
    tmpl->standard_mips = standard;
    tmpl->tile_shape = shape;

    // The tile's shape in elements.
    FormatInfo f = format_info(d.Format);
    u32 tw = shape.WidthInTexels / (f.block_width ? f.block_width : 1);
    u32 th = shape.HeightInTexels / (f.block_height ? f.block_height : 1);
    u32 td = shape.DepthInTexels;
    u32 g = 0, first = 0;
    for (u32 s = 0; s < slices; s++) {
        for (u32 m = 0; m < standard; m++) {
            u32 sub = s * mips + m;
            const D3D12_SUBRESOURCE_TILING& st = tilings[sub];
            const ConsoleSubresourceAddressing& a = e.addressing[sub];
            bool paged = !a.linear && a.block_bytes_shift == 16 && (1u << a.block_shift[0]) == tw &&
                         (1u << a.block_shift[1]) == th && (1u << a.block_shift[2]) == td &&
                         !p.mips[base_mip + m].in_mip_tail;
            u64 whole_start, whole_end;
            subresource_memory(p, base_mip + m, s, &whole_start, &whole_end);
            for (u32 z = 0; z < st.DepthInTiles; z++) {
                for (u32 y = 0; y < st.HeightInTiles; y++) {
                    for (u32 x = 0; x < st.WidthInTiles; x++) {
                        TileGroupTemplate& tg = tmpl->groups[g++];
                        tg.at = {x, y, z, sub};
                        tg.count = 1;
                        tg.first = first++;
                        if (paged) {
                            u64 at = console_subresource_offset(a, x * tw, y * th, z * td);
                            tg.source = ALIGN_DOWN(at, GPU_TILE_SIZE);
                            tg.source_size = GPU_TILE_SIZE;
                        } else {
                            tg.source = whole_start;
                            tg.source_size = whole_end - whole_start;
                        }
                    }
                }
            }
        }
        if (standard < mips) {
            u64 lo = ~0ull, hi = 0;
            for (u32 m = standard; m < mips; m++) {
                u64 start, end;
                subresource_memory(p, base_mip + m, s, &start, &end);
                lo = start < lo ? start : lo;
                hi = end > hi ? end : hi;
            }
            TileGroupTemplate& tg = tmpl->groups[g++];
            tg.at = {0, 0, 0, s * mips + standard};
            tg.count = packed.NumTilesForPackedMips;
            tg.first = first;
            tg.source = lo;
            tg.source_size = hi - lo;
            first += packed.NumTilesForPackedMips;
        }
    }
    free_tilings();
    if (first > total) {
        LOG_E("d3d12", "tiles of a texture at 0x%llx don't add up (%u of %u)", e.start, first, total);
        free(tmpl);
        return nullptr;
    }
    return tmpl;
}

// The tile groups of a reserved texture, none mapped yet; nullptr (logged) if it can't have any.
static TextureTiles* make_tiles(SyncEntry& e, ID3D12Resource* texture) {
    const TileTemplate* tmpl = e.addr_entry ? e.addr_entry->tile_tmpl : nullptr;
    bool owned = false;
    if (!tmpl) {
        if (e.addr_entry && e.addr_entry->tile_tmpl_failed)
            return nullptr;
        TileTemplate* built = build_tile_template(e, texture);
        if (!built) {
            if (e.addr_entry)
                e.addr_entry->tile_tmpl_failed = true;
            return nullptr;
        }
        if (e.addr_entry) {
            e.addr_entry->tile_tmpl = built;
        } else {
            owned = true;
        }
        tmpl = built;
    }
    const D3D12_RESOURCE_DESC1& d = e.resource->desc;
    u32 slices = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : d.DepthOrArraySize;
    u32 subresources = tmpl->mips * slices;
    u64 pages = ((e.end - 1) >> MEM_PAGE_SHIFT) - (e.start >> MEM_PAGE_SHIFT) + 1;
    usize coverage_bytes = pages <= TILE_BITMAP_WORDS * 64 ? ((pages + 63) / 64) * sizeof(u64) : 0;
    usize size = sizeof(TextureTiles) + (usize)(tmpl->total_tiles + subresources) * sizeof(u32) +
                 (usize)tmpl->group_count + coverage_bytes;
    TextureTiles* t = (TextureTiles*)malloc(size);
    if (!t) {
        if (owned)
            free((void*)tmpl);
        LOG_E("d3d12", "out of memory for the tiles of a texture at 0x%llx", e.start);
        return nullptr;
    }
    t->tmpl = tmpl;
    t->tmpl_owned = owned;
    t->group_count = tmpl->group_count;
    t->mips = tmpl->mips;
    t->standard_mips = tmpl->standard_mips;
    t->tile_shape = tmpl->tile_shape;
    t->tiles = (u32*)(t + 1);
    t->mapped = t->tiles + tmpl->total_tiles;
    t->group_flags = (u8*)(t->mapped + subresources);
    t->coverage = t->group_flags + tmpl->group_count;
    memset(t->tiles, 0xff, (usize)tmpl->total_tiles * sizeof(u32));
    memset(t->mapped, 0, (usize)subresources * sizeof(u32));
    memset(t->group_flags, 0, (usize)tmpl->group_count);
    return t;
}

// Tile mapping changes of one texture, gathered into few UpdateTileMappings calls.
#define TILE_BATCH 256
static_assert(COMPACT_BUF_TILES == TILE_BATCH, "compaction buffers must hold one full tile batch");

struct TileBatch {
    ID3D12Heap* heap; // the heap of every range; nullptr: unmapping
    u32 regions;
    u32 ranges;
    u32 tiles;
    D3D12_TILED_RESOURCE_COORDINATE at[TILE_BATCH];
    D3D12_TILE_REGION_SIZE sizes[TILE_BATCH];
    UINT offsets[TILE_BATCH];
    UINT counts[TILE_BATCH];
};

static TileBatch s_map_batch, s_unmap_batch; // under g_sync.lock

// Changes the tile mappings gathered in `b` on the tile queue. Sync lock held.
static void flush_tiles(ID3D12Resource* texture, TileBatch* b) {
    if (!b->regions)
        return;
    ID3D12CommandQueue* queue = g_sync.tile_queue;
    g_sync.tiles_changed = true;
    if (b->heap) {
        queue->UpdateTileMappings(texture, b->regions, b->at, b->sizes, b->heap, b->ranges, nullptr,
                                  b->offsets, b->counts, D3D12_TILE_MAPPING_FLAG_NONE);
    } else {
        D3D12_TILE_RANGE_FLAGS null_range = D3D12_TILE_RANGE_FLAG_NULL;
        UINT count = b->tiles;
        queue->UpdateTileMappings(texture, b->regions, b->at, b->sizes, nullptr, 1, &null_range, nullptr,
                                  &count, D3D12_TILE_MAPPING_FLAG_NONE);
    }
    b->regions = b->ranges = b->tiles = 0;
}

// Adds a group to a batch: mapped to `tiles` of `heap`, or unmapped (heap nullptr). The tiles of all
// regions go to those of all ranges in order, so tiles following each other in a heap share a range.
static void add_group(ID3D12Resource* texture, TileBatch* b, ID3D12Heap* heap, const TileGroupTemplate& g,
                      const u32* tiles) {
    if (b->regions && (b->heap != heap || b->regions == TILE_BATCH || b->ranges + g.count > TILE_BATCH))
        flush_tiles(texture, b);
    b->heap = heap;
    b->at[b->regions] = g.at;
    b->sizes[b->regions] = {g.count, FALSE, 0, 0, 0};
    b->regions++;
    b->tiles += g.count;
    for (u32 i = 0; heap && i < g.count; i++) {
        u32 offset = gpu_tile_offset(tiles[i]);
        if (b->ranges && b->offsets[b->ranges - 1] + b->counts[b->ranges - 1] == offset) {
            b->counts[b->ranges - 1]++;
        } else {
            b->offsets[b->ranges] = offset;
            b->counts[b->ranges] = 1;
            b->ranges++;
        }
    }
}

#ifdef SLUDGE_ON_TAKEN_TEST
// Test-only injection (single-thread child): the allocation that fails next: 1 pending-unmap list,
// 2 its tile array, 3 a group's texture tiles.
static int g_test_oom_at = 0;
#endif

static void* sync_realloc(void* p, usize bytes, int at) {
#ifdef SLUDGE_ON_TAKEN_TEST
    if (g_test_oom_at == at)
        return nullptr;
#else
    (void)at;
#endif
    return realloc(p, bytes);
}

// A group is mapped whole or not at all: leaving it unmapped would show zeros without telling anyone,
// and a submission has no error channel.
static void required_tiles(u32 count, u64 start, u32* tiles) {
    if (count > TILE_BATCH)
        FATAL("a tile group of %u tiles at 0x%llx exceeds one mapping batch (%u)", count, start,
              (u32)TILE_BATCH);
    bool oom = false;
#ifdef SLUDGE_ON_TAKEN_TEST
    oom = g_test_oom_at == 3;
#endif
    if (oom || !gpu_tiles_alloc(GPU_TILE_DOMAIN_TEXTURE, count, tiles))
        FATAL("out of video memory mapping %u tiles for the texture at 0x%llx", count, start);
}

// A group whose title memory went away: the title orders such changes (ClearPageMappings,
// CopyPageMappings) after its earlier work, which may still sample the texture there. So its tiles stay
// mapped until the work counted until now (`point`, one per texture update) finished, and are unmapped
// then (issue_unmaps), on the tile queue like every mapping change: the tile queue itself never waits for
// title queues. Later work reads the old texels meanwhile, where the console would read memory the title
// no longer uses. Sync lock held. Stops the process if the bookkeeping runs out of memory: unmapping now
// would let that work read zeros, and there is no error channel on a submission.
static void defer_unmap(ID3D12Resource* texture, const TileGroupTemplate& g, const u32* tiles,
                        const GpuRetirePoint& point) {
    if ((u32)g_sync.pending_count == g_sync.pending_capacity) {
        u32 capacity = g_sync.pending_capacity ? g_sync.pending_capacity * 2 : 64;
        PendingUnmap* grown = (PendingUnmap*)sync_realloc(g_sync.pending, capacity * sizeof(PendingUnmap), 1);
        if (!grown)
            FATAL("out of memory deferring the unmapping of texture tiles at 0x%llx", g.source);
        g_sync.pending = grown;
        g_sync.pending_capacity = capacity;
    }
    if (g_sync.pending_tiles_count + g.count > g_sync.pending_tiles_capacity) {
        u32 capacity = g_sync.pending_tiles_capacity ? g_sync.pending_tiles_capacity : 256;
        while (capacity < g_sync.pending_tiles_count + g.count)
            capacity *= 2;
        u32* grown = (u32*)sync_realloc(g_sync.pending_tiles, capacity * sizeof(u32), 2);
        if (!grown)
            FATAL("out of memory deferring the unmapping of %u texture tiles", g.count);
        g_sync.pending_tiles = grown;
        g_sync.pending_tiles_capacity = capacity;
    }
    PendingUnmap& p = g_sync.pending[g_sync.pending_count];
    texture->AddRef();
    p.texture = texture;
    p.at = g.at;
    p.count = g.count;
    p.first = g_sync.pending_tiles_count;
    p.point = point;
    p.cancelled = p.issued = false;
    memcpy(g_sync.pending_tiles + p.first, tiles, g.count * sizeof(u32));
    g_sync.pending_tiles_count += g.count;
    g_sync.pending_count = g_sync.pending_count + 1;
}

#ifdef SLUDGE_ON_TAKEN_TEST
// Test-only entry point (the on_taken test's child modes): drives the required allocation named by `at`
// in an empty state, so its FATAL is reached and checked from a child process. Never returns.
void test_texture_oom(int at) {
    g_test_oom_at = at;
    if (at == 3) {
        u32 tiles[1] = {0};
        required_tiles(1, 0, tiles);
        return;
    }
    TileGroupTemplate g = {};
    g.count = 1;
    u32 tiles[1] = {0};
    GpuRetirePoint point = {};
    defer_unmap(nullptr, g, tiles, point); // stops at the injected realloc before the texture is used
}
#endif

// A group with an unmapping pending is mapped again: it takes its old tiles back, which the GPU still maps
// it to, so work that may still run keeps reading them, and the upload refills them in queue order. The
// unmapping is dropped (it would undo the mapping). False if it has none left (issued already): the
// caller maps new tiles. Sync lock held.
static bool take_back_unmap(ID3D12Resource* texture, const TileGroupTemplate& g, u8& flags, u32* tiles) {
    flags &= (u8)~TILE_GROUP_UNMAP_PENDING;
    for (long i = 0; i < g_sync.pending_count; i++) {
        PendingUnmap& p = g_sync.pending[i];
        if (p.texture != texture || p.cancelled || p.issued || p.at.Subresource != g.at.Subresource ||
            p.at.X != g.at.X || p.at.Y != g.at.Y || p.at.Z != g.at.Z)
            continue;
        p.cancelled = true;
        memcpy(tiles, g_sync.pending_tiles + p.first, p.count * sizeof(u32));
        return true; // a group has one pending at most: it is mapped again before it can lose memory again
    }
    return false;
}

// Whether the oldest unmapping waiting can go: points are taken in order, so the others wait if it does.
// Sync lock held (shared will do).
static bool unmaps_due() {
    for (long i = 0; i < g_sync.pending_count; i++) {
        const PendingUnmap& p = g_sync.pending[i];
        if (!p.cancelled && !p.issued)
            return gpu_retire_point_reached(p.point);
    }
    return g_sync.pending_count != 0; // only dropped ones left
}

// Unmaps, on the tile queue, the groups whose earlier work finished, a texture's together; their tiles go
// back to the pool once that is counted (submit_tile_changes). Sync lock held.
static void issue_unmaps() {
    TileBatch* b = &s_unmap_batch;
    ID3D12Resource* batched = nullptr;
    for (long i = 0; i < g_sync.pending_count; i++) {
        PendingUnmap& p = g_sync.pending[i];
        if (p.cancelled || p.issued)
            continue;
        if (!gpu_retire_point_reached(p.point))
            break; // (later points aren't either)
        if (batched && batched != p.texture)
            flush_tiles(batched, b); // batches hold one texture
        batched = p.texture;
        TileGroupTemplate g = {};
        g.at = p.at;
        g.count = p.count;
        add_group(p.texture, b, nullptr, g, g_sync.pending_tiles + p.first);
        add_freed(g_sync.pending_tiles + p.first, p.count);
        p.issued = true;
    }
    if (batched)
        flush_tiles(batched, b);
}

// Lets go of the unmappings done with: issued ones after their submission was counted (the textures are
// retired against a point that includes it), dropped ones at once. Sync lock held.
static void drop_unmaps() {
    long kept = 0;
    u32 tiles_kept = 0;
    for (long i = 0; i < g_sync.pending_count; i++) {
        PendingUnmap p = g_sync.pending[i];
        if (p.cancelled || p.issued) {
            const PendingUnmap* next = i + 1 < g_sync.pending_count ? &g_sync.pending[i + 1] : nullptr;
            if (next && next->texture == p.texture && (next->cancelled || next->issued))
                p.texture->Release(); // the next one's reference is retired, and keeps it until then
            else
                gpu_retire(p.texture); // (hands over the reference defer_unmap took)
            continue;
        }
        memmove(g_sync.pending_tiles + tiles_kept, g_sync.pending_tiles + p.first, p.count * sizeof(u32));
        p.first = tiles_kept;
        tiles_kept += p.count;
        g_sync.pending[kept++] = p;
    }
    g_sync.pending_count = kept;
    g_sync.pending_tiles_count = tiles_kept;
}

static void count_mapped(TextureTiles* t, const TileGroupTemplate& g, s32 change, u64* newly_mapped) {
    auto update = [&](u32 sub) {
        t->mapped[sub] += change;
        if (change > 0 && newly_mapped)
            *newly_mapped |= sub < 64 ? 1ull << sub : ~0ull;
    };
    if (g.count == 1 && g.at.Subresource % t->mips < t->standard_mips) {
        update(g.at.Subresource);
        return;
    }
    u32 slice_start = g.at.Subresource - g.at.Subresource % t->mips;
    for (u32 m = t->standard_mips; m < t->mips; m++)
        update(slice_start + m);
}

// Maps the groups whose title memory is mapped now, on the tile queue, and unmaps the others. A texture
// whose mappings change is kept in `sources`, so it outlives the change even if it is retired before the
// change is counted (the list's submission comes after it). Returns whether any group is mapped. Sync
// lock held.
static bool bitmap_all_set(const u64* bm, u64 lo, u64 hi) {
    while (lo < hi) {
        u64 word = lo >> 6;
        u32 bit = (u32)(lo & 63);
        u64 rem = hi - lo;
        u32 width = (u32)(rem < (64u - bit) ? rem : (64u - bit));
        u64 mask = width == 64 ? ~0ull : (((1ull << width) - 1ull) << bit);
        if ((bm[word] & mask) != mask)
            return false;
        lo += width;
    }
    return true;
}

static bool update_tiles(TextureUploadSources* sources, SyncEntry& e, ID3D12Resource* texture,
                         bool all_mapped, bool any_mapped, const u64* mapped_bm = nullptr,
                         u64 bm_base_page = 0, u64 bm_pages = 0, u64* newly_mapped_subs = nullptr,
                         bool unmap_only = false) {
    if (newly_mapped_subs)
        *newly_mapped_subs = 0;
    if (!unmap_only)
        e.map_pending = false; // this pass fully syncs group mapped state
    TextureTiles* t = e.tiles;
    bool any = false, changed = false, point_taken = false;
    GpuRetirePoint point; // for the unmappings, taken at the first
    GpuTileHeapMask heap_mask;
    gpu_tile_heap_mask_clear(&heap_mask);
    // Mips no view reads (more detailed than the first viewed one) get no tiles: their memory is
    // another texture's while the title streams this one (see ConsoleResource::view_first_mip).
    if (!unmap_only)
        e.tiles_view_first_mip = e.resource->view_first_mip;
    u32 first_mip = e.tiles_view_first_mip == 0xFFFFFFFFu ? 0 : e.tiles_view_first_mip;
    for (u32 i = 0; i < t->group_count; i++) {
        const TileGroupTemplate& g = t->tmpl->groups[i];
        u8& gf = t->group_flags[i];
        bool is_mapped = (gf & TILE_GROUP_MAPPED) != 0;
        bool packed = g.count > 1 || g.at.Subresource % t->mips >= t->standard_mips;
        bool viewed = packed || e.resource->first_mip + g.at.Subresource % t->mips >= first_mip;
        bool group_mapped = all_mapped;
        if (!group_mapped && viewed && any_mapped) {
            if (!g.source_size) {
                group_mapped = true;
            } else if (mapped_bm) {
                u64 g_first = ((e.start + g.source) >> MEM_PAGE_SHIFT) - bm_base_page;
                u64 g_last = ((e.start + g.source + g.source_size - 1) >> MEM_PAGE_SHIFT) - bm_base_page + 1;
                group_mapped = g_first <= g_last && g_last <= bm_pages
                                   ? bitmap_all_set(mapped_bm, g_first, g_last)
                                   : mem_is_mapped((const void*)(e.start + g.source), g.source_size);
            } else {
                group_mapped = mem_is_mapped((const void*)(e.start + g.source), g.source_size);
            }
        }
        bool want = viewed && any_mapped && group_mapped;
        if (unmap_only && want && !is_mapped)
            continue; // dormant: unmap only, never allocate backing (wake-up allocates)
        if (want != is_mapped) {
            u32* tiles = &t->tiles[g.first];
            if (want) {
                if ((gf & TILE_GROUP_UNMAP_PENDING) && take_back_unmap(texture, g, gf, tiles)) {
                    // mapped to them still: no change
                } else {
                    // A group is mapped whole or not at all: leaving it unmapped would show zeros (and
                    // skip the load of that part) without telling anyone. There is no error channel on
                    // a submission.
                    required_tiles(g.count, e.start, tiles);
                    add_group(texture, &s_map_batch, gpu_tile_heap(tiles[0]), g, tiles);
                }
                gf |= TILE_GROUP_MAPPED;
            } else {
                if (!point_taken) {
                    gpu_retire_point(&point);
                    point_taken = true;
                }
                defer_unmap(texture, g, tiles, point);
                gf |= TILE_GROUP_UNMAP_PENDING;
                for (u32 k = 0; k < g.count; k++)
                    tiles[k] = GPU_NO_TILE;
                gf &= (u8)~TILE_GROUP_MAPPED;
            }
            is_mapped = want;
            count_mapped(t, g, want ? 1 : -1, newly_mapped_subs);
            changed = true;
        }
        if (is_mapped)
            gpu_tile_heap_mask_set_tile(&heap_mask, t->tiles[g.first]);
        any |= is_mapped;
    }
    if (e.tiled_idx != 0xFFFFFFFFu)
        g_sync.tiled_heap_masks[e.tiled_idx] = heap_mask;
    flush_tiles(texture, &s_map_batch);
    if (changed)
        keep_source(sources, texture); // room was checked before
    return any;
}

// A texture to detile in this submission: its subresources' places in the scratch ring.
// Memory the GPU can't see as one block (frames that don't follow each other) is copied as it is into
// the staging ring first, and detiled from there: only the spans the loaded subresources read.
struct Load {
    SyncEntry* entry;
    ID3D12Resource* texture;
    u64 lin_bytes;            // linear_direct only: bytes staged for this load (detiled copies carry their own)
    u32 first, count;         // in s_copies
    bool linear_direct;       // staged straight into staging ring with desktop row pitch (skip scratch/untile)
    u8 dir_fail;              // plan_copy_from_title_memory failure reason for staged linear loads
    u64 dirty_strips;         // preserved dirty strip mask for ring-alloc rollback
    u64 dirty_subs;           // preserved dirty subresource mask for ring-alloc rollback
    bool zero_filled;         // loaded with zeros (stats deferred to Close success: see rollback)
    bool pt_local;            // detiled load reads a page-table source (stats deferred likewise)
    bool win_local;           // detiled load reads a window source (stats deferred likewise)
    bool wake_urgent;         // entry was wake-urgent when planned: restore on rollback/retry
};

// The span of a texture's memory `count` planned subresources read, [start, end) from its start, the
// start 256-byte aligned like the whole texture's (detiling reads elements at aligned places).
static void staged_span(const SyncEntry& e, const SubresourceCopy* copies, u32 count, u64* start, u64* end) {
    u64 size = e.end - e.start, lo = ~0ull, hi = 0;
    if (!count) {
        *start = *end = 0; // nothing to read
        return;
    }
    u32 mips = desktop_mips(e.resource);
    for (u32 k = 0; k < count; k++) {
        u32 sub = copies[k].slice * mips + copies[k].mip;
        u64 s, t;
        if (e.extents) {
            s = e.extents[sub].start;
            t = e.extents[sub].end;
        } else {
            console_subresource_extent(e.addressing[sub], &s, &t);
        }
        lo = s < lo ? s : lo;
        hi = t > hi ? t : hi;
    }
    lo = ALIGN_DOWN(lo, (u64)256);
    hi = hi < size ? hi : size;
    if (lo >= hi) { // subresources past the texture's memory: all of it, which is what they can read
        lo = 0;
        hi = size;
    }
    *start = lo;
    *end = hi;
}

static SubresourceCopy s_copies[MAX_UPLOADS * 16];        // under g_sync.lock
static TxExtentRef s_extents[MAX_UPLOADS * 16];           // planned copies' extents, under g_sync.lock
static LinearMipCopy s_linear_mips[MAX_UPLOADS * 16];     // under g_sync.lock
static Load s_loads[MAX_UPLOADS];                         // under g_sync.lock
static DirectLinearLoad s_direct_linear[MAX_UPLOADS];     // under g_sync.lock
static D3D12_TEXTURE_BARRIER s_tex_barriers[2][MAX_UPLOADS]; // before and after, under g_sync.lock

static void scratch_barrier(ID3D12GraphicsCommandList8* list, ID3D12Resource* buffer,
                            D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_ACCESS before,
                            D3D12_BARRIER_SYNC sync_after, D3D12_BARRIER_ACCESS after) {
    D3D12_BUFFER_BARRIER b = {sync_before, sync_after, before, after, buffer, 0, UINT64_MAX};
    D3D12_BARRIER_GROUP g = {D3D12_BARRIER_TYPE_BUFFER, 1};
    g.pBufferBarriers = &b;
    list->Barrier(1, &g);
}

// A removed texture's tiles: copies into it may be recorded and not submitted yet, and write its tiles
// when they run. Its tiles stay mapped until the next texture_sync_record unmaps them on the tile queue;
// title work counted after that waits for it, so its writes go nowhere, and the tiles go back to the pool
// once the work counted before it finished. Sync lock held.
static TextureTilesRetire retire_tiles(ID3D12Resource* texture, TextureTiles* t, bool recycle) {
    bool mapped = false;
    for (u32 i = 0; t && i < t->group_count && !mapped; i++)
        mapped = (t->group_flags[i] & TILE_GROUP_MAPPED) != 0;
    if (!mapped || !texture) {
        free_tiles(t); // nothing mapped (or no texture to have mapped them)
        return TEX_TILES_NONE;
    }
    if ((u32)g_sync.removed_count == g_sync.removed_capacity) {
        u32 capacity = g_sync.removed_capacity ? g_sync.removed_capacity * 2 : 64;
        RemovedTexture* grown = (RemovedTexture*)realloc(g_sync.removed, capacity * sizeof(RemovedTexture));
        if (!grown) {
            LOG_E_ONCE("d3d12", "out of memory removing textures; their tiles are lost");
            g_sync.stats.tiles_lost++;
            return TEX_TILES_LOST; // lost rather than handed out while work may write them
        }
        g_sync.removed = grown;
        g_sync.removed_capacity = capacity;
    }
    texture->AddRef();
    g_sync.removed[g_sync.removed_count] = {texture, t, recycle};
    g_sync.removed_count = g_sync.removed_count + 1;
    return TEX_TILES_QUEUED;
}

// Unmaps the tiles of removed textures on the tile queue; the textures go once that is counted
// (submit_tile_changes). Sync lock held.
static void unmap_removed() {
    for (long i = 0; i < g_sync.removed_count; i++) {
        RemovedTexture& r = g_sync.removed[i];
        if (!r.tiles)
            continue; // unmapped already
        for (u32 k = 0; k < r.tiles->group_count; k++) {
            if (!(r.tiles->group_flags[k] & TILE_GROUP_MAPPED))
                continue;
            const TileGroupTemplate& g = r.tiles->tmpl->groups[k];
            u32* tiles = &r.tiles->tiles[g.first];
            add_group(r.texture, &s_unmap_batch, nullptr, g, tiles);
            add_freed(tiles, g.count);
            r.tiles->group_flags[k] &= (u8)~TILE_GROUP_MAPPED;
        }
        flush_tiles(r.texture, &s_unmap_batch);
        if (r.tiles->tmpl_owned)
            free((void*)r.tiles->tmpl);
        free(r.tiles);
        r.tiles = nullptr;
    }
}

// Lets go of unmapped tiles and removed textures once the tile-queue submission that unmapped them
// has been counted (via submit_tile_changes or the upload list's own gpu_queue_execute on tile_queue).
// Sync lock held.
static void finish_tile_changes_locked() {
    g_sync.tiles_changed = false;
    u32 freed_n = g_sync.freed_count;
    gpu_tiles_free(GPU_TILE_DOMAIN_TEXTURE, freed_n, g_sync.freed);
    g_sync.freed_count = 0;
    if (freed_n)
        gpu_tiles_reclaim();
    // The tile-queue submission counted this pass's unmaps, so a point taken now covers
    // them (and every submission numbered before the removals). One point serves the whole pass.
    GpuRetirePoint point;
    bool have_point = false;
    for (long i = 0; i < g_sync.removed_count; i++) {
        ID3D12Resource* texture = g_sync.removed[i].texture;
        bool recycle = g_sync.removed[i].recycle && texture != nullptr;
        if (recycle && !recycle_pending_clear_locked(texture)) {
            recycle = false;
            g_sync.stats.recycle_reject_pending++;
        } else if (recycle && !recycle_compact_clear_locked(texture)) {
            recycle = false;
            g_sync.stats.recycle_reject_compact++;
        }
        if (recycle) {
            if (!have_point) {
                gpu_retire_point(&point);
                have_point = true;
            }
            console_reserved_texture_retire(texture, point); // (hands over the reference retire_tiles took)
        } else {
            gpu_retire(texture); // (hands over the reference retire_tiles took)
        }
    }
    g_sync.removed_count = 0;
}

// Counts the tile mapping changes made on the tile queue, so title submissions counted after this wait
// for them (gpu_queue_follow_tiles), then lets go of what they unmapped: the tiles go back to the pool
// and removed textures are retired, each reused or released once the work counted until now finished.
// Sync lock held.
static void submit_tile_changes() {
    if (g_sync.tiles_changed)
        gpu_queue_execute(g_sync.tile_queue, g_sync.tile_slot, 0, nullptr);
    finish_tile_changes_locked();
}

struct DemotedStrip {
    u64 start;
    u64 size;
    u8 count;
    u8 shift;
};

static u32 popcount64(u64 x) {
    u32 n = 0;
    while (x) {
        x &= x - 1;
        n++;
    }
    return n;
}

static void unwatch_demoted_strips(const DemotedStrip* items, u32 count) {
    for (u32 i = 0; i < count; i++) {
        u64 strip_size = 1ull << items[i].shift;
        for (u32 s = 0; s < items[i].count; s++) {
            u64 off = (u64)s << items[i].shift;
            u64 len = items[i].size - off;
            if (len > strip_size)
                len = strip_size;
            mem_unwatch_writes((const void*)(items[i].start + off), len, TEX_STRIP_WATCH_CLIENT);
        }
    }
}

// A strip demotion decided during recording, applied only on Close success (see
// apply_pending_demotes_locked): dropping the strip layout (and its watches) for a batch
// whose list never ran would permanently lose the finer granularity.
struct PendingDemote {
    SyncEntry* entry;
    u8 count;
    u8 shift;
};

static void consider_demote_strips_locked(SyncEntry& e, u64* entry_dirty_strips,
                                          PendingDemote* pending, u32* pending_n, u32 pending_cap) {
    if (!e.loaded || !e.strip_count || !pending || !pending_n || *pending_n >= pending_cap)
        return;
    u64 all_mask = e.strip_count >= 64 ? ~0ull : ((1ull << e.strip_count) - 1ull);
    u32 dirty_n =
        (*entry_dirty_strips == ~0ull) ? (u32)e.strip_count : popcount64(*entry_dirty_strips & all_mask);
    if (dirty_n * 10u < (u32)e.strip_count * 9u) {
        e.full_strip_streak = 0;
        return;
    }
    if (++e.full_strip_streak < 4u)
        return;
    // Deferred: the strip layout drops only once the recording list closes successfully
    // (apply_pending_demotes_locked); a failed Close keeps the strips for the retry.
    pending[(*pending_n)++] = {&e, e.strip_count, e.strip_shift};
    *entry_dirty_strips = ~0ull;
}

struct UploadListAcquire {
    GpuListPool* pool;
    u32 slot;
    ID3D12GraphicsCommandList8* list;
    u32 entry;
    bool failed;
    // The lists of the parts after the first (upload_parts_get), run after `list` in this order.
    ID3D12GraphicsCommandList8* more[UPLOAD_PARTS * 2 - 1];
    u32 more_entries[UPLOAD_PARTS * 2 - 1];
    u32 more_count;
};

static ID3D12GraphicsCommandList8* upload_list_get(UploadListAcquire* acq) {
    if (acq->list || acq->failed)
        return acq->list;
    if (!acq->pool) {
        acq->failed = true;
        return nullptr;
    }
    acq->list = gpu_list_pool_begin(acq->pool, gpu_queue_completed(acq->slot), &acq->entry);
    if (!acq->list)
        acq->failed = true;
    return acq->list;
}

// A batch's loads being recorded, some of them by other threads: a burst of streamed textures has thousands
// of small copies, and the title's submission (often its frame) waits until all are recorded. Each part
// detiles into one list and copies into another, all parts' detiling running first, as in a single list.
struct UploadPart {
    u32 first, end; // in s_loads
    ID3D12GraphicsCommandList8* detile;
    ID3D12GraphicsCommandList8* copy; // the same one if there is a single part
};

static struct {
    UploadPart parts[UPLOAD_PARTS];
    u32 count;
    volatile LONG next;
    volatile LONG closed; // a failure to close a part's list
    GpuRing* scratch;
    GpuRing* staging; // null for batches with no staged copies
    u64 base, staged_base;
    bool detiles;
    bool stage_async;
    volatile LONG stage_claimed;
    D3D12_BARRIER_GROUP before[2], after[2];
    u32 group_count;
} s_recording; // under g_sync.lock

static GpuListPool s_part_pools[UPLOAD_PARTS * 2 - 1]; // a pool has one list recording; under g_sync.lock

static void upload_parts_discard(UploadListAcquire* acq) {
    for (u32 i = 0; i < acq->more_count; i++)
        gpu_list_pool_discard(&s_part_pools[i], acq->more_entries[i]);
    acq->more_count = 0;
}

// The lists for `parts` parts of a batch besides acq->list, which its caller has. False without them.
static bool upload_parts_get(UploadListAcquire* acq, u32 parts) {
    if (!acq->pool) // the caller submits its one list itself
        return false;
    u64 completed = gpu_queue_completed(acq->slot);
    while (acq->more_count < parts * 2 - 1) {
        GpuListPool* pool = &s_part_pools[acq->more_count];
        pool->type = acq->pool->type;
        pool->name = "texture upload parts";
        ID3D12GraphicsCommandList8* list =
            gpu_list_pool_begin(pool, completed, &acq->more_entries[acq->more_count]);
        if (!list) {
            upload_parts_discard(acq);
            return false;
        }
        acq->more[acq->more_count++] = list;
    }
    return true;
}

// The uploads record_uploads cleared dirty for the list being recorded, with the masks it
// cleared, so a failed Close (the commands never run) can mark them dirty again instead of
// losing them with the list. Bounded by the kept sources: every remembered upload kept its
// texture in `sources`, and entries are per-resource. One shared buffer: recording and its
// rollback both run under the sync lock (texture_sync_record and texture_sync_submit), so
// fills and consumes never interleave.
struct TextureUploadRollback {
    struct Entry {
        SyncEntry* entry;
        u64 dirty_strips;
        u64 dirty_subs;
        bool was_loaded;
        // Upload stats payload, counted only when the list closes successfully
        // (apply_recorded_stats_locked): a failed Close must not count, and a retry
        // must not count twice -- without snapshotting the whole stats struct.
        bool load; // detiled/staged load; false: direct-linear copy
        bool linear_direct;
        bool reserved;
        bool pt_source;
        bool win_source;
        bool zero_filled;
        bool wake_urgent; // entry's wake urgency at plan time, restored by rollback
        u8 reason;
        u32 subresources;
        u64 staged_bytes;
        u64 direct_bytes;
        u64 served_win_bytes; // window-only spans: bytes read from each run's extent
        u32 mixed_groups;     // detiled: groups read from several backings at once
        u64 mixed_pt_bytes;   // mixed spans: bytes read from page-table runs
        u64 mixed_win_bytes;  // mixed spans: bytes read from window runs
    };
    Entry entries[TEXTURE_UPLOAD_SOURCES];
    u32 count;
};

static TextureUploadRollback s_rollback;

// Remembers one upload record_uploads cleared dirty for the list being recorded, with the masks
// it cleared, so a failed Close (the commands never run) can mark it dirty again instead of
// losing the upload. Bounded by the kept sources: every remembered upload kept its texture in
// `sources` (plan_copy_from_title_memory / the load paths), and entries are per-resource.
static void rollback_append(TextureUploadRollback* rollback, SyncEntry& e, u64 dirty_strips,
                            u64 dirty_subs, const Load* ld = nullptr, bool direct_pt = false,
                            u64 staged_bytes = 0, u64 direct_bytes = 0, bool wake_urgent = false,
                            u64 served_win_bytes = 0, u32 mixed_groups = 0, u64 mixed_pt_bytes = 0,
                            u64 mixed_win_bytes = 0) {
    if (!rollback)
        return;
    if (rollback->count >= TEXTURE_UPLOAD_SOURCES) {
        LOG_E("d3d12", "texture uploads: rollback list full; an upload may be lost on Close failure");
        return;
    }
    TextureUploadRollback::Entry rec = {};
    rec.entry = &e;
    rec.dirty_strips = dirty_strips;
    rec.dirty_subs = dirty_subs;
    rec.was_loaded = e.loaded;
    rec.reason = e.last_mark_reason;
    if (rec.reason >= TEX_MARK_REASON_COUNT)
        rec.reason = TEX_MARK_OTHER;
    rec.load = ld != nullptr;
    if (ld) {
        rec.linear_direct = ld->linear_direct;
        rec.reserved = e.resource->reserved;
        rec.pt_source = ld->pt_local;
        rec.win_source = ld->win_local;
        rec.zero_filled = ld->zero_filled;
        rec.subresources = ld->count;
        rec.staged_bytes = staged_bytes;
        rec.direct_bytes = direct_bytes;
    } else {
        rec.pt_source = direct_pt;
    }
    rec.wake_urgent = ld ? ld->wake_urgent : wake_urgent;
    rec.served_win_bytes = served_win_bytes;
    rec.mixed_groups = mixed_groups;
    rec.mixed_pt_bytes = mixed_pt_bytes;
    rec.mixed_win_bytes = mixed_win_bytes;
    rollback->entries[rollback->count++] = rec;
}

// Sync lock held.
static void rollback_recorded_locked(const TextureUploadRollback* rollback) {
    if (!rollback)
        return;
    // The sync lock has been held continuously since these uploads were recorded, so the
    // entries are exactly as recorded: no mark, removal or host-written transition (all take
    // this lock) can have intervened, and re-marking cannot replay over newer state or a
    // GPU copy recorded meanwhile. Urgent (host-written) entries re-mark as urgent here;
    // a host-written transition after this rollback sees the restored dirty state.
    for (u32 i = 0; i != rollback->count; i++) {
        const TextureUploadRollback::Entry& rec = rollback->entries[i];
        SyncEntry* e = rec.entry;
        e->loaded = rec.was_loaded;
        bool newly = mark_entry_dirty_locked(*e, (TextureMarkReason)rec.reason, rec.dirty_strips,
                                             rec.dirty_subs);
        // The re-mark is this recording's own undoing, not a new title mark: undo its stat
        // bumps so the original mark and the eventual retry each count exactly once.
        g_sync.stats.mark_attempts[rec.reason]--;
        if (newly)
            g_sync.stats.marks_new[rec.reason]--;
        if (rec.wake_urgent)
            restore_wake_urgent_locked(*e);
    }
}

// Counts a closed recording's uploads (deferred from record time: see TextureUploadRollback).
// Sync lock held.
static void apply_recorded_stats_locked(const TextureUploadRollback* rollback) {
    if (!rollback)
        return;
    u32 loads = 0;
    for (u32 i = 0; i != rollback->count; i++) {
        const TextureUploadRollback::Entry& rec = rollback->entries[i];
        g_sync.stats.mixed_pt_bytes += rec.mixed_pt_bytes;
        g_sync.stats.mixed_win_bytes += rec.mixed_win_bytes;
        if (rec.load) {
            loads++;
            if (rec.linear_direct)
                g_sync.stats.linear_copied++;
            else
                g_sync.stats.detiled_loads++;
            g_sync.stats.subresources += rec.subresources;
            if (rec.reserved)
                g_sync.stats.reserved_loads++;
            g_sync.stats.staged_bytes += rec.staged_bytes;
            g_sync.stats.direct_bytes += rec.direct_bytes;
            g_sync.stats.mixed_groups += rec.mixed_groups;
            if (rec.pt_source)
                g_sync.stats.direct_pt_loads++;
            if (rec.win_source)
                g_sync.stats.direct_win_loads++;
            if (rec.zero_filled)
                InterlockedIncrement(&g_sync.zero_filled);
        } else {
            g_sync.stats.linear_copied++;
            g_sync.stats.served_win_bytes += rec.served_win_bytes;
            if (rec.pt_source)
                g_sync.stats.direct_pt_loads++;
            else
                g_sync.stats.direct_win_loads++;
        }
        g_sync.stats.uploads_by_reason[rec.reason]++;
    }
    if (loads) {
        g_sync.stats.batches++;
        if (loads == MAX_UPLOADS)
            g_sync.stats.batches_cap64++;
    }
}

// Applies demotions decided during recording (consider_demote_strips_locked) whose uploads
// actually made it into the closed list; the rest keep their strips for the retry. Demoted
// strips are queued for unwatch by the caller after unlock, as before. Sync lock held.
static void apply_pending_demotes_locked(const PendingDemote* pending, u32 pending_n,
                                         const TextureUploadRollback* rollback, DemotedStrip* demoted,
                                         u32* demoted_count, u32 demoted_cap) {
    if (!pending)
        return;
    for (u32 i = 0; i != pending_n; i++) {
        bool recorded = false;
        if (rollback)
            for (u32 r = 0; r != rollback->count; r++)
                if (rollback->entries[r].entry == pending[i].entry)
                    recorded = true;
        if (!recorded)
            continue;
        SyncEntry& e = *pending[i].entry;
        u64 span = e.end - e.start;
        strip_entries_remove(e.resource);
        e.strip_count = 0;
        e.strip_shift = 0;
        e.full_strip_streak = 0;
        // Arm the whole-span watch (client 0) this demotion switches the entry to: the strip
        // watches armed for this recording stay until the caller unwatches them after unlock,
        // so there is no unwatched gap, and removal unwatches client 0 for strip-less entries,
        // leaving no stray watch. Armed even when shared below: strip marks key by the other
        // entry's resource and would never mark this one.
        MemWatchTakeOp whole_op = {(const void*)e.start, span, true, false};
        mem_watch_and_take_batch(&whole_op, 1, 0, nullptr);
        bool shared = false;
        sync_span_index_for_each_at_start(&g_sync.span_index, e.start, [&](const SyncSpanItem& it) {
            const SyncEntry* o = (const SyncEntry*)it.payload;
            if (o != &e && o->end - e.start == span && o->strip_count == pending[i].count &&
                o->strip_shift == pending[i].shift)
                shared = true;
        });
        if (!shared && demoted && demoted_count && *demoted_count != demoted_cap)
            demoted[(*demoted_count)++] = {e.start, span, pending[i].count, pending[i].shift};
    }
}

static bool record_uploads(UploadListAcquire* acq, TextureUploadSources* sources, GpuRing* scratch,
                           GpuRing* staging, bool dedicated_queue, PtDependency* dependency,
                           bool* hit_limit,
                           PendingDemote* pending_demotes = nullptr, u32* pending_count = nullptr,
                           u32 pending_cap = 0, TextureUploadRollback* rollback = nullptr);

// --- lossless live GPU_TILE_TEXTURE compaction -------------------------------------------------------
//
// Sparse 64 MiB GPU_TILE_TEXTURE heaps pin whole heaps for a handful of live tiles. Compaction moves
// live tiles off a heap marked draining (tile_pool) into dense non-draining heaps, losslessly and
// without evicting anything: copy each moving tile box (and packed mip) into a temporary reserved
// clone on the tile queue, then remap the live texture onto the clone's tiles group by group on the
// same queue, and retire the clone and the old tiles after that submission. A batch may move only
// some of a texture's groups (the batch caps); the rest stay mapped where they are.
//
// Ordering (the tile queue waits for nothing, ever, so nothing here waits on it either):
// - Prior work: a batch is recorded at selection but submitted only once the handed point taken at
//   selection is reached, polled across submits (defer_unmap's pattern). Work handed to any queue
//   before selection - render queue readers included - has finished before the copy reads the tiles.
// - Writers between selection and execution are caught by validation, not fences: uploads mark the
//   entry dirty (dirty_gen) and title GPU copies into it flag host_written, both under g_sync.lock,
//   and either aborts the batch before its copy is submitted. Shader writes cannot reach these
//   textures at all: texture_sync_tracks excludes ALLOW_RENDER_TARGET / ALLOW_DEPTH_STENCIL /
//   ALLOW_UNORDERED_ACCESS textures, so they are sampled-only - the uploads (tile queue, ordered
//   with the copy) and GPU copies (host_written) are the only writers there are. The copy flag is
//   set at record time, synchronously in the copy intercept (all copy/resolve entry points, never
//   reset), strictly before that copy's submission is counted: one counted before selection was
//   flagged before it (excluded above), one recorded since is flagged by execution (aborts), and
//   one recorded during execution blocks on g_sync.lock until the remap is counted, then waits for
//   it like any future submission. No title graphics/copy write bypasses that flag (CopyTiles from
//   the title is skipped outright; internal copies write targets, uploads or the swapchain only).
// - Future work: submissions counted after the remap wait for the tile queue
//   (gpu_queue_follow_tiles) and see the new tiles; work counted before it reads the old tiles, or
//   the new ones once the copy (same queue, ordered before the remap) has landed: identical bytes
//   either way, and never a torn tile, because the copy completes before the remap behind it.
//   Readers handed after selection are covered the same way: every title queue follows the tile
//   queue (registered so in command_queue), so their work passes a tile fence value either before
//   the copy (old tiles, identical bytes) or after the remap (new tiles); the only queues that
//   never follow it (tile, page-table, presenter) never sample these textures.
// Cleanup: a batch that cannot run (a failed Close, a validation failure) unmaps its clones and
// counts that unmapping before freeing a single new tile, never freeing tiles a clone still maps.

// Records CopyTextureRegion for one tile group (standard tile box or all packed mips of its slice) from
// `src_tex` into `dst_tex` (both created with identical D3D12_RESOURCE_DESC in COMMON layout).
static void compact_group_copy_record(ID3D12GraphicsCommandList8* list, ID3D12Resource* dst_tex,
                                      ID3D12Resource* src_tex, const D3D12_RESOURCE_DESC& desc,
                                      DXGI_FORMAT console_format, const TextureTiles* t,
                                      const TileGroupTemplate& g) {
    bool packed = g.count > 1 || g.at.Subresource % t->mips >= t->standard_mips;
    if (!packed) {
        u32 mip = g.at.Subresource % t->mips;
        FormatInfo fi = format_info(console_format);
        u32 bw = fi.block_width ? fi.block_width : 1u;
        u32 bh = fi.block_height ? fi.block_height : 1u;
        D3D12_BOX box = gpu_tile_compact_standard_box(desc, mip, bw, bh, t->tile_shape, g.at);
        D3D12_TEXTURE_COPY_LOCATION dst = {dst_tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        dst.SubresourceIndex = g.at.Subresource;
        D3D12_TEXTURE_COPY_LOCATION src = {src_tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        src.SubresourceIndex = g.at.Subresource;
        list->CopyTextureRegion(&dst, box.left, box.top, box.front, &src, &box);
        return;
    }
    u32 slice_start = g.at.Subresource - (g.at.Subresource % t->mips);
    for (u32 m = t->standard_mips; m < t->mips; m++) {
        D3D12_TEXTURE_COPY_LOCATION dst = {dst_tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        dst.SubresourceIndex = slice_start + m;
        D3D12_TEXTURE_COPY_LOCATION src = {src_tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        src.SubresourceIndex = slice_start + m;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
}

static void compact_clear_pending() {
    g_sync.compact_batch_n = 0;
    g_sync.compact_new_tiles_n = 0;
    g_sync.compact_pending_list = nullptr;
    g_sync.compact_pending_entry = 0;
    InterlockedExchange(&g_sync.compact_pending_invalid, 0);
    InterlockedExchange(&g_sync.compact_pending_active, 0);
}

static void tiled_heap_mask_recompute_locked(const SyncEntry* e) {
    if (!e || e->tiled_idx == 0xFFFFFFFFu || !e->tiles)
        return;
    GpuTileHeapMask mask;
    gpu_tile_heap_mask_clear(&mask);
    const TextureTiles* t = e->tiles;
    for (u32 g = 0; g != t->group_count; g++) {
        if ((t->group_flags[g] & (TILE_GROUP_MAPPED | TILE_GROUP_UNMAP_PENDING)) == TILE_GROUP_MAPPED)
            gpu_tile_heap_mask_set_tile(&mask, t->tiles[t->tmpl->groups[g].first]);
    }
    g_sync.tiled_heap_masks[e->tiled_idx] = mask;
}

// Unmaps every clone tile a selected (but not executed) batch mapped, counts that unmapping on the
// tile queue, and only then frees the new tiles and retires the clones/textures. Freeing tiles a
// clone still maps (the old Close-failure path) would hand them out again under a live mapping.
// Lock held.
static void compact_abort_pending() {
    for (u32 i = 0; i != g_sync.compact_batch_n; i++) {
        CompactedTex& c = g_sync.compact_batch[i];
        for (u32 m = c.first_group; m != c.first_group + c.group_count; m++) {
            const CompactMovedGroup& mg = g_sync.compact_groups[m];
            TileGroupTemplate g = {};
            g.at = mg.at;
            g.count = mg.count;
            add_group(c.tmp, &s_unmap_batch, nullptr, g, nullptr);
        }
        flush_tiles(c.tmp, &s_unmap_batch);
    }
    submit_tile_changes(); // counts the unmappings above (and any other pending mapping change)
    GpuRetirePoint point;
    if (g_sync.compact_batch_n)
        gpu_retire_point(&point);
    for (u32 i = 0; i != g_sync.compact_batch_n; i++) {
        console_reserved_texture_retire(g_sync.compact_batch[i].tmp, point);
        gpu_retire(g_sync.compact_batch[i].tex);
    }
    if (g_sync.compact_new_tiles_n)
        gpu_tiles_free(GPU_TILE_DOMAIN_TEXTURE, g_sync.compact_new_tiles_n, g_sync.compact_new_tiles);
    compact_clear_pending();
    gpu_tiles_reclaim();
}

// Whether a selected batch still describes the live textures exactly (see the ordering note above):
// same entries, still loaded and clean, no mark (upload) and no GPU copy (host_written) since
// selection, groups still mapped to the snapshot old tiles. Entries are only dereferenced once
// still listed in tiled_entries: a removed entry's pooled storage may already serve another texture.
// Lock held.
static bool compact_validate_pending() {
    if (InterlockedCompareExchange(&g_sync.compact_pending_invalid, 0, 0))
        return false; // a batch entry was removed since selection: don't touch its pooled storage
    for (u32 i = 0; i != g_sync.compact_batch_n; i++) {
        const CompactedTex& c = g_sync.compact_batch[i];
        SyncEntry* e = c.entry;
        if (e->tiled_idx == 0xFFFFFFFFu || e->tiled_idx >= (u32)g_sync.tiled_count ||
            g_sync.tiled_entries[e->tiled_idx] != e || e->resource != c.resource || e->tiles != c.tiles)
            return false;
        if (e->dirty || e->dirty_gen != c.dirty_gen || !e->loaded || e->resource->host_written)
            return false;
        ID3D12Resource* tex = *(ID3D12Resource* const volatile*)&e->resource->texture;
        if (tex != c.tex)
            return false;
        TextureTiles* t = c.tiles;
        for (u32 m = c.first_group; m != c.first_group + c.group_count; m++) {
            const CompactMovedGroup& mg = g_sync.compact_groups[m];
            const TileGroupTemplate& tg = t->tmpl->groups[mg.group_idx];
            if ((t->group_flags[mg.group_idx] & (TILE_GROUP_MAPPED | TILE_GROUP_UNMAP_PENDING)) !=
                    TILE_GROUP_MAPPED ||
                tg.count != mg.count)
                return false;
            for (u32 k = 0; k != mg.count; k++)
                if (t->tiles[tg.first + k] != g_sync.compact_old_tiles[mg.tile_offset + k])
                    return false;
        }
    }
    return true;
}

// Submits a validated batch's copies and remaps each texture's moved groups onto the new tiles (the
// clone is unmapped first, on the same tile queue, so a tile is never mapped twice at once). Old
// tiles go back to the pool only after the remap submission is counted: their seal point then
// includes every submission counted before it, and later submissions wait for the remap
// (gpu_queue_follow_tiles) and read the new tiles. Returns the remap submission number. Lock held.
static u64 compact_execute_pending() {
    ID3D12CommandList* cl = g_sync.compact_pending_list;
    u64 copy_num = gpu_queue_execute(g_sync.tile_queue, g_sync.tile_slot, 1, &cl, GpuListAccess::Texture);
    gpu_list_pool_submitted(&g_sync.compact_lists, g_sync.compact_pending_entry, copy_num);
    for (u32 i = 0; i != g_sync.compact_batch_n; i++) {
        CompactedTex& c = g_sync.compact_batch[i];
        TextureTiles* t = c.entry->tiles;
        for (u32 m = c.first_group; m != c.first_group + c.group_count; m++) {
            const CompactMovedGroup& mg = g_sync.compact_groups[m];
            add_group(c.tmp, &s_unmap_batch, nullptr, t->tmpl->groups[mg.group_idx], nullptr);
        }
        flush_tiles(c.tmp, &s_unmap_batch);
        for (u32 m = c.first_group; m != c.first_group + c.group_count; m++) {
            const CompactMovedGroup& mg = g_sync.compact_groups[m];
            const TileGroupTemplate& tg = t->tmpl->groups[mg.group_idx];
            const u32* nt = &g_sync.compact_new_tiles[mg.tile_offset];
            add_group(c.tex, &s_map_batch, gpu_tile_heap(nt[0]), tg, nt);
            for (u32 k = 0; k != tg.count; k++)
                t->tiles[tg.first + k] = nt[k];
        }
        flush_tiles(c.tex, &s_map_batch);
        tiled_heap_mask_recompute_locked(c.entry);
    }
    u64 remap_num = gpu_queue_execute(g_sync.tile_queue, g_sync.tile_slot, 0, nullptr);
    g_sync.tiles_changed = false;
    GpuRetirePoint point;
    if (g_sync.compact_batch_n)
        gpu_retire_point(&point);
    for (u32 i = 0; i != g_sync.compact_batch_n; i++) {
        console_reserved_texture_retire(g_sync.compact_batch[i].tmp, point);
        gpu_retire(g_sync.compact_batch[i].tex);
    }
    if (g_sync.compact_new_tiles_n)
        gpu_tiles_free(GPU_TILE_DOMAIN_TEXTURE, g_sync.compact_new_tiles_n, g_sync.compact_old_tiles);
    compact_clear_pending();
    gpu_tiles_reclaim();
    return remap_num;
}

// Runs compaction: executes a selected batch once its point is reached, else (paced) selects the next
// batch and records its copies into clones without submitting them yet (see the ordering note above).
// Returns the remap submission number on the tile queue, or 0 if nothing executed. Lock held.
static u64 compact_draining_tiles_locked() {
    if (!g_sync.tile_queue || g_sync.tile_slot == GPU_NO_QUEUE)
        return 0;
    if (compaction_active_lockfree()) {
        if (!compaction_ready_locked())
            return 0;
        if (!compact_validate_pending()) {
            compact_abort_pending();
            return 0;
        }
        return compact_execute_pending();
    }
    if (!g_sync.tiled_count)
        return 0;
    u64 now_ms = GetTickCount64();
    if ((LONG64)(now_ms - (u64)g_sync.compact_check_ms) >= (LONG64)COMPACT_CHECK_MS) {
        g_sync.compact_check_ms = (LONG64)now_ms;
        g_sync.compact_pace_ms = (LONG64)COMPACT_PACE_MS;
        gpu_tiles_update_compaction();
    }
    if (!gpu_tile_pool_has_draining())
        return 0;
    u64 pace = (u64)g_sync.compact_pace_ms;
    if (!pace)
        pace = COMPACT_PACE_MS;
    if ((LONG64)(now_ms - (u64)g_sync.compact_last_ms) < (LONG64)pace)
        return 0;
    g_sync.compact_last_ms = (LONG64)now_ms;
    gpu_handed_point(&g_sync.compact_point);

    GpuTileHeapMask draining_mask;
    gpu_tile_draining_mask(&draining_mask);

    u32 batch_n = 0, moved_n = 0, new_tiles_n = 0;
    ID3D12GraphicsCommandList8* compact_list = nullptr;
    u32 compact_entry = 0;
    u32 count = (u32)g_sync.tiled_count;
    if (g_sync.compact_cursor >= count)
        g_sync.compact_cursor = 0;
    bool stop_alloc = false;
    for (u32 scanned = 0;
         scanned != count && batch_n != COMPACT_MAX_TEXTURES && !(new_tiles_n >= COMPACT_MAX_TILES) && !stop_alloc;
         scanned++) {
        u32 idx = g_sync.compact_cursor;
        g_sync.compact_cursor = (idx + 1 != count) ? (idx + 1) : 0;
        if (!gpu_tile_heap_mask_intersects(g_sync.tiled_heap_masks[idx], draining_mask))
            continue;
        SyncEntry* e = g_sync.tiled_entries[idx];
        if (!e || !e->tiles || e->dirty || !e->loaded || e->resource->host_written)
            continue;
        ID3D12Resource* tex = *(ID3D12Resource* const volatile*)&e->resource->texture;
        if (!tex)
            continue;
        const TextureTiles* t = e->tiles;
        bool has_draining = false;
        for (u32 g = 0; g != t->group_count; g++) {
            if ((t->group_flags[g] & (TILE_GROUP_MAPPED | TILE_GROUP_UNMAP_PENDING)) == TILE_GROUP_MAPPED) {
                u32 tile0 = t->tiles[t->tmpl->groups[g].first];
                if (gpu_tile_heap_mask_test_tile(draining_mask, tile0) && gpu_tile_is_draining(tile0)) {
                    has_draining = true;
                    break;
                }
            }
        }
        if (!has_draining)
            continue;
        u32 first_group = moved_n;
        u32 first_tile = new_tiles_n;
        for (u32 g = 0; g != t->group_count && moved_n != COMPACT_BUF_TILES; g++) {
            if ((t->group_flags[g] & (TILE_GROUP_MAPPED | TILE_GROUP_UNMAP_PENDING)) != TILE_GROUP_MAPPED)
                continue;
            const TileGroupTemplate& tg = t->tmpl->groups[g];
            u32 tile0 = t->tiles[tg.first];
            if (!gpu_tile_heap_mask_test_tile(draining_mask, tile0) || !gpu_tile_is_draining(tile0))
                continue;
            if (tg.count > TILE_BATCH) {
                // Standard groups hold one tile; only a packed group can pass a batch. Packed mips
                // are sub-tile by construction (a handful of tiles per slice), so this is a
                // diagnostic for a shape nobody has measured, not an expected path: skipping it
                // silently would starve that heap's draining forever.
                LOG_W_ONCE("d3d12", "a packed tile group of %u tiles won't compact", tg.count);
                continue;
            }
            // Pacing budget, except a group that starts an empty batch may fill the buffers alone:
            // without that, a group larger than the budget could never move at all.
            u32 limit = (new_tiles_n == 0) ? COMPACT_BUF_TILES : COMPACT_MAX_TILES;
            if (new_tiles_n + tg.count > limit)
                break; // deferred to a later batch (the cursor rounds back to this texture)
            if (!gpu_tiles_alloc_compact(tg.count, &g_sync.compact_new_tiles[new_tiles_n])) {
                stop_alloc = true;
                break;
            }
            for (u32 k = 0; k != tg.count; k++)
                g_sync.compact_old_tiles[new_tiles_n + k] = t->tiles[tg.first + k];
            g_sync.compact_groups[moved_n++] = {g, tg.at, tg.count, new_tiles_n};
            new_tiles_n += tg.count;
        }
        if (moved_n == first_group)
            continue;
        D3D12_RESOURCE_DESC desc = tex->GetDesc();
        ID3D12Resource* tmp = console_reserved_texture_acquire(desc);
        if (!tmp) {
            HRESULT hr = gpu_device()->CreateReservedResource2(&desc, D3D12_BARRIER_LAYOUT_COMMON, nullptr,
                                                               nullptr, 0, nullptr, IID_PPV_ARGS(&tmp));
            if (FAILED(hr) || !tmp) {
                if (!gpu_device_lost(hr))
                    LOG_E("d3d12",
                          "texture compaction: cannot create a clone texture (0x%08lx); batch skipped",
                          (unsigned long)hr);
                gpu_tiles_free(GPU_TILE_DOMAIN_TEXTURE, new_tiles_n - first_tile,
                               &g_sync.compact_new_tiles[first_tile]);
                moved_n = first_group;
                new_tiles_n = first_tile;
                break;
            }
        }
        tex->AddRef();
        for (u32 m = first_group; m != moved_n; m++) {
            const CompactMovedGroup& mg = g_sync.compact_groups[m];
            TileGroupTemplate tg = {};
            tg.at = mg.at;
            tg.count = mg.count;
            const u32* nt = &g_sync.compact_new_tiles[mg.tile_offset];
            add_group(tmp, &s_map_batch, gpu_tile_heap(nt[0]), tg, nt);
        }
        flush_tiles(tmp, &s_map_batch);
        if (!compact_list) {
            compact_list = gpu_list_pool_begin(&g_sync.compact_lists, gpu_queue_completed(g_sync.tile_slot),
                                               &compact_entry);
            if (!compact_list) {
                // Roll this texture back alone: unmap its clone (counted) before freeing its tiles.
                for (u32 m = first_group; m != moved_n; m++) {
                    const CompactMovedGroup& mg = g_sync.compact_groups[m];
                    TileGroupTemplate tg = {};
                    tg.at = mg.at;
                    tg.count = mg.count;
                    add_group(tmp, &s_unmap_batch, nullptr, tg, nullptr);
                }
                flush_tiles(tmp, &s_unmap_batch);
                submit_tile_changes();
                GpuRetirePoint point;
                gpu_retire_point(&point);
                gpu_tiles_free(GPU_TILE_DOMAIN_TEXTURE, new_tiles_n - first_tile,
                               &g_sync.compact_new_tiles[first_tile]);
                console_reserved_texture_retire(tmp, point);
                gpu_retire(tex);
                moved_n = first_group;
                new_tiles_n = first_tile;
                break;
            }
        }
        for (u32 m = first_group; m != moved_n; m++) {
            const CompactMovedGroup& mg = g_sync.compact_groups[m];
            TileGroupTemplate tg = {};
            tg.at = mg.at;
            tg.count = mg.count;
            compact_group_copy_record(compact_list, tmp, tex, desc, e->resource->desc.Format, t, tg);
        }
        D3D12_TEXTURE_BARRIER b = {};
        b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
        b.SyncAfter = D3D12_BARRIER_SYNC_NONE;
        b.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
        b.AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
        b.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
        b.LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON;
        b.pResource = tmp;
        b.Subresources.IndexOrFirstMipLevel = 0xFFFFFFFF;
        D3D12_BARRIER_GROUP bg = {D3D12_BARRIER_TYPE_TEXTURE, 1};
        bg.pTextureBarriers = &b;
        compact_list->Barrier(1, &bg);
        g_sync.compact_batch[batch_n++] = {e, e->resource, tex, tmp, e->tiles, e->dirty_gen, first_group,
                                           moved_n - first_group};
    }
    g_sync.compact_batch_n = batch_n;
    g_sync.compact_new_tiles_n = new_tiles_n;
    if (!batch_n) {
        // No list was begun (it begins only once a texture is ready to record), so nothing to close,
        // submit or unmap: any rolled-back texture already freed its tiles above. If a full scan found
        // no movable tiles (e.g. only host_written or dirty tiles remain), back off to COMPACT_CHECK_MS.
        g_sync.compact_pace_ms = (LONG64)(stop_alloc ? COMPACT_PACE_MS : COMPACT_CHECK_MS);
        compact_clear_pending();
        if (stop_alloc)
            gpu_tiles_reclaim();
        return 0;
    }
    g_sync.compact_pace_ms = (LONG64)COMPACT_PACE_MS;
    HRESULT close_hr = compact_list->Close();
    if (FAILED(close_hr)) {
        if (!gpu_device_lost(close_hr))
            LOG_E("d3d12", "texture compaction: cannot close the copy list (0x%08lx); batch aborted",
                  (unsigned long)close_hr);
        // The list will not Reset again: discard its pool entry (retiring list and allocator) so
        // the next batch begins a fresh list instead of retrying this one in gpu_list_pool_begin.
        gpu_list_pool_discard(&g_sync.compact_lists, compact_entry);
        // The clones' tiles are mapped: counted-unmap them before freeing (compact_abort_pending).
        compact_abort_pending();
        return 0;
    }
    g_sync.compact_pending_list = compact_list;
    g_sync.compact_pending_entry = compact_entry;
    InterlockedExchange(&g_sync.compact_pending_invalid, 0);
    InterlockedExchange(&g_sync.compact_pending_active, 1);
    return 0;
}

bool texture_sync_record(u32 slot, u64* number, ID3D12GraphicsCommandList8* list, GpuListPool* lists,
                         u32 entry, TextureUploadSources* sources, GpuRing* scratch, GpuRing* staging) {
    report_refused();
    mem_poll_device_writes(); // finished ones mark their textures
    if (!g_sync.removed_count && !g_sync.dirty && !g_sync.pending_count && !g_add_inbox.pending &&
        !g_mark_res_inbox.pending && !g_watch_inbox.pending && !g_strip_watch_inbox.pending) {
        if (list) {
            HRESULT hr = list->Close();
            if (FAILED(hr)) {
                // Nothing recorded, but a list that will not close will not Reset again
                // either: discard its pool entry instead of wedging the pool on it.
                if (!gpu_device_lost(hr))
                    LOG_E("d3d12", "texture uploads: cannot close list (0x%08lx)",
                          (unsigned long)hr);
                if (lists)
                    gpu_list_pool_discard(lists, entry);
            }
        } // closed: the caller's pool takes the list again at its next begin
        return false;
    }
    u64 ref_base = 0, ref_size = 0;
    DemotedStrip demoted[16];
    u32 demoted_n = 0;
    PendingDemote pending[16];
    u32 pending_n = 0;
    AcquireSRWLockExclusive(&g_sync.lock);
    src_set_reset_locked(sources);
    s_rollback.count = 0; // a pass that skips record_uploads must not consume the previous pass's
    bool refused_cpu = drain_inboxes_locked(&ref_base, &ref_size);
    issue_unmaps(); // before the uploads, whose mappings may map such a group again
    unmap_removed();
    UploadListAcquire acq = {nullptr, slot, list, 0, list == nullptr};
    bool recorded = g_sync.dirty && record_uploads(&acq, sources, scratch, staging, false, nullptr, nullptr,
                                                   pending, &pending_n, ARRAY_COUNT(pending), &s_rollback);
    submit_tile_changes();
    drop_unmaps();
    // Closed here, still under the lock (as in texture_sync_submit): on failure the recorded
    // uploads are marked dirty again below for the next submission instead of being lost with
    // the unclosed list, whose pool entry is discarded so the next begin makes a fresh pair
    // instead of retrying Reset on the poisoned recording list. The caller executes `*number`
    // with the closed list, or empty.
    bool close_failed = false;
    if (list) {
        HRESULT hr = list->Close();
        if (FAILED(hr)) {
            if (!gpu_device_lost(hr))
                LOG_E("d3d12", "texture uploads: cannot close list (0x%08lx)", (unsigned long)hr);
            rollback_recorded_locked(&s_rollback);
            if (lists)
                gpu_list_pool_discard(lists, entry);
            recorded = false;
            close_failed = true;
        }
    }
    if (!close_failed) {
        apply_pending_demotes_locked(pending, pending_n, &s_rollback, demoted, &demoted_n,
                                     ARRAY_COUNT(demoted));
        apply_recorded_stats_locked(&s_rollback);
    }
    // Numbered before other threads go on: memory of a texture let go of meanwhile (texture_sync_remove
    // waits for the lock, and comes before the texture's memory is retired) is then retired against a
    // point that includes these uploads.
    if (!*number && (recorded || sources->count))
        *number = gpu_queue_reserve(slot);
    SyncReportSnapshot snap;
    bool do_report = snapshot_sync_stats_locked(&snap);
    ReleaseSRWLockExclusive(&g_sync.lock);
    if (demoted_n)
        unwatch_demoted_strips(demoted, demoted_n);
    report_refused_cpu(refused_cpu, ref_base, ref_size);
    if (do_report)
        log_sync_stats(snap);
    console_memory_check(); // textures made meanwhile, tiles mapped now
    return recorded;
}

bool texture_sync_tile_usage(GpuTilePoolStats* pool, u64* deferred_bytes) {
    u64 deferred = 0;
    AcquireSRWLockShared(&g_sync.lock);
    for (long i = 0; i < g_sync.pending_count; i++) {
        const PendingUnmap& p = g_sync.pending[i];
        // Cancelled ones were mapped again (live again); issued ones are already on their way to the pool.
        if (!p.cancelled && !p.issued)
            deferred += p.count;
    }
    // Under the sync lock so the sample sees these tiles in `used`: they are unmapped but not handed back.
    gpu_tiles_pool_stats(pool);
    // Tiles unmapped on the tile queue wait here for the submission that unmaps them to be counted, then
    // they go to the pool as pending frees. In `used` either way, so count them as pending, not as live:
    // the pool still has them in `live` until the deferred free is enqueued, so move them there too.
    // The pool snapshot and `freed_count` are read under different locks, so a race can only undercount
    // live here; the consistency check then reports the sample unavailable rather than a wrapped figure.
    u32 waiting = g_sync.freed_count;
    bool valid = waiting <= pool->live[GPU_TILE_DOMAIN_TEXTURE];
    if (valid) {
        pool->live[GPU_TILE_DOMAIN_TEXTURE] -= waiting;
        pool->pending_free[GPU_TILE_TEXTURE] += waiting;
    }
    ReleaseSRWLockShared(&g_sync.lock);
    if (deferred_bytes)
        *deferred_bytes = deferred * GPU_TILE_SIZE;
    // A count the pool's sample cannot cover (the snapshot and `freed_count` were read under different
    // locks, or the pool is inconsistent) is reported as invalid, never folded into clamped stats.
    return valid;
}

u32 texture_sync_submit(ID3D12CommandQueue* queue, u32 slot, u64* number, GpuListPool* lists,
                        TextureUploadSources* sources, GpuRing* scratch, GpuRing* staging,
                        bool* all_drained, bool* more) {
    *number = 0;
    *all_drained = *more = false;
    report_refused();
    bool prof = prof_enabled();
    u64 ts0 = prof ? prof_now_qpc() : 0;
    mem_poll_device_writes(); // finished ones mark their textures
    u64 ts1 = prof ? prof_now_qpc() : 0;
    if (prof)
        prof_record(PROF_TS_POLL_DEV, prof_qpc_to_us(ts1 - ts0));
    bool compact_due = queue == g_sync.tile_queue && compaction_pending();
    if (!g_sync.removed_count && !g_sync.dirty && !g_sync.pending_count && !g_add_inbox.pending &&
        !g_mark_res_inbox.pending && !g_watch_inbox.pending && !g_strip_watch_inbox.pending && !compact_due) {
        // Not drained while a compaction batch waits for its point: reporting drained would
        // advance the caller's done_gen past this request. Readiness itself is never masked by
        // done_gen (a fresh requester's number always exceeds it) and is re-polled on every
        // submission through texture_sync_pending, then executed by the submit below.
        *all_drained = !compaction_active_lockfree();
        return 0;
    }
    u64 ref_base = 0, ref_size = 0;
    DemotedStrip demoted[16];
    u32 demoted_n = 0;
    PendingDemote pending[16];
    u32 pending_n = 0;
    AcquireSRWLockExclusive(&g_sync.lock);
    src_set_reset_locked(sources);
    s_rollback.count = 0; // a pass that skips record_uploads must not consume the previous pass's
    u64 ts2 = prof ? prof_now_qpc() : 0;
    bool refused_cpu = drain_inboxes_locked(&ref_base, &ref_size);
    issue_unmaps(); // before the uploads, whose mappings may map such a group again
    unmap_removed();
    u64 ts3 = prof ? prof_now_qpc() : 0;
    PtDependency dependency = PtDependency::None;
    bool hit_limit = false;
    u32 finished = mem_device_writes_finished();
    UploadListAcquire acq = {lists, slot, nullptr, 0, lists == nullptr};
    bool recorded =
        g_sync.dirty && record_uploads(&acq, sources, scratch, staging, true, &dependency,
                                       &hit_limit, pending, &pending_n, ARRAY_COUNT(pending),
                                       &s_rollback);
    u64 ts4 = prof ? prof_now_qpc() : 0;
    ID3D12GraphicsCommandList8* list = acq.list;
    bool close_failed = false;
    u64 unmap_post_ticks = 0;
    if (queue != g_sync.tile_queue) {
        submit_tile_changes(); // tile queue mappings counted before another queue's uploads
        drop_unmaps();
        if (prof)
            unmap_post_ticks = prof_now_qpc() - ts4;
    }
    if (list) {
        HRESULT hr = list->Close();
        if (SUCCEEDED(hr) && acq.more_count)
            hr = s_recording.closed;
        if (FAILED(hr)) {
            if (!gpu_device_lost(hr))
                LOG_E("d3d12", "texture uploads: cannot close list (0x%08lx)", (unsigned long)hr);
            // The recorded uploads never ran: mark them dirty again for the next submission
            // instead of losing them with the discarded list. Still under the sync lock.
            rollback_recorded_locked(&s_rollback);
            hit_limit = true;
            gpu_list_pool_discard(lists, acq.entry);
            upload_parts_discard(&acq);
            recorded = false;
            list = nullptr;
            close_failed = true;
        }
    } else {
        recorded = false;
    }
    if (!close_failed) {
        apply_pending_demotes_locked(pending, pending_n, &s_rollback, demoted, &demoted_n,
                                     ARRAY_COUNT(demoted));
        apply_recorded_stats_locked(&s_rollback);
    }
    // Submitted before other threads go on: memory of a texture let go of meanwhile (texture_sync_remove
    // waits for the lock) is retired against a point that includes these uploads. On the tile queue,
    // one gpu_queue_execute counts both queued UpdateTileMappings and the upload list together.
    bool on_tile_queue = queue == g_sync.tile_queue;
    if (recorded || sources->count || (on_tile_queue && g_sync.tiles_changed)) {
        // Uploads that read title memory through the page tables hold the remap admission from the final
        // wait through the execute: a frame-read heap pack can't move their tiles meanwhile. The flush
        // below is preparation (polling, locks, CPU reads) and stays outside the admission; the wait it
        // performed is repeated inside, since a remap may have been submitted since.
        bool read_pt = recorded && dependency != PtDependency::None;
        if (recorded && dependency == PtDependency::Flush) {
            u64 pt0 = prof ? prof_now_qpc() : 0;
            gpu_page_tables_submit_polled(queue);
            if (prof)
                prof_record(PROF_UPLOADS_PT_SUBMIT, prof_qpc_to_us(prof_now_qpc() - pt0), 0, "d3d12",
                            "UploadsPTSubmit");
        }
        ID3D12CommandList* cmd_lists[UPLOAD_PARTS * 2] = {list};
        u32 list_count = recorded ? 1 + acq.more_count : 0;
        for (u32 i = 1; i < list_count; i++)
            cmd_lists[i] = acq.more[i - 1];
        u64 exec_num;
        if (read_pt) {
            gpu_page_tables_read_begin();
            gpu_page_tables_wait_submitted(queue);
            // The CPU may rewrite the same tile after handback.
            exec_num = gpu_queue_execute(queue, slot, list_count, cmd_lists);
            gpu_page_tables_read_end();
        } else {
            exec_num = gpu_queue_execute(queue, slot, list_count, cmd_lists, GpuListAccess::Texture);
        }
        *number = exec_num;
        if (recorded)
            gpu_list_pool_submitted(lists, acq.entry, exec_num);
        for (u32 i = 1; i < list_count; i++)
            gpu_list_pool_submitted(&s_part_pools[i - 1], acq.more_entries[i - 1], exec_num);
    }
    if (on_tile_queue) {
        u64 fin0 = prof ? prof_now_qpc() : 0;
        finish_tile_changes_locked();
        drop_unmaps();
        if (prof)
            unmap_post_ticks = prof_now_qpc() - fin0;
    }
    u64 pass = g_sync.passes + 1;
    g_sync.pass_numbers[pass % FILL_PASSES] =
        *number ? *number : g_sync.pass_numbers[(pass - 1) % FILL_PASSES];
    g_sync.passes = pass;
    if (on_tile_queue) {
        u64 compact_num = compact_draining_tiles_locked();
        if (compact_num > *number)
            *number = compact_num;
    }
    SyncReportSnapshot snap;
    bool do_report = snapshot_sync_stats_locked(&snap);
    // Still-dirty entries (blocked on device writes, or demoted strips) keep all_drained false:
    // that only withholds the done-generation shortcut in the caller, so later calls re-scan and
    // upload what has since become ready. `more` is only what didn't fit this list, and only if it took
    // something: each call for the rest then leaves fewer.
    // A compaction batch still waiting for its point (compact_draining above ran or left it)
    // is not drained -- see the early return. Sync lock held here.
    bool compact_waiting = compaction_active_lockfree() && !compaction_ready_locked();
    *all_drained = (!hit_limit && !compact_waiting && g_sync.dirty == 0 && g_sync.removed_count == 0 &&
                    (!g_sync.pending_count || !unmaps_due()));
    *more = hit_limit && recorded;
    u32 retry = *more ? 0 : (u32)g_sync.dirty;
    ReleaseSRWLockExclusive(&g_sync.lock);
    if (demoted_n)
        unwatch_demoted_strips(demoted, demoted_n);
    report_refused_cpu(refused_cpu, ref_base, ref_size);
    if (do_report)
        log_sync_stats(snap);
    if (prof) {
        u64 ts6 = prof_now_qpc();
        prof_record(PROF_TS_LOCK_WAIT, prof_qpc_to_us(ts2 - ts1));
        prof_record(PROF_TS_UNMAPS, prof_qpc_to_us((ts3 - ts2) + unmap_post_ticks));
        prof_record(PROF_TS_EXEC_CLOSE, prof_qpc_to_us((ts6 - ts4) - unmap_post_ticks), sources->count);
    }
    if (retry && !hit_limit) {
        // Only blocked writes remained. A completion during recording can make even
        // a bindless source ready. Poll outside the sync lock (it calls us back), but
        // don't walk the dirty list again when no writes have finished.
        mem_poll_device_writes();
        if (finished == mem_device_writes_finished())
            retry = 0;
    }
    return retry;
}

// Copies what a part's loads read from staging there.
static u64 stage_part(const UploadPart& part) {
    if (!s_recording.staging)
        return 0;
    SLUDGE_PIX_CPU("Streaming/Stage textures");
    u8* staged = s_recording.staging->mapped + s_recording.staged_base;
    u64 bytes = 0;
    for (u32 l = part.first; l < part.end; l++) {
        const Load& ld = s_loads[l];
        for (u32 k = 0; k < ld.count; k++) {
            const SubresourceCopy& c = s_copies[ld.first + k];
            // Through mem_copy_mapped only: memory may be unmapped meanwhile, and pages never written read
            // as zeros without being backed.
            if (ld.linear_direct) {
                u8* dst = staged + c.offset;
                const u8* src = (const u8*)(ld.entry->start + c.src_offset);
                u64 size = (u64)(c.block_rows - 1) * c.src_pitch + c.row_bytes;
                if (c.src_pitch == c.row_pitch)
                    mem_copy_mapped(dst, src, size, true, false);
                else
                    mem_copy_mapped_2d(dst, c.row_pitch, src, c.src_pitch, c.row_bytes, c.block_rows, true,
                                       false);
                bytes += size;
            } else if (c.src_len && c.staged_off != ~0ull) {
                // Group leads carry the run length: each staged group is copied once, at its head.
                mem_copy_mapped(staged + c.staged_off, (const void*)(ld.entry->start + c.src_off), c.src_len,
                                !ld.entry->resource->reserved, false);
                bytes += c.src_len;
            }
        }
    }
    if (bytes)
        mem_wc_fence();
    return bytes;
}

// Recording references GPU addresses, not the contents of the staging range. A large
// single part can populate that range concurrently, even with too few copies to split
// command lists. The recording thread takes the job itself if the pool hasn't started it.
static void CALLBACK stage_single(PTP_CALLBACK_INSTANCE, void*, PTP_WORK) {
    if (InterlockedExchange(&s_recording.stage_claimed, 1))
        return;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 bytes = stage_part(s_recording.parts[0]);
    if (t0) {
        prof_record(PROF_TS_REC_COPY, prof_qpc_to_us(prof_now_qpc() - t0), bytes);
        prof_counter_add(PROF_CNT_UPLOAD_BYTES, bytes);
    }
}

// Detiles a part's swizzled loads into the scratch ring.
static void detile_part(const UploadPart& part) {
    ID3D12GraphicsCommandList8* list = part.detile;
    if (!s_recording.detiles || !gpu_untile_begin(list))
        return;
    SLUDGE_PIX_GPU(list, "Streaming/Detile textures");
    u64 scratch = s_recording.scratch->address + s_recording.base;
    u64 bound_source = 0;
    bool mixed_bound = false;
    for (u32 l = part.first; l < part.end; l++) {
        const Load& ld = s_loads[l];
        if (ld.linear_direct)
            continue;
        u32 mips = desktop_mips(ld.entry->resource);
        for (u32 k = 0; k < ld.count; k++) {
            const SubresourceCopy& c = s_copies[ld.first + k];
            ConsoleSubresourceAddressing a = ld.entry->addressing[c.slice * mips + c.mip];
            a.base -= c.src_off; // the source starts there (at or before the base)
            if (c.mixed != ~0u) {
                const MixedGroup& mg = s_mixed_groups[c.mixed];
                // The plan validated the pipeline and the runs: either failing now is an
                // invariant violation, and silently dropping the copy would leave the
                // texture marked loaded with stale contents.
                if (!mixed_bound) {
                    if (!gpu_untile_mixed_begin(list))
                        FATAL("mixed detile pipeline unavailable after an accepted plan");
                    mixed_bound = true;
                }
                if (!gpu_untile_dispatch_mixed(list, mg.runs, mg.count, a, scratch + c.offset,
                                               (u32)c.row_pitch, (u32)c.slice_pitch))
                    FATAL("mixed detile rejected its planned runs");
                continue;
            }
            if (mixed_bound) {
                gpu_untile_begin(list); // the single-source pipeline and its binding
                bound_source = 0;
                mixed_bound = false;
            }
            // Per-copy source: its group starts at src_off in the source its copies share.
            u64 src_addr = c.src_addr ? c.src_addr
                                      : s_recording.staging->address + s_recording.staged_base + c.staged_off;
            gpu_untile_dispatch(list, src_addr, a, scratch + c.offset, (u32)c.row_pitch, (u32)c.slice_pitch,
                                &bound_source);
        }
    }
}

// Copies a load into its texture, detiled from scratch or straight from staging.
static void copy_load(ID3D12GraphicsCommandList8* list, const Load& ld) {
    u32 mips = desktop_mips(ld.entry->resource);
    DXGI_FORMAT format = upload_format(ld.entry->resource->desc.Format);
    ID3D12Resource* buffer = ld.linear_direct ? s_recording.staging->buffer : s_recording.scratch->buffer;
    u64 base = ld.linear_direct ? s_recording.staged_base : s_recording.base;
    for (u32 k = 0; k < ld.count; k++) {
        const SubresourceCopy& c = s_copies[ld.first + k];
        D3D12_TEXTURE_COPY_LOCATION dst = {ld.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        dst.SubresourceIndex = c.mip + c.slice * mips;
        D3D12_TEXTURE_COPY_LOCATION src = {buffer, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        src.PlacedFootprint.Offset = base + c.offset;
        src.PlacedFootprint.Footprint = {format, c.width, c.height, c.depth, (UINT)c.row_pitch};
        list->CopyTextureRegion(&dst, 0, c.dst_y, 0, &src, nullptr);
    }
}

// Records the parts no thread took yet.
static void CALLBACK record_parts(PTP_CALLBACK_INSTANCE, void*, PTP_WORK) {
    for (;;) {
        u32 i = (u32)InterlockedIncrement(&s_recording.next) - 1;
        if (i >= s_recording.count)
            return;
        const UploadPart& part = s_recording.parts[i];
        u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
        u64 bytes = s_recording.stage_async ? 0 : stage_part(part);
        u64 t1 = t0 ? prof_now_qpc() : 0;
        detile_part(part);
        {
            SLUDGE_PIX_GPU(part.copy, "Streaming/Upload textures");
            if (i == 0)
                part.copy->Barrier(s_recording.group_count, s_recording.before);
            for (u32 l = part.first; l < part.end; l++)
                copy_load(part.copy, s_loads[l]);
            if (i + 1 == s_recording.count)
                part.copy->Barrier(s_recording.group_count, s_recording.after);
        }
        // The driver finishes a list's commands as it closes. The caller closes the first.
        HRESULT hr = i ? part.detile->Close() : S_OK;
        if (SUCCEEDED(hr) && s_recording.count > 1)
            hr = part.copy->Close();
        if (FAILED(hr))
            InterlockedExchange(&s_recording.closed, hr);
        if (t0) {
            if (!s_recording.stage_async) {
                prof_record(PROF_TS_REC_COPY, prof_qpc_to_us(t1 - t0), bytes);
                prof_counter_add(PROF_CNT_UPLOAD_BYTES, bytes);
            }
            prof_record(PROF_TS_REC_CMD, prof_qpc_to_us(prof_now_qpc() - t1), part.end - part.first);
        }
    }
}

// Splits the first `load_count` loads (`copy_count` copies) into parts of about as many copies each, with
// lists of their own if there are several.
static void split_loads(UploadListAcquire* acq, u32 load_count, u32 copy_count, bool single) {
    u32 parts = single ? 1 : copy_count / UPLOAD_PART_MIN;
    parts = parts > UPLOAD_PARTS ? UPLOAD_PARTS : parts;
    if (parts < 2 || !upload_parts_get(acq, parts))
        parts = 1;
    u32 load = 0;
    for (u32 i = 0; i < parts; i++) {
        UploadPart& part = s_recording.parts[i];
        part.first = load;
        while (load < load_count && s_loads[load].first < (u64)copy_count * (i + 1) / parts)
            load++;
        part.end = i + 1 == parts ? load_count : load;
        part.detile = i ? acq->more[i - 1] : acq->list;
        part.copy = parts > 1 ? acq->more[parts - 1 + i] : acq->list;
    }
    s_recording.count = parts;
    s_recording.next = 0;
    s_recording.closed = S_OK;
}

// Records the uploads of marked textures into `acq` (acquiring a list lazily on first recorded command),
// mapping reserved textures' tiles on the way. Returns whether anything was recorded. Sync lock held.
static bool record_uploads(UploadListAcquire* acq, TextureUploadSources* sources, GpuRing* scratch,
                           GpuRing* staging, bool dedicated_queue, PtDependency* dependency,
                           bool* hit_limit, PendingDemote* pending_demotes, u32* pending_count,
                           u32 pending_cap, TextureUploadRollback* rollback) {
    if (hit_limit)
        *hit_limit = false;
    if (rollback)
        rollback->count = 0;
    s_mixed_count = 0; // MixedGroup indices live only in this recording
    watch_dedup_begin_locked();
    bool prof = prof_enabled();
    u64 r0 = prof ? prof_now_qpc() : 0;
    u64 scan_map = 0, scan_res = 0, scan_tiles = 0, scan_trans = 0, scan_watch = 0;
    Load* loads = s_loads;
    DirectLinearLoad* direct_linear = s_direct_linear;
    u32 load_count = 0, copy_count = 0, watch_count = 0, strip_watch_count = 0;
    u32 direct_linear_count = 0, direct_linear_mip_count = 0;
    u64 total = 0, staged_total = 0;
    bool copied = false;

    // Linear textures the GPU can copy from title memory are copied now; the others are detiled on
    // the GPU within the budget, and the rest wait for the next submission.
    u32 kept = 0;
    for (u32 idx = 0; idx < g_sync.dirty_list_count; idx++) {
        bool sources_full = sources->count + 4 >= TEXTURE_UPLOAD_SOURCES;
        bool budget_full =
            load_count == MAX_UPLOADS || (load_count && (total >= UPLOAD_BUDGET || staged_total >= UPLOAD_BUDGET));
        if ((sources_full && !g_sync.dirty_linear) ||
            (budget_full && !g_sync.dirty_linear && !g_sync.dirty_urgent && !g_sync.wake_urgent)) {
            if (hit_limit)
                *hit_limit = true;
            u32 rem = g_sync.dirty_list_count - idx;
            memmove(&g_sync.dirty_list[kept], &g_sync.dirty_list[idx], rem * sizeof(ConsoleResource*));
            kept += rem;
            break;
        }
        SyncEntry* ep = find_entry_locked(g_sync.dirty_list[idx]);
        if (!ep || !ep->dirty)
            continue;
        SyncEntry& e = *ep;
        const D3D12_RESOURCE_DESC1& d = e.resource->desc;
        u32 subresources = desktop_mips(e.resource) *
                           (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : d.DepthOrArraySize);
        // A GPU copy into it is recorded (texture_sync_host_written): this load must run before the copy, at
        // its submission at the latest, and refills after it are refused, so it doesn't wait for the budget.
        bool urgent = e.resource->host_written || e.wake_urgent;
        if (!e.resource->host_written && try_park_dormant_locked(e)) {
            // The single park decision point: drop the upload (and watch re-arming below), but a
            // pending guest unmap still unmaps tiles now — unmap-only, never allocating backing
            // for a dormant texture. No source room: keep the entry dirty for the next submit.
            if (e.map_pending && e.tiles && e.resource->texture &&
                sources->count + 4 < TEXTURE_UPLOAD_SOURCES) {
                u64 t0 = prof ? prof_now_qpc() : 0;
                update_tiles(sources, e, e.resource->texture, false,
                             mem_any_mapped((const void*)e.start, e.end - e.start), nullptr, 0, 0, nullptr,
                             true);
                e.map_pending = false;
                e.tiles_dirty = true;
                e.tiles_all_mapped = false;
                if (prof)
                    scan_tiles += prof_now_qpc() - t0;
                clear_entry_dirty_locked(e);
            } else if (e.map_pending && e.tiles && e.resource->texture) {
                if (hit_limit)
                    *hit_limit = true;
                g_sync.dirty_list[kept++] = e.resource;
            } else {
                e.map_pending = false;
                clear_entry_dirty_locked(e);
            }
            continue;
        }
        // A reserved texture can acquire extra subresources in update_tiles after this check.
        u32 est_subs = subresources;
        if (!e.linear && e.loaded && subresources <= 64 && !e.resource->reserved && e.dirty_subs != ~0ull)
            est_subs = popcount64(e.dirty_subs);
        bool full = load_count == MAX_UPLOADS || copy_count + est_subs > ARRAY_COUNT(s_copies) ||
                    (!urgent && load_count && (total >= UPLOAD_BUDGET || staged_total >= UPLOAD_BUDGET));
        if (full && !e.linear) {
            if (hit_limit)
                *hit_limit = true;
            g_sync.dirty_list[kept++] = e.resource;
            continue;
        }
        // Still being written: uploaded once the writes finish (they mark it again). Protecting it now
        // would also fail writes the kernel makes.
        bool traced = texture_sync_traced(e.resource->desc);
        if (mem_device_writes_pending(e.start, e.end - e.start)) {
            if (traced)
                LOG_I("d3d12", "texture trace: %p waits for device writes", (void*)e.resource);
            g_sync.dirty_list[kept++] = e.resource;
            continue;
        }
        // Partly mapped textures are loaded too: the GPU reads what is mapped, and mapping more pages
        // marks the texture again. One batched bitmap covers up to 256 MiB and feeds update_tiles().
        u64 t_map = prof ? prof_now_qpc() : 0;
        u64 e_size = e.end - e.start;
        u64 bm_base = e.start >> MEM_PAGE_SHIFT;
        u64 bm_pages = e_size ? (((e.end - 1) >> MEM_PAGE_SHIFT) - bm_base + 1) : 0;
        u64 mapped_bm[TILE_BITMAP_WORDS];
        const u64* bm_ptr = nullptr;
        bool mapped, any_mapped;
        // The mapping listener marks every overlapping entry with TEX_MARK_MAP, clearing all_mapped_valid.
        u32 cur_map_epoch = map_epoch_now();
        if (e.all_mapped_valid) {
            mapped = true;
            any_mapped = true;
        } else if (bm_pages && bm_pages <= ARRAY_COUNT(mapped_bm) * 64) {
            u64 mapped_count = mem_mapped_pages((const void*)e.start, e_size, mapped_bm);
            mapped = mapped_count == bm_pages;
            any_mapped = mapped_count != 0;
            bm_ptr = mapped_bm;
            e.all_mapped_valid = mapped && cur_map_epoch && map_epoch_now() == cur_map_epoch;
        } else {
            mapped = mem_is_mapped((const void*)e.start, e_size);
            any_mapped = mapped || mem_any_mapped((const void*)e.start, e_size);
            e.all_mapped_valid = mapped && cur_map_epoch && map_epoch_now() == cur_map_epoch;
        }
        // Never filled, and a GPU copy into it is coming: loaded anyway, with zeros for memory that isn't
        // mapped, so what the copy doesn't write isn't what its place in the tile pool held (reserved
        // textures read zeros from tiles without memory already).
        bool zero_fill = !any_mapped && urgent && !e.loaded && !e.resource->reserved;
        if (traced)
            trace_contents(full ? "loading (or deferred)" : "loading", e);
        u64 entry_dirty_strips = e.dirty_strips;
        u64 entry_dirty_subs = e.loaded ? e.dirty_subs : ~0ull;
        bool entry_wake_urgent = e.wake_urgent; // captured before any clear below (rollback/retry)
        u8 dir_fail = 0;
        bool pt_newer_checked = false;
        bool pt_has_newer = false;
        if (mapped && e.linear) {
            u32 cur_win_gen = gpu_window_generation();
            bool skip_direct = false;
            // A cached direct failure is retried when the window generation changes: newly open
            // windows can serve the range through the window-only run split (scattered frames and a
            // closed physical chunk alike), so only the same generation keeps the skip.
            if (!e.resource->reserved && e.no_direct_fail && e.no_direct_win_gen == cur_win_gen) {
                pt_newer_checked = true;
                pt_has_newer = gpu_page_tables_any_gpu_newer_tile(e.start, e_size);
                if (!pt_has_newer) {
                    dir_fail = e.no_direct_fail;
                    e.no_direct_win_gen = cur_win_gen;
                    skip_direct = true;
                } else {
                    e.no_direct_fail = 0;
                }
            }
            if (!skip_direct) {
                if (direct_linear_count == MAX_UPLOADS ||
                    direct_linear_mip_count + subresources > ARRAY_COUNT(s_linear_mips)) {
                    // acq->list is set whenever direct_linear_count is: the first successful plan
                    // below acquired it before counting, and it is never cleared in a call.
                    if (acq->list)
                        emit_direct_linear_copies(acq->list, direct_linear, direct_linear_count, s_linear_mips,
                                                  dedicated_queue, true);
                    direct_linear_count = 0;
                    direct_linear_mip_count = 0;
                }
                u32 saved_mip_count = direct_linear_mip_count;
                bool direct_pt = false;
                u64 direct_win_bytes = 0, direct_mixed_pt = 0, direct_mixed_win = 0;
                if (plan_copy_from_title_memory(e, e_size, cur_map_epoch, cur_win_gen, sources, dependency,
                                                &direct_linear[direct_linear_count], s_linear_mips,
                                                ARRAY_COUNT(s_linear_mips), &direct_linear_mip_count,
                                                &pt_newer_checked, &pt_has_newer, &dir_fail, &direct_pt,
                                                &direct_win_bytes, &direct_mixed_pt, &direct_mixed_win)) {
                    if (!upload_list_get(acq)) {
                        direct_linear_mip_count = saved_mip_count;
                        if (hit_limit)
                            *hit_limit = true;
                        if (prof)
                            scan_map += prof_now_qpc() - t_map;
                        g_sync.dirty_list[kept++] = e.resource;
                        continue;
                    }
                    e.no_direct_fail = 0;
                    direct_linear_count++;
                    if (prof)
                        scan_map += prof_now_qpc() - t_map;
                    if (traced)
                        LOG_I("d3d12", "texture trace: %p copied from title memory", (void*)e.resource);
                    consider_demote_strips_locked(e, &entry_dirty_strips, pending_demotes,
                                                  pending_count, pending_cap);
                    push_entry_watches(e, entry_dirty_strips, &watch_count, &strip_watch_count);
                    clear_entry_dirty_locked(e);
                    rollback_append(rollback, e, entry_dirty_strips, entry_dirty_subs, nullptr,
                                    direct_pt, 0, 0, entry_wake_urgent, direct_win_bytes, 0,
                                    direct_mixed_pt, direct_mixed_win);
                    e.loaded = true;
                    update_resource_sync_state_locked(e);
                    copied = true;
                    note_hot_up_locked(e);
                    continue;
                }
                if (dir_fail == 4 && !e.resource->reserved && cur_map_epoch &&
                    !mem_any_pending((const void*)e.start, e_size)) {
                    MemBlock blk;
                    bool has_blk = mem_backing_block((const void*)e.start, &blk);
                    u8 kind = 0;
                    if (!has_blk || e_size > (u64)blk.base + blk.size - e.start) {
                        kind = 7; // scattered / non-contiguous frames
                    } else {
                        u32 ch;
                        u64 co;
                        if (mem_linear_location(blk.host, &ch, &co))
                            kind = 8; // closed physical chunk
                    }
                    if (kind && map_epoch_now() == cur_map_epoch) {
                        e.no_direct_win_gen = cur_win_gen;
                        e.no_direct_fail = kind;
                        dir_fail = kind;
                    }
                }
            }
        }
        if (prof)
            scan_map += prof_now_qpc() - t_map;
        if (full) {
            if (hit_limit)
                *hit_limit = true;
            g_sync.dirty_list[kept++] = e.resource;
            continue;
        }
        if (sources->count + 4 >= TEXTURE_UPLOAD_SOURCES) {
            if (hit_limit)
                *hit_limit = true;
            g_sync.dirty_list[kept++] = e.resource;
            continue; // no room left: with the next submission
        }
        if (any_mapped) {
            consider_demote_strips_locked(e, &entry_dirty_strips, pending_demotes, pending_count,
                                          pending_cap);
            push_entry_watches(e, entry_dirty_strips, &watch_count, &strip_watch_count);
        }
        clear_entry_dirty_locked(e);
        if (!any_mapped && !zero_fill) {
            // Nothing to read yet: pages arrive with a later mapping, which marks it again. Tiles of
            // memory the title unmapped go now.
            if (e.tiles) {
                u64 t0 = prof ? prof_now_qpc() : 0;
                update_tiles(sources, e, e.resource->texture, false, false);
                e.tiles_dirty = true;
                e.tiles_all_mapped = false;
                if (prof)
                    scan_tiles += prof_now_qpc() - t0;
            }
            continue;
        }
        u64 t_res = prof ? prof_now_qpc() : 0;
        u64 unused;
        ID3D12Resource* texture = console_resource_desktop(e.resource, &unused, GPU_READ);
        if (!texture) {
            if (prof)
                scan_res += prof_now_qpc() - t_res;
            if (traced)
                LOG_I("d3d12", "texture trace: %p can't be loaded (no desktop texture)", (void*)e.resource);
            continue;
        }
        // Staged direct-linear path: scattered linear textures (e.g. software-decoded YUV planes) copy
        // straight into staging with desktop row pitch and CopyTextureRegion, bypassing scratch & untile.
        // Not where the page tables hold GPU-written memory: GPU work may have written their copy, and title
        // memory there may be taken (reading it would fault into a copy-back under g_sync.lock).
        if (e.linear && !e.resource->reserved &&
            !(any_mapped &&
              (pt_newer_checked ? pt_has_newer : gpu_page_tables_any_gpu_newer_tile(e.start, e_size)))) {
            u32 lin_count = 0;
            u64 lin_start = ALIGN_UP(staged_total, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
            u64 lin_end = lin_start;
            if (plan_staged_linear(e, entry_dirty_strips, &s_copies[copy_count],
                                   ARRAY_COUNT(s_copies) - copy_count, &lin_count, &lin_end)) {
                if (prof)
                    scan_res += prof_now_qpc() - t_res;
                keep_source(sources, texture);
                loads[load_count++] = {&e,   texture,  lin_end - lin_start, copy_count, lin_count,
                                       true, dir_fail, entry_dirty_strips,  ~0ull, zero_fill, false,
                                       false, entry_wake_urgent};
                copy_count += lin_count;
                staged_total = lin_end;
                continue;
            }
        }
        if (!e.addressing)
            e.addressing =
                make_addressing(e.resource, subresources, &e.extents, &e.addressing_owned, &e.addr_entry);
        if (prof)
            scan_res += prof_now_qpc() - t_res;
        if (!e.addressing) {
            if (traced)
                LOG_I("d3d12", "texture trace: %p can't be loaded (can't be detiled)", (void*)e.resource);
            continue;
        }
        const u32* mapped_subresources = nullptr;
        if (e.resource->reserved) {
            u64 t_tiles = prof ? prof_now_qpc() : 0;
            usize coverage_bytes = ((bm_pages + 63) / 64) * sizeof(u64);
            bool tiles_ok = false;
            if (!e.tiles) {
                e.tiles = make_tiles(e, texture);
                if (e.tiles)
                    tiled_entries_add_locked(&e);
                e.tiles_dirty = true;
                e.tiles_all_mapped = false;
            }
            if (e.tiles) {
                // Equal page counts can describe different groups while a map notification waits.
                if (!e.tiles_dirty && e.tiles_view_first_mip == e.resource->view_first_mip &&
                    ((e.tiles_all_mapped && mapped) ||
                     (bm_ptr && !e.tiles_all_mapped && !memcmp(e.tiles->coverage, bm_ptr, coverage_bytes)))) {
                    tiles_ok = e.tiles_any_mapped;
                } else {
                    u64 newly_mapped = 0;
                    tiles_ok = update_tiles(sources, e, texture, mapped, any_mapped, bm_ptr, bm_base,
                                            bm_pages, &newly_mapped);
                    entry_dirty_subs |= newly_mapped;
                    e.tiles_all_mapped = mapped;
                    e.tiles_dirty = !bm_ptr && !mapped;
                    if (!e.tiles_dirty && bm_ptr && !e.tiles_all_mapped)
                        memcpy(e.tiles->coverage, bm_ptr, coverage_bytes);
                    e.tiles_any_mapped = tiles_ok;
                }
            }
            if (prof)
                scan_tiles += prof_now_qpc() - t_tiles;
            if (!tiles_ok) {
                if (traced)
                    LOG_I("d3d12", "texture trace: %p has no tile with memory", (void*)e.resource);
                continue;
            }
            mapped_subresources = e.tiles->mapped;
        } else if (e.resource->run_count && e.loaded && !mapped && bm_ptr && e.extents && subresources <= 64) {
            // What the title unmapped keeps its texels: it is on its way out, and mapping it again marks it.
            for (u32 k = 0; k < subresources; k++) {
                if (e.extents[k].start >= e.extents[k].end)
                    continue;
                u64 lo = ((e.start + e.extents[k].start) >> MEM_PAGE_SHIFT) - bm_base;
                u64 hi = ((e.start + e.extents[k].end - 1) >> MEM_PAGE_SHIFT) - bm_base + 1;
                if (hi <= bm_pages && !bitmap_all_set(bm_ptr, lo, hi))
                    entry_dirty_subs &= ~(1ull << k);
            }
        }
        u32 count = 0;
        u64 offset = total;
        if (!plan_texture(e.resource, mapped_subresources, entry_dirty_subs, &s_copies[copy_count],
                          ARRAY_COUNT(s_copies) - copy_count, &count, &offset)) {
            if (traced)
                LOG_I("d3d12", "texture trace: %p can't be loaded (no upload plan)", (void*)e.resource);
            continue;
        }
        if (!count)
            continue;
        keep_source(sources, texture);
        if (traced)
            LOG_I("d3d12", "texture trace: %p detiled on the GPU (%u subresources)", (void*)e.resource,
                  count);
        // Exact extents first, grouped by overlap before any translation: a group is read from one
        // source (page tables, window, or staged), never split. A degenerate extent makes the whole
        // load a single group over the original staged_span, through the same source decision.
        u64 t_tr = prof ? prof_now_qpc() : 0;
        bool degenerate = false;
        u32 load_mips = desktop_mips(e.resource);
        for (u32 k = 0; k < count; k++) {
            u32 sub = s_copies[copy_count + k].slice * load_mips + s_copies[copy_count + k].mip;
            u64 ext_start, ext_end;
            if (e.extents) {
                ext_start = e.extents[sub].start;
                ext_end = e.extents[sub].end;
            } else {
                console_subresource_extent(e.addressing[sub], &ext_start, &ext_end);
            }
            TxSourceExtent span = tx_source_extent(ext_start, ext_end, e.end - e.start);
            if (!span.valid)
                degenerate = true;
            s_extents[k] = {span.src_off, span.src_off + span.len, k};
        }
        if (degenerate) {
            u64 span_start, span_end;
            staged_span(e, &s_copies[copy_count], count, &span_start, &span_end);
            for (u32 k = 0; k < count; k++)
                s_extents[k] = {span_start, span_end, k};
        }
        tx_sort_extents(s_extents, count);
        u64 staged_cursor = staged_total;
        bool used_pt_local = false, used_win_local = false;
        u32 pos = 0;
        TxGroup grp;
        while (tx_next_group(s_extents, count, &pos, &grp)) {
            GpuAddress w = {};
            bool is_pt = false, pt_needs_flush = false, tok = false, keep_ok = false;
            u32 mixed_index = ~0u;
            if (any_mapped) {
                // One GPU-newer tile forces the whole-span translation below to materialize tiles for
                // every page of the group, untouched neighbours included. Where the newer pages already
                // sit in tiles that exist and the rest is already open windows, read each backing as it
                // is instead (mixed detile); anything else falls through to the whole-span path.
                if (gpu_page_tables_any_tiled(e.start + grp.off, grp.len))
                    plan_mixed_group(e, grp, s_extents, &s_copies[copy_count], &mixed_index,
                                     &pt_needs_flush);
                if (mixed_index == ~0u)
                    tok = gpu_translate_current(e.start + grp.off, grp.len, &w, &is_pt, true,
                                                &pt_needs_flush);
            }
            if (tok && !w.permanent) {
                // Permanent translations need no held reference. A window's is held in sources
                // (its own released here), only while the two ring slots taken at batch end stay
                // reserved; an unheld window stages the same title-memory bytes instead.
                keep_ok = sources->count + 2 < TEXTURE_UPLOAD_SOURCES - 1 && keep_source(sources, w.buffer);
                w.buffer->Release();
            }
            u64 group_addr = 0, group_staged = ~0ull;
            if (mixed_index != ~0u) {
                const MixedGroup& mg = s_mixed_groups[mixed_index];
                if (mg.pt_mask) {
                    used_pt_local = true;
                    note_pt_source(dependency, pt_needs_flush);
                }
                if (mg.pt_mask != (1u << mg.count) - 1)
                    used_win_local = true;
            } else
            switch (tx_source_kind(tok, is_pt, w.permanent, keep_ok)) {
            case TX_SRC_PT_DIRECT:
                group_addr = w.desktop_address;
                used_pt_local = true;
                note_pt_source(dependency, pt_needs_flush);
                break;
            case TX_SRC_WINDOW_DIRECT:
                group_addr = w.desktop_address;
                used_win_local = true;
                break;
            default:
                staged_cursor = tx_staged_reserve(staged_cursor, grp.len,
                                                  (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &group_staged);
                break;
            }
            for (u32 m = grp.begin; m < grp.end; m++) {
                // Every member references the same group base: staged_off is the group's for all
                // of them, and the detile base counts from grp.off, so no per-member delta exists.
                SubresourceCopy& c = s_copies[copy_count + s_extents[m].copy];
                c.src_off = grp.off;
                c.src_addr = group_addr;
                c.staged_off = group_staged;
                c.src_len = s_extents[m].copy == grp.lead_copy ? grp.len : 0;
                c.mixed = mixed_index;
            }
        }
        if (prof)
            scan_trans += prof_now_qpc() - t_tr;
        loads[load_count++] = {&e,   texture, 0,    copy_count, count, false, dir_fail,
                               entry_dirty_strips, entry_dirty_subs, zero_fill, used_pt_local,
                               used_win_local, entry_wake_urgent};
        staged_total = staged_cursor;
        copy_count += count;
        total = offset;
    }
    g_sync.dirty_list_count = kept;
    // Arm write watches in one batch before reading title memory (mem_copy_mapped) or executing GPU copies.
    if (watch_count || strip_watch_count) {
        u64 t_w = prof ? prof_now_qpc() : 0;
        if (watch_count)
            mem_watch_and_take_batch(s_watch_ops, watch_count, 0, nullptr);
        if (strip_watch_count)
            mem_watch_and_take_batch(s_strip_watch_ops, strip_watch_count, TEX_STRIP_WATCH_CLIENT, nullptr);
        if (prof)
            scan_watch += prof_now_qpc() - t_w;
    }
    if (direct_linear_count) {
        emit_direct_linear_copies(acq->list, direct_linear, direct_linear_count, s_linear_mips,
                                  dedicated_queue, load_count != 0);
        direct_linear_count = 0;
        direct_linear_mip_count = 0;
    }
    u64 r1 = prof ? prof_now_qpc() : 0;
    u64 base = 0, staged_base = 0;
    // Dedicated-queue scratch only: each submission is one serialized ExecuteCommandLists on the
    // tile queue (texture_sync_submit) and this batch's contents die at its end, so the next
    // batch reuses offset 0 sized by the largest single batch. Own-queue uploads (dedicated_queue
    // false) and host staging keep ring allocation with completion-based reuse.
    bool scratch_ok = true;
    if (total)
        scratch_ok = dedicated_queue
                         ? gpu_ring_alloc_serial_scratch(scratch, total, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &base)
                         : gpu_ring_alloc(scratch, total, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &base);
    if (load_count && (!scratch_ok ||
                       (staged_total &&
                        !gpu_ring_alloc(staging, staged_total, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &staged_base)) ||
                       !upload_list_get(acq))) {
        if (hit_limit)
            *hit_limit = true;
        for (u32 l = 0; l < load_count; l++) { // with the next submission
            mark_entry_dirty_locked(*loads[l].entry, (TextureMarkReason)loads[l].entry->last_mark_reason,
                                    loads[l].dirty_strips, loads[l].dirty_subs);
            if (loads[l].wake_urgent)
                restore_wake_urgent_locked(*loads[l].entry);
        }
        load_count = 0;
    }
    u64 r_alloc = prof ? prof_now_qpc() : 0;
    if (!load_count) {
        if (prof) {
            prof_record(PROF_TS_REC_SCAN, prof_qpc_to_us(r1 - r0), 0);
            if (scan_map)
                prof_record(PROF_TS_SCAN_MAP, prof_qpc_to_us(scan_map));
            if (scan_res)
                prof_record(PROF_TS_SCAN_RES, prof_qpc_to_us(scan_res));
            if (scan_tiles)
                prof_record(PROF_TS_SCAN_TILES, prof_qpc_to_us(scan_tiles));
            if (scan_trans)
                prof_record(PROF_TS_SCAN_TRANS, prof_qpc_to_us(scan_trans));
            if (scan_watch)
                prof_record(PROF_TS_SCAN_WATCH, prof_qpc_to_us(scan_watch));
            prof_record(PROF_TS_REC_STAGE, prof_qpc_to_us(r_alloc - r1), total + staged_total);
            prof_record(PROF_TS_REC_ALLOC, prof_qpc_to_us(r_alloc - r1), total + staged_total);
        }
        return copied;
    }
    // Batch/upload stats count on Close success (apply_recorded_stats_locked), not here.
    for (u32 l = 0; l < load_count; l++) {
        const Load& ld = loads[l];
        ld.entry->loaded = true;
        update_resource_sync_state_locked(*ld.entry);
        u64 ld_staged_bytes = 0;
        u64 ld_direct_bytes = 0;
        u32 ld_mixed_groups = 0;
        u64 ld_mixed_pt = 0, ld_mixed_win = 0;
        if (ld.linear_direct) {
            ld_staged_bytes = ld.lin_bytes;
        } else {
            // Group leads carry the group length: each staged or direct run is counted once.
            for (u32 k = 0; k < ld.count; k++) {
                const SubresourceCopy& c = s_copies[ld.first + k];
                if (c.mixed != ~0u) {
                    // A mixed group is read in place (no staging, no whole-span translation): count
                    // its bytes per backing once, on its lead.
                    if (c.src_len) {
                        const MixedGroup& mg = s_mixed_groups[c.mixed];
                        ld_mixed_groups++;
                        for (u32 i = 0; i < mg.count; i++) {
                            u64 run_bytes = mg.runs[i].end - (i ? mg.runs[i - 1].end : 0);
                            if (mg.pt_mask & (1u << i))
                                ld_mixed_pt += run_bytes;
                            else
                                ld_mixed_win += run_bytes;
                        }
                        ld_direct_bytes += c.src_len; // mixed reads are direct, not staged
                    }
                    continue;
                }
                if (!c.src_len)
                    continue;
                if (c.src_addr) {
                    ld_direct_bytes += c.src_len;
                } else {
                    ld_staged_bytes += c.src_len;
                }
            }
        }
        rollback_append(rollback, *ld.entry, ld.dirty_strips, ld.dirty_subs, &ld, false,
                        ld_staged_bytes, ld_direct_bytes, false, 0, ld_mixed_groups, ld_mixed_pt,
                        ld_mixed_win);
        note_hot_up_locked(*ld.entry, ld_staged_bytes, ld.dir_fail);
    }
    if (total)
        keep_source(sources, scratch->buffer);
    if (staged_total)
        keep_source(sources, staging->buffer);

    // Detile swizzled loads into the scratch ring, then copy all loads (both detiled from scratch and
    // linear_direct from staging) into textures.
    ID3D12GraphicsCommandList8* list = acq->list;
    if (total > 0)
        scratch_barrier(list, scratch->buffer, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    bool has_dup_tex = false;
    if (load_count > 1) {
        dup_set_begin_locked();
        for (u32 l = 0; l < load_count; l++) {
            if (dup_set_seen_locked(loads[l].texture)) {
                has_dup_tex = true;
                break;
            }
        }
    }
    s_recording.scratch = scratch;
    s_recording.staging = staged_total ? staging : nullptr;
    s_recording.base = base;
    s_recording.staged_base = staged_base;
    s_recording.detiles = total > 0;
    split_loads(acq, load_count, copy_count, has_dup_tex);
    static PTP_WORK stage_work;
    // Keep small copies inline. Multi-part recording already stages on its workers.
    bool overlap = s_recording.count == 1 && staged_total >= MiB(1);
    if (overlap && !stage_work)
        stage_work = CreateThreadpoolWork(stage_single, nullptr, nullptr);
    s_recording.stage_async = overlap && stage_work;
    if (s_recording.stage_async) {
        s_recording.stage_claimed = 0;
        SubmitThreadpoolWork(stage_work);
    }
    if (!has_dup_tex) {
        D3D12_BUFFER_BARRIER pre_buf = {D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                        D3D12_BARRIER_SYNC_COPY,
                                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                        scratch->buffer,
                                        0,
                                        UINT64_MAX};
        D3D12_BARRIER_SYNC pre_sync = dedicated_queue ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_ALL;
        D3D12_BARRIER_ACCESS pre_access =
            dedicated_queue ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_COMMON;
        for (u32 l = 0; l < load_count; l++) {
            D3D12_TEXTURE_BARRIER& b = s_tex_barriers[0][l];
            b = {};
            b.SyncBefore = pre_sync;
            b.SyncAfter = D3D12_BARRIER_SYNC_COPY;
            b.AccessBefore = pre_access;
            b.AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST;
            b.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
            b.LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON;
            b.pResource = loads[l].texture;
            b.Subresources.IndexOrFirstMipLevel = 0xFFFFFFFF;
        }
        D3D12_BARRIER_GROUP* pre_groups = s_recording.before;
        u32 pre_n = 0;
        if (total > 0) {
            pre_groups[pre_n].Type = D3D12_BARRIER_TYPE_BUFFER;
            pre_groups[pre_n].NumBarriers = 1;
            pre_groups[pre_n].pBufferBarriers = &pre_buf;
            pre_n++;
        }
        pre_groups[pre_n].Type = D3D12_BARRIER_TYPE_TEXTURE;
        pre_groups[pre_n].NumBarriers = load_count;
        pre_groups[pre_n].pTextureBarriers = s_tex_barriers[0];
        pre_n++;
        D3D12_BUFFER_BARRIER post_buf = {D3D12_BARRIER_SYNC_COPY,
                                         D3D12_BARRIER_SYNC_NONE,
                                         D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                         D3D12_BARRIER_ACCESS_NO_ACCESS,
                                         scratch->buffer,
                                         0,
                                         UINT64_MAX};
        D3D12_BARRIER_SYNC post_sync = dedicated_queue ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_ALL;
        D3D12_BARRIER_ACCESS post_access =
            dedicated_queue ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_COMMON;
        for (u32 l = 0; l < load_count; l++) {
            D3D12_TEXTURE_BARRIER& b = s_tex_barriers[1][l];
            b = s_tex_barriers[0][l];
            b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
            b.SyncAfter = post_sync;
            b.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
            b.AccessAfter = post_access;
        }
        D3D12_BARRIER_GROUP* post_groups = s_recording.after;
        u32 post_n = 0;
        if (total > 0) {
            post_groups[post_n].Type = D3D12_BARRIER_TYPE_BUFFER;
            post_groups[post_n].NumBarriers = 1;
            post_groups[post_n].pBufferBarriers = &post_buf;
            post_n++;
        }
        post_groups[post_n].Type = D3D12_BARRIER_TYPE_TEXTURE;
        post_groups[post_n].NumBarriers = load_count;
        post_groups[post_n].pTextureBarriers = s_tex_barriers[1];
        post_n++;
        s_recording.group_count = post_n;

        static PTP_WORK s_helpers; // nullptr if it can't be had: this thread records every part
        if (s_recording.count > 1 && !s_helpers)
            s_helpers = CreateThreadpoolWork(record_parts, nullptr, nullptr);
        for (u32 i = 1; i < s_recording.count && s_helpers; i++)
            SubmitThreadpoolWork(s_helpers);
        record_parts(nullptr, nullptr, nullptr);
        if (s_recording.count > 1 && s_helpers)
            WaitForThreadpoolWorkCallbacks(s_helpers, TRUE); // those not started have nothing left to do
    } else {
        if (!s_recording.stage_async)
            stage_part(s_recording.parts[0]);
        detile_part(s_recording.parts[0]);
        SLUDGE_PIX_GPU(list, "Streaming/Upload textures");
        if (total > 0) {
            scratch_barrier(list, scratch->buffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE);
        }
        for (u32 l = 0; l < load_count; l++) {
            const Load& ld = loads[l];
            texture_barrier(list, ld.texture, true, dedicated_queue);
            copy_load(list, ld);
            texture_barrier(list, ld.texture, false, dedicated_queue);
        }
        if (total > 0) {
            scratch_barrier(list, scratch->buffer, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                            D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS);
        }
    }
    if (s_recording.stage_async) {
        stage_single(nullptr, nullptr, nullptr);
        // Join under g_sync.lock, before Close, rollback, submission or reuse of the plan.
        WaitForThreadpoolWorkCallbacks(stage_work, TRUE);
    }
    if (prof) {
        u64 r2 = prof_now_qpc();
        prof_record(PROF_TS_REC_SCAN, prof_qpc_to_us(r1 - r0), load_count);
        if (scan_map)
            prof_record(PROF_TS_SCAN_MAP, prof_qpc_to_us(scan_map));
        if (scan_res)
            prof_record(PROF_TS_SCAN_RES, prof_qpc_to_us(scan_res));
        if (scan_tiles)
            prof_record(PROF_TS_SCAN_TILES, prof_qpc_to_us(scan_tiles));
        if (scan_trans)
            prof_record(PROF_TS_SCAN_TRANS, prof_qpc_to_us(scan_trans));
        if (scan_watch)
            prof_record(PROF_TS_SCAN_WATCH, prof_qpc_to_us(scan_watch));
        prof_record(PROF_TS_REC_STAGE, prof_qpc_to_us(r2 - r1), total + staged_total);
        prof_record(PROF_TS_REC_ALLOC, prof_qpc_to_us(r_alloc - r1), total + staged_total);
    }
    return true;
}
