#include "hle/d3d12/texture_sync.h"

#include <psapi.h>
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
#include "gpu/texture_untile.h"
#include "gpu/tile_pool.h"
#include "hle/d3d12/placed_targets.h"
#include "hle/d3d12/sync_span_index.h"

struct TextureTiles;

struct SubresourceExtent {
    u64 start;
    u64 end;
};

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
    bool addressing_owned;      // true if addressing/extents were malloc'd per entry rather than cached
    TextureTiles* tiles; // reserved desktop textures: their tiles (made at the first upload)
    bool loaded;         // a load from title memory was recorded (zeros included)
    u8 last_mark_reason;
    u8 strip_count;       // > 0: watched in (1 << strip_shift)-byte strips under TEX_STRIP_WATCH_CLIENT
    u8 strip_shift;       // power-of-two strip size shift when strip_count > 0
    u8 full_strip_streak; // consecutive uploads dirtying >= 90% of strips (demotes to whole watch at 4)
    u64 dirty_strips;     // bitmask of dirty strips (~0ull = full texture)
    SyncEntry* pool_next; // freelist link when pooled
    u64 last_use_ms;      // tile-eviction LRU: last mark/load/descriptor-bind tick (GetTickCount64)
    u32 touch_epoch;      // view-record epoch last_use_ms was last refreshed through a bind
    u32 no_direct_map_epoch; // g_sync.map_epoch when plan_copy_from_title_memory failed with df=7/8
    u32 no_direct_win_gen;   // gpu_window_generation() at that failure (required for df=8 closed chunk)
    u8 no_direct_fail;       // 7 (scattered frames) or 8 (closed physical chunk), else 0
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
    u64 placed_skipped;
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

#define TEX_SYNC_STATE_DIRTY  1u
#define TEX_SYNC_STATE_LOADED 2u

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
};

static SyncInbox<AddInboxItem> g_add_inbox = {SRWLOCK_INIT};
static SyncInbox<WatchInboxItem> g_watch_inbox = {SRWLOCK_INIT};
static SyncInbox<WatchInboxItem> g_strip_watch_inbox = {SRWLOCK_INIT};
static SyncInbox<MarkResInboxItem> g_mark_res_inbox = {SRWLOCK_INIT};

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

struct EvictCandidate {
    SyncEntry* entry;
    u64 last_use;
    u64 bytes;
    u32 min_heap;
};

static SyncInbox<ID3D12Resource*> g_rewake_inbox = {SRWLOCK_INIT};

static struct {
    SRWLOCK lock;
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
    volatile LONG64 evict_check_ms; // last tile-eviction pressure check (tile_eviction_due)
    u64 cold_evict_ms;              // last host-RAM cold tile eviction pass (under g_sync.lock)
    EvictCandidate* evict_candidates;
    u32 evict_capacity;
    bool evict_latched;      // one VRAM-pressure batch per episode until DXGI usage drops below 80%
    volatile long map_epoch; // incremented on every title mapping change (0 = uninitialized / invalid)
} g_sync = {SRWLOCK_INIT};

// Desktop texture -> sync entry, sharded across 16 cache-line-aligned tables to avoid cross-core
// shared-lock contention during parallel descriptor mirroring.
#define DESKTOP_ENTRY_SHARDS 16u

struct alignas(64) DesktopEntryMap {
    SRWLOCK lock;
    ID3D12Resource** keys;
    SyncEntry** values;
    volatile u32 cap;
    u32 count, used;
};
static DesktopEntryMap g_desktop_entries[DESKTOP_ENTRY_SHARDS] = {
    {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT},
    {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT},
    {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT}, {SRWLOCK_INIT},
};
#define DESKTOP_ENTRY_TOMBSTONE ((ID3D12Resource*)(uintptr_t)1)

static inline u32 desktop_entry_shard(ID3D12Resource* tex) {
    return (u32)(((uintptr_t)tex >> 8) * 0x9E3779B9u) & (DESKTOP_ENTRY_SHARDS - 1);
}

static u32 desktop_entry_slot(ID3D12Resource* tex, u32 cap) {
    return (u32)(((uintptr_t)tex >> 4) * 0x9E3779B97F4A7C15ull) & (cap - 1);
}

static void desktop_entry_insert(ID3D12Resource* texture, SyncEntry* e) {
    if (!texture)
        return;
    DesktopEntryMap& m = g_desktop_entries[desktop_entry_shard(texture)];
    AcquireSRWLockExclusive(&m.lock);
    if (!m.cap || (m.used + 1) * 10 >= m.cap * 7) {
        u32 ncap = m.cap ? m.cap * 2 : 128;
        ID3D12Resource** nk = (ID3D12Resource**)calloc(ncap, sizeof(ID3D12Resource*));
        SyncEntry** nv = (SyncEntry**)calloc(ncap, sizeof(SyncEntry*));
        if (!nk || !nv) {
            free(nk);
            free(nv);
            ReleaseSRWLockExclusive(&m.lock);
            return;
        }
        for (u32 i = 0; i < m.cap; i++) {
            if (!m.keys[i] || m.keys[i] == DESKTOP_ENTRY_TOMBSTONE)
                continue;
            u32 sl = desktop_entry_slot(m.keys[i], ncap);
            while (nk[sl])
                sl = (sl + 1) & (ncap - 1);
            nk[sl] = m.keys[i];
            nv[sl] = m.values[i];
        }
        free(m.keys);
        free(m.values);
        m.keys = nk;
        m.values = nv;
        m.cap = ncap;
        m.used = m.count;
    }
    u32 sl = desktop_entry_slot(texture, m.cap);
    u32 first_tombstone = m.cap;
    while (m.keys[sl] && m.keys[sl] != texture) {
        if (m.keys[sl] == DESKTOP_ENTRY_TOMBSTONE && first_tombstone == m.cap)
            first_tombstone = sl;
        sl = (sl + 1) & (m.cap - 1);
    }
    if (!m.keys[sl]) {
        if (first_tombstone < m.cap) {
            sl = first_tombstone;
        } else {
            m.used++;
        }
        m.count++;
    }
    m.keys[sl] = texture;
    m.values[sl] = e;
    ReleaseSRWLockExclusive(&m.lock);
}

static void desktop_entry_erase(ID3D12Resource* texture) {
    if (!texture)
        return;
    DesktopEntryMap& m = g_desktop_entries[desktop_entry_shard(texture)];
    if (!*(const volatile u32*)&m.cap)
        return;
    AcquireSRWLockExclusive(&m.lock);
    if (m.cap) {
        u32 sl = desktop_entry_slot(texture, m.cap);
        while (m.keys[sl]) {
            if (m.keys[sl] == texture) {
                m.keys[sl] = DESKTOP_ENTRY_TOMBSTONE;
                m.values[sl] = nullptr;
                m.count--;
                break;
            }
            sl = (sl + 1) & (m.cap - 1);
        }
    }
    ReleaseSRWLockExclusive(&m.lock);
}

static SyncEntry* desktop_entry_lookup(ID3D12Resource* texture) {
    if (!texture)
        return nullptr;
    DesktopEntryMap& m = g_desktop_entries[desktop_entry_shard(texture)];
    if (!*(const volatile u32*)&m.cap)
        return nullptr;
    SyncEntry* found = nullptr;
    AcquireSRWLockShared(&m.lock);
    if (m.cap) {
        u32 sl = desktop_entry_slot(texture, m.cap);
        while (m.keys[sl]) {
            if (m.keys[sl] == texture) {
                found = m.values[sl];
                break;
            }
            sl = (sl + 1) & (m.cap - 1);
        }
    }
    ReleaseSRWLockShared(&m.lock);
    return found;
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
#define UPLOAD_BUDGET MiB(128)

bool texture_sync_tracks(const D3D12_RESOURCE_DESC1& desc) {
    const D3D12_RESOURCE_FLAGS written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                         D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && !(desc.Flags & written) &&
           desc.SampleDesc.Count <= 1;
}

// Console layouts store a swizzle mode; mode 0 is linear. A layout left to the runtime is the mode it picks
// (1D textures are linear), as their placement descriptions report it.
static bool linear_layout(const D3D12_RESOURCE_DESC1& desc) {
    u32 layout = console_placement_layout(layout_desc(desc));
    return layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR ||
           (layout & CONSOLE_LAYOUT_SWIZZLE_MASK) == CONSOLE_LAYOUT_SWIZZLE;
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
            u64 at = p.base_offset + (u64)s * p.slice_size + p.mips[m].offset + p.mips[m].size;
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
    u64 d_plc_skip = a.placed_skipped - b.placed_skipped;
    LOG_I("d3d12",
          "texture sync, last %.0f s: batches=%llu (cap64=%llu), loads=%llu (res=%llu lin=%llu subs=%llu), "
          "staged=%llu MiB direct=%llu MiB (dir_pt=%llu dir_win=%llu), plc_skip=%llu; "
          "marks_new(add/map/dev/wat/plc/mip/cpu=%llu/%llu/%llu/%llu/%llu/%llu/%llu); "
          "up_rsn(add/map/dev/wat/plc/mip/cpu=%llu/%llu/%llu/%llu/%llu/%llu/%llu)",
          (double)s.ms / 1000.0, (unsigned long long)d_batches, (unsigned long long)d_cap64,
          (unsigned long long)(d_loads + d_lin), (unsigned long long)d_res, (unsigned long long)d_lin,
          (unsigned long long)d_subs, (unsigned long long)d_staged, (unsigned long long)d_direct,
          (unsigned long long)d_dir_pt, (unsigned long long)d_dir_win, (unsigned long long)d_plc_skip,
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

static void update_resource_sync_state_locked(const SyncEntry& e) {
    e.resource->sync_state =
        (u8)((e.dirty ? TEX_SYNC_STATE_DIRTY : 0u) | (e.loaded ? TEX_SYNC_STATE_LOADED : 0u));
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
                                    u64 strip_mask = ~0ull) {
    u8 r = (u8)reason < TEX_MARK_REASON_COUNT ? (u8)reason : (u8)TEX_MARK_OTHER;
    g_sync.stats.mark_attempts[r]++;
    e.last_use_ms = GetTickCount64();
    if (e.dirty) {
        e.dirty_strips |= strip_mask;
        return false;
    }
    e.dirty = true;
    e.dirty_strips = strip_mask;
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
    e.dirty = false;
    e.dirty_strips = 0;
    update_resource_sync_state_locked(e);
    if (e.linear && g_sync.dirty_linear)
        g_sync.dirty_linear--;
    if (e.resource->host_written && g_sync.dirty_urgent)
        g_sync.dirty_urgent--;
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
        *e = {item.start,
              item.end,
              item.resource,
              false,
              item.linear,
              nullptr,
              nullptr,
              false,
              nullptr,
              false,
              (u8)TEX_MARK_ADD,
              strips,
              strip_shift,
              0,
              ~0ull,
              nullptr,
              0,
              0,
              0,
              0,
              0};
        if (!sync_span_index_insert(&g_sync.span_index, item.start, item.end, e)) {
            free_sync_entry_locked(e);
            LOG_E("d3d12", "out of memory tracking textures; texture at 0x%llx won't get its contents",
                  item.start);
            continue;
        }
        e->last_use_ms = GetTickCount64();
        item.resource->sync_entry = e;
        if (strips > 0)
            strip_entries_add(item.start, item.end, item.resource);
        mark_entry_dirty_locked(*e, TEX_MARK_ADD);
    }

    MarkResInboxItem* mark_batch = nullptr;
    u32 mark_n = g_mark_res_inbox.drain_locked(&mark_batch);
    for (u32 k = 0; k < mark_n; k++) {
        const MarkResInboxItem& item = mark_batch[k];
        ConsoleResource* r = item.resource;
        if (!r || r->host_written)
            continue;
        SyncEntry* e = find_entry_locked(r);
        if (e && !e->dirty) {
            if (item.only_if_gpu_written && e->loaded &&
                !gpu_page_tables_any_gpu_written(e->start, e->end - e->start)) {
                g_sync.stats.placed_skipped++;
            } else {
                mark_entry_dirty_locked(*e, item.reason);
            }
        }
    }

    ID3D12Resource** rewake_batch = nullptr;
    u32 rewake_n = g_rewake_inbox.drain_locked(&rewake_batch);
    for (u32 k = 0; k < rewake_n; k++) {
        SyncEntry* e = desktop_entry_lookup(rewake_batch[k]);
        if (e && !e->dirty && e->resource && !e->resource->host_written)
            mark_entry_dirty_locked(*e, TEX_MARK_OTHER);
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
            if (refused)
                note_refused_cpu(base, size);
            else
                mark_entry_dirty_locked(e, TEX_MARK_WATCH);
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
            if (refused)
                note_refused_cpu(base, size);
            else
                mark_entry_dirty_locked(e, TEX_MARK_WATCH, 1ull << s);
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
    r->sync_state = TEX_SYNC_STATE_DIRTY;

    if (!g_add_inbox.push({r, r->gpu_address, entry_end, lin})) {
        LOG_E("d3d12", "out of memory tracking textures; texture at 0x%llx won't get its contents",
              r->gpu_address);
        return;
    }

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

static void retire_tiles(ID3D12Resource* texture, TextureTiles* t);

void texture_sync_remove(ConsoleResource* r) {
    u64 start = 0, size = 0;
    u8 removed_strips = 0;
    u8 removed_strip_shift = 0;
    u64 ref_base = 0, ref_size = 0;
    AcquireSRWLockExclusive(&g_sync.lock);
    bool refused_cpu = drain_inboxes_locked(&ref_base, &ref_size);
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
        desktop_entry_erase(r->texture);
        retire_tiles(r->texture, e->tiles);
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
    ReleaseSRWLockExclusive(&g_sync.lock);
    report_refused_cpu(refused_cpu, ref_base, ref_size);
    if (size && !shared) {
        if (removed_strips > 0) {
            u64 strip_size = 1ull << removed_strip_shift;
            for (u32 s = 0; s < removed_strips; s++) {
                u64 off = (u64)s << removed_strip_shift;
                u64 len = size - off;
                if (len > strip_size)
                    len = strip_size;
                mem_unwatch_writes((const void*)(start + off), len, TEX_STRIP_WATCH_CLIENT);
            }
        } else {
            mem_unwatch_writes((const void*)start, size); // its memory needn't stay protected
        }
    }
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

void texture_sync_mark(u64 address, u64 size, TextureMarkReason reason) {
    u64 end = address + size;
    u64 ref_base = 0, ref_size = 0;
    AcquireSRWLockExclusive(&g_sync.lock);
    bool refused_cpu = drain_inboxes_locked(&ref_base, &ref_size);
    u32 newly_marked = 0;
    sync_span_index_for_each_overlap(&g_sync.span_index, address, end, [&](const SyncSpanItem& it) {
        SyncEntry& e = *(SyncEntry*)it.payload;
        // The memory holds what was there before a GPU copy into the texture (texture_sync_host_written).
        bool refused = e.resource->host_written;
        if (texture_sync_traced(e.resource->desc))
            LOG_I("d3d12", "texture trace: %p marked by 0x%llx+0x%llx%s", (void*)e.resource, address, size,
                  refused ? " (refused: GPU copies wrote it)" : e.dirty ? " (already marked)" : "");
        if (refused) {
            InterlockedIncrement(&g_sync.refused);
        } else if (mark_entry_dirty_locked(e, reason)) {
            newly_marked++;
        }
    });
    if (newly_marked >= 16)
        note_hot_mark_locked(address, size, (u8)reason, newly_marked);
    ReleaseSRWLockExclusive(&g_sync.lock);
    report_refused_cpu(refused_cpu, ref_base, ref_size);
    report_refused();
}

void texture_sync_mark_resource(ConsoleResource* r, TextureMarkReason reason, bool only_if_gpu_written) {
    if (!r || r->host_written || !texture_sync_tracks(r->desc))
        return;
    u8 st = r->sync_state;
    if (st & TEX_SYNC_STATE_DIRTY)
        return;
    if (only_if_gpu_written && (st & TEX_SYNC_STATE_LOADED) &&
        !gpu_page_tables_any_gpu_written(r->gpu_address, r->sync_size)) {
        InterlockedIncrement64(&g_sync.placed_skipped_fast);
        return;
    }
    // Defer to leaf-locked inbox so recording workers never block behind texture_sync_submit on g_sync.lock.
    // Every tracked resource stays alive until resource_destroy -> texture_sync_remove drains all inboxes.
    g_mark_res_inbox.push({r, reason, only_if_gpu_written});
}

void texture_sync_host_written(ConsoleResource* r) {
    if (r->host_written)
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
            if (e.dirty)
                g_sync.dirty_urgent++;
            // Never filled: the load zero-fills it (record_uploads), before the copy's submission runs it.
            if (!e.loaded && !r->reserved)
                mark_entry_dirty_locked(e);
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

static void on_mapping_changed(const u8* base, u64 size) {
    if (InterlockedIncrement(&g_sync.map_epoch) == 0)
        InterlockedIncrement(&g_sync.map_epoch);
    if (g_trace.width)
        trace_mapping(base, size);
    texture_sync_mark((u64)base, size, TEX_MARK_MAP);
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
}

static void on_strip_written(u64 base, u64 size, MemWriteKind kind) {
    if (kind != MEM_WATCH_ENDED || !size)
        return;
    if (!g_strip_watch_inbox.push({base, size}))
        FATAL("out of memory queuing strip texture watch events");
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
    InterlockedExchange(&g_sync.map_epoch, 1);
    mem_add_mapping_listener(on_mapping_changed);
    mem_add_write_listener(on_written, 0);
    mem_add_write_listener(on_strip_written, TEX_STRIP_WATCH_CLIENT);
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
        g_strip_watch_inbox.pending || g_rewake_inbox.pending)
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

bool texture_sync_pending() {
    mem_poll_device_writes();
    if (g_sync.removed_count != 0)
        return true;
    if (texture_sync_has_dirty())
        return true;
    if (!g_sync.pending_count)
        return false;
    AcquireSRWLockShared(&g_sync.lock);
    bool due = unmaps_due();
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
};

// One texture's subresources and where they go in the upload buffer, from `offset` on; with `mapped`
// (reserved textures: per subresource, whether any of its tiles has memory), only those that have.
// False for textures whose desktop format stores texels differently (stand-ins need conversion).
static bool plan_texture(const ConsoleResource* r, const u32* mapped, SubresourceCopy* copies, u32 capacity,
                         u32* count, u64* offset) {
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
            if (mapped && !mapped[s * mips + m])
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

static void texture_barrier(ID3D12GraphicsCommandList8* list, ID3D12Resource* texture, bool before_copy) {
    D3D12_TEXTURE_BARRIER b = {};
    b.SyncBefore = before_copy ? D3D12_BARRIER_SYNC_ALL : D3D12_BARRIER_SYNC_COPY;
    b.SyncAfter = before_copy ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_ALL;
    b.AccessBefore = before_copy ? D3D12_BARRIER_ACCESS_COMMON : D3D12_BARRIER_ACCESS_COPY_DEST;
    b.AccessAfter = before_copy ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_COMMON;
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

#define MAX_SUBRESOURCES 512
#define MAX_UPLOADS      64

// O(1) generation-stamped pointer set for keep_source() under g_sync.lock.
#define SRC_SET_SLOTS 2048u
static ID3D12Resource* s_src_keys[SRC_SET_SLOTS];
static u32 s_src_gen[SRC_SET_SLOTS];
static u32 s_src_epoch = 0;

// O(N) generation-stamped pointer set for duplicate-texture checks under g_sync.lock.
#define DUP_SET_SLOTS 512u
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
    u64 src_offset;
};

struct DirectLinearLoad {
    ID3D12Resource* texture;
    ID3D12Resource* src_buffer;
    DXGI_FORMAT format;
    u32 first; // in s_linear_mips
    u32 count;
};

// Plans a linear texture of one array slice to be copied by the GPU straight from title memory through its
// window (batched later so all direct-linear copies in a submission share pre/post barriers).
static bool plan_copy_from_title_memory(ConsoleResource* r, u64 size, TextureUploadSources* sources,
                                        bool* used_pt, DirectLinearLoad* out, LinearMipCopy* mips_buf,
                                        u32 mips_cap, u32* mips_count, u8* fail_reason = nullptr,
                                        ConsoleTextureLayout* layout_out = nullptr,
                                        bool* layout_valid = nullptr) {
    auto fail = [&](u8 code) -> bool {
        if (fail_reason)
            *fail_reason = code;
        return false;
    };
    const D3D12_RESOURCE_DESC1& d = r->desc;
    if (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || d.DepthOrArraySize != 1)
        return fail(1);
    FormatInfo console = format_info(d.Format);
    FormatInfo desktop = format_info(format_desktop_resource(d.Format));
    if (!console.bytes_per_element || console.bytes_per_element != desktop.bytes_per_element ||
        console.block_width != desktop.block_width)
        return fail(2);
    ConsoleTextureDesc t = layout_desc(d);
    ConsoleTextureLayout layout;
    if (!console_texture_layout(t, &layout) || layout.plane_count != 1)
        return fail(3);
    if (layout_out) {
        *layout_out = layout;
        if (layout_valid)
            *layout_valid = true;
    }
    const ConsolePlaneLayout& p = layout.planes[0];
    u32 num_mips = layout.mip_levels > r->first_mip ? layout.mip_levels - r->first_mip : 0;
    if (!num_mips || *mips_count + num_mips > mips_cap)
        return fail(3);
    bool unrestricted = unrestricted_copy_pitch();
    GpuAddress window;
    bool is_pt = false;
    if (!gpu_translate_current(r->gpu_address, size, &window, &is_pt, false))
        return fail(4); // not one block of memory for the GPU
    for (u32 m = r->first_mip; m < layout.mip_levels; m++) {
        u64 at = window.offset + p.base_offset + p.mips[m].offset;
        if (p.mips[m].swizzle_mode != 0 ||
            (!unrestricted && (at % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT ||
                               p.mips[m].pitch_bytes % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)))
            return fail(5);
    }
    u64 unused;
    ID3D12Resource* texture = console_resource_desktop(r, &unused, GPU_READ);
    if (!texture || sources->count + 2 >= TEXTURE_UPLOAD_SOURCES)
        return fail(6);
    if (is_pt) {
        if (used_pt)
            *used_pt = true;
        g_sync.stats.direct_pt_loads++;
    } else {
        g_sync.stats.direct_win_loads++;
    }
    keep_source(sources, window.buffer);
    keep_source(sources, texture);
    u32 first = *mips_count;
    for (u32 m = r->first_mip; m < layout.mip_levels; m++) {
        const ConsoleMipLayout& mip = p.mips[m];
        u32 w = (u32)(d.Width >> m), h = d.Height >> m;
        u32 bw = ((w ? w : 1) + console.block_width - 1) / console.block_width;
        u32 bh = ((h ? h : 1) + console.block_height - 1) / console.block_height;
        mips_buf[(*mips_count)++] = {m - r->first_mip, bw * console.block_width, bh * console.block_height,
                                     mip.pitch_bytes, window.offset + p.base_offset + mip.offset};
    }
    *out = {texture, window.buffer, format_desktop_resource(d.Format), first, num_mips};
    return true;
}

// Plans a staged direct-linear copy (staging ring -> texture via CopyTextureRegion, bypassing scratch ring
// and GPU compute untile) for a single-slice linear texture whose pages aren't contiguous in one GPU window.
// When `e.loaded` and `dirty_strips` is a strict subset of a strip-watched single-mip texture, only the
// block rows overlapping dirty strips are staged and copied at `dst_y`.
static bool plan_staged_linear(const SyncEntry& e, u64 dirty_strips, SubresourceCopy* copies, u32 cap,
                               u32* count, u64* staged_offset,
                               const ConsoleTextureLayout* cached_layout = nullptr) {
    const ConsoleResource* r = e.resource;
    const D3D12_RESOURCE_DESC1& d = r->desc;
    if (!e.linear || r->reserved || d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ||
        d.DepthOrArraySize != 1)
        return false;
    FormatInfo console = format_info(d.Format);
    FormatInfo desktop = format_info(format_desktop_resource(d.Format));
    if (!console.bytes_per_element || console.bytes_per_element != desktop.bytes_per_element ||
        console.block_width != desktop.block_width)
        return false;
    ConsoleTextureLayout local_layout;
    const ConsoleTextureLayout* layout_p = cached_layout;
    if (!layout_p) {
        if (!console_texture_layout(layout_desc(d), &local_layout))
            return false;
        layout_p = &local_layout;
    }
    if (layout_p->plane_count != 1)
        return false;
    const ConsoleTextureLayout& layout = *layout_p;
    const ConsolePlaneLayout& p = layout.planes[0];
    u64 size = e.end - e.start;
    u64 off = *staged_offset;
    u32 n = 0;

    if (e.loaded && e.strip_count > 0 && dirty_strips != ~0ull && layout.mip_levels == 1 &&
        r->first_mip == 0) {
        const ConsoleMipLayout& mip = p.mips[0];
        if (mip.swizzle_mode != 0)
            return false;
        u32 w = (u32)d.Width, h = d.Height;
        u32 bw = ((w ? w : 1) + console.block_width - 1) / console.block_width;
        u32 bh = ((h ? h : 1) + console.block_height - 1) / console.block_height;
        u64 row_bytes = (u64)bw * console.bytes_per_element;
        if (!bh || mip.pitch_bytes < row_bytes)
            return false;
        u64 mip_base = p.base_offset + mip.offset;
        u64 mip_end = mip_base + (u64)(bh - 1) * mip.pitch_bytes + row_bytes;
        if (mip_end > size)
            return false;
        u64 all_mask = e.strip_count >= 64 ? ~0ull : ((1ull << e.strip_count) - 1ull);
        u64 m = dirty_strips & all_mask;
        if (m && m != all_mask) {
            u32 runs_lo[LINEAR_MAX_STRIPS];
            u32 runs_hi[LINEAR_MAX_STRIPS];
            u32 run_n = 0;
            u64 mip_span_end = mip_base + (u64)bh * mip.pitch_bytes;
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
                u32 y_first = (u32)((b_lo - mip_base) / mip.pitch_bytes);
                u32 y_last = (u32)((b_hi - mip_base + mip.pitch_bytes - 1) / mip.pitch_bytes);
                if (y_last > bh)
                    y_last = bh;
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
                u64 row_pitch = ALIGN_UP(row_bytes, (u64)D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
                for (u32 i = 0; i < run_n; i++) {
                    u32 y0 = runs_lo[i], y1 = runs_hi[i];
                    u32 rows = y1 - y0;
                    off = ALIGN_UP(off, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                    SubresourceCopy& c = copies[n++];
                    c.mip = 0;
                    c.slice = 0;
                    c.width = bw * console.block_width;
                    c.height = rows * console.block_height;
                    c.depth = 1;
                    c.dst_y = y0 * console.block_height;
                    c.row_pitch = row_pitch;
                    c.slice_pitch = row_pitch * rows;
                    c.offset = off;
                    c.src_offset = mip_base + (u64)y0 * mip.pitch_bytes;
                    c.src_pitch = mip.pitch_bytes;
                    c.row_bytes = (u32)row_bytes;
                    c.block_rows = rows;
                    off += c.slice_pitch;
                }
                *count = n;
                *staged_offset = ALIGN_UP(off, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                return true;
            }
        }
    }

    for (u32 m = r->first_mip; m < layout.mip_levels; m++) {
        if (n == cap)
            return false;
        const ConsoleMipLayout& mip = p.mips[m];
        if (mip.swizzle_mode != 0)
            return false;
        u32 w = (u32)(d.Width >> m), h = d.Height >> m;
        u32 bw = ((w ? w : 1) + console.block_width - 1) / console.block_width;
        u32 bh = ((h ? h : 1) + console.block_height - 1) / console.block_height;
        u64 row_bytes = (u64)bw * console.bytes_per_element;
        if (!bh || mip.pitch_bytes < row_bytes)
            return false;
        u64 src_off = p.base_offset + mip.offset;
        u64 src_end = src_off + (u64)(bh - 1) * mip.pitch_bytes + row_bytes;
        if (src_end > size)
            return false;
        u64 row_pitch = ALIGN_UP(row_bytes, (u64)D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        off = ALIGN_UP(off, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        SubresourceCopy& c = copies[n++];
        c.mip = m - r->first_mip;
        c.slice = 0;
        c.width = bw * console.block_width;
        c.height = bh * console.block_height;
        c.depth = 1;
        c.dst_y = 0;
        c.row_pitch = row_pitch;
        c.slice_pitch = row_pitch * bh;
        c.offset = off;
        c.src_offset = src_off;
        c.src_pitch = mip.pitch_bytes;
        c.row_bytes = (u32)row_bytes;
        c.block_rows = bh;
        off += c.slice_pitch;
    }
    if (!n)
        return false;
    *count = n;
    *staged_offset = ALIGN_UP(off, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    return true;
}

static D3D12_TEXTURE_BARRIER s_lin_barriers[MAX_UPLOADS]; // under g_sync.lock

static void emit_direct_linear_copies(ID3D12GraphicsCommandList8* list, const DirectLinearLoad* loads,
                                      u32 count, const LinearMipCopy* mips) {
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
        D3D12_TEXTURE_BARRIER* barriers = s_lin_barriers;
        for (u32 i = 0; i < count; i++) {
            D3D12_TEXTURE_BARRIER& b = barriers[i];
            b = {};
            b.SyncBefore = D3D12_BARRIER_SYNC_ALL;
            b.SyncAfter = D3D12_BARRIER_SYNC_COPY;
            b.AccessBefore = D3D12_BARRIER_ACCESS_COMMON;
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
                D3D12_TEXTURE_COPY_LOCATION src = {ld.src_buffer, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
                src.PlacedFootprint.Offset = mc.src_offset;
                src.PlacedFootprint.Footprint = {ld.format, mc.width, mc.height, 1, mc.row_pitch};
                list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            }
        }

        for (u32 i = 0; i < count; i++) {
            D3D12_TEXTURE_BARRIER& b = barriers[i];
            b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
            b.SyncAfter = D3D12_BARRIER_SYNC_ALL;
            b.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
            b.AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
        }
        list->Barrier(1, &grp);
    } else {
        for (u32 i = 0; i < count; i++) {
            const DirectLinearLoad& ld = loads[i];
            texture_barrier(list, ld.texture, true);
            for (u32 k = 0; k < ld.count; k++) {
                const LinearMipCopy& mc = mips[ld.first + k];
                D3D12_TEXTURE_COPY_LOCATION dst = {ld.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                dst.SubresourceIndex = mc.subresource;
                D3D12_TEXTURE_COPY_LOCATION src = {ld.src_buffer, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
                src.PlacedFootprint.Offset = mc.src_offset;
                src.PlacedFootprint.Footprint = {ld.format, mc.width, mc.height, 1, mc.row_pitch};
                list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            }
            texture_barrier(list, ld.texture, false);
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

struct AddrTemplateEntry {
    AddrTemplateKey key;
    ConsoleSubresourceAddressing* addressing;
    SubresourceExtent* extents;
    bool valid;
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
                                                     SubresourceExtent** extents_out, bool* owned_out) {
    *owned_out = false;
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
    for (const AddrTemplateEntry* e = g_addr_cache.buckets[bucket]; e; e = e->next) {
        if (addr_template_equal(e->key, key)) {
            *extents_out = e->extents;
            *owned_out = false;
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
                *entry = {key, nullptr, nullptr, false, g_addr_cache.buckets[bucket]};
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
            *entry = {key, a, ext, true, g_addr_cache.buckets[bucket]};
            g_addr_cache.buckets[bucket] = entry;
            g_addr_cache.count++;
            *extents_out = ext;
            *owned_out = false;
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

struct TileGroup {
    D3D12_TILED_RESOURCE_COORDINATE at; // its first tile
    u32 count;                          // 1, or the tiles of a slice's packed mips
    u32 first;                          // its tiles in TextureTiles::tiles
    u64 source;                         // title memory its texels come from, from the texture's start
    u64 source_size;
    bool mapped;
    bool unmap_pending; // its old tiles may still wait in g_sync.pending (see defer_unmap)
};

struct TextureTiles {
    u32 group_count;
    u32 mips;
    u32 standard_mips; // the desktop texture's: the mips after them are packed
    u32* tiles;        // per tile: the pool tile of a mapped group, GPU_NO_TILE otherwise
    u32* mapped;       // per subresource: how many of its groups are mapped
    bool evicted;      // tiles let go under VRAM emergency (evict_tiles_locked); remapped below 80%
    volatile long cold_evicted; // tiles let go under host-RAM pressure; cleared on demand when bound again
    TileGroup groups[1];
};

void texture_sync_touch_desktop(ID3D12Resource* texture, u32 epoch) {
    if (!texture)
        return;
    DesktopEntryMap& m = g_desktop_entries[desktop_entry_shard(texture)];
    if (!*(const volatile u32*)&m.cap)
        return;
    AcquireSRWLockShared(&m.lock);
    if (m.cap) {
        u32 sl = desktop_entry_slot(texture, m.cap);
        while (m.keys[sl]) {
            if (m.keys[sl] == texture) {
                SyncEntry* e = m.values[sl];
                if (e) {
                    if (e->touch_epoch != epoch) {
                        e->touch_epoch = epoch;
                        e->last_use_ms = GetTickCount64();
                    }
                    if (e->tiles && *(const volatile long*)&e->tiles->cold_evicted &&
                        InterlockedExchange(&e->tiles->cold_evicted, 0) != 0)
                        g_rewake_inbox.push(texture);
                }
                break;
            }
            sl = (sl + 1) & (m.cap - 1);
        }
    }
    ReleaseSRWLockShared(&m.lock);
}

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
        if (t->groups[i].mapped)
            gpu_tiles_free(t->groups[i].count, &t->tiles[t->groups[i].first]);
    free(t);
}

// The title memory of a subresource as a whole: [start, end) from the texture's start.
static void subresource_memory(const ConsolePlaneLayout& p, u32 mip, u32 slice, u64* start, u64* end) {
    *start = p.base_offset + slice * p.slice_size + p.mips[mip].offset;
    *end = *start + p.mips[mip].size;
}

// The tile groups of a reserved texture, none mapped yet; nullptr (logged) if it can't have any.
static TextureTiles* make_tiles(const SyncEntry& e, ID3D12Resource* texture) {
    const D3D12_RESOURCE_DESC1& d = e.resource->desc;
    u32 mips = desktop_mips(e.resource), base_mip = e.resource->first_mip; // desktop mip m: console base_mip + m
    u32 slices = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : d.DepthOrArraySize;
    u32 subresources = mips * slices;
    ConsoleTextureLayout layout;
    D3D12_SUBRESOURCE_TILING* tilings = (D3D12_SUBRESOURCE_TILING*)malloc(subresources * sizeof(*tilings));
    if (!tilings || !console_texture_layout(layout_desc(d), &layout) || layout.plane_count != 1) {
        free(tilings);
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
    usize size = sizeof(TextureTiles) + (group_count ? group_count - 1 : 0) * sizeof(TileGroup) +
                 (total + subresources) * sizeof(u32);
    TextureTiles* t = (TextureTiles*)malloc(size);
    if (!t) {
        free(tilings);
        LOG_E("d3d12", "out of memory for the tiles of a texture at 0x%llx", e.start);
        return nullptr;
    }
    t->group_count = group_count;
    t->mips = mips;
    t->standard_mips = standard;
    t->evicted = false;
    t->cold_evicted = 0;
    t->tiles = (u32*)&t->groups[group_count ? group_count : 1];
    t->mapped = t->tiles + total;
    memset(t->tiles, 0xff, total * sizeof(u32));
    memset(t->mapped, 0, subresources * sizeof(u32));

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
                        TileGroup& tg = t->groups[g++];
                        tg.at = {x, y, z, sub};
                        tg.count = 1;
                        tg.first = first++;
                        tg.mapped = tg.unmap_pending = false;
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
            TileGroup& tg = t->groups[g++];
            tg.at = {0, 0, 0, s * mips + standard};
            tg.count = packed.NumTilesForPackedMips;
            tg.first = first;
            tg.mapped = tg.unmap_pending = false;
            tg.source = lo;
            tg.source_size = hi - lo;
            first += packed.NumTilesForPackedMips;
        }
    }
    free(tilings);
    if (first > total) {
        LOG_E("d3d12", "tiles of a texture at 0x%llx don't add up (%u of %u)", e.start, first, total);
        free(t);
        return nullptr;
    }
    return t;
}

// Tile mapping changes of one texture, gathered into few UpdateTileMappings calls.
#define TILE_BATCH 256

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
static void add_group(ID3D12Resource* texture, TileBatch* b, ID3D12Heap* heap, const TileGroup& g,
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

// A group whose title memory went away: the title orders such changes (ClearPageMappings,
// CopyPageMappings) after its earlier work, which may still sample the texture there. So its tiles stay
// mapped until the work counted until now (`point`, one per texture update) finished, and are unmapped
// then (issue_unmaps), on the tile queue like every mapping change: the tile queue itself never waits for
// title queues. Later work reads the old texels meanwhile, where the console would read memory the title
// no longer uses. False if there was no memory to note it (the caller unmaps it now). Sync lock held.
static bool defer_unmap(ID3D12Resource* texture, const TileGroup& g, const u32* tiles, const GpuRetirePoint& point) {
    if ((u32)g_sync.pending_count == g_sync.pending_capacity) {
        u32 capacity = g_sync.pending_capacity ? g_sync.pending_capacity * 2 : 64;
        PendingUnmap* grown = (PendingUnmap*)realloc(g_sync.pending, capacity * sizeof(PendingUnmap));
        if (!grown)
            return false;
        g_sync.pending = grown;
        g_sync.pending_capacity = capacity;
    }
    if (g_sync.pending_tiles_count + g.count > g_sync.pending_tiles_capacity) {
        u32 capacity = g_sync.pending_tiles_capacity ? g_sync.pending_tiles_capacity : 256;
        while (capacity < g_sync.pending_tiles_count + g.count)
            capacity *= 2;
        u32* grown = (u32*)realloc(g_sync.pending_tiles, capacity * sizeof(u32));
        if (!grown)
            return false;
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
    return true;
}

// A group with an unmapping pending is mapped again: it takes its old tiles back, which the GPU still maps
// it to, so work that may still run keeps reading them, and the upload refills them in queue order. The
// unmapping is dropped (it would undo the mapping). False if it has none left (issued already): the
// caller maps new tiles. Sync lock held.
static bool take_back_unmap(ID3D12Resource* texture, TileGroup& g, u32* tiles) {
    g.unmap_pending = false;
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
        TileGroup g = {};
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

static void count_mapped(TextureTiles* t, const TileGroup& g, s32 change) {
    if (g.count == 1 && g.at.Subresource % t->mips < t->standard_mips) {
        t->mapped[g.at.Subresource] += change;
        return;
    }
    u32 slice_start = g.at.Subresource - g.at.Subresource % t->mips;
    for (u32 m = t->standard_mips; m < t->mips; m++)
        t->mapped[slice_start + m] += change;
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
                         u64 bm_base_page = 0, u64 bm_pages = 0) {
    TextureTiles* t = e.tiles;
    bool any = false, changed = false, point_taken = false;
    GpuRetirePoint point; // for the unmappings, taken at the first
    // Mips no view reads (more detailed than the first viewed one) get no tiles: their memory is
    // another texture's while the title streams this one (see ConsoleResource::view_first_mip).
    u32 first_mip = e.resource->view_first_mip == 0xFFFFFFFFu ? 0 : e.resource->view_first_mip;
    for (u32 i = 0; i < t->group_count; i++) {
        TileGroup& g = t->groups[i];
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
        bool want =
            viewed && any_mapped && group_mapped && !t->evicted && !*(const volatile long*)&t->cold_evicted;
        if (want != g.mapped) {
            u32* tiles = &t->tiles[g.first];
            if (want) {
                if (g.unmap_pending && take_back_unmap(texture, g, tiles)) {
                    // mapped to them still: no change
                } else {
                    if (g.count > TILE_BATCH || !gpu_tiles_alloc_class(g.count, tiles, GPU_TILE_TEXTURE))
                        continue; // without VRAM its texels read zero (the pool logged why)
                    add_group(texture, &s_map_batch, gpu_tile_heap(tiles[0]), g, tiles);
                }
            } else {
                if (!point_taken) {
                    gpu_retire_point(&point);
                    point_taken = true;
                }
                if (defer_unmap(texture, g, tiles, point)) {
                    g.unmap_pending = true;
                } else {
                    LOG_E_ONCE("d3d12", "out of memory deferring tile unmappings; work still running may "
                                        "read zeros from such textures");
                    add_group(texture, &s_unmap_batch, nullptr, g, tiles);
                    add_freed(tiles, g.count); // mapped until the unmapping runs
                }
                for (u32 k = 0; k < g.count; k++)
                    tiles[k] = GPU_NO_TILE;
            }
            g.mapped = want;
            count_mapped(t, g, want ? 1 : -1);
            changed = true;
        }
        any |= g.mapped;
    }
    flush_tiles(texture, &s_map_batch);
    flush_tiles(texture, &s_unmap_batch);
    if (changed)
        keep_source(sources, texture); // room was checked before
    if (any)
        e.last_use_ms = GetTickCount64();
    return any;
}

// Tile residency under VRAM or host-RAM/commit pressure.
// Tier 1 (VRAM emergency): when DXGI local usage passes 92% of budget, resident tile groups of
// least-recently-used textures are let go through defer_unmap until pool-used falls under 88%, latched
// until usage drops below 80%.
// Tier 2 (host-RAM/commit pressure): on 16 GiB RAM systems, VRAM tile heaps also charge system commit.
// When host available RAM falls below 768 MiB or commit reaches 86% while pool_used > 3 GiB, cold
// textures untouched for >= 30 s are unmapped (up to 512 MiB per 15 s cooldown) with `cold_evicted = 1`
// so any texture bound again seamlessly wakes and re-uploads via g_rewake_inbox.
static bool tile_eviction_due() {
    u64 now = GetTickCount64();
    return now - (u64)g_sync.evict_check_ms >= 1000;
}

static int evict_candidate_cmp(const void* a, const void* b) {
    u64 x = ((const EvictCandidate*)a)->last_use, y = ((const EvictCandidate*)b)->last_use;
    return x < y ? -1 : x > y ? 1 : 0;
}

static int evict_candidate_cold_cmp(const void* a, const void* b) {
    const EvictCandidate* ca = (const EvictCandidate*)a;
    const EvictCandidate* cb = (const EvictCandidate*)b;
    if (ca->min_heap != cb->min_heap)
        return ca->min_heap < cb->min_heap ? -1 : 1; // lowest texture heaps first (allocated 255..down)
    return ca->last_use < cb->last_use ? -1 : ca->last_use > cb->last_use ? 1 : 0;
}

static u64 unmap_evict_candidates_locked(u32 n, u64 need, bool cold_mode, u32* evicted_entries_out) {
    GpuRetirePoint point = {};
    bool point_taken = false;
    u64 freed = 0;
    u32 evicted_entries = 0;
    for (u32 i = 0; i < n && freed < need; i++) {
        SyncEntry& e = *g_sync.evict_candidates[i].entry;
        TextureTiles* t = e.tiles;
        ID3D12Resource* texture = e.resource ? e.resource->texture : nullptr;
        if (!t || !texture || t->evicted || (cold_mode && *(const volatile long*)&t->cold_evicted))
            continue;
        if (cold_mode)
            InterlockedExchange(&t->cold_evicted, 1);
        else
            t->evicted = true;
        evicted_entries++;
        for (u32 gi = 0; gi < t->group_count; gi++) {
            TileGroup& g = t->groups[gi];
            if (!g.mapped || g.unmap_pending)
                continue;
            u32* tiles = &t->tiles[g.first];
            if (!point_taken) {
                gpu_retire_point(&point);
                point_taken = true;
            }
            if (defer_unmap(texture, g, tiles, point)) {
                g.unmap_pending = true;
            } else {
                add_group(texture, &s_unmap_batch, nullptr, g, tiles);
                add_freed(tiles, g.count); // mapped until the unmapping runs
            }
            for (u32 k = 0; k < g.count; k++)
                tiles[k] = GPU_NO_TILE;
            g.mapped = false;
            count_mapped(t, g, -1);
            freed += (u64)g.count * GPU_TILE_SIZE;
        }
        flush_tiles(texture, &s_unmap_batch);
    }
    *evicted_entries_out = evicted_entries;
    return freed;
}

static bool evict_tiles_locked() {
    u64 now = GetTickCount64();
    LONG64 last = g_sync.evict_check_ms;
    if (now - (u64)last < 1000 ||
        InterlockedCompareExchange64(&g_sync.evict_check_ms, (LONG64)now, last) != last)
        return false;
    gpu_tiles_reclaim();
    GpuVideoMemory vm = {};
    if (!gpu_video_memory(&vm) || !vm.local_budget)
        return false;
    u64 pool_used = 0, pool_reserved = 0;
    gpu_tile_usage(&pool_used, &pool_reserved);
    const u64 other = vm.local_usage > pool_reserved ? vm.local_usage - pool_reserved : 0;
    const u64 hi = vm.local_budget * 92 / 100;
    const u64 lo = vm.local_budget * 80 / 100;
    if (pool_reserved + other <= lo && g_sync.evict_latched) {
        g_sync.evict_latched = false;
        bool any = false;
        sync_span_index_for_each(&g_sync.span_index, [&](const SyncSpanItem& it) {
            SyncEntry& e = *(SyncEntry*)it.payload;
            if (e.tiles && e.tiles->evicted) {
                e.tiles->evicted = false;
                mark_entry_dirty_locked(e);
                any = true;
            }
        });
        if (any)
            return true;
    }

    bool vram_pressure = pool_reserved + other >= hi && !g_sync.evict_latched;
    bool cold_mode = false;
    u64 need = 0;
    u64 avail_phys = 0, commit_used = 0, commit_limit = 0;
    if (vram_pressure) {
        const u64 target_used = vm.local_budget * 88 / 100 > other ? vm.local_budget * 88 / 100 - other : 0;
        if (pool_used > target_used)
            need = pool_used - target_used;
    } else if (pool_used > MiB(3072) && now - g_sync.cold_evict_ms >= 15000) {
        PERFORMANCE_INFORMATION pi = {};
        pi.cb = sizeof(pi);
        if (K32GetPerformanceInfo(&pi, sizeof(pi))) {
            avail_phys = (u64)pi.PhysicalAvailable * pi.PageSize;
            commit_used = (u64)pi.CommitTotal * pi.PageSize;
            commit_limit = (u64)pi.CommitLimit * pi.PageSize;
            bool ram_low = avail_phys < MiB(768);
            bool commit_high = commit_limit && commit_used * 100 >= commit_limit * 86;
            if (ram_low || commit_high) {
                cold_mode = true;
                u64 over_floor = pool_used - MiB(3072);
                need = over_floor < MiB(512) ? over_floor : MiB(512);
            }
        }
    }
    if (!need)
        return false;

    u32 n = 0;
    u64 total_cold_bytes = 0;
    sync_span_index_for_each(&g_sync.span_index, [&](const SyncSpanItem& it) {
        SyncEntry& e = *(SyncEntry*)it.payload;
        if (!e.tiles || e.tiles->evicted || !e.resource || e.resource->host_written)
            return;
        if (cold_mode) {
            if (*(const volatile long*)&e.tiles->cold_evicted)
                return;
            if (now < e.last_use_ms || now - e.last_use_ms < 30000)
                return;
        }
        u64 bytes = 0;
        u32 min_heap = UINT32_MAX;
        for (u32 i = 0; i < e.tiles->group_count; i++) {
            const TileGroup& g = e.tiles->groups[i];
            if (g.mapped) {
                bytes += (u64)g.count * GPU_TILE_SIZE;
                u32 t0 = e.tiles->tiles[g.first];
                if (t0 != GPU_NO_TILE) {
                    u32 h = t0 / GPU_TILE_HEAP_TILES;
                    if (h < min_heap)
                        min_heap = h;
                }
            }
        }
        if (!bytes)
            return;
        if (n == g_sync.evict_capacity) {
            u32 cap = g_sync.evict_capacity ? g_sync.evict_capacity * 2 : 1024;
            EvictCandidate* grown =
                (EvictCandidate*)realloc(g_sync.evict_candidates, cap * sizeof(EvictCandidate));
            if (!grown)
                return;
            g_sync.evict_candidates = grown;
            g_sync.evict_capacity = cap;
        }
        g_sync.evict_candidates[n++] = {&e, e.last_use_ms, bytes, min_heap};
        total_cold_bytes += bytes;
    });
    if (!n || (cold_mode && total_cold_bytes < MiB(32))) {
        if (cold_mode)
            g_sync.cold_evict_ms = now;
        return false;
    }
    qsort(g_sync.evict_candidates, n, sizeof(EvictCandidate),
          cold_mode ? evict_candidate_cold_cmp : evict_candidate_cmp);
    u32 evicted_entries = 0;
    u64 freed = unmap_evict_candidates_locked(n, need, cold_mode, &evicted_entries);
    if (evicted_entries) {
        if (cold_mode) {
            g_sync.cold_evict_ms = now;
            u64 tex_used = 0, tex_reserved = 0;
            u32 heaps_rel = 0;
            gpu_tile_class_usage(&tex_used, &tex_reserved, &heaps_rel);
            LOG_I("d3d12",
                  "cold tile eviction (RAM %llu MiB free, commit %llu/%llu MiB): %u textures let go, "
                  "%llu MiB freed (pool %llu / %llu MiB heaps, tex %llu / %llu MiB, reclaimed %u)",
                  (unsigned long long)(avail_phys >> 20), (unsigned long long)(commit_used >> 20),
                  (unsigned long long)(commit_limit >> 20), evicted_entries,
                  (unsigned long long)(freed >> 20), (unsigned long long)(pool_used >> 20),
                  (unsigned long long)(pool_reserved >> 20), (unsigned long long)(tex_used >> 20),
                  (unsigned long long)(tex_reserved >> 20), heaps_rel);
        } else {
            g_sync.evict_latched = true;
            LOG_I("d3d12", "tile eviction: %u textures let go, %llu MiB freed (VRAM %llu of %llu MiB)",
                  evicted_entries, (unsigned long long)(freed >> 20),
                  (unsigned long long)(vm.local_usage >> 20), (unsigned long long)(vm.local_budget >> 20));
        }
    }
    return evicted_entries != 0;
}

// A texture to detile in this submission: its subresources' places in the scratch ring.
// Memory the GPU can't see as one block (frames that don't follow each other) is copied as it is into
// the staging ring first, and detiled from there: only the span the loaded subresources read.
#define NOT_STAGED ~0ull

struct Load {
    SyncEntry* entry;
    ID3D12Resource* texture;
    u64 source;               // desktop GPU address of the texture's memory from `span_start` on
    u64 staged;               // offset of its copy in this submission's staging region, or NOT_STAGED
    u64 span_start, span_end; // the memory read, from the texture's start (all of it when not staged)
    u32 first, count;         // in s_copies
    bool linear_direct;       // staged straight into staging ring with desktop row pitch (skip scratch/untile)
    bool all_mapped;          // every page of [e.start, e.end) is mapped (allows direct memcpy row loop)
    u8 dir_fail;              // plan_copy_from_title_memory failure reason for staged linear loads
    u64 dirty_strips;         // preserved dirty strip mask for ring-alloc rollback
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
static LinearMipCopy s_linear_mips[MAX_UPLOADS * 16];     // under g_sync.lock
static Load s_loads[MAX_UPLOADS];                         // under g_sync.lock
static DirectLinearLoad s_direct_linear[MAX_UPLOADS];     // under g_sync.lock
static D3D12_TEXTURE_BARRIER s_tex_barriers[MAX_UPLOADS]; // under g_sync.lock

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
static void retire_tiles(ID3D12Resource* texture, TextureTiles* t) {
    bool mapped = false;
    for (u32 i = 0; t && i < t->group_count && !mapped; i++)
        mapped = t->groups[i].mapped;
    if (!mapped || !texture) {
        free_tiles(t); // nothing mapped (or no texture to have mapped them)
        return;
    }
    if ((u32)g_sync.removed_count == g_sync.removed_capacity) {
        u32 capacity = g_sync.removed_capacity ? g_sync.removed_capacity * 2 : 64;
        RemovedTexture* grown = (RemovedTexture*)realloc(g_sync.removed, capacity * sizeof(RemovedTexture));
        if (!grown) {
            LOG_E_ONCE("d3d12", "out of memory removing textures; their tiles are lost");
            return; // lost rather than handed out while work may write them
        }
        g_sync.removed = grown;
        g_sync.removed_capacity = capacity;
    }
    texture->AddRef();
    g_sync.removed[g_sync.removed_count] = {texture, t};
    g_sync.removed_count = g_sync.removed_count + 1;
}

// Unmaps the tiles of removed textures on the tile queue; the textures go once that is counted
// (submit_tile_changes). Sync lock held.
static void unmap_removed() {
    for (long i = 0; i < g_sync.removed_count; i++) {
        RemovedTexture& r = g_sync.removed[i];
        if (!r.tiles)
            continue; // unmapped already
        for (u32 k = 0; k < r.tiles->group_count; k++) {
            TileGroup& g = r.tiles->groups[k];
            if (!g.mapped)
                continue;
            u32* tiles = &r.tiles->tiles[g.first];
            add_group(r.texture, &s_unmap_batch, nullptr, g, tiles);
            add_freed(tiles, g.count);
            g.mapped = false;
        }
        flush_tiles(r.texture, &s_unmap_batch);
        free(r.tiles);
        r.tiles = nullptr;
    }
}

// Counts the tile mapping changes made on the tile queue, so title submissions counted after this wait
// for them (gpu_queue_follow_tiles), then lets go of what they unmapped: the tiles go back to the pool
// and removed textures are retired, each reused or released once the work counted until now finished.
// Sync lock held.
static void submit_tile_changes() {
    if (g_sync.tiles_changed)
        gpu_queue_execute(g_sync.tile_queue, g_sync.tile_slot, 0, nullptr);
    g_sync.tiles_changed = false;
    u32 freed_n = g_sync.freed_count;
    gpu_tiles_free(freed_n, g_sync.freed);
    g_sync.freed_count = 0;
    if (freed_n)
        gpu_tiles_reclaim();
    for (long i = 0; i < g_sync.removed_count; i++)
        gpu_retire(g_sync.removed[i].texture); // (hands over the reference retire_tiles took)
    g_sync.removed_count = 0;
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

static void maybe_demote_strips_locked(SyncEntry& e, u64* entry_dirty_strips, DemotedStrip* demoted,
                                       u32* demoted_count, u32 demoted_cap) {
    if (!e.loaded || !e.strip_count || !demoted || !demoted_count || *demoted_count >= demoted_cap)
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
    u8 old_cnt = e.strip_count;
    u8 old_shift = e.strip_shift;
    u64 span = e.end - e.start;
    strip_entries_remove(e.resource);
    e.strip_count = 0;
    e.strip_shift = 0;
    e.dirty_strips = ~0ull;
    e.full_strip_streak = 0;
    *entry_dirty_strips = ~0ull;
    bool shared = false;
    sync_span_index_for_each_at_start(&g_sync.span_index, e.start, [&](const SyncSpanItem& it) {
        const SyncEntry* o = (const SyncEntry*)it.payload;
        if (o != &e && o->end - e.start == span && o->strip_count == old_cnt && o->strip_shift == old_shift)
            shared = true;
    });
    if (!shared)
        demoted[(*demoted_count)++] = {e.start, span, old_cnt, old_shift};
}

static bool record_uploads(ID3D12GraphicsCommandList8* list, TextureUploadSources* sources, GpuRing* scratch,
                           GpuRing* staging, bool* used_pt = nullptr, bool* hit_limit = nullptr,
                           DemotedStrip* demoted_out = nullptr, u32* demoted_count = nullptr,
                           u32 demoted_cap = 0);

bool texture_sync_record(u32 slot, u64* number, ID3D12GraphicsCommandList8* list,
                         TextureUploadSources* sources, GpuRing* scratch, GpuRing* staging) {
    report_refused();
    mem_poll_device_writes(); // finished ones mark their textures
    if (!g_sync.removed_count && !g_sync.dirty && !g_sync.pending_count && !g_add_inbox.pending &&
        !g_mark_res_inbox.pending && !g_watch_inbox.pending && !g_strip_watch_inbox.pending &&
        !g_rewake_inbox.pending && !tile_eviction_due())
        return false;
    u64 ref_base = 0, ref_size = 0;
    DemotedStrip demoted[16];
    u32 demoted_n = 0;
    AcquireSRWLockExclusive(&g_sync.lock);
    src_set_reset_locked(sources);
    bool refused_cpu = drain_inboxes_locked(&ref_base, &ref_size);
    issue_unmaps(); // before the uploads, whose mappings may map such a group again
    unmap_removed();
    bool evicted_any = evict_tiles_locked();
    bool recorded = g_sync.dirty && record_uploads(list, sources, scratch, staging, nullptr, nullptr, demoted,
                                                   &demoted_n, ARRAY_COUNT(demoted));
    recorded = recorded || evicted_any;
    submit_tile_changes();
    drop_unmaps();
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

bool texture_sync_submit(ID3D12CommandQueue* queue, u32 slot, u64* number, ID3D12GraphicsCommandList8* list,
                         TextureUploadSources* sources, GpuRing* scratch, GpuRing* staging,
                         bool* all_drained) {
    *number = 0;
    if (all_drained)
        *all_drained = false;
    report_refused();
    bool prof = prof_enabled();
    u64 ts0 = prof ? prof_now_qpc() : 0;
    mem_poll_device_writes(); // finished ones mark their textures
    u64 ts1 = prof ? prof_now_qpc() : 0;
    if (prof)
        prof_record(PROF_TS_POLL_DEV, prof_qpc_to_us(ts1 - ts0));
    if (!g_sync.removed_count && !g_sync.dirty && !g_sync.pending_count && !g_add_inbox.pending &&
        !g_mark_res_inbox.pending && !g_watch_inbox.pending && !g_strip_watch_inbox.pending &&
        !g_rewake_inbox.pending && !tile_eviction_due()) {
        if (all_drained)
            *all_drained = true;
        list->Close(); // taken again by the pool's next begin
        return false;
    }
    u64 ref_base = 0, ref_size = 0;
    DemotedStrip demoted[16];
    u32 demoted_n = 0;
    AcquireSRWLockExclusive(&g_sync.lock);
    src_set_reset_locked(sources);
    u64 ts2 = prof ? prof_now_qpc() : 0;
    bool refused_cpu = drain_inboxes_locked(&ref_base, &ref_size);
    issue_unmaps(); // before the uploads, whose mappings may map such a group again
    unmap_removed();
    bool evicted_any = evict_tiles_locked();
    u64 ts3 = prof ? prof_now_qpc() : 0;
    bool used_pt = false;
    bool hit_limit = false;
    bool recorded = g_sync.dirty && record_uploads(list, sources, scratch, staging, &used_pt, &hit_limit,
                                                   demoted, &demoted_n, ARRAY_COUNT(demoted));
    recorded = recorded || evicted_any;
    u64 ts4 = prof ? prof_now_qpc() : 0;
    submit_tile_changes(); // on the same queue: the mappings run before the uploads
    drop_unmaps();
    u64 ts5 = prof ? prof_now_qpc() : 0;
    HRESULT hr = list->Close();
    recorded = recorded && SUCCEEDED(hr);
    // Submitted before other threads go on: memory of a texture let go of meanwhile (texture_sync_remove
    // waits for the lock) is retired against a point that includes these uploads. No number is reserved
    // ahead: the queue has other users, whose submissions would be counted before an unfinished one.
    if (recorded || sources->count) {
        if (recorded && used_pt) {
            u64 pt0 = prof ? prof_now_qpc() : 0;
            gpu_page_tables_submit_polled(queue);
            if (prof)
                prof_record(PROF_UPLOADS_PT_SUBMIT, prof_qpc_to_us(prof_now_qpc() - pt0), 0, "d3d12",
                            "UploadsPTSubmit");
        }
        ID3D12CommandList* lists[1] = {list};
        *number = gpu_queue_execute(queue, slot, recorded ? 1 : 0, lists);
    }
    SyncReportSnapshot snap;
    bool do_report = snapshot_sync_stats_locked(&snap);
    if (all_drained)
        *all_drained = (!hit_limit && g_sync.removed_count == 0 && (!g_sync.pending_count || !unmaps_due()));
    ReleaseSRWLockExclusive(&g_sync.lock);
    if (demoted_n)
        unwatch_demoted_strips(demoted, demoted_n);
    report_refused_cpu(refused_cpu, ref_base, ref_size);
    if (do_report)
        log_sync_stats(snap);
    console_memory_check(); // textures made meanwhile, tiles mapped now
    if (prof) {
        u64 ts6 = prof_now_qpc();
        prof_record(PROF_TS_LOCK_WAIT, prof_qpc_to_us(ts2 - ts1));
        prof_record(PROF_TS_UNMAPS, prof_qpc_to_us((ts3 - ts2) + (ts5 - ts4)));
        prof_record(PROF_TS_EXEC_CLOSE, prof_qpc_to_us(ts6 - ts5), sources->count);
    }
    return recorded;
}

// Records the uploads of marked textures into `list`, mapping reserved textures' tiles on the way.
// Returns whether anything was recorded. Sync lock held.
static bool record_uploads(ID3D12GraphicsCommandList8* list, TextureUploadSources* sources, GpuRing* scratch,
                           GpuRing* staging, bool* used_pt, bool* hit_limit, DemotedStrip* demoted_out,
                           u32* demoted_count, u32 demoted_cap) {
    if (hit_limit)
        *hit_limit = false;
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
            (budget_full && !g_sync.dirty_linear && !g_sync.dirty_urgent)) {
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
        bool urgent = e.resource->host_written;
        bool full = load_count == MAX_UPLOADS || copy_count + subresources > ARRAY_COUNT(s_copies) ||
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
        u64 mapped_bm[64];
        const u64* bm_ptr = nullptr;
        bool mapped, any_mapped;
        if (bm_pages && bm_pages <= ARRAY_COUNT(mapped_bm) * 64) {
            u64 mapped_count = mem_mapped_pages((const void*)e.start, e_size, mapped_bm);
            mapped = mapped_count == bm_pages;
            any_mapped = mapped_count != 0;
            bm_ptr = mapped_bm;
        } else {
            mapped = mem_is_mapped((const void*)e.start, e_size);
            any_mapped = mapped || mem_any_mapped((const void*)e.start, e_size);
        }
        // Never filled, and a GPU copy into it is coming: loaded anyway, with zeros for memory that isn't
        // mapped, so what the copy doesn't write isn't what its place in the tile pool held (reserved
        // textures read zeros from tiles without memory already).
        bool zero_fill = !any_mapped && urgent && !e.loaded && !e.resource->reserved;
        if (traced)
            trace_contents(full ? "loading (or deferred)" : "loading", e);
        u64 entry_dirty_strips = e.dirty_strips;
        u8 dir_fail = 0;
        ConsoleTextureLayout cached_layout;
        bool cached_layout_valid = false;
        bool pt_writable_checked = false;
        bool pt_has_writable = false;
        if (mapped && e.linear) {
            u32 cur_map_epoch = (u32) * (const volatile long*)&g_sync.map_epoch;
            u32 cur_win_gen = gpu_window_generation();
            bool skip_direct = false;
            if (!e.resource->reserved && cur_map_epoch && e.no_direct_map_epoch == cur_map_epoch &&
                (e.no_direct_fail == 7 || (e.no_direct_fail == 8 && e.no_direct_win_gen == cur_win_gen))) {
                pt_writable_checked = true;
                pt_has_writable = gpu_page_tables_any_writable_tile(e.start, e_size);
                if (!pt_has_writable) {
                    dir_fail = e.no_direct_fail;
                    skip_direct = true;
                } else {
                    e.no_direct_map_epoch = 0;
                    e.no_direct_fail = 0;
                }
            }
            if (!skip_direct) {
                if (direct_linear_count == MAX_UPLOADS ||
                    direct_linear_mip_count + subresources > ARRAY_COUNT(s_linear_mips)) {
                    emit_direct_linear_copies(list, direct_linear, direct_linear_count, s_linear_mips);
                    direct_linear_count = 0;
                    direct_linear_mip_count = 0;
                }
                if (plan_copy_from_title_memory(e.resource, e_size, sources, used_pt,
                                                &direct_linear[direct_linear_count], s_linear_mips,
                                                ARRAY_COUNT(s_linear_mips), &direct_linear_mip_count,
                                                &dir_fail, &cached_layout, &cached_layout_valid)) {
                    e.no_direct_map_epoch = 0;
                    e.no_direct_fail = 0;
                    direct_linear_count++;
                    if (prof)
                        scan_map += prof_now_qpc() - t_map;
                    if (traced)
                        LOG_I("d3d12", "texture trace: %p copied from title memory", (void*)e.resource);
                    maybe_demote_strips_locked(e, &entry_dirty_strips, demoted_out, demoted_count,
                                               demoted_cap);
                    push_entry_watches(e, entry_dirty_strips, &watch_count, &strip_watch_count);
                    clear_entry_dirty_locked(e);
                    e.loaded = true;
                    update_resource_sync_state_locked(e);
                    copied = true;
                    g_sync.stats.linear_copied++;
                    g_sync.stats.uploads_by_reason[e.last_mark_reason]++;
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
                    if (kind) {
                        e.no_direct_map_epoch = cur_map_epoch;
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
            maybe_demote_strips_locked(e, &entry_dirty_strips, demoted_out, demoted_count, demoted_cap);
            push_entry_watches(e, entry_dirty_strips, &watch_count, &strip_watch_count);
        }
        clear_entry_dirty_locked(e);
        if (!any_mapped && !zero_fill) {
            // Nothing to read yet: pages arrive with a later mapping, which marks it again. Tiles of
            // memory the title unmapped go now.
            if (e.tiles) {
                u64 t0 = prof ? prof_now_qpc() : 0;
                update_tiles(sources, e, e.resource->texture, false, false);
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
              (pt_writable_checked ? pt_has_writable : gpu_page_tables_any_writable_tile(e.start, e_size)))) {
            u32 lin_count = 0;
            u64 lin_start = ALIGN_UP(staged_total, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
            u64 lin_end = lin_start;
            if (plan_staged_linear(e, entry_dirty_strips, &s_copies[copy_count],
                                   ARRAY_COUNT(s_copies) - copy_count, &lin_count, &lin_end,
                                   cached_layout_valid ? &cached_layout : nullptr)) {
                if (prof)
                    scan_res += prof_now_qpc() - t_res;
                keep_source(sources, texture);
                if (zero_fill)
                    InterlockedIncrement(&g_sync.zero_filled);
                loads[load_count++] = {&e,         texture,   0,    lin_start, 0,        lin_end - lin_start,
                                       copy_count, lin_count, true, mapped,    dir_fail, entry_dirty_strips};
                copy_count += lin_count;
                staged_total = lin_end;
                continue;
            }
        }
        if (!e.addressing)
            e.addressing = make_addressing(e.resource, subresources, &e.extents, &e.addressing_owned);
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
            if (!e.tiles) {
                e.tiles = make_tiles(e, texture);
                if (e.tiles)
                    desktop_entry_insert(texture, &e);
            }
            bool tiles_ok =
                e.tiles && update_tiles(sources, e, texture, mapped, any_mapped, bm_ptr, bm_base, bm_pages);
            if (prof)
                scan_tiles += prof_now_qpc() - t_tiles;
            if (!tiles_ok) {
                if (traced)
                    LOG_I("d3d12", "texture trace: %p has no tile with memory", (void*)e.resource);
                continue;
            }
            mapped_subresources = e.tiles->mapped;
        }
        u32 count = 0;
        u64 offset = total;
        if (!plan_texture(e.resource, mapped_subresources, &s_copies[copy_count],
                          ARRAY_COUNT(s_copies) - copy_count, &count, &offset)) {
            if (traced)
                LOG_I("d3d12", "texture trace: %p can't be loaded (no upload plan)", (void*)e.resource);
            continue;
        }
        keep_source(sources, texture);
        GpuAddress window = {};
        if (traced)
            LOG_I("d3d12", "texture trace: %p detiled on the GPU (%u subresources)", (void*)e.resource,
                  count);
        if (zero_fill)
            InterlockedIncrement(&g_sync.zero_filled);
        // The GPU's copy where the page tables hold one (GPU work may have written it), else title memory
        // (staged: unmapped memory reads zeros there).
        bool is_pt = false;
        u64 t_tr = prof ? prof_now_qpc() : 0;
        bool has_window = any_mapped && gpu_translate_current(e.start, e.end - e.start, &window, &is_pt);
        if (prof)
            scan_trans += prof_now_qpc() - t_tr;
        if (has_window) {
            if (is_pt) {
                if (used_pt)
                    *used_pt = true;
                g_sync.stats.direct_pt_loads++;
            } else {
                g_sync.stats.direct_win_loads++;
            }
            keep_source(sources, window.buffer);
            loads[load_count++] = {&e,         texture, window.desktop_address,
                                   NOT_STAGED, 0,       e.end - e.start,
                                   copy_count, count,   false,
                                   mapped,     0,       entry_dirty_strips};
        } else {
            u64 span_start, span_end;
            staged_span(e, &s_copies[copy_count], count, &span_start, &span_end);
            u64 st_off = ALIGN_UP(staged_total, (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
            loads[load_count++] = {&e,         texture, 0,     st_off, span_start, span_end,
                                   copy_count, count,   false, mapped, dir_fail,   entry_dirty_strips};
            staged_total = ALIGN_UP(st_off + (span_end - span_start), (u64)D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        }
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
        emit_direct_linear_copies(list, direct_linear, direct_linear_count, s_linear_mips);
        direct_linear_count = 0;
        direct_linear_mip_count = 0;
    }
    u64 r1 = prof ? prof_now_qpc() : 0;
    u64 base = 0, staged_base = 0;
    if (load_count && ((total && !gpu_ring_alloc(scratch, total, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &base)) ||
                       (staged_total &&
                        !gpu_ring_alloc(staging, staged_total, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &staged_base)))) {
        if (hit_limit)
            *hit_limit = true;
        for (u32 l = 0; l < load_count; l++) // with the next submission
            mark_entry_dirty_locked(*loads[l].entry, (TextureMarkReason)loads[l].entry->last_mark_reason,
                                    loads[l].dirty_strips);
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
    g_sync.stats.batches++;
    if (load_count == MAX_UPLOADS)
        g_sync.stats.batches_cap64++;
    for (u32 l = 0; l < load_count; l++) {
        const Load& ld = loads[l];
        ld.entry->loaded = true;
        update_resource_sync_state_locked(*ld.entry);
        if (ld.linear_direct)
            g_sync.stats.linear_copied++;
        else
            g_sync.stats.detiled_loads++;
        g_sync.stats.subresources += ld.count;
        if (ld.entry->resource->reserved)
            g_sync.stats.reserved_loads++;
        u64 span_bytes = ld.span_end - ld.span_start;
        if (ld.staged != NOT_STAGED)
            g_sync.stats.staged_bytes += span_bytes;
        else
            g_sync.stats.direct_bytes += span_bytes;
        g_sync.stats.uploads_by_reason[ld.entry->last_mark_reason]++;
        note_hot_up_locked(*ld.entry, ld.staged != NOT_STAGED ? span_bytes : 0, ld.dir_fail);
    }
    if (total)
        keep_source(sources, scratch->buffer);
    if (staged_total) {
        keep_source(sources, staging->buffer);
        for (u32 l = 0; l < load_count; l++) {
            Load& ld = loads[l];
            if (ld.staged == NOT_STAGED)
                continue;
            if (ld.linear_direct) {
                for (u32 k = 0; k < ld.count; k++) {
                    const SubresourceCopy& c = s_copies[ld.first + k];
                    u8* dst = staging->mapped + staged_base + c.offset;
                    const u8* src = (const u8*)(ld.entry->start + c.src_offset);
                    // Through mem_copy_mapped only: memory may be unmapped meanwhile, and pages never
                    // written read as zeros without being backed.
                    if (c.src_pitch == c.row_pitch) {
                        mem_copy_mapped(dst, src, (u64)(c.block_rows - 1) * c.src_pitch + c.row_bytes, true);
                    } else {
                        mem_copy_mapped_2d(dst, c.row_pitch, src, c.src_pitch, c.row_bytes, c.block_rows,
                                           true);
                    }
                }
            } else {
                mem_copy_mapped(staging->mapped + staged_base + ld.staged,
                                (const void*)(ld.entry->start + ld.span_start), ld.span_end - ld.span_start,
                                !ld.entry->resource->reserved);
                ld.source = staging->address + staged_base + ld.staged;
            }
        }
    }
    u64 r_copy = prof ? prof_now_qpc() : 0;

    // Detile swizzled loads into the scratch ring (setting pipeline/root-signature once), then copy all
    // loads (both detiled from scratch and linear_direct from staging) into textures.
    if (total > 0) {
        scratch_barrier(list, scratch->buffer, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        if (gpu_untile_begin(list)) {
            u64 bound_source = 0;
            for (u32 l = 0; l < load_count; l++) {
                const Load& ld = loads[l];
                if (ld.linear_direct)
                    continue;
                u32 mips = desktop_mips(ld.entry->resource);
                for (u32 k = 0; k < ld.count; k++) {
                    const SubresourceCopy& c = s_copies[ld.first + k];
                    ConsoleSubresourceAddressing a = ld.entry->addressing[c.slice * mips + c.mip];
                    a.base -= ld.span_start; // the source starts there (staged_span starts at or before the base)
                    gpu_untile_dispatch(list, ld.source, a, scratch->address + base + c.offset, (u32)c.row_pitch,
                                        (u32)c.slice_pitch, &bound_source);
                }
            }
        }
    }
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
    if (!has_dup_tex) {
        D3D12_BUFFER_BARRIER pre_buf = {D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                        D3D12_BARRIER_SYNC_COPY,
                                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                        scratch->buffer,
                                        0,
                                        UINT64_MAX};
        D3D12_TEXTURE_BARRIER* tex_barriers = s_tex_barriers;
        for (u32 l = 0; l < load_count; l++) {
            D3D12_TEXTURE_BARRIER& b = tex_barriers[l];
            b = {};
            b.SyncBefore = D3D12_BARRIER_SYNC_ALL;
            b.SyncAfter = D3D12_BARRIER_SYNC_COPY;
            b.AccessBefore = D3D12_BARRIER_ACCESS_COMMON;
            b.AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST;
            b.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
            b.LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON;
            b.pResource = loads[l].texture;
            b.Subresources.IndexOrFirstMipLevel = 0xFFFFFFFF;
        }
        D3D12_BARRIER_GROUP pre_groups[2] = {};
        u32 pre_n = 0;
        if (total > 0) {
            pre_groups[pre_n].Type = D3D12_BARRIER_TYPE_BUFFER;
            pre_groups[pre_n].NumBarriers = 1;
            pre_groups[pre_n].pBufferBarriers = &pre_buf;
            pre_n++;
        }
        pre_groups[pre_n].Type = D3D12_BARRIER_TYPE_TEXTURE;
        pre_groups[pre_n].NumBarriers = load_count;
        pre_groups[pre_n].pTextureBarriers = tex_barriers;
        pre_n++;
        list->Barrier(pre_n, pre_groups);

        for (u32 l = 0; l < load_count; l++) {
            const Load& ld = loads[l];
            const D3D12_RESOURCE_DESC1& d = ld.entry->resource->desc;
            u32 mips = desktop_mips(ld.entry->resource);
            DXGI_FORMAT fmt = format_desktop_resource(d.Format);
            ID3D12Resource* src_buf = ld.linear_direct ? staging->buffer : scratch->buffer;
            u64 src_base = ld.linear_direct ? staged_base : base;
            for (u32 k = 0; k < ld.count; k++) {
                const SubresourceCopy& c = s_copies[ld.first + k];
                D3D12_TEXTURE_COPY_LOCATION dst = {ld.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                dst.SubresourceIndex = c.mip + c.slice * mips;
                D3D12_TEXTURE_COPY_LOCATION src = {src_buf, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
                src.PlacedFootprint.Offset = src_base + c.offset;
                src.PlacedFootprint.Footprint = {fmt, c.width, c.height, c.depth, (UINT)c.row_pitch};
                list->CopyTextureRegion(&dst, 0, c.dst_y, 0, &src, nullptr);
            }
        }

        D3D12_BUFFER_BARRIER post_buf = {D3D12_BARRIER_SYNC_COPY,
                                         D3D12_BARRIER_SYNC_NONE,
                                         D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                         D3D12_BARRIER_ACCESS_NO_ACCESS,
                                         scratch->buffer,
                                         0,
                                         UINT64_MAX};
        for (u32 l = 0; l < load_count; l++) {
            D3D12_TEXTURE_BARRIER& b = tex_barriers[l];
            b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
            b.SyncAfter = D3D12_BARRIER_SYNC_ALL;
            b.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
            b.AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
        }
        D3D12_BARRIER_GROUP post_groups[2] = {};
        u32 post_n = 0;
        if (total > 0) {
            post_groups[post_n].Type = D3D12_BARRIER_TYPE_BUFFER;
            post_groups[post_n].NumBarriers = 1;
            post_groups[post_n].pBufferBarriers = &post_buf;
            post_n++;
        }
        post_groups[post_n].Type = D3D12_BARRIER_TYPE_TEXTURE;
        post_groups[post_n].NumBarriers = load_count;
        post_groups[post_n].pTextureBarriers = tex_barriers;
        post_n++;
        list->Barrier(post_n, post_groups);
    } else {
        if (total > 0) {
            scratch_barrier(list, scratch->buffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE);
        }
        for (u32 l = 0; l < load_count; l++) {
            const Load& ld = loads[l];
            const D3D12_RESOURCE_DESC1& d = ld.entry->resource->desc;
            u32 mips = desktop_mips(ld.entry->resource);
            ID3D12Resource* src_buf = ld.linear_direct ? staging->buffer : scratch->buffer;
            u64 src_base = ld.linear_direct ? staged_base : base;
            texture_barrier(list, ld.texture, true);
            for (u32 k = 0; k < ld.count; k++) {
                const SubresourceCopy& c = s_copies[ld.first + k];
                D3D12_TEXTURE_COPY_LOCATION dst = {ld.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                dst.SubresourceIndex = c.mip + c.slice * mips;
                D3D12_TEXTURE_COPY_LOCATION src = {src_buf, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
                src.PlacedFootprint.Offset = src_base + c.offset;
                src.PlacedFootprint.Footprint = {format_desktop_resource(d.Format), c.width, c.height, c.depth,
                                                 (UINT)c.row_pitch};
                list->CopyTextureRegion(&dst, 0, c.dst_y, 0, &src, nullptr);
            }
            texture_barrier(list, ld.texture, false);
        }
        if (total > 0) {
            scratch_barrier(list, scratch->buffer, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                            D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS);
        }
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
        prof_record(PROF_TS_REC_COPY, prof_qpc_to_us(r_copy - r_alloc), staged_total);
        prof_record(PROF_TS_REC_CMD, prof_qpc_to_us(r2 - r_copy), copy_count);
    }
    return true;
}
