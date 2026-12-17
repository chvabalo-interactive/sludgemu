#include "hle/d3d12/target_tiles.h"

#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "core/memory.h"
#include "gpu/list_pool.h"
#include "gpu/shared_tiles.h"
#include "gpu/tile_classes.h"
#include "gpu/tile_pool.h"

// The tiles of one subresource, or of one slice's packed mips (which desktop D3D12 maps together), in
// the order a texture's tiles are numbered here: slice by slice, mip by mip, the packed ones last.
struct TargetRegion {
    u32 subresource;
    u32 width;  // in tiles (packed mips: their tile count)
    u32 height; // in tiles (packed mips: 1)
    u32 first;  // number of its first tile
    u32 count;
};

// Consecutive tiles of a texture, by its tile numbers, within one region.
struct TileRun {
    u32 region;
    u32 first;
    u32 count;
};

// Two-phase reclamation of idle active target textures whose physical pages have been overwritten
// by active different-class targets aliasing the same memory. Epoch ticks once per second in
// target_tiles_submit so hot-path touches stay lock-free and read-only on steady-state frames.
#define TARGET_EPOCH_MS            1000u
#define RECLAIM_SWEEP_EPOCHS       5u
#define RECLAIM_ALIAS_AGE_EPOCHS   60u
#define RECLAIM_YOUNG_WRITE_EPOCHS 15u
#define RECLAIM_CONFIRM_EPOCHS     2u

struct TargetTexture {
    ConsoleResource* resource;
    ID3D12Resource* texture; // our reference
    u64 start;               // its title memory
    u64 size;
    u32 tile_count;
    u32 region_count;
    u32 mips;                    // of the desktop texture
    u32 standard_mips;           // mips with tiles of their own; the rest are packed per slice
    u32 slices;                  // array slices of the desktop texture (1 for 3D textures)
    D3D12_BARRIER_LAYOUT layout; // the desktop texture was created in
    volatile long active;        // 1 once touched by GPU work or an active same-class sibling
    bool srv_checked;            // SRV shown with no existing same-class shared tiles (re-checked on remap)
    bool stale;                  // tiles to resolve before the next submission
    bool initialized;            // resolved once (render target and depth: fresh regions discarded)
    bool resolved;               // resolved once: its keys are known
    bool reclaim_pending;        // Phase 1 armed: active cleared, tiles still mapped until Phase 2 confirms
    bool was_reclaimed;          // deactivated once by Phase 2 (for reactivation telemetry)
    u32 id;
    u32 last_epoch;       // g_targets.epoch on last touch
    u32 last_write_epoch; // g_targets.epoch on last GPU write touch
    u32 reclaim_epoch;    // g_targets.epoch when Phase 1 armed reclaim_pending
    u64 klass;
    GpuRetirePoint reclaim_retire; // GPU retire point captured at Phase 1
    TargetRegion* regions;
    u64* keys;  // per tile: what names it (SHARED_TILE_PRIVATE: its own)
    u32* tiles; // per tile: the pool tile, or GPU_NO_TILE (no VRAM for it: reads zero)
};

static struct {
    SRWLOCK lock;
    bool enabled;
    bool tier2_zero_reads;
    TargetTexture** entries; // sorted by start
    u32 count;
    u32 active_count;
    u32 capacity;
    u64 max_size;        // of any texture so far: how far before a change textures can reach it
    volatile long stale; // textures to resolve
    SharedTileMap shared;
    u64 own_tiles;
    u64 references;
    u64* scratch_keys; // resolving: a texture's new keys
    u32 scratch_capacity;
    // Keys whose tiles lost their last reference since the last submission: freed then unless taken
    // again (see shared_tile_unref). May repeat a key.
    u64* unused;
    volatile long unused_count;
    u32 unused_capacity;
    // Textures' own tiles they let go of, and removed textures, whose tiles they still map: the tiles go
    // back to the pool after the next submission, which unmaps them first (see target_tiles_remove).
    u32* freed;
    volatile long freed_count;
    u32 freed_capacity;
    TargetTexture** removed;
    volatile long removed_count;
    u32 removed_capacity;
    // The tile queue (gpu_tile_queue), where tile mappings change; title queues wait for its submissions
    // (gpu_queue_follow_tiles).
    ID3D12CommandQueue* queue;
    u32 slot;
    // Discards of new textures' fresh regions, and zeros for their fresh tiles, run on the queue after
    // the mappings.
    GpuListPool init_lists;
    ID3D12GraphicsCommandList8* init_list; // recording, or nullptr
    u32 init_entry;
    ID3D12Resource* zeros; // ZERO_TILES tiles of zeros, the source of fresh tiles' contents
    // Resolving: the fresh tiles of the texture's first resolve, as runs of tile numbers, and the
    // barriers taking their regions to the copy layout.
    TileRun* fresh;
    u32 fresh_count;
    u32 fresh_capacity;
    D3D12_TEXTURE_BARRIER* zeroed;
    u32 zeroed_count;
    u32 zeroed_capacity;
    TileClassMap ids; // key: id, class 0, value: the TargetTexture
    u32 next_id;
    u64 epoch_ms;                        // GetTickCount64() of last epoch increment
    volatile u32 epoch;                  // monotonic 1 s tick (starts at 1 in target_tiles_init)
    u32 last_sweep_epoch;                // epoch of last Phase 1 sweep
    u32 last_confirm_epoch;              // epoch of last Phase 2 confirm check
    volatile long reclaim_pending_count; // textures currently in Phase 1 (reclaim_pending == true)
    u32 reclaimed_textures;              // cumulative Phase 2 unmaps
    u32 reactivated_textures;            // cumulative reactivations after Phase 2 unmap
} g_targets = {SRWLOCK_INIT};

// Lock-free fast-path bitsets of activated and SRV-checked target IDs, plus per-ID touch epochs.
#define ACTIVE_ID_BITS 16384u
static volatile long g_active_ids[ACTIVE_ID_BITS / 32];
static volatile long g_srv_checked_ids[ACTIVE_ID_BITS / 32];
struct TargetIdEpoch {
    u32 touch;
    u32 write;
};
static TargetIdEpoch g_id_epochs[ACTIVE_ID_BITS];
// The single bit naming `id` in its bitset word.
static long active_id_bit(u32 id) {
    return (long)(1u << (id % 32));
}

// --- tiles -------------------------------------------------------------------------------------------

// A tile for `key`, with a reference; GPU_NO_TILE if VRAM ran out (the pool logged it). Sets `*kept`
// if the tile is one a texture over the same memory holds, or held until the last submission: it has
// contents. Lock held.
static u32 acquire_tile(u64* key, bool* kept) {
    u32 tile = GPU_NO_TILE;
    if (*key != SHARED_TILE_PRIVATE && shared_tile_ref(&g_targets.shared, *key, &tile)) {
        g_targets.references++;
        *kept = true;
        return tile;
    }
    if (!gpu_tiles_alloc(1, &tile))
        return GPU_NO_TILE;
    if (*key != SHARED_TILE_PRIVATE && !shared_tile_insert(&g_targets.shared, *key, tile)) {
        LOG_W_ONCE("d3d12", "out of memory sharing render target tiles; some are textures' own");
        *key = SHARED_TILE_PRIVATE;
    }
    if (*key == SHARED_TILE_PRIVATE)
        g_targets.own_tiles++;
    g_targets.references++;
    return tile;
}

// Gives the tile of `key` back to the pool (once the GPU is done with it) if it has no references.
// Lock held.
static void drop_unused(u64 key) {
    u32 tile = GPU_NO_TILE;
    if (shared_tile_drop(&g_targets.shared, key, &tile))
        gpu_tiles_free(1, &tile);
}

// Drops a reference to a tile. A texture's own tile goes back to the pool (once the GPU is done with it)
// now; a shared one losing its last reference waits for the next submission, so a texture over the
// same memory resolved before then finds its contents. Lock held.
static void release_tile(u64 key, u32 tile) {
    if (tile == GPU_NO_TILE)
        return;
    g_targets.references--;
    if (key == SHARED_TILE_PRIVATE) {
        // Free once the submission remapping the texture ran: until then the texture maps the tile, and
        // work writing the texture writes it.
        g_targets.own_tiles--;
        if ((u32)g_targets.freed_count == g_targets.freed_capacity) {
            u32 capacity = g_targets.freed_capacity ? g_targets.freed_capacity * 2 : 1024;
            u32* grown = (u32*)realloc(g_targets.freed, capacity * sizeof(u32));
            if (!grown) {
                LOG_E_ONCE("d3d12", "out of memory freeing render target tiles; some are lost");
                return; // lost rather than handed out while work may write it
            }
            g_targets.freed = grown;
            g_targets.freed_capacity = capacity;
        }
        g_targets.freed[g_targets.freed_count] = tile;
        g_targets.freed_count = g_targets.freed_count + 1;
        return;
    }
    if (!shared_tile_unref(&g_targets.shared, key))
        return;
    if ((u32)g_targets.unused_count == g_targets.unused_capacity) {
        u32 capacity = g_targets.unused_capacity ? g_targets.unused_capacity * 2 : 1024;
        u64* grown = (u64*)realloc(g_targets.unused, capacity * sizeof(u64));
        if (!grown) {
            drop_unused(key); // out of memory: its contents go now
            return;
        }
        g_targets.unused = grown;
        g_targets.unused_capacity = capacity;
    }
    g_targets.unused[g_targets.unused_count] = key;
    g_targets.unused_count = g_targets.unused_count + 1;
}

// --- tile mapping ------------------------------------------------------------------------------------

#define MAP_BATCH 256

// Tile mapping changes of one texture, gathered into few UpdateTileMappings calls: regions of
// consecutive tiles, and (mapping) the heap ranges they go to, consecutive tiles of the heap sharing one.
struct MapBatch {
    ID3D12Heap* heap; // nullptr: unmapping
    u32 regions;
    u32 ranges;
    u32 tiles;
    u32 last_tile; // number of the last tile added (extends the last region when the next follows it)
    D3D12_TILED_RESOURCE_COORDINATE at[MAP_BATCH];
    D3D12_TILE_REGION_SIZE sizes[MAP_BATCH];
    UINT offsets[MAP_BATCH];
    UINT counts[MAP_BATCH];
};

static MapBatch s_map, s_unmap; // under g_targets.lock

static void flush_batch(ID3D12Resource* texture, MapBatch* b) {
    if (!b->regions)
        return;
    if (b->heap) {
        g_targets.queue->UpdateTileMappings(texture, b->regions, b->at, b->sizes, b->heap, b->ranges, nullptr,
                                            b->offsets, b->counts, D3D12_TILE_MAPPING_FLAG_NONE);
    } else {
        D3D12_TILE_RANGE_FLAGS null_range = D3D12_TILE_RANGE_FLAG_NULL;
        UINT count = b->tiles;
        g_targets.queue->UpdateTileMappings(texture, b->regions, b->at, b->sizes, nullptr, 1, &null_range,
                                            nullptr, &count, D3D12_TILE_MAPPING_FLAG_NONE);
    }
    b->regions = b->ranges = b->tiles = 0;
}

// Adds tile `n` (of region `r`) to a batch: mapped to `tile` of `heap`, or unmapped (heap nullptr).
static void add_tile(ID3D12Resource* texture, MapBatch* b, const TargetRegion& r, u32 n, ID3D12Heap* heap,
                     u32 tile) {
    if (b->regions && (b->heap != heap || b->regions == MAP_BATCH || b->ranges == MAP_BATCH))
        flush_batch(texture, b);
    b->heap = heap;
    // Regions without a box run through a subresource's tiles x first, then y, then z.
    if (b->regions && b->last_tile + 1 == n && n != r.first &&
        b->at[b->regions - 1].Subresource == r.subresource) {
        b->sizes[b->regions - 1].NumTiles++;
    } else {
        u32 i = n - r.first;
        b->at[b->regions] = {i % r.width, (i / r.width) % r.height, i / (r.width * r.height), r.subresource};
        b->sizes[b->regions] = {1, FALSE, 0, 0, 0};
        b->regions++;
    }
    b->last_tile = n;
    b->tiles++;
    if (!heap)
        return;
    u32 offset = gpu_tile_offset(tile);
    if (b->ranges && b->offsets[b->ranges - 1] + b->counts[b->ranges - 1] == offset) {
        b->counts[b->ranges - 1]++;
    } else {
        b->offsets[b->ranges] = offset;
        b->counts[b->ranges] = 1;
        b->ranges++;
    }
}

// --- initialization ----------------------------------------------------------------------------------

#define DISCARD_BATCH 64

static D3D12_TEXTURE_BARRIER s_discards[DISCARD_BATCH]; // under g_targets.lock
static u32 s_discard_count;

// The initialization list, begun if need be (nullptr: the pool logged why). Lock held.
static ID3D12GraphicsCommandList8* begin_init_list() {
    if (!g_targets.init_list)
        g_targets.init_list = gpu_list_pool_begin(&g_targets.init_lists, gpu_queue_completed(g_targets.slot),
                                                  &g_targets.init_entry);
    return g_targets.init_list;
}

// Records the gathered discards into the initialization list. Lock held.
static void flush_discards() {
    if (!s_discard_count)
        return;
    if (begin_init_list()) {
        D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, s_discard_count};
        group.pTextureBarriers = s_discards;
        g_targets.init_list->Barrier(1, &group);
    }
    s_discard_count = 0;
}

// The subresources of region `r`. A packed region holds its slice's mips from the first packed one on;
// target textures are never planar (make_texture).
static D3D12_BARRIER_SUBRESOURCE_RANGE region_subresources(const TargetTexture* t, const TargetRegion& r) {
    u32 mip = r.subresource % t->mips;
    bool packed = mip >= t->standard_mips;
    return {mip, packed ? t->mips - mip : 1, r.subresource / t->mips, 1, 0, 1};
}

// Discards region `r` of a new texture: its tiles came fresh from the pool, so it has no contents to
// keep. The list runs alone in its submission, after the mappings and before any title work, so the
// barrier syncs with nothing. Lock held.
static void add_discard(const TargetTexture* t, const TargetRegion& r) {
    if (s_discard_count == DISCARD_BATCH)
        flush_discards();
    D3D12_TEXTURE_BARRIER& b = s_discards[s_discard_count++];
    b.SyncBefore = D3D12_BARRIER_SYNC_NONE;
    b.SyncAfter = D3D12_BARRIER_SYNC_NONE;
    b.AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS;
    b.AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
    b.LayoutBefore = D3D12_BARRIER_LAYOUT_UNDEFINED;
    b.LayoutAfter = t->layout;
    b.pResource = t->texture;
    b.Subresources = region_subresources(t, r);
    b.Flags = D3D12_TEXTURE_BARRIER_FLAG_DISCARD;
}

// Fresh tiles hold what textures that had them before left there (a discard keeps that). On console the
// memory under a new texture holds what was last written to it, which is zeros for memory never written:
// titles may read new targets before writing them all (accumulations, histories). So the fresh tiles of a
// new texture get zeros, copied in on the tile queue after its discards, before any title work.
#define ZERO_TILES 64u // 4 MiB of zeros; longer runs take several copies

// Notes tile `n` of region `region` as fresh, extending the last run if it continues it. Lock held.
static void add_fresh(u32 region, u32 n) {
    if (g_targets.fresh_count) {
        TileRun& last = g_targets.fresh[g_targets.fresh_count - 1];
        if (last.region == region && last.first + last.count == n && last.count < ZERO_TILES) {
            last.count++;
            return;
        }
    }
    if (g_targets.fresh_count == g_targets.fresh_capacity) {
        u32 capacity = g_targets.fresh_capacity ? g_targets.fresh_capacity * 2 : 64;
        TileRun* grown = (TileRun*)realloc(g_targets.fresh, capacity * sizeof(TileRun));
        if (!grown) {
            LOG_W_ONCE("d3d12", "out of memory noting fresh render target tiles; some keep old contents");
            return;
        }
        g_targets.fresh = grown;
        g_targets.fresh_capacity = capacity;
    }
    g_targets.fresh[g_targets.fresh_count++] = {region, n, 1};
}

// Notes region `r` (number `region`) of `t` as holding fresh tiles: it goes to the copy layout from the
// one `t` was created in, or, when all its tiles are fresh and it needs initializing (`discard`), from
// undefined with a discard. False (nothing noted) when out of memory. Lock held.
static bool add_zeroed(const TargetTexture* t, const TargetRegion& r, bool discard) {
    if (g_targets.zeroed_count == g_targets.zeroed_capacity) {
        u32 capacity = g_targets.zeroed_capacity ? g_targets.zeroed_capacity * 2 : 16;
        D3D12_TEXTURE_BARRIER* grown =
            (D3D12_TEXTURE_BARRIER*)realloc(g_targets.zeroed, capacity * sizeof(D3D12_TEXTURE_BARRIER));
        if (!grown)
            return false;
        g_targets.zeroed = grown;
        g_targets.zeroed_capacity = capacity;
    }
    // The texture's first access in the list: no sync before it.
    D3D12_TEXTURE_BARRIER& b = g_targets.zeroed[g_targets.zeroed_count++];
    b.SyncBefore = D3D12_BARRIER_SYNC_NONE;
    b.SyncAfter = D3D12_BARRIER_SYNC_COPY;
    b.AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS;
    b.AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST;
    b.LayoutBefore = discard ? D3D12_BARRIER_LAYOUT_UNDEFINED : t->layout;
    b.LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_DEST;
    b.pResource = t->texture;
    b.Subresources = region_subresources(t, r);
    b.Flags = discard ? D3D12_TEXTURE_BARRIER_FLAG_DISCARD : D3D12_TEXTURE_BARRIER_FLAG_NONE;
    return true;
}

// Copies zeros into the fresh tiles noted for `t`, their regions taken to the copy layout and back to the
// one `t` was created in. Lock held.
static void zero_fresh(const TargetTexture* t) {
    ID3D12GraphicsCommandList8* list = g_targets.zeroed_count ? begin_init_list() : nullptr;
    if (list) {
        D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, g_targets.zeroed_count};
        group.pTextureBarriers = g_targets.zeroed;
        list->Barrier(1, &group);
        // Packed tails are not legal CopyTiles destinations. Their fresh tiles cover the whole
        // tail, so copy each complete mip using a linear footprint over the same zero buffer.
        D3D12_RESOURCE_DESC desc = {};
        bool have_desc = false;
        for (u32 i = 0; i < g_targets.zeroed_count; i++) {
            const auto& sub = g_targets.zeroed[i].Subresources;
            if (sub.IndexOrFirstMipLevel < t->standard_mips)
                continue;
            if (!have_desc) {
                desc = t->texture->GetDesc();
                have_desc = true;
            }
            u32 first = sub.FirstArraySlice * t->mips + sub.IndexOrFirstMipLevel;
            for (u32 m = 0; m < sub.NumMipLevels; m++) {
                D3D12_TEXTURE_COPY_LOCATION src = {g_targets.zeros, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
                gpu_device()->GetCopyableFootprints(&desc, first + m, 1, 0, &src.PlacedFootprint, nullptr,
                                                   nullptr, nullptr);
                D3D12_TEXTURE_COPY_LOCATION dst = {t->texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                dst.SubresourceIndex = first + m;
                list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            }
        }
        for (u32 i = 0; i < g_targets.fresh_count; i++) {
            const TileRun& run = g_targets.fresh[i];
            const TargetRegion& r = t->regions[run.region];
            // Without a box, a region runs through its subresource's tiles x first, then y, then z.
            u32 k = run.first - r.first;
            D3D12_TILED_RESOURCE_COORDINATE at = {k % r.width, (k / r.width) % r.height,
                                                  k / (r.width * r.height), r.subresource};
            D3D12_TILE_REGION_SIZE size = {run.count, FALSE, 0, 0, 0};
            list->CopyTiles(t->texture, &at, &size, g_targets.zeros, 0,
                            D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE);
        }
        for (u32 i = 0; i < g_targets.zeroed_count; i++) {
            D3D12_TEXTURE_BARRIER& b = g_targets.zeroed[i];
            b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
            b.SyncAfter = D3D12_BARRIER_SYNC_NONE;
            b.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
            b.AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
            b.LayoutBefore = D3D12_BARRIER_LAYOUT_COPY_DEST;
            b.LayoutAfter = t->layout;
            b.Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE;
        }
        list->Barrier(1, &group);
    }
    g_targets.fresh_count = 0;
    g_targets.zeroed_count = 0;
}

// --- resolving ---------------------------------------------------------------------------------------

// Gives each tile of `t` the tile of what its page shows now, and maps the ones that changed on the tile
// queue. A new texture's regions without contents are discarded. Lock held.
// The key a texture of class `klass` names the tile of title memory `key` by: textures share a tile only
// where they are of one class (one description from one place, gpu/tile_classes.h). Desktop drivers
// lay each description's texels out in their own way, so
// the bytes one description leaves in a tile are garbage to another (whole tiles of NaN in a title's HDR
// target, written through a tile another texture over the same pages had filled); the console's aliasing
// of one memory by several descriptions can't be had by sharing tiles. A texture of another class over
// the same memory gets tiles of its own, zeros until written.
static u64 class_key(u64 key, u64 klass) {
    if (key == SHARED_TILE_PRIVATE)
        return key;
    // splitmix64 of the pair: keys of different classes never meet in practice (64 bits), and the result
    // is never 0 or 1 (SHARED_TILE_PRIVATE and the map's removed marker).
    u64 h = key ^ (klass * 0x9E3779B97F4A7C15ull);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    h ^= h >> 31;
    return h > 1 ? h : h + 2;
}

static bool ensure_scratch_keys(u32 count) {
    if (g_targets.scratch_capacity >= count)
        return true;
    u64* grown = (u64*)realloc(g_targets.scratch_keys, count * sizeof(u64));
    if (!grown)
        return false;
    g_targets.scratch_keys = grown;
    g_targets.scratch_capacity = count;
    return true;
}

// Whether any page under `t` already holds a shared tile of `t->klass` (including one awaiting
// drop_unused at the next submission). Conservative true on OOM so contents are never missed.
// Lock held exclusively.
static bool has_live_class_tile_locked(const TargetTexture* t) {
    if (!g_targets.shared.live)
        return false;
    u32 pages = (u32)(t->size >> MEM_PAGE_SHIFT);
    if (pages > t->tile_count)
        pages = t->tile_count;
    if (!pages)
        return false;
    if (!ensure_scratch_keys(pages))
        return true;
    u64* keys = g_targets.scratch_keys;
    shared_tile_keys(t->start, pages, keys);
    for (u32 i = 0; i < pages; i++) {
        if (keys[i] != SHARED_TILE_PRIVATE &&
            shared_tile_exists(&g_targets.shared, class_key(keys[i], t->klass)))
            return true;
    }
    return false;
}

// Gives each tile of `t` the tile of what its page shows now, and maps the ones that changed on the tile
// queue. A new texture's regions without contents are discarded. Lock held.
static void resolve(TargetTexture* t) {
    t->stale = false;
    if (!ensure_scratch_keys(t->tile_count)) {
        LOG_E("d3d12", "out of memory resolving the tiles of a texture at 0x%llx", t->start);
        return;
    }
    u64* keys = g_targets.scratch_keys;
    // Only whole pages of its own memory name tiles: the rest of a last partial page belongs to the next
    // resource, and tiles past the memory exist only on desktop.
    u32 pages = (u32)(t->size >> MEM_PAGE_SHIFT);
    pages = pages < t->tile_count ? pages : t->tile_count;
    shared_tile_keys(t->start, pages, keys);
    for (u32 i = 0; i < pages; i++)
        keys[i] = class_key(keys[i], t->klass);
    for (u32 i = pages; i < t->tile_count; i++)
        keys[i] = SHARED_TILE_PRIVATE;

    for (u32 ri = 0; ri < t->region_count; ri++) {
        const TargetRegion& r = t->regions[ri];
        bool kept = false;
        u32 fresh_before = g_targets.fresh_count;
        bool packed = r.subresource % t->mips >= t->standard_mips;
        u32 packed_fresh = 0;
        for (u32 n = r.first; n < r.first + r.count; n++) {
            u64 key = keys[n];
            if (key == t->keys[n] && t->tiles[n] != GPU_NO_TILE)
                continue;
            u32 old = t->tiles[n];
            release_tile(t->keys[n], old);
            bool tile_kept = false;
            u32 tile = acquire_tile(&key, &tile_kept);
            kept = kept || tile_kept;
            if (!t->resolved && tile != GPU_NO_TILE && !tile_kept) {
                if (packed)
                    packed_fresh++;
                else
                    add_fresh(ri, n);
            }
            t->keys[n] = key;
            t->tiles[n] = tile;
            if (tile != GPU_NO_TILE)
                add_tile(t->texture, &s_map, r, n, gpu_tile_heap(tile), tile);
            else if (old != GPU_NO_TILE)
                add_tile(t->texture, &s_unmap, r, n, nullptr, GPU_NO_TILE);
        }
        // Remaps of a texture in use get no discard (nor zeros): its layout is the title's by then. Their
        // fresh tiles keep what the pool's last user left. A new render target or depth texture whose
        // region shares tiles (`kept`) can't discard without clobbering the aliased texture, and D3D12
        // forbids CopyTiles on an uninitialized target subresource without a discard, so skip zeroing it.
        bool discard = !t->initialized && !kept;
        // A partial tail copy would overwrite shared data (or touch an incompletely mapped tail).
        bool zeroed = packed ? packed_fresh == r.count : g_targets.fresh_count != fresh_before;
        if (zeroed && ((!t->initialized && !discard) || !(g_targets.zeros && add_zeroed(t, r, discard)))) {
            g_targets.fresh_count = fresh_before; // its tiles keep old contents
            zeroed = false;
        }
        if (discard && !zeroed)
            add_discard(t, r);
    }
    zero_fresh(t);
    t->initialized = true;
    t->resolved = true;
    flush_batch(t->texture, &s_map);
    flush_batch(t->texture, &s_unmap);
}

// --- textures ----------------------------------------------------------------------------------------

static u32 lower_bound(u64 start) {
    u32 lo = 0, hi = g_targets.count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (g_targets.entries[mid]->start < start)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

bool target_tiles_eligible(const ConsoleResource* r) {
    const u32 written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // Resources with memory of their own (committed ones, back buffers) share it with nothing. Tiles
    // name whole pages: a texture starting inside one would share it with whatever precedes it.
    return g_targets.enabled && r->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
           (r->desc.Flags & written) && !r->owned_memory &&
           !(r->heap_flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY) && r->first_mip == 0 &&
           r->gpu_address % MEM_PAGE_SIZE == 0;
}

// The mips of a desktop description (0: the full chain).
static u32 mip_count(const D3D12_RESOURCE_DESC1& d) {
    if (d.MipLevels)
        return d.MipLevels;
    u64 largest = d.Width > d.Height ? d.Width : d.Height;
    if (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && d.DepthOrArraySize > largest)
        largest = d.DepthOrArraySize;
    u32 mips = 1;
    while (largest > 1) {
        largest >>= 1;
        mips++;
    }
    return mips;
}

// The texture's regions and tiles, none resolved yet; nullptr (logged) if its tiling isn't one this
// can follow.
static TargetTexture* make_texture(ConsoleResource* r, ID3D12Resource* texture, const D3D12_RESOURCE_DESC1& d,
                                   u64 size) {
    u32 mips = mip_count(d);
    u32 slices = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : d.DepthOrArraySize;
    u32 subresources = mips * slices;
    D3D12_SUBRESOURCE_TILING* tilings = (D3D12_SUBRESOURCE_TILING*)malloc(subresources * sizeof(*tilings));
    if (!tilings)
        return nullptr;
    UINT total = 0, tiling_count = subresources;
    D3D12_PACKED_MIP_INFO packed = {};
    D3D12_TILE_SHAPE shape = {};
    gpu_device()->GetResourceTiling(texture, &total, &packed, &shape, &tiling_count, 0, tilings);
    u32 standard = packed.NumStandardMips < mips ? packed.NumStandardMips : mips;
    // Where a packed mip's linear footprint doesn't fit our shared zero buffer, use the whole
    // texture path instead of recording an out-of-bounds copy. All slices have identical footprints.
    if (standard < mips) {
        D3D12_RESOURCE_DESC desc = texture->GetDesc();
        for (u32 m = standard; m < mips; m++) {
            u64 bytes = UINT64_MAX;
            gpu_device()->GetCopyableFootprints(&desc, m, 1, 0, nullptr, nullptr, nullptr, &bytes);
            if (bytes <= (u64)ZERO_TILES * GPU_TILE_SIZE)
                continue;
            LOG_W_ONCE("d3d12", "a packed render target mip exceeds the zero buffer; such textures are whole");
            free(tilings);
            return nullptr;
        }
    }
    u32 region_count = slices * (standard + (standard < mips ? 1 : 0));
    usize bytes = sizeof(TargetTexture) + region_count * sizeof(TargetRegion) +
                  (usize)total * (sizeof(u64) + sizeof(u32));
    TargetTexture* t = total ? (TargetTexture*)malloc(bytes) : nullptr;
    if (!t) {
        free(tilings);
        return nullptr;
    }
    t->resource = r;
    t->texture = texture;
    t->start = r->gpu_address;
    t->size = size;
    t->tile_count = total;
    t->region_count = region_count;
    t->mips = mips;
    t->standard_mips = standard;
    t->slices = slices;
    t->active = 0;
    t->srv_checked = false;
    t->stale = false;
    t->resolved = false;
    t->reclaim_pending = false;
    t->was_reclaimed = false;
    t->last_epoch = 0;
    t->last_write_epoch = 0;
    t->reclaim_epoch = 0;
    t->reclaim_retire = {};
    t->regions = (TargetRegion*)(t + 1);
    t->keys = (u64*)(t->regions + region_count);
    t->tiles = (u32*)(t->keys + total);
    for (u32 i = 0; i < total; i++) {
        t->keys[i] = SHARED_TILE_PRIVATE;
        t->tiles[i] = GPU_NO_TILE;
    }
    u32 n = 0, first = 0;
    for (u32 s = 0; s < slices; s++) {
        for (u32 m = 0; m < standard; m++) {
            const D3D12_SUBRESOURCE_TILING& st = tilings[s * mips + m];
            u32 count = st.WidthInTiles * st.HeightInTiles * st.DepthInTiles;
            t->regions[n++] = {s * mips + m, st.WidthInTiles, st.HeightInTiles, first, count};
            first += count;
        }
        if (standard < mips) {
            t->regions[n++] = {s * mips + standard, packed.NumTilesForPackedMips, 1, first,
                               packed.NumTilesForPackedMips};
            first += packed.NumTilesForPackedMips;
        }
    }
    free(tilings);
    if (first != total) {
        // Planes of their own (depth with stencil) or other tilings this doesn't number.
        LOG_W_ONCE(
            "d3d12",
            "a render target texture's tiles don't add up (%u of %u, format %d); such textures are whole",
            first, total, d.Format);
        free(t);
        return nullptr;
    }
    return t;
}

// Activates `t` (scheduling tile resolution before the next submission) along with any untouched
// same-class siblings at the same title address so they share the same pool tiles (0 extra VRAM).
// Lock held exclusively.
static void activate_one_locked(TargetTexture* t) {
    if (t->active)
        return;
    bool was_pending = t->reclaim_pending;
    if (was_pending) {
        t->reclaim_pending = false;
        InterlockedDecrement(&g_targets.reclaim_pending_count);
    } else {
        g_targets.active_count++;
        if (t->was_reclaimed) {
            t->was_reclaimed = false;
            g_targets.reactivated_textures++;
        }
    }
    if (!t->stale) {
        t->stale = true;
        InterlockedIncrement(&g_targets.stale);
    }
    u32 ep = g_targets.epoch;
    if (t->last_epoch < ep)
        t->last_epoch = ep;
    // Publish active only after the stale count above: lock-free touches that see `active` or the
    // id bitset must already be guaranteed a later target_tiles_submit resolves this texture (it
    // reads the stale count without the lock first). Interlocked ops are not reordered.
    InterlockedExchange(&t->active, 1);
    if (ACTIVE_ID_BITS > t->id)
        InterlockedOr(&g_active_ids[t->id / 32], active_id_bit(t->id));
}

static void activate_locked(TargetTexture* t) {
    if (t->active)
        return;
    activate_one_locked(t);
    for (u32 i = lower_bound(t->start); i < g_targets.count && g_targets.entries[i]->start == t->start; i++) {
        TargetTexture* s = g_targets.entries[i];
        if (s != t && !s->active && s->klass == t->klass)
            activate_one_locked(s);
    }
}

bool target_tiles_add(ConsoleResource* r, ID3D12Resource* texture, const D3D12_RESOURCE_DESC1& desc,
                      D3D12_BARRIER_LAYOUT layout) {
    D3D12_RESOURCE_ALLOCATION_INFO info = console_resource_allocation_info(r->desc);
    if (info.SizeInBytes == UINT64_MAX || !g_targets.queue)
        return false;
    TargetTexture* t = make_texture(r, texture, desc, info.SizeInBytes);
    if (!t)
        return false;
    t->layout = layout;
    // Only render target and depth textures have metadata a discard initializes.
    const u32 written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    t->initialized = (desc.Flags & written) == 0;
    t->klass = target_texture_class(desc, t->mips, t->start);
    AcquireSRWLockExclusive(&g_targets.lock);
    // Ids 0 and 1 aren't keys of the id map (and 0 means none).
    if (g_targets.next_id < 2)
        g_targets.next_id = 2;
    t->id = g_targets.next_id++;
    if (t->id < ACTIVE_ID_BITS)
        g_id_epochs[t->id] = {};
    if (g_targets.count == g_targets.capacity) {
        u32 capacity = g_targets.capacity ? g_targets.capacity * 2 : 256;
        TargetTexture** grown =
            (TargetTexture**)realloc(g_targets.entries, capacity * sizeof(TargetTexture*));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_targets.lock);
            free(t);
            LOG_E("d3d12", "out of memory tracking render target tiles");
            return false;
        }
        g_targets.entries = grown;
        g_targets.capacity = capacity;
    }
    if (u64* entry = tile_class_get(&g_targets.ids, t->id, 0))
        *entry = (u64)t;
    else
        LOG_W_ONCE("d3d12", "out of memory listing render target textures; some aren't activated");
    texture->AddRef();
    u32 at = lower_bound(t->start);
    memmove(&g_targets.entries[at + 1], &g_targets.entries[at],
            (g_targets.count - at) * sizeof(TargetTexture*));
    g_targets.entries[at] = t;
    g_targets.count++;
    g_targets.max_size = info.SizeInBytes > g_targets.max_size ? info.SizeInBytes : g_targets.max_size;
    r->target = t;
    // If an active sibling of the same class already exists at this address, activate immediately so
    // `t` maps the class's live tiles (0 extra VRAM).
    for (u32 i = lower_bound(t->start); i < g_targets.count && g_targets.entries[i]->start == t->start; i++) {
        TargetTexture* s = g_targets.entries[i];
        if (s != t && s->active && s->klass == t->klass) {
            activate_one_locked(t);
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_targets.lock);
    return true;
}

static void target_tiles_touch_impl(const ConsoleResource* r, bool is_write) {
    TargetTexture* t = r ? *(TargetTexture* const volatile*)&r->target : nullptr;
    if (!t)
        return;
    u32 ep = *(const volatile u32*)&g_targets.epoch;
    if (t->last_epoch != ep)
        t->last_epoch = ep;
    if (is_write && t->last_write_epoch != ep)
        t->last_write_epoch = ep;
    if (t->active)
        return;
    AcquireSRWLockExclusive(&g_targets.lock);
    t = r->target;
    if (t) {
        u32 cur = g_targets.epoch;
        t->last_epoch = cur;
        if (is_write)
            t->last_write_epoch = cur;
        if (!t->active)
            activate_locked(t);
    }
    ReleaseSRWLockExclusive(&g_targets.lock);
}

void target_tiles_touch(const ConsoleResource* r) {
    target_tiles_touch_impl(r, true);
}

void target_tiles_touch_read(const ConsoleResource* r) {
    target_tiles_touch_impl(r, false);
}

static TargetTexture* find_live(u32 id);

void target_tiles_touch_id(u32 id) {
    if (!id)
        return;
    if (id < ACTIVE_ID_BITS && (g_active_ids[id / 32] & active_id_bit(id))) {
        u32 ep = *(const volatile u32*)&g_targets.epoch;
        if (g_id_epochs[id].touch != ep)
            g_id_epochs[id].touch = ep;
        if (g_id_epochs[id].write != ep)
            g_id_epochs[id].write = ep;
        return;
    }
    AcquireSRWLockExclusive(&g_targets.lock);
    TargetTexture* t = find_live(id);
    if (t) {
        u32 ep = g_targets.epoch;
        t->last_epoch = ep;
        t->last_write_epoch = ep;
        if (id < ACTIVE_ID_BITS) {
            g_id_epochs[id].touch = ep;
            g_id_epochs[id].write = ep;
        }
        if (!t->active)
            activate_locked(t);
    }
    ReleaseSRWLockExclusive(&g_targets.lock);
}

void target_tiles_touch_srv_id(u32 id) {
    if (!id)
        return;
    if (id < ACTIVE_ID_BITS && ((g_active_ids[id / 32] | g_srv_checked_ids[id / 32]) & active_id_bit(id))) {
        u32 ep = *(const volatile u32*)&g_targets.epoch;
        if (g_id_epochs[id].touch != ep)
            g_id_epochs[id].touch = ep;
        return;
    }
    AcquireSRWLockExclusive(&g_targets.lock);
    TargetTexture* t = find_live(id);
    if (t && !t->active && !t->srv_checked) {
        if (!g_targets.tier2_zero_reads || has_live_class_tile_locked(t) || t->reclaim_pending) {
            u32 ep = g_targets.epoch;
            t->last_epoch = ep;
            if (id < ACTIVE_ID_BITS)
                g_id_epochs[id].touch = ep;
            activate_locked(t);
        } else {
            // Publish `srv_checked` before the lock-free id bit (InterlockedOr is a full barrier)
            // so any later on_mapping_changed sees srv_checked and re-checks newly mapped frames.
            t->srv_checked = true;
            if (ACTIVE_ID_BITS > t->id)
                InterlockedOr(&g_srv_checked_ids[t->id / 32], active_id_bit(t->id));
        }
    } else if (t && t->active) {
        u32 ep = g_targets.epoch;
        t->last_epoch = ep;
        if (id < ACTIVE_ID_BITS)
            g_id_epochs[id].touch = ep;
    }
    ReleaseSRWLockExclusive(&g_targets.lock);
}

void target_tiles_remove(ConsoleResource* r) {
    TargetTexture* t = r->target;
    if (!t)
        return;
    AcquireSRWLockExclusive(&g_targets.lock);
    for (u32 i = lower_bound(t->start); i < g_targets.count && g_targets.entries[i]->start == t->start; i++) {
        if (g_targets.entries[i] != t)
            continue;
        memmove(&g_targets.entries[i], &g_targets.entries[i + 1],
                (g_targets.count - i - 1) * sizeof(TargetTexture*));
        g_targets.count--;
        break;
    }
    if (t->active || t->reclaim_pending)
        g_targets.active_count--;
    if (t->reclaim_pending) {
        t->reclaim_pending = false;
        InterlockedDecrement(&g_targets.reclaim_pending_count);
    }
    if (ACTIVE_ID_BITS > t->id) {
        long mask = ~active_id_bit(t->id);
        InterlockedAnd(&g_active_ids[t->id / 32], mask);
        InterlockedAnd(&g_srv_checked_ids[t->id / 32], mask);
        g_id_epochs[t->id] = {};
    }
    if (t->stale) {
        t->stale = false;
        InterlockedDecrement(&g_targets.stale);
    }
    // Its id names nothing from now on.
    tile_class_erase(&g_targets.ids, t->id, 0);
    t->resource = nullptr;
    r->target = nullptr;
    // The title may let go of a texture while work writing it isn't submitted yet (on console the
    // memory is what that work writes). Its tiles stay mapped until the next submission unmaps them:
    // title work submitted after that waits for it (gpu_queue_follow_tiles), so its writes go nowhere.
    if ((u32)g_targets.removed_count == g_targets.removed_capacity) {
        u32 capacity = g_targets.removed_capacity ? g_targets.removed_capacity * 2 : 64;
        TargetTexture** grown = (TargetTexture**)realloc(g_targets.removed, capacity * sizeof(TargetTexture*));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_targets.lock);
            LOG_E_ONCE("d3d12", "out of memory removing render target textures; their tiles are lost");
            return; // the texture and its tiles stay ours rather than go while work may write them
        }
        g_targets.removed = grown;
        g_targets.removed_capacity = capacity;
    }
    g_targets.removed[g_targets.removed_count] = t;
    g_targets.removed_count = g_targets.removed_count + 1;
    ReleaseSRWLockExclusive(&g_targets.lock);
}

// Unmaps every mapped tile of `t` on the tile queue and releases its pool/shared references. Lock held.
static u32 unmap_tiles_locked(TargetTexture* t) {
    u32 unmapped = 0;
    for (u32 ri = 0; ri < t->region_count; ri++) {
        const TargetRegion& r = t->regions[ri];
        for (u32 n = r.first; n < r.first + r.count; n++) {
            if (t->tiles[n] == GPU_NO_TILE)
                continue;
            add_tile(t->texture, &s_unmap, r, n, nullptr, GPU_NO_TILE);
            release_tile(t->keys[n], t->tiles[n]);
            t->tiles[n] = GPU_NO_TILE;
            t->keys[n] = SHARED_TILE_PRIVATE;
            unmapped++;
        }
    }
    flush_batch(t->texture, &s_unmap);
    return unmapped;
}

// --- two-phase reclamation ---------------------------------------------------------------------------

struct ReclaimKeyTable {
    u64* keys;
    u64* vals;
    u32 mask;
};

static u32 reclaim_pow2(u32 min_cap) {
    u32 cap = 4096u;
    while (cap < min_cap && cap < (1u << 24))
        cap <<= 1;
    return cap;
}

static bool reclaim_table_init(ReclaimKeyTable* tbl, u32 cap, bool with_vals) {
    tbl->keys = (u64*)calloc(cap, sizeof(u64));
    tbl->vals = with_vals ? (u64*)calloc(cap, sizeof(u64)) : nullptr;
    tbl->mask = cap - 1;
    return tbl->keys && (!with_vals || tbl->vals);
}

static void reclaim_table_free(ReclaimKeyTable* tbl) {
    free(tbl->keys);
    free(tbl->vals);
    tbl->keys = nullptr;
    tbl->vals = nullptr;
}

static void reclaim_set_add(ReclaimKeyTable* tbl, u64 key) {
    if (!key)
        return;
    u32 h = (u32)((key * 0x9E3779B97F4A7C15ull) >> 32) & tbl->mask;
    for (u32 i = 0; i <= tbl->mask; i++) {
        u32 idx = (h + i) & tbl->mask;
        if (tbl->keys[idx] == key)
            return;
        if (tbl->keys[idx] == 0) {
            tbl->keys[idx] = key;
            return;
        }
    }
}

static bool reclaim_set_has(const ReclaimKeyTable* tbl, u64 key) {
    if (!key)
        return false;
    u32 h = (u32)((key * 0x9E3779B97F4A7C15ull) >> 32) & tbl->mask;
    for (u32 i = 0; i <= tbl->mask; i++) {
        u32 idx = (h + i) & tbl->mask;
        if (tbl->keys[idx] == key)
            return true;
        if (tbl->keys[idx] == 0)
            return false;
    }
    return false;
}

static void reclaim_map_note_klass(ReclaimKeyTable* tbl, u64 key, u64 klass) {
    if (!key)
        return;
    u32 h = (u32)((key * 0x9E3779B97F4A7C15ull) >> 32) & tbl->mask;
    for (u32 i = 0; i <= tbl->mask; i++) {
        u32 idx = (h + i) & tbl->mask;
        if (tbl->keys[idx] == key) {
            if (tbl->vals[idx] != klass)
                tbl->vals[idx] = 0; // multiple classes wrote this physical page
            return;
        }
        if (tbl->keys[idx] == 0) {
            tbl->keys[idx] = key;
            tbl->vals[idx] = klass;
            return;
        }
    }
}

static bool reclaim_map_other_klass(const ReclaimKeyTable* tbl, u64 key, u64 klass) {
    if (!key)
        return false;
    u32 h = (u32)((key * 0x9E3779B97F4A7C15ull) >> 32) & tbl->mask;
    for (u32 i = 0; i <= tbl->mask; i++) {
        u32 idx = (h + i) & tbl->mask;
        if (tbl->keys[idx] == key)
            return tbl->vals[idx] != klass;
        if (tbl->keys[idx] == 0)
            return false;
    }
    return false;
}

static void reclaim_sweep_locked(bool do_phase1, u32* batch_tex_out, u64* batch_tiles_out) {
    u32 ep = g_targets.epoch;

    // Phase 2: confirm and unmap textures armed in Phase 1 that remained untouched across the grace
    // window and whose prior GPU work has retired.
    if (g_targets.reclaim_pending_count > 0) {
        for (u32 i = 0; i < g_targets.count; i++) {
            TargetTexture* t = g_targets.entries[i];
            if (!t->reclaim_pending)
                continue;
            TargetIdEpoch ide = t->id < ACTIVE_ID_BITS ? g_id_epochs[t->id] : TargetIdEpoch{0, 0};
            u32 touch_ep = t->last_epoch > ide.touch ? t->last_epoch : ide.touch;
            // Any touch at or within one epoch before Phase 1 may have raced past the lock-free active
            // check before Phase 1 cleared it; resurrect in O(1) without unmapping.
            if (touch_ep + 1 >= t->reclaim_epoch) {
                t->last_epoch = touch_ep;
                if (ide.write > t->last_write_epoch)
                    t->last_write_epoch = ide.write;
                activate_one_locked(t);
                continue;
            }
            if (ep >= t->reclaim_epoch + RECLAIM_CONFIRM_EPOCHS &&
                gpu_retire_point_reached(t->reclaim_retire)) {
                u32 freed_tiles = unmap_tiles_locked(t);
                t->reclaim_pending = false;
                t->was_reclaimed = true;
                t->srv_checked = false;
                InterlockedDecrement(&g_targets.reclaim_pending_count);
                g_targets.active_count--;
                g_targets.reclaimed_textures++;
                (*batch_tex_out)++;
                *batch_tiles_out += freed_tiles;
            }
        }
    }

    if (!do_phase1 || !g_targets.active_count)
        return;

    // Sync lock-free ID touch epochs into active textures before classifying ages.
    for (u32 i = 0; i < g_targets.count; i++) {
        TargetTexture* t = g_targets.entries[i];
        if (!t->active)
            continue;
        if (t->id < ACTIVE_ID_BITS) {
            TargetIdEpoch ide = g_id_epochs[t->id];
            if (ide.touch > t->last_epoch)
                t->last_epoch = ide.touch;
            if (ide.write > t->last_write_epoch)
                t->last_write_epoch = ide.write;
        }
    }

    u32 cap = reclaim_pow2(g_targets.shared.live * 2u + 1u);
    ReclaimKeyTable young_class_keys = {}, young_written_phys = {};
    if (!reclaim_table_init(&young_class_keys, cap, false) ||
        !reclaim_table_init(&young_written_phys, cap, true)) {
        reclaim_table_free(&young_class_keys);
        reclaim_table_free(&young_written_phys);
        return;
    }

    for (u32 i = 0; i < g_targets.count; i++) {
        const TargetTexture* t = g_targets.entries[i];
        if (!t->active)
            continue;
        u32 age = ep >= t->last_epoch ? ep - t->last_epoch : 0;
        if (age < RECLAIM_ALIAS_AGE_EPOCHS) {
            for (u32 n = 0; n < t->tile_count; n++) {
                if (t->tiles[n] != GPU_NO_TILE && t->keys[n] != SHARED_TILE_PRIVATE)
                    reclaim_set_add(&young_class_keys, t->keys[n]);
            }
        }
        if (!t->stale && t->last_write_epoch && ep >= t->last_write_epoch &&
            ep - t->last_write_epoch < RECLAIM_YOUNG_WRITE_EPOCHS) {
            u32 pages = (u32)(t->size >> MEM_PAGE_SHIFT);
            if (pages > t->tile_count)
                pages = t->tile_count;
            if (pages && ensure_scratch_keys(pages)) {
                shared_tile_keys(t->start, pages, g_targets.scratch_keys);
                for (u32 p = 0; p < pages; p++) {
                    if (g_targets.scratch_keys[p] != SHARED_TILE_PRIVATE)
                        reclaim_map_note_klass(&young_written_phys, g_targets.scratch_keys[p], t->klass);
                }
            }
        }
    }

    // Phase 1: arm idle active textures overwritten by an active different-class target over the same
    // physical memory, provided no young same-class sibling shares their tiles. Tiles stay mapped until
    // Phase 2 confirms zero concurrent touches and GPU retirement.
    for (u32 i = 0; i < g_targets.count; i++) {
        TargetTexture* t = g_targets.entries[i];
        if (!t->active || t->stale)
            continue;
        u32 age = ep >= t->last_epoch ? ep - t->last_epoch : 0;
        if (age < RECLAIM_ALIAS_AGE_EPOCHS)
            continue;
        u32 pages = (u32)(t->size >> MEM_PAGE_SHIFT);
        if (pages > t->tile_count)
            pages = t->tile_count;
        if (!pages || !ensure_scratch_keys(pages))
            continue;
        shared_tile_keys(t->start, pages, g_targets.scratch_keys);
        u32 mapped_pages = 0, alias_pages = 0;
        for (u32 p = 0; p < pages; p++) {
            u64 pk = g_targets.scratch_keys[p];
            if (pk == SHARED_TILE_PRIVATE)
                continue;
            mapped_pages++;
            if (reclaim_map_other_klass(&young_written_phys, pk, t->klass))
                alias_pages++;
        }
        if (!target_tiles_alias_overwritten(alias_pages, mapped_pages))
            continue;
        bool shared_with_young = false;
        for (u32 n = 0; n < t->tile_count; n++) {
            if (t->tiles[n] != GPU_NO_TILE && t->keys[n] != SHARED_TILE_PRIVATE &&
                reclaim_set_has(&young_class_keys, t->keys[n])) {
                shared_with_young = true;
                break;
            }
        }
        if (shared_with_young)
            continue;
        if (ACTIVE_ID_BITS > t->id) {
            long mask = ~active_id_bit(t->id);
            InterlockedAnd(&g_active_ids[t->id / 32], mask);
            InterlockedAnd(&g_srv_checked_ids[t->id / 32], mask);
        }
        t->srv_checked = false;
        InterlockedExchange(&t->active, 0);
        t->reclaim_pending = true;
        t->reclaim_epoch = ep;
        gpu_retire_point(&t->reclaim_retire);
        InterlockedIncrement(&g_targets.reclaim_pending_count);
    }

    reclaim_table_free(&young_class_keys);
    reclaim_table_free(&young_written_phys);
}

// Textures over [base, base + size) show other memory now: resolved again before the next submission.
static void on_mapping_changed(const u8* base, u64 size) {
    u64 start = (u64)base, end = start + size;
    AcquireSRWLockExclusive(&g_targets.lock);
    for (u32 i = lower_bound(end); i > 0; i--) {
        TargetTexture* t = g_targets.entries[i - 1];
        if (t->start + g_targets.max_size <= start)
            break; // nothing starting this early reaches the change
        if (t->start + t->size <= start)
            continue;
        if (!t->active) {
            if (t->srv_checked && has_live_class_tile_locked(t))
                activate_locked(t);
            continue;
        }
        t->last_write_epoch = 0;
        if (t->id < ACTIVE_ID_BITS)
            g_id_epochs[t->id].write = 0;
        if (t->stale)
            continue;
        t->stale = true;
        InterlockedIncrement(&g_targets.stale);
    }
    ReleaseSRWLockExclusive(&g_targets.lock);
}

void target_tiles_submit() {
    if (!g_targets.queue)
        return;
    u64 now = GetTickCount64();
    bool tick_due = now - g_targets.epoch_ms >= TARGET_EPOCH_MS;
    if (g_targets.stale || g_targets.unused_count || g_targets.removed_count || tick_due) {
        AcquireSRWLockExclusive(&g_targets.lock);
        u32 reclaimed_batch = 0;
        u64 reclaimed_tiles = 0;
        if (now - g_targets.epoch_ms >= TARGET_EPOCH_MS) {
            g_targets.epoch_ms = now;
            g_targets.epoch = g_targets.epoch + 1;
            u32 ep = g_targets.epoch;
            bool do_phase1 = ep - g_targets.last_sweep_epoch >= RECLAIM_SWEEP_EPOCHS;
            bool do_phase2 = g_targets.reclaim_pending_count > 0 &&
                             ep - g_targets.last_confirm_epoch >= RECLAIM_CONFIRM_EPOCHS;
            if (do_phase1 || do_phase2) {
                reclaim_sweep_locked(do_phase1, &reclaimed_batch, &reclaimed_tiles);
                if (do_phase1)
                    g_targets.last_sweep_epoch = ep;
                if (do_phase2 || do_phase1)
                    g_targets.last_confirm_epoch = ep;
            }
        }
        long removed = g_targets.removed_count;
        if (g_targets.stale || removed || reclaimed_batch) {
            for (u32 i = 0; i < g_targets.count; i++) {
                if (g_targets.entries[i]->stale)
                    resolve(g_targets.entries[i]);
            }
            // After resolving: a texture over the same memory took its shared tiles (and contents) again.
            for (long i = 0; i < removed; i++)
                unmap_tiles_locked(g_targets.removed[i]);
            flush_discards();
            ID3D12CommandList* lists[1];
            u32 count = 0;
            if (g_targets.init_list) {
                HRESULT hr = g_targets.init_list->Close();
                if (SUCCEEDED(hr))
                    lists[count++] = g_targets.init_list;
                else if (!gpu_device_lost(hr))
                    LOG_E("d3d12", "cannot close the render target discards (0x%08lx)", (unsigned long)hr);
            }
            // After the mappings (queue operations run in order). Title submissions counted from now on
            // wait for it (gpu_queue_follow_tiles).
            u64 number = gpu_queue_execute(g_targets.queue, g_targets.slot, count, lists);
            if (count)
                gpu_list_pool_submitted(&g_targets.init_lists, g_targets.init_entry, number);
            g_targets.init_list = nullptr;
            // Only now: a submission on another queue seeing no stale textures must come after the
            // submission mapping them.
            g_targets.stale = 0;
            // The submission unmapped them: the textures go once it ran, their own tiles with the
            // other tiles they let go of (handed out again once the GPU passed it, see gpu_tiles_free).
            for (long i = 0; i < removed; i++) {
                gpu_retire(g_targets.removed[i]->texture);
                free(g_targets.removed[i]);
            }
            g_targets.removed_count = 0;
            gpu_tiles_free((u32)g_targets.freed_count, g_targets.freed);
            g_targets.freed_count = 0;
        }
        // Tiles nothing took again since they lost their last reference.
        for (long i = 0; i < g_targets.unused_count; i++)
            drop_unused(g_targets.unused[i]);
        g_targets.unused_count = 0;
        if (reclaimed_batch > 0) {
            LOG_I("d3d12",
                  "render target tiles reclaimed: %u textures (%llu MiB), total=%u reactivated=%u; "
                  "active=%u/%u (%llu MiB shared + %llu MiB own)",
                  reclaimed_batch, reclaimed_tiles * GPU_TILE_SIZE / MiB(1), g_targets.reclaimed_textures,
                  g_targets.reactivated_textures, g_targets.active_count, g_targets.count,
                  (u64)g_targets.shared.live * GPU_TILE_SIZE / MiB(1),
                  g_targets.own_tiles * GPU_TILE_SIZE / MiB(1));
        }
        ReleaseSRWLockExclusive(&g_targets.lock);
    }
}

// --- ids ---------------------------------------------------------------------------------------------

// The live texture of `id`, or nullptr. Lock held.
static TargetTexture* find_live(u32 id) {
    const u64* entry = id ? tile_class_find(&g_targets.ids, id, 0) : nullptr;
    return entry ? (TargetTexture*)*entry : nullptr;
}

u32 target_tiles_id(const ConsoleResource* r) {
    // The title holds the resource, so its texture isn't removed meanwhile; the id never changes.
    const TargetTexture* t = r->target;
    return t ? t->id : 0;
}

void target_tiles_usage(TargetTileUsage* out) {
    AcquireSRWLockShared(&g_targets.lock);
    out->textures = g_targets.count;
    out->active = g_targets.active_count;
    out->shared = (u64)g_targets.shared.live * GPU_TILE_SIZE;
    out->own = g_targets.own_tiles * GPU_TILE_SIZE;
    out->referenced = g_targets.references * GPU_TILE_SIZE;
    ReleaseSRWLockShared(&g_targets.lock);
}

void target_tiles_init() {
    char value[8];
    DWORD n = GetEnvironmentVariableA("SLUDGE_TARGET_TILES", value, sizeof(value));
    if (n && n < sizeof(value) && value[0] == '0') {
        LOG_I("d3d12", "render target textures are whole (SLUDGE_TARGET_TILES=0)");
        return;
    }
    // Tiles of render targets and depth textures come from the tile pool's heaps, which hold them from
    // resource heap tier 2 on (gpu/tile_pool.h).
    D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
    gpu_device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof(o));
    if (o.ResourceHeapTier < D3D12_RESOURCE_HEAP_TIER_2)
        return;
    g_targets.tier2_zero_reads = o.TiledResourcesTier >= D3D12_TILED_RESOURCES_TIER_2;
    // Mappings change on the tile queue, shared with the other reserved textures, so title work waits
    // for one queue; it is a direct queue, which discards of render target and depth textures need.
    g_targets.queue = gpu_tile_queue();
    if (!g_targets.queue) {
        LOG_E("d3d12", "no tile queue; render target textures are whole");
        return;
    }
    g_targets.slot = gpu_tile_queue_slot();
    g_targets.init_lists.type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    g_targets.init_lists.name = "render target discards";
    // Committed buffers start zeroed.
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC1 zeros = {};
    zeros.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    zeros.Width = (u64)ZERO_TILES * GPU_TILE_SIZE;
    zeros.Height = 1;
    zeros.DepthOrArraySize = 1;
    zeros.MipLevels = 1;
    zeros.SampleDesc.Count = 1;
    zeros.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &zeros,
                                                      D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                      nullptr, IID_PPV_ARGS(&g_targets.zeros))))
        LOG_W("d3d12", "cannot make the zeros for fresh render target tiles; they keep old contents");
    else
        gpu_set_name(g_targets.zeros, "render target tiles: zeros");
    mem_add_mapping_listener(on_mapping_changed);
    g_targets.epoch = 1;
    g_targets.epoch_ms = GetTickCount64();
    g_targets.enabled = true;
}
