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
    bool stale;                  // tiles to resolve before the next submission
    bool initialized;            // resolved once (render target and depth: fresh regions discarded)
    bool resolved;               // resolved once: its keys are known
    // Activation (see target_tiles.h): its id, class, and whether it is a render target or depth texture
    // (writer), whose keys count among the holders of its class.
    u32 id;
    u64 klass;
    bool writer;
    // Whether its tiles are shared with another class, as of an alias epoch: epoch << 1 | aliased, with
    // ALIAS_KNOWN set; 0 until first asked.
    volatile u64 alias_state;
    TargetRegion* regions;
    u64* keys;  // per tile: what names it (SHARED_TILE_PRIVATE: its own)
    u32* tiles; // per tile: the pool tile, or GPU_NO_TILE (no VRAM for it: reads zero)
};

static struct {
    SRWLOCK lock;
    bool enabled;
    TargetTexture** entries; // sorted by start
    u32 count;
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
    // Activation (see target_tiles.h). Writer textures' keys by class (holders), live textures by id, and
    // the alias epoch, which moves on whenever holders change (cached aliased states are stale then).
    TileClassMap holders;
    TileClassMap ids; // key: id, class 0, value: the TargetTexture
    u32 next_id;
    volatile long alias_epoch;
    // The class that wrote each key's tile last, in submission order. Its own lock, taken after this one
    // (shared is enough for it): submissions on several queues update it while recordings read it.
    SRWLOCK owners_lock;
    TileClassMap owners;
    volatile long counters[TARGET_COUNT_KINDS];
} g_targets = {SRWLOCK_INIT};

#define ALIAS_KNOWN (1ull << 63)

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
    if (shared_tile_drop(&g_targets.shared, key, &tile)) {
        gpu_tiles_free(1, &tile);
        // A tile taken again from the pool holds nobody's contents (fresh ones are discarded).
        AcquireSRWLockExclusive(&g_targets.owners_lock);
        tile_owner_clear(&g_targets.owners, key);
        ReleaseSRWLockExclusive(&g_targets.owners_lock);
    }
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

// --- holders -----------------------------------------------------------------------------------------

// Counts a writer texture's hold of `key` among its class's (`hold`), or drops it. Lock held exclusively.
static void hold_key(const TargetTexture* t, u64 key, bool hold) {
    if (key == SHARED_TILE_PRIVATE)
        return;
    if (!hold)
        tile_holder_remove(&g_targets.holders, key, t->klass);
    else if (!tile_holder_add(&g_targets.holders, key, t->klass))
        LOG_W_ONCE("d3d12", "out of memory counting render target tile holders; aliasing is guessed");
}

// --- resolving ---------------------------------------------------------------------------------------

// Gives each tile of `t` the tile of what its page shows now, and maps the ones that changed on the tile
// queue. A new texture's regions without contents are discarded. Lock held.
// The key a texture of class `klass` names the tile of title memory `key` by: textures share a tile only
// where they are of one class (one description from one place, gpu/tile_classes.h), as larp gives every
// title texture memory of its own. Desktop drivers lay each description's texels out in their own way, so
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

// Gives each tile of `t` the tile of what its page shows now, and maps the ones that changed on the tile
// queue. A new texture's regions without contents are discarded. Lock held.
static void resolve(TargetTexture* t) {
    t->stale = false;
    if (g_targets.scratch_capacity < t->tile_count) {
        u64* grown = (u64*)realloc(g_targets.scratch_keys, t->tile_count * sizeof(u64));
        if (!grown) {
            LOG_E("d3d12", "out of memory resolving the tiles of a texture at 0x%llx", t->start);
            return;
        }
        g_targets.scratch_keys = grown;
        g_targets.scratch_capacity = t->tile_count;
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

    bool holders_changed = false;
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
            if (t->writer && key != t->keys[n]) {
                hold_key(t, t->keys[n], false);
                hold_key(t, key, true);
                holders_changed = true;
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
    if (t->writer && (holders_changed || !t->resolved))
        InterlockedIncrement(&g_targets.alias_epoch); // aliased states change with the holders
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
    t->stale = true;
    t->resolved = false;
    t->alias_state = 0;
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
    t->writer = (desc.Flags & written) != 0;
    t->initialized = !t->writer;
    t->klass = target_texture_class(desc, t->mips, t->start);
    AcquireSRWLockExclusive(&g_targets.lock);
    // Ids 0 and 1 aren't keys of the id map (and 0 means none).
    if (g_targets.next_id < 2)
        g_targets.next_id = 2;
    t->id = g_targets.next_id++;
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
    InterlockedIncrement(&g_targets.stale);
    ReleaseSRWLockExclusive(&g_targets.lock);
    return true;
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
    if (t->stale) {
        t->stale = false;
        InterlockedDecrement(&g_targets.stale);
    }
    // Its writes noted in lists not submitted yet find nothing by its id from now on.
    tile_class_erase(&g_targets.ids, t->id, 0);
    if (t->writer && t->resolved) {
        for (u32 n = 0; n < t->tile_count; n++)
            hold_key(t, t->keys[n], false);
        InterlockedIncrement(&g_targets.alias_epoch);
    }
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

// Unmaps the tiles of a removed texture on the tile queue and lets go of them. Lock held.
static void unmap_removed(TargetTexture* t) {
    for (u32 ri = 0; ri < t->region_count; ri++) {
        const TargetRegion& r = t->regions[ri];
        for (u32 n = r.first; n < r.first + r.count; n++) {
            if (t->tiles[n] == GPU_NO_TILE)
                continue;
            add_tile(t->texture, &s_unmap, r, n, nullptr, GPU_NO_TILE);
            release_tile(t->keys[n], t->tiles[n]);
            t->tiles[n] = GPU_NO_TILE;
        }
    }
    flush_batch(t->texture, &s_unmap);
}

// Textures over [base, base + size) show other memory now: resolved again before the next submission.
static void on_mapping_changed(const u8* base, u64 size) {
    u64 start = (u64)base, end = start + size;
    AcquireSRWLockExclusive(&g_targets.lock);
    for (u32 i = lower_bound(end); i > 0; i--) {
        TargetTexture* t = g_targets.entries[i - 1];
        if (t->start + g_targets.max_size <= start)
            break; // nothing starting this early reaches the change
        if (t->start + t->size <= start || t->stale)
            continue;
        t->stale = true;
        InterlockedIncrement(&g_targets.stale);
    }
    ReleaseSRWLockExclusive(&g_targets.lock);
}

static void report_activations();

void target_tiles_submit() {
    if (!g_targets.queue)
        return;
    report_activations();
    if (g_targets.stale || g_targets.unused_count || g_targets.removed_count) {
        AcquireSRWLockExclusive(&g_targets.lock);
        long removed = g_targets.removed_count;
        if (g_targets.stale || removed) {
            for (u32 i = 0; i < g_targets.count; i++) {
                if (g_targets.entries[i]->stale)
                    resolve(g_targets.entries[i]);
            }
            // After resolving: a texture over the same memory took its shared tiles (and contents) again.
            for (long i = 0; i < removed; i++)
                unmap_removed(g_targets.removed[i]);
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
        ReleaseSRWLockExclusive(&g_targets.lock);
    }
}

// --- activation --------------------------------------------------------------------------------------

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

// Walks the regions a range of subresources covers, each with the subresources a barrier on it names:
// one subresource, or a slice's packed mips (from the first packed one on, as desktop D3D12 maps them).
struct RegionWalk {
    const TargetTexture* t;
    u32 first_mip, mip_end, slice_end;
    u32 mip, slice;
};

static void walk_begin(RegionWalk* w, const TargetTexture* t, const TargetRange& r) {
    w->t = t;
    w->first_mip = r.first_mip < t->mips ? r.first_mip : t->mips;
    w->mip_end = r.mip_count >= t->mips - w->first_mip ? t->mips : w->first_mip + r.mip_count;
    w->slice = r.first_slice < t->slices ? r.first_slice : t->slices;
    w->slice_end = r.slice_count >= t->slices - w->slice ? t->slices : w->slice + r.slice_count;
    w->mip = w->first_mip;
}

static bool walk_next(RegionWalk* w, const TargetRegion** region, D3D12_BARRIER_SUBRESOURCE_RANGE* sub) {
    const TargetTexture* t = w->t;
    u32 per_slice = t->standard_mips + (t->standard_mips < t->mips ? 1 : 0);
    while (w->slice < w->slice_end) {
        if (w->mip >= w->mip_end) {
            w->slice++;
            w->mip = w->first_mip;
            continue;
        }
        u32 m = w->mip;
        if (m >= t->standard_mips) {
            *region = &t->regions[w->slice * per_slice + t->standard_mips];
            *sub = {t->standard_mips, t->mips - t->standard_mips, w->slice, 1, 0, 1};
            w->mip = w->mip_end; // the rest of the slice's mips are in it too
        } else {
            *region = &t->regions[w->slice * per_slice + m];
            *sub = {m, 1, w->slice, 1, 0, 1};
            w->mip++;
        }
        return true;
    }
    return false;
}

// Whether the texture's tiles are shared with another class: another class holds one, or wrote one last.
// Unknown keys (not resolved yet, or remapped since) count as shared. Lock held.
static bool compute_aliased(const TargetTexture* t) {
    if (!t->resolved || t->stale)
        return true;
    bool aliased = false;
    AcquireSRWLockShared(&g_targets.owners_lock);
    for (u32 n = 0; n < t->tile_count && !aliased; n++) {
        u64 key = t->keys[n];
        if (key == SHARED_TILE_PRIVATE)
            continue;
        u64 owner = tile_owner(&g_targets.owners, key);
        aliased = tile_held_by_other(&g_targets.holders, key, t->klass) || (owner && owner != t->klass);
    }
    ReleaseSRWLockShared(&g_targets.owners_lock);
    return aliased;
}

bool target_tiles_info(u32 id, TargetInfo* out) {
    // Recording doesn't wait for the lock (resolving holds it a while): a busy lock means maybe aliased,
    // which costs a list split at worst; the submission decides exactly.
    if (!TryAcquireSRWLockShared(&g_targets.lock)) {
        out->writer = true;
        out->aliased = true;
        return true;
    }
    TargetTexture* t = find_live(id);
    if (t) {
        out->writer = t->writer;
        u64 epoch = (u64)(u32)g_targets.alias_epoch;
        u64 state = t->alias_state;
        if (t->stale) {
            out->aliased = true;
        } else if ((state & ALIAS_KNOWN) && (state & ~ALIAS_KNOWN) >> 1 == epoch) {
            out->aliased = (state & 1) != 0;
        } else {
            out->aliased = compute_aliased(t);
            // (readers computing it at once store the same; one word, so never torn)
            t->alias_state = ALIAS_KNOWN | epoch << 1 | (out->aliased ? 1 : 0);
        }
    }
    ReleaseSRWLockShared(&g_targets.lock);
    return t != nullptr;
}

// The smallest and largest key of a range's tiles that names title memory; false if none does.
static bool range_key_bounds(const TargetTexture* t, const TargetRange& r, u64* lo, u64* hi) {
    *lo = UINT64_MAX;
    *hi = 0;
    RegionWalk w;
    walk_begin(&w, t, r);
    const TargetRegion* region;
    D3D12_BARRIER_SUBRESOURCE_RANGE sub;
    while (walk_next(&w, &region, &sub)) {
        for (u32 n = region->first; n < region->first + region->count; n++) {
            u64 key = t->keys[n];
            if (key == SHARED_TILE_PRIVATE)
                continue;
            *lo = key < *lo ? key : *lo;
            *hi = key > *hi ? key : *hi;
        }
    }
    return *hi != 0;
}

// Whether a range of `t` has a tile named `key`.
static bool range_has_key(const TargetTexture* t, const TargetRange& r, u64 key) {
    RegionWalk w;
    walk_begin(&w, t, r);
    const TargetRegion* region;
    D3D12_BARRIER_SUBRESOURCE_RANGE sub;
    while (walk_next(&w, &region, &sub)) {
        for (u32 n = region->first; n < region->first + region->count; n++)
            if (t->keys[n] == key)
                return true;
    }
    return false;
}

bool target_tiles_overlap(u32 a, const TargetRange& ra, u32 b, const TargetRange& rb) {
    AcquireSRWLockShared(&g_targets.lock);
    const TargetTexture* ta = find_live(a);
    const TargetTexture* tb = find_live(b);
    bool overlap = false;
    if (!ta || !tb || ta->klass == tb->klass) {
        overlap = false;
    } else if (!ta->resolved || !tb->resolved) {
        // Keys not known yet: textures over the same title memory are taken to share tiles.
        overlap = ta->start < tb->start + tb->size && tb->start < ta->start + ta->size;
    } else {
        // Rare (a texture written again after another class wrote in the same list): a plain search,
        // after a look at the key bounds, which tell most textures of other memory apart.
        u64 alo, ahi, blo, bhi;
        if (range_key_bounds(ta, ra, &alo, &ahi) && range_key_bounds(tb, rb, &blo, &bhi) && alo <= bhi &&
            blo <= ahi) {
            RegionWalk w;
            walk_begin(&w, ta, ra);
            const TargetRegion* region;
            D3D12_BARRIER_SUBRESOURCE_RANGE sub;
            while (!overlap && walk_next(&w, &region, &sub)) {
                for (u32 n = region->first; n < region->first + region->count && !overlap; n++) {
                    u64 key = ta->keys[n];
                    overlap = key != SHARED_TILE_PRIVATE && key >= blo && key <= bhi &&
                              range_has_key(tb, rb, key);
                }
            }
        }
    }
    ReleaseSRWLockShared(&g_targets.lock);
    return overlap;
}

u32 target_tiles_activation(const TargetWrite& wr, bool foreign_only, u32* next, D3D12_TEXTURE_BARRIER* out,
                            u32 max) {
    D3D12_BARRIER_SYNC sync;
    D3D12_BARRIER_ACCESS access;
    switch (wr.kind) {
    case TARGET_WRITE_RENDER_TARGET:
        sync = D3D12_BARRIER_SYNC_RENDER_TARGET;
        access = D3D12_BARRIER_ACCESS_RENDER_TARGET;
        break;
    case TARGET_WRITE_DEPTH:
        sync = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
        access = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE;
        break;
    case TARGET_WRITE_COPY:
        sync = D3D12_BARRIER_SYNC_COPY;
        access = D3D12_BARRIER_ACCESS_COPY_DEST;
        break;
    default:
        sync = D3D12_BARRIER_SYNC_RESOLVE;
        access = D3D12_BARRIER_ACCESS_RESOLVE_DEST;
        break;
    }
    u32 count = 0;
    AcquireSRWLockShared(&g_targets.lock);
    const TargetTexture* t = find_live(wr.target);
    if (t && t->writer) {
        if (foreign_only)
            AcquireSRWLockShared(&g_targets.owners_lock);
        RegionWalk w;
        walk_begin(&w, t, wr.range);
        const TargetRegion* region;
        D3D12_BARRIER_SUBRESOURCE_RANGE sub;
        u32 walked = 0;
        while (count < max && walk_next(&w, &region, &sub)) {
            if (walked++ < *next)
                continue; // a call before took it
            *next = walked;
            if (foreign_only &&
                !tile_owned_by_other(&g_targets.owners, t->keys + region->first, region->count, t->klass))
                continue;
            // Its contents are another description's: discarded, which initializes the metadata. The
            // previous owner's writes are earlier work on the queue, which the barrier waits for.
            D3D12_TEXTURE_BARRIER& b = out[count++];
            b.SyncBefore = D3D12_BARRIER_SYNC_ALL;
            b.SyncAfter = sync;
            b.AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS;
            b.AccessAfter = access;
            b.LayoutBefore = D3D12_BARRIER_LAYOUT_UNDEFINED;
            b.LayoutAfter = wr.layout;
            b.pResource = t->texture;
            b.Subresources = sub;
            b.Flags = D3D12_TEXTURE_BARRIER_FLAG_DISCARD;
        }
        if (foreign_only)
            ReleaseSRWLockShared(&g_targets.owners_lock);
    }
    ReleaseSRWLockShared(&g_targets.lock);
    return count;
}

void target_tiles_written(const TargetWrite* writes, u32 count) {
    if (!count)
        return;
    AcquireSRWLockShared(&g_targets.lock);
    AcquireSRWLockExclusive(&g_targets.owners_lock);
    for (u32 i = 0; i < count; i++) {
        const TargetTexture* t = find_live(writes[i].target);
        if (!t || !t->writer)
            continue;
        RegionWalk w;
        walk_begin(&w, t, writes[i].range);
        const TargetRegion* region;
        D3D12_BARRIER_SUBRESOURCE_RANGE sub;
        while (walk_next(&w, &region, &sub)) {
            for (u32 n = region->first; n < region->first + region->count; n++) {
                if (t->keys[n] != SHARED_TILE_PRIVATE && t->tiles[n] != GPU_NO_TILE)
                    tile_owner_set(&g_targets.owners, t->keys[n], t->klass);
            }
        }
    }
    ReleaseSRWLockExclusive(&g_targets.owners_lock);
    ReleaseSRWLockShared(&g_targets.lock);
}

void target_tiles_count(TargetCounter counter, u32 n) {
    if (counter < TARGET_COUNT_KINDS && n)
        InterlockedExchangeAdd(&g_targets.counters[counter], (long)n);
}

// Logs what activation did over the last 10 s, if anything; called with each submission.
static void report_activations() {
    static volatile LONG64 s_next = 0;
    LONG64 now = (LONG64)GetTickCount64();
    LONG64 next = s_next;
    if (now < next || InterlockedCompareExchange64(&s_next, now + 10000, next) != next)
        return;
    long c[TARGET_COUNT_KINDS];
    long any = 0;
    for (u32 i = 0; i < TARGET_COUNT_KINDS; i++) {
        c[i] = InterlockedExchange(&g_targets.counters[i], 0);
        any |= c[i];
    }
    if (any)
        LOG_I("d3d12",
              "render target activations (last 10 s): %ld at submission (%ld checks needed none), %ld within "
              "lists, %ld decided at recording; %ld list splits for first writes",
              c[TARGET_COUNT_PRELUDES], c[TARGET_COUNT_UNNEEDED], c[TARGET_COUNT_IN_LIST],
              c[TARGET_COUNT_AT_RECORDING], c[TARGET_COUNT_SPLITS]);
}

void target_tiles_usage(TargetTileUsage* out) {
    AcquireSRWLockShared(&g_targets.lock);
    out->textures = g_targets.count;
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
    g_targets.enabled = true;
}
