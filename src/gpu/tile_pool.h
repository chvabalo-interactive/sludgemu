#pragma once

#include <intrin.h>

#include "gpu/gpu.h"
#include "gpu/residency.h"

// VRAM for reserved and placed textures, handed out in 64 KiB tiles from heaps of GPU_TILE_HEAP_TILES tiles.
//
// Console titles map memory into textures page by page as they stream their contents in; the desktop
// textures of such memory are reserved resources whose tiles get VRAM from here only where the title
// mapped memory, so they take what the console's do. A tile is a number naming its heap and its place
// in it. Thread safe.

#define GPU_TILE_SIZE            KiB(64)
#define GPU_TILE_HEAP_TILES      1024u // 64 MiB heaps
#define GPU_TILE_MAX_HEAPS       256u  // 16 GiB of tiles
#define GPU_TILE_HEAP_MASK_WORDS (GPU_TILE_MAX_HEAPS / 64u)
#define GPU_NO_TILE              0xffffffffu

static_assert((GPU_TILE_MAX_HEAPS % 64u) == 0, "GPU_TILE_MAX_HEAPS must be a multiple of 64");

struct GpuTileHeapMask {
    u64 words[GPU_TILE_HEAP_MASK_WORDS];
};

inline void gpu_tile_heap_mask_clear(GpuTileHeapMask* m) {
    for (u32 i = 0; i < GPU_TILE_HEAP_MASK_WORDS; i++)
        m->words[i] = 0;
}

inline void gpu_tile_heap_mask_set_heap(GpuTileHeapMask* m, u32 heap) {
    if (heap < GPU_TILE_MAX_HEAPS)
        m->words[heap >> 6] |= 1ull << (heap & 63u);
}

inline void gpu_tile_heap_mask_set_tile(GpuTileHeapMask* m, u32 tile) {
    if (tile != GPU_NO_TILE)
        gpu_tile_heap_mask_set_heap(m, tile / GPU_TILE_HEAP_TILES);
}

inline bool gpu_tile_heap_mask_test_heap(const GpuTileHeapMask& m, u32 heap) {
    return heap < GPU_TILE_MAX_HEAPS && ((m.words[heap >> 6] >> (heap & 63u)) & 1ull) != 0;
}

inline bool gpu_tile_heap_mask_test_tile(const GpuTileHeapMask& m, u32 tile) {
    return tile != GPU_NO_TILE && gpu_tile_heap_mask_test_heap(m, tile / GPU_TILE_HEAP_TILES);
}

inline bool gpu_tile_heap_mask_intersects(const GpuTileHeapMask& a, const GpuTileHeapMask& b) {
    u64 acc = 0;
    for (u32 i = 0; i < GPU_TILE_HEAP_MASK_WORDS; i++)
        acc |= a.words[i] & b.words[i];
    return acc != 0;
}

enum GpuTileClass : u8 {
    GPU_TILE_PINNED = 0,  // page tables, render target tiles, 4 KiB slots (mapped by pool views)
    GPU_TILE_TEXTURE = 1, // reserved streaming textures (never mapped by page-table pool views)
};

// What a tile is handed out for. Domains share the heap classes above (only streaming textures are
// texture-class), so heap placement, reclaim and compaction policy stay class-wide; the domain only
// splits the live-tile accounting, per class.
enum GpuTileDomain : u8 {
    GPU_TILE_DOMAIN_PT = 0,      // page-table tiles (units, directories)
    GPU_TILE_DOMAIN_TARGET = 1,  // render target tiles
    GPU_TILE_DOMAIN_SLOT = 2,    // 4 KiB slots' backing tiles
    GPU_TILE_DOMAIN_TEXTURE = 3, // reserved streaming textures
};
#define GPU_TILE_DOMAIN_COUNT 4u

inline GpuTileClass gpu_tile_domain_class(GpuTileDomain domain) {
    return domain == GPU_TILE_DOMAIN_TEXTURE ? GPU_TILE_TEXTURE : GPU_TILE_PINNED;
}

// `count` tiles of `domain`, all from one heap (one tile mapping call covers them). False, logged
// once, if VRAM runs out.
bool gpu_tiles_alloc(GpuTileDomain domain, u32 count, u32* tiles);

// Tiles following each other in one heap, for a texture placed there whole (GPU_TILE_DOMAIN_TEXTURE tiles):
// `first` and the `count` - 1 after it, at most GPU_TILE_RUN_MAX. Only from room there is: false when no heap
// has such a run, since a new heap for one would leave the scattered room of the others unused. The
// resource placed there is retired before the tiles are freed; nothing needs unmapping. Compaction can't
// move them: a draining heap empties of them as their textures go.
#define GPU_TILE_RUN_MAX 128u
bool gpu_tiles_alloc_run(u32 count, u32* first);
void gpu_tiles_free_run(u32 count, u32 first);

// The first of `count` clear bits in a row among the `bits` (a multiple of 64) of `taken`, or `bits`.
inline u32 gpu_tile_find_run(const u64* taken, u32 bits, u32 count) {
    u32 at = 0;
    while (at + count <= bits) {
        // The last taken tile of those the run would cover: the next place to try is past it.
        u32 last = at + count - 1;
        u32 w = last / 64;
        u64 word = taken[w] & (~0ull >> (63 - last % 64));
        while (!word && w > at / 64)
            word = taken[--w];
        if (w == at / 64)
            word &= ~0ull << (at % 64);
        if (!word)
            return at;
        unsigned long bit;
        _BitScanReverse64(&bit, word);
        at = w * 64 + bit + 1;
    }
    return bits;
}

// One page-table tile for a frame page the GPU only reads. The tile is a GPU_TILE_DOMAIN_PT tile (same
// frees, same accounting), taken from a heap whose tiles back frame reads: that affinity is a hint on
// the heap, not a partition. The tile comes from a matching live heap with room; only when none has
// room, from an empty heap of either affinity (reclassified in place) or a heap of its own; and only
// when no heap can be made, from any compatible pinned heap with room. Frame reads are the churn
// (thousands of tiles a second); keeping them in heaps of their own lets the whole backing go back to
// D3D12 once those tiles are unmapped and freed, while section and writable tiles stay in heaps that
// never empty. A tile write-upgraded later keeps its tile.
bool gpu_tiles_alloc_frame_read(u32* tile);

// Atomically reserves a whole-heap evacuation of frame-read page-table tiles: the sparsest nonempty
// viewed frame-read pinned heap whose every taken tile `eligible` accepts (called with each tile's global
// id, under the caller's lock; the caller answers for page-table ownership and pending state) has all its
// n tiles paired old_tiles[i] -> new_tiles[i] in existing free slots of other nonempty viewed frame-read
// heaps (pending-freed tiles there are still taken; only free slots count), fullest first. A source with
// any ineligible taken tile is skipped entirely; eligibility is per tile, no global pending scan.
// Creates no heap and releases nothing; on false nothing changed (no partial reservation). On true the
// destination tiles are already taken (counted as GPU_TILE_DOMAIN_PT live) and the source heap takes no
// new tiles until it empties; the caller submits the remaps and then frees the source tiles with the
// normal gpu_tiles_free(GPU_TILE_DOMAIN_PT, n, old_tiles). Callers hold their own lock (taken before the
// pool's), keeping eligibility stable while it is asked.
bool gpu_tiles_pack_frame_reads(bool (*eligible)(u32 tile), u32* old_tiles, u32* new_tiles, u32* count);

// Seals pending freed tiles and reclaims completed batches, releasing empty heaps beyond spares.
void gpu_tiles_reclaim();

// Trim cold empty spares under pressure, even hot spares when critical. Returns whether nonempty
// frame-read heaps have a whole heap of slack for an opportunistic pack. `now` is GetTickCount64().
bool gpu_tiles_trim_empty(GpuPressure pressure, u64 now);

// Live tile-pool accounting, read under the pool lock. Everything is in tiles (GPU_TILE_SIZE each) and
// covers the reserved-texture heaps only. A 4 KiB slot lives in a tile that was handed out for it, so
// slots are already inside these numbers through that backing tile and must not be added on top: a
// 64 KiB tile holding 16 slots is one `used` tile here, not sixteen.
//
// `used` is tiles handed out and not yet given back; `pending_free` is the part of `used` that was given
// back but whose freeing batch the GPU has not passed yet - both the open batch (freed since the last
// seal) and sealed batches not reclaimed yet - so `used - pending_free` is what live owners hold. `live`
// splits that by domain: for each class its domains' live tiles plus `pending_free` make up exactly
// `used`. `free`
// is tiles in live heaps that nothing holds. `capacity` is every tile of the live heaps, so
// capacity = free + used, and a heap being created or released is in neither until it is sealed/reclaimed.
struct GpuTilePoolStats {
    u32 live[GPU_TILE_DOMAIN_COUNT]; // [GPU_TILE_DOMAIN_*]: handed out, not yet given back
    u32 used[2];         // [GPU_TILE_PINNED], [GPU_TILE_TEXTURE]
    u32 pending_free[2]; // freed, not reclaimed yet (open and sealed batches): included in used
    u32 free[2];
    u32 capacity[2];
    u32 heaps[2];
    u32 draining[2]; // GPU_TILE_TEXTURE heaps being compacted (their tiles count above)
    // Pinned heaps whose tiles back page-table frame reads: live heaps and tiles taken in them (including
    // freed-not-reclaimed ones, like `used`). Affinity only: a tile there is still a page-table tile in
    // every count above.
    u32 frame_read_heaps;
    u32 frame_read_taken;
};
void gpu_tiles_pool_stats(GpuTilePoolStats* out);

// Heap turnover, cumulative since start and read under the pool lock. `made` counts heaps created per
// class, `released` counts heaps given back to D3D12 per class. `trims` counts budget-triggered trims
// under local pressure; `trim_retired` counts empty heaps such a trim
// marked retiring (viewed pinned heaps wait for their view to unmap them), `trim_released` those it
// released at once, and `trim_view_released` those released later when the view unmapped them - so
// trim_retired = trim_released + trim_view_released plus whatever is still waiting. Same-class churn
// is derived offline from `made` and `released` deltas across samples.
struct GpuTileHeapStats {
    u32 made[2];             // [GPU_TILE_PINNED], [GPU_TILE_TEXTURE]
    u32 released[2];
    u32 trims;
    u32 trim_retired[2];
    u32 trim_released[2];
    u32 trim_view_released[2];
    u32 frame_read_retired;  // frame-read heaps marked retiring (a pool view still mapped them)
    u32 frame_read_released; // frame-read heaps given back to D3D12
};
void gpu_tile_heap_stats(GpuTileHeapStats* out);

// Live tiles of one class across its domains.
inline u32 gpu_tile_pool_live_class(const GpuTilePoolStats& s, GpuTileClass c) {
    u32 n = 0;
    for (u32 d = 0; d < GPU_TILE_DOMAIN_COUNT; d++)
        if (gpu_tile_domain_class((GpuTileDomain)d) == c)
            n += s.live[d];
    return n;
}

// True when a snapshot is self-consistent: for each class capacity = free + used, the tiles freed but not
// reclaimed yet are part of used (never more than it), the class's live domain tiles plus its pending
// frees make up exactly its used tiles, and no more texture heaps are draining than exist.
// `bad_class` receives the first class that fails, or 2 when none does. Pure, so the arithmetic the report
// relies on is testable without a device.
inline bool gpu_tile_pool_stats_consistent(const GpuTilePoolStats& s, u32* bad_class = nullptr) {
    u32 bad = 2;
    for (u32 c = 0; c < 2 && bad == 2; c++) {
        if (s.pending_free[c] > s.used[c] || (u64)s.free[c] + s.used[c] != s.capacity[c] ||
            (u64)gpu_tile_pool_live_class(s, (GpuTileClass)c) + s.pending_free[c] != s.used[c])
            bad = c;
    }
    if (bad == 2 && s.draining[GPU_TILE_TEXTURE] > s.heaps[GPU_TILE_TEXTURE])
        bad = GPU_TILE_TEXTURE;
    if (bad_class)
        *bad_class = bad;
    return bad == 2;
}

// Live GPU_TILE_TEXTURE heap compaction policy:
// - Only mark a heap draining when its used tiles are <= MAX_USED (guaranteed >= 2x return per MiB copied),
// - Keep at least HEADROOM_TILES (2 x 64 MiB = 128 MiB) of free tiles across the remaining non-draining
//   heaps after absorbing all draining heaps' tiles, so compaction never forces a new heap allocation.
#define GPU_TEX_COMPACT_MAX_DRAINING   4u
#define GPU_TEX_COMPACT_MAX_USED       (GPU_TILE_HEAP_TILES / 2u) // <= 512 tiles (32 MiB)
#define GPU_TEX_COMPACT_HEADROOM_TILES (2u * GPU_TILE_HEAP_TILES) // 128 MiB headroom

// Pure selector for the next GPU_TILE_TEXTURE heap to mark draining. `used[i]` is used tiles (0..heap_tiles),
// `eligible[i]` is true iff slot `i` is a live, non-retiring, non-draining GPU_TILE_TEXTURE heap.
// `draining_used` is total live tiles across already-draining heaps. Returns slot index, or `count` if none
// should be marked draining (picks sparsest `used > 0 && used <= max_used`, tie-breaking by lowest slot).
inline u32 gpu_tile_pick_draining_heap(const u32* used, const bool* eligible, u32 count, u32 heap_tiles,
                                       u32 draining_used, u32 max_used, u32 headroom_tiles) {
    u64 non_draining_free = 0;
    u32 live_eligible = 0;
    for (u32 i = 0; i < count; i++) {
        if (!eligible[i])
            continue;
        live_eligible++;
        non_draining_free += (heap_tiles - used[i]);
    }
    if (live_eligible <= 2)
        return count;
    u32 best = count;
    u32 best_used = max_used + 1;
    for (u32 i = 0; i < count; i++) {
        if (!eligible[i])
            continue;
        u32 u = used[i];
        if (!u || u > max_used)
            continue;
        if (u < best_used) {
            best_used = u;
            best = i;
        }
    }
    if (best == count)
        return count;
    u64 other_free = non_draining_free - (heap_tiles - best_used);
    if (other_free < (u64)draining_used + best_used + headroom_tiles)
        return count;
    return best;
}

// The texel box of one standard tile of mip `mip` (`at` in that mip's tile coordinates), clipped to the
// mip's block-aligned extent: what a compaction copy of that tile moves (`block_w`/`block_h` from
// format_info). Shared by live compaction and its test so the two can't drift.
inline D3D12_BOX gpu_tile_compact_standard_box(const D3D12_RESOURCE_DESC& desc, u32 mip, u32 block_w,
                                               u32 block_h, const D3D12_TILE_SHAPE& shape,
                                               const D3D12_TILED_RESOURCE_COORDINATE& at) {
    u32 mip_w = (u32)(desc.Width >> mip);
    if (!mip_w)
        mip_w = 1;
    u32 mip_h = desc.Height >> mip;
    if (!mip_h)
        mip_h = 1;
    u32 mip_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                    ? (desc.DepthOrArraySize >> mip ? (desc.DepthOrArraySize >> mip) : 1u)
                    : 1u;
    u32 lim_w = ALIGN_UP(mip_w, block_w);
    u32 lim_h = ALIGN_UP(mip_h, block_h);
    D3D12_BOX box = {};
    box.left = at.X * shape.WidthInTexels;
    box.top = at.Y * shape.HeightInTexels;
    box.front = at.Z * shape.DepthInTexels;
    box.right = box.left + shape.WidthInTexels;
    if (box.right > lim_w)
        box.right = lim_w;
    box.bottom = box.top + shape.HeightInTexels;
    if (box.bottom > lim_h)
        box.bottom = lim_h;
    box.back = box.front + shape.DepthInTexels;
    if (box.back > mip_d)
        box.back = mip_d;
    return box;
}

// Allocates `count` GPU_TILE_TEXTURE tiles strictly from existing non-draining heaps (never creates a new
// heap and never allocates from a draining heap). Used by live texture tile compaction.
bool gpu_tiles_alloc_compact(u32 count, u32* tiles);

// Evaluates GPU_TILE_TEXTURE heap fragmentation, marking sparse heaps draining when slack exceeds headroom
// (and cancelling draining if headroom drops). Returns whether any GPU_TILE_TEXTURE heap is draining.
bool gpu_tiles_update_compaction();

// Lock-free fast checks for live compaction.
bool gpu_tile_pool_has_draining();
bool gpu_tile_is_draining(u32 tile);
void gpu_tile_draining_mask(GpuTileHeapMask* out);

// `count` tiles of `domain` a reserved resource stopped using; handed out again once the GPU finished the
// work submitted before this call. Unmap them first on a queue that work counted later waits for
// (textures: the tile queue, see gpu_tile_queue), and free them once that unmapping is counted: work
// recorded earlier and submitted later then can't reach them through the old mapping. `domain` must be
// the one the tiles were allocated with: the deferred-free enqueue is where the domain's live count drops.
void gpu_tiles_free(GpuTileDomain domain, u32 count, const u32* tiles);

// The heap holding a tile and the tile's offset in it, in tiles (for UpdateTileMappings).
ID3D12Heap* gpu_tile_heap(u32 tile);
// Names the heap holding a tile apart from heaps the slot held before (0: no heap): a new heap can get a
// released one's address.
u32 gpu_tile_heap_serial(u32 tile);

// Heaps a view of the whole pool maps (the page tables' pool views): an empty heap the pool would release
// retires instead (no tiles are handed out from it) until the view unmaps it, so no mapping ever names a
// released heap (graphics debuggers replay mappings, and a released heap's can't be).
// `heap` is a tile's index / GPU_TILE_HEAP_TILES. Callers hold their own lock, taken before the pool's.
// The heap in that slot for a view to map, marked viewed as it is handed out (nullptr: none, or retiring).
ID3D12Heap* gpu_tile_heap_view(u32 heap, u32* serial);
bool gpu_tile_heap_retiring(u32 heap);
void gpu_tile_heap_unviewed(u32 heap); // released now if it retired
// Monotonic generation bumped whenever a GPU_TILE_PINNED heap is created, marked retiring, or released.
u32 gpu_tile_pinned_generation();
inline u32 gpu_tile_offset(u32 tile) {
    return tile % GPU_TILE_HEAP_TILES;
}

// Bytes of tiles in use and of the heaps holding them (memory reports).
void gpu_tile_usage(u64* used, u64* reserved);
void gpu_tile_class_usage(u64* tex_used, u64* tex_reserved, u32* heaps_released);

// Small resources (a tile or less) placed 4 KiB apart inside tiles: desktop D3D12 lets textures whose
// most detailed mip is that small use 4 KiB placement, where a tile of their own would mostly be
// padding.
#define GPU_SLOT_SIZE  KiB(4)
#define GPU_TILE_SLOTS (GPU_TILE_SIZE / GPU_SLOT_SIZE)

struct GpuSlots {
    u32 tile;
    u16 first; // slot in the tile
    u16 count; // 0: none
};

// Consecutive slots for `size` bytes (at most a tile). False if VRAM runs out (the pool logged it).
bool gpu_slots_alloc(u64 size, GpuSlots* out);
// Slots a resource stopped using; handed out again once the GPU finished the work submitted before
// this call.
void gpu_slots_free(const GpuSlots& slots);

// 4 KiB slot usage, in bytes: what live owners hold, what they freed but the GPU may still use (the freed
// ring, oldest first), and the tiles backing slots (`GpuSlots::count` tiles). Slot bytes are inside those
// backing tiles, which are already counted as pool `used` tiles: never add slot bytes to tile bytes.
void gpu_slot_usage(u64* live, u64* pending, u64* backing);
// Where slots are: their heap and the offset in it.
inline u64 gpu_slots_offset(const GpuSlots& s) {
    return (u64)gpu_tile_offset(s.tile) * GPU_TILE_SIZE + (u64)s.first * GPU_SLOT_SIZE;
}
