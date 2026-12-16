#pragma once

#include "gpu/gpu.h"

// VRAM for reserved textures, handed out in 64 KiB tiles from heaps of GPU_TILE_HEAP_TILES tiles.
//
// Console titles map memory into textures page by page as they stream their contents in; the desktop
// textures of such memory are reserved resources whose tiles get VRAM from here only where the title
// mapped memory, so they take what the console's do. A tile is a number naming its heap and its place
// in it. Thread safe.

#define GPU_TILE_SIZE            KiB(64)
#define GPU_TILE_HEAP_TILES      1024u // 64 MiB pinned heaps and tile-ID slot stride
#define GPU_TEX_HEAP_TILES       512u  // 32 MiB heaps for streaming GPU_TILE_TEXTURE
#define GPU_TILE_MAX_HEAPS       256u  // up to 256 tile heaps
#define GPU_TILE_HEAP_MASK_WORDS (GPU_TILE_MAX_HEAPS / 64u)
#define GPU_NO_TILE              0xffffffffu

static_assert((GPU_TILE_MAX_HEAPS % 64u) == 0, "GPU_TILE_MAX_HEAPS must be a multiple of 64");
static_assert(GPU_TEX_HEAP_TILES <= GPU_TILE_HEAP_TILES && (GPU_TEX_HEAP_TILES % 64u) == 0,
              "GPU_TEX_HEAP_TILES must be a multiple of 64 and <= GPU_TILE_HEAP_TILES");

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

// `count` tiles, all from one heap (one tile mapping call covers them). False, logged once, if VRAM
// runs out.
bool gpu_tiles_alloc(u32 count, u32* tiles);
bool gpu_tiles_alloc_class(u32 count, u32* tiles, GpuTileClass kind);

// Seals pending freed tiles and reclaims completed batches, releasing empty heaps beyond spares.
void gpu_tiles_reclaim();

// Live GPU_TILE_TEXTURE heap compaction policy (scaled to GPU_TEX_HEAP_TILES = 32 MiB):
// - Only mark a heap draining when its used tiles are <= MAX_USED (75% occupancy; sparsest heaps drain
//   first via gpu_tile_pick_draining_heap),
// - Keep at least HEADROOM_TILES (2 x 32 MiB = 64 MiB) of free tiles across the remaining non-draining
//   heaps when starting a drain, and cancel draining only if headroom drops below CANCEL_HEADROOM_TILES
//   (1 x 32 MiB = 32 MiB hysteresis floor), so compaction avoids churn without forcing new heap allocations.
#define GPU_TEX_COMPACT_MAX_DRAINING          4u
#define GPU_TEX_COMPACT_MAX_USED              ((GPU_TEX_HEAP_TILES * 3u) / 4u) // <= 384 tiles (24 MiB)
#define GPU_TEX_COMPACT_HEADROOM_TILES        (2u * GPU_TEX_HEAP_TILES)        // 64 MiB headroom to start
#define GPU_TEX_COMPACT_CANCEL_HEADROOM_TILES GPU_TEX_HEAP_TILES               // 32 MiB cancel floor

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

// Tiles a reserved resource stopped using; handed out again once the GPU finished the work submitted
// before this call. Unmap them first on a queue that work counted later waits for (textures: the tile
// queue, see gpu_tile_queue), and free them once that unmapping is counted: work recorded earlier and
// submitted later then can't reach them through the old mapping.
void gpu_tiles_free(u32 count, const u32* tiles);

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
// Where slots are: their heap and the offset in it.
inline u64 gpu_slots_offset(const GpuSlots& s) {
    return (u64)gpu_tile_offset(s.tile) * GPU_TILE_SIZE + (u64)s.first * GPU_SLOT_SIZE;
}
