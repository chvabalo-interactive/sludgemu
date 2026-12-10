#pragma once

#include "gpu/gpu.h"

// VRAM for reserved textures, handed out in 64 KiB tiles from heaps of GPU_TILE_HEAP_TILES tiles.
//
// Console titles map memory into textures page by page as they stream their contents in; the desktop
// textures of such memory are reserved resources whose tiles get VRAM from here only where the title
// mapped memory, so they take what the console's do. A tile is a number naming its heap and its place
// in it. Thread safe.

#define GPU_TILE_SIZE       KiB(64)
#define GPU_TILE_HEAP_TILES 1024u // 64 MiB heaps
#define GPU_TILE_MAX_HEAPS  256u  // 16 GiB of tiles
#define GPU_NO_TILE         0xffffffffu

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
