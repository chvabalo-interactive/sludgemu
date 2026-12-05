#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// Shared tiles (gpu/shared_tiles.h) by description class: which classes of texture hold a tile, and which
// class wrote it last.
//
// Textures of one description over the same memory hold the same texels, as on console. Textures of
// different descriptions on the same tiles don't: desktop render target and depth textures keep
// compression metadata of their own in the tiles, so one taking over tiles another wrote must be
// activated (a discard) before it writes them. A class names a description; the maps here tell which
// tiles are shared between classes (holders) and which class last wrote each tile (owners). Not thread
// safe: the owner locks.

// The class of a desktop texture description with `mips` mips over title memory from `start`: equal for
// textures that lay out and compress their texels alike (format, size, mips, samples, layout and the flags
// that matter) from the same place, so that each tile holds the same texels in both. Never 0. The same
// description from another place puts other texels in a shared tile: another class, which must be
// activated too (most textures inheriting tiles from another holder were found at another tile position).
u64 target_texture_class(const D3D12_RESOURCE_DESC1& desc, u32 mips, u64 start);

// Open addressing over (key, class) pairs, each with a value. Keys 0 and 1 aren't keys (0 names no title
// memory, see SHARED_TILE_PRIVATE; 1 marks removed entries); class 0 is a key's own entry.
struct TileClassEntry {
    u64 key; // 0: empty, 1: removed
    u64 klass;
    u64 value;
};

struct TileClassMap {
    TileClassEntry* entries;
    u32 capacity; // a power of two, or 0
    u32 used;     // entries not empty (removed ones included)
    u32 live;
};

// The value of (key, klass), or nullptr.
u64* tile_class_find(const TileClassMap* m, u64 key, u64 klass);
// The value of (key, klass), made (0) if new; nullptr if out of memory.
u64* tile_class_get(TileClassMap* m, u64 key, u64 klass);
void tile_class_erase(TileClassMap* m, u64 key, u64 klass);
void tile_class_map_free(TileClassMap* m);

// Holders: a texture of class `klass` takes the tile of `key`, or lets go of it. False if out of memory
// (the hold isn't counted).
bool tile_holder_add(TileClassMap* m, u64 key, u64 klass);
void tile_holder_remove(TileClassMap* m, u64 key, u64 klass);
// Whether a texture of a class other than `klass` holds the tile of `key`.
bool tile_held_by_other(const TileClassMap* m, u64 key, u64 klass);

// Owners: the class whose texture wrote the tile of `key` last (0: none known, as for a tile fresh from the
// pool).
void tile_owner_set(TileClassMap* m, u64 key, u64 klass);
u64 tile_owner(const TileClassMap* m, u64 key);
void tile_owner_clear(TileClassMap* m, u64 key);
// Whether a texture of class `klass` writing these tiles takes any over from another class: one of the
// keys has an owner, and it isn't `klass`. Keys 0 (no title memory) are the texture's own and count as
// its class's.
bool tile_owned_by_other(const TileClassMap* m, const u64* keys, u32 count, u64 klass);
