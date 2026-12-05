#include "gpu/tile_classes.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define KEY_EMPTY   0ull
#define KEY_REMOVED 1ull

static u64 mix(u64 v, u64 h) {
    h ^= v;
    h *= 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
}

u64 target_texture_class(const D3D12_RESOURCE_DESC1& d, u32 mips, u64 start) {
    // Flags that change how texels are laid out or compressed; the rest (sharing, video, ...) don't apply
    // to the textures here.
    const u32 flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
    u64 h = 0x5ED6E7A5C1A55ull;
    h = mix((u64)d.Dimension | (u64)d.Format << 8 | (u64)d.Layout << 40, h);
    h = mix(d.Width, h);
    h = mix((u64)d.Height | (u64)d.DepthOrArraySize << 32, h);
    h = mix((u64)mips | (u64)d.SampleDesc.Count << 16 | (u64)d.SampleDesc.Quality << 32, h);
    h = mix((u64)((u32)d.Flags & flags), h);
    h = mix(start, h);
    return h ? h : 1; // 0 means no class
}

static u32 slot_of(u64 key, u64 klass, u32 capacity) {
    return (u32)(mix(klass, key * 0x9E3779B97F4A7C15ull) >> 32) & (capacity - 1);
}

u64* tile_class_find(const TileClassMap* m, u64 key, u64 klass) {
    if (!m->capacity || key == KEY_EMPTY || key == KEY_REMOVED)
        return nullptr;
    for (u32 i = slot_of(key, klass, m->capacity), n = 0; n < m->capacity;
         i = (i + 1) & (m->capacity - 1), n++) {
        TileClassEntry& e = m->entries[i];
        if (e.key == key && e.klass == klass)
            return &e.value;
        if (e.key == KEY_EMPTY)
            return nullptr;
    }
    return nullptr;
}

// Room for one more entry: at most half the entries in use, removed ones included.
static bool make_room(TileClassMap* m) {
    if ((m->used + 1) * 2 <= m->capacity)
        return true;
    u32 capacity = 1024;
    while (capacity < (m->live + 1) * 4)
        capacity *= 2;
    TileClassEntry* entries = (TileClassEntry*)calloc(capacity, sizeof(TileClassEntry));
    if (!entries)
        return false;
    for (u32 i = 0; i < m->capacity; i++) {
        const TileClassEntry& e = m->entries[i];
        if (e.key == KEY_EMPTY || e.key == KEY_REMOVED)
            continue;
        u32 at = slot_of(e.key, e.klass, capacity);
        while (entries[at].key != KEY_EMPTY)
            at = (at + 1) & (capacity - 1);
        entries[at] = e;
    }
    free(m->entries);
    m->entries = entries;
    m->capacity = capacity;
    m->used = m->live;
    return true;
}

u64* tile_class_get(TileClassMap* m, u64 key, u64 klass) {
    if (key == KEY_EMPTY || key == KEY_REMOVED)
        return nullptr;
    if (u64* v = tile_class_find(m, key, klass))
        return v;
    if (!make_room(m))
        return nullptr;
    u32 at = slot_of(key, klass, m->capacity);
    while (m->entries[at].key != KEY_EMPTY && m->entries[at].key != KEY_REMOVED)
        at = (at + 1) & (m->capacity - 1);
    if (m->entries[at].key == KEY_EMPTY)
        m->used++;
    m->entries[at] = {key, klass, 0};
    m->live++;
    return &m->entries[at].value;
}

void tile_class_erase(TileClassMap* m, u64 key, u64 klass) {
    u64* v = tile_class_find(m, key, klass);
    if (!v)
        return;
    TileClassEntry* e = (TileClassEntry*)((u8*)v - offsetof(TileClassEntry, value));
    e->key = KEY_REMOVED;
    m->live--;
}

void tile_class_map_free(TileClassMap* m) {
    free(m->entries);
    memset(m, 0, sizeof(*m));
}

// --- holders -----------------------------------------------------------------------------------------
//
// (key, class) counts the textures of the class holding the tile; (key, 0) counts all of them.

bool tile_holder_add(TileClassMap* m, u64 key, u64 klass) {
    if (!tile_class_get(m, key, 0))
        return false;
    u64* count = tile_class_get(m, key, klass);
    u64* total = tile_class_find(m, key, 0); // after: making room for `count` may have moved it
    if (!count) {
        if (!*total)
            tile_class_erase(m, key, 0);
        return false;
    }
    ++*total;
    ++*count;
    return true;
}

void tile_holder_remove(TileClassMap* m, u64 key, u64 klass) {
    u64* count = tile_class_find(m, key, klass);
    if (!count) // its hold wasn't counted (out of memory then)
        return;
    if (--*count == 0)
        tile_class_erase(m, key, klass);
    u64* total = tile_class_find(m, key, 0);
    if (total && --*total == 0)
        tile_class_erase(m, key, 0);
}

bool tile_held_by_other(const TileClassMap* m, u64 key, u64 klass) {
    const u64* total = tile_class_find(m, key, 0);
    if (!total)
        return false;
    const u64* count = tile_class_find(m, key, klass);
    return *total > (count ? *count : 0);
}

// --- owners ------------------------------------------------------------------------------------------
//
// (key, 0) holds the class.

void tile_owner_set(TileClassMap* m, u64 key, u64 klass) {
    if (u64* owner = tile_class_get(m, key, 0))
        *owner = klass;
    // (out of memory: the tile's owner stays unknown, as for one fresh from the pool)
}

u64 tile_owner(const TileClassMap* m, u64 key) {
    const u64* owner = tile_class_find(m, key, 0);
    return owner ? *owner : 0;
}

void tile_owner_clear(TileClassMap* m, u64 key) {
    tile_class_erase(m, key, 0);
}

bool tile_owned_by_other(const TileClassMap* m, const u64* keys, u32 count, u64 klass) {
    for (u32 i = 0; i < count; i++) {
        u64 owner = tile_owner(m, keys[i]);
        if (owner && owner != klass)
            return true;
    }
    return false;
}
