// Bounded recycle pool for idle, unmapped placed-view reserved textures (D3D12_BARRIER_LAYOUT_COMMON,
// 64KB_UNDEFINED_SWIZZLE). Pure header with callback-driven readiness checks so unit tests can exercise both
// pool invariants and live D3D12 debug-layer reuse without linking gpu.cpp.

#pragma once

#include <string.h>
#include <windows.h>
#include <d3d12.h>

#include "common/types.h"
#include "gpu/gpu.h"

#define RESERVED_POOL_CAPACITY 2048u
#define RESERVED_POOL_BUCKETS  1024u
#define RESERVED_POOL_IDLE_MS  30000ull
#define RESERVED_POOL_NONE     0xFFFFu

struct ReservedTexKey {
    u64 width;
    u32 height;
    u32 dimension; // D3D12_RESOURCE_DIMENSION
    u32 format;    // DXGI_FORMAT
    u32 flags;     // D3D12_RESOURCE_FLAGS
    u16 depth_or_array;
    u16 mip_levels;
};

inline ReservedTexKey reserved_tex_key_from_desc(const D3D12_RESOURCE_DESC1& d) {
    ReservedTexKey k;
    memset(&k, 0, sizeof(k));
    k.width = d.Width;
    k.height = d.Height;
    k.dimension = (u32)d.Dimension;
    k.format = (u32)d.Format;
    k.flags = (u32)d.Flags;
    k.depth_or_array = d.DepthOrArraySize;
    k.mip_levels = d.MipLevels;
    return k;
}

inline bool reserved_tex_key_equal(const ReservedTexKey& a, const ReservedTexKey& b) {
    return a.width == b.width && a.height == b.height && a.dimension == b.dimension && a.format == b.format &&
           a.flags == b.flags && a.depth_or_array == b.depth_or_array && a.mip_levels == b.mip_levels;
}

inline u32 reserved_tex_key_hash(const ReservedTexKey& k) {
    u64 h = k.width ^ ((u64)k.height << 32);
    h ^= ((u64)k.format << 16) ^ ((u64)k.dimension << 48) ^ (u64)k.flags;
    h ^= ((u64)k.depth_or_array << 40) ^ ((u64)k.mip_levels << 24);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return (u32)h;
}

struct ReservedTexEntry {
    ReservedTexKey key;
    ID3D12Resource* texture;
    GpuRetirePoint point;
    u64 seq;
    u64 parked_ms;
    u16 next;
    bool used;
    bool ready;
};

struct ReservedTexPool {
    u16 buckets[RESERVED_POOL_BUCKETS];
    u16 free_head;
    u32 count;
    u64 seq;
    bool initialized;
    ReservedTexEntry entries[RESERVED_POOL_CAPACITY];
};

inline void reserved_pool_init(ReservedTexPool* p) {
    for (u32 i = 0; i < RESERVED_POOL_BUCKETS; i++)
        p->buckets[i] = RESERVED_POOL_NONE;
    for (u32 i = 0; i < RESERVED_POOL_CAPACITY; i++) {
        p->entries[i].texture = nullptr;
        p->entries[i].used = false;
        p->entries[i].ready = false;
        p->entries[i].next = (u16)(i + 1 < RESERVED_POOL_CAPACITY ? i + 1 : RESERVED_POOL_NONE);
    }
    p->free_head = 0;
    p->count = 0;
    p->seq = 0;
    p->initialized = true;
}

inline void reserved_pool_unlink(ReservedTexPool* p, u32 bucket, u16 target) {
    u16* link = &p->buckets[bucket];
    while (*link != RESERVED_POOL_NONE) {
        u16 cur = *link;
        if (cur == target) {
            *link = p->entries[cur].next;
            return;
        }
        link = &p->entries[cur].next;
    }
}

template <typename ReadyFn>
inline ID3D12Resource* reserved_pool_take(ReservedTexPool* p, const ReservedTexKey& key, ReadyFn is_ready) {
    if (!p->initialized)
        reserved_pool_init(p);
    if (!p->count)
        return nullptr;
    u32 b = reserved_tex_key_hash(key) & (RESERVED_POOL_BUCKETS - 1);
    u16* link = &p->buckets[b];
    while (*link != RESERVED_POOL_NONE) {
        u16 idx = *link;
        ReservedTexEntry& e = p->entries[idx];
        if (reserved_tex_key_equal(e.key, key)) {
            if (!e.ready && is_ready(e.point))
                e.ready = true;
            if (e.ready) {
                ID3D12Resource* tex = e.texture;
                *link = e.next;
                e.texture = nullptr;
                e.used = false;
                e.ready = false;
                e.next = p->free_head;
                p->free_head = idx;
                p->count--;
                return tex;
            }
        }
        link = &e.next;
    }
    return nullptr;
}

template <typename ReadyFn>
inline bool reserved_pool_put(ReservedTexPool* p, const ReservedTexKey& key, ID3D12Resource* texture,
                              const GpuRetirePoint& point, u64 now_ms, ReadyFn is_ready,
                              ID3D12Resource** evicted_out) {
    if (evicted_out)
        *evicted_out = nullptr;
    if (!texture)
        return false;
    if (!p->initialized)
        reserved_pool_init(p);
    if (p->count == RESERVED_POOL_CAPACITY) {
        u16 oldest = RESERVED_POOL_NONE;
        u64 oldest_seq = UINT64_MAX;
        for (u32 i = 0; i < RESERVED_POOL_CAPACITY; i++) {
            ReservedTexEntry& e = p->entries[i];
            if (!e.used)
                continue;
            if (!e.ready && is_ready(e.point))
                e.ready = true;
            if (e.ready && e.seq < oldest_seq) {
                oldest_seq = e.seq;
                oldest = (u16)i;
            }
        }
        if (oldest == RESERVED_POOL_NONE)
            return false;
        ReservedTexEntry& victim = p->entries[oldest];
        u32 vb = reserved_tex_key_hash(victim.key) & (RESERVED_POOL_BUCKETS - 1);
        reserved_pool_unlink(p, vb, oldest);
        if (evicted_out)
            *evicted_out = victim.texture;
        victim.texture = nullptr;
        victim.used = false;
        victim.ready = false;
        victim.next = p->free_head;
        p->free_head = oldest;
        p->count--;
    }
    u16 idx = p->free_head;
    if (idx == RESERVED_POOL_NONE)
        return false;
    ReservedTexEntry& e = p->entries[idx];
    p->free_head = e.next;
    e.key = key;
    e.texture = texture;
    e.point = point;
    e.seq = ++p->seq;
    e.parked_ms = now_ms;
    e.next = RESERVED_POOL_NONE;
    e.used = true;
    e.ready = false;
    // Append at tail so older (more likely ready) entries stay at the head of each bucket chain.
    u32 b = reserved_tex_key_hash(key) & (RESERVED_POOL_BUCKETS - 1);
    u16* link = &p->buckets[b];
    while (*link != RESERVED_POOL_NONE)
        link = &p->entries[*link].next;
    *link = idx;
    p->count++;
    return true;
}

template <typename ReadyFn>
inline u32 reserved_pool_trim(ReservedTexPool* p, u64 now_ms, u64 max_age_ms, ReadyFn is_ready,
                              ID3D12Resource** out, u32 cap) {
    if (!p->initialized || !p->count || !cap)
        return 0;
    u32 n = 0;
    for (u32 b = 0; b < RESERVED_POOL_BUCKETS && n < cap; b++) {
        u16* link = &p->buckets[b];
        while (*link != RESERVED_POOL_NONE && n < cap) {
            u16 idx = *link;
            ReservedTexEntry& e = p->entries[idx];
            if (now_ms >= e.parked_ms && (now_ms - e.parked_ms) >= max_age_ms) {
                if (!e.ready && is_ready(e.point))
                    e.ready = true;
                if (e.ready) {
                    out[n++] = e.texture;
                    *link = e.next;
                    e.texture = nullptr;
                    e.used = false;
                    e.ready = false;
                    e.next = p->free_head;
                    p->free_head = idx;
                    p->count--;
                    continue;
                }
            }
            link = &e.next;
        }
    }
    return n;
}

inline u32 reserved_pool_clear(ReservedTexPool* p, ID3D12Resource** out, u32 cap) {
    if (!p->initialized || !p->count || !cap)
        return 0;
    u32 n = 0;
    for (u32 b = 0; b < RESERVED_POOL_BUCKETS && n < cap; b++) {
        while (p->buckets[b] != RESERVED_POOL_NONE && n < cap) {
            u16 idx = p->buckets[b];
            ReservedTexEntry& e = p->entries[idx];
            p->buckets[b] = e.next;
            out[n++] = e.texture;
            e.texture = nullptr;
            e.used = false;
            e.ready = false;
            e.next = p->free_head;
            p->free_head = idx;
            p->count--;
        }
    }
    return n;
}
