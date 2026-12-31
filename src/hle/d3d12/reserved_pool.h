#pragma once

// Bounded, GPU-idle-gated recycle pool for retired, unmapped reserved textures.
//
// Desktop CreateReservedResource2 allocates only GPU virtual address space (no physical memory) but
// costs ~200 us per call in WDDM/D3D12. Texture streaming creates and destroys tens of thousands
// of reserved textures across ~100-200 unique desktop shapes. Recycling retired unmapped reserved
// resources once all GPU work (including tile unmapping) has completed avoids repeated
// CreateReservedResource2 calls with zero VRAM cost.
//
// Ownership is proven by the caller, never by COM refcounts: an entry enters pending only after its
// ConsoleResource died (so no live ViewRecord/descriptor holds it), its sync entry is gone, its
// tiles are unmapped (or were never mapped), and no pending unmap or compaction batch names it
// (texture_sync.cpp). The GpuRetirePoint taken at handoff then gates promotion: every emulator
// list referencing the texture was numbered under g_sync.lock before removal, so the point covers
// it, and the point also covers the tile-queue submission that counted the unmaps. Promotion never
// depends on AddRef/Release counts.
//
// Pending points are not assumed monotonic across entries (concurrent handoffs capture in any
// order), so drain scans a bounded snapshot and promotes every reached entry without FIFO
// convoying behind an unreached one; entries whose point stays unreached past
// RESERVED_POOL_MAX_DEFER_MS are ejected to gpu_retire instead (aged fallback: no starvation, and
// death is always safe). Pending slots are a free-listed fixed array: snapshot/take by generation,
// no memmoves, no allocation. A shape miss reserves part of its next drain for that shape so
// a distant, already reusable entry can satisfy it without a new driver allocation. The rest
// of the drain still serves aged entries and the rotating scan.
//
// Pure data structure: the caller owns the pool lock and passes lock/point callbacks so that no
// GPU or COM call ever runs under the pool lock (drain snapshots under the lock, queries points
// unlocked, applies decisions under the lock). Evicted ready entries are proven complete and go
// to gpu_release_completed; ejected pending entries go through normal GPU retirement.

#include <d3d12.h>
#include <intrin.h>
#include <string.h>

#include "common/types.h"
#include "gpu/gpu.h"

#define RESERVED_POOL_READY_CAP     4096u
#define RESERVED_POOL_PER_KEY_CAP   512u
#define RESERVED_POOL_BUCKETS       8192u
#define RESERVED_POOL_PENDING_CAP   2048u
#define RESERVED_POOL_MAX_DEFER_MS  5000ull
#define RESERVED_POOL_NONE          0xFFFFu
#define RESERVED_POOL_DRAIN_MAX     128u
#define RESERVED_POOL_PENDING_WORDS ((RESERVED_POOL_PENDING_CAP + 63u) / 64u)

static_assert(RESERVED_POOL_PER_KEY_CAP >= 2u && RESERVED_POOL_PER_KEY_CAP <= RESERVED_POOL_READY_CAP,
              "reserved pool per-key cap must be in [2, READY_CAP]");
static_assert((RESERVED_POOL_BUCKETS & (RESERVED_POOL_BUCKETS - 1u)) == 0u,
              "reserved pool bucket count must be a power of two");
static_assert((RESERVED_POOL_PENDING_CAP & 63u) == 0u &&
                  (RESERVED_POOL_PENDING_CAP & (RESERVED_POOL_PENDING_CAP - 1u)) == 0u,
              "reserved pool pending capacity must be a power of two and a multiple of 64");
static_assert(RESERVED_POOL_READY_CAP < RESERVED_POOL_NONE && RESERVED_POOL_PENDING_CAP < RESERVED_POOL_NONE,
              "reserved pool capacities must fit below RESERVED_POOL_NONE");

struct ReservedTextureKey {
    u64 width;
    u32 height;
    u32 dimension;
    u32 format;
    u32 flags;
    u16 depth_or_array;
    u16 mip_levels;
};

inline u16 reserved_texture_full_mips(u32 dimension, u64 width, u32 height, u16 depth_or_array) {
    u64 largest = width > height ? width : height;
    if (dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && depth_or_array > largest)
        largest = depth_or_array;
    u16 levels = 1;
    while (largest > 1) {
        largest >>= 1;
        levels++;
    }
    return levels;
}

inline bool reserved_texture_key_equal(const ReservedTextureKey& a, const ReservedTextureKey& b) {
    return a.width == b.width && a.height == b.height && a.dimension == b.dimension && a.format == b.format &&
           a.flags == b.flags && a.depth_or_array == b.depth_or_array && a.mip_levels == b.mip_levels;
}

inline u32 reserved_texture_key_hash(const ReservedTextureKey& k) {
    u64 h = 0x9E3779B97F4A7C15ull;
    auto mix = [&](u64 v) {
        h ^= v;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    };
    mix(k.width);
    mix(((u64)k.dimension << 32) | k.height);
    mix(((u64)k.format << 32) | k.flags);
    mix(((u64)k.depth_or_array << 16) | k.mip_levels);
    return (u32)(h ^ (h >> 32));
}

inline bool reserved_texture_key_from_desc1(const D3D12_RESOURCE_DESC1& d, ReservedTextureKey* out) {
    if (d.SampleDesc.Count != 1 || d.SampleDesc.Quality != 0)
        return false;
    if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
        d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D)
        return false;
    if (d.SamplerFeedbackMipRegion.Width || d.SamplerFeedbackMipRegion.Height ||
        d.SamplerFeedbackMipRegion.Depth)
        return false;
    if (!d.Width || !d.Height || !d.DepthOrArraySize)
        return false;
    out->width = d.Width;
    out->height = d.Height;
    out->dimension = (u32)d.Dimension;
    out->format = (u32)d.Format;
    out->flags = (u32)d.Flags;
    out->depth_or_array = d.DepthOrArraySize;
    out->mip_levels =
        d.MipLevels ? d.MipLevels : reserved_texture_full_mips((u32)d.Dimension, d.Width, d.Height, d.DepthOrArraySize);
    return true;
}

inline bool reserved_texture_key_from_desc(const D3D12_RESOURCE_DESC& d, ReservedTextureKey* out) {
    if (d.SampleDesc.Count != 1 || d.SampleDesc.Quality != 0)
        return false;
    if (d.Layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE)
        return false;
    if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
        d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D)
        return false;
    if (!d.Width || !d.Height || !d.DepthOrArraySize)
        return false;
    out->width = d.Width;
    out->height = d.Height;
    out->dimension = (u32)d.Dimension;
    out->format = (u32)d.Format;
    out->flags = (u32)d.Flags;
    out->depth_or_array = d.DepthOrArraySize;
    out->mip_levels =
        d.MipLevels ? d.MipLevels : reserved_texture_full_mips((u32)d.Dimension, d.Width, d.Height, d.DepthOrArraySize);
    return true;
}

struct ReservedTexturePool {
    struct KeySlot {
        ReservedTextureKey key;
        u32 hash;
        u16 hash_next;
        u16 head;  // LIFO head of ready slots for this shape (RESERVED_POOL_NONE when free)
        u16 tail;  // oldest ready slot for this shape (O(1) per-key eviction)
        u16 count; // number of ready slots currently held for this shape
    };
    struct ReadySlot {
        void* resource;
        u16 key_idx;    // owning KeySlot index
        u16 stack_prev; // doubly-linked within owning KeySlot
        u16 stack_next;
        u16 lru_prev; // doubly-linked global LRU
        u16 lru_next;
    };
    struct PendingSlot {
        void* resource;
        ReservedTextureKey key;
        GpuRetirePoint point;
        u64 retired_ms;
        u32 gen; // bumped on release: stale snapshots never match a reused slot
        u16 bucket_prev;
        u16 next; // next bucket member when occupied; next free slot otherwise
        bool occupied;
    };
    struct PendingBucket {
        u16 head;
        u16 tail;
    };

    ReadySlot ready[RESERVED_POOL_READY_CAP];
    KeySlot keys[RESERVED_POOL_READY_CAP];
    u16 buckets[RESERVED_POOL_BUCKETS];
    PendingSlot pending[RESERVED_POOL_PENDING_CAP];
    PendingBucket pending_buckets[RESERVED_POOL_PENDING_CAP];
    u64 pending_occupied[RESERVED_POOL_PENDING_WORDS];
    u64 pending_min_retired_ms;
    u16 free_head;
    u16 key_free_head;
    u16 lru_head;
    u16 lru_tail;
    u16 ready_count;
    u16 pending_free_head;
    u16 pending_cursor;
    u32 pending_count;
    bool initialized;

    u64 hits;
    u64 misses;
    u64 retired;
    u64 promoted;
    u64 evicted_ready;
    u64 evicted_pending;
};

inline void reserved_pool_ensure_init(ReservedTexturePool* p) {
    if (p->initialized)
        return;
    for (u32 i = 0; i < RESERVED_POOL_BUCKETS; i++)
        p->buckets[i] = RESERVED_POOL_NONE;
    for (u16 i = 0; i < RESERVED_POOL_READY_CAP; i++) {
        p->ready[i].resource = nullptr;
        p->ready[i].key_idx = RESERVED_POOL_NONE;
        p->ready[i].stack_prev = RESERVED_POOL_NONE;
        p->ready[i].stack_next = (i + 1u < RESERVED_POOL_READY_CAP) ? (u16)(i + 1u) : RESERVED_POOL_NONE;
        p->ready[i].lru_prev = RESERVED_POOL_NONE;
        p->ready[i].lru_next = RESERVED_POOL_NONE;

        p->keys[i].hash = 0;
        p->keys[i].hash_next = (i + 1u < RESERVED_POOL_READY_CAP) ? (u16)(i + 1u) : RESERVED_POOL_NONE;
        p->keys[i].head = RESERVED_POOL_NONE;
        p->keys[i].tail = RESERVED_POOL_NONE;
        p->keys[i].count = 0;
    }
    p->free_head = 0;
    p->key_free_head = 0;
    p->lru_head = RESERVED_POOL_NONE;
    p->lru_tail = RESERVED_POOL_NONE;
    p->ready_count = 0;
    for (u16 i = 0; i < RESERVED_POOL_PENDING_CAP; i++) {
        p->pending[i].resource = nullptr;
        p->pending[i].gen = 0;
        p->pending[i].occupied = false;
        p->pending[i].next = (i + 1u < RESERVED_POOL_PENDING_CAP) ? (u16)(i + 1u) : RESERVED_POOL_NONE;
        p->pending_buckets[i] = {RESERVED_POOL_NONE, RESERVED_POOL_NONE};
    }
    memset(p->pending_occupied, 0, sizeof(p->pending_occupied));
    p->pending_min_retired_ms = ~0ull;
    p->pending_free_head = 0;
    p->pending_cursor = 0;
    p->pending_count = 0;
    p->initialized = true;
}

inline void reserved_pool_unlink_lru(ReservedTexturePool* p, u16 idx) {
    ReservedTexturePool::ReadySlot& s = p->ready[idx];
    if (s.lru_prev != RESERVED_POOL_NONE)
        p->ready[s.lru_prev].lru_next = s.lru_next;
    else
        p->lru_head = s.lru_next;
    if (s.lru_next != RESERVED_POOL_NONE)
        p->ready[s.lru_next].lru_prev = s.lru_prev;
    else
        p->lru_tail = s.lru_prev;
    s.lru_prev = RESERVED_POOL_NONE;
    s.lru_next = RESERVED_POOL_NONE;
}

inline void reserved_pool_link_lru_head(ReservedTexturePool* p, u16 idx) {
    ReservedTexturePool::ReadySlot& s = p->ready[idx];
    s.lru_prev = RESERVED_POOL_NONE;
    s.lru_next = p->lru_head;
    if (p->lru_head != RESERVED_POOL_NONE)
        p->ready[p->lru_head].lru_prev = idx;
    else
        p->lru_tail = idx;
    p->lru_head = idx;
}

inline u16 reserved_pool_find_key(const ReservedTexturePool* p, const ReservedTextureKey& key, u32 hash) {
    u32 b = hash & (RESERVED_POOL_BUCKETS - 1u);
    for (u16 kidx = p->buckets[b]; kidx != RESERVED_POOL_NONE; kidx = p->keys[kidx].hash_next) {
        const ReservedTexturePool::KeySlot& k = p->keys[kidx];
        if (k.hash == hash && reserved_texture_key_equal(k.key, key))
            return kidx;
    }
    return RESERVED_POOL_NONE;
}

inline u16 reserved_pool_key_count(const ReservedTexturePool* p, const ReservedTextureKey& key) {
    if (!p->initialized || !p->ready_count)
        return 0;
    u32 hash = reserved_texture_key_hash(key);
    u16 kidx = reserved_pool_find_key(p, key, hash);
    return kidx != RESERVED_POOL_NONE ? p->keys[kidx].count : 0u;
}

inline void reserved_pool_unlink_key_bucket(ReservedTexturePool* p, u16 kidx) {
    u32 b = p->keys[kidx].hash & (RESERVED_POOL_BUCKETS - 1u);
    u16* link = &p->buckets[b];
    while (*link != RESERVED_POOL_NONE && *link != kidx)
        link = &p->keys[*link].hash_next;
    if (*link == kidx)
        *link = p->keys[kidx].hash_next;
    p->keys[kidx].hash_next = RESERVED_POOL_NONE;
}

inline void* reserved_pool_remove_ready_slot(ReservedTexturePool* p, u16 idx) {
    ReservedTexturePool::ReadySlot& s = p->ready[idx];
    void* resource = s.resource;
    u16 kidx = s.key_idx;
    reserved_pool_unlink_lru(p, idx);

    ReservedTexturePool::KeySlot& k = p->keys[kidx];
    if (s.stack_prev != RESERVED_POOL_NONE)
        p->ready[s.stack_prev].stack_next = s.stack_next;
    else
        k.head = s.stack_next;
    if (s.stack_next != RESERVED_POOL_NONE)
        p->ready[s.stack_next].stack_prev = s.stack_prev;
    else
        k.tail = s.stack_prev;
    k.count--;
    if (k.count == 0) {
        reserved_pool_unlink_key_bucket(p, kidx);
        k.head = RESERVED_POOL_NONE;
        k.tail = RESERVED_POOL_NONE;
        k.hash_next = p->key_free_head;
        p->key_free_head = kidx;
    }

    s.resource = nullptr;
    s.key_idx = RESERVED_POOL_NONE;
    s.stack_prev = RESERVED_POOL_NONE;
    s.stack_next = p->free_head;
    p->free_head = idx;
    p->ready_count--;
    return resource;
}

inline void* reserved_pool_pop_ready(ReservedTexturePool* p, const ReservedTextureKey& key,
                                     bool count_miss = true) {
    reserved_pool_ensure_init(p);
    if (!p->ready_count) {
        if (count_miss)
            p->misses++;
        return nullptr;
    }
    u32 hash = reserved_texture_key_hash(key);
    u16 kidx = reserved_pool_find_key(p, key, hash);
    if (kidx == RESERVED_POOL_NONE) {
        if (count_miss)
            p->misses++;
        return nullptr;
    }
    void* resource = reserved_pool_remove_ready_slot(p, p->keys[kidx].head);
    p->hits++;
    return resource;
}

inline void reserved_pool_insert_ready(ReservedTexturePool* p, void* resource, const ReservedTextureKey& key,
                                       void** out_evicted_release) {
    reserved_pool_ensure_init(p);
    *out_evicted_release = nullptr;
    u32 hash = reserved_texture_key_hash(key);
    u16 kidx = reserved_pool_find_key(p, key, hash);
    if (kidx != RESERVED_POOL_NONE && p->keys[kidx].count >= RESERVED_POOL_PER_KEY_CAP) {
        *out_evicted_release = reserved_pool_remove_ready_slot(p, p->keys[kidx].tail);
        p->evicted_ready++;
    } else if (p->free_head == RESERVED_POOL_NONE) {
        u16 ev_idx = p->lru_tail;
        u16 ev_kidx = p->ready[ev_idx].key_idx;
        *out_evicted_release = reserved_pool_remove_ready_slot(p, ev_idx);
        p->evicted_ready++;
        if (ev_kidx == kidx && p->keys[ev_kidx].count == 0)
            kidx = RESERVED_POOL_NONE;
    }
    if (kidx == RESERVED_POOL_NONE) {
        kidx = p->key_free_head;
        p->key_free_head = p->keys[kidx].hash_next;
        u32 b = hash & (RESERVED_POOL_BUCKETS - 1u);
        ReservedTexturePool::KeySlot& k = p->keys[kidx];
        k.key = key;
        k.hash = hash;
        k.head = RESERVED_POOL_NONE;
        k.tail = RESERVED_POOL_NONE;
        k.count = 0;
        k.hash_next = p->buckets[b];
        p->buckets[b] = kidx;
    }

    u16 idx = p->free_head;
    p->free_head = p->ready[idx].stack_next;
    ReservedTexturePool::KeySlot& k = p->keys[kidx];
    ReservedTexturePool::ReadySlot& s = p->ready[idx];
    s.resource = resource;
    s.key_idx = kidx;
    s.stack_prev = RESERVED_POOL_NONE;
    s.stack_next = k.head;
    if (k.head != RESERVED_POOL_NONE)
        p->ready[k.head].stack_prev = idx;
    else
        k.tail = idx;
    k.head = idx;
    k.count++;
    reserved_pool_link_lru_head(p, idx);
    p->ready_count++;
}

// --- pending: fixed slots + free list, generation-stamped snapshots -------------------------------

inline bool reserved_pending_aged(u64 retired_ms, u64 now_ms) {
    return now_ms >= retired_ms && now_ms - retired_ms >= RESERVED_POOL_MAX_DEFER_MS;
}

inline bool reserved_retire_point_equal(const GpuRetirePoint& a, const GpuRetirePoint& b) {
    return memcmp(a.after, b.after, sizeof(a.after)) == 0 &&
           memcmp(a.generation, b.generation, sizeof(a.generation)) == 0;
}

inline ReservedTexturePool::PendingBucket& reserved_pool_pending_bucket(ReservedTexturePool* p,
                                                                        const ReservedTextureKey& key) {
    return p->pending_buckets[reserved_texture_key_hash(key) & (RESERVED_POOL_PENDING_CAP - 1u)];
}

inline void reserved_pool_release_pending_slot(ReservedTexturePool* p, u16 idx) {
    ReservedTexturePool::PendingSlot& s = p->pending[idx];
    auto& bucket = reserved_pool_pending_bucket(p, s.key);
    if (s.bucket_prev == RESERVED_POOL_NONE)
        bucket.head = s.next;
    else
        p->pending[s.bucket_prev].next = s.next;
    if (s.next == RESERVED_POOL_NONE)
        bucket.tail = s.bucket_prev;
    else
        p->pending[s.next].bucket_prev = s.bucket_prev;
    s.occupied = false;
    s.resource = nullptr;
    s.gen++;
    s.next = p->pending_free_head;
    p->pending_free_head = idx;
    p->pending_occupied[idx >> 6] &= ~(1ull << (idx & 63u));
    p->pending_count--;
    if (p->pending_count == 0)
        p->pending_min_retired_ms = ~0ull;
}

// On overflow the oldest entry (by retirement time) is evicted to *out_overflow_retire; the caller
// retires it outside the pool lock.
inline void reserved_pool_push_pending(ReservedTexturePool* p, void* resource, const ReservedTextureKey& key,
                                       const GpuRetirePoint& point, u64 now_ms, void** out_overflow_retire) {
    reserved_pool_ensure_init(p);
    *out_overflow_retire = nullptr;
    if (p->pending_free_head == RESERVED_POOL_NONE) {
        u16 oldest = RESERVED_POOL_NONE;
        u64 best = ~0ull;
        for (u16 i = 0; i < RESERVED_POOL_PENDING_CAP; i++) {
            if (p->pending[i].occupied && p->pending[i].retired_ms < best) {
                best = p->pending[i].retired_ms;
                oldest = i;
            }
        }
        *out_overflow_retire = p->pending[oldest].resource;
        reserved_pool_release_pending_slot(p, oldest);
        p->evicted_pending++;
    }
    u16 idx = p->pending_free_head;
    ReservedTexturePool::PendingSlot& s = p->pending[idx];
    p->pending_free_head = s.next;
    auto& bucket = reserved_pool_pending_bucket(p, key);
    s.bucket_prev = bucket.tail;
    s.next = RESERVED_POOL_NONE;
    if (bucket.tail == RESERVED_POOL_NONE)
        bucket.head = idx;
    else
        p->pending[bucket.tail].next = idx;
    bucket.tail = idx;
    s.resource = resource;
    s.key = key;
    s.point = point;
    s.retired_ms = now_ms;
    s.occupied = true;
    p->pending_occupied[idx >> 6] |= 1ull << (idx & 63u);
    if (now_ms < p->pending_min_retired_ms)
        p->pending_min_retired_ms = now_ms;
    p->pending_count++;
    p->retired++;
}

struct ReservedPendingCandidate {
    u16 slot;
    u32 gen;
    void* resource;
    ReservedTextureKey key;
    GpuRetirePoint point;
    u64 retired_ms;
};

inline ReservedPendingCandidate reserved_pool_pending_candidate(const ReservedTexturePool* p, u16 idx) {
    const auto& s = p->pending[idx];
    return {idx, s.gen, s.resource, s.key, s.point, s.retired_ms};
}

// Reserve up to a quarter of the snapshot for exact matches (oldest handoffs first, usually
// reached sooner). Then sample aged entries and fill from a rotating cursor. Caller holds the lock.
inline u32 reserved_pool_snapshot_pending(ReservedTexturePool* p, u64 now_ms, ReservedPendingCandidate* out,
                                          u32 cap, const ReservedTextureKey* wanted = nullptr) {
    reserved_pool_ensure_init(p);
    if (!p->pending_count || !cap)
        return 0;
    u32 n = 0;
    u64 seen[RESERVED_POOL_PENDING_WORDS] = {};
    if (wanted && p->pending_count > cap) {
        u32 probes = 0;
        for (u16 i = reserved_pool_pending_bucket(p, *wanted).head;
             i != RESERVED_POOL_NONE && n < cap / 4u && probes < cap;
             i = p->pending[i].next, probes++) {
            if (!reserved_texture_key_equal(p->pending[i].key, *wanted))
                continue;
            out[n++] = reserved_pool_pending_candidate(p, i);
            seen[i >> 6] |= 1ull << (i & 63u);
        }
    }

    if (reserved_pending_aged(p->pending_min_retired_ms, now_ms)) {
        u64 min_seen = ~0ull;
        bool completed_scan = true;
        for (u32 w = 0; w < RESERVED_POOL_PENDING_WORDS; w++) {
            u64 bits = p->pending_occupied[w];
            while (bits) {
                unsigned long bit = 0;
                _BitScanForward64(&bit, bits);
                bits &= bits - 1ull;
                u16 i = (u16)((w << 6) + bit);
                const ReservedTexturePool::PendingSlot& s = p->pending[i];
                if (s.retired_ms < min_seen)
                    min_seen = s.retired_ms;
                if (!reserved_pending_aged(s.retired_ms, now_ms) || (seen[w] & (1ull << bit)))
                    continue;
                if (n == cap) {
                    completed_scan = false;
                    break;
                }
                seen[w] |= 1ull << bit;
                out[n++] = reserved_pool_pending_candidate(p, i);
            }
            if (!completed_scan)
                break;
        }
        if (completed_scan && !reserved_pending_aged(min_seen, now_ms))
            p->pending_min_retired_ms = min_seen;
    }

    if (n < cap) {
        u32 start_slot = p->pending_cursor % RESERVED_POOL_PENDING_CAP;
        u32 start_word = start_slot >> 6;
        u32 start_bit = start_slot & 63u;
        u32 total_slices = RESERVED_POOL_PENDING_WORDS + (start_bit ? 1u : 0u);
        u16 last_slot = 0;
        bool have_last = false;
        for (u32 step = 0; step < total_slices && n < cap; step++) {
            u32 w = (start_word + step) % RESERVED_POOL_PENDING_WORDS;
            u64 mask = ~0ull;
            if (step == 0 && start_bit)
                mask = ~0ull << start_bit;
            else if (step == RESERVED_POOL_PENDING_WORDS)
                mask = (1ull << start_bit) - 1ull;
            u64 bits = p->pending_occupied[w] & ~seen[w] & mask;
            while (bits && n < cap) {
                unsigned long bit = 0;
                _BitScanForward64(&bit, bits);
                bits &= bits - 1ull;
                u16 i = (u16)((w << 6) + bit);
                out[n++] = reserved_pool_pending_candidate(p, i);
                last_slot = i;
                have_last = true;
            }
        }
        if (have_last)
            p->pending_cursor = (u16)((last_slot + 1u) % RESERVED_POOL_PENDING_CAP);
    }
    return n;
}

// Releases the candidate's slot iff it still holds the same entry. Caller holds the pool lock.
inline bool reserved_pool_take_pending(ReservedTexturePool* p, const ReservedPendingCandidate& cand) {
    const ReservedTexturePool::PendingSlot& s = p->pending[cand.slot];
    if (!s.occupied || s.gen != cand.gen || s.resource != cand.resource)
        return false;
    reserved_pool_release_pending_slot(p, cand.slot);
    return true;
}

typedef void (*ReservedPoolLockFn)(void* ctx, bool acquire);
typedef bool (*ReservedPoolPointFn)(const GpuRetirePoint& point, void* ctx);

struct ReservedPoolRequest {
    const ReservedTextureKey& key;
    void* resource;
};

// One drain round: snapshot under the lock, query retire points unlocked, then promote reached
// entries to ready (LRU or per-key evictions to out_release, proven complete) and eject aged
// unreached ones to out_retire. Output capacities must each be >= RESERVED_POOL_DRAIN_MAX; a
// candidate whose output list is full is left pending for the next round. A reached candidate for
// `request` can transfer directly to the requester without consuming a ready slot. Returns entries acted on.
inline u32 reserved_pool_drain_pending(ReservedTexturePool* p, u64 now_ms, ReservedPoolLockFn lock_fn,
                                       ReservedPoolPointFn point_fn, void* ctx, void** out_release,
                                       u32* out_release_n, u32 release_cap, void** out_retire, u32* out_retire_n,
                                       u32 retire_cap, ReservedPoolRequest* request = nullptr) {
    ReservedPendingCandidate cands[RESERVED_POOL_DRAIN_MAX];
    bool reached[RESERVED_POOL_DRAIN_MAX];
    lock_fn(ctx, true);
    u32 n = reserved_pool_snapshot_pending(p, now_ms, cands, RESERVED_POOL_DRAIN_MAX,
                                          request ? &request->key : nullptr);
    lock_fn(ctx, false);
    for (u32 i = 0; i < n; i++) {
        if (i > 0 && reserved_retire_point_equal(cands[i].point, cands[i - 1].point))
            reached[i] = reached[i - 1];
        else
            reached[i] = point_fn(cands[i].point, ctx);
    }
    u32 acted = 0;
    lock_fn(ctx, true);
    for (u32 i = 0; i < n; i++) {
        bool aged = reserved_pending_aged(cands[i].retired_ms, now_ms);
        if (!reached[i] && !aged)
            continue;
        if (reached[i] && request && !request->resource &&
            reserved_texture_key_equal(cands[i].key, request->key)) {
            if (reserved_pool_take_pending(p, cands[i])) {
                request->resource = cands[i].resource;
                p->hits++;
                acted++;
            }
            continue;
        }
        // Never strand a taken slot: decide with capacities checked before taking.
        if (reached[i] && *out_release_n >= release_cap &&
            (p->ready_count == RESERVED_POOL_READY_CAP ||
             reserved_pool_key_count(p, cands[i].key) >= RESERVED_POOL_PER_KEY_CAP))
            continue; // promotion would evict, and there is nowhere to put the eviction yet
        if (!reached[i] && *out_retire_n >= retire_cap)
            continue;
        if (!reserved_pool_take_pending(p, cands[i]))
            continue; // evicted concurrently: its evictor owns the disposal
        acted++;
        if (reached[i]) {
            void* evicted = nullptr;
            reserved_pool_insert_ready(p, cands[i].resource, cands[i].key, &evicted);
            p->promoted++;
            if (evicted)
                out_release[(*out_release_n)++] = evicted;
        } else {
            out_retire[(*out_retire_n)++] = cands[i].resource;
        }
    }
    lock_fn(ctx, false);
    return acted;
}
