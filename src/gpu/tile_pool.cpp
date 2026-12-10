#include "gpu/tile_pool.h"

#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "core/memory.h"

#define MAX_TILE_HEAPS GPU_TILE_MAX_HEAPS
#define HEAP_WORDS     (GPU_TILE_HEAP_TILES / 64)
// Empty heaps kept per class beyond those in use, so textures streaming in and out don't create and
// release heaps all the time.
#define SPARE_HEAPS_PER_CLASS 1

struct TileHeap {
    ID3D12Heap* heap; // nullptr: an empty slot
    u32 serial;       // of the heap, counting every heap made
    u32 free;
    u8 kind;       // GpuTileClass
    bool viewed;   // a pool view maps it (gpu_tile_heap_view); pinned heaps only
    bool retiring; // empty and released once no view maps it; no tiles are handed out from it
    u64 taken[HEAP_WORDS]; // a bit per tile: handed out, or freed and not reclaimed yet
};

// Tiles freed together: reusable once the GPU reached `point`.
struct FreedBatch {
    GpuRetirePoint point;
    u32 count; // the next `count` tiles of g_pool.freed
};

static struct {
    SRWLOCK lock;
    TileHeap heaps[MAX_TILE_HEAPS];
    u32 heap_count;
    u32 taken;          // tiles taken in all heaps
    u32 tex_taken;      // tiles taken in GPU_TILE_TEXTURE heaps
    u32 tex_heaps;      // live GPU_TILE_TEXTURE heaps
    u32 heaps_released; // total empty heaps released back to D3D12
    // Freed tiles in order: the sealed batches' first, then those freed since the last seal.
    u32* freed;
    u32 freed_count;
    u32 freed_capacity;
    FreedBatch* batches;
    u32 batch_count;
    u32 batch_capacity;
    u32 sealed; // tiles of g_pool.freed in batches
    u32 serial; // heaps made so far
} g_pool = {SRWLOCK_INIT};

static void release_tile_locked(u32 tile) {
    TileHeap& h = g_pool.heaps[tile / GPU_TILE_HEAP_TILES];
    u32 i = gpu_tile_offset(tile);
    h.taken[i / 64] &= ~(1ull << (i % 64));
    h.free++;
    g_pool.taken--;
    if (h.kind == GPU_TILE_TEXTURE)
        g_pool.tex_taken--;
}

// The tiles freed since the last seal form a batch, reusable once the GPU finished what was submitted
// until now (later than when they were freed, so never too early).
static void seal_locked() {
    u32 open = g_pool.freed_count - g_pool.sealed;
    if (!open)
        return;
    if (g_pool.batch_count == g_pool.batch_capacity) {
        u32 capacity = g_pool.batch_capacity ? g_pool.batch_capacity * 2 : 64;
        FreedBatch* grown = (FreedBatch*)realloc(g_pool.batches, capacity * sizeof(FreedBatch));
        if (!grown)
            return; // they stay open: sealed with a later batch
        g_pool.batches = grown;
        g_pool.batch_capacity = capacity;
    }
    FreedBatch& b = g_pool.batches[g_pool.batch_count++];
    gpu_retire_point(&b.point);
    b.count = open;
    g_pool.sealed += open;
}

// Every tile of the heap is free and nothing maps any (tiles are unmapped before they are freed).
static void release_heap_locked(TileHeap& h) {
    gpu_retire(h.heap);
    h.heap = nullptr;
    h.retiring = false;
    if (h.kind == GPU_TILE_TEXTURE)
        g_pool.tex_heaps--;
    g_pool.heap_count--;
    g_pool.heaps_released++;
}

// Takes back the tiles of batches the GPU is done with (oldest first), and releases (or retires) empty
// heaps beyond the per-class spares.
static void reclaim_locked() {
    u32 batches = 0, tiles = 0;
    while (batches < g_pool.batch_count && gpu_retire_point_reached(g_pool.batches[batches].point))
        tiles += g_pool.batches[batches++].count;
    if (!batches)
        return;
    for (u32 i = 0; i < tiles; i++)
        release_tile_locked(g_pool.freed[i]);
    memmove(g_pool.freed, g_pool.freed + tiles, (g_pool.freed_count - tiles) * sizeof(u32));
    g_pool.freed_count -= tiles;
    g_pool.sealed -= tiles;
    memmove(g_pool.batches, g_pool.batches + batches, (g_pool.batch_count - batches) * sizeof(FreedBatch));
    g_pool.batch_count -= batches;

    // Pinned heaps pack 0..up (keep the lowest empty spare, release higher ones).
    u32 empty_pinned = 0;
    for (u32 i = 0; i < MAX_TILE_HEAPS; i++) {
        TileHeap& h = g_pool.heaps[i];
        if (!h.heap || h.retiring || h.kind != GPU_TILE_PINNED || h.free != GPU_TILE_HEAP_TILES ||
            ++empty_pinned <= SPARE_HEAPS_PER_CLASS)
            continue;
        if (h.viewed)
            h.retiring = true; // released once the view unmapped it
        else
            release_heap_locked(h);
    }
    // Texture heaps pack 255..down (keep the highest empty spare, release lower tail heaps immediately).
    u32 empty_tex = 0;
    for (u32 i = MAX_TILE_HEAPS; i-- > 0;) {
        TileHeap& h = g_pool.heaps[i];
        if (!h.heap || h.retiring || h.kind != GPU_TILE_TEXTURE || h.free != GPU_TILE_HEAP_TILES ||
            ++empty_tex <= SPARE_HEAPS_PER_CLASS)
            continue;
        if (h.viewed)
            h.retiring = true;
        else
            release_heap_locked(h);
    }
}

// Tile heaps charge the local VRAM budget byte for byte, alongside whole textures and driver
// allocations the pool does not control. Past the budget the driver pages thrash and the device is
// removed mid-transition, so heap creation stops at a share of the budget (SLUDGE_TILE_CAP_MB
// overrides, MiB): allocators degrade to zero-filled tiles (their callers handle that) and retry as
// title unmaps free heaps. 62% leaves the rest for whole textures, rings and driver residency.
static volatile LONG64 g_tile_cap_bytes = 0;

static u64 tile_cap_bytes() {
    LONG64 cur = *(const volatile LONG64*)&g_tile_cap_bytes;
    if (cur)
        return (u64)cur;
    LONG64 computed = INT64_MAX;
    if (const char* env = getenv("SLUDGE_TILE_CAP_MB")) {
        u64 mb = strtoull(env, nullptr, 10);
        if (mb)
            computed = (LONG64)(mb << 20);
    } else {
        GpuVideoMemory vm = {};
        if (gpu_video_memory(&vm) && vm.local_budget)
            computed = (LONG64)(vm.local_budget * 62 / 100);
    }
    LONG64 prev = InterlockedCompareExchange64(&g_tile_cap_bytes, computed, 0);
    return (u64)(prev ? prev : computed);
}

static bool create_heap_locked(u32 slot, GpuTileClass kind) {
    if ((u64)(g_pool.heap_count + 1) * GPU_TILE_HEAP_TILES * GPU_TILE_SIZE > tile_cap_bytes()) {
        static volatile long logged = 0;
        if (log_once_flag(&logged))
            LOG_W("gpu",
                  "texture tile heaps capped at %llu MiB of VRAM; textures past it read zero until "
                  "room frees up",
                  (unsigned long long)(tile_cap_bytes() >> 20));
        return false;
    }
    // Video memory counts towards the system's commit too: without room for it, tiles go without.
    if (!mem_commit_available(GPU_TILE_HEAP_TILES * GPU_TILE_SIZE)) {
        static volatile long logged = 0;
        if (log_once_flag(&logged))
            LOG_E("gpu", "the system is out of commit; textures go without memory for some tiles");
        return false;
    }
    D3D12_HEAP_DESC desc = {};
    desc.SizeInBytes = GPU_TILE_HEAP_TILES * GPU_TILE_SIZE;
    desc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    desc.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    // Tiles back buffers (page tables) and textures alike, which heaps allow from resource heap tier 2
    // on (every current GPU). Every tile handed out is written before it is read, so the heap needn't
    // be cleared.
    static volatile long tier = -1;
    if (tier < 0) {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        gpu_device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof(o));
        tier = o.ResourceHeapTier;
        if (tier < D3D12_RESOURCE_HEAP_TIER_2)
            LOG_E("gpu", "the GPU's resource heap tier is 1: tiles can't back buffers and textures alike");
    }
    desc.Flags = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED |
                 (tier < D3D12_RESOURCE_HEAP_TIER_2 ? D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES
                                                    : D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES);
    ID3D12Heap* heap = nullptr;
    HRESULT hr = gpu_device()->CreateHeap(&desc, IID_PPV_ARGS(&heap));
    if (FAILED(hr)) {
        static volatile long logged = 0;
        if (!gpu_device_lost(hr) && log_once_flag(&logged))
            LOG_E("gpu",
                  "cannot create a heap for texture tiles (0x%08lx, %u heaps of %llu MiB in use); "
                  "textures go without memory for some tiles",
                  (unsigned long)hr, g_pool.heap_count, desc.SizeInBytes >> 20);
        return false;
    }
    gpu_set_name(heap, kind == GPU_TILE_TEXTURE ? "texture tiles %u" : "pinned tiles %u", slot);
    TileHeap& h = g_pool.heaps[slot];
    h.kind = (u8)kind;
    h.serial = ++g_pool.serial;
    h.free = GPU_TILE_HEAP_TILES;
    h.viewed = h.retiring = false;
    memset(h.taken, 0, sizeof(h.taken));
    MemoryBarrier();
    h.heap = heap;
    g_pool.heap_count++;
    if (kind == GPU_TILE_TEXTURE)
        g_pool.tex_heaps++;
    return true;
}

bool gpu_tiles_alloc_class(u32 count, u32* tiles, GpuTileClass kind) {
    if (!count || count > GPU_TILE_HEAP_TILES)
        return false;
    AcquireSRWLockExclusive(&g_pool.lock);
    seal_locked();
    reclaim_locked();
    // Pinned heaps pack 0..up, texture heaps pack 255..down: classes stay segregated so texture heaps
    // never share slots with page-table views and empty tail heaps reclaim back to D3D12.
    u32 slot = MAX_TILE_HEAPS, empty_slot = MAX_TILE_HEAPS;
    if (kind == GPU_TILE_PINNED) {
        for (u32 i = 0; i < MAX_TILE_HEAPS && slot == MAX_TILE_HEAPS; i++) {
            const TileHeap& c = g_pool.heaps[i];
            if (c.heap && !c.retiring && c.kind == GPU_TILE_PINNED && c.free >= count)
                slot = i;
            else if (!c.heap && empty_slot == MAX_TILE_HEAPS)
                empty_slot = i;
        }
    } else {
        for (u32 i = MAX_TILE_HEAPS; i-- > 0 && slot == MAX_TILE_HEAPS;) {
            const TileHeap& c = g_pool.heaps[i];
            if (c.heap && !c.retiring && c.kind == GPU_TILE_TEXTURE && c.free >= count)
                slot = i;
            else if (!c.heap && empty_slot == MAX_TILE_HEAPS)
                empty_slot = i;
        }
    }
    if (slot == MAX_TILE_HEAPS) {
        if (empty_slot == MAX_TILE_HEAPS || !create_heap_locked(empty_slot, kind)) {
            ReleaseSRWLockExclusive(&g_pool.lock);
            return false;
        }
        slot = empty_slot;
    }
    TileHeap& h = g_pool.heaps[slot];
    u32 n = 0;
    for (u32 w = 0; w < HEAP_WORDS && n < count; w++) {
        while (h.taken[w] != ~0ull && n < count) {
            unsigned long bit;
            _BitScanForward64(&bit, ~h.taken[w]);
            h.taken[w] |= 1ull << bit;
            tiles[n++] = slot * GPU_TILE_HEAP_TILES + w * 64 + bit;
        }
    }
    h.free -= count;
    g_pool.taken += count;
    if (kind == GPU_TILE_TEXTURE)
        g_pool.tex_taken += count;
    ReleaseSRWLockExclusive(&g_pool.lock);
    return true;
}

bool gpu_tiles_alloc(u32 count, u32* tiles) {
    return gpu_tiles_alloc_class(count, tiles, GPU_TILE_PINNED);
}

void gpu_tiles_reclaim() {
    AcquireSRWLockExclusive(&g_pool.lock);
    seal_locked();
    reclaim_locked();
    ReleaseSRWLockExclusive(&g_pool.lock);
}

void gpu_tiles_free(u32 count, const u32* tiles) {
    if (!count)
        return;
    AcquireSRWLockExclusive(&g_pool.lock);
    if (g_pool.freed_count + count > g_pool.freed_capacity) {
        u32 capacity = g_pool.freed_capacity ? g_pool.freed_capacity : 4096;
        while (capacity < g_pool.freed_count + count)
            capacity *= 2;
        u32* grown = (u32*)realloc(g_pool.freed, capacity * sizeof(u32));
        if (!grown) {
            // Out of memory: wait for the GPU rather than hand out tiles it may be using.
            ReleaseSRWLockExclusive(&g_pool.lock);
            LOG_E("gpu", "freed tile list full; waiting for the GPU to go idle");
            gpu_wait_idle();
            AcquireSRWLockExclusive(&g_pool.lock);
            for (u32 i = 0; i < count; i++)
                release_tile_locked(tiles[i]);
            ReleaseSRWLockExclusive(&g_pool.lock);
            return;
        }
        g_pool.freed = grown;
        g_pool.freed_capacity = capacity;
    }
    memcpy(g_pool.freed + g_pool.freed_count, tiles, count * sizeof(u32));
    g_pool.freed_count += count;
    ReleaseSRWLockExclusive(&g_pool.lock);
}

ID3D12Heap* gpu_tile_heap(u32 tile) {
    // A heap stays while any of its tiles is taken, and was made before they were handed out.
    return g_pool.heaps[tile / GPU_TILE_HEAP_TILES].heap;
}

u32 gpu_tile_heap_serial(u32 tile) {
    const TileHeap& h = g_pool.heaps[tile / GPU_TILE_HEAP_TILES];
    return (h.heap && h.kind == GPU_TILE_PINNED) ? h.serial : 0;
}

ID3D12Heap* gpu_tile_heap_view(u32 heap, u32* serial) {
    // Under the lock, so the pool can't release the heap between handing it out and marking it viewed.
    // Only pinned heaps are exposed to page-table pool views; texture heaps stay unviewed and reclaim
    // immediately when empty.
    AcquireSRWLockExclusive(&g_pool.lock);
    TileHeap& h = g_pool.heaps[heap];
    ID3D12Heap* viewed = (h.heap && !h.retiring && h.kind == GPU_TILE_PINNED) ? h.heap : nullptr;
    *serial = viewed ? h.serial : 0;
    if (viewed)
        h.viewed = true;
    ReleaseSRWLockExclusive(&g_pool.lock);
    return viewed;
}

bool gpu_tile_heap_retiring(u32 heap) {
    // Set under the lock; read without it: a heap seen too late is unmapped by the next call.
    return g_pool.heaps[heap].retiring;
}

void gpu_tile_heap_unviewed(u32 heap) {
    AcquireSRWLockExclusive(&g_pool.lock);
    TileHeap& h = g_pool.heaps[heap];
    h.viewed = false;
    if (h.heap && h.retiring)
        release_heap_locked(h);
    ReleaseSRWLockExclusive(&g_pool.lock);
}

// --- slots ---------------------------------------------------------------------------------------------

#define SLOT_NONE 0xFFFFFFFFu

struct SlotTile {
    u32 tile;
    u16 used; // a bit per slot
    u8 bucket; // 0: full (not linked), 1..GPU_TILE_SLOTS: max contiguous free run
    u32 prev;
    u32 next;
};

struct FreedSlots {
    GpuSlots slots;
    GpuRetirePoint point;
};

static struct {
    SRWLOCK lock;
    SlotTile* tiles; // tiles with slots handed out
    u32 count, capacity;
    u32* tile_to_idx;                // [GPU_TILE_MAX_HEAPS * GPU_TILE_HEAP_TILES], SLOT_NONE if absent
    u32 buckets[GPU_TILE_SLOTS + 1]; // head index per max contiguous free run (1..16)
    u32 bucket_mask;                 // bit b set iff buckets[b] != SLOT_NONE
    FreedSlots* freed;               // power-of-two ring buffer, oldest at freed_head
    u32 freed_head, freed_count, freed_capacity;
} g_slots = {SRWLOCK_INIT};

static u16 slot_mask(const GpuSlots& s) {
    return (u16)(((1u << s.count) - 1) << s.first);
}

static u8 slot_max_free_run(u16 used) {
    u16 f = (u16)~used;
    u8 r = 0;
    while (f) {
        f = (u16)(f & (f >> 1));
        r++;
    }
    return r;
}

static void slot_bucket_link_locked(u32 idx, u8 b) {
    SlotTile& st = g_slots.tiles[idx];
    if (b == 0) {
        st.bucket = 0;
        st.prev = SLOT_NONE;
        st.next = SLOT_NONE;
        return;
    }
    u32 head = g_slots.buckets[b];
    st.bucket = b;
    st.prev = SLOT_NONE;
    st.next = head;
    if (head != SLOT_NONE)
        g_slots.tiles[head].prev = idx;
    g_slots.buckets[b] = idx;
    g_slots.bucket_mask |= (1u << b);
}

static void slot_bucket_unlink_locked(u32 idx) {
    SlotTile& st = g_slots.tiles[idx];
    u8 b = st.bucket;
    if (b == 0)
        return;
    u32 prev = st.prev;
    u32 next = st.next;
    if (prev != SLOT_NONE)
        g_slots.tiles[prev].next = next;
    else
        g_slots.buckets[b] = next;
    if (next != SLOT_NONE)
        g_slots.tiles[next].prev = prev;
    if (g_slots.buckets[b] == SLOT_NONE)
        g_slots.bucket_mask &= ~(1u << b);
    st.bucket = 0;
    st.prev = SLOT_NONE;
    st.next = SLOT_NONE;
}

// Takes back slots the GPU is done with; tiles left without any go back to the pool. Slots lock held.
static void reclaim_slots_locked() {
    u32 freed_tiles[64];
    u32 freed_n = 0;
    while (g_slots.freed_count && gpu_retire_point_reached(g_slots.freed[g_slots.freed_head].point)) {
        GpuSlots s = g_slots.freed[g_slots.freed_head].slots;
        g_slots.freed_head = (g_slots.freed_head + 1) & (g_slots.freed_capacity - 1);
        g_slots.freed_count--;
        u32 idx = g_slots.tile_to_idx[s.tile];
        if (idx == SLOT_NONE)
            continue;
        SlotTile& st = g_slots.tiles[idx];
        slot_bucket_unlink_locked(idx);
        st.used &= (u16)~slot_mask(s);
        if (!st.used) {
            u32 freed_tile = st.tile;
            g_slots.tile_to_idx[freed_tile] = SLOT_NONE;
            u32 last = --g_slots.count;
            if (idx != last) {
                u8 b_last = g_slots.tiles[last].bucket;
                slot_bucket_unlink_locked(last);
                g_slots.tiles[idx] = g_slots.tiles[last];
                g_slots.tile_to_idx[g_slots.tiles[idx].tile] = idx;
                slot_bucket_link_locked(idx, b_last);
            }
            freed_tiles[freed_n++] = freed_tile;
            if (freed_n == ARRAY_COUNT(freed_tiles)) {
                gpu_tiles_free(freed_n, freed_tiles);
                freed_n = 0;
            }
        } else {
            slot_bucket_link_locked(idx, slot_max_free_run(st.used));
        }
    }
    if (freed_n)
        gpu_tiles_free(freed_n, freed_tiles);
}

bool gpu_slots_alloc(u64 size, GpuSlots* out) {
    u32 count = (u32)((size + GPU_SLOT_SIZE - 1) / GPU_SLOT_SIZE);
    if (!count || count > GPU_TILE_SLOTS)
        return false;
    u16 want = (u16)((1u << count) - 1);
    AcquireSRWLockExclusive(&g_slots.lock);
    if (!g_slots.tile_to_idx) {
        u32 total_tiles = GPU_TILE_MAX_HEAPS * GPU_TILE_HEAP_TILES;
        g_slots.tile_to_idx = (u32*)malloc((usize)total_tiles * sizeof(u32));
        if (!g_slots.tile_to_idx) {
            ReleaseSRWLockExclusive(&g_slots.lock);
            return false;
        }
        memset(g_slots.tile_to_idx, 0xFF, (usize)total_tiles * sizeof(u32));
        for (u32 b = 0; b <= GPU_TILE_SLOTS; b++)
            g_slots.buckets[b] = SLOT_NONE;
    }
    reclaim_slots_locked();
    u32 avail = g_slots.bucket_mask & (~0u << count);
    if (avail) {
        unsigned long b;
        _BitScanForward(&b, avail);
        u32 idx = g_slots.buckets[b];
        SlotTile& st = g_slots.tiles[idx];
        for (u32 first = 0; first + count <= GPU_TILE_SLOTS; first++) {
            if (st.used & (u16)(want << first))
                continue;
            slot_bucket_unlink_locked(idx);
            st.used |= (u16)(want << first);
            slot_bucket_link_locked(idx, slot_max_free_run(st.used));
            *out = {st.tile, (u16)first, (u16)count};
            ReleaseSRWLockExclusive(&g_slots.lock);
            return true;
        }
    }
    if (g_slots.count == g_slots.capacity) {
        u32 capacity = g_slots.capacity ? g_slots.capacity * 2 : 256;
        SlotTile* grown = (SlotTile*)realloc(g_slots.tiles, capacity * sizeof(SlotTile));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_slots.lock);
            return false;
        }
        g_slots.tiles = grown;
        g_slots.capacity = capacity;
    }
    u32 tile = GPU_NO_TILE;
    if (!gpu_tiles_alloc(1, &tile)) {
        ReleaseSRWLockExclusive(&g_slots.lock);
        return false;
    }
    u32 idx = g_slots.count++;
    g_slots.tiles[idx] = {tile, want, 0, SLOT_NONE, SLOT_NONE};
    g_slots.tile_to_idx[tile] = idx;
    slot_bucket_link_locked(idx, slot_max_free_run(want));
    *out = {tile, 0, (u16)count};
    ReleaseSRWLockExclusive(&g_slots.lock);
    return true;
}

void gpu_slots_free(const GpuSlots& slots) {
    if (!slots.count)
        return;
    AcquireSRWLockExclusive(&g_slots.lock);
    if (g_slots.freed_count == g_slots.freed_capacity) {
        u32 new_cap = g_slots.freed_capacity ? g_slots.freed_capacity * 2 : 512;
        FreedSlots* grown = (FreedSlots*)malloc((usize)new_cap * sizeof(FreedSlots));
        if (!grown) {
            // Out of memory: these slots are lost rather than handed out while the GPU may use them.
            ReleaseSRWLockExclusive(&g_slots.lock);
            LOG_E("gpu", "freed slot list full; 4 KiB slots of VRAM are lost");
            return;
        }
        if (g_slots.freed_count) {
            u32 tail = g_slots.freed_capacity - g_slots.freed_head;
            u32 first_n = g_slots.freed_count < tail ? g_slots.freed_count : tail;
            memcpy(grown, g_slots.freed + g_slots.freed_head, first_n * sizeof(FreedSlots));
            if (g_slots.freed_count > first_n)
                memcpy(grown + first_n, g_slots.freed, (g_slots.freed_count - first_n) * sizeof(FreedSlots));
        }
        free(g_slots.freed);
        g_slots.freed = grown;
        g_slots.freed_head = 0;
        g_slots.freed_capacity = new_cap;
    }
    u32 put = (g_slots.freed_head + g_slots.freed_count++) & (g_slots.freed_capacity - 1);
    FreedSlots& f = g_slots.freed[put];
    f.slots = slots;
    gpu_retire_point(&f.point);
    ReleaseSRWLockExclusive(&g_slots.lock);
}

void gpu_tile_usage(u64* used, u64* reserved) {
    AcquireSRWLockShared(&g_pool.lock);
    *used = (u64)g_pool.taken * GPU_TILE_SIZE;
    *reserved = (u64)g_pool.heap_count * GPU_TILE_HEAP_TILES * GPU_TILE_SIZE;
    ReleaseSRWLockShared(&g_pool.lock);
}

void gpu_tile_class_usage(u64* tex_used, u64* tex_reserved, u32* heaps_released) {
    AcquireSRWLockShared(&g_pool.lock);
    if (tex_used)
        *tex_used = (u64)g_pool.tex_taken * GPU_TILE_SIZE;
    if (tex_reserved)
        *tex_reserved = (u64)g_pool.tex_heaps * GPU_TILE_HEAP_TILES * GPU_TILE_SIZE;
    if (heaps_released)
        *heaps_released = g_pool.heaps_released;
    ReleaseSRWLockShared(&g_pool.lock);
}
