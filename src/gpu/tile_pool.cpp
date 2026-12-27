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
    u32 serial; // of the heap, counting every heap made
    u32 free;
    u64 empty_since; // GetTickCount64 when the last completed tile returned; only read while empty
    u8 kind; // GpuTileClass
    // Affinity hint, not a partition: a pinned heap whose tiles are handed to page-table frame reads
    // (the churn) so its whole backing can be released once those tiles are unmapped and freed. Tiles
    // of any domain may still be taken from it when nothing else has room, and a write upgrade keeps
    // its tile. An empty heap of the other affinity is reclassified when taken: no tile of it is out.
    u8 frame_read;
    bool viewed;   // a pool view maps it (gpu_tile_heap_view); pinned heaps only
    bool retiring; // empty and released once no view maps it; no tiles are handed out from it
    bool trimmed;  // retired by a budget trim: its later release is a trim_view_released
    bool evacuating; // frame-read tiles are being packed elsewhere: no new tiles until it empties
    volatile LONG draining; // sparse GPU_TILE_TEXTURE heap being compacted; new allocs avoid it (atomic:
                            // gpu_tile_is_draining reads it lock-free, set_draining_locked writes it)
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
    u32 live[GPU_TILE_DOMAIN_COUNT]; // of `taken`, by domain: handed out, not deferred-freed yet
    u32 tex_taken;           // tiles taken in GPU_TILE_TEXTURE heaps
    u32 tex_heaps;      // live GPU_TILE_TEXTURE heaps
    u32 tex_draining_count; // live GPU_TILE_TEXTURE heaps marked draining
    u32 heaps_released;     // total empty heaps released back to D3D12
    GpuTileHeapStats stats; // heap turnover, cumulative, valid under the pool lock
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

// Lock-free fast-path count and heap mask of live GPU_TILE_TEXTURE heaps currently marked draining.
static volatile long g_tex_draining_count = 0;
static volatile LONG64 g_tex_draining_mask[GPU_TILE_HEAP_MASK_WORDS];
// Monotonic generation bumped on every GPU_TILE_PINNED heap create / retire / release so page-table
// pool views skip scanning all 256 heap slots on unchanged flushes.
static volatile LONG g_pinned_view_gen = 1;
static void reclaim_completed_slots();
static const char* domain_name(GpuTileDomain domain) {
    switch (domain) {
    case GPU_TILE_DOMAIN_PT: return "page-table";
    case GPU_TILE_DOMAIN_TARGET: return "render-target";
    case GPU_TILE_DOMAIN_SLOT: return "slot";
    case GPU_TILE_DOMAIN_TEXTURE: return "texture";
    }
    return "unknown";
}
static void release_tile_locked(u32 tile) {
    TileHeap& h = g_pool.heaps[tile / GPU_TILE_HEAP_TILES];
    u32 i = gpu_tile_offset(tile);
    h.taken[i / 64] &= ~(1ull << (i % 64));
    if (++h.free == GPU_TILE_HEAP_TILES)
        h.empty_since = GetTickCount64();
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

// The one place draining state (per-heap flag, pool count, lock-free mirrors) changes. Lock held.
static void set_draining_locked(TileHeap& h, bool draining) {
    if ((h.draining != 0) == draining)
        return;
    u32 slot = (u32)(&h - g_pool.heaps);
    u64 bit = 1ull << (slot & 63u);
    InterlockedExchange(&h.draining, draining ? 1 : 0);
    if (draining)
        InterlockedOr64(&g_tex_draining_mask[slot >> 6], (LONG64)bit);
    else
        InterlockedAnd64(&g_tex_draining_mask[slot >> 6], (LONG64)~bit);
    g_pool.tex_draining_count += draining ? 1 : -1;
    InterlockedExchange(&g_tex_draining_count, (long)g_pool.tex_draining_count);
}

// Every tile of the heap is free and nothing maps any (tiles are unmapped before they are freed).
static void release_heap_locked(TileHeap& h) {
    gpu_retire(h.heap);
    if (h.kind == GPU_TILE_PINNED && h.frame_read)
        g_pool.stats.frame_read_released++;
    h.frame_read = 0;
    h.evacuating = false;
    h.heap = nullptr;
    h.retiring = false;
    g_pool.stats.released[h.kind]++;
    if (h.trimmed) {
        g_pool.stats.trim_view_released[h.kind]++;
        h.trimmed = false;
    }
    if (h.kind == GPU_TILE_PINNED)
        InterlockedIncrement(&g_pinned_view_gen);
    set_draining_locked(h, false);
    if (h.kind == GPU_TILE_TEXTURE)
        g_pool.tex_heaps--;
    g_pool.heap_count--;
    g_pool.heaps_released++;
}

// Releases (or retires) empty heaps beyond `spares` per class. Lock held. Only heaps nothing holds a tile
// in take part: heaps with live or pending tiles are never touched, and viewed pinned heaps wait for
// their view to unmap them (gpu_tile_heap_unviewed).
// Pinned heaps pack 0..up (keep the lowest empty spares, release higher ones).
// Texture heaps pack 255..down (keep the highest empty spares, release lower tail heaps immediately).
static bool release_empty_heaps_locked(u32 spares, bool trim, u64 empty_before = ~0ull) {
    u32 empty_pinned = 0, pack_free = 0;
    for (u32 i = 0; i < MAX_TILE_HEAPS; i++) {
        TileHeap& h = g_pool.heaps[i];
        if (!h.heap || h.retiring || h.kind != GPU_TILE_PINNED)
            continue;
        if (h.free != GPU_TILE_HEAP_TILES) {
            if (trim && h.frame_read && h.viewed && !h.evacuating)
                pack_free += h.free;
            continue;
        }
        if (++empty_pinned <= spares || h.empty_since > empty_before)
            continue;
        if (h.viewed) {
            h.retiring = true; // released once the view unmapped it
            h.trimmed = trim;
            if (trim)
                g_pool.stats.trim_retired[GPU_TILE_PINNED]++;
            if (h.frame_read)
                g_pool.stats.frame_read_retired++;
            InterlockedIncrement(&g_pinned_view_gen);
        } else {
            if (trim)
                g_pool.stats.trim_released[GPU_TILE_PINNED]++;
            release_heap_locked(h);
        }
    }
    u32 empty_tex = 0;
    for (u32 i = MAX_TILE_HEAPS; i-- > 0;) {
        TileHeap& h = g_pool.heaps[i];
        if (!h.heap || h.retiring || h.kind != GPU_TILE_TEXTURE || h.free != GPU_TILE_HEAP_TILES)
            continue;
        if (++empty_tex <= spares || h.empty_since > empty_before) {
            set_draining_locked(h, false); // an empty spare has nothing to drain
            continue;
        }
        if (h.viewed) {
            h.retiring = true;
            h.trimmed = trim;
            if (trim)
                g_pool.stats.trim_retired[GPU_TILE_TEXTURE]++;
        } else {
            if (trim)
                g_pool.stats.trim_released[GPU_TILE_TEXTURE]++;
            release_heap_locked(h);
        }
    }
    return pack_free >= GPU_TILE_HEAP_TILES;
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
    // An evacuated heap takes tiles again only once every tile it had is reclaimed: it is empty now.
    for (u32 i = 0; i < MAX_TILE_HEAPS; i++) {
        TileHeap& h = g_pool.heaps[i];
        if (h.heap && h.evacuating && h.free == GPU_TILE_HEAP_TILES)
            h.evacuating = false;
    }
    release_empty_heaps_locked(SPARE_HEAPS_PER_CLASS, false);
}

bool gpu_tiles_trim_empty(GpuPressure pressure, u64 now) {
    if (pressure != GpuPressure::Tight && pressure != GpuPressure::Critical)
        return false;
    // Give streaming a full second to reuse a recently emptied heap unless the reserve is exhausted.
    u64 cutoff = pressure == GpuPressure::Critical ? ~0ull : (now >= 1000 ? now - 1000 : 0);
    AcquireSRWLockExclusive(&g_pool.lock);
    g_pool.stats.trims++;
    bool pack = release_empty_heaps_locked(0, true, cutoff);
    ReleaseSRWLockExclusive(&g_pool.lock);
    return pack;
}

// Marks sparse GPU_TILE_TEXTURE heaps draining when free headroom exceeds GPU_TEX_COMPACT_HEADROOM_TILES,
// and cancels draining on fullest draining heaps if headroom drops below one heap. Lock held.
static void update_compaction_locked() {
    while (g_pool.tex_draining_count > 0) {
        u64 non_draining_free = 0;
        u64 draining_used = 0;
        u32 fullest_slot = MAX_TILE_HEAPS;
        u32 fullest_used = 0;
        for (u32 i = 0; i < MAX_TILE_HEAPS; i++) {
            const TileHeap& h = g_pool.heaps[i];
            if (!h.heap || h.retiring || h.kind != GPU_TILE_TEXTURE)
                continue;
            if (h.draining) {
                u32 u = GPU_TILE_HEAP_TILES - h.free;
                draining_used += u;
                if (fullest_slot == MAX_TILE_HEAPS || u >= fullest_used) {
                    fullest_used = u;
                    fullest_slot = i;
                }
            } else {
                non_draining_free += h.free;
            }
        }
        if (non_draining_free >= draining_used + GPU_TEX_COMPACT_HEADROOM_TILES ||
            fullest_slot == MAX_TILE_HEAPS)
            break; // cancelling keeps the 2-heap headroom the selector promises
        set_draining_locked(g_pool.heaps[fullest_slot], false);
    }
    while (g_pool.tex_draining_count < GPU_TEX_COMPACT_MAX_DRAINING) {
        u32 used[MAX_TILE_HEAPS] = {};
        bool eligible[MAX_TILE_HEAPS] = {};
        u32 draining_used = 0;
        for (u32 i = 0; i < MAX_TILE_HEAPS; i++) {
            const TileHeap& h = g_pool.heaps[i];
            if (!h.heap || h.retiring || h.kind != GPU_TILE_TEXTURE)
                continue;
            u32 u = GPU_TILE_HEAP_TILES - h.free;
            if (h.draining) {
                draining_used += u;
            } else {
                used[i] = u;
                eligible[i] = true;
            }
        }
        u32 pick =
            gpu_tile_pick_draining_heap(used, eligible, MAX_TILE_HEAPS, GPU_TILE_HEAP_TILES, draining_used,
                                        GPU_TEX_COMPACT_MAX_USED, GPU_TEX_COMPACT_HEADROOM_TILES);
        if (pick == MAX_TILE_HEAPS)
            break;
        set_draining_locked(g_pool.heaps[pick], true);
    }
}

// Why a heap couldn't be made: no room (share compatible capacity instead), or the device is gone (never
// serve tiles around that: the process is being torn down). `out_hr` names the failure for the caller's
// report, which only happens when no compatible capacity could be shared.
enum HeapCreateResult { HEAP_CREATED, HEAP_NO_MEMORY, HEAP_DEVICE_LOST };
static HeapCreateResult create_heap_locked(u32 slot, GpuTileClass kind, bool frame_read, HRESULT* out_hr) {
    // Video memory counts towards the system's commit too: without room for it, no new heap is made. A
    // caller that can still share a compatible heap's capacity reuses it and reports nothing.
    *out_hr = E_OUTOFMEMORY;
    if (!mem_commit_available(GPU_TILE_HEAP_TILES * GPU_TILE_SIZE))
        return HEAP_NO_MEMORY;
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
        *out_hr = hr;
        return gpu_device_lost(hr) ? HEAP_DEVICE_LOST : HEAP_NO_MEMORY;
    }
    gpu_set_name(heap, kind == GPU_TILE_TEXTURE ? "texture tiles %u"
                                               : (frame_read ? "frame read tiles %u" : "pinned tiles %u"),
                 slot);
    TileHeap& h = g_pool.heaps[slot];
    h.kind = (u8)kind;
    h.frame_read = (kind == GPU_TILE_PINNED && frame_read) ? 1 : 0;
    h.serial = ++g_pool.serial;
    h.free = GPU_TILE_HEAP_TILES;
    h.viewed = h.retiring = h.trimmed = h.evacuating = false;
    InterlockedExchange(&h.draining, 0); // a fresh slot was never draining: no count to adjust
    InterlockedAnd64(&g_tex_draining_mask[slot >> 6], (LONG64) ~(1ull << (slot & 63u)));
    memset(h.taken, 0, sizeof(h.taken));
    MemoryBarrier();
    h.heap = heap;
    if (kind == GPU_TILE_PINNED)
        InterlockedIncrement(&g_pinned_view_gen);
    g_pool.heap_count++;
    g_pool.stats.made[kind]++;
    if (kind == GPU_TILE_TEXTURE)
        g_pool.tex_heaps++;
    return HEAP_CREATED;
}

// Takes `count` tiles of `kind` from one heap, marking them taken. Lock held. `frame_read` is the
// affinity asked for when `kind` is pinned (see gpu_tiles_alloc_frame_read). The search breaks at the
// first non-empty heap of that affinity with room, so an empty heap is not filled while matching
// capacity is in use. Only then does it use an empty heap (the matching affinity first, so nothing is
// reclassified; then the other, reclassified in place since it holds no tile), then a heap of its own
// in the lowest empty slot, and only when no slot or no commit allows one, any compatible pinned heap
// with room. One ascending pass collects every candidate.
static bool alloc_locked(GpuTileClass kind, bool frame_read, u32 count, GpuTileDomain domain, u32* tiles) {
    // Pinned heaps pack 0..up, texture heaps pack 255..down: classes stay segregated so texture heaps
    // never share slots with page-table views and empty tail heaps reclaim back to D3D12.
    u32 slot = MAX_TILE_HEAPS, empty_slot = MAX_TILE_HEAPS;
    u32 own_empty = MAX_TILE_HEAPS;   // empty pinned heap of the wanted affinity: no reclassification
    u32 spare = MAX_TILE_HEAPS;       // empty pinned heap of the other affinity: reclassified on use
    u32 compatible = MAX_TILE_HEAPS;  // a pinned heap with room of the other affinity: last resort
    u32 evac_fallback = MAX_TILE_HEAPS; // an evacuating heap: only once nothing else has room
    if (kind == GPU_TILE_PINNED) {
        const u8 want = frame_read ? 1 : 0;
        for (u32 i = 0; i < MAX_TILE_HEAPS && slot == MAX_TILE_HEAPS; i++) {
            const TileHeap& c = g_pool.heaps[i];
            if (!c.heap) {
                if (empty_slot == MAX_TILE_HEAPS)
                    empty_slot = i;
                continue;
            }
            if (c.retiring || c.kind != GPU_TILE_PINNED || c.free < count)
                continue;
            if (c.evacuating) {
                if (evac_fallback == MAX_TILE_HEAPS)
                    evac_fallback = i; // takes no new tiles until it empties, unless nothing else can
            } else if (c.frame_read == want) {
                if (c.free != GPU_TILE_HEAP_TILES) {
                    slot = i; // break: a matching non-empty heap with room, no empty heap repolluted
                } else if (own_empty == MAX_TILE_HEAPS) {
                    own_empty = i;
                }
            } else if (c.free == GPU_TILE_HEAP_TILES) {
                if (spare == MAX_TILE_HEAPS)
                    spare = i; // fully empty: reclassifying it loses no tile affinity
            } else if (compatible == MAX_TILE_HEAPS) {
                compatible = i;
            }
        }
        if (slot == MAX_TILE_HEAPS && own_empty != MAX_TILE_HEAPS) {
            slot = own_empty; // already the wanted affinity: nothing to reclassify
        } else if (slot == MAX_TILE_HEAPS && spare != MAX_TILE_HEAPS) {
            g_pool.heaps[spare].frame_read = want; // empty: no taken tile changes affinity
            slot = spare;
        }
    } else {
        u32 draining_fallback = MAX_TILE_HEAPS;
        for (u32 i = MAX_TILE_HEAPS; i-- > 0 && slot == MAX_TILE_HEAPS;) {
            const TileHeap& c = g_pool.heaps[i];
            if (c.heap && !c.retiring && c.kind == GPU_TILE_TEXTURE && c.free >= count) {
                if (!c.draining)
                    slot = i;
                else if (draining_fallback == MAX_TILE_HEAPS)
                    draining_fallback = i;
            } else if (!c.heap && empty_slot == MAX_TILE_HEAPS) {
                empty_slot = i;
            }
        }
        if (slot == MAX_TILE_HEAPS && draining_fallback != MAX_TILE_HEAPS) {
            set_draining_locked(g_pool.heaps[draining_fallback], false);
            slot = draining_fallback;
        }
    }
    if (slot == MAX_TILE_HEAPS && empty_slot != MAX_TILE_HEAPS) {
        HRESULT hr = S_OK;
        HeapCreateResult made = create_heap_locked(empty_slot, kind, frame_read, &hr);
        if (made == HEAP_DEVICE_LOST)
            return false; // device removal is never papered over with another heap's capacity
        if (made == HEAP_CREATED)
            slot = empty_slot;
        else if (compatible == MAX_TILE_HEAPS) {
            // Only now do tiles go without: sharing a compatible heap's capacity is valid reuse, not a
            // shortfall, so the report waits until no such heap is left.
            static volatile long logged = 0;
            if (log_once_flag(&logged))
                LOG_E("gpu",
                      "cannot make a heap for %s (0x%08lx, %u heaps of %llu MiB in use); %s go without "
                      "memory",
                      kind == GPU_TILE_TEXTURE ? "texture tiles" : "pinned tiles", (unsigned long)hr,
                      g_pool.heap_count, (u64)GPU_TILE_HEAP_TILES * GPU_TILE_SIZE >> 20,
                      kind == GPU_TILE_TEXTURE ? "textures" : "tiles");
        }
    }
    if (slot == MAX_TILE_HEAPS && compatible != MAX_TILE_HEAPS)
        slot = compatible; // no slot or no commit for a heap of its own: share compatible capacity
    if (slot == MAX_TILE_HEAPS && evac_fallback != MAX_TILE_HEAPS)
        slot = evac_fallback; // nothing else has room: an evacuating heap still takes a tile
    if (slot == MAX_TILE_HEAPS)
        return false;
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
    g_pool.live[domain] += count;
    if (kind == GPU_TILE_TEXTURE)
        g_pool.tex_taken += count;
    return true;
}

// The one allocator gate: seals, reclaims and hands out tiles under the pool lock. Wrappers only
// validate their domain.
static bool alloc_tiles(GpuTileDomain domain, GpuTileClass kind, bool frame_read, u32 count, u32* tiles) {
    AcquireSRWLockExclusive(&g_pool.lock);
    seal_locked();
    reclaim_locked();
    bool ok = alloc_locked(kind, frame_read, count, domain, tiles);
    ReleaseSRWLockExclusive(&g_pool.lock);
    return ok;
}

bool gpu_tiles_alloc(GpuTileDomain domain, u32 count, u32* tiles) {
    if ((u32)domain >= GPU_TILE_DOMAIN_COUNT || !count || count > GPU_TILE_HEAP_TILES)
        return false;
    return alloc_tiles(domain, gpu_tile_domain_class(domain), false, count, tiles);
}

bool gpu_tiles_alloc_run(u32 count, u32* first) {
    if (!count || count > GPU_TILE_RUN_MAX)
        return false;
    bool found = false;
    AcquireSRWLockExclusive(&g_pool.lock);
    seal_locked();
    reclaim_locked();
    for (u32 i = MAX_TILE_HEAPS; i-- > 0 && !found;) {
        TileHeap& h = g_pool.heaps[i];
        if (!h.heap || h.retiring || h.draining || h.kind != GPU_TILE_TEXTURE || h.free < count)
            continue;
        u32 at = gpu_tile_find_run(h.taken, GPU_TILE_HEAP_TILES, count);
        if (at == GPU_TILE_HEAP_TILES)
            continue;
        for (u32 k = at; k < at + count; k++)
            h.taken[k / 64] |= 1ull << (k % 64);
        h.free -= count;
        g_pool.taken += count;
        g_pool.live[GPU_TILE_DOMAIN_TEXTURE] += count;
        g_pool.tex_taken += count;
        *first = i * GPU_TILE_HEAP_TILES + at;
        found = true;
    }
    ReleaseSRWLockExclusive(&g_pool.lock);
    return found;
}

void gpu_tiles_free_run(u32 count, u32 first) {
    u32 tiles[GPU_TILE_RUN_MAX];
    for (u32 i = 0; i < count; i++)
        tiles[i] = first + i;
    gpu_tiles_free(GPU_TILE_DOMAIN_TEXTURE, count, tiles);
}

bool gpu_tiles_alloc_frame_read(u32* tile) {
    return alloc_tiles(GPU_TILE_DOMAIN_PT, GPU_TILE_PINNED, true, 1, tile);
}

bool gpu_tiles_pack_frame_reads(bool (*eligible)(u32 tile), u32* old_tiles, u32* new_tiles, u32* count) {
    if (!eligible || !old_tiles || !new_tiles || !count)
        return false;
    *count = 0;
    AcquireSRWLockExclusive(&g_pool.lock);
    // Completed frees return first; eligibility itself rejects any pending source tile.
    seal_locked();
    reclaim_locked();
    // Sparsest nonempty viewed frame-read heap whose every taken tile the caller calls eligible.
    u32 src = MAX_TILE_HEAPS, n = 0;
    for (u32 i = 0; i < MAX_TILE_HEAPS; i++) {
        const TileHeap& h = g_pool.heaps[i];
        if (!h.heap || h.kind != GPU_TILE_PINNED || !h.frame_read || !h.viewed || h.retiring ||
            h.evacuating || h.free == GPU_TILE_HEAP_TILES)
            continue;
        u32 taken = GPU_TILE_HEAP_TILES - h.free;
        if (src != MAX_TILE_HEAPS && taken >= n)
            continue; // keep the first of equal sparsity
        bool owned = true;
        for (u32 w = 0; w < HEAP_WORDS && owned; w++) {
            u64 bits = h.taken[w];
            while (bits) {
                unsigned long bit;
                _BitScanForward64(&bit, bits);
                bits &= bits - 1;
                // Global tile id, so the caller's eligibility test sees the tile itself, not a heap offset.
                if (!eligible(i * GPU_TILE_HEAP_TILES + w * 64 + (u32)bit)) {
                    owned = false;
                    break;
                }
            }
        }
        if (owned) {
            src = i;
            n = taken;
        }
    }
    bool packed = false;
    if (src != MAX_TILE_HEAPS) {
        // Destinations: nonempty viewed frame-read heaps with free tiles (pending frees are already
        // taken, so only the free count matters); fullest first.
        u32 dest[MAX_TILE_HEAPS], dfree[MAX_TILE_HEAPS], dest_count = 0;
        u64 capacity = 0;
        for (u32 i = 0; i < MAX_TILE_HEAPS; i++) {
            const TileHeap& h = g_pool.heaps[i];
            if (i == src || !h.heap || h.kind != GPU_TILE_PINNED || !h.frame_read || !h.viewed ||
                h.retiring || h.evacuating || !h.free || h.free == GPU_TILE_HEAP_TILES)
                continue;
            capacity += h.free;
            u32 at = dest_count++;
            while (at && dfree[at - 1] > h.free) {
                dest[at] = dest[at - 1];
                dfree[at] = dfree[at - 1];
                at--;
            }
            dest[at] = i;
            dfree[at] = h.free;
        }
        if (capacity >= n) { // proven before any bit changes: no partial reservation exists
            u32 left = n, made = 0;
            for (u32 d = 0; d < dest_count && left; d++) {
                TileHeap& h = g_pool.heaps[dest[d]];
                for (u32 w = 0; w < HEAP_WORDS && left; w++) {
                    while (h.taken[w] != ~0ull && left) {
                        unsigned long bit;
                        _BitScanForward64(&bit, ~h.taken[w]);
                        h.taken[w] |= 1ull << bit;
                        new_tiles[made++] = dest[d] * GPU_TILE_HEAP_TILES + w * 64 + bit;
                        h.free--;
                        left--;
                    }
                }
            }
            if (made != n)
                FATAL("packed %u of %u frame-read tiles though the destinations had room", made, n);
            for (u32 w = 0, m = 0; w < HEAP_WORDS && m < made; w++) {
                u64 bits = g_pool.heaps[src].taken[w];
                while (bits && m < made) {
                    unsigned long bit;
                    _BitScanForward64(&bit, bits);
                    bits &= bits - 1;
                    old_tiles[m++] = src * GPU_TILE_HEAP_TILES + w * 64 + bit;
                }
            }
            TileHeap& s = g_pool.heaps[src];
            s.evacuating = true; // takes no new tiles until every tile of it has been reclaimed
            g_pool.taken += made;
            g_pool.live[GPU_TILE_DOMAIN_PT] += made;
            *count = made;
            packed = true;
        }
    }
    ReleaseSRWLockExclusive(&g_pool.lock);
    return packed;
}

void gpu_tiles_reclaim() {
    // Completed slots first, so tiles they held return to the pool in this same reclaim and an
    // emptied heap can be released.
    reclaim_completed_slots();
    AcquireSRWLockExclusive(&g_pool.lock);
    seal_locked();
    reclaim_locked();
    ReleaseSRWLockExclusive(&g_pool.lock);
}

void gpu_tiles_pool_stats(GpuTilePoolStats* out) {
    memset(out, 0, sizeof(*out));
    AcquireSRWLockShared(&g_pool.lock);
    for (u32 i = 0; i < MAX_TILE_HEAPS; i++) {
        const TileHeap& h = g_pool.heaps[i];
        if (!h.heap)
            continue;
        u32 c = h.kind == GPU_TILE_TEXTURE ? 1u : 0u;
        out->free[c] += h.free;
        out->capacity[c] += GPU_TILE_HEAP_TILES;
        out->heaps[c]++;
        if (h.kind == GPU_TILE_PINNED && h.frame_read) {
            out->frame_read_heaps++;
            out->frame_read_taken += GPU_TILE_HEAP_TILES - h.free; // includes freed-not-reclaimed, like used
        }
    }
    // `taken` counts every tile whose bit is set, which includes those freed and not reclaimed yet: their
    // bit stays set until their batch is taken back, so they are still in `used` here.
    for (u32 d = 0; d < GPU_TILE_DOMAIN_COUNT; d++)
        out->live[d] = g_pool.live[d];
    out->used[GPU_TILE_PINNED] = g_pool.taken - g_pool.tex_taken;
    out->used[GPU_TILE_TEXTURE] = g_pool.tex_taken;
    for (u32 i = 0; i < g_pool.freed_count; i++) {
        const TileHeap& h = g_pool.heaps[g_pool.freed[i] / GPU_TILE_HEAP_TILES];
        out->pending_free[h.kind == GPU_TILE_TEXTURE ? 1u : 0u]++;
    }
    out->draining[GPU_TILE_TEXTURE] = g_pool.tex_draining_count;
    ReleaseSRWLockShared(&g_pool.lock);
}

void gpu_tile_heap_stats(GpuTileHeapStats* out) {
    AcquireSRWLockShared(&g_pool.lock);
    *out = g_pool.stats;
    ReleaseSRWLockShared(&g_pool.lock);
}

bool gpu_tiles_alloc_compact(u32 count, u32* tiles) {
    if (!count || count > GPU_TILE_HEAP_TILES)
        return false;
    AcquireSRWLockExclusive(&g_pool.lock);
    // No seal/reclaim here: compaction calls this per tile group in paced batches, and the periodic
    // gpu_tiles_update_compaction plus the batch-end gpu_tiles_reclaim already seal freed tiles.
    // Scanning every heap per group would dominate the batch.
    u32 slot = MAX_TILE_HEAPS;
    for (u32 i = MAX_TILE_HEAPS; i-- > 0;) {
        const TileHeap& c = g_pool.heaps[i];
        if (c.heap && !c.retiring && !c.draining && c.kind == GPU_TILE_TEXTURE && c.free >= count) {
            slot = i;
            break;
        }
    }
    if (slot == MAX_TILE_HEAPS) {
        ReleaseSRWLockExclusive(&g_pool.lock);
        return false;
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
    g_pool.live[GPU_TILE_DOMAIN_TEXTURE] += count;
    g_pool.tex_taken += count;
    ReleaseSRWLockExclusive(&g_pool.lock);
    return true;
}

bool gpu_tiles_update_compaction() {
    // Periodic compaction checks are also a periodic reclaim point: completed slots first, so their
    // tiles and emptied heaps are accounted before the pool decides which heap drains.
    reclaim_completed_slots();
    AcquireSRWLockExclusive(&g_pool.lock);
    seal_locked();
    reclaim_locked();
    update_compaction_locked();
    bool has = g_pool.tex_draining_count > 0;
    ReleaseSRWLockExclusive(&g_pool.lock);
    return has;
}

bool gpu_tile_pool_has_draining() {
    return *(const volatile long*)&g_tex_draining_count > 0;
}

bool gpu_tile_is_draining(u32 tile) {
    if (tile == GPU_NO_TILE)
        return false;
    u32 h = tile / GPU_TILE_HEAP_TILES;
    return MAX_TILE_HEAPS > h && *(const volatile LONG*)&g_pool.heaps[h].draining != 0;
}

void gpu_tile_draining_mask(GpuTileHeapMask* out) {
    for (u32 i = 0; i < GPU_TILE_HEAP_MASK_WORDS; i++)
        out->words[i] = (u64) * (const volatile LONG64*)&g_tex_draining_mask[i];
}

void gpu_tiles_free(GpuTileDomain domain, u32 count, const u32* tiles) {
    if (!count)
        return;
    if ((u32)domain >= GPU_TILE_DOMAIN_COUNT)
        FATAL("freeing GPU tiles of unknown domain %u", (u32)domain);
    AcquireSRWLockExclusive(&g_pool.lock);
    if (g_pool.live[domain] < count) {
        u32 live = g_pool.live[domain];
        ReleaseSRWLockExclusive(&g_pool.lock);
        FATAL("freeing %u %s GPU tiles when only %u of that domain are live", count, domain_name(domain),
              live);
    }
    // The deferred-free enqueue is where the domain's live count drops: the tiles stay in `used` (and
    // now in `pending_free`) until their batch is reclaimed.
    g_pool.live[domain] -= count;
    if (g_pool.freed_count + count > g_pool.freed_capacity) {
        u32 capacity = g_pool.freed_capacity ? g_pool.freed_capacity : 4096;
        while (capacity < g_pool.freed_count + count)
            capacity *= 2;
        u32* grown = (u32*)realloc(g_pool.freed, capacity * sizeof(u32));
        if (!grown) {
            // Out of memory: nothing tracks these tiles, so stop with the lock released rather than
            // reuse tiles the GPU may still be using or wait for the GPU under a caller's lock.
            ReleaseSRWLockExclusive(&g_pool.lock);
            FATAL("out of memory freeing %u GPU texture tiles", count);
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

u32 gpu_tile_pinned_generation() {
    return (u32) * (const volatile LONG*)&g_pinned_view_gen;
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

// A slot's bits stay set until its retire point completes. Once the last bits clear, every
// placed texture on this tile has finished: requeueing it through gpu_tiles_free would
// fence it again against unrelated, possibly still unsubmitted work. Slots lock held.
static void return_completed_slot_tiles(const u32* tiles, u32 count) {
    AcquireSRWLockExclusive(&g_pool.lock);
    if (g_pool.live[GPU_TILE_DOMAIN_SLOT] < count) {
        ReleaseSRWLockExclusive(&g_pool.lock);
        FATAL("returning more slot tiles than allocated");
    }
    g_pool.live[GPU_TILE_DOMAIN_SLOT] -= count;
    bool emptied = false;
    for (u32 i = 0; i < count; i++) {
        release_tile_locked(tiles[i]);
        emptied |= g_pool.heaps[tiles[i] / GPU_TILE_HEAP_TILES].free == GPU_TILE_HEAP_TILES;
    }
    if (emptied)
        release_empty_heaps_locked(SPARE_HEAPS_PER_CLASS, false);
    ReleaseSRWLockExclusive(&g_pool.lock);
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
                return_completed_slot_tiles(freed_tiles, freed_n);
                freed_n = 0;
            }
        } else {
            slot_bucket_link_locked(idx, slot_max_free_run(st.used));
        }
    }
    if (freed_n)
        return_completed_slot_tiles(freed_tiles, freed_n);
}

// Opportunistic sweep of completed slots before the pool lock is taken: if another thread holds the
// slots lock, skip this pass (the next reclaim sweeps). Holds the slots lock across the pool's, the
// same slots->pool order gpu_slots_alloc uses.
static void reclaim_completed_slots() {
    if (!TryAcquireSRWLockExclusive(&g_slots.lock))
        return;
    reclaim_slots_locked();
    ReleaseSRWLockExclusive(&g_slots.lock);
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
    if (!gpu_tiles_alloc(GPU_TILE_DOMAIN_SLOT, 1, &tile)) {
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

static u32 slot_bits(u16 used) {
    u32 n = 0;
    while (used) {
        used &= (u16)(used - 1);
        n++;
    }
    return n;
}

void gpu_slot_usage(u64* live, u64* pending, u64* backing) {
    u64 live_bits = 0, freed_bits = 0;
    AcquireSRWLockShared(&g_slots.lock);
    for (u32 i = 0; i < g_slots.count; i++)
        live_bits += slot_bits(g_slots.tiles[i].used);
    if (g_slots.freed_capacity) {
        for (u32 i = 0; i < g_slots.freed_count; i++) {
            const FreedSlots& f =
                g_slots.freed[(g_slots.freed_head + i) & (g_slots.freed_capacity - 1)]; // ring wraps
            freed_bits += f.slots.count;
        }
    }
    // Freed slots stay marked in their tile until they are taken back, so they are still in live_bits.
    live_bits = live_bits > freed_bits ? live_bits - freed_bits : 0;
    if (live)
        *live = live_bits * GPU_SLOT_SIZE;
    if (pending)
        *pending = freed_bits * GPU_SLOT_SIZE;
    if (backing)
        *backing = (u64)g_slots.count * GPU_TILE_SIZE;
    ReleaseSRWLockShared(&g_slots.lock);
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
