// Console ID3D12Resource / ID3D12Resource1 / ID3D12Resource2.

#include <intrin.h>
#include <windows.h>
#include <psapi.h>
#include <stdio.h>
#include <stdlib.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/memory.h"
#include "hle/d3d12/barriers.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/depth_twins.h"
#include "hle/d3d12/placed_targets.h"
#include "hle/d3d12/reserved_pool.h"
#include "hle/d3d12/target_tiles.h"
#include "hle/d3d12/target_readback.h"
#include "hle/d3d12/texture_sync.h"
#include "hle/d3d12/d3d12_tables.h"
#include "gpu/console_layout.h"
#include "gpu/formats.h"
#include "gpu/gpu_ring.h"
#include "gpu/gpu_window.h"
#include "gpu/page_tables.h"
#include "gpu/rt_structures.h"
#include "gpu/shader_programs.h"
#include "gpu/tile_pool.h"
#include "hle/xmem/xmem.h"

static const GUID* const k_resource_iids[] = {&__uuidof(ID3D12Object),    &__uuidof(ID3D12DeviceChild),
                                              &__uuidof(ID3D12Pageable),  &__uuidof(ID3D12Resource),
                                              &__uuidof(ID3D12Resource1), &__uuidof(ID3D12Resource2)};

static void resource_destroy(void* object);
static void forget_placed_texture(ConsoleResource* r);
static void list_title_texture(ConsoleResource* r);
static ConsoleResource* find_title_backing(u64 gpu_address, const D3D12_RESOURCE_DESC1& desc, u32 swizzle);
static bool written_texture(const ConsoleResource* r);
static void add_written_texture(ConsoleResource* r);
static void forget_written_texture(ConsoleResource* r);
static void shadow_written_textures(u64 start, u64 end);
static void count_texture(ConsoleResource* r, const D3D12_RESOURCE_DESC1& desktop_desc);
static void uncount_texture(ConsoleResource* r);
static D3D12_RESOURCE_DESC desc0_from_desc1(const D3D12_RESOURCE_DESC1& d);

static const ConsoleClass k_resource_class = {"ID3D12Resource", k_resource_iids, ARRAY_COUNT(k_resource_iids),
                                              resource_destroy};

static void* const* g_resource_table = nullptr;

bool console_translate_gpu_address(u64 address, u64 size, GpuAccess access, u64* desktop_address,
                                   bool route_pin) {
    // The returned VA may be baked into state that outlives this call without a segment reference:
    // escaped disposition atomically with the exact window returned (retained until mapping change).
    GpuAddress a;
    if (!gpu_translate(address, size, access, &a, nullptr, true, false, false, nullptr, route_pin))
        return false;
    *desktop_address = a.desktop_address;
    if (!a.permanent && a.buffer)
        a.buffer->Release(); // lease consumed; the escaped baseline keeps the window mapped
    return true;
}

bool console_translate_coherent(u64 address, u64 size, u64* desktop_address) {
    GpuAddress a;
    if (!gpu_window_translate_escaped(address, size, true, &a))
        return false;
    *desktop_address = a.desktop_address;
    if (!a.permanent && a.buffer)
        a.buffer->Release(); // lease consumed; the escaped baseline keeps the window mapped
    return true;
}

// --- desktop backing ---------------------------------------------------------------------------------

// A texture couldn't be created for lack of memory: the next console_memory_check reports it.
static volatile LONG g_texture_out_of_memory; // claimed with InterlockedExchange in console_memory_check

// Console resource flags that desktop D3D12 knows; the rest describe console hardware (compression,
// tiling preferences) or are implied on desktop.
static const u32 k_desktop_resource_flags =
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE |
    D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;

// Console layouts are hardware swizzle modes; desktop picks its own.
static D3D12_TEXTURE_LAYOUT desktop_texture_layout(D3D12_TEXTURE_LAYOUT layout) {
    return layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR ? layout : D3D12_TEXTURE_LAYOUT_UNKNOWN;
}

// Console depth textures can also be written as UAVs; desktop allows one or the other. The desktop
// texture is a depth texture, its UAV layouts become common ones (console_texture_layout), and its UAV
// views go to a colour twin (console_depth_twin, see depth_twins.h).
bool console_texture_loses_uav(const D3D12_RESOURCE_DESC1& desc) {
    const u32 depth_uav =
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && (desc.Flags & depth_uav) == depth_uav;
}

// The desktop description of a console texture.
static D3D12_RESOURCE_DESC1 desktop_texture_desc(const D3D12_RESOURCE_DESC1& console, u32 first_mip) {
    D3D12_RESOURCE_DESC1 desc = console;
    desc.Alignment = 0;
    if (first_mip) { // from that mip on (see ConsoleResource::first_mip; 2D textures only)
        desc.Width = desc.Width >> first_mip ? desc.Width >> first_mip : 1;
        desc.Height = desc.Height >> first_mip ? desc.Height >> first_mip : 1;
        desc.MipLevels = (u16)(desc.MipLevels - first_mip);
    }
    desc.Format = format_desktop_target(console.Format, console.Flags);
    desc.Layout = desktop_texture_layout(desc.Layout);
    desc.Flags = (D3D12_RESOURCE_FLAGS)(desc.Flags & k_desktop_resource_flags);
    if (console_texture_loses_uav(console)) {
        LOG_W_ONCE("d3d12", "depth textures with UAV access: desktop textures are depth only, their UAV views "
                            "write colour twins copied at the title's barriers");
        desc.Flags = (D3D12_RESOURCE_FLAGS)(desc.Flags & ~D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    }
    return desc;
}

// Whether desktop D3D12 makes reserved textures of this description (with its features, which are
// asked once).
static bool reserved_texture_supported(const D3D12_RESOURCE_DESC1& desc) {
    static volatile long tier = -1;
    static volatile u8 tiled_formats[256]; // 0: not asked yet, 1: tiled, 2: not
    if (tier < 0) {
        D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
        gpu_device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof(o));
        tier = o.TiledResourcesTier;
        if (tier < D3D12_TILED_RESOURCES_TIER_2)
            LOG_W("d3d12", "the GPU's tiled resources tier is below 2: textures are created whole, and "
                           "shaders that clamp the sampled LOD don't build");
    }
    // Tier 2 reads zeros from tiles without memory and drops writes to them, which uploads rely on.
    if (tier < D3D12_TILED_RESOURCES_TIER_2 || desc.SampleDesc.Count != 1 || (u32)desc.Format >= 256)
        return false;
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
        (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D || tier < D3D12_TILED_RESOURCES_TIER_3))
        return false;
    if (!tiled_formats[desc.Format]) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT f = {desc.Format};
        bool tiled =
            SUCCEEDED(gpu_device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &f, sizeof(f))) &&
            (f.Support2 & D3D12_FORMAT_SUPPORT2_TILED);
        tiled_formats[desc.Format] = tiled ? 1 : 2;
    }
    return tiled_formats[desc.Format] == 1;
}

// --- placed-view reserved texture recycle pool -------------------------------------------------------

// Lock order: g_sync.lock, then drain_lock, then lock. lock is a leaf: no COM or GPU call runs
// under it (GetDesc, point queries, Release and gpu_retire all happen outside; drain snapshots
// under lock, queries unlocked, applies under lock). drain_lock serializes drain rounds and is
// only ever try-acquired, so a contended drain is skipped, never waited on.
static struct {
    SRWLOCK lock;
    SRWLOCK drain_lock;
    ReservedTexturePool pool;
} g_reserved_pool = {SRWLOCK_INIT, SRWLOCK_INIT, {}};

static void reserved_pool_lock_op(void* raw, bool acquire) {
    SRWLOCK* lock = (SRWLOCK*)raw;
    if (acquire)
        AcquireSRWLockExclusive(lock);
    else
        ReleaseSRWLockExclusive(lock);
}

static bool reserved_point_reached(const GpuRetirePoint& point, void*) {
    return gpu_retire_point_reached(point);
}

// One drain round if no other thread is draining. Release-list entries are proven complete
// (promoted past their retire point), so they release asynchronously with no ring wait;
// retire-list entries are aged-out pending ones released against their own points.
static void drain_reserved_pending(u64 now_ms, void** to_release, u32* rel_n, u32 rel_cap, void** to_retire,
                                   u32* ret_n, u32 ret_cap) {
    if (!TryAcquireSRWLockExclusive(&g_reserved_pool.drain_lock))
        return;
    reserved_pool_drain_pending(&g_reserved_pool.pool, now_ms, reserved_pool_lock_op, reserved_point_reached,
                                &g_reserved_pool.lock, to_release, rel_n, rel_cap, to_retire, ret_n, ret_cap);
    ReleaseSRWLockExclusive(&g_reserved_pool.drain_lock);
}

static void flush_reserved_drain_out(void** to_release, u32 rel_n, void** to_retire, u32 ret_n) {
    if (rel_n)
        gpu_release_completed((IUnknown* const*)to_release, rel_n);
    if (ret_n)
        gpu_retire_batch((IUnknown* const*)to_retire, ret_n);
}

static ID3D12Resource* acquire_reserved_texture_key(const ReservedTextureKey& key) {
    u64 now_ms = GetTickCount64();
    void* to_release[RESERVED_POOL_DRAIN_MAX];
    u32 rel_n = 0;
    void* to_retire[RESERVED_POOL_DRAIN_MAX];
    u32 ret_n = 0;

    AcquireSRWLockExclusive(&g_reserved_pool.lock);
    bool have_pending = g_reserved_pool.pool.pending_count != 0;
    ID3D12Resource* tex = (ID3D12Resource*)reserved_pool_pop_ready(&g_reserved_pool.pool, key, !have_pending);
    ReleaseSRWLockExclusive(&g_reserved_pool.lock);
    if (!tex && have_pending) {
        drain_reserved_pending(now_ms, to_release, &rel_n, ARRAY_COUNT(to_release), to_retire, &ret_n,
                               ARRAY_COUNT(to_retire));
        AcquireSRWLockExclusive(&g_reserved_pool.lock);
        tex = (ID3D12Resource*)reserved_pool_pop_ready(&g_reserved_pool.pool, key, true);
        ReleaseSRWLockExclusive(&g_reserved_pool.lock);
    }
    flush_reserved_drain_out(to_release, rel_n, to_retire, ret_n);
    return tex;
}

static ID3D12Resource* acquire_reserved_texture(const D3D12_RESOURCE_DESC1& desc) {
    ReservedTextureKey key;
    if (!reserved_texture_key_from_desc1(desc, &key))
        return nullptr;
    return acquire_reserved_texture_key(key);
}

ID3D12Resource* console_reserved_texture_acquire(const D3D12_RESOURCE_DESC& desc) {
    ReservedTextureKey key;
    if (!reserved_texture_key_from_desc(desc, &key))
        return nullptr;
    return acquire_reserved_texture_key(key);
}

void console_reserved_texture_retire(ID3D12Resource* texture, const GpuRetirePoint& point) {
    if (!texture)
        return;
    D3D12_RESOURCE_DESC d = texture->GetDesc(); // outside the pool lock
    ReservedTextureKey key;
    if (!reserved_texture_key_from_desc(d, &key)) {
        gpu_retire(texture);
        return;
    }
    u64 now_ms = GetTickCount64();
    void* to_release[RESERVED_POOL_DRAIN_MAX];
    u32 rel_n = 0;
    void* to_retire[RESERVED_POOL_DRAIN_MAX];
    u32 ret_n = 0;

    AcquireSRWLockExclusive(&g_reserved_pool.lock);
    bool many_pending = g_reserved_pool.pool.pending_count >= 128u;
    ReleaseSRWLockExclusive(&g_reserved_pool.lock);
    if (many_pending)
        drain_reserved_pending(now_ms, to_release, &rel_n, ARRAY_COUNT(to_release), to_retire, &ret_n,
                               ARRAY_COUNT(to_retire));

    void* overflow = nullptr;
    AcquireSRWLockExclusive(&g_reserved_pool.lock);
    reserved_pool_push_pending(&g_reserved_pool.pool, texture, key, point, now_ms, &overflow);
    ReleaseSRWLockExclusive(&g_reserved_pool.lock);

    flush_reserved_drain_out(to_release, rel_n, to_retire, ret_n);
    if (overflow)
        gpu_retire((IUnknown*)overflow); // the oldest pending entry, released against its own point
}

// Textures following the title's mappings get reserved desktop textures (see texture_sync): their
// tiles get VRAM only where the title mapped memory. nullptr where that can't be.
static ID3D12Resource* create_reserved_texture(ConsoleResource* r, const D3D12_RESOURCE_DESC1& desc,
                                               D3D12_BARRIER_LAYOUT layout, bool whole_fallback) {
    if (!texture_sync_tiles(r->desc) || !reserved_texture_supported(desc))
        return nullptr;
    if (r->placed_view && layout == D3D12_BARRIER_LAYOUT_COMMON) {
        if (ID3D12Resource* reused = acquire_reserved_texture(desc)) {
            r->reserved = true;
            return reused;
        }
    }
    D3D12_RESOURCE_DESC reserved = desc0_from_desc1(desc);
    reserved.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    ID3D12Resource* texture = nullptr;
    HRESULT hr = gpu_device()->CreateReservedResource2(&reserved, layout, nullptr, nullptr, 0, nullptr,
                                                       IID_PPV_ARGS(&texture));
    if (FAILED(hr)) {
        // gpu_device_lost reports a removal, so it runs on the restricted path too; only the
        // diagnostic differs (a restricted probe leaves the texture unmade, and may retry).
        bool lost = gpu_device_lost(hr);
        if (!lost && whole_fallback)
            LOG_W("d3d12",
                  "cannot create a reserved texture for 0x%llx (dim %d, %llux%ux%u, mips %u, format %d): "
                  "0x%08lx; making a whole one",
                  r->gpu_address, r->desc.Dimension, r->desc.Width, r->desc.Height, r->desc.DepthOrArraySize,
                  r->desc.MipLevels, r->desc.Format, (unsigned long)hr);
        else if (!lost)
            LOG_W_ONCE("d3d12",
                       "cannot create a reserved texture for 0x%llx (dim %d, %llux%ux%u, mips %u, format %d): "
                       "0x%08lx; leaving it unmade",
                       r->gpu_address, r->desc.Dimension, r->desc.Width, r->desc.Height,
                       r->desc.DepthOrArraySize, r->desc.MipLevels, r->desc.Format, (unsigned long)hr);
        return nullptr;
    }
    r->reserved = true;
    return texture;
}

// Whether desktop D3D12 may place a texture of desktop description `desc` at 4 KiB alignment: one slice
// of its most detailed mip fits in 16 tiles of 4 KiB in the standard tile shape for its element size.
// Asking for 4 KiB placement of any other texture is an error the debug layer reports (and the answer
// is 64 KiB anyway). Textures whose element size isn't known here pass, and the runtime decides.
static bool small_placement_possible(const D3D12_RESOURCE_DESC1& desc) {
    if (desc.SampleDesc.Count > 1 ||
        (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
        return false;
    if ((u32)desc.Format >= 116) // console and desktop numbers differ from here on (gpu/formats.h)
        return true;
    FormatInfo f = format_info(desc.Format);
    u32 bpe = f.bytes_per_element;
    if ((f.kind != FORMAT_KIND_COLOR && f.kind != FORMAT_KIND_BLOCK_COMPRESSED) || !bpe || bpe > 16 ||
        (bpe & (bpe - 1)))
        return true;
    u32 shift = 0;
    while ((1u << shift) < bpe)
        shift++;
    u64 bw = f.block_width ? f.block_width : 1, bh = f.block_height ? f.block_height : 1;
    u64 w = (desc.Width + bw - 1) / bw, h = (desc.Height + bh - 1) / bh; // in elements (blocks)
    // 4 KiB tile shapes in elements of the standard swizzle, by log2 of the element size.
    static const u8 k_tile_2d[5][2] = {{64, 64}, {64, 32}, {32, 32}, {32, 16}, {16, 16}};
    static const u8 k_tile_3d[5][3] = {{16, 16, 16}, {16, 16, 8}, {16, 8, 8}, {8, 8, 8}, {8, 8, 4}};
    u64 tiles;
    switch (desc.Dimension) {
    case D3D12_RESOURCE_DIMENSION_TEXTURE1D:
        tiles = (w * bpe + 4095) / 4096;
        break;
    case D3D12_RESOURCE_DIMENSION_TEXTURE2D: {
        const u8* t = k_tile_2d[shift];
        tiles = ((w + t[0] - 1) / t[0]) * ((h + t[1] - 1) / t[1]);
        break;
    }
    case D3D12_RESOURCE_DIMENSION_TEXTURE3D: {
        const u8* t = k_tile_3d[shift];
        tiles =
            ((w + t[0] - 1) / t[0]) * ((h + t[1] - 1) / t[1]) * ((desc.DepthOrArraySize + t[2] - 1) / t[2]);
        break;
    }
    default:
        return true;
    }
    return tiles <= 16;
}

// --- desktop allocation info cache -------------------------------------------------------------------
//
// Placed views frequently share a few hundred unique desktop texture shapes. Caching
// GetResourceAllocationInfo2 avoids repeated D3D12 runtime/driver calls on create_small_texture() and
// count_texture().
#define ALLOC_CACHE_SHARDS 16u
#define ALLOC_CACHE_SETS   16u
#define ALLOC_CACHE_WAYS   4u

struct AllocInfoKey {
    u64 alignment;
    u64 width;
    u32 dimension;
    u32 height;
    u32 format;
    u32 sample_count;
    u32 sample_quality;
    u32 layout;
    u32 flags;
    u16 depth_or_array;
    u16 mip_levels;
};

struct AllocInfoEntry {
    AllocInfoKey key;
    D3D12_RESOURCE_ALLOCATION_INFO info;
    bool valid;
};

struct alignas(64) AllocInfoShard {
    SRWLOCK lock;
    AllocInfoEntry entries[ALLOC_CACHE_SETS][ALLOC_CACHE_WAYS];
    u8 evict[ALLOC_CACHE_SETS];
};

static AllocInfoShard g_alloc_cache[ALLOC_CACHE_SHARDS];

static bool alloc_key_equal(const AllocInfoKey& a, const AllocInfoKey& b) {
    return a.alignment == b.alignment && a.width == b.width && a.dimension == b.dimension &&
           a.height == b.height && a.format == b.format && a.sample_count == b.sample_count &&
           a.sample_quality == b.sample_quality && a.layout == b.layout && a.flags == b.flags &&
           a.depth_or_array == b.depth_or_array && a.mip_levels == b.mip_levels;
}

static u64 alloc_key_hash(const AllocInfoKey& k) {
    u64 h = 0x9E3779B97F4A7C15ull;
    auto mix = [&](u64 v) {
        h ^= v;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    };
    mix(k.alignment);
    mix(k.width);
    mix(((u64)k.dimension << 32) | k.height);
    mix(((u64)k.format << 32) | ((u64)k.depth_or_array << 16) | k.mip_levels);
    mix(((u64)k.sample_count << 32) | k.sample_quality);
    mix(((u64)k.layout << 32) | k.flags);
    return h;
}

static D3D12_RESOURCE_ALLOCATION_INFO cached_allocation_info(const D3D12_RESOURCE_DESC1& desc) {
    if (desc.SamplerFeedbackMipRegion.Width || desc.SamplerFeedbackMipRegion.Height ||
        desc.SamplerFeedbackMipRegion.Depth)
        return gpu_device()->GetResourceAllocationInfo2(0, 1, &desc, nullptr);
    AllocInfoKey key = {};
    key.alignment = desc.Alignment;
    key.width = desc.Width;
    key.dimension = (u32)desc.Dimension;
    key.height = desc.Height;
    key.format = (u32)desc.Format;
    key.sample_count = desc.SampleDesc.Count;
    key.sample_quality = desc.SampleDesc.Quality;
    key.layout = (u32)desc.Layout;
    key.flags = (u32)desc.Flags;
    key.depth_or_array = desc.DepthOrArraySize;
    key.mip_levels = desc.MipLevels;

    u64 h = alloc_key_hash(key);
    AllocInfoShard& shard = g_alloc_cache[h & (ALLOC_CACHE_SHARDS - 1)];
    u32 set = (u32)((h >> 4) & (ALLOC_CACHE_SETS - 1));

    AcquireSRWLockShared(&shard.lock);
    for (u32 w = 0; w < ALLOC_CACHE_WAYS; w++) {
        const AllocInfoEntry& e = shard.entries[set][w];
        if (e.valid && alloc_key_equal(e.key, key)) {
            D3D12_RESOURCE_ALLOCATION_INFO out = e.info;
            ReleaseSRWLockShared(&shard.lock);
            return out;
        }
    }
    ReleaseSRWLockShared(&shard.lock);

    D3D12_RESOURCE_ALLOCATION_INFO info = gpu_device()->GetResourceAllocationInfo2(0, 1, &desc, nullptr);
    AcquireSRWLockExclusive(&shard.lock);
    u32 slot = ALLOC_CACHE_WAYS;
    for (u32 w = 0; w < ALLOC_CACHE_WAYS; w++) {
        const AllocInfoEntry& e = shard.entries[set][w];
        if (e.valid && alloc_key_equal(e.key, key)) {
            slot = w;
            break;
        }
        if (!e.valid && slot == ALLOC_CACHE_WAYS)
            slot = w;
    }
    if (slot == ALLOC_CACHE_WAYS)
        slot = shard.evict[set]++ & (ALLOC_CACHE_WAYS - 1);
    shard.entries[set][slot] = {key, info, true};
    ReleaseSRWLockExclusive(&shard.lock);
    return info;
}

// Textures the GPU only reads whose most detailed mip is small take 4 KiB slots of the tile pool, not a
// 64 KiB tile or more. nullptr where that can't be.
static ID3D12Resource* create_small_texture(ConsoleResource* r, const D3D12_RESOURCE_DESC1& desc,
                                            D3D12_BARRIER_LAYOUT layout) {
    if (!texture_sync_tracks(r->desc) || !small_placement_possible(desc))
        return nullptr;
    D3D12_RESOURCE_DESC1 placed = desc;
    placed.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    D3D12_RESOURCE_ALLOCATION_INFO info = cached_allocation_info(placed);
    if (info.Alignment != D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT || info.SizeInBytes > GPU_TILE_SIZE)
        return nullptr;
    GpuSlots slots;
    if (!gpu_slots_alloc(info.SizeInBytes, &slots))
        return nullptr;
    ID3D12Resource* texture = nullptr;
    HRESULT hr = gpu_device()->CreatePlacedResource2(gpu_tile_heap(slots.tile), gpu_slots_offset(slots), &placed,
                                                     layout, nullptr, 0, nullptr, IID_PPV_ARGS(&texture));
    if (FAILED(hr)) {
        gpu_slots_free(slots);
        if (!gpu_device_lost(hr))
            LOG_W_ONCE("d3d12", "cannot place a placed texture (0x%08lx); making it the usual way",
                       (unsigned long)hr);
        return nullptr;
    }
    r->slots = slots;
    return texture;
}

// --- castable formats ---------------------------------------------------------------------------------
//
// Written colour textures whose console memory never holds compression metadata get castable formats:
// every format of their element size the device views textures in (placed_target_cast_size). Views of
// placed memory reading such a texture in another format then show the texture itself (PLACED_TARGET_CAST)
// instead of a texture of their own that never sees what the GPU wrote. Only with relaxed format casting:
// without it a list can't cross format families. The lists are a function of the console description and
// the device (and of the lists desktop refused so far), so a view made before the desktop texture mostly
// agrees with how it will be created; placed_target checks the texture once it exists.

static struct {
    DXGI_FORMAT formats[5][FORMAT_CAST_LIST_MAX]; // by log2 of the element size: 1, 2, 4, 8, 16 bytes
    u32 counts[5];
    // By desktop format: desktop refused the list for a texture of it, so later ones go without (not
    // asking again for each, and views of their memory in other formats keep textures of their own).
    volatile u8 refused_format[256];
    volatile long textures;      // written textures created with their list
    volatile long refused;       // written textures desktop refused the list for (created without)
    volatile long views_refused; // views of a castable texture in a format outside its list (null views)
    volatile long srgb_typeless; // sRGB textures with UAV access created typeless (format_srgb_typeless)
} g_casts;

static void init_cast_lists() {
    if (!gpu_relaxed_format_casting()) {
        LOG_I("d3d12", "relaxed format casting: no; views of written textures in other formats keep "
                       "textures of their own");
        return;
    }
    // Every format desktop views textures in at all, not only those shaders load: a list bounds all views
    // of the texture (render target and unordered access ones too), its own format family included.
    for (u32 i = 0; i < ARRAY_COUNT(g_casts.counts); i++) {
        DXGI_FORMAT allowed[FORMAT_CAST_LIST_MAX];
        u32 n = format_cast_allow_list(1u << i, allowed, FORMAT_CAST_LIST_MAX);
        u32 kept = 0;
        for (u32 k = 0; k < n; k++)
            if (gpu_format_texture_viewable(allowed[k]))
                g_casts.formats[i][kept++] = allowed[k];
        g_casts.counts[i] = kept;
    }
    LOG_I("d3d12",
          "relaxed format casting: yes; castable formats for never-compressed written textures: "
          "%u/%u/%u/%u/%u of 1/2/4/8/16 bytes",
          g_casts.counts[0], g_casts.counts[1], g_casts.counts[2], g_casts.counts[3], g_casts.counts[4]);
}

// The castable formats of console description `desc` (count of them); nullptr for none. The texture's own
// desktop format must be listed: a texture with a list takes views only in listed formats.
static const DXGI_FORMAT* cast_list(const D3D12_RESOURCE_DESC1& desc, u32* count) {
    *count = 0;
    u32 bytes = placed_target_cast_size(desc);
    u32 index = 0;
    while (index < ARRAY_COUNT(g_casts.counts) && (1u << index) != bytes)
        index++;
    if (index == ARRAY_COUNT(g_casts.counts))
        return nullptr;
    const DXGI_FORMAT* list = g_casts.formats[index];
    DXGI_FORMAT created = format_desktop_target(desc.Format, desc.Flags);
    for (u32 i = 0; i < g_casts.counts[index]; i++) {
        if (list[i] == created) {
            *count = g_casts.counts[index];
            return list;
        }
    }
    return nullptr;
}

// The castable formats a desktop texture of console description `desc` is created with now: its list,
// unless desktop refused that list before.
static const DXGI_FORMAT* texture_casts(const D3D12_RESOURCE_DESC1& desc, u32* count) {
    const DXGI_FORMAT* list = cast_list(desc, count);
    u32 created = (u32)format_desktop_target(desc.Format, desc.Flags);
    if (list && created < ARRAY_COUNT(g_casts.refused_format) && g_casts.refused_format[created]) {
        *count = 0;
        return nullptr;
    }
    return list;
}

bool console_texture_view_listed(const ConsoleResource* r, DXGI_FORMAT view) {
    if (!r->cast_views || view == format_desktop_target(r->desc.Format, r->desc.Flags))
        return true;
    u32 count;
    const DXGI_FORMAT* list = cast_list(r->desc, &count); // the list it was created with
    for (u32 i = 0; i < count; i++)
        if (list[i] == view)
            return true;
    InterlockedIncrement(&g_casts.views_refused);
    LOG_W_ONCE(
        "d3d12",
        "view of a castable texture (format %d, flags 0x%x) in desktop format %d, which isn't one of its "
        "castable formats; writing null views",
        r->desc.Format, r->desc.Flags, view);
    return false;
}

// Desktop refuses some creations with E_INVALIDARG without saying which input it refused. Of those that may
// be, the castable formats and the clear value, the clear value goes first: without it only clears are
// slower, without the list views of other formats need textures of their own. Attempts in order; one
// naming an input the creation doesn't have is skipped.
struct CreateAttempt {
    bool casts;
    bool clear;
};

static const CreateAttempt k_create_attempts[] = {{true, true}, {true, false}, {false, true}, {false, false}};

static bool create_attempt_skipped(const CreateAttempt& a, const DXGI_FORMAT* casts,
                                   const D3D12_CLEAR_VALUE* clear) {
    return (a.casts && !casts) || (a.clear && !clear);
}

// A desktop texture for `r` was created with attempt `a`: records whether it took its castable formats.
static void note_created(ConsoleResource* r, const CreateAttempt& a, const DXGI_FORMAT* casts) {
    r->cast_views = a.casts;
    if (a.casts) {
        InterlockedIncrement(&g_casts.textures);
    } else if (casts) {
        u32 created = (u32)format_desktop_target(r->desc.Format, r->desc.Flags);
        if (created < ARRAY_COUNT(g_casts.refused_format))
            g_casts.refused_format[created] = 1;
        InterlockedIncrement(&g_casts.refused);
        LOG_W_ONCE(
            "d3d12",
            "castable formats refused for a texture of format %d (flags 0x%x); views of its memory in other "
            "formats get textures of their own",
            r->desc.Format, r->desc.Flags);
    }
}

// A desktop texture was created for `r`: counts it if it is typeless for UAV access to an sRGB format.
static void note_srgb_typeless(const ConsoleResource* r) {
    if (!format_srgb_typeless(r->desc.Format, r->desc.Flags))
        return;
    if (InterlockedIncrement(&g_casts.srgb_typeless) == 1)
        LOG_I("d3d12",
              "sRGB textures with UAV access (first: format %d, flags 0x%x) are created typeless: their UAV "
              "views write the UNORM sibling, other views keep the sRGB format",
              r->desc.Format, r->desc.Flags);
}

// Render target, depth and UAV textures over title memory get reserved desktop textures whose tiles are
// those of the memory (see target_tiles): textures the title aliases share video memory. nullptr where
// that can't be.
static ID3D12Resource* create_target_texture(ConsoleResource* r, const D3D12_RESOURCE_DESC1& desc,
                                             D3D12_BARRIER_LAYOUT layout, const D3D12_CLEAR_VALUE* clear) {
    if (!target_tiles_eligible(r) || !reserved_texture_supported(desc))
        return nullptr;
    D3D12_RESOURCE_DESC reserved = desc0_from_desc1(desc);
    reserved.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    u32 cast_count;
    const DXGI_FORMAT* casts = texture_casts(r->desc, &cast_count);
    ID3D12Resource* texture = nullptr;
    HRESULT hr = E_INVALIDARG;
    CreateAttempt made = {};
    for (u32 i = 0; i < ARRAY_COUNT(k_create_attempts) && hr == E_INVALIDARG; i++) {
        const CreateAttempt& a = k_create_attempts[i];
        if (create_attempt_skipped(a, casts, clear))
            continue;
        hr = gpu_device()->CreateReservedResource2(&reserved, layout, a.clear ? clear : nullptr, nullptr,
                                                   a.casts ? cast_count : 0, a.casts ? casts : nullptr,
                                                   IID_PPV_ARGS(&texture));
        made = a;
    }
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_W_ONCE("d3d12",
                       "cannot create a reserved render target texture (format %d, flags 0x%x): 0x%08lx; "
                       "such textures are whole",
                       desc.Format, desc.Flags, (unsigned long)hr);
        return nullptr;
    }
    if (!target_tiles_add(r, texture, desc, layout)) {
        texture->Release(); // never used
        return nullptr;
    }
    note_created(r, made, casts);
    return texture;
}

// Creates the desktop texture for `r`. With allow_whole, falls back small -> reserved -> target ->
// whole; without it, only the small/reserved attempts run and nullptr means no tiled texture could be
// made (nothing is published and no fallback state is left behind, see materialize_texture).
static ID3D12Resource* create_texture(ConsoleResource* r, bool allow_whole) {
    D3D12_RESOURCE_DESC1 desc = desktop_texture_desc(r->desc, r->first_mip);
    if (desc.Format == DXGI_FORMAT_UNKNOWN) {
        LOG_E("d3d12", "texture at 0x%llx has format %d, which desktop D3D12 has no equivalent for",
              r->gpu_address, r->desc.Format);
        return nullptr;
    }
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_CLEAR_VALUE clear_value = r->clear_value;
    clear_value.Format = format_desktop(r->clear_value.Format);
    if (desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT && r->clear_value.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP)
        clear_value.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    bool clear_allowed =
        desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    const D3D12_CLEAR_VALUE* clear = r->has_clear_value && clear_allowed ? &clear_value : nullptr;

    ID3D12Resource* texture = nullptr;
    // The layout the title's first barrier will name. A texture created undefined has no contents
    // to keep, so any layout serves.
    D3D12_BARRIER_LAYOUT layout = console_texture_layout(
        r, r->initial_layout == D3D12_BARRIER_LAYOUT_UNDEFINED ? D3D12_BARRIER_LAYOUT_COMMON
                                                               : r->initial_layout);
    texture = create_small_texture(r, desc, layout);
    if (!texture)
        texture = create_reserved_texture(r, desc, layout, allow_whole);
    if (!texture && !allow_whole)
        return nullptr;
    if (!texture)
        texture = create_target_texture(r, desc, layout, clear);
    if (texture) {
        const char* kind = r->reserved ? "reserved" : r->target ? "render target" : "small";
        gpu_set_name(texture, "%s texture at 0x%llx (dim %d, %llux%ux%u, format %d, from mip %u)", kind,
                     r->gpu_address, r->desc.Dimension, r->desc.Width,
                     r->desc.Height, r->desc.DepthOrArraySize, r->desc.Format, r->first_mip);
        note_srgb_typeless(r);
        count_texture(r, desc);
        return texture;
    }
    // The clear value only tells the driver which clears are fast; desktop is stricter about its format
    // (never typeless), so do without one it refuses (see k_create_attempts).
    u32 cast_count;
    const DXGI_FORMAT* casts = texture_casts(r->desc, &cast_count);
    HRESULT hr = E_INVALIDARG;
    CreateAttempt made = {};
    for (u32 i = 0; i < ARRAY_COUNT(k_create_attempts) && hr == E_INVALIDARG; i++) {
        const CreateAttempt& a = k_create_attempts[i];
        if (create_attempt_skipped(a, casts, clear))
            continue;
        hr = gpu_device()->CreateCommittedResource3(
            &heap, D3D12_HEAP_FLAG_NONE, &desc, layout, a.clear ? clear : nullptr, nullptr,
            a.casts ? cast_count : 0, a.casts ? casts : nullptr, IID_PPV_ARGS(&texture));
        made = a;
    }
    if (SUCCEEDED(hr) && clear && !made.clear)
        LOG_W_ONCE("d3d12", "texture clear value format %d refused; creating textures without it",
                   r->clear_value.Format);
    if (FAILED(hr)) {
        LOG_E("d3d12",
              "cannot create the desktop texture for 0x%llx (dim %d, %llux%ux%u, mips %u, format %d, "
              "flags 0x%x): 0x%08lx",
              r->gpu_address, r->desc.Dimension, r->desc.Width, r->desc.Height, r->desc.DepthOrArraySize,
              r->desc.MipLevels, r->desc.Format, r->desc.Flags, (unsigned long)hr);
        static volatile long reported = 0;
        if (hr == E_OUTOFMEMORY && log_once_flag(&reported))
            InterlockedExchange(&g_texture_out_of_memory, 1); // reported by the next check (locks are held here)
        return nullptr;
    }
    note_created(r, made, casts);
    note_srgb_typeless(r);
    count_texture(r, desc);
    gpu_set_name(texture, "%s at 0x%llx (dim %d, %llux%ux%u, format %d)",
                 r->placed_view ? "texture of placed memory" : "texture", r->gpu_address, r->desc.Dimension,
                 r->desc.Width, r->desc.Height, r->desc.DepthOrArraySize, r->desc.Format);
    return texture;
}

// The desktop texture of `r`, made under r->lock on first use: the one publication point for
// ConsoleResource::texture. The fast path's volatile read plus _ReadBarrier pairs with the
// InterlockedExchangePointer publish (a full barrier) so facts set before publication (reserved,
// target, slots) are visible to whoever sees the texture. With allow_whole=false only the
// small/reserved attempts run and failure publishes nothing (reserved/slots are set only on
// success), so a restricted probe leaves `r` clean for its ordinary materialization.
static ID3D12Resource* materialize_texture(ConsoleResource* r, bool allow_whole) {
    ID3D12Resource* texture = *(ID3D12Resource* volatile*)&r->texture;
    _ReadBarrier();
    if (texture)
        return texture;
    AcquireSRWLockExclusive(&r->lock);
    texture = r->texture;
    if (!texture) {
        texture = create_texture(r, allow_whole);
        if (texture)
            InterlockedExchangePointer((PVOID volatile*)&r->texture, texture);
    }
    ReleaseSRWLockExclusive(&r->lock);
    return texture;
}

// --- depth twins ---------------------------------------------------------------------------------------

// A committed colour texture of format `format` shaped as the depth texture `d`, created in the unordered
// access layout, which twins stay in outside copies; nullptr (logged) if it can't be made.
static ID3D12Resource* create_twin_texture(const ConsoleResource* r, const D3D12_RESOURCE_DESC& d, DXGI_FORMAT format,
                                           const char* what) {
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = d.Dimension;
    desc.Width = d.Width;
    desc.Height = d.Height;
    desc.DepthOrArraySize = d.DepthOrArraySize;
    desc.MipLevels = d.MipLevels;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    ID3D12Resource* twin = nullptr;
    HRESULT hr = gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, nullptr, nullptr, 0,
                                                        nullptr, IID_PPV_ARGS(&twin));
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_W("d3d12",
                  "cannot create the %s of the depth texture at 0x%llx (%llux%u, %u slices, %u mips, format "
                  "%d): 0x%08lx; its UAV views stay null",
                  what, r->gpu_address, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format, (unsigned long)hr);
        return nullptr;
    }
    gpu_set_name(twin, "%s of depth texture at 0x%llx (%llux%u, %u slices, format %d)", what, r->gpu_address,
                 d.Width, d.Height, d.DepthOrArraySize, r->desc.Format);
    return twin;
}

// The twins of depth texture `r` (desktop texture `depth`), always whole textures (no tiles shared with
// other textures: the title's memory holds the depth texture's contents, the twins only what UAVs wrote in
// between, see depth_twins.h): the twin of the depth texture or its depth plane, returned, and for
// depth-stencil textures r->stencil_twin and r->twin_through. nullptr if the texture gets none. r->lock held.
static ID3D12Resource* create_depth_twins(ConsoleResource* r, ID3D12Resource* depth) {
    D3D12_RESOURCE_DESC d = depth->GetDesc();
    // The console's 16-bit depth with stencil (a 24-bit stand-in on desktop): its shaders write 16-bit steps.
    bool steps = r->desc.Format == CONSOLE_FORMAT_D16_UNORM_S8_UINT ||
                 r->desc.Format == CONSOLE_FORMAT_R16_UNORM_X8_TYPELESS ||
                 r->desc.Format == CONSOLE_FORMAT_X16_TYPELESS_G8_UINT;
    DXGI_FORMAT plane_format, stencil_format;
    depth_twin_formats(d.Format, steps, &plane_format, &stencil_format);
    if (d.SampleDesc.Count > 1 || plane_format == DXGI_FORMAT_UNKNOWN) {
        static volatile long s_logged[256];
        u32 f = (u32)r->desc.Format;
        if (f < ARRAY_COUNT(s_logged) && log_once_flag(&s_logged[f]))
            LOG_W("d3d12",
                  "%s depth textures with UAV access (format %d) get no UAV twin: their UAV views stay null",
                  d.SampleDesc.Count > 1 ? "multisampled" : "such", r->desc.Format);
        return nullptr;
    }
    ID3D12Resource* twin = create_twin_texture(r, d, plane_format, "UAV twin");
    if (!twin || stencil_format == DXGI_FORMAT_UNKNOWN) {
        if (twin)
            depth_twins_count(DEPTH_TWIN_MADE);
        return twin;
    }
    // Depth with stencil: the stencil plane's twin and the buffer the planes go through.
    DepthTwinThrough layout;
    ID3D12Resource* stencil = nullptr;
    ID3D12Resource* through = nullptr;
    if (depth_twin_through_layout(gpu_device(), d, twin->GetDesc(), &layout)) {
        stencil = create_twin_texture(r, d, stencil_format, "stencil plane UAV twin");
        D3D12_RESOURCE_DESC1 b = {};
        b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        b.Width = layout.size;
        b.Height = 1;
        b.DepthOrArraySize = 1;
        b.MipLevels = 1;
        b.SampleDesc.Count = 1;
        b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        b.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS; // 24-bit depth planes converted in it
        D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
        HRESULT hr = stencil ? gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &b,
                                                                      D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr,
                                                                      0, nullptr, IID_PPV_ARGS(&through))
                             : E_FAIL;
        if (stencil && FAILED(hr) && !gpu_device_lost(hr))
            LOG_W("d3d12", "cannot create the copy buffer of the twins of the depth texture at 0x%llx (0x%08lx)",
                  r->gpu_address, (unsigned long)hr);
    } else {
        LOG_W_ONCE("d3d12", "a depth-stencil texture with UAV access has more than %u subresources a plane: "
                            "its UAV views stay null",
                   DEPTH_TWIN_THROUGH_MAX);
    }
    if (!stencil || !through) {
        gpu_retire(twin);
        gpu_retire(stencil);
        gpu_retire(through);
        return nullptr;
    }
    gpu_set_name(through, "copy buffer of the twins of depth texture at 0x%llx", r->gpu_address);
    r->stencil_twin = stencil;
    r->twin_through = through;
    depth_twins_count(DEPTH_TWIN_MADE);
    return twin;
}

ID3D12Resource* console_depth_twin(ConsoleResource* r) {
    if (!r || !console_texture_loses_uav(r->desc))
        return nullptr;
    ID3D12Resource* twin = r->depth_twin;
    if (twin || r->depth_twin_failed)
        return twin;
    u64 offset;
    ID3D12Resource* depth = console_resource_desktop(r, &offset, GPU_READ);
    if (!depth)
        return nullptr;
    AcquireSRWLockExclusive(&r->lock);
    if (!r->depth_twin && !r->depth_twin_failed) {
        twin = create_depth_twins(r, depth);
        if (twin)
            InterlockedExchangePointer((void* volatile*)&r->depth_twin, twin); // after the stencil plane's
        else
            r->depth_twin_failed = true;
    }
    twin = r->depth_twin;
    ReleaseSRWLockExclusive(&r->lock);
    return twin;
}

// Textures take what their console layout takes: titles place them in their own memory and stream
// data into them in that layout.
D3D12_RESOURCE_ALLOCATION_INFO console_resource_allocation_info(const D3D12_RESOURCE_DESC1& desc) {
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        u64 alignment = desc.Alignment ? desc.Alignment : D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        return {ALIGN_UP(desc.Width, alignment), alignment};
    }
    ConsoleTextureDesc t = {};
    t.dimension = desc.Dimension;
    t.width = desc.Width;
    t.height = desc.Height;
    t.depth_or_array_size = desc.DepthOrArraySize;
    t.mip_levels = desc.MipLevels;
    t.format = desc.Format;
    t.sample_count = desc.SampleDesc.Count;
    t.layout = desc.Layout;
    t.flags = desc.Flags;
    ConsoleTextureLayout layout;
    if (!console_texture_layout(t, &layout)) {
        LOG_E("d3d12",
              "no console layout for texture dim %d, %llux%ux%u, mips %u, format %d, layout 0x%x, flags 0x%x",
              desc.Dimension, desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format,
              desc.Layout, desc.Flags);
        return {UINT64_MAX, 0};
    }
    return {layout.size, layout.base_alignment};
}

static volatile long g_buf_map_epoch = 1;

static void on_buf_mapping_changed(const u8*, u64) {
    if (InterlockedIncrement(&g_buf_map_epoch) == 0)
        InterlockedIncrement(&g_buf_map_epoch);
}

ID3D12Resource* console_resource_desktop(ConsoleResource* r, u64* offset, GpuAccess access,
                                         bool reads_window) {
    if (r->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        u32 cur_map = (u32) * (const volatile long*)&g_buf_map_epoch;
        u32 seq1 = *(const volatile u32*)&r->buf_cache_seq;
        if (seq1 && !(seq1 & 1u)) {
            _ReadWriteBarrier();
            ID3D12Resource* res = r->buf_cache_res;
            u64 off = r->buf_cache_offset;
            u32 map_ep = r->buf_cache_map_epoch;
            u32 win_gen = r->buf_cache_win_gen;
            u32 demote_gen = r->buf_cache_demote_gen;
            bool writable = r->buf_cache_writable;
            bool pt = r->buf_cache_page_table;
            _ReadWriteBarrier();
            if (*(const volatile u32*)&r->buf_cache_seq == seq1 && map_ep == cur_map &&
                (pt ||
                 (win_gen == gpu_window_generation() && demote_gen == gpu_page_tables_demote_generation())) &&
                (access == GPU_READ || writable)) {
                *offset = off;
                return res;
            }
        }
        u32 map_before = (u32)InterlockedCompareExchange(&g_buf_map_epoch, 0, 0);
        u32 win_before = gpu_window_generation();
        u32 demote_before = gpu_page_tables_demote_generation();
        bool page_table = false;
        bool cache_took = false;
        GpuAddress a;
        bool rw = reads_window || (r->desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
        // Buffer resource owns a single lifetime-scoped view_refs pin over [gpu_address, desc.Width)
        // when served by page tables, released in resource_destroy().
        bool want_pin = !*(const volatile bool*)&r->pt_pinned;
        bool pt_pinned_now = false;
        if (!gpu_translate(r->gpu_address, r->desc.Width, access, &a, &page_table, true, rw, want_pin,
                           &pt_pinned_now, false))
            return nullptr;
        if (pt_pinned_now) {
            AcquireSRWLockExclusive(&r->lock);
            bool dup = r->pt_pinned;
            r->pt_pinned = true;
            ReleaseSRWLockExclusive(&r->lock);
            if (dup)
                gpu_page_tables_view_unpin(r->gpu_address, r->desc.Width);
        }
        if (map_before == (u32) * (const volatile long*)&g_buf_map_epoch &&
            (page_table || (win_before == gpu_window_generation() &&
                            demote_before == gpu_page_tables_demote_generation()))) {
            AcquireSRWLockExclusive(&r->lock);
            u32 seq = r->buf_cache_seq;
            r->buf_cache_seq = seq + 1;
            _ReadWriteBarrier();
            bool keep_writable = r->buf_cache_res == a.buffer && r->buf_cache_map_epoch == map_before &&
                                 r->buf_cache_page_table == page_table &&
                                 (page_table || (r->buf_cache_win_gen == win_before &&
                                                 r->buf_cache_demote_gen == demote_before));
            ID3D12Resource* old_res = r->buf_cache_res;
            bool old_leased = r->buf_cache_leased;
            r->buf_cache_res = a.buffer;
            r->buf_cache_leased = !a.permanent && a.buffer != nullptr; // cache takes ownership of a's lease
            r->buf_cache_offset = a.offset;
            r->buf_cache_gpu_va = a.buffer ? (a.desktop_address - a.offset) : 0;
            r->buf_cache_map_epoch = map_before;
            r->buf_cache_win_gen = win_before;
            r->buf_cache_demote_gen = demote_before;
            r->buf_cache_writable = (access == GPU_WRITE) || (keep_writable && r->buf_cache_writable);
            r->buf_cache_page_table = page_table;
            _ReadWriteBarrier();
            u32 done = seq + 2;
            r->buf_cache_seq = done ? done : 2;
            ReleaseSRWLockExclusive(&r->lock);
            if (old_leased && old_res && old_res != a.buffer)
                gpu_retire(old_res); // the cache's lease on the overwritten entry
            if (old_res == a.buffer && !a.permanent && a.buffer)
                a.buffer->Release(); // duplicate lease: the cache already owns one on this buffer
            cache_took = true;
        }
        if (!cache_took && !a.permanent && a.buffer)
            a.buffer->Release(); // exact window already escaped by gpu_translate(escape_window=true)
        *offset = a.offset;
        return a.buffer;
    }
    *offset = 0;
    return materialize_texture(console_resource_backing(r), true);
}

bool console_resource_buffer_cached(const ConsoleResource* r, GpuAccess access, ID3D12Resource** out_res,
                                    u64* out_offset, u64* out_gpu_va, bool* out_page_table) {
    if (!r || r->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
        return false;
    u32 cur_map = (u32) * (const volatile long*)&g_buf_map_epoch;
    u32 seq1 = *(const volatile u32*)&r->buf_cache_seq;
    if (!seq1 || (seq1 & 1u))
        return false;
    _ReadWriteBarrier();
    ID3D12Resource* res = r->buf_cache_res;
    u64 off = r->buf_cache_offset;
    u64 gpu_va = r->buf_cache_gpu_va;
    u32 map_ep = r->buf_cache_map_epoch;
    u32 win_gen = r->buf_cache_win_gen;
    u32 demote_gen = r->buf_cache_demote_gen;
    bool writable = r->buf_cache_writable;
    bool pt = r->buf_cache_page_table;
    bool leased = r->buf_cache_leased;
    _ReadWriteBarrier();
    if (*(const volatile u32*)&r->buf_cache_seq != seq1)
        return false;
    // Never hand out a private-window buffer lock-free without retaining a segment lease.
    if (!res || leased || map_ep != cur_map || (access != GPU_READ && !writable))
        return false;
    if (!pt && (win_gen != gpu_window_generation() || demote_gen != gpu_page_tables_demote_generation()))
        return false;
    *out_res = res;
    *out_offset = off;
    *out_gpu_va = gpu_va;
    *out_page_table = pt;
    return true;
}

static void resource_destroy(void* object) {
    ConsoleResource* r = (ConsoleResource*)object;
    if (r->shared_backing) {
        console_release(r->shared_backing);
        r->shared_backing = nullptr;
        return;
    }
    if (r->placed_listed)
        forget_placed_texture(r);
    if (!r->placed_view && written_texture(r))
        forget_written_texture(r);
    TextureRemoveResult rem = {TEX_TILES_NONE, false};
    if (texture_sync_tracks(r->desc))
        rem = texture_sync_remove(r);
    target_readback_forget(r);
    uncount_texture(r);
    target_tiles_remove(r);
    if (r->texture && rem.recycle) {
        if (rem.tiles == TEX_TILES_QUEUED)
            r->texture->Release(); // g_sync.removed holds its own ref until submit_tile_changes hands it to the pool
        else {
            // Nothing was mapped: the point taken now covers every submission numbered before
            // removal, which is every numbered use this texture can still have.
            GpuRetirePoint point;
            gpu_retire_point(&point);
            console_reserved_texture_retire(r->texture, point);
        }
    } else {
        gpu_retire(r->texture);
    }
    gpu_retire(r->depth_twin);
    gpu_retire(r->stencil_twin);
    if (r->buf_cache_leased && r->buf_cache_res)
        gpu_retire(r->buf_cache_res); // the cache's lease on a private window buffer
    if (r->pt_pinned)
        gpu_page_tables_view_unpin(r->gpu_address, r->desc.Width);
    gpu_retire(r->twin_through);
    gpu_slots_free(r->slots); // handed out again once the GPU is done with the texture
    if (r->owned_memory)
        xmem_free(r->owned_memory, r->owned_attributes);
}

// --- entries -----------------------------------------------------------------------------------------

D3D12_RESOURCE_DESC console_desc0_from_desc1(const D3D12_RESOURCE_DESC1& d) {
    return desc0_from_desc1(d);
}

static D3D12_RESOURCE_DESC desc0_from_desc1(const D3D12_RESOURCE_DESC1& d) {
    D3D12_RESOURCE_DESC r;
    r.Dimension = d.Dimension;
    r.Alignment = d.Alignment;
    r.Width = d.Width;
    r.Height = d.Height;
    r.DepthOrArraySize = d.DepthOrArraySize;
    r.MipLevels = d.MipLevels;
    r.Format = d.Format;
    r.SampleDesc = d.SampleDesc;
    r.Layout = d.Layout;
    r.Flags = d.Flags;
    return r;
}

// Field by field: the version-1 description's extra member starts inside the padding at the end of
// the version-0 one, so the two can't be copied as blocks.
D3D12_RESOURCE_DESC1 console_desc1_from_desc(const D3D12_RESOURCE_DESC& d) {
    D3D12_RESOURCE_DESC1 r = {};
    r.Dimension = d.Dimension;
    r.Alignment = d.Alignment;
    r.Width = d.Width;
    r.Height = d.Height;
    r.DepthOrArraySize = d.DepthOrArraySize;
    r.MipLevels = d.MipLevels;
    r.Format = d.Format;
    r.SampleDesc = d.SampleDesc;
    r.Layout = d.Layout;
    r.Flags = d.Flags;
    return r;
}

// The title's memory is the resource's memory, mapped for the CPU at the GPU address.
static HRESULT WINAPI resource_map(ConsoleResource* self, UINT subresource, const D3D12_RANGE*, void** data) {
    if (subresource != 0) {
        LOG_W("d3d12", "ID3D12Resource::Map: subresource %u not supported", subresource);
        return E_INVALIDARG;
    }
    // What the GPU writes into a texture stays in its desktop texture: the CPU reads its title memory
    // through this pointer, which passes writing the texture write back to from now on.
    const u32 written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (self->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && (self->desc.Flags & written))
        target_readback_register(self);
    if (data)
        *data = (void*)self->gpu_address;
    return S_OK;
}

static void WINAPI resource_unmap(ConsoleResource*, UINT, const D3D12_RANGE*) {}

static void WINAPI resource_get_desc(ConsoleResource* self, D3D12_RESOURCE_DESC* out) {
    *out = desc0_from_desc1(self->desc);
}

static D3D12_GPU_VIRTUAL_ADDRESS WINAPI resource_get_gpu_virtual_address(ConsoleResource* self) {
    return self->gpu_address;
}

static HRESULT WINAPI resource_get_heap_properties(ConsoleResource* self, D3D12_HEAP_PROPERTIES* properties,
                                                   D3D12_HEAP_FLAGS* flags) {
    if (properties)
        *properties = self->heap_properties;
    if (flags)
        *flags = self->heap_flags;
    return S_OK;
}

// The description with the alignment and layout the resource was placed with. Titles may make views of
// the same memory from it (views of placed memory), with other flags and formats, and those must lay the
// texture out as the resource does. A texture created without a layout reports the swizzle mode its own
// flags picked (render targets and UAVs get another one than textures only sampled).
// Struct returns go through a hidden pointer, received before the object.
static D3D12_RESOURCE_DESC* WINAPI resource_get_placement_desc_x(D3D12_RESOURCE_DESC* ret,
                                                                 ConsoleResource* self) {
    D3D12_RESOURCE_DESC d = desc0_from_desc1(self->desc);
    D3D12_RESOURCE_ALLOCATION_INFO info = console_resource_allocation_info(self->desc);
    if (info.SizeInBytes != UINT64_MAX)
        d.Alignment = info.Alignment;
    if (d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        ConsoleTextureDesc t = {};
        t.dimension = d.Dimension;
        t.width = d.Width;
        t.height = d.Height;
        t.depth_or_array_size = d.DepthOrArraySize;
        t.mip_levels = d.MipLevels;
        t.format = d.Format;
        t.sample_count = d.SampleDesc.Count;
        t.layout = d.Layout;
        t.flags = d.Flags;
        d.Layout = (D3D12_TEXTURE_LAYOUT)console_placement_layout(t);
    }
    *ret = d;
    return ret;
}

static D3D12_RESOURCE_DESC1* WINAPI resource_get_desc1(D3D12_RESOURCE_DESC1* ret, ConsoleResource* self) {
    *ret = self->desc;
    return ret;
}

// The console debug layer's checks for the resource: kept for the title to read back.
static UINT WINAPI resource_get_validation_flags_x(ConsoleResource* self) {
    return self->validation_flags;
}

static void WINAPI resource_set_validation_flags_x(ConsoleResource* self, UINT flags) {
    self->validation_flags = flags;
}

// Console titles have no protected content: no resource belongs to a protected session.
static HRESULT WINAPI resource_get_protected_resource_session(ConsoleResource*, REFIID, void** out) {
    if (out)
        *out = nullptr;
    return DXGI_ERROR_NOT_FOUND;
}

static const ConsoleEntry k_resource_impl[] = {
    CONSOLE_ENTRY(8, resource_map),
    CONSOLE_ENTRY(9, resource_unmap),
    CONSOLE_ENTRY(10, resource_get_desc),
    CONSOLE_ENTRY(11, resource_get_gpu_virtual_address),
    CONSOLE_ENTRY(12, console_resource_write_to_subresource),
    CONSOLE_ENTRY(13, console_resource_read_from_subresource),
    CONSOLE_ENTRY(14, resource_get_heap_properties),
    CONSOLE_ENTRY(15, resource_get_placement_desc_x),
    CONSOLE_ENTRY(16, resource_get_validation_flags_x),
    CONSOLE_ENTRY(17, resource_set_validation_flags_x),
    CONSOLE_ENTRY(18, resource_get_protected_resource_session),
    CONSOLE_ENTRY(19, resource_get_desc1),
};

void console_resource_init() {
    g_resource_table =
        console_build_table("ID3D12Resource", k_resource_entries, ARRAY_COUNT(k_resource_entries),
                            k_resource_impl, ARRAY_COUNT(k_resource_impl));
    init_cast_lists();
    mem_add_mapping_listener(on_buf_mapping_changed);
}

// Creates the object for a resource at `gpu_address`; the caller hands it to the title.
static ConsoleResource* new_resource(u64 gpu_address, const D3D12_RESOURCE_DESC1* desc,
                                     const D3D12_HEAP_PROPERTIES& heap, D3D12_HEAP_FLAGS heap_flags,
                                     D3D12_BARRIER_LAYOUT initial_layout, const D3D12_CLEAR_VALUE* clear,
                                     u32 first_mip = 0, bool placed_view = false, u64 known_console_bytes = 0,
                                     u32 known_swizzle = ~0u, ConsoleResource* shared_backing = nullptr) {
    ConsoleResource* r = (ConsoleResource*)console_alloc(sizeof(ConsoleResource), &k_resource_class,
                                                         g_resource_table, nullptr);
    r->desc = *desc;
    r->gpu_address = gpu_address;
    r->heap_properties = heap;
    r->heap_flags = heap_flags;
    r->initial_layout = initial_layout;
    if (clear) {
        r->has_clear_value = true;
        r->clear_value = *clear;
    }
    InitializeSRWLock(&r->lock);
    r->first_mip = first_mip;
    r->placed_view = placed_view;
    r->console_bytes = known_console_bytes;
    r->shared_backing = shared_backing;
    if (r->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        r->swizzle = known_swizzle != ~0u ? known_swizzle : placed_target_swizzle(r->desc);
        r->sync_tracks = texture_sync_tracks(r->desc);
        r->loses_uav = !r->sync_tracks && console_texture_loses_uav(r->desc);
    }
    if (placed_view)
        r->view_first_mip = 0xFFFFFFFFu;
    if (r->sync_tracks && !shared_backing)
        texture_sync_add(r);
    else if (texture_sync_traced(r->desc))
        LOG_I("d3d12", "texture trace: %p at 0x%llx isn't synced (flags 0x%x, format %d, layout 0x%x)",
              (void*)r, gpu_address, r->desc.Flags, r->desc.Format, r->desc.Layout);
    return r;
}

HRESULT console_create_committed_resource(ConsoleDevice* device, const D3D12_HEAP_PROPERTIES* heap,
                                          D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC1* desc,
                                          D3D12_BARRIER_LAYOUT initial_layout, const D3D12_CLEAR_VALUE* clear,
                                          REFIID iid, void** out) {
    if (!heap || !desc)
        return E_INVALIDARG;
    D3D12_RESOURCE_ALLOCATION_INFO info = console_resource_allocation_info(*desc);
    if (info.SizeInBytes == UINT64_MAX)
        return E_INVALIDARG;
    // CPU caching of the memory follows what the heap is for.
    bool write_combined = heap->Type == D3D12_HEAP_TYPE_UPLOAD ||
                          (heap->Type == D3D12_HEAP_TYPE_CUSTOM &&
                           heap->CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE);
    u32 object =
        (heap_flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY) ? XMEM_D3D_OBJECT_PRESENTABLE : XMEM_D3D_OBJECT_RESOURCE;
    u32 memory_type = write_combined ? XMEM_TYPE_GRAPHICS_WRITECOMBINE : XMEM_TYPE_GRAPHICS_CACHEABLE;
    u64 attributes = xmem_d3d_attributes(object, memory_type, info.SizeInBytes, info.Alignment, false);
    void* memory = xmem_alloc(info.SizeInBytes, attributes);
    if (!memory) {
        LOG_E("d3d12", "no memory for a committed resource of %llu KiB", info.SizeInBytes >> 10);
        return E_OUTOFMEMORY;
    }
    LOG_D("d3d12",
          "committed resource at %p: heap %d, heap flags 0x%x, dim %d, %llux%ux%u, mips %u, format %d, "
          "flags 0x%x",
          memory, heap->Type, heap_flags, desc->Dimension, desc->Width, desc->Height, desc->DepthOrArraySize,
          desc->MipLevels, desc->Format, desc->Flags);
    ConsoleResource* r =
        new_resource((u64)memory, desc, *heap, heap_flags, initial_layout, clear, 0, false, info.SizeInBytes);
    r->owned_memory = memory;
    r->owned_attributes = attributes;
    if (written_texture(r))
        add_written_texture(r);
    else if (texture_sync_tracks(r->desc)) // memory a released written texture may have had
        shadow_written_textures(r->gpu_address, r->gpu_address + info.SizeInBytes);
    if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) // memory a released copied-into texture had
        texture_sync_supersede(r->gpu_address, r->gpu_address + info.SizeInBytes);
    return console_return(r, iid, out);
}

HRESULT console_create_placed_resource(ConsoleDevice* device, u64 gpu_address,
                                       const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT initial_layout,
                                       const D3D12_CLEAR_VALUE* clear, REFIID iid, void** out) {
    if (!desc || !gpu_address)
        return E_INVALIDARG;
    if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && desc->Width == 0)
        return E_INVALIDARG;
    u64 pt0 = prof_enabled() ? prof_now_qpc() : 0;
    LOG_D("d3d12",
          "placed resource at 0x%llx: dim %d, %llux%ux%u, mips %u, format %d, layout 0x%x, flags 0x%x",
          gpu_address, desc->Dimension, desc->Width, desc->Height, desc->DepthOrArraySize, desc->MipLevels,
          desc->Format, desc->Layout, desc->Flags);

    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                                  D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    u64 console_bytes = 0;
    u32 swizzle = ~0u;
    ConsoleResource* backing = nullptr;
    if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        D3D12_RESOURCE_ALLOCATION_INFO info = console_resource_allocation_info(*desc);
        if (info.SizeInBytes != UINT64_MAX)
            console_bytes = info.SizeInBytes;
        if (console_bytes && texture_sync_tracks(*desc)) {
            swizzle = placed_target_swizzle(*desc);
            backing = find_title_backing(gpu_address, *desc, swizzle);
        }
    }
    ConsoleResource* r = new_resource(gpu_address, desc, heap, D3D12_HEAP_FLAG_NONE, initial_layout, clear, 0,
                                      false, console_bytes, swizzle, backing);
    if (written_texture(r)) {
        add_written_texture(r);
    } else if (texture_sync_tracks(r->desc)) {
        if (console_bytes) {
            shadow_written_textures(gpu_address, gpu_address + console_bytes);
            if (!backing)
                list_title_texture(r);
        }
    }
    // Memory a copied-into texture had holds this one now (buffers don't say so: titles place buffers over
    // whole pools to address them).
    if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && console_bytes)
        texture_sync_supersede(gpu_address, gpu_address + console_bytes);
    HRESULT hr = console_return(r, iid, out);
    if (pt0)
        prof_record(PROF_PLACED_RESOURCE, prof_qpc_to_us(prof_now_qpc() - pt0), gpu_address, "d3d12",
                    "CreatePlacedResourceX");
    return hr;
}

// --- render target, depth and UAV textures by address -----------------------------------------------
//
// The title's textures the GPU writes (and multisampled ones), which texture_sync doesn't follow: views of
// placed memory over one of them show it (see placed_targets.h).
//
// Which texture memory holds is known only from the order resources are made in. Views keep the objects
// they view (view records), so a texture the title released can outlive its memory's reuse. A texture the
// GPU only reads, made later over a written texture's memory, says the memory now holds that texture: the
// written one is shadowed, and views of its memory no longer show it. Written textures made over each
// other's memory don't shadow each other (titles alias the targets of different passes and keep using all
// of them); at one address the newest that matches a view is shown, and views more than one matches are
// counted. Buffers don't shadow: titles place buffers over whole pools to address them. Placed raw views
// can't either (a view in another description than the texture under it is aliasing as often as reuse).

struct WrittenTexture {
    u64 start;
    u64 end;                   // start plus its console size
    u64 reach;                 // the largest end of this entry and every earlier one: bounds backward scans
    u64 stencil;               // the address of its stencil plane; 0 for none
    u32 swizzle;               // placed_target_swizzle
    bool shadowed;             // a texture the GPU only reads was made over its memory since
    ConsoleResource* resource; // no reference: removed as it is destroyed
};

static struct {
    WrittenTexture* entries; // sorted by start, equal starts oldest first
    u32 count;
    u32 capacity;
    SRWLOCK lock;
} g_written = {nullptr, 0, 0, SRWLOCK_INIT};

// Views of placed memory at written textures, by how they relate, and written textures shadowed
// (console_memory_report).
static struct {
    volatile long shared;       // show the texture at their address
    volatile long cast;         // of those, through one of its castable formats
    volatile long ambiguous;    // of those, views an older texture at the address matched too
    volatile long other_format; // the same layout in a format desktop can't show it in (or not readable)
    volatile long other_shape;  // at a texture's address, described otherwise
    volatile long stencil;      // at a depth texture's stencil plane
    volatile long inside;       // inside a texture, not at its start
    volatile long shadowed;     // written textures shadowed by a texture made over their memory
} g_placed_targets;

static bool written_texture(const ConsoleResource* r) {
    return r->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && !texture_sync_tracks(r->desc);
}

// The first entry starting at `address` or later; with `after`, the first starting after it.
static u32 written_bound(u64 address, bool after) {
    u32 lo = 0, hi = g_written.count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        u64 start = g_written.entries[mid].start;
        if (start < address || (after && start == address))
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// Entries from `from` on after an insertion or removal there: their reach.
static void update_written_reach(u32 from) {
    u64 reach = from ? g_written.entries[from - 1].reach : 0;
    for (u32 i = from; i < g_written.count; i++) {
        if (g_written.entries[i].end > reach)
            reach = g_written.entries[i].end;
        g_written.entries[i].reach = reach;
    }
}

static void add_written_texture(ConsoleResource* r) {
    u64 size = r->console_bytes;
    if (!size) {
        D3D12_RESOURCE_ALLOCATION_INFO info = console_resource_allocation_info(r->desc);
        if (info.SizeInBytes == UINT64_MAX)
            return;
        size = info.SizeInBytes;
    }
    WrittenTexture e = {};
    e.start = r->gpu_address;
    e.end = r->gpu_address + size;
    e.swizzle = r->swizzle;
    e.resource = r;
    FormatKind kind = format_info(r->desc.Format).kind;
    if (kind == FORMAT_KIND_DEPTH_STENCIL) {
        ConsoleTextureDesc t = {};
        t.dimension = r->desc.Dimension;
        t.width = r->desc.Width;
        t.height = r->desc.Height;
        t.depth_or_array_size = r->desc.DepthOrArraySize;
        t.mip_levels = r->desc.MipLevels;
        t.format = r->desc.Format;
        t.sample_count = r->desc.SampleDesc.Count;
        t.layout = r->desc.Layout;
        t.flags = r->desc.Flags;
        ConsoleTextureLayout layout;
        if (console_texture_layout(t, &layout))
            for (u32 p = 0; p < layout.plane_count && p < CONSOLE_MAX_PLANES; p++)
                if (layout.planes[p].usage == CONSOLE_PLANE_STENCIL)
                    e.stencil = r->gpu_address + layout.planes[p].base_offset;
    }
    AcquireSRWLockExclusive(&g_written.lock);
    if (g_written.count == g_written.capacity) {
        u32 capacity = g_written.capacity ? g_written.capacity * 2 : 1024;
        WrittenTexture* grown = (WrittenTexture*)realloc(g_written.entries, capacity * sizeof(WrittenTexture));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_written.lock);
            LOG_E("d3d12", "out of memory tracking render target textures; views of their memory won't show them");
            return;
        }
        g_written.entries = grown;
        g_written.capacity = capacity;
    }
    u32 at = written_bound(e.start, true);
    memmove(&g_written.entries[at + 1], &g_written.entries[at], (g_written.count - at) * sizeof(WrittenTexture));
    g_written.entries[at] = e;
    g_written.count++;
    update_written_reach(at);
    ReleaseSRWLockExclusive(&g_written.lock);
}

static void forget_written_texture(ConsoleResource* r) {
    AcquireSRWLockExclusive(&g_written.lock);
    for (u32 i = written_bound(r->gpu_address, false);
         i < g_written.count && g_written.entries[i].start == r->gpu_address; i++) {
        if (g_written.entries[i].resource == r) {
            memmove(&g_written.entries[i], &g_written.entries[i + 1],
                    (g_written.count - i - 1) * sizeof(WrittenTexture));
            g_written.count--;
            update_written_reach(i);
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_written.lock);
}

// A texture the GPU only reads was made over [start, end): written textures overlapping it are shadowed.
static void shadow_written_textures(u64 start, u64 end) {
    bool logged = false;
    D3D12_RESOURCE_DESC1 seen = {};
    u64 seen_start = 0;
    AcquireSRWLockExclusive(&g_written.lock);
    for (u32 i = written_bound(end, false); i > 0 && g_written.entries[i - 1].reach > start; i--) {
        WrittenTexture& e = g_written.entries[i - 1];
        if (e.end <= start || e.shadowed)
            continue;
        e.shadowed = true;
        if (InterlockedIncrement(&g_placed_targets.shadowed) <= 8 && !logged) {
            logged = true;
            seen = e.resource->desc;
            seen_start = e.start;
        }
    }
    ReleaseSRWLockExclusive(&g_written.lock);
    if (logged)
        LOG_I("d3d12",
              "a texture made at 0x%llx..0x%llx shadows the render target texture at 0x%llx (dim %d, %llux%ux%u, "
              "format %d, flags 0x%x): views of placed memory there no longer show it",
              start, end, seen_start, seen.Dimension, seen.Width, seen.Height, seen.DepthOrArraySize, seen.Format,
              seen.Flags);
}

// The written texture a view of placed memory at `address`, described as `desc` and read in console
// format `view_format`, shows, with a reference for the caller; nullptr if none (the view gets a texture
// of its own, as before). Views at a written texture that can't show it are counted and logged.
static ConsoleResource* placed_target(u64 address, const D3D12_RESOURCE_DESC1& desc, DXGI_FORMAT view_format) {
    u32 view_swizzle = 0; // asked only if a texture starts at the address
    ConsoleResource* shown = nullptr;
    bool ambiguous = false, other = false, stencil = false, inside = false, cast = false;
    PlacedTargetMatch why = PLACED_TARGET_SAME;
    D3D12_RESOURCE_DESC1 seen = {}; // the written texture it didn't show, for the log
    u32 seen_swizzle = 0;
    AcquireSRWLockShared(&g_written.lock);
    u32 at = written_bound(address, false), end = at;
    while (end < g_written.count && g_written.entries[end].start == address)
        end++;
    if (at != end)
        view_swizzle = placed_target_swizzle(desc);
    // The newest first: creation order is all that tells which one the memory holds (see above).
    for (u32 i = end; i-- > at;) {
        const WrittenTexture& e = g_written.entries[i];
        if (e.shadowed)
            continue;
        u32 cast_count;
        const DXGI_FORMAT* casts = texture_casts(e.resource->desc, &cast_count);
        PlacedTargetMatch m = placed_target_match(e.resource->desc, desc, view_format, casts, cast_count);
        bool shows = m == PLACED_TARGET_SAME || m == PLACED_TARGET_CAST;
        if (shown) {
            ambiguous = ambiguous || shows;
            continue;
        }
        // One being destroyed (released by the title and by every view) is left to go.
        if (shows && console_try_add_ref(e.resource)) {
            shown = e.resource;
            cast = m == PLACED_TARGET_CAST;
            continue;
        }
        if (!other && !shows) {
            other = true;
            why = m;
            seen = e.resource->desc;
            seen_swizzle = e.swizzle;
        }
    }
    // None at the address: one it lies inside. Reach stops the scan where no earlier entry gets that far.
    for (u32 i = at; at == end && i > 0 && g_written.entries[i - 1].reach > address; i--) {
        const WrittenTexture& e = g_written.entries[i - 1];
        if (e.shadowed)
            continue;
        if (e.stencil == address || address < e.end) {
            stencil = e.stencil == address;
            inside = !stencil;
            seen = e.resource->desc;
            break;
        }
    }
    ReleaseSRWLockShared(&g_written.lock);

    // A cast view is valid only if the desktop texture really took its castable formats (desktop may refuse
    // them): else the view keeps a texture of its own, as without castable formats. Creating the desktop
    // texture here is what its first view would do anyway. Once desktop refused the list for a format,
    // texture_casts names none for it and the scan above passes such textures by, so this only happens to
    // the texture whose creation found out (or one that can't be created); an older texture the scan
    // skipped as ambiguous is lost for that one view.
    if (shown && cast) {
        u64 offset;
        if (!console_resource_desktop(shown, &offset, GPU_READ) || !shown->cast_views) {
            other = true;
            why = PLACED_TARGET_OTHER_FORMAT;
            seen = shown->desc;
            seen_swizzle = placed_target_swizzle(seen);
            console_release(shown);
            shown = nullptr;
            ambiguous = false;
        }
    }

    if (shown) {
        InterlockedIncrement(&g_placed_targets.shared);
        if (cast)
            InterlockedIncrement(&g_placed_targets.cast);
        if (ambiguous)
            InterlockedIncrement(&g_placed_targets.ambiguous);
    } else if (other && why == PLACED_TARGET_OTHER_SHAPE) {
        if (InterlockedIncrement(&g_placed_targets.other_shape) <= 8)
            LOG_W("d3d12",
                  "view of placed memory at 0x%llx (dim %d, %llux%ux%u, mips %u, format %d, swizzle 0x%x, flags "
                  "0x%x) describes the render target texture there (dim %d, %llux%ux%u, mips %u, format %d, "
                  "swizzle 0x%x, flags 0x%x) otherwise; it gets a texture of its own",
                  address, desc.Dimension, desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels,
                  desc.Format, view_swizzle, desc.Flags, seen.Dimension, seen.Width, seen.Height,
                  seen.DepthOrArraySize, seen.MipLevels, seen.Format, seen_swizzle, seen.Flags);
    } else if (other) {
        InterlockedIncrement(&g_placed_targets.other_format);
        // Once per pair of formats (and once for formats past the table).
        static volatile long pairs[256 * 256 / 32];
        static volatile long beyond = 0;
        u32 a = (u32)seen.Format, b = (u32)view_format;
        bool first = a < 256 && b < 256 ? !InterlockedBitTestAndSet(&pairs[(a * 256 + b) / 32], (a * 256 + b) % 32)
                                        : log_once_flag(&beyond);
        if (first)
            LOG_W("d3d12",
                  "view of placed memory at 0x%llx reads the render target texture there (format %d, flags 0x%x) "
                  "as format %d: %s; it gets a texture of its own",
                  address, seen.Format, seen.Flags, view_format,
                  why == PLACED_TARGET_STENCIL      ? "a stencil format (not supported yet)"
                  : why == PLACED_TARGET_UNREADABLE ? "the texture denies shader reads"
                                                    : "desktop can't show it so (no castable format fits)");
    } else if (stencil) {
        InterlockedIncrement(&g_placed_targets.stencil);
        LOG_W_ONCE("d3d12",
                   "views of the stencil plane of depth textures (0x%llx, format %d, viewed as %d) get textures "
                   "of their own, which don't see what the GPU writes (not supported yet)",
                   address, seen.Format, view_format);
    } else if (inside) {
        InterlockedIncrement(&g_placed_targets.inside);
    }
    return shown;
}

// --- textures of placed memory ----------------------------------------------------------------------

static struct {
    ConsoleResource** buckets; // power-of-two intrusive hash table keyed by gpu_address (r->placed_next)
    u32 bucket_mask;
    u32 count;
    SRWLOCK lock;
} g_placed = {nullptr, 0, 0, SRWLOCK_INIT};

static u32 placed_hash(u64 address, u32 mask) {
    return (u32)(((address >> 8) * 0x9E3779B97F4A7C15ull) >> 32) & mask;
}

static bool placed_grow_locked() {
    u32 cap = g_placed.buckets ? (g_placed.bucket_mask + 1) * 2 : 4096;
    ConsoleResource** nb = (ConsoleResource**)calloc(cap, sizeof(ConsoleResource*));
    if (!nb)
        return false;
    u32 mask = cap - 1;
    if (g_placed.buckets) {
        u32 old_cap = g_placed.bucket_mask + 1;
        for (u32 i = 0; i < old_cap; i++) {
            ConsoleResource* r = g_placed.buckets[i];
            while (r) {
                ConsoleResource* next = r->placed_next;
                u32 b = placed_hash(r->gpu_address, mask);
                r->placed_next = nb[b];
                nb[b] = r;
                r = next;
            }
        }
        free(g_placed.buckets);
    }
    g_placed.buckets = nb;
    g_placed.bucket_mask = mask;
    return true;
}

// Adds a texture to the table, newest first in its chain: lookups find the latest texture made over the
// memory. False if out of memory. g_placed.lock held.
static bool list_placed_locked(ConsoleResource* r) {
    if ((!g_placed.buckets || g_placed.count >= g_placed.bucket_mask + 1) && !placed_grow_locked() &&
        !g_placed.buckets)
        return false;
    u32 b = placed_hash(r->gpu_address, g_placed.bucket_mask);
    r->placed_next = g_placed.buckets[b];
    g_placed.buckets[b] = r;
    r->placed_listed = true;
    g_placed.count++;
    return true;
}

// The title's own texture that only the GPU reads joins the table: views of its memory in its description
// show it rather than a texture of their own, which would hold a second copy of the same texels (the
// title made the resource and views over the memory, or views of the same memory in other places).
static void list_title_texture(ConsoleResource* r) {
    AcquireSRWLockExclusive(&g_placed.lock);
    bool listed = list_placed_locked(r);
    ReleaseSRWLockExclusive(&g_placed.lock);
    if (!listed)
        LOG_W_ONCE("d3d12", "out of memory listing a texture for views of its memory; they get their own");
}

// Whether two descriptions lay out the same texture (the placement alignment doesn't matter). Layouts
// compare by the swizzle they resolve to: a layout left to the runtime and the one it picks (as a
// placement description reports it) are the same texture. Row-major ones also make row-major desktop
// textures, so they only match each other.
static bool same_texture(const ConsoleResource* r, const D3D12_RESOURCE_DESC1& b, u32 b_swizzle) {
    const D3D12_RESOURCE_DESC1& a = r->desc;
    return a.Dimension == b.Dimension && a.Width == b.Width && a.Height == b.Height &&
           a.DepthOrArraySize == b.DepthOrArraySize && a.MipLevels == b.MipLevels && a.Format == b.Format &&
           a.SampleDesc.Count == b.SampleDesc.Count && a.SampleDesc.Quality == b.SampleDesc.Quality &&
           a.Flags == b.Flags &&
           (a.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR) == (b.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR) &&
           r->swizzle == b_swizzle;
}

static ConsoleResource* find_title_backing(u64 gpu_address, const D3D12_RESOURCE_DESC1& desc, u32 swizzle) {
    AcquireSRWLockShared(&g_placed.lock);
    ConsoleResource* found = nullptr;
    if (g_placed.buckets) {
        for (ConsoleResource* r = g_placed.buckets[placed_hash(gpu_address, g_placed.bucket_mask)]; r;
             r = r->placed_next) {
            if (r->gpu_address != gpu_address)
                continue;
            if (!placed_resource_can_share_backing(r->placed_view, r->shared_backing != nullptr,
                                                   r->host_written, r->first_mip,
                                                   same_texture(r, desc, swizzle)))
                continue;
            if (console_try_add_ref(r)) {
                found = r;
                break;
            }
        }
    }
    ReleaseSRWLockShared(&g_placed.lock);
    return found;
}

static void forget_placed_texture(ConsoleResource* r) {
    AcquireSRWLockExclusive(&g_placed.lock);
    if (g_placed.buckets) {
        ConsoleResource** link = &g_placed.buckets[placed_hash(r->gpu_address, g_placed.bucket_mask)];
        while (*link) {
            if (*link == r) {
                *link = r->placed_next;
                r->placed_next = nullptr;
                r->placed_listed = false;
                g_placed.count--;
                break;
            }
            link = &(*link)->placed_next;
        }
    }
    ReleaseSRWLockExclusive(&g_placed.lock);
}

// The first mip a desktop texture of `desc` can start at, at most `wanted`: 2D textures only, and the
// smaller texture must be a valid desktop one (block compressed formats need whole blocks).
static u32 placed_first_mip(const D3D12_RESOURCE_DESC1& desc, u32 wanted) {
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || !desc.MipLevels)
        return 0;
    FormatInfo f = format_info(format_desktop_resource(desc.Format));
    u32 bw = f.block_width ? f.block_width : 1, bh = f.block_height ? f.block_height : 1;
    u32 k = wanted < desc.MipLevels ? wanted : desc.MipLevels - 1u;
    for (; k > 0; k--) {
        u64 w = desc.Width >> k;
        u32 h = desc.Height >> k;
        if (w && h && w % bw == 0 && h % bh == 0)
            break;
    }
    return k;
}

// Snapshots the reuse facts of a materialized `r` (callers read the published texture first):
// reserved, target and slots are set once before publication and never change afterwards, and
// sync_size is texture_sync's lock-free mirror, set at registration.
static PlacedCoarserReuse coarser_reuse_snapshot(const ConsoleResource* r) {
    PlacedCoarserReuse c = {};
    c.placed_view = r->placed_view;
    c.reserved = r->reserved;
    c.target = r->target != nullptr;
    c.slot_count = r->slots.count;
    c.depth_or_array = r->desc.DepthOrArraySize;
    c.gpu_address = r->gpu_address;
    c.sync_size = r->sync_size;
    c.tile_size = GPU_TILE_SIZE;
    return c;
}

// Whether a finer-mip texture may be reused for a coarser-mip view, as far as g_placed.lock allows
// deciding it. Called under the lock, so it reads only construction-published facts (desc, first_mip,
// placed_view, gpu_address) plus the published texture pointer: no driver query
// (reserved_texture_supported) and no unpublished desktop facts. An already-materialized texture
// (view-owned or title-owned alike) is decided by its actual backing here. An unmaterialized one is
// only a candidate on the initial shared search (allow_unmaterialized), when it is a title texture
// that could take reserved sync tiles -- texture_sync_tiles is a pure function of the description
// (and the tile queue's existence) -- and verify_coarser_reuse then decides it on the actuals.
static bool coarser_mip_candidate(const ConsoleResource* r, bool allow_unmaterialized) {
    bool has_tex = *(ID3D12Resource* const volatile*)&r->texture != nullptr;
    _ReadBarrier();
    if (has_tex)
        return placed_texture_reusable_for_coarser_mip(coarser_reuse_snapshot(r));
    return allow_unmaterialized && !r->placed_view && texture_sync_tiles(r->desc);
}

// Decides coarser-mip reuse of an unmaterialized candidate `r` (reference held) after materializing
// it outside g_placed.lock with only the small/reserved attempts (materialize_texture). Had
// reserved creation failed, nothing is published and this rejects without ever making the whole
// texture the prediction-only check would have pinned; the caller then takes the ordinary fresh
// miss path. The candidate's first_mip stays strictly below the wanted one, so texture_srv's
// relative MostDetailedMip adjustment (wanted - r->first_mip) cannot underflow.
static bool verify_coarser_reuse(ConsoleResource* r, u32 wanted_first_mip) {
    if (r->first_mip >= wanted_first_mip)
        return false;
    if (!materialize_texture(r, false))
        return false;
    return placed_texture_reusable_for_coarser_mip(coarser_reuse_snapshot(r));
}

static ConsoleResource* find_placed_locked(u64 gpu_address, const D3D12_RESOURCE_DESC1& desc, u32 first_mip,
                                           u32* desc_swizzle, bool* have_swizzle, bool allow_unmaterialized,
                                           ConsoleResource** to_release, u32 release_cap, u32* rel_n) {
    *rel_n = 0;
    if (!g_placed.buckets)
        return nullptr;
    ConsoleResource* best = nullptr;
    for (ConsoleResource* r = g_placed.buckets[placed_hash(gpu_address, g_placed.bucket_mask)]; r;
         r = r->placed_next) {
        if (r->gpu_address != gpu_address)
            continue;
        if (!*have_swizzle) {
            *desc_swizzle = placed_target_swizzle(desc);
            *have_swizzle = true;
        }
        // One being destroyed (its last slot was just rewritten) is left to go.
        if (!same_texture(r, desc, *desc_swizzle))
            continue;
        if (r->first_mip == first_mip) {
            if ((!best || *rel_n < release_cap) && console_try_add_ref(r)) {
                if (best)
                    to_release[(*rel_n)++] = best;
                return r;
            }
        } else if (r->first_mip < first_mip && coarser_mip_candidate(r, allow_unmaterialized)) {
            if ((!best || r->first_mip > best->first_mip) && (!best || *rel_n < release_cap) &&
                console_try_add_ref(r)) {
                if (best)
                    to_release[(*rel_n)++] = best;
                best = r;
            }
        }
    }
    return best;
}

ConsoleResource* console_placed_texture(u64 gpu_address, const D3D12_RESOURCE_DESC1& desc, u32 wanted_first_mip,
                                        DXGI_FORMAT view_format) {
    if (!gpu_address)
        return nullptr;
    // The GPU writes the contents of render target memory into the render target's desktop texture only.
    ConsoleResource* target = placed_target(gpu_address, desc, view_format);
    if (target)
        return target;
    // Likewise a texture of the title's GPU copies wrote: its memory never saw what they wrote.
    target = texture_sync_host_written_at(gpu_address, desc, view_format);
    if (target)
        return target;
    u32 first_mip = placed_first_mip(desc, wanted_first_mip);
    u32 desc_swizzle = 0;
    bool have_swizzle = false;
    ConsoleResource* to_release[8];
    u32 rel_n = 0;
    AcquireSRWLockShared(&g_placed.lock);
    ConsoleResource* best = find_placed_locked(gpu_address, desc, first_mip, &desc_swizzle, &have_swizzle, true,
                                               to_release, ARRAY_COUNT(to_release), &rel_n);
    ReleaseSRWLockShared(&g_placed.lock);
    for (u32 i = 0; i < rel_n; i++)
        console_release(to_release[i]);
    if (best && best->first_mip != first_mip && !verify_coarser_reuse(best, first_mip)) {
        // The unmaterialized candidate did not materialize as a reusable tiled texture (its
        // reserved creation failed or made a backing the predicate rejects): release it and take
        // the ordinary fresh miss path below.
        console_release(best);
        best = nullptr;
    }
    if (best) {
        // A new view may follow new contents in the memory, unless GPU copies wrote the texture: its
        // memory holds what was there before them (texture_sync_host_written).
        if (!best->host_written)
            texture_sync_mark_resource(best, TEX_MARK_PLACED, true);
        return best;
    }

    D3D12_RESOURCE_ALLOCATION_INFO info = console_resource_allocation_info(desc);
    if (info.SizeInBytes == UINT64_MAX)
        return nullptr;
    if (!have_swizzle) {
        desc_swizzle = placed_target_swizzle(desc);
        have_swizzle = true;
    }

    // Create the resource (and register it in texture_sync) outside g_placed.lock so misses never block
    // concurrent placed-texture hits behind g_sync.lock during texture_sync_submit.
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                                  D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    ConsoleResource* fresh =
        new_resource(gpu_address, &desc, heap, D3D12_HEAP_FLAG_NONE, D3D12_BARRIER_LAYOUT_COMMON, nullptr,
                     first_mip, true, info.SizeInBytes, desc_swizzle);

    // Double-check under the exclusive lock, atomically with listing `fresh` (so two misses cannot
    // both list): only exact matches and already-published safe backing count here
    // (allow_unmaterialized=false) -- nothing is materialized under this lock.
    AcquireSRWLockExclusive(&g_placed.lock);
    best = find_placed_locked(gpu_address, desc, first_mip, &desc_swizzle, &have_swizzle, false, to_release,
                              ARRAY_COUNT(to_release), &rel_n);
    if (best) {
        ReleaseSRWLockExclusive(&g_placed.lock);
        for (u32 i = 0; i < rel_n; i++)
            console_release(to_release[i]);
        console_release(fresh);
        if (!best->host_written)
            texture_sync_mark_resource(best, TEX_MARK_PLACED, true);
        return best;
    }
    if (!list_placed_locked(fresh)) {
        ReleaseSRWLockExclusive(&g_placed.lock);
        console_release(fresh);
        LOG_E("d3d12", "out of memory tracking textures of placed memory");
        return nullptr;
    }
    ReleaseSRWLockExclusive(&g_placed.lock);
    return fresh;
}

u32 console_placed_copy_targets(const ConsoleResource* written, ConsoleResource** out, u32 capacity) {
    written = console_resource_backing(written);
    if (!g_placed.count)
        return 0;
    ConsoleResource* found[16];
    u32 count = 0;
    u32 written_swizzle = written->swizzle;
    AcquireSRWLockShared(&g_placed.lock);
    if (g_placed.buckets) {
        for (ConsoleResource* r = g_placed.buckets[placed_hash(written->gpu_address, g_placed.bucket_mask)];
             r && count < capacity && count < ARRAY_COUNT(found); r = r->placed_next) {
            if (r != written && r->gpu_address == written->gpu_address &&
                placed_copy_compatible(written->desc, written_swizzle, r->desc, r->swizzle) &&
                console_try_add_ref(r))
                found[count++] = r;
        }
    }
    ReleaseSRWLockShared(&g_placed.lock);
    // Desktop textures made outside the lock (creation takes the texture's own): one that can't be made
    // gets no copy.
    u32 kept = 0;
    for (u32 i = 0; i < count; i++) {
        u64 offset;
        if (console_resource_desktop(found[i], &offset, GPU_WRITE))
            out[kept++] = found[i];
        else
            console_release(found[i]);
    }
    return kept;
}

// --- memory accounting -------------------------------------------------------------------------------
//
// Desktop textures are memory on top of the title's own, which holds the same contents in console
// layout. Each is counted by what it backs; reports compare that to the title memory the textures
// describe (aliased textures share it) and to how much of it the title has mapped.

#define TEXTURE_REPORT_STEP MiB(256)

enum TextureKind { TEXTURE_WRITTEN, TEXTURE_SAMPLED, TEXTURE_PLACED_VIEW, TEXTURE_KIND_COUNT };

static const char* const k_texture_kind_names[TEXTURE_KIND_COUNT] = {
    "render target, depth and UAV textures", "sampled textures", "textures of placed views"};

static struct {
    ConsoleResource** live; // resources with a desktop texture (ConsoleResource::texture_index)
    u32 count;
    u32 capacity;
    u64 bytes;       // their desktop size (reserved ones' tiles are the tile pool's)
    u64 next_report; // the next high of `bytes` and tiles that logs a report
    SRWLOCK lock;
} g_textures = {nullptr, 0, 0, 0, TEXTURE_REPORT_STEP, SRWLOCK_INIT};

static TextureKind texture_kind(const ConsoleResource* r) {
    const u32 written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (r->placed_view)
        return TEXTURE_PLACED_VIEW;
    return (r->desc.Flags & written) ? TEXTURE_WRITTEN : TEXTURE_SAMPLED;
}

// Counts the desktop texture just created for `r`.
static void count_texture(ConsoleResource* r, const D3D12_RESOURCE_DESC1& desktop_desc) {
    // Reserved textures take tiles, which the tile pool counts (and target_tiles, for render targets).
    D3D12_RESOURCE_ALLOCATION_INFO desktop = {};
    if (r->slots.count)
        desktop.SizeInBytes = (u64)r->slots.count * GPU_SLOT_SIZE;
    else if (!r->reserved && !r->target)
        desktop = cached_allocation_info(desktop_desc);
    u64 console_bytes = r->console_bytes;
    if (!console_bytes)
        console_bytes = console_resource_allocation_info(r->desc).SizeInBytes;
    AcquireSRWLockExclusive(&g_textures.lock);
    if (g_textures.count == g_textures.capacity) {
        u32 capacity = g_textures.capacity ? g_textures.capacity * 2 : 1024;
        ConsoleResource** grown =
            (ConsoleResource**)realloc(g_textures.live, capacity * sizeof(ConsoleResource*));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_textures.lock);
            return; // left out of the reports
        }
        g_textures.live = grown;
        g_textures.capacity = capacity;
    }
    r->texture_counted = true;
    r->texture_index = g_textures.count;
    r->desktop_bytes = desktop.SizeInBytes;
    r->console_bytes = console_bytes;
    g_textures.live[g_textures.count++] = r;
    g_textures.bytes += desktop.SizeInBytes;
    ReleaseSRWLockExclusive(&g_textures.lock);
}

// --- diagnostic counters ------------------------------------------------------------------------------
//
// Exact counters, one line per source, so a crash log shows what memory looked like in the last 10 s.
// Each source is asked on its own and says `unavailable` when it doesn't answer, rather than reading as
// zero bytes. This is not the report: it never walks the textures, and it runs on its own throttle so it
// is seen between high-water marks too.

#define MEMORY_COUNTERS_INTERVAL_MS 10000

static volatile LONG64 g_memory_counters_due_ms; // GetTickCount64() of the next sample

static void console_memory_counters() {
    s64 now = (s64)GetTickCount64();
    s64 due = g_memory_counters_due_ms;
    if (now < due ||
        InterlockedCompareExchange64(&g_memory_counters_due_ms, now + MEMORY_COUNTERS_INTERVAL_MS, due) != due)
        return;

    GpuVideoMemory video = {};
    bool have_video = gpu_video_memory(&video);
    if (have_video)
        LOG_I("d3d12",
              "memory counters: adapter budget: local %llu B used of %llu B, shared %llu B used of %llu B",
              video.local_usage, video.local_budget, video.shared_usage, video.shared_budget);
    else
        LOG_I("d3d12", "memory counters: adapter budget: unavailable (QueryVideoMemoryInfo failed)");
    // Over the dynamic local budget: keep no empty spare heaps beyond what live owners hold. The sample
    // above is the one already taken for the counters, so the trim doesn't add a query.
    if (have_video && video.local_budget && video.local_usage > video.local_budget)
        gpu_tiles_trim_empty(video);

    PROCESS_MEMORY_COUNTERS_EX process = {};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&process, sizeof(process)))
        LOG_I("d3d12",
              "memory counters: this process: private commit %llu B, working set %llu B (peak %llu B)",
              (u64)process.PrivateUsage, (u64)process.WorkingSetSize, (u64)process.PeakWorkingSetSize);
    else
        LOG_I("d3d12", "memory counters: this process: unavailable (GetProcessMemoryInfo failed)");

    PERFORMANCE_INFORMATION system = {};
    if (K32GetPerformanceInfo(&system, sizeof(system)))
        LOG_I("d3d12", "memory counters: system: commit %llu B of %llu B limit, %llu B RAM available",
              (u64)system.CommitTotal * system.PageSize, (u64)system.CommitLimit * system.PageSize,
              (u64)system.PhysicalAvailable * system.PageSize);
    else
        LOG_I("d3d12", "memory counters: system: unavailable (GetPerformanceInfo failed)");

    // The pool's `used` still counts tiles that were freed but not handed back, and tiles the texture
    // sync has unmapped but not returned; what owners hold is used - pending free, minus the deferred
    // unmaps for textures. "held" is what live owners were given, not what is resident.
    GpuTilePoolStats tiles = {};
    u64 deferred = 0;
    u32 bad_class = 2;
    bool tiles_ok = texture_sync_tile_usage(&tiles, &deferred);
    if (!tiles_ok)
        bad_class = GPU_TILE_TEXTURE; // bad pending count: never report clamped stats as valid
    else
        tiles_ok = gpu_tile_pool_stats_consistent(tiles, &bad_class);
    // Check the invariants before subtracting, so a raced snapshot reports unavailable instead of a
    // wrapped figure.
    u64 pinned_held = 0, texture_held = 0;
    if (tiles_ok) {
        pinned_held = (u64)(tiles.used[GPU_TILE_PINNED] - tiles.pending_free[GPU_TILE_PINNED]) * GPU_TILE_SIZE;
        texture_held = (u64)(tiles.used[GPU_TILE_TEXTURE] - tiles.pending_free[GPU_TILE_TEXTURE]) * GPU_TILE_SIZE;
        if (deferred > texture_held) {
            tiles_ok = false;
            bad_class = GPU_TILE_TEXTURE;
        }
    }
    if (!tiles_ok)
        LOG_W("d3d12", "memory counters: tiles: unavailable (pool snapshot inconsistent in class %u)", bad_class);
    else
        LOG_I("d3d12",
              "memory counters: tiles: pinned held %llu B, texture held %llu B (excluding %llu B deferred "
              "unmaps); pending free %llu B pinned / %llu B texture; capacity %llu B pinned / %llu B texture",
              pinned_held, texture_held - deferred, deferred,
              (u64)tiles.pending_free[GPU_TILE_PINNED] * GPU_TILE_SIZE,
              (u64)tiles.pending_free[GPU_TILE_TEXTURE] * GPU_TILE_SIZE,
              (u64)tiles.capacity[GPU_TILE_PINNED] * GPU_TILE_SIZE,
              (u64)tiles.capacity[GPU_TILE_TEXTURE] * GPU_TILE_SIZE);

    // Heap turnover: what the pool created and gave back, and what budget trims did. A trim-retired
    // heap appears in "released after view" only once the view unmapped it, so retired > released +
    // view-released is the retirements still waiting. Churn is a delta of `made` across samples.
    GpuTileHeapStats heap_stats = {};
    gpu_tile_heap_stats(&heap_stats);
    LOG_I("d3d12",
          "memory counters: tile heaps: made %u pinned / %u texture, released %u / %u; trims %u: "
          "retired %u / %u (released at once %u / %u, after view %u / %u); frame read: %u heaps live, "
          "%u tiles taken, %u heaps retired, %u heaps released",
          heap_stats.made[GPU_TILE_PINNED], heap_stats.made[GPU_TILE_TEXTURE],
          heap_stats.released[GPU_TILE_PINNED], heap_stats.released[GPU_TILE_TEXTURE], heap_stats.trims,
          heap_stats.trim_retired[GPU_TILE_PINNED], heap_stats.trim_retired[GPU_TILE_TEXTURE],
          heap_stats.trim_released[GPU_TILE_PINNED], heap_stats.trim_released[GPU_TILE_TEXTURE],
          heap_stats.trim_view_released[GPU_TILE_PINNED], heap_stats.trim_view_released[GPU_TILE_TEXTURE],
          tiles.frame_read_heaps, tiles.frame_read_taken, heap_stats.frame_read_retired,
          heap_stats.frame_read_released);

    // Over the same valid local budget the trim answers: ask the page tables to pack frame-read tiles into
    // whole empty heaps, so their backing can go back. Only whole-heap slack is requested: taken tiles may
    // be spread over the live frame-read heaps, so ceil(taken / heap tiles) of them may be partly used.
    // Pressure gone (or no valid budget) cancels a request a previous sample left pending.
    if (have_video && video.local_budget && video.local_usage > video.local_budget) {
        u32 taken_heaps = (tiles.frame_read_taken + GPU_TILE_HEAP_TILES - 1) / GPU_TILE_HEAP_TILES;
        u32 heaps = tiles.frame_read_heaps > taken_heaps ? tiles.frame_read_heaps - taken_heaps : 0;
        gpu_page_tables_request_pack(heaps);
    } else {
        gpu_page_tables_request_pack(0);
    }

    u64 slot_live = 0, slot_pending = 0, slot_backing = 0;
    gpu_slot_usage(&slot_live, &slot_pending, &slot_backing);
    LOG_I("d3d12",
          "memory counters: 4 KiB slots: %llu B held, %llu B pending free, on %llu B of pinned tiles (not "
          "extra)",
          slot_live, slot_pending, slot_backing);

    PageTableUsage page_tables = {};
    gpu_page_tables_usage(&page_tables);
    LOG_I("d3d12",
          "memory counters: page tables: %llu B of tiles (%llu B frames, %llu B other memory, %llu B "
          "unmapped); %llu tiles copied back, %llu returned; logical-zero entries: %llu active, %llu "
          "promotions",
          page_tables.tiles, page_tables.frame_tiles, page_tables.other_tiles, page_tables.unmapped,
          page_tables.downloads, page_tables.returned, page_tables.deferred_zero_pages,
          page_tables.promotions);

    TargetTileUsage targets = {};
    target_tiles_usage(&targets);
    LOG_I("d3d12",
          "memory counters: render target tiles: %u textures, %llu B shared through title memory, %llu B "
          "their own, %llu B as textures of their own",
          targets.textures, targets.shared, targets.own, targets.referenced);
}

void console_memory_check() {
    mem_audit_report_if_due(false);
    console_memory_counters();
    u64 tiles = 0, tile_heaps = 0;
    gpu_tile_usage(&tiles, &tile_heaps);
    AcquireSRWLockShared(&g_textures.lock);
    bool high = g_textures.bytes + tiles >= g_textures.next_report;
    ReleaseSRWLockShared(&g_textures.lock);
    bool report = false;
    if (high) {
        gpu_tile_usage(&tiles, &tile_heaps); // fresher sample for the exclusive recheck below
        AcquireSRWLockExclusive(&g_textures.lock);
        u64 total = g_textures.bytes + tiles;
        report = total >= g_textures.next_report;
        if (report)
            g_textures.next_report = ALIGN_DOWN(total, TEXTURE_REPORT_STEP) + TEXTURE_REPORT_STEP;
        ReleaseSRWLockExclusive(&g_textures.lock);
    }
    // One atomic claim: concurrent checks (the tile-queue path now runs unlocked) neither report
    // the same failure twice nor clear a failure set between their read and write.
    if (InterlockedExchange(&g_texture_out_of_memory, 0)) {
        console_memory_report("out of memory");
    } else if (report) {
        console_memory_report("new high");
    }
}

static void uncount_texture(ConsoleResource* r) {
    if (!r->texture_counted)
        return;
    AcquireSRWLockExclusive(&g_textures.lock);
    ConsoleResource* last = g_textures.live[--g_textures.count];
    g_textures.live[r->texture_index] = last;
    last->texture_index = r->texture_index;
    g_textures.bytes -= r->desktop_bytes;
    ReleaseSRWLockExclusive(&g_textures.lock);
}

struct TextureSpan {
    u64 start;
    u64 end;
    u64 desktop_bytes;
    TextureKind kind;
};

static int compare_spans(const void* a, const void* b) {
    const TextureSpan* x = (const TextureSpan*)a;
    const TextureSpan* y = (const TextureSpan*)b;
    if (x->kind != y->kind)
        return x->kind < y->kind ? -1 : 1;
    return x->start < y->start ? -1 : x->start > y->start ? 1 : 0;
}

// Mapped bytes of [start, end), in 64 KiB steps (titles map texture memory in 64 KiB pages).
static u64 mapped_bytes(u64 start, u64 end) {
    u64 mapped = 0;
    for (u64 at = start; at < end;) {
        u64 next = ALIGN_DOWN(at, KiB(64)) + KiB(64);
        u64 piece_end = next < end ? next : end;
        if (mem_is_mapped((const void*)at, piece_end - at))
            mapped += piece_end - at;
        at = piece_end;
    }
    return mapped;
}

// Frames of physical memory under [start, end) not counted in `seen` yet: counts them there and in
// `distinct`, and in `earlier` those `before` holds (frames under textures of another kind).
static void count_frames(u64 start, u64 end, u64* seen, const u64* before, u64* distinct, u64* earlier) {
    const u32 batch = 256;
    u64 pfns[batch];
    for (u64 at = ALIGN_DOWN(start, MEM_PAGE_SIZE); at < end;) {
        u64 left = (end - at + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT;
        u32 n = left < batch ? (u32)left : batch;
        if (!mem_frames_at((const void*)at, n, pfns)) { // not one placeholder range: page by page
            for (u32 k = 0; k < n; k++)
                if (!mem_frames_at((const void*)(at + ((u64)k << MEM_PAGE_SHIFT)), 1, &pfns[k]))
                    pfns[k] = MEM_INVALID_PFN;
        }
        for (u32 k = 0; k < n; k++) {
            if (pfns[k] == MEM_INVALID_PFN)
                continue;
            u64 id = pfns[k] >> MEM_PAGE_NUMBER_SHIFT;
            if (seen[id / 64] & (1ull << (id % 64)))
                continue;
            seen[id / 64] |= 1ull << (id % 64);
            (*distinct)++;
            if (before[id / 64] & (1ull << (id % 64)))
                (*earlier)++;
        }
        at += (u64)n << MEM_PAGE_SHIFT;
    }
}

void console_memory_report(const char* why) {
    AcquireSRWLockShared(&g_textures.lock);
    u32 count = g_textures.count;
    u64 total = g_textures.bytes;
    TextureSpan* spans = (TextureSpan*)malloc((count ? count : 1) * sizeof(TextureSpan));
    for (u32 i = 0; spans && i < count; i++) {
        const ConsoleResource* r = g_textures.live[i];
        spans[i] = {r->gpu_address, r->gpu_address + r->console_bytes, r->desktop_bytes, texture_kind(r)};
    }
    ReleaseSRWLockShared(&g_textures.lock);

    GpuVideoMemory video = {};
    gpu_video_memory(&video);
    u64 tiles = 0, tile_heaps = 0;
    gpu_tile_usage(&tiles, &tile_heaps);
    PROCESS_MEMORY_COUNTERS_EX process = {};
    K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&process, sizeof(process));
    PERFORMANCE_INFORMATION system = {};
    K32GetPerformanceInfo(&system, sizeof(system));
    u64 chunk_windows = 0, block_windows = 0, replaced_windows = 0;
    gpu_window_usage(&chunk_windows, &block_windows, &replaced_windows);
    PageTableUsage page_tables = {};
    gpu_page_tables_usage(&page_tables);
    TargetTileUsage targets = {};
    target_tiles_usage(&targets);
    GpuRingUsage rings = {};
    gpu_ring_usage(&rings);
    u64 chunks = (u64)mem_physical_chunks_created() * MEM_CHUNK_SIZE;
    LOG_I("d3d12",
          "memory (%s): whole desktop textures %llu MiB, tiles %llu MiB (heaps %llu MiB); VRAM %llu of %llu "
          "MiB, shared %llu of %llu MiB; title physical memory %llu of %llu MiB used; commit %llu MiB",
          why, total >> 20, tiles >> 20, tile_heaps >> 20, video.local_usage >> 20, video.local_budget >> 20,
          video.shared_usage >> 20, video.shared_budget >> 20,
          (mem_physical_used_pages() << MEM_PAGE_SHIFT) >> 20,
          (mem_physical_total_pages() << MEM_PAGE_SHIFT) >> 20, (u64)process.PrivateUsage >> 20);
    LOG_I(
        "d3d12",
        "memory:   system: commit %llu of %llu MiB, %llu MiB RAM free; this process: private %llu MiB "
        "(VRAM is charged here too), working set %llu MiB; physical memory chunks %llu MiB (%llu MiB bound); "
        "GPU windows over chunks %llu MiB, over other memory %llu MiB (+%llu MiB replaced); page tables %llu "
        "MiB of tiles, %llu pages copied back (frames %llu MiB, other memory %llu MiB, mapped nowhere "
        "%llu MiB; %llu pages copied back once mapped nowhere)",
        (u64)system.CommitTotal * system.PageSize >> 20, (u64)system.CommitLimit * system.PageSize >> 20,
        (u64)system.PhysicalAvailable * system.PageSize >> 20, (u64)process.PrivateUsage >> 20,
        (u64)process.WorkingSetSize >> 20, chunks >> 20, (mem_physical_bound_pages() << MEM_PAGE_SHIFT) >> 20,
        chunk_windows >> 20, block_windows >> 20, replaced_windows >> 20, page_tables.tiles >> 20,
        page_tables.downloads, page_tables.frame_tiles >> 20, page_tables.other_tiles >> 20,
        page_tables.unmapped >> 20, page_tables.returned);

    // Where the counters come from. VRAM: whole textures, tile heaps and the rest (rings, descriptor
    // heaps, the driver's). Shared memory is mostly windows, heaps opened over title memory, which pin it
    // but charge no commit of their own; the rest is system memory heaps of ours (upload rings) or of the
    // driver (also VRAM it moved out under pressure). Private bytes hold VRAM and those heaps too; the
    // rest is plain CPU memory, the title's and ours. Physical memory chunks and title GPU memory
    // (sections) are charged to the system, not the process. Rings count their retired buffers until the
    // GPU and the lists holding them let go.
    u64 windows = chunk_windows + block_windows + replaced_windows;
    u64 vram_known = total + tile_heaps;
    u64 vram_other = video.local_usage > vram_known ? video.local_usage - vram_known : 0;
    u64 shared_other = video.shared_usage > windows ? video.shared_usage - windows : 0;
    u64 gpu_charged = video.local_usage + shared_other;
    u64 cpu_private = (u64)process.PrivateUsage > gpu_charged ? (u64)process.PrivateUsage - gpu_charged : 0;
    LOG_I("d3d12",
          "memory:   by consumer: VRAM %llu MiB = whole textures %llu + tile heaps %llu (page tables "
          "%llu, render targets %llu) + other %llu (rings %llu, %llu of them retired); shared %llu MiB = "
          "windows over title memory %llu + other heaps %llu (upload rings %llu, %llu of them retired); "
          "private %llu MiB = VRAM + other heaps + CPU memory %llu; outside the process: physical memory "
          "chunks %llu, title GPU memory windowed %llu",
          video.local_usage >> 20, total >> 20, tile_heaps >> 20, page_tables.tiles >> 20,
          (targets.shared + targets.own) >> 20, vram_other >> 20, rings.local >> 20,
          rings.local_retired >> 20, video.shared_usage >> 20, windows >> 20, shared_other >> 20,
          rings.upload >> 20, rings.upload_retired >> 20, (u64)process.PrivateUsage >> 20, cpu_private >> 20,
          chunks >> 20, block_windows >> 20);
    {
        u64 rec_live = 0, rec_hw = 0;
        u64 rec_bytes = console_descriptor_records_bytes(&rec_live, &rec_hw);
        u32 alloc_n = 0, alloc_desktop = 0, rep_n = 0, prog_n = 0;
        u64 alloc_scratch = 0, alloc_upload = 0;
        u64 rep_lazy = 0, rep_nonlazy = 0;
        u64 dxil_owned = 0, prog_code = 0;
        console_command_allocator_usage(&alloc_n, &alloc_desktop, &alloc_scratch, &alloc_upload);
        gpu_window_replaced_stats(&rep_n, &rep_lazy, &rep_nonlazy);
        shader_programs_memory_usage(&prog_n, &dxil_owned, &prog_code);
        LOG_I("d3d12", "memory:   view records %llu MiB of chunks (live %llu, high-water %llu)",
              (unsigned long long)(rec_bytes >> 20), (unsigned long long)rec_live,
              (unsigned long long)rec_hw);
        u64 tex_used = 0, tex_reserved = 0;
        u32 tex_reclaimed = 0;
        gpu_tile_class_usage(&tex_used, &tex_reserved, &tex_reclaimed);
        LOG_I("d3d12",
              "memory:   details: allocators %u (desktop %u, scratch %llu MiB VRAM, upload %llu MiB shared); "
              "replaced windows kept (escaped) %u (lazy %llu MiB, non-lazy %llu MiB); "
              "shaders %u (owned DXIL %llu MiB, guest code %llu MiB); "
              "tex tiles %llu / %llu MiB (reclaimed %u heaps)",
              alloc_n, alloc_desktop, (unsigned long long)(alloc_scratch >> 20),
              (unsigned long long)(alloc_upload >> 20), rep_n, (unsigned long long)(rep_lazy >> 20),
              (unsigned long long)(rep_nonlazy >> 20), prog_n, (unsigned long long)(dxil_owned >> 20),
              (unsigned long long)(prog_code >> 20),
              (unsigned long long)(tex_used >> 20), (unsigned long long)(tex_reserved >> 20), tex_reclaimed);
        u64 rp_hits, rp_misses, rp_ret, rp_prom, rp_evr, rp_evp;
        u32 rp_ready, rp_pend;
        AcquireSRWLockExclusive(&g_reserved_pool.lock);
        rp_hits = g_reserved_pool.pool.hits;
        rp_misses = g_reserved_pool.pool.misses;
        rp_ready = g_reserved_pool.pool.ready_count;
        rp_pend = g_reserved_pool.pool.pending_count;
        rp_ret = g_reserved_pool.pool.retired;
        rp_prom = g_reserved_pool.pool.promoted;
        rp_evr = g_reserved_pool.pool.evicted_ready;
        rp_evp = g_reserved_pool.pool.evicted_pending;
        ReleaseSRWLockExclusive(&g_reserved_pool.lock);
        if (rp_ret || rp_hits || rp_misses) {
            LOG_I("d3d12",
                  "memory:   reserved texture pool: %llu hits / %llu misses (ready %u, pending %u, retired "
                  "%llu, promoted %llu, evicted %llu/%llu)",
                  (unsigned long long)rp_hits, (unsigned long long)rp_misses, rp_ready, rp_pend,
                  (unsigned long long)rp_ret, (unsigned long long)rp_prom, (unsigned long long)rp_evr,
                  (unsigned long long)rp_evp);
        }
    }
    LOG_I("d3d12",
          "memory:   render target tiles: %u/%u active textures; %llu MiB shared through title memory + %llu "
          "MiB their own; %llu MiB as textures of their own; acceleration structures %llu MiB",
          targets.active, targets.textures, targets.shared >> 20, targets.own >> 20, targets.referenced >> 20,
          rt_structures_bytes() >> 20);
    LOG_I("d3d12",
          "memory:   views of placed memory at render target, depth and UAV textures (so far): %ld show the "
          "texture (%ld through castable formats, %ld matched an older one too), %ld at one in a format it "
          "can't be shown in, %ld at one described otherwise, %ld at a stencil plane, %ld inside one; %ld "
          "textures shadowed; castable written textures %ld (%ld refused the list), views refused by a "
          "list %ld; sRGB textures made typeless for UAV access %ld",
          g_placed_targets.shared, g_placed_targets.cast, g_placed_targets.ambiguous,
          g_placed_targets.other_format, g_placed_targets.other_shape, g_placed_targets.stencil,
          g_placed_targets.inside, g_placed_targets.shadowed, g_casts.textures, g_casts.refused,
          g_casts.views_refused, g_casts.srgb_typeless);
    if (!spans)
        return;

    // Per kind: what the desktop textures take, the title memory they describe, how much of that is
    // distinct (aliased textures share it), how much the title has mapped and the frames of physical
    // memory under it, counted once however many addresses show them (and how many of those are under
    // textures of a kind listed before).
    u64 words = (mem_physical_total_pages() + 63) / 64;
    u64* seen = (u64*)calloc(words * 2, sizeof(u64));
    u64* before = seen ? seen + words : nullptr;
    qsort(spans, count, sizeof(TextureSpan), compare_spans);
    for (u32 i = 0; i < count;) {
        TextureKind kind = spans[i].kind;
        u32 textures = 0;
        u64 desktop = 0, console = 0, distinct = 0, mapped = 0, bound = 0, frames = 0, earlier = 0;
        u64 run_start = spans[i].start, run_end = spans[i].start;
        for (; i < count && spans[i].kind == kind; i++) {
            textures++;
            desktop += spans[i].desktop_bytes;
            console += spans[i].end - spans[i].start;
            if (spans[i].start > run_end) {
                distinct += run_end - run_start;
                mapped += mapped_bytes(run_start, run_end);
                bound += mem_physical_bound_pages_at((const void*)run_start, run_end - run_start);
                if (seen)
                    count_frames(run_start, run_end, seen, before, &frames, &earlier);
                run_start = spans[i].start;
            }
            run_end = spans[i].end > run_end ? spans[i].end : run_end;
        }
        distinct += run_end - run_start;
        mapped += mapped_bytes(run_start, run_end);
        bound += mem_physical_bound_pages_at((const void*)run_start, run_end - run_start);
        if (seen) {
            count_frames(run_start, run_end, seen, before, &frames, &earlier);
            for (u64 w = 0; w < words; w++) {
                before[w] |= seen[w];
                seen[w] = 0;
            }
        }
        LOG_I("d3d12",
              "memory:   %s: %u, %llu MiB as whole desktop textures; %llu MiB of title memory, %llu MiB "
              "distinct, %llu MiB mapped (%llu MiB bound to system memory); %llu MiB of distinct frames "
              "(%llu MiB also under textures above)",
              k_texture_kind_names[kind], textures, desktop >> 20, console >> 20, distinct >> 20,
              mapped >> 20, (bound << MEM_PAGE_SHIFT) >> 20, (frames << MEM_PAGE_SHIFT) >> 20,
              (earlier << MEM_PAGE_SHIFT) >> 20);
    }
    free(seen);
    free(spans);
}
