// Tests for the placed-view reserved texture recycle pool (hle/d3d12/reserved_pool.h): CPU pool invariants
// and a live D3D12 debug-layer GPU test exercising tile map -> copy -> unmap -> recycle -> remap -> copy.

#include <windows.h>

#include <d3d12.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hle/d3d12/reserved_pool.h"
#include "test.h"

static D3D12_RESOURCE_DESC1 make_desc(u64 w, u32 h, u16 depth, u16 mips, DXGI_FORMAT fmt,
                                      D3D12_RESOURCE_DIMENSION dim = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                                      D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_RESOURCE_DESC1 d = {};
    d.Dimension = dim;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = depth;
    d.MipLevels = mips;
    d.Format = fmt;
    d.SampleDesc = {1, 0};
    d.Flags = flags;
    return d;
}

static GpuRetirePoint make_point(u64 val) {
    GpuRetirePoint pt = {};
    pt.after[0] = val;
    return pt;
}

static ID3D12Resource* fake_res(uintptr_t id) {
    return (ID3D12Resource*)(id << 4);
}

void test_reserved_pool() {
    // 1. Key equality and single-field mismatch detection across all 7 fields.
    ReservedTexKey base = reserved_tex_key_from_desc(make_desc(1024, 512, 1, 10, DXGI_FORMAT_BC7_UNORM));
    CHECK(reserved_tex_key_equal(
        base, reserved_tex_key_from_desc(make_desc(1024, 512, 1, 10, DXGI_FORMAT_BC7_UNORM))));
    CHECK(!reserved_tex_key_equal(
        base, reserved_tex_key_from_desc(make_desc(512, 512, 1, 10, DXGI_FORMAT_BC7_UNORM))));
    CHECK(!reserved_tex_key_equal(
        base, reserved_tex_key_from_desc(make_desc(1024, 256, 1, 10, DXGI_FORMAT_BC7_UNORM))));
    CHECK(!reserved_tex_key_equal(
        base, reserved_tex_key_from_desc(make_desc(1024, 512, 2, 10, DXGI_FORMAT_BC7_UNORM))));
    CHECK(!reserved_tex_key_equal(
        base, reserved_tex_key_from_desc(make_desc(1024, 512, 1, 9, DXGI_FORMAT_BC7_UNORM))));
    CHECK(!reserved_tex_key_equal(
        base, reserved_tex_key_from_desc(make_desc(1024, 512, 1, 10, DXGI_FORMAT_BC7_UNORM_SRGB))));
    CHECK(!reserved_tex_key_equal(
        base, reserved_tex_key_from_desc(
                  make_desc(1024, 512, 1, 10, DXGI_FORMAT_BC7_UNORM, D3D12_RESOURCE_DIMENSION_TEXTURE3D))));
    CHECK(!reserved_tex_key_equal(
        base, reserved_tex_key_from_desc(make_desc(1024, 512, 1, 10, DXGI_FORMAT_BC7_UNORM,
                                                   D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                                                   D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS))));

    ReservedTexPool* pool = (ReservedTexPool*)calloc(1, sizeof(ReservedTexPool));
    CHECK(pool != nullptr);

    // 2. In-flight entries stay blocked until is_ready returns true; FIFO order among ready entries.
    u64 completed = 5;
    auto is_ready = [&](const GpuRetirePoint& pt) { return pt.after[0] <= completed; };
    ID3D12Resource* evicted = nullptr;

    ReservedTexKey k1 = reserved_tex_key_from_desc(make_desc(512, 512, 1, 9, DXGI_FORMAT_BC1_UNORM));
    ReservedTexKey k2 = reserved_tex_key_from_desc(make_desc(256, 256, 1, 8, DXGI_FORMAT_BC3_UNORM));
    CHECK(reserved_pool_put(pool, k1, fake_res(1), make_point(10), 1000, is_ready, &evicted));
    CHECK(evicted == nullptr && pool->count == 1);
    CHECK(reserved_pool_put(pool, k1, fake_res(2), make_point(4), 1005, is_ready, &evicted));
    CHECK(reserved_pool_put(pool, k2, fake_res(3), make_point(3), 1010, is_ready, &evicted));
    CHECK(pool->count == 3);

    // fake_res(1) is in flight (10 > 5), so take skips it and returns ready fake_res(2).
    CHECK(reserved_pool_take(pool, k1, is_ready) == fake_res(2));
    CHECK(pool->count == 2);
    // Still in flight -> nullptr.
    CHECK(reserved_pool_take(pool, k1, is_ready) == nullptr);
    // Advance completed fence -> fake_res(1) becomes ready; k2 untouched.
    completed = 10;
    CHECK(reserved_pool_take(pool, k1, is_ready) == fake_res(1));
    CHECK(reserved_pool_take(pool, k1, is_ready) == nullptr);
    CHECK(reserved_pool_take(pool, k2, is_ready) == fake_res(3));
    CHECK(pool->count == 0);

    // 3. Capacity eviction: all in-flight -> put fails; once ready -> evicts oldest ready entry.
    completed = 0;
    for (u32 i = 0; i < RESERVED_POOL_CAPACITY; i++) {
        ReservedTexKey ki =
            reserved_tex_key_from_desc(make_desc(64 + i, 64, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM));
        CHECK(reserved_pool_put(pool, ki, fake_res(100 + i), make_point(100 + i), 2000 + i, is_ready,
                                &evicted));
        CHECK(evicted == nullptr);
    }
    CHECK(pool->count == RESERVED_POOL_CAPACITY);

    ReservedTexKey extra = reserved_tex_key_from_desc(make_desc(2048, 2048, 1, 11, DXGI_FORMAT_BC7_UNORM));
    CHECK(!reserved_pool_put(pool, extra, fake_res(9999), make_point(50), 3000, is_ready, &evicted));
    CHECK(evicted == nullptr && pool->count == RESERVED_POOL_CAPACITY);

    // Make entries 0..2 (points 100..102) ready -> oldest (fake_res(100)) is evicted.
    completed = 102;
    CHECK(reserved_pool_put(pool, extra, fake_res(9999), make_point(200), 3005, is_ready, &evicted));
    CHECK(evicted == fake_res(100) && pool->count == RESERVED_POOL_CAPACITY);

    // 4. Idle trim: only removes entries that are BOTH aged >= max_age_ms AND ready.
    ID3D12Resource* trimmed[16];
    // At now=32001 with max_age=30000: entry 1 (parked 2001, ready 101<=102) qualifies; entry 2 (parked 2002)
    // is too young; entries 3+ are not ready.
    u32 tn = reserved_pool_trim(pool, 32001, 30000, is_ready, trimmed, ARRAY_COUNT(trimmed));
    CHECK(tn == 1 && trimmed[0] == fake_res(101));
    CHECK(pool->count == RESERVED_POOL_CAPACITY - 1);

    // 5. Clear drains the rest cleanly.
    ID3D12Resource* drained[RESERVED_POOL_CAPACITY];
    u32 dn = reserved_pool_clear(pool, drained, ARRAY_COUNT(drained));
    CHECK(dn == RESERVED_POOL_CAPACITY - 1 && pool->count == 0);
    free(pool);
}

// --- Live D3D12 debug-layer GPU test -----------------------------------------------------------------

struct RpoolGpu {
    ID3D12Device10* device;
    ID3D12InfoQueue* info;
    ID3D12CommandQueue* queue;
    ID3D12CommandAllocator* allocator;
    ID3D12GraphicsCommandList7* list;
    ID3D12Fence* fence;
    ID3D12Heap* tile_heap;
    ID3D12Resource* upload;
    ID3D12Resource* readback;
};

static void rpool_rel(IUnknown* obj) {
    if (obj)
        obj->Release();
}

static void rpool_gpu_release(RpoolGpu& g) {
    rpool_rel(g.readback);
    rpool_rel(g.upload);
    rpool_rel(g.tile_heap);
    rpool_rel(g.fence);
    rpool_rel(g.list);
    rpool_rel(g.allocator);
    rpool_rel(g.queue);
    rpool_rel(g.info);
    rpool_rel(g.device);
}

static u32 rpool_debug_errors(RpoolGpu& g) {
    u32 errors = 0;
    u64 count = g.info->GetNumStoredMessages();
    for (u64 i = 0; i < count; i++) {
        SIZE_T size = 0;
        g.info->GetMessage(i, nullptr, &size);
        D3D12_MESSAGE* m = (D3D12_MESSAGE*)malloc(size);
        if (!m || FAILED(g.info->GetMessage(i, m, &size))) {
            free(m);
            continue;
        }
        bool noise = m->ID == D3D12_MESSAGE_ID_DEPRECATED_API;
        if (m->Severity <= D3D12_MESSAGE_SEVERITY_WARNING && !noise) {
            printf("reserved pool: debug layer %s [%d]: %s\n",
                   m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR ? "error" : "warning", (int)m->ID,
                   m->pDescription);
            if (m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
                errors++;
        }
        free(m);
    }
    g.info->ClearStoredMessages();
    return errors;
}

static bool rpool_wait_queue(RpoolGpu& g, u64* fence_val) {
    u64 v = ++(*fence_val);
    if (FAILED(g.queue->Signal(g.fence, v)))
        return false;
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ev)
        return false;
    g.fence->SetEventOnCompletion(v, ev);
    WaitForSingleObject(ev, 10000);
    CloseHandle(ev);
    return g.fence->GetCompletedValue() >= v;
}

static void rpool_common_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* tex) {
    D3D12_TEXTURE_BARRIER b = {};
    b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
    b.SyncAfter = D3D12_BARRIER_SYNC_COPY;
    b.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
    b.AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE;
    b.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
    b.LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON;
    b.pResource = tex;
    b.Subresources.IndexOrFirstMipLevel = 0xFFFFFFFF;
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    group.pTextureBarriers = &b;
    list->Barrier(1, &group);
}

static bool rpool_roundtrip_copy(RpoolGpu& g, ID3D12Resource* tex, u32 fill_pixel, u32* out_pixel,
                                 u64* fence_val) {
    D3D12_RESOURCE_DESC td = tex->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {};
    UINT rows = 0;
    UINT64 row_bytes = 0, total_bytes = 0;
    g.device->GetCopyableFootprints(&td, 0, 1, 0, &fp, &rows, &row_bytes, &total_bytes);

    u8* src_mem = nullptr;
    if (FAILED(g.upload->Map(0, nullptr, (void**)&src_mem)))
        return false;
    for (UINT y = 0; y < rows; y++) {
        u32* row = (u32*)(src_mem + fp.Offset + (u64)y * fp.Footprint.RowPitch);
        for (UINT x = 0; x < td.Width; x++)
            row[x] = fill_pixel;
    }
    g.upload->Unmap(0, nullptr);

    D3D12_TEXTURE_COPY_LOCATION tex_loc = {tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION up_loc = {g.upload, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    up_loc.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION rb_loc = {g.readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    rb_loc.PlacedFootprint = fp;

    g.list->CopyTextureRegion(&tex_loc, 0, 0, 0, &up_loc, nullptr);
    rpool_common_barrier(g.list, tex);
    g.list->CopyTextureRegion(&rb_loc, 0, 0, 0, &tex_loc, nullptr);
    if (FAILED(g.list->Close()))
        return false;
    ID3D12CommandList* lists[] = {g.list};
    g.queue->ExecuteCommandLists(1, lists);
    bool ok = rpool_wait_queue(g, fence_val);
    if (ok) {
        u8* dst_mem = nullptr;
        if (SUCCEEDED(g.readback->Map(0, nullptr, (void**)&dst_mem))) {
            memcpy(out_pixel, dst_mem + fp.Offset, sizeof(u32));
            g.readback->Unmap(0, nullptr);
        } else {
            ok = false;
        }
    }
    CHECK(SUCCEEDED(g.allocator->Reset()));
    CHECK(SUCCEEDED(g.list->Reset(g.allocator, nullptr)));
    return ok;
}

void test_reserved_pool_gpu() {
    RpoolGpu g = {};
    ID3D12DeviceFactory* factory = nullptr;
    if (FAILED(D3D12GetInterface(CLSID_D3D12DeviceFactory, IID_PPV_ARGS(&factory)))) {
        printf("reserved pool: skipped (no D3D12 device factory)\n");
        return;
    }
    ID3D12Debug1* debug = nullptr;
    bool ok = SUCCEEDED(factory->GetConfigurationInterface(CLSID_D3D12Debug, IID_PPV_ARGS(&debug)));
    if (ok) {
        debug->EnableDebugLayer();
        debug->Release();
        ok = SUCCEEDED(factory->CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&g.device)));
    }
    factory->Release();
    if (!ok) {
        printf("reserved pool: skipped (no D3D12 device with debug layer)\n");
        return;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 o12 = {};
    if (FAILED(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof(o))) ||
        o.TiledResourcesTier < D3D12_TILED_RESOURCES_TIER_2 ||
        FAILED(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &o12, sizeof(o12))) ||
        !o12.EnhancedBarriersSupported) {
        rpool_gpu_release(g);
        printf("reserved pool: skipped (needs tiled tier 2 + enhanced barriers)\n");
        return;
    }

    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12GraphicsCommandList* raw_list = nullptr;
    if (FAILED(g.device->QueryInterface(IID_PPV_ARGS(&g.info))) ||
        FAILED(g.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue))) ||
        FAILED(
            g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.allocator))) ||
        FAILED(g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.allocator, nullptr,
                                           IID_PPV_ARGS(&raw_list))) ||
        FAILED(raw_list->QueryInterface(IID_PPV_ARGS(&g.list))) ||
        FAILED(g.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence)))) {
        rpool_rel(raw_list);
        rpool_gpu_release(g);
        printf("reserved pool: skipped (cannot create D3D12 objects)\n");
        return;
    }
    raw_list->Release();

    // 128x128 R8G8B8A8_UNORM 1-mip reserved texture in COMMON layout.
    D3D12_RESOURCE_DESC1 d1 = make_desc(128, 128, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM);
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = d1.Dimension;
    rd.Width = d1.Width;
    rd.Height = d1.Height;
    rd.DepthOrArraySize = d1.DepthOrArraySize;
    rd.MipLevels = d1.MipLevels;
    rd.Format = d1.Format;
    rd.SampleDesc = {1, 0};
    rd.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    rd.Flags = d1.Flags;

    ID3D12Resource* tex = nullptr;
    CHECK(SUCCEEDED(g.device->CreateReservedResource2(&rd, D3D12_BARRIER_LAYOUT_COMMON, nullptr, nullptr, 0,
                                                      nullptr, IID_PPV_ARGS(&tex))));
    UINT total_tiles = 0, tiling_count = 1;
    D3D12_PACKED_MIP_INFO packed = {};
    D3D12_TILE_SHAPE shape = {};
    D3D12_SUBRESOURCE_TILING tiling = {};
    g.device->GetResourceTiling(tex, &total_tiles, &packed, &shape, &tiling_count, 0, &tiling);
    CHECK(total_tiles >= 1);

    D3D12_HEAP_DESC hd = {};
    hd.SizeInBytes = (u64)total_tiles * 2 * 65536ull;
    hd.Properties = {D3D12_HEAP_TYPE_DEFAULT};
    hd.Alignment = 65536;
    hd.Flags = D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES;
    CHECK(SUCCEEDED(g.device->CreateHeap(&hd, IID_PPV_ARGS(&g.tile_heap))));

    UINT64 buf_bytes = 0;
    g.device->GetCopyableFootprints(&rd, 0, 1, 0, nullptr, nullptr, nullptr, &buf_bytes);
    D3D12_RESOURCE_DESC bd = {};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = buf_bytes;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc = {1, 0};
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    D3D12_HEAP_PROPERTIES up_hp = {D3D12_HEAP_TYPE_UPLOAD};
    D3D12_HEAP_PROPERTIES rb_hp = {D3D12_HEAP_TYPE_READBACK};
    CHECK(SUCCEEDED(g.device->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &bd,
                                                      D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                      IID_PPV_ARGS(&g.upload))));
    CHECK(SUCCEEDED(g.device->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &bd,
                                                      D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                      IID_PPV_ARGS(&g.readback))));

    u64 fence_val = 0;
    D3D12_TILED_RESOURCE_COORDINATE coord = {0, 0, 0, 0};
    D3D12_TILE_REGION_SIZE region = {total_tiles, FALSE, 0, 0, 0};

    // Pass 1: map tiles at heap offset 0, copy 0x11223344, read back, then unmap to NULL.
    UINT offset0 = 0;
    UINT count0 = total_tiles;
    g.queue->UpdateTileMappings(tex, 1, &coord, &region, g.tile_heap, 1, nullptr, &offset0, &count0,
                                D3D12_TILE_MAPPING_FLAG_NONE);
    u32 pixel1 = 0;
    CHECK(rpool_roundtrip_copy(g, tex, 0x11223344u, &pixel1, &fence_val));
    CHECK(pixel1 == 0x11223344u);

    D3D12_TILE_RANGE_FLAGS null_flag = D3D12_TILE_RANGE_FLAG_NULL;
    g.queue->UpdateTileMappings(tex, 1, &coord, &region, nullptr, 1, &null_flag, nullptr, &count0,
                                D3D12_TILE_MAPPING_FLAG_NONE);
    CHECK(rpool_wait_queue(g, &fence_val));

    // Park in ReservedTexPool: blocked while simulated fence < retire_val, reused once reached.
    ReservedTexPool* pool = (ReservedTexPool*)calloc(1, sizeof(ReservedTexPool));
    CHECK(pool != nullptr);
    ReservedTexKey key = reserved_tex_key_from_desc(d1);
    u64 sim_completed = fence_val - 1;
    auto sim_ready = [&](const GpuRetirePoint& pt) { return pt.after[0] <= sim_completed; };
    ID3D12Resource* evicted = nullptr;
    CHECK(reserved_pool_put(pool, key, tex, make_point(fence_val), 1000, sim_ready, &evicted));
    CHECK(evicted == nullptr);
    CHECK(reserved_pool_take(pool, key, sim_ready) == nullptr);

    sim_completed = g.fence->GetCompletedValue();
    ID3D12Resource* reused = reserved_pool_take(pool, key, sim_ready);
    CHECK(reused == tex && pool->count == 0);

    // Pass 2: remap recycled texture to distinct heap tiles at offset `total_tiles`, copy 0x55667788, verify.
    UINT offset1 = total_tiles;
    g.queue->UpdateTileMappings(reused, 1, &coord, &region, g.tile_heap, 1, nullptr, &offset1, &count0,
                                D3D12_TILE_MAPPING_FLAG_NONE);
    u32 pixel2 = 0;
    CHECK(rpool_roundtrip_copy(g, reused, 0x55667788u, &pixel2, &fence_val));
    CHECK(pixel2 == 0x55667788u);

    g.queue->UpdateTileMappings(reused, 1, &coord, &region, nullptr, 1, &null_flag, nullptr, &count0,
                                D3D12_TILE_MAPPING_FLAG_NONE);
    CHECK(rpool_wait_queue(g, &fence_val));

    u32 errors = rpool_debug_errors(g);
    CHECK(errors == 0);
    printf("reserved pool: tile unmap + reuse + remap match, debug layer errors %u\n", errors);

    reused->Release();
    free(pool);
    rpool_gpu_release(g);
}
