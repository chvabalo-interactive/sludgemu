// Unit and D3D12 debug-layer GPU tests for sharing read-only placed textures across sRGB/UNORM
// sibling format pairs via typeless desktop backing (gpu/formats.h, format_srgb_pair_typeless).

#include <windows.h>

#include <d3d12.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/formats.h"
#include "test.h"

void test_placed_srgb() {
    struct Pair {
        DXGI_FORMAT unorm;
        DXGI_FORMAT srgb;
        DXGI_FORMAT typeless;
    };
    static const Pair k_pairs[] = {
        {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_TYPELESS},
        {DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8A8_TYPELESS},
        {DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, DXGI_FORMAT_B8G8R8X8_TYPELESS},
        {DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC1_UNORM_SRGB, DXGI_FORMAT_BC1_TYPELESS},
        {DXGI_FORMAT_BC2_UNORM, DXGI_FORMAT_BC2_UNORM_SRGB, DXGI_FORMAT_BC2_TYPELESS},
        {DXGI_FORMAT_BC3_UNORM, DXGI_FORMAT_BC3_UNORM_SRGB, DXGI_FORMAT_BC3_TYPELESS},
        {DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_BC7_UNORM_SRGB, DXGI_FORMAT_BC7_TYPELESS},
    };
    for (u32 i = 0; i < ARRAY_COUNT(k_pairs); i++) {
        CHECK(format_srgb_pair_typeless(k_pairs[i].unorm) == k_pairs[i].typeless);
        CHECK(format_srgb_pair_typeless(k_pairs[i].srgb) == k_pairs[i].typeless);
    }

    // Stand-in formats, non-sRGB formats, and already-typeless formats must return UNKNOWN.
    static const DXGI_FORMAT k_excluded[] = {
        DXGI_FORMAT_B5G6R5_UNORM,  DXGI_FORMAT_B5G5R5A1_UNORM,    DXGI_FORMAT_B4G4R4A4_UNORM,
        DXGI_FORMAT_R8G8B8A8_UINT, DXGI_FORMAT_R8G8B8A8_SNORM,    DXGI_FORMAT_BC4_UNORM,
        DXGI_FORMAT_BC5_UNORM,     DXGI_FORMAT_BC6H_UF16,         DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_D32_FLOAT,     DXGI_FORMAT_BC7_TYPELESS,      DXGI_FORMAT_R8G8B8A8_TYPELESS,
        DXGI_FORMAT_BC1_TYPELESS,  DXGI_FORMAT_B8G8R8A8_TYPELESS,
    };
    for (u32 i = 0; i < ARRAY_COUNT(k_excluded); i++)
        CHECK(format_srgb_pair_typeless(k_excluded[i]) == DXGI_FORMAT_UNKNOWN);
}

// --- Live D3D12 debug-layer GPU verification ----------------------------------------------------------

struct PlacedSrgbGpu {
    ID3D12Device10* device;
    ID3D12InfoQueue* info;
    ID3D12CommandQueue* queue;
    ID3D12CommandAllocator* allocator;
    ID3D12GraphicsCommandList7* list;
    ID3D12Fence* fence;
    u64 fence_val;
    ID3D12DescriptorHeap* srvs;
    ID3D12Heap* tile_heap;
    ID3D12Resource* upload;
};

static void ps_release(IUnknown* o) {
    if (o)
        o->Release();
}

static void ps_gpu_release(PlacedSrgbGpu& g) {
    ps_release(g.upload);
    ps_release(g.tile_heap);
    ps_release(g.srvs);
    ps_release(g.fence);
    ps_release(g.list);
    ps_release(g.allocator);
    ps_release(g.queue);
    ps_release(g.info);
    ps_release(g.device);
}

static u32 ps_debug_errors(PlacedSrgbGpu& g) {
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
            printf("placed srgb gpu: debug layer %s [%d]: %s\n",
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

static bool ps_wait_idle(PlacedSrgbGpu& g) {
    g.fence_val++;
    if (FAILED(g.queue->Signal(g.fence, g.fence_val)))
        return false;
    if (g.fence->GetCompletedValue() < g.fence_val) {
        if (FAILED(g.fence->SetEventOnCompletion(g.fence_val, nullptr)))
            return false;
    }
    return true;
}

static void ps_copy_footprint(PlacedSrgbGpu& g, ID3D12Resource* tex, DXGI_FORMAT footprint_fmt, u32 width,
                              u32 height, u32 row_pitch) {
    CHECK(SUCCEEDED(g.allocator->Reset()));
    CHECK(SUCCEEDED(g.list->Reset(g.allocator, nullptr)));
    D3D12_TEXTURE_BARRIER pre = {};
    pre.SyncBefore = D3D12_BARRIER_SYNC_NONE;
    pre.SyncAfter = D3D12_BARRIER_SYNC_COPY;
    pre.AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS;
    pre.AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST;
    pre.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
    pre.LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON;
    pre.pResource = tex;
    pre.Subresources.IndexOrFirstMipLevel = 0xFFFFFFFF;
    D3D12_BARRIER_GROUP grp = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    grp.pTextureBarriers = &pre;
    g.list->Barrier(1, &grp);

    D3D12_TEXTURE_COPY_LOCATION dst = {tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    dst.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION src = {g.upload, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    src.PlacedFootprint.Offset = 0;
    src.PlacedFootprint.Footprint = {footprint_fmt, width, height, 1, row_pitch};
    g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);

    D3D12_TEXTURE_BARRIER post = pre;
    post.SyncBefore = D3D12_BARRIER_SYNC_COPY;
    post.SyncAfter = D3D12_BARRIER_SYNC_NONE;
    post.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
    post.AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
    grp.pTextureBarriers = &post;
    g.list->Barrier(1, &grp);

    CHECK(SUCCEEDED(g.list->Close()));
    ID3D12CommandList* lists[1] = {g.list};
    g.queue->ExecuteCommandLists(1, lists);
    CHECK(ps_wait_idle(g));
}

static void ps_create_srv(PlacedSrgbGpu& g, ID3D12Resource* tex, DXGI_FORMAT fmt, u32 slot) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = fmt;
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Texture2D.MipLevels = 1;
    D3D12_CPU_DESCRIPTOR_HANDLE h = g.srvs->GetCPUDescriptorHandleForHeapStart();
    h.ptr +=
        (SIZE_T)slot * g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    g.device->CreateShaderResourceView(tex, &d, h);
}

void test_placed_srgb_gpu() {
    PlacedSrgbGpu g = {};
    ID3D12DeviceFactory* factory = nullptr;
    if (FAILED(D3D12GetInterface(CLSID_D3D12DeviceFactory, IID_PPV_ARGS(&factory)))) {
        printf("placed srgb gpu: skipped (no D3D12 device factory)\n");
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
        printf("placed srgb gpu: skipped (no D3D12 device with debug layer)\n");
        ps_gpu_release(g);
        return;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 o12 = {};
    if (FAILED(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &o12, sizeof(o12))) ||
        !o12.EnhancedBarriersSupported) {
        printf("placed srgb gpu: skipped (no enhanced barriers)\n");
        ps_gpu_release(g);
        return;
    }

    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    D3D12_DESCRIPTOR_HEAP_DESC srv_hd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8,
                                         D3D12_DESCRIPTOR_HEAP_FLAG_NONE};
    ID3D12GraphicsCommandList* base_list = nullptr;
    if (FAILED(g.device->QueryInterface(IID_PPV_ARGS(&g.info))) ||
        FAILED(g.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue))) ||
        FAILED(
            g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.allocator))) ||
        FAILED(g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.allocator, nullptr,
                                           IID_PPV_ARGS(&base_list))) ||
        FAILED(base_list->QueryInterface(IID_PPV_ARGS(&g.list))) ||
        FAILED(g.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence))) ||
        FAILED(g.device->CreateDescriptorHeap(&srv_hd, IID_PPV_ARGS(&g.srvs)))) {
        ps_release(base_list);
        CHECK(false);
        ps_gpu_release(g);
        return;
    }
    base_list->Release();
    g.list->Close();

    // 1. Every typeless family returned by format_srgb_pair_typeless() must support tiled reserved textures.
    static const DXGI_FORMAT k_typeless[] = {
        DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8X8_TYPELESS,
        DXGI_FORMAT_BC1_TYPELESS,      DXGI_FORMAT_BC2_TYPELESS,      DXGI_FORMAT_BC3_TYPELESS,
        DXGI_FORMAT_BC7_TYPELESS,
    };
    for (u32 i = 0; i < ARRAY_COUNT(k_typeless); i++) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT fs = {k_typeless[i]};
        bool tiled =
            SUCCEEDED(g.device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs))) &&
            (fs.Support2 & D3D12_FORMAT_SUPPORT2_TILED) != 0;
        if (!tiled)
            printf("placed srgb gpu: format %d lacks D3D12_FORMAT_SUPPORT2_TILED\n", (int)k_typeless[i]);
        CHECK(tiled);
    }

    D3D12_HEAP_DESC hd = {};
    hd.SizeInBytes = 16ull * 65536ull;
    hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
    CHECK(SUCCEEDED(g.device->CreateHeap(&hd, IID_PPV_ARGS(&g.tile_heap))));

    D3D12_HEAP_PROPERTIES up_hp = {D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC bd = {};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = 256ull * 256ull * 4ull;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    CHECK(SUCCEEDED(g.device->CreateCommittedResource(&up_hp, D3D12_HEAP_FLAG_NONE, &bd,
                                                      D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                      IID_PPV_ARGS(&g.upload))));
    u8* up_ptr = nullptr;
    CHECK(SUCCEEDED(g.upload->Map(0, nullptr, (void**)&up_ptr)));
    memset(up_ptr, 0x80, (usize)bd.Width);
    g.upload->Unmap(0, nullptr);
    g.info->ClearStoredMessages();

    // 2. BC7_TYPELESS reserved texture: tile map + CopyTextureRegion with BC7_UNORM and BC7_UNORM_SRGB
    // footprints + both BC7_UNORM and BC7_UNORM_SRGB SRVs on the same resource.
    ID3D12Resource* bc7_res = nullptr;
    {
        D3D12_RESOURCE_DESC td = {};
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        td.Width = 256;
        td.Height = 256;
        td.DepthOrArraySize = 1;
        td.MipLevels = 1;
        td.Format = DXGI_FORMAT_BC7_TYPELESS;
        td.SampleDesc.Count = 1;
        td.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
        CHECK(SUCCEEDED(g.device->CreateReservedResource2(&td, D3D12_BARRIER_LAYOUT_COMMON, nullptr, nullptr,
                                                          0, nullptr, IID_PPV_ARGS(&bc7_res))));
        UINT total_tiles = 0;
        g.device->GetResourceTiling(bc7_res, &total_tiles, nullptr, nullptr, nullptr, 0, nullptr);
        CHECK(total_tiles >= 1 && total_tiles <= 16);
        UINT heap_off = 0, tile_cnt = total_tiles;
        g.queue->UpdateTileMappings(bc7_res, 1, nullptr, nullptr, g.tile_heap, 1, nullptr, &heap_off,
                                    &tile_cnt, D3D12_TILE_MAPPING_FLAG_NONE);
        ps_copy_footprint(g, bc7_res, DXGI_FORMAT_BC7_UNORM, 256, 256, 64 * 16);
        ps_copy_footprint(g, bc7_res, DXGI_FORMAT_BC7_UNORM_SRGB, 256, 256, 64 * 16);
        ps_create_srv(g, bc7_res, DXGI_FORMAT_BC7_UNORM, 0);
        ps_create_srv(g, bc7_res, DXGI_FORMAT_BC7_UNORM_SRGB, 1);
    }

    // 3. R8G8B8A8_TYPELESS reserved texture: tile map + CopyTextureRegion with UNORM_SRGB footprint + both
    // SRVs.
    ID3D12Resource* rgba_res = nullptr;
    {
        D3D12_RESOURCE_DESC td = {};
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        td.Width = 128;
        td.Height = 128;
        td.DepthOrArraySize = 1;
        td.MipLevels = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
        td.SampleDesc.Count = 1;
        td.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
        CHECK(SUCCEEDED(g.device->CreateReservedResource2(&td, D3D12_BARRIER_LAYOUT_COMMON, nullptr, nullptr,
                                                          0, nullptr, IID_PPV_ARGS(&rgba_res))));
        UINT total_tiles = 0;
        g.device->GetResourceTiling(rgba_res, &total_tiles, nullptr, nullptr, nullptr, 0, nullptr);
        CHECK(total_tiles >= 1 && total_tiles <= 16);
        UINT heap_off = 4, tile_cnt = total_tiles;
        g.queue->UpdateTileMappings(rgba_res, 1, nullptr, nullptr, g.tile_heap, 1, nullptr, &heap_off,
                                    &tile_cnt, D3D12_TILE_MAPPING_FLAG_NONE);
        ps_copy_footprint(g, rgba_res, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 128, 128, 128 * 4);
        ps_create_srv(g, rgba_res, DXGI_FORMAT_R8G8B8A8_UNORM, 2);
        ps_create_srv(g, rgba_res, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 3);
    }

    // 4. 4 KiB small placement (create_small_texture path) for both BC7_TYPELESS (64x64) and
    // R8G8B8A8_TYPELESS (32x32).
    ID3D12Resource* small_bc7 = nullptr;
    ID3D12Resource* small_rgba = nullptr;
    {
        D3D12_RESOURCE_DESC1 s1 = {};
        s1.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        s1.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
        s1.Width = 64;
        s1.Height = 64;
        s1.DepthOrArraySize = 1;
        s1.MipLevels = 1;
        s1.Format = DXGI_FORMAT_BC7_TYPELESS;
        s1.SampleDesc.Count = 1;
        s1.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        D3D12_RESOURCE_ALLOCATION_INFO ai1 = g.device->GetResourceAllocationInfo2(0, 1, &s1, nullptr);
        CHECK(ai1.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT && ai1.SizeInBytes <= 65536);
        CHECK(SUCCEEDED(g.device->CreatePlacedResource2(g.tile_heap, 8ull * 65536ull, &s1,
                                                        D3D12_BARRIER_LAYOUT_COMMON, nullptr, 0, nullptr,
                                                        IID_PPV_ARGS(&small_bc7))));
        ps_create_srv(g, small_bc7, DXGI_FORMAT_BC7_UNORM, 4);
        ps_create_srv(g, small_bc7, DXGI_FORMAT_BC7_UNORM_SRGB, 5);

        D3D12_RESOURCE_DESC1 s2 = s1;
        s2.Width = 32;
        s2.Height = 32;
        s2.Format = DXGI_FORMAT_R8G8B8A8_TYPELESS;
        D3D12_RESOURCE_ALLOCATION_INFO ai2 = g.device->GetResourceAllocationInfo2(0, 1, &s2, nullptr);
        CHECK(ai2.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT && ai2.SizeInBytes <= 65536);
        CHECK(SUCCEEDED(g.device->CreatePlacedResource2(g.tile_heap, 9ull * 65536ull, &s2,
                                                        D3D12_BARRIER_LAYOUT_COMMON, nullptr, 0, nullptr,
                                                        IID_PPV_ARGS(&small_rgba))));
        ps_create_srv(g, small_rgba, DXGI_FORMAT_R8G8B8A8_UNORM, 6);
        ps_create_srv(g, small_rgba, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 7);
    }

    ps_release(small_rgba);
    ps_release(small_bc7);
    ps_release(rgba_res);
    ps_release(bc7_res);

    u32 errors = ps_debug_errors(g);
    CHECK(errors == 0);
    printf(
        "placed srgb gpu: 7 typeless formats tiled + reserved/small + UNORM/sRGB copies & SRVs, debug layer "
        "errors %u\n",
        errors);
    ps_gpu_release(g);
}
