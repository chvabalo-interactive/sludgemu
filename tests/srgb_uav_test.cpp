// sRGB textures with UAV access (gpu/formats.h, format_srgb_typeless) on the GPU, under the debug layer: the
// texture is created in the format the layer picks (typeless), takes an sRGB shader resource view, an sRGB
// render target view and a UAV view in the format the layer rewrites UAV views to (UNORM); a UAV clear stores
// the value as UNORM, a render target clear through the sRGB view stores it encoded, and the debug layer
// reports nothing.

#include <windows.h>

#include <d3d12.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/formats.h"
#include "hle/d3d12/command_fixups.h"
#include "hle/fidelityfx/texture_handoff.h"
#include "test.h"

// The device factory and debug class ids are defined by depth_twins_test.cpp (initguid.h there).

#define SRGB_SIZE 16

struct SrgbGpu {
    ID3D12Device10* device;
    ID3D12InfoQueue* info;
    ID3D12CommandQueue* queue;
    ID3D12CommandAllocator* allocator;
    ID3D12GraphicsCommandList7* list;
    ID3D12Fence* fence;
    ID3D12DescriptorHeap* visible; // shader visible: the UAV for its clear, the SRV
    ID3D12DescriptorHeap* cpu;     // the UAV again (clears take both), the RTV
    ID3D12DescriptorHeap* rtvs;
    ID3D12Resource* texture;
    ID3D12Resource* readback;
};

static void srgb_release(IUnknown* object) {
    if (object)
        object->Release();
}

static void srgb_gpu_release(SrgbGpu& g) {
    srgb_release(g.readback);
    srgb_release(g.texture);
    srgb_release(g.rtvs);
    srgb_release(g.cpu);
    srgb_release(g.visible);
    srgb_release(g.fence);
    srgb_release(g.list);
    srgb_release(g.allocator);
    srgb_release(g.queue);
    srgb_release(g.info);
    srgb_release(g.device);
}

// A device with the debug layer of its own; false with a reason where that can't be.
static bool srgb_gpu_init(SrgbGpu& g, const char** why) {
    memset(&g, 0, sizeof(g));
    ID3D12DeviceFactory* factory = nullptr;
    if (FAILED(D3D12GetInterface(CLSID_D3D12DeviceFactory, IID_PPV_ARGS(&factory)))) {
        *why = "no D3D12 device factory";
        return false;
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
        *why = "no D3D12 device with the debug layer";
        return false;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 o12 = {};
    if (FAILED(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &o12, sizeof(o12))) ||
        !o12.EnhancedBarriersSupported) {
        *why = "no enhanced barriers";
        return false;
    }
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    D3D12_DESCRIPTOR_HEAP_DESC visible = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2,
                                          D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    D3D12_DESCRIPTOR_HEAP_DESC cpu = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1};
    D3D12_DESCRIPTOR_HEAP_DESC rtvs = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
    ID3D12GraphicsCommandList* list = nullptr;
    if (FAILED(g.device->QueryInterface(IID_PPV_ARGS(&g.info))) ||
        FAILED(g.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue))) ||
        FAILED(
            g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.allocator))) ||
        FAILED(g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.allocator, nullptr,
                                           IID_PPV_ARGS(&list))) ||
        FAILED(list->QueryInterface(IID_PPV_ARGS(&g.list))) ||
        FAILED(g.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence))) ||
        FAILED(g.device->CreateDescriptorHeap(&visible, IID_PPV_ARGS(&g.visible))) ||
        FAILED(g.device->CreateDescriptorHeap(&cpu, IID_PPV_ARGS(&g.cpu))) ||
        FAILED(g.device->CreateDescriptorHeap(&rtvs, IID_PPV_ARGS(&g.rtvs)))) {
        srgb_release(list);
        *why = "cannot create D3D12 objects";
        return false;
    }
    list->Release();
    return true; // (the list is recording)
}

// Prints the debug layer's messages since the last call; returns how many are errors (or worse).
static u32 srgb_debug_errors(SrgbGpu& g) {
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
        // Not about what is tested: the clear without a clear value, and the feature checks.
        bool noise = m->ID == D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE ||
                     m->ID == D3D12_MESSAGE_ID_DEPRECATED_API;
        if (m->Severity <= D3D12_MESSAGE_SEVERITY_WARNING && !noise) {
            printf("srgb uav: debug layer %s [%d]: %s\n",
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

static void srgb_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* texture,
                         D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_ACCESS before,
                         D3D12_BARRIER_LAYOUT layout_before, D3D12_BARRIER_SYNC sync_after,
                         D3D12_BARRIER_ACCESS after, D3D12_BARRIER_LAYOUT layout_after) {
    D3D12_TEXTURE_BARRIER b = {};
    b.SyncBefore = sync_before;
    b.SyncAfter = sync_after;
    b.AccessBefore = before;
    b.AccessAfter = after;
    b.LayoutBefore = layout_before;
    b.LayoutAfter = layout_after;
    b.pResource = texture;
    b.Subresources.IndexOrFirstMipLevel = 0xFFFFFFFF;
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    group.pTextureBarriers = &b;
    list->Barrier(1, &group);
}

// Clears the texture through `clear_uav` (else through the sRGB render target view) to 0.5 and reads texel
// (0, 0) back; false if the GPU didn't run it.
static bool srgb_clear_and_read(SrgbGpu& g, bool clear_uav, u32* texel, bool legacy = false,
                                bool injected_copy = false) {
    const f32 half[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    D3D12_BARRIER_LAYOUT layout =
        clear_uav ? D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS : D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    D3D12_BARRIER_SYNC sync =
        clear_uav ? D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW : D3D12_BARRIER_SYNC_RENDER_TARGET;
    D3D12_BARRIER_ACCESS access =
        clear_uav ? D3D12_BARRIER_ACCESS_UNORDERED_ACCESS : D3D12_BARRIER_ACCESS_RENDER_TARGET;
    srgb_barrier(g.list, g.texture, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS,
                 D3D12_BARRIER_LAYOUT_UNDEFINED, sync, access, layout);
    const FfxTextureHandoff handoff = {g.texture, layout, access};
    D3D12_RESOURCE_BARRIER legacy_transition = {};
    if (legacy) {
        ffx_texture_handoff(g.list, &handoff, 1, true);
        legacy_transition.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        legacy_transition.Transition = {g.texture, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        g.list->ResourceBarrier(1, &legacy_transition);
    }
    if (clear_uav) {
        ID3D12DescriptorHeap* heaps[] = {g.visible};
        g.list->SetDescriptorHeaps(1, heaps);
        g.list->ClearUnorderedAccessViewFloat(g.visible->GetGPUDescriptorHandleForHeapStart(),
                                              g.cpu->GetCPUDescriptorHandleForHeapStart(), g.texture, half, 0,
                                              nullptr);
    } else {
        g.list->ClearRenderTargetView(g.rtvs->GetCPUDescriptorHandleForHeapStart(), half, 0, nullptr);
    }
    if (legacy) {
        legacy_transition.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        legacy_transition.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        g.list->ResourceBarrier(1, &legacy_transition);
        ffx_texture_handoff(g.list, &handoff, 1, false);
        sync = D3D12_BARRIER_SYNC_ALL;
    }
    if (injected_copy) {
        // The guest ended access in this submission. The layer adds a copy after the transition.
        D3D12_TEXTURE_BARRIER b = {sync, D3D12_BARRIER_SYNC_NONE, access, D3D12_BARRIER_ACCESS_NO_ACCESS,
                                   layout, D3D12_BARRIER_LAYOUT_COPY_SOURCE, g.texture,
                                   {D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES}, D3D12_TEXTURE_BARRIER_FLAG_NONE};
        console_barrier_before_injected_read(&b);
        D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, 1};
        group.pTextureBarriers = &b;
        g.list->Barrier(1, &group);
        layout = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
        sync = b.SyncAfter;
        access = b.AccessAfter;
    }
    srgb_barrier(g.list, g.texture, sync, access, layout, D3D12_BARRIER_SYNC_COPY,
                 D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint = {};
    D3D12_RESOURCE_DESC desc = g.texture->GetDesc();
    g.device->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, nullptr);
    D3D12_TEXTURE_COPY_LOCATION dst = {g.readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = footprint;
    D3D12_TEXTURE_COPY_LOCATION src = {g.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    CHECK(SUCCEEDED(g.list->Close()));
    ID3D12CommandList* lists[] = {g.list};
    g.queue->ExecuteCommandLists(1, lists);
    static u64 s_fence_value = 0;
    g.queue->Signal(g.fence, ++s_fence_value);
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g.fence->SetEventOnCompletion(s_fence_value, done);
    WaitForSingleObject(done, 10000);
    CloseHandle(done);
    bool ran = g.fence->GetCompletedValue() >= s_fence_value;
    u8* data = nullptr;
    if (ran && SUCCEEDED(g.readback->Map(0, nullptr, (void**)&data))) {
        memcpy(texel, data + footprint.Offset, 4);
        g.readback->Unmap(0, nullptr);
    } else {
        ran = false;
    }
    g.allocator->Reset();
    g.list->Reset(g.allocator, nullptr);
    return ran;
}

static void test_gpu() {
    SrgbGpu g;
    const char* why = nullptr;
    if (!srgb_gpu_init(g, &why)) {
        printf("srgb uav: GPU part skipped (%s)\n", why);
        srgb_gpu_release(g);
        return;
    }
    srgb_debug_errors(g);
    const DXGI_FORMAT console = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    const u32 flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = SRGB_SIZE;
    desc.Height = SRGB_SIZE;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = format_desktop_target(console, flags);
    desc.SampleDesc.Count = 1;
    desc.Flags = (D3D12_RESOURCE_FLAGS)flags;
    CHECK(desc.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS);
    bool made = SUCCEEDED(g.device->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                             D3D12_BARRIER_LAYOUT_COMMON, nullptr, nullptr, 0,
                                                             nullptr, IID_PPV_ARGS(&g.texture)));
    CHECK(made);
    D3D12_HEAP_PROPERTIES readback_heap = {D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC1 buffer = {};
    buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer.Width = 64 * 1024;
    buffer.Height = 1;
    buffer.DepthOrArraySize = 1;
    buffer.MipLevels = 1;
    buffer.SampleDesc.Count = 1;
    buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    made = made && SUCCEEDED(g.device->CreateCommittedResource3(
                       &readback_heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr,
                       nullptr, 0, nullptr, IID_PPV_ARGS(&g.readback)));
    if (!made) {
        srgb_debug_errors(g);
        srgb_gpu_release(g);
        return;
    }

    // The views as the layer makes them: shader resource and render target views keep the console format,
    // UAV views take format_desktop_uav of it.
    D3D12_SHADER_RESOURCE_VIEW_DESC srv = {};
    srv.Format = format_desktop_shader_read(console);
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Texture2D.MipLevels = 1;
    CHECK(srv.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    u32 stride = g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE srv_slot = g.visible->GetCPUDescriptorHandleForHeapStart();
    srv_slot.ptr += stride;
    g.device->CreateShaderResourceView(g.texture, &srv, srv_slot);
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {};
    uav.Format = format_desktop_uav(format_desktop(console));
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    CHECK(uav.Format == DXGI_FORMAT_R8G8B8A8_UNORM);
    g.device->CreateUnorderedAccessView(g.texture, nullptr, &uav,
                                        g.visible->GetCPUDescriptorHandleForHeapStart());
    g.device->CreateUnorderedAccessView(g.texture, nullptr, &uav,
                                        g.cpu->GetCPUDescriptorHandleForHeapStart());
    D3D12_RENDER_TARGET_VIEW_DESC rtv = {};
    rtv.Format = format_desktop(console);
    rtv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    g.device->CreateRenderTargetView(g.texture, &rtv, g.rtvs->GetCPUDescriptorHandleForHeapStart());

    // 0.5 as UNORM is 127.5 (stored as 0x7f or 0x80); through the sRGB view colour is encoded (0.5 linear is
    // 0.735 sRGB, 0xbc) and alpha stays linear.
    u32 texel = 0;
    bool ran = srgb_clear_and_read(g, true, &texel);
    CHECK(ran);
    bool plain = true;
    for (u32 c = 0; c < 4; c++)
        plain = plain && (((texel >> (8 * c)) & 0xff) == 0x7f || ((texel >> (8 * c)) & 0xff) == 0x80);
    CHECK(!ran || plain);
    if (ran && !plain)
        printf("srgb uav: UAV clear stored 0x%08x, expected 0x7f or 0x80 per channel\n", texel);
    u32 encoded = 0;
    bool ran_rtv = srgb_clear_and_read(g, false, &encoded);
    CHECK(ran_rtv);
    u32 r = encoded & 0xff, a = encoded >> 24;
    bool srgb = r >= 0xbb && r <= 0xbd && (a == 0x7f || a == 0x80);
    CHECK(!ran_rtv || srgb);
    if (ran_rtv && !srgb)
        printf("srgb uav: sRGB render target clear stored 0x%08x, expected about 0x80bcbcbc\n", encoded);
    u32 errors = srgb_debug_errors(g);
    CHECK(errors == 0);
    printf("srgb uav: typeless texture with sRGB views and UNORM UAV views %s, debug layer errors %u\n",
           ran && ran_rtv && plain && srgb ? "work" : "FAILED", errors);
    u32 legacy_texel = 0;
    CHECK(srgb_clear_and_read(g, true, &legacy_texel, true));
    CHECK(legacy_texel == texel);
    errors = srgb_debug_errors(g);
    CHECK(errors == 0);
    printf("texture handoff: legacy UAV clear through enhanced COMMON transitions, debug layer errors %u\n",
           errors);
    u32 snapshot_texel = 0;
    CHECK(srgb_clear_and_read(g, false, &snapshot_texel, false, true));
    CHECK(snapshot_texel == encoded);
    errors = srgb_debug_errors(g);
    CHECK(errors == 0);
    printf("texture snapshot: read after guest NONE scope, debug layer errors %u\n", errors);
    srgb_gpu_release(g);
}

void test_srgb_uav() {
    test_gpu();
}
