// Depth textures with UAV access and their colour twins (hle/d3d12/depth_twins.h): the barrier decisions,
// subresource ranges and view formats, and on the GPU, under the debug layer, the barriers and copies the
// layer records for title barriers: depth contents go to the twin and back, UAV writes of the twin reach the
// depth texture, and the debug layer reports nothing.

#include <windows.h>

#include <initguid.h> // the device factory and debug class ids, defined here
#include <d3d12.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/depth_plane_pass.h"
#include "hle/d3d12/command_fixups.h"
#include "hle/d3d12/depth_twins.h"
#include "test.h"

// --- decisions ---------------------------------------------------------------------------------------

static void test_plans() {
    struct Case {
        D3D12_BARRIER_LAYOUT before, after;
        u32 flags;
        DepthTwinCopy copy;
        bool from_uav, to_uav;
    };
    const D3D12_BARRIER_LAYOUT ua = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    const Case cases[] = {
        {ua, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, 0, DEPTH_TWIN_COPY_TO_DEPTH, true, false},
        {ua, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, 0, DEPTH_TWIN_COPY_TO_DEPTH, true, false},
        {D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
         0, DEPTH_TWIN_COPY_TO_DEPTH, true, false},
        {ua, D3D12_BARRIER_LAYOUT_UNDEFINED, 0, DEPTH_TWIN_COPY_NONE, true, false},
        {D3D12_BARRIER_LAYOUT_UNDEFINED, ua, 0, DEPTH_TWIN_COPY_NONE, false, true},
        {D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, ua, 0, DEPTH_TWIN_COPY_TO_TWIN, false, true},
        {D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, 0,
         DEPTH_TWIN_COPY_TO_TWIN, false, true},
        {D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, ua, D3D12_TEXTURE_BARRIER_FLAG_DISCARD, DEPTH_TWIN_COPY_NONE,
         false, true},
        {ua, ua, 0, DEPTH_TWIN_COPY_NONE, true, true},
        {D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, 0,
         DEPTH_TWIN_COPY_NONE, false, false},
        {D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, 0,
         DEPTH_TWIN_COPY_NONE, false, false},
    };
    for (u32 i = 0; i < ARRAY_COUNT(cases); i++) {
        const Case& c = cases[i];
        DepthTwinPlan p = depth_twin_plan(c.before, c.after, c.flags);
        CHECK(p.copy == c.copy);
        CHECK(p.from_uav == c.from_uav);
        CHECK(p.to_uav == c.to_uav);
    }
}

static void test_ranges() {
    DepthTwinRange r;
    // All, as an index.
    CHECK(depth_twin_range({0xffffffffu, 0, 0, 0, 0, 0}, 2, 6, &r));
    CHECK(r.all && r.first_mip == 0 && r.mip_count == 2 && r.first_slice == 0 && r.slice_count == 6);
    // Subresource 5 of 2 mips: mip 1 of slice 2.
    CHECK(depth_twin_range({5, 0, 0, 0, 0, 0}, 2, 6, &r));
    CHECK(!r.all && r.first_mip == 1 && r.mip_count == 1 && r.first_slice == 2 && r.slice_count == 1);
    // A later plane, which twins don't have.
    CHECK(!depth_twin_range({12, 0, 0, 0, 0, 0}, 2, 6, &r));
    CHECK(!depth_twin_range({0, 1, 0, 1, 1, 1}, 2, 6, &r));
    // Ranges, clamped to the texture.
    CHECK(depth_twin_range({1, 4, 2, 9, 0, 1}, 2, 6, &r));
    CHECK(!r.all && r.first_mip == 1 && r.mip_count == 1 && r.first_slice == 2 && r.slice_count == 4);
    CHECK(depth_twin_range({0, 2, 0, 6, 0, 2}, 2, 6, &r));
    CHECK(r.all);
    CHECK(!depth_twin_range({0, 1, 6, 1, 0, 1}, 2, 6, &r));
    CHECK(!depth_twin_range({0, 1, 0, 0, 0, 1}, 2, 6, &r));
}

static void test_formats() {
    CHECK(depth_twin_format(DXGI_FORMAT_R16_TYPELESS) == DXGI_FORMAT_R16_TYPELESS);
    CHECK(depth_twin_format(DXGI_FORMAT_R32_TYPELESS) == DXGI_FORMAT_R32_TYPELESS);
    CHECK(depth_twin_format(DXGI_FORMAT_R24G8_TYPELESS) == DXGI_FORMAT_UNKNOWN);
    CHECK(depth_twin_format(DXGI_FORMAT_R32G8X24_TYPELESS) == DXGI_FORMAT_R32_TYPELESS);
    CHECK(depth_twin_view_format(DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS) ==
          DXGI_FORMAT_R32_FLOAT);
    CHECK(depth_twin_view_format(DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_D32_FLOAT_S8X24_UINT) == DXGI_FORMAT_R32_FLOAT);
    const DXGI_FORMAT r16 = DXGI_FORMAT_R16_TYPELESS, r32 = DXGI_FORMAT_R32_TYPELESS;
    CHECK(depth_twin_view_format(r16, DXGI_FORMAT_UNKNOWN) == DXGI_FORMAT_R16_UNORM);
    CHECK(depth_twin_view_format(r16, DXGI_FORMAT_R16_UNORM) == DXGI_FORMAT_R16_UNORM);
    CHECK(depth_twin_view_format(r16, DXGI_FORMAT_D16_UNORM) == DXGI_FORMAT_R16_UNORM);
    CHECK(depth_twin_view_format(r16, DXGI_FORMAT_R16_TYPELESS) == DXGI_FORMAT_R16_UNORM);
    CHECK(depth_twin_view_format(r16, DXGI_FORMAT_R16_UINT) == DXGI_FORMAT_R16_UINT);
    CHECK(depth_twin_view_format(r16, DXGI_FORMAT_R32_FLOAT) == DXGI_FORMAT_UNKNOWN);
    CHECK(depth_twin_view_format(r32, DXGI_FORMAT_UNKNOWN) == DXGI_FORMAT_R32_FLOAT);
    CHECK(depth_twin_view_format(r32, DXGI_FORMAT_D32_FLOAT) == DXGI_FORMAT_R32_FLOAT);
    CHECK(depth_twin_view_format(r32, DXGI_FORMAT_R32_UINT) == DXGI_FORMAT_R32_UINT);
    CHECK(depth_twin_view_format(r32, DXGI_FORMAT_R16_UNORM) == DXGI_FORMAT_UNKNOWN);
}

// --- on the GPU --------------------------------------------------------------------------------------

#define SIZE         16
#define MIPS         2
#define SLICES       3
#define SUBRESOURCES (MIPS * SLICES)
// The subresource UAV-cleared in the twin (mip 0 of slice 1), and the value.
#define CLEARED_SUB 2
#define CLEARED_U16 0x1234u
#define CLEARED_U32 0x3f000000u

struct TwinGpu {
    ID3D12Device10* device;
    ID3D12InfoQueue* info;
    ID3D12CommandQueue* queue;
    ID3D12CommandAllocator* allocator;
    ID3D12GraphicsCommandList7* list;
    ID3D12Fence* fence;
    u64 fence_value;
};

static void release(IUnknown* object) {
    if (object)
        object->Release();
}

// A device with the debug layer of its own (not the process's: other tests' devices stay without it). False
// with a reason where that can't be.
static bool twin_gpu_init(TwinGpu& g, const char** why) {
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
    ID3D12GraphicsCommandList* list = nullptr;
    if (FAILED(g.device->QueryInterface(IID_PPV_ARGS(&g.info))) ||
        FAILED(g.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue))) ||
        FAILED(
            g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.allocator))) ||
        FAILED(g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.allocator, nullptr,
                                           IID_PPV_ARGS(&list))) ||
        FAILED(list->QueryInterface(IID_PPV_ARGS(&g.list))) ||
        FAILED(g.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence)))) {
        release(list);
        *why = "cannot create D3D12 objects";
        return false;
    }
    list->Release();
    g.list->Close(); // created recording
    return true;
}

static void twin_gpu_release(TwinGpu& g) {
    release(g.fence);
    release(g.list);
    release(g.allocator);
    release(g.queue);
    release(g.info);
    release(g.device);
}

// Prints the debug layer's messages since the last call; returns how many are errors (or worse).
static u32 debug_errors(TwinGpu& g, const char* what) {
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
        // Not about what is tested: the test's own clears without clear values, and the feature checks.
        bool noise = m->ID == D3D12_MESSAGE_ID_CLEARDEPTHSTENCILVIEW_MISMATCHINGCLEARVALUE ||
                     m->ID == D3D12_MESSAGE_ID_DEPRECATED_API;
        if (m->Severity <= D3D12_MESSAGE_SEVERITY_WARNING && !noise) {
            printf("depth twins (%s): debug layer %s [%d]: %s\n", what,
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

static ID3D12Resource* make_texture(TwinGpu& g, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags,
                                    D3D12_BARRIER_LAYOUT layout) {
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = SIZE;
    desc.Height = SIZE;
    desc.DepthOrArraySize = SLICES;
    desc.MipLevels = MIPS;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.Flags = flags;
    ID3D12Resource* r = nullptr;
    if (FAILED(g.device->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc, layout, nullptr,
                                                  nullptr, 0, nullptr, IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

static void barrier(ID3D12GraphicsCommandList7* list, const D3D12_TEXTURE_BARRIER* b, u32 count) {
    if (!count)
        return;
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, count};
    group.pTextureBarriers = b;
    list->Barrier(1, &group);
}

static bool unordered(D3D12_BARRIER_LAYOUT l) {
    return l == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
}

// A title barrier on the depth texture, recorded as hle/d3d12/barriers.cpp does: translated for the depth
// texture (unordered access layouts become common ones, without the UAV access), then the twin's barriers
// and copy.
static void title_barrier(TwinGpu& g, ID3D12Resource* depth, ID3D12Resource* twin,
                          D3D12_BARRIER_LAYOUT before, D3D12_BARRIER_LAYOUT after,
                          D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_SYNC sync_after,
                          D3D12_BARRIER_ACCESS access_before, D3D12_BARRIER_ACCESS access_after,
                          D3D12_BARRIER_SUBRESOURCE_RANGE sub) {
    D3D12_TEXTURE_BARRIER mapped;
    mapped.SyncBefore = sync_before;
    mapped.SyncAfter = sync_after;
    mapped.AccessBefore = (D3D12_BARRIER_ACCESS)(access_before & ~D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    mapped.AccessAfter = (D3D12_BARRIER_ACCESS)(access_after & ~D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    mapped.LayoutBefore = unordered(before) ? D3D12_BARRIER_LAYOUT_COMMON : before;
    mapped.LayoutAfter = unordered(after) ? D3D12_BARRIER_LAYOUT_COMMON : after;
    mapped.pResource = depth;
    mapped.Subresources = sub;
    mapped.Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE;
    DepthTwinPlan plan = depth_twin_plan(before, after, 0);
    DepthTwinRange range;
    CHECK(depth_twin_range(sub, MIPS, SLICES, &range));
    DepthTwinBarriers b;
    depth_twin_barriers(plan, mapped, twin, nullptr, range, &b);
    barrier(g.list, b.before, b.before_count);
    depth_twin_record_copy(g.list, plan.copy, depth, twin, range, MIPS);
    barrier(g.list, b.after, b.after_count);
}

static D3D12_BARRIER_SUBRESOURCE_RANGE range_of(u32 first_mip, u32 mips, u32 first_slice, u32 slices) {
    return {first_mip, mips, first_slice, slices, 0, 1};
}

// Depth values cleared into subresource `sub` (exact in 16-bit unorm and in float).
static f32 clear_value(u32 sub) {
    return (f32)(sub + 1) / 8.0f;
}

// One round on a depth texture of typeless format `typeless` (16 or 32 bits): each subresource cleared to its
// own depth, the title's barrier into unordered access (copy to the twin), a UAV clear of one twin
// subresource, a barrier within unordered access, barriers out of it by range and by index (copies back),
// and the depth texture read back.
static void run_round(TwinGpu& g, DXGI_FORMAT typeless) {
    bool stencil = typeless == DXGI_FORMAT_R32G8X24_TYPELESS;
    bool wide = typeless == DXGI_FORMAT_R32_TYPELESS || stencil;
    const char* what = stencil ? "32-bit with stencil" : wide ? "32-bit" : "16-bit";
    DXGI_FORMAT depth_format = stencil ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                               : wide  ? DXGI_FORMAT_D32_FLOAT
                                       : DXGI_FORMAT_D16_UNORM;
    DXGI_FORMAT uint_format = wide ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT;
    u32 bpe = wide ? 4 : 2;
    ID3D12Resource* depth = make_texture(g, typeless, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                                         D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
    ID3D12Resource* twin =
        make_texture(g, depth_twin_format(typeless), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                     D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    D3D12_RESOURCE_DESC desc = depth ? depth->GetDesc() : D3D12_RESOURCE_DESC{};
    if (stencil && depth && twin) {
        DepthTwinThrough through = {};
        CHECK(depth_twin_through_layout(g.device, desc, twin->GetDesc(), &through));
        u64 bytes = 0;
        g.device->GetCopyableFootprints(&desc, SUBRESOURCES, SUBRESOURCES, 0, nullptr, nullptr, nullptr, &bytes);
        CHECK(through.count == SUBRESOURCES && through.size == bytes && bytes != UINT64_MAX);
    }
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprints[SUBRESOURCES];
    u64 total = 0;
    if (depth)
        g.device->GetCopyableFootprints(&desc, 0, SUBRESOURCES, 0, footprints, nullptr, nullptr, &total);
    D3D12_HEAP_PROPERTIES readback_heap = {D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC1 rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = total ? total : 1;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* readback = nullptr;
    g.device->CreateCommittedResource3(&readback_heap, D3D12_HEAP_FLAG_NONE, &rd,
                                       D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0, nullptr,
                                       IID_PPV_ARGS(&readback));
    D3D12_DESCRIPTOR_HEAP_DESC dsv_desc = {D3D12_DESCRIPTOR_HEAP_TYPE_DSV, SUBRESOURCES};
    D3D12_DESCRIPTOR_HEAP_DESC visible_desc = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1,
                                               D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    D3D12_DESCRIPTOR_HEAP_DESC cpu_desc = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1};
    ID3D12DescriptorHeap *dsvs = nullptr, *visible = nullptr, *cpu = nullptr;
    bool ok = depth && twin && readback &&
              SUCCEEDED(g.device->CreateDescriptorHeap(&dsv_desc, IID_PPV_ARGS(&dsvs))) &&
              SUCCEEDED(g.device->CreateDescriptorHeap(&visible_desc, IID_PPV_ARGS(&visible))) &&
              SUCCEEDED(g.device->CreateDescriptorHeap(&cpu_desc, IID_PPV_ARGS(&cpu)));
    CHECK(ok);
    if (!ok) {
        printf("depth twins (%s): cannot create the resources\n", what);
        debug_errors(g, what);
        release(cpu), release(visible), release(dsvs), release(readback), release(twin), release(depth);
        return;
    }
    g.allocator->Reset();
    g.list->Reset(g.allocator, nullptr);

    const D3D12_BARRIER_SUBRESOURCE_RANGE all = {0xffffffffu, 0, 0, 0, 0, 0};
    const D3D12_BARRIER_LAYOUT ua = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    // A first use as UAVs (contents undefined: no copy), then depth writes after it (the twin's undefined
    // contents go to the depth texture, which the clears below overwrite).
    title_barrier(g, depth, twin, D3D12_BARRIER_LAYOUT_UNDEFINED, ua, D3D12_BARRIER_SYNC_NONE,
                  D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_NO_ACCESS,
                  D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all);
    title_barrier(g, depth, twin, ua, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                  D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                  D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, all);
    // Depth writes: every subresource cleared to its own value.
    u32 dsv_size = g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    for (u32 sub = 0; sub < SUBRESOURCES; sub++) {
        D3D12_DEPTH_STENCIL_VIEW_DESC v = {};
        v.Format = depth_format;
        v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        v.Texture2DArray.MipSlice = sub % MIPS;
        v.Texture2DArray.FirstArraySlice = sub / MIPS;
        v.Texture2DArray.ArraySize = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE h = dsvs->GetCPUDescriptorHandleForHeapStart();
        h.ptr += (SIZE_T)sub * dsv_size;
        g.device->CreateDepthStencilView(depth, &v, h);
        g.list->ClearDepthStencilView(h, D3D12_CLEAR_FLAG_DEPTH, clear_value(sub), 0, 0, nullptr);
    }
    // Into unordered access with the contents kept: the depth texture goes to the twin.
    title_barrier(g, depth, twin, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, ua,
                  D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                  D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all);

    // A UAV write of one subresource, as the title's UAV views write the twin.
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = depth_twin_view_format(depth_twin_format(typeless), uint_format);
    u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    u.Texture2DArray.MipSlice = CLEARED_SUB % MIPS;
    u.Texture2DArray.FirstArraySlice = CLEARED_SUB / MIPS;
    u.Texture2DArray.ArraySize = 1;
    g.device->CreateUnorderedAccessView(twin, nullptr, &u, visible->GetCPUDescriptorHandleForHeapStart());
    g.device->CreateUnorderedAccessView(twin, nullptr, &u, cpu->GetCPUDescriptorHandleForHeapStart());
    g.list->SetDescriptorHeaps(1, &visible);
    const UINT values[4] = {wide ? CLEARED_U32 : CLEARED_U16, 0, 0, 0};
    g.list->ClearUnorderedAccessViewUint(visible->GetGPUDescriptorHandleForHeapStart(),
                                         cpu->GetCPUDescriptorHandleForHeapStart(), twin, values, 0, nullptr);
    // Within unordered access: the twin synchronized.
    title_barrier(g, depth, twin, ua, ua, D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                  D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                  D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all);
    // Out of unordered access, in parts: mip 0 of slices 0-1 to shader reads, mip 1 of every slice to depth
    // writes, and mip 0 of slice 2 (by index, as legacy barriers name it) to shader reads too.
    title_barrier(g, depth, twin, ua, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                  D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_PIXEL_SHADING,
                  D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                  range_of(0, 1, 0, 2));
    title_barrier(g, depth, twin, ua, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                  D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                  D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                  range_of(1, 1, 0, SLICES));
    title_barrier(g, depth, twin, ua, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                  D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_PIXEL_SHADING,
                  D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                  {0 + 2 * MIPS, 0, 0, 0, 0, 0});

    // Read the depth texture back.
    D3D12_TEXTURE_BARRIER to_copy[3];
    for (u32 i = 0; i < 3; i++) {
        D3D12_TEXTURE_BARRIER& b = to_copy[i];
        b.SyncAfter = D3D12_BARRIER_SYNC_COPY;
        b.AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE;
        b.LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
        b.pResource = depth;
        b.Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE;
        bool read = i != 1;
        b.SyncBefore = read ? D3D12_BARRIER_SYNC_PIXEL_SHADING : D3D12_BARRIER_SYNC_DEPTH_STENCIL;
        b.AccessBefore =
            read ? D3D12_BARRIER_ACCESS_SHADER_RESOURCE : D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE;
        b.LayoutBefore =
            read ? D3D12_BARRIER_LAYOUT_SHADER_RESOURCE : D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE;
    }
    to_copy[0].Subresources = range_of(0, 1, 0, 2);
    to_copy[1].Subresources = range_of(1, 1, 0, SLICES);
    to_copy[2].Subresources = range_of(0, 1, 2, 1);
    barrier(g.list, to_copy, 3);
    for (u32 sub = 0; sub < SUBRESOURCES; sub++) {
        D3D12_TEXTURE_COPY_LOCATION dst = {readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        dst.PlacedFootprint = footprints[sub];
        D3D12_TEXTURE_COPY_LOCATION src = {depth, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        src.SubresourceIndex = sub;
        g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    CHECK(SUCCEEDED(g.list->Close()));
    ID3D12CommandList* lists[] = {g.list};
    g.queue->ExecuteCommandLists(1, lists);
    g.queue->Signal(g.fence, ++g.fence_value);
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g.fence->SetEventOnCompletion(g.fence_value, done);
    WaitForSingleObject(done, 10000);
    CloseHandle(done);
    bool ran = g.fence->GetCompletedValue() >= g.fence_value;
    CHECK(ran);

    u8* data = nullptr;
    u32 wrong = 0;
    if (ran && SUCCEEDED(readback->Map(0, nullptr, (void**)&data))) {
        for (u32 sub = 0; sub < SUBRESOURCES; sub++) {
            const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& f = footprints[sub];
            f32 v = clear_value(sub);
            u32 expected;
            if (sub == CLEARED_SUB)
                expected = wide ? CLEARED_U32 : CLEARED_U16;
            else if (wide)
                memcpy(&expected, &v, 4);
            else
                expected = (u32)(v * 65535.0f + 0.5f);
            for (u32 y = 0; y < f.Footprint.Height; y++) {
                for (u32 x = 0; x < f.Footprint.Width; x++) {
                    const u8* p = data + f.Offset + (u64)y * f.Footprint.RowPitch + (u64)x * bpe;
                    u32 got = 0;
                    memcpy(&got, p, bpe);
                    // Clears convert depth to 16-bit unorm with the hardware's rounding: within 1
                    // (subresources are 8192 apart; copies themselves are bit exact).
                    u32 off = got > expected ? got - expected : expected - got;
                    bool same = wide || sub == CLEARED_SUB ? off == 0 : off <= 1;
                    if (!same && wrong++ < 4)
                        printf("depth twins (%s): subresource %u (%u, %u) is 0x%x, expected 0x%x\n", what,
                               sub, x, y, got, expected);
                }
            }
        }
        readback->Unmap(0, nullptr);
    }
    CHECK(wrong == 0);
    u32 errors = debug_errors(g, what);
    CHECK(errors == 0);
    printf("depth twins (%s): depth <-> twin copies %s, debug layer errors %u\n", what,
           ran && !wrong ? "match" : "DIFFER", errors);
    release(cpu), release(visible), release(dsvs), release(readback), release(twin), release(depth);
}

// --- 24-bit depth with stencil -------------------------------------------------------------------------

static ID3D12Resource* make_buffer(TwinGpu& g, D3D12_HEAP_TYPE type, u64 size, bool unordered = false) {
    D3D12_HEAP_PROPERTIES heap = {type};
    D3D12_RESOURCE_DESC1 d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = size;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (unordered)
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* r = nullptr;
    if (FAILED(g.device->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_BARRIER_LAYOUT_UNDEFINED,
                                                  nullptr, nullptr, 0, nullptr, IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

static void buffer_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* buffer, D3D12_BARRIER_SYNC sb,
                           D3D12_BARRIER_ACCESS ab, D3D12_BARRIER_SYNC sa, D3D12_BARRIER_ACCESS aa) {
    D3D12_BUFFER_BARRIER b = {sb, sa, ab, aa, buffer, 0, UINT64_MAX};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_BUFFER, 1};
    group.pBufferBarriers = &b;
    list->Barrier(1, &group);
}

static D3D12_TEXTURE_BARRIER texture_barrier(ID3D12Resource* r, D3D12_BARRIER_SYNC sb, D3D12_BARRIER_ACCESS ab,
                                             D3D12_BARRIER_LAYOUT lb, D3D12_BARRIER_SYNC sa,
                                             D3D12_BARRIER_ACCESS aa, D3D12_BARRIER_LAYOUT la) {
    D3D12_TEXTURE_BARRIER b = {sb, sa, ab, aa, lb, la, r, {0xffffffffu, 0, 0, 0, 0, 0}, D3D12_TEXTURE_BARRIER_FLAG_NONE};
    return b;
}

static bool submit(TwinGpu& g) {
    g.list->Close();
    ID3D12CommandList* lists[] = {g.list};
    g.queue->ExecuteCommandLists(1, lists);
    g.queue->Signal(g.fence, ++g.fence_value);
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g.fence->SetEventOnCompletion(g.fence_value, done);
    WaitForSingleObject(done, 10000);
    CloseHandle(done);
    return g.fence->GetCompletedValue() >= g.fence_value;
}

// What the twins of subresource `i` hold at texel (x, y): 16-bit depth steps and stencil values.
static u32 plane_step(u32 x, u32 y, u32 i) {
    return (x * 251u + y * 4093u + i * 911u) & 0xffffu;
}
static u32 stencil_value(u32 x, u32 y, u32 i) {
    return (x * 7u + y * 3u + i * 29u) & 0xffu;
}
#define CLEARED_STENCIL 0x5au

// The console's 16-bit depth with stencil on its desktop stand-in (24-bit): twins written with known values,
// a barrier out of unordered access recorded as hle/d3d12/barriers.cpp does (the stencil twin copied through
// the buffer into the stencil plane, the depth plane twin drawn into the depth plane by the pass), both planes
// read back; then the stencil plane cleared and a barrier into unordered access, which gives it to its twin.
static void run_round_24(TwinGpu& g) {
    const char* what = "24-bit with stencil";
    ID3D12Resource* depth = make_texture(g, DXGI_FORMAT_R24G8_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                                         D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
    DXGI_FORMAT plane_format, stencil_format;
    depth_twin_formats(DXGI_FORMAT_R24G8_TYPELESS, true, &plane_format, &stencil_format);
    CHECK(plane_format == DXGI_FORMAT_R16_TYPELESS && stencil_format == DXGI_FORMAT_R8_TYPELESS);
    CHECK(!depth_twin_plane_copies(DXGI_FORMAT_R24G8_TYPELESS));
    ID3D12Resource* plane = make_texture(g, plane_format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                         D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    ID3D12Resource* stencil = make_texture(g, stencil_format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                           D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    DepthTwinThrough t = {};
    bool laid = depth && plane && depth_twin_through_layout(g.device, depth->GetDesc(), plane->GetDesc(), &t);
    CHECK(laid && t.count == SUBRESOURCES);
    // Read back: the depth texture's planes (its subresources 0 to 2 * SUBRESOURCES - 1), then the stencil
    // twin's subresources, then the depth plane twin's.
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT back[4 * SUBRESOURCES];
    u64 depth_bytes = 0, twin_bytes = 0, plane_bytes = 0;
    if (laid) {
        D3D12_RESOURCE_DESC dd = depth->GetDesc(), sd = stencil->GetDesc(), pd = plane->GetDesc();
        g.device->GetCopyableFootprints(&dd, 0, 2 * SUBRESOURCES, 0, back, nullptr, nullptr, &depth_bytes);
        depth_bytes = (depth_bytes + 511) & ~511ull;
        g.device->GetCopyableFootprints(&sd, 0, SUBRESOURCES, depth_bytes, back + 2 * SUBRESOURCES, nullptr,
                                        nullptr, &twin_bytes);
        twin_bytes = (twin_bytes + 511) & ~511ull;
        g.device->GetCopyableFootprints(&pd, 0, SUBRESOURCES, depth_bytes + twin_bytes, back + 3 * SUBRESOURCES,
                                        nullptr, nullptr, &plane_bytes);
    }
    ID3D12Resource* through = laid ? make_buffer(g, D3D12_HEAP_TYPE_DEFAULT, t.size, true) : nullptr;
    ID3D12Resource* upload = laid ? make_buffer(g, D3D12_HEAP_TYPE_UPLOAD, t.size) : nullptr;
    ID3D12Resource* readback =
        laid ? make_buffer(g, D3D12_HEAP_TYPE_READBACK, depth_bytes + twin_bytes + plane_bytes) : nullptr;
    D3D12_DESCRIPTOR_HEAP_DESC dsv_desc = {D3D12_DESCRIPTOR_HEAP_TYPE_DSV, SUBRESOURCES};
    ID3D12DescriptorHeap* dsvs = nullptr;
    bool ok = laid && stencil && through && upload && readback &&
              SUCCEEDED(g.device->CreateDescriptorHeap(&dsv_desc, IID_PPV_ARGS(&dsvs)));
    CHECK(ok);
    u8* up = nullptr;
    if (ok && SUCCEEDED(upload->Map(0, nullptr, (void**)&up))) {
        for (u32 i = 0; i < SUBRESOURCES; i++) {
            const D3D12_SUBRESOURCE_FOOTPRINT& sf = t.stencil[i].Footprint;
            const D3D12_SUBRESOURCE_FOOTPRINT& pf = t.plane[i].Footprint;
            for (u32 y = 0; y < sf.Height; y++)
                for (u32 x = 0; x < sf.Width; x++)
                    up[t.stencil[i].Offset + y * sf.RowPitch + x] = (u8)stencil_value(x, y, i);
            for (u32 y = 0; y < pf.Height; y++)
                for (u32 x = 0; x < pf.Width; x++)
                    *(u16*)(up + t.plane[i].Offset + y * pf.RowPitch + x * 2) = (u16)plane_step(x, y, i);
        }
        upload->Unmap(0, nullptr);
    } else {
        ok = false;
    }
    if (ok) {
        depth->SetName(L"depth");
        plane->SetName(L"depth plane twin");
        stencil->SetName(L"stencil twin");
        through->SetName(L"through buffer");
        upload->SetName(L"upload buffer");
        readback->SetName(L"readback buffer");
    }
    if (!ok) {
        printf("depth twins (%s): cannot create the resources\n", what);
        debug_errors(g, what);
        release(dsvs), release(readback), release(upload), release(through), release(stencil), release(plane),
            release(depth);
        return;
    }
    const DepthTwinRange all = {0, MIPS, 0, SLICES, true};
    const D3D12_BARRIER_SYNC copy = D3D12_BARRIER_SYNC_COPY;
    const D3D12_BARRIER_SYNC copy_or_pixel = (D3D12_BARRIER_SYNC)(copy | D3D12_BARRIER_SYNC_PIXEL_SHADING);
    const D3D12_BARRIER_ACCESS read =
        (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    const D3D12_BARRIER_LAYOUT ua = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    const D3D12_BARRIER_ACCESS ua_access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    g.allocator->Reset();
    g.list->Reset(g.allocator, nullptr);

    // What UAV writes would leave in the twins.
    D3D12_TEXTURE_BARRIER b[3];
    b[0] = texture_barrier(plane, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS, ua, copy,
                           D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST);
    b[1] = b[0];
    b[1].pResource = stencil;
    barrier(g.list, b, 2);
    depth_twin_record_buffer_copy(g.list, plane, 0, upload, t.plane, DXGI_FORMAT_UNKNOWN, all, MIPS, false);
    depth_twin_record_buffer_copy(g.list, stencil, 0, upload, t.stencil, DXGI_FORMAT_R8_TYPELESS, all, MIPS, false);
    b[0] = texture_barrier(plane, copy, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST,
                           D3D12_BARRIER_SYNC_ALL_SHADING, ua_access, ua);
    b[1] = b[0];
    b[1].pResource = stencil;
    barrier(g.list, b, 2);

    // The barrier out of unordered access: both sides to their copy layouts, the copies through the buffer,
    // the depth plane drawn, then the depth texture to where it is read back from.
    b[0] = texture_barrier(depth, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS,
                           D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, copy, D3D12_BARRIER_ACCESS_COPY_DEST,
                           D3D12_BARRIER_LAYOUT_COPY_DEST);
    b[1] = texture_barrier(plane, D3D12_BARRIER_SYNC_ALL_SHADING, ua_access, ua, copy,
                           D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    b[2] = b[1];
    b[2].pResource = stencil;
    barrier(g.list, b, 3);
    buffer_barrier(g.list, through, copy_or_pixel, read, copy,
                   D3D12_BARRIER_ACCESS_COPY_DEST);
    depth_twin_record_buffer_copy(g.list, stencil, 0, through, t.stencil, DXGI_FORMAT_R8_TYPELESS, all, MIPS, true);
    depth_twin_record_buffer_copy(g.list, plane, 0, through, t.plane, DXGI_FORMAT_UNKNOWN, all, MIPS, true);
    buffer_barrier(g.list, through, copy, D3D12_BARRIER_ACCESS_COPY_DEST, copy_or_pixel, read);
    depth_twin_record_buffer_copy(g.list, depth, t.count, through, t.stencil, DXGI_FORMAT_UNKNOWN, all, MIPS, false);
    b[0] = texture_barrier(depth, copy, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST,
                           D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                           D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
    barrier(g.list, b, 1);
    bool drawn = true;
    for (u32 slice = 0; slice < SLICES; slice++)
        for (u32 mip = 0; mip < MIPS; mip++) {
            const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& f = t.plane[mip + slice * MIPS];
            drawn &= depth_plane_pass_record(g.list, depth, mip, slice, through->GetGPUVirtualAddress() + f.Offset,
                                             f.Footprint.RowPitch, true);
        }
    CHECK(drawn);

    // The stencil plane cleared, then the barrier into unordered access: both planes through the buffer into
    // their twins, the depth plane converted there. The depth texture is read back first.
    D3D12_DESCRIPTOR_HEAP_DESC hd = dsvs->GetDesc();
    UINT dsv_size = g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    (void)hd;
    D3D12_TEXTURE_BARRIER clear = texture_barrier(depth, D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                                                  D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                                                  D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, copy,
                                                  D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    barrier(g.list, &clear, 1);
    D3D12_TEXTURE_COPY_LOCATION dst = {readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    D3D12_TEXTURE_COPY_LOCATION src = {depth, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    for (u32 i = 0; i < 2 * SUBRESOURCES; i++) {
        dst.PlacedFootprint = back[i];
        src.SubresourceIndex = i;
        g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    clear = texture_barrier(depth, copy, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                            D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
    barrier(g.list, &clear, 1);
    for (u32 slice = 0; slice < SLICES; slice++)
        for (u32 mip = 0; mip < MIPS; mip++) {
            D3D12_DEPTH_STENCIL_VIEW_DESC v = {};
            v.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
            v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
            v.Texture2DArray = {mip, slice, 1};
            D3D12_CPU_DESCRIPTOR_HANDLE h = dsvs->GetCPUDescriptorHandleForHeapStart();
            h.ptr += (mip + slice * MIPS) * dsv_size;
            g.device->CreateDepthStencilView(depth, &v, h);
            g.list->ClearDepthStencilView(h, D3D12_CLEAR_FLAG_STENCIL, 0.0f, CLEARED_STENCIL, 0, nullptr);
        }
    b[0] = texture_barrier(depth, D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                           D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, copy, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                           D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    b[1] = texture_barrier(stencil, copy, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE, copy,
                           D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST);
    b[2] = b[1];
    b[2].pResource = plane;
    barrier(g.list, b, 3);
    buffer_barrier(g.list, through, copy_or_pixel, read, copy,
                   D3D12_BARRIER_ACCESS_COPY_DEST);
    depth_twin_record_buffer_copy(g.list, depth, t.count, through, t.stencil, DXGI_FORMAT_UNKNOWN, all, MIPS, true);
    depth_twin_record_buffer_copy(g.list, depth, 0, through, t.depth, DXGI_FORMAT_UNKNOWN, all, MIPS, true);
    buffer_barrier(g.list, through, copy, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    bool taken = true;
    for (u32 i = 0; i < SUBRESOURCES; i++)
        taken &= depth_plane_take_record(g.list, through, t.depth[i], t.plane[i], true);
    CHECK(taken);
    buffer_barrier(g.list, through, (D3D12_BARRIER_SYNC)(copy | D3D12_BARRIER_SYNC_COMPUTE_SHADING),
                   (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
                   copy, D3D12_BARRIER_ACCESS_COPY_SOURCE);
    depth_twin_record_buffer_copy(g.list, stencil, 0, through, t.stencil, DXGI_FORMAT_R8_TYPELESS, all, MIPS, false);
    depth_twin_record_buffer_copy(g.list, plane, 0, through, t.plane, DXGI_FORMAT_UNKNOWN, all, MIPS, false);
    b[0] = texture_barrier(stencil, copy, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST, copy,
                           D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    b[1] = b[0];
    b[1].pResource = plane;
    barrier(g.list, b, 2);
    src.pResource = stencil;
    for (u32 i = 0; i < SUBRESOURCES; i++) {
        dst.PlacedFootprint = back[2 * SUBRESOURCES + i];
        src.SubresourceIndex = i;
        g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    src.pResource = plane;
    for (u32 i = 0; i < SUBRESOURCES; i++) {
        dst.PlacedFootprint = back[3 * SUBRESOURCES + i];
        src.SubresourceIndex = i;
        g.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    bool ran = submit(g);
    CHECK(ran);

    u32 wrong = 0;
    const u8* data = nullptr;
    if (ran && SUCCEEDED(readback->Map(0, nullptr, (void**)&data))) {
        for (u32 i = 0; i < SUBRESOURCES; i++) {
            const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& d = back[i];
            const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& s = back[SUBRESOURCES + i];
            const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& w = back[2 * SUBRESOURCES + i];
            const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& p = back[3 * SUBRESOURCES + i];
            for (u32 y = 0; y < d.Footprint.Height; y++)
                for (u32 x = 0; x < d.Footprint.Width; x++) {
                    // The step as 24-bit unorm, within a unit (the float conversion rounds either way).
                    u32 got = *(const u32*)(data + d.Offset + y * d.Footprint.RowPitch + x * 4) & 0xffffffu;
                    u32 step = plane_step(x, y, i);
                    u32 want = (u32)((f64)step / 65535.0 * 16777215.0 + 0.5);
                    u32 s8 = data[s.Offset + y * s.Footprint.RowPitch + x];
                    u32 t8 = data[w.Offset + y * w.Footprint.RowPitch + x];
                    u32 taken_step = *(const u16*)(data + p.Offset + y * p.Footprint.RowPitch + x * 2);
                    bool bad = (got > want ? got - want : want - got) > 1 || s8 != stencil_value(x, y, i) ||
                               t8 != CLEARED_STENCIL || taken_step != step;
                    if (bad && wrong++ < 4)
                        printf("depth twins (%s): subresource %u texel %u,%u: depth %06x (want %06x), stencil "
                               "%02x (want %02x), stencil twin %02x (want %02x), depth twin %04x (want %04x)\n",
                               what, i, x, y, got, want, s8, stencil_value(x, y, i), t8, CLEARED_STENCIL,
                               taken_step, step);
                }
        }
        readback->Unmap(0, nullptr);
    }
    CHECK(wrong == 0);
    u32 errors = debug_errors(g, what);
    CHECK(errors == 0);
    printf("depth twins (%s): twins -> planes (stencil through the buffer, depth plane drawn) -> twins (depth "
           "plane converted in the buffer) %s, debug layer errors %u\n",
           what, ran && !wrong ? "match" : "DIFFER", errors);
    release(dsvs), release(readback), release(upload), release(through), release(stencil), release(plane),
        release(depth);
}

// Exercise both halves on the debug device, with an independent, non-power-of-two
// buffer fill between them. The last copy consumes the entire expanded pattern.
static void test_split_copy(TwinGpu& g) {
    constexpr u32 bytes = 1540;
    auto* texture = make_texture(g, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                 D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    auto* buffer = make_buffer(g, D3D12_HEAP_TYPE_DEFAULT, bytes);
    auto* readback = make_buffer(g, D3D12_HEAP_TYPE_READBACK, bytes);
    CHECK(texture && buffer && readback);
    if (texture && buffer && readback) {
        g.allocator->Reset();
        g.list->Reset(g.allocator, nullptr);
        auto begin = texture_barrier(texture, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                     D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                                     D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                                     D3D12_BARRIER_LAYOUT_GENERIC_READ);
        auto end = begin;
        CHECK(console_texture_split(&begin, D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY, false,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
        CHECK(console_texture_split(&end, D3D12_RESOURCE_BARRIER_FLAG_END_ONLY, false,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
        barrier(g.list, &begin, 1);
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER values[64];
        for (u32 i = 0; i < ARRAY_COUNT(values); i++)
            values[i] = {buffer->GetGPUVirtualAddress() + i * 4, 101 + i};
        g.list->WriteBufferImmediate(ARRAY_COUNT(values), values, nullptr);
        for (u32 n = 256; n < bytes; n *= 2) {
            auto dep = console_fill_dependency(buffer, n == 256);
            D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_BUFFER, 1};
            group.pBufferBarriers = &dep;
            g.list->Barrier(1, &group);
            g.list->CopyBufferRegion(buffer, n, buffer, 0, n < bytes - n ? n : bytes - n);
        }
        barrier(g.list, &end, 1);
        buffer_barrier(g.list, buffer, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                       D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE);
        g.list->CopyBufferRegion(readback, 0, buffer, 0, bytes);
        bool ran = submit(g);
        CHECK(ran && g.fence->GetCompletedValue() != UINT64_MAX);
        u32* data = nullptr;
        if (ran && SUCCEEDED(readback->Map(0, nullptr, (void**)&data))) {
            bool correct = true;
            for (u32 i = 0; i < bytes / 4; i++)
                correct &= data[i] == 101 + i % ARRAY_COUNT(values);
            readback->Unmap(0, nullptr);
            CHECK(correct);
        } else {
            CHECK(false);
        }
        CHECK(debug_errors(g, "split and fill") == 0);
    }
    release(readback);
    release(buffer);
    release(texture);
}

static void test_gpu() {
    TwinGpu g;
    const char* why = nullptr;
    if (!twin_gpu_init(g, &why)) {
        printf("depth twins: GPU part skipped (%s)\n", why);
        twin_gpu_release(g);
        return;
    }
    debug_errors(g, "device");
    test_split_copy(g);
    run_round(g, DXGI_FORMAT_R16_TYPELESS);
    run_round(g, DXGI_FORMAT_R32_TYPELESS);
    run_round(g, DXGI_FORMAT_R32G8X24_TYPELESS);
    run_round_24(g);
    twin_gpu_release(g);
}

void test_depth_twins() {
    test_plans();
    test_ranges();
    test_formats();
    test_gpu();
}
