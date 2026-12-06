// Draws depth values into a depth texture's depth plane from a buffer (see depth_plane_pass.h).

#include "gpu/depth_plane_pass.h"

#include "common/log.h"
#include "shaders/depth_plane_floats_ps.h"
#include "shaders/depth_plane_steps_ps.h"
#include "shaders/depth_plane_vs.h"

// Depth views of the targets, in a CPU-only heap used as a ring: a view is read when the list records the
// target, right after it is written, so the ring only needs to outlast passes recorded at once.
#define PLANE_TARGET_VIEWS 64

// Pipelines, per depth format and source kind; made on first use.
#define PLANE_PIPELINES 8

struct PlanePipeline {
    DXGI_FORMAT format;
    bool steps;
    ID3D12PipelineState* pipeline; // nullptr: the driver refused it
};

static SRWLOCK g_lock = SRWLOCK_INIT;
static ID3D12RootSignature* g_signature;
static ID3D12DescriptorHeap* g_views;
static u32 g_view_size;
static volatile long g_next_view;
static PlanePipeline g_pipelines[PLANE_PIPELINES];
static u32 g_pipeline_count;
static bool g_broken; // the root signature or the view heap couldn't be made

// The depth format of a depth texture's own (typeless) format.
static DXGI_FORMAT depth_view_format(DXGI_FORMAT texture) {
    switch (texture) {
    case DXGI_FORMAT_R24G8_TYPELESS:
        return DXGI_FORMAT_D24_UNORM_S8_UINT;
    case DXGI_FORMAT_R32G8X24_TYPELESS:
        return DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    case DXGI_FORMAT_R16_TYPELESS:
        return DXGI_FORMAT_D16_UNORM;
    case DXGI_FORMAT_R32_TYPELESS:
        return DXGI_FORMAT_D32_FLOAT;
    default:
        return texture;
    }
}

static ID3D12PipelineState* make_pipeline(ID3D12Device* device, DXGI_FORMAT format, bool steps) {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = g_signature;
    d.VS = {k_depth_plane_vs, sizeof(k_depth_plane_vs)};
    d.PS = steps ? D3D12_SHADER_BYTECODE{k_depth_plane_steps_ps, sizeof(k_depth_plane_steps_ps)}
                 : D3D12_SHADER_BYTECODE{k_depth_plane_floats_ps, sizeof(k_depth_plane_floats_ps)};
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.DepthClipEnable = TRUE;
    d.DepthStencilState.DepthEnable = TRUE; // every pixel written; stencil off, so left as it is
    d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.DSVFormat = format;
    d.SampleDesc.Count = 1;
    ID3D12PipelineState* pipeline = nullptr;
    HRESULT hr = device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pipeline));
    if (FAILED(hr))
        LOG_E("gpu", "cannot make the depth plane pipeline for depth format %d (0x%08lx); such depth planes "
                     "keep what they hold",
              format, (unsigned long)hr);
    return SUCCEEDED(hr) ? pipeline : nullptr;
}

// The pipeline for depth format `format` and source kind `steps`, made on `device` on first use (one device
// a process); nullptr if it can't be.
static ID3D12PipelineState* pipeline_for(ID3D12Device* device, DXGI_FORMAT format, bool steps) {
    AcquireSRWLockExclusive(&g_lock);
    ID3D12PipelineState* found = nullptr;
    bool known = false;
    if (!g_signature && !g_broken) {
        HRESULT hr =
            device->CreateRootSignature(0, k_depth_plane_vs, sizeof(k_depth_plane_vs), IID_PPV_ARGS(&g_signature));
        if (SUCCEEDED(hr)) {
            D3D12_DESCRIPTOR_HEAP_DESC h = {D3D12_DESCRIPTOR_HEAP_TYPE_DSV, PLANE_TARGET_VIEWS};
            hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&g_views));
            g_view_size = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        }
        if (FAILED(hr)) {
            g_broken = true;
            LOG_E("gpu", "cannot make the depth plane pass (0x%08lx); depth planes written as UAVs keep what "
                         "they hold",
                  (unsigned long)hr);
        }
    }
    for (u32 i = 0; i < g_pipeline_count && !known; i++) {
        if (g_pipelines[i].format == format && g_pipelines[i].steps == steps) {
            found = g_pipelines[i].pipeline;
            known = true;
        }
    }
    if (!known && !g_broken && g_pipeline_count < PLANE_PIPELINES) {
        found = make_pipeline(device, format, steps);
        g_pipelines[g_pipeline_count++] = {format, steps, found};
    }
    ReleaseSRWLockExclusive(&g_lock);
    return found;
}

bool depth_plane_pass_record(ID3D12GraphicsCommandList* list, ID3D12Resource* depth, u32 mip, u32 slice,
                             D3D12_GPU_VIRTUAL_ADDRESS source, u32 row_pitch, bool steps) {
    D3D12_RESOURCE_DESC d = depth->GetDesc();
    DXGI_FORMAT format = depth_view_format(d.Format);
    ID3D12Device* device = nullptr;
    if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))))
        return false;
    ID3D12PipelineState* pipeline = pipeline_for(device, format, steps);
    if (!pipeline) {
        device->Release();
        return false;
    }

    D3D12_DEPTH_STENCIL_VIEW_DESC v = {};
    v.Format = format;
    v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
    v.Texture2DArray.MipSlice = mip;
    v.Texture2DArray.FirstArraySlice = slice;
    v.Texture2DArray.ArraySize = 1;
    D3D12_CPU_DESCRIPTOR_HANDLE target = g_views->GetCPUDescriptorHandleForHeapStart();
    target.ptr += (u64)((u32)InterlockedIncrement(&g_next_view) % PLANE_TARGET_VIEWS) * g_view_size;
    device->CreateDepthStencilView(depth, &v, target);
    device->Release();

    u32 width = (u32)(d.Width >> mip) ? (u32)(d.Width >> mip) : 1;
    u32 height = d.Height >> mip ? d.Height >> mip : 1;
    D3D12_VIEWPORT viewport = {0.0f, 0.0f, (f32)width, (f32)height, 0.0f, 1.0f};
    D3D12_RECT scissor = {0, 0, (LONG)width, (LONG)height};
    list->SetPipelineState(pipeline);
    list->SetGraphicsRootSignature(g_signature);
    list->SetGraphicsRoot32BitConstant(0, row_pitch, 0);
    list->SetGraphicsRootShaderResourceView(1, source);
    list->OMSetRenderTargets(0, nullptr, FALSE, &target);
    list->RSSetViewports(1, &viewport);
    list->RSSetScissorRects(1, &scissor);
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->DrawInstanced(3, 1, 0, 0);
    return true;
}
