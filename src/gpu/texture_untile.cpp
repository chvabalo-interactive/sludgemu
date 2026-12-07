#include "gpu/texture_untile.h"

#include <string.h>

#include "common/log.h"
#include "shaders/retile_float_cs.h"
#include "shaders/retile_uint_cs.h"
#include "shaders/untile_cs.h"

// The shader's parameters (Params in shaders/untile.hlsl), as root constants.
struct UntileParams {
    u32 base;
    u32 row_pitch;
    u32 slice_pitch;
    u32 width, height, depth;
    u32 element_shift;
    u32 linear;
    u32 pitch;
    u32 src_slice_pitch;
    u32 shifts;
    u32 row_blocks;
    u32 slice_stride;
    u32 block_xor;
    u32 tail;
    u32 units;
    u16 bits[40]; // x bits 0-13, y bits 14-27, z bits 28-39
};
static_assert(sizeof(UntileParams) == 36 * 4, "untile shader parameters");

#define ROOT_PARAMS 0
#define ROOT_SOURCE 1
#define ROOT_DESTINATION 2

static ID3D12RootSignature* g_signature;
static ID3D12PipelineState* g_pipeline;
static volatile long g_state; // 0: not made yet, 1: ready, 2: failed
static SRWLOCK g_lock = SRWLOCK_INIT;

// The retiling pipelines (both views' share a root signature), made on first use.
static ID3D12RootSignature* g_retile_signature;
static ID3D12PipelineState* g_retile[2]; // uint, float views
static volatile long g_retile_state;

static bool retile_ready() {
    if (g_retile_state)
        return g_retile_state == 1;
    AcquireSRWLockExclusive(&g_lock);
    if (!g_retile_state) {
        ID3D12Device13* device = gpu_device();
        HRESULT hr = device->CreateRootSignature(0, k_retile_uint_cs, sizeof(k_retile_uint_cs),
                                                 IID_PPV_ARGS(&g_retile_signature));
        const void* code[2] = {k_retile_uint_cs, k_retile_float_cs};
        usize size[2] = {sizeof(k_retile_uint_cs), sizeof(k_retile_float_cs)};
        for (u32 i = 0; i < 2 && SUCCEEDED(hr); i++) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
            d.pRootSignature = g_retile_signature;
            d.CS = {code[i], size[i]};
            hr = device->CreateComputePipelineState(&d, IID_PPV_ARGS(&g_retile[i]));
        }
        if (FAILED(hr) && !gpu_device_lost(hr))
            LOG_E("gpu", "cannot make the texture retiling pipelines (0x%08lx); CPU reads of GPU-written "
                         "textures see title memory as it was", (unsigned long)hr);
        InterlockedExchange(&g_retile_state, SUCCEEDED(hr) ? 1 : 2);
    }
    ReleaseSRWLockExclusive(&g_lock);
    return g_retile_state == 1;
}

static bool ready() {
    if (g_state)
        return g_state == 1;
    AcquireSRWLockExclusive(&g_lock);
    if (!g_state) {
        ID3D12Device13* device = gpu_device();
        HRESULT hr = device->CreateRootSignature(0, k_untile_cs, sizeof(k_untile_cs), IID_PPV_ARGS(&g_signature));
        if (SUCCEEDED(hr)) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
            d.pRootSignature = g_signature;
            d.CS = {k_untile_cs, sizeof(k_untile_cs)};
            hr = device->CreateComputePipelineState(&d, IID_PPV_ARGS(&g_pipeline));
        }
        if (FAILED(hr) && !gpu_device_lost(hr))
            LOG_E("gpu", "cannot make the texture detiling pipeline (0x%08lx); textures get no contents",
                  (unsigned long)hr);
        InterlockedExchange(&g_state, SUCCEEDED(hr) ? 1 : 2);
    }
    ReleaseSRWLockExclusive(&g_lock);
    return g_state == 1;
}

static u32 log2_of(u32 v) {
    u32 n = 0;
    while ((1u << n) < v)
        n++;
    return n;
}

// The shader's parameters for subresource addressing `a` (destination pitches: detiling only).
static void make_params(const ConsoleSubresourceAddressing& a, u32 row_pitch, u32 slice_pitch, UntileParams* out) {
    UntileParams& p = *out;
    p = {};
    p.base = (u32)a.base;
    p.row_pitch = row_pitch;
    p.slice_pitch = slice_pitch;
    p.width = a.width;
    p.height = a.height;
    p.depth = a.depth;
    p.element_shift = log2_of(a.bytes_per_element);
    p.linear = a.linear;
    p.pitch = a.pitch;
    p.src_slice_pitch = a.slice_pitch;
    p.shifts = a.block_shift[0] | a.block_shift[1] << 5 | a.block_shift[2] << 10 | a.block_bytes_shift << 15;
    p.row_blocks = a.row_blocks;
    p.slice_stride = (u32)a.slice_stride;
    p.block_xor = a.block_xor;
    p.tail = a.tail[0] | a.tail[1] << 10 | a.tail[2] << 20;
    p.units = p.element_shift >= 2 ? a.width : (a.width * a.bytes_per_element + 3) / 4;
    memcpy(p.bits, a.bits_x, sizeof(a.bits_x));
    memcpy(p.bits + 14, a.bits_y, sizeof(a.bits_y));
    memcpy(p.bits + 28, a.bits_z, sizeof(a.bits_z));
}

bool gpu_untile_begin(ID3D12GraphicsCommandList* list) {
    if (!ready())
        return false;
    list->SetComputeRootSignature(g_signature);
    list->SetPipelineState(g_pipeline);
    return true;
}

bool gpu_untile_dispatch(ID3D12GraphicsCommandList* list, u64 source, const ConsoleSubresourceAddressing& a,
                         u64 destination, u32 row_pitch, u32 slice_pitch, u64* bound_source) {
    if (a.base > 0xFFFFFFFFull || a.slice_stride > 0xFFFFFFFFull)
        return false;
    UntileParams p;
    make_params(a, row_pitch, slice_pitch, &p);
    list->SetComputeRoot32BitConstants(ROOT_PARAMS, sizeof(p) / 4, &p, 0);
    if (!bound_source || *bound_source != source) {
        list->SetComputeRootShaderResourceView(ROOT_SOURCE, source);
        if (bound_source)
            *bound_source = source;
    }
    list->SetComputeRootUnorderedAccessView(ROOT_DESTINATION, destination);
    list->Dispatch((p.units + 63) / 64, a.height, a.depth);
    return true;
}

bool gpu_untile(ID3D12GraphicsCommandList* list, u64 source, const ConsoleSubresourceAddressing& a, u64 destination,
                u32 row_pitch, u32 slice_pitch) {
    return gpu_untile_begin(list) &&
           gpu_untile_dispatch(list, source, a, destination, row_pitch, slice_pitch, nullptr);
}

bool gpu_retile(ID3D12GraphicsCommandList* list, D3D12_GPU_DESCRIPTOR_HANDLE view, bool float_view,
                const ConsoleSubresourceAddressing& a, u64 destination) {
    if (a.bytes_per_element < 4 || a.base > 0xFFFFFFFFull || a.slice_stride > 0xFFFFFFFFull || !retile_ready())
        return false;
    UntileParams p;
    make_params(a, 0, 0, &p);
    list->SetComputeRootSignature(g_retile_signature);
    list->SetPipelineState(g_retile[float_view ? 1 : 0]);
    list->SetComputeRoot32BitConstants(ROOT_PARAMS, sizeof(p) / 4, &p, 0);
    list->SetComputeRootDescriptorTable(ROOT_SOURCE, view);
    list->SetComputeRootUnorderedAccessView(ROOT_DESTINATION, destination);
    list->Dispatch((a.width + 63) / 64, a.height, 1);
    return true;
}
