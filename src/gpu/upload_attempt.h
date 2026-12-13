#pragma once

#include "d3d12.h"

#include "common/types.h"

// Heap selection and fallback for CPU-writable upload buffers (descriptor shadows, command
// allocator upload memory, upload GpuRings), shared by production call sites and exercised
// directly by tests with simulated and real devices.
//
// Attempt order for a CPU-writable buffer: GPU_UPLOAD (ReBAR video memory) when the device
// reports support, optionally write-combined L0 system memory (rings only), then a standard
// upload heap. UMA rings skip straight to the standard upload heap. A CPU-writable=false
// request (default-heap rings) tries only the default heap.
//
// run_upload_heap_attempts owns the fallback policy: a creation or Map failure moves to the
// next attempt on a fresh resource (never a second Map on the failed one), a failed Map
// releases its resource exactly once, and a device-loss HRESULT stops the loop at once
// (no heap type will succeed then). Callbacks must leave the out-resource null on failure.

enum UploadHeapKind : u32 {
    UPLOAD_HEAP_GPU_UPLOAD,
    UPLOAD_HEAP_WC_L0,
    UPLOAD_HEAP_UPLOAD,
    UPLOAD_HEAP_DEFAULT,
};

struct UploadHeapAttemptSpec {
    UploadHeapKind kind;
    bool local; // placement for accounting only: true for video-memory heaps (default, GPU_UPLOAD),
                // false for system-memory heaps; classifies usage counters, not residency
};

// The heap properties of one attempt kind.
inline D3D12_HEAP_PROPERTIES upload_heap_properties(UploadHeapKind kind) {
    switch (kind) {
    case UPLOAD_HEAP_GPU_UPLOAD:
        return {D3D12_HEAP_TYPE_GPU_UPLOAD};
    case UPLOAD_HEAP_WC_L0:
        return {D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_MEMORY_POOL_L0, 0, 0};
    case UPLOAD_HEAP_UPLOAD:
        return {D3D12_HEAP_TYPE_UPLOAD};
    case UPLOAD_HEAP_DEFAULT:
        return {D3D12_HEAP_TYPE_DEFAULT};
    }
    return {D3D12_HEAP_TYPE_UPLOAD};
}

// Writes the attempt list into out_specs (room for 3) and returns its length.
inline u32 upload_heap_attempt_specs(bool cpu_writable, bool uma, bool gpu_upload_supported,
                                     bool write_combined_fallback, UploadHeapAttemptSpec* out_specs) {
    u32 n = 0;
    if (!cpu_writable) {
        out_specs[n++] = {UPLOAD_HEAP_DEFAULT, true};
        return n;
    }
    if (!uma) {
        if (gpu_upload_supported)
            out_specs[n++] = {UPLOAD_HEAP_GPU_UPLOAD, true};
        if (write_combined_fallback)
            out_specs[n++] = {UPLOAD_HEAP_WC_L0, false};
    }
    out_specs[n++] = {UPLOAD_HEAP_UPLOAD, false};
    return n;
}

struct UploadHeapOps {
    HRESULT (*create)(void* ctx, const UploadHeapAttemptSpec& spec, void** out_resource);
    HRESULT (*map)(void* ctx, void* resource);
    void (*release)(void* ctx, void* resource);
    bool (*lost)(HRESULT hr);
    void* ctx;
};

// The one production adapter behind UploadHeapOps create/map/release: creates the buffer for
// an attempt on the given device, Maps it write-only when do_map (default-heap rings never
// Map), and Releases it. Device-loss recognition is the caller's lost predicate (production
// passes gpu_device_lost). Shared by every production call site and the real-device test;
// simulated-device tests keep their own scripted ops.
struct UploadHeapDeviceCtx {
    ID3D12Device13* device;
    const D3D12_RESOURCE_DESC1* desc;
    void** mapped; // Map destination when do_map
    bool do_map;
};

inline HRESULT upload_heap_device_create(void* ctx_v, const UploadHeapAttemptSpec& spec, void** out) {
    UploadHeapDeviceCtx* ctx = (UploadHeapDeviceCtx*)ctx_v;
    D3D12_HEAP_PROPERTIES props = upload_heap_properties(spec.kind);
    ID3D12Resource* buffer = nullptr;
    HRESULT hr = ctx->device->CreateCommittedResource3(&props, D3D12_HEAP_FLAG_NONE, ctx->desc,
                                                       D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                       nullptr, IID_PPV_ARGS(&buffer));
    *out = buffer;
    return hr;
}

inline HRESULT upload_heap_device_map(void* ctx_v, void* resource) {
    UploadHeapDeviceCtx* ctx = (UploadHeapDeviceCtx*)ctx_v;
    if (!ctx->do_map)
        return S_OK;
    D3D12_RANGE none = {0, 0}; // CPU-write-only: never read back
    return ((ID3D12Resource*)resource)->Map(0, &none, ctx->mapped);
}

inline void upload_heap_device_release(void*, void* resource) {
    ((ID3D12Resource*)resource)->Release();
}

// Tries each spec in order until one creates and maps. On success returns S_OK with the live
// resource in resource_out (caller owns it) and its spec in chosen_out when non-null. On
// failure returns the last HRESULT and leaves resource_out null.
inline HRESULT run_upload_heap_attempts(const UploadHeapAttemptSpec* specs, u32 count,
                                        const UploadHeapOps& ops, void** resource_out,
                                        UploadHeapAttemptSpec* chosen_out) {
    *resource_out = nullptr;
    HRESULT hr = E_FAIL;
    for (u32 i = 0; i != count; i++) {
        void* resource = nullptr;
        hr = ops.create(ops.ctx, specs[i], &resource);
        if (SUCCEEDED(hr)) {
            if (resource) {
                hr = ops.map(ops.ctx, resource);
                if (FAILED(hr))
                    ops.release(ops.ctx, resource); // exactly once, then fall back
            } else {
                hr = E_FAIL;
            }
            if (SUCCEEDED(hr)) {
                *resource_out = resource;
                if (chosen_out)
                    *chosen_out = specs[i];
                return hr;
            }
        }
        if (ops.lost(hr))
            break; // device loss: no heap type will succeed, do not retry
    }
    return hr;
}
