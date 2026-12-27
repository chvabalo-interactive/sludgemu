#include "gpu/timestamps.h"
#include "gpu/pix_events.h"

#include "common/log.h"
#include "gpu/gpu.h"
#include "shaders/timestamp_convert_cs.h"

#define ROOT_PARAMS 0
#define ROOT_STAMP  1
#define ROOT_DST    2
#define ROOT_WINDOW 3

// Timestamp queries are handed out round a ring per heap: each is resolved right after it is written,
// in the same list, so a query is only reused after this many more writes.
#define TIMESTAMP_SLOTS 4096

// The calibration is taken again after this long: the GPU clock and the system clock drift apart.
#define CALIBRATION_MS 1000

static struct {
    ID3D12RootSignature* signature;
    ID3D12PipelineState* pipeline;
    ID3D12QueryHeap* heap;      // graphics and compute lists
    ID3D12QueryHeap* copy_heap; // copy lists (nullptr: the device has no copy queue timestamps)
    volatile long next_slot;
    volatile long next_copy_slot;
    volatile long gpu_writes;
    volatile long system_writes;

    SRWLOCK calibration_lock;
    TimestampConversion conversion;
    u64 conversion_time; // GetTickCount64 time; 0: none yet
} g;

bool gpu_timestamps_init(ID3D12Device* device) {
    InitializeSRWLock(&g.calibration_lock);
    D3D12_QUERY_HEAP_DESC d = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, TIMESTAMP_SLOTS, 0};
    if (FAILED(device->CreateQueryHeap(&d, IID_PPV_ARGS(&g.heap)))) {
        LOG_E("gpu", "cannot create a timestamp query heap; GPU timestamps titles ask for read 0");
        return false;
    }
    gpu_set_name(g.heap, "timestamp writes");
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 o3 = {};
    d.Type = D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP;
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &o3, sizeof(o3))) &&
        o3.CopyQueueTimestampQueriesSupported &&
        SUCCEEDED(device->CreateQueryHeap(&d, IID_PPV_ARGS(&g.copy_heap))))
        gpu_set_name(g.copy_heap, "timestamp writes (copy lists)");
    HRESULT hr = device->CreateRootSignature(0, k_timestamp_convert_cs, sizeof(k_timestamp_convert_cs),
                                             IID_PPV_ARGS(&g.signature));
    if (SUCCEEDED(hr)) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC p = {};
        p.pRootSignature = g.signature;
        p.CS = {k_timestamp_convert_cs, sizeof(k_timestamp_convert_cs)};
        hr = device->CreateComputePipelineState(&p, IID_PPV_ARGS(&g.pipeline));
    }
    if (FAILED(hr))
        LOG_E("gpu", "cannot make the timestamp conversion pipeline (0x%08lx); system timestamps read 0",
              (unsigned long)hr);
    return true;
}

// The conversion from GPU timestamps to the system clock, taken again when it has aged.
static bool conversion(TimestampConversion* out) {
    u64 now = GetTickCount64();
    AcquireSRWLockShared(&g.calibration_lock);
    bool fresh = g.conversion_time && now - g.conversion_time < CALIBRATION_MS;
    if (fresh)
        *out = g.conversion;
    ReleaseSRWLockShared(&g.calibration_lock);
    if (fresh)
        return true;
    u64 gpu, gpu_frequency, cpu;
    LARGE_INTEGER cpu_frequency;
    QueryPerformanceFrequency(&cpu_frequency);
    if (!gpu_clock_calibration(&gpu, &gpu_frequency, &cpu) ||
        !timestamp_conversion(gpu, gpu_frequency, cpu, (u64)cpu_frequency.QuadPart, out))
        return false;
    AcquireSRWLockExclusive(&g.calibration_lock);
    g.conversion = *out;
    g.conversion_time = now ? now : 1;
    ReleaseSRWLockExclusive(&g.calibration_lock);
    return true;
}

static void buffer_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* buffer,
                           D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_ACCESS access_before,
                           D3D12_BARRIER_SYNC sync_after, D3D12_BARRIER_ACCESS access_after) {
    D3D12_BUFFER_BARRIER b = {sync_before, sync_after, access_before, access_after, buffer, 0, UINT64_MAX};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_BUFFER, 1};
    group.pBufferBarriers = &b;
    list->Barrier(1, &group);
}

bool gpu_timestamp_write(ID3D12GraphicsCommandList7* list, D3D12_COMMAND_LIST_TYPE type, bool system,
                         const GpuAddress& dst, const GpuAddress* window, ID3D12Resource* scratch,
                         u64 scratch_offset, bool* compute_state_lost) {
    *compute_state_lost = false;
    bool copy = type == D3D12_COMMAND_LIST_TYPE_COPY;
    ID3D12QueryHeap* heap = copy ? g.copy_heap : g.heap;
    if (!heap || (system && (copy || !g.pipeline || !scratch))) {
        LOG_W_ONCE("gpu", "a %s timestamp write on a %s list can't be recorded; it writes its value (0)",
                   system ? "system" : "GPU", copy ? "copy" : "graphics or compute");
        return false;
    }
    if (dst.offset % 8 || (window && window->offset % 8) || scratch_offset % 8) {
        LOG_W_ONCE("gpu", "timestamp write at an address that isn't 8-byte aligned; it writes its value (0)");
        return false;
    }
    TimestampConversion c;
    if (system && !conversion(&c)) {
        LOG_W_ONCE("gpu", "no clock calibration for system timestamps; they write their value (0)");
        return false;
    }
    u32 slot = (u32)InterlockedIncrement(copy ? &g.next_copy_slot : &g.next_slot) % TIMESTAMP_SLOTS;
    list->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, slot);
    if (!system) {
        list->ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, slot, 1, dst.buffer, dst.offset);
        if (window)
            list->ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, slot, 1, window->buffer, window->offset);
        InterlockedIncrement(&g.gpu_writes);
        return true;
    }
    SLUDGE_PIX_GPU(list, "Queries/Convert timestamp");
    // Resolves write as copies do; the shader reads the timestamp after them.
    list->ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, slot, 1, scratch, scratch_offset);
    buffer_barrier(list, scratch, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                   D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    u32 params[6] = {(u32)c.gpu_reference,
                     (u32)(c.gpu_reference >> 32),
                     (u32)c.system_reference,
                     (u32)(c.system_reference >> 32),
                     (u32)c.ratio,
                     (u32)(c.ratio >> 32)};
    list->SetComputeRootSignature(g.signature);
    list->SetPipelineState(g.pipeline);
    list->SetComputeRoot32BitConstants(ROOT_PARAMS, ARRAY_COUNT(params), params, 0);
    list->SetComputeRootShaderResourceView(ROOT_STAMP, scratch->GetGPUVirtualAddress() + scratch_offset);
    list->SetComputeRootUnorderedAccessView(ROOT_DST, dst.desktop_address);
    list->SetComputeRootUnorderedAccessView(ROOT_WINDOW,
                                            window ? window->desktop_address : dst.desktop_address);
    list->Dispatch(1, 1, 1);
    *compute_state_lost = true;
    InterlockedIncrement(&g.system_writes);
    return true;
}

void gpu_timestamp_counts(u32* gpu, u32* system) {
    *gpu = (u32)InterlockedExchange(&g.gpu_writes, 0);
    *system = (u32)InterlockedExchange(&g.system_writes, 0);
}
