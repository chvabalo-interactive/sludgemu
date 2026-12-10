#include "gpu/indirect_check.h"

#include <stddef.h>
#include <string.h>

#include <dxgi1_6.h>

#include "common/log.h"
#include "shaders/indirect_check_cs.h"
#include "shaders/indirect_check_wide_cs.h"

// The shader's parameters (Params in shaders/indirect_check.hlsl), as root constants.
struct CheckParams {
    u32 kind;
    u32 stride;
    u32 max_count;
    u32 has_count;
    u32 index_limit;
    u32 count_out;
};

#define ROOT_PARAMS      0
#define ROOT_RECORDS     1
#define ROOT_COUNT       2
#define ROOT_DESTINATION 3
#define ROOT_ZEROED      4

// An entry of a batch table (INDIRECT_CHECK_BATCH_ENTRY bytes): the arguments of the pass's command
// signature, in its order (root parameters in increasing order, as command signatures require; the
// root view addresses land 8-byte aligned), then the dispatch.
struct BatchEntry {
    CheckParams params; // ROOT_PARAMS
    u64 records;        // ROOT_RECORDS
    u64 count;          // ROOT_COUNT
    u64 destination;    // ROOT_DESTINATION
    u32 groups[3];
    u32 unused;
};
static_assert(offsetof(BatchEntry, records) == sizeof(CheckParams) && sizeof(CheckParams) % 8 == 0,
              "batch entry layout");
static_assert(sizeof(BatchEntry) == INDIRECT_CHECK_BATCH_ENTRY, "batch entry layout");
static_assert(INDIRECT_CHECK_BATCH_HEADER % 8 == 0, "batch entries keep 8-byte aligned addresses");

// How often (at most) the batching line is logged, and only when checks were recorded since.
#define STATS_INTERVAL_MS 10000

// Copies of the zeroed-record counters the CPU reads: a ring of them, so a copy the GPU is still making
// (or that sits in a list not submitted yet) never hides the others. The counters only grow, so the
// largest value of any copy is the latest the GPU finished.
#define REPORT_SLOTS       16
#define REPORT_INTERVAL_MS 4000

static struct {
    ID3D12RootSignature* signature;
    ID3D12PipelineState* pipeline;
    ID3D12CommandSignature* batch_signature; // null: every check is a pass of its own
    bool compute_batching;                   // batched checks safe on D3D12_COMMAND_LIST_TYPE_COMPUTE
    bool wide;                               // gpu_indirect_check_wide_dispatch
    ID3D12Resource* counters;                // a dword per kind, written by the shader's atomics
    u64 counters_address;
    ID3D12Resource* readback; // REPORT_SLOTS copies of the counters
    const volatile u32* copies;
    volatile s64 next_report; // GetTickCount64 time
    volatile long next_slot;
    volatile long logged;   // bit per kind: its zeroed records were logged
    volatile long per_call; // IndirectCheckStats
    volatile long batched;
    volatile long batches;
    volatile s64 next_stats; // GetTickCount64 time
    long logged_per_call;    // as of the last batching line (written by the thread logging it)
    long logged_batched;
    long logged_batches;
} g;

static ID3D12Resource* make_buffer(ID3D12Device* device, D3D12_HEAP_TYPE type, D3D12_RESOURCE_FLAGS flags,
                                   D3D12_RESOURCE_STATES state, u64 size) {
    D3D12_HEAP_PROPERTIES heap = {type};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ID3D12Resource* buffer = nullptr;
    // Committed resources start zeroed: the counters count from 0.
    HRESULT hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                                 IID_PPV_ARGS(&buffer));
    if (FAILED(hr)) {
        LOG_E("gpu", "cannot create a buffer for indirect record checks (0x%08lx)", (unsigned long)hr);
        return nullptr;
    }
    return buffer;
}

static void buffer_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* buffer,
                           D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_ACCESS access_before,
                           D3D12_BARRIER_SYNC sync_after, D3D12_BARRIER_ACCESS access_after) {
    D3D12_BUFFER_BARRIER b = {sync_before, sync_after, access_before, access_after, buffer, 0, UINT64_MAX};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_BUFFER, 1};
    group.pBufferBarriers = &b;
    list->Barrier(1, &group);
}

// The PCI vendor of the device's adapter, 0 if not known.
static u32 adapter_vendor(ID3D12Device* device) {
    IDXGIFactory4* factory = nullptr;
    IDXGIAdapter1* adapter = nullptr;
    DXGI_ADAPTER_DESC1 desc = {};
    if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) &&
        SUCCEEDED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))))
        adapter->GetDesc1(&desc);
    if (adapter)
        adapter->Release();
    if (factory)
        factory->Release();
    return desc.VendorId;
}

#define VENDOR_AMD    0x1002
#define VENDOR_NVIDIA 0x10DE

bool gpu_indirect_check_init(ID3D12Device* device) {
    // Console titles dispatch indirectly with more than D3D12's 65535 groups in X. AMD and NVIDIA hardware
    // run grids that wide (their other APIs expose it); D3D12 leaves such arguments undefined, so other
    // GPUs keep the D3D12 limit and those records run empty.
    u32 vendor = adapter_vendor(device);
    bool wide = vendor == VENDOR_AMD || vendor == VENDOR_NVIDIA;
    g.wide = wide;
    const void* code = wide ? (const void*)k_indirect_check_wide_cs : (const void*)k_indirect_check_cs;
    usize code_size = wide ? sizeof(k_indirect_check_wide_cs) : sizeof(k_indirect_check_cs);
    HRESULT hr = device->CreateRootSignature(0, code, code_size, IID_PPV_ARGS(&g.signature));
    if (SUCCEEDED(hr)) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
        d.pRootSignature = g.signature;
        d.CS = {code, code_size};
        hr = device->CreateComputePipelineState(&d, IID_PPV_ARGS(&g.pipeline));
    }
    if (FAILED(hr)) {
        LOG_E("gpu", "cannot make the indirect record check pipeline (0x%08lx); indirect work is skipped",
              (unsigned long)hr);
        gpu_indirect_check_shutdown();
        return false;
    }
    g.counters = make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                             D3D12_RESOURCE_STATE_COMMON, INDIRECT_CHECK_KINDS * 4);
    g.readback = make_buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                             D3D12_RESOURCE_STATE_COPY_DEST, REPORT_SLOTS * INDIRECT_CHECK_KINDS * 4);
    void* mapped = nullptr;
    if (!g.counters || !g.readback || FAILED(g.readback->Map(0, nullptr, &mapped))) {
        gpu_indirect_check_shutdown();
        return false;
    }
    // The batch pass: an ExecuteIndirect of dispatches, each setting the check's root arguments first.
    D3D12_INDIRECT_ARGUMENT_DESC arguments[5] = {};
    arguments[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
    arguments[0].Constant.RootParameterIndex = ROOT_PARAMS;
    arguments[0].Constant.DestOffsetIn32BitValues = 0;
    arguments[0].Constant.Num32BitValuesToSet = sizeof(CheckParams) / 4;
    arguments[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW;
    arguments[1].ShaderResourceView.RootParameterIndex = ROOT_RECORDS;
    arguments[2].Type = D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW;
    arguments[2].ShaderResourceView.RootParameterIndex = ROOT_COUNT;
    arguments[3].Type = D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW;
    arguments[3].UnorderedAccessView.RootParameterIndex = ROOT_DESTINATION;
    arguments[4].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    D3D12_COMMAND_SIGNATURE_DESC sd = {};
    sd.ByteStride = INDIRECT_CHECK_BATCH_ENTRY;
    sd.NumArgumentDescs = ARRAY_COUNT(arguments);
    sd.pArgumentDescs = arguments;
    hr = device->CreateCommandSignature(&sd, g.signature, IID_PPV_ARGS(&g.batch_signature));
    if (FAILED(hr)) {
        LOG_W("gpu",
              "cannot make the batched indirect record check signature (0x%08lx); every check is "
              "a pass of its own",
              (unsigned long)hr);
        g.batch_signature = nullptr;
    }
    // On AMD RDNA 4 (captured via RGD on RX 9060 XT, Adrenalin 26.11.2, 0x887a0006 with no page fault),
    // PAL's multi-argument ExecuteIndirect command generator followed by the batch barrier before
    // DispatchIndirect hangs async compute queues. Keep compute queues on per-call checks on AMD while
    // keeping direct queues batched on all vendors and compute queues batched on non-AMD vendors.
    g.compute_batching = g.batch_signature != nullptr && vendor != VENDOR_AMD;
    g.counters_address = g.counters->GetGPUVirtualAddress();
    g.copies = (const volatile u32*)mapped;
    g.next_report = 0;
    g.next_slot = 0;
    g.logged = 0;
    return true;
}

void gpu_indirect_check_shutdown() {
    if (g.readback)
        g.readback->Release();
    if (g.counters)
        g.counters->Release();
    if (g.batch_signature)
        g.batch_signature->Release();
    if (g.pipeline)
        g.pipeline->Release();
    if (g.signature)
        g.signature->Release();
    g = {};
}

u32 gpu_indirect_check_record_bytes(IndirectCheckKind kind) {
    return kind == INDIRECT_CHECK_DRAW_INDEXED ? (u32)sizeof(D3D12_DRAW_INDEXED_ARGUMENTS)
           : kind == INDIRECT_CHECK_DRAW       ? (u32)sizeof(D3D12_DRAW_ARGUMENTS)
                                               : (u32)sizeof(D3D12_DISPATCH_ARGUMENTS);
}

bool gpu_indirect_check_wide_dispatch() {
    return g.wide;
}

u64 gpu_indirect_check_bytes(IndirectCheckKind kind, u32 max_count) {
    return (u64)max_count * gpu_indirect_check_record_bytes(kind) + 4;
}

static CheckParams check_params(const IndirectCheck& c) {
    CheckParams p;
    p.kind = c.kind;
    p.stride = c.stride;
    p.max_count = c.max_count;
    p.has_count = c.count != 0;
    p.index_limit = c.index_limit;
    p.count_out = c.max_count * gpu_indirect_check_record_bytes(c.kind);
    return p;
}

bool gpu_indirect_check(ID3D12GraphicsCommandList7* list, const IndirectCheck& c) {
    if (!g.pipeline || !c.max_count || c.max_count > INDIRECT_CHECK_MAX_RECORDS)
        return false;
    CheckParams p = check_params(c);
    InterlockedIncrement(&g.per_call);
    list->SetComputeRootSignature(g.signature);
    list->SetPipelineState(g.pipeline);
    list->SetComputeRoot32BitConstants(ROOT_PARAMS, sizeof(p) / 4, &p, 0);
    list->SetComputeRootShaderResourceView(ROOT_RECORDS, c.records);
    list->SetComputeRootShaderResourceView(ROOT_COUNT, c.count ? c.count : c.records); // unread without one
    list->SetComputeRootUnorderedAccessView(ROOT_DESTINATION,
                                            c.destination->GetGPUVirtualAddress() + c.offset);
    list->SetComputeRootUnorderedAccessView(ROOT_ZEROED, g.counters_address);
    list->Dispatch((c.max_count + 63) / 64, 1, 1);
    buffer_barrier(list, c.destination, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                   D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
    return true;
}

bool gpu_indirect_check_batching() {
    return g.batch_signature != nullptr;
}

bool gpu_indirect_check_compute_batching() {
    return g.compute_batching;
}

bool gpu_indirect_check_batch_put(u8* table, u32 index, const IndirectCheck& c) {
    if (!g.pipeline || !c.max_count || c.max_count > INDIRECT_CHECK_MAX_RECORDS ||
        index >= INDIRECT_CHECK_BATCH_MAX)
        return false;
    BatchEntry e;
    e.records = c.records;
    e.count = c.count ? c.count : c.records; // unread without one
    e.destination = c.destination->GetGPUVirtualAddress() + c.offset;
    e.params = check_params(c);
    e.groups[0] = (c.max_count + 63) / 64;
    e.groups[1] = 1;
    e.groups[2] = 1;
    e.unused = 0;
    // Built whole, then copied: the table is write-combined memory, never read back.
    memcpy(table + INDIRECT_CHECK_BATCH_HEADER + (u64)index * INDIRECT_CHECK_BATCH_ENTRY, &e, sizeof(e));
    u32 count = index + 1;
    memcpy(table, &count, 4);
    InterlockedIncrement(&g.batched);
    return true;
}

bool gpu_indirect_check_batch_begin(ID3D12GraphicsCommandList7* list, ID3D12Resource* table, u64 offset,
                                    u32 capacity) {
    if (!g.batch_signature || !capacity || capacity > INDIRECT_CHECK_BATCH_MAX)
        return false;
    InterlockedIncrement(&g.batches);
    list->SetComputeRootSignature(g.signature);
    list->SetPipelineState(g.pipeline);
    list->SetComputeRootUnorderedAccessView(ROOT_ZEROED, g.counters_address);
    list->ExecuteIndirect(g.batch_signature, capacity, table, offset + INDIRECT_CHECK_BATCH_HEADER, table,
                          offset);
    // The batch's copies are spread over the allocator's scratch buffers: one global barrier covers them
    // all (and only orders our compute writes before indirect argument reads, as the per-call one does).
    D3D12_GLOBAL_BARRIER b = {D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                              D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_GLOBAL, 1};
    group.pGlobalBarriers = &b;
    list->Barrier(1, &group);
    return true;
}

void gpu_indirect_check_stats(IndirectCheckStats* out) {
    out->per_call = (u32)g.per_call;
    out->batched = (u32)g.batched;
    out->batches = (u32)g.batches;
}

// At most every STATS_INTERVAL_MS, when checks were recorded since the last line: how many went in
// batches and how many passes (with their barriers) that saved.
static void log_stats(s64 now) {
    s64 due = g.next_stats;
    if (now < due || InterlockedCompareExchange64(&g.next_stats, now + STATS_INTERVAL_MS, due) != due)
        return;
    long per_call = g.per_call, batched = g.batched, batches = g.batches;
    long d_per_call = per_call - g.logged_per_call;
    long d_batched = batched - g.logged_batched;
    long d_batches = batches - g.logged_batches;
    if (!d_per_call && !d_batched)
        return;
    g.logged_per_call = per_call;
    g.logged_batched = batched;
    g.logged_batches = batches;
    LOG_I("gpu",
          "indirect record checks: %ld in %ld batch passes (%ld passes and barriers saved), %ld per call",
          d_batched, d_batches, d_batched - d_batches, d_per_call);
}

void gpu_indirect_check_counts(u32 out[INDIRECT_CHECK_KINDS]) {
    for (u32 k = 0; k < INDIRECT_CHECK_KINDS; k++)
        out[k] = 0;
    if (!g.copies)
        return;
    for (u32 s = 0; s < REPORT_SLOTS; s++)
        for (u32 k = 0; k < INDIRECT_CHECK_KINDS; k++) {
            u32 v = g.copies[s * INDIRECT_CHECK_KINDS + k];
            if (v > out[k])
                out[k] = v;
        }
}

// Logs the counts once a kind turns up zeroed records it hadn't before.
static void log_new_counts() {
    u32 n[INDIRECT_CHECK_KINDS];
    gpu_indirect_check_counts(n);
    long seen = 0;
    for (u32 k = 0; k < INDIRECT_CHECK_KINDS; k++)
        if (n[k])
            seen |= 1l << k;
    long before = InterlockedOr(&g.logged, seen);
    if (seen & ~before)
        LOG_W(
            "gpu",
            "indirect records outside desktop limits zeroed or clamped: dispatch %u, mesh %u, indexed draw %u, "
            "draw %u (work that should have written them was likely skipped)",
            n[INDIRECT_CHECK_DISPATCH], n[INDIRECT_CHECK_DISPATCH_MESH], n[INDIRECT_CHECK_DRAW_INDEXED],
            n[INDIRECT_CHECK_DRAW]);
}

void gpu_indirect_check_report(ID3D12GraphicsCommandList7* list, bool force) {
    if (!g.copies)
        return;
    s64 now = (s64)GetTickCount64();
    s64 due = g.next_report;
    if (!force &&
        (now < due || InterlockedCompareExchange64(&g.next_report, now + REPORT_INTERVAL_MS, due) != due))
        return;
    log_new_counts(); // from copies recorded before
    log_stats(now);
    u32 slot = (u32)InterlockedIncrement(&g.next_slot) % REPORT_SLOTS;
    buffer_barrier(list, g.counters, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COPY,
                   D3D12_BARRIER_ACCESS_COPY_SOURCE);
    list->CopyBufferRegion(g.readback, (u64)slot * INDIRECT_CHECK_KINDS * 4, g.counters, 0,
                           INDIRECT_CHECK_KINDS * 4);
    buffer_barrier(list, g.counters, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                   D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
}
