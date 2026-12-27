#include "gpu/indirect_check.h"
#include "gpu/pix_events.h"

#include <stdlib.h>
#include <string.h>

#include <dxgi1_6.h>

#include "common/log.h"
#include "shaders/indirect_check_batch_cs.h"
#include "shaders/indirect_check_batch_wide_cs.h"
#include "shaders/indirect_check_cs.h"
#include "shaders/indirect_check_wide_cs.h"

// A check as the shader reads it (Check in shaders/indirect_check.hlsl): root constants, or a table's row.
struct CheckRow {
    u32 kind;
    u32 stride;
    u32 max_count;
    u32 index_limit; // mesh dispatches: the slot of their mesh program
    u32 records; // bytes from where the pass binds each buffer
    u32 count;   // NO_COUNT: max_count records
    u32 copies;
    u32 first;
};
static_assert(sizeof(CheckRow) == INDIRECT_CHECK_BATCH_ROW, "batch row layout");
static_assert(sizeof(D3D12_DISPATCH_ARGUMENTS) <= INDIRECT_CHECK_BATCH_HEADER, "batch table layout");

#define NO_COUNT 0xFFFFFFFFu

#define ROOT_CHECK       0
#define ROOT_RECORDS     1
#define ROOT_COUNT       2
#define ROOT_TABLE       3
#define ROOT_DESTINATION 4
#define ROOT_ZEROED      5

// Bytes of a buffer the rows of a batch reach, from half as much before what its first check reads.
#define BATCH_WINDOW (1ull << 31)

// How often (at most) the batching line is logged, and only when checks were recorded since.
#define STATS_INTERVAL_MS 10000

// Copies of the zeroed-record counters the CPU reads: a ring of them, so a copy the GPU is still making
// (or that sits in a list not submitted yet) never hides the others. The counters only grow, so the
// largest value of any copy is the latest the GPU finished.
#define REPORT_SLOTS       16
#define REPORT_INTERVAL_MS 4000

// What mesh records held in Y and Z, by a hash of their mesh program: programs sharing a slot share the
// check too when either needs it. The bits, as in the shader, are only ever added.
#define INDIRECT_CHECK_MESH_SLOTS 4096u // power of two
#define MESH_AS_IS                1u
#define MESH_IGNORED              2u

// Dwords of the counters: a count per kind, then the mesh slots.
#define COUNTER_DWORDS (INDIRECT_CHECK_KINDS + INDIRECT_CHECK_MESH_SLOTS)
static_assert(INDIRECT_CHECK_KINDS == 4, "KINDS in shaders/indirect_check.hlsl");

static struct {
    ID3D12RootSignature* signature;
    ID3D12PipelineState* pipeline;
    ID3D12PipelineState* batch_pipeline;
    ID3D12CommandSignature* batch_signature; // null: every check is a pass of its own
    bool wide;                               // gpu_indirect_check_wide_dispatch
    ID3D12Resource* counters;                // COUNTER_DWORDS, written by the shader's atomics
    u64 counters_address;
    ID3D12Resource* readback; // REPORT_SLOTS copies of the counters
    const volatile u32* copies;
    volatile u8 mesh_seen[INDIRECT_CHECK_MESH_SLOTS]; // MESH_ bits, as of the last report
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

static volatile long g_armed;

void gpu_indirect_check_arm() {
    if (!g_armed && !InterlockedExchange(&g_armed, 1))
        LOG_I("gpu", "work was skipped: indirect records are checked from here on");
}

bool gpu_indirect_check_armed() {
    return g_armed != 0;
}

bool gpu_indirect_check_init(ID3D12Device* device) {
    const char* forced = getenv("SLUDGE_INDIRECT_CHECK");
    if (forced && forced[0] == '1')
        InterlockedExchange(&g_armed, 1);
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
                             D3D12_RESOURCE_STATE_COMMON, COUNTER_DWORDS * 4);
    g.readback = make_buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                             D3D12_RESOURCE_STATE_COPY_DEST, REPORT_SLOTS * COUNTER_DWORDS * 4);
    void* mapped = nullptr;
    if (!g.counters || !g.readback || FAILED(g.readback->Map(0, nullptr, &mapped))) {
        gpu_indirect_check_shutdown();
        return false;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC bd = {};
    bd.pRootSignature = g.signature;
    bd.CS = {k_indirect_check_batch_cs, sizeof(k_indirect_check_batch_cs)};
    if (wide)
        bd.CS = {k_indirect_check_batch_wide_cs, sizeof(k_indirect_check_batch_wide_cs)};
    hr = device->CreateComputePipelineState(&bd, IID_PPV_ARGS(&g.batch_pipeline));
    D3D12_INDIRECT_ARGUMENT_DESC argument = {};
    argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    D3D12_COMMAND_SIGNATURE_DESC sd = {};
    sd.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
    sd.NumArgumentDescs = 1;
    sd.pArgumentDescs = &argument;
    if (SUCCEEDED(hr))
        hr = device->CreateCommandSignature(&sd, nullptr, IID_PPV_ARGS(&g.batch_signature));
    if (FAILED(hr)) {
        LOG_W("gpu", "cannot make the batched indirect record check (0x%08lx); every check is a pass of its "
              "own",
              (unsigned long)hr);
        g.batch_signature = nullptr;
    }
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
    if (g.batch_pipeline)
        g.batch_pipeline->Release();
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

static u32 mesh_slot(u64 program) {
    return (u32)((program * 0x9E3779B97F4A7C15ull) >> 40) & (INDIRECT_CHECK_MESH_SLOTS - 1);
}

bool gpu_indirect_check_mesh_as_is(u64 program) {
    return g.mesh_seen[mesh_slot(program)] == MESH_AS_IS;
}

static CheckRow check_row(const IndirectCheck& c) {
    u32 limit = c.kind == INDIRECT_CHECK_DISPATCH_MESH ? mesh_slot(c.mesh_program) : c.index_limit;
    return {c.kind, c.stride, c.max_count, limit, 0, c.count ? 0 : NO_COUNT, 0, 0};
}

bool gpu_indirect_check(ID3D12GraphicsCommandList7* list, const IndirectCheck& c) {
    if (!g.pipeline || !c.max_count || c.max_count > INDIRECT_CHECK_MAX_RECORDS)
        return false;
    CheckRow row = check_row(c);
    InterlockedIncrement(&g.per_call);
    SLUDGE_PIX_GPU(list, "Indirect/Validate arguments");
    list->SetComputeRootSignature(g.signature);
    list->SetPipelineState(g.pipeline);
    list->SetComputeRoot32BitConstants(ROOT_CHECK, sizeof(row) / 4, &row, 0);
    list->SetComputeRootShaderResourceView(ROOT_RECORDS, c.records);
    list->SetComputeRootShaderResourceView(ROOT_COUNT, c.count ? c.count : c.records); // unread without one
    list->SetComputeRootUnorderedAccessView(ROOT_DESTINATION,
                                            c.destination->GetGPUVirtualAddress() + c.offset);
    list->SetComputeRootUnorderedAccessView(ROOT_ZEROED, g.counters_address);
    list->Dispatch(gpu_indirect_check_batch_rows(c), 1, 1);
    buffer_barrier(list, c.destination, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                   D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
    return true;
}

bool gpu_indirect_check_batching() {
    return g.batch_signature != nullptr;
}

u32 gpu_indirect_check_batch_rows(const IndirectCheck& c) {
    return (c.max_count + 63) / 64;
}

// Where a batch binds `buffer`, whose `address` its first check reads.
static u64 batch_base(ID3D12Resource* buffer, u64 address) {
    u64 start = buffer->GetGPUVirtualAddress();
    return address - start > BATCH_WINDOW / 2 ? address - BATCH_WINDOW / 2 : start;
}

static bool in_window(u64 base, u64 address, u64 bytes) {
    return address >= base && address - base + bytes <= BATCH_WINDOW;
}

bool gpu_indirect_check_batch_takes(const IndirectCheckBatch& b, const IndirectCheck& c) {
    return b.table && c.max_count && gpu_indirect_check_batch_rows(c) <= b.capacity - b.rows &&
           c.destination == b.destination && c.records_buffer == b.records_buffer &&
           in_window(b.records_base, c.records, (u64)c.max_count * c.stride) &&
           in_window(0, c.offset, gpu_indirect_check_bytes(c.kind, c.max_count)) &&
           (!c.count || (c.count_buffer == b.count_buffer && in_window(b.count_base, c.count, 4)));
}

void gpu_indirect_check_batch_put(IndirectCheckBatch* b, const IndirectCheck& c, bool count_stats) {
    CheckRow row = check_row(c);
    row.records = (u32)(c.records - b->records_base);
    if (c.count)
        row.count = (u32)(c.count - b->count_base);
    row.copies = (u32)c.offset;
    for (u32 n = gpu_indirect_check_batch_rows(c); n; n--) {
        memcpy(b->table + INDIRECT_CHECK_BATCH_HEADER + (u64)b->rows++ * sizeof(row), &row, sizeof(row));
        row.first += 64;
    }
    D3D12_DISPATCH_ARGUMENTS groups = {b->rows, 1, 1};
    memcpy(b->table, &groups, sizeof(groups));
    if (count_stats)
        InterlockedIncrement(&g.batched);
    else
        b->pending_count++;
}

void gpu_indirect_check_batch_note(u32 count) {
    if (count)
        InterlockedExchangeAdd(&g.batched, (long)count);
}

bool gpu_indirect_check_batch_begin(ID3D12GraphicsCommandList7* list, IndirectCheckBatch* b, u8* cpu,
                                    ID3D12Resource* table, u64 offset, u32 capacity,
                                    const IndirectCheck& c) {
    if (!g.batch_signature)
        return false;
    // Without a count, the batch takes counts in the records' buffer.
    ID3D12Resource* count_buffer = c.count ? c.count_buffer : c.records_buffer;
    IndirectCheckBatch opened = {cpu,
                                 0,
                                 capacity,
                                 c.records_buffer,
                                 count_buffer,
                                 c.destination,
                                 batch_base(c.records_buffer, c.records),
                                 batch_base(count_buffer, c.count ? c.count : c.records),
                                 0};
    if (!gpu_indirect_check_batch_takes(opened, c))
        return false;
    *b = opened;
    gpu_indirect_check_batch_put(b, c);
    InterlockedIncrement(&g.batches);
    SLUDGE_PIX_GPU(list, "Indirect/Validate batch");
    list->SetComputeRootSignature(g.signature);
    list->SetPipelineState(g.batch_pipeline);
    list->SetComputeRootShaderResourceView(ROOT_RECORDS, b->records_base);
    list->SetComputeRootShaderResourceView(ROOT_COUNT, b->count_base);
    list->SetComputeRootShaderResourceView(ROOT_TABLE, table->GetGPUVirtualAddress() + offset +
                                                           INDIRECT_CHECK_BATCH_HEADER);
    list->SetComputeRootUnorderedAccessView(ROOT_DESTINATION, b->destination->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(ROOT_ZEROED, g.counters_address);
    list->ExecuteIndirect(g.batch_signature, 1, table, offset, nullptr, 0);
    buffer_barrier(list, b->destination, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                   D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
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
            u32 v = g.copies[s * COUNTER_DWORDS + k];
            if (v > out[k])
                out[k] = v;
        }
}

static void take_mesh_notes() {
    for (u32 s = 0; s < REPORT_SLOTS; s++) {
        const volatile u32* notes = g.copies + s * COUNTER_DWORDS + INDIRECT_CHECK_KINDS;
        for (u32 i = 0; i < INDIRECT_CHECK_MESH_SLOTS; i++)
            if (u32 seen = notes[i])
                g.mesh_seen[i] |= (u8)seen;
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
    take_mesh_notes();
    log_stats(now);
    u32 slot = (u32)InterlockedIncrement(&g.next_slot) % REPORT_SLOTS;
    buffer_barrier(list, g.counters, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COPY,
                   D3D12_BARRIER_ACCESS_COPY_SOURCE);
    list->CopyBufferRegion(g.readback, (u64)slot * COUNTER_DWORDS * 4, g.counters, 0, COUNTER_DWORDS * 4);
    buffer_barrier(list, g.counters, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                   D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
}
