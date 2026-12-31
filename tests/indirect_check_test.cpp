// Indirect record checks (gpu/indirect_check.h) on the GPU: good and bad records of each checked kind go
// through the check and ExecuteIndirect with the desktop signatures the command signatures make (records
// at their own size), and the test compares what the desktop GPU ran and the zeroed counts with what the
// limits allow.

#include <string.h>

#include "dxil_test_gpu.h"
#include "gpu/indirect_check.h"
#include "shaders/indirect_test_cs.h"
#include "shaders/indirect_test_ms.h"
#include "shaders/indirect_test_vs.h"
#include "test.h"

// Bytes of the title's records area (upload heap) and of the check's destination.
#define RECORDS_BYTES KiB(4)
#define SCRATCH_BYTES KiB(64)

struct IndirectTest {
    Gpu g;
    u64 mesh_program; // of mesh dispatches' checks
    ID3D12GraphicsCommandList7* list;
    ID3D12Resource* records; // upload heap: the title's records, then counts
    u8* mapped;
    ID3D12Resource* title; // `records` copied on the GPU, as titles' GPU work writes them
    ID3D12Resource* scratch;
    ID3D12Resource* counter; // u0 of the test shaders
    ID3D12Resource* readback;
    u32* read;
    ID3D12QueryHeap* stats;
    ID3D12RootSignature* signature;
    ID3D12PipelineState* compute;
    ID3D12PipelineState* mesh;
    ID3D12PipelineState* draw;
    ID3D12Resource* indices; // INDEX_COUNT 16-bit indices
    ID3D12Resource* table;   // upload heap: a batch table, then filler for the scratch
    u8* table_mapped;
    ID3D12Resource* depth; // 1x1 D32_FLOAT so AMD RDNA doesn't skip null-output draws in IA stats
    ID3D12DescriptorHeap* dsv_heap;
};

// Bytes of the batch table buffer; its second half holds the filler.
#define TABLE_BYTES KiB(64)

#define INDEX_COUNT 100

static void release(IUnknown* object) {
    if (object)
        object->Release();
}

static ID3D12Resource* buffer(ID3D12Device* device, D3D12_HEAP_TYPE type, D3D12_RESOURCE_FLAGS flags,
                              D3D12_RESOURCE_STATES state, u64 bytes) {
    D3D12_HEAP_PROPERTIES heap = {type};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ID3D12Resource* r = nullptr;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

static void begin(IndirectTest& t) {
    t.g.allocator->Reset();
    t.list->Reset(t.g.allocator, nullptr);
}

static bool finish(IndirectTest& t) {
    t.list->Close();
    ID3D12CommandList* lists[] = {t.list};
    t.g.queue->ExecuteCommandLists(1, lists);
    t.g.queue->Signal(t.g.fence, ++t.g.fence_value);
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    t.g.fence->SetEventOnCompletion(t.g.fence_value, done);
    WaitForSingleObject(done, 10000);
    CloseHandle(done);
    return t.g.fence->GetCompletedValue() >= t.g.fence_value;
}

static void buffer_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* r,
                           D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_ACCESS access_before,
                           D3D12_BARRIER_SYNC sync_after, D3D12_BARRIER_ACCESS access_after) {
    D3D12_BUFFER_BARRIER b = {sync_before, sync_after, access_before, access_after, r, 0, UINT64_MAX};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_BUFFER, 1};
    group.pBufferBarriers = &b;
    list->Barrier(1, &group);
}

static bool setup(IndirectTest& t) {
    ID3D12Device* d = t.g.device;
    if (FAILED(t.g.list->QueryInterface(IID_PPV_ARGS(&t.list))))
        return false;
    t.records = buffer(d, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ,
                       RECORDS_BYTES);
    t.indices = buffer(d, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ,
                       INDEX_COUNT * 2);
    t.title = buffer(d, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON,
                     RECORDS_BYTES);
    t.scratch = buffer(d, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_COMMON, SCRATCH_BYTES);
    t.counter = buffer(d, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_COMMON, 256);
    t.readback =
        buffer(d, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, 256);
    t.table = buffer(d, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ,
                     TABLE_BYTES);
    if (!t.table || FAILED(t.table->Map(0, nullptr, (void**)&t.table_mapped)))
        return false;
    if (!t.records || !t.title || !t.indices || !t.scratch || !t.counter || !t.readback ||
        FAILED(t.records->Map(0, nullptr, (void**)&t.mapped)) ||
        FAILED(t.readback->Map(0, nullptr, (void**)&t.read)))
        return false;
    u16* idx = nullptr;
    if (FAILED(t.indices->Map(0, nullptr, (void**)&idx)))
        return false;
    for (u32 i = 0; i < INDEX_COUNT; i++)
        idx[i] = (u16)i;
    D3D12_QUERY_HEAP_DESC qd = {D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 1, 0};
    if (FAILED(d->CreateQueryHeap(&qd, IID_PPV_ARGS(&t.stats))) ||
        FAILED(d->CreateRootSignature(0, k_indirect_test_cs, sizeof(k_indirect_test_cs),
                                      IID_PPV_ARGS(&t.signature))))
        return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC cd = {};
    cd.pRootSignature = t.signature;
    cd.CS = {k_indirect_test_cs, sizeof(k_indirect_test_cs)};
    D3D12_HEAP_PROPERTIES def_heap = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC depth_desc = {};
    depth_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    depth_desc.Width = 1;
    depth_desc.Height = 1;
    depth_desc.DepthOrArraySize = 1;
    depth_desc.MipLevels = 1;
    depth_desc.Format = DXGI_FORMAT_D32_FLOAT;
    depth_desc.SampleDesc.Count = 1;
    depth_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE depth_clear = {};
    depth_clear.Format = DXGI_FORMAT_D32_FLOAT;
    depth_clear.DepthStencil.Depth = 1.0f;
    D3D12_DESCRIPTOR_HEAP_DESC dsv_hd = {};
    dsv_hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    dsv_hd.NumDescriptors = 1;
    if (FAILED(d->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &depth_desc,
                                          D3D12_RESOURCE_STATE_DEPTH_WRITE, &depth_clear,
                                          IID_PPV_ARGS(&t.depth))) ||
        FAILED(d->CreateDescriptorHeap(&dsv_hd, IID_PPV_ARGS(&t.dsv_heap))))
        return false;
    d->CreateDepthStencilView(t.depth, nullptr, t.dsv_heap->GetCPUDescriptorHandleForHeapStart());
    D3D12_GRAPHICS_PIPELINE_STATE_DESC gd = {};
    gd.pRootSignature = t.signature;
    gd.VS = {k_indirect_test_vs, sizeof(k_indirect_test_vs)};
    gd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    gd.SampleMask = 0xffffffffu;
    gd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    gd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    gd.RasterizerState.DepthClipEnable = TRUE;
    gd.DepthStencilState.DepthEnable = TRUE;
    gd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    gd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    gd.DSVFormat = DXGI_FORMAT_D32_FLOAT;
    gd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
    gd.SampleDesc.Count = 1;
    if (FAILED(d->CreateComputePipelineState(&cd, IID_PPV_ARGS(&t.compute))) ||
        FAILED(d->CreateGraphicsPipelineState(&gd, IID_PPV_ARGS(&t.draw))))
        return false;
    if (t.g.mesh) {
        // A mesh pipeline with no pixel shader and no targets, through a pipeline state stream.
        struct alignas(void*) Stream {
            alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE root_type;
            ID3D12RootSignature* root;
            alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE ms_type;
            D3D12_SHADER_BYTECODE ms;
            alignas(void*) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE raster_type;
            D3D12_RASTERIZER_DESC raster;
        } stream = {};
        stream.root_type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE;
        stream.root = t.signature;
        stream.ms_type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS;
        stream.ms = {k_indirect_test_ms, sizeof(k_indirect_test_ms)};
        stream.raster_type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER;
        stream.raster.FillMode = D3D12_FILL_MODE_SOLID;
        stream.raster.CullMode = D3D12_CULL_MODE_NONE;
        stream.raster.DepthClipEnable = TRUE;
        D3D12_PIPELINE_STATE_STREAM_DESC sd = {sizeof(stream), &stream};
        ID3D12Device2* d2 = nullptr;
        bool made = SUCCEEDED(d->QueryInterface(IID_PPV_ARGS(&d2))) &&
                    SUCCEEDED(d2->CreatePipelineState(&sd, IID_PPV_ARGS(&t.mesh)));
        release(d2);
        if (!made)
            return false;
    }
    return true;
}

static void teardown(IndirectTest& t) {
    release(t.dsv_heap);
    release(t.depth);
    release(t.table);
    release(t.indices);
    release(t.mesh);
    release(t.draw);
    release(t.compute);
    release(t.signature);
    release(t.stats);
    release(t.readback);
    release(t.counter);
    release(t.scratch);
    release(t.title);
    release(t.records);
    release(t.list);
}

// The desktop signature the command signatures make for a checked kind: records at their own size.
static ID3D12CommandSignature* signature_for(ID3D12Device* d, IndirectCheckKind kind) {
    D3D12_INDIRECT_ARGUMENT_DESC argument = {};
    argument.Type = kind == INDIRECT_CHECK_DRAW_INDEXED ? D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED
                    : kind == INDIRECT_CHECK_DRAW       ? D3D12_INDIRECT_ARGUMENT_TYPE_DRAW
                    : kind == INDIRECT_CHECK_DISPATCH   ? D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH
                                                        : D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
    D3D12_COMMAND_SIGNATURE_DESC desc = {};
    desc.ByteStride = gpu_indirect_check_record_bytes(kind);
    desc.NumArgumentDescs = 1;
    desc.pArgumentDescs = &argument;
    ID3D12CommandSignature* s = nullptr;
    d->CreateCommandSignature(&desc, nullptr, IID_PPV_ARGS(&s));
    return s;
}

// One ExecuteIndirect of `records` (dwords, `stride` bytes apart) through the check. `count` is the count
// buffer's value (~0u: none). Returns what the desktop GPU ran: groups for dispatches, IA vertices for
// draws (~0u if the GPU didn't finish).
static u32 run(IndirectTest& t, IndirectCheckKind kind, const u32* records, u32 record_count, u32 stride,
               u32 max_count, u32 count) {
    ID3D12CommandSignature* sig = signature_for(t.g.device, kind);
    if (!sig)
        return ~0u;
    memset(t.mapped, 0, RECORDS_BYTES);
    for (u32 r = 0; r < record_count; r++)
        memcpy(t.mapped + r * stride, records + r * (gpu_indirect_check_record_bytes(kind) / 4),
               gpu_indirect_check_record_bytes(kind));
    u32 count_at = RECORDS_BYTES - 256;
    memcpy(t.mapped + count_at, &count, 4);
    u64 base = t.title->GetGPUVirtualAddress();

    begin(t);
    // The records reach the title's buffer by GPU work, then a barrier to indirect argument reads, which
    // barriers.cpp extends to the check's reads.
    buffer_barrier(t.list, t.title, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS,
                   D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST);
    t.list->CopyBufferRegion(t.title, 0, t.records, 0, RECORDS_BYTES);
    buffer_barrier(
        t.list, t.title, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
        (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_EXECUTE_INDIRECT | D3D12_BARRIER_SYNC_COMPUTE_SHADING),
        (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT |
                               D3D12_BARRIER_ACCESS_SHADER_RESOURCE));
    // Zero the counter.
    buffer_barrier(t.list, t.counter, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS,
                   D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST);
    t.list->CopyBufferRegion(t.counter, 0, t.records, RECORDS_BYTES - 128, 4); // zeros
    buffer_barrier(t.list, t.counter, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                   D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

    IndirectCheck c;
    c.kind = kind;
    c.records_buffer = t.title;
    c.records = base;
    c.stride = stride;
    c.max_count = max_count;
    c.count_buffer = t.title;
    c.count = count == ~0u ? 0 : base + count_at;
    c.index_limit = INDEX_COUNT;
    c.mesh_program = t.mesh_program;
    c.destination = t.scratch;
    c.offset = 256; // not at the start, as from an allocator's chunk
    bool checked = gpu_indirect_check(t.list, c);
    CHECK(checked);
    u64 count_out = c.offset + (u64)max_count * gpu_indirect_check_record_bytes(kind);
    ID3D12Resource* count_buffer = count == ~0u ? nullptr : t.scratch;
    if (kind == INDIRECT_CHECK_DISPATCH) {
        t.list->SetComputeRootSignature(t.signature);
        t.list->SetPipelineState(t.compute);
        t.list->SetComputeRootUnorderedAccessView(0, t.counter->GetGPUVirtualAddress());
    } else {
        t.list->SetGraphicsRootSignature(t.signature);
        t.list->SetPipelineState(kind == INDIRECT_CHECK_DISPATCH_MESH ? t.mesh : t.draw);
        t.list->SetGraphicsRootUnorderedAccessView(0, t.counter->GetGPUVirtualAddress());
        D3D12_INDEX_BUFFER_VIEW ib = {t.indices->GetGPUVirtualAddress(), INDEX_COUNT * 2,
                                      DXGI_FORMAT_R16_UINT};
        t.list->IASetIndexBuffer(&ib);
        t.list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
        D3D12_VIEWPORT vp = {0, 0, 1, 1, 0, 1};
        D3D12_RECT sc = {0, 0, 1, 1};
        t.list->RSSetViewports(1, &vp);
        t.list->RSSetScissorRects(1, &sc);
        if (kind != INDIRECT_CHECK_DISPATCH_MESH) {
            D3D12_CPU_DESCRIPTOR_HANDLE dsv = t.dsv_heap->GetCPUDescriptorHandleForHeapStart();
            t.list->OMSetRenderTargets(0, nullptr, FALSE, &dsv);
        }
    }
    if (checked) {
        t.list->BeginQuery(t.stats, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
        t.list->ExecuteIndirect(sig, max_count, t.scratch, c.offset, count_buffer,
                                count_buffer ? count_out : 0);
        t.list->EndQuery(t.stats, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    }
    buffer_barrier(t.list, t.counter, D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                   D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE);
    t.list->CopyBufferRegion(t.readback, 0, t.counter, 0, 4);
    if (checked)
        t.list->ResolveQueryData(t.stats, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 1, t.readback, 64);
    gpu_indirect_check_report(t.list, true);
    bool done = finish(t);
    sig->Release();
    if (!done)
        return ~0u;
    if (kind != INDIRECT_CHECK_DRAW_INDEXED && kind != INDIRECT_CHECK_DRAW)
        return t.read[0];
    D3D12_QUERY_DATA_PIPELINE_STATISTICS s;
    memcpy(&s, (const u8*)t.read + 64, sizeof(s));
    return (u32)s.IAVertices;
}

// Records zeroed per kind since `before`.
static void zeroed_since(const u32* before, u32* out) {
    u32 now[INDIRECT_CHECK_KINDS];
    gpu_indirect_check_counts(now);
    for (u32 k = 0; k < INDIRECT_CHECK_KINDS; k++)
        out[k] = now[k] - before[k];
}

// Runs `records` and checks what ran and how many records of `kind` were zeroed (nothing of other kinds).
static void expect(IndirectTest& t, const char* what, IndirectCheckKind kind, const u32* records,
                   u32 record_count, u32 stride, u32 max_count, u32 count, u32 ran, u32 zeroed) {
    u32 before[INDIRECT_CHECK_KINDS], delta[INDIRECT_CHECK_KINDS];
    gpu_indirect_check_counts(before);
    u32 got = run(t, kind, records, record_count, stride, max_count, count);
    zeroed_since(before, delta);
    if (got != ran || delta[kind] != zeroed) {
        printf("FAIL indirect check: %s ran %u (expected %u), zeroed %u (expected %u)\n", what, got, ran,
               delta[kind], zeroed);
        g_failures++;
    }
    for (u32 k = 0; k < INDIRECT_CHECK_KINDS; k++)
        CHECK(k == kind || delta[k] == 0);
}

// Several ExecuteIndirects checked by one batch pass (gpu_indirect_check_batch_begin), each reading its own
// records (two kinds, with and without a count buffer) and its own copies: what ran and what was zeroed
// must be what separate checks give. The copies are filled with other records first, so ExecuteIndirects
// reading copies the pass didn't write run the wrong work.
static void expect_batched(IndirectTest& t) {
    const u32 big = 0x33800000;
    // Title records: at 0, 256, 512 (dispatches, 12 bytes apart) and 768 (draws, 16 bytes apart).
    const u32 a[] = {2, 3, 1, 0x38f4, big, big};              // 6 groups, one zeroed
    const u32 b[] = {1, 1, 1, 0x38f4, big, big};              // a count of 1: 1 group
    const u32 c[] = {(1u << 20) + 1, 1, 1};                   // zeroed
    const u32 d[] = {100, 1, 0, 0, 0x34800000, 0x38f4, 0, 0}; // 100 vertices, one zeroed
    memset(t.mapped, 0, RECORDS_BYTES);
    memcpy(t.mapped, a, sizeof(a));
    memcpy(t.mapped + 256, b, sizeof(b));
    memcpy(t.mapped + 512, c, sizeof(c));
    memcpy(t.mapped + 768, d, sizeof(d));
    const u32 last[] = {5, 1, 1}; // the last of 70 records, the others empty: 5 groups
    memcpy(t.mapped + 1024 + 69 * 12, last, sizeof(last));
    u32 count_at = RECORDS_BYTES - 256;
    u32 one = 1;
    memcpy(t.mapped + count_at, &one, 4);
    // Filler: records of 3s (27 groups per dispatch, 9 vertices per draw).
    u32* filler = (u32*)(t.table_mapped + TABLE_BYTES / 2);
    for (u32 i = 0; i < KiB(4) / 4; i++)
        filler[i] = 3;
    u64 base = t.title->GetGPUVirtualAddress();

    struct Case {
        IndirectCheckKind kind;
        u32 at;
        u32 stride;
        u32 max_count;
        bool counted;
        u64 offset;
    };
    const Case cases[] = {
        {INDIRECT_CHECK_DISPATCH, 0, 12, 2, false, 256},
        {INDIRECT_CHECK_DISPATCH, 256, 12, 2, true, 1024},
        {INDIRECT_CHECK_DISPATCH, 512, 12, 1, false, 2048},
        {INDIRECT_CHECK_DISPATCH, 1024, 12, 70, false, 3200},
        {INDIRECT_CHECK_DRAW, 768, 16, 2, false, 3072},
    };
    IndirectCheckStats stats_before, stats_after;
    gpu_indirect_check_stats(&stats_before);
    u32 before[INDIRECT_CHECK_KINDS], delta[INDIRECT_CHECK_KINDS];
    gpu_indirect_check_counts(before);
    ID3D12CommandSignature* dispatch = signature_for(t.g.device, INDIRECT_CHECK_DISPATCH);
    ID3D12CommandSignature* draw = signature_for(t.g.device, INDIRECT_CHECK_DRAW);
    CHECK(dispatch && draw);
    if (!dispatch || !draw) {
        release(dispatch);
        release(draw);
        return;
    }

    begin(t);
    buffer_barrier(t.list, t.title, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS,
                   D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST);
    t.list->CopyBufferRegion(t.title, 0, t.records, 0, RECORDS_BYTES);
    buffer_barrier(
        t.list, t.title, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
        (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_EXECUTE_INDIRECT | D3D12_BARRIER_SYNC_COMPUTE_SHADING),
        (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT |
                               D3D12_BARRIER_ACCESS_SHADER_RESOURCE));
    buffer_barrier(t.list, t.scratch, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS,
                   D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST);
    t.list->CopyBufferRegion(t.scratch, 0, t.table, TABLE_BYTES / 2, KiB(4));
    buffer_barrier(t.list, t.scratch, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                   D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    buffer_barrier(t.list, t.counter, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS,
                   D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST);
    t.list->CopyBufferRegion(t.counter, 0, t.records, RECORDS_BYTES - 128, 4); // zeros
    buffer_barrier(t.list, t.counter, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                   D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

    // The first entry goes in before the pass is recorded, the others after (as later ExecuteIndirects
    // put theirs), all before the list runs.
    IndirectCheck checks[ARRAY_COUNT(cases)];
    for (u32 i = 0; i < ARRAY_COUNT(cases); i++) {
        IndirectCheck& k = checks[i];
        k.kind = cases[i].kind;
        k.records_buffer = t.title;
        k.records = base + cases[i].at;
        k.stride = cases[i].stride;
        k.max_count = cases[i].max_count;
        k.count_buffer = t.title;
        k.count = cases[i].counted ? base + count_at : 0;
        k.index_limit = INDEX_COUNT;
        k.mesh_program = 0;
        k.destination = t.scratch;
        k.offset = cases[i].offset;
    }
    const u64 table_at = 96; // not at the start, as from an allocator's chunk
    IndirectCheckBatch batch = {};
    CHECK(!gpu_indirect_check_batch_takes(batch, checks[0]));
    bool begun = gpu_indirect_check_batch_begin(t.list, &batch, t.table_mapped + table_at, t.table, table_at,
                                                16, checks[0]);
    CHECK(begun);
    for (u32 i = 1; begun && i < ARRAY_COUNT(cases); i++) {
        bool takes = gpu_indirect_check_batch_takes(batch, checks[i]);
        CHECK(takes);
        if (takes)
            gpu_indirect_check_batch_put(&batch, checks[i]);
    }
    // What the pass can't reach goes in a batch of its own.
    IndirectCheck other = checks[0];
    other.destination = t.counter;
    CHECK(!gpu_indirect_check_batch_takes(batch, other));
    other = checks[0];
    other.records_buffer = t.records;
    CHECK(!gpu_indirect_check_batch_takes(batch, other));
    other = checks[0];
    other.max_count = 16 * 64;
    CHECK(!gpu_indirect_check_batch_takes(batch, other));
    u32 groups_put;
    memcpy(&groups_put, t.table_mapped + table_at, 4);
    CHECK(groups_put == 6); // a group per 64 records

    if (begun) {
        t.list->SetComputeRootSignature(t.signature);
        t.list->SetPipelineState(t.compute);
        t.list->SetComputeRootUnorderedAccessView(0, t.counter->GetGPUVirtualAddress());
        for (u32 i = 0; i < 4; i++) {
            const Case& k = cases[i];
            u64 count_out = k.offset + (u64)k.max_count * gpu_indirect_check_record_bytes(k.kind);
            t.list->ExecuteIndirect(dispatch, k.max_count, t.scratch, k.offset,
                                    k.counted ? t.scratch : nullptr, k.counted ? count_out : 0);
        }
        t.list->SetGraphicsRootSignature(t.signature);
        t.list->SetPipelineState(t.draw);
        t.list->SetGraphicsRootUnorderedAccessView(0, t.counter->GetGPUVirtualAddress());
        t.list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
        D3D12_VIEWPORT vp = {0, 0, 1, 1, 0, 1};
        D3D12_RECT sc = {0, 0, 1, 1};
        t.list->RSSetViewports(1, &vp);
        t.list->RSSetScissorRects(1, &sc);
        D3D12_CPU_DESCRIPTOR_HANDLE dsv = t.dsv_heap->GetCPUDescriptorHandleForHeapStart();
        t.list->OMSetRenderTargets(0, nullptr, FALSE, &dsv);
        t.list->BeginQuery(t.stats, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
        t.list->ExecuteIndirect(draw, cases[4].max_count, t.scratch, cases[4].offset, nullptr, 0);
        t.list->EndQuery(t.stats, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    }
    buffer_barrier(t.list, t.counter, D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                   D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE);
    t.list->CopyBufferRegion(t.readback, 0, t.counter, 0, 4);
    if (begun)
        t.list->ResolveQueryData(t.stats, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 1, t.readback, 64);
    gpu_indirect_check_report(t.list, true);
    bool done = finish(t);
    dispatch->Release();
    draw->Release();
    CHECK(done);
    if (!done || !begun)
        return;
    zeroed_since(before, delta);
    D3D12_QUERY_DATA_PIPELINE_STATISTICS q;
    memcpy(&q, (const u8*)t.read + 64, sizeof(q));
    u32 groups = t.read[0];
    if (groups != 6 + 1 + 5 || q.IAVertices != 100 || delta[INDIRECT_CHECK_DISPATCH] != 2 ||
        delta[INDIRECT_CHECK_DRAW] != 1 || delta[INDIRECT_CHECK_DRAW_INDEXED] != 0 ||
        delta[INDIRECT_CHECK_DISPATCH_MESH] != 0) {
        printf(
            "FAIL indirect check: batch ran %u groups (expected 12) and %llu vertices (expected 100), zeroed "
            "%u dispatches (expected 2) and %u draws (expected 1)\n",
            groups, (unsigned long long)q.IAVertices, delta[INDIRECT_CHECK_DISPATCH],
            delta[INDIRECT_CHECK_DRAW]);
        g_failures++;
    }
    gpu_indirect_check_stats(&stats_after);
    CHECK(stats_after.batched - stats_before.batched == ARRAY_COUNT(cases));
    CHECK(stats_after.batches - stats_before.batches == 1);
    CHECK(stats_after.per_call == stats_before.per_call);

    // Deferred batch stats accounting: count_stats=false accumulates in pending_count until flushed.
    u8 scratch_table[INDIRECT_CHECK_BATCH_HEADER + 4 * INDIRECT_CHECK_BATCH_ROW] = {};
    IndirectCheckBatch deferred = {};
    deferred.table = scratch_table;
    deferred.capacity = 4;
    deferred.records_buffer = checks[0].records_buffer;
    deferred.count_buffer = checks[0].count_buffer;
    deferred.destination = checks[0].destination;
    deferred.records_base = checks[0].records;
    deferred.count_base = checks[0].records;
    IndirectCheckStats s0, s1, s2;
    gpu_indirect_check_stats(&s0);
    gpu_indirect_check_batch_put(&deferred, checks[0], false);
    gpu_indirect_check_batch_put(&deferred, checks[1], false);
    CHECK(deferred.pending_count == 2);
    gpu_indirect_check_stats(&s1);
    CHECK(s1.batched == s0.batched);
    gpu_indirect_check_batch_note(deferred.pending_count);
    gpu_indirect_check_stats(&s2);
    CHECK(s2.batched - s0.batched == 2);
}

void test_indirect_check() {
    IndirectTest t = {};
    const char* why = nullptr;
    if (!gpu_init(t.g, &why)) {
        printf("indirect check: skipped (%s)\n", why);
        gpu_release(t.g);
        return;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 o12 = {};
    if (FAILED(t.g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &o12, sizeof(o12))) ||
        !o12.EnhancedBarriersSupported) {
        printf("indirect check: skipped (no enhanced barriers)\n");
        gpu_release(t.g);
        return;
    }
    bool ready = setup(t) && gpu_indirect_check_init(t.g.device);
    CHECK(ready);
    if (!ready) {
        teardown(t);
        gpu_indirect_check_shutdown();
        gpu_release(t.g);
        return;
    }
    const u32 big = 0x33800000; // float bit patterns, as left over in live runs

    // Dispatches, records 16 bytes apart (a title stride larger than the record).
    const u32 dispatches[] = {
        2,      3,     1,   // 6 groups
        0x38f4, big,   big, // zeroed
        65535,  65536, 1,   // zeroed: Y one past the limit
        65535,  1,     1,   // the limit
        0,      70000, 1,   // no groups: written as zeros, not counted, whatever the other dimensions
    };
    expect(t, "dispatches", INDIRECT_CHECK_DISPATCH, dispatches, 5, 16, 5, ~0u, 6 + 65535, 2);
    // Wider than 65535 groups in X: run where the hardware runs such grids, up to 2^20 groups in all.
    if (gpu_indirect_check_wide_dispatch()) {
        const u32 wide[] = {
            67440,         1,  1, // runs
            1u << 20,      1,  1, // runs: the most groups
            (1u << 20) + 1, 1, 1, // zeroed
            70000,         16, 1, // zeroed: more groups in all than that
        };
        expect(t, "wide dispatches", INDIRECT_CHECK_DISPATCH, wide, 4, 12, 4, ~0u, 67440 + (1u << 20), 2);
    } else {
        const u32 wide[] = {65536, 1, 1}; // zeroed: one past the limit
        expect(t, "wide dispatches", INDIRECT_CHECK_DISPATCH, wide, 1, 12, 1, ~0u, 0, 1);
    }
    // A count buffer: only counted records are checked (and run), and the count is clamped to max_count.
    const u32 counted[] = {1, 1, 1, 0x38f4, big, big, 0x38f4, big, big, 0x38f4, big, big};
    expect(t, "dispatches with a count", INDIRECT_CHECK_DISPATCH, counted, 4, 12, 4, 2, 1, 1);
    const u32 clamped[] = {1, 1, 1, 1, 2, 1, 0x38f4, big, big};
    expect(t, "dispatches with a count past max_count", INDIRECT_CHECK_DISPATCH, clamped, 3, 12, 2, 100, 3,
           0);
    expect(t, "dispatches with a count of 0", INDIRECT_CHECK_DISPATCH, clamped, 3, 12, 3, 0, 0, 0);

    // Divergent invalid, empty and valid lanes across two groups and a partial
    // third. Invalid tail records past the count must not affect diagnostics.
    u32 mixed[144 * 3];
    for (u32 i = 0; i < 144; i++) {
        mixed[i * 3] = i % 3 == 0 ? big : i % 3 == 1 ? 1 : 0;
        mixed[i * 3 + 1] = mixed[i * 3 + 2] = 1;
    }
    expect(t, "partial counted waves", INDIRECT_CHECK_DISPATCH, mixed, 144, 12, 144, 131, 44, 44);
    // Cross both common wave sizes and the row boundary, including the case
    // where the first active lane isn't lane zero.
    const u32 counts[] = {1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 144, 145};
    for (u32 n : counts) {
        u32 active = n > 144 ? 144 : n;
        expect(t, "counted dispatch boundary", INDIRECT_CHECK_DISPATCH, mixed, 144, 16, 144, n,
               (active + 1) / 3, (active + 2) / 3);
    }

    // Indexed draws: index count, instances, first index, base vertex, first instance.
    const u32 draws[] = {
        100,        1,      0,          0, 0, // 100 vertices
        50,         2,      50,         0, 0, // 100 vertices
        0x34800000, 0x38f4, 0,          0, 0, // zeroed
        60,         1,      50,         0, 0, // zeroed: one index past the end
        10,         1,      0xfffffff8, 0, 0, // zeroed: the sum wraps
        0x7fffffff, 0,      0,          0, 0, // no instances: no work, written as zeros, not counted
        0,      0x6f8f6e17, 0x3c000000, 0, 0x3c000000, // no indices: the same, whatever the rest holds
    };
    expect(t, "indexed draws", INDIRECT_CHECK_DRAW_INDEXED, draws, 7, 24, 7, ~0u, 200, 3);

    // Draws: vertex count, instances, first vertex, first instance.
    const u32 plain[] = {
        100,            1,      0, 0, // 100 vertices
        30,             3,      0, 0, // 90 vertices
        0x34800000,     0x38f4, 0, 0, // zeroed: a vertex count far past any draw
        1u << 23,       1,      0, 0, // zeroed: the first count refused
        (1u << 23) - 1, 0,      0, 0, // no instances: no work, written as zeros, not counted
        0, 0x6f8f6e17, 0x3c000000, 0x3c000000, // no vertices and float bits for the rest: the same
    };
    expect(t, "draws", INDIRECT_CHECK_DRAW, plain, 6, 20, 6, ~0u, 190, 2);
    // A float-bits instance count is clamped to INDIRECT_CHECK_MAX_DRAWN vertices in all (counted on the GPU).
    const u32 many[] = {4, 0x38f40000, 0, 0, 2, 3, 0, 0};
    expect(t, "draws with instances clamped", INDIRECT_CHECK_DRAW, many, 2, 16, 2, ~0u,
           INDIRECT_CHECK_MAX_DRAWN + 6, 1);

    if (t.g.mesh) {
        const u32 meshes[] = {
            5,      1,   1,   // 5 groups
            0x38f4, big, big, // 0x38f4 groups: the hardware takes X alone
            3,      0,   0,   // 3 groups (producers leave Y and Z as they like)
            70000,  1,   1,   // zeroed: a row longer than desktop dispatches take
            0,      4,   4,   // no groups: written as zeros, not counted
            0,      big, 1,   // the same
            65535,  1,   1,   // the limit
        };
        expect(t, "mesh dispatches", INDIRECT_CHECK_DISPATCH_MESH, meshes, 7, 12, 7, ~0u, 5 + 0x38f4 + 3 + 65535, 1);

        // Programs whose records hold 1 in Y and Z go without the check once a report shows it; the others,
        // and those with no work seen yet, don't. A report takes in the copies made before it.
        const u32 filled[] = {5, 1, 1, 0, 0, 0}, ignored[] = {3, 0, 0}, empty[] = {0, 0, 0};
        t.mesh_program = 1;
        expect(t, "mesh records with Y and Z", INDIRECT_CHECK_DISPATCH_MESH, filled, 2, 12, 2, ~0u, 5, 0);
        t.mesh_program = 2;
        expect(t, "mesh records without", INDIRECT_CHECK_DISPATCH_MESH, ignored, 1, 12, 1, ~0u, 3, 0);
        t.mesh_program = 3;
        expect(t, "empty mesh records", INDIRECT_CHECK_DISPATCH_MESH, empty, 1, 12, 1, ~0u, 0, 0);
        expect(t, "empty mesh records", INDIRECT_CHECK_DISPATCH_MESH, empty, 1, 12, 1, ~0u, 0, 0);
        CHECK(gpu_indirect_check_mesh_as_is(1));
        CHECK(!gpu_indirect_check_mesh_as_is(2) && !gpu_indirect_check_mesh_as_is(3));
        t.mesh_program = 1;
        expect(t, "mesh records of both sorts", INDIRECT_CHECK_DISPATCH_MESH, ignored, 1, 12, 1, ~0u, 3, 0);
        expect(t, "mesh records with Y and Z", INDIRECT_CHECK_DISPATCH_MESH, filled, 2, 12, 2, ~0u, 5, 0);
        CHECK(!gpu_indirect_check_mesh_as_is(1));

        // Only a non-leading lane has ignored Y/Z. Losing its bit would let
        // subsequent draws bypass the fixup. The report observes the prior pass.
        t.mesh_program = 4;
        u32 rows[96 * 3];
        for (auto& value : rows)
            value = 1;
        rows[63 * 3 + 2] = 0;
        expect(t, "mixed mesh wave", INDIRECT_CHECK_DISPATCH_MESH, rows, 96, 12, 96, 65, 65, 0);
        t.mesh_program = 5;
        expect(t, "ignored lane past count", INDIRECT_CHECK_DISPATCH_MESH, rows, 96, 12, 96, 63, 63, 0);
        expect(t, "read mesh notes", INDIRECT_CHECK_DISPATCH_MESH, empty, 1, 12, 1, ~0u, 0, 0);
        CHECK(!gpu_indirect_check_mesh_as_is(4));
        CHECK(gpu_indirect_check_mesh_as_is(5));
    }

    // Every desktop device makes the batch pass's pipeline and command signature.
    CHECK(gpu_indirect_check_batching());
    if (gpu_indirect_check_batching())
        expect_batched(t);

    u32 total[INDIRECT_CHECK_KINDS];
    gpu_indirect_check_counts(total);
    printf("indirect check: zeroed dispatch %u, mesh %u, indexed draw %u, draw %u as expected%s\n",
           total[INDIRECT_CHECK_DISPATCH], total[INDIRECT_CHECK_DISPATCH_MESH],
           total[INDIRECT_CHECK_DRAW_INDEXED], total[INDIRECT_CHECK_DRAW], t.g.mesh ? "" : " (no mesh shaders)");
    teardown(t);
    gpu_indirect_check_shutdown();
    gpu_release(t.g);
}
