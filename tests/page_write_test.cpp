// Scattered page writes (gpu/page_write.h) on the GPU: marked dwords take the staged value, the dwords
// between them and the pages around keep theirs.

#include <string.h>

#include "dxil_test_gpu.h"
#include "gpu/eager_units.h"
#include "gpu/fence_wait.h"
#include "gpu/page_write.h"
#include "gpu/pt_watch_map.h"
#include "shader/translate.h"
#include "shaders/eager_flush_cs.h"
#include "test.h"

#define PAGES 3 // the middle one is written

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
    device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&r));
    return r;
}

static void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* r, D3D12_RESOURCE_STATES before,
                       D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    list->ResourceBarrier(1, &b);
}

static void test_pt_watch_map() {
    PtWatchMap m = {};
    // Basic put / overwrite / miss / take.
    CHECK(pt_watch_map_take(&m, 0x10000ull) == 0);
    CHECK(pt_watch_map_put(&m, 0x10000ull, 0xA1ull));
    CHECK(pt_watch_map_put(&m, 0x20000ull, 0xB2ull));
    CHECK(pt_watch_map_put(&m, 0x10000ull, 0xC3ull)); // overwrite
    CHECK(m.used == 2);
    // A lookup keeps the entry.
    CHECK(pt_watch_map_get(&m, 0x10000ull) == 0xC3ull);
    CHECK(pt_watch_map_get(&m, 0x30000ull) == 0);
    CHECK(m.used == 2);
    CHECK(pt_watch_map_take(&m, 0x30000ull) == 0);
    CHECK(pt_watch_map_take(&m, 0x10000ull) == 0xC3ull);
    CHECK(pt_watch_map_take(&m, 0x10000ull) == 0);
    CHECK(pt_watch_map_take(&m, 0x20000ull) == 0xB2ull);
    CHECK(m.used == 0);
    CHECK(m.capacity == 4096u);

    // Collect 8 distinct 64 KiB VAs that hash to the exact same slot (including wrap-around near cap-1)
    // and verify Knuth Algorithm R backward-shift deletion in varied deletion orders.
    const u32 target_slot = m.capacity - 2u;
    u64 colliding[8] = {};
    u32 found = 0;
    for (u64 p = 1; found < 8; p++) {
        u64 va = p << 16;
        if (pt_watch_map_slot(va, m.capacity) == target_slot)
            colliding[found++] = va;
    }
    static const u32 orders[3][8] = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {7, 6, 5, 4, 3, 2, 1, 0},
        {3, 0, 5, 2, 7, 1, 6, 4},
    };
    for (u32 o = 0; o < 3; o++) {
        for (u32 i = 0; i < 8; i++)
            CHECK(pt_watch_map_put(&m, colliding[i], 0x1000ull + i));
        CHECK(m.used == 8);
        for (u32 step = 0; step < 8; step++) {
            u32 idx = orders[o][step];
            CHECK(pt_watch_map_take(&m, colliding[idx]) == 0x1000ull + idx);
            CHECK(pt_watch_map_take(&m, colliding[idx]) == 0);
        }
        CHECK(m.used == 0);
    }

    // 100,000 insert/take churn keeping <= 64 live keys must never grow past initial 4096 capacity.
    u64 ring[64] = {};
    for (u32 i = 0; i < 100000u; i++) {
        u32 slot = i & 63u;
        if (ring[slot])
            CHECK(pt_watch_map_take(&m, ring[slot]) == (ring[slot] | (1ull << 63)));
        u64 va = ((u64)(i + 1u) * 131u) << 16;
        ring[slot] = va;
        CHECK(pt_watch_map_put(&m, va, va | (1ull << 63)));
    }
    for (u32 i = 0; i < 64u; i++) {
        if (ring[i])
            CHECK(pt_watch_map_take(&m, ring[i]) == (ring[i] | (1ull << 63)));
    }
    CHECK(m.used == 0);
    CHECK(m.capacity == 4096u);
    pt_watch_map_free(&m);
}

static void test_fence_wait(Gpu& g) {
    // Already signaled work is complete.
    g.queue->Signal(g.fence, ++g.fence_value);
    CHECK(gpu_fence_wait(g.fence, g.fence_value, GetTickCount64() + 5000) == GpuWaitResult::Complete);

    // Work not handed to the queue yet: a nonblocking check times out.
    u64 pending = g.fence_value + 1;
    CHECK(gpu_fence_wait(g.fence, pending, 0) == GpuWaitResult::Timeout);

    // A real timeout, then the fence signals later; the pool closes the event it still held.
    CHECK(gpu_fence_wait(g.fence, pending, GetTickCount64() + 50) == GpuWaitResult::Timeout);
    g.queue->Signal(g.fence, pending);
    CHECK(gpu_fence_wait(g.fence, pending, GetTickCount64() + 5000) == GpuWaitResult::Complete);
    g.fence_value = pending;

    // No fence to wait on is a failure, not a wait.
    CHECK(gpu_fence_wait(nullptr, 1, GetTickCount64() + 5000) == GpuWaitResult::Failed);

    // A fence at the removed-device sentinel reads as removed, never as reached.
    ID3D12Fence* removed = nullptr;
    CHECK(SUCCEEDED(g.device->CreateFence(UINT64_MAX, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&removed))));
    if (removed) {
        CHECK(gpu_fence_wait(removed, 1, GetTickCount64() + 5000) == GpuWaitResult::Removed);
        removed->Release();
    }
}

static void test_eager_flush_gpu(Gpu& g);

void test_page_write() {
    test_pt_watch_map();
    Gpu g = {};
    const char* why = "";
    if (!gpu_init(g, &why)) {
        printf("page write: skipped (%s)\n", why);
        return;
    }
    test_fence_wait(g);
    const u64 bytes = PAGES * PT_PAGE_SIZE;
    ID3D12Resource* upload = buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_GENERIC_READ, bytes + PAGE_WRITE_STAGED_BYTES + 4);
    ID3D12Resource* pages =
        buffer(g.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COMMON, bytes);
    ID3D12Resource* readback = buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                      D3D12_RESOURCE_STATE_COPY_DEST, bytes);
    u8* mapped = nullptr;
    u32* read = nullptr;
    bool ready = upload && pages && readback && SUCCEEDED(upload->Map(0, nullptr, (void**)&mapped)) &&
                 SUCCEEDED(readback->Map(0, nullptr, (void**)&read)) && page_write_init(g.device);
    CHECK(ready);
    if (ready) {
        static u32 contents[PT_PAGE_DWORDS];
        static bool marked[PT_PAGE_DWORDS];
        static PageRun runs[PT_PAGE_MAX_RUNS];
        for (u32 i = 0; i < bytes / 4; i++)
            ((u32*)mapped)[i] = i;
        for (u32 i = 0; i < PT_PAGE_DWORDS; i++)
            contents[i] = 0x80000000u + i;
        // Every other dword, whole rows of four, a run across two groups, and the page's last dword.
        u32 n = 0;
        for (u32 i = 1; i < 512; i += 2)
            runs[n++] = {i, 1};
        runs[n++] = {512, 64};
        runs[n++] = {1021, 7};
        runs[n++] = {PT_PAGE_DWORDS - 1, 1};
        for (u32 r = 0; r < n; r++)
            for (u32 i = 0; i < runs[r].count; i++)
                marked[runs[r].first + i] = true;
        u64 staged = bytes + 4; // dword aligned only, as after other uploads
        page_write_stage(mapped + staged, contents, runs, n);

        g.allocator->Reset();
        g.list->Reset(g.allocator, nullptr);
        g.list->CopyBufferRegion(pages, 0, upload, 0, bytes);
        transition(g.list, pages, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        page_write_record(g.list, pages->GetGPUVirtualAddress() + PT_PAGE_SIZE,
                          upload->GetGPUVirtualAddress() + staged);
        transition(g.list, pages, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        g.list->CopyBufferRegion(readback, 0, pages, 0, bytes);
        g.list->Close();
        ID3D12CommandList* lists[] = {g.list};
        g.queue->ExecuteCommandLists(1, lists);
        g.queue->Signal(g.fence, ++g.fence_value);
        g.fence->SetEventOnCompletion(g.fence_value, nullptr); // blocks until done
        CHECK(SUCCEEDED(g.device->GetDeviceRemovedReason()));
        u32 wrong = 0;
        for (u32 i = 0; i < bytes / 4; i++) {
            u32 in_page = i - PT_PAGE_DWORDS;
            bool written = in_page < PT_PAGE_DWORDS && marked[in_page];
            wrong += read[i] != (written ? contents[in_page] : i);
        }
        CHECK(wrong == 0);
    }
    ID3D12Resource* made[] = {upload, pages, readback};
    for (ID3D12Resource* r : made)
        if (r)
            r->Release();
    test_eager_flush_gpu(g);
    gpu_release(g);
}

// End-to-end GPU verification of eager_flush_cs (gpu/shaders/eager.hlsl):
//   - early-out when live_high == 0 leaves summary and title memory untouched;
//   - clean live slots and dead slots (list[slot] == 0) are untouched;
//   - full uint4 bursts (bits == 15) and partial single-dword writes (bits != 15) across chunks 0..7
//     and parts 0 & 15 flush only modified dwords (leaving snapshot-matching CPU-newer dwords alone);
//   - strided multi-slot distribution across lanes (slot = group.x + lane * groups, lane > 0) works;
//   - EAGER_SUMMARY and EAGER_BITS are cleared for flushed slots.
static void test_eager_flush_gpu(Gpu& g) {

    constexpr u32 k_test_slots = 40;
    constexpr u32 k_page_bytes = 65536;
    constexpr u32 k_page_dwords = k_page_bytes / 4;
    constexpr u32 k_groups = 6; // slot 37 = group 1 + lane 6 * 6
    constexpr u32 k_info_bytes = (GPU_EAGER_SLOTS + 1u) * 4u;
    constexpr u32 k_eager_bytes = SHADER_EAGER_BITS_OFFSET + k_test_slots * SHADER_EAGER_SLOT_BITS_BYTES;
    constexpr u32 k_snap_bytes = k_test_slots * k_page_bytes;
    constexpr u32 k_tile_bytes = k_test_slots * k_page_bytes;

    ID3D12RootSignature* rs = nullptr;
    ID3D12PipelineState* pso = nullptr;
    ID3D12DescriptorHeap* heap = nullptr;
    bool ok = SUCCEEDED(g.device->CreateRootSignature(0, k_eager_flush_cs, sizeof(k_eager_flush_cs),
                                                      IID_PPV_ARGS(&rs)));
    if (ok) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = rs;
        pd.CS = {k_eager_flush_cs, sizeof(k_eager_flush_cs)};
        ok = SUCCEEDED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)));
    }
    if (ok) {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = k_test_slots * 2;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        ok = SUCCEEDED(g.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)));
    }

    ID3D12Resource* info_up = buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                     D3D12_RESOURCE_STATE_GENERIC_READ, k_info_bytes);
    ID3D12Resource* info_gpu = buffer(g.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                                      D3D12_RESOURCE_STATE_COMMON, k_info_bytes);
    ID3D12Resource* eager_up = buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                      D3D12_RESOURCE_STATE_GENERIC_READ, k_eager_bytes);
    ID3D12Resource* eager_gpu = buffer(g.device, D3D12_HEAP_TYPE_DEFAULT,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_COMMON, k_eager_bytes);
    ID3D12Resource* eager_rb = buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                      D3D12_RESOURCE_STATE_COPY_DEST, k_eager_bytes);
    ID3D12Resource* snap_up = buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                     D3D12_RESOURCE_STATE_GENERIC_READ, k_snap_bytes);
    ID3D12Resource* snap_gpu = buffer(g.device, D3D12_HEAP_TYPE_DEFAULT,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                      D3D12_RESOURCE_STATE_COMMON, k_snap_bytes);
    ID3D12Resource* snap_rb = buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                     D3D12_RESOURCE_STATE_COPY_DEST, k_snap_bytes);
    ID3D12Resource* tiles_up = buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                      D3D12_RESOURCE_STATE_GENERIC_READ, k_tile_bytes);
    ID3D12Resource* tiles_gpu = buffer(g.device, D3D12_HEAP_TYPE_DEFAULT,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_COMMON, k_tile_bytes);
    ID3D12Resource* mem_up = buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_GENERIC_READ, k_tile_bytes);
    ID3D12Resource* mem_gpu = buffer(g.device, D3D12_HEAP_TYPE_DEFAULT,
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                     D3D12_RESOURCE_STATE_COMMON, k_tile_bytes);
    ID3D12Resource* mem_rb = buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                    D3D12_RESOURCE_STATE_COPY_DEST, k_tile_bytes);

    u32* p_info = nullptr;
    u8* p_eager = nullptr;
    u8* p_eager_rb = nullptr;
    u32* p_snap = nullptr;
    u32* p_snap_rb = nullptr;
    u32* p_tiles = nullptr;
    u32* p_mem = nullptr;
    u32* p_mem_rb = nullptr;

    ok = ok && info_up && info_gpu && eager_up && eager_gpu && eager_rb && snap_up && snap_gpu &&
         snap_rb && tiles_up && tiles_gpu && mem_up && mem_gpu && mem_rb &&
         SUCCEEDED(info_up->Map(0, nullptr, (void**)&p_info)) &&
         SUCCEEDED(eager_up->Map(0, nullptr, (void**)&p_eager)) &&
         SUCCEEDED(eager_rb->Map(0, nullptr, (void**)&p_eager_rb)) &&
         SUCCEEDED(snap_up->Map(0, nullptr, (void**)&p_snap)) &&
         SUCCEEDED(snap_rb->Map(0, nullptr, (void**)&p_snap_rb)) &&
         SUCCEEDED(tiles_up->Map(0, nullptr, (void**)&p_tiles)) &&
         SUCCEEDED(mem_up->Map(0, nullptr, (void**)&p_mem)) &&
         SUCCEEDED(mem_rb->Map(0, nullptr, (void**)&p_mem_rb));
    CHECK(ok);

    if (ok) {
        u32 inc = g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_CPU_DESCRIPTOR_HANDLE h0 = heap->GetCPUDescriptorHandleForHeapStart();
        for (u32 s = 0; s < k_test_slots; s++) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC vd = {};
            vd.Format = DXGI_FORMAT_R32_TYPELESS;
            vd.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            vd.Buffer.FirstElement = s * k_page_dwords;
            vd.Buffer.NumElements = k_page_dwords;
            vd.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            g.device->CreateUnorderedAccessView(tiles_gpu, nullptr, &vd, {h0.ptr + (u64)(s * 2) * inc});
            g.device->CreateUnorderedAccessView(mem_gpu, nullptr, &vd, {h0.ptr + (u64)(s * 2 + 1) * inc});
        }

        auto mark_dword = [&](u32 slot, u32 dword) {
            u32 part = dword / 1024u;
            u32 in_part = dword % 1024u;
            u32* summary = (u32*)(p_eager + SHADER_EAGER_SUMMARY_OFFSET + slot * 4u);
            *summary |= 1u << part;
            u32* bits = (u32*)(p_eager + SHADER_EAGER_BITS_OFFSET + slot * SHADER_EAGER_SLOT_BITS_BYTES +
                               (part * 32u + (in_part / 32u)) * 4u);
            *bits |= 1u << (in_part & 31u);
        };

        auto run_flush = [&](bool upload_state, u32 live_high) {
            p_info[GPU_EAGER_SLOTS] = live_high;
            g.allocator->Reset();
            g.list->Reset(g.allocator, nullptr);
            g.list->CopyBufferRegion(info_gpu, 0, info_up, 0, k_info_bytes);
            if (upload_state) {
                g.list->CopyBufferRegion(eager_gpu, 0, eager_up, 0, k_eager_bytes);
                g.list->CopyBufferRegion(snap_gpu, 0, snap_up, 0, k_snap_bytes);
                g.list->CopyBufferRegion(tiles_gpu, 0, tiles_up, 0, k_tile_bytes);
                g.list->CopyBufferRegion(mem_gpu, 0, mem_up, 0, k_tile_bytes);
                transition(g.list, eager_gpu, D3D12_RESOURCE_STATE_COPY_DEST,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                transition(g.list, snap_gpu, D3D12_RESOURCE_STATE_COPY_DEST,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                transition(g.list, tiles_gpu, D3D12_RESOURCE_STATE_COPY_DEST,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                transition(g.list, mem_gpu, D3D12_RESOURCE_STATE_COPY_DEST,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            } else {
                transition(g.list, eager_gpu, D3D12_RESOURCE_STATE_COPY_SOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                transition(g.list, snap_gpu, D3D12_RESOURCE_STATE_COPY_SOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                transition(g.list, mem_gpu, D3D12_RESOURCE_STATE_COPY_SOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            transition(g.list, info_gpu, D3D12_RESOURCE_STATE_COPY_DEST,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            ID3D12DescriptorHeap* heaps[] = {heap};
            g.list->SetDescriptorHeaps(1, heaps);
            g.list->SetComputeRootSignature(rs);
            g.list->SetPipelineState(pso);
            g.list->SetComputeRoot32BitConstant(0, k_groups, 0);
            g.list->SetComputeRootShaderResourceView(1, info_gpu->GetGPUVirtualAddress());
            g.list->SetComputeRootUnorderedAccessView(2, eager_gpu->GetGPUVirtualAddress());
            g.list->SetComputeRootUnorderedAccessView(3, snap_gpu->GetGPUVirtualAddress());
            g.list->Dispatch(k_groups, 1, 1);

            transition(g.list, info_gpu, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_COPY_DEST);
            transition(g.list, eager_gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_COPY_SOURCE);
            transition(g.list, snap_gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_COPY_SOURCE);
            transition(g.list, mem_gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_COPY_SOURCE);
            g.list->CopyBufferRegion(eager_rb, 0, eager_gpu, 0, k_eager_bytes);
            g.list->CopyBufferRegion(snap_rb, 0, snap_gpu, 0, k_snap_bytes);
            g.list->CopyBufferRegion(mem_rb, 0, mem_gpu, 0, k_tile_bytes);
            g.list->Close();
            ID3D12CommandList* lists[] = {g.list};
            g.queue->ExecuteCommandLists(1, lists);
            g.queue->Signal(g.fence, ++g.fence_value);
            g.fence->SetEventOnCompletion(g.fence_value, nullptr);
            CHECK(SUCCEEDED(g.device->GetDeviceRemovedReason()));
        };

        // Seed distinct deterministic patterns across tiles, snapshots and title memory.
        memset(p_info, 0, k_info_bytes);
        memset(p_eager, 0, k_eager_bytes);
        for (u32 s = 0; s < k_test_slots; s++) {
            for (u32 d = 0; d < k_page_dwords; d++) {
                u32 idx = s * k_page_dwords + d;
                p_snap[idx] = 0x10000000u ^ (s << 16) ^ d;
                p_tiles[idx] = p_snap[idx];
                p_mem[idx] = 0x20000000u ^ (s << 16) ^ d; // CPU-visible baseline
            }
        }
        p_info[0] = 1;  // live dirty (group 0, lane 0: partial + full across chunks & parts)
        p_info[1] = 1;  // live clean
        p_info[2] = 1;  // live dirty but tile == snapshot (must not overwrite CPU mem)
        p_info[5] = 0;  // dead slot with stale summary bit (must stay untouched)
        p_info[6] = 1;  // second live dirty slot in SAME group 0 (lane 1: multi-slot group loop)
        p_info[37] = 1; // live strided slot (group 1, lane 6)

        // Slot 0: partial write (dwords 0 & 2 marked; 0 changed, 2 unchanged; 1 & 3 unmarked),
        // full uint4 at end of part 0 (dwords 1020..1023), and full uint4 at end of part 15 (16380..16383).
        p_tiles[0] = 0xAAAA0001u;
        p_tiles[1] = 0xAAAA0002u; // changed in tile but UNMARKED -> must not flush
        mark_dword(0, 0);
        mark_dword(0, 2); // marked, but tile[2] == snap[2] -> must not overwrite CPU mem[2]
        for (u32 k = 0; k < 4; k++) {
            p_tiles[1020 + k] = 0xBBBB0000u + k;
            mark_dword(0, 1020 + k);
            p_tiles[16380 + k] = 0xCCCC0000u + k;
            mark_dword(0, 16380 + k);
        }
        // Slot 2: marked full uint4 where tile == snapshot -> CPU mem[2*page+8..11] wins.
        for (u32 k = 0; k < 4; k++)
            mark_dword(2, 8 + k);
        // Slot 5 (dead): marked, tile differs, must be skipped completely.
        p_tiles[5 * k_page_dwords + 4] = 0xDEAD0005u;
        mark_dword(5, 4);
        // Slot 6 (same group 0 as slot 0, lane 1): exercises multi-slot loop and non-zero chunk nibbles
        // across chunks 1, 3, and 7 (dwords 128..131, 388, 1020..1023).
        for (u32 k = 0; k < 4; k++) {
            p_tiles[6 * k_page_dwords + 128 + k] = 0x66010000u + k;
            mark_dword(6, 128 + k);
            p_tiles[6 * k_page_dwords + 1020 + k] = 0x66070000u + k;
            mark_dword(6, 1020 + k);
        }
        p_tiles[6 * k_page_dwords + 388] = 0x66030388u;
        mark_dword(6, 388);
        // Slot 37 (lane 6): partial (dwords 0 & 3) and full uint4 in chunk 4 (dwords 512..515).
        p_tiles[37 * k_page_dwords + 0] = 0xDDDD0000u;
        p_tiles[37 * k_page_dwords + 3] = 0xDDDD0003u;
        mark_dword(37, 0);
        mark_dword(37, 3);
        for (u32 k = 0; k < 4; k++) {
            p_tiles[37 * k_page_dwords + 512 + k] = 0xEEEE0000u + k;
            mark_dword(37, 512 + k);
        }

        // Phase 1: live_high == 0 early-out must touch NOTHING (neither mem nor summary).
        run_flush(true, 0);
        CHECK(memcmp(p_mem_rb, p_mem, k_tile_bytes) == 0);
        CHECK(*(u32*)(p_eager_rb + SHADER_EAGER_SUMMARY_OFFSET + 0 * 4u) != 0);
        CHECK(*(u32*)(p_eager_rb + SHADER_EAGER_SUMMARY_OFFSET + 6 * 4u) != 0);
        CHECK(*(u32*)(p_eager_rb + SHADER_EAGER_SUMMARY_OFFSET + 37 * 4u) != 0);

        // Phase 2: live_high == 38 flushes slots 0, 2, 6, 37; leaves clean slot 1 and dead slot 5 intact.
        run_flush(false, 38);
        auto check_eq = [](u32 s, u32 d, u32 got, u32 exp, u32& wrong) {
            if (got != exp && wrong++ < 8)
                printf("FAIL eager flush: slot %u dword %u got 0x%08x expected 0x%08x\n", s, d, got, exp);
        };
        u32 wrong = 0;
        // Build expected mem and snap for slots 0, 1, 2, 5, 6, 37.
        static const u32 k_checked[] = {0, 1, 2, 5, 6, 37};
        for (u32 s : k_checked) {
            for (u32 d = 0; d < k_page_dwords; d++) {
                u32 idx = s * k_page_dwords + d;
                bool expect_flushed = false;
                if (s == 0)
                    expect_flushed = (d == 0) || (d >= 1020 && d <= 1023) || (d >= 16380 && d <= 16383);
                else if (s == 6)
                    expect_flushed = (d >= 128 && d <= 131) || (d == 388) || (d >= 1020 && d <= 1023);
                else if (s == 37)
                    expect_flushed = (d == 0) || (d == 3) || (d >= 512 && d <= 515);
                u32 exp_mem = expect_flushed ? p_tiles[idx] : p_mem[idx];
                u32 exp_snap = expect_flushed ? p_tiles[idx] : p_snap[idx];
                check_eq(s, d, p_mem_rb[idx], exp_mem, wrong);
                check_eq(s, d, p_snap_rb[idx], exp_snap, wrong);
            }
        }
        CHECK(wrong == 0);
        // Summaries cleared for flushed live slots (0, 2, 6, 37), preserved for dead slot 5.
        CHECK(*(u32*)(p_eager_rb + SHADER_EAGER_SUMMARY_OFFSET + 0 * 4u) == 0);
        CHECK(*(u32*)(p_eager_rb + SHADER_EAGER_SUMMARY_OFFSET + 1 * 4u) == 0);
        CHECK(*(u32*)(p_eager_rb + SHADER_EAGER_SUMMARY_OFFSET + 2 * 4u) == 0);
        CHECK(*(u32*)(p_eager_rb + SHADER_EAGER_SUMMARY_OFFSET + 5 * 4u) != 0);
        CHECK(*(u32*)(p_eager_rb + SHADER_EAGER_SUMMARY_OFFSET + 6 * 4u) == 0);
        CHECK(*(u32*)(p_eager_rb + SHADER_EAGER_SUMMARY_OFFSET + 37 * 4u) == 0);
        // EAGER_BITS cleared for slots 0, 2, 6, 37.
        u32 leftover_bits = 0;
        static const u32 k_flushed[] = {0u, 2u, 6u, 37u};
        for (u32 s : k_flushed) {
            const u32* bp = (const u32*)(p_eager_rb + SHADER_EAGER_BITS_OFFSET +
                                         s * SHADER_EAGER_SLOT_BITS_BYTES);
            for (u32 w = 0; w < SHADER_EAGER_SLOT_BITS_BYTES / 4u; w++)
                leftover_bits |= bp[w];
        }
        CHECK(leftover_bits == 0);
    }

    ID3D12Resource* res[] = {info_up,  info_gpu, eager_up, eager_gpu, eager_rb, snap_up, snap_gpu,
                             snap_rb,  tiles_up, tiles_gpu, mem_up,   mem_gpu,  mem_rb};
    for (ID3D12Resource* r : res)
        if (r)
            r->Release();
    if (heap)
        heap->Release();
    if (pso)
        pso->Release();
    if (rs)
        rs->Release();
}
