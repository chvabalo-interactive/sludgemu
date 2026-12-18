// Scattered page writes (gpu/page_write.h) on the GPU: marked dwords take the staged value, the dwords
// between them and the pages around keep theirs.

#include <string.h>

#include "dxil_test_gpu.h"
#include "gpu/page_write.h"
#include "gpu/fence_wait.h"
#include "gpu/pt_watch_map.h"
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
    gpu_release(g);
}
