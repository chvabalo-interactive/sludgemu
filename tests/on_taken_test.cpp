// on_taken (gpu/page_tables.cpp): a CPU access of a page GPU work may write is given the GPU's copy
// only once the work that may write it is proven done, and then only the dwords the GPU wrote are merged
// into title memory - the rest of the page keeps what the CPU had.
//
// Integration test, no test doubles: the production runtime's own sources are compiled into this
// executable (everything sludgemu links except its entry point), so the page tables, the memory model,
// the desktop queue and its fence are the ones the emulator runs. The device is created device_only (no
// shader workers, no removal watch) and removed at the end to prove the gate reports removal as "not
// done" rather than as completion. Needs a D3D12 device (the Agility runtime, exported by
// gpu/agility.cpp); without one it returns SKIP_NO_GPU, which CTest reports as skipped.
//
// Two scenarios:
//   1. The copy back itself: alias, partial merges, a reserved number held back but never handed to the
//      queue (it must not be waited for), and removal.
//   2. A cut: while a fault on a taken page waits for its writers, unrelated queues must keep running,
//      work handed after the cut must not extend the wait, and a prepared write that would conflict with
//      the copy back must be kept out by the handoff's admission (GpuPtWriter) instead of racing it.
//      The page tables call on_taken_test_boundary() (SLUDGE_ON_TAKEN_TEST) at the writer wait with the
//      page tables lock dropped; the definition below parks the faulting thread there so this test drives
//      the other queues at exactly that point, with no sleeps and no timing guesses.
//   3. Zero snapshots: a page copied back as zeros takes no buffer (units share one zero page), gets a
//      private zero-filled one only when dwords go up into it, and gives it back when the page is zeros
//      again.
//   4. Twelve independent page uploads can be submitted while the page-table queue is gated; a burst
//      past the page tables' list ceiling waits for the gate instead of growing the pool. Each page
//      comes back with its own contents once the gate opens.
//   5. Partial reach: a tile kept current (and watched) only for the 4 KiB parts bounded views reach, how
//      it widens, a GPU-written part copied back alone, and the same for an eager unit (last, with the
//      address directory and eager units made: the cases above run without them).
//
// --tile-reclaim measures the completed-slot reclaim path: one heap of each class (1024 tiles = 64 MiB
// each) and a 4 KiB slot are taken, then freed while a reserved number is outstanding, held pending,
// and reclaimed once an empty submission reaches that number. The slot's tile returns to the pool, the
// pool drops from 192 to its 128 MiB spare floor (one empty heap per class), and a near-budget trim
// gives back both cold spares (128 -> 0) while unknown/healthy budgets are no-ops and a held (non-empty)
// pool is left untouched. A viewed empty spare pinned heap retires on trim and is released when its view
// unmaps it. Frame-read heap affinity is measured too: 1024 stable page-table tiles interleaved with 1024
// frame-read tiles fill two heaps exactly; the viewed frame-read heap holds through a pending fence,
// retires under pressure and gives its whole 64 MiB back when its view unmaps, the stable tiles staying.
// Pool stats are asserted exactly; DXGI local usage is sampled after allocation, after the
// reclaim and after the trim (each after a retirement drain) and only printed - its deltas depend on the
// driver and on UMA, so they are never assertions.
//
// The same mode ends with the GPU ring's drained shrink (gpu/gpu_ring.cpp): a burst grows a ring, enough
// quiet looks later it shrinks with nothing in flight, and the buffer is released instead of a replacement
// being created, with the shrink target kept as the next allocation's floor for both gpu_ring_alloc and
// gpu_ring_alloc_serial_scratch - until that allocation, an explicit release, or the look it was due at.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "patched_store.h"
#include "common/log.h"
#include "common/types.h"
#include "core/memory.h"
#include "addrinterface.h"
#include "gpu/address_directory.h"
#include "gpu/console_layout.h"
#include "gpu/eager_units.h"
#include "gpu/gpu.h"
#include "gpu/gpu_ring.h"
#include "gpu/gpu_window.h"
#include "gpu/page_entries.h"
#include "gpu/page_tables.h"
#include "gpu/texture_untile.h"
#include "gpu/tile_pool.h"
#include "hle/d3d12/barriers.h"
#include "hle/d3d12/command_list.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/submit_group.h"
#include "hle/d3d12/texture_sync.h"
#include "hle/hle.h"
#include "loader/stubs.h"
#include "shaders/rt_build_test_cs.h"
#include "test.h"

int g_failures = 0;

#define SKIP_NO_GPU 77
#define PAGE_BYTES MEM_PAGE_SIZE
#define RANGE_PAGES 4
#define WRITE_BYTES 4096u
#define WAIT_MS 2000
#define CUT_WAIT_MS 30000

static ID3D12Resource* make_upload(ID3D12Device* device, u64 bytes, const void* data) {
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* resource = nullptr;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                               IID_PPV_ARGS(&resource))))
        return nullptr;
    void* mapped = nullptr;
    if (FAILED(resource->Map(0, nullptr, &mapped))) {
        resource->Release();
        return nullptr;
    }
    memcpy(mapped, data, (size_t)bytes);
    resource->Unmap(0, nullptr);
    return resource;
}

// A default-heap buffer the GPU can copy into (the destination of work that must not touch the page).
static ID3D12Resource* make_default(ID3D12Device* device, u64 bytes,
                                    D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ID3D12Resource* resource = nullptr;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&resource))))
        return nullptr;
    return resource;
}

// A readback-heap buffer the GPU copies into, filled with `sentinel` first: a copy that never landed
// cannot pass for data, and a readback heap (unlike an upload heap) is a CPU-readable copy destination.
static ID3D12Resource* make_readback(ID3D12Device* device, u64 bytes, u8 sentinel) {
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* resource = nullptr;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               IID_PPV_ARGS(&resource))))
        return nullptr;
    void* mapped = nullptr;
    if (FAILED(resource->Map(0, nullptr, &mapped))) {
        resource->Release();
        return nullptr;
    }
    memset(mapped, sentinel, (size_t)bytes);
    resource->Unmap(0, nullptr);
    return resource;
}

// Hands the copy of `bytes` of `upload` into the page tables' desktop copy of the page at `a` to the
// queue through a reserved number (the held-back path the console queue backlog uses), so the page
// tables' retire points count it. Not waited for: the CPU access below waits.
static u64 gpu_write(ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list,
                     ID3D12CommandQueue* queue, u32 slot, const GpuAddress& a,
                     ID3D12Resource* upload, u64 bytes) {
    u64 number = gpu_queue_reserve(slot);
    CHECK(number != 0);
    CHECK(SUCCEEDED(allocator->Reset()));
    CHECK(SUCCEEDED(list->Reset(allocator, nullptr)));
    list->CopyBufferRegion(a.buffer, a.offset, upload, 0, bytes);
    CHECK(SUCCEEDED(list->Close()));
    ID3D12CommandList* lists[] = {list};
    {
        // The production admission and final preparation: pages on_taken() gave back since are taken again
        // here, so a write reserved before a handback and executed after it runs prepared.
        GpuPtWriter writer(queue);
        gpu_queue_execute_reserved(queue, slot, number, 1, lists);
    }
    return number;
}

// An allocator and a list of its own, for work that is still in flight while the next one is recorded.
struct Recorder {
    ID3D12CommandAllocator* allocator;
    ID3D12GraphicsCommandList* list;
};

static bool make_recorder(ID3D12Device* device, Recorder* r) {
    r->allocator = nullptr;
    r->list = nullptr;
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&r->allocator))))
        return false;
    if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, r->allocator, nullptr,
                                         IID_PPV_ARGS(&r->list))))
        return false;
    return SUCCEEDED(r->list->Close());
}

static void free_recorder(Recorder* r) {
    if (r->list)
        r->list->Release();
    if (r->allocator)
        r->allocator->Release();
    r->list = nullptr;
    r->allocator = nullptr;
}

// Records (and closes) a copy of `bytes` of `src` to `dst` at `dst_offset`, ready to be handed to a queue
// later: the conflicting write below is recorded before the cut and only executed after it.
static bool record_copy(Recorder* r, ID3D12Resource* dst, u64 dst_offset, ID3D12Resource* src, u64 bytes) {
    if (FAILED(r->allocator->Reset()) || FAILED(r->list->Reset(r->allocator, nullptr)))
        return false;
    r->list->CopyBufferRegion(dst, dst_offset, src, 0, bytes);
    return SUCCEEDED(r->list->Close());
}

// --- the cut ------------------------------------------------------------------------------------------
//
// on_taken_test_boundary is the production hook (page_tables.cpp, SLUDGE_ON_TAKEN_TEST): it is called at
// the writer wait once the page tables lock is dropped, so the faulting thread holds nothing and other
// queues may run. Armed, it reports the cut and parks the faulting thread until the test releases it;
// disarmed, it does nothing (every other fault in this test passes straight through).

static ID3D12Fence* g_drain_gate;
static GpuRetirePoint g_drain_point;
static u32 g_drain_slot = GPU_NO_QUEUE;

void on_taken_test_queue_drain(u32 slot) {
    if (slot != g_drain_slot)
        return;
    CHECK(!gpu_retire_point_reached(g_drain_point));
    GpuRetirePoint during;
    gpu_handed_point(&during);
    CHECK(during.after[slot] == g_drain_point.after[slot]);
    CHECK(!gpu_retire_point_reached(during));
    CHECK(SUCCEEDED(g_drain_gate->Signal(1)));
}

static HANDLE g_cut_reached;
static HANDLE g_cut_release;
static volatile LONG g_cut_armed;
static volatile LONG g_cut_timed_out;

void on_taken_test_boundary() {
    if (InterlockedExchange(&g_cut_armed, 0) == 0)
        return; // not armed: nothing to do
    SetEvent(g_cut_reached);
    if (WaitForSingleObject(g_cut_release, CUT_WAIT_MS) == WAIT_TIMEOUT)
        InterlockedExchange(&g_cut_timed_out, 1);
}

// The thread whose CPU access gives the taken page back (through the taken listener: on_taken).
struct Access {
    u8* address;
    HANDLE done;
};

// The CPU access: mem_flush_taken_pages gives back the taken page through the taken listener (on_taken),
// returning once the GPU's dwords are merged and the page is the CPU's. Not a faulting read: after the
// handoff a submission may re-take the page at once (its GpuPtWriter pending flush), and a read racing
// that protection would fault again and wait for the submission instead of reporting the copy back.
static DWORD WINAPI access_thread(void* context) {
    Access* access = (Access*)context;
    mem_flush_taken_pages(access->address, PAGE_BYTES);
    SetEvent(access->done);
    return 0;
}

extern ID3D12CommandQueue* on_taken_test_pt_queue();
extern u32 on_taken_test_pt_lists(u32* max_lists);

static constexpr u32 BURST_PAGES = 12;       // more than the old eight-list ring
static constexpr u32 BURST_PAGES_MAX = 160;  // well above the page tables' list ceiling (checked)

struct PtBurst {
    ID3D12CommandQueue* queue;
    u8* base;
    u32 pages;
};

static DWORD WINAPI pt_burst_thread(void* context) {
    auto* burst = (PtBurst*)context;
    for (u32 i = 0; i < burst->pages; i++) {
        GpuAddress a = {};
        bool pt = false;
        if (!gpu_translate((u64)(burst->base + i * PAGE_BYTES), PAGE_BYTES, GPU_WRITE, &a, &pt) || !pt) {
            if (a.buffer && !a.permanent)
                a.buffer->Release();
            return 1;
        }
        gpu_page_tables_submit(burst->queue);
    }
    return 0;
}

// `pages` independent page uploads from a worker thread while the page tables' queue is gated. With
// `blocks`, the burst is past the list ceiling: the worker must still be waiting for the gate (instead of
// growing the pool) when the main thread opens it. False when the setup failed.
static bool run_pt_burst(ID3D12Device* device, ID3D12CommandQueue* queue, const MemAddressLimits& limits,
                         u32 pages, bool blocks) {
    if (pages > BURST_PAGES_MAX)
        return false;
    // Initialize every page before the gate: touching an already taken page would wait for copy-back.
    PtBurst burst = {queue, (u8*)mem_reserve_placeholder(pages * PAGE_BYTES, limits,
                         MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL, PAGE_READWRITE, 0), pages};
    u64 frames[BURST_PAGES_MAX] = {};
    if (!burst.base || !mem_physical_alloc(pages, frames) || !mem_map_physical(burst.base, pages, frames))
        return false;
    for (u32 i = 0; i < pages; i++)
        memset(burst.base + i * PAGE_BYTES, 0x40 + i, PAGE_BYTES);
    PageTableUsage before = {};
    gpu_page_tables_usage(&before);
    ID3D12Fence* gate = nullptr;
    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate))))
        return false;
    CHECK(SUCCEEDED(on_taken_test_pt_queue()->Wait(gate, 1)));
    HANDLE worker = CreateThread(nullptr, 0, pt_burst_thread, &burst, 0, nullptr);
    // A waiting worker holds the page tables lock: nothing here may take it until the gate opens.
    DWORD early = worker ? WaitForSingleObject(worker, WAIT_MS) : WAIT_FAILED;
    GpuRetirePoint gated = {};
    if (blocks) {
        CHECK(early == WAIT_TIMEOUT); // waiting for the oldest list, behind the gate
    } else {
        CHECK(early == WAIT_OBJECT_0);
        if (early == WAIT_OBJECT_0) {
            gpu_handed_point(&gated);
            CHECK(gpu_retire_point_wait(gated, 0) == GpuWaitResult::Timeout);
        }
    }
    // Even on regression, unblock the submitting thread before joining it.
    CHECK(SUCCEEDED(gate->Signal(1)));
    if (!worker || WaitForSingleObject(worker, CUT_WAIT_MS) != WAIT_OBJECT_0)
        return false;
    DWORD result = 0;
    CHECK(GetExitCodeThread(worker, &result) && result == 0);
    CloseHandle(worker);
    gate->Release();
    printf("on_taken: gated page-table burst of %u pages: worker %s before the gate opened, %u lists in the pool\n",
           pages, early == WAIT_OBJECT_0 ? "finished" : "waited", on_taken_test_pt_lists(nullptr));
    if (blocks)
        gpu_handed_point(&gated);
    CHECK(gpu_retire_point_wait(gated, GetTickCount64() + CUT_WAIT_MS) == GpuWaitResult::Complete);
    for (u32 i = 0; i < pages; i++) {
        const volatile u32* p = (const volatile u32*)(burst.base + i * PAGE_BYTES);
        u32 expected = (u8)(0x40u + i) * 0x01010101u;
        CHECK(p[0] == expected);
        CHECK(p[PAGE_BYTES / sizeof(u32) - 1] == expected);
    }
    PageTableUsage after = {};
    gpu_page_tables_usage(&after);
    CHECK(after.downloads == before.downloads + pages);
    CHECK(mem_map_physical(burst.base, pages, nullptr));
    CHECK(mem_release(burst.base));
    mem_physical_free(pages, frames);
    return true;
}

// A prepared write of the same page, handed to the queue from its own thread: it must be kept out by the
// handoff's admission while the CPU access is cut, and only run after the page went back to the CPU.
struct ConflictingWriter {
    ID3D12CommandQueue* queue;
    u32 slot;
    ID3D12CommandList* list;
    HANDLE entered;
    volatile LONG entered_flag;
    volatile LONG granted;
    u64 number;
};

static DWORD WINAPI conflicting_writer_thread(void* context) {
    ConflictingWriter* writer = (ConflictingWriter*)context;
    InterlockedExchange(&writer->entered_flag, 1);
    SetEvent(writer->entered);
    {
        // The reader side of on_taken's handoff admission: while the CPU access holds it, a submission
        // that may write title pages waits here instead of running into the copy back.
        GpuPtWriter admission(writer->queue);
        InterlockedExchange(&writer->granted, 1);
        writer->number = gpu_queue_execute(writer->queue, writer->slot, 1, &writer->list);
    }
    return 0;
}

// --fail-page (the fail_page test): makes the page tables' next page table tile allocation fail, so a
// real translation must stop at its gate instead of mapping a zero page.
bool test_fail_page = false;

// The other allocation-failure modes: the runtime's own test seams (SLUDGE_ON_TAKEN_TEST, defined in
// texture_sync.cpp and target_tiles.cpp) make one required allocation fail and drive the real path that
// needs it. Each must stop the process at its FATAL; CTest checks the exact text. Returning here means
// the path published state on an allocation it could not satisfy, which is the failure being tested.
extern void test_texture_oom(int which); // 3 group tiles, 1 pending-unmap record, 2 its tile array
extern void test_target_oom();           // a render target texture's tile

static bool run_failure_mode(const char* mode) {
    if (strcmp(mode, "--fail-texture") == 0)
        test_texture_oom(3);
    else if (strcmp(mode, "--fail-defer") == 0)
        test_texture_oom(1);
    else if (strcmp(mode, "--fail-defer-tiles") == 0)
        test_texture_oom(2);
    else if (strcmp(mode, "--fail-target") == 0)
        test_target_oom();
    else if (strcmp(mode, "--fail-snapshot") == 0)
        gpu_page_tables_test_snapshot_oom();
    else
        return false;
    printf("on_taken: %s returned without stopping at its allocation failure\n", mode);
    return true;
}

// --- --tile-reclaim -----------------------------------------------------------------------------------

static u64 tile_capacity_mib(const GpuTilePoolStats* s) {
    return ((u64)s->capacity[GPU_TILE_PINNED] + s->capacity[GPU_TILE_TEXTURE]) * GPU_TILE_SIZE >> 20;
}

// Each class's live tiles across its domains, plus the pending frees, are exactly its used tiles.
static bool tile_domains_conserve(const GpuTilePoolStats* s) {
    for (u32 c = 0; c < 2; c++) {
        u64 live = 0;
        for (u32 d = 0; d < GPU_TILE_DOMAIN_COUNT; d++)
            if (gpu_tile_domain_class((GpuTileDomain)d) == (GpuTileClass)c)
                live += s->live[d];
        if (live + s->pending_free[c] != s->used[c])
            return false;
    }
    return true;
}

static void trim_probe(u64 usage, u64 budget, u64 now = 0) {
    gpu_tiles_trim_empty(gpu_pressure({usage, budget}, GpuPressure::Room, true), now);
}

static void check_pressure() {
    const u64 budget = GiB(7);
    CHECK(gpu_pressure({}, GpuPressure::Critical, true) == GpuPressure::Unknown);
    CHECK(gpu_pressure({budget - MiB(512), budget}, GpuPressure::Room, true) == GpuPressure::Room);
    CHECK(gpu_pressure({budget - MiB(511), budget}, GpuPressure::Room, true) == GpuPressure::Tight);
    CHECK(gpu_pressure({budget - MiB(512), budget}, GpuPressure::Tight, true) == GpuPressure::Tight);
    CHECK(gpu_pressure({budget - MiB(640), budget}, GpuPressure::Tight, true) == GpuPressure::Room);
    CHECK(gpu_pressure({budget - MiB(128), budget}, GpuPressure::Room, true) == GpuPressure::Critical);
    CHECK(gpu_pressure({budget, budget}, GpuPressure::Unknown, true) == GpuPressure::Critical);
    CHECK(gpu_pressure({~0ull, budget}, GpuPressure::Room, true) == GpuPressure::Critical);
    CHECK(gpu_pressure({MiB(800), GiB(1)}, GpuPressure::Tight, true) == GpuPressure::Room);
    CHECK(gpu_pressure({budget, budget}, GpuPressure::Room, false) == GpuPressure::Unknown);
    CHECK(gpu_pressure({budget + 1, budget}, GpuPressure::Room, false) == GpuPressure::Critical);
    CHECK(gpu_pressure({budget - MiB(512), budget}, GpuPressure::Critical, false) == GpuPressure::Room);
}

// --- the ring's drained shrink ------------------------------------------------------------------------

// Bytes of the rings' current buffers, whichever heap they landed on (GPU_UPLOAD may be local or system
// memory): current, not resident - a retired buffer the GPU still holds is not counted here.
static u64 ring_current_bytes() {
    GpuRingUsage u = {};
    gpu_ring_usage(&u);
    return (u.upload - u.upload_retired) + (u.local - u.local_retired);
}

// A failed ring allocation (no GPU memory) ends the case: the checks below would only report it again.
static bool ring_alloc_or_stop(GpuRing* ring, u64 bytes, bool serial, u64* off) {
    bool ok = serial ? gpu_ring_alloc_serial_scratch(ring, bytes, 4, off)
                     : gpu_ring_alloc(ring, bytes, 4, off);
    if (ok)
        return true;
    printf("ring-floor: skipped (ring allocation failed)\n");
    gpu_ring_release(ring);
    return false;
}

// Hands the regions allocated since the last submission to an empty submission of the ring's queue and
// waits for it, so the ring's next look reclaims them.
static void ring_submit_empty(ID3D12CommandQueue* queue, u32 slot, GpuRing* ring) {
    u64 number = gpu_queue_reserve(slot);
    gpu_ring_submitted(ring, number);
    gpu_queue_execute_reserved(queue, slot, number, 0, nullptr);
    gpu_queue_wait(slot, number);
}

// Has the ring looked at (no sleeps) after 12 MiB of work each time, until the burst before is forgotten; the
// ring must stay as it is until the last look. False when an allocation failed.
static bool ring_forget_burst(ID3D12CommandQueue* queue, u32 slot, GpuRing* ring, bool serial) {
    u64 size = ring->space.size;
    u64 off = 0;
    for (u32 i = 0; i < RING_SPACE_LOOKS; i++) {
        CHECK(ring->buffer != nullptr && ring->space.size == size);
        if (!ring_alloc_or_stop(ring, MiB(12), serial, &off))
            return false;
        ring_submit_empty(queue, slot, ring);
        ring->look_at = 0;
        gpu_ring_trim(ring);
    }
    return true;
}

// A ring grows for a burst, then a look with nothing in flight shrinks it: the buffer is released and the
// shrink target becomes the next allocation's floor, honoured by both allocation paths until it is used,
// explicitly released, or its look passes. Memory counters are deltas on the current bytes at entry.
static void run_ring_floor_case(ID3D12CommandQueue* queue, u32 slot) {
    u64 base = ring_current_bytes();
    GpuRing ring = {};
    ring.slot = slot;
    u64 off = 0;

    // A 64 MiB burst: the ring is made that big, and the first look after it finds a peak of 64 MiB
    // (a 128 MiB target), so nothing shrinks.
    if (!ring_alloc_or_stop(&ring, MiB(64), false, &off))
        return;
    CHECK(ring.space.size == MiB(64));
    ring_submit_empty(queue, slot, &ring);
    ring.look_at = 0; // the look is due now, no sleeps
    gpu_ring_trim(&ring);
    CHECK(ring.buffer != nullptr);
    CHECK(ring.space.size == MiB(64));

    // 12 MiB at a time from there: once the burst is forgotten a look targets 24 MiB, less than half of the
    // ring, and nothing is in flight, so the buffer goes at once and 24 MiB is kept as the floor.
    if (!ring_forget_burst(queue, slot, &ring, false))
        return;
    CHECK(ring.buffer == nullptr);
    CHECK(ring.address == 0);
    CHECK(ring.floor_size == MiB(24));
    CHECK(ring_current_bytes() == base); // released: the rings' current bytes are back at the baseline
    printf("ring-floor: 64 MiB drained shrink -> released, floor 24 MiB, current %llu MiB\n",
           (unsigned long long)(ring_current_bytes() >> 20));

    // The next allocation recreates at the floor, not at the minimum.
    if (!ring_alloc_or_stop(&ring, MiB(4), false, &off))
        return;
    CHECK(ring.space.size == MiB(24));
    CHECK(ring.floor_size == 0); // used
    printf("ring-floor: gpu_ring_alloc recreated at %llu MiB\n",
           (unsigned long long)(ring.space.size >> 20));

    // Unsubmitted regions hold the ring: a look must neither release nor shrink it.
    if (!ring_alloc_or_stop(&ring, MiB(1), false, &off))
        return;
    ring.look_at = 0;
    gpu_ring_trim(&ring);
    CHECK(ring.buffer != nullptr);
    CHECK(ring.space.size == MiB(24));
    ring_submit_empty(queue, slot, &ring);
    // The 12 MiB of the looks before are remembered though the buffer went meanwhile: 5 MiB keep 24 MiB.
    ring.look_at = 0;
    gpu_ring_trim(&ring);
    CHECK(ring.space.size == MiB(24));

    // The serial-scratch path takes the same floor: grow
    // to 64 MiB, look (nothing shrinks yet), then shrink to 24 with nothing in flight, then allocate a
    // small batch - the buffer comes back at 24 MiB.
    gpu_ring_release(&ring); // explicit release clears the floor before the next ring starts
    if (!ring_alloc_or_stop(&ring, MiB(64), true, &off))
        return;
    CHECK(ring.space.size == MiB(64));
    ring_submit_empty(queue, slot, &ring);
    ring.look_at = 0;
    gpu_ring_trim(&ring);
    CHECK(ring.space.size == MiB(64)); // the burst is still the peak
    if (!ring_forget_burst(queue, slot, &ring, true))
        return;
    CHECK(ring.buffer == nullptr);
    CHECK(ring.floor_size == MiB(24));
    if (!ring_alloc_or_stop(&ring, 4096, true, &off))
        return;
    CHECK(ring.space.size == MiB(24));
    CHECK(ring.floor_size == 0);
    printf("ring-floor: serial scratch recreated at %llu MiB\n",
           (unsigned long long)(ring.space.size >> 20));

    // An explicit release drops the floor with the buffer.
    gpu_ring_release(&ring);
    CHECK(ring.buffer == nullptr && ring.address == 0 && ring.floor_size == 0);
    CHECK(ring_current_bytes() == base);

    // A floor whose look passed is no floor: the next allocation starts at the minimum again.
    ring.floor_size = MiB(24);
    ring.look_at = 0;
    if (!ring_alloc_or_stop(&ring, 4096, false, &off))
        return;
    CHECK(ring.space.size == MiB(16));
    CHECK(ring.floor_size == 0);
    printf("ring-floor: lapsed floor allocated at %llu MiB\n",
           (unsigned long long)(ring.space.size >> 20));
    gpu_ring_release(&ring);

    gpu_wait_idle(); // retirement drain: every buffer the ring made is destroyed
    CHECK(ring_current_bytes() == base);
}

// An upload ring grows by parts: what was handed out keeps its buffer, regions come back in every part, and
// parts go one look at a time once unused, those within 256 MiB only after a minute.
static void run_ring_parts_case(ID3D12CommandQueue* queue, u32 slot) {
    u64 base = ring_current_bytes();
    GpuRing ring = {};
    ring.upload = true;
    ring.slot = slot;
    ring.soft_cap = MiB(256);
    u64 off = 0;
    if (!ring_alloc_or_stop(&ring, MiB(10), false, &off)) // 16 MiB
        return;
    ID3D12Resource* first = ring.buffer;
    u8* text = ring.mapped + off;
    memset(text, 0x5a, 64);
    for (u32 i = 0; i < 6; i++) { // 40 MiB each
        if (!ring_alloc_or_stop(&ring, MiB(30), false, &off))
            return;
        CHECK(off == 0 && ring.space.size == MiB(40) && ring.buffer != first);
        memset(ring.mapped + off, 0xa5, 64);
    }
    CHECK(ring_current_bytes() == base + MiB(256));
    CHECK(text[0] == 0x5a && text[63] == 0x5a);
    // What fits beside the regions in use goes there, in any part.
    if (!ring_alloc_or_stop(&ring, MiB(5), false, &off))
        return;
    CHECK(ring_current_bytes() == base + MiB(256));
    ring.look_at = 0;
    gpu_ring_trim(&ring); // nothing submitted: every part stays
    CHECK(ring_current_bytes() == base + MiB(256));

    // At the cap the ring waits for the oldest submission instead of growing.
    u64 number = gpu_queue_reserve(slot);
    gpu_ring_submitted(&ring, number);
    gpu_queue_execute_reserved(queue, slot, number, 0, nullptr);
    if (!ring_alloc_or_stop(&ring, MiB(30), false, &off))
        return;
    CHECK(ring_current_bytes() == base + MiB(256));
    ring_submit_empty(queue, slot, &ring);

    // Without a cap it grows on. Once unused, a part goes each look down to 256 MiB.
    ring.soft_cap = 0;
    for (u32 i = 0; i < 9; i++)
        if (!ring_alloc_or_stop(&ring, MiB(30), false, &off))
            return;
    CHECK(ring_current_bytes() == base + MiB(376));
    ring_submit_empty(queue, slot, &ring);
    for (u32 i = 0; i < 8; i++) {
        if (!ring_alloc_or_stop(&ring, MiB(4), false, &off))
            return;
        ring_submit_empty(queue, slot, &ring);
        u64 before = ring_current_bytes();
        ring.look_at = 0;
        gpu_ring_trim(&ring);
        CHECK(before - ring_current_bytes() <= MiB(40));
    }
    CHECK(ring_current_bytes() > base + MiB(200) && ring_current_bytes() <= base + MiB(256));
    // Unused for the looks remembered, the rest goes too.
    for (u32 i = 0; i < RING_SPACE_LOOKS + 8; i++) {
        ring.look_at = 0;
        gpu_ring_trim(&ring);
    }
    CHECK(ring.buffer == nullptr && !ring.next);
    CHECK(ring_current_bytes() == base);

    // More than a part at once gets one of its size; a release gives up all parts.
    if (!ring_alloc_or_stop(&ring, MiB(4), false, &off) || !ring_alloc_or_stop(&ring, MiB(50), false, &off))
        return;
    CHECK(ring.space.size == MiB(50) && ring.next);
    gpu_ring_release(&ring);
    CHECK(ring.buffer == nullptr && !ring.next && ring_current_bytes() == base);
    gpu_wait_idle();
}

struct TextureClaims {
    HANDLE start;
    D3D12_RESOURCE_DESC desc;
    ID3D12Resource* claimed[256];
    u32 count;
};

static DWORD WINAPI claim_textures(void* arg) {
    auto& batch = *(TextureClaims*)arg;
    WaitForSingleObject(batch.start, INFINITE);
    while (batch.count < ARRAY_COUNT(batch.claimed)) {
        ID3D12Resource* texture = console_reserved_texture_acquire(batch.desc);
        if (!texture)
            break; // a contended drain can miss
        batch.claimed[batch.count++] = texture;
    }
    return 0;
}

// Two drain batches still in flight, with one already idle shape repeatedly needed by a
// different producer. The idle texture must be reusable without waiting for the backlog.
static void run_reserved_reuse(ID3D12Device13* device, ID3D12CommandQueue* queue, u32 slot) {
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = d.Height = 256;
    d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    auto create = [&]() {
        ID3D12Resource* texture = nullptr;
        CHECK(SUCCEEDED(device->CreateReservedResource2(&d, D3D12_BARRIER_LAYOUT_COMMON, nullptr, nullptr,
                                                        0, nullptr, IID_PPV_ARGS(&texture))));
        return texture;
    };
    GpuRetirePoint idle = {}, pending = {};
    gpu_retire_point(&idle);
    CHECK(gpu_retire_point_reached(idle));
    u64 held = gpu_queue_reserve(slot);
    gpu_retire_point(&pending);
    CHECK(!gpu_retire_point_reached(pending));
    ID3D12Resource* original[256];
    for (auto& item : original) {
        item = create();
        console_reserved_texture_retire(item, pending);
    }
    trim_probe(GiB(1), GiB(1));
    CHECK(!console_reserved_texture_acquire(d));
    d.Width = 512;
    ID3D12Resource* texture = create();
    for (u32 i = 0; i < 64 && texture; i++) {
        ID3D12Resource* previous = texture;
        console_reserved_texture_retire(texture, idle);
        texture = console_reserved_texture_acquire(d);
        CHECK(texture == previous);
    }
    if (texture)
        texture->Release();
    gpu_queue_execute_reserved(queue, slot, held, 0, nullptr);
    gpu_queue_wait(slot, held);
    d.Width = 256;
    // Race requesters against the same completed batch. Keep every result alive until
    // ownership has been checked, including the serial drain after contended misses.
    HANDLE start = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    CHECK(start != nullptr);
    if (!start)
        return;
    TextureClaims batches[4] = {};
    HANDLE workers[3] = {};
    for (auto& batch : batches) {
        batch.start = start;
        batch.desc = d;
    }
    for (u32 i = 0; i < ARRAY_COUNT(workers); i++) {
        workers[i] = CreateThread(nullptr, 0, claim_textures, &batches[i], 0, nullptr);
        CHECK(workers[i] != nullptr);
    }
    SetEvent(start);
    for (HANDLE worker : workers) {
        if (worker) {
            CHECK(WaitForSingleObject(worker, INFINITE) == WAIT_OBJECT_0);
            CloseHandle(worker);
        }
    }
    claim_textures(&batches[3]);
    CloseHandle(start);
    for (auto& batch : batches) {
        for (u32 i = 0; i < batch.count; i++) {
            u32 j = 0;
            while (j < ARRAY_COUNT(original) && original[j] != batch.claimed[i])
                j++;
            CHECK(j < ARRAY_COUNT(original));
            if (j < ARRAY_COUNT(original)) {
                original[j] = nullptr;
                batch.claimed[i]->Release();
            }
        }
    }
    for (auto item : original)
        CHECK(!item);
    CHECK(!console_reserved_texture_acquire(d));
}

// Completed slots are reclaimed by the normal reclaim paths (gpu_tiles_reclaim, and the periodic
// gpu_tiles_update_compaction check): a 4 KiB slot freed while a reserved number is outstanding keeps
// its tile pending and the pool at 192 MiB (a pinned heap for the slot, a second pinned heap and a
// texture heap) until an empty submission reaches that number; then the slot's tile goes back to the
// pool, the pool drops to its 128 MiB spare floor (one empty heap per class) and its backing is zero.
// DXGI is measured again after the retirement list is drained.
static int run_tile_reclaim(ID3D12Device13* device) {
    check_pressure();
    D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    ID3D12CommandQueue* queue = nullptr;
    CHECK(SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))));
    u32 slot = gpu_queue_register(queue);
    CHECK(slot != GPU_NO_QUEUE);
    if (g_failures) {
        if (queue)
            queue->Release();
        return 1;
    }
    // Nothing has been trimmed yet, and the counters start out agreeing with the live heaps: every
    // create/release/trim below is then a measured delta on this baseline.
    GpuTileHeapStats heaps0 = {};
    gpu_tile_heap_stats(&heaps0);
    GpuTilePoolStats start_pool = {};
    gpu_tiles_pool_stats(&start_pool);
    CHECK(heaps0.trims == 0);
    for (u32 c = 0; c < 2; c++) {
        CHECK(heaps0.trim_retired[c] == 0);
        CHECK(heaps0.trim_released[c] == 0);
        CHECK(heaps0.trim_view_released[c] == 0);
        CHECK(heaps0.made[c] - heaps0.released[c] == start_pool.heaps[c]);
    }

    u32 pinned[GPU_TILE_HEAP_TILES];
    u32 texture[GPU_TILE_HEAP_TILES];
    GpuSlots tiny = {};
    CHECK(gpu_slots_alloc(GPU_SLOT_SIZE, &tiny));
    GpuSlots sibling = {};
    CHECK(gpu_slots_alloc(GPU_SLOT_SIZE, &sibling));
    CHECK(sibling.tile == tiny.tile && sibling.first != tiny.first);
    gpu_slots_free(sibling);
    gpu_tiles_reclaim();
    u64 live = 0, pending = 0, backing = 0;
    gpu_slot_usage(&live, &pending, &backing);
    CHECK(live == GPU_SLOT_SIZE && !pending && backing == GPU_TILE_SIZE);
    CHECK(gpu_tiles_alloc(GPU_TILE_DOMAIN_TARGET, GPU_TILE_HEAP_TILES, pinned));
    CHECK(gpu_tiles_alloc(GPU_TILE_DOMAIN_TEXTURE, GPU_TILE_HEAP_TILES, texture));
    GpuTilePoolStats full = {};
    gpu_tiles_pool_stats(&full);
    CHECK(tile_capacity_mib(&full) == 192);
    CHECK(full.live[GPU_TILE_DOMAIN_PT] == 0);
    CHECK(full.live[GPU_TILE_DOMAIN_TARGET] == GPU_TILE_HEAP_TILES);
    CHECK(full.live[GPU_TILE_DOMAIN_SLOT] == 1); // the slot's backing tile
    CHECK(full.live[GPU_TILE_DOMAIN_TEXTURE] == GPU_TILE_HEAP_TILES);
    CHECK(tile_domains_conserve(&full));
    GpuVideoMemory full_vm = {};
    bool have_vm = gpu_video_memory(&full_vm);

    // A number reserved for work never handed to the queue: the freeing batch takes its retire point
    // now, so nothing may be reclaimed until this number is executed.
    u64 held = gpu_queue_reserve(slot);
    CHECK(held != 0);
    gpu_tiles_free(GPU_TILE_DOMAIN_TARGET, GPU_TILE_HEAP_TILES, pinned);
    gpu_tiles_free(GPU_TILE_DOMAIN_TEXTURE, GPU_TILE_HEAP_TILES, texture);
    gpu_slots_free(tiny);
    gpu_tiles_reclaim();
    GpuTilePoolStats held_stats = {};
    gpu_tiles_pool_stats(&held_stats);
    gpu_slot_usage(&live, &pending, &backing);
    CHECK(tile_capacity_mib(&held_stats) == 192);
    // The slot's tile is still its owner's until the completed-slot sweep runs; the class's pending
    // frees are the two 1024-tile heaps plus nothing else.
    CHECK(held_stats.live[GPU_TILE_DOMAIN_TARGET] == 0);
    CHECK(held_stats.live[GPU_TILE_DOMAIN_SLOT] == 1);
    CHECK(held_stats.live[GPU_TILE_DOMAIN_TEXTURE] == 0);
    CHECK(held_stats.pending_free[GPU_TILE_PINNED] == GPU_TILE_HEAP_TILES);
    CHECK(held_stats.pending_free[GPU_TILE_TEXTURE] == GPU_TILE_HEAP_TILES);
    CHECK(tile_domains_conserve(&held_stats));
    CHECK(live == 0);
    CHECK(pending == GPU_SLOT_SIZE);
    CHECK(backing == GPU_TILE_SIZE);
    CHECK(gpu_queue_completed(slot) < held);

    // Budget trim while tiles are live/pending: unknown and healthy budgets do nothing, and an exceeded
    // budget has no empty heap to release, so the held pool is left untouched.
    const u64 heap_bytes = (u64)GPU_TILE_HEAP_TILES * GPU_TILE_SIZE;
    trim_probe(heap_bytes + 1, 0);
    trim_probe(heap_bytes, heap_bytes * 2);
    trim_probe(heap_bytes + 1, heap_bytes);
    GpuTilePoolStats held_trimmed = {};
    gpu_tiles_pool_stats(&held_trimmed);
    gpu_slot_usage(&live, &pending, &backing);
    CHECK(tile_capacity_mib(&held_trimmed) == 192);
    CHECK(held_trimmed.pending_free[GPU_TILE_PINNED] == GPU_TILE_HEAP_TILES);
    CHECK(held_trimmed.pending_free[GPU_TILE_TEXTURE] == GPU_TILE_HEAP_TILES);
    CHECK(held_trimmed.live[GPU_TILE_DOMAIN_SLOT] == 1);
    CHECK(tile_domains_conserve(&held_trimmed));
    CHECK(pending == GPU_SLOT_SIZE);
    CHECK(backing == GPU_TILE_SIZE);
    CHECK(gpu_queue_completed(slot) < held);
    // One trim ran (the two probes at or under budget returned early), and it had no empty heap to
    // give back: nothing was retired or released and no heap was made by it. The slot takes its own
    // pinned heap and the 1024 target tiles need a second one (the slot's heap has 1023 free); the
    // texture heap holds the 1024 texture tiles.
    GpuTileHeapStats held_heaps = {};
    gpu_tile_heap_stats(&held_heaps);
    CHECK(held_heaps.trims == 1);
    CHECK(held_heaps.made[GPU_TILE_PINNED] == heaps0.made[GPU_TILE_PINNED] + 2);
    CHECK(held_heaps.made[GPU_TILE_TEXTURE] == heaps0.made[GPU_TILE_TEXTURE] + 1);
    for (u32 c = 0; c < 2; c++) {
        CHECK(held_heaps.trim_retired[c] == 0);
        CHECK(held_heaps.trim_released[c] == 0);
        CHECK(held_heaps.trim_view_released[c] == 0);
        CHECK(held_heaps.released[c] == heaps0.released[c]);
    }

    // Hand the number over (a submission of nothing) and wait: the normal reclaim takes the slot's
    // tile back to the pool in the same pass.
    gpu_queue_execute_reserved(queue, slot, held, 0, nullptr);
    gpu_queue_wait(slot, held);
    CHECK(gpu_queue_completed(slot) >= held);
    // Work reserved after the slot retired cannot touch it. Its backing tile must not
    // be put on the deferred-free list again behind the newer number.
    u64 later = gpu_queue_reserve(slot);
    CHECK(later > held);
    gpu_tiles_reclaim();
    CHECK(gpu_queue_completed(slot) < later);
    GpuTilePoolStats done = {};
    gpu_tiles_pool_stats(&done);
    gpu_slot_usage(&live, &pending, &backing);
    CHECK(tile_capacity_mib(&done) == 128);
    CHECK(done.pending_free[GPU_TILE_PINNED] == 0);
    CHECK(done.pending_free[GPU_TILE_TEXTURE] == 0);
    CHECK(done.used[GPU_TILE_PINNED] == 0);
    CHECK(done.used[GPU_TILE_TEXTURE] == 0);
    for (u32 d = 0; d < GPU_TILE_DOMAIN_COUNT; d++)
        CHECK(done.live[d] == 0);
    CHECK(tile_domains_conserve(&done));
    CHECK(live == 0);
    CHECK(pending == 0);
    CHECK(backing == 0);
    gpu_queue_execute_reserved(queue, slot, later, 0, nullptr);
    // Retirement drain after the normal reclaim, then the second DXGI sample: the pool's 128 MiB of
    // spares is what DXGI should still show, but DXGI is reported, never asserted (driver/UMA dependent).
    gpu_wait_idle();
    GpuVideoMemory reclaim_vm = {};
    bool have_reclaim_vm = have_vm && gpu_video_memory(&reclaim_vm);

    // The two spare heaps survive missing telemetry and healthy budgets. Near the budget, keep
    // newly empty heaps for reuse, then give back cold ones without waiting for an overshoot.
    trim_probe(heap_bytes * 2 + 1, 0);
    GpuTilePoolStats spare_zero = {};
    gpu_tiles_pool_stats(&spare_zero);
    CHECK(tile_capacity_mib(&spare_zero) == 128);
    trim_probe(heap_bytes * 2, GiB(7));
    GpuTilePoolStats hot = {};
    gpu_tiles_pool_stats(&hot);
    CHECK(tile_capacity_mib(&hot) == 128);
    trim_probe(GiB(7) - MiB(256), GiB(7));
    gpu_tiles_pool_stats(&hot);
    CHECK(tile_capacity_mib(&hot) == 128);
    CHECK(tile_domains_conserve(&hot));

    trim_probe(GiB(7) - MiB(256), GiB(7), GetTickCount64() + 1000);
    GpuTilePoolStats trimmed = {};
    gpu_tiles_pool_stats(&trimmed);
    CHECK(tile_capacity_mib(&trimmed) == 0);
    CHECK(trimmed.used[GPU_TILE_PINNED] == 0);
    CHECK(trimmed.used[GPU_TILE_TEXTURE] == 0);
    CHECK(trimmed.pending_free[GPU_TILE_PINNED] == 0);
    CHECK(trimmed.pending_free[GPU_TILE_TEXTURE] == 0);
    for (u32 d = 0; d < GPU_TILE_DOMAIN_COUNT; d++)
        CHECK(trimmed.live[d] == 0);
    CHECK(tile_domains_conserve(&trimmed));
    // That trim found the two unviewed spares and released both at once: per class one trim_released
    // and no retirement (nothing viewed). The release counters also hold what the reclaim before it
    // gave back on its own: the second pinned heap (the spare floor is one per class) but not the
    // single texture heap, which is that class's spare.
    GpuTileHeapStats trim_heaps = {};
    gpu_tile_heap_stats(&trim_heaps);
    CHECK(trim_heaps.trims == held_heaps.trims + 2);
    CHECK(trim_heaps.released[GPU_TILE_PINNED] == held_heaps.released[GPU_TILE_PINNED] + 2);
    CHECK(trim_heaps.released[GPU_TILE_TEXTURE] == held_heaps.released[GPU_TILE_TEXTURE] + 1);
    for (u32 c = 0; c < 2; c++) {
        CHECK(trim_heaps.trim_released[c] == held_heaps.trim_released[c] + 1);
        CHECK(trim_heaps.trim_retired[c] == held_heaps.trim_retired[c]);
        CHECK(trim_heaps.trim_view_released[c] == held_heaps.trim_view_released[c]);
        CHECK(trim_heaps.made[c] == held_heaps.made[c]);
    }

    // Same-class creation after a trim is visible in `made` and in the next sample's delta (churn is
    // derived offline from sample-to-sample deltas, not stored in the pool).
    u32 churn[GPU_TILE_HEAP_TILES];
    CHECK(gpu_tiles_alloc(GPU_TILE_DOMAIN_TEXTURE, GPU_TILE_HEAP_TILES, churn));
    GpuTileHeapStats churned = {};
    gpu_tile_heap_stats(&churned);
    CHECK(churned.made[GPU_TILE_TEXTURE] == trim_heaps.made[GPU_TILE_TEXTURE] + 1);
    CHECK(churned.made[GPU_TILE_PINNED] == trim_heaps.made[GPU_TILE_PINNED]);
    CHECK(churned.trim_released[GPU_TILE_TEXTURE] == trim_heaps.trim_released[GPU_TILE_TEXTURE]);
    gpu_tiles_free(GPU_TILE_DOMAIN_TEXTURE, GPU_TILE_HEAP_TILES, churn);
    gpu_tiles_reclaim();
    // At the budget even a just-rebuilt spare goes: one more trim_released, no retirement.
    trim_probe(heap_bytes * 2, heap_bytes * 2);
    GpuTilePoolStats churn_trimmed = {};
    gpu_tiles_pool_stats(&churn_trimmed);
    GpuTileHeapStats churn_trim_heaps = {};
    gpu_tile_heap_stats(&churn_trim_heaps);
    CHECK(tile_capacity_mib(&churn_trimmed) == 0);
    CHECK(churn_trim_heaps.trims == trim_heaps.trims + 1);
    CHECK(churn_trim_heaps.trim_released[GPU_TILE_TEXTURE] ==
          trim_heaps.trim_released[GPU_TILE_TEXTURE] + 1);
    CHECK(churn_trim_heaps.trim_retired[GPU_TILE_TEXTURE] == trim_heaps.trim_retired[GPU_TILE_TEXTURE]);
    CHECK(churn_trim_heaps.made[GPU_TILE_TEXTURE] == churned.made[GPU_TILE_TEXTURE]);

    gpu_wait_idle(); // trim retirement drain
    GpuVideoMemory trim_vm = {};
    bool have_trim_vm = have_vm && gpu_video_memory(&trim_vm);
    printf("tile-reclaim: capacity 192 -> %llu MiB -> 0 MiB, slot backing -> %llu B\n",
           (unsigned long long)tile_capacity_mib(&done), (unsigned long long)backing);
    if (!have_vm || !have_reclaim_vm || !have_trim_vm)
        printf("tile-reclaim: DXGI local: %s, %s, %s\n",
               have_vm ? "sampled" : "unavailable", have_reclaim_vm ? "sampled" : "unavailable",
               have_trim_vm ? "sampled" : "unavailable");
    else
        printf("tile-reclaim: DXGI local after alloc %llu MiB, after reclaim+drain %llu MiB, after "
               "trim+drain %llu MiB of %llu MiB\n",
               (unsigned long long)(full_vm.local_usage >> 20),
               (unsigned long long)(reclaim_vm.local_usage >> 20),
               (unsigned long long)(trim_vm.local_usage >> 20),
               (unsigned long long)(trim_vm.local_budget >> 20));

    // A viewed empty spare pinned heap is not released on trim: it retires (generation bumps) and is
    // released once its view unmaps it.
    u32 spare[GPU_TILE_HEAP_TILES];
    CHECK(gpu_tiles_alloc(GPU_TILE_DOMAIN_TARGET, GPU_TILE_HEAP_TILES, spare));
    gpu_tiles_free(GPU_TILE_DOMAIN_TARGET, GPU_TILE_HEAP_TILES, spare);
    gpu_tiles_reclaim();
    GpuTilePoolStats viewed_base = {};
    gpu_tiles_pool_stats(&viewed_base);
    CHECK(tile_capacity_mib(&viewed_base) == 64);
    u32 viewed_slot = GPU_TILE_MAX_HEAPS, viewed_serial = 0;
    for (u32 i = 0; i < GPU_TILE_MAX_HEAPS && viewed_slot == GPU_TILE_MAX_HEAPS; i++) {
        u32 serial = 0;
        if (gpu_tile_heap_view(i, &serial)) {
            viewed_slot = i;
            viewed_serial = serial;
        }
    }
    CHECK(viewed_slot != GPU_TILE_MAX_HEAPS && viewed_serial != 0);
    if (viewed_slot != GPU_TILE_MAX_HEAPS) {
        u32 gen0 = gpu_tile_pinned_generation();
        GpuTileHeapStats viewed_before_trim = {};
        gpu_tile_heap_stats(&viewed_before_trim);
        trim_probe(heap_bytes * 2 + 1, heap_bytes * 2);
        // The viewed spare cannot be released under its view: the trim retires it instead, which the
        // counters show as a retirement with no release yet.
        GpuTileHeapStats viewed_trim_heaps = {};
        gpu_tile_heap_stats(&viewed_trim_heaps);
        CHECK(viewed_trim_heaps.trims == viewed_before_trim.trims + 1);
        CHECK(viewed_trim_heaps.trim_retired[GPU_TILE_PINNED] ==
              viewed_before_trim.trim_retired[GPU_TILE_PINNED] + 1);
        CHECK(viewed_trim_heaps.trim_released[GPU_TILE_PINNED] ==
              viewed_before_trim.trim_released[GPU_TILE_PINNED]);
        CHECK(viewed_trim_heaps.trim_view_released[GPU_TILE_PINNED] ==
              viewed_before_trim.trim_view_released[GPU_TILE_PINNED]);
        CHECK(viewed_trim_heaps.released[GPU_TILE_PINNED] == viewed_before_trim.released[GPU_TILE_PINNED]);
        GpuTilePoolStats viewed_trimmed = {};
        gpu_tiles_pool_stats(&viewed_trimmed);
        // The retiring heap is still allocated until its view unmaps it.
        CHECK(tile_capacity_mib(&viewed_trimmed) == 64);
        CHECK(gpu_tile_heap_retiring(viewed_slot));
        CHECK(gpu_tile_pinned_generation() != gen0);
        CHECK(viewed_trimmed.live[GPU_TILE_DOMAIN_TARGET] == 0);
        CHECK(viewed_trimmed.live[GPU_TILE_DOMAIN_SLOT] == 0);
        CHECK(viewed_trimmed.live[GPU_TILE_DOMAIN_TEXTURE] == 0);
        CHECK(tile_domains_conserve(&viewed_trimmed));
        gpu_tile_heap_unviewed(viewed_slot);
        GpuTilePoolStats viewed_released = {};
        gpu_tiles_pool_stats(&viewed_released);
        CHECK(tile_capacity_mib(&viewed_released) == 0);
        CHECK(tile_domains_conserve(&viewed_released));
        // The unmap released the retired heap: the retirement is now closed as a view release.
        GpuTileHeapStats viewed_released_heaps = {};
        gpu_tile_heap_stats(&viewed_released_heaps);
        CHECK(viewed_released_heaps.trim_view_released[GPU_TILE_PINNED] ==
              viewed_trim_heaps.trim_view_released[GPU_TILE_PINNED] + 1);
        CHECK(viewed_released_heaps.trim_retired[GPU_TILE_PINNED] ==
              viewed_trim_heaps.trim_retired[GPU_TILE_PINNED]);
        CHECK(viewed_released_heaps.released[GPU_TILE_PINNED] ==
              viewed_trim_heaps.released[GPU_TILE_PINNED] + 1);
        CHECK(viewed_released_heaps.released[GPU_TILE_TEXTURE] == viewed_trim_heaps.released[GPU_TILE_TEXTURE]);
        gpu_wait_idle();
    }
    // --- frame-read heap affinity: a whole frame-read heap goes away, the stable one stays -----------
    //
    // Interleaved stable PT tiles and frame-read tiles fill two pinned heaps (1024 tiles each): the
    // viewed frame-read heap holds through a pending fence, retires on pressure, and releases whole when
    // its view unmaps, while the stable heap keeps every tile. Trim accounting is covered above.
    GpuTilePoolStats fr_start = {};
    gpu_tiles_pool_stats(&fr_start);
    GpuTileHeapStats fr_base = {};
    gpu_tile_heap_stats(&fr_base);
    const u64 fr_mib = tile_capacity_mib(&fr_start), heap_mib = heap_bytes >> 20;
    u32 stable[GPU_TILE_HEAP_TILES];
    u32 frame_read[GPU_TILE_HEAP_TILES];
    u32 st_taken = 0, fr_taken = 0;
    bool fr_ok = gpu_tiles_alloc(GPU_TILE_DOMAIN_PT, 1, &stable[0]);
    st_taken += fr_ok ? 1 : 0;
    while (fr_ok && fr_taken < GPU_TILE_HEAP_TILES) {
        fr_ok = gpu_tiles_alloc_frame_read(&frame_read[fr_taken]);
        fr_taken += fr_ok ? 1 : 0;
        if (fr_ok && st_taken < GPU_TILE_HEAP_TILES) {
            fr_ok = gpu_tiles_alloc(GPU_TILE_DOMAIN_PT, 1, &stable[st_taken]);
            st_taken += fr_ok ? 1 : 0;
        }
    }
    CHECK(fr_ok && fr_taken == GPU_TILE_HEAP_TILES && st_taken == GPU_TILE_HEAP_TILES);
    if (fr_ok) {
        const u32 fr_slot = frame_read[0] / GPU_TILE_HEAP_TILES;
        CHECK(fr_slot != stable[0] / GPU_TILE_HEAP_TILES); // affinity kept them apart
        GpuTilePoolStats full = {};
        gpu_tiles_pool_stats(&full);
        CHECK(tile_capacity_mib(&full) == fr_mib + 2 * heap_mib);
        CHECK(full.frame_read_heaps == fr_start.frame_read_heaps + 1);
        CHECK(full.frame_read_taken == fr_start.frame_read_taken + GPU_TILE_HEAP_TILES);
        CHECK(full.free[GPU_TILE_PINNED] == fr_start.free[GPU_TILE_PINNED]);
        CHECK(tile_domains_conserve(&full));

        // A pool view maps the frame-read heap; a reserved number never handed over holds its free batch.
        u32 fr_serial = 0;
        CHECK(gpu_tile_heap_view(fr_slot, &fr_serial) != nullptr && fr_serial != 0);
        u64 held = gpu_queue_reserve(slot);
        CHECK(held != 0);
        gpu_tiles_free(GPU_TILE_DOMAIN_PT, GPU_TILE_HEAP_TILES, frame_read);
        gpu_tiles_reclaim();
        GpuTilePoolStats pending = {};
        gpu_tiles_pool_stats(&pending);
        CHECK(pending.pending_free[GPU_TILE_PINNED] == GPU_TILE_HEAP_TILES);
        CHECK(pending.frame_read_taken == fr_start.frame_read_taken + GPU_TILE_HEAP_TILES);
        CHECK(pending.live[GPU_TILE_DOMAIN_PT] == fr_start.live[GPU_TILE_DOMAIN_PT] + GPU_TILE_HEAP_TILES);
        CHECK(tile_capacity_mib(&pending) == fr_mib + 2 * heap_mib);
        CHECK(!gpu_tile_heap_retiring(fr_slot)); // nothing is empty yet
        CHECK(tile_domains_conserve(&pending));

        // The fence passes: the frame-read heap empties; the stable tiles are untouched.
        gpu_queue_execute_reserved(queue, slot, held, 0, nullptr);
        gpu_queue_wait(slot, held);
        gpu_tiles_reclaim();
        GpuTilePoolStats done = {};
        gpu_tiles_pool_stats(&done);
        CHECK(done.free[GPU_TILE_PINNED] == fr_start.free[GPU_TILE_PINNED] + GPU_TILE_HEAP_TILES);
        CHECK(done.live[GPU_TILE_DOMAIN_PT] == fr_start.live[GPU_TILE_DOMAIN_PT] + GPU_TILE_HEAP_TILES);
        CHECK(done.frame_read_taken == fr_start.frame_read_taken);
        CHECK(tile_domains_conserve(&done));

        // Pressure retires the viewed empty frame-read heap; unmapping its view releases it whole.
        u32 gen = gpu_tile_pinned_generation();
        trim_probe(heap_bytes * 2 + 1, heap_bytes);
        CHECK(gpu_tile_heap_retiring(fr_slot));
        CHECK(gpu_tile_pinned_generation() != gen);
        gpu_tile_heap_unviewed(fr_slot);
        GpuTilePoolStats released = {};
        gpu_tiles_pool_stats(&released);
        GpuTileHeapStats fr_heaps = {};
        gpu_tile_heap_stats(&fr_heaps);
        CHECK(tile_capacity_mib(&released) == fr_mib + heap_mib); // only the stable heap remains
        CHECK(released.live[GPU_TILE_DOMAIN_PT] == fr_start.live[GPU_TILE_DOMAIN_PT] + GPU_TILE_HEAP_TILES);
        CHECK(released.frame_read_heaps == fr_start.frame_read_heaps);
        CHECK(fr_heaps.frame_read_released == fr_base.frame_read_released + 1);
        CHECK(tile_domains_conserve(&released));
        printf("tile-reclaim: frame-read heap released whole, pool -> %llu MiB, stable kept %llu MiB, "
               "frame-read releases +%u\n",
               (unsigned long long)tile_capacity_mib(&released), (unsigned long long)heap_mib,
               fr_heaps.frame_read_released - fr_base.frame_read_released);
    }
    // The stable tiles outlived every frame-read heap; give back what this case took either way.
    if (st_taken)
        gpu_tiles_free(GPU_TILE_DOMAIN_PT, st_taken, stable);
    if (fr_taken && !fr_ok)
        gpu_tiles_free(GPU_TILE_DOMAIN_PT, fr_taken, frame_read);
    gpu_tiles_reclaim();
    gpu_wait_idle();

    run_ring_floor_case(queue, slot);
    run_ring_parts_case(queue, slot);
    run_reserved_reuse(device, queue, slot);
    gpu_queue_unregister(slot);
    queue->Release();
    printf("on_taken: tile-reclaim %s (%d failures)\n", g_failures ? "FAILED" : "passed", g_failures);
    return g_failures;
}


// --- mixed read runs (gpu_translate_current_runs) ---------------------------------------------------

// An extent the page tables hold only in part: the pages they hold are read from their tiles (GPU work
// may have written them), the rest from the physical chunk's already-open window. The provider reports
// that split so a texture upload copies run by run, instead of translating the whole extent and giving
// every page the window serves a tile of its own. Reading through the runs must return the extent's
// bytes, the tile's bytes must survive to the CPU access, an unprepared alias must be refused, and a
// fully page-table extent has no window part left to report.
#define MIXED_PAGES 128u
#define MIXED_BYTES ((u64)MIXED_PAGES * PAGE_BYTES)
#define MIXED_TILED_PAGE 3u

// Contents identified by value, so a byte a GPU copy moved (or failed to move) is told apart.
static void mixed_fill(u8* dst, u64 bytes, u32 seed) {
    for (u64 i = 0; i < bytes / 4; i++) {
        u32 value = (u32)i * 2654435761u + seed;
        memcpy(dst + i * 4, &value, sizeof(value));
    }
}

struct GpuCopy {
    ID3D12Resource* dst;
    u64 dst_offset;
    ID3D12Resource* src;
    u64 src_offset;
    u64 bytes;
};

// Hands `count` buffer copies to the queue through the production admission and waits for them: the
// copies reach the page tables' tiles and the chunk window's title memory.
static void run_copies(ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list,
                       ID3D12CommandQueue* queue, u32 slot, const GpuCopy* copies, u32 count) {
    u64 number = gpu_queue_reserve(slot);
    CHECK(number != 0);
    CHECK(SUCCEEDED(allocator->Reset()));
    CHECK(SUCCEEDED(list->Reset(allocator, nullptr)));
    for (u32 i = 0; i < count; i++)
        list->CopyBufferRegion(copies[i].dst, copies[i].dst_offset, copies[i].src,
                               copies[i].src_offset, copies[i].bytes);
    CHECK(SUCCEEDED(list->Close()));
    ID3D12CommandList* lists[] = {list};
    {
        GpuPtWriter writer(queue);
        gpu_queue_execute_reserved(queue, slot, number, 1, lists);
    }
    gpu_queue_wait(slot, number);
    CHECK(gpu_queue_completed(slot) >= number);
}

// A frame-read heap the pack empties is given back whole: its tiles move into free slots of the heaps
// that stay (copied by the GPU, every entry and alias remapped), the pages read through their unchanged
// segment addresses, and the empty source heap retires under pressure and is released once the page
// tables' pool view unmaps it.
static void run_frame_read_pack(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    enum { SRC = 5, HOLES = 64 };
    const u64 heap_bytes = (u64)GPU_TILE_HEAP_TILES * GPU_TILE_SIZE;
    const u64 heap_mib = heap_bytes >> 20;
    gpu_wait_idle();
    gpu_tiles_reclaim();
    GpuTilePoolStats before = {};
    gpu_tiles_pool_stats(&before);
    GpuTileHeapStats heaps_before = {};
    gpu_tile_heap_stats(&heaps_before);
    // Fill every frame-read heap to its last free tile (and a whole one more when that leaves fewer than
    // the holes), so the only sparse frame-read heap is the one the SRC pages take next.
    const u32 fill = before.frame_read_heaps * GPU_TILE_HEAP_TILES - before.frame_read_taken;
    const u32 filler = fill + (fill >= HOLES ? 0 : GPU_TILE_HEAP_TILES);
    const u32 pages = filler + SRC + 1; // the last page is translated after the trim, to unmap the view
    MemAddressLimits limits = {};
    mem_gpu_window(&limits.lowest, &limits.highest);
    limits.alignment = MiB(8);
    const u32 flags = MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL;
    u8* base = (u8*)mem_reserve_placeholder((u64)pages * PAGE_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    u64* frames = (u64*)malloc((size_t)pages * sizeof(u64));
    u64* scattered = (u64*)malloc((size_t)pages * sizeof(u64));
    u8* alias = nullptr;
    ID3D12Resource* readback = nullptr;
    const bool have_frames = frames && scattered && mem_physical_alloc(pages, frames);
    bool mapped = false, alias_mapped = false, ok = have_frames;
    CHECK(have_frames);
    if (ok) {
        // Reversed frames: adjacent pages are not adjacent physical pages, so the pages are held in
        // page-table tiles rather than read through one direct window over consecutive frames.
        for (u32 i = 0; i < pages; i++)
            scattered[i] = frames[pages - 1 - i];
        mapped = mem_map_physical(base, pages, scattered);
        ok = mapped;
        CHECK(mapped);
    }
    GpuAddress addrs[SRC] = {};
    GpuAddress alias_addr = {};
    if (ok) {
        for (u32 i = 0; i < pages; i++)
            memset(base + (u64)i * PAGE_BYTES, (int)(0x20 + i % 0x5f), PAGE_BYTES);
        // The filler fills every frame-read heap to its last tile; the SRC pages after it take a heap of
        // their own, which is the one the pack empties. The last source page is translated below, after
        // the first readback, so its pending map keeps the pack from running yet.
        for (u32 i = 0; i < filler + SRC - 1; i++) {
            GpuAddress at = {};
            bool page_table = false;
            ok = gpu_translate((u64)(base + (u64)i * PAGE_BYTES), PAGE_BYTES, GPU_READ, &at, &page_table);
            CHECK(ok && page_table);
            if (!ok || !page_table) {
                ok = false;
                break;
            }
            if (i >= filler)
                addrs[i - filler] = at;
        }
    }
    if (ok) {
        alias = (u8*)mem_reserve_placeholder(PAGE_BYTES, limits, flags, PAGE_READWRITE, 0);
        CHECK(alias != nullptr);
        ok = alias != nullptr;
    }
    if (ok) {
        u64 alias_frame = scattered[filler]; // the frame the page at `filler` maps, not frames[filler]
        alias_mapped = mem_map_physical(alias, 1, &alias_frame);
        ok = alias_mapped;
        CHECK(alias_mapped);
    }
    if (ok) {
        bool alias_pt = false;
        ok = gpu_translate((u64)alias, PAGE_BYTES, GPU_READ, &alias_addr, &alias_pt);
        CHECK(ok && alias_pt);
        ok = ok && alias_pt;
    }
    if (ok) {
        // One batch: the holes the source heap's tiles move into.
        ok = mem_map_physical(base + (u64)(filler - HOLES) * PAGE_BYTES, HOLES, nullptr);
        CHECK(ok);
    }
    if (ok) {
        gpu_page_tables_submit(queue);
        gpu_wait_idle();
        gpu_tiles_reclaim();
        readback = make_readback(device, (u64)(SRC + 1) * PAGE_BYTES, 0xCC);
        CHECK(readback != nullptr);
        ok = readback != nullptr;
    }
    auto matches = [&](u32 count, const u8* page0) -> bool {
        GpuCopy copies[SRC + 1] = {};
        u32 n = 0;
        for (u32 i = 0; i < count; i++) {
            if (!addrs[i].buffer)
                return false;
            copies[n] = {readback, (u64)n * PAGE_BYTES, addrs[i].buffer, addrs[i].offset, PAGE_BYTES};
            n++;
        }
        copies[n++] = {readback, (u64)n * PAGE_BYTES, alias_addr.buffer, alias_addr.offset, PAGE_BYTES};
        run_copies(allocator, list, queue, slot, copies, n);
        void* got = nullptr;
        if (FAILED(readback->Map(0, nullptr, &got)) || !got)
            return false;
        bool same = true;
        for (u32 i = 0; i < count && same; i++)
            same = memcmp((u8*)got + (u64)i * PAGE_BYTES,
                          page0 && !i ? page0 : base + (u64)(filler + i) * PAGE_BYTES, PAGE_BYTES) == 0;
        if (same)
            same = memcmp((u8*)got + (u64)count * PAGE_BYTES,
                          page0 ? page0 : base + (u64)filler * PAGE_BYTES, PAGE_BYTES) == 0;
        readback->Unmap(0, nullptr);
        return same;
    };
    if (ok) {
        CHECK(matches(4, nullptr));
        // A translation after the last flush leaves a pending map: the pack skips without moving tiles.
        GpuAddress at = {};
        bool page_table = false;
        ok = gpu_translate((u64)(base + (u64)(filler + 4) * PAGE_BYTES), PAGE_BYTES, GPU_READ, &at,
                           &page_table);
        CHECK(ok && page_table);
        if (!ok || !page_table) {
            ok = false;
        } else {
            addrs[4] = at;
            GpuTilePoolStats pending = {};
            gpu_tiles_pool_stats(&pending);
            gpu_page_tables_request_pack(1);
            gpu_page_tables_pack();
            GpuTilePoolStats skipped = {};
            gpu_tiles_pool_stats(&skipped);
            CHECK(tile_capacity_mib(&skipped) == tile_capacity_mib(&pending));
            CHECK(skipped.frame_read_heaps == pending.frame_read_heaps);
            CHECK(skipped.frame_read_taken == pending.frame_read_taken);
            gpu_page_tables_submit(queue);
            gpu_wait_idle();
            gpu_tiles_reclaim();
        }
    }
    if (ok) {
        // Clean mappings and idle queues: the whole source heap moves into the destination holes.
        GpuTilePoolStats pre_pack = {};
        gpu_tiles_pool_stats(&pre_pack);
        gpu_page_tables_request_pack(1);
        gpu_page_tables_pack();
        gpu_wait_idle();
        gpu_tiles_reclaim();
        GpuTilePoolStats packed = {};
        gpu_tiles_pool_stats(&packed);
        CHECK(packed.frame_read_taken == pre_pack.frame_read_taken); // moved, none taken or given back
        CHECK(matches(SRC, nullptr));
        printf("on_taken: frame-read pack: taken %u -> %u, heaps %u -> %u, capacity %llu -> %llu MiB\n",
               pre_pack.frame_read_taken, packed.frame_read_taken, pre_pack.frame_read_heaps,
               packed.frame_read_heaps, (unsigned long long)tile_capacity_mib(&pre_pack),
               (unsigned long long)tile_capacity_mib(&packed));

        // Pressure retires the empty source heap (the pool's view still maps it); the next translation's
        // mapping makes the page tables sync their pool view, which unmaps that view and releases it whole.
        trim_probe(heap_bytes * 2 + 1, heap_bytes);
        const u64 marker = 0x1122334455667788ull;
        memcpy(base + (u64)filler * PAGE_BYTES, &marker, sizeof(marker));
        GpuAddress extra = {};
        bool extra_pt = false;
        CHECK(gpu_translate((u64)(base + (u64)(filler + SRC) * PAGE_BYTES), PAGE_BYTES, GPU_READ, &extra,
                            &extra_pt));
        CHECK(extra_pt);
        gpu_page_tables_submit(queue);
        gpu_wait_idle();
        gpu_tiles_reclaim();
        GpuTilePoolStats released = {};
        gpu_tiles_pool_stats(&released);
        GpuTileHeapStats heaps_after = {};
        gpu_tile_heap_stats(&heaps_after);
        CHECK(heaps_after.frame_read_released > heaps_before.frame_read_released);
        CHECK(tile_capacity_mib(&released) + heap_mib <= tile_capacity_mib(&pre_pack));
        // A later CPU write reaches the moved tile through the same segment address and its alias.
        CHECK(matches(SRC, base + (u64)filler * PAGE_BYTES));
        printf("on_taken: frame-read pack released %llu MiB (released +%u)\n",
               (unsigned long long)(tile_capacity_mib(&pre_pack) - tile_capacity_mib(&released)),
               heaps_after.frame_read_released - heaps_before.frame_read_released);
    }
    // Give back everything this case took either way.
    if (mapped) {
        CHECK(mem_map_physical(base, pages, nullptr));
        if (alias_mapped)
            CHECK(mem_map_physical(alias, 1, nullptr));
        gpu_page_tables_submit(queue);
        gpu_wait_idle();
        gpu_tiles_reclaim();
    }
    CHECK(mem_release(base));
    if (alias)
        CHECK(mem_release(alias));
    if (have_frames)
        mem_physical_free(pages, frames);
    free(frames);
    free(scattered);
    if (readback)
        readback->Release();
}

static bool readback_is_zero(ID3D12Resource* readback, u64 bytes) {
    void* mapped = nullptr;
    if (FAILED(readback->Map(0, nullptr, &mapped)) || !mapped)
        return false;
    bool zero = true;
    const u64* words = (const u64*)mapped;
    for (u64 i = 0; zero && i < bytes / sizeof(u64); i++)
        zero = words[i] == 0;
    readback->Unmap(0, nullptr);
    return zero;
}

static bool readback_equals(ID3D12Resource* readback, const void* want, u64 bytes) {
    void* mapped = nullptr;
    if (FAILED(readback->Map(0, nullptr, &mapped)) || !mapped)
        return false;
    const bool same = memcmp(mapped, want, (size_t)bytes) == 0;
    readback->Unmap(0, nullptr);
    return same;
}

static bool readback_fill(ID3D12Resource* readback, u64 offset, u64 bytes, u8 value) {
    void* mapped = nullptr;
    if (FAILED(readback->Map(0, nullptr, &mapped)) || !mapped)
        return false;
    memset((u8*)mapped + offset, value, (size_t)bytes);
    readback->Unmap(0, nullptr);
    return true;
}

// Keep the translated buffer and offset of a recorded copy across release and reuse.
// Flushing in the gap leaves a pinned page mapped to zeros until the new backing is published.
static void run_released_section_route(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                       ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    const u64 bytes = PAGE_BYTES;
    MemAddressLimits limits = {};
    mem_gpu_window(&limits.lowest, &limits.highest);
    limits.alignment = MiB(8);
    const u32 flags = MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS;
    u8* first = (u8*)mem_alloc_virtual(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                       flags, 0);
    CHECK(first != nullptr);
    if (!first)
        return;
    u8 pattern[PAGE_BYTES];
    memset(pattern, 0x37, bytes);
    memcpy(first, pattern, bytes);
    GpuAddress route = {};
    bool pinned = false;
    bool routed = gpu_translate((u64)first, bytes, GPU_READ, &route, nullptr, false, false, true, &pinned);
    CHECK(routed && pinned);
    ID3D12Resource* readback = routed && pinned ? make_readback(device, bytes, 0xCC) : nullptr;
    CHECK(readback != nullptr);
    if (!readback) {
        if (pinned)
            gpu_page_tables_view_unpin((u64)first, bytes);
        CHECK(mem_release(first));
        return;
    }
    const GpuCopy copy = {readback, 0, route.buffer, route.offset, bytes};
    auto read = [&]() {
        gpu_page_tables_submit(queue);
        CHECK(readback_fill(readback, 0, bytes, 0xCC));
        run_copies(allocator, list, queue, slot, &copy, 1);
    };
    read();
    CHECK(readback_equals(readback, pattern, bytes));

    CHECK(mem_release(first));
    read();
    CHECK(readback_is_zero(readback, bytes));

    MemAddressLimits exact = {};
    exact.lowest = (u64)first;
    exact.highest = (u64)first + bytes - 1;
    exact.alignment = MiB(8);
    u8* second = (u8*)mem_alloc_virtual(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, exact,
                                        flags, 0);
    CHECK(second == first);
    if (second) {
        memset(pattern, 0x82, bytes);
        memcpy(second, pattern, bytes);
        read();
        CHECK(readback_equals(readback, pattern, bytes));
    }
    gpu_page_tables_view_unpin((u64)first, bytes);
    if (second)
        CHECK(mem_release(second));
    gpu_page_tables_submit(queue);
    readback->Release();
}

// Placeholder pages whose frames have no system memory are served as zeros through their unmapped
// segment pages (no tile). A normal GPU_READ translation with a view pin takes that route, GPU work reads
// zeros through it, and only the pages that gain memory or a tile are promoted - never their neighbours.
static void run_deferred_zero_reads(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                    ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    enum { pages = 128 };
    const u64 bytes = (u64)pages * PAGE_BYTES;
    MemAddressLimits limits = {};
    mem_gpu_window(&limits.lowest, &limits.highest);
    limits.alignment = MiB(8);
    const u32 flags = MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL;
    u8* base = (u8*)mem_reserve_placeholder(bytes, limits, flags, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    u64 frames[pages] = {};
    CHECK(mem_physical_alloc(pages, frames));
    CHECK(mem_map_physical(base, pages, frames));
    CHECK(!mem_physical_bound(frames[0]));
    for (u32 i = 1; i < pages; i++)
        CHECK(!mem_physical_bound(frames[i]));

    PageTableUsage before = {}, zero = {};
    PageTableUsage before_cpu = {}, after_cpu = {};
    PageTableUsage before_gpu = {}, eager = {}, after_gpu = {};
    PageTableUsage before_remap = {}, after_pending = {}, after_remap = {};
    gpu_page_tables_usage(&before);
    GpuAddress read = {};
    bool read_pt = false, pinned = false;
    const bool read_ok = gpu_translate((u64)base, bytes, GPU_READ, &read, &read_pt, false, false, true,
                                       &pinned);
    CHECK(read_ok);
    CHECK(read_pt);
    CHECK(pinned);
    if (!read_ok || !read_pt || !pinned) {
        if (pinned)
            gpu_page_tables_view_unpin((u64)base, bytes);
        CHECK(mem_map_physical(base, pages, nullptr));
        CHECK(mem_release(base));
        mem_physical_free(pages, frames);
        return;
    }
    gpu_page_tables_usage(&zero);
    CHECK(zero.tiles == before.tiles); // no tile for any of the 128 pages
    CHECK(zero.deferred_zero_pages == before.deferred_zero_pages + pages);
    CHECK(!mem_physical_bound(frames[0]));

    ID3D12Resource* readback = make_readback(device, bytes, 0xCC);
    CHECK(readback != nullptr);
    if (!readback) {
        gpu_page_tables_view_unpin((u64)base, bytes);
        CHECK(mem_map_physical(base, pages, nullptr));
        CHECK(mem_release(base));
        mem_physical_free(pages, frames);
        return;
    }
    gpu_page_tables_submit(queue);
    GpuCopy whole = {readback, 0, read.buffer, read.offset, bytes};
    run_copies(allocator, list, queue, slot, &whole, 1);
    CHECK(readback_is_zero(readback, bytes));

    // One page gains memory through a CPU alias: exactly that page is promoted, and the translation made
    // before the write sees the CPU's bytes.
    u8 pattern[PAGE_BYTES];
    for (u32 i = 0; i < PAGE_BYTES; i++)
        pattern[i] = (u8)(i * 7u + 3u);
    u8* alias = (u8*)mem_reserve_placeholder(PAGE_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(alias != nullptr);
    if (alias) {
        CHECK(mem_map_physical(alias, 1, &frames[0]));
        memcpy(alias, pattern, PAGE_BYTES);
        CHECK(mem_physical_bound(frames[0]));
        gpu_page_tables_usage(&before_cpu);
        gpu_page_tables_submit(queue);
        gpu_page_tables_usage(&after_cpu);
        CHECK(after_cpu.tiles == before_cpu.tiles + PAGE_BYTES);
        CHECK(after_cpu.deferred_zero_pages == before_cpu.deferred_zero_pages - 1);
        CHECK(after_cpu.promotions == before_cpu.promotions + 1);
        GpuCopy page0 = {readback, 0, read.buffer, read.offset, PAGE_BYTES};
        run_copies(allocator, list, queue, slot, &page0, 1);
        CHECK(readback_equals(readback, pattern, PAGE_BYTES));
    }

    // A normal GPU_WRITE translation through another alias is eager before its frame has memory: it takes
    // one tile, the GPU write lands in it, and the original translation reads the same bytes. No neighbour
    // is promoted. The GPU alias is read by GPU work before any CPU touch.
    u8* alias2 = (u8*)mem_reserve_placeholder(PAGE_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(alias2 != nullptr);
    if (alias2) {
        CHECK(mem_map_physical(alias2, 1, &frames[1]));
        gpu_page_tables_usage(&before_gpu);
        GpuAddress gw = {};
        bool gw_pt = false;
        const bool gw_ok = gpu_translate((u64)alias2, PAGE_BYTES, GPU_WRITE, &gw, &gw_pt);
        CHECK(gw_ok);
        CHECK(gw_pt);
        gpu_page_tables_usage(&eager);
        CHECK(eager.tiles == before_gpu.tiles + PAGE_BYTES);
        CHECK(!mem_physical_bound(frames[1]));
        if (gw_ok && gw_pt) {
            gpu_page_tables_submit(queue);
            u8 gpu_pattern[PAGE_BYTES];
            for (u32 i = 0; i < PAGE_BYTES; i++)
                gpu_pattern[i] = (u8)(i * 13u + 5u);
            ID3D12Resource* upload = make_upload(device, PAGE_BYTES, gpu_pattern);
            CHECK(upload != nullptr);
            if (upload) {
                u64 number = gpu_write(allocator, list, queue, slot, gw, upload, PAGE_BYTES);
                gpu_queue_wait(slot, number);
                CHECK(gpu_queue_completed(slot) >= number);
                upload->Release();
                CHECK(readback_fill(readback, 0, PAGE_BYTES, 0xCC));
                // The read translation taken before the write, not the write's own alias, must return the
                // GPU's bytes through the frame's tile - and before any CPU copy back of the page.
                GpuCopy page1 = {readback, 0, read.buffer, read.offset + PAGE_BYTES, PAGE_BYTES};
                run_copies(allocator, list, queue, slot, &page1, 1);
                CHECK(readback_equals(readback, gpu_pattern, PAGE_BYTES));
                mem_flush_taken_pages(alias2, PAGE_BYTES);
                CHECK(memcmp(alias2, gpu_pattern, PAGE_BYTES) == 0);
                gpu_page_tables_usage(&after_gpu);
                CHECK(after_gpu.tiles == eager.tiles);
                CHECK(after_gpu.tiles == before.tiles + 2 * PAGE_BYTES);
                CHECK(after_gpu.deferred_zero_pages == before.deferred_zero_pages + pages - 2);
                // The GPU write gave frame 1 a tile; the base address's page for it promotes from that
                // tile at the next flush (the page itself never gained a CPU alias).
                CHECK(after_gpu.promotions == before_gpu.promotions + 1);
                for (u32 i = 2; i < pages; i++)
                    CHECK(!mem_physical_bound(frames[i]));
            }
        }
    }

    // A direct GPU_WRITE on the SAME address upgrades a page the read translation already deferred: it
    // must fail closed onto a tile (never keep serving the zero page), and the bytes written there are
    // what the earlier read translation returns.
    {
        const u64 upgrade_va = (u64)base + 3 * PAGE_BYTES;
        u8 upgrade_pattern[PAGE_BYTES];
        for (u32 i = 0; i < PAGE_BYTES; i++)
            upgrade_pattern[i] = (u8)(i * 29u + 11u);
        PageTableUsage before_upgrade = {}, after_upgrade = {};
        gpu_page_tables_usage(&before_upgrade);
        GpuAddress sw = {};
        bool sw_pt = false;
        const bool sw_ok = gpu_translate(upgrade_va, PAGE_BYTES, GPU_WRITE, &sw, &sw_pt);
        CHECK(sw_ok);
        CHECK(sw_pt);
        CHECK(!mem_physical_bound(frames[3]));
        if (sw_ok && sw_pt) {
            gpu_page_tables_submit(queue);
            ID3D12Resource* upgrade_upload = make_upload(device, PAGE_BYTES, upgrade_pattern);
            CHECK(upgrade_upload != nullptr);
            if (upgrade_upload) {
                u64 number = gpu_write(allocator, list, queue, slot, sw, upgrade_upload, PAGE_BYTES);
                gpu_queue_wait(slot, number);
                CHECK(gpu_queue_completed(slot) >= number);
                upgrade_upload->Release();
                CHECK(readback_fill(readback, 0, PAGE_BYTES, 0xCC));
                GpuCopy upgraded = {readback, 0, read.buffer, read.offset + 3 * PAGE_BYTES, PAGE_BYTES};
                run_copies(allocator, list, queue, slot, &upgraded, 1);
                CHECK(readback_equals(readback, upgrade_pattern, PAGE_BYTES));
                gpu_page_tables_usage(&after_upgrade);
                CHECK(after_upgrade.tiles == before_upgrade.tiles + PAGE_BYTES);
                CHECK(after_upgrade.deferred_zero_pages == before_upgrade.deferred_zero_pages - 1);
                CHECK(!mem_physical_bound(frames[3]));
            }
        }
    }

    // Remap the first page to a pending frame and back to its bound frame while the translation's view
    // pin is held. The intermediate submit serves the pending page as zeros; mapping back restores the
    // bound page and its tile, so replaying the same translated buffer returns the page unchanged.
    if (alias) {
        gpu_page_tables_usage(&before_remap);
        u64 pending = frames[2];
        CHECK(mem_map_physical(base, 1, &pending));
        CHECK(!mem_physical_bound(frames[2]));
        gpu_page_tables_submit(queue);
        gpu_page_tables_usage(&after_pending);
        CHECK(readback_fill(readback, 0, PAGE_BYTES, 0xCC));
        GpuCopy pending_read = {readback, 0, read.buffer, read.offset, PAGE_BYTES};
        run_copies(allocator, list, queue, slot, &pending_read, 1);
        CHECK(readback_is_zero(readback, PAGE_BYTES));
        CHECK(mem_map_physical(base, 1, &frames[0]));
        CHECK(mem_physical_bound(frames[0]));
        gpu_page_tables_submit(queue);
        gpu_page_tables_usage(&after_remap);
        CHECK(after_remap.tiles == before_remap.tiles);
        CHECK(readback_fill(readback, 0, PAGE_BYTES, 0xCC));
        GpuCopy replay = {readback, 0, read.buffer, read.offset, PAGE_BYTES};
        run_copies(allocator, list, queue, slot, &replay, 1);
        CHECK(readback_equals(readback, pattern, PAGE_BYTES));
    }

    printf("deferred-zero: read %u pages, tables %llu -> %llu B (zero-read +%llu B), CPU page +%llu B, "
           "GPU page +%llu B (tiles +%llu B), deferred %llu -> %llu, remap tiles %llu -> %llu -> %llu, "
           "promotions %llu -> %llu\n",
           (unsigned)pages, (unsigned long long)before.tiles, (unsigned long long)after_gpu.tiles,
           (unsigned long long)(zero.tiles - before.tiles),
           (unsigned long long)(after_cpu.tiles - before_cpu.tiles),
           (unsigned long long)(eager.tiles - before_gpu.tiles),
           (unsigned long long)(after_gpu.tiles - before.tiles),
           (unsigned long long)before.deferred_zero_pages,
           (unsigned long long)after_gpu.deferred_zero_pages,
           (unsigned long long)before_remap.tiles, (unsigned long long)after_pending.tiles,
           (unsigned long long)after_remap.tiles, (unsigned long long)before.promotions,
           (unsigned long long)after_gpu.promotions);

    // Retire the view pin and every placeholder mapping, let the page tables release their tiles
    // through a submit, then release the mappings and physical frames.
    gpu_page_tables_view_unpin((u64)base, bytes);
    CHECK(mem_map_physical(base, pages, nullptr));
    if (alias)
        CHECK(mem_map_physical(alias, 1, nullptr));
    if (alias2)
        CHECK(mem_map_physical(alias2, 1, nullptr));
    gpu_page_tables_submit(queue);
    // Deferring one page again makes the next flush scan the list: every page unmapped above leaves it
    // (their entries no longer say logical zero), so only the probe's own page is still deferred - the
    // 128 pages of this test leave no extra entry behind.
    u8* probe = (u8*)mem_reserve_placeholder(PAGE_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(probe != nullptr);
    if (probe) {
        CHECK(mem_map_physical(probe, 1, &frames[2]));
        CHECK(!mem_physical_bound(frames[2]));
        GpuAddress probe_read = {};
        bool probe_pt = false;
        CHECK(gpu_translate((u64)probe, PAGE_BYTES, GPU_READ, &probe_read, &probe_pt));
        CHECK(probe_pt);
        gpu_page_tables_submit(queue);
        PageTableUsage after_cleanup = {};
        gpu_page_tables_usage(&after_cleanup);
        CHECK(after_cleanup.deferred_zero_pages == before.deferred_zero_pages + 1);
        CHECK(mem_map_physical(probe, 1, nullptr));
        CHECK(mem_release(probe));
    }
    if (alias)
        CHECK(mem_release(alias));
    if (alias2)
        CHECK(mem_release(alias2));
    CHECK(mem_release(base));
    mem_physical_free(pages, frames);
    readback->Release();
}

// --- mixed-source detile over real swizzled 64 KiB blocks -------------------------------------------

// gpu_untile_dispatch_mixed reads one subresource from four runs at once: a page-table tile (the GPU
// marker page) and the already-open windows of the neighbouring physical pages. Each console texture is
// exactly four 64 KiB swizzle blocks, so the runs cut at block boundaries. The shader's output must be
// the bytes the CPU layout library derives from the same composite, with 1/2-byte elements packed into
// dwords and 8/16-byte elements read whole. The split itself takes no tile and no copyback; the
// whole-span translation the mixed path replaces takes one tile per window page (measured).
struct MixedCase {
    DXGI_FORMAT format;
    u32 width, height;
};

static void run_mixed_untile_gpu(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                 ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    if (console_layout_generation() == 0) {
        const bool laid_out = console_layout_init(CONSOLE_SERIES_X);
        CHECK(laid_out);
        if (!laid_out) {
            printf("mixed-untile: console layout init failed\n");
            return;
        }
    }
    const u32 group_bytes = GPU_UNTILE_MIXED_RUNS * PAGE_BYTES;
    const MixedCase cases[] = {
        {DXGI_FORMAT_R8_UNORM, 512, 512},
        {DXGI_FORMAT_R16_UNORM, 512, 256},
        {DXGI_FORMAT_R32_UINT, 256, 256},
        {DXGI_FORMAT_R32G32_UINT, 256, 128},
        {DXGI_FORMAT_R32G32B32A32_UINT, 128, 128},
    };
    for (u32 c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        ConsoleTextureDesc d = {};
        d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.width = cases[c].width;
        d.height = cases[c].height;
        d.depth_or_array_size = 1;
        d.mip_levels = 1;
        d.format = cases[c].format;
        d.sample_count = 1;
        d.layout = CONSOLE_LAYOUT_SWIZZLE | ADDR_SW_64KB_S_X;
        d.flags = D3D12_RESOURCE_FLAG_NONE;
        ConsoleTextureLayout layout = {};
        ConsoleSubresourceAddressing a = {};
        if (!console_texture_layout(d, &layout) ||
            !console_subresource_addressing(d, layout, 0, 0, 0, &a, true)) {
            printf("mixed-untile: %ux%u format %u has no addressing\n", (unsigned)d.width, (unsigned)d.height,
                   (unsigned)d.format);
            CHECK(false);
            continue;
        }
        u64 start = 0, end = 0;
        console_subresource_extent(a, &start, &end);
        const u64 row_pitch = (u64)a.width * a.bytes_per_element;
        const u64 slice_pitch = row_pitch * a.height;
        if (end > group_bytes || row_pitch > 0xFFFFFFFFull || slice_pitch > 0xFFFFFFFFull) {
            printf("mixed-untile: %ux%u format %u does not fit four pages (%llu)\n", (unsigned)d.width,
                   (unsigned)d.height, (unsigned)d.format, (unsigned long long)end);
            CHECK(false);
            continue;
        }

        MemAddressLimits limits = {};
        mem_gpu_window(&limits.lowest, &limits.highest);
        limits.alignment = MiB(8);
        const u32 flags = MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL;
        u8* base = (u8*)mem_reserve_placeholder(group_bytes, limits, flags, PAGE_READWRITE, 0);
        CHECK(base != nullptr);
        if (!base)
            continue;
        u64 frames[GPU_UNTILE_MIXED_RUNS] = {};
        CHECK(mem_physical_alloc(GPU_UNTILE_MIXED_RUNS, frames));
        // Page 0 -> frame 1, page 1 -> frame 2, page 2 -> frame 3, page 3 -> frame 0: the tile page's
        // neighbours and the last two windows are not adjacent physical pages, so four runs remain.
        u64 scattered[GPU_UNTILE_MIXED_RUNS] = {frames[1], frames[2], frames[3], frames[0]};
        CHECK(mem_map_physical(base, GPU_UNTILE_MIXED_RUNS, scattered));
        for (u32 k = 0; k < GPU_UNTILE_MIXED_RUNS; k++)
            CHECK(mem_physical_ptr(frames[k]) != nullptr);

        u8* linear = (u8*)malloc((size_t)slice_pitch);
        u8* expected = (u8*)malloc((size_t)slice_pitch);
        u8* composite = (u8*)malloc((size_t)group_bytes);
        CHECK(linear && expected && composite);
        if (!linear || !expected || !composite) {
            free(composite);
            free(linear);
            free(expected);
            continue;
        }
        mixed_fill(linear, slice_pitch, 0x9E37u + a.bytes_per_element);
        if (!console_copy_subresource(d, layout, 0, 0, 0, composite, linear, row_pitch, slice_pitch,
                                      true)) {
            printf("mixed-untile: %ux%u format %u did not copy in\n", (unsigned)d.width, (unsigned)d.height,
                   (unsigned)d.format);
            CHECK(false);
            free(composite);
            free(linear);
            free(expected);
            continue;
        }
        // Bind the frames and fill title memory before the page tables take any page: base is not
        // touched after gpu_translate below, or the CPU read would copy the newer tile back.
        memcpy(base, composite, (size_t)group_bytes);

        // The page the page tables hold (GPU work writes its marker), then the neighbours' open windows.
        GpuAddress tiled = {};
        bool tiled_pt = false;
        CHECK(gpu_translate((u64)base + PAGE_BYTES, PAGE_BYTES, GPU_WRITE, &tiled, &tiled_pt));
        CHECK(tiled_pt);
        if (!tiled_pt) {
            free(composite);
            free(linear);
            free(expected);
            continue;
        }
        for (u32 p = 0; p < GPU_UNTILE_MIXED_RUNS; p++) {
            if (p == 1)
                continue;
            GpuAddress opened = {};
            CHECK(gpu_translate_bound_physical((u64)base + p * PAGE_BYTES, PAGE_BYTES, true, &opened));
        }
        gpu_page_tables_submit(queue);
        u32 marker = 0xC0FFEE00u + a.bytes_per_element;
        ID3D12Resource* upload = make_upload(device, sizeof(marker), &marker);
        CHECK(upload != nullptr);
        if (!upload) {
            free(composite);
            free(linear);
            free(expected);
            continue;
        }
        gpu_queue_wait(slot, gpu_write(allocator, list, queue, slot, tiled, upload, sizeof(marker)));

        // The composite the runs must read: the swizzled blocks with the marker at the tile page's start.
        // Only `composite` is touched here; base keeps the newer tile.
        memcpy(composite + PAGE_BYTES, &marker, sizeof(marker));
        if (!console_copy_subresource(d, layout, 0, 0, 0, composite, expected, row_pitch, slice_pitch,
                                      false)) {
            printf("mixed-untile: %ux%u format %u did not copy out\n", (unsigned)d.width, (unsigned)d.height,
                   (unsigned)d.format);
            CHECK(false);
            free(composite);
            upload->Release();
            free(linear);
            free(expected);
            continue;
        }
        free(composite);

        GpuReadRun reads[GPU_UNTILE_MIXED_RUNS] = {};
        u32 count = 0;
        bool needs_flush = false;
        CHECK(gpu_translate_current_runs((u64)base, group_bytes, reads, GPU_UNTILE_MIXED_RUNS, &count,
                                         &needs_flush));
        if (needs_flush)
            gpu_page_tables_submit(queue);
        CHECK(count == GPU_UNTILE_MIXED_RUNS);
        if (count != GPU_UNTILE_MIXED_RUNS) {
            printf("mixed-untile: %ux%u format %u produced %u runs\n", (unsigned)d.width, (unsigned)d.height,
                   (unsigned)d.format, (unsigned)count);
            upload->Release();
            free(linear);
            free(expected);
            continue;
        }
        GpuUntileRun runs[GPU_UNTILE_MIXED_RUNS] = {};
        u64 at = 0, page_table_bytes = 0, window_bytes = 0;
        for (u32 i = 0; i < count; i++) {
            runs[i].source = reads[i].address.desktop_address;
            at += reads[i].bytes;
            runs[i].end = (u32)at;
            if (reads[i].page_table)
                page_table_bytes += reads[i].bytes;
            else
                window_bytes += reads[i].bytes;
        }
        CHECK(at == group_bytes);
        CHECK(page_table_bytes == PAGE_BYTES);
        CHECK(window_bytes == (u64)(GPU_UNTILE_MIXED_RUNS - 1) * PAGE_BYTES);

        ID3D12Resource* destination =
            make_default(device, slice_pitch, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        CHECK(destination != nullptr);
        if (!destination) {
            upload->Release();
            free(linear);
            free(expected);
            continue;
        }
        CHECK(SUCCEEDED(allocator->Reset()));
        CHECK(SUCCEEDED(list->Reset(allocator, nullptr)));
        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = destination;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        list->ResourceBarrier(1, &barrier);
        PageTableUsage before_dispatch = {};
        gpu_page_tables_usage(&before_dispatch);
        CHECK(gpu_untile_mixed_begin(list));
        CHECK(gpu_untile_dispatch_mixed(list, runs, count, a, destination->GetGPUVirtualAddress(),
                                        (u32)row_pitch, (u32)slice_pitch));
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list->ResourceBarrier(1, &barrier);
        CHECK(SUCCEEDED(list->Close()));
        ID3D12CommandList* lists[] = {list};
        u64 number = gpu_queue_execute(queue, slot, 1, lists);
        gpu_queue_wait(slot, number);
        CHECK(gpu_queue_completed(slot) >= number);
        PageTableUsage after_dispatch = {};
        gpu_page_tables_usage(&after_dispatch);
        CHECK(after_dispatch.tiles == before_dispatch.tiles);
        CHECK(after_dispatch.downloads == before_dispatch.downloads);

        ID3D12Resource* readback = make_readback(device, slice_pitch, 0xCC);
        CHECK(readback != nullptr);
        if (!readback) {
            destination->Release();
            upload->Release();
            free(linear);
            free(expected);
            continue;
        }
        GpuCopy copy = {readback, 0, destination, 0, slice_pitch};
        run_copies(allocator, list, queue, slot, &copy, 1);
        void* read_back = nullptr;
        CHECK(SUCCEEDED(readback->Map(0, nullptr, &read_back)));
        CHECK(memcmp(read_back, expected, (size_t)slice_pitch) == 0);
        readback->Unmap(0, nullptr);

        // The whole-span translation the mixed path replaces: one tile per window page, none for the
        // page already tiled. The split above took no tile at all.
        PageTableUsage before_control = {};
        gpu_page_tables_usage(&before_control);
        GpuAddress whole = {};
        bool whole_pt = false;
        bool whole_flush = false;
        CHECK(gpu_translate_current((u64)base, group_bytes, &whole, &whole_pt, true, &whole_flush));
        CHECK(whole_pt);
        PageTableUsage after_control = {};
        gpu_page_tables_usage(&after_control);
        const u64 avoided = after_control.tiles - before_control.tiles;
        CHECK(avoided == (u64)(GPU_UNTILE_MIXED_RUNS - 1) * PAGE_BYTES);

        printf("mixed-untile %ux%u %u B/elem: runs %u (pt %llu KiB, window %llu KiB), compared %llu B, "
               "tiles +%llu B, avoided %llu KiB\n",
               (unsigned)d.width, (unsigned)d.height, (unsigned)a.bytes_per_element, (unsigned)count,
               (unsigned long long)(page_table_bytes >> 10), (unsigned long long)(window_bytes >> 10),
               (unsigned long long)slice_pitch,
               (unsigned long long)(after_dispatch.tiles - before_dispatch.tiles),
               (unsigned long long)(avoided >> 10));

        readback->Release();
        destination->Release();
        upload->Release();
        free(linear);
        free(expected);
    }
}

// A 7680-byte row straddles both edges of the GPU-written page. Exercise the real
// upload planner and compare every texel, including the marker in the second fragment.
static void run_mixed_linear(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                             ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list,
                             u8* base, const u8* expected) {
    if (!console_layout_generation())
        CHECK(console_layout_init(CONSOLE_SERIES_X));
    texture_sync_init();
    constexpr u32 width = 1920, height = 1080, pitch = width * 4;
    ConsoleResource r = {};
    r.gpu_address = (u64)base;
    r.console_bytes = MIXED_BYTES;
    r.desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    r.desc.Width = width;
    r.desc.Height = height;
    r.desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    r.desc.DepthOrArraySize = r.desc.MipLevels = r.desc.SampleDesc.Count = 1;
    r.desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = r.desc.Dimension;
    desc.Width = width;
    desc.Height = height;
    desc.Format = r.desc.Format;
    desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    CHECK(SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                    IID_PPV_ARGS(&r.texture))));
    ID3D12GraphicsCommandList8* upload = nullptr;
    CHECK(SUCCEEDED(list->QueryInterface(IID_PPV_ARGS(&upload))));
    ID3D12Resource* readback = make_readback(device, pitch * height, 0xCC);
    if (!r.texture || !upload || !readback) {
        CHECK(false);
        if (r.texture)
            r.texture->Release();
        if (upload)
            upload->Release();
        if (readback)
            readback->Release();
        return;
    }
    GpuRing scratch = {}, staging = {};
    scratch.slot = staging.slot = slot;
    staging.upload = true;
    TextureUploadSources sources = {};
    PageTableUsage before = {}, after = {};
    gpu_page_tables_usage(&before);
    CHECK(SUCCEEDED(allocator->Reset()));
    CHECK(SUCCEEDED(upload->Reset(allocator, nullptr)));
    texture_sync_add(&r);
    u64 number = 0;
    bool recorded = texture_sync_record(slot, &number, upload, nullptr, 0, &sources, &scratch, &staging);
    CHECK(recorded && number);
    if (number) {
        gpu_page_tables_submit(queue);
        ID3D12CommandList* commands[] = {upload};
        gpu_queue_execute_reserved(queue, slot, number, recorded ? 1 : 0, commands, GpuListAccess::Texture);
        gpu_queue_wait(slot, number);
    }
    gpu_page_tables_usage(&after);
    CHECK(after.tiles == before.tiles && after.downloads == before.downloads);
    CHECK(!scratch.buffer && !staging.buffer);
    CHECK(SUCCEEDED(allocator->Reset()));
    CHECK(SUCCEEDED(list->Reset(allocator, nullptr)));
    D3D12_TEXTURE_COPY_LOCATION src = {r.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION dst = {readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint.Footprint = {desc.Format, width, height, 1, pitch};
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    CHECK(SUCCEEDED(list->Close()));
    ID3D12CommandList* commands[] = {list};
    gpu_queue_wait(slot, gpu_queue_execute(queue, slot, 1, commands, GpuListAccess::Texture));
    CHECK(readback_equals(readback, expected, pitch * height));
    texture_sync_remove(&r);
    for (u32 i = 0; i < sources.count; i++)
        sources.resources[i]->Release();
    gpu_ring_release(&scratch);
    gpu_ring_release(&staging);
    readback->Release();
    upload->Release();
    r.texture->Release();
}

static void run_mixed_read_runs(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    MemAddressLimits limits = {};
    mem_gpu_window(&limits.lowest, &limits.highest);
    limits.alignment = MiB(8); // the whole extent inside one 2 GiB page-table segment
    const u32 flags = MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL;
    u8* base = (u8*)mem_reserve_placeholder(MIXED_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base) {
        printf("mixed-runs: no 8 MiB placeholder\n");
        return;
    }
    u64 frames[MIXED_PAGES] = {};
    CHECK(mem_physical_alloc(MIXED_PAGES, frames));
    // Frames need not be consecutive, and a page's frame may sit in any chunk: the provider must report
    // whatever runs the backing produces.
    CHECK(mem_map_physical(base, MIXED_PAGES, frames));

    u8* expected = (u8*)malloc(MIXED_BYTES);
    GpuReadRun* runs = (GpuReadRun*)malloc(MIXED_PAGES * sizeof(GpuReadRun));
    CHECK(expected && runs);
    if (!expected || !runs) {
        free(expected);
        free(runs);
        printf("mixed-runs: out of memory\n");
        return;
    }
    mixed_fill(expected, MIXED_BYTES, 0x1234u);
    memcpy(base, expected, MIXED_BYTES); // binds the frames: the window's pages are not pending

    // The page the page tables hold: taken by GPU work, so its tile is newer than title memory. Made
    // before the chunk's window is opened, so the page tables serve it rather than a window.
    GpuAddress tiled = {};
    bool tiled_pt = false;
    CHECK(gpu_translate((u64)base + MIXED_TILED_PAGE * PAGE_BYTES, PAGE_BYTES, GPU_WRITE, &tiled,
                        &tiled_pt));
    CHECK(tiled_pt);
    if (!tiled_pt) {
        printf("mixed-runs: the tiled page was served by a window\n");
        free(expected);
        free(runs);
        return;
    }
    // The chunk window of every other page's frame, open before the provider is asked (it never opens
    // one itself). One page at a time: the frames need not be one contiguous block.
    for (u32 p = 0; p < MIXED_PAGES; p++) {
        if (p == MIXED_TILED_PAGE)
            continue;
        GpuAddress opened = {};
        CHECK(gpu_translate_bound_physical((u64)base + p * PAGE_BYTES, PAGE_BYTES, true, &opened));
    }
    gpu_page_tables_submit(queue);
    u32 marker = 0xA5C3E1F7u;
    ID3D12Resource* upload_marker = make_upload(device, sizeof(marker), &marker);
    CHECK(upload_marker != nullptr);
    gpu_queue_wait(slot,
                   gpu_write(allocator, list, queue, slot, tiled, upload_marker, sizeof(marker)));

    // --- the split, without allocating a tile or copying a page back ---------------------------------
    PageTableUsage before = {};
    gpu_page_tables_usage(&before);
    u32 count = 0;
    bool needs_flush = true; // the caller's business: this test submits before executing either way
    CHECK(gpu_translate_current_runs((u64)base, MIXED_BYTES, runs, MIXED_PAGES, &count, &needs_flush));
    CHECK(count >= 2 && count <= MIXED_PAGES);
    bool split = true;
    u64 covered = 0;
    u32 tiled_runs = 0;
    for (u32 i = 0; i < count && i < MIXED_PAGES; i++) {
        // desktop_address is the desktop buffer's address, not the guest VA: only the shape is checked
        // here, and the byte comparisons below prove the runs cover the extent in order.
        split = split && runs[i].bytes && runs[i].address.buffer &&
                runs[i].address.available >= runs[i].bytes && runs[i].address.permanent;
        if (runs[i].page_table) {
            tiled_runs++;
            split = split && covered == MIXED_TILED_PAGE * PAGE_BYTES && runs[i].bytes == PAGE_BYTES;
        }
        covered += runs[i].bytes;
    }
    CHECK(split);
    CHECK(covered == MIXED_BYTES);
    CHECK(tiled_runs == 1);
    PageTableUsage split_usage = {};
    gpu_page_tables_usage(&split_usage);
    CHECK(split_usage.tiles == before.tiles);        // the window's pages got no tile
    CHECK(split_usage.downloads == before.downloads); // and nothing was copied back

    // Too small an output is refused, and the refusal reports no runs.
    GpuReadRun one = {};
    u32 needed = 0;
    bool one_flush = false;
    CHECK(!gpu_translate_current_runs((u64)base, MIXED_BYTES, &one, 1, &needed, &one_flush));
    CHECK(needed == 0);

    // --- the runs read the extent: window pages are title memory, the tiled page its tile -----------
    // Only the tiled page was written by the GPU, before the split. The composite the runs must read is
    // therefore the CPU's bytes everywhere except the marker in that page.
    memcpy(expected + MIXED_TILED_PAGE * PAGE_BYTES, &marker, sizeof(marker));
    ID3D12Resource* readback = make_readback(device, MIXED_BYTES, 0xCC);
    CHECK(readback != nullptr);
    GpuCopy copies[MIXED_PAGES];
    u64 at = 0;
    for (u32 i = 0; i < count; i++) {
        copies[i] = {readback, at, runs[i].address.buffer, runs[i].address.offset, runs[i].bytes};
        at += runs[i].bytes;
    }
    run_copies(allocator, list, queue, slot, copies, count);
    void* read_back = nullptr;
    CHECK(SUCCEEDED(readback->Map(0, nullptr, &read_back)));
    CHECK(memcmp(read_back, expected, MIXED_BYTES) == 0);
    readback->Unmap(0, nullptr);

    run_mixed_linear(device, queue, slot, allocator, list, base, expected);
    // --- an alias of the same frames: refused until prepared, then the same bytes through its runs ---
    u8* alias = (u8*)mem_reserve_placeholder(4 * PAGE_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(alias != nullptr);
    if (alias) {
        const u64 alias_from = (MIXED_TILED_PAGE - 1) * PAGE_BYTES; // extent page 2 is alias page 0
        u64 alias_frames[4] = {frames[MIXED_TILED_PAGE - 1], frames[MIXED_TILED_PAGE],
                               frames[MIXED_TILED_PAGE + 1], frames[MIXED_TILED_PAGE + 2]};
        CHECK(mem_map_physical(alias, 4, alias_frames));
        GpuReadRun alias_runs[4] = {};
        u32 alias_count = 0;
        bool alias_flush = false;
        // Nothing was translated at the alias yet: the tiled frame's page has no ready entry for this
        // VA, so the provider must refuse instead of serving the tile through an unprepared alias.
        CHECK(!gpu_translate_current_runs((u64)alias, 4 * PAGE_BYTES, alias_runs, 4, &alias_count,
                                          &alias_flush));
        CHECK(alias_count == 0);
        GpuAddress alias_prepared = {};
        bool alias_pt = false;
        CHECK(gpu_translate((u64)alias + PAGE_BYTES, PAGE_BYTES, GPU_READ, &alias_prepared, &alias_pt));
        CHECK(alias_pt);
        CHECK(gpu_translate_current_runs((u64)alias, 4 * PAGE_BYTES, alias_runs, 4, &alias_count,
                                         &alias_flush));
        CHECK(alias_count >= 2 && alias_count <= 4);
        bool alias_split = true;
        u64 alias_covered = 0;
        u32 alias_tiled = 0;
        for (u32 i = 0; i < alias_count && i < 4; i++) {
            alias_split = alias_split && alias_runs[i].bytes && alias_runs[i].address.buffer &&
                          alias_runs[i].address.available >= alias_runs[i].bytes &&
                          alias_runs[i].address.permanent;
            if (alias_runs[i].page_table) {
                alias_tiled++;
                alias_split = alias_split && alias_covered == PAGE_BYTES &&
                              alias_runs[i].bytes == PAGE_BYTES;
            }
            alias_covered += alias_runs[i].bytes;
        }
        CHECK(alias_split);
        CHECK(alias_covered == 4 * PAGE_BYTES);
        CHECK(alias_tiled == 1);
        ID3D12Resource* alias_read = make_readback(device, 4 * PAGE_BYTES, 0x5A);
        CHECK(alias_read != nullptr);
        u64 alias_at = 0;
        GpuCopy alias_copies[4];
        for (u32 i = 0; i < alias_count; i++) {
            alias_copies[i] = {alias_read, alias_at, alias_runs[i].address.buffer,
                               alias_runs[i].address.offset, alias_runs[i].bytes};
            alias_at += alias_runs[i].bytes;
        }
        run_copies(allocator, list, queue, slot, alias_copies, alias_count);
        void* alias_bytes = nullptr;
        CHECK(SUCCEEDED(alias_read->Map(0, nullptr, &alias_bytes)));
        CHECK(memcmp(alias_bytes, expected + alias_from, 4 * PAGE_BYTES) == 0);
        alias_read->Unmap(0, nullptr);
        alias_read->Release();
    }

    // --- what the split avoided: the whole-span translation takes a tile for every window page ------
    // The pre-split path translated the whole extent at once, so one GPU-newer tile materialized a tile
    // for all 127 pages the window served. Measured against the split above, which took none.
    GpuAddress whole = {};
    bool whole_pt = false;
    bool whole_flush = false;
    PageTableUsage before_whole = {};
    gpu_page_tables_usage(&before_whole);
    CHECK(gpu_translate_current((u64)base, MIXED_BYTES, &whole, &whole_pt, true, &whole_flush));
    CHECK(whole_pt);
    PageTableUsage after_whole = {};
    gpu_page_tables_usage(&after_whole);
    const u64 split_extra = split_usage.tiles - before.tiles;
    const u64 whole_extra = after_whole.tiles - before_whole.tiles;
    CHECK(split_extra == 0);
    CHECK(whole_extra == (u64)(MIXED_PAGES - 1) * GPU_TILE_SIZE);
    printf("mixed-runs: tiles taken, split %llu KiB, whole-span %llu KiB\n",
           (unsigned long long)(split_extra >> 10), (unsigned long long)(whole_extra >> 10));

    // With the whole extent routed to page tables there is no window part left to report.
    u32 pure_count = 0;
    bool pure_flush = false;
    CHECK(!gpu_translate_current_runs((u64)base, MIXED_BYTES, runs, MIXED_PAGES, &pure_count,
                                      &pure_flush));
    CHECK(pure_count == 0);

    // --- the tile's bytes survive to the CPU access --------------------------------------------------
    PageTableUsage before_access = {};
    gpu_page_tables_usage(&before_access);
    const u64 tiled_at = MIXED_TILED_PAGE * PAGE_BYTES;
    CHECK(*(volatile u32*)(base + tiled_at) == marker);
    CHECK(((volatile u32*)(base + tiled_at))[1] == ((const u32*)(expected + tiled_at))[1]);
    CHECK(((volatile u32*)(base + tiled_at))[PAGE_BYTES / 4 - 1] ==
          ((const u32*)(expected + tiled_at))[PAGE_BYTES / 4 - 1]);
    PageTableUsage after_access = {};
    gpu_page_tables_usage(&after_access);
    CHECK(after_access.downloads == before_access.downloads + 1);

    readback->Release();
    upload_marker->Release();
    free(expected);
    free(runs);

    run_mixed_untile_gpu(device, queue, slot, allocator, list);
}

// --- window-only read runs (gpu_translate_current_runs) ---------------------------------------------

// An extent held only in already-open physical chunk windows: no page has a tile anywhere, so a texture
// upload can read it run by run instead of translating the whole extent, which would stage the copy
// through a page-table tile per page. The frames are scattered (adjacent pages are not
// adjacent frames), so the runs are discontinuous; the extent's edges are not page-aligned. Reading
// through the runs must return the bytes, no tile may be taken, no window may be opened, and stale,
// unbound or aliased-tile pages must be refused.
#define WINDOW_PAGES 24u
#define WINDOW_EDGE 100u
#define WINDOW_BYTES ((u64)WINDOW_PAGES * PAGE_BYTES)
#define WINDOW_SIZE (WINDOW_BYTES - 2 * WINDOW_EDGE)

static void run_window_only_read_runs(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                      ID3D12CommandAllocator* allocator,
                                      ID3D12GraphicsCommandList* list) {
    MemAddressLimits limits = {};
    mem_gpu_window(&limits.lowest, &limits.highest);
    limits.alignment = MiB(8); // the whole extent inside one 2 GiB page-table segment
    const u32 flags = MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL;
    u8* base = (u8*)mem_reserve_placeholder(WINDOW_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base) {
        printf("window-only-runs: no placeholder\n");
        return;
    }
    u64 frames[WINDOW_PAGES] = {};
    CHECK(mem_physical_alloc(WINDOW_PAGES, frames));
    u64 scattered[WINDOW_PAGES] = {};
    for (u32 i = 0; i < WINDOW_PAGES; i++)
        scattered[i] = frames[(i * 5 + 1) % WINDOW_PAGES];
    CHECK(mem_map_physical(base, WINDOW_PAGES, scattered));

    u8* expected = (u8*)malloc(WINDOW_BYTES);
    CHECK(expected != nullptr);
    if (!expected) {
        printf("window-only-runs: out of memory\n");
        return;
    }
    GpuReadRun runs[WINDOW_PAGES] = {};
    mixed_fill(expected, WINDOW_BYTES, 0xBEEFu);
    // Bind the frames in frame order, so the real pages they get are not in the order the VA pages map
    // them: adjacent pages' windows are then far apart and cannot coalesce into one run.
    for (u32 k = 0; k < WINDOW_PAGES; k++)
        CHECK(mem_physical_ptr(frames[k]) != nullptr);
    memcpy(base, expected, WINDOW_BYTES); // contents, and every mapped page is bound (not pending)

    // The chunk window of every page's frame, open before the provider is asked (it never opens one).
    for (u32 p = 0; p < WINDOW_PAGES; p++) {
        GpuAddress opened = {};
        CHECK(gpu_translate_bound_physical((u64)base + p * PAGE_BYTES, PAGE_BYTES, true, &opened));
    }

    PageTableUsage before = {};
    gpu_page_tables_usage(&before);
    u64 chunks_before = 0, blocks_before = 0, replaced_before = 0;
    gpu_window_usage(&chunks_before, &blocks_before, &replaced_before);
    const u32 chunk_count_before = gpu_window_chunk_count();

    // --- the all-window split: one or more window runs, no tile and no flush ------------------------
    u32 count = 0;
    bool needs_flush = true;
    CHECK(gpu_translate_current_runs((u64)base + WINDOW_EDGE, WINDOW_SIZE, runs, WINDOW_PAGES, &count,
                                     &needs_flush, true));
    CHECK(count >= 2 && count <= WINDOW_PAGES);
    CHECK(!needs_flush);
    bool split = true;
    u64 covered = 0;
    u32 window_runs = 0;
    for (u32 i = 0; i < count && i < WINDOW_PAGES; i++) {
        split = split && runs[i].bytes && runs[i].address.buffer &&
                runs[i].address.available >= runs[i].bytes && runs[i].address.permanent;
        if (!runs[i].page_table)
            window_runs++;
        covered += runs[i].bytes;
    }
    CHECK(split);
    CHECK(covered == WINDOW_SIZE);
    CHECK(window_runs == count);
    PageTableUsage split_usage = {};
    gpu_page_tables_usage(&split_usage);
    CHECK(split_usage.tiles == before.tiles);
    CHECK(split_usage.downloads == before.downloads);
    u64 chunks_after = 0, blocks_after = 0, replaced_after = 0;
    gpu_window_usage(&chunks_after, &blocks_after, &replaced_after);
    CHECK(chunks_after == chunks_before);
    CHECK(blocks_after == blocks_before);
    CHECK(replaced_after == replaced_before);
    CHECK(gpu_window_chunk_count() == chunk_count_before);

    // Too small an output is refused, and the refusal reports no runs and no flush.
    GpuReadRun one = {};
    u32 needed = 0;
    bool one_flush = true;
    CHECK(!gpu_translate_current_runs((u64)base + WINDOW_EDGE, WINDOW_SIZE, &one, 1, &needed, &one_flush,
                                      true));
    CHECK(needed == 0);
    CHECK(!one_flush);

    // --- the runs read the extent: the bytes, including the non-page-aligned edges -------------------
    ID3D12Resource* readback = make_readback(device, WINDOW_SIZE, 0xCC);
    CHECK(readback != nullptr);
    GpuCopy copies[WINDOW_PAGES];
    u64 at = 0;
    for (u32 i = 0; i < count; i++) {
        copies[i] = {readback, at, runs[i].address.buffer, runs[i].address.offset, runs[i].bytes};
        at += runs[i].bytes;
    }
    run_copies(allocator, list, queue, slot, copies, count);
    void* read_back = nullptr;
    CHECK(SUCCEEDED(readback->Map(0, nullptr, &read_back)));
    CHECK(memcmp(read_back, expected + WINDOW_EDGE, WINDOW_SIZE) == 0);
    readback->Unmap(0, nullptr);
    readback->Release();
    printf("window-only-runs: %llu bytes in %u runs, tiles +%llu B, downloads +%llu\n",
           (unsigned long long)covered, count,
           (unsigned long long)(split_usage.tiles - before.tiles),
           (unsigned long long)(split_usage.downloads - before.downloads));

    // --- an alias of one of the frames holds a tile: refused, as the tile may be newer --------------
    u8* alias = (u8*)mem_reserve_placeholder(PAGE_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(alias != nullptr);
    if (alias) {
        u64 alias_frame[1] = {scattered[0]};
        CHECK(mem_map_physical(alias, 1, alias_frame));
        GpuAddress alias_address = {};
        bool alias_pt = false;
        CHECK(gpu_translate((u64)alias, PAGE_BYTES, GPU_WRITE, &alias_address, &alias_pt));
        CHECK(alias_pt);
        u32 alias_count = 0;
        bool alias_flush = true;
        CHECK(!gpu_translate_current_runs((u64)base + WINDOW_EDGE, WINDOW_SIZE, runs, WINDOW_PAGES,
                                          &alias_count, &alias_flush, true));
        CHECK(alias_count == 0);
        CHECK(!alias_flush);
    }

    // --- a stale entry: a page translated then remapped is refused, even with the new frame bound ----
    u8* stale_base = (u8*)mem_reserve_placeholder(2 * PAGE_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(stale_base != nullptr);
    if (stale_base) {
        u64 stale_frames[2] = {};
        CHECK(mem_physical_alloc(2, stale_frames));
        CHECK(mem_map_physical(stale_base, 2, stale_frames));
        memcpy(stale_base, expected, 2 * PAGE_BYTES);
        GpuAddress stale_address = {};
        bool stale_pt = false;
        CHECK(gpu_translate((u64)stale_base, PAGE_BYTES, GPU_WRITE, &stale_address, &stale_pt));
        CHECK(stale_pt);
        u64 remapped[1] = {};
        CHECK(mem_physical_alloc(1, remapped));
        CHECK(mem_map_physical(stale_base, 1, remapped)); // the translated page becomes stale
        memcpy(stale_base, expected, PAGE_BYTES);         // and its new frame is bound
        GpuAddress opened = {};
        CHECK(gpu_translate_bound_physical((u64)stale_base + PAGE_BYTES, PAGE_BYTES, true, &opened));
        u32 stale_count = 0;
        bool stale_flush = true;
        CHECK(!gpu_translate_current_runs((u64)stale_base, 2 * PAGE_BYTES, runs, WINDOW_PAGES,
                                          &stale_count, &stale_flush, true));
        CHECK(stale_count == 0);
        CHECK(!stale_flush);
    }

    // --- an unbound frame: its page is pending, so the window would read zeros: refused --------------
    u8* unbound = (u8*)mem_reserve_placeholder(2 * PAGE_BYTES, limits, flags, PAGE_READWRITE, 0);
    CHECK(unbound != nullptr);
    if (unbound) {
        u64 unbound_frames[2] = {};
        CHECK(mem_physical_alloc(2, unbound_frames));
        CHECK(mem_map_physical(unbound, 2, unbound_frames));
        u32 unbound_count = 0;
        bool unbound_flush = true;
        CHECK(!gpu_translate_current_runs((u64)unbound, 2 * PAGE_BYTES, runs, WINDOW_PAGES,
                                          &unbound_count, &unbound_flush, true));
        CHECK(unbound_count == 0);
        CHECK(!unbound_flush);
    }

    free(expected);
}

// --- partial reach (gpu/page_tables.cpp, Reach) ----------------------------------------------------------

#define PART 4096u

// A page of its own (one frame, mapped once), its bytes set to a pattern the CPU wrote.
static u8* reach_page(u32 seed) {
    MemAddressLimits limits = {};
    mem_gpu_window(&limits.lowest, &limits.highest);
    u8* page = (u8*)mem_reserve_placeholder(PAGE_BYTES, limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS,
                                            PAGE_READWRITE, 0);
    CHECK(page != nullptr);
    if (!page)
        return nullptr;
    u64 frame = 0;
    CHECK(mem_physical_alloc(1, &frame));
    CHECK(mem_map_physical(page, 1, &frame));
    for (u32 i = 0; i < PAGE_BYTES / 4; i++)
        ((u32*)page)[i] = i * 0x9E3779B1u + seed;
    return page;
}

// What the tile of the page at `page` holds now, all of it (the test reads the segment past any view):
// after the page tables' work submitted until now (the queue waits for it).
static void read_tile(ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list,
                      ID3D12CommandQueue* queue, u32 slot, ID3D12Resource* readback, const GpuAddress& a,
                      u64 page_offset) {
    gpu_page_tables_submit(queue);
    CHECK(SUCCEEDED(allocator->Reset()));
    CHECK(SUCCEEDED(list->Reset(allocator, nullptr)));
    list->CopyBufferRegion(readback, 0, a.buffer, page_offset, PAGE_BYTES);
    CHECK(SUCCEEDED(list->Close()));
    ID3D12CommandList* lists[] = {list};
    u64 number = gpu_queue_execute(queue, slot, 1, lists);
    gpu_queue_wait(slot, number);
}

static bool tile_part_is(ID3D12Resource* readback, u32 part, const u8* want) {
    void* mapped = nullptr;
    if (FAILED(readback->Map(0, nullptr, &mapped)) || !mapped)
        return false;
    bool same = memcmp((const u8*)mapped + (u64)part * PART, want, PART) == 0;
    readback->Unmap(0, nullptr);
    return same;
}

static u32 tile_dword(ID3D12Resource* readback, u64 offset) {
    void* mapped = nullptr;
    if (FAILED(readback->Map(0, nullptr, &mapped)) || !mapped)
        return 0;
    u32 v = *(const u32*)((const u8*)mapped + offset);
    readback->Unmap(0, nullptr);
    return v;
}

static u64 watch_faults() {
    PageTableUsage usage = {};
    gpu_page_tables_usage(&usage);
    return usage.watch_faults;
}

// Copies `bytes` of `value` repeated into the tile at byte `offset` of the page at `page_offset`, as GPU
// work that may write the page (the production admission and final preparation, see gpu_write).
static u64 gpu_fill(ID3D12Device* device, ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list,
                    ID3D12CommandQueue* queue, u32 slot, const GpuAddress& a, u64 page_offset, u64 offset,
                    u32 value, u64 bytes) {
    static u32 words[PART / 4];
    for (u32 i = 0; i < PART / 4; i++)
        words[i] = value;
    ID3D12Resource* upload = make_upload(device, bytes, words);
    CHECK(upload != nullptr);
    if (!upload)
        return 0;
    GpuAddress at = a;
    at.offset = page_offset + offset;
    u64 number = gpu_write(allocator, list, queue, slot, at, upload, bytes);
    gpu_queue_wait(slot, number);
    upload->Release();
    return number;
}

// A bounded write's copyback uses only initialized reach. A new read view can join the reach before
// the handoff, but its pending fill still comes from title memory, not from stale tile bytes.
static void run_partial_zero_copyback(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                      ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list,
                                      u32 part, bool sparse) {
    MemAddressLimits limits = {};
    mem_gpu_window(&limits.lowest, &limits.highest);
    u8* page = (u8*)mem_reserve_placeholder(PAGE_BYTES, limits,
                                            MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL,
                                            PAGE_READWRITE, 0);
    CHECK(page != nullptr);
    if (!page)
        return;
    u64 frame = 0;
    bool allocated = mem_physical_alloc(1, &frame);
    CHECK(allocated);
    bool mapped = allocated && mem_map_physical(page, 1, &frame);
    CHECK(mapped);
    ID3D12Resource* readback = mapped ? make_readback(device, PAGE_BYTES, 0xCD) : nullptr;
    CHECK(!mapped || readback);
    if (readback) {
        memset(page, 0, PAGE_BYTES);
        u32 offset = part * PART;
        *(u32*)(page + offset) = 0x11223344u;
        *(u32*)(page + offset + PART - 4) = 0x55667788u;
        *(u32*)(page + 6 * PART + 16) = 0xCAFEBABEu;
        GpuAddress w = {};
        bool pt = false;
        CHECK(gpu_translate((u64)page + offset, PART, GPU_WRITE, &w, &pt, false, false, false, nullptr,
                            false, true) && pt);
        if (pt) {
            u64 page_offset = w.offset - offset;
            if (sparse) {
                // Reach both ends, but not the poisoned part between them.
                GpuAddress last = {};
                CHECK(gpu_translate((u64)page + PAGE_BYTES - 4, 4, GPU_READ, &last, &pt, false, false,
                                    false, nullptr, false, true) && pt);
            }
            gpu_fill(device, allocator, list, queue, slot, w, page_offset, offset, 0, PART);
            // Reproduce residue from a previous use of the tile outside this unit's current reach.
            gpu_fill(device, allocator, list, queue, slot, w, page_offset, 6 * PART, 0xA5A5A5A5u, PART);
            GpuAddress r = {};
            CHECK(gpu_translate((u64)page + 6 * PART, PART, GPU_READ, &r, &pt, false, false, false, nullptr,
                                false, true) && pt);

            PageTableUsage before = {}, after = {};
            gpu_page_tables_usage(&before);
            CHECK(*(volatile u32*)(page + offset + PART - 4) == 0);
            CHECK(*(volatile u32*)(page + offset) == 0);
            gpu_page_tables_usage(&after);
            CHECK(after.snapshot_zero == before.snapshot_zero + 1);
            CHECK(after.snapshot_backing == before.snapshot_backing);
            CHECK(*(u32*)(page + 6 * PART + 16) == 0xCAFEBABEu);
            CHECK(*(u32*)(page + 6 * PART) == 0);

            read_tile(allocator, list, queue, slot, readback, w, page_offset);
            CHECK(tile_part_is(readback, 6, page + 6 * PART)); // unchanged zero dwords go up too
        }
        readback->Release();
    }
    CHECK(mem_release(page));
    if (allocated)
        mem_physical_free(1, &frame);
}

// A tile is kept current, and watched, only for the 4 KiB parts bounded views reach: CPU writes elsewhere
// in the page cost nothing, parts a view adds go up, an unbounded access makes the whole page current (and
// the address directory may publish it then), and a GPU-written part copies back alone. With eager units
// available, the same holds for an eager unit, and a part that joins its reach is filled from title memory
// whatever its tile and snapshot held there.
static void run_partial_reach(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                              ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    ID3D12Resource* readback = make_readback(device, PAGE_BYTES, 0xCD);
    CHECK(readback != nullptr);
    u8* page = reach_page(0x1234567u);
    if (!readback || !page)
        return;

    // A bounded read view over 256 bytes of part 1.
    GpuAddress r = {};
    bool pt = false;
    CHECK(gpu_translate((u64)page + PART + 0x100, 256, GPU_READ, &r, &pt, false, false, false, nullptr, false,
                        true));
    CHECK(pt);
    if (!pt)
        return;
    const u64 page_offset = r.offset - PART - 0x100;
    CHECK(pt_entry_mapped(gpu_page_tables_test_entry((u64)page)));
    CHECK((gpu_page_tables_test_entry((u64)page) & PT_ENTRY_PARTIAL_READ) != 0);
    CHECK(!pt_entry_publishable(gpu_page_tables_test_entry((u64)page)));
    read_tile(allocator, list, queue, slot, readback, r, page_offset);
    CHECK(tile_part_is(readback, 1, page + PART));

    // CPU writes outside the reach end no watch and don't go up.
    u64 faults = watch_faults();
    *(volatile u32*)(page + 3 * PART + 8) = 0xA1B2C3D4u;
    *(volatile u32*)(page + 5 * PART + 8) = 0x0BADF00Du;
    read_tile(allocator, list, queue, slot, readback, r, page_offset);
    CHECK(watch_faults() == faults);
    CHECK(tile_dword(readback, 3 * PART + 8) != 0xA1B2C3D4u);

    // A CPU write inside it ends the watch and reaches the GPU.
    *(volatile u32*)(page + PART + 0x104) = 0x600DCAFEu;
    read_tile(allocator, list, queue, slot, readback, r, page_offset);
    CHECK(watch_faults() == faults + 1);
    CHECK(tile_part_is(readback, 1, page + PART));
    CHECK(tile_dword(readback, PART + 0x104) == 0x600DCAFEu);

    // A second bounded view over part 5 adds it: it goes up (with what the CPU wrote there unwatched),
    // and from then on it is watched too. Part 3 stays out.
    GpuAddress r5 = {};
    CHECK(gpu_translate((u64)page + 5 * PART, 64, GPU_READ, &r5, &pt, false, false, false, nullptr, false,
                        true));
    read_tile(allocator, list, queue, slot, readback, r, page_offset);
    CHECK(tile_part_is(readback, 5, page + 5 * PART));
    CHECK(tile_dword(readback, 5 * PART + 8) == 0x0BADF00Du);
    CHECK(tile_dword(readback, 3 * PART + 8) != 0xA1B2C3D4u);
    faults = watch_faults();
    *(volatile u32*)(page + 5 * PART + 12) = 0x5EED5EEDu;
    read_tile(allocator, list, queue, slot, readback, r, page_offset);
    CHECK(watch_faults() == faults + 1);
    CHECK(tile_dword(readback, 5 * PART + 12) == 0x5EED5EEDu);

    // An unbounded access reaches the whole page: all of it goes up, and the directory may publish it.
    GpuAddress whole = {};
    CHECK(gpu_translate((u64)page, PAGE_BYTES, GPU_READ, &whole, &pt));
    CHECK(pt && whole.buffer == r.buffer);
    read_tile(allocator, list, queue, slot, readback, r, page_offset);
    CHECK(readback_equals(readback, page, PAGE_BYTES));
    CHECK((gpu_page_tables_test_entry((u64)page) & PT_ENTRY_PARTIAL_READ) == 0);
    CHECK(pt_entry_publishable(gpu_page_tables_test_entry((u64)page)));

    // A GPU-written page with a bounded write view over part 2 only: part 2 alone is taken and copied
    // back. The tile holds other bytes in part 6 (outside the reach): title memory there stays the CPU's.
    u8* wpage = reach_page(0x7654321u);
    if (!wpage)
        return;
    static u8 cpu_copy[PAGE_BYTES];
    memcpy(cpu_copy, wpage, PAGE_BYTES);
    GpuAddress w = {};
    {
        PtTrackedWrites tracked; // as a descriptor's write view: eager units can follow it
        CHECK(gpu_translate((u64)wpage + 2 * PART, PART, GPU_WRITE, &w, &pt, false, false, false, nullptr,
                            false, true));
    }
    CHECK(pt);
    const u64 wpage_offset = w.offset - 2 * PART;
    CHECK((gpu_page_tables_test_entry((u64)wpage) & (PT_ENTRY_PARTIAL_READ | PT_ENTRY_PARTIAL_WRITE)) ==
          (PT_ENTRY_PARTIAL_READ | PT_ENTRY_PARTIAL_WRITE));
    gpu_page_tables_submit(queue); // uploaded and taken
    gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 2 * PART, 0xDEADBEEFu, PART);
    gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 6 * PART, 0x55555555u, PART);
    // Part 11's tile and title memory agree on what the copy back's snapshot will hold there.
    memset(wpage + 11 * PART, 0x4B, PART);
    memcpy(cpu_copy + 11 * PART, wpage + 11 * PART, PART);
    gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 11 * PART, 0x4B4B4B4Bu, PART);
    CHECK(*(volatile u32*)(wpage + 2 * PART) == 0xDEADBEEFu); // copied back
    CHECK(*(volatile u32*)(wpage + 2 * PART + PART - 4) == 0xDEADBEEFu);
    CHECK(memcmp(wpage, cpu_copy, 2 * PART) == 0);
    CHECK(memcmp(wpage + 3 * PART, cpu_copy + 3 * PART, PAGE_BYTES - 3 * PART) == 0);

    // The tile changes in part 11 (outside the reach), then a view adds part 11: it goes up whole from title
    // memory, not as the dwords title memory changed against the snapshot (none did).
    gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 11 * PART, 0x88888888u, PART);
    GpuAddress r11 = {};
    CHECK(gpu_translate((u64)wpage + 11 * PART, 64, GPU_READ, &r11, &pt, false, false, false, nullptr, false,
                        true));
    read_tile(allocator, list, queue, slot, readback, w, wpage_offset);
    CHECK(tile_part_is(readback, 11, wpage + 11 * PART));
    CHECK(*(volatile u32*)(wpage + 11 * PART) == 0x4B4B4B4Bu);

    // Part 9's tile and title memory agree on bytes the page tables' snapshot of the tile will hold too
    // (copied back below): a sync of part 9 would take the tile's side wherever the tile changes later.
    memset(wpage + 9 * PART, 0x3C, PART);
    memcpy(cpu_copy + 9 * PART, wpage + 9 * PART, PART);
    gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 9 * PART, 0x3C3C3C3Cu, PART);

    // Three more copy backs make it eager (with eager units available), its reach still parts 2 and 11.
    if (!gpu_eager_available()) {
        printf("on_taken: partial reach of eager units not covered (no eager units)\n");
        readback->Release();
        return;
    }
    // Verify pure eager-mark range coalescing and narrowed flush pre-sync masks.
    {
        EagerMarkRange ranges[4] = {};
        u32 n = 0;
        CHECK(gpu_eager_coalesce_mark(ranges, &n, 4, 0x1000, 0x100) && n == 1);
        CHECK(gpu_eager_coalesce_mark(ranges, &n, 4, 0x1100, 0x100) && n == 1 && ranges[0].address == 0x1000 &&
              ranges[0].bytes == 0x200); // adjacent
        CHECK(gpu_eager_coalesce_mark(ranges, &n, 4, 0x1080, 0x200) && n == 1 && ranges[0].address == 0x1000 &&
              ranges[0].bytes == 0x280); // overlap extend
        CHECK(gpu_eager_coalesce_mark(ranges, &n, 4, 0x1400, 0x100) && n == 2);
        CHECK(gpu_eager_coalesce_mark(ranges, &n, 4, 0x1280, 0x180) && n == 1 && ranges[0].address == 0x1000 &&
              ranges[0].bytes == 0x500); // bridge 2->1
        CHECK(gpu_eager_coalesce_mark(ranges, &n, 4, 0x2000, 0x100) && n == 2);
        CHECK(gpu_eager_coalesce_mark(ranges, &n, 4, 0x3000, 0x100) && n == 3);
        CHECK(gpu_eager_coalesce_mark(ranges, &n, 4, 0x4000, 0x100) && n == 4);
        CHECK(!gpu_eager_coalesce_mark(ranges, &n, 4, 0x5000, 0x100) && n == 4); // full
        CHECK(!gpu_eager_coalesce_mark(ranges, &n, 4, UINT64_MAX - 8, 16));       // overflow
        CHECK(!gpu_eager_coalesce_mark(ranges, &n, 4, 0x5000, GPU_EAGER_MARK_MAX_BYTES + 1));
        D3D12_BARRIER_SYNC d_sync = gpu_eager_flush_pre_sync(D3D12_COMMAND_LIST_TYPE_DIRECT);
        CHECK((d_sync & (D3D12_BARRIER_SYNC_RENDER_TARGET | D3D12_BARRIER_SYNC_DEPTH_STENCIL |
                         D3D12_BARRIER_SYNC_RESOLVE)) == 0);
        CHECK((d_sync & (D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY |
                         D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW)) ==
              (D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY |
               D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW));
        D3D12_BARRIER_SYNC c_sync = gpu_eager_flush_pre_sync(D3D12_COMMAND_LIST_TYPE_COMPUTE);
        CHECK((c_sync & (D3D12_BARRIER_SYNC_VERTEX_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING |
                         D3D12_BARRIER_SYNC_RENDER_TARGET | D3D12_BARRIER_SYNC_DEPTH_STENCIL |
                         D3D12_BARRIER_SYNC_RESOLVE | D3D12_BARRIER_SYNC_ALL_SHADING)) == 0);
        CHECK((c_sync & (D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY |
                         D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW)) ==
              (D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY |
               D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW));
    }
    // Record before promotion. Replaying this list must find the current slot, not the set of slots
    // live at recording time. The marked pair straddles a bitmap word; its neighbours stay untouched.
    Recorder replay = {};
    ID3D12GraphicsCommandList7* flush = nullptr;
    if (!make_recorder(device, &replay) || FAILED(replay.list->QueryInterface(IID_PPV_ARGS(&flush))))
        FATAL("cannot record eager replay");
    CHECK(SUCCEEDED(flush->Reset(replay.allocator, nullptr)));
    // Unaligned endpoints include their dwords, with a complete bitmap word between them.
    const EagerMarkRange batch[2] = {
        {(u64)wpage + 2 * PART + 124, 8},
        {(u64)wpage + 2 * PART + 255, 130},
    };
    CHECK(gpu_eager_record_mark_batch(flush, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST, batch,
                                      2));
    CHECK(gpu_eager_record_flush(flush, D3D12_COMMAND_LIST_TYPE_DIRECT));
    CHECK(SUCCEEDED(flush->Close()));
    flush->Release();

    EagerStats stats = {};
    gpu_eager_stats(&stats);
    for (u32 round = 0; round < 3; round++) {
        gpu_page_tables_submit(queue); // taken again
        gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 2 * PART, 0xC0DE0000u + round, 64);
        CHECK(*(volatile u32*)(wpage + 2 * PART) == 0xC0DE0000u + round);
    }
    gpu_eager_stats(&stats);
    CHECK(stats.added == 1 && stats.live == 1);
    if (stats.live != 1) {
        free_recorder(&replay);
        readback->Release();
        return;
    }
    CHECK(memcmp(wpage + 3 * PART, cpu_copy + 3 * PART, PAGE_BYTES - 3 * PART) == 0);
    CHECK((gpu_page_tables_test_entry((u64)wpage) & PT_ENTRY_PARTIAL_READ) != 0);
    // Watched over its reach only: a CPU write elsewhere ends no watch; one in part 2 reaches the tile.
    read_tile(allocator, list, queue, slot, readback, w, wpage_offset);
    faults = watch_faults();
    *(volatile u32*)(wpage + 9 * PART + 16) = 0x99999999u;
    read_tile(allocator, list, queue, slot, readback, w, wpage_offset);
    CHECK(watch_faults() == faults);
    *(volatile u32*)(wpage + 2 * PART + 32) = 0x22222222u;
    read_tile(allocator, list, queue, slot, readback, w, wpage_offset);
    CHECK(watch_faults() == faults + 1);
    CHECK(tile_dword(readback, 2 * PART + 32) == 0x22222222u);

    volatile u32* pair = (volatile u32*)(wpage + 2 * PART + 124);
    u32 before = pair[-1], after = pair[2];
    volatile u32* span = (volatile u32*)(wpage + 2 * PART + 252);
    u32 left = span[-1], right = span[34];
    const u32 values[] = {0xABCD1234u, 0x1234ABCDu};
    for (u32 value : values) {
        gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 2 * PART + 120, value, 16);
        gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 2 * PART + 248, value, 144);
        ID3D12CommandList* lists[] = {replay.list};
        gpu_queue_wait(slot, gpu_queue_execute(queue, slot, 1, lists));
        CHECK(pair[0] == value && pair[1] == value);
        CHECK(pair[-1] == before && pair[2] == after);
        for (u32 i = 0; i < 34; i++)
            CHECK(span[i] == value);
        CHECK(span[-1] == left && span[34] == right);
    }
    free_recorder(&replay);
    // Also validate COMPUTE list narrowed pre-sync barrier and flush through D3D12.
    {
        ID3D12CommandAllocator* c_alloc = nullptr;
        ID3D12GraphicsCommandList7* c_list = nullptr;
        ID3D12CommandQueue* c_queue = nullptr;
        D3D12_COMMAND_QUEUE_DESC cqd = {D3D12_COMMAND_LIST_TYPE_COMPUTE};
        CHECK(SUCCEEDED(device->CreateCommandQueue(&cqd, IID_PPV_ARGS(&c_queue))));
        CHECK(SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&c_alloc))));
        CHECK(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, c_alloc, nullptr,
                                                  IID_PPV_ARGS(&c_list))));
        const EagerMarkRange c_range = {(u64)wpage + 2 * PART + 124, 8};
        CHECK(gpu_eager_record_mark_batch(c_list, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                                          &c_range, 1));
        CHECK(gpu_eager_record_flush(c_list, D3D12_COMMAND_LIST_TYPE_COMPUTE));
        CHECK(SUCCEEDED(c_list->Close()));
        ID3D12Fence* c_fence = nullptr;
        CHECK(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&c_fence))));
        HANDLE c_ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 2 * PART + 120, 0xCAFEBABEu, 16);
        ID3D12CommandList* c_lists[] = {c_list};
        c_queue->ExecuteCommandLists(1, c_lists);
        CHECK(SUCCEEDED(c_queue->Signal(c_fence, 1)));
        if (c_fence->GetCompletedValue() < 1) {
            CHECK(SUCCEEDED(c_fence->SetEventOnCompletion(1, c_ev)));
            WaitForSingleObject(c_ev, 5000);
        }
        CHECK(pair[0] == 0xCAFEBABEu && pair[1] == 0xCAFEBABEu);
        CloseHandle(c_ev);
        c_fence->Release();
        c_list->Release();
        c_alloc->Release();
        c_queue->Release();
    }

    // Part 9's tile now holds bytes title memory and the snapshot don't (as a tile may outside its reach). A
    // view adds part 9: it is filled from title memory, which keeps what the CPU wrote there.
    gpu_fill(device, allocator, list, queue, slot, w, wpage_offset, 9 * PART, 0x77777777u, PART);
    GpuAddress r9 = {};
    CHECK(gpu_translate((u64)wpage + 9 * PART, 256, GPU_READ, &r9, &pt, false, false, false, nullptr, false,
                        true));
    read_tile(allocator, list, queue, slot, readback, w, wpage_offset);
    CHECK(*(volatile u32*)(wpage + 9 * PART + 16) == 0x99999999u);
    CHECK(*(volatile u32*)(wpage + 9 * PART) == 0x3C3C3C3Cu);
    CHECK(tile_part_is(readback, 9, wpage + 9 * PART));
    // Title memory outside the reach never took the tile's bytes.
    CHECK(memcmp(wpage + 10 * PART, cpu_copy + 10 * PART, PAGE_BYTES - 10 * PART) == 0);
    CHECK(memcmp(wpage + 3 * PART, cpu_copy + 3 * PART, 6 * PART) == 0);
    CHECK(*(volatile u32*)(wpage + 9 * PART + PART - 4) == 0x3C3C3C3Cu);
    readback->Release();
}

// The dword reach_page(seed) put at byte `offset`.
static u32 reach_pattern(u32 seed, u64 offset) {
    return (u32)(offset / 4) * 0x9E3779B1u + seed;
}

static u64 unreported_writes() {
    PageTableUsage usage = {};
    gpu_page_tables_usage(&usage);
    return usage.unreported_writes;
}

static u64 downloads() {
    PageTableUsage usage = {};
    gpu_page_tables_usage(&usage);
    return usage.downloads;
}

// A page the page tables take from the CPU is watched over its reach too, a watch per run: CPU writes
// outside the reach cost nothing, one to an untaken part inside it goes up, a taken part given back is
// watched again at once, and a run whose watch a write ended before its report arrived is caught at the
// next take.
static void run_partial_reach_taken(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                    ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    ID3D12Resource* readback = make_readback(device, PAGE_BYTES, 0xCD);
    CHECK(readback != nullptr);
    u8* page = reach_page(0x2468ACEu);
    if (!readback || !page)
        return;
    // A bounded write view over part 2 and a bounded read view over part 4: part 2 is taken, both watched.
    GpuAddress w = {}, r = {};
    bool pt = false;
    {
        PtTrackedWrites tracked;
        CHECK(gpu_translate((u64)page + 2 * PART, PART, GPU_WRITE, &w, &pt, false, false, false, nullptr,
                            false, true));
    }
    CHECK(pt);
    CHECK(gpu_translate((u64)page + 4 * PART + 0x40, 64, GPU_READ, &r, &pt, false, false, false, nullptr,
                        false, true));
    CHECK(pt);
    if (!pt)
        return;
    const u64 page_offset = w.offset - 2 * PART;
    read_tile(allocator, list, queue, slot, readback, w, page_offset); // uploaded and taken
    // (Taken title memory isn't read to compare: that would copy the page back.)
    CHECK(tile_dword(readback, 2 * PART + 16) == reach_pattern(0x2468ACEu, 2 * PART + 16));
    CHECK(tile_part_is(readback, 4, page + 4 * PART));

    // Outside the reach: no watch ends, nothing is copied back.
    u64 faults = watch_faults();
    u64 copied = downloads();
    *(volatile u32*)(page + 7 * PART + 4) = 0x7777AAAAu;
    *(volatile u32*)(page + 15 * PART + 4) = 0xF0F0F0F0u;
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    CHECK(watch_faults() == faults);
    CHECK(downloads() == copied);
    CHECK(tile_dword(readback, 7 * PART + 4) != 0x7777AAAAu);

    // An untaken part inside the reach: its watch ends, and the write goes up; the taken part stays taken.
    *(volatile u32*)(page + 4 * PART + 0x44) = 0x44440001u;
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    CHECK(watch_faults() == faults + 1);
    CHECK(downloads() == copied);
    CHECK(tile_dword(readback, 4 * PART + 0x44) == 0x44440001u);
    CHECK(tile_part_is(readback, 4, page + 4 * PART));

    // GPU work writes part 2; the CPU reads it back. Given back, part 2 is watched: a CPU write there
    // ends its watch and goes up, and the part is taken again.
    gpu_fill(device, allocator, list, queue, slot, w, page_offset, 2 * PART, 0xB0B0B0B0u, PART);
    CHECK(*(volatile u32*)(page + 2 * PART + 8) == 0xB0B0B0B0u);
    CHECK(downloads() == copied + 1);
    faults = watch_faults();
    *(volatile u32*)(page + 2 * PART + 8) = 0x22220002u;
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    CHECK(watch_faults() == faults + 1);
    CHECK(tile_dword(readback, 2 * PART + 8) == 0x22220002u);
    CHECK(tile_dword(readback, 2 * PART + 12) == 0xB0B0B0B0u);

    // Copied back again (part 2 untaken until the next submission), then a write ends part 4's watch
    // before its report could arrive: the next take finds the watch gone and sends part 4 up all the same.
    gpu_fill(device, allocator, list, queue, slot, w, page_offset, 2 * PART, 0xC1C1C1C1u, 64);
    CHECK(*(volatile u32*)(page + 2 * PART) == 0xC1C1C1C1u);
    faults = watch_faults();
    u64 unreported = unreported_writes();
    gpu_page_tables_test_end_watch((u64)page + 4 * PART, PART);
    *(volatile u32*)(page + 4 * PART + 0x48) = 0x44440003u;
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    CHECK(unreported_writes() == unreported + 1);
    CHECK(watch_faults() == faults);
    CHECK(tile_dword(readback, 4 * PART + 0x48) == 0x44440003u);
    CHECK(tile_part_is(readback, 4, page + 4 * PART));
    CHECK(tile_dword(readback, 2 * PART) == 0xC1C1C1C1u);
    // Armed again by that take: the next write to part 4 is reported.
    *(volatile u32*)(page + 4 * PART + 0x4C) = 0x44440004u;
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    CHECK(watch_faults() == faults + 1);
    CHECK(tile_dword(readback, 4 * PART + 0x4C) == 0x44440004u);
    // Title memory outside the reach kept what the CPU wrote there.
    CHECK(*(volatile u32*)(page + 7 * PART + 4) == 0x7777AAAAu);
    CHECK(*(volatile u32*)(page + 15 * PART + 4) == 0xF0F0F0F0u);
    readback->Release();
}

// Command-list work translates small exact ranges (immediate writes, query results, indirect counts) as
// bounded: a page reached so at several offsets stays partial, each offset's part current when it is used,
// and caches of whole pages refuse it until an unbounded access widens it.
static void run_bounded_list_translations(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                          ID3D12CommandAllocator* allocator,
                                          ID3D12GraphicsCommandList* list) {
    ID3D12Resource* readback = make_readback(device, PAGE_BYTES, 0xCD);
    CHECK(readback != nullptr);
    u8* page = reach_page(0x13579BDu);
    if (!readback || !page)
        return;
    static const u32 parts[] = {0, 3, 8, 13, 3, 0};
    static const u64 sizes[] = {8, 16, 8, 16, 8, 16};
    GpuAddress a = {};
    u64 page_offset = 0;
    for (u32 i = 0; i < ARRAY_COUNT(parts); i++) {
        u64 at = (u64)parts[i] * PART + 0x80 + i * 0x10;
        u32 value = 0x51000000u + i;
        *(volatile u32*)(page + at) = value; // before (or since) the part joined the reach
        bool pt = false;
        CHECK(gpu_translate((u64)page + at, sizes[i], GPU_READ, &a, &pt, false, false, false, nullptr, false,
                            true));
        CHECK(pt);
        if (!pt)
            break;
        page_offset = a.offset - at;
        CHECK((gpu_page_tables_test_entry((u64)page) & PT_ENTRY_PARTIAL_READ) != 0);
        CHECK(!gpu_page_tables_kept_whole((u64)page, PAGE_BYTES));
        read_tile(allocator, list, queue, slot, readback, a, page_offset);
        CHECK(tile_dword(readback, at) == value);
        CHECK(tile_part_is(readback, parts[i], page + (u64)parts[i] * PART));
    }
    // Parts no translation named stay out.
    u64 faults = watch_faults();
    *(volatile u32*)(page + 6 * PART) = 0x66666666u;
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(watch_faults() == faults);
    // An 8-byte write (an immediate value) to part 10 is bounded too: it joins the reach and the write mask.
    GpuAddress wv = {};
    bool pt = false;
    CHECK(gpu_translate((u64)page + 10 * PART + 8, 8, GPU_WRITE, &wv, &pt, false, false, false, nullptr,
                        false, true));
    CHECK(pt);
    u32 entry = gpu_page_tables_test_entry((u64)page);
    CHECK((entry & (PT_ENTRY_PARTIAL_READ | PT_ENTRY_PARTIAL_WRITE | PT_ENTRY_WRITABLE)) ==
          (PT_ENTRY_PARTIAL_READ | PT_ENTRY_PARTIAL_WRITE | PT_ENTRY_WRITABLE));
    read_tile(allocator, list, queue, slot, readback, a, page_offset); // part 10 up, then taken
    CHECK(tile_dword(readback, 10 * PART + 32) == reach_pattern(0x13579BDu, 10 * PART + 32));
    gpu_fill(device, allocator, list, queue, slot, wv, page_offset, 10 * PART + 8, 0xABCD0010u, 8);
    CHECK(*(volatile u32*)(page + 10 * PART + 8) == 0xABCD0010u); // copied back
    CHECK(*(volatile u32*)(page + 6 * PART) == 0x66666666u);      // outside the reach: the CPU's
    // Unbounded, the page is whole: everything goes up, and whole-page caches may hold it.
    GpuAddress whole = {};
    CHECK(gpu_translate((u64)page, PAGE_BYTES, GPU_READ, &whole, &pt));
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(gpu_page_tables_kept_whole((u64)page, PAGE_BYTES));
    CHECK(tile_dword(readback, 6 * PART) == 0x66666666u);
    CHECK(tile_part_is(readback, 6, page + 6 * PART));
    readback->Release();
}

// Fills every 4 KiB part of the page's tile with `value` through GPU work the page tables don't see
// (as a GPU-side writer of a read-only page would): what an upload leaves alone keeps it.
static void gpu_fill_tile(ID3D12Device* device, ID3D12CommandAllocator* allocator,
                          ID3D12GraphicsCommandList* list, ID3D12CommandQueue* queue, u32 slot,
                          const GpuAddress& a, u64 page_offset, u32 value) {
    for (u32 part = 0; part < PAGE_BYTES / PART; part++)
        gpu_fill(device, allocator, list, queue, slot, a, page_offset, (u64)part * PART, value, PART);
}

// Parts of the tile that still hold `value` (the GPU's), as a mask.
static u16 tile_parts_holding(ID3D12Resource* readback, u32 value) {
    u16 mask = 0;
    for (u32 part = 0; part < PAGE_BYTES / PART; part++) {
        if (tile_dword(readback, (u64)part * PART + 64) == value)
            mask |= (u16)(1u << part);
    }
    return mask;
}

static bool fine_layout(const u8* page) {
    bool fine = true;
    for (u32 part = 0; part < PAGE_BYTES / PART; part++)
        fine = fine && gpu_page_tables_test_watch_armed((u64)page + (u64)part * PART, PART);
    return fine && !gpu_page_tables_test_watch_armed((u64)page, PAGE_BYTES);
}

// A new tile's page is watched coarse until the CPU writes it, then fine: a CPU write to one part sends that
// part alone up and arms its watch alone again; two parts written go up together; a page with many parts
// written goes coarse (whole uploads, one watch) until a relearn lays it out fine again; neighbouring parts
// written together share a watch.
static void run_fine_watches(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                             ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    ID3D12Resource* readback = make_readback(device, PAGE_BYTES, 0xCD);
    CHECK(readback != nullptr);
    u8* page = reach_page(0x0F1E2D3Cu);
    if (!readback || !page)
        return;
    GpuAddress a = {};
    bool pt = false;
    CHECK(gpu_translate((u64)page, PAGE_BYTES, GPU_READ, &a, &pt)); // the whole page
    CHECK(pt);
    if (!pt)
        return;
    const u64 page_offset = a.offset;
    gpu_page_tables_test_serve_stores(false); // every store ends its watch: the layouts are what is tested
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(readback_equals(readback, page, PAGE_BYTES));
    CHECK(gpu_page_tables_test_watch_armed((u64)page, PAGE_BYTES)); // one watch while nothing was written
    CHECK(!gpu_page_tables_test_watch_armed((u64)page, PART));
    *(volatile u32*)(page + 64) = 0x00000001u;
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(readback_equals(readback, page, PAGE_BYTES));
    CHECK(fine_layout(page));
    const u32 gpu = 0xE0E0E0E0u;
    gpu_fill_tile(device, allocator, list, queue, slot, a, page_offset, gpu);

    // One part written: it alone goes up, and its watch alone is armed again.
    u64 faults = watch_faults();
    *(volatile u32*)(page + 5 * PART + 64) = 0x55550001u;
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(watch_faults() == faults + 1);
    CHECK(tile_part_is(readback, 5, page + 5 * PART));
    CHECK(tile_parts_holding(readback, gpu) == (u16)~(1u << 5));
    CHECK(fine_layout(page));
    *(volatile u32*)(page + 5 * PART + 68) = 0x55550002u;
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(watch_faults() == faults + 2);
    CHECK(tile_dword(readback, 5 * PART + 68) == 0x55550002u);
    CHECK(tile_parts_holding(readback, gpu) == (u16)~(1u << 5));

    // Two parts in one interval: both go up, nothing else.
    *(volatile u32*)(page + 1 * PART + 64) = 0x11110001u;
    *(volatile u32*)(page + 12 * PART + 64) = 0xCCCC0001u;
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(watch_faults() == faults + 4);
    CHECK(tile_part_is(readback, 1, page + 1 * PART) && tile_part_is(readback, 12, page + 12 * PART));
    CHECK(tile_parts_holding(readback, gpu) == (u16)~((1u << 1) | (1u << 5) | (1u << 12)));
    CHECK(fine_layout(page));

    // Eight parts in one interval: they go up, and the page is watched coarse from then on: one watch, and
    // a write anywhere sends the whole page up.
    gpu_fill_tile(device, allocator, list, queue, slot, a, page_offset, gpu);
    for (u32 part = 8; part < 8 + PT_FINE_MANY_PARTS; part++)
        *(volatile u32*)(page + (u64)part * PART + 64) = 0x88880000u + part;
    faults = watch_faults();
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(watch_faults() == faults + PT_FINE_MANY_PARTS);
    CHECK(tile_parts_holding(readback, gpu) == 0x00FFu);
    CHECK(gpu_page_tables_test_watch_armed((u64)page, PAGE_BYTES));
    CHECK(!gpu_page_tables_test_watch_armed((u64)page + 3 * PART, PART));
    // Each write re-arms the one watch and sends the whole page up. One flush in PT_WATCH_RELEARN that finds a
    // joined layout written lays it out fine again (counted over all pages, so which write does it is not
    // this page's alone to say).
    u32 writes = 0;
    bool relearned = false;
    while (writes < PT_WATCH_RELEARN && !relearned) {
        writes++;
        gpu_fill(device, allocator, list, queue, slot, a, page_offset, 3 * PART, gpu, PART);
        *(volatile u32*)(page + 2 * PART + 64) = 0x22220000u + writes;
        read_tile(allocator, list, queue, slot, readback, a, page_offset);
        CHECK(tile_dword(readback, 2 * PART + 64) == 0x22220000u + writes);
        CHECK(tile_part_is(readback, 3, page + 3 * PART)); // the whole page went up
        relearned = fine_layout(page);
        CHECK(relearned || gpu_page_tables_test_watch_armed((u64)page, PAGE_BYTES));
    }
    CHECK(relearned);
    CHECK(watch_faults() == faults + PT_FINE_MANY_PARTS + writes);
    // That write ended the coarse watch, so the whole page went up: the tile gets the GPU's bytes again.
    gpu_fill_tile(device, allocator, list, queue, slot, a, page_offset, gpu);
    faults = watch_faults();
    *(volatile u32*)(page + 14 * PART + 64) = 0xEEEE0001u;
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(watch_faults() == faults + 1);
    CHECK(tile_part_is(readback, 14, page + 14 * PART));
    CHECK((tile_parts_holding(readback, gpu) & (1u << 14)) == 0);
    CHECK(tile_parts_holding(readback, gpu) == (u16)~(1u << 14));

    // Neighbouring parts written in one interval share a watch from then on: the next write to either costs
    // one fault and sends both up, and the parts around them keep their own watches.
    gpu_fill_tile(device, allocator, list, queue, slot, a, page_offset, gpu);
    faults = watch_faults();
    *(volatile u32*)(page + 6 * PART + 64) = 0x66660001u;
    *(volatile u32*)(page + 7 * PART + 64) = 0x77770001u;
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(watch_faults() == faults + 2);
    CHECK(tile_parts_holding(readback, gpu) == (u16)~((1u << 6) | (1u << 7)));
    CHECK(gpu_page_tables_test_watch_armed((u64)page + 6 * PART, 2 * PART));
    CHECK(!gpu_page_tables_test_watch_armed((u64)page + 6 * PART, PART));
    CHECK(gpu_page_tables_test_watch_armed((u64)page + 5 * PART, PART));
    CHECK(gpu_page_tables_test_watch_armed((u64)page + 8 * PART, PART));
    gpu_fill_tile(device, allocator, list, queue, slot, a, page_offset, gpu);
    *(volatile u32*)(page + 6 * PART + 68) = 0x66660002u;
    *(volatile u32*)(page + 7 * PART + 68) = 0x77770002u;
    read_tile(allocator, list, queue, slot, readback, a, page_offset);
    CHECK(watch_faults() == faults + 3);
    CHECK(tile_part_is(readback, 6, page + 6 * PART) && tile_part_is(readback, 7, page + 7 * PART));
    CHECK(tile_parts_holding(readback, gpu) == (u16)~((1u << 6) | (1u << 7)));

    // A patched store: its part goes up with the next flush, and its watch never ended. A plain store to the
    // part ends the watch, and the part goes up as before.
    gpu_page_tables_test_serve_stores(true);
    PatchedStores code = patched_stores_make();
    CHECK(code.ok);
    if (code.ok) {
        gpu_fill_tile(device, allocator, list, queue, slot, a, page_offset, gpu);
        u64 served = mem_stores_served();
        faults = watch_faults();
        code.store32(page + 10 * PART + 64, 0xAAAA0001u);
        code.store32(page + 10 * PART + 68, 0xAAAA0002u);
        code.store32(page + 15 * PART + 64, 0xFFFF0001u);
        CHECK(mem_stores_served() == served + 3);
        CHECK(gpu_page_tables_test_watch_armed((u64)page + 10 * PART, PART));
        read_tile(allocator, list, queue, slot, readback, a, page_offset);
        CHECK(watch_faults() == faults);
        CHECK(tile_part_is(readback, 10, page + 10 * PART));
        CHECK(tile_part_is(readback, 15, page + 15 * PART));
        CHECK(tile_parts_holding(readback, gpu) == (u16)~((1u << 10) | (1u << 15)));
        CHECK(gpu_page_tables_test_watch_armed((u64)page + 10 * PART, PART));
        gpu_fill_tile(device, allocator, list, queue, slot, a, page_offset, gpu);
        *(volatile u32*)(page + 10 * PART + 72) = 0xAAAA0003u;
        CHECK(!gpu_page_tables_test_watch_armed((u64)page + 10 * PART, PART));
        read_tile(allocator, list, queue, slot, readback, a, page_offset);
        CHECK(tile_part_is(readback, 10, page + 10 * PART));
        CHECK(tile_parts_holding(readback, gpu) == (u16)~(1u << 10));
        CHECK(gpu_page_tables_test_watch_armed((u64)page + 10 * PART, PART));
    }
    readback->Release();
}

// Per-part watches on a page the page tables take and on an eager page: an unreported write to one part
// sends that part up at the take, and an eager unit merges only the part written.
static void run_fine_watches_taken_eager(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                         ID3D12CommandAllocator* allocator,
                                         ID3D12GraphicsCommandList* list) {
    ID3D12Resource* readback = make_readback(device, PAGE_BYTES, 0xCD);
    CHECK(readback != nullptr);
    u8* page = reach_page(0x5A5A0F0Fu);
    if (!readback || !page)
        return;
    GpuAddress w = {}, whole = {};
    bool pt = false;
    {
        PtTrackedWrites tracked;
        CHECK(gpu_translate((u64)page + 2 * PART, PART, GPU_WRITE, &w, &pt, false, false, false, nullptr,
                            false, true));
    }
    CHECK(pt && gpu_translate((u64)page, PAGE_BYTES, GPU_READ, &whole, &pt)); // the whole reach
    if (!pt)
        return;
    const u64 page_offset = w.offset - 2 * PART;
    read_tile(allocator, list, queue, slot, readback, w, page_offset); // uploaded, part 2 taken
    *(volatile u32*)(page + 64) = 0x00000001u; // written once, it is watched fine
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    CHECK(fine_layout(page));
    // The tile's part 6 holds bytes title memory doesn't: a whole upload would put title memory over them.
    gpu_fill(device, allocator, list, queue, slot, w, page_offset, 6 * PART, 0x66666666u, PART);
    // Copied back, part 2 is taken again at the next submission. Meanwhile a write ends part 9's watch with
    // no report: the take finds it gone and sends part 9 (alone) up.
    gpu_fill(device, allocator, list, queue, slot, w, page_offset, 2 * PART, 0x2B2B2B2Bu, 64);
    CHECK(*(volatile u32*)(page + 2 * PART) == 0x2B2B2B2Bu);
    u64 unreported = unreported_writes();
    gpu_page_tables_test_end_watch((u64)page + 9 * PART, PART);
    *(volatile u32*)(page + 9 * PART + 64) = 0x99990001u;
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    CHECK(unreported_writes() == unreported + 1);
    CHECK(tile_part_is(readback, 9, page + 9 * PART));
    CHECK(tile_dword(readback, 6 * PART + 64) == 0x66666666u);
    CHECK(gpu_page_tables_test_watch_armed((u64)page + 9 * PART, PART));

    if (!gpu_eager_available()) {
        printf("on_taken: fine watches of eager units not covered (no eager units)\n");
        readback->Release();
        return;
    }
    // Three more copy backs make it eager.
    EagerStats stats = {};
    gpu_eager_stats(&stats);
    u32 live = 0;
    for (u32 round = 0; round < 3; round++) {
        gpu_page_tables_submit(queue);
        gpu_fill(device, allocator, list, queue, slot, w, page_offset, 2 * PART, 0xE0E00000u + round, 64);
        CHECK(*(volatile u32*)(page + 2 * PART) == 0xE0E00000u + round);
    }
    gpu_eager_stats(&stats);
    live = stats.live;
    CHECK(stats.added == 1 && live >= 1);
    if (stats.added != 1) {
        readback->Release();
        return;
    }
    // Its first sync takes the whole reach, at the first flush with work for it once the work that may
    // have written the tile is done: a CPU write gives it one.
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    *(volatile u32*)(page + 4 * PART + 60) = 0x44440000u;
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    CHECK(tile_dword(readback, 4 * PART + 60) == 0x44440000u);
    // Part 11 is written with no report (its watch ended unseen), then part 4 with one: the merge takes part
    // 4 alone, so the tile keeps its own bytes in part 11.
    u32 tile11 = tile_dword(readback, 11 * PART + 64);
    gpu_page_tables_test_end_watch((u64)page + 11 * PART, PART);
    *(volatile u32*)(page + 11 * PART + 64) = tile11 ^ 0xFFFFFFFFu;
    u64 faults = watch_faults();
    *(volatile u32*)(page + 4 * PART + 64) = 0x44440001u;
    read_tile(allocator, list, queue, slot, readback, w, page_offset);
    CHECK(watch_faults() == faults + 1);
    CHECK(tile_dword(readback, 4 * PART + 64) == 0x44440001u);
    CHECK(tile_part_is(readback, 4, page + 4 * PART));
    CHECK(tile_dword(readback, 11 * PART + 64) == tile11);
    readback->Release();
}

// Coverage epochs: a full flush begun after a submission's call began publishes what that submission
// needs (the CPU wrote it before the call), so the pending flush is all it still takes. A pending flush,
// or a full flush begun before the call, covers nothing.
static void run_coverage_epochs(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    ID3D12Resource* readback = make_readback(device, PAGE_BYTES, 0xCD);
    CHECK(readback != nullptr);
    u8* page = reach_page(0x5A5A1234u);
    if (!readback || !page)
        return;
    GpuAddress a = {};
    bool pt = false;
    CHECK(gpu_translate((u64)page, PAGE_BYTES, GPU_READ, &a, &pt));
    CHECK(pt);
    if (!pt)
        return;
    const u64 page_offset = a.offset;
    read_tile(allocator, list, queue, slot, readback, a, page_offset); // uploaded and watched
    CHECK(readback_equals(readback, page, PAGE_BYTES));
    CHECK(!gpu_page_tables_covers(0));

    // The CPU writes, then a call begins: nothing flushed since covers it.
    *(volatile u32*)(page + 64) = 0x0C0FFEE1u;
    u64 epoch = gpu_page_tables_epoch();
    CHECK(epoch != 0);
    CHECK(!gpu_page_tables_covers(epoch));
    // A pending flush leaves the write's report for a full one: still not covered.
    gpu_page_tables_submit_pending(queue);
    CHECK(!gpu_page_tables_covers(epoch));
    // A full flush begun now on another queue covers the call, and the write went up with it: the call's
    // submission reads it after only the pending flush, whose wait is this queue's only one for that work.
    D3D12_COMMAND_QUEUE_DESC other_desc = {D3D12_COMMAND_LIST_TYPE_COMPUTE};
    ID3D12CommandQueue* other = nullptr;
    CHECK(SUCCEEDED(device->CreateCommandQueue(&other_desc, IID_PPV_ARGS(&other))));
    u32 other_slot = other ? gpu_queue_register(other) : GPU_NO_QUEUE;
    CHECK(other_slot != GPU_NO_QUEUE);
    if (other_slot == GPU_NO_QUEUE)
        return;
    gpu_page_tables_submit(other);
    CHECK(gpu_page_tables_covers(epoch));
    gpu_page_tables_submit_pending(queue);
    CHECK(SUCCEEDED(allocator->Reset()));
    CHECK(SUCCEEDED(list->Reset(allocator, nullptr)));
    list->CopyBufferRegion(readback, 0, a.buffer, page_offset, PAGE_BYTES);
    CHECK(SUCCEEDED(list->Close()));
    ID3D12CommandList* lists[] = {list};
    gpu_queue_wait(slot, gpu_queue_execute(queue, slot, 1, lists));
    CHECK(tile_dword(readback, 64) == 0x0C0FFEE1u);
    CHECK(readback_equals(readback, page, PAGE_BYTES));

    // A call begun after that flush isn't covered by it; the next full flush covers it, also when it finds
    // nothing left to do.
    u64 later = gpu_page_tables_epoch();
    CHECK(later > epoch);
    CHECK(!gpu_page_tables_covers(later));
    gpu_page_tables_submit(queue);
    CHECK(gpu_page_tables_covers(later));
    // A gated last submission must remain visible to both old and new retirement snapshots. Release
    // the gate at the unregister wait boundary so no scheduling or sleep can race the assertions.
    CHECK(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_drain_gate))));
    if (g_drain_gate) {
        g_drain_slot = other_slot;
        CHECK(SUCCEEDED(other->Wait(g_drain_gate, 1)));
        u64 last = gpu_queue_execute(other, other_slot, 0, nullptr);
        gpu_handed_point(&g_drain_point);
        CHECK(g_drain_point.after[other_slot] == last);
        CHECK(!gpu_retire_point_reached(g_drain_point));
    }
    gpu_queue_unregister(other_slot);
    if (g_drain_gate) {
        CHECK(g_drain_gate->GetCompletedValue() == 1);
        CHECK(gpu_retire_point_reached(g_drain_point));
        g_drain_slot = GPU_NO_QUEUE;
        g_drain_gate->Release();
        g_drain_gate = nullptr;
    }
    other->Release();
    readback->Release();
}

// Pages a device writes while the GPU reaches them: flushes don't look at them again until device writes
// finish, their tiles read zeros meanwhile, and each goes up with the first flush after its own write is done
// (also a pending flush, when another thread's poll found it finished).
static void run_device_written_pages(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot,
                                     ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList* list) {
    ID3D12Resource* readback = make_readback(device, PAGE_BYTES, 0xCD);
    CHECK(readback != nullptr);
    gpu_page_tables_submit(queue); // what the cases before left
    u32 listed = 0, parked = 0;
    gpu_page_tables_test_units(&listed, &parked);
    CHECK(listed == 0 && parked == 0);

    constexpr u32 PAGES = 3;
    u8* pages[PAGES] = {};
    HANDLE done[PAGES] = {};
    GpuAddress at[PAGES] = {};
    for (u32 i = 0; i < PAGES; i++) {
        pages[i] = reach_page(0x1000u * (i + 1));
        if (!readback || !pages[i])
            return;
        done[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        MemSpan span = {(u64)pages[i], PAGE_BYTES, false};
        mem_expect_device_writes(done[i], &span, 1);
        bool pt = false;
        CHECK(gpu_translate((u64)pages[i], PAGE_BYTES, GPU_READ, &at[i], &pt));
        CHECK(pt);
        if (!pt)
            return;
    }
    read_tile(allocator, list, queue, slot, readback, at[0], at[0].offset);
    CHECK(readback_is_zero(readback, PAGE_BYTES));
    for (u32 i = 0; i < 3; i++) {
        gpu_page_tables_test_units(&listed, &parked);
        CHECK(listed == 0 && parked == PAGES);
        gpu_page_tables_submit(queue);
    }

    // One finishes: it goes up, the others wait on.
    SetEvent(done[1]);
    read_tile(allocator, list, queue, slot, readback, at[1], at[1].offset);
    CHECK(readback_equals(readback, pages[1], PAGE_BYTES));
    gpu_page_tables_test_units(&listed, &parked);
    CHECK(listed == 0 && parked == PAGES - 1);
    read_tile(allocator, list, queue, slot, readback, at[0], at[0].offset);
    CHECK(readback_is_zero(readback, PAGE_BYTES));
    // It is watched like any other page now: a CPU write goes up.
    *(volatile u32*)(pages[1] + 64) = 0xD15C0001u;
    read_tile(allocator, list, queue, slot, readback, at[1], at[1].offset);
    CHECK(tile_dword(readback, 64) == 0xD15C0001u);

    // Unmapped while a device still writes it: nothing is left to do for it once that ends.
    CHECK(mem_map_physical(pages[2], 1, nullptr));
    SetEvent(done[2]);
    gpu_page_tables_submit(queue);
    gpu_page_tables_test_units(&listed, &parked);
    CHECK(listed == 0 && parked == 1);

    // Found finished by a poll elsewhere: a pending flush, which doesn't poll, sends it up too.
    SetEvent(done[0]);
    mem_poll_device_writes();
    gpu_page_tables_submit_pending(queue);
    gpu_page_tables_test_units(&listed, &parked);
    CHECK(listed == 0 && parked == 0);
    read_tile(allocator, list, queue, slot, readback, at[0], at[0].offset);
    CHECK(readback_equals(readback, pages[0], PAGE_BYTES));
    readback->Release();
}

// Submissions on two queues from two threads at once, with fence signals between them, while this thread
// takes handed points: the driver calls run outside the shared submission lock, so a number signaled out
// of order, a handed point that goes back, or a lock-order deadlock between the queues' locks and the
// shared one would show here.
#define PARALLEL_SUBMISSIONS 400

struct ParallelSubmitter {
    ID3D12CommandQueue* queue;
    u32 slot;
    ID3D12Fence* fence;
    u64 first;
    u64 last;
    bool ordered; // each number was the one after the number before
};

static DWORD WINAPI parallel_submitter(void* context) {
    ParallelSubmitter* s = (ParallelSubmitter*)context;
    s->ordered = true;
    for (u32 i = 1; i <= PARALLEL_SUBMISSIONS; i++) {
        u64 number = gpu_queue_execute(s->queue, s->slot, 0, nullptr);
        if (i == 1)
            s->first = number;
        else if (number != s->last + 1)
            s->ordered = false;
        s->last = number;
        gpu_queue_signal_on(s->queue, s->fence, i);
    }
    return 0;
}

// Copy through a repeatedly overwritten buffer. Runs of identical dependencies
// straddle the desktop batch limit, with different dependencies on either side.
static void test_global_order(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot) {
    constexpr u32 count = 128;
    u32 pattern[count];
    for (u32 i = 0; i < count; i++)
        pattern[i] = i * 0x9e3779b9u;
    auto* upload = make_upload(device, sizeof(pattern), pattern);
    auto* scratch = make_default(device, sizeof(u32));
    auto* readback = make_readback(device, sizeof(pattern), 0xcc);
    Recorder rec = {};
    ConsoleCommandList cl = {};
    if (!upload || !scratch || !readback || !make_recorder(device, &rec) ||
        FAILED(rec.list->QueryInterface(IID_PPV_ARGS(&cl.desktop.list))))
        FATAL("cannot create barrier ordering test");
    ConsoleResource texture = {};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = desc.Height = 16;
    desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                IID_PPV_ARGS(&texture.texture))))
        FATAL("cannot create barrier ordering texture");
    texture.desc.Dimension = desc.Dimension;
    texture.desc.Format = desc.Format;
    D3D12_TEXTURE_BARRIER transition = {};
    transition.SyncBefore = transition.SyncAfter = D3D12_BARRIER_SYNC_COPY;
    transition.AccessBefore = D3D12_BARRIER_ACCESS_COMMON;
    transition.AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST;
    transition.LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON;
    transition.LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_DEST;
    transition.pResource = (ID3D12Resource*)&texture;
    transition.Subresources.IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    CHECK(SUCCEEDED(rec.allocator->Reset()));
    CHECK(SUCCEEDED(rec.list->Reset(rec.allocator, nullptr)));
    const auto copy = D3D12_BARRIER_SYNC_COPY;
    const auto src = D3D12_BARRIER_ACCESS_COPY_SOURCE, dst = D3D12_BARRIER_ACCESS_COPY_DEST;
    D3D12_GLOBAL_BARRIER barriers[33];
    for (auto& barrier : barriers)
        barrier = {copy, copy, dst, src};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_GLOBAL};
    group.pGlobalBarriers = barriers;
    for (u32 i = 0; i < count; i++) {
        rec.list->CopyBufferRegion(scratch, 0, upload, i * 4, 4);
        group.NumBarriers = 1 + i % ARRAY_COUNT(barriers);
        // Exercise both contiguous and fragmented streams, including an empty middle
        // group and a mixed call whose globals cross several internal batch boundaries.
        if (i % 3 == 0) {
            console_record_barrier_groups(&cl, 1, &group);
        } else {
            D3D12_BARRIER_GROUP groups[] = {group, {}, group};
            groups[0].NumBarriers /= 2;
            groups[1].Type = D3D12_BARRIER_TYPE_GLOBAL;
            groups[2].pGlobalBarriers += groups[0].NumBarriers;
            groups[2].NumBarriers -= groups[0].NumBarriers;
            if (i % 3 == 2) {
                groups[1].Type = D3D12_BARRIER_TYPE_TEXTURE;
                groups[1].NumBarriers = 1;
                groups[1].pTextureBarriers = &transition;
                barriers[groups[0].NumBarriers].SyncBefore = D3D12_BARRIER_SYNC_ALL;
            }
            console_record_barrier_groups(&cl, ARRAY_COUNT(groups), groups);
            if (i % 3 == 2) {
                barriers[groups[0].NumBarriers].SyncBefore = copy;
                D3D12_TEXTURE_BARRIER back = transition;
                back.AccessBefore = transition.AccessAfter;
                back.AccessAfter = transition.AccessBefore;
                back.LayoutBefore = transition.LayoutAfter;
                back.LayoutAfter = transition.LayoutBefore;
                groups[1].pTextureBarriers = &back;
                console_record_barrier_groups(&cl, 1, &groups[1]);
            }
        }
        rec.list->CopyBufferRegion(readback, i * 4, scratch, 0, 4);
        const D3D12_GLOBAL_BARRIER reverse = {copy, copy, src, dst};
        D3D12_BARRIER_GROUP back = {D3D12_BARRIER_TYPE_GLOBAL, 1};
        back.pGlobalBarriers = &reverse;
        console_record_barrier_groups(&cl, 1, &back);
    }
    CHECK(SUCCEEDED(rec.list->Close()));
    ID3D12CommandList* lists[] = {rec.list};
    gpu_queue_wait(slot, gpu_queue_execute(queue, slot, 1, lists));
    CHECK(SUCCEEDED(device->GetDeviceRemovedReason()));
    CHECK(readback_equals(readback, pattern, sizeof(pattern)));
    cl.desktop.list->Release();
    free_recorder(&rec);
    texture.texture->Release();
    readback->Release();
    scratch->Release();
    upload->Release();
}

struct RetireWorker {
    ID3D12Resource* resource;
    HANDLE start;
};

static DWORD WINAPI retire_worker(void* context) {
    auto* worker = (RetireWorker*)context;
    WaitForSingleObject(worker->start, INFINITE);
    IUnknown* refs[67] = {};
    for (u32 i = 1; i < ARRAY_COUNT(refs); i++)
        refs[i] = worker->resource;
    for (u32 i = 0; i < 33; i++) {
        for (u32 j = 1; j < ARRAY_COUNT(refs); j++)
            worker->resource->AddRef();
        gpu_retire_batch(refs, ARRAY_COUNT(refs));
    }
    return 0;
}

extern u32 on_taken_test_retired_objects();

// A new reservation on a different queue must close even a partially filled
// retirement block. Grow the ring with that partial tail and drain across
// collection boundaries, leaving only references held by the second queue.
static void test_retirement_batches(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot) {
    ID3D12CommandQueue* tiles = gpu_tile_queue();
    u32 tile_slot = gpu_tile_queue_slot();
    ID3D12Resource* resource = make_default(device, 4096);
    CHECK(tiles && resource);
    if (!tiles || !resource) {
        if (resource)
            resource->Release();
        return;
    }
    gpu_wait_idle();
    u64 first = gpu_queue_reserve(slot);
    RetireWorker worker = {resource, CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    HANDLE threads[4];
    if (!worker.start)
        FATAL("cannot create retirement gate");
    for (auto& thread : threads) {
        thread = CreateThread(nullptr, 0, retire_worker, &worker, 0, nullptr);
        if (!thread)
            FATAL("cannot create retirement worker");
    }
    SetEvent(worker.start);
    for (u32 i = 0; i < 64; i++)
        gpu_queue_execute(tiles, tile_slot, 0, nullptr);
    for (auto thread : threads) {
        CHECK(WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0);
        CloseHandle(thread);
    }
    CloseHandle(worker.start);
    // Finish the other queue's submissions before checking the first drain.
    gpu_queue_wait(tile_slot, gpu_queue_execute(tiles, tile_slot, 0, nullptr));
    resource->AddRef();
    gpu_retire(resource);
    constexpr u32 first_count = ARRAY_COUNT(threads) * 33 * 66 + 1;
    u64 second = gpu_queue_reserve(tile_slot);
    gpu_retire(resource);
    CHECK(on_taken_test_retired_objects() == first_count + 1);
    gpu_queue_execute_reserved(queue, slot, first, 0, nullptr);
    gpu_queue_wait(slot, first);
    for (u32 i = 0; i < 64 && on_taken_test_retired_objects() > 1; i++)
        gpu_queue_execute(queue, slot, 0, nullptr);
    CHECK(on_taken_test_retired_objects() == 1);
    gpu_queue_execute_reserved(tiles, tile_slot, second, 0, nullptr);
    gpu_wait_idle();
    CHECK(on_taken_test_retired_objects() == 0);
}

extern u32 on_taken_test_upload_holds();

// A stalled title queue must not pin completed upload references. Gate the tile queue
// independently to prove the upload's own completion is still required.
static void test_upload_retirement(ID3D12Device* device, ID3D12CommandQueue* queue, u32 slot) {
    ID3D12CommandQueue* tiles = gpu_tile_queue();
    ID3D12Fence* gate = nullptr;
    CHECK(tiles && SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate))));
    if (!gate)
        return;
    u32 tile_slot = gpu_tile_queue_slot();
    u64 held = gpu_queue_reserve(slot);
    ID3D12Resource* unrelated = make_default(device, 4096);
    CHECK(unrelated != nullptr);
    gpu_retire(unrelated); // blocked head of the all-queue FIFO
    ID3D12Resource* source = make_default(device, 4096);
    CHECK(source != nullptr);
    CHECK(SUCCEEDED(tiles->Wait(gate, 1)));
    u64 upload = gpu_queue_execute(tiles, tile_slot, 0, nullptr);
    // More than one collection batch. Each entry owns a separate reference.
    ID3D12Resource* held_sources[1024];
    if (source) {
        for (auto& item : held_sources) {
            item = source;
            source->AddRef();
        }
        gpu_retire_upload_sources(held_sources, ARRAY_COUNT(held_sources), upload);
    }
    gpu_queue_execute(tiles, tile_slot, 0, nullptr);
    CHECK(on_taken_test_upload_holds() == ARRAY_COUNT(held_sources));
    CHECK(SUCCEEDED(gate->Signal(1)));
    gpu_queue_wait(tile_slot, upload);
    CHECK(SUCCEEDED(tiles->Wait(gate, 2)));
    u64 next = gpu_queue_execute(tiles, tile_slot, 0, nullptr);
    if (source)
        gpu_retire_upload_sources(&source, 1, next);
    for (u32 i = 0; i < ARRAY_COUNT(held_sources) && on_taken_test_upload_holds() > 1; i++)
        gpu_queue_execute(tiles, tile_slot, 0, nullptr);
    CHECK(on_taken_test_upload_holds() == 1);
    CHECK(SUCCEEDED(gate->Signal(2)));
    gpu_queue_wait(tile_slot, next);
    gpu_queue_execute(tiles, tile_slot, 0, nullptr);
    CHECK(on_taken_test_upload_holds() == 0);
    CHECK(gpu_queue_completed(slot) < held);
    gpu_queue_execute_reserved(queue, slot, held, 0, nullptr);

    // Independent work passes an unfinished upload without consuming its dependency. Replaying
    // the same list as a texture consumer must still wait for that producer.
    Recorder rec = {};
    if (!make_recorder(device, &rec))
        FATAL("cannot record tile dependency test");
    gpu_queue_follow_tiles(slot);
    CHECK(SUCCEEDED(tiles->Wait(gate, 3)));
    gpu_queue_execute(tiles, tile_slot, 0, nullptr);
    ID3D12CommandList* lists[] = {rec.list};
    GpuRetirePoint consumer = {};
    consumer.generation[slot] = gpu_queue_generation(slot);
    consumer.after[slot] = gpu_queue_execute(queue, slot, 1, lists, GpuListAccess::Independent);
    bool passed = gpu_retire_point_wait(consumer, GetTickCount64() + WAIT_MS) == GpuWaitResult::Complete;
    CHECK(passed);
    if (passed) {
        consumer.after[slot] = gpu_queue_reserve(slot);
        gpu_queue_execute_reserved(queue, slot, consumer.after[slot], 1, lists, GpuListAccess::Texture);
        CHECK(gpu_retire_point_wait(consumer, GetTickCount64() + WAIT_MS) == GpuWaitResult::Timeout);
    }
    CHECK(SUCCEEDED(gate->Signal(3)));
    gpu_queue_wait(slot, consumer.after[slot]);
    free_recorder(&rec);
    gate->Release();
}

static void run_parallel_submissions(ID3D12Device* device) {
    ParallelSubmitter subs[2] = {};
    bool ready = true;
    for (u32 i = 0; i < 2; i++) {
        D3D12_COMMAND_QUEUE_DESC qd = {i ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT};
        ready = ready && SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&subs[i].queue)));
        subs[i].slot = ready ? gpu_queue_register(subs[i].queue) : GPU_NO_QUEUE;
        ready = ready && subs[i].slot != GPU_NO_QUEUE &&
                SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&subs[i].fence)));
    }
    CHECK(ready);
    HANDLE threads[2] = {};
    for (u32 i = 0; ready && i < 2; i++) {
        threads[i] = CreateThread(nullptr, 0, parallel_submitter, &subs[i], 0, nullptr);
        ready = threads[i] != nullptr;
    }
    CHECK(ready);
    if (ready) {
        u64 seen[2] = {};
        bool grows = true;
        while (WaitForMultipleObjects(2, threads, TRUE, 0) == WAIT_TIMEOUT) {
            GpuRetirePoint point = {};
            gpu_handed_point(&point);
            for (u32 i = 0; i < 2; i++) {
                grows = grows && point.after[subs[i].slot] >= seen[i];
                seen[i] = point.after[subs[i].slot];
            }
        }
        CHECK(grows);
        GpuRetirePoint after = {};
        gpu_handed_point(&after);
        for (u32 i = 0; i < 2; i++) {
            CHECK(subs[i].ordered);
            CHECK(subs[i].last == subs[i].first + PARALLEL_SUBMISSIONS - 1);
            CHECK(after.after[subs[i].slot] == subs[i].last); // all handed, nothing past them
            gpu_queue_wait(subs[i].slot, subs[i].last);
            CHECK(gpu_queue_completed(subs[i].slot) >= subs[i].last);
            // Each signal followed its submission on the queue: the last one is the fence's value.
            CHECK(subs[i].fence->GetCompletedValue() == PARALLEL_SUBMISSIONS);
        }
    }
    for (u32 i = 0; i < 2; i++) {
        if (threads[i]) {
            WaitForSingleObject(threads[i], INFINITE);
            CloseHandle(threads[i]);
        }
        if (subs[i].slot != GPU_NO_QUEUE)
            gpu_queue_unregister(subs[i].slot);
        if (subs[i].fence)
            subs[i].fence->Release();
        if (subs[i].queue)
            subs[i].queue->Release();
    }
}

// A and the first part of B run together. B's tail waits for a CPU signal. Replaying A
// on a second queue must finish without that signal, even though both came in one call.
static void test_replay_prefix(ID3D12Device13* device) {
    stubs_init(false);
    console_descriptor_heap_init();
    console_command_queue_init();
    ConsoleDevice console = {};
    console.desktop = device;
    D3D12_COMMAND_QUEUE_DESC desc = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    ConsoleCommandQueue* queues[2] = {};
    for (auto& queue : queues) {
        if (FAILED(console_create_command_queue(&console, &desc, __uuidof(ID3D12CommandQueue),
                                                (void**)&queue)) || queue->slot == GPU_NO_QUEUE)
            FATAL("cannot create replay queue");
    }
    ID3D12Fence* gate = nullptr;
    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate))))
        FATAL("cannot create replay gate");
    Recorder recordings[3] = {};
    ListSegment segments[3] = {};
    for (u32 i = 0; i < ARRAY_COUNT(segments); i++) {
        if (!make_recorder(device, &recordings[i]) ||
            FAILED(recordings[i].list->QueryInterface(IID_PPV_ARGS(&segments[i].list))))
            FATAL("cannot record replay segment");
        segments[i].closed = true;
    }
    segments[1].sync = LIST_SYNC_WAIT;
    segments[1].fence = gate;
    segments[1].value = 1;
    ListRecording a = {}, b = {};
    a.refs = 1;
    b.refs = 1;
    a.segments = segments;
    a.segment_count = 1;
    b.segments = segments + 1;
    b.segment_count = 2;
    a.submitted_slot = b.submitted_slot = GPU_NO_QUEUE;
    ConsoleCommandList first = {}, second = {};
    first.work = &a;
    second.work = &b;
    ConsoleCommandList* lists[] = {&first, &second};
    using Execute = void(WINAPI*)(ConsoleCommandQueue*, UINT, ConsoleCommandList* const*);
    auto execute = (Execute)queues[0]->header.function_table[10];
    execute(queues[0], 2, lists);
    execute(queues[1], 1, lists);
    submit_group_finish();
    CHECK(a.refs == 1 && b.refs == 1);
    GpuRetirePoint all = {};
    gpu_retire_point(&all);
    GpuRetirePoint replay = all;
    CHECK(!gpu_queue_executed(b.submitted_slot, b.submitted_generation, b.submitted_number));
    replay.after[queues[0]->slot] = 0;
    CHECK(replay.after[queues[1]->slot] != 0);
    CHECK(gpu_retire_point_wait(replay, GetTickCount64() + WAIT_MS) == GpuWaitResult::Complete);
    CHECK(SUCCEEDED(gate->Signal(1)));
    CHECK(gpu_retire_point_wait(all, GetTickCount64() + WAIT_MS) == GpuWaitResult::Complete);
    for (auto queue : queues)
        console_release(queue);
    for (u32 i = 0; i < ARRAY_COUNT(segments); i++) {
        segments[i].list->Release();
        free_recorder(&recordings[i]);
    }
    gate->Release();
}

// A repeated state packet must not turn a state-only segment into work. Changes in a
// trailing element, a single face, or the bit pattern of a float must still reach D3D12.
static void test_dynamic_state(ID3D12Device13* device) {
    ConsoleDevice console = {};
    console.desktop = device;
    ConsoleCommandAllocator* allocator = nullptr;
    ConsoleCommandList* list = nullptr;
    ConsoleCommandListDesc desc = {};
    if (FAILED(console_create_command_allocator(&console, desc.type, __uuidof(ID3D12CommandAllocator),
                                                (void**)&allocator)) ||
        FAILED(console_create_command_list(&console, &desc, allocator, nullptr,
                                           __uuidof(ID3D12GraphicsCommandList), (void**)&list)))
        FATAL("cannot create dynamic state test recording");
    auto table = list->header.function_table;
    auto clear = (void(WINAPI*)(ConsoleCommandList*, void*))table[11];
    auto view = (void(WINAPI*)(ConsoleCommandList*, UINT, const D3D12_VIEWPORT*))table[21];
    auto clip = (void(WINAPI*)(ConsoleCommandList*, UINT, const D3D12_RECT*))table[22];
    auto blend = (void(WINAPI*)(ConsoleCommandList*, const FLOAT*))table[23];
    auto stencil = (void(WINAPI*)(ConsoleCommandList*, UINT))table[24];
    auto faces = (void(WINAPI*)(ConsoleCommandList*, UINT, UINT))table[147];
    auto bounds = (void(WINAPI*)(ConsoleCommandList*, FLOAT, FLOAT))table[109];
    D3D12_FEATURE_DATA_D3D12_OPTIONS2 o2 = {};
    bool depth = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, &o2, sizeof(o2))) &&
                 o2.DepthBoundsTestSupported;
    D3D12_FEATURE_DATA_D3D12_OPTIONS14 o14 = {};
    bool independent =
        SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS14, &o14, sizeof(o14))) &&
        o14.IndependentFrontAndBackStencilRefMaskSupported;
    ID3D12Fence* fence = nullptr;
    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
        FATAL("cannot split dynamic state test recording");
    auto split = [&]() {
        if (!list_split(list, LIST_SYNC_WAIT, fence, 0, 0))
            FATAL("cannot split dynamic state test recording");
    };
    D3D12_VIEWPORT vp[2] = {{0, 0, 16, 16, 0, 1}, {16, 0, 16, 16, 0, 1}};
    D3D12_RECT rects[2] = {{0, 0, 16, 16}, {16, 0, 32, 16}};
    FLOAT white[4] = {1, 1, 1, 1};
    view(list, 2, vp);
    clip(list, 2, rects);
    blend(list, nullptr);
    stencil(list, 7);
    if (depth)
        bounds(list, 0, 1);
    split();
    view(list, 2, vp);
    clip(list, 2, rects);
    blend(list, white);
    faces(list, 7, 7);
    if (depth)
        bounds(list, 0, 1);
    split();
    CHECK(list->work->segments[1].empty);
    vp[1].Width = 8;
    view(list, 2, vp);
    CHECK(list->desktop.used && list->state.viewports[1].Width == 8);
    split();
    clip(list, 1, rects);
    CHECK(list->desktop.used && list->state.scissor_count == 1);
    split();
    faces(list, independent ? 7 : 8, 8);
    CHECK(list->desktop.used && list->state.stencil_back == 8);
    if (depth) {
        split();
        bounds(list, 0, 0.5f);
        CHECK(list->desktop.used && list->state.depth_max == 0.5f);
    }
    white[3] = 0.0f;
    blend(list, white);
    split();
    white[3] = -0.0f;
    blend(list, white);
    CHECK(list->desktop.used && !memcmp(white, list->state.blend_factor, sizeof(white)));
    clear(list, nullptr);
    split();
    faces(list, independent ? 7 : 8, 8);
    CHECK(list->desktop.used);
    CHECK(SUCCEEDED(list_close(list)));
    for (u32 i = 0; i < list->work->segment_count; ++i)
        CHECK(list->work->segments[i].closed);
    fence->Release();
    console_release(list);
    console_release(allocator);
}

// Two concurrent BLASes, then another batch on the same list. Geometries share positions but
// have different index bounds. The short view must not acquire the long view's last vertex.
static void test_rt_builds(ID3D12Device13* device, ID3D12CommandQueue* queue, u32 slot,
                           ID3D12CommandQueue* second, u32 second_slot) {
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options = {};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof(options))) ||
        options.RaytracingTier < D3D12_RAYTRACING_TIER_1_1)
        return;

    const HleModule* module = hle_find_module("xboxbvhbuilder.dll");
    using Construct = void* (*)(void*, ConsoleDevice*, bool);
    using Build = void (*)(void*, ConsoleCommandList*, u32, const void*);
    auto construct = (Construct)hle_find_export(module, "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z", 0);
    auto build = (Build)hle_find_export(
        module, "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@"
                "IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z", 0);
    if (!construct || !build)
        FATAL("missing XboxBvhBuilder exports");

    rt_structures_init();
    ConsoleDevice console = {};
    console.desktop = device;
    u64 builder[3] = {};
    construct(builder, &console, false);
    ConsoleCommandAllocator* allocator = nullptr;
    ConsoleCommandList* list = nullptr;
    ConsoleCommandListDesc desc = {};
    if (FAILED(console_create_command_allocator(&console, desc.type, __uuidof(ID3D12CommandAllocator),
                                                (void**)&allocator)) ||
        FAILED(console_create_command_list(&console, &desc, allocator, nullptr,
                                           __uuidof(ID3D12GraphicsCommandList), (void**)&list)))
        FATAL("cannot create RT test recording");

    MemAddressLimits limits = {};
    mem_gpu_window(&limits.lowest, &limits.highest);
    u64 frames[4];
    u8* base = (u8*)mem_reserve_placeholder(ARRAY_COUNT(frames) * PAGE_BYTES, limits,
                                            MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL,
                                            PAGE_READWRITE, 0);
    if (!base || !mem_physical_alloc(ARRAY_COUNT(frames), frames) ||
        !mem_map_physical(base, ARRAY_COUNT(frames), frames))
        FATAL("cannot map RT test inputs");
    const f32 vertices[][3] = {{0, 0, 0}, {1, 0, 0}, {0, 0, 0}};
    const u32 indices[] = {0, 1, 66};
    memset(base, 0, 2048);
    memcpy(base, vertices, sizeof(vertices));
    memcpy(base + 1024, vertices[1], 12);
    memcpy(base + 1536, indices, sizeof(indices));

    D3D12_RAYTRACING_GEOMETRY_DESC geometries[4] = {};
    for (u32 i = 0; i < ARRAY_COUNT(geometries); i++) {
        auto& t = geometries[i].Triangles;
        t.VertexBuffer = {(u64)base + (i == 3 ? 1024 : 0), 12};
        t.VertexCount = i == 1 ? 67 : 3;
        t.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        t.IndexBuffer = (u64)base + 1536;
        t.IndexFormat = DXGI_FORMAT_R32_UINT;
        t.IndexCount = 3;
    }
    struct Batch {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build;
        u64 options[4];
    } batch[3] = {};
    static_assert(sizeof(Batch) == 80);
    for (u32 i = 0; i < 2; i++) {
        batch[i].build.DestAccelerationStructureData = (u64)base + (i + 1) * PAGE_BYTES;
        auto& in = batch[i].build.Inputs;
        in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        in.NumDescs = ARRAY_COUNT(geometries);
        in.pGeometryDescs = geometries;
    }
    auto* instances = (D3D12_RAYTRACING_INSTANCE_DESC*)(base + 2048);
    for (u32 i = 0; i < 2; i++) {
        auto& instance = instances[i];
        instance = {};
        instance.Transform[0][0] = instance.Transform[1][1] = instance.Transform[2][2] = 1;
        instance.Transform[0][3] = (f32)i * 4;
        instance.InstanceMask = 0xFF;
        instance.AccelerationStructure = batch[i].build.DestAccelerationStructureData;
    }
    auto& tlas = batch[2].build;
    tlas.DestAccelerationStructureData = (u64)base + 3 * PAGE_BYTES;
    tlas.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    tlas.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    tlas.Inputs.InstanceDescs = (u64)instances;
    tlas.Inputs.NumDescs = 2;
    // Only the second build can hit: the first uses a degenerate triangle.
    geometries[1].Triangles.IndexBuffer = (u64)base + 1600;
    build(builder, list, 3, batch);
    geometries[1].Triangles.IndexBuffer = (u64)base + 1536;
    if (list->work->built_structure_count != 3 || list->build_scratch.count != 3)
        FATAL("RT test batch did not build");
    auto check_slots = [](ConsoleCommandList* l) {
        for (u32 i = 0; i < l->build_scratch.count; i++) {
            const auto& a = l->build_scratch[i];
            CHECK(a.address && !(a.address % D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT));
            for (u32 j = 0; j < i; j++) {
                const auto& b = l->build_scratch[j];
                CHECK(a.address + a.bytes <= b.address || b.address + b.bytes <= a.address);
            }
        }
    };
    check_slots(list);
    const auto first_slot = list->build_scratch[0];
    build(builder, list, 3, batch);
    CHECK(list->work->built_structure_count == 6);
    CHECK(list->build_scratch[0].address == first_slot.address);
    for (auto& item : batch) {
        item.build.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        item.build.SourceAccelerationStructureData = item.build.DestAccelerationStructureData;
    }
    for (u32 i = 0; i < 8; i++)
        build(builder, list, 3, batch);
    check_slots(list);
    CHECK(list->work->built_structure_count == 30);
    for (u32 i = 0; i < 2; i++) {
        const auto& bs = list->work->built_structures[i];
        CHECK(rt_structure_publish_bottom(bs.address, bs.location, bs.nodes));
    }
    u64 location, capacity, bytes;
    bool top;
    RtNodes nodes;
    constexpr u32 node_bytes = (2 + ARRAY_COUNT(geometries)) * 64; // header, table, triangles
    constexpr u32 hit_bytes = 3 * 3 * sizeof(u32);
    auto* copy = make_default(device, node_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto* readback = make_readback(device, node_bytes + hit_bytes, 0xCD);
    if (!copy || !readback ||
        !rt_structure_find(batch[0].build.DestAccelerationStructureData, &location, &capacity, &bytes,
                           &top, &nodes, nullptr) || nodes.bytes < node_bytes ||
        !rt_nodes_copy_record(list->desktop, nodes.desktop, copy->GetGPUVirtualAddress(), node_bytes))
        FATAL("cannot read RT test nodes");
    D3D12_BUFFER_BARRIER barrier = {D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
                                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                    copy, 0, UINT64_MAX};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_BUFFER, 1};
    group.pBufferBarriers = &barrier;
    list->desktop->Barrier(1, &group);
    list->desktop->CopyBufferRegion(readback, 0, copy, 0, node_bytes);
    ID3D12RootSignature* signature = nullptr;
    ID3D12PipelineState* pipeline = nullptr;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso = {};
    pso.CS = {k_rt_build_test_cs, sizeof(k_rt_build_test_cs)};
    if (FAILED(device->CreateRootSignature(0, pso.CS.pShaderBytecode, pso.CS.BytecodeLength,
                                            IID_PPV_ARGS(&signature))))
        FATAL("cannot create RT test signature");
    pso.pRootSignature = signature;
    if (FAILED(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&pipeline))))
        FATAL("cannot create RT test pipeline");
    auto* hits = make_default(device, hit_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (!hits || !rt_structure_find(tlas.DestAccelerationStructureData, &location, &capacity, &bytes,
                                    &top, nullptr, nullptr) || !top)
        FATAL("cannot trace RT test scene");
    auto trace = [&](u64 offset) {
        list->desktop->SetComputeRootSignature(signature);
        list->desktop->SetPipelineState(pipeline);
        list->desktop->SetComputeRootShaderResourceView(0, location);
        list->desktop->SetComputeRootUnorderedAccessView(1, hits->GetGPUVirtualAddress());
        list->desktop->Dispatch(1, 1, 1);
        barrier.pResource = hits;
        list->desktop->Barrier(1, &group);
        list->desktop->CopyBufferRegion(readback, offset, hits, 0, hit_bytes);
    };
    trace(node_bytes);
    if (FAILED(list_close(list)) || !list->work->segments[0].closed)
        FATAL("RT test recording failed to close");
    ID3D12CommandList* commands[] = {list->desktop.list};
    for (u32 replay = 0; replay < 8; replay++) {
        const f32 last[] = {0, 1, 4 * (f32)replay};
        memcpy(base + 66 * 12, last, sizeof(last));
        instances[1].Transform[2][3] = (f32)replay;
        gpu_page_tables_submit(queue);
        gpu_queue_wait(slot, gpu_queue_execute(queue, slot, 1, commands));
        CHECK(SUCCEEDED(device->GetDeviceRemovedReason()));
        u8* result = nullptr;
        if (FAILED(readback->Map(0, nullptr, (void**)&result)))
            FATAL("cannot map RT test result");
        for (u32 i = 0; i < ARRAY_COUNT(geometries); i++) {
            const u8* triangle = result + (2 + i) * 64;
            const f32* first = vertices[i == 3 ? 1 : 0];
            CHECK(!memcmp(triangle, first, 12));
            CHECK(!memcmp(triangle + 12, i == 1 ? vertices[1] : first, 12));
            CHECK(!memcmp(triangle + 24, i == 1 ? last : first, 12));
        }
        const u32* hit = (const u32*)(result + node_bytes);
        for (u32 i = 0; i < 2; i++) {
            CHECK(hit[i * 3] == i && hit[i * 3 + 1] == 1);
            f32 distance;
            memcpy(&distance, &hit[i * 3 + 2], sizeof(distance));
            const f32 expected = 1 + (f32)(replay * (i + 1));
            CHECK(distance > expected - 0.0001f && distance < expected + 0.0001f);
        }
        CHECK(hit[6] == UINT32_MAX && hit[7] == UINT32_MAX && hit[8] == UINT32_MAX);
        readback->Unmap(0, nullptr);
    }

    // A second recording can be made before the first retires, but its in-place updates must
    // wait for the first queue. Resetting the list must not import scratch from the old allocator.
    ConsoleCommandAllocator* next = nullptr;
    ID3D12Fence* gate = nullptr;
    if (FAILED(console_create_command_allocator(&console, desc.type, __uuidof(ID3D12CommandAllocator),
                                                (void**)&next)) ||
        FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate))))
        FATAL("cannot gate RT replay");
    CHECK(SUCCEEDED(queue->Wait(gate, 1)));
    const u64 pending = gpu_queue_execute(queue, slot, 1, commands);
    CHECK(SUCCEEDED(list_reset(list, next, nullptr)));
    CHECK(!list->build_scratch.count);
    // PERFORM_UPDATE without ALLOW_UPDATE ends the chain; the original update scratch is
    // still required, and the runtime cannot introduce ALLOW_COMPACTION on this update.
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO sizes[3] = {};
    for (u32 i = 0; i < 3; i++) {
        auto& inputs = batch[i].build.Inputs;
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        device->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &sizes[i]);
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    }
    build(builder, list, 3, batch);
    if (list->work->built_structure_count != 3 || list->build_scratch.count != 3)
        FATAL("RT final update missing");
    CHECK(!next->moves.count);
    check_slots(list);
    for (u32 i = 0; i < 3; i++)
        CHECK(list->build_scratch[i].bytes >= sizes[i].UpdateScratchDataSizeInBytes);
    for (u32 i = 0; i < list->build_scratch.count; i++) {
        const auto& range = list->build_scratch[i];
        for (u32 j = 0; j < allocator->scratch_count; j++) {
            const auto& chunk = allocator->scratch[j];
            u64 start = chunk.buffer->GetGPUVirtualAddress() + chunk.base;
            CHECK(range.address + range.bytes <= start || start + chunk.size <= range.address);
        }
    }
    trace(0);
    // Replacing an overlapping guest allocation after the trace must not recycle a leased
    // desktop range or resurrect the old bottom entry at submission.
    const auto old = list->work->built_structures[0];
    auto replacement = batch[0];
    replacement.build.DestAccelerationStructureData += D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT;
    replacement.build.SourceAccelerationStructureData = 0;
    replacement.build.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    build(builder, list, 1, &replacement);
    CHECK(list->work->built_structure_count == 4);
    CHECK(!rt_structure_publish_bottom(old.address, old.location, old.nodes));
    CHECK(rt_structure_find(replacement.build.DestAccelerationStructureData, &location, &capacity, &bytes,
                            &top, &nodes, nullptr));
    CHECK(location != old.location && nodes.title != old.nodes);
    if (FAILED(list_close(list)) || !list->work->segments[0].closed)
        FATAL("RT update failed to close");
    CHECK(SUCCEEDED(second->Wait(gpu_queue_fence(slot), pending)));
    commands[0] = list->desktop.list;
    const u64 updated = gpu_queue_execute(second, second_slot, 1, commands);
    CHECK(gpu_queue_completed(slot) < pending && gpu_queue_completed(second_slot) < updated);
    CHECK(SUCCEEDED(gate->Signal(1)));
    gpu_queue_wait(second_slot, updated);
    CHECK(SUCCEEDED(device->GetDeviceRemovedReason()));
    u8* final = nullptr;
    if (FAILED(readback->Map(0, nullptr, (void**)&final)))
        FATAL("cannot map final RT results");
    CHECK(!memcmp(final, final + node_bytes, hit_bytes));
    readback->Unmap(0, nullptr);
    gate->Release();
    CHECK(SUCCEEDED(allocator_reset(allocator)));
    CHECK(SUCCEEDED(allocator_reset(next)));
    console_release(list);
    console_release(next);
    console_release(allocator);
    hits->Release();
    pipeline->Release();
    signature->Release();
    copy->Release();
    readback->Release();
    CHECK(mem_release(base));
    mem_physical_free(ARRAY_COUNT(frames), frames);
}

int main(int argc, char** argv) {
    bool tile_reclaim = false;
    test_fail_page = argc == 2 && strcmp(argv[1], "--fail-page") == 0;
    log_init(nullptr, LOG_LEVEL_ERROR);
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--tile-reclaim") == 0)
            tile_reclaim = true;
        else if (run_failure_mode(argv[i]))
            return 1;
    }
    if (!mem_init(GiB(1))) {
        printf("FAIL: mem_init\n");
        return 1;
    }
    GpuOptions options = {};
    options.device_only = true; // the device alone: no shader workers, no removal watch
    options.dred = true;        // removal reports, to prove the DRED queries answer after RemoveDevice()
    gpu_set_options(options);
    ID3D12Device13* device = gpu_device();
    if (!device) {
        printf("on_taken: skipped (no D3D12 device)\n");
        return SKIP_NO_GPU;
    }
    gpu_page_tables_init();
    if (tile_reclaim)
        return run_tile_reclaim(device);

    // A GPU-visible placeholder inside the page tables' address space whose pages do not follow each
    // other in RAM, with the last page an alias of the first (the same frame shows twice).
    MemAddressLimits limits = {};
    mem_gpu_window(&limits.lowest, &limits.highest);
    u8* base = (u8*)mem_reserve_placeholder(
        RANGE_PAGES * PAGE_BYTES, limits,
        MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base) {
        printf("FAIL: mem_reserve_placeholder\n");
        return 1;
    }
    u64 frames[3] = {};
    CHECK(mem_physical_alloc(3, frames));
    // Page 0 is frame 0 and page 3 is frame 0 again; page 1 is not the frame after page 0, so no
    // contiguous block covers the range.
    u64 scattered[RANGE_PAGES] = {frames[0], frames[2], frames[1], frames[0]};
    CHECK(mem_map_physical(base, RANGE_PAGES, scattered));
    for (u32 i = 0; i < RANGE_PAGES * PAGE_BYTES; i++)
        base[i] = (u8)(i * 7u + 3u);
    const u32 untouched = *(const u32*)(base + WRITE_BYTES); // in the page, past what the GPU writes

    GpuAddress a = {};
    bool page_table = false;
    CHECK(gpu_translate((u64)base, PAGE_BYTES, GPU_WRITE, &a, &page_table));
    CHECK(page_table); // the page tables serve it, not a window
    if (!page_table) {
        if (a.buffer && !a.permanent)
            a.buffer->Release();
        printf("FAIL: the range was served by a window, not the page tables\n");
        return 1;
    }

    D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    ID3D12CommandQueue* queue = nullptr;
    CHECK(SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))));
    u32 slot = gpu_queue_register(queue);
    CHECK(slot != GPU_NO_QUEUE);
    ID3D12CommandAllocator* allocator = nullptr;
    CHECK(SUCCEEDED(
        device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))));
    ID3D12GraphicsCommandList* list = nullptr;
    CHECK(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr,
                                              IID_PPV_ARGS(&list))));
    CHECK(SUCCEEDED(list->Close()));

    // --- 1. the copy back ---------------------------------------------------------------------------

    // The mapping and the CPU's contents reach the desktop copy, and the page is taken from the CPU.
    gpu_page_tables_submit(queue);
    u32 first[WRITE_BYTES / 4];
    for (u32 i = 0; i < WRITE_BYTES / 4; i++)
        first[i] = 0xDEADBEEFu;
    ID3D12Resource* upload = make_upload(device, sizeof(first), first);
    CHECK(upload != nullptr);
    u64 first_number = gpu_write(allocator, list, queue, slot, a, upload, WRITE_BYTES);

    // A later independent texture copy is handed, but cannot finish. The writer
    // horizon must still cover the real write, and retirement must cover both.
    ID3D12Fence* tail_gate = nullptr;
    CHECK(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&tail_gate))));
    Recorder tail = {};
    CHECK(make_recorder(device, &tail));
    ID3D12Resource* independent = make_default(device, WRITE_BYTES);
    CHECK(independent && record_copy(&tail, independent, 0, upload, WRITE_BYTES));
    CHECK(SUCCEEDED(queue->Wait(tail_gate, 1)));
    ID3D12CommandList* tail_lists[] = {tail.list};
    u64 tail_number = gpu_queue_reserve(slot);
    gpu_queue_execute_reserved(queue, slot, tail_number, 1, tail_lists, GpuListAccess::Texture);
    u64 counted = gpu_queue_execute(queue, slot, 0, nullptr);
    GpuRetirePoint writes, handed;
    gpu_pt_writer_point(&writes);
    gpu_handed_point(&handed);
    CHECK(writes.after[slot] == first_number && handed.after[slot] == counted);
    CHECK(gpu_retire_point_wait(handed, 0) == GpuWaitResult::Timeout);

    // A number reserved for work held back but not handed to the queue yet: the CPU access below must
    // not wait for it (only work handed to the queues may have written the page).
    u64 held = gpu_queue_reserve(slot);
    CHECK(held > first_number);

    // The CPU access gives the taken page back, waits for the copy above, and reads the GPU's dwords.
    // It reaches the page through the last alias first: the same frame is given back at every address.
    CHECK(*(volatile u32*)(base + 3 * PAGE_BYTES) == 0xDEADBEEFu);
    CHECK(((volatile u32*)base)[0] == 0xDEADBEEFu);
    // Everything else in the page is the CPU's own bytes, not the copy-back buffer's.
    CHECK(*(volatile u32*)(base + WRITE_BYTES) == untouched);
    // The wait above proved the first submission; the held-back number is still not on the queue.
    CHECK(gpu_queue_completed(slot) >= first_number);
    CHECK(gpu_queue_completed(slot) < tail_number);
    CHECK(SUCCEEDED(tail_gate->Signal(1)));
    gpu_queue_wait(slot, counted);
    free_recorder(&tail);
    independent->Release();
    tail_gate->Release();
    CHECK(gpu_queue_completed(slot) < held);

    // Hand the held-back number over (a submission of nothing) so the next one stays in order.
    gpu_queue_execute_reserved(queue, slot, held, 0, nullptr);
    gpu_queue_wait(slot, held);
    CHECK(gpu_queue_completed(slot) >= held);

    // Between the rounds the CPU writes one dword of the same frame through the alias, outside where
    // the GPU writes next: the upload carries it, and the next copy back must not lose it.
    *(volatile u32*)(base + 3 * PAGE_BYTES + 8) = 0xCAFEBABEu;

    // Taken again at the next submission, written again (4 bytes only), given back again.
    gpu_page_tables_submit(queue);
    u32 second = 0xBEEFCAFEu;
    ID3D12Resource* upload2 = make_upload(device, sizeof(second), &second);
    CHECK(upload2 != nullptr);
    u64 second_number = gpu_write(allocator, list, queue, slot, a, upload2, sizeof(second));
    CHECK(((volatile u32*)base)[0] == 0xBEEFCAFEu);
    // The dword next to the second write is the first round's, and the CPU's own dword survives too.
    CHECK(((volatile u32*)base)[1] == 0xDEADBEEFu);
    CHECK(*(volatile u32*)(base + 8) == 0xCAFEBABEu);
    CHECK(*(volatile u32*)(base + 3 * PAGE_BYTES + 8) == 0xCAFEBABEu);
    CHECK(*(volatile u32*)(base + 3 * PAGE_BYTES) == 0xBEEFCAFEu);
    CHECK(*(volatile u32*)(base + WRITE_BYTES) == untouched);
    gpu_queue_wait(slot, second_number);
    CHECK(gpu_queue_completed(slot) >= second_number);

    PageTableUsage usage = {};
    gpu_page_tables_usage(&usage);
    CHECK(usage.tiles >= PAGE_BYTES);
    CHECK(usage.downloads == 2);

    // --- 2. a cut with the other queues running ------------------------------------------------------

    g_cut_reached = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    g_cut_release = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    CHECK(g_cut_reached && g_cut_release);

    // A second queue whose work must keep running while the CPU access waits: it can't write the page.
    ID3D12CommandQueue* queue_b = nullptr;
    CHECK(SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_b))));
    u32 slot_b = gpu_queue_register(queue_b);
    CHECK(slot_b != GPU_NO_QUEUE);
    u32 generation_b = gpu_queue_generation(slot_b);
    Recorder recorder_b = {};
    CHECK(make_recorder(device, &recorder_b));
    ID3D12Resource* scratch = make_default(device, WRITE_BYTES);
    CHECK(scratch != nullptr);
    u32 unrelated = 0x5A5A5A5Au;
    ID3D12Resource* upload_b = make_upload(device, sizeof(unrelated), &unrelated);
    CHECK(upload_b != nullptr);

    // Two CPU gates: the pre-boundary write's, released during the cut so the wait can finish; and the
    // newer non-conflicting work's, held until after the CPU access returns.
    ID3D12Fence* gate_write = nullptr;
    ID3D12Fence* gate_late = nullptr;
    CHECK(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate_write))));
    CHECK(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate_late))));

    // The page is taken again at this submission; the write that may reach it is handed to the queue but
    // held at the queue's own Wait, so it is still pending when the CPU access faults.
    gpu_page_tables_submit(queue);
    CHECK(SUCCEEDED(queue->Wait(gate_write, 1)));
    u32 pre = 0xDEADBEEFu;
    ID3D12Resource* upload_pre = make_upload(device, sizeof(pre), &pre);
    CHECK(upload_pre != nullptr);
    u64 pre_number = gpu_write(allocator, list, queue, slot, a, upload_pre, sizeof(pre));

    // A prepared write of the same page from its own thread, recorded before the cut and only executed
    // once the handoff's admission lets it in.
    Recorder recorder_w = {};
    CHECK(make_recorder(device, &recorder_w));
    u32 late = 0xFEEDFACEu;
    ID3D12Resource* upload_late = make_upload(device, sizeof(late), &late);
    CHECK(upload_late != nullptr);
    // A dword of its own, next to the pre-boundary write's: both are checked after the gates opened, so
    // neither can be read as the other.
    CHECK(record_copy(&recorder_w, a.buffer, a.offset + 4, upload_late, sizeof(late)));
    ConflictingWriter writer = {};
    writer.queue = queue;
    writer.slot = slot;
    writer.list = recorder_w.list;
    writer.entered = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    CHECK(writer.entered != nullptr);

    // The CPU access faults and parks at the cut, with the page tables lock dropped.
    InterlockedExchange(&g_cut_armed, 1);
    Access access = {};
    access.address = base;
    access.done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE access_handle = CreateThread(nullptr, 0, access_thread, &access, 0, nullptr);
    CHECK(access_handle != nullptr);
    DWORD cut = WaitForSingleObject(g_cut_reached, CUT_WAIT_MS);
    CHECK(cut == WAIT_OBJECT_0);
    CHECK(g_cut_timed_out == 0);

    // Work handed to the queues after the cut: 32 alternating ordinary and reserved submissions. None is
    // in the snapshot the access took, so none may extend its wait. The ones on the page's own queue stay
    // behind its gate (they cannot complete while the access is cut); the second queue's run at once.
    for (u32 i = 0; i < 32; i++) {
        if (i & 1u) {
            u64 number = gpu_queue_reserve(slot_b);
            CHECK(number != 0);
            gpu_queue_execute_reserved(queue_b, slot_b, number, 0, nullptr);
        } else {
            CHECK(gpu_queue_execute(queue, slot, 0, nullptr) != 0);
        }
    }

    // (a) Unrelated work on another queue runs to completion while the CPU access is cut: the handoff
    //     is per-cut, not process wide.
    CHECK(record_copy(&recorder_b, scratch, 0, upload_b, sizeof(unrelated)));
    {
        ID3D12CommandList* lists[] = {recorder_b.list};
        u64 b0 = gpu_queue_execute(queue_b, slot_b, 1, lists);
        gpu_queue_wait(slot_b, b0);
        CHECK(gpu_queue_completed(slot_b) >= b0);
    }

    // (b) Newer non-conflicting work handed after the cut, held behind its gate until the CPU access
    //     returns: it must not extend the wait for the page's writers.
    CHECK(SUCCEEDED(queue_b->Wait(gate_late, 1)));
    CHECK(record_copy(&recorder_b, scratch, 0, upload_b, sizeof(unrelated)));
    u64 b1 = 0;
    {
        ID3D12CommandList* lists[] = {recorder_b.list};
        b1 = gpu_queue_execute(queue_b, slot_b, 1, lists);
    }
    CHECK(gpu_queue_executed(slot_b, generation_b, b1));
    CHECK(gpu_queue_completed(slot_b) < b1);

    // (c) The prepared conflicting write is launched now: it blocks behind the admission and must not be
    //     granted while the page is the CPU access's.
    HANDLE writer_handle = CreateThread(nullptr, 0, conflicting_writer_thread, &writer, 0, nullptr);
    CHECK(writer_handle != nullptr);
    CHECK(WaitForSingleObject(writer.entered, CUT_WAIT_MS) == WAIT_OBJECT_0);
    CHECK(writer.entered_flag == 1);
    CHECK(writer.granted == 0);

    // Let the pre-boundary write run and let the cut go: the access waits for its writers, copies back
    // and hands the page over.
    CHECK(SUCCEEDED(gate_write->Signal(1)));
    SetEvent(g_cut_release);
    CHECK(WaitForSingleObject(access.done, CUT_WAIT_MS) == WAIT_OBJECT_0);
    CHECK(WaitForSingleObject(access_handle, CUT_WAIT_MS) == WAIT_OBJECT_0);
    CloseHandle(access_handle);
    CloseHandle(access.done);

    // The access was proven done for the pre-boundary write, and the conflicting write was still held out
    // of it by the admission (checked before the release, above).
    CHECK(gpu_queue_completed(slot) >= pre_number);
    // The newer non-conflicting work is still pending: it was never part of the page's wait.
    CHECK(gpu_queue_completed(slot_b) < b1);

    // Now the admission lets the conflicting write in, after the handoff.
    CHECK(WaitForSingleObject(writer_handle, CUT_WAIT_MS) == WAIT_OBJECT_0);
    CloseHandle(writer_handle);
    CloseHandle(writer.entered);
    CHECK(writer.granted == 1);
    CHECK(writer.number > pre_number);
    gpu_queue_wait(slot, writer.number);
    CHECK(gpu_queue_completed(slot) >= writer.number);

    // The newer non-conflicting work finishes once its gate opens (after the CPU access returned).
    CHECK(SUCCEEDED(gate_late->Signal(1)));
    gpu_queue_wait(slot_b, b1);
    CHECK(gpu_queue_completed(slot_b) >= b1);

    // No submission of ours between: the page is taken again only by the conflicting write's own
    // GpuPtWriter pending flush, so this access copies back once more. It finds the pre-boundary write's
    // dword, the conflicting write's next to it, and everything else in the page unmoved.
    CHECK(((volatile u32*)base)[0] == 0xDEADBEEFu);
    CHECK(((volatile u32*)base)[1] == 0xFEEDFACEu);
    CHECK(*(volatile u32*)(base + 8) == 0xCAFEBABEu);
    CHECK(*(volatile u32*)(base + 3 * PAGE_BYTES) == 0xDEADBEEFu);
    CHECK(*(volatile u32*)(base + 3 * PAGE_BYTES + 4) == 0xFEEDFACEu);
    CHECK(*(volatile u32*)(base + WRITE_BYTES) == untouched);

    gpu_page_tables_usage(&usage);
    CHECK(usage.downloads == 4);

    // The take-shadow validation ran on these real waits (this cut waited on writers) and saw the
    // frame's lifetime unchanged, its tile owned by its key, and all write/taken masks consistent.
    CHECK(usage.waits_checked > 0);
    CHECK(usage.stale_generations == 0);
    CHECK(usage.owner_mismatches == 0);
    CHECK(usage.mask_mismatches == 0);

    // --- 3. zero snapshots share one page ------------------------------------------------------------

    // Two pages of their own, zeroed by the title: their copy backs read zeros, which need no buffer.
    memset(base + PAGE_BYTES, 0, PAGE_BYTES);
    memset(base + 2 * PAGE_BYTES, 0, PAGE_BYTES);
    GpuAddress zero_a = {}, zero_b = {};
    bool zero_pt_a = false, zero_pt_b = false;
    CHECK(gpu_translate((u64)(base + PAGE_BYTES), PAGE_BYTES, GPU_WRITE, &zero_a, &zero_pt_a));
    CHECK(gpu_translate((u64)(base + 2 * PAGE_BYTES), PAGE_BYTES, GPU_WRITE, &zero_b, &zero_pt_b));
    CHECK(zero_pt_a && zero_pt_b);
    PageTableUsage before_zero = {};
    gpu_page_tables_usage(&before_zero);

    // Uploaded (zeros) and taken, then copied back as zeros by the CPU accesses.
    gpu_page_tables_submit(queue);
    mem_flush_taken_pages(base + PAGE_BYTES, PAGE_BYTES);
    mem_flush_taken_pages(base + 2 * PAGE_BYTES, PAGE_BYTES);
    PageTableUsage zeroed = {};
    gpu_page_tables_usage(&zeroed);
    CHECK(zeroed.snapshots == before_zero.snapshots + 2);
    CHECK(zeroed.snapshot_zero == before_zero.snapshot_zero + 2);
    CHECK(zeroed.snapshot_backing == before_zero.snapshot_backing);

    // The title writes one dword of one cleared page: that page alone gets a buffer, zero-filled, and
    // only the dword goes up. The other page keeps sharing the zero page.
    *(volatile u32*)(base + PAGE_BYTES + 16) = 0x11223344u;
    gpu_page_tables_submit(queue);
    PageTableUsage partial = {};
    gpu_page_tables_usage(&partial);
    CHECK(partial.snapshot_zero == zeroed.snapshot_zero - 1);
    CHECK(partial.snapshot_backing == zeroed.snapshot_backing + 1);
    CHECK(partial.snapshots == zeroed.snapshots);
    CHECK(partial.snapshot_spare == zeroed.snapshot_spare);

    // GPU work wrote nothing: the copy back is the dword the CPU wrote, zeros elsewhere.
    CHECK(*(volatile u32*)(base + PAGE_BYTES + 16) == 0x11223344u);
    CHECK(*(volatile u32*)(base + PAGE_BYTES) == 0);
    CHECK(*(volatile u32*)(base + PAGE_BYTES + 64) == 0);
    // The other page is still the shared zero page, and still reads zeros.
    CHECK(*(volatile u32*)(base + 2 * PAGE_BYTES) == 0);
    PageTableUsage isolated = {};
    gpu_page_tables_usage(&isolated);
    CHECK(isolated.snapshot_zero == partial.snapshot_zero);
    CHECK(isolated.snapshot_backing == partial.snapshot_backing);

    // A GPU write makes the cleared page's copy back nonzero: a buffer it must have. Writing zeros over
    // it gives that buffer back to the shared page, not to the spare cache.
    u32 nonzero = 0xA5A5A5A5u, cleared = 0;
    ID3D12Resource* upload_nz = make_upload(device, sizeof(nonzero), &nonzero);
    ID3D12Resource* upload_zero = make_upload(device, sizeof(cleared), &cleared);
    CHECK(upload_nz != nullptr);
    CHECK(upload_zero != nullptr);
    if (upload_nz && upload_zero) {
        gpu_page_tables_submit(queue);
        u64 nz_number = gpu_write(allocator, list, queue, slot, zero_b, upload_nz, sizeof(nonzero));
        CHECK(((volatile u32*)(base + 2 * PAGE_BYTES))[0] == 0xA5A5A5A5u);
        gpu_queue_wait(slot, nz_number);
        upload_nz->Release();
        PageTableUsage written = {};
        gpu_page_tables_usage(&written);
        CHECK(written.snapshot_zero == isolated.snapshot_zero - 1);
        CHECK(written.snapshot_backing == isolated.snapshot_backing + 1);

        gpu_page_tables_submit(queue);
        u64 zero_number = gpu_write(allocator, list, queue, slot, zero_b, upload_zero, sizeof(cleared));
        CHECK(((volatile u32*)(base + 2 * PAGE_BYTES))[0] == 0);
        gpu_queue_wait(slot, zero_number);
        upload_zero->Release();
        PageTableUsage recleared = {};
        gpu_page_tables_usage(&recleared);
        CHECK(recleared.snapshot_zero == written.snapshot_zero + 1);
        CHECK(recleared.snapshot_backing == written.snapshot_backing - 1);
        CHECK(recleared.snapshot_spare == written.snapshot_spare);
    } else {
        if (upload_nz)
            upload_nz->Release();
        if (upload_zero)
            upload_zero->Release();
    }
    // The zero page's contents stayed the CPU's: neither page lost a dword to the other.
    CHECK(*(volatile u32*)(base + PAGE_BYTES + 16) == 0x11223344u);

    // --- mixed read runs -----------------------------------------------------------------------------

    // Deferred zero reads run after the zero-snapshot counts above and before the mixed read runs.
    run_deferred_zero_reads(device, queue, slot, allocator, list);

    // After the zero-snapshot section, so its exact snapshot counts stand as measured above.
    run_mixed_read_runs(device, queue, slot, allocator, list);
    run_window_only_read_runs(device, queue, slot, allocator, list);
    run_frame_read_pack(device, queue, slot, allocator, list);
    run_released_section_route(device, queue, slot, allocator, list);
    // Last: eager units exist from here on, which the cases above don't expect.
    gpu_directory_init();
    gpu_eager_init();
    run_partial_reach(device, queue, slot, allocator, list);
    run_partial_reach_taken(device, queue, slot, allocator, list);
    run_partial_zero_copyback(device, queue, slot, allocator, list, 2, false);
    run_partial_zero_copyback(device, queue, slot, allocator, list, 15, false);
    run_partial_zero_copyback(device, queue, slot, allocator, list, 0, true);
    run_bounded_list_translations(device, queue, slot, allocator, list);
    run_fine_watches(device, queue, slot, allocator, list);
    run_fine_watches_taken_eager(device, queue, slot, allocator, list);
    run_coverage_epochs(device, queue, slot, allocator, list);
    run_device_written_pages(device, queue, slot, allocator, list);
    run_parallel_submissions(device);
    test_global_order(device, queue, slot);
    test_retirement_batches(device, queue, slot);
    test_upload_retirement(device, queue, slot);

    // The page tables' tiles are the only domain this test allocates, and the class's live/pending
    // split adds up to its used tiles.
    GpuTilePoolStats handoff = {};
    gpu_tiles_pool_stats(&handoff);
    CHECK(handoff.live[GPU_TILE_DOMAIN_PT] > 0);
    CHECK(handoff.live[GPU_TILE_DOMAIN_TARGET] == 0);
    CHECK(handoff.live[GPU_TILE_DOMAIN_SLOT] == 0);
    CHECK(handoff.live[GPU_TILE_DOMAIN_TEXTURE] == 0);
    CHECK(tile_domains_conserve(&handoff));

    // --- gated page-table upload bursts --------------------------------------------------------------

    // Below the list ceiling the submitting thread never waits for the gated queue; past it, it waits
    // (the pool stops growing) and goes on once the gate opens. Either way every page comes back whole.
    u32 max_lists = 0;
    on_taken_test_pt_lists(&max_lists);
    // Not every flush of the burst takes a list of its own: twice the ceiling in pages is sure to reach it.
    CHECK(2 * max_lists <= BURST_PAGES_MAX);
    if (!run_pt_burst(device, queue, limits, BURST_PAGES, false))
        return 1;
    if (!run_pt_burst(device, queue, limits, BURST_PAGES_MAX, true))
        return 1;
    CHECK(on_taken_test_pt_lists(nullptr) <= max_lists);

    test_replay_prefix(device);
    console_command_allocator_init();
    console_command_list_init();
    test_dynamic_state(device);
    test_rt_builds(device, queue, slot, queue_b, slot_b);

    // --- removal ------------------------------------------------------------------------------------

    // A removed device completes every fence to UINT64_MAX, which the gate must report as removal, not
    // as the work being done (a non-blocking wait, so this can't hang).
    GpuRetirePoint point = {};
    gpu_handed_point(&point);
    CHECK(gpu_retire_point_wait(point, GetTickCount64() + WAIT_MS) == GpuWaitResult::Complete);
    // Leave the slots before removing the device: unregistering drains the queue, so it can't wait on a
    // removed fence. The page tables' own queue stays registered and holds the work the proof needs.
    gpu_queue_unregister(slot_b);
    gpu_queue_unregister(slot);
    gpu_wait_idle();
    // A reservation that was never handed to the driver cannot have completed.
    // Removal must not free either FIFO's references as if the fence had passed.
    ID3D12Resource* pending = make_default(device, 4096);
    if (!pending)
        FATAL("cannot create removal test resource");
    u64 reserved = gpu_queue_reserve(gpu_tile_queue_slot());
    pending->AddRef();
    gpu_retire_upload_sources(&pending, 1, reserved);
    gpu_retire(pending);
    device->RemoveDevice();
    gpu_wait_idle();
    CHECK(on_taken_test_retired_objects() == 1);
    CHECK(on_taken_test_upload_holds() == 1);
    // The removal report runs on the same device (device_only still has one): it logs the DRED query
    // results before the breadcrumb scan, so the output shows whether they answered or were empty.
    CHECK(gpu_device_lost(DXGI_ERROR_DEVICE_REMOVED));
    GpuRetirePoint removed_point = {};
    gpu_handed_point(&removed_point);
    CHECK(gpu_retire_point_wait(removed_point, GetTickCount64() + WAIT_MS) == GpuWaitResult::Removed);
    CHECK(!gpu_retire_point_reached(removed_point));

    free_recorder(&recorder_w);
    free_recorder(&recorder_b);
    upload_b->Release();
    scratch->Release();
    upload_pre->Release();
    upload_late->Release();
    gate_write->Release();
    gate_late->Release();
    upload->Release();
    upload2->Release();
    list->Release();
    allocator->Release();
    queue_b->Release();
    queue->Release();
    CloseHandle(g_cut_reached);
    CloseHandle(g_cut_release);

    printf("on_taken: %s (%d failures)\n", g_failures ? "FAILED" : "passed", g_failures);
    return g_failures;
}
