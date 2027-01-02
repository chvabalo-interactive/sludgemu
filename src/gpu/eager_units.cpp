#include "gpu/eager_units.h"
#include "gpu/pix_events.h"

#include <bit>
#include <intrin.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "gpu/address_directory.h"
#include "shader/translate.h"
#include "shaders/eager_flush_cs.h"
#include "shaders/eager_mark_cs.h"
#include "shaders/eager_sync_cs.h"

// The shaders' copies of the layout (src/CMakeLists.txt, EAGER_DEFINES).
static_assert(SHADER_EAGER_SUMMARY_OFFSET == 1056768 && SHADER_EAGER_BITS_OFFSET == 1064960 &&
                  SHADER_EAGER_SLOT_BITS_BYTES == 2048 && SHADER_EAGER_GRANULES_OFFSET == 4096 &&
                  SHADER_EAGER_BLOCKS_OFFSET == 8192 && SHADER_DIRECTORY_BLOCK_BYTES == 131072 &&
                  GPU_EAGER_SLOTS == 1536u,
              "the eager layout changed: update EAGER_DEFINES in src/CMakeLists.txt");

// Root parameters of cs_flush and cs_sync (PASS_SIGNATURE in gpu/shaders/eager.hlsl), and of cs_mark's.
#define ROOT_LIST      1 // SRV
#define ROOT_EAGER     2
#define ROOT_SNAPSHOTS 3
#define MARK_PARAMS    0 // three constants
#define MARK_EAGER     1

// Slots that can be live at once: each has a snapshot of its page in video memory (64 KiB), what the tile
// and title memory last agreed on (see cs_sync). The translator's tables could name more.
#define LIVE_SLOTS     GPU_EAGER_SLOTS
#define SNAPSHOT_BYTES 65536u
static_assert(LIVE_SLOTS <= SHADER_EAGER_SLOTS, "live slots are slots the tables can name");

// cs_flush's t0: a dword per slot (non-zero while live), followed by the live high watermark at LIVE_SLOTS.
#define INFO_BYTES       ((LIVE_SLOTS + 1u) * 4u)
// One cs_sync group per selected 4 KiB, packed as slot:27, fill:1, part:4.
static_assert(LIVE_SLOTS * 16 <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION);

#define GRANULE_ENTRIES (SHADER_DIRECTORY_GRANULES + 1)
#define BLOCK_ENTRIES   (SHADER_DIRECTORY_BLOCK_BYTES / 4)
#define CHUNKS          32u
#define CHUNK_ENTRIES   (BLOCK_ENTRIES / CHUNKS)

// A slot's life: taken (gpu_eager_add) -> its bits cleared, snapshot seeded, info and entry put up by the
// next gpu_eager_record -> synced once the work handed before it was taken is done (`settle`), which may
// have written the tile without noting it -> removed (gpu_eager_remove): info and entry taken down, bits cleared by the next
// record, which takes `freed` -> free once `freed` is reached (no work handed before the entry went
// down still runs). The flush pass finds slots by their info (zero: none), so a slot is live to it only
// while its bits and views are its own: info up after its bits are cleared (its views are written when it is
// taken, free slots' views are no GPU work's), down before it is reused.
struct Slot {
    u64 page;             // title address of the page, 0 where free
    u64 used;             // GetTickCount64 when it was taken or last asked to merge
    u32 info;             // 1 while live, 0 once removed
    ID3D12Resource* hold; // a reference on the window's buffer, or null
    u32* seed;            // what the snapshot starts as (SNAPSHOT_BYTES), until it goes up
    bool settling;        // synced once `settle` is reached
    GpuRetirePoint settle;
    u16 reach;            // the 4 KiB parts of the page the tile is kept current for (a bit each)
    u16 parts;            // of those, the parts the next sync covers (while in `syncs`)
    u16 fills;            // and the parts it fills from title memory: they just joined the reach, and the
                          // tile and the snapshot hold nothing of them yet
    bool retiring;        // removed, not free yet
    bool point_taken;     // `freed` was taken
    GpuRetirePoint freed;
};

static struct {
    SRWLOCK lock;
    bool ready;
    ID3D12RootSignature* signature; // cs_flush's and cs_sync's
    ID3D12RootSignature* mark_signature;
    ID3D12DescriptorHeap* heap; // per slot: its tile, then its page of title memory (raw views)
    D3D12_CPU_DESCRIPTOR_HANDLE heap_cpu;
    u32 descriptor_size;
    ID3D12PipelineState* flush;
    ID3D12PipelineState* sync;
    ID3D12PipelineState* mark;
    ID3D12Resource* eager;           // the miss record's buffer
    u64 eager_address;
    ID3D12Resource* info; // the slots' info as the flush pass reads it (put up by gpu_eager_record)
    ID3D12Resource* zeros; // upload heap: SHADER_EAGER_SLOT_BITS_BYTES of zeros
    ID3D12Resource* snapshots; // LIVE_SLOTS x SNAPSHOT_BYTES
    u64 snapshots_address;
    Slot slots[LIVE_SLOTS];
    u32 high; // slots below it are live or retiring
    volatile long live;
    bool stopped; // gpu_eager_stop
    bool info_dirty;
    // The CPU's copy of the tables, with what changed since the last upload.
    u32 granules[GRANULE_ENTRIES];
    bool granules_dirty;
    u32* blocks[SHADER_EAGER_BLOCKS]; // block 0 stays all zeros (never allocated)
    u32 block_count;
    u32 dirty[SHADER_EAGER_BLOCKS]; // per block, a bit per chunk of CHUNK_ENTRIES entries
    // Until the next record: slots whose bits go to zero (taken or removed), slots to sync.
    u32 clears[LIVE_SLOTS];
    u32 clear_count;
    u32 syncs[LIVE_SLOTS];
    u32 sync_count;
    bool synced[LIVE_SLOTS]; // in `syncs`
    EagerStats stats;
} g_eager = {SRWLOCK_INIT};

static ID3D12Resource* make_buffer(D3D12_HEAP_TYPE type, u64 size, const char* name) {
    D3D12_HEAP_PROPERTIES heap = {type};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = type == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                                 : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* buffer = nullptr;
    // Committed resources start zeroed.
    if (FAILED(gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                      D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                      nullptr, IID_PPV_ARGS(&buffer))))
        return nullptr;
    gpu_set_name(buffer, "%s", name);
    return buffer;
}

static ID3D12PipelineState* make_pipeline(ID3D12RootSignature* signature, const void* code, size_t size) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = signature;
    d.CS = {code, size};
    ID3D12PipelineState* pso = nullptr;
    return SUCCEEDED(gpu_device()->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso))) ? pso : nullptr;
}

void gpu_eager_init() {
    ID3D12Device13* device = gpu_device();
    g_eager.eager = gpu_directory_misses_buffer();
    if (!device || !g_eager.eager || g_eager.ready)
        return;
    HRESULT hr = device->CreateRootSignature(0, k_eager_flush_cs, sizeof(k_eager_flush_cs),
                                             IID_PPV_ARGS(&g_eager.signature));
    if (SUCCEEDED(hr))
        hr = device->CreateRootSignature(0, k_eager_mark_cs, sizeof(k_eager_mark_cs),
                                         IID_PPV_ARGS(&g_eager.mark_signature));
    if (SUCCEEDED(hr)) {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2 * LIVE_SLOTS,
                                         D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        hr = device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_eager.heap));
    }
    if (SUCCEEDED(hr)) {
        g_eager.heap_cpu = g_eager.heap->GetCPUDescriptorHandleForHeapStart();
        g_eager.descriptor_size = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        gpu_set_name(g_eager.heap, "eager units: views");
        g_eager.flush = make_pipeline(g_eager.signature, k_eager_flush_cs, sizeof(k_eager_flush_cs));
        g_eager.sync = make_pipeline(g_eager.signature, k_eager_sync_cs, sizeof(k_eager_sync_cs));
        g_eager.mark = make_pipeline(g_eager.mark_signature, k_eager_mark_cs, sizeof(k_eager_mark_cs));
    }
    g_eager.info = make_buffer(D3D12_HEAP_TYPE_DEFAULT, INFO_BYTES, "eager units: slots");
    g_eager.zeros = make_buffer(D3D12_HEAP_TYPE_UPLOAD, SHADER_EAGER_SLOT_BITS_BYTES, "eager units: zeros");
    g_eager.snapshots =
        make_buffer(D3D12_HEAP_TYPE_DEFAULT, (u64)LIVE_SLOTS * SNAPSHOT_BYTES, "eager units: snapshots");
    void* zeros = nullptr;
    if (FAILED(hr) || !g_eager.flush || !g_eager.sync || !g_eager.mark || !g_eager.info || !g_eager.zeros ||
        !g_eager.snapshots || FAILED(g_eager.zeros->Map(0, nullptr, &zeros))) {
        LOG_W("gpu",
              "eager units: cannot make the passes (0x%08lx); pages the CPU keeps reaching stay copied "
              "back when it does",
              (unsigned long)hr);
        return;
    }
    memset(zeros, 0, SHADER_EAGER_SLOT_BITS_BYTES);
    g_eager.eager_address = g_eager.eager->GetGPUVirtualAddress();
    g_eager.snapshots_address = g_eager.snapshots->GetGPUVirtualAddress();
    g_eager.block_count = 1;
    g_eager.ready = true;
}

bool gpu_eager_available() {
    return g_eager.ready;
}

// The block of eager entries of `granule`, made if `make` and there is none; 0 if none. Lock held.
static u32 block_of(u32 granule, bool make) {
    if (g_eager.granules[granule] || !make)
        return g_eager.granules[granule];
    if (g_eager.block_count == SHADER_EAGER_BLOCKS)
        return 0;
    u32* entries = (u32*)calloc(BLOCK_ENTRIES, sizeof(u32));
    if (!entries)
        return 0;
    u32 b = g_eager.block_count++;
    g_eager.blocks[b] = entries;
    g_eager.dirty[b] = ~0u;
    g_eager.granules[granule] = b;
    g_eager.granules_dirty = true;
    return b;
}

static void set_entry(u64 page, u32 value) {
    u32 b = block_of((u32)(page >> SHADER_DIRECTORY_GRANULE_SHIFT), value != 0);
    if (!b)
        return;
    u32 index = (u32)((page >> SHADER_DIRECTORY_PAGE_SHIFT) & (BLOCK_ENTRIES - 1));
    g_eager.blocks[b][index] = value;
    g_eager.dirty[b] |= 1u << (index / CHUNK_ENTRIES);
}

// Slots removed whose work is done become free. Lock held.
static void retire_slots() {
    for (u32 s = 0; s < g_eager.high; s++) {
        Slot& slot = g_eager.slots[s];
        if (!slot.retiring || !slot.point_taken || !gpu_retire_point_reached(slot.freed))
            continue;
        if (slot.hold)
            slot.hold->Release();
        free(slot.seed);
        slot = {};
    }
    while (g_eager.high > 0 && !g_eager.slots[g_eager.high - 1].page &&
           !g_eager.slots[g_eager.high - 1].retiring)
        g_eager.high--;
}

// Writes view `index` of the heap: a raw view of the page at `offset` in `buffer`. Lock held.
static void write_view(u32 index, ID3D12Resource* buffer, u64 offset) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    d.Buffer.FirstElement = offset / 4;
    d.Buffer.NumElements = SNAPSHOT_BYTES / 4;
    d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    D3D12_CPU_DESCRIPTOR_HANDLE at = g_eager.heap_cpu;
    at.ptr += (u64)index * g_eager.descriptor_size;
    gpu_device()->CreateUnorderedAccessView(buffer, nullptr, &d, at);
}

u32 gpu_eager_add(u64 page, ID3D12Resource* tile, u64 tile_offset, ID3D12Resource* window, u64 window_offset,
                  ID3D12Resource* hold, const void* contents, u16 reach) {
    u32* seed = (u32*)malloc(SNAPSHOT_BYTES);
    if (!g_eager.ready || (page >> SHADER_DIRECTORY_GRANULE_SHIFT) >= SHADER_DIRECTORY_GRANULES || !tile ||
        !window || !seed) {
        free(seed);
        if (hold)
            hold->Release();
        return 0;
    }
    memcpy(seed, contents, SNAPSHOT_BYTES);
    AcquireSRWLockExclusive(&g_eager.lock);
    retire_slots();
    if (g_eager.stopped) {
        ReleaseSRWLockExclusive(&g_eager.lock);
        free(seed);
        if (hold)
            hold->Release();
        return 0;
    }
    u32 s = 0;
    while (s < g_eager.high && (g_eager.slots[s].page || g_eager.slots[s].retiring))
        s++;
    if (s == LIVE_SLOTS || !block_of((u32)(page >> SHADER_DIRECTORY_GRANULE_SHIFT), true)) {
        ReleaseSRWLockExclusive(&g_eager.lock);
        free(seed);
        if (hold)
            hold->Release();
        return 0;
    }
    if (s == g_eager.high)
        g_eager.high++;
    Slot& slot = g_eager.slots[s];
    slot = {};
    slot.page = page;
    slot.used = GetTickCount64();
    slot.hold = hold;
    slot.seed = seed;
    slot.reach = reach;
    // Work handed until now may write the tile without noting it (the entry isn't up yet): once it is
    // done, a sync carries what it wrote.
    slot.settling = true;
    gpu_handed_point(&slot.settle);
    // Free since no work handed before its last removal runs, and live to the flush pass only once its info
    // goes up: no GPU work reads the slot's views now.
    write_view(2 * s, tile, tile_offset);
    write_view(2 * s + 1, window, window_offset);
    slot.info = 1;
    g_eager.clears[g_eager.clear_count++] = s;
    g_eager.info_dirty = true;
    set_entry(page, s + 1);
    InterlockedIncrement(&g_eager.live);
    g_eager.stats.added++;
    ReleaseSRWLockExclusive(&g_eager.lock);
    return s + 1;
}

u32 gpu_eager_stop(u64* pages, u32 max) {
    AcquireSRWLockExclusive(&g_eager.lock);
    g_eager.stopped = true;
    u32 n = 0;
    for (u32 s = 0; s < g_eager.high && n < max; s++)
        if (g_eager.slots[s].page)
            pages[n++] = g_eager.slots[s].page;
    ReleaseSRWLockExclusive(&g_eager.lock);
    return n;
}

void gpu_eager_remove(u32 slot) {
    if (slot >= LIVE_SLOTS)
        return;
    AcquireSRWLockExclusive(&g_eager.lock);
    Slot& s = g_eager.slots[slot];
    if (s.page && !s.retiring) {
        set_entry(s.page, 0);
        s.info = 0;
        s.page = 0;
        s.retiring = true;
        s.point_taken = false;
        // A sync still waiting finds the slot gone (see gpu_eager_record); its bits go to zero.
        g_eager.clears[g_eager.clear_count++] = slot;
        free(s.seed);
        s.seed = nullptr;
        s.settling = false;
        g_eager.info_dirty = true;
        InterlockedDecrement(&g_eager.live);
        g_eager.stats.removed++;
    }
    ReleaseSRWLockExclusive(&g_eager.lock);
}

// The next record syncs `parts` of the slot's page and fills `fills` from title memory (more, if asked for
// again meanwhile). Only parts of its reach: the tile holds nothing current elsewhere, which a sync would
// put over title memory. Lock held.
static void queue_sync(u32 slot, u16 parts, u16 fills = 0) {
    Slot& s = g_eager.slots[slot];
    parts &= s.reach;
    fills &= s.reach;
    if (!s.page || !(parts | fills))
        return;
    s.parts |= parts;
    s.fills |= fills;
    if (!g_eager.synced[slot]) {
        g_eager.synced[slot] = true;
        g_eager.syncs[g_eager.sync_count++] = slot;
    }
}

void gpu_eager_merge(u32 slot, u16 parts) {
    if (slot >= LIVE_SLOTS)
        return;
    AcquireSRWLockExclusive(&g_eager.lock);
    g_eager.slots[slot].used = GetTickCount64();
    queue_sync(slot, parts);
    ReleaseSRWLockExclusive(&g_eager.lock);
}

void gpu_eager_reach(u32 slot, u16 reach) {
    if (slot >= LIVE_SLOTS)
        return;
    AcquireSRWLockExclusive(&g_eager.lock);
    Slot& s = g_eager.slots[slot];
    u16 grown = (u16)(reach & ~s.reach);
    if (s.page && grown) {
        // GPU work never wrote the new parts (it stays within the reach): title memory holds them, and
        // goes to the tile and the snapshot as it is, whatever either held there.
        s.reach |= grown;
        queue_sync(slot, 0, grown);
    }
    ReleaseSRWLockExclusive(&g_eager.lock);
}

u64 gpu_eager_idle_page(u32 idle_ms) {
    u64 page = 0;
    AcquireSRWLockExclusive(&g_eager.lock);
    u64 oldest = GetTickCount64() - idle_ms;
    // Slots given up already are free soon: they don't make another page go.
    bool crowded = (u32)g_eager.live + GPU_EAGER_SPARE > LIVE_SLOTS;
    for (u32 s = 0; s < g_eager.high && crowded; s++) {
        const Slot& slot = g_eager.slots[s];
        if (slot.page && slot.used <= oldest) {
            oldest = slot.used;
            page = slot.page;
        }
    }
    ReleaseSRWLockExclusive(&g_eager.lock);
    return page;
}

// Slots whose work handed before they were taken is done get their sync. Lock held.
static void settle_slots() {
    for (u32 s = 0; s < g_eager.high; s++) {
        Slot& slot = g_eager.slots[s];
        if (slot.settling && !slot.seed && gpu_retire_point_reached(slot.settle)) {
            slot.settling = false;
            queue_sync(s, slot.reach);
        }
    }
}

bool gpu_eager_pending() {
    if (!g_eager.ready)
        return false;
    AcquireSRWLockExclusive(&g_eager.lock);
    settle_slots();
    bool pending = g_eager.granules_dirty || g_eager.info_dirty || g_eager.clear_count || g_eager.sync_count;
    for (u32 b = 1; b < g_eager.block_count && !pending; b++)
        pending = g_eager.dirty[b] != 0;
    for (u32 s = 0; s < g_eager.high && !pending; s++)
        pending = g_eager.slots[s].seed != nullptr;
    ReleaseSRWLockExclusive(&g_eager.lock);
    return pending;
}

static void global_barrier(ID3D12GraphicsCommandList7* list, D3D12_BARRIER_SYNC sync_before,
                           D3D12_BARRIER_ACCESS access_before, D3D12_BARRIER_SYNC sync_after,
                           D3D12_BARRIER_ACCESS access_after) {
    D3D12_GLOBAL_BARRIER b = {sync_before, sync_after, access_before, access_after};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_GLOBAL, 1};
    group.pGlobalBarriers = &b;
    list->Barrier(1, &group);
}

bool gpu_eager_record(ID3D12GraphicsCommandList* list, GpuRing* staging) {
    if (!g_eager.ready)
        return false;
    ID3D12GraphicsCommandList7* l7 = nullptr;
    if (FAILED(list->QueryInterface(IID_PPV_ARGS(&l7))))
        return false;
    AcquireSRWLockExclusive(&g_eager.lock);
    settle_slots();
    // Syncs of slots removed since they were asked for are dropped.
    u32 syncs = 0, groups = 0, seeds = 0;
    for (u32 i = 0; i < g_eager.sync_count; i++) {
        u32 slot = g_eager.syncs[i];
        g_eager.synced[slot] = false;
        Slot& s = g_eager.slots[slot];
        if (s.page) {
            g_eager.syncs[syncs++] = slot;
            groups += std::popcount((u32)s.parts | s.fills);
        } else
            s.parts = s.fills = 0;
    }
    for (u32 s = 0; s < g_eager.high; s++)
        seeds += g_eager.slots[s].seed != nullptr;
    u64 bytes = (g_eager.info_dirty ? INFO_BYTES : 0) + (g_eager.granules_dirty ? GRANULE_ENTRIES * 4 : 0) +
                (u64)seeds * SNAPSHOT_BYTES;
    for (u32 b = 1; b < g_eager.block_count; b++)
        for (u32 c = 0; c < CHUNKS; c++)
            bytes += (g_eager.dirty[b] >> c & 1) ? CHUNK_ENTRIES * 4 : 0;
    bytes = ALIGN_UP(bytes, 256) + groups * sizeof(u32);
    bool any = bytes > 0 || g_eager.clear_count;
    u64 at = 0;
    if (!any || !gpu_ring_alloc(staging, bytes ? bytes : 256, 256, &at)) {
        g_eager.sync_count = 0;
        for (u32 i = 0; i < syncs; i++) // asked for again (the parts stay noted on the slot)
            queue_sync(g_eager.syncs[i], g_eager.slots[g_eager.syncs[i]].parts,
                       g_eager.slots[g_eager.syncs[i]].fills);
        ReleaseSRWLockExclusive(&g_eager.lock);
        l7->Release();
        return false;
    }
    // Bits of slots taken or removed go to zero; then the info telling the flush pass which slots are live.
    // In that order, with a barrier between: a flush on another queue never pairs a live slot with bits
    // that aren't its own.
    for (u32 i = 0; i < g_eager.clear_count; i++) {
        u32 s = g_eager.clears[i];
        l7->CopyBufferRegion(g_eager.eager, SHADER_EAGER_BITS_OFFSET + (u64)s * SHADER_EAGER_SLOT_BITS_BYTES,
                             g_eager.zeros, 0, SHADER_EAGER_SLOT_BITS_BYTES);
        l7->CopyBufferRegion(g_eager.eager, SHADER_EAGER_SUMMARY_OFFSET + (u64)s * 4, g_eager.zeros, 0, 4);
    }
    if (g_eager.clear_count)
        global_barrier(l7, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_SYNC_COPY,
                       D3D12_BARRIER_ACCESS_COPY_DEST);
    g_eager.clear_count = 0;
    u64 pos = at;
    // New slots' snapshots: what title memory held when they were taken (the tile copied back).
    for (u32 s = 0; s < g_eager.high; s++) {
        Slot& slot = g_eager.slots[s];
        if (!slot.seed)
            continue;
        memcpy(staging->mapped + pos, slot.seed, SNAPSHOT_BYTES);
        l7->CopyBufferRegion(g_eager.snapshots, (u64)s * SNAPSHOT_BYTES, staging->buffer, pos, SNAPSHOT_BYTES);
        pos += SNAPSHOT_BYTES;
        free(slot.seed);
        slot.seed = nullptr;
    }
    if (g_eager.info_dirty) {
        u32* info = (u32*)(staging->mapped + pos);
        memset(info, 0, INFO_BYTES);
        u32 live_high = 0;
        for (u32 s = 0; s < g_eager.high; s++) {
            info[s] = g_eager.slots[s].info;
            if (info[s])
                live_high = s + 1;
        }
        info[LIVE_SLOTS] = live_high;
        l7->CopyBufferRegion(g_eager.info, 0, staging->buffer, pos, INFO_BYTES);
        pos += INFO_BYTES;
        g_eager.info_dirty = false;
    }
    if (g_eager.granules_dirty) {
        memcpy(staging->mapped + pos, g_eager.granules, GRANULE_ENTRIES * 4);
        l7->CopyBufferRegion(g_eager.eager, SHADER_EAGER_GRANULES_OFFSET, staging->buffer, pos,
                             GRANULE_ENTRIES * 4);
        pos += GRANULE_ENTRIES * 4;
        g_eager.granules_dirty = false;
    }
    for (u32 b = 1; b < g_eager.block_count; b++) {
        for (u32 c = 0; c < CHUNKS; c++) {
            if (!(g_eager.dirty[b] >> c & 1))
                continue;
            memcpy(staging->mapped + pos, &g_eager.blocks[b][c * CHUNK_ENTRIES], CHUNK_ENTRIES * 4);
            l7->CopyBufferRegion(g_eager.eager,
                                 SHADER_EAGER_BLOCKS_OFFSET + (u64)b * SHADER_DIRECTORY_BLOCK_BYTES +
                                     (u64)c * CHUNK_ENTRIES * 4,
                                 staging->buffer, pos, CHUNK_ENTRIES * 4);
            pos += CHUNK_ENTRIES * 4;
        }
        g_eager.dirty[b] = 0;
    }
    // Removed slots: no submission handed after this list sees their entries or info.
    for (u32 s = 0; s < g_eager.high; s++) {
        Slot& slot = g_eager.slots[s];
        if (slot.retiring && !slot.point_taken) {
            gpu_retire_point(&slot.freed);
            slot.point_taken = true;
        }
    }
    if (syncs) {
        u64 entries = ALIGN_UP(pos, 256);
        u32* e = (u32*)(staging->mapped + entries);
        for (u32 i = 0; i < syncs; i++) {
            u32 index = g_eager.syncs[i];
            Slot& slot = g_eager.slots[index];
            // A fill supersedes a merge of the same part; never give two groups the same dword.
            for (u32 parts = slot.parts | slot.fills; parts; parts &= parts - 1) {
                unsigned long part;
                _BitScanForward(&part, parts);
                *e++ = (index << 5) | (((slot.fills >> part) & 1u) << 4) | part;
            }
            slot.parts = 0;
            slot.fills = 0;
        }
        SLUDGE_PIX_GPU(l7, "Coherence/Merge eager tiles");
        // After this list's copies (snapshots, uploads into tiles); before the title's work, which waits
        // for the list.
        global_barrier(l7, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                       D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        l7->SetDescriptorHeaps(1, &g_eager.heap);
        l7->SetComputeRootSignature(g_eager.signature);
        l7->SetPipelineState(g_eager.sync);
        l7->SetComputeRootShaderResourceView(ROOT_LIST, staging->buffer->GetGPUVirtualAddress() + entries);
        l7->SetComputeRootUnorderedAccessView(ROOT_EAGER, g_eager.eager_address);
        l7->SetComputeRootUnorderedAccessView(ROOT_SNAPSHOTS, g_eager.snapshots_address);
        l7->Dispatch(groups, 1, 1);
        g_eager.stats.merges += syncs;
        if (prof_enabled()) {
            prof_counter_add(PROF_CNT_EAGER_MERGES, syncs);
            prof_counter_add(PROF_CNT_EAGER_BYTES, (u64)groups * 4096u);
        }
    }
    g_eager.sync_count = 0;
    ReleaseSRWLockExclusive(&g_eager.lock);
    l7->Release();
    return true;
}

D3D12_BARRIER_SYNC gpu_eager_flush_pre_sync(D3D12_COMMAND_LIST_TYPE list_type) {
    if (list_type == D3D12_COMMAND_LIST_TYPE_DIRECT)
        return (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_RAYTRACING |
                                    D3D12_BARRIER_SYNC_COPY |
                                    D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW);
    if (list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE)
        return (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING |
                                    D3D12_BARRIER_SYNC_COPY |
                                    D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW);
    return D3D12_BARRIER_SYNC_ALL;
}

bool gpu_eager_record_flush(ID3D12GraphicsCommandList7* list, D3D12_COMMAND_LIST_TYPE list_type) {
    if (!g_eager.ready)
        return false;
    // cs_flush checks 32 slot summaries per X group and partitions each slot's 16 x 4 KiB parts
    // across `part_groups` Y groups (4 parts per group) so even a few dirty pages fan out across CUs.
    // Always dispatch all LIVE_SLOTS/32 X groups so slots promoted on the page-table queue while
    // earlier work on this queue is still in flight are never missed; idle groups exit on the GPU.
    static_assert(LIVE_SLOTS % 32 == 0);
    constexpr u32 groups = LIVE_SLOTS / 32;
    constexpr u32 part_groups = 4;
    static_assert(16u % part_groups == 0);
    InterlockedIncrement((volatile long*)&g_eager.stats.flushes);
    if (prof_enabled())
        prof_counter_add(PROF_CNT_EAGER_FLUSHES, 1);
    SLUDGE_PIX_GPU(list, "Coherence/Eager writeback");
    // Wait for buffer/UAV/copy/clear producers without draining RTV/DSV/Resolve stages.
    global_barrier(list, gpu_eager_flush_pre_sync(list_type),
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
                   D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    list->SetDescriptorHeaps(1, &g_eager.heap);
    list->SetComputeRootSignature(g_eager.signature);
    list->SetPipelineState(g_eager.flush);
    list->SetComputeRootShaderResourceView(ROOT_LIST, g_eager.info->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(ROOT_EAGER, g_eager.eager_address);
    list->SetComputeRootUnorderedAccessView(ROOT_SNAPSHOTS, g_eager.snapshots_address);
    u32 constants[2] = {groups, part_groups};
    list->SetComputeRoot32BitConstants(0, 2, constants, 0);
    list->Dispatch(groups, part_groups, 1);
    // Title memory written before what follows (the fence value write, then the signal).
    global_barrier(list, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                   D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON);
    return true;
}

// Keep the existing cutoff for untracked writes. Each cs_mark thread owns one bitmap word.
#define MARK_MAX_BYTES   GPU_EAGER_MARK_MAX_BYTES
#define MARK_GROUP_WORDS 64u

bool gpu_eager_coalesce_mark(EagerMarkRange* ranges, u32* count, u32 capacity, u64 address, u64 bytes) {
    if (!bytes || bytes > MARK_MAX_BYTES || address > UINT64_MAX - bytes)
        return false;
    u64 start = address;
    u64 end = address + bytes;
    // Absorb every overlapping or adjacent existing range that fits within MARK_MAX_BYTES,
    // repeating until fixpoint so a bridging range collapses all connected spans into one slot.
    u32 target = ~0u;
    bool progress = true;
    while (progress) {
        progress = false;
        u32 n = *count;
        for (u32 i = 0; i < n; i++) {
            if (i == target)
                continue;
            u64 rs = ranges[i].address;
            u64 re = rs + ranges[i].bytes;
            if (re < start || end < rs)
                continue;
            u64 ns = rs < start ? rs : start;
            u64 ne = re > end ? re : end;
            if (ne - ns > MARK_MAX_BYTES)
                continue;
            start = ns;
            end = ne;
            if (target == ~0u) {
                target = i;
            } else {
                // Remove slot i by swapping with the last slot.
                u32 last = --(*count);
                if (i != last) {
                    ranges[i] = ranges[last];
                    if (target == last)
                        target = i;
                }
                i--;
                n = last;
            }
            progress = true;
        }
    }
    if (target != ~0u) {
        ranges[target] = {start, end - start};
        return true;
    }
    if (*count >= capacity)
        return false;
    ranges[(*count)++] = {start, end - start};
    return true;
}

bool gpu_eager_record_mark_batch(ID3D12GraphicsCommandList7* list, D3D12_BARRIER_SYNC producer_sync,
                                 D3D12_BARRIER_ACCESS producer_access, const EagerMarkRange* ranges,
                                 u32 count) {
    if (!g_eager.ready || !count)
        return false;
    for (u32 i = 0; i < count; i++) {
        if (!ranges[i].bytes || ranges[i].bytes > MARK_MAX_BYTES)
            return false;
    }
    SLUDGE_PIX_GPU(list, "Coherence/Mark writes");
    // After the writes: a flush on another queue that takes the bits finds what they name written.
    global_barrier(list, producer_sync, producer_access, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    list->SetComputeRootSignature(g_eager.mark_signature);
    list->SetPipelineState(g_eager.mark);
    list->SetComputeRootUnorderedAccessView(MARK_EAGER, g_eager.eager_address);
    for (u32 i = 0; i < count; i++) {
        u64 address = ranges[i].address;
        u64 bytes = ranges[i].bytes;
        u32 constants[3] = {(u32)address, (u32)(address >> 32), (u32)bytes};
        list->SetComputeRoot32BitConstants(MARK_PARAMS, 3, constants, 0);
        u64 words = ((address & 127) + bytes + 127) / 128;
        list->Dispatch((u32)((words + MARK_GROUP_WORDS - 1) / MARK_GROUP_WORDS), 1, 1);
    }
    return true;
}

bool gpu_eager_record_mark(ID3D12GraphicsCommandList7* list, u64 address, u64 bytes) {
    EagerMarkRange range = {address, bytes};
    return gpu_eager_record_mark_batch(
        list, D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, &range, 1);
}

void gpu_eager_stats(EagerStats* out) {
    AcquireSRWLockExclusive(&g_eager.lock);
    *out = g_eager.stats;
    out->live = (u32)g_eager.live;
    g_eager.stats = {};
    ReleaseSRWLockExclusive(&g_eager.lock);
}
