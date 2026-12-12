#include "gpu/gpu_ring.h"

#include "common/log.h"
#include "core/memory.h"

#define RING_MIN_SIZE MiB(16)
// A ring this large means the GPU is far behind the submissions using it (or blocked on later work).
#define RING_LARGE_SIZE MiB(256)
// How often gpu_ring_trim looks at a ring: long enough that the bursts of one loading phase count as one.
#define RING_LOOK_PERIOD_MS 4000

// Bytes of ring buffers (memory reports), [0] default heaps, [1] upload heaps: the rings' current
// buffers, and every buffer until it is destroyed (retired ones live on until the GPU is done with them).
static volatile s64 g_ring_current[2];
static volatile s64 g_ring_alive[2];

void gpu_ring_usage(GpuRingUsage* out) {
    s64 upload = g_ring_alive[1], local = g_ring_alive[0];
    s64 upload_current = g_ring_current[1], local_current = g_ring_current[0];
    out->upload = (u64)upload;
    out->local = (u64)local;
    out->upload_retired = upload > upload_current ? (u64)(upload - upload_current) : 0;
    out->local_retired = local > local_current ? (u64)(local - local_current) : 0;
}

// Counts a buffer's bytes for as long as the buffer exists: the buffer holds it as private data and
// releases it when it is destroyed, after its last reference (the retire list's, a list's) is gone.
struct BufferBytes final : IUnknown {
    volatile long refs;
    u32 kind; // index into g_ring_alive
    u64 bytes;

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
        if (iid != __uuidof(IUnknown)) {
            *out = nullptr;
            return E_NOINTERFACE;
        }
        AddRef();
        *out = this;
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return (ULONG)InterlockedIncrement(&refs); }
    ULONG STDMETHODCALLTYPE Release() override {
        long n = InterlockedDecrement(&refs);
        if (!n) {
            InterlockedAdd64(&g_ring_alive[kind], -(s64)bytes);
            delete this;
        }
        return (ULONG)n;
    }
};

// {5b0e7d3a-2c41-4f86-9a1d-7e6b3c08f2d5}
static const GUID k_buffer_bytes_guid = {
    0x5b0e7d3a, 0x2c41, 0x4f86, {0x9a, 0x1d, 0x7e, 0x6b, 0x3c, 0x08, 0xf2, 0xd5}};

static void count_buffer(ID3D12Resource* buffer, u32 kind, u64 bytes) {
    BufferBytes* counter = new BufferBytes;
    counter->refs = 1;
    counter->kind = kind;
    counter->bytes = bytes;
    InterlockedAdd64(&g_ring_alive[kind], (s64)bytes);
    if (FAILED(buffer->SetPrivateDataInterface(k_buffer_bytes_guid, counter)))
        InterlockedAdd64(&g_ring_alive[kind], -(s64)bytes); // not counted past its retirement then
    counter->Release();                                     // the buffer's reference is the one left
}

// Gives up a ring's buffer, once the GPU is done with it.
static void retire_buffer(GpuRing* r) {
    if (r->mapped)
        mem_audit_unregister_range(r->mapped);
    InterlockedAdd64(&g_ring_current[r->upload ? 1 : 0], -(s64)r->space.size);
    gpu_retire(r->buffer);
}

static bool ring_is_uma() {
    static volatile long s_uma_state = 0; // 1 = non-UMA, 2 = UMA
    long st = s_uma_state;
    if (!st) {
        D3D12_FEATURE_DATA_ARCHITECTURE1 arch = {};
        bool uma =
            SUCCEEDED(gpu_device()->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch))) &&
            arch.UMA != FALSE;
        st = uma ? 2 : 1;
        InterlockedExchange(&s_uma_state, st);
    }
    return st == 2;
}

static bool create(GpuRing* r, u64 size) {
    D3D12_HEAP_PROPERTIES heap = {r->upload ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = r->upload ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* buffer = nullptr;
    u8* mapped = nullptr;
    HRESULT hr = E_FAIL;
    if (r->upload && !ring_is_uma()) {
        D3D12_HEAP_PROPERTIES wc_l0 = {D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
                                       D3D12_MEMORY_POOL_L0, 0, 0};
        hr = gpu_device()->CreateCommittedResource3(&wc_l0, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                    nullptr, IID_PPV_ARGS(&buffer));
    }
    if (FAILED(hr)) {
        hr = gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                    nullptr, IID_PPV_ARGS(&buffer));
    }
    if (SUCCEEDED(hr) && r->upload) {
        hr = buffer->Map(0, nullptr, (void**)&mapped);
        if (FAILED(hr))
            buffer->Release();
    }
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("gpu", "cannot create a %llu MiB GPU ring (0x%08lx)", size >> 20, (unsigned long)hr);
        return false;
    }
    gpu_set_name(buffer, "GPU ring (%llu MiB)", size >> 20);
    if (r->buffer)
        retire_buffer(r); // what was handed out from it is kept alive by its users' references
    InterlockedAdd64(&g_ring_current[r->upload ? 1 : 0], (s64)size);
    count_buffer(buffer, r->upload ? 1 : 0, size);
    if (mapped)
        mem_audit_register_range(mapped, size, MEM_AUDIT_STAGING_RING);
    r->buffer = buffer;
    r->mapped = mapped;
    r->address = buffer->GetGPUVirtualAddress();
    ring_space_move(&r->space, size);
    return true;
}

bool gpu_ring_alloc(GpuRing* r, u64 bytes, u64 alignment, u64* offset) {
    if (!r->buffer) {
        u64 least = ALIGN_UP(bytes, MiB(1));
        if (!create(r, RING_MIN_SIZE > least ? RING_MIN_SIZE : least))
            return false;
    }
    ring_space_reclaim(&r->space, gpu_queue_completed(r->slot));
    if (ring_space_take(&r->space, bytes, alignment, offset))
        return true;
    // Non-blocking internal queues (page tables, tile queue) never wait on title queues, so waiting for
    // their oldest in-flight submission before growing past soft_cap avoids multi-GiB upload rings and
    // CreateCommittedResource stalls on 16 GiB hosts without any deadlock risk.
    if (r->soft_cap && (r->space.size >= r->soft_cap || ring_space_in_use(&r->space) + bytes > r->soft_cap)) {
        while (r->space.count && r->space.uses[r->space.first].submission) {
            u64 oldest = r->space.uses[r->space.first].submission;
            gpu_queue_wait(r->slot, oldest);
            ring_space_reclaim(&r->space, gpu_queue_completed(r->slot));
            if (ring_space_take(&r->space, bytes, alignment, offset))
                return true;
        }
    }
    // Waiting for the GPU to finish older regions could wait for work that waits for the caller's
    // thread to submit more: grow instead, to what is in flight and the request (they stay in the old
    // buffer, so the new one holds them again once the work settles). ring_space_grown_size bases
    // the new size on what is in flight, not on the ring's current size: doubling the size would
    // double twice the trim peak a burst left retained (or the slack a fragmented take failed in),
    // on top of the old buffer still alive, retired, while the queue is behind. When in use ≈
    // size it is that doubling, so a ring that keeps growing still takes few steps.
    // gpu_ring_trim gives back what a burst left unused.
    u64 size = ALIGN_UP(ring_space_grown_size(&r->space, bytes, r->soft_cap), MiB(1));

    if (size >= RING_LARGE_SIZE)
        LOG_W("gpu", "a GPU ring grows to %llu MiB: its queue is far behind", size >> 20);
    if (!create(r, size))
        return false;
    return ring_space_take(&r->space, bytes, alignment, offset);
}

void gpu_ring_submitted(GpuRing* r, u64 number) {
    ring_space_submitted(&r->space, number);
}

void gpu_ring_trim(GpuRing* r) {
    if (!r->buffer)
        return;
    u64 now = GetTickCount64();
    if (now < r->look_at)
        return;
    r->look_at = now + RING_LOOK_PERIOD_MS;
    ring_space_reclaim(&r->space, gpu_queue_completed(r->slot));
    u64 size = ring_space_look(&r->space, RING_MIN_SIZE);
    if (size == RING_SPACE_IDLE) {
        LOG_I("gpu", "an idle GPU ring of %llu MiB goes", r->space.size >> 20);
        gpu_ring_release(r);
    } else if (size && create(r, size)) { // a failed create keeps the ring as it is
        LOG_I("gpu", "a GPU ring shrinks to %llu MiB", size >> 20);
    }
}

void gpu_ring_release(GpuRing* r) {
    if (r->buffer)
        retire_buffer(r);
    r->buffer = nullptr;
    r->mapped = nullptr;
    ring_space_reset(&r->space, 0);
}
