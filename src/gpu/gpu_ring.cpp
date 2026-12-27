#include "gpu/gpu_ring.h"

#include "common/log.h"
#include "core/memory.h"
#include "gpu/upload_attempt.h"

#define RING_MIN_SIZE MiB(16)
// The parts an upload ring grows by: a batch of texture uploads or page copies, 32 MiB and a little, fits.
#define RING_PART_SIZE MiB(40)
// A ring this large means the GPU is far behind the submissions using it (or blocked on later work).
#define RING_LARGE_SIZE MiB(256)

// Bytes of ring buffers (memory reports), [0] VRAM (default / GPU_UPLOAD heaps), [1] system memory
// (upload heaps): the rings' current buffers, and every buffer until it is destroyed (retired ones live
// on until the GPU is done with them).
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
    // On failure the buffer holds no reference: the Release below drops the last one, which is what
    // decrements the counter (exactly once; an extra manual decrement here double-counted).
    (void)buffer->SetPrivateDataInterface(k_buffer_bytes_guid, counter);
    counter->Release(); // the buffer's reference is the one left (or the last one, on failure)
}

// Gives up a ring's buffer, once the GPU is done with it.
static void retire_buffer(GpuRing* r) {
    if (r->mapped)
        mem_audit_unregister_range(r->mapped);
    InterlockedAdd64(&g_ring_current[r->in_local ? 0 : 1], -(s64)r->space.size);
    gpu_retire(r->buffer);
}

// Leaves a ring without a buffer; what its looks remember stays.
static void drop_buffer(GpuRing* r) {
    if (r->buffer)
        retire_buffer(r);
    r->buffer = nullptr;
    r->mapped = nullptr;
    r->address = 0;
    ring_space_move(&r->space, 0);
}

static bool create(GpuRing* r, u64 size) {
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = r->upload ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    u8* mapped = nullptr;
    // Shared attempt policy (gpu/upload_attempt.h): GPU_UPLOAD, then write-combined L0, then a
    // standard upload heap for upload rings; UMA and non-upload rings try only their one heap.
    // Nothing is counted until an attempt succeeds.
    UploadHeapAttemptSpec specs[3];
    u32 spec_count = upload_heap_attempt_specs(r->upload, r->upload && gpu_uma(), gpu_upload_heap(),
                                               true, specs);
    UploadHeapDeviceCtx ctx = {gpu_device(), &desc, (void**)&mapped, r->upload};
    UploadHeapOps ops = {upload_heap_device_create, upload_heap_device_map, upload_heap_device_release,
                         gpu_device_lost, &ctx};
    void* resource = nullptr;
    UploadHeapAttemptSpec chosen = specs[0];
    HRESULT hr = run_upload_heap_attempts(specs, spec_count, ops, &resource, &chosen);
    ID3D12Resource* buffer = (ID3D12Resource*)resource;
    bool in_local = chosen.local;
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("gpu", "cannot create a %llu MiB GPU ring (0x%08lx)", size >> 20, (unsigned long)hr);
        return false;
    }
    gpu_set_name(buffer, "GPU ring (%llu MiB)", size >> 20);
    if (r->buffer && r->upload) {
        r->next = new GpuRing(*r);
        ring_space_reset(&r->space, 0);
    } else if (r->buffer) {
        retire_buffer(r); // what was handed out from it is kept alive by its users' references
    }
    u32 kind = in_local ? 0 : 1;
    InterlockedAdd64(&g_ring_current[kind], (s64)size);
    count_buffer(buffer, kind, size);
    if (mapped)
        mem_audit_register_range(mapped, size, MEM_AUDIT_STAGING_RING);
    r->buffer = buffer;
    r->mapped = mapped;
    r->address = buffer->GetGPUVirtualAddress();
    r->in_local = in_local;
    ring_space_move(&r->space, size);
    r->floor_size = 0; // the floor was only for the allocation that just happened
    return true;
}

// The size a drained shrink asked the next buffer to be made at, until the look that followed it is due.
static u64 ring_floor(const GpuRing* r, u64 now, u64 least) {
    if (!r->floor_size || now >= r->look_at)
        return least;
    return r->floor_size > least ? r->floor_size : least;
}

static bool take_from(GpuRing* p, u64 done, u64 bytes, u64 alignment, u64* offset) {
    ring_space_reclaim(&p->space, done);
    return ring_space_take(&p->space, bytes, alignment, offset);
}

// gpu_ring_alloc for upload rings that have a buffer.
static bool alloc_upload(GpuRing* r, u64 bytes, u64 alignment, u64* offset) {
    u64 size = ALIGN_UP(bytes, MiB(1));
    if (RING_PART_SIZE > size)
        size = RING_PART_SIZE;
    for (;;) {
        u64 done = gpu_queue_completed(r->slot);
        if (take_from(r, done, bytes, alignment, offset))
            return true;
        u64 total = r->space.size;
        u64 oldest = r->space.count ? r->space.uses[r->space.first].submission : 0;
        for (GpuRing* p = r->next; p; p = p->next) {
            if (take_from(p, done, bytes, alignment, offset)) { // the ring's owner reads it from `r`
                GpuRing part = *p;
                p->in_local = r->in_local;
                p->buffer = r->buffer;
                p->mapped = r->mapped;
                p->address = r->address;
                p->space = r->space;
                r->in_local = part.in_local;
                r->buffer = part.buffer;
                r->mapped = part.mapped;
                r->address = part.address;
                r->space = part.space;
                return true;
            }
            total += p->space.size;
            u64 used_by = p->space.count ? p->space.uses[p->space.first].submission : 0;
            if (used_by && (!oldest || used_by < oldest))
                oldest = used_by;
        }
        // Non-blocking internal queues (page tables, tile queue) never wait on title queues, so waiting for
        // their oldest in-flight submission before growing past soft_cap avoids multi-GiB upload rings
        // without any deadlock risk. On title queues it could wait for work that waits for the caller's
        // thread to submit more.
        if (!r->soft_cap || total + size <= r->soft_cap || !oldest) {
            if (total + size >= RING_LARGE_SIZE)
                LOG_W("gpu", "a GPU ring grows to %llu MiB: its queue is far behind", (total + size) >> 20);
            return create(r, size) && ring_space_take(&r->space, bytes, alignment, offset);
        }
        gpu_queue_wait(r->slot, oldest);
    }
}

bool gpu_ring_alloc(GpuRing* r, u64 bytes, u64 alignment, u64* offset) {
    if (!r->buffer) {
        u64 least = ALIGN_UP(bytes, MiB(1));
        if (RING_MIN_SIZE > least)
            least = RING_MIN_SIZE;
        if (!create(r, ring_floor(r, GetTickCount64(), least)))
            return false;
    }
    if (r->upload)
        return alloc_upload(r, bytes, alignment, offset);
    ring_space_reclaim(&r->space, gpu_queue_completed(r->slot));
    if (ring_space_take(&r->space, bytes, alignment, offset))
        return true;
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

bool gpu_ring_alloc_serial_scratch(GpuRing* r, u64 bytes, u64 alignment, u64* offset) {
    if (!r->buffer || bytes > r->space.size) {
        // One batch exceeds the buffer (or there is none): grow to it, doubling the current
        // size (speculative growth respects the ring's soft cap, the required size never does)
        // so a rising peak takes few steps; the old buffer retires through create (its previous
        // batch's list and recorded references keep it alive until consumed).
        u64 size = r->buffer ? r->space.size * 2 : RING_MIN_SIZE;
        if (r->soft_cap && size > r->soft_cap)
            size = r->soft_cap;
        u64 least = ALIGN_UP(bytes, MiB(1));
        if (least > size)
            size = least;
        if (!r->buffer)
            size = ring_floor(r, GetTickCount64(), size); // a drained shrink's target, at least the min
        if (!create(r, size))
            return false;
    }
    return ring_space_reuse(&r->space, bytes, alignment, offset);
}

void gpu_ring_submitted(GpuRing* r, u64 number) {
    for (; r; r = r->next)
        ring_space_submitted(&r->space, number);
}

// gpu_ring_trim for upload rings: a part at most, as giving one back holds up other threads too.
static void trim_upload(GpuRing* r) {
    u64 done = gpu_queue_completed(r->slot);
    u64 total = 0;
    for (GpuRing* p = r; p; p = p->next)
        total += p->space.size;
    auto look = [&](GpuRing* p) {
        ring_space_reclaim(&p->space, done);
        bool unused = !p->space.takes && !p->space.count;
        bool idle = ring_space_look(&p->space, RING_MIN_SIZE) == RING_SPACE_IDLE;
        return idle || (unused && total > RING_LARGE_SIZE);
    };
    bool idle = look(r);
    GpuRing** gone = nullptr;
    for (GpuRing** p = &r->next; *p; p = &(*p)->next)
        if (look(*p))
            gone = p;
    if (gone) {
        GpuRing* p = *gone;
        LOG_I("gpu", "an unused part of a GPU ring goes (%llu of %llu MiB)", p->space.size >> 20,
              total >> 20);
        *gone = p->next;
        retire_buffer(p);
        delete p;
    } else if (idle && !r->next) {
        LOG_I("gpu", "an idle GPU ring of %llu MiB goes", total >> 20);
        gpu_ring_release(r);
    }
}

void gpu_ring_trim(GpuRing* r) {
    if (!r->buffer)
        return; // a released ring has nothing to trim; its floor lapses with look_at (ring_floor)
    u64 now = GetTickCount64();
    if (now < r->look_at)
        return;
    r->look_at = now + GPU_RING_LOOK_PERIOD_MS;
    if (r->upload) {
        trim_upload(r);
        return;
    }
    ring_space_reclaim(&r->space, gpu_queue_completed(r->slot));
    u64 size = ring_space_look(&r->space, RING_MIN_SIZE);
    if (size == RING_SPACE_IDLE) {
        LOG_I("gpu", "an idle GPU ring of %llu MiB goes", r->space.size >> 20);
        gpu_ring_release(r);
    } else if (size) {
        // Drained (nothing in flight, unsubmitted regions included): release instead of creating a
        // replacement that would live alongside the retired old buffer, and keep the shrink target
        // as the next allocation's floor, so the next burst recreates the ring at that size. A
        // failed create keeps the ring as it is.
        if (ring_space_in_use(&r->space) == 0) {
            LOG_I("gpu", "a drained GPU ring of %llu MiB goes (next at %llu MiB)", r->space.size >> 20,
                  size >> 20);
            drop_buffer(r);
            r->floor_size = size; // until look_at: a look period with no allocation lets it lapse
        } else if (create(r, size)) {
            LOG_I("gpu", "a GPU ring shrinks to %llu MiB", size >> 20);
        }
    }
}

void gpu_ring_release(GpuRing* r) {
    drop_buffer(r);
    while (GpuRing* p = r->next) {
        r->next = p->next;
        retire_buffer(p);
        delete p;
    }
    r->floor_size = 0; // an explicit release drops the shrink target too (trim re-sets it after releasing)
    ring_space_reset(&r->space, 0);
}
