#include "gpu/list_pool.h"

#include <stdlib.h>
#include <string.h>

#include "common/log.h"

// More lists in flight than this means the GPU is far behind the queue (or blocked on later work). A frame's
// signals reach their queue together (hle/d3d12/submit_group.h), each with a list: that many are normal.
#define POOL_LARGE 64

// Releases idle completed list/allocator pairs after a transient backlog burst stayed quiet (see
// list_pool_trim_keep/due in list_pool.h). Runs only after submission of a list or complete
// batch, on the begin-time completed snapshot: no taken index is outstanding then (every
// pool pairs begin->submitted under its caller's lock), so renumbering cannot strand a caller's
// entry, and a never-submitted entry is never trimmed away from under its recording. Dropped pairs
// are proven completed against the snapshot (fence completion is monotonic), so they go through
// gpu_release_completed -- no retire ring, no GPU waits -- safe under the caller's queue lock.
// Drops are capped per call so the repeated rename in reuse_drop_oldest stays bounded.
static void trim_idle(GpuListPool* pool) {
    if (pool->order.count <= POOL_TRIM_MIN_KEEP)
        return;
    u64 now = GetTickCount64();
    if (!list_pool_trim_due(now, pool->last_grow_ms, pool->last_trim_ms, pool->order.count))
        return;
    pool->last_trim_ms = now;
    u64 completed = pool->begin_completed;
    u32 in_flight = 0;
    for (u32 i = 0; i < pool->order.count; i++)
        if (pool->order.submissions[i] > completed)
            in_flight++;
    u32 keep = list_pool_trim_keep(in_flight);
    if (pool->order.count <= keep)
        return;
    IUnknown* released[POOL_TRIM_MAX_DROP * 2];
    u32 released_n = 0, drops = 0;
    u32 dropped = 0, moved_from = 0;
    while (pool->order.count > keep && drops < POOL_TRIM_MAX_DROP &&
           reuse_drop_oldest(&pool->order, completed, &dropped, &moved_from)) {
        if (pool->entries[dropped].list)
            released[released_n++] = pool->entries[dropped].list;
        if (pool->entries[dropped].allocator)
            released[released_n++] = pool->entries[dropped].allocator;
        if (moved_from != dropped)
            pool->entries[dropped] = pool->entries[moved_from];
        memset(&pool->entries[moved_from], 0, sizeof(GpuPooledList));
        drops++;
    }
    if (released_n)
        gpu_release_completed(released, released_n);
}

ID3D12GraphicsCommandList8* gpu_list_pool_begin(GpuListPool* pool, u64 completed, u32* entry) {
    bool created = false;
    u32 e = reuse_take(&pool->order, completed, &created);
    if (e != ~0u && reuse_capacity(&pool->order) > pool->entries_capacity) {
        u32 capacity = reuse_capacity(&pool->order);
        GpuPooledList* grown = (GpuPooledList*)realloc(pool->entries, capacity * sizeof(GpuPooledList));
        if (grown) {
            memset(grown + pool->entries_capacity, 0,
                   (capacity - pool->entries_capacity) * sizeof(GpuPooledList));
            pool->entries = grown;
            pool->entries_capacity = capacity;
        } else {
            e = ~0u;
        }
    }
    if (e == ~0u) {
        LOG_E("gpu", "%s: out of memory for another command list", pool->name);
        return nullptr;
    }
    if (created) {
        pool->last_grow_ms = GetTickCount64();
        if (pool->order.count >= POOL_LARGE && !(pool->order.count & (pool->order.count - 1)))
            LOG_W("gpu", "%s: %u lists in flight; the queue is far behind", pool->name, pool->order.count);
    }

    GpuPooledList& l = pool->entries[e];
    HRESULT hr;
    if (!l.list) { // new, or its creation failed before
        ID3D12Device13* device = gpu_device();
        hr = l.allocator ? S_OK : device->CreateCommandAllocator(pool->type, IID_PPV_ARGS(&l.allocator));
        if (SUCCEEDED(hr))
            hr = device->CreateCommandList(0, pool->type, l.allocator, nullptr, IID_PPV_ARGS(&l.list));
        if (SUCCEEDED(hr)) {
            gpu_set_name(l.list, "%s %u", pool->name, e);
            // A fresh list may reuse a destroyed list's address: begin its DRED markers fresh
            // (the reset rotates any stale entry into history, it does not delete it).
            gpu_dred_reset_list(l.list);
        }
    } else {
        hr = l.allocator->Reset(); // the GPU finished its last submission (reuse_take)
        if (SUCCEEDED(hr))
            hr = l.list->Reset(l.allocator, nullptr);
        if (SUCCEEDED(hr))
            gpu_dred_reset_list(l.list);
    }
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("gpu", "%s: cannot record (0x%08lx)", pool->name, (unsigned long)hr);
        return nullptr;
    }
    pool->begin_completed = completed;
    *entry = e;
    return l.list;
}

void gpu_list_pool_submitted(GpuListPool* pool, u32 entry, u64 number) {
    reuse_submitted(&pool->order, entry, number);
    trim_idle(pool);
}

void gpu_list_pool_commit_batch(GpuListPool* pool, const u32* entries, u32 count, u64 number) {
    reuse_commit_batch(&pool->order, entries, count, number);
    trim_idle(pool);
}

void gpu_list_pool_discard(GpuListPool* pool, u32 entry) {
    if (entry >= pool->order.count)
        return;
    // No order surgery and no allocation: the entry is taken and unsubmitted, so reuse_take hands
    // it out again (its last submission finished, or it never had one) and begin, seeing a null
    // list, creates a fresh allocator and list for it. Zeroing it is what keeps the retired
    // pointers from being reused or retired a second time by gpu_list_pool_release.
    //
    // Released completed-style, not through gpu_retire: a taken entry's last submission was proven
    // finished on the pool's queue at begin (reuse_take) or never existed, and it was never
    // submitted since, so no GPU work references the pair. gpu_retire's out-of-memory path waits
    // for the GPU to go idle -- including numbers merely reserved, whose execute may be queued
    // behind this very caller -- while discard runs under the caller's locks (texture uploads,
    // compaction), which that wait can deadlock against. gpu_release_completed queues them for
    // the async release thread with no retire ring and no GPU waits, as trim_idle does.
    IUnknown* objs[2];
    u32 n = 0;
    if (pool->entries[entry].list)
        objs[n++] = pool->entries[entry].list;
    if (pool->entries[entry].allocator)
        objs[n++] = pool->entries[entry].allocator;
    memset(&pool->entries[entry], 0, sizeof(GpuPooledList));
    gpu_release_completed(objs, n);
}

void gpu_list_pool_release(GpuListPool* pool) {
    for (u32 i = 0; i < pool->order.count; i++) {
        gpu_retire(pool->entries[i].list);
        gpu_retire(pool->entries[i].allocator);
    }
    free(pool->entries);
    pool->entries = nullptr;
    pool->entries_capacity = 0;
    pool->last_grow_ms = 0;
    pool->last_trim_ms = 0;
    pool->begin_completed = 0;
    reuse_free(&pool->order);
}
