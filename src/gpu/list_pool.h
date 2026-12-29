#pragma once

#include "gpu/gpu.h"
#include "gpu/reuse_order.h"

// Desktop command lists of our own that one queue runs once per recording (texture uploads, fence
// value writes, page table work), each with its allocator. A recording takes the oldest list whose last
// submission finished, or a new one when none has: recording never waits for the GPU (see
// gpu/reuse_order.h). Not thread safe: one owner, under its own lock.

struct GpuPooledList {
    ID3D12CommandAllocator* allocator;
    ID3D12GraphicsCommandList8* list;
};

struct GpuListPool {
    D3D12_COMMAND_LIST_TYPE type; // set before the first use
    const char* name;             // for the debug layer and logs
    ReuseOrder order;
    GpuPooledList* entries; // indexed like `order`
    u32 entries_capacity;
    u64 last_grow_ms;
    u64 last_trim_ms;
    u64 begin_completed; // completed snapshot of the latest successful begin: submitted's trim uses it
};

// Idle-trim policy (see trim_idle in list_pool.cpp): after a growth burst stays quiet for
// POOL_TRIM_GRACE_MS (30 s, several frame bursts), drop completed entries down to
// max(in_flight + POOL_TRIM_HEADROOM, POOL_TRIM_MIN_KEEP), at most one step per POOL_TRIM_STEP_MS.
#define POOL_TRIM_MIN_KEEP 6u
#define POOL_TRIM_HEADROOM 4u
#define POOL_TRIM_GRACE_MS 30000ull
#define POOL_TRIM_STEP_MS  5000ull
#define POOL_TRIM_MAX_DROP 16u

inline u32 list_pool_trim_keep(u32 in_flight) {
    u32 keep = in_flight + POOL_TRIM_HEADROOM;
    return keep < POOL_TRIM_MIN_KEEP ? POOL_TRIM_MIN_KEEP : keep;
}

inline bool list_pool_trim_due(u64 now_ms, u64 last_grow_ms, u64 last_trim_ms, u32 count) {
    if (count <= POOL_TRIM_MIN_KEEP)
        return false;
    if (now_ms < last_grow_ms || now_ms - last_grow_ms < POOL_TRIM_GRACE_MS)
        return false;
    return !(last_trim_ms && now_ms >= last_trim_ms && now_ms - last_trim_ms < POOL_TRIM_STEP_MS);
}

// A list recording on a reset allocator, or nullptr (logged). `completed` is the last submission of the
// pool's queue the GPU finished. Returns the entry for gpu_list_pool_submitted in `*entry`.
ID3D12GraphicsCommandList8* gpu_list_pool_begin(GpuListPool* pool, u64 completed, u32* entry);

// The list of `entry` (closed by the caller) went to the queue as submission `number`. A list that
// isn't submitted is taken again by the next begin.
void gpu_list_pool_submitted(GpuListPool* pool, u32 entry, u64 number);

// A single open batch owns its pool exclusively. Staged entries cannot be reused or
// renumbered until the queue assigns the entire batch its actual fence value.
inline void gpu_list_pool_stage(GpuListPool* pool, u32 entry) {
    reuse_stage(&pool->order, entry);
}
void gpu_list_pool_commit_batch(GpuListPool* pool, const u32* entries, u32 count, u64 number);

// Releases the list and allocator of `entry` (proven never in flight since begin: see
// gpu_list_pool_discard in list_pool.cpp) and zeroes just that entry. For the pool's taken,
// unsubmitted entry (its Close failed): the entry stays eligible in the reuse order, and the next
// begin makes a fresh list and allocator for it instead of retrying the poisoned pair's Reset.
void gpu_list_pool_discard(GpuListPool* pool, u32 entry);

// Retires every list (gpu_retire) and frees the pool.
void gpu_list_pool_release(GpuListPool* pool);
