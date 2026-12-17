#pragma once

#include "common/types.h"

// Policy helpers for GPU submission retirement polling and tile-queue wait targeting.
// Kept header-only and D3D12-free so unit tests can exercise them directly.

#define GPU_COLLECT_FORCE_COUNT 256

// Whether a submission thread should acquire g_submit_lock to poll the retired-object ring.
// Skips locking when empty; bypasses the cooldown once the backlog grows large; otherwise waits
// until the QPC cooldown deadline expires after an unproductive poll.
static inline bool gpu_collect_should_poll(long approx_retired, s64 now_qpc, s64 next_qpc) {
    if (approx_retired <= 0)
        return false;
    if (approx_retired >= GPU_COLLECT_FORCE_COUNT)
        return true;
    return now_qpc >= next_qpc;
}

// Next QPC poll deadline after a collect attempt. Resets to 0 whenever progress was made or
// the ring is now empty; otherwise backs off by `cooldown_qpc` so subsequent submissions skip
// futile polls until the GPU has had time to advance.
static inline s64 gpu_collect_next_deadline(u32 taken, u32 remaining, s64 now_qpc, s64 cooldown_qpc) {
    if (taken > 0 || remaining == 0)
        return 0;
    return now_qpc + cooldown_qpc;
}

// Target tile-queue submission to Wait() for before executing `list_count` lists on a queue.
// Returns 0 when no Wait() is needed.
static inline u64 gpu_tile_wait_target(bool follows_tiles, u32 list_count, u64 tile_last, u64 tiles_waited) {
    if (!list_count || !follows_tiles || tile_last <= tiles_waited)
        return 0;
    return tile_last;
}
