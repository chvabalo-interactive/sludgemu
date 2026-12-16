#pragma once

#include "gpu/gpu.h"
#include "gpu/ring_space.h"

// A ring of GPU memory for data one queue's submissions use once (detiled texture contents on their
// way into textures): regions are handed out in order and reused once the submission that used them
// finished. Not thread safe: one owner (the queue, under its own lock).

// How often gpu_ring_trim looks at a ring: long enough that the bursts of one loading phase count as one.
#define GPU_RING_LOOK_PERIOD_MS 4000

struct GpuRing {
    bool upload; // an upload heap buffer the CPU writes through `mapped`; else a default heap buffer for
                 // unordered access (set before the first gpu_ring_alloc)
    bool in_local; // accounting placement of the current buffer: video-memory heap (default or
                   // GPU_UPLOAD) vs system-memory heap; classifies usage counters, not residency
    bool serial;   // set by gpu_ring_alloc_serial_scratch: single-batch reuse at offset 0 (trim uses
                   // ring_space_look_serial instead of multi-submission 2x/4x hysteresis)
    ID3D12Resource* buffer;
    u8* mapped;
    u64 address; // the buffer's GPU address
    u32 slot;    // the queue's submission tracking (gpu_queue_register)
    RingSpace space;
    u64 look_at;  // when gpu_ring_trim looks next (GetTickCount64)
    u64 soft_cap; // 0: grow unbounded (title queues). Non-zero (non-blocking internal queues only): wait for
                  // oldest submissions on slot before growing past soft_cap.
};

// Hands out `bytes` (aligned to `alignment`). Never waits for the GPU: when the regions still in use
// leave no room, the ring grows to hold them and the request again (at least doubling). Regions handed out
// before the call stay valid: a grown ring has a new buffer, the old one retired with gpu_retire (users hold
// a reference until their work is submitted). Fails, logged, without memory.
bool gpu_ring_alloc(GpuRing* ring, u64 bytes, u64 alignment, u64* offset);

// Allocates a whole serialized batch at offset 0 of the ring buffer, growing it (retiring the old
// buffer through the usual references) only when one batch exceeds it: for GPU-only scratch whose
// contents die at the end of each batch on a single queue (the tile queue's detile scratch, one
// ExecuteCommandLists per batch), where queue order alone ends each batch's lifetime. Marks the
// ring `serial` so gpu_ring_trim uses single-batch sizing. The caller must guarantee that
// serialization; host-staging and own-queue rings keep gpu_ring_alloc.
bool gpu_ring_alloc_serial_scratch(GpuRing* ring, u64 bytes, u64 alignment, u64* offset);

// The regions handed out since the last call are used by submission `number` of the ring's queue.
void gpu_ring_submitted(GpuRing* ring, u64 number);

// Gives back what a burst of work grew the ring to: every few seconds it is recreated at twice what it
// held at most since the last look when that is a quarter of it or less (or 1.25x at half or less for
// serial scratch rings), and released altogether when nothing was taken from it meanwhile. The owner
// calls it often (once per submission is fine: it is a clock read until a look is due), never between
// a gpu_ring_alloc and gpu_ring_submitted of regions whose buffer it hasn't kept a reference to.
void gpu_ring_trim(GpuRing* ring);

void gpu_ring_release(GpuRing* ring);

// Bytes of every ring's buffers (memory reports), upload heaps (system memory) and default heaps (VRAM):
// all of them, and those of them already given up (grown, shrunk, released) that the GPU or a list not
// submitted yet still holds.
struct GpuRingUsage {
    u64 upload, local;
    u64 upload_retired, local_retired;
};
void gpu_ring_usage(GpuRingUsage* out);
