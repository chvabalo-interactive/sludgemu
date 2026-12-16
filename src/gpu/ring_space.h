#pragma once

#include "common/types.h"

// Bookkeeping of a ring of memory whose regions one queue's submissions use once (see gpu/gpu_ring.h):
// regions are handed out in order and come back once the submission that used them finished. Pure
// bookkeeping, no GPU objects. Not thread safe.

#define RING_SPACE_MAX_USES 512

struct RingSpace {
    u64 size;
    u64 head; // where the next region starts
    // Regions in use, oldest first, and the submission using each (0: not submitted yet, the regions
    // handed out since the last ring_space_submitted). Regions handed out between two submissions are
    // merged while they are contiguous, so a submission takes one or two entries.
    struct Use {
        u64 start, end;
        u64 submission;
    } uses[RING_SPACE_MAX_USES];
    u32 first, count;
    // The most bytes in use at once, and how many takes there were, since the reset or the last
    // ring_space_look.
    u64 peak;
    u32 takes;
};

// Empties the ring and gives it `size` bytes.
void ring_space_reset(RingSpace* s, u64 size);

// Moves the ring to new memory of `size` bytes, empty. The regions in use stay where they are (their
// owner keeps that memory until the GPU is done with it) but still count toward the peak: they are work
// the ring carries, so a ring that just grew past them isn't taken for one that needs little.
void ring_space_move(RingSpace* s, u64 size);

// Forgets the regions whose submission is `done` or older.
void ring_space_reclaim(RingSpace* s, u64 done);

// Hands out `bytes` aligned to `alignment` (a power of two) beside the regions in use. False when they
// don't fit; the ring then has to grow (nothing waits for regions to come back).
bool ring_space_take(RingSpace* s, u64 bytes, u64 alignment, u64* offset);

// Hands out the next batch at offset 0, starting the space over while preserving peak/takes/size:
// for a buffer whose contents die at the end of each serialized batch on one queue (the detile
// scratch on the tile queue), so reuse needs no completion tracking per region. False (state
// untouched) when `bytes` exceed the space (the caller grows the buffer first).
bool ring_space_reuse(RingSpace* s, u64 bytes, u64 alignment, u64* offset);

// The regions handed out since the last call are used by submission `number`.
void ring_space_submitted(RingSpace* s, u64 number);

// Bytes in use: from the oldest region to the head, around the end when it wrapped (the bytes skipped
// at the end count too: the ring needed them).
u64 ring_space_in_use(const RingSpace* s);

// The size to grow the ring to when `bytes` don't fit: at least what is in use plus the request
// (`in_use + bytes`, the floor the triggering allocation and the carried peak accounting need),
// grown to twice the in-flight working set plus the request so a ring that keeps growing still
// takes geometric steps. `soft_cap` (0: none) caps the growth term only, never the floor.
// Basing growth on what is in use, not on the ring's current size, keeps a take that fails on
// fragmentation (or right after trim retained twice the peak) from allocating twice an
// already-inflated size while the old buffer is still alive, retired. When in use ≈ size (the
// queue far behind) this is the same doubling as growing by size. Saturates at ~0. When wrapped
// (head at or behind the oldest use, the full ring included) the payload actually in flight
// sizes the growth instead of the span, which also counts alignment padding between regions.
u64 ring_space_grown_size(const RingSpace* s, u64 bytes, u64 soft_cap);

// Size to allocate or grow a serial-scratch ring (ring_space_reuse, one batch at offset 0 at a time)
// for a single batch of `bytes`: 1.5x `bytes` (speculative headroom capped by `soft_cap` when
// non-zero), never below `max(bytes, least)`. Saturates at ~0.
u64 ring_space_serial_grown_size(u64 bytes, u64 least, u64 soft_cap);

// A ring grows instead of waiting for the GPU, so a burst of work leaves it far larger than the work
// after needs, and its memory counts against the system's commit for as long as it lives. Its owner
// looks now and then, after ring_space_reclaim: this returns the size to recreate the ring at when the
// most it held at once since the last look left three quarters of it unused (twice that peak, at least
// `least`), RING_SPACE_IDLE when nothing was taken from it since the last look (it can go altogether),
// else 0. Submitted regions still in use don't stop either: they live in the buffer the owner
// retires. Unsubmitted regions (submission 0, always the newest) stop both: the look returns 0
// until they are submitted, or the owner shuts the ring down after a recording failure. Each look
// starts a new period whose peak is what is in use now.
#define RING_SPACE_IDLE ~0ull
u64 ring_space_look(RingSpace* s, u64 least);

// Trim decision for a serial-scratch ring (ring_space_reuse): with no wrap-around or concurrent
// in-flight accumulation, shrinks once `peak <= size / 2` to 1.25x `peak` (MiB-aligned, at least
// `least`), returns RING_SPACE_IDLE when idle, and preserves the unsubmitted (submission 0) hold.
u64 ring_space_look_serial(RingSpace* s, u64 least);
