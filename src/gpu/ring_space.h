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

// The regions handed out since the last call are used by submission `number`.
void ring_space_submitted(RingSpace* s, u64 number);

// Bytes in use: from the oldest region to the head, around the end when it wrapped (the bytes skipped
// at the end count too: the ring needed them).
u64 ring_space_in_use(const RingSpace* s);

// A ring grows instead of waiting for the GPU, so a burst of work leaves it far larger than the work
// after needs, and its memory counts against the system's commit for as long as it lives. Its owner
// looks now and then, after ring_space_reclaim: this returns the size to recreate the ring at when the
// most it held at once since the last look left three quarters of it unused (twice that peak, at least
// `least`), RING_SPACE_IDLE when nothing was taken from it since the last look (it can go altogether),
// else 0. Regions still in use don't stop either: they live in the buffer the owner retires. Each look
// starts a new period whose peak is what is in use now.
#define RING_SPACE_IDLE ~0ull
u64 ring_space_look(RingSpace* s, u64 least);
