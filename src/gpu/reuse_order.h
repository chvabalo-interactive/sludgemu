#pragma once

#include "common/types.h"

// The order in which a pool of things the GPU uses once per submission (command allocators, lists)
// gets reused, without ever waiting for the GPU.
//
// Entries are used round robin, oldest use first. The oldest entry is reused once the queue finished
// the submission that last used it; otherwise a new entry joins the pool right there, so the order
// stays oldest first. Waiting instead would block the submitting thread on GPU work, and GPU work may
// wait for work only that thread submits later (console queues never block their callers), which is a
// deadlock. The pool grows to the number of submissions in flight and stays there.
//
// Not thread safe: one owner, under its own lock. Entry indices are dense in 0..count-1 and stable
// between reuse_drop_oldest calls; dropping renames the former last entry into the dropped slot, so
// callers move their per-entry data then (see reuse_drop_oldest) and hold a taken index only until
// reuse_submitted. The caller keeps per-entry data in arrays it grows to reuse_capacity().

struct ReuseOrder {
    u32* order;       // entry indices, circular from `oldest`: the oldest use first
    u64* submissions; // per entry index: the submission that last used it (0: never submitted)
    u32 count;
    u32 capacity;
    u32 oldest;
};

// The entry to record into next. `completed` is the last submission the queue finished. Sets
// `*created` when the entry is new (its index is the entry count before the call), so the caller makes
// its data. Returns ~0u without memory to grow. Until reuse_submitted, calls return the same entry.
u32 reuse_take(ReuseOrder* r, u64 completed, bool* created);

// The entry reuse_take returned is used by submission `number`; the next take looks at the entry after.
void reuse_submitted(ReuseOrder* r, u32 entry, u64 number);

// Advance the cursor as each entry joins a batch, but keep the entries unavailable
// until its fence is assigned. No trimming or unrelated submissions during the batch.
inline void reuse_stage(ReuseOrder* r, u32 entry) {
    reuse_submitted(r, entry, ~0ull);
}

inline void reuse_commit_batch(ReuseOrder* r, const u32* entries, u32 count, u64 number) {
    for (u32 i = 0; i < count; i++)
        r->submissions[entries[i]] = number;
}

// Drops the oldest entry when its last submission finished (`<= completed`), compacting entry indices
// back into 0..count-1 by renaming the former last index (`*moved_from`) into `*dropped`. When
// `*moved_from != *dropped`, the caller moves its per-entry data from `*moved_from` into `*dropped`
// after releasing `*dropped`. Returns false if empty or the oldest entry is still in flight.
bool reuse_drop_oldest(ReuseOrder* r, u64 completed, u32* dropped, u32* moved_from);

inline u32 reuse_capacity(const ReuseOrder* r) {
    return r->capacity;
}

// For an owner whose queue provably never waits for other work (so waiting on it can't deadlock) and
// that wants a ceiling on the pool: the submission to wait for before the next take, so that take
// reuses the oldest entry instead of growing past `max_entries`. 0 while the pool is below the ceiling
// or its oldest entry is free (finished, or taken and not submitted yet).
inline u64 reuse_wait_point(const ReuseOrder* r, u64 completed, u32 max_entries) {
    if (r->count < max_entries)
        return 0;
    u64 last = r->submissions[r->order[r->oldest]];
    return last > completed ? last : 0;
}

void reuse_free(ReuseOrder* r);
