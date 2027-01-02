#include "gpu/shader_schedule.h"

#include <stdlib.h>

// --- the machine -------------------------------------------------------------------------------------

ShaderSchedule shader_schedule_for(u32 logical_processors, u64 physical_memory) {
    ShaderSchedule s;
    // Three quarters of the logical processors, 2 to 24: a worker is busy for
    // the whole of a compile (the driver's compiler runs on the calling thread), and the driver's compiles
    // run side by side well (eight at once took 1.24 times as long each).
    if (logical_processors == 0)
        logical_processors = 4;
    s.workers = logical_processors * 3 / 4;
    if (s.workers < 2)
        s.workers = 2;
    if (s.workers > SHADER_MAX_WORKERS)
        s.workers = SHADER_MAX_WORKERS;
    // Leave room for title work alongside both pools, but always let speculation make progress.
    // The driver pool has at least four threads; reserve two for urgent jobs.
    u32 drivers = s.workers < 4 ? 4 : s.workers;
    s.background = logical_processors > s.workers + 1 ? logical_processors - s.workers - 1 : 1;
    if (s.background > drivers - 2)
        s.background = drivers - 2;
    // A sixteenth of the memory: 1 GiB on a 16 GiB machine, enough for one of the largest programs
    // at a time, or for several ordinary ones next to it.
    s.compile_budget = physical_memory / 16;
    if (s.compile_budget < MiB(512))
        s.compile_budget = MiB(512);
    if (s.compile_budget > GiB(4))
        s.compile_budget = GiB(4);
    return s;
}

PipelineCompilePool pipeline_compile_pool_for(u32 logical_processors, u64 physical_memory, bool uma) {
    u32 lp = logical_processors ? logical_processors : 4u;
    if (uma) {
        u32 half = lp / 2u;
        u32 cap = physical_memory >= GiB(32) ? 10u : 8u;
        u32 threads = half < 4u ? 4u : (half > cap ? cap : half);
        u32 ahead = threads - 2u;
        if (physical_memory && physical_memory <= GiB(8) && ahead > 2u)
            ahead = 2u;
        else if (physical_memory && physical_memory <= GiB(16) && ahead > 4u)
            ahead = 4u;
        return {threads, ahead < 1u ? 1u : ahead};
    }
    ShaderSchedule s = shader_schedule_for(logical_processors, physical_memory);
    u32 threads = s.workers < 4u ? 4u : s.workers;
    u32 ahead = s.background;
    if (physical_memory >= GiB(16) && lp >= 8u) {
        u32 half_ahead = lp / 2u > 2u ? lp / 2u - 2u : 1u;
        if (half_ahead > ahead)
            ahead = half_ahead;
    }
    if (ahead > threads - 2u)
        ahead = threads - 2u;
    return {threads, ahead < 1u ? 1u : ahead};
}

// --- compile admission -------------------------------------------------------------------------------

// Measured with DXC at -O3 (peak private bytes against HLSL size): from about 100 to 250 bytes per byte
// of HLSL, 250 for the largest program seen (4 MB of HLSL, 987 MiB). The estimate takes the worst, so
// the budget holds whatever the program is like; the base is the compiler's own.
#define COMPILE_BASE_BYTES     MiB(4)
#define COMPILE_BYTES_PER_BYTE 256

u64 shader_compile_cost(u64 hlsl_bytes) {
    return COMPILE_BASE_BYTES + hlsl_bytes * COMPILE_BYTES_PER_BYTE;
}

bool shader_compile_admitted(u64 in_flight, u64 cost, u64 budget, u64 commit_room, bool blocked) {
    if (blocked)
        return true;
    // The compiles running are counted against the room again, as most of what they will take is not
    // committed yet: a compile grows to its peak over its run.
    return in_flight + cost <= commit_room && (in_flight == 0 || in_flight + cost <= budget);
}

// --- the background queue ----------------------------------------------------------------------------

// The order: cost in the high 24 bits (capped: 16 MiB of code or HLSL, which only makes the costliest
// jobs equal), a sequence
// number below, so that equal costs run first queued first.
#define ORDER_SEQUENCE_BITS 40
#define ORDER_COST_MAX      ((1ull << (64 - ORDER_SEQUENCE_BITS)) - 1)

static u64 order_of(u64 cost, u64 sequence) {
    if (cost > ORDER_COST_MAX)
        cost = ORDER_COST_MAX;
    return cost << ORDER_SEQUENCE_BITS | (sequence & ((1ull << ORDER_SEQUENCE_BITS) - 1));
}

bool shader_job_heap_init(ShaderJobHeap* heap, u32 capacity) {
    heap->entries = (ShaderJobHeap::Entry*)malloc((usize)capacity * sizeof(ShaderJobHeap::Entry));
    heap->count = 0;
    heap->capacity = heap->entries ? capacity : 0;
    heap->sequence = 0;
    return heap->entries != nullptr;
}

void shader_job_heap_free(ShaderJobHeap* heap) {
    free(heap->entries);
    heap->entries = nullptr;
    heap->count = heap->capacity = 0;
}

bool shader_job_heap_push(ShaderJobHeap* heap, const ShaderJob& job, u64 cost) {
    if (heap->count == heap->capacity)
        return false;
    ShaderJobHeap::Entry entry = {order_of(cost, heap->sequence++), job};
    // Up from the new leaf while the parent comes later.
    u32 i = heap->count++;
    while (i > 0) {
        u32 parent = (i - 1) / 2;
        if (heap->entries[parent].order <= entry.order)
            break;
        heap->entries[i] = heap->entries[parent];
        i = parent;
    }
    heap->entries[i] = entry;
    return true;
}

bool shader_job_heap_peek(const ShaderJobHeap* heap, ShaderJob* job) {
    if (heap->count == 0)
        return false;
    *job = heap->entries[0].job;
    return true;
}

u64 shader_job_heap_top_cost(const ShaderJobHeap* heap) {
    return heap->count ? heap->entries[0].order >> ORDER_SEQUENCE_BITS : ~0ull;
}

bool shader_job_heap_pop(ShaderJobHeap* heap, ShaderJob* job) {
    if (heap->count == 0)
        return false;
    *job = heap->entries[0].job;
    ShaderJobHeap::Entry last = heap->entries[--heap->count];
    // The last leaf down from the root while a child comes first.
    u32 i = 0;
    for (;;) {
        u32 child = 2 * i + 1;
        if (child >= heap->count)
            break;
        if (child + 1 < heap->count && heap->entries[child + 1].order < heap->entries[child].order)
            child++;
        if (last.order <= heap->entries[child].order)
            break;
        heap->entries[i] = heap->entries[child];
        i = child;
    }
    if (heap->count)
        heap->entries[i] = last;
    return true;
}

// --- picking ------------------------------------------------------------------------------------------

ShaderPick shader_pick(const ShaderQueueState& s) {
    if (s.requested)
        return PICK_REQUESTED;
    if (s.compile_waiting &&
        shader_compile_admitted(s.compile_in_flight, s.compile_cost, s.compile_budget, s.commit_room, false))
        return PICK_COMPILE;
    if (s.queued)
        return PICK_QUEUED;
    return PICK_NOTHING;
}

// --- the wait budget ----------------------------------------------------------------------------------

void shader_wait_budget_init(ShaderWaitBudget* b, u64 now_us) {
    b->balance_us = SHADER_WAIT_BURST_US;
    b->stamp_us = now_us;
    b->waiters = 0;
}

// Brings the balance up to `now_us`: refilled all along (up to the burst), drained while waits run.
static void advance(ShaderWaitBudget* b, u64 now_us) {
    if (now_us <= b->stamp_us)
        return; // threads read the clock before taking the lock, so `now_us` may lag a little
    s64 elapsed = (s64)(now_us - b->stamp_us);
    b->balance_us += elapsed / SHADER_WAIT_REFILL_SHARE;
    if (b->waiters)
        b->balance_us -= elapsed;
    if (b->balance_us > SHADER_WAIT_BURST_US)
        b->balance_us = SHADER_WAIT_BURST_US;
    if (b->balance_us < -(s64)SHADER_WAIT_BURST_US)
        b->balance_us = -(s64)SHADER_WAIT_BURST_US;
    b->stamp_us = now_us;
}

u64 shader_wait_budget_begin(ShaderWaitBudget* b, u64 now_us, bool dispatch) {
    advance(b, now_us);
    if (dispatch) {
        b->waiters++;
        return SHADER_WAIT_NO_DEADLINE;
    }
    if (b->balance_us <= 0)
        return 0;
    b->waiters++;
    // While waits run the balance drains at the wall time less the refill, so it reaches zero after
    // balance * SHARE / (SHARE - 1); at least a microsecond, so never 0.
    u64 left = (u64)b->balance_us;
    return b->stamp_us + left * SHADER_WAIT_REFILL_SHARE / (SHADER_WAIT_REFILL_SHARE - 1);
}

void shader_wait_budget_end(ShaderWaitBudget* b, u64 now_us) {
    advance(b, now_us);
    if (b->waiters)
        b->waiters--;
}

u32 shader_dxil_shrink_wait_ms(u64 last_shrink_ms, u64 now_ms, u32 interval_ms) {
    if (!interval_ms || !last_shrink_ms)
        return 0;
    s64 elapsed = (s64)(now_ms - last_shrink_ms);
    if (elapsed < 0)
        return interval_ms;
    if ((u64)elapsed >= (u64)interval_ms)
        return 0;
    return (u32)((u64)interval_ms - (u64)elapsed);
}

StallVerdict shader_stall_verdict(const StallClock& c) {
    if (!c.items)
        return STALL_NONE;
    if (c.last_any_progress_us && c.now_us > c.last_any_progress_us &&
        c.now_us - c.last_any_progress_us >= STALL_NO_PROGRESS_FAILSAFE_US)
        return STALL_NO_PROGRESS;
    if (c.last_blocking_progress_us && c.now_us > c.last_blocking_progress_us &&
        c.now_us - c.last_blocking_progress_us >= STALL_NO_BLOCKING_PROGRESS_US)
        return STALL_NO_BLOCKING_PROGRESS;
    if (c.oldest_item_begin_us && c.now_us > c.oldest_item_begin_us &&
        c.now_us - c.oldest_item_begin_us >= STALL_ITEM_MAX_US)
        return STALL_ITEM_TOO_LONG;
    return STALL_PRODUCTIVE;
}
