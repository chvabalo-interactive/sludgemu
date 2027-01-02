// The shader workers' scheduling decisions: how many workers and how much memory a machine gives them,
// compile admission against the memory budget, the queue of programs waiting for memory (cheapest first,
// first queued first among equals), which job a worker takes next and the budget of the title's waits.

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "core/workload_budget.h"
#include "gpu/shader_schedule.h"
#include "test.h"

static void test_schedule_for_machine() {
    // Three quarters of the logical processors, 2 to SHADER_MAX_WORKERS.
    ShaderSchedule s = shader_schedule_for(20, GiB(32));
    CHECK(s.workers == 15);
    CHECK(s.background == 4); // the 20 processors less 15 workers less one for the title
    CHECK(s.compile_budget == GiB(2));
    CHECK(shader_schedule_for(8, GiB(16)).workers == 6);
    CHECK(shader_schedule_for(8, GiB(16)).background == 1);
    CHECK(shader_schedule_for(64, GiB(16)).workers == SHADER_MAX_WORKERS);
    CHECK(shader_schedule_for(64, GiB(16)).background == SHADER_MAX_WORKERS - 2);
    CHECK(shader_schedule_for(2, GiB(8)).background == 1);
    // Few or unknown processors: still two workers (unknown counts as four).
    for (u32 n = 0; n <= 3; n++)
        CHECK(shader_schedule_for(n, GiB(8)).workers == (n == 0 ? 3u : 2u));
    for (u32 n = 0; n <= 128; n++) {
        s = shader_schedule_for(n, GiB(16));
        CHECK(s.workers >= 2 && s.workers <= SHADER_MAX_WORKERS);
        CHECK(s.background >= 1);
        CHECK(s.background + 2 <= (s.workers < 4 ? 4 : s.workers));
        if (n > s.workers + 1)
            CHECK(s.background + s.workers < n);
    }
    // The budget has a floor (memory unknown or a small machine) and a ceiling.
    CHECK(shader_schedule_for(8, 0).compile_budget == MiB(512));
    CHECK(shader_schedule_for(8, GiB(4)).compile_budget == MiB(512));
    CHECK(shader_schedule_for(8, GiB(256)).compile_budget == GiB(4));
}

// Commit enough for anything.
#define ROOM (~0ull)

static void test_compile_admission() {
    // The estimate grows with the HLSL; the largest program seen (4 MB of HLSL) took 987 MiB.
    CHECK(shader_compile_cost(0) > 0);
    CHECK(shader_compile_cost(4082777) >= MiB(987));
    CHECK(shader_compile_cost(20000) < MiB(16));
    u64 huge = shader_compile_cost(4082777);
    u64 large = shader_compile_cost(2700000);
    u64 ordinary = shader_compile_cost(30000);
    u64 budget = GiB(1);
    // Nothing running: anything starts, even a compile larger than the whole budget.
    CHECK(shader_compile_admitted(0, huge, MiB(512), ROOM, false));
    // One of the largest running: another waits, ordinary ones fit next to it.
    CHECK(!shader_compile_admitted(huge, large, budget, ROOM, false));
    CHECK(shader_compile_admitted(large, ordinary, budget, ROOM, false));
    CHECK(!shader_compile_admitted(large, large, budget, ROOM, false));
    // On a 32 GiB machine the two largest run at once, not a third large one with them.
    u64 budget32 = shader_schedule_for(24, GiB(32)).compile_budget;
    u64 second = shader_compile_cost(3375245);
    CHECK(shader_compile_admitted(huge, second, budget32, ROOM, false));
    CHECK(!shader_compile_admitted(huge + second, large, budget32, ROOM, false));
    CHECK(shader_compile_admitted(2 * large, large, budget32, ROOM, false));
    CHECK(!shader_compile_admitted(3 * large, large, budget32, ROOM, false));
    // Up to the budget exactly.
    CHECK(shader_compile_admitted(budget - ordinary, ordinary, budget, ROOM, false));
    CHECK(!shader_compile_admitted(budget - ordinary + 1, ordinary, budget, ROOM, false));
    // A title thread is blocked on it: always.
    CHECK(shader_compile_admitted(budget, huge, budget, ROOM, true));
    CHECK(shader_compile_admitted(4 * huge, huge, budget, ROOM, true));
    // The system short of commit: compiles nothing waits for wait even when nothing compiles (a
    // compile running the system out of commit stops the title), counting the running ones again.
    CHECK(!shader_compile_admitted(0, huge, budget, huge - 1, false));
    CHECK(shader_compile_admitted(0, huge, budget, huge, false));
    CHECK(!shader_compile_admitted(ordinary, ordinary, budget, 2 * ordinary - 1, false));
    CHECK(shader_compile_admitted(ordinary, ordinary, budget, 2 * ordinary, false));
    CHECK(!shader_compile_admitted(0, ordinary, budget, 0, false));
    // A title thread is blocked on it: whatever the commit.
    CHECK(shader_compile_admitted(0, huge, budget, 0, true));
    // Draws that skip what isn't built make each program they skip urgent without blocking on it: many
    // of the largest at once. Admitted that way they still fit the budget; one past it waits.
    u64 in_flight = 0;
    u32 started = 0;
    for (u32 i = 0; i < SHADER_MAX_WORKERS; i++) {
        if (!shader_compile_admitted(in_flight, huge, budget32, ROOM, false))
            continue;
        in_flight += huge;
        started++;
    }
    CHECK(started == 2 && in_flight <= budget32);
}

static ShaderJob job_with(uintptr_t id) {
    return {nullptr, nullptr, (void*)id};
}

static void test_job_heap_order() {
    ShaderJobHeap heap;
    CHECK(shader_job_heap_init(&heap, 8));
    ShaderJob job;
    CHECK(!shader_job_heap_peek(&heap, &job));
    CHECK(!shader_job_heap_pop(&heap, &job));
    // Cheapest first; equal costs (the quick function jobs at 0) in the order queued.
    const u64 costs[8] = {500, 0, 77696, 0, 1200, 500, 0, 110016};
    for (u32 i = 0; i < 8; i++)
        CHECK(shader_job_heap_push(&heap, job_with(i), costs[i]));
    CHECK(!shader_job_heap_push(&heap, job_with(99), 1)); // full
    const uintptr_t expected[8] = {1, 3, 6, 0, 5, 4, 2, 7};
    CHECK(shader_job_heap_peek(&heap, &job) && (uintptr_t)job.context == 1);
    for (u32 i = 0; i < 8; i++) {
        CHECK(shader_job_heap_top_cost(&heap) == costs[expected[i]]);
        CHECK(shader_job_heap_pop(&heap, &job) && (uintptr_t)job.context == expected[i]);
    }
    CHECK(heap.count == 0);
    CHECK(shader_job_heap_top_cost(&heap) == ~0ull);
    // Costs past the order's range only tie with each other.
    CHECK(shader_job_heap_push(&heap, job_with(1), u64(1) << 40));
    CHECK(shader_job_heap_push(&heap, job_with(2), u64(1) << 41));
    CHECK(shader_job_heap_push(&heap, job_with(3), 5));
    CHECK(shader_job_heap_pop(&heap, &job) && (uintptr_t)job.context == 3);
    CHECK(shader_job_heap_pop(&heap, &job) && (uintptr_t)job.context == 1);
    CHECK(shader_job_heap_pop(&heap, &job) && (uintptr_t)job.context == 2);
    shader_job_heap_free(&heap);

    // Against a sort, with jobs going in and out in between.
    CHECK(shader_job_heap_init(&heap, 4096));
    u64 model_order[4096];
    uintptr_t model_id[4096];
    u32 model_count = 0;
    u32 seed = 12345;
    uintptr_t next_id = 0;
    bool same = true;
    for (u32 step = 0; step < 20000 && same; step++) {
        seed = seed * 1103515245 + 12345;
        bool push = model_count == 0 || (model_count < 4096 && (seed >> 16) % 3 != 0);
        if (push) {
            seed = seed * 1103515245 + 12345;
            u64 cost = (seed >> 16) % 64;
            // The model's order: cost, then the sequence (the id counts pushes).
            model_order[model_count] = cost << 32 | next_id;
            model_id[model_count++] = next_id;
            same &= shader_job_heap_push(&heap, job_with(next_id++), cost);
        } else {
            u32 first = 0;
            for (u32 i = 1; i < model_count; i++)
                if (model_order[i] < model_order[first])
                    first = i;
            same &= shader_job_heap_pop(&heap, &job) && (uintptr_t)job.context == model_id[first];
            model_order[first] = model_order[--model_count];
            model_id[first] = model_id[model_count];
        }
    }
    CHECK(same);
    CHECK(heap.count == model_count);
    shader_job_heap_free(&heap);
}

static ShaderQueueState idle_queues() {
    ShaderQueueState s;
    memset(&s, 0, sizeof(s));
    s.compile_budget = GiB(1);
    s.commit_room = ROOM;
    return s;
}

static void test_pick() {
    ShaderQueueState s = idle_queues();
    CHECK(shader_pick(s) == PICK_NOTHING);
    // Requested work first, whatever is queued or waits for memory.
    s.requested = 1;
    s.queued = 5;
    s.compile_waiting = true;
    s.compile_cost = MiB(100);
    CHECK(shader_pick(s) == PICK_REQUESTED);
    // A compile that waited for memory, once it fits, ahead of queued jobs (it holds its HLSL).
    s.requested = 0;
    CHECK(shader_pick(s) == PICK_COMPILE);
    s.compile_in_flight = GiB(1) - MiB(50);
    CHECK(shader_pick(s) == PICK_QUEUED);
    s.queued = 0;
    CHECK(shader_pick(s) == PICK_NOTHING);
    s.compile_in_flight = GiB(1) - MiB(100);
    CHECK(shader_pick(s) == PICK_COMPILE);
    // One larger than the whole budget once nothing compiles.
    s.compile_cost = GiB(3);
    CHECK(shader_pick(s) == PICK_NOTHING);
    s.compile_in_flight = 0;
    CHECK(shader_pick(s) == PICK_COMPILE);
    // Not while the system is short of commit, even with nothing compiling; queued jobs still run.
    s.commit_room = GiB(3) - 1;
    CHECK(shader_pick(s) == PICK_NOTHING);
    s.queued = 1;
    CHECK(shader_pick(s) == PICK_QUEUED);
    s.commit_room = GiB(3);
    CHECK(shader_pick(s) == PICK_COMPILE);
}

#define BURST SHADER_WAIT_BURST_US
#define SHARE SHADER_WAIT_REFILL_SHARE

// How long waits starting with `balance` left may run back to back until it reaches `floor`.
static u64 drain_time(s64 balance, s64 floor) {
    return (u64)(balance - floor) * SHARE / (SHARE - 1);
}

static void test_wait_budget() {
    ShaderWaitBudget b;
    u64 t = 5000000;
    shader_wait_budget_init(&b, t);
    // A full burst: a draw waits until it is spent, with the refill running meanwhile.
    u64 deadline = shader_wait_budget_begin(&b, t, false);
    CHECK(deadline == t + drain_time(BURST, 0));
    CHECK(b.waiters == 1);
    // A wait starting meanwhile on another thread gets the same deadline: the title is blocked once.
    u64 other = shader_wait_budget_begin(&b, t + 300000, false);
    CHECK(other + 1 >= deadline && other <= deadline + 1);
    shader_wait_budget_end(&b, t + 400000);
    CHECK(b.waiters == 1);
    shader_wait_budget_end(&b, deadline);
    CHECK(b.waiters == 0);
    CHECK(b.balance_us >= -1 && b.balance_us <= 1);
    // Spent: draws don't wait; dispatches wait without a deadline, drawing the balance below zero.
    t = deadline;
    CHECK(shader_wait_budget_begin(&b, t, false) == 0);
    CHECK(b.waiters == 0);
    CHECK(shader_wait_budget_begin(&b, t, true) == SHADER_WAIT_NO_DEADLINE);
    CHECK(b.waiters == 1);
    // A draw starting while the dispatch waits doesn't wait (it would wait past zero).
    CHECK(shader_wait_budget_begin(&b, t + 100000, false) == 0);
    shader_wait_budget_end(&b, t + 750000);
    s64 expected = 0 - 750000 + 750000 / SHARE;
    CHECK(b.balance_us >= expected - 1 && b.balance_us <= expected + 1);
    // Refilled at a share of the time passing: back to zero, then waits for draws again.
    t += 750000;
    u64 back = t + (u64)(-expected) * SHARE;
    CHECK(shader_wait_budget_begin(&b, back - 1000, false) == 0);
    t = back + 400000; // 100 ms of waiting time earned
    deadline = shader_wait_budget_begin(&b, t, false);
    u64 want = t + drain_time(400000 / SHARE, 0);
    CHECK(deadline + 2 >= want && deadline <= want + 2);
    // A wait overrunning its deadline (late wake-up) pays it back before the next one.
    shader_wait_budget_end(&b, deadline + 20000);
    CHECK(b.balance_us < 0 && b.balance_us > -20000);
    CHECK(shader_wait_budget_begin(&b, deadline + 20000, false) == 0);
    CHECK(shader_wait_budget_begin(&b, deadline + 20000 + 20000 * SHARE, false) != 0);
    shader_wait_budget_end(&b, deadline + 20000 + 20000 * SHARE);
    // A long dispatch wait takes the balance down to minus the burst only: draws wait again soon after.
    t = deadline + 20000 + 20000 * SHARE + 1000;
    CHECK(shader_wait_budget_begin(&b, t, true) == SHADER_WAIT_NO_DEADLINE);
    shader_wait_budget_end(&b, t + 30000000);
    CHECK(b.balance_us == -(s64)BURST);
    // The refill stops at the burst, however long nothing waits.
    t = deadline + 3600000000ull;
    deadline = shader_wait_budget_begin(&b, t, false);
    CHECK(deadline == t + drain_time(BURST, 0));
    shader_wait_budget_end(&b, t + 1000);
    // A clock read before another thread took the lock (lagging the stamp) changes nothing.
    s64 balance = b.balance_us;
    shader_wait_budget_end(&b, t);
    CHECK(b.balance_us == balance && b.waiters == 0);
}

// Threads waiting for builds of random lengths for draws, against the bounds the budget promises: no
// stall longer than draining the burst, and no more waiting over any 30 s than the burst and the refill.
// (Dispatches wait for their builds whatever the budget.) Simulated in steps of a millisecond (a wait ends at
// the first step past its deadline: an overrun of up to a step, paid back).
#define SIM_STEP_US  1000
#define SIM_STEPS    600000 // ten minutes
#define SIM_THREADS  5
#define SIM_WINDOW   30000 // steps
#define SIM_SLACK_US 20000

static void test_wait_budget_bounds() {
    ShaderWaitBudget b;
    shader_wait_budget_init(&b, 0);
    struct Thread {
        u64 until; // waiting: the build's end or the deadline, whichever comes first; else the next wait
        bool waiting;
    } threads[SIM_THREADS] = {};
    static u8 blocked[SIM_STEPS];
    u32 seed = 777;
    u64 run = 0, longest_run = 0, skipped = 0, waits = 0;
    for (u32 step = 0; step < SIM_STEPS; step++) {
        u64 now = (u64)step * SIM_STEP_US;
        bool any = false;
        for (u32 i = 0; i < SIM_THREADS; i++) {
            Thread& th = threads[i];
            if (th.waiting && now >= th.until) {
                shader_wait_budget_end(&b, now);
                th.waiting = false;
                seed = seed * 1103515245 + 12345;
                th.until = now + (seed >> 16) % 40 * 1000; // records for up to 40 ms, then needs a build
            }
            if (!th.waiting && now >= th.until) {
                seed = seed * 1103515245 + 12345;
                // Builds from a millisecond to 20 s, mostly short.
                u32 r = (seed >> 16) % 100;
                u64 build = r < 70   ? (u64)(r + 1) * 2000
                            : r < 95 ? (u64)(r - 69) * 100000
                                     : (u64)(r - 94) * 4000000;
                u64 deadline = shader_wait_budget_begin(&b, now, false);
                if (deadline) {
                    th.waiting = true;
                    th.until = now + build < deadline ? now + build : deadline;
                    waits++;
                } else {
                    skipped++;
                    th.until = now + 33000; // tries again next frame
                }
            }
            any |= th.waiting;
        }
        blocked[step] = any;
        run = any ? run + 1 : 0;
        if (run > longest_run)
            longest_run = run;
    }
    CHECK(waits > 1000 && skipped > 1000); // the budget was spent often, and refilled often
    CHECK(longest_run * SIM_STEP_US <= drain_time(BURST, 0) + SIM_SLACK_US);
    u64 in_window = 0, most = 0;
    for (u32 step = 0; step < SIM_STEPS; step++) {
        in_window += blocked[step];
        if (step >= SIM_WINDOW)
            in_window -= blocked[step - SIM_WINDOW];
        if (in_window > most)
            most = in_window;
    }
    CHECK(most * SIM_STEP_US <= BURST + (u64)SIM_WINDOW * SIM_STEP_US / SHARE + SIM_SLACK_US);
}

static void test_dxil_shrink_wait() {
    // Zero interval or never shrunk yet: due immediately.
    CHECK(shader_dxil_shrink_wait_ms(1000, 1000, 0) == 0);
    CHECK(shader_dxil_shrink_wait_ms(0, 1, 5000) == 0);
    CHECK(shader_dxil_shrink_wait_ms(0, 50000, 5000) == 0);
    // Just shrunk or partial interval elapsed (trickle wakeup keeps remaining time instead of resetting).
    CHECK(shader_dxil_shrink_wait_ms(10000, 10000, 5000) == 5000);
    CHECK(shader_dxil_shrink_wait_ms(10000, 11234, 5000) == 3766);
    CHECK(shader_dxil_shrink_wait_ms(10000, 14999, 5000) == 1);
    // Exact boundary and overdue: due now.
    CHECK(shader_dxil_shrink_wait_ms(10000, 15000, 5000) == 0);
    CHECK(shader_dxil_shrink_wait_ms(10000, 75800, 5000) == 0);
    // Stale clock behind a concurrent claim: signed negative elapsed waits a full interval (no wrap).
    CHECK(shader_dxil_shrink_wait_ms(10000, 9995, 5000) == 5000);
    CHECK(shader_dxil_shrink_wait_ms(10000, 1, 5000) == 5000);
    // 64-bit tick wraparound: remaining time and due boundary still compute accurately.
    const u64 near_max = ~0ull - 99;
    CHECK(shader_dxil_shrink_wait_ms(near_max, 50, 5000) == 4850);
    CHECK(shader_dxil_shrink_wait_ms(near_max, 4900, 5000) == 0);
    CHECK(shader_dxil_shrink_wait_ms(near_max, 5000, 5000) == 0);
}

static void test_stall_verdict() {
    // Idle: no stall.
    StallClock c = {};
    CHECK(shader_stall_verdict(c) == STALL_NONE);

    // Productive for 20 minutes with blocking progress every 10 s.
    u64 start = 1000000ull;
    c.items = 1;
    c.oldest_item_begin_us = start;
    c.last_any_progress_us = start;
    c.last_blocking_progress_us = start;
    for (u64 t = start; t <= start + 1200000000ull; t += 10000000ull) {
        c.now_us = t;
        // Simulate items cycling under 900 s.
        if (t > start && (t - start) % 600000000ull == 0)
            c.oldest_item_begin_us = t;
        c.last_any_progress_us = t;
        c.last_blocking_progress_us = t;
        CHECK(shader_stall_verdict(c) == STALL_PRODUCTIVE);
    }

    // Trips after 300 s with only speculative progress.
    c = {start + 299000000ull, start + 299000000ull, start, start, 1};
    CHECK(shader_stall_verdict(c) == STALL_PRODUCTIVE);
    c.now_us = start + 300000000ull;
    c.last_any_progress_us = c.now_us;
    CHECK(shader_stall_verdict(c) == STALL_NO_BLOCKING_PROGRESS);
    // Re-arms after blocking progress.
    c.last_blocking_progress_us = c.now_us;
    CHECK(shader_stall_verdict(c) == STALL_PRODUCTIVE);

    // Trips on a 900 s item even while other progress happens.
    c = {start + 899000000ull, start + 899000000ull, start + 899000000ull, start, 2};
    CHECK(shader_stall_verdict(c) == STALL_PRODUCTIVE);
    c.now_us = start + 900000000ull;
    c.last_any_progress_us = c.now_us;
    c.last_blocking_progress_us = c.now_us;
    CHECK(shader_stall_verdict(c) == STALL_ITEM_TOO_LONG);

    // Trips after 180 s with no progress at all.
    c = {start + 179000000ull, start, start, start, 1};
    CHECK(shader_stall_verdict(c) == STALL_PRODUCTIVE);
    c.now_us = start + 180000000ull;
    CHECK(shader_stall_verdict(c) == STALL_NO_PROGRESS);

    // Replay a recorded long compile stall: continuous stall since 134 s with waits completing
    // every <= 25 s -> must NOT trip at 734 s (600 s total).
    u64 t_134 = 134000000ull;
    u64 t_734 = 734000000ull;
    c.items = 1;
    c.now_us = t_734;
    c.oldest_item_begin_us = t_734 - 25000000ull;
    c.last_any_progress_us = t_734 - 4000000ull;
    c.last_blocking_progress_us = t_734 - 25000000ull;
    (void)t_134;
    CHECK(shader_stall_verdict(c) == STALL_PRODUCTIVE);
}

static void test_pipeline_compile_pool() {
    // 780M (16T / 24 GiB UMA): 8 threads, 6 background, 2 reserved for urgent work.
    PipelineCompilePool p = pipeline_compile_pool_for(16, GiB(24), true);
    CHECK(p.threads == 8 && p.max_ahead == 6);
    p = pipeline_compile_pool_for(16, GiB(16), true);
    CHECK(p.threads == 8 && p.max_ahead == 4);
    p = pipeline_compile_pool_for(8, GiB(16), true);
    CHECK(p.threads == 4 && p.max_ahead == 2);
    p = pipeline_compile_pool_for(24, GiB(32), true);
    CHECK(p.threads == 10 && p.max_ahead == 8);
    p = pipeline_compile_pool_for(16, GiB(32), false);
    CHECK(p.threads == 12 && p.max_ahead == 6);
    p = pipeline_compile_pool_for(20, GiB(32), false);
    CHECK(p.threads == 15 && p.max_ahead == 8);
    for (u32 n = 0; n <= 128; n++) {
        for (int uma = 0; uma < 2; uma++) {
            p = pipeline_compile_pool_for(n, GiB(16), uma != 0);
            CHECK(p.threads >= 4 && p.max_ahead >= 1 && p.max_ahead + 2 <= p.threads);
        }
    }
}

static void test_workload_budget() {
    const u32 lps[] = {4, 8, 16, 32};
    for (u32 i = 0; i < 4; i++) {
        u32 lp = lps[i];
        u32 max_t = workload_budget_dstorage_max_threads(lp);
        u32 cap_urg = workload_budget_dstorage_cap(lp, 1);
        CHECK(max_t >= 2 && max_t <= 12);
        CHECK(workload_budget_dstorage_cap(lp, 0) == max_t);
        CHECK(cap_urg >= 2 && cap_urg <= max_t);
        // Zero-starvation: forward progress always allowed when idle.
        CHECK(workload_budget_ahead_allowed(lp, 0, 0, lp));
        CHECK(workload_budget_bg_shader_allowed(lp, 0, lp, lp));
    }
    // Specific 16-LP (7840HS) expectations: 8 idle decoders, smooth step down under urgent PSO pressure.
    CHECK(workload_budget_dstorage_max_threads(16) == 8);
    CHECK(workload_budget_dstorage_cap(16, 0) == 8);
    CHECK(workload_budget_dstorage_cap(16, 1) == 6);
    CHECK(workload_budget_dstorage_cap(16, 2) == 4);
    CHECK(workload_budget_ahead_allowed(16, 1, 0, 4));
    CHECK(workload_budget_ahead_allowed(16, 1, 0, 14)); // full LP budget when urgent == 0
    CHECK(!workload_budget_ahead_allowed(16, 2, 4, 8));
    CHECK(!workload_budget_bg_shader_allowed(16, 2, 4, 8));
    CHECK(workload_budget_bg_shader_allowed(16, 0, 4, 8));
    // Active & waiter counter sanity (enter/leave clamp at 0).
    CHECK(workload_active(WORKLOAD_DSTORAGE) == 0);
    CHECK(workload_enter(WORKLOAD_DSTORAGE) == 1);
    CHECK(workload_active(WORKLOAD_DSTORAGE) == 1);
    CHECK(workload_leave(WORKLOAD_DSTORAGE) == 0);
    CHECK(workload_leave(WORKLOAD_DSTORAGE) == 0);
    CHECK(workload_active(WORKLOAD_DSTORAGE) == 0);
    CHECK(workload_waiters(WORKLOAD_BG_SHADER) == 0);
    workload_wait_enter(WORKLOAD_BG_SHADER);
    CHECK(workload_waiters(WORKLOAD_BG_SHADER) == 1);
    workload_wait_leave(WORKLOAD_BG_SHADER);
    workload_wait_leave(WORKLOAD_BG_SHADER);
    CHECK(workload_waiters(WORKLOAD_BG_SHADER) == 0);
}

static DWORD WINAPI workload_underflow_worker(LPVOID) {
    for (u32 i = 0; i < 4000; i++) {
        workload_enter(WORKLOAD_AHEAD_COMPILE);
        workload_leave(WORKLOAD_AHEAD_COMPILE);
        workload_leave(WORKLOAD_AHEAD_COMPILE); // deliberate extra leave exercises CAS zero clamp
        workload_wait_enter(WORKLOAD_AHEAD_COMPILE);
        workload_wait_leave(WORKLOAD_AHEAD_COMPILE);
        workload_wait_leave(WORKLOAD_AHEAD_COMPILE);
    }
    return 0;
}

static void test_workload_budget_concurrent_clamp() {
    HANDLE threads[8] = {};
    for (u32 i = 0; i < ARRAY_COUNT(threads); i++) {
        threads[i] = CreateThread(nullptr, 0, workload_underflow_worker, nullptr, 0, nullptr);
        CHECK(threads[i] != nullptr);
    }
    WaitForMultipleObjects(ARRAY_COUNT(threads), threads, TRUE, INFINITE);
    for (u32 i = 0; i < ARRAY_COUNT(threads); i++)
        CloseHandle(threads[i]);
    CHECK(workload_active(WORKLOAD_AHEAD_COMPILE) == 0);
    CHECK(workload_waiters(WORKLOAD_AHEAD_COMPILE) == 0);
    // Single enter/leave after heavy underflow stress must behave accurately.
    CHECK(workload_enter(WORKLOAD_AHEAD_COMPILE) == 1);
    CHECK(workload_leave(WORKLOAD_AHEAD_COMPILE) == 0);
}

void test_shader_schedule() {
    test_schedule_for_machine();
    test_pipeline_compile_pool();
    test_workload_budget();
    test_workload_budget_concurrent_clamp();
    test_compile_admission();
    test_job_heap_order();
    test_pick();
    test_wait_budget();
    test_wait_budget_bounds();
    test_dxil_shrink_wait();
    test_stall_verdict();
}
