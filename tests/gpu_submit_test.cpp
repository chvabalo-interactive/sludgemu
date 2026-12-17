#include <windows.h>

#include <stdio.h>
#include <stdlib.h>

#include "gpu/gpu_submit_policy.h"

static int g_failures = 0;

#define CHECK(cond)                                                                                          \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                  \
            g_failures++;                                                                                    \
        }                                                                                                    \
    } while (0)

static void test_collect_policy() {
    // Empty or negative count never polls.
    CHECK(!gpu_collect_should_poll(0, 1000, 0));
    CHECK(!gpu_collect_should_poll(-1, 1000, 0));

    // Below force threshold: polls only when now >= next.
    CHECK(!gpu_collect_should_poll(1, 999, 1000));
    CHECK(gpu_collect_should_poll(1, 1000, 1000));
    CHECK(gpu_collect_should_poll(1, 1001, 1000));
    CHECK(!gpu_collect_should_poll(GPU_COLLECT_FORCE_COUNT - 1, 999, 1000));

    // At or above force threshold: bypasses cooldown.
    CHECK(gpu_collect_should_poll(GPU_COLLECT_FORCE_COUNT, 0, 100000));
    CHECK(gpu_collect_should_poll(GPU_COLLECT_FORCE_COUNT + 64, 500, 100000));

    // Next deadline resets to 0 on progress or empty ring, backs off otherwise.
    CHECK(gpu_collect_next_deadline(1, 10, 5000, 10000) == 0);
    CHECK(gpu_collect_next_deadline(0, 0, 5000, 10000) == 0);
    CHECK(gpu_collect_next_deadline(0, 1, 5000, 10000) == 15000);
    CHECK(gpu_collect_next_deadline(0, 500, 5000, 10000) == 15000);
}

static void test_tile_wait_target() {
    CHECK(gpu_tile_wait_target(false, 1, 10, 0) == 0);
    CHECK(gpu_tile_wait_target(true, 0, 10, 0) == 0);
    CHECK(gpu_tile_wait_target(true, 1, 0, 0) == 0);
    CHECK(gpu_tile_wait_target(true, 1, 5, 5) == 0);
    CHECK(gpu_tile_wait_target(true, 1, 5, 6) == 0);
    CHECK(gpu_tile_wait_target(true, 1, 6, 5) == 6);
    CHECK(gpu_tile_wait_target(true, 4, 42, 10) == 42);
}

// Multi-threaded protocol verification of the per-queue exec_lock -> g_submit_lock ordering
// between the tile queue, immediate/reserved follower queues, and retire-point snapshots.
// Proves the gpu.h invariant: every follower submission with lists is either counted before a
// tile submission's retire point OR waits for a tile submission that has already been signaled.
enum {
    STRESS_FOLLOWERS = 4,
    STRESS_TILE_ITERS = 25000,
    STRESS_FOLLOW_ITERS = 25000,
};

struct StressSlot {
    SRWLOCK exec_lock;
    u64 submitted;
    LONG64 executed;
    u64 tiles_waited;
    bool follows_tiles;
};

struct StressState {
    SRWLOCK submit_lock;
    StressSlot tile;
    StressSlot followers[STRESS_FOLLOWERS];
    LONG64 tile_signaled; // monotonic count of tile queue Signal() calls completed on CPU
    LONG64 tile_last;
    volatile long start_gate;
    volatile long uncovered_waits;
    u64* tile_retire[STRESS_FOLLOWERS];   // [t - 1] = follower.submitted seen right after tile t
    u64* follow_waited[STRESS_FOLLOWERS]; // [s - 1] = effective tiles_waited before follower s executed
};

static StressState g_stress;

static inline u64 stress_load_u64(const LONG64* p) {
    return (u64) * (const volatile LONG64*)p;
}

static inline void stress_store_u64(LONG64* p, u64 v) {
    InterlockedExchange64(p, (LONG64)v);
}

static DWORD WINAPI stress_tile_thread(void*) {
    while (!InterlockedCompareExchange(&g_stress.start_gate, 0, 0))
        YieldProcessor();

    for (u32 i = 0; i < STRESS_TILE_ITERS; i++) {
        AcquireSRWLockExclusive(&g_stress.tile.exec_lock);
        AcquireSRWLockExclusive(&g_stress.submit_lock);
        u64 number = ++g_stress.tile.submitted;
        ReleaseSRWLockExclusive(&g_stress.submit_lock);

        // Simulated tile_queue->Signal(tile_fence, number) outside g_submit_lock.
        stress_store_u64(&g_stress.tile_signaled, number);
        stress_store_u64(&g_stress.tile.executed, number);

        AcquireSRWLockExclusive(&g_stress.submit_lock);
        if (number > stress_load_u64(&g_stress.tile_last))
            stress_store_u64(&g_stress.tile_last, number);
        ReleaseSRWLockExclusive(&g_stress.submit_lock);
        ReleaseSRWLockExclusive(&g_stress.tile.exec_lock);

        // Caller takes gpu_retire_point() immediately after gpu_queue_execute(tile_queue) returns.
        AcquireSRWLockShared(&g_stress.submit_lock);
        for (u32 f = 0; f < STRESS_FOLLOWERS; f++)
            g_stress.tile_retire[f][number - 1] = g_stress.followers[f].submitted;
        ReleaseSRWLockShared(&g_stress.submit_lock);
    }
    return 0;
}

struct FollowerArg {
    u32 index;
    bool reserved_mode;
};

static DWORD WINAPI stress_follower_thread(void* param) {
    FollowerArg arg = *(const FollowerArg*)param;
    StressSlot& q = g_stress.followers[arg.index];
    while (!InterlockedCompareExchange(&g_stress.start_gate, 0, 0))
        YieldProcessor();

    for (u32 i = 0; i < STRESS_FOLLOW_ITERS; i++) {
        u64 number = 0;
        u64 effective_tile_wait = 0;
        if (arg.reserved_mode) {
            // gpu_queue_reserve
            AcquireSRWLockExclusive(&g_stress.submit_lock);
            number = ++q.submitted;
            ReleaseSRWLockExclusive(&g_stress.submit_lock);

            // gpu_queue_execute_reserved (no g_submit_lock needed on non-tile queue)
            AcquireSRWLockExclusive(&q.exec_lock);
            u64 tile_wait = gpu_tile_wait_target(q.follows_tiles, 1, stress_load_u64(&g_stress.tile_last),
                                                 q.tiles_waited);
            if (tile_wait) {
                if (tile_wait > stress_load_u64(&g_stress.tile_signaled))
                    InterlockedIncrement(&g_stress.uncovered_waits);
                q.tiles_waited = tile_wait;
            }
            effective_tile_wait = q.tiles_waited;
            stress_store_u64(&q.executed, number);
            ReleaseSRWLockExclusive(&q.exec_lock);
        } else {
            // gpu_queue_execute
            AcquireSRWLockExclusive(&q.exec_lock);
            AcquireSRWLockExclusive(&g_stress.submit_lock);
            number = ++q.submitted;
            u64 tile_wait = gpu_tile_wait_target(q.follows_tiles, 1, stress_load_u64(&g_stress.tile_last),
                                                 q.tiles_waited);
            if (tile_wait)
                q.tiles_waited = tile_wait;
            effective_tile_wait = q.tiles_waited;
            ReleaseSRWLockExclusive(&g_stress.submit_lock);

            if (tile_wait && tile_wait > stress_load_u64(&g_stress.tile_signaled))
                InterlockedIncrement(&g_stress.uncovered_waits);
            stress_store_u64(&q.executed, number);
            ReleaseSRWLockExclusive(&q.exec_lock);
        }
        g_stress.follow_waited[arg.index][number - 1] = effective_tile_wait;
    }
    return 0;
}

static void test_tile_follow_concurrency() {
    g_stress = {};
    InitializeSRWLock(&g_stress.submit_lock);
    InitializeSRWLock(&g_stress.tile.exec_lock);
    for (u32 f = 0; f < STRESS_FOLLOWERS; f++) {
        InitializeSRWLock(&g_stress.followers[f].exec_lock);
        g_stress.followers[f].follows_tiles = true;
        g_stress.tile_retire[f] = (u64*)calloc(STRESS_TILE_ITERS, sizeof(u64));
        g_stress.follow_waited[f] = (u64*)calloc(STRESS_FOLLOW_ITERS, sizeof(u64));
        CHECK(g_stress.tile_retire[f] != nullptr);
        CHECK(g_stress.follow_waited[f] != nullptr);
    }

    FollowerArg args[STRESS_FOLLOWERS];
    HANDLE threads[1 + STRESS_FOLLOWERS] = {};
    threads[0] = CreateThread(nullptr, 0, stress_tile_thread, nullptr, 0, nullptr);
    CHECK(threads[0] != nullptr);
    for (u32 f = 0; f < STRESS_FOLLOWERS; f++) {
        args[f] = {f, (f & 1u) != 0};
        threads[1 + f] = CreateThread(nullptr, 0, stress_follower_thread, &args[f], 0, nullptr);
        CHECK(threads[1 + f] != nullptr);
    }

    InterlockedExchange(&g_stress.start_gate, 1);
    DWORD wait_res = WaitForMultipleObjects(1 + STRESS_FOLLOWERS, threads, TRUE, 30000);
    CHECK(wait_res == WAIT_OBJECT_0);
    for (u32 i = 0; i < 1 + STRESS_FOLLOWERS; i++) {
        if (threads[i])
            CloseHandle(threads[i]);
    }

    CHECK(g_stress.uncovered_waits == 0);
    CHECK(g_stress.tile.submitted == STRESS_TILE_ITERS);
    CHECK(stress_load_u64(&g_stress.tile_last) == STRESS_TILE_ITERS);

    for (u32 f = 0; f < STRESS_FOLLOWERS; f++) {
        CHECK(g_stress.followers[f].submitted == STRESS_FOLLOW_ITERS);
        // Verify follow_waited is monotonic.
        for (u32 s = 1; s < STRESS_FOLLOW_ITERS; s++)
            CHECK(g_stress.follow_waited[f][s] >= g_stress.follow_waited[f][s - 1]);
        // For every tile submission t, every follower submission NOT included in tile t's retire
        // point (s > tile_retire[f][t - 1]) MUST have waited for >= t.
        for (u32 t = 1; t <= STRESS_TILE_ITERS; t++) {
            u64 retired_through = g_stress.tile_retire[f][t - 1];
            if (retired_through < STRESS_FOLLOW_ITERS) {
                u64 waited = g_stress.follow_waited[f][retired_through];
                if (waited < t) {
                    fprintf(stderr,
                            "FAIL tile-follow race: follower=%u tile=%u retired_through=%llu "
                            "first_after_waited=%llu\n",
                            f, t, (unsigned long long)retired_through, (unsigned long long)waited);
                    g_failures++;
                    break;
                }
            }
        }
        free(g_stress.tile_retire[f]);
        free(g_stress.follow_waited[f]);
    }
}

int main() {
    test_collect_policy();
    test_tile_wait_target();
    test_tile_follow_concurrency();
    if (g_failures) {
        fprintf(stderr, "gpu_submit_test: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("gpu_submit_test: OK\n");
    return 0;
}
