// Frame pacing (hle/d3d12/frame_pacing.h): the display timeline across changes of the frame interval, and
// late frames on displays with fixed and variable refresh.

#include "core/memory.h"
#include "gpu/presenter.h"
#include "hle/d3d12/counter_watch.h"
#include "hle/d3d12/frame_pacing.h"
#include "test.h"

u64 presenter_completed() { // frames here have no GPU work to wait for
    return 0;
}

static bool g_vrr;

bool presenter_display_vrr() {
    return g_vrr;
}

void presenter_signal_completed(u64, HANDLE event) {
    SetEvent(event);
}

// Runs `frames` frames and returns the milliseconds they took.
static u64 run_frames(u32 frames) {
    u64 start = GetTickCount64();
    for (u32 i = 0; i < frames; i++) {
        FrameToken token = 0;
        CHECK(frame_wait_event(FRAME_EVENT_ORIGIN, 2000, nullptr, 0, &token) == S_OK);
        frame_on_present(token, 0);
    }
    return GetTickCount64() - start;
}

// Presents a frame 130 ms after its start, with 100 ms between vblanks, and returns the milliseconds until
// it flips.
static u64 late_flip() {
    run_frames(2); // in step with the timeline
    FrameToken token = 0;
    CHECK(frame_wait_event(FRAME_EVENT_ORIGIN, 2000, nullptr, 0, &token) == S_OK);
    Sleep(130);
    u64 start = GetTickCount64();
    frame_on_present(token, 0);
    CHECK(frame_wait_event(FRAME_EVENT_FLIP, 2000, nullptr, 0, &token) == S_OK);
    return GetTickCount64() - start;
}

static void test_counter_watch_policy() {
    // CPU-only counter arms store trap, tolerates false sharing up to limit, resets on real CPU signal,
    // and demotes to polling on a sustained false-sharing storm.
    CounterWatchState st = {};
    CHECK(counter_watch_on_wait(&st, false, 1, 1, 2) == COUNTER_WATCH_ARM_TRAP);
    st.trapped = true;
    for (u32 i = 0; i < COUNTER_FALSE_SHARE_LIMIT - 1; i++)
        CHECK(counter_watch_on_store(&st, false, 1, 1, 2, false) == COUNTER_WATCH_NONE);
    CHECK(st.false_share_streak == COUNTER_FALSE_SHARE_LIMIT - 1);
    // Real CPU signal advancing (still below waited) resets the false-sharing streak.
    CHECK(counter_watch_on_store(&st, false, 2, 2, 5, true) == COUNTER_WATCH_NONE);
    CHECK(st.false_share_streak == 0);
    // Reaching the limit demotes from store trap to polling.
    for (u32 i = 0; i < COUNTER_FALSE_SHARE_LIMIT - 1; i++)
        CHECK(counter_watch_on_store(&st, false, 2, 2, 5, false) == COUNTER_WATCH_NONE);
    CHECK(counter_watch_on_store(&st, false, 2, 2, 5, false) == COUNTER_WATCH_UNTRAP_AND_POLL);
    st.trapped = false;
    st.polling = true;
    // Reaching waited stops watching.
    CHECK(counter_watch_on_wait(&st, false, 5, 2, 5) == COUNTER_WATCH_STOP);
    st.polling = false;

    // GPU-signaled counter starts polling directly without ever arming a store trap.
    CounterWatchState gpu_st = {};
    CHECK(counter_watch_on_wait(&gpu_st, true, 10, 10, 11) == COUNTER_WATCH_START_POLL);
    gpu_st.polling = true;
    CHECK(counter_watch_on_wait(&gpu_st, true, 10, 10, 12) == COUNTER_WATCH_NONE);
    CHECK(counter_watch_on_wait(&gpu_st, true, 10, 12, 12) == COUNTER_WATCH_STOP);
    gpu_st.polling = false;
    CHECK(counter_watch_on_wait(&gpu_st, true, 12, 12, 12) == COUNTER_WATCH_NONE);

    // Transition from trapped CPU-only counter to GPU-signaled untraps and moves to polling (or stops if
    // done).
    CounterWatchState tr_st = {true, false, 0};
    CHECK(counter_watch_on_gpu_signal(&tr_st, 3, 4) == COUNTER_WATCH_UNTRAP_AND_POLL);
    CHECK(counter_watch_on_gpu_signal(&tr_st, 4, 4) == COUNTER_WATCH_STOP);
    CounterWatchState idle_st = {};
    CHECK(counter_watch_on_gpu_signal(&idle_st, 3, 4) == COUNTER_WATCH_NONE);
}

static void test_mem_read_u64() {
    u64 val = 0xDEADBEEFull;
    CHECK(!mem_read_u64(nullptr, &val));
    CHECK(!mem_read_u64((const void*)0x1004, &val));
    u64 stack_var = 42;
    CHECK(!mem_read_u64(&stack_var, &val));

    // Tracked lazy non-section range: uncommitted reads as 0 without committing, committed reads exact value,
    // taken returns false without faulting, released returns false.
    MemAddressLimits limits = {};
    u8* lazy = (u8*)mem_alloc_virtual(nullptr, MiB(32), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                      MEM_RANGE_LAZY, 0);
    CHECK(lazy != nullptr);
    if (lazy) {
        val = 0x9999ull;
        CHECK(mem_read_u64(lazy, &val));
        CHECK(val == 0);
        *(u64*)lazy = 0x1122334455667788ull;
        CHECK(mem_read_u64(lazy, &val));
        CHECK(val == 0x1122334455667788ull);
        CHECK(!mem_read_u64(lazy + 4, &val)); // unaligned
        CHECK(mem_take_pages(lazy, 4096));
        CHECK(!mem_read_u64(lazy, &val));
        mem_give_pages(lazy, 4096);
        CHECK(mem_read_u64(lazy, &val));
        CHECK(val == 0x1122334455667788ull);
        CHECK(mem_release(lazy));
        CHECK(!mem_read_u64(lazy, &val));
    }

    // Tracked GPU section range: reads through permanent host view even when title VA is taken.
    u8* sec = (u8*)mem_alloc_virtual(nullptr, MiB(1), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(sec != nullptr);
    if (sec) {
        *(u64*)sec = 0x5566778899AABBCCull;
        CHECK(mem_read_u64(sec, &val));
        CHECK(val == 0x5566778899AABBCCull);
        CHECK(mem_take_pages(sec, 4096));
        val = 0;
        CHECK(mem_read_u64(sec, &val));
        CHECK(val == 0x5566778899AABBCCull);
        mem_give_pages(sec, 4096);
        CHECK(mem_release(sec));
        CHECK(!mem_read_u64(sec, &val));
    }

    // Tracked placeholder range: unmapped returns false; mapped & bound returns exact value even while taken.
    u8* ph =
        (u8*)mem_reserve_placeholder(MiB(2), limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, PAGE_READWRITE, 0);
    CHECK(ph != nullptr);
    if (ph) {
        CHECK(!mem_read_u64(ph, &val));
        u64 pfn = 0;
        CHECK(mem_physical_alloc(1, &pfn));
        CHECK(mem_map_physical(ph, 1, &pfn));
        // Pending unbound frame reads as 0 without backing.
        val = 0xCAFEull;
        CHECK(mem_read_u64(ph, &val));
        CHECK(val == 0);
        *(u64*)ph = 0xAABBCCDDEEFF0011ull;
        CHECK(mem_read_u64(ph, &val));
        CHECK(val == 0xAABBCCDDEEFF0011ull);
        CHECK(mem_take_pages(ph, 4096));
        // Reads through permanent physical linear view without faulting on the taken title VA.
        val = 0;
        CHECK(mem_read_u64(ph, &val));
        CHECK(val == 0xAABBCCDDEEFF0011ull);
        mem_give_pages(ph, 4096);
        CHECK(mem_map_physical(ph, 1, nullptr));
        CHECK(!mem_read_u64(ph, &val));
        mem_physical_free(1, &pfn);
        CHECK(mem_release(ph));
    }
}

void test_frame_pacing() {
    test_counter_watch_policy();
    test_mem_read_u64();
    CHECK(frame_set_interval(2000, 1, 0) == S_OK);
    CHECK(frame_schedule_event(FRAME_EVENT_ORIGIN, 0, nullptr, 0) == S_OK);
    run_frames(100);
    // The frames before a change keep their times: a longer interval doesn't put the next frame off by what
    // they would have taken (1.4 s here), and a shorter one doesn't hurry frames to make up for it.
    CHECK(frame_set_interval(16000, 1, 0) == S_OK);
    CHECK(run_frames(20) < 1000);
    CHECK(frame_set_interval(8000, 1, 0) == S_OK);
    CHECK(run_frames(20) >= 100);

    CHECK(frame_set_interval(100000, 1, 0) == S_OK);
    CHECK(late_flip() > 35); // at the next vblank
    g_vrr = true;
    CHECK(late_flip() < 35); // at once
    g_vrr = false;
}
