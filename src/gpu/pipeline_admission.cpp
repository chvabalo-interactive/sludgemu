#include "gpu/pipeline_admission.h"

#include <windows.h>

#include "common/log.h"

#define RECHECK_MS         250   // a deferred compile looks at memory again this often, whatever ends
#define OOM_RETRY_DELAY_MS 1000  // a refused compile waits at least this long before its next attempt
#define OOM_RETRY_MAX_MS   10000 // and at most this long for memory to free up
#define REPORT_INTERVAL_MS 10000

bool pipeline_compile_admissible(u64 available, u32 running, u64 reserve, u64 floor, bool wanted,
                                 u32 others_wanted) {
    if (!wanted && others_wanted)
        return false;
    if (running == 0)
        return true;
    u64 reserved = (u64)running * reserve;
    return available > reserved && available - reserved >= floor;
}

static SRWLOCK g_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_changed = CONDITION_VARIABLE_INIT;
static u32 g_running;        // compiles under way
static u32 g_wanted_waiting; // deferred compiles something waits for
static u32 g_ended;          // compiles that ended, for waits after a refusal

// For the report: what moved since the last one.
static volatile long g_deferred, g_oom_retries, g_oom_failed;
static long g_reported[3];
static volatile LONG64 g_report_ms;

// RAM free now; unlimited when Windows doesn't tell (every compile starts then, as before admission).
static u64 available_ram() {
    MEMORYSTATUSEX m = {sizeof(m)};
    return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : ~0ull;
}

// A low-rate line, only when a count moved: one thread reports, the others go on.
static void report() {
    u64 now = GetTickCount64();
    LONG64 last = g_report_ms;
    if (now - (u64)last < REPORT_INTERVAL_MS)
        return;
    long counts[3] = {g_deferred, g_oom_retries, g_oom_failed};
    if (counts[0] == g_reported[0] && counts[1] == g_reported[1] && counts[2] == g_reported[2])
        return;
    if (InterlockedCompareExchange64(&g_report_ms, (LONG64)now, last) != last)
        return;
    g_reported[0] = counts[0];
    g_reported[1] = counts[1];
    g_reported[2] = counts[2];
    LOG_I(
        "d3d12",
        "pipeline compiles: %ld deferred for memory, %ld tried again after the driver ran out of memory, %ld "
        "failed for want of memory (totals)",
        counts[0], counts[1], counts[2]);
}

void pipeline_compile_begin(bool (*wanted)(void* context), void* context) {
    bool deferred = false, counted = false;
    AcquireSRWLockExclusive(&g_lock);
    for (;;) {
        bool now_wanted = wanted && wanted(context);
        if (now_wanted && !counted && deferred) {
            g_wanted_waiting++;
            counted = true;
        }
        u32 others = g_wanted_waiting - (counted ? 1 : 0);
        if (pipeline_compile_admissible(available_ram(), g_running, PIPELINE_COMPILE_RESERVE,
                                        PIPELINE_COMPILE_FLOOR, now_wanted, others))
            break;
        if (!deferred) {
            deferred = true;
            InterlockedIncrement(&g_deferred);
            continue; // counted as wanted (if it is) before it sleeps
        }
        SleepConditionVariableSRW(&g_changed, &g_lock, RECHECK_MS, 0);
    }
    if (counted) {
        g_wanted_waiting--;
        if (!g_wanted_waiting)
            WakeAllConditionVariable(&g_changed); // compiles made ahead may go on
    }
    g_running++;
    ReleaseSRWLockExclusive(&g_lock);
}

void pipeline_compile_end() {
    AcquireSRWLockExclusive(&g_lock);
    g_running--;
    g_ended++;
    ReleaseSRWLockExclusive(&g_lock);
    WakeAllConditionVariable(&g_changed);
    report();
}

void pipeline_compile_out_of_memory(bool final) {
    InterlockedIncrement(final ? &g_oom_failed : &g_oom_retries);
    report();
}

void pipeline_compile_wait_after_oom() {
    u64 start = GetTickCount64();
    AcquireSRWLockExclusive(&g_lock);
    u32 ended = g_ended;
    for (;;) {
        u64 waited = GetTickCount64() - start;
        if (waited >= OOM_RETRY_MAX_MS)
            break;
        if (waited >= OOM_RETRY_DELAY_MS &&
            (g_ended != ended || available_ram() >= PIPELINE_COMPILE_FLOOR + PIPELINE_COMPILE_RESERVE))
            break;
        u64 left = (waited < OOM_RETRY_DELAY_MS ? OOM_RETRY_DELAY_MS : OOM_RETRY_MAX_MS) - waited;
        SleepConditionVariableSRW(&g_changed, &g_lock, (DWORD)(left < RECHECK_MS ? left : RECHECK_MS), 0);
    }
    ReleaseSRWLockExclusive(&g_lock);
}
