#include "gpu/pipeline_admission.h"

#include <windows.h>

#include "common/log.h"

#define RECHECK_MS         250   // a deferred compile looks at memory again this often, whatever ends
#define OOM_RETRY_DELAY_MS 1000  // a refused compile waits at least this long before its next attempt
#define OOM_RETRY_MAX_MS   10000 // and at most this long for memory to free up
#define REPORT_INTERVAL_MS 10000

u64 pipeline_compile_reserve(bool compute, u64 dxil_bytes) {
    u64 reserve = dxil_bytes * KiB(3);
    return compute || reserve > PIPELINE_COMPILE_RESERVE ? PIPELINE_COMPILE_RESERVE : reserve;
}

bool pipeline_compile_fits(u64 available, u64 reserved, u64 reserve, u32 priority) {
    u64 floor = priority == COMPILE_AHEAD ? PIPELINE_COMPILE_FLOOR : PIPELINE_COMPILE_FLOOR_WANTED;
    return available >= reserved + reserve + floor;
}

bool pipeline_compile_admissible(u64 available, u32 running, u64 reserved, u64 reserve, u32 priority,
                                 u64 rank, u32 others_wanted, u64 oldest_held, u32 past_memory) {
    if (priority == COMPILE_AHEAD && others_wanted)
        return false;
    if (running == 0 || pipeline_compile_fits(available, reserved, reserve, priority))
        return true;
    return priority == COMPILE_HELD && rank < oldest_held && past_memory == 0;
}

static SRWLOCK g_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_changed = CONDITION_VARIABLE_INIT;
static u32 g_running;  // compiles under way
static u64 g_reserved; // what they are assumed to take together
// The ranks of the COMPILE_HELD ones among them (as they were when admitted): one per thread at most.
#define MAX_HELD_RUNNING 64
static u64 g_held_ranks[MAX_HELD_RUNNING];
static u32 g_held_running;
static u32 g_wanted_waiting; // deferred compiles something waits for
static u32 g_past_memory;    // compiles running that started past the memory check (one at most)
static u32 g_ended;          // compiles that ended, for waits after a refusal

// For the report: what moved since the last one.
static volatile long g_deferred, g_oom_retries, g_oom_failed;
static long g_reported[3];
static volatile LONG64 g_report_ms;

// Commit protects against allocation failure. Physical room also matters: concurrent driver
// compiles can page one another out even with many GiB of commit left. The gate still admits
// one job and lets an older held dispatch pass it. OOM recovery specifically tests commit.
static u64 available_memory(bool compiling) {
    MEMORYSTATUSEX m = {sizeof(m)};
    if (!GlobalMemoryStatusEx(&m))
        return ~0ull;
    return compiling ? pipeline_compile_available(m.ullAvailPageFile, m.ullAvailPhys) : m.ullAvailPageFile;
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

static u64 oldest_held() {
    u64 oldest = PIPELINE_NO_HELD_RANK;
    for (u32 i = 0; i < g_held_running; i++)
        oldest = g_held_ranks[i] < oldest ? g_held_ranks[i] : oldest;
    return oldest;
}

// The rank (plus one; 0 for others) of the held compile the thread runs, and PAST_MEMORY_BIT if it started
// past the memory check: pipeline_compile_end counts it out. A thread runs one compile at a time.
#define PAST_MEMORY_BIT (1ull << 63)
static DWORD g_held_tls = TLS_OUT_OF_INDEXES;
static INIT_ONCE g_tls_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK alloc_tls(PINIT_ONCE, void*, void**) {
    g_held_tls = TlsAlloc();
    return TRUE;
}

bool pipeline_compile_try_background(u64 reserve) {
    InitOnceExecuteOnce(&g_tls_once, alloc_tls, nullptr, nullptr);
    AcquireSRWLockExclusive(&g_lock);
    bool fits = !g_wanted_waiting &&
                pipeline_compile_fits(available_memory(true), g_reserved, reserve, COMPILE_AHEAD);
    if (fits) {
        g_running++;
        g_reserved += reserve;
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (fits && g_held_tls != TLS_OUT_OF_INDEXES)
        TlsSetValue(g_held_tls, nullptr);
    return fits;
}

void pipeline_compile_begin(u64 reserve, u32 (*priority)(void* context, u64* rank), void* context) {
    InitOnceExecuteOnce(&g_tls_once, alloc_tls, nullptr, nullptr);
    bool deferred = false, counted = false;
    u32 now = COMPILE_AHEAD;
    u64 rank = PIPELINE_NO_HELD_RANK;
    bool past = false;
    AcquireSRWLockExclusive(&g_lock);
    for (;;) {
        rank = PIPELINE_NO_HELD_RANK;
        now = priority ? priority(context, &rank) : (u32)COMPILE_AHEAD;
        bool now_wanted = now != COMPILE_AHEAD;
        if (now_wanted && !counted && deferred) {
            g_wanted_waiting++;
            counted = true;
        }
        u32 others = g_wanted_waiting - (counted ? 1 : 0);
        u64 available = available_memory(true);
        if (pipeline_compile_admissible(available, g_running, g_reserved, reserve, now, rank, others,
                                        oldest_held(), g_past_memory)) {
            past = g_running != 0 && !pipeline_compile_fits(available, g_reserved, reserve, now);
            break;
        }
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
    g_reserved += reserve;
    g_past_memory += past;
    bool held = now == COMPILE_HELD && g_held_running < MAX_HELD_RUNNING;
    if (held)
        g_held_ranks[g_held_running++] = rank;
    ReleaseSRWLockExclusive(&g_lock);
    if (g_held_tls != TLS_OUT_OF_INDEXES)
        TlsSetValue(g_held_tls, (void*)(uintptr_t)((held ? rank + 1 : 0) | (past ? PAST_MEMORY_BIT : 0)));
}

void pipeline_compile_end(u64 reserve) {
    u64 noted = g_held_tls != TLS_OUT_OF_INDEXES ? (u64)(uintptr_t)TlsGetValue(g_held_tls) : 0;
    u64 held = noted & ~PAST_MEMORY_BIT;
    AcquireSRWLockExclusive(&g_lock);
    g_running--;
    g_reserved -= reserve;
    if (noted & PAST_MEMORY_BIT)
        g_past_memory--;
    for (u32 i = 0; held && i < g_held_running; i++) {
        if (g_held_ranks[i] == held - 1) {
            g_held_ranks[i] = g_held_ranks[--g_held_running];
            break;
        }
    }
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
            (g_ended != ended || available_memory(false) >= PIPELINE_COMPILE_FLOOR + PIPELINE_COMPILE_RESERVE))
            break;
        u64 left = (waited < OOM_RETRY_DELAY_MS ? OOM_RETRY_DELAY_MS : OOM_RETRY_MAX_MS) - waited;
        SleepConditionVariableSRW(&g_changed, &g_lock, (DWORD)(left < RECHECK_MS ? left : RECHECK_MS), 0);
    }
    ReleaseSRWLockExclusive(&g_lock);
}
