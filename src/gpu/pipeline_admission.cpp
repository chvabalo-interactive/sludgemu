#include "gpu/pipeline_admission.h"

#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <psapi.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/workload_budget.h"
#include "gpu/shader_programs.h"

#define RECHECK_MS         250   // a deferred compile looks at memory again this often, whatever ends
#define OOM_RETRY_DELAY_MS 1000  // a refused compile waits at least this long before its next attempt
#define OOM_RETRY_MAX_MS   10000 // and at most this long for memory to free up
#define REPORT_INTERVAL_MS 10000
#define SAMPLE_INTERVAL_MS 10

u64 pipeline_compile_reserve(bool compute, u64 dxil_bytes) {
    u64 reserve = dxil_bytes * KiB(3);
    return compute || reserve > PIPELINE_COMPILE_RESERVE ? PIPELINE_COMPILE_RESERVE : reserve;
}

u32 pipeline_reserve_class(bool compute, u64 dxil_bytes) {
    if (compute)
        return dxil_bytes < KiB(128) ? PIPELINE_CLASS_CS_SMALL : PIPELINE_CLASS_COUNT;
    if (dxil_bytes < KiB(32))
        return PIPELINE_CLASS_GFX_SMALL;
    if (dxil_bytes < KiB(128))
        return PIPELINE_CLASS_GFX_MED;
    return PIPELINE_CLASS_GFX_LARGE;
}

bool pipeline_reserve_sample_usable(u32 max_concurrent, u32 samples, u64 begin, u64 peak,
                                    u32 ended_during) {
    if (peak < begin)
        return false;
    if (max_concurrent == 1)
        return samples >= 2 || (samples >= 1 && peak > begin);
    if (max_concurrent >= 2 && max_concurrent <= PIPELINE_RESERVE_MAX_SAMPLE_CONC)
        return ended_during == 0 && samples >= 2;
    return false;
}

void pipeline_reserve_reset(PipelineReserveEstimator* e) {
    if (e)
        memset(e, 0, sizeof(*e));
}

void pipeline_reserve_observe(PipelineReserveEstimator* e, u32 cls, u64 peak_delta_bytes) {
    if (!e || cls >= PIPELINE_CLASS_COUNT)
        return;
    u32 idx = e->head[cls] & (PIPELINE_RESERVE_RING - 1);
    e->samples[cls][idx] = peak_delta_bytes;
    e->head[cls]++;
    if (e->count[cls] < PIPELINE_RESERVE_RING)
        e->count[cls]++;
}

static int cmp_u64_asc(const void* a, const void* b) {
    u64 x = *(const u64*)a, y = *(const u64*)b;
    return x < y ? -1 : x > y;
}

u64 pipeline_reserve_estimate(const PipelineReserveEstimator* e, bool compute, u64 dxil_bytes) {
    u64 fallback = pipeline_compile_reserve(compute, dxil_bytes);
    if (!e)
        return fallback;
    u32 cls = pipeline_reserve_class(compute, dxil_bytes);
    if (cls >= PIPELINE_CLASS_COUNT || e->count[cls] < PIPELINE_RESERVE_WARMUP)
        return fallback;
    u32 n = e->count[cls];
    u64 sorted[PIPELINE_RESERVE_RING];
    for (u32 i = 0; i < n; i++)
        sorted[i] = e->samples[cls][i];
    qsort(sorted, n, sizeof(u64), cmp_u64_asc);
    u64 p90 = sorted[(n - 1) * 9 / 10];
    u64 extra = p90 / 4;
    u64 est = p90 <= (~0ull - extra) ? p90 + extra : ~0ull;
    est = est <= (~0ull - MiB(32)) ? est + MiB(32) : ~0ull;
    if (est < PIPELINE_RESERVE_MIN)
        est = PIPELINE_RESERVE_MIN;
    if (est > fallback)
        est = fallback;
    return est;
}

bool pipeline_compile_fits(u64 available, u64 reserved, u64 reserve, u32 priority) {
    u64 floor = priority == COMPILE_AHEAD ? PIPELINE_COMPILE_FLOOR : PIPELINE_COMPILE_FLOOR_WANTED;
    return available >= reserved + reserve + floor;
}

bool pipeline_compile_admissible(u64 available, u32 running, u64 reserved, u64 reserve, u32 priority,
                                 u64 rank, u32 others_wanted, u64 oldest_held, u32 past_memory,
                                 bool blocking_stall) {
    if (priority == COMPILE_AHEAD && others_wanted)
        return false;
    bool bypass = running == 0 && !(priority == COMPILE_AHEAD && blocking_stall);
    if (bypass || pipeline_compile_fits(available, reserved, reserve, priority))
        return true;
    return priority == COMPILE_HELD && rank < oldest_held && past_memory == 0;
}

static SRWLOCK g_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_changed = CONDITION_VARIABLE_INIT;
static CONDITION_VARIABLE g_sampler_cv = CONDITION_VARIABLE_INIT;
static u32 g_running;  // compiles under way
static u64 g_reserved; // what they are assumed to take together
static u32 g_running_by_class[3];
static u32 g_waiting_by_class[3];
#define MAX_HELD_RUNNING 64
static u64 g_held_ranks[MAX_HELD_RUNNING];
static u32 g_held_running;
static u32 g_wanted_waiting; // deferred compiles something waits for
static u32 g_past_memory;    // compiles running that started past the memory check (one at most)
static u32 g_ended;          // compiles that ended, for waits after a refusal
struct WaitingCompile {
    DWORD tid;
    u64 start_qpc;
};
static WaitingCompile g_waiting_wanted[MAX_HELD_RUNNING];
static u32 g_waiting_wanted_count;

static void waiting_wanted_add_locked(DWORD tid, u64 start_qpc) {
    for (u32 i = 0; i < g_waiting_wanted_count; i++) {
        if (g_waiting_wanted[i].tid == tid) {
            if (start_qpc < g_waiting_wanted[i].start_qpc)
                g_waiting_wanted[i].start_qpc = start_qpc;
            return;
        }
    }
    if (g_waiting_wanted_count < MAX_HELD_RUNNING)
        g_waiting_wanted[g_waiting_wanted_count++] = {tid, start_qpc};
}

static void waiting_wanted_remove_locked(DWORD tid) {
    for (u32 i = 0; i < g_waiting_wanted_count; i++) {
        if (g_waiting_wanted[i].tid == tid) {
            g_waiting_wanted[i] = g_waiting_wanted[--g_waiting_wanted_count];
            return;
        }
    }
}

static u64 waiting_wanted_oldest_locked() {
    u64 oldest = 0;
    for (u32 i = 0; i < g_waiting_wanted_count; i++) {
        u64 s = g_waiting_wanted[i].start_qpc;
        if (s && (!oldest || s < oldest))
            oldest = s;
    }
    return oldest;
}

// Adaptive reserve learning state (under g_lock).
static PipelineReserveEstimator g_estimator;
static bool g_adaptive_enabled = true;
static u32 g_lp = 4;
static INIT_ONCE g_adaptive_once = INIT_ONCE_STATIC_INIT;

static void wake_compile() {
    AcquireSRWLockExclusive(&g_lock);
    WakeAllConditionVariable(&g_changed);
    ReleaseSRWLockExclusive(&g_lock);
}

struct ActiveSample {
    DWORD tid;
    u32 cls;
    bool learnable;
    u64 begin_priv;
    u64 peak_priv;
    u32 max_concurrent;
    u32 samples;
    u32 ended_during;
};
static ActiveSample g_samples[MAX_HELD_RUNNING];
static u32 g_sample_count;
static HANDLE g_sampler_thread;

// For the report: what moved since the last one.
static volatile long g_deferred, g_oom_retries, g_oom_failed;
static long g_reported[3];
static u64 g_window_completed, g_window_driver_ms;
static u64 g_last_window_completed;
static volatile LONG64 g_report_ms;

static u64 read_private_usage() {
    PROCESS_MEMORY_COUNTERS_EX pmc = {};
    pmc.cb = sizeof(pmc);
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc)))
        return 0;
    return (u64)pmc.PrivateUsage;
}

static BOOL CALLBACK init_adaptive(PINIT_ONCE, void*, void**) {
    char env[16] = {};
    if (GetEnvironmentVariableA("SLUDGE_PSO_ADAPTIVE_RESERVE", env, sizeof(env)) && env[0] == '0')
        g_adaptive_enabled = false;
    DWORD lp = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    g_lp = lp ? (u32)lp : 4u;
    workload_set_compile_wake(wake_compile);
    return TRUE;
}

static DWORD WINAPI sampler_main(void*) {
    for (;;) {
        AcquireSRWLockExclusive(&g_lock);
        while (g_running == 0)
            SleepConditionVariableSRW(&g_sampler_cv, &g_lock, INFINITE, 0);
        ReleaseSRWLockExclusive(&g_lock);

        u64 priv = read_private_usage();
        if (priv) {
            AcquireSRWLockExclusive(&g_lock);
            for (u32 i = 0; i < g_sample_count; i++) {
                if (priv > g_samples[i].peak_priv)
                    g_samples[i].peak_priv = priv;
                if (g_running > g_samples[i].max_concurrent)
                    g_samples[i].max_concurrent = g_running;
                g_samples[i].samples++;
            }
            ReleaseSRWLockExclusive(&g_lock);
        }
        Sleep(SAMPLE_INTERVAL_MS);
    }
}

static void ensure_sampler_locked() {
    if (!g_adaptive_enabled || g_sampler_thread)
        return;
    HANDLE t = CreateThread(nullptr, 256u << 10, sampler_main, nullptr, CREATE_SUSPENDED, nullptr);
    if (t) {
        SetThreadPriority(t, THREAD_PRIORITY_ABOVE_NORMAL);
        SetThreadDescription(t, L"sludgemu pso mem sampler");
        g_sampler_thread = t;
        ResumeThread(t);
    }
}

u64 pipeline_compile_estimate(bool compute, u64 dxil_bytes) {
    InitOnceExecuteOnce(&g_adaptive_once, init_adaptive, nullptr, nullptr);
    if (!g_adaptive_enabled)
        return pipeline_compile_reserve(compute, dxil_bytes);
    AcquireSRWLockShared(&g_lock);
    u64 est = pipeline_reserve_estimate(&g_estimator, compute, dxil_bytes);
    ReleaseSRWLockShared(&g_lock);
    return est;
}

// Commit protects against allocation failure. Physical room also matters: concurrent driver
// compiles can page one another out even with many GiB of commit left. The gate still admits
// one job and lets an older held dispatch pass it. OOM recovery specifically tests commit.
static u64 available_memory(bool compiling, u64* out_commit = nullptr, u64* out_phys = nullptr) {
    MEMORYSTATUSEX m = {sizeof(m)};
    if (!GlobalMemoryStatusEx(&m)) {
        if (out_commit)
            *out_commit = ~0ull;
        if (out_phys)
            *out_phys = ~0ull;
        return ~0ull;
    }
    if (out_commit)
        *out_commit = m.ullAvailPageFile;
    if (out_phys)
        *out_phys = m.ullAvailPhys;
    return compiling ? pipeline_compile_available(m.ullAvailPageFile, m.ullAvailPhys) : m.ullAvailPageFile;
}

// A low-rate line, only when a count moved: one thread reports, the others go on.
static void report() {
    u64 now = GetTickCount64();
    LONG64 last = g_report_ms;
    if (now - (u64)last < REPORT_INTERVAL_MS)
        return;
    long counts[3] = {g_deferred, g_oom_retries, g_oom_failed};
    AcquireSRWLockExclusive(&g_lock);
    bool moved = counts[0] != g_reported[0] || counts[1] != g_reported[1] || counts[2] != g_reported[2] ||
                 g_window_completed != g_last_window_completed;
    if (!moved) {
        ReleaseSRWLockExclusive(&g_lock);
        return;
    }
    if (InterlockedCompareExchange64(&g_report_ms, (LONG64)now, last) != last) {
        ReleaseSRWLockExclusive(&g_lock);
        return;
    }
    g_reported[0] = counts[0];
    g_reported[1] = counts[1];
    g_reported[2] = counts[2];
    u32 ra = g_running_by_class[COMPILE_AHEAD], rw = g_running_by_class[COMPILE_WANTED],
        rh = g_running_by_class[COMPILE_HELD];
    u32 wa = g_waiting_by_class[COMPILE_AHEAD], ww = g_waiting_by_class[COMPILE_WANTED],
        wh = g_waiting_by_class[COMPILE_HELD];
    u64 res_mib = g_reserved >> 20;
    u64 comp = g_window_completed;
    u64 drv_ms = g_window_driver_ms;
    g_window_completed = 0;
    g_window_driver_ms = 0;
    g_last_window_completed = 0;
    u64 est_cs = pipeline_reserve_estimate(&g_estimator, true, KiB(32)) >> 20;
    u64 est_gs = pipeline_reserve_estimate(&g_estimator, false, KiB(16)) >> 20;
    u64 est_gm = pipeline_reserve_estimate(&g_estimator, false, KiB(64)) >> 20;
    u64 est_gl = pipeline_reserve_estimate(&g_estimator, false, KiB(256)) >> 20;
    u64 oldest_us = waiting_wanted_oldest_locked();
    ReleaseSRWLockExclusive(&g_lock);

    u64 avail_commit = 0, avail_phys = 0;
    available_memory(true, &avail_commit, &avail_phys);
    u64 now_qpc = prof_now_qpc();
    u64 oldest_ms = (oldest_us && now_qpc > oldest_us) ? prof_qpc_to_us(now_qpc - oldest_us) / 1000 : 0;
    LOG_I("d3d12",
          "pipeline compiles: %ld deferred, %ld oom-retry, %ld oom-fail | run(a/w/h)=%u/%u/%u "
          "wait(a/w/h)=%u/%u/%u res=%llu MiB avail(c/p)=%llu/%llu MiB est(cs/gs/gm/gl)=%llu/%llu/%llu/%llu "
          "MiB | done=%llu drv=%.1f s oldest_wait=%llu ms",
          counts[0], counts[1], counts[2], ra, rw, rh, wa, ww, wh, (unsigned long long)res_mib,
          (unsigned long long)(avail_commit >> 20), (unsigned long long)(avail_phys >> 20),
          (unsigned long long)est_cs, (unsigned long long)est_gs, (unsigned long long)est_gm,
          (unsigned long long)est_gl, (unsigned long long)comp, (f64)drv_ms / 1000.0,
          (unsigned long long)oldest_ms);
}

static u64 oldest_held() {
    u64 oldest = PIPELINE_NO_HELD_RANK;
    for (u32 i = 0; i < g_held_running; i++)
        oldest = g_held_ranks[i] < oldest ? g_held_ranks[i] : oldest;
    return oldest;
}

// Packed TLS metadata for the calling thread's running compile: rank+1 (0 for others), priority class,
// and PAST_MEMORY_BIT.
#define PAST_MEMORY_BIT (1ull << 63)
#define PRIO_SHIFT      60
#define PRIO_MASK       (3ull << PRIO_SHIFT)
#define RANK_MASK       ((1ull << PRIO_SHIFT) - 1)
static DWORD g_held_tls = TLS_OUT_OF_INDEXES;
static INIT_ONCE g_tls_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK alloc_tls(PINIT_ONCE, void*, void**) {
    g_held_tls = TlsAlloc();
    return TRUE;
}

static const char* admission_scope_name(u32 prio) {
    switch (prio) {
    case COMPILE_HELD:
        return "PipelineAdmission(held)";
    case COMPILE_WANTED:
        return "PipelineAdmission(wanted)";
    default:
        return "PipelineAdmission(ahead)";
    }
}

bool pipeline_compile_try_background(u64 reserve) {
    InitOnceExecuteOnce(&g_tls_once, alloc_tls, nullptr, nullptr);
    InitOnceExecuteOnce(&g_adaptive_once, init_adaptive, nullptr, nullptr);
    AcquireSRWLockExclusive(&g_lock);
    bool fits = !g_wanted_waiting &&
                workload_budget_ahead_allowed(g_lp, g_running_by_class[COMPILE_AHEAD],
                                              workload_active(WORKLOAD_URGENT_COMPILE),
                                              workload_active(WORKLOAD_DSTORAGE)) &&
                pipeline_compile_fits(available_memory(true), g_reserved, reserve, COMPILE_AHEAD);
    if (fits) {
        g_running++;
        g_running_by_class[COMPILE_AHEAD]++;
        g_reserved += reserve;
        for (u32 i = 0; i < g_sample_count; i++) {
            if (g_running > g_samples[i].max_concurrent)
                g_samples[i].max_concurrent = g_running;
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (fits) {
        workload_enter(WORKLOAD_AHEAD_COMPILE);
        prof_union_enter(PROF_UNION_DRIVER_COMPILE);
        if (g_held_tls != TLS_OUT_OF_INDEXES)
            TlsSetValue(g_held_tls, (void*)(uintptr_t)((u64)COMPILE_AHEAD << PRIO_SHIFT));
    }
    return fits;
}

void pipeline_compile_begin(u64 reserve, u32 (*priority)(void* context, u64* rank), void* context, u32 cls) {
    InitOnceExecuteOnce(&g_tls_once, alloc_tls, nullptr, nullptr);
    InitOnceExecuteOnce(&g_adaptive_once, init_adaptive, nullptr, nullptr);
    bool deferred = false, counted = false;
    u32 counted_cls = COMPILE_AHEAD;
    u32 now = COMPILE_AHEAD;
    u64 rank = PIPELINE_NO_HELD_RANK;
    bool past = false;
    u64 wait_start_qpc = prof_now_qpc();
    ThreadActivity* act = prof_current_activity();
    const char* prev_scope = act ? (const char*)act->scope : nullptr;
    bool waited = false;

    DWORD tid = GetCurrentThreadId();
    AcquireSRWLockExclusive(&g_lock);
    for (;;) {
        rank = PIPELINE_NO_HELD_RANK;
        now = priority ? priority(context, &rank) : (u32)COMPILE_AHEAD;
        if (now > COMPILE_HELD)
            now = COMPILE_HELD;
        bool now_wanted = now != COMPILE_AHEAD;
        if (deferred) {
            if (!waited) {
                g_waiting_by_class[now]++;
                counted_cls = now;
                waited = true;
                if (now_wanted)
                    waiting_wanted_add_locked(tid, wait_start_qpc);
            } else if (counted_cls != now) {
                if (g_waiting_by_class[counted_cls])
                    g_waiting_by_class[counted_cls]--;
                g_waiting_by_class[now]++;
                counted_cls = now;
                if (now_wanted)
                    waiting_wanted_add_locked(tid, wait_start_qpc);
                else
                    waiting_wanted_remove_locked(tid);
            }
            if (act)
                act->scope = admission_scope_name(now);
        }
        if (now_wanted && !counted && deferred) {
            g_wanted_waiting++;
            counted = true;
        }
        u32 others = g_wanted_waiting - (counted ? 1 : 0);
        u64 available = available_memory(true);
        bool budget_ok = now != COMPILE_AHEAD ||
                         workload_budget_ahead_allowed(g_lp, g_running_by_class[COMPILE_AHEAD],
                                                       workload_active(WORKLOAD_URGENT_COMPILE),
                                                       workload_active(WORKLOAD_DSTORAGE));
        if (budget_ok &&
            pipeline_compile_admissible(available, g_running, g_reserved, reserve, now, rank, others,
                                        oldest_held(), g_past_memory, shader_stall_present())) {
            past = g_running != 0 && !pipeline_compile_fits(available, g_reserved, reserve, now);
            break;
        }
        if (!deferred) {
            deferred = true;
            InterlockedIncrement(&g_deferred);
            continue; // counted as waiting before it sleeps
        }
        if (!budget_ok) {
            workload_wait_enter(WORKLOAD_AHEAD_COMPILE);
            if (!workload_budget_ahead_allowed(g_lp, g_running_by_class[COMPILE_AHEAD],
                                               workload_active(WORKLOAD_URGENT_COMPILE),
                                               workload_active(WORKLOAD_DSTORAGE)))
                SleepConditionVariableSRW(&g_changed, &g_lock, RECHECK_MS, 0);
            workload_wait_leave(WORKLOAD_AHEAD_COMPILE);
        } else {
            SleepConditionVariableSRW(&g_changed, &g_lock, RECHECK_MS, 0);
        }
    }
    if (waited) {
        if (g_waiting_by_class[counted_cls])
            g_waiting_by_class[counted_cls]--;
        waiting_wanted_remove_locked(tid);
    }
    if (counted) {
        g_wanted_waiting--;
        if (!g_wanted_waiting)
            WakeAllConditionVariable(&g_changed); // compiles made ahead may go on
    }
    bool first_running = g_running++ == 0;
    g_running_by_class[now]++;
    g_reserved += reserve;
    g_past_memory += past;
    bool held = now == COMPILE_HELD && g_held_running < MAX_HELD_RUNNING;
    if (held)
        g_held_ranks[g_held_running++] = rank;
    if (g_adaptive_enabled && cls < PIPELINE_CLASS_COUNT && g_sample_count < MAX_HELD_RUNNING) {
        ensure_sampler_locked();
        u64 begin_priv = read_private_usage();
        g_samples[g_sample_count++] = {tid, cls, begin_priv != 0, begin_priv, begin_priv, g_running, 0, 0};
        for (u32 i = 0; i + 1 < g_sample_count; i++) {
            if (g_running > g_samples[i].max_concurrent)
                g_samples[i].max_concurrent = g_running;
        }
    } else if (g_sample_count) {
        for (u32 i = 0; i < g_sample_count; i++) {
            if (g_running > g_samples[i].max_concurrent)
                g_samples[i].max_concurrent = g_running;
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
    workload_enter(now == COMPILE_AHEAD ? WORKLOAD_AHEAD_COMPILE : WORKLOAD_URGENT_COMPILE);
    if (first_running)
        WakeConditionVariable(&g_sampler_cv);
    if (act)
        act->scope = prev_scope;
    prof_union_enter(PROF_UNION_DRIVER_COMPILE);
    if (deferred) {
        u64 wait_us = prof_qpc_to_us(prof_now_qpc() - wait_start_qpc);
        ProfStat st = now == COMPILE_HELD    ? PROF_PSO_ADMISSION_HELD
                      : now == COMPILE_WANTED ? PROF_PSO_ADMISSION_WANTED
                                              : PROF_PSO_ADMISSION_AHEAD;
        prof_record(st, wait_us, rank == PIPELINE_NO_HELD_RANK ? 0 : rank);
    }
    if (g_held_tls != TLS_OUT_OF_INDEXES) {
        u64 packed = (held ? (rank + 1) & RANK_MASK : 0) | ((u64)now << PRIO_SHIFT) |
                     (past ? PAST_MEMORY_BIT : 0);
        TlsSetValue(g_held_tls, (void*)(uintptr_t)packed);
    }
}

void pipeline_compile_end(u64 reserve, u32 driver_ms, bool learn) {
    u64 noted = g_held_tls != TLS_OUT_OF_INDEXES ? (u64)(uintptr_t)TlsGetValue(g_held_tls) : 0;
    u64 held = noted & RANK_MASK;
    u32 prio = (u32)((noted & PRIO_MASK) >> PRIO_SHIFT);
    if (prio > COMPILE_HELD)
        prio = COMPILE_AHEAD;
    DWORD tid = GetCurrentThreadId();
    u64 end_priv = g_adaptive_enabled ? read_private_usage() : 0;

    AcquireSRWLockExclusive(&g_lock);
    g_running--;
    if (g_running_by_class[prio])
        g_running_by_class[prio]--;
    g_reserved -= reserve;
    if (noted & PAST_MEMORY_BIT)
        g_past_memory--;
    for (u32 i = 0; held && i < g_held_running; i++) {
        if (g_held_ranks[i] == held - 1) {
            g_held_ranks[i] = g_held_ranks[--g_held_running];
            break;
        }
    }
    for (u32 i = 0; i < g_sample_count; i++) {
        if (g_samples[i].tid == tid) {
            ActiveSample s = g_samples[i];
            g_samples[i] = g_samples[--g_sample_count];
            if (end_priv > s.peak_priv)
                s.peak_priv = end_priv;
            if (learn && s.learnable &&
                pipeline_reserve_sample_usable(s.max_concurrent, s.samples, s.begin_priv, s.peak_priv,
                                               s.ended_during))
                pipeline_reserve_observe(&g_estimator, s.cls, s.peak_priv - s.begin_priv);
            break;
        }
    }
    for (u32 i = 0; i < g_sample_count; i++)
        g_samples[i].ended_during++;
    g_window_completed++;
    g_window_driver_ms += driver_ms;
    g_ended++;
    ReleaseSRWLockExclusive(&g_lock);
    prof_union_leave(PROF_UNION_DRIVER_COMPILE);
    workload_leave(prio == COMPILE_AHEAD ? WORKLOAD_AHEAD_COMPILE : WORKLOAD_URGENT_COMPILE);
    AcquireSRWLockExclusive(&g_lock);
    WakeAllConditionVariable(&g_changed);
    ReleaseSRWLockExclusive(&g_lock);
    report();
}

void pipeline_compile_out_of_memory(bool final) {
    AcquireSRWLockExclusive(&g_lock);
    pipeline_reserve_reset(&g_estimator);
    ReleaseSRWLockExclusive(&g_lock);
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
