#include "common/profile.h"

#include <psapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "common/log.h"
#include "common/str.h"
#include "common/thread_slot.h"

volatile long g_prof_enabled = 0;
volatile long g_prof_tsc_invariant = 0;

static INIT_ONCE g_prof_once = INIT_ONCE_STATIC_INIT;
static LARGE_INTEGER g_prof_freq = {};
static LARGE_INTEGER g_prof_origin = {};
static u64 g_tsc_cal_qpc = 0;
static u64 g_tsc_cal_tsc = 0;
static volatile LONG64 g_tsc_hz = 0;
static volatile LONG64 g_tsc_last_cal_qpc = 0;
static SRWLOCK g_tsc_lock = SRWLOCK_INIT;
static ThreadSlot g_activity_tls;
static bool g_tls_ready = false;
static volatile long g_shader_cache_state = 0; // 0: unknown, 1: on, -1: off

static bool detect_invariant_tsc() {
    int info[4] = {};
    __cpuid(info, (int)0x80000000u);
    if ((u32)info[0] < 0x80000007u)
        return false;
    __cpuid(info, (int)0x80000007u);
    return (info[3] & (1 << 8)) != 0;
}

static BOOL CALLBACK prof_bootstrap(PINIT_ONCE, void*, void**) {
    QueryPerformanceFrequency(&g_prof_freq);
    QueryPerformanceCounter(&g_prof_origin);
    bool inv = detect_invariant_tsc();
    InterlockedExchange(&g_prof_tsc_invariant, inv ? 1 : -1);
    if (inv) {
        LARGE_INTEGER q;
        _mm_lfence();
        u64 t = __rdtsc();
        _mm_lfence();
        QueryPerformanceCounter(&q);
        g_tsc_cal_qpc = (u64)q.QuadPart;
        g_tsc_cal_tsc = t;
        g_tsc_last_cal_qpc = q.QuadPart;
    }
    g_activity_tls.init();
    g_tls_ready = true;
    return TRUE;
}

static void ensure_bootstrapped() {
    InitOnceExecuteOnce(&g_prof_once, prof_bootstrap, nullptr, nullptr);
}

bool prof_tsc_invariant() {
    long v = g_prof_tsc_invariant;
    if (v == 0) {
        ensure_bootstrapped();
        v = g_prof_tsc_invariant;
    }
    return v > 0;
}

u64 prof_now_qpc() {
    if (!g_prof_freq.QuadPart)
        ensure_bootstrapped();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (u64)now.QuadPart;
}

u64 prof_qpc_to_us(u64 ticks) {
    if (!g_prof_freq.QuadPart)
        ensure_bootstrapped();
    u64 f = (u64)g_prof_freq.QuadPart;
    if (!f)
        return 0;
    return ticks / f * 1000000ull + (ticks % f) * 1000000ull / f;
}

static u64 derive_tsc_hz(bool force) {
    u64 f = (u64)g_prof_freq.QuadPart;
    if (!f)
        return 0;
    LARGE_INTEGER qnow;
    _mm_lfence();
    u64 tnow = __rdtsc();
    _mm_lfence();
    QueryPerformanceCounter(&qnow);
    u64 dq = (u64)qnow.QuadPart > g_tsc_cal_qpc ? (u64)qnow.QuadPart - g_tsc_cal_qpc : 0;
    u64 dt = tnow > g_tsc_cal_tsc ? tnow - g_tsc_cal_tsc : 0;
    // Wait until at least 100 ms has elapsed before locking in a cached frequency.
    if (!force && dq < f / 10)
        return (dq && dt) ? (u64)((long double)dt * (long double)f / (long double)dq) : 0;
    if (dq < f / 100) {
        // Fallback only when forced before 10 ms: sample briefly to get a sane estimate.
        Sleep(10);
        _mm_lfence();
        tnow = __rdtsc();
        _mm_lfence();
        QueryPerformanceCounter(&qnow);
        dq = (u64)qnow.QuadPart > g_tsc_cal_qpc ? (u64)qnow.QuadPart - g_tsc_cal_qpc : 0;
        dt = tnow > g_tsc_cal_tsc ? tnow - g_tsc_cal_tsc : 0;
    }
    if (!dq || !dt)
        return 0;
    u64 hz = (u64)((long double)dt * (long double)f / (long double)dq);
    if (hz) {
        InterlockedExchange64(&g_tsc_hz, (LONG64)hz);
        InterlockedExchange64(&g_tsc_last_cal_qpc, qnow.QuadPart);
    }
    return hz;
}

u64 prof_tsc_to_us(u64 ticks) {
    if (!prof_tsc_invariant())
        return prof_qpc_to_us(ticks);
    u64 f = (u64)g_prof_freq.QuadPart;
    u64 hz = (u64)g_tsc_hz;
    if (hz == 0) {
        AcquireSRWLockExclusive(&g_tsc_lock);
        hz = (u64)g_tsc_hz;
        if (hz == 0)
            hz = derive_tsc_hz(true);
        ReleaseSRWLockExclusive(&g_tsc_lock);
    } else if (f) {
        u64 now_q = prof_now_qpc();
        u64 last = (u64)g_tsc_last_cal_qpc;
        // Re-derive lazily once >= 100 ms has elapsed since the previous calibration.
        if (now_q > last && now_q - last >= f / 10 && TryAcquireSRWLockExclusive(&g_tsc_lock)) {
            if (now_q > (u64)g_tsc_last_cal_qpc && now_q - (u64)g_tsc_last_cal_qpc >= f / 10) {
                u64 fresh = derive_tsc_hz(false);
                if (fresh)
                    hz = fresh;
            }
            ReleaseSRWLockExclusive(&g_tsc_lock);
        }
    }
    if (!hz)
        return 0;
    return ticks / hz * 1000000ull + (ticks % hz) * 1000000ull / hz;
}

struct UnionBucket {
    SRWLOCK lock;
    u32 count;
    u64 since_qpc;
    u64 total_us;
};

static UnionBucket g_unions[PROF_UNION_COUNT] = {
    {SRWLOCK_INIT, 0, 0, 0}, {SRWLOCK_INIT, 0, 0, 0}, {SRWLOCK_INIT, 0, 0, 0},
    {SRWLOCK_INIT, 0, 0, 0}, {SRWLOCK_INIT, 0, 0, 0},
};

static const char* const k_union_names[PROF_UNION_COUNT] = {
    "title_blocked", "gpu_held", "any_stall", "shader_busy", "driver_compile",
};

void prof_union_enter(ProfUnion id) {
    if (id >= PROF_UNION_COUNT)
        return;
    ensure_bootstrapped();
    UnionBucket& u = g_unions[id];
    AcquireSRWLockExclusive(&u.lock);
    if (u.count++ == 0)
        u.since_qpc = prof_now_qpc();
    ReleaseSRWLockExclusive(&u.lock);
}

void prof_union_leave(ProfUnion id) {
    if (id >= PROF_UNION_COUNT)
        return;
    UnionBucket& u = g_unions[id];
    AcquireSRWLockExclusive(&u.lock);
    if (u.count > 0 && --u.count == 0) {
        u64 now = prof_now_qpc();
        if (now > u.since_qpc)
            u.total_us += prof_qpc_to_us(now - u.since_qpc);
        u.since_qpc = 0;
    }
    ReleaseSRWLockExclusive(&u.lock);
}

u64 prof_union_total_us(ProfUnion id) {
    if (id >= PROF_UNION_COUNT)
        return 0;
    UnionBucket& u = g_unions[id];
    AcquireSRWLockExclusive(&u.lock);
    u64 total = u.total_us;
    if (u.count > 0 && u.since_qpc) {
        u64 now = prof_now_qpc();
        if (now > u.since_qpc)
            total += prof_qpc_to_us(now - u.since_qpc);
    }
    ReleaseSRWLockExclusive(&u.lock);
    return total;
}

void prof_note_shader_cache(bool on) {
    InterlockedExchange(&g_shader_cache_state, on ? 1 : -1);
}

// --- thread registry ---------------------------------------------------------------------------------

#define PROF_MAX_THREADS 512

static SRWLOCK g_thread_lock = SRWLOCK_INIT;
static ThreadActivity g_threads[PROF_MAX_THREADS];
static u32 g_thread_count = 0;

static ThreadActivity* find_or_add_thread(DWORD tid, bool create) {
    if (!tid)
        return nullptr;
    AcquireSRWLockShared(&g_thread_lock);
    u32 n = g_thread_count;
    for (u32 i = 0; i < n; i++) {
        if (g_threads[i].tid == tid) {
            ReleaseSRWLockShared(&g_thread_lock);
            return &g_threads[i];
        }
    }
    ReleaseSRWLockShared(&g_thread_lock);
    if (!create)
        return nullptr;

    AcquireSRWLockExclusive(&g_thread_lock);
    for (u32 i = 0; i < g_thread_count; i++) {
        if (g_threads[i].tid == tid) {
            ReleaseSRWLockExclusive(&g_thread_lock);
            return &g_threads[i];
        }
    }
    ThreadActivity* slot = nullptr;
    if (g_thread_count < PROF_MAX_THREADS) {
        slot = &g_threads[g_thread_count++];
        memset(slot, 0, sizeof(*slot));
        slot->tid = tid;
    } else {
        // Reuse an exited thread slot if the table filled up.
        for (u32 i = 0; i < PROF_MAX_THREADS; i++) {
            HANDLE h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, g_threads[i].tid);
            bool dead = !h;
            if (h) {
                DWORD ec = 0;
                dead = GetExitCodeThread(h, &ec) && ec != STILL_ACTIVE;
                CloseHandle(h);
            }
            if (dead) {
                slot = &g_threads[i];
                memset(slot, 0, sizeof(*slot));
                slot->tid = tid;
                break;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_thread_lock);
    return slot;
}

ThreadActivity* prof_current_activity() {
    ensure_bootstrapped();
    if (!g_tls_ready)
        return nullptr;
    ThreadActivity* slot = (ThreadActivity*)g_activity_tls.get();
    DWORD tid = GetCurrentThreadId();
    if (slot && slot->tid == tid)
        return slot;
    slot = find_or_add_thread(tid, true);
    if (slot)
        g_activity_tls.set((uptr)slot);
    return slot;
}

void prof_set_thread_name(DWORD tid, const char* name) {
    if (!name || !name[0])
        return;
    ensure_bootstrapped();
    if (tid == 0 || tid == (DWORD)-1)
        tid = GetCurrentThreadId();
    ThreadActivity* slot = find_or_add_thread(tid, true);
    if (!slot)
        return;
    AcquireSRWLockExclusive(&g_thread_lock);
    str_copy(slot->name, sizeof(slot->name), name);
    ReleaseSRWLockExclusive(&g_thread_lock);
}

void prof_set_thread_name_w(DWORD tid, const wchar_t* name) {
    if (!name || !name[0])
        return;
    char narrow[64];
    str_to_narrow(narrow, sizeof(narrow), name);
    prof_set_thread_name(tid, narrow);
}

bool prof_thread_activity(DWORD tid, char* out, usize cap) {
    if (!out || !cap)
        return false;
    out[0] = 0;
    ensure_bootstrapped();
    ThreadActivity* slot = find_or_add_thread(tid, false);
    if (!slot)
        return false;
    char name[64];
    AcquireSRWLockShared(&g_thread_lock);
    str_copy(name, sizeof(name), slot->name);
    ReleaseSRWLockShared(&g_thread_lock);

    const char* scope = (const char*)slot->scope;
    u64 hash = slot->detail_hash;
    u64 start = slot->start_qpc;
    if (!name[0] && !scope)
        return false;
    if (scope) {
        u64 now = prof_now_qpc();
        u64 ms = now > start ? prof_qpc_to_us(now - start) / 1000 : 0;
        if (name[0] && hash)
            snprintf(out, cap, "name='%s' scope='%s' key=%016llx elapsed=%llu ms", name, scope,
                     (unsigned long long)hash, (unsigned long long)ms);
        else if (name[0])
            snprintf(out, cap, "name='%s' scope='%s' elapsed=%llu ms", name, scope, (unsigned long long)ms);
        else if (hash)
            snprintf(out, cap, "scope='%s' key=%016llx elapsed=%llu ms", scope, (unsigned long long)hash,
                     (unsigned long long)ms);
        else
            snprintf(out, cap, "scope='%s' elapsed=%llu ms", scope, (unsigned long long)ms);
    } else {
        snprintf(out, cap, "name='%s'", name);
    }
    return true;
}

// --- stage stats & trace ring ------------------------------------------------------------------------

struct StatBucket {
    volatile LONG64 count;
    volatile LONG64 total_us;
    volatile LONG64 max_us;
    volatile LONG64 max_key;
};

static StatBucket g_stats[PROF_STAT_COUNT];

static const char* const k_stat_names[PROF_STAT_COUNT] = {
    "container_parse",
    "shader_cache_hit",
    "shader_cache_lookup",
    "shader_ir_lift",
    "shader_ir_build",
    "shader_ir_opt",
    "shader_dxil_lower",
    "shader_hlsl_trans",
    "shader_dxc_compile",
    "shader_queue_wait",
    "pso_compute_store",
    "pso_compute_cold",
    "pso_graphics_store",
    "pso_graphics_cold",
    "pso_mesh_store",
    "pso_mesh_cold",
    "pso_admission",
    "pso_admission_ahead",
    "pso_admission_wanted",
    "pso_admission_held",
    "pso_queue_wait",
    "pso_isolated_wall",
    "pso_isolated_driver",
    "pso_driver_blob",
    "pso_driver_alias",
    "pso_driver_cold",
    "wait_program",
    "wait_pipeline",
    "pipeline_hold",
    "queue_hold",
    "present",
    "placed_resource",
    "fence_wait",
    "execute_lists",
    "desc_mirror",
    "pt_submit",
    "target_tiles",
    "desc_sync_written",
    "desc_tick",
    "queue_lock",
    "backlog_run",
    "texture_upload",
    "d3d_exec",
    "gpu_collect",
    "submit_lock",
    "queue_sync",
    "pt_lock_wait",
    "pt_begin_list",
    "pt_record_units",
    "pt_apply_maps",
    "pt_execute",
    "pt_on_taken",
    "uploads_lock_wait",
    "uploads_pt_submit",
    "uploads_sync_submit",
    "pt_rec_work",
    "pt_rec_diff",
    "pt_rec_alloc",
    "pt_rec_copy",
    "ts_poll_dev",
    "ts_lock_wait",
    "ts_unmaps",
    "ts_rec_scan",
    "ts_scan_map",
    "ts_scan_res",
    "ts_scan_tiles",
    "ts_scan_trans",
    "ts_scan_watch",
    "ts_rec_stage",
    "ts_rec_alloc",
    "ts_rec_copy",
    "ts_rec_cmd",
    "ts_exec_close",
    "track_lock_wait",
    "track_spans",
    "track_index",
    "track_protect",
    "wait_frame_event",
    "cl_close",
    "wait_gpu_fence",
    "wait_os_event",
    "sleep_present",
    "cl_reset",
    "cl_dred_marker",
    "cl_user_data",
    "cl_pipeline",
    "cl_barrier",
    "cl_indirect",
    "cl_draw_call",
    "cl_root_addr",
    "cl_other_cmd",
    "view_create",
    "view_copy",
    "view_placed_tex",
    "view_buf_trans",
    "view_rec_acq",
    "view_rec_copy",
    "veh_write_fault",
    "veh_access_fault",
    "worker_os_wait",
    "worker_sleep",
    "dir_route",
    "dstorage_decode",
};
static_assert(ARRAY_COUNT(k_stat_names) == PROF_STAT_COUNT, "k_stat_names must match ProfStat");

struct alignas(64) CounterBucket {
    volatile LONG64 value;
};

static CounterBucket g_counters[PROF_COUNTER_COUNT];

static const char* const k_counter_names[PROF_COUNTER_COUNT] = {
    "draws",
    "dispatches",
    "barriers",
    "queue_submits",
    "fence_waits",
    "eager_flushes",
    "eager_merges",
    "eager_bytes",
    "dir_misses",
    "dir_routed",
    "dstorage_reqs",
    "dstorage_bytes",
    "upload_bytes",
    "readback_bytes",
    "gpu_queue_us",
};
static_assert(ARRAY_COUNT(k_counter_names) == PROF_COUNTER_COUNT,
              "k_counter_names must match ProfCounter");

void prof_counter_add(ProfCounter counter, u64 delta) {
    if (counter >= PROF_COUNTER_COUNT || !delta)
        return;
    InterlockedAdd64(&g_counters[counter].value, (LONG64)delta);
}

u64 prof_counter_get(ProfCounter counter) {
    if (counter >= PROF_COUNTER_COUNT)
        return 0;
    return (u64)InterlockedCompareExchange64(&g_counters[counter].value, 0, 0);
}

#define PROF_TRACE_CAP 65536 // power of two

struct ProfEvent {
    const char* cat;
    const char* name;
    u64 ts_us;
    u64 dur_us;
    u64 key;
    DWORD tid;
};

static ProfEvent* g_trace_events = nullptr;
static volatile LONG64 g_trace_write = 0;
static wchar_t g_trace_path[MAX_PATH];
static SRWLOCK g_dump_lock = SRWLOCK_INIT;

static bool always_trace_stat(ProfStat s) {
    switch (s) {
    case PROF_SHADER_IR_LIFT:
    case PROF_SHADER_DXIL_LOWER:
    case PROF_SHADER_HLSL_TRANS:
    case PROF_SHADER_DXC_COMPILE:
    case PROF_PSO_COMPUTE_STORE:
    case PROF_PSO_COMPUTE_COLD:
    case PROF_PSO_GRAPHICS_STORE:
    case PROF_PSO_GRAPHICS_COLD:
    case PROF_PSO_MESH_STORE:
    case PROF_PSO_MESH_COLD:
    case PROF_WAIT_PROGRAM:
    case PROF_WAIT_PIPELINE:
    case PROF_QUEUE_HOLD:
    case PROF_PRESENT:
        return true;
    default:
        return false;
    }
}

void prof_record(ProfStat stat, u64 dur_us, u64 key, const char* trace_cat, const char* trace_name) {
    if (stat >= PROF_STAT_COUNT)
        return;
    StatBucket& b = g_stats[stat];
    InterlockedIncrement64(&b.count);
    InterlockedAdd64(&b.total_us, (LONG64)dur_us);
    for (;;) {
        LONG64 prev = b.max_us;
        if ((LONG64)dur_us <= prev)
            break;
        if (InterlockedCompareExchange64(&b.max_us, (LONG64)dur_us, prev) == prev) {
            InterlockedExchange64(&b.max_key, (LONG64)key);
            break;
        }
    }
    if (!g_prof_enabled || !g_trace_events)
        return;
    if (dur_us < 100 && !always_trace_stat(stat))
        return;
    u64 now = prof_now_qpc();
    u64 now_us = now > (u64)g_prof_origin.QuadPart ? prof_qpc_to_us(now - (u64)g_prof_origin.QuadPart) : 0;
    u64 ts_us = now_us > dur_us ? now_us - dur_us : 0;
    LONG64 idx = InterlockedIncrement64(&g_trace_write) - 1;
    ProfEvent& ev = g_trace_events[(u64)idx & (PROF_TRACE_CAP - 1)];
    ev.cat = trace_cat ? trace_cat : "prof";
    ev.name = trace_name ? trace_name : k_stat_names[stat];
    ev.ts_us = ts_us;
    ev.dur_us = dur_us;
    ev.key = key;
    ev.tid = GetCurrentThreadId();
}

void prof_add_batch(ProfStat stat, u64 count, u64 total_us) {
    if (stat >= PROF_STAT_COUNT || !count)
        return;
    StatBucket& b = g_stats[stat];
    InterlockedAdd64(&b.count, (LONG64)count);
    InterlockedAdd64(&b.total_us, (LONG64)total_us);
    for (;;) {
        LONG64 prev = b.max_us;
        if ((LONG64)total_us <= prev)
            break;
        if (InterlockedCompareExchange64(&b.max_us, (LONG64)total_us, prev) == prev)
            break;
    }
}

void prof_add_view_sample(bool is_copy, u64 ticks) {
    ThreadActivity* slot = prof_current_activity();
    if (!slot) {
        prof_add_batch(is_copy ? PROF_VIEW_COPY : PROF_VIEW_CREATE, 1, prof_qpc_to_us(ticks));
        return;
    }
    if (is_copy) {
        slot->view_copy_ticks += ticks;
        slot->total_view_copy_ticks += ticks;
        if (++slot->view_copy_count >= 256) {
            prof_add_batch(PROF_VIEW_COPY, slot->view_copy_count, prof_qpc_to_us(slot->view_copy_ticks));
            slot->view_copy_count = 0;
            slot->view_copy_ticks = 0;
        }
    } else {
        slot->view_create_ticks += ticks;
        slot->total_view_create_ticks += ticks;
        if (++slot->view_create_count >= 256) {
            prof_add_batch(PROF_VIEW_CREATE, slot->view_create_count, prof_qpc_to_us(slot->view_create_ticks));
            slot->view_create_count = 0;
            slot->view_create_ticks = 0;
        }
    }
}

void prof_add_view_sub(u32 sub, u64 ticks) {
    if (sub >= 4)
        return;
    ProfStat stat = (ProfStat)(PROF_VIEW_PLACED_TEX + sub);
    ThreadActivity* slot = prof_current_activity();
    if (!slot) {
        prof_add_batch(stat, 1, prof_qpc_to_us(ticks));
        return;
    }
    slot->view_sub_ticks[sub] += ticks;
    if (++slot->view_sub_counts[sub] >= 256) {
        prof_add_batch(stat, slot->view_sub_counts[sub], prof_qpc_to_us(slot->view_sub_ticks[sub]));
        slot->view_sub_counts[sub] = 0;
        slot->view_sub_ticks[sub] = 0;
    }
}

// --- frame time percentiles --------------------------------------------------------------------------

#define PROF_FRAME_RING 2048

static SRWLOCK g_frame_lock = SRWLOCK_INIT;
static u64 g_frame_last_qpc = 0;
static u64 g_frame_last_report_qpc = 0;
static u64 g_frame_last_summary_qpc = 0;
static u32 g_frame_us[PROF_FRAME_RING];
static u32 g_frame_write = 0;
static u32 g_frame_count = 0;
static u64 g_frame_total = 0;

static int cmp_u32(const void* a, const void* b) {
    u32 x = *(const u32*)a;
    u32 y = *(const u32*)b;
    return x < y ? -1 : x > y;
}

static bool compute_frame_percentiles(f64* p50_ms, f64* p95_ms, f64* p99_ms, f64* max_ms, f64* fps,
                                      u32* samples_out) {
    u32 copy[PROF_FRAME_RING];
    u32 n = 0;
    AcquireSRWLockShared(&g_frame_lock);
    n = g_frame_count;
    if (n > PROF_FRAME_RING)
        n = PROF_FRAME_RING;
    if (n)
        memcpy(copy, g_frame_us, n * sizeof(u32));
    ReleaseSRWLockShared(&g_frame_lock);
    if (!n)
        return false;
    u64 sum_us = 0;
    for (u32 i = 0; i < n; i++)
        sum_us += copy[i];
    qsort(copy, n, sizeof(u32), cmp_u32);
    *p50_ms = copy[(n - 1) * 50 / 100] / 1000.0;
    *p95_ms = copy[(n - 1) * 95 / 100] / 1000.0;
    *p99_ms = copy[(n - 1) * 99 / 100] / 1000.0;
    *max_ms = copy[n - 1] / 1000.0;
    *fps = sum_us ? ((f64)n * 1000000.0 / (f64)sum_us) : 0.0;
    *samples_out = n;
    return true;
}

static volatile long g_present_tid = 0;
static volatile long g_present_signalers[16];

struct FenceEventEntry {
    void* volatile handle;
    volatile u64 value;
};
static FenceEventEntry g_fence_events[64];
static volatile long g_fence_event_rr = 0;

struct EventSignalEntry {
    void* volatile handle;
    volatile long tid;
};
static EventSignalEntry g_event_signals[64];
static volatile long g_event_signal_rr = 0;

DWORD prof_present_tid() {
    return (DWORD)g_present_tid;
}

void prof_mark_present_signaler(DWORD tid) {
    if (!g_prof_enabled || !tid)
        return;
    for (u32 i = 0; i < ARRAY_COUNT(g_present_signalers); i++) {
        if ((DWORD)g_present_signalers[i] == tid)
            return;
    }
    for (u32 i = 0; i < ARRAY_COUNT(g_present_signalers); i++) {
        if (g_present_signalers[i] == 0 &&
            InterlockedCompareExchange(&g_present_signalers[i], (long)tid, 0) == 0)
            return;
    }
}

bool prof_is_present_signaler(DWORD tid) {
    if (!tid)
        return false;
    for (u32 i = 0; i < ARRAY_COUNT(g_present_signalers); i++) {
        if ((DWORD)g_present_signalers[i] == tid)
            return true;
    }
    return false;
}

void prof_note_event_signal(HANDLE handle, DWORD tid) {
    if (!g_prof_enabled || !handle)
        return;
    for (u32 i = 0; i < ARRAY_COUNT(g_event_signals); i++) {
        if (g_event_signals[i].handle == handle) {
            InterlockedExchange(&g_event_signals[i].tid, (long)tid);
            return;
        }
    }
    for (u32 i = 0; i < ARRAY_COUNT(g_event_signals); i++) {
        if (g_event_signals[i].handle == nullptr &&
            InterlockedCompareExchangePointer(&g_event_signals[i].handle, handle, nullptr) == nullptr) {
            InterlockedExchange(&g_event_signals[i].tid, (long)tid);
            return;
        }
    }
    u32 idx = (u32)(InterlockedIncrement(&g_event_signal_rr) - 1) & (ARRAY_COUNT(g_event_signals) - 1);
    InterlockedExchange(&g_event_signals[idx].tid, (long)tid);
    InterlockedExchangePointer(&g_event_signals[idx].handle, handle);
}

DWORD prof_last_event_signaler(HANDLE handle) {
    if (!handle)
        return 0;
    for (u32 i = 0; i < ARRAY_COUNT(g_event_signals); i++) {
        if (g_event_signals[i].handle == handle)
            return (DWORD)g_event_signals[i].tid;
    }
    return 0;
}

void prof_note_fence_event(HANDLE event, u64 value) {
    if (!g_prof_enabled || !event)
        return;
    for (u32 i = 0; i < ARRAY_COUNT(g_fence_events); i++) {
        if (g_fence_events[i].handle == event) {
            g_fence_events[i].value = value;
            return;
        }
    }
    for (u32 i = 0; i < ARRAY_COUNT(g_fence_events); i++) {
        if (g_fence_events[i].handle == nullptr &&
            InterlockedCompareExchangePointer(&g_fence_events[i].handle, event, nullptr) == nullptr) {
            g_fence_events[i].value = value;
            return;
        }
    }
    u32 idx = (u32)(InterlockedIncrement(&g_fence_event_rr) - 1) & (ARRAY_COUNT(g_fence_events) - 1);
    g_fence_events[idx].value = value;
    InterlockedExchangePointer(&g_fence_events[idx].handle, event);
}

bool prof_match_fence_event(HANDLE event, bool consume, u64* value_out) {
    if (!event)
        return false;
    for (u32 i = 0; i < ARRAY_COUNT(g_fence_events); i++) {
        if (g_fence_events[i].handle == event) {
            if (value_out)
                *value_out = g_fence_events[i].value;
            if (consume)
                InterlockedCompareExchangePointer(&g_fence_events[i].handle, nullptr, event);
            return true;
        }
    }
    return false;
}

void prof_frame_presented() {
    ensure_bootstrapped();
    InterlockedExchange(&g_present_tid, (long)GetCurrentThreadId());
    u64 now = prof_now_qpc();
    bool do_frame_log = false;
    bool do_periodic_summary = false;

    AcquireSRWLockExclusive(&g_frame_lock);
    if (g_frame_last_qpc && now > g_frame_last_qpc) {
        u64 dt_us = prof_qpc_to_us(now - g_frame_last_qpc);
        if (dt_us > 0xFFFFFFFFull)
            dt_us = 0xFFFFFFFFull;
        g_frame_us[g_frame_write] = (u32)dt_us;
        g_frame_write = (g_frame_write + 1) % PROF_FRAME_RING;
        if (g_frame_count < PROF_FRAME_RING)
            g_frame_count++;
        g_frame_total++;
    }
    g_frame_last_qpc = now;
    if (g_prof_enabled) {
        if (!g_frame_last_report_qpc) {
            g_frame_last_report_qpc = now;
            g_frame_last_summary_qpc = now;
        } else {
            if (prof_qpc_to_us(now - g_frame_last_report_qpc) >= 10000000ull) {
                g_frame_last_report_qpc = now;
                do_frame_log = true;
            }
            if (prof_qpc_to_us(now - g_frame_last_summary_qpc) >= 30000000ull) {
                g_frame_last_summary_qpc = now;
                do_periodic_summary = true;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_frame_lock);

    if (do_frame_log) {
        f64 p50, p95, p99, max_ms, fps;
        u32 n = 0;
        if (compute_frame_percentiles(&p50, &p95, &p99, &max_ms, &fps, &n))
            LOG_I("prof", "frames (%u window, %llu total): %.1f fps, p50=%.1f ms, p95=%.1f ms, p99=%.1f ms, max=%.1f ms",
                  n, (unsigned long long)g_frame_total, fps, p50, p95, p99, max_ms);
    }
    if (do_periodic_summary)
        prof_dump_summary("periodic");
}

// --- init & summary/trace dump -----------------------------------------------------------------------

void prof_init(bool enabled, const wchar_t* trace_path) {
    ensure_bootstrapped();
    char env[16] = {};
    if (!enabled && GetEnvironmentVariableA("SLUDGE_PROFILE", env, sizeof(env)) && env[0] && env[0] != '0')
        enabled = true;
    wchar_t env_path[MAX_PATH] = {};
    if ((!trace_path || !trace_path[0]) &&
        GetEnvironmentVariableW(L"SLUDGE_PROFILE_PATH", env_path, MAX_PATH) && env_path[0]) {
        trace_path = env_path;
        enabled = true;
    }
    if (!enabled)
        return;
    if (trace_path && trace_path[0]) {
        str_copy_w(g_trace_path, MAX_PATH, trace_path);
    } else {
        wchar_t self[MAX_PATH], dir[MAX_PATH];
        GetModuleFileNameW(nullptr, self, MAX_PATH);
        path_dir_w(dir, MAX_PATH, self);
        _snwprintf(g_trace_path, MAX_PATH, L"%s\\sludgemu_profile.json", dir);
        g_trace_path[MAX_PATH - 1] = 0;
    }
    if (!g_trace_events)
        g_trace_events = (ProfEvent*)calloc(PROF_TRACE_CAP, sizeof(ProfEvent));
    InterlockedExchange(&g_prof_enabled, 1);
    char narrow[MAX_PATH * 2];
    str_to_narrow(narrow, sizeof(narrow), g_trace_path);
    LOG_I("prof", "QPC profiler enabled (trace -> %s)", narrow);
}

static void write_json_escaped(FILE* f, const char* s) {
    fputc('"', f);
    for (const char* p = s ? s : ""; *p; p++) {
        if (*p == '"' || *p == '\\')
            fputc('\\', f);
        else if ((u8)*p < 0x20)
            continue;
        fputc(*p, f);
    }
    fputc('"', f);
}

static void write_trace_json() {
    if (!g_prof_enabled || !g_trace_events || !g_trace_path[0])
        return;
    wchar_t tmp[MAX_PATH];
    _snwprintf(tmp, MAX_PATH, L"%s.tmp", g_trace_path);
    tmp[MAX_PATH - 1] = 0;
    FILE* f = _wfopen(tmp, L"wb");
    if (!f)
        return;
    DWORD pid = GetCurrentProcessId();
    fprintf(f, "{\"traceEvents\":[\n");
    bool first = true;

    // Emit thread_name metadata events for all named threads.
    AcquireSRWLockShared(&g_thread_lock);
    u32 tn = g_thread_count;
    for (u32 i = 0; i < tn; i++) {
        if (!g_threads[i].tid || !g_threads[i].name[0])
            continue;
        if (!first)
            fprintf(f, ",\n");
        first = false;
        fprintf(f, "{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":%lu,\"tid\":%lu,\"args\":{\"name\":", pid,
                g_threads[i].tid);
        write_json_escaped(f, g_threads[i].name);
        fprintf(f, "}}");
    }
    ReleaseSRWLockShared(&g_thread_lock);

    LONG64 total = g_trace_write;
    u64 count = (u64)total < PROF_TRACE_CAP ? (u64)total : PROF_TRACE_CAP;
    u64 start = (u64)total > PROF_TRACE_CAP ? (u64)total - PROF_TRACE_CAP : 0;
    for (u64 i = 0; i < count; i++) {
        const ProfEvent& ev = g_trace_events[(start + i) & (PROF_TRACE_CAP - 1)];
        if (!ev.name)
            continue;
        if (!first)
            fprintf(f, ",\n");
        first = false;
        fprintf(f, "{\"ph\":\"X\",\"cat\":");
        write_json_escaped(f, ev.cat);
        fprintf(f, ",\"name\":");
        write_json_escaped(f, ev.name);
        fprintf(f, ",\"ts\":%llu,\"dur\":%llu,\"pid\":%lu,\"tid\":%lu", (unsigned long long)ev.ts_us,
                (unsigned long long)ev.dur_us, pid, ev.tid);
        if (ev.key)
            fprintf(f, ",\"args\":{\"key\":\"0x%016llx\"}", (unsigned long long)ev.key);
        fputc('}', f);
    }
    fprintf(f, "\n]}\n");
    fclose(f);
    MoveFileExW(tmp, g_trace_path, MOVEFILE_REPLACE_EXISTING);
}

static void write_summary_json(const char* reason, u64 priv_mib, u64 peak_priv_mib, u64 ws_mib,
                               u64 peak_ws_mib, u64 avail_phys_mib, u64 page_faults, bool has_frames,
                               f64 p50, f64 p95, f64 p99, f64 max_ms, f64 fps, u32 fn, LONG64 sh_hit,
                               LONG64 sh_miss, LONG64 pso_store, LONG64 pso_cold) {
    if (!g_prof_enabled || !g_trace_path[0])
        return;
    wchar_t dir[MAX_PATH], summary_path[MAX_PATH], tmp[MAX_PATH];
    path_dir_w(dir, MAX_PATH, g_trace_path);
    _snwprintf(summary_path, MAX_PATH, L"%s\\sludgemu_summary.json", dir);
    summary_path[MAX_PATH - 1] = 0;
    _snwprintf(tmp, MAX_PATH, L"%s.tmp", summary_path);
    tmp[MAX_PATH - 1] = 0;
    FILE* f = _wfopen(tmp, L"wb");
    if (!f)
        return;
    DWORD lp = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    fprintf(f, "{\n");
    fprintf(f, "  \"schema_version\": 1,\n");
    fprintf(f, "  \"reason\": ");
    write_json_escaped(f, reason ? reason : "manual");
    fprintf(f, ",\n");
    fprintf(f, "  \"logical_processors\": %lu,\n", (unsigned long)lp);
    fprintf(f,
            "  \"frames\": {\"samples\": %u, \"total\": %llu, \"fps\": %.2f, \"p50_ms\": %.3f, "
            "\"p95_ms\": %.3f, \"p99_ms\": %.3f, \"max_ms\": %.3f},\n",
            has_frames ? fn : 0u, (unsigned long long)g_frame_total, has_frames ? fps : 0.0,
            has_frames ? p50 : 0.0, has_frames ? p95 : 0.0, has_frames ? p99 : 0.0,
            has_frames ? max_ms : 0.0);
    fprintf(f,
            "  \"memory\": {\"private_mib\": %llu, \"peak_private_mib\": %llu, \"working_set_mib\": %llu, "
            "\"peak_working_set_mib\": %llu, \"avail_phys_mib\": %llu, \"page_faults\": %llu},\n",
            (unsigned long long)priv_mib, (unsigned long long)peak_priv_mib, (unsigned long long)ws_mib,
            (unsigned long long)peak_ws_mib, (unsigned long long)avail_phys_mib,
            (unsigned long long)page_faults);
    const char* sc_state = g_shader_cache_state < 0 ? "off" : g_shader_cache_state > 0 ? "on" : "unknown";
    f64 sh_rate = (sh_hit + sh_miss) > 0 ? 100.0 * (f64)sh_hit / (f64)(sh_hit + sh_miss) : 0.0;
    f64 pso_rate = (pso_store + pso_cold) > 0 ? 100.0 * (f64)pso_store / (f64)(pso_store + pso_cold) : 0.0;
    fprintf(f,
            "  \"shader_cache\": {\"state\": \"%s\", \"hits\": %lld, \"misses\": %lld, "
            "\"hit_rate_pct\": %.2f},\n",
            sc_state, (long long)sh_hit, (long long)sh_miss, sh_rate);
    fprintf(f, "  \"pso_store\": {\"hits\": %lld, \"cold\": %lld, \"hit_rate_pct\": %.2f},\n",
            (long long)pso_store, (long long)pso_cold, pso_rate);
    fprintf(f, "  \"unions\": {");
    bool first = true;
    for (u32 i = 0; i < PROF_UNION_COUNT; i++) {
        u64 w = prof_union_total_us((ProfUnion)i);
        if (!first)
            fprintf(f, ", ");
        first = false;
        fprintf(f, "\"%s\": %llu", k_union_names[i], (unsigned long long)w);
    }
    fprintf(f, "},\n");
    fprintf(f, "  \"stats\": {\n");
    first = true;
    for (u32 i = 0; i < PROF_STAT_COUNT; i++) {
        LONG64 c = g_stats[i].count;
        if (!c)
            continue;
        if (!first)
            fprintf(f, ",\n");
        first = false;
        fprintf(f, "    \"%s\": {\"count\": %lld, \"total_us\": %lld, \"max_us\": %lld}", k_stat_names[i],
                (long long)c, (long long)g_stats[i].total_us, (long long)g_stats[i].max_us);
    }
    fprintf(f, "\n  },\n");
    fprintf(f, "  \"counters\": {\n");
    for (u32 i = 0; i < PROF_COUNTER_COUNT; i++) {
        u64 v = prof_counter_get((ProfCounter)i);
        fprintf(f, "    \"%s\": %llu%s\n", k_counter_names[i], (unsigned long long)v,
                i + 1 < PROF_COUNTER_COUNT ? "," : "");
    }
    fprintf(f, "  }\n}\n");
    fclose(f);
    MoveFileExW(tmp, summary_path, MOVEFILE_REPLACE_EXISTING);
}

void prof_dump_summary(const char* reason) {
    ensure_bootstrapped();
    AcquireSRWLockExclusive(&g_dump_lock);
    PROCESS_MEMORY_COUNTERS_EX m = {};
    m.cb = sizeof(m);
    u64 priv_mib = 0, peak_priv_mib = 0, ws_mib = 0, peak_ws_mib = 0, page_faults = 0;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&m, sizeof(m))) {
        priv_mib = m.PrivateUsage >> 20;
        peak_priv_mib = m.PeakPagefileUsage >> 20;
        ws_mib = m.WorkingSetSize >> 20;
        peak_ws_mib = m.PeakWorkingSetSize >> 20;
        page_faults = m.PageFaultCount;
    }
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    u64 avail_phys_mib = 0;
    if (GlobalMemoryStatusEx(&ms))
        avail_phys_mib = ms.ullAvailPhys >> 20;
    LOG_I("prof",
          "==== profiler summary (%s) | private %llu MiB (peak %llu MiB), working set %llu MiB (peak %llu MiB), avail_phys %llu MiB, page_faults %llu ====",
          reason ? reason : "manual", (unsigned long long)priv_mib, (unsigned long long)peak_priv_mib,
          (unsigned long long)ws_mib, (unsigned long long)peak_ws_mib, (unsigned long long)avail_phys_mib,
          (unsigned long long)page_faults);

    f64 p50 = 0, p95 = 0, p99 = 0, max_ms = 0, fps = 0;
    u32 fn = 0;
    bool has_frames = compute_frame_percentiles(&p50, &p95, &p99, &max_ms, &fps, &fn);
    if (has_frames)
        LOG_I("prof", "  frames (%u window, %llu total): %.1f fps, p50=%.1f ms, p95=%.1f ms, p99=%.1f ms, max=%.1f ms",
              fn, (unsigned long long)g_frame_total, fps, p50, p95, p99, max_ms);

    LONG64 sh_hit = g_stats[PROF_SHADER_CACHE_HIT].count;
    LONG64 sh_miss = g_stats[PROF_SHADER_IR_LIFT].count + g_stats[PROF_SHADER_HLSL_TRANS].count;
    if (g_shader_cache_state < 0)
        LOG_I("prof", "  shader cache: OFF (SLUDGE_SHADER_CACHE=0) (%lld / %lld hits)", (long long)sh_hit,
              (long long)(sh_hit + sh_miss));
    else if (sh_hit + sh_miss > 0)
        LOG_I("prof", "  shader cache hit rate: %lld / %lld (%.1f%%)", (long long)sh_hit,
              (long long)(sh_hit + sh_miss), 100.0 * (f64)sh_hit / (f64)(sh_hit + sh_miss));

    LONG64 pso_store = g_stats[PROF_PSO_COMPUTE_STORE].count + g_stats[PROF_PSO_GRAPHICS_STORE].count +
                       g_stats[PROF_PSO_MESH_STORE].count;
    LONG64 pso_cold = g_stats[PROF_PSO_COMPUTE_COLD].count + g_stats[PROF_PSO_GRAPHICS_COLD].count +
                      g_stats[PROF_PSO_MESH_COLD].count;
    if (pso_store + pso_cold > 0)
        LOG_I("prof", "  PSO store hit rate: %lld / %lld (%.1f%%)", (long long)pso_store,
              (long long)(pso_store + pso_cold), 100.0 * (f64)pso_store / (f64)(pso_store + pso_cold));

    u64 shader_wall_us = prof_union_total_us(PROF_UNION_SHADER_BUSY);
    u64 driver_wall_us = prof_union_total_us(PROF_UNION_DRIVER_COMPILE);
    u64 shader_cum_us = (u64)g_stats[PROF_SHADER_IR_LIFT].total_us +
                        (u64)g_stats[PROF_SHADER_DXIL_LOWER].total_us +
                        (u64)g_stats[PROF_SHADER_HLSL_TRANS].total_us +
                        (u64)g_stats[PROF_SHADER_DXC_COMPILE].total_us;
    u64 driver_cum_us = (u64)g_stats[PROF_PSO_COMPUTE_COLD].total_us +
                        (u64)g_stats[PROF_PSO_GRAPHICS_COLD].total_us +
                        (u64)g_stats[PROF_PSO_MESH_COLD].total_us;
    bool any_union = false;
    for (u32 i = 0; i < PROF_UNION_COUNT; i++) {
        u64 w = prof_union_total_us((ProfUnion)i);
        if (!w)
            continue;
        any_union = true;
        if (i == PROF_UNION_SHADER_BUSY && shader_cum_us)
            LOG_I("prof", "  wall %-16s %8.2f s (cum=%8.2f s, avg concurrency=%.2fx)", k_union_names[i],
                  (f64)w / 1e6, (f64)shader_cum_us / 1e6, (f64)shader_cum_us / (f64)w);
        else if (i == PROF_UNION_DRIVER_COMPILE && driver_cum_us)
            LOG_I("prof", "  wall %-16s %8.2f s (cum=%8.2f s, avg concurrency=%.2fx)", k_union_names[i],
                  (f64)w / 1e6, (f64)driver_cum_us / 1e6, (f64)driver_cum_us / (f64)w);
        else
            LOG_I("prof", "  wall %-16s %8.2f s", k_union_names[i], (f64)w / 1e6);
    }
    (void)any_union;
    (void)shader_wall_us;
    (void)driver_wall_us;

    for (u32 i = 0; i < PROF_STAT_COUNT; i++) {
        LONG64 c = g_stats[i].count;
        if (!c)
            continue;
        f64 tot_ms = (f64)g_stats[i].total_us / 1000.0;
        f64 avg_ms = tot_ms / (f64)c;
        f64 mx_ms = (f64)g_stats[i].max_us / 1000.0;
        u64 mx_key = (u64)g_stats[i].max_key;
        const char* note = i == PROF_QUEUE_HOLD ? " [per deferred dispatch, overlapping]" : "";
        if (mx_key)
            LOG_I("prof", "  %-20s count=%6lld total=%8.1f ms avg=%6.2f ms max=%7.1f ms (key %016llx)%s",
                  k_stat_names[i], (long long)c, tot_ms, avg_ms, mx_ms, (unsigned long long)mx_key, note);
        else
            LOG_I("prof", "  %-20s count=%6lld total=%8.1f ms avg=%6.2f ms max=%7.1f ms%s", k_stat_names[i],
                  (long long)c, tot_ms, avg_ms, mx_ms, note);
    }
    {
        struct ThreadViewStat {
            DWORD tid;
            char name[32];
            u64 create_ticks;
            u64 copy_ticks;
        };
        ThreadViewStat top[8] = {};
        u32 top_n = 0;
        AcquireSRWLockShared(&g_thread_lock);
        for (u32 i = 0; i < g_thread_count; i++) {
            u64 ct = g_threads[i].total_view_create_ticks;
            u64 cp = g_threads[i].total_view_copy_ticks;
            u64 tot = ct + cp;
            if (!tot)
                continue;
            u32 pos = top_n;
            while (pos > 0 && tot > top[pos - 1].create_ticks + top[pos - 1].copy_ticks) {
                if (pos < ARRAY_COUNT(top))
                    top[pos] = top[pos - 1];
                pos--;
            }
            if (pos < ARRAY_COUNT(top)) {
                top[pos].tid = g_threads[i].tid;
                str_copy(top[pos].name, sizeof(top[pos].name), g_threads[i].name);
                top[pos].create_ticks = ct;
                top[pos].copy_ticks = cp;
                if (top_n < ARRAY_COUNT(top))
                    top_n++;
            }
        }
        ReleaseSRWLockShared(&g_thread_lock);
        if (top_n) {
            char buf[768];
            int off = 0;
            for (u32 i = 0; i < top_n && off < (int)sizeof(buf) - 1; i++) {
                f64 cr_ms = (f64)prof_qpc_to_us(top[i].create_ticks) / 1000.0;
                f64 cp_ms = (f64)prof_qpc_to_us(top[i].copy_ticks) / 1000.0;
                int w = snprintf(buf + off, sizeof(buf) - (usize)off, "%sTID=%lu(%s):%.1f/%.1fms",
                                 i ? " " : "", (unsigned long)top[i].tid, top[i].name, cr_ms, cp_ms);
                if (w > 0)
                    off += w < (int)sizeof(buf) - off ? w : (int)sizeof(buf) - off - 1;
            }
            LOG_I("prof", "  view_create/copy by thread: %s", buf);
        }
    }
    for (u32 i = 0; i < PROF_COUNTER_COUNT; i++) {
        u64 v = prof_counter_get((ProfCounter)i);
        if (v)
            LOG_I("prof", "  counter %-18s %llu", k_counter_names[i], (unsigned long long)v);
    }
    write_summary_json(reason, priv_mib, peak_priv_mib, ws_mib, peak_ws_mib, avail_phys_mib, page_faults,
                       has_frames, p50, p95, p99, max_ms, fps, fn, sh_hit, sh_miss, pso_store, pso_cold);
    write_trace_json();
    LOG_I("prof", "==== end profiler summary ====");
    ReleaseSRWLockExclusive(&g_dump_lock);
}
