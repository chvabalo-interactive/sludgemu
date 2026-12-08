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

static INIT_ONCE g_prof_once = INIT_ONCE_STATIC_INIT;
static LARGE_INTEGER g_prof_freq = {};
static LARGE_INTEGER g_prof_origin = {};
static ThreadSlot g_activity_tls;
static bool g_tls_ready = false;

static BOOL CALLBACK prof_bootstrap(PINIT_ONCE, void*, void**) {
    QueryPerformanceFrequency(&g_prof_freq);
    QueryPerformanceCounter(&g_prof_origin);
    g_activity_tls.init();
    g_tls_ready = true;
    return TRUE;
}

static void ensure_bootstrapped() {
    InitOnceExecuteOnce(&g_prof_once, prof_bootstrap, nullptr, nullptr);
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
    "shader_ir_lift",
    "shader_dxil_lower",
    "shader_hlsl_trans",
    "shader_dxc_compile",
    "pso_compute_store",
    "pso_compute_cold",
    "pso_graphics_store",
    "pso_graphics_cold",
    "pso_mesh_store",
    "pso_mesh_cold",
    "pso_admission",
    "pso_isolated_wall",
    "pso_isolated_driver",
    "wait_program",
    "wait_pipeline",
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
    "target_prelude",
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
    "view_rec_hit",
    "view_rec_miss",
    "veh_write_fault",
    "veh_access_fault",
    "worker_os_wait",
    "worker_sleep",
};
static_assert(ARRAY_COUNT(k_stat_names) == PROF_STAT_COUNT, "k_stat_names must match ProfStat");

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
    if (!g_prof_enabled)
        return;
    if (ThreadActivity* slot = prof_current_activity()) {
        slot->stage_us[stat] += dur_us;
        slot->stage_counts[stat]++;
    }
    if (!g_trace_events)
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
    if (g_prof_enabled) {
        if (ThreadActivity* slot = prof_current_activity()) {
            slot->stage_us[stat] += total_us;
            slot->stage_counts[stat] += count;
        }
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
        if (++slot->view_copy_count >= 256) {
            prof_add_batch(PROF_VIEW_COPY, slot->view_copy_count, prof_qpc_to_us(slot->view_copy_ticks));
            slot->view_copy_count = 0;
            slot->view_copy_ticks = 0;
        }
    } else {
        slot->view_create_ticks += ticks;
        if (++slot->view_create_count >= 256) {
            prof_add_batch(PROF_VIEW_CREATE, slot->view_create_count, prof_qpc_to_us(slot->view_create_ticks));
            slot->view_create_count = 0;
            slot->view_create_ticks = 0;
        }
    }
}

void prof_add_view_sub(u32 sub, u64 ticks) {
    if (sub >= 6)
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

void prof_dump_summary(const char* reason) {
    ensure_bootstrapped();
    AcquireSRWLockExclusive(&g_dump_lock);
    PROCESS_MEMORY_COUNTERS m = {};
    m.cb = sizeof(m);
    u64 priv_mib = 0, ws_mib = 0, peak_ws_mib = 0, page_faults = 0;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof(m))) {
        priv_mib = m.PagefileUsage >> 20;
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
          "==== profiler summary (%s) | private %llu MiB, working set %llu MiB (peak %llu MiB), avail_phys %llu MiB, page_faults %llu ====",
          reason ? reason : "manual", (unsigned long long)priv_mib, (unsigned long long)ws_mib,
          (unsigned long long)peak_ws_mib, (unsigned long long)avail_phys_mib,
          (unsigned long long)page_faults);

    f64 p50 = 0, p95 = 0, p99 = 0, max_ms = 0, fps = 0;
    u32 fn = 0;
    if (compute_frame_percentiles(&p50, &p95, &p99, &max_ms, &fps, &fn))
        LOG_I("prof", "  frames (%u window, %llu total): %.1f fps, p50=%.1f ms, p95=%.1f ms, p99=%.1f ms, max=%.1f ms",
              fn, (unsigned long long)g_frame_total, fps, p50, p95, p99, max_ms);

    LONG64 sh_hit = g_stats[PROF_SHADER_CACHE_HIT].count;
    LONG64 sh_miss = g_stats[PROF_SHADER_IR_LIFT].count + g_stats[PROF_SHADER_HLSL_TRANS].count;
    if (sh_hit + sh_miss > 0)
        LOG_I("prof", "  shader cache hit rate: %lld / %lld (%.1f%%)", (long long)sh_hit,
              (long long)(sh_hit + sh_miss), 100.0 * (f64)sh_hit / (f64)(sh_hit + sh_miss));

    LONG64 pso_store = g_stats[PROF_PSO_COMPUTE_STORE].count + g_stats[PROF_PSO_GRAPHICS_STORE].count +
                       g_stats[PROF_PSO_MESH_STORE].count;
    LONG64 pso_cold = g_stats[PROF_PSO_COMPUTE_COLD].count + g_stats[PROF_PSO_GRAPHICS_COLD].count +
                      g_stats[PROF_PSO_MESH_COLD].count;
    if (pso_store + pso_cold > 0)
        LOG_I("prof", "  PSO store hit rate: %lld / %lld (%.1f%%)", (long long)pso_store,
              (long long)(pso_store + pso_cold), 100.0 * (f64)pso_store / (f64)(pso_store + pso_cold));

    for (u32 i = 0; i < PROF_STAT_COUNT; i++) {
        LONG64 c = g_stats[i].count;
        if (!c)
            continue;
        f64 tot_ms = (f64)g_stats[i].total_us / 1000.0;
        f64 avg_ms = tot_ms / (f64)c;
        f64 mx_ms = (f64)g_stats[i].max_us / 1000.0;
        u64 mx_key = (u64)g_stats[i].max_key;
        if (mx_key)
            LOG_I("prof", "  %-20s count=%6lld total=%8.1f ms avg=%6.2f ms max=%7.1f ms (key %016llx)",
                  k_stat_names[i], (long long)c, tot_ms, avg_ms, mx_ms, (unsigned long long)mx_key);
        else
            LOG_I("prof", "  %-20s count=%6lld total=%8.1f ms avg=%6.2f ms max=%7.1f ms", k_stat_names[i],
                  (long long)c, tot_ms, avg_ms, mx_ms);
    }
    if (g_prof_enabled) {
        static const ProfStat k_top_active[] = {
            PROF_EXECUTE_LISTS, PROF_CL_RESET,        PROF_CL_USER_DATA,     PROF_CL_PIPELINE,
            PROF_CL_BARRIER,    PROF_CL_INDIRECT,     PROF_CL_DRAW_CALL,     PROF_CL_ROOT_ADDR,
            PROF_CL_OTHER_CMD,  PROF_CL_CLOSE,        PROF_VIEW_CREATE,      PROF_VIEW_COPY,
            PROF_PLACED_RESOURCE, PROF_VEH_WRITE_FAULT, PROF_VEH_ACCESS_FAULT,
        };
        auto is_wait_stat = [](u32 s) -> bool {
            return s == PROF_WORKER_OS_WAIT || s == PROF_WORKER_SLEEP || s == PROF_WAIT_OS_EVENT ||
                   s == PROF_WAIT_FRAME_EVENT || s == PROF_SLEEP_PRESENT || s == PROF_WAIT_GPU_FENCE ||
                   s == PROF_FENCE_WAIT || s == PROF_WAIT_PROGRAM || s == PROF_WAIT_PIPELINE ||
                   s == PROF_QUEUE_HOLD;
        };
        struct ThreadTop {
            DWORD tid;
            char name[32];
            u64 active_us;
            u32 top_stat[6];
            u64 top_us[6];
            u64 top_cnt[6];
            u32 top_n;
        };
        ThreadTop tops[12] = {};
        u32 top_count = 0;
        AcquireSRWLockShared(&g_thread_lock);
        u32 tn = g_thread_count;
        for (u32 i = 0; i < tn; i++) {
            const ThreadActivity& ta = g_threads[i];
            if (!ta.tid)
                continue;
            u64 active_us = 0;
            for (u32 k = 0; k < ARRAY_COUNT(k_top_active); k++)
                active_us += ta.stage_us[k_top_active[k]];
            if (active_us < 10000)
                continue; // < 10 ms cumulative active sludgemu work
            u32 insert_at = top_count;
            if (top_count == ARRAY_COUNT(tops)) {
                if (active_us <= tops[top_count - 1].active_us)
                    continue;
                insert_at = top_count - 1;
            } else {
                top_count++;
            }
            while (insert_at > 0 && active_us > tops[insert_at - 1].active_us) {
                tops[insert_at] = tops[insert_at - 1];
                insert_at--;
            }
            ThreadTop& dst = tops[insert_at];
            memset(&dst, 0, sizeof(dst));
            dst.tid = ta.tid;
            str_copy(dst.name, sizeof(dst.name), ta.name);
            dst.active_us = active_us;
            for (u32 s = 0; s < PROF_STAT_COUNT; s++) {
                if (is_wait_stat(s) || ta.stage_us[s] < 1000)
                    continue;
                u64 us = ta.stage_us[s];
                u32 pos = dst.top_n;
                if (dst.top_n == ARRAY_COUNT(dst.top_stat)) {
                    if (us <= dst.top_us[dst.top_n - 1])
                        continue;
                    pos = dst.top_n - 1;
                } else {
                    dst.top_n++;
                }
                while (pos > 0 && us > dst.top_us[pos - 1]) {
                    dst.top_stat[pos] = dst.top_stat[pos - 1];
                    dst.top_us[pos] = dst.top_us[pos - 1];
                    dst.top_cnt[pos] = dst.top_cnt[pos - 1];
                    pos--;
                }
                dst.top_stat[pos] = s;
                dst.top_us[pos] = us;
                dst.top_cnt[pos] = ta.stage_counts[s];
            }
        }
        ReleaseSRWLockShared(&g_thread_lock);
        for (u32 i = 0; i < top_count; i++) {
            const ThreadTop& tt = tops[i];
            char buf[384];
            int off = snprintf(buf, sizeof(buf), "tid=%5lu (%-14s) active=%8.1fms:", (unsigned long)tt.tid,
                               tt.name[0] ? tt.name : "-", (f64)tt.active_us / 1000.0);
            for (u32 k = 0; k < tt.top_n && off > 0 && off < (int)sizeof(buf) - 1; k++) {
                int w = snprintf(buf + off, sizeof(buf) - (usize)off, " %s=%.1fms(%llu)",
                                 k_stat_names[tt.top_stat[k]], (f64)tt.top_us[k] / 1000.0,
                                 (unsigned long long)tt.top_cnt[k]);
                if (w > 0)
                    off += w < (int)sizeof(buf) - off ? w : (int)sizeof(buf) - off - 1;
            }
            LOG_I("prof", "  thread %s", buf);
        }
    }
    write_trace_json();
    LOG_I("prof", "==== end profiler summary ====");
    ReleaseSRWLockExclusive(&g_dump_lock);
}
