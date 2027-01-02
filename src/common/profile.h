#pragma once

#include <intrin.h>
#include <windows.h>

#include "common/types.h"

// Lightweight QPC profiler, per-thread active scope registry (for hang-detect/crash forensics),
// frame-time percentile tracker, and Chrome Trace / Perfetto JSON exporter.
//
// Zero implicit TLS (no thread_local) and zero non-const function-local statics.

enum ProfStat : u32 {
    PROF_CONTAINER_PARSE,
    PROF_SHADER_CACHE_HIT,
    PROF_SHADER_CACHE_LOOKUP,
    PROF_SHADER_IR_LIFT,
    PROF_SHADER_IR_BUILD,
    PROF_SHADER_IR_OPT,
    PROF_SHADER_DXIL_LOWER,
    PROF_SHADER_HLSL_TRANS,
    PROF_SHADER_DXC_COMPILE,
    PROF_SHADER_QUEUE_WAIT,
    PROF_PSO_COMPUTE_STORE,
    PROF_PSO_COMPUTE_COLD,
    PROF_PSO_GRAPHICS_STORE,
    PROF_PSO_GRAPHICS_COLD,
    PROF_PSO_MESH_STORE,
    PROF_PSO_MESH_COLD,
    PROF_PSO_ADMISSION,
    PROF_PSO_ADMISSION_AHEAD,
    PROF_PSO_ADMISSION_WANTED,
    PROF_PSO_ADMISSION_HELD,
    PROF_PSO_QUEUE_WAIT,
    PROF_PSO_ISOLATED_WALL,
    PROF_PSO_ISOLATED_DRIVER,
    PROF_PSO_DRIVER_BLOB,
    PROF_PSO_DRIVER_ALIAS,
    PROF_PSO_DRIVER_COLD,
    PROF_WAIT_PROGRAM,
    PROF_WAIT_PIPELINE,
    PROF_PIPELINE_HOLD,
    PROF_QUEUE_HOLD,
    PROF_PRESENT,
    PROF_PLACED_RESOURCE,
    PROF_FENCE_WAIT,
    PROF_EXECUTE_LISTS,
    PROF_DESC_MIRROR,
    PROF_PT_SUBMIT,
    PROF_TARGET_TILES,
    PROF_DESC_SYNC_WRITTEN,
    PROF_DESC_TICK,
    PROF_QUEUE_LOCK,
    PROF_BACKLOG_RUN,
    PROF_TEXTURE_UPLOAD,
    PROF_D3D_EXEC,
    PROF_GPU_COLLECT,
    PROF_SUBMIT_LOCK,
    PROF_QUEUE_SYNC,
    PROF_PT_LOCK_WAIT,
    PROF_PT_BEGIN_LIST,
    PROF_PT_RECORD_UNITS,
    PROF_PT_APPLY_MAPS,
    PROF_PT_EXECUTE,
    PROF_PT_ON_TAKEN,
    PROF_UPLOADS_LOCK_WAIT,
    PROF_UPLOADS_PT_SUBMIT,
    PROF_UPLOADS_SYNC_SUBMIT,
    PROF_PT_REC_WORK,
    PROF_PT_REC_DIFF,
    PROF_PT_REC_ALLOC,
    PROF_PT_REC_COPY,
    PROF_TS_POLL_DEV,
    PROF_TS_LOCK_WAIT,
    PROF_TS_UNMAPS,
    PROF_TS_REC_SCAN,
    PROF_TS_SCAN_MAP,
    PROF_TS_SCAN_RES,
    PROF_TS_SCAN_TILES,
    PROF_TS_SCAN_TRANS,
    PROF_TS_SCAN_WATCH,
    PROF_TS_REC_STAGE,
    PROF_TS_REC_ALLOC,
    PROF_TS_REC_COPY,
    PROF_TS_REC_CMD,
    PROF_TS_EXEC_CLOSE,
    PROF_TRACK_LOCK_WAIT,
    PROF_TRACK_SPANS,
    PROF_TRACK_INDEX,
    PROF_TRACK_PROTECT,
    PROF_WAIT_FRAME_EVENT,
    PROF_CL_CLOSE,
    PROF_WAIT_GPU_FENCE,
    PROF_WAIT_OS_EVENT,
    PROF_SLEEP_PRESENT,
    PROF_CL_RESET,
    PROF_CL_DRED_MARKER,
    PROF_CL_USER_DATA,
    PROF_CL_PIPELINE,
    PROF_CL_BARRIER,
    PROF_CL_INDIRECT,
    PROF_CL_DRAW_CALL,
    PROF_CL_ROOT_ADDR,
    PROF_CL_OTHER_CMD,
    PROF_VIEW_CREATE,
    PROF_VIEW_COPY,
    PROF_VIEW_PLACED_TEX,
    PROF_VIEW_BUF_TRANS,
    PROF_VIEW_REC_ACQ,
    PROF_VIEW_REC_COPY,
    PROF_VEH_WRITE_FAULT,
    PROF_VEH_ACCESS_FAULT,
    PROF_WORKER_OS_WAIT,
    PROF_WORKER_SLEEP,
    PROF_DIR_ROUTE,
    PROF_DSTORAGE_DECODE,
    PROF_STAT_COUNT,
};

// Low-overhead, cache-line-padded aggregate counters for opt-in gameplay captures.
// Callers must gate increments on `if (prof_enabled())` and batch per command-list/submission.
enum ProfCounter : u32 {
    PROF_CNT_DRAWS,
    PROF_CNT_DISPATCHES,
    PROF_CNT_BARRIERS,
    PROF_CNT_QUEUE_SUBMITS,
    PROF_CNT_FENCE_WAITS,
    PROF_CNT_EAGER_FLUSHES,
    PROF_CNT_EAGER_MERGES,
    PROF_CNT_EAGER_BYTES,
    PROF_CNT_DIR_MISSES,
    PROF_CNT_DIR_ROUTED,
    PROF_CNT_DSTORAGE_REQS,
    PROF_CNT_DSTORAGE_BYTES,
    PROF_CNT_UPLOAD_BYTES,
    PROF_CNT_READBACK_BYTES,
    PROF_CNT_GPU_QUEUE_US,
    PROF_COUNTER_COUNT,
};

void prof_counter_add(ProfCounter counter, u64 delta);
u64 prof_counter_get(ProfCounter counter);

// Initializes the profiler. Also honors SLUDGE_PROFILE=1 and SLUDGE_PROFILE_PATH=<path>.
// When enabled and `trace_path` is null/empty, defaults to `sludgemu_profile.json` beside the log.
void prof_init(bool enabled, const wchar_t* trace_path);

// Fast check: true when detailed profiling and Chrome Trace recording are enabled.
extern volatile long g_prof_enabled;
inline bool prof_enabled() {
    return g_prof_enabled != 0;
}

u64 prof_now_qpc();
u64 prof_qpc_to_us(u64 ticks);

// Serialized invariant-TSC microtimer for short same-thread scopes (IR build/opt, DXIL lowering, cache
// lookup). Falls back to QPC ticks when invariant TSC is unavailable. Keep QPC for wall-clock deadlines
// and cross-thread timing.
extern volatile long g_prof_tsc_invariant; // 0: uninitialized, 1: invariant, -1: fallback to QPC
bool prof_tsc_invariant();
inline u64 prof_tsc_begin() {
    long inv = g_prof_tsc_invariant;
    if (inv == 0)
        inv = prof_tsc_invariant() ? 1 : -1;
    if (inv < 0)
        return prof_now_qpc();
    _mm_lfence();
    u64 t = __rdtsc();
    _mm_lfence();
    return t;
}
inline u64 prof_tsc_end() {
    long inv = g_prof_tsc_invariant;
    if (inv == 0)
        inv = prof_tsc_invariant() ? 1 : -1;
    if (inv < 0)
        return prof_now_qpc();
    unsigned int aux = 0;
    u64 t = __rdtscp(&aux);
    _mm_lfence();
    return t;
}
u64 prof_tsc_to_us(u64 ticks);

// Wall-clock union timers: track elapsed wall time while one or more threads occupy a region, so
// summaries can distinguish cumulative worker time from wall-clock time.
enum ProfUnion : u32 {
    PROF_UNION_TITLE_BLOCKED,
    PROF_UNION_GPU_HELD,
    PROF_UNION_ANY_STALL,
    PROF_UNION_SHADER_BUSY,
    PROF_UNION_DRIVER_COMPILE,
    PROF_UNION_COUNT,
};
void prof_union_enter(ProfUnion id);
void prof_union_leave(ProfUnion id);
u64 prof_union_total_us(ProfUnion id);

// Records whether the persistent shader cache is enabled (shown in profiler summaries).
void prof_note_shader_cache(bool on);

// Thread name registry (always active for crash/hang-detect dumps).
void prof_set_thread_name(DWORD tid, const char* name);
void prof_set_thread_name_w(DWORD tid, const wchar_t* name);

// Per-thread active scope slot (always active, lock-free on scope enter/exit).
struct ThreadActivity {
    volatile DWORD tid;
    char name[64];
    volatile const char* scope;
    volatile u64 detail_hash;
    volatile u64 start_qpc;
    u64 view_create_ticks;
    u64 view_copy_ticks;
    u64 total_view_create_ticks;
    u64 total_view_copy_ticks;
    u32 view_create_count;
    u32 view_copy_count;
    u64 view_sub_ticks[4];
    u32 view_sub_counts[4];
};

ThreadActivity* prof_current_activity();

// Formats thread name and active scope/key/elapsed ms for `tid`. Returns true if any info exists.
bool prof_thread_activity(DWORD tid, char* out, usize cap);

struct ProfActivityGuard {
    ThreadActivity* slot;
    const char* prev_scope;
    u64 prev_hash;
    u64 prev_start;

    ProfActivityGuard(const char* scope, u64 detail_hash = 0) {
        slot = prof_current_activity();
        if (slot) {
            prev_scope = (const char*)slot->scope;
            prev_hash = slot->detail_hash;
            prev_start = slot->start_qpc;
            slot->start_qpc = prof_now_qpc();
            slot->detail_hash = detail_hash;
            slot->scope = scope;
        } else {
            prev_scope = nullptr;
            prev_hash = 0;
            prev_start = 0;
        }
    }

    ~ProfActivityGuard() {
        if (slot) {
            slot->scope = prev_scope;
            slot->detail_hash = prev_hash;
            slot->start_qpc = prev_start;
        }
    }
};

// Records a stage timing in microseconds (and appends a Chrome Trace event when prof_enabled()).
void prof_record(ProfStat stat, u64 dur_us, u64 key = 0, const char* trace_cat = nullptr,
                 const char* trace_name = nullptr);

// Adds a batch of pre-aggregated counts and total microseconds to a stat without emitting trace events.
void prof_add_batch(ProfStat stat, u64 count, u64 total_us);

// Accumulates a view create/copy QPC sample into the calling thread's ThreadActivity slot, flushing every 256 samples.
void prof_add_view_sample(bool is_copy, u64 ticks);
// Accumulates a view_create sub-stage QPC sample (0=placed_tex, 1=buf_trans, 2=rec_acq, 3=rec_copy,
// 4=rec_hit, 5=rec_miss).
void prof_add_view_sub(u32 sub, u64 ticks);

// Records a completed frame presentation for p50/p95/p99 frame-time telemetry.
void prof_frame_presented();

// Thread ID that most recently called prof_frame_presented() (0 before first present).
DWORD prof_present_tid();

// Lock-free registry of worker thread IDs observed signaling WaitOsEvent on the Present thread.
void prof_mark_present_signaler(DWORD tid);
bool prof_is_present_signaler(DWORD tid);

// Lock-free registry of Win32 HANDLEs armed via ID3D12Fence::SetEventOnCompletion.
void prof_note_fence_event(HANDLE event, u64 value);
bool prof_match_fence_event(HANDLE event, bool consume, u64* value_out);

// Lock-free registry of the most recent thread ID that signaled a Win32 event/semaphore.
void prof_note_event_signal(HANDLE handle, DWORD tid);
DWORD prof_last_event_signaler(HANDLE handle);

// Logs a structured profiling summary and flushes the Chrome Trace JSON file (if enabled).
void prof_dump_summary(const char* reason);
