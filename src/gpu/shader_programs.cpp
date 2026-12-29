#include "gpu/shader_programs.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/memory.h"
#include "generated/shader_translator_hash.h"
#include "gpu/code_store.h"
#include "gpu/pipeline_book.h"
#include "gpu/pipeline_store.h"
#include "gpu/shader_build.h"
#include "gpu/shader_schedule.h"
#include "shader/dxil/dxil_from_ir.h"
#include "shader/rdna.h"
#include "shader/translate_ir.h"

// --- jobs --------------------------------------------------------------------------------------------

// Two queues (gpu/shader_schedule.h): what something asks for now
// (requested) and what was merely created (queued), each in its order; every worker takes requested work
// first.
#define JOB_CAPACITY 65536

// Jobs in order, taken from the front; a job continuing work already taken may go in at the front.
struct JobRing {
    ShaderJob* jobs;
    u32 head, count;
};

static bool ring_push(JobRing* r, const ShaderJob& job, bool front) {
    if (r->count == JOB_CAPACITY)
        return false;
    if (front) {
        r->head = (r->head + JOB_CAPACITY - 1) % JOB_CAPACITY;
        r->jobs[r->head] = job;
    } else {
        r->jobs[(r->head + r->count) % JOB_CAPACITY] = job;
    }
    r->count++;
    return true;
}

static bool ring_pop(JobRing* r, ShaderJob* job) {
    if (!r->count)
        return false;
    *job = r->jobs[r->head];
    r->head = (r->head + 1) % JOB_CAPACITY;
    r->count--;
    return true;
}

// Each worker has its own compiler (DXC compiler objects are not thread safe) and its own IR module and
// DXIL lowering, reused from program to program.
struct Worker {
    IDxcCompiler3* compiler;
    IrModule* ir;
    IrShaderDesc* ir_desc; // the DXIL description of the program in `ir`
    DxilLowering* lowering;
    DxilBytes dxil;           // the container being written
    IDxcValidator* validator; // SLUDGE_DXIL_VALIDATE=1 only
    HANDLE thread;
    DWORD thread_id;
    u32 index;
    // The job running (under `lock`).
    SRWLOCK lock;
    u32 ticket; // counts the jobs started; with the index it names the running job (job_token)
    bool busy;
    bool ir_populated; // own thread only: the IR pools hold a translated program
};

// Requested work: what a draw or dispatch waits for, or a program a waiting thread needs, in the order
// asked. Queued work: programs and pipelines titles created, and jobs behind them, in the order created; a
// job continuing one already taken (a pipeline whose programs are built now, shader_program_then) goes
// first: a pipeline's programs and the pipeline are made in one job.
static JobRing g_requested;
static JobRing g_queued;
static ShaderJobHeap g_compiles; // translated programs waiting for memory to compile in, least HLSL first
static SRWLOCK g_job_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_job_ready = CONDITION_VARIABLE_INIT;
static Worker g_workers[SHADER_MAX_WORKERS];
static ShaderSchedule g_schedule;
static u32 g_worker_count;
static u32 g_active;            // workers running a job (under g_job_lock)
static u64 g_compile_in_flight; // the estimated memory of the compiles running (under g_job_lock)
static volatile LONG64 g_ir_released_bytes; // IR pool capacity released at worker idle transitions
static bool g_ready;

// The title's waits (gpu/shader_schedule.h has the budget) and GPU work held back for pipelines being
// made (shader_hold_begin), counted for the reports. Under g_job_lock.
static ShaderWaitBudget g_wait_budget;
static u32 g_gpu_holds;   // pipelines GPU work is held back for

// Scoped stall tracking for watchdog mitigation: active only while a title wait, GPU queue hold, or
// urgent PSO compile is in flight, bounded by a hard failsafe ceiling so real deadlocks still surface.
#define STALL_TOTAL_FAILSAFE_US       600000000ull // 10 min hard total ceiling
static volatile long g_active_stalls = 0;
static volatile LONG64 g_stall_begin_us = 0;
static volatile LONG64 g_stall_last_progress_us = 0;
static volatile long g_stall_failsafe_logged = 0;

static void stall_counter_inc() {
    if (InterlockedIncrement(&g_active_stalls) == 1) {
        u64 now = shader_wait_now_us();
        InterlockedExchange64(&g_stall_begin_us, (LONG64)now);
        InterlockedExchange64(&g_stall_last_progress_us, (LONG64)now);
        InterlockedExchange(&g_stall_failsafe_logged, 0);
    }
}

static void stall_counter_dec() {
    if (InterlockedDecrement(&g_active_stalls) <= 0) {
        InterlockedExchange64(&g_stall_begin_us, 0);
    }
}

static LARGE_INTEGER g_clock_start, g_clock_frequency;

// Jobs to queue once a program is built (shader_program_then).
struct ProgramThen {
    ProgramThen* next;
    void (*run)(void* context);
    void* context;
};

// What the workers did, for the report when the queue drains.
static struct {
    volatile long cached, built, failed;
    volatile long dxil;      // of the built ones, programs written as DXIL directly
    volatile long fallbacks; // programs the DXIL backend refused, built through HLSL instead
    volatile long interned;  // owned DXIL payloads that joined an earlier identical payload (copy freed)
    volatile long interned_bytes;
    long reported;       // cached + built + failed at the last report (under g_job_lock)
    LARGE_INTEGER start; // when the queue last went from idle to busy (under g_job_lock)
    long compile_waits;  // compiles that waited for memory (under g_job_lock)
    u64 compile_peak;    // the most compile memory estimated at once (under g_job_lock)
} g_stats;

// --- worker priority ---

// Below the title's own threads (its loading and recording): the title's work comes
// first on a busy machine, and the workers have the rest.
static bool set_worker_priority(Worker& w) {
    return SetThreadPriority(w.thread, THREAD_PRIORITY_BELOW_NORMAL) != 0;
}

// Names the job a worker runs.
#define TICKET_BITS 27

static u32 job_token(const Worker& w) {
    return (w.ticket & ((1u << TICKET_BITS) - 1)) << 5 | (w.index + 1);
}

static void begin_job(Worker& w) {
    AcquireSRWLockExclusive(&w.lock);
    w.ticket++;
    w.busy = true;
    ReleaseSRWLockExclusive(&w.lock);
}

static void end_job(Worker& w) {
    AcquireSRWLockExclusive(&w.lock);
    w.busy = false;
    ReleaseSRWLockExclusive(&w.lock);
}

u32 gpu_job_worker() {
    DWORD id = GetCurrentThreadId();
    for (u32 i = 0; i < g_worker_count; i++)
        if (g_workers[i].thread_id == id)
            return job_token(g_workers[i]);
    return 0;
}

// --- queues ---

static bool queues_empty() {
    return !g_requested.count && !g_queued.count && !g_compiles.count;
}

// Under g_job_lock. False if the queue is full. `front`: a job continuing one already taken.
static bool push_job(const ShaderJob& job, bool requested, bool front = false) {
    if (!g_active && queues_empty())
        QueryPerformanceCounter(&g_stats.start);
    return ring_push(requested ? &g_requested : &g_queued, job, front);
}

static bool queue(const ShaderJob& job, bool requested, bool front = false) {
    if (!g_ready)
        return false;
    AcquireSRWLockExclusive(&g_job_lock);
    bool queued = push_job(job, requested, front);
    ReleaseSRWLockExclusive(&g_job_lock);
    if (!queued) {
        LOG_E("gpu", "GPU job queue full; job dropped");
        return false;
    }
    WakeConditionVariable(&g_job_ready);
    return true;
}

bool gpu_job_queue(void (*run)(void* context), void* context) {
    return queue({nullptr, run, context}, true);
}

bool gpu_job_queue_background(void (*run)(void* context), void* context) {
    return queue({nullptr, run, context}, false);
}

// Something needs `p` now: it is requested, unless it is queued there already or being built. Its compile
// starts whatever the memory only while a thread is blocked on it (`blocked`), not for a whole batch of
// requested programs. Under g_job_lock, like the worker's decision to put a translated program aside
// (build_program): one of the two sees the other's change.
static void hurry(ShaderProgram* p) {
    AcquireSRWLockExclusive(&g_job_lock);
    p->urgent = true;
    u32 state = p->state;
    bool queued = false;
    if (!p->urgent_queued && (state == PROGRAM_PENDING || (state == PROGRAM_TRANSLATED && p->blocked)))
        queued = p->urgent_queued = push_job({p, nullptr, nullptr}, true); // else asked again by the wait
    ReleaseSRWLockExclusive(&g_job_lock);
    if (queued)
        WakeConditionVariable(&g_job_ready);
}

// Compiles nothing waits for take only commit the system can spare: they leave room for the title to
// grow, as a compile of one of the largest programs takes a gigabyte and the title stops when the system
// runs out. All if Windows doesn't tell.
#define COMPILE_COMMIT_HEADROOM GiB(2)

static u64 commit_room() {
    MEMORYSTATUSEX m = {sizeof(m)};
    if (!GlobalMemoryStatusEx(&m))
        return ~0ull;
    u64 keep = COMPILE_COMMIT_HEADROOM;
    return m.ullAvailPageFile > keep ? m.ullAvailPageFile - keep : 0;
}

static ShaderQueueState queue_state() {
    ShaderQueueState s;
    ShaderJob cheapest;
    s.requested = g_requested.count;
    s.queued = g_queued.count;
    s.compile_waiting = shader_job_heap_peek(&g_compiles, &cheapest);
    s.compile_cost = s.compile_waiting ? cheapest.program->compile_cost : 0;
    s.compile_in_flight = g_compile_in_flight;
    s.compile_budget = g_schedule.compile_budget;
    s.commit_room = s.compile_waiting ? commit_room() : 0;
    return s;
}

// Programs that waited for memory and were then compiled for a draw stay in g_compiles; they are
// dropped as they come up. Under g_job_lock.
static void drop_taken_compiles() {
    ShaderJob job;
    while (shader_job_heap_peek(&g_compiles, &job) && job.program->state != PROGRAM_TRANSLATED)
        shader_job_heap_pop(&g_compiles, &job);
}

// Reserves the estimated memory of a compile. Under g_job_lock.
static void reserve_compile(u64 cost) {
    g_compile_in_flight += cost;
    if (g_compile_in_flight > g_stats.compile_peak)
        g_stats.compile_peak = g_compile_in_flight;
}

// A worker's next job, PICK_NOTHING to sleep. Under g_job_lock.
static ShaderPick take_job(ShaderJob* job) {
    drop_taken_compiles();
    ShaderPick pick = shader_pick(queue_state());
    switch (pick) {
    case PICK_REQUESTED:
        ring_pop(&g_requested, job);
        // Requested again from here on if it is put aside and a thread blocks on it.
        if (job->program)
            job->program->urgent_queued = false;
        break;
    case PICK_QUEUED:
        ring_pop(&g_queued, job);
        break;
    case PICK_COMPILE:
        shader_job_heap_pop(&g_compiles, job);
        InterlockedExchange((volatile LONG*)&job->program->state, PROGRAM_BUILDING);
        reserve_compile(job->program->compile_cost);
        break;
    case PICK_NOTHING:
        break;
    }
    return pick;
}

static bool is_final(u32 state) {
    return state == PROGRAM_READY || state == PROGRAM_FAILED;
}

// --- waits ---

u64 shader_wait_now_us() {
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    u64 f = (u64)g_clock_frequency.QuadPart;
    if (!f)
        return 0; // before shader_programs_init: no program exists to wait for
    u64 ticks = (u64)(now.QuadPart - g_clock_start.QuadPart);
    // In two parts: ticks times a million would overflow after days.
    return ticks / f * 1000000 + ticks % f * 1000000 / f;
}

void shader_wait_begin(ShaderWait* wait, bool dispatch) {
    wait->start_us = shader_wait_now_us();
    AcquireSRWLockExclusive(&g_job_lock);
    wait->deadline_us = shader_wait_budget_begin(&g_wait_budget, wait->start_us, dispatch);
    stall_counter_inc(); // even a draw promoted immediately is blocked on its dependencies
    ReleaseSRWLockExclusive(&g_job_lock);
}

void shader_wait_end(ShaderWait* wait) {
    AcquireSRWLockExclusive(&g_job_lock);
    if (wait->deadline_us)
        shader_wait_budget_end(&g_wait_budget, shader_wait_now_us());
    stall_counter_dec();
    ReleaseSRWLockExclusive(&g_job_lock);
}

void shader_hold_begin() {
    AcquireSRWLockExclusive(&g_job_lock);
    g_gpu_holds++;
    stall_counter_inc();
    ReleaseSRWLockExclusive(&g_job_lock);
}

void shader_hold_end() {
    AcquireSRWLockExclusive(&g_job_lock);
    if (g_gpu_holds) {
        g_gpu_holds--;
        stall_counter_dec();
    }
    ReleaseSRWLockExclusive(&g_job_lock);
}

void shader_urgent_pso_begin() {
    stall_counter_inc();
}

void shader_urgent_pso_end() {
    stall_counter_dec();
}

void shader_compile_progress() {
    InterlockedExchange64(&g_stall_last_progress_us, (LONG64)shader_wait_now_us());
}

bool shader_translation_stall_active() {
    if (g_active_stalls <= 0)
        return false;
    u64 now = shader_wait_now_us();
    u64 last = (u64)InterlockedCompareExchange64(&g_stall_last_progress_us, 0, 0);
    u64 begin = (u64)InterlockedCompareExchange64(&g_stall_begin_us, 0, 0);
    if ((last && now > last && now - last >= STALL_NO_PROGRESS_FAILSAFE_US) ||
        (begin && now > begin && now - begin >= STALL_TOTAL_FAILSAFE_US)) {
        if (!InterlockedExchange(&g_stall_failsafe_logged, 1))
            LOG_W("gpu",
                  "watchdog mitigation failsafe tripped (%llu s without shader/PSO progress, %llu s total); "
                  "releasing title clocks",
                  (unsigned long long)(last && now > last ? (now - last) / 1000000ull : 0ull),
                  (unsigned long long)(begin && now > begin ? (now - begin) / 1000000ull : 0ull));
        return false;
    }
    return true;
}

u32 shader_wait_ms_left(u64 deadline_us) {
    if (deadline_us == SHADER_WAIT_NO_DEADLINE)
        return INFINITE - 1;
    u64 now = shader_wait_now_us();
    if (!deadline_us || now >= deadline_us)
        return 0;
    u64 ms = (deadline_us - now + 999) / 1000;
    return ms < INFINITE - 1 ? (u32)ms : INFINITE - 1;
}

void shader_program_hurry(ShaderProgram* p) {
    u32 state = p->state;
    if (is_final(state))
        return;
    // Once requested, building or put aside, one put aside waits for memory (or for a blocked thread,
    // which hurries it itself), so asking again takes no lock. Read without it: `urgent` is only ever set,
    // and a stale `urgent_queued` names a job a worker just took, which builds the program or puts it aside.
    if (p->urgent && (p->urgent_queued || state == PROGRAM_BUILDING || state == PROGRAM_TRANSLATED))
        return;
    hurry(p);
}

// The thread blocks on `p` until it is final or `deadline_us` passes; counted in `blocked` meanwhile.
static ShaderWaitResult wait_blocked(ShaderProgram* p, u64 deadline_us) {
    for (;;) {
        u32 state = p->state;
        if (is_final(state))
            return state == PROGRAM_READY ? SHADER_WAIT_READY : SHADER_WAIT_FAILED;
        u32 ms = shader_wait_ms_left(deadline_us);
        if (!ms)
            return SHADER_WAIT_LATE;
        // Builders wake every waiter when they put a program aside and when the state becomes final; the
        // timeout ends the wait at its deadline, and asks again where the requested queue was full.
        if (!WaitOnAddress(&p->state, &state, sizeof(state), ms < 1000 ? ms : 1000) &&
            GetLastError() == ERROR_TIMEOUT)
            hurry(p);
    }
}

static void set_blocked(ShaderProgram* p, bool blocked) {
    AcquireSRWLockExclusive(&g_job_lock);
    if (blocked)
        p->blocked++;
    else
        p->blocked--;
    ReleaseSRWLockExclusive(&g_job_lock);
}

ShaderWaitResult shader_program_wait(ShaderProgram* p, u64 deadline_us) {
    u32 state = p->state;
    if (is_final(state))
        return state == PROGRAM_READY ? SHADER_WAIT_READY : SHADER_WAIT_FAILED;
    if (!shader_wait_ms_left(deadline_us)) {
        shader_program_hurry(p);
        return SHADER_WAIT_LATE;
    }
    // Blocked before hurried: one put aside for memory is then taken over by an urgent job, and one
    // still translating is compiled whatever the memory (build_program reads `blocked` under the lock).
    set_blocked(p, true);
    hurry(p);
    ShaderWaitResult r = wait_blocked(p, deadline_us);
    set_blocked(p, false);
    return r;
}

bool shader_program_then(ShaderProgram* p, void (*run)(void* context), void* context) {
    if (is_final(p->state))
        return false;
    ProgramThen* then = (ProgramThen*)malloc(sizeof(ProgramThen));
    if (!then)
        return false;
    then->run = run;
    then->context = context;
    // Under the lock that finishing takes after the final state is set: either this sees the final
    // state, or finishing sees this job.
    AcquireSRWLockExclusive(&g_job_lock);
    bool final = is_final(p->state);
    if (!final) {
        then->next = p->then;
        p->then = then;
    }
    ReleaseSRWLockExclusive(&g_job_lock);
    if (final)
        free(then);
    return !final;
}

// --- building ----------------------------------------------------------------------------------------

static DxcCreateInstanceProc g_dxc_create;
static bool g_cache_open;         // the disk cache is in use
static bool g_code_store_open;    // programs are kept in the code store (with the disk cache)
static ShaderTarget g_target;     // what the device runs, for the translator
static char g_dump_dir[MAX_PATH]; // SLUDGE_SHADER_DUMP, or empty

// How programs are built (SLUDGE_SHADER_BACKEND=dxil|hlsl). DXIL, the default: the IR front end,
// ir_optimize and the DXIL lowering write the program directly, in a small fraction of a DXC compile's time
// and memory; a program the IR front end doesn't handle yet takes the HLSL path. A vertex, pixel or mesh
// program from either path links with the other stage from either: the IR front end lays out its
// signatures as DXC lays out the HLSL path's. HLSL: everything through DXC.
enum ShaderBackend : u8 {
    BACKEND_DXIL,
    BACKEND_HLSL,
};

static ShaderBackend g_backend;
static DxilHashMode g_dxil_hash; // BYPASS where the runtime takes it, else DXC's retail hash
// DXIL_FLAG_* of optional features the device lacks: a program needing one takes the HLSL path, where
// the same need fails the program as it always did (logged there).
static u64 g_dxil_unsupported;
static DxcCreateInstanceProc g_dxil_create; // dxil.dll, only with SLUDGE_DXIL_VALIDATE=1

static const char* stage_name(ShaderStage stage) {
    switch (stage) {
    case SHADER_VERTEX:
        return "vertex";
    case SHADER_PIXEL:
        return "pixel";
    case SHADER_MESH:
        return "mesh";
    case SHADER_GEOMETRY:
        return "geometry";
    default:
        return "compute";
    }
}

static void dump_file(const ShaderProgram* p, const char* extension, const void* data, usize size) {
    char path[MAX_PATH + 64];
    snprintf(path, sizeof(path), "%s\\%016llx.%s", g_dump_dir, (unsigned long long)p->key, extension);
    FILE* f = fopen(path, "wb");
    if (f) {
        fwrite(data, 1, size, f);
        fclose(f);
    }
}

static void dump_info(const ShaderProgram* p) {
    if (!p->info)
        return;
    usize size = shader_info_bytes(*p->info);
    if (u8* bytes = (u8*)malloc(size)) {
        shader_info_encode(*p->info, bytes);
        dump_file(p, "info", bytes, size);
        free(bytes);
    }
}

// Programs (code, what the translator was told about them, and HLSL with the error for failures) are
// written to SLUDGE_SHADER_DUMP=<directory>; shader_tool retranslate translates them again. Programs
// the DXIL backend builds leave their container (<key>.dxil) instead of HLSL.
static void dump(const ShaderProgram* p, const char* hlsl, const char* reason) {
    if (!g_dump_dir[0])
        return;
    dump_file(p, "bin", p->code, p->code_size);
    dump_info(p);
    char path[MAX_PATH + 64];
    snprintf(path, sizeof(path), "%s\\%016llx.hlsl", g_dump_dir, (unsigned long long)p->key);
    FILE* f = fopen(path, "w");
    if (f) {
        if (reason)
            fprintf(f, "// %s\n", reason);
        if (hlsl)
            fputs(hlsl, f);
        fclose(f);
    }
}

static void dump_dxil(const ShaderProgram* p, const DxilBytes& dxil) {
    if (!g_dump_dir[0])
        return;
    dump_file(p, "bin", p->code, p->code_size);
    dump_info(p);
    dump_file(p, "dxil", dxil.data, dxil.size);
}

// What the translation tells about the pipeline state it was given. The pipeline's wave size (unverified)
// against what the code proves, where both tell; the code wins. Position exports PA_CL_VS_OUT_CNTL places
// nothing on are dropped as the hardware would, but the console compiler never makes such a pair: the
// register value is likely not the one the console runs with, and a clip plane or layer may be lost.
static void check_translation(const ShaderProgram* p, const TranslatedShader& t) {
    if (!p->info)
        return;
    if (p->info->wave_size && t.code_wave_size && t.code_wave_size != p->info->wave_size)
        LOG_W("gpu", "shader %016llx: launched as wave%u, but its code is wave%u", (unsigned long long)p->key,
              p->info->wave_size, t.code_wave_size);
    if (t.dropped_position_exports)
        LOG_W(
            "gpu",
            "shader %016llx: position exports 0x%x dropped: PA_CL_VS_OUT_CNTL 0x%08x places nothing on them",
            (unsigned long long)p->key, t.dropped_position_exports, p->info->vs_out_cntl);
}

// Translates the program to HLSL in `t`; false (logged, and the HLSL released) if it can't be.
static bool translate_program(const ShaderProgram* p, TranslatedShader* t) {
    ProfActivityGuard act("shader_hlsl_trans", p->key);
    u64 t0 = prof_now_qpc();
    bool translated = shader_translate(p->code, p->code_size, *p->info, g_target, t);
    prof_record(PROF_SHADER_HLSL_TRANS, prof_qpc_to_us(prof_now_qpc() - t0), p->key, "shader", "hlsl_trans");
    check_translation(p, *t);
    if (!translated) {
        LOG_W("gpu", "shader %016llx: translation failed: %s", (unsigned long long)p->key, t->error);
        dump(p, t->hlsl.data, t->error);
    } else if (t->uses_int64_atomics && !gpu_int64_image_atomics()) {
        // The pipeline would fail to create (or worse); the adapter's lack was logged at startup.
        LOG_W("gpu", "shader %016llx: needs 64-bit atomics on typed views, which the adapter lacks",
              (unsigned long long)p->key);
        dump(p, t->hlsl.data, "needs 64-bit atomics on typed views");
        translated = false;
    }
    if (!translated)
        t->hlsl.release();
    return translated;
}

// Set once a program is built through HLSL, whose stores don't note eager units (gpu/eager_units.h).
static volatile long g_built_hlsl;

bool shader_programs_built_hlsl() {
    return g_built_hlsl != 0;
}

// Compiles the translation into `out` using `compiler`; false (logged) if it can't be.
static bool compile_program_with(IDxcCompiler3* compiler, const ShaderProgram* p, const TranslatedShader& t,
                                 ShaderBinary* out) {
    ProfActivityGuard act("shader_dxc_compile", p->key);
    InterlockedExchange(&g_built_hlsl, 1);
    u64 t0 = prof_now_qpc();
    DxcBuffer source = {t.hlsl.data, t.hlsl.length, DXC_CP_UTF8};
    const wchar_t* args[SHADER_BUILD_OPTIONS];
    u32 count = shader_build_options(p->stage, g_target, args);
    IDxcResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(compiler->Compile(&source, args, count, nullptr, IID_PPV_ARGS(&result))))
        result->GetStatus(&status);
    prof_record(PROF_SHADER_DXC_COMPILE, prof_qpc_to_us(prof_now_qpc() - t0), p->key, "shader", "dxc_compile");
    IDxcBlob* object = nullptr;
    if (SUCCEEDED(status))
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr);
    bool ok = false;
    if (object && object->GetBufferSize()) {
        ok = shader_build_binary(t, object->GetBufferPointer(), object->GetBufferSize(), out);
        if (ok)
            dump(p, t.hlsl.data, nullptr);
    } else {
        IDxcBlobUtf8* errors = nullptr;
        if (result)
            result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        const char* text = errors && errors->GetStringLength() ? errors->GetStringPointer() : "unknown error";
        LOG_W("gpu", "shader %016llx: compiling the translation failed: %.300s", (unsigned long long)p->key,
              text);
        dump(p, t.hlsl.data, text);
        if (errors)
            errors->Release();
    }
    if (object)
        object->Release();
    if (result)
        result->Release();
    return ok;
}

static bool compile_program(Worker& w, const ShaderProgram* p, const TranslatedShader& t, ShaderBinary* out) {
    return compile_program_with(w.compiler, p, t, out);
}

static SRWLOCK g_code_lock = SRWLOCK_INIT;

// One holder of the program's code and inputs is done with them; the last frees both together.
static void release_code(ShaderProgram* p) {
    if (InterlockedDecrement(&p->code_refs) == 0) {
        AcquireSRWLockExclusive(&g_code_lock);
        ShaderInfo* old = p->info;
        p->info = nullptr;
        p->code = nullptr;
        ReleaseSRWLockExclusive(&g_code_lock);
        shader_binary_free_owner(old);
    }
}

// The code (malloc'ed) and ShaderInfo `p` is translated from, while it has them, else from the code store.
static bool program_inputs(const ShaderProgram* p, u8** code_out, u32* size_out, ShaderInfo* info_out) {
    *code_out = nullptr;
    *size_out = 0;
    u8* code = nullptr;
    AcquireSRWLockShared(&g_code_lock);
    usize stride = ALIGN_UP((usize)p->code_size, 4);
    if (p->code && p->info && (code = (u8*)malloc(stride + shader_info_tail_bytes(*p->info))) != nullptr) {
        memcpy(code, p->code, p->code_size);
        *size_out = p->code_size;
        *info_out = *p->info;
        shader_info_copy_tail(info_out, code + stride);
    }
    ReleaseSRWLockShared(&g_code_lock);
    if (!code && !code_store_get(p->key, &code, size_out, info_out))
        return false;
    *code_out = code;
    return true;
}

bool shader_program_quad_mask_inputs(const ShaderProgram* p, u8** code_out, u32* size_out, ShaderInfo* info_out) {
    if (!program_inputs(p, code_out, size_out, info_out))
        return false;
    info_out->ps_quad_mask = 1;
    return true;
}

ShaderProgram* shader_program_with_quad_mask(ShaderProgram* p) {
    u8* code = nullptr;
    u32 size = 0;
    ShaderInfo info; // filled by the helper on success (both branches write it whole)
    if (!shader_program_quad_mask_inputs(p, &code, &size, &info)) {
        LOG_W("gpu", "program %016llx: its code is gone, so it can't be translated with other inputs",
              (unsigned long long)p->key);
        return nullptr;
    }
    ShaderProgram* other = shader_program_get(code, size, info);
    free(code);
    return other;
}

ShaderProgram* shader_program_views(const ShaderProgram* p, u64 integer_views, u64 bounded_views, u64 generic_views) {
    u8* code;
    u32 size;
    ShaderInfo info;
    if (!program_inputs(p, &code, &size, &info))
        return nullptr;
    info.integer_views = integer_views;
    info.bounded_views = bounded_views;
    info.generic_views = generic_views;
    ShaderProgram* program = shader_program_get(code, size, info);
    free(code);
    return program;
}

ShaderProgram* shader_program_flat(const ShaderProgram* p) {
    u8* code = nullptr;
    u32 size = 0;
    ShaderInfo info; // filled by the helper on success
    if (!program_inputs(p, &code, &size, &info))
        return nullptr;
    ShaderProgram* flat = nullptr;
    if (!info.cs_flat) {
        info.cs_flat = 1;
        flat = shader_program_get(code, size, info);
    }
    free(code);
    return flat;
}

bool shader_program_compile_hlsl(const ShaderProgram* p, ShaderBinary* out) {
    if (!p || !out || !g_ready || !g_dxc_create || g_backend != BACKEND_DXIL)
        return false;
    memset(out, 0, sizeof(*out));
    u8* code = nullptr;
    u32 code_size = 0;
    ShaderInfo info = {};
    if (!program_inputs(p, &code, &code_size, &info))
        return false;
    ShaderProgram tmp = {};
    tmp.stage = p->stage;
    tmp.key = p->key;
    tmp.code = code;
    tmp.code_size = code_size;
    tmp.info = &info;
    TranslatedShader t = {};
    if (!translate_program(&tmp, &t)) {
        free(code);
        return false;
    }
    IDxcCompiler3* compiler = nullptr;
    bool ok = false;
    if (SUCCEEDED(g_dxc_create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))) && compiler) {
        ok = compile_program_with(compiler, &tmp, t, out);
        compiler->Release();
    }
    t.hlsl.release();
    free(code);
    if (ok && g_cache_open)
        shader_cache_store(p->key, p->code_size, *out);
    return ok;
}

// Keeps the program's code in the code store (a background job): later translator builds can then
// translate it before titles create it (gpu/pipeline_warmup.h).
static void store_code(void* context) {
    ShaderProgram* p = (ShaderProgram*)context;
    if (code_store_put(p->key, p->code, p->code_size, *p->info) == CODE_PUT_FAILED)
        LOG_W_ONCE("gpu",
                   "code store: cannot keep program %016llx (error %lu); later translator builds can't make "
                   "its pipelines before the title starts",
                   (unsigned long long)p->key, GetLastError());
    release_code(p);
}

// Notes in the code store that a title created a program kept there (a background job): its entry's
// last write time is refreshed, which keeps it from being pruned.
static void touch_code(void* context) {
    code_store_touch(((ShaderProgram*)context)->key);
}

// What the code store needs for a program a title created: nothing (kept, and used recently), a refresh
// (touch_code), or the program (store_code). Programs of every stage are kept: the pipeline book, which the
// store serves, holds compute pipelines and the graphics pipelines titles drew with, which the warm-up
// rebuilds from the store after a translator change.
enum StoreNeed : u32 {
    STORE_NOTHING,
    STORE_TOUCH,
    STORE_PUT,
};

static StoreNeed store_need(u64 key) {
    if (!g_code_store_open)
        return STORE_NOTHING;
    switch (code_store_known(key)) {
    case CODE_KNOWN:
        return STORE_NOTHING;
    case CODE_KNOWN_STALE:
        return STORE_TOUCH;
    default:
        return STORE_PUT;
    }
}

// Identical DXIL payloads under different program keys are common (the disk pack holds ~28%
// duplicate bytes): share one owned allocation per distinct payload. The first program keeps
// ownership (freed with it at shutdown); joiners point at the same bytes and free their own copy
// here, before the program is published READY below, so no reader can race the free.
// Byte-compare on hash+size hit, so collisions cannot alias distinct payloads.
struct DxilIntern {
    u64 hash;
    u32 size;
    u32 refs; // programs referencing dxil (owner + joiners); freed at zero
    const void* dxil; // payload pointer shown to consumers (may lie inside `owner`)
    void* owner;      // allocation owning `dxil`; freed at refs==0
};
#define DXIL_INTERN_TOMBSTONE ((const void*)(uintptr_t)1)
#define DXIL_INTERN_SIZE 32768
#define DXIL_INTERN_MAX  24576
static DxilIntern g_dxil_intern[DXIL_INTERN_SIZE];
static u32 g_dxil_intern_count;
static SRWLOCK g_dxil_intern_lock = SRWLOCK_INIT;

// True when b.dxil now belongs to the intern table (inserted owner or joined duplicate); false
// when it stays the caller's own heap buffer.
static bool intern_dxil(ShaderBinary& b) {
    if (!b.dxil || b.dxil_size < 16)
        return false;
    u64 hash = 0xcbf29ce484222325ull;
    for (u32 i = 0; i < b.dxil_size; i++) {
        hash ^= ((const u8*)b.dxil)[i];
        hash *= 0x100000001b3ull;
    }
    AcquireSRWLockExclusive(&g_dxil_intern_lock);
    u32 slot = (u32)hash & (DXIL_INTERN_SIZE - 1);
    u32 tombstone = DXIL_INTERN_SIZE;
    for (;;) {
        DxilIntern& e = g_dxil_intern[slot];
        if (!e.dxil) {
            if (g_dxil_intern_count < DXIL_INTERN_MAX) {
                u32 at = tombstone != DXIL_INTERN_SIZE ? tombstone : slot;
                g_dxil_intern[at] = {hash, (u32)b.dxil_size, 1, b.dxil, b.dxil_owner};
                b.dxil_owner = nullptr; // the intern table owns the allocation now
                g_dxil_intern_count++;
                ReleaseSRWLockExclusive(&g_dxil_intern_lock);
                return true;
            }
            break;
        }
        if (e.dxil == DXIL_INTERN_TOMBSTONE) {
            if (tombstone == DXIL_INTERN_SIZE)
                tombstone = slot;
        } else if (e.hash == hash && e.size == b.dxil_size && memcmp(e.dxil, b.dxil, b.dxil_size) == 0) {
            shader_binary_free_owner(b.dxil_owner); // joiner's own allocation; the intern payload stays
            b.dxil_owner = nullptr;
            b.dxil = (void*)e.dxil; // intern-owned payload
            e.refs++;
            InterlockedIncrement(&g_stats.interned);
            InterlockedExchangeAdd(&g_stats.interned_bytes, (long)(b.dxil_size >> 10));
            ReleaseSRWLockExclusive(&g_dxil_intern_lock);
            return true; // joined an existing payload
        }
        slot = (slot + 1) & (DXIL_INTERN_SIZE - 1);
    }
    ReleaseSRWLockExclusive(&g_dxil_intern_lock);
    return false; // table full: sole heap owner
}

static u64 dxil_hash(const void* dxil, usize size) {
    u64 hash = 0xcbf29ce484222325ull;
    const u8* bytes = (const u8*)dxil;
    for (usize i = 0; i < size; i++) {
        hash ^= bytes[i];
        hash *= 0x100000001b3ull;
    }
    return hash;
}

// Drops one reference to an interned payload (or frees a never-interned one). The caller holds the
// owning program's binary_lock.
static bool intern_release(const void* ptr, usize size) {
    u64 hash = dxil_hash(ptr, size);
    AcquireSRWLockExclusive(&g_dxil_intern_lock);
    u32 slot = (u32)hash & (DXIL_INTERN_SIZE - 1);
    while (g_dxil_intern[slot].dxil) {
        DxilIntern& e = g_dxil_intern[slot];
        if (e.dxil != DXIL_INTERN_TOMBSTONE && e.dxil == ptr) {
            bool last = --e.refs == 0;
            if (last) {
                shader_binary_free_owner(
                    e.owner); // the allocation owning the payload, never the payload pointer itself
                e.owner = nullptr;
                e.dxil = DXIL_INTERN_TOMBSTONE;
                g_dxil_intern_count--;
            }
            ReleaseSRWLockExclusive(&g_dxil_intern_lock);
            return last;
        }
        slot = (slot + 1) & (DXIL_INTERN_SIZE - 1);
    }
    ReleaseSRWLockExclusive(&g_dxil_intern_lock);
    return false; // not interned: the caller frees its own dxil_owner (payload ptr may be interior)
}

// Pipeline creations read the DXIL under the lock shared, so creations of one program's variants run
// together; a reload (after a shrink let the DXIL go) takes it exclusive for the moment it takes.
const ShaderBinary* shader_program_binary_lock(ShaderProgram* p) {
    InterlockedExchange64((volatile LONG64*)&p->last_use_ms, (LONG64)GetTickCount64());
    AcquireSRWLockShared(&p->binary_lock);
    if (p->binary.dxil || p->state != PROGRAM_READY)
        return p->binary.dxil ? &p->binary : nullptr;
    ReleaseSRWLockShared(&p->binary_lock);
    AcquireSRWLockExclusive(&p->binary_lock);
    if (!p->binary.dxil && p->stored) {
        ShaderBinary b = {};
        if (shader_cache_load(p->key, p->code_size, &b)) {
            // Dispatch reads the immutable plan without binary_lock. Reload only the DXIL.
            shader_binary_free_owner(b.bindings);
            p->dxil_interned = intern_dxil(b);
            p->binary.dxil_owner = b.dxil_owner;
            p->binary.dxil = b.dxil;
            p->binary.dxil_size = b.dxil_size;
        }
    }
    bool loaded = p->binary.dxil != nullptr;
    ReleaseSRWLockExclusive(&p->binary_lock);
    if (!loaded)
        LOG_E("gpu", "the DXIL of program %016llx is gone from the disk cache; its pipelines aren't made",
              (unsigned long long)p->key);
    // Shared again (the lock is held on return either way). The DXIL stays: the sweep lets go only of
    // programs no creation needed for a while, and this one just was.
    AcquireSRWLockShared(&p->binary_lock);
    return p->binary.dxil ? &p->binary : nullptr;
}

void shader_program_binary_unlock(ShaderProgram* p) {
    ReleaseSRWLockShared(&p->binary_lock);
}

// The program is built (or failed): waiters are woken and the jobs waiting for it queued.
static void finish_program(ShaderProgram* p, bool ready, const ShaderBinary& b) {
    // Once per program and run, built or from the cache: what it draws or computes lacks every hit.
    if (ready && b.empty_acceleration_structure)
        LOG_W("gpu",
              "shader %016llx: %s program traces rays in loops the translator can't lift onto desktop ray "
              "queries; those run against an empty acceleration structure (every ray misses)",
              (unsigned long long)p->key, stage_name(p->stage));
    p->binary = b;
    p->dxil_interned = ready && intern_dxil(p->binary);
    p->stored = ready && shader_cache_has(p->key, p->code_size);
    release_code(p);
    shader_compile_progress();
    InterlockedExchange((volatile LONG*)&p->state, ready ? PROGRAM_READY : PROGRAM_FAILED);
    WakeByAddressAll((void*)&p->state);
    AcquireSRWLockExclusive(&g_job_lock);
    ProgramThen* then = p->then;
    p->then = nullptr;
    ReleaseSRWLockExclusive(&g_job_lock);
    while (then) {
        ProgramThen* next = then->next;
        // At the front of the queued work: it carries on with a job taken in order. A job the full queue
        // can't take runs here: it was promised to run.
        if (!queue({nullptr, then->run, then->context}, false, true))
            then->run(then->context);
        free(then);
        then = next;
    }
}

// A program built (into `b`) or failed: counted, kept in the disk cache, finished.
static void finish_built(ShaderProgram* p, bool ready, const ShaderBinary& b, bool transient_oom = false) {
    InterlockedIncrement(ready ? &g_stats.built : &g_stats.failed);
    if (ready && g_cache_open && !shader_cache_store(p->key, p->code_size, b))
        LOG_W_ONCE("gpu", "shader cache: cannot write to %ls; programs are translated again next run",
                   shader_cache_folder());
    else if (!ready && !transient_oom && g_cache_open && !g_dump_dir[0])
        shader_cache_mark_failed(p->key, p->code_size);
    finish_program(p, ready, b);
}

// Compiles the translation, whose memory is reserved as `cost`, and finishes the program.
static void compile_and_finish(Worker& w, ShaderProgram* p, TranslatedShader& t, u64 cost) {
    ShaderBinary b;
    memset(&b, 0, sizeof(b));
    bool ready = compile_program(w, p, t, &b);
    t.hlsl.release();
    AcquireSRWLockExclusive(&g_job_lock);
    g_compile_in_flight -= cost;
    ReleaseSRWLockExclusive(&g_job_lock);
    finish_built(p, ready, b);
}

// --- the DXIL backend ---

// Why programs fall back to HLSL is logged once per kind of reason: numbers in a reason (sizes, offsets,
// registers) don't make another kind. Reasons past the table are counted but not logged.
#define FALLBACK_KINDS 256

static struct {
    SRWLOCK lock;
    u32 count;
    u64 kinds[FALLBACK_KINDS];
} g_fallback = {SRWLOCK_INIT};

// The reason with free-standing numbers left out ("1234 bytes" and "0x1f" go, "v_mad_u32_u16" stays).
static u64 reason_kind(const char* reason) {
    u64 h = 0xcbf29ce484222325ull;
    char previous = ' ';
    for (const char* c = reason; *c; c++) {
        bool word = (previous >= 'a' && previous <= 'z') || (previous >= 'A' && previous <= 'Z') ||
                    (previous >= '0' && previous <= '9') || previous == '_';
        if (*c >= '0' && *c <= '9' && !word) {
            while ((c[1] >= '0' && c[1] <= '9') || (c[1] >= 'a' && c[1] <= 'z') ||
                   (c[1] >= 'A' && c[1] <= 'Z'))
                c++;
            previous = '0';
            continue;
        }
        h = (h ^ (u8)*c) * 0x100000001b3ull;
        previous = *c;
    }
    return h;
}

// The DXIL backend refused `p` for `reason`: it takes the HLSL path.
static void note_fallback(const ShaderProgram* p, const char* what, const char* reason) {
    InterlockedIncrement(&g_stats.fallbacks);
    u64 kind = reason_kind(reason);
    AcquireSRWLockExclusive(&g_fallback.lock);
    bool seen = false;
    for (u32 i = 0; i < g_fallback.count && !seen; i++)
        seen = g_fallback.kinds[i] == kind;
    bool log = !seen && g_fallback.count < FALLBACK_KINDS;
    if (log)
        g_fallback.kinds[g_fallback.count++] = kind;
    ReleaseSRWLockExclusive(&g_fallback.lock);
    if (log)
        LOG_W("gpu",
              "shader %016llx: %s program takes the HLSL path (%s: %s); not logged again for this reason",
              (unsigned long long)p->key, stage_name(p->stage), what, reason);
}

// A blob over a container we own, for the validator.
struct ContainerBlob : IDxcBlob {
    const DxilBytes* bytes;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
        if (iid == __uuidof(IUnknown) || iid == __uuidof(IDxcBlob)) {
            *out = this;
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return 1; }
    ULONG STDMETHODCALLTYPE Release() override { return 1; }
    LPVOID STDMETHODCALLTYPE GetBufferPointer() override { return bytes->data; }
    SIZE_T STDMETHODCALLTYPE GetBufferSize() override { return bytes->size; }
};

// SLUDGE_DXIL_VALIDATE=1: dxil.dll checks every container the backend writes (as DXC's output is checked
// when it is compiled). False with the validator's first complaint in `error`.
static bool validate_dxil(Worker& w, const DxilBytes& dxil, char* error, u32 error_size) {
    ContainerBlob blob;
    blob.bytes = &dxil;
    IDxcOperationResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(w.validator->Validate(&blob, DxcValidatorFlags_Default, &result)) && result)
        result->GetStatus(&status);
    if (FAILED(status)) {
        IDxcBlobEncoding* errors = nullptr;
        if (result)
            result->GetErrorBuffer(&errors);
        const char* text = errors ? (const char*)errors->GetBufferPointer() : nullptr;
        u32 length = errors ? (u32)errors->GetBufferSize() : 0;
        // The first line; the rest repeats it for every instruction concerned.
        u32 n = 0;
        while (n < length && text[n] && text[n] != '\n' && n + 1 < error_size)
            n++;
        snprintf(error, error_size, "%.*s", (int)n, text ? text : "");
        if (!n)
            snprintf(error, error_size, "invalid (no message)");
        if (errors)
            errors->Release();
    }
    if (result)
        result->Release();
    return SUCCEEDED(status);
}

enum DxilBuild : u32 {
    DXIL_BUILT,
    DXIL_REFUSED, // the HLSL path builds it
    DXIL_OUT_OF_MEMORY,
};

// Builds program `p` through the IR front end and the DXIL lowering into `out`, with its
// translation in `t`. Programs the front end doesn't handle yet, and the few the lowering or the device
// can't take, are refused (logged once per reason).
static DxilBuild build_dxil(Worker& w, const ShaderProgram* p, TranslatedShader* t, ShaderBinary* out) {
    {
        ProfActivityGuard act("shader_ir_lift", p->key);
        u64 t0 = prof_now_qpc();
        bool ok = shader_translate_ir(p->code, p->code_size, *p->info, g_target, w.ir, w.ir_desc, t);
        prof_record(PROF_SHADER_IR_LIFT, prof_qpc_to_us(prof_now_qpc() - t0), p->key, "shader", "ir_lift");
        w.ir_populated = true;
        if (!ok) {
            note_fallback(p, "IR front end", t->error);
            return DXIL_REFUSED;
        }
    }
    check_translation(p, *t);
    char error[256];
    w.dxil.clear();
    {
        ProfActivityGuard act("shader_dxil_lower", p->key);
        u64 t0 = prof_now_qpc();
        bool ok = dxil_from_ir(w.lowering, w.ir, w.ir_desc->desc, g_dxil_hash, &w.dxil, error, sizeof(error));
        prof_record(PROF_SHADER_DXIL_LOWER, prof_qpc_to_us(prof_now_qpc() - t0), p->key, "shader", "dxil_lower");
        if (!ok) {
            note_fallback(p, "DXIL lowering", error);
            return DXIL_REFUSED;
        }
    }
    u64 lacking =
        (w.ir_desc->desc.flags | dxil_lowering_stats(w.lowering).implied_flags) & g_dxil_unsupported;
    if (lacking) {
        snprintf(error, sizeof(error), "needs features the adapter lacks (DXIL shader flags 0x%llx)",
                 (unsigned long long)lacking);
        note_fallback(p, "device", error);
        return DXIL_REFUSED;
    }
    if (w.validator && !validate_dxil(w, w.dxil, error, sizeof(error))) {
        LOG_W("gpu", "shader %016llx: the DXIL backend's program does not validate: %s",
              (unsigned long long)p->key, error);
        dump_dxil(p, w.dxil);
        note_fallback(p, "validation", error);
        return DXIL_REFUSED;
    }
    if (!shader_build_binary(*t, w.dxil.data, w.dxil.size, out)) {
        LOG_W("gpu", "shader %016llx: out of memory for its DXIL", (unsigned long long)p->key);
        return DXIL_OUT_OF_MEMORY;
    }
    dump_dxil(p, w.dxil);
    return DXIL_BUILT;
}

// The worker has the program from here on.
static void start_program(Worker& w, ShaderProgram* p) {
    InterlockedExchange(&p->worker, (long)job_token(w));
    WakeByAddressAll((void*)&p->state);
}

// A translated program that waited for memory, now compiled (taken by take_job, its memory reserved).
static void compile_translated(Worker& w, ShaderProgram* p) {
    start_program(w, p);
    TranslatedShader* t = p->translation;
    p->translation = nullptr;
    compile_and_finish(w, p, *t, p->compile_cost);
    free(t);
}

// A program from a lane: loaded from the disk cache, or translated and compiled. A background compile
// that doesn't fit the memory budget is put aside translated (the HLSL is a fraction of the compile's
// memory), and the worker goes on with other work.
static void build_program(Worker& w, ShaderProgram* p, bool urgent) {
    // Urgent jobs take over programs put aside: compiled now when a thread is blocked on them (whatever
    // the memory) or when they fit, else left aside until they do.
    if (urgent && p->state == PROGRAM_TRANSLATED) {
        u64 room = commit_room();
        AcquireSRWLockExclusive(&g_job_lock);
        bool taken = p->state == PROGRAM_TRANSLATED &&
                     shader_compile_admitted(g_compile_in_flight, p->compile_cost, g_schedule.compile_budget,
                                             room, p->blocked != 0);
        if (taken) {
            InterlockedExchange((volatile LONG*)&p->state, PROGRAM_BUILDING);
            reserve_compile(p->compile_cost);
        }
        ReleaseSRWLockExclusive(&g_job_lock);
        if (taken)
            compile_translated(w, p);
        return;
    }
    // Programs can be queued in both lanes; the first worker to get one builds it.
    if (InterlockedCompareExchange((volatile LONG*)&p->state, PROGRAM_BUILDING, PROGRAM_PENDING) !=
        PROGRAM_PENDING)
        return;
    start_program(w, p);
    ShaderBinary b;
    memset(&b, 0, sizeof(b));
    // Dumps are made by building, so they bypass the cache (and refresh it).
    u64 cache_t0 = prof_now_qpc();
    if (!g_dump_dir[0] && shader_cache_load(p->key, p->code_size, &b)) {
        prof_record(PROF_SHADER_CACHE_HIT, prof_qpc_to_us(prof_now_qpc() - cache_t0), p->key, "shader", "cache_hit");
        InterlockedIncrement(&g_stats.cached);
        finish_program(p, true, b);
        return;
    }
    if (!g_dump_dir[0] && g_cache_open && shader_cache_is_failed(p->key, p->code_size)) {
        InterlockedIncrement(&g_stats.failed);
        finish_program(p, false, b);
        return;
    }
    TranslatedShader t = {};
    // DXIL builds take a fraction of a compile's time and memory: nothing to put aside for memory.
    if (g_backend == BACKEND_DXIL) {
        DxilBuild r = build_dxil(w, p, &t, &b);
        if (r != DXIL_REFUSED) {
            if (r == DXIL_BUILT)
                InterlockedIncrement(&g_stats.dxil);
            finish_built(p, r == DXIL_BUILT, b, r == DXIL_OUT_OF_MEMORY);
            return;
        }
    }
    if (!translate_program(p, &t)) {
        if (g_cache_open && !g_dump_dir[0])
            shader_cache_mark_failed(p->key, p->code_size);
        InterlockedIncrement(&g_stats.failed);
        finish_program(p, false, b);
        return;
    }
    u64 cost = shader_compile_cost(t.hlsl.length);
    u64 room = commit_room();
    TranslatedShader* aside = nullptr;
    AcquireSRWLockExclusive(&g_job_lock);
    bool admitted =
        shader_compile_admitted(g_compile_in_flight, cost, g_schedule.compile_budget, room, p->blocked != 0);
    bool short_of_commit = !admitted && g_compile_in_flight + cost > room;
    if (!admitted) {
        aside = (TranslatedShader*)malloc(sizeof(TranslatedShader));
        // Out of memory or the heap full (more programs than it holds can't be): compiled now.
        if (!aside || !shader_job_heap_push(&g_compiles, {p, nullptr, nullptr}, t.hlsl.length)) {
            free(aside);
            aside = nullptr;
            admitted = true;
        }
    }
    if (admitted) {
        reserve_compile(cost);
    } else {
        *aside = t; // the HLSL goes with it
        p->translation = aside;
        p->compile_cost = cost;
        InterlockedExchange(&p->worker, 0);
        InterlockedExchange((volatile LONG*)&p->state, PROGRAM_TRANSLATED);
        g_stats.compile_waits++;
    }
    ReleaseSRWLockExclusive(&g_job_lock);
    if (admitted) {
        compile_and_finish(w, p, t, cost);
    } else {
        if (short_of_commit)
            LOG_W_ONCE("gpu",
                       "shader compiles no thread is blocked on wait: the system has little commit left "
                       "(%llu MiB to spare)",
                       (unsigned long long)(room >> 20));
        WakeByAddressAll((void*)&p->state);
    }
}

// One heartbeat for idle DXIL release: the shrink throttle, the idle worker's wake cadence and
// the idle age a payload must reach (twice the interval) all derive from it.
#define DXIL_SHRINK_INTERVAL_MS 5000
#define DXIL_IDLE_MS            (2 * DXIL_SHRINK_INTERVAL_MS)

static volatile LONG64 g_last_dxil_shrink_ms = 0;

// The shrink sweep (shader_programs_shrink_dxil's body): true when it let payloads go (and compacted).
static bool shrink_dxil();

// Bounded retained DXIL: at most every DXIL_SHRINK_INTERVAL_MS, let go of stored payloads idle
// for DXIL_IDLE_MS (variant creation reloads them from the disk cache under binary_lock). True when
// the sweep ran and freed payloads, so the DXIL heap was already compacted by it.
static bool maybe_shrink_dxil() {
    // Prev snapshot first, then the clock, then one claim: a sample taken before a concurrent
    // claim would read as a huge unsigned elapsed time and regress the timestamp. The signed
    // difference keeps a stale sample on the not-due side, and a lost claim leaves the sweep to
    // its winner (whose newer timestamp later calls measure from).
    LONG64 prev = g_last_dxil_shrink_ms;
    u64 now_ms = GetTickCount64();
    if (!now_ms)
        now_ms = 1; // keep 0 reserved for "never shrunk yet"
    if (shader_dxil_shrink_wait_ms((u64)prev, now_ms, DXIL_SHRINK_INTERVAL_MS) != 0)
        return false;
    if (InterlockedCompareExchange64(&g_last_dxil_shrink_ms, (LONG64)now_ms, prev) != prev)
        return false;
    pipeline_store_trim_live();
    return shrink_dxil();
}

// Logs what the workers did since the last report, once the queue drains after enough programs (a
// report per pipeline titles create mid-game would only be noise).
static void report_drained(const LARGE_INTEGER& start) {
    long cached = g_stats.cached, built = g_stats.built, failed = g_stats.failed;
    long total = cached + built + failed;
    AcquireSRWLockExclusive(&g_job_lock);
    long since = total - g_stats.reported;
    bool report = since >= 64;
    if (report)
        g_stats.reported = total;
    long compile_waits = g_stats.compile_waits;
    u64 compile_peak = g_stats.compile_peak;
    ReleaseSRWLockExclusive(&g_job_lock);
    if (!report) {
        maybe_shrink_dxil();
        return;
    }
    u64 ir_released = (u64)InterlockedExchange64(&g_ir_released_bytes, 0);
    LARGE_INTEGER now, frequency;
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&frequency);
    LOG_I("gpu",
          "shader queue drained (busy %.1f s): %ld programs since the last report; in all %ld from the disk "
          "cache, %ld translated (%ld written as DXIL directly, %ld through HLSL after the DXIL path refused "
          "them), %ld failed; %ld compiles waited for memory, at most %llu MiB of compiles estimated at "
          "once; %ld DXIL payloads shared (%ld KiB not duplicated); %llu MiB of IR pools released at idle",
          (f64)(now.QuadPart - start.QuadPart) / (f64)frequency.QuadPart, since, cached, built, g_stats.dxil,
          g_stats.fallbacks, failed, compile_waits, (unsigned long long)(compile_peak >> 20),
          g_stats.interned, g_stats.interned_bytes, (unsigned long long)(ir_released >> 20));
    // Compact once per reporting drain, even when no shrink was due; a shrink that freed payloads
    // already compacted in the sweep, so it isn't done twice.
    if (!maybe_shrink_dxil())
        shader_binary_heap_compact();
}

static DWORD WINAPI worker_main(void* param) {
    THREAD_POWER_THROTTLING_STATE throttle = {THREAD_POWER_THROTTLING_CURRENT_VERSION,
                                              THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &throttle, sizeof(throttle));
    Worker& w = *(Worker*)param;
    for (;;) {
        ShaderJob job;
        AcquireSRWLockExclusive(&g_job_lock);
        ShaderPick pick;
        // Compiles waiting for memory are looked at again now and then: commit other processes and
        // the title give back wakes no one.
        while ((pick = take_job(&job)) == PICK_NOTHING) {
            if (w.ir_populated) {
                // This worker is about to sleep (or keep waiting out a compiles backlog). Let go of
                // its IR pools, used only by this thread inside jobs. Unlocked before the release,
                // then the pick is rechecked under the lock, so a job queued meanwhile is taken
                // here instead of slept through; the flag clears, so a later empty wake cannot
                // release again.
                ReleaseSRWLockExclusive(&g_job_lock);
                u64 released = ir_release_pools(w.ir);
                w.ir_populated = false;
                if (released)
                    InterlockedAdd64(&g_ir_released_bytes, (LONG64)released);
                AcquireSRWLockExclusive(&g_job_lock);
                continue;
            }
            DWORD wait_ms = g_compiles.count ? 500 : INFINITE;
            if (w.index == 0) {
                u64 now_ms = GetTickCount64();
                if (!now_ms)
                    now_ms = 1;
                u32 rem_ms =
                    shader_dxil_shrink_wait_ms((u64)g_last_dxil_shrink_ms, now_ms, DXIL_SHRINK_INTERVAL_MS);
                if (rem_ms == 0) {
                    ReleaseSRWLockExclusive(&g_job_lock);
                    maybe_shrink_dxil();
                    AcquireSRWLockExclusive(&g_job_lock);
                    continue;
                }
                if (rem_ms < wait_ms)
                    wait_ms = rem_ms;
            }
            SleepConditionVariableSRW(&g_job_ready, &g_job_lock, wait_ms, 0);
        }
        g_active++;
        // Queuing wakes one thread, and the end of a job brings back only the thread that ran it: one
        // that finds more work than its own wakes the next.
        bool more = shader_pick(queue_state()) != PICK_NOTHING;
        ReleaseSRWLockExclusive(&g_job_lock);
        if (more)
            WakeConditionVariable(&g_job_ready);

        begin_job(w);
        if (pick == PICK_COMPILE)
            compile_translated(w, job.program);
        else if (job.program)
            build_program(w, job.program, pick == PICK_REQUESTED);
        else
            job.run(job.context);
        end_job(w);

        AcquireSRWLockExclusive(&g_job_lock);
        g_active--;
        drop_taken_compiles();
        bool drained = !g_active && queues_empty();
        LARGE_INTEGER start = g_stats.start;
        ReleaseSRWLockExclusive(&g_job_lock);
        if (drained)
            report_drained(start);
    }
}

// --- rectangle lists ---------------------------------------------------------------------------------

// Console rectangle lists give three corners per rectangle. The corner between the other two is the
// one facing the longest edge (the diagonal), whatever the order; the fourth corner, and its
// attributes, are the other two minus it. Drawn as a strip: the corner, its neighbours, the fourth.
#define RECT_GS_MAX 64

static struct {
    SRWLOCK lock;
    IDxcCompiler3* compiler;
    u32 count;
    struct {
        u32 param_mask;
        D3D12_SHADER_BYTECODE code;
    } entries[RECT_GS_MAX];
} g_rect = {SRWLOCK_INIT};

static bool compile_rect_gs(u32 param_mask, D3D12_SHADER_BYTECODE* out) {
    char hlsl[4096];
    usize n = (usize)snprintf(hlsl, sizeof(hlsl), "struct V {\n    float4 position : SV_Position;\n");
    for (u32 i = 0; i < 32; i++)
        if (param_mask & (1u << i))
            n += (usize)snprintf(hlsl + n, sizeof(hlsl) - n, "    float4 p%u : P%u;\n", i, i);
    n += (usize)snprintf(hlsl + n, sizeof(hlsl) - n,
                         "};\n[maxvertexcount(4)]\n"
                         "void main(triangle V v[3], inout TriangleStream<V> stream) {\n"
                         "    float2 a = v[0].position.xy / v[0].position.w;\n"
                         "    float2 b = v[1].position.xy / v[1].position.w;\n"
                         "    float2 c = v[2].position.xy / v[2].position.w;\n"
                         "    float da = dot(b - c, b - c), db = dot(a - c, a - c), dc = dot(a - b, a - b);\n"
                         "    uint k = da >= db && da >= dc ? 0 : (db >= dc ? 1 : 2);\n"
                         "    V corner = v[k], p = v[(k + 1) %% 3], q = v[(k + 2) %% 3], r;\n"
                         "    r.position = p.position + q.position - corner.position;\n");
    for (u32 i = 0; i < 32; i++)
        if (param_mask & (1u << i))
            n += (usize)snprintf(hlsl + n, sizeof(hlsl) - n, "    r.p%u = p.p%u + q.p%u - corner.p%u;\n", i,
                                 i, i, i);
    n += (usize)snprintf(hlsl + n, sizeof(hlsl) - n,
                         "    stream.Append(corner);\n    stream.Append(p);\n    stream.Append(q);\n"
                         "    stream.Append(r);\n}\n");
    if (n >= sizeof(hlsl))
        return false;
    if (!g_rect.compiler && FAILED(g_dxc_create(CLSID_DxcCompiler, IID_PPV_ARGS(&g_rect.compiler))))
        return false;
    DxcBuffer source = {hlsl, n, DXC_CP_UTF8};
    const wchar_t* args[] = {L"-E", L"main", L"-T", L"gs_6_6", L"-O3", L"-Qstrip_debug", L"-Qstrip_reflect"};
    IDxcResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(g_rect.compiler->Compile(&source, args, ARRAY_COUNT(args), nullptr, IID_PPV_ARGS(&result))))
        result->GetStatus(&status);
    IDxcBlob* object = nullptr;
    if (SUCCEEDED(status))
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr);
    bool ok = false;
    if (object && object->GetBufferSize()) {
        void* code = malloc(object->GetBufferSize());
        if (code) {
            memcpy(code, object->GetBufferPointer(), object->GetBufferSize());
            *out = {code, object->GetBufferSize()};
            ok = true;
        }
    }
    if (object)
        object->Release();
    if (result)
        result->Release();
    return ok;
}

const D3D12_SHADER_BYTECODE* shader_rect_list_gs(u32 param_mask) {
    if (!g_ready)
        return nullptr;
    AcquireSRWLockExclusive(&g_rect.lock);
    const D3D12_SHADER_BYTECODE* found = nullptr;
    for (u32 i = 0; i < g_rect.count && !found; i++)
        if (g_rect.entries[i].param_mask == param_mask)
            found = &g_rect.entries[i].code;
    if (!found && g_rect.count < RECT_GS_MAX) {
        D3D12_SHADER_BYTECODE code;
        if (compile_rect_gs(param_mask, &code)) {
            g_rect.entries[g_rect.count] = {param_mask, code};
            found = &g_rect.entries[g_rect.count++].code;
        } else {
            LOG_E("gpu", "cannot compile the rectangle list geometry shader for parameters 0x%x", param_mask);
        }
    }
    ReleaseSRWLockExclusive(&g_rect.lock);
    return found;
}

// --- the program table -------------------------------------------------------------------------------

#define PROGRAM_TABLE_SIZE 65536 // power of two

static ShaderProgram** g_programs;
static SRWLOCK g_program_lock = SRWLOCK_INIT;
static u32 g_program_count;

static u64 hash_bytes(const void* data, usize size, u64 h) {
    const u8* p = (const u8*)data;
    for (usize i = 0; i < size; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

// The cache generation: everything besides a program's code and inputs (its key) that decides what
// its translation comes out as. The translator's sources (hashed at build time, the IR front end and the
// DXIL writer included), what the device runs, the backend and how it writes containers, and the
// compiler's version (programs the DXIL backend refuses are compiled).
static u64 cache_generation(IDxcCompiler3* compiler) {
    u64 h = hash_bytes("sludgemu shader cache", 21, 0xcbf29ce484222325ull);
    u64 translator = SHADER_TRANSLATOR_HASH;
    h = hash_bytes(&translator, sizeof(translator), h);
    h = hash_bytes(&g_target, sizeof(g_target), h);
    bool int64_atomics = gpu_int64_image_atomics();
    h = hash_bytes(&int64_atomics, sizeof(int64_atomics), h);
    u8 backend[3] = {g_backend, g_dxil_hash, g_dxil_create != nullptr};
    h = hash_bytes(backend, sizeof(backend), h);
    h = hash_bytes(&g_dxil_unsupported, sizeof(g_dxil_unsupported), h);
    IDxcVersionInfo2* version = nullptr;
    if (SUCCEEDED(compiler->QueryInterface(IID_PPV_ARGS(&version)))) {
        UINT32 numbers[3] = {};
        char* commit = nullptr;
        version->GetVersion(&numbers[0], &numbers[1]);
        if (SUCCEEDED(version->GetCommitInfo(&numbers[2], &commit)) && commit) {
            h = hash_bytes(commit, strlen(commit), h);
            CoTaskMemFree(commit);
        }
        h = hash_bytes(numbers, sizeof(numbers), h);
        version->Release();
    } else {
        LOG_W("gpu",
              "the shader compiler doesn't tell its version; the shader cache can't tell its builds apart");
    }
    return h;
}

// Programs titles stopped creating a month (of use) ago are taken for gone (another version of the title).
#define CODE_STORE_MAX_AGE_DAYS 30

static void prune_cache(void*) {
    // A generation per translator build: keep the few most recently used (switching between builds
    // stays quick), none older than two weeks.
    u32 removed = shader_cache_prune(14, 4);
    if (removed)
        LOG_I("gpu", "shader cache: removed %u older generations", removed);
    u32 programs = code_store_prune(CODE_STORE_MAX_AGE_DAYS);
    if (programs)
        LOG_I("gpu", "code store: removed %u programs unused for %u days of use", programs,
              CODE_STORE_MAX_AGE_DAYS);
}

static void open_cache(const wchar_t* root, IDxcCompiler3* compiler) {
    char setting[8];
    if (GetEnvironmentVariableA("SLUDGE_SHADER_CACHE", setting, sizeof(setting)) && setting[0] == '0') {
        LOG_I("gpu", "shader cache: off (SLUDGE_SHADER_CACHE=0)");
        return;
    }
    if (!root)
        return;
    u64 generation = cache_generation(compiler);
    if (!shader_cache_open(root, generation)) {
        LOG_W("gpu", "shader cache: cannot use %ls; programs are translated on every run", root);
        return;
    }
    g_cache_open = true;
    LOG_I("gpu", "shader cache: %ls", shader_cache_folder());
    // Programs' code outlives generations (gpu/code_store.h), beside them.
    g_code_store_open = code_store_open(shader_cache_root(), CODE_STORE_MAX_AGE_DAYS);
    if (!g_code_store_open)
        LOG_W("gpu",
              "code store: cannot use %lscode; later translator builds translate programs only once "
              "titles create them",
              shader_cache_root());
    // The pipeline book refers to programs of this generation: it lives and goes with them, and a new
    // generation's starts from the last ones', keeping the entries whose program the code store has (the
    // warm-up can make no other before the title starts; the store's aging retires the rest).
    pipeline_book_open(shader_cache_root(), shader_cache_folder(), generation,
                       g_code_store_open ? code_store_has : nullptr);
    gpu_job_queue_background(prune_cache, nullptr);
}

// Cores rather than logical processors (gpu/shader_schedule.cpp); 0 if Windows doesn't tell.
static u32 count_logical_processors() {
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return n ? (u32)n : 4;
}

// The backend for programs, and for the DXIL one what the device takes: how containers are hashed and
// which optional shader features programs may use.
static void choose_backend(ID3D12Device* device) {
    // GetEnvironmentVariableA leaves the buffer untouched when the variable is unset or too long.
    char setting[16];
    DWORD n = GetEnvironmentVariableA("SLUDGE_SHADER_BACKEND", setting, sizeof(setting));
    bool set = n > 0;
    bool known = set && n < sizeof(setting) && (!_stricmp(setting, "dxil") || !_stricmp(setting, "hlsl"));
    if (set && !known)
        LOG_W("gpu", "SLUDGE_SHADER_BACKEND: unknown value (dxil or hlsl); programs use DXIL");
    g_backend = known && !_stricmp(setting, "hlsl") ? BACKEND_HLSL : BACKEND_DXIL;
    if (g_backend == BACKEND_HLSL) {
        LOG_I("gpu", "shader backend: HLSL for every program (SLUDGE_SHADER_BACKEND=hlsl)");
        return;
    }
    D3D12_FEATURE_DATA_BYTECODE_BYPASS_HASH_SUPPORTED bypass = {};
    bool bypass_ok = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_BYTECODE_BYPASS_HASH_SUPPORTED,
                                                           &bypass, sizeof(bypass))) &&
                     bypass.Supported;
    g_dxil_hash = bypass_ok ? DXIL_HASH_BYPASS : DXIL_HASH_RETAIL;
    D3D12_FEATURE_DATA_D3D12_OPTIONS o0 = {};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1 = {};
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 o3 = {};
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4 = {};
    D3D12_FEATURE_DATA_D3D12_OPTIONS9 o9 = {};
    D3D12_FEATURE_DATA_D3D12_OPTIONS11 o11 = {};
    // A query that fails leaves its features unsupported.
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o0, sizeof(o0));
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof(o1));
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &o3, sizeof(o3));
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof(o4));
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &o9, sizeof(o9));
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS11, &o11, sizeof(o11));
    // Programs declare shader model 6.6: features of later models are never theirs to use.
    u64 unsupported = DXIL_FLAG_ADVANCED_TEXTURE_OPS | DXIL_FLAG_WRITEABLE_MSAA |
                      DXIL_FLAG_SAMPLECMP_GRADIENT_BIAS | DXIL_FLAG_EXTENDED_COMMAND_INFO;
    if (!o0.DoublePrecisionFloatShaderOps)
        unsupported |= DXIL_FLAG_DOUBLES | DXIL_FLAG_DOUBLE_EXTENSIONS;
    if (!o0.TypedUAVLoadAdditionalFormats)
        unsupported |= DXIL_FLAG_TYPED_UAV_LOAD_FORMATS;
    // Sampling with a LOD clamp needs tier 2 tiled resources.
    if (o0.TiledResourcesTier < D3D12_TILED_RESOURCES_TIER_2)
        unsupported |= DXIL_FLAG_TILED_RESOURCES;
    if (!o3.BarycentricsSupported)
        unsupported |= DXIL_FLAG_BARYCENTRICS;
    if (!o1.WaveOps)
        unsupported |= DXIL_FLAG_WAVE_OPS;
    if (!o1.Int64ShaderOps)
        unsupported |= DXIL_FLAG_INT64;
    if (!o4.Native16BitShaderOpsSupported)
        unsupported |= DXIL_FLAG_NATIVE_LOW_PRECISION;
    if (!o9.AtomicInt64OnTypedResourceSupported)
        unsupported |= DXIL_FLAG_ATOMIC64_TYPED;
    if (!o9.DerivativesInMeshAndAmplificationShadersSupported)
        unsupported |= DXIL_FLAG_DERIVATIVES_IN_MESH;
    if (!o9.AtomicInt64OnGroupSharedSupported)
        unsupported |= DXIL_FLAG_ATOMIC64_GROUPSHARED;
    if (!o11.AtomicInt64OnDescriptorHeapResourceSupported)
        unsupported |= DXIL_FLAG_ATOMIC64_HEAP;
    g_dxil_unsupported = unsupported;
    char validate[8];
    DWORD v = GetEnvironmentVariableA("SLUDGE_DXIL_VALIDATE", validate, sizeof(validate));
    if (v && v < sizeof(validate) && validate[0] == '1') {
        HMODULE dxil = LoadLibraryW(L"dxil.dll");
        g_dxil_create = dxil ? (DxcCreateInstanceProc)GetProcAddress(dxil, "DxcCreateInstance") : nullptr;
        if (!g_dxil_create)
            LOG_W("gpu", "SLUDGE_DXIL_VALIDATE=1, but dxil.dll is missing: programs are not validated");
    }
    LOG_I("gpu", "shader backend: DXIL for every program (HLSL where it can't yet); %s container hash%s",
          bypass_ok ? "bypass" : "retail", g_dxil_create ? "; every program validated by dxil.dll" : "");
}

static u64 release_dxil(ShaderProgram* p, bool* had_dxil, bool idle_only, u64 now_ms) {
    if (had_dxil)
        *had_dxil = false;
    // A program a pipeline creation holds is busy: it keeps its DXIL (the sweep must not wait, holding
    // the program table, for a driver compile).
    if (!TryAcquireSRWLockExclusive(&p->binary_lock))
        return 0;
    if (idle_only) {
        // The idle verdict and the release are one moment under binary_lock: a last_use stamped
        // after `now_ms` reads as just used (signed difference), never as eons idle. A stamp
        // landing after this check blocks on the shared lock, then reloads from the disk cache:
        // wasted work at most, never a lost payload.
        LONG64 last_use_ms = p->last_use_ms;
        if (last_use_ms && (LONG64)(now_ms - (u64)last_use_ms) < DXIL_IDLE_MS) {
            ReleaseSRWLockExclusive(&p->binary_lock);
            return 0;
        }
    }
    ShaderBinary& b = p->binary;
    u64 freed = 0;
    if (b.dxil) {
        if (had_dxil)
            *had_dxil = true;
        if (p->dxil_interned) {
            if (intern_release(b.dxil, b.dxil_size))
                freed = b.dxil_size;
        } else {
            shader_binary_free_owner(b.dxil_owner);
            freed = b.dxil_size;
        }
        b.dxil = nullptr;
        b.dxil_owner = nullptr;
        p->dxil_interned = false;
    }
    ReleaseSRWLockExclusive(&p->binary_lock);
    return freed;
}

// Unconditional release for callers that know the program is done with its DXIL (the shrink sweep
// below is the idle-only one).
u64 shader_program_release_dxil(ShaderProgram* p, bool* had_dxil) {
    return release_dxil(p, had_dxil, false, 0);
}

static bool shrink_dxil() {
    if (!g_programs)
        return false;
    u64 freed = 0;
    u32 shrunk = 0;
    u64 now = GetTickCount64();
    AcquireSRWLockShared(&g_program_lock);
    for (u32 i = 0; i < PROGRAM_TABLE_SIZE; i++) {
        ShaderProgram* p = g_programs[i];
        if (!p || p->state != PROGRAM_READY || !p->stored || !*(void* const volatile*)&p->binary.dxil)
            continue;
        // Only programs idle for DXIL_IDLE_MS let go (verdict under binary_lock in release_dxil):
        // hot ones keep their DXIL resident.
        bool had = false;
        u64 f = release_dxil(p, &had, true, now);
        if (had) {
            freed += f;
            shrunk++;
        }
    }
    ReleaseSRWLockShared(&g_program_lock);
    if (shrunk) {
        shader_binary_heap_compact();
        LOG_I("gpu",
              "shader DXIL shrink: %u programs let go, %llu MiB freed (reloaded from the disk cache on demand)",
              shrunk, (unsigned long long)(freed >> 20));
    }
    return shrunk != 0;
}

void shader_programs_shrink_dxil() {
    (void)shrink_dxil();
}

DxilHashMode shader_programs_dxil_hash() {
    return g_dxil_hash;
}

bool shader_programs_init(ID3D12Device* device, const ShaderTarget& target, const wchar_t* cache_root) {
    rdna_init();
    g_target = target;
    if (!GetEnvironmentVariableA("SLUDGE_SHADER_DUMP", g_dump_dir, sizeof(g_dump_dir)))
        g_dump_dir[0] = 0;
    HMODULE dxc = LoadLibraryW(L"dxcompiler.dll");
    g_dxc_create = dxc ? (DxcCreateInstanceProc)GetProcAddress(dxc, "DxcCreateInstance") : nullptr;
    if (!g_dxc_create) {
        LOG_E("gpu", "dxcompiler.dll is missing: shaders cannot be translated");
        return false;
    }
    choose_backend(device);
    g_requested.jobs = (ShaderJob*)calloc(JOB_CAPACITY, sizeof(ShaderJob));
    g_queued.jobs = (ShaderJob*)calloc(JOB_CAPACITY, sizeof(ShaderJob));
    g_programs = (ShaderProgram**)calloc(PROGRAM_TABLE_SIZE, sizeof(ShaderProgram*));
    if (!g_requested.jobs || !g_queued.jobs || !g_programs || !shader_job_heap_init(&g_compiles, JOB_CAPACITY))
        return false;
    QueryPerformanceFrequency(&g_clock_frequency);
    QueryPerformanceCounter(&g_clock_start);
    shader_wait_budget_init(&g_wait_budget, 0);
    MEMORYSTATUSEX memory = {sizeof(memory)};
    g_schedule =
        shader_schedule_for(count_logical_processors(), GlobalMemoryStatusEx(&memory) ? memory.ullTotalPhys : 0);
    // Compilers first: a pool without them would leave waits for programs hanging.
    u32 threads = g_schedule.workers;
    for (u32 i = 0; i < threads; i++) {
        Worker& w = g_workers[i];
        w.index = i;
        w.lock = SRWLOCK_INIT;
        if (FAILED(g_dxc_create(CLSID_DxcCompiler, IID_PPV_ARGS(&w.compiler)))) {
            LOG_E("gpu", "cannot create a shader compiler: shaders cannot be translated");
            return false;
        }
        if (g_backend == BACKEND_DXIL) {
            w.ir = ir_create();
            w.ir_desc = (IrShaderDesc*)calloc(1, sizeof(IrShaderDesc));
            w.lowering = dxil_lowering_create();
            if (!w.ir || !w.ir_desc || !w.lowering) {
                LOG_E("gpu", "out of memory for the shader workers");
                return false;
            }
            if (g_dxil_create && FAILED(g_dxil_create(CLSID_DxcValidator, IID_PPV_ARGS(&w.validator))))
                LOG_W("gpu", "cannot create a DXIL validator: programs are not validated");
        }
    }
    g_ready = true; // jobs can be queued from here on; the workers take them once started
    open_cache(cache_root, g_workers[0].compiler);
    bool lowered = true;
    for (u32 i = 0; i < threads; i++) {
        Worker& w = g_workers[i];
        w.thread = CreateThread(nullptr, 1 << 20, worker_main, &w, CREATE_SUSPENDED, &w.thread_id);
        if (!w.thread)
            FATAL("cannot start shader workers");
        lowered &= set_worker_priority(w);
        SetThreadDescription(w.thread, L"sludgemu shader worker");
        prof_set_thread_name(w.thread_id, "sludgemu shader worker");
        g_worker_count = i + 1; // gpu_job_worker looks at started workers only
        ResumeThread(w.thread);
    }
    if (!lowered)
        LOG_W("gpu", "shader workers: cannot lower their priority (error %lu); they compete with the title",
              GetLastError());
    LOG_I("gpu",
          "shader workers: %u (requested work first, then what titles created, in order); compiles started "
          "while their estimated memory fits %llu MiB",
          g_schedule.workers, (unsigned long long)(g_schedule.compile_budget >> 20));
    return true;
}

ShaderSchedule shader_programs_schedule() {
    return g_schedule;
}

u32 shader_programs_of_code_tag(u32 tag, u64* key) {
    *key = 0;
    if (!g_ready)
        return 0;
    u32 count = 0;
    AcquireSRWLockShared(&g_program_lock);
    for (u32 i = 0; i < PROGRAM_TABLE_SIZE; i++) {
        const ShaderProgram* p = g_programs[i];
        if (p && p->code_tag == tag) {
            if (!count)
                *key = p->key;
            count++;
        }
    }
    ReleaseSRWLockShared(&g_program_lock);
    return count;
}

// Bytes at the head of the one allocation holding a program's ShaderInfo and code (get_program): the
// info copy, padded to a 16-byte boundary, then the code. One definition for the allocation and for
// shader_programs_memory_usage, so the accounting can't drift from what's actually allocated.
static constexpr usize kProgramInfoStride = ALIGN_UP(sizeof(ShaderInfo), 16);

void shader_programs_memory_usage(u32* count, u64* owned_dxil_bytes, u64* code_bytes) {
    u32 n = 0;
    u64 owned = 0, code = 0;
    if (g_programs) {
        AcquireSRWLockShared(&g_program_lock);
        for (u32 i = 0; i < PROGRAM_TABLE_SIZE; i++) {
            ShaderProgram* p = g_programs[i];
            if (!p)
                continue;
            n++;
            if (p->state == PROGRAM_READY && TryAcquireSRWLockShared(&p->binary_lock)) {
                if (p->binary.dxil)
                    owned += p->binary.dxil_size;
                ReleaseSRWLockShared(&p->binary_lock);
            }
            // code_refs nonzero is the live-allocation observation: the paired info+code allocation is
            // freed only when the last holder drops it to zero, so no pointer reads (and no lock per
            // program) are needed; a zero read may transiently undercount one being freed.
            if (p->code_refs)
                code += p->input_bytes;
        }
        ReleaseSRWLockShared(&g_program_lock);
    }
    *count = n;
    *owned_dxil_bytes = owned;
    *code_bytes = code;
}

// A program a title created that the warm-up created first, from the code store: its use is noted there
// once (its entry refreshed when due).
static void note_title_use(ShaderProgram* p) {
    if (InterlockedExchange(&p->store_noted, 1) != 0)
        return;
    if (store_need(p->key) != STORE_NOTHING)
        queue({nullptr, touch_code, p}, false); // lost if the queue is full: only a refresh
}

// shader_program_get, and for the warm-up's programs (`by_title` false) without noting a use in the code
// store: an entry only the warm-up reads would never age out.
static u64 program_key(const void* code, u32 code_size, const ShaderInfo& info) {
    u64 h = hash_bytes(code, code_size, 0xcbf29ce484222325ull);
    h = hash_bytes(&info, offsetof(ShaderInfo, ranges), h);
    h = hash_bytes(info.ranges, sizeof(TableRange) * info.range_count, h);
    h = hash_bytes(info.native_layout, 20ull * info.native_layout_count, h);
    return hash_bytes(info.native_used, 20ull * info.native_used_count, h);
}

static ShaderProgram* get_program(const void* code, u32 code_size, const ShaderInfo& info, bool by_title) {
    if (!g_ready)
        return nullptr;
    u64 key = program_key(code, code_size, info);
    u32 slot = (u32)key & (PROGRAM_TABLE_SIZE - 1);
    AcquireSRWLockExclusive(&g_program_lock);
    while (g_programs[slot]) {
        if (g_programs[slot]->key == key) {
            ShaderProgram* found = g_programs[slot];
            ReleaseSRWLockExclusive(&g_program_lock);
            if (by_title && !found->store_noted)
                note_title_use(found);
            return found;
        }
        slot = (slot + 1) & (PROGRAM_TABLE_SIZE - 1);
    }
    // No disk access here: the store's listing (made when it was opened) tells.
    StoreNeed need = by_title ? store_need(key) : STORE_NOTHING;
    ShaderProgram* p = nullptr;
    if (g_program_count < PROGRAM_TABLE_SIZE / 2) {
        p = (ShaderProgram*)calloc(1, sizeof(ShaderProgram));
        usize stride = ALIGN_UP((usize)code_size, 4);
        usize bytes = kProgramInfoStride + stride + shader_info_tail_bytes(info);
        u8* inputs = p ? (u8*)shader_binary_alloc(bytes) : nullptr;
        if (p && inputs) {
            ShaderInfo* info_copy = (ShaderInfo*)inputs;
            u8* copy = inputs + kProgramInfoStride;
            *info_copy = info;
            shader_info_copy_tail(info_copy, copy + stride);
            memcpy(copy, code, code_size);
            p->info = info_copy;
            p->code = copy;
            p->code_size = code_size;
            p->input_bytes = bytes;
            p->code_refs = need == STORE_PUT ? 2 : 1;
            p->store_noted = by_title || store_need(key) == STORE_NOTHING;
            p->stage = info.stage;
            p->key = key;
            p->code_tag = shader_code_tag(code, code_size);
            g_programs[slot] = p;
            g_program_count++;
        } else {
            shader_binary_free_owner(inputs);
            free(p);
            p = nullptr;
        }
    } else {
        LOG_W_ONCE("gpu", "shader program table full; more programs are not translated");
    }
    ReleaseSRWLockExclusive(&g_program_lock);
    // A program no queue holds would never be built, and a draw waiting for it would wait forever.
    if (p && !queue({p, nullptr, nullptr}, false)) {
        InterlockedExchange((volatile LONG*)&p->state, PROGRAM_FAILED);
        WakeByAddressAll((void*)&p->state);
        release_code(p);
    }
    // Quick (a few kilobytes written once per program, or a time stamp refreshed daily), and the code is
    // held until it ran. After the program's build in the queue.
    if (p && need == STORE_PUT && !queue({nullptr, store_code, p}, false))
        release_code(p);
    if (p && need == STORE_TOUCH)
        queue({nullptr, touch_code, p}, false);
    return p;
}

ShaderProgram* shader_program_get(const void* code, u32 code_size, const ShaderInfo& info) {
    // Compute programs whose pipeline went past the warm-up helpers' commit cap with their branches on this
    // driver are built flat, as the warm-up made their pipelines.
    if (info.stage == SHADER_COMPUTE && !info.cs_flat &&
        warm_log_is_flat(program_key(code, code_size, info))) {
        ShaderInfo flat = info;
        flat.cs_flat = 1;
        return get_program(code, code_size, flat, true);
    }
    return get_program(code, code_size, info, true);
}

ShaderProgram* shader_program_get_stored(const void* code, u32 code_size, const ShaderInfo& info) {
    return get_program(code, code_size, info, false);
}
