#include "gpu/shader_programs.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "common/log.h"
#include "core/memory.h"
#include "generated/shader_translator_hash.h"
#include "gpu/code_store.h"
#include "gpu/pipeline_book.h"
#include "gpu/shader_schedule.h"
#include "shader/dxil/dxil_from_ir.h"
#include "shader/rdna.h"
#include "shader/translate_ir.h"

// --- jobs --------------------------------------------------------------------------------------------

// Work something waits for is served first, in the order asked. Work nothing waits for yet (programs
// titles merely created, often thousands at once at startup, and jobs queued behind them) runs cheapest
// first on part of the workers, and its compiles start only while their memory fits the budget
// (gpu/shader_schedule.h).
#define JOB_CAPACITY 65536

struct UrgentLane {
    ShaderJob* jobs;
    u32 head, count;
};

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
    // The job running and its speed (under `lock`): urgent jobs run at full speed, background ones
    // yield to the title until something waits for them (gpu_job_hurry), for that job alone.
    SRWLOCK lock;
    u32 ticket; // counts the jobs started; with the index it names the running job (job_token)
    bool busy;
    bool full_speed;
    bool burst; // one of the burst workers (ShaderSchedule::burst_workers)
};

// Urgent work in two lanes, compute first: a dispatch never goes without its pipeline (it waits, or the
// GPU work after it is held back), while draws skip what isn't built and make it urgent as they do. A
// scene's first frames skip hundreds of draws, and dispatches queued behind those builds waited for
// tens of seconds for pipelines the driver makes in milliseconds.
//
// Compute work runs longest first. A frame's held GPU work goes on only once every pipeline it waits for
// is made, so what counts is when the last of them is: started last, the few largest (seconds each)
// would run alone at the end while the other workers idle. Programs come before pipelines (a pipeline
// needs its programs, and translations are quick).
static ShaderJobHeap g_urgent_compute; // by cost: programs at 0, pipelines at URGENT_COST_MAX - estimate
static UrgentLane g_urgent_graphics;
#define URGENT_COST_MAX ((1ull << 24) - 1) // the job heap's cost range
static ShaderJobHeap g_background;         // cheapest (least code) first
static ShaderJobHeap g_slow;     // background jobs known to take a second or more (SHADER_COST_SLOW)
static ShaderJobHeap g_compiles; // translated programs waiting for memory to compile in, least HLSL first
static SRWLOCK g_job_lock = SRWLOCK_INIT;
// Workers sleep on g_job_ready, burst workers (urgent work only) on g_urgent_ready: background work
// wakes only threads that may take it.
static CONDITION_VARIABLE g_job_ready = CONDITION_VARIABLE_INIT;
static CONDITION_VARIABLE g_urgent_ready = CONDITION_VARIABLE_INIT;
static Worker g_workers[SHADER_MAX_THREADS]; // the workers, then the burst workers
static ShaderSchedule g_schedule;
static u32 g_worker_count;
static u32 g_active;             // workers running a job (under g_job_lock)
static u32 g_background_running; // of them on background jobs (under g_job_lock)
static u32 g_slow_running;       // of all threads, on slow jobs (under g_job_lock)
static u32 g_slow_slots;         // slow jobs at once at most (shader_slow_slots)
static u64 g_compile_in_flight;  // the estimated memory of the compiles running (under g_job_lock)
static bool g_ready;

// The title's waits (gpu/shader_schedule.h has the budget) and GPU work held back for pipelines being
// made (shader_hold_begin): either stalls the title, and no background job starts meanwhile. Under
// g_job_lock: the workers' decision to sleep and the stall's end, which wakes them, are ordered.
static ShaderWaitBudget g_wait_budget;
static u32 g_title_waits; // waits running
static u32 g_gpu_holds;   // pipelines GPU work is held back for

static bool title_stalled() {
    return g_title_waits != 0 || g_gpu_holds != 0;
}
static LARGE_INTEGER g_clock_start, g_clock_frequency;

// Jobs to queue once a program is built (shader_program_then).
struct ProgramThen {
    ProgramThen* next;
    void (*run)(void* context);
    void* context;
    u64 cost; // its place in the background queue, or its estimate as urgent work
    bool urgent;
};

// What the workers did, for the report when the queue drains.
static struct {
    volatile long cached, built, failed;
    volatile long dxil;      // of the built ones, programs written as DXIL directly
    volatile long fallbacks; // programs the DXIL backend refused, built through HLSL instead
    long reported;           // cached + built + failed at the last report (under g_job_lock)
    LARGE_INTEGER start;     // when the queue last went from idle to busy (under g_job_lock)
    long compile_waits;      // compiles that waited for memory (under g_job_lock)
    u64 compile_peak;        // the most compile memory estimated at once (under g_job_lock)
} g_stats;

// --- worker speed ---

// Background work yields to the title in every way that can be undone from another thread, since the
// thread that waits for a background job is the one that raises it: the lowest priority (not idle: a
// compile preempted while it holds a heap lock the title needs would hold it until the scheduler's
// anti-starvation boost, seconds later), efficiency mode (efficiency cores on hybrid processors, low
// clocks elsewhere, which leaves laptops the power for the title's threads) and low memory priority
// (its pages go first when memory runs short). Background mode (THREAD_MODE_BACKGROUND_BEGIN) would add
// very low I/O priority, which would slow down the disk cache under the title's streaming, and only
// the thread itself can leave it, so a waiting thread could not raise a worker.
static bool set_speed(Worker& w, bool full) {
    THREAD_POWER_THROTTLING_STATE throttling = {THREAD_POWER_THROTTLING_CURRENT_VERSION,
                                                THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                                                full ? 0u : (ULONG)THREAD_POWER_THROTTLING_EXECUTION_SPEED};
    MEMORY_PRIORITY_INFORMATION memory = {full ? (ULONG)MEMORY_PRIORITY_NORMAL : (ULONG)MEMORY_PRIORITY_LOW};
    bool ok = SetThreadPriority(w.thread, full ? THREAD_PRIORITY_NORMAL : THREAD_PRIORITY_LOWEST) != 0;
    ok &= SetThreadInformation(w.thread, ThreadPowerThrottling, &throttling, sizeof(throttling)) != 0;
    ok &= SetThreadInformation(w.thread, ThreadMemoryPriority, &memory, sizeof(memory)) != 0;
    w.full_speed = full;
    return ok;
}

// Names the job a worker runs: what waits for it raises the worker for that job, not for whatever
// the worker runs by the time the request comes.
#define TICKET_BITS 27

static u32 job_token(const Worker& w) {
    return (w.ticket & ((1u << TICKET_BITS) - 1)) << 5 | (w.index + 1);
}

static void begin_job(Worker& w, bool urgent) {
    AcquireSRWLockExclusive(&w.lock);
    w.ticket++;
    w.busy = true;
    // Background jobs drop the speed the previous job was raised to (dropping when a job ends would
    // only raise it again before an urgent job).
    if (w.full_speed != urgent && !set_speed(w, urgent))
        LOG_W_ONCE("gpu", "cannot change the speed of shader workers (error %lu)", GetLastError());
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

// The waiting thread would otherwise wait for what the title leaves over.
void gpu_job_hurry(u32 token) {
    u32 index = (token & 31) - 1;
    if (index >= g_worker_count)
        return;
    Worker& w = g_workers[index];
    AcquireSRWLockExclusive(&w.lock);
    if (w.busy && job_token(w) == token && !w.full_speed && !set_speed(w, true))
        LOG_W_ONCE("gpu", "cannot change the speed of shader workers (error %lu)", GetLastError());
    ReleaseSRWLockExclusive(&w.lock);
}

// --- queues ---

static u32 urgent_count() {
    return g_urgent_compute.count + g_urgent_graphics.count;
}

static bool queues_empty() {
    return !urgent_count() && !g_background.count && !g_slow.count && !g_compiles.count;
}

// Wakes a thread for new work: urgent work any thread takes (a worker may be free, or only a burst
// worker), background work only a worker.
static void wake_for(bool urgent) {
    WakeConditionVariable(&g_job_ready);
    if (urgent)
        WakeConditionVariable(&g_urgent_ready);
}

// Under g_job_lock. False if the lane is full. `estimate`: how long a compute job is expected to take
// (any unit, larger first; programs 0, they go first).
static bool push_urgent(const ShaderJob& job, bool compute, u64 estimate) {
    if (compute) {
        if (estimate >= URGENT_COST_MAX)
            estimate = URGENT_COST_MAX - 1;
        return shader_job_heap_push(&g_urgent_compute, job, job.program ? 0 : URGENT_COST_MAX - estimate);
    }
    if (g_urgent_graphics.count == JOB_CAPACITY)
        return false;
    g_urgent_graphics.jobs[(g_urgent_graphics.head + g_urgent_graphics.count) % JOB_CAPACITY] = job;
    g_urgent_graphics.count++;
    return true;
}

// Under g_job_lock. False if the queue is full. Urgent programs go to the lane of their stage, urgent
// functions to the compute lane unless `graphics`; `cost` is a compute function's estimate then.
static bool push_job(const ShaderJob& job, bool urgent, u64 cost, bool graphics = false) {
    if (!g_active && queues_empty())
        QueryPerformanceCounter(&g_stats.start);
    if (!urgent && (cost & SHADER_COST_SLOW))
        return shader_job_heap_push(&g_slow, job, cost & ~SHADER_COST_SLOW);
    if (!urgent)
        return shader_job_heap_push(&g_background, job, cost);
    return push_urgent(job, job.program ? job.program->stage == SHADER_COMPUTE : !graphics, cost);
}

// Background jobs cost `cost` (programs: their code size; functions: 0, they are quick; SHADER_COST_SLOW
// marks slow ones).
static bool queue(const ShaderJob& job, bool urgent, u64 cost, bool graphics = false) {
    if (!g_ready)
        return false;
    AcquireSRWLockExclusive(&g_job_lock);
    bool queued = push_job(job, urgent, cost, graphics);
    ReleaseSRWLockExclusive(&g_job_lock);
    if (!queued) {
        LOG_E("gpu", "GPU job queue full; job dropped");
        return false;
    }
    wake_for(urgent);
    return true;
}

bool gpu_job_queue(void (*run)(void* context), void* context, bool graphics, u64 estimate) {
    return queue({nullptr, run, context}, true, estimate, graphics);
}

bool gpu_job_queue_background(void (*run)(void* context), void* context, u64 cost) {
    return queue({nullptr, run, context}, false, cost);
}

// A draw needs `p`: from here on it is built ahead of the programs merely created, at full speed, and if
// no worker has it, it is queued in the urgent lane. Its compile starts whatever the memory only while a
// title thread is blocked on it (`blocked`): draws skip what isn't built once their waits run out, and
// make every program they skip urgent, so urgent alone may mean many of the largest programs at once
// (about a gigabyte of compiler memory each). One put aside for memory is queued again only for a
// blocked thread, to be taken over; for draws that skip it, it stays put aside until it fits. Under
// g_job_lock, like the worker's decision to put a translated program aside (build_program): one of the
// two sees the other's change.
static void hurry(ShaderProgram* p) {
    AcquireSRWLockExclusive(&g_job_lock);
    p->urgent = true;
    u32 state = p->state;
    bool queued = false;
    if (!p->urgent_queued && (state == PROGRAM_PENDING || (state == PROGRAM_TRANSLATED && p->blocked)))
        queued = p->urgent_queued = push_job({p, nullptr, nullptr}, true, 0); // else asked again by the wait
    ReleaseSRWLockExclusive(&g_job_lock);
    if (queued)
        wake_for(true);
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

// The background queue the next background job would come from. Under g_job_lock.
static ShaderLane background_lane() {
    return shader_background_lane(shader_job_heap_top_cost(&g_background), shader_job_heap_top_cost(&g_slow),
                                  g_slow_running, g_slow_slots);
}

static u64 lane_top_cost(ShaderLane lane) {
    return shader_job_heap_top_cost(lane == LANE_SLOW ? &g_slow : &g_background);
}

static ShaderQueueState queue_state(bool burst_worker) {
    ShaderQueueState s;
    ShaderJob cheapest;
    ShaderLane lane = background_lane();
    s.urgent_queued = urgent_count();
    // Slow jobs past their slots don't count: none of them may start.
    s.background_queued =
        lane == LANE_NONE ? 0 : g_background.count + (g_slow_running < g_slow_slots ? g_slow.count : 0);
    s.background_running = g_background_running;
    s.background_slots = g_schedule.background_slots;
    s.burst_worker = burst_worker;
    s.title_waiting = title_stalled();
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
// `compute`: the job is compute work (or a quick one), which runs at full speed: dispatches wait for it.
// `slow`: a slow job, counted in g_slow_running until it ends.
static ShaderPick take_job(ShaderJob* job, bool burst_worker, bool* compute, bool* slow) {
    drop_taken_compiles();
    ShaderPick pick = shader_pick(queue_state(burst_worker));
    ShaderLane lane = pick == PICK_BACKGROUND ? background_lane() : LANE_NONE;
    *compute = lane != LANE_NONE && lane_top_cost(lane) < SHADER_GRAPHICS_COST_CLASS;
    *slow = lane == LANE_SLOW;
    switch (pick) {
    case PICK_URGENT: {
        if (!shader_job_heap_pop(&g_urgent_compute, job)) {
            *job = g_urgent_graphics.jobs[g_urgent_graphics.head];
            g_urgent_graphics.head = (g_urgent_graphics.head + 1) % JOB_CAPACITY;
            g_urgent_graphics.count--;
        }
        // Queued again from here on if it is put aside and a thread blocks on it.
        if (job->program)
            job->program->urgent_queued = false;
        break;
    }
    case PICK_BACKGROUND:
        shader_job_heap_pop(lane == LANE_SLOW ? &g_slow : &g_background, job);
        if (lane == LANE_SLOW)
            g_slow_running++;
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

// The background jobs running when the title becomes stalled go on at full speed: they can't be
// stopped, and the sooner they end, the sooner their workers take what the title waits for.
static void raise_background_workers() {
    for (u32 i = 0; i < g_worker_count; i++) {
        Worker& w = g_workers[i];
        AcquireSRWLockExclusive(&w.lock);
        if (w.busy && !w.full_speed && !set_speed(w, true))
            LOG_W_ONCE("gpu", "cannot change the speed of shader workers (error %lu)", GetLastError());
        ReleaseSRWLockExclusive(&w.lock);
    }
}

// The title stalls on a build (`*stall` counts it), under g_job_lock: true if it wasn't before.
static bool stall_begin(u32* stall) {
    bool first = !title_stalled();
    (*stall)++;
    return first;
}

// A stall ends, under g_job_lock: true if the title runs freely again, and background work may start.
static bool stall_end(u32* stall) {
    if (*stall)
        (*stall)--;
    return !title_stalled();
}

void shader_wait_begin(ShaderWait* wait, bool dispatch) {
    wait->start_us = shader_wait_now_us();
    AcquireSRWLockExclusive(&g_job_lock);
    wait->deadline_us = shader_wait_budget_begin(&g_wait_budget, wait->start_us, dispatch);
    bool first = wait->deadline_us && stall_begin(&g_title_waits);
    ReleaseSRWLockExclusive(&g_job_lock);
    if (first)
        raise_background_workers();
}

void shader_wait_end(ShaderWait* wait) {
    if (!wait->deadline_us)
        return;
    u64 now = shader_wait_now_us();
    AcquireSRWLockExclusive(&g_job_lock);
    shader_wait_budget_end(&g_wait_budget, now);
    bool resumed = stall_end(&g_title_waits);
    ReleaseSRWLockExclusive(&g_job_lock);
    if (resumed)
        WakeConditionVariable(&g_job_ready); // the background work held back meanwhile
}

void shader_hold_begin() {
    AcquireSRWLockExclusive(&g_job_lock);
    bool first = stall_begin(&g_gpu_holds);
    ReleaseSRWLockExclusive(&g_job_lock);
    if (first)
        raise_background_workers();
}

void shader_hold_end() {
    AcquireSRWLockExclusive(&g_job_lock);
    bool resumed = stall_end(&g_gpu_holds);
    ReleaseSRWLockExclusive(&g_job_lock);
    if (resumed)
        WakeConditionVariable(&g_job_ready); // the background work held back meanwhile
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
    // Once urgent and queued in the urgent lane, building or put aside, whoever builds it does so at full
    // speed (start_program), and one put aside waits for memory (or for a blocked thread, which hurries
    // it itself), so asking again takes no lock. Read without it: `urgent` is only ever set, and a stale
    // `urgent_queued` names a job a worker just took, which builds the program or puts it aside.
    if (p->urgent && (p->urgent_queued || state == PROGRAM_BUILDING || state == PROGRAM_TRANSLATED))
        return;
    hurry(p);
    // A worker that had it before it was urgent runs it at background speed.
    long builder = p->worker;
    if (p->state == PROGRAM_BUILDING && builder)
        gpu_job_hurry((u32)builder);
}

// The thread blocks on `p` until it is final or `deadline_us` passes; counted in `blocked` meanwhile.
static ShaderWaitResult wait_blocked(ShaderProgram* p, u64 deadline_us) {
    long boosted = 0;
    for (;;) {
        u32 state = p->state;
        if (is_final(state))
            return state == PROGRAM_READY ? SHADER_WAIT_READY : SHADER_WAIT_FAILED;
        // A program can pass through several workers (translated on one, compiled on another).
        long builder = p->worker;
        if (state == PROGRAM_BUILDING && builder && builder != boosted) {
            gpu_job_hurry((u32)builder);
            boosted = builder;
        }
        u32 ms = shader_wait_ms_left(deadline_us);
        if (!ms) {
            p->wait_ran_out = true;
            return SHADER_WAIT_LATE;
        }
        // Builders wake every waiter when they start (to be hurried along), when they put a program
        // aside and when the state becomes final; the timeout ends the wait at its deadline, and asks
        // again where the urgent lane was full.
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
        if (deadline_us)
            p->wait_ran_out = true;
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

bool shader_program_then(ShaderProgram* p, void (*run)(void* context), void* context, u64 cost, bool urgent) {
    if (is_final(p->state))
        return false;
    ProgramThen* then = (ProgramThen*)malloc(sizeof(ProgramThen));
    if (!then)
        return false;
    then->run = run;
    then->context = context;
    then->cost = cost;
    then->urgent = urgent;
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

static const wchar_t* profile_of(ShaderStage stage) {
    switch (stage) {
    case SHADER_VERTEX:
        return L"vs_6_6";
    case SHADER_PIXEL:
        return g_target.helper_lane_waves ? L"ps_6_7" : L"ps_6_6"; // see ShaderTarget
    case SHADER_MESH:
        return L"ms_6_6";
    default:
        return L"cs_6_6";
    }
}

static const char* stage_name(ShaderStage stage) {
    switch (stage) {
    case SHADER_VERTEX:
        return "vertex";
    case SHADER_PIXEL:
        return "pixel";
    case SHADER_MESH:
        return "mesh";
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

// Programs (code, what the translator was told about them, and HLSL with the error for failures) are
// written to SLUDGE_SHADER_DUMP=<directory>; shader_tool retranslate translates them again. Programs
// the DXIL backend builds leave their container (<key>.dxil) instead of HLSL.
static void dump(const ShaderProgram* p, const char* hlsl, const char* reason) {
    if (!g_dump_dir[0])
        return;
    dump_file(p, "bin", p->code, p->code_size);
    dump_file(p, "info", &p->info, sizeof(p->info));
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
    dump_file(p, "info", &p->info, sizeof(p->info));
    dump_file(p, "dxil", dxil.data, dxil.size);
}

// What the translation tells about the pipeline state it was given. The pipeline's wave size (unverified)
// against what the code proves, where both tell; the code wins. Position exports PA_CL_VS_OUT_CNTL places
// nothing on are dropped as the hardware would, but the console compiler never makes such a pair: the
// register value is likely not the one the console runs with, and a clip plane or layer may be lost.
static void check_translation(const ShaderProgram* p, const TranslatedShader& t) {
    if (p->info.wave_size && t.code_wave_size && t.code_wave_size != p->info.wave_size)
        LOG_W("gpu", "shader %016llx: launched as wave%u, but its code is wave%u", (unsigned long long)p->key,
              p->info.wave_size, t.code_wave_size);
    if (t.dropped_position_exports)
        LOG_W(
            "gpu",
            "shader %016llx: position exports 0x%x dropped: PA_CL_VS_OUT_CNTL 0x%08x places nothing on them",
            (unsigned long long)p->key, t.dropped_position_exports, p->info.vs_out_cntl);
}

// Translates the program to HLSL in `t`; false (logged, and the HLSL released) if it can't be.
static bool translate_program(const ShaderProgram* p, TranslatedShader* t) {
    bool translated = shader_translate(p->code, p->code_size, p->info, g_target, t);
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

// The built program `dxil` with what pipelines need to know about it from its translation into `out`;
// false if out of memory.
static bool make_binary(const TranslatedShader& t, const void* dxil, usize size, ShaderBinary* out) {
    out->dxil = malloc(size);
    if (!out->dxil)
        return false;
    memcpy(out->dxil, dxil, size);
    out->dxil_size = size;
    out->vertex_element_mask = t.vertex_element_mask;
    memcpy(out->element_format, t.element_format, sizeof(out->element_format));
    out->ps_target_mask = t.ps_target_mask;
    out->ps_writes_depth = t.ps_writes_depth;
    out->sampler_count = t.sampler_count;
    memcpy(out->samplers, t.samplers, sizeof(out->samplers));
    memcpy(out->table_reach, t.table_reach, sizeof(out->table_reach));
    out->vs_param_mask = t.vs_param_mask;
    out->empty_acceleration_structure = t.empty_acceleration_structure;
    return true;
}

// Compiles the translation into `out` using `compiler`; false (logged) if it can't be.
static bool compile_program_with(IDxcCompiler3* compiler, const ShaderProgram* p, const TranslatedShader& t,
                                 ShaderBinary* out) {
    DxcBuffer source = {t.hlsl.data, t.hlsl.length, DXC_CP_UTF8};
    const wchar_t* args[] = {L"-E",
                             L"main",
                             L"-T",
                             profile_of(p->stage),
                             L"-O3",
                             L"-HV",
                             L"2021",
                             L"-Qstrip_debug",
                             L"-Qstrip_reflect"};
    IDxcResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(compiler->Compile(&source, args, ARRAY_COUNT(args), nullptr, IID_PPV_ARGS(&result))))
        result->GetStatus(&status);
    IDxcBlob* object = nullptr;
    if (SUCCEEDED(status))
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr);
    bool ok = false;
    if (object && object->GetBufferSize()) {
        ok = make_binary(t, object->GetBufferPointer(), object->GetBufferSize(), out);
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

// One holder of the program's code is done with it; the last frees it.
static void release_code(ShaderProgram* p) {
    if (InterlockedDecrement(&p->code_refs) == 0) {
        AcquireSRWLockExclusive(&g_code_lock);
        u8* old = p->code;
        p->code = nullptr;
        ReleaseSRWLockExclusive(&g_code_lock);
        free(old);
    }
}

bool shader_program_compile_hlsl(const ShaderProgram* p, ShaderBinary* out) {
    if (!p || !out || !g_ready || !g_dxc_create || g_backend != BACKEND_DXIL)
        return false;
    memset(out, 0, sizeof(*out));
    u8* code = nullptr;
    u32 code_size = 0;
    ShaderInfo info = {};
    if (!code_store_get(p->key, &code, &code_size, &info)) {
        AcquireSRWLockShared(&g_code_lock);
        if (p->code && p->code_size) {
            code = (u8*)malloc(p->code_size);
            if (code) {
                memcpy(code, p->code, p->code_size);
                code_size = p->code_size;
                info = p->info;
            }
        }
        ReleaseSRWLockShared(&g_code_lock);
        if (!code && !code_store_get(p->key, &code, &code_size, &info))
            return false;
    }
    ShaderProgram tmp = {};
    tmp.stage = p->stage;
    tmp.key = p->key;
    tmp.code = code;
    tmp.code_size = code_size;
    tmp.info = info;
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
    if (code_store_put(p->key, p->code, p->code_size, p->info) == CODE_PUT_FAILED)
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

// The program is built (or failed): waiters are woken and the jobs waiting for it queued.
static void finish_program(ShaderProgram* p, bool ready, const ShaderBinary& b) {
    // Once per program and run, built or from the cache: what it draws or computes lacks every hit.
    if (ready && b.empty_acceleration_structure)
        LOG_W("gpu",
              "shader %016llx: %s program traces rays, which run against an empty acceleration structure "
              "(every ray misses) until ray tracing is translated",
              (unsigned long long)p->key, stage_name(p->stage));
    p->binary = b;
    release_code(p);
    InterlockedExchange((volatile LONG*)&p->state, ready ? PROGRAM_READY : PROGRAM_FAILED);
    WakeByAddressAll((void*)&p->state);
    AcquireSRWLockExclusive(&g_job_lock);
    ProgramThen* then = p->then;
    p->then = nullptr;
    ReleaseSRWLockExclusive(&g_job_lock);
    while (then) {
        ProgramThen* next = then->next;
        // A job the full queue can't take runs here: it was promised to run.
        if (!queue({nullptr, then->run, then->context}, then->urgent, then->cost))
            then->run(then->context);
        free(then);
        then = next;
    }
}

// A program built (into `b`) or failed: counted, kept in the disk cache, finished.
static void finish_built(ShaderProgram* p, bool ready, const ShaderBinary& b) {
    InterlockedIncrement(ready ? &g_stats.built : &g_stats.failed);
    if (ready && g_cache_open && !shader_cache_store(p->key, p->code_size, b))
        LOG_W_ONCE("gpu", "shader cache: cannot write to %ls; programs are translated again next run",
                   shader_cache_folder());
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
    if (!shader_translate_ir(p->code, p->code_size, p->info, g_target, w.ir, w.ir_desc, t)) {
        note_fallback(p, "IR front end", t->error);
        return DXIL_REFUSED;
    }
    check_translation(p, *t);
    char error[256];
    w.dxil.clear();
    if (!dxil_from_ir(w.lowering, w.ir, w.ir_desc->desc, g_dxil_hash, &w.dxil, error, sizeof(error))) {
        note_fallback(p, "DXIL lowering", error);
        return DXIL_REFUSED;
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
    if (!make_binary(*t, w.dxil.data, w.dxil.size, out)) {
        LOG_W("gpu", "shader %016llx: out of memory for its DXIL", (unsigned long long)p->key);
        return DXIL_OUT_OF_MEMORY;
    }
    dump_dxil(p, w.dxil);
    return DXIL_BUILT;
}

// The worker has the program from here on: a thread waiting since before hurries it (it may run in
// the background, as the program was asked for first by its creation). A waiter that read the worker
// before it was named here can't, and would sleep out its timeout while the build crawls at background
// speed, so the worker raises itself for a program something waits for. The waiter marks `urgent`
// under g_job_lock before it reads the worker, and the worker reads `urgent` under it after naming
// itself: one of the two sees the other.
static void start_program(Worker& w, ShaderProgram* p) {
    u32 token = job_token(w);
    InterlockedExchange(&p->worker, (long)token);
    AcquireSRWLockShared(&g_job_lock);
    bool urgent = p->urgent;
    ReleaseSRWLockShared(&g_job_lock);
    if (urgent)
        gpu_job_hurry(token);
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
    if (!g_dump_dir[0] && shader_cache_load(p->key, p->code_size, &b)) {
        InterlockedIncrement(&g_stats.cached);
        finish_program(p, true, b);
        return;
    }
    TranslatedShader t = {};
    // DXIL builds take a fraction of a compile's time and memory: nothing to put aside for memory.
    if (g_backend == BACKEND_DXIL) {
        DxilBuild r = build_dxil(w, p, &t, &b);
        if (r != DXIL_REFUSED) {
            if (r == DXIL_BUILT)
                InterlockedIncrement(&g_stats.dxil);
            finish_built(p, r == DXIL_BUILT, b);
            return;
        }
    }
    if (!translate_program(p, &t)) {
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
    if (!report)
        return;
    LARGE_INTEGER now, frequency;
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&frequency);
    LOG_I("gpu",
          "shader queue drained (busy %.1f s): %ld programs since the last report; in all %ld from the disk "
          "cache, %ld translated (%ld written as DXIL directly, %ld through HLSL after the DXIL path refused "
          "them), %ld failed; %ld compiles waited for memory, at most %llu MiB of compiles estimated at once",
          (f64)(now.QuadPart - start.QuadPart) / (f64)frequency.QuadPart, since, cached, built, g_stats.dxil,
          g_stats.fallbacks, failed, compile_waits, (unsigned long long)(compile_peak >> 20));
}

static DWORD WINAPI worker_main(void* param) {
    Worker& w = *(Worker*)param;
    for (;;) {
        ShaderJob job;
        AcquireSRWLockExclusive(&g_job_lock);
        ShaderPick pick;
        // Compiles waiting for memory are looked at again now and then: commit other processes and
        // the title give back wakes no one.
        bool compute, slow;
        CONDITION_VARIABLE* ready = w.burst ? &g_urgent_ready : &g_job_ready;
        while ((pick = take_job(&job, w.burst, &compute, &slow)) == PICK_NOTHING)
            SleepConditionVariableSRW(ready, &g_job_lock, g_compiles.count && !w.burst ? 500 : INFINITE, 0);
        bool background = pick != PICK_URGENT;
        // Background work runs at full speed while the title is stalled (its job can't be stopped, and
        // the sooner it ends the sooner its worker is free), and compute work always does: dispatches
        // need it.
        bool full_speed = !background || compute || title_stalled();
        g_active++;
        if (background)
            g_background_running++;
        // Queuing wakes one thread, and the end of a job brings back only the thread that ran it: one
        // that finds more work than its own wakes the next.
        ShaderPick next = shader_pick(queue_state(false));
        ReleaseSRWLockExclusive(&g_job_lock);
        if (next != PICK_NOTHING)
            wake_for(next == PICK_URGENT);

        begin_job(w, full_speed);
        if (pick == PICK_COMPILE)
            compile_translated(w, job.program);
        else if (job.program)
            build_program(w, job.program, !background);
        else
            job.run(job.context);
        end_job(w);

        AcquireSRWLockExclusive(&g_job_lock);
        g_active--;
        if (background)
            g_background_running--;
        if (slow)
            g_slow_running--;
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
static u32 count_physical_cores() {
    DWORD size = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &size);
    u8* info = size ? (u8*)malloc(size) : nullptr;
    u32 cores = 0;
    if (info && GetLogicalProcessorInformationEx(RelationProcessorCore,
                                                 (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)info, &size)) {
        for (DWORD at = 0; at < size; at += ((SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(info + at))->Size)
            cores++;
    }
    free(info);
    return cores;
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
    g_urgent_graphics.jobs = (ShaderJob*)calloc(JOB_CAPACITY, sizeof(ShaderJob));
    g_programs = (ShaderProgram**)calloc(PROGRAM_TABLE_SIZE, sizeof(ShaderProgram*));
    if (!g_urgent_graphics.jobs || !shader_job_heap_init(&g_urgent_compute, JOB_CAPACITY) || !g_programs ||
        !shader_job_heap_init(&g_background, JOB_CAPACITY) || !shader_job_heap_init(&g_slow, JOB_CAPACITY) ||
        !shader_job_heap_init(&g_compiles, JOB_CAPACITY))
        return false;
    QueryPerformanceFrequency(&g_clock_frequency);
    QueryPerformanceCounter(&g_clock_start);
    shader_wait_budget_init(&g_wait_budget, 0);
    MEMORYSTATUSEX memory = {sizeof(memory)};
    g_schedule =
        shader_schedule_for(count_physical_cores(), GlobalMemoryStatusEx(&memory) ? memory.ullTotalPhys : 0);
    // Compilers first: a pool without them would leave waits for programs hanging.
    u32 threads = g_schedule.workers + g_schedule.burst_workers;
    g_slow_slots = shader_slow_slots(threads);
    for (u32 i = 0; i < threads; i++) {
        Worker& w = g_workers[i];
        w.index = i;
        w.burst = i >= g_schedule.workers;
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
    bool yielding = true;
    for (u32 i = 0; i < threads; i++) {
        Worker& w = g_workers[i];
        w.thread = CreateThread(nullptr, 1 << 20, worker_main, &w, CREATE_SUSPENDED, &w.thread_id);
        if (!w.thread)
            FATAL("cannot start shader workers");
        yielding &= set_speed(w, false);
        SetThreadDescription(w.thread, w.burst ? L"sludgemu shader burst worker" : L"sludgemu shader worker");
        g_worker_count = i + 1; // gpu_job_worker and gpu_job_hurry look at started workers only
        ResumeThread(w.thread);
    }
    if (!yielding)
        LOG_W("gpu",
              "shader workers: cannot lower their priority, efficiency mode or memory priority (error %lu); "
              "background work competes with the title",
              GetLastError());
    LOG_I(
        "gpu",
        "shader workers: %u, background work on at most %u of them (graphics work at the lowest priority, "
        "efficiency mode) while the title isn't stalled on a build, %u more for urgent work, slow pipelines "
        "on at most %u; "
        "compiles started while their estimated memory fits %llu MiB",
        g_schedule.workers, g_schedule.background_slots, g_schedule.burst_workers, g_slow_slots,
        (unsigned long long)(g_schedule.compile_budget >> 20));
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

// A program a title created that the warm-up created first, from the code store: its use is noted there
// once (its entry refreshed when due).
static void note_title_use(ShaderProgram* p) {
    if (InterlockedExchange(&p->store_noted, 1) != 0)
        return;
    if (store_need(p->key) != STORE_NOTHING)
        queue({nullptr, touch_code, p}, false, p->code_size); // lost if the queue is full: only a refresh
}

// shader_program_get, and for the warm-up's programs (`by_title` false) without noting a use in the code
// store: an entry only the warm-up reads would never age out.
static ShaderProgram* get_program(const void* code, u32 code_size, const ShaderInfo& info, bool by_title) {
    if (!g_ready)
        return nullptr;
    u64 key = hash_bytes(code, code_size, 0xcbf29ce484222325ull);
    key = hash_bytes(&info, sizeof(info), key);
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
        u8* copy = p ? (u8*)malloc(code_size) : nullptr;
        if (p && copy) {
            memcpy(copy, code, code_size);
            p->code = copy;
            p->code_size = code_size;
            p->code_refs = need == STORE_PUT ? 2 : 1;
            p->store_noted = by_title || store_need(key) == STORE_NOTHING;
            p->info = info;
            p->stage = info.stage;
            p->key = key;
            p->code_tag = shader_code_tag(code, code_size);
            g_programs[slot] = p;
            g_program_count++;
        } else {
            free(p);
            p = nullptr;
        }
    } else {
        LOG_W_ONCE("gpu", "shader program table full; more programs are not translated");
    }
    ReleaseSRWLockExclusive(&g_program_lock);
    // A program no queue holds would never be built, and a draw waiting for it would wait forever.
    // Ordered by code size: the HLSL, and with it the compile, grows with it. Compute programs first:
    // dispatches wait until theirs are built (see shader_schedule.h), draws skip what isn't.
    u64 cost = (u64)code_size + (info.stage == SHADER_COMPUTE ? 0 : SHADER_GRAPHICS_COST_CLASS);
    if (p && !queue({p, nullptr, nullptr}, false, cost)) {
        InterlockedExchange((volatile LONG*)&p->state, PROGRAM_FAILED);
        WakeByAddressAll((void*)&p->state);
        release_code(p);
    }
    // Quick (a few kilobytes written once per program, or a time stamp refreshed daily), and the code is
    // held until it ran. After the program's build in the queue: background builds come first by cost.
    if (p && need == STORE_PUT && !queue({nullptr, store_code, p}, false, cost))
        release_code(p);
    if (p && need == STORE_TOUCH)
        queue({nullptr, touch_code, p}, false, cost);
    return p;
}

ShaderProgram* shader_program_get(const void* code, u32 code_size, const ShaderInfo& info) {
    return get_program(code, code_size, info, true);
}

ShaderProgram* shader_program_get_stored(const void* code, u32 code_size, const ShaderInfo& info) {
    return get_program(code, code_size, info, false);
}
