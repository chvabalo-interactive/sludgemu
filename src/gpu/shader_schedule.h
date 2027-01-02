// How the shader workers share the machine with the title: how many there are, which job runs next, and
// how much memory compiles may hold at once. Kept free of threads and Windows calls so the decisions can
// be tested (tests/shader_schedule_test.cpp); gpu/shader_programs runs them.
//
// Three quarters of the logical processors make programs and pipelines, below
// the title's threads in priority, and every one takes what something asks for now (requested work)
// before what was merely created (queued work), each in its order. A worker is busy for the whole of a
// compile, so the title's needs go first by order, not by holding workers back for them: workers held
// back for work that may come left the thousands of programs and pipelines titles create ahead of use
// unmade until they were needed, behind a few background slots.
//
// Speculative driver compiles share CPU capacity with translation. The separate driver pool keeps
// urgent lanes for work blocking a draw or dispatch, independent of the speculative limit.

#pragma once

#include "common/types.h"

struct ShaderProgram;

#define SHADER_MAX_WORKERS 24

// What the workers may use, derived from the machine.
struct ShaderSchedule {
    u32 workers;        // worker threads
    u32 background;     // background compiles that may run at once (driver compiles nothing waits for)
    u64 compile_budget; // estimated memory of the compiles running at once, in bytes
};

ShaderSchedule shader_schedule_for(u32 logical_processors, u64 physical_memory);

// Dedicated cold driver pipeline compiler pool sizing, keeping two threads reserved for urgent work.
struct PipelineCompilePool {
    u32 threads;
    u32 max_ahead;
};

PipelineCompilePool pipeline_compile_pool_for(u32 logical_processors, u64 physical_memory, bool uma);

// The memory a compile of `hlsl_bytes` of HLSL is estimated to take at most.
u64 shader_compile_cost(u64 hlsl_bytes);

// Whether a compile estimated at `cost` may start while compiles estimated at `in_flight` run. Ones a
// title thread is `blocked` on always may; others while the sum fits the budget, or when no compile runs
// (one larger than the whole budget would otherwise never start), and only while the sum fits
// `commit_room`, the commit the system can spare (a budget sized from the machine's memory doesn't know
// what other processes and the title hold; running the system out of commit stops the title).
bool shader_compile_admitted(u64 in_flight, u64 cost, u64 budget, u64 commit_room, bool blocked);

// A job: a program to build, a program whose compile waited for memory, or a function to run.
struct ShaderJob {
    ShaderProgram* program;
    void (*run)(void* context);
    void* context;
};

// Jobs in order of cost, cheapest first; equal costs in the order queued (programs waiting for memory).
struct ShaderJobHeap {
    struct Entry {
        u64 order; // cost in the high bits, then a sequence number
        ShaderJob job;
    };
    Entry* entries;
    u32 count;
    u32 capacity;
    u64 sequence;
};

// `capacity` entries; false if out of memory.
bool shader_job_heap_init(ShaderJobHeap* heap, u32 capacity);
void shader_job_heap_free(ShaderJobHeap* heap);
// False if the heap is full.
bool shader_job_heap_push(ShaderJobHeap* heap, const ShaderJob& job, u64 cost);
// The cheapest job, or false if there is none.
bool shader_job_heap_peek(const ShaderJobHeap* heap, ShaderJob* job);
bool shader_job_heap_pop(ShaderJobHeap* heap, ShaderJob* job);
// The cheapest job's cost (capped, see shader_job_heap_push), or ~0 if there is none.
u64 shader_job_heap_top_cost(const ShaderJobHeap* heap);

// What the queues hold, for picking a worker's next job.
struct ShaderQueueState {
    u32 requested;         // jobs something waits for
    u32 queued;            // jobs nothing waits for yet
    bool compile_waiting;  // a translated program waits for memory to compile in
    u64 compile_cost;      // the cheapest such program's estimate
    u64 compile_in_flight; // the estimates of the compiles running
    u64 compile_budget;
    u64 commit_room; // the commit the system can spare for compiles nothing waits for
};

enum ShaderPick : u32 {
    PICK_NOTHING,   // sleep until something changes
    PICK_REQUESTED, // the first requested job
    PICK_QUEUED,    // the first queued job
    PICK_COMPILE,   // the cheapest program waiting for memory, which now fits
};

// Requested work first, then a compile that waited for memory as soon as it fits (it was translated
// already, and what waits holds its HLSL), then queued work.
ShaderPick shader_pick(const ShaderQueueState& s);

// --- the wait budget ---
//
// Recording threads must not omit draws. The budget limits how long draws share the normal urgent
// lane before escalating a still-pending PSO to queue-front priority. Overlapping waits charge wall
// time only once. Dispatches already have queue ordering of their own and don't use this promotion.
// One second of credit, refilled at a quarter of wall time.
#define SHADER_WAIT_BURST_US 1000000
#define SHADER_WAIT_REFILL_SHARE 4

struct ShaderWaitBudget {
    s64 balance_us; // waiting time left; below zero after dispatch waits or waits overran
    u64 stamp_us;   // when `balance_us` was brought up to date
    u32 waiters;    // waits running
};

// A full budget at `now_us` (microseconds on a monotonic clock).
void shader_wait_budget_init(ShaderWaitBudget* b, u64 now_us);
// A dispatch's wait has no deadline.
#define SHADER_WAIT_NO_DEADLINE (~0ull)

// A wait starts at `now_us`, for a dispatch or a draw: the time it may wait until, the same for every
// draw's wait running (nonzero; SHADER_WAIT_NO_DEADLINE for dispatches), and it counts as running until
// shader_wait_budget_end; or 0 for immediate promotion without a budget reservation.
u64 shader_wait_budget_begin(ShaderWaitBudget* b, u64 now_us, bool dispatch);
// Finish a nonzero reservation when the actual wait ends, including time past promotion.
void shader_wait_budget_end(ShaderWaitBudget* b, u64 now_us);

// Milliseconds until the next idle DXIL shrink sweep is due (0: due now).
// Uses signed subtraction so a stale `last_shrink_ms` read behind a concurrent claim waits a full
// interval instead of wrapping into a huge elapsed time.
u32 shader_dxil_shrink_wait_ms(u64 last_shrink_ms, u64 now_ms, u32 interval_ms);

// --- progress-aware watchdog stall verdict ------------------------------------------------------------

// Bound host-only stalls discounted by the virtual title clocks, even if a driver call never returns,
// while letting productive compilation continue past arbitrary total wall times.
#define STALL_NO_PROGRESS_FAILSAFE_US  180000000ull // 180 s with zero shader/PSO completions
#define STALL_NO_BLOCKING_PROGRESS_US  300000000ull // 300 s with zero blocking shader/PSO progress
#define STALL_ITEM_MAX_US              900000000ull // 900 s max age for any single active stall item

struct StallClock {
    u64 now_us;
    u64 last_any_progress_us;
    u64 last_blocking_progress_us;
    u64 oldest_item_begin_us;
    u32 items;
};

enum StallVerdict : u32 {
    STALL_NONE,
    STALL_PRODUCTIVE,
    STALL_NO_PROGRESS,
    STALL_NO_BLOCKING_PROGRESS,
    STALL_ITEM_TOO_LONG,
};

StallVerdict shader_stall_verdict(const StallClock& c);
