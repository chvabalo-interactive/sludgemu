// Translated console shader programs, built on worker threads and cached by program code and translation
// inputs, in memory and on disk (gpu/shader_cache). Compute programs are written as DXIL directly (the
// IR front end, shader/translate_ir.h, and the lowering, shader/dxil/dxil_from_ir.h); programs it doesn't
// handle yet, and other stages, are translated to HLSL and compiled by DXC. SLUDGE_SHADER_BACKEND=hlsl
// takes the HLSL path for everything; SLUDGE_DXIL_VALIDATE=1 has dxil.dll check every DXIL program.
//
// Programs are requested when pipelines are created and built in the background. A draw that needs a
// program not built yet waits for it (shader_program_wait): a console never skips a draw, and a frame
// missing one pass of a multi-pass effect looks broken, where a late frame only looks late. Waits are
// bounded by a budget of wall time (gpu/shader_schedule.h), as a title stalled for long takes itself
// for hung: past it, draws skip what isn't built, which is built urgently meanwhile. The workers also
// run other GPU jobs (desktop pipeline creation).
//
// Workers never wait for threads outside the pool, so waiting for them can't deadlock. Background
// work yields to the title and takes only part of the workers, so work a draw waits for always finds
// one (gpu/shader_schedule.h has the rules).

#pragma once

#include "common/types.h"
#include "gpu/gpu.h"
#include "gpu/shader_cache.h"
#include "shader/translate.h"

enum ShaderProgramState : u32 {
    PROGRAM_PENDING,
    PROGRAM_READY,
    PROGRAM_FAILED,
    PROGRAM_BUILDING,
    PROGRAM_TRANSLATED, // translated in the background; the compile waits for memory to run in
};

struct ProgramThen;

struct ShaderProgram {
    volatile u32 state;   // ShaderProgramState; READY/FAILED are final
    volatile long worker; // the job building it (gpu_job_worker), 0 while none
    ShaderStage stage;
    u64 key;
    u32 code_tag; // shader_code_tag of the code: how translated programs name themselves to the host

    ShaderBinary binary; // ready programs

    // The translation inputs, kept until the program is built and kept in the code store
    // (gpu/code_store.h): `code` is freed by the last of the two (code_refs counts them).
    u8* code;
    u32 code_size;
    ShaderInfo info;
    volatile long code_refs;
    // Its creation by a title is noted in the code store (or needs no note): 0 only for compute programs
    // the warm-up created from the store, until a title creates them too.
    volatile long store_noted;

    // A wait for it reached its deadline: later draws skip it until it's built rather than spend the
    // budget again on a build known to be long (set by waiting threads).
    volatile bool wait_ran_out;

    // Under the job lock (gpu/shader_programs.cpp):
    bool urgent;                   // a draw needs it: built first, at full speed
    bool urgent_queued;            // a job for it is in the urgent lane
    u32 blocked;                   // threads blocked on it: its compile starts whatever the memory
    TranslatedShader* translation; // PROGRAM_TRANSLATED: the HLSL to compile (DXIL builds never wait)
    u64 compile_cost;              // PROGRAM_TRANSLATED: the compile's estimated memory
    ProgramThen* then;             // jobs to queue once it's built (shader_program_then)
};

// Starts the workers, translating for `device`, which runs `target`, with the disk cache under
// `cache_root` (nullptr: none). Returns false if the shader compiler is missing.
bool shader_programs_init(ID3D12Device* device, const ShaderTarget& target, const wchar_t* cache_root);

// The program for `code` translated with `info`: an existing one, or a new one queued for building
// (and for keeping in the code store, in the background, where the disk cache is in use). Programs live until shutdown. Returns nullptr only when out of memory.
ShaderProgram* shader_program_get(const void* code, u32 code_size, const ShaderInfo& info);
// shader_program_get for a program read from the code store (the pipeline warm-up): its use isn't noted
// in the store (an entry only the warm-up reads ages out), until a title creates it too.
ShaderProgram* shader_program_get_stored(const void* code, u32 code_size, const ShaderInfo& info);

// How many programs have code tag `tag` (shader_code_tag; programs of the same code translated with
// different inputs share it), with the key of one of them in `*key` (0 if none). Walks every program: for
// reports, not for hot paths.
u32 shader_programs_of_code_tag(u32 tag, u64* key);

// A title thread's wait for what one draw needs (programs, its desktop pipeline), on the budget of
// gpu/shader_schedule.h. Not for worker threads (jobs use shader_program_then).
struct ShaderWait {
    u64 start_us;
    u64 deadline_us; // what's waited for is waited for until then; 0: the budget is spent, no waiting
};

// Microseconds on a monotonic clock.
u64 shader_wait_now_us();
// Starts a wait for a dispatch or a draw. Until shader_wait_end the thread counts as waiting: no
// background work starts meanwhile.
void shader_wait_begin(ShaderWait* wait, bool dispatch);
void shader_wait_end(ShaderWait* wait);

// A pipeline that GPU work is held back for (a queue holds a deferred dispatch until the pipeline is
// made, hle/d3d12/deferred_dispatch.h) stalls the title as a waiting thread does, a frame or two later:
// until shader_hold_end, the workers schedule as if a title thread waited. Once per pipeline held for.
void shader_hold_begin();
void shader_hold_end();
// Milliseconds until `deadline_us`, rounded up; 0 once it passed (or when it is 0).
u32 shader_wait_ms_left(u64 deadline_us);

enum ShaderWaitResult : u32 {
    SHADER_WAIT_READY,
    SHADER_WAIT_FAILED,
    SHADER_WAIT_LATE, // not built by the deadline; still being built, urgently
};

// Something needs `program` now: it's built ahead of the programs merely created, at full speed.
// Returns at once; cheap when asked again (draws skipping it ask on every frame).
void shader_program_hurry(ShaderProgram* program);
// Hurries `program` and waits until it is built or `deadline_us` passes (0: doesn't wait). Returns at
// once when it is final.
ShaderWaitResult shader_program_wait(ShaderProgram* program, u64 deadline_us);

// For jobs that need `program` built: queues `run(context)` as a background job (at `cost`, see
// gpu_job_queue_background), or with `urgent` as urgent compute work (`cost` its estimate, see
// gpu_job_queue), once it is (ready or failed) and returns true; false if it already is (or out of
// memory), and the caller goes on. Jobs never wait for programs on a worker: the worker might be what the
// program waits for.
bool shader_program_then(ShaderProgram* program, void (*run)(void* context), void* context, u64 cost = 0,
                         bool urgent = false);

// Recompiles a ready direct-DXIL program through the HLSL -> DXC (-O3) path into `*out` (caller owns
// `out->dxil` and must free it), and updates the disk shader cache on success so later runs load the
// DXC-compiled binary directly. Used when a GPU driver crashes compiling unoptimized direct DXIL.
bool shader_program_compile_hlsl(const ShaderProgram* program, ShaderBinary* out);

// The geometry shader drawing console rectangle lists: each triangle of three rectangle corners
// becomes the whole rectangle, for vertex shaders exporting `param_mask`. Compiled on first use and
// kept; nullptr (logged) if it can't be.
const D3D12_SHADER_BYTECODE* shader_rect_list_gs(u32 param_mask);

// Runs `job(context)` on a worker thread: urgent jobs (something waits for them) first, at full speed,
// compute work ahead of `graphics` work (draws skip what isn't built, dispatches never do);
// background jobs in the order of `cost` (as programs are: their code size, plus
// SHADER_GRAPHICS_COST_CLASS for jobs only draws need; 0 for quick ones, which go first), with
// SHADER_COST_SLOW for jobs known to take a second or more (gpu/shader_schedule.h). False (logged) if
// the queue is full; the job won't run.
// `estimate`: how long an urgent compute job is expected to take (any unit; the longest start first).
bool gpu_job_queue(void (*job)(void* context), void* context, bool graphics = false, u64 estimate = 0);
bool gpu_job_queue_background(void (*job)(void* context), void* context, u64 cost = 0);

// What the workers may use (after shader_programs_init).
struct ShaderSchedule;
ShaderSchedule shader_programs_schedule();

// The job the calling worker runs (nonzero), or 0 for threads outside the pool.
u32 gpu_job_worker();
// Something waits for `job` (from gpu_job_worker): if it is a background job still running, its
// worker runs at full speed until the job ends.
void gpu_job_hurry(u32 job);
