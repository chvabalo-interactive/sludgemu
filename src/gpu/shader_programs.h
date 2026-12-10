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

    ShaderBinary binary; // ready programs (dxil null after a shrink: see binary_lock)
    SRWLOCK binary_lock; // binary.dxil: shared while pipeline creations read it, exclusive to let go or reload
    bool stored;         // binary is in the disk cache: dxil may be let go and reloaded
    bool dxil_interned;  // binary.dxil is heap memory owned by the DXIL intern table (never a pack pointer)
    volatile s64 last_use_ms; // last pipeline creation needing the DXIL (GetTickCount64)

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
void shader_programs_memory_usage(u32* count, u64* owned_dxil_bytes, u64* borrowed_dxil_bytes,
                                  u64* code_bytes);

// A title thread's wait for what one draw needs (programs, its desktop pipeline), on the budget of
// gpu/shader_schedule.h. Not for worker threads (jobs use shader_program_then).
struct ShaderWait {
    u64 start_us;
    u64 deadline_us; // what's waited for is waited for until then; 0: the budget is spent, no waiting
};

// Microseconds on a monotonic clock.
u64 shader_wait_now_us();
// Starts a wait for a dispatch or a draw, within the wait budget (gpu/shader_schedule.h).
// Locks the program's binary for a pipeline creation and returns it, reloading its DXIL from the
// disk cache when a shrink let it go (nullptr when it must be rebuilt: the caller retries as for
// out-of-memory). Pairs with shader_program_binary_unlock; the lock is held on return either way.
const ShaderBinary* shader_program_binary_lock(ShaderProgram* p);
void shader_program_binary_unlock(ShaderProgram* p);
// Lets go of retained DXIL of every ready program whose binary is on disk (post-warmup shrink):
// variant creation reloads it from the cache on demand, with no translation repeated.
void shader_programs_shrink_dxil();
// Lets go of one program's retained DXIL (the shrink sweep's unit): intern-owned heap payloads are
// reference-released, sole-owned heap payloads freed, and pack-borrowed pointers (dxil_borrowed)
// only dropped — they lie in the mapped programs.pack and must never reach free(). Returns the
// heap bytes actually freed; *had_dxil (when given) reports whether a payload was let go.
u64 shader_program_release_dxil(ShaderProgram* p, bool* had_dxil);
void shader_wait_begin(ShaderWait* wait, bool dispatch);
void shader_wait_end(ShaderWait* wait);

// A pipeline that GPU work is held back for (a queue holds a deferred dispatch until the pipeline is
// made, hle/d3d12/deferred_dispatch.h) stalls the title as a waiting thread does, a frame or two later:
// until shader_hold_end, the workers schedule as if a title thread waited. Once per pipeline held for.
void shader_hold_begin();
void shader_hold_end();
// Tracks urgent in-flight desktop PSO compiles and compile completion progress for scoped watchdog
// mitigation (only active while a title thread or GPU queue is genuinely stalled on shader/PSO work).
void shader_urgent_pso_begin();
void shader_urgent_pso_end();
void shader_compile_progress();
bool shader_translation_stall_active();
// Milliseconds until `deadline_us`, rounded up; 0 once it passed (or when it is 0).
u32 shader_wait_ms_left(u64 deadline_us);

enum ShaderWaitResult : u32 {
    SHADER_WAIT_READY,
    SHADER_WAIT_FAILED,
    SHADER_WAIT_LATE, // not built by the deadline; still being built, urgently
};

// Something needs `program` now: it's requested, built ahead of the programs merely created.
// Returns at once; cheap when asked again (draws skipping it ask on every frame).
void shader_program_hurry(ShaderProgram* program);
// Hurries `program` and waits until it is built or `deadline_us` passes (0: doesn't wait). Returns at
// once when it is final.
ShaderWaitResult shader_program_wait(ShaderProgram* program, u64 deadline_us);

// For jobs that need `program` built: queues `run(context)` at the front of the queued work (it carries
// on with a job taken in order) once it is (ready or failed) and returns true; false if it already is
// (or out of memory), and the caller goes on. Jobs never wait for programs on a worker: the worker might
// be what the program waits for.
bool shader_program_then(ShaderProgram* program, void (*run)(void* context), void* context);

// Recompiles a ready direct-DXIL program through the HLSL -> DXC (-O3) path into `*out` (caller owns
// `out->dxil` and must free it), and updates the disk shader cache on success so later runs load the
// DXC-compiled binary directly. Used when a GPU driver crashes compiling unoptimized direct DXIL.
bool shader_program_compile_hlsl(const ShaderProgram* program, ShaderBinary* out);

// The geometry shader drawing console rectangle lists: each triangle of three rectangle corners
// becomes the whole rectangle, for vertex shaders exporting `param_mask`. Compiled on first use and
// kept; nullptr (logged) if it can't be.
const D3D12_SHADER_BYTECODE* shader_rect_list_gs(u32 param_mask);

// Runs `job(context)` on a worker thread: requested jobs (something waits for them) before queued ones
// (nothing does yet), each in the order queued (gpu/shader_schedule.h). False (logged) if the queue is
// full; the job won't run.
bool gpu_job_queue(void (*job)(void* context), void* context);
bool gpu_job_queue_background(void (*job)(void* context), void* context);

// What the workers may use (after shader_programs_init).
struct ShaderSchedule;
ShaderSchedule shader_programs_schedule();

// The job the calling worker runs (nonzero), or 0 for threads outside the pool.
u32 gpu_job_worker();
