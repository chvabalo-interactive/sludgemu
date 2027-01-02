// Memory admission for desktop pipeline compiles in this process.
//
// The driver's compiler takes up to about a gigabyte for one of the largest compute pipelines, and pipelines
// are made on several worker threads at once (background builders, and burst workers while the title waits).
// On a cold cache that ran the system down to about 2 GB of free RAM: pipeline creation then failed with
// E_OUTOFMEMORY, and the driver itself crashed inside its compiler. So a compile starts only while the
// commit and physical memory left after reserving for it and running jobs stay above a floor; one that doesn't fit
// waits (it is deferred, never failed) until a running compile ends or memory frees up. One compile may
// always run, so nothing starves; compiles something waits for (a draw, a dispatch) go before those made
// ahead. Compiles queues hold work back for (deferred dispatches: the title's GPU work stands still until
// they are made) are ranked by when the hold began, and one older than every such compile running starts
// whatever runs besides: the oldest hold is the front of a queue, and compiles of later holds, or made
// ahead, which take many seconds each, never keep it waiting. A draw waiting on a deferred compile keeps
// its normal wait budget: it waits on the variant, not on the admission.
//
// A compile the driver still refuses for want of memory is tried again (pipeline_compile_wait_after_oom)
// a few times before it counts as failed.

#pragma once

#include "common/types.h"

// Memory kept free for everything else (the title, the system) while compiles run: less of it for what the
// title waits for. A title in play may leave less than the floor for compiles made ahead all along: its
// draws' compiles would run one at a time then, each draw given up on before its turn came.
#define PIPELINE_COMPILE_FLOOR        GiB(2)
#define PIPELINE_COMPILE_FLOOR_WANTED GiB(1)
// What a compile is assumed to take at most.
#define PIPELINE_COMPILE_RESERVE GiB(1)
// Attempts after a compile the driver refused with E_OUTOFMEMORY.
#define PIPELINE_COMPILE_OOM_RETRIES 3

// How much a compile is waited for.
enum CompilePriority : u32 {
    COMPILE_AHEAD = 0,  // made ahead: nothing waits for it yet
    COMPILE_WANTED = 1, // a draw or dispatch waits for it
    COMPILE_HELD = 2,   // a queue holds its work back for it
};

// No COMPILE_HELD compile runs (as the oldest rank running).
#define PIPELINE_NO_HELD_RANK (~0ull)

// What the compile of a pipeline with `dxil_bytes` of programs is assumed to take. Graphics pipelines' peaks
// grow with their programs (1.5 MiB per KiB at most, over thousands measured with one driver: twice that
// leaves room for others); compute ones' don't (small programs may take a gigabyte): the whole reserve.
u64 pipeline_compile_reserve(bool compute, u64 dxil_bytes);

inline u64 pipeline_compile_available(u64 commit, u64 physical) {
    return commit < physical ? commit : physical;
}

// D3D12 gives no per-object resident size. A large compute PSO holds most of a MiB of
// code, whereas its cached blob can be only a key. Charge at least that unit per slot.
inline u32 pipeline_retention_slots(u64 budget, u64 commit, u64 physical) {
    u64 available = pipeline_compile_available(commit, physical);
    if (available <= PIPELINE_COMPILE_FLOOR)
        return 0;
    u64 room = available - PIPELINE_COMPILE_FLOOR;
    return (u32)((room < budget ? room : budget) / MiB(1));
}

// Whether `available` bytes leave the floor for `priority` after `reserved` bytes for the compiles
// running and `reserve` for one more.
bool pipeline_compile_fits(u64 available, u64 reserved, u64 reserve, u32 priority);

// The decision: whether a compile of `priority` (`rank`: for COMPILE_HELD, when its hold began; smaller is
// older) taking `reserve` may start with `available` bytes free, `running` compiles under way
// (`reserved` bytes for them together), `others_wanted`
// other compiles something waits for deferred (those made ahead yield to them), `oldest_held` the rank of
// the oldest COMPILE_HELD compile running (PIPELINE_NO_HELD_RANK if none), `past_memory` compiles
// running that started past the memory check, and `blocking_stall` whether a title wait/hold/urgent
// compile is currently active (when true, COMPILE_AHEAD may not claim the guaranteed running==0 slot).
bool pipeline_compile_admissible(u64 available, u32 running, u64 reserved, u64 reserve, u32 priority,
                                 u64 rank, u32 others_wanted, u64 oldest_held, u32 past_memory,
                                 bool blocking_stall = false);

// Adaptive per-class compile memory reserve estimator (pure/testable).
enum PipelineReserveClass : u32 {
    PIPELINE_CLASS_CS_SMALL = 0,  // compute < 128 KiB DXIL
    PIPELINE_CLASS_GFX_SMALL = 1, // graphics/mesh < 32 KiB DXIL
    PIPELINE_CLASS_GFX_MED = 2,   // graphics/mesh 32..128 KiB DXIL
    PIPELINE_CLASS_GFX_LARGE = 3, // graphics/mesh >= 128 KiB DXIL
    PIPELINE_CLASS_COUNT = 4,
};
#define PIPELINE_RESERVE_RING            64u
#define PIPELINE_RESERVE_WARMUP          4u
#define PIPELINE_RESERVE_MAX_SAMPLE_CONC 4u
#define PIPELINE_RESERVE_MIN             MiB(64)

struct PipelineReserveEstimator {
    u64 samples[PIPELINE_CLASS_COUNT][PIPELINE_RESERVE_RING];
    u32 count[PIPELINE_CLASS_COUNT];
    u32 head[PIPELINE_CLASS_COUNT];
};

// Returns PIPELINE_CLASS_COUNT for unlearned classes (compute >= 128 KiB DXIL).
u32 pipeline_reserve_class(bool compute, u64 dxil_bytes);
bool pipeline_reserve_sample_usable(u32 max_concurrent, u32 samples, u64 begin, u64 peak,
                                    u32 ended_during = 0);
void pipeline_reserve_observe(PipelineReserveEstimator* e, u32 cls, u64 peak_delta_bytes);
void pipeline_reserve_reset(PipelineReserveEstimator* e);
u64 pipeline_reserve_estimate(const PipelineReserveEstimator* e, bool compute, u64 dxil_bytes);

// Process-wide adaptive reserve (honors SLUDGE_PSO_ADAPTIVE_RESERVE=0).
u64 pipeline_compile_estimate(bool compute, u64 dxil_bytes);

// Optional work has no progress guarantee: it must leave the background floor
// intact even when the last running compiler exits. Never queues a waiter.
bool pipeline_compile_try_background(u64 reserve);
// Blocks until a compile taking `reserve` may start, then counts it as running. `priority(context, &rank)`
// says how much it is waited for now, and for COMPILE_HELD its rank (asked again while it waits; nullptr:
// COMPILE_AHEAD). `cls` identifies the adaptive reserve class (PIPELINE_CLASS_COUNT to skip learning).
void pipeline_compile_begin(u64 reserve, u32 (*priority)(void* context, u64* rank), void* context,
                            u32 cls = PIPELINE_CLASS_COUNT);
// The compile counted by pipeline_compile_begin with `reserve` ended. `driver_ms`: measured driver time.
// `learn`: false for cached hits, failed compiles, or early exits so they do not skew adaptive reserves.
void pipeline_compile_end(u64 reserve, u32 driver_ms = 0, bool learn = true);

// After the driver refused a compile with E_OUTOFMEMORY (not counted as running any more): waits a short
// delay, then until another compile ends or memory frees up, a few seconds at most. `final`: no retry
// follows (only counted).
void pipeline_compile_out_of_memory(bool final);
void pipeline_compile_wait_after_oom();
