// Memory admission for desktop pipeline compiles in this process.
//
// The driver's compiler takes up to about a gigabyte for one of the largest pipelines, and pipelines are
// made on several worker threads at once (background builders, and burst workers while the title waits).
// On a cold cache that ran the system down to about 2 GB of free RAM: pipeline creation then failed with
// E_OUTOFMEMORY, and the driver itself crashed inside its compiler. So a compile starts only while the
// RAM left after a reserve for the compiles already running stays above a floor; one that doesn't fit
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

// RAM and commit kept free for everything else (the title, the system) while compiles run.
#define PIPELINE_COMPILE_FLOOR GiB(3)
// What one running compile is assumed to take. Fixed: the driver frees its compiler's memory before
// returning, so commit measured around the call shows nothing of the peak, and compiles overlap.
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

// Whether `available` bytes of memory free (RAM or commit, the lesser) leave the floor after the reserves
// of `running` compiles and one more.
bool pipeline_compile_fits(u64 available, u32 running, u64 reserve, u64 floor);

// The decision: whether a compile of `priority` (`rank`: for COMPILE_HELD, when its hold began; smaller is
// older) may start with `available` bytes of memory free, `running` compiles under way, `others_wanted`
// other compiles something waits for deferred (those made ahead yield to them), `oldest_held` the rank of
// the oldest COMPILE_HELD compile running (PIPELINE_NO_HELD_RANK if none) and `past_memory` compiles
// running that started past the memory check. A held compile older than every held one running starts
// whatever the memory, but one at a time: each such compile takes the driver's compiler memory too, and
// several at once ran the system out of commit.
bool pipeline_compile_admissible(u64 available, u32 running, u64 reserve, u64 floor, u32 priority, u64 rank,
                                 u32 others_wanted, u64 oldest_held, u32 past_memory);

// Blocks until a compile may start, then counts it as running. `priority(context, &rank)` says how much it
// is waited for now, and for COMPILE_HELD its rank (asked again while it waits; nullptr: COMPILE_AHEAD).
void pipeline_compile_begin(u32 (*priority)(void* context, u64* rank), void* context);
// The compile counted by pipeline_compile_begin ended.
void pipeline_compile_end();

// After the driver refused a compile with E_OUTOFMEMORY (not counted as running any more): waits a short
// delay, then until another compile ends or memory frees up, a few seconds at most. `final`: no retry
// follows (only counted).
void pipeline_compile_out_of_memory(bool final);
void pipeline_compile_wait_after_oom();
