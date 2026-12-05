// Memory admission for desktop pipeline compiles in this process.
//
// The driver's compiler takes up to about a gigabyte for one of the largest pipelines, and pipelines are
// made on several worker threads at once (background builders, and burst workers while the title waits).
// On a cold cache that ran the system down to about 2 GB of free RAM: pipeline creation then failed with
// E_OUTOFMEMORY, and the driver itself crashed inside its compiler. So a compile starts only while the
// RAM left after a reserve for the compiles already running stays above a floor; one that doesn't fit
// waits (it is deferred, never failed) until a running compile ends or memory frees up. One compile may
// always run, so nothing starves; compiles something waits for (a draw, a dispatch) go before those made
// ahead. A draw waiting on a deferred compile keeps its normal wait budget: it waits on the variant, not
// on the admission.
//
// A compile the driver still refuses for want of memory is tried again (pipeline_compile_wait_after_oom)
// a few times before it counts as failed.

#pragma once

#include "common/types.h"

// RAM kept free for everything else (the title, the system) while compiles run.
#define PIPELINE_COMPILE_FLOOR GiB(3)
// What one running compile is assumed to take. Fixed: the driver frees its compiler's memory before
// returning, so commit measured around the call shows nothing of the peak, and compiles overlap.
#define PIPELINE_COMPILE_RESERVE GiB(1)
// Attempts after a compile the driver refused with E_OUTOFMEMORY.
#define PIPELINE_COMPILE_OOM_RETRIES 3

// The decision: whether a compile may start with `available` bytes of RAM free and `running` compiles
// under way. `wanted`: something waits for this one; `others_wanted`: other compiles something waits for
// are deferred (those made ahead yield to them).
bool pipeline_compile_admissible(u64 available, u32 running, u64 reserve, u64 floor, bool wanted,
                                 u32 others_wanted);

// Blocks until a compile may start, then counts it as running. `wanted(context)` says whether something
// waits for it now (asked again while it waits; nullptr: never).
void pipeline_compile_begin(bool (*wanted)(void* context), void* context);
// The compile counted by pipeline_compile_begin ended.
void pipeline_compile_end();

// After the driver refused a compile with E_OUTOFMEMORY (not counted as running any more): waits a short
// delay, then until another compile ends or memory frees up, a few seconds at most. `final`: no retry
// follows (only counted).
void pipeline_compile_out_of_memory(bool final);
void pipeline_compile_wait_after_oom();
