// Before the title starts, warm dispatched compute pipelines and drawn graphics recipes from the
// pipeline book. Helpers (gpu/warm_pool.h) populate the driver-specific pipeline store. A kept blob
// with matching shader and signature digests can be reused across translator generations. The warm
// log records failures separately for each shader generation and driver.
//
// A pipeline is made from its program's DXIL in the current shader cache generation. A new translator
// build starts a generation with an empty cache (and a book carried over from the last one): programs
// the cache lacks are first translated in this process from the code store (gpu/code_store.h), on every
// shader worker, as the title's process would translate them later, and those built stay built for the
// title (DXIL can be reloaded after a shrink). Missing inputs are left to the title, as are programs
// still building when the warm-up stops seeing progress.
// Compute pipelines dispatched before come first and are never cut short, nor is translating their programs.
// Graphics pipelines get three minutes from there on (their programs too), and what is left of them goes to
// compute pipelines that were only created, then to graphics ones created next to drawn ones; the rest waits
// for the next run. Helper crashes, hangs
// and runaway compiles are isolated; a normal driver refusal is recorded as such, so later warm-ups skip
// it for that driver while the title's process stays free to make it on demand.
// After the last device reopen, remaining time goes to creating costly recorded pipelines on the
// title device itself. Admission and live retention are memory bounded even for --warm-all-pipelines.
//
// After a second a small native window shows the title in its caption, which set is being prepared
// (compute the game ran, graphics it drew, compute not yet run, graphics not yet drawn) and that
// set's count. The count resets when the set changes. Quick starts show nothing; closing the window
// still quits the title.

#pragma once

#include "common/types.h"

// Runs the warm-up (creating the desktop device and opening the shader cache first, as the title would
// on its first D3D12 call). Returns once it is done. `everything`: makes all the undrawn
// graphics recipes, and lets nothing wait for the next run. What is made when its window is closed is kept.
void pipeline_warmup_run(const wchar_t* display_name, const wchar_t* exe_path, bool everything);

// After the last device reopen, startup hands its unstarted and admission-deferred
// requests to the cold queue. Without startup preparation the queue gets the entire plan.
enum class ReplayResult;
u32 pipeline_replay_remaining();
ReplayResult pipeline_replay_next(u32 index);
