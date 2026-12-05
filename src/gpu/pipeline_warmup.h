// The pipeline warm-up: before the title starts, the desktop pipelines of the pipeline book
// (gpu/pipeline_book.h) that the driver doesn't have cached yet are made in helper processes
// (gpu/warm_pool.h), so that the title's dispatches don't wait minutes for the driver on a cold cache,
// and its draws aren't skipped while their pipelines compile. Compute pipelines first, then graphics
// pipelines (the book's recipes, in the order first drawn), described as the title's process describes
// them (gpu/graphics_pipeline.h).
//
// What counts as cached is what the helpers made for the current driver: the warm log records them per
// driver fingerprint (the shader cache generation, the adapter's model, the driver version, this
// executable's path, the static sampler list of gpu/static_samplers.h), so a driver update makes them all
// again, while a run on the same driver makes only what the book gained since (pipelines the title's
// process makes count as made too: the warm log stays open for the run).
// A pipeline is made from its program's DXIL in the current shader cache generation. A new translator
// build starts a generation with an empty cache (and a book carried over from the last one): programs
// the cache lacks are first translated in this process from the code store (gpu/code_store.h), on every
// shader worker, as the title's process would translate them later, and those built stay built for the
// title (their DXIL stays in memory for the run, as the title's own programs' does). Entries whose
// program is in neither are skipped (the title translates it when it creates it), as are those whose
// program isn't built after three minutes without any finishing (it goes on building for the title).
// Compute pipelines dispatched before come first, then the longest the driver took over; graphics
// pipelines get the time left (their programs too: translating compute programs is never cut short,
// graphics ones are), the rest waiting for the next run. A helper that fails,
// crashes or hangs (silent for three minutes) on a pipeline puts it on the bad list: never tried again
// for this driver. Nothing here stops the title from starting: failures are logged and the title starts.
//
// Progress shows in a small window of ours ("<title> - translating shaders 12/80", then "<title> -
// preparing shaders 123/890"), from a second into the warm-up on (quick ones show nothing); closing it
// quits, as closing the title's window would.

#pragma once

#include "common/types.h"

// Runs the warm-up (creating the desktop device and opening the shader cache first, as the title would
// on its first D3D12 call). Returns once it is done.
void pipeline_warmup_run(const wchar_t* display_name, const wchar_t* exe_path);
