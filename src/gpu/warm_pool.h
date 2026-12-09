// Desktop pipelines made in helper processes, to fill the pipeline store (gpu/pipeline_warmup.h,
// gpu/pipeline_store.h).
//
// The helpers are the same executable started again (`--warm-pipelines <list> <pipe>`, the pipe being an
// inherited handle: not the standard handles, which DLLs with a C runtime of their own may write to,
// garbling the replies). Each creates its D3D12 device as the title's process does (and its static
// samplers: gpu/static_samplers.h), reads the list (the shader cache folder to load programs from, the
// adapter, and per pipeline its programs, serialized root signature and, graphics pipelines, what their
// description is built from: gpu/graphics_pipeline.h, as the title's process builds it, so that the driver
// takes what the helper kept for the title's), then makes the pipelines it is handed one at a time over a
// pipe, replying to each, and ends when the pipe closes.
// The parent hands each helper a batch, then closes its pipe: a helper's end gives back what the
// compiler holds. Pipelines are handed out in list order to whichever helper is free, so the first in
// the list start first whatever their number.
//
// A helper silent for too long on one pipeline is stopped, and that pipeline reported hung; one that
// crashes reports its pipeline lost. Helpers run below normal priority and die with the parent (a job
// object). Pipelines are released as soon as they are made and kept: only the store's copy is wanted.

#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"
#include "gpu/graphics_pipeline.h"

struct WarmListEntry {
    u64 key;               // the pipeline's key in the pipeline store (its book entry or recipe ID)
    u64 program;           // the compute (or the vertex or mesh) program's key in the shader cache
    u32 code_size;         // its console code size
    const void* signature; // the serialized desktop root signature
    u32 signature_size;
    // Graphics pipelines (`fixed` set): what their description is built from.
    const PipelineFixedState* fixed;
    PipelineOutputs outputs;
    bool mesh;
    u64 pixel_program; // 0: none
    u32 pixel_code_size;
    // The rectangle list geometry shader of the vertex program (shader_rect_list_gs), for a vertex
    // pipeline drawn as rectangle lists; it can only be compiled where the shader workers run.
    const void* geometry;
    u32 geometry_size;
};

// Writes the list the helpers read: programs come from the shader cache under `cache_root` of
// `generation`, pipelines are made on the adapter `adapter` only. False if it can't be written.
bool warm_list_write(const wchar_t* path, const wchar_t* cache_root, u64 generation, LUID adapter,
                     const WarmListEntry* entries, u32 count);

// A list read back (the helpers' side). Entries point into `data`.
struct WarmList {
    u8* data;
    usize size;
    u64 generation;
    LUID adapter;
    u32 count;
    wchar_t root[MAX_PATH]; // the shader cache root
    u32* offsets;           // where each entry starts in `data`
};

// False if `path` isn't a whole list of this format.
bool warm_list_read(const wchar_t* path, WarmList* list);
void warm_list_free(WarmList* list);
// Entry `i` as it was written (`fixed`, `signature` and `geometry` point into the list).
void warm_list_entry(const WarmList& list, u32 i, WarmListEntry* out);

enum WarmStatus : u32 {
    WARM_MADE,
    WARM_NO_PROGRAM,    // a program isn't in the shader cache
    WARM_BAD_SIGNATURE, // the root signature isn't accepted
    WARM_FAILED,        // the pipeline isn't accepted
    WARM_LATER, // the device was lost or out of memory: no verdict (the helper ends; a new one goes on)
    WARM_LOST,            // the helper ended (crashed) while making it
    WARM_HUNG,            // the helper was silent too long while making it, and was stopped
    WARM_TOO_MUCH_MEMORY, // the helper exceeded compile_commit_limit while making it, and was stopped
};

struct WarmPool {
    const wchar_t* exe;  // this executable
    const wchar_t* list; // written by warm_list_write
    u32 count;           // entries in the list, handed out in list order
    u32 processes;       // helpers at once
    u32 helper_threads;  // worker threads per helper (0 or 1: single-threaded isolated; >1: multi-threaded)
    u32 batch;           // pipelines per helper
    u32 silence_ms;      // a helper silent this long on one pipeline (or starting) is stopped
    u64 commit_headroom; // no new helper while the system has less commit or RAM to spare (one still runs)
    // On the calling thread: an entry's outcome, with the driver's time over it.
    void (*done)(void* context, u32 entry, WarmStatus status, u32 ms);
    // On the calling thread, about every 100 ms and whenever its messages arrive; false stops early.
    bool (*tick)(void* context);
    void* context;
    u64 compile_commit_limit; // 0: no per-helper compile commit cap
    u32 recycle_ms; // 0: only recycle after `batch` pipelines; otherwise also recycle cleanly after this many ms of work
    // 0: terminate active helpers immediately when `tick` returns false; > 0: stop handing out new entries
    // and let in-flight compiles finish up to `stop_drain_ms` ms so helpers release their D3D12 device and
    // flush driver disk caches cleanly before exit.
    u32 stop_drain_ms;
    // On the calling thread: an entry previously reported WARM_MADE by a helper that later exited
    // uncleanly (terminated or crashed before a clean device release, so driver disk-cache entries may
    // not have flushed). Optional (nullptr: ignored).
    void (*unflushed)(void* context, u32 entry);
    bool dred; // pass --gpu-dred so the helper's device matches the parent's DRED setting
};

// Runs helpers until every entry has an outcome (or `tick` stops it). Returns false, logged, when no
// helper started; the entries left have no outcome then.
bool warm_pool_run(const WarmPool& pool);

// The helper: `list` and `pipe` (the handle's value) from the command line, on `device` (nullptr: none
// could be made) of driver `driver` (gpu_driver_fingerprint: the pipeline store it keeps what it makes
// in), with `threads` concurrent worker threads (1 = single-threaded). Returns the process exit code.
int warm_helper_main(const wchar_t* list, const wchar_t* pipe, ID3D12Device* device, u64 driver,
                     u32 threads = 1);
