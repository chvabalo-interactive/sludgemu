#pragma once

#include "gpu/gpu.h"
#include "gpu/page_tables.h"

// GPU access to title memory in place, for what the CPU must see as the GPU writes it.
//
// The GPU reaches title memory through its page tables (gpu/page_tables.h). Small values the CPU polls
// while the GPU writes them (fence values, counters written at the end of work) are also written
// through windows: desktop buffers placed on heaps opened over the host pages, so the GPU writes the
// same RAM the title's CPU reads. Physical memory has one window per chunk, open for the rest of
// the run once the GPU first reaches the chunk. Other GPU-visible memory gets windows over the parts
// the GPU uses (opening a heap pins its pages), which close when the title remaps or releases that
// memory. Desktop addresses handed out stay valid that long, however long a recorded command list
// or a descriptor keeps them.

void gpu_window_init();

// Translates title GPU addresses [address, address + size) to a window over title memory. Fails
// (logged) if the range isn't mapped or isn't inside one block of title memory. Frames mapped there that
// nothing has written yet get system memory (and may form a block then).
bool gpu_window_translate(u64 address, u64 size, GpuAddress* out);

// The same, but a range that isn't inside one block fails quietly: for callers with another way
// to reach such memory. Frames nothing has written yet are bound to system memory only with `bind`;
// otherwise they are in no block, and a range holding one fails.
bool gpu_translate_contiguous(u64 address, u64 size, bool bind, GpuAddress* out);

// The same, but physical memory is reached only through a chunk window already open: for callers that
// can read title memory themselves rather than pin a whole chunk for the GPU.
bool gpu_translate_open(u64 address, u64 size, GpuAddress* out);

// Maximum number of 256 MiB physical chunk windows that fl=0x3 alias routing may open (guards WDDM
// shared GPU memory on 16 GiB hosts; chunks already open always have 0 MiB incremental cost).
#define GPU_ALIAS_CHUNK_WINDOW_CAP 8u

bool gpu_window_chunk_open(u32 chunk);
u32 gpu_window_chunk_count();

// Translates a placeholder range whose frames are already bound and contiguous in one physical chunk
// directly through that chunk's linear window, WITHOUT calling mem_prepare() or binding unbound frames.
// Opens the chunk window only if `allow_open_chunk` is true and gpu_window_chunk_count() < cap.
bool gpu_translate_bound_physical(u64 address, u64 size, bool allow_open_chunk, GpuAddress* out);

// The window translation already made for `address`, without making one: false if there is none.
bool gpu_window_find(u64 address, GpuAddress* out);

// Like gpu_window_find, also returning the window's [base, end) span so callers can cache the span across
// slots until gpu_window_generation() changes. When `!out->permanent` (a private window), `out->buffer` is
// AddRef'd and the caller must Release it; permanent physical chunk windows need no AddRef/Release.
bool gpu_window_find_span(u64 address, GpuAddress* out, u64* base_out, u64* end_out);

// Whether any existing window translation overlaps [address, address + size).
bool gpu_window_overlaps(u64 address, u64 size);

// Bytes of title memory the GPU sees through heaps opened over it (memory reports): physical memory
// chunks, other blocks, and windows over other blocks replaced by larger ones but kept (see
// gpu_window.cpp).
void gpu_window_usage(u64* chunks, u64* blocks, u64* replaced);
void gpu_window_replaced_stats(u32* count, u64* lazy_bytes, u64* nonlazy_bytes);

// Changes whenever title mappings under translated addresses change (never 0): views made of
// addresses translated before a change may show memory the title no longer maps there.
u32 gpu_window_generation();
