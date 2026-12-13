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

// Ownership: every private (own-heap) window result carries the caller's own reference, taken under
// the lock on the exact window returned (no borrowed-private mode anywhere); Release it if
// !permanent once consumed (segment/cache/record transfer or escaped retention). Permanent chunk
// windows are borrowed and need no release.
//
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
// For a private (own-heap) window the result's buffer is AddRef'd for the caller (release it when
// done unless permanent); permanent chunk windows need no release. This closes the borrowed-after-
// snapshot race the snapshot-only lookup had. When `escaped_out` is non-null, it reports whether
// the returned window is already permanent or marked escaped (skipping a redundant escape call).
bool gpu_window_find(u64 address, GpuAddress* out, bool* escaped_out = nullptr);

// VA-only publication escape (cohort B): the private window returned is marked "escaped" so its
// baseline reference is retained until the title remaps/releases the memory (current behavior),
// instead of being retired when a larger window replaces the translation. For sites that bake the
// desktop address into persistent state that cannot hold a segment reference (raw CBV descriptor
// heaps, stream-out targets, coherent/immediate writes on internal lists, title-visible VA queries).
// translate() with the escaped disposition decided atomically (same lock acquisition) on the exact
// private window returned, including its first creation or a replacement race: the window is marked
// escaped and `out` carries the caller's own reference (Release it if !permanent once the desktop
// address is encoded; the escaped baseline keeps the window mapped). Permanent (chunk) windows are
// returned lockless and unleased, as before.
bool gpu_window_translate_escaped(u64 address, u64 size, bool bind, GpuAddress* out);

// Consumes ONE caller-owned reference on a private window buffer (from gpu_window_find/find_span or
// a cache entry holding such a reference, with the window span [base,end)) and marks that window
// escaped as above; if the window was already replaced and its baseline reference retired, the
// caller's reference is transferred into the escaped-retained set instead of being released. The
// caller must not release the reference after this call. No-op for permanent/null buffers (no
// reference is held for those; pass only refs from find/find_span/cache entries).
void gpu_window_escape_buffer(ID3D12Resource* buffer, u64 base, u64 end);

// Like gpu_window_find, also returning the window's [base, end) span so callers can cache the span across
// slots until gpu_window_generation() changes. When `!out->permanent` (a private window), `out->buffer` is
// AddRef'd and the caller must Release it; permanent physical chunk windows need no AddRef/Release.
// When `escaped_out` is non-null, it reports whether the window is already permanent or marked escaped.
bool gpu_window_find_span(u64 address, GpuAddress* out, u64* base_out, u64* end_out,
                          bool* escaped_out = nullptr);

// Whether any existing window translation overlaps [address, address + size).
bool gpu_window_overlaps(u64 address, u64 size);

// Bytes of title memory the GPU sees through heaps opened over it (memory reports): physical memory
// chunks, other blocks, and windows over other blocks replaced by larger ones but kept (see
// gpu_window.cpp).
void gpu_window_usage(u64* chunks, u64* blocks, u64* replaced);
void gpu_window_replaced_stats(u32* count, u64* lazy_bytes, u64* nonlazy_bytes);
// Takes the [base, end) spans of windows removed since the last take (flat pairs, caller frees).
// The page tables drain these at flush to re-mark directory pages whose entries still name the
// removed windows' views. Lock order: callers hold the page-tables lock, this takes the windows lock.
bool gpu_window_take_removed_spans(u64** out_spans, u32* out_count);

// Whether any removed spans await draining (flush trigger; same lock order as the take).
bool gpu_window_removed_pending();

// Changes whenever title mappings under translated addresses change (never 0): views made of
// addresses translated before a change may show memory the title no longer maps there.
u32 gpu_window_generation();
