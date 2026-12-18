#pragma once

#include "core/memory.h"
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
// Granule a new window covers around an access (window_extent, gpu_window.cpp): physical memory
// is seen per page, lazily-committed ranges in their commit granules (the shared
// LAZY_COMMIT_GRANULE for GPU-local sections, 8 MiB for coherent ones), everything else in
// 64 MiB blocks. Unit-tested in tests/memory_test.cpp.
#define WINDOW_GRANULE MiB(64)
inline u64 gpu_window_granule(bool linear, bool has_range, u32 range_flags) {
    if (linear)
        return MEM_PAGE_SIZE;
    if (has_range && (range_flags & MEM_RANGE_LAZY))
        return (range_flags & MEM_RANGE_GPU_LOCAL) ? LAZY_COMMIT_GRANULE : MiB(8);
    return WINDOW_GRANULE;
}

// Geometric growth when a lazy GPU-local private window merges with an existing window: avoids
// quadratic 1 -> 2 -> ... -> N MiB overlapping heaps (which stay pinned by persistent descriptors)
// while keeping unmerged 1 MiB lazy windows small. Below WINDOW_GRANULE, merges double up to
// WINDOW_GRANULE; once a window crosses WINDOW_GRANULE, merges step by WINDOW_LARGE_STEP so pools
// past 64 MiB don't revert to linear 1 MiB orphans. Unit-tested in tests/memory_test.cpp.
#define WINDOW_LARGE_STEP MiB(16)

// ALIGN_UP that saturates at the largest aligned value instead of wrapping (alignment is a granule
// quantum, a power of two, as ALIGN_UP itself requires).
inline u64 gpu_window_align_up(u64 value, u64 alignment) {
    if (!alignment)
        return value;
    const u64 max_aligned = ~0ull & ~(alignment - 1);
    return value > max_aligned ? max_aligned : ALIGN_UP(value, alignment);
}

// Saturating add for growth targets far beyond any real window: wraps would shrink the span.
inline u64 gpu_window_add_saturating(u64 a, u64 b) {
    return a > ~0ull - b ? ~0ull : a + b;
}
inline void gpu_window_merge_grow(u64* lo_io, u64* hi_io, u64 orig_lo, u64 orig_hi, u64 max_replaced,
                                  u64 granule, u64 block_base, u64 block_end) {
    if (!lo_io || !hi_io || !max_replaced || !granule)
        return;
    u64 lo = *lo_io;
    u64 hi = *hi_io;
    if (lo >= hi)
        return;
    u64 span = hi - lo;
    if (span <= max_replaced)
        return;
    u64 target;
    if (max_replaced < WINDOW_GRANULE / 2) {
        target = gpu_window_align_up(max_replaced * 2, granule);
        if (target > WINDOW_GRANULE)
            target = WINDOW_GRANULE;
    } else if (span <= WINDOW_GRANULE) {
        target = WINDOW_GRANULE;
    } else {
        u64 next = gpu_window_add_saturating(max_replaced, WINDOW_LARGE_STEP);
        u64 min_next = gpu_window_add_saturating(span, WINDOW_LARGE_STEP / 2);
        target = gpu_window_align_up(next > min_next ? next : min_next, granule);
    }
    if (target <= span)
        return;
    u64 add = target - span;
    bool grew_up = !(hi > orig_hi && lo == orig_lo);
    if (grew_up) {
        u64 room = block_end > hi ? block_end - hi : 0;
        hi += add < room ? add : room;
    } else {
        u64 room = lo > block_base ? lo - block_base : 0;
        lo -= add < room ? add : room;
    }
    *lo_io = lo;
    *hi_io = hi;
}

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

// The chunk window over the physical frame at host address `host`, without opening one, translating or
// recording anything: false unless the frame is in a chunk whose window is already open. The result is
// permanent (the window lives for the process); offset/desktop_address/available start at `host`.
bool gpu_window_open_frame(void* host, GpuAddress* out);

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

// A GPU-accessible window over a single 64 KiB physical frame (`host`: its address in the linear
// physical view, `fallback_va`: a CPU-accessible title VA for the capture-tool mirror fallback). Its chunk's
// 256 MiB window where one is open, or where the frame shows at one address only (`aliased` false: opened
// now, it stays; `out->permanent`). An aliased frame otherwise gets a 64 KiB heap of its own
// (`out->permanent` false: the caller owns `out->buffer` and releases it once retired).
bool gpu_window_physical_page(void* host, u64 fallback_va, bool aliased, GpuAddress* out);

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
