#include "gpu/gpu_window.h"

#include <intrin.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "core/memory.h"

// Translations: title address ranges the GPU reaches through a window, sorted by title address and
// never overlapping. Dropping one frees nothing: windows live on their own terms (see below).
struct Window {
    u64 base;
    u64 end;
    u64 desktop_address; // of `base`
    ID3D12Resource* buffer;
    u64 buffer_offset; // of `base` in `buffer`
    bool own_heap;     // a window over memory outside physical memory (see PrivateWindow)
    bool escaped;      // VA published VA-only/persistently: baseline ref kept until mapping change
};

// Windows over title memory outside physical memory (GPU-visible allocations) each have a heap of
// their own, which pins their pages. When the GPU reaches more of an allocation, a larger window
// replaces the translation, but the old window stays open: recorded command lists and descriptors
// may still use its addresses. All of them close when the title remaps or releases their memory.
struct PrivateWindow {
    u64 base;
    u64 end;
    ID3D12Resource* buffer;
    bool escaped; // only escaped windows are kept here; see keep_replaced
};

struct WindowList {
    Window* entries;
    u32 count;
    u32 capacity;
};

struct WindowSnapshot {
    u32 count;
    u64 seq;
    WindowSnapshot* retired_next;
    Window entries[1]; // sorted by base, non-overlapping
};

static struct {
    WindowList list;
    PrivateWindow* replaced; // private windows no translation uses any more
    u32 replaced_count;
    u32 replaced_capacity;
    SRWLOCK lock;
    WindowSnapshot* retired_head;
    u64 snap_seq;
    u64* removed_spans; // [base, end) pairs of windows removed since the last take (directory drain)
    u32 removed_count;
    u32 removed_capacity;
    volatile long removed_pending;
} g_windows = {{nullptr, 0, 0}, nullptr, 0, 0, SRWLOCK_INIT, nullptr, 0, nullptr, 0, 0, 0};

// Readers find windows in the published snapshot without the lock or per-call atomic fences: each thread
// claims one cache-line-padded reader slot once and increments/decrements its own `depth` with a compiler
// barrier only. Writers swap `g_windows_snap` and call `FlushProcessWriteBuffers()` before scanning `depth`
// across all slots, guaranteeing any reader holding an older snapshot has published `depth > 0` and any
// reader starting after the flush observes the new snapshot. Threads beyond the 256-slot table fall back
// to an atomic overflow counter.
#define WINDOW_SNAP_READER_SLOTS 256u
#define WINDOW_SNAP_OVERFLOW     (~0u)
struct alignas(64) WindowSnapReaderSlot {
    volatile long tid;   // 0: unclaimed, else GetCurrentThreadId()
    volatile long depth; // > 0 while owning thread reads g_windows_snap
    u64 last_seq;        // ABA-safe WindowSnapshot::seq for 1-entry MRU window cache
    u64 last_base;
    u64 last_end;
    u32 last_index;
};
alignas(64) static const WindowSnapshot* volatile g_windows_snap = nullptr;
static WindowSnapReaderSlot g_snap_readers[WINDOW_SNAP_READER_SLOTS];
alignas(64) static volatile long g_snap_overflow = 0;

static inline u32 snap_slot_for_thread() {
    long tid = (long)GetCurrentThreadId();
    u32 start = ((u32)tid * 0x9E3779B1u) >> 24;
    for (u32 n = 0; n < WINDOW_SNAP_READER_SLOTS; n++) {
        u32 idx = (start + n) & (WINDOW_SNAP_READER_SLOTS - 1);
        long cur = g_snap_readers[idx].tid;
        if (cur == tid)
            return idx;
        if (cur == 0) {
            long prev = InterlockedCompareExchange(&g_snap_readers[idx].tid, tid, 0);
            if (prev == 0 || prev == tid)
                return idx;
        }
    }
    return WINDOW_SNAP_OVERFLOW;
}

static inline const WindowSnapshot* snap_enter(u32* slot_out) {
    u32 slot = snap_slot_for_thread();
    *slot_out = slot;
    if (slot != WINDOW_SNAP_OVERFLOW) {
        WindowSnapReaderSlot& s = g_snap_readers[slot];
        s.depth = s.depth + 1;
        _ReadWriteBarrier(); // writer calls FlushProcessWriteBuffers() before reading depth
    } else {
        InterlockedIncrement(&g_snap_overflow);
    }
    return g_windows_snap;
}

static inline void snap_leave(u32 slot) {
    if (slot != WINDOW_SNAP_OVERFLOW) {
        _ReadWriteBarrier(); // x86-64 TSO: snapshot reads complete before depth store is visible
        WindowSnapReaderSlot& s = g_snap_readers[slot];
        s.depth = s.depth - 1;
    } else {
        InterlockedDecrement(&g_snap_overflow);
    }
}

static void publish_window_snapshot_locked() {
    u32 count = g_windows.list.count;
    usize bytes = offsetof(WindowSnapshot, entries) + (usize)(count ? count : 1) * sizeof(Window);
    WindowSnapshot* snap = (WindowSnapshot*)malloc(bytes);
    if (!snap)
        FATAL("out of memory tracking GPU windows");
    snap->count = count;
    snap->seq = ++g_windows.snap_seq;
    snap->retired_next = nullptr;
    if (count)
        memcpy(snap->entries, g_windows.list.entries, (usize)count * sizeof(Window));
    WindowSnapshot* prev =
        (WindowSnapshot*)InterlockedExchangePointer((void* volatile*)&g_windows_snap, snap);
    if (prev) {
        prev->retired_next = g_windows.retired_head;
        g_windows.retired_head = prev;
    }
    if (!g_windows.retired_head)
        return;
    FlushProcessWriteBuffers();
    bool all_zero = InterlockedCompareExchange(&g_snap_overflow, 0, 0) == 0;
    for (u32 i = 0; all_zero && i < WINDOW_SNAP_READER_SLOTS; i++) {
        if (g_snap_readers[i].depth != 0)
            all_zero = false;
    }
    if (all_zero) {
        while (WindowSnapshot* r = g_windows.retired_head) {
            g_windows.retired_head = r->retired_next;
            free(r);
        }
    }
}

static u32 snapshot_at_or_below(const WindowSnapshot* snap, u64 address) {
    u32 lo = 0, hi = snap->count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (snap->entries[mid].base <= address)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static const Window* snapshot_find_window(const WindowSnapshot* snap, u64 address) {
    u32 at = snapshot_at_or_below(snap, address);
    if (at > 0 && address < snap->entries[at - 1].end)
        return &snap->entries[at - 1];
    return nullptr;
}

static inline const Window* snapshot_find_window_cached(const WindowSnapshot* snap, u64 address, u32 slot) {
    if (slot != WINDOW_SNAP_OVERFLOW) {
        WindowSnapReaderSlot& s = g_snap_readers[slot];
        if (s.last_seq == snap->seq && address >= s.last_base && address < s.last_end)
            return &snap->entries[s.last_index];
        const Window* w = snapshot_find_window(snap, address);
        if (w) {
            s.last_seq = snap->seq;
            s.last_base = w->base;
            s.last_end = w->end;
            s.last_index = (u32)(w - snap->entries);
        }
        return w;
    }
    return snapshot_find_window(snap, address);
}

// Number of translations with base <= address. Lock held.
static u32 windows_at_or_below(u64 address) {
    u32 lo = 0, hi = g_windows.list.count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (g_windows.list.entries[mid].base <= address)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static volatile long g_generation = 1;

u32 gpu_window_generation() {
    return (u32)g_generation;
}

// The translation containing `address`, or nullptr. Lock held.
static const Window* find_window(u64 address) {
    u32 at = windows_at_or_below(address);
    if (at > 0 && address < g_windows.list.entries[at - 1].end)
        return &g_windows.list.entries[at - 1];
    return nullptr;
}

static void keep_replaced(const Window& w) {
    // The translation's baseline reference: dropped (fence-deferred) at replacement unless the
    // window escaped. Segment-held references (root descriptors/bundles), typed view references
    // and directory views are the backing owners for the non-escaped cohort; escaped windows
    // (VA-only persistent publication) keep their baseline reference until mapping change.
    if (!w.escaped) {
        gpu_retire(w.buffer);
        return;
    }
    if (g_windows.replaced_count == g_windows.replaced_capacity) {
        u32 capacity = g_windows.replaced_capacity ? g_windows.replaced_capacity * 2 : 16;
        PrivateWindow* grown = (PrivateWindow*)realloc(g_windows.replaced, capacity * sizeof(PrivateWindow));
        if (!grown)
            FATAL("out of memory tracking GPU windows");
        g_windows.replaced = grown;
        g_windows.replaced_capacity = capacity;
    }
    g_windows.replaced[g_windows.replaced_count++] = {w.base, w.end, w.buffer, true};
}

// Records a removed window's span for the address directory: its flushed entries still name the
// removed window's view until the page tables re-mark and rewrite them at the next flush. Lock held.
static void queue_removed_span(u64 base, u64 end) {
    if (g_windows.removed_count + 2 > g_windows.removed_capacity) {
        u32 capacity = g_windows.removed_capacity ? g_windows.removed_capacity * 2 : 32;
        u64* grown = (u64*)realloc(g_windows.removed_spans, capacity * sizeof(u64));
        if (!grown)
            FATAL("out of memory tracking removed GPU windows");
        g_windows.removed_spans = grown;
        g_windows.removed_capacity = capacity;
    }
    g_windows.removed_spans[g_windows.removed_count++] = base;
    g_windows.removed_spans[g_windows.removed_count++] = end;
    InterlockedExchange(&g_windows.removed_pending, 1);
}

bool gpu_window_removed_pending() {
    return InterlockedCompareExchange(&g_windows.removed_pending, 0, 0) != 0;
}

bool gpu_window_take_removed_spans(u64** out_spans, u32* out_count) {
    AcquireSRWLockExclusive(&g_windows.lock);
    if (!g_windows.removed_count) {
        InterlockedExchange(&g_windows.removed_pending, 0);
        ReleaseSRWLockExclusive(&g_windows.lock);
        return false;
    }
    *out_spans = g_windows.removed_spans;
    *out_count = g_windows.removed_count;
    g_windows.removed_spans = nullptr;
    g_windows.removed_count = g_windows.removed_capacity = 0;
    InterlockedExchange(&g_windows.removed_pending, 0);
    ReleaseSRWLockExclusive(&g_windows.lock);
    return true;
}

// Drops the translations overlapping [start, end). Their private windows close if the memory under
// them changed (`changed`), and stay open otherwise (a larger window replaces them). Lock held
// exclusively.
static void remove_windows_locked(u64 start, u64 end, bool changed) {
    u32 last = windows_at_or_below(end - 1);
    u32 first = last;
    while (first > 0 && g_windows.list.entries[first - 1].end > start)
        first--;
    for (u32 i = first; i < last; i++) {
        const Window& w = g_windows.list.entries[i];
        if (!w.own_heap)
            continue; // a physical memory chunk's window: open for good
        queue_removed_span(w.base, w.end);
        if (changed)
            gpu_retire(w.buffer);
        else
            keep_replaced(w);
    }
    memmove(&g_windows.list.entries[first], &g_windows.list.entries[last],
            (g_windows.list.count - last) * sizeof(Window));
    g_windows.list.count -= last - first;
}

static void fill(const Window* w, u64 address, GpuAddress* out) {
    out->buffer = w->buffer;
    out->offset = w->buffer_offset + (address - w->base);
    out->desktop_address = w->desktop_address + (address - w->base);
    out->available = w->end - address;
    out->permanent = !w->own_heap;
}

// Translations over large blocks (a title's multi-gigabyte pools) cover only the granules in use, so
// only memory the GPU touches gets backed and pinned. Translations already in the way are merged in,
// which keeps them from overlapping; the new one replaces them.
static MemBlock window_extent(const MemBlock& block, u64 address, u64 size) {
    // Physical memory is seen through the chunk's window whatever the extent, so translations there
    // cover what is accessed and back nothing more (memory only the GPU uses stays in video memory).
    // Lazily-committed virtual ranges use an 8 MiB granule for coherent sections (and
    // LAZY_COMMIT_GRANULE for GPU-local sections, whose commits happen a granule at a time) so
    // opening a GPU window doesn't over-commit and pin untouched pages on 16 GiB hosts. When a
    // lazy GPU-local window over CPU-accessible memory merges with an existing private window,
    // adjacent already-committed slices are absorbed first (without committing new pages, by at
    // most one WINDOW_GRANULE past the merged span), and if the span still grows past the
    // replaced window it grows geometrically (gpu_window_merge_grow) instead of 1 MiB at a time,
    // to avoid quadratic overlapping-heap churn while leaving coherent sections and unmerged
    // 1 MiB windows untouched. Neither widening crosses a page the page tables serve from a tile
    // (the tile may hold newer data than title memory), and the geometric widening - the only
    // part that commits new pages - is skipped when the system has no commit charge to spare.
    u32 chunk;
    u64 chunk_offset;
    bool linear = mem_linear_location(block.host, &chunk, &chunk_offset);
    MemRange mr;
    bool has_mr = !linear && mem_query_range((const void*)address, &mr);
    // Only CPU-accessible GPU-local sections widen: memory the CPU cannot reach is served from
    // tiles, and its host copy is not authoritative.
    bool lazy_gpu_local =
        !linear && has_mr && (mr.flags & MEM_RANGE_LAZY) && (mr.flags & MEM_RANGE_GPU_LOCAL) &&
        (mr.flags & MEM_RANGE_CPU_ACCESS);
    u64 granule = gpu_window_granule(linear, has_mr, has_mr ? mr.flags : 0);
    u64 block_base = (u64)block.base;
    u64 block_end = block_base + block.size;
    u64 lo = ALIGN_DOWN(address, granule);
    u64 hi = ALIGN_UP(address + size, granule);
    lo = lo > block_base ? lo : block_base;
    hi = hi < block_end ? hi : block_end;
    u64 orig_lo = lo;
    u64 orig_hi = hi;
    bool merged_private = false;
    u64 max_replaced = 0;
    // Absorbs every translation overlapping [lo, hi) in one descending pass (entries are sorted
    // and non-overlapping: growing lo keeps walking down, and growing hi stops at the next
    // entry's base, so no rescan can find more). The merge stats are rebuilt from the live list
    // on every call and are valid only while the lock is held; they must never be carried across
    // a lock release, where a concurrent replacement or removal makes them stale.
    auto absorb = [&]() {
        merged_private = false;
        max_replaced = 0;
        for (u32 i = windows_at_or_below(hi - 1); i-- > 0 && g_windows.list.entries[i].end > lo;) {
            const Window& e = g_windows.list.entries[i];
            if (e.own_heap) {
                merged_private = true;
                u64 esize = e.end - e.base;
                if (esize > max_replaced)
                    max_replaced = esize;
            }
            if (e.base < lo)
                lo = e.base;
            if (e.end > hi)
                hi = e.end;
        }
    };
    AcquireSRWLockShared(&g_windows.lock);
    absorb();
    ReleaseSRWLockShared(&g_windows.lock);
    // The stats above only decide whether the read-only committed-span query below is worth
    // making; every widening past the merged span is re-derived from the live list under the
    // lock further down.
    if (lazy_gpu_local && merged_private) {
        // Absorbing already-committed slices commits no new pages. It may reach at most one
        // WINDOW_GRANULE past the merged span (the quantum a new window elsewhere may cover in
        // one step), so a merged window cannot swallow a whole pool merely because the title
        // committed it with the CPU.
        u64 span_cap = gpu_window_add_saturating(hi - lo, WINDOW_GRANULE);
        u64 cand_lo = lo, cand_hi = hi;
        if (mem_committed_span((const void*)address, lo, hi, granule, span_cap, &cand_lo, &cand_hi)) {
            cand_lo = cand_lo > block_base ? cand_lo : block_base;
            cand_hi = cand_hi < block_end ? cand_hi : block_end;
            // Tile authority: a tiled neighbour's video-memory copy may be newer than title
            // memory, and a window over it would serve the stale host copy. Abandon that side.
            // The entry scan is lock-free (it takes no page-tables lock), so it may run here.
            if (cand_lo < lo && gpu_page_tables_any_tiled(cand_lo, lo - cand_lo))
                cand_lo = lo;
            if (cand_hi > hi && gpu_page_tables_any_tiled(hi, cand_hi - hi))
                cand_hi = hi;
            lo = cand_lo;
            hi = cand_hi;
        }
        AcquireSRWLockShared(&g_windows.lock);
        absorb(); // fresh merge stats over the committed-expanded span
        const u64 merged_lo = lo, merged_hi = hi;
        u64 grow_lo = lo, grow_hi = hi;
        gpu_window_merge_grow(&grow_lo, &grow_hi, orig_lo, orig_hi, max_replaced, granule, block_base,
                              block_end);
        if (grow_lo < merged_lo && gpu_page_tables_any_tiled(grow_lo, merged_lo - grow_lo))
            grow_lo = merged_lo;
        if (grow_hi > merged_hi && gpu_page_tables_any_tiled(merged_hi, grow_hi - merged_hi))
            grow_hi = merged_hi;
        // Geometric growth commits pages the GPU has not touched yet (mem_prepare at open);
        // under commit pressure that speculation would fail the whole window open, where the
        // committed span alone would have served the access. Grow only when the system has the
        // commit charge for the new pages; the committed absorption above needs none.
        const u64 new_bytes = (grow_hi - grow_lo) - (merged_hi - merged_lo);
        if (!new_bytes || mem_commit_available(new_bytes)) {
            lo = grow_lo;
            hi = grow_hi;
            if (lo != merged_lo || hi != merged_hi)
                absorb(); // translations the growth now overlaps, in the same single pass
        }
        ReleaseSRWLockShared(&g_windows.lock);
    }
    lo = lo > block_base ? lo : block_base; // a translation can't reach past its block
    hi = hi < block_end ? hi : block_end;
    return {(u8*)lo, hi - lo, block.host + (lo - block_base)};
}

// Set after the runtime reports that opening a heap over host memory is unavailable.
static volatile long g_open_heap_unsupported;

static bool heap_open_failed(HRESULT hr) {
    if (hr != E_NOTIMPL)
        return false;
    if (InterlockedExchange(&g_open_heap_unsupported, 1) == 0)
        LOG_W("gpu", "opening GPU heaps over title memory is unsupported (a capture tool?): sparse page "
                     "tables and a coherent mirror are used instead");
    return true;
}

// A buffer over [offset, offset + size) of `heap`; takes over the caller's heap reference.
static ID3D12Resource* place_window(ID3D12Heap* heap, u64 offset, u64 size) {
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    // Every view of title memory is an unordered access view (see GpuAddress).
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* buffer = nullptr;
    HRESULT hr = gpu_device()->CreatePlacedResource2(heap, offset, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED,
                                                     nullptr, 0, nullptr, IID_PPV_ARGS(&buffer));
    heap->Release(); // the buffer keeps it alive
    if (FAILED(hr)) {
        gpu_device_lost(hr);
        LOG_E("gpu", "cannot place a window buffer of 0x%llx bytes (0x%08lx)", size, (unsigned long)hr);
        return nullptr;
    }
    // Not mapped for capture tools: RenderDoc then keeps a shadow of every mapped window to find CPU writes
    // (gigabytes at capture start), and still doesn't see what the title writes into the memory itself.
    return buffer;
}

// Physical memory chunks are sections, which the GPU sees through heaps opened over their views in
// the linear view (mapped for the life of the process). Not over the section handles: heaps opened
// from file mappings keep the section's commit charged after the heap, the section and even the
// process are gone, so every run would leak all the physical memory it touched. Each chunk gets one
// window over all of it, opened when the GPU first reaches the chunk and kept: chunks live as long
// as the process, and so every address handed out for physical memory stays valid.
struct ChunkWindow {
    ID3D12Resource* buffer;
    u64 desktop_address;
};

static ChunkWindow* volatile g_chunk_windows = nullptr;
static u32 g_chunk_window_cap = 0;
static volatile long g_chunk_window_count = 0;
static SRWLOCK g_chunk_lock = SRWLOCK_INIT;

// Opens the chunk's window if it isn't open yet and `open` is set.
static const ChunkWindow* chunk_window(u32 chunk, void* chunk_view, bool open) {
    AcquireSRWLockExclusive(&g_chunk_lock);
    ChunkWindow* arr = g_chunk_windows;
    if (!arr) {
        u32 cap = mem_physical_chunk_count();
        arr = (ChunkWindow*)calloc(cap, sizeof(ChunkWindow));
        g_chunk_window_cap = cap;
        InterlockedExchangePointer((void* volatile*)&g_chunk_windows, arr);
    }
    ChunkWindow* w = arr ? &arr[chunk] : nullptr;
    if (w && !w->buffer && open) {
        ID3D12Heap* heap = nullptr;
        HRESULT hr =
            gpu_device()->OpenExistingHeapFromAddress1(chunk_view, MEM_CHUNK_SIZE, IID_PPV_ARGS(&heap));
        if (SUCCEEDED(hr)) {
            // Named as well as the buffer: debug layer messages may name the heap.
            gpu_set_name(heap, "window heap over physical memory chunk %u", chunk);
            ID3D12Resource* buf = place_window(heap, 0, MEM_CHUNK_SIZE);
            if (buf) {
                w->desktop_address = buf->GetGPUVirtualAddress();
                gpu_set_name(buf, "window over physical memory chunk %u", chunk);
                InterlockedExchangePointer((void* volatile*)&w->buffer, buf);
                InterlockedIncrement(&g_chunk_window_count);
            }
        } else if (!heap_open_failed(hr)) {
            gpu_device_lost(hr);
            LOG_E("gpu", "cannot open a GPU heap over physical memory chunk %u (0x%08lx)", chunk,
                  (unsigned long)hr);
        }
    }
    ReleaseSRWLockExclusive(&g_chunk_lock);
    return w && w->buffer ? w : nullptr;
}

// A window of its own over a block outside physical memory.
static ID3D12Resource* open_private_window(const MemBlock& block) {
    ID3D12Heap* heap = nullptr;
    HRESULT hr = gpu_device()->OpenExistingHeapFromAddress1(block.host, block.size, IID_PPV_ARGS(&heap));
    if (FAILED(hr)) {
        if (heap_open_failed(hr))
            return nullptr;
        gpu_device_lost(hr);
        LOG_E("gpu", "cannot open a GPU heap over title memory %p+0x%llx (0x%08lx)", block.base, block.size,
              (unsigned long)hr);
        return nullptr;
    }
    gpu_set_name(heap, "window heap over title memory %p+0x%llx", block.base, block.size);
    ID3D12Resource* buffer = place_window(heap, 0, block.size);
    if (buffer)
        gpu_set_name(buffer, "window over title memory %p+0x%llx", block.base, block.size);
    return buffer;
}

// Every private (own-heap) result carries the caller's own reference, taken under the lock on the exact
// window returned (snapshot re-find, existing entry, or just-created entry): there is no borrowed-private
// mode. `escape_mark` additionally marks that window escaped (unaudited VA publications). Permanent
// chunk windows are borrowed and need no reference.
static bool translate(u64 address, u64 size, bool quiet, bool open_chunk, bool bind, bool escape_mark,
                      GpuAddress* out) {
    if (size == 0)
        size = 1;
    u32 snap_slot;
    const WindowSnapshot* snap = snap_enter(&snap_slot);
    bool in_window = false;
    bool snap_done = false;
    if (snap) {
        const Window* w = snapshot_find_window(snap, address);
        if (w && size <= w->end - address) {
            if (!w->own_heap) {
                fill(w, address, out);
                in_window = true;
            } else {
                // The caller's reference (and any escaped marking) must be taken under the lock on the
                // live entry: the snapshot window may already have been replaced and retired.
                bool need_escape = escape_mark && !w->escaped;
                snap_leave(snap_slot);
                snap_done = true;
                if (!need_escape) {
                    AcquireSRWLockShared(&g_windows.lock);
                    const Window* live = find_window(address);
                    if (live && live->own_heap && size <= live->end - address) {
                        if (!escape_mark || live->escaped) {
                            live->buffer->AddRef();
                            fill(live, address, out);
                            ReleaseSRWLockShared(&g_windows.lock);
                            return true;
                        }
                        need_escape = true; // replaced by an unescaped window
                    }
                    ReleaseSRWLockShared(&g_windows.lock);
                }
                if (need_escape) {
                    AcquireSRWLockExclusive(&g_windows.lock);
                    const Window* live = find_window(address);
                    if (live && live->own_heap && size <= live->end - address) {
                        Window& mut = g_windows.list.entries[live - g_windows.list.entries];
                        if (!mut.escaped) {
                            mut.escaped = true;
                            publish_window_snapshot_locked();
                        }
                        live->buffer->AddRef();
                        fill(live, address, out);
                        ReleaseSRWLockExclusive(&g_windows.lock);
                        return true;
                    }
                    ReleaseSRWLockExclusive(&g_windows.lock);
                }
            }
        }
    }
    if (!snap_done)
        snap_leave(snap_slot);
    if (in_window)
        return true;
    // Keep existing translations valid; only new windows are unavailable.
    if (InterlockedCompareExchange(&g_open_heap_unsupported, 0, 0))
        return false;

    // No translation yet, or one too short: the block may reach further. Mapped frames show up in a block
    // only once their views are backed: a frame already bound just needs its view mapped (no new memory),
    // but a frame nothing has written yet has no system memory, and binding it is worth it only where a
    // window is wanted whatever it holds (`bind`). Without that, such a range is left as it was, for the
    // page tables to serve.
    MemBlock block;
    bool found = mem_backing_block((const void*)address, &block);
    if (!found || size > (u64)block.base + block.size - address) {
        if (!bind && mem_any_pending((const void*)address, size)) {
            if (!quiet)
                LOG_E("gpu", "GPU access 0x%llx+0x%llx reaches frames nothing has written", address, size);
            return false;
        }
        mem_prepare((const void*)address, size);
        found = mem_backing_block((const void*)address, &block);
    }
    if (!found) {
        // (Quiet callers have a way without a window: streamed textures partly mapped are loaded staged.)
        if (!quiet)
            LOG_E("gpu", "GPU access to unmapped title memory 0x%llx+0x%llx", address, size);
        return false;
    }
    if (size > (u64)block.base + block.size - address) {
        if (quiet)
            return false;
        LOG_E("gpu", "GPU access 0x%llx+0x%llx crosses the end of its memory block at 0x%llx", address, size,
              (u64)block.base + block.size);
        return false;
    }
    block = window_extent(block, address, size);
    // The GPU can't fault pages in. Covers [address, address + size) (lazily committed memory included),
    // and GPU accesses anywhere in it take the fast path above.
    mem_prepare(block.base, block.size);

    Window entry = {(u64)block.base, (u64)block.base + block.size, 0, nullptr, 0, false, false};
    u32 chunk;
    u64 chunk_offset;
    if (mem_linear_location(block.host, &chunk, &chunk_offset)) {
        const ChunkWindow* cw = chunk_window(chunk, block.host - chunk_offset, open_chunk);
        if (!cw)
            return false;
        entry.buffer = cw->buffer;
        entry.buffer_offset = chunk_offset;
        entry.desktop_address = cw->desktop_address + chunk_offset;
    } else {
        // mem_prepare above reports no failure: a lazy commit can fail under commit pressure,
        // and a heap over the host view must never cover uncommitted pages (the page tables
        // serve the access with tiles instead).
        if (mem_backing_host_ptr((const void*)block.base, block.size, false) == nullptr)
            return false;
        entry.buffer = open_private_window(block);
        if (!entry.buffer)
            return false;
        entry.desktop_address = entry.buffer->GetGPUVirtualAddress();
        entry.own_heap = true;
    }

    if (escape_mark && entry.own_heap)
        entry.escaped = true; // disposition decided atomically with this first creation (below)
    AcquireSRWLockExclusive(&g_windows.lock);
    const Window* w = find_window(address);
    if (w && size <= w->end - address) {
        if (entry.own_heap)
            entry.buffer->Release(); // another thread was first; never used
        if (w->own_heap) {
            if (escape_mark && !w->escaped) {
                g_windows.list.entries[w - g_windows.list.entries].escaped = true;
                publish_window_snapshot_locked();
            }
            w->buffer->AddRef(); // caller's lease on the exact window returned
        }
    } else {
        if (g_windows.list.count == g_windows.list.capacity) {
            u32 capacity = g_windows.list.capacity ? g_windows.list.capacity * 2 : 64;
            Window* grown = (Window*)realloc(g_windows.list.entries, capacity * sizeof(Window));
            if (!grown)
                FATAL("out of memory tracking GPU windows");
            g_windows.list.entries = grown;
            g_windows.list.capacity = capacity;
        }
        // The new translation covers the ones it merged; the memory under them is unchanged.
        remove_windows_locked(entry.base, entry.end, false);
        u32 at = windows_at_or_below(entry.base);
        memmove(&g_windows.list.entries[at + 1], &g_windows.list.entries[at],
                (g_windows.list.count - at) * sizeof(Window));
        g_windows.list.entries[at] = entry;
        g_windows.list.count++;
        publish_window_snapshot_locked();
        w = &g_windows.list.entries[at];
        if (w->own_heap)
            w->buffer->AddRef(); // caller's lease on the just-created window
    }
    fill(w, address, out);
    ReleaseSRWLockExclusive(&g_windows.lock);
    return true;
}

bool gpu_window_find(u64 address, GpuAddress* out, bool* escaped_out) {
    u32 snap_slot;
    const WindowSnapshot* snap = snap_enter(&snap_slot);
    const Window* sw = snap ? snapshot_find_window_cached(snap, address, snap_slot) : nullptr;
    if (!sw) {
        snap_leave(snap_slot);
        return false;
    }
    if (!sw->own_heap) {
        fill(sw, address, out); // permanent chunk window: never released, no AddRef needed
        if (escaped_out)
            *escaped_out = true;
        snap_leave(snap_slot);
        return true;
    }
    snap_leave(snap_slot);
    AcquireSRWLockShared(&g_windows.lock);
    const Window* w = find_window(address);
    bool found = w && w->own_heap;
    if (found) {
        w->buffer->AddRef(); // owned reference for the caller, acquired under the lock (no snapshot race)
        fill(w, address, out);
        if (escaped_out)
            *escaped_out = w->escaped;
    }
    ReleaseSRWLockShared(&g_windows.lock);
    return found;
}

void gpu_window_escape_buffer(ID3D12Resource* buffer, u64 base, u64 end) {
    if (!buffer)
        return;
    AcquireSRWLockShared(&g_windows.lock);
    const Window* cur = find_window(base);
    bool already_escaped = cur && cur->own_heap && cur->buffer == buffer && cur->escaped;
    ReleaseSRWLockShared(&g_windows.lock);
    if (already_escaped) {
        buffer->Release(); // baseline escaped ref already retained
        return;
    }
    AcquireSRWLockExclusive(&g_windows.lock);
    bool found = false;
    for (u32 i = 0; i < g_windows.list.count && !found; i++) {
        Window& w = g_windows.list.entries[i];
        if (w.own_heap && w.buffer == buffer) {
            if (!w.escaped) {
                w.escaped = true;
                publish_window_snapshot_locked();
            }
            found = true;
        }
    }
    for (u32 i = 0; i < g_windows.replaced_count && !found; i++) {
        if (g_windows.replaced[i].buffer == buffer) {
            g_windows.replaced[i].escaped = true;
            found = true;
        }
    }
    if (found) {
        buffer->Release(); // the list/replaced entry keeps its own (baseline) reference
    } else {
        // Already replaced and baseline-retired: take over the caller's reference as the retained
        // escaped reference (span may be a subrange of the true window: conservative retention).
        if (g_windows.replaced_count == g_windows.replaced_capacity) {
            u32 capacity = g_windows.replaced_capacity ? g_windows.replaced_capacity * 2 : 16;
            PrivateWindow* grown = (PrivateWindow*)realloc(g_windows.replaced, capacity * sizeof(PrivateWindow));
            if (!grown)
                FATAL("out of memory tracking GPU windows");
            g_windows.replaced = grown;
            g_windows.replaced_capacity = capacity;
        }
        g_windows.replaced[g_windows.replaced_count++] = {base, end, buffer, true};
    }
    ReleaseSRWLockExclusive(&g_windows.lock);
}

bool gpu_window_find_span(u64 address, GpuAddress* out, u64* base_out, u64* end_out, bool* escaped_out) {
    u32 snap_slot;
    const WindowSnapshot* snap = snap_enter(&snap_slot);
    const Window* sw = snap ? snapshot_find_window_cached(snap, address, snap_slot) : nullptr;
    if (!sw) {
        snap_leave(snap_slot);
        return false;
    }
    if (!sw->own_heap) {
        fill(sw, address, out);
        *base_out = sw->base;
        *end_out = sw->end;
        if (escaped_out)
            *escaped_out = true;
        snap_leave(snap_slot);
        return true;
    }
    snap_leave(snap_slot);
    AcquireSRWLockShared(&g_windows.lock);
    const Window* w = find_window(address);
    if (w) {
        if (w->own_heap)
            w->buffer->AddRef();
        fill(w, address, out);
        *base_out = w->base;
        *end_out = w->end;
        if (escaped_out)
            *escaped_out = !w->own_heap || w->escaped;
    }
    ReleaseSRWLockShared(&g_windows.lock);
    return w != nullptr;
}

bool gpu_window_overlaps(u64 address, u64 size) {
    if (!size)
        size = 1;
    u64 end = address + size;
    if (end < address)
        end = UINT64_MAX;
    u32 snap_slot;
    const WindowSnapshot* snap = snap_enter(&snap_slot);
    bool overlaps = false;
    if (snap) {
        if (snap_slot != WINDOW_SNAP_OVERFLOW) {
            const WindowSnapReaderSlot& s = g_snap_readers[snap_slot];
            if (s.last_seq == snap->seq && s.last_base < end && s.last_end > address) {
                snap_leave(snap_slot);
                return true;
            }
        }
        u32 at = snapshot_at_or_below(snap, end - 1);
        overlaps = at > 0 && snap->entries[at - 1].end > address;
    }
    snap_leave(snap_slot);
    return overlaps;
}

void gpu_window_usage(u64* chunks, u64* blocks, u64* replaced) {
    *chunks = *blocks = *replaced = 0;
    AcquireSRWLockShared(&g_chunk_lock);
    ChunkWindow* arr = g_chunk_windows;
    for (u32 i = 0; arr && i < g_chunk_window_cap; i++)
        *chunks += arr[i].buffer ? MEM_CHUNK_SIZE : 0;
    ReleaseSRWLockShared(&g_chunk_lock);
    AcquireSRWLockShared(&g_windows.lock);
    for (u32 i = 0; i < g_windows.list.count; i++)
        if (g_windows.list.entries[i].own_heap)
            *blocks += g_windows.list.entries[i].end - g_windows.list.entries[i].base;
    for (u32 i = 0; i < g_windows.replaced_count; i++)
        *replaced += g_windows.replaced[i].end - g_windows.replaced[i].base;
    ReleaseSRWLockShared(&g_windows.lock);
}

void gpu_window_replaced_stats(u32* count, u64* lazy_bytes, u64* nonlazy_bytes) {
    u32 n = 0;
    u64 lazy = 0, nonlazy = 0;
    AcquireSRWLockShared(&g_windows.lock);
    n = g_windows.replaced_count;
    for (u32 i = 0; i < n; i++) {
        u64 sz = g_windows.replaced[i].end - g_windows.replaced[i].base;
        MemRange mr;
        if (mem_query_range((const void*)g_windows.replaced[i].base, &mr) && (mr.flags & MEM_RANGE_LAZY))
            lazy += sz;
        else
            nonlazy += sz;
    }
    ReleaseSRWLockShared(&g_windows.lock);
    *count = n;
    *lazy_bytes = lazy;
    *nonlazy_bytes = nonlazy;
}

// --- capture fallback ---------------------------------------------------------------------------------
//
// Capture tools (PIX, RenderDoc, Nsight) don't implement OpenExistingHeapFromAddress, so the GPU can't
// write title memory in place. Values the CPU polls then go to a CPU-visible mirror of the memory around
// them (MIRROR_BLOCK bytes aligned blocks, in one buffer), and a pump thread carries what the GPU wrote
// there into title memory (and what the title wrote there into the mirror). Best effort for offline
// debugging: a few milliseconds late, and a value written twice between two passes arrives once.
#define MIRROR_BLOCK  1024u
#define MIRROR_BLOCKS 512u

struct MirrorBlock {
    u64 base; // title address, MIRROR_BLOCK aligned
    bool used;
    u32 shadow[MIRROR_BLOCK / 4]; // what mirror and title agreed on last
};

static struct {
    SRWLOCK lock;
    ID3D12Resource* buffer;
    u64 gpu_address;
    volatile u32* memory;
    MirrorBlock* blocks;
    u32 high; // blocks in use or freed below this index
    bool failed;
} g_mirror = {SRWLOCK_INIT};

// The accesses to title memory that may fault go in functions of their own: clang-cl's __try only catches
// faults inside functions it calls.
__declspec(noinline) static void mirror_exchange(volatile u32* title, volatile u32* mirror, u32* shadow) {
    for (u32 i = 0; i < MIRROR_BLOCK / 4; i++) {
        u32 m = mirror[i];
        u32 s = shadow[i];
        if (m != s) { // the GPU wrote it
            title[i] = m;
            shadow[i] = m;
            continue;
        }
        u32 t = title[i];
        if (t != s) { // the title did
            mirror[i] = t;
            shadow[i] = t;
        }
    }
}

__declspec(noinline) static void mirror_fill(const volatile u32* title, volatile u32* mirror, u32* shadow) {
    for (u32 i = 0; i < MIRROR_BLOCK / 4; i++)
        mirror[i] = shadow[i] = title[i];
}

// Carries changes between the mirror and title memory in both directions. Lock held shared.
static void mirror_sync(MirrorBlock& b, volatile u32* mirror) {
    __try {
        mirror_exchange((volatile u32*)b.base, mirror, b.shadow);
    } __except (EXCEPTION_EXECUTE_HANDLER) { // memory unmapped under us; the mapping listener drops the block
    }
}

static DWORD WINAPI mirror_pump(void*) {
    for (;;) {
        Sleep(1);
        AcquireSRWLockShared(&g_mirror.lock);
        for (u32 i = 0; i < g_mirror.high; i++)
            if (g_mirror.blocks[i].used)
                mirror_sync(g_mirror.blocks[i], g_mirror.memory + i * (MIRROR_BLOCK / 4));
        ReleaseSRWLockShared(&g_mirror.lock);
    }
}

// Creates the mirror buffer and the pump. Lock held exclusively.
static bool mirror_create() {
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                                  D3D12_MEMORY_POOL_L0};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = (u64)MIRROR_BLOCK * MIRROR_BLOCKS;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS; // as every window (see GpuAddress)
    ID3D12Resource* buffer = nullptr;
    void* mapped = nullptr;
    HRESULT hr = gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                        D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                        nullptr, IID_PPV_ARGS(&buffer));
    if (SUCCEEDED(hr)) {
        D3D12_RANGE none = {0, 0};
        hr = buffer->Map(0, &none, &mapped);
    }
    g_mirror.blocks = SUCCEEDED(hr) ? (MirrorBlock*)calloc(MIRROR_BLOCKS, sizeof(MirrorBlock)) : nullptr;
    HANDLE thread = g_mirror.blocks ? CreateThread(nullptr, 0, mirror_pump, nullptr, 0, nullptr) : nullptr;
    if (!thread) {
        if (buffer)
            buffer->Release();
        free(g_mirror.blocks);
        g_mirror.blocks = nullptr;
        g_mirror.failed = true;
        gpu_device_lost(hr);
        LOG_E("gpu", "cannot create the coherent mirror for capture (0x%08lx); GPU writes the title polls are lost",
              (unsigned long)hr);
        return false;
    }
    CloseHandle(thread);
    gpu_set_name(buffer, "coherent mirror for capture");
    g_mirror.buffer = buffer;
    g_mirror.gpu_address = buffer->GetGPUVirtualAddress();
    g_mirror.memory = (volatile u32*)mapped;
    // Process-lifetime CPU mapping (see page_tables.cpp): registered, never unregistered.
    mem_audit_register_range(mapped, (u64)MIRROR_BLOCK * MIRROR_BLOCKS, MEM_AUDIT_STAGING_RING);
    return true;
}

static bool mirror_translate(u64 address, u64 size, GpuAddress* out) {
    u64 base = address & ~(u64)(MIRROR_BLOCK - 1);
    if (!size)
        size = 1;
    if (address + size - base > MIRROR_BLOCK) {
        LOG_W_ONCE("gpu", "coherent GPU access 0x%llx+0x%llx crosses a mirror block; the title doesn't see it",
                   address, size);
        return false;
    }
    u32 slot = MIRROR_BLOCKS;
    AcquireSRWLockShared(&g_mirror.lock);
    for (u32 i = 0; i < g_mirror.high; i++)
        if (g_mirror.blocks[i].used && g_mirror.blocks[i].base == base) {
            slot = i;
            break;
        }
    ReleaseSRWLockShared(&g_mirror.lock);
    if (slot == MIRROR_BLOCKS) {
        MemBlock block;
        mem_prepare((const void*)base, MIRROR_BLOCK);
        if (!mem_backing_block((const void*)base, &block) || base + MIRROR_BLOCK > (u64)block.base + block.size) {
            LOG_W_ONCE("gpu", "coherent GPU access to unmapped title memory 0x%llx+0x%llx", address, size);
            return false;
        }
        AcquireSRWLockExclusive(&g_mirror.lock);
        bool ok = !g_mirror.failed && (g_mirror.buffer || mirror_create());
        for (u32 i = 0; ok && i < g_mirror.high; i++)
            if (g_mirror.blocks[i].used && g_mirror.blocks[i].base == base)
                slot = i; // another thread was first
        for (u32 i = 0; ok && slot == MIRROR_BLOCKS && i < MIRROR_BLOCKS; i++)
            if (!g_mirror.blocks[i].used)
                slot = i;
        if (ok && slot == MIRROR_BLOCKS)
            LOG_W_ONCE("gpu", "more than %u coherent mirror blocks; further GPU writes the title polls are lost",
                       MIRROR_BLOCKS);
        MirrorBlock* b = ok && slot < MIRROR_BLOCKS ? &g_mirror.blocks[slot] : nullptr;
        if (b && !(b->used && b->base == base)) {
            volatile u32* mirror = g_mirror.memory + slot * (MIRROR_BLOCK / 4);
            __try {
                mirror_fill((const volatile u32*)base, mirror, b->shadow);
                b->base = base;
                b->used = true;
            } __except (EXCEPTION_EXECUTE_HANDLER) {
                b = nullptr;
            }
            if (b && slot >= g_mirror.high)
                g_mirror.high = slot + 1;
        }
        ReleaseSRWLockExclusive(&g_mirror.lock);
        if (!b)
            return false;
    }
    u64 offset = (u64)slot * MIRROR_BLOCK + (address - base);
    out->buffer = g_mirror.buffer;
    out->offset = offset;
    out->desktop_address = g_mirror.gpu_address + offset;
    out->available = MIRROR_BLOCK - (address - base);
    out->permanent = false;
    return true;
}

bool gpu_window_translate(u64 address, u64 size, GpuAddress* out) {
    if (translate(address, size, false, true, true, false, out))
        return true;
    return InterlockedCompareExchange(&g_open_heap_unsupported, 0, 0) && mirror_translate(address, size, out);
}

bool gpu_translate_contiguous(u64 address, u64 size, bool bind, GpuAddress* out) {
    return translate(address, size, true, true, bind, false, out);
}

bool gpu_window_translate_escaped(u64 address, u64 size, bool bind, GpuAddress* out) {
    if (translate(address, size, true, true, bind, true, out))
        return true;
    return InterlockedCompareExchange(&g_open_heap_unsupported, 0, 0) && mirror_translate(address, size, out);
}

bool gpu_window_physical_page(void* host, u64 fallback_va, bool aliased, GpuAddress* out) {
    if (!host)
        return false;
    if (InterlockedCompareExchange(&g_open_heap_unsupported, 0, 0))
        return fallback_va && mirror_translate(fallback_va, MEM_PAGE_SIZE, out);
    u32 chunk = 0;
    u64 chunk_offset = 0;
    if (!mem_linear_location(host, &chunk, &chunk_offset))
        return false;
    void* chunk_view = (u8*)host - chunk_offset;
    const ChunkWindow* cw = chunk_window(chunk, chunk_view, false);
    // A frame shown at one address opens its chunk's window as before (once per chunk; it stays). Aliased
    // frames get a heap of their own over the frame, which costs a kernel call per promotion but doesn't
    // keep 256 MiB of shared memory for a few hot pages; where that is refused, the chunk's window serves.
    if (!cw && aliased) {
        ID3D12Heap* heap = nullptr;
        HRESULT hr = gpu_device()->OpenExistingHeapFromAddress1(host, MEM_PAGE_SIZE, IID_PPV_ARGS(&heap));
        if (SUCCEEDED(hr)) {
            gpu_set_name(heap, "eager page heap chunk %u+0x%llx", chunk, chunk_offset);
            if (ID3D12Resource* buffer = place_window(heap, 0, MEM_PAGE_SIZE)) {
                gpu_set_name(buffer, "eager page buffer chunk %u+0x%llx", chunk, chunk_offset);
                out->buffer = buffer;
                out->offset = 0;
                out->desktop_address = buffer->GetGPUVirtualAddress();
                out->available = MEM_PAGE_SIZE;
                out->permanent = false;
                return true;
            }
        } else if (heap_open_failed(hr)) {
            return fallback_va && mirror_translate(fallback_va, MEM_PAGE_SIZE, out);
        } else {
            gpu_device_lost(hr);
            LOG_W_ONCE("gpu", "a 64 KiB window heap over chunk %u+0x%llx was refused (0x%08lx); eager pages use "
                       "their chunk's window", chunk, chunk_offset, (unsigned long)hr);
        }
    }
    if (!cw)
        cw = chunk_window(chunk, chunk_view, true);
    if (!cw)
        return false;
    out->buffer = cw->buffer;
    out->offset = chunk_offset;
    out->desktop_address = cw->desktop_address + chunk_offset;
    out->available = MEM_CHUNK_SIZE - chunk_offset;
    out->permanent = true;
    return true;
}

bool gpu_translate_open(u64 address, u64 size, GpuAddress* out) {
    return translate(address, size, true, false, false, false, out);
}

bool gpu_window_open_frame(void* host, GpuAddress* out) {
    if (!host)
        return false;
    u32 chunk = 0;
    u64 chunk_offset = 0;
    if (!mem_linear_location(host, &chunk, &chunk_offset))
        return false;
    // Read-only lookup under the shared chunk lock: no array allocation, no OpenExistingHeap, no window
    // list entry, no VA publication (chunk_window(..., true) is the only opener).
    AcquireSRWLockShared(&g_chunk_lock);
    ChunkWindow* arr = *(ChunkWindow* const volatile*)&g_chunk_windows;
    const ChunkWindow* cw = arr && chunk < g_chunk_window_cap ? &arr[chunk] : nullptr;
    bool open = false;
    if (cw && cw->buffer) {
        out->buffer = cw->buffer;
        out->offset = chunk_offset;
        out->desktop_address = cw->desktop_address + chunk_offset;
        out->available = MEM_CHUNK_SIZE - chunk_offset;
        out->permanent = true;
        open = true;
    }
    ReleaseSRWLockShared(&g_chunk_lock);
    return open;
}

bool gpu_window_chunk_open(u32 chunk) {
    ChunkWindow* arr = *(ChunkWindow* const volatile*)&g_chunk_windows;
    if (!arr || chunk >= g_chunk_window_cap)
        return false;
    return *(ID3D12Resource* const volatile*)&arr[chunk].buffer != nullptr;
}

u32 gpu_window_chunk_count() {
    return (u32)g_chunk_window_count;
}

bool gpu_translate_bound_physical(u64 address, u64 size, bool allow_open_chunk, GpuAddress* out) {
    if (size == 0)
        size = 1;
    u32 snap_slot;
    const WindowSnapshot* snap = snap_enter(&snap_slot);
    bool in_window = false;
    bool snap_done = false;
    if (snap) {
        const Window* w = snapshot_find_window(snap, address);
        if (w && size <= w->end - address) {
            if (!w->own_heap) {
                fill(w, address, out);
                in_window = true;
            } else {
                // Private snapshot hit: lease on the live entry under the lock (never borrowed).
                snap_leave(snap_slot);
                snap_done = true;
                AcquireSRWLockShared(&g_windows.lock);
                const Window* live = find_window(address);
                if (live && live->own_heap && size <= live->end - address) {
                    live->buffer->AddRef();
                    fill(live, address, out);
                    ReleaseSRWLockShared(&g_windows.lock);
                    return true;
                }
                ReleaseSRWLockShared(&g_windows.lock);
            }
        }
    }
    if (!snap_done)
        snap_leave(snap_slot);
    if (in_window)
        return true;
    // Keep existing translations valid; only new windows are unavailable.
    if (InterlockedCompareExchange(&g_open_heap_unsupported, 0, 0))
        return false;

    MemBlock block;
    if (!mem_bound_physical_block((const void*)address, size, &block))
        return false;
    block = window_extent(block, address, size);

    u32 chunk;
    u64 chunk_offset;
    if (!mem_linear_location(block.host, &chunk, &chunk_offset))
        return false;
    bool open_chunk =
        allow_open_chunk && (gpu_window_chunk_open(chunk) || gpu_window_chunk_count() < GPU_ALIAS_CHUNK_WINDOW_CAP);
    const ChunkWindow* cw = chunk_window(chunk, block.host - chunk_offset, open_chunk);
    if (!cw)
        return false;

    Window entry = {(u64)block.base, (u64)block.base + block.size, cw->desktop_address + chunk_offset,
                    cw->buffer,      chunk_offset,                 false, false};

    AcquireSRWLockExclusive(&g_windows.lock);
    const Window* w = find_window(address);
    if (!(w && size <= w->end - address)) {
        if (g_windows.list.count == g_windows.list.capacity) {
            u32 capacity = g_windows.list.capacity ? g_windows.list.capacity * 2 : 64;
            Window* grown = (Window*)realloc(g_windows.list.entries, capacity * sizeof(Window));
            if (!grown)
                FATAL("out of memory tracking GPU windows");
            g_windows.list.entries = grown;
            g_windows.list.capacity = capacity;
        }
        remove_windows_locked(entry.base, entry.end, false);
        u32 at = windows_at_or_below(entry.base);
        memmove(&g_windows.list.entries[at + 1], &g_windows.list.entries[at],
                (g_windows.list.count - at) * sizeof(Window));
        g_windows.list.entries[at] = entry;
        g_windows.list.count++;
        publish_window_snapshot_locked();
        w = &g_windows.list.entries[at];
    }
    if (w->own_heap)
        w->buffer->AddRef(); // caller's lease (an existing private window may satisfy this)
    fill(w, address, out);
    ReleaseSRWLockExclusive(&g_windows.lock);
    return true;
}

static void mirror_remove(u64 start, u64 end) {
    AcquireSRWLockExclusive(&g_mirror.lock);
    for (u32 i = 0; i < g_mirror.high; i++)
        if (g_mirror.blocks[i].used && g_mirror.blocks[i].base < end &&
            g_mirror.blocks[i].base + MIRROR_BLOCK > start)
            g_mirror.blocks[i].used = false;
    ReleaseSRWLockExclusive(&g_mirror.lock);
}

// Title mappings changed: translations over those pages may lead to the wrong frames, or memory
// that is gone. Drop them (the next access translates again) and close the private windows there.
static void on_mapping_changed(const u8* base, u64 size) {
    u64 start = (u64)base, end = (u64)base + size;
    mirror_remove(start, end);
    AcquireSRWLockExclusive(&g_windows.lock);
    u32 count = g_windows.list.count;
    remove_windows_locked(start, end, true);
    bool dropped = g_windows.list.count != count;
    if (dropped)
        publish_window_snapshot_locked();
    for (u32 i = 0; i < g_windows.replaced_count;) {
        PrivateWindow& r = g_windows.replaced[i];
        if (r.base < end && r.end > start) {
            queue_removed_span(r.base, r.end);
            gpu_retire(r.buffer);
            r = g_windows.replaced[--g_windows.replaced_count];
        } else {
            i++;
        }
    }
    if (dropped && InterlockedIncrement(&g_generation) == 0)
        InterlockedIncrement(&g_generation);
    ReleaseSRWLockExclusive(&g_windows.lock);
}

void gpu_window_init() {
    mem_add_mapping_listener(on_mapping_changed);
}
