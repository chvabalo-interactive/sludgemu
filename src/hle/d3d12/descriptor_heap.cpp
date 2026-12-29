// Console ID3D12DescriptorHeap.

#include <malloc.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "common/log.h"
#include "common/profile.h"
#include "core/memory.h"
#include "gpu/address_directory.h"
#include "gpu/formats.h"
#include "gpu/gpu.h"
#include "gpu/gpu_window.h"
#include "gpu/page_entries.h"
#include "gpu/page_tables.h"
#include "gpu/upload_attempt.h"
#include "gpu/shader_programs.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/command_list.h"
#include "hle/d3d12/d3d12_tables.h"
#include "hle/d3d12/descriptor_mirror_cache.h"
#include "hle/d3d12/target_tiles.h"
#include "hle/d3d12/texture_sync.h"
#include "hle/d3d12/view_records.h"
#include "hle/d3d12/views.h"
#include "hle/xmem/xmem.h"

static const GUID* const k_descriptor_heap_iids[] = {&__uuidof(ID3D12Object), &__uuidof(ID3D12DeviceChild),
                                                     &__uuidof(ID3D12Pageable),
                                                     &__uuidof(ID3D12DescriptorHeap)};

static void descriptor_heap_destroy(void* object);

static const ConsoleClass k_descriptor_heap_class = {"ID3D12DescriptorHeap", k_descriptor_heap_iids,
                                                     ARRAY_COUNT(k_descriptor_heap_iids),
                                                     descriptor_heap_destroy};

static void* const* g_descriptor_heap_table = nullptr;

// Desktop limits for shader-visible heaps: what the device reports, at least the tier 3 minimum.
// Heaps over the limit give 1/RELOCATION_SHARE of the desktop heap to relocated tables: room for the tables
// of every frame in flight, as work whose tables find none is skipped. Titles that write their tables round
// the heap have about the same part of any range of it in flight, so a larger ring fills less even though
// more tables go there: at 1/8, a heap of 1.25 million slots fills it with under a third of them in flight.
#define RELOCATION_SHARE 4
static u32 g_max_visible_resources = 1000000;
static u32 g_max_visible_samplers = 2048;

static u32 g_desktop_stride[D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES];

static u64 descriptor_memory_attributes(u64 size) {
    return xmem_d3d_attributes(XMEM_D3D_OBJECT_RESOURCE, XMEM_TYPE_GRAPHICS_CACHEABLE, size, MEM_PAGE_SIZE,
                               true);
}

// --- heap registry: console handle -> heap, desktop CPU descriptor -> heap ---------------------------

struct HeapEntry {
    u64 base;
    u64 end;
    ConsoleDescriptorHeap* heap;
};

struct HeapSnapshot {
    u64 seq;
    u32 count;
    HeapSnapshot* retired_next;
    HeapEntry entries[1]; // sorted by base, non-overlapping (by_console)
};

// Every live heap indexed by its console memory (handles titles pass).
static struct {
    HeapEntry* by_console; // sorted by base, non-overlapping
    u32 count;
    u32 capacity;
    SRWLOCK lock;
    HeapSnapshot* retired;
    u64 snap_seq;
} g_heaps = {nullptr, 0, 0, SRWLOCK_INIT, nullptr, 0};

// Readers find heaps in the published snapshot without the lock or per-call atomic fences: each thread
// claims one cache-line-padded reader slot once and increments/decrements its own `depth` with a compiler
// barrier only. Writers swap `g_heaps_snap` and call `FlushProcessWriteBuffers()` before scanning `depth`
// across all slots, guaranteeing any reader holding an older snapshot has published `depth > 0` and any
// reader starting after the flush observes the new snapshot. Threads beyond the 256-slot table fall back
// to an atomic overflow counter.
#define HEAP_SNAP_READER_SLOTS 256u
#define HEAP_SNAP_OVERFLOW     (~0u)
struct alignas(64) HeapSnapReaderSlot {
    volatile long tid;   // 0: unclaimed, else GetCurrentThreadId()
    volatile long depth; // > 0 while owning thread reads g_heaps_snap
    u64 last_seq;        // ABA-safe HeapSnapshot::seq for 1-entry MRU heap cache
    u64 last_base;
    u64 last_end;
    ConsoleDescriptorHeap* last_heap;
};
alignas(64) static const HeapSnapshot* volatile g_heaps_snap = nullptr;
static HeapSnapReaderSlot g_heaps_snap_readers[HEAP_SNAP_READER_SLOTS];
alignas(64) static volatile long g_heaps_snap_overflow = 0;

static inline u32 heap_snap_slot_for_thread() {
    long tid = (long)GetCurrentThreadId();
    u32 start = ((u32)tid * 0x9E3779B1u) >> 24;
    for (u32 n = 0; n < HEAP_SNAP_READER_SLOTS; n++) {
        u32 idx = (start + n) & (HEAP_SNAP_READER_SLOTS - 1);
        long cur = g_heaps_snap_readers[idx].tid;
        if (cur == tid)
            return idx;
        if (cur == 0) {
            long prev = InterlockedCompareExchange(&g_heaps_snap_readers[idx].tid, tid, 0);
            if (prev == 0 || prev == tid)
                return idx;
        }
    }
    return HEAP_SNAP_OVERFLOW;
}

static inline const HeapSnapshot* heap_snap_enter(u32* slot_out) {
    u32 slot = heap_snap_slot_for_thread();
    *slot_out = slot;
    if (slot != HEAP_SNAP_OVERFLOW) {
        HeapSnapReaderSlot& s = g_heaps_snap_readers[slot];
        s.depth = s.depth + 1;
        _ReadWriteBarrier(); // writer calls FlushProcessWriteBuffers() before reading depth
    } else {
        InterlockedIncrement(&g_heaps_snap_overflow);
    }
    return g_heaps_snap;
}

static inline void heap_snap_leave(u32 slot) {
    if (slot != HEAP_SNAP_OVERFLOW) {
        _ReadWriteBarrier(); // x86-64 TSO: snapshot reads complete before depth store is visible
        HeapSnapReaderSlot& s = g_heaps_snap_readers[slot];
        s.depth = s.depth - 1;
    } else {
        InterlockedDecrement(&g_heaps_snap_overflow);
    }
}

static void publish_heap_snapshot_locked() {
    usize bytes =
        offsetof(HeapSnapshot, entries) + (usize)(g_heaps.count ? g_heaps.count : 1) * sizeof(HeapEntry);
    HeapSnapshot* snap = (HeapSnapshot*)malloc(bytes);
    if (!snap)
        FATAL("out of memory tracking descriptor heaps");
    snap->seq = ++g_heaps.snap_seq;
    snap->count = g_heaps.count;
    snap->retired_next = nullptr;
    if (g_heaps.count)
        memcpy(snap->entries, g_heaps.by_console, (usize)g_heaps.count * sizeof(HeapEntry));
    HeapSnapshot* prev = (HeapSnapshot*)InterlockedExchangePointer((void* volatile*)&g_heaps_snap, snap);
    if (prev) {
        prev->retired_next = g_heaps.retired;
        g_heaps.retired = prev;
    }
    if (!g_heaps.retired)
        return;
    FlushProcessWriteBuffers();
    bool all_zero = InterlockedCompareExchange(&g_heaps_snap_overflow, 0, 0) == 0;
    for (u32 i = 0; all_zero && i < HEAP_SNAP_READER_SLOTS; i++) {
        if (g_heaps_snap_readers[i].depth != 0)
            all_zero = false;
    }
    if (all_zero) {
        while (HeapSnapshot* r = g_heaps.retired) {
            g_heaps.retired = r->retired_next;
            free(r);
        }
    }
}

static const HeapEntry* snapshot_entry_holding(const HeapSnapshot* snap, u64 address) {
    u32 lo = 0, hi = snap->count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (snap->entries[mid].base <= address)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo > 0 && address < snap->entries[lo - 1].end ? &snap->entries[lo - 1] : nullptr;
}

static u32 entries_at_or_below(const HeapEntry* entries, u64 address) {
    u32 lo = 0, hi = g_heaps.count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (entries[mid].base <= address)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// The heap whose range in `entries` holds `address`, or nullptr. Under the lock.
static ConsoleDescriptorHeap* heap_holding(const HeapEntry* entries, u64 address) {
    u32 at = entries_at_or_below(entries, address);
    return at > 0 && address < entries[at - 1].end ? entries[at - 1].heap : nullptr;
}

static void insert_entry(HeapEntry* entries, HeapEntry entry) {
    u32 at = entries_at_or_below(entries, entry.base);
    memmove(&entries[at + 1], &entries[at], (g_heaps.count - at) * sizeof(HeapEntry));
    entries[at] = entry;
}

static void remove_entry(HeapEntry* entries, u64 base, ConsoleDescriptorHeap* heap) {
    u32 at = entries_at_or_below(entries, base);
    if (at > 0 && entries[at - 1].heap == heap)
        memmove(&entries[at - 1], &entries[at], (g_heaps.count - at) * sizeof(HeapEntry));
}

static void register_heap(ConsoleDescriptorHeap* heap) {
    AcquireSRWLockExclusive(&g_heaps.lock);
    if (g_heaps.count == g_heaps.capacity) {
        u32 capacity = g_heaps.capacity ? g_heaps.capacity * 2 : 64;
        HeapEntry* by_console = (HeapEntry*)realloc(g_heaps.by_console, capacity * sizeof(HeapEntry));
        if (!by_console)
            FATAL("out of memory tracking descriptor heaps");
        g_heaps.by_console = by_console;
        g_heaps.capacity = capacity;
    }
    u64 base = (u64)heap->memory;
    insert_entry(g_heaps.by_console, {base, base + (u64)heap->desc.NumDescriptors * heap->stride, heap});
    g_heaps.count++;
    publish_heap_snapshot_locked();
    ReleaseSRWLockExclusive(&g_heaps.lock);
}

// --- slots the title writes by memory ----------------------------------------------------------------
//
// Tables are mirrored when bound and again when their list is submitted, and views made through the API
// are written at once; but programs also index the heap from their data (bindless), reaching slots no
// table covers, which titles fill by copying descriptor memory themselves. So the same-index part of a
// shader-visible resource heap is write-watched in chunks: a write ends a chunk's watch, and the next
// submission arms it again and mirrors its slots (unchanged ones cost a compare, see mirror_slot). The
// relocation ring needs none: its tables are mirrored from their slots when used.
#define HEAP_WATCH_CHUNK  KiB(64)
#define HEAP_WATCH_CLIENT 0x48454150u // "HEAP": the watches' owner (see mem_watch_writes)

// Shader-visible slot updates (visible descriptor, heap->shown, heap->native, shadow_cpu) are
// serialized per 512-slot desktop stripe so concurrent sync_written, mirror_tables, write_record,
// write_cbv, and publish calls can never desync a descriptor from its shown reference. Identity stripes
// (< identity_count) and relocation-ring stripes (>= identity_count) hash into disjoint halves of the
// 256 lock stripes so recording workers closing relocated tables never contend with sync_written or
// view writes on identity slots.
#define HEAP_SLOT_LOCK_SHIFT                                                                                 \
    9u // 512 slots (16 KiB of resource descriptors; 4 stripes per 64 KiB watch chunk)
#define HEAP_SLOT_LOCK_GRANULARITY (1u << HEAP_SLOT_LOCK_SHIFT)
#define HEAP_SLOT_LOCK_STRIPES     256u
static_assert(HEAP_WATCH_CHUNK % (HEAP_SLOT_LOCK_GRANULARITY * CONSOLE_DESCRIPTOR_SIZE_RESOURCE) == 0,
              "resource watch chunk must be an exact multiple of one 512-slot lock stripe");
static_assert(HEAP_SLOT_LOCK_STRIPES == 256u, "disjoint identity/relocation lock split expects 256 stripes");

struct alignas(64) HeapSlotLock {
    SRWLOCK lock;
};

static inline u32 heap_slot_lock_stripe(const ConsoleDescriptorHeap* heap, u32 desktop_index) {
    u32 s = desktop_index >> HEAP_SLOT_LOCK_SHIFT;
    u32 split = heap->identity_count >> HEAP_SLOT_LOCK_SHIFT;
    return s < split ? (s & 127u) : (128u + (s & 127u));
}

static inline SRWLOCK* heap_slot_lock(ConsoleDescriptorHeap* heap, u32 desktop_index) {
    return &heap->slot_locks[heap_slot_lock_stripe(heap, desktop_index)].lock;
}

struct NativeUavCache;

// Copies into shader-visible slots, made together under the slot's exclusive HeapSlotLock.
#define COPY_BATCH_CAP 512u
struct DescriptorCopyBatch {
    D3D12_CPU_DESCRIPTOR_HANDLE dst[COPY_BATCH_CAP];
    D3D12_CPU_DESCRIPTOR_HANDLE src[COPY_BATCH_CAP];
    u64 src_base[COPY_BATCH_CAP]; // source CPU descriptor heap base
    D3D12_CPU_DESCRIPTOR_HANDLE read[COPY_BATCH_CAP]; // the same for the slots' read-only views
    u32 count;
    NativeUavCache* uav_cache; // worker-private CPU-only raw UAV cache whose batch_epoch advances on flush
};

// Batches 36-byte descriptor shadow records in L1D before streaming contiguous runs into write-combined
// GPU_UPLOAD shadow_cpu memory, eliminating partial PCIe WC line evictions caused by interleaving
// CreateUnorderedAccessView writes to the shader-visible descriptor heap.
#define SHADOW_BATCH_CAP 256u
struct ShadowWriteBatch {
    u32 desktop_index[SHADOW_BATCH_CAP];
    u32 records[SHADOW_BATCH_CAP][SHADER_SHADOW_RECORD_BYTES / 4];
    u32 count;
};

// Per-pass deferred release & ref-transfer cache for show_record(): avoids dropping a displaced record's ref
// only to immediately re-acquire it in another slot of the same submission (eliminating refs==0 SRWLock
// resurrections), and coalesces multiple releases of the same record into one view_records_release_n call.
#define SHOW_BATCH_SLOTS 1024u
#define SHOW_BATCH_PROBE 16u
struct ShowRecordBatch {
    u64 id[SHOW_BATCH_SLOTS];
    u32 count[SHOW_BATCH_SLOTS];
    u16 used[SHOW_BATCH_SLOTS];
    u32 active;
    u32 used_count;
    bool id_zeroed;
};

// Two-phase batch for heap->shown updates: collects displaced old refs into ShowRecordBatch BEFORE
// acquiring new refs, cancelling both forward and backward record reuse with zero atomics and coalescing
// remaining additions into one view_records_add_ref_n call per unique record id.
#define PENDING_SHOW_CAP  512u
#define PENDING_SHOW_HASH 1024u
struct PendingShowBatch {
    u32 desktop_index[PENDING_SHOW_CAP];
    u64 new_id[PENDING_SHOW_CAP];
    u8 had_cur[PENDING_SHOW_CAP];
    u32 type_word[PENDING_SHOW_CAP];
    u32 console_index[PENDING_SHOW_CAP];
    u16 entry_slot[PENDING_SHOW_CAP];
    u64 agg_id[PENDING_SHOW_HASH];
    u32 agg_cnt[PENDING_SHOW_HASH];
    u8 agg_ok[PENDING_SHOW_HASH];
    u16 agg_used[PENDING_SHOW_CAP];
    u32 count;
    bool agg_zeroed;
};

// 8-entry MRU window span cache for mirror_native_constant_buffer(): avoids repeated gpu_window_find_span()
// locks, binary searches, and AddRef/Release churn across multi-window CBV tables.
#define WINDOW_CACHE_ENTRIES 8u
struct WindowCacheEntry {
    u64 base;
    u64 end;
    u64 buffer_offset;
    u64 desktop_address;
    ID3D12Resource* buffer;
    u32 gen;
    bool permanent;
    bool escaped;
};

struct WindowCache {
    WindowCacheEntry entries[WINDOW_CACHE_ENTRIES];
    u32 count;
    u32 evict;
};

static void window_cache_reset(WindowCache* wc) {
    if (!wc)
        return;
    for (u32 i = 0; i < wc->count; i++) {
        if (wc->entries[i].buffer) {
            if (!wc->entries[i].permanent)
                wc->entries[i].buffer->Release();
            wc->entries[i].buffer = nullptr;
        }
        wc->entries[i].base = 0;
        wc->entries[i].end = 0;
        wc->entries[i].gen = 0;
        wc->entries[i].permanent = false;
        wc->entries[i].escaped = false;
    }
    wc->count = 0;
    wc->evict = 0;
}

static void desc_pt_unpin_n(u64 base, u64 bytes, u32 n) {
    gpu_page_tables_view_unpin_n(base, bytes, n);
}

static void desc_pt_pin_batch_flush(DescPtPinBatch* pb) {
    if (!pb)
        return;
    desc_pt_pin_flush(pb, desc_pt_unpin_n);
}

static void desc_pt_pin_batch_release(DescPtPinBatch* pb, u64 address, u64 bytes) {
    u64 pbase = 0, pbytes = 0;
    if (!pb || !pt_canonical_span(address, bytes, &pbase, &pbytes)) {
        gpu_page_tables_view_unpin(address, bytes);
        return;
    }
    desc_pt_pin_release(pb, pbase, pbytes, desc_pt_unpin_n);
}

static GpuPtFastKind desc_pt_classify_and_pin(DescPtPinBatch* pb, u64 address, u64 bytes, GpuAccess access,
                                              bool want_pin, GpuAddress* out, bool* out_pinned) {
    *out_pinned = false;
    if (!want_pin)
        return gpu_page_tables_classify_fast(address, bytes, access, 0, out);
    u64 pbase = 0, pbytes = 0;
    if (!pb || !pt_canonical_span(address, bytes, &pbase, &pbytes)) {
        GpuPtFastKind k = gpu_page_tables_classify_fast(address, bytes, access, 1, out);
        if (k == GPU_PT_FAST_READY)
            *out_pinned = true;
        return k;
    }
    u32 idx = desc_pt_pin_find(pb, pbase, pbytes);
    if (idx < DESC_PT_PIN_SLOTS && pb->entries[idx].credits > 0) {
        // Batch already owns live view_refs pins over [pbase, pbase + pbytes): Dekker-safe without a new
        // atomic increment before checking page_ready_fast.
        GpuPtFastKind k = gpu_page_tables_classify_fast(address, bytes, access, 0, out);
        if (k == GPU_PT_FAST_READY) {
            desc_pt_pin_take_credit(pb, idx);
            *out_pinned = true;
        }
        return k;
    }
    u32 bulk = idx < DESC_PT_PIN_SLOTS ? desc_pt_pin_bulk_count(pbytes) : 0u;
    if (bulk) {
        GpuPtFastKind k = gpu_page_tables_classify_fast(address, bytes, access, (LONG)bulk, out);
        if (k == GPU_PT_FAST_READY) {
            desc_pt_pin_note_acquired(pb, pbase, pbytes, bulk - 1u, desc_pt_unpin_n);
            *out_pinned = true;
        }
        return k;
    }
    GpuPtFastKind k = gpu_page_tables_classify_fast(address, bytes, access, 1, out);
    if (k == GPU_PT_FAST_READY) {
        *out_pinned = true;
        desc_pt_pin_note_acquired(pb, pbase, pbytes, 0, desc_pt_unpin_n);
    }
    return k;
}

static void flush_copy_batch(DescriptorCopyBatch* b, D3D12_DESCRIPTOR_HEAP_TYPE type);
static void push_copy_batch(DescriptorCopyBatch* b, D3D12_DESCRIPTOR_HEAP_TYPE type,
                            D3D12_CPU_DESCRIPTOR_HANDLE dst, D3D12_CPU_DESCRIPTOR_HANDLE src,
                            u64 src_base = 0, D3D12_CPU_DESCRIPTOR_HANDLE read = {});
static void flush_shadow_batch(ConsoleDescriptorHeap* heap, ShadowWriteBatch* swb);
static void flush_pending_show(ConsoleDescriptorHeap* heap, PendingShowBatch* psb, ShowRecordBatch* sb);
static void flush_show_batch(ShowRecordBatch* sb, D3D12_DESCRIPTOR_HEAP_TYPE type);
static void write_shadow(ConsoleDescriptorHeap* heap, u32 desktop_index, const u8* console, const u32* view);
static void mirror_range(ConsoleDescriptorHeap* heap, u32 first, u32 count, u32 desktop_first,
                         DescriptorCopyBatch* copy_batch = nullptr, PendingShowBatch* psb = nullptr,
                         ShowRecordBatch* sb = nullptr, WindowCache* wc = nullptr,
                         DescPtPinBatch* pb = nullptr, ShadowWriteBatch* swb = nullptr);
static void mirror_range_locked(ConsoleDescriptorHeap* heap, u32 first, u32 count, u32 desktop_first,
                                DescriptorCopyBatch* copy_batch, PendingShowBatch* psb, ShowRecordBatch* sb,
                                WindowCache* wc, DescPtPinBatch* pb = nullptr,
                                ShadowWriteBatch* swb = nullptr);

static struct {
    volatile long chunks;          // chunks mirrored again so far
    volatile long next_log;        // the count logged next
    volatile s64 last_log_ms;      // periodic 30s delta log timestamp
    volatile long last_log_chunks; // chunk count at last periodic log
} g_written;

static void watch_chunk_batch(ConsoleDescriptorHeap* heap, const u32* chunks, u32 count) {
    u64 limit = (u64)heap->identity_count * heap->stride;
    u32 pos = 0;
    while (pos < count) {
        MemWatchTakeOp ops[256];
        u32 n = count - pos;
        if (n > ARRAY_COUNT(ops))
            n = ARRAY_COUNT(ops);
        for (u32 i = 0; i < n; i++) {
            u64 begin = (u64)chunks[pos + i] * HEAP_WATCH_CHUNK;
            u64 end = begin + HEAP_WATCH_CHUNK;
            if (end > limit)
                end = limit;
            ops[i] = {heap->memory + begin, end - begin, true, false};
        }
        mem_watch_and_take_batch(ops, n, HEAP_WATCH_CLIENT, nullptr);
        pos += n;
    }
}

static inline u32 watch_chunk_for_stripe(const ConsoleDescriptorHeap* heap, u32 stripe) {
    return (u32)((((u64)stripe << HEAP_SLOT_LOCK_SHIFT) * heap->stride) / HEAP_WATCH_CHUNK);
}

static void clear_chunk_stripe_gens(ConsoleDescriptorHeap* heap, u32 chunk) {
    if (!heap->stripe_gen || !heap->stride)
        return;
    u32 per_chunk = HEAP_WATCH_CHUNK / heap->stride;
    u32 s0 = (chunk * per_chunk) >> HEAP_SLOT_LOCK_SHIFT;
    u32 s1 = ((chunk + 1) * per_chunk + HEAP_SLOT_LOCK_GRANULARITY - 1) >> HEAP_SLOT_LOCK_SHIFT;
    if (s1 > heap->stripe_count)
        s1 = heap->stripe_count;
    for (u32 s = s0; s < s1; s++)
        InterlockedExchange((volatile long*)&heap->stripe_gen[s], 0);
}

static void on_heap_written(u64 base, u64 size, MemWriteKind kind) {
    if (kind == MEM_DEVICE_WROTE_FRAMES || !size)
        return; // frames show at addresses too, reported there
    AcquireSRWLockShared(&g_heaps.lock);
    ConsoleDescriptorHeap* heap = heap_holding(g_heaps.by_console, base);
    if (heap && heap->written) {
        u64 first = (base - (u64)heap->memory) / HEAP_WATCH_CHUNK;
        u64 last = (base + size - 1 - (u64)heap->memory) / HEAP_WATCH_CHUNK;
        for (u64 c = first; c <= last && c < heap->watch_chunks; c++) {
            s64 bit = (s64)(1ull << (c % 64));
            if (!(InterlockedOr64(&heap->written[c / 64], bit) & bit))
                InterlockedIncrement(&heap->written_pending);
            clear_chunk_stripe_gens(heap, (u32)c);
        }
    }
    ReleaseSRWLockShared(&g_heaps.lock);
}

// Watches the same-index slots of a new shader-visible resource heap.
static void watch_heap(ConsoleDescriptorHeap* heap) {
    u64 bytes = (u64)heap->identity_count * heap->stride;
    heap->watch_chunks = (u32)((bytes + HEAP_WATCH_CHUNK - 1) / HEAP_WATCH_CHUNK);
    if (!heap->watch_chunks)
        return;
    heap->written = (volatile s64*)calloc((heap->watch_chunks + 63) / 64, sizeof(s64));
    if (!heap->written) {
        LOG_E("d3d12", "out of memory for a descriptor heap's write watch: slots the title copies itself "
                       "are seen only through tables");
        return;
    }
    heap->stripe_count = (heap->identity_count + HEAP_SLOT_LOCK_GRANULARITY - 1) >> HEAP_SLOT_LOCK_SHIFT;
    heap->stripe_gen = heap->stripe_count ? (volatile u32*)calloc(heap->stripe_count, sizeof(u32)) : nullptr;
    u64 page_base = ALIGN_DOWN((u64)heap->memory, MEM_PAGE_SIZE);
    u64 watch_end = (u64)heap->memory + bytes;
    u32 page_count = (u32)((ALIGN_UP(watch_end, MEM_PAGE_SIZE) - page_base) >> MEM_PAGE_SHIFT);
    heap->writable_page_base = page_base;
    heap->writable_page_count = page_count;
    heap->writable_pages = page_count ? (u8* volatile*)calloc(page_count, sizeof(u8*)) : nullptr;
    u32 batch[256];
    u32 bn = 0;
    for (u32 c = 0; c < heap->watch_chunks; c++) {
        batch[bn++] = c;
        if (bn == ARRAY_COUNT(batch)) {
            watch_chunk_batch(heap, batch, bn);
            bn = 0;
        }
    }
    if (bn)
        watch_chunk_batch(heap, batch, bn);
}

static void unwatch_heap(ConsoleDescriptorHeap* heap) {
    if (!heap->written)
        return;
    for (u32 c = 0; c < heap->watch_chunks; c++) {
        u64 begin = (u64)c * HEAP_WATCH_CHUNK;
        u64 end = (u64)heap->identity_count * heap->stride;
        if (end > begin + HEAP_WATCH_CHUNK)
            end = begin + HEAP_WATCH_CHUNK;
        mem_unwatch_writes(heap->memory + begin, end - begin, HEAP_WATCH_CLIENT);
    }
    free((void*)heap->written);
    heap->written = nullptr;
    free((void*)heap->stripe_gen);
    heap->stripe_gen = nullptr;
    heap->stripe_count = 0;
    free((void*)heap->writable_pages);
    heap->writable_pages = nullptr;
    heap->writable_page_count = 0;
    heap->writable_page_base = 0;
}

static void drop_writable_pages_in(const u8* base, u64 size) {
    if (!size)
        return;
    u64 lo = (u64)base;
    u64 hi = lo + size;
    AcquireSRWLockShared(&g_heaps.lock);
    for (u32 i = 0; i < g_heaps.count; i++) {
        ConsoleDescriptorHeap* heap = g_heaps.by_console[i].heap;
        if (!heap->writable_pages || !heap->writable_page_count)
            continue;
        u64 hlo = heap->writable_page_base;
        u64 hhi = hlo + ((u64)heap->writable_page_count << MEM_PAGE_SHIFT);
        if (hi <= hlo || lo >= hhi)
            continue;
        u64 clo = lo > hlo ? lo : hlo;
        u64 chi = hi < hhi ? hi : hhi;
        u32 first_pg = (u32)((clo - hlo) >> MEM_PAGE_SHIFT);
        u32 last_pg = (u32)((chi - hlo + MEM_PAGE_SIZE - 1) >> MEM_PAGE_SHIFT);
        if (last_pg > heap->writable_page_count)
            last_pg = heap->writable_page_count;
        InterlockedIncrement(&heap->writable_generation); // before the pages go: resolves meanwhile see it
        for (u32 pg = first_pg; pg < last_pg; pg++)
            InterlockedExchangePointer((void* volatile*)&heap->writable_pages[pg], nullptr);
    }
    ReleaseSRWLockShared(&g_heaps.lock);
}

// A physical alias can appear outside the range of any open window.
static volatile LONG64 g_binding_mapping_epoch = 1;

static void on_heap_mapping_changed(const MemChange* changes, u32 count) {
    InterlockedIncrement64(&g_binding_mapping_epoch);
    for (u32 i = 0; i < count; i++)
        drop_writable_pages_in(changes[i].base, changes[i].size);
}

static u8* resolve_writable_page(ConsoleDescriptorHeap* heap, u32 pg) {
    u64 page_va = heap->writable_page_base + ((u64)pg << MEM_PAGE_SHIFT);
    u64 heap_start = (u64)heap->memory;
    u64 heap_end = heap_start + (u64)heap->desc.NumDescriptors * heap->stride;
    u64 lo = page_va > heap_start ? page_va : heap_start;
    u64 hi = page_va + MEM_PAGE_SIZE < heap_end ? page_va + MEM_PAGE_SIZE : heap_end;
    u8* host_page = (u8*)page_va;
    long generation = InterlockedCompareExchange(&heap->writable_generation, 0, 0);
    if (lo < hi) {
        mem_prepare((const void*)lo, hi - lo);
        MemBlock blk;
        if (mem_backing_block((const void*)lo, &blk) && (u64)blk.base <= page_va &&
            (u64)blk.base + blk.size >= hi) {
            host_page = blk.host + (page_va - (u64)blk.base);
        }
    }
    // Kept only if no mapping change came meanwhile (it may have cleared the page before this resolve
    // finished); otherwise this write goes through the heap's own address, which is always right.
    InterlockedExchangePointer((void* volatile*)&heap->writable_pages[pg], host_page);
    if (InterlockedCompareExchange(&heap->writable_generation, 0, 0) != generation) {
        InterlockedExchangePointer((void* volatile*)&heap->writable_pages[pg], nullptr);
        return (u8*)page_va;
    }
    return host_page;
}

void console_descriptor_write_bytes(ConsoleDescriptorHeap* heap, u8* console_dest, const void* src,
                                    usize bytes) {
    if (!bytes)
        return;
    u64 watch_end = (u64)heap->memory + (u64)heap->identity_count * heap->stride;
    if (!heap->written || !heap->writable_pages || (u64)console_dest >= watch_end) {
        memcpy(console_dest, src, bytes);
        return;
    }
    u64 va0 = (u64)console_dest;
    u64 off0 = va0 & (MEM_PAGE_SIZE - 1);
    if (bytes <= MEM_PAGE_SIZE && off0 <= MEM_PAGE_SIZE - bytes && va0 + bytes <= watch_end) {
        u32 pg = (u32)((va0 - heap->writable_page_base) >> MEM_PAGE_SHIFT);
        if (pg < heap->writable_page_count) {
            u8* host_page = heap->writable_pages[pg];
            if (!host_page)
                host_page = resolve_writable_page(heap, pg);
            memcpy(host_page + off0, src, bytes);
            return;
        }
    }
    u8* dst = console_dest;
    const u8* s = (const u8*)src;
    usize rem = bytes;
    while (rem > 0) {
        u64 va = (u64)dst;
        if (va >= watch_end) {
            memcpy(dst, s, rem);
            break;
        }
        u32 pg = (u32)((va - heap->writable_page_base) >> MEM_PAGE_SHIFT);
        if (pg >= heap->writable_page_count) {
            memcpy(dst, s, rem);
            break;
        }
        u8* host_page = heap->writable_pages[pg];
        if (!host_page)
            host_page = resolve_writable_page(heap, pg);
        u64 page_off = va & (MEM_PAGE_SIZE - 1);
        usize chunk = (usize)(MEM_PAGE_SIZE - page_off);
        if (chunk > rem)
            chunk = rem;
        memcpy(host_page + page_off, s, chunk);
        dst += chunk;
        s += chunk;
        rem -= chunk;
    }
}

void console_descriptor_copy_bytes(const DescriptorSlot& dest, const DescriptorSlot& src, u32 count) {
    usize total = (usize)count * dest.heap->stride;
    if (!total || (dest.heap == src.heap && dest.index == src.index))
        return;
    if (!dest.heap->written || !dest.heap->writable_pages || dest.index >= dest.heap->identity_count) {
        memmove(dest.console, src.console, total);
        return;
    }
    bool overlaps =
        dest.heap == src.heap && dest.index < src.index + count && src.index < dest.index + count;
    if (!overlaps) {
        console_descriptor_write_bytes(dest.heap, dest.console, src.console, total);
        return;
    }
    u8 tmp[1024];
    if (dest.index < src.index) {
        usize pos = 0;
        while (pos < total) {
            usize chunk = total - pos;
            if (chunk > sizeof(tmp))
                chunk = sizeof(tmp);
            memcpy(tmp, src.console + pos, chunk);
            console_descriptor_write_bytes(dest.heap, dest.console + pos, tmp, chunk);
            pos += chunk;
        }
    } else {
        usize pos = total;
        while (pos > 0) {
            usize chunk = pos > sizeof(tmp) ? sizeof(tmp) : pos;
            pos -= chunk;
            memcpy(tmp, src.console + pos, chunk);
            console_descriptor_write_bytes(dest.heap, dest.console + pos, tmp, chunk);
        }
    }
}

// Serializes console_descriptor_sync_written() across concurrent command queues so a secondary queue
// cannot observe written_pending == 0 and submit GPU work before an in-flight mirror pass finishes.
static SRWLOCK g_sync_written_lock = SRWLOCK_INIT;
static volatile long g_sync_written_in_flight = 0;

// Persistent worker pool for parallelizing large written-descriptor mirror passes across the 64
// 512-slot striped HeapSlotLocks (4 stripes per 64 KiB HEAP_WATCH_CHUNK).
#define DESC_SYNC_WORKERS 4u
#define DESC_SYNC_PAR_MIN 8u // minimum 512-slot stripes (= 2 dirty 64 KiB watch chunks)

struct NativeUavCache {
    NativeUavTagCache tags;
    ID3D12DescriptorHeap* heap;
    u64 cpu_start;
    u32 stride;
    bool failed;
};

struct DescSyncScratch {
    DescriptorCopyBatch copy_batch;
    ShadowWriteBatch swb;
    PendingShowBatch psb;
    ShowRecordBatch sb;
    WindowCache wc;
    DescPtPinBatch pb;
    NativeUavCache uav_cache;
    bool in_use;
};

static inline void desc_sync_scratch_init(DescSyncScratch* s) {
    s->copy_batch.count = 0;
    s->copy_batch.uav_cache = &s->uav_cache;
    s->swb.count = 0;
    s->psb.count = 0;
    s->psb.agg_zeroed = false;
    s->sb.active = 0;
    s->sb.used_count = 0;
    s->sb.id_zeroed = false;
    s->wc.count = 0;
    s->wc.evict = 0;
    desc_pt_pin_init(&s->pb);
}

// Lock-free thread-affine scratch table for mirror_heap_tables(): each command-recording thread claims its
// own slot once, eliminating global pool lock contention and cross-core L2 cache migration of the 256 KiB
// NativeUavCache while avoiding per-call ~56 KiB stack probing.
#define MIRROR_THREAD_SLOTS 32u
struct alignas(64) MirrorThreadSlot {
    volatile long tid;
    DescSyncScratch* scratch;
};
static MirrorThreadSlot g_mirror_thread_scratch[MIRROR_THREAD_SLOTS];

static DescSyncScratch* mirror_scratch_acquire() {
    long tid = (long)GetCurrentThreadId();
    u32 start = ((u32)tid * 0x9E3779B1u) & (MIRROR_THREAD_SLOTS - 1);
    for (u32 n = 0; n < MIRROR_THREAD_SLOTS; n++) {
        u32 idx = (start + n) & (MIRROR_THREAD_SLOTS - 1);
        MirrorThreadSlot& slot = g_mirror_thread_scratch[idx];
        long cur = slot.tid;
        if (cur == tid) {
            DescSyncScratch* s = slot.scratch;
            if (!s) {
                s = (DescSyncScratch*)calloc(1, sizeof(DescSyncScratch));
                slot.scratch = s;
            }
            if (s && !s->in_use) {
                s->in_use = true;
                desc_sync_scratch_init(s);
                return s;
            }
            return nullptr;
        }
        if (cur == 0) {
            long prev = InterlockedCompareExchange(&slot.tid, tid, 0);
            if (prev == 0 || prev == tid) {
                DescSyncScratch* s = slot.scratch;
                if (!s) {
                    s = (DescSyncScratch*)calloc(1, sizeof(DescSyncScratch));
                    slot.scratch = s;
                }
                if (s && !s->in_use) {
                    s->in_use = true;
                    desc_sync_scratch_init(s);
                    return s;
                }
                return nullptr;
            }
        }
    }
    return nullptr;
}

static void mirror_scratch_release(DescSyncScratch* s) {
    if (!s)
        return;
    if (s->uav_cache.tags.entries)
        s->uav_cache.tags.batch_epoch++;
    s->in_use = false;
}

struct DescSyncPool {
    SRWLOCK lock;
    CONDITION_VARIABLE cv_work;
    CONDITION_VARIABLE cv_done;
    ConsoleDescriptorHeap* heap;
    const u32* stripes;
    u32 count;
    u32 generation;
    volatile long next_idx;
    u32 pending_wake;
    u32 active_workers;
    u32 worker_count;
    DescSyncScratch* caller_scratch; // persistent caller scratch serialized under g_sync_written_lock
};
static DescSyncPool g_desc_sync_pool = {SRWLOCK_INIT, CONDITION_VARIABLE_INIT, CONDITION_VARIABLE_INIT};

static void mark_stripe_synced(ConsoleDescriptorHeap* heap, u32 stripe, u32 window_gen) {
    if (!heap->stripe_gen || stripe >= heap->stripe_count || !window_gen)
        return;
    u32 chunk = watch_chunk_for_stripe(heap, stripe);
    if (chunk >= heap->watch_chunks)
        return;
    s64 bit = (s64)(1ull << (chunk % 64));
    if ((InterlockedCompareExchange64(&heap->written[chunk / 64], 0, 0) & bit) == 0 &&
        gpu_window_generation() == window_gen)
        InterlockedExchange((volatile long*)&heap->stripe_gen[stripe], (long)window_gen);
}

static void desc_sync_run_stripes(ConsoleDescriptorHeap* heap, const u32* stripes, u32 count,
                                  DescSyncScratch* scratch) {
    for (;;) {
        u32 idx = (u32)(InterlockedIncrement(&g_desc_sync_pool.next_idx) - 1);
        if (idx >= count)
            break;
        u32 stripe = stripes[idx];
        u32 first = stripe << HEAP_SLOT_LOCK_SHIFT;
        if (first >= heap->identity_count)
            continue;
        u32 n = HEAP_SLOT_LOCK_GRANULARITY;
        if (n > heap->identity_count - first)
            n = heap->identity_count - first;
        u32 wg = gpu_window_generation();
        mirror_range_locked(heap, first, n, first, &scratch->copy_batch, &scratch->psb, &scratch->sb,
                            &scratch->wc, &scratch->pb, &scratch->swb);
        mark_stripe_synced(heap, stripe, wg);
    }
    flush_show_batch(&scratch->sb, heap->desktop_type);
    window_cache_reset(&scratch->wc);
    desc_pt_pin_batch_flush(&scratch->pb);
}

static DWORD WINAPI desc_sync_worker_proc(LPVOID param) {
    prof_set_thread_name(GetCurrentThreadId(), "desc_sync");
    DescSyncScratch* scratch = (DescSyncScratch*)param;
    u32 seen_gen = 0;
    for (;;) {
        AcquireSRWLockExclusive(&g_desc_sync_pool.lock);
        while (g_desc_sync_pool.generation == seen_gen || g_desc_sync_pool.pending_wake == 0)
            SleepConditionVariableSRW(&g_desc_sync_pool.cv_work, &g_desc_sync_pool.lock, INFINITE, 0);
        seen_gen = g_desc_sync_pool.generation;
        g_desc_sync_pool.pending_wake--;
        ConsoleDescriptorHeap* heap = g_desc_sync_pool.heap;
        const u32* stripes = g_desc_sync_pool.stripes;
        u32 count = g_desc_sync_pool.count;
        ReleaseSRWLockExclusive(&g_desc_sync_pool.lock);

        desc_sync_run_stripes(heap, stripes, count, scratch);

        AcquireSRWLockExclusive(&g_desc_sync_pool.lock);
        if (--g_desc_sync_pool.active_workers == 0)
            WakeConditionVariable(&g_desc_sync_pool.cv_done);
        ReleaseSRWLockExclusive(&g_desc_sync_pool.lock);
    }
    return 0;
}

static void start_desc_sync_workers() {
    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    u32 target = si.dwNumberOfProcessors >= 12  ? DESC_SYNC_WORKERS
                 : si.dwNumberOfProcessors >= 8 ? 4u
                 : si.dwNumberOfProcessors >= 4 ? 2u
                                                : 0u;
    u32 started = 0;
    for (u32 i = 0; i < target; i++) {
        DescSyncScratch* scratch = (DescSyncScratch*)calloc(1, sizeof(DescSyncScratch));
        if (!scratch)
            break;
        desc_sync_scratch_init(scratch);
        HANDLE th = CreateThread(nullptr, 0, desc_sync_worker_proc, scratch, 0, nullptr);
        if (!th) {
            free(scratch);
            break;
        }
        CloseHandle(th);
        started++;
    }
    g_desc_sync_pool.worker_count = started;
}

void console_descriptor_sync_written() {
    // Lock-free fast path when no heap has pending writes and no other queue is mid-mirror.
    // Check heap->written_pending BEFORE g_sync_written_in_flight: a mirroring thread increments
    // g_sync_written_in_flight (full fence) before clearing written_pending, so if we miss its
    // written_pending we are guaranteed to see g_sync_written_in_flight != 0 until mirroring completes.
    bool any_pending = false;
    AcquireSRWLockShared(&g_heaps.lock);
    for (u32 i = 0; i < g_heaps.count; i++) {
        ConsoleDescriptorHeap* heap = g_heaps.by_console[i].heap;
        if (heap->written && heap->written_pending) {
            any_pending = true;
            break;
        }
    }
    ReleaseSRWLockShared(&g_heaps.lock);
    if (!any_pending && InterlockedCompareExchange(&g_sync_written_in_flight, 0, 0) == 0)
        return;

    AcquireSRWLockExclusive(&g_sync_written_lock);
    InterlockedIncrement(&g_sync_written_in_flight);
    // The heaps with written chunks, each held while its chunks are mirrored (no registry lock then).
    ConsoleDescriptorHeap* pending[8];
    u32 count = 0;
    AcquireSRWLockShared(&g_heaps.lock);
    for (u32 i = 0; i < g_heaps.count && count < ARRAY_COUNT(pending); i++) {
        ConsoleDescriptorHeap* heap = g_heaps.by_console[i].heap;
        if (heap->written && heap->written_pending && console_try_add_ref(heap))
            pending[count++] = heap;
    }
    ReleaseSRWLockShared(&g_heaps.lock);
    if (count && !g_desc_sync_pool.caller_scratch) {
        g_desc_sync_pool.caller_scratch = (DescSyncScratch*)calloc(1, sizeof(DescSyncScratch));
        if (!g_desc_sync_pool.caller_scratch)
            FATAL("out of memory tracking descriptor sync scratch");
    }
    DescSyncScratch* cs = g_desc_sync_pool.caller_scratch;
    for (u32 h = 0; h < count; h++) {
        ConsoleDescriptorHeap* heap = pending[h];
        InterlockedExchange(&heap->written_pending, 0);
        u32 per_chunk = HEAP_WATCH_CHUNK / heap->stride;
        u32 stripes_per_chunk = (per_chunk + HEAP_SLOT_LOCK_GRANULARITY - 1) >> HEAP_SLOT_LOCK_SHIFT;
        long faulted_n = 0;
        u32 dirty_chunks[128];
        u32 dirty_stripes[512];
        u32 dirty_n = 0;
        desc_sync_scratch_init(cs);
        auto flush_dirty = [&]() {
            if (!dirty_n)
                return;
            watch_chunk_batch(heap, dirty_chunks,
                              dirty_n); // armed before reading: writes from now on show next time
            u32 stripe_n = 0;
            for (u32 idx = 0; idx < dirty_n; idx++) {
                u32 chunk = dirty_chunks[idx];
                u32 s0 = chunk * stripes_per_chunk;
                u32 s1 = s0 + stripes_per_chunk;
                if (s1 > heap->stripe_count)
                    s1 = heap->stripe_count;
                for (u32 s = s0; s < s1 && stripe_n < ARRAY_COUNT(dirty_stripes); s++) {
                    if (heap->stripe_gen)
                        InterlockedExchange((volatile long*)&heap->stripe_gen[s], 0);
                    dirty_stripes[stripe_n++] = s;
                }
            }
            if (stripe_n >= DESC_SYNC_PAR_MIN && g_desc_sync_pool.worker_count > 0) {
                u32 want = (stripe_n / 4u) > 1u ? (stripe_n / 4u) - 1u : 1u;
                if (want > g_desc_sync_pool.worker_count)
                    want = g_desc_sync_pool.worker_count;
                AcquireSRWLockExclusive(&g_desc_sync_pool.lock);
                g_desc_sync_pool.heap = heap;
                g_desc_sync_pool.stripes = dirty_stripes;
                g_desc_sync_pool.count = stripe_n;
                g_desc_sync_pool.next_idx = 0;
                g_desc_sync_pool.pending_wake = want;
                g_desc_sync_pool.active_workers = want;
                g_desc_sync_pool.generation++;
                if (want >= g_desc_sync_pool.worker_count) {
                    WakeAllConditionVariable(&g_desc_sync_pool.cv_work);
                } else {
                    for (u32 w = 0; w < want; w++)
                        WakeConditionVariable(&g_desc_sync_pool.cv_work);
                }
                ReleaseSRWLockExclusive(&g_desc_sync_pool.lock);

                desc_sync_run_stripes(heap, dirty_stripes, stripe_n, cs);

                AcquireSRWLockExclusive(&g_desc_sync_pool.lock);
                while (g_desc_sync_pool.active_workers > 0)
                    SleepConditionVariableSRW(&g_desc_sync_pool.cv_done, &g_desc_sync_pool.lock, INFINITE, 0);
                g_desc_sync_pool.heap = nullptr;
                g_desc_sync_pool.stripes = nullptr;
                ReleaseSRWLockExclusive(&g_desc_sync_pool.lock);
            } else {
                for (u32 idx = 0; idx < stripe_n; idx++) {
                    u32 stripe = dirty_stripes[idx];
                    u32 first = stripe << HEAP_SLOT_LOCK_SHIFT;
                    if (first >= heap->identity_count)
                        continue;
                    u32 n = HEAP_SLOT_LOCK_GRANULARITY;
                    if (n > heap->identity_count - first)
                        n = heap->identity_count - first;
                    u32 wg = gpu_window_generation();
                    mirror_range_locked(heap, first, n, first, &cs->copy_batch, &cs->psb, &cs->sb, &cs->wc,
                                        &cs->pb, &cs->swb);
                    mark_stripe_synced(heap, stripe, wg);
                }
            }
            dirty_n = 0;
        };
        for (u32 w = 0; w < (heap->watch_chunks + 63) / 64; w++) {
            u64 bits = (u64)InterlockedExchange64(&heap->written[w], 0);
            while (bits) {
                u32 c = w * 64 + (u32)__builtin_ctzll(bits);
                bits &= bits - 1;
                faulted_n++;
                dirty_chunks[dirty_n++] = c;
                if (dirty_n == ARRAY_COUNT(dirty_chunks))
                    flush_dirty();
            }
        }
        flush_dirty();
        flush_show_batch(&cs->sb, heap->desktop_type);
        window_cache_reset(&cs->wc);
        desc_pt_pin_batch_flush(&cs->pb);
        console_release(heap);
        if (faulted_n) {
            long total = InterlockedAdd(&g_written.chunks, faulted_n);
            if (total >= g_written.next_log) {
                InterlockedExchange(&g_written.next_log, total * 4 > 64 ? total * 4 : 64);
                LOG_I("d3d12", "descriptor memory the title wrote itself: %ld chunks of %u slots mirrored again so far",
                      total, per_chunk);
            }
            s64 now_ms = (s64)GetTickCount64();
            s64 prev_ms = g_written.last_log_ms;
            if (prev_ms == 0) {
                InterlockedCompareExchange64(&g_written.last_log_ms, now_ms, 0);
            } else if (now_ms - prev_ms >= 30000 &&
                       InterlockedCompareExchange64(&g_written.last_log_ms, now_ms, prev_ms) == prev_ms) {
                long prev_chunks = InterlockedExchange(&g_written.last_log_chunks, total);
                long delta = total - prev_chunks;
                double secs = (double)(now_ms - prev_ms) / 1000.0;
                LOG_I("d3d12",
                      "descriptor memory title-written rate: +%ld faulted chunks in %.1fs (%.1f/s, total %ld chunks of %u slots)",
                      delta, secs, secs > 0.0 ? (double)delta / secs : 0.0, total, per_chunk);
            }
        }
    }
    InterlockedDecrement(&g_sync_written_in_flight);
    ReleaseSRWLockExclusive(&g_sync_written_lock);
}

static void unregister_heap(ConsoleDescriptorHeap* heap) {
    AcquireSRWLockExclusive(&g_heaps.lock);
    if (heap_holding(g_heaps.by_console, (u64)heap->memory) == heap) {
        remove_entry(g_heaps.by_console, (u64)heap->memory, heap);
        g_heaps.count--;
        publish_heap_snapshot_locked();
    }
    ReleaseSRWLockExclusive(&g_heaps.lock);
}

static bool fill_descriptor_slot(ConsoleDescriptorHeap* heap, u64 handle, u32 count, DescriptorSlot* out) {
    u64 offset = handle - (u64)heap->memory;
    u64 index;
    bool aligned;
    if (heap->stride == CONSOLE_DESCRIPTOR_SIZE_RESOURCE) {
        aligned = (offset & (CONSOLE_DESCRIPTOR_SIZE_RESOURCE - 1)) == 0;
        index = offset >> 5;
    } else if (heap->stride == CONSOLE_DESCRIPTOR_SIZE_SAMPLER) {
        aligned = (offset & (CONSOLE_DESCRIPTOR_SIZE_SAMPLER - 1)) == 0;
        index = offset >> 4;
    } else {
        aligned = (offset % heap->stride) == 0;
        index = offset / heap->stride;
    }
    if (!aligned || index + count > heap->desc.NumDescriptors)
        return false;
    u32 stride = g_desktop_stride[heap->desktop_type];
    u64 desktop_offset = index * stride;
    // Past a capped heap's same-index slots there is no shader-visible copy to keep: tables
    // over those slots are mirrored where they are relocated, when used.
    bool visible = heap->visible && index + count <= heap->identity_count;
    out->type = heap->desktop_type;
    out->desktop_stride = stride;
    out->cpu.ptr = heap->cpu_start ? heap->cpu_start + desktop_offset : 0;
    out->visible_cpu.ptr = visible ? heap->visible_cpu_start + desktop_offset : 0;
    out->visible_gpu.ptr = visible ? heap->visible_gpu_start + desktop_offset : 0;
    out->console = heap->memory + offset;
    out->heap = heap;
    out->index = (u32)index;
    return true;
}

ConsoleDescriptorHeap* console_descriptor_heap(u64 handle) {
    u32 rslot = 0;
    const HeapSnapshot* snap = heap_snap_enter(&rslot);
    ConsoleDescriptorHeap* heap = nullptr;
    if (snap) {
        if (rslot != HEAP_SNAP_OVERFLOW) {
            HeapSnapReaderSlot& s = g_heaps_snap_readers[rslot];
            if (s.last_seq == snap->seq && handle >= s.last_base && handle < s.last_end) {
                heap = s.last_heap;
                heap_snap_leave(rslot);
                return heap;
            }
            const HeapEntry* e = snapshot_entry_holding(snap, handle);
            if (e) {
                s.last_seq = snap->seq;
                s.last_base = e->base;
                s.last_end = e->end;
                s.last_heap = e->heap;
                heap = e->heap;
            }
        } else {
            const HeapEntry* e = snapshot_entry_holding(snap, handle);
            if (e)
                heap = e->heap;
        }
    }
    heap_snap_leave(rslot);
    return heap;
}

bool console_descriptor_slots(u64 handle, u32 count, DescriptorSlot* out) {
    ConsoleDescriptorHeap* heap = console_descriptor_heap(handle);
    bool ok = heap && fill_descriptor_slot(heap, handle, count, out);
    if (!ok)
        LOG_E("d3d12", "descriptor handle 0x%llx (+%u) is not inside a live descriptor heap", handle, count);
    return ok;
}

bool console_descriptor_slots_hint(u64 handle, u32 count, ConsoleDescriptorHeap* hint, DescriptorSlot* out) {
    if (hint) {
        u64 base = (u64)hint->memory;
        u64 end = base + (u64)hint->desc.NumDescriptors * hint->stride;
        if (handle >= base && handle < end && fill_descriptor_slot(hint, handle, count, out))
            return true;
    }
    return console_descriptor_slots(handle, count, out);
}

// --- view records ---------------------------------------------------------------------------------
//
// The views copies of slots name (see view_records.h): a table of records per desktop heap type that
// has shader-visible heaps, each record with a CPU-only desktop descriptor holding its view, in desktop
// heaps of VIEW_RECORD_CHUNK descriptors made as records are first handed out there (then as many more for
// the records' read-only views, see record_read_view).

struct alignas(64) RecordTable {
    ViewRecords records;
    D3D12_DESCRIPTOR_HEAP_TYPE type;
    u32 stride;
    ID3D12DescriptorHeap* heaps[VIEW_RECORD_MAX_CHUNKS];
    volatile u64 cpu[VIEW_RECORD_MAX_CHUNKS]; // each chunk's first descriptor, 0 until its heap is made
    SRWLOCK heap_lock;
};

// Resource view records are sharded 256-way by upper hash bits to eliminate SRWLOCK contention across
// concurrent command-recording threads. Each shard uses indices
// 0..(VIEW_RECORD_MAX_CHUNKS*VIEW_RECORD_CHUNK-1) (22 bits), leaving bits 24..31 in the 64-bit record id free
// to tag the shard index.
#define RESOURCE_RECORD_SHARDS 256u
#define RECORD_SHARD_SHIFT     24u
#define RECORD_SHARD_MASK      0xFFu
static_assert((RESOURCE_RECORD_SHARDS & (RESOURCE_RECORD_SHARDS - 1)) == 0 &&
                  RESOURCE_RECORD_SHARDS <= RECORD_SHARD_MASK + 1,
              "shard count must be power of two within mask");
static_assert((u64)VIEW_RECORD_MAX_CHUNKS * VIEW_RECORD_CHUNK <= (1ull << RECORD_SHARD_SHIFT),
              "record shard bits must not overlap view record indices");
static_assert(((u64)RECORD_SHARD_MASK << RECORD_SHARD_SHIFT) <= 0xFFFFFFFFull,
              "record shard bits must stay in the low 32 bits of record ids");

static RecordTable g_resource_records[RESOURCE_RECORD_SHARDS];
static RecordTable g_sampler_records;

// Null views for copies whose record is gone, by kind and dimension (see null_descriptor), and in resource
// heaps one more after them for slots holding nothing we know as a descriptor (see null_data_descriptor).
#define NULL_DIMENSIONS 16
#define NULL_RAW_VIEW   (2 * NULL_DIMENSIONS)
#define NULL_READ_VIEW  (NULL_RAW_VIEW + 1) // the read-only view of slots that hold no buffer view
static ID3D12DescriptorHeap* g_null_views[2];
static u64 g_null_cpu[2];

static RecordTable* record_table_for_hash(D3D12_DESCRIPTOR_HEAP_TYPE type, u32 hash, u32* shard_out) {
    if (type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) {
        *shard_out = 0;
        return &g_sampler_records;
    }
    u32 shard = (hash >> RECORD_SHARD_SHIFT) & (RESOURCE_RECORD_SHARDS - 1);
    *shard_out = shard;
    return &g_resource_records[shard];
}

static u64 encode_record_id(D3D12_DESCRIPTOR_HEAP_TYPE type, u32 shard, u64 raw_id) {
    if (!raw_id || type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
        return raw_id;
    return raw_id | ((u64)(shard & RECORD_SHARD_MASK) << RECORD_SHARD_SHIFT);
}

static RecordTable* record_table_for_id(D3D12_DESCRIPTOR_HEAP_TYPE type, u64 id, u64* raw_id_out) {
    if (type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) {
        *raw_id_out = id;
        return &g_sampler_records;
    }
    u32 shard = (u32)((id >> RECORD_SHARD_SHIFT) & (RESOURCE_RECORD_SHARDS - 1));
    *raw_id_out = id & ~((u64)RECORD_SHARD_MASK << RECORD_SHARD_SHIFT);
    return &g_resource_records[shard];
}

static D3D12_CPU_DESCRIPTOR_HANDLE record_descriptor(const RecordTable* t, u32 index) {
    return {t->cpu[index >> VIEW_RECORD_CHUNK_SHIFT] + (u64)(index & (VIEW_RECORD_CHUNK - 1)) * t->stride};
}

// The read-only view (SHADER_READ_VIEW_OFFSET) of a record's buffer view; null for other views and without
// read-only views.
static D3D12_CPU_DESCRIPTOR_HANDLE record_read_view(const RecordTable* t, u32 index, const ViewKey& key) {
    if (!gpu_read_views() || !view_key_is_buffer(key))
        return {};
    return {record_descriptor(t, index).ptr + (u64)VIEW_RECORD_CHUNK * t->stride};
}

// Where the read-only view of a shader-visible slot of a heap of `type` goes; null where slots have none.
static D3D12_CPU_DESCRIPTOR_HANDLE slot_read_view(D3D12_DESCRIPTOR_HEAP_TYPE type,
                                                  D3D12_CPU_DESCRIPTOR_HANDLE slot) {
    if (type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || !gpu_read_views())
        return {};
    return {slot.ptr + (u64)SHADER_READ_VIEW_OFFSET * g_desktop_stride[type]};
}

static ID3D12DescriptorHeap* create_cpu_heap(D3D12_DESCRIPTOR_HEAP_TYPE type, u32 count) {
    D3D12_DESCRIPTOR_HEAP_DESC desc = {type, count, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ID3D12DescriptorHeap* heap = nullptr;
    HRESULT hr = gpu_device()->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap));
    if (FAILED(hr)) {
        LOG_E("d3d12", "cannot create a CPU-only descriptor heap of %u (type %d): 0x%08lx", count, type,
              (unsigned long)hr);
        return nullptr;
    }
    return heap;
}

// Makes the desktop heap of the chunk holding record `index` if it has none yet. False if it can't.
static bool record_chunk_ready(RecordTable* t, u32 index) {
    u32 chunk = index >> VIEW_RECORD_CHUNK_SHIFT;
    if (t->cpu[chunk])
        return true;
    AcquireSRWLockExclusive(&t->heap_lock);
    if (!t->cpu[chunk]) {
        bool read_views = t->type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && gpu_read_views();
        ID3D12DescriptorHeap* heap = create_cpu_heap(t->type, (read_views ? 2 : 1) * VIEW_RECORD_CHUNK);
        if (heap) {
            t->heaps[chunk] = heap;
            t->cpu[chunk] = heap->GetCPUDescriptorHandleForHeapStart().ptr;
        }
    }
    ReleaseSRWLockExclusive(&t->heap_lock);
    return t->cpu[chunk] != 0;
}

// The null view of the kind and dimension a record marker's type word names. A raw buffer view's is the
// null raw view: its slot's view was raw, as the handles translated programs use for it.
static D3D12_CPU_DESCRIPTOR_HANDLE null_descriptor(D3D12_DESCRIPTOR_HEAP_TYPE type, u32 type_word) {
    u32 table = type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER ? 1 : 0;
    u32 at = 0;
    if (!table) {
        u32 dimension = (type_word >> DESCRIPTOR_MARKER_DIMENSION_SHIFT) & 0xFF;
        bool unordered = ((type_word >> 8) & 0xFF) == SHADOW_VIEW_UAV;
        at = (unordered ? NULL_DIMENSIONS : 0) + (dimension < NULL_DIMENSIONS ? dimension : 0);
        // Buffer markers name the buffer dimension of shader resource views, whatever their kind.
        if (unordered && dimension == D3D12_SRV_DIMENSION_BUFFER && (type_word & DESCRIPTOR_MARKER_RAW_VIEW))
            at = NULL_RAW_VIEW;
    }
    return {g_null_cpu[table] + (u64)at * g_desktop_stride[type]};
}

// The view of a slot holding nothing we know as a descriptor (zeros, title data, a descriptor we don't
// decode): what a console null descriptor does, reads of zeros and dropped writes, whatever a program does
// through it. In resource heaps a raw unordered access view, the view every buffer view is (translated
// programs reach buffers through read-write raw handles, see BufferViewPlan), so the commonest accesses
// match its type; in sampler heaps the default sampler.
static D3D12_CPU_DESCRIPTOR_HANDLE null_data_descriptor(D3D12_DESCRIPTOR_HEAP_TYPE type) {
    if (type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
        return {g_null_cpu[1]};
    return {g_null_cpu[0] + (u64)NULL_RAW_VIEW * g_desktop_stride[type]};
}

static D3D12_CPU_DESCRIPTOR_HANDLE null_read_view() {
    return {g_null_cpu[0] + (u64)NULL_READ_VIEW * g_desktop_stride[D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV]};
}

static void on_view_record_ref(u64 keeper, s32 delta) {
    ConsoleResource* r = (ConsoleResource*)keeper;
    if (!r->placed_view)
        return;
    long prev = InterlockedExchangeAdd(&r->view_slot_refs, (long)delta);
    if (delta > 0 && prev <= 0 && prev + (long)delta > 0)
        texture_sync_wake_resource(r);
}

// A placed descriptor can itself be the only owner of a view into still-live title memory.
// Only committed textures own their allocation. This record holds one console reference;
// any other owner (including another record) keeps the full late-copy window.
static bool sole_committed_owner(u64 keeper) {
    const ConsoleResource* r = (const ConsoleResource*)keeper;
    return r->owned_memory && *(const volatile u32*)&r->header.ref_count == 1;
}

static void init_record_table(RecordTable* t, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    view_records_init(&t->records);
    if (type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) {
        t->records.on_ref = on_view_record_ref;
        t->records.can_retire_early = sole_committed_owner;
    }
    t->type = type;
    t->stride = g_desktop_stride[type];
    InitializeSRWLock(&t->heap_lock);
}

static void init_view_records() {
    for (u32 s = 0; s < RESOURCE_RECORD_SHARDS; s++)
        init_record_table(&g_resource_records[s], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    init_record_table(&g_sampler_records, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

    static const D3D12_DESCRIPTOR_HEAP_TYPE k_types[2] = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                                          D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER};
    for (u32 i = 0; i < 2; i++) {
        u32 count = i == 0 ? NULL_READ_VIEW + 1 : 1;
        g_null_views[i] = create_cpu_heap(k_types[i], count);
        if (!g_null_views[i])
            FATAL("cannot create the null descriptors");
        g_null_cpu[i] = g_null_views[i]->GetCPUDescriptorHandleForHeapStart().ptr;
        for (u32 at = 0; at < (i == 0 ? NULL_READ_VIEW : 1); at++) {
            D3D12_CPU_DESCRIPTOR_HANDLE dest = {g_null_cpu[i] + (u64)at * g_desktop_stride[k_types[i]]};
            if (i == 0 && at == NULL_RAW_VIEW) {
                // A buffer view of no memory: the null raw views.
                write_constant_buffer_view(0, 0, dest, null_read_view());
                continue;
            }
            u32 kind = at >= NULL_DIMENSIONS ? SHADOW_VIEW_UAV : SHADOW_VIEW_SRV;
            write_null_view(k_types[i], kind, at % NULL_DIMENSIONS, dest);
        }
    }
}

static bool view_key_pt_span(const ViewKey& key, ID3D12Resource** seg_out, u64* off_out, u64* bytes_out) {
    if (!(key.view & VIEW_KEY_PT_PINNED) || !key.resource)
        return false;
    u32 kind = key.view & ~VIEW_KEY_FLAG_MASK;
    u64 first = 0;
    u32 count = 0;
    u32 elem_bytes = 0;
    if (kind == VIEW_KEY_SRV) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d;
        memcpy(&d, key.desc, sizeof(d));
        if (d.ViewDimension != D3D12_SRV_DIMENSION_BUFFER || !d.Buffer.NumElements)
            return false;
        first = d.Buffer.FirstElement;
        count = d.Buffer.NumElements;
        elem_bytes = (d.Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) ? 4u
                     : d.Buffer.StructureByteStride               ? d.Buffer.StructureByteStride
                                                                  : format_info(d.Format).bytes_per_element;
    } else if (kind == VIEW_KEY_UAV) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d;
        memcpy(&d, key.desc, sizeof(d));
        if (d.ViewDimension != D3D12_UAV_DIMENSION_BUFFER || !d.Buffer.NumElements)
            return false;
        first = d.Buffer.FirstElement;
        count = d.Buffer.NumElements;
        elem_bytes = (d.Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) ? 4u
                     : d.Buffer.StructureByteStride               ? d.Buffer.StructureByteStride
                                                                  : format_info(d.Format).bytes_per_element;
    } else {
        return false;
    }
    if (!elem_bytes)
        return false;
    *seg_out = (ID3D12Resource*)key.resource;
    *off_out = first * elem_bytes;
    *bytes_out = (u64)count * elem_bytes;
    return true;
}

// What a live record keeps: a reference to the console resource and one to the desktop resource. False if
// the console resource is being destroyed (the title released it while making a view of it).
static bool hold_payload(const ViewKey& key) {
    if (key.keeper && !console_try_add_ref((void*)key.keeper))
        return false;
    if (key.resource && !(key.view & VIEW_KEY_PERMANENT_RES))
        ((ID3D12Resource*)key.resource)->AddRef();
    ID3D12Resource* pt_seg = nullptr;
    u64 pt_off = 0, pt_bytes = 0;
    if (view_key_pt_span(key, &pt_seg, &pt_off, &pt_bytes))
        gpu_page_tables_segment_pin(pt_seg, pt_off, pt_bytes, true);
    return true;
}

// `used`: GPU work may read the record's view, so the desktop resource goes once that is done. That covers
// work queues still hold back too: a list's tables are mirrored (marking their records used) under its
// queue's lock in the same call that gives it its submission number, held back or not, and gpu_retire waits
// for every number handed out.
static void drop_payload(const ViewKey& key, bool used) {
    ID3D12Resource* pt_seg = nullptr;
    u64 pt_off = 0, pt_bytes = 0;
    if (view_key_pt_span(key, &pt_seg, &pt_off, &pt_bytes))
        gpu_page_tables_segment_pin(pt_seg, pt_off, pt_bytes, false);
    if (key.resource && !(key.view & VIEW_KEY_PERMANENT_RES)) {
        if (used)
            gpu_retire((IUnknown*)key.resource);
        else
            ((ID3D12Resource*)key.resource)->Release();
    }
    if (key.keeper)
        console_release((void*)key.keeper);
}

static bool has_records(D3D12_DESCRIPTOR_HEAP_TYPE type) {
    return type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
}

static volatile u64* heap_records(ConsoleDescriptorHeap* heap) {
    if (!heap->records) {
        volatile u64* records = (volatile u64*)calloc(heap->desc.NumDescriptors, sizeof(u64));
        if (!records)
            FATAL("out of memory tracking descriptors");
        if (InterlockedCompareExchangePointer((void* volatile*)&heap->records, (void*)records, nullptr))
            free((void*)records); // another thread was first
    }
    return heap->records;
}

static u32 show_batch_hash(u64 id) {
    return (u32)((id ^ (id >> 32)) * 0x9e3779b9u) & (SHOW_BATCH_SLOTS - 1);
}

static void sb_push_release(ShowRecordBatch* sb, D3D12_DESCRIPTOR_HEAP_TYPE type, u64 old) {
    if (!old)
        return;
    if (sb) {
        if (!sb->id_zeroed) {
            memset(sb->id, 0, sizeof(sb->id));
            memset(sb->count, 0, sizeof(sb->count));
            sb->id_zeroed = true;
        }
        u32 h = show_batch_hash(old);
        u32 empty = ~0u;
        for (u32 k = 0; k < SHOW_BATCH_PROBE; k++) {
            u32 s = (h + k) & (SHOW_BATCH_SLOTS - 1);
            if (sb->id[s] == old) {
                if (sb->count[s]++ == 0)
                    sb->active++;
                return;
            }
            if (sb->id[s] == 0) {
                if (empty == ~0u)
                    empty = s;
                break;
            }
            if (empty == ~0u && sb->count[s] == 0)
                empty = s;
        }
        if (empty != ~0u) {
            if (sb->id[empty] == 0)
                sb->used[sb->used_count++] = (u16)empty;
            sb->id[empty] = old;
            sb->count[empty] = 1;
            sb->active++;
            return;
        }
    }
    u64 old_raw;
    RecordTable* old_t = record_table_for_id(type, old, &old_raw);
    view_records_release(&old_t->records, old_raw);
}

static u32 sb_take_release(ShowRecordBatch* sb, u64 id, u32 want) {
    if (!sb || !sb->active || !want)
        return 0;
    u32 h = show_batch_hash(id);
    for (u32 k = 0; k < SHOW_BATCH_PROBE; k++) {
        u32 s = (h + k) & (SHOW_BATCH_SLOTS - 1);
        if (sb->id[s] == 0)
            break;
        if (sb->id[s] == id && sb->count[s] > 0) {
            u32 taken = sb->count[s] < want ? sb->count[s] : want;
            sb->count[s] -= taken;
            if (sb->count[s] == 0)
                sb->active--;
            return taken;
        }
    }
    return 0;
}

static void flush_show_batch(ShowRecordBatch* sb, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    if (!sb || !sb->used_count)
        return;
    for (u32 i = 0; i < sb->used_count; i++) {
        u32 s = sb->used[i];
        u32 cnt = sb->count[s];
        if (cnt) {
            u64 old_raw;
            RecordTable* old_t = record_table_for_id(type, sb->id[s], &old_raw);
            view_records_release_n(&old_t->records, old_raw, cnt);
        }
        sb->count[s] = 0;
        sb->id[s] = 0;
    }
    sb->active = 0;
    sb->used_count = 0;
}

static void flush_pending_show(ConsoleDescriptorHeap* heap, PendingShowBatch* psb, ShowRecordBatch* sb) {
    if (!psb || !psb->count)
        return;
    if (!psb->agg_zeroed) {
        memset(psb->agg_id, 0, sizeof(psb->agg_id));
        psb->agg_zeroed = true;
    }
    u32 n = psb->count;
    // Phase 1: harvest displaced old refs from heap->shown into sb before acquiring new refs,
    // so both forward and backward reuse within this batch cancels with zero ViewRecord atomics.
    // Every live access to heap->shown[d] holds heap_slot_lock(heap, d) exclusively.
    for (u32 i = 0; i < n; i++) {
        if (!psb->had_cur[i])
            continue;
        u32 d = psb->desktop_index[i];
        u64 old = heap->shown[d];
        heap->shown[d] = 0;
        if (old)
            sb_push_release(sb, heap->desktop_type, old);
    }
    // Phase 2: aggregate distinct non-zero new_ids, cancel against sb, coalesce view_records_add_ref_n.
    u32 agg_n = 0;
    for (u32 i = 0; i < n; i++) {
        u64 id = psb->new_id[i];
        if (!id)
            continue;
        u32 s = (u32)((id ^ (id >> 32)) * 0x9e3779b9u) & (PENDING_SHOW_HASH - 1);
        for (;;) {
            if (psb->agg_id[s] == id) {
                psb->agg_cnt[s]++;
                psb->entry_slot[i] = (u16)s;
                break;
            }
            if (psb->agg_id[s] == 0) {
                psb->agg_id[s] = id;
                psb->agg_cnt[s] = 1;
                psb->agg_used[agg_n++] = (u16)s;
                psb->entry_slot[i] = (u16)s;
                break;
            }
            s = (s + 1) & (PENDING_SHOW_HASH - 1);
        }
    }
    for (u32 u = 0; u < agg_n; u++) {
        u32 s = psb->agg_used[u];
        u64 id = psb->agg_id[s];
        u32 cnt = psb->agg_cnt[s];
        u32 xfer = sb_take_release(sb, id, cnt);
        u32 need = cnt - xfer;
        bool ok = true;
        if (need) {
            u64 raw_id;
            RecordTable* t = record_table_for_id(heap->desktop_type, id, &raw_id);
            ok = view_records_add_ref_n(&t->records, raw_id, need);
            if (!ok && xfer) {
                for (u32 r = 0; r < xfer; r++)
                    sb_push_release(sb, heap->desktop_type, id);
            }
        }
        psb->agg_ok[s] = ok ? 1 : 0;
    }
    // Phase 3: publish non-zero new_ids into heap->shown under exclusive heap_slot_lock.
    for (u32 i = 0; i < n; i++) {
        u64 id = psb->new_id[i];
        if (!id)
            continue;
        u32 d = psb->desktop_index[i];
        if (psb->agg_ok[psb->entry_slot[i]]) {
            heap->shown[d] = id;
        } else {
            // Record died between view_records_use() and view_records_add_ref_n(): overwrite the
            // already-copied descriptor with a null view so the shader-visible heap never retains a
            // dangling pointer to a destroyed resource.
            D3D12_CPU_DESCRIPTOR_HANDLE dst = {heap->visible_cpu_start + (u64)d * heap->desktop_stride};
            push_copy_batch(nullptr, heap->desktop_type, dst,
                            null_descriptor(heap->desktop_type, psb->type_word[i]));
            if (heap->shadow_cpu) {
                u8 console_snap[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
                u32 cbytes = heap->stride < CONSOLE_DESCRIPTOR_SIZE_RESOURCE
                                 ? heap->stride
                                 : CONSOLE_DESCRIPTOR_SIZE_RESOURCE;
                memcpy(console_snap, heap->memory + (u64)psb->console_index[i] * heap->stride, cbytes);
                write_shadow(heap, d, console_snap, nullptr);
            }
            if (heap->native)
                *(volatile u32*)&heap->native[d].generation = 0;
        }
    }
    for (u32 u = 0; u < agg_n; u++) {
        u32 s = psb->agg_used[u];
        psb->agg_id[s] = 0;
        psb->agg_cnt[s] = 0;
        psb->agg_ok[s] = 0;
    }
    psb->count = 0;
}

static bool prepare_shown_slot(ConsoleDescriptorHeap* heap, u32 desktop_index, u64 id, u64* cur_out) {
    if (!heap->shown) {
        if (!id)
            return false; // no record shown anywhere yet
        volatile u64* shown = (volatile u64*)calloc(heap->visible_count, sizeof(u64));
        if (!shown)
            FATAL("out of memory tracking descriptors");
        if (InterlockedCompareExchangePointer((void* volatile*)&heap->shown, (void*)shown, nullptr))
            free((void*)shown); // another thread was first
    }
    if (desktop_index >= heap->visible_count)
        return false;
    u64 cur = *(const volatile u64*)&heap->shown[desktop_index];
    if (cur == id)
        return false;
    *cur_out = cur;
    return true;
}

// A target texture's tiles are mapped before the next submission once any actual GPU use shows its
// view: an SRV/UAV descriptor mirrored into a shader-visible slot, written there directly, or copied
// there by CopyDescriptors (which bypasses the mirror). SRV views defer activation on Tier 2+ when
// no same-class tile exists (NULL tiles read deterministic zeros); UAV views activate immediately
// except on depth textures that lose UAV access (which write whole-texture twins instead) and on
// textures created UNDEFINED (the barrier they need first touches them).
// The target texture a view of `key` touches on show, or 0. Called only at record construction, while
// the caller holds the keeper; shows touch the copy stored in the record.
static u32 target_id_for_view(const ViewKey& key) {
    if (!(key.type_word & DESCRIPTOR_MARKER_IMAGE) || !key.keeper)
        return 0;
    ViewKeyKind kind = (ViewKeyKind)(key.view & ~VIEW_KEY_FLAG_MASK);
    if (kind != VIEW_KEY_SRV && kind != VIEW_KEY_UAV)
        return 0;
    const ConsoleResource* res = (const ConsoleResource*)key.keeper;
    bool loses_uav = kind == VIEW_KEY_UAV && console_texture_loses_uav(res->desc);
    bool undefined = res->initial_layout == D3D12_BARRIER_LAYOUT_UNDEFINED;
    return target_tiles_view_touches(kind, res->target != nullptr, loses_uav, undefined)
               ? target_tiles_id(res)
               : 0;
}

static void touch_target_record(const ViewRecord* r) {
    if (!r->target_id)
        return;
    if ((r->key.view & ~VIEW_KEY_FLAG_MASK) == VIEW_KEY_SRV)
        target_tiles_touch_srv_id(r->target_id);
    else
        target_tiles_touch_id(r->target_id);
}

// CopyDescriptors copies the desktop descriptor into a visible destination slot directly, bypassing
// the mirror that would otherwise touch: touch here, when the destination slot is shader-visible.
static void touch_copied_record(const DescriptorSlot& dest, u32 slot_index, const ViewRecord* r) {
    if (!r || !dest.heap->visible || slot_index >= dest.heap->visible_count)
        return;
    touch_target_record(r);
}

// Notes that shader-visible slot `desktop_index` now shows the view of record `id` (0: something else),
// keeping that record alive while it does (see ConsoleDescriptorHeap::shown). Returns false only if a
// non-zero `id` could not be referenced (already dead), in which case `heap->shown[desktop_index]` is set
// to 0 and the caller must write a null view.

static bool show_record(ConsoleDescriptorHeap* heap, u32 desktop_index, u64 id,
                        RecordTable* known_t = nullptr, u64 known_raw_id = 0) {
    u64 cur;
    if (!prepare_shown_slot(heap, desktop_index, id, &cur))
        return desktop_index < heap->visible_count || !id;
    bool ok = true;
    if (id) {
        u64 raw_id;
        RecordTable* t;
        if (known_t) {
            t = known_t;
            raw_id = known_raw_id;
        } else {
            t = record_table_for_id(heap->desktop_type, id, &raw_id);
        }
        if (!view_records_add_ref(&t->records, raw_id)) {
            id = 0; // gone already: caller must write a null view
            ok = false;
        }
    }
    u64 old = heap->shown[desktop_index];
    heap->shown[desktop_index] = id;
    if (old) {
        u64 old_raw;
        RecordTable* old_t = record_table_for_id(heap->desktop_type, old, &old_raw);
        view_records_release(&old_t->records, old_raw);
    }
    return ok;
}

static bool queue_show_record(ConsoleDescriptorHeap* heap, u32 desktop_index, u64 id, u32 type_word,
                              u32 console_index, DescriptorCopyBatch* copy_batch, PendingShowBatch* psb,
                              ShowRecordBatch* sb, RecordTable* known_t = nullptr, u64 known_raw_id = 0,
                              ShadowWriteBatch* swb = nullptr) {
    if (!psb)
        return show_record(heap, desktop_index, id, known_t, known_raw_id);
    u64 cur;
    if (!prepare_shown_slot(heap, desktop_index, id, &cur))
        return desktop_index < heap->visible_count || !id;
    u32 idx = psb->count++;
    psb->desktop_index[idx] = desktop_index;
    psb->new_id[idx] = id;
    psb->had_cur[idx] = cur != 0 ? 1 : 0;
    psb->type_word[idx] = type_word;
    psb->console_index[idx] = console_index;
    if (psb->count == PENDING_SHOW_CAP) {
        flush_copy_batch(copy_batch, heap->desktop_type);
        flush_shadow_batch(heap, swb);
        flush_pending_show(heap, psb, sb);
    }
    return true;
}

// Views whose textures are still being filled (see console_descriptor_follow_fills).
struct FillingView {
    ConsoleDescriptorHeap* heap; // both with a reference
    u64 id;
    u32 slot;
};

struct FillingViews {
    FillingView* items;
    u32 count;
    u32 capacity;

    void push(const FillingView& v) {
        if (count == capacity) {
            u32 grown_capacity = capacity ? capacity * 2 : 256;
            FillingView* grown = (FillingView*)realloc(items, grown_capacity * sizeof(FillingView));
            if (!grown)
                FATAL("out of memory tracking views of textures being filled");
            items = grown;
            capacity = grown_capacity;
        }
        items[count++] = v;
    }
};

static struct {
    SRWLOCK lock; // leaf lock, taken under slot locks
    CONDITION_VARIABLE work;
    FillingViews waiting; // for a submission to follow them
    FillingViews handed;  // to the thread that shows them, once the tile queue finished `number`
    u64 number;
    u64 value;          // what it signals `shown` with after them
    ID3D12Fence* shown; // nullptr without the thread: views show at once
} g_fills = {SRWLOCK_INIT, CONDITION_VARIABLE_INIT};

// Whether the view of record `r` has to wait until its texture is filled: queued then, and the slot keeps the
// view it shows. A slot that shows none has no work reading it. Relocated tables belong to one recording, so
// no work in flight reads those either. Slot lock held.
static bool wait_for_fill(ConsoleDescriptorHeap* heap, u32 slot, u32 desktop_index, u64 id,
                          const ViewRecord* r) {
    if (!g_fills.shown || slot != desktop_index || !(r->key.type_word & DESCRIPTOR_MARKER_IMAGE) ||
        !r->key.keeper || !heap->shown || !heap->shown[desktop_index])
        return false;
    u64 point = texture_sync_fill_point((const ConsoleResource*)r->key.keeper);
    if (point != UINT64_MAX && point <= gpu_queue_completed(gpu_tile_queue_slot()))
        return false;
    u64 raw_id;
    RecordTable* t = record_table_for_id(heap->desktop_type, id, &raw_id);
    if (!console_try_add_ref(heap))
        return false;
    if (!view_records_add_ref(&t->records, raw_id)) { // (also has a texture nothing showed uploaded again)
        console_release(heap);
        return false;
    }
    AcquireSRWLockExclusive(&g_fills.lock);
    g_fills.waiting.push({heap, id, slot});
    ReleaseSRWLockExclusive(&g_fills.lock);
    return true;
}

bool console_descriptor_fills_waiting() {
    return *(const volatile u32*)&g_fills.waiting.count != 0;
}

void console_descriptor_follow_fills(ID3D12CommandQueue* queue) {
    if (!g_fills.shown)
        return;
    AcquireSRWLockExclusive(&g_fills.lock);
    if (g_fills.waiting.count) {
        for (u32 i = 0; i < g_fills.waiting.count; i++) {
            const FillingView& v = g_fills.waiting.items[i];
            u64 raw_id;
            RecordTable* t = record_table_for_id(v.heap->desktop_type, v.id, &raw_id);
            const ViewRecord* r = view_record_at(&t->records, view_record_index(raw_id));
            u64 point = texture_sync_fill_point((const ConsoleResource*)r->key.keeper);
            // Still dirty: its memory is being written, so on console too the view shows before the contents.
            if (point != UINT64_MAX && point > g_fills.number)
                g_fills.number = point;
            g_fills.handed.push(v);
        }
        g_fills.waiting.count = 0;
        g_fills.value++;
        WakeConditionVariable(&g_fills.work);
    }
    u64 value = g_fills.value;
    ReleaseSRWLockExclusive(&g_fills.lock);
    if (queue && g_fills.shown->GetCompletedValue() < value)
        gpu_queue_wait_on(queue, g_fills.shown, value);
}

static void set_record(ConsoleDescriptorHeap* heap, u32 index, u64 id) {
    if (!heap->records && !id)
        return; // no record held there yet
    if (!id && *(const volatile u64*)&heap->records[index] == 0)
        return;
    u64 old = (u64)InterlockedExchange64((volatile LONG64*)&heap_records(heap)[index], (LONG64)id);
    if (old) {
        u64 old_raw;
        RecordTable* old_t = record_table_for_id(heap->desktop_type, old, &old_raw);
        view_records_release(&old_t->records, old_raw);
    }
}

// A slot's marker: its type word and what it names (see DESCRIPTOR_MARKER_MAGIC); false if the slot holds
// none of ours of the heap's type.
static bool slot_marker(const ConsoleDescriptorHeap* heap, const u8* console, u32* type_word, u64* names) {
    u64 q0;
    memcpy(&q0, console, 8);
    memcpy(names, console + 8, 8);
    *type_word = (u32)(q0 >> 32);
    return (u32)q0 == DESCRIPTOR_MARKER_MAGIC && (*type_word & 0xFF) == (u32)heap->desktop_type;
}

static bool native_buffer_view(const ConsoleDescriptorHeap* heap, const u8* console, u64* q0_out, u64* q1_out,
                               u32* kind_out = nullptr) {
    if (heap->desktop_type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        return false;
    u64 q0, q1;
    memcpy(&q0, console, 8);
    memcpy(&q1, console + 8, 8);
    u32 kind = native_buffer_kind(q0, q1);
    if (!kind)
        return false;
    *q0_out = q0;
    *q1_out = q1;
    if (kind_out)
        *kind_out = kind;
    return true;
}

static u64 acquire_or_create_record(D3D12_DESCRIPTOR_HEAP_TYPE type, const ViewKey& key, u32 hash,
                                    RecordTable** out_table, u64* out_raw_id) {
    u32 shard = 0;
    RecordTable* t = record_table_for_hash(type, hash, &shard);
    u32 rec_index;
    u64 raw_id = view_records_acquire(&t->records, key, hash, &rec_index);
    if (!raw_id && rec_index != VIEW_RECORD_NONE) {
        if (record_chunk_ready(t, rec_index) && hold_payload(key)) {
            // Set before publication, while this caller holds the keeper: mirrors later read only
            // this immutable id, never the keeper.
            view_record_at(&t->records, rec_index)->target_id = target_id_for_view(key);
            // Made before the record can be found: whoever finds it copies a finished view.
            // Pre-null non-image resource slots first so a 4-dword buffer write on AMD RDNA 4 can never
            // retain a prior occupant's dwords 4-7 (image views write all 8 dwords; sampler heaps hold
            // samplers only).
            D3D12_CPU_DESCRIPTOR_HANDLE rec_cpu = record_descriptor(t, rec_index);
            if (t->type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV &&
                !(key.type_word & DESCRIPTOR_MARKER_IMAGE))
                gpu_device()->CopyDescriptorsSimple(1, rec_cpu, null_data_descriptor(t->type), t->type);
            write_record_view(key, rec_cpu, record_read_view(t, rec_index, key));
            bool fresh;
            raw_id = view_records_insert(&t->records, rec_index, key, hash, &fresh);
            if (!fresh)
                drop_payload(key, false);
        } else {
            view_records_unreserve(&t->records, rec_index);
        }
    }
    *out_table = t;
    *out_raw_id = raw_id;
    return encode_record_id(type, shard, raw_id);
}

void console_descriptor_cpu_handle(const DescriptorSlot& slot, D3D12_CPU_DESCRIPTOR_HANDLE* out) {
    if (!has_records(slot.type)) {
        *out = slot.cpu;
        return;
    }
    u32 type_word;
    u64 names;
    if (slot_marker(slot.heap, slot.console, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD)) {
        u64 raw_id;
        RecordTable* t = record_table_for_id(slot.type, names, &raw_id);
        const ViewRecord* r = view_records_use(&t->records, raw_id);
        *out = r ? record_descriptor(t, view_record_index(raw_id)) : null_descriptor(slot.type, type_word);
        return;
    }
    u64 q0, q1;
    u32 buf_kind = 0;
    if (native_buffer_view(slot.heap, slot.console, &q0, &q1, &buf_kind)) {
        bool is_uav = buf_kind == NATIVE_BUF_KIND_UAV;
        if (slot.heap->records) {
            u64 cached_id = *(const volatile u64*)&slot.heap->records[slot.index];
            if (cached_id) {
                u64 cached_raw;
                RecordTable* ct = record_table_for_id(slot.type, cached_id, &cached_raw);
                const ViewRecord* cr = view_records_use(&ct->records, cached_raw);
                if (cr && cr->key.bits[0] == (u32)q0 && cr->key.bits[1] == (u32)(q0 >> 32) &&
                    cr->key.bits[2] == (u32)q1 &&
                    ((cr->key.type_word & DESCRIPTOR_MARKER_READ_ONLY) == 0) == is_uav) {
                    *out = record_descriptor(ct, view_record_index(cached_raw));
                    return;
                }
            }
        }
        ViewKey key;
        ID3D12Resource* leased = nullptr;
        u64 pt_base = 0, pt_bytes = 0;
        native_buffer_view_key(q0, q1, &key, &leased, &pt_base, &pt_bytes);
        u32 hash = view_key_hash(key);
        RecordTable* t = nullptr;
        u64 raw_id = 0;
        u64 id = acquire_or_create_record(slot.type, key, hash, &t, &raw_id);
        if (leased)
            leased->Release();
        if (pt_base && pt_bytes)
            gpu_page_tables_view_unpin(pt_base, pt_bytes);
        if (id) {
            set_record(slot.heap, slot.index, id);
            *out = record_descriptor(t, view_record_index(raw_id));
            return;
        }
    }
    *out = null_data_descriptor(slot.type);
}

void console_descriptor_copy_records(const DescriptorSlot& dest, const DescriptorSlot& src, u32 count) {
    if (!has_records(dest.type))
        return;
    // In the order memmove copies overlapping ranges: every source is read before it is written.
    bool backwards = dest.heap == src.heap && dest.index > src.index;
    for (u32 k = 0; k < count; k++) {
        u32 i = backwards ? count - 1 - k : k;
        u32 type_word;
        u64 names;
        u64 id = 0;
        const ViewRecord* copied_rec = nullptr;
        if (slot_marker(dest.heap, dest.console + (u64)i * dest.heap->stride, &type_word, &names) &&
            (type_word & DESCRIPTOR_MARKER_RECORD)) {
            // The copy takes the record the copied marker names, keeping it alive while this slot names it.
            // If the destination already holds a reference to that exact live record, touch it and skip
            // add_ref + exchange + release.
            u64 prev = dest.heap->records ? *(const volatile u64*)&dest.heap->records[dest.index + i] : 0;
            u64 raw_id;
            RecordTable* t = record_table_for_id(dest.type, names, &raw_id);
            if (prev == names && names != 0)
                copied_rec = view_records_use(&t->records, raw_id);
            if (copied_rec) {
                touch_copied_record(dest, dest.index + i, copied_rec);
                continue;
            }
            id = view_records_add_ref(&t->records, raw_id) ? names : 0;
            if (id && dest.heap->visible && dest.heap->visible_count > dest.index + i)
                copied_rec = view_record_at(&t->records, view_record_index(raw_id));
        }
        // Activate before the reference transfer in set_record: the add_ref above (or the previous
        // occupant's reference on the prev path) is what holds this record here.
        touch_copied_record(dest, dest.index + i, copied_rec);
        set_record(dest.heap, dest.index + i, id);
    }
}

// Dead view records are released by a thread of their own (started with the heaps, running for the
// process), off the submitting threads; without it, submissions release a few rounds each.
static SRWLOCK g_desc_tick_lock = SRWLOCK_INIT;
static bool g_desc_tick_thread;
// Monotonic upper bound (within 1 epoch during a tick sweep) of g_resource_records[*].records.epoch,
// read once per mirror_range() so the unchanged FAST_REC skip avoids random 4 MiB shard cache misses.
static volatile long g_resource_epoch_max = 0;

static void tick_record_table(RecordTable* t, u64 now, u32 max_rounds, u32 budget_us, u64* budget_t0) {
    ViewRecords* records = &t->records;
    if (view_records_tick(records, now) && t != &g_sampler_records) {
        u32 ep = *(const volatile u32*)&records->epoch;
        for (;;) {
            long cur = g_resource_epoch_max;
            if ((u32)cur >= ep)
                break;
            if (InterlockedCompareExchange(&g_resource_epoch_max, (long)ep, cur) == cur)
                break;
        }
    }
    if (!view_records_has_dead(records))
        return;
    if (budget_us && !*budget_t0)
        *budget_t0 = prof_now_qpc();
    u32 dead[64];
    for (u32 round = 0; !max_rounds || round < max_rounds; round++) {
        u32 n = view_records_take_dead(records, dead, ARRAY_COUNT(dead));
        if (!n)
            break;
        D3D12_CPU_DESCRIPTOR_HANDLE dsts[128]; // each record's view and read-only view
        D3D12_CPU_DESCRIPTOR_HANDLE srcs[128];
        u32 null_n = 0;
        D3D12_CPU_DESCRIPTOR_HANDLE null_src = null_data_descriptor(t->type);
        IUnknown* res_batch[64];
        u32 res_count = 0;
        for (u32 k = 0; k < n; k++) {
            u32 idx = dead[k];
            const ViewKey& key = view_record_at(records, idx)->key;
            if (t->cpu[idx >> VIEW_RECORD_CHUNK_SHIFT]) {
                dsts[null_n] = record_descriptor(t, idx);
                srcs[null_n] = null_src;
                null_n++;
                D3D12_CPU_DESCRIPTOR_HANDLE read = record_read_view(t, idx, key);
                if (read.ptr) {
                    dsts[null_n] = read;
                    srcs[null_n] = null_read_view();
                    null_n++;
                }
            }
            if (key.resource && !(key.view & VIEW_KEY_PERMANENT_RES))
                res_batch[res_count++] = (IUnknown*)key.resource;
        }
        if (null_n)
            gpu_device()->CopyDescriptors(null_n, dsts, nullptr, null_n, srcs, nullptr, t->type);
        if (res_count)
            gpu_retire_batch(res_batch, res_count);
        for (u32 k = 0; k < n; k++) {
            const ViewKey& key = view_record_at(records, dead[k])->key;
            ID3D12Resource* pt_seg = nullptr;
            u64 pt_off = 0, pt_bytes = 0;
            if (view_key_pt_span(key, &pt_seg, &pt_off, &pt_bytes))
                gpu_page_tables_segment_pin(pt_seg, pt_off, pt_bytes, false);
            if (key.keeper)
                console_release((void*)key.keeper);
        }
        view_records_recycle(records, dead, n);
        if (n < ARRAY_COUNT(dead))
            break;
        if (budget_us && prof_qpc_to_us(prof_now_qpc() - *budget_t0) >= budget_us)
            break;
    }
}

static void run_descriptor_tick_pass(u32 max_rounds, u32 budget_us) {
    u64 now = GetTickCount64();
    u64 budget_t0 = 0;
    for (u32 s = 0; s < RESOURCE_RECORD_SHARDS; s++) {
        tick_record_table(&g_resource_records[s], now, max_rounds, budget_us, &budget_t0);
        if (budget_us && budget_t0 && prof_qpc_to_us(prof_now_qpc() - budget_t0) >= budget_us)
            return;
    }
    tick_record_table(&g_sampler_records, now, max_rounds, budget_us, &budget_t0);
}

static DWORD WINAPI desc_tick_worker(LPVOID) {
    prof_set_thread_name(GetCurrentThreadId(), "desc_tick");
    for (;;) {
        Sleep(100);
        run_descriptor_tick_pass(0, 0);
    }
}

static void start_descriptor_tick() {
    HANDLE thread = CreateThread(nullptr, 0, desc_tick_worker, nullptr, 0, nullptr);
    if (!thread) {
        LOG_W("d3d12", "no thread for releasing dead view records (%lu); submissions release them",
              GetLastError());
        return;
    }
    CloseHandle(thread);
    g_desc_tick_thread = true;
}

void console_descriptor_tick() {
    if (g_desc_tick_thread)
        return;
    if (!TryAcquireSRWLockExclusive(&g_desc_tick_lock))
        return;
    run_descriptor_tick_pass(4, 500);
    ReleaseSRWLockExclusive(&g_desc_tick_lock);
}

// --- descriptor shadow ---------------------------------------------------------------------------------

// A descriptor shadow buffer of `bytes`, mapped for good (upload heap memory is write-combined: written,
// never read back). Created zeroed: no view in any slot.
static ID3D12Resource* create_shadow_buffer(u64 bytes, u8** mapped) {
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    // Shared attempt policy (gpu/upload_attempt.h): GPU_UPLOAD when supported, then upload heap.
    UploadHeapAttemptSpec specs[3];
    u32 spec_count = upload_heap_attempt_specs(true, false, gpu_upload_heap(), false, specs);
    UploadHeapDeviceCtx ctx = {gpu_device(), &desc, (void**)mapped, true};
    UploadHeapOps ops = {upload_heap_device_create, upload_heap_device_map, upload_heap_device_release,
                         gpu_device_lost, &ctx};
    void* resource = nullptr;
    HRESULT hr = run_upload_heap_attempts(specs, spec_count, ops, &resource, nullptr);
    ID3D12Resource* shadow = (ID3D12Resource*)resource;
    if (FAILED(hr)) {
        LOG_E("d3d12", "cannot create a %llu KiB descriptor shadow (0x%08lx)", bytes >> 10, (unsigned long)hr);
        return nullptr;
    }
    return shadow;
}

// Translated programs read a heap's shadow records up to SHADER_HEAP_NULL_SLOT's, where they send heap slots
// past the title's (the shadow is a root view without bounds), and that record must stay zero, a null
// view's. A heap of a few thousand slots writes only its own few records, though, so small heaps share one
// buffer rather than taking that span each: their records sit in its first SHARED_SHADOW_BYTES, and every
// one of them reaches its null record in the zero part after those (SHARED_SHADOW_BYTES is far below the
// null record's offset). A garbage slot of one small heap may read another's record there instead of a zero
// one; the desktop heap holds no view of that heap's at that slot either way, and nothing faults.
#define SHARED_SHADOW_BYTES   MiB(4)
#define SHARED_SHADOW_LARGEST MiB(1) // the largest shadow (of visible slots) shared
// Regions must start on a record boundary as well as a root SRV boundary:
// a stray slot past a small heap must never mistake another heap's payload
// for a window tag. 1024 records are also a whole number of 4 KiB pages.
#define SHARED_SHADOW_GRAIN   KiB(4)
#define SHARED_SHADOW_REGIONS 64
static_assert(SHARED_SHADOW_BYTES <= (u64)SHADER_HEAP_NULL_SLOT * SHADER_SHADOW_RECORD_BYTES,
              "small heaps' null records must lie past every shared record");

struct SharedShadowRegion {
    u64 offset;
    u64 size;
    bool used;
    GpuRetirePoint freed; // a region given back is reused once the GPU is done with work that read it
};

static struct {
    SRWLOCK lock;
    ID3D12Resource* buffer; // made with the first small heap, kept for good
    u8* mapped;
    u64 top; // bytes handed out from the start
    u32 region_count;
    SharedShadowRegion regions[SHARED_SHADOW_REGIONS];
} g_shared_shadow = {SRWLOCK_INIT};

// A region of `bytes` of the shared shadow buffer, zeroed; false if there is no room.
static bool shared_shadow_take(u64 bytes, u64* offset) {
    bool found = false;
    AcquireSRWLockExclusive(&g_shared_shadow.lock);
    if (!g_shared_shadow.buffer)
        g_shared_shadow.buffer = create_shadow_buffer(
            SHARED_SHADOW_BYTES + (u64)(SHADER_HEAP_NULL_SLOT + 1) * SHADER_SHADOW_RECORD_BYTES,
            &g_shared_shadow.mapped);
    for (u32 i = 0; g_shared_shadow.buffer && !found && i < g_shared_shadow.region_count; i++) {
        SharedShadowRegion& r = g_shared_shadow.regions[i];
        if (!r.used && r.size >= bytes && gpu_retire_point_reached(r.freed)) {
            r.used = found = true;
            *offset = r.offset;
            memset(g_shared_shadow.mapped + r.offset, 0, r.size); // the last heap's records
        }
    }
    if (g_shared_shadow.buffer && !found && g_shared_shadow.top + bytes <= SHARED_SHADOW_BYTES &&
        g_shared_shadow.region_count < SHARED_SHADOW_REGIONS) {
        SharedShadowRegion& r = g_shared_shadow.regions[g_shared_shadow.region_count++];
        r = {};
        r.offset = *offset = g_shared_shadow.top;
        r.size = bytes;
        r.used = found = true;
        g_shared_shadow.top += bytes;
    }
    ReleaseSRWLockExclusive(&g_shared_shadow.lock);
    return found;
}

static void shared_shadow_give(u64 offset) {
    AcquireSRWLockExclusive(&g_shared_shadow.lock);
    for (u32 i = 0; i < g_shared_shadow.region_count; i++) {
        SharedShadowRegion& r = g_shared_shadow.regions[i];
        if (r.used && r.offset == offset) {
            r.used = false;
            gpu_retire_point(&r.freed);
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_shared_shadow.lock);
}

// The shadow of a resource heap with `visible_count` shader-visible slots: its buffer (holding a reference),
// where its records start in it, and its GPU address. Records up to SHADER_HEAP_NULL_SLOT's are readable,
// and that one stays zero (see SHARED_SHADOW_BYTES): a heap's own buffer holds them, as records past
// visible_count are never written.
ID3D12Resource* console_create_shadow(u32 visible_count, u8** mapped, u64* gpu) {
    u64 own = (u64)visible_count * SHADER_SHADOW_RECORD_BYTES;
    u64 offset;
    bool fits_shared = own <= SHARED_SHADOW_LARGEST;
    if (fits_shared && shared_shadow_take(ALIGN_UP(own ? own : 1, SHARED_SHADOW_GRAIN), &offset)) {
        ID3D12Resource* shadow = g_shared_shadow.buffer;
        shadow->AddRef();
        *mapped = g_shared_shadow.mapped + offset;
        *gpu = shadow->GetGPUVirtualAddress() + offset;
        return shadow;
    }
    if (fits_shared)
        LOG_W_ONCE("d3d12", "no room left in the shared descriptor shadow; small heaps take %llu MiB each",
                   ((u64)(SHADER_HEAP_NULL_SLOT + 1) * SHADER_SHADOW_RECORD_BYTES) >> 20);
    u32 records = visible_count > SHADER_HEAP_NULL_SLOT ? visible_count : SHADER_HEAP_NULL_SLOT + 1;
    ID3D12Resource* shadow = create_shadow_buffer((u64)records * SHADER_SHADOW_RECORD_BYTES, mapped);
    if (!shadow)
        return nullptr;
    gpu_set_name(shadow, "descriptor shadow (%u slots)", visible_count);
    *gpu = shadow->GetGPUVirtualAddress();
    return shadow;
}

// Lets go of a heap's shadow: a shared one's region is reused once work using it is done.
static void release_shadow(ConsoleDescriptorHeap* heap) {
    if (!heap->shadow)
        return;
    if (heap->shadow == g_shared_shadow.buffer)
        shared_shadow_give(heap->shadow_gpu - g_shared_shadow.buffer->GetGPUVirtualAddress());
    gpu_retire(heap->shadow); // unmapped with its release (the shared buffer keeps a reference)
}

// Writes the shadow record of shader-visible slot `desktop_index` from console slot `console` (see
// shadow_record): `view` is the console descriptor of the view record the slot's marker names, nullptr if
// it names none or the record is gone.
static void write_shadow(ConsoleDescriptorHeap* heap, u32 desktop_index, const u8* console, const u32* view) {
    if (!heap->shadow_cpu)
        return;
    u32 record[SHADER_SHADOW_RECORD_BYTES / 4];
    shadow_record(console, view, record);
    memcpy(heap->shadow_cpu + (u64)desktop_index * SHADER_SHADOW_RECORD_BYTES, record, sizeof(record));
}

static void flush_shadow_batch(ConsoleDescriptorHeap* heap, ShadowWriteBatch* swb) {
    if (!swb || !swb->count)
        return;
    if (heap->shadow_cpu) {
        u32 n = swb->count;
        u32 i = 0;
        while (i < n) {
            u32 start = swb->desktop_index[i];
            u32 run = 1;
            while (i + run < n && swb->desktop_index[i + run] == start + run)
                run++;
            memcpy(heap->shadow_cpu + (u64)start * SHADER_SHADOW_RECORD_BYTES, swb->records[i],
                   (usize)run * SHADER_SHADOW_RECORD_BYTES);
            i += run;
        }
    }
    swb->count = 0;
}

static inline u32* shadow_batch_slot(ConsoleDescriptorHeap* heap, ShadowWriteBatch* swb, u32 desktop_index) {
    if (swb->count == SHADOW_BATCH_CAP)
        flush_shadow_batch(heap, swb);
    u32 idx = swb->count++;
    swb->desktop_index[idx] = desktop_index;
    return swb->records[idx];
}


static inline void push_shadow_cbv(ConsoleDescriptorHeap* heap, ShadowWriteBatch* swb, u32 desktop_index,
                                   const u8* console) {
    if (!heap->shadow_cpu)
        return;
    if (swb) {
        shadow_record_cbv(console, shadow_batch_slot(heap, swb, desktop_index));
        return;
    }
    u32 rec[SHADER_SHADOW_RECORD_BYTES / 4];
    shadow_record_cbv(console, rec);
    memcpy(heap->shadow_cpu + (u64)desktop_index * SHADER_SHADOW_RECORD_BYTES, rec, sizeof(rec));
}

static inline void push_shadow_native_buf(ConsoleDescriptorHeap* heap, ShadowWriteBatch* swb,
                                          u32 desktop_index, const u8* console, u32 buf_kind,
                                          bool zero_records) {
    if (!heap->shadow_cpu)
        return;
    if (swb) {
        shadow_record_native_buf(console, buf_kind, zero_records,
                                 shadow_batch_slot(heap, swb, desktop_index));
        return;
    }
    u32 rec[SHADER_SHADOW_RECORD_BYTES / 4];
    shadow_record_native_buf(console, buf_kind, zero_records, rec);
    memcpy(heap->shadow_cpu + (u64)desktop_index * SHADER_SHADOW_RECORD_BYTES, rec, sizeof(rec));
}

static inline void push_shadow_view(ConsoleDescriptorHeap* heap, ShadowWriteBatch* swb, u32 desktop_index,
                                    const u8* console, u32 type_word, const u32* view) {
    if (!heap->shadow_cpu)
        return;
    if (swb) {
        shadow_record_view(console, type_word, view, shadow_batch_slot(heap, swb, desktop_index));
        return;
    }
    u32 rec[SHADER_SHADOW_RECORD_BYTES / 4];
    shadow_record_view(console, type_word, view, rec);
    memcpy(heap->shadow_cpu + (u64)desktop_index * SHADER_SHADOW_RECORD_BYTES, rec, sizeof(rec));
}

static inline void push_shadow_data(ConsoleDescriptorHeap* heap, ShadowWriteBatch* swb, u32 desktop_index,
                                    const u8* console) {
    if (!heap->shadow_cpu)
        return;
    if (swb) {
        shadow_record_data(console, shadow_batch_slot(heap, swb, desktop_index));
        return;
    }
    u32 rec[SHADER_SHADOW_RECORD_BYTES / 4];
    shadow_record_data(console, rec);
    memcpy(heap->shadow_cpu + (u64)desktop_index * SHADER_SHADOW_RECORD_BYTES, rec, sizeof(rec));
}

// Writes dwords 4-7 of the shadow record of shader-visible slot `desktop_index` from the console slot: the
// title's own bytes after a buffer descriptor, which it may change without touching the descriptor (and so
// without changing the slot's view).
static void write_shadow_tail(ConsoleDescriptorHeap* heap, u32 desktop_index, const u8* console) {
    if (!heap->shadow_cpu)
        return;
    memcpy(heap->shadow_cpu + (u64)desktop_index * SHADER_SHADOW_RECORD_BYTES + SHADER_SHADOW_DATA_OFFSET +
               DESCRIPTOR_MARKER_BYTES,
           console + DESCRIPTOR_MARKER_BYTES, SHADER_SHADOW_DESCRIPTOR_BYTES - DESCRIPTOR_MARKER_BYTES);
}

// Titles build descriptor tables by copying descriptor memory themselves. A slot copied that way
// carries the marker of the descriptor it came from (see views.cpp) and keeps that view, whatever the
// source slot holds since: the view comes from the view record the marker names (see view_records.h).
// Mirrored on every call: the title may have written the table since.
//
// Constant buffer views are written by the title itself (the console runtime inlines their
// creation): a hardware buffer descriptor whose first quadword is the buffer address with a 16-byte
// stride in its top bits, and whose second is the size in 16-byte records with a fixed format word
// on top. Their desktop views are made here, and remade only when the descriptor or the memory
// windows change.
//
// Any other slot holds nothing we know as a descriptor (zeros, title data, a descriptor we don't decode):
// it gets a null view, and its bytes go to the shadow as they are, for programs that read them as data.

// A constant buffer view the title wrote in a resource heap's slot: its address and size in 16-byte records.
static bool native_constant_buffer(const ConsoleDescriptorHeap* heap, const u8* console, u64* address,
                                   u64* records) {
    u64 q0, q1;
    memcpy(&q0, console, 8);
    memcpy(&q1, console + 8, 8);
    if (heap->desktop_type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV ||
        (q0 >> 48) != NATIVE_CBV_STRIDE_BITS || (q1 >> 32) != NATIVE_CBV_FORMAT_BITS)
        return false;
    *address = q0 & NATIVE_CBV_ADDRESS_MASK;
    *records = (u32)q1;
    return true;
}

// Whether every page of [address, address + bytes) is memory the GPU sees.
static bool graphics_memory(u64 address, u64 bytes) {
    u64 last = address + (bytes ? bytes - 1 : 0);
    if (last < address)
        return false;
    for (u64 page = address & ~(u64)(MEM_PAGE_SIZE - 1); page <= last;) {
        MemRange r;
        if (!mem_query_range((const void*)page, &r) || !(r.flags & MEM_RANGE_GPU))
            return false;
        u64 end = (u64)r.base + r.size; // the range covers the pages up to its end
        if (end <= page)
            return false;
        page = end;
    }
    return true;
}

// What NativeView::records holds for a slot holding a view record's view (with the id as the address):
// no constant buffer or buffer view key has every bit set. SEEN_RECORD_IMAGE marks an 8-dword image
// descriptor so subsequent 4-dword buffer-UAV CBV writes know to clear dwords 4-7 first on AMD RDNA 4,
// while buffer records (whose CPU record slot was pre-nulled) skip the redundant CopyDescriptorsSimple.
#define SEEN_RECORD       ~0ull
#define SEEN_DATA         (~0ull - 1)
#define SEEN_RECORD_IMAGE (~0ull - 2)

static inline bool seen_is_record(u64 records) {
    return records == SEEN_RECORD || records == SEEN_RECORD_IMAGE;
}

// Reuses NativeView::epoch (always 0 for native CBV/buffer slots) to note that this shader-visible slot
// currently holds a page-table view pin over its [base, base + bytes) span.
#define SEEN_EPOCH_PT_PINNED 1u

// Page-table-backed CBV and native buffer views point into permanent 4 GiB page-table segment buffers and
// hold a live view_refs pin (stale_page keeps pinned pages in g_pt.stale across remaps), so dropping an
// unrelated GPU window (bumping gpu_window_generation()) never invalidates them. This relies on
// resolve_page never turning a pinned page-table page into a window route: pinned pages stay page-table
// pages (EMPTY or STALE when unmapped), so mirroring the slot again would give the same segment address.
static inline bool seen_generation_matches(const ConsoleDescriptorHeap::NativeView* seen, u32 window_gen) {
    return seen->generation == window_gen || (seen->generation != 0 && seen->epoch == SEEN_EPOCH_PT_PINNED &&
                                              seen->records < SEEN_RECORD_IMAGE);
}

static inline bool native_view_pt_span(const ConsoleDescriptorHeap::NativeView* seen, u64* base_out,
                                       u64* bytes_out) {
    if (!seen || seen->epoch != SEEN_EPOCH_PT_PINNED || seen->records >= SEEN_RECORD_IMAGE)
        return false;
    const u64 raw_reach = 4ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    // Validated native buffer entries always carry the NATIVE_BUF_TAG_PREFIX tag in the high 32 bits of
    // `records`, whereas CBV entries store a 32-bit record count with high 32 bits == 0.
    if ((seen->records >> 32) != 0) {
        u64 base = seen->address & NATIVE_CBV_ADDRESS_MASK;
        u32 stride = (u32)(seen->address >> 48) & 0x3FFFu;
        u32 recs = (u32)seen->records;
        u64 bytes = stride ? (u64)recs * stride : (u64)recs;
        if (bytes > raw_reach)
            bytes = raw_reach;
        if (!base || !bytes)
            return false;
        *base_out = base;
        *bytes_out = bytes;
        return true;
    }
    if ((seen->address >> 48) == 0 && seen->address && seen->records) {
        u64 bytes = seen->records * 16ull;
        if (bytes > raw_reach)
            bytes = raw_reach;
        *base_out = seen->address;
        *bytes_out = bytes;
        return true;
    }
    return false;
}

static bool native_view_same_pt_span(const ConsoleDescriptorHeap::NativeView* seen, u64 new_base,
                                     u64 new_bytes) {
    u64 old_base = 0, old_bytes = 0;
    return native_view_pt_span(seen, &old_base, &old_bytes) &&
           pt_same_page_span(old_base, old_bytes, new_base, new_bytes);
}

static inline void native_view_release_pt_pin(ConsoleDescriptorHeap::NativeView* seen,
                                              DescPtPinBatch* pb = nullptr) {
    if (!seen || seen->epoch != SEEN_EPOCH_PT_PINNED)
        return;
    u64 base = 0, bytes = 0;
    if (native_view_pt_span(seen, &base, &bytes)) {
        seen->epoch = 0;
        desc_pt_pin_batch_release(pb, base, bytes);
    }
}

// Lazily initializes a worker-private CPU-only raw UAV descriptor heap and pre-nulls all slots once so
// every subsequent CopyDescriptors into shader-visible heaps overwrites all 8 dwords (RDNA 4 dwords 4-7
// are guaranteed zero without a separate CopyDescriptorsSimple pre-null).
static bool ensure_native_uav_cache(NativeUavCache* c) {
    if (!c || c->failed)
        return false;
    if (c->heap)
        return true;
    NativeUavTagEntry* entries =
        (NativeUavTagEntry*)calloc(NATIVE_UAV_CACHE_SLOTS, sizeof(NativeUavTagEntry));
    if (!entries) {
        c->failed = true;
        return false;
    }
    ID3D12DescriptorHeap* heap =
        create_cpu_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, // then the read-only views
                        (gpu_read_views() ? 2 : 1) * NATIVE_UAV_CACHE_SLOTS);
    if (!heap) {
        free(entries);
        c->failed = true;
        return false;
    }
    u64 cpu_start = heap->GetCPUDescriptorHandleForHeapStart().ptr;
    u32 stride = g_desktop_stride[D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV];
    D3D12_CPU_DESCRIPTOR_HANDLE null_src = null_data_descriptor(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE srcs[512];
    for (u32 i = 0; i < ARRAY_COUNT(srcs); i++)
        srcs[i] = null_src;
    for (u32 pos = 0; pos < NATIVE_UAV_CACHE_SLOTS; pos += ARRAY_COUNT(srcs)) {
        UINT chunk = NATIVE_UAV_CACHE_SLOTS - pos;
        if (chunk > ARRAY_COUNT(srcs))
            chunk = ARRAY_COUNT(srcs);
        D3D12_CPU_DESCRIPTOR_HANDLE dst_start = {cpu_start + (u64)pos * stride};
        gpu_device()->CopyDescriptors(1, &dst_start, &chunk, chunk, srcs, nullptr,
                                      D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    c->tags.entries = entries;
    c->tags.batch_epoch = 1;
    c->tags.lru_clock = 0;
    c->heap = heap;
    c->cpu_start = cpu_start;
    c->stride = stride;
    return true;
}

// Mirrors a GPU_PT_FAST_READY raw CBV/buffer descriptor through the worker-private pre-nulled CPU-only
// NativeUavCache and DescriptorCopyBatch. Only called for permanent page-table segment buffers.
static bool mirror_pt_raw_uav_cached(ConsoleDescriptorHeap* heap, D3D12_CPU_DESCRIPTOR_HANDLE dst,
                                     u64 address, u64 bytes, const GpuAddress& w, bool cbv,
                                     DescriptorCopyBatch* batch) {
    u64 first_el = 0;
    u32 num_el = 0;
    if (!raw_buffer_view_range(address, bytes, w, &first_el, &num_el, cbv)) {
        push_copy_batch(batch, heap->desktop_type, dst, null_data_descriptor(heap->desktop_type),
                        g_null_cpu[0]);
        return false;
    }
    NativeUavCache* c = batch->uav_cache;
    u32 slot = 0;
    NativeUavLookupKind res = native_uav_tag_lookup(&c->tags, (u64)w.buffer, first_el, num_el, &slot);
    if (res == NATIVE_UAV_NEED_FLUSH) {
        flush_copy_batch(batch, heap->desktop_type);
        res = native_uav_tag_lookup(&c->tags, (u64)w.buffer, first_el, num_el, &slot);
    }
    D3D12_CPU_DESCRIPTOR_HANDLE cached = {c->cpu_start + (u64)slot * c->stride};
    D3D12_CPU_DESCRIPTOR_HANDLE read = {};
    if (gpu_read_views())
        read.ptr = cached.ptr + (u64)NATIVE_UAV_CACHE_SLOTS * c->stride;
    if (res == NATIVE_UAV_MISS)
        write_raw_uav_descriptor(w.buffer, first_el, num_el, cached, read);
    push_copy_batch(batch, heap->desktop_type, dst, cached, c->cpu_start, read);
    return true;
}

static bool mirror_native_constant_buffer(ConsoleDescriptorHeap* heap, u32 desktop_index, const u8* console,
                                          u64 address, u64 records, u32 generation,
                                          DescriptorCopyBatch* batch = nullptr,
                                          PendingShowBatch* psb = nullptr, ShowRecordBatch* sb = nullptr,
                                          WindowCache* wc = nullptr, DescPtPinBatch* pb = nullptr,
                                          ShadowWriteBatch* swb = nullptr) {
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[desktop_index] : nullptr;
    u64 t0, t1;
    memcpy(&t0, console + 16, 8);
    memcpy(&t1, console + 24, 8);
    if (seen && seen_generation_matches(seen, generation) && seen->address == address &&
        seen->records == records) {
        // The slot holds this view (other writes of the slot reset `seen`); write shadow tail only on change.
        if (seen->tail[0] != t0 || seen->tail[1] != t1) {
            write_shadow_tail(heap, desktop_index, console);
            seen->tail[0] = t0;
            seen->tail[1] = t1;
            return true;
        }
        return false;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dst = {heap->visible_cpu_start + (u64)desktop_index * heap->desktop_stride};
    D3D12_CPU_DESCRIPTOR_HANDLE read_dst = slot_read_view(heap->desktop_type, dst);
    u64 old_pt_base = 0, old_pt_bytes = 0;
    bool had_pt_pin = native_view_pt_span(seen, &old_pt_base, &old_pt_bytes);
    // Titles leave constant buffer descriptors naming no memory in slots no program reads (small numbers, all
    // ones as the address): read, such a buffer is unmapped memory, which reads zeros. A null view reads so.
    if (!address || !records) {
        push_copy_batch(batch, heap->desktop_type, dst, null_data_descriptor(heap->desktop_type),
                        g_null_cpu[0]);
        push_shadow_cbv(heap, swb, desktop_index, console);
        queue_show_record(heap, desktop_index, 0, 0, 0, batch, psb, sb, nullptr, 0, swb);
        if (seen) {
            if (had_pt_pin)
                desc_pt_pin_batch_release(pb, old_pt_base, old_pt_bytes);
            seen->address = address;
            seen->records = records;
            seen->tail[0] = t0;
            seen->tail[1] = t1;
            seen->generation = generation;
            seen->epoch = 0;
        }
        return true;
    }
    u64 bytes = records * 16;
    const u64 raw_reach = 4ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    u64 clamped_bytes = bytes > raw_reach ? raw_reach : bytes;
    bool keep_pin = had_pt_pin && bytes / 4 <= 0xFFFFFFFFu &&
                    pt_same_page_span(old_pt_base, old_pt_bytes, address, clamped_bytes);
    GpuAddress w;
    bool have_window = false;
    bool acquired_fast_pin = false;
    ID3D12Resource* escape_buffer =
        nullptr; // consumed by gpu_window_escape_buffer or Release after CBV write
    u64 escape_base = 0, escape_end = 0;
    bool escape_release_only = false;
    GpuPtFastKind fast = GPU_PT_FAST_UNKNOWN;
    if (bytes <= raw_reach) {
        fast =
            desc_pt_classify_and_pin(pb, address, bytes, GPU_READ, seen && !keep_pin, &w, &acquired_fast_pin);
    } else if (gpu_page_tables_is_window(address, bytes)) {
        fast = GPU_PT_FAST_WINDOW;
    }
    if (fast == GPU_PT_FAST_WINDOW) {
        if (wc) {
            u32 cur_gen = gpu_window_generation();
            if (cur_gen == generation) {
                for (u32 k = 0; k < wc->count; k++) {
                    WindowCacheEntry& e = wc->entries[k];
                    if (e.buffer && e.gen == generation && address >= e.base && address <= e.end &&
                        bytes <= e.end - address) {
                        w.buffer = e.buffer;
                        w.offset = e.buffer_offset + (address - e.base);
                        w.desktop_address = e.desktop_address + (address - e.base);
                        w.available = e.end - address;
                        w.permanent = e.permanent;
                        have_window = true;
                        if (!e.permanent && !e.escaped) { // first escape: keep wc's own ref alive
                            e.buffer->AddRef();
                            escape_buffer = e.buffer;
                            escape_base = e.base;
                            escape_end = e.end;
                            e.escaped = true;
                        }
                        if (k > 0) {
                            WindowCacheEntry tmp = e;
                            e = wc->entries[0];
                            wc->entries[0] = tmp;
                        }
                        break;
                    }
                }
            }
            if (!have_window) {
                u64 wbase = 0, wend = 0;
                bool w_escaped = false;
                u32 gen_before = gpu_window_generation();
                if (gpu_window_find_span(address, &w, &wbase, &wend, &w_escaped)) {
                    // Slots past `count` were never filled (caches start with only `count` set): only an
                    // evicted entry holds a reference to drop.
                    u32 slot_idx;
                    if (wc->count < WINDOW_CACHE_ENTRIES) {
                        slot_idx = wc->count++;
                    } else {
                        slot_idx = wc->evict++ & (WINDOW_CACHE_ENTRIES - 1);
                        if (wc->entries[slot_idx].buffer && !wc->entries[slot_idx].permanent)
                            wc->entries[slot_idx].buffer->Release();
                    }
                    WindowCacheEntry ne = {};
                    ne.base = wbase;
                    ne.end = wend;
                    ne.buffer_offset = w.offset - (address - wbase);
                    ne.desktop_address = w.desktop_address - (address - wbase);
                    ne.buffer = w.buffer;
                    ne.gen =
                        (gen_before == generation && gpu_window_generation() == generation) ? generation : 0;
                    ne.permanent = w.permanent;
                    ne.escaped = w.permanent || w_escaped;
                    wc->entries[slot_idx] = ne;
                    if (slot_idx > 0) {
                        WindowCacheEntry tmp = wc->entries[slot_idx];
                        wc->entries[slot_idx] = wc->entries[0];
                        wc->entries[0] = tmp;
                    }
                    have_window = bytes <= w.available;
                    if (have_window && !w.permanent && !w_escaped) {
                        w.buffer->AddRef(); // wc retains find_span's ref; escape consumes this ref
                        escape_buffer = w.buffer;
                        escape_base = wbase;
                        escape_end = wend;
                        wc->entries[0].escaped = true;
                    }
                }
            }
        } else {
            bool w_escaped = false;
            if (gpu_window_find(address, &w, &w_escaped)) {
                if (bytes <= w.available) {
                    have_window = true;
                    if (!w.permanent) {
                        escape_buffer = w.buffer;
                        escape_base = address;
                        escape_end = address + w.available;
                        escape_release_only = w_escaped;
                    }
                } else if (!w.permanent && w.buffer) {
                    w.buffer->Release();
                }
            }
        }
    }
    bool new_is_pt = false;
    bool use_uav_cache = fast == GPU_PT_FAST_READY && batch && batch->uav_cache &&
                         heap->desktop_type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV &&
                         ensure_native_uav_cache(batch->uav_cache);
    if (use_uav_cache) {
        // Pre-nulled CPU-only cache copies all 8 dwords via CopyDescriptors, overwriting prior image
        // dwords 4-7 on AMD RDNA 4 without a separate CopyDescriptorsSimple pre-null.
        bool viewed = mirror_pt_raw_uav_cached(heap, dst, address, bytes, w, true, batch);
        if (!viewed && acquired_fast_pin)
            desc_pt_pin_batch_release(pb, address, clamped_bytes);
        new_is_pt = viewed;
    } else {
        // Buffer UAV writes on AMD RDNA 4 only overwrite dwords 0-3 of a 32-byte descriptor slot, leaving
        // prior texture descriptor dwords 4-7 intact unless cleared first via a full-slot copy. Buffer
        // ViewRecords already had their CPU record slots pre-nulled, so only prior 8-dword image views (or
        // uninitialized/invalidated slots) need the CopyDescriptorsSimple clear.
        if ((!seen || !seen->generation || seen->records == SEEN_RECORD_IMAGE) && heap->shown &&
            desktop_index < heap->visible_count && *(const volatile u64*)&heap->shown[desktop_index] != 0)
            gpu_device()->CopyDescriptorsSimple(1, dst, null_data_descriptor(heap->desktop_type),
                                                heap->desktop_type);
        if (fast == GPU_PT_FAST_READY) {
            bool viewed = write_constant_buffer_view_translated(address, bytes, w, dst, read_dst);
            if (!viewed && acquired_fast_pin)
                desc_pt_pin_batch_release(pb, address, clamped_bytes);
            new_is_pt = viewed;
        } else if (have_window) {
            write_constant_buffer_view_translated(address, bytes, w, dst, read_dst);
            if (escape_buffer) {
                if (escape_release_only)
                    escape_buffer->Release();
                else
                    gpu_window_escape_buffer(escape_buffer, escape_base, escape_end);
            }
        } else {
            u64 viewed = address;
            if (address && records && !graphics_memory(address, bytes)) {
                LOG_W_ONCE("d3d12",
                           "a constant buffer descriptor the title wrote names 0x%llx+0x%llx, which isn't "
                           "graphics memory: it reads zeros (logged once)",
                           (unsigned long long)address, (unsigned long long)bytes);
                viewed = 0;
            }
            keep_pin = had_pt_pin && viewed && bytes / 4 <= 0xFFFFFFFFu &&
                       pt_same_page_span(old_pt_base, old_pt_bytes, viewed, clamped_bytes);
            write_constant_buffer_view(viewed, bytes, dst, read_dst, seen && !keep_pin, &new_is_pt);
        }
    }
    push_shadow_cbv(heap, swb, desktop_index, console);
    queue_show_record(heap, desktop_index, 0, 0, 0, batch, psb, sb, nullptr, 0, swb);
    if (seen) {
        if (had_pt_pin && (!new_is_pt || !keep_pin))
            desc_pt_pin_batch_release(pb, old_pt_base, old_pt_bytes);
        seen->address = address;
        seen->records = records;
        seen->tail[0] = t0;
        seen->tail[1] = t1;
        seen->generation = generation;
        seen->epoch = new_is_pt ? SEEN_EPOCH_PT_PINNED : 0;
    }
    return true;
}

static bool mirror_native_buffer(ConsoleDescriptorHeap* heap, u32 desktop_index, const u8* console, u64 q0,
                                 u64 q1, u32 kind, u32 generation, DescriptorCopyBatch* batch = nullptr,
                                 PendingShowBatch* psb = nullptr, ShowRecordBatch* sb = nullptr,
                                 WindowCache* wc = nullptr, DescPtPinBatch* pb = nullptr,
                                 ShadowWriteBatch* swb = nullptr, bool tracked_writes = false) {
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[desktop_index] : nullptr;
    u64 t0, t1;
    memcpy(&t0, console + 16, 8);
    memcpy(&t1, console + 24, 8);
    if (seen && seen_generation_matches(seen, generation) && seen->address == q0 && seen->records == q1) {
        if (seen->tail[0] != t0 || seen->tail[1] != t1) {
            write_shadow_tail(heap, desktop_index, console);
            seen->tail[0] = t0;
            seen->tail[1] = t1;
            return true;
        }
        return false;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dst = {heap->visible_cpu_start + (u64)desktop_index * heap->desktop_stride};
    D3D12_CPU_DESCRIPTOR_HANDLE read_dst = slot_read_view(heap->desktop_type, dst);
    u64 old_pt_base = 0, old_pt_bytes = 0;
    bool had_pt_pin = native_view_pt_span(seen, &old_pt_base, &old_pt_bytes);
    u64 base = q0 & NATIVE_CBV_ADDRESS_MASK;
    u32 stride = (u32)(q0 >> 48) & 0x3FFFu;
    u32 records = (u32)q1;
    u64 bytes = stride ? (u64)records * stride : (u64)records;
    const u64 raw_reach = 4ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    u64 translate_bytes = bytes > raw_reach ? raw_reach : bytes;
    if (!base || !translate_bytes) {
        push_copy_batch(batch, heap->desktop_type, dst, null_data_descriptor(heap->desktop_type),
                        g_null_cpu[0]);
        push_shadow_native_buf(heap, swb, desktop_index, console, kind, records != 0);
        queue_show_record(heap, desktop_index, 0, 0, 0, batch, psb, sb, nullptr, 0, swb);
        if (seen) {
            if (had_pt_pin)
                desc_pt_pin_batch_release(pb, old_pt_base, old_pt_bytes);
            seen->address = q0;
            seen->records = q1;
            seen->tail[0] = t0;
            seen->tail[1] = t1;
            seen->generation = generation;
            seen->epoch = 0;
        }
        return true;
    }
    GpuAccess access = kind == NATIVE_BUF_KIND_UAV ? GPU_WRITE : GPU_READ;
    bool set_tracked = (kind == NATIVE_BUF_KIND_UAV && !tracked_writes);
    if (set_tracked)
        gpu_page_tables_tracked_writes(true);
    bool reads_window = kind == NATIVE_BUF_KIND_SRV_WIN;
    bool keep_pin = had_pt_pin && pt_same_page_span(old_pt_base, old_pt_bytes, base, translate_bytes);

    GpuAddress w;
    bool have_window = false;
    bool acquired_fast_pin = false;
    ID3D12Resource* escape_buffer = nullptr;
    u64 escape_base = 0, escape_end = 0;
    bool escape_release_only = false;
    GpuPtFastKind fast = desc_pt_classify_and_pin(pb, base, translate_bytes, access, seen && !keep_pin, &w,
                                                  &acquired_fast_pin);
    if (fast == GPU_PT_FAST_WINDOW) {
        if (wc) {
            u32 cur_gen = gpu_window_generation();
            if (cur_gen == generation) {
                for (u32 k = 0; k < wc->count; k++) {
                    WindowCacheEntry& e = wc->entries[k];
                    if (e.buffer && e.gen == generation && base >= e.base && base <= e.end &&
                        translate_bytes <= e.end - base) {
                        w.buffer = e.buffer;
                        w.offset = e.buffer_offset + (base - e.base);
                        w.desktop_address = e.desktop_address + (base - e.base);
                        w.available = e.end - base;
                        w.permanent = e.permanent;
                        have_window = true;
                        if (!e.permanent && !e.escaped) {
                            e.buffer->AddRef();
                            escape_buffer = e.buffer;
                            escape_base = e.base;
                            escape_end = e.end;
                            e.escaped = true;
                        }
                        if (k > 0) {
                            WindowCacheEntry tmp = e;
                            e = wc->entries[0];
                            wc->entries[0] = tmp;
                        }
                        break;
                    }
                }
            }
            if (!have_window) {
                u64 wbase = 0, wend = 0;
                bool w_escaped = false;
                u32 gen_before = gpu_window_generation();
                if (gpu_window_find_span(base, &w, &wbase, &wend, &w_escaped)) {
                    // Slots past `count` were never filled (caches start with only `count` set): only an
                    // evicted entry holds a reference to drop.
                    u32 slot_idx;
                    if (wc->count < WINDOW_CACHE_ENTRIES) {
                        slot_idx = wc->count++;
                    } else {
                        slot_idx = wc->evict++ & (WINDOW_CACHE_ENTRIES - 1);
                        if (wc->entries[slot_idx].buffer && !wc->entries[slot_idx].permanent)
                            wc->entries[slot_idx].buffer->Release();
                    }
                    WindowCacheEntry ne = {};
                    ne.base = wbase;
                    ne.end = wend;
                    ne.buffer_offset = w.offset - (base - wbase);
                    ne.desktop_address = w.desktop_address - (base - wbase);
                    ne.buffer = w.buffer;
                    ne.gen =
                        (gen_before == generation && gpu_window_generation() == generation) ? generation : 0;
                    ne.permanent = w.permanent;
                    ne.escaped = w.permanent || w_escaped;
                    wc->entries[slot_idx] = ne;
                    if (slot_idx > 0) {
                        WindowCacheEntry tmp = wc->entries[slot_idx];
                        wc->entries[slot_idx] = wc->entries[0];
                        wc->entries[0] = tmp;
                    }
                    have_window = translate_bytes <= w.available;
                    if (have_window && !w.permanent && !w_escaped) {
                        w.buffer->AddRef();
                        escape_buffer = w.buffer;
                        escape_base = wbase;
                        escape_end = wend;
                        wc->entries[0].escaped = true;
                    }
                }
            }
        } else {
            bool w_escaped = false;
            if (gpu_window_find(base, &w, &w_escaped)) {
                if (translate_bytes <= w.available) {
                    have_window = true;
                    if (!w.permanent) {
                        escape_buffer = w.buffer;
                        escape_base = base;
                        escape_end = base + w.available;
                        escape_release_only = w_escaped;
                    }
                } else if (!w.permanent && w.buffer) {
                    w.buffer->Release();
                }
            }
        }
    }
    bool viewed = false;
    bool new_is_pt = false;
    bool use_uav_cache = fast == GPU_PT_FAST_READY && batch && batch->uav_cache &&
                         heap->desktop_type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV &&
                         ensure_native_uav_cache(batch->uav_cache);
    if (use_uav_cache) {
        viewed = mirror_pt_raw_uav_cached(heap, dst, base, bytes, w, false, batch);
        if (!viewed && acquired_fast_pin)
            desc_pt_pin_batch_release(pb, base, translate_bytes);
        new_is_pt = viewed;
    } else {
        if ((!seen || !seen->generation || seen->records == SEEN_RECORD_IMAGE) && heap->shown &&
            desktop_index < heap->visible_count && *(const volatile u64*)&heap->shown[desktop_index] != 0)
            gpu_device()->CopyDescriptorsSimple(1, dst, null_data_descriptor(heap->desktop_type),
                                                heap->desktop_type);
        if (fast == GPU_PT_FAST_READY) {
            viewed = write_raw_buffer_view_translated(base, bytes, w, dst, read_dst);
            if (!viewed && acquired_fast_pin)
                desc_pt_pin_batch_release(pb, base, translate_bytes);
            new_is_pt = viewed;
        } else if (have_window) {
            viewed = write_raw_buffer_view_translated(base, bytes, w, dst, read_dst);
            if (escape_buffer) {
                if (escape_release_only)
                    escape_buffer->Release();
                else
                    gpu_window_escape_buffer(escape_buffer, escape_base, escape_end);
            }
        } else {
            viewed = write_raw_buffer_view(base, bytes, access, reads_window, dst, read_dst,
                                           seen && !keep_pin, &new_is_pt);
        }
    }
    if (set_tracked)
        gpu_page_tables_tracked_writes(false);
    push_shadow_native_buf(heap, swb, desktop_index, console, kind, !viewed && records != 0);
    queue_show_record(heap, desktop_index, 0, 0, 0, batch, psb, sb, nullptr, 0, swb);
    if (seen) {
        if (had_pt_pin && (!(viewed && new_is_pt) || !keep_pin))
            desc_pt_pin_batch_release(pb, old_pt_base, old_pt_bytes);
        seen->address = q0;
        seen->records = q1;
        seen->tail[0] = t0;
        seen->tail[1] = t1;
        seen->generation = generation;
        seen->epoch = (viewed && new_is_pt) ? SEEN_EPOCH_PT_PINNED : 0;
    }
    return true;
}

// A slot naming a view record (the view was made there, or the slot is a copy) takes the record's view: the
// view made then, whatever the slot it was made in holds since. A record no longer alive (no slot held it
// and no copy was mirrored for a while) leaves a null view of the same kind, and a null view's shadow record.
// Records never change while they live, so a shader-visible slot that holds one's view keeps it until the
// slot is written otherwise: noted per slot of resource heaps like constant buffer views.

// Copies the batch's `src` (views or read-only views) to its `dst`, runs of neighbours together.
static void copy_batch_views(const DescriptorCopyBatch* b, const D3D12_CPU_DESCRIPTOR_HANDLE* dst,
                             const D3D12_CPU_DESCRIPTOR_HANDLE* src, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    if (b->count == 1) {
        gpu_device()->CopyDescriptorsSimple(1, dst[0], src[0], type);
    } else {
        u32 stride = g_desktop_stride[type];
        D3D12_CPU_DESCRIPTOR_HANDLE dst_s[COPY_BATCH_CAP], src_s[COPY_BATCH_CAP];
        UINT dst_n[COPY_BATCH_CAP], src_n[COPY_BATCH_CAP];
        u32 dc = 0, sc = 0;
        u64 prev_src_base = 0;
        for (u32 i = 0; i < b->count; i++) {
            if (dc && dst[i].ptr == dst_s[dc - 1].ptr + (u64)dst_n[dc - 1] * stride) {
                dst_n[dc - 1]++;
            } else {
                dst_s[dc] = dst[i];
                dst_n[dc++] = 1;
            }
            bool src_adj = sc && src[i].ptr == src_s[sc - 1].ptr + (u64)src_n[sc - 1] * stride;
            if (src_adj && b->src_base[i] == prev_src_base) {
                src_n[sc - 1]++;
            } else {
                if (src_adj)
                    LOG_E_ONCE("d3d12",
                               "flush_copy_batch: prevented cross-heap src coalescing (0x%llx base 0x%llx vs "
                               "0x%llx)",
                               (unsigned long long)src[i].ptr, (unsigned long long)b->src_base[i],
                               (unsigned long long)prev_src_base);
                src_s[sc] = src[i];
                src_n[sc++] = 1;
                prev_src_base = b->src_base[i];
            }
        }
        if (dc == 1 && sc == 1)
            gpu_device()->CopyDescriptorsSimple(b->count, dst_s[0], src_s[0], type);
        else
            gpu_device()->CopyDescriptors(dc, dst_s, dst_n, sc, src_s, sc == b->count ? nullptr : src_n,
                                          type);
    }
}

static void flush_copy_batch(DescriptorCopyBatch* b, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    if (!b || !b->count)
        return;
    copy_batch_views(b, b->dst, b->src, type);
    if (slot_read_view(type, b->dst[0]).ptr) {
        D3D12_CPU_DESCRIPTOR_HANDLE dst[COPY_BATCH_CAP];
        for (u32 i = 0; i < b->count; i++)
            dst[i] = slot_read_view(type, b->dst[i]);
        copy_batch_views(b, dst, b->read, type);
    }
    b->count = 0;
    if (b->uav_cache)
        b->uav_cache->tags.batch_epoch++;
}

static void push_copy_batch(DescriptorCopyBatch* b, D3D12_DESCRIPTOR_HEAP_TYPE type,
                            D3D12_CPU_DESCRIPTOR_HANDLE dst, D3D12_CPU_DESCRIPTOR_HANDLE src, u64 src_base,
                            D3D12_CPU_DESCRIPTOR_HANDLE read) {
    if (!read.ptr)
        read = null_read_view();
    if (!b) {
        gpu_device()->CopyDescriptorsSimple(1, dst, src, type);
        D3D12_CPU_DESCRIPTOR_HANDLE read_dst = slot_read_view(type, dst);
        if (read_dst.ptr)
            gpu_device()->CopyDescriptorsSimple(1, read_dst, read, type);
        return;
    }
    b->dst[b->count] = dst;
    b->src[b->count] = src;
    b->src_base[b->count] = src_base;
    b->read[b->count] = read;
    b->count++;
    if (b->count == ARRAY_COUNT(b->dst))
        flush_copy_batch(b, type);
}

static bool mirror_record_view(ConsoleDescriptorHeap* heap, u32 slot, u32 desktop_index, const u8* console,
                               u32 type_word, u64 id, DescriptorCopyBatch* batch,
                               PendingShowBatch* psb = nullptr, ShowRecordBatch* sb = nullptr,
                               bool filled = false, DescPtPinBatch* pb = nullptr,
                               ShadowWriteBatch* swb = nullptr) {
    u64 raw_id;
    RecordTable* t = record_table_for_id(heap->desktop_type, id, &raw_id);
    u32 rec_epoch = *(const volatile u32*)&t->records.epoch;
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[desktop_index] : nullptr;
    bool same = seen && seen->generation && seen->address == id && seen_is_record(seen->records);
    if (same && rec_epoch != 0 && seen->epoch != 0 &&
        (u32)(rec_epoch - seen->epoch) < VIEW_RECORD_SKIP_EPOCHS) {
        // Touched within half the grace window: guaranteed live, skip ViewRecord lookup.
        if (heap->shadow_cpu && !(type_word & DESCRIPTOR_MARKER_IMAGE)) {
            u64 t0, t1;
            memcpy(&t0, console + 16, 8);
            memcpy(&t1, console + 24, 8);
            if (seen->tail[0] != t0 || seen->tail[1] != t1) {
                write_shadow_tail(heap, desktop_index, console);
                seen->tail[0] = t0;
                seen->tail[1] = t1;
                return true;
            }
        }
        return false;
    }
    const ViewRecord* r = view_records_use(&t->records, raw_id); // keeps it alive while copies use it
    if (same) {
        u64 cur_shown = (heap->shown && desktop_index < heap->visible_count)
                            ? *(const volatile u64*)&heap->shown[desktop_index]
                            : 0;
        if (!r) {
            LOG_E_ONCE("d3d12",
                  "stale shader-visible slot %u (console %u): seen live record 0x%llx died (shown=0x%llx)",
                  desktop_index, slot, (unsigned long long)id, (unsigned long long)cur_shown);
        } else if (cur_shown != id) {
            LOG_E_ONCE("d3d12",
                  "shader-visible slot %u (console %u): seen record 0x%llx differs from shown 0x%llx; "
                  "re-mirroring",
                  desktop_index, slot, (unsigned long long)id, (unsigned long long)cur_shown);
            same = false;
        }
    }
    if (r && same) {
        seen->epoch = rec_epoch;
        if (heap->shadow_cpu && !(type_word & DESCRIPTOR_MARKER_IMAGE)) {
            u64 t0, t1;
            memcpy(&t0, console + 16, 8);
            memcpy(&t1, console + 24, 8);
            if (seen->tail[0] != t0 || seen->tail[1] != t1) {
                write_shadow_tail(heap, desktop_index, console);
                seen->tail[0] = t0;
                seen->tail[1] = t1;
                return true;
            }
        }
        return false;
    }
    if (r && !filled && wait_for_fill(heap, slot, desktop_index, id, r))
        return false;
    D3D12_CPU_DESCRIPTOR_HANDLE dst = {heap->visible_cpu_start + (u64)desktop_index * heap->desktop_stride};
    // Touch before any publication: show_record/queue_show_record publish `shown` and the block
    // below publishes `seen`, so a mirror that finds this record already shown must already know
    // its tiles were activated.
    if (r)
        touch_target_record(r);
    if (r && !psb && !show_record(heap, desktop_index, id, t, raw_id))
        r = nullptr;
    if (seen) {
        native_view_release_pt_pin(seen, pb);
        seen->address = id;
        seen->records = (type_word & DESCRIPTOR_MARKER_IMAGE) ? SEEN_RECORD_IMAGE : SEEN_RECORD;
        if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE)
            memcpy(seen->tail, console + 16, 16);
        seen->generation = r ? 1 : 0; // a null view is written again, the record may be named anew
        seen->epoch = r ? rec_epoch : 0;
    }
    if (r) {
        u32 rec_idx = view_record_index(raw_id);
        u64 src_base = t->cpu[rec_idx >> VIEW_RECORD_CHUNK_SHIFT];
        push_copy_batch(batch, heap->desktop_type, dst, record_descriptor(t, rec_idx), src_base,
                        record_read_view(t, rec_idx, r->key));
        push_shadow_view(heap, swb, desktop_index, console, type_word, r->key.bits);
        if (psb)
            queue_show_record(heap, desktop_index, id, type_word, slot, batch, psb, sb, t, raw_id, swb);
    } else {
        LOG_W_ONCE(
            "d3d12",
            "descriptor slot %u of a table copies a view (type word 0x%x) gone since (0x%llx): null view",
            slot, type_word, id);
        u64 null_base = g_null_cpu[heap->desktop_type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER ? 1 : 0];
        push_copy_batch(batch, heap->desktop_type, dst, null_descriptor(heap->desktop_type, type_word),
                        null_base);
        push_shadow_view(heap, swb, desktop_index, console, type_word, nullptr);
        queue_show_record(heap, desktop_index, 0, 0, slot, batch, psb, sb, nullptr, 0, swb);
    }
    return true;
}

static void show_filled_view(const FillingView& v) {
    ConsoleDescriptorHeap* heap = v.heap;
    SRWLOCK* lock = heap_slot_lock(heap, v.slot);
    AcquireSRWLockExclusive(lock);
    u8 console[CONSOLE_DESCRIPTOR_SIZE_RESOURCE];
    memcpy(console, heap->memory + (u64)v.slot * heap->stride, sizeof(console));
    u32 type_word;
    u64 names;
    // A slot written again since was mirrored, or waits, for what it holds now.
    if (slot_marker(heap, console, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD) &&
        names == v.id)
        mirror_record_view(heap, v.slot, v.slot, console, type_word, v.id, nullptr, nullptr, nullptr, true);
    ReleaseSRWLockExclusive(lock);
    u64 raw_id;
    RecordTable* t = record_table_for_id(heap->desktop_type, v.id, &raw_id);
    view_records_release(&t->records, raw_id);
    console_release(heap);
}

static DWORD WINAPI show_filled_worker(LPVOID) {
    prof_set_thread_name(GetCurrentThreadId(), "show_filled");
    FillingViews views = {};
    for (;;) {
        AcquireSRWLockExclusive(&g_fills.lock);
        while (!g_fills.handed.count)
            SleepConditionVariableSRW(&g_fills.work, &g_fills.lock, INFINITE, 0);
        FillingViews taken = g_fills.handed;
        g_fills.handed = views;
        views = taken;
        u64 number = g_fills.number, value = g_fills.value;
        ReleaseSRWLockExclusive(&g_fills.lock);
        gpu_queue_wait(gpu_tile_queue_slot(), number);
        for (u32 i = 0; i < views.count; i++)
            show_filled_view(views.items[i]);
        views.count = 0;
        g_fills.shown->Signal(value);
    }
}

static void start_show_filled() {
    ID3D12Fence* fence = nullptr;
    HRESULT hr = gpu_device()->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    HANDLE thread =
        SUCCEEDED(hr) ? CreateThread(nullptr, 0, show_filled_worker, nullptr, 0, nullptr) : nullptr;
    if (!thread) {
        LOG_W("d3d12", "no thread for views of textures being filled: they show before the contents");
        if (fence)
            fence->Release();
        return;
    }
    CloseHandle(thread);
    g_fills.shown = fence;
}

static constexpr u64 zero_slot_fingerprint() {
    u64 h = 0x9E3779B97F4A7C15ull;
    for (u32 i = 0; i < CONSOLE_DESCRIPTOR_SIZE_RESOURCE / 8; i++) {
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    }
    return h;
}
static constexpr u64 k_zero_slot_fp = zero_slot_fingerprint();

// A fingerprint of a resource slot's bytes, which notes what the shadow record of a slot holding data has.
// Each step maps the running value one to one, so slots that differ in one quadword always differ; others
// collide with odds of 2^-64 (the record would keep the older bytes until the slot changes again).
static inline u64 slot_fingerprint_q(const u64 q[CONSOLE_DESCRIPTOR_SIZE_RESOURCE / 8]) {
    if ((q[0] | q[1] | q[2] | q[3]) == 0)
        return k_zero_slot_fp;
    u64 h = 0x9E3779B97F4A7C15ull;
    for (u32 i = 0; i < CONSOLE_DESCRIPTOR_SIZE_RESOURCE / 8; i++) {
        h = (h ^ q[i]) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    }
    return h;
}

static u64 slot_fingerprint(const u8* console) {
    u64 q[CONSOLE_DESCRIPTOR_SIZE_RESOURCE / 8];
    memcpy(q, console, sizeof(q));
    return slot_fingerprint_q(q);
}

// A slot holding nothing we know as a descriptor: a null view (written once while the slot keeps holding
// such bytes), and its bytes in the shadow (written when they change). Titles keep data in table slots and
// leave slots zeroed; a descriptor the title put together itself in a form we don't decode reads as null
// too, which the warning points out.
static bool mirror_data_slot_fp(ConsoleDescriptorHeap* heap, u32 slot, u32 desktop_index, const u8* console,
                                u64 fingerprint, DescriptorCopyBatch* batch = nullptr,
                                PendingShowBatch* psb = nullptr, ShowRecordBatch* sb = nullptr,
                                DescPtPinBatch* pb = nullptr, ShadowWriteBatch* swb = nullptr) {
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[desktop_index] : nullptr;
    bool null_view = seen && seen->generation && seen->records == SEEN_DATA;
    if (null_view && seen->address == fingerprint)
        return false;
    if (seen) {
        native_view_release_pt_pin(seen, pb);
        seen->address = fingerprint;
        seen->records = SEEN_DATA;
        seen->generation = 1;
        seen->epoch = 0;
    }
    if (!null_view) {
        u64 q0, q1;
        memcpy(&q0, console, 8);
        memcpy(&q1, console + 8, 8);
        if (q0 | q1)
            LOG_W_ONCE("d3d12",
                       "descriptor slot %u holds no descriptor we made or decode (0x%016llx 0x%016llx): null "
                       "view; programs reading the slot as data see its bytes",
                       slot, q0, q1);
        D3D12_CPU_DESCRIPTOR_HANDLE dst = {heap->visible_cpu_start +
                                           (u64)desktop_index * heap->desktop_stride};
        u64 null_base = g_null_cpu[heap->desktop_type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER ? 1 : 0];
        push_copy_batch(batch, heap->desktop_type, dst, null_data_descriptor(heap->desktop_type), null_base);
    }
    push_shadow_data(heap, swb, desktop_index, console);
    queue_show_record(heap, desktop_index, 0, 0, slot, batch, psb, sb, nullptr, 0, swb);
    return true;
}

static bool mirror_data_slot(ConsoleDescriptorHeap* heap, u32 slot, u32 desktop_index, const u8* console,
                             DescriptorCopyBatch* batch = nullptr, PendingShowBatch* psb = nullptr,
                             ShowRecordBatch* sb = nullptr, DescPtPinBatch* pb = nullptr,
                             ShadowWriteBatch* swb = nullptr) {
    u64 fingerprint = heap->shadow_cpu ? slot_fingerprint(console) : 0; // sampler heaps have no shadow
    return mirror_data_slot_fp(heap, slot, desktop_index, console, fingerprint, batch, psb, sb, pb, swb);
}

void console_descriptor_write_record(const DescriptorSlot& slot, const ViewKey& key) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u32 hash = view_key_hash(key);
    u32 shard = 0;
    RecordTable* t = record_table_for_hash(slot.type, hash, &shard);
    ConsoleDescriptorHeap* heap = slot.heap;
    u32 index = slot.index;
    u64 id = 0;
    u64 raw_id = 0;
    bool reused_slot = false;
    if (has_records(slot.type) && heap->records) {
        u64 prev_id = *(const volatile u64*)&heap->records[index];
        if (prev_id) {
            u64 prev_raw;
            RecordTable* prev_t = record_table_for_id(slot.type, prev_id, &prev_raw);
            if (prev_t == t) {
                const ViewRecord* pr = view_records_use(&t->records, prev_raw);
                if (pr && pr->hash == hash && pr->key.bits[0] == key.bits[0] &&
                    pr->key.resource == key.resource && memcmp(&pr->key, &key, sizeof(ViewKey)) == 0) {
                    u32 prev_gen = (u32)(prev_raw >> 32);
                    if (view_record_generation(pr) == prev_gen && pr->state == VIEW_RECORD_LIVE &&
                        *(const volatile u64*)&heap->records[index] == prev_id) {
                        id = prev_id;
                        raw_id = prev_raw;
                        reused_slot = true;
                    }
                }
            }
        }
    }
    if (!reused_slot) {
        id = acquire_or_create_record(slot.type, key, hash, &t, &raw_id);
        if (!id) {
            LOG_E_ONCE("d3d12",
                       "no view record for a view (heap type %d, type word 0x%x): writing null views",
                       slot.type, key.type_word);
        }
    }
    u64 t1 = t0 ? prof_now_qpc() : 0;
    if (t0)
        prof_add_view_sub(2, t1 - t0);
    u32 rec_epoch = *(const volatile u32*)&t->records.epoch;
    D3D12_CPU_DESCRIPTOR_HANDLE src_desc =
        raw_id ? record_descriptor(t, view_record_index(raw_id)) : null_descriptor(slot.type, key.type_word);
    D3D12_CPU_DESCRIPTOR_HANDLE read_desc = {};
    if (raw_id)
        read_desc = record_read_view(t, view_record_index(raw_id), key);
    struct {
        u32 magic;
        u32 type;
        u64 id;
    } marker = {DESCRIPTOR_MARKER_MAGIC, key.type_word, id};
    console_descriptor_write_bytes(heap, slot.console, &marker, sizeof(marker));
    if (!reused_slot && has_records(slot.type))
        set_record(heap, index, id);
    if (slot.visible_cpu.ptr) {
        SRWLOCK* lock = heap_slot_lock(heap, index);
        AcquireSRWLockExclusive(lock);
        u8 console_snap[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
        u32 cbytes =
            heap->stride < CONSOLE_DESCRIPTOR_SIZE_RESOURCE ? heap->stride : CONSOLE_DESCRIPTOR_SIZE_RESOURCE;
        memcpy(console_snap, slot.console, cbytes);
        if (memcmp(console_snap, &marker, sizeof(marker)) == 0) {
            ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[index] : nullptr;
            bool same_vis = id != 0 && seen && seen->generation && seen_is_record(seen->records) &&
                            seen->address == id && heap->shown &&
                            *(const volatile u64*)&heap->shown[index] == id;
            if (!same_vis && raw_id &&
                wait_for_fill(heap, index, index, id,
                              view_record_at(&t->records, view_record_index(raw_id)))) {
                // shown once the texture is filled
            } else if (!same_vis) {
                u64 shown_id = id;
                if (shown_id) {
                    // Touch before show_record publishes `shown`, via the record this write holds.
                    if (raw_id)
                        touch_target_record(view_record_at(&t->records, view_record_index(raw_id)));
                    if (!show_record(heap, index, shown_id, t, raw_id)) {
                        shown_id = 0;
                        src_desc = null_descriptor(slot.type, key.type_word);
                        read_desc = {};
                    }
                } else {
                    show_record(heap, index, 0);
                }
                push_copy_batch(nullptr, slot.type, slot.visible_cpu, src_desc, 0, read_desc);
                push_shadow_view(heap, nullptr, index, console_snap, key.type_word,
                                 shown_id ? key.bits : nullptr);
                if (seen) {
                    native_view_release_pt_pin(seen);
                    seen->address = shown_id;
                    seen->records =
                        (key.type_word & DESCRIPTOR_MARKER_IMAGE) ? SEEN_RECORD_IMAGE : SEEN_RECORD;
                    if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE)
                        memcpy(seen->tail, console_snap + 16, 16);
                    seen->generation = shown_id ? 1 : 0;
                    seen->epoch = shown_id ? rec_epoch : 0;
                }
            } else {
                seen->epoch = rec_epoch;
                if (heap->shadow_cpu && !(key.type_word & DESCRIPTOR_MARKER_IMAGE)) {
                    u64 tail0, tail1;
                    memcpy(&tail0, console_snap + 16, 8);
                    memcpy(&tail1, console_snap + 24, 8);
                    if (seen->tail[0] != tail0 || seen->tail[1] != tail1) {
                        write_shadow_tail(heap, index, console_snap);
                        seen->tail[0] = tail0;
                        seen->tail[1] = tail1;
                    }
                }
            }
        }
        ReleaseSRWLockExclusive(lock);
    }
    if (t1)
        prof_add_view_sub(3, prof_now_qpc() - t1);
}

void console_descriptor_write_cbv(const DescriptorSlot& slot, u64 cbv_addr, u64 cbv_size, u64 native_addr,
                                  u64 native_records) {
    ConsoleDescriptorHeap* heap = slot.heap;
    u32 index = slot.index;
    u64 masked_addr = native_addr & NATIVE_CBV_ADDRESS_MASK;
    u64 masked_recs = native_records & 0xFFFFFFFFull;
    u64 native[2] = {masked_addr | (NATIVE_CBV_STRIDE_BITS << 48),
                     masked_recs | (NATIVE_CBV_FORMAT_BITS << 32)};
    if (!slot.visible_cpu.ptr) {
        memcpy(slot.console, native, sizeof(native));
        if (has_records(slot.type) && heap->records && *(const volatile u64*)&heap->records[index] != 0)
            set_record(heap, index, 0);
        return;
    }
    console_descriptor_write_bytes(heap, slot.console, native, sizeof(native));
    if (has_records(slot.type))
        set_record(heap, index, 0);
    u32 window_gen = gpu_window_generation();
    SRWLOCK* lock = heap_slot_lock(heap, index);
    AcquireSRWLockExclusive(lock);
    u8 console_snap[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
    u32 cbytes =
        heap->stride < CONSOLE_DESCRIPTOR_SIZE_RESOURCE ? heap->stride : CONSOLE_DESCRIPTOR_SIZE_RESOURCE;
    memcpy(console_snap, slot.console, cbytes);
    if (memcmp(console_snap, native, sizeof(native)) == 0) {
        ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[index] : nullptr;
        if (seen && seen_generation_matches(seen, window_gen) && seen->address == masked_addr &&
            seen->records == masked_recs) {
            if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE) {
                u64 t0, t1;
                memcpy(&t0, console_snap + 16, 8);
                memcpy(&t1, console_snap + 24, 8);
                if (seen->tail[0] != t0 || seen->tail[1] != t1) {
                    write_shadow_tail(heap, index, console_snap);
                    seen->tail[0] = t0;
                    seen->tail[1] = t1;
                }
            }
        } else if (cbv_addr != 0 && cbv_addr == masked_addr && cbv_size == masked_recs * 16) {
            // Clear prior 8-dword image descriptor dwords 4-7 before writing a 16-byte buffer UAV on AMD
            // RDNA 4.
            if ((!seen || !seen->generation || seen->records == SEEN_RECORD_IMAGE) && heap->shown &&
                index < heap->visible_count && *(const volatile u64*)&heap->shown[index] != 0)
                gpu_device()->CopyDescriptorsSimple(1, slot.visible_cpu, null_data_descriptor(slot.type),
                                                    slot.type);
            const u64 raw_reach = 4ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
            u64 clamped_bytes = cbv_size > raw_reach ? raw_reach : cbv_size;
            bool keep_pin = seen && cbv_addr && cbv_size && cbv_size / 4 <= 0xFFFFFFFFu &&
                            native_view_same_pt_span(seen, cbv_addr, clamped_bytes);
            GpuAddress w;
            bool w_escaped = false;
            bool used_window = false;
            bool new_is_pt = false;
            GpuPtFastKind fast = GPU_PT_FAST_UNKNOWN;
            if (cbv_size) {
                if (cbv_size <= raw_reach) {
                    fast = gpu_page_tables_classify_fast(cbv_addr, cbv_size, GPU_READ,
                                                         (seen && !keep_pin) ? 1 : 0, &w);
                } else if (gpu_page_tables_is_window(cbv_addr, cbv_size)) {
                    fast = GPU_PT_FAST_WINDOW;
                }
            }
            if (fast == GPU_PT_FAST_READY) {
                bool viewed = write_constant_buffer_view_translated(
                    cbv_addr, cbv_size, w, slot.visible_cpu, slot_read_view(slot.type, slot.visible_cpu));
                if (!viewed && seen && !keep_pin)
                    gpu_page_tables_view_unpin(cbv_addr, cbv_size);
                new_is_pt = viewed;
            } else {
                if (fast == GPU_PT_FAST_WINDOW && gpu_window_find(cbv_addr, &w, &w_escaped)) {
                    if (cbv_size <= w.available) {
                        write_constant_buffer_view_translated(cbv_addr, cbv_size, w, slot.visible_cpu,
                                                              slot_read_view(slot.type, slot.visible_cpu));
                        if (!w.permanent) {
                            if (w_escaped)
                                w.buffer->Release();
                            else
                                gpu_window_escape_buffer(w.buffer, cbv_addr, cbv_addr + w.available);
                        }
                        used_window = true;
                    } else if (!w.permanent && w.buffer) {
                        w.buffer->Release();
                    }
                }
                if (!used_window) {
                    write_constant_buffer_view(cbv_addr, cbv_size, slot.visible_cpu,
                                               slot_read_view(slot.type, slot.visible_cpu), seen && !keep_pin,
                                               &new_is_pt);
                }
            }
            push_shadow_cbv(heap, nullptr, index, console_snap);
            show_record(heap, index, 0);
            if (seen) {
                if (!new_is_pt || !keep_pin)
                    native_view_release_pt_pin(seen);
                seen->address = masked_addr;
                seen->records = masked_recs;
                if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE)
                    memcpy(seen->tail, console_snap + 16, 16);
                seen->generation = window_gen;
                seen->epoch = new_is_pt ? SEEN_EPOCH_PT_PINNED : 0;
            }
        } else {
            if (seen)
                seen->generation = 0;
            mirror_native_constant_buffer(heap, index, console_snap, masked_addr, masked_recs, window_gen);
        }
    }
    ReleaseSRWLockExclusive(lock);
}

void console_descriptor_write_native_buffer(const DescriptorSlot& slot, u64 q0, u64 q1,
                                            const GpuAddress* pretranslated, u32 pretranslated_gen,
                                            bool pretranslated_is_pt) {
    ConsoleDescriptorHeap* heap = slot.heap;
    u32 index = slot.index;
    u64 native[2] = {q0, q1};
    if (!slot.visible_cpu.ptr) {
        memcpy(slot.console, native, sizeof(native));
        if (has_records(slot.type) && heap->records && *(const volatile u64*)&heap->records[index] != 0)
            set_record(heap, index, 0);
        return;
    }
    console_descriptor_write_bytes(heap, slot.console, native, sizeof(native));
    if (has_records(slot.type))
        set_record(heap, index, 0);
    u32 window_gen = gpu_window_generation();
    u32 kind = native_buffer_kind(q0, q1);
    if (!kind)
        return;
    bool is_uav = kind == NATIVE_BUF_KIND_UAV;
    if (is_uav)
        gpu_page_tables_tracked_writes(true);
    SRWLOCK* lock = heap_slot_lock(heap, index);
    AcquireSRWLockExclusive(lock);
    u8 console_snap[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
    u32 cbytes =
        heap->stride < CONSOLE_DESCRIPTOR_SIZE_RESOURCE ? heap->stride : CONSOLE_DESCRIPTOR_SIZE_RESOURCE;
    memcpy(console_snap, slot.console, cbytes);
    if (memcmp(console_snap, native, sizeof(native)) == 0) {
        ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[index] : nullptr;
        u64 t0 = 0, t1 = 0;
        if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE) {
            memcpy(&t0, console_snap + 16, 8);
            memcpy(&t1, console_snap + 24, 8);
        }
        if (seen && seen_generation_matches(seen, window_gen) && seen->address == q0 && seen->records == q1) {
            if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE &&
                (seen->tail[0] != t0 || seen->tail[1] != t1)) {
                write_shadow_tail(heap, index, console_snap);
                seen->tail[0] = t0;
                seen->tail[1] = t1;
            }
        } else if (pretranslated && window_gen == pretranslated_gen) {
            u64 base = q0 & NATIVE_CBV_ADDRESS_MASK;
            u32 stride = (u32)(q0 >> 48) & 0x3FFFu;
            u32 records = (u32)q1;
            u64 bytes = stride ? (u64)records * stride : (u64)records;
            const u64 raw_reach = 4ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
            u64 translate_bytes = bytes > raw_reach ? raw_reach : bytes;
            bool keep_pin = false;
            bool acquired_pin = false;
            bool fallback_mirror = false;
            if (seen && pretranslated_is_pt && base && translate_bytes) {
                if (native_view_same_pt_span(seen, base, translate_bytes)) {
                    keep_pin = true;
                } else {
                    GpuAccess access = is_uav ? GPU_WRITE : GPU_READ;
                    if (gpu_page_tables_try_pin(base, translate_bytes, access))
                        acquired_pin = true;
                    else
                        fallback_mirror = true;
                }
            }
            if (fallback_mirror) {
                mirror_native_buffer(heap, index, console_snap, q0, q1, kind, window_gen, nullptr, nullptr,
                                     nullptr, nullptr, nullptr, nullptr, is_uav);
            } else {
                if ((!seen || !seen->generation || seen->records == SEEN_RECORD_IMAGE) && heap->shown &&
                    index < heap->visible_count && *(const volatile u64*)&heap->shown[index] != 0)
                    gpu_device()->CopyDescriptorsSimple(1, slot.visible_cpu, null_data_descriptor(slot.type),
                                                        slot.type);
                bool viewed = write_raw_buffer_view_translated(base, bytes, *pretranslated, slot.visible_cpu,
                                                               slot_read_view(slot.type, slot.visible_cpu));
                push_shadow_native_buf(heap, nullptr, index, console_snap, kind, !viewed && records != 0);
                show_record(heap, index, 0);
                if (seen) {
                    if (viewed && (keep_pin || acquired_pin)) {
                        if (acquired_pin)
                            native_view_release_pt_pin(seen);
                        seen->address = q0;
                        seen->records = q1;
                        seen->tail[0] = t0;
                        seen->tail[1] = t1;
                        seen->generation = window_gen;
                        seen->epoch = SEEN_EPOCH_PT_PINNED;
                    } else {
                        if (acquired_pin)
                            gpu_page_tables_view_unpin(base, translate_bytes);
                        native_view_release_pt_pin(seen);
                        seen->address = q0;
                        seen->records = q1;
                        seen->tail[0] = t0;
                        seen->tail[1] = t1;
                        seen->generation = window_gen;
                        seen->epoch = 0;
                    }
                }
            }
        } else {
            mirror_native_buffer(heap, index, console_snap, q0, q1, kind, window_gen, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, nullptr, is_uav);
        }
    }
    ReleaseSRWLockExclusive(lock);
    if (is_uav)
        gpu_page_tables_tracked_writes(false);
}

// Mirrors console slot `i` (its bytes copied to `console`) into shader-visible slot `d`.
static bool mirror_slot(ConsoleDescriptorHeap* heap, u32 i, u32 d, const u8* console, u32 window_gen,
                        DescriptorCopyBatch* batch, PendingShowBatch* psb = nullptr,
                        ShowRecordBatch* sb = nullptr, WindowCache* wc = nullptr,
                        DescPtPinBatch* pb = nullptr, ShadowWriteBatch* swb = nullptr,
                        bool tracked_writes = false) {
    u32 type_word, buf_kind = 0;
    u64 names, address, records, q0, q1;
    if (native_constant_buffer(heap, console, &address, &records))
        return mirror_native_constant_buffer(heap, d, console, address, records, window_gen, batch, psb, sb,
                                             wc, pb, swb);
    if (native_buffer_view(heap, console, &q0, &q1, &buf_kind))
        return mirror_native_buffer(heap, d, console, q0, q1, buf_kind, window_gen, batch, psb, sb, wc, pb,
                                    swb, tracked_writes);
    if (slot_marker(heap, console, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD))
        return mirror_record_view(heap, i, d, console, type_word, names, batch, psb, sb, false, pb, swb);
    return mirror_data_slot(heap, i, d, console, batch, psb, sb, pb, swb);
}

void console_descriptor_publish(const DescriptorSlot& slot, u32 count) {
    ConsoleDescriptorHeap* heap = slot.heap;
    if (!heap || !heap->visible || !count || slot.index >= heap->identity_count)
        return;
    if (count > heap->identity_count - slot.index)
        count = heap->identity_count - slot.index;
    u32 window_gen = gpu_window_generation();
    u32 bytes =
        heap->stride < CONSOLE_DESCRIPTOR_SIZE_RESOURCE ? heap->stride : CONSOLE_DESCRIPTOR_SIZE_RESOURCE;
    if (count == 1) {
        SRWLOCK* lock = heap_slot_lock(heap, slot.index);
        AcquireSRWLockExclusive(lock);
        u8 console_snap[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
        memcpy(console_snap, slot.console, bytes);
        mirror_slot(heap, slot.index, slot.index, console_snap, window_gen, nullptr);
        ReleaseSRWLockExclusive(lock);
        return;
    }
    DescriptorCopyBatch batch;
    batch.count = 0;
    batch.uav_cache = nullptr;
    ShadowWriteBatch swb;
    swb.count = 0;
    WindowCache wc;
    wc.count = 0;
    wc.evict = 0;
    DescPtPinBatch pb;
    desc_pt_pin_init(&pb);
    // Published slots keep their index in the shader-visible heap (see console_descriptor_slots).
    u32 pos = 0;
    while (pos < count) {
        u32 first = slot.index + pos;
        u32 stripe_end = (first & ~(HEAP_SLOT_LOCK_GRANULARITY - 1)) + HEAP_SLOT_LOCK_GRANULARITY;
        u32 chunk_n = stripe_end - first;
        if (chunk_n > count - pos)
            chunk_n = count - pos;
        SRWLOCK* lock = heap_slot_lock(heap, first);
        AcquireSRWLockExclusive(lock);
        for (u32 i = 0; i < chunk_n; i++) {
            u32 index = first + i;
            u8 console_snap[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
            memcpy(console_snap, heap->memory + (u64)index * heap->stride, bytes);
            mirror_slot(heap, index, index, console_snap, window_gen, &batch, nullptr, nullptr, &wc, &pb,
                        &swb);
        }
        flush_copy_batch(&batch, slot.type);
        flush_shadow_batch(heap, &swb);
        ReleaseSRWLockExclusive(lock);
        pos += chunk_n;
    }
    window_cache_reset(&wc);
    desc_pt_pin_batch_flush(&pb);
}

void console_descriptor_copy_single(const DescriptorSlot& dest, const DescriptorSlot& src) {
    ConsoleDescriptorHeap* heap = dest.heap;
    u32 stride = heap->stride;
    u32 bytes = stride < CONSOLE_DESCRIPTOR_SIZE_RESOURCE ? stride : CONSOLE_DESCRIPTOR_SIZE_RESOURCE;
    u8 snap[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
    memcpy(snap, src.console, bytes);

    if (!(heap == src.heap && dest.index == src.index)) {
        if (!heap->written || !heap->writable_pages || dest.index >= heap->identity_count)
            memcpy(dest.console, snap, bytes);
        else
            console_descriptor_write_bytes(heap, dest.console, snap, bytes);
    }

    u32 type_word = 0;
    u64 names = 0;
    bool is_record = slot_marker(heap, snap, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD);
    RecordTable* rec_t = nullptr;
    u64 rec_raw_id = 0;
    const ViewRecord* copied_rec = nullptr;
    if (is_record) {
        u64 prev = heap->records ? *(const volatile u64*)&heap->records[dest.index] : 0;
        rec_t = record_table_for_id(dest.type, names, &rec_raw_id);
        if (prev == names && names != 0)
            copied_rec = view_records_use(&rec_t->records, rec_raw_id);
        if (copied_rec) {
            touch_copied_record(dest, dest.index, copied_rec);
        } else {
            u64 id = view_records_add_ref(&rec_t->records, rec_raw_id) ? names : 0;
            if (id && heap->visible && heap->visible_count > dest.index)
                copied_rec = view_record_at(&rec_t->records, view_record_index(rec_raw_id));
            touch_copied_record(dest, dest.index, copied_rec);
            set_record(heap, dest.index, id);
        }
    } else if (heap->records && *(const volatile u64*)&heap->records[dest.index] != 0) {
        set_record(heap, dest.index, 0);
    }

    if (!heap->visible || dest.index >= heap->identity_count)
        return;

    u32 index = dest.index;
    SRWLOCK* lock = heap_slot_lock(heap, index);
    if (is_record) {
        AcquireSRWLockExclusive(lock);
        u8 live_snap[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
        memcpy(live_snap, dest.console, bytes);
        if (memcmp(live_snap, snap, bytes) == 0) {
            ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[index] : nullptr;
            if (copied_rec && seen && seen->generation && seen->address == names &&
                seen_is_record(seen->records) && heap->shown && index < heap->visible_count &&
                *(const volatile u64*)&heap->shown[index] == names) {
                seen->epoch = *(const volatile u32*)&rec_t->records.epoch;
                if (heap->shadow_cpu && !(type_word & DESCRIPTOR_MARKER_IMAGE)) {
                    u64 t0, t1;
                    memcpy(&t0, snap + 16, 8);
                    memcpy(&t1, snap + 24, 8);
                    if (seen->tail[0] != t0 || seen->tail[1] != t1) {
                        write_shadow_tail(heap, index, snap);
                        seen->tail[0] = t0;
                        seen->tail[1] = t1;
                    }
                }
                ReleaseSRWLockExclusive(lock);
                return;
            }
            mirror_record_view(heap, index, index, snap, type_word, names, nullptr);
        } else {
            u32 window_gen = gpu_window_generation();
            mirror_slot(heap, index, index, live_snap, window_gen, nullptr);
        }
        ReleaseSRWLockExclusive(lock);
        return;
    }

    u32 window_gen = gpu_window_generation();
    AcquireSRWLockExclusive(lock);
    u8 live_snap[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
    memcpy(live_snap, dest.console, bytes);
    mirror_slot(heap, index, index, live_snap, window_gen, nullptr);
    ReleaseSRWLockExclusive(lock);
}

bool console_descriptor_target(const ConsoleDescriptorHeap* heap, u32 slot, u64* address, char* kind) {
    if (heap->desktop_type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || slot >= heap->desc.NumDescriptors)
        return false;
    u8 console[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
    memcpy(console, heap->memory + (u64)slot * heap->stride, sizeof(console));
    u32 type_word, buf_kind = 0;
    u64 names, records, q0, q1;
    if (native_constant_buffer(heap, console, address, &records)) {
        *kind = 'c';
        return true;
    }
    if (native_buffer_view(heap, console, &q0, &q1, &buf_kind)) {
        u64 base = q0 & NATIVE_CBV_ADDRESS_MASK;
        if (!base || (u32)q1 == 0)
            return false;
        *address = base;
        *kind = buf_kind == NATIVE_BUF_KIND_UAV ? 'w' : 'b';
        return true;
    }
    if (!slot_marker(heap, console, &type_word, &names) || !(type_word & DESCRIPTOR_MARKER_RECORD))
        return false;
    u64 raw_id;
    RecordTable* t = record_table_for_id(heap->desktop_type, names, &raw_id);
    const ViewRecord* r = view_records_use(&t->records, raw_id);
    if (!r || !r->key.resource)
        return false;
    bool unordered = ((type_word >> 8) & 0xFF) == SHADOW_VIEW_UAV;
    if (type_word & DESCRIPTOR_MARKER_IMAGE) {
        const ConsoleResource* texture = (const ConsoleResource*)r->key.keeper;
        if (!texture)
            return false;
        *address = texture->gpu_address;
        *kind = unordered ? 'u' : 't';
        return true;
    }
    // Buffer views keep their range's start in the shadow descriptor's first dwords.
    *address = (u64)r->key.bits[0] | (u64)(r->key.bits[1] & 0xFFFFu) << 32;
    *kind = unordered ? 'w' : 'b';
    return true;
}

static void mirror_range(ConsoleDescriptorHeap* heap, u32 first, u32 count, u32 desktop_first,
                         DescriptorCopyBatch* copy_batch, PendingShowBatch* psb, ShowRecordBatch* sb,
                         WindowCache* wc, DescPtPinBatch* pb, ShadowWriteBatch* swb) {
    if (!heap->visible || first >= heap->desc.NumDescriptors || desktop_first >= heap->visible_count)
        return;
    if (count > heap->desc.NumDescriptors - first)
        count = heap->desc.NumDescriptors - first;
    if (count > heap->visible_count - desktop_first)
        count = heap->visible_count - desktop_first;
    // Mirrored from a copy of each slot, compared with the slot after its view is written: shader-visible
    // slots are shared, tables may reach slots other title threads are filling meanwhile (past what the
    // table's own ranges cover), and another thread may mirror the slot's new bytes before this one writes
    // the view of its older ones. A slot that changed is mirrored again, so the last view written is of
    // bytes the slot held after the other thread's. One still being written keeps changing: a few rounds,
    // then the next mirror of it catches up.
    u32 bytes = heap->stride < CONSOLE_DESCRIPTOR_SIZE_RESOURCE ? heap->stride
                                                                 : CONSOLE_DESCRIPTOR_SIZE_RESOURCE;
    u32 window_gen = gpu_window_generation();
    const u32 fast_rec_epoch = heap->desktop_type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                                   ? (u32) * (const volatile long*)&g_resource_epoch_max
                                   : (heap->desktop_type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
                                          ? *(const volatile u32*)&g_sampler_records.records.epoch
                                          : 0u);
    const bool fast_res = heap->stride == CONSOLE_DESCRIPTOR_SIZE_RESOURCE && heap->native != nullptr &&
                          heap->shadow_cpu != nullptr;
    DescriptorCopyBatch local_batch;
    if (!copy_batch) {
        local_batch.count = 0;
        local_batch.uav_cache = nullptr;
    }
    DescriptorCopyBatch* use_batch = copy_batch ? copy_batch : &local_batch;
    ShadowWriteBatch local_swb;
    if (!swb)
        local_swb.count = 0;
    ShadowWriteBatch* use_swb = swb ? swb : &local_swb;
    WindowCache local_wc;
    if (!wc) {
        local_wc.count = 0;
        local_wc.evict = 0;
    }
    WindowCache* use_wc = wc ? wc : &local_wc;
    DescPtPinBatch local_pb;
    if (!pb)
        desc_pt_pin_init(&local_pb);
    DescPtPinBatch* use_pb = pb ? pb : &local_pb;
    bool uav_tracked = false;
    for (u32 k = 0; k < count; k++) {
        u32 i = first + k, d = desktop_first + k;
        const u8* live = heap->memory + (u64)i * heap->stride;
        if (fast_res) {
            ConsoleDescriptorHeap::NativeView* seen = &heap->native[d];
#if defined(__AVX2__) || defined(_M_X64)
            if (k + 8 < count) {
                _mm_prefetch((const char*)(live + 256), _MM_HINT_T0);
                _mm_prefetch((const char*)(seen + 4), _MM_HINT_T0);
            }
#endif
            u64 q[4];
            memcpy(q, live, 32);
            // Fast unchanged-skip for validated native buffer views (the commonest unchanged slot class):
            // only mirror_native_buffer / write_native_buffer write non-zero high32 < SEEN_RECORD_IMAGE
            // with generation != 0, so an exact 32-byte match needs no classification or tag hashing.
            if (seen->address == q[0] && seen->records == q[1] && seen->tail[0] == q[2] &&
                seen->tail[1] == q[3] && seen->generation != 0 && seen->records < SEEN_RECORD_IMAGE &&
                (seen->records >> 32) != 0 && seen_generation_matches(seen, window_gen))
                continue;
            enum : u8 { FAST_ZERO, FAST_REC, FAST_CBV, FAST_BUF, FAST_DATA } kind;
            u32 tw = 0, buf_kind = 0;
            u64 fp = 0, cbv_addr = 0, cbv_recs = 0;
            if ((q[0] | q[1] | q[2] | q[3]) == 0) {
                if (seen->generation && seen->records == SEEN_DATA && seen->address == k_zero_slot_fp)
                    continue;
                kind = FAST_ZERO;
                fp = k_zero_slot_fp;
            } else if ((q[0] >> 48) == NATIVE_CBV_STRIDE_BITS && (q[1] >> 32) == NATIVE_CBV_FORMAT_BITS) {
                cbv_addr = q[0] & NATIVE_CBV_ADDRESS_MASK;
                cbv_recs = (u32)q[1];
                if (seen_generation_matches(seen, window_gen) && seen->address == cbv_addr &&
                    seen->records == cbv_recs && seen->tail[0] == q[2] && seen->tail[1] == q[3])
                    continue;
                kind = FAST_CBV;
            } else if ((u32)q[0] == DESCRIPTOR_MARKER_MAGIC &&
                       ((tw = (u32)(q[0] >> 32)) & 0xFF) == (u32)heap->desktop_type &&
                       (tw & DESCRIPTOR_MARKER_RECORD)) {
                if (seen->generation && seen_is_record(seen->records) && seen->address == q[1]) {
                    if (fast_rec_epoch != 0 && seen->epoch != 0 &&
                        (u32)(fast_rec_epoch - seen->epoch) < VIEW_RECORD_SKIP_EPOCHS - 1u &&
                        ((tw & DESCRIPTOR_MARKER_IMAGE) || (seen->tail[0] == q[2] && seen->tail[1] == q[3])))
                        continue;
                }
                kind = FAST_REC;
            } else if (((u32)(q[1] >> 32) & NATIVE_BUF_TAG_PREFIX) == NATIVE_BUF_TAG_PREFIX) {
                // Validated native buffer entries always store the full (q0, q1) with records <
                // SEEN_RECORD_IMAGE (CBVs have high 32 bits == 0), so an exact seen match skips
                // native_buffer_kind() hashing.
                if (seen_generation_matches(seen, window_gen) && seen->address == q[0] &&
                    seen->records == q[1] && seen->records < SEEN_RECORD_IMAGE && seen->tail[0] == q[2] &&
                    seen->tail[1] == q[3])
                    continue;
                buf_kind = native_buffer_kind(q[0], q[1]);
                if (buf_kind != 0) {
                    kind = FAST_BUF;
                } else {
                    fp = slot_fingerprint_q(q);
                    if (seen->generation && seen->records == SEEN_DATA && seen->address == fp)
                        continue;
                    kind = FAST_DATA;
                }
            } else {
                fp = slot_fingerprint_q(q);
                if (seen->generation && seen->records == SEEN_DATA && seen->address == fp)
                    continue;
                kind = FAST_DATA;
            }
            bool did_write;
            if (kind == FAST_CBV) {
                did_write =
                    mirror_native_constant_buffer(heap, d, (const u8*)q, cbv_addr, cbv_recs, window_gen,
                                                  use_batch, psb, sb, use_wc, use_pb, use_swb);
            } else if (kind == FAST_BUF) {
                if (buf_kind == NATIVE_BUF_KIND_UAV && !uav_tracked) {
                    gpu_page_tables_tracked_writes(true);
                    uav_tracked = true;
                }
                did_write = mirror_native_buffer(heap, d, (const u8*)q, q[0], q[1], buf_kind, window_gen,
                                                 use_batch, psb, sb, use_wc, use_pb, use_swb, uav_tracked);
            } else if (kind == FAST_REC) {
                did_write = mirror_record_view(heap, i, d, (const u8*)q, tw, q[1], use_batch, psb, sb, false,
                                               use_pb, use_swb);
            } else {
                did_write =
                    mirror_data_slot_fp(heap, i, d, (const u8*)q, fp, use_batch, psb, sb, use_pb, use_swb);
            }
            if (!did_write || memcmp(q, live, 32) == 0)
                continue;
            flush_copy_batch(use_batch, heap->desktop_type);
            flush_shadow_batch(heap, use_swb);
            flush_pending_show(heap, psb, sb);
            for (u32 round = 1; round < 4; round++) {
                u8 console[CONSOLE_DESCRIPTOR_SIZE_RESOURCE];
                memcpy(console, live, 32);
                bool w = mirror_slot(heap, i, d, console, window_gen, use_batch, psb, sb, use_wc, use_pb,
                                     use_swb, uav_tracked);
                if (!w || memcmp(console, live, 32) == 0)
                    break;
                flush_copy_batch(use_batch, heap->desktop_type);
                flush_shadow_batch(heap, use_swb);
                flush_pending_show(heap, psb, sb);
            }
            continue;
        }
        for (u32 round = 0; round < 4; round++) {
            u8 console[CONSOLE_DESCRIPTOR_SIZE_RESOURCE];
            if (bytes < CONSOLE_DESCRIPTOR_SIZE_RESOURCE)
                memset(console + bytes, 0, CONSOLE_DESCRIPTOR_SIZE_RESOURCE - bytes);
            memcpy(console, live, bytes);
            bool did_write = mirror_slot(heap, i, d, console, window_gen, use_batch, psb, sb, use_wc, use_pb,
                                         use_swb, uav_tracked);
            if (!did_write || memcmp(console, live, bytes) == 0)
                break;
            flush_copy_batch(use_batch, heap->desktop_type);
            flush_shadow_batch(heap, use_swb);
            flush_pending_show(heap, psb, sb);
        }
    }
    if (uav_tracked)
        gpu_page_tables_tracked_writes(false);
    if (!copy_batch)
        flush_copy_batch(&local_batch, heap->desktop_type);
    if (!swb)
        flush_shadow_batch(heap, &local_swb);
    if (!wc)
        window_cache_reset(&local_wc);
    if (!pb)
        desc_pt_pin_batch_flush(&local_pb);
}

static void mirror_range_locked(ConsoleDescriptorHeap* heap, u32 first, u32 count, u32 desktop_first,
                                DescriptorCopyBatch* copy_batch, PendingShowBatch* psb, ShowRecordBatch* sb,
                                WindowCache* wc, DescPtPinBatch* pb, ShadowWriteBatch* swb) {
    if (!heap->visible || first >= heap->desc.NumDescriptors || desktop_first >= heap->visible_count)
        return;
    if (count > heap->desc.NumDescriptors - first)
        count = heap->desc.NumDescriptors - first;
    if (count > heap->visible_count - desktop_first)
        count = heap->visible_count - desktop_first;
    u32 pos = 0;
    while (pos < count) {
        u32 d0 = desktop_first + pos;
        u32 stripe_end = (d0 & ~(HEAP_SLOT_LOCK_GRANULARITY - 1)) + HEAP_SLOT_LOCK_GRANULARITY;
        u32 sub_n = stripe_end - d0;
        if (sub_n > count - pos)
            sub_n = count - pos;
        SRWLOCK* lock = heap_slot_lock(heap, d0);
        AcquireSRWLockExclusive(lock);
        mirror_range(heap, first + pos, sub_n, d0, copy_batch, psb, sb, wc, pb, swb);
        flush_copy_batch(copy_batch, heap->desktop_type);
        flush_shadow_batch(heap, swb);
        if (psb)
            flush_pending_show(heap, psb, sb);
        ReleaseSRWLockExclusive(lock);
        pos += sub_n;
    }
}

void console_descriptor_mirror(ConsoleDescriptorHeap* heap, u32 first, u32 count, u32 desktop_first) {
    DescriptorCopyBatch copy_batch;
    copy_batch.count = 0;
    copy_batch.uav_cache = nullptr;
    ShadowWriteBatch swb;
    swb.count = 0;
    WindowCache wc;
    wc.count = 0;
    wc.evict = 0;
    DescPtPinBatch pb;
    desc_pt_pin_init(&pb);
    if (count >= 16) {
        PendingShowBatch psb;
        psb.count = 0;
        psb.agg_zeroed = false;
        ShowRecordBatch sb;
        sb.active = 0;
        sb.used_count = 0;
        sb.id_zeroed = false;
        mirror_range_locked(heap, first, count, desktop_first, &copy_batch, &psb, &sb, &wc, &pb, &swb);
        flush_show_batch(&sb, heap->desktop_type);
        window_cache_reset(&wc);
        desc_pt_pin_batch_flush(&pb);
    } else {
        mirror_range_locked(heap, first, count, desktop_first, &copy_batch, nullptr, nullptr, &wc, &pb, &swb);
        window_cache_reset(&wc);
        desc_pt_pin_batch_flush(&pb);
    }
}

struct MirrorWork {
    u32 first;
    u32 count;
    u32 desktop_first;
    u32 mark_stripe;
    u8 stripe;
};

static inline bool mirror_work_less(const MirrorWork& x, const MirrorWork& y) {
    if (x.stripe != y.stripe)
        return x.stripe < y.stripe;
    if (x.desktop_first != y.desktop_first)
        return x.desktop_first < y.desktop_first;
    return x.first < y.first;
}

static inline bool mirror_work_less_in_stripe(const MirrorWork& x, const MirrorWork& y) {
    if (x.desktop_first != y.desktop_first)
        return x.desktop_first < y.desktop_first;
    return x.first < y.first;
}

static void sort_mirror_work_in_stripe(MirrorWork* a, u32 n) {
    if (n <= 32) {
        for (u32 i = 1; i < n; i++) {
            MirrorWork key = a[i];
            u32 j = i;
            while (j > 0 && mirror_work_less_in_stripe(key, a[j - 1])) {
                a[j] = a[j - 1];
                j--;
            }
            a[j] = key;
        }
        return;
    }
    static const u32 k_gaps[] = {701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u};
    for (u32 gi = 0; gi < ARRAY_COUNT(k_gaps); gi++) {
        u32 gap = k_gaps[gi];
        if (gap >= n)
            continue;
        for (u32 i = gap; i < n; i++) {
            MirrorWork key = a[i];
            u32 j = i;
            while (j >= gap && mirror_work_less_in_stripe(key, a[j - gap])) {
                a[j] = a[j - gap];
                j -= gap;
            }
            a[j] = key;
        }
    }
}

static void sort_mirror_work(MirrorWork* work, u32 n) {
    if (n <= 32) {
        for (u32 i = 1; i < n; i++) {
            MirrorWork key = work[i];
            u32 j = i;
            while (j > 0 && mirror_work_less(key, work[j - 1])) {
                work[j] = work[j - 1];
                j--;
            }
            work[j] = key;
        }
        return;
    }
    u32 counts[HEAP_SLOT_LOCK_STRIPES] = {};
    u32 min_s = HEAP_SLOT_LOCK_STRIPES;
    u32 max_s = 0;
    for (u32 i = 0; i < n; i++) {
        u32 s = work[i].stripe;
        counts[s]++;
        if (s < min_s)
            min_s = s;
        if (s > max_s)
            max_s = s;
    }
    if (min_s == max_s) {
        sort_mirror_work_in_stripe(work, n);
        return;
    }
    MirrorWork stack_tmp[1024];
    MirrorWork* tmp =
        n <= ARRAY_COUNT(stack_tmp) ? stack_tmp : (MirrorWork*)malloc((usize)n * sizeof(MirrorWork));
    if (!tmp) {
        // OOM fallback: in-place shell sort without allocating temporary storage.
        static const u32 k_gaps[] = {701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u};
        for (u32 gi = 0; gi < ARRAY_COUNT(k_gaps); gi++) {
            u32 gap = k_gaps[gi];
            if (gap >= n)
                continue;
            for (u32 i = gap; i < n; i++) {
                MirrorWork key = work[i];
                u32 j = i;
                while (j >= gap && mirror_work_less(key, work[j - gap])) {
                    work[j] = work[j - gap];
                    j -= gap;
                }
                work[j] = key;
            }
        }
        return;
    }
    u32 offsets[HEAP_SLOT_LOCK_STRIPES];
    u32 sum = 0;
    for (u32 s = min_s; s <= max_s; s++) {
        offsets[s] = sum;
        sum += counts[s];
    }
    for (u32 i = 0; i < n; i++) {
        u32 s = work[i].stripe;
        tmp[offsets[s]++] = work[i];
    }
    u32 pos = 0;
    for (u32 s = min_s; s <= max_s; s++) {
        u32 c = counts[s];
        if (!c)
            continue;
        if (c > 1)
            sort_mirror_work_in_stripe(tmp + pos, c);
        pos += c;
    }
    memcpy(work, tmp, (usize)n * sizeof(MirrorWork));
    if (tmp != stack_tmp)
        free(tmp);
}

static void mirror_heap_tables(ConsoleDescriptorHeap* heap, const ListRecording::TableUse* tables,
                               u32 count, bool relocated_only = false) {
    if (!heap->visible || !heap->visible_count)
        return;
    u32 window_gen = gpu_window_generation();
    bool can_skip_id = !relocated_only && heap->written != nullptr && heap->stripe_gen != nullptr &&
                       heap->stripe_count > 0 && heap->identity_count > 0 && heap->stride > 0;

    MirrorWork stack_work[1024];
    MirrorWork* work = stack_work;
    u32 work_cap = ARRAY_COUNT(stack_work);
    u32 work_count = 0;
    u64 total_slots = 0;
    bool sorted = true;

    auto push_work = [&](u32 first, u32 cnt, u32 desktop_first, u32 mark_stripe) {
        if (!cnt)
            return;
        if (work_count == work_cap) {
            u32 new_cap = work_cap * 2;
            MirrorWork* grown = work == stack_work
                                    ? (MirrorWork*)malloc((usize)new_cap * sizeof(MirrorWork))
                                    : (MirrorWork*)realloc(work, (usize)new_cap * sizeof(MirrorWork));
            if (!grown) {
                if (work != stack_work)
                    free(work);
                FATAL("out of memory batching descriptor table mirrors");
            }
            if (work == stack_work)
                memcpy(grown, stack_work, (usize)work_count * sizeof(MirrorWork));
            work = grown;
            work_cap = new_cap;
        }
        u8 stripe = (u8)heap_slot_lock_stripe(heap, desktop_first);
        MirrorWork nw = {first, cnt, desktop_first, mark_stripe, stripe};
        if (sorted && work_count > 0 && mirror_work_less(nw, work[work_count - 1]))
            sorted = false;
        work[work_count++] = nw;
        total_slots += cnt;
    };

    for (u32 t = 0; t < count; t++) {
        const ListRecording::TableUse& use = tables[t];
        if (use.heap != heap)
            continue;
        if (relocated_only && use.desktop_first == use.first)
            continue;
        if (use.first >= heap->desc.NumDescriptors || use.desktop_first >= heap->visible_count)
            continue;
        u32 cnt = use.count;
        if (cnt > heap->desc.NumDescriptors - use.first)
            cnt = heap->desc.NumDescriptors - use.first;
        if (cnt > heap->visible_count - use.desktop_first)
            cnt = heap->visible_count - use.desktop_first;
        if (!cnt)
            continue;
        if (can_skip_id && use.desktop_first == use.first && use.first + cnt <= heap->identity_count) {
            u32 s0 = use.first >> HEAP_SLOT_LOCK_SHIFT;
            u32 s1 = (use.first + cnt - 1) >> HEAP_SLOT_LOCK_SHIFT;
            for (u32 s = s0; s <= s1 && s < heap->stripe_count; s++) {
                u32 c = watch_chunk_for_stripe(heap, s);
                s64 bit = (s64)(1ull << (c % 64));
                bool dirty = c < heap->watch_chunks && (heap->written[c / 64] & bit) != 0;
                if (!dirty && *(const volatile u32*)&heap->stripe_gen[s] == window_gen)
                    continue;
                u32 sfirst = s << HEAP_SLOT_LOCK_SHIFT;
                if (!dirty) {
                    u32 sn = HEAP_SLOT_LOCK_GRANULARITY;
                    if (sn > heap->identity_count - sfirst)
                        sn = heap->identity_count - sfirst;
                    push_work(sfirst, sn, sfirst, s);
                } else {
                    u32 lo = use.first > sfirst ? use.first : sfirst;
                    u32 send = sfirst + HEAP_SLOT_LOCK_GRANULARITY;
                    u32 uend = use.first + cnt;
                    u32 hi = uend < send ? uend : send;
                    if (hi > lo)
                        push_work(lo, hi - lo, lo, ~0u);
                }
            }
            continue;
        }
        u32 pos = 0;
        while (pos < cnt) {
            u32 d0 = use.desktop_first + pos;
            u32 stripe_end = (d0 & ~(HEAP_SLOT_LOCK_GRANULARITY - 1)) + HEAP_SLOT_LOCK_GRANULARITY;
            u32 sub_n = stripe_end - d0;
            if (sub_n > cnt - pos)
                sub_n = cnt - pos;
            push_work(use.first + pos, sub_n, d0, ~0u);
            pos += sub_n;
        }
    }

    if (!work_count) {
        if (work != stack_work)
            free(work);
        return;
    }

    if (!sorted && work_count > 1)
        sort_mirror_work(work, work_count);

    bool use_psb = work_count > 1 || total_slots >= 16;
    DescSyncScratch* pooled = mirror_scratch_acquire();
    DescSyncScratch* temp_fallback = nullptr;
    DescSyncScratch* sc = pooled;
    if (!sc) {
        temp_fallback = (DescSyncScratch*)calloc(1, sizeof(DescSyncScratch));
        if (!temp_fallback)
            FATAL("out of memory tracking descriptor mirror scratch");
        desc_sync_scratch_init(temp_fallback);
        temp_fallback->copy_batch.uav_cache = nullptr;
        sc = temp_fallback;
    }
    DescriptorCopyBatch& copy_batch = sc->copy_batch;
    if (!relocated_only)
        copy_batch.uav_cache = nullptr; // ExecuteCommandLists re-check skips ~99.97% of slots
    ShadowWriteBatch& swb = sc->swb;
    PendingShowBatch& psb = sc->psb;
    ShowRecordBatch& sb = sc->sb;
    WindowCache& wc = sc->wc;
    DescPtPinBatch& pb = sc->pb;
    SRWLOCK* held_lock = nullptr;
    u32 stripe_end = 0;

    for (u32 i = 0; i < work_count; i++) {
        const MirrorWork& w = work[i];
        if (w.mark_stripe != ~0u) {
            u32 c = watch_chunk_for_stripe(heap, w.mark_stripe);
            s64 bit = (s64)(1ull << (c % 64));
            if (c < heap->watch_chunks && (heap->written[c / 64] & bit) == 0 &&
                *(const volatile u32*)&heap->stripe_gen[w.mark_stripe] == window_gen)
                continue;
        }
        SRWLOCK* lock = heap_slot_lock(heap, w.desktop_first);
        if (lock != held_lock) {
            if (held_lock) {
                flush_copy_batch(&copy_batch, heap->desktop_type);
                flush_shadow_batch(heap, &swb);
                if (use_psb)
                    flush_pending_show(heap, &psb, &sb);
                ReleaseSRWLockExclusive(held_lock);
            }
            AcquireSRWLockExclusive(lock);
            held_lock = lock;
            stripe_end = 0;
        } else if ((copy_batch.count || swb.count || (use_psb && psb.count)) &&
                   w.desktop_first < stripe_end) {
            // Overlapping tables in the same stripe must flush pending copies, shadow writes, and shown-slot
            // updates first; otherwise prepare_shown_slot() reads stale heap->shown[d] (or a deferred copy
            // overwrites an immediate CBV write) and can leave a desktop descriptor unreferenced after its
            // view record dies.
            flush_copy_batch(&copy_batch, heap->desktop_type);
            flush_shadow_batch(heap, &swb);
            if (use_psb)
                flush_pending_show(heap, &psb, &sb);
            stripe_end = 0;
        }
        u32 wg = w.mark_stripe != ~0u ? gpu_window_generation() : 0;
        mirror_range(heap, w.first, w.count, w.desktop_first, &copy_batch, use_psb ? &psb : nullptr,
                     use_psb ? &sb : nullptr, &wc, &pb, &swb);
        if (w.mark_stripe != ~0u) {
            flush_copy_batch(&copy_batch, heap->desktop_type);
            flush_shadow_batch(heap, &swb);
            if (use_psb)
                flush_pending_show(heap, &psb, &sb);
            mark_stripe_synced(heap, w.mark_stripe, wg);
            stripe_end = 0;
        } else {
            u32 wend = w.desktop_first + w.count;
            if (wend > stripe_end)
                stripe_end = wend;
        }
    }

    if (held_lock) {
        flush_copy_batch(&copy_batch, heap->desktop_type);
        flush_shadow_batch(heap, &swb);
        if (use_psb)
            flush_pending_show(heap, &psb, &sb);
        ReleaseSRWLockExclusive(held_lock);
    }
    if (use_psb)
        flush_show_batch(&sb, heap->desktop_type);
    window_cache_reset(&wc);
    desc_pt_pin_batch_flush(&pb);
    if (pooled)
        mirror_scratch_release(pooled);
    else if (temp_fallback)
        free(temp_fallback);
    if (work != stack_work)
        free(work);
}

void console_descriptor_mirror_tables(const ListRecording::TableUse* tables, u32 count) {
    if (!count)
        return;
    if (count == 1) {
        if (tables[0].heap)
            mirror_heap_tables(tables[0].heap, tables, 1);
        return;
    }
    ConsoleDescriptorHeap* heaps[4];
    u32 heap_count = 0;
    bool overflow = false;
    for (u32 t = 0; t < count; t++) {
        ConsoleDescriptorHeap* h = tables[t].heap;
        if (!h)
            continue;
        bool seen = false;
        for (u32 i = 0; i < heap_count; i++) {
            if (heaps[i] == h) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            if (heap_count < ARRAY_COUNT(heaps))
                heaps[heap_count++] = h;
            else
                overflow = true;
        }
    }
    for (u32 hi = 0; hi < heap_count; hi++)
        mirror_heap_tables(heaps[hi], tables, count);
    if (overflow) {
        for (u32 t = 0; t < count; t++) {
            const ListRecording::TableUse& use = tables[t];
            if (!use.heap)
                continue;
            bool done = false;
            for (u32 hi = 0; hi < heap_count; hi++) {
                if (heaps[hi] == use.heap) {
                    done = true;
                    break;
                }
            }
            if (!done)
                console_descriptor_mirror(use.heap, use.first, use.count, use.desktop_first);
        }
    }
}

void console_descriptor_mirror_relocated_tables(const ListRecording::TableUse* tables, u32 count) {
    if (!count)
        return;
    ConsoleDescriptorHeap* heaps[4];
    u32 heap_count = 0;
    bool overflow = false;
    for (u32 t = 0; t < count; t++) {
        const ListRecording::TableUse& use = tables[t];
        if (!use.heap || use.desktop_first == use.first)
            continue;
        bool seen = false;
        for (u32 i = 0; i < heap_count; i++) {
            if (heaps[i] == use.heap) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            if (heap_count < ARRAY_COUNT(heaps))
                heaps[heap_count++] = use.heap;
            else
                overflow = true;
        }
    }
    for (u32 hi = 0; hi < heap_count; hi++)
        mirror_heap_tables(heaps[hi], tables, count, true);
    if (overflow) {
        for (u32 t = 0; t < count; t++) {
            const ListRecording::TableUse& use = tables[t];
            if (!use.heap || use.desktop_first == use.first)
                continue;
            bool done = false;
            for (u32 hi = 0; hi < heap_count; hi++) {
                if (heaps[hi] == use.heap) {
                    done = true;
                    break;
                }
            }
            if (!done)
                console_descriptor_mirror(use.heap, use.first, use.count, use.desktop_first);
        }
    }
}

// --- relocation ring ---------------------------------------------------------------------------------
//
// A relocated table is copied into the ring when bound, and again each time its list is submitted (see
// command_queue.cpp), so its slots must stay its own while any GPU work of the recording may run. The
// recording's command allocator gives that lifetime: titles reset an allocator only once the GPU is done
// with everything recorded through it. So allocators own ring space in whole blocks until they are reset,
// and a block goes to another allocator only then: work in flight never sees its tables overwritten.

// Small blocks: an allocator owns ring space until it is reset, however long it sits unused before that.
#define RELOCATION_BLOCK 256 // slots

static bool relocation_block_owned(const ConsoleDescriptorHeap* heap, u32 block) {
    return (heap->relocation_owned[block / 64] >> (block % 64)) & 1;
}

static void relocation_blocks_mark(ConsoleDescriptorHeap* heap, u32 first, u32 count, bool owned) {
    for (u32 b = first; b < first + count; b++) {
        u64 bit = 1ull << (b % 64);
        if (owned)
            heap->relocation_owned[b / 64] |= bit;
        else
            heap->relocation_owned[b / 64] &= ~bit;
    }
}

// Takes `count` consecutive free blocks: the first. Searches go round the ring from where the last run
// ended, so blocks given back are taken again last. ~0u if there aren't.
static u32 relocation_take_blocks(ConsoleDescriptorHeap* heap, u32 count) {
    u32 n = heap->relocation_blocks;
    if (!count || count > n)
        return ~0u;
    u32 found = ~0u;
    AcquireSRWLockExclusive(&heap->relocation_lock);
    for (u32 i = 0; i < n && found == ~0u; i++) {
        u32 start = (heap->relocation_next + i) % n;
        if (start + count > n)
            continue;
        u32 k = 0;
        while (k < count && !relocation_block_owned(heap, start + k))
            k++;
        if (k == count)
            found = start;
        else
            i += k; // no run starting before the owned block reaches past it
    }
    u32 owned = heap->relocation_owned_count;
    bool high = false;
    if (found != ~0u) {
        relocation_blocks_mark(heap, found, count, true);
        heap->relocation_next = (found + count) % n;
        owned = heap->relocation_owned_count += count;
        // Logged at each new tenth of the ring: how close allocators come to owning all of it.
        high = owned * 10 / n > heap->relocation_high * 10 / n;
        if (owned > heap->relocation_high)
            heap->relocation_high = owned;
    }
    ReleaseSRWLockExclusive(&heap->relocation_lock);
    if (high)
        LOG_I("d3d12", "descriptor relocation ring: %u of %u blocks owned by allocators not reset yet (new high)",
              owned, n);
    return found;
}

static void relocation_give_blocks(ConsoleDescriptorHeap* heap, u32 first, u32 count) {
    AcquireSRWLockExclusive(&heap->relocation_lock);
    relocation_blocks_mark(heap, first, count, false);
    heap->relocation_owned_count -= count;
    ReleaseSRWLockExclusive(&heap->relocation_lock);
}

static u32 allocate_table(ConsoleDescriptorHeap* heap, ConsoleCommandAllocator* allocator, u32 count,
                          bool specialization);
static u32 binding_tail(ConsoleDescriptorHeap* heap, ConsoleCommandAllocator* allocator, u32 count);

u32 console_descriptor_place(ConsoleDescriptorHeap* heap, ConsoleCommandAllocator* allocator, u32 first,
                             u32 count) {
    if (!heap->visible || first >= heap->desc.NumDescriptors)
        return ~0u;
    if (count > heap->desc.NumDescriptors - first)
        count = heap->desc.NumDescriptors - first;
    if (first + count <= heap->identity_count)
        return first;
    return allocate_table(heap, allocator, count, false);
}

static u32 allocate_table(ConsoleDescriptorHeap* heap, ConsoleCommandAllocator* allocator, u32 count,
                          bool specialization) {
    if (count == 0 || !allocator || !heap->relocation_owned)
        return ~0u;
    // Existing runs are exclusive to this allocator until reset. Share their unused space,
    // but never acquire a new guest relocation block for an optional specialization.
    for (u32 i = allocator->relocation_run_count; i-- > 0;) {
        ConsoleCommandAllocator::RelocationRun& r = allocator->relocation_runs[i];
        if (r.heap == heap && r.count - r.used >= count) {
            r.used += count;
            return r.first + r.used - count;
        }
    }
    if (allocator->relocation_run_count == allocator->relocation_run_capacity) {
        u32 capacity = allocator->relocation_run_capacity ? allocator->relocation_run_capacity * 2 : 8;
        void* grown = realloc(allocator->relocation_runs, capacity * sizeof(*allocator->relocation_runs));
        if (!grown)
            return ~0u;
        allocator->relocation_runs = (ConsoleCommandAllocator::RelocationRun*)grown;
        allocator->relocation_run_capacity = capacity;
    }
    if (specialization && heap->visible_count != heap->identity_count)
        return binding_tail(heap, allocator, count);
    u32 blocks = (count + RELOCATION_BLOCK - 1) / RELOCATION_BLOCK;
    u32 block = relocation_take_blocks(heap, blocks);
    if (block == ~0u) {
        if (specialization)
            return ~0u;
        LOG_W_ONCE("d3d12",
                   "the relocation ring of a descriptor heap is full (%u slots, all owned by allocators "
                   "not reset yet): a table of %u slots gets no shader-visible place",
                   heap->relocation_count, count);
        return ~0u;
    }
    if (!console_try_add_ref(heap)) { // the heap is going: nothing records with it any more
        relocation_give_blocks(heap, block, blocks);
        return ~0u;
    }
    ConsoleCommandAllocator::RelocationRun& r = allocator->relocation_runs[allocator->relocation_run_count++];
    r = {heap, heap->relocation_first + block * RELOCATION_BLOCK, blocks * RELOCATION_BLOCK, count};
    return r.first;
}

// Use all the heap's actual capacity without taking a single full block from guest tables.
// A large heap's relocation ring omits its final partial block. Allocate those slots individually,
// on the same allocator lifetime as the rest of the ring. They never hold mirror cache entries.
static u32 binding_tail(ConsoleDescriptorHeap* heap, ConsoleCommandAllocator* allocator, u32 count) {
    u32 capacity = heap->relocation_count % RELOCATION_BLOCK;
    static_assert(64 * ARRAY_COUNT(heap->binding_tail) == RELOCATION_BLOCK);
    if (count > capacity || !console_try_add_ref(heap))
        return ~0u;
    u32 first = ~0u, run = 0;
    AcquireSRWLockExclusive(&heap->relocation_lock);
    for (u32 i = 0; i < capacity; i++) {
        run = heap->binding_tail[i / 64] & (1ull << (i % 64)) ? 0 : run + 1;
        if (run == count) {
            first = i + 1 - count;
            for (u32 j = first; j <= i; j++)
                heap->binding_tail[j / 64] |= 1ull << (j % 64);
            break;
        }
    }
    ReleaseSRWLockExclusive(&heap->relocation_lock);
    if (first == ~0u) {
        console_release(heap);
        return first;
    }
    first += heap->relocation_first + heap->relocation_blocks * RELOCATION_BLOCK;
    allocator->relocation_runs[allocator->relocation_run_count++] = {heap, first, count, count};
    return first;
}

static const u8* binding_slot(const RootArgs& args, ConsoleDescriptorHeap* heap, u32 parameter, u32 slot,
                              Array<BindingSnapshot::Slot>& snapshots) {
    const ConsoleRootSignature* rs = args.signature;
    if (parameter >= rs->desc->NumParameters || args.kind[parameter] != ROOT_ARG_TABLE ||
        args.heap[parameter] != heap || args.value[parameter] >= heap->desc.NumDescriptors ||
        slot >= heap->desc.NumDescriptors - args.value[parameter])
        return nullptr;
    const ConsoleRootParameter& table = rs->layout.parameters[parameter];
    const auto& desc = rs->desc->pParameters[parameter].DescriptorTable;
    const u8* location = heap->memory + (args.value[parameter] + slot) * heap->stride;
    bool found = false;
    for (u32 j = 0; j < table.range_count; j++) {
        const TableRange& r = rs->layout.ranges[table.range_start + j];
        if (slot < r.offset || slot - r.offset >= r.count)
            continue;
        if (found || (desc.pDescriptorRanges[j].Flags & D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE)) {
            found = false;
            break;
        }
        found = true;
    }
    if (found)
        return location;
    // Native stages may reach past the last declared range. Such slots have no static guarantee.
    BindingSnapshot::Slot& entry = *snapshots.grow(1);
    entry.location = location;
    memcpy(entry.bytes, location, sizeof(entry.bytes));
    return entry.bytes;
}

struct BoundBuffer {
    u64 address, size;
    bool window, pt, integer;
    ID3D12Resource* resource;
    D3D12_UNORDERED_ACCESS_VIEW_DESC view;
};

static bool bound_buffer(ConsoleDescriptorHeap* heap, const u8* slot, BoundBuffer& b, bool typed, bool write) {
    if (!slot)
        return false;
    u64 records, q0, q1;
    u32 kind;
    if (native_constant_buffer(heap, slot, &b.address, &records)) {
        b.size = records * 16;
        return !typed && !write && b.address && b.size;
    }
    if (native_buffer_view(heap, slot, &q0, &q1, &kind)) {
        b.address = q0 & NATIVE_CBV_ADDRESS_MASK;
        u32 stride = (u32)(q0 >> 48) & 0x3FFFu;
        b.size = (u64)(u32)q1 * (stride ? stride : 1);
        b.window = kind == NATIVE_BUF_KIND_SRV_WIN;
        return !typed && write == (kind == NATIVE_BUF_KIND_UAV) && b.address && b.size;
    }
    u32 type;
    u64 id, raw;
    if (!slot_marker(heap, slot, &type, &id) || !(type & DESCRIPTOR_MARKER_RECORD))
        return false;
    RecordTable* table = record_table_for_id(heap->desktop_type, id, &raw);
    const ViewRecord* r = view_records_use(&table->records, raw);
    if (!r || (r->key.view & ~VIEW_KEY_FLAG_MASK) != VIEW_KEY_UAV || !r->key.resource || r->key.type_word != type)
        return false;
    if (type & DESCRIPTOR_MARKER_IMAGE) {
        if (!write || !r->key.keeper)
            return false;
        const ConsoleResource* image = (const ConsoleResource*)r->key.keeper;
        b.address = image->gpu_address;
        b.size = console_resource_allocation_info(image->desc).SizeInBytes;
        return b.address && b.size && b.size <= ~0ull - b.address;
    }
    if (write == !!(type & DESCRIPTOR_MARKER_READ_ONLY))
        return false;
    b.address = r->key.bits[0] | ((u64)(r->key.bits[1] & 0xFFFFu) << 32);
    u32 stride = (r->key.bits[1] >> 16) & 0x3FFFu;
    b.size = (u64)r->key.bits[2] * (stride ? stride : 1);
    if (!b.address || !b.size)
        return false;
    if (write)
        return true;
    if (!typed || (type & DESCRIPTOR_MARKER_RAW_VIEW))
        return false;
    u32 element = (type >> DESCRIPTOR_MARKER_ELEMENT_SHIFT) & SHADER_SHADOW_ELEMENT_MASK;
    if (element == SHADOW_ELEMENT_FLOAT3)
        return false;
    b.integer = element == SHADOW_ELEMENT_UINT || element == SHADOW_ELEMENT_SINT;
    b.pt = (r->key.view & VIEW_KEY_PT_PINNED) != 0;
    b.resource = (ID3D12Resource*)r->key.resource;
    memcpy(&b.view, r->key.desc, sizeof(b.view));
    return b.view.ViewDimension == D3D12_UAV_DIMENSION_BUFFER && b.view.Buffer.NumElements != 0;
}

static bool resolve_bindings(ConsoleCommandList* self, ConsolePipelineState* child, BindingSnapshot& out,
                             Array<BindingSnapshot::Slot>& snapshots, bool can_defer) {
    u64* values = out.values;
    const ShaderBindings& plan = *child->programs[0]->binary.bindings;
    const RootArgs& args = self->state.compute;
    ConsoleDescriptorHeap* heap = self->state.heaps[0];
    if (!heap || !self->allocator || plan.unknown_writes)
        return false;
    // A volatile dispatch must split its command list and re-emit the entire root state.
    // Avoid paying that cost for a plan that removes fewer loads than the root payload
    // it has to rebind. Static tables require no split, so they have no such restriction.
    u32 base_cost = SHADER_ROOT_DWORDS - child->root_signature->binding_dwords;
    BoundBuffer reads[SHADER_ROOT_DWORDS] = {};
    // A view compiled as generic stays generic even when its mapping becomes promotable.
    // Do not require an exact repetition of a transient alias to reuse a conservative PSO.
    auto* refined = (ConsolePipelineState*)InterlockedCompareExchangePointer(
        (void* volatile*)&child->promoted, nullptr, nullptr);
    u64 integers = 0, bounded = 0, generic = refined ? refined->excluded_bindings : 0;
    for (u32 i = 0; i < plan.count; i++) {
        const ShaderBinding& v = plan.entries[i];
        BoundBuffer& b = reads[i];
        u64 bit = 1ull << i;
        if (generic & bit)
            continue;
        if (!bound_buffer(heap, binding_slot(args, heap, v.parameter, v.slot, snapshots), b,
                          v.kind >= BIND_TABLE_FLOAT, false)) {
            generic |= bit;
        } else if (v.kind >= BIND_TABLE_FLOAT) {
            if (b.integer)
                integers |= bit;
        } else if ((b.address & 15) || (b.size & 3) ||
                   (v.kind == BIND_ROOT_CBV && b.size < ALIGN_UP(v.bytes, 16u))) {
            generic |= bit;
        } else if (v.kind == BIND_ROOT_SRV && b.size < v.bytes) {
            bounded |= bit;
        }
    }
    // An unresolved writer can alias any read. A known overlap excludes just that binding.
    for (u32 p = 0; p < SHADER_MAX_ROOT_PARAMETERS; p++) {
        for (u32 s = plan.writes[p].first; s < plan.writes[p].end; s++) {
            if (!(plan.writes[p].residues & (1ull << (s % 64))))
                continue;
            BoundBuffer w = {};
            if (!bound_buffer(heap, binding_slot(args, heap, p, s, snapshots), w, false, true))
                return false;
            for (u32 i = 0; i < plan.count; i++)
                if (w.address < reads[i].address + reads[i].size && reads[i].address < w.address + w.size)
                    generic |= 1ull << i;
        }
    }
    if (snapshots.count && (!can_defer || plan.converted_loads <= base_cost + plan.count))
        return false;
    bool needs_mapping_check = false;
    u32 count = 0, tables = 0;
    for (u32 i = 0; i < plan.count; i++) {
        u64 bit = 1ull << i;
        if (generic & bit)
            continue;
        bool physical;
        if (!mem_unique_gpu_span((const void*)reads[i].address, reads[i].size, &physical) ||
            (physical && !can_defer)) {
            generic |= bit;
            continue;
        }
        needs_mapping_check |= physical;
        tables += plan.entries[i].kind >= BIND_TABLE_RAW || (bounded & bit);
        if (count != i)
            reads[count] = reads[i];
        count++;
    }
    if (!count || (tables && !heap->relocation_owned))
        return false;
    if (!needs_mapping_check)
        out.mapping_epoch = 0;
    integers &= ~generic;
    bounded &= ~generic;
    if (integers || bounded || generic) {
        child = console_pipeline_views(child, integers, bounded, generic);
        if (!child || child->programs[0]->state != PROGRAM_READY || !child->programs[0]->binary.bindings)
            return false;
    }
    const ShaderBindings& selected = *child->programs[0]->binary.bindings;
    if (selected.count != count)
        return false;
    if (snapshots.count || needs_mapping_check) {
        u32 cost = base_cost + 2 * count - tables + binding_bias_words(selected);
        if (selected.converted_loads <= cost)
            return false;
    }
    // A cached refinement may have been requested by a different dispatch. Match its complete
    // ordered ABI before using any compacted host value, including duplicate slot reads.
    for (u32 i = 0, j = 0; i < plan.count; i++) {
        u64 bit = 1ull << i;
        if (generic & bit)
            continue;
        const ShaderBinding& a = plan.entries[i];
        const ShaderBinding& v = selected.entries[j];
        ShaderBindingKind kind = integers & bit ? BIND_TABLE_INT : bounded & bit ? BIND_TABLE_RAW : a.kind;
        if (v.slot != a.slot || v.parameter != a.parameter || v.kind != kind || v.bytes > reads[j].size)
            return false;
        j++;
    }
    PipelineRequest request;
    if (!console_pipeline_promoted(child, &request))
        return false;
    out.variant = request.variant;
    out.child = child;
    u32 cbvs = 0;
    memset(out.bias, 0, sizeof(out.bias));
    for (u32 i = 0; i < selected.count; i++) {
        const ShaderBinding& v = selected.entries[i];
        BoundBuffer& b = reads[i];
        if (b.resource) {
            if (b.pt && !console_allocator_has_pt_pin(self->allocator, b.address, b.size)) {
                if (!gpu_page_tables_view_pin(b.address, b.size))
                    return false;
                u64 base = ALIGN_DOWN(b.address, MEM_PAGE_SIZE);
                console_allocator_add_pt_pin(self->allocator, base, ALIGN_UP(b.address + b.size, MEM_PAGE_SIZE) - base);
            }
            list_segment_note_ref(self, b.resource);
            continue;
        }
        GpuAddress a;
        if (!list_translate_gpu(self, b.address, b.size, GPU_READ, &a, false, b.window, true))
            return false;
        if (!a.permanent) {
            list_segment_note_ref(self, a.buffer);
            a.buffer->Release();
        }
        if ((a.desktop_address & 15) || a.available < b.size)
            return false;
        if (v.kind == BIND_ROOT_CBV) {
            u32 bias = (u32)a.desktop_address & 255;
            if (bias > a.offset)
                return false;
            out.bias[cbvs / 8] |= (bias / 16) << (4 * (cbvs % 8));
            cbvs++;
            values[i] = a.desktop_address - bias;
        } else if (v.kind == BIND_TABLE_RAW) {
            b.resource = a.buffer;
            b.view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            b.view.Format = DXGI_FORMAT_R32_TYPELESS;
            b.view.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            if (!raw_buffer_view_range(b.address, b.size, a, &b.view.Buffer.FirstElement, &b.view.Buffer.NumElements))
                return false;
        } else {
            values[i] = a.desktop_address;
        }
    }
    if (!tables)
        return true;
    u32 slot = allocate_table(heap, self->allocator, tables, true);
    if (slot == ~0u)
        return false;
    for (u32 i = 0; i < selected.count; i++) {
        if (!reads[i].resource)
            continue;
        u64 offset = (u64)slot * heap->desktop_stride;
        // A prior allocator may have mirrored a guest table here. Invalidate both halves of
        // the mirror before overwriting it, otherwise the next owner could skip a required copy.
        if (slot < heap->visible_count) {
            SRWLOCK* lock = heap_slot_lock(heap, slot);
            AcquireSRWLockExclusive(lock);
            show_record(heap, slot, 0);
            if (heap->native) {
                native_view_release_pt_pin(&heap->native[slot]);
                heap->native[slot] = {};
            }
            ReleaseSRWLockExclusive(lock);
        }
        write_read_view(reads[i].resource, reads[i].view, {heap->visible_cpu_start + offset});
        values[i] = heap->visible_gpu_start + offset;
        slot++;
    }
    return true;
}

bool list_resolve_bindings(ConsoleCommandList* self, ConsolePipelineState* child, BindingSnapshot* out,
                           bool can_defer) {
    Array<BindingSnapshot::Slot> slots;
    out->generation = gpu_window_generation();
    out->mapping_epoch = (u64)g_binding_mapping_epoch;
    if (!resolve_bindings(self, child, *out, slots, can_defer) || out->generation != gpu_window_generation() ||
        (out->mapping_epoch && out->mapping_epoch != (u64)g_binding_mapping_epoch)) {
        slots.release();
        return false;
    }
    out->count = slots.count;
    if (!slots.count)
        slots.release();
    out->slots = slots.data;
    return true;
}
bool list_bindings_current(const BindingSnapshot& b) {
    return bindings_match(b, gpu_window_generation(), (u64)g_binding_mapping_epoch);
}

void console_allocator_release_relocations(ConsoleCommandAllocator* allocator) {
    console_mirror_ahead_wait_allocator(allocator);
    for (u32 i = 0; i < allocator->relocation_run_count; i++) {
        ConsoleCommandAllocator::RelocationRun& r = allocator->relocation_runs[i];
        u32 offset = r.first - r.heap->relocation_first;
        if (offset >= r.heap->relocation_blocks * RELOCATION_BLOCK) {
            u32 begin = offset % RELOCATION_BLOCK;
            AcquireSRWLockExclusive(&r.heap->relocation_lock);
            for (u32 j = begin; j < begin + r.count; j++)
                r.heap->binding_tail[j / 64] &= ~(1ull << (j % 64));
            ReleaseSRWLockExclusive(&r.heap->relocation_lock);
        } else {
            relocation_give_blocks(r.heap, offset / RELOCATION_BLOCK, r.count / RELOCATION_BLOCK);
        }
        console_release(r.heap);
    }
    allocator->relocation_run_count = 0;
}

// --- object ------------------------------------------------------------------------------------------

static void descriptor_heap_destroy(void* object) {
    ConsoleDescriptorHeap* heap = (ConsoleDescriptorHeap*)object;
    unregister_heap(heap); // first: the write listener finds it no more
    unwatch_heap(heap);
    if (heap->visible)
        gpu_directory_remove_heap(heap->visible); // a no-op for heaps without its views
    if (heap->shadow)
        gpu_directory_remove_descriptors((u64)heap->memory);
    gpu_retire(heap->cpu);
    gpu_retire(heap->visible);
    release_shadow(heap);
    if (heap->native) {
        for (u32 i = 0; i < heap->visible_count; i++)
            native_view_release_pt_pin(&heap->native[i]);
        free(heap->native);
    }
    free(heap->relocation_owned);
    if (heap->slot_locks)
        _aligned_free(heap->slot_locks);
    if (heap->shown) {
        for (u32 i = 0; i < heap->visible_count; i++) {
            u64 id = heap->shown[i];
            if (id) {
                u64 raw_id;
                RecordTable* t = record_table_for_id(heap->desktop_type, id, &raw_id);
                view_records_release(&t->records, raw_id);
            }
        }
        free((void*)heap->shown);
    }
    if (heap->records) {
        // Copies of the slots elsewhere keep finding the records while they are used (see view_records.h).
        for (u32 i = 0; i < heap->desc.NumDescriptors; i++) {
            u64 id = heap->records[i];
            if (id) {
                u64 raw_id;
                RecordTable* t = record_table_for_id(heap->desktop_type, id, &raw_id);
                view_records_release(&t->records, raw_id);
            }
        }
        free((void*)heap->records);
    }
    if (heap->memory)
        xmem_free(heap->memory, descriptor_memory_attributes((u64)heap->desc.NumDescriptors * heap->stride));
}

static void WINAPI descriptor_heap_get_desc(ConsoleDescriptorHeap* self, D3D12_DESCRIPTOR_HEAP_DESC* out) {
    *out = self->desc;
}

static D3D12_CPU_DESCRIPTOR_HANDLE WINAPI descriptor_heap_get_cpu_start(ConsoleDescriptorHeap* self) {
    return {(SIZE_T)self->memory};
}

static D3D12_GPU_DESCRIPTOR_HANDLE WINAPI descriptor_heap_get_gpu_start(ConsoleDescriptorHeap* self) {
    return {(u64)self->memory};
}

// Console sampler heaps keep their border colors in a table samplers index. Desktop samplers carry their
// border color themselves, so there is no table to hand out; handle 0 is the heap's default one.
static UINT WINAPI descriptor_heap_get_sampler_border_color_table_x(ConsoleDescriptorHeap*) {
    LOG_W_ONCE("d3d12", "GetSamplerBorderColorTableX: border color tables aren't supported; handle 0");
    return 0;
}

static const ConsoleEntry k_descriptor_heap_impl[] = {
    CONSOLE_ENTRY(8, descriptor_heap_get_desc),
    CONSOLE_ENTRY(9, descriptor_heap_get_cpu_start),
    CONSOLE_ENTRY(10, descriptor_heap_get_gpu_start),
    CONSOLE_ENTRY(11, descriptor_heap_get_sampler_border_color_table_x),
};

void console_descriptor_heap_init() {
    console_mirror_ahead_init();
    g_descriptor_heap_table = console_build_table(
        "ID3D12DescriptorHeap", k_descriptor_heap_entries, ARRAY_COUNT(k_descriptor_heap_entries),
        k_descriptor_heap_impl, ARRAY_COUNT(k_descriptor_heap_impl));
    ID3D12Device13* device = gpu_device();
    for (u32 t = 0; t < D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES; t++)
        g_desktop_stride[t] = device->GetDescriptorHandleIncrementSize((D3D12_DESCRIPTOR_HEAP_TYPE)t);
    mem_add_write_listener(on_heap_written, HEAP_WATCH_CLIENT);
    mem_add_mapping_listener(on_heap_mapping_changed);
    D3D12_FEATURE_DATA_D3D12_OPTIONS19 o19 = {};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, &o19, sizeof(o19)))) {
        if (o19.MaxViewDescriptorHeapSize > g_max_visible_resources)
            g_max_visible_resources = o19.MaxViewDescriptorHeapSize;
        if (o19.MaxSamplerDescriptorHeapSize > g_max_visible_samplers)
            g_max_visible_samplers = o19.MaxSamplerDescriptorHeapSize;
    }
    LOG_I("d3d12", "shader-visible descriptor heaps: up to %u views, %u samplers", g_max_visible_resources,
          g_max_visible_samplers);
    init_view_records();
    start_descriptor_tick();
    start_desc_sync_workers();
    start_show_filled();
}

u32 console_descriptor_size(u32 type) {
    switch (type) {
    case D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV:
        return CONSOLE_DESCRIPTOR_SIZE_RESOURCE;
    case D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER:
    case CONSOLE_DESCRIPTOR_HEAP_TYPE_SAMPLER_UNBOUNDED:
        return CONSOLE_DESCRIPTOR_SIZE_SAMPLER;
    case D3D12_DESCRIPTOR_HEAP_TYPE_RTV:
        return CONSOLE_DESCRIPTOR_SIZE_RTV;
    case D3D12_DESCRIPTOR_HEAP_TYPE_DSV:
        return CONSOLE_DESCRIPTOR_SIZE_DSV;
    default:
        return 0;
    }
}

HRESULT console_create_descriptor_heap(ConsoleDevice* device, const D3D12_DESCRIPTOR_HEAP_DESC* desc,
                                       REFIID iid, void** out) {
    u32 stride = desc ? console_descriptor_size(desc->Type) : 0;
    if (!stride || desc->NumDescriptors == 0)
        return E_INVALIDARG;

    D3D12_DESCRIPTOR_HEAP_DESC d = *desc;
    if (d.Type == CONSOLE_DESCRIPTOR_HEAP_TYPE_SAMPLER_UNBOUNDED)
        d.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    if (d.Type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && d.Type != D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
        d.Flags &= ~D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    d.NodeMask = 0;
    // A shader-visible heap larger than desktop allows keeps most of its slots at their own index and
    // gives the rest of the desktop heap to the relocation ring.
    // Resource heaps end with the address directory's views (gpu/address_directory.h): their desktop heaps
    // take the full size, the title's slots stay below the views.
    bool resources = d.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    u32 visible_count = d.NumDescriptors, identity_count = d.NumDescriptors;
    if (d.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) {
        u32 limit = g_max_visible_samplers;
        if (resources)
            limit = g_max_visible_resources < GPU_DIRECTORY_VIEW_BASE ? g_max_visible_resources
                                                                      : GPU_DIRECTORY_VIEW_BASE;
        if (d.NumDescriptors > limit) {
            visible_count = limit;
            identity_count = limit - limit / RELOCATION_SHARE;
            LOG_W("d3d12",
                  "descriptor heap of %u (type %d) exceeds the desktop limit of %u; slots from %u are "
                  "visible to shaders only through descriptor tables",
                  desc->NumDescriptors, desc->Type, limit, identity_count);
        }
    }
    ID3D12DescriptorHeap* visible = nullptr;
    ID3D12DescriptorHeap* cpu = nullptr;
    HRESULT hr = S_OK;
    bool directory_views = resources && g_max_visible_resources >= GPU_DIRECTORY_HEAP_SIZE;
    if (d.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) {
        D3D12_DESCRIPTOR_HEAP_DESC visible_desc = d;
        visible_desc.NumDescriptors = directory_views ? gpu_directory_heap_size() : visible_count;
        hr = device->desktop->CreateDescriptorHeap(&visible_desc, IID_PPV_ARGS(&visible));
    }
    if (SUCCEEDED(hr) && !has_records(d.Type)) {
        D3D12_DESCRIPTOR_HEAP_DESC cpu_desc = d;
        cpu_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        hr = device->desktop->CreateDescriptorHeap(&cpu_desc, IID_PPV_ARGS(&cpu));
    }
    if (FAILED(hr)) {
        LOG_E("d3d12", "CreateDescriptorHeap(type %d, %u, flags 0x%x) failed (0x%08lx)", d.Type,
              d.NumDescriptors, d.Flags, (unsigned long)hr);
        if (visible)
            visible->Release();
        return hr;
    }
    // Translated shaders bind the descriptor shadow of the resource heap they index: without one they
    // would read through an unbound root descriptor.
    ID3D12Resource* shadow = nullptr;
    u8* shadow_cpu = nullptr;
    u64 shadow_gpu = 0;
    if (visible && d.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) {
        shadow = console_create_shadow(visible_count, &shadow_cpu, &shadow_gpu);
        if (!shadow) {
            if (cpu)
                cpu->Release();
            visible->Release();
            return E_OUTOFMEMORY;
        }
    }
    HeapSlotLock* slot_locks = nullptr;
    if (visible) {
        slot_locks = (HeapSlotLock*)_aligned_malloc(HEAP_SLOT_LOCK_STRIPES * sizeof(HeapSlotLock), 64);
        if (!slot_locks) {
            if (cpu)
                cpu->Release();
            visible->Release();
            if (shadow && shadow == g_shared_shadow.buffer)
                shared_shadow_give(shadow_gpu - shadow->GetGPUVirtualAddress());
            if (shadow)
                shadow->Release();
            return E_OUTOFMEMORY;
        }
        for (u32 s = 0; s < HEAP_SLOT_LOCK_STRIPES; s++)
            InitializeSRWLock(&slot_locks[s].lock);
    }

    // Like the console runtime, take the memory from XMemAlloc, where the title's allocation hooks
    // may supply memory set aside for this heap. Handles must fit in 32 bits: console hardware
    // passes descriptor table addresses that way.
    u64 bytes = (u64)desc->NumDescriptors * stride;
    u8* memory = (u8*)xmem_alloc(bytes, descriptor_memory_attributes(bytes));
    if (!memory || (u64)memory + bytes > GiB(4)) {
        LOG_E("d3d12", "no memory below 4 GiB for a %llu KiB descriptor heap (got %p)", bytes >> 10, memory);
        if (memory)
            xmem_free(memory, descriptor_memory_attributes(bytes));
        if (slot_locks)
            _aligned_free(slot_locks);
        if (cpu)
            cpu->Release();
        if (visible)
            visible->Release();
        if (shadow && shadow == g_shared_shadow.buffer)
            shared_shadow_give(shadow_gpu - shadow->GetGPUVirtualAddress());
        if (shadow)
            shadow->Release();
        return E_OUTOFMEMORY;
    }

    ConsoleDescriptorHeap* heap = (ConsoleDescriptorHeap*)console_alloc(
        sizeof(ConsoleDescriptorHeap), &k_descriptor_heap_class, g_descriptor_heap_table, nullptr);
    heap->desc = *desc;
    heap->memory = memory;
    heap->stride = stride;
    heap->visible_count = visible ? visible_count : 0;
    heap->identity_count = visible ? identity_count : 0;
    heap->relocation_first = heap->identity_count;
    heap->relocation_count = heap->visible_count - heap->identity_count;
    // Only the gap before the directory in an identity-mapped heap is available to promotion.
    // Never compete with a title's mandatory relocation ring.
    if (visible && directory_views && heap->visible_count == heap->identity_count)
        heap->relocation_count = SHADER_HEAP_NULL_SLOT - heap->identity_count;
    InitializeSRWLock(&heap->relocation_lock);
    heap->relocation_blocks = heap->relocation_count / RELOCATION_BLOCK;

    if (heap->relocation_blocks) {
        heap->relocation_owned = (u64*)calloc((heap->relocation_blocks + 63) / 64, sizeof(u64));
        if (!heap->relocation_owned)
            LOG_E("d3d12", "out of memory for a descriptor heap's relocation ring: tables past slot %u get "
                           "no shader-visible place",
                  heap->identity_count);
    }
    heap->desktop_type = d.Type;
    heap->desktop_stride = g_desktop_stride[d.Type];
    heap->cpu = cpu;
    heap->visible = visible;
    heap->slot_locks = slot_locks;
    heap->shadow = shadow;
    heap->shadow_cpu = shadow_cpu;
    heap->shadow_gpu = shadow_gpu;
    heap->cpu_start = cpu ? cpu->GetCPUDescriptorHandleForHeapStart().ptr : 0;
    if (visible) {
        heap->visible_cpu_start = visible->GetCPUDescriptorHandleForHeapStart().ptr;
        heap->visible_gpu_start = visible->GetGPUDescriptorHandleForHeapStart().ptr;
        // Sampler heaps too: their slots hold view records' samplers, which mirrors then copy only once.
        heap->native = (ConsoleDescriptorHeap::NativeView*)calloc(visible_count, sizeof(*heap->native));
        if (!heap->native)
            LOG_E("d3d12", "out of memory for a descriptor heap's table of mirrored views; title-written "
                           "constant buffer views will read as zeros");
    }
    register_heap(heap);
    if (shadow)
        watch_heap(heap); // shader-visible resource heaps (the ones with a shadow)
    if (visible && directory_views)
        gpu_directory_add_heap(visible);
    // Descriptors titles read by address of their own come from the shadow: in the slots that keep their
    // index (the shadow's records are of desktop slots).
    if (shadow)
        gpu_directory_add_descriptors((u64)heap->memory, (u64)heap->identity_count * heap->stride);
    LOG_D("d3d12", "descriptor heap type %d, %u descriptors, flags 0x%x at %p", desc->Type,
          desc->NumDescriptors, desc->Flags, memory);
    return console_return(heap, iid, out);
}

u64 console_descriptor_records_bytes(u64* live, u64* highwater) {
    u64 bytes = 0, live_n = 0, hw = 0;
    auto acc = [&](RecordTable& t) {
        for (u32 c = 0; c < VIEW_RECORD_MAX_CHUNKS; c++)
            if (t.records.chunks[c])
                bytes += (u64)VIEW_RECORD_CHUNK * sizeof(ViewRecord);
        live_n += t.records.live;
        hw += t.records.count;
    };
    for (u32 i = 0; i < RESOURCE_RECORD_SHARDS; i++)
        acc(g_resource_records[i]);
    acc(g_sampler_records);
    *live = live_n;
    *highwater = hw;
    return bytes;
}
