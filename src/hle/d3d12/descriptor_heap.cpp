// Console ID3D12DescriptorHeap.

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/memory.h"
#include "gpu/address_directory.h"
#include "gpu/gpu.h"
#include "gpu/gpu_timings.h"
#include "gpu/gpu_window.h"
#include "gpu/page_tables.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/d3d12_tables.h"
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
// Heaps over the limit give 1/RELOCATION_SHARE of the desktop heap to relocated tables.
#define RELOCATION_SHARE 8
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
    u32 count;
    HeapSnapshot* retired_next;
    HeapEntry entries[1]; // sorted by base, non-overlapping (by_console)
};

// Every live heap twice: by its console memory (handles titles pass) and by its CPU-only desktop
// descriptors (which slot markers name).
static struct {
    HeapEntry* by_console; // sorted by base, non-overlapping
    HeapEntry* by_desktop;
    u32 count;
    u32 capacity;
    SRWLOCK lock;
    HeapSnapshot* retired;
} g_heaps = {nullptr, nullptr, 0, 0, SRWLOCK_INIT, nullptr};

// Lookups read the published snapshot without the lock, counted in while they do; replaced snapshots are
// freed once no lookup is in (one counting in afterwards loads the newer snapshot). Sharded across 64
// cache-line-padded reader slots to eliminate cross-core atomic contention across recording workers.
#define HEAP_SNAP_READER_SLOTS 64u
struct alignas(64) HeapSnapReaderSlot {
    volatile long count;
};
static const HeapSnapshot* volatile g_heaps_snap = nullptr;
static HeapSnapReaderSlot g_heaps_snap_readers[HEAP_SNAP_READER_SLOTS];

static void publish_heap_snapshot_locked() {
    usize bytes = offsetof(HeapSnapshot, entries) + (usize)g_heaps.count * sizeof(HeapEntry);
    HeapSnapshot* snap = (HeapSnapshot*)malloc(bytes);
    if (!snap)
        FATAL("out of memory tracking descriptor heaps");
    snap->count = g_heaps.count;
    snap->retired_next = nullptr;
    if (g_heaps.count)
        memcpy(snap->entries, g_heaps.by_console, (usize)g_heaps.count * sizeof(HeapEntry));
    HeapSnapshot* prev = (HeapSnapshot*)InterlockedExchangePointer((void* volatile*)&g_heaps_snap, snap);
    if (prev) {
        prev->retired_next = g_heaps.retired;
        g_heaps.retired = prev;
    }
    bool all_zero = true;
    for (u32 i = 0; i < HEAP_SNAP_READER_SLOTS; i++) {
        if (InterlockedCompareExchange(&g_heaps_snap_readers[i].count, 0, 0) != 0) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) {
        while (HeapSnapshot* r = g_heaps.retired) {
            g_heaps.retired = r->retired_next;
            free(r);
        }
    }
}

static ConsoleDescriptorHeap* snapshot_heap_holding(const HeapSnapshot* snap, u64 address) {
    u32 lo = 0, hi = snap->count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (snap->entries[mid].base <= address)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo > 0 && address < snap->entries[lo - 1].end ? snap->entries[lo - 1].heap : nullptr;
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
        if (by_console)
            g_heaps.by_console = by_console;
        HeapEntry* by_desktop = (HeapEntry*)realloc(g_heaps.by_desktop, capacity * sizeof(HeapEntry));
        if (by_desktop)
            g_heaps.by_desktop = by_desktop;
        if (!by_console || !by_desktop)
            FATAL("out of memory tracking descriptor heaps");
        g_heaps.capacity = capacity;
    }
    u64 base = (u64)heap->memory;
    insert_entry(g_heaps.by_console, {base, base + (u64)heap->desc.NumDescriptors * heap->stride, heap});
    insert_entry(
        g_heaps.by_desktop,
        {heap->cpu_start, heap->cpu_start + (u64)heap->desc.NumDescriptors * heap->desktop_stride, heap});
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
#define HEAP_WATCH_CHUNK  KiB(16)
#define HEAP_WATCH_CLIENT 0x48454150u // "HEAP": the watches' owner (see mem_watch_writes)

struct MirrorCounts {
    u64 scanned;
    u64 changed;
    u64 cbv;
    u64 rec;
    u64 data;
    u64 show_skip;
    u64 show_xfer;
    u64 show_add_calls;
    u64 show_add;
    u64 show_rel_calls;
    u64 show_rel_refs;
    u64 wc_miss;
    u64 copy_ticks;
    u64 show_ticks;
};

// Copies into shader-visible slots, made together. Slots are noted as mirrored (NativeView) when queued,
// before the copy lands: another thread mirroring the slot meanwhile (the title rewrote it) may copy its
// newer view first and be overwritten by this older one. Such slots are found when the batch lands (their
// note no longer names what this batch copied) and invalidated, so the next mirror copies them again, as
// unbatched copies noted after landing would heal.
#define COPY_BATCH_CAP 512u
struct DescriptorCopyBatch {
    D3D12_CPU_DESCRIPTOR_HANDLE dst[COPY_BATCH_CAP];
    D3D12_CPU_DESCRIPTOR_HANDLE src[COPY_BATCH_CAP];
    ConsoleDescriptorHeap::NativeView* seen[COPY_BATCH_CAP]; // the slot's note, nullptr for none
    u64 noted[COPY_BATCH_CAP];                               // what the note names for this copy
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
    u16 entry_slot[PENDING_SHOW_CAP];
    u64 agg_id[PENDING_SHOW_HASH];
    u32 agg_cnt[PENDING_SHOW_HASH];
    u8 agg_ok[PENDING_SHOW_HASH];
    u16 agg_used[PENDING_SHOW_CAP];
    u32 count;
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
            wc->entries[i].buffer->Release();
            wc->entries[i].buffer = nullptr;
        }
        wc->entries[i].base = 0;
        wc->entries[i].end = 0;
        wc->entries[i].gen = 0;
    }
    wc->count = 0;
    wc->evict = 0;
}

static void flush_copy_batch(DescriptorCopyBatch* b, D3D12_DESCRIPTOR_HEAP_TYPE type,
                             MirrorCounts* stats = nullptr);
static void flush_pending_show(ConsoleDescriptorHeap* heap, PendingShowBatch* psb, ShowRecordBatch* sb,
                               MirrorCounts* stats = nullptr);
static void flush_show_batch(ShowRecordBatch* sb, D3D12_DESCRIPTOR_HEAP_TYPE type, MirrorCounts* stats);
static void mirror_range(ConsoleDescriptorHeap* heap, u32 first, u32 count, u32 desktop_first,
                         MirrorCounts* stats, DescriptorCopyBatch* copy_batch = nullptr,
                         PendingShowBatch* psb = nullptr, ShowRecordBatch* sb = nullptr,
                         WindowCache* wc = nullptr);

static struct {
    volatile long chunks;          // chunks mirrored again so far
    volatile long next_log;        // the count logged next
    volatile s64 last_log_ms;      // periodic 30s delta log timestamp
    volatile long last_log_chunks; // chunk count at last periodic log
    volatile s64 watch_us;         // profiling-only breakdown counters
    volatile s64 mirror_us;
    volatile s64 copy_us;
    volatile s64 show_us;
    volatile s64 wc_miss;
    volatile s64 slots_scanned;
    volatile s64 slots_changed;
    volatile s64 slots_cbv;
    volatile s64 slots_rec;
    volatile s64 slots_data;
    volatile s64 show_skip;
    volatile s64 show_xfer;
    volatile s64 show_add_calls;
    volatile s64 show_add;
    volatile s64 show_rel_calls;
    volatile s64 show_rel_refs;
    volatile s64 last_watch_us;
    volatile s64 last_mirror_us;
    volatile s64 last_copy_us;
    volatile s64 last_show_us;
    volatile s64 last_wc_miss;
    volatile s64 last_slots_scanned;
    volatile s64 last_slots_changed;
    volatile s64 last_slots_cbv;
    volatile s64 last_slots_rec;
    volatile s64 last_slots_data;
    volatile s64 last_show_skip;
    volatile s64 last_show_xfer;
    volatile s64 last_show_add_calls;
    volatile s64 last_show_add;
    volatile s64 last_show_rel_calls;
    volatile s64 last_show_rel_refs;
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
    free((void*)heap->writable_pages);
    heap->writable_pages = nullptr;
    heap->writable_page_count = 0;
    heap->writable_page_base = 0;
}

static void on_heap_mapping_changed(const u8* base, u64 size) {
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

void console_descriptor_sync_written() {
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
    for (u32 h = 0; h < count; h++) {
        ConsoleDescriptorHeap* heap = pending[h];
        InterlockedExchange(&heap->written_pending, 0);
        u32 per_chunk = HEAP_WATCH_CHUNK / heap->stride;
        long faulted_n = 0;
        u32 dirty_chunks[256];
        u32 dirty_n = 0;
        bool prof = prof_enabled();
        u64 w_ticks = 0, m_ticks = 0;
        MirrorCounts mc = {};
        DescriptorCopyBatch copy_batch = {};
        PendingShowBatch psb = {};
        ShowRecordBatch sb = {};
        WindowCache wc = {};
        auto flush_dirty = [&]() {
            if (!dirty_n)
                return;
            u64 t0 = prof ? prof_now_qpc() : 0;
            watch_chunk_batch(heap, dirty_chunks, dirty_n); // armed before reading: writes from now on show next time
            u64 t1 = prof ? prof_now_qpc() : 0;
            if (prof)
                w_ticks += t1 - t0;
            u32 idx = 0;
            while (idx < dirty_n) {
                u32 start_c = dirty_chunks[idx];
                u32 end_c = start_c + 1;
                idx++;
                while (idx < dirty_n && dirty_chunks[idx] == end_c) {
                    end_c++;
                    idx++;
                }
                u32 first = start_c * per_chunk;
                u32 n = (end_c - start_c) * per_chunk;
                if (n > heap->identity_count - first)
                    n = heap->identity_count - first;
                mirror_range(heap, first, n, first, prof ? &mc : nullptr, &copy_batch, &psb, &sb, &wc);
            }
            flush_copy_batch(&copy_batch, heap->desktop_type, prof ? &mc : nullptr);
            flush_pending_show(heap, &psb, &sb, prof ? &mc : nullptr);
            if (prof)
                m_ticks += prof_now_qpc() - t1;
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
        {
            u64 ts = prof ? prof_now_qpc() : 0;
            flush_show_batch(&sb, heap->desktop_type, prof ? &mc : nullptr);
            if (prof) {
                u64 dt = prof_now_qpc() - ts;
                m_ticks += dt;
                mc.show_ticks += dt;
            }
        }
        window_cache_reset(&wc);
        console_release(heap);
        if (faulted_n) {
            if (prof) {
                InterlockedAdd64(&g_written.watch_us, (s64)prof_qpc_to_us(w_ticks));
                InterlockedAdd64(&g_written.mirror_us, (s64)prof_qpc_to_us(m_ticks));
                InterlockedAdd64(&g_written.copy_us, (s64)prof_qpc_to_us(mc.copy_ticks));
                InterlockedAdd64(&g_written.show_us, (s64)prof_qpc_to_us(mc.show_ticks));
                InterlockedAdd64(&g_written.wc_miss, (s64)mc.wc_miss);
                InterlockedAdd64(&g_written.slots_scanned, (s64)mc.scanned);
                InterlockedAdd64(&g_written.slots_changed, (s64)mc.changed);
                InterlockedAdd64(&g_written.slots_cbv, (s64)mc.cbv);
                InterlockedAdd64(&g_written.slots_rec, (s64)mc.rec);
                InterlockedAdd64(&g_written.slots_data, (s64)mc.data);
                InterlockedAdd64(&g_written.show_skip, (s64)mc.show_skip);
                InterlockedAdd64(&g_written.show_xfer, (s64)mc.show_xfer);
                InterlockedAdd64(&g_written.show_add_calls, (s64)mc.show_add_calls);
                InterlockedAdd64(&g_written.show_add, (s64)mc.show_add);
                InterlockedAdd64(&g_written.show_rel_calls, (s64)mc.show_rel_calls);
                InterlockedAdd64(&g_written.show_rel_refs, (s64)mc.show_rel_refs);
            }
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
                if (prof) {
                    s64 wu = g_written.watch_us, mu = g_written.mirror_us;
                    s64 cu = g_written.copy_us, su = g_written.show_us, wm = g_written.wc_miss;
                    s64 sc = g_written.slots_scanned, ch = g_written.slots_changed;
                    s64 cb = g_written.slots_cbv, rc = g_written.slots_rec, dt = g_written.slots_data;
                    s64 ss = g_written.show_skip, sx = g_written.show_xfer;
                    s64 sac = g_written.show_add_calls, sa = g_written.show_add;
                    s64 src = g_written.show_rel_calls, srr = g_written.show_rel_refs;
                    s64 dw = wu - InterlockedExchange64(&g_written.last_watch_us, wu);
                    s64 dm = mu - InterlockedExchange64(&g_written.last_mirror_us, mu);
                    s64 dcu = cu - InterlockedExchange64(&g_written.last_copy_us, cu);
                    s64 dsu = su - InterlockedExchange64(&g_written.last_show_us, su);
                    s64 dwm = wm - InterlockedExchange64(&g_written.last_wc_miss, wm);
                    s64 dsc = sc - InterlockedExchange64(&g_written.last_slots_scanned, sc);
                    s64 dch = ch - InterlockedExchange64(&g_written.last_slots_changed, ch);
                    s64 dcb = cb - InterlockedExchange64(&g_written.last_slots_cbv, cb);
                    s64 drc = rc - InterlockedExchange64(&g_written.last_slots_rec, rc);
                    s64 ddt = dt - InterlockedExchange64(&g_written.last_slots_data, dt);
                    s64 dss = ss - InterlockedExchange64(&g_written.last_show_skip, ss);
                    s64 dsx = sx - InterlockedExchange64(&g_written.last_show_xfer, sx);
                    s64 dsac = sac - InterlockedExchange64(&g_written.last_show_add_calls, sac);
                    s64 dsa = sa - InterlockedExchange64(&g_written.last_show_add, sa);
                    s64 dsrc = src - InterlockedExchange64(&g_written.last_show_rel_calls, src);
                    s64 dsrr = srr - InterlockedExchange64(&g_written.last_show_rel_refs, srr);
                    LOG_I("d3d12",
                          "descriptor memory title-written rate: +%ld faulted chunks in %.1fs (%.1f/s, total %ld chunks of %u slots) "
                          "watch=%.1fms mirror=%.1fms (copy=%.1fms show=%.1fms wc_m=%lld scan=%lld chg=%lld cbv=%lld rec=%lld data=%lld "
                          "show[sk=%lld xf=%lld add=%lld/%lld rel=%lld/%lld])",
                          delta, secs, secs > 0.0 ? (double)delta / secs : 0.0, total, per_chunk,
                          (double)dw / 1000.0, (double)dm / 1000.0, (double)dcu / 1000.0, (double)dsu / 1000.0,
                          (long long)dwm, (long long)dsc, (long long)dch, (long long)dcb, (long long)drc,
                          (long long)ddt, (long long)dss, (long long)dsx, (long long)dsac, (long long)dsa,
                          (long long)dsrc, (long long)dsrr);
                } else {
                    LOG_I("d3d12",
                          "descriptor memory title-written rate: +%ld faulted chunks in %.1fs (%.1f/s, total %ld chunks of %u slots)",
                          delta, secs, secs > 0.0 ? (double)delta / secs : 0.0, total, per_chunk);
                }
            }
        }
    }
}

static void unregister_heap(ConsoleDescriptorHeap* heap) {
    AcquireSRWLockExclusive(&g_heaps.lock);
    if (heap_holding(g_heaps.by_console, (u64)heap->memory) == heap) {
        remove_entry(g_heaps.by_console, (u64)heap->memory, heap);
        remove_entry(g_heaps.by_desktop, heap->cpu_start, heap);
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
    out->cpu.ptr = heap->cpu_start + desktop_offset;
    out->visible_cpu.ptr = visible ? heap->visible_cpu_start + desktop_offset : 0;
    out->visible_gpu.ptr = visible ? heap->visible_gpu_start + desktop_offset : 0;
    out->console = heap->memory + offset;
    out->heap = heap;
    out->index = (u32)index;
    return true;
}

bool console_descriptor_slots(u64 handle, u32 count, DescriptorSlot* out) {
    bool ok = false;
    u32 rslot = (GetCurrentThreadId() * 0x9E3779B1u) >> 26;
    InterlockedIncrement(&g_heaps_snap_readers[rslot].count); // a full barrier: the load below comes after
    const HeapSnapshot* snap = g_heaps_snap;
    ConsoleDescriptorHeap* heap = snap ? snapshot_heap_holding(snap, handle) : nullptr;
    InterlockedDecrement(&g_heaps_snap_readers[rslot].count);
    if (heap)
        ok = fill_descriptor_slot(heap, handle, count, out);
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
// heaps of VIEW_RECORD_CHUNK descriptors made as records are first handed out there.

struct alignas(64) RecordTable {
    ViewRecords records;
    D3D12_DESCRIPTOR_HEAP_TYPE type;
    u32 stride;
    ID3D12DescriptorHeap* heaps[VIEW_RECORD_MAX_CHUNKS];
    volatile u64 cpu[VIEW_RECORD_MAX_CHUNKS]; // each chunk's first descriptor, 0 until its heap is made
    SRWLOCK heap_lock;
};

// Resource view records are sharded 256-way by upper hash bits to eliminate SRWLOCK contention across
// concurrent command-recording threads. Each shard uses indices 0..(VIEW_RECORD_MAX_CHUNKS*VIEW_RECORD_CHUNK-1)
// (22 bits), leaving bits 24..31 in the 64-bit record id free to tag the shard index.
#define RESOURCE_RECORD_SHARDS 256u
#define RECORD_SHARD_SHIFT     24u
#define RECORD_SHARD_MASK      0xFFu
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
static ID3D12DescriptorHeap* g_null_views[2];
static u64 g_null_cpu[2];

static RecordTable* record_table_for_hash(D3D12_DESCRIPTOR_HEAP_TYPE type, u32 hash, u32* shard_out) {
    if (type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) {
        *shard_out = 0;
        return &g_sampler_records;
    }
    u32 shard = (hash >> RECORD_SHARD_SHIFT) & RECORD_SHARD_MASK;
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
    u32 shard = (u32)((id >> RECORD_SHARD_SHIFT) & RECORD_SHARD_MASK);
    *raw_id_out = id & ~((u64)RECORD_SHARD_MASK << RECORD_SHARD_SHIFT);
    return &g_resource_records[shard];
}

static D3D12_CPU_DESCRIPTOR_HANDLE record_descriptor(const RecordTable* t, u32 index) {
    return {t->cpu[index >> VIEW_RECORD_CHUNK_SHIFT] + (u64)(index & (VIEW_RECORD_CHUNK - 1)) * t->stride};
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
        ID3D12DescriptorHeap* heap = create_cpu_heap(t->type, VIEW_RECORD_CHUNK);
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

static void init_record_table(RecordTable* t, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    view_records_init(&t->records);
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
        u32 count = i == 0 ? NULL_RAW_VIEW + 1 : 1;
        g_null_views[i] = create_cpu_heap(k_types[i], count);
        if (!g_null_views[i])
            FATAL("cannot create the null descriptors");
        g_null_cpu[i] = g_null_views[i]->GetCPUDescriptorHandleForHeapStart().ptr;
        for (u32 at = 0; at < count; at++) {
            D3D12_CPU_DESCRIPTOR_HANDLE dest = {g_null_cpu[i] + (u64)at * g_desktop_stride[k_types[i]]};
            if (i == 0 && at == NULL_RAW_VIEW) {
                write_constant_buffer_view(0, 0, dest); // a buffer view of no memory: the null raw view
                continue;
            }
            u32 kind = at >= NULL_DIMENSIONS ? SHADOW_VIEW_UAV : SHADOW_VIEW_SRV;
            write_null_view(k_types[i], kind, at % NULL_DIMENSIONS, dest);
        }
    }
}

// What a live record keeps: a reference to the console resource and one to the desktop resource. False if
// the console resource is being destroyed (the title released it while making a view of it).
static bool hold_payload(const ViewKey& key) {
    if (key.keeper && !console_try_add_ref((void*)key.keeper))
        return false;
    if (key.resource && !(key.view & VIEW_KEY_PERMANENT_RES))
        ((ID3D12Resource*)key.resource)->AddRef();
    return true;
}

// `used`: GPU work may read the record's view, so the desktop resource goes once that is done. That covers
// work queues still hold back too: a list's tables are mirrored (marking their records used) under its
// queue's lock in the same call that gives it its submission number, held back or not, and gpu_retire waits
// for every number handed out.
static void drop_payload(const ViewKey& key, bool used) {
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

static void sb_push_release(ShowRecordBatch* sb, D3D12_DESCRIPTOR_HEAP_TYPE type, u64 old,
                            MirrorCounts* stats) {
    if (!old)
        return;
    if (sb) {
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
    if (stats) {
        stats->show_rel_calls++;
        stats->show_rel_refs++;
    }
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

static void flush_show_batch(ShowRecordBatch* sb, D3D12_DESCRIPTOR_HEAP_TYPE type, MirrorCounts* stats) {
    if (!sb || !sb->used_count)
        return;
    for (u32 i = 0; i < sb->used_count; i++) {
        u32 s = sb->used[i];
        u32 cnt = sb->count[s];
        if (cnt) {
            u64 old_raw;
            RecordTable* old_t = record_table_for_id(type, sb->id[s], &old_raw);
            view_records_release_n(&old_t->records, old_raw, cnt);
            if (stats) {
                stats->show_rel_calls++;
                stats->show_rel_refs += cnt;
            }
        }
        sb->count[s] = 0;
        sb->id[s] = 0;
    }
    sb->active = 0;
    sb->used_count = 0;
}

static void flush_pending_show(ConsoleDescriptorHeap* heap, PendingShowBatch* psb, ShowRecordBatch* sb,
                               MirrorCounts* stats) {
    if (!psb || !psb->count)
        return;
    u64 t0 = stats ? prof_now_qpc() : 0;
    u32 n = psb->count;
    // Phase 1: harvest displaced old refs from heap->shown into sb before acquiring new refs,
    // so both forward and backward reuse within this batch cancels with zero ViewRecord atomics.
    for (u32 i = 0; i < n; i++) {
        if (!psb->had_cur[i])
            continue;
        u64 old = (u64)InterlockedExchange64((volatile LONG64*)&heap->shown[psb->desktop_index[i]], 0);
        if (old)
            sb_push_release(sb, heap->desktop_type, old, stats);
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
        u32 xfer = sb ? sb_take_release(sb, id, cnt) : 0;
        if (stats && xfer)
            stats->show_xfer += xfer;
        u32 need = cnt - xfer;
        bool ok = true;
        if (need) {
            u64 raw_id;
            RecordTable* t = record_table_for_id(heap->desktop_type, id, &raw_id);
            ok = view_records_add_ref_n(&t->records, raw_id, need);
            if (ok && stats) {
                stats->show_add_calls++;
                stats->show_add += need;
            }
            if (!ok && xfer) {
                for (u32 r = 0; r < xfer; r++)
                    sb_push_release(sb, heap->desktop_type, id, stats);
            }
        }
        psb->agg_ok[s] = ok ? 1 : 0;
    }
    // Phase 3: publish non-zero new_ids into heap->shown (any rare concurrent displacement goes to sb).
    for (u32 i = 0; i < n; i++) {
        u64 id = psb->new_id[i];
        if (!id)
            continue;
        u32 d = psb->desktop_index[i];
        if (psb->agg_ok[psb->entry_slot[i]]) {
            u64 displaced = (u64)InterlockedExchange64((volatile LONG64*)&heap->shown[d], (LONG64)id);
            if (displaced)
                sb_push_release(sb, heap->desktop_type, displaced, stats);
        } else if (heap->native) {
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
    if (stats)
        stats->show_ticks += prof_now_qpc() - t0;
}

// Notes that shader-visible slot `desktop_index` now shows the view of record `id` (0: something else),
// keeping that record alive while it does (see ConsoleDescriptorHeap::shown).
static void show_record(ConsoleDescriptorHeap* heap, u32 desktop_index, u64 id,
                        ShowRecordBatch* sb = nullptr, MirrorCounts* stats = nullptr,
                        RecordTable* known_t = nullptr, u64 known_raw_id = 0) {
    if (!heap->shown) {
        if (!id) {
            if (stats)
                stats->show_skip++;
            return; // no record shown anywhere yet
        }
        volatile u64* shown = (volatile u64*)calloc(heap->visible_count, sizeof(u64));
        if (!shown)
            FATAL("out of memory tracking descriptors");
        if (InterlockedCompareExchangePointer((void* volatile*)&heap->shown, (void*)shown, nullptr))
            free((void*)shown); // another thread was first
    }
    if (desktop_index >= heap->visible_count)
        return;
    u64 cur = *(const volatile u64*)&heap->shown[desktop_index];
    if (cur == id) {
        if (stats)
            stats->show_skip++;
        return;
    }
    if (id) {
        bool transferred = sb && sb_take_release(sb, id, 1) != 0;
        if (transferred) {
            if (stats)
                stats->show_xfer++;
        } else {
            u64 raw_id;
            RecordTable* t;
            if (known_t) {
                t = known_t;
                raw_id = known_raw_id;
            } else {
                t = record_table_for_id(heap->desktop_type, id, &raw_id);
            }
            if (!view_records_add_ref(&t->records, raw_id))
                id = 0; // gone already: the slot shows a null view
            else if (stats) {
                stats->show_add_calls++;
                stats->show_add++;
            }
        }
    }
    u64 old = (u64)InterlockedExchange64((volatile LONG64*)&heap->shown[desktop_index], (LONG64)id);
    if (old)
        sb_push_release(sb, heap->desktop_type, old, stats);
}

static void queue_show_record(ConsoleDescriptorHeap* heap, u32 desktop_index, u64 id,
                              PendingShowBatch* psb, ShowRecordBatch* sb, MirrorCounts* stats,
                              RecordTable* known_t = nullptr, u64 known_raw_id = 0) {
    if (!psb) {
        show_record(heap, desktop_index, id, sb, stats, known_t, known_raw_id);
        return;
    }
    if (!heap->shown) {
        if (!id) {
            if (stats)
                stats->show_skip++;
            return;
        }
        volatile u64* shown = (volatile u64*)calloc(heap->visible_count, sizeof(u64));
        if (!shown)
            FATAL("out of memory tracking descriptors");
        if (InterlockedCompareExchangePointer((void* volatile*)&heap->shown, (void*)shown, nullptr))
            free((void*)shown);
    }
    if (desktop_index >= heap->visible_count)
        return;
    u64 cur = *(const volatile u64*)&heap->shown[desktop_index];
    if (cur == id) {
        if (stats)
            stats->show_skip++;
        return;
    }
    u32 idx = psb->count++;
    psb->desktop_index[idx] = desktop_index;
    psb->new_id[idx] = id;
    psb->had_cur[idx] = cur != 0 ? 1 : 0;
    if (psb->count == PENDING_SHOW_CAP)
        flush_pending_show(heap, psb, sb, stats);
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

bool console_descriptor_cpu_handle(const DescriptorSlot& slot, D3D12_CPU_DESCRIPTOR_HANDLE* out) {
    if (!has_records(slot.type)) {
        *out = slot.cpu;
        return true;
    }
    u32 type_word;
    u64 names;
    if (slot_marker(slot.heap, slot.console, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD)) {
        u64 raw_id;
        RecordTable* t = record_table_for_id(slot.type, names, &raw_id);
        const ViewRecord* r = view_records_use(&t->records, raw_id);
        *out = r ? record_descriptor(t, view_record_index(raw_id)) : null_descriptor(slot.type, type_word);
        return true;
    }
    *out = null_data_descriptor(slot.type);
    return true;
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
        if (slot_marker(dest.heap, dest.console + (u64)i * dest.heap->stride, &type_word, &names) &&
            (type_word & DESCRIPTOR_MARKER_RECORD)) {
            // The copy takes the record the copied marker names, keeping it alive while this slot names it.
            // If the destination already holds a reference to that exact live record, touch it and skip
            // add_ref + exchange + release.
            u64 prev = dest.heap->records ? *(const volatile u64*)&dest.heap->records[dest.index + i] : 0;
            u64 raw_id;
            RecordTable* t = record_table_for_id(dest.type, names, &raw_id);
            if (prev == names && names != 0 && view_records_use(&t->records, raw_id))
                continue;
            id = view_records_add_ref(&t->records, raw_id) ? names : 0;
        }
        set_record(dest.heap, dest.index + i, id);
    }
}

// Dead view records are released by a thread of their own (started with the heaps, running for the
// process), off the submitting threads; without it, submissions release a few rounds each.
static SRWLOCK g_desc_tick_lock = SRWLOCK_INIT;
static bool g_desc_tick_thread;

static void tick_record_table(ViewRecords* records, u64 now, u32 max_rounds, u32 budget_us, u64* budget_t0) {
    view_records_tick(records, now);
    if (!view_records_has_dead(records))
        return;
    if (budget_us && !*budget_t0)
        *budget_t0 = prof_now_qpc();
    u32 dead[64];
    for (u32 round = 0; !max_rounds || round < max_rounds; round++) {
        u32 n = view_records_take_dead(records, dead, ARRAY_COUNT(dead));
        if (!n)
            break;
        IUnknown* res_batch[64];
        u32 res_count = 0;
        for (u32 k = 0; k < n; k++) {
            const ViewKey& key = view_record_at(records, dead[k])->key;
            if (key.resource && !(key.view & VIEW_KEY_PERMANENT_RES))
                res_batch[res_count++] = (IUnknown*)key.resource;
        }
        if (res_count)
            gpu_retire_batch(res_batch, res_count);
        for (u32 k = 0; k < n; k++) {
            const ViewKey& key = view_record_at(records, dead[k])->key;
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
        tick_record_table(&g_resource_records[s].records, now, max_rounds, budget_us, &budget_t0);
        if (budget_us && budget_t0 && prof_qpc_to_us(prof_now_qpc() - budget_t0) >= budget_us)
            return;
    }
    tick_record_table(&g_sampler_records.records, now, max_rounds, budget_us, &budget_t0);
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
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* shadow = nullptr;
    HRESULT hr = gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                        D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                        nullptr, IID_PPV_ARGS(&shadow));
    if (SUCCEEDED(hr)) {
        hr = shadow->Map(0, nullptr, (void**)mapped);
        if (FAILED(hr)) {
            shadow->Release();
            shadow = nullptr;
        }
    }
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
static ID3D12Resource* create_shadow(u32 visible_count, u8** mapped, u64* gpu) {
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

// Writes dwords 4-7 of the shadow record of shader-visible slot `desktop_index` from the console slot: the
// title's own bytes after a buffer descriptor, which it may change without touching the descriptor (and so
// without changing the slot's view).
static void write_shadow_tail(ConsoleDescriptorHeap* heap, u32 desktop_index, const u8* console) {
    if (!heap->shadow_cpu)
        return;
    memcpy(heap->shadow_cpu + (u64)desktop_index * SHADER_SHADOW_RECORD_BYTES + DESCRIPTOR_MARKER_BYTES,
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

static bool mirror_native_constant_buffer(ConsoleDescriptorHeap* heap, u32 desktop_index, const u8* console,
                                          u64 address, u64 records, u32 generation,
                                          PendingShowBatch* psb = nullptr, ShowRecordBatch* sb = nullptr,
                                          MirrorCounts* stats = nullptr, WindowCache* wc = nullptr) {
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[desktop_index] : nullptr;
    u64 t0, t1;
    memcpy(&t0, console + 16, 8);
    memcpy(&t1, console + 24, 8);
    if (seen && seen->generation == generation && seen->address == address && seen->records == records) {
        // The slot holds this view (other writes of the slot reset `seen`); write WC shadow tail only on change.
        if (seen->tail[0] != t0 || seen->tail[1] != t1) {
            write_shadow_tail(heap, desktop_index, console);
            seen->tail[0] = t0;
            seen->tail[1] = t1;
            return true;
        }
        return false;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dst = {heap->visible_cpu_start + (u64)desktop_index * heap->desktop_stride};
    // Titles leave constant buffer descriptors naming no memory in slots no program reads (small numbers, all
    // ones as the address): read, such a buffer is unmapped memory, which reads zeros. A null view reads so.
    u64 bytes = records * 16;
    GpuAddress w;
    bool have_window = false;
    if (address && bytes && gpu_page_tables_is_window(address, bytes)) {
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
                        have_window = true;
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
                if (stats)
                    stats->wc_miss++;
                u64 wbase = 0, wend = 0;
                u32 gen_before = gpu_window_generation();
                if (gpu_window_find_span(address, &w, &wbase, &wend)) {
                    u32 slot_idx = wc->count < WINDOW_CACHE_ENTRIES
                                       ? wc->count++
                                       : (wc->evict++ & (WINDOW_CACHE_ENTRIES - 1));
                    if (wc->entries[slot_idx].buffer)
                        wc->entries[slot_idx].buffer->Release();
                    WindowCacheEntry ne = {};
                    ne.base = wbase;
                    ne.end = wend;
                    ne.buffer_offset = w.offset - (address - wbase);
                    ne.desktop_address = w.desktop_address - (address - wbase);
                    ne.buffer = w.buffer;
                    ne.gen = (gen_before == generation && gpu_window_generation() == generation) ? generation : 0;
                    wc->entries[slot_idx] = ne;
                    if (slot_idx > 0) {
                        WindowCacheEntry tmp = wc->entries[slot_idx];
                        wc->entries[slot_idx] = wc->entries[0];
                        wc->entries[0] = tmp;
                    }
                    have_window = bytes <= w.available;
                }
            }
        } else if (gpu_window_find(address, &w) && bytes <= w.available) {
            have_window = true;
        }
    }
    if (have_window) {
        write_constant_buffer_view_translated(address, bytes, w, dst);
    } else {
        u64 viewed = address;
        if (address && records && !graphics_memory(address, bytes)) {
            LOG_W_ONCE("d3d12", "a constant buffer descriptor the title wrote names 0x%llx+0x%llx, which isn't "
                                "graphics memory: it reads zeros (logged once)",
                       (unsigned long long)address, (unsigned long long)bytes);
            viewed = 0;
        }
        write_constant_buffer_view(viewed, bytes, dst);
    }
    write_shadow(heap, desktop_index, console, nullptr);
    queue_show_record(heap, desktop_index, 0, psb, sb, stats);
    if (seen) {
        seen->address = address;
        seen->records = records;
        seen->tail[0] = t0;
        seen->tail[1] = t1;
        seen->generation = generation;
        seen->epoch = 0;
    }
    return true;
}

// What NativeView::records holds for a slot holding a view record's view (with the id as the address):
// no constant buffer or buffer view key has every bit set.
#define SEEN_RECORD ~0ull
// What NativeView::records holds for a slot left a null view because it holds nothing we know as a
// descriptor (with slot_fingerprint of its bytes as the address): constant buffer views count records in 32
// bits, so none has this many.
#define SEEN_DATA (~0ull - 1)

// A slot naming a view record (the view was made there, or the slot is a copy) takes the record's view: the
// view made then, whatever the slot it was made in holds since. A record no longer alive (no slot held it
// and no copy was mirrored for a while) leaves a null view of the same kind, and a null view's shadow record.
// Records never change while they live, so a shader-visible slot that holds one's view keeps it until the
// slot is written otherwise: noted per slot of resource heaps like constant buffer views.
static void flush_copy_batch(DescriptorCopyBatch* b, D3D12_DESCRIPTOR_HEAP_TYPE type, MirrorCounts* stats) {
    if (!b || !b->count)
        return;
    u64 t0 = stats ? prof_now_qpc() : 0;
    if (b->count == 1) {
        gpu_device()->CopyDescriptorsSimple(1, b->dst[0], b->src[0], type);
    } else {
        u32 stride = g_desktop_stride[type];
        D3D12_CPU_DESCRIPTOR_HANDLE dst_s[COPY_BATCH_CAP], src_s[COPY_BATCH_CAP];
        UINT dst_n[COPY_BATCH_CAP], src_n[COPY_BATCH_CAP];
        u32 dc = 0, sc = 0;
        for (u32 i = 0; i < b->count; i++) {
            if (dc && b->dst[i].ptr == dst_s[dc - 1].ptr + (u64)dst_n[dc - 1] * stride) {
                dst_n[dc - 1]++;
            } else {
                dst_s[dc] = b->dst[i];
                dst_n[dc++] = 1;
            }
            if (sc && b->src[i].ptr == src_s[sc - 1].ptr + (u64)src_n[sc - 1] * stride) {
                src_n[sc - 1]++;
            } else {
                src_s[sc] = b->src[i];
                src_n[sc++] = 1;
            }
        }
        if (dc == 1 && sc == 1)
            gpu_device()->CopyDescriptorsSimple(b->count, dst_s[0], src_s[0], type);
        else
            gpu_device()->CopyDescriptors(dc, dst_s, dst_n, sc, src_s, src_n, type);
    }
    MemoryBarrier();
    for (u32 i = 0; i < b->count; i++) {
        ConsoleDescriptorHeap::NativeView* seen = b->seen[i];
        if (seen && *(volatile u64*)&seen->address != b->noted[i])
            *(volatile u32*)&seen->generation = 0;
    }
    b->count = 0;
    if (stats)
        stats->copy_ticks += prof_now_qpc() - t0;
}

// Queues a copy into the slot whose note is `seen`, which the caller sets to name `noted` right after.
static void push_copy_batch(DescriptorCopyBatch* b, D3D12_DESCRIPTOR_HEAP_TYPE type,
                            D3D12_CPU_DESCRIPTOR_HANDLE dst, D3D12_CPU_DESCRIPTOR_HANDLE src,
                            ConsoleDescriptorHeap::NativeView* seen = nullptr, u64 noted = 0,
                            MirrorCounts* stats = nullptr) {
    if (!b) {
        gpu_device()->CopyDescriptorsSimple(1, dst, src, type);
        return;
    }
    b->dst[b->count] = dst;
    b->src[b->count] = src;
    b->seen[b->count] = seen;
    b->noted[b->count] = noted;
    b->count++;
    if (b->count == ARRAY_COUNT(b->dst))
        flush_copy_batch(b, type, stats);
}

static bool mirror_record_view(ConsoleDescriptorHeap* heap, u32 slot, u32 desktop_index, const u8* console,
                               u32 type_word, u64 id, DescriptorCopyBatch* batch,
                               PendingShowBatch* psb = nullptr, ShowRecordBatch* sb = nullptr,
                               MirrorCounts* stats = nullptr) {
    u64 raw_id;
    RecordTable* t = record_table_for_id(heap->desktop_type, id, &raw_id);
    u32 rec_epoch = *(const volatile u32*)&t->records.epoch;
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[desktop_index] : nullptr;
    bool same = seen && seen->generation && seen->address == id && seen->records == SEEN_RECORD;
    if (same && rec_epoch != 0 && seen->epoch != 0 && (u32)(rec_epoch - seen->epoch) < 4u) {
        // Touched within the last 4 epochs (<=1.0 s; grace is 16 epochs = 4.0 s): guaranteed live, skip ViewRecord lookup.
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
    D3D12_CPU_DESCRIPTOR_HANDLE dst = {heap->visible_cpu_start + (u64)desktop_index * heap->desktop_stride};
    if (r) {
        push_copy_batch(batch, heap->desktop_type, dst, record_descriptor(t, view_record_index(raw_id)), seen, id,
                        stats);
        write_shadow(heap, desktop_index, console, r->key.bits);
    } else {
        LOG_W_ONCE(
            "d3d12",
            "descriptor slot %u of a table copies a view (type word 0x%x) gone since (0x%llx): null view",
            slot, type_word, id);
        push_copy_batch(batch, heap->desktop_type, dst, null_descriptor(heap->desktop_type, type_word), seen, id,
                        stats);
        write_shadow(heap, desktop_index, console, nullptr);
    }
    queue_show_record(heap, desktop_index, r ? id : 0, psb, sb, stats, r ? t : nullptr, r ? raw_id : 0);
    if (seen) {
        seen->address = id;
        seen->records = SEEN_RECORD;
        if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE)
            memcpy(seen->tail, console + 16, 16);
        seen->generation = r ? 1 : 0; // a null view is written again, the record may be named anew
        seen->epoch = r ? rec_epoch : 0;
    }
    return true;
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
static u64 slot_fingerprint(const u8* console) {
    u64 q[CONSOLE_DESCRIPTOR_SIZE_RESOURCE / 8];
    memcpy(q, console, sizeof(q));
    if ((q[0] | q[1] | q[2] | q[3]) == 0)
        return k_zero_slot_fp;
    u64 h = 0x9E3779B97F4A7C15ull;
    for (u32 i = 0; i < ARRAY_COUNT(q); i++) {
        h = (h ^ q[i]) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    }
    return h;
}

// A slot holding nothing we know as a descriptor: a null view (written once while the slot keeps holding
// such bytes), and its bytes in the shadow (written when they change). Titles keep data in table slots and
// leave slots zeroed; a descriptor the title put together itself in a form we don't decode reads as null
// too, which the warning points out.
static bool mirror_data_slot(ConsoleDescriptorHeap* heap, u32 slot, u32 desktop_index, const u8* console,
                             DescriptorCopyBatch* batch = nullptr, PendingShowBatch* psb = nullptr,
                             ShowRecordBatch* sb = nullptr, MirrorCounts* stats = nullptr) {
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[desktop_index] : nullptr;
    u64 fingerprint = heap->shadow_cpu ? slot_fingerprint(console) : 0; // sampler heaps have no shadow
    bool null_view = seen && seen->generation && seen->records == SEEN_DATA;
    if (null_view && seen->address == fingerprint)
        return false;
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
        push_copy_batch(batch, heap->desktop_type, dst, null_data_descriptor(heap->desktop_type), seen,
                        fingerprint, stats);
    }
    write_shadow(heap, desktop_index, console, nullptr);
    queue_show_record(heap, desktop_index, 0, psb, sb, stats);
    if (seen) {
        seen->address = fingerprint;
        seen->records = SEEN_DATA;
        seen->generation = 1;
        seen->epoch = 0;
    }
    return true;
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
    bool is_miss = false;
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
                    if (pr->generation == prev_gen && pr->state == VIEW_RECORD_LIVE &&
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
        u32 rec_index;
        raw_id = view_records_acquire(&t->records, key, hash, &rec_index);
        if (!raw_id && rec_index != VIEW_RECORD_NONE) {
            is_miss = true;
            if (record_chunk_ready(t, rec_index) && hold_payload(key)) {
                // Made before the record can be found: whoever finds it copies a finished view.
                write_record_view(key, record_descriptor(t, rec_index));
                bool fresh;
                raw_id = view_records_insert(&t->records, rec_index, key, hash, &fresh);
                if (!fresh)
                    drop_payload(key, false);
            } else {
                view_records_unreserve(&t->records, rec_index);
            }
        }
        id = encode_record_id(slot.type, shard, raw_id);
        if (!id) {
            LOG_E_ONCE("d3d12", "no view record for a view (heap type %d, type word 0x%x): writing null views",
                       slot.type, key.type_word);
        }
    }
    u64 t1 = t0 ? prof_now_qpc() : 0;
    if (t0) {
        prof_add_view_sub(2, t1 - t0);
        prof_add_view_sub(is_miss ? 5 : 4, t1 - t0);
    }
    u32 rec_epoch = *(const volatile u32*)&t->records.epoch;
    D3D12_CPU_DESCRIPTOR_HANDLE src_desc =
        raw_id ? record_descriptor(t, view_record_index(raw_id)) : null_descriptor(slot.type, key.type_word);
    struct {
        u32 magic;
        u32 type;
        u64 id;
    } marker = {DESCRIPTOR_MARKER_MAGIC, key.type_word, id};
    console_descriptor_write_bytes(heap, slot.console, &marker, sizeof(marker));
    if (!reused_slot && has_records(slot.type) && (heap->records || id)) {
        u64 old = (u64)InterlockedExchange64((volatile LONG64*)&heap_records(heap)[index], (LONG64)id);
        if (old) {
            u64 old_raw;
            RecordTable* old_t = record_table_for_id(slot.type, old, &old_raw);
            view_records_release(&old_t->records, old_raw);
        }
    }
    if (slot.visible_cpu.ptr) {
        ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[index] : nullptr;
        bool same_vis = id != 0 && seen && seen->generation && seen->records == SEEN_RECORD && seen->address == id;
        if (!same_vis) {
            gpu_device()->CopyDescriptorsSimple(1, slot.visible_cpu, src_desc, slot.type);
            show_record(heap, index, id, nullptr, nullptr, id ? t : nullptr, id ? raw_id : 0);
            if (heap->shadow_cpu)
                write_shadow(heap, index, slot.console, id ? key.bits : nullptr);
            if (seen) {
                seen->address = id;
                seen->records = SEEN_RECORD;
                if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE)
                    memcpy(seen->tail, slot.console + 16, 16);
                seen->generation = id ? 1 : 0;
                seen->epoch = id ? rec_epoch : 0;
            }
        } else {
            seen->epoch = rec_epoch;
            if (heap->shadow_cpu && !(key.type_word & DESCRIPTOR_MARKER_IMAGE)) {
                u64 tail0, tail1;
                memcpy(&tail0, slot.console + 16, 8);
                memcpy(&tail1, slot.console + 24, 8);
                if (seen->tail[0] != tail0 || seen->tail[1] != tail1) {
                    write_shadow_tail(heap, index, slot.console);
                    seen->tail[0] = tail0;
                    seen->tail[1] = tail1;
                }
            }
        }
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
    console_descriptor_write_bytes(heap, slot.console, native, sizeof(native));
    if (has_records(slot.type))
        set_record(heap, index, 0);
    if (!slot.visible_cpu.ptr)
        return;
    u32 window_gen = gpu_window_generation();
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[index] : nullptr;
    if (seen && seen->generation == window_gen && seen->address == masked_addr &&
        seen->records == masked_recs) {
        if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE) {
            u64 t0, t1;
            memcpy(&t0, slot.console + 16, 8);
            memcpy(&t1, slot.console + 24, 8);
            if (seen->tail[0] != t0 || seen->tail[1] != t1) {
                write_shadow_tail(heap, index, slot.console);
                seen->tail[0] = t0;
                seen->tail[1] = t1;
            }
        }
        return;
    }
    if (cbv_addr != 0 && cbv_addr == masked_addr && cbv_size == masked_recs * 16) {
        GpuAddress w;
        if (cbv_size && gpu_page_tables_is_window(cbv_addr, cbv_size) && gpu_window_find(cbv_addr, &w) &&
            cbv_size <= w.available)
            write_constant_buffer_view_translated(cbv_addr, cbv_size, w, slot.visible_cpu);
        else
            write_constant_buffer_view(cbv_addr, cbv_size, slot.visible_cpu);
        write_shadow(heap, index, slot.console, nullptr);
        show_record(heap, index, 0);
        if (seen) {
            seen->address = masked_addr;
            seen->records = masked_recs;
            if (heap->stride >= CONSOLE_DESCRIPTOR_SIZE_RESOURCE)
                memcpy(seen->tail, slot.console + 16, 16);
            seen->generation = window_gen;
            seen->epoch = 0;
        }
    } else {
        if (seen) {
            seen->generation = 0;
            seen->epoch = 0;
        }
        mirror_native_constant_buffer(heap, index, slot.console, masked_addr, masked_recs, window_gen);
    }
}

void console_descriptor_publish(const DescriptorSlot& slot, u32 count) {
    if (!slot.visible_cpu.ptr || !count)
        return;
    ConsoleDescriptorHeap* heap = slot.heap;
    u32 window_gen = gpu_window_generation();
    if (count == 1) {
        u32 index = slot.index;
        const u8* console = slot.console;
        u32 type_word;
        u64 names, address, size;
        if (slot_marker(heap, console, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD)) {
            mirror_record_view(heap, index, index, console, type_word, names, nullptr);
            return;
        }
        if (native_constant_buffer(heap, console, &address, &size)) {
            mirror_native_constant_buffer(heap, index, console, address, size, window_gen);
            return;
        }
        mirror_data_slot(heap, index, index, console);
        return;
    }
    DescriptorCopyBatch batch = {};
    WindowCache wc = {};
    // Published slots keep their index in the shader-visible heap (see console_descriptor_slots).
    for (u32 i = 0; i < count; i++) {
        u32 index = slot.index + i;
        const u8* console = slot.console + (u64)i * heap->stride;
        u32 type_word;
        u64 names, address, size;
        if (slot_marker(heap, console, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD)) {
            mirror_record_view(heap, index, index, console, type_word, names, &batch);
        } else if (native_constant_buffer(heap, console, &address, &size)) {
            mirror_native_constant_buffer(heap, index, console, address, size, window_gen, nullptr, nullptr,
                                          nullptr, &wc);
        } else {
            mirror_data_slot(heap, index, index, console, &batch);
        }
    }
    window_cache_reset(&wc);
    flush_copy_batch(&batch, slot.type);
}

// Mirrors console slot `i` (its bytes copied to `console`) into shader-visible slot `d`.
static bool mirror_slot(ConsoleDescriptorHeap* heap, u32 i, u32 d, const u8* console, u32 window_gen,
                        DescriptorCopyBatch* batch, MirrorCounts* stats = nullptr,
                        PendingShowBatch* psb = nullptr, ShowRecordBatch* sb = nullptr,
                        WindowCache* wc = nullptr) {
    u32 type_word;
    u64 names, address, records;
    if (native_constant_buffer(heap, console, &address, &records)) {
        bool w = mirror_native_constant_buffer(heap, d, console, address, records, window_gen, psb, sb, stats, wc);
        if (stats && w) {
            stats->changed++;
            stats->cbv++;
        }
        return w;
    } else if (slot_marker(heap, console, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD)) {
        bool w = mirror_record_view(heap, i, d, console, type_word, names, batch, psb, sb, stats);
        if (stats && w) {
            stats->changed++;
            stats->rec++;
        }
        return w;
    } else {
        bool w = mirror_data_slot(heap, i, d, console, batch, psb, sb, stats);
        if (stats && w) {
            stats->changed++;
            stats->data++;
        }
        return w;
    }
}

bool console_descriptor_target(const ConsoleDescriptorHeap* heap, u32 slot, u64* address, char* kind) {
    if (heap->desktop_type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || slot >= heap->desc.NumDescriptors)
        return false;
    u8 console[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
    memcpy(console, heap->memory + (u64)slot * heap->stride, sizeof(console));
    u32 type_word;
    u64 names, records;
    if (native_constant_buffer(heap, console, address, &records)) {
        *kind = 'c';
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
                         MirrorCounts* stats, DescriptorCopyBatch* copy_batch, PendingShowBatch* psb,
                         ShowRecordBatch* sb, WindowCache* wc) {
    if (!heap->visible || first >= heap->desc.NumDescriptors || desktop_first >= heap->visible_count)
        return;
    if (count > heap->desc.NumDescriptors - first)
        count = heap->desc.NumDescriptors - first;
    if (count > heap->visible_count - desktop_first)
        count = heap->visible_count - desktop_first;
    if (stats)
        stats->scanned += count;
    // Mirrored from a copy of each slot, compared with the slot after its view is written: shader-visible
    // slots are shared, tables may reach slots other title threads are filling meanwhile (past what the
    // table's own ranges cover), and another thread may mirror the slot's new bytes before this one writes
    // the view of its older ones. A slot that changed is mirrored again, so the last view written is of
    // bytes the slot held after the other thread's. One still being written keeps changing: a few rounds,
    // then the next mirror of it catches up.
    u32 bytes = heap->stride < CONSOLE_DESCRIPTOR_SIZE_RESOURCE ? heap->stride
                                                                 : CONSOLE_DESCRIPTOR_SIZE_RESOURCE;
    u32 window_gen = gpu_window_generation();
    const bool fast_res = heap->stride == CONSOLE_DESCRIPTOR_SIZE_RESOURCE && heap->native != nullptr &&
                          heap->shadow_cpu != nullptr;
    DescriptorCopyBatch local_batch;
    if (!copy_batch)
        local_batch.count = 0;
    DescriptorCopyBatch* use_batch = copy_batch ? copy_batch : &local_batch;
    WindowCache local_wc = {};
    WindowCache* use_wc = wc ? wc : &local_wc;
    for (u32 k = 0; k < count; k++) {
        u32 i = first + k, d = desktop_first + k;
        const u8* live = heap->memory + (u64)i * heap->stride;
        u64 q[4];
        if (fast_res) {
            memcpy(q, live, 32);
            ConsoleDescriptorHeap::NativeView* seen = &heap->native[d];
            if ((q[0] | q[1] | q[2] | q[3]) == 0) {
                if (seen->generation && seen->records == SEEN_DATA && seen->address == k_zero_slot_fp)
                    continue;
            } else if ((u32)q[0] == DESCRIPTOR_MARKER_MAGIC) {
                u32 tw = (u32)(q[0] >> 32);
                if ((tw & 0xFF) == (u32)heap->desktop_type && (tw & DESCRIPTOR_MARKER_RECORD) &&
                    seen->generation && seen->records == SEEN_RECORD && seen->address == q[1]) {
                    u32 shard = (u32)((q[1] >> RECORD_SHARD_SHIFT) & RECORD_SHARD_MASK);
                    u32 rec_epoch = *(const volatile u32*)&g_resource_records[shard].records.epoch;
                    if (rec_epoch != 0 && seen->epoch != 0 && (u32)(rec_epoch - seen->epoch) < 4u &&
                        ((tw & DESCRIPTOR_MARKER_IMAGE) || (seen->tail[0] == q[2] && seen->tail[1] == q[3])))
                        continue;
                }
            } else if ((q[0] >> 48) == NATIVE_CBV_STRIDE_BITS && (q[1] >> 32) == NATIVE_CBV_FORMAT_BITS) {
                if (seen->generation == window_gen && seen->address == (q[0] & NATIVE_CBV_ADDRESS_MASK) &&
                    seen->records == (u32)q[1] && seen->tail[0] == q[2] && seen->tail[1] == q[3])
                    continue;
            }
        }
        for (u32 round = 0; round < 4; round++) {
            u8 console[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
            if (fast_res && round == 0)
                memcpy(console, q, 32);
            else
                memcpy(console, live, bytes);
            bool did_write = mirror_slot(heap, i, d, console, window_gen, use_batch, stats, psb, sb, use_wc);
            if (!did_write || memcmp(console, live, bytes) == 0)
                break;
            flush_copy_batch(use_batch, heap->desktop_type, stats);
            flush_pending_show(heap, psb, sb, stats);
        }
    }
    if (!copy_batch)
        flush_copy_batch(&local_batch, heap->desktop_type, stats);
    if (!wc)
        window_cache_reset(&local_wc);
}

void console_descriptor_mirror(ConsoleDescriptorHeap* heap, u32 first, u32 count, u32 desktop_first) {
    if (count >= 16) {
        DescriptorCopyBatch copy_batch = {};
        PendingShowBatch psb = {};
        ShowRecordBatch sb = {};
        WindowCache wc = {};
        mirror_range(heap, first, count, desktop_first, nullptr, &copy_batch, &psb, &sb, &wc);
        flush_copy_batch(&copy_batch, heap->desktop_type);
        flush_pending_show(heap, &psb, &sb);
        flush_show_batch(&sb, heap->desktop_type, nullptr);
        window_cache_reset(&wc);
    } else {
        mirror_range(heap, first, count, desktop_first, nullptr, nullptr, nullptr, nullptr, nullptr);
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

u32 console_descriptor_place(ConsoleDescriptorHeap* heap, ConsoleCommandAllocator* allocator, u32 first,
                             u32 count) {
    if (!heap->visible || first >= heap->desc.NumDescriptors)
        return ~0u;
    if (count > heap->desc.NumDescriptors - first)
        count = heap->desc.NumDescriptors - first;
    if (first + count <= heap->identity_count)
        return first;
    if (count == 0 || !allocator || !heap->relocation_owned)
        return ~0u;
    // Room in a run the allocator owns in this heap (one recording at a time uses an allocator).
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
    u32 blocks = (count + RELOCATION_BLOCK - 1) / RELOCATION_BLOCK;
    u32 block = relocation_take_blocks(heap, blocks);
    if (block == ~0u) {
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

void console_allocator_release_relocations(ConsoleCommandAllocator* allocator) {
    for (u32 i = 0; i < allocator->relocation_run_count; i++) {
        ConsoleCommandAllocator::RelocationRun& r = allocator->relocation_runs[i];
        relocation_give_blocks(r.heap, (r.first - r.heap->relocation_first) / RELOCATION_BLOCK,
                               r.count / RELOCATION_BLOCK);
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
    free(heap->native);
    free(heap->relocation_owned);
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

// --- one-shot buffer residency audit (called from --gpu-timings) -------------------------------------

#define RESIDENCY_MAX_BUCKETS 512u

struct ResidencyBucket {
    u64 bucket_va;
    u64 sample_va;
    u32 srv_cnt;
    u32 uav_cnt;
    u64 srv_bytes;
    u64 uav_bytes;
    u64 range_base;
    u64 range_size;
    u32 flags;
};

struct NativeCbvEntry {
    u64 address;
    u64 bytes;
};

static int compare_residency_bucket_desc(const void* a, const void* b) {
    const ResidencyBucket* ba = (const ResidencyBucket*)a;
    const ResidencyBucket* bb = (const ResidencyBucket*)b;
    u64 ca = (u64)ba->srv_cnt + ba->uav_cnt;
    u64 cb = (u64)bb->srv_cnt + bb->uav_cnt;
    if (ca != cb)
        return ca > cb ? -1 : 1;
    u64 sa = ba->srv_bytes + ba->uav_bytes;
    u64 sb = bb->srv_bytes + bb->uav_bytes;
    return sa > sb ? -1 : sa < sb ? 1 : 0;
}

static int compare_residency_bucket_bytes_desc(const void* a, const void* b) {
    const ResidencyBucket* ba = (const ResidencyBucket*)a;
    const ResidencyBucket* bb = (const ResidencyBucket*)b;
    u64 sa = ba->srv_bytes + ba->uav_bytes;
    u64 sb = bb->srv_bytes + bb->uav_bytes;
    if (sa != sb)
        return sa > sb ? -1 : 1;
    u64 ca = (u64)ba->srv_cnt + ba->uav_cnt;
    u64 cb = (u64)bb->srv_cnt + bb->uav_cnt;
    return ca > cb ? -1 : ca < cb ? 1 : 0;
}

static int compare_residency_bucket_uav_desc(const void* a, const void* b) {
    const ResidencyBucket* ba = (const ResidencyBucket*)a;
    const ResidencyBucket* bb = (const ResidencyBucket*)b;
    if (ba->uav_bytes != bb->uav_bytes)
        return ba->uav_bytes > bb->uav_bytes ? -1 : 1;
    return ba->uav_cnt > bb->uav_cnt ? -1 : ba->uav_cnt < bb->uav_cnt ? 1 : 0;
}

static void add_residency_bucket(ResidencyBucket* buckets, u32* count, u64 base, bool gpu_writes, u64 bytes) {
    u64 bva = base & ~0x3FFFFFFull; // 64 MiB VA bucket
    u32 idx = *count;
    for (u32 i = 0; i < *count; i++) {
        if (buckets[i].bucket_va == bva) {
            idx = i;
            break;
        }
    }
    if (idx == *count) {
        if (*count >= RESIDENCY_MAX_BUCKETS)
            return;
        buckets[idx] = {};
        buckets[idx].bucket_va = bva;
        buckets[idx].sample_va = base;
        (*count)++;
    }
    if (gpu_writes) {
        buckets[idx].uav_cnt++;
        buckets[idx].uav_bytes += bytes;
    } else {
        buckets[idx].srv_cnt++;
        buckets[idx].srv_bytes += bytes;
    }
}

static void fill_bucket_ranges(ResidencyBucket* buckets, u32 count, int (*cmp)(const void*, const void*)) {
    for (u32 i = 0; i < count; i++) {
        MemRange mr = {};
        if (buckets[i].sample_va && mem_query_range((const void*)buckets[i].sample_va, &mr)) {
            buckets[i].range_base = (u64)mr.base;
            buckets[i].range_size = mr.size;
            buckets[i].flags = mr.flags;
        }
    }
    if (count > 1 && cmp)
        qsort(buckets, count, sizeof(ResidencyBucket), cmp);
}

static void print_residency_buckets(FILE* f, const char* title, const ResidencyBucket* buckets, u32 count, u32 max_rows) {
    if (!buckets || !count)
        return;
    fprintf(f, "\n  %s:\n", title);
    fprintf(f, "    #  BucketVA         SRVs   UAVs   SRV_MiB   UAV_MiB  RangeBase        RangeMiB  Flags\n");
    u32 lim = count < max_rows ? count : max_rows;
    for (u32 i = 0; i < lim; i++) {
        const ResidencyBucket& b = buckets[i];
        fprintf(f, "   %2u  %016llx %5u %6u %9.1f %9.1f  %016llx %8.1f  0x%x\n", i + 1,
                (unsigned long long)b.bucket_va, b.srv_cnt, b.uav_cnt,
                (f64)b.srv_bytes / (1024.0 * 1024.0), (f64)b.uav_bytes / (1024.0 * 1024.0),
                (unsigned long long)b.range_base, (f64)b.range_size / (1024.0 * 1024.0), b.flags);
    }
}

static void dump_descriptor_residency(FILE* f) {
    if (!f)
        return;

    struct Totals {
        u32 srv_l0, srv_l1, uav_l0, uav_l1;
        u32 srv_l0_unb, srv_l1_unb, uav_l0_unb, uav_l1_unb;
        u64 srv_l0_b, srv_l1_b, uav_l0_b, uav_l1_b;
    } all = {}, hot = {};

    ResidencyBucket* all_l0_buckets = (ResidencyBucket*)calloc(RESIDENCY_MAX_BUCKETS, sizeof(ResidencyBucket));
    ResidencyBucket* all_l0_uav_buckets = (ResidencyBucket*)calloc(RESIDENCY_MAX_BUCKETS, sizeof(ResidencyBucket));
    ResidencyBucket* all_l1_buckets = (ResidencyBucket*)calloc(RESIDENCY_MAX_BUCKETS, sizeof(ResidencyBucket));
    ResidencyBucket* l0_buckets = (ResidencyBucket*)calloc(RESIDENCY_MAX_BUCKETS, sizeof(ResidencyBucket));
    ResidencyBucket* l1_buckets = (ResidencyBucket*)calloc(RESIDENCY_MAX_BUCKETS, sizeof(ResidencyBucket));
    u32 all_l0_cnt = 0, all_l0_uav_cnt = 0, all_l1_cnt = 0, l0_cnt = 0, l1_cnt = 0;

    for (u32 s = 0; s < RESOURCE_RECORD_SHARDS; s++) {
        ViewRecords& vr = g_resource_records[s].records;
        AcquireSRWLockShared(&vr.lock);
        u32 cur_epoch = vr.epoch;
        u32 rec_count = vr.count;
        for (u32 i = 0; i < rec_count; i++) {
            const ViewRecord* chunk = vr.chunks[i >> VIEW_RECORD_CHUNK_SHIFT];
            if (!chunk)
                continue;
            const ViewRecord& r = chunk[i & (VIEW_RECORD_CHUNK - 1)];
            if (r.state != VIEW_RECORD_LIVE || !r.key.resource ||
                (r.key.type_word & DESCRIPTOR_MARKER_IMAGE))
                continue;
            bool is_l1 = (r.key.view & VIEW_KEY_PERMANENT_RES) != 0;
            bool gpu_writes = !(r.key.type_word & DESCRIPTOR_MARKER_READ_ONLY);
            bool is_hot = (cur_epoch >= r.used) && ((cur_epoch - r.used) <= 8u);
            u64 base = ((u64)(r.key.bits[1] & 0xFFFFu) << 32) | r.key.bits[0];
            u32 stride = (r.key.bits[1] >> 16) & 0x3FFFu;
            u32 num_rec = r.key.bits[2];
            bool unbounded = (num_rec == 0xFFFFFFFFu);
            u64 bytes = unbounded ? 0ull : (stride ? (u64)stride * num_rec : (u64)num_rec);
            if (bytes > MiB(512))
                bytes = MiB(512);

            auto accum = [&](Totals& t) {
                if (gpu_writes) {
                    if (is_l1) {
                        t.uav_l1++;
                        t.uav_l1_b += bytes;
                        if (unbounded)
                            t.uav_l1_unb++;
                    } else {
                        t.uav_l0++;
                        t.uav_l0_b += bytes;
                        if (unbounded)
                            t.uav_l0_unb++;
                    }
                } else {
                    if (is_l1) {
                        t.srv_l1++;
                        t.srv_l1_b += bytes;
                        if (unbounded)
                            t.srv_l1_unb++;
                    } else {
                        t.srv_l0++;
                        t.srv_l0_b += bytes;
                        if (unbounded)
                            t.srv_l0_unb++;
                    }
                }
            };
            accum(all);
            if (is_l1) {
                if (all_l1_buckets)
                    add_residency_bucket(all_l1_buckets, &all_l1_cnt, base, gpu_writes, bytes);
            } else {
                if (all_l0_buckets)
                    add_residency_bucket(all_l0_buckets, &all_l0_cnt, base, gpu_writes, bytes);
                if (gpu_writes && all_l0_uav_buckets)
                    add_residency_bucket(all_l0_uav_buckets, &all_l0_uav_cnt, base, true, bytes);
            }
            if (is_hot) {
                accum(hot);
                if (is_l1 && l1_buckets)
                    add_residency_bucket(l1_buckets, &l1_cnt, base, gpu_writes, bytes);
                else if (!is_l1 && l0_buckets)
                    add_residency_bucket(l0_buckets, &l0_cnt, base, gpu_writes, bytes);
            }
        }
        ReleaseSRWLockShared(&vr.lock);
    }

    if (all_l0_buckets)
        fill_bucket_ranges(all_l0_buckets, all_l0_cnt, compare_residency_bucket_bytes_desc);
    if (all_l0_uav_buckets)
        fill_bucket_ranges(all_l0_uav_buckets, all_l0_uav_cnt, compare_residency_bucket_uav_desc);
    if (all_l1_buckets)
        fill_bucket_ranges(all_l1_buckets, all_l1_cnt, compare_residency_bucket_bytes_desc);
    if (l0_buckets)
        fill_bucket_ranges(l0_buckets, l0_cnt, compare_residency_bucket_desc);
    if (l1_buckets)
        fill_bucket_ranges(l1_buckets, l1_cnt, compare_residency_bucket_desc);

    fprintf(f, "\n=== 7. BUFFER VIEW RESIDENCY (L0 PCIe gpu_window vs L1 GDDR6 page_tables) ===\n");
    auto print_tot = [&](const char* label, const Totals& t) {
        u32 srv_tot = t.srv_l0 + t.srv_l1;
        u32 uav_tot = t.uav_l0 + t.uav_l1;
        fprintf(f,
                "  %-10s SRV: L0=%6u (%.1f%%, %.1f MiB, unb=%u) | L1=%6u (%.1f%%, %.1f MiB, unb=%u)\n"
                "  %-10s UAV: L0=%6u (%.1f%%, %.1f MiB, unb=%u) | L1=%6u (%.1f%%, %.1f MiB, unb=%u)\n",
                label, t.srv_l0, srv_tot ? 100.0 * t.srv_l0 / srv_tot : 0.0,
                (f64)t.srv_l0_b / (1024.0 * 1024.0), t.srv_l0_unb, t.srv_l1,
                srv_tot ? 100.0 * t.srv_l1 / srv_tot : 0.0, (f64)t.srv_l1_b / (1024.0 * 1024.0),
                t.srv_l1_unb, "", t.uav_l0, uav_tot ? 100.0 * t.uav_l0 / uav_tot : 0.0,
                (f64)t.uav_l0_b / (1024.0 * 1024.0), t.uav_l0_unb, t.uav_l1,
                uav_tot ? 100.0 * t.uav_l1 / uav_tot : 0.0, (f64)t.uav_l1_b / (1024.0 * 1024.0),
                t.uav_l1_unb);
    };
    print_tot("ALL LIVE", all);
    print_tot("HOT <=2s", hot);

    print_residency_buckets(f, "Top 25 ALL LIVE L0 PCIe (gpu_window) 64 MiB VA Buckets (by MiB)", all_l0_buckets,
                            all_l0_cnt, 25);
    print_residency_buckets(f, "Top 15 ALL LIVE L0 PCIe UAV 64 MiB VA Buckets (by UAV MiB)", all_l0_uav_buckets,
                            all_l0_uav_cnt, 15);
    print_residency_buckets(f, "Top 15 ALL LIVE L1 VRAM (page_tables) 64 MiB VA Buckets (by MiB)", all_l1_buckets,
                            all_l1_cnt, 15);
    print_residency_buckets(f, "Top 25 HOT L0 PCIe (gpu_window) 64 MiB VA Buckets", l0_buckets, l0_cnt, 25);
    print_residency_buckets(f, "Top 15 HOT L1 VRAM (page_tables) 64 MiB VA Buckets", l1_buckets, l1_cnt, 15);
    free(all_l0_buckets);
    free(all_l0_uav_buckets);
    free(all_l1_buckets);
    free(l0_buckets);
    free(l1_buckets);

    // Part B: Active Native CBVs in shader-visible CBV_SRV_UAV heaps.
    NativeCbvEntry* cbvs = nullptr;
    u32 cbv_count = 0, cbv_cap = 0;
    AcquireSRWLockShared(&g_heaps.lock);
    for (u32 h = 0; h < g_heaps.count; h++) {
        ConsoleDescriptorHeap* heap = g_heaps.by_console[h].heap;
        if (!heap || !heap->visible || heap->desktop_type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV ||
            !heap->native)
            continue;
        for (u32 i = 0; i < heap->visible_count; i++) {
            const ConsoleDescriptorHeap::NativeView& n = heap->native[i];
            if (!n.generation || !n.records || n.records == SEEN_DATA || n.records == SEEN_RECORD)
                continue;
            if (cbv_count == cbv_cap) {
                u32 nc = cbv_cap ? cbv_cap * 2 : 4096;
                NativeCbvEntry* g = (NativeCbvEntry*)realloc(cbvs, (usize)nc * sizeof(*cbvs));
                if (!g)
                    break;
                cbvs = g;
                cbv_cap = nc;
            }
            cbvs[cbv_count++] = {n.address, n.records * 16ull};
        }
    }
    ReleaseSRWLockShared(&g_heaps.lock);

    u32 cbv_l0 = 0, cbv_l1 = 0;
    u64 cbv_l0_b = 0, cbv_l1_b = 0;
    ResidencyBucket* cbv_buckets = (ResidencyBucket*)calloc(RESIDENCY_MAX_BUCKETS, sizeof(ResidencyBucket));
    u32 cbv_bcnt = 0;
    for (u32 i = 0; i < cbv_count; i++) {
        GpuAddress ga = {};
        if (gpu_window_find(cbvs[i].address, &ga)) {
            cbv_l0++;
            cbv_l0_b += cbvs[i].bytes;
            if (cbv_buckets)
                add_residency_bucket(cbv_buckets, &cbv_bcnt, cbvs[i].address, false, cbvs[i].bytes);
        } else {
            cbv_l1++;
            cbv_l1_b += cbvs[i].bytes;
        }
    }
    free(cbvs);

    if (cbv_buckets)
        fill_bucket_ranges(cbv_buckets, cbv_bcnt, compare_residency_bucket_desc);
    fprintf(f, "\n  NATIVE CBV SLOTS: L0=%u (%.1f%%, %.1f MiB) | L1=%u (%.1f%%, %.1f MiB)\n", cbv_l0,
            cbv_count ? 100.0 * cbv_l0 / cbv_count : 0.0, (f64)cbv_l0_b / (1024.0 * 1024.0), cbv_l1,
            cbv_count ? 100.0 * cbv_l1 / cbv_count : 0.0, (f64)cbv_l1_b / (1024.0 * 1024.0));
    if (cbv_buckets && cbv_bcnt) {
        fprintf(f, "  Top 15 L0 PCIe Native CBV 64 MiB VA Buckets:\n");
        fprintf(f, "    #  BucketVA         CBVs    CBV_MiB  RangeBase        RangeMiB  Flags\n");
        u32 lim = cbv_bcnt < 15 ? cbv_bcnt : 15;
        for (u32 i = 0; i < lim; i++) {
            const ResidencyBucket& b = cbv_buckets[i];
            fprintf(f, "   %2u  %016llx %5u %10.1f  %016llx %8.1f  0x%x\n", i + 1,
                    (unsigned long long)b.bucket_va, b.srv_cnt, (f64)b.srv_bytes / (1024.0 * 1024.0),
                    (unsigned long long)b.range_base, (f64)b.range_size / (1024.0 * 1024.0), b.flags);
        }
    }
    free(cbv_buckets);
}

void console_descriptor_heap_init() {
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
    gpu_timings_set_extra_dump(dump_descriptor_residency);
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
        visible_desc.NumDescriptors = directory_views ? GPU_DIRECTORY_HEAP_SIZE : visible_count;
        hr = device->desktop->CreateDescriptorHeap(&visible_desc, IID_PPV_ARGS(&visible));
    }
    if (SUCCEEDED(hr)) {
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
        shadow = create_shadow(visible_count, &shadow_cpu, &shadow_gpu);
        if (!shadow) {
            cpu->Release();
            visible->Release();
            return E_OUTOFMEMORY;
        }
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
    heap->shadow = shadow;
    heap->shadow_cpu = shadow_cpu;
    heap->shadow_gpu = shadow_gpu;
    heap->cpu_start = cpu->GetCPUDescriptorHandleForHeapStart().ptr;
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
