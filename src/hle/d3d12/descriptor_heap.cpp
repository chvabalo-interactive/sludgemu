// Console ID3D12DescriptorHeap.

#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/memory.h"
#include "gpu/address_directory.h"
#include "gpu/gpu.h"
#include "gpu/gpu_window.h"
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

// Every live heap twice: by its console memory (handles titles pass) and by its CPU-only desktop
// descriptors (which slot markers name).
static struct {
    HeapEntry* by_console; // sorted by base, non-overlapping
    HeapEntry* by_desktop;
    u32 count;
    u32 capacity;
    SRWLOCK lock;
} g_heaps = {nullptr, nullptr, 0, 0, SRWLOCK_INIT};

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
#define HEAP_WATCH_CHUNK  KiB(4)
#define HEAP_WATCH_CLIENT 0x48454150u // "HEAP": the watches' owner (see mem_watch_writes)

static struct {
    volatile long chunks;  // chunks mirrored again so far
    volatile long next_log; // the count logged next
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
}

void console_descriptor_sync_written() {
    // The heaps with written chunks, each held while its chunks are mirrored (no registry lock then:
    // mirroring takes it).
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
        long mirrored = 0;
        u32 dirty_chunks[256];
        u32 dirty_n = 0;
        auto flush_batch = [&]() {
            if (!dirty_n)
                return;
            watch_chunk_batch(heap, dirty_chunks, dirty_n); // armed before reading: writes from now on show next time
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
                console_descriptor_mirror(heap, first, n, first);
            }
            mirrored += (long)dirty_n;
            dirty_n = 0;
        };
        for (u32 w = 0; w < (heap->watch_chunks + 63) / 64; w++) {
            u64 bits = (u64)InterlockedExchange64(&heap->written[w], 0);
            while (bits) {
                u32 c = w * 64 + (u32)__builtin_ctzll(bits);
                bits &= bits - 1;
                dirty_chunks[dirty_n++] = c;
                if (dirty_n == ARRAY_COUNT(dirty_chunks))
                    flush_batch();
            }
        }
        flush_batch();
        console_release(heap);
        long total = InterlockedAdd(&g_written.chunks, mirrored);
        if (mirrored && total >= g_written.next_log) {
            InterlockedExchange(&g_written.next_log, total * 4 > 64 ? total * 4 : 64);
            LOG_I("d3d12", "descriptor memory the title wrote itself: %ld chunks of %u slots mirrored again so far",
                  total, per_chunk);
        }
    }
}

static void unregister_heap(ConsoleDescriptorHeap* heap) {
    AcquireSRWLockExclusive(&g_heaps.lock);
    if (heap_holding(g_heaps.by_console, (u64)heap->memory) == heap) {
        remove_entry(g_heaps.by_console, (u64)heap->memory, heap);
        remove_entry(g_heaps.by_desktop, heap->cpu_start, heap);
        g_heaps.count--;
    }
    ReleaseSRWLockExclusive(&g_heaps.lock);
}

bool console_descriptor_slots(u64 handle, u32 count, DescriptorSlot* out) {
    bool ok = false;
    AcquireSRWLockShared(&g_heaps.lock);
    ConsoleDescriptorHeap* heap = heap_holding(g_heaps.by_console, handle);
    if (heap) {
        u64 offset = handle - (u64)heap->memory;
        u64 index = offset / heap->stride;
        if (offset % heap->stride == 0 && index + count <= heap->desc.NumDescriptors) {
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
            ok = true;
        }
    }
    ReleaseSRWLockShared(&g_heaps.lock);
    if (!ok)
        LOG_E("d3d12", "descriptor handle 0x%llx (+%u) is not inside a live descriptor heap", handle, count);
    return ok;
}

// --- view records ---------------------------------------------------------------------------------
//
// The views copies of slots name (see view_records.h): a table of records per desktop heap type that
// has shader-visible heaps, each record with a CPU-only desktop descriptor holding its view, in desktop
// heaps of VIEW_RECORD_CHUNK descriptors made as records are first handed out there.

struct RecordTable {
    ViewRecords records;
    D3D12_DESCRIPTOR_HEAP_TYPE type;
    u32 stride;
    ID3D12DescriptorHeap* heaps[VIEW_RECORD_MAX_CHUNKS];
    volatile u64 cpu[VIEW_RECORD_MAX_CHUNKS]; // each chunk's first descriptor, 0 until its heap is made
    SRWLOCK heap_lock;
};

static RecordTable g_records[2]; // resource views, samplers

// Null views for copies whose record is gone, by kind and dimension (see null_descriptor), and in resource
// heaps one more after them for slots holding nothing we know as a descriptor (see null_data_descriptor).
#define NULL_DIMENSIONS 16
#define NULL_RAW_VIEW   (2 * NULL_DIMENSIONS)
static ID3D12DescriptorHeap* g_null_views[2];
static u64 g_null_cpu[2];

static RecordTable* record_table(D3D12_DESCRIPTOR_HEAP_TYPE type) {
    return &g_records[type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER ? 1 : 0];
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

static void init_view_records() {
    static const D3D12_DESCRIPTOR_HEAP_TYPE k_types[2] = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                                          D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER};
    for (u32 i = 0; i < 2; i++) {
        RecordTable* t = &g_records[i];
        view_records_init(&t->records);
        t->type = k_types[i];
        t->stride = g_desktop_stride[k_types[i]];
        InitializeSRWLock(&t->heap_lock);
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
    if (key.resource)
        ((ID3D12Resource*)key.resource)->AddRef();
    return true;
}

// `used`: GPU work may read the record's view, so the desktop resource goes once that is done. That covers
// work queues still hold back too: a list's tables are mirrored (marking their records used) under its
// queue's lock in the same call that gives it its submission number, held back or not, and gpu_retire waits
// for every number handed out.
static void drop_payload(const ViewKey& key, bool used) {
    if (key.resource) {
        if (used)
            gpu_retire((IUnknown*)key.resource);
        else
            ((ID3D12Resource*)key.resource)->Release();
    }
    if (key.keeper)
        console_release((void*)key.keeper);
}

u64 console_view_record(D3D12_DESCRIPTOR_HEAP_TYPE type, const ViewKey& key,
                        D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    RecordTable* t = record_table(type);
    u32 hash = view_key_hash(key);
    u32 index;
    u64 id = view_records_acquire(&t->records, key, hash, &index);
    if (!id && index != VIEW_RECORD_NONE) {
        if (record_chunk_ready(t, index) && hold_payload(key)) {
            // Made before the record can be found: whoever finds it copies a finished view.
            write_record_view(key, record_descriptor(t, index));
            bool fresh;
            id = view_records_insert(&t->records, index, key, hash, &fresh);
            if (!fresh)
                drop_payload(key, false);
        } else {
            view_records_unreserve(&t->records, index);
        }
    }
    if (!id) {
        LOG_E_ONCE("d3d12", "no view record for a view (heap type %d, type word 0x%x): writing null views",
                   type, key.type_word);
        gpu_device()->CopyDescriptorsSimple(1, dest, null_descriptor(type, key.type_word), type);
        return 0;
    }
    gpu_device()->CopyDescriptorsSimple(1, dest, record_descriptor(t, view_record_index(id)), type);
    return id;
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

static void set_record(ConsoleDescriptorHeap* heap, u32 index, u64 id) {
    if (!heap->records && !id)
        return; // no record held there yet
    u64 old = (u64)InterlockedExchange64((volatile LONG64*)&heap_records(heap)[index], (LONG64)id);
    view_records_release(&record_table(heap->desktop_type)->records, old);
}

void console_descriptor_set_record(const DescriptorSlot& slot, u64 id) {
    if (has_records(slot.type))
        set_record(slot.heap, slot.index, id);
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

void console_descriptor_copy_records(const DescriptorSlot& dest, const DescriptorSlot& src, u32 count) {
    if (!has_records(dest.type))
        return;
    RecordTable* t = record_table(dest.type);
    // In the order memmove copies overlapping ranges: every source is read before it is written.
    bool backwards = dest.heap == src.heap && dest.index > src.index;
    for (u32 k = 0; k < count; k++) {
        u32 i = backwards ? count - 1 - k : k;
        u64 held = src.heap->records ? src.heap->records[src.index + i] : 0;
        u32 type_word;
        u64 names;
        u64 id = 0;
        if (slot_marker(dest.heap, dest.console + (u64)i * dest.heap->stride, &type_word, &names) &&
            (type_word & DESCRIPTOR_MARKER_RECORD)) {
            // The copy takes the record the copied marker names. That is the one the source holds unless the
            // title copied another slot's marker into the source since: then the source's desktop descriptor
            // (copied with the range) isn't the view, the record's is. A record no slot references any more
            // is taken too, so it lives while this slot names it.
            id = view_records_add_ref(&t->records, names) ? names : 0;
            if (id != held || !id) {
                D3D12_CPU_DESCRIPTOR_HANDLE to = {dest.cpu.ptr + (u64)i * dest.desktop_stride};
                D3D12_CPU_DESCRIPTOR_HANDLE from =
                    id ? record_descriptor(t, view_record_index(id)) : null_descriptor(dest.type, type_word);
                gpu_device()->CopyDescriptorsSimple(1, to, from, dest.type);
            }
        }
        set_record(dest.heap, dest.index + i, id);
    }
}

static SRWLOCK g_desc_tick_lock = SRWLOCK_INIT;
static INIT_ONCE g_desc_tick_once = INIT_ONCE_STATIC_INIT;
static HANDLE g_desc_tick_thread = nullptr;
static HANDLE g_desc_tick_stop_event = nullptr;
static volatile long g_desc_tick_started = 0;
static volatile long g_desc_tick_stop = 0;

static void run_descriptor_tick_pass(u32 max_rounds, u32 budget_us) {
    u64 now = GetTickCount64();
    u64 budget_t0 = 0;
    for (u32 i = 0; i < ARRAY_COUNT(g_records); i++) {
        ViewRecords* records = &g_records[i].records;
        view_records_tick(records, now);
        if (!view_records_has_dead(records))
            continue;
        if (budget_us && !budget_t0)
            budget_t0 = prof_now_qpc();
        u32 dead[64];
        for (u32 round = 0; !max_rounds || round < max_rounds; round++) {
            u32 n = view_records_take_dead(records, dead, ARRAY_COUNT(dead));
            if (!n)
                break;
            IUnknown* res_batch[64];
            u32 res_count = 0;
            for (u32 k = 0; k < n; k++) {
                const ViewKey& key = view_record_at(records, dead[k])->key;
                if (key.resource)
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
            if (budget_us && prof_qpc_to_us(prof_now_qpc() - budget_t0) >= budget_us)
                break;
            if (!max_rounds && g_desc_tick_stop)
                break;
        }
    }
}

static DWORD WINAPI desc_tick_worker(LPVOID) {
    prof_set_thread_name(GetCurrentThreadId(), "desc_tick");
    while (!g_desc_tick_stop) {
        WaitForSingleObject(g_desc_tick_stop_event, 100);
        if (g_desc_tick_stop)
            break;
        run_descriptor_tick_pass(0, 0);
    }
    return 0;
}

static BOOL CALLBACK init_desc_tick_thread(PINIT_ONCE, PVOID, PVOID*) {
    g_desc_tick_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!g_desc_tick_stop_event)
        return TRUE;
    g_desc_tick_thread = CreateThread(nullptr, 0, desc_tick_worker, nullptr, 0, nullptr);
    if (g_desc_tick_thread) {
        InterlockedExchange(&g_desc_tick_started, 1);
    } else {
        CloseHandle(g_desc_tick_stop_event);
        g_desc_tick_stop_event = nullptr;
    }
    return TRUE;
}

void console_descriptor_tick() {
    if (g_desc_tick_started)
        return;
    InitOnceExecuteOnce(&g_desc_tick_once, init_desc_tick_thread, nullptr, nullptr);
    if (g_desc_tick_started)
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

static void mirror_native_constant_buffer(ConsoleDescriptorHeap* heap, u32 desktop_index, const u8* console,
                                          u64 address, u64 records, u32 generation) {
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
        }
        return;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dst = {heap->visible_cpu_start + (u64)desktop_index * heap->desktop_stride};
    write_constant_buffer_view(address, records * 16, dst);
    write_shadow(heap, desktop_index, console, nullptr);
    if (seen) {
        seen->address = address;
        seen->records = records;
        seen->tail[0] = t0;
        seen->tail[1] = t1;
        seen->generation = generation;
        seen->epoch = 0;
    }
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
struct DescriptorCopyBatch {
    D3D12_CPU_DESCRIPTOR_HANDLE dst[64];
    D3D12_CPU_DESCRIPTOR_HANDLE src[64];
    u32 count;
};

static void flush_copy_batch(DescriptorCopyBatch* b, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    if (!b || !b->count)
        return;
    if (b->count == 1)
        gpu_device()->CopyDescriptorsSimple(1, b->dst[0], b->src[0], type);
    else
        gpu_device()->CopyDescriptors(b->count, b->dst, nullptr, b->count, b->src, nullptr, type);
    b->count = 0;
}

static void push_copy_batch(DescriptorCopyBatch* b, D3D12_DESCRIPTOR_HEAP_TYPE type,
                            D3D12_CPU_DESCRIPTOR_HANDLE dst, D3D12_CPU_DESCRIPTOR_HANDLE src) {
    if (!b) {
        gpu_device()->CopyDescriptorsSimple(1, dst, src, type);
        return;
    }
    b->dst[b->count] = dst;
    b->src[b->count] = src;
    b->count++;
    if (b->count == ARRAY_COUNT(b->dst))
        flush_copy_batch(b, type);
}

static void mirror_record_view(ConsoleDescriptorHeap* heap, u32 slot, u32 desktop_index, const u8* console,
                               u32 type_word, u64 id, u32 rec_epoch, DescriptorCopyBatch* batch) {
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[desktop_index] : nullptr;
    bool same = seen && seen->generation && seen->address == id && seen->records == SEEN_RECORD;
    if (same && rec_epoch != 0 && seen->epoch == rec_epoch) {
        // Already touched in this 250 ms epoch (grace is 16 epochs): guaranteed live, skip ViewRecord lookup.
        if (!(type_word & DESCRIPTOR_MARKER_IMAGE)) {
            u64 t0, t1;
            memcpy(&t0, console + 16, 8);
            memcpy(&t1, console + 24, 8);
            if (seen->tail[0] != t0 || seen->tail[1] != t1) {
                write_shadow_tail(heap, desktop_index, console);
                seen->tail[0] = t0;
                seen->tail[1] = t1;
            }
        }
        return;
    }
    RecordTable* t = record_table(heap->desktop_type);
    const ViewRecord* r = view_records_use(&t->records, id); // keeps it alive while copies use it
    if (r && same) {
        seen->epoch = rec_epoch;
        if (!(type_word & DESCRIPTOR_MARKER_IMAGE)) {
            u64 t0, t1;
            memcpy(&t0, console + 16, 8);
            memcpy(&t1, console + 24, 8);
            if (seen->tail[0] != t0 || seen->tail[1] != t1) {
                write_shadow_tail(heap, desktop_index, console);
                seen->tail[0] = t0;
                seen->tail[1] = t1;
            }
        }
        return;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dst = {heap->visible_cpu_start + (u64)desktop_index * heap->desktop_stride};
    if (r) {
        push_copy_batch(batch, heap->desktop_type, dst, record_descriptor(t, view_record_index(id)));
        write_shadow(heap, desktop_index, console, r->key.bits);
    } else {
        LOG_W_ONCE(
            "d3d12",
            "descriptor slot %u of a table copies a view (type word 0x%x) gone since (0x%llx): null view",
            slot, type_word, id);
        push_copy_batch(batch, heap->desktop_type, dst, null_descriptor(heap->desktop_type, type_word));
        write_shadow(heap, desktop_index, console, nullptr);
    }
    if (seen) {
        seen->address = id;
        seen->records = SEEN_RECORD;
        memcpy(seen->tail, console + 16, 16);
        seen->generation = r ? 1 : 0; // a null view is written again, the record may be named anew
        seen->epoch = r ? rec_epoch : 0;
    }
}

// A fingerprint of a resource slot's bytes, which notes what the shadow record of a slot holding data has.
// Each step maps the running value one to one, so slots that differ in one quadword always differ; others
// collide with odds of 2^-64 (the record would keep the older bytes until the slot changes again).
static u64 slot_fingerprint(const u8* console) {
    u64 q[CONSOLE_DESCRIPTOR_SIZE_RESOURCE / 8];
    memcpy(q, console, sizeof(q));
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
static void mirror_data_slot(ConsoleDescriptorHeap* heap, u32 slot, u32 desktop_index, const u8* console,
                             DescriptorCopyBatch* batch = nullptr) {
    ConsoleDescriptorHeap::NativeView* seen = heap->native ? &heap->native[desktop_index] : nullptr;
    u64 fingerprint = heap->shadow_cpu ? slot_fingerprint(console) : 0; // sampler heaps have no shadow
    bool null_view = seen && seen->generation && seen->records == SEEN_DATA;
    if (null_view && seen->address == fingerprint)
        return;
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
        push_copy_batch(batch, heap->desktop_type, dst, null_data_descriptor(heap->desktop_type));
    }
    write_shadow(heap, desktop_index, console, nullptr);
    if (seen) {
        seen->address = fingerprint;
        seen->records = SEEN_DATA;
        seen->generation = 1;
        seen->epoch = 0;
    }
}

void console_descriptor_publish(const DescriptorSlot& slot, u32 count) {
    if (!slot.visible_cpu.ptr)
        return;
    ConsoleDescriptorHeap* heap = slot.heap;
    gpu_device()->CopyDescriptorsSimple(count, slot.visible_cpu, slot.cpu, slot.type);
    // Published slots keep their index in the shader-visible heap (see console_descriptor_slots).
    ViewRecords* records = &record_table(slot.type)->records;
    u32 window_gen = gpu_window_generation();
    for (u32 i = 0; i < count; i++) {
        u32 index = slot.index + i;
        const u8* console = slot.console + (u64)i * heap->stride;
        if (heap->native) {
            heap->native[index].generation = 0; // the copy above replaced what a mirror wrote
            heap->native[index].epoch = 0;
        }
        u32 type_word;
        u64 names, address, size;
        if (slot_marker(heap, console, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD)) {
            // The slot holds a reference to the record (written or copied through the API), whose view the
            // CPU-only descriptor copied above has.
            if (heap->shadow_cpu) {
                const ViewRecord* r = view_records_use(records, names);
                write_shadow(heap, index, console, r ? r->key.bits : nullptr);
            }
        } else if (native_constant_buffer(heap, console, &address, &size)) {
            // Made from the descriptor itself: the CPU-only descriptor copied with it may predate it (the
            // title wrote the source slot itself).
            mirror_native_constant_buffer(heap, index, console, address, size, window_gen);
        } else {
            // The CPU-only descriptor copied above isn't a view of these bytes.
            mirror_data_slot(heap, index, index, console);
        }
    }
}

// Mirrors console slot `i` (its bytes copied to `console`) into shader-visible slot `d`.
static void mirror_slot(ConsoleDescriptorHeap* heap, u32 i, u32 d, const u8* console, u32 window_gen,
                        u32 rec_epoch, DescriptorCopyBatch* batch) {
    u32 type_word;
    u64 names, address, records;
    if (native_constant_buffer(heap, console, &address, &records))
        mirror_native_constant_buffer(heap, d, console, address, records, window_gen);
    else if (slot_marker(heap, console, &type_word, &names) && (type_word & DESCRIPTOR_MARKER_RECORD))
        mirror_record_view(heap, i, d, console, type_word, names, rec_epoch, batch);
    else
        mirror_data_slot(heap, i, d, console, batch);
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
    const ViewRecord* r = view_records_use(&record_table(heap->desktop_type)->records, names);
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

void console_descriptor_mirror(ConsoleDescriptorHeap* heap, u32 first, u32 count, u32 desktop_first) {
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
    u32 rec_epoch = *(const volatile u32*)&record_table(heap->desktop_type)->records.epoch;
    DescriptorCopyBatch batch = {};
    for (u32 k = 0; k < count; k++) {
        u32 i = first + k, d = desktop_first + k;
        const u8* live = heap->memory + (u64)i * heap->stride;
        for (u32 round = 0; round < 4; round++) {
            u8 console[CONSOLE_DESCRIPTOR_SIZE_RESOURCE] = {};
            memcpy(console, live, bytes);
            mirror_slot(heap, i, d, console, window_gen, rec_epoch, &batch);
            if (memcmp(console, live, bytes) == 0)
                break;
            flush_copy_batch(&batch, heap->desktop_type);
        }
    }
    flush_copy_batch(&batch, heap->desktop_type);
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
    if (heap->records) {
        // Copies of the slots elsewhere keep finding the records while they are used (see view_records.h).
        ViewRecords* records = &record_table(heap->desktop_type)->records;
        for (u32 i = 0; i < heap->desc.NumDescriptors; i++)
            view_records_release(records, heap->records[i]);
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
    g_descriptor_heap_table = console_build_table(
        "ID3D12DescriptorHeap", k_descriptor_heap_entries, ARRAY_COUNT(k_descriptor_heap_entries),
        k_descriptor_heap_impl, ARRAY_COUNT(k_descriptor_heap_impl));
    ID3D12Device13* device = gpu_device();
    for (u32 t = 0; t < D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES; t++)
        g_desktop_stride[t] = device->GetDescriptorHandleIncrementSize((D3D12_DESCRIPTOR_HEAP_TYPE)t);
    mem_add_write_listener(on_heap_written, HEAP_WATCH_CLIENT);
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
