// Access tracking of title memory: watches, store traps, taken pages and device writes (see memory.h).
//
// Tracking keys memory by its canonical address, the same for every address showing it: physical
// memory by frame ID (a frame can show at several addresses), other title memory by its address.
// Protection is per host page and counted: a page is read-only, at every address showing it, while
// any watch or trap covers it, and it only changes when a count goes from or to zero. So arming a
// watch protects only pages nobody protected yet, and ending one releases only pages nobody else
// needs; a write ends exactly the watches covering the page written. A taken page allows no access
// at all whatever its count, until it is given back.
//
// Lock order: range lock, then phys lock (briefly, to find frames), then the tracking lock.
// VirtualProtect runs outside the tracking lock under per-512 KiB stripe locks while range_lock is
// still held (never hold g_track.lock and any stripe lock together, nor two stripe locks at once).
// Listeners are called with no locks held.

#include <intrin.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "common/thread_slot.h"
#include "core/memory_internal.h"

#define CANON_FRAME      (1ull << 62) // canonical addresses of physical memory: frame ID and offset
#define FRAME_HOST_PAGES (MEM_PAGE_SIZE / HOST_PAGE)
#define GRANULE_SHIFT    16 // granules of the watch index: one frame, or 64 KiB of other memory
#define VA_BUCKET_SHIFT  20 // 1 MiB buckets for reported VA overlap queries
#define NO_NODE          0xFFFFFFFFu
#define MAX_REPORTS      16

// A host page's count: the watches and traps covering it, and above them whether it is taken.
#define TAKEN      0x8000u
#define COUNT_MASK 0x7FFFu

// What the CPU may do on a page.
enum Level { LEVEL_WRITE, LEVEL_READ, LEVEL_NONE };

static u32 level_of(u16 count) {
    return (count & TAKEN) ? LEVEL_NONE : (count & COUNT_MASK) ? LEVEL_READ : LEVEL_WRITE;
}

// A canonical range, host page aligned.
struct Span {
    u64 start;
    u64 end;
};

struct Watch {
    u64 base, size; // what is reported; size 0: a free slot
    Span* spans;    // sorted, disjoint (nullptr when span_count <= 1; uses inline_span)
    Span inline_span;
    u32 span_count;
    bool trap;  // a store trap: stays, and reports every store
    u32 client; // who armed it
    u32 next_free;
    u32 next_base;
};

static const Span* watch_spans(const Watch& w) {
    return w.span_count <= 1 ? &w.inline_span : w.spans;
}

struct SpanList {
    Span inline_items[16];
    Span* items;
    u32 count;
    u32 capacity;

    SpanList() : items(inline_items), count(0), capacity(ARRAY_COUNT(inline_items)) {}
    ~SpanList() {
        if (items != inline_items)
            free(items);
    }
    void push(Span sp) {
        if (count == capacity) {
            u32 next = capacity * 2;
            Span* grown = (Span*)malloc((usize)next * sizeof(Span));
            if (!grown)
                FATAL("out of memory for write tracking");
            memcpy(grown, items, (usize)count * sizeof(Span));
            if (items != inline_items)
                free(items);
            items = grown;
            capacity = next;
        }
        items[count++] = sp;
    }
    Span* detach_heap() {
        if (items == inline_items)
            return nullptr;
        Span* out = items;
        items = inline_items;
        capacity = ARRAY_COUNT(inline_items);
        return out;
    }
};

// Fine-grained 512 KiB VA stripe locks decouple VirtualProtect from g_track.lock.
#define PROTECT_STRIPE_SHIFT 19u
#define PROTECT_STRIPE_SIZE  (1ull << PROTECT_STRIPE_SHIFT)
#define PROTECT_STRIPES      256u

struct alignas(64) ProtectStripeLock {
    SRWLOCK lock;
    volatile long in_flight; // sync_va_runs calls currently pending or running on this stripe
};
static ProtectStripeLock g_protect_locks[PROTECT_STRIPES];
static volatile long g_any_protect_in_flight = 0;

static SRWLOCK* protect_stripe_lock(u64 va) {
    return &g_protect_locks[(va >> PROTECT_STRIPE_SHIFT) & (PROTECT_STRIPES - 1)].lock;
}

// Which watches cover a granule: chained hashing, nodes from a pool.
struct GranuleNode {
    u64 granule;
    u32 watch;
    u32 next;
};

struct Report {
    u64 base, size;
    u32 client;
};

struct ReportList {
    Report inline_items[64];
    Report* items;
    u32 count;
    u32 capacity;

    ReportList() : items(inline_items), count(0), capacity(ARRAY_COUNT(inline_items)) {}
    ~ReportList() {
        if (items != inline_items)
            free(items);
    }
    void push(u64 base, u64 size, u32 client) {
        if (count == capacity) {
            u32 next = capacity * 2;
            Report* grown = (Report*)malloc((usize)next * sizeof(Report));
            if (!grown)
                FATAL("out of memory for write tracking reports");
            memcpy(grown, items, (usize)count * sizeof(Report));
            if (items != inline_items)
                free(items);
            items = grown;
            capacity = next;
        }
        items[count++] = {base, size, client};
    }
};

struct WriteListenerEntry {
    MemWriteListener fn;
    u32 client; // MEM_WRITE_ALL_CLIENTS: receives all clients' watch reports
};

static struct {
    SRWLOCK lock;
    volatile long live;  // watches and traps there are: none means no fault can be ours
    volatile long taken; // host pages taken
    WriteListenerEntry write_listeners[8];
    MemStoreListener store_listener;
    MemTakenListener taken_listener;
    u16* frame_counts; // per host page of every frame ID: what protects it
    Watch* watches;
    u32 watch_slots, watch_capacity, free_watch;
    u32 live_count;
    u32* base_buckets; // live watches hashed by reported base, chained via Watch::next_base
    u32 base_bucket_mask;
    u32* va_buckets; // live watches indexed by 1 MiB reported VA buckets
    u32 va_bucket_mask;
    GranuleNode* va_nodes;
    u32 va_node_slots, va_node_capacity, va_free_node, va_node_count;
    u32* buckets;
    u32 bucket_mask;
    GranuleNode* nodes;
    u32 node_slots, node_capacity, free_node, node_count;
} g_track = {SRWLOCK_INIT};

static void record_track_prof(u32 client, u32 span_count, u32 live_count, u64 rlock_ticks,
                              u64 spans_ticks, u64 tlock_ticks, u64 idx_ticks, u64 apply_ticks) {
    prof_record(PROF_TRACK_LOCK_WAIT, prof_qpc_to_us(rlock_ticks + tlock_ticks), client);
    if (spans_ticks)
        prof_record(PROF_TRACK_SPANS, prof_qpc_to_us(spans_ticks), span_count);
    prof_record(PROF_TRACK_INDEX, prof_qpc_to_us(idx_ticks), live_count);
    if (apply_ticks)
        prof_record(PROF_TRACK_PROTECT, prof_qpc_to_us(apply_ticks), span_count);
}

// The trapped pages the current thread's store runs on with write access (a store can straddle two),
// their canonical addresses, and the store's address: a repeated string store steps until done.
static ThreadSlot g_step_page[2];
static ThreadSlot g_step_key[2];
static ThreadSlot g_step_ip;
#define TRAP_FLAG 0x100u // EFLAGS.TF: single-step

void tracking_init() {
    u64 bytes = g_mem.total_pages * FRAME_HOST_PAGES * sizeof(u16);
    g_track.frame_counts = (u16*)VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!g_track.frame_counts)
        FATAL("out of memory for write tracking");
    g_track.bucket_mask = 4095;
    g_track.buckets = (u32*)malloc((g_track.bucket_mask + 1) * sizeof(u32));
    g_track.base_bucket_mask = 4095;
    g_track.base_buckets = (u32*)malloc((g_track.base_bucket_mask + 1) * sizeof(u32));
    g_track.va_bucket_mask = 4095;
    g_track.va_buckets = (u32*)malloc((g_track.va_bucket_mask + 1) * sizeof(u32));
    if (!g_track.buckets || !g_track.base_buckets || !g_track.va_buckets)
        FATAL("out of memory for write tracking");
    memset(g_track.buckets, 0xFF, (g_track.bucket_mask + 1) * sizeof(u32));
    memset(g_track.base_buckets, 0xFF, (g_track.base_bucket_mask + 1) * sizeof(u32));
    memset(g_track.va_buckets, 0xFF, (g_track.va_bucket_mask + 1) * sizeof(u32));
    g_track.free_watch = g_track.free_node = g_track.va_free_node = NO_NODE;
    for (u32 i = 0; i < PROTECT_STRIPES; i++) {
        InitializeSRWLock(&g_protect_locks[i].lock);
        g_protect_locks[i].in_flight = 0;
    }
    g_any_protect_in_flight = 0;
    for (u32 i = 0; i < 2; i++) {
        g_step_page[i].init();
        g_step_key[i].init();
    }
    g_step_ip.init();
}

void mem_add_write_listener(MemWriteListener listener, u32 client) {
    for (u32 i = 0; i < ARRAY_COUNT(g_track.write_listeners); i++) {
        if (!g_track.write_listeners[i].fn) {
            g_track.write_listeners[i] = {listener, client};
            return;
        }
    }
    FATAL("too many write listeners");
}

void mem_remove_write_listener(MemWriteListener listener) {
    for (u32 i = 0; i < ARRAY_COUNT(g_track.write_listeners); i++)
        if (g_track.write_listeners[i].fn == listener)
            g_track.write_listeners[i] = {};
}

static void notify_write(u64 base, u64 size, MemWriteKind kind, u32 client = MEM_WRITE_ALL_CLIENTS) {
    for (u32 i = 0; i < ARRAY_COUNT(g_track.write_listeners); i++) {
        MemWriteListener listener = g_track.write_listeners[i].fn;
        u32 filter = g_track.write_listeners[i].client;
        if (!listener)
            continue;
        if (client != MEM_WRITE_ALL_CLIENTS && filter != MEM_WRITE_ALL_CLIENTS && filter != client)
            continue;
        listener(base, size, kind);
    }
}

void mem_set_store_listener(MemStoreListener listener) {
    g_track.store_listener = listener;
}

void mem_set_taken_listener(MemTakenListener listener) {
    g_track.taken_listener = listener;
}

// Whether any fault can be tracking's.
static bool tracking_active() {
    return g_track.live || g_track.taken;
}

// --- canonical addresses -----------------------------------------------------------------------------

// The canonical address of title address `va` in range `s`, or 0 if no memory is there (an unmapped
// page; with `backed`, also a frame not backed yet). Range lock held, phys lock not held.
static u64 canonical(const RangeSlot* s, u64 va, bool backed) {
    if (!(s->info.flags & MEM_RANGE_PLACEHOLDER))
        return va;
    u32 page = (u32)((va - (u64)s->info.base) >> MEM_PAGE_SHIFT);
    if (backed && s->pending && s->pending[page] != MEM_INVALID_PFN)
        return 0;
    AcquireSRWLockShared(&g_mem.phys_lock);
    u32 id = frame_at_locked(s, page);
    ReleaseSRWLockShared(&g_mem.phys_lock);
    if (id == MEM_INVALID_PFN)
        return 0;
    return CANON_FRAME | ((u64)id << MEM_PAGE_SHIFT) | (va & (MEM_PAGE_SIZE - 1));
}

static int compare_spans(const void* a, const void* b) {
    u64 x = ((const Span*)a)->start, y = ((const Span*)b)->start;
    return x < y ? -1 : x > y ? 1 : 0;
}

// The canonical spans of [start, end) in range `s`, host page aligned, sorted and disjoint, appended
// to `out`. Range lock held, phys lock not held.
static void canonical_spans(const RangeSlot* s, u64 start, u64 end, SpanList* out) {
    start &= ~(u64)(HOST_PAGE - 1);
    end = ALIGN_UP(end, (u64)HOST_PAGE);
    bool placeholder = (s->info.flags & MEM_RANGE_PLACEHOLDER) != 0;
    if (placeholder)
        AcquireSRWLockShared(&g_mem.phys_lock);
    for (u64 va = start; va < end;) {
        u64 stop = placeholder ? ALIGN_DOWN(va, MEM_PAGE_SIZE) + MEM_PAGE_SIZE : end;
        stop = stop < end ? stop : end;
        u64 key;
        if (!placeholder) {
            key = va;
        } else {
            u32 page = (u32)((va - (u64)s->info.base) >> MEM_PAGE_SHIFT);
            u32 id = frame_at_locked(s, page);
            key = id == MEM_INVALID_PFN ? 0 : (CANON_FRAME | ((u64)id << MEM_PAGE_SHIFT) | (va & (MEM_PAGE_SIZE - 1)));
        }
        if (key) {
            if (out->count && out->items[out->count - 1].end == key)
                out->items[out->count - 1].end = key + (stop - va);
            else
                out->push({key, key + (stop - va)});
        }
        va = stop;
    }
    if (placeholder)
        ReleaseSRWLockShared(&g_mem.phys_lock);
    if (out->count > 1) {
        Span* arr = out->items;
        u32 n = out->count;
        if (n <= 32) {
            for (u32 i = 1; i < n; i++) {
                Span key = arr[i];
                u32 j = i;
                while (j > 0 && arr[j - 1].start > key.start) {
                    arr[j] = arr[j - 1];
                    j--;
                }
                arr[j] = key;
            }
        } else {
            qsort(arr, n, sizeof(Span), compare_spans);
        }
        // Coalesce overlapping or adjacent spans so Watch::spans is strictly sorted and disjoint.
        u32 w = 0;
        for (u32 i = 0; i < n; i++) {
            Span sp = arr[i];
            if (w && sp.start <= arr[w - 1].end) {
                if (sp.end > arr[w - 1].end)
                    arr[w - 1].end = sp.end;
            } else {
                arr[w++] = sp;
            }
        }
        out->count = w;
    }
}

// --- protection --------------------------------------------------------------------------------------

// The protection count of the host page at canonical address `key`; nullptr if it has none and
// `create` is false. Range lock held; tracking lock held (exclusively to change counts or create).
static u16* page_count(u64 key, bool create) {
    if (key & CANON_FRAME)
        return &g_track.frame_counts[(key & ~CANON_FRAME) / HOST_PAGE];
    RangeSlot* s = find_range_locked((const void*)key);
    if (!s)
        return nullptr;
    if (!s->watch_counts) {
        if (!create)
            return nullptr;
        u16* wc = (u16*)calloc(s->info.size / HOST_PAGE, sizeof(u16));
        if (!wc)
            FATAL("out of memory for write tracking");
        InterlockedExchangePointer((void* volatile*)&s->watch_counts, wc);
    }
    return &s->watch_counts[(key - (u64)s->info.base) / HOST_PAGE];
}

// Title memory the CPU can't write needs no write protection: GPU-only memory, and read-only memory.
static bool protectable(const RangeSlot* s) {
    u32 p = s->info.protect & 0xFF;
    if (p == PAGE_NOACCESS || !p)
        return false; // GPU only
    u32 m = mapping_protect(s) & 0xFF;
    return m == PAGE_READWRITE || m == PAGE_EXECUTE_READWRITE;
}

// Memory the CPU can't access isn't taken from it either.
static bool takeable(const RangeSlot* s) {
    u32 p = s->info.protect & 0xFF;
    return p != PAGE_NOACCESS && p != 0;
}

// Whether `s` takes protection for pages at `level`: taking needs the CPU to have access, write
// protection to be able to write.
static bool protects(const RangeSlot* s, u32 level) {
    return level == LEVEL_NONE ? takeable(s) : protectable(s) || (takeable(s) && level == LEVEL_WRITE);
}

// Read-only protection for range `s` (executable memory stays executable).
static u32 read_only(const RangeSlot* s) {
    return (mapping_protect(s) & 0xFF) == PAGE_EXECUTE_READWRITE ? PAGE_EXECUTE_READ : PAGE_READONLY;
}

// Changes the protection of [start, end) in range `s` to `level`. Views are separate allocations to
// VirtualProtect, so placeholder ranges go view by view; other ranges may have pages not committed yet
// (lazy commits), so they go by what is committed. Ranges the CPU can't write keep their own protection
// at LEVEL_READ (a page given back there). Range lock held.
static void protect_va_query(const RangeSlot* s, u64 start, u64 end, u32 to) {
    const u32 modifiers = PAGE_WRITECOMBINE | PAGE_NOCACHE;
    u32 writable = mapping_protect(s) & 0xFF;
    DWORD old;
    for (u64 va = start; va < end;) {
        MEMORY_BASIC_INFORMATION mbi;
        if (!VirtualQuery((const void*)va, &mbi, sizeof(mbi)))
            break;
        u64 stop = (u64)mbi.BaseAddress + mbi.RegionSize;
        stop = stop < end ? stop : end;
        // Only protections tracking gives: what the title set itself stays.
        u32 now = mbi.Protect & ~modifiers;
        bool ours = now == writable || now == read_only(s) || now == PAGE_NOACCESS;
        if (mbi.State == MEM_COMMIT && ours && now != to) {
            if (!VirtualProtect((void*)va, stop - va, to, &old))
                LOG_W_ONCE("memory", "cannot change the protection of %p (+0x%llx) for write tracking (%lu)",
                           (void*)va, stop - va, GetLastError());
        }
        va = stop;
    }
}

static void protect_va(const RangeSlot* s, u64 start, u64 end, u32 level) {
    u32 writable = mapping_protect(s) & 0xFF;
    u32 to = level == LEVEL_NONE                       ? PAGE_NOACCESS
             : level == LEVEL_READ && protectable(s) ? read_only(s)
                                                     : writable;
    DWORD old;
    if (s->info.flags & MEM_RANGE_PLACEHOLDER) {
        for (u64 va = start; va < end;) {
            u32 page = (u32)((va - (u64)s->info.base) >> MEM_PAGE_SHIFT);
            u32 r = region_find(s, page);
            u64 stop = (u64)page_va(s, region_end(s, r));
            stop = stop < end ? stop : end;
            if (s->regions[r].pfn != REGION_PLACEHOLDER) {
                if (!VirtualProtect((void*)va, stop - va, to, &old))
                    LOG_W_ONCE("memory", "cannot change the protection of %p (+0x%llx) for write tracking (%lu)",
                               (void*)va, stop - va, GetLastError());
            }
            va = stop;
        }
        return;
    }
    if (s->custom_protect) {
        protect_va_query(s, start, end, to);
        return;
    }
    u64 range_base = (u64)s->info.base;
    u64 hp = (start - range_base) / HOST_PAGE;
    u64 end_hp = (end - range_base) / HOST_PAGE;
    u64 run_lo = 0, run_hi = 0;
    while (range_next_committed_run(s, hp, end_hp, &run_lo, &run_hi)) {
        u64 rva = range_base + run_lo * HOST_PAGE;
        u64 rlen = (run_hi - run_lo) * HOST_PAGE;
        if (!VirtualProtect((void*)rva, rlen, to, &old))
            protect_va_query(s, rva, rva + rlen, to);
        hp = run_hi;
    }
}

// Address ranges whose protection changed, collected under g_track.lock and applied after releasing
// g_track.lock via sync_va_runs() under per-512 KiB stripe locks.
struct VaRun {
    u64 start, end, canon_start;
    const RangeSlot* range;
    bool give;
};

struct VaRunList {
    VaRun inline_items[32];
    VaRun* items;
    u32 count;
    u32 capacity;

    VaRunList() : items(inline_items), count(0), capacity(ARRAY_COUNT(inline_items)) {}
    ~VaRunList() {
        if (items != inline_items)
            free(items);
    }
    void push(u64 start, u64 end, u64 canon_start, const RangeSlot* range, bool give) {
        if (count == capacity) {
            u32 next = capacity * 2;
            VaRun* grown = (VaRun*)malloc((usize)next * sizeof(VaRun));
            if (!grown)
                FATAL("out of memory for write tracking");
            memcpy(grown, items, (usize)count * sizeof(VaRun));
            if (items != inline_items)
                free(items);
            items = grown;
            capacity = next;
        }
        items[count++] = {start, end, canon_start, range, give};
    }
};

// The range holding `va`; consecutive lookups mostly hit the same range. Range lock held, tracking lock
// held exclusively.
static const RangeSlot* range_of(u64 va) {
    static const RangeSlot* last;
    if (last && last >= g_mem.ranges && last < g_mem.ranges + g_mem.range_count &&
        va >= (u64)last->info.base && va < (u64)last->info.base + last->info.size)
        return last;
    last = find_range_locked((const void*)va);
    return last;
}

// The addresses showing canonical pages [key, key + size), as runs, where ranges protect pages at
// `level`; giving pages back (`give`), every range that took them. Range lock held, tracking lock held
// exclusively.
static void add_addresses(u64 key, u64 size, u32 level, bool give, VaRunList* runs) {
    if (!(key & CANON_FRAME)) {
        const RangeSlot* s = range_of(key);
        if (s && (give ? takeable(s) : protects(s, level)))
            runs->push(key, key + size, key, s, give);
        return;
    }
    u64 frame = (key & ~CANON_FRAME) >> MEM_PAGE_SHIFT;
    u64 offset = key & (MEM_PAGE_SIZE - 1);
    u64 va = g_mem.frame_va[frame];
    if (!va)
        return; // not mapped anywhere
    const RangeSlot* s = range_of(va);
    if (s && (give ? takeable(s) : protects(s, level)))
        runs->push(va + offset, va + offset + size, key, s, give);
    for (u32 n = g_mem.frame_alias_head[frame]; n != ALIAS_NONE; n = g_mem.alias_nodes[n].next) {
        va = g_mem.alias_nodes[n].va;
        s = range_of(va);
        if (s && (give ? takeable(s) : protects(s, level)))
            runs->push(va + offset, va + offset + size, key, s, give);
    }
}

static bool va_range_has_in_flight(u64 start, u64 end) {
    u64 b0 = start >> PROTECT_STRIPE_SHIFT;
    u64 b1 = (end - 1) >> PROTECT_STRIPE_SHIFT;
    u64 limit = b0 + PROTECT_STRIPES;
    if (b1 >= limit)
        b1 = limit - 1;
    for (u64 b = b0; b <= b1; b++) {
        if (g_protect_locks[b & (PROTECT_STRIPES - 1)].in_flight != 0)
            return true;
    }
    return false;
}

// Like add_addresses, but pushes runs only where another thread has an in-flight VirtualProtect on a
// stripe touched by [key, key + size). Handles multi-frame CANON_FRAME spans. Range lock held,
// tracking lock held exclusively.
static void add_addresses_if_in_flight(u64 key, u64 size, u32 level, bool give, VaRunList* runs) {
    if (!size)
        return;
    if (!(key & CANON_FRAME)) {
        if (!va_range_has_in_flight(key, key + size))
            return;
        const RangeSlot* s = range_of(key);
        if (s && (give ? takeable(s) : protects(s, level)))
            runs->push(key, key + size, key, s, give);
        return;
    }
    u64 end = key + size;
    for (u64 cur = key; cur < end;) {
        u64 frame_end = ALIGN_DOWN(cur, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
        u64 stop = frame_end < end ? frame_end : end;
        u64 chunk = stop - cur;
        u64 frame = (cur & ~CANON_FRAME) >> MEM_PAGE_SHIFT;
        u64 offset = cur & (MEM_PAGE_SIZE - 1);
        u64 va = g_mem.frame_va[frame];
        if (va) {
            if (va_range_has_in_flight(va + offset, va + offset + chunk)) {
                const RangeSlot* s = range_of(va);
                if (s && (give ? takeable(s) : protects(s, level)))
                    runs->push(va + offset, va + offset + chunk, cur, s, give);
            }
            for (u32 n = g_mem.frame_alias_head[frame]; n != ALIAS_NONE; n = g_mem.alias_nodes[n].next) {
                va = g_mem.alias_nodes[n].va;
                if (!va_range_has_in_flight(va + offset, va + offset + chunk))
                    continue;
                const RangeSlot* s = range_of(va);
                if (s && (give ? takeable(s) : protects(s, level)))
                    runs->push(va + offset, va + offset + chunk, cur, s, give);
            }
        }
        cur = stop;
    }
}

// Marks all stripes touched by `runs` as having a pending VirtualProtect while g_track.lock is still
// held, so concurrent callers whose logical page level did not transition know to synchronize those
// stripes before returning.
static void mark_runs_in_flight(const VaRunList& runs, u64 stripe_mask[4]) {
    stripe_mask[0] = stripe_mask[1] = stripe_mask[2] = stripe_mask[3] = 0;
    if (!runs.count)
        return;
    u32 marked = 0;
    for (u32 i = 0; i < runs.count && marked < PROTECT_STRIPES; i++) {
        const VaRun& r = runs.items[i];
        u64 b0 = r.start >> PROTECT_STRIPE_SHIFT;
        u64 b1 = (r.end - 1) >> PROTECT_STRIPE_SHIFT;
        for (u64 b = b0; b <= b1 && marked < PROTECT_STRIPES; b++) {
            u32 s = (u32)(b & (PROTECT_STRIPES - 1));
            u64 bit = 1ull << (s & 63);
            if (!(stripe_mask[s >> 6] & bit)) {
                stripe_mask[s >> 6] |= bit;
                InterlockedIncrement(&g_protect_locks[s].in_flight);
                marked++;
            }
        }
    }
    InterlockedIncrement(&g_any_protect_in_flight);
}

static int compare_runs(const void* a, const void* b) {
    u64 x = ((const VaRun*)a)->start, y = ((const VaRun*)b)->start;
    return x < y ? -1 : x > y ? 1 : 0;
}

static u16 current_page_count_unlocked(const RangeSlot* s, u64 canon) {
    if (canon & CANON_FRAME)
        return *(const volatile u16*)&g_track.frame_counts[(canon & ~CANON_FRAME) / HOST_PAGE];
    const u16* wc = *(const u16* volatile*)&s->watch_counts;
    if (!wc)
        return 0;
    return *(const volatile u16*)&wc[(canon - (u64)s->info.base) / HOST_PAGE];
}

// Synchronizes OS page protections for all collected VA runs to each page's current tracking level.
// Called with g_mem.range_lock held and g_track.lock NOT held; serializes VirtualProtect per 512 KiB
// VA stripe so concurrent threads racing on the same page always converge on the latest count.
static void sync_va_runs(const VaRunList& raw_runs, const u64 stripe_mask[4]) {
    if (!raw_runs.count)
        return;
    VaRunList pieces;
    for (u32 i = 0; i < raw_runs.count; i++) {
        const VaRun& r = raw_runs.items[i];
        for (u64 lo = r.start; lo < r.end;) {
            u64 stripe_end = (lo & ~(PROTECT_STRIPE_SIZE - 1)) + PROTECT_STRIPE_SIZE;
            u64 hi = r.end < stripe_end ? r.end : stripe_end;
            pieces.push(lo, hi, r.canon_start + (lo - r.start), r.range, r.give);
            lo = hi;
        }
    }
    if (pieces.count > 1) {
        VaRun* arr = pieces.items;
        u32 n = pieces.count;
        if (n <= 32) {
            for (u32 i = 1; i < n; i++) {
                VaRun key = arr[i];
                u32 j = i;
                while (j > 0 && arr[j - 1].start > key.start) {
                    arr[j] = arr[j - 1];
                    j--;
                }
                arr[j] = key;
            }
        } else {
            qsort(arr, n, sizeof(VaRun), compare_runs);
        }
    }
    for (u32 i = 0; i < pieces.count;) {
        u64 block = pieces.items[i].start >> PROTECT_STRIPE_SHIFT;
        u32 j = i + 1;
        while (j < pieces.count && (pieces.items[j].start >> PROTECT_STRIPE_SHIFT) == block)
            j++;
        SRWLOCK* stripe = &g_protect_locks[block & (PROTECT_STRIPES - 1)].lock;
        AcquireSRWLockExclusive(stripe);
        const RangeSlot* cur_range = nullptr;
        u64 cur_lo = 0, cur_hi = 0;
        u32 cur_level = LEVEL_WRITE;
        u64 high_va = 0;
        for (u32 k = i; k < j; k++) {
            const VaRun& p = pieces.items[k];
            if (p.end <= high_va)
                continue;
            u64 va_lo = p.start < high_va ? high_va : p.start;
            high_va = p.end;
            const RangeSlot* s = p.range;
            for (u64 va = va_lo; va < p.end; va += HOST_PAGE) {
                u64 canon = p.canon_start + (va - p.start);
                u32 level = level_of(current_page_count_unlocked(s, canon));
                if (!(p.give ? takeable(s) : protects(s, level)))
                    continue;
                if (cur_range == s && cur_hi == va && cur_level == level) {
                    cur_hi = va + HOST_PAGE;
                    continue;
                }
                if (cur_range)
                    protect_va(cur_range, cur_lo, cur_hi, cur_level);
                cur_range = s;
                cur_lo = va;
                cur_hi = va + HOST_PAGE;
                cur_level = level;
            }
        }
        if (cur_range)
            protect_va(cur_range, cur_lo, cur_hi, cur_level);
        ReleaseSRWLockExclusive(stripe);
        i = j;
    }
    for (u32 w = 0; w < 4; w++) {
        u64 bits = stripe_mask[w];
        while (bits) {
            unsigned long bit = 0;
            _BitScanForward64(&bit, bits);
            bits &= bits - 1;
            InterlockedDecrement(&g_protect_locks[w * 64 + (u32)bit].in_flight);
        }
    }
    InterlockedDecrement(&g_any_protect_in_flight);
}

// Adds `delta` (+1 or -1) to the counts of a span's pages; pages whose count leaves or reaches zero
// are collected as runs (taken ones stay as they are). A span lies in one range. Range lock held,
// tracking lock held exclusively.
static void count_span(const Span& sp, int delta, VaRunList* runs) {
    u16* counts = page_count(sp.start, true);
    if (!counts)
        return;
    u32 level = delta > 0 ? LEVEL_READ : LEVEL_WRITE;
    bool check_in_flight = delta > 0 && g_any_protect_in_flight != 0;
    u64 run_start = 0, run_end = 0;
    for (u64 key = sp.start; key < sp.end; key += HOST_PAGE) {
        u16* c = &counts[(key - sp.start) / HOST_PAGE];
        u16 before = *c;
        *c = (u16)(delta > 0 ? before + 1 : before - 1);
        if (level_of(before) == level_of(*c)) {
            if (check_in_flight)
                add_addresses_if_in_flight(key, HOST_PAGE, level_of(*c), false, runs);
            continue;
        }
        // Runs stay within a frame: the next frame can show elsewhere.
        bool continues = run_end == key && ((key & CANON_FRAME) == 0 || (key & (MEM_PAGE_SIZE - 1)) != 0);
        if (continues) {
            run_end = key + HOST_PAGE;
            continue;
        }
        if (run_end)
            add_addresses(run_start, run_end - run_start, level, false, runs);
        run_start = key;
        run_end = key + HOST_PAGE;
    }
    if (run_end)
        add_addresses(run_start, run_end - run_start, level, false, runs);
}

// Takes a span's pages from the CPU or gives them back; pages whose level changes are collected as runs
// (sync_va_runs restores each given-back page to its current level: read-only if watched, else writable).
// A span lies in one range. Pages already in the target state are counted in `*unchanged`. Range lock
// held, tracking lock held exclusively.
static void take_span(const Span& sp, bool take, u64* unchanged, VaRunList* runs) {
    u16* counts = page_count(sp.start, true);
    if (!counts) {
        *unchanged += (sp.end - sp.start) / HOST_PAGE;
        return;
    }
    bool check_in_flight = g_any_protect_in_flight != 0;
    u64 run_start = 0, run_end = 0;
    for (u64 key = sp.start; key < sp.end; key += HOST_PAGE) {
        u16* c = &counts[(key - sp.start) / HOST_PAGE];
        if (((*c & TAKEN) != 0) == take) {
            *unchanged += 1;
            if (check_in_flight)
                add_addresses_if_in_flight(key, HOST_PAGE, take ? LEVEL_NONE : level_of(*c), !take, runs);
            continue;
        }
        *c = (u16)(take ? *c | TAKEN : *c & ~TAKEN);
        take ? InterlockedIncrement(&g_track.taken) : InterlockedDecrement(&g_track.taken);
        bool continues = run_end == key && ((key & CANON_FRAME) == 0 || (key & (MEM_PAGE_SIZE - 1)) != 0);
        if (continues) {
            run_end = key + HOST_PAGE;
            continue;
        }
        if (run_end)
            add_addresses(run_start, run_end - run_start, take ? LEVEL_NONE : LEVEL_WRITE, !take, runs);
        run_start = key;
        run_end = key + HOST_PAGE;
    }
    if (run_end)
        add_addresses(run_start, run_end - run_start, take ? LEVEL_NONE : LEVEL_WRITE, !take, runs);
}

// --- the watch index ---------------------------------------------------------------------------------

static u32 granule_hash(u64 granule) {
    return (u32)((granule * 0x9E3779B97F4A7C15ull) >> 40) & g_track.bucket_mask;
}

static void index_rehash() {
    u32 mask = g_track.bucket_mask * 2 + 1;
    u32* buckets = (u32*)malloc((mask + 1) * sizeof(u32));
    if (!buckets)
        FATAL("out of memory for write tracking");
    memset(buckets, 0xFF, (mask + 1) * sizeof(u32));
    free(g_track.buckets);
    g_track.buckets = buckets;
    g_track.bucket_mask = mask;
    for (u32 i = 0; i < g_track.node_slots; i++) {
        GranuleNode& n = g_track.nodes[i];
        if (n.watch == NO_NODE)
            continue;
        u32 b = granule_hash(n.granule);
        n.next = g_track.buckets[b];
        g_track.buckets[b] = i;
    }
}

static void index_add(u64 granule, u32 watch) {
    if (g_track.node_count >= (g_track.bucket_mask + 1) * 2)
        index_rehash();
    u32 n = g_track.free_node;
    if (n != NO_NODE) {
        g_track.free_node = g_track.nodes[n].next;
    } else {
        if (g_track.node_slots == g_track.node_capacity) {
            g_track.node_capacity = g_track.node_capacity ? g_track.node_capacity * 2 : 4096;
            GranuleNode* grown =
                (GranuleNode*)realloc(g_track.nodes, g_track.node_capacity * sizeof(GranuleNode));
            if (!grown)
                FATAL("out of memory for write tracking");
            g_track.nodes = grown;
        }
        n = g_track.node_slots++;
    }
    u32 b = granule_hash(granule);
    g_track.nodes[n] = {granule, watch, g_track.buckets[b]};
    g_track.buckets[b] = n;
    g_track.node_count++;
}

static void index_remove(u64 granule, u32 watch) {
    u32* link = &g_track.buckets[granule_hash(granule)];
    while (*link != NO_NODE) {
        GranuleNode& n = g_track.nodes[*link];
        if (n.granule == granule && n.watch == watch) {
            u32 freed = *link;
            *link = n.next;
            n.watch = NO_NODE;
            n.next = g_track.free_node;
            g_track.free_node = freed;
            g_track.node_count--;
            return;
        }
        link = &n.next;
    }
}

// Calls index_add or index_remove for every granule a watch's spans touch.
static void index_watch(u32 id, bool add) {
    const Watch& w = g_track.watches[id];
    const Span* sp = watch_spans(w);
    u64 last = ~0ull;
    for (u32 i = 0; i < w.span_count; i++) {
        for (u64 g = sp[i].start >> GRANULE_SHIFT; g <= (sp[i].end - 1) >> GRANULE_SHIFT; g++) {
            if (g == last)
                continue;
            if (add)
                index_add(g, id);
            else
                index_remove(g, id);
            last = g;
        }
    }
}

static bool watch_covers(const Watch& w, u64 key) {
    if (w.span_count == 1)
        return w.inline_span.start <= key && key < w.inline_span.end;
    const Span* sp = w.spans;
    u32 lo = 0, hi = w.span_count;
    while (lo < hi) {
        u32 mid = (lo + hi) / 2;
        if (sp[mid].end <= key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < w.span_count && sp[lo].start <= key;
}

// --- watches -----------------------------------------------------------------------------------------

static u32 base_hash(u64 base) {
    return (u32)(((base ^ (base >> 12)) * 0x9E3779B97F4A7C15ull) >> 40) & g_track.base_bucket_mask;
}

static void base_index_rehash(u32 exclude_id) {
    u32 mask = g_track.base_bucket_mask * 2 + 1;
    u32* buckets = (u32*)malloc((usize)(mask + 1) * sizeof(u32));
    if (!buckets)
        FATAL("out of memory for write tracking");
    memset(buckets, 0xFF, (usize)(mask + 1) * sizeof(u32));
    free(g_track.base_buckets);
    g_track.base_buckets = buckets;
    g_track.base_bucket_mask = mask;
    for (u32 i = 0; i < g_track.watch_slots; i++) {
        if (i == exclude_id)
            continue;
        Watch& w = g_track.watches[i];
        if (!w.size)
            continue;
        u32 b = base_hash(w.base);
        w.next_base = g_track.base_buckets[b];
        g_track.base_buckets[b] = i;
    }
}

static void base_index_add(u32 id) {
    if (g_track.live_count >= (g_track.base_bucket_mask + 1) * 2)
        base_index_rehash(id);
    Watch& w = g_track.watches[id];
    u32 b = base_hash(w.base);
    w.next_base = g_track.base_buckets[b];
    g_track.base_buckets[b] = id;
}

static void base_index_remove(u32 id) {
    u32* link = &g_track.base_buckets[base_hash(g_track.watches[id].base)];
    while (*link != NO_NODE) {
        u32 cur = *link;
        if (cur == id) {
            *link = g_track.watches[cur].next_base;
            g_track.watches[cur].next_base = NO_NODE;
            return;
        }
        link = &g_track.watches[cur].next_base;
    }
}

static u32 va_hash(u64 bucket) {
    return (u32)((bucket * 0x9E3779B97F4A7C15ull) >> 40) & g_track.va_bucket_mask;
}

static void va_index_rehash() {
    u32 mask = g_track.va_bucket_mask * 2 + 1;
    u32* buckets = (u32*)malloc((usize)(mask + 1) * sizeof(u32));
    if (!buckets)
        FATAL("out of memory for write tracking");
    memset(buckets, 0xFF, (usize)(mask + 1) * sizeof(u32));
    free(g_track.va_buckets);
    g_track.va_buckets = buckets;
    g_track.va_bucket_mask = mask;
    for (u32 i = 0; i < g_track.va_node_slots; i++) {
        GranuleNode& n = g_track.va_nodes[i];
        if (n.watch == NO_NODE)
            continue;
        u32 b = va_hash(n.granule);
        n.next = g_track.va_buckets[b];
        g_track.va_buckets[b] = i;
    }
}

static void va_index_add(u64 bucket, u32 watch) {
    if (g_track.va_node_count >= (g_track.va_bucket_mask + 1) * 2)
        va_index_rehash();
    u32 n = g_track.va_free_node;
    if (n != NO_NODE) {
        g_track.va_free_node = g_track.va_nodes[n].next;
    } else {
        if (g_track.va_node_slots == g_track.va_node_capacity) {
            g_track.va_node_capacity = g_track.va_node_capacity ? g_track.va_node_capacity * 2 : 4096;
            GranuleNode* grown =
                (GranuleNode*)realloc(g_track.va_nodes, (usize)g_track.va_node_capacity * sizeof(GranuleNode));
            if (!grown)
                FATAL("out of memory for write tracking");
            g_track.va_nodes = grown;
        }
        n = g_track.va_node_slots++;
    }
    u32 b = va_hash(bucket);
    g_track.va_nodes[n] = {bucket, watch, g_track.va_buckets[b]};
    g_track.va_buckets[b] = n;
    g_track.va_node_count++;
}

static void va_index_remove(u64 bucket, u32 watch) {
    u32* link = &g_track.va_buckets[va_hash(bucket)];
    while (*link != NO_NODE) {
        GranuleNode& n = g_track.va_nodes[*link];
        if (n.granule == bucket && n.watch == watch) {
            u32 freed = *link;
            *link = n.next;
            n.watch = NO_NODE;
            n.next = g_track.va_free_node;
            g_track.va_free_node = freed;
            g_track.va_node_count--;
            return;
        }
        link = &n.next;
    }
}

static void va_index_watch(u32 id, bool add) {
    const Watch& w = g_track.watches[id];
    if (!w.size)
        return;
    u64 first = w.base >> VA_BUCKET_SHIFT;
    u64 last = (w.base + w.size - 1) >> VA_BUCKET_SHIFT;
    for (u64 b = first; b <= last; b++) {
        if (add)
            va_index_add(b, id);
        else
            va_index_remove(b, id);
    }
}

// The client's live watch reporting exactly [base, base + size) (a trap, or not), or NO_NODE. Tracking
// lock held.
static u32 find_watch(u64 base, u64 size, bool trap, u32 client) {
    for (u32 id = g_track.base_buckets[base_hash(base)]; id != NO_NODE; id = g_track.watches[id].next_base) {
        const Watch& w = g_track.watches[id];
        if (w.base == base && w.size == size && w.trap == trap && w.client == client)
            return id;
    }
    return NO_NODE;
}

// Makes a watch over `src_spans[0..span_count)` and collects its protection runs into `runs`.
// When `span_count == 1`, stores the span inline (no heap allocation). When `span_count > 1`,
// takes ownership of `owned_heap_spans` if non-null, otherwise allocates a copy.
// Range lock held, tracking lock held exclusively.
static void add_watch_locked(u64 base, u64 size, const Span* src_spans, Span* owned_heap_spans, u32 span_count,
                             bool trap, u32 client, VaRunList* runs) {
    u32 id = g_track.free_watch;
    if (id != NO_NODE) {
        g_track.free_watch = g_track.watches[id].next_free;
    } else {
        if (g_track.watch_slots == g_track.watch_capacity) {
            g_track.watch_capacity = g_track.watch_capacity ? g_track.watch_capacity * 2 : 1024;
            Watch* grown = (Watch*)realloc(g_track.watches, (usize)g_track.watch_capacity * sizeof(Watch));
            if (!grown)
                FATAL("out of memory for write tracking");
            g_track.watches = grown;
        }
        id = g_track.watch_slots++;
    }
    Span* stored_spans = nullptr;
    Span inline_span = {};
    if (span_count == 1) {
        inline_span = src_spans[0];
        if (owned_heap_spans)
            free(owned_heap_spans);
    } else if (span_count > 1) {
        if (owned_heap_spans) {
            stored_spans = owned_heap_spans;
        } else {
            stored_spans = (Span*)malloc((usize)span_count * sizeof(Span));
            if (!stored_spans)
                FATAL("out of memory for write tracking");
            memcpy(stored_spans, src_spans, (usize)span_count * sizeof(Span));
        }
    }
    // Counted live before anything is protected: a fault on its pages is tracking's from then on.
    InterlockedIncrement(&g_track.live);
    g_track.watches[id] = {base, size, stored_spans, inline_span, span_count, trap, client, NO_NODE, NO_NODE};
    g_track.live_count++;
    base_index_add(id);
    va_index_watch(id, true);
    index_watch(id, true);
    const Span* sp = watch_spans(g_track.watches[id]);
    for (u32 i = 0; i < span_count; i++)
        count_span(sp[i], +1, runs);
}

// Ends watch `id`, collecting pages whose protection should change into `runs`, and adds it to
// `reports` unless null. Range lock held, tracking lock held exclusively.
static void end_watch(u32 id, ReportList* reports, VaRunList* runs) {
    Watch& w = g_track.watches[id];
    index_watch(id, false);
    va_index_watch(id, false);
    base_index_remove(id);
    g_track.live_count--;
    const Span* sp = watch_spans(w);
    for (u32 i = 0; i < w.span_count; i++)
        count_span(sp[i], -1, runs);
    if (reports)
        reports->push(w.base, w.size, w.client);
    if (w.spans)
        free(w.spans);
    w = {};
    w.next_free = g_track.free_watch;
    w.next_base = NO_NODE;
    g_track.free_watch = id;
    InterlockedDecrement(&g_track.live);
}

// Ends the watches (not traps) covering canonical address `key`. Range lock held, tracking lock held
// exclusively.
static void end_watches_at(u64 key, ReportList* reports, VaRunList* runs) {
    u64 granule = key >> GRANULE_SHIFT;
    for (u32 n = g_track.buckets[granule_hash(granule)]; n != NO_NODE;) {
        const GranuleNode node = g_track.nodes[n];
        n = node.next;
        if (node.granule != granule)
            continue;
        const Watch& w = g_track.watches[node.watch];
        if (!w.trap && watch_covers(w, key)) {
            end_watch(node.watch, reports, runs);
            n = g_track.buckets[granule_hash(granule)]; // the chain changed: look again
        }
    }
}

// Watches ended without a write, reported as dropped once no lock is held (tracking lock held to add).
static struct {
    Report* items;
    u32 count, capacity;
} g_dropped;

static void note_dropped(const Watch& w) {
    if (w.trap)
        return; // traps' owners follow mappings themselves
    if (g_dropped.count == g_dropped.capacity) {
        u32 capacity = g_dropped.capacity ? g_dropped.capacity * 2 : 64;
        Report* grown = (Report*)realloc(g_dropped.items, capacity * sizeof(Report));
        if (!grown)
            FATAL("out of memory for write tracking");
        g_dropped.items = grown;
        g_dropped.capacity = capacity;
    }
    g_dropped.items[g_dropped.count++] = {w.base, w.size, w.client};
}

// Ends the watches (traps too, with `traps`) reporting into [start, end), noted as dropped. Range lock
// held, tracking lock held exclusively.
static void end_watches_reporting_in(u64 start, u64 end, bool traps, VaRunList* runs) {
    if (start >= end || !g_track.live_count)
        return;
    u64 first = start >> VA_BUCKET_SHIFT;
    u64 last = (end - 1) >> VA_BUCKET_SHIFT;
    if (last - first < 256) {
        for (u64 b = first; b <= last; b++) {
            for (u32 n = g_track.va_buckets[va_hash(b)]; n != NO_NODE;) {
                const GranuleNode node = g_track.va_nodes[n];
                n = node.next;
                if (node.granule != b)
                    continue;
                u32 id = node.watch;
                const Watch& w = g_track.watches[id];
                if (w.base < end && w.base + w.size > start && (traps || !w.trap)) {
                    note_dropped(w);
                    end_watch(id, nullptr, runs);
                    n = g_track.va_buckets[va_hash(b)]; // the chain changed: look again
                }
            }
        }
        return;
    }
    for (u32 id = 0; id < g_track.watch_slots; id++) {
        const Watch& w = g_track.watches[id];
        if (!w.size)
            continue;
        if (w.base < end && w.base + w.size > start && (traps || !w.trap)) {
            note_dropped(w);
            end_watch(id, nullptr, runs);
        }
    }
}

// Reports the dropped watches noted so far. No locks held.
static void report_dropped() {
    if (!g_dropped.count)
        return;
    AcquireSRWLockExclusive(&g_track.lock);
    Report* items = g_dropped.items;
    u32 count = g_dropped.count;
    g_dropped = {};
    ReleaseSRWLockExclusive(&g_track.lock);
    for (u32 i = 0; i < count; i++)
        notify_write(items[i].base, items[i].size, MEM_WATCH_DROPPED, items[i].client);
    free(items);
}

static void report_writes(const ReportList& reports) {
    for (u32 i = 0; i < reports.count; i++)
        notify_write(reports.items[i].base, reports.items[i].size, MEM_WATCH_ENDED, reports.items[i].client);
}

static void watch_or_trap(const void* base, u64 size, bool trap, u32 client) {
    u64 start = (u64)base, end = start + size;
    if (!size)
        return;
    bool prof = prof_enabled();
    u64 t0 = prof ? prof_now_qpc() : 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 t1 = prof ? prof_now_qpc() : 0;
    const RangeSlot* s = find_range_locked(base);
    if (!s || (const u8*)end > s->info.base + s->info.size) {
        ReleaseSRWLockShared(&g_mem.range_lock);
        if (trap)
            LOG_W("memory", "store trap at %p (+0x%llx) outside title memory; stores there aren't seen", base,
                  size);
        return; // not title memory we track
    }
    SpanList spans;
    canonical_spans(s, start, end, &spans);
    u32 count = spans.count;
    u64 t2 = prof ? prof_now_qpc() : 0;
    VaRunList runs;
    u64 stripe_mask[4];
    AcquireSRWLockExclusive(&g_track.lock);
    u64 t3 = prof ? prof_now_qpc() : 0;
    if (count) {
        if (find_watch(start, size, trap, client) == NO_NODE) {
            Span* owned = count > 1 ? spans.detach_heap() : nullptr;
            add_watch_locked(start, size, owned ? owned : spans.items, owned, count, trap, client, &runs);
        } else if (g_any_protect_in_flight != 0) {
            for (u32 i = 0; i < count; i++)
                add_addresses_if_in_flight(spans.items[i].start, spans.items[i].end - spans.items[i].start,
                                           LEVEL_READ, false, &runs);
        }
    }
    mark_runs_in_flight(runs, stripe_mask);
    u32 live_count = g_track.live_count;
    u64 t4 = prof ? prof_now_qpc() : 0;
    ReleaseSRWLockExclusive(&g_track.lock);
    u64 a0 = (prof && runs.count) ? prof_now_qpc() : 0;
    sync_va_runs(runs, stripe_mask);
    u64 apply_ticks = a0 ? prof_now_qpc() - a0 : 0;
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (prof)
        record_track_prof(client, count, live_count, t1 - t0, t2 - t1, t3 - t2, t4 - t3, apply_ticks);
}

void mem_watch_writes(const void* base, u64 size, u32 client) {
    watch_or_trap(base, size, false, client);
}

void mem_trap_stores(const void* base, u64 size) {
    watch_or_trap(base, size, true, 0);
}

static void end_armed(const void* base, u64 size, bool trap, u32 client) {
    if (!g_track.live)
        return;
    bool prof = prof_enabled();
    u64 t0 = prof ? prof_now_qpc() : 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 t1 = prof ? prof_now_qpc() : 0;
    VaRunList runs;
    u64 stripe_mask[4];
    AcquireSRWLockExclusive(&g_track.lock);
    u64 t2 = prof ? prof_now_qpc() : 0;
    u32 span_count = 0;
    u32 id = find_watch((u64)base, size, trap, client);
    if (id != NO_NODE) {
        span_count = g_track.watches[id].span_count;
        end_watch(id, nullptr, &runs);
    }
    mark_runs_in_flight(runs, stripe_mask);
    u32 live_count = g_track.live_count;
    u64 t3 = prof ? prof_now_qpc() : 0;
    ReleaseSRWLockExclusive(&g_track.lock);
    u64 a0 = (prof && runs.count) ? prof_now_qpc() : 0;
    sync_va_runs(runs, stripe_mask);
    u64 apply_ticks = a0 ? prof_now_qpc() - a0 : 0;
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (prof)
        record_track_prof(client, span_count, live_count, t1 - t0, 0, t2 - t1, t3 - t2, apply_ticks);
}

void mem_unwatch_writes(const void* base, u64 size, u32 client) {
    end_armed(base, size, false, client);
}

void mem_untrap_stores(const void* base, u64 size) {
    end_armed(base, size, true, 0);
}

// True if every page changed (taking: none was taken already).
static bool take_or_give(const void* base, u64 size, bool take) {
    u64 start = (u64)base, end = start + size;
    if (!size)
        return true;
    bool prof = prof_enabled();
    u64 t0 = prof ? prof_now_qpc() : 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 t1 = prof ? prof_now_qpc() : 0;
    const RangeSlot* s = find_range_locked(base);
    if (!s || (const u8*)end > s->info.base + s->info.size) {
        ReleaseSRWLockShared(&g_mem.range_lock);
        LOG_W("memory", "pages at %p (+0x%llx) to %s are outside title memory", base, size,
              take ? "take" : "give back");
        return false;
    }
    u64 unchanged = 0;
    SpanList spans;
    canonical_spans(s, start, end, &spans);
    u64 t2 = prof ? prof_now_qpc() : 0;
    VaRunList runs;
    u64 stripe_mask[4];
    AcquireSRWLockExclusive(&g_track.lock);
    u64 t3 = prof ? prof_now_qpc() : 0;
    for (u32 i = 0; i < spans.count; i++)
        take_span(spans.items[i], take, &unchanged, &runs);
    mark_runs_in_flight(runs, stripe_mask);
    u32 live_count = g_track.live_count;
    u64 t4 = prof ? prof_now_qpc() : 0;
    ReleaseSRWLockExclusive(&g_track.lock);
    u64 a0 = (prof && runs.count) ? prof_now_qpc() : 0;
    sync_va_runs(runs, stripe_mask);
    u64 apply_ticks = a0 ? prof_now_qpc() - a0 : 0;
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (prof)
        record_track_prof(0, spans.count, live_count, t1 - t0, t2 - t1, t3 - t2, t4 - t3, apply_ticks);
    return unchanged == 0;
}

bool mem_take_pages(const void* base, u64 size) {
    return take_or_give(base, size, true);
}

void mem_give_pages(const void* base, u64 size) {
    take_or_give(base, size, false);
}

static void append_batch_span(Span** spans, u32* total, u32* cap, const Span* stack_buf, Span sp) {
    if (*total == *cap) {
        u32 next_cap = *cap * 2;
        Span* grown;
        if (*spans == stack_buf) {
            grown = (Span*)malloc((usize)next_cap * sizeof(Span));
            if (grown)
                memcpy(grown, stack_buf, (usize)(*total) * sizeof(Span));
        } else {
            grown = (Span*)realloc(*spans, (usize)next_cap * sizeof(Span));
        }
        if (!grown)
            FATAL("out of memory for write tracking");
        *spans = grown;
        *cap = next_cap;
    }
    (*spans)[(*total)++] = sp;
}

void mem_watch_and_take_batch(const MemWatchTakeOp* ops, u32 count, u32 watch_client, bool* taken_out,
                              bool* watched_out) {
    if (!ops || !count)
        return;
    if (taken_out)
        memset(taken_out, 0, (usize)count * sizeof(bool));
    if (watched_out)
        memset(watched_out, 0, (usize)count * sizeof(bool));

    bool prof = prof_enabled();
    u64 t0 = prof ? prof_now_qpc() : 0;

    struct PreparedOp {
        u64 start;
        u64 size;
        u32 span_first;
        u32 span_count;
        bool valid;
        bool watch;
        bool take;
    };

    PreparedOp stack_prep[128];
    PreparedOp* prep = stack_prep;
    if (count > ARRAY_COUNT(stack_prep)) {
        prep = (PreparedOp*)malloc((usize)count * sizeof(PreparedOp));
        if (!prep)
            FATAL("out of memory for write tracking");
    }

    Span stack_spans[256];
    Span* spans = stack_spans;
    u32 span_total = 0;
    u32 span_cap = ARRAY_COUNT(stack_spans);

    // Lock order: range_lock shared -> phys_lock shared (released before Phase B) -> track.lock exclusive.
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 t1 = prof ? prof_now_qpc() : 0;
    const RangeSlot* last_range = nullptr;
    bool phys_held = false;
    bool any_take = false;
    bool any_watch = false;

    for (u32 i = 0; i < count; i++) {
        const MemWatchTakeOp& op = ops[i];
        u64 start = (u64)op.base;
        prep[i] = {start, op.size, span_total, 0, false, op.watch, op.take};
        if (!op.watch && !op.take)
            continue;
        if (!op.size) {
            if (op.take && taken_out)
                taken_out[i] = true;
            continue;
        }
        u64 end = start + op.size;
        const RangeSlot* s = last_range;
        if (!s || (const u8*)start < s->info.base || (const u8*)start >= s->info.base + s->info.size) {
            s = find_range_locked(op.base);
            last_range = s;
        }
        if (!s || end < start || (const u8*)end > s->info.base + s->info.size) {
            if (op.take)
                LOG_W("memory", "pages at %p (+0x%llx) to take are outside title memory", op.base, op.size);
            continue;
        }
        prep[i].valid = true;
        any_take = any_take || op.take;
        any_watch = any_watch || op.watch;

        if (!(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
            u64 aligned_start = start & ~(u64)(HOST_PAGE - 1);
            u64 aligned_end = ALIGN_UP(end, (u64)HOST_PAGE);
            append_batch_span(&spans, &span_total, &span_cap, stack_spans, {aligned_start, aligned_end});
            prep[i].span_count = 1;
            continue;
        }
        u64 aligned_start = start & ~(u64)(HOST_PAGE - 1);
        u64 aligned_end = ALIGN_UP(end, (u64)HOST_PAGE);
        if ((aligned_start >> MEM_PAGE_SHIFT) == ((aligned_end - 1) >> MEM_PAGE_SHIFT)) {
            if (!phys_held) {
                AcquireSRWLockShared(&g_mem.phys_lock);
                phys_held = true;
            }
            u32 page = (u32)((aligned_start - (u64)s->info.base) >> MEM_PAGE_SHIFT);
            u32 id = frame_at_locked(s, page);
            if (id != MEM_INVALID_PFN) {
                u64 off = aligned_start & (MEM_PAGE_SIZE - 1);
                u64 key = CANON_FRAME | ((u64)id << MEM_PAGE_SHIFT) | off;
                append_batch_span(&spans, &span_total, &span_cap, stack_spans,
                                  {key, key + (aligned_end - aligned_start)});
                prep[i].span_count = 1;
            }
            continue;
        }
        // Multi-page or unaligned placeholder op: drop phys_lock before calling canonical_spans().
        if (phys_held) {
            ReleaseSRWLockShared(&g_mem.phys_lock);
            phys_held = false;
        }
        SpanList tmp;
        canonical_spans(s, start, end, &tmp);
        for (u32 k = 0; k < tmp.count; k++)
            append_batch_span(&spans, &span_total, &span_cap, stack_spans, tmp.items[k]);
        prep[i].span_count = tmp.count;
    }
    if (phys_held) {
        ReleaseSRWLockShared(&g_mem.phys_lock);
        phys_held = false;
    }

    u64 t2 = prof ? prof_now_qpc() : 0;
    u64 t3 = t2, t4 = t2;
    u64 apply_ticks = 0;
    u32 live_count = 0;

    if (any_take || any_watch) {
        VaRunList runs;
        u64 stripe_mask[4];
        AcquireSRWLockExclusive(&g_track.lock);
        t3 = prof ? prof_now_qpc() : 0;
        if (any_take) {
            // Sub-pass B1: take first so watched+taken pages transition straight to PAGE_NOACCESS once.
            for (u32 i = 0; i < count; i++) {
                const PreparedOp& p = prep[i];
                if (!p.valid || !p.take)
                    continue;
                u64 unchanged = 0;
                for (u32 k = 0; k < p.span_count; k++)
                    take_span(spans[p.span_first + k], true, &unchanged, &runs);
                if (taken_out)
                    taken_out[i] = (unchanged == 0);
            }
        }
        if (any_watch) {
            // Sub-pass B2: arm watches; pages already TAKEN emit no redundant LEVEL_READ runs.
            bool check_in_flight = g_any_protect_in_flight != 0;
            for (u32 i = 0; i < count; i++) {
                const PreparedOp& p = prep[i];
                if (!p.valid || !p.watch || !p.span_count)
                    continue;
                if (find_watch(p.start, p.size, false, watch_client) != NO_NODE) {
                    if (watched_out)
                        watched_out[i] = true;
                    if (check_in_flight) {
                        for (u32 k = 0; k < p.span_count; k++) {
                            const Span& sp = spans[p.span_first + k];
                            add_addresses_if_in_flight(sp.start, sp.end - sp.start, LEVEL_READ, false, &runs);
                        }
                    }
                    continue;
                }
                add_watch_locked(p.start, p.size, &spans[p.span_first], nullptr, p.span_count, false,
                                 watch_client, &runs);
            }
        }
        mark_runs_in_flight(runs, stripe_mask);
        live_count = g_track.live_count;
        t4 = prof ? prof_now_qpc() : 0;
        ReleaseSRWLockExclusive(&g_track.lock);
        if (runs.count) {
            u64 a0 = prof ? prof_now_qpc() : 0;
            sync_va_runs(runs, stripe_mask);
            if (prof)
                apply_ticks = prof_now_qpc() - a0;
        }
    }
    ReleaseSRWLockShared(&g_mem.range_lock);

    if (spans != stack_spans)
        free(spans);
    if (prep != stack_prep)
        free(prep);

    if (prof && (any_take || any_watch))
        record_track_prof(watch_client, span_total, live_count, t1 - t0, t2 - t1, t3 - t2, t4 - t3,
                          apply_ticks);
}

static bool page_taken(u64 key);

void mem_end_write_watches(const void* base, u64 size) {
    if ((!tracking_active() && !g_any_protect_in_flight) || !size)
        return;
    ReportList reports;
    u64 start = (u64)base & ~(u64)(HOST_PAGE - 1), end = (u64)base + size;
    // Taken pages there (by title address, a host page each) are given back before the kernel writes.
    u64* taken = nullptr;
    u32 taken_count = 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked(base);
    if (s) {
        end = end < (u64)s->info.base + s->info.size ? end : (u64)s->info.base + s->info.size;
        SpanList spans;
        canonical_spans(s, start, end, &spans);
        VaRunList runs;
        u64 stripe_mask[4];
        AcquireSRWLockExclusive(&g_track.lock);
        if (g_track.live) {
            for (u32 i = 0; i < spans.count; i++) {
                for (u64 key = spans.items[i].start; key < spans.items[i].end; key += HOST_PAGE) {
                    const u16* c = page_count(key, false);
                    if (c && (*c & COUNT_MASK))
                        end_watches_at(key, &reports, &runs);
                }
            }
        }
        if (g_any_protect_in_flight != 0) {
            for (u32 i = 0; i < spans.count; i++)
                add_addresses_if_in_flight(spans.items[i].start, spans.items[i].end - spans.items[i].start,
                                           LEVEL_WRITE, false, &runs);
        }
        if (g_track.taken) {
            for (u64 va = start; va < end; va += HOST_PAGE) {
                u64 key = canonical(s, va, true);
                if (!key || !page_taken(key))
                    continue;
                if (!taken && !(taken = (u64*)malloc(((end - start) / HOST_PAGE + 1) * sizeof(u64))))
                    FATAL("out of memory for write tracking");
                taken[taken_count++] = va;
            }
        }
        mark_runs_in_flight(runs, stripe_mask);
        ReleaseSRWLockExclusive(&g_track.lock);
        sync_va_runs(runs, stripe_mask);
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    report_writes(reports);
    for (u32 i = 0; i < taken_count && g_track.taken_listener; i++)
        g_track.taken_listener((const void*)taken[i]);
    free(taken);
}

// --- hooks from the rest of the memory system --------------------------------------------------------

// Gives [start, end) of a view just mapped `level` (read-only or no access). (The range's region list
// catches up after the mapping, so protect_va can't go by it yet.)
static void protect_new_view(const RangeSlot* s, u64 start, u64 end, u32 level) {
    DWORD old;
    if (!VirtualProtect((void*)start, end - start, level == LEVEL_NONE ? PAGE_NOACCESS : read_only(s), &old))
        LOG_W_ONCE("memory", "cannot change the protection of %p (+0x%llx) for access tracking (%lu)",
                   (void*)start, end - start, GetLastError());
}

void tracking_view_mapped(const RangeSlot* s, u32 first_page, u32 count, u32 real) {
    if (!tracking_active() || !takeable(s))
        return;
    u32* ids = (u32*)malloc(count * sizeof(u32));
    if (!ids)
        FATAL("out of memory for write tracking");
    AcquireSRWLockShared(&g_mem.phys_lock);
    for (u32 i = 0; i < count; i++)
        ids[i] = g_mem.real_to_id[real + i];
    ReleaseSRWLockShared(&g_mem.phys_lock);
    AcquireSRWLockShared(&g_track.lock);
    u64 run_start = 0, run_end = 0;
    u32 run_level = LEVEL_WRITE;
    for (u32 i = 0; i < count; i++) {
        const u16* c = &g_track.frame_counts[(u64)ids[i] * FRAME_HOST_PAGES];
        u64 va = (u64)page_va(s, first_page + i);
        for (u32 p = 0; p < FRAME_HOST_PAGES; p++) {
            u32 level = level_of(c[p]);
            if (level == LEVEL_WRITE || !protects(s, level))
                continue;
            u64 at = va + (u64)p * HOST_PAGE;
            if (run_end == at && level == run_level) {
                run_end += HOST_PAGE;
                continue;
            }
            if (run_end)
                protect_new_view(s, run_start, run_end, run_level);
            run_start = at;
            run_end = at + HOST_PAGE;
            run_level = level;
        }
    }
    if (run_end)
        protect_new_view(s, run_start, run_end, run_level);
    ReleaseSRWLockShared(&g_track.lock);
    free(ids);
}

void tracking_committed(const RangeSlot* s, u64 lo, u64 hi) {
    if (!tracking_active() || !s->watch_counts || !takeable(s))
        return;
    AcquireSRWLockShared(&g_track.lock);
    u64 run_start = 0, run_end = 0;
    u32 run_level = LEVEL_WRITE;
    for (u64 va = lo; va < hi; va += HOST_PAGE) {
        u32 level = level_of(s->watch_counts[(va - (u64)s->info.base) / HOST_PAGE]);
        if (level == LEVEL_WRITE || !protects(s, level))
            continue;
        if (run_end == va && level == run_level) {
            run_end += HOST_PAGE;
            continue;
        }
        if (run_end)
            protect_va(s, run_start, run_end, run_level);
        run_start = va;
        run_end = va + HOST_PAGE;
        run_level = level;
    }
    if (run_end)
        protect_va(s, run_start, run_end, run_level);
    ReleaseSRWLockShared(&g_track.lock);
}

void tracking_mapping_changed(const u8* base, u64 size) {
    if (g_track.live) {
        VaRunList runs;
        u64 stripe_mask[4];
        AcquireSRWLockShared(&g_mem.range_lock);
        AcquireSRWLockExclusive(&g_track.lock);
        end_watches_reporting_in((u64)base, (u64)base + size, false, &runs);
        mark_runs_in_flight(runs, stripe_mask);
        ReleaseSRWLockExclusive(&g_track.lock);
        sync_va_runs(runs, stripe_mask);
        ReleaseSRWLockShared(&g_mem.range_lock);
    }
    report_dropped(); // these, and those of a range just released
}

void tracking_range_released(RangeSlot* s) {
    if (g_track.live) {
        VaRunList runs;
        u64 stripe_mask[4];
        AcquireSRWLockExclusive(&g_track.lock);
        u64 base = (u64)s->info.base, end = base + s->info.size;
        end_watches_reporting_in(base, end, true, &runs);
        // Memory of other ranges keyed by address here (none should be): gone with the range.
        if (!(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
            for (u32 id = 0; id < g_track.watch_slots; id++) {
                const Watch& w = g_track.watches[id];
                if (!w.size)
                    continue;
                bool inside = false;
                const Span* sp = watch_spans(w);
                for (u32 k = 0; k < w.span_count && !inside; k++)
                    inside = !(sp[k].start & CANON_FRAME) && sp[k].start < end && sp[k].end > base;
                if (inside)
                    end_watch(id, nullptr, &runs);
            }
        }
        mark_runs_in_flight(runs, stripe_mask);
        ReleaseSRWLockExclusive(&g_track.lock);
        sync_va_runs(runs, stripe_mask);
    }
    if (s->watch_counts) {
        long taken = 0;
        for (u64 i = 0; i < s->info.size / HOST_PAGE; i++)
            taken += (s->watch_counts[i] & TAKEN) != 0;
        InterlockedAdd(&g_track.taken, -taken);
    }
    free(s->watch_counts);
    s->watch_counts = nullptr;
}

void tracking_frame_freed(u32 id) {
    if (!g_track.taken)
        return;
    u16* c = &g_track.frame_counts[(u64)id * FRAME_HOST_PAGES];
    for (u32 p = 0; p < FRAME_HOST_PAGES; p++) {
        if (c[p] & TAKEN) {
            c[p] &= ~TAKEN;
            InterlockedDecrement(&g_track.taken);
        }
    }
}

bool tracking_frame_taken(u32 id) {
    if (!g_track.taken || !g_track.frame_counts)
        return false;
    const volatile u16* c = &g_track.frame_counts[(u64)id * FRAME_HOST_PAGES];
    for (u32 p = 0; p < FRAME_HOST_PAGES; p++) {
        if (c[p] & TAKEN)
            return true;
    }
    return false;
}

// --- faults ------------------------------------------------------------------------------------------

// Whether watches or traps protect the host page at canonical address `key`. Range lock and tracking
// lock held.
static bool page_protected(u64 key) {
    const u16* c = page_count(key, false);
    return c && (*c & COUNT_MASK);
}

static bool page_taken(u64 key) {
    const u16* c = page_count(key, false);
    return c && (*c & TAKEN);
}

bool tracking_access_fault(u64 addr) {
    if (!g_track.taken)
        return false;
    u64 page = addr & ~(u64)(HOST_PAGE - 1);
    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked((const void*)addr);
    u64 key = s ? canonical(s, page, true) : 0;
    bool taken = false;
    if (key) {
        AcquireSRWLockShared(&g_track.lock);
        taken = page_taken(key);
        ReleaseSRWLockShared(&g_track.lock);
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (!taken)
        return false;
    if (!g_track.taken_listener) {
        LOG_E("memory", "access to a taken page at %p with nobody to give it back", (void*)addr);
        return false;
    }
    g_track.taken_listener((const void*)addr); // gives the page back; the access is retried
    return true;
}

static void finish_trapped_pages(const u64* pages, const u64* keys, const u64* now, Report* reports,
                                 u32* report_count, VaRunList* restore_runs);

// What trapped pages a store stepped over show now (their canonical addresses). Range lock held, tracking
// lock not held (the phys lock comes before it).
static void step_pages_now(const u64* pages, u64* now) {
    for (u32 k = 0; k < 2; k++) {
        const RangeSlot* s = pages[k] ? find_range_locked((const void*)pages[k]) : nullptr;
        now[k] = s ? canonical(s, pages[k], true) : 0;
    }
}

bool tracking_write_fault(EXCEPTION_POINTERS* ep, u64 addr, bool* was_taken) {
    if (was_taken)
        *was_taken = false;
    if (!tracking_active())
        return false;
    u64 page = addr & ~(u64)(HOST_PAGE - 1);
    ReportList reports;
    VaRunList runs;
    u64 stripe_mask[4] = {};
    bool handled = false, trapped = false, is_taken = false, need_race_check = false;
    Report stores[MAX_REPORTS];
    u32 store_count = 0;
    u64 stepped[2] = {g_step_page[0].get(), g_step_page[1].get()};
    u64 stepped_now[2] = {0, 0};
    u64 first_step = stepped[0];
    bool known_step = false;

    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked((const void*)addr);
    u64 key = s ? canonical(s, page, true) : 0;
    if (key && (stepped[0] || stepped[1]))
        step_pages_now(stepped, stepped_now);

    if (key) {
        AcquireSRWLockExclusive(&g_track.lock);
        if (g_track.taken && page_taken(key)) {
            is_taken = true;
        } else if (page_protected(key)) {
            end_watches_at(key, &reports, &runs);
            handled = true;
            // Only traps left: the store runs alone with the page writable. A taken page is given back
            // first: the retried store asks for it.
            trapped = page_protected(key) && !page_taken(key);
            if (trapped) {
                known_step = first_step == page || stepped[1] == page;
                if (!known_step && first_step && stepped[1]) {
                    if (ep->ContextRecord->Rip == g_step_ip.get()) {
                        // A repeated string store (memcpy's rep movsb) moving on: it is done with the
                        // pages before, which are protected again now.
                        u64 done[2] = {first_step, stepped[1]};
                        u64 done_keys[2] = {g_step_key[0].get(), g_step_key[1].get()};
                        for (u32 k = 0; k < 2; k++) {
                            g_step_page[k].set(0);
                            g_step_key[k].set(0);
                        }
                        finish_trapped_pages(done, done_keys, stepped_now, stores, &store_count, &runs);
                        first_step = 0;
                    } else {
                        LOG_E("memory", "a store at %p reaches a third trapped page",
                              (void*)ep->ContextRecord->Rip);
                        handled = false;
                    }
                }
            }
            mark_runs_in_flight(runs, stripe_mask);
        } else {
            need_race_check = true;
        }
        ReleaseSRWLockExclusive(&g_track.lock);
    }

    if (is_taken) {
        ReleaseSRWLockShared(&g_mem.range_lock);
        if (!g_track.taken_listener) {
            LOG_E("memory", "access to a taken page at %p with nobody to give it back", (void*)addr);
            return false;
        }
        g_track.taken_listener((const void*)addr); // gives the page back; the access is retried
        if (was_taken)
            *was_taken = true;
        return true;
    }

    if (runs.count)
        sync_va_runs(runs, stripe_mask);

    if (trapped && handled) {
        // The store runs alone with the page writable (single-stepped); tracking_single_step
        // protects it again and reports.
        SRWLOCK* stripe = protect_stripe_lock(page);
        AcquireSRWLockExclusive(stripe);
        DWORD old;
        if (!VirtualProtect((void*)page, HOST_PAGE, mapping_protect(s) & 0xFF, &old)) {
            LOG_E("memory", "cannot let a trapped store to %p through (%lu)", (void*)page, GetLastError());
            handled = false;
        } else if (!known_step) {
            u32 k = first_step ? 1 : 0;
            g_step_page[k].set(page);
            g_step_key[k].set(key);
            if (!first_step)
                g_step_ip.set(ep->ContextRecord->Rip);
        }
        ReleaseSRWLockExclusive(stripe);
        if (handled)
            ep->ContextRecord->EFlags |= TRAP_FLAG;
    } else if (need_race_check) {
        // Another thread cleared or changed the page's tracking count since it faulted. Wait for any
        // in-flight VirtualProtect on this stripe to finish, then check if the page allows writing now.
        // If that thread has not entered its stripe lock yet, access_allowed returns false and
        // memory.cpp's exclusive range_lock fallback waits for its sync_va_runs to finish and retries.
        SRWLOCK* stripe = protect_stripe_lock(page);
        AcquireSRWLockExclusive(stripe);
        ReleaseSRWLockExclusive(stripe);
        handled = access_allowed((const void*)addr, 1);
    }

    ReleaseSRWLockShared(&g_mem.range_lock);
    report_writes(reports);
    for (u32 i = 0; i < store_count && g_track.store_listener; i++)
        g_track.store_listener(stores[i].base, stores[i].size);
    return handled;
}

bool tracking_protects_access(const RangeSlot* s, u64 addr, bool write) {
    u64 key = canonical(s, addr & ~(u64)(HOST_PAGE - 1), true);
    if (!key)
        return false;
    AcquireSRWLockShared(&g_track.lock);
    const u16* c = page_count(key, false);
    bool claims = c && ((*c & TAKEN) || (write && (*c & COUNT_MASK)));
    ReleaseSRWLockShared(&g_track.lock);
    return claims;
}

void tracking_describe_write_fault(u64 addr) {
    u64 page = addr & ~(u64)(HOST_PAGE - 1);
    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked((const void*)addr);
    if (!s) {
        ReleaseSRWLockShared(&g_mem.range_lock);
        LOG_E("memory", "unclaimed write fault at 0x%llx: not title memory", addr);
        return;
    }
    u32 pending = MEM_INVALID_PFN, id = MEM_INVALID_PFN, region_first = 0, region_real = MEM_INVALID_PFN;
    if (s->info.flags & MEM_RANGE_PLACEHOLDER) {
        u32 p = (u32)((page - (u64)s->info.base) >> MEM_PAGE_SHIFT);
        pending = s->pending ? s->pending[p] : MEM_INVALID_PFN;
        AcquireSRWLockShared(&g_mem.phys_lock);
        id = frame_at_locked(s, p);
        const MemRegion& r = s->regions[region_find(s, p)];
        region_first = r.first_page;
        region_real = r.pfn;
        ReleaseSRWLockShared(&g_mem.phys_lock);
    }
    u64 key = canonical(s, page, false);
    u64 backed_key = canonical(s, page, true);
    AcquireSRWLockShared(&g_track.lock);
    const u16* count = key ? page_count(key, false) : nullptr;
    u32 n = count ? *count : 0;
    ReleaseSRWLockShared(&g_track.lock);
    LOG_E(
        "memory",
        "unclaimed write fault at 0x%llx: range %p+0x%llx flags 0x%x protect 0x%x; pending frame 0x%x, frame "
        "0x%x, region from page %u real 0x%x; key 0x%llx (backed 0x%llx), protection count %u",
        addr, s->info.base, s->info.size, s->info.flags, s->info.protect, pending, id, region_first,
        region_real, key, backed_key, n);
    ReleaseSRWLockShared(&g_mem.range_lock);
}

// Collects restore runs for trapped pages a store has finished with (those still trapped and still
// showing the memory trapped: the title may have mapped other memory there meanwhile), noting the traps
// over them for the store listener. Range lock and tracking lock held.
static void finish_trapped_pages(const u64* pages, const u64* keys, const u64* now, Report* reports,
                                 u32* report_count, VaRunList* restore_runs) {
    for (u32 k = 0; k < 2 && pages[k]; k++) {
        const RangeSlot* s = find_range_locked((const void*)pages[k]);
        if (!s || now[k] != keys[k] || !page_protected(keys[k]))
            continue;
        restore_runs->push(pages[k], pages[k] + HOST_PAGE, keys[k], s, false);
        u64 granule = keys[k] >> GRANULE_SHIFT;
        for (u32 n = g_track.buckets[granule_hash(granule)]; n != NO_NODE; n = g_track.nodes[n].next) {
            const GranuleNode& node = g_track.nodes[n];
            const Watch& w = g_track.watches[node.watch];
            if (node.granule != granule || !w.trap || *report_count == MAX_REPORTS)
                continue;
            if (watch_covers(w, keys[k])) // spans are host page aligned
                reports[(*report_count)++] = {w.base, w.size, w.client};
        }
    }
}

bool tracking_single_step(EXCEPTION_POINTERS* ep) {
    u64 pages[2] = {g_step_page[0].get(), g_step_page[1].get()};
    if (!pages[0])
        return false;
    if (ep->ContextRecord->Rip == g_step_ip.get()) { // a repeated string store isn't done yet
        ep->ContextRecord->EFlags |= TRAP_FLAG;
        return true;
    }
    u64 keys[2] = {g_step_key[0].get(), g_step_key[1].get()};
    ep->ContextRecord->EFlags &= ~TRAP_FLAG;
    for (u32 k = 0; k < 2; k++) {
        g_step_page[k].set(0);
        g_step_key[k].set(0);
    }
    // Protected again before the report, so a store the report doesn't see faults.
    Report reports[MAX_REPORTS];
    u32 report_count = 0;
    VaRunList restore_runs;
    u64 stripe_mask[4];
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 now[2];
    step_pages_now(pages, now);
    AcquireSRWLockShared(&g_track.lock);
    finish_trapped_pages(pages, keys, now, reports, &report_count, &restore_runs);
    mark_runs_in_flight(restore_runs, stripe_mask);
    ReleaseSRWLockShared(&g_track.lock);
    sync_va_runs(restore_runs, stripe_mask);
    ReleaseSRWLockShared(&g_mem.range_lock);
    for (u32 i = 0; i < report_count && g_track.store_listener; i++)
        g_track.store_listener(reports[i].base, reports[i].size);
    return true;
}

// --- device writes -----------------------------------------------------------------------------------

struct DeviceWrites {
    HANDLE done;
    MemSpan* spans;
    u32 count;
    u64 lo, hi; // bounds of the address spans
    bool frames; // some spans are frame spans
};

static struct {
    DeviceWrites* groups;
    u32 count;
    u32 capacity;
    SRWLOCK lock;
} g_device = {nullptr, 0, 0, SRWLOCK_INIT};

void mem_expect_device_writes(void* done, const MemSpan* spans, u32 count) {
    DeviceWrites g = {done, (MemSpan*)malloc((usize)count * sizeof(MemSpan)), count, UINT64_MAX, 0, false};
    if (!g.spans)
        FATAL("out of memory for device writes");
    memcpy(g.spans, spans, (usize)count * sizeof(MemSpan));
    for (u32 i = 0; i < count; i++) {
        if (spans[i].frames) {
            g.frames = true;
            continue;
        }
        g.lo = spans[i].base < g.lo ? spans[i].base : g.lo;
        g.hi = spans[i].base + spans[i].size > g.hi ? spans[i].base + spans[i].size : g.hi;
    }
    AcquireSRWLockExclusive(&g_device.lock);
    if (g_device.count == g_device.capacity) {
        u32 capacity = g_device.capacity ? g_device.capacity * 2 : 64;
        DeviceWrites* grown = (DeviceWrites*)realloc(g_device.groups, capacity * sizeof(DeviceWrites));
        if (!grown)
            FATAL("out of memory for device writes");
        g_device.groups = grown;
        g_device.capacity = capacity;
    }
    g_device.groups[g_device.count++] = g;
    ReleaseSRWLockExclusive(&g_device.lock);
}

bool mem_device_writes_outstanding() {
    return *(volatile u32*)&g_device.count != 0;
}

bool mem_device_writes_pending(u64 base, u64 size) {
    if (!mem_device_writes_outstanding())
        return false;
    u64 end = base + size;
    bool pending = false;
    AcquireSRWLockShared(&g_device.lock);
    for (u32 i = 0; i < g_device.count && !pending; i++) {
        const DeviceWrites& g = g_device.groups[i];
        if (g.lo >= end || g.hi <= base)
            continue;
        for (u32 k = 0; k < g.count && !pending; k++)
            pending = !g.spans[k].frames && g.spans[k].base < end && g.spans[k].base + g.spans[k].size > base;
    }
    ReleaseSRWLockShared(&g_device.lock);
    return pending;
}

bool mem_device_writes_pending_frame(u64 pfn) {
    if (!mem_device_writes_outstanding())
        return false;
    bool pending = false;
    AcquireSRWLockShared(&g_device.lock);
    for (u32 i = 0; i < g_device.count && !pending; i++) {
        const DeviceWrites& g = g_device.groups[i];
        if (!g.frames)
            continue;
        for (u32 k = 0; k < g.count && !pending; k++) {
            const MemSpan& sp = g.spans[k];
            u64 pages = (sp.size + MEM_PAGE_SIZE - 1) / MEM_PAGE_SIZE << MEM_PAGE_NUMBER_SHIFT;
            pending = sp.frames && pfn >= sp.base && pfn < sp.base + pages;
        }
    }
    ReleaseSRWLockShared(&g_device.lock);
    return pending;
}

void mem_poll_device_writes() {
    if (!mem_device_writes_outstanding())
        return;
    for (;;) {
        // One finished group at a time, reported without the lock held.
        DeviceWrites finished = {};
        AcquireSRWLockExclusive(&g_device.lock);
        for (u32 i = 0; i < g_device.count; i++) {
            if (WaitForSingleObject(g_device.groups[i].done, 0) != WAIT_OBJECT_0)
                continue;
            finished = g_device.groups[i];
            memmove(&g_device.groups[i], &g_device.groups[i + 1],
                    (g_device.count - i - 1) * sizeof(DeviceWrites));
            g_device.count--;
            break;
        }
        ReleaseSRWLockExclusive(&g_device.lock);
        if (!finished.done)
            return;
        CloseHandle(finished.done);
        for (u32 k = 0; k < finished.count; k++)
            notify_write(finished.spans[k].base, finished.spans[k].size,
                         finished.spans[k].frames ? MEM_DEVICE_WROTE_FRAMES : MEM_DEVICE_WROTE);
        free(finished.spans);
    }
}

// --- where frames show -------------------------------------------------------------------------------

u32 mem_frame_addresses(u64 pfn, u64* vas, u32 max) {
    u32 n = 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 id = pfn >> MEM_PAGE_NUMBER_SHIFT;
    bool valid = !(pfn & ((1u << MEM_PAGE_NUMBER_SHIFT) - 1)) && id && id < g_mem.total_pages;
    if (valid && g_mem.frame_va[id]) {
        if (n < max)
            vas[n] = g_mem.frame_va[id];
        n++;
        for (u32 idx = g_mem.frame_alias_head[id]; idx != ALIAS_NONE; idx = g_mem.alias_nodes[idx].next) {
            u64 ava = g_mem.alias_nodes[idx].va;
            if (ava == g_mem.frame_va[id])
                continue;
            if (n < max)
                vas[n] = ava;
            n++;
        }
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    return n;
}
