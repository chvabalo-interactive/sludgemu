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
// VirtualProtect runs outside the tracking lock under per-64 KiB stripe locks while range_lock is
// still held (never hold g_track.lock and any stripe lock together; multi-stripe coalescing acquires
// stripe locks strictly in ascending stripe-index order).
// Listeners are called with no locks held.

#include <intrin.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "common/thread_slot.h"
#include "core/memory_internal.h"
#include "core/store_patch.h"

#define CANON_FRAME      (1ull << 62) // canonical addresses of physical memory: frame ID and offset
#define FRAME_HOST_PAGES (MEM_PAGE_SIZE / HOST_PAGE)
#define GRANULE_SHIFT    16 // granules of the watch index: one frame, or 64 KiB of other memory
#define VA_BUCKET_SHIFT  20 // 1 MiB buckets for reported VA overlap queries
#define NO_NODE          0xFFFFFFFFu
#define MAX_REPORTS      16

// A host page's count: the watches and traps covering it, and above them whether it is taken and whether an
// access watch is on it.
#define TAKEN      0x8000u
#define ACCESS     0x4000u
#define COUNT_MASK 0x3FFFu

// What the CPU may do on a page.
enum Level { LEVEL_WRITE, LEVEL_READ, LEVEL_NONE };

static u32 level_of(u16 count) {
    return (count & (TAKEN | ACCESS)) ? LEVEL_NONE : (count & COUNT_MASK) ? LEVEL_READ : LEVEL_WRITE;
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
    u32 prev_base;
    u32 first_node;    // head of this watch's nodes in g_track.nodes
    u32 first_va_node; // head of this watch's nodes in g_track.va_nodes
};

static const Span* watch_spans(const Watch& w) {
    return w.span_count <= 1 ? &w.inline_span : w.spans;
}

template <typename T, u32 N> struct SmallList {
    T inline_items[N];
    T* items;
    u32 count;
    u32 capacity;

    SmallList() : items(inline_items), count(0), capacity(N) {}
    ~SmallList() {
        if (items != inline_items)
            free(items);
    }
    void push(const T& item) {
        if (count == capacity) {
            u32 next = capacity * 2;
            T* grown = (T*)malloc((usize)next * sizeof(T));
            if (!grown)
                FATAL("out of memory for write tracking");
            memcpy(grown, items, (usize)count * sizeof(T));
            if (items != inline_items)
                free(items);
            items = grown;
            capacity = next;
        }
        items[count++] = item;
    }
    T* detach_heap() {
        if (items == inline_items)
            return nullptr;
        T* out = items;
        items = inline_items;
        capacity = N;
        return out;
    }
};

using SpanList = SmallList<Span, 16>;

// Fine-grained 64 KiB VA stripe locks decouple VirtualProtect from g_track.lock.
#define PROTECT_STRIPE_SHIFT 16u
#define PROTECT_STRIPE_SIZE  (1ull << PROTECT_STRIPE_SHIFT)
#define PROTECT_STRIPES      2048u
#define PROTECT_MASK_WORDS   (PROTECT_STRIPES / 64u)
#define MAX_COALESCE_STRIPES 32u
#define MAX_COALESCE_CHUNK   ((u64)MAX_COALESCE_STRIPES * PROTECT_STRIPE_SIZE)

enum InFlightKind : u8 {
    IN_FLIGHT_RELAX = 1,
    IN_FLIGHT_TIGHTEN = 2,
    IN_FLIGHT_BOTH = 3,
};

struct alignas(64) ProtectStripeLock {
    SRWLOCK lock;
    volatile long in_flight_tighten; // tightening (LEVEL_READ / LEVEL_NONE) VirtualProtects in flight
    volatile long in_flight_relax;   // relaxing (LEVEL_WRITE / give-back) VirtualProtects in flight
};
static ProtectStripeLock g_protect_locks[PROTECT_STRIPES];
alignas(64) static volatile long g_any_tighten_in_flight = 0;
alignas(64) static volatile long g_any_relax_in_flight = 0;
alignas(64) static volatile long g_writes_held_count = 0;

static inline bool any_relax_in_flight() {
    return *(const volatile long*)&g_any_relax_in_flight != 0;
}

static inline u32 protect_stripe_index(u64 block) {
    return (u32)((block ^ (block >> 11)) & (PROTECT_STRIPES - 1));
}

static SRWLOCK* protect_stripe_lock(u64 va) {
    return &g_protect_locks[protect_stripe_index(va >> PROTECT_STRIPE_SHIFT)].lock;
}

struct StripeTrack {
    u16 single_stripe;
    u8 count; // 0 = none, 1 = single_stripe only, 2 = multi (use mask)
    u8 kind;  // InFlightKind
    u64 mask[PROTECT_MASK_WORDS];
};

// Which watches cover a granule: doubly-linked chained hashing, nodes from a pool,
// also linked per-watch via `watch_next` for O(1) removal in end_watch().
struct GranuleNode {
    u64 granule;
    u32 watch;
    u32 next;
    u32 prev;
    u32 watch_next;
};

struct Report {
    u64 base, size;
    u32 client;
};

using ReportList = SmallList<Report, 64>;

static void notify_write(u64 base, u64 size, MemWriteKind kind, u32 client = MEM_WRITE_ALL_CLIENTS);

struct WriteListenerEntry {
    MemWriteListener fn;
    u32 client; // MEM_WRITE_ALL_CLIENTS: receives all clients' watch reports
};

static struct {
    SRWLOCK lock;
    volatile long live;  // watches and traps there are: none means no fault can be ours
    volatile long taken; // host pages taken
    volatile long access; // host pages with an access watch
    WriteListenerEntry write_listeners[8];
    MemStoreListener store_listener;
    MemTakenListener taken_listener;
    MemAccessListener access_listener;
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
static ThreadSlot g_last_fast_race_page;
static ThreadSlot g_last_fast_race_rip;
static volatile long g_step_active = 0;

// Stores sent around a watch (see "stores sent around a watch" below).
#define SERVE_THREADS 256u // threads that may have such a store in flight; more go without

// Every such store reads the client, the generation and the epoch, on many threads at once: each has cache
// lines of its own, so that a change of one (or another thread's flight) doesn't make the others miss.
static struct {
    alignas(64) u32 client; // whose watches are passed this way; 0: nobody's
    ThreadSlot thread;
    alignas(64) ServeThread* volatile threads[SERVE_THREADS];
    volatile long thread_count;
    // Anything a remembered answer depends on changed: watches, taken pages, mappings (bumped with the
    // tracking lock or the range lock held exclusively).
    alignas(64) volatile LONG64 generation;
    alignas(64) volatile LONG64 epoch; // the client took its reports (mem_served_reports_taken)
} g_serve;

// Waits for the stores in flight to pages of `spans` (canonical; nullptr: to any page) to be done and
// reported. The caller changed what such stores look at first (the generation or the epoch), then called
// FlushProcessWriteBuffers. No lock held that a store's report takes.
//
// A store publishes its flight, then looks, and one of the two sides must see the other. The stores run
// millions of times a second and this a few hundred times, so the order is paid for here: every processor
// that runs one of our threads is made to finish its writes. A thread that looked before that has its
// flight visible below; one that looks after it sees the change.
static void wait_served_stores(const Span* spans, u32 count) {
    u32 threads = (u32)g_serve.thread_count;
    threads = threads < SERVE_THREADS ? threads : SERVE_THREADS;
    for (u32 k = 0; k < threads; k++) {
        const ServeThread* t = g_serve.threads[k];
        // `served` tells one store from the thread's next to the same page. It is read first: if it is of
        // an earlier store than `flight`, the wait ends early only once that one ended too.
        u64 served = t ? *(const volatile u64*)&t->served : 0;
        LONG64 token = t ? t->flight : 0;
        if (!token)
            continue;
        u64 page = (u64)token & ~(u64)(HOST_PAGE - 1);
        bool ours = !spans;
        for (u32 i = 0; i < count && !ours; i++)
            ours = spans[i].start <= page && page < spans[i].end;
        for (u32 spins = 0; ours && t->flight == token && *(const volatile u64*)&t->served == served;
             spins++) {
            if (spins < 64)
                _mm_pause();
            else
                SwitchToThread();
        }
    }
}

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
        g_protect_locks[i].in_flight_tighten = 0;
        g_protect_locks[i].in_flight_relax = 0;
    }
    g_any_tighten_in_flight = 0;
    g_any_relax_in_flight = 0;
    g_step_active = 0;
    for (u32 i = 0; i < 2; i++) {
        g_step_page[i].init();
        g_step_key[i].init();
    }
    g_step_ip.init();
    g_serve.thread.init();
    g_last_fast_race_page.init();
    g_last_fast_race_rip.init();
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

static void notify_write(u64 base, u64 size, MemWriteKind kind, u32 client) {
    for (u32 i = 0; i < ARRAY_COUNT(g_track.write_listeners); i++) {
        MemWriteListener listener = g_track.write_listeners[i].fn;
        u32 filter = g_track.write_listeners[i].client;
        if (!listener)
            continue;
        if (client != MEM_WRITE_ALL_CLIENTS && filter != MEM_WRITE_ALL_CLIENTS && filter != client)
            continue;
        if (kind == MEM_STORE_SERVED && filter != client)
            continue; // news only to the client that asked for stores to be served
        listener(base, size, kind);
    }
}

void mem_set_store_listener(MemStoreListener listener) {
    g_track.store_listener = listener;
}

void mem_set_taken_listener(MemTakenListener listener) {
    g_track.taken_listener = listener;
}

void mem_set_access_listener(MemAccessListener listener) {
    g_track.access_listener = listener;
}

// Whether any fault can be tracking's.
static bool tracking_active() {
    return g_track.live || g_track.taken || g_track.access;
}

// --- canonical addresses -----------------------------------------------------------------------------

// Frame ID mapped at `page` using only `g_mem.range_lock` (g_mem.real_to_id[real] is written once
// before `real` is published in s->regions and never cleared while mapped).
static inline u32 frame_at_range_locked(const RangeSlot* s, u32 page, bool backed_only) {
    if (s->pending && s->pending[page] != MEM_INVALID_PFN)
        return backed_only ? MEM_INVALID_PFN : s->pending[page];
    const MemRegion& r = s->regions[region_find(s, page)];
    if (r.pfn == REGION_PLACEHOLDER)
        return MEM_INVALID_PFN;
    return *(const volatile u32*)&g_mem.real_to_id[r.pfn + (page - r.first_page)];
}

// The canonical address of title address `va` in range `s`, or 0 if no memory is there (an unmapped
// page; with `backed`, also a frame not backed yet). Range lock held, phys lock not held.
static u64 canonical(const RangeSlot* s, u64 va, bool backed) {
    if (s->info.flags & MEM_RANGE_SHIFTED) {
        va += s->shift;
        s = find_range_locked((const void*)va);
    }
    if (!(s->info.flags & MEM_RANGE_PLACEHOLDER))
        return va;
    u32 page = (u32)((va - (u64)s->info.base) >> MEM_PAGE_SHIFT);
    u32 id = frame_at_range_locked(s, page, backed);
    if (id == MEM_INVALID_PFN)
        return 0;
    return CANON_FRAME | ((u64)id << MEM_PAGE_SHIFT) | (va & (MEM_PAGE_SIZE - 1));
}

// The address listeners hear of for title address `va`: they find what a shifted range shows only through
// the range it shows it from. No locks held.
static u64 reported_address(u64 va) {
    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked((const void*)va);
    if (s && s->info.flags & MEM_RANGE_SHIFTED)
        va += s->shift;
    ReleaseSRWLockShared(&g_mem.range_lock);
    return va;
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
    if (start >= end)
        return;
    if (s->info.flags & MEM_RANGE_SHIFTED) {
        start += s->shift;
        end += s->shift;
        s = find_range_locked((const void*)start);
    }
    bool placeholder = (s->info.flags & MEM_RANGE_PLACEHOLDER) != 0;
    if (!placeholder) {
        if (start < end) {
            if (out->count && out->items[out->count - 1].end == start)
                out->items[out->count - 1].end = end;
            else
                out->push({start, end});
        }
        return;
    }
    u32 page = (u32)((start - (u64)s->info.base) >> MEM_PAGE_SHIFT);
    u32 r = region_find(s, page);
    u32 r_end = region_end(s, r);
    for (u64 va = start; va < end;) {
        u64 stop = ALIGN_DOWN(va, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
        stop = stop < end ? stop : end;
        while (page >= r_end && r + 1 < s->region_count) {
            r++;
            r_end = region_end(s, r);
        }
        u32 id = MEM_INVALID_PFN;
        if (s->pending && s->pending[page] != MEM_INVALID_PFN)
            id = s->pending[page];
        else if (s->regions[r].pfn != REGION_PLACEHOLDER)
            id = *(const volatile u32*)&g_mem
                      .real_to_id[s->regions[r].pfn + (page - s->regions[r].first_page)];
        if (id != MEM_INVALID_PFN) {
            u64 key = CANON_FRAME | ((u64)id << MEM_PAGE_SHIFT) | (va & (MEM_PAGE_SIZE - 1));
            if (out->count && out->items[out->count - 1].end == key)
                out->items[out->count - 1].end = key + (stop - va);
            else
                out->push({key, key + (stop - va)});
        }
        va = stop;
        page++;
    }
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

static inline u16* page_count_in_range(const RangeSlot* s, u64 key) {
    if (key & CANON_FRAME)
        return &g_track.frame_counts[(key & ~CANON_FRAME) / HOST_PAGE];
    u16* wc = s ? (u16*)*(void* volatile*)&s->watch_counts : nullptr;
    return wc ? &wc[(key - (u64)s->info.base) / HOST_PAGE] : nullptr;
}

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
static void note_protected(u64 start, u64 end, bool is_protected);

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
    if (start >= end)
        return;
    u32 writable = mapping_protect(s) & 0xFF;
    u32 to = level == LEVEL_NONE                       ? PAGE_NOACCESS
             : level == LEVEL_READ && protectable(s) ? read_only(s)
                                                     : writable;
    bool tightening = to != writable;
    if (tightening) {
        InterlockedIncrement(&g_any_tighten_in_flight);
        note_protected(start, end, true);
    } else {
        note_protected(start, end, false);
    }
    DWORD old;
    if (s->info.flags & MEM_RANGE_PLACEHOLDER) {
        u32 page = (u32)((start - (u64)s->info.base) >> MEM_PAGE_SHIFT);
        u32 r = region_find(s, page);
        for (u64 va = start; va < end;) {
            u32 r_end = region_end(s, r);
            u64 stop = (u64)page_va(s, r_end);
            stop = stop < end ? stop : end;
            if (s->regions[r].pfn != REGION_PLACEHOLDER) {
                if (!VirtualProtect((void*)va, stop - va, to, &old))
                    LOG_W_ONCE("memory", "cannot change the protection of %p (+0x%llx) for write tracking (%lu)",
                               (void*)va, stop - va, GetLastError());
            }
            va = stop;
            if (va < end && r + 1 < s->region_count)
                r++;
        }
        if (tightening)
            InterlockedDecrement(&g_any_tighten_in_flight);
        return;
    }
    if (s->custom_protect) {
        protect_va_query(s, start, end, to);
        if (tightening)
            InterlockedDecrement(&g_any_tighten_in_flight);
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
    if (tightening)
        InterlockedDecrement(&g_any_tighten_in_flight);
}

// Address ranges whose protection changed, collected under g_track.lock and applied after releasing
// g_track.lock via sync_va_runs() under per-64 KiB stripe locks.
struct VaRun {
    u64 start, end, canon_start;
    const RangeSlot* range;
    bool give;
};

using VaRunList = SmallList<VaRun, 32>;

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

static bool va_range_has_in_flight(u64 start, u64 end, bool tighten) {
    if (tighten ? *(const volatile long*)&g_any_tighten_in_flight == 0
                : *(const volatile long*)&g_any_relax_in_flight == 0)
        return false;
    u64 b0 = start >> PROTECT_STRIPE_SHIFT;
    u64 b1 = (end - 1) >> PROTECT_STRIPE_SHIFT;
    // The stripe hash folds high block bits in, so a run of PROTECT_STRIPES blocks need not reach every
    // stripe: ranges that long look at all of them.
    if (b1 - b0 + 1 >= PROTECT_STRIPES) {
        for (u32 i = 0; i < PROTECT_STRIPES; i++) {
            const ProtectStripeLock& p = g_protect_locks[i];
            if ((tighten ? p.in_flight_tighten : p.in_flight_relax) != 0)
                return true;
        }
        return false;
    }
    for (u64 b = b0; b <= b1; b++) {
        const ProtectStripeLock& p = g_protect_locks[protect_stripe_index(b)];
        if ((tighten ? p.in_flight_tighten : p.in_flight_relax) != 0)
            return true;
    }
    return false;
}

// The addresses showing canonical pages [key, key + size), as runs, where ranges protect pages at
// `level`; giving pages back (`give`), every range that took them. When `only_in_flight` is set, only
// pushes runs touching a stripe with an in-flight VirtualProtect of the requested direction (handles
// multi-frame CANON_FRAME spans). Range lock held, tracking lock held exclusively.
static void add_addresses(u64 key, u64 size, u32 level, bool give, VaRunList* runs,
                          bool only_in_flight = false, bool in_flight_tighten = true) {
    if (!size)
        return;
    auto maybe_push = [&](u64 start, u64 end, u64 canon_start, u64 range_va) {
        if (only_in_flight && !va_range_has_in_flight(start, end, in_flight_tighten))
            return;
        const RangeSlot* s = range_of(range_va);
        if (s && (give ? takeable(s) : protects(s, level)))
            runs->push({start, end, canon_start, s, give});
    };
    if (!(key & CANON_FRAME)) {
        maybe_push(key, key + size, key, key);
        return;
    }
    u64 end = key + size;
    for (u64 cur = key; cur < end;) {
        u64 stop = end;
        if (only_in_flight) {
            u64 frame_end = ALIGN_DOWN(cur, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
            if (frame_end < stop)
                stop = frame_end;
        }
        u64 chunk = stop - cur;
        u64 frame = (cur & ~CANON_FRAME) >> MEM_PAGE_SHIFT;
        u64 offset = cur & (MEM_PAGE_SIZE - 1);
        u64 va = g_mem.frame_va[frame];
        if (va) {
            maybe_push(va + offset, va + offset + chunk, cur, va);
            for (u32 n = g_mem.frame_alias_head[frame]; n != ALIAS_NONE; n = g_mem.alias_nodes[n].next) {
                va = g_mem.alias_nodes[n].va;
                maybe_push(va + offset, va + offset + chunk, cur, va);
            }
        }
        cur = stop;
    }
}

static inline void inc_stripe_in_flight(u32 s, u8 kind) {
    if (kind & IN_FLIGHT_TIGHTEN)
        InterlockedIncrement(&g_protect_locks[s].in_flight_tighten);
    if (kind & IN_FLIGHT_RELAX)
        InterlockedIncrement(&g_protect_locks[s].in_flight_relax);
}

static inline void dec_stripe_in_flight(u32 s, u8 kind) {
    if (kind & IN_FLIGHT_TIGHTEN)
        InterlockedDecrement(&g_protect_locks[s].in_flight_tighten);
    if (kind & IN_FLIGHT_RELAX)
        InterlockedDecrement(&g_protect_locks[s].in_flight_relax);
}

// Marks all stripes touched by `runs` as having a pending VirtualProtect while g_track.lock is still
// held, so concurrent callers whose logical page level did not transition know to synchronize those
// stripes before returning.
static void mark_runs_in_flight(const VaRunList& runs, StripeTrack* track, InFlightKind kind) {
    if (!runs.count) {
        track->count = 0;
        track->kind = 0;
        return;
    }
    if (runs.count == 1) {
        const VaRun& r = runs.items[0];
        u64 b0 = r.start >> PROTECT_STRIPE_SHIFT;
        u64 b1 = (r.end - 1) >> PROTECT_STRIPE_SHIFT;
        if (b0 == b1) {
            u32 s = protect_stripe_index(b0);
            track->single_stripe = (u16)s;
            track->count = 1;
            track->kind = (u8)kind;
            inc_stripe_in_flight(s, (u8)kind);
            if (kind & IN_FLIGHT_TIGHTEN)
                InterlockedIncrement(&g_any_tighten_in_flight);
            if (kind & IN_FLIGHT_RELAX)
                InterlockedIncrement(&g_any_relax_in_flight);
            return;
        }
    }
    memset(track->mask, 0, sizeof(track->mask));
    u32 marked = 0, first_s = 0;
    for (u32 i = 0; i < runs.count && marked < PROTECT_STRIPES; i++) {
        const VaRun& r = runs.items[i];
        u64 b0 = r.start >> PROTECT_STRIPE_SHIFT;
        u64 b1 = (r.end - 1) >> PROTECT_STRIPE_SHIFT;
        for (u64 b = b0; b <= b1 && marked < PROTECT_STRIPES; b++) {
            u32 s = protect_stripe_index(b);
            u64 bit = 1ull << (s & 63);
            if (!(track->mask[s >> 6] & bit)) {
                track->mask[s >> 6] |= bit;
                inc_stripe_in_flight(s, (u8)kind);
                if (!marked)
                    first_s = s;
                marked++;
            }
        }
    }
    track->single_stripe = (u16)first_s;
    track->count = marked == 1 ? 1 : 2;
    track->kind = (u8)kind;
    if (kind & IN_FLIGHT_TIGHTEN)
        InterlockedIncrement(&g_any_tighten_in_flight);
    if (kind & IN_FLIGHT_RELAX)
        InterlockedIncrement(&g_any_relax_in_flight);
}

static void release_runs_in_flight(const StripeTrack& track) {
    if (!track.count)
        return;
    if (track.count == 1) {
        dec_stripe_in_flight(track.single_stripe, track.kind);
    } else {
        for (u32 w = 0; w < PROTECT_MASK_WORDS; w++) {
            u64 bits = track.mask[w];
            while (bits) {
                unsigned long bit = 0;
                _BitScanForward64(&bit, bits);
                bits &= bits - 1;
                dec_stripe_in_flight(w * 64 + (u32)bit, track.kind);
            }
        }
    }
    if (track.kind & IN_FLIGHT_TIGHTEN)
        InterlockedDecrement(&g_any_tighten_in_flight);
    if (track.kind & IN_FLIGHT_RELAX)
        InterlockedDecrement(&g_any_relax_in_flight);
}

static inline void publish_live_empty() {
    if (g_track.live_count == 0 && g_track.live)
        InterlockedExchange(&g_track.live, 0);
}

static int compare_runs(const void* a, const void* b) {
    u64 x = ((const VaRun*)a)->start, y = ((const VaRun*)b)->start;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void sync_stripe_run_locked(const VaRun& p, u64 va_lo, const RangeSlot*& cur_range, u64& cur_lo,
                                   u64& cur_hi, u32& cur_level) {
    const RangeSlot* s = p.range;
    bool is_frame = (p.canon_start & CANON_FRAME) != 0;
    const volatile u16* counts = nullptr;
    if (is_frame) {
        counts = &g_track.frame_counts[(p.canon_start & ~CANON_FRAME) / HOST_PAGE];
    } else {
        const u16* wc = *(const u16* volatile*)&s->watch_counts;
        if (wc)
            counts = &wc[(p.canon_start - (u64)s->info.base) / HOST_PAGE];
    }
    bool can_take = takeable(s);
    bool can_prot = protectable(s);
    if (counts && (p.start & (MEM_PAGE_SIZE - 1)) == 0 && (va_lo & (MEM_PAGE_SIZE - 1)) == 0 &&
        (p.end & (MEM_PAGE_SIZE - 1)) == 0 && (((uintptr_t)counts & 7u) == 0)) {
        const u64 k_ones = 0x0001000100010001ull;
        const u64 k_taken = 0x8000800080008000ull;
        for (u64 va = va_lo; va < p.end; va += MEM_PAGE_SIZE) {
            const volatile u16* chunk = &counts[(va - p.start) / HOST_PAGE];
            const volatile u64* qptr = (const volatile u64*)chunk;
            u64 q0 = qptr[0], q1 = qptr[1], q2 = qptr[2], q3 = qptr[3];
            u32 uniform = 0xFFFFFFFFu;
            if ((q0 | q1 | q2 | q3) == 0)
                uniform = LEVEL_WRITE;
            else if (q0 == k_ones && q1 == k_ones && q2 == k_ones && q3 == k_ones)
                uniform = LEVEL_READ;
            else if ((q0 & q1 & q2 & q3 & k_taken) == k_taken)
                uniform = LEVEL_NONE;
            if (uniform != 0xFFFFFFFFu) {
                bool ok = p.give ? can_take
                                 : (uniform == LEVEL_NONE ? can_take
                                                          : can_prot || (can_take && uniform == LEVEL_WRITE));
                if (ok) {
                    if (cur_range == s && cur_hi == va && cur_level == uniform) {
                        cur_hi = va + MEM_PAGE_SIZE;
                    } else {
                        if (cur_range)
                            protect_va(cur_range, cur_lo, cur_hi, cur_level);
                        cur_range = s;
                        cur_lo = va;
                        cur_hi = va + MEM_PAGE_SIZE;
                        cur_level = uniform;
                    }
                }
                continue;
            }
            for (u32 hp = 0; hp < FRAME_HOST_PAGES; hp++) {
                u64 hva = va + (u64)hp * HOST_PAGE;
                u32 level = level_of(chunk[hp]);
                bool ok = p.give ? can_take
                                 : (level == LEVEL_NONE ? can_take
                                                        : can_prot || (can_take && level == LEVEL_WRITE));
                if (!ok)
                    continue;
                if (cur_range == s && cur_hi == hva && cur_level == level) {
                    cur_hi = hva + HOST_PAGE;
                    continue;
                }
                if (cur_range)
                    protect_va(cur_range, cur_lo, cur_hi, cur_level);
                cur_range = s;
                cur_lo = hva;
                cur_hi = hva + HOST_PAGE;
                cur_level = level;
            }
        }
        return;
    }
    for (u64 va = va_lo; va < p.end; va += HOST_PAGE) {
        u16 cnt = counts ? counts[(va - p.start) / HOST_PAGE] : 0;
        u32 level = level_of(cnt);
        bool ok = p.give ? can_take
                         : (level == LEVEL_NONE ? can_take : can_prot || (can_take && level == LEVEL_WRITE));
        if (!ok)
            continue;
        if (cur_range == s && cur_hi == va && cur_level == level) {
            cur_hi = va + HOST_PAGE;
            continue;
        }
        // A protection change costs a TLB flush per call, not per page: where the run so far ends in this
        // same 64 KiB page and every host page between already wants the level this one gets, one call
        // covers both (the pages between are set to what they are). A unit watched part by part has its
        // written parts armed again that way with one call.
        if (cur_range == s && cur_level == level && counts && va > cur_hi &&
            (va & ~(u64)(MEM_PAGE_SIZE - 1)) == ((cur_hi - 1) & ~(u64)(MEM_PAGE_SIZE - 1)) &&
            (va & ~(u64)(MEM_PAGE_SIZE - 1)) == (p.start & ~(u64)(MEM_PAGE_SIZE - 1))) {
            bool same = true;
            for (u64 gap = cur_hi; same && gap < va; gap += HOST_PAGE)
                same = level_of(counts[((s64)gap - (s64)p.start) / (s64)HOST_PAGE]) == level;
            if (same) {
                cur_hi = va + HOST_PAGE;
                continue;
            }
        }
        if (cur_range)
            protect_va(cur_range, cur_lo, cur_hi, cur_level);
        cur_range = s;
        cur_lo = va;
        cur_hi = va + HOST_PAGE;
        cur_level = level;
    }
}

static bool collect_stripes_sorted(u64 start, u64 end, u16* stripes, u32* count, u32 cap) {
    u64 b0 = start >> PROTECT_STRIPE_SHIFT;
    u64 b1 = (end - 1) >> PROTECT_STRIPE_SHIFT;
    u32 n = *count;
    for (u64 b = b0; b <= b1; b++) {
        u16 s = (u16)protect_stripe_index(b);
        u32 pos = 0;
        while (pos < n && stripes[pos] < s)
            pos++;
        if (pos < n && stripes[pos] == s)
            continue;
        if (n == cap)
            return false;
        for (u32 m = n; m > pos; m--)
            stripes[m] = stripes[m - 1];
        stripes[pos] = s;
        n++;
    }
    *count = n;
    return true;
}

// A long batch lets mapping changes in now and then: it holds the range lock shared for every
// VirtualProtect, and a mapping change waiting for the lock holds up every fault behind it (SRW locks queue
// new shared owners behind a waiting exclusive one). The batch holds it at most this long at a time.
#define YIELD_US 50u

// Releases the range lock for whatever waits for it exclusively and takes it again. Runs whose range was
// released or remapped meanwhile are dropped (emptied): the mapping change set their pages' protection
// from the counts, as it does for any new view. A range that only moved in the sorted table (one before it
// was added or released) is found again: nobody else would protect its pages.
static void yield_range_lock(VaRun* runs, u32 count) {
    SmallList<u64, 64> generations;
    for (u32 k = 0; k < count; k++)
        generations.push(runs[k].range->va_generation);
    ReleaseSRWLockShared(&g_mem.range_lock);
    AcquireSRWLockShared(&g_mem.range_lock);
    for (u32 k = 0; k < count; k++) {
        VaRun& r = runs[k];
        if (!r.end) // dropped before: `range` is whatever is there now
            continue;
        const RangeSlot* range = r.range;
        if (range->va_generation != generations.items[k])
            range = find_range_locked((const void*)r.start);
        bool same = range && range->va_generation == generations.items[k] &&
                    (!(r.canon_start & CANON_FRAME) || canonical(range, r.start, true) == r.canon_start);
        if (same)
            r.range = range;
        else
            r.end = 0;
    }
}

// Synchronizes OS page protections for all collected VA runs to each page's current tracking level.
// Called with g_mem.range_lock held and g_track.lock NOT held; serializes VirtualProtect per 64 KiB
// VA stripe (acquiring multiple stripes strictly in ascending index order to coalesce contiguous
// multi-stripe runs into a single VirtualProtect call) so concurrent threads racing on the same page
// always converge on the latest count. With `yield` (long batches), lets mapping changes take the range
// lock between groups (yield_range_lock).
static void sync_va_runs(const VaRunList& raw_runs, const StripeTrack& track, bool yield = false) {
    if (!raw_runs.count)
        return;
    if (raw_runs.count == 1 && track.count == 1) {
        SRWLOCK* stripe = &g_protect_locks[track.single_stripe].lock;
        AcquireSRWLockExclusive(stripe);
        const RangeSlot* cur_range = nullptr;
        u64 cur_lo = 0, cur_hi = 0;
        u32 cur_level = LEVEL_WRITE;
        const VaRun& p = raw_runs.items[0];
        sync_stripe_run_locked(p, p.start, cur_range, cur_lo, cur_hi, cur_level);
        if (cur_range)
            protect_va(cur_range, cur_lo, cur_hi, cur_level);
        ReleaseSRWLockExclusive(stripe);
        release_runs_in_flight(track);
        return;
    }
    VaRunList pieces;
    for (u32 i = 0; i < raw_runs.count; i++) {
        const VaRun& r = raw_runs.items[i];
        for (u64 lo = r.start; lo < r.end;) {
            u64 chunk_end = (lo & ~(MAX_COALESCE_CHUNK - 1)) + MAX_COALESCE_CHUNK;
            u64 hi = r.end < chunk_end ? r.end : chunk_end;
            pieces.push({lo, hi, r.canon_start + (lo - r.start), r.range, r.give});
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
    u64 high_va = 0;
    u64 held_since = yield ? prof_now_qpc() : 0;
    for (u32 i = 0; i < pieces.count;) {
        if (yield && i && prof_qpc_to_us(prof_now_qpc() - held_since) >= YIELD_US) {
            yield_range_lock(pieces.items + i, pieces.count - i);
            held_since = prof_now_qpc();
        }
        if (pieces.items[i].end <= high_va) {
            i++;
            continue;
        }
        u64 first_lo = pieces.items[i].start < high_va ? high_va : pieces.items[i].start;
        u16 lock_stripes[MAX_COALESCE_STRIPES];
        u32 lock_count = 0;
        collect_stripes_sorted(first_lo, pieces.items[i].end, lock_stripes, &lock_count,
                               MAX_COALESCE_STRIPES);
        u64 group_end = pieces.items[i].end;
        const RangeSlot* group_range = pieces.items[i].range;
        u32 j = i + 1;
        while (j < pieces.count) {
            const VaRun& next = pieces.items[j];
            if (next.end <= group_end) {
                j++;
                continue;
            }
            u64 nlo = next.start < group_end ? group_end : next.start;
            if (next.range == group_range && next.start <= group_end) {
                u16 tmp[MAX_COALESCE_STRIPES];
                u32 tmp_count = lock_count;
                memcpy(tmp, lock_stripes, (usize)lock_count * sizeof(u16));
                if (!collect_stripes_sorted(nlo, next.end, tmp, &tmp_count, MAX_COALESCE_STRIPES))
                    break;
                memcpy(lock_stripes, tmp, (usize)tmp_count * sizeof(u16));
                lock_count = tmp_count;
                group_end = next.end;
                j++;
                continue;
            }
            if (lock_count == 1 &&
                (nlo >> PROTECT_STRIPE_SHIFT) == ((next.end - 1) >> PROTECT_STRIPE_SHIFT) &&
                protect_stripe_index(nlo >> PROTECT_STRIPE_SHIFT) == lock_stripes[0]) {
                group_end = next.end;
                group_range = next.range;
                j++;
                continue;
            }
            break;
        }
        for (u32 k = 0; k < lock_count; k++)
            AcquireSRWLockExclusive(&g_protect_locks[lock_stripes[k]].lock);
        const RangeSlot* cur_range = nullptr;
        u64 cur_lo = 0, cur_hi = 0;
        u32 cur_level = LEVEL_WRITE;
        for (u32 k = i; k < j; k++) {
            const VaRun& p = pieces.items[k];
            if (p.end <= high_va)
                continue;
            u64 va_lo = p.start < high_va ? high_va : p.start;
            high_va = p.end;
            sync_stripe_run_locked(p, va_lo, cur_range, cur_lo, cur_hi, cur_level);
        }
        if (cur_range)
            protect_va(cur_range, cur_lo, cur_hi, cur_level);
        for (u32 k = lock_count; k > 0; k--)
            ReleaseSRWLockExclusive(&g_protect_locks[lock_stripes[k - 1]].lock);
        i = j;
    }
    release_runs_in_flight(track);
}

// Adds `delta` (+1 or -1) to the counts of a span's pages; pages whose count leaves or reaches zero
// are collected as runs (taken ones stay as they are). A span lies in one range. Range lock held,
// tracking lock held exclusively.
static void count_span(const Span& sp, int delta, VaRunList* runs) {
    u16* counts = page_count(sp.start, true);
    if (!counts)
        return;
    u32 level = delta > 0 ? LEVEL_READ : LEVEL_WRITE;
    bool check_in_flight = delta > 0 && g_any_tighten_in_flight != 0;
    if ((sp.start & (MEM_PAGE_SIZE - 1)) == 0 && (sp.end & (MEM_PAGE_SIZE - 1)) == 0) {
        const u64 k_ones = 0x0001000100010001ull;
        bool is_frame = (sp.start & CANON_FRAME) != 0;
        u64 run_start = 0, run_end = 0;
        for (u64 page_key = sp.start; page_key < sp.end; page_key += MEM_PAGE_SIZE) {
            u16* pc = &counts[(page_key - sp.start) / HOST_PAGE];
            u64 q[4];
            memcpy(q, pc, sizeof(q));
            if (delta > 0 && (q[0] | q[1] | q[2] | q[3]) == 0) {
                u64 ones[4] = {k_ones, k_ones, k_ones, k_ones};
                memcpy(pc, ones, sizeof(ones));
                if (is_frame) {
                    if (run_end) {
                        add_addresses(run_start, run_end - run_start, level, false, runs);
                        run_end = 0;
                    }
                    add_addresses(page_key, MEM_PAGE_SIZE, LEVEL_READ, false, runs);
                } else if (run_end == page_key) {
                    run_end = page_key + MEM_PAGE_SIZE;
                } else {
                    if (run_end)
                        add_addresses(run_start, run_end - run_start, level, false, runs);
                    run_start = page_key;
                    run_end = page_key + MEM_PAGE_SIZE;
                }
                continue;
            }
            if (delta < 0 && q[0] == k_ones && q[1] == k_ones && q[2] == k_ones && q[3] == k_ones) {
                memset(pc, 0, sizeof(q));
                if (is_frame) {
                    if (run_end) {
                        add_addresses(run_start, run_end - run_start, level, false, runs);
                        run_end = 0;
                    }
                    add_addresses(page_key, MEM_PAGE_SIZE, LEVEL_WRITE, false, runs);
                } else if (run_end == page_key) {
                    run_end = page_key + MEM_PAGE_SIZE;
                } else {
                    if (run_end)
                        add_addresses(run_start, run_end - run_start, level, false, runs);
                    run_start = page_key;
                    run_end = page_key + MEM_PAGE_SIZE;
                }
                continue;
            }
            for (u32 hp = 0; hp < FRAME_HOST_PAGES; hp++) {
                u64 key = page_key + (u64)hp * HOST_PAGE;
                u16 before = pc[hp];
                pc[hp] = (u16)(delta > 0 ? before + 1 : before - 1);
                if (level_of(before) == level_of(pc[hp])) {
                    if (check_in_flight)
                        add_addresses(key, HOST_PAGE, level_of(pc[hp]), false, runs, true, true);
                    continue;
                }
                bool continues = run_end == key && (!is_frame || hp != 0);
                if (continues) {
                    run_end = key + HOST_PAGE;
                    continue;
                }
                if (run_end)
                    add_addresses(run_start, run_end - run_start, level, false, runs);
                run_start = key;
                run_end = key + HOST_PAGE;
            }
        }
        if (run_end)
            add_addresses(run_start, run_end - run_start, level, false, runs);
        return;
    }
    u64 run_start = 0, run_end = 0;
    for (u64 key = sp.start; key < sp.end; key += HOST_PAGE) {
        u16* c = &counts[(key - sp.start) / HOST_PAGE];
        u16 before = *c;
        *c = (u16)(delta > 0 ? before + 1 : before - 1);
        if (level_of(before) == level_of(*c)) {
            if (check_in_flight)
                add_addresses(key, HOST_PAGE, level_of(*c), false, runs, true, true);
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
// held, tracking lock held exclusively. `bit`: TAKEN, or ACCESS to start or end access watches the same way.
static void take_span(const Span& sp, bool take, u64* unchanged, VaRunList* runs, u16 bit = TAKEN) {
    u16* counts = page_count(sp.start, true);
    if (!counts) {
        *unchanged += (sp.end - sp.start) / HOST_PAGE;
        return;
    }
    bool check_in_flight = take ? (g_any_tighten_in_flight != 0) : true;
    u64 run_start = 0, run_end = 0;
    long taken_delta = 0;
    for (u64 key = sp.start; key < sp.end; key += HOST_PAGE) {
        u16* c = &counts[(key - sp.start) / HOST_PAGE];
        if (((*c & bit) != 0) == take) {
            *unchanged += 1;
            if (check_in_flight)
                add_addresses(key, HOST_PAGE, take ? LEVEL_NONE : level_of(*c), !take, runs, true, take);
            continue;
        }
        *c = (u16)(take ? *c | bit : *c & ~bit);
        taken_delta += take ? 1 : -1;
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
    if (taken_delta)
        InterlockedAdd(bit == TAKEN ? &g_track.taken : &g_track.access, taken_delta);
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
        u32 head = g_track.buckets[b];
        n.prev = NO_NODE;
        n.next = head;
        if (head != NO_NODE)
            g_track.nodes[head].prev = i;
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
    u32 head = g_track.buckets[b];
    g_track.nodes[n] = {granule, watch, head, NO_NODE, g_track.watches[watch].first_node};
    if (head != NO_NODE)
        g_track.nodes[head].prev = n;
    g_track.buckets[b] = n;
    g_track.watches[watch].first_node = n;
    g_track.node_count++;
}

static void index_remove_watch(u32 id) {
    u32 n = g_track.watches[id].first_node;
    g_track.watches[id].first_node = NO_NODE;
    while (n != NO_NODE) {
        GranuleNode& node = g_track.nodes[n];
        u32 next_in_watch = node.watch_next;
        u32 prev = node.prev;
        u32 next = node.next;
        if (prev != NO_NODE)
            g_track.nodes[prev].next = next;
        else
            g_track.buckets[granule_hash(node.granule)] = next;
        if (next != NO_NODE)
            g_track.nodes[next].prev = prev;
        node.watch = NO_NODE;
        node.next = g_track.free_node;
        node.prev = NO_NODE;
        node.watch_next = NO_NODE;
        g_track.free_node = n;
        g_track.node_count--;
        n = next_in_watch;
    }
}

// Calls index_add for every granule a watch's spans touch.
static void index_watch_add(u32 id) {
    const Watch& w = g_track.watches[id];
    const Span* sp = watch_spans(w);
    u64 last = ~0ull;
    for (u32 i = 0; i < w.span_count; i++) {
        for (u64 g = sp[i].start >> GRANULE_SHIFT; g <= (sp[i].end - 1) >> GRANULE_SHIFT; g++) {
            if (g == last)
                continue;
            index_add(g, id);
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
        u32 head = g_track.base_buckets[b];
        w.prev_base = NO_NODE;
        w.next_base = head;
        if (head != NO_NODE)
            g_track.watches[head].prev_base = i;
        g_track.base_buckets[b] = i;
    }
}

static void base_index_add(u32 id) {
    if (g_track.live_count >= (g_track.base_bucket_mask + 1) * 2)
        base_index_rehash(id);
    Watch& w = g_track.watches[id];
    u32 b = base_hash(w.base);
    u32 head = g_track.base_buckets[b];
    w.prev_base = NO_NODE;
    w.next_base = head;
    if (head != NO_NODE)
        g_track.watches[head].prev_base = id;
    g_track.base_buckets[b] = id;
}

static void base_index_remove(u32 id) {
    Watch& w = g_track.watches[id];
    u32 prev = w.prev_base;
    u32 next = w.next_base;
    if (prev != NO_NODE)
        g_track.watches[prev].next_base = next;
    else
        g_track.base_buckets[base_hash(w.base)] = next;
    if (next != NO_NODE)
        g_track.watches[next].prev_base = prev;
    w.prev_base = NO_NODE;
    w.next_base = NO_NODE;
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
        u32 head = g_track.va_buckets[b];
        n.prev = NO_NODE;
        n.next = head;
        if (head != NO_NODE)
            g_track.va_nodes[head].prev = i;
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
    u32 head = g_track.va_buckets[b];
    g_track.va_nodes[n] = {bucket, watch, head, NO_NODE, g_track.watches[watch].first_va_node};
    if (head != NO_NODE)
        g_track.va_nodes[head].prev = n;
    g_track.va_buckets[b] = n;
    g_track.watches[watch].first_va_node = n;
    g_track.va_node_count++;
}

static void va_index_remove_watch(u32 id) {
    u32 n = g_track.watches[id].first_va_node;
    g_track.watches[id].first_va_node = NO_NODE;
    while (n != NO_NODE) {
        GranuleNode& node = g_track.va_nodes[n];
        u32 next_in_watch = node.watch_next;
        u32 prev = node.prev;
        u32 next = node.next;
        if (prev != NO_NODE)
            g_track.va_nodes[prev].next = next;
        else
            g_track.va_buckets[va_hash(node.granule)] = next;
        if (next != NO_NODE)
            g_track.va_nodes[next].prev = prev;
        node.watch = NO_NODE;
        node.next = g_track.va_free_node;
        node.prev = NO_NODE;
        node.watch_next = NO_NODE;
        g_track.va_free_node = n;
        g_track.va_node_count--;
        n = next_in_watch;
    }
}

static void va_index_watch_add(u32 id) {
    const Watch& w = g_track.watches[id];
    if (!w.size)
        return;
    u64 first = w.base >> VA_BUCKET_SHIFT;
    u64 last = (w.base + w.size - 1) >> VA_BUCKET_SHIFT;
    for (u64 b = first; b <= last; b++)
        va_index_add(b, id);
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
static void add_watch_locked(u64 base, u64 size, const Span* src_spans, Span* owned_heap_spans,
                             u32 span_count, bool trap, u32 client, VaRunList* runs) {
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
    if (g_track.live_count == 0)
        InterlockedExchange(&g_track.live, 1);
    g_track.watches[id] = {base,   size,    stored_spans, inline_span, span_count, trap,
                           client, NO_NODE, NO_NODE,      NO_NODE,     NO_NODE,    NO_NODE};
    g_track.live_count++;
    base_index_add(id);
    va_index_watch_add(id);
    index_watch_add(id);
    const Span* sp = watch_spans(g_track.watches[id]);
    for (u32 i = 0; i < span_count; i++)
        count_span(sp[i], +1, runs);
}

// Ends watch `id`, collecting pages whose protection should change into `runs`, and adds it to
// `reports` unless null. Range lock held, tracking lock held exclusively. Callers must call
// publish_live_empty() after mark_runs_in_flight() before releasing g_track.lock.
static void end_watch(u32 id, ReportList* reports, VaRunList* runs) {
    Watch& w = g_track.watches[id];
    index_remove_watch(id);
    va_index_remove_watch(id);
    base_index_remove(id);
    g_track.live_count--;
    const Span* sp = watch_spans(w);
    for (u32 i = 0; i < w.span_count; i++)
        count_span(sp[i], -1, runs);
    if (reports)
        reports->push({w.base, w.size, w.client});
    if (w.spans)
        free(w.spans);
    w = {};
    w.next_free = g_track.free_watch;
    w.next_base = NO_NODE;
    w.prev_base = NO_NODE;
    w.first_node = NO_NODE;
    w.first_va_node = NO_NODE;
    g_track.free_watch = id;
}

// Ends the watches (not traps) covering canonical address `key`. Returns whether the page still has
// active protection counts (i.e. store traps). Range lock held, tracking lock held exclusively.
static bool end_watches_at(u64 key, const u16* count_ptr, ReportList* reports, VaRunList* runs) {
    u64 granule = key >> GRANULE_SHIFT;
    for (u32 n = g_track.buckets[granule_hash(granule)]; n != NO_NODE;) {
        const GranuleNode node = g_track.nodes[n];
        n = node.next;
        if (node.granule != granule)
            continue;
        const Watch& w = g_track.watches[node.watch];
        if (!w.trap && watch_covers(w, key)) {
            end_watch(node.watch, reports, runs);
            if (!count_ptr || !(*count_ptr & COUNT_MASK))
                return false;
            n = g_track.buckets[granule_hash(granule)]; // the chain changed: look again
        }
    }
    return count_ptr && (*count_ptr & COUNT_MASK);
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
                    // Only the watch's own nodes left the chain: go on from the next one unless that was one
                    // of them (buckets of one watch can share a chain). Starting over each time would make
                    // ending a bucket's many small watches quadratic.
                    if (n != NO_NODE && g_track.va_nodes[n].watch == NO_NODE)
                        n = g_track.va_buckets[va_hash(b)];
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
    InterlockedIncrement64(&g_serve.generation);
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
    StripeTrack stripe_track;
    AcquireSRWLockExclusive(&g_track.lock);
    InterlockedIncrement64(&g_serve.generation);
    u64 t3 = prof ? prof_now_qpc() : 0;
    if (count) {
        if (find_watch(start, size, trap, client) == NO_NODE) {
            Span* owned = count > 1 ? spans.detach_heap() : nullptr;
            add_watch_locked(start, size, owned ? owned : spans.items, owned, count, trap, client, &runs);
        } else if (g_any_tighten_in_flight != 0) {
            for (u32 i = 0; i < count; i++)
                add_addresses(spans.items[i].start, spans.items[i].end - spans.items[i].start, LEVEL_READ,
                              false, &runs, true, true);
        }
    }
    mark_runs_in_flight(runs, &stripe_track, IN_FLIGHT_TIGHTEN);
    u32 live_count = g_track.live_count;
    u64 t4 = prof ? prof_now_qpc() : 0;
    ReleaseSRWLockExclusive(&g_track.lock);
    u64 a0 = (prof && runs.count) ? prof_now_qpc() : 0;
    sync_va_runs(runs, stripe_track);
    u64 apply_ticks = a0 ? prof_now_qpc() - a0 : 0;
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (prof)
        record_track_prof(client, count, live_count, t1 - t0, t2 - t1, t3 - t2, t4 - t3, apply_ticks);
}

bool mem_write_watch_armed(const void* base, u64 size, u32 client) {
    AcquireSRWLockShared(&g_track.lock);
    bool armed = !g_any_tighten_in_flight && find_watch((u64)base, size, false, client) != NO_NODE;
    ReleaseSRWLockShared(&g_track.lock);
    return armed;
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
    StripeTrack stripe_track;
    AcquireSRWLockExclusive(&g_track.lock);
    InterlockedIncrement64(&g_serve.generation);
    u64 t2 = prof ? prof_now_qpc() : 0;
    u32 span_count = 0;
    u32 id = find_watch((u64)base, size, trap, client);
    if (id != NO_NODE) {
        span_count = g_track.watches[id].span_count;
        end_watch(id, nullptr, &runs);
    }
    mark_runs_in_flight(runs, &stripe_track, IN_FLIGHT_RELAX);
    publish_live_empty();
    u32 live_count = g_track.live_count;
    u64 t3 = prof ? prof_now_qpc() : 0;
    ReleaseSRWLockExclusive(&g_track.lock);
    u64 a0 = (prof && runs.count) ? prof_now_qpc() : 0;
    sync_va_runs(runs, stripe_track);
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
static bool take_or_give(const void* base, u64 size, bool take, u16 bit = TAKEN) {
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
    StripeTrack stripe_track;
    AcquireSRWLockExclusive(&g_track.lock);
    InterlockedIncrement64(&g_serve.generation);
    u64 t3 = prof ? prof_now_qpc() : 0;
    for (u32 i = 0; i < spans.count; i++)
        take_span(spans.items[i], take, &unchanged, &runs, bit);
    mark_runs_in_flight(runs, &stripe_track, take ? IN_FLIGHT_TIGHTEN : IN_FLIGHT_RELAX);
    u32 live_count = g_track.live_count;
    u64 t4 = prof ? prof_now_qpc() : 0;
    ReleaseSRWLockExclusive(&g_track.lock);
    u64 a0 = (prof && runs.count) ? prof_now_qpc() : 0;
    sync_va_runs(runs, stripe_track);
    u64 apply_ticks = a0 ? prof_now_qpc() - a0 : 0;
    if (take) {
        FlushProcessWriteBuffers();
        wait_served_stores(spans.items, spans.count);
    }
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

void mem_watch_accesses(const void* base, u64 size) {
    take_or_give(base, size, true, ACCESS);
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

    SmallList<Span, 256> spans;

    // Lock order: range_lock shared -> track.lock exclusive (frame_at_range_locked needs only range_lock).
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 t1 = prof ? prof_now_qpc() : 0;
    const RangeSlot* last_range = nullptr;
    bool any_take = false;
    bool any_watch = false;
    bool any_unwatch = false;

    for (u32 i = 0; i < count; i++) {
        const MemWatchTakeOp& op = ops[i];
        u64 start = (u64)op.base;
        prep[i] = {start, op.size, spans.count, 0, false, op.watch, op.take};
        if (op.unwatch && !op.watch && !op.take) {
            any_unwatch = true; // found by its reported range under the tracking lock (find_watch)
            continue;
        }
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

        u64 aligned_start = start & ~(u64)(HOST_PAGE - 1);
        u64 aligned_end = ALIGN_UP(end, (u64)HOST_PAGE);
        if (!(s->info.flags & (MEM_RANGE_PLACEHOLDER | MEM_RANGE_SHIFTED))) {
            spans.push({aligned_start, aligned_end});
            prep[i].span_count = 1;
            continue;
        }
        if ((s->info.flags & MEM_RANGE_PLACEHOLDER) &&
            (aligned_start >> MEM_PAGE_SHIFT) == ((aligned_end - 1) >> MEM_PAGE_SHIFT)) {
            u32 page = (u32)((aligned_start - (u64)s->info.base) >> MEM_PAGE_SHIFT);
            u32 id = frame_at_range_locked(s, page, false);
            if (id != MEM_INVALID_PFN) {
                u64 off = aligned_start & (MEM_PAGE_SIZE - 1);
                u64 key = CANON_FRAME | ((u64)id << MEM_PAGE_SHIFT) | off;
                spans.push({key, key + (aligned_end - aligned_start)});
                prep[i].span_count = 1;
            }
            continue;
        }
        SpanList tmp;
        canonical_spans(s, start, end, &tmp);
        for (u32 k = 0; k < tmp.count; k++)
            spans.push(tmp.items[k]);
        prep[i].span_count = tmp.count;
    }

    u64 t2 = prof ? prof_now_qpc() : 0;
    u64 t3 = t2, t4 = t2;
    u64 apply_ticks = 0;
    u32 live_count = 0;

    if (any_take || any_watch || any_unwatch) {
        VaRunList runs;
        StripeTrack stripe_track;
        AcquireSRWLockExclusive(&g_track.lock);
        InterlockedIncrement64(&g_serve.generation);
        t3 = prof ? prof_now_qpc() : 0;
        if (any_unwatch) {
            // Sub-pass B0: watches ending go first, so pages watched again by this batch keep a count all
            // along (protection settles at the end, from the counts).
            for (u32 i = 0; i < count; i++) {
                const MemWatchTakeOp& op = ops[i];
                if (!op.unwatch || op.watch || op.take)
                    continue;
                u32 id = find_watch((u64)op.base, op.size, false, watch_client);
                if (watched_out)
                    watched_out[i] = id != NO_NODE;
                if (id != NO_NODE)
                    end_watch(id, nullptr, &runs);
            }
        }
        if (any_take) {
            // Sub-pass B1: take first so watched+taken pages transition straight to PAGE_NOACCESS once.
            for (u32 i = 0; i < count; i++) {
                const PreparedOp& p = prep[i];
                if (!p.valid || !p.take)
                    continue;
                u64 unchanged = 0;
                for (u32 k = 0; k < p.span_count; k++)
                    take_span(spans.items[p.span_first + k], true, &unchanged, &runs);
                if (taken_out)
                    taken_out[i] = (unchanged == 0);
            }
        }
        if (any_watch) {
            // Sub-pass B2: arm watches; pages already TAKEN emit no redundant LEVEL_READ runs.
            bool check_in_flight = g_any_tighten_in_flight != 0;
            for (u32 i = 0; i < count; i++) {
                const PreparedOp& p = prep[i];
                if (!p.valid || !p.watch || !p.span_count)
                    continue;
                if (find_watch(p.start, p.size, false, watch_client) != NO_NODE) {
                    if (watched_out)
                        watched_out[i] = true;
                    if (check_in_flight) {
                        for (u32 k = 0; k < p.span_count; k++) {
                            const Span& sp = spans.items[p.span_first + k];
                            add_addresses(sp.start, sp.end - sp.start, LEVEL_READ, false, &runs, true, true);
                        }
                    }
                    continue;
                }
                add_watch_locked(p.start, p.size, &spans.items[p.span_first], nullptr, p.span_count, false,
                                 watch_client, &runs);
            }
        }
        // Ended watches may leave pages writable: both directions are in flight then.
        mark_runs_in_flight(runs, &stripe_track, any_unwatch ? IN_FLIGHT_BOTH : IN_FLIGHT_TIGHTEN);
        publish_live_empty();
        live_count = g_track.live_count;
        t4 = prof ? prof_now_qpc() : 0;
        ReleaseSRWLockExclusive(&g_track.lock);
        if (runs.count) {
            u64 a0 = prof ? prof_now_qpc() : 0;
            sync_va_runs(runs, stripe_track, true);
            if (prof)
                apply_ticks = prof_now_qpc() - a0;
        }
        if (any_take)
            FlushProcessWriteBuffers();
        for (u32 i = 0; any_take && i < count; i++) {
            if (prep[i].valid && prep[i].take)
                wait_served_stores(&spans.items[prep[i].span_first], prep[i].span_count);
        }
    }
    ReleaseSRWLockShared(&g_mem.range_lock);

    if (prep != stack_prep)
        free(prep);

    if (prof && (any_take || any_watch))
        record_track_prof(watch_client, spans.count, live_count, t1 - t0, t2 - t1, t3 - t2, t4 - t3,
                          apply_ticks);
}

static bool page_taken(u64 key);

void mem_end_write_watches(const void* base, u64 size) {
    if (!size || (!tracking_active() && !any_relax_in_flight()))
        return;
    ReportList reports;
    u64 start = (u64)base & ~(u64)(HOST_PAGE - 1), end = (u64)base + size;
    // Taken pages there (by title address, a host page each) are given back before the kernel writes.
    u64* taken = nullptr;
    u32 taken_count = 0;
    bool access_ended = false;
    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked(base);
    if (s) {
        end = end < (u64)s->info.base + s->info.size ? end : (u64)s->info.base + s->info.size;
        SpanList spans;
        canonical_spans(s, start, end, &spans);
        VaRunList runs;
        StripeTrack stripe_track;
        AcquireSRWLockExclusive(&g_track.lock);
        InterlockedIncrement64(&g_serve.generation);
        if (g_track.live) {
            for (u32 i = 0; i < spans.count; i++) {
                for (u64 key = spans.items[i].start; key < spans.items[i].end; key += HOST_PAGE) {
                    const u16* c = page_count_in_range(s, key);
                    if (c && (*c & COUNT_MASK))
                        (void)end_watches_at(key, c, &reports, &runs);
                }
            }
        }
        for (u32 i = 0; g_track.access && i < spans.count; i++) {
            u64 unchanged = 0;
            take_span(spans.items[i], false, &unchanged, &runs, ACCESS);
            access_ended |= unchanged != (spans.items[i].end - spans.items[i].start) / HOST_PAGE;
        }
        for (u32 i = 0; i < spans.count; i++)
            add_addresses(spans.items[i].start, spans.items[i].end - spans.items[i].start, LEVEL_WRITE, false,
                          &runs, true, false);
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
        mark_runs_in_flight(runs, &stripe_track, IN_FLIGHT_RELAX);
        publish_live_empty();
        ReleaseSRWLockExclusive(&g_track.lock);
        sync_va_runs(runs, stripe_track);
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    report_writes(reports);
    if (access_ended && g_track.access_listener)
        g_track.access_listener(reported_address(start), end - start, false);
    for (u32 i = 0; i < taken_count && g_track.taken_listener; i++)
        g_track.taken_listener((const void*)reported_address(taken[i]));
    free(taken);
}

void mem_flush_taken_pages(const void* base, u64 size) {
    if (!g_track.taken || !size || !g_track.taken_listener)
        return;
    u64 start = (u64)base & ~(u64)(HOST_PAGE - 1);
    u64 end = (u64)base + size;
    if (end < start)
        return;
    SmallList<u64, 16> taken;
    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked(base);
    if (s && s->info.flags & MEM_RANGE_SHIFTED) {
        start += s->shift;
        end += s->shift;
        s = find_range_locked((const void*)start);
    }
    if (s) {
        u64 range_end = (u64)s->info.base + s->info.size;
        if (end > range_end)
            end = range_end;
        if (end > start) {
            u64 aligned_end = ALIGN_UP(end, (u64)HOST_PAGE);
            if (s->info.flags & MEM_RANGE_PLACEHOLDER) {
                struct PageKey {
                    u64 va;
                    u64 key;
                };
                SmallList<PageKey, 16> pks;
                for (u64 va = start; va < aligned_end;) {
                    u32 page = (u32)((va - (u64)s->info.base) >> MEM_PAGE_SHIFT);
                    u64 page_stop = ALIGN_DOWN(va, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
                    if (page_stop > aligned_end)
                        page_stop = aligned_end;
                    u32 id = frame_at_range_locked(s, page, true);
                    if (id != MEM_INVALID_PFN) {
                        for (u64 pva = va; pva < page_stop; pva += HOST_PAGE)
                            pks.push({pva, CANON_FRAME | ((u64)id << MEM_PAGE_SHIFT) |
                                               (pva & (MEM_PAGE_SIZE - 1))});
                    }
                    va = page_stop;
                }
                if (pks.count) {
                    AcquireSRWLockShared(&g_track.lock);
                    for (u32 i = 0; i < pks.count; i++) {
                        if (page_taken(pks.items[i].key))
                            taken.push(pks.items[i].va);
                    }
                    ReleaseSRWLockShared(&g_track.lock);
                }
            } else {
                AcquireSRWLockShared(&g_track.lock);
                for (u64 va = start; va < aligned_end; va += HOST_PAGE) {
                    if (page_taken(va))
                        taken.push(va);
                }
                ReleaseSRWLockShared(&g_track.lock);
            }
        }
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    for (u32 i = 0; i < taken.count && g_track.taken_listener; i++)
        g_track.taken_listener((const void*)taken.items[i]);
}

// --- hooks from the rest of the memory system --------------------------------------------------------

// Gives [start, end) of a view just mapped `level` (read-only or no access). (The range's region list
// catches up after the mapping, so protect_va can't go by it yet.)
static void protect_new_view(const RangeSlot* s, u64 start, u64 end, u32 level) {
    InterlockedIncrement(&g_any_tighten_in_flight);
    note_protected(start, end, true);
    DWORD old;
    if (!VirtualProtect((void*)start, end - start, level == LEVEL_NONE ? PAGE_NOACCESS : read_only(s), &old))
        LOG_W_ONCE("memory", "cannot change the protection of %p (+0x%llx) for access tracking (%lu)",
                   (void*)start, end - start, GetLastError());
    InterlockedDecrement(&g_any_tighten_in_flight);
}

void tracking_view_mapped(const RangeSlot* s, u32 first_page, u32 count, u32 real) {
    // The view starts with the range's own protection, whatever was protected at its addresses before.
    u64 view = (u64)page_va(s, first_page);
    note_protected(view, view + (u64)count * MEM_PAGE_SIZE, false);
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
    note_protected(lo, hi, false);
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

void tracking_mapping_changed(const MemChange* changes, u32 count) {
    if (g_track.live) {
        VaRunList runs;
        StripeTrack stripe_track;
        AcquireSRWLockShared(&g_mem.range_lock);
        AcquireSRWLockExclusive(&g_track.lock);
        InterlockedIncrement64(&g_serve.generation);
        for (u32 i = 0; i < count; i++) {
            u64 start = (u64)changes[i].base;
            end_watches_reporting_in(start, start + changes[i].size, false, &runs);
        }
        mark_runs_in_flight(runs, &stripe_track, IN_FLIGHT_RELAX);
        publish_live_empty();
        ReleaseSRWLockExclusive(&g_track.lock);
        sync_va_runs(runs, stripe_track);
        ReleaseSRWLockShared(&g_mem.range_lock);
    }
    report_dropped(); // these, and those of a range just released
}

void tracking_range_released(RangeSlot* s) {
    if (g_track.live) {
        VaRunList runs;
        StripeTrack stripe_track;
        AcquireSRWLockExclusive(&g_track.lock);
        InterlockedIncrement64(&g_serve.generation);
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
        mark_runs_in_flight(runs, &stripe_track, IN_FLIGHT_RELAX);
        publish_live_empty();
        ReleaseSRWLockExclusive(&g_track.lock);
        sync_va_runs(runs, stripe_track);
    }
    if (s->watch_counts) {
        long taken = 0, access = 0;
        for (u64 i = 0; i < s->info.size / HOST_PAGE; i++) {
            taken += (s->watch_counts[i] & TAKEN) != 0;
            access += (s->watch_counts[i] & ACCESS) != 0;
        }
        InterlockedAdd(&g_track.taken, -taken);
        InterlockedAdd(&g_track.access, -access);
    }
    free(s->watch_counts);
    s->watch_counts = nullptr;
    note_protected((u64)s->info.base, (u64)s->info.base + s->info.size, false);
}

void tracking_frame_freed(u32 id) {
    if (!g_track.taken && !g_track.access)
        return;
    u16* c = &g_track.frame_counts[(u64)id * FRAME_HOST_PAGES];
    for (u32 p = 0; p < FRAME_HOST_PAGES; p++) {
        if (c[p] & TAKEN) {
            c[p] &= ~TAKEN;
            InterlockedDecrement(&g_track.taken);
        }
        if (c[p] & ACCESS) {
            c[p] &= ~ACCESS;
            InterlockedDecrement(&g_track.access);
        }
    }
}

bool tracking_frame_taken(u32 id) {
    if (!g_track.taken || !g_track.frame_counts)
        return false;
    static_assert(FRAME_HOST_PAGES == 16, "tracking_frame_taken expects 16 host pages per 64 KiB frame");
    constexpr u64 k_taken_mask = (u64)TAKEN | ((u64)TAKEN << 16) | ((u64)TAKEN << 32) | ((u64)TAKEN << 48);
    const u64* w = (const u64*)&g_track.frame_counts[(u64)id * FRAME_HOST_PAGES];
    return ((w[0] | w[1] | w[2] | w[3]) & k_taken_mask) != 0;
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

static bool page_access_watched(u64 key) {
    const u16* c = page_count(key, false);
    return c && (*c & ACCESS);
}

// Ends the access watch on the page of a faulting access, if there is one: the access is retried, and what
// else protects the page claims it then.
static bool end_access_watch(u64 addr, bool read) {
    if (!g_track.access)
        return false;
    u64 page = addr & ~(u64)(HOST_PAGE - 1);
    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked((const void*)addr);
    u64 key = s ? canonical(s, page, true) : 0;
    AcquireSRWLockShared(&g_track.lock);
    bool watched = key && page_access_watched(key);
    ReleaseSRWLockShared(&g_track.lock);
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (!watched)
        return false;
    take_or_give((const void*)page, HOST_PAGE, false, ACCESS);
    if (g_track.access_listener) // after the watch ended: one armed again on hearing of it stays
        g_track.access_listener(reported_address(addr), 1, read);
    return true;
}

bool tracking_access_fault(u64 addr, u32* range_flags) {
    if (end_access_watch(addr, true))
        return true;
    if (!g_track.taken)
        return false;
    u64 page = addr & ~(u64)(HOST_PAGE - 1);
    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked((const void*)addr);
    if (range_flags)
        *range_flags = s ? s->info.flags : 0;
    u64 key = s ? canonical(s, page, true) : 0;
    bool taken = false;
    if (key) {
        AcquireSRWLockShared(&g_track.lock);
        const u16* c = page_count_in_range(s, key);
        taken = c && (*c & TAKEN);
        ReleaseSRWLockShared(&g_track.lock);
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (!taken)
        return false;
    if (!g_track.taken_listener) {
        LOG_E("memory", "access to a taken page at %p with nobody to give it back", (void*)addr);
        return false;
    }
    g_track.taken_listener((const void*)reported_address(addr)); // gives the page back; the access is retried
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

// --- stores sent around a watch ----------------------------------------------------------------------
//
// A watch ended by a CPU store costs a fault and two protection changes, and titles keep small fields
// (counts, flags, record headers) on pages the GPU reads. Title code that keeps storing to watched pages
// is patched (core/store_patch): its stores ask here where to go. A store of at most 8 bytes to a page
// only watches of one client protect goes to our own writable view of the same memory: the page stays
// read-only, the watch stays armed, and the client is told the page was written (MEM_STORE_SERVED).
// Only watches of the client that asked for it (mem_serve_stores) are passed this way.
//
// A page being taken must not get such a store after its taker read it: a store in flight is published
// (ServeThread::flight) before the page's counts are checked, and takers wait for the flights on their
// pages once the pages are marked taken (wait_served_stores).
void mem_serve_stores(u32 client) {
    g_serve.client = client;
}

// Pages write tracking has protected, one bit per 4 KiB of address space, for the patched stores' first
// look: a table of bitmaps by GiB, made where tracking protects something. A bit may lag behind the
// protection either way (see store_patch.cpp), so it is written without the locks of its readers.
static volatile LONG64* g_protected_tables[TRACKING_PROTECTED_TABLES];

void* const* tracking_protected_tables() {
    return (void* const*)g_protected_tables;
}

static void note_protected(u64 start, u64 end, bool is_protected) {
    for (u64 va = start; va < end;) {
        u64 table = va >> 30;
        u64 stop = (table + 1) << 30;
        stop = stop < end ? stop : end;
        if (table >= TRACKING_PROTECTED_TABLES)
            return;
        volatile LONG64* bits = g_protected_tables[table];
        if (!bits) {
            if (!is_protected) {
                va = stop;
                continue;
            }
            void* made = VirtualAlloc(nullptr, TRACKING_PROTECTED_TABLE_PAGES / 8, MEM_RESERVE | MEM_COMMIT,
                                      PAGE_READWRITE);
            if (!made)
                return; // its stores fault as unpatched ones do
            if (InterlockedCompareExchangePointer((void* volatile*)&g_protected_tables[table], made, nullptr))
                VirtualFree(made, 0, MEM_RELEASE);
            bits = g_protected_tables[table];
        }
        u64 first = (va >> 12) & (TRACKING_PROTECTED_TABLE_PAGES - 1);
        u64 count = (stop - va + HOST_PAGE - 1) >> 12;
        for (u64 bit = first; bit < first + count;) {
            u64 in_word = 64 - (bit & 63);
            u64 n = first + count - bit < in_word ? first + count - bit : in_word;
            u64 mask = (n == 64 ? ~0ull : ((1ull << n) - 1)) << (bit & 63);
            if (is_protected)
                InterlockedOr64(&bits[bit >> 6], (LONG64)mask);
            else
                InterlockedAnd64(&bits[bit >> 6], (LONG64)~mask);
            bit += n;
        }
        va = stop;
    }
}

// Our own writable address of the memory at title address `addr`, or nullptr. Range lock held.
static u8* served_store_view(const RangeSlot* s, u64 addr, u64 key) {
    if (s->info.flags & MEM_RANGE_PLACEHOLDER) {
        u32 real = g_mem.id_to_real[(key & ~CANON_FRAME) >> MEM_PAGE_SHIFT];
        return real == MEM_INVALID_PFN ? nullptr
                                       : g_mem.linear + (u64)real * MEM_PAGE_SIZE + (addr & (MEM_PAGE_SIZE - 1));
    }
    if (!(s->info.flags & MEM_RANGE_SECTION) || !s->host)
        return nullptr;
    // A page not committed yet (a watch may cover one) isn't there in our view either: its first store
    // faults at the title's address, where the page is committed.
    if (!range_page_committed(s, (addr - (u64)s->info.base) / HOST_PAGE))
        return nullptr;
    return s->host + (addr - (u64)s->info.base);
}

static ServeThread* serve_thread() {
    ServeThread* t = (ServeThread*)g_serve.thread.get();
    if (!t) {
        // Not the C heap: the storing thread may be anywhere in title code.
        t = (ServeThread*)VirtualAlloc(nullptr, sizeof(ServeThread), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!t)
            return nullptr;
        u32 index = (u32)InterlockedIncrement(&g_serve.thread_count) - 1;
        t->listed = index < SERVE_THREADS;
        if (t->listed)
            g_serve.threads[index] = t;
        g_serve.thread.set((uptr)t);
    }
    return t;
}

u64 mem_stores_served() {
    u64 total = 0;
    u32 threads = (u32)g_serve.thread_count;
    for (u32 i = 0; i < threads && i < SERVE_THREADS; i++)
        if (ServeThread* t = g_serve.threads[i])
            total += t->served;
    return total;
}

// A page is reported once per epoch. A store reads the epoch after its flight is published, so one whose
// flight isn't seen here reads the new epoch and reports its page again; the others are waited for, and
// what they stored is there for the client to read.
void mem_served_reports_taken() {
    InterlockedIncrement64(&g_serve.epoch);
    FlushProcessWriteBuffers();
    wait_served_stores(nullptr, 0);
}

ServeGateInfo tracking_serve_gate_info() {
    return {g_serve.thread.index(), &g_serve.generation, &g_serve.epoch};
}

void tracking_ranges_changed() {
    InterlockedIncrement64(&g_serve.generation);
}

// Where a patched store goes. The common case takes no lock: the thread remembers, page by page, the
// answer tracking gave, which holds while g_serve.generation stands. The flight is published before the
// generation is read, and whoever takes a page bumps the generation before it looks for flights: one of
// the two sees the other (see wait_served_stores). The gates of patched stores do the common case themselves.
u8* tracking_patched_store_begin(u64 addr, u32 size) {
    u8* own = (u8*)addr;
    if (!g_serve.client || (addr & (HOST_PAGE - 1)) + size > HOST_PAGE)
        return own;
    ServeThread* t = serve_thread();
    if (!t || t->active || !t->listed)
        return own;
    u64 page = addr & ~(u64)(HOST_PAGE - 1);
    ServeCacheEntry* e = &t->cache[(page >> 12) % SERVE_CACHE];
    if (e->page == page) {
        InterlockedExchange64(&t->flight, (LONG64)e->token);
        if (e->generation == g_serve.generation) {
            t->active = true;
            t->current = e;
            return (u8*)(addr + e->to_view);
        }
        t->flight = 0;
    }
    e->page = 0;
    LONG64 generation = g_serve.generation; // before anything below is looked at
    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked((const void*)addr);
    u64 key = s ? canonical(s, page, true) : 0;
    const u16* peek = key ? page_count_in_range(s, key) : nullptr;
    u16 peeked = peek ? *(const volatile u16*)peek : 0;
    u8* view = (peeked & COUNT_MASK) && !(peeked & TAKEN) ? served_store_view(s, addr, key) : nullptr;
    if (!view) {
        ReleaseSRWLockShared(&g_mem.range_lock);
        return own;
    }
    // In flight from here: a taker that marks the page after the check below waits for the store.
    InterlockedExchange64(&t->flight, (LONG64)(key | 1));
    u32 report_count = 0;
    AcquireSRWLockShared(&g_track.lock);
    const u16* count = page_count_in_range(s, key);
    u32 watches = 0;
    bool serve = count && !(*count & TAKEN) && (*count & COUNT_MASK);
    u64 granule = key >> GRANULE_SHIFT;
    for (u32 n = g_track.buckets[granule_hash(granule)]; serve && n != NO_NODE; n = g_track.nodes[n].next) {
        const GranuleNode& node = g_track.nodes[n];
        const Watch& w = g_track.watches[node.watch];
        if (node.granule != granule || !watch_covers(w, key))
            continue;
        watches++;
        if (w.trap || w.client != g_serve.client || w.span_count != 1 || report_count == SERVE_REPORTS) {
            serve = false;
            break;
        }
        // The page as the client's watch names it (its address may be another view of the memory).
        u64 base = (w.base & ~(u64)(HOST_PAGE - 1)) + (key - w.inline_span.start);
        t->reports[report_count++] = {base, HOST_PAGE, w.client};
    }
    serve = serve && watches == (u32)(*count & COUNT_MASK);
    ReleaseSRWLockShared(&g_track.lock);
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (!serve) {
        t->flight = 0;
        return own;
    }
    t->active = true;
    t->report_count = report_count;
    t->current = nullptr;
    if (report_count == 1) {
        *e = {page, key | 1, (u64)view - addr, generation, -1, t->reports[0].base};
        t->current = e;
    }
    return view;
}

// The store is done: it is reported before it stops being in flight (a taker waiting for it finds the
// report). A remembered page is reported once per epoch of the client (see mem_served_reports_taken).
// Plain stores end it: they become visible after the store's own bytes, and nothing this thread reads next
// depends on a taker having seen them.
void tracking_patched_store_end() {
    ServeThread* t = (ServeThread*)g_serve.thread.get();
    if (!t || !t->active)
        return;
    _ReadWriteBarrier();
    t->active = false;
    if (ServeCacheEntry* e = t->current) {
        LONG64 epoch = g_serve.epoch;
        if (e->reported != epoch) {
            e->reported = epoch;
            notify_write(e->report, HOST_PAGE, MEM_STORE_SERVED, g_serve.client);
        }
    } else {
        for (u32 i = 0; i < t->report_count; i++)
            notify_write(t->reports[i].base, t->reports[i].size, MEM_STORE_SERVED, t->reports[i].client);
    }
    *(volatile u64*)&t->served = t->served + 1;
    t->flight = 0;
}

static bool page_protected_hint(u64 va) {
    u64 table = va >> 30;
    const volatile LONG64* bits = table < TRACKING_PROTECTED_TABLES ? g_protected_tables[table] : nullptr;
    u64 bit = (va >> 12) & (TRACKING_PROTECTED_TABLE_PAGES - 1);
    return bits && (bits[bit >> 6] >> (bit & 63) & 1);
}

static bool protected_tables_overlap(const void* addr, u64 size) {
    u64 start = (u64)addr;
    u64 end = start + size;
    if (end < start)
        end = ~0ull;
    u64 va = start & ~(u64)(HOST_PAGE - 1);
    while (va < end) {
        u64 table = va >> 30;
        if (table >= TRACKING_PROTECTED_TABLES)
            return false;
        const volatile LONG64* bits = g_protected_tables[table];
        u64 table_end = (table + 1) << 30;
        if (!bits) {
            va = table_end;
            continue;
        }
        u64 stop = end < table_end ? end : table_end;
        while (va < stop) {
            u64 bit = (va >> 12) & (TRACKING_PROTECTED_TABLE_PAGES - 1);
            u64 word_idx = bit >> 6;
            u64 bit_in_word = bit & 63;
            u64 word_end = ((va & ~((64ull << 12) - 1)) + (64ull << 12));
            u64 seg_stop = stop < word_end ? stop : word_end;
            u64 pages = ((seg_stop - va) + HOST_PAGE - 1) >> 12;
            u64 mask = pages >= 64 ? ~0ull : (((1ull << pages) - 1ull) << bit_in_word);
            if (((u64)bits[word_idx] & mask) != 0)
                return true;
            va = word_end;
        }
    }
    return false;
}

bool mem_write_watched_hint(const void* addr, u64 size) {
    if (!g_serve.client || !size)
        return false;
    return protected_tables_overlap(addr, size);
}

bool mem_any_protection_active(const void* addr, u64 size) {
    if (!size)
        return false;
    if (*(const volatile long*)&g_any_tighten_in_flight != 0 ||
        *(const volatile long*)&g_writes_held_count != 0)
        return true;
    return protected_tables_overlap(addr, size);
}

// One page's piece of a copy or fill: through our view if tracking sends it there.
static void write_piece(u8* dst, const u8* src, u8 value, u32 size) {
    if (!page_protected_hint((u64)dst)) {
        if (src)
            memmove(dst, src, size);
        else
            memset(dst, value, size);
        return;
    }
    // Nothing may fault between the begin and the end: whoever takes the page waits for the store, and a
    // fault reading the source (a page the GPU has, say) would wait for them. So the source is read first.
    u8 piece[HOST_PAGE];
    if (src)
        memcpy(piece, src, size);
    u8* to = tracking_patched_store_begin((u64)dst, size);
    if (src)
        memcpy(to, piece, size);
    else
        memset(to, value, size);
    if (to != dst)
        tracking_patched_store_end();
}

void mem_copy_around_watches(void* dst, const void* src, u64 size) {
    u8* d = (u8*)dst;
    const u8* s = (const u8*)src;
    if ((u64)(d - s) >= size) {
        // Forward: the destination doesn't start inside the source.
        while (size) {
            u64 piece = HOST_PAGE - ((u64)d & (HOST_PAGE - 1));
            piece = piece < size ? piece : size;
            write_piece(d, s, 0, (u32)piece);
            d += piece;
            s += piece;
            size -= piece;
        }
        return;
    }
    while (size) {
        u64 piece = (((u64)d + size - 1) & (HOST_PAGE - 1)) + 1;
        piece = piece < size ? piece : size;
        size -= piece;
        write_piece(d + size, s + size, 0, (u32)piece);
    }
}

void mem_fill_around_watches(void* dst, u8 value, u64 size) {
    u8* d = (u8*)dst;
    while (size) {
        u64 piece = HOST_PAGE - ((u64)d & (HOST_PAGE - 1));
        piece = piece < size ? piece : size;
        write_piece(d, nullptr, value, (u32)piece);
        d += piece;
        size -= piece;
    }
}

bool tracking_write_fault(EXCEPTION_POINTERS* ep, u64 addr, bool* was_taken, u32* range_flags) {
    if (was_taken)
        *was_taken = false;
    if (!tracking_active())
        return false;
    if (end_access_watch(addr, false))
        return true;
    u64 page = addr & ~(u64)(HOST_PAGE - 1);
    ReportList reports;
    VaRunList runs;
    StripeTrack stripe_track;
    stripe_track.count = 0;
    stripe_track.kind = 0;
    bool handled = false, trapped = false, is_taken = false, need_race_check = false;
    Report stores[MAX_REPORTS];
    u32 store_count = 0;
    u64 stepped[2] = {0, 0};
    if (g_step_active) {
        stepped[0] = g_step_page[0].get();
        stepped[1] = g_step_page[1].get();
    }
    u64 stepped_now[2] = {0, 0};
    u64 first_step = stepped[0];
    bool known_step = false;
    bool restored = false; // pages of a finished trap protected again: a tightening change

    AcquireSRWLockShared(&g_mem.range_lock);
    const RangeSlot* s = find_range_locked((const void*)addr);
    if (range_flags)
        *range_flags = s ? s->info.flags : 0;
    u64 key = s ? canonical(s, page, true) : 0;
    if (key && (stepped[0] || stepped[1]))
        step_pages_now(stepped, stepped_now);

    const u16* race_count_ptr = nullptr;
    u32 race_stripe_idx = 0;
    bool race_relax_busy = false, race_tighten_busy = false;
    if (key) {
        const u16* peek_ptr = page_count_in_range(s, key);
        u16 peek_val = peek_ptr ? *(const volatile u16*)peek_ptr : 0;
        if (peek_val == 0) {
            // Shared-lock race check: avoid exclusive g_track.lock when another thread already
            // cleared this page's watch count. Acquiring g_track.lock shared guarantees any prior
            // exclusive watch-ending thread has already executed mark_runs_in_flight().
            AcquireSRWLockShared(&g_track.lock);
            const u16* count_ptr = page_count_in_range(s, key);
            u16 count_val = count_ptr ? *count_ptr : 0;
            if (count_val == 0) {
                race_count_ptr = count_ptr;
                race_stripe_idx = protect_stripe_index(page >> PROTECT_STRIPE_SHIFT);
                race_relax_busy = g_protect_locks[race_stripe_idx].in_flight_relax != 0;
                race_tighten_busy = g_protect_locks[race_stripe_idx].in_flight_tighten != 0;
                need_race_check = true;
            }
            ReleaseSRWLockShared(&g_track.lock);
        }
        if (!need_race_check) {
            AcquireSRWLockExclusive(&g_track.lock);
            InterlockedIncrement64(&g_serve.generation);
            const u16* count_ptr = page_count_in_range(s, key);
            u16 count_val = count_ptr ? *count_ptr : 0;
            if (g_track.taken && (count_val & TAKEN)) {
                is_taken = true;
            } else if (count_val & COUNT_MASK) {
                trapped = end_watches_at(key, count_ptr, &reports, &runs);
                handled = true;
                if (!trapped && ep)
                    store_patch_note(ep->ContextRecord->Rip); // lock-free: a site that keeps doing this is patched
                // Only traps left: the store runs alone with the page writable (taken pages were handled
                // above).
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
                            InterlockedAdd(&g_step_active, -2);
                            u32 runs_before = runs.count;
                            finish_trapped_pages(done, done_keys, stepped_now, stores, &store_count, &runs);
                            restored = runs.count != runs_before;
                            first_step = 0;
                        } else {
                            LOG_E("memory", "a store at %p reaches a third trapped page",
                                  (void*)ep->ContextRecord->Rip);
                            handled = false;
                        }
                    }
                }
                mark_runs_in_flight(runs, &stripe_track, restored ? IN_FLIGHT_BOTH : IN_FLIGHT_RELAX);
                publish_live_empty();
            } else {
                race_count_ptr = count_ptr;
                race_stripe_idx = protect_stripe_index(page >> PROTECT_STRIPE_SHIFT);
                race_relax_busy = g_protect_locks[race_stripe_idx].in_flight_relax != 0;
                race_tighten_busy = g_protect_locks[race_stripe_idx].in_flight_tighten != 0;
                need_race_check = true;
            }
            ReleaseSRWLockExclusive(&g_track.lock);
        }
    }

    if (is_taken) {
        ReleaseSRWLockShared(&g_mem.range_lock);
        if (!g_track.taken_listener) {
            LOG_E("memory", "access to a taken page at %p with nobody to give it back", (void*)addr);
            return false;
        }
        g_track.taken_listener(
            (const void*)reported_address(addr)); // gives the page back; the access is retried
        if (was_taken)
            *was_taken = true;
        return true;
    }

    if (runs.count)
        sync_va_runs(runs, stripe_track);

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
            InterlockedIncrement(&g_step_active);
            if (!first_step)
                g_step_ip.set(ep->ContextRecord->Rip);
        }
        ReleaseSRWLockExclusive(stripe);
        if (handled)
            ep->ContextRecord->EFlags |= TRAP_FLAG;
    } else if (need_race_check) {
        // Another thread cleared or changed the page's tracking count since it faulted. Wait shared on
        // the stripe lock only when a VirtualProtect is actually in flight on this stripe, and skip
        // VirtualQuery when our own metadata proves the page is writable (guarded against repeat faults
        // at the same (page, rip) on this thread).
        u64 rip = ep->ContextRecord->Rip;
        bool expected_writable = protectable(s) && !s->custom_protect &&
                                 ((s->info.flags & MEM_RANGE_PLACEHOLDER) ||
                                  range_page_committed(s, (page - (u64)s->info.base) / HOST_PAGE));
        bool not_repeat = g_last_fast_race_page.get() != page || g_last_fast_race_rip.get() != rip;
        if (!race_relax_busy && !race_tighten_busy) {
            if (expected_writable && not_repeat) {
                g_last_fast_race_page.set(page);
                g_last_fast_race_rip.set(rip);
                handled = true;
            } else {
                g_last_fast_race_page.set(0);
                handled = access_allowed((const void*)addr, 1);
            }
        } else {
            ProtectStripeLock& psl = g_protect_locks[race_stripe_idx];
            AcquireSRWLockShared(&psl.lock);
            ReleaseSRWLockShared(&psl.lock);
            if (psl.in_flight_relax == 0 && psl.in_flight_tighten == 0 &&
                (!race_count_ptr || *(const volatile u16*)race_count_ptr == 0) && expected_writable &&
                not_repeat) {
                g_last_fast_race_page.set(page);
                g_last_fast_race_rip.set(rip);
                handled = true;
            } else {
                g_last_fast_race_page.set(0);
                handled = access_allowed((const void*)addr, 1);
                // If a relaxing thread incremented in_flight_relax under g_track.lock but had not yet
                // entered its stripe lock when we passed through, wait briefly under range_lock shared
                // instead of falling back to an exclusive range_lock stall in memory.cpp.
                for (u32 tries = 0; !handled && tries < 8 && psl.in_flight_relax != 0; tries++) {
                    SwitchToThread();
                    AcquireSRWLockShared(&psl.lock);
                    ReleaseSRWLockShared(&psl.lock);
                    handled = access_allowed((const void*)addr, 1);
                }
            }
        }
    } else if (handled && g_last_fast_race_page.get() == page) {
        g_last_fast_race_page.set(0);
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
    bool claims = c && ((*c & (TAKEN | ACCESS)) || (write && (*c & COUNT_MASK)));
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
        restore_runs->push({pages[k], pages[k] + HOST_PAGE, keys[k], s, false});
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
    if (!g_step_active)
        return false;
    u64 pages[2] = {g_step_page[0].get(), g_step_page[1].get()};
    if (!pages[0])
        return false;
    if (ep->ContextRecord->Rip == g_step_ip.get()) { // a repeated string store isn't done yet
        ep->ContextRecord->EFlags |= TRAP_FLAG;
        return true;
    }
    u64 keys[2] = {g_step_key[0].get(), g_step_key[1].get()};
    ep->ContextRecord->EFlags &= ~TRAP_FLAG;
    long cleared = 0;
    for (u32 k = 0; k < 2; k++) {
        if (pages[k])
            cleared++;
        g_step_page[k].set(0);
        g_step_key[k].set(0);
    }
    if (cleared)
        InterlockedAdd(&g_step_active, -cleared);
    // Protected again before the report, so a store the report doesn't see faults.
    Report reports[MAX_REPORTS];
    u32 report_count = 0;
    VaRunList restore_runs;
    StripeTrack stripe_track;
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 now[2];
    step_pages_now(pages, now);
    AcquireSRWLockShared(&g_track.lock);
    finish_trapped_pages(pages, keys, now, reports, &report_count, &restore_runs);
    mark_runs_in_flight(restore_runs, &stripe_track, IN_FLIGHT_TIGHTEN);
    ReleaseSRWLockShared(&g_track.lock);
    sync_va_runs(restore_runs, stripe_track);
    ReleaseSRWLockShared(&g_mem.range_lock);
    for (u32 i = 0; i < report_count && g_track.store_listener; i++)
        g_track.store_listener(reports[i].base, reports[i].size);
    return true;
}

// --- device writes -----------------------------------------------------------------------------------

struct DeviceWrites {
    HANDLE done;
    MemDevicePollFn is_done;
    MemDeviceReleaseFn release;
    void* ctx;
    u64 token;
    MemSpan* spans; // original spans for exact notify_write order/counts (owns allocation)
    Span* addr_iv;  // sorted, coalesced !frames [start, end) intervals
    Span* frame_iv; // sorted, coalesced frames [pfn_lo, pfn_hi) intervals
    u32 count;
    u32 addr_count;
    u32 frame_count;
    u64 lo, hi;             // bounds of addr_iv (UINT64_MAX, 0 if addr_count == 0)
    u64 frame_lo, frame_hi; // bounds of frame_iv (UINT64_MAX, 0 if frame_count == 0)
};

static struct {
    DeviceWrites* groups;
    u32 count;
    u32 capacity;
    u32 addr_groups;
    u32 frame_groups;
    volatile long finished; // bumped when groups finish (mem_device_writes_finished)
    u64 all_lo, all_hi;
    u64 all_frame_lo, all_frame_hi;
    SRWLOCK lock;
} g_device = {nullptr, 0, 0, 0, 0, 0, UINT64_MAX, 0, UINT64_MAX, 0, SRWLOCK_INIT};

static int __cdecl cmp_span_start(const void* a, const void* b) {
    u64 sa = ((const Span*)a)->start;
    u64 sb = ((const Span*)b)->start;
    return (sa > sb) - (sa < sb);
}

static u32 sort_and_coalesce_spans(Span* iv, u32 n) {
    if (n <= 1)
        return n;
    bool sorted = true;
    for (u32 i = 1; i < n; i++) {
        if (iv[i].start < iv[i - 1].start) {
            sorted = false;
            break;
        }
    }
    if (!sorted)
        qsort(iv, n, sizeof(Span), cmp_span_start);
    u32 out = 0;
    for (u32 i = 1; i < n; i++) {
        if (iv[i].start <= iv[out].end) {
            if (iv[i].end > iv[out].end)
                iv[out].end = iv[i].end;
        } else {
            iv[++out] = iv[i];
        }
    }
    return out + 1;
}

// First interval ending after `point`: with sorted, disjoint intervals it is the only one that can
// overlap a range starting at `point`, or contain it.
static u32 span_first_ending_after(const Span* iv, u32 n, u64 point) {
    u32 lo = 0, hi = n;
    while (lo < hi) {
        u32 mid = lo + ((hi - lo) >> 1);
        if (iv[mid].end <= point)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static bool span_overlaps(const Span* iv, u32 n, u64 base, u64 end) {
    u32 i = span_first_ending_after(iv, n, base);
    return i < n && iv[i].start < end;
}

static bool span_contains(const Span* iv, u32 n, u64 point) {
    u32 i = span_first_ending_after(iv, n, point);
    return i < n && iv[i].start <= point;
}

// Recomputes global bounds over the first `count` groups (the survivors of a pop batch).
static void device_recompute_bounds_locked(u32 count) {
    u32 addr_n = 0, frame_n = 0;
    u64 lo = UINT64_MAX, hi = 0;
    u64 flo = UINT64_MAX, fhi = 0;
    for (u32 i = 0; i < count; i++) {
        const DeviceWrites& g = g_device.groups[i];
        if (g.addr_count) {
            addr_n++;
            if (g.lo < lo)
                lo = g.lo;
            if (g.hi > hi)
                hi = g.hi;
        }
        if (g.frame_count) {
            frame_n++;
            if (g.frame_lo < flo)
                flo = g.frame_lo;
            if (g.frame_hi > fhi)
                fhi = g.frame_hi;
        }
    }
    g_device.all_lo = lo;
    g_device.all_hi = hi;
    g_device.all_frame_lo = flo;
    g_device.all_frame_hi = fhi;
    *(volatile u32*)&g_device.addr_groups = addr_n;
    *(volatile u32*)&g_device.frame_groups = frame_n;
}

static bool device_group_done(const DeviceWrites& g) {
    if (g.is_done)
        return g.is_done(g.ctx, g.token);
    return WaitForSingleObject(g.done, 0) == WAIT_OBJECT_0;
}

static void device_group_release(const DeviceWrites& g) {
    if (g.is_done) {
        if (g.release)
            g.release(g.ctx, g.token);
    } else if (g.done) {
        CloseHandle(g.done);
    }
}

static void expect_device_writes_impl(HANDLE done, MemDevicePollFn is_done, MemDeviceReleaseFn release,
                                      void* ctx, u64 token, const MemSpan* spans, u32 count) {
    u32 raw_addr = 0, raw_frame = 0;
    for (u32 i = 0; i < count; i++) {
        if (!spans[i].size)
            continue;
        if (spans[i].frames)
            raw_frame++;
        else
            raw_addr++;
    }
    usize spans_bytes = (usize)count * sizeof(MemSpan);
    usize iv_bytes = ((usize)raw_addr + (usize)raw_frame) * sizeof(Span);
    usize total_bytes = spans_bytes + iv_bytes;
    u8* buf = (u8*)malloc(total_bytes ? total_bytes : 1);
    if (!buf)
        FATAL("out of memory for device writes");

    DeviceWrites g = {};
    g.done = done;
    g.is_done = is_done;
    g.release = release;
    g.ctx = ctx;
    g.token = token;
    g.spans = (MemSpan*)buf;
    g.addr_iv = raw_addr ? (Span*)(buf + spans_bytes) : nullptr;
    g.frame_iv = raw_frame ? (Span*)(buf + spans_bytes + (usize)raw_addr * sizeof(Span)) : nullptr;
    g.count = count;
    g.lo = UINT64_MAX;
    g.hi = 0;
    g.frame_lo = UINT64_MAX;
    g.frame_hi = 0;

    if (count)
        memcpy(g.spans, spans, spans_bytes);
    u32 ai = 0, fi = 0;
    for (u32 i = 0; i < count; i++) {
        MemSpan& sp = g.spans[i];
        if (!sp.size)
            continue;
        if (!sp.frames)
            sp.base = reported_address(sp.base);
        if (sp.frames) {
            // Frame-run length, saturated so a near-UINT64_MAX size cannot wrap to a short run.
            u64 page_count = sp.size / MEM_PAGE_SIZE + (sp.size % MEM_PAGE_SIZE != 0);
            u64 pages = page_count > (UINT64_MAX >> MEM_PAGE_NUMBER_SHIFT)
                            ? UINT64_MAX
                            : page_count << MEM_PAGE_NUMBER_SHIFT;
            u64 end = sp.base + pages;
            if (end < sp.base)
                end = UINT64_MAX;
            g.frame_iv[fi++] = {sp.base, end};
        } else {
            u64 end = sp.base + sp.size;
            if (end < sp.base)
                end = UINT64_MAX;
            g.addr_iv[ai++] = {sp.base, end};
        }
    }
    g.addr_count = sort_and_coalesce_spans(g.addr_iv, ai);
    if (g.addr_count) {
        g.lo = g.addr_iv[0].start;
        g.hi = g.addr_iv[g.addr_count - 1].end;
    }
    g.frame_count = sort_and_coalesce_spans(g.frame_iv, fi);
    if (g.frame_count) {
        g.frame_lo = g.frame_iv[0].start;
        g.frame_hi = g.frame_iv[g.frame_count - 1].end;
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
    g_device.groups[g_device.count] = g;
    if (g.addr_count) {
        if (g.lo < g_device.all_lo)
            g_device.all_lo = g.lo;
        if (g.hi > g_device.all_hi)
            g_device.all_hi = g.hi;
        *(volatile u32*)&g_device.addr_groups = g_device.addr_groups + 1;
    }
    if (g.frame_count) {
        if (g.frame_lo < g_device.all_frame_lo)
            g_device.all_frame_lo = g.frame_lo;
        if (g.frame_hi > g_device.all_frame_hi)
            g_device.all_frame_hi = g.frame_hi;
        *(volatile u32*)&g_device.frame_groups = g_device.frame_groups + 1;
    }
    *(volatile u32*)&g_device.count = g_device.count + 1;
    ReleaseSRWLockExclusive(&g_device.lock);
}

void mem_expect_device_writes(void* done, const MemSpan* spans, u32 count) {
    expect_device_writes_impl(done, nullptr, nullptr, nullptr, 0, spans, count);
}

void mem_expect_device_writes_polled(MemDevicePollFn is_done, MemDeviceReleaseFn release, void* ctx,
                                     u64 token, const MemSpan* spans, u32 count) {
    if (!is_done)
        FATAL("polled device writes require is_done callback");
    expect_device_writes_impl(nullptr, is_done, release, ctx, token, spans, count);
}

bool mem_device_writes_outstanding() {
    return *(volatile u32*)&g_device.count != 0;
}

u32 mem_device_writes_finished() {
    return (u32)InterlockedCompareExchange(&g_device.finished, 0, 0);
}

static bool device_writes_pending_locked(u64 base, u64 end) {
    bool pending = false;
    if (g_device.all_lo < end && g_device.all_hi > base) {
        for (u32 i = 0; i < g_device.count && !pending; i++) {
            const DeviceWrites& g = g_device.groups[i];
            if (!g.addr_count || g.lo >= end || g.hi <= base)
                continue;
            pending = span_overlaps(g.addr_iv, g.addr_count, base, end);
        }
    }
    return pending;
}

bool mem_device_writes_pending(u64 base, u64 size) {
    if (!size || *(volatile u32*)&g_device.addr_groups == 0)
        return false;
    u64 end = base + size;
    if (end < base)
        end = UINT64_MAX;
    AcquireSRWLockShared(&g_device.lock);
    bool pending = device_writes_pending_locked(base, end);
    ReleaseSRWLockShared(&g_device.lock);
    return pending;
}

bool mem_device_writes_pending_frame(u64 pfn) {
    if (*(volatile u32*)&g_device.frame_groups == 0)
        return false;
    bool pending = false;
    AcquireSRWLockShared(&g_device.lock);
    if (pfn >= g_device.all_frame_lo && pfn < g_device.all_frame_hi) {
        for (u32 i = 0; i < g_device.count && !pending; i++) {
            const DeviceWrites& g = g_device.groups[i];
            if (!g.frame_count || pfn < g.frame_lo || pfn >= g.frame_hi)
                continue;
            pending = span_contains(g.frame_iv, g.frame_count, pfn);
        }
    }
    ReleaseSRWLockShared(&g_device.lock);
    return pending;
}

void mem_poll_device_writes() {
    if (!mem_device_writes_outstanding())
        return;
    // Fast path under the shared lock: only polled groups are checked here, and is_done is
    // level-triggered (observing completion consumes nothing), so concurrent pollers and
    // mem_device_writes_pending* readers are not stalled behind an exclusive lock while
    // nothing has finished. Event groups are never waited on here: their presence alone
    // triggers the exclusive pass, where a wait and the pop it justifies happen in the same
    // lock hold, so an auto-reset signal cannot be consumed by one poller and missed by the
    // pop. Invariants relied on: is_done never blocks and never calls back into mem_*;
    // release is called exactly once per group, below, with no memory locks held.
    bool any_done = false;
    bool any_event = false;
    AcquireSRWLockShared(&g_device.lock);
    for (u32 i = 0; i < g_device.count; i++) {
        const DeviceWrites& g = g_device.groups[i];
        if (!g.is_done) {
            any_event = true;
            continue;
        }
        if (g.is_done(g.ctx, g.token)) {
            any_done = true;
            break;
        }
    }
    ReleaseSRWLockShared(&g_device.lock);
    if (!any_done && !any_event)
        return;

    // One compaction pass under the exclusive lock: finished groups (in enrollment order) move
    // to a local list, survivors keep their relative order, bounds are recomputed once.
    SmallList<DeviceWrites, 16> finished;
    AcquireSRWLockExclusive(&g_device.lock);
    u32 keep = 0;
    for (u32 i = 0; i < g_device.count; i++) {
        if (device_group_done(g_device.groups[i])) {
            finished.push(g_device.groups[i]);
        } else {
            if (keep != i)
                g_device.groups[keep] = g_device.groups[i];
            keep++;
        }
    }
    if (keep != g_device.count) {
        InterlockedIncrement(&g_device.finished);
        device_recompute_bounds_locked(keep);
        *(volatile u32*)&g_device.count = keep;
    }
    ReleaseSRWLockExclusive(&g_device.lock);

    // Release and report unlocked, per group in enrollment order and per span in the group's
    // original span order, exactly as the one-group-at-a-time loop reported them.
    for (u32 i = 0; i < finished.count; i++) {
        const DeviceWrites& g = finished.items[i];
        device_group_release(g);
        for (u32 k = 0; k < g.count; k++)
            notify_write(g.spans[k].base, g.spans[k].size,
                         g.spans[k].frames ? MEM_DEVICE_WROTE_FRAMES : MEM_DEVICE_WROTE);
        free(g.spans);
    }
}

// A store that faults meanwhile waits for the range lock, finds its page writable and is retried.
bool mem_with_writes_held(const void* base, u64 size, void (*fn)(void* context), void* context) {
    struct Held {
        u64 start, size;
        DWORD protection;
    };
    SmallList<Held, 16> held;
    u64 va = (u64)base, end = va + size;
    AcquireSRWLockExclusive(&g_mem.range_lock);
    // Don't protect a device destination or let a new write enroll during the open.
    AcquireSRWLockShared(&g_device.lock);
    InterlockedIncrement(&g_writes_held_count);
    bool pending = device_writes_pending_locked(va, end);
    while (!pending && va < end) {
        MEMORY_BASIC_INFORMATION mbi;
        if (!VirtualQuery((const void*)va, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT)
            break;
        u64 stop = (u64)mbi.BaseAddress + mbi.RegionSize;
        stop = stop < end ? stop : end;
        DWORD access = mbi.Protect & 0xFF;
        if (access != PAGE_READONLY && access != PAGE_NOACCESS && access != PAGE_EXECUTE_READ &&
            access != PAGE_EXECUTE) {
            DWORD old;
            DWORD to = access == PAGE_EXECUTE_READWRITE || access == PAGE_EXECUTE_WRITECOPY
                           ? PAGE_EXECUTE_READ : PAGE_READONLY;
            if (!VirtualProtect((void*)va, stop - va, to, &old))
                break;
            held.push({va, stop - va, old});
        }
        va = stop;
    }
    bool ready = !pending && va == end;
    if (ready) {
        // Nor do stores sent around a watch land.
        tracking_ranges_changed();
        FlushProcessWriteBuffers();
        wait_served_stores(nullptr, 0);
        fn(context);
    }
    for (u32 i = 0; i < held.count; i++) {
        const Held& h = held.items[i];
        DWORD old;
        if (!VirtualProtect((void*)h.start, h.size, h.protection, &old))
            FATAL("cannot restore write protection at %p after opening a GPU heap (%lu)",
                  (void*)h.start, GetLastError());
    }
    InterlockedDecrement(&g_writes_held_count);
    ReleaseSRWLockShared(&g_device.lock);
    ReleaseSRWLockExclusive(&g_mem.range_lock);
    return ready;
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
