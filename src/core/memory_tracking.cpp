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
// Lock order: range lock, then phys lock (briefly, to find frames), then g_multi.lock (only for
// multi-granule watches), then at most one g_shards[s].lock at a time.
// VirtualProtect runs outside all tracking locks under per-64 KiB stripe locks while range_lock is
// still held (never hold g_multi.lock or any shard lock together with any stripe lock; multi-stripe
// coalescing acquires stripe locks strictly in ascending stripe-index order).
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
#define TRACK_SHARDS     16u
#define SHARD_VA_BUCKETS 128u
#define SHARD_VA_MASK    (SHARD_VA_BUCKETS - 1u)

// A host page's count: single-granule watches (bits 0..7), multi-granule watches (bits 8..14),
// and above them whether the page is taken (bit 15).
#define TAKEN       0x8000u
#define COUNT_MASK  0x7FFFu
#define SINGLE_ONE  0x0001u
#define SINGLE_MASK 0x00FFu
#define MULTI_SHIFT 8u
#define MULTI_ONE   0x0100u
#define MULTI_MASK  0x7F00u

static inline u32 granule_shard(u64 granule) {
    return (u32)(((granule ^ (granule >> 11)) * 0x9E3779B97F4A7C15ull) >> 60);
}

static inline bool is_single_granule_va(u64 start, u64 size) {
    u64 va0 = start & ~(u64)(HOST_PAGE - 1);
    u64 va1 = ALIGN_UP(start + size, (u64)HOST_PAGE) - 1;
    return (va0 >> GRANULE_SHIFT) == (va1 >> GRANULE_SHIFT);
}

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

// Single-granule watch stored inline in its granule's shard: fits in one 64-byte cache line with all
// three intrusive hash links (base, canonical granule, 1 MiB VA bucket) and zero auxiliary node pools.
struct SingleWatch {
    u64 base;         // what is reported
    u64 size;         // 0: free slot
    u64 span_start;   // single canonical span start (host page aligned)
    u64 span_end;     // single canonical span end (host page aligned)
    u32 client;       // who armed it
    u32 next_base;    // next in base_buckets (or next_free when size == 0)
    u32 prev_base;    // prev in base_buckets
    u32 next_granule; // next in granule_buckets
    u32 prev_granule; // prev in granule_buckets
    u32 next_va;      // next in va_buckets
    u32 prev_va;      // prev in va_buckets
    u8 trap;          // 1: store trap (stays and reports every store)
    u8 pad[3];
};
static_assert(sizeof(SingleWatch) == 64, "SingleWatch must fit in one cache line");

// Multi-granule watch stored in g_multi (rare <3% path, e.g. multi-page texture watches/traps).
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
    u32 first_node;    // head of this watch's nodes in g_multi.nodes
    u32 first_va_node; // head of this watch's nodes in g_multi.va_nodes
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

static bool any_relax_in_flight() {
    for (u32 i = 0; i < PROTECT_STRIPES; i++) {
        if (g_protect_locks[i].in_flight_relax != 0)
            return true;
    }
    return false;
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

struct WriteListenerEntry {
    MemWriteListener fn;
    u32 client; // MEM_WRITE_ALL_CLIENTS: receives all clients' watch reports
};

struct alignas(64) TrackShard {
    SRWLOCK lock;
    u64 va_nonempty_bits[SHARD_VA_BUCKETS / 64u]; // 1 bit per fixed VA bucket: non-empty iff bit is set
    SingleWatch* watches;
    u32 watch_slots, watch_capacity, free_watch;
    u32 live_count;
    u32* base_buckets;
    u32 base_bucket_mask;
    u32* granule_buckets;
    u32 granule_bucket_mask;
    u32* va_buckets; // fixed SHARD_VA_BUCKETS entries (never rehashed)
    const RangeSlot* last_range;
    bool live_published;
};

static TrackShard g_shards[TRACK_SHARDS];

static struct {
    SRWLOCK lock;
    Watch* watches;
    u32 watch_slots, watch_capacity, free_watch;
    u32 live_count;
    u32 trap_count;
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
    const RangeSlot* last_range;
    bool live_published;
    bool has_single_overflow;
} g_multi = {SRWLOCK_INIT};

static struct {
    alignas(64) volatile long live;  // number of non-empty watch containers (shards + g_multi): 0 means none
    alignas(64) volatile long taken; // host pages taken
    WriteListenerEntry write_listeners[8];
    MemStoreListener store_listener;
    MemTakenListener taken_listener;
    u16* frame_counts; // per host page of every frame ID: what protects it
} g_track = {};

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
#define TRAP_FLAG 0x100u // EFLAGS.TF: single-step

void tracking_init() {
    u64 bytes = g_mem.total_pages * FRAME_HOST_PAGES * sizeof(u16);
    g_track.frame_counts = (u16*)VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!g_track.frame_counts)
        FATAL("out of memory for write tracking");
    InitializeSRWLock(&g_multi.lock);
    g_multi.bucket_mask = 511;
    g_multi.buckets = (u32*)malloc((g_multi.bucket_mask + 1) * sizeof(u32));
    g_multi.base_bucket_mask = 511;
    g_multi.base_buckets = (u32*)malloc((g_multi.base_bucket_mask + 1) * sizeof(u32));
    g_multi.va_bucket_mask = 511;
    g_multi.va_buckets = (u32*)malloc((g_multi.va_bucket_mask + 1) * sizeof(u32));
    if (!g_multi.buckets || !g_multi.base_buckets || !g_multi.va_buckets)
        FATAL("out of memory for write tracking");
    memset(g_multi.buckets, 0xFF, (g_multi.bucket_mask + 1) * sizeof(u32));
    memset(g_multi.base_buckets, 0xFF, (g_multi.base_bucket_mask + 1) * sizeof(u32));
    memset(g_multi.va_buckets, 0xFF, (g_multi.va_bucket_mask + 1) * sizeof(u32));
    g_multi.free_watch = g_multi.free_node = g_multi.va_free_node = NO_NODE;
    g_multi.live_count = g_multi.trap_count = 0;
    g_multi.last_range = nullptr;
    g_multi.live_published = false;
    g_multi.has_single_overflow = false;
    for (u32 s = 0; s < TRACK_SHARDS; s++) {
        TrackShard& sh = g_shards[s];
        InitializeSRWLock(&sh.lock);
        memset(sh.va_nonempty_bits, 0, sizeof(sh.va_nonempty_bits));
        sh.base_bucket_mask = 255;
        sh.granule_bucket_mask = 255;
        sh.base_buckets = (u32*)malloc((sh.base_bucket_mask + 1) * sizeof(u32));
        sh.granule_buckets = (u32*)malloc((sh.granule_bucket_mask + 1) * sizeof(u32));
        sh.va_buckets = (u32*)malloc(SHARD_VA_BUCKETS * sizeof(u32));
        if (!sh.base_buckets || !sh.granule_buckets || !sh.va_buckets)
            FATAL("out of memory for write tracking");
        memset(sh.base_buckets, 0xFF, (sh.base_bucket_mask + 1) * sizeof(u32));
        memset(sh.granule_buckets, 0xFF, (sh.granule_bucket_mask + 1) * sizeof(u32));
        memset(sh.va_buckets, 0xFF, SHARD_VA_BUCKETS * sizeof(u32));
        sh.free_watch = NO_NODE;
        sh.live_count = 0;
        sh.last_range = nullptr;
        sh.live_published = false;
    }
    for (u32 i = 0; i < PROTECT_STRIPES; i++) {
        InitializeSRWLock(&g_protect_locks[i].lock);
        g_protect_locks[i].in_flight_tighten = 0;
        g_protect_locks[i].in_flight_relax = 0;
    }
    g_any_tighten_in_flight = 0;
    g_step_active = 0;
    for (u32 i = 0; i < 2; i++) {
        g_step_page[i].init();
        g_step_key[i].init();
    }
    g_step_ip.init();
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
    if (!(s->info.flags & MEM_RANGE_PLACEHOLDER))
        return va;
    u32 page = (u32)((va - (u64)s->info.base) >> MEM_PAGE_SHIFT);
    u32 id = frame_at_range_locked(s, page, backed);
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
    if (start >= end)
        return;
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
// `create` is false. Range lock held; owning shard lock held (exclusively to change counts).
static u16* page_count(u64 key, bool create) {
    if (key & CANON_FRAME)
        return &g_track.frame_counts[(key & ~CANON_FRAME) / HOST_PAGE];
    RangeSlot* s = find_range_locked((const void*)key);
    if (!s)
        return nullptr;
    u16* wc = (u16*)*(void* volatile*)&s->watch_counts;
    if (!wc) {
        if (!create)
            return nullptr;
        u16* fresh = (u16*)calloc(s->info.size / HOST_PAGE, sizeof(u16));
        if (!fresh)
            FATAL("out of memory for write tracking");
        u16* prev =
            (u16*)InterlockedCompareExchangePointer((void* volatile*)&s->watch_counts, fresh, nullptr);
        if (prev) {
            free(fresh);
            wc = prev;
        } else {
            wc = fresh;
        }
    }
    return &wc[(key - (u64)s->info.base) / HOST_PAGE];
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
    if (start >= end)
        return;
    u32 writable = mapping_protect(s) & 0xFF;
    u32 to = level == LEVEL_NONE                       ? PAGE_NOACCESS
             : level == LEVEL_READ && protectable(s) ? read_only(s)
                                                     : writable;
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
// g_track.lock via sync_va_runs() under per-64 KiB stripe locks.
struct VaRun {
    u64 start, end, canon_start;
    const RangeSlot* range;
    bool give;
};

using VaRunList = SmallList<VaRun, 32>;

// The range holding `va`; consecutive lookups mostly hit the same range. Range lock held; caller
// owns `last` (per-shard or stack-local).
static const RangeSlot* range_of(u64 va, const RangeSlot*& last) {
    if (last && last >= g_mem.ranges && last < g_mem.ranges + g_mem.range_count &&
        va >= (u64)last->info.base && va < (u64)last->info.base + last->info.size)
        return last;
    last = find_range_locked((const void*)va);
    return last;
}

static bool va_range_has_in_flight(u64 start, u64 end, bool tighten) {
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
// multi-frame CANON_FRAME spans). Range lock held, owning shard lock held exclusively.
static void add_addresses(u64 key, u64 size, u32 level, bool give, VaRunList* runs,
                          const RangeSlot*& last_range, bool only_in_flight = false,
                          bool in_flight_tighten = true) {
    if (!size)
        return;
    auto maybe_push = [&](u64 start, u64 end, u64 canon_start, u64 range_va) {
        if (only_in_flight && !va_range_has_in_flight(start, end, in_flight_tighten))
            return;
        const RangeSlot* s = range_of(range_va, last_range);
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

// Incrementally marks all stripes touched by `runs[start_idx .. runs.count)` as having a pending
// VirtualProtect while the owning shard lock is still held, so concurrent callers whose logical page
// level did not transition know to synchronize those stripes before returning. Caller initializes
// `track->count = 0; track->kind = 0;` once before the first call.
static void mark_runs_in_flight_range(const VaRunList& runs, u32 start_idx, StripeTrack* track,
                                      InFlightKind kind) {
    if (start_idx >= runs.count)
        return;
    if (track->count == 0 && runs.count - start_idx == 1) {
        const VaRun& r = runs.items[start_idx];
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
            return;
        }
    }
    if (track->count == 0) {
        memset(track->mask, 0, sizeof(track->mask));
        track->kind = (u8)kind;
        if (kind & IN_FLIGHT_TIGHTEN)
            InterlockedIncrement(&g_any_tighten_in_flight);
    } else if (track->count == 1) {
        bool same = true;
        for (u32 i = start_idx; i < runs.count && same; i++) {
            const VaRun& r = runs.items[i];
            u64 b0 = r.start >> PROTECT_STRIPE_SHIFT;
            u64 b1 = (r.end - 1) >> PROTECT_STRIPE_SHIFT;
            for (u64 b = b0; b <= b1; b++) {
                if (protect_stripe_index(b) != track->single_stripe) {
                    same = false;
                    break;
                }
            }
        }
        if (same)
            return;
        memset(track->mask, 0, sizeof(track->mask));
        u32 prev = track->single_stripe;
        track->mask[prev >> 6] |= (1ull << (prev & 63));
        track->count = 2;
    }
    u32 marked = 0, first_s = 0;
    for (u32 i = start_idx; i < runs.count; i++) {
        const VaRun& r = runs.items[i];
        u64 b0 = r.start >> PROTECT_STRIPE_SHIFT;
        u64 b1 = (r.end - 1) >> PROTECT_STRIPE_SHIFT;
        for (u64 b = b0; b <= b1; b++) {
            u32 s = protect_stripe_index(b);
            u64 bit = 1ull << (s & 63);
            if (!(track->mask[s >> 6] & bit)) {
                track->mask[s >> 6] |= bit;
                inc_stripe_in_flight(s, track->kind);
                if (!marked)
                    first_s = s;
                marked++;
            }
        }
    }
    if (track->count == 0) {
        if (marked == 1) {
            track->single_stripe = (u16)first_s;
            track->count = 1;
        } else if (marked > 1) {
            track->count = 2;
        }
    }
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
}

static inline bool other_tighten_in_flight(const StripeTrack& track) {
    long self = (track.count != 0 && (track.kind & IN_FLIGHT_TIGHTEN)) ? 1 : 0;
    return *(const volatile long*)&g_any_tighten_in_flight > self;
}

static inline void publish_shard_live(TrackShard& sh) {
    if (!sh.live_published) {
        sh.live_published = true;
        InterlockedIncrement(&g_track.live);
    }
}

static inline void publish_shard_empty(TrackShard& sh) {
    if (sh.live_count == 0 && sh.live_published) {
        sh.live_published = false;
        InterlockedDecrement(&g_track.live);
    }
}

static inline void publish_multi_live() {
    if (!g_multi.live_published) {
        g_multi.live_published = true;
        InterlockedIncrement(&g_track.live);
    }
}

static inline void publish_multi_empty() {
    if (g_multi.live_count == 0 && g_multi.live_published) {
        g_multi.live_published = false;
        InterlockedDecrement(&g_track.live);
    }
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
        const u64 k_multi_ones = 0x0100010001000100ull;
        const u64 k_taken = 0x8000800080008000ull;
        for (u64 va = va_lo; va < p.end; va += MEM_PAGE_SIZE) {
            const volatile u16* chunk = &counts[(va - p.start) / HOST_PAGE];
            const volatile u64* qptr = (const volatile u64*)chunk;
            u64 q0 = qptr[0], q1 = qptr[1], q2 = qptr[2], q3 = qptr[3];
            u32 uniform = 0xFFFFFFFFu;
            if ((q0 | q1 | q2 | q3) == 0)
                uniform = LEVEL_WRITE;
            else if ((q0 == k_ones && q1 == k_ones && q2 == k_ones && q3 == k_ones) ||
                     (q0 == k_multi_ones && q1 == k_multi_ones && q2 == k_multi_ones && q3 == k_multi_ones))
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
// from the counts, as it does for any new view.
static void yield_range_lock(VaRun* runs, u32 count) {
    SmallList<u64, 64> generations;
    for (u32 k = 0; k < count; k++)
        generations.push(runs[k].range->va_generation);
    ReleaseSRWLockShared(&g_mem.range_lock);
    AcquireSRWLockShared(&g_mem.range_lock);
    for (u32 k = 0; k < count; k++) {
        VaRun& r = runs[k];
        bool same = r.range->va_generation == generations.items[k] &&
                    (!(r.canon_start & CANON_FRAME) || canonical(r.range, r.start, true) == r.canon_start);
        if (!same)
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

// Checks that every host page in single-granule span `sp` can increment SINGLE_COUNT without
// overflowing its 8-bit field (255). Owning shard lock held exclusively.
static bool single_span_can_add(const Span& sp) {
    u16* counts = page_count(sp.start, false);
    if (!counts)
        return true;
    if ((sp.start & (MEM_PAGE_SIZE - 1)) == 0 && sp.end == sp.start + MEM_PAGE_SIZE) {
        u64 q[4];
        memcpy(q, counts, sizeof(q));
        if (((q[0] | q[1] | q[2] | q[3]) & 0x0080008000800080ull) == 0)
            return true;
    }
    u32 n = (u32)((sp.end - sp.start) / HOST_PAGE);
    for (u32 hp = 0; hp < n; hp++) {
        if ((counts[hp] & SINGLE_MASK) == SINGLE_MASK)
            return false;
    }
    return true;
}

// Adds `delta` (+1 or -1) * `step` (SINGLE_ONE or MULTI_ONE) to the counts of a single-granule span's
// host pages; pages whose level changes are collected as runs (taken ones stay as they are). Range
// lock held, owning shard lock held exclusively.
static void count_span_granule(const Span& sp, int delta, u16 step, VaRunList* runs,
                               const RangeSlot*& last_range, bool other_tighten) {
    u16* counts = page_count(sp.start, true);
    if (!counts)
        return;
    u32 level = delta > 0 ? LEVEL_READ : LEVEL_WRITE;
    bool check_in_flight = delta > 0 && other_tighten;
    if ((sp.start & (MEM_PAGE_SIZE - 1)) == 0 && sp.end == sp.start + MEM_PAGE_SIZE) {
        u64 k_step = step == SINGLE_ONE ? 0x0001000100010001ull : 0x0100010001000100ull;
        u64 q[4];
        memcpy(q, counts, sizeof(q));
        if (delta > 0 && (q[0] | q[1] | q[2] | q[3]) == 0) {
            u64 ones[4] = {k_step, k_step, k_step, k_step};
            memcpy(counts, ones, sizeof(ones));
            add_addresses(sp.start, MEM_PAGE_SIZE, LEVEL_READ, false, runs, last_range);
            return;
        }
        if (delta > 0 && !check_in_flight) {
            const u64 k_taken = 0x8000800080008000ull;
            if (step == SINGLE_ONE && (q[0] & q[1] & q[2] & q[3] & k_taken) == k_taken) {
                q[0] += k_step;
                q[1] += k_step;
                q[2] += k_step;
                q[3] += k_step;
                memcpy(counts, q, sizeof(q));
                return;
            }
            if (q[0] == k_step && q[1] == k_step && q[2] == k_step && q[3] == k_step) {
                u64 twos = k_step * 2;
                u64 out[4] = {twos, twos, twos, twos};
                memcpy(counts, out, sizeof(out));
                return;
            }
        }
        if (delta < 0 && q[0] == k_step && q[1] == k_step && q[2] == k_step && q[3] == k_step) {
            memset(counts, 0, sizeof(q));
            add_addresses(sp.start, MEM_PAGE_SIZE, LEVEL_WRITE, false, runs, last_range);
            return;
        }
        u64 run_start = 0, run_end = 0;
        for (u32 hp = 0; hp < FRAME_HOST_PAGES; hp++) {
            u64 key = sp.start + (u64)hp * HOST_PAGE;
            u16 before = counts[hp];
            counts[hp] = (u16)(delta > 0 ? before + step : before - step);
            if (level_of(before) == level_of(counts[hp])) {
                if (check_in_flight)
                    add_addresses(key, HOST_PAGE, level_of(counts[hp]), false, runs, last_range, true, true);
                continue;
            }
            if (run_end == key) {
                run_end = key + HOST_PAGE;
                continue;
            }
            if (run_end)
                add_addresses(run_start, run_end - run_start, level, false, runs, last_range);
            run_start = key;
            run_end = key + HOST_PAGE;
        }
        if (run_end)
            add_addresses(run_start, run_end - run_start, level, false, runs, last_range);
        return;
    }
    u64 run_start = 0, run_end = 0;
    for (u64 key = sp.start; key < sp.end; key += HOST_PAGE) {
        u16* c = &counts[(key - sp.start) / HOST_PAGE];
        u16 before = *c;
        *c = (u16)(delta > 0 ? before + step : before - step);
        if (level_of(before) == level_of(*c)) {
            if (check_in_flight)
                add_addresses(key, HOST_PAGE, level_of(*c), false, runs, last_range, true, true);
            continue;
        }
        if (run_end == key) {
            run_end = key + HOST_PAGE;
            continue;
        }
        if (run_end)
            add_addresses(run_start, run_end - run_start, level, false, runs, last_range);
        run_start = key;
        run_end = key + HOST_PAGE;
    }
    if (run_end)
        add_addresses(run_start, run_end - run_start, level, false, runs, last_range);
}

// Updates MULTI_COUNT across an arbitrary multi-granule span, locking one shard at a time and marking
// newly emitted runs in-flight before releasing each shard lock. Range lock and g_multi.lock held.
static void count_span_multi(const Span& sp, int delta, VaRunList* runs, StripeTrack* track,
                             InFlightKind kind) {
    for (u64 cur = sp.start; cur < sp.end;) {
        u64 stop = ALIGN_DOWN(cur, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
        if (stop > sp.end)
            stop = sp.end;
        TrackShard& sh = g_shards[granule_shard(cur >> GRANULE_SHIFT)];
        u32 run_base = runs->count;
        AcquireSRWLockExclusive(&sh.lock);
        count_span_granule({cur, stop}, delta, MULTI_ONE, runs, sh.last_range,
                           other_tighten_in_flight(*track));
        mark_runs_in_flight_range(*runs, run_base, track, kind);
        ReleaseSRWLockExclusive(&sh.lock);
        cur = stop;
    }
}

// Takes a single-granule span's pages from the CPU or gives them back; pages whose level changes are
// collected as runs (sync_va_runs restores each given-back page to its current level). Range lock held,
// owning shard lock held exclusively.
static void take_span_granule(const Span& sp, bool take, u64* unchanged, VaRunList* runs,
                              const RangeSlot*& last_range, bool other_tighten) {
    u16* counts = page_count(sp.start, true);
    if (!counts) {
        *unchanged += (sp.end - sp.start) / HOST_PAGE;
        return;
    }
    bool check_in_flight = take ? other_tighten : true;
    if ((sp.start & (MEM_PAGE_SIZE - 1)) == 0 && sp.end == sp.start + MEM_PAGE_SIZE) {
        const u64 k_taken = 0x8000800080008000ull;
        u64 q[4];
        memcpy(q, counts, sizeof(q));
        if (take && ((q[0] | q[1] | q[2] | q[3]) & k_taken) == 0) {
            q[0] |= k_taken;
            q[1] |= k_taken;
            q[2] |= k_taken;
            q[3] |= k_taken;
            memcpy(counts, q, sizeof(q));
            InterlockedAdd(&g_track.taken, FRAME_HOST_PAGES);
            add_addresses(sp.start, MEM_PAGE_SIZE, LEVEL_NONE, false, runs, last_range);
            return;
        }
        if (take && (q[0] & q[1] & q[2] & q[3] & k_taken) == k_taken) {
            *unchanged += FRAME_HOST_PAGES;
            if (check_in_flight)
                add_addresses(sp.start, MEM_PAGE_SIZE, LEVEL_NONE, false, runs, last_range, true, true);
            return;
        }
        if (!take && (q[0] & q[1] & q[2] & q[3] & k_taken) == k_taken) {
            q[0] &= ~k_taken;
            q[1] &= ~k_taken;
            q[2] &= ~k_taken;
            q[3] &= ~k_taken;
            memcpy(counts, q, sizeof(q));
            InterlockedAdd(&g_track.taken, -(long)FRAME_HOST_PAGES);
            add_addresses(sp.start, MEM_PAGE_SIZE, LEVEL_WRITE, true, runs, last_range);
            return;
        }
    }
    u64 run_start = 0, run_end = 0;
    long taken_delta = 0;
    for (u64 key = sp.start; key < sp.end; key += HOST_PAGE) {
        u16* c = &counts[(key - sp.start) / HOST_PAGE];
        if (((*c & TAKEN) != 0) == take) {
            *unchanged += 1;
            if (check_in_flight)
                add_addresses(key, HOST_PAGE, take ? LEVEL_NONE : level_of(*c), !take, runs, last_range, true,
                              take);
            continue;
        }
        *c = (u16)(take ? *c | TAKEN : *c & ~TAKEN);
        taken_delta += take ? 1 : -1;
        if (run_end == key) {
            run_end = key + HOST_PAGE;
            continue;
        }
        if (run_end)
            add_addresses(run_start, run_end - run_start, take ? LEVEL_NONE : LEVEL_WRITE, !take, runs,
                          last_range);
        run_start = key;
        run_end = key + HOST_PAGE;
    }
    if (taken_delta)
        InterlockedAdd(&g_track.taken, taken_delta);
    if (run_end)
        add_addresses(run_start, run_end - run_start, take ? LEVEL_NONE : LEVEL_WRITE, !take, runs,
                      last_range);
}

// Takes or gives back an arbitrary multi-granule span, locking one shard at a time and marking runs
// in-flight before releasing each shard lock. Range lock held, no shard locks held.
static void take_span_multi(const Span& sp, bool take, u64* unchanged, VaRunList* runs, StripeTrack* track) {
    InFlightKind kind = take ? IN_FLIGHT_TIGHTEN : IN_FLIGHT_RELAX;
    for (u64 cur = sp.start; cur < sp.end;) {
        u64 stop = ALIGN_DOWN(cur, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
        if (stop > sp.end)
            stop = sp.end;
        TrackShard& sh = g_shards[granule_shard(cur >> GRANULE_SHIFT)];
        u32 run_base = runs->count;
        AcquireSRWLockExclusive(&sh.lock);
        take_span_granule({cur, stop}, take, unchanged, runs, sh.last_range, other_tighten_in_flight(*track));
        mark_runs_in_flight_range(*runs, run_base, track, kind);
        ReleaseSRWLockExclusive(&sh.lock);
        cur = stop;
    }
}

// --- per-shard single-granule watch index ------------------------------------------------------------

static inline u32 shard_base_hash(const TrackShard& sh, u64 base) {
    return (u32)(((base ^ (base >> 12)) * 0x9E3779B97F4A7C15ull) >> 40) & sh.base_bucket_mask;
}

static inline u32 shard_granule_hash(const TrackShard& sh, u64 granule) {
    return (u32)((granule * 0x9E3779B97F4A7C15ull) >> 40) & sh.granule_bucket_mask;
}

static inline u32 shard_va_bucket(u64 va_bucket) {
    return (u32)((va_bucket * 0x9E3779B97F4A7C15ull) >> 57) & SHARD_VA_MASK;
}

static void shard_base_rehash(TrackShard& sh, u32 exclude_id) {
    u32 mask = sh.base_bucket_mask * 2 + 1;
    u32* buckets = (u32*)malloc((usize)(mask + 1) * sizeof(u32));
    if (!buckets)
        FATAL("out of memory for write tracking");
    memset(buckets, 0xFF, (usize)(mask + 1) * sizeof(u32));
    free(sh.base_buckets);
    sh.base_buckets = buckets;
    sh.base_bucket_mask = mask;
    for (u32 i = 0; i < sh.watch_slots; i++) {
        if (i == exclude_id)
            continue;
        SingleWatch& w = sh.watches[i];
        if (!w.size)
            continue;
        u32 b = shard_base_hash(sh, w.base);
        u32 head = sh.base_buckets[b];
        w.prev_base = NO_NODE;
        w.next_base = head;
        if (head != NO_NODE)
            sh.watches[head].prev_base = i;
        sh.base_buckets[b] = i;
    }
}

static void shard_granule_rehash(TrackShard& sh, u32 exclude_id) {
    u32 mask = sh.granule_bucket_mask * 2 + 1;
    u32* buckets = (u32*)malloc((usize)(mask + 1) * sizeof(u32));
    if (!buckets)
        FATAL("out of memory for write tracking");
    memset(buckets, 0xFF, (usize)(mask + 1) * sizeof(u32));
    free(sh.granule_buckets);
    sh.granule_buckets = buckets;
    sh.granule_bucket_mask = mask;
    for (u32 i = 0; i < sh.watch_slots; i++) {
        if (i == exclude_id)
            continue;
        SingleWatch& w = sh.watches[i];
        if (!w.size)
            continue;
        u32 b = shard_granule_hash(sh, w.span_start >> GRANULE_SHIFT);
        u32 head = sh.granule_buckets[b];
        w.prev_granule = NO_NODE;
        w.next_granule = head;
        if (head != NO_NODE)
            sh.watches[head].prev_granule = i;
        sh.granule_buckets[b] = i;
    }
}

static u32 find_single_watch(const TrackShard& sh, u64 base, u64 size, bool trap, u32 client) {
    u8 t = trap ? 1u : 0u;
    for (u32 id = sh.base_buckets[shard_base_hash(sh, base)]; id != NO_NODE; id = sh.watches[id].next_base) {
        const SingleWatch& w = sh.watches[id];
        if (w.base == base && w.size == size && w.trap == t && w.client == client)
            return id;
    }
    return NO_NODE;
}

// Adds a single-granule watch to `sh`. Returns false only if a host page's 8-bit SINGLE_COUNT is
// saturated (255), in which case the caller falls back to g_multi. Range lock & sh.lock held.
static bool add_single_watch_locked(TrackShard& sh, u64 base, u64 size, const Span& sp, bool trap, u32 client,
                                    VaRunList* runs, bool other_tighten) {
    if (!single_span_can_add(sp))
        return false;
    u32 id = sh.free_watch;
    if (id != NO_NODE) {
        sh.free_watch = sh.watches[id].next_base;
    } else {
        if (sh.watch_slots == sh.watch_capacity) {
            sh.watch_capacity = sh.watch_capacity ? sh.watch_capacity * 2 : 64;
            SingleWatch* grown =
                (SingleWatch*)realloc(sh.watches, (usize)sh.watch_capacity * sizeof(SingleWatch));
            if (!grown)
                FATAL("out of memory for write tracking");
            sh.watches = grown;
        }
        id = sh.watch_slots++;
    }
    publish_shard_live(sh);
    SingleWatch& w = sh.watches[id];
    w = {base,    size,    sp.start, sp.end,  client,  NO_NODE,
         NO_NODE, NO_NODE, NO_NODE,  NO_NODE, NO_NODE, trap ? (u8)1 : (u8)0,
         {}};
    sh.live_count++;
    if (sh.live_count >= (sh.base_bucket_mask + 1) * 2)
        shard_base_rehash(sh, id);
    {
        u32 b = shard_base_hash(sh, base);
        u32 head = sh.base_buckets[b];
        w.prev_base = NO_NODE;
        w.next_base = head;
        if (head != NO_NODE)
            sh.watches[head].prev_base = id;
        sh.base_buckets[b] = id;
    }
    if (sh.live_count >= (sh.granule_bucket_mask + 1) * 2)
        shard_granule_rehash(sh, id);
    {
        u32 b = shard_granule_hash(sh, sp.start >> GRANULE_SHIFT);
        u32 head = sh.granule_buckets[b];
        w.prev_granule = NO_NODE;
        w.next_granule = head;
        if (head != NO_NODE)
            sh.watches[head].prev_granule = id;
        sh.granule_buckets[b] = id;
    }
    {
        u32 h = shard_va_bucket(base >> VA_BUCKET_SHIFT);
        u32 head = sh.va_buckets[h];
        w.prev_va = NO_NODE;
        w.next_va = head;
        if (head != NO_NODE)
            sh.watches[head].prev_va = id;
        else
            sh.va_nonempty_bits[h >> 6] |= (1ull << (h & 63));
        sh.va_buckets[h] = id;
    }
    count_span_granule(sp, +1, SINGLE_ONE, runs, sh.last_range, other_tighten);
    return true;
}

// Ends single-granule watch `id` in `sh`. Callers must call mark_runs_in_flight_range() and
// publish_shard_empty(sh) before releasing sh.lock.
static void end_single_watch(TrackShard& sh, u32 id, ReportList* reports, VaRunList* runs) {
    SingleWatch& w = sh.watches[id];
    {
        u32 prev = w.prev_granule, next = w.next_granule;
        if (prev != NO_NODE)
            sh.watches[prev].next_granule = next;
        else
            sh.granule_buckets[shard_granule_hash(sh, w.span_start >> GRANULE_SHIFT)] = next;
        if (next != NO_NODE)
            sh.watches[next].prev_granule = prev;
    }
    {
        u32 prev = w.prev_va, next = w.next_va;
        if (prev != NO_NODE) {
            sh.watches[prev].next_va = next;
        } else {
            u32 h = shard_va_bucket(w.base >> VA_BUCKET_SHIFT);
            sh.va_buckets[h] = next;
            if (next == NO_NODE)
                sh.va_nonempty_bits[h >> 6] &= ~(1ull << (h & 63));
        }
        if (next != NO_NODE)
            sh.watches[next].prev_va = prev;
    }
    {
        u32 prev = w.prev_base, next = w.next_base;
        if (prev != NO_NODE)
            sh.watches[prev].next_base = next;
        else
            sh.base_buckets[shard_base_hash(sh, w.base)] = next;
        if (next != NO_NODE)
            sh.watches[next].prev_base = prev;
    }
    sh.live_count--;
    Span sp = {w.span_start, w.span_end};
    u64 base = w.base, size = w.size;
    u32 client = w.client;
    w.size = 0;
    w.next_base = sh.free_watch;
    w.prev_base = NO_NODE;
    w.next_granule = NO_NODE;
    w.prev_granule = NO_NODE;
    w.next_va = NO_NODE;
    w.prev_va = NO_NODE;
    sh.free_watch = id;
    count_span_granule(sp, -1, SINGLE_ONE, runs, sh.last_range, false);
    if (reports)
        reports->push({base, size, client});
}

// Ends all non-trap single-granule watches covering `key` in `sh`. Returns number ended.
static u32 end_single_watches_at(TrackShard& sh, u64 key, const u16* count_ptr, ReportList* reports,
                                 VaRunList* runs) {
    u64 granule = key >> GRANULE_SHIFT;
    u32 ended = 0;
    for (u32 id = sh.granule_buckets[shard_granule_hash(sh, granule)]; id != NO_NODE;) {
        const SingleWatch& w = sh.watches[id];
        u32 next_id = w.next_granule;
        if (!w.trap && w.span_start <= key && key < w.span_end) {
            end_single_watch(sh, id, reports, runs);
            ended++;
            if (!count_ptr || !(*count_ptr & SINGLE_MASK))
                break;
        }
        id = next_id;
    }
    return ended;
}

// --- multi-granule watch index (g_multi) -------------------------------------------------------------

static u32 granule_hash(u64 granule) {
    return (u32)((granule * 0x9E3779B97F4A7C15ull) >> 40) & g_multi.bucket_mask;
}

static void index_rehash() {
    u32 mask = g_multi.bucket_mask * 2 + 1;
    u32* buckets = (u32*)malloc((mask + 1) * sizeof(u32));
    if (!buckets)
        FATAL("out of memory for write tracking");
    memset(buckets, 0xFF, (mask + 1) * sizeof(u32));
    free(g_multi.buckets);
    g_multi.buckets = buckets;
    g_multi.bucket_mask = mask;
    for (u32 i = 0; i < g_multi.node_slots; i++) {
        GranuleNode& n = g_multi.nodes[i];
        if (n.watch == NO_NODE)
            continue;
        u32 b = granule_hash(n.granule);
        u32 head = g_multi.buckets[b];
        n.prev = NO_NODE;
        n.next = head;
        if (head != NO_NODE)
            g_multi.nodes[head].prev = i;
        g_multi.buckets[b] = i;
    }
}

static void index_add(u64 granule, u32 watch) {
    if (g_multi.node_count >= (g_multi.bucket_mask + 1) * 2)
        index_rehash();
    u32 n = g_multi.free_node;
    if (n != NO_NODE) {
        g_multi.free_node = g_multi.nodes[n].next;
    } else {
        if (g_multi.node_slots == g_multi.node_capacity) {
            g_multi.node_capacity = g_multi.node_capacity ? g_multi.node_capacity * 2 : 1024;
            GranuleNode* grown =
                (GranuleNode*)realloc(g_multi.nodes, g_multi.node_capacity * sizeof(GranuleNode));
            if (!grown)
                FATAL("out of memory for write tracking");
            g_multi.nodes = grown;
        }
        n = g_multi.node_slots++;
    }
    u32 b = granule_hash(granule);
    u32 head = g_multi.buckets[b];
    g_multi.nodes[n] = {granule, watch, head, NO_NODE, g_multi.watches[watch].first_node};
    if (head != NO_NODE)
        g_multi.nodes[head].prev = n;
    g_multi.buckets[b] = n;
    g_multi.watches[watch].first_node = n;
    g_multi.node_count++;
}

static void index_remove_watch(u32 id) {
    u32 n = g_multi.watches[id].first_node;
    g_multi.watches[id].first_node = NO_NODE;
    while (n != NO_NODE) {
        GranuleNode& node = g_multi.nodes[n];
        u32 next_in_watch = node.watch_next;
        u32 prev = node.prev;
        u32 next = node.next;
        if (prev != NO_NODE)
            g_multi.nodes[prev].next = next;
        else
            g_multi.buckets[granule_hash(node.granule)] = next;
        if (next != NO_NODE)
            g_multi.nodes[next].prev = prev;
        node.watch = NO_NODE;
        node.next = g_multi.free_node;
        node.prev = NO_NODE;
        node.watch_next = NO_NODE;
        g_multi.free_node = n;
        g_multi.node_count--;
        n = next_in_watch;
    }
}

static void index_watch_add(u32 id) {
    const Watch& w = g_multi.watches[id];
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

static u32 base_hash(u64 base) {
    return (u32)(((base ^ (base >> 12)) * 0x9E3779B97F4A7C15ull) >> 40) & g_multi.base_bucket_mask;
}

static void base_index_rehash(u32 exclude_id) {
    u32 mask = g_multi.base_bucket_mask * 2 + 1;
    u32* buckets = (u32*)malloc((usize)(mask + 1) * sizeof(u32));
    if (!buckets)
        FATAL("out of memory for write tracking");
    memset(buckets, 0xFF, (usize)(mask + 1) * sizeof(u32));
    free(g_multi.base_buckets);
    g_multi.base_buckets = buckets;
    g_multi.base_bucket_mask = mask;
    for (u32 i = 0; i < g_multi.watch_slots; i++) {
        if (i == exclude_id)
            continue;
        Watch& w = g_multi.watches[i];
        if (!w.size)
            continue;
        u32 b = base_hash(w.base);
        u32 head = g_multi.base_buckets[b];
        w.prev_base = NO_NODE;
        w.next_base = head;
        if (head != NO_NODE)
            g_multi.watches[head].prev_base = i;
        g_multi.base_buckets[b] = i;
    }
}

static void base_index_add(u32 id) {
    if (g_multi.live_count >= (g_multi.base_bucket_mask + 1) * 2)
        base_index_rehash(id);
    Watch& w = g_multi.watches[id];
    u32 b = base_hash(w.base);
    u32 head = g_multi.base_buckets[b];
    w.prev_base = NO_NODE;
    w.next_base = head;
    if (head != NO_NODE)
        g_multi.watches[head].prev_base = id;
    g_multi.base_buckets[b] = id;
}

static void base_index_remove(u32 id) {
    Watch& w = g_multi.watches[id];
    u32 prev = w.prev_base;
    u32 next = w.next_base;
    if (prev != NO_NODE)
        g_multi.watches[prev].next_base = next;
    else
        g_multi.base_buckets[base_hash(w.base)] = next;
    if (next != NO_NODE)
        g_multi.watches[next].prev_base = prev;
    w.prev_base = NO_NODE;
    w.next_base = NO_NODE;
}

static u32 va_hash(u64 bucket) {
    return (u32)((bucket * 0x9E3779B97F4A7C15ull) >> 40) & g_multi.va_bucket_mask;
}

static void va_index_rehash() {
    u32 mask = g_multi.va_bucket_mask * 2 + 1;
    u32* buckets = (u32*)malloc((usize)(mask + 1) * sizeof(u32));
    if (!buckets)
        FATAL("out of memory for write tracking");
    memset(buckets, 0xFF, (usize)(mask + 1) * sizeof(u32));
    free(g_multi.va_buckets);
    g_multi.va_buckets = buckets;
    g_multi.va_bucket_mask = mask;
    for (u32 i = 0; i < g_multi.va_node_slots; i++) {
        GranuleNode& n = g_multi.va_nodes[i];
        if (n.watch == NO_NODE)
            continue;
        u32 b = va_hash(n.granule);
        u32 head = g_multi.va_buckets[b];
        n.prev = NO_NODE;
        n.next = head;
        if (head != NO_NODE)
            g_multi.va_nodes[head].prev = i;
        g_multi.va_buckets[b] = i;
    }
}

static void va_index_add(u64 bucket, u32 watch) {
    if (g_multi.va_node_count >= (g_multi.va_bucket_mask + 1) * 2)
        va_index_rehash();
    u32 n = g_multi.va_free_node;
    if (n != NO_NODE) {
        g_multi.va_free_node = g_multi.va_nodes[n].next;
    } else {
        if (g_multi.va_node_slots == g_multi.va_node_capacity) {
            g_multi.va_node_capacity = g_multi.va_node_capacity ? g_multi.va_node_capacity * 2 : 1024;
            GranuleNode* grown = (GranuleNode*)realloc(g_multi.va_nodes,
                                                       (usize)g_multi.va_node_capacity * sizeof(GranuleNode));
            if (!grown)
                FATAL("out of memory for write tracking");
            g_multi.va_nodes = grown;
        }
        n = g_multi.va_node_slots++;
    }
    u32 b = va_hash(bucket);
    u32 head = g_multi.va_buckets[b];
    g_multi.va_nodes[n] = {bucket, watch, head, NO_NODE, g_multi.watches[watch].first_va_node};
    if (head != NO_NODE)
        g_multi.va_nodes[head].prev = n;
    g_multi.va_buckets[b] = n;
    g_multi.watches[watch].first_va_node = n;
    g_multi.va_node_count++;
}

static void va_index_remove_watch(u32 id) {
    u32 n = g_multi.watches[id].first_va_node;
    g_multi.watches[id].first_va_node = NO_NODE;
    while (n != NO_NODE) {
        GranuleNode& node = g_multi.va_nodes[n];
        u32 next_in_watch = node.watch_next;
        u32 prev = node.prev;
        u32 next = node.next;
        if (prev != NO_NODE)
            g_multi.va_nodes[prev].next = next;
        else
            g_multi.va_buckets[va_hash(node.granule)] = next;
        if (next != NO_NODE)
            g_multi.va_nodes[next].prev = prev;
        node.watch = NO_NODE;
        node.next = g_multi.va_free_node;
        node.prev = NO_NODE;
        node.watch_next = NO_NODE;
        g_multi.va_free_node = n;
        g_multi.va_node_count--;
        n = next_in_watch;
    }
}

static void va_index_watch_add(u32 id) {
    const Watch& w = g_multi.watches[id];
    if (!w.size)
        return;
    u64 first = w.base >> VA_BUCKET_SHIFT;
    u64 last = (w.base + w.size - 1) >> VA_BUCKET_SHIFT;
    for (u64 b = first; b <= last; b++)
        va_index_add(b, id);
}

static u32 find_multi_watch(u64 base, u64 size, bool trap, u32 client) {
    for (u32 id = g_multi.base_buckets[base_hash(base)]; id != NO_NODE; id = g_multi.watches[id].next_base) {
        const Watch& w = g_multi.watches[id];
        if (w.base == base && w.size == size && w.trap == trap && w.client == client)
            return id;
    }
    return NO_NODE;
}

// Adds a multi-granule watch to g_multi and updates each touched shard's MULTI_COUNT one shard at a
// time. Range lock and g_multi.lock held exclusively.
static void add_multi_watch_locked(u64 base, u64 size, const Span* src_spans, Span* owned_heap_spans,
                                   u32 span_count, bool trap, u32 client, VaRunList* runs,
                                   StripeTrack* track) {
    u32 id = g_multi.free_watch;
    if (id != NO_NODE) {
        g_multi.free_watch = g_multi.watches[id].next_free;
    } else {
        if (g_multi.watch_slots == g_multi.watch_capacity) {
            g_multi.watch_capacity = g_multi.watch_capacity ? g_multi.watch_capacity * 2 : 256;
            Watch* grown = (Watch*)realloc(g_multi.watches, (usize)g_multi.watch_capacity * sizeof(Watch));
            if (!grown)
                FATAL("out of memory for write tracking");
            g_multi.watches = grown;
        }
        id = g_multi.watch_slots++;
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
    publish_multi_live();
    g_multi.watches[id] = {base,   size,    stored_spans, inline_span, span_count, trap,
                           client, NO_NODE, NO_NODE,      NO_NODE,     NO_NODE,    NO_NODE};
    g_multi.live_count++;
    if (trap)
        g_multi.trap_count++;
    base_index_add(id);
    va_index_watch_add(id);
    index_watch_add(id);
    const Span* sp = watch_spans(g_multi.watches[id]);
    for (u32 i = 0; i < span_count; i++)
        count_span_multi(sp[i], +1, runs, track, IN_FLIGHT_TIGHTEN);
}

// Ends multi-granule watch `id` in g_multi and updates each touched shard's MULTI_COUNT one shard at a
// time. Range lock and g_multi.lock held exclusively.
static void end_multi_watch(u32 id, ReportList* reports, VaRunList* runs, StripeTrack* track) {
    Watch& w = g_multi.watches[id];
    index_remove_watch(id);
    va_index_remove_watch(id);
    base_index_remove(id);
    g_multi.live_count--;
    if (w.trap)
        g_multi.trap_count--;
    u32 sc = w.span_count;
    Span inline_sp = w.inline_span;
    Span* heap_sp = w.spans;
    u64 base = w.base, size = w.size;
    u32 client = w.client;
    w = {};
    w.next_free = g_multi.free_watch;
    w.next_base = NO_NODE;
    w.prev_base = NO_NODE;
    w.first_node = NO_NODE;
    w.first_va_node = NO_NODE;
    g_multi.free_watch = id;
    const Span* sp = sc <= 1 ? &inline_sp : heap_sp;
    for (u32 i = 0; i < sc; i++)
        count_span_multi(sp[i], -1, runs, track, IN_FLIGHT_RELAX);
    if (reports)
        reports->push({base, size, client});
    if (heap_sp)
        free(heap_sp);
}

// Ends all non-trap multi-granule watches covering `key`. Returns number ended. g_multi.lock held.
static u32 end_multi_watches_at(u64 key, const u16* count_ptr, ReportList* reports, VaRunList* runs,
                                StripeTrack* track) {
    u64 granule = key >> GRANULE_SHIFT;
    u32 ended = 0;
    for (u32 n = g_multi.buckets[granule_hash(granule)]; n != NO_NODE;) {
        const GranuleNode node = g_multi.nodes[n];
        n = node.next;
        if (node.granule != granule)
            continue;
        const Watch& w = g_multi.watches[node.watch];
        if (!w.trap && watch_covers(w, key)) {
            end_multi_watch(node.watch, reports, runs, track);
            ended++;
            if (!count_ptr || !(*count_ptr & MULTI_MASK))
                break;
            n = g_multi.buckets[granule_hash(granule)]; // the chain changed: look again
        }
    }
    return ended;
}

// Watches ended without a write during range release, reported as dropped once no lock is held.
static struct {
    SRWLOCK lock;
    Report* items;
    u32 count, capacity;
} g_dropped = {SRWLOCK_INIT};

static void append_dropped(const ReportList& local) {
    if (!local.count)
        return;
    AcquireSRWLockExclusive(&g_dropped.lock);
    if (g_dropped.count + local.count > g_dropped.capacity) {
        u32 capacity = g_dropped.capacity ? g_dropped.capacity * 2 : 64;
        while (capacity < g_dropped.count + local.count)
            capacity *= 2;
        Report* grown = (Report*)realloc(g_dropped.items, (usize)capacity * sizeof(Report));
        if (!grown)
            FATAL("out of memory for write tracking");
        g_dropped.items = grown;
        g_dropped.capacity = capacity;
    }
    memcpy(g_dropped.items + g_dropped.count, local.items, (usize)local.count * sizeof(Report));
    g_dropped.count += local.count;
    ReleaseSRWLockExclusive(&g_dropped.lock);
}

// Ends all watches (traps too, with `traps`) reporting into [start, end) across g_multi and all
// shards whose per-shard VA non-empty bitmap intersects [start, end). Non-trap watches are appended
// to `dropped_out`. Range lock held (shared or exclusive), no tracking locks held.
static void end_all_watches_reporting_in(u64 start, u64 end, bool traps, ReportList* dropped_out,
                                         VaRunList* runs, StripeTrack* track) {
    if (start >= end || !g_track.live)
        return;
    u64 first = start >> VA_BUCKET_SHIFT;
    u64 last = (end - 1) >> VA_BUCKET_SHIFT;
    bool narrow = (last - first) < 64;

    // 1. Check single-granule shards via each shard's lock-free 128-bit va_nonempty_bits bitmap.
    if (narrow) {
        if (first == last) {
            u32 h = shard_va_bucket(first);
            u32 widx = h >> 6;
            u64 mask = 1ull << (h & 63);
            for (u32 s = 0; s < TRACK_SHARDS; s++) {
                TrackShard& sh = g_shards[s];
                if ((*(const volatile u64*)&sh.va_nonempty_bits[widx] & mask) == 0)
                    continue;
                u32 run_base = runs->count;
                AcquireSRWLockExclusive(&sh.lock);
                for (u32 id = sh.va_buckets[h]; id != NO_NODE;) {
                    const SingleWatch& w = sh.watches[id];
                    u32 next_id = w.next_va;
                    if (w.base < end && w.base + w.size > start && (traps || !w.trap)) {
                        if (!w.trap && dropped_out)
                            dropped_out->push({w.base, w.size, w.client});
                        end_single_watch(sh, id, nullptr, runs);
                    }
                    id = next_id;
                }
                mark_runs_in_flight_range(*runs, run_base, track, IN_FLIGHT_RELAX);
                publish_shard_empty(sh);
                ReleaseSRWLockExclusive(&sh.lock);
            }
        } else {
            u64 qbits[SHARD_VA_BUCKETS / 64u] = {};
            u32 unique_h[64];
            u32 unique_n = 0;
            for (u64 b = first; b <= last; b++) {
                u32 h = shard_va_bucket(b);
                u64 bit = 1ull << (h & 63);
                if (!(qbits[h >> 6] & bit)) {
                    qbits[h >> 6] |= bit;
                    unique_h[unique_n++] = h;
                }
            }
            for (u32 s = 0; s < TRACK_SHARDS; s++) {
                TrackShard& sh = g_shards[s];
                bool hit = false;
                for (u32 w = 0; w < SHARD_VA_BUCKETS / 64u; w++) {
                    if (qbits[w] && (*(const volatile u64*)&sh.va_nonempty_bits[w] & qbits[w])) {
                        hit = true;
                        break;
                    }
                }
                if (!hit)
                    continue;
                u32 run_base = runs->count;
                AcquireSRWLockExclusive(&sh.lock);
                for (u32 k = 0; k < unique_n; k++) {
                    u32 h = unique_h[k];
                    for (u32 id = sh.va_buckets[h]; id != NO_NODE;) {
                        const SingleWatch& w = sh.watches[id];
                        u32 next_id = w.next_va;
                        if (w.base < end && w.base + w.size > start && (traps || !w.trap)) {
                            if (!w.trap && dropped_out)
                                dropped_out->push({w.base, w.size, w.client});
                            end_single_watch(sh, id, nullptr, runs);
                        }
                        id = next_id;
                    }
                }
                mark_runs_in_flight_range(*runs, run_base, track, IN_FLIGHT_RELAX);
                publish_shard_empty(sh);
                ReleaseSRWLockExclusive(&sh.lock);
            }
        }
    } else {
        for (u32 s = 0; s < TRACK_SHARDS; s++) {
            TrackShard& sh = g_shards[s];
            if (*(const volatile u32*)&sh.live_count == 0)
                continue;
            u32 run_base = runs->count;
            AcquireSRWLockExclusive(&sh.lock);
            for (u32 id = 0; id < sh.watch_slots; id++) {
                const SingleWatch& w = sh.watches[id];
                if (!w.size)
                    continue;
                if (w.base < end && w.base + w.size > start && (traps || !w.trap)) {
                    if (!w.trap && dropped_out)
                        dropped_out->push({w.base, w.size, w.client});
                    end_single_watch(sh, id, nullptr, runs);
                }
            }
            mark_runs_in_flight_range(*runs, run_base, track, IN_FLIGHT_RELAX);
            publish_shard_empty(sh);
            ReleaseSRWLockExclusive(&sh.lock);
        }
    }

    // 2. Check g_multi only if any multi-granule watch is live.
    if (*(const volatile u32*)&g_multi.live_count == 0)
        return;
    AcquireSRWLockExclusive(&g_multi.lock);
    if (g_multi.live_count) {
        if (narrow) {
            for (u64 b = first; b <= last; b++) {
                for (u32 n = g_multi.va_buckets[va_hash(b)]; n != NO_NODE;) {
                    const GranuleNode node = g_multi.va_nodes[n];
                    n = node.next;
                    if (node.granule != b)
                        continue;
                    u32 id = node.watch;
                    const Watch& w = g_multi.watches[id];
                    if (w.base < end && w.base + w.size > start && (traps || !w.trap)) {
                        if (!w.trap && dropped_out)
                            dropped_out->push({w.base, w.size, w.client});
                        end_multi_watch(id, nullptr, runs, track);
                        n = g_multi.va_buckets[va_hash(b)]; // the chain changed: look again
                    }
                }
            }
        } else {
            for (u32 id = 0; id < g_multi.watch_slots; id++) {
                const Watch& w = g_multi.watches[id];
                if (!w.size)
                    continue;
                if (w.base < end && w.base + w.size > start && (traps || !w.trap)) {
                    if (!w.trap && dropped_out)
                        dropped_out->push({w.base, w.size, w.client});
                    end_multi_watch(id, nullptr, runs, track);
                }
            }
        }
        publish_multi_empty();
    }
    ReleaseSRWLockExclusive(&g_multi.lock);
}

// Reports the dropped watches noted so far. No locks held.
static void report_dropped() {
    if (!*(const volatile u32*)&g_dropped.count)
        return;
    AcquireSRWLockExclusive(&g_dropped.lock);
    Report* items = g_dropped.items;
    u32 count = g_dropped.count;
    g_dropped.items = nullptr;
    g_dropped.count = 0;
    g_dropped.capacity = 0;
    ReleaseSRWLockExclusive(&g_dropped.lock);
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
    stripe_track.count = 0;
    stripe_track.kind = 0;
    u64 t3 = t2, t4 = t2;
    u32 live_count = 0;
    if (count) {
        bool single = is_single_granule_va(start, size) && count == 1 &&
                      (spans.items[0].start >> GRANULE_SHIFT) == ((spans.items[0].end - 1) >> GRANULE_SHIFT);
        bool fell_back_multi = false;
        if (single) {
            TrackShard& sh = g_shards[granule_shard(spans.items[0].start >> GRANULE_SHIFT)];
            AcquireSRWLockExclusive(&sh.lock);
            t3 = prof ? prof_now_qpc() : 0;
            bool other_tighten = other_tighten_in_flight(stripe_track);
            if (find_single_watch(sh, start, size, trap, client) == NO_NODE) {
                if (!add_single_watch_locked(sh, start, size, spans.items[0], trap, client, &runs,
                                             other_tighten))
                    fell_back_multi = true;
            } else if (other_tighten) {
                add_addresses(spans.items[0].start, spans.items[0].end - spans.items[0].start, LEVEL_READ,
                              false, &runs, sh.last_range, true, true);
            }
            mark_runs_in_flight_range(runs, 0, &stripe_track, IN_FLIGHT_TIGHTEN);
            live_count = sh.live_count;
            t4 = prof ? prof_now_qpc() : 0;
            ReleaseSRWLockExclusive(&sh.lock);
        }
        if (!single || fell_back_multi) {
            AcquireSRWLockExclusive(&g_multi.lock);
            if (!single)
                t3 = prof ? prof_now_qpc() : 0;
            if (fell_back_multi)
                g_multi.has_single_overflow = true;
            if (find_multi_watch(start, size, trap, client) == NO_NODE) {
                Span* owned = count > 1 ? spans.detach_heap() : nullptr;
                add_multi_watch_locked(start, size, owned ? owned : spans.items, owned, count, trap, client,
                                       &runs, &stripe_track);
            } else if (other_tighten_in_flight(stripe_track)) {
                for (u32 i = 0; i < count; i++) {
                    const Span& sp = spans.items[i];
                    for (u64 cur = sp.start; cur < sp.end;) {
                        u64 stop = ALIGN_DOWN(cur, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
                        if (stop > sp.end)
                            stop = sp.end;
                        if (other_tighten_in_flight(stripe_track)) {
                            TrackShard& sh = g_shards[granule_shard(cur >> GRANULE_SHIFT)];
                            u32 run_base = runs.count;
                            AcquireSRWLockExclusive(&sh.lock);
                            add_addresses(cur, stop - cur, LEVEL_READ, false, &runs, sh.last_range, true,
                                          true);
                            mark_runs_in_flight_range(runs, run_base, &stripe_track, IN_FLIGHT_TIGHTEN);
                            ReleaseSRWLockExclusive(&sh.lock);
                        }
                        cur = stop;
                    }
                }
            }
            live_count = g_multi.live_count;
            t4 = prof ? prof_now_qpc() : 0;
            ReleaseSRWLockExclusive(&g_multi.lock);
        }
    }
    u64 a0 = (prof && runs.count) ? prof_now_qpc() : 0;
    sync_va_runs(runs, stripe_track);
    u64 apply_ticks = a0 ? prof_now_qpc() - a0 : 0;
    ReleaseSRWLockShared(&g_mem.range_lock);
    if (prof)
        record_track_prof(client, count, live_count, t1 - t0, t2 - t1, t3 - t2, t4 - t3, apply_ticks);
}

bool mem_write_watch_armed(const void* base, u64 size, u32 client) {
    if (!size || !g_track.live || g_any_tighten_in_flight)
        return false;
    u64 start = (u64)base, end = start + size;
    if (end < start)
        return false;
    if (is_single_granule_va(start, size)) {
        AcquireSRWLockShared(&g_mem.range_lock);
        const RangeSlot* s = find_range_locked(base);
        u64 va0 = start & ~(u64)(HOST_PAGE - 1);
        u64 key = (s && (const u8*)end <= s->info.base + s->info.size) ? canonical(s, va0, false) : 0;
        bool armed = false;
        if (key) {
            TrackShard& sh = g_shards[granule_shard(key >> GRANULE_SHIFT)];
            AcquireSRWLockShared(&sh.lock);
            armed = !g_any_tighten_in_flight && find_single_watch(sh, start, size, false, client) != NO_NODE;
            ReleaseSRWLockShared(&sh.lock);
        }
        ReleaseSRWLockShared(&g_mem.range_lock);
        if (armed || !*(const volatile bool*)&g_multi.has_single_overflow)
            return armed;
    }
    AcquireSRWLockShared(&g_multi.lock);
    bool armed = !g_any_tighten_in_flight && find_multi_watch(start, size, false, client) != NO_NODE;
    ReleaseSRWLockShared(&g_multi.lock);
    return armed;
}

void mem_watch_writes(const void* base, u64 size, u32 client) {
    watch_or_trap(base, size, false, client);
}

void mem_trap_stores(const void* base, u64 size) {
    watch_or_trap(base, size, true, 0);
}

static void end_armed(const void* base, u64 size, bool trap, u32 client) {
    if (!size || !g_track.live)
        return;
    u64 start = (u64)base, end = start + size;
    bool prof = prof_enabled();
    u64 t0 = prof ? prof_now_qpc() : 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 t1 = prof ? prof_now_qpc() : 0;
    VaRunList runs;
    StripeTrack stripe_track;
    stripe_track.count = 0;
    stripe_track.kind = 0;
    u64 t2 = t1, t3 = t1;
    u32 span_count = 0;
    u32 live_count = 0;
    if (is_single_granule_va(start, size)) {
        const RangeSlot* s = find_range_locked(base);
        u64 va0 = start & ~(u64)(HOST_PAGE - 1);
        u64 key = (s && end >= start && (const u8*)end <= s->info.base + s->info.size)
                      ? canonical(s, va0, false)
                      : 0;
        bool found = false;
        if (key) {
            TrackShard& sh = g_shards[granule_shard(key >> GRANULE_SHIFT)];
            AcquireSRWLockExclusive(&sh.lock);
            t2 = prof ? prof_now_qpc() : 0;
            u32 id = find_single_watch(sh, start, size, trap, client);
            if (id != NO_NODE) {
                span_count = 1;
                end_single_watch(sh, id, nullptr, &runs);
                mark_runs_in_flight_range(runs, 0, &stripe_track, IN_FLIGHT_RELAX);
                publish_shard_empty(sh);
                found = true;
            }
            live_count = sh.live_count;
            t3 = prof ? prof_now_qpc() : 0;
            ReleaseSRWLockExclusive(&sh.lock);
        }
        // A store trap on a placeholder page survives remaps, so its canonical frame (and shard) may
        // have changed since it was armed: scan shards only in that rare case.
        if (!found && trap) {
            for (u32 si = 0; si < TRACK_SHARDS && !found; si++) {
                TrackShard& sh = g_shards[si];
                if (*(const volatile u32*)&sh.live_count == 0)
                    continue;
                u32 run_base = runs.count;
                AcquireSRWLockExclusive(&sh.lock);
                u32 id = find_single_watch(sh, start, size, true, client);
                if (id != NO_NODE) {
                    span_count = 1;
                    end_single_watch(sh, id, nullptr, &runs);
                    mark_runs_in_flight_range(runs, run_base, &stripe_track, IN_FLIGHT_RELAX);
                    publish_shard_empty(sh);
                    found = true;
                }
                ReleaseSRWLockExclusive(&sh.lock);
            }
        }
        if (!found && ((trap && *(const volatile u32*)&g_multi.trap_count != 0) ||
                       *(const volatile bool*)&g_multi.has_single_overflow)) {
            AcquireSRWLockExclusive(&g_multi.lock);
            u32 id = find_multi_watch(start, size, trap, client);
            if (id != NO_NODE) {
                span_count = g_multi.watches[id].span_count;
                end_multi_watch(id, nullptr, &runs, &stripe_track);
                publish_multi_empty();
            }
            ReleaseSRWLockExclusive(&g_multi.lock);
        }
    } else if (*(const volatile u32*)&g_multi.live_count != 0) {
        AcquireSRWLockExclusive(&g_multi.lock);
        t2 = prof ? prof_now_qpc() : 0;
        u32 id = find_multi_watch(start, size, trap, client);
        if (id != NO_NODE) {
            span_count = g_multi.watches[id].span_count;
            end_multi_watch(id, nullptr, &runs, &stripe_track);
            publish_multi_empty();
        }
        live_count = g_multi.live_count;
        t3 = prof ? prof_now_qpc() : 0;
        ReleaseSRWLockExclusive(&g_multi.lock);
    }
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
    StripeTrack stripe_track;
    stripe_track.count = 0;
    stripe_track.kind = 0;
    u64 t3 = t2, t4 = t2;
    u32 live_count = 0;
    if (spans.count == 1 &&
        (spans.items[0].start >> GRANULE_SHIFT) == ((spans.items[0].end - 1) >> GRANULE_SHIFT)) {
        TrackShard& sh = g_shards[granule_shard(spans.items[0].start >> GRANULE_SHIFT)];
        AcquireSRWLockExclusive(&sh.lock);
        t3 = prof ? prof_now_qpc() : 0;
        take_span_granule(spans.items[0], take, &unchanged, &runs, sh.last_range,
                          other_tighten_in_flight(stripe_track));
        mark_runs_in_flight_range(runs, 0, &stripe_track, take ? IN_FLIGHT_TIGHTEN : IN_FLIGHT_RELAX);
        live_count = sh.live_count;
        t4 = prof ? prof_now_qpc() : 0;
        ReleaseSRWLockExclusive(&sh.lock);
    } else {
        t3 = prof ? prof_now_qpc() : 0;
        for (u32 i = 0; i < spans.count; i++)
            take_span_multi(spans.items[i], take, &unchanged, &runs, &stripe_track);
        t4 = prof ? prof_now_qpc() : 0;
    }
    u64 a0 = (prof && runs.count) ? prof_now_qpc() : 0;
    sync_va_runs(runs, stripe_track);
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
        u32 next_op;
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
    u32 shard_head[TRACK_SHARDS];
    u32 shard_tail[TRACK_SHARDS];
    u32 shard_mask = 0;
    u32 multi_head = NO_NODE, multi_tail = NO_NODE;
    bool any_multi_take = false;

    // Lock order: range_lock shared -> g_multi.lock (if needed) -> one shard lock at a time.
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 t1 = prof ? prof_now_qpc() : 0;
    const RangeSlot* last_range = nullptr;
    bool any_take = false;
    bool any_watch = false;

    for (u32 i = 0; i < count; i++) {
        const MemWatchTakeOp& op = ops[i];
        u64 start = (u64)op.base;
        prep[i] = {start, op.size, spans.count, 0, NO_NODE, false, op.watch, op.take};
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
        if (!(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
            spans.push({aligned_start, aligned_end});
            prep[i].span_count = 1;
        } else if ((aligned_start >> MEM_PAGE_SHIFT) == ((aligned_end - 1) >> MEM_PAGE_SHIFT)) {
            u32 page = (u32)((aligned_start - (u64)s->info.base) >> MEM_PAGE_SHIFT);
            u32 id = frame_at_range_locked(s, page, false);
            if (id != MEM_INVALID_PFN) {
                u64 off = aligned_start & (MEM_PAGE_SIZE - 1);
                u64 key = CANON_FRAME | ((u64)id << MEM_PAGE_SHIFT) | off;
                spans.push({key, key + (aligned_end - aligned_start)});
                prep[i].span_count = 1;
            }
        } else {
            SpanList tmp;
            canonical_spans(s, start, end, &tmp);
            for (u32 k = 0; k < tmp.count; k++)
                spans.push(tmp.items[k]);
            prep[i].span_count = tmp.count;
        }

        if (!prep[i].span_count) {
            if (op.take && taken_out)
                taken_out[i] = true;
            continue;
        }
        const Span& sp0 = spans.items[prep[i].span_first];
        bool single = prep[i].span_count == 1 &&
                      (sp0.start >> GRANULE_SHIFT) == ((sp0.end - 1) >> GRANULE_SHIFT) &&
                      (!op.watch || is_single_granule_va(start, op.size));
        if (single) {
            u32 sh_idx = granule_shard(sp0.start >> GRANULE_SHIFT);
            u32 bit = 1u << sh_idx;
            if (!(shard_mask & bit)) {
                shard_mask |= bit;
                shard_head[sh_idx] = shard_tail[sh_idx] = i;
            } else {
                prep[shard_tail[sh_idx]].next_op = i;
                shard_tail[sh_idx] = i;
            }
        } else {
            if (multi_head == NO_NODE)
                multi_head = multi_tail = i;
            else {
                prep[multi_tail].next_op = i;
                multi_tail = i;
            }
            if (op.take)
                any_multi_take = true;
        }
    }

    u64 t2 = prof ? prof_now_qpc() : 0;
    u64 lock_wait_ticks = 0, idx_ticks = 0, apply_ticks = 0;
    u32 live_count = 0;

    if (any_take || any_watch) {
        VaRunList runs;
        StripeTrack stripe_track;
        stripe_track.count = 0;
        stripe_track.kind = 0;
        bool saw_single_overflow = false;
        u64 b0 = prof ? prof_now_qpc() : 0;

        // Sub-pass B0: multi-granule takes first (rare) so watched+taken pages transition to NOACCESS once.
        if (any_multi_take) {
            for (u32 i = multi_head; i != NO_NODE; i = prep[i].next_op) {
                const PreparedOp& p = prep[i];
                if (!p.take)
                    continue;
                u64 unchanged = 0;
                for (u32 k = 0; k < p.span_count; k++)
                    take_span_multi(spans.items[p.span_first + k], true, &unchanged, &runs, &stripe_track);
                if (taken_out)
                    taken_out[i] = (unchanged == 0);
            }
        }

        // Sub-pass B1: single-granule ops grouped per shard — each shard lock is held only for its own
        // handful of ops, avoiding multi-millisecond global stalls on faulting workers.
        u32 active = shard_mask;
        while (active) {
            unsigned long sbit = 0;
            _BitScanForward(&sbit, active);
            active &= active - 1;
            TrackShard& sh = g_shards[sbit];
            u32 run_base = runs.count;
            if (!TryAcquireSRWLockExclusive(&sh.lock)) {
                u64 lw0 = prof ? prof_now_qpc() : 0;
                AcquireSRWLockExclusive(&sh.lock);
                if (prof)
                    lock_wait_ticks += prof_now_qpc() - lw0;
            }
            bool other_tighten = other_tighten_in_flight(stripe_track);
            if (any_take) {
                for (u32 i = shard_head[sbit]; i != NO_NODE; i = prep[i].next_op) {
                    const PreparedOp& p = prep[i];
                    if (!p.take)
                        continue;
                    u64 unchanged = 0;
                    take_span_granule(spans.items[p.span_first], true, &unchanged, &runs, sh.last_range,
                                      other_tighten);
                    if (taken_out)
                        taken_out[i] = (unchanged == 0);
                }
            }
            if (any_watch) {
                for (u32 i = shard_head[sbit]; i != NO_NODE;) {
                    u32 next_i = prep[i].next_op;
                    const PreparedOp& p = prep[i];
                    if (p.watch) {
                        const Span& sp = spans.items[p.span_first];
                        if (find_single_watch(sh, p.start, p.size, false, watch_client) != NO_NODE) {
                            if (watched_out)
                                watched_out[i] = true;
                            if (other_tighten)
                                add_addresses(sp.start, sp.end - sp.start, LEVEL_READ, false, &runs,
                                              sh.last_range, true, true);
                        } else if (!add_single_watch_locked(sh, p.start, p.size, sp, false, watch_client,
                                                            &runs, other_tighten)) {
                            // 8-bit SINGLE_COUNT saturated on this page: defer to g_multi.
                            prep[i].next_op = NO_NODE;
                            if (multi_head == NO_NODE)
                                multi_head = multi_tail = i;
                            else {
                                prep[multi_tail].next_op = i;
                                multi_tail = i;
                            }
                            saw_single_overflow = true;
                        }
                    }
                    i = next_i;
                }
            }
            mark_runs_in_flight_range(runs, run_base, &stripe_track, IN_FLIGHT_TIGHTEN);
            live_count += sh.live_count;
            ReleaseSRWLockExclusive(&sh.lock);
        }

        // Sub-pass B2: multi-granule watch ops (<3% of watches, e.g. multi-page textures).
        if (any_watch && multi_head != NO_NODE) {
            if (!TryAcquireSRWLockExclusive(&g_multi.lock)) {
                u64 lw0 = prof ? prof_now_qpc() : 0;
                AcquireSRWLockExclusive(&g_multi.lock);
                if (prof)
                    lock_wait_ticks += prof_now_qpc() - lw0;
            }
            if (saw_single_overflow)
                g_multi.has_single_overflow = true;
            for (u32 i = multi_head; i != NO_NODE; i = prep[i].next_op) {
                const PreparedOp& p = prep[i];
                if (!p.watch || !p.span_count)
                    continue;
                if (find_multi_watch(p.start, p.size, false, watch_client) != NO_NODE) {
                    if (watched_out)
                        watched_out[i] = true;
                    if (other_tighten_in_flight(stripe_track)) {
                        for (u32 k = 0; k < p.span_count; k++) {
                            const Span& sp = spans.items[p.span_first + k];
                            for (u64 cur = sp.start; cur < sp.end;) {
                                u64 stop = ALIGN_DOWN(cur, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
                                if (stop > sp.end)
                                    stop = sp.end;
                                if (other_tighten_in_flight(stripe_track)) {
                                    TrackShard& sh = g_shards[granule_shard(cur >> GRANULE_SHIFT)];
                                    u32 run_base = runs.count;
                                    AcquireSRWLockExclusive(&sh.lock);
                                    add_addresses(cur, stop - cur, LEVEL_READ, false, &runs, sh.last_range,
                                                  true, true);
                                    mark_runs_in_flight_range(runs, run_base, &stripe_track,
                                                              IN_FLIGHT_TIGHTEN);
                                    ReleaseSRWLockExclusive(&sh.lock);
                                }
                                cur = stop;
                            }
                        }
                    }
                    continue;
                }
                add_multi_watch_locked(p.start, p.size, &spans.items[p.span_first], nullptr, p.span_count,
                                       false, watch_client, &runs, &stripe_track);
            }
            live_count += g_multi.live_count;
            ReleaseSRWLockExclusive(&g_multi.lock);
        }

        if (prof) {
            u64 b1 = prof_now_qpc();
            u64 total_b = b1 - b0;
            idx_ticks = total_b > lock_wait_ticks ? total_b - lock_wait_ticks : 0;
        }

        if (runs.count) {
            u64 a0 = prof ? prof_now_qpc() : 0;
            sync_va_runs(runs, stripe_track, true);
            if (prof)
                apply_ticks = prof_now_qpc() - a0;
        }
    }
    ReleaseSRWLockShared(&g_mem.range_lock);

    if (prep != stack_prep)
        free(prep);

    if (prof && (any_take || any_watch))
        record_track_prof(watch_client, spans.count, live_count, t1 - t0, t2 - t1, lock_wait_ticks, idx_ticks,
                          apply_ticks);
}

void mem_end_write_watches(const void* base, u64 size) {
    if (!size || (!tracking_active() && !any_relax_in_flight()))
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
        StripeTrack stripe_track;
        stripe_track.count = 0;
        stripe_track.kind = 0;
        bool hold_multi = *(const volatile u32*)&g_multi.live_count != 0;
        if (hold_multi)
            AcquireSRWLockExclusive(&g_multi.lock);
        for (u32 i = 0; i < spans.count; i++) {
            const Span& sp = spans.items[i];
            for (u64 cur = sp.start; cur < sp.end;) {
                u64 stop = ALIGN_DOWN(cur, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
                if (stop > sp.end)
                    stop = sp.end;
                TrackShard& sh = g_shards[granule_shard(cur >> GRANULE_SHIFT)];
                u32 run_base = runs.count;
                bool has_multi = false;
                AcquireSRWLockExclusive(&sh.lock);
                if (sh.live_count || hold_multi) {
                    for (u64 key = cur; key < stop; key += HOST_PAGE) {
                        const u16* c = page_count_in_range(s, key);
                        if (!c)
                            continue;
                        if (sh.live_count && (*c & SINGLE_MASK))
                            (void)end_single_watches_at(sh, key, c, &reports, &runs);
                        if (hold_multi && (*c & MULTI_MASK))
                            has_multi = true;
                    }
                }
                add_addresses(cur, stop - cur, LEVEL_WRITE, false, &runs, sh.last_range, true, false);
                mark_runs_in_flight_range(runs, run_base, &stripe_track, IN_FLIGHT_RELAX);
                publish_shard_empty(sh);
                ReleaseSRWLockExclusive(&sh.lock);
                if (has_multi) {
                    for (u64 key = cur; key < stop; key += HOST_PAGE) {
                        const u16* c = page_count_in_range(s, key);
                        if (c && (*c & MULTI_MASK))
                            (void)end_multi_watches_at(key, c, &reports, &runs, &stripe_track);
                    }
                }
                cur = stop;
            }
        }
        if (hold_multi) {
            publish_multi_empty();
            ReleaseSRWLockExclusive(&g_multi.lock);
        }
        if (g_track.taken) {
            for (u64 va = start; va < end;) {
                u64 page_stop = ALIGN_DOWN(va, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
                if (page_stop > end)
                    page_stop = end;
                u64 key0 = canonical(s, va, true);
                if (key0) {
                    TrackShard& sh = g_shards[granule_shard(key0 >> GRANULE_SHIFT)];
                    AcquireSRWLockShared(&sh.lock);
                    for (u64 pva = va; pva < page_stop; pva += HOST_PAGE) {
                        u64 key = key0 + (pva - va);
                        const u16* c = page_count_in_range(s, key);
                        if (!c || !(*c & TAKEN))
                            continue;
                        if (!taken && !(taken = (u64*)malloc(((end - start) / HOST_PAGE + 1) * sizeof(u64))))
                            FATAL("out of memory for write tracking");
                        taken[taken_count++] = pva;
                    }
                    ReleaseSRWLockShared(&sh.lock);
                }
                va = page_stop;
            }
        }
        sync_va_runs(runs, stripe_track);
    }
    ReleaseSRWLockShared(&g_mem.range_lock);
    report_writes(reports);
    for (u32 i = 0; i < taken_count && g_track.taken_listener; i++)
        g_track.taken_listener((const void*)taken[i]);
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
    if (s) {
        u64 range_end = (u64)s->info.base + s->info.size;
        if (end > range_end)
            end = range_end;
        if (end > start) {
            u64 aligned_end = ALIGN_UP(end, (u64)HOST_PAGE);
            for (u64 va = start; va < aligned_end;) {
                u64 page_stop = ALIGN_DOWN(va, MEM_PAGE_SIZE) + MEM_PAGE_SIZE;
                if (page_stop > aligned_end)
                    page_stop = aligned_end;
                u64 key0 = canonical(s, va, true);
                if (key0) {
                    TrackShard& sh = g_shards[granule_shard(key0 >> GRANULE_SHIFT)];
                    AcquireSRWLockShared(&sh.lock);
                    for (u64 pva = va; pva < page_stop; pva += HOST_PAGE) {
                        const u16* c = page_count_in_range(s, key0 + (pva - va));
                        if (c && (*c & TAKEN))
                            taken.push(pva);
                    }
                    ReleaseSRWLockShared(&sh.lock);
                }
                va = page_stop;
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
    DWORD old;
    if (!VirtualProtect((void*)start, end - start, level == LEVEL_NONE ? PAGE_NOACCESS : read_only(s), &old))
        LOG_W_ONCE("memory", "cannot change the protection of %p (+0x%llx) for access tracking (%lu)",
                   (void*)start, end - start, GetLastError());
}

// Called under g_mem.range_lock exclusive (no concurrent tracking mutators can run).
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
    free(ids);
}

// Called under g_mem.range_lock exclusive (no concurrent tracking mutators can run).
void tracking_committed(const RangeSlot* s, u64 lo, u64 hi) {
    if (!tracking_active() || !s->watch_counts || !takeable(s))
        return;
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
}

void tracking_mapping_changed(const u8* base, u64 size) {
    ReportList dropped_local;
    if (g_track.live) {
        VaRunList runs;
        StripeTrack stripe_track;
        stripe_track.count = 0;
        stripe_track.kind = 0;
        AcquireSRWLockShared(&g_mem.range_lock);
        end_all_watches_reporting_in((u64)base, (u64)base + size, false, &dropped_local, &runs,
                                     &stripe_track);
        sync_va_runs(runs, stripe_track);
        ReleaseSRWLockShared(&g_mem.range_lock);
    }
    report_dropped(); // those of a range just released
    for (u32 i = 0; i < dropped_local.count; i++)
        notify_write(dropped_local.items[i].base, dropped_local.items[i].size, MEM_WATCH_DROPPED,
                     dropped_local.items[i].client);
}

// Called under g_mem.range_lock exclusive.
void tracking_range_released(RangeSlot* s) {
    ReportList dropped_local;
    if (g_track.live) {
        VaRunList runs;
        StripeTrack stripe_track;
        stripe_track.count = 0;
        stripe_track.kind = 0;
        u64 base = (u64)s->info.base, end = base + s->info.size;
        end_all_watches_reporting_in(base, end, true, &dropped_local, &runs, &stripe_track);
        // Memory of other ranges keyed by address here (none should be): gone with the range.
        if (!(s->info.flags & MEM_RANGE_PLACEHOLDER)) {
            for (u32 si = 0; si < TRACK_SHARDS; si++) {
                TrackShard& sh = g_shards[si];
                if (!sh.live_count)
                    continue;
                u32 run_base = runs.count;
                AcquireSRWLockExclusive(&sh.lock);
                for (u32 id = 0; id < sh.watch_slots; id++) {
                    const SingleWatch& w = sh.watches[id];
                    if (!w.size)
                        continue;
                    if (!(w.span_start & CANON_FRAME) && w.span_start < end && w.span_end > base)
                        end_single_watch(sh, id, nullptr, &runs);
                }
                mark_runs_in_flight_range(runs, run_base, &stripe_track, IN_FLIGHT_RELAX);
                publish_shard_empty(sh);
                ReleaseSRWLockExclusive(&sh.lock);
            }
            if (g_multi.live_count) {
                AcquireSRWLockExclusive(&g_multi.lock);
                for (u32 id = 0; id < g_multi.watch_slots; id++) {
                    const Watch& w = g_multi.watches[id];
                    if (!w.size)
                        continue;
                    bool inside = false;
                    const Span* sp = watch_spans(w);
                    for (u32 k = 0; k < w.span_count && !inside; k++)
                        inside = !(sp[k].start & CANON_FRAME) && sp[k].start < end && sp[k].end > base;
                    if (inside)
                        end_multi_watch(id, nullptr, &runs, &stripe_track);
                }
                publish_multi_empty();
                ReleaseSRWLockExclusive(&g_multi.lock);
            }
        }
        sync_va_runs(runs, stripe_track);
    }
    if (dropped_local.count)
        append_dropped(dropped_local);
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

bool tracking_access_fault(u64 addr, u32* range_flags) {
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
        TrackShard& sh = g_shards[granule_shard(key >> GRANULE_SHIFT)];
        AcquireSRWLockShared(&sh.lock);
        const u16* c = page_count_in_range(s, key);
        taken = c && (*c & TAKEN);
        ReleaseSRWLockShared(&sh.lock);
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

static void finish_trapped_pages_safe(const u64* pages, const u64* keys, const u64* now, Report* reports,
                                      u32* report_count, VaRunList* restore_runs, StripeTrack* restore_track);

// What trapped pages a store stepped over show now (their canonical addresses). Range lock held, tracking
// lock not held (the phys lock comes before it).
static void step_pages_now(const u64* pages, u64* now) {
    for (u32 k = 0; k < 2; k++) {
        const RangeSlot* s = pages[k] ? find_range_locked((const void*)pages[k]) : nullptr;
        now[k] = s ? canonical(s, pages[k], true) : 0;
    }
}

bool tracking_write_fault(EXCEPTION_POINTERS* ep, u64 addr, bool* was_taken, u32* range_flags) {
    if (was_taken)
        *was_taken = false;
    if (!tracking_active())
        return false;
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
    bool finish_rep_step = false;
    u64 rep_done[2] = {0, 0};
    u64 rep_done_keys[2] = {0, 0};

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
        TrackShard& sh = g_shards[granule_shard(key >> GRANULE_SHIFT)];
        const u16* peek_ptr = page_count_in_range(s, key);
        u16 peek_val = peek_ptr ? *(const volatile u16*)peek_ptr : 0;
        if (peek_val == 0) {
            // Shared-lock race check on this page's shard alone: acquiring sh.lock shared guarantees
            // any prior watch-ending thread on this shard has already called mark_runs_in_flight_range().
            AcquireSRWLockShared(&sh.lock);
            const u16* count_ptr = page_count_in_range(s, key);
            u16 count_val = count_ptr ? *count_ptr : 0;
            if (count_val == 0) {
                race_count_ptr = count_ptr;
                race_stripe_idx = protect_stripe_index(page >> PROTECT_STRIPE_SHIFT);
                race_relax_busy = g_protect_locks[race_stripe_idx].in_flight_relax != 0;
                race_tighten_busy = g_protect_locks[race_stripe_idx].in_flight_tighten != 0;
                need_race_check = true;
            }
            ReleaseSRWLockShared(&sh.lock);
        }
        bool need_multi = false;
        if (!need_race_check && (peek_val & MULTI_MASK) == 0) {
            // 97%+ fast path: only this page's shard lock is acquired; never touches g_multi.lock.
            AcquireSRWLockExclusive(&sh.lock);
            const u16* count_ptr = page_count_in_range(s, key);
            u16 count_val = count_ptr ? *count_ptr : 0;
            if (g_track.taken && (count_val & TAKEN)) {
                is_taken = true;
            } else if ((count_val & MULTI_MASK) != 0) {
                need_multi = true;
            } else if (count_val & SINGLE_MASK) {
                (void)end_single_watches_at(sh, key, count_ptr, &reports, &runs);
                trapped = (*count_ptr & COUNT_MASK) != 0;
                handled = true;
                mark_runs_in_flight_range(runs, 0, &stripe_track, IN_FLIGHT_RELAX);
                publish_shard_empty(sh);
            } else {
                race_count_ptr = count_ptr;
                race_stripe_idx = protect_stripe_index(page >> PROTECT_STRIPE_SHIFT);
                race_relax_busy = g_protect_locks[race_stripe_idx].in_flight_relax != 0;
                race_tighten_busy = g_protect_locks[race_stripe_idx].in_flight_tighten != 0;
                need_race_check = true;
            }
            ReleaseSRWLockExclusive(&sh.lock);
        } else if (!need_race_check) {
            need_multi = true;
        }
        if (need_multi) {
            // Slow path (<3%): page has (or raced with) a multi-granule watch in g_multi.
            AcquireSRWLockExclusive(&g_multi.lock);
            u32 ended = 0;
            u16 count_val = 0;
            const u16* count_ptr = nullptr;
            {
                u32 run_base = runs.count;
                AcquireSRWLockExclusive(&sh.lock);
                count_ptr = page_count_in_range(s, key);
                count_val = count_ptr ? *count_ptr : 0;
                if (g_track.taken && (count_val & TAKEN)) {
                    is_taken = true;
                } else if (count_val & SINGLE_MASK) {
                    ended += end_single_watches_at(sh, key, count_ptr, &reports, &runs);
                    mark_runs_in_flight_range(runs, run_base, &stripe_track, IN_FLIGHT_RELAX);
                    publish_shard_empty(sh);
                    count_val = *count_ptr;
                }
                ReleaseSRWLockExclusive(&sh.lock);
            }
            if (!is_taken) {
                if (count_val & MULTI_MASK)
                    ended += end_multi_watches_at(key, count_ptr, &reports, &runs, &stripe_track);
                AcquireSRWLockShared(&sh.lock);
                count_ptr = page_count_in_range(s, key);
                count_val = count_ptr ? *count_ptr : 0;
                if (g_track.taken && (count_val & TAKEN)) {
                    is_taken = true;
                } else if (count_val & COUNT_MASK) {
                    trapped = true;
                    handled = true;
                } else if (ended) {
                    handled = true;
                } else {
                    race_count_ptr = count_ptr;
                    race_stripe_idx = protect_stripe_index(page >> PROTECT_STRIPE_SHIFT);
                    race_relax_busy = g_protect_locks[race_stripe_idx].in_flight_relax != 0;
                    race_tighten_busy = g_protect_locks[race_stripe_idx].in_flight_tighten != 0;
                    need_race_check = true;
                }
                ReleaseSRWLockShared(&sh.lock);
            }
            publish_multi_empty();
            ReleaseSRWLockExclusive(&g_multi.lock);
        }

        if (trapped && handled) {
            known_step = first_step == page || stepped[1] == page;
            if (!known_step && first_step && stepped[1]) {
                if (ep->ContextRecord->Rip == g_step_ip.get()) {
                    // A repeated string store (memcpy's rep movsb) moving on: it is done with the
                    // pages before, which are protected again now.
                    rep_done[0] = first_step;
                    rep_done[1] = stepped[1];
                    rep_done_keys[0] = g_step_key[0].get();
                    rep_done_keys[1] = g_step_key[1].get();
                    for (u32 k = 0; k < 2; k++) {
                        g_step_page[k].set(0);
                        g_step_key[k].set(0);
                    }
                    InterlockedAdd(&g_step_active, -2);
                    finish_rep_step = true;
                    first_step = 0;
                } else {
                    LOG_E("memory", "a store at %p reaches a third trapped page",
                          (void*)ep->ContextRecord->Rip);
                    handled = false;
                }
            }
        }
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
        sync_va_runs(runs, stripe_track);

    if (finish_rep_step) {
        VaRunList restore_runs;
        StripeTrack restore_track;
        restore_track.count = 0;
        restore_track.kind = 0;
        finish_trapped_pages_safe(rep_done, rep_done_keys, stepped_now, stores, &store_count, &restore_runs,
                                  &restore_track);
        if (restore_runs.count)
            sync_va_runs(restore_runs, restore_track);
    }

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
                // If a relaxing thread incremented in_flight_relax under sh.lock but had not yet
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
    TrackShard& sh = g_shards[granule_shard(key >> GRANULE_SHIFT)];
    AcquireSRWLockShared(&sh.lock);
    const u16* c = page_count_in_range(s, key);
    bool claims = c && ((*c & TAKEN) || (write && (*c & COUNT_MASK)));
    ReleaseSRWLockShared(&sh.lock);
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
    u32 n = 0;
    if (key) {
        TrackShard& sh = g_shards[granule_shard(key >> GRANULE_SHIFT)];
        AcquireSRWLockShared(&sh.lock);
        const u16* count = page_count_in_range(s, key);
        n = count ? *count : 0;
        ReleaseSRWLockShared(&sh.lock);
    }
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
// over them for the store listener. Range lock held, no tracking locks held.
static void finish_trapped_pages_safe(const u64* pages, const u64* keys, const u64* now, Report* reports,
                                      u32* report_count, VaRunList* restore_runs,
                                      StripeTrack* restore_track) {
    bool check_multi = *(const volatile u32*)&g_multi.trap_count != 0;
    if (check_multi)
        AcquireSRWLockShared(&g_multi.lock);
    for (u32 k = 0; k < 2 && pages[k]; k++) {
        const RangeSlot* s = find_range_locked((const void*)pages[k]);
        if (!s || now[k] != keys[k])
            continue;
        u64 granule = keys[k] >> GRANULE_SHIFT;
        TrackShard& sh = g_shards[granule_shard(granule)];
        u32 run_base = restore_runs->count;
        bool prot = false;
        AcquireSRWLockShared(&sh.lock);
        const u16* c = page_count_in_range(s, keys[k]);
        prot = c && (*c & COUNT_MASK);
        if (prot) {
            restore_runs->push({pages[k], pages[k] + HOST_PAGE, keys[k], s, false});
            for (u32 id = sh.granule_buckets[shard_granule_hash(sh, granule)];
                 id != NO_NODE && *report_count < MAX_REPORTS; id = sh.watches[id].next_granule) {
                const SingleWatch& w = sh.watches[id];
                if (w.trap && w.span_start <= keys[k] && keys[k] < w.span_end)
                    reports[(*report_count)++] = {w.base, w.size, w.client};
            }
            mark_runs_in_flight_range(*restore_runs, run_base, restore_track, IN_FLIGHT_TIGHTEN);
        }
        ReleaseSRWLockShared(&sh.lock);
        if (prot && check_multi) {
            for (u32 n = g_multi.buckets[granule_hash(granule)]; n != NO_NODE; n = g_multi.nodes[n].next) {
                const GranuleNode& node = g_multi.nodes[n];
                const Watch& w = g_multi.watches[node.watch];
                if (node.granule != granule || !w.trap || *report_count == MAX_REPORTS)
                    continue;
                if (watch_covers(w, keys[k])) // spans are host page aligned
                    reports[(*report_count)++] = {w.base, w.size, w.client};
            }
        }
    }
    if (check_multi)
        ReleaseSRWLockShared(&g_multi.lock);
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
    stripe_track.count = 0;
    stripe_track.kind = 0;
    AcquireSRWLockShared(&g_mem.range_lock);
    u64 now[2];
    step_pages_now(pages, now);
    finish_trapped_pages_safe(pages, keys, now, reports, &report_count, &restore_runs, &stripe_track);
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
    u64 all_lo, all_hi;
    u64 all_frame_lo, all_frame_hi;
    SRWLOCK lock;
} g_device = {nullptr, 0, 0, 0, 0, UINT64_MAX, 0, UINT64_MAX, 0, SRWLOCK_INIT};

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
        const MemSpan& sp = spans[i];
        if (!sp.size)
            continue;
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

bool mem_device_writes_pending(u64 base, u64 size) {
    if (!size || *(volatile u32*)&g_device.addr_groups == 0)
        return false;
    u64 end = base + size;
    if (end < base)
        end = UINT64_MAX;
    bool pending = false;
    AcquireSRWLockShared(&g_device.lock);
    if (g_device.all_lo < end && g_device.all_hi > base) {
        for (u32 i = 0; i < g_device.count && !pending; i++) {
            const DeviceWrites& g = g_device.groups[i];
            if (!g.addr_count || g.lo >= end || g.hi <= base)
                continue;
            pending = span_overlaps(g.addr_iv, g.addr_count, base, end);
        }
    }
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
