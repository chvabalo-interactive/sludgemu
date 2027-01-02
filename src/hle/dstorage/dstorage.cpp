// xcrdapi.dll: console DirectStorage, backed by desktop DirectStorage.
//
// The console API is the ancestor of the desktop one: queues of requests, status array writes,
// fence signals and event sets, with priorities and tag-based cancellation. Each console object
// wraps its desktop counterpart and requests are translated as they are enqueued.
//
// The console's hardware decoders (zlib, BCPack) and destination swizzling have no desktop
// equivalent. Requests that need them are enqueued with a custom compression format encoding the
// operations, and DirectStorage hands them to our decoder threads through its custom
// decompression queue. Their failures therefore surface through DirectStorage's own status
// arrays and error records, in order, like any other failure.

#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <dstorage.h>
#include <dstorageerr.h>
#include <libdeflate.h>

#include "common/log.h"
#include "common/profile.h"
#include "gpu/pix_events.h"
#include "core/memory.h"
#include "core/vfs.h"
#include "core/workload_budget.h"
#include "gpu/gpu.h"
#include "gpu/overlay_telemetry.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/dstorage/bcpack.h"
#include "hle/dstorage/swizzle.h"
#include "hle/hle.h"

// --- console ABI ---------------------------------------------------------------------------------

#define CONSOLE_PAGE_SIZE 0x10000ull // physical page arrays list 64 KiB pages

// Request option bits.
#define OPT_ZLIB              (1ull << 0)
#define OPT_BCPACK_SHIFT      1
#define OPT_BCPACK_MASK       0xFull
#define OPT_SWIZZLE_SHIFT     5
#define OPT_SWIZZLE_MASK      0xFFFFull
#define OPT_DESTINATION_PAGES (1ull << 21)
#define OPT_SOURCE_MEMORY     (1ull << 22)
#define OPT_SOURCE_PAGES      (1ull << 23)

class ConsoleFile;
class ConsoleStatusArray;

struct ConsoleQueueDesc {
    u64 source_type;
    u16 capacity;
    s8 priority;
    const char* name;
};

#define QUEUE_OPTION_NO_AUTO_SUBMIT 1ull

struct ConsoleQueueDesc1 {
    ConsoleQueueDesc base;
    u64 options; // QUEUE_OPTION_*
};

struct ConsoleQueueInfo {
    ConsoleQueueDesc desc;
    u16 empty_slot_count;
    u16 requests_until_auto_submit;
};

struct ConsoleQueueInfo1 {
    ConsoleQueueDesc1 desc;
    u16 empty_slot_count;
    u16 requests_until_auto_submit;
};

struct ConsoleRequest {
    u64 options;
    union {
        void* destination;
        struct {
            const ULONG_PTR* destination_pages;
            u16 destination_page_offset;
        };
    };
    u32 destination_size;
    union {
        struct {
            ConsoleFile* file;
            u64 file_offset;
        };
        const void* source;
        struct {
            const ULONG_PTR* source_pages;
            u16 source_page_offset;
        };
    };
    u32 source_size;
    u32 intermediate_size; // BCPack data size when both zlib and BCPack are requested
    u64 cancellation_tag;
    const char* name;
};
static_assert(sizeof(ConsoleRequest) == 72, "console request layout");

struct ConsoleErrorRequest {
    u64 options;
    void* destination;
    u32 destination_size;
    wchar_t filename[MAX_PATH];
    u64 file_offset;
    const void* source;
    u32 source_size;
    u64 cancellation_tag;
    char name[64];
};

struct ConsoleErrorRecord {
    u32 failure_count;
    struct {
        HRESULT hr;
        s32 command_type;
        union {
            ConsoleErrorRequest request;
            struct {
                ConsoleStatusArray* status_array;
                u32 index;
            } status;
            struct {
                ID3D12Fence* fence;
                u64 value;
            } signal;
            struct {
                HANDLE handle;
            } event;
        };
    } first_failure;
};
static_assert(sizeof(ConsoleErrorRecord) == 656, "console error record layout");

struct ConsolePriorityStats {
    u32 current_queues;
    u32 max_queues;
    u32 total_queues;
    u32 total_statuses;
    u32 total_signals;
    u32 pending_requests;
    u32 total_requests;
    u64 total_source_bytes;
    u64 total_destination_bytes;
};

struct ConsoleStats {
    ConsolePriorityStats priorities[4]; // low to realtime
    u8 current_disks;
    u8 max_disks;
    u32 total_disks;
    u32 pending_storage_requests;
    u32 total_storage_requests;
    u32 storage_retries;
    u32 storage_errors;
    u32 pending_decompressions;
    u32 total_decompressions;
    u32 decompression_errors;
    u32 staging_stalls;
    u32 current_files;
    u32 max_files;
    u32 total_files;
    u32 current_memory;
    u32 max_memory;
    u32 errors;
};
static_assert(sizeof(ConsoleStats) == 256, "console statistics layout");

static const GUID IID_ConsoleFile = {
    0x43704f9f, 0x27c6, 0x4a9f, {0x88, 0x15, 0xd1, 0x65, 0x27, 0x89, 0x4d, 0xf4}};
static const GUID IID_ConsoleFactory = {
    0xfb3b54ac, 0xbf82, 0x463a, {0xb7, 0x77, 0x73, 0x19, 0x58, 0x37, 0x86, 0x4d}};
static const GUID IID_ConsoleFactory1 = {
    0xc74c2a5b, 0x1e43, 0x46a5, {0xa2, 0x24, 0x91, 0x16, 0x35, 0x8e, 0x11, 0x18}};
static const GUID IID_ConsoleFactory2 = {
    0x62959d11, 0xd45f, 0x4884, {0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae}};
static const GUID IID_ConsoleStatusArray = {
    0xcd66d752, 0x2786, 0x44f7, {0x90, 0x70, 0xe2, 0xa6, 0xfd, 0xad, 0x3f, 0x1b}};
static const GUID IID_ConsoleQueue = {
    0xa3f6649a, 0x8c2c, 0x4b3a, {0x8b, 0x6e, 0x10, 0x18, 0x6a, 0x04, 0xb9, 0xbc}};
static const GUID IID_ConsoleQueue1 = {
    0x3c02cb0c, 0xc050, 0x4195, {0x99, 0xa1, 0xa1, 0xce, 0x94, 0xba, 0x33, 0xc5}};
static const GUID IID_ConsoleQueue2 = {
    0x3af5c948, 0x6297, 0x426c, {0xbf, 0xfc, 0x8f, 0x18, 0x95, 0x9f, 0xb8, 0x7b}};

// --- custom formats ------------------------------------------------------------------------------

// Custom compression format byte: DSTORAGE_CUSTOM_COMPRESSION_0 | operations.
#define FORMAT_ZLIB          0x01
#define FORMAT_BCPACK_SHIFT  1 // BCPack mode (the BCn format, 1-7) in bits 1-3
#define FORMAT_BCPACK_MASK   0x0E
#define FORMAT_SWIZZLE_SHIFT 4 // console swizzle mode (1-4) in bits 4-6
#define FORMAT_SWIZZLE_MASK  0x70
#define FORMAT_UNSUPPORTED   0xFF // the request can't be expressed; it fails with E_NOTIMPL
#define FORMAT_COPY          ((u8)DSTORAGE_CUSTOM_COMPRESSION_0) // no operation: our decoder copies

// The most a desktop request reads or writes: the size of the desktop staging buffer. The console takes
// requests of up to 1 GiB whatever its staging buffer's size, so larger ones are sent in parts (see
// send_large).
#define DESKTOP_MAX_REQUEST ((u32)DSTORAGE_STAGING_BUFFER_SIZE_32MB)

static u8 custom_format(u64 options) {
    u8 format = 0;
    if (options & OPT_ZLIB)
        format |= FORMAT_ZLIB;
    u64 bcpack = (options >> OPT_BCPACK_SHIFT) & OPT_BCPACK_MASK;
    u64 swizzle = (options >> OPT_SWIZZLE_SHIFT) & OPT_SWIZZLE_MASK;
    if (bcpack > 7 || swizzle > 4)
        return FORMAT_UNSUPPORTED;
    format |= (u8)(bcpack << FORMAT_BCPACK_SHIFT);
    format |= (u8)(swizzle << FORMAT_SWIZZLE_SHIFT);
    return format ? (u8)(DSTORAGE_CUSTOM_COMPRESSION_0 | format) : (u8)DSTORAGE_COMPRESSION_FORMAT_NONE;
}

// The console options a desktop request's format stands for.
static u64 console_options(u8 format) {
    if (format < DSTORAGE_CUSTOM_COMPRESSION_0 || format == FORMAT_UNSUPPORTED)
        return 0;
    u64 bcpack = (format & FORMAT_BCPACK_MASK) >> FORMAT_BCPACK_SHIFT;
    u64 swizzle = (format & FORMAT_SWIZZLE_MASK) >> FORMAT_SWIZZLE_SHIFT;
    return ((format & FORMAT_ZLIB) ? OPT_ZLIB : 0) | bcpack << OPT_BCPACK_SHIFT |
           swizzle << OPT_SWIZZLE_SHIFT;
}

// --- request statistics --------------------------------------------------------------------------
// The title's request mix decides where decoding effort has to go; logged until it's known.

#define DETAILED_REQUEST_LOGS 32

struct alignas(64) AlignedCounter {
    volatile long value;
};
struct alignas(64) AlignedCounter64 {
    volatile s64 value;
};

static AlignedCounter g_request_count = {0};
static AlignedCounter g_zlib_count = {0};
static AlignedCounter g_bcpack_count = {0};
static AlignedCounter g_swizzle_count = {0};
static AlignedCounter g_page_count = {0};
static AlignedCounter g_scattered_count = {0}; // page requests through a staging buffer (see Scatter)
static AlignedCounter64 g_request_bytes = {0};

void dstorage_overlay_stats(OverlayStreamStats* out) {
    out->requests = (u64)g_request_count.value;
    out->bytes = (u64)g_request_bytes.value;
    out->zlib = (u64)g_zlib_count.value;
    out->bcpack = (u64)g_bcpack_count.value;
    out->swizzle = (u64)g_swizzle_count.value;
    out->pages = (u64)g_page_count.value;
    out->scattered = (u64)g_scattered_count.value;
}

// What titles get from GetStats. Work in progress, and what only the console's storage stack has (virtual
// disks, device requests, its memory), stay 0.
static ConsoleStats g_stats = {};
static SRWLOCK g_stats_lock = SRWLOCK_INIT;

static void count_open(u32* current, u32* max, u32* total) {
    AcquireSRWLockExclusive(&g_stats_lock);
    ++*total;
    if (++*current > *max)
        *max = *current;
    ReleaseSRWLockExclusive(&g_stats_lock);
}

static void count_close(u32* current) {
    AcquireSRWLockExclusive(&g_stats_lock);
    --*current;
    ReleaseSRWLockExclusive(&g_stats_lock);
}

static void count_request(const ConsoleRequest& r) {
    long n = InterlockedIncrement(&g_request_count.value);
    InterlockedAdd64(&g_request_bytes.value, r.destination_size);
    if (r.options & OPT_ZLIB)
        InterlockedIncrement(&g_zlib_count.value);
    if ((r.options >> OPT_BCPACK_SHIFT) & OPT_BCPACK_MASK)
        InterlockedIncrement(&g_bcpack_count.value);
    if ((r.options >> OPT_SWIZZLE_SHIFT) & OPT_SWIZZLE_MASK)
        InterlockedIncrement(&g_swizzle_count.value);
    if (r.options & (OPT_DESTINATION_PAGES | OPT_SOURCE_PAGES))
        InterlockedIncrement(&g_page_count.value);

    if (n <= DETAILED_REQUEST_LOGS) {
        LOG_I(
            "dstorage",
            "request #%ld: options=0x%llx source=%u bytes%s at 0x%llx, dest=%u bytes at %p, intermediate=%u "
            "name=%s",
            n, r.options, r.source_size, (r.options & OPT_SOURCE_MEMORY) ? " (memory)" : "",
            (r.options & OPT_SOURCE_MEMORY) ? (u64)r.source : r.file_offset, r.destination_size,
            r.destination, r.intermediate_size, r.name ? r.name : "");
    }
    if ((n & 4095) == 0) {
        LOG_I(
            "dstorage",
            "%ld requests (%lld MiB): zlib %ld, bcpack %ld, swizzle %ld, physical pages %ld (%ld scattered)",
            n, g_request_bytes.value >> 20, g_zlib_count.value, g_bcpack_count.value, g_swizzle_count.value,
            g_page_count.value, g_scattered_count.value);
    }
}

// --- physical pages ------------------------------------------------------------------------------

// Pointer to a byte range described by an array of 64 KiB pages (by page number), if those pages
// follow each other in the linear view of physical memory.
static u8* contiguous_pages(const ULONG_PTR* pages, u16 offset, u32 size) {
    u64 count = (offset + (u64)size + CONSOLE_PAGE_SIZE - 1) / CONSOLE_PAGE_SIZE;
    u8* base = mem_physical_ptr(pages[0]);
    for (u64 i = 1; base && i < count; i++) {
        if (mem_physical_ptr(pages[i]) != base + i * CONSOLE_PAGE_SIZE)
            return nullptr;
    }
    return base ? base + offset : nullptr;
}

// Requests whose page frames don't follow each other in our view of physical memory. Scattered
// destinations: the desktop request writes a staging buffer of ours, through our decoder (a plain
// copy for uncompressed data), which spreads it over the pages before the request completes.
// Scattered sources are gathered into a buffer of ours when the queue is processed, which is when
// the console reads them.
// Requests too large for a desktop one that need our decoder are here too: desktop requests fetch the
// source in parts, and the decoder thread that gets the last part decodes the whole.
struct Scatter {
    const u8* key; // the desktop destination (of the first part): what the decoder finds the request by
    u64 key_size;  // reaches all parts' destinations
    u8* staging;   // what the decoder writes (owned if there are pages)
    const ULONG_PTR* pages; // the title's page array: valid until the request completes
    u16 page_offset;
    u32 size;
    u8* gathered; // the source's pages, or nullptr (owned)
    u32 parts;    // not at the decoder yet
    // Large requests only: their whole source, and how to decode it.
    u8* fetched; // where the parts go (owned)
    const void* source;
    u32 source_size;
    u8 format;
    // Completes with the request. One still here then never reached the decoder: canceled, or not read.
    ID3D12Fence* fence; // owned
    u64 fence_value;
};

// The buffers scattered requests need. Titles streaming make hundreds of these requests a second, and
// taking memory from Windows for each costs a page fault per page and, when it goes back, a flush of every
// core's address translations. So buffers up to a slot's size come from a block that stays, lowest slot
// first, so few of its pages are ever touched.
// Tiered lock-free staging pools (lazy-committed on first use per tier):
// Tier 0: 64 x 256 KiB (16 MiB), Tier 1: 16 x 1 MiB (16 MiB), Tier 2: 4 x 4 MiB (16 MiB).
// Avoids VirtualAlloc/VirtualFree page faults and TLB shootdowns across typical texture sizes.
struct StagingTier {
    u64 slot_size;
    u32 slots;
    u8* volatile block;
    volatile LONG64 used; // bit per slot (slots <= 64)
};

static StagingTier g_staging_tiers[3] = {
    {KiB(256), 64u, nullptr, 0},
    {MiB(1), 16u, nullptr, 0},
    {MiB(4), 4u, nullptr, 0},
};

static u8* staging_alloc(u64 size) {
    for (u32 t = 0; t < ARRAY_COUNT(g_staging_tiers); t++) {
        StagingTier& tier = g_staging_tiers[t];
        if (size > tier.slot_size)
            continue;
        u8* block = tier.block;
        if (!block) {
            block = (u8*)VirtualAlloc(nullptr, tier.slot_size * tier.slots, MEM_RESERVE | MEM_COMMIT,
                                      PAGE_READWRITE);
            if (block) {
                u8* first =
                    (u8*)InterlockedCompareExchangePointer((void* volatile*)&tier.block, block, nullptr);
                if (first) {
                    VirtualFree(block, 0, MEM_RELEASE);
                    block = first;
                }
            }
        }
        if (block) {
            const u64 full = tier.slots == 64u ? ~0ull : ((1ull << tier.slots) - 1ull);
            u64 used = (u64)tier.used;
            unsigned long slot;
            while (_BitScanForward64(&slot, (~used) & full)) {
                u64 seen = (u64)InterlockedCompareExchange64(&tier.used, (LONG64)(used | (1ull << slot)),
                                                             (LONG64)used);
                if (seen == used)
                    return block + slot * tier.slot_size;
                used = seen;
            }
        }
    }
    return (u8*)VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}

static void staging_free(u8* buffer) {
    if (!buffer)
        return;
    for (u32 t = 0; t < ARRAY_COUNT(g_staging_tiers); t++) {
        StagingTier& tier = g_staging_tiers[t];
        u8* block = tier.block;
        if (!block)
            continue;
        u64 offset = (u64)buffer - (u64)block;
        if (offset < tier.slot_size * tier.slots) {
            InterlockedAnd64(&tier.used, ~(LONG64)(1ull << (offset / tier.slot_size)));
            return;
        }
    }
    VirtualFree(buffer, 0, MEM_RELEASE);
}

static void scatter_free(const Scatter& s) {
    if (s.pages)
        staging_free(s.staging);
    if (s.gathered)
        staging_free(s.gathered);
    if (s.fetched)
        staging_free(s.fetched);
    if (s.fence)
        s.fence->Release();
}

static bool device_fence_is_done(void* ctx, u64 token) {
    u64 completed = ((ID3D12Fence*)ctx)->GetCompletedValue();
    return completed != UINT64_MAX && completed >= token;
}

// Hash-indexed table for single-part scatter requests (key_size == 1) plus a small fallback vector
// for multi-part large requests (key_size > 1). Avoids O(N) scan and per-insert fence polling.
#define SCATTER_TOMBSTONE ((const u8*)(uintptr_t)1)

static struct {
    // Single-part open-addressing table (key == nullptr: empty, SCATTER_TOMBSTONE: deleted)
    Scatter* slots;
    u32 cap;
    u32 count;
    u32 used;
    // Multi-part large-request vector
    Scatter* multi;
    u32 multi_count;
    u32 multi_cap;
    u32 inserts_since_gc;
    volatile LONG active_total;
    SRWLOCK lock;
} g_scatter = {nullptr, 0, 0, 0, nullptr, 0, 0, 0, 0, SRWLOCK_INIT};

static inline u32 scatter_hash(const void* key) {
    u64 x = (u64)(uintptr_t)key;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    return (u32)(x ^ (x >> 33));
}

// Copies between a buffer and [offset, offset + size) of the pages; false if a page isn't a frame.
static bool copy_pages(const ULONG_PTR* pages, u16 offset, u32 size, u8* buffer, bool to_pages) {
    u64 at = offset, done = 0;
    while (done < size) {
        u64 page = at / CONSOLE_PAGE_SIZE, in_page = at % CONSOLE_PAGE_SIZE;
        u64 n = CONSOLE_PAGE_SIZE - in_page;
        if (n > size - done)
            n = size - done;
        u8* frame = mem_physical_ptr(pages[page]);
        if (!frame)
            return false;
        if (to_pages)
            memcpy(frame + in_page, buffer + done, n);
        else
            memcpy(buffer + done, frame + in_page, n);
        at += n;
        done += n;
    }
    return true;
}

static void scatter_gc_locked() {
    for (u32 i = 0; i < g_scatter.cap; i++) {
        Scatter& old = g_scatter.slots[i];
        if (old.key && old.key != SCATTER_TOMBSTONE && old.fence &&
            device_fence_is_done(old.fence, old.fence_value)) {
            scatter_free(old);
            old.key = SCATTER_TOMBSTONE;
            g_scatter.count--;
            InterlockedDecrement(&g_scatter.active_total);
        }
    }
    for (u32 i = 0; i < g_scatter.multi_count;) {
        const Scatter& old = g_scatter.multi[i];
        if (old.fence && device_fence_is_done(old.fence, old.fence_value)) {
            scatter_free(old);
            g_scatter.multi[i] = g_scatter.multi[--g_scatter.multi_count];
            InterlockedDecrement(&g_scatter.active_total);
        } else {
            i++;
        }
    }
}

static void scatter_rehash_locked(u32 new_cap) {
    Scatter* grown = (Scatter*)calloc(new_cap, sizeof(Scatter));
    if (!grown)
        FATAL("out of memory for scattered requests");
    u32 mask = new_cap - 1;
    for (u32 i = 0; i < g_scatter.cap; i++) {
        const Scatter& e = g_scatter.slots[i];
        if (!e.key || e.key == SCATTER_TOMBSTONE)
            continue;
        u32 h = scatter_hash(e.key) & mask;
        while (grown[h].key)
            h = (h + 1) & mask;
        grown[h] = e;
    }
    free(g_scatter.slots);
    g_scatter.slots = grown;
    g_scatter.cap = new_cap;
    g_scatter.used = g_scatter.count;
}

static void scatter_add(const Scatter& s) {
    if (s.fence)
        s.fence->AddRef();
    InterlockedIncrement(&g_scattered_count.value);
    AcquireSRWLockExclusive(&g_scatter.lock);
    // Amortized cleanup: poll fences periodically instead of on every insert.
    if (++g_scatter.inserts_since_gc >= 32 || g_scatter.count >= 256 || g_scatter.multi_count >= 8) {
        g_scatter.inserts_since_gc = 0;
        scatter_gc_locked();
    }
    if (s.key_size == 1) {
        if (!g_scatter.cap || (g_scatter.used + 1) * 2 > g_scatter.cap) {
            u32 target = g_scatter.cap ? g_scatter.cap : 128u;
            if ((g_scatter.count + 1) * 2 > target)
                target *= 2u;
            scatter_rehash_locked(target);
        }
        u32 mask = g_scatter.cap - 1;
        u32 h = scatter_hash(s.key) & mask;
        while (g_scatter.slots[h].key && g_scatter.slots[h].key != SCATTER_TOMBSTONE)
            h = (h + 1) & mask;
        if (!g_scatter.slots[h].key)
            g_scatter.used++;
        g_scatter.slots[h] = s;
        g_scatter.count++;
    } else {
        if (g_scatter.multi_count == g_scatter.multi_cap) {
            u32 capacity = g_scatter.multi_cap ? g_scatter.multi_cap * 2 : 16;
            Scatter* grown = (Scatter*)realloc(g_scatter.multi, capacity * sizeof(Scatter));
            if (!grown)
                FATAL("out of memory for scattered requests");
            g_scatter.multi = grown;
            g_scatter.multi_cap = capacity;
        }
        g_scatter.multi[g_scatter.multi_count++] = s;
    }
    InterlockedIncrement(&g_scatter.active_total);
    ReleaseSRWLockExclusive(&g_scatter.lock);
}

// The scattered request that the desktop one writing `key` is (a part of), removed from the table;
// false if there is none, or other parts are still to come.
static bool scatter_take(const void* key, Scatter* out) {
    if (!g_scatter.active_total)
        return false;
    bool found = false;
    AcquireSRWLockExclusive(&g_scatter.lock);
    if (g_scatter.count && g_scatter.cap) {
        u32 mask = g_scatter.cap - 1;
        u32 h = scatter_hash(key) & mask;
        while (g_scatter.slots[h].key) {
            if (g_scatter.slots[h].key == key) {
                if (--g_scatter.slots[h].parts == 0) {
                    *out = g_scatter.slots[h];
                    g_scatter.slots[h].key = SCATTER_TOMBSTONE;
                    g_scatter.count--;
                    InterlockedDecrement(&g_scatter.active_total);
                    found = true;
                }
                ReleaseSRWLockExclusive(&g_scatter.lock);
                return found;
            }
            h = (h + 1) & mask;
        }
    }
    for (u32 i = 0; i < g_scatter.multi_count; i++) {
        if ((u64)key - (u64)g_scatter.multi[i].key >= g_scatter.multi[i].key_size)
            continue;
        if (--g_scatter.multi[i].parts)
            break;
        *out = g_scatter.multi[i];
        g_scatter.multi[i] = g_scatter.multi[--g_scatter.multi_count];
        InterlockedDecrement(&g_scatter.active_total);
        found = true;
        break;
    }
    ReleaseSRWLockExclusive(&g_scatter.lock);
    return found;
}

// --- objects -------------------------------------------------------------------------------------

static bool iid_in(REFIID iid, const GUID* const* list, u32 count) {
    if (iid == IID_IUnknown)
        return true;
    for (u32 i = 0; i < count; i++) {
        if (iid == *list[i])
            return true;
    }
    return false;
}

#define REFCOUNTED_IUNKNOWN(iid_list)                                                                        \
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {                              \
        if (!iid_in(iid, iid_list, ARRAY_COUNT(iid_list))) {                                                 \
            *out = nullptr;                                                                                  \
            return E_NOINTERFACE;                                                                            \
        }                                                                                                    \
        AddRef();                                                                                            \
        *out = this;                                                                                         \
        return S_OK;                                                                                         \
    }                                                                                                        \
    ULONG STDMETHODCALLTYPE AddRef() override {                                                              \
        return (ULONG)InterlockedIncrement(&m_refs);                                                         \
    }                                                                                                        \
    ULONG STDMETHODCALLTYPE Release() override {                                                             \
        long refs = InterlockedDecrement(&m_refs);                                                           \
        if (refs == 0)                                                                                       \
            delete this;                                                                                     \
        return (ULONG)refs;                                                                                  \
    }

static const GUID* const k_file_iids[] = {&IID_ConsoleFile};

class ConsoleFile final : public IUnknown {
  public:
    REFCOUNTED_IUNKNOWN(k_file_iids)

    // Waits for the submitted reads, as on the console; the desktop file fails them.
    virtual void Close() {
        AcquireSRWLockExclusive(&m_lock);
        Read* reads = m_reads;
        u32 count = m_read_count;
        bool was_open = m_open;
        m_reads = nullptr;
        m_read_count = 0;
        m_open = false;
        ReleaseSRWLockExclusive(&m_lock);
        for (u32 i = 0; i < count; i++) {
            reads[i].fence->SetEventOnCompletion(reads[i].value, nullptr);
            reads[i].fence->Release();
        }
        free(reads);
        if (was_open)
            count_close(&g_stats.current_files);
        m_desktop->Close();
    }

    // Desktop DirectStorage doesn't expose its handle. Titles close the one they get, so each is new.
    virtual HANDLE GetHandle() {
        return CreateFileW(m_path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    }

    ConsoleFile(IDStorageFile* desktop, const wchar_t* path) : m_desktop(desktop) {
        wcsncpy(m_path, path, MAX_PATH - 1);
        count_open(&g_stats.current_files, &g_stats.max_files, &g_stats.total_files);
    }
    ~ConsoleFile() {
        Close();
        m_desktop->Release();
    }

    // A queue reads the file until its fence reaches `value`.
    void add_read(ID3D12Fence* fence, u64 value) {
        AcquireSRWLockExclusive(&m_lock);
        u32 i = 0;
        while (i < m_read_count && m_reads[i].fence != fence)
            i++;
        if (i == m_read_count) {
            Read* grown = (Read*)realloc(m_reads, (m_read_count + 1) * sizeof(Read));
            if (!grown)
                FATAL("out of memory for a file's reads");
            m_reads = grown;
            m_reads[m_read_count++].fence = fence;
            fence->AddRef();
        }
        m_reads[i].value = value;
        ReleaseSRWLockExclusive(&m_lock);
    }

    struct Read {
        ID3D12Fence* fence; // owned
        u64 value;
    };

    IDStorageFile* m_desktop;
    wchar_t m_path[MAX_PATH] = {};
    SRWLOCK m_lock = SRWLOCK_INIT;
    Read* m_reads = nullptr; // the last one of each queue
    u32 m_read_count = 0;
    bool m_open = true;
    volatile long m_refs = 1;
};

// What the desktop queue fails canceled requests with. Nothing else ends so: our queues and files wait
// for their requests before they close the desktop ones.
#define HR_CANCELED HRESULT_FROM_WIN32(ERROR_OPERATION_ABORTED)

static const GUID* const k_status_iids[] = {&IID_ConsoleStatusArray};

class ConsoleStatusArray final : public IUnknown {
  public:
    REFCOUNTED_IUNKNOWN(k_status_iids)

    virtual bool IsComplete(UINT32 index) { return m_desktop->IsComplete(index); }
    // Canceled requests aren't failures on the console.
    // shortcut: a failure after a canceled request of the same status entry goes unreported, as desktop
    // entries hold the first only; needs a result per request if a title depends on it.
    virtual HRESULT GetHResult(UINT32 index) {
        HRESULT hr = m_desktop->GetHResult(index);
        return hr == HR_CANCELED ? S_OK : hr;
    }

    explicit ConsoleStatusArray(IDStorageStatusArray* desktop) : m_desktop(desktop) {}
    ~ConsoleStatusArray() { m_desktop->Release(); }

    IDStorageStatusArray* m_desktop;
    volatile long m_refs = 1;
};

// Completion for device writes is tracked with a fence signal queued after the writes, never a
// status entry: a status entry captures the first failure since the previous status entry, so an
// internal one would swallow guest failures into a slot nobody reads. A fence write partitions
// nothing and completes once the requests before it complete, failed or not. Values are issued
// strictly increasingly on this queue's own fence, under the queue lock, so another queue's
// signal can never report this queue's group complete early. Each enrolled group holds one COM
// reference, released by the poller that reports it finished. UINT64_MAX from GetCompletedValue
// is device removal, not completion, and is never counted as a finished write.
static ID3D12Fence* create_device_fence() {
    ID3D12Device13* device = gpu_device();
    ID3D12Fence* fence = nullptr;
    if (!device || FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
        return nullptr;
    return fence;
}

static void device_fence_release(void* ctx, u64) {
    ((ID3D12Fence*)ctx)->Release();
}

static const GUID* const k_queue_iids[] = {&IID_ConsoleQueue, &IID_ConsoleQueue1, &IID_ConsoleQueue2};

// A command waiting for its queue to be processed.
enum PendingType : u8 {
    PENDING_REQUEST,
    PENDING_STATUS,
    PENDING_SIGNAL,
    PENDING_EVENT,
};

struct FenceSignal {
    ConsoleFence* fence; // owned
    u64 value;
    u64 after; // once sent: the value of the queue's own fence that tells when
};

struct PendingCommand {
    PendingType type;
    bool canceled; // requests: canceled before they were processed
    union {
        ConsoleRequest request;
        struct {
            IDStorageStatusArray* array;
            u32 index;
        } status;
        FenceSignal signal;
        HANDLE event;
    };
};

// Commands are held until the queue is processed, as on the console: when the title submits it, or
// when it is half full (unless the title disabled automatic submission; then a full queue stalls the
// enqueuing thread until another one submits). What a request points at is read then: titles fill in
// requests' page arrays between enqueueing and submitting them.
class ConsoleQueue final : public IUnknown {
  public:
    REFCOUNTED_IUNKNOWN(k_queue_iids)

    virtual void EnqueueRequest(const ConsoleRequest* request) {
        PendingCommand c;
        c.type = PENDING_REQUEST;
        c.canceled = false;
        c.request = *request;
        enqueue(c);
    }

    virtual void EnqueueStatus(ConsoleStatusArray* array, UINT32 index) {
        PendingCommand c;
        c.type = PENDING_STATUS;
        c.canceled = false;
        c.status.array = array->m_desktop;
        c.status.index = index;
        enqueue(c);
    }

    virtual void EnqueueSignal(ID3D12Fence* fence, UINT64 value) {
        fence->AddRef();
        PendingCommand c;
        c.type = PENDING_SIGNAL;
        c.canceled = false;
        c.signal = {(ConsoleFence*)fence, value, 0};
        enqueue(c);
    }

    virtual void Submit() {
        AcquireSRWLockExclusive(&m_lock);
        process_locked();
        ReleaseSRWLockExclusive(&m_lock);
    }

    // Requests being processed are canceled by the desktop queue; waiting ones are dropped.
    virtual void CancelRequestsWithTag(UINT64 mask, UINT64 value) {
        AcquireSRWLockExclusive(&m_lock);
        for (u32 i = 0; i < m_pending_count; i++) {
            PendingCommand& c = m_pending[i];
            if (c.type == PENDING_REQUEST && (c.request.cancellation_tag & mask) == value)
                c.canceled = true;
        }
        ReleaseSRWLockExclusive(&m_lock);
        m_desktop->CancelRequestsWithTag(mask, value);
    }

    virtual void Close();
    // Titles close the handle they get.
    virtual HANDLE GetErrorEvent() {
        HANDLE process = GetCurrentProcess(), event = nullptr;
        DuplicateHandle(process, m_error_event, process, &event, 0, FALSE, DUPLICATE_SAME_ACCESS);
        return event;
    }
    virtual void RetrieveErrorRecord(ConsoleErrorRecord* record);

    virtual void Query(ConsoleQueueInfo* info) {
        info->desc = m_desc.base;
        slot_counts(&info->empty_slot_count, &info->requests_until_auto_submit);
    }

    // IDStorageQueueX1
    virtual void EnqueueSetEvent(HANDLE handle) {
        PendingCommand c;
        c.type = PENDING_EVENT;
        c.canceled = false;
        c.event = handle;
        enqueue(c);
    }

    // IDStorageQueueX2
    virtual void Query1(ConsoleQueueInfo1* info) {
        info->desc = m_desc;
        slot_counts(&info->empty_slot_count, &info->requests_until_auto_submit);
    }

    ConsoleQueue(IDStorageQueue1* desktop, const ConsoleQueueDesc1& desc, u16 capacity, ID3D12Fence* fence)
        : m_desktop(desktop), m_desc(desc), m_capacity(capacity), m_fence(fence) {
        m_stats = &g_stats.priorities[(desc.base.priority + 1) & 3];
        count_open(&m_stats->current_queues, &m_stats->max_queues, &m_stats->total_queues);
        m_errors.first_failure.command_type = DSTORAGE_COMMAND_TYPE_NONE;
        m_desktop_error = desktop->GetErrorEvent(); // a new handle
        m_error_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        m_signal_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!m_error_event || !m_signal_event ||
            !RegisterWaitForSingleObject(&m_error_wait, m_desktop_error, on_desktop_error, this, INFINITE,
                                         WT_EXECUTEDEFAULT) ||
            !RegisterWaitForSingleObject(&m_signal_wait, m_signal_event, on_signal_event, this, INFINITE,
                                         WT_EXECUTEDEFAULT))
            FATAL("cannot wait for a queue's events (%lu)", GetLastError());
    }
    ~ConsoleQueue() {
        Close();
        m_desktop->Release();
        CloseHandle(m_desktop_error);
        CloseHandle(m_error_event);
        CloseHandle(m_signal_event);
        free(m_signals);
        if (m_fence)
            m_fence->Release();
        free(m_pending);
        free(m_writes);
        free(m_write_linear);
    }

    void enqueue(const PendingCommand& c);
    void process_locked();
    void drop_pending();
    void send_signal(const FenceSignal& s);
    void deliver_signals();
    static void CALLBACK on_signal_event(void* queue, BOOLEAN) { ((ConsoleQueue*)queue)->deliver_signals(); }
    void collect_errors();
    void add_errors(const DSTORAGE_ERROR_RECORD& d);
    static void CALLBACK on_desktop_error(void* queue, BOOLEAN) { ((ConsoleQueue*)queue)->collect_errors(); }
    void send(const ConsoleRequest* r);
    void send_large(DSTORAGE_REQUEST d, Scatter s);
    void add_write(u64 base, u64 size, bool frames = false, bool via_linear = false);
    void finish_writes();
    bool auto_submit() const { return !(m_desc.options & QUEUE_OPTION_NO_AUTO_SUBMIT); }

    void slot_counts(u16* empty, u16* until_auto_submit) {
        DSTORAGE_QUEUE_INFO d;
        m_desktop->Query(&d);
        AcquireSRWLockShared(&m_lock);
        u32 pending = m_pending_count;
        ReleaseSRWLockShared(&m_lock);
        *empty = (u16)(d.EmptySlotCount > pending ? d.EmptySlotCount - pending : 0);
        u32 half = m_capacity / 2u;
        *until_auto_submit = (u16)(auto_submit() && pending < half ? half - pending : 0);
    }

    IDStorageQueue1* m_desktop;
    ConsolePriorityStats* m_stats; // under g_stats_lock
    bool m_closed = false;
    ConsoleQueueDesc1 m_desc;
    u16 m_capacity;
    SRWLOCK m_lock = SRWLOCK_INIT;
    CONDITION_VARIABLE m_drained = CONDITION_VARIABLE_INIT; // the pending commands were processed
    PendingCommand* m_pending = nullptr;                    // grown up to m_capacity
    u32 m_pending_count = 0;
    u32 m_pending_allocated = 0;
    MemSpan* m_writes = nullptr;    // what the requests passed on since the last completion command write
    bool* m_write_linear = nullptr; // VA span written via linear physical view (only flush taken pages)
    u32 m_write_count = 0;
    u32 m_write_capacity = 0;
    ID3D12Fence* m_fence = nullptr; // ours: released in the destructor; nullptr: event fallback
    u64 m_fence_value = 0;          // last signal value issued on m_fence; under m_lock only
    // Title fences to signal, in order. From the CPU rather than by the desktop queue: the GPU's copies of
    // what the requests wrote are updated before work waiting on the fence runs.
    SRWLOCK m_signal_lock = SRWLOCK_INIT;
    FenceSignal* m_signals = nullptr;
    u32 m_signal_count = 0;
    u32 m_signal_capacity = 0;
    HANDLE m_signal_event; // m_fence got where the first one is due
    HANDLE m_signal_wait;
    // The title's error record and event. The desktop queue's count canceled requests as failures.
    SRWLOCK m_error_lock = SRWLOCK_INIT;
    ConsoleErrorRecord m_errors = {};
    HANDLE m_error_event;
    HANDLE m_desktop_error;
    HANDLE m_error_wait;
    volatile long m_refs = 1;
};

void ConsoleQueue::enqueue(const PendingCommand& c) {
    AcquireSRWLockExclusive(&m_lock);
    while (m_pending_count == m_capacity) // only without automatic submission
        SleepConditionVariableSRW(&m_drained, &m_lock, INFINITE, 0);
    if (m_pending_count == m_pending_allocated) {
        u32 grown = m_pending_allocated ? m_pending_allocated * 2 : 64;
        if (grown > m_capacity)
            grown = m_capacity;
        PendingCommand* p = (PendingCommand*)realloc(m_pending, grown * sizeof(PendingCommand));
        if (!p) {
            ReleaseSRWLockExclusive(&m_lock);
            LOG_E("dstorage", "out of memory for queued commands; command dropped");
            return;
        }
        m_pending = p;
        m_pending_allocated = grown;
    }
    m_pending[m_pending_count++] = c;
    if (auto_submit() && m_pending_count >= m_capacity / 2u)
        process_locked();
    ReleaseSRWLockExclusive(&m_lock);
}

// The pending commands go to the desktop queue, in order, and it is submitted.
void ConsoleQueue::process_locked() {
    if (m_closed) {
        drop_pending();
        return;
    }
    SLUDGE_PIX_CPU("Streaming/DirectStorage submit");
    ConsolePriorityStats sent = {};
    u32 decompressions = 0;
    for (u32 i = 0; i < m_pending_count; i++) {
        const PendingCommand& c = m_pending[i];
        switch (c.type) {
        case PENDING_REQUEST:
            sent.total_requests++;
            sent.total_source_bytes += c.request.source_size;
            sent.total_destination_bytes += c.request.destination_size;
            decompressions += (c.request.options & (OPT_ZLIB | OPT_BCPACK_MASK << OPT_BCPACK_SHIFT)) != 0;
            if (!c.canceled)
                send(&c.request);
            break;
        case PENDING_STATUS:
            sent.total_statuses++;
            finish_writes();
            m_desktop->EnqueueStatus(c.status.array, c.status.index);
            break;
        case PENDING_SIGNAL:
            sent.total_signals++;
            finish_writes();
            send_signal(c.signal);
            break;
        case PENDING_EVENT:
            finish_writes();
            m_desktop->EnqueueSetEvent(c.event);
            break;
        }
    }
    finish_writes();
    m_pending_count = 0;
    m_desktop->Submit();
    WakeAllConditionVariable(&m_drained);

    AcquireSRWLockExclusive(&g_stats_lock);
    m_stats->total_statuses += sent.total_statuses;
    m_stats->total_signals += sent.total_signals;
    m_stats->total_requests += sent.total_requests;
    m_stats->total_source_bytes += sent.total_source_bytes;
    m_stats->total_destination_bytes += sent.total_destination_bytes;
    g_stats.total_decompressions += decompressions;
    ReleaseSRWLockExclusive(&g_stats_lock);
}

// Forgets the commands that were never submitted. m_lock held.
void ConsoleQueue::drop_pending() {
    for (u32 i = 0; i < m_pending_count; i++) {
        if (m_pending[i].type == PENDING_SIGNAL)
            console_release(m_pending[i].signal.fence);
    }
    m_pending_count = 0;
    WakeAllConditionVariable(&m_drained);
}

// Waits for the submitted commands, as on the console; the desktop queue aborts them.
void ConsoleQueue::Close() {
    AcquireSRWLockExclusive(&m_lock);
    drop_pending();
    if (m_closed) {
        ReleaseSRWLockExclusive(&m_lock);
        return;
    }
    m_closed = true;
    HANDLE done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!done)
        FATAL("cannot create an event to close a queue with (%lu)", GetLastError());
    m_desktop->EnqueueSetEvent(done);
    m_desktop->Submit();
    ReleaseSRWLockExclusive(&m_lock);
    WaitForSingleObject(done, INFINITE);
    CloseHandle(done);

    UnregisterWaitEx(m_signal_wait, INVALID_HANDLE_VALUE); // once their callbacks are done
    UnregisterWaitEx(m_error_wait, INVALID_HANDLE_VALUE);
    deliver_signals();
    collect_errors();
    m_desktop->Close();
    count_close(&m_stats->current_queues);
}

// m_lock held.
void ConsoleQueue::send_signal(const FenceSignal& s) {
    if (!m_fence) {
        LOG_E("dstorage", "no fence to time a title's fence signal by; signal dropped");
        console_release(s.fence);
        return;
    }
    u64 after = ++m_fence_value;
    AcquireSRWLockExclusive(&m_signal_lock);
    if (m_signal_count == m_signal_capacity) {
        u32 capacity = m_signal_capacity ? m_signal_capacity * 2 : 16;
        FenceSignal* grown = (FenceSignal*)realloc(m_signals, capacity * sizeof(FenceSignal));
        if (!grown)
            FATAL("out of memory for fence signals");
        m_signals = grown;
        m_signal_capacity = capacity;
    }
    m_signals[m_signal_count++] = {s.fence, s.value, after};
    if (m_signal_count == 1)
        m_fence->SetEventOnCompletion(after, m_signal_event);
    ReleaseSRWLockExclusive(&m_signal_lock);
    m_desktop->EnqueueSignal(m_fence, after);
}

void ConsoleQueue::deliver_signals() {
    AcquireSRWLockExclusive(&m_signal_lock);
    u32 done = 0;
    while (done < m_signal_count && device_fence_is_done(m_fence, m_signals[done].after)) {
        console_fence_signal_cpu(m_signals[done].fence, m_signals[done].value);
        console_release(m_signals[done].fence);
        done++;
    }
    m_signal_count -= done;
    memmove(m_signals, m_signals + done, m_signal_count * sizeof(FenceSignal));
    if (done && m_signal_count)
        m_fence->SetEventOnCompletion(m_signals[0].after, m_signal_event);
    ReleaseSRWLockExclusive(&m_signal_lock);
}

void ConsoleQueue::add_write(u64 base, u64 size, bool frames, bool via_linear) {
    if (m_write_count == m_write_capacity) {
        u32 capacity = m_write_capacity ? m_write_capacity * 2 : 256;
        MemSpan* grown = (MemSpan*)realloc(m_writes, capacity * sizeof(MemSpan));
        if (!grown)
            FATAL("out of memory for request destinations");
        m_writes = grown;
        bool* grown_linear = (bool*)realloc(m_write_linear, capacity * sizeof(bool));
        if (!grown_linear)
            FATAL("out of memory for request destinations");
        m_write_linear = grown_linear;
        m_write_capacity = capacity;
    }
    m_write_linear[m_write_count] = via_linear;
    m_writes[m_write_count++] = {base, size, frames};
}

// Memory the requests passed on write is the memory system's device writes until the completion
// queued after them (our fence signal, or a fallback event where no fence is available) completes
// (see mem_expect_device_writes): GPU copies of it wait for the data, and get it once written.
// Queued before the title's own completion commands, which complete in order after it.
void ConsoleQueue::finish_writes() {
    if (!m_write_count)
        return;
    ID3D12Fence* fence = nullptr;
    u64 value = 0;
    HANDLE done = nullptr;
    if (m_fence) {
        fence = m_fence;
        value = ++m_fence_value;
        fence->AddRef();
        mem_expect_device_writes_polled(device_fence_is_done, device_fence_release, fence, value, m_writes,
                                        m_write_count);
    } else if ((done = CreateEventW(nullptr, TRUE, FALSE, nullptr)) != nullptr) {
        mem_expect_device_writes(done, m_writes, m_write_count);
    } else {
        LOG_E("dstorage", "cannot create an event (%lu); request destinations aren't tracked",
              GetLastError());
    }
    if (fence || done) {
        // Clear watches and taken pages AFTER registering pending device writes so page_tables/texture_sync
        // cannot re-take or re-watch these frames before DirectStorage finishes writing them.
        for (u32 i = 0; i < m_write_count; i++) {
            if (m_writes[i].frames)
                continue;
            if (m_write_linear[i])
                mem_flush_taken_pages((const void*)m_writes[i].base, m_writes[i].size);
            else
                mem_end_write_watches((const void*)m_writes[i].base, m_writes[i].size);
        }
        if (fence)
            m_desktop->EnqueueSignal(fence, value);
        else
            m_desktop->EnqueueSetEvent(done);
    }
    m_write_count = 0;
}

void ConsoleQueue::send(const ConsoleRequest* r) {
    count_request(*r);

    DSTORAGE_REQUEST d = {};
    d.Options.CompressionFormat = (DSTORAGE_COMPRESSION_FORMAT)custom_format(r->options);
    d.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
    d.UncompressedSize = r->destination_size;
    d.CancellationTag = r->cancellation_tag;
    d.Name = r->name;

    void* destination = r->destination;
    Scatter scatter = {};
    if (r->options & OPT_DESTINATION_PAGES) {
        destination = contiguous_pages(r->destination_pages, r->destination_page_offset, r->destination_size);
        if (!destination) {
            scatter.pages = r->destination_pages;
            scatter.staging = staging_alloc(r->destination_size);
            scatter.page_offset = r->destination_page_offset;
            scatter.size = r->destination_size;
        }
    }
    // DirectStorage may write and read title memory from the kernel, which doesn't fault pages in.
    if (destination && !(r->options & OPT_DESTINATION_PAGES))
        mem_prepare(destination, r->destination_size);
    d.Destination.Memory.Buffer = destination;
    d.Destination.Memory.Size = r->destination_size;
    // The request writes title memory, possibly from the kernel, whose writes fail on write-protected
    // pages: finish_writes() registers pending device writes first and then ends watches and taken pages
    // before Submit() so page_tables/texture_sync cannot re-take or re-watch them mid-transfer.
    if (destination && !(r->options & OPT_DESTINATION_PAGES)) {
        add_write((u64)destination, r->destination_size);
        // Placeholder ranges may have other virtual aliases tracked in page_tables: register their
        // underlying physical frames too so mem_device_writes_pending_frame() blocks taking any alias.
        MemRange mr;
        if (r->destination_size && mem_query_range(destination, &mr) && (mr.flags & MEM_RANGE_PLACEHOLDER)) {
            u64 va = ALIGN_DOWN((u64)destination, MEM_PAGE_SIZE);
            u64 end = ALIGN_UP((u64)destination + r->destination_size, MEM_PAGE_SIZE);
            u64 range_end = (u64)mr.base + mr.size;
            if (end > range_end)
                end = range_end;
            u64 pfns[256];
            while (va < end) {
                u64 batch = (end - va) >> MEM_PAGE_SHIFT;
                if (batch > ARRAY_COUNT(pfns))
                    batch = ARRAY_COUNT(pfns);
                if (!mem_frames_at((const void*)va, batch, pfns))
                    break;
                for (u64 k = 0; k < batch;) {
                    if (pfns[k] == MEM_INVALID_PFN) {
                        k++;
                        continue;
                    }
                    u64 run_pfn = pfns[k];
                    u64 run_pages = 1;
                    while (k + run_pages < batch &&
                           pfns[k + run_pages] == run_pfn + (run_pages << MEM_PAGE_NUMBER_SHIFT))
                        run_pages++;
                    add_write(run_pfn, run_pages << MEM_PAGE_SHIFT, true);
                    k += run_pages;
                }
                va += batch << MEM_PAGE_SHIFT;
            }
        }
    } else if (destination || scatter.pages) {
        // Page frames, written through our view of physical memory: tracked by frame, which reaches
        // every address showing one now or later (titles load pages before they map them), and at the
        // exact sub-page byte range where the title sees them now.
        u64 at = r->destination_page_offset, done = 0;
        while (done < r->destination_size) {
            u64 page = at / CONSOLE_PAGE_SIZE, in_page = at % CONSOLE_PAGE_SIZE;
            u64 len = CONSOLE_PAGE_SIZE - in_page;
            if (len > r->destination_size - done)
                len = r->destination_size - done;
            add_write(r->destination_pages[page], CONSOLE_PAGE_SIZE, true);
            u64 vas[8];
            u32 n = mem_frame_addresses(r->destination_pages[page], vas, ARRAY_COUNT(vas));
            for (u32 k = 0; k < n && k < ARRAY_COUNT(vas); k++)
                add_write(vas[k] + in_page, len, false, true);
            at += len;
            done += len;
        }
    }

    const void* source = nullptr;
    if (r->options & OPT_SOURCE_MEMORY) {
        d.Options.SourceType = DSTORAGE_REQUEST_SOURCE_MEMORY;
        source = (r->options & OPT_SOURCE_PAGES)
                     ? contiguous_pages(r->source_pages, r->source_page_offset, r->source_size)
                     : r->source;
        if (!source && (r->options & OPT_SOURCE_PAGES)) {
            scatter.gathered = staging_alloc(r->source_size);
            if (scatter.gathered &&
                copy_pages(r->source_pages, r->source_page_offset, r->source_size, scatter.gathered, false)) {
                source = scatter.gathered;
            } else if (scatter.gathered) {
                staging_free(scatter.gathered);
                scatter.gathered = nullptr;
            }
        }
        if (source && !(r->options & OPT_SOURCE_PAGES))
            mem_prepare(source, r->source_size);
        d.Source.Memory.Source = source;
        d.Source.Memory.Size = r->source_size;
    } else {
        d.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        d.Source.File.Source = r->file->m_desktop;
        d.Source.File.Offset = r->file_offset;
        d.Source.File.Size = r->source_size;
    }

    // Scattered pages go through our decoder (see Scatter).
    bool ok = (scatter.pages ? scatter.staging != nullptr : destination != nullptr) &&
              (!(r->options & OPT_SOURCE_MEMORY) || source);
    if (ok) {
        // finish_writes() signals the next value after this request.
        if (m_fence && d.Options.SourceType == DSTORAGE_REQUEST_SOURCE_FILE)
            r->file->add_read(m_fence, m_fence_value + 1);
        if (!scatter.pages)
            scatter.staging = (u8*)destination;
        scatter.key = scatter.staging;
        scatter.key_size = 1;
        scatter.size = r->destination_size;
        scatter.parts = 1;
        scatter.fence = m_fence;
        scatter.fence_value = m_fence_value + 1;
        d.Destination.Memory.Buffer = scatter.staging;
        bool decoded = scatter.pages || scatter.gathered;
        if (decoded && d.Options.CompressionFormat == DSTORAGE_COMPRESSION_FORMAT_NONE)
            d.Options.CompressionFormat = (DSTORAGE_COMPRESSION_FORMAT)FORMAT_COPY;
        if (r->source_size > DESKTOP_MAX_REQUEST || r->destination_size > DESKTOP_MAX_REQUEST) {
            send_large(d, scatter);
            return;
        }
        if (decoded)
            scatter_add(scatter);
    }
    if (!ok) {
        // Page numbers that aren't frames, or no memory for a staging buffer. Keep the request in
        // the queue (so ordering and status reporting stay intact) but make it fail.
        LOG_E("dstorage", "request %s: its pages can't be read or written", r->name ? r->name : "");
        if (scatter.pages && scatter.staging)
            staging_free(scatter.staging);
        if (scatter.gathered)
            staging_free(scatter.gathered);
        static u8 dummy[1];
        d.Options.CompressionFormat = (DSTORAGE_COMPRESSION_FORMAT)FORMAT_UNSUPPORTED;
        d.Destination.Memory.Buffer = dummy;
        d.Destination.Memory.Size = 1;
        d.UncompressedSize = 1;
        if (d.Options.SourceType == DSTORAGE_REQUEST_SOURCE_MEMORY) {
            d.Source.Memory.Source = dummy;
            d.Source.Memory.Size = 1;
        } else {
            d.Source.File.Size = 1;
        }
    }
    m_desktop->EnqueueRequest(&d);
}

// Sends `d`, which reads or writes more than a desktop request may, in parts: straight to its destination,
// or if our decoder has work to do, to a buffer it decodes the whole from (see Scatter).
void ConsoleQueue::send_large(DSTORAGE_REQUEST d, Scatter s) {
    bool memory = d.Options.SourceType == DSTORAGE_REQUEST_SOURCE_MEMORY;
    const u8* source = memory ? (const u8*)d.Source.Memory.Source : nullptr;
    u64 file_offset = memory ? 0 : d.Source.File.Offset;
    u32 size = memory ? d.Source.Memory.Size : d.Source.File.Size;
    u8* destination = (u8*)d.Destination.Memory.Buffer;
    if (d.Options.CompressionFormat != DSTORAGE_COMPRESSION_FORMAT_NONE) {
        s.format = (u8)d.Options.CompressionFormat;
        s.source_size = size;
        if (memory) { // needs no fetching: a byte brings the decoder in
            static const u8 k_byte = 0;
            s.source = source;
            source = &k_byte;
            size = 1;
        }
        s.fetched = staging_alloc(size);
        if (!s.fetched)
            FATAL("out of memory for a request of %u bytes", size);
        if (!memory)
            s.source = s.fetched;
        destination = s.fetched;
        s.key = s.fetched;
        s.key_size = size;
        s.parts = (u32)(((u64)size + DESKTOP_MAX_REQUEST - 1) / DESKTOP_MAX_REQUEST);
        scatter_add(s);
        d.Options.CompressionFormat = (DSTORAGE_COMPRESSION_FORMAT)FORMAT_COPY;
    } else if (size != d.UncompressedSize) {
        m_desktop->EnqueueRequest(&d); // invalid: fails
        return;
    }
    for (u64 at = 0; at < size; at += DESKTOP_MAX_REQUEST) {
        u32 part = size - at < DESKTOP_MAX_REQUEST ? (u32)(size - at) : DESKTOP_MAX_REQUEST;
        if (memory) {
            d.Source.Memory.Source = source + at;
            d.Source.Memory.Size = part;
        } else {
            d.Source.File.Offset = file_offset + at;
            d.Source.File.Size = part;
        }
        d.Destination.Memory.Buffer = destination + at;
        d.Destination.Memory.Size = part;
        d.UncompressedSize = part;
        m_desktop->EnqueueRequest(&d);
    }
}

// Takes the desktop queue's failures since the last time.
void ConsoleQueue::collect_errors() {
    AcquireSRWLockExclusive(&m_error_lock);
    DSTORAGE_ERROR_RECORD d;
    m_desktop->RetrieveErrorRecord(&d);
    if (d.FailureCount && d.FirstFailure.HResult != HR_CANCELED) {
        add_errors(d);
        SetEvent(m_error_event);
    }
    ReleaseSRWLockExclusive(&m_error_lock);
}

// Logs failures and adds them to the title's record, which describes the first. m_error_lock held.
void ConsoleQueue::add_errors(const DSTORAGE_ERROR_RECORD& d) {
    AcquireSRWLockExclusive(&g_stats_lock);
    g_stats.errors += d.FailureCount;
    ReleaseSRWLockExclusive(&g_stats_lock);
    const DSTORAGE_REQUEST& req = d.FirstFailure.Request.Request;
    if (d.FirstFailure.CommandType == DSTORAGE_COMMAND_TYPE_REQUEST)
        LOG_W("dstorage", "%u requests failed; the first (0x%08lx): %s, %u bytes into %p", d.FailureCount,
              (unsigned long)d.FirstFailure.HResult,
              d.FirstFailure.Request.RequestName[0] ? d.FirstFailure.Request.RequestName : "(unnamed)",
              req.Destination.Memory.Size, req.Destination.Memory.Buffer);
    else
        LOG_W("dstorage", "%u commands failed; the first (0x%08lx) of type %d", d.FailureCount,
              (unsigned long)d.FirstFailure.HResult, d.FirstFailure.CommandType);

    m_errors.failure_count += d.FailureCount;
    if (m_errors.failure_count != d.FailureCount)
        return;
    auto& first = m_errors.first_failure;
    first.hr = d.FirstFailure.HResult;
    first.command_type = d.FirstFailure.CommandType;
    switch (d.FirstFailure.CommandType) {
    case DSTORAGE_COMMAND_TYPE_REQUEST: {
        ConsoleErrorRequest& out = first.request;
        out.options = console_options((u8)req.Options.CompressionFormat);
        out.destination = req.Destination.Memory.Buffer;
        out.destination_size = req.Destination.Memory.Size;
        memcpy(out.filename, d.FirstFailure.Request.Filename, sizeof(out.filename));
        if (req.Options.SourceType == DSTORAGE_REQUEST_SOURCE_FILE) {
            out.file_offset = req.Source.File.Offset;
            out.source_size = req.Source.File.Size;
        } else {
            out.options |= OPT_SOURCE_MEMORY;
            out.source = req.Source.Memory.Source;
            out.source_size = req.Source.Memory.Size;
        }
        out.cancellation_tag = req.CancellationTag;
        memcpy(out.name, d.FirstFailure.Request.RequestName, sizeof(out.name));
        break;
    }
    case DSTORAGE_COMMAND_TYPE_STATUS:
        // The desktop status array can't be mapped back to the title's object; the index can.
        first.status.index = d.FirstFailure.Status.Index;
        break;
    case DSTORAGE_COMMAND_TYPE_EVENT:
        first.event.handle = d.FirstFailure.Event.Handle;
        break;
    default:
        break;
    }
}

void ConsoleQueue::RetrieveErrorRecord(ConsoleErrorRecord* record) {
    collect_errors(); // the title may have the failure from a status entry before the event's callback ran
    AcquireSRWLockExclusive(&m_error_lock);
    *record = m_errors;
    memset(&m_errors, 0, sizeof(m_errors));
    m_errors.first_failure.command_type = DSTORAGE_COMMAND_TYPE_NONE;
    ResetEvent(m_error_event);
    ReleaseSRWLockExclusive(&m_error_lock);
}

// --- decoding ------------------------------------------------------------------------------------

static IDStorageCustomDecompressionQueue* g_decompression_queue = nullptr;

struct Scratch {
    u8* data;
    u64 size;
};

// A decoder thread's own state: the inflater, and room for data between two decoding steps.
struct Decoder {
    libdeflate_decompressor* inflater;
    Scratch packed;     // inflated, but still BCPack
    Scratch unswizzled; // decoded otherwise
};

// Inflates `src` into up to `capacity` bytes of `dst`; `*size` gets the inflated size. Zlib streams
// and raw deflate streams both occur.
static libdeflate_result inflate_some(libdeflate_decompressor* d, const void* src, u64 src_size, void* dst,
                                      u64 capacity, size_t* size) {
    const u8* s = (const u8*)src;
    bool zlib_header = src_size >= 2 && (s[0] & 0x0F) == 8 && ((s[0] << 8) | s[1]) % 31 == 0;
    *size = 0;
    return zlib_header ? libdeflate_zlib_decompress(d, src, src_size, dst, capacity, size)
                       : libdeflate_deflate_decompress(d, src, src_size, dst, capacity, size);
}

static HRESULT inflate(libdeflate_decompressor* d, const void* src, u64 src_size, void* dst, u64 dst_size) {
    size_t actual = 0;
    libdeflate_result r = inflate_some(d, src, src_size, dst, dst_size, &actual);
    if (r != LIBDEFLATE_SUCCESS || actual != dst_size) {
        LOG_W("dstorage", "zlib decode failed: result %d, %zu of %llu bytes", (int)r, actual, dst_size);
        return E_DSTORAGE_DECOMPRESSION_ERROR;
    }
    return S_OK;
}

static u8* scratch_room(Scratch* s, u64 size) {
    if (size <= s->size)
        return s->data;
    // Scratch buffers are always overwritten from byte 0: allocate without copying stale bytes.
    u8* fresh = (u8*)malloc(size);
    if (!fresh)
        return nullptr;
    free(s->data);
    s->data = fresh;
    s->size = size;
    return fresh;
}

// BCPack data inflated first: the request doesn't carry its size here, but packed data is no larger
// than the blocks it encodes in practice (encoders keep the blocks as they are otherwise), so room
// for the blocks is tried first, then more.
static HRESULT inflate_bcpack(Decoder* d, const DSTORAGE_CUSTOM_DECOMPRESSION_REQUEST& req, const u8** packed,
                              u64* packed_size) {
    u64 capacity = req.DstSize > 4096 ? req.DstSize : 4096;
    for (u32 attempt = 0; attempt < 3; attempt++, capacity *= 2) {
        u8* scratch = scratch_room(&d->packed, capacity);
        if (!scratch)
            return E_OUTOFMEMORY;
        size_t size = 0;
        libdeflate_result r = inflate_some(d->inflater, req.SrcBuffer, req.SrcSize, scratch, capacity, &size);
        if (r == LIBDEFLATE_SUCCESS) {
            *packed = scratch;
            *packed_size = size;
            return S_OK;
        }
        if (r != LIBDEFLATE_INSUFFICIENT_SPACE)
            break;
    }
    LOG_W("dstorage", "zlib decode of BCPack data failed (%llu bytes in, %llu bytes of blocks)",
          (unsigned long long)req.SrcSize, (unsigned long long)req.DstSize);
    return E_DSTORAGE_DECOMPRESSION_ERROR;
}

static HRESULT decode_format(Decoder* d, const DSTORAGE_CUSTOM_DECOMPRESSION_REQUEST& req) {
    u8 format = (u8)req.CompressionFormat;
    if (format == FORMAT_UNSUPPORTED)
        return E_NOTIMPL;
    if (u32 swizzle = (format & FORMAT_SWIZZLE_MASK) >> FORMAT_SWIZZLE_SHIFT) {
        DSTORAGE_CUSTOM_DECOMPRESSION_REQUEST plain = req;
        plain.CompressionFormat = (DSTORAGE_COMPRESSION_FORMAT)(format & ~FORMAT_SWIZZLE_MASK);
        plain.DstBuffer = scratch_room(&d->unswizzled, req.DstSize);
        if (!plain.DstBuffer)
            return E_OUTOFMEMORY;
        HRESULT hr = decode_format(d, plain);
        if (SUCCEEDED(hr) && !dstorage_swizzle(swizzle, plain.DstBuffer, req.DstBuffer, req.DstSize))
            hr = E_INVALIDARG;
        return hr;
    }
    u32 bc_format = (format & FORMAT_BCPACK_MASK) >> FORMAT_BCPACK_SHIFT;
    if (bc_format) {
        const u8* packed = (const u8*)req.SrcBuffer;
        u64 packed_size = req.SrcSize;
        if (format & FORMAT_ZLIB) {
            HRESULT hr = inflate_bcpack(d, req, &packed, &packed_size);
            if (FAILED(hr))
                return hr;
        }
        if (!bcpack_decode(bc_format, packed, packed_size, req.DstBuffer, req.DstSize)) {
            LOG_W("dstorage", "BCPack decode failed: BC%u, %llu bytes into %llu", bc_format,
                  (unsigned long long)packed_size, (unsigned long long)req.DstSize);
            return E_DSTORAGE_DECOMPRESSION_ERROR;
        }
        return S_OK;
    }
    if (format & FORMAT_ZLIB)
        return inflate(d->inflater, req.SrcBuffer, req.SrcSize, req.DstBuffer, req.DstSize);
    if (req.SrcSize != req.DstSize)
        return E_INVALIDARG;
    memcpy(req.DstBuffer, req.SrcBuffer, req.DstSize);
    return S_OK;
}

// Decodes a request; single-part scattered requests bypass intermediate staging writes for
// raw copies and swizzled outputs (verified safe with desktop DirectStorage 1.3).
static HRESULT decode(Decoder* d, const DSTORAGE_CUSTOM_DECOMPRESSION_REQUEST& req) {
    SLUDGE_PIX_CPU("Streaming/DirectStorage decode and scatter");
    Scatter s;
    bool has_scatter = scatter_take(req.DstBuffer, &s);
    if (has_scatter && s.pages && !s.source) {
        u8 format = (u8)req.CompressionFormat;
        if (format == FORMAT_UNSUPPORTED) {
            scatter_free(s);
            return E_NOTIMPL;
        }
        HRESULT hr = S_OK;
        if (format == FORMAT_COPY) {
            if (req.SrcSize != req.DstSize)
                hr = E_INVALIDARG;
            else if (!copy_pages(s.pages, s.page_offset, s.size, (u8*)req.SrcBuffer, true))
                hr = E_INVALIDARG;
            scatter_free(s);
            return hr;
        }
        if (u32 swizzle = (format & FORMAT_SWIZZLE_MASK) >> FORMAT_SWIZZLE_SHIFT) {
            DSTORAGE_CUSTOM_DECOMPRESSION_REQUEST plain = req;
            plain.CompressionFormat = (DSTORAGE_COMPRESSION_FORMAT)(format & ~FORMAT_SWIZZLE_MASK);
            plain.DstBuffer = scratch_room(&d->unswizzled, req.DstSize);
            if (!plain.DstBuffer) {
                scatter_free(s);
                return E_OUTOFMEMORY;
            }
            hr = decode_format(d, plain);
            if (SUCCEEDED(hr) &&
                !dstorage_swizzle_to_pages(swizzle, plain.DstBuffer, s.pages, s.page_offset, req.DstSize,
                                           mem_physical_ptr))
                hr = E_INVALIDARG;
            scatter_free(s);
            return hr;
        }
    }
    HRESULT hr = decode_format(d, req);
    if (!has_scatter)
        return hr;
    if (s.source) { // a large request's last part
        DSTORAGE_CUSTOM_DECOMPRESSION_REQUEST whole = req;
        whole.CompressionFormat = (DSTORAGE_COMPRESSION_FORMAT)s.format;
        whole.SrcBuffer = s.source;
        whole.SrcSize = s.source_size;
        whole.DstBuffer = s.staging;
        whole.DstSize = s.size;
        hr = decode_format(d, whole);
    }
    if (s.pages && SUCCEEDED(hr) && !copy_pages(s.pages, s.page_offset, s.size, s.staging, true))
        hr = E_INVALIDARG;
    scatter_free(s); // the desktop queue is done with its buffers
    return hr;
}

// One waiter on DirectStorage, one shared pull at a time. A pull reserves at most one
// wave of work, not a private batch per decoder. Whoever finishes first takes the next
// request, even while the slowest request from an earlier wave is still decoding.
static struct {
    SRWLOCK lock;
    CONDITION_VARIABLE ready;
    DSTORAGE_CUSTOM_DECOMPRESSION_REQUEST requests[12];
    UINT32 width, lp, next, count;
    bool fetching;
} g_decode = {SRWLOCK_INIT, CONDITION_VARIABLE_INIT};

static void wake_dstorage() {
    AcquireSRWLockExclusive(&g_decode.lock);
    WakeAllConditionVariable(&g_decode.ready);
    ReleaseSRWLockExclusive(&g_decode.lock);
}

static DSTORAGE_CUSTOM_DECOMPRESSION_REQUEST take_request(HANDLE event) {
    AcquireSRWLockExclusive(&g_decode.lock);
    for (;;) {
        u32 cap = workload_budget_dstorage_cap(g_decode.lp, workload_active(WORKLOAD_URGENT_COMPILE));
        if (workload_active(WORKLOAD_DSTORAGE) >= cap) {
            workload_wait_enter(WORKLOAD_DSTORAGE);
            u32 cap2 = workload_budget_dstorage_cap(g_decode.lp, workload_active(WORKLOAD_URGENT_COMPILE));
            if (workload_active(WORKLOAD_DSTORAGE) >= cap2)
                SleepConditionVariableSRW(&g_decode.ready, &g_decode.lock, 25, 0);
            workload_wait_leave(WORKLOAD_DSTORAGE);
            continue;
        }
        if (g_decode.next == g_decode.count) {
            if (g_decode.fetching) {
                SleepConditionVariableSRW(&g_decode.ready, &g_decode.lock, INFINITE, 0);
                continue;
            }
            g_decode.fetching = true;
            ReleaseSRWLockExclusive(&g_decode.lock);
            UINT32 count = 0;
            do {
                HRESULT hr = g_decompression_queue->GetRequests(g_decode.width, g_decode.requests, &count);
                if (FAILED(hr))
                    FATAL("cannot fetch DirectStorage requests (0x%08lx)", (unsigned long)hr);
                if (!count && WaitForSingleObject(event, INFINITE) != WAIT_OBJECT_0)
                    FATAL("cannot wait for DirectStorage requests (%lu)", GetLastError());
            } while (!count);
            AcquireSRWLockExclusive(&g_decode.lock);
            g_decode.fetching = false;
            g_decode.next = 0;
            g_decode.count = count;
            // We take one. Wake peers for the rest and one to watch for the next arrival.
            for (UINT32 i = 0; i < count; i++)
                WakeConditionVariable(&g_decode.ready);
            continue;
        }
        break;
    }
    auto request = g_decode.requests[g_decode.next++];
    workload_enter(WORKLOAD_DSTORAGE);
    ReleaseSRWLockExclusive(&g_decode.lock);
    return request;
}

static DWORD WINAPI decoder_thread(void*) {
    Decoder decoder = {libdeflate_alloc_decompressor(), {}, {}};
    if (!decoder.inflater)
        FATAL("out of memory starting a DirectStorage decoder");
    HANDLE event = g_decompression_queue->GetEvent();
    for (;;) {
        auto request = take_request(event);
        DSTORAGE_CUSTOM_DECOMPRESSION_RESULT result = {};
        result.Id = request.Id;
        u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
        result.Result = decode(&decoder, request);
        if (t0) {
            prof_record(PROF_DSTORAGE_DECODE, prof_qpc_to_us(prof_now_qpc() - t0), request.DstSize);
            prof_counter_add(PROF_CNT_DSTORAGE_REQS, 1);
            prof_counter_add(PROF_CNT_DSTORAGE_BYTES, request.DstSize);
        }
        workload_leave(WORKLOAD_DSTORAGE);
        AcquireSRWLockExclusive(&g_decode.lock);
        WakeConditionVariable(&g_decode.ready);
        ReleaseSRWLockExclusive(&g_decode.lock);
        if (FAILED(result.Result))
            InterlockedIncrement(&g_stats.decompression_errors);
        HRESULT hr = g_decompression_queue->SetRequestResults(1, &result);
        if (FAILED(hr))
            FATAL("cannot complete DirectStorage request (0x%08lx)", (unsigned long)hr);
    }
}

// --- factory -------------------------------------------------------------------------------------

static IDStorageFactory* g_desktop_factory = nullptr;
static INIT_ONCE g_init_once = INIT_ONCE_STATIC_INIT;

static const GUID* const k_factory_iids[] = {&IID_ConsoleFactory, &IID_ConsoleFactory1, &IID_ConsoleFactory2};

// Process-wide singleton; reference counting is a no-op.
class ConsoleFactory : public IUnknown {
  public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
        if (!iid_in(iid, k_factory_iids, ARRAY_COUNT(k_factory_iids))) {
            *out = nullptr;
            return E_NOINTERFACE;
        }
        *out = this;
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return 1; }
    ULONG STDMETHODCALLTYPE Release() override { return 1; }

    virtual HRESULT CreateQueue(const ConsoleQueueDesc* desc, REFIID iid, void** out) {
        ConsoleQueueDesc1 desc1 = {*desc, 0};
        return CreateQueue1(&desc1, iid, out);
    }

    virtual HRESULT OpenFile(const wchar_t* path, REFIID iid, void** out) {
        *out = nullptr;
        wchar_t host_path[MAX_PATH * 2];
        if (!vfs_translate(path, host_path, ARRAY_COUNT(host_path)))
            return HRESULT_FROM_WIN32(ERROR_FILENAME_EXCED_RANGE);
        IDStorageFile* desktop = nullptr;
        HRESULT hr = g_desktop_factory->OpenFile(host_path, IID_PPV_ARGS(&desktop));
        if (FAILED(hr)) {
            LOG_I("dstorage", "OpenFile(%ls) failed (0x%08lx)", host_path, (unsigned long)hr);
            return hr;
        }
        LOG_D("dstorage", "OpenFile(%ls)", host_path);
        ConsoleFile* file = new ConsoleFile(desktop, host_path);
        hr = file->QueryInterface(iid, out);
        file->Release();
        return hr;
    }

    virtual HRESULT CreateStatusArray(UINT32 capacity, const char* name, REFIID iid, void** out) {
        *out = nullptr;
        IDStorageStatusArray* desktop = nullptr;
        HRESULT hr = g_desktop_factory->CreateStatusArray(capacity, name, IID_PPV_ARGS(&desktop));
        if (FAILED(hr))
            return hr;
        ConsoleStatusArray* array = new ConsoleStatusArray(desktop);
        hr = array->QueryInterface(iid, out);
        array->Release();
        return hr;
    }

    // Console core affinity has no desktop meaning; the host schedules DirectStorage's threads.
    virtual HRESULT SetCpuAffinity(UINT64 affinity) { return S_OK; }
    virtual void SetDebugFlags(UINT32 flags) { g_desktop_factory->SetDebugFlags(flags); }
    // Sizes console memory only: a smaller desktop buffer would refuse requests the console takes.
    virtual HRESULT SetStagingBufferSize(UINT32 size) { return S_OK; }

    // IDStorageFactoryX1
    virtual void GetStats(ConsoleStats* stats) {
        AcquireSRWLockShared(&g_stats_lock);
        *stats = g_stats;
        ReleaseSRWLockShared(&g_stats_lock);
    }

    // IDStorageFactoryX2
    virtual HRESULT CreateQueue1(const ConsoleQueueDesc1* desc, REFIID iid, void** out) {
        *out = nullptr;
        u16 capacity = desc->base.capacity;
        if (capacity < DSTORAGE_MIN_QUEUE_CAPACITY)
            capacity = DSTORAGE_MIN_QUEUE_CAPACITY;
        if (capacity > DSTORAGE_MAX_QUEUE_CAPACITY)
            capacity = DSTORAGE_MAX_QUEUE_CAPACITY;

        DSTORAGE_QUEUE_DESC d = {};
        d.SourceType = (DSTORAGE_REQUEST_SOURCE_TYPE)desc->base.source_type;
        d.Capacity = capacity;
        d.Priority = (DSTORAGE_PRIORITY)desc->base.priority;
        d.Name = desc->base.name;
        d.Device = nullptr; // memory destinations only: the console has unified memory

        IDStorageQueue1* desktop = nullptr;
        HRESULT hr = g_desktop_factory->CreateQueue(&d, IID_PPV_ARGS(&desktop));
        LOG_I("dstorage", "CreateQueue(%s, %s source, capacity %u, priority %d) -> 0x%08lx",
              desc->base.name ? desc->base.name : "", desc->base.source_type ? "memory" : "file", capacity,
              desc->base.priority, (unsigned long)hr);
        if (FAILED(hr))
            return hr;
        ConsoleQueue* queue = new ConsoleQueue(desktop, *desc, capacity, create_device_fence());
        hr = queue->QueryInterface(iid, out);
        queue->Release();
        return hr;
    }
};

static ConsoleFactory g_factory;

static BOOL CALLBACK init_desktop(PINIT_ONCE, void*, void**) {
    DSTORAGE_CONFIGURATION config = {};
    config.DisableTelemetry = TRUE;
    config.DisableGpuDecompression = TRUE; // queues pass Device = nullptr (memory destinations only)
    config.NumBuiltInCpuDecompressionThreads = DSTORAGE_DISABLE_BUILTIN_CPU_DECOMPRESSION; // no GDeflate data
    HRESULT hr = DStorageSetConfiguration(&config);
    if (SUCCEEDED(hr))
        hr = DStorageGetFactory(IID_PPV_ARGS(&g_desktop_factory));
    if (SUCCEEDED(hr))
        hr = g_desktop_factory->QueryInterface(IID_PPV_ARGS(&g_decompression_queue));
    if (FAILED(hr)) {
        LOG_E("dstorage", "desktop DirectStorage unavailable (0x%08lx)", (unsigned long)hr);
        return FALSE;
    }

    // Scale decoders up to LP/2 (clamped [2, 12]) when idle; cooperative workload_budget
    // throttles back to LP/4 while urgent PSO compiles are active.
    u32 lp = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    u32 threads = workload_budget_dstorage_max_threads(lp);
    if (threads > ARRAY_COUNT(g_decode.requests))
        threads = ARRAY_COUNT(g_decode.requests);
    g_decode.lp = lp;
    g_decode.width = threads;
    workload_set_dstorage_wake(wake_dstorage);
    for (u32 i = 0; i < threads; i++) {
        HANDLE t = CreateThread(nullptr, 0, decoder_thread, nullptr, 0, nullptr);
        if (!t)
            FATAL("cannot create DirectStorage decoder thread (%lu)", GetLastError());
        SetThreadDescription(t, L"sludgemu dstorage decoder");
        CloseHandle(t);
    }
    LOG_I("dstorage", "desktop DirectStorage ready, up to %u concurrent decoders", threads);
    return TRUE;
}

// --- exports -------------------------------------------------------------------------------------

static HRESULT WINAPI hle_DStorageGetFactory(REFIID iid, void** out) {
    if (!InitOnceExecuteOnce(&g_init_once, init_desktop, nullptr, nullptr)) {
        *out = nullptr;
        return E_FAIL;
    }
    return g_factory.QueryInterface(iid, out);
}

static const HleExport k_exports[] = {
    HLE_EXPORT_AS(hle_DStorageGetFactory, "DStorageGetFactory"),
};

extern const HleModule g_hle_module_xcrdapi = {"xcrdapi.dll", k_exports, ARRAY_COUNT(k_exports)};
