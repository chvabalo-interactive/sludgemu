// Tests for the console memory model (core/memory), and the entry point of the unit tests. Run:
// sludgemu_tests.exe (exit code = failures).

#include <windows.h>
#include <intrin.h>
#include <stdio.h>
#include <string.h>

#include "patched_store.h"
#include "common/log.h"
#include "core/memory.h"
#include "gpu/gpu_window.h"
#include "gpu/rt_structures.h"
#include "gpu/tile_pool.h"
#include "hle/xgameruntime/task_queue.h"
#include "test.h"

int g_failures = 0;

#define PAGE MEM_PAGE_SIZE

// State the callbacks write is volatile, and so are accesses through aliases: callbacks run from the
// fault handler in the middle of a plain store or load, which optimized builds otherwise move or fold.
static volatile u32 g_notifications = 0;
static volatile u32 g_notified_calls = 0;
static const u8* volatile g_last_notified = nullptr;

static void on_mapping_changed(const MemChange* changes, u32 count) {
    g_notifications = g_notifications + count;
    g_notified_calls = g_notified_calls + 1;
    g_last_notified = changes[count - 1].base;
}

static bool range_is_free(const u8* base, u64 size) {
    const u8* p = base;
    while (p < base + size) {
        MEMORY_BASIC_INFORMATION mbi;
        if (!VirtualQuery(p, &mbi, sizeof(mbi)) || mbi.State != MEM_FREE)
            return false;
        p = (const u8*)mbi.BaseAddress + mbi.RegionSize;
    }
    return true;
}

static void on_audit_write(u64, u64, MemWriteKind) {}

// VA ownership history: latest retained event with this base/action (category < 0: any), or nullptr.
static MemVaEvent g_va_events[MEM_VA_HISTORY_CAPACITY];
static const MemVaEvent* va_latest_event(u64 base, u32 action, s32 category = -1) {
    u64 first = 0;
    u64 count = mem_va_history_copy(g_va_events, MEM_VA_HISTORY_CAPACITY, &first);
    const MemVaEvent* found = nullptr;
    for (u64 i = 0; i < count; i++)
        if (g_va_events[i].base == base && g_va_events[i].action == action &&
            (category < 0 || g_va_events[i].category == (u32)category))
            found = &g_va_events[i];
    return found;
}

struct VaDumpCapture {
    char* buf;
    usize size;
    usize len;
    u64 lines;
};

static void on_va_dump_line(void* ctx, const char* line) {
    VaDumpCapture* capture = (VaDumpCapture*)ctx;
    capture->lines++;
    usize n = strlen(line);
    if (capture->len + n < capture->size) {
        memcpy(capture->buf + capture->len, line, n);
        capture->len += n;
        capture->buf[capture->len] = 0;
    }
}

// Meta-only dump capture: keeps just the '#' lines (header + trailer), so a full-ring dump's
// loss/snapshot counts can be asserted without storing every row.
struct VaMetaCapture {
    char meta[4096];
    usize len;
    u64 lines;
};

static void on_va_meta_line(void* ctx, const char* line) {
    VaMetaCapture* capture = (VaMetaCapture*)ctx;
    capture->lines++;
    if (line[0] != '#')
        return;
    usize n = strlen(line);
    if (capture->len + n < sizeof(capture->meta)) {
        memcpy(capture->meta + capture->len, line, n);
        capture->len += n;
        capture->meta[capture->len] = 0;
    }
}

static bool va_meta_u64(const char* meta, const char* key, u64* out) {
    const char* p = strstr(meta, key);
    if (!p)
        return false;
    *out = strtoull(p + strlen(key), nullptr, 10);
    return true;
}

static char g_va_dump_buf[256 * 1024];
// Wrap-race stress writer (see test_va_history): cycles register/unregister over three blocks of
// distinct sizes, six events per cycle, so an event's expected base/size/action are a pure function
// of its seq offset. 16384 % 6 != 0, so a torn copy mixing a wrapping event's fields into the
// previous occupant's seq fails the phase check; skipped (torn) seqs are allowed and do not.
struct VaWrapWriter {
    void* blocks[3];
    u64 sizes[3];
    u64 cycles;
    volatile long done;
    volatile LONG64 failures; // register/unregister calls that returned false, counted by the writer
};

static DWORD WINAPI va_wrap_writer(void* ctx) {
    VaWrapWriter* w = (VaWrapWriter*)ctx;
    for (u64 i = 0; i != w->cycles; i++) {
        for (u32 b = 0; b != 3; b++) {
            if (!mem_audit_register_range(w->blocks[b], w->sizes[b], MEM_AUDIT_D3D_HEAP))
                InterlockedIncrement64(&w->failures);
            if (!mem_audit_unregister_range(w->blocks[b]))
                InterlockedIncrement64(&w->failures);
        }
    }
    InterlockedExchange(&w->done, 1);
    return 0;
}

// Concurrent reader for the streaming test: snapshots and lookups race the producer and the
// streamer thread; every copied event past min_seq must be this test producer's block with a
// consistent size/category/action, and seqs within one snapshot must strictly increase.
struct VaStreamReader {
    void* block;
    u64 size;
    u64 min_seq;
    volatile long stop;
    volatile LONG64 failures;
    MemVaEvent* buf;
};

static DWORD WINAPI va_stream_reader(void* ctx) {
    VaStreamReader* r = (VaStreamReader*)ctx;
    MemVaLookup lk = {};
    u64 iterations = 0;
    while (InterlockedAdd(&r->stop, 0) == 0 && iterations != 100000) {
        u64 n = mem_va_history_copy(r->buf, MEM_VA_HISTORY_CAPACITY, nullptr);
        u64 prev_seq = 0;
        for (u64 i = 0; i != n; i++) {
            const MemVaEvent* ev = &r->buf[i];
            if (prev_seq >= ev->seq)
                InterlockedIncrement64(&r->failures);
            prev_seq = ev->seq;
            if (ev->seq > r->min_seq &&
                (ev->base != (u64)r->block || ev->size != r->size ||
                 ev->category != MEM_VA_CAT_D3D_HEAP ||
                 (ev->action != MEM_VA_RESERVE && ev->action != MEM_VA_RELEASE)))
                InterlockedIncrement64(&r->failures);
        }
        mem_va_history_lookup(r->block, mem_va_history_time_now(), &lk);
        iterations++;
    }
    return 0;
}

// Concurrent producer for the slot try-lock stress: appends race on the ring while the
// streamer runs; torn or stale overwrites would show up as mismatched base/size rows.
struct VaConcurrentWriter {
    void* block;
    u64 size;
    u64 cycles;
    volatile long done;
    volatile LONG64 failures;
};

static DWORD WINAPI va_concurrent_writer(void* ctx) {
    VaConcurrentWriter* w = (VaConcurrentWriter*)ctx;
    for (u64 i = 0; i != w->cycles; i++) {
        if (!mem_audit_register_range(w->block, w->size, MEM_AUDIT_D3D_HEAP))
            InterlockedIncrement64(&w->failures);
        if (!mem_audit_unregister_range(w->block))
            InterlockedIncrement64(&w->failures);
    }
    InterlockedExchange(&w->done, 1);
    return 0;
}
// Waits until the streamer has durably written every seq up to target_seq (bounded).
static bool va_stream_wait_drained(u64 target_seq) {
    u64 deadline = GetTickCount64() + 120000;
    while (deadline > GetTickCount64()) {
        MemVaHistoryInfo w;
        mem_va_history_info(&w);
        if (w.streamed_seq >= target_seq)
            return true;
        Sleep(10);
    }
    MemVaHistoryInfo w;
    mem_va_history_info(&w);
    return w.streamed_seq >= target_seq;
}
// Ownership history: a registered range resolved at its reserve/release instants (start inclusive,
// release exclusive), the same address re-registered afterwards resolving to the new generation
// while the old instant still resolves to the old one (address reuse); placeholder map/backed and
// chunk-linear lifetimes; commit/decommit states inside one lazy lifetime; the CSV dump; and the
// bounded ring reporting TRUNCATED for pre-ring query times once it wraps.
static void test_va_history() {
    MemVaLookup lk = {};
    void* block = VirtualAlloc(nullptr, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE);
    CHECK(block != nullptr);
    if (!block)
        return;
    CHECK(mem_audit_register_range(block, 2 * PAGE, MEM_AUDIT_D3D_HEAP));
    const MemVaEvent* reserve_a = va_latest_event((u64)block, MEM_VA_RESERVE, MEM_VA_CAT_D3D_HEAP);
    CHECK(reserve_a != nullptr);
    if (!reserve_a)
        return;
    u64 gen_a = reserve_a->generation, time_a = reserve_a->time_filetime100ns;
    CHECK(mem_va_history_lookup(block, time_a, &lk)); // start instant resolves (inclusive)
    CHECK(lk.status == MEM_VA_LOOKUP_FOUND && lk.generation == gen_a &&
          lk.category == MEM_VA_CAT_D3D_HEAP && lk.state_action == MEM_VA_RESERVE);
    CHECK(!mem_va_history_lookup((u8*)block + 2 * PAGE, time_a, &lk) &&
          lk.status == MEM_VA_LOOKUP_NONE); // end of the interval does not resolve
    CHECK(!mem_va_history_lookup(block, time_a - 1, &lk) && lk.status == MEM_VA_LOOKUP_NONE);
    CHECK(mem_audit_unregister_range(block));
    const MemVaEvent* release_a = va_latest_event((u64)block, MEM_VA_RELEASE, MEM_VA_CAT_D3D_HEAP);
    CHECK(release_a != nullptr);
    if (!release_a)
        return;
    u64 time_release_a = release_a->time_filetime100ns;
    CHECK(mem_va_history_lookup(block, time_release_a - 1, &lk) && lk.generation == gen_a);
    CHECK(!mem_va_history_lookup(block, time_release_a, &lk) &&
          lk.status == MEM_VA_LOOKUP_NONE); // release instant does not resolve (exclusive)
    CHECK(mem_audit_register_range(block, 2 * PAGE, MEM_AUDIT_STAGING_RING)); // address reuse
    const MemVaEvent* reserve_b = va_latest_event((u64)block, MEM_VA_RESERVE, MEM_VA_CAT_STAGING_RING);
    CHECK(reserve_b != nullptr);
    if (!reserve_b)
        return;
    CHECK(reserve_b->generation != gen_a);
    CHECK(mem_va_history_lookup(block, reserve_b->time_filetime100ns, &lk) &&
          lk.generation == reserve_b->generation && lk.category == MEM_VA_CAT_STAGING_RING);
    CHECK(mem_va_history_lookup(block, time_a, &lk) && lk.generation == gen_a &&
          lk.category == MEM_VA_CAT_D3D_HEAP); // the old instant still resolves to the old owner
    CHECK(mem_audit_unregister_range(block));
    VirtualFree(block, 0, MEM_RELEASE);

    MemAddressLimits limits = {};
    u8* base = (u8*)mem_reserve_placeholder(2 * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    const MemVaEvent* reserve = va_latest_event((u64)base, MEM_VA_RESERVE);
    CHECK(reserve != nullptr);
    if (!reserve)
        return;
    u64 gen = reserve->generation;
    CHECK(mem_va_history_lookup(base, reserve->time_filetime100ns, &lk) &&
          lk.generation == gen && lk.category == MEM_VA_CAT_PLACEHOLDER);
    u64 pfn = 0;
    CHECK(mem_physical_alloc(1, &pfn));
    CHECK(mem_map_physical(base, 1, &pfn));
    const MemVaEvent* mapped = va_latest_event((u64)base, MEM_VA_MAP);
    CHECK(mapped != nullptr);
    if (!mapped)
        return;
    CHECK(mem_va_history_lookup(base, mapped->time_filetime100ns, &lk) &&
          lk.generation == gen && lk.state_action == MEM_VA_MAP);
    CHECK(mem_va_history_lookup(base + PAGE, mapped->time_filetime100ns, &lk) &&
          lk.generation == gen && lk.state_action == MEM_VA_RESERVE); // page 1 still unmapped
    ((volatile u8*)base)[0] = 1; // backs the pending page through the VEH
    const MemVaEvent* backed = va_latest_event((u64)base, MEM_VA_BACKED);
    CHECK(backed != nullptr);
    if (!backed)
        return;
    u64 backed_time = backed->time_filetime100ns; // later va_latest_event calls reuse its buffer
    CHECK(mem_va_history_lookup(base, backed_time, &lk) && lk.generation == gen &&
          lk.state_action == MEM_VA_BACKED);
    void* linear = mem_physical_bound_ptr(pfn); // the chunk template slot now committed
    CHECK(linear != nullptr);
    u32 chunk = 0;
    u64 off = 0;
    CHECK(mem_linear_location(linear, &chunk, &off));
    u64 chunk_base = (u64)linear - off;
    const MemVaEvent* chunk_commit =
        va_latest_event(chunk_base, MEM_VA_COMMIT, MEM_VA_CAT_CHUNK_LINEAR);
    CHECK(chunk_commit != nullptr);
    if (chunk_commit) {
        CHECK(mem_va_history_lookup(linear, chunk_commit->time_filetime100ns, &lk) &&
              lk.category == MEM_VA_CAT_CHUNK_LINEAR && lk.state_action == MEM_VA_COMMIT);
        CHECK(mem_va_history_lookup(linear, chunk_commit->time_filetime100ns - 1, &lk) &&
              lk.category == MEM_VA_CAT_CHUNK_LINEAR && lk.state_action == MEM_VA_RESERVE);
        CHECK(mem_va_history_lookup((const void*)(chunk_base + MEM_CHUNK_SIZE - 1),
                                    chunk_commit->time_filetime100ns, &lk) &&
              lk.state_action == MEM_VA_COMMIT); // last byte of the chunk slot
    }
    CHECK(mem_release(base));
    const MemVaEvent* released = va_latest_event((u64)base, MEM_VA_RELEASE);
    CHECK(released != nullptr);
    if (!released)
        return;
    CHECK(!mem_va_history_lookup(base, released->time_filetime100ns, &lk) &&
          lk.status == MEM_VA_LOOKUP_NONE);
    CHECK(mem_va_history_lookup(base, backed_time, &lk) && lk.generation == gen &&
          lk.state_action == MEM_VA_BACKED); // history survives the release, at its own instant
    mem_physical_free(1, &pfn);

    u8* lazy = (u8*)mem_alloc_virtual(nullptr, 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                      MEM_RANGE_LAZY | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(lazy != nullptr);
    if (!lazy)
        return;
    const MemVaEvent* commit0 = va_latest_event((u64)lazy, MEM_VA_COMMIT);
    CHECK(commit0 != nullptr);
    if (!commit0)
        return;
    u64 lazy_gen = commit0->generation;
    CHECK(mem_va_history_lookup(lazy + PAGE, commit0->time_filetime100ns, &lk) &&
          lk.generation == lazy_gen && lk.category == MEM_VA_CAT_LAZY &&
          lk.state_action == MEM_VA_COMMIT);
    CHECK(mem_decommit_virtual(lazy + PAGE, PAGE));
    const MemVaEvent* decommitted = va_latest_event((u64)lazy + PAGE, MEM_VA_DECOMMIT);
    CHECK(decommitted != nullptr);
    if (!decommitted)
        return;
    CHECK(mem_va_history_lookup(lazy + PAGE, decommitted->time_filetime100ns, &lk) &&
          lk.generation == lazy_gen && lk.state_action == MEM_VA_DECOMMIT);
    CHECK(mem_va_history_lookup(lazy, decommitted->time_filetime100ns, &lk) &&
          lk.generation == lazy_gen && lk.state_action == MEM_VA_COMMIT); // page 0 untouched
    CHECK(mem_alloc_virtual(lazy + PAGE, PAGE, MEM_COMMIT, PAGE_READWRITE, limits, 0, 0) != nullptr);
    const MemVaEvent* recommitted = va_latest_event((u64)lazy + PAGE, MEM_VA_COMMIT);
    CHECK(recommitted != nullptr);
    if (recommitted)
        CHECK(mem_va_history_lookup(lazy + PAGE, recommitted->time_filetime100ns, &lk) &&
              lk.generation == lazy_gen && lk.state_action == MEM_VA_COMMIT);
    CHECK(mem_release(lazy));

    // A GPU section range has two lifetimes at two VAs: the title view and our host view, each with
    // its own generation, both closed by the one release.
    u8* sec = (u8*)mem_alloc_virtual(nullptr, 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(sec != nullptr);
    if (!sec)
        return;
    MemBlock sec_block = {};
    CHECK(mem_backing_block(sec, &sec_block));
    CHECK(sec_block.host != nullptr && sec_block.host != sec);
    const MemVaEvent* sec_reserve = va_latest_event((u64)sec, MEM_VA_RESERVE, MEM_VA_CAT_SECTION);
    const MemVaEvent* host_reserve =
        va_latest_event((u64)sec_block.host, MEM_VA_RESERVE, MEM_VA_CAT_SECTION);
    const MemVaEvent* host_commit =
        va_latest_event((u64)sec_block.host, MEM_VA_COMMIT, MEM_VA_CAT_SECTION);
    CHECK(sec_reserve != nullptr && host_reserve != nullptr && host_commit != nullptr);
    if (!sec_reserve || !host_reserve || !host_commit)
        return;
    u64 sec_gen = sec_reserve->generation, host_gen = host_reserve->generation;
    u64 host_commit_time = host_commit->time_filetime100ns;
    CHECK(sec_gen != host_gen);
    CHECK(mem_va_history_lookup(sec, sec_reserve->time_filetime100ns, &lk) &&
          lk.generation == sec_gen && lk.category == MEM_VA_CAT_SECTION);
    CHECK(mem_va_history_lookup(sec_block.host, host_reserve->time_filetime100ns, &lk) &&
          lk.generation == host_gen && lk.category == MEM_VA_CAT_SECTION);
    CHECK(mem_va_history_lookup(sec_block.host, host_commit_time, &lk) && lk.generation == host_gen &&
          lk.state_action == MEM_VA_COMMIT);
    CHECK(mem_release(sec));
    const MemVaEvent* host_released =
        va_latest_event((u64)sec_block.host, MEM_VA_RELEASE, MEM_VA_CAT_SECTION);
    CHECK(host_released != nullptr);
    if (!host_released)
        return;
    CHECK(!mem_va_history_lookup(sec_block.host, host_released->time_filetime100ns, &lk) &&
          lk.status == MEM_VA_LOOKUP_NONE); // the host lifetime closed with the range
    CHECK(mem_va_history_lookup(sec_block.host, host_commit_time, &lk) && lk.generation == host_gen &&
          lk.state_action == MEM_VA_COMMIT);

    VaDumpCapture capture = {g_va_dump_buf, sizeof(g_va_dump_buf), 0, 0};
    g_va_dump_buf[0] = 0;
    u64 emitted = mem_va_history_dump_csv(on_va_dump_line, &capture);
    CHECK(emitted > 10 && capture.lines == emitted + 4); // 2 meta lines + header + rows + trailer
    CHECK(strncmp(g_va_dump_buf, "# va-history format=1", 21) == 0);
    // The 256-byte meta truncation is gone for good: anchors present, column header not glued.
    CHECK(strstr(g_va_dump_buf, "boot_filetime100ns=") != nullptr);
    CHECK(strstr(g_va_dump_buf, "bootseq,") == nullptr);
    CHECK(strstr(g_va_dump_buf, "seq,time_filetime100ns,generation,base,size,category,action,flags") !=
          nullptr);
    CHECK(strstr(g_va_dump_buf, ",placeholder,map,") != nullptr);
    CHECK(strstr(g_va_dump_buf, ",lazy,decommit,") != nullptr);
    // Quiescent dump: the trailer must account for every row, with no holes or tail appends.
    {
        VaMetaCapture meta = {};
        u64 meta_rows = mem_va_history_dump_csv(on_va_meta_line, &meta);
        u64 rows_emitted = 0, holes = 1, after_snapshot = 1;
        CHECK(meta_rows > 10 && strstr(meta.meta, "# va-history-end ") != nullptr);
        CHECK(va_meta_u64(meta.meta, "rows_emitted=", &rows_emitted) && rows_emitted == meta_rows);
        CHECK(va_meta_u64(meta.meta, "holes=", &holes) && holes == 0);
        CHECK(va_meta_u64(meta.meta, "events_after_snapshot=", &after_snapshot) && after_snapshot == 0);
        CHECK(strstr(meta.meta, "lost_since_previous_dump=") != nullptr);
        u64 snapshot_time = 0;
        CHECK(va_meta_u64(meta.meta, "snapshot_time_filetime100ns=", &snapshot_time) && snapshot_time != 0);
        u64 boot_qpc = 0, boot_ft = 0, qpc_freq = 0;
        CHECK(va_meta_u64(meta.meta, "boot_qpc=", &boot_qpc) && boot_qpc != 0);
        CHECK(va_meta_u64(meta.meta, "boot_filetime100ns=", &boot_ft) && boot_ft != 0);
        CHECK(va_meta_u64(meta.meta, "qpc_freq=", &qpc_freq) && qpc_freq != 0);
        CHECK(snapshot_time >= boot_ft);
        // Anchor consistency: time_now must agree with QPC before/after it, converted through
        // the dumped anchors, within a generous 200 ms anchor-pairing tolerance.
        LARGE_INTEGER qpc_before, qpc_after;
        QueryPerformanceCounter(&qpc_before);
        u64 now_ft = mem_va_history_time_now();
        QueryPerformanceCounter(&qpc_after);
        if (boot_qpc != 0 && qpc_freq != 0 && (u64)qpc_before.QuadPart > boot_qpc) {
            u64 lo = boot_ft + ((u64)qpc_before.QuadPart - boot_qpc) * 10000000ull / qpc_freq;
            u64 hi = boot_ft + ((u64)qpc_after.QuadPart - boot_qpc) * 10000000ull / qpc_freq;
            s64 diff_lo = (s64)now_ft - (s64)lo;
            s64 diff_hi = (s64)now_ft - (s64)hi;
            CHECK(diff_lo >= -2000000 && 2000000 >= diff_hi);
        }
    }
    // Overlong destination: "<path>.tmp" cannot fit, so the dump refuses instead of truncating.
    {
        char long_path[1200];
        memset(long_path, 'a', sizeof(long_path) - 1);
        long_path[sizeof(long_path) - 1] = 0;
        CHECK(!mem_va_history_write_csv(long_path));
    }
    CHECK(mem_va_history_write_csv("va_history_test.csv"));
    CHECK(GetFileAttributesA("va_history_test.csv.tmp") == INVALID_FILE_ATTRIBUTES); // temp renamed away
    FILE* dump = fopen("va_history_test.csv", "rb");
    CHECK(dump != nullptr);
    if (dump) {
        char head[32] = {};
        CHECK(fread(head, 1, sizeof(head) - 1, dump) == sizeof(head) - 1);
        CHECK(strncmp(head, "# va-history format=1", 21) == 0);
        fclose(dump);
    }
    // Atomic replace: a temp that cannot be opened (a directory squatting on the temp name) fails
    // the dump and leaves the previous complete dump untouched.
    RemoveDirectoryA("va_history_test.csv.tmp");
    CHECK(CreateDirectoryA("va_history_test.csv.tmp", nullptr) != 0);
    CHECK(!mem_va_history_write_csv("va_history_test.csv"));
    CHECK(RemoveDirectoryA("va_history_test.csv.tmp") != 0);
    FILE* kept = fopen("va_history_test.csv", "rb");
    CHECK(kept != nullptr);
    if (kept) {
        char head[32] = {};
        CHECK(fread(head, 1, sizeof(head) - 1, kept) == sizeof(head) - 1);
        CHECK(strncmp(head, "# va-history format=1", 21) == 0);
        fclose(kept);
    }
    remove("va_history_test.csv");

    // Dump-gap loss: events appended between two dumps and overwritten in the ring before the
    // second dump (a stall with no report longer than the ring) are counted in the second dump's
    // meta, not silently absent. Exactly capacity+2 appends (register+unregister cycles) after a
    // dump overwrite exactly 2 events no dump ever emitted.
    {
        void* gap_block = VirtualAlloc(nullptr, PAGE, MEM_COMMIT, PAGE_READWRITE);
        CHECK(gap_block != nullptr);
        if (gap_block) {
            VaMetaCapture before = {};
            CHECK(mem_va_history_dump_csv(on_va_meta_line, &before) != 0);
            u64 prev_newest = 0;
            CHECK(va_meta_u64(before.meta, "newest_seq=", &prev_newest) && prev_newest != 0);
            for (u64 i = 0; i < MEM_VA_HISTORY_CAPACITY / 2 + 1; i++) {
                CHECK(mem_audit_register_range(gap_block, PAGE, MEM_AUDIT_D3D_HEAP));
                CHECK(mem_audit_unregister_range(gap_block));
            }
            VaMetaCapture after = {};
            CHECK(mem_va_history_dump_csv(on_va_meta_line, &after) == MEM_VA_HISTORY_CAPACITY);
            u64 lost = 0, ring_overwritten = 0, newest_after = 0;
            CHECK(va_meta_u64(after.meta, "lost_since_previous_dump=", &lost) && lost == 2);
            CHECK(va_meta_u64(after.meta, "newest_seq=", &newest_after) &&
                  newest_after == prev_newest + MEM_VA_HISTORY_CAPACITY + 2);
            CHECK(va_meta_u64(after.meta, "ring_overwritten=", &ring_overwritten) &&
                  ring_overwritten == newest_after - MEM_VA_HISTORY_CAPACITY);
            VirtualFree(gap_block, 0, MEM_RELEASE);
        }
    }

    // Overlapping lifetimes of one address resolve AMBIGUOUS with both generations.
    {
        void* ov_block = VirtualAlloc(nullptr, PAGE, MEM_COMMIT, PAGE_READWRITE);
        CHECK(ov_block != nullptr);
        if (ov_block) {
            CHECK(mem_audit_register_range(ov_block, PAGE, MEM_AUDIT_D3D_HEAP));
            CHECK(mem_audit_register_range(ov_block, PAGE, MEM_AUDIT_STAGING_RING));
            CHECK(mem_va_history_lookup(ov_block, mem_va_history_time_now(), &lk) &&
                  lk.status == MEM_VA_LOOKUP_AMBIGUOUS && lk.candidates == 2 &&
                  lk.generation != lk.generation2 && lk.generation2 != 0);
            CHECK(mem_audit_unregister_range(ov_block));
            CHECK(mem_audit_unregister_range(ov_block));
            VirtualFree(ov_block, 0, MEM_RELEASE);
        }
    }

    // Incremental streaming: over 250,000 events with concurrent readers, the streamed file
    // must retain every event the producer appended (rows + chunk holes == streamed span,
    // strictly increasing seqs, complete chunks, clean trailer) with no dropped overflow
    // while the test keeps the streamer caught up well inside one ring. The file lives in an
    // isolated test directory and is removed at the end, except under the explicit
    // SLUDGE_VA_TEST_KEEP_STREAM_CSV opt-in used for correlator parse verification.
    {
        CreateDirectoryA("va_history_stream_test_dir", nullptr);
        const char* stream_path = "va_history_stream_test_dir/stream.csv";
        remove(stream_path);
        void* stream_block = VirtualAlloc(nullptr, PAGE, MEM_COMMIT, PAGE_READWRITE);
        CHECK(stream_block != nullptr);
        if (stream_block) {
            MemVaHistoryInfo stream_before;
            mem_va_history_info(&stream_before);
            u64 dropped_before = stream_before.dropped_overflow;
            CHECK(mem_va_history_stream_start(stream_path));
            CHECK(mem_va_history_stream_start(stream_path)); // idempotent for the same path
            CHECK(!mem_va_history_stream_start("va_history_other_test.csv")); // refused while running
            // Drain the pre-start ring backlog first: producers starting against a full ring
            // would (correctly, counted) drop until the streamer passes their victims.
            CHECK(va_stream_wait_drained(stream_before.newest_seq));
            // Matched append-only observer cost: the same 20,000 events streaming-on vs off,
            // no readers and no sleeps inside either timed interval (backlogs drained outside).
            LARGE_INTEGER qpc_freq_li, on_q1, on_q2, off_q1, off_q2;
            QueryPerformanceFrequency(&qpc_freq_li);
            QueryPerformanceCounter(&on_q1);
            for (u64 i = 0; i != 10000; i++) {
                CHECK(mem_audit_register_range(stream_block, PAGE, MEM_AUDIT_D3D_HEAP));
                CHECK(mem_audit_unregister_range(stream_block));
            }
            QueryPerformanceCounter(&on_q2);
            double on_ms = (double)(on_q2.QuadPart - on_q1.QuadPart) * 1000.0 /
                           (double)qpc_freq_li.QuadPart;
            {
                MemVaHistoryInfo budget_info;
                mem_va_history_info(&budget_info);
                u64 expected_budget =
                    (stream_before.oldest_seq != 0 ? stream_before.oldest_seq - 1 : 0) + 2000000;
                CHECK(budget_info.stream_budget_end == expected_budget);
                CHECK(!budget_info.stream_truncated);
            }
            mem_va_history_stream_stop();
            QueryPerformanceCounter(&off_q1);
            for (u64 i = 0; i != 10000; i++) {
                CHECK(mem_audit_register_range(stream_block, PAGE, MEM_AUDIT_D3D_HEAP));
                CHECK(mem_audit_unregister_range(stream_block));
            }
            QueryPerformanceCounter(&off_q2);
            double off_ms = (double)(off_q2.QuadPart - off_q1.QuadPart) * 1000.0 /
                            (double)qpc_freq_li.QuadPart;
            CHECK(mem_va_history_stream_start(stream_path));
            MemVaHistoryInfo restart_info;
            mem_va_history_info(&restart_info);
            CHECK(va_stream_wait_drained(restart_info.newest_seq));
            VaStreamReader* readers[2] = {nullptr, nullptr};
            HANDLE reader_threads[2] = {nullptr, nullptr};
            for (u32 r = 0; r != 2; r++) {
                readers[r] = new VaStreamReader();
                readers[r]->block = stream_block;
                readers[r]->size = PAGE;
                readers[r]->min_seq = stream_before.newest_seq;
                readers[r]->stop = 0;
                readers[r]->failures = 0;
                readers[r]->buf = new MemVaEvent[MEM_VA_HISTORY_CAPACITY];
                reader_threads[r] =
                    CreateThread(nullptr, 0, va_stream_reader, readers[r], 0, nullptr);
                CHECK(reader_threads[r] != nullptr);
            }
            LARGE_INTEGER gen_q1, gen_q2;
            QueryPerformanceFrequency(&qpc_freq_li);
            QueryPerformanceCounter(&gen_q1);
            const u64 cycles = 125001; // 250,002 events: at least 250,000 retained by the stream
            for (u64 i = 0; i != cycles; i++) {
                CHECK(mem_audit_register_range(stream_block, PAGE, MEM_AUDIT_D3D_HEAP));
                CHECK(mem_audit_unregister_range(stream_block));
                if (i % 1024 == 1023) {
                    MemVaHistoryInfo w;
                    mem_va_history_info(&w);
                    u64 lag_deadline = GetTickCount64() + 120000;
                    while (w.newest_seq > w.streamed_seq + MEM_VA_HISTORY_CAPACITY / 2) {
                        if (GetTickCount64() >= lag_deadline) {
                            CHECK(false); // bounded: fail instead of spinning forever
                            break;
                        }
                        Sleep(1);
                        mem_va_history_info(&w);
                    }
                }
            }
            QueryPerformanceCounter(&gen_q2);
            double gen_ms = (double)(gen_q2.QuadPart - gen_q1.QuadPart) * 1000.0 /
                            (double)qpc_freq_li.QuadPart;
            MemVaHistoryInfo gen_end;
            mem_va_history_info(&gen_end);
            for (u32 r = 0; r != 2; r++) {
                if (readers[r])
                    InterlockedExchange(&readers[r]->stop, 1);
                bool reader_finished = true; // a reader that never started owns nothing live
                if (reader_threads[r]) {
                    reader_finished = WaitForSingleObject(reader_threads[r], 120000) == WAIT_OBJECT_0;
                    CHECK(reader_finished);
                    CloseHandle(reader_threads[r]);
                    reader_threads[r] = nullptr;
                }
                if (readers[r]) {
                    if (reader_finished) {
                        CHECK(readers[r]->failures == 0);
                        delete[] readers[r]->buf;
                        delete readers[r];
                    }
                    // else intentionally leaked: the reader may still touch buf/struct, and
                    // freeing them here would be a use-after-free (the CHECK already failed).
                    readers[r] = nullptr;
                }
            }
            LARGE_INTEGER drain_q1, drain_q2;
            QueryPerformanceCounter(&drain_q1);
            CHECK(va_stream_wait_drained(gen_end.newest_seq));
            QueryPerformanceCounter(&drain_q2);
            double drain_ms = (double)(drain_q2.QuadPart - drain_q1.QuadPart) * 1000.0 /
                              (double)qpc_freq_li.QuadPart;
            mem_va_history_stream_stop();
            MemVaHistoryInfo stream_after;
            mem_va_history_info(&stream_after);
            CHECK(!stream_after.streaming);
            CHECK(stream_after.dropped_overflow == dropped_before);
            CHECK(stream_after.streamed_seq >= gen_end.newest_seq);
            if (GetEnvironmentVariableA("SLUDGE_VA_TEST_TIMING", nullptr, 0) != 0)
                printf("[va-observer] append-only on 20000 in %.2f ms; off 20000 in %.2f ms; "
                       "retention+readers 250002 in %.2f ms; final drain wait %.2f ms\n",
                       on_ms, off_ms, gen_ms, drain_ms);
            u64 first_streamed = stream_before.oldest_seq != 0 ? stream_before.oldest_seq : 1;
            FILE* sf = fopen(stream_path, "rb");
            CHECK(sf != nullptr);
            u64 file_rows = 0, chunk_holes = 0, prev_seq = 0, last_seq = 0;
            bool monotonic = true, saw_chunk = false, saw_end = false;
            if (sf) {
                char fline[1024];
                while (fgets(fline, sizeof(fline), sf) != nullptr) {
                    if (fline[0] == '#') {
                        if (strncmp(fline, "# va-history-chunk ", 19) == 0 &&
                            strstr(fline, "complete=1") != nullptr) {
                            u64 h = 0;
                            saw_chunk = true;
                            if (va_meta_u64(fline, "holes=", &h))
                                chunk_holes += h;
                        }
                        if (strstr(fline, "stream_complete=1") != nullptr)
                            saw_end = true;
                        continue;
                    }
                    if (fline[0] == 's')
                        continue; // column header
                    u64 seq = strtoull(fline, nullptr, 10);
                    if (seq != 0) {
                        if (prev_seq >= seq)
                            monotonic = false;
                        prev_seq = seq;
                        last_seq = seq;
                        file_rows++;
                    }
                }
                fclose(sf);
            }
            CHECK(saw_chunk && saw_end && monotonic);
            CHECK(file_rows >= 250000);
            CHECK(last_seq == stream_after.streamed_seq);
            CHECK(file_rows + chunk_holes == last_seq - first_streamed + 1);
            if (GetEnvironmentVariableA("SLUDGE_VA_TEST_KEEP_STREAM_CSV", nullptr, 0) == 0) {
                remove(stream_path);
                RemoveDirectoryA("va_history_stream_test_dir"); // recreated by later blocks
            }
            VirtualFree(stream_block, 0, MEM_RELEASE);
        }
    }
    // Interrupted-batch recovery and stall loss: a torn tail appended after a clean stop is
    // truncated on restart (never parsed, never kept), and events appended past a full ring
    // while the streamer is stopped surface as counted chunk holes on resume, not silent gaps.
    {
        CreateDirectoryA("va_history_stream_test_dir", nullptr);
        const char* rec_path = "va_history_stream_test_dir/recover.csv";
        remove(rec_path);
        void* rec_block = VirtualAlloc(nullptr, PAGE, MEM_COMMIT, PAGE_READWRITE);
        CHECK(rec_block != nullptr);
        if (rec_block) {
            CHECK(mem_va_history_stream_start(rec_path));
            MemVaHistoryInfo rec_backlog;
            mem_va_history_info(&rec_backlog);
            CHECK(va_stream_wait_drained(rec_backlog.newest_seq));
            for (u64 i = 0; i != 10; i++) {
                CHECK(mem_audit_register_range(rec_block, PAGE, MEM_AUDIT_D3D_HEAP));
                CHECK(mem_audit_unregister_range(rec_block));
            }
            MemVaHistoryInfo rec_mid;
            mem_va_history_info(&rec_mid);
            CHECK(va_stream_wait_drained(rec_mid.newest_seq));
            mem_va_history_stream_stop();
            FILE* rf = fopen(rec_path, "ab");
            CHECK(rf != nullptr);
            if (rf) {
                fputs("9999999,1,1,0x1,0x1,virtual,reserve,0x0-PARTIALGARBAGE\n"
                      "# va-history-chunk first_seq=9999999 last_seq=9999999 rows=1 holes=0 ",
                      rf);
                fclose(rf);
            }
            CHECK(mem_va_history_stream_start(rec_path));
            for (u64 i = 0; i != 10; i++) {
                CHECK(mem_audit_register_range(rec_block, PAGE, MEM_AUDIT_D3D_HEAP));
                CHECK(mem_audit_unregister_range(rec_block));
            }
            MemVaHistoryInfo rec_resumed;
            mem_va_history_info(&rec_resumed);
            CHECK(va_stream_wait_drained(rec_resumed.newest_seq));
            mem_va_history_stream_stop();
            MemVaHistoryInfo rec_stalled_base;
            mem_va_history_info(&rec_stalled_base);
            // Stall with the streamer stopped: more than a full ring of events appends, so the
            // first few unstreamed seqs are overwritten before the streamer ever resumes.
            for (u64 i = 0; i != MEM_VA_HISTORY_CAPACITY / 2 + 4; i++) {
                CHECK(mem_audit_register_range(rec_block, PAGE, MEM_AUDIT_D3D_HEAP));
                CHECK(mem_audit_unregister_range(rec_block));
            }
            CHECK(mem_va_history_stream_start(rec_path));
            MemVaHistoryInfo rec_end_target;
            mem_va_history_info(&rec_end_target);
            CHECK(va_stream_wait_drained(rec_end_target.newest_seq));
            mem_va_history_stream_stop();
            MemVaHistoryInfo rec_final;
            mem_va_history_info(&rec_final);
            FILE* vf = fopen(rec_path, "rb");
            CHECK(vf != nullptr);
            bool saw_garbage = false, saw_end = false, monotonic = true;
            u64 chunk_holes = 0, prev_seq = 0, last_seq = 0, file_rows = 0;
            if (vf) {
                char fline[1024];
                while (fgets(fline, sizeof(fline), vf) != nullptr) {
                    if (strstr(fline, "PARTIALGARBAGE") != nullptr)
                        saw_garbage = true;
                    if (fline[0] == '#') {
                        if (strncmp(fline, "# va-history-chunk ", 19) == 0 &&
                            strstr(fline, "complete=1") != nullptr) {
                            u64 h = 0;
                            if (va_meta_u64(fline, "holes=", &h))
                                chunk_holes += h;
                        }
                        if (strstr(fline, "stream_complete=1") != nullptr)
                            saw_end = true;
                        continue;
                    }
                    if (fline[0] == 's')
                        continue;
                    u64 seq = strtoull(fline, nullptr, 10);
                    if (seq != 0) {
                        if (prev_seq >= seq)
                            monotonic = false;
                        prev_seq = seq;
                        last_seq = seq;
                        file_rows++;
                    }
                }
                fclose(vf);
            }
            CHECK(!saw_garbage); // torn tail truncated away on restart, never re-emitted
            CHECK(saw_end && monotonic);
            CHECK(chunk_holes >= 8); // stall-overwritten seqs counted in chunk holes
            CHECK(last_seq == rec_final.streamed_seq);
            CHECK(file_rows >= 8);
            remove(rec_path);
            VirtualFree(rec_block, 0, MEM_RELEASE);
        }
    }
    // Concurrent producers: four writer threads race appends on the ring (exercising the
    // per-slot try-lock and stale-publisher abort) while the streamer persists. Every row
    // past the pre-test seq must pair its writer block base with that block's exact size,
    // seqs must strictly increase, and rows + chunk holes must account for the whole span.
    {
        CreateDirectoryA("va_history_stream_test_dir", nullptr);
        const char* conc_path = "va_history_stream_test_dir/concurrent.csv";
        remove(conc_path);
        void* conc_blocks[4] = {nullptr, nullptr, nullptr, nullptr};
        const u64 conc_sizes[4] = {PAGE, 2 * PAGE, 3 * PAGE, 5 * PAGE};
        for (u32 b = 0; b != 4; b++) {
            conc_blocks[b] = VirtualAlloc(nullptr, conc_sizes[b], MEM_COMMIT, PAGE_READWRITE);
            CHECK(conc_blocks[b] != nullptr);
        }
        bool conc_ok = conc_blocks[0] && conc_blocks[1] && conc_blocks[2] && conc_blocks[3];
        if (conc_ok) {
            MemVaHistoryInfo conc_before;
            mem_va_history_info(&conc_before);
            CHECK(mem_va_history_stream_start(conc_path));
            CHECK(va_stream_wait_drained(conc_before.newest_seq));
            VaConcurrentWriter* writers[4] = {nullptr, nullptr, nullptr, nullptr};
            HANDLE writer_threads[4] = {nullptr, nullptr, nullptr, nullptr};
            for (u32 b = 0; b != 4; b++) {
                writers[b] = new VaConcurrentWriter();
                writers[b]->block = conc_blocks[b];
                writers[b]->size = conc_sizes[b];
                writers[b]->cycles = 5000;
                writers[b]->done = 0;
                writers[b]->failures = 0;
                writer_threads[b] = CreateThread(nullptr, 0, va_concurrent_writer, writers[b], 0, nullptr);
                CHECK(writer_threads[b] != nullptr);
            }
            bool conc_finished = true;
            for (u32 b = 0; b != 4; b++) {
                if (writer_threads[b]) {
                    bool done_b = WaitForSingleObject(writer_threads[b], 120000) == WAIT_OBJECT_0;
                    CHECK(done_b);
                    conc_finished = conc_finished && done_b;
                    CloseHandle(writer_threads[b]);
                    writer_threads[b] = nullptr;
                }
            }
            MemVaHistoryInfo conc_end;
            mem_va_history_info(&conc_end);
            CHECK(va_stream_wait_drained(conc_end.newest_seq));
            mem_va_history_stream_stop();
            MemVaHistoryInfo conc_final;
            mem_va_history_info(&conc_final);
            for (u32 b = 0; b != 4; b++) {
                if (writers[b]) {
                    if (conc_finished) {
                        CHECK(writers[b]->failures == 0);
                        delete writers[b];
                    }
                    // else intentionally leaked with its block: writer may still touch both.
                    writers[b] = nullptr;
                }
            }
            FILE* cf = fopen(conc_path, "rb");
            CHECK(cf != nullptr);
            u64 conc_rows = 0, conc_holes = 0, conc_prev = 0, conc_last = 0;
            bool conc_mono = true, conc_rows_ok = true;
            if (cf) {
                char fline[1024];
                while (fgets(fline, sizeof(fline), cf) != nullptr) {
                    if (fline[0] == '#') {
                        if (strncmp(fline, "# va-history-chunk ", 19) == 0 &&
                            strstr(fline, "complete=1") != nullptr) {
                            u64 h = 0;
                            if (va_meta_u64(fline, "holes=", &h))
                                conc_holes += h;
                        }
                        continue;
                    }
                    if (fline[0] == 's')
                        continue;
                    u64 seq = strtoull(fline, nullptr, 10);
                    if (seq == 0)
                        continue;
                    if (conc_prev >= seq)
                        conc_mono = false;
                    conc_prev = seq;
                    conc_last = seq;
                    conc_rows++;
                    if (seq > conc_before.newest_seq) {
                        u64 rbase = 0, rsize = 0;
                        const char* comma = strchr(fline, ',');
                        const char* pbase = comma ? strstr(comma, ",0x") : nullptr;
                        bool paired = false;
                        if (pbase) {
                            rbase = strtoull(pbase + 1, nullptr, 0);
                            const char* pnext = strchr(pbase + 1, ',');
                            if (pnext) {
                                rsize = strtoull(pnext + 1, nullptr, 0);
                                for (u32 b = 0; b != 4; b++)
                                    if (rbase == (u64)conc_blocks[b] && rsize == conc_sizes[b])
                                        paired = true;
                            }
                        }
                        if (!paired)
                            conc_rows_ok = false;
                    }
                }
                fclose(cf);
            }
            u64 conc_first = conc_before.oldest_seq != 0 ? conc_before.oldest_seq : 1;
            CHECK(conc_mono && conc_rows_ok);
            CHECK(conc_last >= conc_first && conc_final.streamed_seq >= conc_last);
            CHECK(conc_rows + conc_holes == conc_final.streamed_seq - conc_first + 1);
            remove(conc_path);
            RemoveDirectoryA("va_history_stream_test_dir");
            for (u32 b = 0; b != 4; b++)
                if (conc_finished && conc_blocks[b])
                    VirtualFree(conc_blocks[b], 0, MEM_RELEASE);
        }
    }
    // Ring wrap (last, on purpose: it floods the history for later tests, which never look up).
    void* wrap_block = VirtualAlloc(nullptr, PAGE, MEM_COMMIT, PAGE_READWRITE);
    CHECK(wrap_block != nullptr);
    if (!wrap_block)
        return;
    for (u64 i = 0; i < MEM_VA_HISTORY_CAPACITY / 2 + 32; i++) {
        CHECK(mem_audit_register_range(wrap_block, PAGE, MEM_AUDIT_D3D_HEAP));
        CHECK(mem_audit_unregister_range(wrap_block));
    }
    MemVaHistoryInfo info;
    mem_va_history_info(&info);
    CHECK(info.truncated && info.events_appended > MEM_VA_HISTORY_CAPACITY && info.oldest_seq > 1);
    CHECK(!mem_va_history_lookup(wrap_block, 1, &lk) && lk.status == MEM_VA_LOOKUP_TRUNCATED);
    CHECK(!mem_va_history_lookup(wrap_block, mem_va_history_time_now(), &lk) &&
          lk.status == MEM_VA_LOOKUP_NONE); // unregistered before the query instant
    VirtualFree(wrap_block, 0, MEM_RELEASE);

    // Concurrent wrap stress: while a writer wraps the ring several times over, every copied
    // event past the pre-writer seq must match the base/size/action its seq phase predicts, and
    // a release immediately following its reserve (consecutive retained seqs) must share its
    // generation. Holes from torn slots are fine; a hybrid old/new field mix is not.
    {
        void* blocks[3] = {nullptr, nullptr, nullptr};
        const u64 sizes[3] = {PAGE, 2 * PAGE, 4 * PAGE};
        for (u32 b = 0; b != 3; b++) {
            blocks[b] = VirtualAlloc(nullptr, sizes[b], MEM_COMMIT, PAGE_READWRITE);
            CHECK(blocks[b] != nullptr);
        }
        bool leak_blocks = false; // set only if the writer outlives its bounded wait (test already failed)
        if (blocks[0] && blocks[1] && blocks[2]) {
            MemVaHistoryInfo pre;
            mem_va_history_info(&pre);
            VaWrapWriter* w = new VaWrapWriter();
            memcpy(w->blocks, blocks, sizeof(blocks));
            memcpy(w->sizes, sizes, sizeof(sizes));
            w->cycles = MEM_VA_HISTORY_CAPACITY / 2; // 3 ring wraps of events
            HANDLE th = CreateThread(nullptr, 0, va_wrap_writer, w, 0, nullptr);
            CHECK(th != nullptr);
            u64 failures = 0, iterations = 0;
            if (th) {
                u64 start_ms = GetTickCount64();
                while (InterlockedAdd(&w->done, 0) == 0 || iterations / 10 == 0) { // until writer done and at least 10 copies
                    if (GetTickCount64() - start_ms > 120000) { // generous bound: writer normally finishes in well under a second
                        failures++;
                        break;
                    }
                    u64 n = mem_va_history_copy(g_va_events, MEM_VA_HISTORY_CAPACITY, nullptr);
                    u64 prev_seq = 0, prev_gen = 0;
                    for (u64 i = 0; i != n; i++) {
                        const MemVaEvent* ev = &g_va_events[i];
                        if (ev->seq > pre.newest_seq) {
                            u64 phase = (ev->seq - pre.newest_seq - 1) % 6;
                            u64 blk = phase / 2;
                            if (ev->base != (u64)blocks[blk] || ev->size != sizes[blk] ||
                                ev->category != MEM_VA_CAT_D3D_HEAP ||
                                ev->action != (phase % 2 == 0 ? MEM_VA_RESERVE : MEM_VA_RELEASE))
                                failures++;
                            if (phase % 2 == 1 && ev->seq == prev_seq + 1 && ev->generation != prev_gen)
                                failures++;
                        }
                        prev_seq = ev->seq;
                        prev_gen = ev->generation;
                    }
                    iterations++;
                    // Snapshot consistency under the same wrap race: every seq in the dump's
                    // snapshot span is emitted or counted as a hole (rows + holes == span), and
                    // the trailer's rows_emitted agrees with the returned count.
                    if (iterations % 4 == 3) {
                        VaMetaCapture meta = {};
                        u64 rows = mem_va_history_dump_csv(on_va_meta_line, &meta);
                        u64 snap_rows = 0, hole_count = 0, snap_oldest = 0, snap_newest = 0;
                        bool consistent =
                            va_meta_u64(meta.meta, "rows_emitted=", &snap_rows) && snap_rows == rows &&
                            va_meta_u64(meta.meta, "holes=", &hole_count) &&
                            va_meta_u64(meta.meta, "oldest_seq=", &snap_oldest) && snap_oldest != 0 &&
                            va_meta_u64(meta.meta, "newest_seq=", &snap_newest) &&
                            snap_newest - snap_oldest + 1 == rows + hole_count;
                        if (!consistent)
                            failures++;
                    }
                    if (failures != 0)
                        break;
                }
                bool writer_finished = WaitForSingleObject(th, 120000) == WAIT_OBJECT_0;
                if (!writer_finished)
                    failures++;
                CloseHandle(th);
                if (writer_finished) {
                    if (w->failures != 0)
                        failures++;
                    delete w;
                } else {
                    leak_blocks = true; // writer may still touch w and the blocks; leak both rather than free under it
                }
            } else {
                delete w;
            }
            CHECK(failures == 0);
            CHECK(iterations != 0);
        }
        for (u32 b = 0; b != 3; b++)
            if (!leak_blocks && blocks[b])
                VirtualFree(blocks[b], 0, MEM_RELEASE);
    }
}

// Fault audit classification: linear-view addresses are CHUNK, registered consumer ranges classify
// by their kind, everything else is OTHER; unregistering restores OTHER.
static void test_audit_classify() {
    CHECK(mem_audit_classify((const void*)mem_audit_classify) == MEM_AUDIT_OTHER);
    void* block = VirtualAlloc(nullptr, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE);
    CHECK(block != nullptr);
    if (!block)
        return;
    CHECK(mem_audit_register_range(block, 2 * PAGE, MEM_AUDIT_D3D_HEAP));
    CHECK(mem_audit_classify((u8*)block + PAGE) == MEM_AUDIT_D3D_HEAP);
    CHECK(mem_audit_classify((u8*)block + 2 * PAGE) == MEM_AUDIT_OTHER);
    CHECK(mem_audit_unregister_range(block));
    CHECK(mem_audit_classify(block) == MEM_AUDIT_OTHER);
    CHECK(mem_audit_register_range(block, PAGE, MEM_AUDIT_STAGING_RING));
    CHECK(mem_audit_classify(block) == MEM_AUDIT_STAGING_RING);
    CHECK(mem_audit_unregister_range(block));
    VirtualFree(block, 0, MEM_RELEASE);

    MemAddressLimits limits = {};
    u8* base = (u8*)mem_reserve_placeholder(2 * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    u64 pfn = 0;
    CHECK(mem_physical_alloc(1, &pfn));
    CHECK(mem_map_physical(base, 1, &pfn));
    MemAuditSnapshot before = {}, after = {};
    CHECK(mem_audit_snapshot(&before, true)); // drain: nothing below counts earlier noise
    ((volatile u8*)base)[0] = 1;              // backs the pending page through the VEH
    mem_add_write_listener(on_audit_write);
    mem_watch_writes(base, 2 * PAGE);
    ((volatile u8*)base)[0] = 2; // watched write: tracking claims it (TRACKED)
    mem_remove_write_listener(on_audit_write);
    CHECK(mem_audit_snapshot(&after, true));
    CHECK(after.outcome[0] >= 1); // pending-back (deliberate VEH fault above)
    CHECK(after.outcome[3] >= 1); // tracked (watched write above)
    CHECK(after.cat_handled[MEM_AUDIT_CHUNK] >= 2);
    u64 cat_total = 0, out_total = 0, cath_total = 0, outh_total = 0;
    for (u32 i = 0; i != MEM_AUDIT_CATEGORY_COUNT; i++) {
        cat_total += after.cat[i];
        cath_total += after.cat_handled[i];
    }
    for (u32 i = 0; i != 5; i++) {
        out_total += after.outcome[i];
        outh_total += after.outcome_handled[i];
    }
    CHECK(cat_total == out_total && cath_total == outh_total); // every note counts once in each
    void* linear = mem_physical_bound_ptr(pfn);
    CHECK(linear != nullptr);
    CHECK(mem_audit_classify(linear) == MEM_AUDIT_CHUNK);
    u32 chunk = 0;
    u64 off = 0;
    CHECK(mem_linear_location((const u8*)linear, &chunk, &off));
    CHECK(mem_audit_chunk_bound_pages(chunk) >= 1);
    CHECK(mem_audit_chunk_bound_peak_pages(chunk) >= mem_audit_chunk_bound_pages(chunk));
    u64 bound_sum = 0;
    for (u32 i = 0; i != mem_physical_chunk_count(); i++)
        bound_sum += mem_audit_chunk_bound_pages(i);
    CHECK(bound_sum == mem_physical_bound_pages());
    mem_audit_report_if_due(true); // exercises the gather + per-chunk rows (log level hides INFO here)
    CHECK(mem_release(base));
    mem_physical_free(1, &pfn);
    u64 bound_after = 0;
    for (u32 i = 0; i != mem_physical_chunk_count(); i++)
        bound_after += mem_audit_chunk_bound_pages(i);
    CHECK(bound_after + 1 == bound_sum);
}

// A placeholder range with every page state mixed in: mapped pages, a split-but-unmapped page and
// several unsplit runs. Releasing it must free all of it, with every release succeeding once.
static void test_placeholder_release() {
    const u64 pages = 16;
    MemAddressLimits limits = {};
    u8* base = (u8*)mem_reserve_placeholder(pages * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;

    u64 pfns[3];
    CHECK(mem_physical_alloc(3, pfns));
    void* vas[3] = {base + 3 * PAGE, base + 4 * PAGE, base + 10 * PAGE};
    CHECK(mem_map_physical_scatter(vas, 3, pfns));
    ((volatile u8*)vas[0])[0] = 1; // mapped and writable

    u64 unmap = MEM_INVALID_PFN;
    CHECK(mem_map_physical(base + 4 * PAGE, 1, &unmap)); // page 4: split, nothing mapped

    u32 errors = log_error_count();
    CHECK(mem_release(base));
    CHECK(log_error_count() == errors);
    CHECK(range_is_free(base, pages * PAGE));
    CHECK(!mem_is_tracked(base));
    mem_physical_free(3, pfns);
}

// A fully backed range owns its pages: releasing it returns them to the physical allocator.
static void test_backed_release() {
    MemAddressLimits limits = {};
    u64 used = mem_physical_used_pages();
    u8* base = (u8*)mem_alloc_physical_backed(8 * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    CHECK(mem_physical_used_pages() == used + 8);
    base[0] = 1;
    base[8 * PAGE - 1] = 1;

    u32 errors = log_error_count();
    CHECK(mem_release(base));
    CHECK(log_error_count() == errors);
    CHECK(range_is_free(base, 8 * PAGE));
    CHECK(mem_physical_used_pages() == used);

    // So does a range only reserved at first, once it is told to.
    base = (u8*)mem_reserve_placeholder(8 * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    u64 pfn;
    mem_set_range_owns_pages(base + PAGE);
    CHECK(mem_physical_alloc(1, &pfn));
    CHECK(mem_map_physical(base + 2 * PAGE, 1, &pfn));
    CHECK(mem_release(base));
    CHECK(mem_physical_used_pages() == used);
}

// Recycled frames come back zeroed and with a new lifetime generation. With every other frame taken,
// the reallocation has to return the frame that was just freed.
static void test_frames_zeroed_on_reuse() {
    CHECK(mem_physical_generation(0) == 0); // frame 0 is never allocated
    u64 count = mem_physical_total_pages() - mem_physical_used_pages();
    u64* all = (u64*)VirtualAlloc(nullptr, count * sizeof(u64), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    CHECK(mem_physical_alloc(count, all));
    u64 victim = all[count / 2];
    u32 gen = mem_physical_generation(victim);
    CHECK(gen != 0);
    // Binding the frame (first touch) is not a new allocation lifetime.
    mem_physical_ptr(victim)[123] = 0xAB;
    CHECK(mem_physical_generation(victim) == gen);
    mem_physical_free(1, &victim);
    CHECK(mem_physical_generation(victim) == 0); // unallocated: no lifetime to validate

    u64 again;
    CHECK(mem_physical_alloc(1, &again));
    CHECK(again == victim);
    CHECK(mem_physical_ptr(again)[123] == 0);
    // The same ID, a different lifetime: a shadow naming the old (pfn, generation) cannot validate
    // (the pair is what is unique; the generation alone names no frame).
    CHECK(mem_physical_generation(again) != 0 && mem_physical_generation(again) != gen);

    all[count / 2] = again;
    mem_physical_free(count, all);
    VirtualFree(all, 0, MEM_RELEASE);
}

// Scaled microbench of the backing-identity validation lookup (the shared-lock read a stale-shadow
// check makes). Not a pass/fail threshold: prints bytes/frame and ns per lookup for the report.
static void test_frame_lifetime_generation_bench() {
    u64 pfn;
    CHECK(mem_physical_alloc(1, &pfn));
    u32 gen = mem_physical_generation(pfn);
    const u32 n = 200000;
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    u32 ok = 0;
    for (u32 i = 0; i < n; i++)
        ok += mem_physical_generation(pfn) == gen;
    QueryPerformanceCounter(&t1);
    CHECK(ok == n);
    double ns = (double)(t1.QuadPart - t0.QuadPart) * 1e9 / (double)freq.QuadPart / n;
    u64 bytes = mem_physical_total_pages() * sizeof(u32);
    printf("frame lifetime generation: %llu bytes table (%llu B/frame, %llu KiB), %.1f ns per validation\n",
           (unsigned long long)bytes, (unsigned long long)(bytes / mem_physical_total_pages()),
           (unsigned long long)(bytes >> 10), ns);
    mem_physical_free(1, &pfn);
}

// Writes a recognizable value into each frame through the linear view.
static void tag_frames(const u64* pfns, u32 count) {
    for (u32 i = 0; i < count; i++)
        *(volatile u64*)mem_physical_ptr(pfns[i]) = 0x5100000000ull + pfns[i];
}

static bool shows_frame(const u8* va, u64 pfn) {
    return *(const volatile u64*)va == 0x5100000000ull + pfn;
}

// The allocation (view or placeholder) that contains `va`, and its size.
static void query_allocation(const u8* va, void** allocation_base, u64* size, u32* state) {
    MEMORY_BASIC_INFORMATION mbi;
    VirtualQuery(va, &mbi, sizeof(mbi));
    *allocation_base = mbi.AllocationBase;
    *size = mbi.RegionSize;
    *state = mbi.State;
}

static void test_runs_and_remaps() {
    const u32 pages = 32;
    MemAddressLimits limits = {};
    u8* base = (u8*)mem_reserve_placeholder(pages * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;

    // Frames come from a fresh area of physical memory, so they are consecutive (page numbers count
    // 4 KiB units, so consecutive frames are 16 apart).
    u64 run[8];
    CHECK(mem_physical_alloc(8, run));
    for (u32 i = 1; i < 8; i++)
        CHECK(run[i] == run[0] + ((u64)i << MEM_PAGE_NUMBER_SHIFT));
    u64 other[2];
    CHECK(mem_physical_alloc(2, other));
    tag_frames(run, 8);
    tag_frames(other, 2);
    u32 errors = log_error_count();

    // A run of consecutive frames is one view, once backed.
    CHECK(mem_map_physical(base + 4 * PAGE, 8, run));
    mem_prepare(base + 4 * PAGE, 8 * PAGE);
    void* alloc;
    u64 size;
    u32 state;
    query_allocation(base + 4 * PAGE, &alloc, &size, &state);
    CHECK(alloc == base + 4 * PAGE);
    CHECK(size == 8 * PAGE);
    for (u32 i = 0; i < 8; i++)
        CHECK(shows_frame(base + (4 + i) * PAGE, run[i]));
    // The run is one block, seen through the linear view.
    MemBlock block;
    CHECK(mem_backing_block(base + 6 * PAGE + 100, &block));
    CHECK(block.base == base + 4 * PAGE && block.size == 8 * PAGE && block.host == mem_physical_ptr(run[0]));
    CHECK(!mem_backing_block(base + 3 * PAGE, &block)); // page 3 isn't mapped

    // Remapping one page in the middle splits the view; every page still shows the right frame.
    u32 notified = g_notifications;
    CHECK(mem_map_physical(base + 7 * PAGE, 1, &other[0]));
    CHECK(g_notifications == notified + 1);
    CHECK(g_last_notified == base + 7 * PAGE);
    for (u32 i = 0; i < 8; i++)
        CHECK(shows_frame(base + (4 + i) * PAGE, i == 3 ? other[0] : run[i]));
    query_allocation(base + 4 * PAGE, &alloc, &size, &state);
    CHECK(size == 3 * PAGE);
    // Mapping the frames that are there again changes nothing: no notification, the views stay.
    u64 again[8] = {run[0], run[1], run[2], other[0], run[4], run[5], run[6], run[7]};
    notified = g_notifications;
    CHECK(mem_map_physical(base + 4 * PAGE, 8, again));
    CHECK(g_notifications == notified);
    query_allocation(base + 4 * PAGE, &alloc, &size, &state);
    CHECK(alloc == base + 4 * PAGE && size == 3 * PAGE);
    // A span where one page changes notifies that page alone (here: back to the run, then away again).
    again[3] = run[3];
    CHECK(mem_map_physical(base + 4 * PAGE, 8, again));
    CHECK(g_notifications == notified + 1 && g_last_notified == base + 7 * PAGE);
    again[3] = other[0];
    void* again_vas[8];
    for (u32 i = 0; i < 8; i++)
        again_vas[i] = base + (4 + i) * PAGE;
    CHECK(mem_map_physical_scatter(again_vas, 8, again));
    CHECK(g_notifications == notified + 2 && g_last_notified == base + 7 * PAGE);
    for (u32 i = 0; i < 8; i++)
        CHECK(shows_frame(base + (4 + i) * PAGE, i == 3 ? other[0] : run[i]));
    // The frames are no longer consecutive at page 7: three blocks.
    CHECK(mem_backing_block(base + 5 * PAGE, &block));
    CHECK(block.base == base + 4 * PAGE && block.size == 3 * PAGE && block.host == mem_physical_ptr(run[0]));
    CHECK(mem_backing_block(base + 7 * PAGE, &block));
    CHECK(block.base == base + 7 * PAGE && block.size == PAGE && block.host == mem_physical_ptr(other[0]));
    CHECK(mem_backing_block(base + 11 * PAGE, &block));
    CHECK(block.base == base + 8 * PAGE && block.size == 4 * PAGE && block.host == mem_physical_ptr(run[4]));

    // Pages all over in one call: listeners hear of all of them at once. A page named twice ends up with
    // the last frame, also when that is the one it had.
    void* apart_vas[4] = {base + 5 * PAGE, base + 7 * PAGE, base + 9 * PAGE, base + 7 * PAGE};
    u64 apart[4] = {MEM_INVALID_PFN, MEM_INVALID_PFN, MEM_INVALID_PFN, other[0]};
    notified = g_notifications;
    u32 notified_calls = g_notified_calls;
    CHECK(mem_map_physical_scatter(apart_vas, 4, apart));
    CHECK(g_notifications == notified + 4 && g_notified_calls == notified_calls + 1);
    CHECK(!mem_backing_block(base + 5 * PAGE, &block) && !mem_backing_block(base + 9 * PAGE, &block));
    CHECK(shows_frame(base + 7 * PAGE, other[0]));
    CHECK(mem_map_physical_scatter(again_vas, 8, again));
    for (u32 i = 0; i < 8; i++)
        CHECK(shows_frame(base + (4 + i) * PAGE, i == 3 ? other[0] : run[i]));

    // Separately mapped views whose frames continue the sequence form one block; a view whose
    // frames don't starts a new one. Mapping a frame also mapped elsewhere (an alias) notifies only
    // the alias's address: listeners such as the acceleration-structure one must not hear about the
    // address that keeps showing the frame.
    notified = g_notifications;
    CHECK(mem_map_physical(base + 12 * PAGE, 2, &run[0]));
    CHECK(g_notifications == notified + 1 && g_last_notified == base + 12 * PAGE);
    CHECK(mem_map_physical(base + 14 * PAGE, 1, &run[2]));
    mem_prepare(base + 12 * PAGE, 3 * PAGE);
    CHECK(mem_backing_block(base + 14 * PAGE, &block));
    CHECK(block.base == base + 12 * PAGE && block.size == 3 * PAGE && block.host == mem_physical_ptr(run[0]));
    CHECK(mem_backing_block(base + 11 * PAGE, &block) && block.base == base + 8 * PAGE); // run[7], run[0]: no
    u64 invalid3[3] = {MEM_INVALID_PFN, MEM_INVALID_PFN, MEM_INVALID_PFN};
    CHECK(mem_map_physical(base + 12 * PAGE, 3, invalid3));

    // Aliasing: the same frame at a second address, writes visible through both.
    CHECK(mem_map_physical(base + 20 * PAGE, 1, &other[0]));
    ((volatile u8*)base)[20 * PAGE + 100] = 0x77;
    CHECK(((volatile u8*)base)[7 * PAGE + 100] == 0x77);

    // Unmapping returns a page to a placeholder.
    u64 invalid = MEM_INVALID_PFN;
    CHECK(mem_map_physical(base + 5 * PAGE, 1, &invalid));
    query_allocation(base + 5 * PAGE, &alloc, &size, &state);
    CHECK(state == MEM_RESERVE);
    CHECK(shows_frame(base + 4 * PAGE, run[0]));
    CHECK(shows_frame(base + 6 * PAGE, run[2]));

    // Scatter: non-consecutive addresses.
    void* vas[3] = {base + 0 * PAGE, base + 30 * PAGE, base + 31 * PAGE};
    u64 scatter[3] = {other[1], run[6], run[7]};
    CHECK(mem_map_physical_scatter(vas, 3, scatter));
    CHECK(shows_frame(base, other[1]));
    CHECK(shows_frame(base + 30 * PAGE, run[6]));
    CHECK(shows_frame(base + 31 * PAGE, run[7]));

    // Mapping a frame that isn't allocated is refused and changes nothing.
    u64 bogus = mem_physical_total_pages() - 1;
    CHECK(!mem_map_physical(base + 4 * PAGE, 1, &bogus));
    CHECK(shows_frame(base + 4 * PAGE, run[0]));
    CHECK(!mem_map_physical(base + 31 * PAGE, 2, run)); // runs past the range
    errors += 2;                                        // both refusals are logged

    CHECK(log_error_count() == errors);
    CHECK(mem_release(base));
    CHECK(log_error_count() == errors);
    CHECK(range_is_free(base, pages * PAGE));
    mem_physical_free(8, run);
    mem_physical_free(2, other);
}

// Titles allocate page frames first and map slices of them later, not necessarily in address order.
// Frames are placed in memory when first mapped, following the range's layout, so the whole range
// still ends up as one block the GPU can see.
static void test_out_of_order_slices_form_one_block() {
    const u32 pages = 40;
    MemAddressLimits limits = {};
    u8* base = (u8*)mem_reserve_placeholder(pages * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    u64 ids[pages];
    CHECK(mem_physical_alloc(pages, ids));
    CHECK(mem_map_physical(base + 20 * PAGE, 10, &ids[0]));
    CHECK(mem_map_physical(base + 30 * PAGE, 10, &ids[10]));
    CHECK(mem_map_physical(base + 0 * PAGE, 10, &ids[20]));
    CHECK(mem_map_physical(base + 10 * PAGE, 10, &ids[30]));

    MemBlock block;
    mem_prepare(base, pages * PAGE);
    CHECK(mem_backing_block(base + 25 * PAGE, &block));
    CHECK(block.base == base && block.size == pages * PAGE);
    base[3 * PAGE + 5] = 0x42; // ids[23], seen through the linear view
    CHECK(mem_physical_ptr(ids[23])[5] == 0x42);
    CHECK(block.host + 3 * PAGE == mem_physical_ptr(ids[23]));

    CHECK(mem_release(base));
    mem_physical_free(pages, ids);
}

// Mapped frames stay placeholders until touched; a CPU access backs them transparently, and
// mem_prepare backs them for those that can't fault (the GPU, kernel I/O).
static void test_lazy_backing() {
    const u32 pages = 8;
    MemAddressLimits limits = {};
    u8* base = (u8*)mem_reserve_placeholder(pages * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    u64 frames[pages];
    CHECK(mem_physical_alloc(pages, frames));
    tag_frames(frames, pages);
    CHECK(mem_map_physical(base, pages, frames));

    void* alloc;
    u64 size;
    u32 state;
    query_allocation(base, &alloc, &size, &state);
    CHECK(state == MEM_RESERVE); // pending
    MemBlock block;
    CHECK(!mem_backing_block(base, &block));
    CHECK(shows_frame(base + 5 * PAGE, frames[5])); // the access backs the pages and retries
    query_allocation(base, &alloc, &size, &state);
    CHECK(state == MEM_COMMIT);

    // Remapped pages are pending again; mem_prepare backs them.
    CHECK(mem_map_physical(base + 2 * PAGE, 2, &frames[6]));
    query_allocation(base + 2 * PAGE, &alloc, &size, &state);
    CHECK(state == MEM_RESERVE);
    mem_prepare(base + 2 * PAGE, 2 * PAGE);
    CHECK(mem_backing_block(base + 2 * PAGE, &block));
    CHECK(shows_frame(base + 3 * PAGE, frames[7]));

    // Page number 0 is how titles release a slot: it unmaps.
    u64 none = 0;
    u32 errors = log_error_count();
    CHECK(mem_map_physical(base + 3 * PAGE, 1, &none));
    CHECK(log_error_count() == errors);
    mem_prepare(base + 3 * PAGE, PAGE);
    query_allocation(base + 3 * PAGE, &alloc, &size, &state);
    CHECK(state == MEM_RESERVE);

    CHECK(mem_release(base));
    CHECK(range_is_free(base, pages * PAGE));
    mem_physical_free(pages, frames);
}

// Pages showing frames nothing has written are pending until touched; asking doesn't back them.
static void test_pending_pages() {
    const u32 pages = 4;
    MemAddressLimits limits = {};
    u8* base = (u8*)mem_reserve_placeholder(pages * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    CHECK(!mem_any_pending(base, pages * PAGE)); // nothing mapped
    u64 frames[pages];
    CHECK(mem_physical_alloc(pages, frames));
    CHECK(mem_map_physical(base, pages, frames));
    CHECK(mem_any_pending(base, pages * PAGE));
    CHECK(mem_any_pending(base + 3 * PAGE, PAGE));
    CHECK(mem_physical_bound_pages_at(base, pages * PAGE) == 0);
    mem_prepare(base, PAGE); // backs the slice: every page here
    CHECK(!mem_any_pending(base, pages * PAGE));
    CHECK(mem_physical_bound_pages_at(base, pages * PAGE) == pages);
    // A frame written through one address and shown at another has data there, though that page waits
    // for its first touch: it isn't read as zeros.
    base[5] = 42;
    CHECK(mem_map_physical(base + PAGE, 1, &frames[0]));
    CHECK(!mem_any_pending(base, pages * PAGE));
    CHECK(base[PAGE + 5] == 42);
    // A frame nothing has written, mapped over a backed page, is pending.
    u64 fresh;
    CHECK(mem_physical_alloc(1, &fresh));
    CHECK(mem_map_physical(base + 2 * PAGE, 1, &fresh));
    CHECK(mem_any_pending(base, pages * PAGE));
    CHECK(mem_any_pending(base + 2 * PAGE, PAGE));
    CHECK(!mem_any_pending(base + 3 * PAGE, PAGE));
    CHECK(mem_release(base));
    mem_physical_free(1, &fresh);
    mem_physical_free(pages, frames);
}

// Large commits are reserved and committed as they're touched, a granule at a time.
static void test_lazy_commit() {
    MemAddressLimits limits = {};
    const u64 size = MiB(64);
    u8* base = (u8*)mem_alloc_virtual(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits, 0, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    void* alloc;
    u64 region;
    u32 state;
    query_allocation(base + MiB(40), &alloc, &region, &state);
    CHECK(state == MEM_RESERVE);
    base[MiB(40) + 12] = 7; // faults, gets committed, retries
    CHECK(base[MiB(40) + 12] == 7);
    query_allocation(base + MiB(40), &alloc, &region, &state);
    CHECK(state == MEM_COMMIT);
    query_allocation(base + MiB(20), &alloc, &region, &state);
    CHECK(state == MEM_RESERVE); // untouched parts stay reserved
    mem_prepare(base + MiB(20), 16);
    query_allocation(base + MiB(20), &alloc, &region, &state);
    CHECK(state == MEM_COMMIT);
    CHECK(mem_release(base));
    CHECK(range_is_free(base, size));
}

static const u8* s_released_base;
static const u8* s_released_host;
static u32 s_released_state;
static bool s_released_known;

static void on_range_released(const MemChange* changes, u32) {
    const u8* base = changes[0].base;
    if (base != s_released_base)
        return;
    void* alloc;
    u64 region;
    query_allocation(s_released_host, &alloc, &region, &s_released_state);
    MemRange r;
    s_released_known = mem_query_range(base, &r);
}

// Uploads on other threads read a range through our view until the listeners let go of it: they are told
// once the range is no longer known, and before its memory goes.
static void test_release_after_listeners() {
    MemAddressLimits limits = {};
    u8* base = (u8*)mem_alloc_virtual(nullptr, MiB(4), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                      MEM_RANGE_GPU, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    base[5] = 42;
    s_released_host = mem_backing_host_ptr(base, PAGE, true);
    CHECK(s_released_host && s_released_host != base);
    s_released_base = base;
    mem_add_mapping_listener(on_range_released);
    CHECK(mem_release(base));
    CHECK(s_released_state == MEM_COMMIT && !s_released_known);
    void* alloc;
    u64 region;
    u32 state;
    query_allocation(s_released_host, &alloc, &region, &state);
    CHECK(state == MEM_FREE);
    CHECK(range_is_free(base, MiB(4)));
    s_released_base = nullptr;
}

// GPU-visible ranges are sections: the title's view commits as it is touched, the backing block is our
// own view of the same memory, and the title's pages can be protected (nothing locks them).
static void test_gpu_section_ranges() {
    MemAddressLimits limits = {};
    const u64 size = MiB(64);
    u8* base = (u8*)mem_alloc_virtual(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                      MEM_RANGE_GPU, 0);
    CHECK(base != nullptr);
    if (!base)
        return;
    MemRange r;
    CHECK(mem_query_range(base, &r) && (r.flags & MEM_RANGE_SECTION) && (r.flags & MEM_RANGE_LAZY));
    void* alloc;
    u64 region;
    u32 state;
    query_allocation(base + MiB(20), &alloc, &region, &state);
    CHECK(state == MEM_RESERVE); // lazily committed
    base[MiB(20) + 5] = 42;      // faults, gets committed, retries
    query_allocation(base + MiB(20), &alloc, &region, &state);
    CHECK(state == MEM_COMMIT);
    MemBlock block;
    CHECK(mem_backing_block(base + MiB(20), &block));
    CHECK(block.base == base && block.size == size && block.host != base);
    CHECK(block.host && block.host[MiB(20) + 5] == 42); // the same memory
    DWORD old;
    CHECK(VirtualProtect(base + MiB(20), 4096, PAGE_READONLY, &old) && old == PAGE_READWRITE);
    CHECK(VirtualProtect(base + MiB(20), 4096, PAGE_READWRITE, &old));
    // Committing inside a reserved section range uses the range's protection.
    u8* reserved =
        (u8*)mem_alloc_virtual(nullptr, MiB(4), MEM_RESERVE, PAGE_READWRITE, limits, MEM_RANGE_GPU, 0);
    CHECK(reserved != nullptr);
    if (reserved) {
        CHECK(mem_alloc_virtual(reserved + MiB(1), MiB(1), MEM_COMMIT, PAGE_READWRITE | PAGE_WRITECOMBINE,
                                limits, MEM_RANGE_GPU, 0) == reserved + MiB(1));
        reserved[MiB(1) + 7] = 1;
        CHECK(mem_release(reserved));
    }
    CHECK(mem_release(base));
    CHECK(range_is_free(base, size));
}

static volatile u32 g_protection_reports = 0;
static const u8* volatile g_protection_base = nullptr;
static volatile u64 g_protection_size = 0;

static void on_gpu_protection(const u8* base, u64 size) {
    g_protection_reports = g_protection_reports + 1;
    g_protection_base = base;
    g_protection_size = size;
}

// Opening a GPU heap over memory reads and writes back the first byte of every page.
static void write_back_page_starts(void* context) {
    volatile u8* view = *(u8**)context;
    for (u32 round = 0; round < 50; round++)
        for (u64 at = 0; at < MiB(1); at += 4096)
            view[at] = view[at];
}

static DWORD WINAPI store_page_starts(void* context) {
    volatile u32* p = *(volatile u32**)context;
    volatile long* stop = ((volatile long**)context)[1];
    for (u32 value = 1; !*stop; value++) {
        for (u64 at = 0; at < MiB(1) / 4; at += 1024) {
            if (value > 1 && p[at] != value - 1)
                return 1; // the store before was undone
            p[at] = value;
        }
    }
    return 0;
}

static void test_writes_held() {
    MemAddressLimits limits = {0x180000000ull, 0x5FFFFFFFFFull, 0};
    u8* p = (u8*)mem_alloc_virtual(nullptr, MiB(1), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                   MEM_RANGE_GPU, 0);
    CHECK(p != nullptr);
    if (!p)
        return;
    u8* host = mem_backing_host_ptr(p, MiB(1), false);
    CHECK(host && host != p);
    auto mark = [](void* context) { *(bool*)context = true; };
    bool opened = false;
    HANDLE done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    MemSpan destination = {(u64)p + 4096, 1};
    mem_expect_device_writes(done, &destination, 1);
    CHECK(!mem_with_writes_held(p, MiB(1), mark, &opened) && !opened);
    p[4096] = 3;
    SetEvent(done);
    mem_poll_device_writes();
    CHECK(mem_with_writes_held(p, MiB(1), mark, &opened) && opened);

    // A hole after a writable region must cancel the open and undo the partial hold.
    u8* partial = (u8*)VirtualAlloc(nullptr, 2 * PAGE, MEM_RESERVE, PAGE_READWRITE);
    CHECK(partial && VirtualAlloc(partial, PAGE, MEM_COMMIT, PAGE_READWRITE) == partial);
    if (partial) {
        opened = false;
        CHECK(!mem_with_writes_held(partial, 2 * PAGE, mark, &opened) && !opened);
        MEMORY_BASIC_INFORMATION mbi;
        CHECK(VirtualQuery(partial, &mbi, sizeof(mbi)) && mbi.Protect == PAGE_READWRITE);
        VirtualFree(partial, 0, MEM_RELEASE);
    }

    volatile long stop = 0;
    void* context[2] = {p, (void*)&stop};
    HANDLE thread = CreateThread(nullptr, 0, store_page_starts, context, 0, nullptr);
    for (u32 i = 0; i < 50 && host; i++)
        CHECK(mem_with_writes_held(p, MiB(1), write_back_page_starts, &host));
    stop = 1;
    WaitForSingleObject(thread, INFINITE);
    DWORD undone = 1;
    CHECK(GetExitCodeThread(thread, &undone) && !undone);
    CloseHandle(thread);
    p[0] = 7; // writable again
    CHECK(host && host[0] == 7);
    CHECK(mem_release(p));
}

// GPU protection per page: pieces record read-only or writable, clipped to their range; a change is
// reported only where the GPU may have reached the pages already (frames mapped in a placeholder range, any
// page of other ranges); a slot reused after a release starts with nothing recorded.
static void test_gpu_protection() {
    mem_set_gpu_protection_listener(on_gpu_protection);
    MemAddressLimits limits = {};
    u8* a = (u8*)mem_reserve_placeholder(8 * PAGE, limits, MEM_RANGE_GPU, PAGE_READWRITE, 0);
    CHECK(a != nullptr);
    if (!a)
        return;
    MemRange r;
    CHECK(mem_query_range(a, &r) && !(r.flags & MEM_RANGE_GPU_READ_ONLY));
    CHECK(!mem_gpu_read_only(a + 2 * PAGE));
    // A piece made read-only before frames are mapped into it: recorded, not reported.
    u32 reports = g_protection_reports;
    mem_set_gpu_protection(a + 2 * PAGE, 2 * PAGE, true);
    CHECK(g_protection_reports == reports);
    CHECK(mem_query_range(a, &r) && (r.flags & MEM_RANGE_GPU_READ_ONLY));
    CHECK(!mem_gpu_read_only(a + PAGE) && mem_gpu_read_only(a + 2 * PAGE) &&
          mem_gpu_read_only(a + 3 * PAGE + 5));
    CHECK(!mem_gpu_read_only(a + 4 * PAGE));
    // Frames mapped there: a change is reported, over the pages that changed.
    u64 pfn;
    CHECK(mem_physical_alloc(1, &pfn));
    CHECK(mem_map_physical(a + 3 * PAGE, 1, &pfn));
    mem_set_gpu_protection(a + 2 * PAGE, 3 * PAGE, false);
    CHECK(g_protection_reports == reports + 1 && g_protection_base == a + 2 * PAGE &&
          g_protection_size == 2 * PAGE);
    CHECK(!mem_gpu_read_only(a + 2 * PAGE) && !mem_gpu_read_only(a + 3 * PAGE));
    // Nothing changed: nothing reported. Past the range's end: clipped.
    mem_set_gpu_protection(a + 2 * PAGE, PAGE, false);
    mem_set_gpu_protection(a + 7 * PAGE, 4 * PAGE, true);
    CHECK(g_protection_reports == reports + 1 && mem_gpu_read_only(a + 7 * PAGE));
    // Read-only pieces cover only their whole pages (another piece may share the others), except the range's
    // last page; writable pieces every page they touch.
    mem_set_gpu_protection(a + 4 * PAGE + 0x1000, 2 * PAGE, true);
    CHECK(!mem_gpu_read_only(a + 4 * PAGE) && mem_gpu_read_only(a + 5 * PAGE) && !mem_gpu_read_only(a + 6 * PAGE));
    mem_set_gpu_protection(a + 6 * PAGE, 0x1000, true);
    CHECK(!mem_gpu_read_only(a + 6 * PAGE));
    mem_set_gpu_protection(a + 5 * PAGE + 0x1000, 0x1000, false);
    CHECK(!mem_gpu_read_only(a + 5 * PAGE));
    mem_set_gpu_protection(a + 7 * PAGE, PAGE, false);
    mem_set_gpu_protection(a + 7 * PAGE, 0x1000, true);
    CHECK(mem_gpu_read_only(a + 7 * PAGE) && g_protection_reports == reports + 1);
    u64 unmap = MEM_INVALID_PFN;
    CHECK(mem_map_physical(a + 3 * PAGE, 1, &unmap));
    mem_physical_free(1, &pfn);
    CHECK(mem_release(a));

    // Another range: any change is reported (its pages are there from the start).
    u8* b = (u8*)mem_alloc_virtual(nullptr, 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                   MEM_RANGE_GPU, 0);
    CHECK(b != nullptr);
    if (b) {
        CHECK(!mem_gpu_read_only(b));
        mem_set_gpu_protection(b, 4 * PAGE, true);
        CHECK(g_protection_reports == reports + 2 && g_protection_base == b && g_protection_size == 4 * PAGE);
        CHECK(mem_gpu_read_only(b + 3 * PAGE));
        CHECK(mem_release(b));
        // A range made in its place starts writable.
        u8* c = (u8*)mem_alloc_virtual(nullptr, 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                       MEM_RANGE_GPU, 0);
        CHECK(c != nullptr);
        if (c) {
            CHECK(!mem_gpu_read_only(c) && mem_query_range(c, &r) && !(r.flags & MEM_RANGE_GPU_READ_ONLY));
            CHECK(mem_release(c));
        }
    }
    mem_set_gpu_protection_listener(nullptr);
}

static volatile u32 g_write_reports = 0;
static volatile u64 g_write_base = 0, g_write_size = 0;

static volatile u32 g_dropped_reports; // watches ended by other memory mapped where they were

static void on_write(u64 base, u64 size, MemWriteKind kind) {
    if (kind == MEM_WATCH_DROPPED) {
        g_dropped_reports = g_dropped_reports + 1;
        return;
    }
    g_write_reports = g_write_reports + 1;
    g_write_base = base;
    g_write_size = size;
}

static bool page_writable(const void* p) {
    MEMORY_BASIC_INFORMATION mbi;
    return VirtualQuery(p, &mbi, sizeof(mbi)) && mbi.State == MEM_COMMIT &&
           (mbi.Protect & 0xFF) == PAGE_READWRITE;
}

// Write watches: reads pass and the first write reports the watched range, also through another
// address showing the same frames, and releases the pages at every address; watches survive views
// being remapped and pages being backed or committed, and end unreported when other frames are mapped
// at their range.
static void test_write_watches() {
    mem_add_write_listener(on_write);
    MemAddressLimits limits = {};
    u8* a = (u8*)mem_reserve_placeholder(4 * PAGE, limits, 0, PAGE_READWRITE, 0);
    u8* b = (u8*)mem_reserve_placeholder(4 * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(a && b);
    if (!a || !b)
        return;
    u64 frames[3];
    CHECK(mem_physical_alloc(3, frames));
    CHECK(mem_map_physical(a, 2, frames));        // a: frames 0, 1 (pending until touched)
    CHECK(mem_map_physical(b + PAGE, 2, frames)); // b: the same frames, one page further
    volatile u8* pa = a;
    volatile u8* pb = b;

    mem_watch_writes(a, 2 * PAGE); // over pending pages: protected once they are backed
    CHECK(mem_write_watch_armed(a, 2 * PAGE));
    CHECK(!mem_write_watch_armed(a, PAGE));
    CHECK(!mem_write_watch_armed(a, 2 * PAGE, 1));
    CHECK(pa[100] == 0);           // a read backs the page, which comes up read-only
    CHECK(!page_writable(a));
    CHECK(g_write_reports == 0);
    pa[PAGE + 5] = 1; // a write backs and faults once more; reported
    CHECK(g_write_reports == 1 && g_write_base == (u64)a && g_write_size == 2 * PAGE);
    CHECK(pa[PAGE + 5] == 1 && page_writable(a));

    // Through the alias.
    mem_watch_writes(a, 2 * PAGE);
    CHECK(pb[PAGE + 7] == 0);
    CHECK(!page_writable(b + PAGE));
    pb[2 * PAGE + 9] = 2; // frame 1 through b
    CHECK(!mem_write_watch_armed(a, 2 * PAGE));
    CHECK(g_write_reports == 2 && g_write_base == (u64)a && g_write_size == 2 * PAGE);
    CHECK(pa[PAGE + 9] == 2 && page_writable(a + PAGE) && page_writable(b + 2 * PAGE));
    mem_end_write_watches(a, 2 * PAGE); // nothing left to end
    CHECK(g_write_reports == 2);

    // A view remapped over the same frames keeps the watch; other frames end it.
    g_write_reports = 0;
    mem_watch_writes(a, PAGE);
    CHECK(mem_map_physical(a + PAGE, 1, &frames[2])); // splits a's view next to the watch
    CHECK(g_write_reports == 0);
    CHECK(!page_writable(a));
    g_dropped_reports = 0;
    CHECK(mem_map_physical(a, 1, &frames[2]));
    CHECK(!mem_write_watch_armed(a, PAGE));
    CHECK(g_write_reports == 0 && g_dropped_reports == 1 && page_writable(b + PAGE)); // dropped; frame 0 free at b
    CHECK(mem_release(a));
    CHECK(mem_release(b));
    mem_physical_free(3, frames);
    g_write_reports = 0;

    // Pool pages shown elsewhere in another order: one piece per page, all watched.
    const u32 n = 20;
    u8* c = (u8*)mem_reserve_placeholder(n * PAGE, limits, 0, PAGE_READWRITE, 0);
    u8* d = (u8*)mem_reserve_placeholder(n * PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 pool[n], reversed[n];
    CHECK(c && d && mem_physical_alloc(n, pool));
    if (c && d) {
        for (u32 i = 0; i < n; i++)
            reversed[i] = pool[n - 1 - i];
        CHECK(mem_map_physical(c, n, pool));
        CHECK(mem_map_physical(d, n, reversed));
        mem_prepare(c, n * PAGE);
        mem_prepare(d, n * PAGE);
        mem_watch_writes(c, n * PAGE);
        CHECK(!page_writable(d) && !page_writable(d + (n - 1) * PAGE));
        ((volatile u8*)d)[3] = 9; // pool page n - 1, the last of c
        CHECK(g_write_reports == 1 && g_write_base == (u64)c && g_write_size == n * PAGE);
        CHECK(c[(n - 1) * PAGE + 3] == 9);
        mem_end_write_watches(c, n * PAGE);
        CHECK(mem_release(c) && mem_release(d));
        mem_physical_free(n, pool);
    }
    g_write_reports = 0;

    // Section memory: committing a granule again keeps watched pages protected.
    u8* gpu = (u8*)mem_alloc_virtual(nullptr, MiB(32), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU, 0);
    CHECK(gpu != nullptr);
    if (gpu) {
        gpu[MiB(3)] = 1;
        mem_watch_writes(gpu + MiB(3), 4096);
        mem_prepare(gpu + MiB(3), MiB(1)); // commits the granule again
        CHECK(!page_writable(gpu + MiB(3)));
        ((volatile u8*)gpu)[MiB(3) + 10] = 3;
        CHECK(g_write_reports == 1 && g_write_base == (u64)gpu + MiB(3) && g_write_size == 4096);
        // A write elsewhere in a protected host page (small textures share pages) is caught too.
        gpu[MiB(5)] = 1;
        mem_watch_writes(gpu + MiB(5), 0x400);
        ((volatile u8*)gpu)[MiB(5) + 0xB00] = 4;
        CHECK(g_write_reports == 2 && g_write_base == (u64)gpu + MiB(5) && g_write_size == 0x400);
        CHECK(mem_release(gpu));
    }
    mem_remove_write_listener(on_write);
}

// Protection is counted per page: watches sharing pages end only when their own pages are written,
// a page stays protected while any watch needs it, unwatching releases only what nobody else needs,
// and GPU-only memory isn't protected.
static void test_watch_counts() {
    mem_add_write_listener(on_write);
    g_write_reports = 0;
    MemAddressLimits limits = {};
    u8* gpu = (u8*)mem_alloc_virtual(nullptr, MiB(16), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU, 0);
    CHECK(gpu != nullptr);
    if (!gpu)
        return;
    memset(gpu, 0, 5 * 4096);
    mem_watch_writes(gpu, 3 * 4096);        // watch A: pages 0-2
    mem_watch_writes(gpu + 2 * 4096, 8192); // watch B: pages 2-3 (shares page 2)
    mem_watch_writes(gpu, 3 * 4096);        // armed already: nothing changes
    mem_watch_writes(gpu, 3 * 4096, 1);     // another client's watch over the same range
    mem_unwatch_writes(gpu, 3 * 4096, 1);   // that client lets go: watch A stays
    CHECK(!page_writable(gpu) && !page_writable(gpu + 3 * 4096));
    ((volatile u8*)gpu)[3 * 4096] = 1; // B's own page: B ends, A's pages stay protected
    CHECK(g_write_reports == 1 && g_write_base == (u64)gpu + 2 * 4096);
    CHECK(!page_writable(gpu + 2 * 4096) && page_writable(gpu + 3 * 4096));
    ((volatile u8*)gpu)[2 * 4096] = 1; // now only A covers page 2
    CHECK(g_write_reports == 2 && g_write_base == (u64)gpu && page_writable(gpu));

    // Two watches over one page; unwatching one keeps the page protected for the other.
    mem_watch_writes(gpu + 4 * 4096, 0x100);
    mem_watch_writes(gpu + 4 * 4096 + 0x800, 0x100);
    mem_unwatch_writes(gpu + 4 * 4096, 0x100);
    CHECK(!page_writable(gpu + 4 * 4096));
    ((volatile u8*)gpu)[4 * 4096 + 0x10] = 1; // the page is written: the remaining watch ends
    CHECK(g_write_reports == 3 && g_write_base == (u64)gpu + 4 * 4096 + 0x800 &&
          page_writable(gpu + 4 * 4096));
    CHECK(mem_release(gpu));

    // GPU-only memory: the CPU can't write it, so it needs no protection.
    u8* gpu_only = (u8*)mem_alloc_virtual(nullptr, MiB(16), MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS, limits,
                                          MEM_RANGE_GPU, 0);
    if (gpu_only) {
        MEMORY_BASIC_INFORMATION before = {}, after = {};
        VirtualQuery(gpu_only, &before, sizeof(before));
        mem_watch_writes(gpu_only, 4096);
        VirtualQuery(gpu_only, &after, sizeof(after));
        CHECK(after.Protect == before.Protect); // left alone
        mem_unwatch_writes(gpu_only, 4096);
        CHECK(mem_release(gpu_only));
    }
    mem_remove_write_listener(on_write);
}

static volatile u32 g_store_reports = 0;
static volatile u64 g_store_base = 0, g_store_value = 0;

static void on_store(u64 base, u64) {
    g_store_reports = g_store_reports + 1;
    g_store_base = base;
    g_store_value = *(volatile u64*)base; // the store is done when it is reported
}

struct StoreThread {
    volatile u64* counter;
    u32 stores;
};

static DWORD WINAPI store_thread(void* p) {
    StoreThread* t = (StoreThread*)p;
    for (u32 i = 1; i <= t->stores; i++)
        *t->counter = 1000 + i;
    return 0;
}

// Store traps: every store into the trapped bytes is reported after it is done, also on pages a watch
// shares, by stores straddling two trapped pages and by repeated string stores; the pages stay
// protected throughout, also while another thread stores.
// The taken listener brings a page up to date through the host view of its memory and gives it back.
static volatile u32 g_taken_calls = 0;
static const void* volatile g_taken_addr = nullptr;
static volatile u8 g_taken_value = 0;

static void on_taken(const void* addr) {
    g_taken_calls = g_taken_calls + 1;
    g_taken_addr = addr;
    MemBlock block;
    if (mem_backing_block(addr, &block)) {
        u64 page = ALIGN_DOWN((u64)addr - (u64)block.base, PAGE);
        memset(block.host + page, g_taken_value, PAGE); // the newer copy
        mem_give_pages(block.base + page, PAGE);
    }
}

// The page tables' taken listener as it meets an uncommitted lazy page (host_page bind=true):
// commit the granule through the title address first, copy the newer contents in through the
// host view, then give the page back.
static void on_taken_prepare(const void* addr) {
    g_taken_calls = g_taken_calls + 1;
    mem_prepare(addr, PAGE);
    MemBlock block;
    if (mem_backing_block(addr, &block)) {
        u64 page = ALIGN_DOWN((u64)addr - (u64)block.base, PAGE);
        memset(block.host + page, g_taken_value, PAGE);
        mem_give_pages(block.base + page, PAGE);
    }
}

static bool page_inaccessible(const void* p) {
    MEMORY_BASIC_INFORMATION mbi;
    return VirtualQuery(p, &mbi, sizeof(mbi)) && (mbi.Protect & 0xFF) == PAGE_NOACCESS;
}

// Taken pages: no access at any address showing the frame until the listener gives them back, reads
// and writes alike; watches stay armed across taking; section memory works the same; freed frames
// aren't taken any more.
static void test_taken_pages() {
    mem_set_taken_listener(on_taken);
    mem_add_write_listener(on_write);
    MemAddressLimits limits = {};
    u8* a = (u8*)mem_reserve_placeholder(2 * PAGE, limits, 0, PAGE_READWRITE, 0);
    u8* b = (u8*)mem_reserve_placeholder(2 * PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 frames[2];
    CHECK(a && b && mem_physical_alloc(2, frames));
    if (!a || !b)
        return;
    CHECK(mem_map_physical(a, 2, frames));
    CHECK(mem_map_physical(b, 1, &frames[1])); // b shows a's second frame
    mem_prepare(a, 2 * PAGE);
    mem_prepare(b, PAGE);
    volatile u8* pa = a;
    volatile u8* pb = b;

    g_taken_calls = 0;
    CHECK(mem_take_pages(a + PAGE, PAGE));
    CHECK(!mem_take_pages(b, PAGE)); // the same frame through its alias: taken already
    CHECK(page_inaccessible(a + PAGE) && page_inaccessible(b) && !page_inaccessible(a));
    g_taken_value = 0x5A;
    CHECK(pb[10] == 0x5A); // a read through the alias brings the page back
    CHECK(g_taken_calls == 1 && (u64)g_taken_addr == (u64)b + 10);
    CHECK(page_writable(a + PAGE) && page_writable(b));
    pa[PAGE + 1] = 7; // given back: no more calls
    CHECK(g_taken_calls == 1 && pb[1] == 7);

    // Watched and taken: given back, the page is read-only again and the write reports.
    g_write_reports = 0;
    mem_watch_writes(a, PAGE);
    mem_take_pages(a, PAGE);
    CHECK(page_inaccessible(a));
    g_taken_value = 3;
    pa[20] = 4; // a write: given back read-only, then the watch reports
    CHECK(g_taken_calls == 2 && g_write_reports == 1 && pa[20] == 4 && pa[0] == 3 && pa[PAGE - 1] == 3);
    CHECK(page_writable(a));

    // A freed frame isn't taken any more.
    mem_take_pages(a, PAGE);
    CHECK(mem_release(a) && mem_release(b));
    mem_physical_free(2, frames);
    u8* c = (u8*)mem_reserve_placeholder(PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 again;
    CHECK(c && mem_physical_alloc(1, &again));
    if (c) {
        CHECK(mem_map_physical(c, 1, &again));
        ((volatile u8*)c)[5] = 1;
        CHECK(g_taken_calls == 2);
        CHECK(mem_release(c));
    }
    mem_physical_free(1, &again);

    // Section memory.
    u8* gpu = (u8*)mem_alloc_virtual(nullptr, MiB(32), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(gpu != nullptr);
    if (gpu) {
        gpu[MiB(2)] = 1;
        mem_take_pages(gpu + MiB(2), PAGE);
        CHECK(page_inaccessible(gpu + MiB(2)));
        g_taken_value = 9;
        CHECK(((volatile u8*)gpu)[MiB(2) + 3] == 9 && gpu[MiB(2)] == 9);
        CHECK(g_taken_calls == 3);
        mem_take_pages(gpu + MiB(2), PAGE);
        CHECK(mem_release(gpu)); // released while taken
    }
    mem_remove_write_listener(on_write);
    mem_set_taken_listener(nullptr);
}

static u32 g_access_reads, g_access_writes;
static u64 g_access_base;

static void on_access(u64 base, u64, bool read) {
    (read ? g_access_reads : g_access_writes)++;
    g_access_base = base;
}

// Access watches: the first access to each host page ends its watch and is told apart as a read or a write,
// through any address showing the page, and pages taken or write-watched meanwhile work as without them.
static void test_access_watches() {
    mem_set_taken_listener(on_taken);
    mem_set_access_listener(on_access);
    mem_add_write_listener(on_write);
    MemAddressLimits limits = {};
    u8* a = (u8*)mem_reserve_placeholder(PAGE, limits, 0, PAGE_READWRITE, 0);
    u8* b = (u8*)mem_reserve_placeholder(PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 frame;
    CHECK(a && b && mem_physical_alloc(1, &frame));
    if (!a || !b)
        return;
    CHECK(mem_map_physical(a, 1, &frame) && mem_map_physical(b, 1, &frame));
    mem_prepare(a, PAGE);
    mem_prepare(b, PAGE);
    volatile u8* pa = a;
    volatile u8* pb = b;
    pa[5] = 7;
    g_taken_calls = 0;
    g_write_reports = 0;

    mem_watch_accesses(a, PAGE);
    CHECK(page_inaccessible(a) && page_inaccessible(b + 4096));
    CHECK(pb[5] == 7 && g_access_reads == 1 && g_access_writes == 0 && g_access_base == (u64)b + 5);
    CHECK(page_writable(a) && page_inaccessible(a + 4096)); // the page reached alone
    pa[4096] = 1;
    CHECK(g_access_reads == 1 && g_access_writes == 1 && page_writable(b + 4096));

    // Taken with an access watch on it: this call takes the page, and its access gives it back.
    CHECK(mem_take_pages(a + 8192, 4096));
    g_taken_value = 9;
    CHECK(pa[8192] == 9 && g_access_reads == 2 && g_taken_calls == 1);

    // Write-watched too: a read leaves the write watch, a write ends both.
    mem_give_pages(a, PAGE);
    mem_watch_accesses(a, PAGE);
    mem_watch_writes(a, PAGE);
    CHECK(pa[0] == 9 && g_write_reports == 0 && !page_writable(a));
    pa[12288] = 2;
    CHECK(g_write_reports == 1 && g_access_writes == 2 && page_inaccessible(a + 16384));

    // Kernel I/O ends them, as a write.
    mem_end_write_watches(a + 16384, 4096);
    CHECK(g_access_writes == 3 && page_writable(a + 16384) && page_inaccessible(a + 20480));

    CHECK(mem_release(a) && mem_release(b));
    mem_physical_free(1, &frame);
    mem_remove_write_listener(on_write);
    mem_set_access_listener(nullptr);
    mem_set_taken_listener(nullptr);
}

static bool page_readonly(const void* p) {
    MEMORY_BASIC_INFORMATION mbi;
    return VirtualQuery(p, &mbi, sizeof(mbi)) && mbi.State == MEM_COMMIT &&
           (mbi.Protect & 0xFF) == PAGE_READONLY;
}

static void on_taken_4k(const void* addr) {
    g_taken_calls = g_taken_calls + 1;
    g_taken_addr = addr;
    u64 hp = ALIGN_DOWN((u64)addr, 4096ull);
    mem_give_pages((const void*)hp, 4096);
}

// Taken-only flushing for linear-view device writes: gives back only taken 4 KiB host pages in the
// requested byte slice while preserving armed read-only write watches.
static void test_flush_taken_pages() {
    mem_set_taken_listener(on_taken_4k);
    mem_add_write_listener(on_write);
    MemAddressLimits limits = {};
    u8* a = (u8*)mem_reserve_placeholder(PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 frame = 0;
    CHECK(a && mem_physical_alloc(1, &frame));
    if (a) {
        CHECK(mem_map_physical(a, 1, &frame));
        mem_prepare(a, PAGE);
        g_taken_calls = 0;
        g_write_reports = 0;
        mem_watch_writes(a, PAGE);
        CHECK(mem_take_pages(a + 0x2000, 4096));
        CHECK(mem_take_pages(a + 0x8000, 4096));
        CHECK(page_inaccessible(a + 0x2000) && page_inaccessible(a + 0x8000) && page_readonly(a));

        // Flushing an untaken slice does nothing and preserves watches.
        mem_flush_taken_pages(a + 0x4000, 4096);
        CHECK(g_taken_calls == 0 && g_write_reports == 0);
        CHECK(page_inaccessible(a + 0x2000) && page_inaccessible(a + 0x8000));

        // Flushing [0x2000, 0x3000) gives back only +0x2000 as read-only and keeps +0x8000 taken.
        mem_flush_taken_pages(a + 0x2000, 4096);
        CHECK(g_taken_calls == 1 && (u64)g_taken_addr == (u64)(a + 0x2000));
        CHECK(g_write_reports == 0);
        CHECK(page_readonly(a + 0x2000) && page_inaccessible(a + 0x8000));

        // Unaligned sub-4 KiB slice inside +0x8000 flushes +0x8000 while keeping the watch armed.
        mem_flush_taken_pages(a + 0x8200, 0x400);
        CHECK(g_taken_calls == 2 && (u64)g_taken_addr == (u64)(a + 0x8000));
        CHECK(g_write_reports == 0);
        CHECK(page_readonly(a + 0x8000));

        // The preserved write watch still fires on a subsequent CPU write.
        ((volatile u8*)a)[0x2000] = 0x42;
        CHECK(g_write_reports == 1);
        CHECK(mem_release(a));
    }
    mem_physical_free(1, &frame);

    // Non-placeholder section range.
    u8* sec = (u8*)mem_alloc_virtual(nullptr, MiB(4), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(sec != nullptr);
    if (sec) {
        sec[0x3000] = 1;
        g_taken_calls = 0;
        g_write_reports = 0;
        mem_watch_writes(sec, PAGE);
        CHECK(mem_take_pages(sec + 0x3000, 4096));
        CHECK(page_inaccessible(sec + 0x3000));
        mem_flush_taken_pages(sec + 0x3100, 0x200);
        CHECK(g_taken_calls == 1 && (u64)g_taken_addr == (u64)(sec + 0x3000));
        CHECK(g_write_reports == 0 && page_readonly(sec + 0x3000));
        ((volatile u8*)sec)[0x3000] = 0x77;
        CHECK(g_write_reports == 1);
        CHECK(mem_release(sec));
    }
    mem_remove_write_listener(on_write);
    mem_set_taken_listener(nullptr);
}

// Batched watch + take: merges protection passes across contiguous pages, skips redundant RO transitions on
// taken pages, reports already-taken pages as false, and handles mixed placeholder + section + out-of-range ops.
static void test_watch_and_take_batch() {
    mem_set_taken_listener(on_taken);
    mem_add_write_listener(on_write);
    MemAddressLimits limits = {};
    const u32 n = 8;
    u8* a = (u8*)mem_reserve_placeholder(n * PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 frames[n];
    CHECK(a && mem_physical_alloc(n, frames));
    if (!a) {
        mem_remove_write_listener(on_write);
        mem_set_taken_listener(nullptr);
        return;
    }
    CHECK(mem_map_physical(a, n, frames));
    mem_prepare(a, n * PAGE);
    volatile u8* pa = a;

    // Pages 0..2: watch-only, 3..5: watch+take, 6..7: take-only.
    MemWatchTakeOp ops[n];
    bool taken[n];
    for (u32 i = 0; i < n; i++)
        ops[i] = {a + i * PAGE, PAGE, i < 6, i >= 3};
    g_write_reports = 0;
    g_taken_calls = 0;
    mem_watch_and_take_batch(ops, n, 1, taken);
    for (u32 i = 0; i < 3; i++)
        CHECK(!taken[i] && page_readonly(a + i * PAGE));
    for (u32 i = 3; i < n; i++)
        CHECK(taken[i] && page_inaccessible(a + i * PAGE));

    // Re-running the same batch is idempotent for watches and returns false for already-taken pages.
    mem_watch_and_take_batch(ops, n, 1, taken);
    for (u32 i = 0; i < 3; i++)
        CHECK(!taken[i] && page_readonly(a + i * PAGE));
    for (u32 i = 3; i < n; i++)
        CHECK(!taken[i] && page_inaccessible(a + i * PAGE));

    // Write fault on watch-only page 1 ends only page 1's watch; neighbors 0 and 2 stay read-only.
    pa[1 * PAGE + 7] = 0x11;
    CHECK(g_write_reports == 1 && g_write_base == (u64)(a + PAGE) && g_write_size == PAGE);
    CHECK(pa[1 * PAGE + 7] == 0x11 && page_writable(a + PAGE));
    CHECK(page_readonly(a) && page_readonly(a + 2 * PAGE));

    // Write fault on watched+taken page 4 triggers on_taken (given back RO) then on_write (unlocked RW).
    g_taken_value = 0x33;
    pa[4 * PAGE + 12] = 0x77;
    CHECK(g_taken_calls == 1 && g_write_reports == 2 && g_write_base == (u64)(a + 4 * PAGE) &&
          g_write_size == PAGE);
    CHECK(pa[4 * PAGE + 12] == 0x77 && pa[4 * PAGE] == 0x33 && page_writable(a + 4 * PAGE));
    CHECK(page_inaccessible(a + 3 * PAGE) && page_inaccessible(a + 5 * PAGE));

    // Mixed batch: placeholder page + section pages (watch-only and watch+take) + out-of-range op.
    u8* sec = (u8*)mem_alloc_virtual(nullptr, MiB(32), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(sec != nullptr);
    if (sec) {
        sec[MiB(1)] = 1;
        sec[MiB(2)] = 2;
        MemWatchTakeOp mixed[4] = {
            {a + 1 * PAGE, PAGE, true, true},
            {sec + MiB(1), PAGE, true, false},
            {sec + MiB(2), PAGE, true, true},
            {(const void*)0x12340000ull, PAGE, true, true},
        };
        bool mixed_taken[4] = {true, true, false, true};
        mem_watch_and_take_batch(mixed, 4, 1, mixed_taken);
        CHECK(mixed_taken[0] && page_inaccessible(a + PAGE));
        CHECK(!mixed_taken[1] && page_readonly(sec + MiB(1)));
        CHECK(mixed_taken[2] && page_inaccessible(sec + MiB(2)));
        CHECK(!mixed_taken[3]); // out-of-range

        g_taken_value = 0x55;
        ((volatile u8*)sec)[MiB(2) + 9] = 0x88;
        CHECK(g_taken_calls == 2 && g_write_reports == 3 && g_write_base == (u64)(sec + MiB(2)) &&
              g_write_size == PAGE);
        CHECK(sec[MiB(2) + 9] == 0x88 && sec[MiB(2)] == 0x55 && page_writable(sec + MiB(2)));
        CHECK(page_readonly(sec + MiB(1)));
        CHECK(mem_release(sec));
    }

    // A batch tells which watches were armed already: page 0's still is, page 2's ends with a write first
    // (and is armed again).
    pa[2 * PAGE + 5] = 0x22;
    MemWatchTakeOp rearm[2] = {{a, PAGE, true, false}, {a + 2 * PAGE, PAGE, true, false}};
    bool watched[2] = {false, true};
    mem_watch_and_take_batch(rearm, 2, 1, nullptr, watched);
    CHECK(watched[0] && !watched[1]);
    CHECK(page_readonly(a) && page_readonly(a + 2 * PAGE));

    // A new layout in one batch: page 0's watch ends and sixteen 4 KiB watches over it are armed, the page
    // read-only all along. A write then ends only its own 4 KiB watch.
    const u32 parts = PAGE / 4096;
    MemWatchTakeOp relay[1 + parts];
    bool relay_watched[1 + parts];
    relay[0] = {a, PAGE, false, false, true};
    for (u32 i = 0; i < parts; i++)
        relay[1 + i] = {a + i * 4096, 4096, true, false};
    mem_watch_and_take_batch(relay, 1 + parts, 1, nullptr, relay_watched);
    CHECK(relay_watched[0]); // there to end
    CHECK(!mem_write_watch_armed(a, PAGE, 1));
    for (u32 i = 0; i < parts; i++)
        CHECK(!relay_watched[1 + i] && mem_write_watch_armed(a + i * 4096, 4096, 1));
    CHECK(page_readonly(a) && page_readonly(a + PAGE - 4096));
    u32 reports = g_write_reports;
    pa[3 * 4096 + 8] = 0x3C;
    CHECK(g_write_reports == reports + 1 && g_write_base == (u64)(a + 3 * 4096) && g_write_size == 4096);
    CHECK(page_writable(a + 3 * 4096) && page_readonly(a + 2 * 4096) && page_readonly(a + 4 * 4096));
    // Ending a watch already gone says so; ending the rest leaves the page writable.
    MemWatchTakeOp gone = {a + 3 * 4096, 4096, false, false, true};
    bool gone_watched = true;
    mem_watch_and_take_batch(&gone, 1, 1, nullptr, &gone_watched);
    CHECK(!gone_watched);
    for (u32 i = 0; i < parts; i++)
        relay[i] = {a + i * 4096, 4096, false, false, true};
    mem_watch_and_take_batch(relay, parts, 1, nullptr, relay_watched);
    CHECK(!relay_watched[3] && relay_watched[0] && relay_watched[parts - 1]);
    CHECK(page_writable(a) && page_writable(a + PAGE - 4096));

    CHECK(mem_release(a));
    mem_physical_free(n, frames);
    mem_remove_write_listener(on_write);
    mem_set_taken_listener(nullptr);
}

static void test_mapped_copy_and_bound_ptr() {
    mem_set_taken_listener(on_taken);
    MemAddressLimits limits = {};

    // 1. mem_physical_bound_ptr: nullptr before binding, exact linear pointer once bound.
    u64 pfn = 0;
    CHECK(mem_physical_alloc(1, &pfn));
    CHECK(!mem_physical_bound(pfn));
    CHECK(mem_physical_bound_ptr(pfn) == nullptr);
    u8* bound_ptr = mem_physical_ptr(pfn);
    CHECK(bound_ptr != nullptr && mem_physical_bound(pfn));
    CHECK(mem_physical_bound_ptr(pfn) == bound_ptr);
    mem_physical_free(1, &pfn);

    // 2. mem_is_mapped, mem_any_mapped, mem_copy_mapped, and mem_prepare fast path on placeholder ranges.
    // Layout of 6-page placeholder range `a`:
    //   page 0: mapped & backed (data 0x11)
    //   page 1: unmapped hole
    //   page 2: mapped & pending UNBOUND (must read zeros without binding!)
    //   page 3: mapped & pending ALREADY BOUND via alias `b` (data 0x33, must copy accurately!)
    //   page 4: mapped & backed & TAKEN (data 0x44 via on_taken VEH fault — must copy without deadlock!)
    //   page 5: mapped & backed & WATCHED (data 0x55)
    const u32 pages = 6;
    u8* a = (u8*)mem_reserve_placeholder(pages * PAGE, limits, 0, PAGE_READWRITE, 0);
    u8* b = (u8*)mem_reserve_placeholder(PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 f[5];
    CHECK(a && b && mem_physical_alloc(5, f));
    if (!a || !b) {
        mem_set_taken_listener(nullptr);
        return;
    }

    CHECK(!mem_is_mapped(a, pages * PAGE) && !mem_any_mapped(a, pages * PAGE));

    // Map and back pages 0, 4, 5 first (back_slice_locked backs every pending page in the 512-page slice),
    // then map pages 2 (pending unbound) and 3 (pending already-bound via alias `b`).
    CHECK(mem_map_physical(a + 0 * PAGE, 1, &f[0]));
    CHECK(mem_map_physical(a + 4 * PAGE, 2, &f[3]));
    CHECK(mem_map_physical(b, 1, &f[2])); // alias of page 3

    mem_prepare(a + 0 * PAGE, PAGE);
    memset(a + 0 * PAGE, 0x11, PAGE);
    mem_prepare(b, PAGE);
    memset(b, 0x33, PAGE);
    mem_prepare(a + 4 * PAGE, 2 * PAGE);
    memset(a + 4 * PAGE, 0x44, PAGE);
    memset(a + 5 * PAGE, 0x55, PAGE);

    CHECK(mem_map_physical(a + 2 * PAGE, 1, &f[1]));
    CHECK(mem_map_physical(a + 3 * PAGE, 1, &f[2]));

    CHECK(!mem_is_mapped(a, pages * PAGE));
    CHECK(mem_any_mapped(a, pages * PAGE));
    CHECK(!mem_any_mapped(a + 1 * PAGE, PAGE));
    CHECK(mem_is_mapped(a + 2 * PAGE, 4 * PAGE));

    // mem_prepare fast path on already-backed pages should be a no-op and leave f[1] unbound.
    mem_prepare(a + 0 * PAGE, PAGE);
    CHECK(a[0] == 0x11 && !mem_physical_bound(f[1]));

    // Take page 4 and watch page 5.
    g_taken_calls = 0;
    g_taken_value = 0x44;
    CHECK(mem_take_pages(a + 4 * PAGE, PAGE));
    mem_watch_writes(a + 5 * PAGE, PAGE);

    u8* dst = (u8*)malloc(pages * PAGE);
    CHECK(dst != nullptr);
    if (dst) {
        // First copy pages 0..2 BEFORE touching pending-bound page 3 (which shares slice 0):
        // verifies pending unbound page 2 is zeroed WITHOUT backing f[1]!
        memset(dst, 0xEE, pages * PAGE);
        mem_copy_mapped(dst, a, 3 * PAGE, false);
        CHECK(dst[0 * PAGE + 17] == 0x11);
        CHECK(dst[1 * PAGE + 17] == 0xEE); // unmapped hole preserved
        CHECK(dst[2 * PAGE + 17] == 0x00); // pending unbound zeroed
        CHECK(!mem_physical_bound(f[1]));  // still unbound!

        // Unaligned copy across pages 0..2 with zero_unmapped = true: still must not bind f[1].
        memset(dst, 0xDD, pages * PAGE);
        u64 off0 = 123;
        u64 span0 = 3 * PAGE - off0;
        mem_copy_mapped(dst, a + off0, span0, true);
        CHECK(dst[0] == 0x11 && dst[PAGE - off0 - 1] == 0x11);
        CHECK(dst[PAGE - off0] == 0x00 && dst[2 * PAGE - off0 - 1] == 0x00);
        CHECK(dst[2 * PAGE - off0] == 0x00 && dst[span0 - 1] == 0x00);
        CHECK(dst[span0] == 0xDD && !mem_physical_bound(f[1]));

        // 2D strided copy over pages 0..2 BEFORE touching page 3: verifies pending unbound page 2 stays
        // unbound, unmapped hole page 1 is preserved when zero_unmapped=false and zeroed when true, and row
        // padding stays intact.
        {
            const u64 src_pitch = 1920, dst_pitch = 2048, row_bytes = 1920;
            const u32 rows2 = 100; // 192,000 bytes <= 3 * PAGE (196,608)
            u8* dst2 = (u8*)malloc(rows2 * dst_pitch);
            CHECK(dst2 != nullptr);
            if (dst2) {
                memset(dst2, 0xEE, rows2 * dst_pitch);
                mem_copy_mapped_2d(dst2, dst_pitch, a, src_pitch, row_bytes, rows2, false);
                CHECK(!mem_physical_bound(f[1]));
                // Row 0 is entirely in page 0 (0x11), padding untouched (0xEE).
                CHECK(dst2[0] == 0x11 && dst2[row_bytes - 1] == 0x11 && dst2[row_bytes] == 0xEE &&
                      dst2[dst_pitch - 1] == 0xEE);
                // Row 34 starts at 34*1920=65280: bytes 0..255 in page 0 (0x11), bytes 256..1919 in unmapped
                // page 1 (0xEE).
                u8* r34 = dst2 + 34 * dst_pitch;
                CHECK(r34[0] == 0x11 && r34[255] == 0x11 && r34[256] == 0xEE && r34[row_bytes - 1] == 0xEE &&
                      r34[row_bytes] == 0xEE);
                // Row 70 starts at 70*1920=134400 (page 2, pending unbound -> zeroed), padding stays 0xEE.
                u8* r70 = dst2 + 70 * dst_pitch;
                CHECK(r70[0] == 0x00 && r70[row_bytes - 1] == 0x00 && r70[row_bytes] == 0xEE);

                memset(dst2, 0xDD, rows2 * dst_pitch);
                mem_copy_mapped_2d(dst2, dst_pitch, a, src_pitch, row_bytes, rows2, true);
                CHECK(!mem_physical_bound(f[1]));
                CHECK(r34[0] == 0x11 && r34[255] == 0x11 && r34[256] == 0x00 && r34[row_bytes - 1] == 0x00 &&
                      r34[row_bytes] == 0xDD);
                CHECK(r70[0] == 0x00 && r70[row_bytes - 1] == 0x00 && r70[row_bytes] == 0xDD);
                free(dst2);
            }
        }

        // Full 6-page copy (zero_unmapped = false): exercises pending-bound page 3, taken page 4 VEH fault,
        // and watched page 5.
        memset(dst, 0xEE, pages * PAGE);
        mem_copy_mapped(dst, a, pages * PAGE, false);
        CHECK(dst[0 * PAGE + 17] == 0x11);
        CHECK(dst[1 * PAGE + 17] == 0xEE); // unmapped hole preserved
        CHECK(dst[2 * PAGE + 17] == 0x00);
        CHECK(dst[3 * PAGE + 17] == 0x33); // pending already-bound copied
        CHECK(dst[4 * PAGE + 17] == 0x44 && g_taken_calls == 1); // taken page faulted safely without deadlock
        CHECK(dst[5 * PAGE + 17] == 0x55);

        // Unaligned copy crossing pages 0..3+456 with zero_unmapped = true.
        memset(dst, 0xCC, pages * PAGE);
        u64 off = 123;
        u64 span = 3 * PAGE + 456 - off;
        mem_copy_mapped(dst, a + off, span, true);
        CHECK(dst[0] == 0x11);                               // a + 123 (page 0)
        CHECK(dst[PAGE - off - 1] == 0x11);                  // end of page 0
        CHECK(dst[PAGE - off] == 0x00);                      // start of unmapped page 1 (zeroed)
        CHECK(dst[2 * PAGE - off - 1] == 0x00);              // end of unmapped page 1
        CHECK(dst[2 * PAGE - off] == 0x00);                  // page 2 (zeroed)
        CHECK(dst[3 * PAGE - off] == 0x33);                  // page 3
        CHECK(dst[span - 1] == 0x33);                        // a + 3*PAGE + 455
        CHECK(dst[span] == 0xCC);                            // untouched past end
        free(dst);
    }

    // 2D strided copy spanning all 6 pages (backed, unmapped, pending unbound, pending bound alias, taken
    // VEH, watched) with both row_bytes == src_pitch < dst_pitch and row_bytes < src_pitch == dst_pitch.
    g_taken_calls = 0;
    g_taken_value = 0x44;
    CHECK(mem_take_pages(a + 4 * PAGE, PAGE));
    {
        const u64 src_pitch = 1920, dst_pitch = 2048, row_bytes = 1920;
        const u32 rows6 = 200; // 384,000 bytes <= 6 * PAGE (393,216)
        u8* dst6 = (u8*)malloc(rows6 * dst_pitch);
        CHECK(dst6 != nullptr);
        if (dst6) {
            memset(dst6, 0xAB, rows6 * dst_pitch);
            mem_copy_mapped_2d(dst6, dst_pitch, a, src_pitch, row_bytes, rows6, true);
            CHECK(g_taken_calls == 1);
            // Row 0 -> page 0 (0x11); row 40 -> page 1 (unmapped -> 0x00); row 70 -> page 2 (0x00);
            // row 110 -> page 3 (0x33); row 140 -> page 4 (taken -> 0x44); row 180 -> page 5 (0x55).
            CHECK(dst6[0 * dst_pitch + 5] == 0x11 && dst6[0 * dst_pitch + row_bytes] == 0xAB);
            CHECK(dst6[40 * dst_pitch + 5] == 0x00 && dst6[40 * dst_pitch + row_bytes] == 0xAB);
            CHECK(dst6[70 * dst_pitch + 5] == 0x00 && dst6[70 * dst_pitch + row_bytes] == 0xAB);
            CHECK(dst6[110 * dst_pitch + 5] == 0x33 && dst6[110 * dst_pitch + row_bytes] == 0xAB);
            CHECK(dst6[140 * dst_pitch + 5] == 0x44 && dst6[140 * dst_pitch + row_bytes] == 0xAB);
            CHECK(dst6[180 * dst_pitch + 5] == 0x55 && dst6[180 * dst_pitch + row_bytes] == 0xAB);
            // Row 136 starts at 136*1920=261120 (page 3: 1024 bytes 0x33, then page 4: 896 bytes 0x44).
            u8* r136 = dst6 + 136 * dst_pitch;
            CHECK(r136[0] == 0x33 && r136[1023] == 0x33 && r136[1024] == 0x44 &&
                  r136[row_bytes - 1] == 0x44 && r136[row_bytes] == 0xAB);

            // Also verify row_bytes < src_pitch (source row padding skipped cleanly).
            const u32 rows_pad = 160; // 160 * 2048 = 327,680 (pages 0..5)
            memset(dst6, 0xCD, rows_pad * dst_pitch);
            mem_copy_mapped_2d(dst6, dst_pitch, a, 2048, 1920, rows_pad, true);
            CHECK(dst6[0 * dst_pitch + 1919] == 0x11 && dst6[0 * dst_pitch + 1920] == 0xCD);
            CHECK(dst6[32 * dst_pitch + 0] == 0x00 && dst6[32 * dst_pitch + 1920] == 0xCD);
            CHECK(dst6[96 * dst_pitch + 0] == 0x33 && dst6[96 * dst_pitch + 1920] == 0xCD);
            CHECK(dst6[128 * dst_pitch + 0] == 0x44 && dst6[128 * dst_pitch + 1920] == 0xCD);
            free(dst6);
        }
    }

    CHECK(mem_release(b));
    CHECK(mem_release(a));
    mem_physical_free(5, f);
    mem_set_taken_listener(nullptr);
}

static void test_store_traps() {
    mem_set_store_listener(on_store);
    mem_add_write_listener(on_write);
    MemAddressLimits limits = {};
    u8* gpu = (u8*)mem_alloc_virtual(nullptr, MiB(16), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU, 0);
    CHECK(gpu != nullptr);
    if (!gpu)
        return;
    volatile u64* counter = (volatile u64*)(gpu + 0x1000);
    *counter = 1;
    mem_trap_stores((const void*)counter, sizeof(u64));
    CHECK(!page_writable((const void*)counter));
    CHECK(*counter == 1 && g_store_reports == 0); // reads pass
    *counter = 2;
    CHECK(g_store_reports == 1 && g_store_base == (u64)counter && g_store_value == 2);
    CHECK(!page_writable((const void*)counter));
    *counter = 3;
    CHECK(g_store_reports == 2 && g_store_value == 3 && *counter == 3);
    ((volatile u8*)gpu)[0x1800] = 7; // elsewhere on the page: reported too, the listener checks the values
    CHECK(g_store_reports == 3 && ((volatile u8*)gpu)[0x1800] == 7);

    // A watch on the same page ends at the first write; the trap stays.
    g_write_reports = 0;
    mem_watch_writes(gpu + 0x1100, 0x100);
    *counter = 4;
    CHECK(g_write_reports == 1 && g_store_reports == 4 && g_store_value == 4);
    CHECK(!page_writable((const void*)counter));

    // A store straddling two trapped pages, and a repeated string store over a trapped page.
    volatile u64* next = (volatile u64*)(gpu + 0x2000);
    mem_trap_stores((const void*)next, sizeof(u64));
    g_store_reports = 0;
    *(volatile u64*)(gpu + 0x1FFC) = 0x1122334455667788ull;
    CHECK(g_store_reports >= 2 && *next == 0x11223344u);
    CHECK(!page_writable(gpu + 0x1000) && !page_writable(gpu + 0x2000));
    g_store_reports = 0;
    __stosb(gpu + 0x1F00, 0xAB, 0x200);
    CHECK(g_store_reports >= 1 && gpu[0x1F00] == 0xAB && gpu[0x20FF] == 0xAB && gpu[0x2100] == 0);
    CHECK(!page_writable(gpu + 0x1000) && !page_writable(gpu + 0x2000));

    // Another thread storing while this one does: every store lands, the pages end up protected.
    StoreThread t = {next, 2000};
    HANDLE thread = CreateThread(nullptr, 0, store_thread, &t, 0, nullptr);
    for (u32 i = 1; i <= 2000; i++)
        *counter = i;
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    CHECK(*counter == 2000 && *next == 3000);
    CHECK(!page_writable(gpu + 0x1000) && !page_writable(gpu + 0x2000));

    // A repeated string store across many trapped pages (memcpy's rep movsb over memory full of
    // counters): it finishes, every trap reports, and the pages are protected again.
    for (u32 p = 3; p < 8; p++)
        mem_trap_stores(gpu + p * 0x1000, sizeof(u64));
    static u8 source[0x6000];
    memset(source, 0x5A, sizeof(source));
    g_store_reports = 0;
    __movsb(gpu + 0x1800, source, sizeof(source));
    CHECK(gpu[0x1800] == 0x5A && gpu[0x77FF] == 0x5A && gpu[0x7800] == 0);
    CHECK(g_store_reports >= 7);
    for (u32 p = 1; p < 8; p++)
        CHECK(!page_writable(gpu + p * 0x1000));

    // Untrapped, a page takes stores without reports (the other traps there stay).
    mem_untrap_stores(gpu + 0x5000, sizeof(u64));
    CHECK(page_writable(gpu + 0x5000) && !page_writable(gpu + 0x4000));
    g_store_reports = 0;
    gpu[0x5008] = 1;
    CHECK(g_store_reports == 0);
    for (u32 p = 3; p < 8; p++)
        mem_untrap_stores(gpu + p * 0x1000, sizeof(u64));

    // Page number 0 names no frame.
    CHECK(mem_physical_ptr(0) == nullptr);

    CHECK(mem_release(gpu));
    mem_set_store_listener(nullptr);
    mem_remove_write_listener(on_write);
}

// Device writes: pending until their event is set (or polled callback completes), then reported like
// CPU writes; and the addresses showing a frame, for writes through page numbers.
struct PolledDeviceMock {
    bool done[4];
    u32 released[4];
    u32 release_calls;
};

static bool polled_mock_is_done(void* ctx, u64 token) {
    return ((PolledDeviceMock*)ctx)->done[(u32)token];
}

static void polled_mock_release(void* ctx, u64 token) {
    PolledDeviceMock* m = (PolledDeviceMock*)ctx;
    m->released[(u32)token]++;
    m->release_calls++;
}

static void test_device_writes() {
    mem_add_write_listener(on_write);
    g_write_reports = 0;
    HANDLE done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    MemSpan spans[2] = {{0x10000, 0x1000}, {0x50000, 0x2000}};
    mem_expect_device_writes(done, spans, 2);
    CHECK(mem_device_writes_outstanding());
    CHECK(mem_device_writes_pending(0x10800, 0x10) && mem_device_writes_pending(0x4F000, 0x1001));
    u32 finished = mem_device_writes_finished();
    CHECK(!mem_device_writes_pending(0x20000, 0x1000) && !mem_device_writes_pending(0x4F000, 0x1000));
    mem_poll_device_writes();
    CHECK(g_write_reports == 0 && mem_device_writes_finished() == finished);
    SetEvent(done);
    mem_poll_device_writes();
    CHECK(mem_device_writes_finished() != finished);
    CHECK(g_write_reports == 2 && g_write_base == 0x50000 && g_write_size == 0x2000);
    CHECK(!mem_device_writes_outstanding() && !mem_device_writes_pending(0x10800, 0x10));

    // Frame spans: pending by frame (two 64 KiB frames from page number 0x40), not by address; reported as
    // frames.
    done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    MemSpan frames = {0x40, 2 * PAGE, true};
    mem_expect_device_writes(done, &frames, 1);
    CHECK(mem_device_writes_pending_frame(0x40) && mem_device_writes_pending_frame(0x50));
    CHECK(!mem_device_writes_pending_frame(0x60) && !mem_device_writes_pending(0x40, 0x10));
    g_write_reports = 0;
    SetEvent(done);
    mem_poll_device_writes();
    CHECK(g_write_reports == 1 && g_write_base == 0x40 && g_write_size == 2 * PAGE);
    CHECK(!mem_device_writes_pending_frame(0x40));

    // Auto-reset event: the exclusive pass waits and pops in the same lock hold, so the signal
    // is consumed exactly once and a second poll reports nothing.
    HANDLE ar_done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    MemSpan ar_span = {0x60000, PAGE, false};
    mem_expect_device_writes(ar_done, &ar_span, 1);
    CHECK(mem_device_writes_pending(0x60000, 0x10));
    g_write_reports = 0;
    mem_poll_device_writes();
    CHECK(g_write_reports == 0);
    CHECK(mem_device_writes_pending(0x60000, 0x10));
    SetEvent(ar_done);
    mem_poll_device_writes();
    CHECK(g_write_reports == 1);
    CHECK(g_write_base == 0x60000);
    CHECK(g_write_size == PAGE);
    CHECK(!mem_device_writes_outstanding());
    mem_poll_device_writes();
    CHECK(g_write_reports == 1);

    // Polled address-only group: unsorted, overlapping, adjacent, and disjoint spans coalesce for
    // binary-search queries while preserving original span count and order in notify_write.
    PolledDeviceMock mock = {};
    MemSpan addr_spans[4] = {
        {0x50000, 0x2000, false},
        {0x11000, 0x1000, false},
        {0x10000, 0x1000, false},
        {0x10800, 0x1000, false},
    };
    mem_expect_device_writes_polled(polled_mock_is_done, polled_mock_release, &mock, 1, addr_spans, 4);
    CHECK(mem_device_writes_outstanding());
    CHECK(!mem_device_writes_pending_frame(0x40));
    CHECK(!mem_device_writes_pending(0x0F000, 0x1000));
    CHECK(mem_device_writes_pending(0x0F800, 0x1000));
    CHECK(mem_device_writes_pending(0x10000, 0x10));
    CHECK(mem_device_writes_pending(0x11FF0, 0x10));
    CHECK(!mem_device_writes_pending(0x12000, 0x3E000));
    CHECK(mem_device_writes_pending(0x12000, 0x3E001));
    CHECK(mem_device_writes_pending(0x51000, 0x2000));
    CHECK(!mem_device_writes_pending(0x52000, 0x1000));
    g_write_reports = 0;
    mem_poll_device_writes();
    CHECK(g_write_reports == 0 && mock.release_calls == 0);
    mock.done[1] = true;
    mem_poll_device_writes();
    CHECK(mock.release_calls == 1 && mock.released[1] == 1);
    CHECK(g_write_reports == 4 && g_write_base == 0x10800 && g_write_size == 0x1000);
    CHECK(!mem_device_writes_outstanding() && !mem_device_writes_pending(0x10000, 0x10));

    // Polled frame-only group: unsorted + adjacent frame spans coalesce and skip addr_groups.
    mock = {};
    MemSpan frame_spans[2] = {
        {0x60, PAGE, true},
        {0x40, 2 * PAGE, true},
    };
    mem_expect_device_writes_polled(polled_mock_is_done, polled_mock_release, &mock, 2, frame_spans, 2);
    CHECK(mem_device_writes_outstanding());
    CHECK(!mem_device_writes_pending(0x40, 0x10));
    CHECK(!mem_device_writes_pending_frame(0x30));
    CHECK(mem_device_writes_pending_frame(0x40) && mem_device_writes_pending_frame(0x50) &&
          mem_device_writes_pending_frame(0x60));
    CHECK(!mem_device_writes_pending_frame(0x70));
    g_write_reports = 0;
    mock.done[2] = true;
    mem_poll_device_writes();
    CHECK(mock.release_calls == 1 && mock.released[2] == 1);
    CHECK(g_write_reports == 2 && g_write_base == 0x40 && g_write_size == 2 * PAGE);
    CHECK(!mem_device_writes_pending_frame(0x40) && !mem_device_writes_outstanding());

    // Mixed multi-group batch drain: event group 0 + polled group 2 finish in one poll while polled
    // group 1 remains pending with tightened bounds.
    mock = {};
    done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    MemSpan sp0 = {0x10000, 0x1000, false};
    MemSpan sp1 = {0x30000, 0x1000, false};
    MemSpan sp2 = {0x90000, 0x1000, false};
    mem_expect_device_writes(done, &sp0, 1);
    mem_expect_device_writes_polled(polled_mock_is_done, polled_mock_release, &mock, 0, &sp1, 1);
    mem_expect_device_writes_polled(polled_mock_is_done, polled_mock_release, &mock, 3, &sp2, 1);
    CHECK(mem_device_writes_pending(0x10000, 0x100) && mem_device_writes_pending(0x30000, 0x100) &&
          mem_device_writes_pending(0x90000, 0x100));
    SetEvent(done);
    mock.done[3] = true;
    g_write_reports = 0;
    mem_poll_device_writes();
    CHECK(g_write_reports == 2 && g_write_base == 0x90000 && g_write_size == 0x1000);
    CHECK(mock.release_calls == 1 && mock.released[0] == 0 && mock.released[3] == 1);
    CHECK(mem_device_writes_outstanding());
    CHECK(!mem_device_writes_pending(0x10000, 0x100) && mem_device_writes_pending(0x30000, 0x100) &&
          !mem_device_writes_pending(0x90000, 0x100));
    mock.done[0] = true;
    g_write_reports = 0;
    mem_poll_device_writes();
    CHECK(g_write_reports == 1 && g_write_base == 0x30000 && g_write_size == 0x1000);
    CHECK(mock.release_calls == 2 && mock.released[0] == 1);
    CHECK(!mem_device_writes_outstanding() && !mem_device_writes_pending(0x30000, 0x100));

    // Zero-size span covers nothing (but is still reported), and a zero-size query inside a
    // pending span is not pending.
    mock = {};
    MemSpan zero_spans[2] = {{0xC0000, 0, false}, {0xC1000, PAGE, false}};
    mem_expect_device_writes_polled(polled_mock_is_done, polled_mock_release, &mock, 1, zero_spans, 2);
    CHECK(!mem_device_writes_pending(0xC0000, 0x10));
    CHECK(!mem_device_writes_pending(0xC1800, 0));
    CHECK(mem_device_writes_pending(0xC1800, 0x10));
    g_write_reports = 0;
    mock.done[1] = true;
    mem_poll_device_writes();
    CHECK(g_write_reports == 2 && g_write_base == 0xC1000 && g_write_size == PAGE);
    CHECK(!mem_device_writes_outstanding());

    // Address span overflowing the top of the address space saturates instead of wrapping to
    // cover low addresses; an overflowing query range saturates the same way.
    mock = {};
    MemSpan ovf = {UINT64_MAX - 0x1000, 0x2000, false};
    mem_expect_device_writes_polled(polled_mock_is_done, polled_mock_release, &mock, 2, &ovf, 1);
    CHECK(mem_device_writes_pending(UINT64_MAX - 0x800, 0x100));
    CHECK(mem_device_writes_pending(UINT64_MAX - 0x100, 0x10000));
    CHECK(!mem_device_writes_pending(0x1000, 0x1000));
    g_write_reports = 0;
    mock.done[2] = true;
    mem_poll_device_writes();
    CHECK(g_write_reports == 1 && !mem_device_writes_outstanding());

    // Frame run of UINT64_MAX bytes saturates its end instead of wrapping to a short run.
    mock = {};
    MemSpan fovf = {0x40, UINT64_MAX, true};
    mem_expect_device_writes_polled(polled_mock_is_done, polled_mock_release, &mock, 3, &fovf, 1);
    CHECK(mem_device_writes_pending_frame(0x40));
    CHECK(mem_device_writes_pending_frame(0x7FFFFFFF));
    CHECK(!mem_device_writes_pending_frame(0x30));
    CHECK(!mem_device_writes_pending(0x40, 0x10));
    g_write_reports = 0;
    mock.done[3] = true;
    mem_poll_device_writes();
    CHECK(g_write_reports == 1 && g_write_base == 0x40 && g_write_size == UINT64_MAX);
    CHECK(!mem_device_writes_outstanding());

    // Many unsorted spans: sorting/coalescing must keep gaps exact (no run-on pending).
    mock = {};
    MemSpan many[40];
    for (u32 i = 0; i < ARRAY_COUNT(many); i++)
        many[i] = {0x200000 + (39 - i) * 0x20000, PAGE, false};
    mem_expect_device_writes_polled(polled_mock_is_done, polled_mock_release, &mock, 0, many,
                                    ARRAY_COUNT(many));
    CHECK(mem_device_writes_pending(0x200000, 0x10));
    CHECK(mem_device_writes_pending(0x200000 + 39 * 0x20000, 0x10));
    CHECK(!mem_device_writes_pending(0x200000 + PAGE, 0x10));
    CHECK(!mem_device_writes_pending(0x1FFFF0, 0x10));
    g_write_reports = 0;
    mock.done[0] = true;
    mem_poll_device_writes();
    CHECK(g_write_reports == 40 && !mem_device_writes_outstanding());

    MemAddressLimits limits = {};
    u8* a = (u8*)mem_reserve_placeholder(2 * PAGE, limits, 0, PAGE_READWRITE, 0);
    u8* b = (u8*)mem_reserve_placeholder(2 * PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 frame = 0;
    CHECK(a && b && mem_physical_alloc(1, &frame));
    if (a && b) {
        u64 vas[4];
        CHECK(mem_frame_addresses(frame, vas, 4) == 0); // not mapped anywhere yet
        CHECK(mem_map_physical(a + PAGE, 1, &frame) && mem_map_physical(b, 1, &frame));
        u32 n = mem_frame_addresses(frame, vas, 4);
        CHECK(n == 2 && ((vas[0] == (u64)a + PAGE && vas[1] == (u64)b) ||
                         (vas[1] == (u64)a + PAGE && vas[0] == (u64)b)));
        CHECK(mem_frame_addresses(frame, vas, 1) == 2); // how many there are, even if fewer fit
        CHECK(mem_release(a) && mem_release(b));
        CHECK(mem_frame_addresses(frame, vas, 4) == 0);
        mem_physical_free(1, &frame);
    }
    mem_remove_write_listener(on_write);
}

// The production window granule decision (gpu_window_granule, gpu/gpu_window.h, the same inline
// code window_extent runs): per-page in physical memory, commit granules for lazy ranges
// (shared LAZY_COMMIT_GRANULE for GPU-local sections), 64 MiB otherwise.
static void test_gpu_window_granule() {
    const u32 lazy_gl =
        MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL | MEM_RANGE_SECTION | MEM_RANGE_LAZY;
    const u32 lazy_coh = MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_SECTION | MEM_RANGE_LAZY;
    const u32 committed = MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS;
    CHECK(gpu_window_granule(true, true, lazy_gl) == MEM_PAGE_SIZE);
    CHECK(gpu_window_granule(false, true, lazy_gl) == LAZY_COMMIT_GRANULE);
    CHECK(gpu_window_granule(false, true, lazy_coh) == MiB(8));
    CHECK(gpu_window_granule(false, true, committed) == MiB(64));
    CHECK(gpu_window_granule(false, true, MEM_RANGE_GPU_LOCAL) == MiB(64));
    CHECK(gpu_window_granule(false, false, 0) == MiB(64));
}

static void test_committed_span() {
    MemAddressLimits limits = {};
    limits.alignment = LAZY_COMMIT_GRANULE;
    u8* sec = (u8*)mem_alloc_virtual(nullptr, MiB(16), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL, 0);
    CHECK(sec != nullptr);
    if (sec) {
        // Commit [0, 4 MiB) and [6, 8 MiB), leaving [4, 6 MiB) and [8, 16 MiB) uncommitted.
        for (u32 m = 0; m < 4; m++)
            ((volatile u8*)sec)[MiB(m)] = (u8)(m + 1);
        for (u32 m = 6; m < 8; m++)
            ((volatile u8*)sec)[MiB(m)] = (u8)(m + 1);
        CHECK(mem_backing_host_ptr(sec + MiB(4), PAGE, false) == nullptr);
        CHECK(mem_backing_host_ptr(sec + MiB(8), PAGE, false) == nullptr);

        u64 lo = 0, hi = 0;
        CHECK(mem_committed_span(sec + MiB(2), (u64)(sec + MiB(2)), (u64)(sec + MiB(3)), LAZY_COMMIT_GRANULE,
                                 WINDOW_GRANULE, &lo, &hi));
        CHECK(lo == (u64)sec && hi == (u64)(sec + MiB(4)));
        // Expanding across committed slices must never commit adjacent untouched slices.
        CHECK(mem_backing_host_ptr(sec + MiB(4), PAGE, false) == nullptr);
        CHECK(mem_backing_host_ptr(sec + MiB(8), PAGE, false) == nullptr);

        // max_span cap stops expansion at 2 MiB.
        CHECK(mem_committed_span(sec + MiB(2), (u64)(sec + MiB(2)), (u64)(sec + MiB(3)), LAZY_COMMIT_GRANULE,
                                 MiB(2), &lo, &hi));
        CHECK(hi - lo == MiB(2) && lo == (u64)(sec + MiB(1)) && hi == (u64)(sec + MiB(3)));

        // Uncommitted holes stop both backward and forward expansion.
        CHECK(mem_committed_span(sec + MiB(6), (u64)(sec + MiB(6)), (u64)(sec + MiB(7)), LAZY_COMMIT_GRANULE,
                                 WINDOW_GRANULE, &lo, &hi));
        CHECK(lo == (u64)(sec + MiB(6)) && hi == (u64)(sec + MiB(8)));

        // Invalid bounds / null outputs rejected.
        CHECK(!mem_committed_span(sec, (u64)(sec + MiB(2)), (u64)(sec + MiB(2)), LAZY_COMMIT_GRANULE,
                                  WINDOW_GRANULE, &lo, &hi));
        CHECK(!mem_committed_span(sec, (u64)sec, (u64)(sec + MiB(1)), LAZY_COMMIT_GRANULE, WINDOW_GRANULE,
                                  nullptr, &hi));

        // A step within a host page of 2^64 saturates instead of wrapping ALIGN_UP to a tiny step
        // (which would march slice by slice, or not at all): one backward slice maps [0, 2 MiB),
        // then the uncommitted hole at [4, 6 MiB) stops the forward side.
        CHECK(mem_committed_span(sec + MiB(2), (u64)(sec + MiB(2)), (u64)(sec + MiB(3)), ~0ull,
                                 WINDOW_GRANULE, &lo, &hi));
        CHECK(lo == (u64)sec && hi == (u64)(sec + MiB(3)));
        CHECK(mem_release(sec));
    }

    // A fully committed range expands by the same step rule (not by filling the cap in one go):
    // backward fills 2 MiB steps first, then forward, reaching the whole 8 MiB.
    u8* full = (u8*)mem_alloc_virtual(nullptr, MiB(8), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS | MEM_RANGE_GPU_LOCAL, 0);
    CHECK(full != nullptr);
    if (full) {
        u64 lo = 0, hi = 0;
        CHECK(mem_committed_span(full + MiB(2), (u64)(full + MiB(2)), (u64)(full + MiB(3)), MiB(2), MiB(8),
                                 &lo, &hi));
        CHECK(lo == (u64)full && hi == (u64)(full + MiB(8)));
        CHECK(mem_release(full));
    }

    // Placeholder ranges return false.
    MemAddressLimits ph_limits = {};
    u8* ph = (u8*)mem_reserve_placeholder(MiB(1), ph_limits, 0, PAGE_READWRITE, 0);
    CHECK(ph != nullptr);
    if (ph) {
        u64 lo = 0, hi = 0;
        CHECK(!mem_committed_span(ph, (u64)ph, (u64)(ph + PAGE), LAZY_COMMIT_GRANULE, WINDOW_GRANULE, &lo,
                                  &hi));
        CHECK(mem_release(ph));
    }
}

static void test_gpu_window_merge_grow() {
    const u64 base = 0x500000000ull;
    const u64 block_end = base + MiB(128);
    const u64 g = LAZY_COMMIT_GRANULE;

    // Non-growth no-ops: span <= max_replaced or already at WINDOW_GRANULE.
    u64 lo = base, hi = base + MiB(4);
    gpu_window_merge_grow(&lo, &hi, base, base + MiB(4), MiB(4), g, base, block_end);
    CHECK(lo == base && hi == base + MiB(4));

    lo = base;
    hi = base + WINDOW_GRANULE;
    gpu_window_merge_grow(&lo, &hi, base + MiB(32), base + WINDOW_GRANULE, MiB(32), g, base, block_end);
    CHECK(lo == base && hi == base + WINDOW_GRANULE);

    // Upward geometric progression: 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 MiB.
    u64 cur = MiB(1);
    u32 steps = 0;
    while (cur < WINDOW_GRANULE) {
        lo = base;
        hi = base + cur + g;
        gpu_window_merge_grow(&lo, &hi, base + cur, base + cur + g, cur, g, base, block_end);
        CHECK(lo == base && hi == base + cur * 2);
        cur = hi - lo;
        steps++;
    }
    CHECK(cur == WINDOW_GRANULE && steps == 6);

    // Upward clamp at block_end.
    lo = base;
    hi = base + MiB(5);
    gpu_window_merge_grow(&lo, &hi, base + MiB(4), base + MiB(5), MiB(4), g, base, base + MiB(6));
    CHECK(lo == base && hi == base + MiB(6));

    // Downward merge grows downward, then clamps at block_base.
    lo = base + MiB(9);
    hi = base + MiB(14);
    gpu_window_merge_grow(&lo, &hi, base + MiB(9), base + MiB(10), MiB(4), g, base, block_end);
    CHECK(lo == base + MiB(6) && hi == base + MiB(14));

    lo = base + MiB(1);
    hi = base + MiB(6);
    gpu_window_merge_grow(&lo, &hi, base + MiB(1), base + MiB(2), MiB(4), g, base, block_end);
    CHECK(lo == base && hi == base + MiB(6));

    // Crossing past WINDOW_GRANULE steps by WINDOW_LARGE_STEP instead of linear 1 MiB merges.
    lo = base;
    hi = base + MiB(65);
    gpu_window_merge_grow(&lo, &hi, base + MiB(64), base + MiB(65), MiB(64), g, base, block_end);
    CHECK(lo == base && hi == base + MiB(80));

    lo = base;
    hi = base + MiB(65);
    gpu_window_merge_grow(&lo, &hi, base + MiB(60), base + MiB(65), MiB(60), g, base, block_end);
    CHECK(lo == base && hi == base + MiB(76));

    lo = base;
    hi = base + MiB(81);
    gpu_window_merge_grow(&lo, &hi, base + MiB(80), base + MiB(81), MiB(80), g, base, block_end);
    CHECK(lo == base && hi == base + MiB(96));

    // Downward crossing past WINDOW_GRANULE expands downward cleanly.
    lo = base + MiB(31);
    hi = base + MiB(96);
    gpu_window_merge_grow(&lo, &hi, base + MiB(31), base + MiB(32), MiB(64), g, base, block_end);
    CHECK(lo == base + MiB(16) && hi == base + MiB(96));

    // Sizes within one large step of 2^64 saturate instead of wrapping the target below the
    // span (which would silently not grow): growth reaches the aligned top of the block.
    const u64 top = ~0ull & ~(MiB(1) - 1);
    lo = 0;
    hi = top - MiB(4);
    gpu_window_merge_grow(&lo, &hi, MiB(16), hi, ~0ull - MiB(8), g, 0, top);
    CHECK(lo == 0 && hi == top);
}

static void test_rt_structures_reclaim() {
    const u64 B = MiB(64);
    CHECK(rt_block_is_empty(1, 0, B, B));
    CHECK(!rt_block_is_empty(0, 0, B, B));
    CHECK(!rt_block_is_empty(2, 0, B, B));
    CHECK(!rt_block_is_empty(1, 256, B - 256, B));
    CHECK(!rt_block_is_empty(1, 0, B - 256, B));

    // 0 empty blocks: nothing reclaimed.
    u32 spares = 0;
    CHECK(!rt_block_should_reclaim(true, false, &spares, RT_EMPTY_BLOCK_SPARES));
    CHECK(!rt_block_should_reclaim(false, true, &spares, RT_EMPTY_BLOCK_SPARES));
    CHECK(spares == 0);

    // 1 live empty block: kept as spare.
    spares = 0;
    CHECK(!rt_block_should_reclaim(true, true, &spares, RT_EMPTY_BLOCK_SPARES));
    CHECK(spares == 1);

    // 3 live empty blocks interspersed with occupied and vacated slots: lowest live empty kept, next 2
    // reclaimed.
    spares = 0;
    CHECK(!rt_block_should_reclaim(true, false, &spares, RT_EMPTY_BLOCK_SPARES));
    CHECK(!rt_block_should_reclaim(false, false, &spares, RT_EMPTY_BLOCK_SPARES));
    CHECK(!rt_block_should_reclaim(true, true, &spares, RT_EMPTY_BLOCK_SPARES));
    CHECK(spares == 1);
    CHECK(!rt_block_should_reclaim(false, true, &spares, RT_EMPTY_BLOCK_SPARES));
    CHECK(rt_block_should_reclaim(true, true, &spares, RT_EMPTY_BLOCK_SPARES));
    CHECK(rt_block_should_reclaim(true, true, &spares, RT_EMPTY_BLOCK_SPARES));
    CHECK(spares == 1);

    // No spares kept: the first live empty block already goes.
    spares = 0;
    CHECK(rt_block_should_reclaim(true, true, &spares, 0));
    CHECK(spares == 0);

    // The overlap decisions the mapping listener and the same-address reuse in rt_structure_target make
    // (rt_structures.h): a structure is dropped only for a real overlap with the changed span, and a
    // resized structure stays reusable only while it reaches no neighbour.
    CHECK(rt_structure_end(0x1000, 0x400) == 0x1400);
    CHECK(rt_structure_end(0x1000, 0) == 0x1000);
    CHECK(rt_structure_end(~0ull - 0xFF, 0x100) == ~0ull); // saturated, never wrapped below the start
    CHECK(rt_structure_overlaps_range(0x1000, 0x400, 0x1200, 0x1300)); // inside
    CHECK(rt_structure_overlaps_range(0x1000, 0x400, 0x0800, 0x2000)); // containing
    CHECK(rt_structure_overlaps_range(0x1000, 0x400, 0x13FF, 0x1400)); // last byte
    CHECK(!rt_structure_overlaps_range(0x1000, 0x400, 0x1400, 0x1500)); // adjacent after: no overlap
    CHECK(!rt_structure_overlaps_range(0x1000, 0x400, 0x0C00, 0x1000)); // adjacent before: no overlap
    CHECK(!rt_structure_overlaps_range(0x1000, 0, 0x1000, 0x1400)); // empty structure range, edge-aligned
    CHECK(!rt_structure_overlaps_range(0x1200, 0, 0x1000, 0x1400)); // empty structure range, interior
    CHECK(!rt_structure_overlaps_range(0x1000, 0x400, 0x1200, 0x1200)); // empty change range, interior
    // A resize from 0x1000 by 0x400 to exactly the neighbour at 0x1400 still fits; one byte over drops it
    // (and the neighbour) through the new-structure path instead of keeping a range over both.
    CHECK(!rt_structure_overlaps_range(0x1400, 0x400, 0x1000, rt_structure_end(0x1000, 0x400)));
    CHECK(rt_structure_overlaps_range(0x1400, 0x400, 0x1000, rt_structure_end(0x1000, 0x401)));

    // Lease pool lifecycle (the header helpers rt_structures.cpp runs under its lock): generations
    // start at 1 so the zero token {} is invalid by construction and can never release slot 0's
    // occupant — the note_dropped({}, {}) case — and a slot recycles only once retired at zero refs.
    CHECK(!rt_lease_valid(RtLease{}));
    CHECK(!rt_lease_valid(rt_lease_none()));
    Array<RtLeaseEntry> pool;
    Array<u32> free_slots;
    u32 a = rt_lease_pool_alloc(pool, free_slots);
    RtLease ta = rt_lease_pool_issue(pool, a);
    RtLease tb = rt_lease_pool_issue(pool, a); // dest + source refs on the one slot
    CHECK(a == 0 && ta.index == a && ta.gen == 1 && rt_lease_valid(ta));
    CHECK(rt_lease_pool_pinned(pool, ta));
    rt_lease_pool_drop(pool, ta);
    CHECK(pool[a].state == RT_LEASE_DROPPED);
    rt_lease_pool_retire(pool, free_slots, ta); // refs outstanding: not recycled yet
    CHECK(pool[a].state == RT_LEASE_RETIRED && free_slots.count == 0);
    CHECK(rt_lease_pool_release(pool, free_slots, &ta)); // 2 -> 1
    CHECK(!rt_lease_valid(ta) && free_slots.count == 0);
    CHECK(rt_lease_pool_release(pool, free_slots, &tb)); // 1 -> 0 at retired: recycled
    CHECK(free_slots.count == 1);
    u32 a2 = rt_lease_pool_alloc(pool, free_slots); // same slot, next generation
    RtLease tc = rt_lease_pool_issue(pool, a2);
    CHECK(a2 == a && tc.gen == 2 && rt_lease_valid(tc));
    RtLease stale = {a, 1};
    CHECK(!rt_lease_pool_release(pool, free_slots, &stale)); // recycled slot rejects the old token
    CHECK(pool[a].refs == 1); // the new occupant is untouched
    RtLease zero = {};
    RtLease none = rt_lease_none();
    CHECK(!rt_lease_pool_release(pool, free_slots, &zero));
    CHECK(!rt_lease_pool_release(pool, free_slots, &none));
    CHECK(pool[a].refs == 1);
    RtLease bundle_copy = tc; // a bundle-inheriting parent's own reference
    rt_lease_pool_acquire(pool, bundle_copy);
    CHECK(pool[a].refs == 2);
    CHECK(rt_lease_pool_release(pool, free_slots, &bundle_copy));
    CHECK(rt_lease_pool_release(pool, free_slots, &tc)); // 0 refs but still live: not recycled
    CHECK(pool[a].refs == 0 && free_slots.count == 0);
    pool.release();
    free_slots.release();

    // Size-class segregation, best-fit suballocation, free-list coalescing, and 16 MiB block reclaim.
    CHECK(rt_block_is_empty(1, 0, RT_BLOCK_BYTES, RT_BLOCK_BYTES));
    CHECK(rt_block_size_class(256) == 0);
    CHECK(rt_block_size_class(RT_MEDIUM_CLASS_FROM - 1) == 0);
    CHECK(rt_block_size_class(RT_MEDIUM_CLASS_FROM) == 1);
    CHECK(rt_block_size_class(RT_OWN_BUFFER_FROM - 256) == 1);

    Array<RtRange> free_list;
    free_list.push({0, RT_BLOCK_BYTES});
    u64 o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0;
    const u64 m1 = 1ull << 20;
    CHECK(rt_range_alloc_best_fit(free_list, 4 * m1, &o0) && o0 == 0);
    CHECK(rt_range_alloc_best_fit(free_list, 1 * m1, &o1) && o1 == 4 * m1);
    CHECK(rt_range_alloc_best_fit(free_list, 2 * m1, &o2) && o2 == 5 * m1);
    CHECK(rt_range_alloc_best_fit(free_list, 1 * m1, &o3) && o3 == 7 * m1);
    CHECK(rt_range_alloc_best_fit(free_list, 8 * m1, &o4) && o4 == 8 * m1);
    CHECK(free_list.count == 0);
    CHECK(!rt_range_alloc_best_fit(free_list, 256, &o0));

    // Standalone inserts (at start, middle, end) leaving holes of 4 MiB, 2 MiB, and 8 MiB.
    rt_range_free(free_list, o2, 2 * m1);
    rt_range_free(free_list, o0, 4 * m1);
    rt_range_free(free_list, o4, 8 * m1);
    CHECK(free_list.count == 3);
    CHECK(free_list[0].offset == 0 && free_list[0].bytes == 4 * m1);
    CHECK(free_list[1].offset == 5 * m1 && free_list[1].bytes == 2 * m1);
    CHECK(free_list[2].offset == 8 * m1 && free_list[2].bytes == 8 * m1);

    // Best-fit picks the tightest hole (2 MiB exact fit at 5 MiB, not first-fit 4 MiB at 0).
    u64 picked = 0;
    CHECK(rt_range_alloc_best_fit(free_list, 2 * m1, &picked) && picked == 5 * m1);
    CHECK(free_list.count == 2);
    // Non-exact best-fit picks 4 MiB at 0 over 8 MiB at 8 MiB.
    CHECK(rt_range_alloc_best_fit(free_list, 3 * m1, &picked) && picked == 0);
    CHECK(free_list.count == 2 && free_list[0].offset == 3 * m1 && free_list[0].bytes == 1 * m1);

    // Coalesce joins_after, joins_before, joins_after, and joins_both back into a full 16 MiB block.
    rt_range_free(free_list, 0, 3 * m1);
    CHECK(free_list.count == 2 && free_list[0].offset == 0 && free_list[0].bytes == 4 * m1);
    rt_range_free(free_list, o1, 1 * m1);
    CHECK(free_list.count == 2 && free_list[0].offset == 0 && free_list[0].bytes == 5 * m1);
    rt_range_free(free_list, o3, 1 * m1);
    CHECK(free_list.count == 2 && free_list[1].offset == 7 * m1 && free_list[1].bytes == 9 * m1);
    rt_range_free(free_list, o2, 2 * m1);
    CHECK(rt_block_is_empty(free_list.count, free_list[0].offset, free_list[0].bytes, RT_BLOCK_BYTES));
    free_list.release();

    u32 spares16 = 0;
    CHECK(!rt_block_should_reclaim(true, true, &spares16, RT_EMPTY_BLOCK_SPARES) && spares16 == 1);
    CHECK(rt_block_should_reclaim(true, true, &spares16, RT_EMPTY_BLOCK_SPARES) && spares16 == 1);

    // Memory structures moved out of is given back once every top-level structure was built after the move.
    Array<RtSubmittedTop> tops;
    CHECK(rt_moves_settled(tops, 5) == 5); // no top-level structure traces anything
    tops.push({0x1000, 5});
    tops.push({0x2000, 3});
    CHECK(rt_moves_settled(tops, 5) == 3); // one still names what the last two moves left
    tops[1].move = 5;
    CHECK(rt_moves_settled(tops, 5) == 5);
    tops.release();
}

// Runs of clear bits: the first one long enough, across words, never past the end.
static void test_tile_find_run() {
    u64 taken[4] = {};
    CHECK(gpu_tile_find_run(taken, 256, 1) == 0 && gpu_tile_find_run(taken, 256, 128) == 0);
    CHECK(gpu_tile_find_run(taken, 256, 256) == 0 && gpu_tile_find_run(taken, 256, 257) == 256);
    taken[0] = 1; // tile 0
    CHECK(gpu_tile_find_run(taken, 256, 1) == 1 && gpu_tile_find_run(taken, 256, 128) == 1);
    taken[0] = 1ull | 1ull << 5 | 1ull << 63;
    CHECK(gpu_tile_find_run(taken, 256, 4) == 1);
    CHECK(gpu_tile_find_run(taken, 256, 5) == 6);
    CHECK(gpu_tile_find_run(taken, 256, 57) == 6);
    CHECK(gpu_tile_find_run(taken, 256, 58) == 64);
    taken[1] = 1ull << 40; // free: 64-103, 105-255
    CHECK(gpu_tile_find_run(taken, 256, 58) == 105);
    taken[0] = ~0ull;
    taken[1] = ~0ull >> 4; // free: 124-255
    CHECK(gpu_tile_find_run(taken, 256, 1) == 124 && gpu_tile_find_run(taken, 256, 128) == 124);
    CHECK(gpu_tile_find_run(taken, 256, 132) == 124 && gpu_tile_find_run(taken, 256, 133) == 256);
    taken[3] = 1ull << 63;
    CHECK(gpu_tile_find_run(taken, 256, 131) == 124 && gpu_tile_find_run(taken, 256, 132) == 256);
    // Against a plain search, for scattered patterns.
    u64 x = 88172645463325252ull;
    for (u32 round = 0; round < 2000; round++) {
        for (u32 w = 0; w < 4; w++) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            taken[w] = round & 1 ? x & (x >> 9) & (x << 5) : x;
        }
        u32 count = 1 + (u32)(x % 24), run = 0, expect = 256;
        for (u32 i = 0; i < 256 && expect == 256; i++) {
            run = (taken[i / 64] >> (i % 64)) & 1 ? 0 : run + 1;
            if (run == count)
                expect = i + 1 - count;
        }
        CHECK(gpu_tile_find_run(taken, 256, count) == expect);
    }
}

static void test_tile_pool_compaction() {
    const u32 H = GPU_TILE_HEAP_TILES;
    const u32 MAX_U = GPU_TEX_COMPACT_MAX_USED;
    const u32 HEAD = GPU_TEX_COMPACT_HEADROOM_TILES;

    // <= 2 eligible heaps: never drain.
    {
        const u32 used[2] = {10, 20};
        const bool elig[2] = {true, true};
        CHECK(gpu_tile_pick_draining_heap(used, elig, 2, H, 0, MAX_U, HEAD) == 2);
    }
    // All heaps above max_used: none picked.
    {
        const u32 used[5] = {600, 700, 800, 900, 1024};
        const bool elig[5] = {true, true, true, true, true};
        CHECK(gpu_tile_pick_draining_heap(used, elig, 5, H, 0, MAX_U, HEAD) == 5);
    }
    // Insufficient headroom: other_free < draining_used + used + 2*H -> none picked.
    {
        const u32 used[4] = {100, 700, 700, 700}; // other_free = 324+324+324 = 972 < 100 + 2048
        const bool elig[4] = {true, true, true, true};
        CHECK(gpu_tile_pick_draining_heap(used, elig, 4, H, 0, MAX_U, HEAD) == 4);
    }
    // Sufficient headroom: picks sparsest live (>0) heap, tie-breaking by lowest slot.
    {
        const u32 used[7] = {43, 1, 2, 1, 210, 800, 1024};
        const bool elig[7] = {true, true, true, true, true, true, true};
        // other_free excluding slot 1 = (1024-43)+(1024-2)+(1024-1)+(1024-210)+(1024-800)+0 = 4064 >= 1+2048
        CHECK(gpu_tile_pick_draining_heap(used, elig, 7, H, 0, MAX_U, HEAD) == 1);
        // Once slot 1 is marked draining (elig[1]=false, draining_used=1), next pick is slot 3 (also 1 tile).
        const bool elig2[7] = {true, false, true, true, true, true, true};
        CHECK(gpu_tile_pick_draining_heap(used, elig2, 7, H, 1, MAX_U, HEAD) == 3);
    }
    // Respects draining_used at the headroom boundary.
    {
        // 4 heaps: slot 0 has 100 used; slots 1..3 have 200 used each -> other_free = 3 * 824 = 2472.
        // 2472 >= draining_used + 100 + 2048 iff draining_used <= 324.
        const u32 used[4] = {100, 200, 200, 200};
        const bool elig[4] = {true, true, true, true};
        CHECK(gpu_tile_pick_draining_heap(used, elig, 4, H, 324, MAX_U, HEAD) == 0);
        CHECK(gpu_tile_pick_draining_heap(used, elig, 4, H, 325, MAX_U, HEAD) == 4);
    }
    // Empty heaps (used==0) are skipped (already handled by empty-heap reclaim).
    {
        const u32 used[5] = {0, 50, 200, 200, 200};
        const bool elig[5] = {true, true, true, true, true};
        CHECK(gpu_tile_pick_draining_heap(used, elig, 5, H, 0, MAX_U, HEAD) == 1);
    }
}

static void test_committed_bitmap_and_ranges() {
    mem_add_write_listener(on_write);
    MemAddressLimits limits = {};

    // 1. Sorted g_mem.ranges: 16 allocations, out-of-order releases, verify lookup + gap walking.
    u8* many[16] = {};
    for (u32 i = 0; i < 16; i++)
        many[i] = (u8*)mem_reserve_placeholder(PAGE, limits, 0, PAGE_READWRITE, 0);
    for (u32 i = 0; i < 16; i++)
        CHECK(many[i] != nullptr && mem_is_tracked(many[i]));
    u32 drop_order[] = {5, 0, 15, 7, 2, 11};
    for (u32 k = 0; k < ARRAY_COUNT(drop_order); k++) {
        u32 idx = drop_order[k];
        CHECK(mem_release(many[idx]));
        many[idx] = nullptr;
    }
    for (u32 i = 0; i < 16; i++) {
        if (!many[i])
            continue;
        MemRange r = {};
        CHECK(mem_query_range(many[i], &r) && r.base == many[i] && r.size == PAGE);
        CHECK(!mem_is_mapped(many[i], PAGE) && !mem_any_mapped(many[i], PAGE));
        CHECK(mem_release(many[i]));
    }

    // 2. Lazy 32 MiB GPU section range: watch uncommitted page -> touch commits 1 MiB granule & arms watch.
    u8* sec = (u8*)mem_alloc_virtual(nullptr, MiB(32), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(sec != nullptr);
    if (sec) {
        g_write_reports = 0;
        mem_watch_writes(sec + MiB(4), PAGE);
        // First read triggers lazy commit of [4 MiB, 5 MiB) and tracking_committed protects [4 MiB, 4 MiB + 64K).
        CHECK(((volatile u8*)sec)[MiB(4) + 7] == 0);
        CHECK(page_readonly(sec + MiB(4)));
        // Write ends watch and makes page writable again.
        ((volatile u8*)sec)[MiB(4) + 7] = 0x55;
        CHECK(g_write_reports == 1 && ((volatile u8*)sec)[MiB(4) + 7] == 0x55 && page_writable(sec + MiB(4)));
        // mem_prepare on already-committed granule is a shared-lock no-op; take/give transitions work directly.
        mem_prepare(sec + MiB(4), PAGE);
        CHECK(mem_take_pages(sec + MiB(4), PAGE) && page_inaccessible(sec + MiB(4)));
        mem_give_pages(sec + MiB(4), PAGE);
        CHECK(page_writable(sec + MiB(4)));
        // First touch is a WRITE on a watched uncommitted granule: the watch reports it, the
        // lazy commit lands the store, and the byte is in title memory afterwards (the upload
        // path reads exactly this host memory; nothing reads back as a zero tile).
        g_write_reports = 0;
        mem_watch_writes(sec + MiB(12), PAGE);
        CHECK(mem_backing_host_ptr(sec + MiB(12), PAGE, false) == nullptr);
        ((volatile u8*)sec)[MiB(12) + 3] = 0xA5;
        CHECK(g_write_reports == 1 && ((volatile u8*)sec)[MiB(12) + 3] == 0xA5);
        // Taken while uncommitted: the access fault reaches the taken listener before any lazy
        // commit could bypass it; it commits through the title address, copies its contents in
        // through the host view and gives back, so the store lands over the copied-back page.
        mem_set_taken_listener(on_taken_prepare);
        g_taken_value = 0x66;
        u32 taken_before = g_taken_calls;
        CHECK(mem_backing_host_ptr(sec + MiB(8), PAGE, false) == nullptr);
        CHECK(mem_take_pages(sec + MiB(8), PAGE));
        ((volatile u8*)sec)[MiB(8) + 9] = 0x77;
        CHECK(g_taken_calls == taken_before + 1 && sec[MiB(8) + 9] == 0x77 && sec[MiB(8)] == 0x66 &&
              page_writable(sec + MiB(8)));
        mem_set_taken_listener(nullptr);
        CHECK(mem_release(sec));
    }

    // 3. Non-section lazy range: decommit middle chunk, watch across gap, re-commit gap, and custom_protect.
    u8* plain = (u8*)mem_alloc_virtual(nullptr, MiB(16), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                       MEM_RANGE_CPU_ACCESS, 0);
    CHECK(plain != nullptr);
    if (plain) {
        // Commit first 3 MiB by touching one byte per 1 MiB granule.
        plain[0] = 1;
        plain[MiB(1)] = 2;
        plain[MiB(2)] = 3;
        CHECK(mem_decommit_virtual(plain + MiB(1), MiB(1)));
        mem_watch_writes(plain, MiB(3));
        CHECK(page_readonly(plain) && page_readonly(plain + MiB(2)));
        // Re-commit middle 1 MiB: tracking_committed must protect it as PAGE_READONLY too.
        CHECK(mem_alloc_virtual(plain + MiB(1), MiB(1), MEM_COMMIT, PAGE_READWRITE, limits, 0, 0) != nullptr);
        CHECK(page_readonly(plain + MiB(1)));
        mem_unwatch_writes(plain, MiB(3));
        CHECK(page_writable(plain) && page_writable(plain + MiB(1)) && page_writable(plain + MiB(2)));

        // Custom protection (e.g. PAGE_EXECUTE_READ) preserved via VirtualQuery fallback after mem_note_custom_protect.
        DWORD old = 0;
        CHECK(VirtualProtect(plain + MiB(1), 4096, PAGE_EXECUTE_READ, &old));
        mem_note_custom_protect(plain + MiB(1));
        mem_watch_writes(plain + MiB(1), PAGE);
        MEMORY_BASIC_INFORMATION mbi = {};
        CHECK(VirtualQuery(plain + MiB(1), &mbi, sizeof(mbi)) && (mbi.Protect & 0xFF) == PAGE_EXECUTE_READ &&
              page_readonly(plain + MiB(1) + 4096));
        mem_unwatch_writes(plain + MiB(1), PAGE);
        CHECK(VirtualQuery(plain + MiB(1), &mbi, sizeof(mbi)) && (mbi.Protect & 0xFF) == PAGE_EXECUTE_READ &&
              page_writable(plain + MiB(1) + 4096));
        CHECK(VirtualProtect(plain + MiB(1), 4096, PAGE_READWRITE, &old));
        CHECK(mem_release(plain));
    }

    mem_remove_write_listener(on_write);
}

static void test_nonmonotonic_frame_watch() {
    mem_add_write_listener(on_write);
    mem_set_store_listener(on_store);
    MemAddressLimits limits = {};
    u64 f[3] = {};
    CHECK(mem_physical_alloc(3, f));
    // Sort frame numbers ascending: f[0] < f[1] < f[2].
    for (u32 i = 0; i < 3; i++) {
        for (u32 j = i + 1; j < 3; j++) {
            if (f[j] < f[i]) {
                u64 t = f[i];
                f[i] = f[j];
                f[j] = t;
            }
        }
    }
    u8* a = (u8*)mem_reserve_placeholder(4 * PAGE, limits, 0, PAGE_READWRITE, 0);
    CHECK(a != nullptr);
    if (a) {
        // Non-monotonic order + duplicate frame within one watch: [hi, lo, mid, lo].
        u64 map[4] = {f[2], f[0], f[1], f[0]};
        CHECK(mem_map_physical(a, 4, map));
        mem_prepare(a, 4 * PAGE);

        // 1. Write to middle VA (lowest frame ID) -> watch must end immediately with 0 store traps.
        g_write_reports = 0;
        g_store_reports = 0;
        mem_watch_writes(a, 4 * PAGE);
        CHECK(page_readonly(a) && page_readonly(a + PAGE) && page_readonly(a + 2 * PAGE) &&
              page_readonly(a + 3 * PAGE));
        ((volatile u8*)a)[PAGE + 7] = 0x42;
        CHECK(g_write_reports == 1 && g_store_reports == 0);
        CHECK(page_writable(a) && page_writable(a + PAGE) && page_writable(a + 2 * PAGE) &&
              page_writable(a + 3 * PAGE));

        // 2. Write to 3rd VA (middle frame ID) -> watch must end immediately with 0 store traps.
        mem_watch_writes(a, 4 * PAGE);
        CHECK(page_readonly(a + 2 * PAGE));
        ((volatile u8*)a)[2 * PAGE + 9] = 0x99;
        CHECK(g_write_reports == 2 && g_store_reports == 0);
        CHECK(page_writable(a) && page_writable(a + PAGE) && page_writable(a + 2 * PAGE) &&
              page_writable(a + 3 * PAGE));

        // 3. Same via mem_watch_and_take_batch multi-page op.
        MemWatchTakeOp op = {a, 4 * PAGE, true, false};
        mem_watch_and_take_batch(&op, 1, 0, nullptr);
        CHECK(page_readonly(a) && page_readonly(a + PAGE) && page_readonly(a + 2 * PAGE));
        ((volatile u8*)a)[PAGE + 3] = 0x11;
        CHECK(g_write_reports == 3 && g_store_reports == 0);
        CHECK(page_writable(a) && page_writable(a + PAGE) && page_writable(a + 2 * PAGE) &&
              page_writable(a + 3 * PAGE));

        CHECK(mem_release(a));
    }
    mem_physical_free(3, f);
    mem_set_store_listener(nullptr);
    mem_remove_write_listener(on_write);
}

// The same frames at two addresses a page (4 KiB) apart in alignment: both see the same bytes, and a write
// through the shifted one ends a watch armed at the other.
static void test_shifted_view() {
    mem_add_write_listener(on_write);
    u64 frames[4];
    CHECK(mem_physical_alloc(4, frames));
    u8* a = (u8*)mem_reserve_placeholder(4 * PAGE, {}, MEM_RANGE_CPU_ACCESS, PAGE_READWRITE, 0);
    u8* v = (u8*)VirtualAlloc(nullptr, 4 * PAGE, MEM_RESERVE, PAGE_NOACCESS); // an address that is free
    CHECK(a && v && VirtualFree(v, 0, MEM_RELEASE));
    u64 split[4] = {frames[0], frames[1], frames[3], frames[2]}; // several views
    CHECK(mem_map_physical(a, 4, split));
    CHECK(mem_map_shifted(v, a + 0x1000, 4 * PAGE - 0x1000));
    for (u64 at = 0x1000; at < 4 * PAGE; at += 0x1000)
        *(volatile u64*)(a + at) = at;
    bool same = true;
    for (u64 at = 0x1000; at < 4 * PAGE; at += 0x1000)
        same &= *(volatile u64*)(v + at - 0x1000) == at;
    CHECK(same);
    g_write_reports = 0;
    mem_watch_writes(a + PAGE, 2 * PAGE);
    CHECK(page_readonly(a + PAGE) && page_readonly(v + PAGE - 0x1000) &&
          page_readonly(v + 3 * PAGE - 0x2000));
    CHECK(page_writable(v + PAGE - 0x2000) && page_writable(v + 3 * PAGE - 0x1000));
    ((volatile u8*)v)[2 * PAGE] = 7;
    CHECK(g_write_reports == 1 && a[2 * PAGE + 0x1000] == 7);
    CHECK(page_writable(a + PAGE) && page_writable(v + PAGE - 0x1000) &&
          page_writable(v + 3 * PAGE - 0x2000));
    // What listeners hear of is the address in the range it shows.
    static const void* s_taken;
    static u64 s_device;
    MemWriteListener on_device = [](u64 base, u64, MemWriteKind kind) {
        if (kind == MEM_DEVICE_WROTE)
            s_device = base;
    };
    mem_set_taken_listener([](const void* addr) {
        s_taken = addr;
        mem_give_pages((const void*)ALIGN_DOWN((u64)addr, (u64)PAGE), PAGE);
    });
    CHECK(mem_take_pages(a + PAGE, PAGE));
    CHECK(((volatile u8*)v)[PAGE + 8] == a[PAGE + 0x1008] && s_taken == a + PAGE + 0x1008);
    CHECK(mem_take_pages(a + PAGE, PAGE));
    ((volatile u8*)v)[PAGE + 16] = 1;
    CHECK(s_taken == a + PAGE + 0x1010);
    CHECK(mem_take_pages(a + PAGE, PAGE));
    mem_end_write_watches(v + PAGE, 1);
    CHECK(s_taken == a + PAGE + 0x1000);
    CHECK(mem_take_pages(a + PAGE, PAGE));
    s_taken = nullptr;
    mem_flush_taken_pages(v + PAGE, 1);
    CHECK(s_taken == a + PAGE + 0x1000);
    mem_set_taken_listener(nullptr);
    mem_add_write_listener(on_device);
    HANDLE done = CreateEventW(nullptr, TRUE, TRUE, nullptr);
    MemSpan span = {(u64)v + PAGE, 0x1000};
    mem_expect_device_writes(done, &span, 1);
    mem_poll_device_writes();
    CHECK(s_device == (u64)a + PAGE + 0x1000);
    mem_remove_write_listener(on_device);
    mem_remove_write_listener(on_write);
}

static void test_backing_host_ptr() {
    MemAddressLimits limits = {};

    // 1. Lazy 32 MiB GPU section: uncommitted returns nullptr without committing; CPU touch or bind commits.
    u8* sec = (u8*)mem_alloc_virtual(nullptr, MiB(32), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(sec != nullptr);
    if (sec) {
        CHECK(mem_backing_host_ptr(sec, PAGE, false) == nullptr);
        CHECK(mem_backing_host_ptr(sec, PAGE, false) == nullptr); // still uncommitted
        sec[0] = 0x5A;
        u8* h0 = mem_backing_host_ptr(sec, PAGE, false);
        CHECK(h0 != nullptr && h0 != sec && h0[0] == 0x5A);
        if (h0) {
            h0[1] = 0xA5;
            CHECK(sec[1] == 0xA5);
        }
        CHECK(mem_backing_host_ptr(sec + MiB(2), PAGE, false) == nullptr);
        u8* h2 = mem_backing_host_ptr(sec + MiB(2), PAGE, true);
        CHECK(h2 != nullptr && h2 != sec + MiB(2));
        CHECK(mem_backing_host_ptr(sec + MiB(2), PAGE, false) == h2);
        if (h2) {
            h2[7] = 0x3C;
            CHECK(sec[MiB(2) + 7] == 0x3C);
        }
        CHECK(mem_release(sec));
    }

    // 2. Small eagerly committed GPU section: bind=false immediately returns host view sharing backing memory.
    u8* small_sec = (u8*)mem_alloc_virtual(nullptr, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                           MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(small_sec != nullptr);
    if (small_sec) {
        u8* hs = mem_backing_host_ptr(small_sec, PAGE, false);
        CHECK(hs != nullptr && hs != small_sec);
        if (hs) {
            small_sec[42] = 0x7E;
            CHECK(hs[42] == 0x7E);
        }
        CHECK(mem_release(small_sec));
    }

    // 3. Reserved-only GPU section: nullptr until explicitly committed.
    u8* res = (u8*)mem_alloc_virtual(nullptr, 2 * PAGE, MEM_RESERVE, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(res != nullptr);
    if (res) {
        CHECK(mem_backing_host_ptr(res, PAGE, false) == nullptr);
        CHECK(mem_alloc_virtual(res, PAGE, MEM_COMMIT, PAGE_READWRITE, limits, 0, 0) != nullptr);
        u8* hr = mem_backing_host_ptr(res, PAGE, false);
        CHECK(hr != nullptr && hr != res);
        CHECK(mem_backing_host_ptr(res + PAGE, PAGE, false) == nullptr);
        CHECK(mem_release(res));
    }

    // 4. Placeholder range: mem_backing_host_ptr always returns nullptr (frames use physical ptr APIs).
    u8* ph = (u8*)mem_reserve_placeholder(PAGE, limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, PAGE_READWRITE, 0);
    CHECK(ph != nullptr);
    if (ph) {
        CHECK(mem_backing_host_ptr(ph, PAGE, false) == nullptr);
        CHECK(mem_backing_host_ptr(ph, PAGE, true) == nullptr);
        CHECK(mem_release(ph));
    }
}

static bool has_va(const u64* vas, u32 count, u64 target) {
    for (u32 i = 0; i < count; i++)
        if (vas[i] == target)
            return true;
    return false;
}

static void test_frame_aliases_many() {
    mem_add_write_listener(on_write);
    g_write_reports = 0;
    const u32 n = 64;
    MemAddressLimits limits = {};
    u64 pfns[n];
    CHECK(mem_physical_alloc(n, pfns));
    // Mapping a frame at any address is not a new allocation lifetime: aliasing must not move it.
    u32 gen = mem_physical_generation(pfns[0]);
    CHECK(gen != 0);

    u8* r[4] = {};
    bool ok = true;
    for (u32 k = 0; k < 4; k++) {
        r[k] = (u8*)mem_reserve_placeholder(n * PAGE, limits, 0, PAGE_READWRITE, 0);
        ok = ok && r[k] != nullptr;
    }
    CHECK(ok);
    if (ok) {
        for (u32 k = 0; k < 4; k++) {
            CHECK(mem_map_physical(r[k], n, pfns));
            mem_prepare(r[k], n * PAGE);
        }

        // All 4 distinct VAs must be reported for both first and last frames.
        u64 vas[8] = {};
        u32 cnt0 = mem_frame_addresses(pfns[0], vas, ARRAY_COUNT(vas));
        CHECK(cnt0 == 4);
        for (u32 k = 0; k < 4; k++)
            CHECK(has_va(vas, cnt0, (u64)r[k]));
        u32 cnt_last = mem_frame_addresses(pfns[n - 1], vas, ARRAY_COUNT(vas));
        CHECK(cnt_last == 4);
        for (u32 k = 0; k < 4; k++)
            CHECK(has_va(vas, cnt_last, (u64)(r[k] + (n - 1) * PAGE)));

        // Write watch on range 0 must protect all aliases and fire through alias range 2.
        mem_watch_writes(r[0], n * PAGE);
        for (u32 k = 0; k < 4; k++)
            CHECK(page_readonly(r[k] + 17 * PAGE));
        ((volatile u8*)r[2])[17 * PAGE + 11] = 0x55;
        CHECK(g_write_reports == 1 && g_write_base == (u64)r[0] && g_write_size == n * PAGE);
        for (u32 k = 0; k < 4; k++)
            CHECK(page_writable(r[k] + 17 * PAGE));

        // Unmap primary range 0 -> 3 VAs remain (r[1], r[2], r[3]).
        u64 unmap[n];
        for (u32 i = 0; i < n; i++)
            unmap[i] = MEM_INVALID_PFN;
        CHECK(mem_map_physical(r[0], n, unmap));
        u32 cnt = mem_frame_addresses(pfns[0], vas, ARRAY_COUNT(vas));
        CHECK(cnt == 3 && !has_va(vas, cnt, (u64)r[0]) && has_va(vas, cnt, (u64)r[1]) &&
              has_va(vas, cnt, (u64)r[2]) && has_va(vas, cnt, (u64)r[3]));

        // Unmap middle alias range 2 -> 2 VAs remain (r[1], r[3]).
        CHECK(mem_map_physical(r[2], n, unmap));
        cnt = mem_frame_addresses(pfns[0], vas, ARRAY_COUNT(vas));
        CHECK(cnt == 2 && has_va(vas, cnt, (u64)r[1]) && has_va(vas, cnt, (u64)r[3]));

        // Re-map range 0 (reusing alias_free nodes) -> 3 VAs again.
        CHECK(mem_map_physical(r[0], n, pfns));
        cnt = mem_frame_addresses(pfns[0], vas, ARRAY_COUNT(vas));
        CHECK(cnt == 3 && has_va(vas, cnt, (u64)r[0]) && has_va(vas, cnt, (u64)r[1]) &&
              has_va(vas, cnt, (u64)r[3]));

        // Release all 4 ranges -> 0 VAs remain.
        for (u32 k = 0; k < 4; k++)
            CHECK(mem_release(r[k]));
        // Through all the aliasing, unmapping and remapping above, the frame's lifetime never moved.
        CHECK(mem_physical_generation(pfns[0]) == gen);
        CHECK(mem_frame_addresses(pfns[0], vas, ARRAY_COUNT(vas)) == 0);
        CHECK(mem_frame_addresses(pfns[n - 1], vas, ARRAY_COUNT(vas)) == 0);
    } else {
        for (u32 k = 0; k < 4; k++)
            if (r[k])
                mem_release(r[k]);
    }
    mem_physical_free(n, pfns);
    mem_remove_write_listener(on_write);
}

static void test_watch_hash_and_va_index() {
    mem_add_write_listener(on_write);
    mem_set_store_listener(on_store);
    g_write_reports = 0;
    g_dropped_reports = 0;
    g_store_reports = 0;

    const u32 pages = 256; // 16 MiB
    MemAddressLimits limits = {};
    u8* base = (u8*)mem_reserve_placeholder(pages * PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 pfns[pages];
    u64 extra = 0;
    CHECK(base != nullptr && mem_physical_alloc(pages, pfns) && mem_physical_alloc(1, &extra));
    if (base) {
        CHECK(mem_map_physical(base, pages, pfns));
        mem_prepare(base, pages * PAGE);

        // 1. Duplicate-base watches across distinct clients: client-selective unwatch.
        mem_watch_writes(base, PAGE, 0);
        mem_watch_writes(base, PAGE, 1);
        CHECK(page_readonly(base));
        mem_unwatch_writes(base, PAGE, 1);
        CHECK(page_readonly(base)); // client 0 still holds watch
        mem_watch_writes(base, PAGE, 1);
        mem_unwatch_writes(base, PAGE, 0);
        CHECK(page_readonly(base)); // client 1 still holds watch
        mem_unwatch_writes(base, PAGE, 1);
        CHECK(page_writable(base)); // both gone

        // 2. Multi-MiB watch crossing 1 MiB VA bucket boundaries, non-overlapping watch, and overlapping trap.
        u8* span_lo = base + MiB(1) - PAGE;
        u64 span_size = MiB(2) + 2 * PAGE; // [MiB(1)-PAGE, MiB(3)+PAGE)
        mem_watch_writes(span_lo, span_size, 0);
        u8* keep_va = base + MiB(5);
        mem_watch_writes(keep_va, PAGE, 0);
        u8* trap_va = base + MiB(2);
        mem_trap_stores(trap_va, 2 * PAGE); // overlaps remapped page + untouched MiB(2)+PAGE
        CHECK(page_readonly(span_lo) && page_readonly(keep_va) && page_readonly(trap_va + PAGE));

        // 3. Remap a single page at MiB(2): drops the multi-MiB watch across buckets, keeps keep_va & trap.
        g_dropped_reports = 0;
        CHECK(mem_map_physical(base + MiB(2), 1, &extra));
        CHECK(g_dropped_reports == 1);
        CHECK(page_writable(span_lo));           // multi-MiB watch was dropped
        CHECK(page_readonly(keep_va));           // non-overlapping watch stayed armed
        CHECK(page_readonly(trap_va + PAGE));    // store trap stayed armed
        ((volatile u64*)(trap_va + PAGE))[0] = 0x12345678ull;
        CHECK(g_store_reports == 1 && g_store_base == (u64)trap_va && page_readonly(trap_va + PAGE));

        // 4. Write to non-overlapping watch -> fires normally.
        ((volatile u8*)keep_va)[0] = 0x7A;
        CHECK(g_write_reports == 1 && g_write_base == (u64)keep_va && g_write_size == PAGE);
        CHECK(page_writable(keep_va));

        CHECK(mem_release(base));
    }
    mem_physical_free(1, &extra);
    mem_physical_free(pages, pfns);
    mem_set_store_listener(nullptr);
    mem_remove_write_listener(on_write);
}

static void test_mapped_pages_and_direct_copy() {
    mem_set_taken_listener(on_taken);
    MemAddressLimits limits = {};

    // 1. mem_mapped_pages across 70 pages (2 u64 bitmap words) mixing backed, pending, and holes.
    const u32 total = 70;
    u8* sparse = (u8*)mem_reserve_placeholder(total * PAGE, limits, 0, PAGE_READWRITE, 0);
    u8* alias = (u8*)mem_reserve_placeholder(2 * PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 f[10];
    CHECK(sparse && alias && mem_physical_alloc(10, f));
    if (sparse && alias) {
        CHECK(mem_map_physical(sparse + 0 * PAGE, 3, &f[0]));
        CHECK(mem_map_physical(sparse + 65 * PAGE, 5, &f[5]));
        mem_prepare(sparse + 0 * PAGE, 3 * PAGE);
        mem_prepare(sparse + 65 * PAGE, 5 * PAGE);
        // Bind f[4] via alias, leave f[3] unbound; map both as pending at pages 63 & 64.
        CHECK(mem_map_physical(alias, 1, &f[4]));
        mem_prepare(alias, PAGE);
        memset(alias, 0x42, PAGE);
        CHECK(mem_map_physical(sparse + 63 * PAGE, 1, &f[3]));
        CHECK(mem_map_physical(sparse + 64 * PAGE, 1, &f[4]));

        u64 bm[2] = {~0ull, ~0ull};
        u64 count = mem_mapped_pages(sparse, total * PAGE, bm);
        CHECK(count == 10);
        CHECK(bm[0] == (0x7ull | (1ull << 63)));
        CHECK(bm[1] == 0x3Full); // bits 0..5 -> pages 64..69

        // Unaligned sub-range spanning pages 63..66 (4 pages: 63, 64, 65, 66 all mapped).
        u64 sub_bm[1] = {~0ull};
        u64 sub_count = mem_mapped_pages(sparse + 63 * PAGE + 123, 3 * PAGE + 200, sub_bm);
        CHECK(sub_count == 4 && sub_bm[0] == 0xFull);
        CHECK(!mem_physical_bound(f[3])); // querying bitmap must not bind pending frames

        // Ordinary non-placeholder range: every page mapped.
        u8* ord = (u8*)mem_alloc_virtual(nullptr, 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                         MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        CHECK(ord != nullptr);
        if (ord) {
            u64 ord_bm[1] = {0};
            CHECK(mem_mapped_pages(ord, 4 * PAGE, ord_bm) == 4 && ord_bm[0] == 0xFull);
            CHECK(mem_release(ord));
        }

        // 2. Zero-prepare direct physical copy in mem_copy_mapped():
        //    pending bound non-taken frames copy directly from linear view without backing MEM_RESERVE,
        //    while pending bound TAKEN frames still fall back to mem_prepare() + on_taken().
        u8* p = (u8*)mem_reserve_placeholder(4 * PAGE, limits, 0, PAGE_READWRITE, 0);
        u64 df[3];
        CHECK(p && mem_physical_alloc(3, df));
        if (p) {
            CHECK(mem_map_physical(alias, 2, &df[0]));
            mem_prepare(alias, 2 * PAGE);
            memset(alias + 0 * PAGE, 0xA5, PAGE);
            memset(alias + 1 * PAGE, 0x5A, PAGE);

            CHECK(mem_map_physical(p + 0 * PAGE, 3, &df[0])); // df[0..1] bound pending, df[2] unbound pending
            MEMORY_BASIC_INFORMATION mbi = {};
            CHECK(VirtualQuery(p + 0 * PAGE, &mbi, sizeof(mbi)) && mbi.State == MEM_RESERVE);

            u8* dst = (u8*)malloc(4 * PAGE);
            CHECK(dst != nullptr);
            if (dst) {
                memset(dst, 0xCC, 4 * PAGE);
                mem_copy_mapped(dst, p, 3 * PAGE, true);
                CHECK(dst[0 * PAGE + 7] == 0xA5 && dst[1 * PAGE - 1] == 0xA5);
                CHECK(dst[1 * PAGE + 7] == 0x5A && dst[2 * PAGE - 1] == 0x5A);
                CHECK(dst[2 * PAGE + 7] == 0x00 && dst[3 * PAGE - 1] == 0x00);
                CHECK(dst[3 * PAGE] == 0xCC);
                // Direct copy must NOT back p[0..1] (still MEM_RESERVE) and must NOT bind df[2].
                CHECK(VirtualQuery(p + 0 * PAGE, &mbi, sizeof(mbi)) && mbi.State == MEM_RESERVE);
                CHECK(VirtualQuery(p + 1 * PAGE, &mbi, sizeof(mbi)) && mbi.State == MEM_RESERVE);
                CHECK(!mem_physical_bound(df[2]));

                // Unaligned slice inside pending bound frame copies exact bytes without backing.
                memset(dst, 0x11, 4 * PAGE);
                mem_copy_mapped(dst, p + 123, PAGE, false);
                CHECK(dst[0] == 0xA5 && dst[PAGE - 124] == 0xA5 && dst[PAGE - 123] == 0x5A &&
                      dst[PAGE - 1] == 0x5A);
                CHECK(VirtualQuery(p + 0 * PAGE, &mbi, sizeof(mbi)) && mbi.State == MEM_RESERVE);

                // Taken pending bound frame MUST fall back to mem_prepare + on_taken VEH handler.
                g_taken_calls = 0;
                g_taken_value = 0x7E;
                CHECK(mem_take_pages(alias + 1 * PAGE, PAGE));
                memset(dst, 0x22, PAGE);
                mem_copy_mapped(dst, p + 1 * PAGE, PAGE, false);
                CHECK(g_taken_calls == 1 && dst[0] == 0x7E && dst[PAGE - 1] == 0x7E);
                free(dst);
            }
            CHECK(mem_release(p));
            mem_physical_free(3, df);
        }

        CHECK(mem_release(alias));
        CHECK(mem_release(sparse));
    }
    mem_physical_free(10, f);
    mem_set_taken_listener(nullptr);
}

static struct {
    u32 ended;
    u32 dropped;
    u32 device;
    u64 last_base;
    u64 last_size;
    u32 exact_page_count;
} g_client_test[2];

static void on_write_client0(u64 base, u64 size, MemWriteKind kind) {
    if (kind == MEM_WATCH_ENDED) {
        g_client_test[0].ended++;
        g_client_test[0].last_base = base;
        g_client_test[0].last_size = size;
    } else if (kind == MEM_WATCH_DROPPED) {
        g_client_test[0].dropped++;
    } else {
        g_client_test[0].device++;
    }
}

static void on_write_client1(u64 base, u64 size, MemWriteKind kind) {
    if (kind == MEM_WATCH_ENDED) {
        g_client_test[1].ended++;
        g_client_test[1].last_base = base;
        g_client_test[1].last_size = size;
        if (size == PAGE)
            g_client_test[1].exact_page_count++;
    } else if (kind == MEM_WATCH_DROPPED) {
        g_client_test[1].dropped++;
    } else {
        g_client_test[1].device++;
    }
}

static void test_write_listener_client_and_many_reports() {
    memset(g_client_test, 0, sizeof(g_client_test));
    mem_add_write_listener(on_write_client0, 0);
    mem_add_write_listener(on_write_client1, 1);

    // 1. Client isolation: client 0 arms a 16-page (1 MiB) watch, client 1 arms a 1-page watch on page 0.
    // Writing 1 byte to page 0 must deliver only client 0's 1 MiB report to client 0 and only client 1's
    // 64 KiB report to client 1 (zero cross-client contamination).
    u8* range = (u8*)mem_alloc_virtual(nullptr, 80 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE,
                                       {0, 0, 0}, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(range != nullptr);
    if (range) {
        mem_watch_writes(range, 16 * PAGE, 0);
        mem_watch_writes(range, PAGE, 1);
        range[0] = 0x42;
        CHECK(g_client_test[0].ended == 1 && g_client_test[0].last_base == (u64)range &&
              g_client_test[0].last_size == 16 * PAGE);
        CHECK(g_client_test[1].ended == 1 && g_client_test[1].last_base == (u64)range &&
              g_client_test[1].last_size == PAGE);

        // 2. Device writes reach all listeners regardless of client filter.
        HANDLE ev = CreateEventW(nullptr, TRUE, TRUE, nullptr);
        CHECK(ev != nullptr);
        if (ev) {
            MemSpan sp = {(u64)range, PAGE, false};
            mem_expect_device_writes(ev, &sp, 1);
            mem_poll_device_writes();
            CHECK(g_client_test[0].device == 1 && g_client_test[1].device == 1);
        }

        // 3. Unlimited exact reporting (> 64 watches, exercising inline + heap spill in ReportList):
        // arm 80 distinct 64 KiB watches for client 1 and end all of them in one mem_end_write_watches.
        memset(g_client_test, 0, sizeof(g_client_test));
        for (u32 i = 0; i < 80; i++)
            mem_watch_writes(range + (u64)i * PAGE, PAGE, 1);
        mem_end_write_watches(range, 80 * PAGE);
        CHECK(g_client_test[0].ended == 0);
        CHECK(g_client_test[1].ended == 80 && g_client_test[1].exact_page_count == 80);
        for (u32 i = 0; i < 80; i++)
            CHECK(page_writable(range + (u64)i * PAGE));
        CHECK(mem_release(range));
    }

    // 4. Dropped watches are also client-scoped on placeholder remaps.
    u64 pfns[2] = {};
    CHECK(mem_physical_alloc(2, pfns));
    u8* ph = (u8*)mem_reserve_placeholder(2 * PAGE, {0, 0, 0}, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS,
                                          PAGE_READWRITE, 0);
    CHECK(ph != nullptr);
    if (ph) {
        CHECK(mem_map_physical(ph, 1, &pfns[0]));
        ph[0] = 1;
        memset(g_client_test, 0, sizeof(g_client_test));
        mem_watch_writes(ph, PAGE, 1);
        CHECK(mem_map_physical(ph, 1, &pfns[1])); // remapping drops client 1's watch only
        CHECK(g_client_test[0].dropped == 0 && g_client_test[1].dropped == 1);
        CHECK(mem_release(ph));
    }
    mem_physical_free(2, pfns);

    mem_remove_write_listener(on_write_client0);
    mem_remove_write_listener(on_write_client1);
}

static void test_bound_physical_block() {
    u64 f[4] = {};
    CHECK(mem_physical_alloc(4, f));
    u8* gpu_only = (u8*)mem_reserve_placeholder(6 * PAGE, {0, 0, 0}, MEM_RANGE_GPU, PAGE_READWRITE, 0);
    u8* coherent = (u8*)mem_reserve_placeholder(4 * PAGE, {0, 0, 0}, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS,
                                                PAGE_READWRITE, 0);
    CHECK(gpu_only != nullptr && coherent != nullptr);
    if (gpu_only && coherent) {
        // 1. Unmapped pages fail.
        MemBlock blk = {};
        CHECK(!mem_bound_physical_block(gpu_only, PAGE, &blk));

        // 2. Map f[0..3] pending in fl=0x3 gpu_only and f[0..1] in fl=0x7 coherent.
        CHECK(mem_map_physical(gpu_only, 4, f));
        CHECK(mem_map_physical(coherent, 2, f));

        // Unbound frames must fail and stay unbound.
        CHECK(!mem_bound_physical_block(gpu_only, PAGE, &blk));
        CHECK(!mem_physical_bound(f[0]) && !mem_physical_bound(f[1]));

        // 3. Bind ONLY f[0..1] via coherent alias; f[2..3] stay unbound.
        mem_prepare(coherent, 2 * PAGE);
        coherent[0] = 0xAA;
        coherent[PAGE] = 0xBB;
        CHECK(mem_physical_bound(f[0]) && mem_physical_bound(f[1]));
        CHECK(!mem_physical_bound(f[2]) && !mem_physical_bound(f[3]));

        // 4. Query pending fl=0x3 range covering bound f[0..1]: succeeds without binding f[2..3].
        u8* p0 = mem_physical_bound_ptr(f[0]);
        u8* p1 = mem_physical_bound_ptr(f[1]);
        CHECK(p0 != nullptr && p1 != nullptr);
        if (p0 && p1 && p1 == p0 + PAGE) {
            CHECK(mem_bound_physical_block(gpu_only, 2 * PAGE, &blk));
            CHECK(blk.base == gpu_only && blk.size == 2 * PAGE && blk.host == p0);
            CHECK(blk.host[0] == 0xAA && blk.host[PAGE] == 0xBB);
        } else {
            CHECK(mem_bound_physical_block(gpu_only, PAGE, &blk));
            CHECK(blk.base == gpu_only && blk.size == PAGE && blk.host == p0 && blk.host[0] == 0xAA);
        }
        CHECK(!mem_physical_bound(f[2]) && !mem_physical_bound(f[3]));

        // 5. Range reaching unbound f[2] must fail and keep f[2] unbound.
        CHECK(!mem_bound_physical_block(gpu_only, 3 * PAGE, &blk));
        CHECK(!mem_physical_bound(f[2]) && !mem_physical_bound(f[3]));

        // 6. Non-contiguous order [f[1], f[0]] fails for 2 pages, succeeds for single page.
        u64 rev[2] = {f[1], f[0]};
        CHECK(mem_map_physical(gpu_only + 4 * PAGE, 2, rev));
        CHECK(!mem_bound_physical_block(gpu_only + 4 * PAGE, 2 * PAGE, &blk));
        CHECK(mem_bound_physical_block(gpu_only + 4 * PAGE, PAGE, &blk));
        CHECK(blk.base == gpu_only + 4 * PAGE && blk.size == PAGE && blk.host == p1 && blk.host[0] == 0xBB);

        CHECK(mem_release(coherent));
        CHECK(mem_release(gpu_only));
    } else {
        if (coherent)
            mem_release(coherent);
        if (gpu_only)
            mem_release(gpu_only);
    }
    mem_physical_free(4, f);
}

static volatile long g_alias_watch_ended = 0;

static void on_alias_watch(u64, u64, MemWriteKind kind) {
    if (kind == MEM_WATCH_ENDED)
        InterlockedIncrement(&g_alias_watch_ended);
}

static void test_backing_alias_preserves_watch() {
    const u32 kClient = 0x414C4953u;
    g_alias_watch_ended = 0;
    mem_add_write_listener(on_alias_watch, kClient);

    // 1. Placeholder physical-backed range (pending until mem_prepare).
    u8* ph = (u8*)mem_alloc_physical_backed(2 * PAGE, {0, 0, 0}, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS,
                                            PAGE_READWRITE, 0);
    CHECK(ph != nullptr);
    if (ph) {
        mem_watch_writes(ph, KiB(4), kClient);
        mem_prepare(ph, PAGE);
        MemBlock blk = {};
        CHECK(mem_backing_block(ph, &blk));
        CHECK(blk.host != ph && blk.base <= ph && blk.base + blk.size >= ph + PAGE);
        u8* alias = blk.host + (ph - blk.base);
        u64 sentinel = 0x1122334455667788ull;
        memcpy(alias, &sentinel, sizeof(sentinel));
        CHECK(g_alias_watch_ended == 0);
        u64 read_back = 0;
        memcpy(&read_back, ph, sizeof(read_back));
        CHECK(read_back == sentinel);
        // Direct write through title VA must still trip the armed watch.
        *(volatile u64*)(ph + 64) = 0xAABBCCDDEEFF0011ull;
        CHECK(g_alias_watch_ended == 1);
        CHECK(mem_release(ph));
    }

    // 2. GPU section range (both immediate and lazy commit).
    g_alias_watch_ended = 0;
    u8* sec = (u8*)mem_alloc_virtual(nullptr, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, {0, 0, 0},
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(sec != nullptr);
    if (sec) {
        mem_watch_writes(sec, KiB(4), kClient);
        mem_prepare(sec, PAGE);
        MemBlock blk = {};
        CHECK(mem_backing_block(sec, &blk));
        CHECK(blk.host != sec && blk.base <= sec && blk.base + blk.size >= sec + PAGE);
        u8* alias = blk.host + (sec - blk.base);
        u64 sentinel = 0x9988776655443322ull;
        memcpy(alias, &sentinel, sizeof(sentinel));
        CHECK(g_alias_watch_ended == 0);
        u64 read_back = 0;
        memcpy(&read_back, sec, sizeof(read_back));
        CHECK(read_back == sentinel);
        // Direct write through title VA must still trip the armed watch.
        *(volatile u64*)(sec + 64) = 0x123456789ABCDEF0ull;
        CHECK(g_alias_watch_ended == 1);
        CHECK(mem_release(sec));
    }

    mem_remove_write_listener(on_alias_watch);
}

struct ConcurrentWatchStress {
    u8* sec;
    u8* ph_a;
    u8* ph_b;
    u32 sec_chunks;
    u32 ph_pages;
    u32 writer_id;
    u32 iters;
    volatile long* stop;
};

static const u32 kStressClient = 0x53545253u;
static const u32 kStressClient2 = 0x53545232u;
static volatile long g_stress_watch_reports = 0;

static void on_stress_write(u64, u64, MemWriteKind kind) {
    if (kind == MEM_WATCH_ENDED)
        InterlockedIncrement(&g_stress_watch_reports);
}

static void on_stress_taken(const void* addr) {
    u64 page = ALIGN_DOWN((u64)addr, PAGE);
    mem_give_pages((const void*)page, PAGE);
}

static DWORD WINAPI concurrent_writer_thread(void* arg) {
    ConcurrentWatchStress* st = (ConcurrentWatchStress*)arg;
    u32 tid = st->writer_id;
    for (u32 it = 0; it < st->iters; it++) {
        u32 chunk = (it * 7 + tid * 3) % st->sec_chunks;
        // Write to a writer-unique 8-byte slot inside both a shared chunk and a stripe-straddling chunk.
        u64 val = ((u64)(tid + 1) << 32) | (u64)(it + 1);
        volatile u64* sec_p = (volatile u64*)(st->sec + (u64)chunk * KiB(16) + (u64)tid * 16);
        *sec_p = val;
        // Also write into the same page across all writers to force simultaneous VEH collisions.
        volatile u64* hot_p = (volatile u64*)(st->sec + (u64)(it % 4) * KiB(16) + 512 + (u64)tid * 16);
        *hot_p = val;
        // Alternate writes across primary placeholder range and its alias.
        u32 pg = (it + tid) % st->ph_pages;
        u8* target = ((it ^ tid) & 1) ? st->ph_b : st->ph_a;
        volatile u64* ph_p = (volatile u64*)(target + (u64)pg * PAGE + (u64)tid * 16);
        *ph_p = val ^ 0xA5A5A5A5A5A5A5A5ull;
    }
    return 0;
}

static DWORD WINAPI concurrent_rearm_thread(void* arg) {
    ConcurrentWatchStress* st = (ConcurrentWatchStress*)arg;
    u32 round = 0;
    while (!InterlockedCompareExchange(st->stop, 0, 0)) {
        MemWatchTakeOp ops[40];
        u32 n = 0;
        for (u32 i = 0; i < 16 && n < ARRAY_COUNT(ops); i++) {
            u32 c = (round + i) % st->sec_chunks;
            ops[n++] = {st->sec + (u64)c * KiB(16), KiB(16), true, false};
        }
        // Include a run straddling a 512 KiB stripe boundary.
        ops[n++] = {st->sec + KiB(512) - KiB(8), KiB(32), true, false};
        for (u32 p = 0; p < st->ph_pages && n < ARRAY_COUNT(ops); p++) {
            bool do_take = ((round + p) & 7) == 0;
            ops[n++] = {st->ph_a + (u64)p * PAGE, PAGE, true, do_take};
        }
        mem_watch_and_take_batch(ops, n, kStressClient, nullptr);
        if ((round & 3) == 0) {
            u32 p = round % st->ph_pages;
            mem_take_pages(st->ph_b + (u64)p * PAGE, PAGE);
            mem_give_pages(st->ph_a + (u64)p * PAGE, PAGE);
        }
        round++;
    }
    return 0;
}

static DWORD WINAPI concurrent_rearm2_thread(void* arg) {
    ConcurrentWatchStress* st = (ConcurrentWatchStress*)arg;
    u32 round = 0;
    while (!InterlockedCompareExchange(st->stop, 0, 0)) {
        // Overlap with rearm_thread on identical chunks/frames to exercise 1->2 count and in_flight sync,
        // plus concurrent mem_end_write_watches to verify PTEs are synchronized before return.
        u32 c = round % st->sec_chunks;
        mem_watch_writes(st->sec + (u64)c * KiB(16), KiB(16), kStressClient2);
        mem_watch_writes(st->sec + (u64)c * KiB(16), KiB(16), kStressClient2); // find_watch != NO_NODE path
        u32 p = round % st->ph_pages;
        mem_watch_writes(st->ph_b + (u64)p * PAGE, PAGE, kStressClient2);
        if ((round & 7) == 0)
            mem_end_write_watches(st->sec + (u64)(round % 4) * KiB(16), KiB(16));
        round++;
    }
    return 0;
}

// Stress-tests concurrent VEH write faults, batched re-arming across 512 KiB stripes, aliased
// placeholder frames, overlapping multi-client watches (1->2 / in_flight), and take/give races.
static void test_concurrent_write_watches() {
    const u32 sec_chunks = 64; // 1 MiB (spans two 512 KiB stripes)
    const u32 ph_pages = 8;    // 512 KiB of aliased 64 KiB frames
    MemAddressLimits limits = {};

    u8* sec = (u8*)mem_alloc_virtual(nullptr, (u64)sec_chunks * KiB(16), MEM_RESERVE | MEM_COMMIT,
                                     PAGE_READWRITE, limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    u8* ph_a = (u8*)mem_reserve_placeholder((u64)ph_pages * PAGE, limits,
                                            MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, PAGE_READWRITE, 0);
    u8* ph_b = (u8*)mem_reserve_placeholder((u64)ph_pages * PAGE, limits,
                                            MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, PAGE_READWRITE, 0);
    u64 frames[ph_pages];
    CHECK(sec && ph_a && ph_b && mem_physical_alloc(ph_pages, frames));
    if (!sec || !ph_a || !ph_b)
        return;

    CHECK(mem_map_physical(ph_a, ph_pages, frames));
    CHECK(mem_map_physical(ph_b, ph_pages, frames));
    mem_prepare(sec, (u64)sec_chunks * KiB(16));
    mem_prepare(ph_a, (u64)ph_pages * PAGE);
    mem_prepare(ph_b, (u64)ph_pages * PAGE);
    memset(sec, 0, (u64)sec_chunks * KiB(16));
    memset(ph_a, 0, (u64)ph_pages * PAGE);

    u32 errors_before = log_error_count();
    g_stress_watch_reports = 0;
    mem_add_write_listener(on_stress_write, kStressClient);
    mem_add_write_listener(on_stress_write, kStressClient2);
    mem_set_taken_listener(on_stress_taken);

    volatile long stop = 0;
    ConcurrentWatchStress rearm_arg = {sec, ph_a, ph_b, sec_chunks, ph_pages, 0, 0, &stop};
    HANDLE rearm_h = CreateThread(nullptr, 0, concurrent_rearm_thread, &rearm_arg, 0, nullptr);
    HANDLE rearm2_h = CreateThread(nullptr, 0, concurrent_rearm2_thread, &rearm_arg, 0, nullptr);
    CHECK(rearm_h != nullptr && rearm2_h != nullptr);

    const u32 kWriters = 4;
    const u32 kIters = 1200;
    ConcurrentWatchStress w_args[kWriters];
    HANDLE w_handles[kWriters];
    for (u32 i = 0; i < kWriters; i++) {
        w_args[i] = {sec, ph_a, ph_b, sec_chunks, ph_pages, i, kIters, &stop};
        w_handles[i] = CreateThread(nullptr, 0, concurrent_writer_thread, &w_args[i], 0, nullptr);
        CHECK(w_handles[i] != nullptr);
    }

    WaitForMultipleObjects(kWriters, w_handles, TRUE, INFINITE);
    InterlockedExchange(&stop, 1);
    WaitForSingleObject(rearm_h, INFINITE);
    WaitForSingleObject(rearm2_h, INFINITE);
    for (u32 i = 0; i < kWriters; i++)
        CloseHandle(w_handles[i]);
    CloseHandle(rearm_h);
    CloseHandle(rearm2_h);

    // Clear all remaining watches and taken pages, then verify every page is writable and final values match.
    mem_end_write_watches(sec, (u64)sec_chunks * KiB(16));
    mem_end_write_watches(ph_a, (u64)ph_pages * PAGE);
    mem_give_pages(ph_a, (u64)ph_pages * PAGE);

    CHECK(log_error_count() == errors_before);
    CHECK(g_stress_watch_reports > 0);
    for (u32 p = 0; p < (sec_chunks * KiB(16)) / 4096; p++)
        CHECK(page_writable(sec + (u64)p * 4096));
    for (u32 p = 0; p < (ph_pages * PAGE) / 4096; p++) {
        CHECK(page_writable(ph_a + (u64)p * 4096));
        CHECK(page_writable(ph_b + (u64)p * 4096));
    }
    // Check last written value per writer on the hot chunk and on the last placeholder page each writer hit.
    for (u32 tid = 0; tid < kWriters; tid++) {
        u32 last_it = kIters - 1;
        u64 expected = ((u64)(tid + 1) << 32) | (u64)(last_it + 1);
        u32 last_chunk = (last_it * 7 + tid * 3) % sec_chunks;
        CHECK(*(const volatile u64*)(sec + (u64)last_chunk * KiB(16) + (u64)tid * 16) == expected);
        CHECK(*(const volatile u64*)(sec + (u64)(last_it % 4) * KiB(16) + 512 + (u64)tid * 16) == expected);
        u32 last_pg = (last_it + tid) % ph_pages;
        CHECK(*(const volatile u64*)(ph_a + (u64)last_pg * PAGE + (u64)tid * 16) ==
              (expected ^ 0xA5A5A5A5A5A5A5A5ull));
        CHECK(*(const volatile u64*)(ph_b + (u64)last_pg * PAGE + (u64)tid * 16) ==
              (expected ^ 0xA5A5A5A5A5A5A5A5ull));
    }

    mem_remove_write_listener(on_stress_write);
    mem_set_taken_listener(nullptr);
    CHECK(mem_release(sec));
    CHECK(mem_release(ph_a));
    CHECK(mem_release(ph_b));
    mem_physical_free(ph_pages, frames);
}

struct DirInFlightArg {
    u8* fault_buf;
    u32 pages;
    u32 client;
    volatile long* stop;
};

static DWORD WINAPI dir_inflight_fault_thread(void* param) {
    DirInFlightArg* a = (DirInFlightArg*)param;
    u32 i = 0;
    while (!*a->stop) {
        u8* p = a->fault_buf + (u64)(i % a->pages) * PAGE;
        mem_watch_writes(p, PAGE, a->client);
        *(volatile u64*)p = (u64)i + 1;
        i++;
    }
    return 0;
}

static DWORD WINAPI dir_inflight_end_thread(void* param) {
    DirInFlightArg* a = (DirInFlightArg*)param;
    u32 i = 0;
    while (!*a->stop) {
        u8* p = a->fault_buf + (u64)(i % a->pages) * PAGE;
        // No writability check here: the fault thread may watch the page again at any moment.
        mem_end_write_watches(p, PAGE);
        i++;
    }
    return 0;
}

// Directional in-flight stripe tracking under watch/fault/end races on neighbouring pages: a steady
// watch keeps protecting its page and is still seen armed, nothing logs an error, and once the racing
// threads stop, ending the watches leaves every page writable.
static void test_directional_in_flight_stripes() {
    const u32 kDirClientA = 0x54444931u;
    const u32 kDirClientB = 0x54444932u;
    const u32 fault_pages = 8;
    MemAddressLimits limits = {};
    u8* watch_buf = (u8*)mem_alloc_virtual(nullptr, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                           MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    u8* fault_buf = (u8*)mem_alloc_virtual(nullptr, (u64)fault_pages * PAGE, MEM_RESERVE | MEM_COMMIT,
                                           PAGE_READWRITE, limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(watch_buf && fault_buf);
    if (!watch_buf || !fault_buf)
        return;
    mem_prepare(watch_buf, PAGE);
    mem_prepare(fault_buf, (u64)fault_pages * PAGE);
    memset(watch_buf, 0, PAGE);
    memset(fault_buf, 0, (u64)fault_pages * PAGE);

    // 1. Steady armed watch on watch_buf while another thread continuously triggers relax faults on
    //    fault_buf (which has no active tighten once watched -> faulted): mem_write_watch_armed()
    //    must see armed=true and watch_buf must stay read-only until written.
    u32 errors_before = log_error_count();
    mem_watch_writes(watch_buf, PAGE, kDirClientA);
    CHECK(mem_write_watch_armed(watch_buf, PAGE, kDirClientA));

    volatile long stop = 0;
    DirInFlightArg arg = {fault_buf, fault_pages, kDirClientB, &stop};
    HANDLE fault_h = CreateThread(nullptr, 0, dir_inflight_fault_thread, &arg, 0, nullptr);
    HANDLE end_h = CreateThread(nullptr, 0, dir_inflight_end_thread, &arg, 0, nullptr);
    CHECK(fault_h != nullptr && end_h != nullptr);

    u32 armed_hits = 0;
    for (u32 i = 0; i < 4000; i++) {
        if (mem_write_watch_armed(watch_buf, PAGE, kDirClientA))
            armed_hits++;
        if ((i & 255) == 0)
            SwitchToThread();
    }
    InterlockedExchange(&stop, 1);
    WaitForSingleObject(fault_h, INFINITE);
    WaitForSingleObject(end_h, INFINITE);
    CloseHandle(fault_h);
    CloseHandle(end_h);

    CHECK(armed_hits > 0);
    CHECK(!page_writable(watch_buf));
    *(volatile u64*)watch_buf = 0x123456789abcdef0ull;
    CHECK(page_writable(watch_buf));
    CHECK(*(const volatile u64*)watch_buf == 0x123456789abcdef0ull);
    CHECK(!mem_write_watch_armed(watch_buf, PAGE, kDirClientA));

    mem_end_write_watches(fault_buf, (u64)fault_pages * PAGE);
    for (u32 p = 0; p < fault_pages; p++)
        CHECK(page_writable(fault_buf + (u64)p * PAGE));
    CHECK(log_error_count() == errors_before);

    CHECK(mem_release(watch_buf));
    CHECK(mem_release(fault_buf));
}

struct CoalesceRaceArg {
    u8* buf;
    u32 pages;
    u32 client;
    bool reverse;
    volatile long* stop;
};

static DWORD WINAPI coalesce_race_thread(void* ctx) {
    CoalesceRaceArg* a = (CoalesceRaceArg*)ctx;
    u32 iter = 0;
    while (InterlockedCompareExchange(a->stop, 0, 0) == 0) {
        if (a->reverse) {
            for (u32 p = a->pages; p > 0; p--) {
                u32 idx = p - 1;
                if ((idx & 3u) == (iter & 3u))
                    *(volatile u64*)(a->buf + (u64)idx * PAGE) = (u64)iter + idx;
            }
            mem_unwatch_writes(a->buf, (u64)a->pages * PAGE, a->client);
        } else {
            MemWatchTakeOp ops[64];
            u32 n = a->pages < ARRAY_COUNT(ops) ? a->pages : (u32)ARRAY_COUNT(ops);
            for (u32 i = 0; i < n; i++)
                ops[i] = {a->buf + (u64)i * PAGE, PAGE, true, false};
            mem_watch_and_take_batch(ops, n, a->client, nullptr);
            mem_watch_writes(a->buf, (u64)a->pages * PAGE, a->client);
        }
        iter++;
    }
    return 0;
}

struct RangeChurnArg {
    MemAddressLimits below;
    const void* read;
    volatile long stop;
};

// Holds the range lock shared now and then: the batch then queues behind a change waiting for the lock.
static DWORD WINAPI range_read_thread(void* ctx) {
    RangeChurnArg* a = (RangeChurnArg*)ctx;
    MemRange range;
    while (!a->stop)
        mem_query_range(a->read, &range);
    return 0;
}

static DWORD WINAPI range_churn_thread(void* ctx) {
    RangeChurnArg* a = (RangeChurnArg*)ctx;
    while (!a->stop) {
        void* p = mem_alloc_virtual(nullptr, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, a->below,
                                    MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        if (p)
            mem_release(p);
    }
    return 0;
}

// Ranges added and released before a watched one move it in the range table while a long batch has let go
// of the range lock: its pages are protected all the same.
static void test_batch_while_ranges_move() {
    const u32 kClient = 0x4D4F5645u;
    const u32 host_page = 4096, count = 2048;
    MemAddressLimits limits = {};
    u8* buf = (u8*)mem_alloc_virtual(nullptr, (u64)count * 2 * host_page, MEM_RESERVE | MEM_COMMIT,
                                     PAGE_READWRITE, limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    MemWatchTakeOp* ops = (MemWatchTakeOp*)calloc(count, sizeof(MemWatchTakeOp));
    CHECK(buf && ops);
    if (!buf || !ops)
        return;
    memset(buf, 0, (u64)count * 2 * host_page);
    for (u32 i = 0; i < count; i++) // every other page: a protection call each
        ops[i] = {buf + (u64)i * 2 * host_page, host_page, true, false};
    RangeChurnArg arg = {};
    arg.below.highest = (u64)buf - 1;
    arg.read = buf;
    HANDLE threads[] = {CreateThread(nullptr, 0, range_churn_thread, &arg, 0, nullptr),
                        CreateThread(nullptr, 0, range_read_thread, &arg, 0, nullptr),
                        CreateThread(nullptr, 0, range_read_thread, &arg, 0, nullptr)};
    u32 unprotected = 0;
    for (u32 round = 0; round < 40; round++) {
        mem_watch_and_take_batch(ops, count, kClient, nullptr);
        for (u32 i = 0; i < count; i++)
            unprotected += page_writable((u8*)ops[i].base);
        mem_end_write_watches(buf, (u64)count * 2 * host_page);
    }
    CHECK(unprotected == 0);
    InterlockedExchange(&arg.stop, 1);
    for (HANDLE thread : threads) {
        CHECK(thread && WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0);
        CloseHandle(thread);
    }
    free(ops);
    CHECK(mem_release(buf));
}

// Verifies cross-stripe VirtualProtect coalescing (ascending lock hierarchy), O(1) doubly-linked
// watch index removal across hash rehashes, sharded fault-audit counts, and 64 KiB word-batch
// count/sync fast paths including mixed taken/watched sub-pages.
static void test_tracking_coalesce_and_index() {
    const u32 kClientA = 0x54434F31u;
    const u32 kClientB = 0x54434F32u;
    u32 errors_before = log_error_count();

    // 1. Cross-stripe coalescing, 4 MiB chunk splitting & multi-thread race stress (5 MiB = 80 pages across
    // 10 x 512 KiB stripes).
    {
        const u32 pages = 80;
        MemAddressLimits limits = {};
        u8* buf = (u8*)mem_alloc_virtual(nullptr, (u64)pages * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE,
                                         limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        CHECK(buf != nullptr);
        if (buf) {
            mem_prepare(buf, (u64)pages * PAGE);
            memset(buf, 0, (u64)pages * PAGE);

            // Contiguous multi-stripe batch watch (spans 10 stripes -> coalesced & split across
            // MAX_COALESCE_CHUNK).
            MemWatchTakeOp ops[80];
            for (u32 i = 0; i < pages; i++)
                ops[i] = {buf + (u64)i * PAGE, PAGE, true, false};
            mem_watch_and_take_batch(ops, pages, kClientA, nullptr);
            for (u32 i = 0; i < pages; i++)
                CHECK(!page_writable(buf + (u64)i * PAGE));

            // Concurrent multi-stripe tighten + reverse-order fault/unwatch stress (must not deadlock).
            volatile long stop = 0;
            CoalesceRaceArg a1 = {buf, pages, kClientA, false, &stop};
            CoalesceRaceArg a2 = {buf, pages, kClientB, false, &stop};
            CoalesceRaceArg a3 = {buf, pages, kClientA, true, &stop};
            HANDLE h1 = CreateThread(nullptr, 0, coalesce_race_thread, &a1, 0, nullptr);
            HANDLE h2 = CreateThread(nullptr, 0, coalesce_race_thread, &a2, 0, nullptr);
            HANDLE h3 = CreateThread(nullptr, 0, coalesce_race_thread, &a3, 0, nullptr);
            CHECK(h1 && h2 && h3);
            Sleep(120);
            InterlockedExchange(&stop, 1);
            if (h1) {
                WaitForSingleObject(h1, INFINITE);
                CloseHandle(h1);
            }
            if (h2) {
                WaitForSingleObject(h2, INFINITE);
                CloseHandle(h2);
            }
            if (h3) {
                WaitForSingleObject(h3, INFINITE);
                CloseHandle(h3);
            }

            mem_end_write_watches(buf, (u64)pages * PAGE);
            mem_unwatch_writes(buf, (u64)pages * PAGE, kClientA);
            mem_unwatch_writes(buf, (u64)pages * PAGE, kClientB);
            for (u32 i = 0; i < pages; i++)
                CHECK(page_writable(buf + (u64)i * PAGE));
            CHECK(mem_release(buf));
        }
    }

    // 2. Doubly-linked watch index integrity across rehashes (4,500 4 KiB watches across 18 x 1 MiB buckets).
    {
        const u32 count = 4500;
        const u64 host_page = 4096;
        const u64 bytes = ALIGN_UP((u64)count * host_page, PAGE);
        MemAddressLimits limits = {};
        u8* buf = (u8*)mem_alloc_virtual(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                         MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        CHECK(buf != nullptr);
        if (buf) {
            mem_prepare(buf, bytes);
            memset(buf, 0, bytes);
            MemAuditSnapshot snap_before = {}, snap_after = {};
            CHECK(mem_audit_snapshot(&snap_before, true));

            // Arm 4,500 distinct 4 KiB watches to exercise watch_capacity growth and chained granule/VA
            // buckets.
            MemWatchTakeOp batch[256];
            for (u32 base_i = 0; base_i < count; base_i += 256) {
                u32 n = count - base_i < 256 ? count - base_i : 256;
                for (u32 k = 0; k < n; k++)
                    batch[k] = {buf + (u64)(base_i + k) * host_page, host_page, true, false};
                mem_watch_and_take_batch(batch, n, kClientA, nullptr);
            }
            CHECK(mem_write_watch_armed(buf, host_page, kClientA));
            CHECK(mem_write_watch_armed(buf + (u64)(count - 1) * host_page, host_page, kClientA));

            // Interleaved removal: unwatch i%3==0 (middle/head/tail mix), CPU-fault i%3==1, keep i%3==2.
            for (u32 i = 0; i < count; i++) {
                u8* p = buf + (u64)i * host_page;
                if (i % 3 == 0) {
                    mem_unwatch_writes(p, host_page, kClientA);
                } else if (i % 3 == 1) {
                    *(volatile u32*)p = i + 1;
                }
            }
            for (u32 i = 0; i < count; i++) {
                u8* p = buf + (u64)i * host_page;
                bool expect_armed = (i % 3 == 2);
                CHECK(mem_write_watch_armed(p, host_page, kClientA) == expect_armed);
                CHECK(page_writable(p) == !expect_armed);
            }

            // End remaining watches in bulk and verify every page is writable again.
            mem_end_write_watches(buf, bytes);
            for (u32 i = 0; i < count; i++) {
                u8* p = buf + (u64)i * host_page;
                CHECK(!mem_write_watch_armed(p, host_page, kClientA));
                CHECK(page_writable(p));
            }

            CHECK(mem_audit_snapshot(&snap_after, true));
            u64 cat_tot = 0, out_tot = 0, cath_tot = 0, outh_tot = 0;
            for (u32 i = 0; i != MEM_AUDIT_CATEGORY_COUNT; i++) {
                cat_tot += snap_after.cat[i];
                cath_tot += snap_after.cat_handled[i];
            }
            for (u32 i = 0; i != 5; i++) {
                out_tot += snap_after.outcome[i];
                outh_tot += snap_after.outcome_handled[i];
            }
            CHECK(cat_tot == out_tot && cath_tot == outh_tot);
            CHECK(snap_after.outcome_handled[3] >= count / 3); // tracked write faults
            CHECK(mem_release(buf));
        }
    }

    // 3. 64 KiB word-batch fast paths + stacked watches + mixed taken/watched sub-page fallback.
    {
        MemAddressLimits limits = {};
        u8* buf = (u8*)mem_alloc_virtual(nullptr, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                         MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        CHECK(buf != nullptr);
        if (buf) {
            mem_prepare(buf, PAGE);
            memset(buf, 0, PAGE);

            // Single 64 KiB 0 -> 1 -> 0 fast path.
            mem_watch_writes(buf, PAGE, kClientA);
            CHECK(!page_writable(buf));
            mem_unwatch_writes(buf, PAGE, kClientA);
            CHECK(page_writable(buf));

            // Stacked dual-client 0 -> 1 -> 2 -> 1 -> 0 (must stay RO until second client unwatches).
            mem_watch_writes(buf, PAGE, kClientA);
            mem_watch_writes(buf, PAGE, kClientB);
            CHECK(!page_writable(buf));
            mem_unwatch_writes(buf, PAGE, kClientA);
            CHECK(!page_writable(buf));
            mem_unwatch_writes(buf, PAGE, kClientB);
            CHECK(page_writable(buf));

            // Mixed 4 KiB taken + 64 KiB watched: write to untaken sub-page ends watch, taken stays NOACCESS.
            mem_watch_writes(buf, PAGE, kClientA);
            CHECK(mem_take_pages(buf + 4096, 4096));
            *(volatile u32*)(buf + 8192) = 0x55AAu;
            CHECK(page_writable(buf));
            CHECK(page_writable(buf + 8192));
            CHECK(!page_writable(buf + 4096));
            MEMORY_BASIC_INFORMATION mbi = {};
            CHECK(VirtualQuery(buf + 4096, &mbi, sizeof(mbi)) && (mbi.Protect & 0xFF) == PAGE_NOACCESS);
            mem_give_pages(buf + 4096, 4096);
            CHECK(page_writable(buf + 4096));
            CHECK(mem_release(buf));
        }
    }

    CHECK(log_error_count() == errors_before);
}

struct RaceStormCtx {
    u8* base;
    u32 page_count;
    u32 id;
    volatile long* stop;
    volatile LONG64* writes;
    volatile long* writing; // writers that wrote once
};

static DWORD WINAPI race_storm_writer(void* arg) {
    RaceStormCtx* c = (RaceStormCtx*)arg;
    u32 iter = 0;
    while (*(const volatile long*)c->stop == 0) {
        u32 p = (iter + c->id) % c->page_count;
        u32 off = (c->id * 64u) + ((iter & 15u) * 256u);
        *(volatile u32*)(c->base + (u64)p * PAGE + off) = iter ^ (c->id << 24);
        if (!iter)
            InterlockedIncrement(c->writing);
        iter++;
    }
    InterlockedAdd64(c->writes, (LONG64)iter);
    return 0;
}

static volatile u64 g_test_unclaimed_page = 0;
static volatile long g_test_unclaimed_hits = 0;

static LONG CALLBACK test_unclaimed_veh(EXCEPTION_POINTERS* ep) {
    const EXCEPTION_RECORD* e = ep->ExceptionRecord;
    if (e->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && e->NumberParameters >= 2) {
        u64 page = (u64)e->ExceptionInformation[1] & ~(u64)(4096u - 1u);
        if (page && page == g_test_unclaimed_page) {
            DWORD old = 0;
            VirtualProtect((void*)page, 4096u, PAGE_READWRITE, &old);
            InterlockedIncrement(&g_test_unclaimed_hits);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

// Served stores: a small store to a page only the serving client watches goes through with the watch
// still armed and is reported as served; a second store to the page right after ends the watch, as does
// any store where another client watches too. Seen through another address of the frame, the report names
// the watch's own address.
static volatile u32 g_served_reports, g_served_ended;
static volatile u64 g_served_base, g_served_size;

static void on_write_served(u64 base, u64 size, MemWriteKind kind) {
    if (kind == MEM_STORE_SERVED) {
        g_served_reports = g_served_reports + 1;
        g_served_base = base;
        g_served_size = size;
    } else if (kind == MEM_WATCH_ENDED) {
        g_served_ended = g_served_ended + 1;
    }
}

static void test_served_stores() {
    const u32 client = 7;
    PatchedStores code = patched_stores_make();
    CHECK(code.ok);
    if (!code.ok)
        return;
    mem_add_write_listener(on_write_served, client);
    mem_serve_stores(client);
    MemAddressLimits limits = {};
    u8* a = (u8*)mem_reserve_placeholder(2 * PAGE, limits, 0, PAGE_READWRITE, 0);
    u8* b = (u8*)mem_reserve_placeholder(2 * PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 frames[2];
    CHECK(a && b && mem_physical_alloc(2, frames));
    if (a && b) {
        CHECK(mem_map_physical(a, 2, frames));
        CHECK(mem_map_physical(b + PAGE, 1, frames)); // frame 0 again
        memset(a, 0, 2 * PAGE);

        // Unwatched memory: the patched stores do what the instructions do, flags included.
        u64 served = mem_stores_served();
        u32 plain[4] = {0, 2, 1, 0x10};
        code.store32(&plain[0], 0xCAFE0001u);
        CHECK(plain[0] == 0xCAFE0001u);
        CHECK(code.dec_is_zero(&plain[1]) == 0 && plain[1] == 1 && code.dec_is_zero(&plain[1]) == 1 && plain[1] == 0);
        CHECK(code.dec_branch(&plain[2]) == 1 && plain[2] == 0 && code.dec_branch(&plain[2]) == 0);
        code.or8(&plain[3]);
        CHECK(plain[3] == 0x11 && code.exchange_add(&plain[3], 0x100) == 0x11 && plain[3] == 0x111);
        u64 two[2] = {0, 0};
        code.store_pair(two, 0x1122334455667788ull);
        CHECK(two[0] == 0x1122334455667788ull && two[1] == two[0]);
        u8 from[32], to[32] = {};
        for (u32 k = 0; k < 32; k++)
            from[k] = (u8)(k * 7 + 1);
        code.copy32(to, from);
        CHECK(!memcmp(to, from, 32));
        memset(to, 0, 32);
        code.copy16(to, from);
        CHECK(!memcmp(to, from, 16) && to[16] == 0);
        CHECK(mem_stores_served() == served && g_served_reports == 0);

        // Watched: every one of them goes through our view, is reported, and leaves the watch armed.
        mem_watch_writes(a, PAGE, client);
        code.store32(a + 0x1230, 0x12345678);
        CHECK(*(volatile u32*)(a + 0x1230) == 0x12345678 && !page_writable(a + 0x1000));
        CHECK(mem_stores_served() == served + 1 && g_served_reports == 1 && g_served_ended == 0);
        CHECK(g_served_base == (u64)a + 0x1000 && g_served_size == 4096);
        CHECK(mem_write_watch_armed(a, PAGE, client));
        *(volatile u32*)(b + PAGE + 0x5008) = 0; // (through the other address, which nothing protects? it is one frame:
                                                 // this plain store ends the watch)
        CHECK(g_served_ended == 1);
        mem_watch_writes(a, PAGE, client);
        g_served_reports = 0;
        g_served_ended = 0;
        code.store32(a + 0x5008, 2);
        CHECK(code.dec_is_zero(a + 0x5008) == 0 && code.dec_is_zero(a + 0x5008) == 1);
        code.store32(a + 0x5008, 1);
        CHECK(code.dec_branch(a + 0x5008) == 1 && code.dec_branch(a + 0x5008) == 0);
        code.or8(a + 0x5010);
        CHECK(code.exchange_add(a + 0x5010, 0x100) == 1 && *(volatile u32*)(a + 0x5010) == 0x101);
        code.copy32(a + 0x5040, from);
        code.copy16(a + 0x5060, from + 16);
        CHECK(!memcmp(a + 0x5040, from, 32) && !memcmp(a + 0x5060, from + 16, 16));
        SetLastError(1234); // stays the code's own
        code.or8(a + 0x5010);
        CHECK(GetLastError() == 1234);
        // One report for the page however many stores reached it, until the client takes its reports.
        CHECK(mem_stores_served() == served + 12 && g_served_reports == 1 && g_served_ended == 0);
        mem_served_reports_taken();
        code.or8(a + 0x5010);
        code.or8(a + 0x5010);
        CHECK(mem_stores_served() == served + 14 && g_served_reports == 2 && g_served_ended == 0);
        CHECK(!page_writable(a + 0x5000) && mem_write_watch_armed(a, PAGE, client));

        // A store at a page's last bytes that would cross into the next goes to its own address.
        // (None here: the patched functions store whole fields inside one page.)

        // Both stores displaced by one jump keep the watch armed, even across a host-page boundary.
        code.store_pair(a + 0x9000, 7);
        CHECK(*(volatile u64*)(a + 0x9000) == 7 && *(volatile u64*)(a + 0x9008) == 7);
        CHECK(g_served_reports == 3 && g_served_ended == 0 && mem_write_watch_armed(a, PAGE, client));
        code.store_pair(a + 0xBFF8, 9);
        CHECK(*(volatile u64*)(a + 0xBFF8) == 9 && *(volatile u64*)(a + 0xC000) == 9);
        CHECK(mem_stores_served() == served + 18 && g_served_reports == 5 && g_served_ended == 0);
        CHECK(g_served_base == (u64)a + 0xC000 && mem_write_watch_armed(a, PAGE, client));

        // Through the frame's other address: the report names the watch's.
        g_served_reports = 0;
        g_served_ended = 0;
        code.store32(b + PAGE + 0x2000, 0xBEEF);
        CHECK(g_served_reports == 1 && g_served_base == (u64)a + 0x2000);
        CHECK(*(volatile u32*)(a + 0x2000) == 0xBEEF && !page_writable(b + PAGE + 0x2000));

        // Another client's watch over the page: the store goes to its own address and ends both.
        mem_watch_writes(a, PAGE, 8);
        g_served_reports = 0;
        code.store32(a + 0x3000, 5);
        CHECK(*(volatile u32*)(a + 0x3000) == 5);
        CHECK(g_served_reports == 0 && g_served_ended == 1 && page_writable(a + 0x3000));
        CHECK(!mem_write_watch_armed(a, PAGE, 8));

        // What stores look at first follows the mapping: an address whose watched frame gives way to another
        // isn't protected any more, one the watched frame is mapped at is.
        CHECK(mem_map_physical(a, 2, frames) && mem_map_physical(b + PAGE, 1, frames));
        mem_watch_writes(b + PAGE, PAGE, client);
        CHECK(mem_write_watched_hint(a, PAGE) && !mem_write_watched_hint(b, PAGE));
        CHECK(mem_map_physical(a, 1, &frames[1]));
        (void)*(volatile u32*)a; // mapped when touched
        CHECK(page_writable(a) && !mem_write_watched_hint(a, PAGE));
        CHECK(mem_map_physical(b, 1, frames));
        (void)*(volatile u32*)b; // mapped when touched
        CHECK(!page_writable(b) && mem_write_watched_hint(b, PAGE));

        CHECK(mem_release(a));
        CHECK(mem_release(b));
        mem_physical_free(2, frames);
    }
    mem_serve_stores(0);
    mem_remove_write_listener(on_write_served);
}

// Threads store through a watch while its client takes its reports and copies what they name, as fast as
// both can: whatever was stored before the client's last look is in its copy.
#define SERVED_RACE_THREADS 6u
static constexpr long SERVED_RACE_ROUNDS = 20000;
static struct {
    PatchedStores code;
    u8* page;
    volatile long reported;
    volatile long go; // the round the threads may run
    volatile long done;
} g_served_race;

static void on_write_served_race(u64, u64, MemWriteKind kind) {
    if (kind == MEM_STORE_SERVED)
        InterlockedExchange(&g_served_race.reported, 1);
}

static DWORD WINAPI served_race_thread(void* parameter) {
    u32 index = (u32)(uptr)parameter;
    for (long round = 1; round <= SERVED_RACE_ROUNDS; round++) {
        // Park only between rounds: a spinning writer can keep the last writer
        // off a small VM's CPUs for a scheduler quantum at every barrier.
        long previous = round - 1;
        while (g_served_race.go == previous)
            WaitOnAddress(&g_served_race.go, &previous, sizeof(previous), INFINITE);
        for (u32 k = 0; k < 3 + index; k++)
            g_served_race.code.store32(g_served_race.page + index * 256 + k * 4, (u32)round);
        InterlockedIncrement(&g_served_race.done);
    }
    return 0;
}

static void test_served_stores_race() {
    const u32 client = 7;
    g_served_race.code = patched_stores_make();
    CHECK(g_served_race.code.ok);
    if (!g_served_race.code.ok)
        return;
    mem_add_write_listener(on_write_served_race, client);
    mem_serve_stores(client);
    MemAddressLimits limits = {};
    u8* a = (u8*)mem_reserve_placeholder(PAGE, limits, 0, PAGE_READWRITE, 0);
    u64 frame;
    CHECK(a && mem_physical_alloc(1, &frame));
    if (a) {
        CHECK(mem_map_physical(a, 1, &frame));
        memset(a, 0, PAGE);
        g_served_race.page = a;
        mem_watch_writes(a, PAGE, client);
        HANDLE threads[SERVED_RACE_THREADS];
        for (u32 i = 0; i < SERVED_RACE_THREADS; i++)
            threads[i] = CreateThread(nullptr, 0, served_race_thread, (void*)(uptr)i, 0, nullptr);
        static u8 copy[4096];
        memset(copy, 0, sizeof(copy));
        u32 lost = 0;
        for (long round = 1; round <= SERVED_RACE_ROUNDS; round++) {
            g_served_race.done = 0;
            InterlockedExchange(&g_served_race.go, round);
            WakeByAddressAll((void*)&g_served_race.go);
            for (bool last = false; !last;) {
                last = g_served_race.done == SERVED_RACE_THREADS;
                if (InterlockedExchange(&g_served_race.reported, 0)) {
                    mem_served_reports_taken();
                    memcpy(copy, a, sizeof(copy));
                }
            }
            lost += memcmp(copy, a, sizeof(copy)) != 0;
        }
        CHECK(lost == 0);
        CHECK(!page_writable(a));
        for (u32 i = 0; i < SERVED_RACE_THREADS; i++) {
            CHECK(WaitForSingleObject(threads[i], 10000) == WAIT_OBJECT_0);
            CloseHandle(threads[i]);
        }
        CHECK(mem_release(a));
        mem_physical_free(1, &frame);
    }
    mem_serve_stores(0);
    mem_remove_write_listener(on_write_served_race);
}

// A store whose fault is stepped over: its thread is held in the handler of the step, about to go on at the
// instruction after the store.
static struct {
    u8* page;
    HANDLE stepped, go_on;
    u64 (*store)(void* at, u64 value);
    u64 result;
} g_step_test;

static LONG CALLBACK step_test_handler(EXCEPTION_POINTERS* ep) {
    const EXCEPTION_RECORD& r = *ep->ExceptionRecord;
    u64 store = (u64)(void*)g_step_test.store;
    if (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION &&
        r.ExceptionInformation[1] - (u64)g_step_test.page < 4096) {
        DWORD old;
        VirtualProtect(g_step_test.page, 4096, PAGE_READWRITE, &old);
        ep->ContextRecord->EFlags |= 0x100; // step over the store
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (r.ExceptionCode == EXCEPTION_SINGLE_STEP && ep->ContextRecord->Rip - store < 16) {
        SetEvent(g_step_test.stepped);
        WaitForSingleObject(g_step_test.go_on, INFINITE);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

static DWORD WINAPI step_test_thread(void*) {
    g_step_test.result = g_step_test.store(g_step_test.page, 41);
    return 0;
}

static void test_patch_while_stepping() {
    // mov [rcx], edx ; lea rax, [rdx+1] ; ret
    static const u8 code[] = {0x89, 0x11, 0x48, 0x8D, 0x42, 0x01, 0xC3, 0xCC};
    u8* m = (u8*)VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
    g_step_test.page = (u8*)VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READONLY);
    CHECK(m && g_step_test.page);
    memcpy(m, code, sizeof(code));
    g_step_test.store = (u64(*)(void*, u64))(void*)m;
    g_step_test.stepped = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g_step_test.go_on = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    void* handler = AddVectoredExceptionHandler(1, step_test_handler);
    HANDLE thread = CreateThread(nullptr, 0, step_test_thread, nullptr, 0, nullptr);
    CHECK(thread && WaitForSingleObject(g_step_test.stepped, 10000) == WAIT_OBJECT_0);
    // The jump would replace the instruction the thread goes on at.
    bool refused = !store_patch_test_site(m, m, sizeof(code), true);
    CHECK(refused);
    CHECK(memcmp(m, code, sizeof(code)) == 0);
    SetEvent(g_step_test.go_on);
    if (!refused)
        return; // it runs into the middle of the jump
    CHECK(WaitForSingleObject(thread, 10000) == WAIT_OBJECT_0);
    CHECK(g_step_test.result == 42 && *(u32*)g_step_test.page == 41);
    // With the thread gone the site can be patched.
    CHECK(store_patch_test_site(m, m, sizeof(code), true));
    CHECK(m[0] == 0xE9);
    CHECK(g_step_test.store(g_step_test.page, 6) == 7 && *(u32*)g_step_test.page == 6);
    RemoveVectoredExceptionHandler(handler);
    CloseHandle(thread);
    CloseHandle(g_step_test.stepped);
    CloseHandle(g_step_test.go_on);
    VirtualFree(g_step_test.page, 0, MEM_RELEASE);
}

static void test_tracking_race_fastpath() {
    const u32 kClientA = 0x52414331u;
    const u32 kClientB = 0x52414332u;
    u32 errors_before = log_error_count();

    // 1. Multi-page 64 KiB aligned count_span / sync_stripe_run_locked across virtual + aliased
    // placeholder ranges (spanning multiple 64 KiB stripes and mixed-count sub-pages).
    {
        MemAddressLimits limits = {};
        const u64 bytes = 8 * PAGE; // 512 KiB = 8 x 64 KiB stripes
        u8* vbuf = (u8*)mem_alloc_virtual(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                          MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        CHECK(vbuf != nullptr);
        if (vbuf) {
            mem_prepare(vbuf, bytes);
            memset(vbuf, 0, bytes);
            // Whole 512 KiB uniform 0 -> 1 -> 0 path, plus mixed partial sub-page in middle.
            mem_watch_writes(vbuf, bytes, kClientA);
            mem_watch_writes(vbuf + 3 * PAGE + 4096, 8192, kClientB);
            for (u32 p = 0; p < 8; p++)
                CHECK(!page_writable(vbuf + (u64)p * PAGE));
            mem_unwatch_writes(vbuf, bytes, kClientA);
            for (u32 p = 0; p < 8; p++) {
                CHECK(page_writable(vbuf + (u64)p * PAGE));
            }
            CHECK(!page_writable(vbuf + 3 * PAGE + 4096));
            CHECK(!page_writable(vbuf + 3 * PAGE + 8192));
            CHECK(page_writable(vbuf + 3 * PAGE + 12288));
            *(volatile u32*)(vbuf + 3 * PAGE + 4096) = 1u;
            CHECK(page_writable(vbuf + 3 * PAGE + 4096));
            CHECK(mem_release(vbuf));
        }

        u64 pfns[8] = {};
        CHECK(mem_physical_alloc(8, pfns));
        u8* a = (u8*)mem_reserve_placeholder(bytes, limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS,
                                             PAGE_READWRITE, 0);
        u8* b = (u8*)mem_reserve_placeholder(bytes, limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS,
                                             PAGE_READWRITE, 0);
        CHECK(a != nullptr && b != nullptr);
        if (a && b) {
            CHECK(mem_map_physical(a, 8, pfns));
            CHECK(mem_map_physical(b, 8, pfns));
            for (u32 p = 0; p < 8; p++)
                *(volatile u32*)(a + (u64)p * PAGE) = p;
            mem_watch_writes(a, bytes, kClientA);
            for (u32 p = 0; p < 8; p++) {
                CHECK(!page_writable(a + (u64)p * PAGE));
                CHECK(!page_writable(b + (u64)p * PAGE));
            }
            *(volatile u32*)(b + 5 * PAGE) = 0x77u;
            for (u32 p = 0; p < 8; p++) {
                CHECK(page_writable(a + (u64)p * PAGE));
                CHECK(page_writable(b + (u64)p * PAGE));
            }
            CHECK(mem_release(b));
            CHECK(mem_release(a));
        }
        mem_physical_free(8, pfns);
    }

    // 2. High-contention multi-thread need_race_check storm: 4 writers hammer the same 4 x 64 KiB
    // placeholder pages while the main thread repeatedly re-arms watches across them.
    {
        MemAddressLimits limits = {};
        const u32 n_pages = 4;
        u64 pfns[n_pages] = {};
        CHECK(mem_physical_alloc(n_pages, pfns));
        u8* ph = (u8*)mem_reserve_placeholder((u64)n_pages * PAGE, limits,
                                              MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, PAGE_READWRITE, 0);
        CHECK(ph != nullptr);
        if (ph) {
            CHECK(mem_map_physical(ph, n_pages, pfns));
            for (u32 p = 0; p < n_pages; p++)
                *(volatile u32*)(ph + (u64)p * PAGE) = 0;

            volatile long stop = 0;
            volatile LONG64 total_writes = 0;
            volatile long writing = 0;
            RaceStormCtx ctx[4] = {};
            HANDLE threads[4] = {};
            for (u32 t = 0; t < 4; t++) {
                ctx[t] = {ph, n_pages, t, &stop, &total_writes, &writing};
                threads[t] = CreateThread(nullptr, 0, race_storm_writer, &ctx[t], 0, nullptr);
                CHECK(threads[t] != nullptr);
            }
            // The storm needs the writers running: re-arming watches already armed is quick enough to end
            // before a thread starts.
            for (u32 ms = 0; writing < 4 && ms < 5000; ms++)
                Sleep(1);
            for (u32 iter = 0; iter < 600; iter++) {
                u32 p = iter % n_pages;
                mem_watch_writes(ph + (u64)p * PAGE, PAGE, kClientA);
                if ((iter & 7u) == 0)
                    SwitchToThread();
            }
            InterlockedExchange(&stop, 1);
            for (u32 t = 0; t < 4; t++) {
                if (threads[t]) {
                    CHECK(WaitForSingleObject(threads[t], 30000) == WAIT_OBJECT_0);
                    CloseHandle(threads[t]);
                }
            }
            mem_end_write_watches(ph, (u64)n_pages * PAGE);
            for (u32 p = 0; p < n_pages; p++)
                CHECK(page_writable(ph + (u64)p * PAGE));
            CHECK(total_writes > 0);
            CHECK(mem_release(ph));
        }
        mem_physical_free(n_pages, pfns);
    }

    CHECK(log_error_count() == errors_before);

    // 3. Repeat-guard safety: writing to a truly PAGE_READONLY page while tracking is active must
    // raise EXCEPTION_ACCESS_VIOLATION (never infinite-loop on need_race_check), both with and
    // without mem_note_custom_protect.
    {
        MemAddressLimits limits = {};
        u8* keep_live = (u8*)mem_alloc_virtual(nullptr, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE,
                                               limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        u8* ro_buf = (u8*)mem_alloc_virtual(nullptr, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE,
                                            limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        CHECK(keep_live != nullptr && ro_buf != nullptr);
        if (keep_live && ro_buf) {
            mem_prepare(keep_live, PAGE);
            mem_prepare(ro_buf, 2 * PAGE);
            mem_watch_writes(keep_live, PAGE, kClientA);

            PVOID veh = AddVectoredExceptionHandler(0, test_unclaimed_veh);
            CHECK(veh != nullptr);
            if (veh) {
                g_test_unclaimed_hits = 0;
                DWORD old = 0;
                CHECK(VirtualProtect(ro_buf, PAGE, PAGE_READONLY, &old) != 0);
                // Raw PAGE_READONLY without mem_note_custom_protect exercises the (page, rip) repeat guard.
                g_test_unclaimed_page = (u64)ro_buf;
                *(volatile u32*)ro_buf = 0xDEADu;
                CHECK(g_test_unclaimed_hits == 1);
                // Explicit mem_note_custom_protect bypasses the fast race path immediately.
                mem_note_custom_protect(ro_buf);
                CHECK(VirtualProtect(ro_buf + PAGE, PAGE, PAGE_READONLY, &old) != 0);
                g_test_unclaimed_page = (u64)(ro_buf + PAGE);
                *(volatile u32*)(ro_buf + PAGE) = 0xBEEFu;
                CHECK(g_test_unclaimed_hits == 2);
                g_test_unclaimed_page = 0;
                RemoveVectoredExceptionHandler(veh);
                CHECK(VirtualProtect(ro_buf, 2 * PAGE, PAGE_READWRITE, &old) != 0);
            }
            mem_unwatch_writes(keep_live, PAGE, kClientA);
            CHECK(mem_release(ro_buf));
            CHECK(mem_release(keep_live));
        }
    }
}

void test_xapu_decode();
void test_xapu_convert();
void test_xdsp();
void test_xma();
void test_layout_addressing();
void test_bcpack();
void test_dstorage_swizzle();
void test_shader_translate();
void test_console_pipeline();
void test_shader_lanes();
void test_shader_cache();
void test_shader_cache_ownership();
void test_shader_dxil_shrink();
void test_shader_schedule();
void test_shader_flow_tails();
void test_pipeline_book();
void test_replay_signature_cache();
void test_pipeline_fixed_intern();
void test_pipeline_variant_publication();
void test_code_store();
void test_warm_pool();
void test_pipeline_store();
void test_warm_prefix_cache();
void test_graphics_pipeline();
void test_submission();
void test_command_args();
void test_shared_tiles();
void test_tile_classes();
void test_texture_source_plan();
void test_reserved_pool();
void test_page_entries();
void test_page_origins();
void test_submit_group();
void test_dxil_writer();
void test_shader_ir();
void test_shader_translate_ir();
void test_dxil_from_ir();
void test_shader_mesh();
void test_shader_graphics();
void test_indirect_check();
void test_page_write();
void test_rt_standin();
void test_view_records();
void test_game_save();
void test_title();
void test_render_scale_profile();
void test_placed_targets();
void test_sync_span_index();
void test_depth_twins();
void test_srgb_uav();
void test_texture_tile_compaction();
void test_pipeline_admission();
void test_static_samplers();
void test_dlss_params();
void test_command_fixups();
void test_profile();
void test_overlay();
void test_root_deserializer();
void test_table_layout();
void test_pixel_link();
void test_launch();
void test_pad_script();
void test_thread_parking();
void test_task_queue();
void test_hid_pad();
void test_user();
void test_live();
void test_message_dialog();
void test_frame_pacing();
void test_clzero();
void test_tls_donor();

static void test_write_watched_hint_boundaries() {
    MemAddressLimits limits = {};
    const u64 k_span = MiB(1); // crosses multiple 256 KiB (64-page * 4 KiB) bitmap words
    u8* buf = (u8*)mem_alloc_virtual(nullptr, k_span, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, limits,
                                     MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
    CHECK(buf != nullptr);
    if (!buf)
        return;
    mem_serve_stores(7);
    CHECK(!mem_write_watched_hint(buf, k_span));
    // Watch a single page at the 256 KiB word boundary (page 64).
    u8* edge = buf + KiB(256);
    mem_watch_writes(edge, PAGE, 7);
    CHECK(mem_write_watched_hint(edge, PAGE));
    CHECK(mem_write_watched_hint(buf, KiB(256) + PAGE)); // straddling range hits watched word
    CHECK(!mem_write_watched_hint(buf, KiB(256)));       // strictly before watched word
    CHECK(!mem_write_watched_hint(edge + PAGE, KiB(256)));
    mem_unwatch_writes(edge, PAGE, 7);
    CHECK(!mem_write_watched_hint(buf, k_span));
    mem_serve_stores(0);
    // Audit regression: (addr + size) overflow saturation must not skip protected-table scan.
    CHECK(!mem_write_watched_hint((const void*)0xFFFFFFFFFFFFF000ull, 0x2000ull));
    // Audit regression: mem_any_protection_active must see plain watches & store traps when g_serve.client == 0.
    CHECK(!mem_any_protection_active(buf, k_span));
    mem_watch_writes(edge, PAGE, 9);
    CHECK(!mem_write_watched_hint(edge, PAGE));       // g_serve.client == 0
    CHECK(mem_any_protection_active(edge, PAGE));       // plain write watch detected
    CHECK(mem_any_protection_active(buf, k_span));
    CHECK(!mem_any_protection_active(buf, KiB(256)));
    mem_unwatch_writes(edge, PAGE, 9);
    CHECK(!mem_any_protection_active(edge, PAGE));
    mem_trap_stores(edge, PAGE);
    CHECK(mem_any_protection_active(edge, PAGE));       // store trap detected
    mem_untrap_stores(edge, PAGE);
    CHECK(!mem_any_protection_active(edge, PAGE));
    // mem_with_writes_held must report active protection inside callback even without watches.
    struct HoldCtx {
        u8* p;
        bool saw_active;
    } hctx = {buf, false};
    CHECK(mem_with_writes_held(buf, PAGE, [](void* ctx) {
        auto* h = (HoldCtx*)ctx;
        h->saw_active = mem_any_protection_active(h->p, PAGE);
    }, &hctx));
    CHECK(hctx.saw_active);
    CHECK(!mem_any_protection_active(buf, PAGE));
    // Audit regression: physical_free spanning a MEM_CHUNK_PAGES boundary (256 MiB / 4096 pages) must succeed.
    CHECK(mem_release(buf));
    const u64 cross_pages = 4098;
    u64* pfns = (u64*)calloc(cross_pages, sizeof(u64));
    if (pfns) {
        if (mem_physical_alloc(cross_pages, pfns))
            mem_physical_free(cross_pages, pfns);
        free(pfns);
    }
}

static void test_log_error_count_and_arg_suppression() {
    log_set_level(LOG_LEVEL_ERROR);
    u32 before = log_error_count();
    volatile long side_effects = 0;
    auto bump = [&]() -> int {
        InterlockedIncrement(&side_effects);
        return 42;
    };
    LOG_T("test", "filtered trace %d", bump());
    LOG_D("test", "filtered debug %d", bump());
    LOG_I("test", "filtered info %d", bump());
    LOG_W("test", "filtered warn %d", bump());
    CHECK(side_effects == 0);
    // LOG_E remains unguarded: even if filtered above ERROR, log_error_count() must still increment.
    log_set_level((LogLevel)(LOG_LEVEL_ERROR + 1));
    LOG_E("test", "counted error while filtered");
    CHECK(log_error_count() == before + 1);
    log_set_level(LOG_LEVEL_WARN);
}

static void run_test(const char* name, void (*test)()) {
    LARGE_INTEGER start, end, frequency;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&start);
    test();
    QueryPerformanceCounter(&end);
    printf("[test] %s: %.3f ms\n", name, (end.QuadPart - start.QuadPart) * 1000.0 / frequency.QuadPart);
    fflush(stdout);
}

#define RUN_TEST(test) run_test(#test, test)

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--cpu-only") == 0)
            cpu_only = true;
    }
    log_init(nullptr, LOG_LEVEL_WARN);
    task_queue_init();
    if (argc == 2 && !strcmp(argv[1], "--network-fixture")) {
        extern int test_network_fixture();
        return test_network_fixture();
    }
    if (argc == 2 && (!strcmp(argv[1], "--account-fixture") || !strcmp(argv[1], "--account-signout-fixture"))) {
        extern int test_account_fixture(bool wait_for_signout);
        return test_account_fixture(!strcmp(argv[1], "--account-signout-fixture"));
    }
    if (!mem_init(GiB(1))) {
        printf("FAIL: mem_init\n");
        return 1;
    }
    mem_add_mapping_listener(on_mapping_changed);
    RUN_TEST(test_audit_classify);
    RUN_TEST(test_va_history);
    RUN_TEST(test_placeholder_release);
    RUN_TEST(test_runs_and_remaps);
    RUN_TEST(test_out_of_order_slices_form_one_block);
    RUN_TEST(test_backed_release);
    RUN_TEST(test_frames_zeroed_on_reuse);
    RUN_TEST(test_frame_lifetime_generation_bench);
    RUN_TEST(test_lazy_backing);
    RUN_TEST(test_pending_pages);
    RUN_TEST(test_lazy_commit);
    RUN_TEST(test_gpu_section_ranges);
    RUN_TEST(test_writes_held);
    RUN_TEST(test_release_after_listeners);
    RUN_TEST(test_gpu_protection);
    RUN_TEST(test_write_watches);
    RUN_TEST(test_watch_counts);
    RUN_TEST(test_store_traps);
    RUN_TEST(test_taken_pages);
    RUN_TEST(test_access_watches);
    RUN_TEST(test_flush_taken_pages);
    RUN_TEST(test_watch_and_take_batch);
    RUN_TEST(test_mapped_copy_and_bound_ptr);
    RUN_TEST(test_committed_bitmap_and_ranges);
    RUN_TEST(test_gpu_window_granule);
    RUN_TEST(test_committed_span);
    RUN_TEST(test_gpu_window_merge_grow);
    RUN_TEST(test_rt_structures_reclaim);
    RUN_TEST(test_tile_pool_compaction);
    RUN_TEST(test_tile_find_run);
    RUN_TEST(test_nonmonotonic_frame_watch);
    RUN_TEST(test_shifted_view);
    RUN_TEST(test_backing_host_ptr);
    RUN_TEST(test_frame_aliases_many);
    RUN_TEST(test_watch_hash_and_va_index);
    RUN_TEST(test_mapped_pages_and_direct_copy);
    RUN_TEST(test_write_listener_client_and_many_reports);
    RUN_TEST(test_bound_physical_block);
    RUN_TEST(test_backing_alias_preserves_watch);
    RUN_TEST(test_concurrent_write_watches);
    RUN_TEST(test_directional_in_flight_stripes);
    RUN_TEST(test_tracking_coalesce_and_index);
    RUN_TEST(test_batch_while_ranges_move);
    RUN_TEST(test_tracking_race_fastpath);
    RUN_TEST(test_served_stores);
    RUN_TEST(test_served_stores_race);
    RUN_TEST(test_patch_while_stepping);
    RUN_TEST(test_device_writes);
    RUN_TEST(test_shared_tiles);
    RUN_TEST(test_tile_classes);
    RUN_TEST(test_texture_source_plan);
    RUN_TEST(test_reserved_pool);
    RUN_TEST(test_page_entries);
    RUN_TEST(test_page_origins);
    RUN_TEST(test_submit_group);
    RUN_TEST(test_xapu_decode);
    RUN_TEST(test_xapu_convert);
    RUN_TEST(test_xdsp);
    RUN_TEST(test_xma);
    RUN_TEST(test_layout_addressing);
    RUN_TEST(test_bcpack);
    RUN_TEST(test_dstorage_swizzle);
    RUN_TEST(test_shader_ir);
    RUN_TEST(test_shader_translate_ir);
    RUN_TEST(test_shader_translate);
    RUN_TEST(test_console_pipeline);
    if (!cpu_only)
        RUN_TEST(test_shader_lanes);
    RUN_TEST(test_shader_cache);
    RUN_TEST(test_shader_cache_ownership);
    RUN_TEST(test_shader_dxil_shrink);
    RUN_TEST(test_shader_schedule);
    RUN_TEST(test_shader_flow_tails);
    RUN_TEST(test_pipeline_book);
    RUN_TEST(test_replay_signature_cache);
    RUN_TEST(test_pipeline_fixed_intern);
    RUN_TEST(test_pipeline_variant_publication);
    RUN_TEST(test_code_store);
    RUN_TEST(test_warm_prefix_cache);
    if (!cpu_only) {
        RUN_TEST(test_warm_pool);
        RUN_TEST(test_pipeline_store);
        RUN_TEST(test_graphics_pipeline);
    }
    RUN_TEST(test_submission);
    if (!cpu_only) {
        RUN_TEST(test_command_args);
        RUN_TEST(test_dxil_writer);
        RUN_TEST(test_dxil_from_ir);
        RUN_TEST(test_shader_mesh);
        RUN_TEST(test_shader_graphics);
        RUN_TEST(test_indirect_check);
        RUN_TEST(test_page_write);
        RUN_TEST(test_rt_standin);
    }
    RUN_TEST(test_view_records);
    RUN_TEST(test_game_save);
    RUN_TEST(test_title);
    RUN_TEST(test_render_scale_profile);
    RUN_TEST(test_profile);
    RUN_TEST(test_overlay);
    RUN_TEST(test_placed_targets);
    RUN_TEST(test_sync_span_index);
    if (!cpu_only) {
        RUN_TEST(test_depth_twins);
        RUN_TEST(test_srgb_uav);
        RUN_TEST(test_texture_tile_compaction);
    }
    RUN_TEST(test_pipeline_admission);
    RUN_TEST(test_static_samplers);
    RUN_TEST(test_dlss_params);
    RUN_TEST(test_command_fixups);
    RUN_TEST(test_root_deserializer);
    RUN_TEST(test_table_layout);
    RUN_TEST(test_pixel_link);
    RUN_TEST(test_launch);
    RUN_TEST(test_pad_script);
    RUN_TEST(test_thread_parking);
    RUN_TEST(test_task_queue);
    RUN_TEST(test_hid_pad);
    RUN_TEST(test_user);
    RUN_TEST(test_live);
    RUN_TEST(test_message_dialog);
    RUN_TEST(test_frame_pacing);
    RUN_TEST(test_clzero);
    RUN_TEST(test_tls_donor);
    RUN_TEST(test_write_watched_hint_boundaries);
    RUN_TEST(test_log_error_count_and_arg_suppression);
    printf("%s (%d failures)\n", g_failures ? "FAILED" : "passed", g_failures);
    return g_failures;
}
