#include "test.h"

#include <stdlib.h>
#include <windows.h>

#include "common/log.h"
#include "core/memory.h"
#include "hle/d3d12/sync_span_index.h"

struct OracleEntry {
    u64 start;
    u64 end;
    void* payload;
};

static u64 rng_next(u64* state) {
    u64 x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static void verify_invariants(const SyncSpanIndex* idx, u32 expected_count) {
    CHECK(idx->count == expected_count);
    u32 total = 0;
    u64 prev_max_start = 0;
    bool have_prev = false;
    for (u32 bi = 0; bi < idx->block_count; bi++) {
        const SyncSpanBlock* b = idx->blocks[bi];
        CHECK(b != nullptr);
        CHECK(b->count >= 1 && b->count <= SYNC_SPAN_BLOCK_CAP);
        CHECK(b->min_start == b->items[0].start);
        if (have_prev)
            CHECK(prev_max_start <= b->min_start);
        u64 max_e = 0;
        for (u32 i = 0; i < b->count; i++) {
            if (i > 0)
                CHECK(b->items[i - 1].start <= b->items[i].start);
            if (b->items[i].end > max_e)
                max_e = b->items[i].end;
        }
        CHECK(b->max_end == max_e);
        prev_max_start = b->items[b->count - 1].start;
        have_prev = true;
        total += b->count;
    }
    CHECK(total == expected_count);
}

static void test_sync_span_index_basic() {
    SyncSpanIndex idx = {};
    verify_invariants(&idx, 0);

    // Empty queries should be no-ops.
    u32 hits = 0;
    sync_span_index_for_each_at_start(&idx, 0x1000, [&](const SyncSpanItem&) { hits++; });
    sync_span_index_for_each_overlap(&idx, 0x1000, 0x2000, [&](const SyncSpanItem&) { hits++; });
    CHECK(hits == 0);
    CHECK(!sync_span_index_remove(&idx, 0x1000, (void*)1));

    // Insert 700 duplicate-start entries (forces multiple splits across block boundaries).
    for (u32 i = 1; i <= 700; i++) {
        u64 end = 0x100000ull + (u64)i * 0x1000ull;
        CHECK(sync_span_index_insert(&idx, 0x100000ull, end, (void*)(uptr)i));
    }
    verify_invariants(&idx, 700);
    CHECK(idx.block_count >= 3);

    u32 at_start_hits = 0;
    u64 payload_sum = 0;
    sync_span_index_for_each_at_start(&idx, 0x100000ull, [&](const SyncSpanItem& it) {
        at_start_hits++;
        payload_sum += (u64)(uptr)it.payload;
    });
    CHECK(at_start_hits == 700);
    CHECK(payload_sum == (u64)700 * 701 / 2);

    // Remove the max_end element (payload 700), then remove half, then all -> blocks become empty and freed.
    CHECK(sync_span_index_remove(&idx, 0x100000ull, (void*)(uptr)700));
    verify_invariants(&idx, 699);
    for (u32 i = 1; i <= 699; i += 2)
        CHECK(sync_span_index_remove(&idx, 0x100000ull, (void*)(uptr)i));
    verify_invariants(&idx, 349);
    for (u32 i = 2; i <= 698; i += 2)
        CHECK(sync_span_index_remove(&idx, 0x100000ull, (void*)(uptr)i));
    verify_invariants(&idx, 0);
    CHECK(idx.block_count == 0);

    sync_span_index_free(&idx);
}

static void test_sync_span_index_randomized() {
    SyncSpanIndex idx = {};
    const u32 max_live = 2400;
    OracleEntry* oracle = (OracleEntry*)malloc(max_live * sizeof(OracleEntry));
    CHECK(oracle != nullptr);
    if (!oracle)
        return;
    u32 live = 0;
    u64 next_id = 1;
    u64 rng = 0x123456789ABCDEF0ull;

    // Seed with 1200 entries across overlapping and duplicate ranges.
    for (u32 i = 0; i < 1200; i++) {
        u64 r = rng_next(&rng);
        u64 start = ((r & 0x3FFull) << 12) + 0x10000000ull; // intentionally creates duplicates
        u64 len = (((r >> 16) & 0x3Full) + 1ull) << 12;
        if ((r >> 32) % 31 == 0)
            len = 0x200000ull; // occasional huge span to stress max_end & max_span pruning
        void* p = (void*)(uptr)(next_id++);
        CHECK(sync_span_index_insert(&idx, start, start + len, p));
        oracle[live++] = {start, start + len, p};
    }
    verify_invariants(&idx, live);

    // 10,000 randomized insert / remove / exact-start / overlap operations verified against oracle.
    for (u32 step = 0; step < 10000; step++) {
        u64 r = rng_next(&rng);
        u32 op = (u32)(r % 10);
        if ((op < 4 && live < max_live) || live == 0) {
            u64 start = (((r >> 8) & 0x7FFull) << 12) + 0x10000000ull;
            u64 len = (((r >> 24) & 0x1Full) + 1ull) << 12;
            if ((r >> 40) % 29 == 0)
                len = 0x300000ull;
            void* p = (void*)(uptr)(next_id++);
            CHECK(sync_span_index_insert(&idx, start, start + len, p));
            oracle[live++] = {start, start + len, p};
        } else if (op < 7) {
            u32 victim = (u32)((r >> 8) % live);
            OracleEntry e = oracle[victim];
            CHECK(sync_span_index_remove(&idx, e.start, e.payload));
            CHECK(!sync_span_index_remove(&idx, e.start, e.payload));
            oracle[victim] = oracle[--live];
        } else if (op < 8) {
            u64 qstart = (r & 1) ? oracle[(u32)((r >> 8) % live)].start
                                 : ((((r >> 12) & 0x7FFull) << 12) + 0x10000000ull);
            u32 got_n = 0, exp_n = 0;
            u64 got_xor = 0, exp_xor = 0;
            sync_span_index_for_each_at_start(&idx, qstart, [&](const SyncSpanItem& it) {
                got_n++;
                got_xor ^= (u64)(uptr)it.payload ^ it.end;
            });
            for (u32 i = 0; i < live; i++) {
                if (oracle[i].start == qstart) {
                    exp_n++;
                    exp_xor ^= (u64)(uptr)oracle[i].payload ^ oracle[i].end;
                }
            }
            CHECK(got_n == exp_n && got_xor == exp_xor);
        } else {
            u64 qstart = (((r >> 8) & 0x7FFull) << 12) + 0x10000000ull;
            u64 qlen = (((r >> 24) & 0xFFull) + 1ull) << 12;
            u64 qend = qstart + qlen;
            u32 got_n = 0, exp_n = 0;
            u64 got_xor = 0, exp_xor = 0;
            sync_span_index_for_each_overlap(&idx, qstart, qend, [&](const SyncSpanItem& it) {
                got_n++;
                got_xor ^= (u64)(uptr)it.payload ^ it.start ^ it.end;
            });
            for (u32 i = 0; i < live; i++) {
                if (oracle[i].start < qend && oracle[i].end > qstart) {
                    exp_n++;
                    exp_xor ^= (u64)(uptr)oracle[i].payload ^ oracle[i].start ^ oracle[i].end;
                }
            }
            CHECK(got_n == exp_n && got_xor == exp_xor);
        }
        if ((step & 1023u) == 1023u)
            verify_invariants(&idx, live);
    }
    verify_invariants(&idx, live);

    // Drain everything and verify empty state.
    while (live > 0) {
        OracleEntry e = oracle[--live];
        CHECK(sync_span_index_remove(&idx, e.start, e.payload));
    }
    verify_invariants(&idx, 0);
    CHECK(idx.block_count == 0);

    free(oracle);
    sync_span_index_free(&idx);
}

static bool sharded_page_writable(const void* p) {
    MEMORY_BASIC_INFORMATION mbi = {};
    return VirtualQuery(p, &mbi, sizeof(mbi)) && mbi.State == MEM_COMMIT &&
           (mbi.Protect & 0xFF) == PAGE_READWRITE;
}

static volatile long g_sh_c0_ended = 0;
static volatile long g_sh_c1_ended = 0;
static volatile long g_sh_dropped = 0;
static volatile long g_sh_stores = 0;

static void sharded_on_write_c0(u64, u64, MemWriteKind kind) {
    if (kind == MEM_WATCH_ENDED)
        InterlockedIncrement(&g_sh_c0_ended);
    else if (kind == MEM_WATCH_DROPPED)
        InterlockedIncrement(&g_sh_dropped);
}

static void sharded_on_write_c1(u64, u64, MemWriteKind kind) {
    if (kind == MEM_WATCH_ENDED)
        InterlockedIncrement(&g_sh_c1_ended);
    else if (kind == MEM_WATCH_DROPPED)
        InterlockedIncrement(&g_sh_dropped);
}

static void sharded_on_store(u64, u64) {
    InterlockedIncrement(&g_sh_stores);
}

struct ShardedStressCtx {
    u8* ph;
    u8* sec;
    u32 ph_pages;
    u32 sec_pages;
    u32 tid;
    volatile long* stop;
    volatile LONG64* writes;
};

static DWORD WINAPI sharded_writer_proc(void* arg) {
    ShardedStressCtx* c = (ShardedStressCtx*)arg;
    u64 rng = 0x9E3779B97F4A7C15ull ^ ((u64)c->tid * 0xBF58476D1CE4E5B9ull);
    u32 iter = 0;
    while (*(const volatile long*)c->stop == 0) {
        u64 r = rng_next(&rng);
        if (r & 1) {
            u32 p = (u32)((r >> 8) % c->ph_pages);
            u32 off = ((u32)(r >> 24) & 15u) * 4096u + (c->tid * 64u);
            *(volatile u32*)(c->ph + (u64)p * MEM_PAGE_SIZE + off) = iter;
        } else {
            u32 p = (u32)((r >> 8) % c->sec_pages);
            u32 off = ((u32)(r >> 24) & 15u) * 4096u + (c->tid * 64u);
            *(volatile u32*)(c->sec + (u64)p * MEM_PAGE_SIZE + off) = iter;
        }
        iter++;
    }
    InterlockedAdd64(c->writes, (LONG64)iter);
    return 0;
}

static DWORD WINAPI sharded_rearm_proc(void* arg) {
    ShardedStressCtx* c = (ShardedStressCtx*)arg;
    const u32 kClientSingle = 0x53483031u;
    const u32 kClientMulti = 0x53483032u;
    u32 iter = 0;
    while (*(const volatile long*)c->stop == 0) {
        if ((c->tid & 1u) == 0) {
            MemWatchTakeOp ops[64];
            for (u32 i = 0; i < 64; i++) {
                u32 p = (iter + i) % c->ph_pages;
                ops[i] = {c->ph + (u64)p * MEM_PAGE_SIZE, MEM_PAGE_SIZE, true, false};
            }
            mem_watch_and_take_batch(ops, 64, kClientSingle, nullptr);
            for (u32 i = 0; i < 64; i++) {
                u32 p = (iter + i) % c->sec_pages;
                ops[i] = {c->sec + (u64)p * MEM_PAGE_SIZE, MEM_PAGE_SIZE, true, false};
            }
            mem_watch_and_take_batch(ops, 64, kClientSingle, nullptr);
        } else {
            u32 p0 = (iter * 7u) % (c->ph_pages - 8);
            mem_watch_writes(c->ph + (u64)p0 * MEM_PAGE_SIZE, 8 * MEM_PAGE_SIZE, kClientMulti);
            u32 s0 = (iter * 5u) % (c->sec_pages - 8);
            mem_watch_writes(c->sec + (u64)s0 * MEM_PAGE_SIZE, 8 * MEM_PAGE_SIZE, kClientMulti);
            if ((iter & 3u) == 0)
                mem_unwatch_writes(c->ph + (u64)p0 * MEM_PAGE_SIZE, 8 * MEM_PAGE_SIZE, kClientMulti);
            if ((iter & 7u) == 0)
                mem_end_write_watches(c->sec + (u64)s0 * MEM_PAGE_SIZE, 4 * MEM_PAGE_SIZE);
        }
        iter++;
    }
    return 0;
}

static void test_sharded_tracking_stress() {
    const u32 kC0 = 0x53484130u;
    const u32 kC1 = 0x53484131u;
    u32 errors_before = log_error_count();

    // 1. Mixed single-granule + multi-granule watch + single-granule store trap on the same page.
    {
        g_sh_c0_ended = 0;
        g_sh_c1_ended = 0;
        g_sh_dropped = 0;
        g_sh_stores = 0;
        mem_add_write_listener(sharded_on_write_c0, kC0);
        mem_add_write_listener(sharded_on_write_c1, kC1);
        mem_set_store_listener(sharded_on_store);

        MemAddressLimits limits = {};
        u8* sec = (u8*)mem_alloc_virtual(nullptr, 16 * MEM_PAGE_SIZE, MEM_RESERVE | MEM_COMMIT,
                                         PAGE_READWRITE, limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        CHECK(sec != nullptr);
        if (sec) {
            mem_prepare(sec, 16 * MEM_PAGE_SIZE);
            memset(sec, 0, 16 * MEM_PAGE_SIZE);
            // Multi-granule watch (8 pages, kC0) + single-granule watch (page 3, kC1) + trap (page 3).
            mem_watch_writes(sec, 8 * MEM_PAGE_SIZE, kC0);
            mem_watch_writes(sec + 3 * MEM_PAGE_SIZE, MEM_PAGE_SIZE, kC1);
            mem_trap_stores(sec + 3 * MEM_PAGE_SIZE + 0x100, sizeof(u64));
            CHECK(mem_write_watch_armed(sec, 8 * MEM_PAGE_SIZE, kC0));
            CHECK(mem_write_watch_armed(sec + 3 * MEM_PAGE_SIZE, MEM_PAGE_SIZE, kC1));
            CHECK(!sharded_page_writable(sec + 3 * MEM_PAGE_SIZE));

            // Writing to page 3 must end BOTH multi (kC0) and single (kC1) watches, keep trap armed,
            // and report the store.
            *(volatile u64*)(sec + 3 * MEM_PAGE_SIZE + 0x100) = 0xABCD1234ull;
            CHECK(g_sh_c0_ended == 1 && g_sh_c1_ended == 1 && g_sh_stores == 1);
            CHECK(!mem_write_watch_armed(sec, 8 * MEM_PAGE_SIZE, kC0));
            CHECK(!mem_write_watch_armed(sec + 3 * MEM_PAGE_SIZE, MEM_PAGE_SIZE, kC1));
            CHECK(sharded_page_writable(sec));
            CHECK(!sharded_page_writable(sec + 3 * MEM_PAGE_SIZE)); // trap stays armed

            mem_untrap_stores(sec + 3 * MEM_PAGE_SIZE + 0x100, sizeof(u64));
            CHECK(sharded_page_writable(sec + 3 * MEM_PAGE_SIZE));
            CHECK(mem_release(sec));
        }
        mem_set_store_listener(nullptr);
        mem_remove_write_listener(sharded_on_write_c0);
        mem_remove_write_listener(sharded_on_write_c1);
    }

    // 2. Placeholder remap va_nonempty_bits accuracy across 64 pages + multi-granule cross-MiB watch.
    {
        g_sh_c0_ended = 0;
        g_sh_c1_ended = 0;
        g_sh_dropped = 0;
        mem_add_write_listener(sharded_on_write_c0, kC0);
        mem_add_write_listener(sharded_on_write_c1, kC1);

        const u32 n = 64;
        MemAddressLimits limits = {};
        u8* ph = (u8*)mem_reserve_placeholder((u64)n * MEM_PAGE_SIZE, limits,
                                              MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, PAGE_READWRITE, 0);
        u64 pfns[n] = {};
        u64 spare[8] = {};
        CHECK(ph != nullptr && mem_physical_alloc(n, pfns) && mem_physical_alloc(8, spare));
        if (ph) {
            CHECK(mem_map_physical(ph, n, pfns));
            mem_prepare(ph, (u64)n * MEM_PAGE_SIZE);
            MemWatchTakeOp ops[n];
            for (u32 i = 0; i < n; i++)
                ops[i] = {ph + (u64)i * MEM_PAGE_SIZE, MEM_PAGE_SIZE, true, false};
            mem_watch_and_take_batch(ops, n, kC1, nullptr);
            // Multi-granule watch spanning pages 14..18 (crosses 1 MiB boundary at page 16).
            mem_watch_writes(ph + 14 * MEM_PAGE_SIZE, 5 * MEM_PAGE_SIZE, kC0);

            // Remap pages 15..22 (8 pages): drops 8 single watches + 1 multi watch = 9 dropped.
            CHECK(mem_map_physical(ph + 15 * MEM_PAGE_SIZE, 8, spare));
            CHECK(g_sh_dropped == 9);
            CHECK(!mem_write_watch_armed(ph + 14 * MEM_PAGE_SIZE, 5 * MEM_PAGE_SIZE, kC0));
            for (u32 i = 15; i < 23; i++)
                CHECK(!mem_write_watch_armed(ph + (u64)i * MEM_PAGE_SIZE, MEM_PAGE_SIZE, kC1));

            // Untouched pages remain read-only and fire on CPU write.
            CHECK(mem_write_watch_armed(ph + 5 * MEM_PAGE_SIZE, MEM_PAGE_SIZE, kC1));
            CHECK(!sharded_page_writable(ph + 5 * MEM_PAGE_SIZE));
            *(volatile u32*)(ph + 5 * MEM_PAGE_SIZE) = 0x55u;
            CHECK(g_sh_c1_ended == 1 && sharded_page_writable(ph + 5 * MEM_PAGE_SIZE));
            CHECK(mem_release(ph));
        }
        mem_physical_free(8, spare);
        mem_physical_free(n, pfns);
        mem_remove_write_listener(sharded_on_write_c0);
        mem_remove_write_listener(sharded_on_write_c1);
    }

    // 3. 8-thread sharded fault + batch re-arm + multi-granule stress (150 ms).
    {
        const u32 kPages = 64;
        MemAddressLimits limits = {};
        u8* ph = (u8*)mem_reserve_placeholder((u64)kPages * MEM_PAGE_SIZE, limits,
                                              MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, PAGE_READWRITE, 0);
        u8* sec = (u8*)mem_alloc_virtual(nullptr, (u64)kPages * MEM_PAGE_SIZE, MEM_RESERVE | MEM_COMMIT,
                                         PAGE_READWRITE, limits, MEM_RANGE_GPU | MEM_RANGE_CPU_ACCESS, 0);
        u64 pfns[kPages] = {};
        CHECK(ph != nullptr && sec != nullptr && mem_physical_alloc(kPages, pfns));
        if (ph && sec) {
            CHECK(mem_map_physical(ph, kPages, pfns));
            mem_prepare(ph, (u64)kPages * MEM_PAGE_SIZE);
            mem_prepare(sec, (u64)kPages * MEM_PAGE_SIZE);
            memset(ph, 0, (u64)kPages * MEM_PAGE_SIZE);
            memset(sec, 0, (u64)kPages * MEM_PAGE_SIZE);

            volatile long stop = 0;
            volatile LONG64 writes = 0;
            ShardedStressCtx wctx[6] = {};
            ShardedStressCtx rctx[2] = {};
            HANDLE threads[8] = {};
            for (u32 i = 0; i < 6; i++) {
                wctx[i] = {ph, sec, kPages, kPages, i, &stop, &writes};
                threads[i] = CreateThread(nullptr, 0, sharded_writer_proc, &wctx[i], 0, nullptr);
                CHECK(threads[i] != nullptr);
            }
            for (u32 i = 0; i < 2; i++) {
                rctx[i] = {ph, sec, kPages, kPages, i, &stop, &writes};
                threads[6 + i] = CreateThread(nullptr, 0, sharded_rearm_proc, &rctx[i], 0, nullptr);
                CHECK(threads[6 + i] != nullptr);
            }
            Sleep(150);
            InterlockedExchange(&stop, 1);
            for (u32 i = 0; i < 8; i++) {
                if (threads[i]) {
                    CHECK(WaitForSingleObject(threads[i], 30000) == WAIT_OBJECT_0);
                    CloseHandle(threads[i]);
                }
            }
            CHECK(writes > 0);
            mem_end_write_watches(ph, (u64)kPages * MEM_PAGE_SIZE);
            mem_end_write_watches(sec, (u64)kPages * MEM_PAGE_SIZE);
            for (u32 i = 0; i < kPages; i++) {
                CHECK(sharded_page_writable(ph + (u64)i * MEM_PAGE_SIZE));
                CHECK(sharded_page_writable(sec + (u64)i * MEM_PAGE_SIZE));
            }
            CHECK(mem_release(ph));
            CHECK(mem_release(sec));
        }
        mem_physical_free(kPages, pfns);
    }

    CHECK(log_error_count() == errors_before);
}

void test_sync_span_index() {
    test_sync_span_index_basic();
    test_sync_span_index_randomized();
    test_sharded_tracking_stress();
}
