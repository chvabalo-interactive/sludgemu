#include "test.h"

#include <stdlib.h>
#include <string.h>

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

void test_sync_span_index() {
    test_sync_span_index_basic();
    test_sync_span_index_randomized();
}
