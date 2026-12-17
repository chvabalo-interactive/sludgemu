// Per-subresource source selection for detiled uploads (hle/d3d12/texture_source_plan.h).

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "core/memory.h"
#include "hle/d3d12/sync_span_index.h"
#include "hle/d3d12/texture_source_plan.h"
#include "test.h"

static void test_extents() {
    // Aligned extent inside the texture is read as-is.
    TxSourceExtent s = tx_source_extent(0x10000, 0x20000, 0x80000);
    CHECK(s.valid);
    CHECK(s.src_off == 0x10000);
    CHECK(s.len == 0x10000);

    // An unaligned start aligns down to 256 bytes, like the whole texture's start.
    s = tx_source_extent(0x10080, 0x10100, 0x80000);
    CHECK(s.valid);
    CHECK(s.src_off == 0x10000);
    CHECK(s.len == 0x100);

    // An extent running past the texture is clamped to the texture's end.
    s = tx_source_extent(0x70000, 0x90000, 0x80000);
    CHECK(s.valid);
    CHECK(s.src_off == 0x70000);
    CHECK(s.len == 0x10000);

    // Nothing inside the texture: invalid.
    CHECK(!tx_source_extent(0x80000, 0x90000, 0x80000).valid); // starts at the end
    CHECK(!tx_source_extent(0x90000, 0xA0000, 0x80000).valid); // past the end
    CHECK(!tx_source_extent(0x10000, 0x10000, 0x80000).valid); // empty
    CHECK(!tx_source_extent(0x20000, 0x10000, 0x80000).valid); // backwards
    CHECK(!tx_source_extent(0, 0x10000, 0).valid);              // no texture

    // Validity is decided before rounding: an extent starting at the (unaligned) end is outside,
    // even though its 256-byte block starts inside.
    CHECK(!tx_source_extent(1000, 2000, 1000).valid);
    s = tx_source_extent(999, 2000, 1000);
    CHECK(s.valid);
    CHECK(s.src_off == 768);
    CHECK(s.len == 232);
}

static void test_kinds() {
    // The existing whole-texture translation decision, per group: direct as translated (page-table
    // and permanent-window results need no held reference), an unheld window stages, else staged.
    CHECK(tx_source_kind(true, true, false, true) == TX_SRC_PT_DIRECT);
    CHECK(tx_source_kind(true, true, true, false) == TX_SRC_PT_DIRECT);
    CHECK(tx_source_kind(true, false, true, false) == TX_SRC_WINDOW_DIRECT); // permanent window
    CHECK(tx_source_kind(true, false, true, true) == TX_SRC_WINDOW_DIRECT);
    CHECK(tx_source_kind(true, false, false, true) == TX_SRC_WINDOW_DIRECT);
    CHECK(tx_source_kind(true, false, false, false) == TX_SRC_STAGED);
    CHECK(tx_source_kind(false, false, false, false) == TX_SRC_STAGED);
    CHECK(tx_source_kind(false, true, true, true) == TX_SRC_STAGED);
}

static void test_staged_packing() {
    // Staged extents pack back to back at placement alignment: title-memory gaps between
    // subresources (here 0x100 bytes and 0xF00 bytes) are not copied.
    u64 off = ~0ull;
    u64 cursor = tx_staged_reserve(0, 0x10080, 512, &off);
    CHECK(off == 0);
    CHECK(cursor == 0x10080);
    cursor = tx_staged_reserve(cursor, 0x100, 512, &off);
    CHECK(off == 0x10200);
    CHECK(cursor == 0x10300);
    cursor = tx_staged_reserve(cursor, 0x2000, 512, &off);
    CHECK(off == 0x10400);
    CHECK(cursor == 0x12400);
}

static void check_next_group(const TxExtentRef* exts, u32 count, u32* pos, TxGroup* g, u64 off, u64 len,
                             u32 lead_copy, u32 begin, u32 end) {
    CHECK(tx_next_group(exts, count, pos, g));
    CHECK(g->off == off && g->len == len && g->lead_copy == lead_copy && g->begin == begin && g->end == end);
}

static void check_no_group(const TxExtentRef* exts, u32 count, u32* pos, TxGroup* g) {
    CHECK(!tx_next_group(exts, count, pos, g));
}

static void test_groups() {
    TxGroup g;
    u32 pos;

    // Gaps: every extent its own group.
    {
        TxExtentRef exts[4] = {{0, 0x100, 0}, {0x1000, 0x1100, 1}, {0x3000, 0x3100, 2}, {0, 0, 3}};
        tx_sort_extents(exts, 3);
        pos = 0;
        check_next_group(exts, 3, &pos, &g, 0, 0x100, 0, 0, 1);
        check_next_group(exts, 3, &pos, &g, 0x1000, 0x100, 1, 1, 2);
        check_next_group(exts, 3, &pos, &g, 0x3000, 0x100, 2, 2, 3);
        check_no_group(exts, 3, &pos, &g);
    }

    // Descending plan order, touching extents: separate groups in offset order.
    {
        TxExtentRef exts[4] = {{0x200, 0x300, 0}, {0x100, 0x200, 1}, {0, 0x100, 2}, {0, 0, 3}};
        tx_sort_extents(exts, 3);
        pos = 0;
        check_next_group(exts, 3, &pos, &g, 0, 0x100, 2, 0, 1);
        check_next_group(exts, 3, &pos, &g, 0x100, 0x100, 1, 1, 2);
        check_next_group(exts, 3, &pos, &g, 0x200, 0x100, 0, 2, 3);
        check_no_group(exts, 3, &pos, &g);
    }

    // Overlapping nonidentical bases arriving out of order: one group over the union, both
    // members referencing the group base.
    {
        TxExtentRef exts[4] = {{0x1080, 0x1480, 0}, {0x1000, 0x1400, 1}, {0, 0, 2}, {0, 0, 3}};
        tx_sort_extents(exts, 2);
        pos = 0;
        check_next_group(exts, 2, &pos, &g, 0x1000, 0x480, 1, 0, 2);
        CHECK(exts[g.begin].copy == 1 && exts[g.begin + 1].copy == 0);
        check_no_group(exts, 2, &pos, &g);
    }

    // Overlap chain: one group spanning the union.
    {
        TxExtentRef exts[4] = {{0x100, 0x200, 0}, {0, 0x100, 1}, {0x80, 0x180, 2}, {0, 0, 3}};
        tx_sort_extents(exts, 3);
        pos = 0;
        check_next_group(exts, 3, &pos, &g, 0, 0x200, 1, 0, 3);
        check_no_group(exts, 3, &pos, &g);
    }

    // Touching is not overlapping, beside a real overlap (descending).
    {
        TxExtentRef exts[4] = {{0x180, 0x280, 0}, {0x80, 0x180, 1}, {0, 0x100, 2}, {0, 0, 3}};
        tx_sort_extents(exts, 3);
        pos = 0;
        check_next_group(exts, 3, &pos, &g, 0, 0x180, 2, 0, 2);
        check_next_group(exts, 3, &pos, &g, 0x180, 0x100, 0, 2, 3);
        check_no_group(exts, 3, &pos, &g);
    }

    // Packed tails: overlapping extents union into one group beside a lone one.
    {
        TxExtentRef exts[4] = {{0x1000, 0x1400, 0}, {0x1200, 0x1600, 1}, {0x1400, 0x1800, 2}, {0x800, 0x900, 3}};
        tx_sort_extents(exts, 4);
        pos = 0;
        check_next_group(exts, 4, &pos, &g, 0x800, 0x100, 3, 0, 1);
        check_next_group(exts, 4, &pos, &g, 0x1000, 0x800, 0, 1, 4);
        check_no_group(exts, 4, &pos, &g);
    }

    // Mixed offsets: an overlapping pair between two lone extents, arriving interleaved.
    {
        TxExtentRef exts[4] = {{0x5000, 0x5200, 0}, {0x1000, 0x1400, 1}, {0x1080, 0x1480, 2}, {0x9000, 0x9200, 3}};
        tx_sort_extents(exts, 4);
        pos = 0;
        check_next_group(exts, 4, &pos, &g, 0x1000, 0x480, 1, 0, 2);
        check_next_group(exts, 4, &pos, &g, 0x5000, 0x200, 0, 2, 3);
        check_next_group(exts, 4, &pos, &g, 0x9000, 0x200, 3, 3, 4);
        check_no_group(exts, 4, &pos, &g);
    }

    // No copies: sorting is a no-op and no group remains (count 0 must not loop).
    {
        TxExtentRef exts[1] = {{0, 0, 0}};
        tx_sort_extents(exts, 0);
        pos = 0;
        check_no_group(exts, 0, &pos, &g);
    }
}

static void test_dirty_subresource_mask() {
    const u64 base = 0x100000000ull;
    const u64 span = 0x100000ull;
    // Mip 0: [0, 0x80000), Mip 1: [0x80000, 0xA0000), Mip 2: [0xA0000, 0xB0000),
    // Mips 3..5 packed in shared mip-tail page [0xC0000, 0xD0000) (gap [0xB0000, 0xC0000)).
    SubresourceExtent exts[6] = {
        {0x00000, 0x80000}, {0x80000, 0xA0000}, {0xA0000, 0xB0000},
        {0xC0000, 0xC8000}, {0xC4000, 0xCC000}, {0xC8000, 0xD0000},
    };

    // Single-mip hits.
    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base + 0x10000, base + 0x20000) ==
          (1ull << 0));
    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base + 0x80000, base + 0x90000) ==
          (1ull << 1));

    // Shared mip-tail page hits all overlapping tail mips.
    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base + 0xC0000, base + 0xD0000) ==
          ((1ull << 3) | (1ull << 4) | (1ull << 5)));
    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base + 0xC0000, base + 0xC2000) ==
          (1ull << 3));

    // Cross-mip boundary hit.
    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base + 0x70000, base + 0x90000) ==
          ((1ull << 0) | (1ull << 1)));

    // Gap between mip 2 and mip tail: 0 dirty subresources.
    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base + 0xB0000, base + 0xC0000) == 0);
    // Non-overlapping outside texture: 0.
    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base + span, base + span + 0x10000) == 0);

    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base - 32, base - 1) == 0);
    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base - 32, base + 1) == 1);
    CHECK(tx_dirty_subresource_mask(exts, 6, base, base + span, base + 1, base + 1) == 0);
    SubresourceExtent many[64];
    for (u32 i = 0; i < 64; ++i)
        many[i] = {i * 256ull, (i + 1) * 256ull};
    CHECK(tx_dirty_subresource_mask(many, 64, base, base + span, base + 63 * 256, base + span) ==
          (1ull << 63));

    // Unaligned extent start aligns down to 256 bytes, matching tx_source_extent.
    SubresourceExtent unaligned[1] = {{0x10080, 0x10100}};
    CHECK(tx_dirty_subresource_mask(unaligned, 1, base, base + span, base + 0x10000, base + 0x10040) == 1ull);

    // Extent running past tex_end clamps to span without falling back.
    SubresourceExtent clamped[2] = {{0x0, 0x10000}, {0xF0000, 0x120000}};
    CHECK(tx_dirty_subresource_mask(clamped, 2, base, base + span, base + 0xF8000, base + 0x110000) ==
          (1ull << 1));

    // Degenerate extent falls back to full texture (~0ull).
    SubresourceExtent degen_empty[2] = {{0x0, 0x10000}, {0x20000, 0x20000}};
    CHECK(tx_dirty_subresource_mask(degen_empty, 2, base, base + span, base, base + 0x10000) == ~0ull);
    SubresourceExtent degen_past[2] = {{0x0, 0x10000}, {span, span + 0x1000}};
    CHECK(tx_dirty_subresource_mask(degen_past, 2, base, base + span, base, base + 0x10000) == ~0ull);

    // Invalid / >64 subresources / null extents fall back conservatively to ~0ull.
    CHECK(tx_dirty_subresource_mask(nullptr, 6, base, base + span, base, base + 0x10000) == ~0ull);
    CHECK(tx_dirty_subresource_mask(exts, 0, base, base + span, base, base + 0x10000) == ~0ull);
    CHECK(tx_dirty_subresource_mask(exts, 65, base, base + span, base, base + 0x10000) == ~0ull);
}

static void test_copy_mapped_batched_fence() {
    // 6 MiB placeholder (96 x 64 KiB pages) exceeds the 4 MiB collect_copy_runs threshold, exercising
    // multi-batch run collection, unmapped-gap zeroing/skipping, and unfenced WC copy + mem_wc_fence().
    const u32 total_pages = 96;
    const u32 gap_first = 40;
    const u32 gap_count = 8;
    const u32 mapped_pages = total_pages - gap_count;
    const u64 total_bytes = (u64)total_pages * MEM_PAGE_SIZE;

    MemAddressLimits limits = {0, 0, MEM_PAGE_SIZE};
    u8* va = (u8*)mem_reserve_placeholder(
        total_bytes, limits, MEM_RANGE_GPU | MEM_RANGE_PLACEHOLDER | MEM_RANGE_CPU_ACCESS, PAGE_READWRITE, 0);
    CHECK(va != nullptr);
    u64 pfns[total_pages];
    CHECK(mem_physical_alloc(mapped_pages, pfns));
    CHECK(mem_map_physical(va, gap_first, pfns));
    CHECK(mem_map_physical(va + (u64)(gap_first + gap_count) * MEM_PAGE_SIZE,
                           total_pages - (gap_first + gap_count), pfns + gap_first));

    // Write deterministic per-page patterns across both mapped halves.
    for (u32 p = 0; p < total_pages; p++) {
        if (p >= gap_first && p < gap_first + gap_count)
            continue;
        u8* dst_p = va + (u64)p * MEM_PAGE_SIZE;
        u8 tag = (u8)((p * 37u + 13u) & 0xFFu);
        if (!tag)
            tag = 0x5Au;
        memset(dst_p, tag, MEM_PAGE_SIZE);
        dst_p[0] = (u8)(p & 0xFFu);
        dst_p[MEM_PAGE_SIZE - 1] = (u8)((p ^ 0xA5u) & 0xFFu);
    }

    u8* out = (u8*)malloc(total_bytes);
    CHECK(out != nullptr);

    // 1. 1D zero_unmapped=true, fence=false + mem_wc_fence().
    memset(out, 0xCC, total_bytes);
    mem_copy_mapped(out, va, total_bytes, true, false);
    mem_wc_fence();
    for (u32 p = 0; p < total_pages; p++) {
        const u8* blk = out + (u64)p * MEM_PAGE_SIZE;
        if (p >= gap_first && p < gap_first + gap_count) {
            CHECK(blk[0] == 0 && blk[MEM_PAGE_SIZE / 2] == 0 && blk[MEM_PAGE_SIZE - 1] == 0);
        } else {
            u8 tag = (u8)((p * 37u + 13u) & 0xFFu);
            if (!tag)
                tag = 0x5Au;
            CHECK(blk[0] == (u8)(p & 0xFFu));
            CHECK(blk[1234] == tag);
            CHECK(blk[MEM_PAGE_SIZE - 1] == (u8)((p ^ 0xA5u) & 0xFFu));
        }
    }

    // 2. 1D zero_unmapped=false, fence=false + mem_wc_fence(): unmapped gap retains sentinel.
    memset(out, 0xCC, total_bytes);
    mem_copy_mapped(out, va, total_bytes, false, false);
    mem_wc_fence();
    for (u32 p = gap_first; p < gap_first + gap_count; p++) {
        const u8* blk = out + (u64)p * MEM_PAGE_SIZE;
        CHECK(blk[0] == 0xCC && blk[MEM_PAGE_SIZE - 1] == 0xCC);
    }
    CHECK(out[0] == 0 && out[(u64)(total_pages - 1) * MEM_PAGE_SIZE] == (u8)(total_pages - 1));

    // 3. 2D strided copy with dst_pitch != src_pitch and row_bytes < src_pitch across mapped + gap pages.
    const u64 src_pitch = 4096;
    const u64 dst_pitch = 4352;
    const u64 row_bytes = 3072;
    const u32 rows = 800; // 800 * 4096 = 3.125 MiB, crosses gap pages 40..47 (rows 640..767)
    u8* out2d = (u8*)malloc((usize)(rows * dst_pitch));
    CHECK(out2d != nullptr);
    memset(out2d, 0xEE, (usize)(rows * dst_pitch));
    mem_copy_mapped_2d(out2d, dst_pitch, va, src_pitch, row_bytes, rows, true, false);
    mem_wc_fence();
    for (u32 r = 0; r < rows; r++) {
        u32 p = (u32)(((u64)r * src_pitch) >> MEM_PAGE_SHIFT);
        const u8* row_out = out2d + (u64)r * dst_pitch;
        if (p >= gap_first && p < gap_first + gap_count) {
            CHECK(row_out[0] == 0 && row_out[row_bytes - 1] == 0);
        } else {
            u8 tag = (u8)((p * 37u + 13u) & 0xFFu);
            if (!tag)
                tag = 0x5Au;
            u64 off_in_page = ((u64)r * src_pitch) & (MEM_PAGE_SIZE - 1);
            CHECK(row_out[0] == (off_in_page == 0 ? (u8)(p & 0xFFu) : tag));
            CHECK(row_out[row_bytes - 1] == tag);
        }
        // Padding past row_bytes must remain untouched.
        CHECK(row_out[row_bytes] == 0xEE && row_out[dst_pitch - 1] == 0xEE);
    }

    free(out2d);
    free(out);
    CHECK(mem_release(va));
    mem_physical_free(mapped_pages, pfns);
}

static void verify_span_meta_invariants(const SyncSpanIndex* idx, u32 expected_count) {
    CHECK(idx->count == expected_count);
    u32 total = 0;
    u64 running_max = 0;
    u64 prev_last_start = 0;
    bool have_prev = false;
    for (u32 bi = 0; bi < idx->block_count; bi++) {
        const SyncSpanBlock* b = idx->blocks[bi];
        const SyncSpanBlockMeta& m = idx->meta[bi];
        CHECK(b != nullptr);
        CHECK(b->count >= 1 && b->count <= SYNC_SPAN_BLOCK_CAP);
        CHECK(b->min_start == b->items[0].start);
        CHECK(m.min_start == b->min_start);
        CHECK(m.last_start == b->items[b->count - 1].start);
        if (have_prev)
            CHECK(prev_last_start <= m.min_start);
        u64 max_e = 0;
        for (u32 i = 0; i < b->count; i++) {
            if (i > 0)
                CHECK(b->items[i - 1].start <= b->items[i].start);
            if (b->items[i].end > max_e)
                max_e = b->items[i].end;
        }
        CHECK(b->max_end == max_e);
        CHECK(m.max_end == max_e);
        if (max_e > running_max)
            running_max = max_e;
        CHECK(m.prefix_max_end == running_max);
        prev_last_start = m.last_start;
        have_prev = true;
        total += b->count;
    }
    CHECK(total == expected_count);
}

static u64 span_test_rng(u64* state) {
    u64 x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static void test_sync_span_prefix_meta() {
    // 1. Empty index & O(1) out-of-range overlap/at-start queries.
    {
        SyncSpanIndex idx = {};
        verify_span_meta_invariants(&idx, 0);
        u32 hits = 0;
        sync_span_index_for_each_overlap(&idx, 0, 0x1000, [&](const SyncSpanItem&) { hits++; });
        sync_span_index_for_each_at_start(&idx, 0x1000, [&](const SyncSpanItem&) { hits++; });
        CHECK(hits == 0);

        CHECK(sync_span_index_insert(&idx, 0x100000ull, 0x101000ull, (void*)1));
        verify_span_meta_invariants(&idx, 1);
        sync_span_index_for_each_overlap(&idx, 0, 0x100000ull, [&](const SyncSpanItem&) { hits++; });
        sync_span_index_for_each_overlap(&idx, 0x101000ull, 0x102000ull,
                                         [&](const SyncSpanItem&) { hits++; });
        sync_span_index_for_each_at_start(&idx, 0x101000ull, [&](const SyncSpanItem&) { hits++; });
        CHECK(hits == 0);
        sync_span_index_for_each_overlap(&idx, 0x100800ull, 0x102000ull,
                                         [&](const SyncSpanItem&) { hits++; });
        CHECK(hits == 1);
        sync_span_index_free(&idx);
    }

    // 2. Huge-span insert then remove across 4096 small spans: prefix_max_end shrinks immediately.
    {
        SyncSpanIndex idx = {};
        const u64 base = 0x10000000ull;
        const u32 n_small = 4096;
        for (u32 i = 0; i < n_small; i++) {
            u64 s = base + (u64)i * 0x10000ull; // spread across [0x10000000, 0x20000000)
            CHECK(sync_span_index_insert(&idx, s, s + 0x1000ull, (void*)(uptr)(i + 1)));
        }
        CHECK(idx.block_count >= 16);
        verify_span_meta_invariants(&idx, n_small);

        u64 huge_end = base + 0x10000000ull;
        CHECK(sync_span_index_insert(&idx, base, huge_end, (void*)(uptr)0x999999));
        verify_span_meta_invariants(&idx, n_small + 1);
        for (u32 bi = 0; bi < idx.block_count; bi++)
            CHECK(idx.meta[bi].prefix_max_end == huge_end);

        CHECK(sync_span_index_remove(&idx, base, (void*)(uptr)0x999999));
        verify_span_meta_invariants(&idx, n_small);
        CHECK(idx.meta[0].prefix_max_end < huge_end);
        CHECK(idx.meta[idx.block_count - 1].prefix_max_end ==
              base + (u64)(n_small - 1) * 0x10000ull + 0x1000ull);

        u32 high_hits = 0;
        u64 qstart = base + (u64)(n_small - 1) * 0x10000ull;
        sync_span_index_for_each_overlap(&idx, qstart, qstart + 0x2000ull, [&](const SyncSpanItem& it) {
            CHECK(it.start == qstart);
            high_hits++;
        });
        CHECK(high_hits == 1);
        sync_span_index_free(&idx);
    }

    // 3. Split with dominating earlier block prefix_max_end (both left-half and right-half inserts).
    {
        SyncSpanIndex idx = {};
        // Fill block 0 to cap with low starts and one dominating max_end, then split to create block 1.
        const u64 dom_end = 0x90000000ull;
        CHECK(sync_span_index_insert(&idx, 0x1000000ull, dom_end, (void*)(uptr)1));
        for (u32 i = 1; i < SYNC_SPAN_BLOCK_CAP; i++) {
            u64 s = 0x1000000ull + (u64)i * 0x1000ull;
            CHECK(sync_span_index_insert(&idx, s, s + 0x1000ull, (void*)(uptr)(i + 1)));
        }
        // Force split into block 0 + block 1, then fill block 1 to SYNC_SPAN_BLOCK_CAP.
        u64 next_id = 1000;
        u64 b1_start = 0x2000000ull;
        CHECK(sync_span_index_insert(&idx, b1_start, b1_start + 0x1000ull, (void*)(uptr)(next_id++)));
        CHECK(idx.block_count == 2);
        verify_span_meta_invariants(&idx, SYNC_SPAN_BLOCK_CAP + 1);
        while (idx.blocks[1]->count < SYNC_SPAN_BLOCK_CAP) {
            u64 s = b1_start + (u64)idx.blocks[1]->count * 0x2000ull;
            CHECK(sync_span_index_insert(&idx, s, s + 0x1000ull, (void*)(uptr)(next_id++)));
        }
        // Trigger split on block 1 inserting into LEFT half while block 0 dominates prefix_max_end.
        CHECK(
            sync_span_index_insert(&idx, b1_start + 0x100ull, b1_start + 0x800ull, (void*)(uptr)(next_id++)));
        CHECK(idx.block_count == 3);
        verify_span_meta_invariants(&idx, idx.count);

        // Fill block 2 to cap and trigger split inserting into RIGHT half while block 0 dominates.
        u64 b2_tail = idx.meta[2].last_start;
        while (idx.blocks[2]->count < SYNC_SPAN_BLOCK_CAP) {
            b2_tail += 0x2000ull;
            CHECK(sync_span_index_insert(&idx, b2_tail, b2_tail + 0x1000ull, (void*)(uptr)(next_id++)));
        }
        CHECK(
            sync_span_index_insert(&idx, b2_tail + 0x2000ull, b2_tail + 0x3000ull, (void*)(uptr)(next_id++)));
        CHECK(idx.block_count == 4);
        verify_span_meta_invariants(&idx, idx.count);

        // Now remove the dominating span in block 0 and verify all 4 blocks drop prefix_max_end.
        CHECK(sync_span_index_remove(&idx, 0x1000000ull, (void*)(uptr)1));
        verify_span_meta_invariants(&idx, idx.count);
        for (u32 bi = 0; bi < idx.block_count; bi++)
            CHECK(idx.meta[bi].prefix_max_end < dom_end);
        sync_span_index_free(&idx);
    }

    // 4. Empty-block deletion propagation: removing all items in a block holding the unique global max_end.
    {
        SyncSpanIndex idx = {};
        // Create 3 blocks by inserting 600 items in increasing order.
        const u32 n = 600;
        for (u32 i = 0; i < n; i++) {
            u64 s = 0x10000000ull + (u64)i * 0x10000ull;
            CHECK(sync_span_index_insert(&idx, s, s + 0x1000ull, (void*)(uptr)(i + 1)));
        }
        CHECK(idx.block_count >= 3);
        // Insert a unique global max_end span into block 1.
        u64 b1_mid_start = idx.meta[1].min_start;
        const u64 global_max = 0xF0000000ull;
        CHECK(sync_span_index_insert(&idx, b1_mid_start, global_max, (void*)(uptr)0xABCDEF));
        verify_span_meta_invariants(&idx, n + 1);
        CHECK(idx.meta[1].prefix_max_end == global_max);
        CHECK(idx.meta[2].prefix_max_end == global_max);

        // Snapshot all items in block 1 and delete them all so block 1 is freed and block 2 shifts down.
        u32 b1_count = idx.blocks[1]->count;
        SyncSpanItem saved[SYNC_SPAN_BLOCK_CAP];
        memcpy(saved, idx.blocks[1]->items, b1_count * sizeof(SyncSpanItem));
        u32 expected_blocks = idx.block_count - 1;
        for (u32 i = 0; i < b1_count; i++)
            CHECK(sync_span_index_remove(&idx, saved[i].start, saved[i].payload));
        CHECK(idx.block_count == expected_blocks);
        verify_span_meta_invariants(&idx, n + 1 - b1_count);
        CHECK(idx.meta[1].prefix_max_end < global_max);
        sync_span_index_free(&idx);
    }

    // 5. Randomized 5,000-step oracle equivalence verifying exact meta[] invariants at every step.
    {
        struct SpanOracle {
            u64 start;
            u64 end;
            void* payload;
        };
        SyncSpanIndex idx = {};
        const u32 max_live = 1600;
        SpanOracle* oracle = (SpanOracle*)malloc(max_live * sizeof(SpanOracle));
        CHECK(oracle != nullptr);
        if (!oracle)
            return;
        u32 live = 0;
        u64 next_id = 1;
        u64 rng = 0x9E3779B97F4A7C15ull;

        for (u32 step = 0; step < 5000; step++) {
            u64 r = span_test_rng(&rng);
            u32 op = (u32)(r % 10);
            if ((op < 4 && live < max_live) || live == 0) {
                u64 start = (((r >> 8) & 0x3FFull) << 12) + 0x20000000ull;
                u64 len = (((r >> 20) & 0x1Full) + 1ull) << 12;
                if ((r >> 36) % 23 == 0)
                    len = 0x400000ull;
                void* p = (void*)(uptr)(next_id++);
                CHECK(sync_span_index_insert(&idx, start, start + len, p));
                oracle[live++] = {start, start + len, p};
                verify_span_meta_invariants(&idx, live);
            } else if (op < 7) {
                u32 victim = (u32)((r >> 8) % live);
                SpanOracle e = oracle[victim];
                CHECK(sync_span_index_remove(&idx, e.start, e.payload));
                CHECK(!sync_span_index_remove(&idx, e.start, e.payload));
                oracle[victim] = oracle[--live];
                verify_span_meta_invariants(&idx, live);
            } else if (op < 8) {
                u64 qstart = (r & 1) ? oracle[(u32)((r >> 8) % live)].start
                                     : ((((r >> 12) & 0x3FFull) << 12) + 0x20000000ull);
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
                u64 qstart = (((r >> 8) & 0x5FFull) << 12) + 0x1FF00000ull;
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
        }
        while (live > 0) {
            SpanOracle e = oracle[--live];
            CHECK(sync_span_index_remove(&idx, e.start, e.payload));
        }
        verify_span_meta_invariants(&idx, 0);
        free(oracle);
        sync_span_index_free(&idx);
    }
}

void test_texture_source_plan() {
    test_extents();
    test_kinds();
    test_staged_packing();
    test_groups();
    test_dirty_subresource_mask();
    test_copy_mapped_batched_fence();
    test_sync_span_prefix_meta();
}
