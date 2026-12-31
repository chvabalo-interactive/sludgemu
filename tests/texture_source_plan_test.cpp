// Per-subresource source selection for detiled uploads (hle/d3d12/texture_source_plan.h).

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "core/memory.h"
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

static void test_linear_run_split() {
    // 64 rows of 0x800 bytes at 0x1000 pitch: the run boundary at 0x20000 falls between row 31
    // (ends 0x1F800) and row 32 (starts 0x20000), so the mip splits into two row bands.
    TxLinearRowRun runs[2] = {{0, 0x20000, 0x10000}, {0x20000, 0x20000, 0x90000}};
    TxLinearCopy copies[8];
    u32 n = 0;
    CHECK(tx_linear_plan_rows(runs, 2, 0, 0x1000, 0x800, 64, true, copies, 8, &n));
    CHECK(n == 2);
    CHECK(copies[0].run == 0 && copies[0].y0 == 0 && copies[0].rows == 32 && copies[0].place == 0x10000);
    CHECK(copies[1].run == 1 && copies[1].y0 == 32 && copies[1].rows == 32 && copies[1].place == 0x90000);

    // Without a known element size, crossing a run boundary still requires fallback.
    TxLinearRowRun cross[2] = {{0, 0x1100, 0}, {0x1100, 0x1000, 0}};
    CHECK(!tx_linear_plan_rows(cross, 2, 0, 0x1000, 0x200, 2, true, copies, 8, &n));
    CHECK(tx_linear_plan_rows(cross, 2, 0, 0x1000, 0x200, 2, true, copies, 8, &n, 16));
    CHECK(n == 3 && copies[0].rows == 1 && copies[0].width_bytes == 0x200);
    CHECK(copies[1].run == 0 && copies[1].place == 0x1000 && copies[1].y0 == 1 &&
          copies[1].x_bytes == 0 && copies[1].width_bytes == 0x100);
    CHECK(copies[2].run == 1 && copies[2].place == 0 && copies[2].y0 == 1 &&
          copies[2].x_bytes == 0x100 && copies[2].width_bytes == 0x100);
    CHECK(!tx_linear_plan_rows(cross, 2, 0, 0x1000, 0x200, 2, true, copies, 2, &n, 16) && !n);
    // Three fragments, then a padded row. The second cut bisects a 16-byte block.
    TxLinearRowRun multi[] = {{0, 512, 0}, {512, 520, 512}, {1032, 4096, 0}};
    CHECK(!tx_linear_plan_rows(multi, 3, 0, 2048, 1536, 2, true, copies, 8, &n, 16) && !n);
    CHECK(tx_linear_plan_rows(multi, 3, 0, 2048, 1536, 2, true, copies, 8, &n, 8));
    CHECK(n == 4 && copies[2].x_bytes == 1032 && copies[2].width_bytes == 504);
    CHECK(copies[3].y0 == 1 && copies[3].place == 1016 && !copies[3].x_bytes);
    CHECK(!tx_linear_plan_rows(multi, 3, 0, 2048, 1536, 2, false, copies, 8, &n, 8) && !n);

    // A boundary in the padding between rows splits between them: row 1 ends at 0x1100, row 2
    // starts at 0x2000.
    TxLinearRowRun pad[2] = {{0, 0x1800, 0x400}, {0x1800, 0x10000, 0x8000}};
    CHECK(tx_linear_plan_rows(pad, 2, 0, 0x1000, 0x100, 4, true, copies, 8, &n));
    CHECK(n == 2);
    CHECK(copies[0].rows == 2 && copies[1].y0 == 2 && copies[1].rows == 2);
    CHECK(copies[1].place == 0x8000 + (0x2000 - 0x1800));

    // Restricted copies need 512-byte aligned band starts and 256-byte row pitches; unrestricted
    // ones don't. Rows after the first in a band need no placement alignment: they follow the pitch.
    TxLinearRowRun misaligned[1] = {{0, 0x10000, 0x100}};
    CHECK(!tx_linear_plan_rows(misaligned, 1, 0, 0x1000, 0x100, 4, false, copies, 8, &n));
    CHECK(n == 0);
    CHECK(tx_linear_plan_rows(misaligned, 1, 0, 0x1000, 0x100, 4, true, copies, 8, &n));
    CHECK(n == 1 && copies[0].place == 0x100 && copies[0].rows == 4);
    // A 256-byte pitch is allowed when the band starts 512-aligned, and an unaligned pitch is refused
    // even then (the aligned start must not hide it).
    TxLinearRowRun aligned[1] = {{0, 0x10000, 0}};
    CHECK(tx_linear_plan_rows(aligned, 1, 0, 0x100, 0x100, 4, false, copies, 8, &n));
    CHECK(n == 1 && copies[0].place == 0 && copies[0].rows == 4);
    CHECK(!tx_linear_plan_rows(aligned, 1, 0, 0x180, 0x100, 4, false, copies, 8, &n));
    CHECK(n == 0);
    CHECK(tx_linear_plan_rows(aligned, 1, 0, 0x180, 0x100, 4, true, copies, 8, &n));
    CHECK(n == 1 && copies[0].rows == 4);
    CHECK(!tx_linear_plan_rows(misaligned, 1, 0, 0x180, 0x100, 4, false, copies, 8, &n));
    CHECK(n == 0);
    CHECK(tx_linear_plan_rows(misaligned, 1, 0, 0x180, 0x100, 4, true, copies, 8, &n));
    CHECK(n == 1 && copies[0].rows == 4);

    // A band runs to the last row that fits in its run: a run ending at 0x10800 holds rows 0..16
    // (row 16 ends 0x10800, row 17 starts 0x11000), so the band is 17 rows and the next run takes 23.
    TxLinearRowRun odd_end[2] = {{0, 0x10800, 0}, {0x10800, 0x20000, 0x20000}};
    CHECK(tx_linear_plan_rows(odd_end, 2, 0, 0x1000, 0x800, 40, true, copies, 8, &n));
    CHECK(n == 2);
    CHECK(copies[0].run == 0 && copies[0].y0 == 0 && copies[0].rows == 17 && copies[0].place == 0);
    CHECK(copies[1].run == 1 && copies[1].y0 == 17 && copies[1].rows == 23 &&
          copies[1].place == 0x20000 + (0x11000 - 0x10800));

    // More copies than fit: no partial plan.
    CHECK(!tx_linear_plan_rows(runs, 2, 0, 0x1000, 0x800, 64, true, copies, 1, &n));
    CHECK(n == 0);

    // Rows outside the runs, and no rows at all, are failures.
    CHECK(!tx_linear_plan_rows(runs, 2, 0x40000, 0x1000, 0x800, 1, true, copies, 8, &n));
    CHECK(!tx_linear_plan_rows(runs, 2, 0, 0x1000, 0x800, 0, true, copies, 8, &n));
}

// Walk a cut across padded rows byte by byte. Validate rectangles against the original
// backing offsets, independently of how many whole rows the planner groups together.
static void test_linear_cuts() {
    constexpr u32 pitch = 768, width = 640, rows = 5, bytes = pitch * rows;
    for (u32 block = 1; block <= 16; block *= 2) {
        for (u32 cut = 1; cut < bytes; cut++) {
            TxLinearRowRun runs[] = {{0, cut, 512}, {cut, bytes - cut, 8192}};
            TxLinearCopy copies[4];
            u32 n = 0;
            bool ok = tx_linear_plan_rows(runs, 2, 0, pitch, width, rows, true, copies, 4, &n, block);
            CHECK(ok == (cut % pitch >= width || cut % block == 0));
            if (!ok) {
                CHECK(!n);
                continue;
            }
            u32 cursor = 0;
            for (u32 i = 0; i < n; i++) {
                const auto& c = copies[i];
                CHECK(c.run < 2);
                if (c.run >= 2)
                    return;
                const auto& run = runs[c.run];
                CHECK(c.width_bytes && c.width_bytes % block == 0 && c.rows && c.rows <= rows);
                CHECK(c.x_bytes + c.width_bytes <= width);
                for (u32 j = 0; j < c.rows; j++) {
                    CHECK(cursor == (c.y0 + j) * width + c.x_bytes);
                    u64 at = run.off + c.place - run.place + j * pitch;
                    CHECK(at == (c.y0 + j) * pitch + c.x_bytes);
                    CHECK(at >= run.off && at + c.width_bytes <= run.off + run.len);
                    cursor += c.width_bytes;
                }
            }
            CHECK(cursor == width * rows);
            if (tx_linear_plan_rows(runs, 2, 0, pitch, width, rows, false, copies, 4, &n, block)) {
                for (u32 i = 0; i < n; i++)
                    CHECK(copies[i].place % 512 == 0);
            } else {
                CHECK(!n);
            }
        }
    }
}

static void test_mixed_runs() {
    // Three runs partitioning the group at 64 KiB backing boundaries: only the first count - 1
    // cuts are passed to the shader, the rest are the unreachable sentinel.
    TxMixedRuns r;
    u64 bytes[4] = {0x10000, 0x10000, 0x20000};
    CHECK(tx_mixed_runs_plan(bytes, 3, 0x40000, 16, &r));
    CHECK(r.count == 3);
    CHECK(r.cut[0] == 0x10000 && r.cut[1] == 0x20000 && r.cut[2] == 0xFFFFFFFFu);

    // Four runs: all three cuts are real; two runs leave the last unused.
    u64 four[4] = {0x10000, 0x20000, 0x10000, 0x30000};
    CHECK(tx_mixed_runs_plan(four, 4, 0x70000, 4, &r));
    CHECK(r.count == 4);
    CHECK(r.cut[0] == 0x10000 && r.cut[1] == 0x30000 && r.cut[2] == 0x40000);
    u64 two[2] = {0x10000, 0x10000};
    CHECK(tx_mixed_runs_plan(two, 2, 0x20000, 8, &r));
    CHECK(r.count == 2 && r.cut[0] == 0x10000 && r.cut[1] == 0xFFFFFFFFu && r.cut[2] == 0xFFFFFFFFu);

    // One run is the ordinary single-source path; five runs exceed the shader's four SRVs.
    u64 one[1] = {0x10000};
    CHECK(!tx_mixed_runs_plan(one, 1, 0x10000, 4, &r));
    u64 five[5] = {0x10000, 0x10000, 0x10000, 0x10000, 0x10000};
    CHECK(!tx_mixed_runs_plan(five, 5, 0x50000, 4, &r));

    // A cut inside an element read is refused: 0x10008 is fine for 8- and 4-byte reads, not 16.
    u64 odd[2] = {0x10008, 0x10000};
    CHECK(!tx_mixed_runs_plan(odd, 2, 0x20008, 16, &r));
    CHECK(tx_mixed_runs_plan(odd, 2, 0x20008, 8, &r) && r.cut[0] == 0x10008);
    CHECK(tx_mixed_runs_plan(odd, 2, 0x20008, 4, &r) && r.cut[0] == 0x10008);

    // A non-power-of-two alignment is not an element read width.
    u64 even[2] = {0x10000, 0x10000};
    CHECK(!tx_mixed_runs_plan(even, 2, 0x20000, 2, &r));
    CHECK(!tx_mixed_runs_plan(even, 2, 0x20000, 12, &r));

    // Runs must partition exactly the group's length, with no empty run and no overflow.
    u64 gap[2] = {0x10000, 0x10000};
    CHECK(!tx_mixed_runs_plan(gap, 2, 0x30000, 4, &r));
    CHECK(!tx_mixed_runs_plan(gap, 2, 0x10000, 4, &r));
    u64 empty[2] = {0, 0x10000};
    CHECK(!tx_mixed_runs_plan(empty, 2, 0x10000, 4, &r));
    u64 huge[2] = {0xFFFFFFFFull, 0x10000};
    CHECK(!tx_mixed_runs_plan(huge, 2, 0x100001000ull, 4, &r));

    // The group's length must fit the shader's u32 offsets (and nothing is written on failure).
    TxMixedRuns keep = {7, {1, 2, 3}};
    u64 big[2] = {0x80000000ull, 0x80000000ull};
    CHECK(!tx_mixed_runs_plan(big, 2, 0x100000000ull, 4, &keep));
    CHECK(keep.count == 7 && keep.cut[0] == 1);
    u64 fit[2] = {0x80000000ull, 0x7FFFFFFFull};
    CHECK(tx_mixed_runs_plan(fit, 2, 0xFFFFFFFFull, 4, &r));
    CHECK(r.count == 2 && r.cut[0] == 0x80000000u && r.cut[1] == 0xFFFFFFFFu);

    // Every cut must be aligned, not just the first: a middle cut inside a 16-byte read is refused
    // for 16-byte reads but fine for 8-byte ones.
    u64 mid[3] = {0x10000, 0x8, 0x10000};
    CHECK(!tx_mixed_runs_plan(mid, 3, 0x20008, 16, &r));
    CHECK(tx_mixed_runs_plan(mid, 3, 0x20008, 8, &r) && r.cut[0] == 0x10000 && r.cut[1] == 0x10008);

    // Four runs: the third cut is a real cut too and is checked the same way; the final run's own
    // length is no cut, so an odd length there is fine for any alignment.
    u64 last[4] = {0x10000, 0x10000, 0x10008, 0x10000};
    CHECK(!tx_mixed_runs_plan(last, 4, 0x40008, 16, &r));
    CHECK(tx_mixed_runs_plan(last, 4, 0x40008, 8, &r) && r.cut[2] == 0x30008);
    u64 last_odd[4] = {0x10000, 0x10000, 0x10000, 0x10008};
    CHECK(tx_mixed_runs_plan(last_odd, 4, 0x40008, 16, &r) && r.cut[2] == 0x30000);

    // Null arguments.
    CHECK(!tx_mixed_runs_plan(nullptr, 2, 0x20000, 4, &r));
    CHECK(!tx_mixed_runs_plan(even, 2, 0x20000, 4, nullptr));
}

void test_texture_source_plan() {
    test_extents();
    test_kinds();
    test_staged_packing();
    test_groups();
    test_dirty_subresource_mask();
    test_copy_mapped_batched_fence();
    test_linear_run_split();
    test_linear_cuts();
    test_mixed_runs();
}
