#pragma once

#include "common/types.h"

// Per-subresource source selection for detiled texture uploads (texture_sync.cpp).
//
// A planned copy reads one subresource's extent of title memory. The page tables may hold a newer
// copy of any of it (GPU work wrote it there, possibly through an alias), a window over title memory
// may serve it directly, or the bytes are staged from title memory first. The choice is per
// subresource and never splits one across sources. The translation decision itself is the page
// tables' existing one, applied per extent instead of per texture. Pure helpers only; the caller
// supplies the translation facts.

// What a subresource's extent is read from.
enum TxSourceKind : u8 {
    TX_SRC_PT_DIRECT,     // the page tables' copy (already resolved, or resolved for this extent)
    TX_SRC_WINDOW_DIRECT, // a window over title memory (or read-only tiles already there)
    TX_SRC_STAGED,        // copied from title memory into the staging ring first
};

struct SubresourceExtent {
    u64 start;
    u64 end;
};

struct TxSourceExtent {
    u64 src_off; // aligned start of the extent read, from the texture's start
    u64 len;     // bytes read there, clamped to the texture
    bool valid;
};

// The [src_off, src_off + len) a detile of extent [extent_start, extent_end) reads: the start
// 256-byte aligned down like the whole texture's (detiling reads elements at aligned places), the
// end clamped to the texture. Invalid when nothing inside the texture is read.
inline TxSourceExtent tx_source_extent(u64 extent_start, u64 extent_end, u64 texture_size) {
    TxSourceExtent out = {0, 0, false};
    if (extent_end <= extent_start || texture_size <= extent_start)
        return out;
    u64 lo = ALIGN_DOWN(extent_start, (u64)256);
    u64 hi = extent_end < texture_size ? extent_end : texture_size;
    out.src_off = lo;
    out.len = hi - lo;
    out.valid = true;
    return out;
}

// The source of one subresource from its translation result: `translate_ok`/`translate_is_pt`
// (the extent translated to a direct GPU address, through the page tables or a window), and
// `keep_ok` (a reference to the translated buffer could be held for the recorded work). This is the
// existing whole-texture decision applied per extent: a direct address is used as translated (the
// page-table segment buffer is permanent, so it is used even when no extra reference could be
// added), a window whose reference could not be held falls back to staging the same title-memory
// bytes, and anything untranslated is staged.
inline TxSourceKind tx_source_kind(bool translate_ok, bool translate_is_pt, bool permanent, bool keep_ok) {
    if (!translate_ok)
        return TX_SRC_STAGED;
    if (translate_is_pt)
        return TX_SRC_PT_DIRECT;
    if (permanent || keep_ok)
        return TX_SRC_WINDOW_DIRECT;
    return TX_SRC_STAGED;
}

// Reserves `len` staged bytes at the next placement-aligned offset at or after `cursor`, writes it
// to `offset`, and returns the cursor past the reservation. Staged extents pack back to back: the
// gaps between subresources in title memory are not copied.
inline u64 tx_staged_reserve(u64 cursor, u64 len, u64 alignment, u64* offset) {
    u64 off = ALIGN_UP(cursor, alignment);
    *offset = off;
    return off + len;
}

// A run of a linear texture's title memory a direct upload can read as one buffer: [off, off + len)
// of the texture's span, its first byte at `place` in the run's buffer. Runs partition the span and
// never overlap; the caller supplies them from the mixed translation lookup.
struct TxLinearRowRun {
    u64 off;
    u64 len;
    u64 place;
};

// A rectangle of block rows. Horizontal coordinates are bytes in the original row.
struct TxLinearCopy {
    u32 run;
    u32 y0;
    u32 rows;
    u64 place;
    u32 x_bytes;
    u32 width_bytes;
};

// Emit the longest whole-row band in each run. At a cut through a row, emit one-row
// fragments only if the caller permits it (nonzero element_bytes) and no texel or BC
// block straddles the cut. Each footprint independently obeys placement alignment.
// A failed plan publishes no copies: retry with the ordinary whole-span translation.
inline bool tx_linear_plan_rows(const TxLinearRowRun* runs, u32 run_count, u64 src_offset, u64 src_pitch,
                                u32 row_bytes, u32 rows, bool unrestricted, TxLinearCopy* out, u32 cap,
                                u32* count, u32 element_bytes = 0) {
    if (count)
        *count = 0;
    if (!runs || !run_count || src_pitch < row_bytes || !row_bytes || !rows || !out || !count)
        return false;
    if (!unrestricted && (src_pitch % 256) != 0)
        return false; // placed footprints need 256-byte row pitches
    u32 n = 0, j = 0, x = 0;
    for (u32 r = 0; r < rows;) {
        u64 start = src_offset + (u64)r * src_pitch + x;
        while (j < run_count && runs[j].off + runs[j].len <= start)
            j++;
        if (j == run_count || runs[j].off > start || n == cap)
            return false;
        u64 available = runs[j].len - (start - runs[j].off);
        u64 place = runs[j].place + (start - runs[j].off);
        if (!unrestricted && (place % 512) != 0)
            return false;
        if (!x && available >= row_bytes) {
            u64 band = 1 + (available - row_bytes) / src_pitch;
            u32 take = band < rows - r ? (u32)band : rows - r;
            out[n++] = {j, r, take, place, 0, row_bytes};
            r += take;
        } else {
            u32 take = available < row_bytes - x ? (u32)available : row_bytes - x;
            if (!element_bytes || take % element_bytes)
                return false;
            out[n++] = {j, r, 1, place, x, take};
            x += take;
            if (x == row_bytes) {
                x = 0;
                r++;
            }
        }
    }
    *count = n;
    return n != 0;
}

// The most runs one mixed detile group reads at once (the shader's t0..t3, see gpu/texture_untile.h).
#define TX_MIXED_RUNS 4

// A group's runs as the mixed detile reads them: run i is [cut[i - 1], cut[i]) of the group (from 0
// for the first, and the last run runs to the group's length), so only the first count - 1 cuts are
// real; the unused ones are 0xffffffff so the shader's walk stops at the last real run.
struct TxMixedRuns {
    u32 count;
    u32 cut[TX_MIXED_RUNS - 1];
};

// Plans the cuts of one mixed detile group from its runs' byte lengths: the runs must partition
// `len` (the group's whole extent, at most 32 bits), number at most TX_MIXED_RUNS and at least two
// (one run is the normal single-source path), and every cut must be a multiple of `align` (the
// widest element read, 4, 8 or 16 bytes) so no read straddles a cut and picks the wrong run. Backing
// boundaries are 64 KiB apart, so a cut is always aligned in practice. Nothing is written on failure.
inline bool tx_mixed_runs_plan(const u64* bytes, u32 count, u64 len, u32 align, TxMixedRuns* out) {
    if (!bytes || !out || count < 2 || count > TX_MIXED_RUNS || !len || len > 0xFFFFFFFFull)
        return false;
    if (align != 4 && align != 8 && align != 16)
        return false;
    TxMixedRuns plan = {};
    plan.count = count;
    for (u32 i = 0; i < TX_MIXED_RUNS - 1; i++)
        plan.cut[i] = 0xFFFFFFFFu;
    u64 at = 0;
    for (u32 i = 0; i < count; i++) {
        if (!bytes[i] || bytes[i] > len - at)
            return false;
        if (i && (at % align) != 0)
            return false;
        at += bytes[i];
        if (i + 1 < count)
            plan.cut[i] = (u32)at;
    }
    if (at != len)
        return false;
    *out = plan;
    return true;
}

// One planned copy's extent, for grouping: [start, end) from the texture's start.
struct TxExtentRef {
    u64 start;
    u64 end;
    u32 copy;
};

// Sorts extents by start (insertion sort; groups are then contiguous runs).
inline void tx_sort_extents(TxExtentRef* exts, u32 count) {
    for (u32 i = 1; i < count; i++) {
        TxExtentRef v = exts[i];
        u32 j = i;
        while (j != 0 && exts[j - 1].start > v.start) {
            exts[j] = exts[j - 1];
            j--;
        }
        exts[j] = v;
    }
}

// One overlap group within sorted extents: [off, off + len) read from one source, its lead copy
// (the first in offset order, which carries the group length), and its members exts[begin, end).
struct TxGroup {
    u64 off;
    u64 len;
    u32 lead_copy;
    u32 begin;
    u32 end;
};

// Advances over sorted extents one strictly-overlapping group at a time, whatever order the
// offsets arrived in before sorting (mip order can descend). Touching intervals are not
// overlapping and stay separate groups, so grouping never loses a direct source one extent could
// have had on its own. False when no extent remains.
inline bool tx_next_group(const TxExtentRef* exts, u32 count, u32* pos, TxGroup* out) {
    if (*pos >= count)
        return false;
    u32 begin = *pos;
    u64 hi = exts[begin].end;
    u32 i = begin + 1;
    while (i < count && hi > exts[i].start) {
        if (exts[i].end > hi)
            hi = exts[i].end;
        i++;
    }
    out->off = exts[begin].start;
    out->len = hi - out->off;
    out->lead_copy = exts[begin].copy;
    out->begin = begin;
    out->end = i;
    *pos = i;
    return true;
}

// Bitmask of subresources [0, subresources) whose detile extent overlaps [mark_start, mark_end)
// within [tex_start, tex_end). Returns ~0ull when subresources == 0 or > 64, or when any
// subresource extent is degenerate (conservative full-texture fallback). Returns 0 when the mark
// range overlaps no subresource extent.
inline u64 tx_dirty_subresource_mask(const SubresourceExtent* extents, u32 subresources, u64 tex_start,
                                     u64 tex_end, u64 mark_start, u64 mark_end) {
    if (!extents || !subresources || subresources > 64 || tex_end <= tex_start)
        return ~0ull;
    if (mark_end <= mark_start || mark_end <= tex_start || mark_start >= tex_end)
        return 0;
    u64 span = tex_end - tex_start;
    u64 lo = mark_start > tex_start ? mark_start - tex_start : 0;
    u64 hi = mark_end < tex_end ? mark_end - tex_start : span;
    if (lo >= hi)
        return 0;
    u64 mask = 0;
    for (u32 sub = 0; sub < subresources; sub++) {
        TxSourceExtent ext = tx_source_extent(extents[sub].start, extents[sub].end, span);
        if (!ext.valid)
            return ~0ull;
        if (ext.src_off < hi && ext.src_off + ext.len > lo)
            mask |= 1ull << sub;
    }
    return mask;
}