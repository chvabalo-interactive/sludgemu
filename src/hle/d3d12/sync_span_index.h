#pragma once

#include <stdlib.h>
#include <string.h>

#include "common/types.h"

// 2-level sorted interval block index (leaf size 256) for tracked texture spans:
// L1-sized 6 KiB blocks paired with a flat 32-byte per-block metadata array for pointer-chase-free
// O(log B) search and exact prefix_max_end interval pruning.

#define SYNC_SPAN_BLOCK_CAP 256u

struct SyncSpanItem {
    u64 start;
    u64 end;
    void* payload;
};

struct SyncSpanBlock {
    u32 count;
    u64 min_start;
    u64 max_end;
    SyncSpanItem items[SYNC_SPAN_BLOCK_CAP];
};

struct SyncSpanBlockMeta {
    u64 min_start;      // == blocks[bi]->min_start == blocks[bi]->items[0].start
    u64 last_start;     // == blocks[bi]->items[blocks[bi]->count - 1].start
    u64 max_end;        // == blocks[bi]->max_end
    u64 prefix_max_end; // == max(meta[0..bi].max_end), monotonic non-decreasing in bi
};

struct SyncSpanIndex {
    SyncSpanBlock** blocks;
    SyncSpanBlockMeta* meta;
    u32 block_count;
    u32 block_capacity;
    u32 count;
    u64 max_span;
};

static inline void sync_span_index_free(SyncSpanIndex* idx) {
    if (!idx)
        return;
    for (u32 i = 0; i < idx->block_count; i++)
        free(idx->blocks[i]);
    free(idx->blocks);
    free(idx->meta);
    *idx = {};
}

static inline u32 sync_span_block_lower_bound(const SyncSpanBlock* b, u64 start) {
    u32 lo = 0, hi = b->count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (b->items[mid].start < start)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static inline u64 sync_span_block_recompute_max_end(const SyncSpanBlock* b) {
    u64 m = 0;
    for (u32 i = 0; i < b->count; i++) {
        if (b->items[i].end > m)
            m = b->items[i].end;
    }
    return m;
}

static inline bool sync_span_index_ensure_block_cap(SyncSpanIndex* idx) {
    if (idx->block_count < idx->block_capacity)
        return true;
    u32 cap = idx->block_capacity ? idx->block_capacity * 2 : 16;
    SyncSpanBlock** grown_blocks = (SyncSpanBlock**)realloc(idx->blocks, (usize)cap * sizeof(SyncSpanBlock*));
    if (!grown_blocks)
        return false;
    idx->blocks = grown_blocks;
    SyncSpanBlockMeta* grown_meta =
        (SyncSpanBlockMeta*)realloc(idx->meta, (usize)cap * sizeof(SyncSpanBlockMeta));
    if (!grown_meta)
        return false;
    idx->meta = grown_meta;
    idx->block_capacity = cap;
    return true;
}

// Recomputes meta[i].prefix_max_end starting at `start_bi`.
// Precondition: every i >= start_bi already holds a valid pre-mutation prefix_max_end relative to
// its own max_end and all subsequent blocks, so stopping once prefix_max_end stops changing is exact.
static inline void sync_span_index_update_prefix_from(SyncSpanIndex* idx, u32 start_bi) {
    u64 prev = start_bi > 0 ? idx->meta[start_bi - 1].prefix_max_end : 0;
    for (u32 i = start_bi; i < idx->block_count; i++) {
        u64 next = idx->meta[i].max_end > prev ? idx->meta[i].max_end : prev;
        if (idx->meta[i].prefix_max_end == next)
            break;
        idx->meta[i].prefix_max_end = next;
        prev = next;
    }
}

static inline bool sync_span_index_insert(SyncSpanIndex* idx, u64 start, u64 end, void* payload) {
    if (idx->block_count == 0) {
        if (!sync_span_index_ensure_block_cap(idx))
            return false;
        SyncSpanBlock* b = (SyncSpanBlock*)malloc(sizeof(SyncSpanBlock));
        if (!b)
            return false;
        b->count = 1;
        b->min_start = start;
        b->max_end = end;
        b->items[0] = {start, end, payload};
        idx->blocks[0] = b;
        idx->meta[0] = {start, start, end, end};
        idx->block_count = 1;
        idx->count = 1;
        u64 span = end > start ? end - start : 0;
        if (span > idx->max_span)
            idx->max_span = span;
        return true;
    }

    // Find last block with min_start <= start (or 0 if start < meta[0].min_start).
    const SyncSpanBlockMeta* meta = idx->meta;
    u32 lo = 0, hi = idx->block_count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (meta[mid].min_start <= start)
            lo = mid + 1;
        else
            hi = mid;
    }
    u32 bi = lo > 0 ? lo - 1 : 0;

    SyncSpanBlock* b = idx->blocks[bi];
    if (b->count == SYNC_SPAN_BLOCK_CAP) {
        if (!sync_span_index_ensure_block_cap(idx))
            return false;
        SyncSpanBlock* right = (SyncSpanBlock*)malloc(sizeof(SyncSpanBlock));
        if (!right)
            return false;
        const u32 half = SYNC_SPAN_BLOCK_CAP / 2;
        memcpy(right->items, b->items + half, (usize)(SYNC_SPAN_BLOCK_CAP - half) * sizeof(SyncSpanItem));
        right->count = SYNC_SPAN_BLOCK_CAP - half;
        right->min_start = right->items[0].start;
        right->max_end = sync_span_block_recompute_max_end(right);
        b->count = half;
        b->min_start = b->items[0].start;
        b->max_end = sync_span_block_recompute_max_end(b);
        memmove(&idx->blocks[bi + 2], &idx->blocks[bi + 1],
                (usize)(idx->block_count - bi - 1) * sizeof(SyncSpanBlock*));
        idx->blocks[bi + 1] = right;
        memmove(&idx->meta[bi + 2], &idx->meta[bi + 1],
                (usize)(idx->block_count - bi - 1) * sizeof(SyncSpanBlockMeta));
        u64 prev_prefix = bi > 0 ? idx->meta[bi - 1].prefix_max_end : 0;
        u64 left_prefix = b->max_end > prev_prefix ? b->max_end : prev_prefix;
        u64 right_prefix = right->max_end > left_prefix ? right->max_end : left_prefix;
        idx->meta[bi] = {b->min_start, b->items[b->count - 1].start, b->max_end, left_prefix};
        idx->meta[bi + 1] = {right->min_start, right->items[right->count - 1].start, right->max_end,
                             right_prefix};
        idx->block_count++;
        if (start >= right->min_start) {
            b = right;
            bi++;
        }
    }

    u32 pos = sync_span_block_lower_bound(b, start);
    if (pos < b->count)
        memmove(&b->items[pos + 1], &b->items[pos], (usize)(b->count - pos) * sizeof(SyncSpanItem));
    b->items[pos] = {start, end, payload};
    b->count++;
    b->min_start = b->items[0].start;
    SyncSpanBlockMeta& m = idx->meta[bi];
    m.min_start = b->min_start;
    m.last_start = b->items[b->count - 1].start;
    if (end > b->max_end) {
        b->max_end = end;
        m.max_end = end;
        if (end > m.prefix_max_end)
            sync_span_index_update_prefix_from(idx, bi);
    }
    idx->count++;
    u64 span = end > start ? end - start : 0;
    if (span > idx->max_span)
        idx->max_span = span;
    return true;
}

// First block whose last item has start >= target_start (or block_count if none).
static inline u32 sync_span_first_block_for_start(const SyncSpanIndex* idx, u64 start) {
    u32 n = idx->block_count;
    if (!n || idx->meta[n - 1].last_start < start)
        return n;
    const SyncSpanBlockMeta* meta = idx->meta;
    u32 lo = 0, hi = n;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (meta[mid].last_start < start)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static inline bool sync_span_index_remove(SyncSpanIndex* idx, u64 start, void* payload) {
    for (u32 bi = sync_span_first_block_for_start(idx, start);
         bi < idx->block_count && idx->meta[bi].min_start <= start; bi++) {
        SyncSpanBlock* b = idx->blocks[bi];
        for (u32 pos = sync_span_block_lower_bound(b, start); pos < b->count && b->items[pos].start == start;
             pos++) {
            if (b->items[pos].payload != payload)
                continue;
            u64 removed_end = b->items[pos].end;
            if (pos + 1 < b->count)
                memmove(&b->items[pos], &b->items[pos + 1],
                        (usize)(b->count - pos - 1) * sizeof(SyncSpanItem));
            b->count--;
            idx->count--;
            if (b->count == 0) {
                free(b);
                if (bi + 1 < idx->block_count) {
                    memmove(&idx->blocks[bi], &idx->blocks[bi + 1],
                            (usize)(idx->block_count - bi - 1) * sizeof(SyncSpanBlock*));
                    memmove(&idx->meta[bi], &idx->meta[bi + 1],
                            (usize)(idx->block_count - bi - 1) * sizeof(SyncSpanBlockMeta));
                }
                idx->block_count--;
                if (bi < idx->block_count)
                    sync_span_index_update_prefix_from(idx, bi);
            } else {
                b->min_start = b->items[0].start;
                idx->meta[bi].min_start = b->min_start;
                idx->meta[bi].last_start = b->items[b->count - 1].start;
                if (removed_end == b->max_end) {
                    b->max_end = sync_span_block_recompute_max_end(b);
                    idx->meta[bi].max_end = b->max_end;
                    sync_span_index_update_prefix_from(idx, bi);
                }
            }
            return true;
        }
    }
    return false;
}

template <typename Fn>
static inline void sync_span_index_for_each_at_start(const SyncSpanIndex* idx, u64 start, Fn&& fn) {
    for (u32 bi = sync_span_first_block_for_start(idx, start);
         bi < idx->block_count && idx->meta[bi].min_start <= start; bi++) {
        const SyncSpanBlock* b = idx->blocks[bi];
        for (u32 pos = sync_span_block_lower_bound(b, start); pos < b->count && b->items[pos].start == start;
             pos++) {
            fn(b->items[pos]);
        }
    }
}

template <typename Fn>
static inline void sync_span_index_for_each_overlap(const SyncSpanIndex* idx, u64 start, u64 end, Fn&& fn) {
    u32 n = idx->block_count;
    if (!n || start >= end)
        return;
    const SyncSpanBlockMeta* meta = idx->meta;
    if (meta[n - 1].prefix_max_end <= start || meta[0].min_start >= end)
        return;
    // First block with min_start >= end: no block at or after `hi` can overlap [start, end).
    u32 lo = 0, hi = n;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (meta[mid].min_start < end)
            lo = mid + 1;
        else
            hi = mid;
    }
    for (u32 bi = hi; bi-- > 0;) {
        if (meta[bi].prefix_max_end <= start)
            break;
        if (meta[bi].max_end <= start)
            continue;
        const SyncSpanBlock* b = idx->blocks[bi];
        u32 pos = meta[bi].last_start < end ? b->count : sync_span_block_lower_bound(b, end);
        for (u32 i = pos; i-- > 0;) {
            if (b->items[i].end > start)
                fn(b->items[i]);
        }
    }
}

template <typename Fn> static inline void sync_span_index_for_each(const SyncSpanIndex* idx, Fn&& fn) {
    for (u32 bi = 0; bi < idx->block_count; bi++) {
        const SyncSpanBlock* b = idx->blocks[bi];
        for (u32 i = 0; i < b->count; i++)
            fn(b->items[i]);
    }
}
