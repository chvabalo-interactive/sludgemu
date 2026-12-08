#pragma once

#include <stdlib.h>
#include <string.h>

#include "common/types.h"

// 2-level sorted interval block index (B-tree leaf size 256) for tracked texture spans.
// Replaces a single flat 40,000-entry array (1.6 MiB memmove per insert/remove) with L1-sized
// 6 KiB blocks, per-block min_start and max_end for interval pruning, and O(log B) search.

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

struct SyncSpanIndex {
    SyncSpanBlock** blocks;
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
    SyncSpanBlock** grown = (SyncSpanBlock**)realloc(idx->blocks, (usize)cap * sizeof(SyncSpanBlock*));
    if (!grown)
        return false;
    idx->blocks = grown;
    idx->block_capacity = cap;
    return true;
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
        idx->block_count = 1;
        idx->count = 1;
        u64 span = end > start ? end - start : 0;
        if (span > idx->max_span)
            idx->max_span = span;
        return true;
    }

    // Find last block with min_start <= start (or 0 if start < blocks[0]->min_start).
    u32 lo = 0, hi = idx->block_count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (idx->blocks[mid]->min_start <= start)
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
        idx->block_count++;
        if (start >= right->min_start)
            b = right;
    }

    u32 pos = sync_span_block_lower_bound(b, start);
    if (pos < b->count)
        memmove(&b->items[pos + 1], &b->items[pos], (usize)(b->count - pos) * sizeof(SyncSpanItem));
    b->items[pos] = {start, end, payload};
    b->count++;
    b->min_start = b->items[0].start;
    if (end > b->max_end)
        b->max_end = end;
    idx->count++;
    u64 span = end > start ? end - start : 0;
    if (span > idx->max_span)
        idx->max_span = span;
    return true;
}

// First block whose last item has start >= target_start (or block_count if none).
static inline u32 sync_span_first_block_for_start(const SyncSpanIndex* idx, u64 start) {
    u32 lo = 0, hi = idx->block_count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        const SyncSpanBlock* b = idx->blocks[mid];
        if (b->items[b->count - 1].start < start)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static inline bool sync_span_index_remove(SyncSpanIndex* idx, u64 start, void* payload) {
    for (u32 bi = sync_span_first_block_for_start(idx, start);
         bi < idx->block_count && idx->blocks[bi]->min_start <= start; bi++) {
        SyncSpanBlock* b = idx->blocks[bi];
        for (u32 pos = sync_span_block_lower_bound(b, start);
             pos < b->count && b->items[pos].start == start; pos++) {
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
                if (bi + 1 < idx->block_count)
                    memmove(&idx->blocks[bi], &idx->blocks[bi + 1],
                            (usize)(idx->block_count - bi - 1) * sizeof(SyncSpanBlock*));
                idx->block_count--;
            } else {
                b->min_start = b->items[0].start;
                if (removed_end == b->max_end)
                    b->max_end = sync_span_block_recompute_max_end(b);
            }
            return true;
        }
    }
    return false;
}

template <typename Fn>
static inline void sync_span_index_for_each_at_start(const SyncSpanIndex* idx, u64 start, Fn&& fn) {
    for (u32 bi = sync_span_first_block_for_start(idx, start);
         bi < idx->block_count && idx->blocks[bi]->min_start <= start; bi++) {
        const SyncSpanBlock* b = idx->blocks[bi];
        for (u32 pos = sync_span_block_lower_bound(b, start);
             pos < b->count && b->items[pos].start == start; pos++) {
            fn(b->items[pos]);
        }
    }
}

template <typename Fn>
static inline void sync_span_index_for_each_overlap(const SyncSpanIndex* idx, u64 start, u64 end, Fn&& fn) {
    if (!idx->block_count || start >= end)
        return;
    // First block with min_start >= end: no block at or after `hi` can overlap [start, end).
    u32 lo = 0, hi = idx->block_count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        if (idx->blocks[mid]->min_start < end)
            lo = mid + 1;
        else
            hi = mid;
    }
    for (u32 bi = hi; bi-- > 0;) {
        const SyncSpanBlock* b = idx->blocks[bi];
        if (b->max_end <= start) {
            u64 last_start = b->items[b->count - 1].start;
            if (idx->max_span && last_start <= start && start - last_start >= idx->max_span)
                break;
            continue;
        }
        u32 pos = b->items[b->count - 1].start < end ? b->count : sync_span_block_lower_bound(b, end);
        for (u32 i = pos; i-- > 0;) {
            if (b->items[i].end > start)
                fn(b->items[i]);
        }
    }
}

template <typename Fn>
static inline void sync_span_index_for_each(const SyncSpanIndex* idx, Fn&& fn) {
    for (u32 bi = 0; bi < idx->block_count; bi++) {
        const SyncSpanBlock* b = idx->blocks[bi];
        for (u32 i = 0; i < b->count; i++)
            fn(b->items[i]);
    }
}
