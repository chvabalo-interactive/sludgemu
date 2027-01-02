// Tests for the page tables' entries and their per-tile counts (gpu/page_entries): every entry mapping a
// tile is counted, through either segment reaching a page and at every address showing the same frame,
// and a tile is handed back only once nothing maps it after stale pages are resolved again.

#include <stdlib.h>
#include <string.h>

#include "gpu/page_entries.h"
#include "test.h"

#define GRANULE (1ull << PT_SEGMENT_SHIFT)

static u32 tile_entry(u32 tile, bool writable) {
    return (tile + 1) | (writable ? PT_ENTRY_WRITABLE : 0);
}

// Where a title address lies in segment `index`.
static u32 page_in(u32 index, u64 va) {
    return (u32)((va - ((u64)index << PT_SEGMENT_SHIFT)) >> PT_PAGE_SHIFT);
}

static u32 count_entries(const PageEntries* e, u32 tile) {
    u32 n = 0;
    for (u32 s = 0; s < PT_MAX_SEGMENTS; s++)
        for (u32 p = 0; e->segments[s] && p < PT_SEGMENT_PAGES; p++)
            n += pt_entry_tile(e->segments[s][p]) == tile;
    return n;
}

static u32 drain_unmapped(PageEntries* e, u32* tiles, u32 max) {
    u32 n = 0, t = 0;
    while (page_entries_next_unmapped(e, &t))
        if (n < max)
            tiles[n++] = t;
    return n;
}

// Stales what a visit reaches, as the page tables do when mappings change.
static void stale_visit(void* context, u32 index, u32 page) {
    PageEntries* e = (PageEntries*)context;
    u32 entry = page_entry(e, index, page);
    if (entry && (entry & PT_ENTRY_VALUE) != PT_ENTRY_STALE)
        page_entries_set(e, index, page, PT_ENTRY_STALE | (entry & PT_ENTRY_WRITABLE));
}

static void test_entry_encoding() {
    CHECK(!pt_entry_mapped(0));
    CHECK(!pt_entry_mapped(PT_ENTRY_EMPTY) && !pt_entry_mapped(PT_ENTRY_EMPTY | PT_ENTRY_WRITABLE));
    CHECK(!pt_entry_mapped(PT_ENTRY_STALE | PT_ENTRY_WRITABLE) && !pt_entry_mapped(PT_ENTRY_WINDOW) &&
          !pt_entry_mapped(PT_ENTRY_PREFER_WINDOW));
    CHECK(pt_entry_tile(tile_entry(0, false)) == 0 && pt_entry_tile(tile_entry(41, true)) == 41);
    CHECK(pt_entry_tile(tile_entry(41, true) | PT_ENTRY_PARTIAL_WRITE) == 41);
    CHECK(pt_entry_tile(PT_ENTRY_STALE) == PT_NO_TILE &&
          pt_entry_tile(PT_ENTRY_PREFER_WINDOW) == PT_NO_TILE && pt_entry_tile(0) == PT_NO_TILE);
    // The flag bits and the value don't overlap, and the specials stay the top values of the field.
    const u32 flags[] = {PT_ENTRY_PARTIAL_READ, PT_ENTRY_ROUTE_PIN, PT_ENTRY_PARTIAL_WRITE,
                         PT_ENTRY_WRITABLE};
    u32 all = PT_ENTRY_VALUE;
    for (u32 i = 0; i < ARRAY_COUNT(flags); i++) {
        CHECK((all & flags[i]) == 0);
        all |= flags[i];
    }
    CHECK(all == 0xFFFFFFFFu);
    CHECK(PT_ENTRY_STALE == PT_ENTRY_VALUE && PT_ENTRY_EMPTY == PT_ENTRY_VALUE - 1 &&
          PT_ENTRY_WINDOW == PT_ENTRY_VALUE - 2 && PT_ENTRY_PREFER_WINDOW == PT_ENTRY_VALUE - 3);
    CHECK((PT_ENTRY_LOGICAL_ZERO & PT_ENTRY_VALUE) == PT_ENTRY_EMPTY &&
          !pt_entry_mapped(PT_ENTRY_LOGICAL_ZERO));
    // A partial tile is still mapped, to the same tile; the specials never are.
    CHECK(pt_entry_mapped(tile_entry(41, false) | PT_ENTRY_PARTIAL_READ));
    CHECK(pt_entry_tile(tile_entry(41, true) | PT_ENTRY_PARTIAL_READ | PT_ENTRY_PARTIAL_WRITE) == 41);
    CHECK(pt_entry_tile(tile_entry(PT_ENTRY_PREFER_WINDOW - 2, false) | PT_ENTRY_PARTIAL_READ) ==
          PT_ENTRY_PREFER_WINDOW - 2); // the highest tile an entry names
    CHECK(!pt_entry_mapped(PT_ENTRY_EMPTY | PT_ENTRY_PARTIAL_READ) &&
          !pt_entry_mapped(PT_ENTRY_STALE | PT_ENTRY_PARTIAL_READ));
    CHECK(!pt_entry_route_satisfied(tile_entry(41, false) | PT_ENTRY_PARTIAL_READ));
    CHECK(pt_entry_route_satisfied(PT_ENTRY_WINDOW | PT_ENTRY_PARTIAL_READ));
    // The address directory publishes whole tiles only.
    CHECK(pt_entry_publishable(tile_entry(41, true) | PT_ENTRY_PARTIAL_WRITE | PT_ENTRY_ROUTE_PIN));
    CHECK(!pt_entry_publishable(tile_entry(41, false) | PT_ENTRY_PARTIAL_READ));
    CHECK(!pt_entry_publishable(PT_ENTRY_LOGICAL_ZERO) && !pt_entry_publishable(PT_ENTRY_WINDOW));
}

// Runs of a 4 KiB sub-page mask, in order, as watches over a unit's reach are laid out.
static void test_mask_runs() {
    struct Case {
        u16 mask;
        u32 runs;
        u32 start[8];
        u32 count[8];
    };
    const Case cases[] = {
        {0x0000u, 0, {}, {}},
        {0xFFFFu, 1, {0}, {16}},
        {0x0001u, 1, {0}, {1}},
        {0x8000u, 1, {15}, {1}},
        {0x0F0Fu, 2, {0, 8}, {4, 4}},
        {0x8001u, 2, {0, 15}, {1, 1}},
        {0x5555u, 8, {0, 2, 4, 6, 8, 10, 12, 14}, {1, 1, 1, 1, 1, 1, 1, 1}},
        {0x7FFEu, 1, {1}, {14}},
    };
    for (u32 c = 0; c < ARRAY_COUNT(cases); c++) {
        const Case& k = cases[c];
        u32 n = 0;
        u16 rebuilt = 0;
        for (u32 at = 0, start, count; pt_mask_next_run(k.mask, &at, &start, &count); n++) {
            CHECK(n < k.runs && start == k.start[n] && count == k.count[n]);
            CHECK(at == start + count);
            rebuilt |= pt_mask_run_bits(start, count);
        }
        CHECK(n == k.runs && rebuilt == k.mask);
    }
    // Starting past a run skips it.
    u32 at = 5, start = 0, count = 0;
    CHECK(pt_mask_next_run(0x0F0Fu, &at, &start, &count) && start == 8 && count == 4 && at == 12);

    // Sub-page counts.
    CHECK(pt_mask_parts(0) == 0 && pt_mask_parts(0xFFFFu) == 16 && pt_mask_parts(0x8001u) == 2);
    CHECK(pt_mask_parts(0x5555u) == 8 && pt_mask_parts(0x0F0Fu) == 8 && pt_mask_parts(0x0100u) == 1);

    // Watch layouts: coarse watches are the runs, fine ones the sub-pages; both rebuild the layout.
    for (u32 c = 0; c < ARRAY_COUNT(cases); c++) {
        const Case& k = cases[c];
        u32 n = 0;
        u16 rebuilt = 0;
        for (u32 w = 0, s, len; pt_watch_next(k.mask, PT_WATCH_COARSE, &w, &s, &len); n++) {
            CHECK(s == k.start[n] && len == k.count[n]);
            CHECK(pt_watch_in_layout(k.mask, PT_WATCH_COARSE, s, len));
            CHECK(pt_watch_in_layout(k.mask, PT_WATCH_FINE, s, len) == (len == 1));
            rebuilt |= pt_mask_run_bits(s, len);
        }
        CHECK(n == k.runs && rebuilt == k.mask);
        n = 0;
        rebuilt = 0;
        u32 last = 0;
        for (u32 w = 0, s, len; pt_watch_next(k.mask, PT_WATCH_FINE, &w, &s, &len); n++) {
            CHECK(len == 1 && (n == 0 || s > last));
            CHECK(pt_watch_in_layout(k.mask, PT_WATCH_FINE, s, 1));
            last = s;
            rebuilt |= (u16)(1u << s);
        }
        CHECK(n == pt_mask_parts(k.mask) && rebuilt == k.mask);
    }
    // A run is a coarse watch only when nothing of the layout adjoins it.
    CHECK(pt_watch_in_layout(0x00F0u, PT_WATCH_COARSE, 4, 4));
    CHECK(!pt_watch_in_layout(0x00F0u, PT_WATCH_COARSE, 4, 3)); // the run goes on
    CHECK(!pt_watch_in_layout(0x01F0u, PT_WATCH_COARSE, 4, 4));
    CHECK(!pt_watch_in_layout(0x00F8u, PT_WATCH_COARSE, 4, 4));
    CHECK(!pt_watch_in_layout(0x00F0u, PT_WATCH_COARSE, 3, 4)); // not all in the layout
    CHECK(pt_watch_in_layout(0xFFFFu, PT_WATCH_COARSE, 0, 16) && !pt_watch_in_layout(0xFFFFu, PT_WATCH_FINE, 0, 16));
    CHECK(pt_watch_in_layout(0x00F0u, PT_WATCH_FINE, 5, 1) && !pt_watch_in_layout(0x00F0u, PT_WATCH_FINE, 3, 1));
    CHECK(pt_watch_in_layout(0x0010u, PT_WATCH_COARSE, 4, 1) && pt_watch_in_layout(0x0010u, PT_WATCH_FINE, 4, 1));

    // Splits cut a run's watches: 0x00F0 cut before sub-pages 5 and 7 is watched as 4, 5..6 and 7.
    {
        const u16 splits = (1u << 5) | (1u << 7);
        static const u32 starts[] = {4, 5, 7}, counts[] = {1, 2, 1};
        u32 n = 0;
        for (u32 w = 0, s, len; pt_watch_next(0x00F0u, splits, &w, &s, &len); n++) {
            CHECK(n < 3 && s == starts[n] && len == counts[n]);
            CHECK(pt_watch_in_layout(0x00F0u, splits, s, len));
        }
        CHECK(n == 3);
        CHECK(!pt_watch_in_layout(0x00F0u, splits, 5, 1));  // its watch goes on to 6
        CHECK(!pt_watch_in_layout(0x00F0u, splits, 4, 2));  // a cut inside
        CHECK(!pt_watch_in_layout(0x00F0u, splits, 5, 3));
        CHECK(pt_watch_in_layout(0x00F0u, (u16)(1u << 4), 4, 4)); // a cut at a run's start changes nothing
        CHECK(pt_watch_in_layout(0x00F1u, splits, 0, 1)); // cuts where the layout has no sub-page don't either
    }

    // Learning: sub-pages written together join; many at once go coarse; a relearn starts from fine.
    CHECK(pt_watch_learn(PT_WATCH_FINE, 0x0030u, false) == (u16)(PT_WATCH_FINE & ~(1u << 5)));
    CHECK(pt_watch_learn(PT_WATCH_FINE, 0x0010u, false) == PT_WATCH_FINE);  // one alone joins nothing
    CHECK(pt_watch_learn(PT_WATCH_FINE, 0x0050u, false) == PT_WATCH_FINE);  // nor two apart
    CHECK(pt_watch_learn(PT_WATCH_FINE, 0x0070u, false) == (u16)(PT_WATCH_FINE & ~((1u << 5) | (1u << 6))));
    CHECK(pt_watch_learn((u16)(PT_WATCH_FINE & ~(1u << 5)), 0x0300u, false) ==
          (u16)(PT_WATCH_FINE & ~((1u << 5) | (1u << 9)))); // joins made before stay
    CHECK(pt_watch_learn(PT_WATCH_FINE, 0x00FFu, false) == PT_WATCH_COARSE);
    CHECK(pt_watch_learn(PT_WATCH_COARSE, 0x0030u, true) == PT_WATCH_FINE);
    CHECK(pt_watch_learn(PT_WATCH_COARSE, 0x0030u, false) == PT_WATCH_COARSE);
    CHECK(!pt_mask_next_run(0x0F0Fu, &at, &start, &count) && at == 16);
    CHECK(pt_mask_run_bits(0, 16) == 0xFFFFu && pt_mask_run_bits(3, 2) == 0x0018u);
}

// A page in granule 1 lies in segment 1 and in segment 0 (which reaches 4 GiB): both entries count. An
// alias of the same frame at another address counts too; the tile is noted once all of them are stale.
static void test_counts_across_segments_and_aliases() {
    PageEntries e;
    CHECK(page_entries_init(&e, 16));
    CHECK(page_entries_add_segment(&e, 0) && page_entries_add_segment(&e, 1));
    u64 a = GRANULE + 5 * PT_PAGE_SIZE; // in segments 0 and 1
    u64 b = GRANULE / 2;                // in segment 0 only
    CHECK(page_entries_set(&e, 1, page_in(1, a), tile_entry(3, false)) == 0);
    CHECK(page_entries_set(&e, 0, page_in(0, a), tile_entry(3, false)) == 0);
    CHECK(page_entries_set(&e, 0, page_in(0, b), tile_entry(3, false)) == 0);
    CHECK(page_entries_refs(&e, 3) == 3 && count_entries(&e, 3) == 3);
    // Writability changes nothing; empty, window and stale entries count nothing.
    CHECK(page_entries_set(&e, 0, page_in(0, b), tile_entry(3, true)) == tile_entry(3, false));
    CHECK(page_entries_refs(&e, 3) == 3);
    page_entries_set(&e, 0, 6, PT_ENTRY_PREFER_WINDOW);
    page_entries_set(&e, 0, 7, PT_ENTRY_EMPTY);
    page_entries_set(&e, 0, 8, PT_ENTRY_WINDOW);
    page_entries_set(&e, 0, 9, PT_ENTRY_STALE);
    CHECK(page_entries_set(&e, 0, 6, tile_entry(4, false)) == PT_ENTRY_PREFER_WINDOW);
    CHECK(page_entries_refs(&e, 4) == 1);
    CHECK(page_entries_set(&e, 0, 6, PT_ENTRY_WINDOW) == tile_entry(4, false));
    CHECK(page_entries_refs(&e, 4) == 0);
    u32 tmp[4];
    CHECK(drain_unmapped(&e, tmp, 4) == 1 && tmp[0] == 4);
    CHECK(page_entries_refs(&e, 3) == 3);
    for (u32 t = 0; t < 16; t++)
        CHECK(page_entries_refs(&e, t) == count_entries(&e, t));

    // The title unmaps `a`: both segments' entries go stale, the alias at `b` still maps the tile.
    page_entries_visit(&e, a, PT_PAGE_SIZE, stale_visit, &e);
    CHECK(page_entries_refs(&e, 3) == 1);
    u32 tiles[8];
    CHECK(drain_unmapped(&e, tiles, 8) == 0);
    // Then `b`: nothing maps it, and it is noted once.
    page_entries_visit(&e, b, PT_PAGE_SIZE, stale_visit, &e);
    CHECK(page_entries_refs(&e, 3) == 0);
    CHECK(drain_unmapped(&e, tiles, 8) == 1 && tiles[0] == 3);
    CHECK(drain_unmapped(&e, tiles, 8) == 0);
    // Staled again (already stale) or set to nothing: no count goes below zero, nothing is noted again.
    page_entries_visit(&e, b, PT_PAGE_SIZE, stale_visit, &e);
    page_entries_set(&e, 0, page_in(0, b), PT_ENTRY_EMPTY);
    CHECK(page_entries_refs(&e, 3) == 0 && drain_unmapped(&e, tiles, 8) == 0);
    page_entries_free(&e);
}

// A frame the title moves within one batch: its old page goes stale (count 0, noted), its new page maps it
// when resolved again before anyone looks, so it is passed over. A page remapped straight to another tile
// notes the old one.
static void test_moves_and_replacements() {
    PageEntries e;
    CHECK(page_entries_init(&e, 16));
    CHECK(page_entries_add_segment(&e, 2));
    u64 base = 2 * GRANULE;
    u64 a = base + 10 * PT_PAGE_SIZE, b = base + 20 * PT_PAGE_SIZE;
    page_entries_set(&e, 2, page_in(2, a), tile_entry(5, true));
    page_entries_visit(&e, a, PT_PAGE_SIZE, stale_visit, &e);
    CHECK(page_entries_refs(&e, 5) == 0);
    page_entries_set(&e, 2, page_in(2, b), tile_entry(5, true)); // where it went, resolved again
    u32 tiles[8];
    CHECK(drain_unmapped(&e, tiles, 8) == 0);
    CHECK(page_entries_refs(&e, 5) == 1);
    // Noted again the next time its count drops to 0.
    page_entries_set(&e, 2, page_in(2, b), tile_entry(6, false));
    CHECK(page_entries_refs(&e, 5) == 0 && page_entries_refs(&e, 6) == 1);
    CHECK(drain_unmapped(&e, tiles, 8) == 1 && tiles[0] == 5);
    // Dropping several at once notes each once.
    page_entries_set(&e, 2, page_in(2, a), tile_entry(7, false));
    page_entries_visit(&e, base, 64 * PT_PAGE_SIZE, stale_visit, &e);
    CHECK(drain_unmapped(&e, tiles, 8) == 2 && tiles[0] != tiles[1]);
    CHECK((tiles[0] == 6 || tiles[0] == 7) && (tiles[1] == 6 || tiles[1] == 7));
    page_entries_free(&e);
}

static u32 s_visits[PT_MAX_SEGMENTS][4]; // per segment: visits of a few pages watched by the test
static u32 s_visit_total;

struct VisitProbe {
    u32 index;
    u32 page;
};

static void count_visit(void* context, u32 index, u32 page) {
    const VisitProbe* probes = (const VisitProbe*)context;
    s_visit_total++;
    for (u32 i = 0; i < 4; i++)
        if (probes[i].index == index && probes[i].page == page)
            s_visits[index][i]++;
}

// Visits reach every existing segment covering a page, each (segment, page) once, and nothing outside the
// range or in segments that don't exist.
static void test_visit_geometry() {
    PageEntries e;
    CHECK(page_entries_init(&e, 1));
    CHECK(page_entries_add_segment(&e, 0) && page_entries_add_segment(&e, 1) &&
          page_entries_add_segment(&e, 3));

    // A range across the 2 GiB boundary, starting and ending mid-page: segment 0 sees all of it (it reaches
    // 4 GiB), segment 1 the part from 2 GiB.
    u64 base = GRANULE - 3 * PT_PAGE_SIZE + 100, size = 5 * PT_PAGE_SIZE;
    VisitProbe probes[4] = {
        {0, page_in(0, GRANULE - 3 * PT_PAGE_SIZE)}, {0, page_in(0, GRANULE + PT_PAGE_SIZE)}, {1, 0}, {1, 2}};
    memset(s_visits, 0, sizeof(s_visits));
    s_visit_total = 0;
    page_entries_visit(&e, base, size, count_visit, probes);
    // Pages [G - 3, G + 2] in segment 0 (6 pages: the range ends 100 bytes into page G + 2), [G, G + 2] in
    // segment 1.
    CHECK(s_visit_total == 6 + 3);
    CHECK(s_visits[0][0] == 1 && s_visits[0][1] == 1 && s_visits[1][2] == 1 && s_visits[1][3] == 1);

    // Granule 2 lies in segments 2 (missing) and 1: only segment 1's pages are visited. Granule 3 in
    // segments 3 and 2: only 3's.
    s_visit_total = 0;
    page_entries_visit(&e, 2 * GRANULE, 2 * PT_PAGE_SIZE, count_visit, probes);
    CHECK(s_visit_total == 2);
    s_visit_total = 0;
    page_entries_visit(&e, 3 * GRANULE + GRANULE - PT_PAGE_SIZE, PT_PAGE_SIZE, count_visit, probes);
    CHECK(s_visit_total == 1);
    // Nothing for an empty range; the whole space visits every page of every segment once.
    s_visit_total = 0;
    page_entries_visit(&e, GRANULE, 0, count_visit, probes);
    CHECK(s_visit_total == 0);
    page_entries_visit(&e, 0, (u64)PT_MAX_SEGMENTS << PT_SEGMENT_SHIFT, count_visit, probes);
    CHECK(s_visit_total == 3 * PT_SEGMENT_PAGES);
    page_entries_free(&e);
}

// A model of the page tables over a few frames: pages around the segment boundaries are routed (through
// both segments where two reach them), the title maps, unmaps, remaps and aliases frames, mapping changes
// stale every entry of the page, and a flush resolves stale entries to what is mapped now, then frees the
// tiles nothing maps. After every flush the counts equal the entries, and every frame holding a tile is
// mapped by an entry.
#define MODEL_PAGES  24
#define MODEL_FRAMES 12

struct Model {
    PageEntries e;
    u64 vas[MODEL_PAGES];
    s32 frame_at[MODEL_PAGES]; // -1: nothing mapped
    u32 tile_of[MODEL_FRAMES]; // PT_NO_TILE: none (a tile is the frame's index here)
    u32 frees;
};

// The existing segments reaching `va`: the one starting in its granule and the one before.
static u32 model_segments(const Model* m, u64 va, u32* indexes) {
    u32 n = 0;
    u64 granule = va >> PT_SEGMENT_SHIFT;
    if (granule < PT_MAX_SEGMENTS && m->e.segments[granule])
        indexes[n++] = (u32)granule;
    // The segment before reaches all but the granule's last page.
    if (granule > 0 && granule - 1 < PT_MAX_SEGMENTS && m->e.segments[granule - 1] &&
        va - ((granule - 1) << PT_SEGMENT_SHIFT) < PT_SEGMENT_SIZE)
        indexes[n++] = (u32)granule - 1;
    return n;
}

// Resolves an entry to what page `p` shows now, giving its frame a tile.
static void model_resolve(Model* m, u32 index, u32 p, bool writable) {
    s32 f = m->frame_at[p];
    u32 entry = PT_ENTRY_EMPTY | (writable ? PT_ENTRY_WRITABLE : 0);
    if (f >= 0) {
        m->tile_of[f] = (u32)f;
        entry = tile_entry((u32)f, writable);
    }
    page_entries_set(&m->e, index, page_in(index, m->vas[p]), entry);
}

static void model_route(Model* m, u32 p) {
    u32 indexes[2];
    u32 n = model_segments(m, m->vas[p], indexes);
    for (u32 i = 0; i < n; i++) {
        u32 page = page_in(indexes[i], m->vas[p]);
        u32 entry = page_entry(&m->e, indexes[i], page);
        if (!entry || (entry & PT_ENTRY_VALUE) == PT_ENTRY_STALE)
            model_resolve(m, indexes[i], p, (entry & PT_ENTRY_WRITABLE) != 0 || (p & 1));
    }
}

static void model_map(Model* m, u32 p, s32 frame) {
    m->frame_at[p] = frame;
    page_entries_visit(&m->e, m->vas[p], PT_PAGE_SIZE, stale_visit, &m->e);
}

static void model_flush(Model* m) {
    for (u32 p = 0; p < MODEL_PAGES; p++) {
        u32 indexes[2];
        u32 n = model_segments(m, m->vas[p], indexes);
        for (u32 i = 0; i < n; i++) {
            u32 entry = page_entry(&m->e, indexes[i], page_in(indexes[i], m->vas[p]));
            if ((entry & PT_ENTRY_VALUE) == PT_ENTRY_STALE)
                model_resolve(m, indexes[i], p, (entry & PT_ENTRY_WRITABLE) != 0);
        }
    }
    u32 tile;
    while (page_entries_next_unmapped(&m->e, &tile)) {
        CHECK(tile < MODEL_FRAMES && m->tile_of[tile] == tile && count_entries(&m->e, tile) == 0);
        if (tile < MODEL_FRAMES)
            m->tile_of[tile] = PT_NO_TILE;
        m->frees++;
    }
    for (u32 t = 0; t < MODEL_FRAMES; t++) {
        u32 n = count_entries(&m->e, t);
        CHECK(page_entries_refs(&m->e, t) == n);
        CHECK((m->tile_of[t] != PT_NO_TILE) == (n != 0)); // a tile lives exactly while something maps it
    }
}

static void test_model() {
    Model* m = (Model*)calloc(1, sizeof(Model));
    CHECK(m && page_entries_init(&m->e, MODEL_FRAMES));
    if (!m)
        return;
    CHECK(page_entries_add_segment(&m->e, 0) && page_entries_add_segment(&m->e, 1) &&
          page_entries_add_segment(&m->e, 3));
    // Pages on both sides of the 2, 4, 6 and 8 GiB boundaries.
    for (u32 p = 0; p < MODEL_PAGES; p++) {
        u64 boundary = (u64)(1 + p % 4) * GRANULE;
        s64 offset = (s64)(p / 4) - 3;
        m->vas[p] = boundary + (u64)(offset * (s64)PT_PAGE_SIZE);
        m->frame_at[p] = -1;
    }
    for (u32 f = 0; f < MODEL_FRAMES; f++)
        m->tile_of[f] = PT_NO_TILE;

    u32 seed = 12345;
    for (u32 step = 0; step < 4000; step++) {
        seed = seed * 1664525u + 1013904223u;
        u32 r = seed >> 8;
        u32 p = r % MODEL_PAGES;
        switch ((r >> 8) % 6) {
        case 0:
        case 1:
            model_route(m, p);
            break;
        case 2: // map a frame, often one shown elsewhere already (an alias)
            model_map(m, p, (s32)((r >> 12) % MODEL_FRAMES));
            break;
        case 3: // unmap
            model_map(m, p, -1);
            break;
        case 4: { // move a frame: unmapped at one page, mapped at another, in one batch
            u32 q = (r >> 12) % MODEL_PAGES;
            s32 f = m->frame_at[p];
            model_map(m, p, -1);
            model_map(m, q, f);
            break;
        }
        default:
            model_flush(m);
            break;
        }
    }
    model_flush(m);
    CHECK(m->frees > 0);
    // Everything unmapped: every tile goes.
    for (u32 p = 0; p < MODEL_PAGES; p++)
        model_map(m, p, -1);
    model_flush(m);
    for (u32 f = 0; f < MODEL_FRAMES; f++)
        CHECK(m->tile_of[f] == PT_NO_TILE && page_entries_refs(&m->e, f) == 0);
    page_entries_free(&m->e);
    free(m);
}

// Applies runs from `now` onto `before` (what an upload of the changed dwords does to the tile's copy).
static void apply_runs(u32* before, const u32* now, const PageRun* runs, u32 n) {
    for (u32 r = 0; r < n; r++)
        memcpy(before + runs[r].first, now + runs[r].first, runs[r].count * 4);
}

// Changed-dword uploads: runs are exact (an unchanged dword splits two changed ones, since the tile may hold
// a newer value there), in order, cover every changed dword, and a whole rewrite is one run.
static void test_page_diff() {
    u32* before = (u32*)malloc(PT_PAGE_SIZE);
    u32* now = (u32*)malloc(PT_PAGE_SIZE);
    PageRun* runs = (PageRun*)malloc(PT_PAGE_MAX_RUNS * sizeof(PageRun));
    if (!before || !now || !runs) {
        CHECK(false);
        return;
    }
    for (u32 i = 0; i < PT_PAGE_DWORDS; i++)
        before[i] = now[i] = i * 2654435761u;
    CHECK(page_diff(now, before, runs) == 0);

    // Edges and neighbours: the first dword, an odd run (pairs are compared at once), the last dword.
    now[0] ^= 1;
    now[5] ^= 1;
    now[6] ^= 1;
    now[7] ^= 1;
    now[9] ^= 1; // dword 8 unchanged splits the runs
    now[PT_PAGE_DWORDS - 1] ^= 1;
    u32 n = page_diff(now, before, runs);
    CHECK(n == 4);
    CHECK(runs[0].first == 0 && runs[0].count == 1);
    CHECK(runs[1].first == 5 && runs[1].count == 3);
    CHECK(runs[2].first == 9 && runs[2].count == 1);
    CHECK(runs[3].first == PT_PAGE_DWORDS - 1 && runs[3].count == 1);
    apply_runs(before, now, runs, n);
    CHECK(memcmp(before, now, PT_PAGE_SIZE) == 0);

    // Alternating dwords: the most runs a page has.
    for (u32 i = 0; i < PT_PAGE_DWORDS; i += 2)
        now[i] ^= 0x80000000u;
    n = page_diff(now, before, runs);
    CHECK(n == PT_PAGE_MAX_RUNS);
    CHECK(runs[n - 1].first == PT_PAGE_DWORDS - 2 && runs[n - 1].count == 1);
    apply_runs(before, now, runs, n);
    CHECK(memcmp(before, now, PT_PAGE_SIZE) == 0);

    // The title rewrote all of it: one run, the whole page.
    for (u32 i = 0; i < PT_PAGE_DWORDS; i++)
        now[i] = ~before[i];
    n = page_diff(now, before, runs);
    CHECK(n == 1 && runs[0].first == 0 && runs[0].count == PT_PAGE_DWORDS);

    // Random changes: applying the runs makes the copies equal, and nothing unchanged is in a run.
    memcpy(now, before, PT_PAGE_SIZE);
    u32 r = 12345;
    for (u32 round = 0; round < 50; round++) {
        for (u32 k = 0; k < 40; k++) {
            r = r * 1103515245u + 12345u;
            u32 at = (r >> 8) % PT_PAGE_DWORDS;
            now[at] += 1 + (r & 7);
        }
        n = page_diff(now, before, runs);
        u32 last_end = 0;
        bool exact = true;
        for (u32 k = 0; k < n; k++) {
            exact =
                exact && runs[k].count && runs[k].first >= last_end && (k == 0 || runs[k].first > last_end);
            for (u32 d = runs[k].first; d < runs[k].first + runs[k].count; d++)
                exact = exact && now[d] != before[d];
            last_end = runs[k].first + runs[k].count;
        }
        CHECK(exact);
        apply_runs(before, now, runs, n);
        CHECK(memcmp(before, now, PT_PAGE_SIZE) == 0);
    }

    // Masked diff: excludes taken 4 KiB sub-pages and coalesces runs crossing adjacent selected sub-pages.
    memcpy(before, now, PT_PAGE_SIZE);
    for (u32 i = 0; i < PT_PAGE_DWORDS; i++)
        now[i] ^= 0x12345678u;
    u16 mask = (u16)~0x3000u; // exclude 4 KiB sub-pages 12 and 13
    n = page_diff_masked(now, before, mask, runs);
    CHECK(n == 2);
    CHECK(runs[0].first == 0 && runs[0].count == 12 * 1024);
    CHECK(runs[1].first == 14 * 1024 && runs[1].count == 2 * 1024);
    apply_runs(before, now, runs, n);
    for (u32 hp = 0; hp < 16; hp++) {
        bool expect_eq = (mask & (1u << hp)) != 0;
        CHECK((memcmp(before + hp * 1024, now + hp * 1024, 4096) == 0) == expect_eq);
    }
    CHECK(page_diff_masked(now, before, 0, runs) == 0);

    // Sub-pages that just joined a unit's reach go up whole, even where `before` matches title memory:
    // of sub-pages 0, 1, 3 and 4 only dword 5 of sub-page 1 differs, 3 and 4 are whole, and sub-page 6
    // (which differs too) is outside the mask.
    memcpy(before, now, PT_PAGE_SIZE);
    now[1024 + 5] ^= 1u;
    now[6 * 1024] ^= 1u;
    n = page_diff_masked(now, before, 0x001Bu, runs, 0x0018u);
    CHECK(n == 2);
    CHECK(runs[0].first == 1024 + 5 && runs[0].count == 1);
    CHECK(runs[1].first == 3 * 1024 && runs[1].count == 2 * 1024);
    // Whole sub-pages outside the mask aren't runs; a whole mask with whole sub-pages isn't page_diff.
    CHECK(page_diff_masked(now, before, 0x0002u, runs, 0x0018u) == 1 && runs[0].first == 1024 + 5);
    n = page_diff_masked(now, before, 0xFFFFu, runs, 0x8000u);
    CHECK(n == 3 && runs[1].first == 6 * 1024 && runs[2].first == 15 * 1024 && runs[2].count == 1024);

    free(before);
    free(now);
    free(runs);
}

// Returning CPU access is not sufficient to let a texture upload read from the host.
static void test_copyback_source() {
    auto needs_tile = [](bool writers_done, bool merged, u64 submission, u64 completed) {
        const bool current = pt_copyback_complete(writers_done, merged ? 0xFFFFu : 0, 0, submission, completed);
        return pt_tile_gpu_newer(false, true, current);
    };
    CHECK(needs_tile(false, true, 7, 7)); // writer wait timed out before the best-effort copy
    CHECK(needs_tile(true, false, 7, 7)); // host view disappeared
    CHECK(needs_tile(true, true, 0, 9));  // no submission
    CHECK(needs_tile(true, true, 7, 6));
    CHECK(needs_tile(true, true, 7, UINT64_MAX));
    CHECK(!needs_tile(true, true, 7, 7));
    CHECK(!needs_tile(true, true, 7, 9));
    CHECK(!pt_copyback_complete(true, 0x0003, 0, 7, 7)); // unknown extent
    CHECK(!pt_copyback_complete(true, 0x0003, 0x8003, 7, 7)); // widened since the take
    CHECK(pt_copyback_complete(true, 0x0003, 0x0003, 7, 7));
    CHECK(pt_tile_gpu_newer(true, true, true));   // taken again
    CHECK(pt_tile_gpu_newer(false, true, false)); // GPU-only
    CHECK(!pt_tile_gpu_newer(false, false, false));
}

// Handing a taken page back to the CPU: nothing is copied and the CPU gets no access unless the writers
// are proven done, a host view exists, and the readback copy actually completed.
static void test_handoff_gate() {
    CHECK(!pt_handoff_allowed(false, true, 7, 7)); // writer wait timed out, failed or saw removal
    CHECK(!pt_handoff_allowed(false, true, 7, 9)); // never, whatever the copy did
    CHECK(!pt_handoff_allowed(true, false, 7, 7)); // no host view to copy into
    CHECK(!pt_handoff_allowed(true, true, 0, 9));  // copy never submitted
    CHECK(!pt_handoff_allowed(true, true, 7, 6));  // copy still running
    CHECK(!pt_handoff_allowed(true, true, 7, UINT64_MAX)); // removed device signals UINT64_MAX
    CHECK(pt_handoff_allowed(true, true, 7, 7));
    CHECK(pt_handoff_allowed(true, true, 7, 9));

    // A safe partial handoff is not a current view: only a merge covering every writable sub-page is.
    CHECK(!pt_copyback_complete(true, 0x0003, 0x8003, 7, 7));
    CHECK(pt_copyback_complete(true, 0x8003, 0x8003, 7, 7));
}

static void test_route_pin_and_clear_to_zero() {
    CHECK(!pt_entry_mapped(PT_ENTRY_EMPTY | PT_ENTRY_ROUTE_PIN));
    CHECK(!pt_entry_mapped(PT_ENTRY_STALE | PT_ENTRY_WRITABLE | PT_ENTRY_ROUTE_PIN));
    CHECK(!pt_entry_mapped(PT_ENTRY_WINDOW | PT_ENTRY_ROUTE_PIN));
    CHECK(!pt_entry_mapped(PT_ENTRY_PREFER_WINDOW | PT_ENTRY_ROUTE_PIN));
    CHECK(pt_entry_mapped(tile_entry(41, false) | PT_ENTRY_ROUTE_PIN));
    CHECK(pt_entry_tile(tile_entry(41, true) | PT_ENTRY_PARTIAL_WRITE | PT_ENTRY_ROUTE_PIN) == 41);
    CHECK(pt_entry_tile(PT_ENTRY_EMPTY | PT_ENTRY_ROUTE_PIN) == PT_NO_TILE);
    CHECK(pt_entry_tile(PT_ENTRY_STALE | PT_ENTRY_ROUTE_PIN) == PT_NO_TILE);

    // Route satisfaction for baked/raw translations: the sticky bit, or window service (the bit is
    // preserved across a window->tile demotion, so partial states read satisfied as soon as set).
    CHECK((PT_ENTRY_WINDOW | PT_ENTRY_ROUTE_PIN) != PT_ENTRY_WINDOW);
    CHECK(((PT_ENTRY_WINDOW | PT_ENTRY_ROUTE_PIN) & PT_ENTRY_VALUE) == PT_ENTRY_WINDOW);
    CHECK(pt_entry_route_satisfied(PT_ENTRY_WINDOW | PT_ENTRY_ROUTE_PIN));
    CHECK(pt_entry_route_satisfied(PT_ENTRY_WINDOW));
    CHECK(pt_entry_route_satisfied(PT_ENTRY_PREFER_WINDOW));
    CHECK(pt_entry_route_satisfied(tile_entry(41, false) | PT_ENTRY_ROUTE_PIN));
    CHECK(pt_entry_route_satisfied(PT_ENTRY_EMPTY | PT_ENTRY_ROUTE_PIN));
    CHECK(pt_entry_route_satisfied(PT_ENTRY_STALE | PT_ENTRY_WRITABLE | PT_ENTRY_ROUTE_PIN));
    CHECK(!pt_entry_route_satisfied(0));
    CHECK(!pt_entry_route_satisfied(tile_entry(41, false)));
    CHECK(!pt_entry_route_satisfied(PT_ENTRY_EMPTY));
    CHECK(!pt_entry_route_satisfied(PT_ENTRY_STALE | PT_ENTRY_WRITABLE));

    // Clearing an unreferenced tile entry directly to 0 unmaps the tile and notes it unmapped.
    PageEntries e;
    CHECK(page_entries_init(&e, 16));
    CHECK(page_entries_add_segment(&e, 0));
    CHECK(page_entries_set(&e, 0, 12, tile_entry(9, true)) == 0);
    CHECK(page_entries_refs(&e, 9) == 1);
    // Setting PT_ENTRY_ROUTE_PIN on the same tile keeps refcount unchanged.
    CHECK(page_entries_set(&e, 0, 12, tile_entry(9, true) | PT_ENTRY_ROUTE_PIN) == tile_entry(9, true));
    CHECK(page_entries_refs(&e, 9) == 1);
    u32 tiles[4];
    CHECK(drain_unmapped(&e, tiles, 4) == 0);
    // Clearing to 0 decrements refcount to 0 and notes tile 9 unmapped once.
    CHECK(page_entries_set(&e, 0, 12, 0) == (tile_entry(9, true) | PT_ENTRY_ROUTE_PIN));
    CHECK(page_entries_refs(&e, 9) == 0);
    CHECK(drain_unmapped(&e, tiles, 4) == 1 && tiles[0] == 9);
    CHECK(drain_unmapped(&e, tiles, 4) == 0);
    page_entries_free(&e);
}

static void test_view_ref_walk_and_same_span() {
    struct SpanCase {
        u32 first;
        u32 last;
        u32 max_blocks;
    };
    const SpanCase cases[] = {
        {0, 0, 1},
        {42, 42, 1},
        {0, 15, 1},
        {3, 18, 16},
        {0, 255, 1},
        {7, 506, 92},
        {0, 8191, 32},
        {13, 8204, 92},
        {65280, PT_SEGMENT_PAGES - 1, 92},
    };
    u8* covered = (u8*)malloc(PT_SEGMENT_PAGES);
    CHECK(covered != nullptr);
    if (!covered)
        return;
    for (u32 c = 0; c < ARRAY_COUNT(cases); c++) {
        memset(covered, 0, PT_SEGMENT_PAGES);
        u32 blocks = 0;
        pt_view_ref_walk(cases[c].first, cases[c].last, [&](u32 level, u32 idx) {
            blocks++;
            u32 span = level == 2 ? PT_VIEW_REF_L2_PAGES : (level == 1 ? PT_VIEW_REF_L1_PAGES : 1u);
            u32 base = idx * span;
            CHECK(base >= cases[c].first && base + span - 1 <= cases[c].last);
            for (u32 p = base; p < base + span; p++)
                covered[p]++;
        });
        CHECK(blocks > 0 && blocks <= cases[c].max_blocks);
        for (u32 p = 0; p < PT_SEGMENT_PAGES; p++) {
            u8 expected = (p >= cases[c].first && p <= cases[c].last) ? 1u : 0u;
            if (covered[p] != expected) {
                CHECK(false);
                break;
            }
        }
    }
    free(covered);

    u64 seg1 = 1ull << PT_SEGMENT_SHIFT;
    CHECK(pt_same_page_span(seg1 + 0x100, 256, seg1 + 0x4000, 1024));
    CHECK(pt_same_page_span(seg1 + 0xFFFF, 2, seg1 + 0x1000, PT_PAGE_SIZE + 16));
    CHECK(!pt_same_page_span(seg1 + 0x100, 256, seg1 + PT_PAGE_SIZE, 256));
    CHECK(!pt_same_page_span(seg1 + 0x100, 256, (2ull << PT_SEGMENT_SHIFT) + 0x100, 256));
    CHECK(!pt_same_page_span(0, 256, 0, 256));
    CHECK(!pt_same_page_span(seg1 + 0x100, 0, seg1 + 0x100, 0));
    CHECK(!pt_same_page_span(seg1 + 0x100, PT_SEGMENT_SIZE, seg1 + 0x100, PT_SEGMENT_SIZE));
}

static void test_pt_pin_cache_and_segment_bounds() {
    // Containment checks: aligned, unaligned, exact edges, zero size, overflow, and 2 GiB segment boundary.
    PtPinSpan s0 = {GRANULE - PT_PAGE_SIZE,
                    2 * PT_PAGE_SIZE}; // segment 0 covering [2 GiB - 64K, 2 GiB + 64K)
    CHECK(pt_pin_span_contains(s0, GRANULE - PT_PAGE_SIZE, 1));
    CHECK(pt_pin_span_contains(s0, GRANULE - PT_PAGE_SIZE + 0x1234, 0));
    CHECK(pt_pin_span_contains(s0, GRANULE - PT_PAGE_SIZE, 2 * PT_PAGE_SIZE));
    CHECK(!pt_pin_span_contains(s0, GRANULE - PT_PAGE_SIZE, 2 * PT_PAGE_SIZE + 1));
    CHECK(!pt_pin_span_contains(s0, GRANULE - 2 * PT_PAGE_SIZE, PT_PAGE_SIZE));
    // Segment-boundary trap: GRANULE itself hashes to segment 1, NOT segment 0!
    CHECK(!pt_pin_span_contains(s0, GRANULE, PT_PAGE_SIZE));
    CHECK(!pt_pin_span_contains(s0, GRANULE + 0x100, 64));
    // Overflow & empty-span guards.
    PtPinSpan empty = {GRANULE, 0};
    CHECK(!pt_pin_span_contains(empty, GRANULE, 1));
    CHECK(!pt_pin_span_contains(s0, ~0ull - 16, 64));
    CHECK(!pt_pin_span_contains(s0, ~0ull - 16, 16));

    // Same-segment sub-range containment.
    PtPinSpan wide = {GRANULE + 16 * PT_PAGE_SIZE, 64 * PT_PAGE_SIZE};
    CHECK(pt_pin_span_contains(wide, GRANULE + 16 * PT_PAGE_SIZE, 64 * PT_PAGE_SIZE));
    CHECK(pt_pin_span_contains(wide, GRANULE + 20 * PT_PAGE_SIZE + 0x40, 3 * PT_PAGE_SIZE));
    CHECK(!pt_pin_span_contains(wide, GRANULE + 79 * PT_PAGE_SIZE + 0x100, PT_PAGE_SIZE));

    // 4-way MRU cache: 4 spans colliding into the same bucket are all retained; a 5th evicts the oldest.
    u32 hash[PT_PIN_HASH_SLOTS] = {};
    PtPinSpan colliding[5] = {};
    u32 found = 0;
    u32 target_bucket = pt_pin_hash_bucket(GRANULE + PT_PAGE_SIZE);
    for (u64 p = 1; found < 5 && p < 4096; p++) {
        u64 va = GRANULE + p * PT_PAGE_SIZE;
        if (pt_pin_hash_bucket(va) == target_bucket) {
            colliding[found] = {va, PT_PAGE_SIZE};
            found++;
        }
    }
    CHECK(found == 5);
    for (u32 i = 0; i < 4; i++)
        pt_pin_cache_insert(hash, colliding[i].base, i + 1);
    for (u32 i = 0; i < 4; i++)
        CHECK(pt_pin_cache_contains(colliding, 4, hash, colliding[i].base + 0x200, 128));
    // Insert 5th into the same bucket -> oldest (index 0) evicted, indices 1..4 all hit.
    pt_pin_cache_insert(hash, colliding[4].base, 5);
    CHECK(!pt_pin_cache_contains(colliding, 5, hash, colliding[0].base, PT_PAGE_SIZE));
    for (u32 i = 1; i < 5; i++)
        CHECK(pt_pin_cache_contains(colliding, 5, hash, colliding[i].base, PT_PAGE_SIZE));
    // Zeroing hash clears all hits.
    memset(hash, 0, sizeof(hash));
    for (u32 i = 0; i < 5; i++)
        CHECK(!pt_pin_cache_contains(colliding, 5, hash, colliding[i].base, PT_PAGE_SIZE));

    // Hierarchical view_refs balance: exact pin + unpin across single, L1, L2, and mixed spans returns to 0.
    s32* l0 = (s32*)calloc(PT_SEGMENT_PAGES, sizeof(s32));
    s32* l1 = (s32*)calloc(PT_VIEW_REF_L1_COUNT, sizeof(s32));
    s32* l2 = (s32*)calloc(PT_VIEW_REF_L2_COUNT, sizeof(s32));
    CHECK(l0 && l1 && l2);
    if (l0 && l1 && l2) {
        auto add_span = [&](u32 first, u32 last, s32 delta) {
            pt_view_ref_walk(first, last, [&](u32 level, u32 idx) {
                s32* slot = level == 2 ? &l2[idx] : (level == 1 ? &l1[idx] : &l0[idx]);
                *slot += delta;
                CHECK(*slot >= 0);
            });
        };
        auto is_pinned = [&](u32 page) {
            return l0[page] > 0 || l1[page >> PT_VIEW_REF_L1_SHIFT] > 0 ||
                   l2[page >> PT_VIEW_REF_L2_SHIFT] > 0;
        };
        const u32 spans[][2] = {{5, 5}, {0, 15}, {16, 271}, {13, 300}, {65280, PT_SEGMENT_PAGES - 1}};
        for (u32 s = 0; s < ARRAY_COUNT(spans); s++)
            add_span(spans[s][0], spans[s][1], 1);
        CHECK(is_pinned(5) && is_pinned(0) && is_pinned(15) && is_pinned(256) && is_pinned(300) &&
              is_pinned(PT_SEGMENT_PAGES - 1));
        CHECK(!is_pinned(301) && !is_pinned(65279));
        for (u32 s = 0; s < ARRAY_COUNT(spans); s++)
            add_span(spans[s][0], spans[s][1], -1);
        for (u32 p = 0; p < PT_SEGMENT_PAGES; p++)
            CHECK(l0[p] == 0);
        for (u32 i = 0; i < PT_VIEW_REF_L1_COUNT; i++)
            CHECK(l1[i] == 0);
        for (u32 i = 0; i < PT_VIEW_REF_L2_COUNT; i++)
            CHECK(l2[i] == 0);
    }
    free(l0);
    free(l1);
    free(l2);
}

static void test_pt_pin_batch() {
    // pt_canonical_span validity, alignment, bounds, and equivalence with pt_same_page_span.
    u64 pbase = 0, pbytes = 0;
    CHECK(!pt_canonical_span(0, 64, &pbase, &pbytes));
    CHECK(!pt_canonical_span(PT_PAGE_SIZE, 0, &pbase, &pbytes));
    CHECK(!pt_canonical_span((u64)PT_MAX_SEGMENTS << PT_SEGMENT_SHIFT, 64, &pbase, &pbytes));
    CHECK(!pt_canonical_span(PT_PAGE_SIZE, PT_SEGMENT_SIZE, &pbase, &pbytes));
    CHECK(!pt_canonical_span(~0ull - 16, 64, &pbase, &pbytes));

    const u64 seg2 = 2ull << PT_SEGMENT_SHIFT;
    CHECK(pt_canonical_span(seg2 + 0x1234, 256, &pbase, &pbytes));
    CHECK(pbase == seg2 && pbytes == PT_PAGE_SIZE);
    u64 pbase2 = 0, pbytes2 = 0;
    CHECK(pt_canonical_span(seg2 + PT_PAGE_SIZE - 16, 32, &pbase2, &pbytes2));
    CHECK(pbase2 == seg2 && pbytes2 == 2 * PT_PAGE_SIZE);
    CHECK(pt_same_page_span(seg2 + 0x1234, 256, pbase, pbytes));
    CHECK(pt_same_page_span(seg2 + PT_PAGE_SIZE - 16, 32, pbase2, pbytes2));
    CHECK(!pt_same_page_span(seg2 + 0x1234, 256, pbase2, pbytes2));

    // Credit transfer: deferred release cancelled by subsequent acquire performs zero unpins.
    PtPinBatch batch = {};
    u32 unpin_calls = 0;
    u64 unpin_total = 0;
    auto count_unpin = [&](u64, u64, u32 n) {
        unpin_calls++;
        unpin_total += n;
    };
    const u64 page0 = seg2 + 10 * PT_PAGE_SIZE;
    pt_pin_batch_release(&batch, page0, PT_PAGE_SIZE, count_unpin);
    u32 idx = pt_pin_batch_find(&batch, page0, PT_PAGE_SIZE);
    CHECK(idx < PT_PIN_BATCH_SLOTS && batch.entries[idx].credits == 1);
    CHECK(pt_pin_batch_take_credit(&batch, idx));
    CHECK(batch.entries[idx].credits == 0);
    pt_pin_batch_flush(&batch, count_unpin);
    CHECK(unpin_calls == 0 && unpin_total == 0);

    // Repeat single-page acquire bulk credits + exact leftover flush; multi-page spans never bulk-acquire.
    const u64 multi = seg2 + 64 * PT_PAGE_SIZE;
    pt_pin_batch_note_acquired(&batch, multi, 3 * PT_PAGE_SIZE, 0, count_unpin);
    CHECK(pt_pin_batch_find(&batch, multi, 3 * PT_PAGE_SIZE) == PT_PIN_BATCH_SLOTS);
    pt_pin_batch_note_acquired(&batch, page0, PT_PAGE_SIZE, 0, count_unpin);
    idx = pt_pin_batch_find(&batch, page0, PT_PAGE_SIZE);
    CHECK(idx < PT_PIN_BATCH_SLOTS && batch.entries[idx].credits == 0);
    pt_pin_batch_note_acquired(&batch, page0, PT_PAGE_SIZE, PT_PIN_BULK_ACQUIRE - 1u, count_unpin);
    CHECK(batch.entries[idx].credits == PT_PIN_BULK_ACQUIRE - 1u);
    CHECK(pt_pin_batch_take_credit(&batch, idx));
    CHECK(batch.entries[idx].credits == PT_PIN_BULK_ACQUIRE - 2u);
    pt_pin_batch_flush(&batch, count_unpin);
    CHECK(unpin_calls == 1 && unpin_total == PT_PIN_BULK_ACQUIRE - 2u);

    // Eviction when > PT_PIN_BATCH_SLOTS distinct spans are released flushes evicted credits cleanly.
    unpin_calls = 0;
    unpin_total = 0;
    for (u32 i = 0; i < PT_PIN_BATCH_SLOTS + 6; i++)
        pt_pin_batch_release(&batch, seg2 + (u64)i * PT_PAGE_SIZE, PT_PAGE_SIZE, count_unpin);
    CHECK(unpin_calls == 6 && unpin_total == 6);
    pt_pin_batch_flush(&batch, count_unpin);
    CHECK(unpin_calls == 6 + PT_PIN_BATCH_SLOTS && unpin_total == PT_PIN_BATCH_SLOTS + 6);

    // PT_PIN_CREDIT_MAX cap flushes without overflow.
    unpin_calls = 0;
    unpin_total = 0;
    for (u32 i = 0; i < PT_PIN_CREDIT_MAX + 5; i++)
        pt_pin_batch_release(&batch, page0, PT_PAGE_SIZE, count_unpin);
    CHECK(unpin_calls == 1 && unpin_total == PT_PIN_CREDIT_MAX + 1);
    pt_pin_batch_flush(&batch, count_unpin);
    CHECK(unpin_total == PT_PIN_CREDIT_MAX + 5);

    // Lazy pt_pin_batch_init on uninitialized memory + hash-table backward-shift eviction integrity.
    {
        PtPinBatch lazy;
        memset(&lazy, 0xA5, sizeof(lazy));
        pt_pin_batch_init(&lazy);
        CHECK(pt_pin_batch_find(&lazy, page0, PT_PAGE_SIZE) == PT_PIN_BATCH_SLOTS);
        unpin_calls = 0;
        unpin_total = 0;
        const u32 total_spans = PT_PIN_BATCH_SLOTS + 40u;
        for (u32 i = 0; i < total_spans; i++) {
            u64 b = seg2 + (u64)i * PT_PAGE_SIZE;
            pt_pin_batch_release(&lazy, b, PT_PAGE_SIZE, count_unpin);
            // Every currently retained span [max(0, i+1-64) .. i] must remain findable after eviction.
            u32 oldest = i + 1 > PT_PIN_BATCH_SLOTS ? (i + 1 - PT_PIN_BATCH_SLOTS) : 0;
            CHECK(pt_pin_batch_find(&lazy, b, PT_PAGE_SIZE) < PT_PIN_BATCH_SLOTS);
            if (oldest > 0)
                CHECK(pt_pin_batch_find(&lazy, seg2 + (u64)(oldest - 1) * PT_PAGE_SIZE, PT_PAGE_SIZE) ==
                      PT_PIN_BATCH_SLOTS);
            CHECK(pt_pin_batch_find(&lazy, seg2 + (u64)oldest * PT_PAGE_SIZE, PT_PAGE_SIZE) <
                  PT_PIN_BATCH_SLOTS);
        }
        CHECK(unpin_total == 40u);
        pt_pin_batch_flush(&lazy, count_unpin);
        CHECK(unpin_total == total_spans);
        CHECK(pt_pin_batch_find(&lazy, seg2 + (u64)(total_spans - 1) * PT_PAGE_SIZE, PT_PAGE_SIZE) ==
              PT_PIN_BATCH_SLOTS);
        // Reuse after flush works cleanly.
        pt_pin_batch_release(&lazy, page0, PT_PAGE_SIZE, count_unpin);
        CHECK(pt_pin_batch_find(&lazy, page0, PT_PAGE_SIZE) == 0);
        pt_pin_batch_flush(&lazy, count_unpin);
        CHECK(unpin_total == total_spans + 1u);
    }

    // Randomized 2,000-op stress loop against a real hierarchical l0/l1/l2 refcount model.
    s32* l0 = (s32*)calloc(PT_SEGMENT_PAGES, sizeof(s32));
    s32* l1 = (s32*)calloc(PT_VIEW_REF_L1_COUNT, sizeof(s32));
    s32* l2 = (s32*)calloc(PT_VIEW_REF_L2_COUNT, sizeof(s32));
    CHECK(l0 && l1 && l2);
    if (l0 && l1 && l2) {
        auto add_span = [&](u64 base, u64 bytes, s32 delta) {
            u32 first = (u32)((base - seg2) >> PT_PAGE_SHIFT);
            u32 last = (u32)((base + bytes - 1 - seg2) >> PT_PAGE_SHIFT);
            pt_view_ref_walk(first, last, [&](u32 level, u32 i) {
                s32* slot = level == 2 ? &l2[i] : (level == 1 ? &l1[i] : &l0[i]);
                *slot += delta;
                CHECK(*slot >= 0);
            });
        };
        auto unpin_model = [&](u64 base, u64 bytes, u32 n) { add_span(base, bytes, -(s32)n); };

        struct LiveSlot {
            u64 base;
            u64 bytes;
        };
        LiveSlot slots[64] = {};
        const LiveSlot pool[] = {
            {seg2 + 0 * PT_PAGE_SIZE, PT_PAGE_SIZE},       {seg2 + 1 * PT_PAGE_SIZE, PT_PAGE_SIZE},
            {seg2 + 2 * PT_PAGE_SIZE, PT_PAGE_SIZE},       {seg2 + 3 * PT_PAGE_SIZE, PT_PAGE_SIZE},
            {seg2 + 4 * PT_PAGE_SIZE, PT_PAGE_SIZE},       {seg2 + 16 * PT_PAGE_SIZE, 16 * PT_PAGE_SIZE},
            {seg2 + 32 * PT_PAGE_SIZE, 3 * PT_PAGE_SIZE},  {seg2 + 256 * PT_PAGE_SIZE, 256 * PT_PAGE_SIZE},
            {seg2 + 512 * PT_PAGE_SIZE, PT_PAGE_SIZE},     {seg2 + 513 * PT_PAGE_SIZE, PT_PAGE_SIZE},
            {seg2 + 514 * PT_PAGE_SIZE, 2 * PT_PAGE_SIZE}, {seg2 + 600 * PT_PAGE_SIZE, PT_PAGE_SIZE},
            {seg2 + 601 * PT_PAGE_SIZE, PT_PAGE_SIZE},     {seg2 + 602 * PT_PAGE_SIZE, PT_PAGE_SIZE},
            {seg2 + 603 * PT_PAGE_SIZE, PT_PAGE_SIZE},     {seg2 + 604 * PT_PAGE_SIZE, PT_PAGE_SIZE},
            {seg2 + 605 * PT_PAGE_SIZE, PT_PAGE_SIZE},     {seg2 + 606 * PT_PAGE_SIZE, PT_PAGE_SIZE},
            {seg2 + 607 * PT_PAGE_SIZE, PT_PAGE_SIZE},     {seg2 + 608 * PT_PAGE_SIZE, PT_PAGE_SIZE},
        };
        u32 rng = 0x12345678u;
        auto next_u32 = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return rng;
        };
        for (u32 step = 0; step < 2000; step++) {
            u32 s = next_u32() % ARRAY_COUNT(slots);
            if ((next_u32() & 7u) == 0) {
                // Clear slot
                if (slots[s].bytes) {
                    pt_pin_batch_release(&batch, slots[s].base, slots[s].bytes, unpin_model);
                    slots[s] = {};
                }
            } else {
                const LiveSlot& target = pool[next_u32() % ARRAY_COUNT(pool)];
                if (slots[s].base != target.base || slots[s].bytes != target.bytes) {
                    u32 bidx = pt_pin_batch_find(&batch, target.base, target.bytes);
                    if (bidx < PT_PIN_BATCH_SLOTS && batch.entries[bidx].credits > 0) {
                        CHECK(pt_pin_batch_take_credit(&batch, bidx));
                    } else if (bidx < PT_PIN_BATCH_SLOTS && target.bytes == PT_PAGE_SIZE) {
                        add_span(target.base, target.bytes, (s32)PT_PIN_BULK_ACQUIRE);
                        pt_pin_batch_note_acquired(&batch, target.base, target.bytes,
                                                   PT_PIN_BULK_ACQUIRE - 1u, unpin_model);
                    } else {
                        add_span(target.base, target.bytes, 1);
                        pt_pin_batch_note_acquired(&batch, target.base, target.bytes, 0, unpin_model);
                    }
                    if (slots[s].bytes)
                        pt_pin_batch_release(&batch, slots[s].base, slots[s].bytes, unpin_model);
                    slots[s] = target;
                }
            }
            if ((step & 127u) == 127u)
                pt_pin_batch_flush(&batch, unpin_model);
        }
        for (u32 s = 0; s < ARRAY_COUNT(slots); s++) {
            if (slots[s].bytes)
                pt_pin_batch_release(&batch, slots[s].base, slots[s].bytes, unpin_model);
        }
        pt_pin_batch_flush(&batch, unpin_model);
        for (u32 p = 0; p < PT_SEGMENT_PAGES; p++)
            CHECK(l0[p] == 0);
        for (u32 i = 0; i < PT_VIEW_REF_L1_COUNT; i++)
            CHECK(l1[i] == 0);
        for (u32 i = 0; i < PT_VIEW_REF_L2_COUNT; i++)
            CHECK(l2[i] == 0);
    }
    free(l0);
    free(l1);
    free(l2);
}

static void test_pt_subpage_mask_4k() {
    const u64 page_va = 0x100000000ull;
    // req_size == 0 -> full 64 KiB page mask.
    CHECK(pt_subpage_mask_4k(page_va, page_va + 0x1234, 0) == 0xFFFFu);
    // Single 4 KiB sub-pages at start, middle, and end.
    CHECK(pt_subpage_mask_4k(page_va, page_va, 64) == 0x0001u);
    CHECK(pt_subpage_mask_4k(page_va, page_va + 0x3000, 256) == 0x0008u);
    CHECK(pt_subpage_mask_4k(page_va, page_va + 0xF000, 4096) == 0x8000u);
    // Straddling a 4 KiB boundary sets both adjacent bits.
    CHECK(pt_subpage_mask_4k(page_va, page_va + 0x0FF0, 32) == 0x0003u);
    // Multi-page span clipped to page.
    CHECK(pt_subpage_mask_4k(page_va, page_va - 0x4000, PT_PAGE_SIZE + 0x8000) == 0xFFFFu);
    CHECK(pt_subpage_mask_4k(page_va, page_va - 0x1000, 0x3001) == 0x0007u);
    // Disjoint ranges before and after page_va return 0.
    CHECK(pt_subpage_mask_4k(page_va, page_va - 0x2000, 0x2000) == 0u);
    CHECK(pt_subpage_mask_4k(page_va, page_va + PT_PAGE_SIZE, 64) == 0u);
}

static void test_flush_and_return_predicates() {
    // pt_returns_actionable: empty -> false; in-flight submission -> waits for completion; no submission ->
    // ready.
    CHECK(!pt_returns_actionable(0, 0, 0, true));
    CHECK(!pt_returns_actionable(0, 5, 10, true));
    CHECK(!pt_returns_actionable(3, 10, 9, true));
    CHECK(pt_returns_actionable(3, 10, 10, false));
    CHECK(pt_returns_actionable(3, 10, 11, false));
    CHECK(!pt_returns_actionable(3, 0, 0, false));
    CHECK(pt_returns_actionable(3, 0, 0, true));

    // pt_flush_needed: direct work or periodic report always flush; watch-only defers when flush_watches is
    // false.
    CHECK(!pt_flush_needed(true, false, false, false));
    CHECK(!pt_flush_needed(false, false, false, false));
    CHECK(pt_flush_needed(true, true, false, false));
    CHECK(!pt_flush_needed(false, true, false, false));
    CHECK(pt_flush_needed(false, false, true, false));
    CHECK(pt_flush_needed(false, true, true, false));
    CHECK(pt_flush_needed(false, false, false, true));
    CHECK(pt_flush_needed(true, false, false, true));
}

static void test_eager_gpu_va() {
    const u32 tile = 42;
    const u32 mapped = tile_entry(tile, true);
    const u32 other_tile = tile_entry(99, true);

    // Invalid inputs rejected.
    CHECK(pt_eager_gpu_va(PT_NO_TILE, nullptr, 0) == 0);
    CHECK(pt_eager_gpu_va(tile, nullptr, 0) == 0);

    // Single GPU alias mapped to tile succeeds (even if window_overlaps is already true on itself).
    PtAliasInfo single = {0x1c02c0000ull, true, false, true, mapped, 0};
    CHECK(pt_eager_gpu_va(tile, &single, 1) == 0x1c02c0000ull);

    // 3-alias pattern: unrouted GPU page pool + mapped GPU VA + CPU-only alias.
    PtAliasInfo triple[3] = {
        {0x648460000ull, true, false, false, 0, 0},
        {0x1c02c0000ull, true, false, false, mapped, 0},
        {0x2ab532c0000ull, false, true, true, PT_ENTRY_WINDOW, 0}, // CPU-only ignored
    };
    CHECK(pt_eager_gpu_va(tile, triple, 3) == 0x1c02c0000ull);

    // Same GPU VA mapped in both overlapping segments still counts as one unique GPU VA.
    PtAliasInfo dual_seg[2] = {
        {0x648460000ull, true, false, false, 0, 0},
        {0x1c02c0000ull, true, false, false, mapped, mapped},
    };
    CHECK(pt_eager_gpu_va(tile, dual_seg, 2) == 0x1c02c0000ull);

    // Two distinct mapped GPU aliases -> rejected.
    PtAliasInfo two_gpu[2] = {
        {0x648460000ull, true, false, false, mapped, 0},
        {0x1c02c0000ull, true, false, false, mapped, 0},
    };
    CHECK(pt_eager_gpu_va(tile, two_gpu, 2) == 0);

    // Another GPU alias has WINDOW / PREFER_WINDOW / STALE / EMPTY / other tile -> rejected.
    const u32 bad_entries[] = {PT_ENTRY_WINDOW, PT_ENTRY_PREFER_WINDOW, PT_ENTRY_STALE, PT_ENTRY_EMPTY,
                               other_tile};
    for (u32 i = 0; i < sizeof(bad_entries) / sizeof(bad_entries[0]); i++) {
        PtAliasInfo conflict0[2] = {
            {0x648460000ull, true, false, false, bad_entries[i], 0},
            {0x1c02c0000ull, true, false, false, mapped, 0},
        };
        CHECK(pt_eager_gpu_va(tile, conflict0, 2) == 0);
        PtAliasInfo conflict1[2] = {
            {0x648460000ull, true, false, false, 0, bad_entries[i]},
            {0x1c02c0000ull, true, false, false, mapped, 0},
        };
        CHECK(pt_eager_gpu_va(tile, conflict1, 2) == 0);
    }

    // Another unrouted GPU alias overlaps an open GPU window -> rejected.
    PtAliasInfo win_alias[2] = {
        {0x648460000ull, true, false, true, 0, 0},
        {0x1c02c0000ull, true, false, false, mapped, 0},
    };
    CHECK(pt_eager_gpu_va(tile, win_alias, 2) == 0);

    // Any GPU alias marked untracked -> rejected.
    PtAliasInfo untracked_mapped[2] = {
        {0x648460000ull, true, false, false, 0, 0},
        {0x1c02c0000ull, true, true, false, mapped, 0},
    };
    CHECK(pt_eager_gpu_va(tile, untracked_mapped, 2) == 0);
    PtAliasInfo untracked_other[2] = {
        {0x648460000ull, true, true, false, 0, 0},
        {0x1c02c0000ull, true, false, false, mapped, 0},
    };
    CHECK(pt_eager_gpu_va(tile, untracked_other, 2) == 0);

    // Tile not mapped at any GPU alias -> rejected.
    PtAliasInfo unmapped[2] = {
        {0x648460000ull, true, false, false, 0, 0},
        {0x2ab532c0000ull, false, false, false, 0, 0},
    };
    CHECK(pt_eager_gpu_va(tile, unmapped, 2) == 0);
}

static void test_pt_pin_cache_interior_pages() {
    PtPinSpan spans[2] = {
        {0x10000000ull, 16ull * PT_PAGE_SIZE}, // 1 MiB span
        {0x20000000ull, 4ull * PT_PAGE_SIZE},
    };
    u32 hash[PT_PIN_HASH_SLOTS] = {};
    pt_pin_cache_insert_span(hash, spans[0].base, spans[0].bytes, 1);
    pt_pin_cache_insert_span(hash, spans[1].base, spans[1].bytes, 2);
    // Every interior 64 KiB page of span 0 must hit in O(1) without falling back.
    for (u32 p = 0; p < 16; p++)
        CHECK(pt_pin_cache_contains(spans, 2, hash, spans[0].base + (u64)p * PT_PAGE_SIZE, 64));
    // Straddling across the end of span 0 must miss.
    CHECK(!pt_pin_cache_contains(spans, 2, hash, spans[0].base + 15ull * PT_PAGE_SIZE, PT_PAGE_SIZE * 2));
    // Page just outside span 0 must miss.
    CHECK(!pt_pin_cache_contains(spans, 2, hash, spans[0].base + 16ull * PT_PAGE_SIZE, 64));
    // Span 1 interior pages hit.
    for (u32 p = 0; p < 4; p++)
        CHECK(pt_pin_cache_contains(spans, 2, hash, spans[1].base + (u64)p * PT_PAGE_SIZE, 4096));
}

static void test_page_diff_avx2_parity() {
    u32* a = (u32*)calloc(PT_PAGE_SIZE / 4, 4);
    u32* b = (u32*)calloc(PT_PAGE_SIZE / 4, 4);
    CHECK(a && b);
    if (!a || !b) {
        free(a);
        free(b);
        return;
    }
    const u32 n = PT_PAGE_SIZE / 4;
    // Reference scalar run collector.
    auto check_case = [&](u16 mask) {
        PageRun got[PT_PAGE_MAX_RUNS], ref[PT_PAGE_MAX_RUNS];
        u32 ng = mask == 0xFFFFu ? page_diff(a, b, got) : page_diff_masked(a, b, mask, got);
        u32 nr = 0;
        bool overflow = false;
        for (u32 sub = 0; sub < 16; sub++) {
            if (!(mask & (1u << sub)))
                continue;
            u32 start = sub * (n / 16), end = start + (n / 16);
            u32 i = start;
            while (i < end) {
                while (i < end && a[i] == b[i])
                    i++;
                if (i >= end)
                    break;
                u32 rs = i;
                while (i < end && a[i] != b[i])
                    i++;
                if (nr && ref[nr - 1].first + ref[nr - 1].count == rs) {
                    ref[nr - 1].count += i - rs;
                } else if (nr < PT_PAGE_MAX_RUNS) {
                    ref[nr++] = {rs, i - rs};
                } else {
                    overflow = true;
                    break;
                }
            }
            if (overflow)
                break;
        }
        if (overflow) {
            CHECK(ng == 1 && got[0].first == 0 && got[0].count == n);
        } else {
            CHECK(ng == nr);
            for (u32 k = 0; k < ng && k < nr; k++)
                CHECK(got[k].first == ref[k].first && got[k].count == ref[k].count);
        }
    };
    // 1. Clean page.
    check_case(0xFFFFu);
    check_case(0x0F0Fu);
    // 2. Single dirty dword at sub-page edges and middle (including 32-byte AVX2 lane edges).
    static const u32 k_edges[] = {0u, 7u, 8u, 15u, 16u, 1023u, 1024u, 8191u, 16383u};
    for (u32 k = 0; k < ARRAY_COUNT(k_edges); k++) {
        u32 idx = k_edges[k];
        b[idx] = 0x12345678u;
        check_case(0xFFFFu);
        check_case((u16)(1u << (idx / (n / 16))));
        check_case(0x5555u);
        b[idx] = 0;
    }
    // 3. Alternating 50% dirty (exercises overflow path & exact run merging).
    for (u32 i = 0; i < n; i += 2)
        b[i] = i + 1;
    check_case(0xFFFFu);
    check_case(0x0003u);
    // 4. All dirty.
    for (u32 i = 0; i < n; i++)
        b[i] = 0xDEADBEEFu ^ i;
    check_case(0xFFFFu);
    check_case(0xA5A5u);
    // 5. Exhaustive 8-bit mask parity (all 256 patterns, repeated across 8-dword boundaries and shifted).
    memset(b, 0, n * sizeof(u32));
    for (u32 m0 = 0; m0 < 256; m0++) {
        for (u32 k = 0; k < 8; k++)
            b[k] = (m0 & (1u << k)) ? (0x1000u + k) : 0u;
        for (u32 k = 0; k < 8; k++)
            b[8 + k] = ((m0 ^ 0xFFu) & (1u << k)) ? (0x2000u + k) : 0u;
        for (u32 k = 0; k < 8; k++)
            b[16 + k] = (k >= 5) ? (0x3000u + k) : 0u;
        for (u32 k = 0; k < 8; k++)
            b[24 + k] = 0x4000u + k;
        for (u32 k = 0; k < 8; k++)
            b[32 + k] = (m0 & (1u << k)) ? (0x5000u + k) : 0u;
        check_case(0x0001u);
    }
    free(a);
    free(b);
}

void test_page_entries() {
    test_copyback_source();
    test_handoff_gate();
    test_page_diff();
    test_page_diff_avx2_parity();
    test_entry_encoding();
    test_route_pin_and_clear_to_zero();
    test_view_ref_walk_and_same_span();
    test_pt_pin_cache_and_segment_bounds();
    test_pt_pin_cache_interior_pages();
    test_pt_pin_batch();
    test_pt_subpage_mask_4k();
    test_mask_runs();
    test_flush_and_return_predicates();
    test_eager_gpu_va();
    test_counts_across_segments_and_aliases();
    test_moves_and_replacements();
    test_visit_geometry();
    test_model();
}
