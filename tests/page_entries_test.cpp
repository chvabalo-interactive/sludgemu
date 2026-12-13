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

    free(before);
    free(now);
    free(runs);
}

void test_page_entries() {
    test_page_diff();
    test_entry_encoding();
    test_counts_across_segments_and_aliases();
    test_moves_and_replacements();
    test_visit_geometry();
    test_model();
}
