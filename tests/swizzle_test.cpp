// DirectStorage destination swizzling: every stream's data ends up in its place in every group.

#include <string.h>

#include "hle/dstorage/scatter_tokens.h"
#include "hle/dstorage/swizzle.h"
#include "test.h"

static void test_scatter_tokens() {
    // 1. Token pointer index range checks.
    u8 tokens[64] = {};
    u32 slot = 999;
    CHECK(!scatter_token_index(tokens - 1, tokens, 64, &slot));
    CHECK(scatter_token_index(&tokens[0], tokens, 64, &slot) && slot == 0);
    CHECK(scatter_token_index(&tokens[63], tokens, 64, &slot) && slot == 63);
    CHECK(!scatter_token_index(&tokens[64], tokens, 64, &slot));

    // 2. Lazy growth (0 -> 64 -> 128), arbitrary-order O(1) take, and free-list reuse.
    struct DummyScatter {
        u32 id;
        u64 fence_val;
    };
    ScatterTokenTable<DummyScatter, 256u> tbl = {};
    u32 slots[100] = {};
    for (u32 i = 0; i < 100; i++) {
        CHECK(tbl.alloc({i + 1, i + 10}, &slots[i]));
        CHECK(slots[i] == i);
    }
    CHECK(tbl.capacity == 128u && tbl.active_count == 100u);
    for (u32 i = 0; i < 100; i += 2) {
        DummyScatter out = {};
        CHECK(tbl.take(slots[i], &out) && out.id == i + 1 && out.fence_val == i + 10);
        CHECK(!tbl.take(slots[i], &out)); // double take rejected
    }
    CHECK(tbl.active_count == 50u && tbl.free_count == 50u);
    // Reallocate 50 slots: must reuse freed slots without growing allocated past 100.
    for (u32 i = 0; i < 50; i++) {
        u32 reused = 0;
        CHECK(tbl.alloc({1000 + i, 500}, &reused));
        CHECK(reused < 100u);
    }
    CHECK(tbl.allocated == 100u && tbl.active_count == 100u && tbl.free_count == 0u);

    // 3. Reap completed canceled requests while preserving active ones.
    u32 reaped = 0;
    tbl.reap([](const DummyScatter& s) { return s.fence_val < 200; }, [&](const DummyScatter&) { reaped++; });
    CHECK(reaped == 50u && tbl.active_count == 50u && tbl.free_count == 50u);
    for (u32 i = 0; i < tbl.active_count;) {
        u32 s = tbl.active_slots[i];
        DummyScatter out = {};
        CHECK(tbl.take(s, &out) && out.fence_val == 500);
    }
    CHECK(tbl.active_count == 0u);
    tbl.destroy();

    // 4. Full-table saturation and recovery.
    ScatterTokenTable<DummyScatter, 8u> small = {};
    u32 s8[8] = {};
    for (u32 i = 0; i < 8; i++)
        CHECK(small.alloc({i, 1}, &s8[i]));
    u32 extra = 0;
    CHECK(!small.alloc({99, 1}, &extra));
    DummyScatter out = {};
    CHECK(small.take(s8[3], &out) && out.id == 3);
    CHECK(small.alloc({99, 1}, &extra) && extra == s8[3]);
    small.destroy();

    // 5. DecoderScratch growth, hard-cap trim, and idle trim.
    DecoderScratch sc = {};
    CHECK(decoder_scratch_room(&sc, KiB(128)) != nullptr && sc.size == KiB(128));
    u8* p = sc.data;
    CHECK(decoder_scratch_room(&sc, KiB(64)) == p && sc.size == KiB(128));
    CHECK(decoder_scratch_room(&sc, MiB(6)) != nullptr && sc.size == MiB(6));
    decoder_scratch_trim(&sc, DECODER_SCRATCH_HARD_CAP);
    CHECK(sc.data == nullptr && sc.size == 0);
    CHECK(decoder_scratch_room(&sc, MiB(1)) != nullptr && sc.size == MiB(1));
    decoder_scratch_trim(&sc, DECODER_SCRATCH_HARD_CAP);
    CHECK(sc.data != nullptr && sc.size == MiB(1));
    decoder_scratch_trim(&sc, DECODER_SCRATCH_IDLE_KEEP);
    CHECK(sc.data == nullptr && sc.size == 0);
}

void test_dstorage_swizzle() {
    static const struct {
        u32 group; // in KiB, as the chunks
        u32 chunks[5];
    } k_modes[] = {{16, {4, 4, 8}}, {32, {4, 4, 24}}, {32, {4, 12, 4, 4, 8}}, {32, {4, 12, 4, 12}}};
    const u32 groups = 3, kib = 256; // words
    static u32 source[groups * 32 * kib], result[groups * 32 * kib];
    for (u32 i = 0; i < ARRAY_COUNT(source); i++)
        source[i] = i;

    for (u32 mode = 1; mode <= ARRAY_COUNT(k_modes); mode++) {
        u32 group = k_modes[mode - 1].group;
        memset(result, 0xFF, sizeof(result));
        CHECK(dstorage_swizzle(mode, source, result, groups * group * 1024));
        u32 stream = 0; // where the stream's chunk is in a group
        for (u32 chunk : k_modes[mode - 1].chunks) {
            for (u32 g = 0; g < groups && chunk; g++) {
                const u32* got = result + (g * group + stream) * kib;
                u32 want = (stream * groups + g * chunk) * kib;
                CHECK(got[0] == want);
                CHECK(got[chunk * kib - 1] == want + chunk * kib - 1);
            }
            stream += chunk;
        }
        CHECK(!dstorage_swizzle(mode, source, result, (groups * group - 4) * 1024));
    }
    CHECK(!dstorage_swizzle(0, source, result, 32 * 1024));
    CHECK(!dstorage_swizzle(5, source, result, 32 * 1024));
    test_scatter_tokens();
}
