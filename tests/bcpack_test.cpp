// BCPack decoder robustness: streams are title data, so malformed ones must fail cleanly, never read
// past the stream or write past the blocks. (Exactness is checked against the reference codec
// outside this repository: its output can't be shipped here.)

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "hle/dstorage/bcpack.h"
#include "test.h"

extern bool bcpack_decode_scalar(u32 bc_format, const void* src, u64 src_size, void* dst, u64 dst_size);
extern bool bcpack_has_avx2_bmi2();

// `size` bytes ending right at a no-access page, so any overrun faults.
struct Guarded {
    u8* base;
    u64 reserved;
    u8* data;
};

static Guarded guarded_alloc(u64 size) {
    Guarded g = {};
    u64 pages = (size + 4095) / 4096;
    g.reserved = (pages + 1) * 4096;
    g.base = (u8*)VirtualAlloc(nullptr, g.reserved, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!g.base)
        return g;
    DWORD old;
    VirtualProtect(g.base + pages * 4096, 4096, PAGE_NOACCESS, &old);
    g.data = g.base + pages * 4096 - size;
    return g;
}

static void guarded_free(Guarded* g) {
    if (g->base)
        VirtualFree(g->base, 0, MEM_RELEASE);
}

static u64 g_rng = 0x9E3779B97F4A7C15ull;

static u64 next_random() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}

static u64 fnv1a_64(const u8* data, u64 size) {
    u64 h = 14695981039346656037ull;
    for (u64 i = 0; i < size; i++) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Deterministic valid-stream generator: for BC1-BC5 every record byte is valid, so varied short/long
// fragments exercise headers, reset_state, r=0..3, capped >8-byte rounds, and syms_left==0 tails.
// For BC6H/BC7 (16 lanes, lane 15 holds mode/config), setting all bytes in the header window to
// r=3/long_len=1/dist=15 keeps lane 15 producing 0..1 (valid BC6H modes 1..2 and valid BC7 configs
// 0/1/32/33) across the entire stream while still exercising all 16 lanes in PHASE_DATA.
static void fill_valid_stream(u32 format, u8* buf, u64 size, u64 seed) {
    u64 s = seed;
    auto next_u8 = [&]() -> u8 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (u8)((s >> 24) | 1u); // non-zero avoids state == (1<<24) stall
    };
    if (format <= 5) {
        for (u64 i = 0; i < size; i++)
            buf[i] = next_u8();
        // Seed initial header bytes across varied distributions, reset_state, short/long lengths, and r.
        for (u64 i = 0; i < 64 && i < size; i++) {
            u8 dist = (u8)((i * 5 + format) & 15u);
            u8 reset = (u8)((i & 1u) << 4);
            u8 long_len = (u8)(((i >> 1) & 1u) << 5);
            u8 shrink = (u8)((i & 3u) << 6);
            if ((i & 7u) < 4)
                buf[i] = (u8)(dist | reset | long_len | shrink);
        }
    } else {
        // Long-fragment header (0xEF: r=3, long_len=1, reset=0, dist=15 -> 61680 B payload when len=0xEFEF)
        // across all initial multiplexed header/length rounds, followed by mixed payload bytes.
        for (u64 i = 0; i < size; i++)
            buf[i] = next_u8();
        for (u64 i = 0; i < 128 && i < size; i++)
            buf[i] = 0xEFu;
    }
}

static void test_bcpack_valid_golden() {
    static const u64 k_golden[7] = {
        0xd72cb65d906f2be3ull, // BC1
        0xefc823016d2eaca9ull, // BC2
        0xab3f5cdb669cec85ull, // BC3
        0x354ec0be7edf9173ull, // BC4
        0x9fee05f68fb10c18ull, // BC5
        0x880f1fd66bd09f7dull, // BC6H
        0x8d66375bc4f7322bull, // BC7
    };
    static const u64 k_hash_blocks = 1024;
    for (u32 format = 1; format <= 7; format++) {
        u64 block_size = (format == 1 || format == 4) ? 8 : 16;
        u64 dst_size = k_hash_blocks * block_size;
        u64 src_size = k_hash_blocks * 48;
        u8* src = (u8*)malloc(src_size);
        u8* dst = (u8*)malloc(dst_size);
        CHECK(src && dst);
        if (!src || !dst) {
            free(src);
            free(dst);
            return;
        }
        fill_valid_stream(format, src, src_size, 0x123456789ABCDEF0ull + format * 0x9E3779B97F4A7C15ull);
        memset(dst, 0xCC, dst_size);
        bool ok = bcpack_decode(format, src, src_size, dst, dst_size);
        CHECK(ok);
        u64 h = fnv1a_64(dst, dst_size);
        CHECK(h == k_golden[format - 1]);
        // Cross-verify AVX2/BMI2 fast path matches portable scalar fallback byte-for-byte.
        u8* dst_ref = (u8*)malloc(dst_size);
        CHECK(dst_ref != nullptr);
        if (dst_ref) {
            memset(dst_ref, 0x33, dst_size);
            bool ok_ref = bcpack_decode_scalar(format, src, src_size, dst_ref, dst_size);
            CHECK(ok_ref == ok);
            if (ok && ok_ref)
                CHECK(memcmp(dst, dst_ref, dst_size) == 0);
            free(dst_ref);
        }
        free(src);
        free(dst);
    }
    // Boundary block counts (1, 63, 64, 65) cross-check across all formats.
    for (u32 format = 1; format <= 7; format++) {
        u64 block_size = (format == 1 || format == 4) ? 8 : 16;
        const u64 block_counts[4] = {1ull, 63ull, 64ull, 65ull};
        for (u32 bi = 0; bi < 4; bi++) {
            u64 blocks = block_counts[bi];
            u64 dst_size = blocks * block_size;
            u64 src_size = (blocks + 4) * 64;
            u8* src = (u8*)malloc(src_size);
            u8* d_fast = (u8*)malloc(dst_size);
            u8* d_ref = (u8*)malloc(dst_size);
            CHECK(src && d_fast && d_ref);
            if (src && d_fast && d_ref) {
                fill_valid_stream(format, src, src_size, 0xDEADBEEF00000000ull + format * 131 + blocks);
                memset(d_fast, 0xAA, dst_size);
                memset(d_ref, 0x55, dst_size);
                bool r1 = bcpack_decode(format, src, src_size, d_fast, dst_size);
                bool r2 = bcpack_decode_scalar(format, src, src_size, d_ref, dst_size);
                CHECK(r1 == r2);
                if (r1 && r2)
                    CHECK(memcmp(d_fast, d_ref, dst_size) == 0);
            }
            free(src);
            free(d_fast);
            free(d_ref);
        }
    }
}

void test_bcpack() {
    test_bcpack_valid_golden();
    u8 block[16] = {};
    // arguments
    CHECK(!bcpack_decode(0, block, sizeof(block), block, 16));
    CHECK(!bcpack_decode(8, block, sizeof(block), block, 16));
    CHECK(!bcpack_decode(2, block, sizeof(block), block, 8)); // BC2 blocks are 16 bytes
    CHECK(!bcpack_decode(1, nullptr, 16, block, 8));
    CHECK(bcpack_decode(1, nullptr, 0, nullptr, 0)); // no blocks: nothing to do

    // Truncated streams: BC1 needs a header and a length byte from each of its 12 lanes
    // (24 stream bytes minimum) before the single block can complete, so every shorter
    // prefix is rejected instead of being read past.
    {
        u8 zeros[24] = {};
        u8 dst[8];
        for (u64 cut = 0; cut < sizeof(zeros); cut++)
            CHECK(!bcpack_decode(1, zeros, cut, dst, sizeof(dst)));
    }

    // Idle stall: every lane shifts 01 00 00 00 into its initially-zero state, reaching
    // exactly 1<<24 with payload left, after which no lane can progress though stream bytes
    // remain (assignment runs lanes 0-7 first under the 8-bytes-per-round cap, then 8-11).
    // The decoder must reject instead of spinning.
    {
        u8 stream[256] = {};
        u8* p = stream;
        auto run = [&](u8 v, int n) {
            memset(p, v, (size_t)n);
            p += n;
        };
        const u8 pay[5] = {0x01, 0x00, 0x00, 0x00, 0x55};
        run(0x00, 8); // headers (dist 0, short length, r=0)
        run(0x04, 8); // lengths: payload of 5
        for (int k = 0; k < 5; k++)
            run(pay[k], 8);
        run(0x00, 4);
        run(0x04, 4);
        for (int k = 0; k < 5; k++)
            run(pay[k], 4);
        u8 dst[8];
        CHECK(!bcpack_decode(1, stream, sizeof(stream), dst, sizeof(dst)));
    }

    // Random and truncated streams for every format and many sizes: any outcome but a fault.
    for (u32 format = 1; format <= 7; format++) {
        u32 block_size = format == 1 || format == 4 ? 8 : 16;
        for (u32 trial = 0; trial < 300; trial++) {
            u64 blocks = 1 + next_random() % 300;
            u64 src_size = next_random() % 4096;
            Guarded src = guarded_alloc(src_size ? src_size : 1);
            Guarded dst = guarded_alloc(blocks * block_size);
            CHECK(src.data && dst.data);
            if (!src.data || !dst.data)
                return;
            for (u64 i = 0; i < src_size; i++)
                src.data[i] = (u8)next_random();
            // some streams start like plausible fragments: small headers and lengths
            if (trial % 3 == 0 && src_size >= 2)
                for (u64 i = 0; i < src_size; i += 64)
                    src.data[i] &= 0x1F;
            bool ok_fast = bcpack_decode(format, src.data, src_size, dst.data, blocks * block_size);
            if (trial < 60) {
                u8* ref = (u8*)malloc(blocks * block_size);
                CHECK(ref != nullptr);
                if (ref) {
                    bool ok_ref = bcpack_decode_scalar(format, src.data, src_size, ref, blocks * block_size);
                    CHECK(ok_fast == ok_ref);
                    if (ok_fast && ok_ref)
                        CHECK(memcmp(dst.data, ref, blocks * block_size) == 0);
                    free(ref);
                }
            }
            guarded_free(&src);
            guarded_free(&dst);
        }
    }
}
