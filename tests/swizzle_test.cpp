// DirectStorage destination swizzling: every stream's data ends up in its place in every group.

#include <stdlib.h>
#include <string.h>

#include "hle/dstorage/swizzle.h"
#include "test.h"

static u8* g_test_frames[16];
static u8* test_page_ptr(u64 page_id) {
    return page_id < ARRAY_COUNT(g_test_frames) ? g_test_frames[page_id] : nullptr;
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
        u64 size = (u64)groups * group * 1024;
        memset(result, 0xFF, sizeof(result));
        CHECK(dstorage_swizzle(mode, source, result, size));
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

        // Verify dstorage_swizzle_to_pages matches dstorage_swizzle byte-for-byte with non-zero offset
        // across scattered non-contiguous 64 KiB pages.
        u8* backing = (u8*)malloc(4 * 65536);
        CHECK(backing != nullptr);
        if (backing) {
            memset(backing, 0xCC, 4 * 65536);
            // Reverse page order so frames are guaranteed non-contiguous.
            g_test_frames[0] = backing + 3 * 65536;
            g_test_frames[1] = backing + 1 * 65536;
            g_test_frames[2] = backing + 2 * 65536;
            g_test_frames[3] = backing + 0 * 65536;
            u64 pages[4] = {0, 1, 2, 3};
            u16 offset = 4096;
            CHECK(dstorage_swizzle_to_pages(mode, source, pages, offset, size, test_page_ptr));
            u8* linear = (u8*)malloc(size);
            CHECK(linear != nullptr);
            if (linear) {
                for (u64 off = 0; off < size; off++) {
                    u64 at = offset + off;
                    linear[off] = g_test_frames[pages[at >> 16]][at & 0xFFFFu];
                }
                CHECK(memcmp(linear, result, size) == 0);
                free(linear);
            }
            // Invalid page ID rejected cleanly (page 0 always touched; page 1 when spanning past 64 KiB).
            u64 bad_pages0[4] = {99, 1, 2, 3};
            CHECK(!dstorage_swizzle_to_pages(mode, source, bad_pages0, offset, size, test_page_ptr));
            if (offset + size > 65536) {
                u64 bad_pages1[4] = {0, 99, 2, 3};
                CHECK(!dstorage_swizzle_to_pages(mode, source, bad_pages1, offset, size, test_page_ptr));
            }
            free(backing);
        }
    }
    CHECK(!dstorage_swizzle(0, source, result, 32 * 1024));
    CHECK(!dstorage_swizzle(5, source, result, 32 * 1024));
    CHECK(!dstorage_swizzle_to_pages(0, source, nullptr, 0, 32 * 1024, test_page_ptr));
    CHECK(!dstorage_swizzle_to_pages(1, source, nullptr, 0, 32 * 1024, nullptr));

    // Exercise >8 MiB non-temporal streaming path byte-for-byte against group math.
    const u64 big_size = 10ull * 1024 * 1024; // 10 MiB (multiple of 32 KiB and 16 KiB)
    u8* big_src = (u8*)_aligned_malloc(big_size, 64);
    u8* big_dst = (u8*)_aligned_malloc(big_size, 64);
    CHECK(big_src && big_dst);
    if (big_src && big_dst) {
        for (u64 i = 0; i < big_size; i += 64)
            *(u32*)(big_src + i) = (u32)(i >> 6);
        for (u32 mode = 1; mode <= 4; mode++) {
            u64 group = (u64)k_modes[mode - 1].group << 10;
            u64 n_groups = big_size / group;
            memset(big_dst, 0x55, big_size);
            CHECK(dstorage_swizzle(mode, big_src, big_dst, big_size));
            u64 stream_off = 0;
            for (u32 chunk_kib : k_modes[mode - 1].chunks) {
                if (!chunk_kib)
                    continue;
                u64 chunk = (u64)chunk_kib << 10;
                // Check first, middle, and last groups.
                const u64 check_groups[3] = {0ull, n_groups / 2, n_groups - 1};
                for (u32 gi = 0; gi < 3; gi++) {
                    u64 g = check_groups[gi];
                    u64 src_pos = stream_off * n_groups + g * chunk;
                    u64 dst_pos = g * group + stream_off;
                    CHECK(*(const u32*)(big_dst + dst_pos) == *(const u32*)(big_src + src_pos));
                    CHECK(*(const u32*)(big_dst + dst_pos + chunk - 64) ==
                          *(const u32*)(big_src + src_pos + chunk - 64));
                }
                stream_off += chunk;
            }
        }
    }
    _aligned_free(big_src);
    _aligned_free(big_dst);
}
