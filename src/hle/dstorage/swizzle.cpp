#include "hle/dstorage/swizzle.h"

#include <immintrin.h>
#include <string.h>

// What each stream contributes to a group, in KiB, by mode - 1.
static const u8 k_chunks[][5] = {
    {4, 4, 8},        // BC1: endpoint 0, endpoint 1, indices
    {4, 4, 24},       // BC4: endpoint 0, endpoint 1, indices
    {4, 12, 4, 4, 8}, // BC3: alpha endpoints, alpha indices, then as BC1
    {4, 12, 4, 12},   // BC5: red endpoints, red indices, green endpoints, green indices
};

static const u64 k_nt_threshold = 8ull << 20; // bypass CPU cache above L3-resident working set

static inline void copy_chunk_nt(u8* dst, const u8* src, u64 bytes) {
#if defined(__AVX2__)
    for (u64 i = 0; i < bytes; i += 64) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + i + 32));
        _mm256_stream_si256((__m256i*)(dst + i), v0);
        _mm256_stream_si256((__m256i*)(dst + i + 32), v1);
    }
#else
    memcpy(dst, src, bytes);
#endif
}

bool dstorage_swizzle(u32 mode, const void* src, void* dst, u64 size) {
    if (mode < 1 || mode > ARRAY_COUNT(k_chunks))
        return false;
    const u8(&chunks_kib)[5] = k_chunks[mode - 1];
    u64 group = 0;
    u32 n_streams = 0;
    u64 chunk_bytes[5] = {};
    for (u64 kib : chunks_kib) {
        if (!kib)
            continue;
        chunk_bytes[n_streams++] = kib << 10;
        group += kib << 10;
    }
    if (size % group)
        return false;
    if (!size)
        return true;

    const u64 num_groups = size / group;
    const u8* src_ptr[5] = {};
    u64 src_off = 0;
    for (u32 s = 0; s < n_streams; s++) {
        src_ptr[s] = (const u8*)src + src_off * num_groups;
        src_off += chunk_bytes[s];
    }

    // Group-outer, stream-inner: destination writes are 100% sequential (avoids strided 16/32 KiB
    // write thrashing across UMA memory pages). Use non-temporal streaming stores above L2/L3 size
    // when destination is 32-byte aligned to avoid write-allocate traffic and cache pollution.
    u8* out = (u8*)dst;
    const bool use_nt = size >= k_nt_threshold && (((uintptr_t)out & 31u) == 0);
    if (use_nt) {
        for (u64 g = 0; g < num_groups; g++) {
            for (u32 s = 0; s < n_streams; s++) {
                u64 bytes = chunk_bytes[s];
                copy_chunk_nt(out, src_ptr[s], bytes);
                src_ptr[s] += bytes;
                out += bytes;
            }
        }
        _mm_sfence();
    } else {
        for (u64 g = 0; g < num_groups; g++) {
            for (u32 s = 0; s < n_streams; s++) {
                u64 bytes = chunk_bytes[s];
                memcpy(out, src_ptr[s], bytes);
                src_ptr[s] += bytes;
                out += bytes;
            }
        }
    }
    return true;
}

bool dstorage_swizzle_to_pages(u32 mode, const void* src, const u64* pages, u16 page_offset, u64 size,
                               u8* (*page_ptr)(u64 page_id)) {
    if (mode < 1 || mode > ARRAY_COUNT(k_chunks) || !page_ptr)
        return false;
    const u8(&chunks_kib)[5] = k_chunks[mode - 1];
    u64 group = 0;
    u32 n_streams = 0;
    u64 chunk_bytes[5] = {};
    for (u64 kib : chunks_kib) {
        if (!kib)
            continue;
        chunk_bytes[n_streams++] = kib << 10;
        group += kib << 10;
    }
    if (size % group)
        return false;
    if (!size)
        return true;
    if (!src || !pages)
        return false;

    static constexpr u64 k_page_size = 0x10000ull;
    const u64 num_groups = size / group;
    const u8* src_ptr[5] = {};
    u64 src_off = 0;
    for (u32 s = 0; s < n_streams; s++) {
        src_ptr[s] = (const u8*)src + src_off * num_groups;
        src_off += chunk_bytes[s];
    }

    u64 at = page_offset;
    u64 cached_page_idx = ~0ull;
    u8* cached_frame = nullptr;
    for (u64 g = 0; g < num_groups; g++) {
        for (u32 s = 0; s < n_streams; s++) {
            const u8* from = src_ptr[s];
            u64 rem = chunk_bytes[s];
            src_ptr[s] += rem;
            while (rem) {
                u64 page_idx = at >> 16;
                u64 in_page = at & (k_page_size - 1);
                if (page_idx != cached_page_idx) {
                    cached_frame = page_ptr(pages[page_idx]);
                    if (!cached_frame)
                        return false;
                    cached_page_idx = page_idx;
                }
                u64 n = k_page_size - in_page;
                if (n > rem)
                    n = rem;
                memcpy(cached_frame + in_page, from, n);
                from += n;
                at += n;
                rem -= n;
            }
        }
    }
    return true;
}
