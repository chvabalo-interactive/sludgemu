// XMA frame decoder (see xma_decoder.h).
//
// Based on FFmpeg libavcodec/wmaprodec.c and wma.c (run/level decoding), libavutil/float_dsp.c
// (windowed overlap-add) and libavcodec/sinewin_tablegen.h:
//   Copyright (c) 2007 Baptiste Coudurier, Benjamin Larsson, Ulion
//   Copyright (c) 2008 - 2011 Sascha Sommer, Benjamin Larsson
//   Copyright (c) 2000, 2001 Fabrice Bellard
//   Copyright (c) 2005 Balatoni Denes
//   Copyright (c) 2006 Loren Merritt
//
// This file is free software; you can redistribute it and/or modify it under the terms of the GNU
// Lesser General Public License as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser
// General Public License for more details.
//
// Changes from the original: reduced to what XMA uses (512-sample frames of at most four
// subframes, one or two channels, frames prefixed with their 15-bit length, dynamic range control
// data present), so multichannel decorrelation and the subwoofer cutoff are gone; packet parsing is
// done by the caller (xma.cpp); own bit reader, Huffman decoder and inverse MDCT; output is 16-bit
// interleaved samples.
//
// A frame holds 512 samples per channel, split into subframes (blocks) of 512, 256 or 128 samples,
// possibly differently per channel. Each block carries scale factors per frequency band, a
// quantization step and Huffman-coded coefficients (vectors of 4, 2 and 1 values, then run/level
// pairs); stereo blocks may be mid/side coded per band. Coefficients are scaled, run through an
// inverse MDCT and overlap-added with the previous block through a sine window.

#include <windows.h>
#include <immintrin.h>
#include <intrin.h>
#include <math.h>
#include <string.h>

#include "hle/audio/xma_decoder.h"
#include "hle/audio/xma_tables.h"

#define FRAME       XMA_FRAME_SAMPLES
#define MIN_BLOCK   128 // smallest subframe
#define BLOCK_SIZES 3   // 512, 256, 128
// Where a frame's output starts in XmaChannel::out. Frames overlap the next by a smallest block at
// most (the hardware's overlap-add buffer holds no more), so the hardware gives out everything up to
// there. Loop points count on it: they skip the one subframe that needs the frame before.
#define FRAME_OUTPUT    (FRAME / 2 - MIN_BLOCK / 2)
#define LENGTH_BITS     15
#define QUANT_STEP_BASE 90 // 90 * 16 bits per sample >> 4

static u32 log2_floor(u32 v) {
    unsigned long i;
    return _BitScanReverse(&i, v) ? (u32)i : 0;
}

// --- bit reader ----------------------------------------------------------------------------------

struct Bits {
    const u8* data;
    u32 size; // readable bytes, padding included
    u32 pos;  // in bits
    u32 end;  // end of the frame in bits
};

// The next 64 bits, MSB first. Positions past the padding (only reachable through corrupt data)
// read as zeros.
static inline u64 peek(const Bits& b) {
    u32 byte = b.pos >> 3;
    if (__builtin_expect(byte + 8 > b.size, 0))
        return 0;
    u64 v;
    memcpy(&v, b.data + byte, 8);
    return _byteswap_uint64(v) << (b.pos & 7);
}

static u32 get_bits(Bits& b, u32 n) { // n <= 32
    if (!n)
        return 0;
    u32 v = (u32)(peek(b) >> (64 - n));
    b.pos += n;
    return v;
}

static u32 get_bit(Bits& b) {
    return get_bits(b, 1);
}

static s32 get_sbits(Bits& b, u32 n) {
    return (s32)(get_bits(b, n) << (32 - n)) >> (32 - n);
}

// Escaped values: 8, 16, 24 or 31 bits.
static u32 get_large_value(Bits& b) {
    u32 n = 8;
    if (get_bit(b)) {
        n += 8;
        if (get_bit(b)) {
            n += 8;
            if (get_bit(b))
                n += 7;
        }
    }
    return get_bits(b, n);
}

// --- Huffman codes ---------------------------------------------------------------------------------
//
// The tables list codes by length in tree order, so codes are assigned sequentially: each one is
// the previous plus one unit of its own length, left-aligned in 32 bits. Decoding finds the last
// code not above the next 32 input bits: the first 9 bits narrow it to a range (usually one code),
// a binary search does the rest.

#define VLC_MAX   272
#define VLC_INDEX 10

struct VlcFast {
    s16 sym; // decoded symbol on direct hit (len > 0)
    s8 len;  // >0: code length (1..VLC_INDEX), 0: slow path (>VLC_INDEX), -1: invalid (>= end)
    u8 _pad;
};

struct Vlc {
    VlcFast fast[1 << VLC_INDEX]; // 10-bit direct-lookup table (4 KiB)
    u32 code[VLC_MAX];
    s32 symbol[VLC_MAX];
    u8 len[VLC_MAX];
    u16 first[1 << VLC_INDEX]; // candidate range per prefix (slow path)
    u16 last[1 << VLC_INDEX];
    u64 end; // first value past the last code
};

static void vlc_init(Vlc* v, u32 count, const u8* lens, u32 lens_stride, const u8* syms8, const u16* syms16,
                     u32 syms_stride, s32 offset) {
    u64 code = 0;
    for (u32 i = 0; i < count; i++) {
        v->code[i] = (u32)code;
        v->len[i] = lens[i * lens_stride];
        v->symbol[i] = (s32)(syms16 ? syms16[i * syms_stride] : syms8[i * syms_stride]) + offset;
        code += 1ull << (32 - v->len[i]);
    }
    v->end = code;
    u32 lo = 0, hi = 0;
    for (u32 p = 0; p < (1u << VLC_INDEX); p++) {
        u32 first = p << (32 - VLC_INDEX), last = first | ((1u << (32 - VLC_INDEX)) - 1);
        while (lo + 1 < count && v->code[lo + 1] <= first)
            lo++;
        if (hi < lo)
            hi = lo;
        while (hi + 1 < count && v->code[hi + 1] <= last)
            hi++;
        v->first[p] = (u16)lo;
        v->last[p] = (u16)hi;
        if ((u64)first >= v->end) {
            v->fast[p] = {-1, -1, 0};
        } else if (lo == hi && v->len[lo] <= VLC_INDEX && (u64)last < v->end) {
            v->fast[p] = {(s16)v->symbol[lo], (s8)v->len[lo], 0};
        } else {
            v->fast[p] = {0, 0, 0};
        }
    }
}

static s32 vlc_get_slow(Bits& b, const Vlc& v, u32 bits, u32 p, s8 fast_len) {
    if (fast_len < 0 || (u64)bits >= v.end)
        return -1;
    u32 lo = v.first[p], hi = v.last[p];
    while (lo < hi) {
        u32 mid = (lo + hi + 1) / 2;
        if (v.code[mid] <= bits)
            lo = mid;
        else
            hi = mid - 1;
    }
    b.pos += v.len[lo];
    return v.symbol[lo];
}

// Returns the symbol, or -1 for bits that are no code (consuming nothing).
static inline s32 vlc_get(Bits& b, const Vlc& v) {
    u32 bits = (u32)(peek(b) >> 32);
    u32 p = bits >> (32 - VLC_INDEX);
    VlcFast f = v.fast[p];
    if (__builtin_expect(f.len > 0, 1)) {
        b.pos += (u32)f.len;
        return f.sym;
    }
    return vlc_get_slow(b, v, bits, p, f.len);
}

static Vlc g_sf_vlc, g_sf_rl_vlc, g_coef_vlc[2], g_vec4_vlc, g_vec2_vlc, g_vec1_vlc;

static constexpr s32 kPow10Min = -256;
static constexpr s32 kPow10Max = 256;
static f32 g_pow10_20[kPow10Max - kPow10Min + 1];

// --- inverse MDCT ----------------------------------------------------------------------------------
//
// The half inverse MDCT of n coefficients (n output samples: the middle half of the full 2n, the
// rest follows by symmetry), through an n/4-point complex FFT between two rotations.

struct alignas(32) Imdct {
    u32 n;
    f32 scale;
    u16 rev[FRAME / 2];
    alignas(32) f32 tcos[FRAME / 2];
    alignas(32) f32 tsin[FRAME / 2];
    alignas(32) f32 pcos[FRAME / 2]; // tcos * scale (fused post-rotation + scale)
    alignas(32) f32 psin[FRAME / 2]; // tsin * scale
    alignas(32) f32 w8_re[8];        // stage size=8 twiddles duplicated {w0..w3, w0..w3}
    alignas(32) f32 w8_im[8];
    alignas(32) f32 stage_wre[FRAME / 2]; // contiguous twiddles for size >= 16 at offset (half - 8)
    alignas(32) f32 stage_wim[FRAME / 2];
};

static Imdct g_imdct[BLOCK_SIZES];       // by log2(n) - 7
static f32 g_window[BLOCK_SIZES][FRAME]; // sine windows of 128, 256 and 512 samples

static void imdct_init(Imdct* t, u32 n) {
    const f64 pi = 3.14159265358979323846;
    u32 m = n / 2, bits = log2_floor(m);
    t->n = n;
    t->scale = 2.0f / (f32)n; // FFmpeg's 1 / (n / 2) / 32768, times 32768 for 16-bit output
    for (u32 k = 0; k < m; k++) {
        u32 r = 0;
        for (u32 i = 0; i < bits; i++)
            r |= ((k >> i) & 1) << (bits - 1 - i);
        t->rev[k] = (u16)r;
        f64 alpha = 2.0 * pi * ((f64)k + 0.125) / (2.0 * n);
        t->tcos[k] = (f32)-cos(alpha);
        t->tsin[k] = (f32)-sin(alpha);
        t->pcos[k] = t->tcos[k] * t->scale;
        t->psin[k] = t->tsin[k] * t->scale;
    }
    for (u32 k = 0; k < 4; k++) {
        f64 ang = 2.0 * pi * (f64)k / 8.0;
        t->w8_re[k] = t->w8_re[k + 4] = (f32)cos(ang);
        t->w8_im[k] = t->w8_im[k + 4] = (f32)sin(ang);
    }
    for (u32 size = 16; size <= m; size *= 2) {
        u32 half = size / 2;
        u32 off = half - 8;
        for (u32 k = 0; k < half; k++) {
            f64 ang = 2.0 * pi * (f64)k / (f64)size;
            t->stage_wre[off + k] = (f32)cos(ang);
            t->stage_wim[off + k] = (f32)sin(ang);
        }
    }
}

// In-place radix-2 FFT (positive exponent) of m (64, 128, or 256) points in bit-reversed order.
static void fft(const Imdct& t, f32* re, f32* im, u32 m) {
    // Fused stages size=2 and size=4 (positive exponent +j), 8 floats per iteration.
    const __m256 sign_odd = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 sign_hi2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 neg_all = _mm256_set1_ps(-0.0f);
    for (u32 start = 0; start < m; start += 8) {
        __m256 vr = _mm256_load_ps(re + start);
        __m256 vi = _mm256_load_ps(im + start);
        vr = _mm256_add_ps(_mm256_moveldup_ps(vr), _mm256_xor_ps(_mm256_movehdup_ps(vr), sign_odd));
        vi = _mm256_add_ps(_mm256_moveldup_ps(vi), _mm256_xor_ps(_mm256_movehdup_ps(vi), sign_odd));

        __m256 r_lo = _mm256_permute_ps(vr, 0x44);
        __m256 r_hi = _mm256_permute_ps(vr, 0xEE);
        __m256 i_lo = _mm256_permute_ps(vi, 0x44);
        __m256 i_hi = _mm256_permute_ps(vi, 0xEE);
        __m256 br = _mm256_blend_ps(r_hi, _mm256_xor_ps(i_hi, neg_all), 0xAA);
        __m256 bi = _mm256_blend_ps(i_hi, r_hi, 0xAA);
        _mm256_store_ps(re + start, _mm256_add_ps(r_lo, _mm256_xor_ps(br, sign_hi2)));
        _mm256_store_ps(im + start, _mm256_add_ps(i_lo, _mm256_xor_ps(bi, sign_hi2)));
    }

    // Stage size=8: 2 butterflies (16 floats) per iteration using duplicated 4-element twiddles.
    const __m256 wr8 = _mm256_load_ps(t.w8_re);
    const __m256 wi8 = _mm256_load_ps(t.w8_im);
    for (u32 start = 0; start < m; start += 16) {
        __m256 r0 = _mm256_load_ps(re + start);
        __m256 r1 = _mm256_load_ps(re + start + 8);
        __m256 i0 = _mm256_load_ps(im + start);
        __m256 i1 = _mm256_load_ps(im + start + 8);
        __m256 ra = _mm256_permute2f128_ps(r0, r1, 0x20);
        __m256 rb = _mm256_permute2f128_ps(r0, r1, 0x31);
        __m256 ia = _mm256_permute2f128_ps(i0, i1, 0x20);
        __m256 ib = _mm256_permute2f128_ps(i0, i1, 0x31);
        __m256 br = _mm256_fmsub_ps(rb, wr8, _mm256_mul_ps(ib, wi8));
        __m256 bi = _mm256_fmadd_ps(rb, wi8, _mm256_mul_ps(ib, wr8));
        __m256 ora = _mm256_add_ps(ra, br);
        __m256 orb = _mm256_sub_ps(ra, br);
        __m256 oia = _mm256_add_ps(ia, bi);
        __m256 oib = _mm256_sub_ps(ia, bi);
        _mm256_store_ps(re + start, _mm256_permute2f128_ps(ora, orb, 0x20));
        _mm256_store_ps(re + start + 8, _mm256_permute2f128_ps(ora, orb, 0x31));
        _mm256_store_ps(im + start, _mm256_permute2f128_ps(oia, oib, 0x20));
        _mm256_store_ps(im + start + 8, _mm256_permute2f128_ps(oia, oib, 0x31));
    }

    // Stages size >= 16: half is a multiple of 8, contiguous aligned twiddles.
    for (u32 size = 16; size <= m; size *= 2) {
        u32 half = size / 2;
        const f32* swr = t.stage_wre + (half - 8);
        const f32* swi = t.stage_wim + (half - 8);
        for (u32 start = 0; start < m; start += size) {
            f32* ra_p = re + start;
            f32* ia_p = im + start;
            f32* rb_p = ra_p + half;
            f32* ib_p = ia_p + half;
            for (u32 k = 0; k < half; k += 8) {
                __m256 wr = _mm256_load_ps(swr + k);
                __m256 wi = _mm256_load_ps(swi + k);
                __m256 ra = _mm256_load_ps(ra_p + k);
                __m256 ia = _mm256_load_ps(ia_p + k);
                __m256 rb = _mm256_load_ps(rb_p + k);
                __m256 ib = _mm256_load_ps(ib_p + k);
                __m256 br = _mm256_fmsub_ps(rb, wr, _mm256_mul_ps(ib, wi));
                __m256 bi = _mm256_fmadd_ps(rb, wi, _mm256_mul_ps(ib, wr));
                _mm256_store_ps(ra_p + k, _mm256_add_ps(ra, br));
                _mm256_store_ps(ia_p + k, _mm256_add_ps(ia, bi));
                _mm256_store_ps(rb_p + k, _mm256_sub_ps(ra, br));
                _mm256_store_ps(ib_p + k, _mm256_sub_ps(ia, bi));
            }
        }
    }
}

static void imdct_half(const Imdct& t, f32* out, const f32* in) {
    u32 n = t.n, m = n / 2, m2 = n / 4;
    alignas(32) f32 re[FRAME / 2], im[FRAME / 2];

    // Pre-rotation + bit-reversal scatter, 8 elements per iteration.
    for (u32 k = 0; k < m; k += 8) {
        __m256 v0 = _mm256_loadu_ps(in + 2 * k);
        __m256 v1 = _mm256_loadu_ps(in + 2 * k + 8);
        __m256 b = _mm256_castsi256_ps(
            _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(v0, v1, 0x88)), 0xD8));

        u32 base = n - 16 - 2 * k;
        __m256 r0 = _mm256_loadu_ps(in + base);
        __m256 r1 = _mm256_loadu_ps(in + base + 8);
        __m256 a = _mm256_castsi256_ps(
            _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(r1, r0, 0x77)), 0x72));

        __m256 tc = _mm256_load_ps(t.tcos + k);
        __m256 ts = _mm256_load_ps(t.tsin + k);
        alignas(32) f32 pr[8], pi[8];
        _mm256_store_ps(pr, _mm256_fmsub_ps(a, tc, _mm256_mul_ps(b, ts)));
        _mm256_store_ps(pi, _mm256_fmadd_ps(a, ts, _mm256_mul_ps(b, tc)));
        for (u32 i = 0; i < 8; i++) {
            u32 j = t.rev[k + i];
            re[j] = pr[i];
            im[j] = pi[i];
        }
    }

    fft(t, re, im, m);

    // Fused post-rotation, output scaling (via pre-scaled pcos/psin), and direct interleave into out.
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for (u32 k = 0; k < m2; k += 8) {
        u32 idx_a = m2 - 8 - k;
        u32 idx_b = m2 + k;
        __m256 re_a = _mm256_load_ps(re + idx_a);
        __m256 im_a = _mm256_load_ps(im + idx_a);
        __m256 pc_a = _mm256_load_ps(t.pcos + idx_a);
        __m256 ps_a = _mm256_load_ps(t.psin + idx_a);

        __m256 re_b = _mm256_load_ps(re + idx_b);
        __m256 im_b = _mm256_load_ps(im + idx_b);
        __m256 pc_b = _mm256_load_ps(t.pcos + idx_b);
        __m256 ps_b = _mm256_load_ps(t.psin + idx_b);

        __m256 r_a = _mm256_fmsub_ps(im_a, ps_a, _mm256_mul_ps(re_a, pc_a));
        __m256 i1_a = _mm256_fmadd_ps(im_a, pc_a, _mm256_mul_ps(re_a, ps_a));
        __m256 r_b = _mm256_fmsub_ps(im_b, ps_b, _mm256_mul_ps(re_b, pc_b));
        __m256 i0_b = _mm256_fmadd_ps(im_b, pc_b, _mm256_mul_ps(re_b, ps_b));

        __m256 im_out_a = _mm256_permutevar8x32_ps(i0_b, rev8);
        __m256 im_out_b = _mm256_permutevar8x32_ps(i1_a, rev8);

        __m256 alo = _mm256_unpacklo_ps(r_a, im_out_a);
        __m256 ahi = _mm256_unpackhi_ps(r_a, im_out_a);
        _mm256_storeu_ps(out + 2 * idx_a, _mm256_permute2f128_ps(alo, ahi, 0x20));
        _mm256_storeu_ps(out + 2 * idx_a + 8, _mm256_permute2f128_ps(alo, ahi, 0x31));

        __m256 blo = _mm256_unpacklo_ps(r_b, im_out_b);
        __m256 bhi = _mm256_unpackhi_ps(r_b, im_out_b);
        _mm256_storeu_ps(out + 2 * idx_b, _mm256_permute2f128_ps(blo, bhi, 0x20));
        _mm256_storeu_ps(out + 2 * idx_b + 8, _mm256_permute2f128_ps(blo, bhi, 0x31));
    }
}

// --- band layout per sample rate -------------------------------------------------------------------

struct XmaRateTables {
    s32 num_sfb[BLOCK_SIZES];
    s16 sfb_offsets[BLOCK_SIZES][XMA_MAX_BANDS];            // band starts, multiples of 4
    s8 sf_offsets[BLOCK_SIZES][BLOCK_SIZES][XMA_MAX_BANDS]; // band of another block size covering a band
};

static XmaRateTables g_rates[4];

static void rate_init(XmaRateTables* r, s32 rate) {
    for (s32 e = kPow10Min; e <= kPow10Max; e++)
        g_pow10_20[e - kPow10Min] = (f32)pow(10.0, (f64)e / 20.0);

    for (u32 i = 0; i < BLOCK_SIZES; i++) {
        s32 len = FRAME >> i, band = 1;
        r->sfb_offsets[i][0] = 0;
        for (u32 x = 0; x < XMA_MAX_BANDS - 1 && r->sfb_offsets[i][band - 1] < len; x++) {
            s32 offset = ((len * 2 * critical_freq[x]) / rate + 2) & ~3;
            if (offset > r->sfb_offsets[i][band - 1])
                r->sfb_offsets[i][band++] = (s16)offset;
            if (offset >= len)
                break;
        }
        r->sfb_offsets[i][band - 1] = (s16)len;
        r->num_sfb[i] = band - 1;
    }
    for (s32 e = kPow10Min; e <= kPow10Max; e++)
        g_pow10_20[e - kPow10Min] = (f32)pow(10.0, (f64)e / 20.0);

    for (u32 i = 0; i < BLOCK_SIZES; i++) {
        for (s32 b = 0; b < r->num_sfb[i]; b++) {
            s32 offset = ((r->sfb_offsets[i][b] + r->sfb_offsets[i][b + 1] - 1) << i) >> 1;
            for (u32 x = 0; x < BLOCK_SIZES; x++) {
                s32 v = 0;
                while (v + 1 < XMA_MAX_BANDS - 1 && (r->sfb_offsets[x][v + 1] << x) < offset)
                    v++;
                r->sf_offsets[i][x][b] = (s8)v;
            }
        }
    }
}

static BOOL CALLBACK init_tables(PINIT_ONCE, void*, void**) {
    static const s32 rates[4] = {24000, 32000, 44100, 48000};
    for (u32 i = 0; i < 4; i++)
        rate_init(&g_rates[i], rates[i]);

    vlc_init(&g_sf_vlc, HUFF_SCALE_SIZE, &scale_table[0][1], 2, &scale_table[0][0], nullptr, 2, -60);
    vlc_init(&g_sf_rl_vlc, HUFF_SCALE_RL_SIZE, &scale_rl_table[0][1], 2, &scale_rl_table[0][0], nullptr, 2,
             0);
    vlc_init(&g_coef_vlc[0], HUFF_COEF0_SIZE, coef0_lens, 1, nullptr, coef0_syms, 1, 0);
    vlc_init(&g_coef_vlc[1], HUFF_COEF1_SIZE, &coef1_table[0][1], 2, &coef1_table[0][0], nullptr, 2, 0);
    vlc_init(&g_vec4_vlc, HUFF_VEC4_SIZE, vec4_lens, 1, nullptr, vec4_syms, 1, -1);
    vlc_init(&g_vec2_vlc, HUFF_VEC2_SIZE, &vec2_table[0][1], 2, &vec2_table[0][0], nullptr, 2, -1);
    vlc_init(&g_vec1_vlc, HUFF_VEC1_SIZE, &vec1_table[0][1], 2, &vec1_table[0][0], nullptr, 2, 0);

    for (s32 e = kPow10Min; e <= kPow10Max; e++)
        g_pow10_20[e - kPow10Min] = (f32)pow(10.0, (f64)e / 20.0);

    for (u32 i = 0; i < BLOCK_SIZES; i++) {
        u32 n = MIN_BLOCK << i;
        imdct_init(&g_imdct[i], n);
        for (u32 k = 0; k < n; k++)
            g_window[i][k] = sinf(((f32)k + 0.5f) * (3.14159265358979323846f / (2.0f * (f32)n)));
    }
    return TRUE;
}

static INIT_ONCE g_init_once = INIT_ONCE_STATIC_INIT;

void xma_decoder_init() {
    InitOnceExecuteOnce(&g_init_once, init_tables, nullptr, nullptr);
}

void xma_decoder_reset(XmaDecoder* d, u32 channels, u32 rate_index) {
    memset(d, 0, sizeof(*d));
    d->rate = &g_rates[rate_index & 3];
    d->channels = channels == 2 ? 2 : 1;
    for (u32 c = 0; c < 2; c++)
        d->channel[c].prev_block_len = FRAME;
}

// --- frame decoding --------------------------------------------------------------------------------

// State of the subframe being decoded.
struct Subframe {
    Bits b;
    s32 len;
    s32 channels; // channels that contain it
    s32 channel_index[2];
    s32 num_bands;
    const s16* sfb_offsets;
    s32 table_idx;
    s32 esc_len;
    bool transmit_num_vec_coeffs;
    bool parsed_all;
    // Channel group (stereo blocks only): mid/side per band.
    bool transform;
    s8 transform_band[XMA_MAX_BANDS];
};

static s32 subframe_length(XmaDecoder* d, Subframe& s, s32 offset) {
    (void)d;
    if (offset == FRAME - MIN_BLOCK)
        return MIN_BLOCK; // only one length fits
    if (s.b.pos >= s.b.end)
        return -1;
    s32 shift = 0;
    if (get_bit(s.b))
        shift = 1 + (s32)get_bits(s.b, 1);
    return FRAME >> shift;
}

// How the frame is split into subframes per channel: channels whose subframes so far end first
// get the next length, each (unless all channels share one layout) with a bit saying whether it
// takes part.
static bool decode_tile_header(XmaDecoder* d, Subframe& s) {
    u16 num_samples[2] = {0, 0};
    u8 contains[2];
    s32 channels_for_cur = (s32)d->channels;
    s32 min_len = 0;
    for (u32 c = 0; c < d->channels; c++)
        d->channel[c].num_subframes = 0;
    bool fixed_layout = get_bit(s.b) != 0;

    do {
        for (u32 c = 0; c < d->channels; c++) {
            if (num_samples[c] == min_len)
                contains[c] = (fixed_layout || channels_for_cur == 1 || min_len == FRAME - MIN_BLOCK)
                                  ? 1
                                  : (u8)get_bit(s.b);
            else
                contains[c] = 0;
        }
        s32 len = subframe_length(d, s, min_len);
        if (len <= 0)
            return false;
        min_len += len;
        for (u32 c = 0; c < d->channels; c++) {
            XmaChannel* ch = &d->channel[c];
            if (contains[c]) {
                if (ch->num_subframes >= XMA_MAX_SUBFRAMES)
                    return false;
                ch->subframe_len[ch->num_subframes++] = (u16)len;
                num_samples[c] = (u16)(num_samples[c] + len);
                if (num_samples[c] > FRAME)
                    return false;
            } else if (num_samples[c] <= min_len) {
                if (num_samples[c] < min_len) {
                    channels_for_cur = 0;
                    min_len = num_samples[c];
                }
                ++channels_for_cur;
            }
        }
    } while (min_len < FRAME);
    return true;
}

// Stereo coding of the subframe: none, or mid/side for all or some bands.
static bool decode_channel_transform(XmaDecoder* d, Subframe& s) {
    s.transform = false;
    if (d->channels < 2)
        return true;
    if (get_bit(s.b))
        return false; // a transform mode not seen in this format
    if (s.channels == 2) {
        for (s32 i = 0; i < 2; i++)
            d->channel[s.channel_index[i]].grouped = 1;
        if (get_bit(s.b)) {
            if (get_bit(s.b))
                return false; // unknown transform type
        } else {
            s.transform = true;
        }
    }
    if (s.transform) {
        if (!get_bit(s.b)) {
            for (s32 i = 0; i < s.num_bands; i++)
                s.transform_band[i] = (s8)get_bit(s.b);
        } else {
            memset(s.transform_band, 1, (size_t)s.num_bands);
        }
    }
    return true;
}

// Run/level coded coefficients from `offset` on; escapes carry explicit levels and runs.
static void decode_run_level(Subframe& s, const Vlc& vlc, const f32* level_table, const u16* run_table,
                             f32* coeffs, s32 offset) {
    const s32 mask = s.len - 1;
    for (; offset < s.len; offset++) {
        u64 w = peek(s.b);
        u32 bits = (u32)(w >> 32);
        u32 p = bits >> (32 - VLC_INDEX);
        VlcFast f = vlc.fast[p];
        s32 code;
        if (__builtin_expect(f.len > 0, 1)) {
            code = f.sym;
            if (code > 1) {
                offset += run_table[code];
                f32 level = level_table[code];
                u32 sign_bit;
                if (__builtin_expect((s.b.pos >> 3) + 10 <= s.b.size, 1)) {
                    sign_bit = (u32)((w << (u32)f.len) >> 63);
                    s.b.pos += (u32)f.len + 1u;
                } else {
                    s.b.pos += (u32)f.len;
                    sign_bit = get_bit(s.b);
                }
                coeffs[offset & mask] = sign_bit ? level : -level;
                continue;
            }
            s.b.pos += (u32)f.len;
        } else {
            code = vlc_get_slow(s.b, vlc, bits, p, f.len);
        }
        if (code > 1) {
            offset += run_table[code];
            f32 level = level_table[code];
            coeffs[offset & mask] = get_bit(s.b) ? level : -level;
        } else if (code == 1) {
            break; // end of block
        } else {
            u32 level = get_large_value(s.b);
            if (get_bit(s.b)) {
                if (get_bit(s.b)) {
                    if (get_bit(s.b))
                        return; // broken escape
                    offset += (s32)get_bits(s.b, (u32)s.esc_len) + 4;
                } else {
                    offset += (s32)get_bits(s.b, 2) + 1;
                }
            }
            coeffs[offset & mask] = get_bit(s.b) ? (f32)level : -(f32)level;
        }
    }
}

static void decode_coeffs(XmaDecoder* d, Subframe& s, s32 c) {
    XmaChannel* ch = &d->channel[c];
    u32 table = get_bit(s.b);
    const Vlc& vlc = g_coef_vlc[table];
    const u16* run = table ? coef1_run : coef0_run;
    const f32* level = table ? coef1_level : coef0_level;
    bool rl_mode = false;
    s32 cur = 0, zeros = 0;

    // Vectors of four values (or two pairs, or single escaped values) until enough zeros in a row
    // make run/level coding take over.
    while ((s.transmit_num_vec_coeffs || !rl_mode) && cur + 3 < ch->num_vec_coeffs) {
        u32 vals[4];
        s32 idx = vlc_get(s.b, g_vec4_vlc);
        if (idx < 0) {
            for (u32 i = 0; i < 4; i += 2) {
                idx = vlc_get(s.b, g_vec2_vlc);
                if (idx < 0) {
                    u32 v0 = (u32)vlc_get(s.b, g_vec1_vlc);
                    if (v0 == HUFF_VEC1_SIZE - 1)
                        v0 += get_large_value(s.b);
                    u32 v1 = (u32)vlc_get(s.b, g_vec1_vlc);
                    if (v1 == HUFF_VEC1_SIZE - 1)
                        v1 += get_large_value(s.b);
                    vals[i] = v0;
                    vals[i + 1] = v1;
                } else {
                    vals[i] = (u32)idx >> 4;
                    vals[i + 1] = (u32)idx & 0xF;
                }
            }
        } else {
            vals[0] = (u32)idx >> 12;
            vals[1] = ((u32)idx >> 8) & 0xF;
            vals[2] = ((u32)idx >> 4) & 0xF;
            vals[3] = (u32)idx & 0xF;
        }
        for (u32 i = 0; i < 4; i++) {
            if (vals[i]) {
                f32 v = (f32)vals[i];
                ch->coeffs[cur] = get_bit(s.b) ? v : -v;
                zeros = 0;
            } else {
                ch->coeffs[cur] = 0.0f;
                rl_mode |= ++zeros > (s.len >> 8);
            }
            ++cur;
        }
    }
    if (cur < s.len) {
        memset(ch->coeffs + cur, 0, sizeof(f32) * (size_t)(s.len - cur));
        decode_run_level(s, vlc, level, run, ch->coeffs, cur);
    }
}

// Scale factors: DPCM coded when new, else resampled from the last ones (other block sizes have
// other bands) and corrected with run/level coded differences.
static bool decode_scale_factors(XmaDecoder* d, Subframe& s) {
    for (s32 i = 0; i < s.channels; i++) {
        XmaChannel* ch = &d->channel[s.channel_index[i]];
        ch->scale_factors = ch->saved_scale_factors[!ch->scale_factor_idx];
        if (ch->reuse_sf) {
            const s8* map = d->rate->sf_offsets[s.table_idx][ch->table_idx];
            for (s32 b = 0; b < s.num_bands; b++)
                ch->scale_factors[b] = ch->saved_scale_factors[ch->scale_factor_idx][map[b]];
        }
        if (!ch->cur_subframe || get_bit(s.b)) {
            if (!ch->reuse_sf) {
                ch->scale_factor_step = (u8)(get_bits(s.b, 2) + 1);
                s32 val = 45 / ch->scale_factor_step;
                for (s32 b = 0; b < s.num_bands; b++) {
                    val += vlc_get(s.b, g_sf_vlc);
                    ch->scale_factors[b] = val;
                }
            } else {
                for (s32 b = 0; b < s.num_bands; b++) {
                    s32 idx = vlc_get(s.b, g_sf_rl_vlc), skip, val, sign;
                    if (!idx) {
                        u32 code = get_bits(s.b, 14);
                        val = (s32)(code >> 6);
                        sign = (s32)(code & 1) - 1;
                        skip = (s32)(code & 0x3f) >> 1;
                    } else if (idx == 1) {
                        break;
                    } else {
                        if (idx < 0)
                            return false;
                        skip = scale_rl_run[idx];
                        val = scale_rl_level[idx];
                        sign = (s32)get_bit(s.b) - 1;
                    }
                    b += skip;
                    if (b >= s.num_bands)
                        return false;
                    ch->scale_factors[b] += (val ^ sign) - sign;
                }
            }
            ch->scale_factor_idx = !ch->scale_factor_idx;
            ch->table_idx = (u8)s.table_idx;
            ch->reuse_sf = 1;
        }
        ch->max_scale_factor = ch->scale_factors[0];
        for (s32 b = 1; b < s.num_bands; b++)
            if (ch->scale_factors[b] > ch->max_scale_factor)
                ch->max_scale_factor = ch->scale_factors[b];
    }
    return true;
}

// Mid/side back to left/right in the bands that use it; other bands of a coded pair are scaled
// by 181/128 (about sqrt(2)). Band starts and len are always multiples of 4.
static void inverse_channel_transform(XmaDecoder* d, Subframe& s) {
    if (!s.transform)
        return;
    f32* a = d->channel[s.channel_index[0]].coeffs;
    f32* b = d->channel[s.channel_index[1]].coeffs;
    const __m256 scale8 = _mm256_set1_ps(181.0f / 128.0f);
    const __m128 scale4 = _mm_set1_ps(181.0f / 128.0f);
    for (s32 band = 0; band < s.num_bands; band++) {
        s32 start = s.sfb_offsets[band];
        s32 end = s.sfb_offsets[band + 1] < s.len ? s.sfb_offsets[band + 1] : s.len;
        s32 y = start;
        if (s.transform_band[band] == 1) {
            for (; y + 8 <= end; y += 8) {
                __m256 m = _mm256_loadu_ps(a + y);
                __m256 n = _mm256_loadu_ps(b + y);
                _mm256_storeu_ps(a + y, _mm256_sub_ps(m, n));
                _mm256_storeu_ps(b + y, _mm256_add_ps(m, n));
            }
            for (; y + 4 <= end; y += 4) {
                __m128 m = _mm_loadu_ps(a + y);
                __m128 n = _mm_loadu_ps(b + y);
                _mm_storeu_ps(a + y, _mm_sub_ps(m, n));
                _mm_storeu_ps(b + y, _mm_add_ps(m, n));
            }
        } else {
            for (; y + 8 <= end; y += 8) {
                _mm256_storeu_ps(a + y, _mm256_mul_ps(_mm256_loadu_ps(a + y), scale8));
                _mm256_storeu_ps(b + y, _mm256_mul_ps(_mm256_loadu_ps(b + y), scale8));
            }
            for (; y + 4 <= end; y += 4) {
                _mm_storeu_ps(a + y, _mm_mul_ps(_mm_loadu_ps(a + y), scale4));
                _mm_storeu_ps(b + y, _mm_mul_ps(_mm_loadu_ps(b + y), scale4));
            }
        }
    }
}

// Overlap-add with the previous block through a sine window as long as the shorter of the two.
static void window_blocks(XmaDecoder* d, Subframe& s) {
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for (s32 i = 0; i < s.channels; i++) {
        XmaChannel* ch = &d->channel[s.channel_index[i]];
        s32 winlen = ch->prev_block_len;
        f32* start = ch->coeffs - (winlen >> 1);
        if (s.len < winlen) {
            start += (winlen - s.len) >> 1;
            winlen = s.len;
        }
        const f32* win = g_window[log2_floor((u32)winlen) - 7];
        s32 half = winlen >> 1; // 64, 128, or 256 (multiple of 8)
        f32* dst = start + half;
        const f32* w = win + half;
        for (s32 k = -half; k < 0; k += 8) {
            s32 j_base = -k - 8;
            __m256 s0 = _mm256_loadu_ps(dst + k);
            __m256 wi = _mm256_loadu_ps(w + k);
            __m256 s1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(dst + j_base), rev8);
            __m256 wj = _mm256_permutevar8x32_ps(_mm256_loadu_ps(w + j_base), rev8);
            __m256 d_lo = _mm256_fmsub_ps(s0, wj, _mm256_mul_ps(s1, wi));
            __m256 d_hi = _mm256_fmadd_ps(s0, wi, _mm256_mul_ps(s1, wj));
            _mm256_storeu_ps(dst + k, d_lo);
            _mm256_storeu_ps(dst + j_base, _mm256_permutevar8x32_ps(d_hi, rev8));
        }
        ch->prev_block_len = (s16)s.len;
    }
}

static bool decode_subframe(XmaDecoder* d, Subframe& s) {
    s32 offset = FRAME, len = FRAME;
    s32 total = FRAME * (s32)d->channels;
    bool transmit_coeffs = false;

    // The next block is the one of the channel with the fewest decoded samples.
    for (u32 c = 0; c < d->channels; c++) {
        XmaChannel* ch = &d->channel[c];
        ch->grouped = 0;
        if (offset > ch->decoded_samples) {
            offset = ch->decoded_samples;
            len = ch->subframe_len[ch->cur_subframe];
        }
    }
    s.channels = 0;
    for (u32 c = 0; c < d->channels; c++) {
        XmaChannel* ch = &d->channel[c];
        total -= ch->decoded_samples;
        if (offset == ch->decoded_samples && len == ch->subframe_len[ch->cur_subframe]) {
            total -= len;
            ch->decoded_samples = (u16)(ch->decoded_samples + len);
            s.channel_index[s.channels++] = (s32)c;
        }
    }
    if (!total)
        s.parsed_all = true;

    s.table_idx = (s32)log2_floor((u32)(FRAME / len));
    s.num_bands = d->rate->num_sfb[s.table_idx];
    s.sfb_offsets = d->rate->sfb_offsets[s.table_idx];
    offset += FRAME / 2;
    for (s32 i = 0; i < s.channels; i++)
        d->channel[s.channel_index[i]].coeffs = &d->channel[s.channel_index[i]].out[offset];
    s.len = len;
    s.esc_len = (s32)log2_floor((u32)(len - 1)) + 1;

    // Extended header: fill bits to skip.
    if (get_bit(s.b)) {
        u32 fill = get_bits(s.b, 2);
        if (!fill)
            fill = get_bits(s.b, get_bits(s.b, 4)) + 1;
        if (s.b.pos + fill > s.b.end)
            return false;
        s.b.pos += fill;
    }
    if (get_bit(s.b))
        return false; // reserved

    if (!decode_channel_transform(d, s))
        return false;

    for (s32 i = 0; i < s.channels; i++) {
        XmaChannel* ch = &d->channel[s.channel_index[i]];
        ch->transmit_coefs = (u8)get_bit(s.b);
        transmit_coeffs |= ch->transmit_coefs != 0;
    }

    if (transmit_coeffs) {
        s.transmit_num_vec_coeffs = get_bit(s.b) != 0;
        if (s.transmit_num_vec_coeffs) {
            u32 bits = log2_floor((u32)((len + 3) / 4)) + 1;
            for (s32 i = 0; i < s.channels; i++) {
                u32 n = get_bits(s.b, bits) << 2;
                if ((s32)n > len)
                    return false;
                d->channel[s.channel_index[i]].num_vec_coeffs = (u16)n;
            }
        } else {
            for (s32 i = 0; i < s.channels; i++)
                d->channel[s.channel_index[i]].num_vec_coeffs = (u16)len;
        }

        s32 quant_step = QUANT_STEP_BASE;
        s32 step = get_sbits(s.b, 6);
        quant_step += step;
        if (step == -32 || step == 31) {
            s32 sign = (step == 31) - 1, quant = 0;
            while (s.b.pos + 5 < s.b.end && (step = (s32)get_bits(s.b, 5)) == 31)
                quant += 31;
            quant_step += ((quant + step) ^ sign) - sign;
        }
        if (s.channels == 1) {
            d->channel[s.channel_index[0]].quant_step = quant_step;
        } else {
            u32 modifier_len = get_bits(s.b, 3);
            for (s32 i = 0; i < s.channels; i++) {
                XmaChannel* ch = &d->channel[s.channel_index[i]];
                ch->quant_step = quant_step;
                if (get_bit(s.b))
                    ch->quant_step += modifier_len ? (s32)get_bits(s.b, modifier_len) + 1 : 1;
            }
        }
        if (!decode_scale_factors(d, s))
            return false;
    }

    for (s32 i = 0; i < s.channels; i++) {
        s32 c = s.channel_index[i];
        XmaChannel* ch = &d->channel[c];
        if (ch->transmit_coefs && s.b.pos < s.b.end)
            decode_coeffs(d, s, c);
        else
            memset(ch->coeffs, 0, sizeof(f32) * (size_t)len);
    }

    if (transmit_coeffs) {
        const Imdct& t = g_imdct[log2_floor((u32)len) - 7];
        inverse_channel_transform(d, s);
        for (s32 i = 0; i < s.channels; i++) {
            XmaChannel* ch = &d->channel[s.channel_index[i]];
            alignas(32) f32 tmp[FRAME];
            const f32* src_c = ch->coeffs;
            for (s32 b = 0; b < s.num_bands; b++) {
                s32 start = s.sfb_offsets[b];
                s32 end = s.sfb_offsets[b + 1] < len ? s.sfb_offsets[b + 1] : len;
                s32 exp =
                    ch->quant_step - (ch->max_scale_factor - ch->scale_factors[b]) * ch->scale_factor_step;
                f32 quant = ((u32)(exp - kPow10Min) <= (u32)(kPow10Max - kPow10Min))
                                ? g_pow10_20[exp - kPow10Min]
                                : (f32)pow(10.0, (f64)exp / 20.0);
                __m256 q8 = _mm256_set1_ps(quant);
                s32 k = start;
                for (; k + 8 <= end; k += 8)
                    _mm256_storeu_ps(tmp + k, _mm256_mul_ps(_mm256_loadu_ps(src_c + k), q8));
                if (k + 4 <= end)
                    _mm_storeu_ps(tmp + k, _mm_mul_ps(_mm_loadu_ps(src_c + k), _mm256_castps256_ps128(q8)));
            }
            imdct_half(t, ch->coeffs, tmp);
        }
    }

    window_blocks(d, s);

    for (s32 i = 0; i < s.channels; i++) {
        XmaChannel* ch = &d->channel[s.channel_index[i]];
        if (ch->cur_subframe >= ch->num_subframes)
            return false;
        ++ch->cur_subframe;
    }
    return true;
}

bool xma_decoder_frame(XmaDecoder* d, const u8* data, u32 start_bit, u32 bits, s16* out) {
    Subframe s;
    memset(&s, 0, sizeof(s));
    s.b.data = data;
    s.b.pos = start_bit;
    s.b.end = start_bit + bits;
    s.b.size = (s.b.end + 7) / 8 + XMA_FRAME_PADDING;

    bool ok = bits > LENGTH_BITS && (s.b.end + 7) / 8 <= XMA_FRAME_MAX_BYTES;
    if (ok) {
        get_bits(s.b, LENGTH_BITS); // the caller walked frames by it already
        ok = decode_tile_header(d, s);
    }
    if (ok) {
        // Stereo post-processing matrix (unused by the output stage), dynamic range control gain,
        // and the frame's trim counts (stream edges, handled by titles through skip counts).
        if (d->channels > 1 && get_bit(s.b) && get_bit(s.b))
            s.b.pos += 4 * d->channels * d->channels;
        get_bits(s.b, 8);
        if (get_bit(s.b)) {
            if (get_bit(s.b))
                get_bits(s.b, 10);
            if (get_bit(s.b))
                get_bits(s.b, 10);
        }
        for (u32 c = 0; c < d->channels; c++) {
            d->channel[c].decoded_samples = 0;
            d->channel[c].cur_subframe = 0;
            d->channel[c].reuse_sf = 0;
        }
        for (u32 guard = 0; ok && !s.parsed_all; guard++)
            ok = guard < 2 * XMA_MAX_SUBFRAMES && decode_subframe(d, s);
        ok = ok && s.b.pos <= s.b.end;
    }
    if (!ok) {
        memset(out, 0, sizeof(s16) * FRAME * d->channels);
        xma_decoder_reset(d, d->channels, (u32)(d->rate - g_rates));
        return false;
    }

    const __m256 v_min = _mm256_set1_ps(-32768.0f);
    const __m256 v_max = _mm256_set1_ps(32767.0f);
    if (d->channels == 2) {
        const f32* p0 = d->channel[0].out + FRAME_OUTPUT;
        const f32* p1 = d->channel[1].out + FRAME_OUTPUT;
        for (u32 i = 0; i < FRAME; i += 8) {
            __m256i l =
                _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(p0 + i), v_min), v_max));
            __m256i r =
                _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(p1 + i), v_min), v_max));
            __m256i lo = _mm256_unpacklo_epi32(l, r);
            __m256i hi = _mm256_unpackhi_epi32(l, r);
            _mm256_storeu_si256((__m256i*)(out + 2 * i), _mm256_packs_epi32(lo, hi));
        }
    } else {
        const f32* p0 = d->channel[0].out + FRAME_OUTPUT;
        for (u32 i = 0; i < FRAME; i += 16) {
            __m256i a =
                _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(p0 + i), v_min), v_max));
            __m256i b =
                _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(p0 + i + 8), v_min), v_max));
            __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8);
            _mm256_storeu_si256((__m256i*)(out + i), packed);
        }
    }
    for (u32 c = 0; c < d->channels; c++) {
        // The second half of the last block overlaps the next frame.
        memcpy(d->channel[c].out, d->channel[c].out + FRAME, sizeof(f32) * FRAME / 2);
    }
    return true;
}

void xma_decoder_imdct(u32 n, f32* out, const f32* in) {
    imdct_half(g_imdct[log2_floor(n) - 7], out, in);
}
