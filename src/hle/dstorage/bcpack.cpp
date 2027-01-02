// BCPack decoder.  docs/BCPACK.md describes the stream; this file follows it in
// three layers:
//   1. a multiplexed rANS reader that turns the byte stream into per-block
//      "records" (one small symbol per field of a block),
//   2. per-format reconstruction: each record holds deltas against an earlier
//      block (or a predefined dictionary block), giving the block's endpoints
//      and indices in a working form,
//   3. packing the working form into the actual BCn block.
//
// Working forms for BC1-BC5 keep every field in its own bit lane of a 32- or
// 64-bit word, so adding a reference block is one SWAR add per word.

#include "hle/dstorage/bcpack.h"

#include <emmintrin.h>
#include <immintrin.h>
#include <intrin.h>
#include <string.h>

// Runtime CPU feature detection (cached once): AVX2 + BMI1 + BMI2 + OSXSAVE(XMM/YMM).
static bool detect_avx2_bmi2() {
    int info[4] = {};
    __cpuid(info, 0);
    if (info[0] < 7)
        return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx)
        return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ull) != 0x6ull)
        return false;
    __cpuidex(info, 7, 0);
    const bool bmi1 = (info[1] & (1 << 3)) != 0;
    const bool avx2 = (info[1] & (1 << 5)) != 0;
    const bool bmi2 = (info[1] & (1 << 8)) != 0;
    return bmi1 && avx2 && bmi2;
}

static bool g_has_avx2_bmi2 = detect_avx2_bmi2();

bool bcpack_has_avx2_bmi2() {
    return g_has_avx2_bmi2;
}

// --- table layouts (filled by bcpack_tables.inc) -----------------------------

// One rANS distribution, split into power-of-two buckets of equal-frequency
// symbols (see docs/BCPACK.md).
struct RansRow {
    u32 start[12]; // first slot per bucket; 0x10000 past the last bucket
    u32 freq[10];  // slots per symbol
    u64 recip[10]; // ceil(2^32 / freq): (n * recip) >> 32 == n / freq for n < 2^16
};

// BC1: color = c0 | c1 << 16 (RGB565 each), index = 2 bits per texel.
struct Bc1Work {
    u32 color;
    u32 index;
};

// BC2: alpha = 4 bits per texel, then the BC1-style color part.
struct Bc2Work {
    u64 alpha;
    u32 color;
    u32 index;
};

// BC3: endpoints = c0 | c1 << 16 | a0 << 32 | a1 << 40; 3-bit alpha and
// 2-bit color indices per texel.
struct Bc3Work {
    u64 endpoints;
    u64 alpha_index;
    u32 color_index;
};

// BC4: 3 bits per texel; endpoints = a0 | a1 << 8.
struct Bc4Work {
    u64 index;
    u16 endpoints;
};

// BC5: two BC4 channels; endpoints = r0 | r1 << 8 | g0 << 16 | g1 << 24.
struct Bc5Work {
    u64 index[2];
    u32 endpoints;
};

// BC6H endpoints, left-aligned in 16 bits (low bits below the mode's
// precision are zero): v[0..2] = e0 of R, G, B; v[3..5] = e1..e3 of R;
// v[6..8] = e1..e3 of G; v[9..11] = e1..e3 of B.  Single-region modes use
// only e0/e1 (e2/e3 are derived copies).
struct Bc6Endpoints {
    u8 mode;  // 1-14
    u8 shape; // partition
    u16 v[12];
};

// BC6H indices, signed and centered: texel index = value + 2^(bits-1).
struct Bc6Indices {
    u8 mode;
    s8 index[16];
};

// One run of a BC6H block layout: `len` bits of a field, from bit `src`, go to
// block bit `dst`; reversed runs flip the bit order.
struct Bc6Run {
    u8 field;
    u8 src;
    u8 dst;
    u8 len;
    u8 reversed;
};

// BC7 endpoints, left-aligned in 16 bits: v[subset][R0 R1 G0 G1 B0 B1 A0 A1].
struct Bc7Endpoints {
    u16 config;      // see k_bc7_config
    u8 precision[4]; // R, G, B, A bits (red carries the p-bit in its low bit)
    u16 v[3][8];
};

// BC7 indices, sign-extended raw index values; set 1 exists in modes 4/5.
struct Bc7Indices {
    u8 bits[2];
    s8 index[2][16];
};

#include "hle/dstorage/bcpack_tables.inc"

// --- small helpers ------------------------------------------------------------

enum {
    k_lane_max = 16,
    k_round_bytes = 8,      // a round hands out at most this many input bytes
    k_idle_round_limit = 4, // rounds without any progress before giving up
    k_batch_blocks = 64,    // blocks decoded into records before reconstruction
};

// Stored deltas are zigzag coded (0, -1, 1, -2, ...).  Callers mask the
// result to the width of the field.
static inline u32 unzigzag(u32 v) {
    return (v >> 1) ^ (0u - (v & 1));
}

// Spreads 8 bits to the even bit positions of 16.
static inline u32 spread_bits(u32 v) {
    v = (v | v << 4) & 0x0F0F;
    v = (v | v << 2) & 0x3333;
    v = (v | v << 1) & 0x5555;
    return v;
}

// Wide fields are split over two symbols of narrower lanes: the first symbol
// supplies the even bits, the second the odd bits.
static inline u32 merge_bits(u32 even, u32 odd) {
    return spread_bits(even) | spread_bits(odd) << 1;
}

static inline u32 merge_bits_bmi2(u32 even, u32 odd) {
    return _pdep_u32(even, 0x55555555u) | _pdep_u32(odd, 0xAAAAAAAAu);
}

// 8-bit bit reversal table for BC6H reversed field runs (replaces per-bit loop).
static const u8 k_bitrev8[256] = {
    0x00,0x80,0x40,0xC0,0x20,0xA0,0x60,0xE0,0x10,0x90,0x50,0xD0,0x30,0xB0,0x70,0xF0,
    0x08,0x88,0x48,0xC8,0x28,0xA8,0x68,0xE8,0x18,0x98,0x58,0xD8,0x38,0xB8,0x78,0xF8,
    0x04,0x84,0x44,0xC4,0x24,0xA4,0x64,0xE4,0x14,0x94,0x54,0xD4,0x34,0xB4,0x74,0xF4,
    0x0C,0x8C,0x4C,0xCC,0x2C,0xAC,0x6C,0xEC,0x1C,0x9C,0x5C,0xDC,0x3C,0xBC,0x7C,0xFC,
    0x02,0x82,0x42,0xC2,0x22,0xA2,0x62,0xE2,0x12,0x92,0x52,0xD2,0x32,0xB2,0x72,0xF2,
    0x0A,0x8A,0x4A,0xCA,0x2A,0xAA,0x6A,0xEA,0x1A,0x9A,0x5A,0xDA,0x3A,0xBA,0x7A,0xFA,
    0x06,0x86,0x46,0xC6,0x26,0xA6,0x66,0xE6,0x16,0x96,0x56,0xD6,0x36,0xB6,0x76,0xF6,
    0x0E,0x8E,0x4E,0xCE,0x2E,0xAE,0x6E,0xEE,0x1E,0x9E,0x5E,0xDE,0x3E,0xBE,0x7E,0xFE,
    0x01,0x81,0x41,0xC1,0x21,0xA1,0x61,0xE1,0x11,0x91,0x51,0xD1,0x31,0xB1,0x71,0xF1,
    0x09,0x89,0x49,0xC9,0x29,0xA9,0x69,0xE9,0x19,0x99,0x59,0xD9,0x39,0xB9,0x79,0xF9,
    0x05,0x85,0x45,0xC5,0x25,0xA5,0x65,0xE5,0x15,0x95,0x55,0xD5,0x35,0xB5,0x75,0xF5,
    0x0D,0x8D,0x4D,0xCD,0x2D,0xAD,0x6D,0xED,0x1D,0x9D,0x5D,0xDD,0x3D,0xBD,0x7D,0xFD,
    0x03,0x83,0x43,0xC3,0x23,0xA3,0x63,0xE3,0x13,0x93,0x53,0xD3,0x33,0xB3,0x73,0xF3,
    0x0B,0x8B,0x4B,0xCB,0x2B,0xAB,0x6B,0xEB,0x1B,0x9B,0x5B,0xDB,0x3B,0xBB,0x7B,0xFB,
    0x07,0x87,0x47,0xC7,0x27,0xA7,0x67,0xE7,0x17,0x97,0x57,0xD7,0x37,0xB7,0x77,0xF7,
    0x0F,0x8F,0x4F,0xCF,0x2F,0xAF,0x6F,0xEF,0x1F,0x9F,0x5F,0xDF,0x3F,0xBF,0x7F,0xFF,
};

static inline u64 reverse_run_bits(u64 v, u32 len) {
    if (len <= 8)
        return (u64)k_bitrev8[v] >> (8u - len);
    u64 r = ((u64)k_bitrev8[v & 0xFFu] << 8) | k_bitrev8[(v >> 8) & 0xFFu];
    return r >> (16u - len);
}

// Adds two words lane by lane, each lane wrapping on its own; `high` marks the
// top bit of every lane.
static inline u64 lane_add(u64 a, u64 b, u64 high) {
    return ((a & ~high) + (b & ~high)) ^ ((a ^ b) & high);
}

// Stored indices count along the endpoint line (0 = first endpoint, max =
// second endpoint); BCn numbers the second endpoint 1 and the interpolated
// values from 2.  So: max -> 1, 0 -> 0, others +1.  `lsb` marks the low bit
// of each lane.
static inline u64 remap_index2(u64 x, u64 lsb) {
    u64 b0 = x & lsb;
    u64 b1 = (x >> 1) & lsb;
    u64 last = b0 & b1;
    return (x ^ (last * 3)) + (b0 | b1);
}

static inline u64 remap_index3(u64 x, u64 lsb) {
    u64 b0 = x & lsb;
    u64 b1 = (x >> 1) & lsb;
    u64 b2 = (x >> 2) & lsb;
    u64 last = b0 & b1 & b2;
    return (x ^ (last * 7)) + (b0 | b1 | b2);
}

static const u64 k_lsb2 = 0x5555555555555555ull; // 2-bit lanes
static const u64 k_lsb3 = 0x0000249249249249ull; // 16 3-bit lanes

static inline void store_u32(u8* p, u32 v) {
    memcpy(p, &v, 4);
}

static inline void store_u64(u8* p, u64 v) {
    memcpy(p, &v, 8);
}

// A block refers to earlier blocks by distance.  Distance 0 means "no
// reference"; distances reaching before the first block select predefined
// dictionary entries (entry 0 is one block before the stream).
template <typename T>
static inline const T* pick_reference(u64 block, u32 distance, const T* ring, const T* predef,
                                      const T* zero) {
    if (distance == 0)
        return zero;
    if (block >= distance)
        return &ring[(block - distance) & 255];
    return &predef[distance - block - 1];
}

// Formats whose first two lanes carry 8-bit symbols store the reference
// selectors directly; the others split each over two 4-bit symbols.
struct References {
    u32 index_distance;
    u32 endpoint_distance;
};

static inline References references_direct(const u8* r) {
    References refs;
    refs.index_distance = r[1];
    refs.endpoint_distance = (r[1] + unzigzag(r[0])) & 255;
    return refs;
}

template <bool k_bmi2>
static inline References references_split_t(const u8* r) {
    References refs;
    if constexpr (k_bmi2) {
        refs.index_distance = merge_bits_bmi2(r[2], r[3]);
        refs.endpoint_distance = (refs.index_distance + unzigzag(merge_bits_bmi2(r[0], r[1]))) & 255;
    } else {
        refs.index_distance = merge_bits(r[2], r[3]);
        refs.endpoint_distance = (refs.index_distance + unzigzag(merge_bits(r[0], r[1]))) & 255;
    }
    return refs;
}

// --- multiplexed rANS reader ------------------------------------------------

// Compact per-bucket rANS lookup built once from k_rans_rows: 160 bytes/row (20 KiB total, fits
// inside L1D). Single _mm_cmpgt_epi16 finds the bucket across all 8 thresholds at once, and
// packing (freq[0] - 1, recip[0] = 0, start_adj[0] = 1) folds the k==0 special case and collapses
// the state update to one multiply: ((x >> 16) - r) * freq + offset_adj.
struct RansBucket {
    u64 recip;     // 0 for k == 0 (r is always 0), else ceil(2^32 / freq)
    u32 freq;      // freq[0] - 1 for k == 0, else freq[k]
    u16 start_adj; // 1 for k == 0, else start[k]
    u16 sym_base;  // (1u << k) >> 1
};
static_assert(sizeof(RansBucket) == 16, "RansBucket must stay 16 bytes");

struct alignas(16) RansFastRow {
    s16 thresh[8];   // (s16)((start[j + 1] - 1) - 0x8000) for signed 16-bit cmpgt
    RansBucket b[9]; // max active bucket across all 128 rows is 8
};

struct FastRansTables {
    RansFastRow rows[128];
};

static FastRansTables make_fast_rans_tables() {
    FastRansTables t = {};
    for (u32 idx = 0; idx < 128; idx++) {
        const RansRow& src = k_rans_rows[idx];
        RansFastRow& dst = t.rows[idx];
        for (u32 j = 0; j < 8; j++)
            dst.thresh[j] = (s16)((int)(src.start[j + 1] - 1u) - 0x8000);
        dst.b[0].recip = 0;
        dst.b[0].freq = src.freq[0] - 1u;
        dst.b[0].start_adj = 1u;
        dst.b[0].sym_base = 0u;
        for (u32 k = 1; k < 9; k++) {
            dst.b[k].recip = src.recip[k];
            dst.b[k].freq = src.freq[k];
            dst.b[k].start_adj = (u16)src.start[k];
            dst.b[k].sym_base = (u16)(1u << (k - 1u));
        }
    }
    return t;
}

static const FastRansTables k_fast_rans = make_fast_rans_tables();

enum : u8 {
    PHASE_HEADER,      // next byte is a fragment header
    PHASE_LENGTH,      // next byte is the (low) length byte
    PHASE_LENGTH_HIGH, // next byte is the high length byte
    PHASE_DATA,        // fragment payload
};

struct alignas(32) SymbolReader {
    // Hot SoA fields aligned for AVX2 steady-state rANS renormalization across 8/16 lanes.
    alignas(32) u32 state[k_lane_max];
    alignas(32) u32 frag_left[k_lane_max];
    alignas(32) u32 input[k_lane_max];
    alignas(32) u32 syms_left[k_lane_max];
    alignas(32) u8 symbol[k_lane_max];
    const RansFastRow* row[k_lane_max]; // distribution of the current fragment
    u8 phase[k_lane_max];
    u8 lane_class[k_lane_max];  // symbol class of this lane (symbols have class + 1 bits)
    u8 long_length[k_lane_max]; // fragment header flags
    u8 reset_state[k_lane_max];
    const u8* src;
    u64 src_size;
    u64 src_pos;
    u64 position; // symbol position the lanes are currently filling
    u32 lane_count;
    u32 per_block_shift; // log2 of symbols per lane per block (0 or 1)
    u32 record_size;     // lane_count << per_block_shift
    u32 wants_mask;      // lanes wanting an input byte
    u32 has_input_mask;  // lanes holding an unconsumed input byte
    u32 data_phase_mask; // lanes currently in PHASE_DATA
    u32 owing_mask;      // lanes with syms_left != 0
    u32 stored_mask;     // lanes that delivered the symbol for `position`
    u32 symbol_mask;     // lanes holding a decoded symbol
    u32 full_mask;
};

static void reader_init(SymbolReader* r, const u8* lane_class, u32 lane_count, u32 per_block_shift,
                        const u8* src, u64 src_size, u64 block_count) {
    memset(r, 0, sizeof(*r));
    r->src = src;
    r->src_size = src_size;
    r->lane_count = lane_count;
    r->per_block_shift = per_block_shift;
    r->record_size = lane_count << per_block_shift;
    r->full_mask = (1u << lane_count) - 1;
    r->wants_mask = r->full_mask;
    u32 syms_init = (u32)(block_count << per_block_shift);
    r->owing_mask = syms_init ? r->full_mask : 0u;
    for (u32 i = 0; i < lane_count; i++) {
        r->phase[i] = PHASE_HEADER;
        r->lane_class[i] = lane_class[i];
        // the reference keeps this count in 32 bits
        r->syms_left[i] = syms_init;
    }
}

// Header and length bytes of a fragment. Returns true if the lane entered PHASE_DATA.
static inline bool lane_take_header_byte(SymbolReader* r, u32 idx) {
    u32 b = r->input[idx];
    if (r->phase[idx] == PHASE_HEADER) {
        // bits 0-3: distribution, 4: reset state afterwards, 5: two length
        // bytes, 6-7: how many bits the symbols are narrower than the lane's
        u32 symbol_class = r->lane_class[idx] - (b >> 6);
        r->row[idx] = &k_fast_rans.rows[symbol_class * 16 + (b & 15)];
        r->reset_state[idx] = (u8)((b >> 4) & 1);
        r->long_length[idx] = (u8)((b >> 5) & 1);
        r->frag_left[idx] = 0;
        r->phase[idx] = PHASE_LENGTH;
        return false;
    }
    if (r->phase[idx] == PHASE_LENGTH) {
        if (r->long_length[idx]) {
            r->frag_left[idx] = b;
            r->phase[idx] = PHASE_LENGTH_HIGH;
            return false;
        }
        r->frag_left[idx] = b + 1;
        r->phase[idx] = PHASE_DATA;
        return true;
    }
    r->frag_left[idx] = (r->frag_left[idx] | (b << 8)) + 257;
    r->phase[idx] = PHASE_DATA;
    return true;
}

static inline u32 popcnt32(u32 v) {
#if defined(__POPCNT__) || defined(__AVX2__)
    return __popcnt(v);
#else
    v -= (v >> 1) & 0x55555555u;
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    v = (v + (v >> 4)) & 0x0F0F0F0Fu;
    return (v * 0x01010101u) >> 24;
#endif
}

static inline void decode_lane_symbol(SymbolReader* r, u32 idx, u32 x, u32* io_owing) {
    u32 bit = 1u << idx;
    u32 syms_left = r->syms_left[idx] - 1u;
    r->syms_left[idx] = syms_left;
    *io_owing = (*io_owing & ~bit) | ((u32)(syms_left != 0) << idx);
    u32 slot = x & 0xFFFFu;
    const RansFastRow* row = r->row[idx];
    __m128i bslot = _mm_set1_epi16((s16)((int)slot - 0x8000));
    __m128i cmp = _mm_cmpgt_epi16(bslot, _mm_load_si128((const __m128i*)row->thresh));
    u32 mask = (u32)_mm_movemask_epi8(cmp);
    unsigned long k2;
    _BitScanForward(&k2, ~mask);
    const RansBucket& b = row->b[k2 >> 1];
    u32 offset_adj = slot - b.start_adj;
    u32 r_q = (u32)(((u64)offset_adj * b.recip) >> 32);
    r->symbol[idx] = (u8)(b.sym_base + r_q);
    r->state[idx] = ((x >> 16) - r_q) * b.freq + offset_adj;
}

template <bool k_near_end, bool k_avx2>
static bool read_records_loop(SymbolReader* r, u8* records, u64 first, u64 end, u32* io_idle_rounds) {
    const u8* src = r->src;
    const u64 src_size = r->src_size;
    u64 src_pos = r->src_pos;
    u64 pos = r->position;
    const u32 shift = r->per_block_shift;
    const u32 record_size = r->record_size;
    const u32 full_mask = r->full_mask;
    const u32 shift_mask = (1u << shift) - 1u;

    u32 wants_mask = r->wants_mask;
    u32 has_input_mask = r->has_input_mask;
    u32 data_phase_mask = r->data_phase_mask;
    u32 owing_mask = r->owing_mask;
    u32 stored = r->stored_mask;
    u32 symbols = r->symbol_mask;
    u32 idle_rounds = *io_idle_rounds;

    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_one = _mm256_set1_epi32(1);
    const __m256i v_sign = _mm256_set1_epi32((int)0x80000000u);
    const __m256i v_gt_thresh = _mm256_set1_epi32((int)((1u << 24) ^ 0x80000000u));
    const __m256i v_lane_bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);

    while (pos < end) {
        if constexpr (!k_near_end) {
            if (src_size - src_pos < k_round_bytes)
                break;
        }
        u64 rel = pos - first;
        u8* out = records + (rel >> shift) * record_size + (rel & shift_mask);
        const u8* in = src + src_pos;

        // Phase A: compute active lanes for this round and hand out up to 8 input bytes.
        u32 active = full_mask & ~(symbols & stored);
        u32 run_mask = active;
        u32 w = active & wants_mask;
        u32 used = 0;
        if constexpr (!k_near_end) {
            // Fast path: all wanting lanes owe symbols and fit inside the 8-byte round budget.
            if (popcnt32(w) <= k_round_bytes && (w & ~owing_mask) == 0u) {
                while (w) {
                    unsigned long idx;
                    _BitScanForward(&idx, w);
                    u32 bit = 1u << idx;
                    w &= w - 1;
                    r->input[idx] = in[used++];
                    has_input_mask |= bit;
                }
            } else {
                while (w) {
                    if (used >= k_round_bytes) {
                        run_mask &= ~w;
                        break;
                    }
                    unsigned long idx;
                    _BitScanForward(&idx, w);
                    u32 bit = 1u << idx;
                    w &= w - 1;
                    if (owing_mask & bit) {
                        r->input[idx] = in[used++];
                        has_input_mask |= bit;
                    }
                }
            }
        } else {
            while (w) {
                if (used >= k_round_bytes) {
                    run_mask &= ~w;
                    break;
                }
                unsigned long idx;
                _BitScanForward(&idx, w);
                u32 bit = 1u << idx;
                w &= w - 1;
                if (owing_mask & bit) {
                    if (src_pos + used >= src_size)
                        return false;
                    r->input[idx] = in[used++];
                    has_input_mask |= bit;
                }
            }
        }

        // Phase B: deliver pending symbols without read-modify-write traffic.
        u32 deliver = run_mask & symbols;
        if (deliver) {
            stored |= deliver;
            symbols &= ~deliver;
            if (deliver == full_mask && shift == 0 && r->lane_count == 12) {
                // Fast bulk store for 12-lane BC1/BC4 records.
                memcpy(out, r->symbol, 8);
                memcpy(out + 8, r->symbol + 8, 4);
            } else {
                u32 s = deliver;
                while (s) {
                    unsigned long idx;
                    _BitScanForward(&idx, s);
                    s &= s - 1;
                    out[idx << shift] = r->symbol[idx];
                }
            }
        }

        // Phase C: advance header/length lanes (rare) and PHASE_DATA lanes (hot).
        u32 d = run_mask & data_phase_mask;
        u32 hdr = run_mask & ~data_phase_mask;
        if (hdr) {
            u32 h = hdr & has_input_mask;
            while (h) {
                unsigned long idx;
                _BitScanForward(&idx, h);
                u32 bit = 1u << idx;
                h &= h - 1;
                has_input_mask &= ~bit;
                wants_mask |= bit;
                if (lane_take_header_byte(r, idx))
                    data_phase_mask |= bit;
            }
        }

        u32 decoded = 0;
        if constexpr (k_avx2) {
            // Process active PHASE_DATA lanes in 8-lane AVX2 vectors.
            if (d) {
                u32 decode_mask = 0;
                u32 exhaust_mask = 0;
                alignas(32) u32 x_arr[k_lane_max];
                const u32 n_groups = (r->lane_count > 8) ? 2u : 1u;
                for (u32 grp = 0; grp < n_groups; grp++) {
                    const u32 base = grp * 8;
                    const u32 d_g = (d >> base) & 0xFFu;
                    if (!d_g)
                        continue;
                    __m256i v_d = _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_set1_epi32((int)d_g), v_lane_bits), v_zero);
                    __m256i v_hi = _mm256_cmpgt_epi32(
                        _mm256_and_si256(_mm256_set1_epi32((int)((has_input_mask >> base) & 0xFFu)), v_lane_bits), v_zero);
                    __m256i v_state = _mm256_load_si256((const __m256i*)(r->state + base));
                    __m256i v_frag = _mm256_load_si256((const __m256i*)(r->frag_left + base));
                    __m256i v_in = _mm256_load_si256((const __m256i*)(r->input + base));

                    // take = d_g && has_in && (state < (1u << 24))
                    __m256i v_lt = _mm256_cmpeq_epi32(_mm256_srli_epi32(v_state, 24), v_zero);
                    __m256i v_take_m = _mm256_and_si256(v_d, _mm256_and_si256(v_hi, v_lt));
                    __m256i v_take_1 = _mm256_and_si256(v_take_m, v_one);

                    __m256i v_shifted = _mm256_or_si256(_mm256_slli_epi32(v_state, 8), v_in);
                    __m256i v_x = _mm256_blendv_epi8(v_state, v_shifted, v_take_m);
                    __m256i v_new_frag = _mm256_sub_epi32(v_frag, v_take_1);
                    __m256i v_new_hi = _mm256_xor_si256(v_hi, v_take_m);
                    __m256i v_frag_nz = _mm256_cmpgt_epi32(v_new_frag, v_zero);
                    __m256i v_wants_m = _mm256_andnot_si256(v_new_hi, v_frag_nz);

                    // Exact unsigned x > (1u << 24)
                    __m256i v_dec_m = _mm256_and_si256(
                        v_d, _mm256_cmpgt_epi32(_mm256_xor_si256(v_x, v_sign), v_gt_thresh));
                    __m256i v_exh_m = _mm256_andnot_si256(v_dec_m, _mm256_andnot_si256(v_frag_nz, v_d));

                    // Commit updated frag_left and state (for lanes not decoding or exhausting, state = x)
                    _mm256_store_si256((__m256i*)(r->frag_left + base), v_new_frag);
                    __m256i v_keep_state = _mm256_blendv_epi8(v_state, v_x, _mm256_andnot_si256(v_dec_m, v_d));
                    // For exhaust lanes, preserve x? No, exhaust preserves state unchanged (reference: if (frag != 0) state = x).
                    v_keep_state = _mm256_blendv_epi8(v_keep_state, v_state, v_exh_m);
                    _mm256_store_si256((__m256i*)(r->state + base), v_keep_state);
                    _mm256_store_si256((__m256i*)(x_arr + base), v_x);

                    u32 take_b = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(v_take_m));
                    u32 wants_b = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(v_wants_m));
                    u32 dec_b = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(v_dec_m));
                    u32 exh_b = (u32)_mm256_movemask_ps(_mm256_castsi256_ps(v_exh_m));

                    has_input_mask ^= (take_b << base);
                    const u32 d_shifted = d_g << base;
                    wants_mask = (wants_mask & ~d_shifted) | ((wants_b & d_g) << base);
                    decode_mask |= (dec_b << base);
                    exhaust_mask |= (exh_b << base);
                }

                // Decode ready symbols (2-lane unrolled for ILP across independent bucket/mul chains).
                if (decode_mask) {
                    decoded = 1u;
                    symbols |= decode_mask;
                    u32 dm = decode_mask;
                    while (dm & (dm - 1)) {
                        unsigned long i0, i1;
                        _BitScanForward(&i0, dm);
                        dm &= dm - 1;
                        _BitScanForward(&i1, dm);
                        dm &= dm - 1;
                        const u32 x0 = x_arr[i0], x1 = x_arr[i1];
                        const u32 s0 = x0 & 0xFFFFu, s1 = x1 & 0xFFFFu;
                        const RansFastRow* row0 = r->row[i0];
                        const RansFastRow* row1 = r->row[i1];
                        __m128i c0 = _mm_cmpgt_epi16(_mm_set1_epi16((s16)((int)s0 - 0x8000)),
                                                     _mm_load_si128((const __m128i*)row0->thresh));
                        __m128i c1 = _mm_cmpgt_epi16(_mm_set1_epi16((s16)((int)s1 - 0x8000)),
                                                     _mm_load_si128((const __m128i*)row1->thresh));
                        unsigned long k0, k1;
                        _BitScanForward(&k0, ~(u32)_mm_movemask_epi8(c0));
                        _BitScanForward(&k1, ~(u32)_mm_movemask_epi8(c1));
                        const RansBucket& b0 = row0->b[k0 >> 1];
                        const RansBucket& b1 = row1->b[k1 >> 1];
                        const u32 off0 = s0 - b0.start_adj, off1 = s1 - b1.start_adj;
                        const u32 q0 = (u32)(((u64)off0 * b0.recip) >> 32);
                        const u32 q1 = (u32)(((u64)off1 * b1.recip) >> 32);
                        r->symbol[i0] = (u8)(b0.sym_base + q0);
                        r->symbol[i1] = (u8)(b1.sym_base + q1);
                        r->state[i0] = ((x0 >> 16) - q0) * b0.freq + off0;
                        r->state[i1] = ((x1 >> 16) - q1) * b1.freq + off1;
                        u32 sl0 = r->syms_left[i0] - 1u;
                        u32 sl1 = r->syms_left[i1] - 1u;
                        r->syms_left[i0] = sl0;
                        r->syms_left[i1] = sl1;
                        owing_mask = (owing_mask & ~((1u << i0) | (1u << i1))) |
                                     ((u32)(sl0 != 0) << i0) | ((u32)(sl1 != 0) << i1);
                    }
                    if (dm) {
                        unsigned long idx;
                        _BitScanForward(&idx, dm);
                        decode_lane_symbol(r, idx, x_arr[idx], &owing_mask);
                    }
                }

                // Handle exhausted fragments (cold).
                if (exhaust_mask) {
                    u32 em = exhaust_mask;
                    while (em) {
                        unsigned long idx;
                        _BitScanForward(&idx, em);
                        u32 bit = 1u << idx;
                        em &= em - 1;
                        r->phase[idx] = PHASE_HEADER;
                        data_phase_mask &= ~bit;
                        wants_mask |= bit;
                        if (r->reset_state[idx])
                            r->state[idx] = 0;
                    }
                }
            }
        } else {
            while (d) {
                unsigned long idx;
                _BitScanForward(&idx, d);
                u32 bit = 1u << idx;
                d &= d - 1;
                u32 old_state = r->state[idx];
                u32 has_in = (has_input_mask >> idx) & 1u;
                u32 take = (old_state < (1u << 24)) & has_in;
                u32 x = take ? ((old_state << 8) | r->input[idx]) : old_state;
                u32 frag = r->frag_left[idx] - take;
                r->frag_left[idx] = frag;
                has_in ^= take;
                has_input_mask ^= (take << idx);
                u32 wants = (frag != 0) & (has_in ^ 1u);
                wants_mask = (wants_mask & ~bit) | (wants << idx);
                if (x > (1u << 24)) {
                    decode_lane_symbol(r, idx, x, &owing_mask);
                    symbols |= bit;
                    decoded = 1u;
                } else if (frag != 0) {
                    r->state[idx] = x;
                } else {
                    r->phase[idx] = PHASE_HEADER;
                    data_phase_mask &= ~bit;
                    wants_mask |= bit;
                    if (r->reset_state[idx])
                        r->state[idx] = 0;
                }
            }
        }

        src_pos += used;
        u32 progress = used | decoded | deliver;
        if (stored == full_mask) {
            pos++;
            stored = 0;
        }
        if (progress) {
            idle_rounds = 0;
        } else if (++idle_rounds >= k_idle_round_limit) {
            return false;
        }
    }

    r->src_pos = src_pos;
    r->position = pos;
    r->wants_mask = wants_mask;
    r->has_input_mask = has_input_mask;
    r->data_phase_mask = data_phase_mask;
    r->owing_mask = owing_mask;
    r->stored_mask = stored;
    r->symbol_mask = symbols;
    *io_idle_rounds = idle_rounds;
    return true;
}

// Runs rounds until the next `block_count` blocks have all their symbols, and
// writes them as records (record_size bytes per block, lane-major).
template <bool k_avx2>
static bool read_records_t(SymbolReader* r, u8* records, u32 block_count) {
    u64 first = r->position;
    u64 end = first + ((u64)block_count << r->per_block_shift);
    u32 idle_rounds = 0;
    if (r->position < end && r->src_size - r->src_pos >= k_round_bytes) {
        if (!read_records_loop<false, k_avx2>(r, records, first, end, &idle_rounds))
            return false;
    }
    if (r->position < end) {
        if (!read_records_loop<true, k_avx2>(r, records, first, end, &idle_rounds))
            return false;
    }
    return true;
}

// --- BC1 ---------------------------------------------------------------------
// Record: [0] endpoint ref (zigzag, relative to [1]), [1] index ref distance,
// [2..7] R0 G0 B0 R1 G1 B1 deltas, [8..11] index quads.

static inline u32 color565(u32 r, u32 g, u32 b) {
    return (unzigzag(r) & 31) << 11 | (unzigzag(g) & 63) << 5 | (unzigzag(b) & 31);
}

static inline u32 quads(const u16* table, const u8* q) {
    return table[q[0]] | (u32)table[q[1]] << 4 | (u32)table[q[2]] << 16 | (u32)table[q[3]] << 20;
}

static const u64 k_high_565x2 = 0x84108410ull;
static const u64 k_high_2bit = 0xAAAAAAAAAAAAAAAAull;
static const u64 k_high_3bit = 0x0000924924924924ull;
static const u64 k_high_4bit = 0x8888888888888888ull;

template <bool k_fast>
static bool decode_bc1(SymbolReader* r, u8* dst, u64 block_count) {
    static const Bc1Work zero = {0, 0};
    Bc1Work ring[256];
    u8 records[k_batch_blocks * 12];
    for (u64 first = 0; first < block_count; first += k_batch_blocks) {
        u32 n = block_count - first < k_batch_blocks ? (u32)(block_count - first) : k_batch_blocks;
        if (!read_records_t<k_fast>(r, records, n))
            return false;
        for (u32 i = 0; i < n; i++) {
            const u8* rec = records + i * 12;
            u64 block = first + i;
            References refs = references_direct(rec);
            const Bc1Work* ep = pick_reference(block, refs.endpoint_distance, ring, k_predef_bc1, &zero);
            const Bc1Work* ix = pick_reference(block, refs.index_distance, ring, k_predef_bc1, &zero);
            Bc1Work w;
            u32 color = color565(rec[2], rec[3], rec[4]) | color565(rec[5], rec[6], rec[7]) << 16;
            w.color = (u32)lane_add(color, ep->color, k_high_565x2);
            w.index = (u32)lane_add(quads(k_quad_bc1, rec + 8), ix->index, k_high_2bit);
            ring[block & 255] = w;
            u8* out = dst + block * 8;
            store_u32(out, w.color);
            store_u32(out + 4, (u32)remap_index2(w.index, k_lsb2));
        }
    }
    return true;
}

// --- BC2 ---------------------------------------------------------------------
// Record: [0..3] refs, [4..19] alpha deltas per texel, [20..25] R0 R1 G0 G1
// B0 B1 deltas, [26..29] index quads.

template <bool k_fast>
static bool decode_bc2(SymbolReader* r, u8* dst, u64 block_count) {
    static const Bc2Work zero = {0, 0, 0};
    Bc2Work ring[256];
    u8 records[k_batch_blocks * 30];
    for (u64 first = 0; first < block_count; first += k_batch_blocks) {
        u32 n = block_count - first < k_batch_blocks ? (u32)(block_count - first) : k_batch_blocks;
        if (!read_records_t<k_fast>(r, records, n))
            return false;
        for (u32 i = 0; i < n; i++) {
            const u8* rec = records + i * 30;
            u64 block = first + i;
            References refs = references_split_t<k_fast>(rec);
            const Bc2Work* ep = pick_reference(block, refs.endpoint_distance, ring, k_predef_bc2, &zero);
            const Bc2Work* ix = pick_reference(block, refs.index_distance, ring, k_predef_bc2, &zero);
            u64 alpha = 0;
            if constexpr (k_fast) {
                __m128i v = _mm_loadu_si128((const __m128i*)(rec + 4));
                __m128i half = _mm_and_si128(_mm_srli_epi16(v, 1), _mm_set1_epi8(0x7F));
                __m128i neg = _mm_sub_epi8(_mm_setzero_si128(), _mm_and_si128(v, _mm_set1_epi8(1)));
                __m128i nib = _mm_and_si128(_mm_xor_si128(half, neg), _mm_set1_epi8(0x0F));
                u64 lo = (u64)_mm_cvtsi128_si64(nib);
                u64 hi = (u64)_mm_cvtsi128_si64(_mm_srli_si128(nib, 8));
                alpha = _pext_u64(lo, 0x0F0F0F0F0F0F0F0Full) |
                        (_pext_u64(hi, 0x0F0F0F0F0F0F0F0Full) << 32);
            } else {
                for (u32 t = 0; t < 16; t++)
                    alpha |= (u64)(unzigzag(rec[4 + t]) & 15) << (4 * t);
            }
            u32 color = color565(rec[20], rec[22], rec[24]) | color565(rec[21], rec[23], rec[25]) << 16;
            Bc2Work w;
            w.alpha = lane_add(alpha, ep->alpha, k_high_4bit);
            w.color = (u32)lane_add(color, ep->color, k_high_565x2);
            w.index = (u32)lane_add(quads(k_quad_bc2, rec + 26), ix->index, k_high_2bit);
            ring[block & 255] = w;
            // alpha values are centered: 0 means 8
            u8* out = dst + block * 16;
            store_u64(out, w.alpha ^ 0x8888888888888888ull);
            store_u32(out + 8, w.color);
            store_u32(out + 12, (u32)remap_index2(w.index, k_lsb2));
        }
    }
    return true;
}

// --- BC3 ---------------------------------------------------------------------
// Record: [0..3] refs, [4] [5] alpha endpoint deltas, [6..13] alpha index
// pairs, [14..19] R0 R1 G0 G1 B0 B1 deltas, [20..23] color index quads.

static inline u64 pairs(const u8* table, const u8* p) {
    u64 v = 0;
    for (u32 k = 0; k < 8; k++)
        v |= (u64)table[p[k]] << (6 * k);
    return v;
}

template <bool k_fast>
static bool decode_bc3(SymbolReader* r, u8* dst, u64 block_count) {
    static const Bc3Work zero = {0, 0, 0};
    static const u64 high = 0x0000808084108410ull;
    Bc3Work ring[256];
    u8 records[k_batch_blocks * 24];
    for (u64 first = 0; first < block_count; first += k_batch_blocks) {
        u32 n = block_count - first < k_batch_blocks ? (u32)(block_count - first) : k_batch_blocks;
        if (!read_records_t<k_fast>(r, records, n))
            return false;
        for (u32 i = 0; i < n; i++) {
            const u8* rec = records + i * 24;
            u64 block = first + i;
            References refs = references_split_t<k_fast>(rec);
            const Bc3Work* ep = pick_reference(block, refs.endpoint_distance, ring, k_predef_bc3, &zero);
            const Bc3Work* ix = pick_reference(block, refs.index_distance, ring, k_predef_bc3, &zero);
            u64 endpoints = color565(rec[14], rec[16], rec[18]) |
                            (u64)color565(rec[15], rec[17], rec[19]) << 16 |
                            (u64)(unzigzag(rec[4]) & 255) << 32 | (u64)(unzigzag(rec[5]) & 255) << 40;
            Bc3Work w;
            w.endpoints = lane_add(endpoints, ep->endpoints, high);
            w.alpha_index = lane_add(pairs(k_pair_bc3, rec + 6), ix->alpha_index, k_high_3bit);
            w.color_index = (u32)lane_add(quads(k_quad_bc3, rec + 20), ix->color_index, k_high_2bit);
            ring[block & 255] = w;
            // alpha endpoints are centered: 0 means 128
            u8* out = dst + block * 16;
            store_u64(out, ((w.endpoints >> 32) ^ 0x8080) | remap_index3(w.alpha_index, k_lsb3) << 16);
            store_u32(out + 8, (u32)w.endpoints);
            store_u32(out + 12, (u32)remap_index2(w.color_index, k_lsb2));
        }
    }
    return true;
}

// --- BC4 ---------------------------------------------------------------------
// Record: [0] [1] refs, [2] [3] endpoint deltas, [4..11] index pairs.

template <bool k_fast>
static bool decode_bc4(SymbolReader* r, u8* dst, u64 block_count) {
    static const Bc4Work zero = {0, 0};
    Bc4Work ring[256];
    u8 records[k_batch_blocks * 12];
    for (u64 first = 0; first < block_count; first += k_batch_blocks) {
        u32 n = block_count - first < k_batch_blocks ? (u32)(block_count - first) : k_batch_blocks;
        if (!read_records_t<k_fast>(r, records, n))
            return false;
        for (u32 i = 0; i < n; i++) {
            const u8* rec = records + i * 12;
            u64 block = first + i;
            References refs = references_direct(rec);
            const Bc4Work* ep = pick_reference(block, refs.endpoint_distance, ring, k_predef_bc4, &zero);
            const Bc4Work* ix = pick_reference(block, refs.index_distance, ring, k_predef_bc4, &zero);
            u32 endpoints = (unzigzag(rec[2]) & 255) | (unzigzag(rec[3]) & 255) << 8;
            Bc4Work w;
            w.endpoints = (u16)lane_add(endpoints, ep->endpoints, 0x8080);
            w.index = lane_add(pairs(k_pair_bc4, rec + 4), ix->index, k_high_3bit);
            ring[block & 255] = w;
            store_u64(dst + block * 8, (u64)(w.endpoints ^ 0x8080u) | remap_index3(w.index, k_lsb3) << 16);
        }
    }
    return true;
}

// --- BC5 ---------------------------------------------------------------------
// Record: [0..3] refs, [4..7] R0 R1 G0 G1 deltas, [8..15] red index pairs,
// [16..23] green index pairs.

template <bool k_fast>
static bool decode_bc5(SymbolReader* r, u8* dst, u64 block_count) {
    static const Bc5Work zero = {{0, 0}, 0};
    Bc5Work ring[256];
    u8 records[k_batch_blocks * 24];
    for (u64 first = 0; first < block_count; first += k_batch_blocks) {
        u32 n = block_count - first < k_batch_blocks ? (u32)(block_count - first) : k_batch_blocks;
        if (!read_records_t<k_fast>(r, records, n))
            return false;
        for (u32 i = 0; i < n; i++) {
            const u8* rec = records + i * 24;
            u64 block = first + i;
            References refs = references_split_t<k_fast>(rec);
            const Bc5Work* ep = pick_reference(block, refs.endpoint_distance, ring, k_predef_bc5, &zero);
            const Bc5Work* ix = pick_reference(block, refs.index_distance, ring, k_predef_bc5, &zero);
            u32 endpoints = (unzigzag(rec[4]) & 255) | (unzigzag(rec[5]) & 255) << 8 |
                            (unzigzag(rec[6]) & 255) << 16 | (unzigzag(rec[7]) & 255) << 24;
            Bc5Work w;
            w.endpoints = (u32)lane_add(endpoints, ep->endpoints, 0x80808080);
            w.index[0] = lane_add(pairs(k_pair_bc5, rec + 8), ix->index[0], k_high_3bit);
            w.index[1] = lane_add(pairs(k_pair_bc5, rec + 16), ix->index[1], k_high_3bit);
            ring[block & 255] = w;
            u8* out = dst + block * 16;
            store_u64(out, (u64)((w.endpoints & 0xFFFF) ^ 0x8080) | remap_index3(w.index[0], k_lsb3) << 16);
            store_u64(out + 8, (u64)((w.endpoints >> 16) ^ 0x8080) | remap_index3(w.index[1], k_lsb3) << 16);
        }
    }
    return true;
}

// --- BC6H --------------------------------------------------------------------
// Record: [0..3] refs; [4..9] e0 of R G B (each two symbols, bit-interleaved);
// [10..15] e1 of R G B (same); [16..21] e2/e3 of R, G, B (two-region modes);
// [22..29] index pairs (bit-interleaved); [30] mode - 1; [31] shape.

// Index sets of BC6H/BC7 blocks (16 signed values, one byte each).
//
// Deltas: eight symbols carry two 4-bit zigzag values each, one in the odd
// and one in the even bits.  The first six symbols list the odd-bit value
// first, the last two the even-bit value first.
//
// Adding a reference: both are aligned to the top of 16 bits (current width
// `bits`, reference width `ref_bits`), added, and shifted back by the current
// width.  That wraps at the current width and rescales a reference of a
// different width.  Computed for all 16 texels at once with SSE2.
template <bool k_fast>
static void add_index_set_t(s8* out, const u8* first_six, const u8* last_two, u32 bits, const s8* ref,
                            u32 ref_bits) {
    u64 sym = 0;
    memcpy(&sym, first_six, 6);
    sym |= (u64)last_two[0] << 48 | (u64)last_two[1] << 56;
    u64 even, odd;
    if constexpr (k_fast) {
        // BMI2: collapse 8-op bit-deinterleave into 2 single-instruction PEXTs + spread nibbles back to bytes.
        u64 e_packed = _pext_u64(sym, 0x5555555555555555ull); // 8 x 4-bit nibbles (32 bits)
        u64 o_packed = _pext_u64(sym, 0xAAAAAAAAAAAAAAAAull);
        even = _pdep_u64(e_packed, 0x0F0F0F0F0F0F0F0Full);
        odd = _pdep_u64(o_packed, 0x0F0F0F0F0F0F0F0Full);
    } else {
        even = sym & 0x5555555555555555ull;
        even = (even | even >> 1) & 0x3333333333333333ull;
        even = (even | even >> 2) & 0x0F0F0F0F0F0F0F0Full;
        odd = (sym >> 1) & 0x5555555555555555ull;
        odd = (odd | odd >> 1) & 0x3333333333333333ull;
        odd = (odd | odd >> 2) & 0x0F0F0F0F0F0F0F0Full;
    }
    u64 swap = (odd ^ even) & 0xFFFF000000000000ull; // last two symbols: even first
    __m128i first = _mm_cvtsi64_si128((s64)(odd ^ swap));
    __m128i second = _mm_cvtsi64_si128((s64)(even ^ swap));
    __m128i n = _mm_unpacklo_epi8(first, second); // texel order
    // unzigzag each byte: (n >> 1) ^ -(n & 1)
    __m128i half = _mm_and_si128(_mm_srli_epi16(n, 1), _mm_set1_epi8(7));
    __m128i sign = _mm_sub_epi8(_mm_setzero_si128(), _mm_and_si128(n, _mm_set1_epi8(1)));
    __m128i cur = _mm_xor_si128(half, sign);
    __m128i r = _mm_loadu_si128((const __m128i*)ref);
    if constexpr (k_fast) {
        // AVX2: process all 16 texels in one 256-bit vector.
        __m256i cur16 = _mm256_cvtepi8_epi16(cur);
        __m256i ref16 = _mm256_cvtepi8_epi16(r);
        __m128i up = _mm_cvtsi32_si128((int)(16 - bits));
        __m128i ref_up = _mm_cvtsi32_si128((int)(16 - ref_bits));
        __m256i res16 = _mm256_sra_epi16(
            _mm256_add_epi16(_mm256_sll_epi16(cur16, up), _mm256_sll_epi16(ref16, ref_up)), up);
        __m256i packed = _mm256_packs_epi16(res16, res16);
        __m128i lo = _mm256_castsi256_si128(packed);
        __m128i hi = _mm256_extracti128_si256(packed, 1);
        _mm_storeu_si128((__m128i*)out, _mm_unpacklo_epi64(lo, hi));
    } else {
        __m128i cur_lo = _mm_srai_epi16(_mm_unpacklo_epi8(cur, cur), 8);
        __m128i cur_hi = _mm_srai_epi16(_mm_unpackhi_epi8(cur, cur), 8);
        __m128i ref_lo = _mm_srai_epi16(_mm_unpacklo_epi8(r, r), 8);
        __m128i ref_hi = _mm_srai_epi16(_mm_unpackhi_epi8(r, r), 8);
        __m128i up = _mm_cvtsi32_si128((int)(16 - bits));
        __m128i ref_up = _mm_cvtsi32_si128((int)(16 - ref_bits));
        __m128i lo = _mm_sra_epi16(_mm_add_epi16(_mm_sll_epi16(cur_lo, up), _mm_sll_epi16(ref_lo, ref_up)), up);
        __m128i hi = _mm_sra_epi16(_mm_add_epi16(_mm_sll_epi16(cur_hi, up), _mm_sll_epi16(ref_hi, ref_up)), up);
        _mm_storeu_si128((__m128i*)out, _mm_packs_epi16(lo, hi));
    }
}

// Packs 16 index values of `bits` bits (low bits of each byte after adding
// `bias`) into one word, texel 0 in the lowest bits.
template <bool k_fast>
static u64 pack_index_set_t(const s8* index, u32 bits, u32 bias) {
    u64 half[2];
    u64 lane = 0x0101010101010101ull * ((1u << bits) - 1);
    u64 bias_word = 0x0101010101010101ull * bias;
    for (u32 h = 0; h < 2; h++) {
        u64 x;
        memcpy(&x, index + 8 * h, 8);
        x = lane_add(x, bias_word, 0x8080808080808080ull);
        if constexpr (k_fast) {
            half[h] = _pext_u64(x, lane);
        } else {
            x &= lane;
            x = (x & 0x00FF00FF00FF00FFull) | ((x >> 8) & 0x00FF00FF00FF00FFull) << bits;
            x = (x & 0x0000FFFF0000FFFFull) | ((x >> 16) & 0x0000FFFF0000FFFFull) << (2 * bits);
            x = (x & 0x00000000FFFFFFFFull) | (x >> 32) << (4 * bits);
            half[h] = x;
        }
    }
    return half[0] | half[1] << (8 * bits);
}

static inline u64 put_block_bits(u64* hi, u64 lo, u64 v, u32 dst) {
    if (dst >= 64) {
        *hi |= v << (dst - 64);
        return lo;
    }
    if (dst)
        *hi |= v >> (64 - dst);
    return lo | v << dst;
}

template <bool k_fast>
static bool decode_bc6(SymbolReader* r, u8* dst, u64 block_count) {
    Bc6Endpoints ep_ring[256];
    Bc6Indices ix_ring[256];
    u8 records[k_batch_blocks * 32];
    for (u64 first = 0; first < block_count; first += k_batch_blocks) {
        u32 n = block_count - first < k_batch_blocks ? (u32)(block_count - first) : k_batch_blocks;
        if (!read_records_t<k_fast>(r, records, n))
            return false;
        for (u32 i = 0; i < n; i++) {
            const u8* rec = records + i * 32;
            u64 block = first + i;
            u32 mode = rec[30] + 1u;
            if (mode > 14)
                return false; // reserved mode: not produced by encoders
            References refs = references_split_t<k_fast>(rec);
            const Bc6Endpoints* ref_ep =
                pick_reference(block, refs.endpoint_distance, ep_ring, k_predef_ep_bc6, &k_zero_ep_bc6);
            const Bc6Indices* ref_ix =
                pick_reference(block, refs.index_distance, ix_ring, k_predef_ix_bc6, &k_zero_ix_bc6);
            bool two_regions = mode < 11;
            const u8* prec = k_bc6_precision[mode];
            u32 sh[4] = {16u - prec[0], 16u - prec[1], 16u - prec[2], 16u - prec[3]};

            // current deltas, left-aligned to the mode's precisions
            u16 cur[12];
            for (u32 c = 0; c < 3; c++) {
                u32 m0 = k_fast ? merge_bits_bmi2(rec[4 + 2 * c], rec[5 + 2 * c])
                                : merge_bits(rec[4 + 2 * c], rec[5 + 2 * c]);
                u32 m1 = k_fast ? merge_bits_bmi2(rec[10 + 2 * c], rec[11 + 2 * c])
                                : merge_bits(rec[10 + 2 * c], rec[11 + 2 * c]);
                cur[c] = (u16)(unzigzag(m0) << sh[0]);
                cur[3 + 3 * c] = (u16)(unzigzag(m1) << sh[1 + c]);
                if (two_regions) {
                    cur[4 + 3 * c] = (u16)(unzigzag(rec[16 + 2 * c]) << sh[1 + c]);
                    cur[5 + 3 * c] = (u16)(unzigzag(rec[17 + 2 * c]) << sh[1 + c]);
                }
            }

            // endpoints = current + reference, truncated to the precisions
            Bc6Endpoints e;
            e.mode = (u8)mode;
            e.shape = rec[31];
            for (u32 c = 0; c < 3; c++) {
                e.v[c] = (u16)((cur[c] + ref_ep->v[c]) & (0xFFFFu << sh[0]));
                u32 mask = 0xFFFFu << sh[1 + c];
                u32 last = two_regions ? 3 : 1;
                for (u32 k = 0; k < last; k++)
                    e.v[3 + 3 * c + k] = (u16)((cur[3 + 3 * c + k] + ref_ep->v[3 + 3 * c + k]) & mask);
                if (!two_regions) {
                    // one region: e2/e3 restate e0/e1 so the layout stays uniform
                    e.v[4 + 3 * c] = (u16)(((s32)(s16)e.v[c] >> sh[0]) << sh[1]);
                    e.v[5 + 3 * c] = e.v[3 + 3 * c];
                }
            }
            ep_ring[block & 255] = e;

            // indices = current + reference
            Bc6Indices x;
            x.mode = (u8)mode;
            u32 bits = k_bc6_index_bits[mode];
            add_index_set_t<k_fast>(x.index, rec + 22, rec + 28, bits, ref_ix->index,
                                    k_bc6_index_bits[ref_ix->mode & 15]);
            ix_ring[block & 255] = x;

            // block fields: shape, endpoints at their precisions, packed indices
            u64 field[14];
            field[0] = e.shape;
            u32 count = two_regions ? 4 : 2;
            for (u32 c = 0; c < 3; c++) {
                field[1 + 4 * c] = (u16)(((s32)(s16)e.v[c] ^ 0x8000) >> sh[0]);
                for (u32 k = 1; k < 4; k++) {
                    s32 v = (s32)(s16)e.v[3 + 3 * c + k - 1];
                    field[1 + 4 * c + k] = k < count ? (u16)((v ^ 0x8000) >> sh[1 + c]) : 0;
                }
            }
            // indices are centered: texel index = value + 2^(bits-1)
            u64 packed = pack_index_set_t<k_fast>(x.index, bits, 1u << (bits - 1));
            // anchor texels drop their top index bit
            if (two_regions) {
                u64 keep = (4ull << (3 * k_bc6_anchor[e.shape & 31])) - 1;
                packed = (packed & keep) | ((packed >> 1) & ~keep);
                packed = (packed & 3) | ((packed >> 1) & ~3ull);
            } else {
                packed = (packed & 7) | ((packed >> 1) & ~7ull);
            }
            field[13] = packed;

            u64 lo = k_bc6_mode_bits[mode];
            u64 hi = 0;
            for (u32 k = k_bc6_run_start[mode]; k < k_bc6_run_start[mode + 1]; k++) {
                const Bc6Run* run = &k_bc6_runs[k];
                u64 v = (field[run->field] >> run->src) & ((1ull << run->len) - 1);
                if (run->reversed)
                    v = reverse_run_bits(v, run->len);
                lo = put_block_bits(&hi, lo, v, run->dst);
            }
            u8* out = dst + block * 16;
            store_u64(out, lo);
            store_u64(out + 8, hi);
        }
    }
    return true;
}

// --- BC7 ---------------------------------------------------------------------
// Record: [0..3] refs; [4..21] endpoint deltas (layout depends on the subset
// count); [22..29] index set 0 (bit-interleaved pairs); [12..17] [20] [21]
// index set 1 in modes 4/5; [30] [31] configuration (mode, partition, ...).

struct BitWriter {
    u64 lo;
    u64 hi;
    u32 pos;
};

static inline void put_bits(BitWriter* w, u64 v, u32 count) {
    v &= (1ull << count) - 1;
    w->lo = put_block_bits(&w->hi, w->lo, v, w->pos);
    w->pos += count;
}

// Packs index set (bits per texel) and drops the top bit of each anchor texel.
template <bool k_fast>
static void put_indices_t(BitWriter* w, const s8* index, u32 bits, u32 subsets, u32 partition) {
    u64 v = pack_index_set_t<k_fast>(index, bits, 0);
    if (subsets >= 2) {
        const u8* anchor = subsets == 2 ? k_bc7_anchor[0] : k_bc7_anchor[2];
        u64 keep = (1ull << (bits * (anchor[partition & 63] + 1u) - 1)) - 1;
        v = (v & keep) | ((v >> 1) & ~keep);
        if (subsets == 3) {
            keep = (1ull << (bits * (k_bc7_anchor[1][partition & 63] + 1u) - 1)) - 1;
            v = (v & keep) | ((v >> 1) & ~keep);
        }
    }
    u64 keep = (1ull << (bits - 1)) - 1;
    v = (v & keep) | ((v >> 1) & ~keep);
    put_bits(w, v, 16 * bits - subsets);
}

template <bool k_fast>
static bool decode_bc7(SymbolReader* r, u8* dst, u64 block_count) {
    // index bits of set 0 and set 1 per mode
    static const u8 index_bits[8][2] = {{3, 0}, {3, 0}, {2, 0}, {2, 0}, {3, 2}, {2, 2}, {4, 0}, {2, 0}};
    // endpoint bits of a color / alpha channel in the block, per mode
    static const u8 color_bits[8] = {4, 6, 5, 7, 5, 7, 7, 5};
    static const u8 alpha_bits[8] = {0, 0, 0, 0, 6, 8, 7, 5};
    static const Bc7Endpoints zero_ep = {};
    static const Bc7Indices zero_ix = {};
    Bc7Endpoints ep_ring[256];
    Bc7Indices ix_ring[256];
    u8 records[k_batch_blocks * 32];
    for (u64 first = 0; first < block_count; first += k_batch_blocks) {
        u32 n = block_count - first < k_batch_blocks ? (u32)(block_count - first) : k_batch_blocks;
        if (!read_records_t<k_fast>(r, records, n))
            return false;
        for (u32 i = 0; i < n; i++) {
            const u8* rec = records + i * 32;
            u64 block = first + i;
            u32 slot = rec[30] | (u32)rec[31] << 5;
            u32 config = slot < 512 ? k_bc7_config[slot] : 0;
            if (config == 0)
                return false; // no BC7 configuration for this symbol pair
            u32 mode = config & 7;
            u32 rotation = (config >> 3) & 3;
            u32 subsets = (config >> 6) & 3;
            u32 partition = config >> 8;
            const u8* prec = k_bc7_precision[config & 31];
            References refs = references_split_t<k_fast>(rec);
            const Bc7Endpoints* ref_ep =
                pick_reference(block, refs.endpoint_distance, ep_ring, k_predef_ep_bc7, &zero_ep);
            const Bc7Indices* ref_ix =
                pick_reference(block, refs.index_distance, ix_ring, k_predef_ix_bc7, &zero_ix);

            // endpoint deltas: which record byte feeds which subset/channel
            u8 raw[3][8];
            if (subsets == 3) {
                const u8 s0[8] = {rec[4], rec[5], rec[6], rec[7], rec[8], rec[9], 0, 0};
                const u8 s1[8] = {rec[12], rec[13], rec[14], rec[15], rec[16], rec[17], 0, 0};
                const u8 s2[8] = {rec[20], rec[21], rec[10], rec[11], rec[18], rec[19], 0, 0};
                memcpy(raw[0], s0, 8);
                memcpy(raw[1], s1, 8);
                memcpy(raw[2], s2, 8);
            } else {
                memcpy(raw[0], rec + 4, 8);
                memcpy(raw[1], rec + 12, 8);
            }

            // endpoints = current + reference (reference masked to the current
            // precision; a reference with fewer subsets lends its first subset)
            Bc7Endpoints e;
            memset(&e, 0, sizeof(e));
            e.config = (u16)config;
            memcpy(e.precision, prec, 4);
            u32 ref_subsets = (ref_ep->config >> 6) & 3;
            u32 shared = subsets < ref_subsets ? subsets : ref_subsets;
            u32 channels = prec[3] ? 8 : 6;
            for (u32 c = 0; c < channels; c++) {
                u32 shift = 16u - prec[c >> 1];
                u32 mask = 0xFFFFu << shift;
                for (u32 s = 0; s < subsets; s++) {
                    u32 cur = unzigzag(raw[s][c]) << shift;
                    u32 ref = ref_ep->v[s < shared ? s : 0][c];
                    e.v[s][c] = (u16)(cur + (ref & mask));
                }
            }
            ep_ring[block & 255] = e;

            // indices = current + reference
            Bc7Indices x;
            u32 bits0 = index_bits[mode][0];
            u32 bits1 = index_bits[mode][1];
            x.bits[0] = (u8)bits0;
            x.bits[1] = (u8)bits1;
            add_index_set_t<k_fast>(x.index[0], rec + 22, rec + 28, bits0, ref_ix->index[0], ref_ix->bits[0]);
            if (bits1) {
                add_index_set_t<k_fast>(x.index[1], rec + 12, rec + 20, bits1, ref_ix->index[1], ref_ix->bits[1]);
            } else {
                memset(x.index[1], 0, 16);
            }
            ix_ring[block & 255] = x;

            // channel bit strings, endpoints in subset order
            u64 channel[4] = {0, 0, 0, 0};
            u32 pbits = 0;
            u32 count = 2 * subsets;
            bool has_pbits = mode == 0 || mode == 3 || mode == 6 || mode == 7;
            if (has_pbits || mode == 1) {
                // the p-bit rides as the low bit of the red value
                u32 shift = 16u - prec[0];
                if (mode == 1) {
                    pbits = (e.v[0][0] >> shift & 1) | (e.v[1][0] >> shift & 1) << 1;
                } else {
                    for (u32 j = count; j-- > 0;)
                        pbits = pbits << 1 | (e.v[j >> 1][j & 1] >> shift & 1);
                }
                for (u32 j = 0; j < count; j++)
                    channel[0] |= (u64)(e.v[j >> 1][j & 1] >> shift >> 1) << (j * (prec[0] - 1u));
            } else {
                for (u32 j = 0; j < count; j++)
                    channel[0] |= (u64)(e.v[j >> 1][j & 1] >> (16u - prec[0])) << (j * prec[0]);
            }
            for (u32 c = 1; c < 4; c++) {
                for (u32 j = 0; j < count; j++)
                    channel[c] |= (u64)(e.v[j >> 1][2 * c + (j & 1)] >> (16u - prec[c])) << (j * prec[c]);
            }
            if (rotation) {
                // rotation modes swap alpha with one color channel
                u64 t = channel[3];
                channel[3] = channel[rotation - 1];
                channel[rotation - 1] = t;
            }

            BitWriter w = {0, 0, 0};
            put_bits(&w, 1ull << mode, mode + 1);
            if (mode == 0) {
                put_bits(&w, partition, 4);
            } else if (mode == 4) {
                put_bits(&w, rotation, 2);
                put_bits(&w, (config >> 5) & 1, 1);
            } else if (mode == 5) {
                put_bits(&w, rotation, 2);
            } else if (mode != 6) {
                put_bits(&w, partition, 6);
            }
            u32 cw = color_bits[mode] * count;
            put_bits(&w, channel[0], cw);
            put_bits(&w, channel[1], cw);
            put_bits(&w, channel[2], cw);
            if (alpha_bits[mode])
                put_bits(&w, channel[3], alpha_bits[mode] * count);
            if (has_pbits)
                put_bits(&w, pbits, count);
            else if (mode == 1)
                put_bits(&w, pbits, 2);
            if (mode == 4) {
                put_indices_t<k_fast>(&w, x.index[1], 2, subsets, partition);
                put_indices_t<k_fast>(&w, x.index[0], 3, subsets, partition);
            } else if (mode == 5) {
                put_indices_t<k_fast>(&w, x.index[0], 2, subsets, partition);
                put_indices_t<k_fast>(&w, x.index[1], 2, subsets, partition);
            } else {
                put_indices_t<k_fast>(&w, x.index[0], bits0, subsets, partition);
            }
            u8* out = dst + block * 16;
            store_u64(out, w.lo);
            store_u64(out + 8, w.hi);
        }
    }
    return true;
}

// --- entry points ------------------------------------------------------------

template <bool k_fast>
static bool bcpack_decode_impl(u32 bc_format, const void* src, u64 src_size, void* dst, u64 dst_size) {
    if (bc_format < 1 || bc_format > 7)
        return false;
    u64 block_size = (bc_format == 1 || bc_format == 4) ? 8 : 16;
    if (dst_size % block_size != 0)
        return false;
    if ((!src && src_size) || (!dst && dst_size))
        return false;
    u64 block_count = dst_size / block_size;
    if (block_count == 0)
        return true;
    if (!src)
        return false; // blocks remain but no stream: reject here rather than form src + 0 on null
    // lanes count symbols in 32 bits
    if (block_count > 0x7FFFFFFF)
        return false;

    SymbolReader reader;
    const u8* in = (const u8*)src;
    u8* out = (u8*)dst;
    switch (bc_format) {
    case 1:
        reader_init(&reader, k_lane_class_bc1, 12, 0, in, src_size, block_count);
        return decode_bc1<k_fast>(&reader, out, block_count);
    case 2:
        reader_init(&reader, k_lane_class_bc2, 15, 1, in, src_size, block_count);
        return decode_bc2<k_fast>(&reader, out, block_count);
    case 3:
        reader_init(&reader, k_lane_class_bc3, 12, 1, in, src_size, block_count);
        return decode_bc3<k_fast>(&reader, out, block_count);
    case 4:
        reader_init(&reader, k_lane_class_bc4, 12, 0, in, src_size, block_count);
        return decode_bc4<k_fast>(&reader, out, block_count);
    case 5:
        reader_init(&reader, k_lane_class_bc5, 12, 1, in, src_size, block_count);
        return decode_bc5<k_fast>(&reader, out, block_count);
    case 6:
        reader_init(&reader, k_lane_class_bc6, 16, 1, in, src_size, block_count);
        return decode_bc6<k_fast>(&reader, out, block_count);
    default:
        reader_init(&reader, k_lane_class_bc7, 16, 1, in, src_size, block_count);
        return decode_bc7<k_fast>(&reader, out, block_count);
    }
}

bool bcpack_decode_scalar(u32 bc_format, const void* src, u64 src_size, void* dst, u64 dst_size) {
    return bcpack_decode_impl<false>(bc_format, src, src_size, dst, dst_size);
}

bool bcpack_decode(u32 bc_format, const void* src, u64 src_size, void* dst, u64 dst_size) {
    if (g_has_avx2_bmi2)
        return bcpack_decode_impl<true>(bc_format, src, src_size, dst, dst_size);
    return bcpack_decode_impl<false>(bc_format, src, src_size, dst, dst_size);
}
