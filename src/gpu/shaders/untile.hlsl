// Detiles one subresource of a console texture: reads its elements from title memory (through a
// window over it) where the console layout puts them, and writes them in the desktop footprint layout
// (rows of row_pitch bytes, depth slices of slice_pitch), for a copy into the desktop texture.
//
// Console layouts (see ConsoleSubresourceAddressing in gpu/console_layout.h): swizzled ones put
// elements in blocks, row after row of blocks, volumes block slice after block slice; inside a block,
// an element's place is the XOR of a fixed address pattern for every set bit of its coordinates,
// counted from the mip's place in the mip tail, with the array slice's pattern XORed in. Linear ones
// are rows of `pitch` bytes.
//
// Threads: one per element for elements of 4 bytes and more, one per destination dword (several
// elements) for 1 and 2-byte elements, so every store is a whole dword.

// Built with RETILE_UINT or RETILE_FLOAT, it goes the other way (cs_retile): mip 0 of slice 0 of a desktop
// texture, read through a view of its own format (unsigned integers or floats), is written into title
// memory where the console layout puts each element, its channels encoded back into the format's bits
// (`units` holds the encoding: RETILE_* below). For CPU reads of textures the GPU writes
// (hle/d3d12/target_readback.h). One thread per element; elements under 4 bytes share dwords with
// others, so they are merged into their dword atomically.

#if defined(RETILE_UINT) || defined(RETILE_FLOAT)
#define RETILE
#define ROOT_SIGNATURE "RootConstants(num32BitConstants=37, b0), DescriptorTable(SRV(t0)), UAV(u0)"
#elif defined(UNTILE_MIXED)
// A group read from several runs at once: four source buffers (t0..t3), cut at three run boundaries.
// Runs meet only at aligned boundaries (64 KiB allocations, so no element read straddles a cut).
#define ROOT_SIGNATURE                                                                                       \
    "RootConstants(num32BitConstants=40, b0), " \
    "SRV(t0, flags=DATA_STATIC_WHILE_SET_AT_EXECUTE), SRV(t1, flags=DATA_STATIC_WHILE_SET_AT_EXECUTE), "     \
    "SRV(t2, flags=DATA_STATIC_WHILE_SET_AT_EXECUTE), SRV(t3, flags=DATA_STATIC_WHILE_SET_AT_EXECUTE), "     \
    "UAV(u0)"
#else
#define ROOT_SIGNATURE                                                                                       \
    "RootConstants(num32BitConstants=37, b0), SRV(t0, flags=DATA_STATIC_WHILE_SET_AT_EXECUTE), UAV(u0)"
#endif

struct Params {
    uint base;            // the subresource's base, from the start of `src`
    uint row_pitch;       // destination
    uint slice_pitch;     // destination
    uint width;           // in elements
    uint height;
    uint depth;
    uint element_shift;   // log2 of the bytes per element
    uint is_linear;
    uint pitch;           // linear: bytes per row
    uint src_slice_pitch; // linear volumes: bytes per depth slice
    uint shifts;          // block shifts: x | y << 5 | z << 10 | bytes << 15
    uint row_blocks;
    uint slice_stride;    // volumes: bytes from one block slice to the next
    uint block_xor;
    uint tail;            // x | y << 10 | z << 20
    uint units;           // per destination row: elements, or dwords for small elements (cs_retile: encoding)
    uint4 bits[5];        // 16-bit patterns, in elements: x bits 0-13, y bits 14-27, z bits 28-39
    uint slice_rotation;  // bytes from a volume slice to the next | the address bits they stay in << 16
#if defined(UNTILE_MIXED)
    uint3 run_end; // the three cuts between the four runs (end of run i, from the group start); 0xffffffff when unused
#endif
};

ConstantBuffer<Params> p : register(b0);
RWByteAddressBuffer dst : register(u0);
#ifndef RETILE
#if defined(UNTILE_MIXED)
// The group's source is cut at p.run_end into runs, each a buffer bound at its own start; a read picks
// the run it falls in and loads at its offset from that run. The CPU cuts only at multiples of the
// element read width, so no read straddles a cut and every branch stays inside its own run (no
// dynamic indexing, and no load from a run the read doesn't belong to).
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);

uint mixed_load1(uint at) {
    [branch] if (at < p.run_end.x) return src0.Load(at);
    [branch] if (at < p.run_end.y) return src1.Load(at - p.run_end.x);
    [branch] if (at < p.run_end.z) return src2.Load(at - p.run_end.y);
    return src3.Load(at - p.run_end.z);
}

uint2 mixed_load2(uint at) {
    [branch] if (at < p.run_end.x) return src0.Load2(at);
    [branch] if (at < p.run_end.y) return src1.Load2(at - p.run_end.x);
    [branch] if (at < p.run_end.z) return src2.Load2(at - p.run_end.y);
    return src3.Load2(at - p.run_end.z);
}

uint4 mixed_load4(uint at) {
    [branch] if (at < p.run_end.x) return src0.Load4(at);
    [branch] if (at < p.run_end.y) return src1.Load4(at - p.run_end.x);
    [branch] if (at < p.run_end.z) return src2.Load4(at - p.run_end.y);
    return src3.Load4(at - p.run_end.z);
}
#define UNTILE_READ1(at) mixed_load1(at)
#define UNTILE_READ2(at) mixed_load2(at)
#define UNTILE_READ4(at) mixed_load4(at)
#else
ByteAddressBuffer src : register(t0);
#define UNTILE_READ1(at) src.Load(at)
#define UNTILE_READ2(at) src.Load2(at)
#define UNTILE_READ4(at) src.Load4(at)
#endif
#endif

uint pattern_bits(uint first, uint count, uint v) {
    uint r = 0;
    // Each axis starts and ends on a packed pair. Keep the two XOR reductions in
    // separate halves until the end, with constant root indices and no per-lane loop exit.
    [unroll] for (uint bit = 0; bit < count; bit += 2) {
        uint pair = (first + bit) >> 1;
        uint mask = ((v >> bit) & 1) ? 0x0000ffffu : 0;
        mask |= ((v >> (bit + 1)) & 1) ? 0xffff0000u : 0;
        r ^= p.bits[pair >> 2][pair & 3] & mask;
    }
    return (r ^ (r >> 16)) & 0xffff;
}

uint element_address(uint x, uint y, uint z) {
    if (p.is_linear)
        return p.base + z * p.src_slice_pitch + y * p.pitch + (x << p.element_shift);
    uint sx = p.shifts & 31, sy = (p.shifts >> 5) & 31, sz = (p.shifts >> 10) & 31, sb = (p.shifts >> 15) & 31;
    uint tx = p.tail & 1023, ty = (p.tail >> 10) & 1023, tz = p.tail >> 20;
    uint block = (y >> sy) * p.row_blocks + (x >> sx);
    uint in_block = pattern_bits(0, 14, x + tx) ^ pattern_bits(14, 14, y + ty) ^ p.block_xor;
    [branch] if (z + tz != 0)
        in_block ^= pattern_bits(28, 12, z + tz);
    uint rotation = ((z >> sz) * (p.slice_rotation & 0xffff)) & (p.slice_rotation >> 16);
    return p.base + (z >> sz) * p.slice_stride + (block << sb) + ((in_block << p.element_shift) ^ rotation);
}

#ifdef RETILE

#ifdef RETILE_FLOAT
Texture2DArray<float4> tex : register(t0);
uint4 texel(uint x, uint y) {
    return asuint(tex.Load(int4(x, y, 0, 0)));
}
#else
Texture2DArray<uint4> tex : register(t0);
uint4 texel(uint x, uint y) {
    return tex.Load(int4(x, y, 0, 0));
}
#endif

// The encoding (Params::units for cs_retile; RetileFormat in gpu/texture_untile.h): channels in bits 0-3,
// bits per channel (8, 16 or 32) in bits 4-9, how a channel's bits come from its texel value in bits 12-15.
#define RETILE_BITS    0 // the value's bits (unsigned integer views; floats of 32-bit channels)
#define RETILE_UNORM   1
#define RETILE_SNORM   2
#define RETILE_FLOAT16 3

uint encode_channel(uint value, uint kind, uint mask) {
    float f = asfloat(value);
    if (kind == RETILE_UNORM)
        return (uint)round(saturate(f) * mask);
    if (kind == RETILE_SNORM)
        return (uint)(int)round(clamp(f, -1.0, 1.0) * (mask >> 1)) & mask;
    if (kind == RETILE_FLOAT16)
        return f32tof16(f);
    return value & mask;
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_retile(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width)
        return;
    uint4 v = texel(id.x, id.y);
    uint at = element_address(id.x, id.y, 0);
    uint channels = p.units & 15, bits = (p.units >> 4) & 63, kind = p.units >> 12;
    if (bits == 32) {
        if (channels == 1)
            dst.Store(at, v.x);
        else if (channels == 2)
            dst.Store2(at, v.xy);
        else
            dst.Store4(at, v);
        return;
    }
    // 8 and 16-bit channels: packed low channel first, into one or (four 16-bit channels) two dwords.
    uint mask = (1u << bits) - 1;
    uint2 packed = 0;
    for (uint i = 0; i < channels; i++) {
        uint c = encode_channel(v[i], kind, mask);
        uint shift = i * bits;
        if (shift < 32)
            packed.x |= c << shift;
        else
            packed.y |= c << (shift - 32);
    }
    uint element_bits = channels * bits;
    if (element_bits == 64) {
        dst.Store2(at, packed);
    } else if (element_bits == 32) {
        dst.Store(at, packed.x);
    } else {
        // 1 or 2 bytes of a dword other threads write the rest of.
        uint shift = (at & 3) * 8;
        uint keep = ~(((1u << element_bits) - 1) << shift);
        uint old;
        dst.InterlockedAnd(at & ~3u, keep, old);
        dst.InterlockedOr(at & ~3u, packed.x << shift, old);
    }
}

#else

[RootSignature(ROOT_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.units)
        return;
    uint row = id.z * p.slice_pitch + id.y * p.row_pitch;
    uint shift = p.element_shift;
    if (shift >= 2) {
        uint at = element_address(id.x, id.y, id.z);
        uint to = row + (id.x << shift);
        if (shift == 2)
            dst.Store(to, UNTILE_READ1(at));
        else if (shift == 3)
            dst.Store2(to, UNTILE_READ2(at));
        else
            dst.Store4(to, UNTILE_READ4(at));
        return;
    }
    // 1 and 2-byte elements: the elements of one destination dword.
    uint per = 4u >> shift;
    uint bits = 8u << shift;
    uint mask = (1u << bits) - 1;
    uint value = 0;
    for (uint j = 0; j < per; j++) {
        uint x = id.x * per + j;
        if (x >= p.width)
            break;
        uint at = element_address(x, id.y, id.z);
        uint word = UNTILE_READ1(at & ~3u);
        value |= ((word >> ((at & 3) * 8)) & mask) << (j * bits);
    }
    dst.Store(row + id.x * 4, value);
}

#endif
