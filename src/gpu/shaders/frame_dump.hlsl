// Frame dump snapshots (see gpu/frame_dump.h): reads mip 0, slice 0 of a texture a pass just wrote (all
// depth slices of a 3D texture, side by side in rows) and writes into the dump buffer
//   - a thumbnail: point samples on a grid (four floats per texel), and
//   - statistics of every texel: per channel the smallest and largest finite value (as order-preserving
//     keys, see order_key) and how many texels are NaN or infinite.
// INTEGER_TEXTURE reads integer formats (their values converted to floats, signed when p.is_signed),
// VOLUME_TEXTURE 3D textures of float formats.

#define ROOT_SIGNATURE "RootConstants(num32BitConstants=10, b0), DescriptorTable(SRV(t0)), UAV(u0)"

struct Params {
    uint width;  // of the image read: mip 0, or a 3D texture's grid of depth slices
    uint height;
    uint thumb_width;
    uint thumb_height;
    uint thumb_offset; // bytes into `dump`
    uint stats_offset; // bytes into `dump`: 4 channels of {min key, max key, NaN count, infinity count}
    uint is_signed;    // integer textures: the format is signed
    uint slice_width;  // of one depth slice (the whole image for 2D textures)
    uint slice_height;
    uint depth;        // depth slices; the grid's cells past the last are not texels
};

ConstantBuffer<Params> p : register(b0);
#if defined(VOLUME_TEXTURE)
Texture3D<float4> source : register(t0);
#elif defined(INTEGER_TEXTURE)
Texture2DArray<uint4> source : register(t0);
#else
Texture2DArray<float4> source : register(t0);
#endif
RWByteAddressBuffer dump : register(u0);

// The depth slice a position in the image falls into (0 for 2D textures).
uint slice_at(uint2 xy) {
    return (xy.y / p.slice_height) * (p.width / p.slice_width) + xy.x / p.slice_width;
}

float4 load_texel(uint2 xy) {
#if defined(VOLUME_TEXTURE)
    uint z = slice_at(xy);
    return z < p.depth ? source.Load(int4(xy % uint2(p.slice_width, p.slice_height), z, 0)) : float4(0, 0, 0, 0);
#elif defined(INTEGER_TEXTURE)
    uint4 v = source.Load(int4(xy, 0, 0));
    return p.is_signed ? float4(asint(v)) : float4(v);
#else
    return source.Load(int4(xy, 0, 0));
#endif
}

// Keys whose unsigned order is the order of the floats they come from (finite values).
uint order_key(float f) {
    uint u = asuint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(8, 8, 1)]
void cs_thumbnail(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.thumb_width || id.y >= p.thumb_height)
        return;
    // The texel at the centre of the thumbnail texel's footprint.
    uint2 xy = uint2((id.x * 2 + 1) * p.width / (p.thumb_width * 2), (id.y * 2 + 1) * p.height / (p.thumb_height * 2));
    float4 v = load_texel(min(xy, uint2(p.width - 1, p.height - 1)));
    dump.Store4(p.thumb_offset + (id.y * p.thumb_width + id.x) * 16, asuint(v));
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(8, 8, 1)]
void cs_stats(uint3 id : SV_DispatchThreadID) {
    bool inside = id.x < p.width && id.y < p.height && slice_at(id.xy) < p.depth;
    float4 v = inside ? load_texel(id.xy) : float4(0, 0, 0, 0);
    [unroll]
    for (uint c = 0; c < 4; c++) {
        float f = v[c];
        bool nan = inside && isnan(f);
        bool inf = inside && isinf(f);
        bool finite = inside && !nan && !inf;
        uint lo = WaveActiveMin(finite ? order_key(f) : 0xffffffffu);
        uint hi = WaveActiveMax(finite ? order_key(f) : 0u);
        uint nans = WaveActiveCountBits(nan);
        uint infs = WaveActiveCountBits(inf);
        if (WaveIsFirstLane()) {
            uint at = p.stats_offset + c * 16;
            if (lo != 0xffffffffu)
                dump.InterlockedMin(at, lo);
            if (hi != 0u)
                dump.InterlockedMax(at + 4, hi);
            if (nans)
                dump.InterlockedAdd(at + 8, nans);
            if (infs)
                dump.InterlockedAdd(at + 12, infs);
        }
    }
}
