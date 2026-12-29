// Copies a bottom-level build's index buffer from title memory as 32-bit indices for the desktop build (see
// gpu/rt_structures.h). A triangle with an index at or past the vertex count becomes (0, 0, 0): a degenerate
// triangle, which no ray hits. DXR leaves such indices undefined (desktop GPUs may read past the vertex
// buffer and fault); console builders take them.
//
// Besides plain 16- and 32-bit indices, the console builder takes clustered ones (KIND_CLUSTERS, see
// RtIndexKind in gpu/rt_structures.h):
//   header      dword 0: cluster count in bits 0-16; dword 1: triangle count; dword 2: index list length
//   clusters    16 bytes each, from byte 12: where the cluster's part of the index list starts (in indices),
//               bits 0-15 from dword 1 and bit 16 from bit 14 of dword 0
//   triangles   a dword each, after the clusters: the cluster in bits 21-31, and three 7-bit positions in
//               the cluster's part of the index list (bits 0-6, 7-13, 14-20), the triangle's corners in order
//   index list  16-bit vertex indices, after the triangles
// Flipped clustered triangles have their first and last corners swapped.
//
// One thread per triangle.

#define ROOT_SIGNATURE "RootConstants(num32BitConstants=5, b0), SRV(t0), UAV(u0), SRV(t1)"

// Kinds, as RtIndexKind in gpu/rt_structures.h.
#define KIND_16       0
#define KIND_32       1
#define KIND_CLUSTERS 2

struct Params {
    uint triangles;
    uint vertices;
    uint kind;
    uint bias; // bytes from the source view's start to the first index (16-bit indices may start mid-dword)
    uint flip; // clustered triangles: first and last corners swapped
};

ConstantBuffer<Params> args : register(b0);
ByteAddressBuffer rows : register(t1); // RtIndexRow per group when args.triangles == 0
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);

// The 16 bits at byte `at` (2-byte aligned).
uint read_16(uint at) {
    uint word = src.Load(at & ~3u);
    return (at & 2) ? word >> 16 : word & 0xFFFFu;
}

uint read_index(Params p, uint i) {
    if (p.kind == KIND_32)
        return src.Load(p.bias + i * 4);
    return read_16(p.bias + i * 2);
}

uint3 clustered_triangle(Params p, uint t) {
    uint base = p.bias & ~3u;
    uint2 header = src.Load2(base);
    uint triangles_at = base + 12 + (header.x & 0x1FFFFu) * 16;
    uint list_at = triangles_at + header.y * 4;
    uint corners = src.Load(triangles_at + t * 4);
    uint2 cluster = src.Load2(base + 12 + (corners >> 21) * 16);
    uint first = (cluster.y & 0xFFFFu) | ((cluster.x << 2) & 0x10000u);
    uint at = list_at + first * 2;
    uint3 v = uint3(read_16(at + (corners & 0x7Fu) * 2), read_16(at + ((corners >> 7) & 0x7Fu) * 2),
                    read_16(at + ((corners >> 14) & 0x7Fu) * 2));
    return p.flip ? v.zyx : v;
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_main(uint3 id : SV_DispatchThreadID) {
    Params p = {args.triangles, args.vertices, args.kind, args.bias, args.flip};
    uint t = id.x, output = 0;
    if (!args.triangles) {
        uint at = (t / 64) * 28;
        uint4 a = rows.Load4(at);
        uint3 b = rows.Load3(at + 16);
        p.triangles = a.x;
        p.vertices = a.y;
        p.kind = a.z;
        p.bias = a.w;
        p.flip = b.x;
        output = b.y;
        t = b.z + (t % 64);
    }
    if (t >= p.triangles)
        return;
    uint3 v = p.kind == KIND_CLUSTERS
                  ? clustered_triangle(p, t)
                  : uint3(read_index(p, t * 3), read_index(p, t * 3 + 1), read_index(p, t * 3 + 2));
    if (any(v >= p.vertices))
        v = uint3(0, 0, 0);
    dst.Store3(output + t * 12, v);
}
