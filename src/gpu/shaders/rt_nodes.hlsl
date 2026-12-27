// Stand-in console nodes in title structures' memory, which title code reads after its queries (see
// SHADER_RT_NODE_BYTES in shader/translate.h).
//
// cs_leaves: a bottom-level build's triangle nodes, from packed copies or bounded direct inputs, the geometry's
// dword of the structure's table and, for the build's first geometry, the zeroed header node. One thread per
// triangle.
//
// cs_copy: a copy of a structure's nodes to the title memory of a copy of the structure, 16 bytes per
// thread from 16-byte unit `first` on.

#define ROOT_SIGNATURE "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0)"

#define NODE_BYTES 64 // SHADER_RT_NODE_BYTES
#define LEAF_ORDER 1u // SHADER_RT_LEAF_ORDER

struct Params {
    uint count;    // triangles (cs_leaves) or 16-byte units (cs_copy)
    uint first;    // the node index of the geometry's first triangle (cs_copy: the first unit)
    uint geometry; // (geometry index << 8) | geometry flags
    uint options;  // RT_LEAF_* in rt_structures.h
};

ConstantBuffer<Params> p : register(b0);
ByteAddressBuffer vertices : register(t0); // cs_copy: the source nodes
ByteAddressBuffer indices : register(t1);
RWByteAddressBuffer nodes : register(u0); // the title structure's memory

uint3 position(uint base, uint i, uint options) {
    if (options & 24) {
        bool xyz = (options & 16) != 0;
        uint at = base + i * (xyz ? 8 : 4);
        uint xy = vertices.Load(at);
        uint z = 0;
        if (xyz)
            z = vertices.Load(at + 4);
        int3 s = int3(xy << 16, xy, z << 16) >> 16;
        return asuint(max(float3(s) / 32767.0, -1.0));
    }
    return vertices.Load3(base + i * 12);
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_leaves(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID) {
    uint t = id.x;
    uint4 a = uint4(p.count, p.first, p.geometry, p.options);
    uint base = 0, index_base = 0;
    bool batch = (p.options & 32) != 0;
    if (batch) {
        uint at = group.x * 28; // RtLeafRow
        a = indices.Load4(at);
        uint3 offsets = indices.Load3(at + 16);
        base = offsets.x;
        index_base = offsets.y;
        t = offsets.z + (id.x & 63);
    }
    if (t >= a.x)
        return;
    uint3 v = uint3(3 * t, 3 * t + 1, 3 * t + 2);
    if (a.w & 4) {
        uint2 pair = indices.Load2((t * 6) & ~3u);
        v = (t & 1) ? uint3(pair.x >> 16, pair.y & 65535, pair.y >> 16)
                    : uint3(pair.x & 65535, pair.x >> 16, pair.y & 65535);
    } else if (a.w & 1) {
        if (batch)
            v = vertices.Load3(index_base + t * 12);
        else
            v = indices.Load3(t * 12);
    }
    uint3 c = position(base, v.z, a.w);
    uint node = (a.y + t) * NODE_BYTES;
    nodes.Store3(node, position(base, v.x, a.w));
    nodes.Store3(node + 12, position(base, v.y, a.w));
    nodes.Store3(node + 24, c);
    nodes.Store3(node + 36, c);
    nodes.Store4(node + 48, uint4(a.z, t, t, LEAF_ORDER));
    if (t == 0) {
        nodes.Store(NODE_BYTES + (a.z >> 8) * 4, a.y);
        if (a.w & 2)
            for (uint h = 0; h < NODE_BYTES; h += 16)
                nodes.Store4(h, uint4(0, 0, 0, 0));
    }
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_copy(uint3 id : SV_DispatchThreadID) {
    uint i = p.first + id.x;
    if (id.x < p.count)
        nodes.Store4(i * 16, vertices.Load4(i * 16));
}
