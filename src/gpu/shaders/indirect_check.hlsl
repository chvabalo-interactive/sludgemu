// Checks indirect records against desktop limits before ExecuteIndirect reads them (see
// gpu/indirect_check.h): copies up to `max_count` records (fewer when a count buffer says so) from the
// title's memory to a buffer of our own, records outside the limits zeroed, and counts what it zeroed.
// ExecuteIndirect then reads the copies and the count written here.
//
// Records whose work is empty (a zero count of indices, vertices, instances or groups) are written as
// all zeros, not counted: producers write them on purpose (culled work), but their other fields may be
// anything, and desktop hardware doesn't skip them the way console hardware does (a draw of no vertices
// and a billion instances outlives the GPU's timeout).
//
// One thread per record.

#define ROOT_SIGNATURE "RootConstants(num32BitConstants=6, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"

// Kinds, as IndirectCheckKind in gpu/indirect_check.h.
#define KIND_DRAW_INDEXED  0
#define KIND_DISPATCH      1
#define KIND_DISPATCH_MESH 2
#define KIND_DRAW          3

// INDIRECT_CHECK_MAX_VERTICES and INDIRECT_CHECK_MAX_DRAWN (gpu/indirect_check.h).
#define MAX_VERTICES (1u << 23)
#define MAX_DRAWN    (1u << 26)

// D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION, also the mesh dispatch limit per dimension.
#define MAX_GROUPS_PER_DIMENSION 65535

// Dispatches wider than that in X, which console hardware runs: on GPUs whose hardware runs them as well
// (WIDE_DISPATCH_X, see gpu_indirect_check_init) up to this many groups in all, past it treated as
// leftover data like any other record outside the limits.
#define MAX_WIDE_GROUPS (1u << 20)

struct Params {
    uint kind;
    uint stride;      // bytes from one source record to the next
    uint max_count;
    uint has_count;   // t1 holds the record count
    uint index_limit; // indexed draws: indices in the bound index buffer
    uint count_out;   // where the record count goes in `dst` (bytes)
};

ConstantBuffer<Params> p : register(b0);
ByteAddressBuffer src : register(t0);       // the first record
ByteAddressBuffer count_src : register(t1); // the record count (when has_count)
RWByteAddressBuffer dst : register(u0);     // records of 20 (indexed draws), 16 (draws) or 12 bytes, then the count
RWByteAddressBuffer zeroed : register(u1);  // records zeroed, a dword per kind

// Instances past what keeps the draw at most MAX_DRAWN vertices (of `count` per instance) are left out.
uint clamp_instances(uint count, uint instances) {
    return count == 0 || instances <= MAX_DRAWN / count ? instances : MAX_DRAWN / count;
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    uint count = p.max_count;
    if (p.has_count) {
        count = min(count_src.Load(0), count);
        if (i == 0)
            dst.Store(p.count_out, count);
    }
    if (i >= count)
        return;
    uint at = i * p.stride;
    if (p.kind == KIND_DRAW_INDEXED) {
        // Index count, instance count, first index, base vertex; first instance.
        uint4 r = src.Load4(at);
        uint first_instance = src.Load(at + 16);
        // Indices past the bound index buffer: the record isn't one the title meant (leftover data).
        bool work = r.x != 0 && r.y != 0;
        if (!work) {
            r = uint4(0, 0, 0, 0);
            first_instance = 0;
        } else if (r.z > p.index_limit || r.x > p.index_limit - r.z) {
            r = uint4(0, 0, 0, 0);
            first_instance = 0;
            zeroed.InterlockedAdd(KIND_DRAW_INDEXED * 4, 1);
        } else if (clamp_instances(r.x, r.y) != r.y) {
            r.y = clamp_instances(r.x, r.y);
            zeroed.InterlockedAdd(KIND_DRAW_INDEXED * 4, 1);
        }
        dst.Store4(i * 20, r);
        dst.Store(i * 20 + 16, first_instance);
        return;
    }
    if (p.kind == KIND_DRAW) {
        // Vertex count, instance count, first vertex, first instance.
        uint4 r = src.Load4(at);
        bool work = r.x != 0 && r.y != 0;
        if (!work) {
            r = uint4(0, 0, 0, 0);
        } else if (r.x >= MAX_VERTICES) {
            r = uint4(0, 0, 0, 0);
            zeroed.InterlockedAdd(KIND_DRAW * 4, 1);
        } else if (clamp_instances(r.x, r.y) != r.y) {
            r.y = clamp_instances(r.x, r.y);
            zeroed.InterlockedAdd(KIND_DRAW * 4, 1);
        }
        dst.Store4(i * 16, r);
        return;
    }
    uint3 g = src.Load3(at);
    // Console mesh dispatches are one row of groups (see list_dispatch_mesh): the hardware takes X alone,
    // and producers leave Y and Z as they like (0 among them).
    if (p.kind == KIND_DISPATCH_MESH)
        g.yz = uint2(1, 1);
    if (g.x == 0 || g.y == 0 || g.z == 0) {
        dst.Store3(i * 12, uint3(0, 0, 0));
        return;
    }
    bool outside = max(g.x, max(g.y, g.z)) > MAX_GROUPS_PER_DIMENSION;
#ifdef WIDE_DISPATCH_X
    // Y and Z within the limit keep y * z below 2^32.
    if (p.kind == KIND_DISPATCH && g.x > MAX_GROUPS_PER_DIMENSION && max(g.y, g.z) <= MAX_GROUPS_PER_DIMENSION)
        outside = g.x > MAX_WIDE_GROUPS || g.y * g.z > MAX_WIDE_GROUPS / g.x;
#endif
    if (outside) {
        g = uint3(0, 0, 0);
        zeroed.InterlockedAdd(p.kind * 4, 1);
    }
    dst.Store3(i * 12, g);
}
