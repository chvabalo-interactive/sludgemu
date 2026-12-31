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

#define ROOT_SIGNATURE "RootConstants(num32BitConstants=8, b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0), UAV(u1)"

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

// CheckRow in gpu/indirect_check.cpp; the offsets are bytes from where the views start.
struct Check {
    uint kind;
    uint stride; // bytes from one source record to the next
    uint max_count;
    uint index_limit; // indexed draws: indices in the bound index buffer; mesh dispatches: their slot
    uint records;     // the first record in `src`
    uint count;       // the record count in `count_src`, NO_COUNT for max_count records
    uint copies;      // the first copy in `dst`
    uint first;       // cs_batch: the record the row's group starts at
};

#define NO_COUNT 0xffffffff

ConstantBuffer<Check> one : register(b0);      // cs_main: the check
ByteAddressBuffer src : register(t0);          // the title's records
ByteAddressBuffer count_src : register(t1);    // the title's record counts
StructuredBuffer<Check> checks : register(t2); // cs_batch: a row per group
// Records of 20 (indexed draws), 16 (draws) or 12 bytes, then the count.
RWByteAddressBuffer dst : register(u0);
// Records zeroed, a dword per kind, then what mesh records hold in Y and Z, a dword of MESH_ bits per slot
// (INDIRECT_CHECK_MESH_SLOTS in gpu/indirect_check.cpp).
RWByteAddressBuffer zeroed : register(u1);

#define KINDS        4
#define MESH_AS_IS   1 // a record with 1 in both
#define MESH_IGNORED 2 // a record with anything else

// Instances past what keeps the draw at most MAX_DRAWN vertices (of `count` per instance) are left out.
uint clamp_instances(uint count, uint instances) {
    return count == 0 || instances <= MAX_DRAWN / count ? instances : MAX_DRAWN / count;
}

// Each group checks one row (one kind and mesh slot). Count only lanes
// taking this branch, including partial waves at the end of a counted row.
void note_zeroed(uint kind) {
    uint n = WaveActiveCountBits(true);
    if (WaveIsFirstLane())
        zeroed.InterlockedAdd(kind * 4, n);
}

void check(Check p, uint i) {
    uint bytes = p.kind == KIND_DRAW_INDEXED ? 20 : p.kind == KIND_DRAW ? 16 : 12;
    uint count = p.max_count;
    if (p.count != NO_COUNT) {
        count = min(count_src.Load(p.count), count);
        if (i == 0)
            dst.Store(p.copies + p.max_count * bytes, count);
    }
    if (i >= count)
        return;
    uint at = p.records + i * p.stride;
    uint to = p.copies + i * bytes;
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
            note_zeroed(KIND_DRAW_INDEXED);
        } else if (clamp_instances(r.x, r.y) != r.y) {
            r.y = clamp_instances(r.x, r.y);
            note_zeroed(KIND_DRAW_INDEXED);
        }
        dst.Store4(to, r);
        dst.Store(to + 16, first_instance);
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
            note_zeroed(KIND_DRAW);
        } else if (clamp_instances(r.x, r.y) != r.y) {
            r.y = clamp_instances(r.x, r.y);
            note_zeroed(KIND_DRAW);
        }
        dst.Store4(to, r);
        return;
    }
    uint3 g = src.Load3(at);
    // Console mesh dispatches are one row of groups (see list_dispatch_mesh): the hardware takes X alone,
    // and producers leave Y and Z as they like (0 among them).
    if (p.kind == KIND_DISPATCH_MESH) {
        if (g.x != 0) {
            uint note = all(g.yz == 1) ? MESH_AS_IS : MESH_IGNORED;
            uint notes = WaveActiveBitOr(note);
            if (WaveIsFirstLane())
                zeroed.InterlockedOr((KINDS + p.index_limit) * 4, notes);
        }
        // A single row within the dimension limit is also within the total limit.
        if (g.x > MAX_GROUPS_PER_DIMENSION) {
            g.x = 0;
            note_zeroed(KIND_DISPATCH_MESH);
        }
        dst.Store3(to, g.x ? uint3(g.x, 1, 1) : uint3(0, 0, 0));
        return;
    }
    if (g.x == 0 || g.y == 0 || g.z == 0) {
        dst.Store3(to, uint3(0, 0, 0));
        return;
    }
    bool outside = max(g.x, max(g.y, g.z)) > MAX_GROUPS_PER_DIMENSION;
#ifdef WIDE_DISPATCH_X
    // Y and Z within the limit keep y * z below 2^32.
    if (g.x > MAX_GROUPS_PER_DIMENSION && max(g.y, g.z) <= MAX_GROUPS_PER_DIMENSION)
        outside = g.x > MAX_WIDE_GROUPS || g.y * g.z > MAX_WIDE_GROUPS / g.x;
#endif
    // A record within the per-dimension limit in every dimension can still name an absurd total
    // (leftover data reads that way): past MAX_WIDE_GROUPS groups it is not work the title meant,
    // and running it as written outlives the GPU timeout like the billion-instance draw above.
    if (!outside && (uint64_t)g.x * g.y * g.z > MAX_WIDE_GROUPS)
        outside = true;
    if (outside) {
        g = uint3(0, 0, 0);
        note_zeroed(KIND_DISPATCH);
    }
    dst.Store3(to, g);
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_main(uint3 id : SV_DispatchThreadID) {
    check(one, id.x);
}

[RootSignature(ROOT_SIGNATURE)]
[numthreads(64, 1, 1)]
void cs_batch(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    Check c = checks[group.x];
    check(c, c.first + thread);
}
