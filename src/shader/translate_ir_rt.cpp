// Lifted ray queries (see translate_rt.h): each liftable traversal region becomes one desktop inline ray
// query at its header block, which then goes straight to where the region exits. The region's live-outs
// get what the console traversal leaves in them, from the desktop query's committed hit: the hit distance,
// barycentrics, hit kind and pointers to the hit's instance and triangle nodes, stand-ins builds write into
// the title structures' memory (see SHADER_RT_NODE_BYTES in shader/translate.h); where it misses they keep
// their values, as the console traversal leaves them.
//
// Regions with any-hit code of the title's in them (RtQuery::feed) keep their code: what the title does
// with a candidate triangle (decide whether it counts, keep hits of its own) runs as the console runs it.
// The desktop query takes every triangle as a candidate (RAY_FLAG_FORCE_NON_OPAQUE); a feeder in front of
// the header's code hands each candidate to the walk the way the console traversal reaches it: its instance
// node first (the walk moves the ray into the instance's space and notes the instance), then its triangle
// node, with the intersection results the hardware would give for it. Where the walk took the triangle (its
// committed distance changed), the desktop query commits it too, so that it reports nothing farther from
// then on. A lane whose query has no more candidates gets no node: the walk then pops its stack, which fed
// nodes leave empty, and ends by itself. So every walk runs at least once, as on console, and leaves in its
// registers what it leaves there (how many nodes it took, whether it gave up), also where it met nothing.
//
// Each desktop thread runs a console lane per half (two for wave64 programs on wave32 desktop waves), so
// each query has a desktop ray query object per half, allocated in the prologue (where it dominates every
// use) as DXIL requires. Regions are fed only with one lane per thread.

#include "shader/translate_ir_internal.h"
#include "shader/translate_rt.h"

// D3D12_RAY_FLAG values.
#define RAY_FLAG_FORCE_OPAQUE     0x1u
#define RAY_FLAG_FORCE_NON_OPAQUE 0x2u

// DXIL's COMMITTED_STATUS: COMMITTED_TRIANGLE_HIT; CANDIDATE_TYPE: CANDIDATE_NON_OPAQUE_TRIANGLE.
#define COMMITTED_TRIANGLE_HIT 1u
#define CANDIDATE_TRIANGLE     0u

// The stand-in instance node's dword holding the hit group contribution and, in its top byte, the
// instance flags (D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE: 0x2).
#define INSTANCE_FLAGS_OFFSET 52u
#define INSTANCE_FLAG_CCW     0x2u

// Programs past this many blocks may be built flat (translate_ir.cpp), which fed regions can't be.
#define FEED_MAX_BLOCKS 8192u

static bool query_lifted(const IrTranslator& x, u32 q) {
    const RtAnalysis* rt = x.t.rt;
    return rt && q < rt->query_count && !rt->queries[q].failure[0] && rt->queries[q].loop != ~0u;
}

void ti_rt_redirect(IrTranslator& x) {
    const RtAnalysis* rt = x.t.rt;
    if (!rt)
        return;
    Program& p = x.t.program;
    for (u32 q = 0; q < rt->query_count; q++) {
        x.rt_feeds[q] = false;
        if (!query_lifted(x, q))
            continue;
        const RtQuery& query = rt->queries[q];
        Block& header = p.blocks[query.header];
        x.rt_feeds[q] = query.feed && x.t.lanes == 1 && p.block_count <= FEED_MAX_BLOCKS;
        if (x.rt_feeds[q])
            continue;
        header.next[0] = (s32)query.exit;
        header.next[1] = -1;
    }
}

void ti_rt_cap_feeds(IrTranslator& x) {
    const RtAnalysis* rt = x.t.rt;
    for (u32 q = 0; rt && q < rt->query_count; q++)
        if (x.rt_feeds[q])
            x.loop_cap[rt->queries[q].header] = SHADER_LOOP_CAP_COMPUTE;
}

bool ti_rt_lifted_header(const IrTranslator& x, u32 block, u32* query) {
    const RtAnalysis* rt = x.t.rt;
    if (!rt)
        return false;
    for (u32 q = 0; q < rt->query_count; q++)
        if (query_lifted(x, q) && rt->queries[q].header == block) {
            *query = q;
            return true;
        }
    return false;
}

static void feed_variables(IrTranslator& x, TiFeed& f) {
    IrModule* m = x.m;
    f.active = ir_var(m, IR_I1);
    f.phase = ir_var(m, IR_I32);
    f.was_triangle = ir_var(m, IR_I1);
    f.t_before = ir_var(m, IR_I32);
    f.triangle = ir_var(m, IR_I32);
    for (u32 k = 0; k < 4; k++) {
        f.results[k] = ir_var(m, IR_I32);
        f.fed_results[k] = ir_var(m, IR_I32);
    }
    for (u32 k = 0; k < 2; k++)
        f.base[k] = ir_var(m, IR_I32);
    for (u32 k = 0; k < 9; k++)
        f.ray[k] = ir_var(m, IR_I32);
    f.tlas = ir_var(m, IR_I32);
    // Nothing reads them unwritten.
    ir_var_write(m, f.active, x.kbool(false));
    ir_var_write(m, f.phase, x.k(0));
    ir_var_write(m, f.was_triangle, x.kbool(false));
    ir_var_write(m, f.t_before, x.k(0));
    ir_var_write(m, f.triangle, x.k(0));
    for (u32 k = 0; k < 4; k++) {
        ir_var_write(m, f.results[k], x.k(BVH_INVALID_NODE));
        ir_var_write(m, f.fed_results[k], x.k(BVH_INVALID_NODE));
    }
    for (u32 k = 0; k < 2; k++)
        ir_var_write(m, f.base[k], x.k(0));
    for (u32 k = 0; k < 9; k++)
        ir_var_write(m, f.ray[k], x.k(0));
    ir_var_write(m, f.tlas, x.k(0));
}

void ti_rt_prologue(IrTranslator& x) {
    const RtAnalysis* rt = x.t.rt;
    if (!rt)
        return;
    for (u32 q = 0; q < rt->query_count; q++) {
        if (!query_lifted(x, q))
            continue;
        // Fed regions decide what counts themselves; the others' any-hit code isn't run: every triangle
        // counts as opaque.
        u32 flags = x.rt_feeds[q] ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_FORCE_OPAQUE;
        for (u32 h = 0; h < x.t.lanes; h++)
            x.rt_query[q][h] = x.dx(DXOP_AllocateRayQuery, IR_VOID, x.k(flags));
        if (x.rt_feeds[q])
            feed_variables(x, x.rt_feed[q]);
    }
}

// A register read where the region starts (RegSet numbering), as a value of the half being emitted.
static IrVal input_value(IrTranslator& x, u32 reg) {
    return reg >= REG_VGPR(0) ? ti_vgpr_data(x, reg - REG_VGPR(0)) : ti_sgpr_data(x, reg);
}

static IrVal as_float(IrTranslator& x, IrVal v) {
    return ir_cast(x.m, IR_BITCAST, IR_F32, v);
}

static IrVal as_bits(IrTranslator& x, IrVal f) {
    return ir_cast(x.m, IR_BITCAST, IR_I32, f);
}

// The heap slot of the desktop structure the title's structure at address >> 8 `key` names (see
// SHADER_RT_TABLE_OFFSET): the first of the probed entries holding the key, else the empty structure's.
static IrVal structure_slot(IrTranslator& x, IrVal key) {
    IrVal view = x.k(SHADER_RT_EMPTY_VIEW);
    IrVal start = x.lshri(x.mul(key, x.k(SHADER_DIRECTORY_MISS_HASH)), 32 - SHADER_RT_TABLE_BITS);
    // Each aligned entry holds the key and view together. Select in reverse probe order so the first
    // match wins without carrying a separate "found" predicate through the probes.
    for (u32 p = SHADER_RT_PROBES; p-- > 0;) {
        IrVal entry = x.band(x.add(start, x.k(p)), x.k(SHADER_RT_TABLE_ENTRIES - 1));
        IrVal at = x.add(x.k(SHADER_RT_TABLE_OFFSET), x.shli(entry, 3));
        IrVal pair = ti_directory_raw(x, at, 3);
        view = x.sel(x.eq(ir_extract(x.m, pair, 0), key), ir_extract(x.m, pair, 1), view);
    }
    // Directory dword 0: the heap slot of view 0.
    return x.add(ti_directory_dword(x, x.k(0)), view);
}

static DxilResource structure_shape() {
    DxilResource r = {};
    r.resource_class = DXIL_CLASS_SRV;
    r.kind = DXIL_KIND_RT_ACCELERATION_STRUCTURE;
    return r;
}

// Starts the desktop query of the half being emitted with the ray and structure the region starts with.
static void trace(IrTranslator& x, const RtQuery& q, IrVal rq) {
    IrVal origin[3], direction[3];
    for (u32 k = 0; k < 3; k++) {
        origin[k] = as_float(x, input_value(x, q.origin[k]));
        direction[k] = as_float(x, input_value(x, q.direction[k]));
    }
    IrVal tmax = as_float(x, input_value(x, q.tmax));
    IrVal tmin =
        q.tmin_reg != 0xFFFF ? as_float(x, input_value(x, q.tmin_reg)) : ir_const_f32(x.m, q.tmin_value);
    IrVal mask = q.mask_reg != 0xFFFF ? x.band(input_value(x, q.mask_reg), x.k(0xFF)) : x.k(q.mask_value);
    IrVal structure = ti_heap_handle(x, structure_slot(x, input_value(x, q.tlas)), structure_shape(), true);
    IrVal args[12] = {rq,        structure, x.k(0),       mask,         origin[0],    origin[1],
                      origin[2], tmin,      direction[0], direction[1], direction[2], tmax};
    ir_dxop(x.m, DXOP_RayQuery_TraceRayInline, IR_VOID, args, 12);
}

// The 64-bit title address (lo, hi) of byte `offset` from address >> 8 `key`.
static void key_address(IrTranslator& x, IrVal key, IrVal offset, IrVal* lo, IrVal* hi) {
    IrVal base = x.shli(key, 8);
    *lo = x.add(base, offset);
    *hi = x.add(x.lshri(key, 24), x.bool32(x.icmp(IR_ICMP_ULT, *lo, base)));
}

// The node pointer of a hit's triangle (see SHADER_RT_NODE_BYTES): the bottom-level structure's nodes'
// address >> 8 is in the instance's InstanceID (bits 0-23) and hit group contribution (the rest); its
// geometry's first triangle node is in the structure's table, then the primitive's. `record`: the lanes
// whose read counts.
static IrVal triangle_pointer(IrTranslator& x, IrVal id, IrVal contribution, IrVal geometry, IrVal primitive,
                              IrVal record) {
    IrVal key = x.bor(x.band(id, x.k(0xFFFFFFu)), x.shli(contribution, 24));
    IrVal lo, hi, first;
    key_address(x, key, x.add(x.shli(geometry, 2), x.k(SHADER_RT_NODE_BYTES)), &lo, &hi);
    ti_directory_load(x, lo, hi, 1, record, &first);
    return x.shli(x.add(first, primitive), 3);
}

// Instance i's node pointer: the (i + 1)th of SHADER_RT_INSTANCE_NODE_BYTES (pointer units: 8 bytes).
static IrVal instance_pointer(IrTranslator& x, IrVal index) {
    return x.bor(x.shli(x.add(index, x.k(1)), 4), x.k(SHADER_RT_INSTANCE_TYPE));
}

// What a candidate is, read where there is one.
enum CandidateValue {
    C_TYPE,
    C_T,
    C_I,
    C_J,
    C_FRONT,
    C_INDEX,
    C_ID,
    C_CONTRIBUTION,
    C_GEOMETRY,
    C_PRIMITIVE,
    C_COUNT
};

// A fed region's feeder (see the top): on entering the region, notes where the walk starts from and starts
// the desktop query; then, per lane still walking, commits the triangle the walk took, and writes the node
// it visits next: the pending candidate's triangle node, the next candidate's instance node, or none.
static void emit_feeder(IrTranslator& x, u32 index) {
    IrModule* m = x.m;
    const RtQuery& q = x.t.rt->queries[index];
    TiFeed& f = x.rt_feed[index];
    IrVal rq = x.rt_query[index][0];
    IrVal live = ti_exec_cond(x);
    IrVal entering = x.eq(ir_var_read(m, x.loop_counter[q.header]), x.k(0));
    // Entering: the lanes EXEC holds run a query; the walk's base and ray as they start, for instance nodes.
    IrVal active = x.land(live, x.lor(entering, ir_var_read(m, f.active)));
    for (u32 k = 0; k < 2; k++) {
        IrVal now = ti_vgpr(x, q.feed_base - REG_VGPR(0) + k);
        ir_var_write(m, f.base[k], x.sel(entering, now, ir_var_read(m, f.base[k])));
    }
    for (u32 k = 0; k < 9; k++) {
        IrVal now = ti_vgpr(x, q.feed_ray[k] - REG_VGPR(0));
        ir_var_write(m, f.ray[k], x.sel(entering, now, ir_var_read(m, f.ray[k])));
    }
    ir_var_write(m, f.tlas, x.sel(entering, input_value(x, q.tlas), ir_var_read(m, f.tlas)));
    IrVal phase = x.sel(entering, x.k(0), ir_var_read(m, f.phase));
    IrVal was_triangle = x.land(x.lnot(entering), ir_var_read(m, f.was_triangle));
    ti_begin_guard(x, x.land(entering, live));
    trace(x, q, rq);
    ti_end_guard(x);
    // The walk took the triangle fed last: its committed distance changed.
    IrVal t_now = ti_vgpr(x, q.feed_tmax - REG_VGPR(0));
    IrVal took = x.land(x.land(active, was_triangle), x.ne(t_now, ir_var_read(m, f.t_before)));
    ti_begin_guard(x, took);
    x.dx(DXOP_RayQuery_CommitNonOpaqueTriangleHit, IR_VOID, rq);
    ti_end_guard(x);
    // The next node: the pending triangle, or a new candidate's instance.
    IrVal triangle_next = x.land(active, x.eq(phase, x.k(1)));
    IrVal proceed = x.land(active, x.eq(phase, x.k(0)));
    IrVar got = ir_var(m, IR_I1);
    ir_var_write(m, got, x.kbool(false));
    ti_begin_guard(x, proceed);
    ir_var_write(m, got, x.dx(DXOP_RayQuery_Proceed, IR_I1, rq));
    ti_end_guard(x);
    IrVal any_candidate = ir_var_read(m, got);
    IrVar c[C_COUNT];
    for (u32 k = 0; k < C_COUNT; k++) {
        c[k] = ir_var(m, IR_I32);
        ir_var_write(m, c[k], x.k(k == C_TYPE ? ~0u : 0u));
    }
    ti_begin_guard(x, any_candidate);
    ir_var_write(m, c[C_TYPE], x.dx(DXOP_RayQuery_CandidateType, IR_I32, rq));
    ir_var_write(m, c[C_T], as_bits(x, x.dx(DXOP_RayQuery_CandidateTriangleRayT, IR_F32, rq)));
    for (u32 k = 0; k < 2; k++)
        ir_var_write(
            m, c[C_I + k],
            as_bits(x, x.dx(DXOP_RayQuery_CandidateTriangleBarycentrics, IR_F32, rq, ir_const_i8(m, k))));
    ir_var_write(m, c[C_FRONT], x.bool32(x.dx(DXOP_RayQuery_CandidateTriangleFrontFace, IR_I1, rq)));
    ir_var_write(m, c[C_INDEX], x.dx(DXOP_RayQuery_CandidateInstanceIndex, IR_I32, rq));
    ir_var_write(m, c[C_ID], x.dx(DXOP_RayQuery_CandidateInstanceID, IR_I32, rq));
    ir_var_write(m, c[C_CONTRIBUTION],
                 x.dx(DXOP_RayQuery_CandidateInstanceContributionToHitGroupIndex, IR_I32, rq));
    ir_var_write(m, c[C_GEOMETRY], x.dx(DXOP_RayQuery_CandidateGeometryIndex, IR_I32, rq));
    ir_var_write(m, c[C_PRIMITIVE], x.dx(DXOP_RayQuery_CandidatePrimitiveIndex, IR_I32, rq));
    ti_end_guard(x);
    IrVal cv[C_COUNT];
    for (u32 k = 0; k < C_COUNT; k++)
        cv[k] = ir_var_read(m, c[k]);
    // (Procedural candidates have no stand-in nodes: the query goes on past them.)
    IrVal candidate = x.land(any_candidate, x.eq(cv[C_TYPE], x.k(CANDIDATE_TRIANGLE)));
    IrVal triangle =
        triangle_pointer(x, cv[C_ID], cv[C_CONTRIBUTION], cv[C_GEOMETRY], cv[C_PRIMITIVE], candidate);
    // The hardware's results for the triangle: t and the barycentrics as numerators over a denominator,
    // whose sign is the triangle's winding as the ray sees it in the instance's space: what the walk takes
    // for a front face before the instance's counterclockwise flag turns it around (the desktop's front
    // face has the flag applied already).
    IrVal flags_lo, flags_hi, flags;
    IrVal flags_offset = x.add(x.shli(x.add(cv[C_INDEX], x.k(1)), 7), x.k(INSTANCE_FLAGS_OFFSET));
    key_address(x, ir_var_read(m, f.tlas), flags_offset, &flags_lo, &flags_hi);
    ti_directory_load(x, flags_lo, flags_hi, 1, candidate, &flags);
    IrVal ccw = x.nonzero(x.band(x.lshri(flags, 24), x.k(INSTANCE_FLAG_CCW)));
    IrVal winding = x.ne(x.nonzero(cv[C_FRONT]), ccw);
    IrVal sign = x.sel(winding, x.kf(1.0f), x.kf(-1.0f));
    IrVal results[4] = {
        as_bits(x, x.fmul(as_float(x, cv[C_T]), sign)),
        as_bits(x, sign),
        as_bits(x, x.fmul(as_float(x, cv[C_I]), sign)),
        as_bits(x, x.fmul(as_float(x, cv[C_J]), sign)),
    };
    // A lane without a candidate is done; one with a procedural candidate goes on, past a box that holds
    // nothing.
    IrVal instance = candidate;
    IrVal next = x.sel(any_candidate, x.k(SHADER_RT_ROOT_POINTER), x.k(BVH_INVALID_NODE));
    next = x.sel(instance, instance_pointer(x, cv[C_INDEX]), next);
    next = x.sel(triangle_next, ir_var_read(m, f.triangle), next);
    for (u32 k = 0; k < 4; k++) {
        IrVal pending = ir_var_read(m, f.results[k]);
        ir_var_write(m, f.fed_results[k], x.sel(triangle_next, pending, x.k(BVH_INVALID_NODE)));
        ir_var_write(m, f.results[k], x.sel(instance, results[k], pending));
    }
    ir_var_write(m, f.triangle, x.sel(instance, triangle, ir_var_read(m, f.triangle)));
    ir_var_write(m, f.phase, x.sel(instance, x.k(1), x.sel(triangle_next, x.k(0), phase)));
    ir_var_write(m, f.was_triangle, triangle_next);
    ir_var_write(m, f.t_before, x.sel(triangle_next, t_now, ir_var_read(m, f.t_before)));
    ir_var_write(m, f.active, x.lor(triangle_next, any_candidate));
    // An instance node starts from the walk's base and ray as they were.
    u32 node = q.feed_node - REG_VGPR(0);
    ir_var_write(m, x.vgpr_var[node][0], x.sel(live, next, ti_vgpr(x, node)));
    for (u32 k = 0; k < 2; k++) {
        u32 reg = q.feed_base - REG_VGPR(0) + k;
        ir_var_write(m, x.vgpr_var[reg][0], x.sel(instance, ir_var_read(m, f.base[k]), ti_vgpr(x, reg)));
    }
    for (u32 k = 0; k < 9; k++) {
        u32 reg = q.feed_ray[k] - REG_VGPR(0);
        ir_var_write(m, x.vgpr_var[reg][0], x.sel(instance, ir_var_read(m, f.ray[k]), ti_vgpr(x, reg)));
    }
}

bool ti_rt_fed_intersection(IrTranslator& x, const RdnaInst& in) {
    const RtAnalysis* rt = x.t.rt;
    u32 at = (u32)(&in - x.t.program.insts);
    for (u32 q = 0; rt && q < rt->query_count; q++) {
        if (!x.rt_feeds[q] || rt->queries[q].ix[0] != at)
            continue;
        if (!check_intersection_form(x.t, in))
            return true;
        for (u32 k = 0; k < 4; k++)
            ti_write_vgpr(x, in, in.dst[0].reg + k, ir_var_read(x.m, x.rt_feed[q].fed_results[k]));
        return true;
    }
    return false;
}

void ti_rt_emit(IrTranslator& x, u32 index) {
    Translator& t = x.t;
    const RtQuery& q = t.rt->queries[index];
    t.tags = t.block_entry[q.header];
    x.block = q.header;
    x.lazy_count = 0;
    x.lazy_vgpr_ok = false;
    if (x.rt_feeds[index]) {
        t.half = 0;
        emit_feeder(x, index);
        return;
    }
    for (u32 h = 0; h < t.lanes && !t.failed; h++) {
        t.half = h;
        IrVal live = ti_exec_cond(x);
        // Old values of the outputs, for the lanes that miss.
        IrVal old[RT_MAX_OUTPUTS];
        for (u32 o = 0; o < q.output_count; o++)
            old[o] = q.outputs[o].kind == RT_OUT_KEEP ? IR_NONE : ti_vgpr(x, q.outputs[o].reg - REG_VGPR(0));
        // What leaf pointers are made of: the instance's InstanceID and hit group contribution, the
        // geometry and the primitive.
        bool leaf = false;
        for (u32 o = 0; o < q.output_count; o++)
            leaf |= q.outputs[o].kind == RT_OUT_LEAF;
        IrVar leaf_id = IR_NONE, leaf_contribution = IR_NONE, leaf_geometry = IR_NONE,
              leaf_primitive = IR_NONE;
        if (leaf) {
            leaf_id = ir_var(x.m, IR_I32);
            leaf_contribution = ir_var(x.m, IR_I32);
            leaf_geometry = ir_var(x.m, IR_I32);
            leaf_primitive = ir_var(x.m, IR_I32);
            ir_var_write(x.m, leaf_id, x.k(0));
            ir_var_write(x.m, leaf_contribution, x.k(0));
            ir_var_write(x.m, leaf_geometry, x.k(0));
            ir_var_write(x.m, leaf_primitive, x.k(0));
        }
        // The query, for the lanes that run it; then what it committed, read only where it committed a
        // triangle (committed hit data is undefined otherwise, and drivers may read through null records).
        IrVar committed = ir_var(x.m, IR_I32);
        ir_var_write(x.m, committed, x.k(0));
        ti_begin_guard(x, live);
        IrVal rq = x.rt_query[index][h];
        trace(x, q, rq);
        x.dx(DXOP_RayQuery_Proceed, IR_I1, rq);
        ir_var_write(
            x.m, committed,
            x.bool32(x.eq(x.dx(DXOP_RayQuery_CommittedStatus, IR_I32, rq), x.k(COMMITTED_TRIANGLE_HIT))));
        ti_end_guard(x);
        IrVal hit = x.ne(ir_var_read(x.m, committed), x.k(0));
        ti_begin_guard(x, hit);
        for (u32 o = 0; o < q.output_count; o++) {
            const RtOutput& out = q.outputs[o];
            IrVal v = IR_NONE;
            switch (out.kind) {
            case RT_OUT_KEEP:
            case RT_OUT_LEAF: // after the guard
                continue;
            case RT_OUT_T:
                v = as_bits(x, x.dx(DXOP_RayQuery_CommittedRayT, IR_F32, rq));
                break;
            case RT_OUT_INSTANCE:
                v = instance_pointer(x, x.dx(DXOP_RayQuery_CommittedInstanceIndex, IR_I32, rq));
                break;
            case RT_OUT_BARY_I:
            case RT_OUT_BARY_J:
                v = as_bits(x, x.dx(DXOP_RayQuery_CommittedTriangleBarycentrics, IR_F32, rq,
                                    ir_const_i8(x.m, out.kind == RT_OUT_BARY_J ? 1 : 0)));
                break;
            case RT_OUT_HIT_KIND:
                v = x.sel(x.dx(DXOP_RayQuery_CommittedTriangleFrontFace, IR_I1, rq), x.k(0xFE), x.k(0xFF));
                break;
            }
            ir_var_write(x.m, x.vgpr_var[out.reg - REG_VGPR(0)][t.lanes == 2 ? h : 0], v);
        }
        if (leaf) {
            ir_var_write(x.m, leaf_id, x.dx(DXOP_RayQuery_CommittedInstanceID, IR_I32, rq));
            ir_var_write(x.m, leaf_contribution,
                         x.dx(DXOP_RayQuery_CommittedInstanceContributionToHitGroupIndex, IR_I32, rq));
            ir_var_write(x.m, leaf_geometry, x.dx(DXOP_RayQuery_CommittedGeometryIndex, IR_I32, rq));
            ir_var_write(x.m, leaf_primitive, x.dx(DXOP_RayQuery_CommittedPrimitiveIndex, IR_I32, rq));
        }
        ti_end_guard(x);
        if (leaf) {
            IrVal pointer =
                triangle_pointer(x, ir_var_read(x.m, leaf_id), ir_var_read(x.m, leaf_contribution),
                                 ir_var_read(x.m, leaf_geometry), ir_var_read(x.m, leaf_primitive), hit);
            for (u32 o = 0; o < q.output_count; o++)
                if (q.outputs[o].kind == RT_OUT_LEAF)
                    ir_var_write(x.m, x.vgpr_var[q.outputs[o].reg - REG_VGPR(0)][t.lanes == 2 ? h : 0],
                                 x.sel(hit, pointer, old[o]));
        }
    }
    t.half = 0;
}
