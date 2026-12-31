// Mesh shaders through the IR front end: the outputs, the prologue's mesh part and the exports. They mirror
// write_mesh_head, emit_mesh_export, emit_vertex_export and the Output declarations of translate_emit.cpp.
//
// - The vertex outputs are the ones the HLSL front end declares, in its order: SV_Position, the clip
//   distance arrays, the cull distance arrays, then P<i> for each exported parameter. The pixel shader of a
//   pipeline may come from either path, and desktop stages link by register as well as by semantic, so the
//   elements sit where DXC places that declaration (ti_mesh_outputs). They are known before building
//   (each StoreVertexOutput names its element), from the exports of the blocks that are reached.
// - The group declares the most outputs up front (SetMeshOutputCounts first in the prologue); a thread
//   writes the vertex and primitive of its console lanes' index in the group; every primitive starts
//   degenerate, until the thread of its index exports it.

#include <string.h>

#include "common/log.h"
#include "shader/console_pipeline.h"
#include "shader/translate_ir_internal.h"

#define NO_OUTPUT 0xFF

// --- outputs -----------------------------------------------------------------------------------------

// A position export after pos0 (`pos` 1..4): which distance arrays it writes (export_distances' choice of
// components, without its failures, which emission reports).
static void scan_distances(const ShaderInfo& info, u32 pos, bool* clip, bool* cull) {
    u32 cntl = info.vs_out_cntl;
    PositionSlot slot = position_slot(cntl, pos);
    if (slot != POSITION_SLOT_DISTANCES_0 && slot != POSITION_SLOT_DISTANCES_4)
        return;
    u32 base = slot == POSITION_SLOT_DISTANCES_0 ? 0 : 4;
    DistanceArray arrays[2] = {distance_array(clip_distance_mask(cntl)),
                               distance_array(cull_distance_mask(cntl))};
    for (u32 i = 0; i < 4; i++) {
        u32 d = base + i;
        if (d >= arrays[0].first && d < arrays[0].first + arrays[0].count)
            *clip = true;
        if (d >= arrays[1].first && d < arrays[1].first + arrays[1].count)
            *cull = true;
    }
}

// Places a `cols`-wide element as DXC's prefix-stable packing does for these elements: the first row from
// `first_row` on with room after the elements already in it (rows fill from column 0), else a new row.
static void place(u8* row_used, u32* rows, u32 first_row, u32 cols, DxilSigElement* e) {
    u32 r = first_row;
    while (r < *rows && row_used[r] + cols > 4)
        r++;
    if (r == *rows)
        row_used[(*rows)++] = 0;
    e->start_row = (u8)r;
    e->start_col = row_used[r];
    row_used[r] = (u8)(row_used[r] + cols);
}

static DxilSigElement* add_output(IrTranslator& x, u8* id, const char* name, u32 index, DxilSemanticKind kind,
                                  DxilInterpolation interpolation, u32 cols) {
    IrShaderDesc& d = *x.desc;
    *id = (u8)d.desc.outputs.count;
    DxilSigElement& e = d.outputs[d.desc.outputs.count++];
    e = {name, index, kind, DXIL_COMP_F32, interpolation, 1, (u8)cols, 0, 0, 0};
    return &e;
}

void ti_mesh_outputs(IrTranslator& x) {
    const Translator& t = x.t;
    const ShaderInfo& info = *t.info;
    const Program& p = t.program;
    x.mesh_out_position = NO_OUTPUT;
    memset(x.mesh_out_clip, NO_OUTPUT, sizeof(x.mesh_out_clip));
    memset(x.mesh_out_cull, NO_OUTPUT, sizeof(x.mesh_out_cull));
    memset(x.mesh_out_param, NO_OUTPUT, sizeof(x.mesh_out_param));
    // What the HLSL front end declares: clip (cull) distances if any export writes one, the parameters
    // exported (and where flat_remap copies them).
    bool clip = false, cull = false;
    u32 params = 0;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& in = p.insts[i];
            if (in.enc != ENC_EXP)
                continue;
            u32 target = in.exp.target;
            if (target > EXP_POS0 && target < EXP_POS0 + 5) {
                scan_distances(info, target - EXP_POS0, &clip, &cull);
            } else if (target >= EXP_PARAM0 && target - EXP_PARAM0 < 32) {
                u32 n = target - EXP_PARAM0;
                params |= 1u << n;
                if (info.flat_remap[n] && info.flat_remap[n] - 1u < 32)
                    params |= 1u << (info.flat_remap[n] - 1u);
            }
        }
    }
    // SV_Position fills row 0; the parameters take a row each after it (exported ones whole, or what a
    // linked pipeline's pixel shader reads: ShaderInfo::mesh_param_link); clip and cull distances pack into
    // rows after the parameters (they may share rows with each other) so P0..Pn align with PS inputs.
    x.desc->desc.outputs = {x.desc->outputs, 0};
    u8 row_used[IR_SHADER_MAX_ELEMENTS] = {};
    u32 rows = 0;
    DxilSigElement* e = add_output(x, &x.mesh_out_position, "SV_Position", 0, DXIL_SEM_POSITION,
                                   DXIL_INTERP_LINEAR_NOPERSPECTIVE, 4);
    place(row_used, &rows, 0, 4, e);
    bool linked = mesh_params_linked(info);
    for (u32 i = 0; i < 32; i++) {
        u32 cols = linked ? info.mesh_param_link[i] - 1u : params & (1u << i) ? 4 : 0;
        if (cols > 4) {
            translator_fail(x.t, "invalid mesh parameter width for P%u", i);
            return;
        }
        if (!cols)
            continue;
        e = add_output(x, &x.mesh_out_param[i], "P", i, DXIL_SEM_ARBITRARY, DXIL_INTERP_LINEAR, cols);
        place(row_used, &rows, rows, cols, e);
    }
    u32 dist_from = rows;
    for (u32 kind = 0; kind < 2; kind++) {
        bool declared = kind == 0 ? clip : cull;
        if (!declared)
            continue;
        u32 n = distance_array(kind == 0 ? clip_distance_mask(info.vs_out_cntl)
                                         : cull_distance_mask(info.vs_out_cntl))
                    .count;
        u8* ids = kind == 0 ? x.mesh_out_clip : x.mesh_out_cull;
        const char* name = kind == 0 ? "SV_ClipDistance" : "SV_CullDistance";
        DxilSemanticKind sem = kind == 0 ? DXIL_SEM_CLIP_DISTANCE : DXIL_SEM_CULL_DISTANCE;
        for (u32 a = 0; a < 2 && a * 4 < n; a++) {
            u32 cols = n - a * 4 > 4 ? 4 : n - a * 4;
            e = add_output(x, &ids[a], name, a, sem, DXIL_INTERP_LINEAR, cols);
            place(row_used, &rows, dist_from, cols, e);
        }
    }
}

// --- the prologue ------------------------------------------------------------------------------------

// A degenerate primitive in slot `index` (every index 0, as the HLSL writes uint3(0u, 0u, 0u)).
static void emit_degenerate(IrTranslator& x, IrVal index) {
    IrVal args[4] = {index, x.k(0), x.k(0), x.k(0)};
    ir_dxop(x.m, DXOP_EmitIndices, IR_VOID, args, 4);
}

void ti_mesh_start(IrTranslator& x) {
    const Translator& t = x.t;
    const ShaderInfo& info = *t.info;
    IrModule* m = x.m;
    IrVal counts[2] = {x.k(info.mesh_max_vertices), x.k(info.mesh_max_primitives)};
    ir_dxop(m, DXOP_SetMeshOutputCounts, IR_VOID, counts, 2);
    if (t.target->wave_min >= 32 && t.target->wave_max <= 64)
        return;
    // Desktop waves of any size other than 32 or 64 output nothing (the HLSL loops over the slots from the
    // thread's index; here the loop is unrolled, at most MESH_MAX_OUTPUTS / 32 steps).
    IrBlock wrong = ir_block(m), right = ir_block(m);
    IrVal lanes = ir_dxop(m, DXOP_WaveGetLaneCount, IR_VOID, nullptr, 0);
    ir_cbr(m, x.land(x.ne(lanes, x.k(32)), x.ne(lanes, x.k(64))), wrong, right);
    ir_seal(m, wrong);
    ir_set_block(m, wrong);
    u32 threads = t.group_waves * 32;
    IrVal gi = ir_dxop(m, DXOP_FlattenedThreadIdInGroup, IR_VOID, nullptr, 0);
    for (u32 step = 0; step < info.mesh_max_primitives; step += threads) {
        IrVal slot = x.add(gi, x.k(step));
        ti_begin_guard(x, x.icmp(IR_ICMP_ULT, slot, x.k(info.mesh_max_primitives)));
        emit_degenerate(x, slot);
        ti_end_guard(x);
    }
    ir_ret(m);
    ir_seal(m, right);
    ir_set_block(m, right);
}

// Classify a whole 32-lane subwave by its base unless the array ends inside it.
// The atomic wave ordinal need not be densely packed on a partially occupied GPU
// wave, so only the single-wave prologue (base zero) can omit the check altogether.
static IrVal mesh_in_bounds(IrTranslator& x, u32 half, u32 limit) {
    u32 offset = half * 32;
    if (limit <= offset)
        return x.kbool(false);
    if (x.t.group_waves == 1 && limit >= offset + 32)
        return x.kbool(true);
    u32 stride = x.t.lanes * 32;
    u32 tail = limit % stride;
    if (tail > offset && tail < offset + 32)
        return x.icmp(IR_ICMP_ULT, x.thread[half], x.k(limit));
    // Both halves can share the same predicate when the limit is a multiple of 64.
    u32 end = limit - tail + (tail > offset ? stride : 0);
    return x.icmp(IR_ICMP_ULT, x.thread_base, x.k(end));
}

static IrVal mesh_export_enabled(IrTranslator& x, u32 limit) {
    return x.land(ti_exec_cond(x), mesh_in_bounds(x, x.t.half, limit));
}

void ti_mesh_registers(IrTranslator& x, IrVal wave_index) {
    const Translator& t = x.t;
    const ShaderInfo& info = *t.info;
    // Every primitive slot has a thread of its index (primitives never outnumber threads), which makes it
    // degenerate until that thread exports it.
    for (u32 h = 0; h < t.lanes; h++) {
        ti_begin_guard(x, mesh_in_bounds(x, h, info.mesh_max_primitives));
        emit_degenerate(x, x.thread[h]);
        ti_end_guard(x);
    }
    IrVal group = x.add(x.dx(DXOP_GroupId, IR_I32, x.k(0)),
                        x.mul(x.dx(DXOP_GroupId, IR_I32, x.k(1)), x.k(SHADER_MESH_GROUP_ROW)));
    if (info.user_sgprs)
        group = x.add(group, ti_user_data(x, 0));
    // User SGPRs from s8, the console driver's first: root parameters from s16 read user data from slot 8
    // on, the driver's s8..s15 are 0; s3 holds the wave's place in the group.
    u32 shift = CONSOLE_MESH_FIRST_ROOT_SGPR - CONSOLE_FIRST_ROOT_SGPR_GRAPHICS;
    for (u32 r = 0; r < 128; r++) {
        IrVal v = x.k(0);
        if (r >= CONSOLE_MESH_FIRST_ROOT_SGPR && r < mesh_user_end(info))
            v = ti_user_data(x, r - shift);
        else if (r == MESH_WAVE_INFO_SGPR)
            v = x.shli(wave_index, 24);
        ir_var_write(x.m, x.sgpr_var[r], v);
    }
    // The thread's vertex index: a mesh dispatch draws auto-indexed vertices, a group's worth per group.
    for (u32 h = 0; h < 2; h++)
        x.mesh_vertex[h] = x.add(x.mul(group, x.k(info.mesh_threads)), x.thread[h]);
}

// --- exports -----------------------------------------------------------------------------------------

// Component `col` of output element `id` of the vertex `vertex`.
static void store_output(IrTranslator& x, u8 id, u32 col, IrVal value, IrVal vertex) {
    if (id == NO_OUTPUT) {
        translator_fail(x.t, "IR: mesh output written that the scan didn't declare at 0x%x", x.t.inst_offset);
        return;
    }
    x.desc->outputs[id].used_mask |= (u8)(1u << col); // written while building (see ti_mesh_finish)
    IrVal args[5] = {x.k(id), x.k(0), x.k(col), value, vertex};
    ir_dxop(x.m, DXOP_StoreVertexOutput, IR_F32, args, 5);
}

// A position export after pos0 (export_distances): its components go to the clip and cull distances they
// are; every declared component in the export's range is written, unused ones as 0.
static bool export_distances(IrTranslator& x, u32 pos, const IrVal c[4], IrVal vertex) {
    Translator& t = x.t;
    u32 cntl = t.info->vs_out_cntl;
    PositionSlot slot = position_slot(cntl, pos);
    if (slot == POSITION_SLOT_MISC) {
        translator_fail(t, "per-vertex misc vector (layer/viewport/point size)");
        return false;
    }
    // No enabled vector lands on this export: the primitive assembler reads only pos0 and the vectors
    // PA_CL_VS_OUT_CNTL enables, so the values go nowhere (neither clip, cull nor reach the pixel shader).
    // The console compiler makes the exports and the register from one output signature, so the caller
    // logs such a drop (TranslatedShader::dropped_position_exports).
    if (slot == POSITION_SLOT_NONE) {
        t.out->dropped_position_exports |= (u8)(1u << pos);
        return true;
    }
    u32 base = slot == POSITION_SLOT_DISTANCES_0 ? 0 : 4;
    DistanceArray clip = distance_array(clip_distance_mask(cntl));
    DistanceArray cull = distance_array(cull_distance_mask(cntl));
    if (clip.count + cull.count > 8) { // the desktop limit for both together
        translator_fail(t, "%u clip and %u cull distances declared (PA_CL_VS_OUT_CNTL 0x%08x)", clip.count,
                        cull.count, cntl);
        return false;
    }
    for (u32 i = 0; i < 4; i++) {
        u32 d = base + i;
        for (u32 kind = 0; kind < 2; kind++) {
            const DistanceArray& a = kind == 0 ? clip : cull;
            if (d < a.first || d >= a.first + a.count)
                continue;
            u32 n = d - a.first;
            const u8* ids = kind == 0 ? x.mesh_out_clip : x.mesh_out_cull;
            store_output(x, ids[n / 4], n % 4, (a.mask >> d) & 1 ? c[i] : x.kf(0.0f), vertex);
            if (kind == 0)
                t.clip_written = true;
            else
                t.cull_written = true;
        }
    }
    return true;
}

// Parameter `n` of vertex `vertex`: the components declared (in linked pipelines, what the pixel shader
// reads, if anything; see ShaderInfo::mesh_param_link).
static void export_param(IrTranslator& x, u32 n, const IrVal c[4], IrVal vertex) {
    u8 id = x.mesh_out_param[n];
    if (id == NO_OUTPUT && mesh_params_linked(*x.t.info))
        return;
    u32 cols = id == NO_OUTPUT ? 4 : x.desc->outputs[id].cols;
    for (u32 i = 0; i < cols; i++)
        store_output(x, id, i, c[i], vertex);
}

// Primitive export data as desktop vertex indices (mesh_triangle / mesh_line): three 9-bit indices 10
// bits apart, clamped to the vertex outputs; bit 31 set: no primitive (all 0).
static void primitive_indices(IrTranslator& x, IrVal data, IrVal out[3]) {
    const ShaderInfo& info = *x.t.info;
    u32 last = info.mesh_max_vertices ? info.mesh_max_vertices - 1u : 0u;
    bool lines = info.mesh_topology == MESH_TOPOLOGY_LINES;
    // Null the packed primitive once: extracting and clamping any field of zero yields zero.
    data = x.sel(x.ne(x.lshri(data, 31), x.k(0)), x.k(0), data);
    for (u32 i = 0; i < 3; i++) {
        if (lines && i == 2) {
            out[i] = x.k(0); // lines name two vertices (DXC passes 0 for the third)
            continue;
        }
        IrVal index = x.band(i ? x.lshri(data, i * 10) : data, x.k(0x1FF));
        out[i] = x.umin(index, x.k(last));
    }
}

bool ti_mesh_export(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    const ShaderInfo& info = *t.info;
    const RdnaExport& e = in.exp;
    IrVal thread = x.thread[t.half];
    if (e.target == EXP_PRIM) {
        if (e.enable != 1 || e.compressed) {
            translator_fail(t, "primitive export with layer, viewport or shading rate (enable 0x%x)",
                            e.enable);
            return false;
        }
        t.mesh_primitive_exported = true;
        IrVal indices[4];
        indices[0] = thread;
        primitive_indices(x, ti_vgpr(x, in.src[0].reg), indices + 1);
        ti_begin_guard(x, mesh_export_enabled(x, info.mesh_max_primitives));
        ir_dxop(x.m, DXOP_EmitIndices, IR_VOID, indices, 4);
        ti_end_guard(x);
        return true;
    }
    if (e.target < EXP_POS0) {
        translator_fail(t, "mesh export to target %u", e.target);
        return false;
    }
    // The original and flat copy may have different consumers. Keep the guest export mask
    // even when neither needs a store, but don't build a guard or read dead components.
    u32 cols = 4;
    u32 param = e.target - EXP_PARAM0;
    u32 flat = 32;
    if (e.target >= EXP_PARAM0) {
        if (param >= 32) {
            translator_fail(t, "vertex export to param%u", param);
            return false;
        }
        t.out->vs_param_mask |= 1u << param;
        flat = info.flat_remap[param] - 1u;
        if (flat < 32)
            t.out->vs_param_mask |= 1u << flat;
        if (mesh_params_linked(info)) {
            u32 width = info.mesh_param_link[param];
            if (flat < 32 && info.mesh_param_link[flat] > width)
                width = info.mesh_param_link[flat];
            cols = width - 1u;
            if (!cols)
                return true;
        }
    }
    // The components (emit_export): disabled ones are 0; compressed exports hold two halves per register.
    IrVal c[4];
    for (u32 i = 0; i < cols; i++) {
        if (!(e.enable & (1u << i))) {
            c[i] = x.kf(0.0f);
            continue;
        }
        IrVal reg = ti_vgpr(x, in.src[e.compressed ? i / 2 : i].reg);
        c[i] = e.compressed ? x.f16tof32(x.lshri(reg, (i & 1) * 16)) : x.as_f(reg);
    }
    ti_begin_guard(x, mesh_export_enabled(x, info.mesh_max_vertices));
    bool ok = true;
    if (e.target == EXP_POS0) {
        t.position_exported = 1;
        for (u32 i = 0; i < 4; i++)
            store_output(x, x.mesh_out_position, i, c[i], thread);
    } else if (e.target < EXP_POS0 + 5) {
        ok = export_distances(x, e.target - EXP_POS0, c, thread);
    } else if (e.target >= EXP_PARAM0) {
        export_param(x, param, c, thread);
        if (flat < 32)
            export_param(x, flat, c, thread);
    } else {
        translator_fail(t, "vertex export to target %u", e.target);
        ok = false;
    }
    ti_end_guard(x);
    return ok;
}

// --- after building ----------------------------------------------------------------------------------

// The vector registers reached code names (the HLSL front end's use_vgpr marks, which check_mesh_program
// reads for the input VGPRs): any operand of a reached instruction.
static void mark_input_vgprs(Translator& t) {
    const Program& p = t.program;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& in = p.insts[i];
            for (u32 r = 0; r < MESH_INPUT_VGPRS; r++)
                if (relative_vgpr_read(t, in, r))
                    t.vgpr_used[r] = 1;
            for (u32 s = 0; s < in.num_src + 2u; s++) {
                const RdnaOperand& o = s < in.num_src ? in.src[s] : in.dst[s - in.num_src];
                if (o.kind != OPND_VGPR)
                    continue;
                u32 n = o.count ? o.count : 1u;
                for (u32 r = o.reg; r < o.reg + n && r < MESH_INPUT_VGPRS; r++)
                    t.vgpr_used[r] = 1;
            }
        }
    }
}

bool ti_mesh_check(IrTranslator& x) {
    Translator& t = x.t;
    mark_input_vgprs(t);
    if (!check_mesh_program(t))
        return false;
    // DXC fails the HLSL front end's program where a declared distance array has components no export
    // writes ("Not all elements of output SV_ClipDistance were written"): fail as it does.
    const IrShaderDesc& d = *x.desc;
    for (u32 i = 0; i < d.desc.outputs.count; i++) {
        const DxilSigElement& e = d.outputs[i];
        bool distances = e.kind == DXIL_SEM_CLIP_DISTANCE || e.kind == DXIL_SEM_CULL_DISTANCE;
        if (distances && e.used_mask != (1u << e.cols) - 1) {
            translator_fail(t, "%s%u declared with components no export writes", e.name, e.semantic_index);
            return false;
        }
    }
    // Keep the original declarations for linkage, even if they exceed the desktop byte limit. Report
    // the excess without assuming that padding lanes or primitive indices can be dropped safely.
    u32 rows = 0, components = 0;
    for (u32 i = 0; i < d.desc.outputs.count; i++) {
        const DxilSigElement& e = d.outputs[i];
        rows = e.start_row + 1u > rows ? e.start_row + 1u : rows;
        components += e.cols;
    }
    if (rows > DESKTOP_MAX_MESH_OUTPUT_ROWS) {
        translator_fail(t, "mesh outputs of %u rows: more than a desktop mesh shader has", rows);
        return false;
    }
    u32 vertices = t.info->mesh_max_vertices;
    u32 bytes = mesh_output_bytes(components, vertices);
    if (bytes > DESKTOP_MAX_MESH_OUTPUT_BYTES)
        LOG_W("shader",
              "IR: mesh outputs of %u rows, %u components x %u vertices (%u bytes per group, %u threads): over "
              "the desktop limit of %u bytes; output counts unchanged",
              rows, components, vertices, bytes, t.wave_threads, DESKTOP_MAX_MESH_OUTPUT_BYTES);
    return true;
}

void ti_mesh_finish(IrTranslator& x) {
    IrShaderDesc& d = *x.desc;
    const IrModule* m = x.m;
    // Written components as ir_optimize left the stores (the signature must say what the module does).
    for (u32 i = 0; i < d.desc.outputs.count; i++)
        d.outputs[i].used_mask = 0;
    for (u32 b = 0; b < ir_block_count(m); b++) {
        u32 n = ir_inst_count(m, b);
        for (u32 i = 0; i < n; i++) {
            IrInstView in = ir_inst(m, b, i);
            if (in.opcode != IR_OP_DXOP || in.aux != DXOP_StoreVertexOutput)
                continue;
            // args: opcode, element, row, column, value, vertex.
            u64 id = 0, col = 0;
            ir_const_value(m, in.args[1], &id);
            ir_const_value(m, in.args[3], &col);
            if (id < d.desc.outputs.count)
                d.outputs[id].used_mask |= (u8)(1u << (col & 3));
        }
    }
    for (u32 i = 0; i < d.desc.outputs.count; i++)
        if (!d.outputs[i].used_mask)
            d.outputs[i].used_mask = DXIL_SIG_USED_NONE;
    const ShaderInfo& info = *x.t.info;
    DxilShaderDesc& s = d.desc;
    s.kind = DXIL_SHADER_MESH;
    s.numthreads[0] = x.t.group_waves * 32;
    s.numthreads[1] = s.numthreads[2] = 1;
    s.wave_size = 0; // shader model 6.6 can't pin a mesh shader's wave size (see ti_mesh_start)
    s.max_vertices = info.mesh_max_vertices;
    s.max_primitives = info.mesh_max_primitives;
    s.mesh_topology = info.mesh_topology == MESH_TOPOLOGY_LINES ? 1 : 2;
}
