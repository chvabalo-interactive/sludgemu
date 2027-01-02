// Console shader translation to the IR: what vertex and pixel shaders have that compute programs don't.
// Mirrors the HLSL front end (translate_emit.cpp: write_declarations, write_attribute_declarations,
// emit_interpolation, the exports; translate_memory.cpp: emit_vertex_fetch, emit_fetch_subroutine) decision
// for decision.
//
// Signatures: the HLSL front end declares the stage inputs and outputs as HLSL structs and DXC lays them
// out; here they are DXIL signature elements laid out the same way, so that a stage translated here links
// with one DXC compiled (desktop stages link by register as well as by semantic):
// - vertex shader inputs: e<i> : E<i> for each layout element the program fetches (its type and width as
//   fetched), then SV_VertexID and SV_InstanceID, a register each (the input assembler's layout);
// - vertex shader outputs: SV_Position, the clip and cull distance arrays, p<i> : P<i> for each exported
//   parameter, packed as DXC packs them (first fit in declaration order: clip and cull distances share
//   rows);
// - pixel shader inputs: SV_Position, the attributes in export order (with placeholders for exports before
//   them that no attribute reads), SV_Barycentrics (no register) and SV_IsFrontFace; SV_Coverage is not an
//   element in DXIL (dx.op.coverage reads it);
// - pixel shader outputs: SV_Target<i> at register i, SV_Depth (no register).
// Usage masks are what DXC records: the components loadInput reads (attributeAtVertex reads don't count),
// all components of outputs (every output is stored, as `return output` stores the whole struct).
//
// Inputs are loaded where read (loadInput is pure, so repeated loads merge); the HLSL's `(Output)0` and
// writes to its members are a variable per output component, stored once where the program ends.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shader/console_pipeline.h"
#include "shader/translate_ir_internal.h"

#define NO_ELEMENT 0xFF

static const char* const k_position = "SV_Position";

static IrVal undef_i(IrTranslator& x) {
    return ir_undef(x.m, IR_I32);
}

// loadInput of component `col` of signature element `element` (its first row).
static IrVal load_input(IrTranslator& x, u32 element, u32 col, IrType type) {
    IrVal args[4] = {x.k(element), x.k(0), x.k(col), undef_i(x)};
    return ir_dxop(x.m, DXOP_LoadInput, type, args, 4);
}

static void store_output(IrTranslator& x, u32 element, u32 col, IrVal value) {
    IrVal args[4] = {x.k(element), x.k(0), x.k(col), value};
    ir_dxop(x.m, DXOP_StoreOutput, ir_type(x.m, value) == IR_I32 ? IR_I32 : IR_F32, args, 4);
}

// --- signatures --------------------------------------------------------------------------------------

static DxilSigElement sig_element(const char* name, u32 index, DxilSemanticKind kind, DxilComponentType type,
                                  DxilInterpolation interpolation, u32 cols) {
    DxilSigElement e = {};
    e.name = name;
    e.semantic_index = index;
    e.kind = kind;
    e.component_type = type;
    e.interpolation = interpolation;
    e.rows = 1;
    e.cols = (u8)cols;
    return e;
}

static bool add_element(IrTranslator& x, DxilSigElement* list, u32* count, const DxilSigElement& e) {
    if (*count == IR_SHADER_MAX_ELEMENTS) {
        translator_fail(x.t, "IR: more than %u signature elements", IR_SHADER_MAX_ELEMENTS);
        return false;
    }
    list[(*count)++] = e;
    return true;
}

// Which elements may share a register row when DXC packs a signature: the same interpolation, and the
// same kind of element (clip and cull distances together, system values that take a register together,
// the program's own values together).
static u32 row_class(const DxilSigElement& e) {
    if (e.kind == DXIL_SEM_CLIP_DISTANCE || e.kind == DXIL_SEM_CULL_DISTANCE)
        return 1;
    return e.kind == DXIL_SEM_ARBITRARY ? 0 : 2;
}

// DXC's packing of the signatures it packs (vertex shader outputs, pixel shader inputs; -pack-prefix-stable,
// its default): elements in declaration order, each at the first row and column it fits in whole among
// those placed before it. Elements already marked unallocated keep no register. False if more than 32 rows.
// The program's own values take a row each: they are whole rows as both front ends declare them, but for
// the linked parameters of mesh pipelines (ShaderInfo::mesh_param_link), which have to stay on the rows of
// the mesh shader's, whatever their interpolation.
static bool pack_signature(IrTranslator& x, DxilSigElement* e, u32 count) {
    u8 used[32] = {};  // columns taken, per row
    u8 klass[32] = {}; // row_class + 1 of the row's elements (0: empty)
    u8 interp[32] = {};
    for (u32 i = 0; i < count; i++) {
        if (e[i].start_row == DXIL_SIG_UNALLOCATED)
            continue;
        u32 cols = e[i].cols;
        u8 k = (u8)(row_class(e[i]) + 1);
        bool placed = false;
        for (u32 row = 0; row < 32 && !placed; row++) {
            if (klass[row] && (klass[row] != k || interp[row] != e[i].interpolation || k == 1))
                continue;
            for (u32 col = 0; col + cols <= 4 && !placed; col++) {
                u8 mask = (u8)(((1u << cols) - 1) << col);
                if (used[row] & mask)
                    continue;
                used[row] |= mask;
                klass[row] = k;
                interp[row] = e[i].interpolation;
                e[i].start_row = (u8)row;
                e[i].start_col = (u8)col;
                placed = true;
            }
        }
        if (!placed) {
            translator_fail(x.t, "IR: signature element %s%u doesn't fit 32 registers", e[i].name,
                            e[i].semantic_index);
            return false;
        }
    }
    return true;
}

// The DXIL interpolation of an HLSL declaration with interpolation_keyword(mode) (translate_emit.cpp).
static DxilInterpolation dxil_interpolation(Interpolation mode) {
    switch (mode) {
    case INTERP_PERSPECTIVE_CENTROID:
        return DXIL_INTERP_LINEAR_CENTROID;
    case INTERP_PERSPECTIVE_SAMPLE:
        return DXIL_INTERP_LINEAR_SAMPLE;
    case INTERP_LINEAR:
        return DXIL_INTERP_LINEAR_NOPERSPECTIVE;
    case INTERP_LINEAR_CENTROID:
        return DXIL_INTERP_LINEAR_NOPERSPECTIVE_CENTROID;
    case INTERP_LINEAR_SAMPLE:
        return DXIL_INTERP_LINEAR_NOPERSPECTIVE_SAMPLE;
    case INTERP_FLAT:
        return DXIL_INTERP_CONSTANT;
    default:
        return DXIL_INTERP_LINEAR;
    }
}

// --- geometry pipelines ------------------------------------------------------------------------------
//
// The ES and the geometry shader (see translate.h). Their LDS accesses are all of the hand-over: the ES
// writes its item (whatever its lane and wave, the place in the item is the address modulo its size), the
// geometry shader reads its input vertices' items (at the offsets its VGPRs start with: vertex i's at
// i items) and writes the ring (its lane's part: the address modulo the part's size, the ring starting
// at 0, the offset s2 and the driver's table give). Each is a local array. On desktop the ES's item is its
// outputs, P<r> for register r; the geometry shader's inputs are the same, and each emit outputs the ring's
// vertex of that number, as a vertex shader's outputs (SV_Position, the parameters, then the render target
// array and viewport indices) so that the pixel shader links with it as with a vertex shader.

// The geometry stage's registers: s3 holds the wave's ES and geometry shader lane counts (bits 7:0 and
// 15:8), the wave's number for messages (23:16) and its place in the group (27:24); the geometry shader
// starts with its input vertices' offsets in dwords (16 bits each: v0 vertices 0 and 1, v1 2 and 3, v4 4
// and 5), the primitive ID in v2 and its instance in v3; the ES with its vertex ID in v5 and instance ID in
// v8.
#define GEOMETRY_WAVE_INFO_SGPR 3
#define ES_VERTEX_ID_VGPR       5
#define ES_INSTANCE_ID_VGPR     8
#define GS_PRIMITIVE_ID_VGPR    2

static bool is_es(const ShaderInfo& info) {
    return info.stage == SHADER_VERTEX && info.es_item_dwords;
}

// The ES's outputs and the geometry shader's inputs: P<r>, a row per register of the item.
static void add_item_elements(IrTranslator& x, DxilSigElement* list, u32* count) {
    for (u32 r = 0; r < x.t.info->es_item_dwords / 4u; r++)
        add_element(x, list, count,
                    sig_element("P", r, DXIL_SEM_ARBITRARY, DXIL_COMP_F32, DXIL_INTERP_LINEAR, 4));
}

// The ring register an output element of the geometry shader takes its value from.
static u32 ring_register(const ShaderInfo& info, const DxilSigElement& e) {
    switch (e.kind) {
    case DXIL_SEM_POSITION:
        return info.gs_position_reg - 1u;
    case DXIL_SEM_RENDER_TARGET_ARRAY_INDEX:
        return info.gs_layer_reg - 1u;
    case DXIL_SEM_VIEWPORT_ARRAY_INDEX:
        return info.gs_viewport_reg - 1u;
    default:
        return info.gs_param_reg[e.semantic_index & 31] - 1u;
    }
}

// The geometry shader's signatures, before emission: its emits store the outputs.
static bool prepare_geometry(IrTranslator& x) {
    const ShaderInfo& info = *x.t.info;
    if (!info.gs_position_reg || !info.gs_input_vertices || info.gs_input_vertices > 6 ||
        info.es_item_dwords % 4 || info.es_item_dwords > 128) {
        translator_fail(x.t, "geometry shader with %u input vertices of %u dwords%s", info.gs_input_vertices,
                        info.es_item_dwords, info.gs_position_reg ? "" : " and no position");
        return false;
    }
    u32 n = 0;
    add_item_elements(x, x.desc->inputs, &n);
    x.input_count = (u8)n;
    if (!pack_signature(x, x.desc->inputs, n))
        return false;
    DxilSigElement* out = x.desc->outputs;
    n = 0;
    add_element(
        x, out, &n,
        sig_element(k_position, 0, DXIL_SEM_POSITION, DXIL_COMP_F32, DXIL_INTERP_LINEAR_NOPERSPECTIVE, 4));
    for (u32 i = 0; i < 32; i++)
        if (info.gs_param_reg[i])
            add_element(x, out, &n,
                        sig_element("P", i, DXIL_SEM_ARBITRARY, DXIL_COMP_F32, DXIL_INTERP_LINEAR, 4));
    if (info.gs_layer_reg)
        add_element(x, out, &n,
                    sig_element("SV_RenderTargetArrayIndex", 0, DXIL_SEM_RENDER_TARGET_ARRAY_INDEX,
                                DXIL_COMP_U32, DXIL_INTERP_CONSTANT, 1));
    if (info.gs_viewport_reg)
        add_element(x, out, &n,
                    sig_element("SV_ViewportArrayIndex", 0, DXIL_SEM_VIEWPORT_ARRAY_INDEX, DXIL_COMP_U32,
                                DXIL_INTERP_CONSTANT, 1));
    if (x.t.failed || !pack_signature(x, out, n))
        return false;
    for (u32 i = 0; i < n; i++)
        if (ring_register(info, out[i]) * 4 + out[i].cols > info.gs_vertex_dwords) {
            translator_fail(x.t, "geometry shader output %s%u outside the ring's vertex", out[i].name,
                            out[i].semantic_index);
            return false;
        }
    x.desc->desc.outputs = {out, n};
    return true;
}

// The prologue's part for the ES and the geometry shader: the stage's SGPRs (user data from s16 at slot 8,
// the lane counts the code makes EXEC from), the geometry shader's VGPRs and LDS, the ES's item. The ES's
// vertex VGPRs are the vertex shader's, elsewhere.
static void geometry_prologue(IrTranslator& x) {
    Translator& t = x.t;
    const ShaderInfo& info = *t.info;
    IrModule* m = x.m;
    u32 shift = CONSOLE_MESH_FIRST_ROOT_SGPR - CONSOLE_FIRST_ROOT_SGPR_GRAPHICS;
    u32 lanes = t.wave32 ? 32 : 64;
    for (u32 r = 0; r < 128; r++) {
        IrVal v = x.k(0);
        if (r >= CONSOLE_MESH_FIRST_ROOT_SGPR && r < mesh_user_end(info))
            v = ti_user_data(x, r - shift);
        else if (r == GEOMETRY_WAVE_INFO_SGPR)
            v = x.k(lanes | lanes << 8);
        ir_var_write(m, x.sgpr_var[r], v);
    }
    u32 item = info.es_item_dwords;
    if (is_es(info)) {
        x.geometry_lds = ir_array(m, IR_ARRAY_LOCAL, item);
        for (u32 i = 0; i < item; i++)
            ir_store(m, x.geometry_lds, x.k(i), x.k(0));
        return;
    }
    // Input vertex i's item at dword i * item: its offset (VGPR halves), then its registers.
    u32 vertices = info.gs_input_vertices;
    x.geometry_lds = ir_array(m, IR_ARRAY_LOCAL, vertices * item);
    for (u32 v = 0; v < vertices; v++)
        for (u32 d = 0; d < item; d++) {
            IrVal args[4] = {x.k(d / 4), x.k(0), x.k(d % 4), x.k(v)};
            ir_store(m, x.geometry_lds, x.k(v * item + d),
                     x.as_u(ir_dxop(m, DXOP_LoadInput, IR_F32, args, 4)));
        }
    static const u8 k_offset_vgpr[6] = {0, 0, 1, 1, 4, 4};
    IrVal offsets[3] = {x.k(0), x.k(0), x.k(0)};
    for (u32 v = 0; v < vertices; v++) {
        u32 r = k_offset_vgpr[v], slot = r == 4 ? 2 : r;
        offsets[slot] = x.bor(offsets[slot], x.k(v * item << (v % 2 * 16)));
    }
    ir_var_write(m, x.vgpr_var[0][0], offsets[0]);
    ir_var_write(m, x.vgpr_var[1][0], offsets[1]);
    ir_var_write(m, x.vgpr_var[4][0], offsets[2]);
    ir_var_write(m, x.vgpr_var[GS_PRIMITIVE_ID_VGPR][0], ir_dxop(m, DXOP_PrimitiveID, IR_I32, nullptr, 0));
    x.geometry_ring = ir_array(m, IR_ARRAY_LOCAL, info.gs_lane_dwords);
    for (u32 i = 0; i < info.gs_lane_dwords; i++)
        ir_store(m, x.geometry_ring, x.k(i), x.k(0));
    x.geometry_emitted = ir_var(m, IR_I32);
    ir_var_write(m, x.geometry_emitted, x.k(0));
}

// The array an LDS access of a geometry pipeline is on (x.lds), and whether its addresses wrap in it.
void ti_geometry_lds(IrTranslator& x, bool writes) {
    const ShaderInfo& info = *x.t.info;
    bool ring = writes && !is_es(info);
    x.lds = ring ? x.geometry_ring : x.geometry_lds;
    x.lds_wraps = ring || is_es(info);
    x.lds_dwords = ring          ? info.gs_lane_dwords
                   : is_es(info) ? info.es_item_dwords
                                 : info.gs_input_vertices * info.es_item_dwords;
}

// s_sendmsg in the geometry shader: GS (2) with its operation in bits 5:4 (1 cut, 2 emit, 3 emit and cut)
// and stream in 9:8, GS_DONE (3). An emit outputs the ring's vertex of the lane's count of emits, as the
// console driver's code after the program exports the ring's vertices in order; past the most vertices
// the hardware drops them.
bool ti_geometry_message(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    const ShaderInfo& info = *t.info;
    u32 message = (u32)in.simm16 & 0xF, operation = ((u32)in.simm16 >> 4) & 3;
    if (info.stage != SHADER_GEOMETRY || (message != 2 && message != 3) || ((u32)in.simm16 & 0x300)) {
        translator_fail(t, "s_sendmsg 0x%x", in.simm16 & 0xFFFF);
        return false;
    }
    if (message == 3 || operation == 0)
        return true;
    IrModule* m = x.m;
    IrVal exec = ti_exec_cond(x);
    if (operation & 2) {
        IrVal emitted = ir_var_read(m, x.geometry_emitted);
        ti_begin_guard(x, x.land(exec, x.icmp(IR_ICMP_ULT, emitted, x.k(info.gs_max_vertices))));
        IrVal base = x.mul(emitted, x.k(info.gs_vertex_dwords));
        const DxilSignature& s = x.desc->desc.outputs;
        for (u32 id = 0; id < s.count; id++) {
            const DxilSigElement& e = s.elements[id];
            for (u32 c = 0; c < e.cols; c++) {
                IrVal v = ir_load(m, x.geometry_ring, x.add(base, x.k(ring_register(info, e) * 4 + c)));
                store_output(x, id, c, e.component_type == DXIL_COMP_U32 ? v : x.as_f(v));
            }
        }
        x.dx(DXOP_EmitStream, IR_VOID, x.k(0));
        ir_var_write(m, x.geometry_emitted, x.add(emitted, x.k(1)));
        ti_end_guard(x);
    }
    if (operation & 1) {
        ti_begin_guard(x, exec);
        x.dx(DXOP_CutStream, IR_VOID, x.k(0));
        ti_end_guard(x);
    }
    return true;
}

// --- pixel shader attributes -------------------------------------------------------------------------

// What an interpolation instruction reads (emit_interpolation's decisions): the attribute's slot (after
// flat_remap), its interpolation and whether it reads a 16-bit half. False where emit_interpolation fails,
// with its message if `report`.
static bool interpolation_read(Translator& t, const RdnaInst& in, bool report, u32* slot, Interpolation* mode,
                               bool* half) {
    *half = in.enc == ENC_VOP3;
    if (*half) {
        // The P1LV form takes P0 from a VGPR (16-bank LDS): not what folding the first step assumes.
        if (in.op == OP_V_INTERP_P1LV_F16) {
            if (report)
                translator_fail(t, "v_interp_p1lv_f16 at 0x%x", in.offset);
            return false;
        }
        for (u32 i = 0; i < in.num_src; i++) {
            if (in.src[i].abs || in.src[i].neg) {
                if (report)
                    translator_fail(t, "%s with source modifiers at 0x%x", rdna_op_name(in.op), in.offset);
                return false;
            }
        }
        if (in.op != OP_V_INTERP_P2_F16 && (in.omod || in.op_sel)) {
            if (report)
                translator_fail(t, "%s with an output modifier or op_sel at 0x%x", rdna_op_name(in.op),
                                in.offset);
            return false;
        }
    }
    *mode = INTERP_FLAT;
    if (in.op != OP_V_INTERP_MOV_F32) {
        *mode = interpolation_of(t, in.src[0].reg, (u32)(&in - t.program.insts));
        if (*mode == INTERP_NONE) {
            if (report)
                translator_fail(t, "interpolation with unknown barycentrics v%u", in.src[0].reg);
            return false;
        }
    } else if (in.src[0].reg != 2) {
        if (report)
            translator_fail(t, "v_interp_mov_f32 from a vertex other than P0");
        return false;
    }
    u32 attr = in.attr & 31;
    u32 s = (*mode == INTERP_FLAT && t.info->flat_remap[attr]) ? (u32)(t.info->flat_remap[attr] - 1) : attr;
    *slot = s < 32 ? s : attr;
    return true;
}

static bool is_interpolation(const RdnaInst& in) {
    return in.enc == ENC_VINTRP ||
           (in.enc == ENC_VOP3 &&
            (in.op == OP_V_INTERP_P1LL_F16 || in.op == OP_V_INTERP_P1LV_F16 || in.op == OP_V_INTERP_P2_F16));
}

// Whether a reached instruction reads vector register `reg`.
static bool read_when_reached(const Translator& t, u32 reg) {
    const Program& p = t.program;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            if (relative_vgpr_read(t, p.insts[i], reg))
                return true;
            u8 regs[256] = {};
            vector_registers_read(p.insts[i], regs);
            if (regs[reg & 255])
                return true;
        }
    }
    return false;
}

// ps_input_read: whether the program reads a pixel shader input VGPR before writing it. The HLSL front end
// asks whether emission named the register; here, whether an instruction that is emitted reads it.
static bool ps_input_live(const Translator& t, PsInput input) {
    u32 first = t.ps_input_vgpr[input];
    if (first == ~0u)
        return false;
    for (u32 r = first; r < first + k_ps_input_vgprs[input] && r < 256; r++)
        if (vgpr_live_in(t, r) && read_when_reached(t, r))
            return true;
    return false;
}

// The render target array index's place in the ancillary input.
#define ANCILLARY_LAYER_SHIFT 16
#define ANCILLARY_LAYER_BITS  13

// Whether the program takes nothing but the render target array index from the ancillary input (the sample
// index and shading rate are there too): every read before its register is reused (in program order, as
// vgpr_live_in) is a bit field extract of the index.
static bool ancillary_layer_only(const Translator& t) {
    u32 reg = t.ps_input_vgpr[PS_ANCILLARY];
    auto covers = [reg](const RdnaOperand& o) {
        return o.kind == OPND_VGPR && reg - o.reg < (o.count ? o.count : 1u);
    };
    for (u32 i = 0; i < t.program.count; i++) {
        const RdnaInst& in = t.program.insts[i];
        // Inline integers from 0 are encoded from 128.
        bool layer = in.op == OP_V_BFE_U32 && covers(in.src[0]) && in.src[1].kind == OPND_INLINE &&
                     in.src[1].reg == 128 + ANCILLARY_LAYER_SHIFT && in.src[2].kind == OPND_INLINE &&
                     in.src[2].reg == 128 + ANCILLARY_LAYER_BITS;
        for (u32 k = 0; k < in.num_src && !layer; k++)
            if (covers(in.src[k]))
                return false;
        if (relative_vgpr_read(t, in, reg))
            return false;
        if (covers(in.dst[0]))
            return true;
    }
    return true;
}

// The attributes the program reads and how (what emission records in t.attribute_modes, attribute_halves
// and ps_attribute_mask, from the instructions emission will see), then the input signature of
// write_attribute_declarations.
static bool prepare_pixel(IrTranslator& x) {
    Translator& t = x.t;
    const Program& p = t.program;
    layout_ps_inputs(t);
    t.ps_without_outputs = true;
    for (u32 i = 0; i < p.count; i++) {
        const RdnaInst& in = p.insts[i];
        if (in.enc == ENC_EXP && (in.exp.target < 8 || (in.exp.target == EXP_MRTZ && (in.exp.enable & 1))))
            t.ps_without_outputs = false;
    }
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& in = p.insts[i];
            u32 slot;
            Interpolation mode;
            bool half;
            if (!is_interpolation(in) || !interpolation_read(t, in, false, &slot, &mode, &half))
                continue;
            t.attribute_modes[slot] |= (u8)(1u << mode);
            if (half)
                t.attribute_halves |= 1u << slot;
            t.out->ps_attribute_mask |= 1u << slot;
        }
    }

    // write_attribute_declarations.
    static const PsInput k_untranslated[] = {PS_PERSP_PULL_MODEL, PS_LINE_STIPPLE, PS_ANCILLARY};
    static const char* const k_untranslated_names[] = {"pull-model interpolation", "line stipple",
                                                       "ancillary"};
    bool layer = t.info->ps_layer_param && ps_input_live(t, PS_ANCILLARY) && ancillary_layer_only(t);
    for (u32 i = 0; i < ARRAY_COUNT(k_untranslated); i++) {
        if (ps_input_live(t, k_untranslated[i]) && !(k_untranslated[i] == PS_ANCILLARY && layer)) {
            translator_fail(t, "pixel shader reads the %s input, which is not translated",
                            k_untranslated_names[i]);
            return false;
        }
    }
    u8 param_modes[32] = {};
    u32 param_halves = 0;
    for (u32 i = 0; i < 32; i++) {
        u8 modes = t.attribute_modes[i];
        if (!modes)
            continue;
        u32 param = t.info->ps_input_param[i] ? t.info->ps_input_param[i] - 1u : i;
        if (param < 32) {
            param_modes[param] |= modes;
            if (t.attribute_halves & (1u << i))
                param_halves |= 1u << param;
        }
    }
    if (layer)
        param_modes[t.info->ps_layer_param - 1] |= 1u << INTERP_FLAT;
    u8 interpolated_modes = 0; // modes mixed attributes need barycentrics for
    u32 param_mixed = 0;
    for (u32 param = 0; param < 32; param++) {
        u8 modes = param_modes[param];
        if ((modes & (modes - 1)) || (param_halves & (1u << param))) {
            param_mixed |= 1u << param;
            interpolated_modes |= (u8)(modes & ~(1u << INTERP_FLAT));
        }
    }
    for (u32 i = 0; i < 32; i++) {
        if (!t.attribute_modes[i])
            continue;
        u32 param = t.info->ps_input_param[i] ? t.info->ps_input_param[i] - 1u : i;
        if (param < 32 && (param_mixed & (1u << param)))
            t.out->ps_mixed_mask |= 1u << i;
    }
    if (interpolated_modes & (interpolated_modes - 1)) {
        translator_fail(t, "flat and several interpolated reads of the same attributes");
        return false;
    }
    Interpolation bary_mode = INTERP_NONE;
    for (u32 m = 0; m < 8; m++)
        if (interpolated_modes & (1u << m))
            bary_mode = (Interpolation)m;

    DxilSigElement* in = x.desc->inputs;
    u32 n = 0;
    memset(x.input_id, NO_ELEMENT, sizeof(x.input_id));
    x.input_barycentrics = x.input_front_face = x.input_layer = NO_ELEMENT;
    add_element(
        x, in, &n,
        sig_element(k_position, 0, DXIL_SEM_POSITION, DXIL_COMP_F32, DXIL_INTERP_LINEAR_NOPERSPECTIVE, 4));
    // Linked attributes (see ShaderInfo::ps_input_param) go in export order, after placeholders for the
    // exports before them no attribute reads. Multiple PS slots mapped to the same VS export share one
    // signature element (avoiding duplicate P<param> semantics).
    u32 linked_end = layer ? t.info->ps_layer_param : 0;
    for (u32 i = 0; i < 32; i++)
        if (t.attribute_modes[i] && t.info->ps_input_param[i] > linked_end)
            linked_end = t.info->ps_input_param[i];
    // Mesh pipelines declare the parameters their link names, whether this program reads them or not, as many
    // components as it does (ShaderInfo::mesh_param_link): the mesh shader declares the same.
    bool linked = mesh_params_linked(*t.info);
    for (u32 param = 0; param < 32 && !t.failed; param++) {
        u8 modes = param_modes[param];
        u32 cols = linked ? t.info->mesh_param_link[param] - 1u : 4;
        if (modes && !cols) {
            translator_fail(t, "IR: P%u read, which the mesh pipeline's link leaves out", param);
            return false;
        }
        if (modes) {
            bool mixed = (param_mixed & (1u << param)) != 0;
            Interpolation single = INTERP_NONE;
            for (u32 m = 0; m < 8; m++)
                if (modes & (1u << m))
                    single = (Interpolation)m;
            u8 id = (u8)n;
            if (layer && param + 1 == t.info->ps_layer_param)
                x.input_layer = id;
            add_element(x, in, &n,
                        sig_element("P", param, DXIL_SEM_ARBITRARY, DXIL_COMP_F32,
                                    dxil_interpolation(mixed ? INTERP_FLAT : single), cols));
            for (u32 i = 0; i < 32; i++) {
                if (t.attribute_modes[i] &&
                    (t.info->ps_input_param[i] ? t.info->ps_input_param[i] - 1u : i) == param)
                    x.input_id[i] = id;
            }
        } else if (linked ? cols != 0 : param + 1 < linked_end) {
            add_element(x, in, &n,
                        sig_element("P", param, DXIL_SEM_ARBITRARY, DXIL_COMP_F32, DXIL_INTERP_LINEAR, cols));
        }
    }
    if (bary_mode != INTERP_NONE) {
        x.input_barycentrics = (u8)n;
        DxilSigElement e = sig_element("SV_Barycentrics", 0, DXIL_SEM_BARYCENTRICS, DXIL_COMP_F32,
                                       dxil_interpolation(bary_mode), 3);
        e.start_row = DXIL_SIG_UNALLOCATED;
        add_element(x, in, &n, e);
    }
    x.input_front_face = (u8)n;
    add_element(
        x, in, &n,
        sig_element("SV_IsFrontFace", 0, DXIL_SEM_IS_FRONT_FACE, DXIL_COMP_U32, DXIL_INTERP_CONSTANT, 1));
    if (t.failed || !pack_signature(x, in, n))
        return false;
    x.input_count = (u8)n;
    return true;
}

// --- vertex shader inputs ----------------------------------------------------------------------------

// The layout element the bytes a vertex fetch reads at `offset` in the vertex belong to and where in it
// (emit_vertex_fetch's decisions, vertex_fetch_place): `previous` is the element the fetch's previous dword
// went to, ~0u for its first. False where emit_vertex_fetch fails, with its message if `report`.
static bool vertex_fetch_element(Translator& t, const RdnaInst& in, u32 slot, u32 offset, u32 previous,
                                 bool report, u32* element, FormatLayout* layout, u32* first) {
    if (t.info->stage != SHADER_VERTEX || is_store(in.op) || in.mem.offen || is_d16_format(in.op)) {
        if (report)
            translator_fail(t, "unexpected access through a vertex buffer descriptor at 0x%x", in.offset);
        return false;
    }
    const RdnaOperand& so = in.src[2];
    if (!(so.kind == OPND_INLINE && so.reg == SRC_ZERO) && !(so.kind == OPND_SPECIAL && so.reg == SRC_NULL)) {
        if (report)
            translator_fail(t, "vertex fetch with a register offset at 0x%x", in.offset);
        return false;
    }
    return vertex_fetch_place(t, in, slot, offset, previous, report, element, layout, first);
}

// What emit_vertex_fetch records about the element (before its own checks after that).
static void note_fetch(Translator& t, u32 element, bool typed, const FormatLayout& layout, u32 needed) {
    t.out->vertex_element_mask |= 1u << element;
    t.fetch_typed[element] = typed;
    t.fetch_class[element] = layout.value_class;
    if (needed > t.vs_fetch_components[element])
        t.vs_fetch_components[element] = (u8)needed;
}

// What emit_fetch_subroutine records: every element the subroutine loads, formatted, four components.
static bool note_fetch_subroutine(Translator& t, bool report) {
    for (u32 i = 0; i < t.info->element_count; i++) {
        if (!t.info->fetch_components[i])
            continue;
        FormatLayout layout;
        if (!vertex_format_layout(t.info->elements[i].format, &layout)) {
            if (report)
                translator_fail(t, "vertex element %u in format %u", i, t.info->elements[i].format);
            return false;
        }
        if (report && (t.out->vertex_element_mask & (1u << i)) && !t.fetch_typed[i]) {
            translator_fail(t, "vertex element %u fetched both raw and formatted", i);
            return false;
        }
        note_fetch(t, i, true, layout, 4);
    }
    return true;
}

static bool has_fetch_subroutine(const Translator& t) {
    for (u32 i = 0; i < t.info->element_count; i++)
        if (t.info->fetch_components[i])
            return true;
    return false;
}

// The elements the program fetches and how (from the instructions emission will see, with the tags it will
// see them with), then the input signature of write_declarations.
static bool prepare_vertex(IrTranslator& x) {
    Translator& t = x.t;
    const Program& p = t.program;
    TagState* tags = (TagState*)malloc(sizeof(TagState));
    if (!tags) {
        translator_fail(t, "out of memory");
        return false;
    }
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        *tags = t.block_entry[b];
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& in = p.insts[i];
            if ((in.enc == ENC_MUBUF || in.enc == ENC_MTBUF) && in.op != OP_BUFFER_GL0_INV &&
                in.op != OP_BUFFER_GL1_INV && tag_kind(tags->sgpr[in.src[1].reg & 127]) == TAG_VB_DESC) {
                u32 element = ~0u, first;
                FormatLayout layout;
                u32 slot = tag_payload(tags->sgpr[in.src[1].reg & 127]);
                bool typed = is_format_access(in.op);
                for (u32 d = 0; d < (typed ? 1 : buffer_dwords(in)); d++) {
                    u32 offset = (u32)in.mem.offset + 4 * d;
                    if (!vertex_fetch_element(t, in, slot, offset, element, false, &element, &layout, &first))
                        break;
                    note_fetch(t, element, typed, layout, typed ? 4 : first + 1);
                }
            } else if (in.op == OP_S_SWAPPC_B64 && has_fetch_subroutine(t)) {
                note_fetch_subroutine(t, false);
            }
            tags_transfer(t, *tags, in, i);
        }
    }
    free(tags);
    DxilSigElement* in = x.desc->inputs;
    u32 n = 0;
    memset(x.input_id, NO_ELEMENT, sizeof(x.input_id));
    for (u32 i = 0; i < t.info->element_count && i < 32; i++) {
        if (!(t.out->vertex_element_mask & (1u << i)))
            continue;
        u32 components = t.vs_fetch_components[i] > 4 ? 4 : t.vs_fetch_components[i];
        // element_hlsl_type: raw fetches and unsigned formats read uint, signed int, the rest float.
        DxilComponentType type = !t.fetch_typed[i] || t.fetch_class[i] == 1 ? DXIL_COMP_U32
                                 : t.fetch_class[i] == 2                    ? DXIL_COMP_I32
                                                                            : DXIL_COMP_F32;
        x.input_id[i] = (u8)n;
        add_element(x, in, &n,
                    sig_element("E", i, DXIL_SEM_ARBITRARY, type, DXIL_INTERP_UNDEFINED, components));
    }
    x.input_vertex_id = (u8)n;
    add_element(x, in, &n,
                sig_element("SV_VertexID", 0, DXIL_SEM_VERTEX_ID, DXIL_COMP_U32, DXIL_INTERP_UNDEFINED, 1));
    x.input_instance_id = (u8)n;
    add_element(
        x, in, &n,
        sig_element("SV_InstanceID", 0, DXIL_SEM_INSTANCE_ID, DXIL_COMP_U32, DXIL_INTERP_UNDEFINED, 1));
    if (t.failed)
        return false;
    // The input assembler's layout: a register per element, in order.
    for (u32 i = 0; i < n; i++)
        in[i].start_row = (u8)i;
    x.input_count = (u8)n;
    return true;
}

bool ti_graphics_prepare(IrTranslator& x) {
    Translator& t = x.t;
    if (t.info->stage == SHADER_GEOMETRY)
        return prepare_geometry(x);
    // Vertex and pixel shaders have no group shared memory on desktop (the ES's is its outputs).
    const Program& p = t.program;
    for (u32 b = 0; b < p.block_count && !t.info->es_item_dwords; b++) {
        if (!t.block_reached[b])
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& in = p.insts[i];
            if (in.enc == ENC_DS && in.op != OP_DS_BPERMUTE_B32 && in.op != OP_DS_SWIZZLE_B32 && !in.mem.gds) {
                translator_fail(t, "IR: %s at 0x%x: LDS in a %s shader", rdna_op_name(in.op), in.offset,
                                t.info->stage == SHADER_PIXEL ? "pixel" : "vertex");
                return false;
            }
        }
    }
    return t.info->stage == SHADER_PIXEL ? prepare_pixel(x) : prepare_vertex(x);
}

// --- the prologue ------------------------------------------------------------------------------------

static void zero_vars(IrTranslator& x, IrVar* vars, u32 count) {
    for (u32 i = 0; i < count; i++) {
        vars[i] = ir_var(x.m, IR_F32);
        ir_var_write(x.m, vars[i], x.kf(0.0f));
    }
}

void ti_graphics_prologue(IrTranslator& x) {
    Translator& t = x.t;
    const ShaderInfo& info = *t.info;
    bool pixel = info.stage == SHADER_PIXEL;
    // User SGPRs from the root constants; the console system values in s0..s7 have no desktop counterpart
    // and are 0 (as the rest).
    u32 first_user = info.gfx7 ? gfx7_first_root_sgpr(info) : CONSOLE_FIRST_ROOT_SGPR_GRAPHICS;
    for (u32 r = 0; r < 128; r++) {
        bool user = r >= first_user && r < mesh_user_end(info);
        ir_var_write(x.m, x.sgpr_var[r], user ? ti_user_data(x, r) : x.k(0));
    }
    // EXEC starts with the lanes that run; in pixel shaders, helper lanes are off until WQM.
    IrVal exec = x.k(0xFFFFFFFFu);
    if (pixel) {
        exec = x.sel(ir_dxop(x.m, DXOP_IsHelperLane, IR_I1, nullptr, 0), x.k(0), x.k(0xFFFFFFFFu));
        x.entry_live_exec = exec;
    }
    ir_var_write(x.m, x.sgpr_var[SRC_EXEC_LO], exec);
    ir_var_write(x.m, x.sgpr_var[SRC_EXEC_HI], exec);
    // Input VGPRs: the vertex and instance index, or the pixel's position, facing and coverage (the
    // geometry shader's: geometry_prologue).
    u32 vertex_vgpr = info.es_item_dwords ? ES_VERTEX_ID_VGPR : 0;
    u32 instance_vgpr = info.es_item_dwords ? ES_INSTANCE_ID_VGPR : 3;
    for (u32 r = 0; r < 256; r++) {
        IrVal init = x.k(0);
        if (info.stage == SHADER_VERTEX) {
            if (r == vertex_vgpr)
                init = load_input(x, x.input_vertex_id, 0, IR_I32);
            else if (r == instance_vgpr)
                init = load_input(x, x.input_instance_id, 0, IR_I32);
        } else if (pixel) {
            for (u32 i = PS_POS_X; i <= PS_POS_W; i++)
                if (t.ps_input_vgpr[i] == r)
                    init = x.as_u(load_input(x, 0, i - PS_POS_X, IR_F32));
            if (t.ps_input_vgpr[PS_FRONT_FACE] == r)
                init = x.sel(x.nonzero(load_input(x, x.input_front_face, 0, IR_I32)), x.k(0x3f800000u),
                             x.k(0xbf800000u));
            // The pixel's integer position, x in the low half and y in the high half.
            if (t.ps_input_vgpr[PS_POS_FIXED_PT] == r) {
                IrVal px = ir_cast(x.m, IR_FPTOUI, IR_I32, load_input(x, 0, 0, IR_F32));
                IrVal py = ir_cast(x.m, IR_FPTOUI, IR_I32, load_input(x, 0, 1, IR_F32));
                init = x.bor(px, x.shli(py, 16u));
            }
            if (t.ps_input_vgpr[PS_ANCILLARY] == r && x.input_layer != NO_ELEMENT)
                init = x.shli(x.as_u(load_input(x, x.input_layer, 0, IR_F32)), ANCILLARY_LAYER_SHIFT);
            if (t.ps_input_vgpr[PS_SAMPLE_COVERAGE] == r)
                init = ir_dxop(x.m, DXOP_Coverage, IR_I32, nullptr, 0);
        }
        ir_var_write(x.m, x.vgpr_var[r][0], init);
    }
    // Under a per-pixel quad sample mask, pixels the mask leaves no covered sample of are dropped, depth and
    // stencil writes included (the console masks them in the rasterizer, before any test).
    if (pixel && info.ps_quad_mask) {
        IrVal px = ir_cast(x.m, IR_FPTOUI, IR_I32, load_input(x, 0, 0, IR_F32));
        IrVal py = ir_cast(x.m, IR_FPTOUI, IR_I32, load_input(x, 0, 1, IR_F32));
        IrVal covered = x.band(ti_quad_sample_mask(x, px, py), ir_dxop(x.m, DXOP_Coverage, IR_I32, nullptr, 0));
        t.out->ps_discards = true;
        x.dx(DXOP_Discard, IR_VOID, x.eq(covered, x.k(0)));
    }
    if (info.es_item_dwords)
        geometry_prologue(x);
    // The geometry shader stores its outputs where it emits.
    x.store_outputs = !(pixel && t.ps_without_outputs) && info.stage != SHADER_GEOMETRY;
    if (pixel) {
        zero_vars(x, &x.out_target[0][0], 32);
        zero_vars(x, &x.out_depth, 1);
        for (IrVar& v : x.direct) {
            v = ir_var(x.m, IR_I32);
            ir_var_write(x.m, v, x.k(0));
        }
    } else {
        zero_vars(x, x.out_position, 4);
        zero_vars(x, x.out_clip, 8);
        zero_vars(x, x.out_cull, 8);
        zero_vars(x, &x.out_param[0][0], 128);
    }
}

// --- interpolation -----------------------------------------------------------------------------------

static IrVal attribute_at_vertex(IrTranslator& x, u32 element, u32 chan, u32 vertex) {
    IrVal args[4] = {x.k(element), x.k(0), x.k(chan), x.k(vertex)};
    return ir_dxop(x.m, DXOP_AttributeAtVertex, IR_F32, args, 4);
}

// Attribute interpolation (emit_interpolation). The desktop interpolates the attributes as declared, so
// the first step (P1: P0 + I * P10) is folded into the second (P2: + J * P20): only the final value is
// observable. Attributes read with several interpolations, and 16-bit halves (each half interpolated on
// its own), are declared flat and interpolated here with the barycentrics, as the HLSL's macros do.
bool ti_emit_interpolation(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    if (t.info->stage != SHADER_PIXEL) {
        translator_fail(t, "interpolation outside a pixel shader");
        return false;
    }
    u32 slot;
    Interpolation mode;
    bool half;
    if (!interpolation_read(t, in, true, &slot, &mode, &half))
        return false;
    if (in.op == OP_V_INTERP_P1_F32 || in.op == OP_V_INTERP_P1LL_F16)
        return true;
    u32 chan = in.attr_chan & 3;
    u32 element = x.input_id[slot];
    bool mixed = (t.out->ps_mixed_mask >> slot) & 1;
    if (element == NO_ELEMENT || chan >= x.desc->inputs[element].cols ||
        (mixed && mode != INTERP_FLAT && x.input_barycentrics == NO_ELEMENT)) {
        translator_fail(t, "IR: attribute %u read at 0x%x without its declaration", slot, in.offset);
        return false;
    }
    // GetAttributeAtVertex(p, 0) * b.x + GetAttributeAtVertex(p, 1) * b.y + GetAttributeAtVertex(p, 2) * b.z
    // (of the half's value, for 16-bit halves).
    IrVal value = IR_NONE;
    if (half || (mixed && mode != INTERP_FLAT)) {
        for (u32 v = 0; v < 3; v++) {
            IrVal a = attribute_at_vertex(x, element, chan, v);
            if (half)
                a = x.f16tof32(x.lshri(x.as_u(a), in.attr_high ? 16u : 0u));
            IrVal term = x.fmul(a, load_input(x, x.input_barycentrics, v, IR_F32));
            value = v ? x.fadd(value, term) : term;
        }
    } else {
        value = load_input(x, element, chan, IR_F32);
    }
    if (!half) {
        ti_write_vgpr(x, in, in.dst[0].reg, x.as_u(value));
        return true;
    }
    // The output modifier, then the clamp, before rounding to 16 bits. The result goes to the low half, or
    // the high half with op_sel bit 3; the other half is kept.
    static const f32 k_omod[4] = {1.0f, 2.0f, 4.0f, 0.5f};
    if (in.omod)
        value = x.fmul(value, x.kf(k_omod[in.omod & 3]));
    if (in.clamp)
        value = x.saturate(value);
    IrVal d = ti_vgpr(x, in.dst[0].reg);
    IrVal bits = ti_f16_narrow(x, value);
    if (in.op_sel & 8)
        ti_write_vgpr(x, in, in.dst[0].reg, x.bor(x.band(d, x.k(0xFFFFu)), x.shli(bits, 16u)));
    else
        ti_write_vgpr(x, in, in.dst[0].reg, x.bor(x.band(d, x.k(0xFFFF0000u)), bits));
    return true;
}

// --- exports -----------------------------------------------------------------------------------------

// Writes hardware distance `d` (`value`) to the array's component if the array has one for it.
static bool export_distance(IrTranslator& x, const DistanceArray& a, IrVar* vars, u32 d, IrVal value) {
    if (d < a.first || d >= a.first + a.count)
        return false;
    ir_var_write(x.m, vars[d - a.first], (a.mask >> d) & 1 ? value : x.kf(0.0f));
    return true;
}

// A position export after pos0 (`pos` 1..4): its components go to the clip and cull distances they are
// (export_distances).
static bool export_distances(IrTranslator& x, u32 pos, const IrVal c[4]) {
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
    if (clip.count + cull.count > 8) {
        translator_fail(t, "%u clip and %u cull distances declared (PA_CL_VS_OUT_CNTL 0x%08x)", clip.count,
                        cull.count, cntl);
        return false;
    }
    for (u32 i = 0; i < 4; i++) {
        if (export_distance(x, clip, x.out_clip, base + i, c[i]))
            t.clip_written = true;
        if (export_distance(x, cull, x.out_cull, base + i, c[i]))
            t.cull_written = true;
    }
    return true;
}

static bool emit_vertex_export(IrTranslator& x, u32 target, const IrVal c[4]) {
    Translator& t = x.t;
    if (target == EXP_POS0) {
        t.position_exported = 1;
        for (u32 i = 0; i < 4; i++)
            ir_var_write(x.m, x.out_position[i], c[i]);
    } else if (target > EXP_POS0 && target < EXP_POS0 + 5) {
        if (!export_distances(x, target - EXP_POS0, c))
            return false;
    } else if (target >= EXP_PARAM0) {
        u32 n = target - EXP_PARAM0;
        if (n >= 32) {
            translator_fail(t, "vertex export to param%u", n);
            return false;
        }
        t.out->vs_param_mask |= 1u << n;
        for (u32 i = 0; i < 4; i++)
            ir_var_write(x.m, x.out_param[n][i], c[i]);
        if (t.info->flat_remap[n]) {
            u32 d = t.info->flat_remap[n] - 1;
            if (d < 32) {
                t.out->vs_param_mask |= 1u << d;
                for (u32 i = 0; i < 4; i++)
                    ir_var_write(x.m, x.out_param[d][i], c[i]);
            }
        }
    } else {
        translator_fail(t, "vertex export to target %u", target);
        return false;
    }
    return true;
}

// SPI_SHADER_COL_FORMAT's export formats: what a pixel export carries for its render target.
enum ExportFormat : u32 {
    EXPORT_ZERO = 0,     // nothing: the target isn't written
    EXPORT_32_R = 1,     // red as a 32-bit value
    EXPORT_32_GR = 2,    // red, green
    EXPORT_32_AR = 3,    // red, alpha
    EXPORT_FP16 = 4,     // four halves, compressed
    EXPORT_UNORM16 = 5,  // four 16-bit unorms, compressed
    EXPORT_SNORM16 = 6,  // four 16-bit snorms, compressed
    EXPORT_UINT16 = 7,   // four 16-bit unsigned integers, compressed
    EXPORT_SINT16 = 8,   // four 16-bit signed integers, compressed
    EXPORT_32_ABGR = 9,  // four 32-bit values
};

// The four components a pixel export gives render target `target`, decoded as its export format says: the
// console's pixel shaders convert their colours to the format the render target's blending and number type
// need (v_cvt_pknorm_u16 and the like), and the colour buffer reads the export that way. Returns false if the
// target isn't written. Integer exports (UINT16, SINT16) give their integers' bits, as floats' bits: the
// target's output is declared integer (Translator::target_integer).
static bool decode_target_export(IrTranslator& x, const RdnaInst& in, u32 format, bool integer, IrVal c[4]) {
    const RdnaExport& e = in.exp;
    // Components the export leaves out read (0, 0, 0, 1): integers for an integer target.
    IrVal zero = x.kf(0.0f), one = integer ? x.as_f(x.k(1)) : x.kf(1.0f);
    // A component's register, or 0 where disabled (disabled fields name no register).
    IrVal reg[4];
    for (u32 i = 0; i < 4; i++)
        reg[i] = (e.enable & (1u << i)) ? ti_vgpr(x, in.src[i].reg) : x.k(0);
    if (e.compressed) {
        // Two registers, two 16-bit components each.
        IrVal lo = (e.enable & 3u) ? ti_vgpr(x, in.src[0].reg) : x.k(0);
        IrVal hi = (e.enable & 0xCu) ? ti_vgpr(x, in.src[1].reg) : x.k(0);
        IrVal halves[4] = {x.band(lo, x.k(0xFFFFu)), x.lshri(lo, 16u), x.band(hi, x.k(0xFFFFu)), x.lshri(hi, 16u)};
        for (u32 i = 0; i < 4; i++) {
            IrVal h = halves[i];
            IrVal sext = x.ashri(x.shli(h, 16u), 16u);
            switch (format) {
            case EXPORT_UNORM16:
                c[i] = x.fdiv(ir_cast(x.m, IR_UITOFP, IR_F32, h), x.kf(65535.0f));
                break;
            case EXPORT_SNORM16:
                c[i] = x.fmax(x.fdiv(ir_cast(x.m, IR_SITOFP, IR_F32, sext), x.kf(32767.0f)), x.kf(-1.0f));
                break;
            case EXPORT_UINT16:
                c[i] = x.as_f(h);
                break;
            case EXPORT_SINT16:
                c[i] = x.as_f(sext);
                break;
            default: // FP16 (and formats a compressed export doesn't come with)
                c[i] = x.f16tof32(h);
                break;
            }
        }
        return format != EXPORT_ZERO;
    }
    switch (format) {
    case EXPORT_ZERO:
        return false;
    case EXPORT_32_R:
        c[0] = x.as_f(reg[0]), c[1] = zero, c[2] = zero, c[3] = one;
        return true;
    case EXPORT_32_GR:
        c[0] = x.as_f(reg[0]), c[1] = x.as_f(reg[1]), c[2] = zero, c[3] = one;
        return true;
    case EXPORT_32_AR:
        // Alpha comes in the second component (or the fourth, where that is the one enabled).
        c[0] = x.as_f(reg[0]), c[1] = zero, c[2] = zero;
        c[3] = x.as_f((e.enable & 8u) ? reg[3] : reg[1]);
        return true;
    default:
        for (u32 i = 0; i < 4; i++)
            c[i] = (e.enable & (1u << i)) ? x.as_f(reg[i]) : zero;
        return true;
    }
}

bool ti_emit_export(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    const RdnaExport& e = in.exp;
    u32 target = e.target;
    if (t.info->stage == SHADER_MESH)
        return ti_mesh_export(x, in);
    if (t.info->stage != SHADER_VERTEX && t.info->stage != SHADER_PIXEL) {
        translator_fail(t, "export from a %s shader",
                        t.info->stage == SHADER_GEOMETRY ? "geometry" : "compute");
        return false;
    }
    if (t.info->es_item_dwords) {
        translator_fail(t, "export from a vertex shader that feeds a geometry shader");
        return false;
    }
    IrVal c[4];
    for (u32 i = 0; i < 4; i++) {
        // Disabled components name no register (their fields hold 0x80).
        if (!(e.enable & (1u << i))) {
            c[i] = x.kf(0.0f);
            continue;
        }
        IrVal reg = ti_vgpr(x, in.src[e.compressed ? i / 2 : i].reg);
        c[i] = e.compressed ? x.f16tof32(x.lshri(reg, (i & 1) * 16)) : x.as_f(reg);
    }
    if (t.info->stage == SHADER_VERTEX)
        return emit_vertex_export(x, target, c);
    // Lanes without EXEC at the last export are killed when it carries the valid mask.
    if (e.done && e.valid_mask) {
        t.out->ps_discards = true;
        IrVal killed = x.lnot(ti_exec_cond(x));
        ti_flush_directory_miss(x, killed);
        x.dx(DXOP_Discard, IR_VOID, killed);
    }
    if (target < 8) {
        // A pipeline whose register is all zeros exports to no target; programs described without it (tests,
        // dumps of older builds) have none, and get their exports as they come.
        u32 formats = t.info->ps_color_format ? t.info->ps_color_format : 0x99999999u;
        u32 format = (formats >> (target * 4)) & 0xFu;
        // 16-bit integer exports say so; 32-bit ones carry whatever the target holds, which the pipeline's
        // target formats tell (ShaderInfo::ps_integer_targets).
        u8 integer = format == EXPORT_UINT16 ? 1 : format == EXPORT_SINT16 ? 2 : 0;
        bool wide = format == EXPORT_32_R || format == EXPORT_32_GR || format == EXPORT_32_AR ||
                    format == EXPORT_32_ABGR;
        if (wide && !e.compressed)
            integer = (u8)((t.info->ps_integer_targets >> (target * 2)) & 3u);
        if (!decode_target_export(x, in, format, integer != 0, c))
            return true; // the target takes nothing from this program
        t.out->ps_target_mask |= 1u << target;
        t.target_compressed[target] = e.compressed;
        t.target_integer[target] = integer;
        for (u32 i = 0; i < 4; i++)
            ir_var_write(x.m, x.out_target[target][i], c[i]);
    } else if (target == EXP_MRTZ) {
        if (e.enable & 1) {
            t.out->ps_writes_depth = true;
            ir_var_write(x.m, x.out_depth, c[0]);
        }
        if (e.enable & ~1u) {
            translator_fail(t, "depth export with stencil or sample mask");
            return false;
        }
    } else if (target != EXP_NULL) {
        translator_fail(t, "pixel export to target %u", target);
        return false;
    }
    return true;
}

// --- vertex fetches ----------------------------------------------------------------------------------

// A fetched component: the element's (formatted elements of float formats read as floats, the others as
// integers), as bits.
static IrVal element_component(IrTranslator& x, u32 element, u32 component) {
    Translator& t = x.t;
    if (t.fetch_typed[element] && t.fetch_class[element] == 0)
        return x.as_u(load_input(x, x.input_id[element], component, IR_F32));
    return load_input(x, x.input_id[element], component, IR_I32);
}

bool ti_emit_vertex_fetch(IrTranslator& x, const RdnaInst& in, u32 slot) {
    Translator& t = x.t;
    bool typed = is_format_access(in.op);
    u32 dwords = buffer_dwords(in);
    // A formatted fetch converts components of one element; a raw one is placed a dword at a time
    // (vertex_fetch_place).
    u32 element = ~0u;
    for (u32 d = 0; d < (typed ? 1 : dwords); d++) {
        u32 first;
        FormatLayout layout;
        if (!vertex_fetch_element(t, in, slot, (u32)in.mem.offset + 4 * d, element, true, &element, &layout,
                                  &first))
            return false;
        if ((t.out->vertex_element_mask & (1u << element)) && t.fetch_typed[element] != typed) {
            translator_fail(t, "vertex element %u fetched both raw and formatted", element);
            return false;
        }
        u32 count = typed ? dwords : 1;
        note_fetch(t, element, typed, layout, typed ? 4 : first + 1);
        if (first + count > 4) {
            translator_fail(t, "vertex fetch past its element at 0x%x", in.offset);
            return false;
        }
        if (x.input_id[element] == NO_ELEMENT || t.vs_fetch_components[element] > 4) {
            translator_fail(t, "IR: vertex element %u fetched at 0x%x without its declaration", element,
                            in.offset);
            return false;
        }
        for (u32 i = 0; i < count; i++) {
            u32 c = typed ? (first + i < layout.components ? layout.order[first + i] : first + i) : first;
            ti_write_vgpr(x, in, in.dst[0].reg + d + i, element_component(x, element, c & 3));
        }
    }
    return true;
}

bool ti_emit_fetch_subroutine(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    if (t.info->stage != SHADER_VERTEX || !has_fetch_subroutine(t)) {
        translator_fail(t, "s_swappc_b64 at 0x%x without a fetch subroutine to call", in.offset);
        return false;
    }
    if (!note_fetch_subroutine(t, true))
        return false;
    for (u32 i = 0; i < t.info->element_count; i++) {
        u32 count = t.info->fetch_components[i];
        if (!count)
            continue;
        if (x.input_id[i] == NO_ELEMENT) {
            translator_fail(t, "IR: vertex element %u fetched at 0x%x without its declaration", i, in.offset);
            return false;
        }
        FormatLayout layout;
        vertex_format_layout(t.info->elements[i].format, &layout);
        for (u32 c = 0; c < count; c++) {
            u32 component = c < layout.components ? layout.order[c] : c;
            ti_write_vgpr(x, in, t.info->fetch_vgpr[i] + c, element_component(x, i, component & 3));
        }
    }
    // The return address, which the subroutine jumps back to, or what it leaves there (see tags_transfer).
    ti_write_sgpr(x, in.dst[0], 0,
                  t.info->gfx7_uses ? ti_user_data(x, t.info->parameters[0].sgpr) : x.k(in.offset + 4));
    ti_write_sgpr(x, in.dst[0], 1, x.k(0));
    return true;
}

// --- outputs -----------------------------------------------------------------------------------------

// The output signature of write_declarations, after emission: what the program exports.
static bool output_signature(IrTranslator& x, u32* count) {
    Translator& t = x.t;
    const ShaderInfo& info = *t.info;
    DxilSigElement* out = x.desc->outputs;
    u32 n = 0;
    if (info.stage == SHADER_PIXEL) {
        if (t.ps_without_outputs) {
            *count = 0;
            return true; // no output struct: main returns nothing
        }
        for (u32 i = 0; i < 8; i++) {
            if (!(t.out->ps_target_mask & (1u << i)))
                continue;
            static const DxilComponentType k_types[3] = {DXIL_COMP_F32, DXIL_COMP_U32, DXIL_COMP_I32};
            DxilSigElement e = sig_element("SV_Target", i, DXIL_SEM_TARGET, k_types[t.target_integer[i] % 3],
                                           DXIL_INTERP_UNDEFINED, 4);
            e.start_row = (u8)i;
            add_element(x, out, &n, e);
        }
        if (t.out->ps_writes_depth) {
            DxilSigElement e =
                sig_element("SV_Depth", 0, DXIL_SEM_DEPTH, DXIL_COMP_F32, DXIL_INTERP_UNDEFINED, 1);
            e.start_row = DXIL_SIG_UNALLOCATED;
            add_element(x, out, &n, e);
        }
        if (!t.out->ps_target_mask && !t.out->ps_writes_depth) {
            // An empty struct cannot be a return type: the HLSL declares a target nothing binds.
            DxilSigElement e =
                sig_element("SV_Target", 7, DXIL_SEM_TARGET, DXIL_COMP_F32, DXIL_INTERP_UNDEFINED, 4);
            e.start_row = 7;
            add_element(x, out, &n, e);
        }
        *count = n;
        return !t.failed;
    }
    if (info.es_item_dwords) {
        add_item_elements(x, out, &n);
        *count = n;
        return !t.failed && pack_signature(x, out, n);
    }
    add_element(
        x, out, &n,
        sig_element(k_position, 0, DXIL_SEM_POSITION, DXIL_COMP_F32, DXIL_INTERP_LINEAR_NOPERSPECTIVE, 4));
    // Parameters precede clip/cull distances so P0..Pn stay at the same register rows as a pixel shader
    // that doesn't declare SV_ClipDistance / SV_CullDistance.
    for (u32 i = 0; i < 32; i++)
        if (t.out->vs_param_mask & (1u << i))
            add_element(x, out, &n,
                        sig_element("P", i, DXIL_SEM_ARBITRARY, DXIL_COMP_F32, DXIL_INTERP_LINEAR, 4));
    static const char* const k_names[2] = {"SV_ClipDistance", "SV_CullDistance"};
    static const DxilSemanticKind k_kinds[2] = {DXIL_SEM_CLIP_DISTANCE, DXIL_SEM_CULL_DISTANCE};
    bool written[2] = {t.clip_written, t.cull_written};
    u32 masks[2] = {clip_distance_mask(info.vs_out_cntl), cull_distance_mask(info.vs_out_cntl)};
    for (u32 k = 0; k < 2; k++) {
        if (!written[k])
            continue;
        u32 count_k = distance_array(masks[k]).count;
        add_element(x, out, &n,
                    sig_element(k_names[k], 0, k_kinds[k], DXIL_COMP_F32, DXIL_INTERP_LINEAR,
                                count_k > 4 ? 4 : count_k));
        if (count_k > 4)
            add_element(
                x, out, &n,
                sig_element(k_names[k], 1, k_kinds[k], DXIL_COMP_F32, DXIL_INTERP_LINEAR, count_k - 4));
    }
    if (t.failed || !pack_signature(x, out, n))
        return false;
    *count = n;
    return true;
}

bool ti_graphics_finish(IrTranslator& x) {
    Translator& t = x.t;
    if (t.info->stage == SHADER_GEOMETRY) {
        x.desc->desc.inputs = {x.desc->inputs, x.input_count};
        return true; // the signatures are prepare_geometry's
    }
    if (t.info->stage == SHADER_VERTEX && !t.position_exported && !t.info->es_item_dwords) {
        translator_fail(t, "vertex shader without a position export");
        return false;
    }
    u32 count = 0;
    if (!output_signature(x, &count))
        return false;
    x.desc->desc.outputs = {x.desc->outputs, count};
    x.desc->desc.inputs = {x.desc->inputs, x.input_count};
    // Desktop input formats for the fetched elements (emit_program). The input signature was laid out before
    // emission (prepare_vertex): each element must be declared as wide as emission fetched it, or the
    // desktop format and the declaration would disagree.
    for (u32 i = 0; i < t.info->element_count && i < 32; i++) {
        if (!(t.out->vertex_element_mask & (1u << i)))
            continue;
        u32 components = t.vs_fetch_components[i] > 4 ? 4 : t.vs_fetch_components[i];
        if (x.input_id[i] == NO_ELEMENT || x.desc->inputs[x.input_id[i]].cols != components) {
            translator_fail(t, "IR: vertex element %u fetched with %u components, declared otherwise", i,
                            components);
            return false;
        }
        t.out->element_format[i] =
            t.fetch_typed[i] ? t.info->elements[i].format : raw_element_format(t.vs_fetch_components[i]);
    }
    return true;
}

// Stores every component of every declared output. The clip and cull arrays' components are the
// distances' variables from the array's start (an element per four).
void ti_graphics_exit(IrTranslator& x) {
    const DxilSignature& s = x.desc->desc.outputs;
    // The ES's outputs are its item.
    for (u32 d = 0; is_es(*x.t.info) && d < x.t.info->es_item_dwords; d++)
        ir_var_write(x.m, x.out_param[d / 4][d % 4], x.as_f(ir_load(x.m, x.geometry_lds, x.k(d))));
    for (u32 id = 0; id < s.count; id++) {
        const DxilSigElement& e = s.elements[id];
        for (u32 c = 0; c < e.cols; c++) {
            IrVar var;
            switch (e.kind) {
            case DXIL_SEM_POSITION:
                var = x.out_position[c];
                break;
            case DXIL_SEM_CLIP_DISTANCE:
                var = x.out_clip[e.semantic_index * 4 + c];
                break;
            case DXIL_SEM_CULL_DISTANCE:
                var = x.out_cull[e.semantic_index * 4 + c];
                break;
            case DXIL_SEM_TARGET:
                var = x.out_target[e.semantic_index & 7][c];
                break;
            case DXIL_SEM_DEPTH:
                var = x.out_depth;
                break;
            default:
                var = x.out_param[e.semantic_index & 31][c];
                break;
            }
            IrVal value = ir_var_read(x.m, var);
            // Integer outputs store the bits their variables hold.
            if (e.component_type == DXIL_COMP_U32 || e.component_type == DXIL_COMP_I32)
                value = x.as_u(value);
            store_output(x, id, c, value);
        }
    }
}

// Operations vertex shaders can't run on desktop: those that need derivatives (implicit LODs) or quads.
// The HLSL front end translates them all the same and DXC refuses the program.
static bool needs_quads(u32 op) {
    switch (op) {
    case DXOP_Sample:
    case DXOP_SampleBias:
    case DXOP_SampleCmp:
    case DXOP_CalculateLOD:
    case DXOP_DerivCoarseX:
    case DXOP_DerivCoarseY:
    case DXOP_DerivFineX:
    case DXOP_DerivFineY:
    case DXOP_QuadOp:
    case DXOP_QuadReadLaneAt:
        return true;
    default:
        return false;
    }
}

bool ti_graphics_describe(IrTranslator& x, DxilShaderDesc& s) {
    Translator& t = x.t;
    IrModule* m = x.m;
    bool pixel = t.info->stage == SHADER_PIXEL;
    u8 used[IR_SHADER_MAX_ELEMENTS] = {};
    for (u32 b = 0; b < ir_block_count(m); b++) {
        u32 n = ir_inst_count(m, b);
        for (u32 i = 0; i < n; i++) {
            IrInstView in = ir_inst(m, b, i);
            if (in.opcode != IR_OP_DXOP)
                continue;
            if (!pixel && needs_quads(in.aux)) {
                snprintf(t.out->error, sizeof(t.out->error),
                         "IR: dx.op %u needs quads (derivatives), which only pixel shaders have", in.aux);
                return false;
            }
            if (in.aux != DXOP_LoadInput)
                continue;
            // args: opcode, element, row, column, vertex axis.
            u64 id = 0, col = 0;
            ir_const_value(m, in.args[1], &id);
            ir_const_value(m, in.args[3], &col);
            if (id < IR_SHADER_MAX_ELEMENTS)
                used[id] |= (u8)(1u << (col & 3));
        }
    }
    for (u32 i = 0; i < x.input_count; i++)
        x.desc->inputs[i].used_mask = used[i] ? used[i] : (u8)DXIL_SIG_USED_NONE;
    s.kind = pixel                              ? DXIL_SHADER_PIXEL
             : t.info->stage == SHADER_GEOMETRY ? DXIL_SHADER_GEOMETRY
                                                : DXIL_SHADER_VERTEX;
    if (t.info->stage == SHADER_GEOMETRY) {
        static const u8 k_primitive[7] = {0, 1, 2, 3, 6, 0, 7}; // by input vertices (D3D_PRIMITIVE)
        static const u8 k_topology[4] = {0, 1, 3, 5};           // by topology type (D3D_PRIMITIVE_TOPOLOGY)
        s.gs_input_primitive = k_primitive[t.info->gs_input_vertices];
        s.gs_output_topology = k_topology[t.info->gs_output_topology & 3];
        s.max_vertices = t.info->gs_max_vertices;
    }
    // Console helper lanes are lanes like any other once whole quad mode turns them on: lane reads, DPP
    // and wave reductions see them (derivatives made by hand from quad neighbours, at triangle edges).
    // Desktop wave ops leave them out unless the shader says otherwise (shader model 6.7). Which lanes run
    // is the translation's EXEC, as for every other lane.
    if (pixel && t.target->helper_lane_waves) {
        s.sm_minor = 7;
        s.wave_ops_include_helper_lanes = true;
    }
    s.inputs = {x.desc->inputs, x.input_count};
    if (x.input_barycentrics != NO_ELEMENT && pixel)
        s.flags |= DXIL_FLAG_BARYCENTRICS;
    // Depth and stencil tests before the program, as the console runs them (see
    // ShaderInfo::ps_db_shader_control): never for a program writing depth, which the tests need first.
    const u32 depth_before_shader = 1u << 12, exports = 0x7u | 1u << 8;
    const u32 order = 3u << 4, early_then_late = 1u << 4, may_kill = 1u << 6;
    u32 dbsc = t.info->ps_db_shader_control;
    // Early by itself for a program that kills nothing and stores nothing. Left to the desktop driver the
    // tests would be late: it sees our discard of lanes without EXEC and our diagnostic counters.
    bool early = (dbsc & depth_before_shader) ||
                 ((dbsc & (order | may_kill)) == early_then_late && !t.writes_memory);
    // Not under a quad sample mask either: its dropped pixels must not reach depth and stencil.
    if (pixel && early && !(dbsc & exports) && !t.out->ps_writes_depth && !t.info->ps_quad_mask)
        s.flags |= DXIL_FLAG_EARLY_DEPTH_STENCIL;
    return true;
}
