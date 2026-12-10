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
        *mode = interpolation_of(t, in.src[0].reg);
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
    for (u32 i = 0; i < ARRAY_COUNT(k_untranslated); i++) {
        if (ps_input_live(t, k_untranslated[i])) {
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
    x.input_barycentrics = x.input_front_face = NO_ELEMENT;
    add_element(
        x, in, &n,
        sig_element(k_position, 0, DXIL_SEM_POSITION, DXIL_COMP_F32, DXIL_INTERP_LINEAR_NOPERSPECTIVE, 4));
    // Linked attributes (see ShaderInfo::ps_input_param) go in export order, after placeholders for the
    // exports before them no attribute reads. Multiple PS slots mapped to the same VS export share one
    // signature element (avoiding duplicate P<param> semantics).
    u32 linked_end = 0;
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
    // Vertex and pixel shaders have no group shared memory on desktop.
    const Program& p = t.program;
    for (u32 b = 0; b < p.block_count; b++) {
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
    for (u32 r = 0; r < 128; r++) {
        bool user = r >= CONSOLE_FIRST_ROOT_SGPR_GRAPHICS && r < mesh_user_end(info);
        ir_var_write(x.m, x.sgpr_var[r], user ? ti_user_data(x, r) : x.k(0));
    }
    // EXEC starts with the lanes that run; in pixel shaders, helper lanes are off until WQM.
    IrVal exec = x.k(0xFFFFFFFFu);
    if (pixel)
        exec = x.sel(ir_dxop(x.m, DXOP_IsHelperLane, IR_I1, nullptr, 0), x.k(0), x.k(0xFFFFFFFFu));
    ir_var_write(x.m, x.sgpr_var[SRC_EXEC_LO], exec);
    ir_var_write(x.m, x.sgpr_var[SRC_EXEC_HI], exec);
    // Input VGPRs: the vertex and instance index, or the pixel's position, facing and coverage.
    for (u32 r = 0; r < 256; r++) {
        IrVal init = x.k(0);
        if (!pixel) {
            if (r == 0)
                init = load_input(x, x.input_vertex_id, 0, IR_I32);
            else if (r == 3)
                init = load_input(x, x.input_instance_id, 0, IR_I32);
        } else {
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
            if (t.ps_input_vgpr[PS_SAMPLE_COVERAGE] == r)
                init = ir_dxop(x.m, DXOP_Coverage, IR_I32, nullptr, 0);
        }
        ir_var_write(x.m, x.vgpr_var[r][0], init);
    }
    x.store_outputs = !(pixel && t.ps_without_outputs);
    if (pixel) {
        zero_vars(x, &x.out_target[0][0], 32);
        zero_vars(x, &x.out_depth, 1);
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
        translator_fail(t, "export from a compute shader");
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
        x.dx(DXOP_Discard, IR_VOID, x.lnot(ti_exec_cond(x)));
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
    // The return address, which the subroutine jumps back to.
    ti_write_sgpr(x, in.dst[0], 0, x.k(in.offset + 4));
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
    if (t.info->stage == SHADER_VERTEX && !t.position_exported) {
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
                         "IR: dx.op %u needs quads (derivatives), which vertex shaders don't have", in.aux);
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
    s.kind = pixel ? DXIL_SHADER_PIXEL : DXIL_SHADER_VERTEX;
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
    u32 dbsc = t.info->ps_db_shader_control;
    if (pixel && (dbsc & depth_before_shader) && !(dbsc & exports) && !t.out->ps_writes_depth)
        s.flags |= DXIL_FLAG_EARLY_DEPTH_STENCIL;
    return true;
}
