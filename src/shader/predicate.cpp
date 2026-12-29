// Compute front end. Plan the wave/individual-lane boundary before constructing SSA.
// A wave instruction is a convergence point, not just another use of the EXEC register.
#include <stdlib.h>

#include "shader/translate_ir_internal.h"

namespace {
// This is a type preference, not a reinterpretation of the guest ISA. Registers with
// mixed producers keep their integer representation; moves are representation-neutral.
bool float_result(RdnaOp op) {
    switch (op) {
    case OP_V_ADD_F32:
    case OP_V_SUB_F32:
    case OP_V_SUBREV_F32:
    case OP_V_MUL_F32:
    case OP_V_MUL_LEGACY_F32:
    case OP_V_FMA_F32:
    case OP_V_FMAC_F32:
    case OP_V_FMAC_LEGACY_F32:
    case OP_V_MAD_F32:
    case OP_V_MAD_LEGACY_F32:
    case OP_V_RCP_F32:
    case OP_V_RSQ_F32:
    case OP_V_SQRT_F32:
    case OP_V_MIN_F32:
    case OP_V_MAX_F32:
    case OP_V_MIN3_F32:
    case OP_V_MAX3_F32:
    case OP_V_MED3_F32:
    case OP_V_CVT_F32_I32:
    case OP_V_CVT_F32_U32:
    case OP_V_LOG_F32:
    case OP_V_EXP_F32:
    case OP_V_FRACT_F32:
    case OP_V_FLOOR_F32:
        return true;
    default:
        return false;
    }
}

// A straight-line sequence of these operations can be transposed from instruction-major
// to lane-major order, even when two guest lanes share one host thread. In particular no
// lane can observe another's partial results. A packed mask read would need a ballot.
bool local(Translator& t, const RdnaInst& in) {
    if (!ti_local_valu(in) || in.dst[0].kind != OPND_VGPR || in.dst[1].kind != OPND_NONE ||
        whole_wave(t, in) || picks_registers_at_run_time(in.op) ||
        in.op == OP_V_MBCNT_LO_U32_B32 || in.op == OP_V_MBCNT_HI_U32_B32)
        return false;
    for (u32 j = 0; j < in.num_src; j++) {
        const RdnaOperand& src = in.src[j];
        if (src.kind == OPND_SPECIAL && (src.reg == SRC_EXECZ || src.reg == SRC_VCCZ))
            return false;
        if (is_scalar_register(src) && !mask_position(in, j))
            for (u32 k = 0; k < (src.count ? src.count : 1u); k++)
                if (sgpr_is_mask(t, (src.reg + k) & 127))
                    return false;
    }
    return true;
}

// Scalar loads are wave-wide. They can live in a lane arm only if their definitions
// cannot escape it. Ordinary vector reads still use the shared bounds and access guards.
bool arm_read(const Translator& t, const RdnaInst& in, u32 join) {
    if ((in.op >= OP_S_LOAD_DWORD && in.op <= OP_S_LOAD_DWORDX16) ||
        (in.op >= OP_S_BUFFER_LOAD_DWORD && in.op <= OP_S_BUFFER_LOAD_DWORDX16)) {
        const RdnaOperand& d = in.dst[0];
        if (d.kind != OPND_SGPR || d.reg + d.count > SRC_EXEC_LO || !d.count)
            return false;
        for (u32 j = 0; j < d.count; j++)
            if (sgpr_live_in(t, join, d.reg + j))
                return false;
        return true;
    }
    if (in.dst[0].kind != OPND_VGPR || in.mem.tfe || in.mem.lwe || in.mem.lds)
        return false;
    if (in.enc == ENC_MUBUF || in.enc == ENC_MTBUF)
        return !stores_data(in) && !is_cache_invalidation(in.op);
    if (in.enc != ENC_MIMG)
        return false;
    ImageForm form = image_form(in.op);
    return form.load || ((form.sample || form.gather) && (form.lod || form.lod_zero || form.grad));
}

// An arm must be single-entry and reconverge before any cross-lane observer. Use the
// original edge for reconvergence so the existing sealed-block builder creates the phis.
void plan_skip(IrTranslator& x, u32 b) {
    const Program& p = x.t.program;
    const Block& head = p.blocks[b];
    RdnaOp op = p.insts[head.end - 1].op;
    if (op != OP_S_CBRANCH_EXECZ && op != OP_S_CBRANCH_EXECNZ)
        return;
    s32 arm = head.next[op == OP_S_CBRANCH_EXECZ], join = head.next[op == OP_S_CBRANCH_EXECNZ];
    if (arm < 0 || join < 0 || arm == join || x.rpo_index[b] >= x.rpo_index[arm] ||
        x.rpo_index[arm] >= x.rpo_index[join] || x.edges_expected[arm] != 1)
        return;
    const Block& body = p.blocks[arm];
    if (body.next[0] != join || body.next[1] >= 0 || !x.t.exec_version ||
        !x.t.exec_version[head.end - 1] || x.t.exec_version[head.end - 1] != x.t.exec_version[body.first])
        return;
    for (u32 i = body.first; i < body.end; i++) {
        RdnaOp op_i = p.insts[i].op;
        if (!x.pred.steps[i].local && op_i != OP_S_BRANCH && op_i != OP_S_NOP && op_i != OP_S_WAITCNT &&
            !arm_read(x.t, p.insts[i], join))
            return;
    }
    x.pred.steps[head.end - 1].skip = true;
    x.pred.steps[body.first].arm = true;
}
} // namespace

bool predicate_plan(IrTranslator& x, const u32* rpo, u32 reached) {
    Translator& t = x.t;
    const Program& p = t.program;
    x.pred.steps = (PredicateStep*)calloc(p.count, sizeof(PredicateStep));
    if (!x.pred.steps)
        return false;
    u8 producers[256] = {};
    for (u32 n = 0; n < reached; n++) {
        u32 b = rpo[n];
        const Block& block = p.blocks[b];
        t.tags = t.block_entry[b];
        u32 first = block.first, guarded = 0;
        for (u32 i = block.first; i < block.end; i++) {
            const RdnaInst& in = p.insts[i];
            tags_prepare(t.tags, in);
            bool input = stores_data(in) && !(in.mem.glc && (is_image_atomic(in.op) || is_buffer_atomic(in.op)));
            for (const RdnaOperand& d : in.dst) {
                if (input || d.kind != OPND_VGPR || in.op == OP_V_MOV_B32)
                    continue;
                for (u32 k = 0; k < (d.count ? d.count : 1u); k++)
                    producers[(d.reg + k) & 255] |= float_result(in.op) ? 1 : 2;
            }
            PredicateStep& step = x.pred.steps[i];
            step.local = local(t, in);
            if (step.local && t.exec_version && t.exec_version[i]) {
                if (t.exec_version[first] != t.exec_version[i]) {
                    first = i;
                    guarded = 0;
                }
                // Until an EXEC definition or a wave observer, all operations share the
                // same symbolic predicate. Only form a region when it coalesces guards.
                guarded += !t.lane_write[i];
                if (guarded > 1)
                    x.pred.steps[first].end = i + 1;
            } else {
                first = i + 1;
                guarded = 0;
            }
            tags_transfer(t, t.tags, in, i);
        }
    }
    for (u32 r = 0; r < 256; r++)
        x.pred.floating[r] = producers[r] == 1;
    for (u32 n = 0; n < reached; n++)
        plan_skip(x, rpo[n]);
    return true;
}

// Check the lowered operations too: an operand conversion can hide a ballot.
void predicate_check_convergence(IrTranslator& x, IrBlock block) {
    for (u32 i = 0; i < ir_inst_count(x.m, block); i++) {
        IrInstView op = ir_inst(x.m, block, i);
        if (op.opcode == IR_OP_DXOP && (ti_wave_op(op.aux) || op.aux == DXOP_Barrier)) {
            translator_fail(x.t, "IR: wave operation in lane region at 0x%x", x.t.inst_offset);
            return;
        }
    }
}

// Materialize each predicate once. Within a region every definition is unconditional;
// registers not read after reconvergence need no join at all. The second half starts
// from the same semantic state, but owns disjoint VGPR variables.
static void region(IrTranslator& x, u32 first, u32 end) {
    Translator& t = x.t;
    if (t.lanes == 2)
        x.region_tags = t.tags;
    for (u32 h = 0; h < t.lanes && !t.failed; h++) {
        if (h)
            t.tags = x.region_tags;
        t.half = (u8)h;
        // Leave conditional definitions pending across arithmetic regions and
        // ordinary reads. Merge only at an observer outside their active set.
        x.pred.in_region = true;
        for (u32 i = first; i < end && !t.failed; i++)
            ti_emit_one(x, i);
        x.pred.in_region = false;
    }
    t.half = 0;
}

void predicate_emit_block(IrTranslator& x, u32 b) {
    Translator& t = x.t;
    const Block& block = t.program.blocks[b];
    t.tags = t.block_entry[b];
    x.block = b;
    x.lds_written = x.lds_written_at[b] != 0;
    x.pred.active = x.pred.steps[block.first].arm && t.lanes == 1;
    x.pred.parent = x.pred.child = IR_NONE;
    for (u32 i = block.first; i < block.end && !t.failed;) {
        u32 end = x.pred.steps[i].end;
        if (end && !x.pred.active) {
            region(x, i, end);
            i = end;
        } else if (!ti_emit_view_region(x, i, block.end, &i) && !ti_emit_element_region(x, i, block.end, &i)) {
            ti_emit_one(x, i++);
        }
    }
    ti_flush_lazy_vgprs(x);
    x.pred.active = false;
}
