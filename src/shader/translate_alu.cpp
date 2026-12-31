// Console shader translation: scalar and vector ALU instructions.

#include <string.h>

#include "shader/translate_internal.h"

// --- scalar ------------------------------------------------------------------------------------------

static const char* src(Translator& t, const RdnaInst& in, u32 i, u32 part = 0) {
    return src_u32(t, in, i, TYPE_32, part);
}

// The destination register's old value, which accumulating and half-writing instructions read (the
// lane analysis must know: see lane_write_replaces).
static const char* dst_value(Translator& t, const RdnaInst& in) {
    if (lane_write_replaces(t, in))
        t.lane_check_failed = true;
    return vgpr_data(t, in.dst[0].reg);
}

static const char* src64(Translator& t, const RdnaInst& in, u32 i) {
    return fmt(t, "((uint64_t)%s | ((uint64_t)%s << 32))", src(t, in, i, 0), src(t, in, i, 1));
}

static void set_scc(Translator& t, const char* condition) {
    t.scc_used = true;
    emit(t, "scc = %s;", condition);
}

static bool is_exec_dword(u32 reg) {
    reg &= 127;
    return reg == SRC_EXEC_LO || reg == SRC_EXEC_HI;
}

static bool writes_exec_dword(const RdnaOperand& d) {
    if (d.kind != OPND_SPECIAL)
        return false;
    for (u32 k = 0; k < (d.count ? d.count : 1u); k++)
        if (is_exec_dword(d.reg + k))
            return true;
    return false;
}

static void write64(Translator& t, const RdnaOperand& dst, const char* value) {
    emit(t, "{ uint64_t r_ = %s;", value);
    t.depth++;
    write_sgpr(t, dst, 0, "(uint)r_");
    write_sgpr(t, dst, 1, "(uint)(r_ >> 32)");
    t.depth--;
    emit(t, "}");
}

// A 64-bit result and SCC = (result != 0). Data written to EXEC with exact lanes becomes the mask form,
// which SCC must not be read back from (it would differ from lane to lane): it comes from the value.
static void write64_scc(Translator& t, const RdnaOperand& dst, const char* value) {
    if (!(t.exec_bits && writes_exec_dword(dst))) {
        write64(t, dst, value);
        set_scc(t, fmt(t, "(%s | %s) != 0u", sgpr(t, dst.reg), sgpr(t, dst.reg + 1)));
        return;
    }
    emit(t, "{ uint64_t r_ = %s;", value);
    t.depth++;
    write_sgpr(t, dst, 0, "(uint)r_");
    write_sgpr(t, dst, 1, "(uint)(r_ >> 32)");
    set_scc(t, "r_ != 0ull");
    t.depth--;
    emit(t, "}");
}

// The result register's SCC for logical operations: masks count lanes across the wave. (Without exact
// lanes; with them, masks read as data are their bits, see translate.h.)
static bool result_is_mask(const Translator& t, const RdnaInst& in) {
    if (t.exact)
        return false;
    const RdnaOperand& d = in.dst[0];
    if (d.kind == OPND_SPECIAL && (d.reg == SRC_EXEC_LO || d.reg == SRC_VCC_LO))
        return true;
    for (u32 i = 0; i < in.num_src; i++) {
        const RdnaOperand& s = in.src[i];
        if (s.kind == OPND_SPECIAL && (s.reg == SRC_EXEC_LO || s.reg == SRC_VCC_LO))
            return true;
        if ((s.kind == OPND_SGPR) && tag_kind(t.tags.sgpr[s.reg & 127]) == TAG_MASK)
            return true;
    }
    return false;
}

static const char* logic_expr(Translator& t, RdnaOp op, const char* a, const char* b) {
    switch (op) {
    case OP_S_AND_B32:
    case OP_S_AND_B64:
        return fmt(t, "(%s & %s)", a, b);
    case OP_S_OR_B32:
    case OP_S_OR_B64:
        return fmt(t, "(%s | %s)", a, b);
    case OP_S_XOR_B32:
    case OP_S_XOR_B64:
        return fmt(t, "(%s ^ %s)", a, b);
    case OP_S_ANDN2_B32:
    case OP_S_ANDN2_B64:
        return fmt(t, "(%s & ~%s)", a, b);
    case OP_S_ORN2_B32:
    case OP_S_ORN2_B64:
        return fmt(t, "(%s | ~%s)", a, b);
    case OP_S_NAND_B32:
    case OP_S_NAND_B64:
        return fmt(t, "~(%s & %s)", a, b);
    case OP_S_NOR_B32:
    case OP_S_NOR_B64:
        return fmt(t, "~(%s | %s)", a, b);
    case OP_S_XNOR_B32:
    case OP_S_XNOR_B64:
        return fmt(t, "~(%s ^ %s)", a, b);
    default:
        return "0u";
    }
}

// Exact lanes: whether a scalar source holds a mask (constants are data).
static bool source_is_mask(Translator& t, const RdnaInst& in, u32 i, u32 part = 0) {
    const RdnaOperand& o = in.src[i];
    if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL))
        return sgpr_is_mask(t, o.reg + part);
    return false;
}

// The new EXEC of a SAVEEXEC or WREXEC operation from source `s` and EXEC `e` (one dword).
static const char* saveexec_value(Translator& t, RdnaOp op, const char* s, const char* e, bool* wrexec) {
    *wrexec = false;
    switch (op) {
    case OP_S_AND_SAVEEXEC_B64:
    case OP_S_AND_SAVEEXEC_B32:
        return fmt(t, "(%s & %s)", s, e);
    case OP_S_OR_SAVEEXEC_B64:
    case OP_S_OR_SAVEEXEC_B32:
        return fmt(t, "(%s | %s)", s, e);
    case OP_S_XOR_SAVEEXEC_B64:
    case OP_S_XOR_SAVEEXEC_B32:
        return fmt(t, "(%s ^ %s)", s, e);
    case OP_S_ANDN2_SAVEEXEC_B64:
    case OP_S_ANDN2_SAVEEXEC_B32:
        return fmt(t, "(%s & ~%s)", s, e);
    case OP_S_ORN2_SAVEEXEC_B64:
    case OP_S_ORN2_SAVEEXEC_B32:
        return fmt(t, "(%s | ~%s)", s, e);
    case OP_S_NAND_SAVEEXEC_B64:
    case OP_S_NAND_SAVEEXEC_B32:
        return fmt(t, "~(%s & %s)", s, e);
    case OP_S_NOR_SAVEEXEC_B64:
    case OP_S_NOR_SAVEEXEC_B32:
        return fmt(t, "~(%s | %s)", s, e);
    case OP_S_XNOR_SAVEEXEC_B64:
    case OP_S_XNOR_SAVEEXEC_B32:
        return fmt(t, "~(%s ^ %s)", s, e);
    case OP_S_ANDN1_SAVEEXEC_B64:
    case OP_S_ANDN1_SAVEEXEC_B32:
        return fmt(t, "(~%s & %s)", s, e);
    case OP_S_ORN1_SAVEEXEC_B64:
    case OP_S_ORN1_SAVEEXEC_B32:
        return fmt(t, "(~%s | %s)", s, e);
    case OP_S_ANDN1_WREXEC_B64:
    case OP_S_ANDN1_WREXEC_B32:
        *wrexec = true;
        return fmt(t, "(~%s & %s)", s, e);
    case OP_S_ANDN2_WREXEC_B64:
    case OP_S_ANDN2_WREXEC_B32:
        *wrexec = true;
        return fmt(t, "(%s & ~%s)", s, e);
    default:
        return nullptr;
    }
}

// Two lanes per thread: EXEC dword by dword, each in its half.
static bool emit_saveexec_halves(Translator& t, const RdnaInst& in) {
    if (in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32) {
        translator_fail(t, "%s in a wave64 program at 0x%x", rdna_op_name(in.op), in.offset);
        return false;
    }
    bool wrexec = false;
    const char* n0 = saveexec_value(t, in.op, mask_operand(t, in, 0, 0), "s126", &wrexec);
    const char* n1 = saveexec_value(t, in.op, mask_operand(t, in, 0, 1), "s127", &wrexec);
    if (!n0 || !n1) {
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
    emit(t, "{ uint old0_ = s126, old1_ = s127; uint new0_ = %s, new1_ = %s;", n0, n1);
    t.depth++;
    emit(t, "s126 = new0_; s127 = new1_;");
    write_sgpr(t, in.dst[0], 0, wrexec ? "new0_" : "old0_");
    write_sgpr(t, in.dst[0], 1, wrexec ? "new1_" : "old1_");
    t.depth--;
    emit(t, "}");
    set_scc(t, "mask_any(s126, s127)");
    return true;
}

// The SAVEEXEC and WREXEC families: SAVEEXEC writes the old EXEC to dst, WREXEC writes the new EXEC.
static bool emit_saveexec(Translator& t, const RdnaInst& in) {
    if (t.lanes == 2)
        return emit_saveexec_halves(t, in);
    bool nw64 = native_wave64(t);
    if (nw64 && in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32) {
        translator_fail(t, "%s in a wave64 program at 0x%x", rdna_op_name(in.op), in.offset);
        return false;
    }
    bool wrexec = false;
    const char* src_m = nw64 ? mask_operand64(t, in, 0) : mask_operand(t, in, 0, 0);
    const char* value = saveexec_value(t, in.op, src_m, "s126", &wrexec);
    if (!value) {
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
    emit(t, "{ uint old_ = s126; uint new_ = %s;", value);
    t.depth++;
    emit(t, "s126 = new_; s127 = new_;");
    const char* dst_val = wrexec ? "new_" : "old_";
    if (nw64) {
        write_mask64(t, in.dst[0], dst_val);
    } else {
        write_sgpr(t, in.dst[0], 0, dst_val);
        if (!t.wave32)
            write_sgpr(t, in.dst[0], 1, dst_val);
    }
    t.depth--;
    emit(t, "}");
    set_scc(t, "wave_any(s126)");
    return true;
}

// A moved scalar dword. With exact lanes it keeps its form (mask or data, the tags follow), except
// into EXEC, which only holds masks.
static const char* moved(Translator& t, const RdnaInst& in, u32 part) {
    if (!t.exact)
        return src(t, in, 0, part);
    if (is_exec_dword(in.dst[0].reg + part) && in.dst[0].kind == OPND_SPECIAL)
        return mask_operand(t, in, 0, part);
    return raw_operand(t, in, 0, part);
}

// A conditional move's dword: both outcomes must have one form.
static const char* moved_if(Translator& t, const RdnaInst& in, u32 part) {
    if (t.exact && !(in.dst[0].kind == OPND_SPECIAL && is_exec_dword(in.dst[0].reg + part)) &&
        sgpr_is_mask(t, in.dst[0].reg + part) != source_is_mask(t, in, 0, part)) {
        translator_fail(t, "%s at 0x%x moves a lane mask over data or back", rdna_op_name(in.op), in.offset);
        return "0u";
    }
    return moved(t, in, part);
}

// Exact lanes: SCC of a mask result (one or two dwords): any lane set.
static const char* mask_scc(Translator& t, const char* lo, const char* hi) {
    return hi && t.lanes == 2 ? fmt(t, "mask_any(%s, %s)", lo, hi) : fmt(t, "wave_any(%s)", lo);
}

// Exact lanes: whether a bitwise operation works on masks. It does if a source is one, or it writes
// EXEC; data sources are then converted to masks (bitwise operations work on either form alike).
static bool bitwise_on_masks(Translator& t, const RdnaInst& in) {
    if (native_wave64(t) && in.dst[0].count == 1)
        return false;
    if (writes_exec_dword(in.dst[0]))
        return true;
    for (u32 i = 0; i < in.num_src; i++) {
        u32 cnt = native_wave64(t) && in.src[i].count ? in.src[i].count : 1u;
        for (u32 p = 0; p < cnt; p++)
            if (source_is_mask(t, in, i, p))
                return true;
    }
    return false;
}

static bool emit_scalar_op(Translator& t, const RdnaInst& in);

static bool emit_scalar(Translator& t, const RdnaInst& in) {
    // Exact lanes: results that are data (anything but moves, bitwise operations and selects, which
    // handle masks themselves) are converted where written to EXEC.
    bool forms = false;
    switch (in.op) {
    case OP_S_MOV_B32:
    case OP_S_MOV_B64:
    case OP_S_CMOV_B32:
    case OP_S_CMOV_B64:
    case OP_S_NOT_B32:
    case OP_S_NOT_B64:
    case OP_S_WQM_B32:
    case OP_S_WQM_B64:
    case OP_S_CSELECT_B32:
    case OP_S_CSELECT_B64:
        forms = true;
        break;
    default:
        forms = (in.op >= OP_S_AND_B32 && in.op <= OP_S_XNOR_B64) ||
                (in.op >= OP_S_AND_SAVEEXEC_B64 && in.op <= OP_S_XNOR_SAVEEXEC_B64) ||
                (in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32) ||
                (in.op >= OP_S_ANDN1_SAVEEXEC_B64 && in.op <= OP_S_ANDN2_WREXEC_B64);
        break;
    }
    t.exec_bits = t.exact && !forms;
    bool ok = emit_scalar_op(t, in);
    t.exec_bits = false;
    return ok;
}

static bool emit_scalar_op(Translator& t, const RdnaInst& in) {
    const RdnaOperand& d = in.dst[0];
    switch (in.op) {
    case OP_S_MOV_B32:
        if (native_wave64(t)) {
            if (d.kind == OPND_SPECIAL && is_exec_dword(d.reg))
                write_sgpr(t, d, 0, mask_half_operand(t, in, 0, 0, d.reg == SRC_EXEC_HI ? 1u : 0u));
            else if (source_is_mask(t, in, 0, 0))
                write_sgpr(t, d, 0, sgpr_data(t, in.src[0].reg));
            else
                write_sgpr(t, d, 0, raw_operand(t, in, 0, 0));
            return true;
        }
        write_sgpr(t, d, 0, moved(t, in, 0));
        return true;
    case OP_S_MOV_B64:
        if (native_wave64(t) && d.kind == OPND_SPECIAL && d.reg == SRC_EXEC_LO) {
            write_mask64(t, d, mask_operand64(t, in, 0));
            return true;
        }
        write_sgpr(t, d, 0, moved(t, in, 0));
        write_sgpr(t, d, 1, moved(t, in, 1));
        return true;
    case OP_S_CMOV_B32:
        t.scc_used = true;
        if (native_wave64(t)) {
            if (d.kind == OPND_SPECIAL && is_exec_dword(d.reg)) {
                const char* v = mask_half_operand(t, in, 0, 0, d.reg == SRC_EXEC_HI ? 1u : 0u);
                if (d.reg == SRC_EXEC_LO)
                    emit(t, "if (scc) { s126 = WaveGetLaneIndex() < 32u ? (%s) : s126; s127 = s126; }", v);
                else
                    emit(t, "if (scc) { s126 = WaveGetLaneIndex() >= 32u ? (%s) : s126; s127 = s126; }", v);
                return true;
            }
            if (sgpr_is_mask(t, d.reg)) {
                translator_fail(t, "%s at 0x%x moves data over a lane mask", rdna_op_name(in.op), in.offset);
                return false;
            }
            const char* v = source_is_mask(t, in, 0, 0) ? sgpr_data(t, in.src[0].reg) : raw_operand(t, in, 0, 0);
            emit(t, "if (scc) %s = %s;", sgpr(t, d.reg), v);
            return true;
        }
        emit(t, "if (scc) %s = %s;", sgpr(t, d.reg), moved_if(t, in, 0));
        return true;
    case OP_S_CMOV_B64:
        t.scc_used = true;
        if (native_wave64(t) && d.kind == OPND_SPECIAL && d.reg == SRC_EXEC_LO) {
            emit(t, "if (scc) { s126 = %s; s127 = s126; }", mask_operand64(t, in, 0));
            return true;
        }
        emit(t, "if (scc) { %s = %s; %s = %s; }", sgpr(t, d.reg), moved_if(t, in, 0), sgpr(t, d.reg + 1),
             moved_if(t, in, 1));
        return true;
    case OP_S_MOVK_I32:
        write_sgpr(t, d, 0, fmt(t, "0x%08xu", (u32)in.simm16));
        return true;
    case OP_S_CMOVK_I32: {
        t.scc_used = true;
        const char* k = fmt(t, "0x%08xu", (u32)in.simm16);
        bool exec = d.kind == OPND_SPECIAL && is_exec_dword(d.reg);
        // Into a mask, the register would hold data on one outcome and the mask form on the other.
        if (t.exact && !exec && sgpr_is_mask(t, d.reg)) {
            translator_fail(t, "%s at 0x%x moves data over a lane mask", rdna_op_name(in.op), in.offset);
            return false;
        }
        if (native_wave64(t) && exec) {
            const char* lm = lane_mask_of(t, k);
            if (d.reg == SRC_EXEC_LO)
                emit(t, "if (scc) { s126 = WaveGetLaneIndex() < 32u ? (%s) : s126; s127 = s126; }", lm);
            else
                emit(t, "if (scc) { s126 = WaveGetLaneIndex() >= 32u ? (%s) : s126; s127 = s126; }", lm);
            return true;
        }
        if (t.exec_bits && exec)
            k = lane_mask_of(t, k);
        emit(t, "if (scc) %s = %s;", sgpr(t, d.reg), k);
        return true;
    }
    case OP_S_NOT_B32:
    case OP_S_NOT_B64: {
        if (native_wave64(t)) {
            if (d.count == 2 && bitwise_on_masks(t, in)) {
                write_mask64(t, d, fmt(t, "~%s", mask_operand64(t, in, 0)));
                set_scc(t, fmt(t, "wave_any(%s)", sgpr(t, d.reg)));
                return true;
            }
            if (d.count == 1) {
                emit(t, "{ uint r0_ = ~%s;", src(t, in, 0));
                t.depth++;
                bool old_eb = t.exec_bits;
                t.exec_bits = writes_exec_dword(d);
                write_sgpr(t, d, 0, "r0_");
                t.exec_bits = old_eb;
                set_scc(t, "r0_ != 0u");
                t.depth--;
                emit(t, "}");
                return true;
            }
        }
        if (t.exact && bitwise_on_masks(t, in)) {
            for (u32 i = 0; i < d.count; i++)
                write_sgpr(t, d, i, fmt(t, "~%s", mask_operand(t, in, 0, i)));
            set_scc(t, mask_scc(t, sgpr(t, d.reg), d.count == 2 ? sgpr(t, d.reg + 1) : nullptr));
            return true;
        }
        bool mask = result_is_mask(t, in);
        for (u32 i = 0; i < d.count; i++)
            write_sgpr(t, d, i, fmt(t, "~%s", src(t, in, 0, i)));
        set_scc(t, mask ? fmt(t, "wave_any(%s)", sgpr(t, d.reg)) : fmt(t, "%s != 0u", sgpr(t, d.reg)));
        return true;
    }
    case OP_S_WQM_B32:
    case OP_S_WQM_B64:
        if (native_wave64(t)) {
            if (in.op == OP_S_WQM_B32) {
                translator_fail(t, "s_wqm_b32 in a wave64 program at 0x%x", in.offset);
                return false;
            }
            write_mask64(t, d, fmt(t, "quad_any(%s)", mask_operand64(t, in, 0)));
            set_scc(t, fmt(t, "wave_any(%s)", sgpr(t, d.reg)));
            return true;
        }
        for (u32 i = 0; i < d.count; i++)
            write_sgpr(t, d, i, fmt(t, "quad_any(%s)", mask_operand(t, in, 0, i)));
        if (t.exact)
            set_scc(t, mask_scc(t, sgpr(t, d.reg), d.count == 2 ? sgpr(t, d.reg + 1) : nullptr));
        else
            set_scc(t, fmt(t, "wave_any(%s)", sgpr(t, d.reg)));
        return true;
    case OP_S_AND_B32:
    case OP_S_OR_B32:
    case OP_S_XOR_B32:
    case OP_S_ANDN2_B32:
    case OP_S_ORN2_B32:
    case OP_S_NAND_B32:
    case OP_S_NOR_B32:
    case OP_S_XNOR_B32:
    case OP_S_AND_B64:
    case OP_S_OR_B64:
    case OP_S_XOR_B64:
    case OP_S_ANDN2_B64:
    case OP_S_ORN2_B64:
    case OP_S_NAND_B64:
    case OP_S_NOR_B64:
    case OP_S_XNOR_B64: {
        bool exact_mask = t.exact && bitwise_on_masks(t, in);
        bool mask = result_is_mask(t, in);
        bool any_mask_src = false;
        if (native_wave64(t) && in_xor_swap(t)) {
            for (u32 j = 0; j < in.num_src; j++) {
                u32 cnt = in.src[j].count ? in.src[j].count : 1u;
                for (u32 p = 0; p < cnt; p++)
                    any_mask_src = any_mask_src || source_is_mask(t, in, j, p);
            }
        }
        bool held = (exact_mask || any_mask_src) && in_xor_swap(t);
        if (native_wave64(t) && !held) {
            if (exact_mask && d.count == 2) {
                emit(t, "{ uint r0_ = %s;", logic_expr(t, in.op, mask_operand64(t, in, 0), mask_operand64(t, in, 1)));
                t.depth++;
                write_mask64(t, d, "r0_");
                set_scc(t, "wave_any(r0_)");
                t.depth--;
                emit(t, "}");
                return true;
            }
            if (d.count == 1) {
                emit(t, "{ uint r0_ = %s;", logic_expr(t, in.op, src(t, in, 0), src(t, in, 1)));
                t.depth++;
                bool old_eb = t.exec_bits;
                t.exec_bits = writes_exec_dword(d);
                write_sgpr(t, d, 0, "r0_");
                t.exec_bits = old_eb;
                set_scc(t, "r0_ != 0u");
                t.depth--;
                emit(t, "}");
                return true;
            }
        }
        emit(t, "{");
        t.depth++;
        for (u32 i = 0; i < d.count; i++)
            emit(t, "uint r%u_ = %s;", i,
                 held         ? logic_expr(t, in.op, raw_operand(t, in, 0, i), raw_operand(t, in, 1, i))
                 : exact_mask ? logic_expr(t, in.op, mask_operand(t, in, 0, i), mask_operand(t, in, 1, i))
                              : logic_expr(t, in.op, src(t, in, 0, i), src(t, in, 1, i)));
        for (u32 i = 0; i < d.count; i++)
            write_sgpr(t, d, i, fmt(t, "r%u_", i));
        if (held) {
            // Each dword of the result in its own form: the destination's tag, the value's after the third
            // XOR (the other two leave a mix of both forms, whatever SCC says).
            const char* any = nullptr;
            for (u32 i = 0; i < d.count; i++) {
                const char* part;
                if (sgpr_is_mask(t, d.reg + i)) {
                    if (native_wave64(t) && d.count == 1)
                        part = fmt(t, "%s != 0u", mask_bits_of(t, fmt(t, "r%u_", i), t.tags.sgpr[(d.reg + i) & 127]));
                    else
                        part = fmt(t, "wave_any(r%u_)", i);
                } else {
                    part = fmt(t, "r%u_ != 0u", i);
                }
                any = any ? fmt(t, "%s || %s", any, part) : part;
            }
            set_scc(t, any);
        } else if (exact_mask)
            set_scc(t, mask_scc(t, "r0_", d.count == 2 ? "r1_" : nullptr));
        else if (mask)
            set_scc(t, "wave_any(r0_)");
        else
            set_scc(t, d.count == 2 ? "(r0_ | r1_) != 0u" : "r0_ != 0u");
        t.depth--;
        emit(t, "}");
        return true;
    }
    case OP_S_CSELECT_B32:
    case OP_S_CSELECT_B64: {
        bool exact_mask = t.exact && bitwise_on_masks(t, in);
        t.scc_used = true;
        if (native_wave64(t)) {
            if (exact_mask && d.count == 2) {
                write_mask64(t, d, fmt(t, "(scc ? %s : %s)", mask_operand64(t, in, 0), mask_operand64(t, in, 1)));
                return true;
            }
            if (d.count == 1) {
                bool old_eb = t.exec_bits;
                t.exec_bits = writes_exec_dword(d);
                write_sgpr(t, d, 0, fmt(t, "(scc ? %s : %s)", src(t, in, 0), src(t, in, 1)));
                t.exec_bits = old_eb;
                return true;
            }
        }
        emit(t, "{");
        t.depth++;
        for (u32 i = 0; i < d.count; i++)
            emit(t, "uint r%u_ = scc ? %s : %s;", i,
                 exact_mask ? mask_operand(t, in, 0, i) : src(t, in, 0, i),
                 exact_mask ? mask_operand(t, in, 1, i) : src(t, in, 1, i));
        for (u32 i = 0; i < d.count; i++)
            write_sgpr(t, d, i, fmt(t, "r%u_", i));
        t.depth--;
        emit(t, "}");
        return true;
    }
    case OP_S_ADD_U32:
        emit(t, "{ uint a_ = %s, b_ = %s, r_ = a_ + b_; scc = r_ < a_;", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_SUB_U32:
        emit(t, "{ uint a_ = %s, b_ = %s, r_ = a_ - b_; scc = b_ > a_;", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_ADDC_U32:
        emit(t,
             "{ uint a_ = %s, b_ = %s, c_ = scc ? 1u : 0u, r_ = a_ + b_ + c_; scc = r_ < a_ || (c_ != 0u && "
             "r_ "
             "== a_);",
             src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_SUBB_U32:
        emit(t,
             "{ uint a_ = %s, b_ = %s, c_ = scc ? 1u : 0u, r_ = a_ - b_ - c_; scc = (uint64_t)b_ + c_ > a_;",
             src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_ADD_I32:
        emit(t, "{ uint a_ = %s, b_ = %s, r_ = a_ + b_; scc = ((~(a_ ^ b_)) & (a_ ^ r_)) >> 31 != 0u;",
             src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_SUB_I32:
        emit(t, "{ uint a_ = %s, b_ = %s, r_ = a_ - b_; scc = ((a_ ^ b_) & (a_ ^ r_)) >> 31 != 0u;",
             src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_ADDK_I32:
        emit(t, "{ uint a_ = %s, b_ = 0x%08xu, r_ = a_ + b_; scc = ((~(a_ ^ b_)) & (a_ ^ r_)) >> 31 != 0u;",
             sgpr_data(t, d.reg), (u32)in.simm16);
        break;
    case OP_S_MULK_I32:
        emit(t, "{ uint r_ = %s * 0x%08xu;", sgpr_data(t, d.reg), (u32)in.simm16);
        break;
    case OP_S_MIN_I32:
    case OP_S_MAX_I32:
    case OP_S_MIN_U32:
    case OP_S_MAX_U32: {
        bool is_signed = in.op == OP_S_MIN_I32 || in.op == OP_S_MAX_I32;
        bool is_min = in.op == OP_S_MIN_I32 || in.op == OP_S_MIN_U32;
        const char* cast = is_signed ? "(int)" : "";
        emit(t, "{ uint a_ = %s, b_ = %s; scc = %sa_ %s %sb_; uint r_ = scc ? a_ : b_;", src(t, in, 0),
             src(t, in, 1), cast, is_min ? "<" : ">", cast);
        break;
    }
    case OP_S_ABSDIFF_I32:
        emit(t, "{ uint r_ = (uint)abs((int)%s - (int)%s); scc = r_ != 0u;", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_LSHL_B32:
        emit(t, "{ uint r_ = %s << (%s & 31u); scc = r_ != 0u;", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_LSHR_B32:
        emit(t, "{ uint r_ = %s >> (%s & 31u); scc = r_ != 0u;", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_ASHR_I32:
        emit(t, "{ uint r_ = (uint)((int)%s >> (%s & 31u)); scc = r_ != 0u;", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_LSHL1_ADD_U32:
    case OP_S_LSHL2_ADD_U32:
    case OP_S_LSHL3_ADD_U32:
    case OP_S_LSHL4_ADD_U32: {
        u32 shift = (u32)(in.op - OP_S_LSHL1_ADD_U32) + 1;
        emit(t, "{ uint64_t w_ = ((uint64_t)%s << %u) + %s; uint r_ = (uint)w_; scc = (w_ >> 32) != 0u;",
             src(t, in, 0), shift, src(t, in, 1));
        break;
    }
    case OP_S_BFE_U32:
        emit(t, "{ uint r_ = s_bfe_u32(%s, %s); scc = r_ != 0u;", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_BFE_I32:
        emit(t, "{ uint r_ = s_bfe_i32(%s, %s); scc = r_ != 0u;", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_BFM_B32:
        emit(t, "{ uint r_ = ((1u << (%s & 31u)) - 1u) << (%s & 31u);", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_MUL_I32:
        emit(t, "{ uint r_ = %s * %s;", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_MUL_HI_U32:
        emit(t, "{ uint r_ = (uint)(((uint64_t)%s * %s) >> 32);", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_MUL_HI_I32:
        emit(t, "{ uint r_ = (uint)(((int64_t)(int)%s * (int)%s) >> 32);", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_PACK_LL_B32_B16:
        emit(t, "{ uint r_ = (%s & 0xffffu) | (%s << 16);", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_PACK_LH_B32_B16:
        emit(t, "{ uint r_ = (%s & 0xffffu) | (%s & 0xffff0000u);", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_PACK_HH_B32_B16:
        emit(t, "{ uint r_ = (%s >> 16) | (%s & 0xffff0000u);", src(t, in, 0), src(t, in, 1));
        break;
    case OP_S_BREV_B32:
        emit(t, "{ uint r_ = reversebits(%s);", src(t, in, 0));
        break;
    case OP_S_SEXT_I32_I8:
        emit(t, "{ uint r_ = (uint)((int)(%s << 24) >> 24);", src(t, in, 0));
        break;
    case OP_S_SEXT_I32_I16:
        emit(t, "{ uint r_ = (uint)((int)(%s << 16) >> 16);", src(t, in, 0));
        break;
    case OP_S_ABS_I32:
        emit(t, "{ uint r_ = (uint)abs((int)%s); scc = r_ != 0u;", src(t, in, 0));
        break;
    case OP_S_BITSET0_B32:
        emit(t, "{ uint r_ = %s & ~(1u << (%s & 31u));", sgpr_data(t, d.reg), src(t, in, 0));
        break;
    case OP_S_BITSET1_B32:
        emit(t, "{ uint r_ = %s | (1u << (%s & 31u));", sgpr_data(t, d.reg), src(t, in, 0));
        break;
    case OP_S_BCNT0_I32_B32:
    case OP_S_BCNT0_I32_B64:
        // Masks: lanes the desktop wave does not have are zero bits of the console mask, so count the
        // set bits and subtract from the console width (exact while the desktop wave is that wide).
        if (result_is_mask(t, in))
            emit(t, "{ uint r_ = %uu - wave_count(%s); scc = r_ != 0u;", t.wave32 ? 32u : 64u, src(t, in, 0));
        else if (in.op == OP_S_BCNT0_I32_B64)
            emit(t, "{ uint r_ = countbits(~%s) + countbits(~%s); scc = r_ != 0u;", src(t, in, 0),
                 src(t, in, 0, 1));
        else
            emit(t, "{ uint r_ = countbits(~%s); scc = r_ != 0u;", src(t, in, 0));
        break;
    case OP_S_BCNT1_I32_B32:
    case OP_S_BCNT1_I32_B64:
        if (result_is_mask(t, in) || in.op == OP_S_BCNT1_I32_B64)
            emit(t, "{ uint r_ = %s; scc = r_ != 0u;",
                 result_is_mask(t, in)
                     ? fmt(t, "wave_count(%s)", src(t, in, 0))
                     : fmt(t, "countbits(%s) + countbits(%s)", src(t, in, 0), src(t, in, 0, 1)));
        else
            emit(t, "{ uint r_ = countbits(%s); scc = r_ != 0u;", src(t, in, 0));
        break;
    case OP_S_FF0_I32_B32:
    case OP_S_FF0_I32_B64:
        if (result_is_mask(t, in))
            emit(t, "{ uint r_ = wave_first_zero(%s, %uu);", src(t, in, 0), t.wave32 ? 32u : 64u);
        else if (in.op == OP_S_FF0_I32_B64)
            emit(t,
                 "{ uint lo_ = ~%s, hi_ = ~%s; uint r_ = lo_ ? firstbitlow(lo_) : hi_ ? 32u + "
                 "firstbitlow(hi_) "
                 ": 0xffffffffu;",
                 src(t, in, 0), src(t, in, 0, 1));
        else
            emit(t, "{ uint r_ = firstbitlow(~%s);", src(t, in, 0));
        break;
    case OP_S_FF1_I32_B32:
    case OP_S_FF1_I32_B64:
        if (result_is_mask(t, in))
            emit(t, "{ uint r_ = wave_first(%s);", src(t, in, 0));
        else if (in.op == OP_S_FF1_I32_B64)
            emit(t,
                 "{ uint lo_ = %s, hi_ = %s; uint r_ = lo_ ? firstbitlow(lo_) : hi_ ? 32u + firstbitlow(hi_) "
                 ": "
                 "0xffffffffu;",
                 src(t, in, 0), src(t, in, 0, 1));
        else
            emit(t, "{ uint r_ = firstbitlow(%s);", src(t, in, 0));
        break;
    case OP_S_FLBIT_I32_B32:
    case OP_S_FLBIT_I32_B64:
        // Masks: the console counts from bit 31 or 63 of the mask (by the opcode, not the desktop wave).
        if (result_is_mask(t, in))
            emit(t, "{ uint l_ = wave_last(%s); uint r_ = l_ == 0xffffffffu ? 0xffffffffu : %uu - l_;",
                 src(t, in, 0), in.op == OP_S_FLBIT_I32_B64 ? 63u : 31u);
        else if (in.op == OP_S_FLBIT_I32_B32)
            emit(t, "{ uint r_ = ffbh_u32(%s);", src(t, in, 0));
        else
            emit(t,
                 "{ uint lo_ = %s, hi_ = %s; uint r_ = hi_ ? ffbh_u32(hi_) : lo_ ? 32u + ffbh_u32(lo_) : "
                 "0xffffffffu;",
                 src(t, in, 0), src(t, in, 0, 1));
        break;
    case OP_S_FLBIT_I32:
        emit(t, "{ uint r_ = ffbh_i32((int)%s);", src(t, in, 0));
        break;
    case OP_S_FLBIT_I32_I64:
        emit(t,
             "{ uint lo_ = %s, hi_ = %s; bool neg_ = (int)hi_ < 0; uint s_ = neg_ ? ~hi_ : hi_, l_ = neg_ ? "
             "~lo_ : lo_; uint r_ = s_ ? ffbh_u32(s_) : l_ ? 32u + ffbh_u32(l_) : 0xffffffffu;",
             src(t, in, 0), src(t, in, 0, 1));
        break;
    case OP_S_LSHL_B64:
    case OP_S_LSHR_B64:
    case OP_S_ASHR_I64: {
        const char* v = src64(t, in, 0);
        const char* s = fmt(t, "(%s & 63u)", src(t, in, 1));
        const char* r = in.op == OP_S_LSHL_B64   ? fmt(t, "(%s << %s)", v, s)
                        : in.op == OP_S_LSHR_B64 ? fmt(t, "(%s >> %s)", v, s)
                                                 : fmt(t, "(uint64_t)((int64_t)%s >> %s)", v, s);
        write64_scc(t, d, r);
        return true;
    }
    case OP_S_BFE_U64: {
        const char* c = src(t, in, 1);
        write64_scc(t, d,
                    fmt(t,
                        "((%s >> (%s & 63u)) & ((((%s >> 16) & 127u) >= 64u) ? 0xffffffffffffffffull : "
                        "(((uint64_t)1 << ((%s >> 16) & 127u)) - 1)))",
                        src64(t, in, 0), c, c, c));
        return true;
    }
    case OP_S_BFE_I64: {
        const char* c = src(t, in, 1);
        emit(t, "{ uint width_ = (%s >> 16) & 127u; uint shift_ = (64u - min(width_, 64u)) & 63u;", c);
        t.depth++;
        emit(t, "uint64_t shifted_ = (uint64_t)((int64_t)%s >> (%s & 63u));", src64(t, in, 0), c);
        write64_scc(t, d, "width_ ? (uint64_t)((int64_t)(shifted_ << shift_) >> shift_) : (uint64_t)0");
        t.depth--;
        emit(t, "}");
        return true;
    }
    case OP_S_BFM_B64: {
        // Constant masks written to EXEC (lanes 0-31 and the like) are folded, mask form and all.
        u32 width, shift;
        if (t.exec_bits && literal_value(src(t, in, 0), &width) && literal_value(src(t, in, 1), &shift)) {
            u64 bits = (((u64)1 << (width & 63)) - 1) << (shift & 63);
            write_sgpr(t, d, 0, fmt(t, "0x%08xu", (u32)bits));
            write_sgpr(t, d, 1, fmt(t, "0x%08xu", (u32)(bits >> 32)));
            return true;
        }
        write64(t, d,
                fmt(t, "((((uint64_t)1 << (%s & 63u)) - 1) << (%s & 63u))", src(t, in, 0), src(t, in, 1)));
        return true;
    }
    case OP_S_BITREPLICATE_B64_B32: {
        // Each bit of the source twice: used to widen wave32 masks.
        emit(t,
             "{ uint x_ = %s; uint lo_ = 0u, hi_ = 0u; for (uint i_ = 0u; i_ < 16u; i_++) { lo_ |= ((x_ >> "
             "i_) & "
             "1u) * (3u << (2u * i_)); hi_ |= ((x_ >> (i_ + 16u)) & 1u) * (3u << (2u * i_)); }",
             src(t, in, 0));
        t.depth++;
        write_sgpr(t, d, 0, "lo_");
        write_sgpr(t, d, 1, "hi_");
        t.depth--;
        emit(t, "}");
        return true;
    }
    case OP_S_BREV_B64:
        // The 64 bits reversed: each dword reversed, and the two exchanged. A lane mask's bits would move
        // to other lanes, which the broadcast form can't hold.
        if (result_is_mask(t, in)) {
            translator_fail(t, "%s of a lane mask at 0x%x", rdna_op_name(in.op), in.offset);
            return false;
        }
        emit(t, "{ uint lo_ = reversebits(%s), hi_ = reversebits(%s);", src(t, in, 0, 1), src(t, in, 0));
        t.depth++;
        write_sgpr(t, d, 0, "lo_");
        write_sgpr(t, d, 1, "hi_");
        t.depth--;
        emit(t, "}");
        return true;
    case OP_S_GETPC_B64:
        write_sgpr(t, d, 0, fmt(t, "0x%08xu", in.offset + 4));
        write_sgpr(t, d, 1, "0u");
        return true;
    case OP_S_SWAPPC_B64:
        return emit_fetch_subroutine(t, in);
    case OP_S_SETPC_B64: {
        // A long branch: the block ends here, jumping to the target decode_program resolved. The
        // register's constant, folded from the s_getpc_b64 and the add, must say the same.
        u32 target = 0;
        if (!sgpr_constant(t.tags, in.src[0].reg, &target) || target != in.branch_target) {
            translator_fail(t, "long branch at 0x%x whose registers don't hold its target 0x%x", in.offset,
                            in.branch_target);
            return false;
        }
        return true;
    }
    case OP_S_GETREG_B32:
        write_sgpr(t, d, 0, "0u"); // hardware registers: nothing a translated program depends on
        return true;
    case OP_S_SETREG_B32:
    case OP_S_SETREG_IMM32_B32: {
        u32 h = (u32)in.simm16 & 0xFFFFu, offset = (h >> 6) & 31u, size = (h >> 11) + 1;
        if ((h & 63u) == 1 && offset < 8) {
            u32 mask = (0xFFu >> (8u - (size < 8 ? size : 8))) << offset & 0xFFu;
            const char* value = in.op == OP_S_SETREG_IMM32_B32 ? src(t, in, 0) : sgpr_data(t, d.reg);
            emit(t, "float_mode = (float_mode & 0x%xu) | ((%s << %uu) & 0x%xu);", 0xFFu ^ mask, value,
                 offset, mask);
        }
        return true;
    }
    case OP_S_CMP_EQ_I32:
    case OP_S_CMP_LG_I32:
    case OP_S_CMP_GT_I32:
    case OP_S_CMP_GE_I32:
    case OP_S_CMP_LT_I32:
    case OP_S_CMP_LE_I32:
    case OP_S_CMP_EQ_U32:
    case OP_S_CMP_LG_U32:
    case OP_S_CMP_GT_U32:
    case OP_S_CMP_GE_U32:
    case OP_S_CMP_LT_U32:
    case OP_S_CMP_LE_U32: {
        static const char* const k_ops[6] = {"==", "!=", ">", ">=", "<", "<="};
        u32 k = (u32)(in.op - OP_S_CMP_EQ_I32);
        bool is_signed = k < 6;
        set_scc(t, fmt(t, "%s%s %s %s%s", is_signed ? "(int)" : "", src(t, in, 0), k_ops[k % 6],
                       is_signed ? "(int)" : "", src(t, in, 1)));
        return true;
    }
    case OP_S_CMPK_EQ_I32:
    case OP_S_CMPK_LG_I32:
    case OP_S_CMPK_GT_I32:
    case OP_S_CMPK_GE_I32:
    case OP_S_CMPK_LT_I32:
    case OP_S_CMPK_LE_I32:
    case OP_S_CMPK_EQ_U32:
    case OP_S_CMPK_LG_U32:
    case OP_S_CMPK_GT_U32:
    case OP_S_CMPK_GE_U32:
    case OP_S_CMPK_LT_U32:
    case OP_S_CMPK_LE_U32: {
        static const char* const k_ops[6] = {"==", "!=", ">", ">=", "<", "<="};
        u32 k = (u32)(in.op - OP_S_CMPK_EQ_I32);
        bool is_signed = k < 6;
        u32 imm = is_signed ? (u32)in.simm16 : (u32)(u16)in.simm16;
        set_scc(t, fmt(t, "%s%s %s %s0x%08xu", is_signed ? "(int)" : "", sgpr_data(t, d.reg), k_ops[k % 6],
                       is_signed ? "(int)" : "", imm));
        return true;
    }
    case OP_S_BITCMP0_B32:
        set_scc(t, fmt(t, "((%s >> (%s & 31u)) & 1u) == 0u", src(t, in, 0), src(t, in, 1)));
        return true;
    case OP_S_BITCMP1_B32:
        set_scc(t, fmt(t, "((%s >> (%s & 31u)) & 1u) != 0u", src(t, in, 0), src(t, in, 1)));
        return true;
    case OP_S_BITCMP0_B64:
    case OP_S_BITCMP1_B64: {
        const RdnaOperand& source = in.src[0];
        if (!t.exact && (source.kind == OPND_SGPR || source.kind == OPND_SPECIAL) &&
            (sgpr_is_mask(t, source.reg) || sgpr_is_mask(t, source.reg + 1))) {
            translator_fail(t, "%s on a mask without exact lanes at 0x%x", rdna_op_name(in.op), in.offset);
            return false;
        }
        const char* index = src(t, in, 1);
        set_scc(t, fmt(t, "(((((%s & 32u) != 0u) ? %s : %s) >> (%s & 31u)) & 1u) %s 0u", index,
                       src(t, in, 0, 1), src(t, in, 0), index, in.op == OP_S_BITCMP0_B64 ? "==" : "!="));
        return true;
    }
    case OP_S_CMP_EQ_U64:
    case OP_S_CMP_LG_U64: {
        bool mask =
            !t.exact && in.src[0].kind == OPND_SGPR && tag_kind(t.tags.sgpr[in.src[0].reg & 127]) == TAG_MASK;
        if (mask && in.src[1].kind == OPND_INLINE && in.src[1].reg == SRC_ZERO)
            set_scc(t, fmt(t, "%swave_any(%s)", in.op == OP_S_CMP_EQ_U64 ? "!" : "", src(t, in, 0)));
        else
            set_scc(t, fmt(t, "%s %s %s", src64(t, in, 0),
                           in.op == OP_S_CMP_EQ_U64 ? "==" : "!=", src64(t, in, 1)));
        return true;
    }
    default:
        if ((in.op >= OP_S_AND_SAVEEXEC_B64 && in.op <= OP_S_XNOR_SAVEEXEC_B64) ||
            (in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32) ||
            (in.op >= OP_S_ANDN1_SAVEEXEC_B64 && in.op <= OP_S_ANDN2_WREXEC_B64))
            return emit_saveexec(t, in);
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
    // The cases that break out opened a block computing r_.
    t.scc_used = true;
    t.depth++;
    write_sgpr(t, d, 0, "r_");
    t.depth--;
    emit(t, "}");
    return true;
}

// --- vector ------------------------------------------------------------------------------------------

static const char* f(Translator& t, const RdnaInst& in, u32 i) {
    return src_f32(t, in, i);
}

static const char* u(Translator& t, const RdnaInst& in, u32 i) {
    return src_u32(t, in, i, TYPE_32);
}

static const char* h(Translator& t, const RdnaInst& in, u32 i) {
    // A half float source: the low or (op_sel) high half, with modifiers.
    const char* bits = src_u32(t, in, i, TYPE_16);
    const char* v = (in.op_sel >> i) & 1 ? fmt(t, "f16tof32(%s >> 16)", bits) : fmt(t, "f16tof32(%s)", bits);
    if (in.src[i].abs)
        v = fmt(t, "abs(%s)", v);
    if (in.src[i].neg)
        v = fmt(t, "(-%s)", v);
    return v;
}

static const char* h_bits(Translator& t, const RdnaInst& in, u32 i) {
    const char* bits = src_u32(t, in, i, TYPE_16);
    const char* v =
        (in.op_sel >> i) & 1 ? fmt(t, "((%s >> 16) & 0xffffu)", bits) : fmt(t, "(%s & 0xffffu)", bits);
    if (in.src[i].abs)
        v = fmt(t, "(%s & 0x7fffu)", v);
    if (in.src[i].neg)
        v = fmt(t, "(%s ^ 0x8000u)", v);
    return v;
}

static const char* u16_src(Translator& t, const RdnaInst& in, u32 i, bool is_signed) {
    const char* bits = src_u32(t, in, i, TYPE_16);
    const char* lo = (in.op_sel >> i) & 1 ? fmt(t, "(%s >> 16)", bits) : bits;
    return is_signed ? fmt(t, "((int)(%s << 16) >> 16)", lo) : fmt(t, "(%s & 0xffffu)", lo);
}

// A packed 16-bit source: inline float constants apply to both halves.
static const char* pk_f16_pair(Translator& t, const RdnaInst& in, u32 i) {
    const char* bits = src_u32(t, in, i, TYPE_16);
    if (in.src[i].kind == OPND_INLINE && in.src[i].reg >= SRC_HALF)
        return fmt(t, "(%s | (%s << 16))", bits, bits);
    return bits;
}

static void vwrite(Translator& t, const RdnaInst& in, const char* value) {
    write_vgpr(t, in, in.dst[0].reg, value);
}

static void vfloat(Translator& t, const RdnaInst& in, const char* value) {
    vwrite(t, in, float_result(t, in, value));
}

// A 16-bit float result: low half, or the high half with op_sel bit 3; the other half is kept.
static void vhalf(Translator& t, const RdnaInst& in, const char* value) {
    const char* v = in.clamp ? fmt(t, "saturate(%s)", value) : value;
    const char* dst = dst_value(t, in);
    if (in.op_sel & 8)
        vwrite(t, in, fmt(t, "((%s & 0xffffu) | (f16_rne(%s) << 16))", dst, v));
    else
        vwrite(t, in, fmt(t, "((%s & 0xffff0000u) | f16_rne(%s))", dst, v));
}

// A 16-bit integer result: low half, or the high half with op_sel bit 3; the other half is kept.
static void vhalf_u16(Translator& t, const RdnaInst& in, const char* value) {
    const char* dst = dst_value(t, in);
    if (in.op_sel & 8)
        vwrite(t, in, fmt(t, "((%s & 0xffffu) | ((%s & 0xffffu) << 16))", dst, value));
    else
        vwrite(t, in, fmt(t, "((%s & 0xffff0000u) | (%s & 0xffffu))", dst, value));
}

// This lane's bit of a mask operand (with two lanes per thread, of the half's dword).
static const char* lane_bit(Translator& t, const RdnaInst& in, u32 i) {
    if (native_wave64(t))
        return fmt(t, "(%s != 0u)", mask_operand64(t, in, i));
    if (t.exact)
        return fmt(t, "(%s != 0u)", mask_operand(t, in, i, lane_mask_part(t)));
    return fmt(t, "(%s != 0u)", src_u32(t, in, i));
}

// A lane mask result of a per-lane instruction (compare, carry): with exact lanes the lanes being
// emitted write their own dword, else every dword of the mask.
static void write_lane_mask(Translator& t, const RdnaOperand& dst, const char* value) {
    if (native_wave64(t)) {
        write_mask64(t, dst, value);
        return;
    }
    if (t.exact) {
        write_sgpr(t, dst, lane_mask_part(t), value);
        return;
    }
    write_sgpr(t, dst, 0, value);
    if (!t.wave32)
        write_sgpr(t, dst, 1, value);
}

// Compares write EXEC && condition to the destination mask (or EXEC itself for CMPX).
static void emit_compare_result(Translator& t, const RdnaInst& in, const char* condition) {
    bool cmpx = strstr(rdna_op_name(in.op), "_cmpx_") != nullptr;
    emit(t,
         t.dpp_has_mask ? "{ uint m_ = mask_of(%s && dpp_en_ && (%s));" : "{ uint m_ = mask_of(%s && (%s));",
         exec_cond(t), condition);
    t.depth++;
    if (cmpx && native_wave64(t)) {
        emit(t, "s126 = m_; s127 = m_;");
    } else if (cmpx && t.exact) {
        emit(t, "s%u = m_;", SRC_EXEC_LO + lane_mask_part(t));
    } else if (cmpx) {
        emit(t, "s126 = m_;");
        if (!t.wave32)
            emit(t, "s127 = m_;");
    } else {
        write_lane_mask(t, in.dst[0], "m_");
    }
    t.depth--;
    emit(t, "}");
}

static bool emit_compare(Translator& t, const RdnaInst& in) {
    const char* name = rdna_op_name(in.op);
    // v_cmp[x]_<cond>_<type>
    const char* cond = strstr(name, "_cmp_") ? name + 6 : name + 7;
    char c[8] = {};
    for (u32 i = 0; i < 7 && cond[i] && cond[i] != '_'; i++)
        c[i] = cond[i];
    const char* type = strrchr(name, '_') + 1;
    if (strcmp(c, "class") == 0) {
        if (strcmp(type, "f32") == 0) {
            emit_compare_result(t, in, fmt(t, "cmp_class(%s, %s)", f(t, in, 0), u(t, in, 1)));
            return true;
        }
        if (strcmp(type, "f16") == 0) {
            emit_compare_result(t, in, fmt(t, "cmp_class_f16(%s, %s)", h_bits(t, in, 0), u(t, in, 1)));
            return true;
        }
        translator_fail(t, "unsupported %s", name);
        return false;
    }
    const char *a, *b;
    bool is_float = type[0] == 'f';
    if (strcmp(type, "f32") == 0) {
        a = f(t, in, 0);
        b = f(t, in, 1);
    } else if (strcmp(type, "f16") == 0) {
        a = h(t, in, 0);
        b = h(t, in, 1);
    } else if (strcmp(type, "i32") == 0) {
        a = fmt(t, "(int)%s", u(t, in, 0));
        b = fmt(t, "(int)%s", u(t, in, 1));
    } else if (strcmp(type, "u32") == 0) {
        a = u(t, in, 0);
        b = u(t, in, 1);
    } else if (strcmp(type, "u16") == 0 || strcmp(type, "i16") == 0) {
        bool s = type[0] == 'i';
        a = s ? fmt(t, "((int)(%s << 16) >> 16)", u(t, in, 0)) : fmt(t, "(%s & 0xffffu)", u(t, in, 0));
        b = s ? fmt(t, "((int)(%s << 16) >> 16)", u(t, in, 1)) : fmt(t, "(%s & 0xffffu)", u(t, in, 1));
    } else if (strcmp(type, "u64") == 0 || strcmp(type, "i64") == 0) {
        bool s = type[0] == 'i';
        a = fmt(t, "%s(%s | ((uint64_t)%s << 32))", s ? "(int64_t)" : "(uint64_t)",
                src_u32(t, in, 0, TYPE_64, 0), src_u32(t, in, 0, TYPE_64, 1));
        b = fmt(t, "%s(%s | ((uint64_t)%s << 32))", s ? "(int64_t)" : "(uint64_t)",
                src_u32(t, in, 1, TYPE_64, 0), src_u32(t, in, 1, TYPE_64, 1));
    } else {
        translator_fail(t, "unsupported %s", name);
        return false;
    }
    const char* e = nullptr;
    // Float "n" conditions are true for unordered (NaN) operands.
    if (!strcmp(c, "f"))
        e = "false";
    else if (!strcmp(c, "t") || !strcmp(c, "tru"))
        e = "true";
    else if (!strcmp(c, "lt"))
        e = fmt(t, "%s < %s", a, b);
    else if (!strcmp(c, "eq"))
        e = fmt(t, "%s == %s", a, b);
    else if (!strcmp(c, "le"))
        e = fmt(t, "%s <= %s", a, b);
    else if (!strcmp(c, "gt"))
        e = fmt(t, "%s > %s", a, b);
    else if (!strcmp(c, "ne"))
        e = fmt(t, "%s != %s", a, b);
    else if (!strcmp(c, "lg"))
        e = fmt(t, "(%s < %s || %s > %s)", a, b, a, b);
    else if (!strcmp(c, "ge"))
        e = fmt(t, "%s >= %s", a, b);
    else if (!strcmp(c, "o"))
        e = fmt(t, "(%s == %s && %s == %s)", a, a, b, b);
    else if (!strcmp(c, "u"))
        e = fmt(t, "(%s != %s || %s != %s)", a, a, b, b);
    else if (!strcmp(c, "nge"))
        e = fmt(t, "!(%s >= %s)", a, b);
    else if (!strcmp(c, "nlg"))
        e = fmt(t, "!(%s < %s || %s > %s)", a, b, a, b);
    else if (!strcmp(c, "ngt"))
        e = fmt(t, "!(%s > %s)", a, b);
    else if (!strcmp(c, "nle"))
        e = fmt(t, "!(%s <= %s)", a, b);
    else if (!strcmp(c, "neq"))
        e = fmt(t, "!(%s == %s)", a, b);
    else if (!strcmp(c, "nlt"))
        e = fmt(t, "!(%s < %s)", a, b);
    (void)is_float;
    if (!e) {
        translator_fail(t, "unsupported %s", name);
        return false;
    }
    emit_compare_result(t, in, e);
    return true;
}

// Access to one particular lane. Without exact lanes (graphics) the desktop wave size is not known, and
// where desktop waves are 32 wide a wave64 program's wave spans two of them: either half may name a
// lane of the other, so this is only exact for wave32 programs (but see emit_readlane_wave64).
static bool lane_in_desktop_wave(Translator& t, const RdnaInst& in) {
    if (!t.exact && !t.wave32) {
        translator_fail(t, "%s in a wave64 program at 0x%x", rdna_op_name(in.op), in.offset);
        return false;
    }
    return true;
}

// v_readlane_b32 of a whole-wave reduction's result: the desktop wave's reduction of the register.
static void write_reduction(Translator& t, const RdnaInst& in, RdnaOp combine) {
    const char* v = u(t, in, 0);
    const char* value = nullptr;
    switch (combine) {
    case OP_V_MIN_U32:
        value = fmt(t, "WaveActiveMin(%s)", v);
        break;
    case OP_V_MAX_U32:
        value = fmt(t, "WaveActiveMax(%s)", v);
        break;
    case OP_V_MIN_I32:
        value = fmt(t, "asuint(WaveActiveMin(asint(%s)))", v);
        break;
    case OP_V_MAX_I32:
        value = fmt(t, "asuint(WaveActiveMax(asint(%s)))", v);
        break;
    case OP_V_OR_B32:
        value = fmt(t, "WaveActiveBitOr(%s)", v);
        break;
    default: // OP_V_AND_B32
        value = fmt(t, "WaveActiveBitAnd(%s)", v);
        break;
    }
    write_sgpr(t, in.dst[0], 0, value);
}

// v_readlane_b32 in a wave64 program without exact lanes. A desktop wave of 64 lanes runs as the console
// wave, lane for lane. One of 32 runs as a console wave whose pixels are all in the low half (console
// waves fill from lane 0): the low lanes are the desktop ones, and the upper ones hold no pixel, only what
// code running in every lane put there. So a low lane reads the desktop lane, and an upper one only the
// result of a whole-wave reduction (wave64_reduction_read): the desktop wave's reduction of the register.
// On a desktop wave of 64 its upper lanes hold the whole wave's result and the low ones the low half's,
// which is part of it; on one of 32 every lane holds the low half's, which is the whole wave's, the upper
// half having added the identity. The operations are idempotent.
static bool emit_readlane_wave64(Translator& t, const RdnaInst& in) {
    u32 lane;
    RdnaOp combine = OP_INVALID;
    if (!constant_lane(t, in.src[1], &lane)) {
        // A lane found in a mask is one of the desktop wave (see the IR emitter's).
        if (in.src[1].kind == OPND_SGPR && sgpr_lane_index(t.tags, in.src[1].reg)) {
            write_sgpr(
                t, in.dst[0], 0,
                fmt(t, "WaveActiveBitOr(WaveGetLaneIndex() == (%s & (WaveGetLaneCount() - 1u)) ? %s : 0u)",
                    u(t, in, 1), u(t, in, 0)));
            return true;
        }
        translator_fail(t, "%s of a lane chosen at run time in a wave64 program at 0x%x", rdna_op_name(in.op),
                        in.offset);
        return false;
    }
    if (in.src[0].kind != OPND_VGPR) {
        write_sgpr(t, in.dst[0], 0, u(t, in, 0)); // the same in every lane
        return true;
    }
    if (lane < 32) {
        write_sgpr(t, in.dst[0], 0, fmt(t, "WaveReadLaneAt(%s, %uu)", u(t, in, 0), lane));
        return true;
    }
    if (!wave64_reduction_read(t, t.inst_index, &combine)) {
        // Other whole-wave steps (see the IR emitter's).
        UpperLaneRead upper;
        if (!wave64_upper_read(t, t.inst_index, &upper)) {
            translator_fail(t, "%s of lane %u in a wave64 program at 0x%x: not a reduction's result",
                            rdna_op_name(in.op), lane, in.offset);
            return false;
        }
        const char* v = u(t, in, 0);
        const char* low = upper.identity ? fmt(t, "%uu", upper.value) : fmt(t, "WaveReadLaneAt(%s, %uu)", v, upper.lane);
        write_sgpr(t, in.dst[0], 0,
                   fmt(t, "(WaveGetLaneCount() > %uu ? WaveReadLaneAt(%s, %uu & (WaveGetLaneCount() - 1u)) : %s)",
                       lane, v, lane, low));
        return true;
    }
    write_reduction(t, in, combine);
    return true;
}

static bool emit_relative_move(Translator& t, const RdnaInst& in) {
    if (!check_relative_vgpr_move(t, in))
        return false;
    const char* m0 = sgpr_data(t, SRC_M0);
    bool split = in.op == OP_V_MOVRELSD_2_B32;
    u32 src = in.src[0].reg, dst = in.dst[0].reg;
    if (relative_vgpr_src(in.op)) {
        emit(t, "{ uint val_ = %s; switch (%s%s) {", vgpr_data(t, 0), m0, split ? " & 1023u" : "");
        t.depth++;
        for (u32 r = src; r < t.vgpr_count; r++)
            emit(t, "case %uu: val_ = %s; break;", r - src, vgpr_data(t, r));
        emit(t, "default: break;");
        emit(t, "}");
    } else {
        const char* data = in.src[0].kind == OPND_VGPR && src >= t.vgpr_count ? vgpr_data(t, 0) : u(t, in, 0);
        emit(t, "{ uint val_ = %s;", data);
        t.depth++;
    }
    if (relative_vgpr_dst(in.op)) {
        const char* index = split ? fmt(t, "((%s >> 16) & 1023u)", m0) : m0;
        emit(t, "if (%s) switch (%s) {", exec_cond(t), index);
        t.depth++;
        for (u32 r = dst; r < t.vgpr_count; r++)
            emit(t, "case %uu: %s = val_; break;", r - dst, vgpr(t, r));
        emit(t, "default: break;");
        t.depth--;
        emit(t, "}");
    } else if (dst < t.vgpr_count) {
        vwrite(t, in, "val_");
    }
    t.depth--;
    emit(t, "}");
    return true;
}

static bool emit_vector(Translator& t, const RdnaInst& in) {
    if (in.has_dpp && (in.op == OP_V_SWAP_B32 || in.op == OP_V_READFIRSTLANE_B32 ||
                       in.op == OP_V_READLANE_B32 || in.op == OP_V_WRITELANE_B32)) {
        translator_fail(t, "DPP on %s", rdna_op_name(in.op));
        return false;
    }
    switch (in.op) {
    case OP_V_NOP:
    case OP_V_PIPEFLUSH:
    case OP_V_CLREXCP:
        return true;
    case OP_V_MOV_B32:
        vwrite(t, in, u(t, in, 0));
        return true;
    case OP_V_MOVRELD_B32:
    case OP_V_MOVRELS_B32:
    case OP_V_MOVRELSD_B32:
    case OP_V_MOVRELSD_2_B32:
        return emit_relative_move(t, in);
    case OP_V_CNDMASK_B32:
        if (in.enc == ENC_VOP3 && (in.src[0].abs || in.src[0].neg || in.src[1].abs || in.src[1].neg))
            vwrite(t, in,
                   fmt(t, "(%s ? asuint(%s) : asuint(%s))", lane_bit(t, in, 2), f(t, in, 1), f(t, in, 0)));
        else
            vwrite(t, in, fmt(t, "(%s ? %s : %s)", lane_bit(t, in, 2), u(t, in, 1), u(t, in, 0)));
        return true;
    case OP_V_READFIRSTLANE_B32:
        t.exec_bits = t.exact; // data, also when written to EXEC
        if (t.lanes == 2 && in.src[0].kind == OPND_VGPR) {
            // The first lane of the console wave's EXEC (lane 0 if none).
            emit(t, "{ uint b0_ = mask_bits(s126), b1_ = mask_bits(s127); uint f_ = b0_ != 0u ? "
                    "firstbitlow(b0_) : "
                    "b1_ != 0u ? 32u + firstbitlow(b1_) : 0u;");
            t.depth++;
            write_sgpr(t, in.dst[0], 0,
                       fmt(t, "read_uniform_lane(f_ < 32u ? %s : %s, f_ & 31u)", vgpr_half(t, in.src[0].reg, 0),
                           vgpr_half(t, in.src[0].reg, 1)));
            t.depth--;
            emit(t, "}");
        } else if (t.exact && in.src[0].kind != OPND_VGPR) {
            write_sgpr(t, in.dst[0], 0, u(t, in, 0)); // the same in every lane
        } else if (native_wave64(t)) {
            emit(t, "{ uint b0_ = mask_bits_lo(s126), b1_ = mask_bits_hi(s126); uint f_ = b0_ != 0u ? "
                    "firstbitlow(b0_) : b1_ != 0u ? 32u + firstbitlow(b1_) : 0u;");
            t.depth++;
            write_sgpr(t, in.dst[0], 0, fmt(t, "read_uniform_lane(%s, f_)", u(t, in, 0)));
            t.depth--;
            emit(t, "}");
        } else if (t.exact) {
            emit(t, "{ uint b_ = mask_bits(s126); uint f_ = b_ != 0u ? firstbitlow(b_) : 0u;");
            t.depth++;
            write_sgpr(t, in.dst[0], 0, fmt(t, "read_uniform_lane(%s, f_)", u(t, in, 0)));
            t.depth--;
            emit(t, "}");
        } else {
            write_sgpr(t, in.dst[0], 0, fmt(t, "read_first(%s, s126)", u(t, in, 0)));
        }
        t.exec_bits = false;
        return true;
    case OP_V_READLANE_B32: {
        // Spill VGPRs (see find_spill_vgprs) keep one variable per lane, in the form it was written in.
        u32 slot, lane;
        if (spill_access(t, in, t.inst_index, &slot, &lane)) {
            t.exec_bits = t.exact && tag_kind(t.tags.spill_tag[slot][lane]) != TAG_MASK;
            write_sgpr(t, in.dst[0], 0, fmt(t, "spill%u_%u", slot, lane));
            t.exec_bits = false;
            return true;
        }
        if (!t.exact && !t.wave32)
            return emit_readlane_wave64(t, in);
        RdnaOp combine;
        if (!t.exact && wave32_reduction_read(t, t.inst_index, &combine)) {
            write_reduction(t, in, combine);
            return true;
        }
        t.exec_bits = t.exact;
        if (t.lanes == 2 && in.src[0].kind == OPND_VGPR) {
            // The lane is the same in every thread: so is the half it is in.
            u32 r = in.src[0].reg;
            if (constant_lane(t, in.src[1], &lane)) {
                write_sgpr(t, in.dst[0], 0,
                           fmt(t, "%s(%s, %uu)", mesh_subwave(t) ? "read_uniform_lane" : "WaveReadLaneAt",
                               vgpr_half(t, r, lane >> 5), lane & 31u));
            } else {
                const char* n = u(t, in, 1);
                write_sgpr(t, in.dst[0], 0,
                           fmt(t, "read_uniform_lane((%s & 32u) != 0u ? %s : %s, %s & 31u)", n,
                               vgpr_half(t, r, 1), vgpr_half(t, r, 0), n));
            }
        } else if (t.exact && (t.wave32 || mesh_subwave(t) || !constant_lane(t, in.src[1], &lane))) {
            // RDNA 4 can return the caller's lane for WaveReadLaneAt(WaveGetLaneIndex(), constant).
            // A VGPR can still contain that raw index after inlining. Broadcast the selected lane instead.
            write_sgpr(t, in.dst[0], 0,
                       fmt(t, "read_uniform_lane(%s, %s & %uu)", u(t, in, 0), u(t, in, 1), t.wave_lanes - 1u));
        } else if (!t.exact && in.src[1].kind == OPND_SGPR && sgpr_lane_index(t.tags, in.src[1].reg)) {
            write_sgpr(t, in.dst[0], 0,
                       fmt(t, "WaveActiveBitOr(WaveGetLaneIndex() == (%s & 31u) ? %s : 0u)", u(t, in, 1),
                           u(t, in, 0)));
        } else {
            write_sgpr(t, in.dst[0], 0,
                       fmt(t, "WaveReadLaneAt(%s, %s & %uu)", u(t, in, 0), u(t, in, 1),
                           t.exact ? t.wave_lanes - 1u : 31u));
        }
        t.exec_bits = false;
        return true;
    }
    case OP_V_WRITELANE_B32: {
        // Writes the lane whatever EXEC says.
        u32 slot, lane;
        if (spill_access(t, in, t.inst_index, &slot, &lane)) {
            emit(t, "spill%u_%u = %s;", slot, lane, raw_operand(t, in, 0, 0));
            return true;
        }
        if (!lane_in_desktop_wave(t, in))
            return false;
        if (!t.exact) {
            emit(t, "if (WaveGetLaneIndex() == (%s & 31u)) %s = %s;", u(t, in, 1), vgpr(t, in.dst[0].reg),
                 u(t, in, 0));
            return true;
        }
        // The value first: reading a mask's bits takes the whole wave.
        u32 r = in.dst[0].reg;
        if (t.lanes == 1)
            emit(t, "{ uint x_ = %s; if (sub_lane() == (%s & %uu)) %s = x_; }", u(t, in, 0), u(t, in, 1),
                 t.wave_lanes - 1u, vgpr(t, r));
        else if (constant_lane(t, in.src[1], &lane))
            emit(t, "{ uint x_ = %s; if (sub_lane() == %uu) %s = x_; }", u(t, in, 0), lane & 31u,
                 vgpr_half(t, r, lane >> 5));
        else
            emit(t,
                 "{ uint x_ = %s, n_ = %s & 63u; if (sub_lane() == (n_ & 31u)) { if (n_ < 32u) %s = "
                 "x_; "
                 "else %s = x_; } }",
                 u(t, in, 0), u(t, in, 1), vgpr_half(t, r, 0), vgpr_half(t, r, 1));
        return true;
    }
    case OP_V_MBCNT_LO_U32_B32:
    case OP_V_MBCNT_HI_U32_B32: {
        bool all = in.src[0].kind == OPND_INLINE && in.src[0].reg == SRC_INT_MAX + 1; // -1
        bool lo = in.op == OP_V_MBCNT_LO_U32_B32;
        if (native_wave64(t)) {
            const char* below =
                all ? "(WaveGetLaneIndex() & 31u)"
                    : fmt(t, "countbits(%s & ((1u << (WaveGetLaneIndex() & 31u)) - 1u))", u(t, in, 0));
            const char* whole = all ? "32u" : fmt(t, "countbits(%s)", u(t, in, 0));
            const char* count = lo ? fmt(t, "(WaveGetLaneIndex() < 32u ? %s : %s)", below, whole)
                                   : fmt(t, "(WaveGetLaneIndex() < 32u ? 0u : %s)", below);
            vwrite(t, in, fmt(t, "(%s + %s)", count, u(t, in, 1)));
            return true;
        }
        if (t.exact) {
            // Set bits of the mask (data: a mask operand reads as its bits) in the console lanes below
            // this one: LO counts lanes 0-31, HI lanes 32-63. The second half's lanes have all of 0-31
            // below them.
            const char* below =
                all ? "sub_lane()"
                    : fmt(t, "countbits(%s & ((1u << sub_lane()) - 1u))", u(t, in, 0));
            const char* whole = all ? "32u" : fmt(t, "countbits(%s)", u(t, in, 0));
            const char* count = lo ? (t.half ? whole : below) : (t.half ? below : nullptr);
            vwrite(t, in, count ? fmt(t, "(%s + %s)", count, u(t, in, 1)) : u(t, in, 1));
            return true;
        }
        // Graphics use host lane numbering. Only a represented ballot counts active predicates.
        if (all)
            vwrite(t, in,
                   lo ? fmt(t, "(min(WaveGetLaneIndex(), 32u) + %s)", u(t, in, 1))
                      : fmt(t, "(max((int)WaveGetLaneIndex() - 32, 0) + %s)", u(t, in, 1)));
        else if (graphics_mask_operand(t, in.src[0]))
            vwrite(t, in,
                   lo ? fmt(t, "(WavePrefixCountBits(%s != 0u) + %s)", u(t, in, 0), u(t, in, 1))
                      : u(t, in, 1));
        else {
            const char* below = lo ? "WaveGetLaneIndex()" : "uint(max(int(WaveGetLaneIndex()) - 32, 0))";
            vwrite(t, in, fmt(t, "(countbits(%s & (%s >= 32u ? ~0u : (1u << (%s & 31u)) - 1u)) + %s)",
                              u(t, in, 0), below, below, u(t, in, 1)));
        }
        return true;
    }
    // Float arithmetic.
    case OP_V_ADD_F32:
        vfloat(t, in, fmt(t, "(%s + %s)", f(t, in, 0), f(t, in, 1)));
        return true;
    case OP_V_SUB_F32:
        vfloat(t, in, fmt(t, "(%s - %s)", f(t, in, 0), f(t, in, 1)));
        return true;
    case OP_V_SUBREV_F32:
        vfloat(t, in, fmt(t, "(%s - %s)", f(t, in, 1), f(t, in, 0)));
        return true;
    case OP_V_MUL_F32:
        vfloat(t, in, fmt(t, "(%s * %s)", f(t, in, 0), f(t, in, 1)));
        return true;
    case OP_V_MUL_LEGACY_F32:
        vfloat(t, in, fmt(t, "mul_legacy(%s, %s)", f(t, in, 0), f(t, in, 1)));
        return true;
    case OP_V_MIN_F32:
        vfloat(t, in, fmt(t, "min(%s, %s)", f(t, in, 0), f(t, in, 1)));
        return true;
    case OP_V_MAX_F32:
        vfloat(t, in, fmt(t, "max(%s, %s)", f(t, in, 0), f(t, in, 1)));
        return true;
    case OP_V_FMAC_F32:
    case OP_V_MAC_F32:
        vfloat(t, in, fmt(t, "mad(%s, %s, asfloat(%s))", f(t, in, 0), f(t, in, 1), dst_value(t, in)));
        return true;
    case OP_V_FMAC_LEGACY_F32:
        vfloat(t, in,
               fmt(t, "(mul_legacy(%s, %s) + asfloat(%s))", f(t, in, 0), f(t, in, 1), dst_value(t, in)));
        return true;
    case OP_V_FMA_F32:
    case OP_V_MAD_F32:
    case OP_V_MADMK_F32:
    case OP_V_MADAK_F32:
    case OP_V_FMAMK_F32:
    case OP_V_FMAAK_F32:
        vfloat(t, in, fmt(t, "mad(%s, %s, %s)", f(t, in, 0), f(t, in, 1), f(t, in, 2)));
        return true;
    case OP_V_MAD_LEGACY_F32:
        vfloat(t, in, fmt(t, "(mul_legacy(%s, %s) + %s)", f(t, in, 0), f(t, in, 1), f(t, in, 2)));
        return true;
    case OP_V_MIN3_F32:
        vfloat(t, in, fmt(t, "min(min(%s, %s), %s)", f(t, in, 0), f(t, in, 1), f(t, in, 2)));
        return true;
    case OP_V_MAX3_F32:
        vfloat(t, in, fmt(t, "max(max(%s, %s), %s)", f(t, in, 0), f(t, in, 1), f(t, in, 2)));
        return true;
    case OP_V_MED3_F32:
        vfloat(t, in, fmt(t, "med3_f32(%s, %s, %s)", f(t, in, 0), f(t, in, 1), f(t, in, 2)));
        return true;
    case OP_V_FRACT_F32:
        vfloat(t, in, fmt(t, "frac(%s)", f(t, in, 0)));
        return true;
    case OP_V_TRUNC_F32:
        vfloat(t, in, fmt(t, "trunc(%s)", f(t, in, 0)));
        return true;
    case OP_V_CEIL_F32:
        vfloat(t, in, fmt(t, "ceil(%s)", f(t, in, 0)));
        return true;
    case OP_V_RNDNE_F32:
        vfloat(t, in, fmt(t, "round(%s)", f(t, in, 0)));
        return true;
    case OP_V_FLOOR_F32:
        vfloat(t, in, fmt(t, "floor(%s)", f(t, in, 0)));
        return true;
    case OP_V_EXP_F32:
        vfloat(t, in, fmt(t, "exp2(%s)", f(t, in, 0)));
        return true;
    case OP_V_LOG_F32:
        vfloat(t, in, fmt(t, "log2(%s)", f(t, in, 0)));
        return true;
    case OP_V_RCP_F32:
    case OP_V_RCP_IFLAG_F32:
        vfloat(t, in, fmt(t, "rcp(%s)", f(t, in, 0)));
        return true;
    case OP_V_RSQ_F32:
        vfloat(t, in, fmt(t, "rsqrt(%s)", f(t, in, 0)));
        return true;
    case OP_V_SQRT_F32:
        vfloat(t, in, fmt(t, "sqrt(%s)", f(t, in, 0)));
        return true;
    case OP_V_SIN_F32:
        vfloat(t, in, fmt(t, "sin_rev(%s)", f(t, in, 0)));
        return true;
    case OP_V_COS_F32:
        vfloat(t, in, fmt(t, "cos_rev(%s)", f(t, in, 0)));
        return true;
    case OP_V_LDEXP_F32:
        vfloat(t, in, fmt(t, "ldexp(%s, (float)(int)%s)", f(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_FREXP_MANT_F32:
        vfloat(t, in, fmt(t, "frexp_mant(%s)", f(t, in, 0)));
        return true;
    case OP_V_FREXP_EXP_I32_F32:
        vwrite(t, in, fmt(t, "(uint)frexp_exp(%s)", f(t, in, 0)));
        return true;
    case OP_V_DIV_SCALE_F32:
        // Division is done exactly in DIV_FIXUP; scaling is the identity and never flags.
        vwrite(t, in, u(t, in, 0));
        write_lane_mask(t, in.dst[1], "0u");
        return true;
    case OP_V_DIV_FMAS_F32:
        vfloat(t, in, fmt(t, "mad(%s, %s, %s)", f(t, in, 0), f(t, in, 1), f(t, in, 2)));
        return true;
    case OP_V_DIV_FIXUP_F32:
        vfloat(t, in, fmt(t, "(%s / %s)", f(t, in, 2), f(t, in, 1)));
        return true;
    case OP_V_CUBEID_F32:
    case OP_V_CUBESC_F32:
    case OP_V_CUBETC_F32:
    case OP_V_CUBEMA_F32: {
        static const char* const k_fn[4] = {"cube_id", "cube_sc", "cube_tc", "cube_ma"};
        vfloat(t, in,
               fmt(t, "%s(float3(%s, %s, %s))", k_fn[in.op - OP_V_CUBEID_F32], f(t, in, 0), f(t, in, 1),
                   f(t, in, 2)));
        return true;
    }
    // Conversions.
    case OP_V_CVT_F32_I32:
        vfloat(t, in, fmt(t, "(float)(int)%s", u(t, in, 0)));
        return true;
    case OP_V_CVT_F32_U32:
        vfloat(t, in, fmt(t, "(float)%s", u(t, in, 0)));
        return true;
    case OP_V_CVT_U32_F32:
        vwrite(t, in, fmt(t, "f32_to_u32(%s)", f(t, in, 0)));
        return true;
    case OP_V_CVT_I32_F32:
        vwrite(t, in, fmt(t, "(uint)f32_to_i32(%s)", f(t, in, 0)));
        return true;
    case OP_V_CVT_RPI_I32_F32:
        vwrite(t, in, fmt(t, "(uint)f32_to_i32(floor(%s + 0.5f))", f(t, in, 0)));
        return true;
    case OP_V_CVT_FLR_I32_F32:
        vwrite(t, in, fmt(t, "(uint)f32_to_i32(floor(%s))", f(t, in, 0)));
        return true;
    case OP_V_CVT_F16_F32:
        vhalf(t, in, f(t, in, 0));
        return true;
    case OP_V_CVT_F32_F16:
        vfloat(t, in, h(t, in, 0));
        return true;
    case OP_V_CVT_F32_F64: {
        if (in.has_dpp || in.has_sdwa || in.omod || in.clamp || in.op_sel) {
            translator_fail(t, "%s with unsupported modifiers", rdna_op_name(in.op));
            return false;
        }
        const RdnaOperand& src = in.src[0];
        const char* lo = src.kind == OPND_LITERAL ? "0u" : src_u32(t, in, 0, TYPE_64, 0);
        const char* hi = src.kind == OPND_LITERAL ? fmt(t, "0x%xu", src.value) : src_u32(t, in, 0, TYPE_64, 1);
        if (src.abs)
            hi = fmt(t, "(%s & 0x7fffffffu)", hi);
        if (src.neg)
            hi = fmt(t, "(%s ^ 0x80000000u)", hi);
        vwrite(t, in, fmt(t, "narrow_f64(%s, %s, float_mode)", lo, hi));
        return true;
    }
    case OP_V_CVT_PKRTZ_F16_F32:
        vwrite(t, in, fmt(t, "cvt_pkrtz(%s, %s)", f(t, in, 0), f(t, in, 1)));
        return true;
    case OP_V_CVT_F32_UBYTE0:
    case OP_V_CVT_F32_UBYTE1:
    case OP_V_CVT_F32_UBYTE2:
    case OP_V_CVT_F32_UBYTE3:
        vfloat(t, in,
               fmt(t, "(float)((%s >> %u) & 0xffu)", u(t, in, 0), 8 * (u32)(in.op - OP_V_CVT_F32_UBYTE0)));
        return true;
    case OP_V_CVT_PKNORM_I16_F32:
        vwrite(t, in,
               fmt(t,
                   "(((uint)(int)round(clamp(%s, -1.0f, 1.0f) * 32767.0f) & 0xffffu) | ((uint)(int)round("
                   "clamp(%s, -1.0f, 1.0f) * 32767.0f) << 16))",
                   f(t, in, 0), f(t, in, 1)));
        return true;
    case OP_V_CVT_PKNORM_U16_F32:
        vwrite(t, in,
               fmt(t, "((uint)round(saturate(%s) * 65535.0f) | ((uint)round(saturate(%s) * 65535.0f) << 16))",
                   f(t, in, 0), f(t, in, 1)));
        return true;
    case OP_V_CVT_PK_U16_U32:
        vwrite(t, in, fmt(t, "(min(%s, 0xffffu) | (min(%s, 0xffffu) << 16))", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_CVT_PK_I16_I32:
        vwrite(t, in,
               fmt(t,
                   "(((uint)clamp((int)%s, -32768, 32767) & 0xffffu) | ((uint)clamp((int)%s, -32768, "
                   "32767) << 16))",
                   u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_CVT_PK_U8_F32: {
        const char* bits = u(t, in, 0);
        if (in.src[0].abs)
            bits = fmt(t, "(%s & 0x7fffffffu)", bits);
        if (in.src[0].neg)
            bits = fmt(t, "(%s ^ 0x80000000u)", bits);
        const char* shift = fmt(t, "((%s & 3u) * 8u)", u(t, in, 1));
        vwrite(t, in,
               fmt(t, "((%s & ~(0xffu << %s)) | (f32_to_u8(%s, float_mode) << %s))", u(t, in, 2), shift,
                   bits, shift));
        return true;
    }
    // Integer arithmetic.
    case OP_V_ADD_NC_U32:
        vwrite(t, in, fmt(t, "(%s + %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_SUB_NC_U32:
        vwrite(t, in, fmt(t, "(%s - %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_SUBREV_NC_U32:
        vwrite(t, in, fmt(t, "(%s - %s)", u(t, in, 1), u(t, in, 0)));
        return true;
    case OP_V_ADD_NC_I32:
        vwrite(t, in, fmt(t, "(%s + %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_SUB_NC_I32:
        vwrite(t, in, fmt(t, "(%s - %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_ADD3_U32:
        vwrite(t, in, fmt(t, "(%s + %s + %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_XAD_U32:
        vwrite(t, in, fmt(t, "((%s ^ %s) + %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_LSHL_ADD_U32:
        vwrite(t, in, fmt(t, "((%s << (%s & 31u)) + %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_ADD_LSHL_U32:
        vwrite(t, in, fmt(t, "((%s + %s) << (%s & 31u))", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_LSHL_OR_B32:
        vwrite(t, in, fmt(t, "((%s << (%s & 31u)) | %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_AND_OR_B32:
        vwrite(t, in, fmt(t, "((%s & %s) | %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_OR3_B32:
        vwrite(t, in, fmt(t, "(%s | %s | %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_XOR3_B32:
        vwrite(t, in, fmt(t, "(%s ^ %s ^ %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_MUL_U32_U24:
        vwrite(t, in, fmt(t, "((%s & 0xffffffu) * (%s & 0xffffffu))", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_MUL_I32_I24:
        vwrite(t, in,
               fmt(t, "(uint)(((int)(%s << 8) >> 8) * ((int)(%s << 8) >> 8))", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_MUL_HI_U32_U24:
        vwrite(t, in,
               fmt(t, "(uint)(((uint64_t)(%s & 0xffffffu) * (%s & 0xffffffu)) >> 32)", u(t, in, 0),
                   u(t, in, 1)));
        return true;
    case OP_V_MAD_U32_U24:
        vwrite(t, in,
               fmt(t, "((%s & 0xffffffu) * (%s & 0xffffffu) + %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_MAD_I32_I24:
        vwrite(t, in,
               fmt(t, "(uint)(((int)(%s << 8) >> 8) * ((int)(%s << 8) >> 8) + (int)%s)", u(t, in, 0),
                   u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_MAD_U32_U16:
        if (in.clamp)
            vwrite(t, in,
                   fmt(t, "(uint)min((uint64_t)%s * %s + %s, 0xffffffffull)", u16_src(t, in, 0, false),
                       u16_src(t, in, 1, false), u(t, in, 2)));
        else
            vwrite(t, in,
                   fmt(t, "(%s * %s + %s)", u16_src(t, in, 0, false), u16_src(t, in, 1, false), u(t, in, 2)));
        return true;
    case OP_V_MAD_I32_I16:
        if (in.clamp)
            vwrite(t, in,
                   fmt(t, "(uint)clamp((int64_t)%s * %s + (int)%s, -2147483648ll, 2147483647ll)",
                       u16_src(t, in, 0, true), u16_src(t, in, 1, true), u(t, in, 2)));
        else
            vwrite(t, in,
                   fmt(t, "(uint)(%s * %s + (int)%s)", u16_src(t, in, 0, true), u16_src(t, in, 1, true),
                       u(t, in, 2)));
        return true;
    case OP_V_MAD_U16: {
        const char* expr = fmt(t, "(%s * %s + %s)", u16_src(t, in, 0, false), u16_src(t, in, 1, false),
                               u16_src(t, in, 2, false));
        vhalf_u16(t, in, in.clamp ? fmt(t, "min(%s, 0xffffu)", expr) : expr);
        return true;
    }
    case OP_V_MAD_I16: {
        const char* expr = fmt(t, "(%s * %s + %s)", u16_src(t, in, 0, true), u16_src(t, in, 1, true),
                               u16_src(t, in, 2, true));
        vhalf_u16(t, in,
                  in.clamp ? fmt(t, "(uint)clamp(%s, -32768, 32767)", expr) : fmt(t, "(uint)%s", expr));
        return true;
    }
    case OP_V_MUL_LO_U32:
        vwrite(t, in, fmt(t, "(%s * %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_MUL_HI_U32:
        vwrite(t, in, fmt(t, "(uint)(((uint64_t)%s * %s) >> 32)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_MUL_HI_I32:
        vwrite(t, in, fmt(t, "(uint)(((int64_t)(int)%s * (int)%s) >> 32)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_MIN_I32:
        vwrite(t, in, fmt(t, "(uint)min((int)%s, (int)%s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_MAX_I32:
        vwrite(t, in, fmt(t, "(uint)max((int)%s, (int)%s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_MIN_U32:
        vwrite(t, in, fmt(t, "min(%s, %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_MAX_U32:
        vwrite(t, in, fmt(t, "max(%s, %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_MIN3_I32:
        vwrite(t, in,
               fmt(t, "(uint)min(min((int)%s, (int)%s), (int)%s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_MAX3_I32:
        vwrite(t, in,
               fmt(t, "(uint)max(max((int)%s, (int)%s), (int)%s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_MIN3_U32:
        vwrite(t, in, fmt(t, "min(min(%s, %s), %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_MAX3_U32:
        vwrite(t, in, fmt(t, "max(max(%s, %s), %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_MED3_I32:
        vwrite(t, in,
               fmt(t, "(uint)med3_i32((int)%s, (int)%s, (int)%s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_MED3_U32:
        vwrite(t, in, fmt(t, "med3_u32(%s, %s, %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    // Bits.
    case OP_V_AND_B32:
        vwrite(t, in, fmt(t, "(%s & %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_OR_B32:
        vwrite(t, in, fmt(t, "(%s | %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_XOR_B32:
        vwrite(t, in, fmt(t, "(%s ^ %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_XNOR_B32:
        vwrite(t, in, fmt(t, "~(%s ^ %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_NOT_B32:
        vwrite(t, in, fmt(t, "~%s", u(t, in, 0)));
        return true;
    case OP_V_BFREV_B32:
        vwrite(t, in, fmt(t, "reversebits(%s)", u(t, in, 0)));
        return true;
    case OP_V_FFBH_U32:
        vwrite(t, in, fmt(t, "ffbh_u32(%s)", u(t, in, 0)));
        return true;
    case OP_V_FFBL_B32:
        vwrite(t, in, fmt(t, "firstbitlow(%s)", u(t, in, 0)));
        return true;
    case OP_V_FFBH_I32:
        vwrite(t, in, fmt(t, "ffbh_i32((int)%s)", u(t, in, 0)));
        return true;
    case OP_V_BCNT_U32_B32:
        vwrite(t, in, fmt(t, "(countbits(%s) + %s)", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_LSHRREV_B32:
        vwrite(t, in, fmt(t, "(%s >> (%s & 31u))", u(t, in, 1), u(t, in, 0)));
        return true;
    case OP_V_ASHRREV_I32:
        vwrite(t, in, fmt(t, "(uint)((int)%s >> (%s & 31u))", u(t, in, 1), u(t, in, 0)));
        return true;
    case OP_V_LSHLREV_B32:
        vwrite(t, in, fmt(t, "(%s << (%s & 31u))", u(t, in, 1), u(t, in, 0)));
        return true;
    case OP_V_BFE_U32:
        vwrite(t, in, fmt(t, "bfe_u32(%s, %s, %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_BFE_I32:
        vwrite(t, in, fmt(t, "(uint)bfe_i32(%s, %s, %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_BFI_B32:
        vwrite(t, in, fmt(t, "((%s & %s) | (~%s & %s))", u(t, in, 0), u(t, in, 1), u(t, in, 0), u(t, in, 2)));
        return true;
    case OP_V_BFM_B32:
        vwrite(t, in, fmt(t, "(((1u << (%s & 31u)) - 1u) << (%s & 31u))", u(t, in, 0), u(t, in, 1)));
        return true;
    case OP_V_ALIGNBIT_B32:
        vwrite(t, in,
               fmt(t, "(uint)((((uint64_t)%s << 32) | %s) >> (%s & 31u))", u(t, in, 0), u(t, in, 1),
                   u(t, in, 2)));
        return true;
    case OP_V_ALIGNBYTE_B32:
        vwrite(t, in,
               fmt(t, "(uint)((((uint64_t)%s << 32) | %s) >> ((%s & 3u) * 8u))", u(t, in, 0), u(t, in, 1),
                   u(t, in, 2)));
        return true;
    case OP_V_PERM_B32:
        vwrite(t, in, fmt(t, "perm_b32(%s, %s, %s)", u(t, in, 0), u(t, in, 1), u(t, in, 2)));
        return true;
    case OP_V_LSHLREV_B64:
    case OP_V_LSHRREV_B64:
    case OP_V_ASHRREV_I64: {
        const char* v = fmt(t, "((uint64_t)%s | ((uint64_t)%s << 32))", src_u32(t, in, 1, TYPE_64, 0),
                            src_u32(t, in, 1, TYPE_64, 1));
        const char* s = fmt(t, "(%s & 63u)", u(t, in, 0));
        const char* r = in.op == OP_V_LSHLREV_B64   ? fmt(t, "(%s << %s)", v, s)
                        : in.op == OP_V_LSHRREV_B64 ? fmt(t, "(%s >> %s)", v, s)
                                                    : fmt(t, "(uint64_t)((int64_t)%s >> %s)", v, s);
        emit(t, "{ uint64_t r_ = %s;", r);
        t.depth++;
        write_vgpr(t, in, in.dst[0].reg, "(uint)r_");
        write_vgpr(t, in, in.dst[0].reg + 1, "(uint)(r_ >> 32)");
        t.depth--;
        emit(t, "}");
        return true;
    }
    // Carries: VOP2 forms use VCC, VOP3 forms name the masks.
    case OP_V_ADD_CO_U32:
    case OP_V_SUB_CO_U32:
    case OP_V_SUBREV_CO_U32:
    case OP_V_ADD_CO_CI_U32:
    case OP_V_SUB_CO_CI_U32:
    case OP_V_SUBREV_CO_CI_U32: {
        bool carry_in =
            in.op == OP_V_ADD_CO_CI_U32 || in.op == OP_V_SUB_CO_CI_U32 || in.op == OP_V_SUBREV_CO_CI_U32;
        bool sub = in.op == OP_V_SUB_CO_U32 || in.op == OP_V_SUB_CO_CI_U32;
        bool rev = in.op == OP_V_SUBREV_CO_U32 || in.op == OP_V_SUBREV_CO_CI_U32;
        const char* a = u(t, in, rev ? 1 : 0);
        const char* b = u(t, in, rev ? 0 : 1);
        const char* c = carry_in ? fmt(t, "(%s ? 1u : 0u)", lane_bit(t, in, 2)) : "0u";
        // Lanes DPP leaves unwritten produce no carry either.
        const char* enabled = t.dpp_has_mask ? fmt(t, "%s && dpp_en_", exec_cond(t)) : exec_cond(t);
        emit(t, "{ uint64_t w_ = (uint64_t)%s %c %s %c %s; uint carry_ = mask_of(%s && (w_ >> 32) != 0u);", a,
             sub || rev ? '-' : '+', b, sub || rev ? '-' : '+', c, enabled);
        t.depth++;
        write_vgpr(t, in, in.dst[0].reg, "(uint)w_");
        RdnaOperand carry = in.dst[1];
        if (carry.kind == OPND_NONE)
            carry = in.dst[0], carry.kind = OPND_SPECIAL, carry.reg = SRC_VCC_LO;
        write_lane_mask(t, carry, "carry_");
        t.depth--;
        emit(t, "}");
        return true;
    }
    case OP_V_MAD_U64_U32: {
        emit(t, "{ uint64_t w_ = (uint64_t)%s * %s + ((uint64_t)%s | ((uint64_t)%s << 32));", u(t, in, 0),
             u(t, in, 1), src_u32(t, in, 2, TYPE_64, 0), src_u32(t, in, 2, TYPE_64, 1));
        t.depth++;
        write_vgpr(t, in, in.dst[0].reg, "(uint)w_");
        write_vgpr(t, in, in.dst[0].reg + 1, "(uint)(w_ >> 32)");
        write_lane_mask(t, in.dst[1], "0u");
        t.depth--;
        emit(t, "}");
        return true;
    }
    // 16-bit floats.
    case OP_V_ADD_F16:
        vhalf(t, in, fmt(t, "(%s + %s)", h(t, in, 0), h(t, in, 1)));
        return true;
    case OP_V_SUB_F16:
        vhalf(t, in, fmt(t, "(%s - %s)", h(t, in, 0), h(t, in, 1)));
        return true;
    case OP_V_SUBREV_F16:
        vhalf(t, in, fmt(t, "(%s - %s)", h(t, in, 1), h(t, in, 0)));
        return true;
    case OP_V_MUL_F16:
        vhalf(t, in, fmt(t, "(%s * %s)", h(t, in, 0), h(t, in, 1)));
        return true;
    case OP_V_MAX_F16:
        vhalf(t, in, fmt(t, "max(%s, %s)", h(t, in, 0), h(t, in, 1)));
        return true;
    case OP_V_MIN_F16:
        vhalf(t, in, fmt(t, "min(%s, %s)", h(t, in, 0), h(t, in, 1)));
        return true;
    case OP_V_FMA_F16:
        vhalf(t, in, fmt(t, "mad(%s, %s, %s)", h(t, in, 0), h(t, in, 1), h(t, in, 2)));
        return true;
    case OP_V_FMAC_F16: {
        const char* acc = fmt(t, "f16tof32(%s)", dst_value(t, in));
        vhalf(t, in, fmt(t, "mad(%s, %s, %s)", h(t, in, 0), h(t, in, 1), acc));
        return true;
    }
    case OP_V_CVT_F16_U16:
        vhalf(t, in, fmt(t, "(float)(%s & 0xffffu)", u(t, in, 0)));
        return true;
    case OP_V_CVT_F16_I16:
        vhalf(t, in, fmt(t, "(float)((int)(%s << 16) >> 16)", u(t, in, 0)));
        return true;
    case OP_V_CVT_U16_F16:
        vwrite(t, in, fmt(t, "(f32_to_u32(%s) & 0xffffu)", h(t, in, 0)));
        return true;
    case OP_V_CVT_I16_F16:
        vhalf_u16(t, in, fmt(t, "(uint)clamp(f32_to_i32(%s), -32768, 32767)", h(t, in, 0)));
        return true;
    case OP_V_CVT_NORM_I16_F16:
    case OP_V_CVT_NORM_U16_F16:
        if (in.clamp || in.omod || in.op_sel) {
            translator_fail(t, "%s with output modifiers or OPSEL", rdna_op_name(in.op));
            return false;
        }
        vwrite(t, in, fmt(t, "norm_f16(%s, float_mode, %s)", h_bits(t, in, 0),
                          in.op == OP_V_CVT_NORM_I16_F16 ? "true" : "false"));
        return true;
    case OP_V_RCP_F16:
        vhalf(t, in, fmt(t, "rcp(%s)", h(t, in, 0)));
        return true;
    case OP_V_SQRT_F16:
        vhalf(t, in, fmt(t, "sqrt(%s)", h(t, in, 0)));
        return true;
    case OP_V_RSQ_F16:
        vhalf(t, in, fmt(t, "rsqrt(%s)", h(t, in, 0)));
        return true;
    case OP_V_EXP_F16:
        vhalf(t, in, fmt(t, "exp2(%s)", h(t, in, 0)));
        return true;
    case OP_V_LOG_F16:
        vhalf(t, in, fmt(t, "log2(%s)", h(t, in, 0)));
        return true;
    case OP_V_FRACT_F16:
        vhalf(t, in, fmt(t, "frac(%s)", h(t, in, 0)));
        return true;
    case OP_V_FLOOR_F16:
        vhalf(t, in, fmt(t, "floor(%s)", h(t, in, 0)));
        return true;
    case OP_V_CEIL_F16:
        vhalf(t, in, fmt(t, "ceil(%s)", h(t, in, 0)));
        return true;
    case OP_V_TRUNC_F16:
        vhalf(t, in, fmt(t, "trunc(%s)", h(t, in, 0)));
        return true;
    case OP_V_RNDNE_F16:
        vhalf(t, in, fmt(t, "round(%s)", h(t, in, 0)));
        return true;
    case OP_V_SIN_F16:
        vhalf(t, in, fmt(t, "sin_rev(%s)", h(t, in, 0)));
        return true;
    case OP_V_COS_F16:
        vhalf(t, in, fmt(t, "cos_rev(%s)", h(t, in, 0)));
        return true;
    case OP_V_MIN3_F16:
        vhalf(t, in, fmt(t, "min(min(%s, %s), %s)", h(t, in, 0), h(t, in, 1), h(t, in, 2)));
        return true;
    case OP_V_MAX3_F16:
        vhalf(t, in, fmt(t, "max(max(%s, %s), %s)", h(t, in, 0), h(t, in, 1), h(t, in, 2)));
        return true;
    case OP_V_MED3_F16:
        vhalf(t, in, fmt(t, "med3_f32(%s, %s, %s)", h(t, in, 0), h(t, in, 1), h(t, in, 2)));
        return true;
    case OP_V_MIN3_I16:
    case OP_V_MAX3_I16:
    case OP_V_MED3_I16:
    case OP_V_MIN3_U16:
    case OP_V_MAX3_U16:
    case OP_V_MED3_U16: {
        // Sign or zero extended to 32 bits, where the order is the same.
        bool is_signed = in.op == OP_V_MIN3_I16 || in.op == OP_V_MAX3_I16 || in.op == OP_V_MED3_I16;
        const char* a = u16_src(t, in, 0, is_signed);
        const char* b = u16_src(t, in, 1, is_signed);
        const char* c = u16_src(t, in, 2, is_signed);
        const char* r;
        if (in.op == OP_V_MIN3_I16 || in.op == OP_V_MIN3_U16)
            r = fmt(t, "(uint)min(min(%s, %s), %s)", a, b, c);
        else if (in.op == OP_V_MAX3_I16 || in.op == OP_V_MAX3_U16)
            r = fmt(t, "(uint)max(max(%s, %s), %s)", a, b, c);
        else
            r = fmt(t, "(uint)%s(%s, %s, %s)", is_signed ? "med3_i32" : "med3_u32", a, b, c);
        vhalf_u16(t, in, r);
        return true;
    }
    case OP_V_ADD_NC_U16:
    case OP_V_SUB_NC_U16:
    case OP_V_MUL_LO_U16:
    case OP_V_MAX_U16:
    case OP_V_MIN_U16:
    case OP_V_LSHLREV_B16:
    case OP_V_LSHRREV_B16:
    case OP_V_ADD_NC_I16:
    case OP_V_SUB_NC_I16:
    case OP_V_MAX_I16:
    case OP_V_MIN_I16:
    case OP_V_ASHRREV_I16: {
        bool is_signed = in.op == OP_V_ADD_NC_I16 || in.op == OP_V_SUB_NC_I16 || in.op == OP_V_MAX_I16 ||
                         in.op == OP_V_MIN_I16 || in.op == OP_V_ASHRREV_I16;
        const char* a = u16_src(t, in, 0, is_signed && in.op != OP_V_ASHRREV_I16);
        const char* b = u16_src(t, in, 1, is_signed);
        const char* r = nullptr;
        switch (in.op) {
        case OP_V_ADD_NC_U16:
        case OP_V_ADD_NC_I16:
            r = fmt(t, "(uint)(%s + %s)", a, b);
            break;
        case OP_V_SUB_NC_U16:
        case OP_V_SUB_NC_I16:
            r = fmt(t, "(uint)(%s - %s)", a, b);
            break;
        case OP_V_MUL_LO_U16:
            r = fmt(t, "(%s * %s)", a, b);
            break;
        case OP_V_MAX_U16:
        case OP_V_MAX_I16:
            r = fmt(t, "(uint)max(%s, %s)", a, b);
            break;
        case OP_V_MIN_U16:
        case OP_V_MIN_I16:
            r = fmt(t, "(uint)min(%s, %s)", a, b);
            break;
        case OP_V_LSHLREV_B16:
            r = fmt(t, "(%s << (%s & 15u))", b, a);
            break;
        case OP_V_LSHRREV_B16:
            r = fmt(t, "(%s >> (%s & 15u))", b, a);
            break;
        default:
            r = fmt(t, "(uint)(%s >> (%s & 15u))", b, a);
            break;
        }
        if (in.clamp) {
            // Saturate to the result type's range (min, max and shifts cannot leave it).
            if (in.op == OP_V_ADD_NC_I16 || in.op == OP_V_SUB_NC_I16)
                r = fmt(t, "(uint)clamp((int)%s, -32768, 32767)", r);
            else if (in.op == OP_V_ADD_NC_U16 || in.op == OP_V_MUL_LO_U16)
                r = fmt(t, "min(%s, 0xffffu)", r);
            else if (in.op == OP_V_SUB_NC_U16)
                r = fmt(t, "(uint)max((int)%s - (int)%s, 0)", a, b);
        }
        vhalf_u16(t, in, r);
        return true;
    }
    case OP_V_PERMLANE16_B32:
    case OP_V_PERMLANEX16_B32: {
        bool x16 = in.op == OP_V_PERMLANEX16_B32;
        bool fi = (in.op_sel & 1) != 0;
        bool bc = (in.op_sel & 2) != 0;
        // The lane select is {S2, S1}: S1 holds the nibbles of lanes 0-7 of each row, S2 those of 8-15.
        const char* lane_fn = t.exact ? "sub_lane()" : "WaveGetLaneIndex()";
        const char* read_fn = t.exact ? "read_lane" : "WaveReadLaneAt";
        emit(t, "{ uint l_ = %s; uint idx_ = l_ & 15u; uint m_ = idx_ < 8u ? %s : %s;",
             lane_fn, u(t, in, 1), u(t, in, 2));
        t.depth++;
        emit(t, "uint sl_ = (%s) | ((m_ >> ((idx_ & 7u) * 4u)) & 15u);",
             x16 ? "((l_ & ~15u) ^ 16u)" : "(l_ & ~15u)");
        if (fi) {
            emit(t, "uint r_ = %s(%s, sl_);", read_fn, u(t, in, 0));
        } else {
            // Both reads run in every lane: a lane may only be read while it takes part in the read.
            emit(t, "uint v_ = %s(%s, sl_); bool act_ = %s(%s ? 1u : 0u, sl_) != 0u;",
                 read_fn, u(t, in, 0), read_fn, exec_cond(t));
            emit(t, "uint r_ = act_ ? v_ : %s;", bc ? "0u" : vgpr(t, in.dst[0].reg));
        }
        vwrite(t, in, "r_");
        t.depth--;
        emit(t, "}");
        return true;
    }
    case OP_V_PACK_B32_F16: {
        // OMOD is ignored for B32 results. CLAMP and destination OPSEL are unspecified for this pack.
        if (in.clamp || (in.op_sel & 8)) {
            translator_fail(t, "%s with CLAMP or destination OPSEL", rdna_op_name(in.op));
            return false;
        }
        const char* lo = h_bits(t, in, 0);
        const char* hi = h_bits(t, in, 1);
        vwrite(t, in, fmt(t, "(%s | (%s << 16))", lo, hi));
        return true;
    }
    case OP_V_PK_FMAC_F16: {
        const char* a = pk_f16_pair(t, in, 0);
        const char* b = pk_f16_pair(t, in, 1);
        const char* d = dst_value(t, in);
        emit(t, "{ uint a_ = %s, b_ = %s, d_ = %s;", a, b, d);
        t.depth++;
        emit(t, "uint lo_ = f16_rne(mad(f16tof32(a_), f16tof32(b_), f16tof32(d_)));");
        emit(t, "uint hi_ = f16_rne(mad(f16tof32(a_ >> 16), f16tof32(b_ >> 16), f16tof32(d_ >> 16)));");
        vwrite(t, in, "(lo_ | (hi_ << 16))");
        t.depth--;
        emit(t, "}");
        return true;
    }
    case OP_V_SWAP_B32: {
        const char* a = vgpr(t, in.dst[0].reg);
        const char* b = vgpr(t, in.src[0].reg);
        emit(t, "if (%s) { uint x_ = %s; %s = %s; %s = x_; }", exec_cond(t), a, a, b, b);
        return true;
    }
    default:
        break;
    }
    translator_fail(t, "unsupported %s", rdna_op_name(in.op));
    return false;
}

// VOP3P: packed 16-bit math and mixed precision FMA.
static const char* mix_source(Translator& t, const RdnaInst& in, u32 i) {
    // op_sel_hi set: a half from the op_sel-selected half; clear: a full float.
    bool half = (in.op_sel_hi >> i) & 1;
    const char* bits = src_u32(t, in, i, half ? TYPE_16 : TYPE_32);
    const char* v = !half                    ? fmt(t, "asfloat(%s)", bits)
                    : ((in.op_sel >> i) & 1) ? fmt(t, "f16tof32(%s >> 16)", bits)
                                             : fmt(t, "f16tof32(%s)", bits);
    if ((in.neg_hi >> i) & 1)
        v = fmt(t, "abs(%s)", v); // for mix instructions, neg_hi is abs
    if (in.src[i].neg)
        v = fmt(t, "(-%s)", v);
    return v;
}

static const char* packed_half(Translator& t, const RdnaInst& in, u32 i, bool high) {
    const char* bits = src_u32(t, in, i, TYPE_16);
    bool sel = high ? (in.op_sel_hi >> i) & 1 : (in.op_sel >> i) & 1;
    const char* v = sel ? fmt(t, "f16tof32(%s >> 16)", bits) : fmt(t, "f16tof32(%s)", bits);
    bool neg = high ? (in.neg_hi >> i) & 1 : in.src[i].neg;
    return neg ? fmt(t, "(-%s)", v) : v;
}

static const char* packed_u16(Translator& t, const RdnaInst& in, u32 i, bool high, bool is_signed) {
    const char* bits = src_u32(t, in, i, TYPE_16);
    bool sel = high ? (in.op_sel_hi >> i) & 1 : (in.op_sel >> i) & 1;
    const char* lo = sel ? fmt(t, "(%s >> 16)", bits) : fmt(t, "(%s & 0xffffu)", bits);
    return is_signed ? fmt(t, "((int)(%s << 16) >> 16)", lo) : lo;
}

static bool emit_vop3p(Translator& t, const RdnaInst& in) {
    switch (in.op) {
    case OP_V_FMA_MIX_F32:
        vfloat(t, in,
               fmt(t, "mad(%s, %s, %s)", mix_source(t, in, 0), mix_source(t, in, 1), mix_source(t, in, 2)));
        return true;
    case OP_V_FMA_MIXLO_F16:
    case OP_V_FMA_MIXHI_F16: {
        const char* v =
            fmt(t, "mad(%s, %s, %s)", mix_source(t, in, 0), mix_source(t, in, 1), mix_source(t, in, 2));
        if (in.clamp)
            v = fmt(t, "saturate(%s)", v);
        const char* dst = dst_value(t, in);
        if (in.op == OP_V_FMA_MIXLO_F16)
            vwrite(t, in, fmt(t, "((%s & 0xffff0000u) | f16_rne(%s))", dst, v));
        else
            vwrite(t, in, fmt(t, "((%s & 0xffffu) | (f16_rne(%s) << 16))", dst, v));
        return true;
    }
    case OP_V_PK_ADD_F16:
    case OP_V_PK_MUL_F16:
    case OP_V_PK_MAX_F16:
    case OP_V_PK_MIN_F16:
    case OP_V_PK_FMA_F16: {
        const char* r[2];
        for (u32 hi = 0; hi < 2; hi++) {
            const char* a = packed_half(t, in, 0, hi);
            const char* b = packed_half(t, in, 1, hi);
            switch (in.op) {
            case OP_V_PK_ADD_F16:
                r[hi] = fmt(t, "(%s + %s)", a, b);
                break;
            case OP_V_PK_MUL_F16:
                r[hi] = fmt(t, "(%s * %s)", a, b);
                break;
            case OP_V_PK_MAX_F16:
                r[hi] = fmt(t, "max(%s, %s)", a, b);
                break;
            case OP_V_PK_MIN_F16:
                r[hi] = fmt(t, "min(%s, %s)", a, b);
                break;
            default:
                r[hi] = fmt(t, "mad(%s, %s, %s)", a, b, packed_half(t, in, 2, hi));
                break;
            }
            if (in.clamp)
                r[hi] = fmt(t, "saturate(%s)", r[hi]);
        }
        vwrite(t, in, fmt(t, "(f16_rne(%s) | (f16_rne(%s) << 16))", r[0], r[1]));
        return true;
    }
    case OP_V_PK_LSHLREV_B16:
    case OP_V_PK_LSHRREV_B16:
    case OP_V_PK_ASHRREV_I16:
    case OP_V_PK_ADD_I16:
    case OP_V_PK_SUB_I16:
    case OP_V_PK_MAX_I16:
    case OP_V_PK_MIN_I16:
    case OP_V_PK_ADD_U16:
    case OP_V_PK_SUB_U16:
    case OP_V_PK_MAX_U16:
    case OP_V_PK_MIN_U16:
    case OP_V_PK_MUL_LO_U16:
    case OP_V_PK_MAD_I16:
    case OP_V_PK_MAD_U16: {
        bool is_signed = in.op == OP_V_PK_ASHRREV_I16 || in.op == OP_V_PK_ADD_I16 ||
                         in.op == OP_V_PK_SUB_I16 || in.op == OP_V_PK_MAX_I16 || in.op == OP_V_PK_MIN_I16 ||
                         in.op == OP_V_PK_MAD_I16;
        const char* r[2];
        for (u32 hi = 0; hi < 2; hi++) {
            const char* a = packed_u16(t, in, 0, hi, is_signed && in.op != OP_V_PK_ASHRREV_I16);
            const char* b = packed_u16(t, in, 1, hi, is_signed);
            switch (in.op) {
            case OP_V_PK_LSHLREV_B16:
                r[hi] = fmt(t, "((%s << (%s & 15u)) & 0xffffu)", b, a);
                break;
            case OP_V_PK_LSHRREV_B16:
                r[hi] = fmt(t, "(%s >> (%s & 15u))", b, a);
                break;
            case OP_V_PK_ASHRREV_I16:
                r[hi] = fmt(t, "((uint)(%s >> (%s & 15u)) & 0xffffu)", b, a);
                break;
            case OP_V_PK_ADD_I16:
            case OP_V_PK_ADD_U16:
                r[hi] = fmt(t, "(uint)(%s + %s)", a, b);
                break;
            case OP_V_PK_SUB_I16:
            case OP_V_PK_SUB_U16:
                r[hi] = fmt(t, "(uint)(%s - %s)", a, b);
                break;
            case OP_V_PK_MUL_LO_U16:
                r[hi] = fmt(t, "(%s * %s)", a, b);
                break;
            case OP_V_PK_MAX_I16:
            case OP_V_PK_MAX_U16:
                r[hi] = fmt(t, "(uint)max(%s, %s)", a, b);
                break;
            case OP_V_PK_MIN_I16:
            case OP_V_PK_MIN_U16:
                r[hi] = fmt(t, "(uint)min(%s, %s)", a, b);
                break;
            default:
                r[hi] = fmt(t, "(uint)(%s * %s + %s)", a, b, packed_u16(t, in, 2, hi, is_signed));
                break;
            }
            if (in.clamp && in.op == OP_V_PK_SUB_U16)
                r[hi] = fmt(t, "(uint)max((int)%s - (int)%s, 0)", a, b); // the uint difference wraps
            else if (in.clamp && is_signed)
                r[hi] = fmt(t, "(uint)clamp((int)%s, -32768, 32767)", r[hi]);
            else if (in.clamp)
                r[hi] = fmt(t, "min(%s, 0xffffu)", r[hi]);
        }
        vwrite(t, in, fmt(t, "((%s & 0xffffu) | ((%s & 0xffffu) << 16))", r[0], r[1]));
        return true;
    }
    case OP_V_DOT2_F32_F16: {
        const char* a0 = packed_half(t, in, 0, false);
        const char* a1 = packed_half(t, in, 0, true);
        const char* b0 = packed_half(t, in, 1, false);
        const char* b1 = packed_half(t, in, 1, true);
        vfloat(t, in, fmt(t, "(%s * %s + %s * %s + asfloat(%s))", a0, b0, a1, b1, src_u32(t, in, 2)));
        return true;
    }
    default:
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
}

static bool begin_dpp(Translator& t, const RdnaInst& in) {
    const char* v = vgpr_data(t, in.src[0].reg);
    u32 c = in.dpp.ctrl;
    const char* addr = nullptr;
    bool always_in_bounds = true;
    if (in.dpp.dpp8) {
        u32 packed = 0;
        for (u32 i = 0; i < 8; i++)
            packed |= (u32)(in.dpp.sel8[i] & 7u) << (3 * i);
        addr =
            fmt(t, "uint sl_ = (l_ & ~7u) | ((0x%06xu >> ((l_ & 7u) * 3u)) & 7u); bool b_ = true;", packed);
    } else if (c <= 0xFF) {
        addr = fmt(t, "uint sl_ = (l_ & ~3u) | ((0x%02xu >> ((l_ & 3u) * 2u)) & 3u); bool b_ = true;", c);
    } else if (c >= 0x101 && c <= 0x10F) {
        u32 k = c - 0x100;
        always_in_bounds = false;
        addr = fmt(t, "bool b_ = (l_ & 15u) < %uu; uint sl_ = l_ + %uu;", 16u - k, k);
    } else if (c >= 0x111 && c <= 0x11F) {
        u32 k = c - 0x110;
        always_in_bounds = false;
        addr = fmt(t, "bool b_ = (l_ & 15u) >= %uu; uint sl_ = l_ - %uu;", k, k);
    } else if (c >= 0x121 && c <= 0x12F) {
        u32 k = c - 0x120;
        addr = fmt(t, "uint sl_ = (l_ & ~15u) | ((l_ + %uu) & 15u); bool b_ = true;", 16u - k);
    } else if (c == 0x140 || c == 0x141) {
        // Mirrors within the row or half-row: lane i reads lane 15 - i (7 - i).
        addr = fmt(t, "uint sl_ = l_ ^ %uu; bool b_ = true;", c == 0x140 ? 15u : 7u);
    } else if (c >= 0x150 && c <= 0x15F) {
        addr = fmt(t, "uint sl_ = (l_ & ~15u) | %uu; bool b_ = true;", c - 0x150);
    } else if (c >= 0x160 && c <= 0x16F) {
        addr = fmt(t, "uint sl_ = l_ ^ %uu; bool b_ = true;", c - 0x160);
    } else {
        // Includes the wave shifts, rotates and row broadcasts of older generations (not in RDNA 2).
        translator_fail(t, "unsupported DPP ctrl 0x%x on %s", c, rdna_op_name(in.op));
        return false;
    }
    // Rows are 16 lanes. Without exact lanes a wave64 program on a 32-wide desktop wave has its upper
    // rows in another desktop wave, where they would count as rows 0 and 1: row masks treating the
    // halves differently can't be honored then (the desktop wave size is not known). With two lanes per
    // thread, the second half's rows are 2 and 3.
    if (!t.exact && !t.wave32 && ((in.dpp.row_mask ^ (in.dpp.row_mask >> 2)) & 3u) != 0) {
        translator_fail(t, "DPP row_mask 0x%x splits wave64 halves at 0x%x", in.dpp.row_mask, in.offset);
        return false;
    }
    const char* lane_fn = t.exact ? "sub_lane()" : "WaveGetLaneIndex()";
    const char* read_fn = t.exact ? "read_lane" : "WaveReadLaneAt";
    emit(t, "{ uint l_ = %s; %s", lane_fn, addr);
    t.depth++;
    // Without FI, inactive source lanes are invalid sources: they read 0 with BOUND_CTRL (and in DPP8)
    // and leave the destination unwritten otherwise, like source lanes out of the row.
    bool check_source = !in.dpp.dpp8 && !in.dpp.fetch_inactive && !in.dpp.bound_ctrl;
    const char* src_expr = in.dpp.fetch_inactive ? v : fmt(t, "(%s ? %s : 0u)", exec_cond(t), v);
    // The reads run in every lane (a lane may only be read while it takes part); bounds apply after.
    // Rows never cross a 32-lane half, so with exact lanes the source is in the desktop wave.
    const char* wrap = t.exact ? fmt(t, "%uu", t.wave_lanes - 1u) : "(WaveGetLaneCount() - 1u)";
    emit(t, "uint dpp0_ = %s(%s, sl_ & %s);", read_fn, src_expr, wrap);
    if (check_source)
        emit(t, "bool sa_ = %s(%s ? 1u : 0u, sl_ & %s) != 0u;", read_fn, exec_cond(t), wrap);
    if (!always_in_bounds)
        emit(t, "dpp0_ = b_ ? dpp0_ : 0u;");
    bool bounds_disable = !always_in_bounds && !in.dpp.bound_ctrl;
    if (!in.dpp.dpp8 &&
        (in.dpp.row_mask != 0xF || in.dpp.bank_mask != 0xF || bounds_disable || check_source)) {
        emit(t,
             "bool dpp_en_ = ((0x%xu >> %s) & 1u) != 0u && ((0x%xu >> ((l_ >> 2) & 3u)) & 1u) "
             "!= "
             "0u%s%s;",
             in.dpp.row_mask, t.half ? "((l_ >> 4) + 2u)" : "((l_ >> 4) & 3u)", in.dpp.bank_mask,
             bounds_disable ? " && b_" : "", check_source ? " && sa_" : "");
        t.dpp_has_mask = true;
    }
    t.dpp_active = true;
    return true;
}

bool emit_alu(Translator& t, const RdnaInst& in) {
    switch (in.enc) {
    case ENC_SOP1:
    case ENC_SOP2:
    case ENC_SOPC:
    case ENC_SOPK:
        return emit_scalar(t, in);
    case ENC_VOP3P:
        return emit_vop3p(t, in);
    default:
        break;
    }
    bool dpp = in.has_dpp;
    if (dpp && !begin_dpp(t, in))
        return false;
    bool ok = rdna_op_encoding(in.op) == ENC_VOPC ? emit_compare(t, in) : emit_vector(t, in);
    if (dpp) {
        t.dpp_active = false;
        t.dpp_has_mask = false;
        t.depth--;
        emit(t, "}");
    }
    return ok;
}
