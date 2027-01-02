// Console shader translation to the IR: scalar and vector ALU instructions, mirroring translate_alu.cpp op
// for op, with exact lanes (compute) and without (graphics: masks are broadcast in every lane of a desktop
// wave of unknown size, and the operations that look at a whole mask ask the desktop wave). HLSL
// intrinsics and helper functions become the IR DXC makes of them (intrinsics as dx.op calls, the helpers'
// bodies in line), so both paths compute the same.

#include <string.h>

#include "shader/translate_ir_internal.h"

// --- helpers -----------------------------------------------------------------------------------------

static IrVal src(IrTranslator& x, const RdnaInst& in, u32 i, u32 part = 0) {
    return ti_src_u32(x, in, i, TYPE_32, part);
}

// The destination register's old value, which accumulating and half-writing instructions read (the lane
// analysis must know: see lane_write_replaces).
static IrVal dst_value(IrTranslator& x, const RdnaInst& in) {
    if (lane_write_replaces(x.t, in))
        x.t.lane_check_failed = true;
    return ti_vgpr_data(x, in.dst[0].reg);
}

static IrVal src64(IrTranslator& x, const RdnaInst& in, u32 i) {
    return x.wide(src(x, in, i, 0), src(x, in, i, 1));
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

static void write64(IrTranslator& x, const RdnaOperand& dst, IrVal value) {
    ti_write_sgpr(x, dst, 0, x.trunc(value));
    ti_write_sgpr(x, dst, 1, x.hi32(value));
}

// A 64-bit result and SCC = (result != 0), from the value (data written to EXEC becomes the mask form,
// which SCC must not be read back from). The HLSL emitter reads SCC back from the destination registers
// where it isn't EXEC, which is the same but for a null destination.
static void write64_scc(IrTranslator& x, const RdnaOperand& dst, IrVal value) {
    write64(x, dst, value);
    ti_set_scc(x, x.nonzero(value));
}

static IrVal logic(IrTranslator& x, RdnaOp op, IrVal a, IrVal b) {
    switch (op) {
    case OP_S_AND_B32:
    case OP_S_AND_B64:
        return x.band(a, b);
    case OP_S_OR_B32:
    case OP_S_OR_B64:
        return x.bor(a, b);
    case OP_S_XOR_B32:
    case OP_S_XOR_B64:
        return x.bxor(a, b);
    case OP_S_ANDN2_B32:
    case OP_S_ANDN2_B64:
        return x.band(a, x.bnot(b));
    case OP_S_ORN2_B32:
    case OP_S_ORN2_B64:
        return x.bor(a, x.bnot(b));
    case OP_S_NAND_B32:
    case OP_S_NAND_B64:
        return x.bnot(x.band(a, b));
    case OP_S_NOR_B32:
    case OP_S_NOR_B64:
        return x.bnot(x.bor(a, b));
    case OP_S_XNOR_B32:
    case OP_S_XNOR_B64:
        return x.bnot(x.bxor(a, b));
    default:
        return x.k(0);
    }
}

// Whether a scalar source holds a mask (constants are data).
static bool source_is_mask(IrTranslator& x, const RdnaInst& in, u32 i, u32 part = 0) {
    const RdnaOperand& o = in.src[i];
    if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL))
        return ti_sgpr_is_mask(x, o.reg + part);
    return false;
}

// The new EXEC of a SAVEEXEC or WREXEC operation from source `s` and EXEC `e` (one dword).
static IrVal saveexec_value(IrTranslator& x, RdnaOp op, IrVal s, IrVal e, bool* wrexec) {
    *wrexec = false;
    switch (op) {
    case OP_S_AND_SAVEEXEC_B64:
    case OP_S_AND_SAVEEXEC_B32:
        return x.band(s, e);
    case OP_S_OR_SAVEEXEC_B64:
    case OP_S_OR_SAVEEXEC_B32:
        return x.bor(s, e);
    case OP_S_XOR_SAVEEXEC_B64:
    case OP_S_XOR_SAVEEXEC_B32:
        return x.bxor(s, e);
    case OP_S_ANDN2_SAVEEXEC_B64:
    case OP_S_ANDN2_SAVEEXEC_B32:
        return x.band(s, x.bnot(e));
    case OP_S_ORN2_SAVEEXEC_B64:
    case OP_S_ORN2_SAVEEXEC_B32:
        return x.bor(s, x.bnot(e));
    case OP_S_NAND_SAVEEXEC_B64:
    case OP_S_NAND_SAVEEXEC_B32:
        return x.bnot(x.band(s, e));
    case OP_S_NOR_SAVEEXEC_B64:
    case OP_S_NOR_SAVEEXEC_B32:
        return x.bnot(x.bor(s, e));
    case OP_S_XNOR_SAVEEXEC_B64:
    case OP_S_XNOR_SAVEEXEC_B32:
        return x.bnot(x.bxor(s, e));
    case OP_S_ANDN1_SAVEEXEC_B64:
    case OP_S_ANDN1_SAVEEXEC_B32:
        return x.band(x.bnot(s), e);
    case OP_S_ORN1_SAVEEXEC_B64:
    case OP_S_ORN1_SAVEEXEC_B32:
        return x.bor(x.bnot(s), e);
    case OP_S_ANDN1_WREXEC_B64:
    case OP_S_ANDN1_WREXEC_B32:
        *wrexec = true;
        return x.band(x.bnot(s), e);
    case OP_S_ANDN2_WREXEC_B64:
    case OP_S_ANDN2_WREXEC_B32:
        *wrexec = true;
        return x.band(s, x.bnot(e));
    default:
        return IR_NONE;
    }
}

// SCC of a mask result (one or two dwords): any lane set. A wave operation: only where SCC is read.
static void set_mask_scc(IrTranslator& x, IrVal lo, IrVal hi) {
    if (!ti_scc_needed(x))
        return;
    IrVal any = x.ne(lo, x.k(0));
    if (hi && x.t.lanes == 2)
        any = x.lor(any, x.ne(hi, x.k(0)));
    ti_set_scc(x, ti_wave_any(x, any));
}

// Two lanes per thread: EXEC dword by dword, each in its half.
static bool emit_saveexec_halves(IrTranslator& x, const RdnaInst& in) {
    if (in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32) {
        translator_fail(x.t, "%s in a wave64 program at 0x%x", rdna_op_name(in.op), in.offset);
        return false;
    }
    bool wrexec = false;
    IrVal old0 = ti_sgpr(x, SRC_EXEC_LO), old1 = ti_sgpr(x, SRC_EXEC_HI);
    IrVal n0 = saveexec_value(x, in.op, ti_mask_operand(x, in, 0, 0), old0, &wrexec);
    IrVal n1 = saveexec_value(x, in.op, ti_mask_operand(x, in, 0, 1), old1, &wrexec);
    if (!n0 || !n1) {
        translator_fail(x.t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
    ti_flush_lazy_vgprs(x);
    ir_var_write(x.m, x.sgpr_var[SRC_EXEC_LO], n0);
    ir_var_write(x.m, x.sgpr_var[SRC_EXEC_HI], n1);
    ti_write_sgpr(x, in.dst[0], 0, wrexec ? n0 : old0);
    ti_write_sgpr(x, in.dst[0], 1, wrexec ? n1 : old1);
    set_mask_scc(x, ti_sgpr(x, SRC_EXEC_LO), ti_sgpr(x, SRC_EXEC_HI));
    return true;
}

// The SAVEEXEC and WREXEC families: SAVEEXEC writes the old EXEC to dst, WREXEC writes the new EXEC.
static bool emit_saveexec(IrTranslator& x, const RdnaInst& in) {
    if (x.t.lanes == 2)
        return emit_saveexec_halves(x, in);
    bool nw64 = native_wave64(x.t);
    if (nw64 && in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32) {
        translator_fail(x.t, "%s in a wave64 program at 0x%x", rdna_op_name(in.op), in.offset);
        return false;
    }
    bool wrexec = false;
    IrVal old = ti_sgpr(x, SRC_EXEC_LO);
    IrVal src_mask = nw64 ? ti_mask_operand64(x, in, 0) : ti_mask_operand(x, in, 0, 0);
    IrVal value = saveexec_value(x, in.op, src_mask, old, &wrexec);
    if (!value) {
        translator_fail(x.t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
    ti_flush_lazy_vgprs(x);
    ir_var_write(x.m, x.sgpr_var[SRC_EXEC_LO], value);
    ir_var_write(x.m, x.sgpr_var[SRC_EXEC_HI], value);
    if (nw64) {
        ti_write_mask64(x, in.dst[0], wrexec ? value : old);
    } else {
        ti_write_sgpr(x, in.dst[0], 0, wrexec ? value : old);
        if (!x.t.wave32)
            ti_write_sgpr(x, in.dst[0], 1, wrexec ? value : old);
    }
    set_mask_scc(x, ti_sgpr(x, SRC_EXEC_LO), IR_NONE);
    return true;
}

// A moved scalar dword. It keeps its form (mask or data, the tags follow), except into EXEC, which only
// holds masks.
static IrVal moved(IrTranslator& x, const RdnaInst& in, u32 part) {
    if (!x.t.exact)
        return src(x, in, 0, part);
    if (is_exec_dword(in.dst[0].reg + part) && in.dst[0].kind == OPND_SPECIAL)
        return ti_mask_operand(x, in, 0, part);
    return ti_raw_operand(x, in, 0, part);
}

// A conditional move's dword: both outcomes must have one form.
static IrVal moved_if(IrTranslator& x, const RdnaInst& in, u32 part) {
    if (x.t.exact && !(in.dst[0].kind == OPND_SPECIAL && is_exec_dword(in.dst[0].reg + part)) &&
        ti_sgpr_is_mask(x, in.dst[0].reg + part) != source_is_mask(x, in, 0, part)) {
        translator_fail(x.t, "%s at 0x%x moves a lane mask over data or back", rdna_op_name(in.op),
                        in.offset);
        return x.k(0);
    }
    return moved(x, in, part);
}

// `if (scc) s<reg> = value;` (the conditional moves write the register directly, as their HLSL does).
static void write_if_scc(IrTranslator& x, u32 reg, IrVal value) {
    IrVar var = x.sgpr_var[reg & 127];
    ir_var_write(x.m, var, x.sel(ti_scc(x), value, ir_var_read(x.m, var)));
}

// Whether a bitwise operation works on masks: it does if a source is one, or it writes EXEC; data sources
// are then converted to masks (bitwise operations work on either form alike).
static bool bitwise_on_masks(IrTranslator& x, const RdnaInst& in) {
    if (native_wave64(x.t) && in.dst[0].count == 1)
        return false;
    if (writes_exec_dword(in.dst[0]))
        return true;
    for (u32 i = 0; i < in.num_src; i++) {
        u32 cnt = native_wave64(x.t) && in.src[i].count ? in.src[i].count : 1u;
        for (u32 p = 0; p < cnt; p++)
            if (source_is_mask(x, in, i, p))
                return true;
    }
    return false;
}

// Without exact lanes: whether a scalar result is a mask by its sources and destination, so that its SCC
// counts lanes across the wave (result_is_mask).
static bool result_is_mask(IrTranslator& x, const RdnaInst& in) {
    if (x.t.exact)
        return false;
    const RdnaOperand& d = in.dst[0];
    if (d.kind == OPND_SPECIAL && (d.reg == SRC_EXEC_LO || d.reg == SRC_VCC_LO))
        return true;
    for (u32 i = 0; i < in.num_src; i++) {
        const RdnaOperand& o = in.src[i];
        if (o.kind == OPND_SPECIAL && (o.reg == SRC_EXEC_LO || o.reg == SRC_VCC_LO))
            return true;
        if (o.kind == OPND_SGPR && tag_kind(x.t.tags.sgpr[o.reg & 127]) == TAG_MASK)
            return true;
    }
    return false;
}

// HLSL helpers of the translated programs (k_preamble in translate_emit.cpp), in line.

// bfe_u32(v, o, w): o &= 31; w &= 31; w == 0 ? 0 : (v >> o) & ((1 << w) - 1)
static IrVal bfe_u32(IrTranslator& x, IrVal v, IrVal o, IrVal w) {
    o = x.band(o, x.k(31));
    w = x.band(w, x.k(31));
    IrVal field = x.band(x.lshr(v, o), x.sub(x.shl(x.k(1), w), x.k(1)));
    return x.sel(x.eq(w, x.k(0)), x.k(0), field);
}

// bfe_i32(v, o, w): o &= 31; w &= 31; w == 0 ? 0 : the field sign-extended from its top bit. A field running past
// bit 31 takes the bits above as the sign, as the console does: v >> o (arithmetic), then the low w bits
// sign-extended.
static IrVal bfe_i32(IrTranslator& x, IrVal v, IrVal o, IrVal w) {
    o = x.band(o, x.k(31));
    w = x.band(w, x.k(31));
    IrVal shifted = x.ashr(v, o);
    IrVal field = x.ashr(x.shl(shifted, x.sub(x.k(32), w)), x.sub(x.k(32), w));
    return x.sel(x.eq(w, x.k(0)), x.k(0), field);
}

// The scalar forms take a 7-bit width (S1[22:16]): 32 and more take every bit from the offset on.
static IrVal s_bfe(IrTranslator& x, IrVal v, IrVal c, bool is_signed) {
    IrVal o = x.band(c, x.k(31));
    IrVal w = x.band(x.lshri(c, 16u), x.k(0x7Fu));
    IrVal whole = is_signed ? x.ashr(v, o) : x.lshr(v, o);
    IrVal field = is_signed ? bfe_i32(x, v, o, w) : bfe_u32(x, v, o, w);
    return x.sel(x.icmp(IR_ICMP_UGE, w, x.k(32)), whole, field);
}

static IrVal firstbitlow(IrTranslator& x, IrVal v) {
    return x.dx(DXOP_FirstbitLo, IR_I32, v);
}

// ffbh_u32 (v == 0 ? ~0 : 31 - firstbithigh(v)) is FirstbitHi itself (it counts from the top, ~0 for 0).
static IrVal ffbh_u32(IrTranslator& x, IrVal v) {
    return x.dx(DXOP_FirstbitHi, IR_I32, v);
}

// ffbh_i32 likewise is FirstbitSHi.
static IrVal ffbh_i32(IrTranslator& x, IrVal v) {
    return x.dx(DXOP_FirstbitSHi, IR_I32, v);
}

static IrVal countbits(IrTranslator& x, IrVal v) {
    return x.dx(DXOP_Countbits, IR_I32, v);
}

// Without exact lanes, masks across the desktop wave (k_preamble's wave_count, wave_first, wave_last and
// wave_first_zero): the lanes whose mask is set, counted or searched in the wave's ballot.
static IrVal wave_count(IrTranslator& x, IrVal mask) {
    return x.dx(DXOP_WaveAllBitCount, IR_VOID, x.nonzero(mask));
}

static IrVal wave_first(IrTranslator& x, IrVal mask) {
    IrVal ballot = x.dx(DXOP_WaveActiveBallot, IR_VOID, x.nonzero(mask));
    IrVal r = x.k(0xFFFFFFFFu);
    for (u32 i = 4; i-- > 0;) {
        IrVal b = ir_extract(x.m, ballot, i);
        r = x.sel(x.nonzero(b), x.add(x.k(32 * i), firstbitlow(x, b)), r);
    }
    return r;
}

// wave_last: the last lane whose mask is set (firstbithigh(b) = 31 - FirstbitHi(b) of the highest nonzero
// ballot dword), ~0 if none.
static IrVal wave_last(IrTranslator& x, IrVal mask) {
    IrVal ballot = x.dx(DXOP_WaveActiveBallot, IR_VOID, x.nonzero(mask));
    IrVal r = x.k(0xFFFFFFFFu);
    for (u32 i = 0; i < 4; i++) {
        IrVal b = ir_extract(x.m, ballot, i);
        r = x.sel(x.nonzero(b), x.sub(x.k(32 * i + 31), ffbh_u32(x, b)), r);
    }
    return r;
}

static IrVal wave_first_zero(IrTranslator& x, IrVal mask, u32 width) {
    IrVal ballot = x.dx(DXOP_WaveActiveBallot, IR_VOID, x.nonzero(mask));
    IrVal lo = x.bnot(ir_extract(x.m, ballot, 0));
    IrVal hi = width > 32 ? x.bnot(ir_extract(x.m, ballot, 1)) : x.k(0);
    return x.sel(x.nonzero(lo), firstbitlow(x, lo),
                 x.sel(x.nonzero(hi), x.add(x.k(32), firstbitlow(x, hi)), x.k(0xFFFFFFFFu)));
}

static IrVal iabs(IrTranslator& x, IrVal v) {
    return x.imax(v, x.sub(x.k(0), v)); // abs(int) as DXC lowers it
}

// lo ? f(lo) : hi ? 32 + f(hi) : ~0, of a 64-bit operand's dwords.
static IrVal bit64(IrTranslator& x, IrVal first, IrVal second, IrVal f_first, IrVal f_second) {
    IrVal none = x.k(0xFFFFFFFFu);
    return x.sel(x.nonzero(first), f_first, x.sel(x.nonzero(second), x.add(x.k(32), f_second), none));
}

// Each bit of the low or high 16 bits of `v` twice (s_bitreplicate_b64_b32, which widens wave32 masks):
// the bits spread out by halving shifts, the same as the HLSL's loop.
static IrVal replicate16(IrTranslator& x, IrVal v) {
    static const u32 k_masks[4] = {0x00FF00FFu, 0x0F0F0F0Fu, 0x33333333u, 0x55555555u};
    IrVal r = x.band(v, x.k(0xFFFFu));
    for (u32 i = 0; i < 4; i++)
        r = x.band(x.bor(r, x.shli(r, 8u >> i)), x.k(k_masks[i]));
    return x.bor(r, x.shli(r, 1u));
}

// --- scalar ------------------------------------------------------------------------------------------

static bool emit_scalar_op(IrTranslator& x, const RdnaInst& in);

static bool emit_scalar(IrTranslator& x, const RdnaInst& in) {
    // Results that are data (anything but moves, bitwise operations and selects, which handle masks
    // themselves) are converted where written to EXEC.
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
    x.t.exec_bits = x.t.exact && !forms;
    bool ok = emit_scalar_op(x, in);
    x.t.exec_bits = false;
    return ok;
}

static bool emit_scalar_op(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    const RdnaOperand& d = in.dst[0];
    if (descriptor_edit(t, t.tags, in)) {
        IrVal set = x.kbool(true); // SCC: the result isn't 0
        if (in.op == OP_S_AND_B32)
            set = x.ne(x.band(ti_src_u32(x, in, 0), x.k(GFX7_IMAGE_UNORM_MASK)), x.k(0));
        ti_write_sgpr(x, d, 0, ti_sgpr(x, in.src[0].reg));
        ti_set_scc(x, set);
        return true;
    }
    IrVal r = IR_NONE; // the cases that break out compute r, written to d (and maybe SCC)
    switch (in.op) {
    case OP_S_MOV_B32:
        if (native_wave64(t)) {
            if (d.kind == OPND_SPECIAL && is_exec_dword(d.reg))
                ti_write_sgpr(x, d, 0, ti_mask_half(x, in, 0, 0, d.reg == SRC_EXEC_HI ? 1u : 0u));
            else if (source_is_mask(x, in, 0, 0))
                ti_write_sgpr(x, d, 0, ti_sgpr_data(x, in.src[0].reg));
            else
                ti_write_sgpr(x, d, 0, ti_raw_operand(x, in, 0, 0));
            return true;
        }
        ti_write_sgpr(x, d, 0, moved(x, in, 0));
        return true;
    case OP_S_MOV_B64: {
        if (native_wave64(t) && d.kind == OPND_SPECIAL && d.reg == SRC_EXEC_LO) {
            ti_write_mask64(x, d, ti_mask_operand64(x, in, 0));
            return true;
        }
        IrVal lo = moved(x, in, 0), hi = moved(x, in, 1);
        ti_write_sgpr(x, d, 0, lo);
        ti_write_sgpr(x, d, 1, hi);
        return true;
    }
    case OP_S_CMOV_B32:
        if (native_wave64(t)) {
            if (d.kind == OPND_SPECIAL && is_exec_dword(d.reg)) {
                IrVal v = ti_mask_half(x, in, 0, 0, d.reg == SRC_EXEC_HI ? 1u : 0u);
                IrVal cur = ti_sgpr(x, SRC_EXEC_LO);
                IrVal merged = d.reg == SRC_EXEC_LO ? ti_lane_half(x, v, cur) : ti_lane_half(x, cur, v);
                write_if_scc(x, SRC_EXEC_LO, merged);
                write_if_scc(x, SRC_EXEC_HI, merged);
                return true;
            }
            if (ti_sgpr_is_mask(x, d.reg)) {
                translator_fail(t, "%s at 0x%x moves data over a lane mask", rdna_op_name(in.op), in.offset);
                return false;
            }
            IrVal v = source_is_mask(x, in, 0, 0) ? ti_sgpr_data(x, in.src[0].reg) : ti_raw_operand(x, in, 0, 0);
            write_if_scc(x, d.reg, v);
            return true;
        }
        write_if_scc(x, d.reg, moved_if(x, in, 0));
        return true;
    case OP_S_CMOV_B64: {
        if (native_wave64(t) && d.kind == OPND_SPECIAL && d.reg == SRC_EXEC_LO) {
            IrVal m = ti_mask_operand64(x, in, 0);
            write_if_scc(x, SRC_EXEC_LO, m);
            write_if_scc(x, SRC_EXEC_HI, m);
            return true;
        }
        IrVal lo = moved_if(x, in, 0), hi = moved_if(x, in, 1);
        write_if_scc(x, d.reg, lo);
        write_if_scc(x, d.reg + 1, hi);
        return true;
    }
    case OP_S_MOVK_I32:
        ti_write_sgpr(x, d, 0, x.k((u32)in.simm16));
        return true;
    case OP_S_CMOVK_I32: {
        IrVal k = x.k((u32)in.simm16);
        bool exec = d.kind == OPND_SPECIAL && is_exec_dword(d.reg);
        // Into a mask, the register would hold data on one outcome and the mask form on the other.
        if (t.exact && !exec && ti_sgpr_is_mask(x, d.reg)) {
            translator_fail(t, "%s at 0x%x moves data over a lane mask", rdna_op_name(in.op), in.offset);
            return false;
        }
        if (native_wave64(t) && exec) {
            IrVal lm = ti_lane_mask(x, k);
            IrVal cur = ti_sgpr(x, SRC_EXEC_LO);
            IrVal merged = d.reg == SRC_EXEC_LO ? ti_lane_half(x, lm, cur) : ti_lane_half(x, cur, lm);
            write_if_scc(x, SRC_EXEC_LO, merged);
            write_if_scc(x, SRC_EXEC_HI, merged);
            return true;
        }
        if (t.exec_bits && exec)
            k = ti_lane_mask(x, k);
        write_if_scc(x, d.reg, k);
        return true;
    }
    case OP_S_NOT_B32:
    case OP_S_NOT_B64: {
        if (native_wave64(t)) {
            if (d.count == 2 && bitwise_on_masks(x, in)) {
                IrVal v = x.bnot(ti_mask_operand64(x, in, 0));
                ti_write_mask64(x, d, v);
                set_mask_scc(x, v, IR_NONE);
                return true;
            }
            if (d.count == 1) {
                IrVal v = x.bnot(src(x, in, 0));
                bool old_eb = t.exec_bits;
                t.exec_bits = writes_exec_dword(d);
                ti_write_sgpr(x, d, 0, v);
                t.exec_bits = old_eb;
                ti_set_scc(x, x.nonzero(v));
                return true;
            }
        }
        IrVal v[2] = {IR_NONE, IR_NONE};
        if (t.exact && bitwise_on_masks(x, in)) {
            for (u32 i = 0; i < d.count && i < 2; i++)
                v[i] = x.bnot(ti_mask_operand(x, in, 0, i));
            for (u32 i = 0; i < d.count && i < 2; i++)
                ti_write_sgpr(x, d, i, v[i]);
            set_mask_scc(x, ti_sgpr(x, d.reg), d.count == 2 ? ti_sgpr(x, d.reg + 1) : IR_NONE);
            return true;
        }
        bool mask = result_is_mask(x, in);
        for (u32 i = 0; i < d.count && i < 2; i++)
            v[i] = x.bnot(src(x, in, 0, i));
        for (u32 i = 0; i < d.count && i < 2; i++)
            ti_write_sgpr(x, d, i, v[i]);
        if (mask)
            set_mask_scc(x, ti_sgpr(x, d.reg), IR_NONE);
        else
            ti_set_scc(x, x.ne(ti_sgpr(x, d.reg), x.k(0)));
        return true;
    }
    case OP_S_WQM_B32:
    case OP_S_WQM_B64: {
        // Reduce each row and then combine the two rows. Both shuffles execute in the
        // original quad, with the same four input lanes as X | Y | diagonal | self.
        auto quad_any = [&](IrVal mask) {
            // Every launched host quad has at least one non-helper lane at entry (D3D rule), so
            // quad_any(entry_live_exec) is true in every executing lane — but ONLY when helper lanes
            // participate in wave ops (SM 6.7 helper_lane_waves). On SM 6.6, folding entry_live_exec
            // to ~0 drops the QuadOp WQM trigger and makes inactive helper lanes look active to
            // DPP/WaveReadLaneAt source-active checks.
            if (x.entry_live_exec != IR_NONE && mask == x.entry_live_exec && t.target->helper_lane_waves)
                return x.mask_of(x.kbool(true));
            IrVal q = x.bool32(x.nonzero(mask));
            IrVal row = x.bor(q, x.dx(DXOP_QuadOp, IR_I32, q, x.k(0)));
            // A diagonal value may travel through another lane only when the
            // intermediate lane participates. Otherwise read the source directly.
            bool whole = ir_current_block(x.m) == x.whole_entry &&
                         (t.info->stage == SHADER_COMPUTE ||
                          (t.info->stage == SHADER_PIXEL && t.target->helper_lane_waves));
            IrVal other = x.dx(DXOP_QuadOp, IR_I32, whole ? row : q, x.k(1));
            if (!whole)
                other = x.bor(other, x.dx(DXOP_QuadOp, IR_I32, q, x.k(2)));
            return x.mask_of(x.nonzero(x.bor(row, other)));
        };
        if (native_wave64(t)) {
            if (in.op == OP_S_WQM_B32) {
                translator_fail(t, "s_wqm_b32 in a wave64 program at 0x%x", in.offset);
                return false;
            }
            IrVal res = quad_any(ti_mask_operand64(x, in, 0));
            ti_write_mask64(x, d, res);
            set_mask_scc(x, res, IR_NONE);
            return true;
        }
        // quad_any: a lane is on if any lane of its quad is (QuadReadAcross* of every quad member).
        IrVal first_mask = IR_NONE, first_result = IR_NONE;
        for (u32 i = 0; i < d.count && i < 2; i++) {
            IrVal mask = ti_mask_operand(x, in, 0, i);
            IrVal result;
            if (i == 1 && mask == first_mask) {
                // Both halves of this one guest instruction see the same value in
                // the same active quad. Do not fold different operand halves or
                // reuse a cross-lane result across separate guest instructions.
                result = first_result;
            } else
                result = quad_any(mask);
            if (!i) {
                first_mask = mask;
                first_result = result;
            }
            ti_write_sgpr(x, d, i, result);
        }
        set_mask_scc(x, ti_sgpr(x, d.reg), d.count == 2 ? ti_sgpr(x, d.reg + 1) : IR_NONE);
        return true;
    }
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
        bool masks = t.exact && bitwise_on_masks(x, in);
        bool any_mask_src = false;
        if (native_wave64(t) && in_xor_swap(t)) {
            for (u32 j = 0; j < in.num_src; j++) {
                u32 cnt = in.src[j].count ? in.src[j].count : 1u;
                for (u32 p = 0; p < cnt; p++)
                    any_mask_src = any_mask_src || source_is_mask(x, in, j, p);
            }
        }
        // A swap's XORs work on the registers as they are held (see the HLSL emitter's).
        bool held = (masks || any_mask_src) && in_xor_swap(t);
        if (native_wave64(t) && !held) {
            if (masks && d.count == 2) {
                IrVal v = logic(x, in.op, ti_mask_operand64(x, in, 0), ti_mask_operand64(x, in, 1));
                ti_write_mask64(x, d, v);
                set_mask_scc(x, v, IR_NONE);
                return true;
            }
            if (d.count == 1) {
                IrVal v = logic(x, in.op, src(x, in, 0), src(x, in, 1));
                bool old_eb = t.exec_bits;
                t.exec_bits = writes_exec_dword(d);
                ti_write_sgpr(x, d, 0, v);
                t.exec_bits = old_eb;
                ti_set_scc(x, x.nonzero(v));
                return true;
            }
        }
        IrVal v[2] = {IR_NONE, IR_NONE};
        for (u32 i = 0; i < d.count && i < 2; i++)
            v[i] = held    ? logic(x, in.op, ti_raw_operand(x, in, 0, i), ti_raw_operand(x, in, 1, i))
                   : masks ? logic(x, in.op, ti_mask_operand(x, in, 0, i), ti_mask_operand(x, in, 1, i))
                           : logic(x, in.op, src(x, in, 0, i), src(x, in, 1, i));
        for (u32 i = 0; i < d.count && i < 2; i++)
            ti_write_sgpr(x, d, i, v[i]);
        if (held) {
            // Each dword of the result in its own form, the destination's tag.
            if (ti_scc_needed(x)) {
                IrVal any = IR_NONE;
                for (u32 i = 0; i < d.count && i < 2; i++) {
                    IrVal part = x.ne(v[i], x.k(0));
                    if (ti_sgpr_is_mask(x, d.reg + i)) {
                        if (native_wave64(t) && d.count == 1)
                            part = x.nonzero(ti_mask_bits(x, v[i], mask_tag_part(t, t.tags.sgpr[(d.reg + i) & 127])));
                        else
                            part = ti_wave_any(x, part);
                    }
                    any = any ? x.lor(any, part) : part;
                }
                ti_set_scc(x, any);
            }
        } else if (masks)
            set_mask_scc(x, v[0], d.count == 2 ? v[1] : IR_NONE);
        else if (result_is_mask(x, in))
            set_mask_scc(x, v[0], IR_NONE); // wave_any(r0_)
        else
            ti_set_scc(x, x.nonzero(d.count == 2 ? x.bor(v[0], v[1]) : v[0]));
        return true;
    }
    case OP_S_CSELECT_B32:
    case OP_S_CSELECT_B64: {
        bool masks = t.exact && bitwise_on_masks(x, in);
        IrVal scc = ti_scc(x);
        if (native_wave64(t)) {
            if (masks && d.count == 2) {
                IrVal v = x.sel(scc, ti_mask_operand64(x, in, 0), ti_mask_operand64(x, in, 1));
                ti_write_mask64(x, d, v);
                return true;
            }
            if (d.count == 1) {
                IrVal v = x.sel(scc, src(x, in, 0), src(x, in, 1));
                bool old_eb = t.exec_bits;
                t.exec_bits = writes_exec_dword(d);
                ti_write_sgpr(x, d, 0, v);
                t.exec_bits = old_eb;
                return true;
            }
        }
        IrVal v[2] = {IR_NONE, IR_NONE};
        for (u32 i = 0; i < d.count && i < 2; i++)
            v[i] = x.sel(scc, masks ? ti_mask_operand(x, in, 0, i) : src(x, in, 0, i),
                         masks ? ti_mask_operand(x, in, 1, i) : src(x, in, 1, i));
        for (u32 i = 0; i < d.count && i < 2; i++)
            ti_write_sgpr(x, d, i, v[i]);
        return true;
    }
    case OP_S_ADD_U32: {
        IrVal a = src(x, in, 0), b = src(x, in, 1);
        r = x.add(a, b);
        ti_set_scc(x, x.icmp(IR_ICMP_ULT, r, a));
        break;
    }
    case OP_S_SUB_U32: {
        IrVal a = src(x, in, 0), b = src(x, in, 1);
        r = x.sub(a, b);
        ti_set_scc(x, x.icmp(IR_ICMP_UGT, b, a));
        break;
    }
    case OP_S_ADDC_U32: {
        IrVal a = src(x, in, 0), b = src(x, in, 1), c = x.bool32(ti_scc(x));
        r = x.add(x.add(a, b), c);
        ti_set_scc(x, x.lor(x.icmp(IR_ICMP_ULT, r, a), x.land(x.nonzero(c), x.eq(r, a))));
        break;
    }
    case OP_S_SUBB_U32: {
        IrVal a = src(x, in, 0), b = src(x, in, 1), c = x.bool32(ti_scc(x));
        r = x.sub(x.sub(a, b), c);
        ti_set_scc(x, x.icmp(IR_ICMP_UGT, x.add(x.zext(b, IR_I64), x.zext(c, IR_I64)), x.zext(a, IR_I64)));
        break;
    }
    case OP_S_ADD_I32:
    case OP_S_ADDK_I32: {
        IrVal a = in.op == OP_S_ADDK_I32 ? ti_sgpr_data(x, d.reg) : src(x, in, 0);
        IrVal b = in.op == OP_S_ADDK_I32 ? x.k((u32)in.simm16) : src(x, in, 1);
        r = x.add(a, b);
        // Signed overflow: the operands agree in sign and the result doesn't.
        ti_set_scc(x, x.nonzero(x.lshri(x.band(x.bnot(x.bxor(a, b)), x.bxor(a, r)), 31u)));
        break;
    }
    case OP_S_SUB_I32: {
        IrVal a = src(x, in, 0), b = src(x, in, 1);
        r = x.sub(a, b);
        ti_set_scc(x, x.nonzero(x.lshri(x.band(x.bxor(a, b), x.bxor(a, r)), 31u)));
        break;
    }
    case OP_S_MULK_I32:
        r = x.mul(ti_sgpr_data(x, d.reg), x.k((u32)in.simm16));
        break;
    case OP_S_MIN_I32:
    case OP_S_MAX_I32:
    case OP_S_MIN_U32:
    case OP_S_MAX_U32: {
        bool is_signed = in.op == OP_S_MIN_I32 || in.op == OP_S_MAX_I32;
        bool is_min = in.op == OP_S_MIN_I32 || in.op == OP_S_MIN_U32;
        IrVal a = src(x, in, 0), b = src(x, in, 1);
        IrPred p = is_signed ? (is_min ? IR_ICMP_SLT : IR_ICMP_SGT) : (is_min ? IR_ICMP_ULT : IR_ICMP_UGT);
        IrVal c = x.icmp(p, a, b);
        ti_set_scc(x, c);
        r = x.sel(c, a, b);
        break;
    }
    case OP_S_ABSDIFF_I32:
        r = iabs(x, x.sub(src(x, in, 0), src(x, in, 1)));
        ti_set_scc(x, x.nonzero(r));
        break;
    case OP_S_LSHL_B32:
        r = x.shl(src(x, in, 0), src(x, in, 1));
        ti_set_scc(x, x.nonzero(r));
        break;
    case OP_S_LSHR_B32:
        r = x.lshr(src(x, in, 0), src(x, in, 1));
        ti_set_scc(x, x.nonzero(r));
        break;
    case OP_S_ASHR_I32:
        r = x.ashr(src(x, in, 0), src(x, in, 1));
        ti_set_scc(x, x.nonzero(r));
        break;
    case OP_S_LSHL1_ADD_U32:
    case OP_S_LSHL2_ADD_U32:
    case OP_S_LSHL3_ADD_U32:
    case OP_S_LSHL4_ADD_U32: {
        u32 shift = (u32)(in.op - OP_S_LSHL1_ADD_U32) + 1;
        IrVal w = x.add(x.shl(x.zext(src(x, in, 0), IR_I64), x.k64(shift)), x.zext(src(x, in, 1), IR_I64));
        r = x.trunc(w);
        ti_set_scc(x, x.nonzero(x.hi32(w)));
        break;
    }
    case OP_S_BFE_U32: {
        r = s_bfe(x, src(x, in, 0), src(x, in, 1), false);
        ti_set_scc(x, x.nonzero(r));
        break;
    }
    case OP_S_BFE_I32: {
        r = s_bfe(x, src(x, in, 0), src(x, in, 1), true);
        ti_set_scc(x, x.nonzero(r));
        break;
    }
    case OP_S_BFM_B32:
        r = x.shl(x.sub(x.shl(x.k(1), src(x, in, 0)), x.k(1)), src(x, in, 1));
        break;
    case OP_S_MUL_I32:
        r = x.mul(src(x, in, 0), src(x, in, 1));
        break;
    case OP_S_MUL_HI_U32:
        r = x.hi32(x.mul(x.zext(src(x, in, 0), IR_I64), x.zext(src(x, in, 1), IR_I64)));
        break;
    case OP_S_MUL_HI_I32:
        r = x.hi32(x.mul(x.sext(src(x, in, 0), IR_I64), x.sext(src(x, in, 1), IR_I64)));
        break;
    case OP_S_PACK_LL_B32_B16:
        r = x.bor(x.band(src(x, in, 0), x.k(0xFFFFu)), x.shli(src(x, in, 1), 16u));
        break;
    case OP_S_PACK_LH_B32_B16:
        r = x.bor(x.band(src(x, in, 0), x.k(0xFFFFu)), x.band(src(x, in, 1), x.k(0xFFFF0000u)));
        break;
    case OP_S_PACK_HH_B32_B16:
        r = x.bor(x.lshri(src(x, in, 0), 16u), x.band(src(x, in, 1), x.k(0xFFFF0000u)));
        break;
    case OP_S_BREV_B32:
        r = x.dx(DXOP_Bfrev, IR_I32, src(x, in, 0));
        break;
    case OP_S_SEXT_I32_I8:
        r = x.ashri(x.shli(src(x, in, 0), 24u), 24u);
        break;
    case OP_S_SEXT_I32_I16:
        r = x.ashri(x.shli(src(x, in, 0), 16u), 16u);
        break;
    case OP_S_ABS_I32:
        r = iabs(x, src(x, in, 0));
        ti_set_scc(x, x.nonzero(r));
        break;
    case OP_S_BITSET0_B32:
        r = x.band(ti_sgpr_data(x, d.reg), x.bnot(x.shl(x.k(1), src(x, in, 0))));
        break;
    case OP_S_BITSET1_B32:
        r = x.bor(ti_sgpr_data(x, d.reg), x.shl(x.k(1), src(x, in, 0)));
        break;
    // With exact lanes masks are read as their bits: counting and finding bits works on data. Without, a
    // mask is counted and searched across the desktop wave (wave_count, wave_first, wave_first_zero,
    // wave_last).
    case OP_S_BCNT0_I32_B32:
    case OP_S_BCNT0_I32_B64:
        if (result_is_mask(x, in)) // lanes the desktop wave lacks are clear bits of the console mask
            r = x.sub(x.k(t.wave32 ? 32u : 64u), wave_count(x, src(x, in, 0)));
        else if (in.op == OP_S_BCNT0_I32_B64)
            r = x.add(countbits(x, x.bnot(src(x, in, 0))), countbits(x, x.bnot(src(x, in, 0, 1))));
        else
            r = countbits(x, x.bnot(src(x, in, 0)));
        ti_set_scc(x, x.nonzero(r));
        break;
    case OP_S_BCNT1_I32_B32:
    case OP_S_BCNT1_I32_B64:
        if (result_is_mask(x, in))
            r = wave_count(x, src(x, in, 0));
        else if (in.op == OP_S_BCNT1_I32_B64)
            r = x.add(countbits(x, src(x, in, 0)), countbits(x, src(x, in, 0, 1)));
        else
            r = countbits(x, src(x, in, 0));
        ti_set_scc(x, x.nonzero(r));
        break;
    case OP_S_FF0_I32_B32:
        if (result_is_mask(x, in))
            r = wave_first_zero(x, src(x, in, 0), t.wave32 ? 32 : 64);
        else
            r = firstbitlow(x, x.bnot(src(x, in, 0)));
        break;
    case OP_S_FF0_I32_B64: {
        if (result_is_mask(x, in)) {
            r = wave_first_zero(x, src(x, in, 0), t.wave32 ? 32 : 64);
            break;
        }
        IrVal lo = x.bnot(src(x, in, 0)), hi = x.bnot(src(x, in, 0, 1));
        r = bit64(x, lo, hi, firstbitlow(x, lo), firstbitlow(x, hi));
        break;
    }
    case OP_S_FF1_I32_B32:
        r = result_is_mask(x, in) ? wave_first(x, src(x, in, 0)) : firstbitlow(x, src(x, in, 0));
        break;
    case OP_S_FF1_I32_B64: {
        if (result_is_mask(x, in)) {
            r = wave_first(x, src(x, in, 0));
            break;
        }
        IrVal lo = src(x, in, 0), hi = src(x, in, 0, 1);
        r = bit64(x, lo, hi, firstbitlow(x, lo), firstbitlow(x, hi));
        break;
    }
    case OP_S_FLBIT_I32_B32:
    case OP_S_FLBIT_I32_B64: {
        // Masks: the console counts from bit 31 or 63 of the mask (by the opcode, not the desktop wave).
        if (result_is_mask(x, in)) {
            IrVal last = wave_last(x, src(x, in, 0));
            u32 top = in.op == OP_S_FLBIT_I32_B64 ? 63u : 31u;
            r = x.sel(x.eq(last, x.k(0xFFFFFFFFu)), x.k(0xFFFFFFFFu), x.sub(x.k(top), last));
            break;
        }
        if (in.op == OP_S_FLBIT_I32_B32) {
            r = ffbh_u32(x, src(x, in, 0));
            break;
        }
        IrVal lo = src(x, in, 0), hi = src(x, in, 0, 1);
        r = bit64(x, hi, lo, ffbh_u32(x, hi), ffbh_u32(x, lo));
        break;
    }
    case OP_S_FLBIT_I32:
        r = ffbh_i32(x, src(x, in, 0));
        break;
    case OP_S_FLBIT_I32_I64: {
        IrVal lo = src(x, in, 0), hi = src(x, in, 0, 1);
        IrVal neg = x.icmp(IR_ICMP_SLT, hi, x.k(0));
        IrVal s = x.sel(neg, x.bnot(hi), hi), l = x.sel(neg, x.bnot(lo), lo);
        r = bit64(x, s, l, ffbh_u32(x, s), ffbh_u32(x, l));
        break;
    }
    case OP_S_LSHL_B64:
    case OP_S_LSHR_B64:
    case OP_S_ASHR_I64: {
        IrVal v = src64(x, in, 0);
        IrVal s = src(x, in, 1);
        write64_scc(x, d,
                    in.op == OP_S_LSHL_B64   ? x.shl(v, s)
                    : in.op == OP_S_LSHR_B64 ? x.lshr(v, s)
                                             : x.ashr(v, s));
        return true;
    }
    case OP_S_BFE_U64: {
        IrVal c = src(x, in, 1);
        IrVal width = x.band(x.lshri(c, 16u), x.k(127));
        IrVal field = x.sel(x.icmp(IR_ICMP_UGE, width, x.k(64)), x.k64(~0ull),
                            x.sub(x.shli(x.k64(1), width), x.k64(1)));
        write64_scc(x, d, x.band(x.lshr(src64(x, in, 0), c), field));
        return true;
    }
    case OP_S_BFE_I64: {
        IrVal control = src(x, in, 1);
        IrVal width = x.band(x.lshri(control, 16u), x.k(127));
        IrVal shift = x.sub(x.k(64), x.umin(width, x.k(64)));
        IrVal shifted = x.ashr(src64(x, in, 0), control);
        IrVal field = x.ashr(x.shl(shifted, shift), shift);
        write64_scc(x, d, x.sel(x.nonzero(width), field, x.k64(0)));
        return true;
    }
    case OP_S_BFM_B64:
        // Constant masks written to EXEC (lanes 0-31 and the like) fold, mask form and all.
        write64(x, d, x.shl(x.sub(x.shl(x.k64(1), src(x, in, 0)), x.k64(1)), src(x, in, 1)));
        return true;
    case OP_S_BITREPLICATE_B64_B32: {
        IrVal v = src(x, in, 0);
        IrVal lo = replicate16(x, v), hi = replicate16(x, x.lshri(v, 16u));
        ti_write_sgpr(x, d, 0, lo);
        ti_write_sgpr(x, d, 1, hi);
        return true;
    }
    case OP_S_BREV_B64: {
        // The 64 bits reversed: each dword reversed, and the two exchanged (a lane mask fails, as in the
        // HLSL emitter).
        if (result_is_mask(x, in)) {
            translator_fail(t, "%s of a lane mask at 0x%x", rdna_op_name(in.op), in.offset);
            return false;
        }
        IrVal lo = x.dx(DXOP_Bfrev, IR_I32, src(x, in, 0, 1));
        IrVal hi = x.dx(DXOP_Bfrev, IR_I32, src(x, in, 0));
        ti_write_sgpr(x, d, 0, lo);
        ti_write_sgpr(x, d, 1, hi);
        return true;
    }
    case OP_S_GETPC_B64:
        ti_write_sgpr(x, d, 0, x.k(in.offset + 4));
        ti_write_sgpr(x, d, 1, x.k(0));
        return true;
    case OP_S_SWAPPC_B64:
        return ti_emit_fetch_subroutine(x, in); // vertex shaders' fetch subroutine (fails elsewhere)
    case OP_S_SETPC_B64: {
        // A long branch: the block ends here, jumping to the target decode_program resolved. The register's
        // constant, folded from the s_getpc_b64 and the add, must say the same.
        u32 target = 0;
        if (!sgpr_constant(t.tags, in.src[0].reg, &target) || target != in.branch_target) {
            translator_fail(t, "long branch at 0x%x whose registers don't hold its target 0x%x", in.offset,
                            in.branch_target);
            return false;
        }
        return true;
    }
    case OP_S_GETREG_B32:
        ti_write_sgpr(x, d, 0, x.k(0)); // hardware registers: nothing a translated program depends on
        return true;
    case OP_S_SETREG_B32:
    case OP_S_SETREG_IMM32_B32: {
        // hwreg(id, offset, size): track the floating-point fields of MODE.
        u32 h = (u32)in.simm16 & 0xFFFFu;
        IrVal value = in.op == OP_S_SETREG_IMM32_B32 ? x.k(in.src[0].value) : ti_sgpr_data(x, in.dst[0].reg);
        ti_set_mode(x, h & 0x3Fu, (h >> 6) & 0x1Fu, ((h >> 11) & 0x1Fu) + 1, value);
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
        static const IrPred k_signed[6] = {IR_ICMP_EQ,  IR_ICMP_NE,  IR_ICMP_SGT,
                                           IR_ICMP_SGE, IR_ICMP_SLT, IR_ICMP_SLE};
        static const IrPred k_unsigned[6] = {IR_ICMP_EQ,  IR_ICMP_NE,  IR_ICMP_UGT,
                                             IR_ICMP_UGE, IR_ICMP_ULT, IR_ICMP_ULE};
        u32 k = (u32)(in.op - OP_S_CMP_EQ_I32);
        ti_set_scc(x, x.icmp(k < 6 ? k_signed[k] : k_unsigned[k % 6], src(x, in, 0), src(x, in, 1)));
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
        static const IrPred k_signed[6] = {IR_ICMP_EQ,  IR_ICMP_NE,  IR_ICMP_SGT,
                                           IR_ICMP_SGE, IR_ICMP_SLT, IR_ICMP_SLE};
        static const IrPred k_unsigned[6] = {IR_ICMP_EQ,  IR_ICMP_NE,  IR_ICMP_UGT,
                                             IR_ICMP_UGE, IR_ICMP_ULT, IR_ICMP_ULE};
        u32 k = (u32)(in.op - OP_S_CMPK_EQ_I32);
        bool is_signed = k < 6;
        u32 imm = is_signed ? (u32)in.simm16 : (u32)(u16)in.simm16;
        ti_set_scc(x, x.icmp(is_signed ? k_signed[k] : k_unsigned[k % 6], ti_sgpr_data(x, d.reg), x.k(imm)));
        return true;
    }
    case OP_S_BITCMP0_B32:
    case OP_S_BITCMP1_B32: {
        IrVal bit = x.band(x.lshr(src(x, in, 0), src(x, in, 1)), x.k(1));
        ti_set_scc(x, in.op == OP_S_BITCMP0_B32 ? x.eq(bit, x.k(0)) : x.nonzero(bit));
        return true;
    }
    case OP_S_BITCMP0_B64:
    case OP_S_BITCMP1_B64: {
        const RdnaOperand& source = in.src[0];
        if (!t.exact && (source.kind == OPND_SGPR || source.kind == OPND_SPECIAL) &&
            (ti_sgpr_is_mask(x, source.reg) || ti_sgpr_is_mask(x, source.reg + 1))) {
            translator_fail(t, "%s on a mask without exact lanes at 0x%x", rdna_op_name(in.op), in.offset);
            return false;
        }
        // Bit 5 selects the dword; the i32 shift masks the index to bits 4:0.
        IrVal index = src(x, in, 1);
        IrVal hi = x.nonzero(x.band(index, x.k(32)));
        IrVal word = x.sel(hi, src(x, in, 0, 1), src(x, in, 0));
        IrVal bit = x.band(x.lshr(word, index), x.k(1));
        ti_set_scc(x, in.op == OP_S_BITCMP0_B64 ? x.eq(bit, x.k(0)) : x.nonzero(bit));
        return true;
    }
    case OP_S_CMP_EQ_U64:
    case OP_S_CMP_LG_U64: {
        // Without exact lanes, a mask compared with 0: whether any lane of the wave is set.
        bool mask =
            !t.exact && in.src[0].kind == OPND_SGPR && tag_kind(t.tags.sgpr[in.src[0].reg & 127]) == TAG_MASK;
        if (mask && in.src[1].kind == OPND_INLINE && in.src[1].reg == SRC_ZERO) {
            if (ti_scc_needed(x)) {
                IrVal any = ti_wave_any(x, x.nonzero(src(x, in, 0)));
                ti_set_scc(x, in.op == OP_S_CMP_EQ_U64 ? x.lnot(any) : any);
            }
            return true;
        }
        ti_set_scc(
            x, x.icmp(in.op == OP_S_CMP_EQ_U64 ? IR_ICMP_EQ : IR_ICMP_NE, src64(x, in, 0), src64(x, in, 1)));
        return true;
    }
    default:
        if ((in.op >= OP_S_AND_SAVEEXEC_B64 && in.op <= OP_S_XNOR_SAVEEXEC_B64) ||
            (in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32) ||
            (in.op >= OP_S_ANDN1_SAVEEXEC_B64 && in.op <= OP_S_ANDN2_WREXEC_B64))
            return emit_saveexec(x, in);
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
    ti_write_sgpr(x, d, 0, r);
    return true;
}

// --- vector operands and results ---------------------------------------------------------------------

static IrVal f(IrTranslator& x, const RdnaInst& in, u32 i) {
    return ti_src_f32(x, in, i);
}

static IrVal u(IrTranslator& x, const RdnaInst& in, u32 i) {
    return ti_src_u32(x, in, i, TYPE_32);
}

// A half float source: the low or (op_sel) high half, with modifiers, as an f32.
static IrVal h(IrTranslator& x, const RdnaInst& in, u32 i) {
    IrVal bits = ti_src_u32(x, in, i, TYPE_16);
    IrVal v = x.f16tof32((in.op_sel >> i) & 1 ? x.lshri(bits, 16u) : bits);
    if (in.src[i].abs)
        v = x.fabs(v);
    if (in.src[i].neg)
        v = x.fneg(v);
    return v;
}

static IrVal h_bits(IrTranslator& x, const RdnaInst& in, u32 i) {
    IrVal bits = ti_src_u32(x, in, i, TYPE_16);
    IrVal v = x.band((in.op_sel >> i) & 1 ? x.lshri(bits, 16u) : bits, x.k(0xFFFFu));
    if (in.src[i].abs)
        v = x.band(v, x.k(0x7FFFu));
    if (in.src[i].neg)
        v = x.bxor(v, x.k(0x8000u));
    return v;
}

static IrVal u16_src(IrTranslator& x, const RdnaInst& in, u32 i, bool is_signed) {
    IrVal bits = ti_src_u32(x, in, i, TYPE_16);
    IrVal lo = (in.op_sel >> i) & 1 ? x.lshri(bits, 16u) : bits;
    return is_signed ? x.ashri(x.shli(lo, 16u), 16u) : x.band(lo, x.k(0xFFFFu));
}

// A packed 16-bit source: inline float constants apply to both halves.
static IrVal pk_f16_pair(IrTranslator& x, const RdnaInst& in, u32 i) {
    IrVal bits = ti_src_u32(x, in, i, TYPE_16);
    if (in.src[i].kind == OPND_INLINE && in.src[i].reg >= SRC_HALF)
        return x.bor(bits, x.shli(bits, 16u));
    return bits;
}

static void vwrite(IrTranslator& x, const RdnaInst& in, IrVal value) {
    ti_write_vgpr(x, in, in.dst[0].reg, value);
}

static void vfloat(IrTranslator& x, const RdnaInst& in, IrVal value) {
    vwrite(x, in, ti_float_result(x, in, value));
}

IrVal ti_f16_bits(IrTranslator& x, IrVal f, bool rtz) {
    // Roundtrip cancellation: f32 -> f16 of a widened f16 returns the original bits (quietening NaN).
    if (IrVal h_src = ir_dxop_arg(x.m, f, DXOP_LegacyF16ToF32, 0)) {
        IrVal h = x.band(h_src, x.k(0xFFFFu));
        IrVal mag = x.band(h, x.k(0x7FFFu));
        return x.sel(x.icmp(IR_ICMP_UGT, mag, x.k(0x7C00u)), x.bor(h, x.k(0x0200u)), h);
    }
    if (rtz) {
        // dx.op.legacyF32ToF16 converts f32 -> f16 bits (low 16 bits of i32) with round-toward-zero,
        // matching the HLSL front end's f32tof16 (v_cvt_pkrtz_f16_f32).
        return x.f32tof16(f);
    }
    // Round to nearest even (DXIL's fptrunc float -> half rounds toward zero on AMD drivers). Adding 2^13
    // times the value's power of two leaves a float's last bit where the half's is, so the addition rounds:
    // the sum's steps past that power are the half's significand. Exponents are held to the half's least
    // (subnormals have its step) and to the first past its greatest, where every result is infinity.
    // Combining `-(13<<23) - (113<<10) = 0xF97E3C00` eliminates one add/sub (exact for all 2^32 inputs).
    IrVal bits = x.as_u(f);
    IrVal sign = x.band(x.lshri(bits, 16u), x.k(0x8000u));
    IrVal a = x.band(bits, x.k(0x7FFFFFFFu));
    IrVal e = x.umin(x.umax(x.band(a, x.k(0x7F800000u)), x.k(113u << 23)), x.k(143u << 23));
    IrVal power = x.add(e, x.k(13u << 23));
    IrVal sum = x.as_u(x.fadd(x.as_f(a), x.as_f(power)));
    IrVal r = x.add(x.add(x.sub(sum, e), x.lshri(e, 13u)), x.k(0xF97E3C00u));
    r = x.umin(r, x.k(0x7C00u)); // infinity and overflow
    IrVal nan = x.bor(x.band(x.lshri(a, 13u), x.k(0x3FFu)), x.k(0x7E00u));
    r = x.sel(x.icmp(IR_ICMP_UGT, a, x.k(0x7F800000u)), nan, r);
    return x.bor(r, sign);
}

static IrVal read_float_mode(IrTranslator& x) {
    return x.float_mode_const ? x.k(x.float_mode_init) : ir_var_read(x.m, x.float_mode);
}

IrVal ti_f16_narrow(IrTranslator& x, IrVal f) {
    // Rounding toward +-infinity (modes 1 and 2) rounds to nearest even: titles don't use them.
    IrVal mode = read_float_mode(x);
    u64 c;
    if (ir_const_value(x.m, mode, &c))
        return ti_f16_bits(x, f, (c & 12) == 12);
    IrVal rtz = x.eq(x.band(mode, x.k(12)), x.k(12));
    return x.sel(rtz, ti_f16_bits(x, f, true), ti_f16_bits(x, f, false));
}

void ti_set_mode(IrTranslator& x, u32 id, u32 offset, u32 size, IrVal value) {
    if (id != 1 || offset >= 8)
        return;
    u32 mask = (0xFFu >> (8u - (size < 8 ? size : 8))) << offset & 0xFFu;
    IrVal written = x.band(x.shli(value, offset), x.k(mask));
    ir_var_write(x.m, x.float_mode, x.bor(x.band(ir_var_read(x.m, x.float_mode), x.k(0xFFu ^ mask)), written));
}

// Native SM 6.2 FP16 arithmetic: when the device supports native 16-bit ops and MODE has default
// FP16 round-to-nearest-even (bits 3:2 == 0), native half ops run directly in hardware RNE without
// widening to f32 and software-rounding back.
static bool native_f16_rne(IrTranslator& x) {
    if (!x.t.target->native_16bit)
        return false;
    u64 mode;
    return ir_const_value(x.m, read_float_mode(x), &mode) && (mode & 12) == 0;
}

static IrVal u32_lo_to_f16(IrTranslator& x, IrVal bits) {
    return ir_cast(x.m, IR_BITCAST, IR_F16, ir_cast(x.m, IR_TRUNC, IR_I16, bits));
}

static IrVal f16_to_u32_lo(IrTranslator& x, IrVal hv) {
    return ir_cast(x.m, IR_ZEXT, IR_I32, ir_cast(x.m, IR_BITCAST, IR_I16, hv));
}

static IrVal h16(IrTranslator& x, const RdnaInst& in, u32 i) {
    IrVal bits = ti_src_u32(x, in, i, TYPE_16);
    IrVal v = u32_lo_to_f16(x, (in.op_sel >> i) & 1 ? x.lshri(bits, 16u) : bits);
    if (in.src[i].abs)
        v = x.dx(DXOP_FAbs, IR_F16, v);
    if (in.src[i].neg)
        v = ir_binop(x.m, IR_FSUB, ir_const_f16(x.m, 0x8000u), v);
    return v;
}

static IrVal packed_half16(IrTranslator& x, const RdnaInst& in, u32 i, bool high) {
    IrVal bits = ti_src_u32(x, in, i, TYPE_16);
    bool sel = high ? (in.op_sel_hi >> i) & 1 : (in.op_sel >> i) & 1;
    IrVal v = u32_lo_to_f16(x, sel ? x.lshri(bits, 16u) : bits);
    bool neg = high ? (in.neg_hi >> i) & 1 : in.src[i].neg;
    return neg ? ir_binop(x.m, IR_FSUB, ir_const_f16(x.m, 0x8000u), v) : v;
}

static void vwrite_half(IrTranslator& x, const RdnaInst& in, IrVal bits) {
    IrVal dst = dst_value(x, in);
    if (in.op_sel & 8)
        vwrite(x, in, x.bor(x.band(dst, x.k(0xFFFFu)), x.shli(bits, 16u)));
    else
        vwrite(x, in, x.bor(x.band(dst, x.k(0xFFFF0000u)), bits));
}

static void vhalf16(IrTranslator& x, const RdnaInst& in, IrVal value) {
    IrVal v = in.clamp ? x.dx(DXOP_Saturate, IR_F16, value) : value;
    vwrite_half(x, in, f16_to_u32_lo(x, v));
}

static IrVal min_max16(IrTranslator& x, bool max, IrVal a, IrVal b) {
    IrVal r = x.dx(max ? DXOP_FMax : DXOP_FMin, IR_F16, a, b);
    if (a == b)
        return r;
    IrVal ia = ir_cast(x.m, IR_BITCAST, IR_I16, a);
    IrVal ib = ir_cast(x.m, IR_BITCAST, IR_I16, b);
    IrVal z16 = ir_const_i16(x.m, 0);
    IrVal zeros = x.eq(ir_binop(x.m, IR_AND, ir_binop(x.m, IR_OR, ia, ib), ir_const_i16(x.m, 0x7FFFu)), z16);
    IrVal pick = ir_binop(x.m, max ? IR_AND : IR_OR, ia, ib);
    return x.sel(zeros, ir_cast(x.m, IR_BITCAST, IR_F16, pick), r);
}

static IrVal med3_f16(IrTranslator& x, IrVal a, IrVal b, IrVal c) {
    IrVal lo = x.dx(DXOP_FMin, IR_F16, a, b);
    IrVal hi = x.dx(DXOP_FMax, IR_F16, a, b);
    IrVal median = x.dx(DXOP_FMax, IR_F16, lo, x.dx(DXOP_FMin, IR_F16, hi, c));
    IrVal nan = x.lor(x.lor(ir_fcmp(x.m, IR_FCMP_UNO, a, a), ir_fcmp(x.m, IR_FCMP_UNO, b, b)),
                      ir_fcmp(x.m, IR_FCMP_UNO, c, c));
    return x.sel(nan, x.dx(DXOP_FMin, IR_F16, lo, c), median);
}

// A 16-bit float result: low half, or the high half with op_sel bit 3; the other half is kept. The output
// modifier, then the clamp, before rounding to 16 bits as MODE says.
static void vhalf(IrTranslator& x, const RdnaInst& in, IrVal value) {
    static const f32 k_omod[4] = {1.0f, 2.0f, 4.0f, 0.5f};
    IrVal v = in.omod ? x.fmul(value, x.kf(k_omod[in.omod & 3])) : value;
    v = in.clamp ? x.saturate(v) : v;
    vwrite_half(x, in, ti_f16_narrow(x, v));
}

// A 16-bit integer result: low half, or the high half with op_sel bit 3; the other half is kept.
static void vhalf_u16(IrTranslator& x, const RdnaInst& in, IrVal value) {
    vwrite_half(x, in, x.band(value, x.k(0xFFFFu)));
}

// For |h| <= 1, the scaled significand fits in 27 bits. Round that exact product once (AMD ISA §6.4).
static IrVal norm_f16(IrTranslator& x, IrVal h, bool is_signed) {
    IrVal mode = read_float_mode(x);
    IrVal sign = x.nonzero(x.band(h, x.k(0x8000u)));
    IrVal mag = x.band(h, x.k(0x7FFFu));
    IrVal clamped = x.umin(mag, x.k(0x3C00u));
    IrVal e = x.lshri(clamped, 10u);
    // If M = |h|*2^N is provably integral, the exact conversion is M-|h|.
    // For 0<|h|<1 that is strictly between M-1 and M. Its only half-tie
    // is at |h|=0.5, where M=2^(N-1) is even. At |h|=1 the answer is
    // M-1 for all modes. Larger magnitudes already saturate via clamped.
    const u32 n = is_signed ? 15u : 16u;
    u64 integral = 0;
    if (ir_const_value(x.m, x.icmp(IR_ICMP_UGE, clamped, x.k((25u - n) << 10)), &integral) && integral) {
        IrVal significand = x.bor(x.band(clamped, x.k(0x3FFu)), x.k(0x400));
        IrVal m = x.shl(significand, x.sub(e, x.k(25u - n)));
        IrVal round = x.band(x.lshri(mode, 2u), x.k(3));
        IrVal ceil_mag = x.eq(round, x.add(x.k(1), x.bool32(sign)));
        IrVal minus_one = x.sel(x.eq(round, x.k(0)), x.icmp(IR_ICMP_UGT, mag, x.k(0x3800u)),
                                x.lor(x.lnot(ceil_mag), x.icmp(IR_ICMP_UGE, mag, x.k(0x3C00u))));
        IrVal result = x.sub(m, x.bool32(minus_one));
        result = x.sel(sign, is_signed ? x.sub(x.k(0), result) : x.k(0), result);
        return x.sel(x.icmp(IR_ICMP_UGT, mag, x.k(0x7C00u)), x.k(0), x.band(result, x.k(0xFFFFu)));
    }
    IrVal sub = x.eq(e, x.k(0));
    IrVal frac = x.band(clamped, x.k(0x3FFu));
    IrVal sig = x.sel(sub, x.sel(x.nonzero(x.band(mode, x.k(0x40))), frac, x.k(0)), x.bor(frac, x.k(0x400)));
    IrVal round = x.band(x.lshri(mode, 2u), x.k(3));
    u64 rounding = 0;
    IrVal result;
    if (ir_const_value(x.m, round, &rounding) && (rounding == 0 || (!is_signed && rounding == 1))) {
        // T = min(|h|,1)*2^24 exactly. Write M=T/d for d=2^(24-N).
        // Nonintegral M has form S/2^k (k>=1, S<=2047 after reduction).
        // Both whole and half points are on that grid. Any positive distance
        // to them is >=1/2^k, larger than |h|=M/2^N. Subtracting |h|
        // from nonintegral M never crosses a lower whole or half point.
        // Exact half boundaries round down; integral M rounds down iff
        // |h|>0.5 (at equality M is even). Directed ceil at |h|=1 saturates.
        IrVal t = x.shl(sig, x.sub(x.umax(e, x.k(1)), x.k(1)));
        const u32 b = 24u - n, d = (1u << b);
        result = rounding == 0 ? x.sub(x.lshri(x.add(t, x.k(d / 2 - 1)), b),
                                       x.bool32(x.icmp(IR_ICMP_UGT, mag, x.k(0x3800u))))
                               : x.umin(x.lshri(x.add(t, x.k(d - 1)), b), x.k((1u << n) - 1));
    } else {
        IrVal shift = x.sub(x.k(25), x.umax(e, x.k(1)));
        IrVal p = x.mul(sig, x.k(is_signed ? 32767 : 65535));
        IrVal q = x.lshr(p, shift), r = x.sub(p, x.shl(q, shift));
        IrVal half = x.shl(x.k(1), x.sub(shift, x.k(1)));
        IrVal nearest = x.icmp(IR_ICMP_UGT, x.add(r, x.band(q, x.k(1))), half);
        IrVal directed =
            x.land(x.nonzero(r), x.eq(round, is_signed ? x.add(x.k(1), x.bool32(sign)) : x.k(1)));
        result = x.add(q, x.bool32(x.sel(x.eq(round, x.k(0)), nearest, directed)));
    }
    result = x.sel(sign, is_signed ? x.sub(x.k(0), result) : x.k(0), result);
    return x.sel(x.icmp(IR_ICMP_UGT, mag, x.k(0x7C00u)), x.k(0), x.band(result, x.k(0xFFFFu)));
}

// AMD RDNA 2 ISA §6.2.1, §6.4 and VOP1 opcode 15. Use integer bits so the host's
// FP64 support and FP32 denormal mode cannot affect the conversion.
// A 64-bit float operand as a double, with its modifiers (a literal is the high dword, as for any 64-bit
// float operand).
static IrVal f64_source(IrTranslator& x, const RdnaInst& in, u32 j) {
    const RdnaOperand& src = in.src[j];
    IrVal lo = src.kind == OPND_LITERAL ? x.k(0) : ti_src_u32(x, in, j, TYPE_64, 0);
    IrVal hi = src.kind == OPND_LITERAL ? x.k(src.value) : ti_src_u32(x, in, j, TYPE_64, 1);
    if (src.abs)
        hi = x.band(hi, x.k(0x7FFFFFFFu));
    if (src.neg)
        hi = x.bxor(hi, x.k(0x80000000u));
    return ir_cast(x.m, IR_BITCAST, IR_F64, x.wide(lo, hi));
}

static void write_f64(IrTranslator& x, const RdnaInst& in, IrVal v) {
    IrVal bits = ir_cast(x.m, IR_BITCAST, IR_I64, v);
    ti_write_vgpr(x, in, in.dst[0].reg, x.trunc(bits));
    ti_write_vgpr(x, in, in.dst[0].reg + 1, x.hi32(bits));
}

static IrVal narrow_f64(IrTranslator& x, const RdnaInst& in) {
    const RdnaOperand& src = in.src[0];
    IrVal lo = src.kind == OPND_LITERAL ? x.k(0) : ti_src_u32(x, in, 0, TYPE_64, 0);
    IrVal hi = src.kind == OPND_LITERAL ? x.k(src.value) : ti_src_u32(x, in, 0, TYPE_64, 1);
    if (src.abs)
        hi = x.band(hi, x.k(0x7FFFFFFFu));
    if (src.neg)
        hi = x.bxor(hi, x.k(0x80000000u));
    IrVal mode = read_float_mode(x), rnd = x.band(mode, x.k(3));
    IrVal sign = x.band(hi, x.k(0x80000000u));
    IrVal e = x.band(x.lshri(hi, 20u), x.k(2047));
    IrVal frac = x.wide(lo, x.band(hi, x.k(0xFFFFFu)));
    IrVal sub = x.eq(e, x.k(0));
    IrVal sig = x.bor(frac, x.sel(sub, x.k64(0), x.k64(1ull << 52)));
    sig = x.sel(x.land(sub, x.eq(x.band(mode, x.k(64)), x.k(0))), x.k64(0), sig);
    // Drop 29 bits for a normal result and more for subnormals. At shift 54 all
    // nonzero significands are strictly below the halfway point but still inexact.
    IrVal extra = x.umin(x.sub(x.k(897), x.umin(e, x.k(897))), x.k(25));
    IrVal shift = x.add(x.k(29), extra);
    IrVal q = x.lshr(sig, shift), rem = x.sub(sig, x.shl(q, shift));
    IrVal half = x.shl(x.k64(1), x.sub(shift, x.k(1)));
    IrVal nearest = x.icmp(IR_ICMP_UGT, x.add(rem, x.band(q, x.k64(1))), half);
    IrVal outward = x.eq(rnd, x.add(x.k(1), x.lshri(sign, 31u)));
    IrVal up = x.sel(x.eq(rnd, x.k(0)), nearest, x.land(outward, x.nonzero(rem)));
    IrVal body = x.add(x.trunc(q), x.bool32(up));
    body = x.add(body, x.shli(x.sub(x.umax(e, x.k(897)), x.k(897)), 23u));
    IrVal overflow = x.sel(x.lor(x.eq(rnd, x.k(0)), outward), x.k(0x7F800000u), x.k(0x7F7FFFFFu));
    body = x.sel(x.icmp(IR_ICMP_UGE, e, x.k(1151)), overflow, body);
    IrVal special = x.sel(x.nonzero(frac), x.bor(x.k(0x7FC00000u), x.trunc(x.lshri(frac, 29u))), x.k(0x7F800000u));
    body = x.sel(x.eq(e, x.k(2047)), special, body);
    IrVal flush = x.land(x.icmp(IR_ICMP_ULT, body, x.k(0x800000u)), x.eq(x.band(mode, x.k(32)), x.k(0)));
    return x.bor(sign, x.sel(flush, x.k(0), body));
}

// This lane's bit of a mask operand (of the half's dword), as a condition.
static IrVal lane_bit(IrTranslator& x, const RdnaInst& in, u32 i) {
    if (!x.t.exact)
        return x.ne(ti_src_u32(x, in, i), x.k(0));
    if (native_wave64(x.t))
        return x.ne(ti_mask_operand64(x, in, i), x.k(0));
    return x.ne(ti_mask_operand(x, in, i, lane_mask_part(x.t)), x.k(0));
}

// A lane mask result of a per-lane instruction (compare, carry): with exact lanes the lanes being emitted
// write their own dword, else every dword of the mask.
static void write_lane_mask(IrTranslator& x, const RdnaOperand& dst, IrVal value) {
    if (native_wave64(x.t)) {
        ti_write_mask64(x, dst, value);
        return;
    }
    if (x.t.exact) {
        ti_write_sgpr(x, dst, lane_mask_part(x.t), value);
        return;
    }
    ti_write_sgpr(x, dst, 0, value);
    if (!x.t.wave32)
        ti_write_sgpr(x, dst, 1, value);
}

// The lanes a per-lane result counts in: EXEC, and DPP's lane enable.
static IrVal lanes_enabled(IrTranslator& x) {
    IrVal c = ti_exec_cond(x);
    return x.t.dpp_has_mask ? x.land(c, x.dpp_enable) : c;
}

// Whether a float is NaN, tested on its bits: drivers fold float NaN tests (x != x, unordered compares)
// as if NaNs never occur, which the console's hardware doesn't assume.
static IrVal is_nan(IrTranslator& x, IrVal v) {
    if (ir_type(x.m, v) == IR_F64)
        return x.icmp(IR_ICMP_UGT, x.band(ir_cast(x.m, IR_BITCAST, IR_I64, v), x.k64(0x7FFFFFFFFFFFFFFFull)),
                      x.k64(0x7FF0000000000000ull));
    return x.icmp(IR_ICMP_UGT, x.band(x.as_u(v), x.k(0x7FFFFFFFu)), x.k(0x7F800000u));
}

// A maximum takes the other operand of a NaN, so the lower bound covers NaN too where it is 0.
IrVal ti_f32_to_u32(IrTranslator& x, IrVal v) {
    IrVal c = x.fmax(v, x.kf(0.0f));
    return x.sel(x.fcmp(IR_FCMP_OGE, c, x.kf(4294967296.0f)), x.k(0xFFFFFFFFu),
                 ir_cast(x.m, IR_FPTOUI, IR_I32, c));
}

IrVal ti_f32_to_i32(IrTranslator& x, IrVal v) {
    IrVal c = x.fmax(v, x.kf(-2147483648.0f));
    IrVal r = x.sel(x.fcmp(IR_FCMP_OGE, c, x.kf(2147483648.0f)), x.k(0x7FFFFFFFu),
                    ir_cast(x.m, IR_FPTOSI, IR_I32, c));
    return x.sel(is_nan(x, v), x.k(0), r);
}

static IrVal sitofp(IrTranslator& x, IrVal v) {
    return ir_cast(x.m, IR_SITOFP, IR_F32, v);
}

static IrVal uitofp(IrTranslator& x, IrVal v) {
    return ir_cast(x.m, IR_UITOFP, IR_F32, v);
}

static constexpr u32 k_f32_fin = IR_F32_NEVER_NAN | IR_F32_NEVER_INF;

// mul_legacy: zero if either operand is, whatever the other (infinity, NaN).
static IrVal mul_legacy(IrTranslator& x, IrVal a, IrVal b) {
    if (a == b)
        return x.fmul(a, b);
    u64 ka = 0, kb = 0;
    bool ca = ir_const_value(x.m, a, &ka);
    bool cb = ir_const_value(x.m, b, &kb);
    if ((ca && (ka & 0x7FFFFFFFu) == 0) || (cb && (kb & 0x7FFFFFFFu) == 0))
        return x.kf(0.0f);
    // Two register selects controlled by the SAME SSA predicate are not independent.
    // Prove zero-wins per arm; never duplicate arbitrary products or relax strict FP.
    IrVal ac, bc, ay, by, an, bn;
    if (ir_f32_select_bits(x.m, a, &ac, &ay, &an) && ir_f32_select_bits(x.m, b, &bc, &by, &bn) && ac == bc) {
        auto z = [&](IrVal v) {
            u64 k;
            return ir_const_value(x.m, v, &k) && (u32(k) & 0x7fffffffu) == 0;
        };
        bool zy = z(ay) || z(by), zn = z(an) || z(bn);
        if (zy && zn)
            return x.kf(0.0f);
        if (zy != zn) {
            IrVal l = zy ? an : ay, r = zy ? bn : by;
            // Only fold a constant product if it is exactly representable and
            // normal under every denorm/round mode: one normal power of two,
            // and the sum of exponents leaves the other significand in range.
            // Avoid moving a host/software-rounded subnormal into the program.
            u64 kl, kr;
            bool cl = ir_const_value(x.m, l, &kl), cr = ir_const_value(x.m, r, &kr);
            IrVal prod = IR_NONE;
            if (cl && cr) {
                u32 u = (u32)kl, v = (u32)kr, eu = (u >> 23) & 255, ev = (v >> 23) & 255;
                u32 fu = u & 0x7fffff, fv = v & 0x7fffff;
                s32 e = (s32)eu + (s32)ev - 127;
                if (eu && eu < 255 && ev && ev < 255 && e > 0 && e < 255 && (!fu || !fv))
                    prod = ir_const_f32(x.m, ((u ^ v) & 0x80000000u) | ((u32)e << 23) | (fu | fv));
            } else if (l == r) {
                IrVal val = ir_type(x.m, l) == IR_F32 ? l : x.as_f(l);
                prod = x.fmul(val, val);
            }
            if (prod != IR_NONE) {
                IrVal zero = x.kf(0.0f);
                return zy ? x.sel(ac, zero, prod) : x.sel(ac, prod, zero);
            }
        }
    }
    u32 pa = ir_f32_props(x.m, a), pb = ir_f32_props(x.m, b);
    constexpr u32 k_fin_nn = k_f32_fin | IR_F32_NONNEG;
    constexpr u32 k_pos_norm = IR_F32_NORMAL_NZ | IR_F32_NONNEG;
    if (((pa & k_fin_nn) == k_fin_nn && (pb & k_fin_nn) == k_fin_nn) ||
        ((pa & k_pos_norm) == k_pos_norm && ir_f32_hides_neg_zero(x.m, b)) ||
        ((pb & k_pos_norm) == k_pos_norm && ir_f32_hides_neg_zero(x.m, a)) ||
        ((pa & IR_F32_NORMAL_NZ) && (pb & IR_F32_NORMAL_NZ)))
        return x.fmul(a, b);
    // Finite constant with |k| >= 1.0f cannot produce 0 * Inf/NaN and cannot underflow a non-zero operand
    // to -0.0; adding +0.0f turns -0.0 into +0.0 bit-exactly without fcmp/select.
    auto fin_ge_one = [](bool c, u64 k) {
        if (!c)
            return false;
        u32 mag = (u32)k & 0x7FFFFFFFu;
        return mag >= 0x3F800000u && mag < 0x7F800000u;
    };
    if (fin_ge_one(ca, ka) || fin_ge_one(cb, kb))
        return x.fadd(x.fmul(a, b), x.kf(0.0f));
    IrVal zero = x.kf(0.0f);
    IrVal is_z;
    if ((pa & IR_F32_NORMAL_NZ) || ((pb & k_fin_nn) == k_fin_nn && ir_f32_hides_neg_zero(x.m, a)))
        is_z = x.fcmp(IR_FCMP_OEQ, b, zero);
    else if ((pb & IR_F32_NORMAL_NZ) || ((pa & k_fin_nn) == k_fin_nn && ir_f32_hides_neg_zero(x.m, b)))
        is_z = x.fcmp(IR_FCMP_OEQ, a, zero);
    else // Exact ordered zero tests can be value-numbered once per operand, even for different products.
        is_z = x.bor(x.fcmp(IR_FCMP_OEQ, a, zero), x.fcmp(IR_FCMP_OEQ, b, zero));
    return x.sel(is_z, zero, x.fmul(a, b));
}

// mad_legacy: mul_legacy(a, b) + c. When mul_legacy(a, b) can only differ from fmul(a, b) in the sign of
// zero (both operands finite, or one normal finite non-zero) and c is never -0.0 or -subnormal,
// (+0.0) + c === (-0.0) + c in IEEE round-to-nearest-even, so plain fadd(fmul(a, b), c) is bit-exact.
static IrVal mad_legacy(IrTranslator& x, IrVal a, IrVal b, IrVal c) {
    u32 pa = ir_f32_props(x.m, a), pb = ir_f32_props(x.m, b);
    if (ir_f32_hides_neg_zero(x.m, c) &&
        (((pa & k_f32_fin) == k_f32_fin && (pb & k_f32_fin) == k_f32_fin) ||
         (pa & IR_F32_NORMAL_NZ) || (pb & IR_F32_NORMAL_NZ)))
        return x.fadd(x.fmul(a, b), c);
    return x.fadd(mul_legacy(x, a, b), c);
}

// med3 of floats: the median, or with a NaN among them the minimum of the three (the host's minimum, like
// the console's, skips NaNs).
// min/max of floats: as DXIL's FMin/FMax (a NaN gives the other operand), but -0 orders below +0, as on the
// console, where the host may give either zero.
static IrVal min_max(IrTranslator& x, bool max, IrVal a, IrVal b) {
    IrVal r = max ? x.fmax(a, b) : x.fmin(a, b);
    u32 pa = ir_f32_props(x.m, a), pb = ir_f32_props(x.m, b);
    if (a == b || ((pa | pb) & IR_F32_NEVER_ZERO) || ((pa & pb) & IR_F32_NEVER_NEG_ZERO))
        return r;
    // If one operand is a literal zero, only the opposite signed zero can
    // require a correction. For every other input preserve the original DXIL
    // FMin/FMax result, including NaNs and denormals under the active FP mode.
    for (u32 side = 0; side != 2; ++side) {
        IrVal k = side ? b : a, v = side ? a : b;
        u64 bits;
        if (ir_const_value(x.m, k, &bits) && (u32(bits) & 0x7fffffffu) == 0) {
            IrVal opposite = x.eq(x.as_u(v), x.k(u32(bits) ^ 0x80000000u));
            return x.sel(opposite, ir_const_f32(x.m, max ? 0u : 0x80000000u), r);
        }
    }
    IrVal ia = x.as_u(a), ib = x.as_u(b);
    IrVal zeros = x.eq(x.band(x.bor(ia, ib), x.k(0x7FFFFFFFu)), x.k(0));
    // Of two zeros: +0 unless both are -0 (max), -0 unless neither is (min).
    return x.sel(zeros, x.as_f(max ? x.band(ia, ib) : x.bor(ia, ib)), r);
}

static f32 f32_from_bits(u32 bits) {
    f32 f;
    memcpy(&f, &bits, 4);
    return f;
}

static bool non_nan_f32_const(const IrModule* m, IrVal v, f32* out_f, u32* out_bits) {
    u64 bits = 0;
    if (ir_type(m, v) != IR_F32 || !ir_const_value(m, v, &bits))
        return false;
    u32 b32 = (u32)bits;
    if (((b32 >> 23) & 0xFFu) == 0xFFu && (b32 & 0x7FFFFFu) != 0)
        return false;
    *out_f = f32_from_bits(b32);
    *out_bits = b32;
    return true;
}

static IrVal med3_f32(IrTranslator& x, IrVal a, IrVal b, IrVal c) {
    IrVal vals[3] = {a, b, c};
    f32 kf[3] = {};
    u32 kb[3] = {};
    bool kc[3] = {non_nan_f32_const(x.m, a, &kf[0], &kb[0]), non_nan_f32_const(x.m, b, &kf[1], &kb[1]),
                  non_nan_f32_const(x.m, c, &kf[2], &kb[2])};
    // Any two non-NaN constants (not opposite-signed zeros) collapse med3(v, lo, hi) to fmin(hi, fmax(v,
    // lo)), which is bit-exact for all v including NaN (fmax(NaN, lo) = lo, fmin(hi, lo) = lo = min(lo, hi)).
    static const u32 k_pairs[3][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}};
    for (u32 p = 0; p < 3; p++) {
        u32 i = k_pairs[p][0], j = k_pairs[p][1], k = k_pairs[p][2];
        if (!kc[i] || !kc[j])
            continue;
        bool opp_zero = ((kb[i] ^ kb[j]) == 0x80000000u) && (((kb[i] | kb[j]) & 0x7FFFFFFFu) == 0);
        if (opp_zero)
            continue;
        IrVal lo_k = kf[i] <= kf[j] ? vals[i] : vals[j];
        IrVal hi_k = kf[i] <= kf[j] ? vals[j] : vals[i];
        return x.fmin(hi_k, x.fmax(vals[k], lo_k));
    }
    IrVal lo = x.fmin(a, b);
    IrVal median = x.fmax(lo, x.fmin(x.fmax(a, b), c));
    if ((ir_f32_props(x.m, a) & ir_f32_props(x.m, b) & ir_f32_props(x.m, c) & IR_F32_NEVER_NAN) != 0)
        return median;
    IrVal nan = x.lor(x.lor(is_nan(x, a), is_nan(x, b)), is_nan(x, c));
    return x.sel(nan, x.fmin(lo, c), median);
}

// fract: x - floor(x), which on the console never reaches 1.0: where it would round to it (a tiny
// negative x) the result is `below_one`, the largest value under 1.0 of the width. The compare is against
// a threshold distinct from `below_one`, else drivers fold the select into a minimum that swallows NaNs.
static IrVal fract(IrTranslator& x, IrVal v, f32 threshold, f32 below_one) {
    IrVal r = x.funary(DXOP_Frc, v);
    return x.sel(x.fcmp(IR_FCMP_OGE, r, x.kf(threshold)), x.kf(below_one), r);
}

// 2^e for e in [-126, 127], made from its bits (exact, unlike exp2 on some hosts).
static IrVal pow2(IrTranslator& x, IrVal e) {
    return x.as_f(x.shli(x.add(e, x.k(127)), 23u));
}

static IrVal clamp_exponent(IrTranslator& x, IrVal e) {
    return x.imin(x.imax(e, x.k((u32)-126)), x.k(127));
}

// ldexp: x * 2^e in three exact factors, so that large exponents neither overflow 2^e nor lose a
// product that is still finite (or still above zero).
static IrVal ldexp_f32(IrTranslator& x, IrVal v, IrVal e) {
    IrVal e1 = clamp_exponent(x, e);
    IrVal rest = x.sub(e, e1);
    IrVal e2 = clamp_exponent(x, rest);
    IrVal e3 = clamp_exponent(x, x.sub(rest, e2));
    return x.fmul(x.fmul(x.fmul(v, pow2(x, e1)), pow2(x, e2)), pow2(x, e3));
}

static IrVal med3_i32(IrTranslator& x, IrVal a, IrVal b, IrVal c) {
    return x.imax(x.imin(a, b), x.imin(x.imax(a, b), c));
}

static IrVal med3_u32(IrTranslator& x, IrVal a, IrVal b, IrVal c) {
    return x.umax(x.umin(a, b), x.umin(x.umax(a, b), c));
}

static IrVal iclamp(IrTranslator& x, IrVal v, IrVal lo, IrVal hi) {
    return x.imin(x.imax(v, lo), hi); // clamp() of ints, as DXC lowers it
}

static IrVal fclamp(IrTranslator& x, IrVal v, f32 lo, f32 hi) {
    return x.fmin(x.fmax(v, x.kf(lo)), x.kf(hi));
}

// Mesa ISA errata: use FP32 rounding and saturate to a byte. Bound the input first so the cast is safe.
static IrVal f32_to_u8(IrTranslator& x, const RdnaInst& in) {
    IrVal bits = u(x, in, 0);
    if (in.src[0].abs)
        bits = x.band(bits, x.k(0x7FFFFFFFu));
    if (in.src[0].neg)
        bits = x.bxor(bits, x.k(0x80000000u));
    // Unsigned bit ordering rejects negative values and NaNs and clamps positive overflow.
    bits = x.sel(x.icmp(IR_ICMP_ULE, bits, x.k(0x7F800000u)), bits, x.k(0));
    IrVal limit = x.k(0x437F0000u); // 255.0f
    IrVal v = x.as_f(x.sel(x.icmp(IR_ICMP_UGT, bits, limit), limit, bits));
    IrVal mode = read_float_mode(x), rnd = x.band(mode, x.k(3));
    auto round_up = [&] {
        // RDNA2: a kept positive subnormal rounds up to 1 even if the host flushes it.
        IrVal sub = x.icmp(IR_ICMP_ULT, bits, x.k(0x00800000u));
        IrVal kept = x.land(x.nonzero(bits), x.nonzero(x.band(mode, x.k(16))));
        return x.sel(sub, x.sel(kept, x.kf(1.0f), x.kf(0.0f)), x.funary(DXOP_Round_pi, v));
    };
    u64 round;
    if (ir_const_value(x.m, rnd, &round)) {
        if (round == 0)
            v = x.funary(DXOP_Round_ne, v);
        else if (round == 1)
            v = round_up();
    } else {
        v = x.sel(x.eq(rnd, x.k(0)), x.funary(DXOP_Round_ne, v),
                  x.sel(x.eq(rnd, x.k(1)), round_up(), v));
    }
    // Down and toward zero are identical after bounding to nonnegative values.
    return ir_cast(x.m, IR_FPTOUI, IR_I32, v);
}

// sin_rev / cos_rev: the console's sine and cosine take turns, not radians. Whole turns go first (x -
// round_even(x) is exact and within half a turn), so a large angle keeps its fraction where scaling to
// radians first would round it away; a zero passes unreduced (the sine of -0 is -0). The sine of a half turn
// and the cosine of a quarter turn are exactly zero on the console, where the host's function of the
// rounded angle gives about 1e-7. Infinities and NaN give NaN.
static IrVal sin_rev(IrTranslator& x, DxilOpcode op, IrVal v) {
    IrVal turn = x.fsub(v, x.funary(DXOP_Round_ne, v));
    turn = x.sel(x.fcmp(IR_FCMP_OEQ, v, x.kf(0.0f)), v, turn);
    IrVal r = x.funary(op, x.fmul(turn, x.kf(6.28318530718f)));
    IrVal magnitude = x.funary(DXOP_FAbs, turn);
    IrVal zero_at = x.fcmp(IR_FCMP_OEQ, magnitude, x.kf(op == DXOP_Sin ? 0.5f : 0.25f));
    return x.sel(zero_at, x.kf(0.0f), r);
}

// frexp as DXC lowers it: the mantissa in [0.5, 1) with the exponent's bits replaced (0 for 0), the
// exponent from the bits (0 for 0).
static IrVal frexp_mant(IrTranslator& x, IrVal v) {
    IrVal bits = x.as_u(v);
    IrVal mant = x.bor(x.band(bits, x.k(0x007FFFFFu)), x.k(0x3F000000u));
    return x.as_f(x.sel(x.fcmp(IR_FCMP_UNE, v, x.kf(0.0f)), mant, x.k(0)));
}

static IrVal frexp_exp(IrTranslator& x, IrVal v) {
    IrVal e = x.ashri(x.add(x.band(x.as_u(v), x.k(0x7F800000u)), x.k(0xC1000000u)), 23u);
    return x.sel(x.fcmp(IR_FCMP_UNE, v, x.kf(0.0f)), e, x.k(0));
}

// Fold a constant V_CMP_CLASS bitmap into unsigned ranges of the input bit pattern.
// Adjacent classes coalesce; sign-symmetric masks only need the magnitude. Build ranges
// on the compiler CPU, not the GPU. Integer classification preserves signaling NaNs,
// signed zeros and subnormals independent of host floating-point modes.
static IrVal cmp_class_const(IrTranslator& x, IrVal bits, u32 mask, bool half) {
    // In monotonically increasing raw encoding order inside each sign.
    constexpr u8 classes[12] = {6, 7, 8, 9, 0, 1, 5, 4, 3, 2, 0, 1};
    const u32 sign = half ? 0x8000u : 0x80000000u;
    const u32 inf = half ? 0x7C00u : 0x7F800000u;
    const u32 normal = half ? 0x400u : 0x800000u;
    const u32 quiet = inf + normal / 2;
    const u32 ends[6] = {0, normal - 1, inf - 1, inf, quiet - 1, sign - 1};
    bool symmetric = true;
    for (u32 i = 0; i < 4; ++i)
        if (((mask >> classes[i]) ^ (mask >> classes[i + 6])) & 1)
            symmetric = false;
    const u32 n = symmetric ? 6 : 12;
    const u32 max = symmetric ? sign - 1 : (sign - 1) | sign;
    if (symmetric || half)
        bits = x.band(bits, x.k(max));

    // Use a single unsigned subtract/range check even for an interior interval.
    IrVal r = x.kbool(false);
    for (u32 i = 0; i < n;) {
        if (!(mask & (1u << classes[i]))) {
            ++i;
            continue;
        }
        const u32 first = i++;
        while (i < n && (mask & (1u << classes[i])))
            ++i;
        const u32 lo = !first ? 0 : (ends[(first - 1) % 6] | (first > 6 ? sign : 0)) + 1u;
        const u32 hi = ends[(i - 1) % 6] | (i > 6 ? sign : 0);
        IrVal in = lo == hi    ? x.eq(bits, x.k(lo))
                   : hi == max ? x.icmp(IR_ICMP_UGE, bits, x.k(lo))
                               : x.icmp(IR_ICMP_ULE, x.sub(bits, x.k(lo)), x.k(hi - lo));
        r = x.lor(r, in);
    }
    return r;
}

// cmp_class: which of the ten classes (signaling NaN, quiet NaN, -inf, -normal, -denormal, -0, +0, +denormal,
// +normal, +inf) a float is in, tested against the class mask `c`. The 16-bit form takes the half's bits.
static IrVal cmp_class(IrTranslator& x, IrVal bits, IrVal c, bool half) {
    u64 mask;
    if (ir_const_value(x.m, c, &mask))
        return cmp_class_const(x, bits, (u32)mask & 0x3FFu, half);
    u32 sign_shift = half ? 15 : 31, mant_bits = half ? 10 : 23;
    u32 exp_all = half ? 0x1Fu : 0xFFu;
    if (half)
        bits = x.band(bits, x.k(0xFFFFu));
    IrVal neg = x.nonzero(x.lshri(bits, sign_shift));
    IrVal e = x.band(x.lshri(bits, mant_bits), x.k(exp_all));
    IrVal m = x.band(bits, x.k((1u << mant_bits) - 1));
    IrVal mant_zero = x.eq(m, x.k(0));
    IrVal quiet = x.nonzero(x.band(m, x.k(1u << (mant_bits - 1))));
    IrVal special = x.sel(mant_zero, x.sel(neg, x.k(2), x.k(9)), x.bool32(quiet));
    IrVal zero_or_denormal = x.sel(mant_zero, x.sel(neg, x.k(5), x.k(6)), x.sel(neg, x.k(4), x.k(7)));
    IrVal normal = x.sel(neg, x.k(3), x.k(8));
    IrVal bit = x.sel(x.eq(e, x.k(exp_all)), special, x.sel(x.eq(e, x.k(0)), zero_or_denormal, normal));
    return x.nonzero(x.band(x.lshr(c, bit), x.k(1)));
}

// perm_byte(hi, lo, sel): a byte of {hi, lo}, a sign replicated from one of their words, 0 or 0xff.
static IrVal perm_byte(IrTranslator& x, IrVal hi, IrVal lo, IrVal sel) {
    sel = x.band(sel, x.k(0xFFu));
    IrVal byte =
        x.band(x.lshr(x.sel(x.icmp(IR_ICMP_ULT, sel, x.k(4)), lo, hi), x.mul(x.band(sel, x.k(3)), x.k(8))),
               x.k(0xFFu));
    IrVal b = x.sel(x.eq(sel, x.k(8)), x.lshri(lo, 15u),
                    x.sel(x.eq(sel, x.k(9)), x.lshri(lo, 31u),
                          x.sel(x.eq(sel, x.k(10)), x.lshri(hi, 15u), x.lshri(hi, 31u))));
    IrVal sign = x.sel(x.nonzero(x.band(b, x.k(1))), x.k(0xFFu), x.k(0));
    IrVal constant = x.sel(x.eq(sel, x.k(12)), x.k(0), x.k(0xFFu));
    return x.sel(x.icmp(IR_ICMP_ULT, sel, x.k(8)), byte,
                 x.sel(x.icmp(IR_ICMP_ULT, sel, x.k(12)), sign, constant));
}

// A constant selector that moves whole aligned 16-bit halves (bytes 2k and 2k + 1 of one source, in
// order) packs those halves: built as such, the halves stay visible to the packed math reading them.
static bool perm_halves(IrTranslator& x, IrVal hi, IrVal lo, IrVal s, IrVal* out) {
    u64 sel;
    if (!ir_const_value(x.m, s, &sel))
        return false;
    IrVal half[2];
    for (u32 h = 0; h < 2; h++) {
        u32 b0 = (u32)(sel >> (16 * h)) & 0xFFu, b1 = (u32)(sel >> (16 * h + 8)) & 0xFFu;
        if (b0 >= 8 || (b0 & 1) || b1 != b0 + 1)
            return false;
        IrVal src = b0 < 4 ? lo : hi;
        half[h] = (b0 & 2) ? x.lshri(src, 16u) : x.band(src, x.k(0xFFFFu));
    }
    *out = x.bor(half[0], x.shli(half[1], 16u));
    return true;
}

static IrVal perm_b32(IrTranslator& x, IrVal hi, IrVal lo, IrVal s) {
    u64 c;
    if (ir_const_value(x.m, s, &c)) {
        if (u32(c) == 0x03020100u)
            return lo;
        if (u32(c) == 0x07060504u)
            return hi;
    }
    IrVal packed;
    if (perm_halves(x, hi, lo, s, &packed))
        return packed;
    // Constant byte selections sharing source and shift are a single mask, e.g.
    // RGB from lo and alpha from hi need two masks, not four byte extracts.
    if (ir_const_value(x.m, s, &c)) {
        u32 masks[2][7]{}, ones = 0;
        bool plain = true, merged = false;
        for (u32 dst = 0; dst < 4; ++dst) {
            u32 sel = (u32(c) >> (8 * dst)) & 255u;
            if (sel < 8) {
                u32& group = masks[sel >> 2][int(dst) - int(sel & 3) + 3];
                merged |= group != 0;
                group |= 255u << (8 * dst);
            } else if (sel > 12)
                ones |= 255u << (8 * dst);
            else if (sel != 12)
                plain = false; // sign expansion retains the existing lowering
        }
        if (plain && merged) {
            IrVal r = x.k(ones);
            for (unsigned src = 0; src < 2; ++src)
                for (int delta = -3; delta <= 3; ++delta) {
                    const u32 mask = masks[src][delta + 3];
                    if (!mask)
                        continue;
                    IrVal v = src ? hi : lo;
                    if (delta > 0) v = x.shli(v, unsigned(delta * 8));
                    if (delta < 0) v = x.lshri(v, unsigned(-delta * 8));
                    const u32 reachable = delta > 0 ? 0xFFFFFFFFu << (delta * 8) :
                                          delta < 0 ? 0xFFFFFFFFu >> (-delta * 8) : 0xFFFFFFFFu;
                    r = x.bor(r, mask == reachable ? v : x.band(v, x.k(mask)));
                }
            return r;
        }
    }
    IrVal r = perm_byte(x, hi, lo, s);
    for (u32 i = 1; i < 4; i++)
        r = x.bor(r, x.shli(perm_byte(x, hi, lo, x.lshri(s, 8 * i)), 8 * i));
    return r;
}

// The cube map helpers on a direction (v0, v1, v2): the major axis' face and coordinates.
enum CubeFn : u8 { CUBE_ID, CUBE_SC, CUBE_TC, CUBE_MA };

static IrVal cube(IrTranslator& x, CubeFn fn, IrVal v0, IrVal v1, IrVal v2) {
    IrVal a0 = x.fabs(v0), a1 = x.fabs(v1), a2 = x.fabs(v2);
    IrVal zero = x.kf(0.0f);
    IrVal z_major = x.land(x.fcmp(IR_FCMP_OGE, a2, a0), x.fcmp(IR_FCMP_OGE, a2, a1));
    IrVal y_major = x.fcmp(IR_FCMP_OGE, a1, a0);
    switch (fn) {
    case CUBE_ID:
        return x.sel(z_major, x.sel(x.fcmp(IR_FCMP_OLT, v2, zero), x.kf(5.0f), x.kf(4.0f)),
                     x.sel(y_major, x.sel(x.fcmp(IR_FCMP_OLT, v1, zero), x.kf(3.0f), x.kf(2.0f)),
                           x.sel(x.fcmp(IR_FCMP_OLT, v0, zero), x.kf(1.0f), x.kf(0.0f))));
    case CUBE_SC:
        return x.sel(z_major, x.sel(x.fcmp(IR_FCMP_OLT, v2, zero), x.fneg(v0), v0),
                     x.sel(y_major, v0, x.sel(x.fcmp(IR_FCMP_OLT, v0, zero), v2, x.fneg(v2))));
    case CUBE_TC:
        return x.sel(z_major, x.fneg(v1),
                     x.sel(y_major, x.sel(x.fcmp(IR_FCMP_OLT, v1, zero), x.fneg(v2), v2), x.fneg(v1)));
    default:
        return x.fmul(x.kf(2.0f), x.sel(z_major, v2, x.sel(y_major, v1, v0)));
    }
}

// --- compares ----------------------------------------------------------------------------------------

// Infinities as the largest finite values (GFX7's _CLAMP instructions); NaN stays.
static IrVal finite(IrTranslator& x, IrVal v) {
    IrVal largest = x.kf(f32_from_bits(0x7F7FFFFFu));
    v = x.sel(x.fcmp(IR_FCMP_OGT, v, largest), largest, v);
    return x.sel(x.fcmp(IR_FCMP_OLT, v, x.fneg(largest)), x.fneg(largest), v);
}

// Compares write EXEC && condition to the destination mask (or EXEC itself for CMPX).
static void emit_compare_result(IrTranslator& x, const RdnaInst& in, IrVal condition) {
    bool cmpx = strstr(rdna_op_name(in.op), "_cmpx_") != nullptr;
    IrVal m = x.mask_of(x.land(lanes_enabled(x), condition));
    if (cmpx && native_wave64(x.t)) {
        ti_flush_lazy_vgprs(x);
        ir_var_write(x.m, x.sgpr_var[SRC_EXEC_LO], m);
        ir_var_write(x.m, x.sgpr_var[SRC_EXEC_HI], m);
    } else if (cmpx && x.t.exact) {
        ti_flush_lazy_vgprs(x);
        ir_var_write(x.m, x.sgpr_var[SRC_EXEC_LO + lane_mask_part(x.t)], m);
    } else if (cmpx) {
        ti_flush_lazy_vgprs(x);
        ir_var_write(x.m, x.sgpr_var[SRC_EXEC_LO], m);
        if (!x.t.wave32)
            ir_var_write(x.m, x.sgpr_var[SRC_EXEC_HI], m);
    } else {
        write_lane_mask(x, in.dst[0], m);
    }
    if (in.dst[1].kind != OPND_NONE)
        write_lane_mask(x, in.dst[1], m);
}

enum CompareKind : u8 { CMP_FLOAT, CMP_SIGNED, CMP_UNSIGNED };

// a < b and the like by `cond` ("lt", "eq", "le", "gt", "ne", "ge"), as HLSL compares: floats ordered but
// != (true for NaN).
static IrVal compare(IrTranslator& x, CompareKind kind, const char* cond, IrVal a, IrVal b) {
    static const char* const k_names[6] = {"lt", "eq", "le", "gt", "ne", "ge"};
    static const IrPred k_preds[3][6] = {
        {IR_FCMP_OLT, IR_FCMP_OEQ, IR_FCMP_OLE, IR_FCMP_OGT, IR_FCMP_UNE, IR_FCMP_OGE},
        {IR_ICMP_SLT, IR_ICMP_EQ, IR_ICMP_SLE, IR_ICMP_SGT, IR_ICMP_NE, IR_ICMP_SGE},
        {IR_ICMP_ULT, IR_ICMP_EQ, IR_ICMP_ULE, IR_ICMP_UGT, IR_ICMP_NE, IR_ICMP_UGE},
    };
    for (u32 i = 0; i < 6; i++)
        if (!strcmp(cond, k_names[i]))
            return kind == CMP_FLOAT ? x.fcmp(k_preds[0][i], a, b) : x.icmp(k_preds[kind][i], a, b);
    return IR_NONE;
}

static bool emit_compare(IrTranslator& x, const RdnaInst& in) {
    const char* name = rdna_op_name(in.op);
    // v_cmp[x]_<cond>_<type>
    const char* cond = strstr(name, "_cmp_") ? name + 6 : name + 7;
    char c[8] = {};
    for (u32 i = 0; i < 7 && cond[i] && cond[i] != '_'; i++)
        c[i] = cond[i];
    const char* type = strrchr(name, '_') + 1;
    if (strcmp(c, "class") == 0) {
        if (strcmp(type, "f32") == 0) {
            emit_compare_result(x, in, cmp_class(x, x.as_u(f(x, in, 0)), u(x, in, 1), false));
            return true;
        }
        if (strcmp(type, "f16") == 0) {
            emit_compare_result(x, in, cmp_class(x, h_bits(x, in, 0), u(x, in, 1), true));
            return true;
        }
        translator_fail(x.t, "unsupported %s", name);
        return false;
    }
    IrVal a, b;
    CompareKind kind;
    if (strcmp(type, "f32") == 0) {
        a = f(x, in, 0);
        b = f(x, in, 1);
        kind = CMP_FLOAT;
    } else if (strcmp(type, "f16") == 0) {
        a = h(x, in, 0);
        b = h(x, in, 1);
        kind = CMP_FLOAT;
    } else if (strcmp(type, "f64") == 0) {
        a = f64_source(x, in, 0);
        b = f64_source(x, in, 1);
        kind = CMP_FLOAT;
    } else if (strcmp(type, "i32") == 0 || strcmp(type, "u32") == 0) {
        a = u(x, in, 0);
        b = u(x, in, 1);
        kind = type[0] == 'i' ? CMP_SIGNED : CMP_UNSIGNED;
    } else if (strcmp(type, "u16") == 0 || strcmp(type, "i16") == 0) {
        bool s = type[0] == 'i';
        a = s ? x.ashri(x.shli(u(x, in, 0), 16u), 16u) : x.band(u(x, in, 0), x.k(0xFFFFu));
        b = s ? x.ashri(x.shli(u(x, in, 1), 16u), 16u) : x.band(u(x, in, 1), x.k(0xFFFFu));
        kind = s ? CMP_SIGNED : CMP_UNSIGNED;
    } else if (strcmp(type, "u64") == 0 || strcmp(type, "i64") == 0) {
        a = x.wide(ti_src_u32(x, in, 0, TYPE_64, 0), ti_src_u32(x, in, 0, TYPE_64, 1));
        b = x.wide(ti_src_u32(x, in, 1, TYPE_64, 0), ti_src_u32(x, in, 1, TYPE_64, 1));
        kind = type[0] == 'i' ? CMP_SIGNED : CMP_UNSIGNED;
    } else {
        translator_fail(x.t, "unsupported %s", name);
        return false;
    }
    bool is_float = kind == CMP_FLOAT;
    IrVal e = IR_NONE;
    // Float "n" conditions are true for unordered (NaN) operands: the negations of ordered compares.
    if (!strcmp(c, "f"))
        e = x.kbool(false);
    else if (!strcmp(c, "t") || !strcmp(c, "tru"))
        e = x.kbool(true);
    else if (!strcmp(c, "lg")) // a < b || a > b
        // Ordered compares both ways: AMD's driver runs fcmp one as unordered (true for NaN).
        e = is_float ? x.lor(x.fcmp(IR_FCMP_OLT, a, b), x.fcmp(IR_FCMP_OGT, a, b)) : x.ne(a, b);
    else if (!strcmp(c, "nlg"))
        e = is_float ? x.lor(x.lor(is_nan(x, a), is_nan(x, b)), x.fcmp(IR_FCMP_OEQ, a, b)) : x.eq(a, b);
    else if (!strcmp(c, "o")) // a == a && b == b
        e = is_float ? x.lnot(x.lor(is_nan(x, a), is_nan(x, b))) : x.kbool(true);
    else if (!strcmp(c, "u")) // a != a || b != b
        e = is_float ? x.lor(is_nan(x, a), is_nan(x, b)) : x.kbool(false);
    else if (c[0] != 'n' || !strcmp(c, "ne"))
        e = compare(x, kind, c, a, b);
    else if ((e = compare(x, kind, c + 1, a, b)) != IR_NONE) // nge, ngt, nle, nlt, neq
        e = x.lnot(e);
    if (!e) {
        translator_fail(x.t, "unsupported %s", name);
        return false;
    }
    emit_compare_result(x, in, e);
    return true;
}

// --- vector ------------------------------------------------------------------------------------------

// Access to one particular lane. Without exact lanes (graphics) the desktop wave size is not known, and
// where desktop waves are 32 wide a wave64 program's wave spans two of them: either half may name a lane of
// the other, so this is only exact for wave32 programs (but see emit_readlane_wave64).
static bool lane_in_desktop_wave(IrTranslator& x, const RdnaInst& in) {
    if (!x.t.exact && !x.t.wave32) {
        translator_fail(x.t, "%s in a wave64 program at 0x%x", rdna_op_name(in.op), in.offset);
        return false;
    }
    return true;
}

// v_readlane_b32 of a whole-wave reduction's result: the desktop wave's reduction of the register.
static void write_reduction(IrTranslator& x, const RdnaInst& in, RdnaOp combine) {
    IrVal v = u(x, in, 0), value = IR_NONE;
    switch (combine) {
    case OP_V_MIN_U32:
        value = x.dx(DXOP_WaveActiveOp, IR_I32, v, x.k(2), x.k(1)); // min, unsigned
        break;
    case OP_V_MAX_U32:
        value = x.dx(DXOP_WaveActiveOp, IR_I32, v, x.k(3), x.k(1)); // max, unsigned
        break;
    case OP_V_MIN_I32:
        value = x.dx(DXOP_WaveActiveOp, IR_I32, v, x.k(2), x.k(0)); // min, signed
        break;
    case OP_V_MAX_I32:
        value = x.dx(DXOP_WaveActiveOp, IR_I32, v, x.k(3), x.k(0)); // max, signed
        break;
    case OP_V_OR_B32:
        value = x.dx(DXOP_WaveActiveBit, IR_I32, v, x.k(1));
        break;
    default: // OP_V_AND_B32
        value = x.dx(DXOP_WaveActiveBit, IR_I32, v, x.k(0));
        break;
    }
    ti_write_sgpr(x, in.dst[0], 0, value);
}

// v_readlane_b32 in a wave64 program without exact lanes: a low lane reads the desktop lane, an upper one
// only a whole-wave reduction's result, the desktop wave's reduction (see the HLSL emitter's).
static bool emit_readlane_wave64(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    u32 lane;
    RdnaOp combine = OP_INVALID;
    if (!constant_lane(t, in.src[1], &lane)) {
        // A lane found in a mask is one of the desktop wave (its masks hold its lanes alone); wrapped as
        // the hardware wraps lane numbers, for the -1 of an empty mask.
        if (in.src[1].kind == OPND_SGPR && sgpr_lane_index(t.tags, in.src[1].reg)) {
            IrVal last = x.sub(ir_dxop(x.m, DXOP_WaveGetLaneCount, IR_VOID, nullptr, 0), x.k(1));
            ti_write_sgpr(x, in.dst[0], 0, ti_read_uniform_lane(x, u(x, in, 0), x.band(u(x, in, 1), last)));
            return true;
        }
        translator_fail(t, "%s of a lane chosen at run time in a wave64 program at 0x%x", rdna_op_name(in.op),
                        in.offset);
        return false;
    }
    if (in.src[0].kind != OPND_VGPR) {
        ti_write_sgpr(x, in.dst[0], 0, u(x, in, 0)); // the same in every lane
        return true;
    }
    if (lane < 32) {
        ti_write_sgpr(x, in.dst[0], 0, ti_read_lane(x, u(x, in, 0), x.k(lane)));
        return true;
    }
    if (!wave64_reduction_read(t, t.inst_index, &combine)) {
        // Other whole-wave steps: the lane itself on a desktop wave of 64, on one of 32 what it combined
        // from the low lanes (wave64_upper_read).
        UpperLaneRead upper;
        if (!wave64_upper_read(t, t.inst_index, &upper)) {
            translator_fail(t, "%s of lane %u in a wave64 program at 0x%x: not a reduction's result",
                            rdna_op_name(in.op), lane, in.offset);
            return false;
        }
        IrVal v = u(x, in, 0);
        IrVal count = ir_dxop(x.m, DXOP_WaveGetLaneCount, IR_VOID, nullptr, 0);
        IrVal own = ti_read_lane(x, v, x.band(x.k(lane), x.sub(count, x.k(1))));
        IrVal low = upper.identity ? x.k(upper.value) : ti_read_lane(x, v, x.k(upper.lane));
        ti_write_sgpr(x, in.dst[0], 0, x.sel(x.icmp(IR_ICMP_UGT, count, x.k(lane)), own, low));
        return true;
    }
    write_reduction(x, in, combine);
    return true;
}

// read_first(v, m): the value of the first lane of the desktop wave whose mask is set,
// lane 0's if none is.
static IrVal read_first(IrTranslator& x, IrVal v, IrVal mask) {
    // Elect a source directly, without reducing lane indices and broadcasting the
    // minimum just to compare it with each lane. Preserve the empty EXEC fallback:
    // an excluded lane zero contributes nothing, not the first participating lane.
    IrVal active = x.nonzero(mask);
    IrVal first = ti_first_active_lane(x, active);
    IrVal empty = x.lnot(ti_wave_any(x, active));
    IrVal source = x.lor(first, x.land(empty, x.eq(x.lane, x.k(0))));
    return x.dx(DXOP_WaveActiveBit, IR_I32, x.sel(source, v, x.k(0)), x.k(1));
}

static bool emit_relative_move(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    if (!check_relative_vgpr_move(t, in))
        return false;
    IrVal m0 = ti_sgpr_data(x, SRC_M0);
    bool split = in.op == OP_V_MOVRELSD_2_B32;
    u32 src = in.src[0].reg, dst = in.dst[0].reg;
    IrVal data;
    if (relative_vgpr_src(in.op)) {
        IrVal index = split ? x.band(m0, x.k(1023)) : m0;
        data = ti_vgpr_data(x, 0); // RDNA 2 §3.6.1: out-of-range reads use v0.
        for (u32 r = src; r < t.vgpr_count; r++)
            data = x.sel(x.eq(index, x.k(r - src)), ti_vgpr_data(x, r), data);
    } else {
        data = in.src[0].kind == OPND_VGPR && src >= t.vgpr_count ? ti_vgpr_data(x, 0) : u(x, in, 0);
    }
    if (relative_vgpr_dst(in.op)) {
        IrVal index = split ? x.band(x.lshri(m0, 16u), x.k(1023)) : m0;
        IrVal exec = ti_exec_cond(x);
        for (u32 r = dst; r < t.vgpr_count; r++) {
            IrVar var = x.vgpr_var[r][t.half];
            IrVal hit = x.land(exec, x.eq(index, x.k(r - dst)));
            ir_var_write(x.m, var, x.sel(hit, data, ir_var_read(x.m, var)));
        }
    } else if (dst < t.vgpr_count) {
        vwrite(x, in, data);
    }
    return true;
}

static bool emit_vector(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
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
        // With a float modifier (VOP3 abs/neg, clamp, omod) the move reads and writes a float.
        if (in.enc == ENC_VOP3 && (in.src[0].abs || in.src[0].neg || in.clamp || in.omod))
            vfloat(x, in, f(x, in, 0));
        else
            vwrite(x, in, u(x, in, 0));
        return true;
    case OP_V_MOVRELD_B32:
    case OP_V_MOVRELS_B32:
    case OP_V_MOVRELSD_B32:
    case OP_V_MOVRELSD_2_B32:
        return emit_relative_move(x, in);
    case OP_V_CNDMASK_B32: {
        IrVal c = ir_simplify_under(x.m, lane_bit(x, in, 2), lanes_enabled(x), true);
        if (in.enc == ENC_VOP3 && (in.src[0].abs || in.src[0].neg || in.src[1].abs || in.src[1].neg))
            vwrite(x, in, x.sel(c, x.as_u(f(x, in, 1)), x.as_u(f(x, in, 0))));
        else
            vwrite(x, in, x.sel(c, u(x, in, 1), u(x, in, 0)));
        return true;
    }
    case OP_V_READFIRSTLANE_B32: {
        t.exec_bits = t.exact; // data, also when written to EXEC
        IrVal value;
        IrVal active = in.each_lane ? ti_exec_cond(x) : IR_NONE;
        u64 full;
        if (in.each_lane && ir_const_value(x.m, active, &full) && full) {
            value = u(x, in, 0);
            active = IR_NONE;
        } else if (!t.exact) {
            value = read_first(x, u(x, in, 0), ti_sgpr(x, SRC_EXEC_LO));
        } else if (in.src[0].kind != OPND_VGPR) {
            value = u(x, in, 0); // the same in every lane
        } else if (t.lanes == 2) {
            // The first lane of the console wave's EXEC (lane 0 if none).
            IrVal b0 = ti_mask_bits(x, ti_sgpr(x, SRC_EXEC_LO)),
                  b1 = ti_mask_bits(x, ti_sgpr(x, SRC_EXEC_HI));
            IrVal first = x.sel(x.nonzero(b0), firstbitlow(x, b0),
                                x.sel(x.nonzero(b1), x.add(x.k(32), firstbitlow(x, b1)), x.k(0)));
            IrVal v = x.sel(x.icmp(IR_ICMP_ULT, first, x.k(32)), ti_vgpr_half(x, in.src[0].reg, 0),
                            ti_vgpr_half(x, in.src[0].reg, 1));
            value = ti_read_uniform_lane(x, v, x.band(first, x.k(31)));
        } else if (native_wave64(t)) {
            IrVal exec = ti_sgpr(x, SRC_EXEC_LO);
            IrVal b0 = ti_mask_bits(x, exec, 0), b1 = ti_mask_bits(x, exec, 1);
            IrVal first = x.sel(x.nonzero(b0), firstbitlow(x, b0),
                                x.sel(x.nonzero(b1), x.add(x.k(32), firstbitlow(x, b1)), x.k(0)));
            value = ti_read_uniform_lane(x, u(x, in, 0), first);
        } else {
            // read_first: the value of the first lane in EXEC, lane 0's if none.
            IrVal first = firstbitlow(x, ti_mask_bits(x, ti_sgpr(x, SRC_EXEC_LO)));
            value = ti_read_uniform_lane(x, u(x, in, 0), x.sel(x.eq(first, x.k(0xFFFFFFFFu)), x.k(0), first));
        }
        // Inactive lanes still issue speculative reads. Keep the original first lane's descriptor
        // there: the heap's raw null buffer is not a valid texture or sampler.
        if (active != IR_NONE)
            value = x.sel(active, u(x, in, 0), value);
        ti_write_sgpr(x, in.dst[0], 0, value);
        t.exec_bits = false;
        return true;
    }
    case OP_V_READLANE_B32: {
        // Spill VGPRs (see find_spill_vgprs) keep one variable per lane, in the form it was written in.
        u32 slot, lane;
        if (spill_access(t, in, t.inst_index, &slot, &lane)) {
            t.exec_bits = t.exact && tag_kind(t.tags.spill_tag[slot][lane]) != TAG_MASK;
            ti_write_sgpr(x, in.dst[0], 0, ti_spill(x, slot, lane));
            t.exec_bits = false;
            return true;
        }
        if (!t.exact && !t.wave32)
            return emit_readlane_wave64(x, in);
        RdnaOp combine;
        if (!t.exact && wave32_reduction_read(t, t.inst_index, &combine)) {
            write_reduction(x, in, combine);
            return true;
        }
        t.exec_bits = t.exact;
        IrVal value;
        if (t.lanes == 2 && in.src[0].kind == OPND_VGPR) {
            // The lane is the same in every thread: so is the half it is in.
            u32 r = in.src[0].reg;
            if (constant_lane(t, in.src[1], &lane)) {
                value = ti_read_uniform_lane(x, ti_vgpr_half(x, r, lane >> 5), x.k(lane & 31u));
            } else {
                IrVal n = u(x, in, 1);
                IrVal v = x.sel(x.nonzero(x.band(n, x.k(32))), ti_vgpr_half(x, r, 1), ti_vgpr_half(x, r, 0));
                value = ti_read_uniform_lane(x, v, x.band(n, x.k(31)));
            }
        } else {
            // Without exact lanes only a lane found in a mask is known to be active.
            bool active = t.exact || (in.src[1].kind == OPND_SGPR && sgpr_lane_index(t.tags, in.src[1].reg));
            IrVal v = u(x, in, 0), n = x.band(u(x, in, 1), x.k(t.wave_lanes - 1u));
            value = active ? ti_read_uniform_lane(x, v, n) : ti_read_lane(x, v, n);
        }
        ti_write_sgpr(x, in.dst[0], 0, value);
        t.exec_bits = false;
        return true;
    }
    case OP_V_WRITELANE_B32: {
        // Writes the lane whatever EXEC says.
        u32 slot, lane;
        if (spill_access(t, in, t.inst_index, &slot, &lane)) {
            ir_var_write(x.m, x.spill_var[slot][lane], ti_raw_operand(x, in, 0, 0));
            return true;
        }
        if (!lane_in_desktop_wave(x, in))
            return false;
        // The value first: reading a mask's bits takes the whole wave.
        u32 r = in.dst[0].reg;
        IrVal value = u(x, in, 0);
        if (t.lanes == 1) {
            IrVal hit = x.eq(x.lane, x.band(u(x, in, 1), x.k(t.wave_lanes - 1u)));
            IrVar var = x.vgpr_var[r & 255][0];
            ir_var_write(x.m, var, x.sel(hit, value, ir_var_read(x.m, var)));
        } else if (constant_lane(t, in.src[1], &lane)) {
            IrVar var = x.vgpr_var[r & 255][lane >> 5];
            ir_var_write(x.m, var, x.sel(x.eq(x.lane, x.k(lane & 31u)), value, ir_var_read(x.m, var)));
        } else {
            IrVal n = x.band(u(x, in, 1), x.k(63));
            IrVal hit = x.eq(x.lane, x.band(n, x.k(31)));
            IrVal low = x.icmp(IR_ICMP_ULT, n, x.k(32));
            for (u32 half = 0; half < 2; half++) {
                IrVar var = x.vgpr_var[r & 255][half];
                IrVal take = x.land(hit, half ? x.lnot(low) : low);
                ir_var_write(x.m, var, x.sel(take, value, ir_var_read(x.m, var)));
            }
        }
        return true;
    }
    case OP_V_MBCNT_LO_U32_B32:
    case OP_V_MBCNT_HI_U32_B32: {
        // Set bits of the mask (data: a mask operand reads as its bits) in the console lanes below this
        // one: LO counts lanes 0-31, HI lanes 32-63. The second half's lanes have all of 0-31 below them.
        bool all = in.src[0].kind == OPND_INLINE && in.src[0].reg == SRC_INT_MAX + 1; // -1
        bool lo = in.op == OP_V_MBCNT_LO_U32_B32;
        if (!t.exact) {
            // Graphics use host lane numbering. Only a represented ballot counts active predicates.
            IrVal count;
            if (all) {
                count = lo ? x.umin(x.lane, x.k(32)) : x.imax(x.sub(x.lane, x.k(32)), x.k(0));
            } else if (graphics_mask_operand(t, in.src[0])) {
                // In graphics the low dword represents the whole host ballot.
                count = lo ? x.dx(DXOP_WavePrefixBitCount, IR_VOID, x.nonzero(u(x, in, 0))) : IR_NONE;
            } else {
                IrVal below = lo ? x.lane : x.imax(x.sub(x.lane, x.k(32)), x.k(0));
                IrVal bits = x.sel(x.icmp(IR_ICMP_UGE, below, x.k(32)), x.k(~0u),
                                   x.sub(x.shl(x.k(1), below), x.k(1)));
                count = countbits(x, x.band(u(x, in, 0), bits));
            }
            vwrite(x, in, count ? x.add(count, u(x, in, 1)) : u(x, in, 1));
            return true;
        }
        if (native_wave64(t)) {
            IrVal lane32 = x.band(x.lane, x.k(31));
            IrVal low_half = x.icmp(IR_ICMP_ULT, x.lane, x.k(32));
            IrVal below = all ? lane32 : countbits(x, x.band(u(x, in, 0), x.sub(x.shl(x.k(1), lane32), x.k(1))));
            IrVal whole = all ? x.k(32) : countbits(x, u(x, in, 0));
            // MBCNT_LO(-1, 0) counts min(lane, 32). Adding the full-mask
            // high count gives the lane itself. Match the actual SSA input:
            // a partial EXEC write or a different accumulator need not agree.
            IrVal prior = u(x, in, 1);
            if (all && !lo && prior == x.sel(low_half, lane32, x.k(32))) {
                vwrite(x, in, x.lane);
                return true;
            }
            IrVal count = lo ? x.sel(low_half, below, whole) : x.sel(low_half, x.k(0), below);
            vwrite(x, in, x.add(count, prior));
            return true;
        }
        if (t.split) { // only full masks (waves_split)
            IrVal count = lo ? x.sel(x.upper_half, x.k(32), x.lane) : x.sel(x.upper_half, x.lane, x.k(0));
            vwrite(x, in, x.add(count, u(x, in, 1)));
            return true;
        }
        IrVal below = all ? x.lane : countbits(x, x.band(u(x, in, 0), x.sub(x.shl(x.k(1), x.lane), x.k(1))));
        IrVal whole = all ? x.k(32) : countbits(x, u(x, in, 0));
        IrVal count = lo ? (t.half ? whole : below) : (t.half ? below : IR_NONE);
        vwrite(x, in, count ? x.add(count, u(x, in, 1)) : u(x, in, 1));
        return true;
    }
    // Float arithmetic.
    case OP_V_ADD_F32:
        vfloat(x, in, x.fadd(f(x, in, 0), f(x, in, 1)));
        return true;
    case OP_V_SUB_F32:
        vfloat(x, in, x.fsub(f(x, in, 0), f(x, in, 1)));
        return true;
    case OP_V_SUBREV_F32:
        vfloat(x, in, x.fsub(f(x, in, 1), f(x, in, 0)));
        return true;
    case OP_V_MUL_F32:
        vfloat(x, in, x.fmul(f(x, in, 0), f(x, in, 1)));
        return true;
    case OP_V_MUL_LEGACY_F32:
        vfloat(x, in, mul_legacy(x, f(x, in, 0), f(x, in, 1)));
        return true;
    case OP_V_MIN_LEGACY_F32: // the second source where either is NaN
        vfloat(x, in, x.sel(x.fcmp(IR_FCMP_OLT, f(x, in, 0), f(x, in, 1)), f(x, in, 0), f(x, in, 1)));
        return true;
    case OP_V_MAX_LEGACY_F32:
        vfloat(x, in, x.sel(x.fcmp(IR_FCMP_OGE, f(x, in, 0), f(x, in, 1)), f(x, in, 0), f(x, in, 1)));
        return true;
    case OP_V_MIN_F32:
        vfloat(x, in, min_max(x, false, f(x, in, 0), f(x, in, 1)));
        return true;
    case OP_V_MAX_F32:
        vfloat(x, in, min_max(x, true, f(x, in, 0), f(x, in, 1)));
        return true;
    case OP_V_FMAC_F32:
        vfloat(x, in, x.fmad(f(x, in, 0), f(x, in, 1), x.as_f(dst_value(x, in))));
        return true;
    case OP_V_MAC_F32: // not fused on the console: the product is rounded
        vfloat(x, in, x.fadd(x.fmul(f(x, in, 0), f(x, in, 1)), x.as_f(dst_value(x, in))));
        return true;
    case OP_V_FMAC_LEGACY_F32:
        vfloat(x, in, mad_legacy(x, f(x, in, 0), f(x, in, 1), x.as_f(dst_value(x, in))));
        return true;
    case OP_V_MAD_F32: // not fused on the console: the product is rounded
    case OP_V_MADMK_F32:
    case OP_V_MADAK_F32:
        vfloat(x, in, x.fadd(x.fmul(f(x, in, 0), f(x, in, 1)), f(x, in, 2)));
        return true;
    case OP_V_FMA_F32:
    case OP_V_FMAMK_F32:
    case OP_V_FMAAK_F32:
    case OP_V_DIV_FMAS_F32:
        vfloat(x, in, x.fmad(f(x, in, 0), f(x, in, 1), f(x, in, 2)));
        return true;
    case OP_V_MAD_LEGACY_F32:
        vfloat(x, in, mad_legacy(x, f(x, in, 0), f(x, in, 1), f(x, in, 2)));
        return true;
    case OP_V_MIN3_F32:
        vfloat(x, in, min_max(x, false, min_max(x, false, f(x, in, 0), f(x, in, 1)), f(x, in, 2)));
        return true;
    case OP_V_MAX3_F32:
        vfloat(x, in, min_max(x, true, min_max(x, true, f(x, in, 0), f(x, in, 1)), f(x, in, 2)));
        return true;
    case OP_V_MED3_F32:
        vfloat(x, in, med3_f32(x, f(x, in, 0), f(x, in, 1), f(x, in, 2)));
        return true;
    case OP_V_FRACT_F32:
        vfloat(x, in, fract(x, f(x, in, 0), 1.0f, f32_from_bits(0x3F7FFFFFu)));
        return true;
    case OP_V_TRUNC_F32:
        vfloat(x, in, x.funary(DXOP_Round_z, f(x, in, 0)));
        return true;
    case OP_V_CEIL_F32:
        vfloat(x, in, x.funary(DXOP_Round_pi, f(x, in, 0)));
        return true;
    case OP_V_RNDNE_F32:
        vfloat(x, in, x.funary(DXOP_Round_ne, f(x, in, 0)));
        return true;
    case OP_V_FLOOR_F32:
        vfloat(x, in, x.funary(DXOP_Round_ni, f(x, in, 0)));
        return true;
    case OP_V_EXP_F32:
        vfloat(x, in, x.funary(DXOP_Exp, f(x, in, 0)));
        return true;
    case OP_V_LOG_F32:
        vfloat(x, in, x.funary(DXOP_Log, f(x, in, 0)));
        return true;
    case OP_V_RCP_F32:
    case OP_V_RCP_IFLAG_F32:
        vfloat(x, in, x.fdiv(x.kf(1.0f), f(x, in, 0))); // rcp() as DXC lowers it
        return true;
    case OP_V_RSQ_F32:
        vfloat(x, in, x.funary(DXOP_Rsqrt, f(x, in, 0)));
        return true;
    case OP_V_LOG_CLAMP_F32:
        vfloat(x, in, finite(x, x.funary(DXOP_Log, f(x, in, 0))));
        return true;
    case OP_V_RCP_CLAMP_F32:
        vfloat(x, in, finite(x, x.fdiv(x.kf(1.0f), f(x, in, 0))));
        return true;
    case OP_V_RSQ_CLAMP_F32:
        vfloat(x, in, finite(x, x.funary(DXOP_Rsqrt, f(x, in, 0))));
        return true;
    case OP_V_SQRT_F32:
        vfloat(x, in, x.funary(DXOP_Sqrt, f(x, in, 0)));
        return true;
    case OP_V_SIN_F32:
        vfloat(x, in, sin_rev(x, DXOP_Sin, f(x, in, 0)));
        return true;
    case OP_V_COS_F32:
        vfloat(x, in, sin_rev(x, DXOP_Cos, f(x, in, 0)));
        return true;
    case OP_V_LDEXP_F32:
        vfloat(x, in, ldexp_f32(x, f(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_FREXP_MANT_F32:
        vfloat(x, in, frexp_mant(x, f(x, in, 0)));
        return true;
    case OP_V_FREXP_EXP_I32_F32:
        vwrite(x, in, frexp_exp(x, f(x, in, 0)));
        return true;
    case OP_V_DIV_SCALE_F32:
        // Division is done exactly in DIV_FIXUP; scaling is the identity and never flags.
        vwrite(x, in, u(x, in, 0));
        write_lane_mask(x, in.dst[1], x.k(0));
        return true;
    case OP_V_DIV_FIXUP_F32:
        vfloat(x, in, x.fdiv(f(x, in, 2), f(x, in, 1)));
        return true;
    case OP_V_CUBEID_F32:
    case OP_V_CUBESC_F32:
    case OP_V_CUBETC_F32:
    case OP_V_CUBEMA_F32: {
        static const CubeFn k_fn[4] = {CUBE_ID, CUBE_SC, CUBE_TC, CUBE_MA};
        vfloat(x, in, cube(x, k_fn[in.op - OP_V_CUBEID_F32], f(x, in, 0), f(x, in, 1), f(x, in, 2)));
        return true;
    }
    // Conversions.
    case OP_V_CVT_F32_I32:
        vfloat(x, in, sitofp(x, u(x, in, 0)));
        return true;
    case OP_V_CVT_F32_U32:
        vfloat(x, in, uitofp(x, u(x, in, 0)));
        return true;
    case OP_V_CVT_U32_F32:
        vwrite(x, in, ti_f32_to_u32(x, f(x, in, 0)));
        return true;
    case OP_V_CVT_I32_F32:
        vwrite(x, in, ti_f32_to_i32(x, f(x, in, 0)));
        return true;
    case OP_V_CVT_RPI_I32_F32:
        vwrite(x, in, ti_f32_to_i32(x, x.funary(DXOP_Round_ni, x.fadd(f(x, in, 0), x.kf(0.5f)))));
        return true;
    case OP_V_CVT_FLR_I32_F32:
        vwrite(x, in, ti_f32_to_i32(x, x.funary(DXOP_Round_ni, f(x, in, 0))));
        return true;
    case OP_V_CVT_F16_F32:
        vhalf(x, in, f(x, in, 0));
        return true;
    case OP_V_CVT_F32_F16:
        vfloat(x, in, h(x, in, 0));
        return true;
    case OP_V_CVT_F32_F64:
        if (in.has_dpp || in.has_sdwa || in.omod || in.clamp || in.op_sel) {
            translator_fail(t, "%s with unsupported modifiers", rdna_op_name(in.op));
            return false;
        }
        vwrite(x, in, narrow_f64(x, in));
        return true;
    case OP_V_ADD_F64:
    case OP_V_MUL_F64:
    case OP_V_CVT_F64_F32:
    case OP_V_CVT_F64_U32:
    case OP_V_CVT_U32_F64: {
        // The desktop's doubles round to nearest even (MODE's double rounding isn't followed).
        if (in.has_dpp || in.has_sdwa || in.omod || in.clamp || in.op_sel) {
            translator_fail(t, "%s with unsupported modifiers", rdna_op_name(in.op));
            return false;
        }
        if (in.op == OP_V_CVT_F64_F32) {
            write_f64(x, in, ir_cast(x.m, IR_FPEXT, IR_F64, f(x, in, 0)));
        } else if (in.op == OP_V_CVT_F64_U32) {
            write_f64(x, in, ir_cast(x.m, IR_UITOFP, IR_F64, u(x, in, 0)));
        } else if (in.op == OP_V_CVT_U32_F64) {
            // Clamped to what the integer holds, NaN to 0, as for 32-bit floats.
            IrVal v = f64_source(x, in, 0), zero = ir_const_f64(x.m, 0);
            v = x.sel(x.fcmp(IR_FCMP_OGT, v, zero), v, zero);
            vwrite(x, in,
                   x.sel(x.fcmp(IR_FCMP_OGE, v, ir_const_f64(x.m, 0x41F0000000000000ull)), // 2^32
                         x.k(0xFFFFFFFFu), ir_cast(x.m, IR_FPTOUI, IR_I32, v)));
        } else {
            IrVal a = f64_source(x, in, 0), b = f64_source(x, in, 1);
            write_f64(x, in, in.op == OP_V_ADD_F64 ? x.fadd(a, b) : x.fmul(a, b));
        }
        return true;
    }
    case OP_V_CVT_PKRTZ_F16_F32:
        // Always toward zero, whatever MODE says.
        vwrite(x, in, x.bor(ti_f16_bits(x, f(x, in, 0), true), x.shli(ti_f16_bits(x, f(x, in, 1), true), 16u)));
        return true;
    case OP_V_CVT_F32_UBYTE0:
    case OP_V_CVT_F32_UBYTE1:
    case OP_V_CVT_F32_UBYTE2:
    case OP_V_CVT_F32_UBYTE3:
        vfloat(x, in,
               uitofp(x, x.band(x.lshri(u(x, in, 0), 8 * (u32)(in.op - OP_V_CVT_F32_UBYTE0)), x.k(0xFFu))));
        return true;
    case OP_V_CVT_PKNORM_I16_F32: {
        IrVal lo =
            ir_cast(x.m, IR_FPTOSI, IR_I32,
                    x.funary(DXOP_Round_ne, x.fmul(fclamp(x, f(x, in, 0), -1.0f, 1.0f), x.kf(32767.0f))));
        IrVal hi =
            ir_cast(x.m, IR_FPTOSI, IR_I32,
                    x.funary(DXOP_Round_ne, x.fmul(fclamp(x, f(x, in, 1), -1.0f, 1.0f), x.kf(32767.0f))));
        vwrite(x, in, x.bor(x.band(lo, x.k(0xFFFFu)), x.shli(hi, 16u)));
        return true;
    }
    case OP_V_CVT_PKNORM_U16_F32: {
        IrVal lo = ir_cast(x.m, IR_FPTOUI, IR_I32,
                           x.funary(DXOP_Round_ne, x.fmul(x.saturate(f(x, in, 0)), x.kf(65535.0f))));
        IrVal hi = ir_cast(x.m, IR_FPTOUI, IR_I32,
                           x.funary(DXOP_Round_ne, x.fmul(x.saturate(f(x, in, 1)), x.kf(65535.0f))));
        vwrite(x, in, x.bor(lo, x.shli(hi, 16u)));
        return true;
    }
    case OP_V_CVT_PK_U16_U32:
        vwrite(x, in,
               x.bor(x.umin(u(x, in, 0), x.k(0xFFFFu)), x.shli(x.umin(u(x, in, 1), x.k(0xFFFFu)), 16u)));
        return true;
    case OP_V_CVT_PK_I16_I32: {
        IrVal lo = iclamp(x, u(x, in, 0), x.k((u32)-32768), x.k(32767));
        IrVal hi = iclamp(x, u(x, in, 1), x.k((u32)-32768), x.k(32767));
        vwrite(x, in, x.bor(x.band(lo, x.k(0xFFFFu)), x.shli(hi, 16u)));
        return true;
    }
    case OP_V_CVT_PK_U8_F32: {
        IrVal byte = x.mul(x.band(u(x, in, 1), x.k(3)), x.k(8));
        IrVal v = f32_to_u8(x, in);
        vwrite(x, in, x.bor(x.band(u(x, in, 2), x.bnot(x.shl(x.k(0xFFu), byte))), x.shl(v, byte)));
        return true;
    }
    // Integer arithmetic.
    case OP_V_ADD_NC_U32:
    case OP_V_ADD_NC_I32:
        vwrite(x, in, x.add(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_SUB_NC_U32:
    case OP_V_SUB_NC_I32:
        vwrite(x, in, x.sub(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_SUBREV_NC_U32:
        vwrite(x, in, x.sub(u(x, in, 1), u(x, in, 0)));
        return true;
    case OP_V_ADD3_U32:
        vwrite(x, in, x.add(x.add(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_XAD_U32:
        vwrite(x, in, x.add(x.bxor(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_LSHL_ADD_U32:
        vwrite(x, in, x.add(x.shl(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_ADD_LSHL_U32:
        vwrite(x, in, x.shl(x.add(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_LSHL_OR_B32:
        vwrite(x, in, x.bor(x.shl(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_AND_OR_B32:
        vwrite(x, in, x.bor(x.band(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_OR3_B32:
        vwrite(x, in, x.bor(x.bor(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_XOR3_B32:
        vwrite(x, in, x.bxor(x.bxor(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_MUL_U32_U24:
        vwrite(x, in, x.mul(x.band(u(x, in, 0), x.k(0xFFFFFFu)), x.band(u(x, in, 1), x.k(0xFFFFFFu))));
        return true;
    case OP_V_MUL_I32_I24:
        vwrite(x, in, x.mul(x.ashri(x.shli(u(x, in, 0), 8u), 8u), x.ashri(x.shli(u(x, in, 1), 8u), 8u)));
        return true;
    case OP_V_MUL_HI_U32_U24:
        vwrite(x, in,
               x.hi32(x.mul(x.zext(x.band(u(x, in, 0), x.k(0xFFFFFFu)), IR_I64),
                            x.zext(x.band(u(x, in, 1), x.k(0xFFFFFFu)), IR_I64))));
        return true;
    case OP_V_MAD_U32_U24:
        vwrite(x, in,
               x.add(x.mul(x.band(u(x, in, 0), x.k(0xFFFFFFu)), x.band(u(x, in, 1), x.k(0xFFFFFFu))),
                     u(x, in, 2)));
        return true;
    case OP_V_MAD_I32_I24:
        vwrite(x, in,
               x.add(x.mul(x.ashri(x.shli(u(x, in, 0), 8u), 8u), x.ashri(x.shli(u(x, in, 1), 8u), 8u)),
                     u(x, in, 2)));
        return true;
    case OP_V_MAD_U32_U16: {
        IrVal a = u16_src(x, in, 0, false), b = u16_src(x, in, 1, false), c = u(x, in, 2);
        if (in.clamp) {
            IrVal w = x.add(x.mul(x.zext(a, IR_I64), x.zext(b, IR_I64)), x.zext(c, IR_I64));
            vwrite(x, in, x.trunc(x.umin(w, x.k64(0xFFFFFFFFull))));
        } else {
            vwrite(x, in, x.add(x.mul(a, b), c));
        }
        return true;
    }
    case OP_V_MAD_I32_I16: {
        IrVal a = u16_src(x, in, 0, true), b = u16_src(x, in, 1, true), c = u(x, in, 2);
        if (in.clamp) {
            IrVal w = x.add(x.mul(x.sext(a, IR_I64), x.sext(b, IR_I64)), x.sext(c, IR_I64));
            vwrite(x, in, x.trunc(iclamp(x, w, x.k64(0xFFFFFFFF80000000ull), x.k64(0x7FFFFFFFull))));
        } else {
            vwrite(x, in, x.add(x.mul(a, b), c));
        }
        return true;
    }
    case OP_V_MAD_U16: {
        IrVal r = x.add(x.mul(u16_src(x, in, 0, false), u16_src(x, in, 1, false)), u16_src(x, in, 2, false));
        vhalf_u16(x, in, in.clamp ? x.umin(r, x.k(0xFFFFu)) : r);
        return true;
    }
    case OP_V_MAD_I16: {
        IrVal r = x.add(x.mul(u16_src(x, in, 0, true), u16_src(x, in, 1, true)), u16_src(x, in, 2, true));
        vhalf_u16(x, in, in.clamp ? iclamp(x, r, x.k((u32)-32768), x.k(32767)) : r);
        return true;
    }
    case OP_V_MUL_LO_U32:
        vwrite(x, in, x.mul(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_MUL_HI_U32:
        vwrite(x, in, x.hi32(x.mul(x.zext(u(x, in, 0), IR_I64), x.zext(u(x, in, 1), IR_I64))));
        return true;
    case OP_V_MUL_HI_I32:
        vwrite(x, in, x.hi32(x.mul(x.sext(u(x, in, 0), IR_I64), x.sext(u(x, in, 1), IR_I64))));
        return true;
    case OP_V_MIN_I32:
        vwrite(x, in, x.imin(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_MAX_I32:
        vwrite(x, in, x.imax(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_MIN_U32:
        vwrite(x, in, x.umin(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_MAX_U32:
        vwrite(x, in, x.umax(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_MIN3_I32:
        vwrite(x, in, x.imin(x.imin(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_MAX3_I32:
        vwrite(x, in, x.imax(x.imax(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_MIN3_U32:
        vwrite(x, in, x.umin(x.umin(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_MAX3_U32:
        vwrite(x, in, x.umax(x.umax(u(x, in, 0), u(x, in, 1)), u(x, in, 2)));
        return true;
    case OP_V_MED3_I32:
        vwrite(x, in, med3_i32(x, u(x, in, 0), u(x, in, 1), u(x, in, 2)));
        return true;
    case OP_V_MED3_U32:
        vwrite(x, in, med3_u32(x, u(x, in, 0), u(x, in, 1), u(x, in, 2)));
        return true;
    // Bits.
    case OP_V_AND_B32:
        vwrite(x, in, x.band(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_OR_B32:
        vwrite(x, in, x.bor(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_XOR_B32:
        vwrite(x, in, x.bxor(u(x, in, 0), u(x, in, 1)));
        return true;
    case OP_V_XNOR_B32:
        vwrite(x, in, x.bnot(x.bxor(u(x, in, 0), u(x, in, 1))));
        return true;
    case OP_V_NOT_B32:
        vwrite(x, in, x.bnot(u(x, in, 0)));
        return true;
    case OP_V_BFREV_B32:
        vwrite(x, in, x.dx(DXOP_Bfrev, IR_I32, u(x, in, 0)));
        return true;
    case OP_V_FFBH_U32:
        vwrite(x, in, ffbh_u32(x, u(x, in, 0)));
        return true;
    case OP_V_FFBL_B32:
        vwrite(x, in, firstbitlow(x, u(x, in, 0)));
        return true;
    case OP_V_FFBH_I32:
        vwrite(x, in, ffbh_i32(x, u(x, in, 0)));
        return true;
    case OP_V_BCNT_U32_B32:
        vwrite(x, in, x.add(countbits(x, u(x, in, 0)), u(x, in, 1)));
        return true;
    case OP_V_LSHRREV_B32:
        vwrite(x, in, x.lshr(u(x, in, 1), u(x, in, 0)));
        return true;
    case OP_V_ASHRREV_I32:
        vwrite(x, in, x.ashr(u(x, in, 1), u(x, in, 0)));
        return true;
    case OP_V_LSHLREV_B32:
        vwrite(x, in, x.shl(u(x, in, 1), u(x, in, 0)));
        return true;
    case OP_V_BFE_U32:
    case OP_V_BFE_I32: {
        IrVal v = u(x, in, 0), o = u(x, in, 1), w = u(x, in, 2);
        // Vector widths/offsets use the low five bits, exactly like DXIL BFE.
        // Leave constant-width paths to existing folding and keep scalar semantics separate.
        u64 constant_width, constant_source, constant_offset;
        bool sign = in.op == OP_V_BFE_I32;
        // Keep the arithmetic form when the shifted source can fold; an opaque BFE can
        // otherwise keep entire data-dependent paths alive even if every field is zero.
        bool constant_value = ir_const_value(x.m, v, &constant_source);
        bool folded_shift = constant_value && ((u32)constant_source == 0 || ir_const_value(x.m, o, &constant_offset));
        IrVal field = !folded_shift && !ir_const_value(x.m, w, &constant_width)
                          ? x.dx(sign ? DXOP_Ibfe : DXOP_Ubfe, IR_I32, w, o, v)
                          : (sign ? bfe_i32(x, v, o, w) : bfe_u32(x, v, o, w));
        vwrite(x, in, field);
        return true;
    }
    case OP_V_BFI_B32: {
        IrVal a = u(x, in, 0);
        vwrite(x, in, x.bor(x.band(a, u(x, in, 1)), x.band(x.bnot(a), u(x, in, 2))));
        return true;
    }
    case OP_V_BFM_B32:
        vwrite(x, in, x.shl(x.sub(x.shl(x.k(1), u(x, in, 0)), x.k(1)), u(x, in, 1)));
        return true;
    case OP_V_ALIGNBIT_B32:
        vwrite(x, in, x.trunc(x.lshr(x.wide(u(x, in, 1), u(x, in, 0)), x.band(u(x, in, 2), x.k(31)))));
        return true;
    case OP_V_ALIGNBYTE_B32:
        vwrite(x, in,
               x.trunc(x.lshr(x.wide(u(x, in, 1), u(x, in, 0)), x.mul(x.band(u(x, in, 2), x.k(3)), x.k(8)))));
        return true;
    case OP_V_PERM_B32:
        vwrite(x, in, perm_b32(x, u(x, in, 0), u(x, in, 1), u(x, in, 2)));
        return true;
    case OP_V_LSHLREV_B64:
    case OP_V_LSHRREV_B64:
    case OP_V_ASHRREV_I64: {
        IrVal v = x.wide(ti_src_u32(x, in, 1, TYPE_64, 0), ti_src_u32(x, in, 1, TYPE_64, 1));
        IrVal s = u(x, in, 0);
        IrVal r = in.op == OP_V_LSHLREV_B64   ? x.shl(v, s)
                  : in.op == OP_V_LSHRREV_B64 ? x.lshr(v, s)
                                              : x.ashr(v, s);
        ti_write_vgpr(x, in, in.dst[0].reg, x.trunc(r));
        ti_write_vgpr(x, in, in.dst[0].reg + 1, x.hi32(r));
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
        IrVal a = x.zext(u(x, in, rev ? 1 : 0), IR_I64);
        IrVal b = x.zext(u(x, in, rev ? 0 : 1), IR_I64);
        IrVal c = carry_in ? x.zext(ir_simplify_under(x.m, lane_bit(x, in, 2), lanes_enabled(x), true), IR_I64)
                           : x.k64(0);
        IrVal w = sub || rev ? x.sub(x.sub(a, b), c) : x.add(x.add(a, b), c);
        // Lanes DPP leaves unwritten produce no carry either.
        IrVal carry = x.mask_of(x.land(lanes_enabled(x), x.nonzero(ir_binop(x.m, IR_LSHR, w, x.k64(32)))));
        ti_write_vgpr(x, in, in.dst[0].reg, x.trunc(w));
        RdnaOperand carry_dst = in.dst[1];
        if (carry_dst.kind == OPND_NONE)
            carry_dst = in.dst[0], carry_dst.kind = OPND_SPECIAL, carry_dst.reg = SRC_VCC_LO;
        write_lane_mask(x, carry_dst, carry);
        return true;
    }
    case OP_V_MAD_U64_U32: {
        IrVal addend = x.wide(ti_src_u32(x, in, 2, TYPE_64, 0), ti_src_u32(x, in, 2, TYPE_64, 1));
        IrVal w = x.add(x.mul(x.zext(u(x, in, 0), IR_I64), x.zext(u(x, in, 1), IR_I64)), addend);
        ti_write_vgpr(x, in, in.dst[0].reg, x.trunc(w));
        ti_write_vgpr(x, in, in.dst[0].reg + 1, x.hi32(w));
        write_lane_mask(x, in.dst[1], x.icmp(IR_ICMP_ULT, w, addend)); // the 64-bit add's carry
        return true;
    }
    // 16-bit floats.
    case OP_V_ADD_F16:
    case OP_V_SUB_F16:
    case OP_V_SUBREV_F16:
    case OP_V_MUL_F16: {
        u32 i0 = in.op == OP_V_SUBREV_F16 ? 1u : 0u, i1 = 1u - i0;
        IrBinOp op = in.op == OP_V_ADD_F16 ? IR_FADD : in.op == OP_V_MUL_F16 ? IR_FMUL : IR_FSUB;
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, ir_binop(x.m, op, h16(x, in, i0), h16(x, in, i1)));
        else
            vhalf(x, in, ir_binop(x.m, op, h(x, in, i0), h(x, in, i1)));
        return true;
    }
    case OP_V_MAX_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, min_max16(x, true, h16(x, in, 0), h16(x, in, 1)));
        else
            vhalf(x, in, min_max(x, true, h(x, in, 0), h(x, in, 1)));
        return true;
    case OP_V_MIN_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, min_max16(x, false, h16(x, in, 0), h16(x, in, 1)));
        else
            vhalf(x, in, min_max(x, false, h(x, in, 0), h(x, in, 1)));
        return true;
    case OP_V_FMA_F16:
    case OP_V_FMAC_F16: {
        bool f16 = native_f16_rne(x) && !in.omod;
        IrVal c;
        if (in.op == OP_V_FMA_F16) {
            c = f16 ? h16(x, in, 2) : h(x, in, 2);
        } else {
            IrVal d = dst_value(x, in);
            IrVal half_d = (in.op_sel & 8) ? x.lshri(d, 16u) : d; // the half op_sel bit 3 names
            c = f16 ? u32_lo_to_f16(x, half_d) : x.f16tof32(half_d);
        }
        if (f16)
            vhalf16(x, in, x.dx(DXOP_FMad, IR_F16, h16(x, in, 0), h16(x, in, 1), c));
        else
            vhalf(x, in, x.fmad(h(x, in, 0), h(x, in, 1), c));
        return true;
    }
    case OP_V_CVT_F16_U16:
    case OP_V_CVT_F16_I16: {
        const bool sign = in.op == OP_V_CVT_F16_I16;
        IrVal v = u(x, in, 0);
        v = sign ? x.ashri(x.shli(v, 16u), 16u) : x.band(v, x.k(0xFFFFu));
        IrVal f32val = sign ? sitofp(x, v) : uitofp(x, v);
        u64 mode;
        if (!in.clamp && !in.omod && ir_const_value(x.m, read_float_mode(x), &mode) && !(mode & 12u)) {
            // Every nonzero i16/u16 is a normal binary16 magnitude or overflows.
            // Values up to 2^11 fit exactly; RTZ and RNE coincide (no denorm or overflow).
            u64 small;
            IrVal exact = x.icmp(IR_ICMP_ULE, v, x.k(2048));
            if (ir_const_value(x.m, exact, &small) && small) {
                vwrite_half(x, in, x.f32tof16(f32val));
                return true;
            }
            IrVal raw = x.as_u(f32val);
            IrVal mag = sign ? x.band(raw, x.k(0x7FFFFFFFu)) : raw;
            // Rebasing 0 maps to 0; all other source integers are >=1 in magnitude.
            IrVal rebased = x.sub(x.umax(mag, x.k(0x38000000u)), x.k(0x38000000u));
            IrVal odd = x.band(x.lshri(rebased, 13u), x.k(1));
            IrVal rounded = x.lshri(x.add(x.add(rebased, x.k(0xFFFu)), odd), 13u);
            // At 65520..65535 rounding produces the infinity encoding directly.
            if (sign) rounded = x.bor(rounded, x.band(x.lshri(raw, 16u), x.k(0x8000u)));
            vwrite_half(x, in, rounded);
            return true;
        }
        vhalf(x, in, f32val);
        return true;
    }
    case OP_V_CVT_U16_F16:
        vhalf_u16(x, in, x.umin(ti_f32_to_u32(x, h(x, in, 0)), x.k(0xFFFFu)));
        return true;
    case OP_V_CVT_I16_F16:
        vhalf_u16(x, in, iclamp(x, ti_f32_to_i32(x, h(x, in, 0)), x.k((u32)-32768), x.k(32767)));
        return true;
    case OP_V_CVT_NORM_I16_F16:
    case OP_V_CVT_NORM_U16_F16:
        if (in.clamp || in.omod || in.op_sel) {
            translator_fail(t, "%s with output modifiers or OPSEL", rdna_op_name(in.op));
            return false;
        }
        vwrite(x, in, norm_f16(x, h_bits(x, in, 0), in.op == OP_V_CVT_NORM_I16_F16));
        return true;
    case OP_V_RCP_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, ir_binop(x.m, IR_FDIV, ir_const_f16(x.m, 0x3C00u), h16(x, in, 0)));
        else
            vhalf(x, in, x.fdiv(x.kf(1.0f), h(x, in, 0)));
        return true;
    case OP_V_SQRT_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, x.dx(DXOP_Sqrt, IR_F16, h16(x, in, 0)));
        else
            vhalf(x, in, x.funary(DXOP_Sqrt, h(x, in, 0)));
        return true;
    case OP_V_RSQ_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, x.dx(DXOP_Rsqrt, IR_F16, h16(x, in, 0)));
        else
            vhalf(x, in, x.funary(DXOP_Rsqrt, h(x, in, 0)));
        return true;
    case OP_V_EXP_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, x.dx(DXOP_Exp, IR_F16, h16(x, in, 0)));
        else
            vhalf(x, in, x.funary(DXOP_Exp, h(x, in, 0)));
        return true;
    case OP_V_LOG_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, x.dx(DXOP_Log, IR_F16, h16(x, in, 0)));
        else
            vhalf(x, in, x.funary(DXOP_Log, h(x, in, 0)));
        return true;
    case OP_V_FRACT_F16:
        // The f32 result is rounded to a half: the largest half under 1.0 is 1 - 2^-11.
        vhalf(x, in, fract(x, h(x, in, 0), 1.0f - 1.0f / 4096.0f, 1.0f - 1.0f / 2048.0f));
        return true;
    case OP_V_FLOOR_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, x.dx(DXOP_Round_ni, IR_F16, h16(x, in, 0)));
        else
            vhalf(x, in, x.funary(DXOP_Round_ni, h(x, in, 0)));
        return true;
    case OP_V_CEIL_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, x.dx(DXOP_Round_pi, IR_F16, h16(x, in, 0)));
        else
            vhalf(x, in, x.funary(DXOP_Round_pi, h(x, in, 0)));
        return true;
    case OP_V_TRUNC_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, x.dx(DXOP_Round_z, IR_F16, h16(x, in, 0)));
        else
            vhalf(x, in, x.funary(DXOP_Round_z, h(x, in, 0)));
        return true;
    case OP_V_RNDNE_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, x.dx(DXOP_Round_ne, IR_F16, h16(x, in, 0)));
        else
            vhalf(x, in, x.funary(DXOP_Round_ne, h(x, in, 0)));
        return true;
    case OP_V_SIN_F16:
        vhalf(x, in, sin_rev(x, DXOP_Sin, h(x, in, 0)));
        return true;
    case OP_V_COS_F16:
        vhalf(x, in, sin_rev(x, DXOP_Cos, h(x, in, 0)));
        return true;
    case OP_V_MIN3_F16:
        if (native_f16_rne(x) && !in.omod) {
            IrVal a = h16(x, in, 0), b = h16(x, in, 1), c = h16(x, in, 2);
            vhalf16(x, in, x.dx(DXOP_FMin, IR_F16, x.dx(DXOP_FMin, IR_F16, a, b), c));
        } else {
            vhalf(x, in, x.fmin(x.fmin(h(x, in, 0), h(x, in, 1)), h(x, in, 2)));
        }
        return true;
    case OP_V_MAX3_F16:
        if (native_f16_rne(x) && !in.omod) {
            IrVal a = h16(x, in, 0), b = h16(x, in, 1), c = h16(x, in, 2);
            vhalf16(x, in, x.dx(DXOP_FMax, IR_F16, x.dx(DXOP_FMax, IR_F16, a, b), c));
        } else {
            vhalf(x, in, x.fmax(x.fmax(h(x, in, 0), h(x, in, 1)), h(x, in, 2)));
        }
        return true;
    case OP_V_MED3_F16:
        if (native_f16_rne(x) && !in.omod)
            vhalf16(x, in, med3_f16(x, h16(x, in, 0), h16(x, in, 1), h16(x, in, 2)));
        else
            vhalf(x, in, med3_f32(x, h(x, in, 0), h(x, in, 1), h(x, in, 2)));
        return true;
    case OP_V_MIN3_I16:
    case OP_V_MAX3_I16:
    case OP_V_MED3_I16:
    case OP_V_MIN3_U16:
    case OP_V_MAX3_U16:
    case OP_V_MED3_U16: {
        // Sign or zero extended to 32 bits, where the order is the same.
        bool is_signed = in.op == OP_V_MIN3_I16 || in.op == OP_V_MAX3_I16 || in.op == OP_V_MED3_I16;
        IrVal a = u16_src(x, in, 0, is_signed), b = u16_src(x, in, 1, is_signed),
              c = u16_src(x, in, 2, is_signed);
        IrVal r;
        if (in.op == OP_V_MIN3_I16 || in.op == OP_V_MIN3_U16)
            r = is_signed ? x.imin(x.imin(a, b), c) : x.umin(x.umin(a, b), c);
        else if (in.op == OP_V_MAX3_I16 || in.op == OP_V_MAX3_U16)
            r = is_signed ? x.imax(x.imax(a, b), c) : x.umax(x.umax(a, b), c);
        else
            r = is_signed ? med3_i32(x, a, b, c) : med3_u32(x, a, b, c);
        vhalf_u16(x, in, r);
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
        IrVal a = u16_src(x, in, 0, is_signed && in.op != OP_V_ASHRREV_I16);
        IrVal b = u16_src(x, in, 1, is_signed);
        IrVal r;
        switch (in.op) {
        case OP_V_ADD_NC_U16:
        case OP_V_ADD_NC_I16:
            r = x.add(a, b);
            break;
        case OP_V_SUB_NC_U16:
        case OP_V_SUB_NC_I16:
            r = x.sub(a, b);
            break;
        case OP_V_MUL_LO_U16:
            r = x.mul(a, b);
            break;
        case OP_V_MAX_U16:
        case OP_V_MAX_I16:
            r = is_signed ? x.imax(a, b) : x.umax(a, b);
            break;
        case OP_V_MIN_U16:
        case OP_V_MIN_I16:
            r = is_signed ? x.imin(a, b) : x.umin(a, b);
            break;
        case OP_V_LSHLREV_B16:
            r = x.shl(b, x.band(a, x.k(15)));
            break;
        case OP_V_LSHRREV_B16:
            r = x.lshr(b, x.band(a, x.k(15)));
            break;
        default:
            r = x.ashr(b, x.band(a, x.k(15)));
            break;
        }
        if (in.clamp) {
            // Saturate to the result type's range (min, max and shifts cannot leave it).
            if (in.op == OP_V_ADD_NC_I16 || in.op == OP_V_SUB_NC_I16)
                r = iclamp(x, r, x.k((u32)-32768), x.k(32767));
            else if (in.op == OP_V_ADD_NC_U16 || in.op == OP_V_MUL_LO_U16)
                r = x.umin(r, x.k(0xFFFFu));
            else if (in.op == OP_V_SUB_NC_U16)
                r = x.imax(x.sub(a, b), x.k(0));
        }
        vhalf_u16(x, in, r);
        return true;
    }
    case OP_V_PERMLANE16_B32:
    case OP_V_PERMLANEX16_B32: {
        bool x16 = in.op == OP_V_PERMLANEX16_B32;
        bool fi = (in.op_sel & 1) != 0;
        bool bc = (in.op_sel & 2) != 0;
        // The lane select is {S2, S1}: S1 holds the nibbles of lanes 0-7 of each row, S2 those of 8-15.
        IrVal l = x.lane;
        IrVal idx = x.band(l, x.k(15));
        IrVal m = x.sel(x.icmp(IR_ICMP_ULT, idx, x.k(8)), u(x, in, 1), u(x, in, 2));
        IrVal row = x.band(l, x.k(~15u));
        IrVal sl = x.bor(x16 ? x.bxor(row, x.k(16)) : row,
                         x.band(x.lshr(m, x.mul(x.band(idx, x.k(7)), x.k(4))), x.k(15)));
        IrVal r;
        if (fi) {
            r = ti_read_lane(x, u(x, in, 0), sl);
        } else {
            // Both reads run in every lane: a lane may only be read while it takes part in the read.
            IrVal v = ti_read_lane(x, u(x, in, 0), sl);
            IrVal active = x.nonzero(ti_read_lane(x, x.bool32(ti_exec_cond(x)), sl));
            r = x.sel(active, v, bc ? x.k(0) : ti_vgpr(x, in.dst[0].reg));
        }
        vwrite(x, in, r);
        return true;
    }
    case OP_V_PACK_B32_F16:
        // OMOD is ignored for B32 results. CLAMP and destination OPSEL are unspecified for this pack.
        if (in.clamp || (in.op_sel & 8)) {
            translator_fail(t, "%s with CLAMP or destination OPSEL", rdna_op_name(in.op));
            return false;
        }
        vwrite(x, in, x.bor(h_bits(x, in, 0), x.shli(h_bits(x, in, 1), 16u)));
        return true;
    case OP_V_PK_FMAC_F16: {
        IrVal a = pk_f16_pair(x, in, 0), b = pk_f16_pair(x, in, 1), d = dst_value(x, in);
        bool f16 = native_f16_rne(x);
        IrVal r[2];
        for (u32 hi = 0; hi < 2; hi++) {
            IrVal la = hi ? x.lshri(a, 16u) : a;
            IrVal lb = hi ? x.lshri(b, 16u) : b;
            IrVal ld = hi ? x.lshri(d, 16u) : d;
            r[hi] = f16 ? f16_to_u32_lo(x, x.dx(DXOP_FMad, IR_F16, u32_lo_to_f16(x, la), u32_lo_to_f16(x, lb),
                                                u32_lo_to_f16(x, ld)))
                        : ti_f16_narrow(x, x.fmad(x.f16tof32(la), x.f16tof32(lb), x.f16tof32(ld)));
        }
        vwrite(x, in, x.bor(r[0], x.shli(r[1], 16u)));
        return true;
    }
    case OP_V_SWAP_B32: {
        // `if (EXEC) swap`, the registers as they are (both written directly, as the HLSL does).
        IrVar va = x.vgpr_var[in.dst[0].reg & 255][t.lanes == 2 ? t.half : 0];
        IrVar vb = x.vgpr_var[in.src[0].reg & 255][t.lanes == 2 ? t.half : 0];
        IrVal a = ir_var_read(x.m, va), b = ir_var_read(x.m, vb);
        IrVal exec = ti_exec_cond(x);
        ir_var_write(x.m, va, x.sel(exec, b, a));
        ir_var_write(x.m, vb, x.sel(exec, a, b));
        return true;
    }
    default:
        break;
    }
    translator_fail(t, "unsupported %s", rdna_op_name(in.op));
    return false;
}

// --- VOP3P: packed 16-bit math and mixed precision FMA -----------------------------------------------

static IrVal mix_source(IrTranslator& x, const RdnaInst& in, u32 i) {
    // op_sel_hi set: a half from the op_sel-selected half; clear: a full float.
    bool half = (in.op_sel_hi >> i) & 1;
    IrVal bits = ti_src_u32(x, in, i, half ? TYPE_16 : TYPE_32);
    IrVal v = !half ? x.as_f(bits) : x.f16tof32((in.op_sel >> i) & 1 ? x.lshri(bits, 16u) : bits);
    if ((in.neg_hi >> i) & 1)
        v = x.fabs(v); // for mix instructions, neg_hi is abs
    if (in.src[i].neg)
        v = x.fneg(v);
    return v;
}

static IrVal packed_half(IrTranslator& x, const RdnaInst& in, u32 i, bool high) {
    IrVal bits = ti_src_u32(x, in, i, TYPE_16);
    bool sel = high ? (in.op_sel_hi >> i) & 1 : (in.op_sel >> i) & 1;
    IrVal v = x.f16tof32(sel ? x.lshri(bits, 16u) : bits);
    bool neg = high ? (in.neg_hi >> i) & 1 : in.src[i].neg;
    return neg ? x.fneg(v) : v;
}

static IrVal packed_u16(IrTranslator& x, const RdnaInst& in, u32 i, bool high, bool is_signed) {
    IrVal bits = ti_src_u32(x, in, i, TYPE_16);
    bool sel = high ? (in.op_sel_hi >> i) & 1 : (in.op_sel >> i) & 1;
    IrVal lo = sel ? x.lshri(bits, 16u) : x.band(bits, x.k(0xFFFFu));
    return is_signed ? x.ashri(x.shli(lo, 16u), 16u) : lo;
}

static bool emit_vop3p(IrTranslator& x, const RdnaInst& in) {
    switch (in.op) {
    case OP_V_FMA_MIX_F32:
        vfloat(x, in, x.fmad(mix_source(x, in, 0), mix_source(x, in, 1), mix_source(x, in, 2)));
        return true;
    case OP_V_FMA_MIXLO_F16:
    case OP_V_FMA_MIXHI_F16: {
        IrVal v = x.fmad(mix_source(x, in, 0), mix_source(x, in, 1), mix_source(x, in, 2));
        if (in.clamp)
            v = x.saturate(v);
        IrVal dst = dst_value(x, in);
        if (in.op == OP_V_FMA_MIXLO_F16)
            vwrite(x, in, x.bor(x.band(dst, x.k(0xFFFF0000u)), ti_f16_narrow(x, v)));
        else
            vwrite(x, in, x.bor(x.band(dst, x.k(0xFFFFu)), x.shli(ti_f16_narrow(x, v), 16u)));
        return true;
    }
    case OP_V_PK_ADD_F16:
    case OP_V_PK_MUL_F16:
    case OP_V_PK_MAX_F16:
    case OP_V_PK_MIN_F16:
    case OP_V_PK_FMA_F16: {
        bool f16 = native_f16_rne(x);
        IrType ft = f16 ? IR_F16 : IR_F32;
        IrVal r[2];
        for (u32 hi = 0; hi < 2; hi++) {
            IrVal a = f16 ? packed_half16(x, in, 0, hi) : packed_half(x, in, 0, hi);
            IrVal b = f16 ? packed_half16(x, in, 1, hi) : packed_half(x, in, 1, hi);
            switch (in.op) {
            case OP_V_PK_ADD_F16:
                r[hi] = ir_binop(x.m, IR_FADD, a, b);
                break;
            case OP_V_PK_MUL_F16:
                r[hi] = ir_binop(x.m, IR_FMUL, a, b);
                break;
            case OP_V_PK_MAX_F16:
                r[hi] = x.dx(DXOP_FMax, ft, a, b);
                break;
            case OP_V_PK_MIN_F16:
                r[hi] = x.dx(DXOP_FMin, ft, a, b);
                break;
            default:
                r[hi] =
                    x.dx(DXOP_FMad, ft, a, b, f16 ? packed_half16(x, in, 2, hi) : packed_half(x, in, 2, hi));
                break;
            }
            if (in.clamp)
                r[hi] = x.dx(DXOP_Saturate, ft, r[hi]);
            r[hi] = f16 ? f16_to_u32_lo(x, r[hi]) : ti_f16_narrow(x, r[hi]);
        }
        vwrite(x, in, x.bor(r[0], x.shli(r[1], 16u)));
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
        IrVal r[2];
        for (u32 hi = 0; hi < 2; hi++) {
            IrVal a = packed_u16(x, in, 0, hi, is_signed && in.op != OP_V_PK_ASHRREV_I16);
            IrVal b = packed_u16(x, in, 1, hi, is_signed);
            switch (in.op) {
            case OP_V_PK_LSHLREV_B16:
                r[hi] = x.band(x.shl(b, x.band(a, x.k(15))), x.k(0xFFFFu));
                break;
            case OP_V_PK_LSHRREV_B16:
                r[hi] = x.lshr(b, x.band(a, x.k(15)));
                break;
            case OP_V_PK_ASHRREV_I16:
                r[hi] = x.band(x.ashr(b, x.band(a, x.k(15))), x.k(0xFFFFu));
                break;
            case OP_V_PK_ADD_I16:
            case OP_V_PK_ADD_U16:
                r[hi] = x.add(a, b);
                break;
            case OP_V_PK_SUB_I16:
            case OP_V_PK_SUB_U16:
                r[hi] = x.sub(a, b);
                break;
            case OP_V_PK_MUL_LO_U16:
                r[hi] = x.mul(a, b);
                break;
            case OP_V_PK_MAX_I16:
            case OP_V_PK_MAX_U16:
                r[hi] = is_signed ? x.imax(a, b) : x.umax(a, b);
                break;
            case OP_V_PK_MIN_I16:
            case OP_V_PK_MIN_U16:
                r[hi] = is_signed ? x.imin(a, b) : x.umin(a, b);
                break;
            default:
                r[hi] = x.add(x.mul(a, b), packed_u16(x, in, 2, hi, is_signed));
                break;
            }
            if (in.clamp && in.op == OP_V_PK_SUB_U16)
                r[hi] = x.imax(x.sub(a, b), x.k(0)); // the uint difference wraps
            else if (in.clamp && is_signed)
                r[hi] = iclamp(x, r[hi], x.k((u32)-32768), x.k(32767));
            else if (in.clamp)
                r[hi] = x.umin(r[hi], x.k(0xFFFFu));
        }
        vwrite(x, in, x.bor(x.band(r[0], x.k(0xFFFFu)), x.shli(x.band(r[1], x.k(0xFFFFu)), 16u)));
        return true;
    }
    case OP_V_DOT2_F32_F16: {
        IrVal a0 = packed_half(x, in, 0, false), a1 = packed_half(x, in, 0, true);
        IrVal b0 = packed_half(x, in, 1, false), b1 = packed_half(x, in, 1, true);
        vfloat(x, in, x.fadd(x.fadd(x.fmul(a0, b0), x.fmul(a1, b1)), x.as_f(ti_src_u32(x, in, 2))));
        return true;
    }
    default:
        translator_fail(x.t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
}

// --- DPP ---------------------------------------------------------------------------------------------

// Source operand 0 read across lanes (begin_dpp): the lane each one reads, and which lanes write.
static bool begin_dpp(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    IrVal v = ti_vgpr_data(x, in.src[0].reg);
    u32 c = in.dpp.ctrl;
    IrVal l = x.lane;
    IrVal sl = IR_NONE, in_bounds = IR_NONE;
    if (in.dpp.dpp8) {
        u32 packed = 0;
        for (u32 i = 0; i < 8; i++)
            packed |= (u32)(in.dpp.sel8[i] & 7u) << (3 * i);
        sl =
            x.bor(x.band(l, x.k(~7u)), x.band(x.lshr(x.k(packed), x.mul(x.band(l, x.k(7)), x.k(3))), x.k(7)));
    } else if (c <= 0xFF) {
        sl = x.bor(x.band(l, x.k(~3u)), x.band(x.lshr(x.k(c), x.mul(x.band(l, x.k(3)), x.k(2))), x.k(3)));
    } else if (c >= 0x101 && c <= 0x10F) {
        u32 k = c - 0x100;
        in_bounds = x.icmp(IR_ICMP_ULT, x.band(l, x.k(15)), x.k(16u - k));
        sl = x.add(l, x.k(k));
    } else if (c >= 0x111 && c <= 0x11F) {
        u32 k = c - 0x110;
        in_bounds = x.icmp(IR_ICMP_UGE, x.band(l, x.k(15)), x.k(k));
        sl = x.sub(l, x.k(k));
    } else if (c >= 0x121 && c <= 0x12F) {
        u32 k = c - 0x120;
        sl = x.bor(x.band(l, x.k(~15u)), x.band(x.add(l, x.k(16u - k)), x.k(15)));
    } else if (c == 0x140 || c == 0x141) {
        // Mirrors within the row or half-row: lane i reads lane 15 - i (7 - i).
        sl = x.bxor(l, x.k(c == 0x140 ? 15u : 7u));
    } else if (c >= 0x150 && c <= 0x15F) {
        sl = x.bor(x.band(l, x.k(~15u)), x.k(c - 0x150));
    } else if (c >= 0x160 && c <= 0x16F) {
        sl = x.bxor(l, x.k(c - 0x160));
    } else {
        // Includes the wave shifts, rotates and row broadcasts of older generations (not in RDNA 2).
        translator_fail(t, "unsupported DPP ctrl 0x%x on %s", c, rdna_op_name(in.op));
        return false;
    }
    bool always_in_bounds = in_bounds == IR_NONE;
    // Rows are 16 lanes. Without exact lanes a wave64 program on a 32-wide desktop wave has its upper rows in
    // another desktop wave, where they would count as rows 0 and 1: row masks treating the halves
    // differently can't be honored then (the desktop wave size is not known).
    if (!t.exact && !t.wave32 && ((in.dpp.row_mask ^ (in.dpp.row_mask >> 2)) & 3u) != 0) {
        translator_fail(t, "DPP row_mask 0x%x splits wave64 halves at 0x%x", in.dpp.row_mask, in.offset);
        return false;
    }
    // Without FI, inactive source lanes are invalid sources: they read 0 with BOUND_CTRL (and in DPP8) and
    // leave the destination unwritten otherwise, like source lanes out of the row.
    bool check_source = !in.dpp.dpp8 && !in.dpp.fetch_inactive && !in.dpp.bound_ctrl;
    IrVal exec = ti_exec_cond(x);
    IrVal source = in.dpp.fetch_inactive ? v : x.sel(exec, v, x.k(0));
    // The reads run in every lane (a lane may only be read while it takes part); bounds apply after. Rows
    // never cross a 32-lane half, so with exact lanes the source is in the desktop wave; without, the lane
    // wraps within the desktop wave.
    IrVal wrap =
        t.exact ? x.k(t.wave_lanes - 1u) : x.sub(ir_dxop(x.m, DXOP_WaveGetLaneCount, IR_VOID, nullptr, 0), x.k(1));
    IrVal lane = x.band(sl, wrap);
    IrVal value = ti_read_lane(x, source, lane);
    IrVal source_active = check_source ? x.nonzero(ti_read_lane(x, x.bool32(exec), lane)) : IR_NONE;
    if (!always_in_bounds)
        value = x.sel(in_bounds, value, x.k(0));
    bool bounds_disable = !always_in_bounds && !in.dpp.bound_ctrl;
    x.dpp_value = value;
    x.dpp_enable = IR_NONE;
    if (!in.dpp.dpp8 &&
        (in.dpp.row_mask != 0xF || in.dpp.bank_mask != 0xF || bounds_disable || check_source)) {
        IrVal row = t.half ? x.add(x.lshri(l, 4u), x.k(2)) : x.band(x.lshri(l, 4u), x.k(3));
        IrVal en =
            x.land(x.nonzero(x.band(x.lshr(x.k(in.dpp.row_mask), row), x.k(1))),
                   x.nonzero(x.band(x.lshr(x.k(in.dpp.bank_mask), x.band(x.lshri(l, 2u), x.k(3))), x.k(1))));
        if (bounds_disable)
            en = x.land(en, in_bounds);
        if (check_source)
            en = x.land(en, source_active);
        x.dpp_enable = en;
        t.dpp_has_mask = true;
    }
    t.dpp_active = true;
    return true;
}

bool ti_emit_alu(IrTranslator& x, const RdnaInst& in) {
    switch (in.enc) {
    case ENC_SOP1:
    case ENC_SOP2:
    case ENC_SOPC:
    case ENC_SOPK:
        return emit_scalar(x, in);
    case ENC_VOP3P:
        return emit_vop3p(x, in);
    default:
        break;
    }
    bool dpp = in.has_dpp;
    if (dpp && !begin_dpp(x, in))
        return false;
    bool ok = rdna_op_encoding(in.op) == ENC_VOPC ? emit_compare(x, in) : emit_vector(x, in);
    if (dpp) {
        x.t.dpp_active = false;
        x.t.dpp_has_mask = false;
        x.dpp_value = x.dpp_enable = IR_NONE;
    }
    return ok;
}
