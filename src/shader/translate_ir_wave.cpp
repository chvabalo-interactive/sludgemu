// Console shader translation to the IR: the DS instructions that work across the lanes of a wave rather
// than on the group's memory: ds_bpermute_b32 and ds_swizzle_b32 (lane reads through the LDS crossbar) and ds_append /
// ds_consume (one counter update for the whole wave). Mirrors their cases in translate_memory.cpp
// (emit_lds, emit_bpermute): same decisions, same failures, same results. The other lane instructions
// (readlane, writelane, readfirstlane, permlane, DPP, mbcnt, masks as data) are ALU instructions and live
// in translate_ir_alu.cpp.

#include "shader/translate_ir_internal.h"

#include <bit>

bool ti_is_wave_ds(RdnaOp op) {
    switch (op) {
    case OP_DS_BPERMUTE_B32:
    case OP_DS_PERMUTE_B32:
    case OP_DS_SWIZZLE_B32:
    case OP_DS_APPEND:
    case OP_DS_CONSUME:
        return true;
    default:
        return false;
    }
}

static IrVal countbits(IrTranslator& x, IrVal v) {
    return x.dx(DXOP_Countbits, IR_I32, v);
}

static IrVal firstbitlow(IrTranslator& x, IrVal v) {
    return x.dx(DXOP_FirstbitLo, IR_I32, v); // ~0 for 0, as HLSL's firstbitlow
}

// A whole-wave instruction's result in one half of a two-lanes-per-thread wave: the lanes of that half's
// EXEC take it (the HLSL's `if (EXEC<h>) v = ...`, as a select).
static void write_half(IrTranslator& x, u32 reg, u32 half, IrVal value) {
    IrVar var = x.vgpr_var[reg & 255][half];
    IrVal exec = x.ne(ti_sgpr(x, SRC_EXEC_LO + half), x.k(0));
    ir_var_write(x.m, var, x.sel(exec, value, ir_var_read(x.m, var)));
}

// ds_bpermute_b32: every lane reads data0 of the lane its address names (in bytes, plus the offset), 0 if
// that lane is outside EXEC. A wave64 runs it as two independent waves of 32: each half
// names lanes 0-31 of its own half. The reads run in every lane (a lane may only be read while it takes
// part in the read); EXEC applies to the writes.
static bool emit_bpermute(IrTranslator& x, const RdnaInst& in, u32 offset) {
    Translator& t = x.t;
    u32 addr = in.src[0].reg, data = in.src[1].reg, dst = in.dst[0].reg;
    if (t.lanes == 1) {
        IrVal i = x.band(x.lshri(x.add(ti_vgpr(x, addr), x.k(offset)), 2u), x.k(31));
        if (t.wave_lanes > 32)
            i = x.bor(x.band(x.lane, x.k(32)), i);
        IrVal r = ti_read_lane(x, ti_vgpr(x, data), i);
        IrVal e = x.nonzero(ti_read_lane(x, x.bool32(ti_exec_cond(x)), i));
        ti_write_vgpr(x, in, dst, x.sel(e, r, x.k(0)));
        return true;
    }
    // Two console lanes per thread (a whole-wave instruction): each half reads its own register and EXEC
    // dword at the desktop lane its address names (the EXEC reads fold under a known EXEC). Both halves are
    // read before either is written.
    IrVal results[2];
    for (u32 h = 0; h < 2; h++) {
        IrVal lane = x.band(x.lshri(x.add(ti_vgpr_half(x, addr, h), x.k(offset)), 2u), x.k(31));
        IrVal r = ti_read_lane(x, ti_vgpr_half(x, data, h), lane);
        IrVal exec = ti_read_lane(x, ti_sgpr(x, SRC_EXEC_LO + h), lane);
        results[h] = x.sel(x.nonzero(exec), r, x.k(0));
    }
    write_half(x, dst, 0, results[0]);
    write_half(x, dst, 1, results[1]);
    return true;
}

// AMD RDNA 2 ISA §12.13.1. The offset encodes one of four mappings within a group of 32.
static IrVal swizzle_lane(IrTranslator& x, u32 offset, IrVal l) {
    if (offset >= 0xe000u) {
        u32 mask = offset & 31u;
        if (mask == 31u)
            return l;
        IrVal reversed = x.dx(DXOP_Bfrev, IR_I32, l);
        return x.bor(x.lshri(reversed, 27u + std::popcount(mask)), x.band(l, x.k(mask)));
    }
    if (offset >= 0xc000u) {
        u32 rotate = (offset >> 5) & 31u;
        u32 delta = offset & 0x0400u ? 32u - rotate : rotate;
        return x.band(x.add(l, x.k(delta)), x.k(31));
    }
    if (offset & 0x8000u) {
        IrVal pick = x.band(x.lshr(x.k(offset & 0xFFu), x.shli(x.band(l, x.k(3)), 1u)), x.k(3));
        return x.bor(x.band(l, x.k(~3u)), pick);
    }
    u32 and_mask = offset & 31u, or_mask = (offset >> 5) & 31u, xor_mask = (offset >> 10) & 31u;
    return x.bxor(x.bor(x.band(l, x.k(and_mask)), x.k(or_mask)), x.k(xor_mask));
}

// Each half's lane selects its own source; use the same EXEC representation as ds_bpermute_b32.
static bool emit_swizzle(IrTranslator& x, const RdnaInst& in, u32 offset) {
    // AMD's masked-rotate examples disagree with its pseudocode. Don't guess that mapping.
    if (offset >= 0xc000u && offset < 0xe000u && (offset & 31u)) {
        translator_fail(x.t, "ds_swizzle_b32 with masked rotation at 0x%x", in.offset);
        return false;
    }
    IrVal lane = swizzle_lane(x, offset, x.band(x.lane, x.k(31)));
    if (!x.t.exact || x.t.wave_lanes > 32)
        lane = x.bor(x.band(x.lane, x.k(~31u)), lane);
    IrVal value = ti_read_lane(x, ti_vgpr_data(x, in.src[0].reg), lane);
    if (x.t.exact) {
        IrVal exec = ti_read_lane(x, x.bool32(ti_exec_cond(x)), lane);
        value = x.sel(x.nonzero(exec), value, x.k(0));
    }
    ti_write_vgpr(x, in, in.dst[0].reg, value);
    return true;
}

// ds_append / ds_consume: the wave's active lanes are counted and the first of them adds the count (or
// its negation) to the LDS dword at M0's low half plus the offset, for the whole wave; every active lane
// gets the old value (programs add their own position with v_mbcnt). Outside guards every desktop lane
// runs, so the ballots of EXEC are its lanes.
static bool emit_append(IrTranslator& x, const RdnaInst& in, u32 offset) {
    Translator& t = x.t;
    u32 dst = in.dst[0].reg;
    IrVal count, first;
    if (t.lanes == 2) {
        IrVal b0 = ti_mask_bits(x, ti_sgpr(x, SRC_EXEC_LO)), b1 = ti_mask_bits(x, ti_sgpr(x, SRC_EXEC_HI));
        count = x.add(countbits(x, b0), countbits(x, b1));
        first = x.band(x.sel(x.nonzero(b0), firstbitlow(x, b0), firstbitlow(x, b1)), x.k(31));
    } else if (native_wave64(t)) {
        IrVal exec = ti_sgpr(x, SRC_EXEC_LO);
        IrVal b0 = ti_mask_bits(x, exec, 0), b1 = ti_mask_bits(x, exec, 1);
        count = x.add(countbits(x, b0), countbits(x, b1));
        first = x.sel(x.nonzero(b0), firstbitlow(x, b0),
                      x.sel(x.nonzero(b1), x.add(x.k(32), firstbitlow(x, b1)), x.k(0xFFFFFFFFu)));
    } else {
        IrVal b = ti_mask_bits(x, ti_sgpr(x, SRC_EXEC_LO));
        count = countbits(x, b);
        first = firstbitlow(x, b); // ~0 (no lane) without active lanes: then nothing runs
    }
    IrVal delta = in.op == OP_DS_APPEND ? count : x.sub(x.k(0), count);
    IrVal index = x.lshri(x.add(x.band(ti_sgpr(x, SRC_M0), x.k(0xFFFF)), x.k(offset)), 2u);
    IrVar old = ir_var(x.m, IR_I32);
    ir_var_write(x.m, old, x.k(0));
    // An address past the LDS allocation updates nothing and returns 0 (see lds_fits).
    IrVal fits = x.icmp(IR_ICMP_ULT, index, x.k(x.lds_dwords));
    ti_begin_guard(x, x.land(x.land(x.nonzero(count), x.eq(x.lane, first)), fits));
    ir_var_write(x.m, old, ir_atomic(x.m, IR_ATOMIC_ADD, x.lds, index, delta));
    ti_end_guard(x);
    IrVal value = ti_read_uniform_lane(x, ir_var_read(x.m, old), x.band(first, x.k(t.wave_lanes - 1u)));
    if (t.lanes == 2) {
        write_half(x, dst, 0, value);
        write_half(x, dst, 1, value);
    } else {
        ti_write_vgpr(x, in, dst, value);
    }
    return true;
}

// DS data registers must hold values, not descriptor dwords (check_stored_registers).
static bool check_data(Translator& t, const RdnaInst& in, const RdnaOperand& o) {
    if (o.kind != OPND_VGPR)
        return true;
    for (u32 i = 0; i < (o.count ? o.count : 1u); i++) {
        if (heap_loaded(t.tags.vgpr[(o.reg + i) & 255])) {
            translator_fail(t, "%s at 0x%x stores a descriptor dword", rdna_op_name(in.op), in.offset);
            return false;
        }
    }
    return true;
}

bool ti_emit_wave_ds(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    if (!check_data(t, in, in.src[1]) || !check_data(t, in, in.src[2]))
        return false;
    if (in.mem.gds) {
        translator_fail(t, "GDS access at 0x%x", in.offset);
        return false;
    }
    u32 offset = (u32)in.mem.offset | ((u32)in.mem.offset1 << 8);
    switch (in.op) {
    case OP_DS_BPERMUTE_B32:
        if (t.exact)
            return emit_bpermute(x, in, offset);
        // Without exact lanes: data0 of the desktop lane the address names (in bytes) within the lane's own
        // 32 lanes, whatever its EXEC. Console waves of 32 sit side by side in a wider desktop wave, and a
        // console wave64 permutes within each half: either way the lanes 0-31 named are those of the reading
        // lane's group of 32.
        {
            IrVal named = x.band(x.lshri(x.add(ti_vgpr(x, in.src[0].reg), x.k(offset)), 2u), x.k(31));
            IrVal lane = x.bor(x.band(x.lane, x.k(~31u)), named);
            ti_write_vgpr(x, in, in.dst[0].reg, ti_read_lane(x, ti_vgpr(x, in.src[1].reg), lane));
        }
        return true;
    case OP_DS_SWIZZLE_B32:
        return emit_swizzle(x, in, offset);
    case OP_DS_APPEND:
    case OP_DS_CONSUME:
        if (x.lds == ~0u) { // program_uses_lds counts every DS instruction but ds_bpermute_b32
            translator_fail(t, "IR: %s at 0x%x without groupshared memory", rdna_op_name(in.op), in.offset);
            return false;
        }
        return emit_append(x, in, offset);
    default:
        // ds_permute_b32: the HLSL front end doesn't translate it either.
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
}
