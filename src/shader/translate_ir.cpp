// Console shader translation to the IR: the program around the instructions (registers, prologue, blocks,
// branches), operand reads and register writes, masks, guards and resources. See translate_ir_internal.h.

#include <bit>
#include <intrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shader/translate_ir_internal.h"

// --- registers ---------------------------------------------------------------------------------------

static void write_var(IrTranslator& x, IrVar var, IrVal value) {
    if (x.taking_conversions) {
        x.conversions.push({var, value});
        return;
    }
    ir_var_write(x.m, var, value);
}

static u32 exec_part_for_half(const Translator& t, u32 h) {
    return t.lanes == 2 ? (h & 1u) : lane_mask_part(t);
}

void ti_flush_lazy_vgpr(IrTranslator& x, u32 r, u32 h) {
    TiLazyVgpr& l = x.lazy_vgpr[r][h];
    if (!l.active)
        return;
    l.active = false;
    if (l.new_val != l.old_val)
        write_var(x, x.vgpr_var[r][h], x.sel(l.exec_cond, l.new_val, l.old_val));
}

void ti_flush_lazy_vgprs(IrTranslator& x) {
    for (u32 i = 0; i < x.lazy_count; i++) {
        u32 entry = x.lazy_list[i];
        u32 r = entry >> 1, h = entry & 1;
        ti_flush_lazy_vgpr(x, r, h);
        x.lazy_vgpr[r][h].in_list = false;
    }
    x.lazy_count = 0;
}

IrVal ti_sgpr(IrTranslator& x, u32 reg) {
    return ir_var_read(x.m, x.sgpr_var[reg & 127]);
}

IrVal ti_vgpr_half(IrTranslator& x, u32 reg, u32 half) {
    u32 r = reg & 255;
    u32 h = x.t.lanes == 2 ? (half & 1u) : 0u;
    TiLazyVgpr& l = x.lazy_vgpr[r][h];
    if (l.active) {
        IrVal cur_exec = ti_sgpr(x, SRC_EXEC_LO + exec_part_for_half(x.t, h));
        if (x.lazy_vgpr_ok && l.exec_val == cur_exec)
            return l.new_val;
        ti_flush_lazy_vgpr(x, r, h);
    }
    return ir_var_read(x.m, x.vgpr_var[r][h]);
}

IrVal ti_vgpr(IrTranslator& x, u32 reg) {
    return ti_vgpr_half(x, reg, x.t.half);
}

IrVal ti_spill(IrTranslator& x, u32 slot, u32 lane) {
    return ir_var_read(x.m, x.spill_var[slot][lane & 63]);
}

bool ti_sgpr_is_mask(IrTranslator& x, u32 reg) {
    return sgpr_is_mask(x.t, reg);
}

IrVal ti_exec_cond(IrTranslator& x) {
    return x.ne(ti_sgpr(x, SRC_EXEC_LO + lane_mask_part(x.t)), x.k(0));
}

// --- wave operations ---------------------------------------------------------------------------------

// Wave operations are side effects to the IR (see translate_ir_internal.h): the same one on the same value in
// one block (where the same lanes run) is computed once here instead.
static IrVal wave_cached(IrTranslator& x, TiWaveOp op, IrVal key, IrVal key2 = IR_NONE) {
    IrBlock b = ir_current_block(x.m);
    if (x.wave_cache_block != b) {
        x.wave_cache_block = b;
        x.wave_cache_count = 0;
        return IR_NONE;
    }
    for (u32 i = 0; i < x.wave_cache_count; i++)
        if (x.wave_cache[i].op == op && x.wave_cache[i].key == key && x.wave_cache[i].key2 == key2)
            return x.wave_cache[i].value;
    return IR_NONE;
}

static void wave_remember(IrTranslator& x, TiWaveOp op, IrVal key, IrVal value, IrVal key2 = IR_NONE) {
    if (x.wave_cache_block != ir_current_block(x.m)) {
        x.wave_cache_block = ir_current_block(x.m);
        x.wave_cache_count = 0;
    }
    // Full: the oldest entry goes (programs reuse recent masks).
    if (x.wave_cache_count == TI_MAX_WAVE_CACHE) {
        memmove(x.wave_cache, x.wave_cache + 1, sizeof(x.wave_cache[0]) * (TI_MAX_WAVE_CACHE - 1));
        x.wave_cache_count--;
    }
    x.wave_cache[x.wave_cache_count++] = {op, key, key2, value};
}

// A ballot counts the lanes that run: inside a guard only the guarded ones do, so a mask's bits or a
// whole-wave test computed there would miss the others (the HLSL emitter reads them before its guards).
static bool outside_guard(IrTranslator& x, const char* what) {
    if (x.guard_join == IR_NO_BLOCK)
        return true;
    translator_fail(x.t, "IR: %s inside a guard at 0x%x", what, x.t.inst_offset);
    return false;
}

IrVal ti_mask_bits(IrTranslator& x, IrVal mask, u32 part) {
    u64 c;
    // All set and all clear masks are known whichever lanes run.
    if (ir_const_value(x.m, mask, &c))
        return x.k(c ? 0xFFFFFFFFu : 0u);
    if (!outside_guard(x, "lane mask read as bits"))
        return x.k(0);
    IrVal key2 = part ? x.k(part & 1u) : IR_NONE;
    IrVal cached = wave_cached(x, TI_WAVE_BALLOT, mask, key2);
    if (cached)
        return cached;
    IrVal ballot = wave_cached(x, TI_WAVE_BALLOT_RAW, mask);
    if (!ballot) {
        ballot = x.dx(DXOP_WaveActiveBallot, IR_VOID, x.ne(mask, x.k(0)));
        wave_remember(x, TI_WAVE_BALLOT_RAW, mask, ballot);
    }
    IrVal bits;
    if (x.subwave_base)
        bits = x.sel(x.nonzero(x.subwave_base), ir_extract(x.m, ballot, 1), ir_extract(x.m, ballot, 0));
    else
        bits = ir_extract(x.m, ballot, part & 1u);
    wave_remember(x, TI_WAVE_BALLOT, mask, bits, key2);
    return bits;
}

IrVal ti_wave_any(IrTranslator& x, IrVal cond) {
    u64 c;
    if (ir_const_value(x.m, cond, &c))
        return cond;
    if (!outside_guard(x, "whole-wave test"))
        return x.kbool(false);
    IrVal cached = wave_cached(x, TI_WAVE_ANY, cond);
    if (cached)
        return cached;
    IrVal any;
    if (x.subwave_base) {
        IrVal ballot = x.dx(DXOP_WaveActiveBallot, IR_VOID, cond);
        IrVal bits =
            x.sel(x.nonzero(x.subwave_base), ir_extract(x.m, ballot, 1), ir_extract(x.m, ballot, 0));
        any = x.nonzero(bits);
    } else {
        any = x.dx(DXOP_WaveAnyTrue, IR_VOID, cond);
    }
    wave_remember(x, TI_WAVE_ANY, cond, any);
    return any;
}

// The ballot bits of `cond` over the lanes running here: one extract in wave32/exact/subwave modes
// (ti_mask_bits selects the subwave's part), both extracts (selected by lane) in wave64 modes.
IrVal ti_ballot_for(IrTranslator& x, IrVal cond) {
    u64 c;
    if (ir_const_value(x.m, cond, &c))
        return x.k(c ? 0xFFFFFFFFu : 0u);
    if (!outside_guard(x, "lane ballot"))
        return x.k(0);
    IrVal mask = x.mask_of(cond);
    IrVal lo = ti_mask_bits(x, mask, 0);
    if (!(x.t.wave_lanes > 32) || x.subwave_base != IR_NONE)
        return lo;
    IrVal hi = ti_mask_bits(x, mask, 1);
    return x.sel(x.icmp(IR_ICMP_ULT, x.lane, x.k(32)), lo, hi);
}

// Whether this lane holds the first set bit of `bits` (a ballot from ti_ballot_for): exactly one
// lane per ballot, the first ACTIVE one -- unlike WaveIsFirstLane, which elects lane 0 even when
// lane 0 runs nothing (its note would then execute on no lane, or on an inactive one).
IrVal ti_first_in_ballot(IrTranslator& x, IrVal bits) {
    IrVal lane = x.t.wave_lanes > 32 ? x.band(x.lane, x.k(31)) : x.lane;
    IrVal bit = x.ne(x.band(x.lshr(bits, lane), x.k(1)), x.k(0));
    IrVal below = x.band(bits, x.sub(x.shl(x.k(1), lane), x.k(1)));
    return x.land(bit, x.eq(below, x.k(0)));
}

// The first active lane for a per-lane predicate `cond` (one lane per desktop wave, or one per
// 32-lane subwave in mesh_subwave mode). Outside mesh_subwave, `cond && WavePrefixBitCount(cond) == 0`
// elects the single lowest active lane regardless of wave size (32 or 64, compute or graphics);
// this avoids aliasing lanes 0..31 with 32..63 via `(lane & 31)` and avoids an AMD RDNA 4 (amdxc64)
// miscompilation where `icmp eq i32 extract(WaveActiveBallot, 0), 0` reuses the 64-bit `s_and_b64`
// SCC (`(lo | hi) != 0`), dropping notes whenever the low half is empty and the high half is active.
IrVal ti_first_active_lane(IrTranslator& x, IrVal cond) {
    u64 c;
    if (ir_const_value(x.m, cond, &c) && !c)
        return x.kbool(false);
    if (!outside_guard(x, "first active lane"))
        return x.kbool(false);
    if (x.subwave_base != IR_NONE)
        return ti_first_in_ballot(x, ti_ballot_for(x, cond));
    return x.land(cond, x.eq(x.dx(DXOP_WavePrefixBitCount, IR_VOID, cond), x.k(0)));
}

IrVal ti_read_lane(IrTranslator& x, IrVal value, IrVal lane) {
    u64 c;
    if (ir_const_value(x.m, value, &c))
        return value; // the same in every lane (EXEC tests under a known EXEC, for one)
    // WaveReadLaneAt(WaveGetLaneIndex(), lane) is `lane` itself (and AMD RDNA 4's DXIL compiler
    // miscompiles WaveReadLaneAt on raw WaveGetLaneIndex() at lane 0 to return each lane's own index).
    if (x.t.exact && value == x.lane && ir_const_value(x.m, lane, &c) && c == 0)
        return lane;
    // Exact compute dispatch uses padded whole host waves. Source-lane identity and an
    // unmodified flat thread ID are affine in the source lane within this host wave;
    // thread_base is the same in every participating lane. Guest EXEC is data here.
    // Do not assume mesh subwave layout or fold any overwritten VGPR.
    if (x.t.exact && x.t.info->stage == SHADER_COMPUTE && x.guard_join == IR_NO_BLOCK &&
        ir_current_block(x.m) == x.whole_entry &&
        ir_const_value(x.m, lane, &c) && c < x.t.wave_lanes) {
        if (value == x.lane)
            return lane;
        if (x.thread_base && (value == x.thread[0] || value == x.thread[1]))
            return x.add(x.thread_base, x.k((u32)c + (value == x.thread[1] ? 32u : 0u)));
    }
    IrVal cached = wave_cached(x, TI_WAVE_LANE, value, lane);
    if (cached)
        return cached;
    IrVal target = x.subwave_base ? x.bor(lane, x.subwave_base) : lane;
    IrVal read = x.dx(DXOP_WaveReadLaneAt, IR_I32, value, target);
    wave_remember(x, TI_WAVE_LANE, value, read, lane);
    return read;
}

// Uniform-lane read (v_readfirstlane, v_readlane, ds_append/ds_consume): constant lanes stay WaveReadLaneAt,
// while dynamic lanes, which must be active, use WaveActiveBitOr(lane_idx == lane ? value : 0) to avoid two
// bugs of AMD's RDNA 4 compiler (amdxc64) with dynamic-lane WaveReadLaneAt: it hangs the GPU in multi-wave
// shaders with groupshared atomics, and the compiler itself crashes where the lane comes from a quad
// operation (s_wqm), after which the process's next compiles may never return. Under mesh_subwave, both
// constant and dynamic lanes isolate each 32-lane subwave via two WaveActiveBitOr reductions.
IrVal ti_read_uniform_lane(IrTranslator& x, IrVal value, IrVal lane) {
    u64 c;
    if (ir_const_value(x.m, value, &c))
        return value;
    if (x.subwave_base) {
        if (value == x.lane)
            return lane;
        IrVal cached = wave_cached(x, TI_WAVE_LANE, value, lane);
        if (cached)
            return cached;
        IrVal r0 = x.dx(DXOP_WaveActiveBit, IR_I32, x.sel(x.eq(x.raw_lane, lane), value, x.k(0)), x.k(1));
        IrVal r1 = x.dx(DXOP_WaveActiveBit, IR_I32,
                        x.sel(x.eq(x.raw_lane, x.bor(lane, x.k(32))), value, x.k(0)), x.k(1));
        IrVal read = x.sel(x.nonzero(x.subwave_base), r1, r0);
        wave_remember(x, TI_WAVE_LANE, value, read, lane);
        return read;
    }
    if (ir_const_value(x.m, lane, &c))
        return ti_read_lane(x, value, lane);
    if (value == x.lane)
        return lane;
    IrVal cached = wave_cached(x, TI_WAVE_LANE, value, lane);
    if (cached)
        return cached;
    IrVal read = x.dx(DXOP_WaveActiveBit, IR_I32, x.sel(x.eq(x.lane, lane), value, x.k(0)), x.k(1));
    wave_remember(x, TI_WAVE_LANE, value, read, lane);
    return read;
}

IrVal ti_lane_half(IrTranslator& x, IrVal lo, IrVal hi) {
    if (!x.flat)
        return x.sel(x.icmp(IR_ICMP_ULT, x.lane, x.k(32)), lo, hi);
    // In a flat program the first compare would dominate every later one and stand for them all (emit_flat):
    // a condition with tens of thousands of uses, which costs the driver's compiler gigabytes. Bit
    // arithmetic on a mask of the upper half leaves it no condition to share.
    IrVal upper = x.sub(x.k(0), x.lshri(x.lane, 5u));
    return x.bxor(lo, x.band(x.bxor(lo, hi), upper));
}

IrVal ti_lane_mask(IrTranslator& x, IrVal bits) {
    u64 c;
    bool constant = ir_const_value(x.m, bits, &c);
    if (constant && ((u32)c == 0 || (u32)c == 0xFFFFFFFFu))
        return bits; // all clear and all set read the same either way
    // In Wave32, lane < 32 so no mask is needed; in Native Wave64, shift by lane & 31 so a 32-bit
    // dword maps onto lanes 0..31 (lo) or 32..63 (hi) without DXIL shift-amount UB.
    IrVal shift = x.t.wave_lanes > 32 ? x.band(x.lane, x.k(31)) : x.lane;
    if (constant) {
        u32 v = (u32)c;
        // A contiguous run of selected lane IDs is an unsigned half-open interval.
        u32 lo = (u32)std::countr_zero(v), n = (u32)std::popcount(v);
        u32 run = v >> lo;
        if (!(run & (run + 1u))) {
            if (n == 1)
                return x.mask_of(x.eq(shift, x.k(lo)));
            if (!lo)
                return x.mask_of(x.icmp(IR_ICMP_ULT, shift, x.k(n)));
            if (lo + n == 32)
                return x.mask_of(x.icmp(IR_ICMP_UGE, shift, x.k(lo)));
            return x.mask_of(x.icmp(IR_ICMP_ULT, x.sub(shift, x.k(lo)), x.k(n)));
        }
        // Stripes or their complement: membership is (lane & fixed_bits) == fixed_value.
        // Every set lane matches by construction; cardinality proves that there are no other matches.
        for (u32 inv = 0; inv < 2; ++inv, v = ~v) {
            u32 first = (u32)std::countr_zero(v), vary = 0;
            for (u32 rest = v & (v - 1); rest; rest &= rest - 1)
                vary |= first ^ (u32)std::countr_zero(rest);
            if ((u32)std::popcount(v) == (1u << std::popcount(vary))) {
                u32 fixed = (~vary) & 31u;
                IrVal test = x.band(shift, x.k(fixed));
                return x.mask_of(x.icmp(inv ? IR_ICMP_NE : IR_ICMP_EQ, test, x.k(first & fixed)));
            }
        }
    }
    return x.mask_of(x.ne(x.band(ir_binop(x.m, IR_LSHR, bits, shift), x.k(1)), x.k(0)));
}

IrVal ti_mask_nonzero(IrTranslator& x, u32 reg) {
    Translator& t = x.t;
    if (!t.exact) // wave_any: any lane of the desktop wave
        return ti_wave_any(x, x.ne(ti_sgpr(x, reg), x.k(0)));
    if (t.in_lane_op) {
        translator_fail(t, "whole-mask test of s%u by a vector instruction at 0x%x", reg, t.inst_offset);
        return x.kbool(false);
    }
    if (native_wave64(t)) {
        if (reg == SRC_EXEC_LO)
            return ti_wave_any(x, x.ne(ti_sgpr(x, SRC_EXEC_LO), x.k(0)));
        bool m0 = ti_sgpr_is_mask(x, reg), m1 = ti_sgpr_is_mask(x, reg + 1);
        if (m0 && m1) {
            u32 p0 = mask_tag_part(t, t.tags.sgpr[reg & 127]);
            u32 p1 = mask_tag_part(t, t.tags.sgpr[(reg + 1) & 127]);
            IrVal lo = p0 == 0 ? ti_sgpr(x, reg) : ti_lane_mask(x, ti_mask_bits(x, ti_sgpr(x, reg), p0));
            IrVal hi = p1 == 1 ? ti_sgpr(x, reg + 1) : ti_lane_mask(x, ti_mask_bits(x, ti_sgpr(x, reg + 1), p1));
            IrVal combined = lo == hi ? lo : ti_lane_half(x, lo, hi);
            return ti_wave_any(x, x.ne(combined, x.k(0)));
        }
        if (!m0 && !m1)
            return x.ne(x.bor(ti_sgpr(x, reg), ti_sgpr(x, reg + 1)), x.k(0));
        return x.ne(x.bor(ti_sgpr_data(x, reg), ti_sgpr_data(x, reg + 1)), x.k(0));
    }
    bool mask = ti_sgpr_is_mask(x, reg);
    if (!t.wave32 && ti_sgpr_is_mask(x, reg + 1) != mask) {
        translator_fail(t, "s%u and s%u: one a lane mask, the other data", reg, reg + 1);
        return x.kbool(false);
    }
    IrVal lo = ti_sgpr(x, reg);
    if (mask) {
        IrVal any = x.ne(lo, x.k(0));
        if (t.lanes == 2)
            any = x.lor(any, x.ne(ti_sgpr(x, reg + 1), x.k(0)));
        return ti_wave_any(x, any);
    }
    return t.wave32 ? x.ne(lo, x.k(0)) : x.ne(x.bor(lo, ti_sgpr(x, reg + 1)), x.k(0));
}

// --- operands ----------------------------------------------------------------------------------------

IrVal ti_register_data(IrTranslator& x, Tag tag, IrVal raw, bool vector) {
    Translator& t = x.t;
    if (!heap_loaded(tag) || t.copying)
        return raw;
    u32 payload = tag_payload(tag);
    if (payload & HEAP_MODIFIED)
        translator_fail(t, "register read as a value at 0x%x holds a descriptor dword on some paths only",
                        t.inst_offset);
    else if ((payload & 1) == HEAP_SAMPLERS)
        translator_fail(t, "sampler descriptor dword read as a value at 0x%x", t.inst_offset);
    // Lanes outside EXEC may hold anything in a vector register, and the shadow has no bounds: they read
    // the first record instead (as in register_data).
    if (vector)
        raw = x.sel(ti_exec_cond(x), raw, x.k(0));
    IrVal value = ti_shadow_dword(x, raw);
    return payload & HEAP_EDITED ? x.band(value, x.k(GFX7_IMAGE_UNORM_MASK)) : value;
}

IrVal ti_sgpr_data(IrTranslator& x, u32 reg) {
    Translator& t = x.t;
    reg &= 127;
    // Values a per-lane instruction read before its halves (hoist_mask_reads).
    if (t.in_lane_op)
        for (u32 k = 0; k < x.hoisted_count; k++)
            if (x.hoisted_reg[k] == reg)
                return x.hoisted_bits[k];
    // Without exact lanes (graphics) masks are read as they are held (see sgpr_data).
    if (!t.exact || !ti_sgpr_is_mask(x, reg))
        return ti_register_data(x, t.tags.sgpr[reg], ti_sgpr(x, reg), false);
    if (!t.in_lane_op)
        return ti_mask_bits(x, ti_sgpr(x, reg), mask_tag_part(t, t.tags.sgpr[reg]));
    translator_fail(t, "lane mask s%u read as data by a vector instruction at 0x%x", reg, t.inst_offset);
    return x.k(0);
}

IrVal ti_vgpr_data(IrTranslator& x, u32 reg) {
    return ti_register_data(x, x.t.tags.vgpr[reg & 255], ti_vgpr(x, reg), true);
}

static const u32 k_inline_f32[9] = {0x3f000000, 0xbf000000, 0x3f800000, 0xbf800000, 0x40000000,
                                    0xc0000000, 0x40800000, 0xc0800000, 0x3e22f983};
static const u32 k_inline_f16[9] = {0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118};
static const u32 k_inline_f64_hi[9] = {0x3fe00000, 0xbfe00000, 0x3ff00000, 0xbff00000, 0x40000000,
                                       0xc0000000, 0x40100000, 0xc0100000, 0x3fc45f30};

static IrVal operand_u32(IrTranslator& x, const RdnaOperand& o, OperandType type, u32 part) {
    switch (o.kind) {
    case OPND_SGPR:
        return ti_sgpr_data(x, o.reg + part);
    case OPND_VGPR:
        return ti_vgpr_data(x, o.reg + part);
    case OPND_LITERAL:
        return x.k(part ? 0u : o.value);
    case OPND_INLINE: {
        if (o.reg <= SRC_INT_NEG_MAX) {
            s32 v = o.reg <= SRC_INT_MAX ? (s32)o.reg - SRC_ZERO : SRC_INT_MAX - (s32)o.reg;
            if (part)
                return x.k(v < 0 ? 0xFFFFFFFFu : 0u);
            return x.k((u32)v);
        }
        u32 index = o.reg - SRC_HALF;
        if (index >= 9) {
            translator_fail(x.t, "unsupported operand %u", o.reg);
            return x.k(0);
        }
        if (type == TYPE_16)
            return x.k(part ? 0u : k_inline_f16[index]);
        if (type == TYPE_64)
            return x.k(part ? k_inline_f64_hi[index] : (index == 8 ? 0x6dc9c882u : 0u));
        return x.k(part ? 0u : k_inline_f32[index]);
    }
    case OPND_SPECIAL:
        switch (o.reg) {
        case SRC_VCC_LO:
        case SRC_VCC_HI:
        case SRC_EXEC_LO:
        case SRC_EXEC_HI:
        case SRC_M0:
            return ti_sgpr_data(x, o.reg + part);
        case SRC_LDS_DIRECT:
            return ti_direct_read(x);
        case SRC_NULL:
            return x.k(0);
        case SRC_SCC:
            return x.bool32(ti_scc(x));
        case SRC_VCCZ:
            return x.bool32(x.lnot(ti_mask_nonzero(x, SRC_VCC_LO)));
        case SRC_EXECZ:
            return x.bool32(x.lnot(ti_mask_nonzero(x, SRC_EXEC_LO)));
        default:
            translator_fail(x.t, "unsupported operand %u", o.reg);
            return x.k(0);
        }
    default:
        translator_fail(x.t, "missing operand");
        return x.k(0);
    }
}

IrVal ti_src_u32(IrTranslator& x, const RdnaInst& in, u32 i, OperandType type, u32 part) {
    if (x.t.dpp_active && i == 0 && part == 0)
        return x.dpp_value;
    IrVal value = operand_u32(x, in.src[i], type, part);
    if (in.has_sdwa && i < 2 && in.sdwa.src_sel[i] != SDWA_DWORD) {
        u32 sel = in.sdwa.src_sel[i];
        u32 shift = sel <= SDWA_BYTE_3 ? sel * 8 : (sel - SDWA_WORD_0) * 16;
        u32 width = sel <= SDWA_BYTE_3 ? 8 : 16;
        if (in.sdwa.src_sext[i])
            return x.ashri(x.shli(value, 32 - shift - width), 32 - width);
        return x.band(x.lshri(value, shift), x.k((1u << width) - 1));
    }
    return value;
}

IrVal ti_src_f32(IrTranslator& x, const RdnaInst& in, u32 i) {
    IrVal v = x.as_f(ti_src_u32(x, in, i));
    const RdnaOperand& o = in.src[i];
    if (o.abs)
        v = x.fabs(v);
    if (o.neg)
        v = x.fneg(v);
    return v;
}

IrVal ti_raw_operand(IrTranslator& x, const RdnaInst& in, u32 i, u32 part) {
    const RdnaOperand& o = in.src[i];
    if (is_scalar_register(o))
        return ti_sgpr(x, o.reg + part);
    return ti_src_u32(x, in, i, TYPE_32, part);
}

IrVal ti_mask_operand(IrTranslator& x, const RdnaInst& in, u32 i, u32 part) {
    Translator& t = x.t;
    if (!t.exact)
        return ti_src_u32(x, in, i, TYPE_32, part);
    const RdnaOperand& o = in.src[i];
    if (is_scalar_register(o)) {
        u32 reg = (o.reg + part) & 127;
        u32 value;
        if (sgpr_constant(t.tags, reg, &value) && !ti_sgpr_is_mask(x, reg))
            return ti_lane_mask(x, x.k(value));
        if (ti_sgpr_is_mask(x, reg) || sgpr_neutral(t.tags, reg))
            return ti_sgpr(x, reg);
        return ti_lane_mask(x, ti_sgpr(x, reg));
    }
    if (o.kind == OPND_VGPR) {
        translator_fail(t, "lane mask from a vector register in %s at 0x%x", rdna_op_name(in.op), in.offset);
        return x.k(0);
    }
    return ti_lane_mask(x, ti_src_u32(x, in, i, TYPE_32, part));
}

IrVal ti_mask_half(IrTranslator& x, const RdnaInst& in, u32 i, u32 src_part, u32 dst_part) {
    Translator& t = x.t;
    const RdnaOperand& o = in.src[i];
    if (is_scalar_register(o)) {
        u32 reg = (o.reg + src_part) & 127;
        u32 value;
        if (sgpr_constant(t.tags, reg, &value) && !ti_sgpr_is_mask(x, reg))
            return ti_lane_mask(x, x.k(value));
        if (ti_sgpr_is_mask(x, reg)) {
            u32 have_part = mask_tag_part(t, t.tags.sgpr[reg]);
            if (have_part == (dst_part & 1u))
                return ti_sgpr(x, reg);
            return ti_lane_mask(x, ti_mask_bits(x, ti_sgpr(x, reg), have_part));
        }
        if (sgpr_neutral(t.tags, reg))
            return ti_sgpr(x, reg);
        return ti_lane_mask(x, ti_sgpr(x, reg));
    }
    if (o.kind == OPND_VGPR) {
        translator_fail(t, "lane mask from a vector register in %s at 0x%x", rdna_op_name(in.op), in.offset);
        return x.k(0);
    }
    return ti_lane_mask(x, ti_src_u32(x, in, i, TYPE_32, src_part));
}

IrVal ti_mask_operand64(IrTranslator& x, const RdnaInst& in, u32 i) {
    IrVal lo = ti_mask_half(x, in, i, 0, 0);
    IrVal hi = ti_mask_half(x, in, i, 1, 1);
    if (lo == hi)
        return lo;
    return ti_lane_half(x, lo, hi);
}

IrVal ti_float_result(IrTranslator& x, const RdnaInst& in, IrVal value) {
    static const f32 k_omod[4] = {1.0f, 2.0f, 4.0f, 0.5f};
    IrVal v = value;
    if (in.omod)
        v = x.fmul(v, x.kf(k_omod[in.omod & 3]));
    if (in.clamp)
        v = x.saturate(v);
    return x.as_u(v);
}

// --- writes ------------------------------------------------------------------------------------------

void ti_write_vgpr(IrTranslator& x, const RdnaInst& in, u32 reg, IrVal value) {
    Translator& t = x.t;
    u32 r = reg & 255;
    u32 h = t.lanes == 2 ? (t.half & 1u) : 0u;
    IrVar var = x.vgpr_var[r][h];
    TiLazyVgpr& l = x.lazy_vgpr[r][h];
    const RdnaOperand& d = in.dst[0];
    u32 at = (reg - d.reg) & 255;
    bool in_destination = d.kind == OPND_VGPR && at < (d.count ? d.count : 1u);
    if (in_destination && at < 32)
        t.lane_written |= 1u << at;
    if (x.capturing) { // an arm of a branchless load: written once every arm is in (emit_branchless_load)
        if (x.capture_count == TI_MAX_CAPTURE) {
            translator_fail(t, "IR: %s at 0x%x writes too many registers", rdna_op_name(in.op), in.offset);
            return;
        }
        x.capture_reg[x.capture_count] = reg;
        x.capture_value[x.capture_count++] = value;
        return;
    }
    if (in.has_sdwa && in.sdwa.dst_sel != SDWA_DWORD) {
        if (l.active)
            ti_flush_lazy_vgpr(x, r, h);
        IrVal old = ir_var_read(x.m, var);
        u32 sel = in.sdwa.dst_sel;
        u32 shift = sel <= SDWA_BYTE_3 ? sel * 8 : (sel - SDWA_WORD_0) * 16;
        u32 width = sel <= SDWA_BYTE_3 ? 8 : 16;
        u32 field = ((1u << width) - 1) << shift;
        IrVal bits = x.band(x.shli(value, shift), x.k(field));
        if (in.sdwa.dst_unused == 2) { // preserve the other bits
            value = x.bor(x.band(old, x.k(~field)), bits);
            if (lane_write_replaces(t, in))
                t.lane_check_failed = true;
        } else if (in.sdwa.dst_unused == 1) { // sign-extend above the selected field, zero below
            value = x.ashri(x.shli(bits, 32u - shift - width), 32u - shift - width);
        } else {
            value = bits;
        }
    }
    if (t.write_all_lanes) {
        // The lanes outside EXEC are never read again (see translate_lanes.cpp): write them all, so
        // that the old value dies here. Only the destination the analysis knows may be written so.
        if (!in_destination || t.dpp_has_mask)
            t.lane_check_failed = true;
        l.active = false;
        IrVal cur = ir_var_read(x.m, var);
        if (value != cur)
            write_var(x, var, value);
        return;
    }
    if (x.guard_join != IR_NO_BLOCK) {
        l.active = false;
        IrVal cur = ir_var_read(x.m, var);
        if (value != cur)
            write_var(x, var, value); // only the guarded lanes run here
        return;
    }
    if (x.lazy_vgpr_ok && !t.dpp_has_mask && !in.has_sdwa) {
        IrVal exec_val = ti_sgpr(x, SRC_EXEC_LO + lane_mask_part(t));
        u64 c;
        if (!ir_const_value(x.m, exec_val, &c)) {
            if (l.active && l.exec_val == exec_val) {
                if (value == l.old_val)
                    l.active = false;
                else
                    l.new_val = value;
                return;
            }
            if (l.active)
                ti_flush_lazy_vgpr(x, r, h);
            IrVal old = ir_var_read(x.m, var);
            if (value == old)
                return;
            l.old_val = old;
            l.exec_val = exec_val;
            l.exec_cond = x.ne(exec_val, x.k(0));
            l.new_val = value;
            l.active = true;
            if (!l.in_list) {
                l.in_list = true;
                x.lazy_list[x.lazy_count++] = (u16)((r << 1) | h);
            }
            return;
        }
    }
    if (l.active)
        ti_flush_lazy_vgpr(x, r, h);
    IrVal old = ir_var_read(x.m, var);
    if (value == old)
        return; // a move onto itself
    IrVal cond = ti_exec_cond(x);
    if (t.dpp_has_mask)
        cond = x.land(cond, x.dpp_enable);
    write_var(x, var, x.sel(cond, value, old));
}

void ti_write_mask64(IrTranslator& x, const RdnaOperand& dst, IrVal value) {
    Translator& t = x.t;
    if (dst.kind == OPND_SPECIAL && dst.reg == SRC_NULL)
        return;
    if (dst.kind != OPND_SGPR && dst.kind != OPND_SPECIAL) {
        translator_fail(t, "bad scalar destination");
        return;
    }
    u32 r0 = dst.reg & 127, r1 = (dst.reg + 1) & 127;
    if (r0 == SRC_EXEC_LO || r0 == SRC_EXEC_HI || r1 == SRC_EXEC_LO || r1 == SRC_EXEC_HI)
        ti_flush_lazy_vgprs(x);
    write_var(x, x.sgpr_var[r0], value);
    write_var(x, x.sgpr_var[r1], value);
}

void ti_write_sgpr(IrTranslator& x, const RdnaOperand& dst, u32 part, IrVal value) {
    Translator& t = x.t;
    if (dst.kind == OPND_SPECIAL && dst.reg == SRC_NULL)
        return;
    if (dst.kind != OPND_SGPR && dst.kind != OPND_SPECIAL) {
        translator_fail(t, "bad scalar destination");
        return;
    }
    u32 reg = (dst.reg + part) & 127;
    if (reg == SRC_EXEC_LO || reg == SRC_EXEC_HI)
        ti_flush_lazy_vgprs(x);
    if (t.exec_bits && (reg == SRC_EXEC_LO || reg == SRC_EXEC_HI))
        value = ti_lane_mask(x, value);
    if (native_wave64(t) && (reg == SRC_EXEC_LO || reg == SRC_EXEC_HI)) {
        IrVal cur = ti_sgpr(x, SRC_EXEC_LO);
        IrVal merged = reg == SRC_EXEC_LO ? ti_lane_half(x, value, cur) : ti_lane_half(x, cur, value);
        write_var(x, x.sgpr_var[SRC_EXEC_LO], merged);
        write_var(x, x.sgpr_var[SRC_EXEC_HI], merged);
        return;
    }
    write_var(x, x.sgpr_var[reg], value);
}

bool ti_scc_needed(const IrTranslator& x) {
    return x.scc_live;
}

void ti_set_scc(IrTranslator& x, IrVal cond) {
    if (x.scc_live)
        write_var(x, x.scc_var, cond);
}

IrVal ti_scc(IrTranslator& x) {
    return ir_var_read(x.m, x.scc_var);
}

// --- guards ------------------------------------------------------------------------------------------

void ti_begin_guard(IrTranslator& x, IrVal cond) {
    ti_flush_lazy_vgprs(x);
    if (x.guard_join != IR_NO_BLOCK) {
        translator_fail(x.t, "IR: nested guard at 0x%x", x.t.inst_offset);
        return;
    }
    IrBlock body = ir_block(x.m);
    IrBlock join = ir_block(x.m);
    ir_cbr(x.m, cond, body, join);
    ir_seal(x.m, body);
    ir_set_block(x.m, body);
    x.guard_join = join;
}

void ti_end_guard(IrTranslator& x) {
    if (x.guard_join == IR_NO_BLOCK)
        return;
    IrBlock join = x.guard_join;
    ir_br(x.m, join);
    ir_seal(x.m, join);
    ir_set_block(x.m, join);
    x.guard_join = IR_NO_BLOCK;
}

// --- resources ---------------------------------------------------------------------------------------

static IrVal annotate(IrTranslator& x, IrVal handle, const DxilResource& r) {
    u32 words[2];
    dxil_resource_properties_fields(r, words);
    return x.dx(DXOP_AnnotateHandle, IR_VOID, handle, ir_const_struct(x.m, IR_RESPROPS, words, 2));
}

// A handle to a root-bound resource (createHandleFromBinding of a range of one), annotated.
static IrVal binding_handle(IrTranslator& x, const DxilResource& r) {
    u32 fields[4] = {r.lower_bound, r.lower_bound, r.space, r.resource_class};
    IrVal bind = ir_const_struct(x.m, IR_RESBIND, fields, 4);
    IrVal handle = x.dx(DXOP_CreateHandleFromBinding, IR_VOID, bind, x.k(r.lower_bound), x.kbool(false));
    return annotate(x, handle, r);
}

static DxilResource user_data_resource(const Translator& t) {
    DxilResource r = {};
    r.resource_class = DXIL_CLASS_CBV;
    r.kind = DXIL_KIND_CBUFFER;
    r.space = 100;
    r.count = 1;
    r.size = (user_data_dwords(*t.info) + 3) / 4 * 16;
    return r;
}

static DxilResource shadow_resource() {
    DxilResource r = {};
    r.resource_class = DXIL_CLASS_SRV;
    r.kind = DXIL_KIND_RAW_BUFFER;
    r.space = SHADER_DESCRIPTOR_SHADOW_SPACE;
    r.count = 1;
    return r;
}

static DxilResource directory_resource(bool misses) {
    DxilResource r = {};
    r.resource_class = misses ? DXIL_CLASS_UAV : DXIL_CLASS_SRV;
    r.kind = DXIL_KIND_RAW_BUFFER;
    r.space = SHADER_DIRECTORY_SPACE;
    r.count = 1;
    return r;
}

// `coherent`: IrTranslator::coherent_views, which root UAVs follow as heap ones do (the declaration and the
// handle's annotation must agree).
static DxilResource root_resource(const Translator& t, u32 parameter, bool coherent) {
    const UserDataParameter& p = t.info->parameters[parameter];
    DxilResource r = {};
    r.resource_class = p.kind == USER_DATA_ROOT_UAV ? DXIL_CLASS_UAV : DXIL_CLASS_SRV;
    r.globally_coherent = coherent && r.resource_class == DXIL_CLASS_UAV;
    r.kind = DXIL_KIND_RAW_BUFFER;
    r.space = 100;
    r.lower_bound = p.root_register;
    r.count = 1;
    return r;
}

static DxilResource sampler_resource(u32 index, bool comparison) {
    DxilResource r = {};
    r.resource_class = DXIL_CLASS_SAMPLER;
    r.kind = DXIL_KIND_SAMPLER;
    r.comparison = comparison;
    r.space = SHADER_INLINE_SAMPLER_SPACE;
    r.lower_bound = index;
    r.count = 1;
    return r;
}

IrVal ti_user_data(IrTranslator& x, u32 slot) {
    if (slot >= user_data_dwords(*x.t.info))
        return x.k(0);
    IrVal handle = binding_handle(x, user_data_resource(x.t));
    IrVal row = x.dx(DXOP_CBufferLoadLegacy, IR_I32, handle, x.k(slot / 4));
    return ir_extract(x.m, row, slot % 4);
}

IrVal ti_quad_sample_mask(IrTranslator& x, IrVal px, IrVal py) {
    // Pixels (0,0) and (1,0) of the quad are the first dword's halves, (0,1) and (1,1) the second's.
    IrVal upper = ti_user_data(x, SHADER_QUAD_MASK_SLOT);
    IrVal lower = ti_user_data(x, SHADER_QUAD_MASK_SLOT + 1);
    IrVal pair = x.sel(x.nonzero(x.band(py, x.k(1))), lower, upper);
    return x.sel(x.nonzero(x.band(px, x.k(1))), x.lshri(pair, 16u), x.band(pair, x.k(0xFFFFu)));
}

IrVal ti_raw_load(IrTranslator& x, IrVal handle, IrVal offset, u32 mask) {
    IrVal args[5] = {handle, offset, ir_undef(x.m, IR_I32), x.k(mask), x.k(4)};
    return ir_dxop(x.m, DXOP_RawBufferLoad, IR_I32, args, 5);
}

void ti_raw_store(IrTranslator& x, IrVal handle, IrVal offset, const IrVal values[4], u32 mask) {
    IrVal undef = ir_undef(x.m, IR_I32);
    IrVal args[9] = {handle, offset, undef, undef, undef, undef, undef, x.k(mask), x.k(4)};
    for (u32 i = 0; i < 4; i++)
        if (mask & (1u << i))
            args[3 + i] = values[i];
    ir_dxop(x.m, DXOP_RawBufferStore, IR_I32, args, 9);
}

IrVal ti_shadow_at(IrTranslator& x, IrVal address) {
    static_assert(SHADER_SHADOW_DESCRIPTOR_BYTES == 32 && SHADER_SHADOW_RECORD_BYTES == 36 &&
                  SHADER_SHADOW_DATA_OFFSET == 4);
    // Addresses past the null slot's start read its first dword (reads of a descriptor's dwords from there
    // stay in its record): the shadow has no bounds, and large addresses would wrap past 32 bits below.
    const u32 limit = SHADER_HEAP_NULL_SLOT * SHADER_SHADOW_DESCRIPTOR_BYTES;
    IrVal a = x.sel(x.icmp(IR_ICMP_ULT, address, x.k(limit)), address, x.k(limit));
    return x.add(x.add(a, x.shli(x.lshri(a, 5u), 2u)), x.k(SHADER_SHADOW_DATA_OFFSET));
}

// A select rather than umin: plain arithmetic is numbered and moved like the shifts around it (dx.op calls
// stay where they are), so a descriptor's handle and shadow reads still share one slot value.
IrVal ti_heap_slot(IrTranslator& x, IrVal address) {
    IrVal slot = x.lshri(address, 5u);
    return x.sel(x.icmp(IR_ICMP_ULT, slot, x.k(SHADER_HEAP_NULL_SLOT)), slot, x.k(SHADER_HEAP_NULL_SLOT));
}

// The shadow is filled by the host only: its reads are numbered across blocks (ir_dxop_invariant), so a
// descriptor's dwords and kind are read once where every use is dominated.
IrVal ti_shadow_raw_load(IrTranslator& x, IrVal offset, u32 mask) {
    x.uses_shadow = true;
    IrVal args[5] = {binding_handle(x, shadow_resource()), offset, ir_undef(x.m, IR_I32), x.k(mask), x.k(4)};
    return ir_dxop_invariant(x.m, DXOP_RawBufferLoad, IR_I32, args, 5);
}

IrVal ti_shadow_raw(IrTranslator& x, IrVal offset) {
    return ir_extract(x.m, ti_shadow_raw_load(x, offset, 1), 0);
}

IrVal ti_shadow_dword(IrTranslator& x, IrVal address) {
    return ti_shadow_raw(x, ti_shadow_at(x, address));
}

IrVal ti_shadow_load(IrTranslator& x, IrVal address, u32 mask) {
    return ti_shadow_raw_load(x, ti_shadow_at(x, address), mask);
}

// The directory too is filled by the host only (see shadow_raw_load).
IrVal ti_directory_raw(IrTranslator& x, IrVal offset, u32 mask) {
    x.t.out->uses_address_directory = true;
    IrVal args[5] = {binding_handle(x, directory_resource(false)), offset, ir_undef(x.m, IR_I32), x.k(mask),
                     x.k(4)};
    return ir_dxop_invariant(x.m, DXOP_RawBufferLoad, IR_I32, args, 5);
}

IrVal ti_directory_dword(IrTranslator& x, IrVal offset) {
    return ir_extract(x.m, ti_directory_raw(x, offset, 1), 0);
}

IrVal ti_directory_misses(IrTranslator& x) {
    x.t.out->uses_miss_record = true;
    return binding_handle(x, directory_resource(true));
}

IrVal ti_root_handle(IrTranslator& x, u32 parameter) {
    x.t.root_used |= 1ull << parameter;
    return binding_handle(x, root_resource(x.t, parameter, x.coherent_views));
}

IrVal ti_heap_handle(IrTranslator& x, IrVal index, const DxilResource& shape, bool nonuniform, u32 offset) {
    // A predicated block (emit_flat) reads its views on paths it isn't on too, from registers that may hold
    // anything there: those read the null view, as heap addresses past the heap do (ti_heap_slot).
    IrVal pred = ir_write_predicate(x.m);
    nonuniform |= x.each_lane;
    if ((pred || x.view_cond) && shape.resource_class == DXIL_CLASS_UAV &&
        (shape.kind == DXIL_KIND_RAW_BUFFER || shape.kind == DXIL_KIND_TYPED_BUFFER)) {
        // Speculative loads must not view a raw null SRV as a typed UAV.
        // Select a compatible resource before applying per-site reachability.
        u32 null_slot = shape.kind == DXIL_KIND_RAW_BUFFER      ? SHADER_NULL_RAW_UAV
                        : shape.component_type == DXIL_COMP_F32 ? SHADER_NULL_FLOAT_UAV
                                                                : SHADER_NULL_UINT_UAV;
        // A slot's format and validity often dominate many PC predicates.
        // Neither selection dereferences the heap.
        IrVal valid = x.ne(index, x.k(SHADER_HEAP_NULL_SLOT));
        if (x.view_cond)
            valid = x.land(x.view_cond, valid);
        index = x.sel(valid, index, x.k(null_slot));
        if (pred)
            index = x.sel(pred, index, x.k(null_slot));
    } else if (pred != IR_NONE) {
        index = x.sel(pred, index, x.k(SHADER_HEAP_NULL_SLOT));
    }
    if (offset)
        index = x.add(index, x.k(offset));
    IrVal handle = x.dx(DXOP_CreateHandleFromHeap, IR_VOID, index, x.kbool(false), x.kbool(nonuniform));
    DxilResource r = shape;
    r.globally_coherent = x.coherent_views && r.resource_class == DXIL_CLASS_UAV;
    return annotate(x, handle, r);
}

IrVal ti_heap_sampler(IrTranslator& x, IrVal index, bool comparison, bool nonuniform) {
    nonuniform |= x.each_lane;
    IrVal handle = x.dx(DXOP_CreateHandleFromHeap, IR_VOID, index, x.kbool(true), x.kbool(nonuniform));
    return annotate(x, handle, sampler_resource(0, comparison));
}

IrVal ti_inline_sampler(IrTranslator& x, u32 index, bool comparison) {
    x.inline_samplers_used |= 1u << index;
    return binding_handle(x, sampler_resource(index, comparison));
}

// --- SCC liveness ------------------------------------------------------------------------------------

// Instructions whose emitters always write SCC (see translate_ir_alu.cpp and emit_scalar_op): where SCC is
// written again before being read, the value an instruction leaves there is dead.
static bool always_writes_scc(const RdnaInst& in) {
    if (in.enc == ENC_SOPC)
        return true;
    if (in.op >= OP_S_CMPK_EQ_I32 && in.op <= OP_S_CMPK_LE_U32)
        return true;
    if ((in.op >= OP_S_AND_B32 && in.op <= OP_S_XNOR_B64) ||
        (in.op >= OP_S_AND_SAVEEXEC_B64 && in.op <= OP_S_XNOR_SAVEEXEC_B64) ||
        (in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32) ||
        (in.op >= OP_S_ANDN1_SAVEEXEC_B64 && in.op <= OP_S_ANDN2_WREXEC_B64))
        return true;
    switch (in.op) {
    case OP_S_NOT_B32:
    case OP_S_NOT_B64:
    case OP_S_WQM_B32:
    case OP_S_WQM_B64:
    case OP_S_ADD_U32:
    case OP_S_SUB_U32:
    case OP_S_ADDC_U32:
    case OP_S_SUBB_U32:
    case OP_S_ADD_I32:
    case OP_S_SUB_I32:
    case OP_S_ADDK_I32:
    case OP_S_MIN_I32:
    case OP_S_MAX_I32:
    case OP_S_MIN_U32:
    case OP_S_MAX_U32:
    case OP_S_ABSDIFF_I32:
    case OP_S_LSHL_B32:
    case OP_S_LSHR_B32:
    case OP_S_ASHR_I32:
    case OP_S_LSHL1_ADD_U32:
    case OP_S_LSHL2_ADD_U32:
    case OP_S_LSHL3_ADD_U32:
    case OP_S_LSHL4_ADD_U32:
    case OP_S_BFE_U32:
    case OP_S_BFE_I32:
    case OP_S_ABS_I32:
    case OP_S_BCNT0_I32_B32:
    case OP_S_BCNT0_I32_B64:
    case OP_S_BCNT1_I32_B32:
    case OP_S_BCNT1_I32_B64:
    case OP_S_LSHL_B64:
    case OP_S_LSHR_B64:
    case OP_S_ASHR_I64:
    case OP_S_BFE_U64:
    case OP_S_BFE_I64:
        return true;
    default:
        return false;
    }
}

static bool reads_scc(const RdnaInst& in) {
    switch (in.op) {
    case OP_S_CBRANCH_SCC0:
    case OP_S_CBRANCH_SCC1:
    case OP_S_CMOV_B32:
    case OP_S_CMOV_B64:
    case OP_S_CMOVK_I32:
    case OP_S_CSELECT_B32:
    case OP_S_CSELECT_B64:
    case OP_S_ADDC_U32:
    case OP_S_SUBB_U32:
        return true;
    default:
        break;
    }
    for (u32 i = 0; i < in.num_src; i++)
        if (in.src[i].kind == OPND_SPECIAL && in.src[i].reg == SRC_SCC)
            return true;
    return false;
}

// Backward liveness of SCC over the block graph: scc_live_after[i] for every instruction.
static bool analyze_scc(IrTranslator& x) {
    const Program& p = x.t.program;
    x.scc_live_after = (u8*)calloc(p.count + 1, 1);
    u8* live_in = (u8*)calloc(p.block_count + 1, 1);
    if (!x.scc_live_after || !live_in) {
        free(live_in);
        return false;
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 b = p.block_count; b-- > 0;) {
            const Block& blk = p.blocks[b];
            bool live = false;
            for (u32 k = 0; k < 2; k++)
                if (blk.next[k] >= 0)
                    live = live || live_in[blk.next[k]];
            for (u32 i = blk.end; i-- > blk.first;) {
                x.scc_live_after[i] = live;
                if (always_writes_scc(p.insts[i]))
                    live = false;
                if (reads_scc(p.insts[i]))
                    live = true;
            }
            if (live != (live_in[b] != 0)) {
                live_in[b] = live;
                changed = true;
            }
        }
    }
    free(live_in);
    return true;
}

// --- memory ordering ---------------------------------------------------------------------------------

// DXIL barrier modes (DXIL.rst, BarrierMode): bits to combine. Graphics stages take BARRIER_UAV_DEVICE alone;
// syncing, group-scope fences and groupshared memory are for stages with groups.
enum : u32 {
    BARRIER_SYNC_GROUP = 1,
    BARRIER_UAV_DEVICE = 2,
    BARRIER_UAV_GROUP = 4,
    BARRIER_GROUPSHARED = 8,
};

static bool has_groups(const Translator& t) {
    return t.info->stage == SHADER_COMPUTE || t.info->stage == SHADER_MESH;
}

static bool program_has_barrier(const Translator& t) {
    const Program& p = t.program;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++)
            if (p.insts[i].enc == ENC_SOPP && p.insts[i].op == OP_S_BARRIER)
                return true;
    }
    return false;
}

// The fence bits and view coherence the program's memory ordering needs (t.writes_memory and friends, see
// find_memory_ordering): waves of a group see each other's stores after a barrier only through a fence on
// unordered access memory, of group scope unless the program also invalidates L1 (console code does that
// to see stores of other groups), then of device scope. Graphics stages have only device-scope fences.
static void plan_memory_ordering(IrTranslator& x) {
    const Translator& t = x.t;
    x.uav_fence = !t.writes_memory                   ? 0u
                  : has_groups(t) && !t.device_scope ? (u32)BARRIER_UAV_GROUP
                                                     : (u32)BARRIER_UAV_DEVICE;
    x.coherent_views = t.coherent_loads;
}

void ti_emit_lds_fence(IrTranslator& x) {
    x.dx(DXOP_Barrier, IR_VOID,
         x.k(x.t.group_waves <= 1 ? BARRIER_SYNC_GROUP | BARRIER_GROUPSHARED : BARRIER_GROUPSHARED));
    x.lds_written = false;
}

void ti_emit_cache_invalidation(IrTranslator& x) {
    if (x.uav_fence && !follows_fence(x.t, x.t.inst_index, has_groups(x.t)))
        x.dx(DXOP_Barrier, IR_VOID, x.k(x.uav_fence));
}

// --- instructions ------------------------------------------------------------------------------------

bool ti_emit_instruction(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    switch (in.enc) {
    case ENC_SOPP:
        switch (in.op) {
        case OP_S_NOP:
        case OP_S_WAITCNT:
        case OP_S_INST_PREFETCH:
        case OP_S_CLAUSE:
        case OP_S_SETPRIO:
        case OP_S_SLEEP:
        case OP_S_WAITCNT_DEPCTR:
        case OP_S_ICACHE_INV:
        case OP_S_TTRACEDATA:
        case OP_S_TTRACEDATA_IMM:
        case OP_S_INCPERFLEVEL:
        case OP_S_DECPERFLEVEL:
            return true; // scheduling and waits don't write MODE
        case OP_S_ROUND_MODE:
            ti_set_mode(x, 1, 0, 4, x.k((u32)in.simm16 & 0xFu)); // MODE bits 3:0 are the round modes
            return true;
        case OP_S_DENORM_MODE:
            ti_set_mode(x, 1, 4, 4, x.k((u32)in.simm16 & 0xFu));
            return true;
        case OP_S_BARRIER:
            if (x.no_barrier && x.no_barrier[x.block])
                return true; // see plan_mesh_barriers
            // Sync the group, fence groupshared memory, and unordered access memory where the program writes
            // any: console code makes its stores visible to the group's other waves with a wait before the
            // barrier (and a near-cache invalidation after it), which DXIL only orders with a fence (graphics
            // stages have no groups to sync).
            if (has_groups(t))
                x.dx(DXOP_Barrier, IR_VOID, x.k(BARRIER_SYNC_GROUP | BARRIER_GROUPSHARED | x.uav_fence));
            x.lds_written = false;
            return true;
        case OP_S_SENDMSG:
            // Mesh shaders tell the hardware how many vertices and primitives the group outputs (m0:
            // primitives << 12 | vertices). Desktop groups declare the most at the start; primitives past
            // the count are never exported, so they stay degenerate.
            if (t.info->stage == SHADER_MESH && (in.simm16 & 0xFF) == SENDMSG_GS_ALLOC_REQ)
                return true;
            return ti_geometry_message(x, in);
        default:
            break; // branches and ends are handled with the blocks
        }
        if (in.op == OP_S_ENDPGM || in.op == OP_S_BRANCH ||
            (in.op >= OP_S_CBRANCH_SCC0 && in.op <= OP_S_CBRANCH_EXECNZ))
            return true;
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    case ENC_SOPK:
        if (in.op >= OP_S_WAITCNT_VSCNT && in.op <= OP_S_WAITCNT_LGKMCNT)
            return true;
        return ti_emit_alu(x, in);
    case ENC_VINTRP:
        return ti_emit_interpolation(x, in);
    case ENC_VOP3:
        if (in.op == OP_V_INTERP_P1LL_F16 || in.op == OP_V_INTERP_P1LV_F16 || in.op == OP_V_INTERP_P2_F16)
            return ti_emit_interpolation(x, in);
        return ti_emit_alu(x, in);
    case ENC_EXP:
        return ti_emit_export(x, in);
    case ENC_DS:
        if (in.op == OP_DS_NOP)
            return true;
        if (ti_is_wave_ds(in.op))
            return ti_emit_wave_ds(x, in);
        return ti_emit_memory(x, in);
    case ENC_SMEM:
    case ENC_MUBUF:
    case ENC_MTBUF:
    case ENC_MIMG:
    case ENC_FLAT:
    case ENC_GLOBAL:
        return ti_emit_memory(x, in);
    default:
        return ti_emit_alu(x, in);
    }
}

// Masks a vector instruction reads as data, as bits: ballots before the halves (hoist_mask_reads), so that
// the second half reads what the first one did. Scalars it reads that its own lane mask result overwrites
// are read before the halves too: the first half's result must not reach the second half's operand.
static void hoist_mask_reads(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    x.hoisted_count = 0;
    if (!is_valu(in))
        return;
    for (u32 j = 0; j < in.num_src && !t.failed; j++) {
        const RdnaOperand& o = in.src[j];
        if (!is_scalar_register(o) || mask_position(in, j))
            continue;
        for (u32 k = 0; k < (o.count ? o.count : 1u); k++) {
            u32 reg = (o.reg + k) & 127;
            bool mask = ti_sgpr_is_mask(x, reg);
            // Two lanes per thread: the first half's mask result would be read by the second half.
            bool overwritten = t.lanes == 2 && !mask && writes_sgpr(in, reg);
            bool known = false;
            for (u32 h = 0; h < x.hoisted_count; h++)
                known = known || x.hoisted_reg[h] == reg;
            if ((!mask && !overwritten) || known)
                continue;
            if (x.hoisted_count == TI_MAX_HOISTED) {
                translator_fail(t, "too many lane masks read as data at 0x%x", in.offset);
                return;
            }
            x.hoisted_reg[x.hoisted_count] = (u8)reg;
            x.hoisted_bits[x.hoisted_count++] =
                overwritten ? ti_register_data(x, t.tags.sgpr[reg], ti_sgpr(x, reg), false)
                            : ti_mask_bits(x, ti_sgpr(x, reg), mask_tag_part(t, t.tags.sgpr[reg]));
        }
    }
}

// A per-lane instruction with exact lanes: once per half.
static void emit_lanes(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    hoist_mask_reads(x, in);
    t.in_lane_op = true;
    for (u32 h = 0; h < t.lanes && !t.failed; h++) {
        t.half = (u8)h;
        ti_emit_instruction(x, in);
    }
    t.in_lane_op = false;
    t.half = 0;
    x.hoisted_count = 0;
}

static bool inst_writes_exec(const RdnaInst& in) {
    for (u32 d = 0; d < 2; d++)
        if (in.dst[d].kind == OPND_SPECIAL &&
            (in.dst[d].reg == SRC_EXEC_LO || in.dst[d].reg == SRC_EXEC_HI))
            return true;
    if ((in.op >= OP_S_AND_SAVEEXEC_B64 && in.op <= OP_S_ANDN2_WREXEC_B64) ||
        (in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32))
        return true;
    return in.op == OP_S_WQM_B32 || in.op == OP_S_WQM_B64 || in.op == OP_S_QUADMASK_B32 ||
           in.op == OP_S_QUADMASK_B64;
}

static bool is_pure_lane_local_valu(const RdnaInst& in) {
    if (in.has_dpp || in.has_sdwa || inst_writes_exec(in))
        return false;
    RdnaEncoding base = rdna_op_encoding(in.op);
    if (base != ENC_VOP1 && base != ENC_VOP2 && base != ENC_VOPC && base != ENC_VOP3 && base != ENC_VOP3P)
        return false;
    switch (in.op) {
    case OP_V_READFIRSTLANE_B32:
    case OP_V_READLANE_B32:
    case OP_V_WRITELANE_B32:
    case OP_V_SWAP_B32:
    case OP_V_PERMLANE16_B32:
    case OP_V_PERMLANEX16_B32:
    case OP_V_DIV_SCALE_F32:
    case OP_V_DIV_SCALE_F64:
        return false;
    default:
        break;
    }
    return true;
}

static bool is_cmpx(const RdnaInst& in) {
    return !in.has_dpp && !in.has_sdwa && rdna_op_encoding(in.op) == ENC_VOPC &&
           strstr(rdna_op_name(in.op), "_cmpx_") != nullptr;
}

// Whether block `b` is a loop giving each descriptor its lanes pick a pass of its own, as the console needs:
//   loop: v_readfirstlane sN, vI; v_cmpx_eq sN, vI; (descriptor loads by sN, reads through them);
//         s_andn2_wrexec sM, sM; s_cbranch_execnz loop
// with sM the EXEC the loop starts with, and no scalar result used after it.
static bool descriptor_loop(const Translator& t, u32 b) {
    const Program& p = t.program;
    const Block& blk = p.blocks[b];
    if (blk.end - blk.first < 5 || blk.next[0] != (s32)b || blk.next[1] < 0)
        return false;
    const RdnaInst &pick = p.insts[blk.first], &match = p.insts[blk.first + 1];
    const RdnaInst &rest = p.insts[blk.end - 2], &back = p.insts[blk.end - 1];
    if (back.op != OP_S_CBRANCH_EXECNZ ||
        rest.op != (t.wave32 ? OP_S_ANDN2_WREXEC_B32 : OP_S_ANDN2_WREXEC_B64) ||
        rest.dst[0].kind != OPND_SGPR || rest.src[0].kind != OPND_SGPR || rest.src[0].reg != rest.dst[0].reg)
        return false;
    if (pick.op != OP_V_READFIRSTLANE_B32 || pick.has_dpp || pick.has_sdwa || pick.dst[0].kind != OPND_SGPR ||
        pick.src[0].kind != OPND_VGPR || match.op != OP_V_CMPX_EQ_U32 || match.has_dpp || match.has_sdwa)
        return false;
    bool swapped = match.src[0].kind == OPND_VGPR;
    const RdnaOperand &picked = match.src[swapped], &own = match.src[!swapped];
    if (picked.kind != OPND_SGPR || picked.reg != pick.dst[0].reg || own.kind != OPND_VGPR ||
        own.reg != pick.src[0].reg)
        return false;
    // The one way in saves EXEC to sM last.
    u32 mask = rest.dst[0].reg, from = ~0u;
    for (u32 i = 0; i < p.block_count; i++)
        for (s32 next : p.blocks[i].next)
            if (next == (s32)b && i != b && t.block_reached[i]) {
                if (from != ~0u && from != i)
                    return false;
                from = i;
            }
    if (from == ~0u)
        return false;
    for (u32 i = p.blocks[from].end;; i--) {
        if (i == p.blocks[from].first)
            return false;
        const RdnaInst& in = p.insts[i - 1];
        if (in.op == (t.wave32 ? OP_S_MOV_B32 : OP_S_MOV_B64) && in.dst[0].kind == OPND_SGPR &&
            in.dst[0].reg == mask && in.src[0].kind == OPND_SPECIAL && in.src[0].reg == SRC_EXEC_LO)
            break;
        if (inst_writes_exec(in) || is_cmpx(in) || writes_sgpr(in, mask) ||
            (!t.wave32 && writes_sgpr(in, mask + 1)))
            return false;
    }
    TagState tags = t.block_entry[b];
    u32 width = t.wave32 ? 1 : 2;
    for (u32 i = blk.first; i < blk.end - 2; i++) {
        const RdnaInst& in = p.insts[i];
        // EXEC is the matching group, sM the remaining lanes, and SCC changes on the back edge.
        // None of those values can be reconstructed by executing the body once.
        if (reads_any(in, mask, width) || reads_any(in, SRC_EXEC_LO, 2))
            return false;
        for (u32 s = 0; s < in.num_src; s++)
            if (in.src[s].kind == OPND_SPECIAL && (in.src[s].reg == SRC_SCC || in.src[s].reg == SRC_EXECZ))
                return false;
        for (const RdnaOperand& dst : in.dst) {
            if (!is_scalar_register(dst))
                continue;
            for (u32 j = 0; j < (dst.count ? dst.count : 1u); j++) {
                u32 r = (dst.reg + j) & 127;
                if (r < SRC_EXEC_LO && (r - mask < width || sgpr_live_in(t, (u32)blk.next[1], r) ||
                                        sgpr_live_in(t, b, r)))
                    return false;
            }
        }
        tags_transfer(t, tags, in, i);
        if (i < blk.first + 2 || in.op == OP_S_NOP || in.op == OP_S_WAITCNT || in.op == OP_V_NOP)
            continue;
        if (in.enc == ENC_SMEM) { // descriptors alone: other loads read memory once for the whole wave
            if (in.dst[0].kind != OPND_SGPR || !in.dst[0].count)
                return false;
            for (u32 r = 0; r < in.dst[0].count; r++)
                if (!heap_loaded(tags.sgpr[(in.dst[0].reg + r) & 127]))
                    return false;
        } else if (in.enc == ENC_MUBUF || in.enc == ENC_MTBUF || in.enc == ENC_MIMG) {
            if (stores_data(in) || is_cache_invalidation(in.op) || in.mem.lds ||
                in.op == OP_IMAGE_BVH_INTERSECT_RAY || in.op == OP_IMAGE_BVH64_INTERSECT_RAY)
                return false;
        } else {
            if (!is_pure_lane_local_valu(in) || in.dst[0].kind != OPND_VGPR || in.dst[1].kind != OPND_NONE)
                return false;
            for (u32 s = 0; s < in.num_src; s++)
                if (mask_position(in, s))
                    return false;
        }
    }
    return true;
}

// Desktop shaders index the heap by a value of each lane (NonUniformResourceIndex), and the driver makes the
// loop its GPU needs. Translated as it is, the console's loop needs wave operations over every lane to pick
// and match a value, and hides what it is for from the driver. So its body is emitted once, for all lanes:
// its scalar registers hold a value per lane.
static void flatten_descriptor_loops(Translator& t) {
    if (t.lanes != 1) // two console lanes in one would share the registers
        return;
    Program& p = t.program;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b] || !descriptor_loop(t, b))
            continue;
        Block& blk = p.blocks[b];
        for (u32 i = blk.first; i < blk.end - 2; i++)
            p.insts[i].each_lane = true;
        u32 dropped[] = {blk.first + 1, blk.end - 1}; // EXEC stays as it is; no second pass
        for (u32 i : dropped) {
            u32 offset = p.insts[i].offset;
            p.insts[i] = {};
            p.insts[i].op = OP_S_NOP;
            p.insts[i].enc = ENC_SOPP;
            p.insts[i].offset = offset;
        }
        blk.next[0] = blk.next[1];
        blk.next[1] = -1;
    }
}

static bool is_lazy_safe_mem_read(const RdnaInst& in) {
    if (in.has_dpp || in.has_sdwa || inst_writes_exec(in))
        return false;
    if (in.enc == ENC_MUBUF || in.enc == ENC_MTBUF)
        return !in.mem.lds && !in.mem.tfe && !is_store(in.op) && !is_buffer_atomic(in.op) &&
               !is_cache_invalidation(in.op);
    if (in.enc == ENC_MIMG) {
        if (in.mem.tfe || in.mem.lwe || is_image_atomic(in.op))
            return false;
        ImageForm form = image_form(in.op);
        return !form.store && (form.load || form.gather || in.op == OP_IMAGE_GET_RESINFO ||
                               (form.sample && (form.lod || form.lod_zero || form.grad)));
    }
    return false;
}

static bool is_scalar_non_exec(const RdnaInst& in) {
    if (inst_writes_exec(in))
        return false;
    RdnaEncoding base = rdna_op_encoding(in.op);
    if (base == ENC_SOP1 || base == ENC_SOP2 || base == ENC_SOPC || base == ENC_SOPK || base == ENC_SMEM)
        return true;
    if (base == ENC_SOPP)
        return in.op == OP_S_NOP || in.op == OP_S_WAITCNT || in.op == OP_S_WAITCNT_VSCNT ||
               in.op == OP_S_WAITCNT_DEPCTR;
    return false;
}

void ti_emit_one(IrTranslator& x, u32 i) {
    Translator& t = x.t;
    const RdnaInst& in = t.program.insts[i];
    t.inst_offset = in.offset;
    t.inst_index = i;
    tags_prepare(t.tags, in);
    t.copying = copies_tags(t, t.tags, in, i);
    t.write_all_lanes = t.lane_write[i] != 0;
    t.lane_written = 0;
    x.scc_live = x.scc_live_after[i] != 0;
    x.each_lane = in.each_lane;
    bool lazy_ok = (x.guard_join == IR_NO_BLOCK) &&
                   (is_pure_lane_local_valu(in) || is_lazy_safe_mem_read(in) || is_cmpx(in));
    bool keep_lazy = lazy_ok || ((x.guard_join == IR_NO_BLOCK) && is_scalar_non_exec(in));
    if (!keep_lazy)
        ti_flush_lazy_vgprs(x);
    x.lazy_vgpr_ok = lazy_ok;
    if (!t.exact || whole_wave(t, in))
        ti_emit_instruction(x, in);
    else
        emit_lanes(x, in);
    if (inst_writes_exec(in))
        x.write_miss_cache_count = 0; // EXEC changed: no (descriptor, active) dedup may span it
    x.lazy_vgpr_ok = false;
    t.write_all_lanes = false;
    if (x.guard_join != IR_NO_BLOCK) {
        translator_fail(t, "IR: %s at 0x%x left a guard open", rdna_op_name(in.op), in.offset);
        return;
    }
    if (!lane_write_complete(t, in, t.lane_written))
        t.lane_check_failed = true;
    tags_transfer(t, t.tags, in, i);
}

// IrTranslator::lds_written where block `b` ends, from `written` where it starts: as emit_lds and s_barrier
// change it.
static bool lds_written_after(const Translator& t, u32 b, bool written) {
    const Block& blk = t.program.blocks[b];
    for (u32 i = blk.first; i < blk.end; i++) {
        const RdnaInst& in = t.program.insts[i];
        bool reads, writes;
        ti_lds_effect(in, &reads, &writes);
        if (reads && written)
            written = false; // the fence before the read
        if (writes)
            written = true;
        if (in.enc == ENC_SOPP && in.op == OP_S_BARRIER)
            written = false;
    }
    return written;
}

// Where each block starts, whether LDS may have been written since the last fence on some path into it
// (IrTranslator::lds_written_at): blocks are emitted in reverse postorder, so the state as emission leaves it
// would miss writes reaching a block over a loop's back edge, or past a fence on another path into a join.
// Iterated to a fixed point (the state only grows; one pass for programs without loops).
static void plan_lds_fences(IrTranslator& x, const u32* rpo, u32 reached) {
    const Translator& t = x.t;
    if (x.lds == ~0u)
        return;
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 i = 0; i < reached; i++) {
            u32 b = rpo[i];
            bool out = lds_written_after(t, b, x.lds_written_at[b] != 0);
            for (u32 k = 0; k < 2 && out; k++) {
                s32 next = t.program.blocks[b].next[k];
                if (next >= 0 && !x.lds_written_at[next]) {
                    x.lds_written_at[next] = 1;
                    changed = true;
                }
            }
        }
    }
}

// Mesh shaders' barriers order their lanes' LDS accesses; the console's output allocation request needs them
// too, but the desktop doesn't. One lane sends that request, and what it dominates (the path for counts out
// of range) runs in that lane alone: a group barrier there would hang the desktop GPU, where the console's
// barrier counts waves, not places in the code. Those blocks' barriers are left out, and every barrier of a
// mesh shader without LDS. A request in the entry block is no such path: every lane runs what follows.
// Without the memory, nothing is marked.
static void plan_mesh_barriers(IrTranslator& x) {
    const Translator& t = x.t;
    const Program& p = t.program;
    if (t.info->stage != SHADER_MESH || !x.no_barrier)
        return;
    if (!t.info->lds_bytes) {
        memset(x.no_barrier, 1, p.block_count);
        return;
    }
    u32* stack = (u32*)malloc(p.block_count * sizeof(u32));
    u8* seen = (u8*)malloc(p.block_count);
    if (!stack || !seen) {
        free(stack);
        free(seen);
        return;
    }
    for (u32 a = 1; a < p.block_count; a++) {
        bool alloc = false;
        for (u32 i = p.blocks[a].first; i < p.blocks[a].end && !alloc; i++) {
            const RdnaInst& in = p.insts[i];
            alloc = in.enc == ENC_SOPP && in.op == OP_S_SENDMSG && (in.simm16 & 0xF) == SENDMSG_GS_ALLOC_REQ;
        }
        if (!alloc)
            continue;
        // The blocks reached from the entry without passing block a: the others (a included) it dominates.
        memset(seen, 0, p.block_count);
        u32 top = 0;
        seen[0] = 1;
        stack[top++] = 0;
        while (top) {
            u32 b = stack[--top];
            for (u32 k = 0; k < 2; k++) {
                s32 next = p.blocks[b].next[k];
                if (next >= 0 && (u32)next != a && !seen[next]) {
                    seen[next] = 1;
                    stack[top++] = (u32)next;
                }
            }
        }
        for (u32 b = 0; b < p.block_count; b++)
            if (!seen[b])
                x.no_barrier[b] = 1;
    }
    free(stack);
    free(seen);
}

static void start_body(IrTranslator& x, u32 b) {
    x.t.tags = x.t.block_entry[b];
    x.block = b;
    x.lds_written = x.lds_written_at[b] != 0;
    x.lazy_count = 0;
    x.lazy_vgpr_ok = false;
    x.each_lane = false;
}

// Instructions [first, end), carrying the incoming register tags through the range.
static void emit_range(IrTranslator& x, u32 first, u32 end) {
    u32 count = end > first ? end - first : 0;
    u8 stack_emitted[1024];
    u8* emitted = count <= ARRAY_COUNT(stack_emitted) ? stack_emitted : (u8*)calloc(count, 1);
    if (emitted && count <= ARRAY_COUNT(stack_emitted))
        memset(emitted, 0, count);
    for (u32 i = first; i < end && !x.t.failed;) {
        if (emitted && emitted[i - first]) {
            i++;
            continue;
        }
        // Reads whose view a descriptor's kind decides go in runs under one branch on it, image loads,
        // stores and gathers in runs under one branch on the type of value their view holds.
        if (!ti_emit_view_region(x, i, end, first, emitted, &i) &&
            !ti_emit_element_region(x, i, end, first, emitted, &i))
            ti_emit_one(x, i++);
    }
    if (emitted && emitted != stack_emitted)
        free(emitted);
    ti_flush_lazy_vgprs(x);
}

static void emit_block_body(IrTranslator& x, u32 b) {
    const Block& blk = x.t.program.blocks[b];
    start_body(x, b);
    emit_range(x, blk.first, blk.end);
}

// --- control flow ------------------------------------------------------------------------------------

// Join conversions on the edge to block `next` (emit_join_conversions), with t.tags the state where the
// current block ends; with `emitting` false, only whether there are any.
static bool join_conversions(IrTranslator& x, s32 next, bool emitting) {
    Translator& t = x.t;
    if (next < 0)
        return false;
    const TagState& entry = t.block_entry[next];
    bool any = false;
    for (u32 r = 0; r < 128; r++) {
        if (!sgpr_live_in(t, (u32)next, r))
            continue;
        if (join_converts(t.tags.sgpr[r]) && !heap_loaded(entry.sgpr[r]) &&
            sgpr_value_live_in(t, (u32)next, r)) {
            any = true;
            if (emitting)
                write_var(x, x.sgpr_var[r], ti_shadow_dword(x, ti_sgpr(x, r)));
        } else if (r != SRC_EXEC_LO && r != SRC_EXEC_HI && edge_converts(t, t.tags.sgpr[r], entry.sgpr[r])) {
            any = true;
            if (emitting)
                write_var(x, x.sgpr_var[r], ti_mask_bits(x, ti_sgpr(x, r), mask_tag_part(t, t.tags.sgpr[r])));
        }
    }
    // Vector registers: every lane (see tags_merge).
    for (u32 r = 0; r < 256; r++) {
        if (t.spill_slot[r] != 0xFF || !join_converts(t.tags.vgpr[r]) || heap_loaded(entry.vgpr[r]))
            continue;
        any = true;
        if (emitting)
            for (u32 half = 0; half < t.lanes; half++)
                write_var(x, x.vgpr_var[r][half], ti_shadow_dword(x, ti_vgpr_half(x, r, half)));
    }
    for (u32 slot = 0; slot < t.spill_vgpr_count; slot++)
        for (u32 lane = 0; lane < 64; lane++) {
            if (!(t.spill_lanes[slot] & (1ull << lane)))
                continue;
            Tag out = t.tags.spill_tag[slot][lane], in = entry.spill_tag[slot][lane];
            if (join_converts(out) && !heap_loaded(in)) {
                any = true;
                if (emitting)
                    write_var(x, x.spill_var[slot][lane], ti_shadow_dword(x, ti_spill(x, slot, lane)));
            } else if (edge_converts(t, out, in)) {
                any = true;
                if (emitting)
                    write_var(x, x.spill_var[slot][lane],
                              ti_mask_bits(x, ti_spill(x, slot, lane), mask_tag_part(t, out)));
            }
        }
    return any;
}

static bool program_has_flat_ops(const Program& p) {
    for (u32 i = 0; i < p.count; i++)
        if (p.insts[i].enc == ENC_FLAT || p.insts[i].enc == ENC_GLOBAL)
            return true;
    return false;
}

// The program's end as a jump target. Where outputs or deferred directory misses are flushed there,
// it is filled once every block that jumps to it is (build).
static IrBlock exit_block(IrTranslator& x) {
    if (x.exit_block == IR_NO_BLOCK) {
        IrBlock current = ir_current_block(x.m);
        x.exit_block = ir_block(x.m);
        if (!x.ends_at_exit) {
            ir_set_block(x.m, x.exit_block);
            ir_ret(x.m);
            ir_set_block(x.m, current);
        }
    }
    return x.exit_block;
}

// The condition (i1) under which the jump ending a block is taken (branch_condition).
static IrVal branch_taken(IrTranslator& x, const RdnaInst& in) {
    switch (in.op) {
    case OP_S_CBRANCH_SCC0:
        return x.lnot(ti_scc(x));
    case OP_S_CBRANCH_SCC1:
        return ti_scc(x);
    case OP_S_CBRANCH_VCCZ:
        return x.lnot(ti_mask_nonzero(x, SRC_VCC_LO));
    case OP_S_CBRANCH_VCCNZ:
        return ti_mask_nonzero(x, SRC_VCC_LO);
    case OP_S_CBRANCH_EXECZ:
        return x.lnot(ti_mask_nonzero(x, SRC_EXEC_LO));
    case OP_S_CBRANCH_EXECNZ:
        return ti_mask_nonzero(x, SRC_EXEC_LO);
    default:
        return x.kbool(true);
    }
}

// An edge emitted: its target is sealed once every edge into it is.
static void edge_done(IrTranslator& x, s32 next) {
    if (next < 0)
        return;
    if (++x.edges_emitted[next] == x.edges_expected[next])
        ir_seal(x.m, x.block_ir[next]);
}

// --- loop caps ---------------------------------------------------------------------------------------
//
// Each loop with a cap (flow_block_order) counts the runs of its body in a variable: zeroed on every edge
// entering the header, stepped on every edge going back to it, where the cap is tested too. Branches are
// uniform, so the variable is the whole wave's. A wave at the cap goes to the capped block instead of the
// header (see emit_capped).

// Whether the edge from program block `from` to block `to` goes back to the header of a capped loop.
static bool capped_back_edge(const IrTranslator& x, u32 from, s32 to) {
    return to >= 0 && x.loop_cap[to] && x.rpo_index[to] <= x.rpo_index[from];
}

// Before the jump ending block `b`: the counters of the capped loops it enters start at 0.
static void enter_loops(IrTranslator& x, u32 b) {
    const Block& blk = x.t.program.blocks[b];
    for (u32 k = 0; k < 2; k++) {
        s32 next = blk.next[k];
        if (next >= 0 && x.loop_cap[next] && !capped_back_edge(x, b, next))
            ir_var_write(x.m, x.loop_counter[next], x.k(0));
    }
}

static IrBlock capped_block(IrTranslator& x) {
    if (x.capped_block == IR_NO_BLOCK)
        x.capped_block = ir_block(x.m);
    return x.capped_block;
}

// The jump back to capped header `h` (ending the current block): one more run of the body, unless that
// passes the cap.
//
// The compare deciding a way out of the loop headed by `h` with latch `b`, for the loop cap report: the first
// block placed between them in the reverse postorder (the loop's body) that leaves that span on SCC, if its
// last scalar instruction is a 32-bit compare of data. nullptr if there is none.
static const RdnaInst* block_exit_compare(const Program& p, const u32* pos, u32 b, s32 h) {
    u32 lo = pos[h], hi = pos[b];
    for (u32 k = 0; k < p.block_count; k++) {
        const Block& blk = p.blocks[k];
        const RdnaInst& last = p.insts[blk.end - 1];
        if (pos[k] < lo || pos[k] > hi ||
            (last.op != OP_S_CBRANCH_SCC0 && last.op != OP_S_CBRANCH_SCC1))
            continue;
        bool leaves = false;
        for (u32 j = 0; j < 2; j++)
            leaves =
                leaves || blk.next[j] < 0 || pos[blk.next[j]] < lo || pos[blk.next[j]] > hi;
        if (!leaves)
            continue;
        for (u32 i = blk.end - 1; i-- > blk.first;) {
            const RdnaInst& in = p.insts[i];
            if (in.enc != ENC_SOP1 && in.enc != ENC_SOP2 && in.enc != ENC_SOPC && in.enc != ENC_SOPK)
                continue;
            bool data = in.num_src == 2 && in.src[0].kind != OPND_SPECIAL && in.src[1].kind != OPND_SPECIAL;
            if (in.op >= OP_S_CMP_EQ_I32 && in.op <= OP_S_CMP_LE_U32 && data)
                return &in;
            break;
        }
    }
    return nullptr;
}

static const RdnaInst* exit_compare(IrTranslator& x, u32 b, s32 h) {
    return block_exit_compare(x.t.program, x.rpo_index, b, h);
}

struct FlatCapProof {
    u32 header[2], limit[2], compare[2];
};

// A latch's packet is observable. Compare the selected guest comparison (and hence its
// operands) as well as the bound and the header, not just the presence of a backedge.
static bool flat_cap_proof(const Translator& t, FlatCapProof* proof) {
    const Program& p = t.program;
    u32* scratch = (u32*)calloc(3ull * (p.block_count + 1), sizeof(u32));
    if (!scratch)
        return false;
    u32* pos = scratch + p.block_count + 1;
    u32* caps = pos + p.block_count + 1;
    u32 reached = 0;
    bool reducible = false;
    bool ok = !flow_block_order(t, scratch, &reached, caps, &reducible) && reducible;
    for (u32 i = 0; ok && i < reached; ++i)
        pos[scratch[i]] = i;
    for (u32 i = 0; ok && i < reached; ++i) {
        u32 b = scratch[i];
        for (u32 k = 0; k < 2; ++k) {
            s32 h = p.blocks[b].next[k];
            if (h < 0 || pos[h] > i)
                continue;
            const RdnaInst* cmp = caps[h] ? block_exit_compare(p, pos, b, h) : nullptr;
            proof[b].header[k] = (u32)h + 1;
            proof[b].limit[k] = caps[h];
            proof[b].compare[k] = cmp ? cmp->offset + 1 : 0;
        }
    }
    free(scratch);
    return ok;
}

struct FlatBlock;
static void prune_flat_latch(IrTranslator& x, const FlatBlock* f, u32 h);

static void emit_latch(IrTranslator& x, u32 b, s32 h, const FlatBlock* f = nullptr) {
    u32 cap = x.loop_cap[h];
    IrVal runs = x.add(ir_var_read(x.m, x.loop_counter[h]), x.k(1));
    ir_var_write(x.m, x.loop_counter[h], runs);
    // The loop the capped block notes if the wave leaves from here (only the capped block reads these).
    ir_var_write(x.m, x.capped_site, x.k(x.t.program.insts[x.t.program.blocks[h].first].offset));
    ir_var_write(x.m, x.capped_info, x.k(loop_cap_info(x.t, cap)));
    // And the operands of the compare deciding the way out (a counter and its bound, usually), as they are.
    const RdnaInst* compare = exit_compare(x, b, h);
    x.capped_compares = x.capped_compares || compare;
    ir_var_write(x.m, x.capped_compare[0], compare ? ti_raw_operand(x, *compare, 0, 0) : x.k(0));
    ir_var_write(x.m, x.capped_compare[1], compare ? ti_raw_operand(x, *compare, 1, 0) : x.k(0));
    ir_var_write(x.m, x.capped_compare[2], x.k(compare ? compare->offset + 1 : 0));
    if (f)
        prune_flat_latch(x, f, h);
    ir_cbr(x.m, x.icmp(IR_ICMP_ULT, runs, x.k(cap)), x.block_ir[h], capped_block(x));
}

// Notes a wave hitting a loop's iteration cap in the program's miss record entry (SHADER_LOOP_CAP_OFFSET,
// claimed as note_read_only_store claims write miss entries).
static void emit_note_loop_cap(IrTranslator& x, IrVal cap_site, IrVal cap_info, const IrVal cmp[3],
                               bool has_compares) {
    IrModule* m = x.m;
    IrBlock first = ir_block(m), owned = ir_block(m), join = ir_block(m);
    ir_cbr(m, ti_first_active_lane(x, ti_exec_cond(x)), first, join);
    ir_seal(m, first);
    ir_set_block(m, first);
    IrVal handle = ti_directory_misses(x);
    IrVal undef = ir_undef(m, IR_I32);
    u32 entry = loop_cap_entry(x.t), tag = x.t.code_tag;
    IrVal claim[6] = {handle, x.k(entry), undef, undef, x.k(0), x.k(tag)};
    IrVal owner = ir_dxop(m, DXOP_AtomicCompareExchange, IR_I32, claim, 6);
    IrVal mine = x.lor(x.eq(owner, x.k(0)), x.eq(owner, x.k(tag)));
    ir_cbr(m, mine, owned, join);
    ir_seal(m, owned);
    ir_set_block(m, owned);
    IrVal hits[6] = {handle, x.k(DX_ATOMIC_ADD), x.k(entry + 4), undef, undef, x.k(1)};
    ir_dxop(m, DXOP_AtomicBinOp, IR_I32, hits, 6);
    IrVal site[6] = {handle, x.k(entry + 8), undef, undef, x.k(0), x.add(cap_site, x.k(1))};
    ir_dxop(m, DXOP_AtomicCompareExchange, IR_I32, site, 6);
    IrVal info[6] = {handle, x.k(entry + 12), undef, undef, x.k(0), cap_info};
    ir_dxop(m, DXOP_AtomicCompareExchange, IR_I32, info, 6);
    for (u32 i = 0; i < 3 && has_compares; i++) {
        IrVal value[6] = {handle, x.k(entry + 16 + 4 * i), undef, undef, x.k(0), cmp[i]};
        ir_dxop(m, DXOP_AtomicCompareExchange, IR_I32, value, 6);
    }
    ir_br(m, join);
    ir_seal(m, join);
    ir_set_block(m, join);
}

// The capped block, once every latch jumps to it: the wave's first lane notes the program and the loop in
// its miss record entry (SHADER_LOOP_CAP_OFFSET, claimed as note_read_only_store claims write miss
// entries), then the wave skips the rest of the program: pixel shaders discard every lane, and every stage
// goes to the program's end (where graphics stages store their outputs as they are). That is a block after
// the loop, not a return inside it: mesh shaders returning from within a loop can lose the group's outputs
// on some drivers, so their program ends all jump to that block as well (ends_at_exit).
static void emit_capped(IrTranslator& x) {
    IrModule* m = x.m;
    ir_seal(m, x.capped_block);
    ir_set_block(m, x.capped_block);
    IrVal cmp[3] = {
        x.capped_compares ? ir_var_read(m, x.capped_compare[0]) : x.k(0),
        x.capped_compares ? ir_var_read(m, x.capped_compare[1]) : x.k(0),
        x.capped_compares ? ir_var_read(m, x.capped_compare[2]) : x.k(0),
    };
    emit_note_loop_cap(x, ir_var_read(m, x.capped_site), ir_var_read(m, x.capped_info), cmp,
                       x.capped_compares);
    if (x.t.info->stage == SHADER_PIXEL) {
        ti_flush_directory_miss(x, IR_NONE, true);
        x.dx(DXOP_Discard, IR_VOID, x.kbool(true));
    }
    ir_br(m, exit_block(x));
}

// Where an arm of a conditional jump from block `b` goes: the target, or an edge block converting registers
// (or stepping a loop's counter) first. Edge blocks are filled after the jump (they need their predecessor's
// edge to read variables).
static IrBlock arm_target(IrTranslator& x, u32 b, s32 next, IrBlock* edge, bool skip_cap = false) {
    *edge = IR_NO_BLOCK;
    if (next < 0)
        return exit_block(x);
    if (!join_conversions(x, next, false) && (skip_cap || !capped_back_edge(x, b, next)))
        return x.block_ir[next];
    *edge = ir_block(x.m);
    return *edge;
}

static void fill_edge(IrTranslator& x, u32 b, IrBlock edge, s32 next, bool skip_cap = false) {
    if (edge == IR_NO_BLOCK)
        return;
    ir_seal(x.m, edge);
    ir_set_block(x.m, edge);
    join_conversions(x, next, true);
    if (!skip_cap && capped_back_edge(x, b, next))
        emit_latch(x, b, next);
    else
        ir_br(x.m, x.block_ir[next]);
}

// EXECZ may skip a run of operations that have no observable effect on an
// empty EXEC. Only consider a forward, acyclic, contiguous chain of matching
// exits. Every scalar mask write in the suffix must be dead at the common
// join, and no vector instruction may bypass EXEC. A zero mask remains zero
// through CMPX. Retain the join's original restoration and all other edges.
static bool elide_empty_exec_suffix(IrTranslator& x, u32 b) {
    const Translator& t = x.t;
    const Program& p = t.program;
    const Block& from = p.blocks[b];
    const RdnaInst& branch = p.insts[from.end - 1];
    if (!native_wave64(t) || t.info->stage != SHADER_COMPUTE || t.ray_tracing || t.info->gfx7 || x.flat || x.break_at_cap ||
        branch.op != OP_S_CBRANCH_EXECZ || from.next[0] <= (s32)b || from.next[1] != (s32)b + 1)
        return false;
    u32 join = (u32)from.next[0];
    if (join - b > 128 || p.blocks[join].first - from.end > 512 ||
        x.rpo_index[join] <= x.rpo_index[b] || x.loop_cap[join] ||
        join_conversions(x, from.next[0], false) || join_conversions(x, from.next[1], false))
        return false;
    auto dead = [&](u32 reg) {
        return reg < SRC_EXEC_LO && !sgpr_live_in(t, join, reg);
    };
    auto dead_pair = [&](const RdnaOperand& d) {
        return d.kind == OPND_SGPR && d.count == 2 && dead(d.reg) && dead(d.reg + 1);
    };
    for (u32 j = b + 1; j < join; ++j) {
        const Block& blk = p.blocks[j];
        // Its only ways out are the same EXECZ exit or the next block.
        if (!t.block_reached[j] || x.rpo_index[j] <= x.rpo_index[b] || x.loop_cap[j])
            return false;
        if (blk.next[0] != (s32)j + 1 && blk.next[0] != (s32)join)
            return false;
        if (blk.next[1] >= 0 && blk.next[1] != (s32)j + 1)
            return false;
        TagState tags = t.block_entry[j];
        for (u32 k = blk.first; k < blk.end; ++k) {
            const RdnaInst& in = p.insts[k];
            if (in.has_dpp || in.has_sdwa || in.dst[1].kind != OPND_NONE)
                return false;
            if (in.op == OP_S_CBRANCH_EXECZ) {
                if (k + 1 != blk.end || blk.next[0] != (s32)join || blk.next[1] != (s32)j + 1)
                    return false;
            } else if (in.op == OP_S_MOV_B64) {
                if (!dead_pair(in.dst[0]) || in.src[0].kind != OPND_SPECIAL || in.src[0].reg != SRC_EXEC_LO ||
                    in.src[0].count != 2)
                    return false;
            } else if (in.op == OP_V_CMPX_NE_U32 || in.op == OP_V_CMP_EQ_U32 || in.op == OP_V_CMP_NE_U32 ||
                       in.op == OP_V_MOV_B32 || in.op == OP_V_CNDMASK_B32) {
                // No descriptor shadow reads or cross-lane operations in this suffix.
                for (u32 n = 0; n < in.num_src; n++) {
                    const RdnaOperand& v = in.src[n];
                    if (v.kind == OPND_VGPR) {
                        if (v.count != 1 || tag_kind(tags.vgpr[v.reg & 255]) != TAG_NONE ||
                            t.spill_slot[v.reg & 255] != 0xFF)
                            return false;
                    } else if (v.kind != OPND_INLINE && v.kind != OPND_LITERAL &&
                               !(in.op == OP_V_CNDMASK_B32 && n == 2 && v.kind == OPND_SPECIAL && v.reg == SRC_VCC_LO &&
                                 !heap_loaded(tags.sgpr[SRC_VCC_LO]) && !heap_loaded(tags.sgpr[SRC_VCC_HI])))
                        return false;
                }
                if (in.op == OP_V_CMP_EQ_U32 || in.op == OP_V_CMP_NE_U32) {
                    if (in.dst[0].kind == OPND_SPECIAL && in.dst[0].reg == SRC_VCC_LO) {
                        if (!dead(SRC_VCC_LO) || !dead(SRC_VCC_HI)) return false;
                    } else if (!dead_pair(in.dst[0])) return false;
                } else if (in.op != OP_V_CMPX_NE_U32) {
                    const RdnaOperand& d = in.dst[0];
                    if (d.kind != OPND_VGPR || d.count != 1 || tag_kind(tags.vgpr[d.reg & 255]) != TAG_NONE ||
                        t.spill_slot[d.reg & 255] != 0xFF)
                        return false;
                }
            } else if (in.op != OP_S_NOP && in.op != OP_V_NOP) {
                return false;
            }
            tags_transfer(x.t, tags, in, k);
        }
        // A representation conversion on an edge can read descriptor memory or
        // change a held (tagged) register. Do not execute it on the extra path.
        TagState saved = t.tags;
        x.t.tags = tags;
        bool converts = join_conversions(x, blk.next[0], false) || join_conversions(x, blk.next[1], false);
        x.t.tags = saved;
        if (converts)
            return false;
        // A non-branching block must fall through to the next physical block.
        if (p.insts[blk.end - 1].op != OP_S_CBRANCH_EXECZ &&
            (blk.next[0] != (s32)j + 1 || blk.next[1] >= 0))
            return false;
    }
    // The eliminated edge permits an empty wave to execute instructions that
    // lane liveness might previously have proved safe as all-lane writes.
    // Keep their original guest EXEC guards for the newly reached path.
    for (u32 j = b + 1; j < join; ++j)
        for (u32 k = p.blocks[j].first; k < p.blocks[j].end; ++k)
            t.lane_write[k] = 0;
    return true;
}

// Where block b goes, after its instructions (t.tags: the state at its end).
static void emit_jump(IrTranslator& x, u32 b, bool has_caps) {
    const Program& p = x.t.program;
    const Block& blk = p.blocks[b];
    const RdnaInst& last = p.insts[blk.end - 1];
    s32 taken = blk.next[0], other = blk.next[1];
    bool conditional = last.op >= OP_S_CBRANCH_SCC0 && last.op <= OP_S_CBRANCH_EXECNZ && taken != other;
    enter_loops(x, b);
    if (!conditional) {
        if (taken < 0) {
            if (x.ends_at_exit)
                ir_br(x.m, exit_block(x));
            else
                ir_ret(x.m);
            return;
        }
        join_conversions(x, taken, true);
        if (!x.break_at_cap && capped_back_edge(x, b, taken))
            emit_latch(x, b, taken);
        else
            ir_br(x.m, x.block_ir[taken]);
        edge_done(x, taken);
        return;
    }
    // A conditional jump at the program's last instruction falls through to the end (other < 0).
    // Capped loops may also read otherwise-dead scalar values for diagnostics.
    IrVal cond = !has_caps && elide_empty_exec_suffix(x, b) ? x.kbool(false) : branch_taken(x, last);
    bool skip_cap = false;
    if (x.break_at_cap) {
        bool cap_taken = capped_back_edge(x, b, taken);
        bool cap_other = capped_back_edge(x, b, other);
        if (cap_taken != cap_other) {
            // Multi-wave groups with s_barrier cannot return early from a capped loop without deadlocking
            // other waves waiting at s_barrier: note the cap, mark the wave capped, and take the loop's
            // normal exit instead so all waves still reach every s_barrier.
            s32 back = cap_taken ? taken : other;
            IrVal want_back = cap_taken ? cond : x.lnot(cond);
            IrVal check = x.land(want_back, x.lnot(ir_var_read(x.m, x.capped_hit)));
            IrVar allow_back = ir_var(x.m, IR_I1);
            ir_var_write(x.m, allow_back, x.kbool(false));
            IrBlock step = ir_block(x.m), hit = ir_block(x.m), join = ir_block(x.m);
            ir_cbr(x.m, check, step, join);
            ir_seal(x.m, step);
            ir_set_block(x.m, step);
            IrVal runs = x.add(ir_var_read(x.m, x.loop_counter[back]), x.k(1));
            ir_var_write(x.m, x.loop_counter[back], runs);
            IrVal under = x.icmp(IR_ICMP_ULT, runs, x.k(x.loop_cap[back]));
            ir_var_write(x.m, allow_back, under);
            ir_cbr(x.m, under, join, hit);
            ir_seal(x.m, hit);
            ir_set_block(x.m, hit);
            ir_var_write(x.m, x.capped_hit, x.kbool(true));
            const RdnaInst* compare = exit_compare(x, b, back);
            IrVal cmp[3] = {
                compare ? ti_raw_operand(x, *compare, 0, 0) : x.k(0),
                compare ? ti_raw_operand(x, *compare, 1, 0) : x.k(0),
                x.k(compare ? compare->offset + 1 : 0),
            };
            emit_note_loop_cap(x, x.k(p.insts[p.blocks[back].first].offset),
                               x.k(loop_cap_info(x.t, x.loop_cap[back])), cmp, compare != nullptr);
            ir_br(x.m, join);
            ir_seal(x.m, join);
            ir_set_block(x.m, join);
            IrVal allow = ir_var_read(x.m, allow_back);
            cond = cap_taken ? allow : x.lnot(allow);
            skip_cap = true;
        }
    }
    IrBlock edges[2];
    IrBlock if_true = arm_target(x, b, taken, &edges[0], skip_cap);
    IrBlock if_false = arm_target(x, b, other, &edges[1], skip_cap);
    ir_cbr(x.m, cond, if_true, if_false);
    fill_edge(x, b, edges[0], taken, skip_cap);
    fill_edge(x, b, edges[1], other, skip_cap);
    edge_done(x, taken);
    edge_done(x, other);
}

// A lifted traversal region's header (ti_rt_emit) goes to the region's exit (its only successor now, see
// ti_rt_redirect). t.tags are the header's own: the region's code isn't emitted, its live-outs are values.
static void emit_lifted_jump(IrTranslator& x, u32 b) {
    s32 next = x.t.program.blocks[b].next[0];
    enter_loops(x, b);
    join_conversions(x, next, true);
    ir_br(x.m, next < 0 ? exit_block(x) : x.block_ir[next]);
    edge_done(x, next);
}

// --- irreducible control flow ------------------------------------------------------------------------
//
// Some console shaders contain multi-entry (irreducible) loops from loop rotation / peeling. DXIL requires
// reducible control flow (ir_is_reducible). Each irreducible SCC with m >= 2 entries is wrapped in one
// synthetic dispatch header H with an i32 selector variable: every incoming edge to an entry block t_j
// runs join_conversions(t_j), sets H.sel = j, and jumps to H, which dispatches to t_0..t_{m-1}. Only the
// irreducible SCC is wrapped (zero whole-shader switch/PHI blowup).

#define IRRED_MAX_HEADERS 64u
#define IRRED_NONE        0xFFFFFFFFu

struct IrredEdge {
    u32 header;   // index into IrredPlan::headers, or IRRED_NONE
    u32 sel;      // selector value for header dispatch
    u32 orig_blk; // original Program block index (for join_conversions)
};

struct IrredHeader {
    u32* targets;    // real Program block indices
    u32* target_hdr; // if target was later redirected into an inner header, its index (else IRRED_NONE)
    u32* target_sel; // selector for target_hdr
    u32 target_count;
    IrBlock ir_block;
    IrVar sel_var;
    IrVar loop_counter;
    u32 loop_cap;
    u32 site_offset;
};

struct IrredPlan {
    u32 real_count;
    u32 node_count;
    u32 header_count;
    u32 entry_node;
    u32 entry_sel;
    IrredHeader headers[IRRED_MAX_HEADERS];
    IrredEdge* redirect; // [real_count * 2]
    u32* final_rpo;
    u32* final_rpo_pos;
    u32 final_reached;
};

static void irred_release(IrredPlan* plan) {
    if (!plan)
        return;
    for (u32 h = 0; h < plan->header_count; h++) {
        free(plan->headers[h].targets);
        free(plan->headers[h].target_hdr);
        free(plan->headers[h].target_sel);
    }
    free(plan->redirect);
    free(plan->final_rpo);
    free(plan->final_rpo_pos);
    free(plan);
}

static u32 irred_node_succs(const Program& p, const IrredPlan& plan, u32 n, u32* out, u32 cap) {
    u32 count = 0;
    if (n < plan.real_count) {
        const Block& blk = p.blocks[n];
        for (u32 k = 0; k < 2; k++) {
            if (blk.next[k] < 0)
                continue;
            const IrredEdge& e = plan.redirect[n * 2 + k];
            u32 dst = e.header != IRRED_NONE ? (plan.real_count + e.header) : (u32)blk.next[k];
            if (count == 1 && out[0] == dst)
                continue;
            if (count < cap)
                out[count++] = dst;
        }
    } else {
        const IrredHeader& hdr = plan.headers[n - plan.real_count];
        for (u32 k = 0; k < hdr.target_count && count < cap; k++) {
            u32 dst =
                hdr.target_hdr[k] != IRRED_NONE ? (plan.real_count + hdr.target_hdr[k]) : hdr.targets[k];
            bool dup = false;
            for (u32 j = 0; j < count; j++)
                dup = dup || out[j] == dst;
            if (!dup)
                out[count++] = dst;
        }
    }
    return count;
}

static bool irred_dom(const u32* idom, u32 a, u32 b, u32 entry) {
    while (b != a && b != entry && b != IRRED_NONE)
        b = idom[b];
    return b == a;
}

static bool irred_compute_rpo_dom(const Program& p, const IrredPlan& plan, u32* rpo, u32* rpo_pos, u32* idom,
                                  u32* out_reached) {
    u32 N = plan.node_count;
    u32* stk = (u32*)malloc(sizeof(u32) * (N + 1));
    u32* ci = (u32*)calloc(N + 1, sizeof(u32));
    u8* vis = (u8*)calloc(N + 1, 1);
    u32* succ = (u32*)malloc(sizeof(u32) * (N + 1));
    u32* pred_at = (u32*)calloc(N + 2, sizeof(u32));
    u32* preds = nullptr;
    u32* fill = nullptr;
    if (!stk || !ci || !vis || !succ || !pred_at) {
        free(stk);
        free(ci);
        free(vis);
        free(succ);
        free(pred_at);
        return false;
    }
    for (u32 i = 0; i < N; i++) {
        rpo_pos[i] = IRRED_NONE;
        idom[i] = IRRED_NONE;
    }
    u32 sp = 0, post = 0;
    vis[plan.entry_node] = 1;
    stk[sp++] = plan.entry_node;
    while (sp) {
        u32 u = stk[sp - 1];
        u32 sc = irred_node_succs(p, plan, u, succ, N);
        if (sc == 2 && succ[0] < succ[1]) {
            u32 tmp = succ[0];
            succ[0] = succ[1];
            succ[1] = tmp;
        }
        if (ci[u] >= sc) {
            sp--;
            rpo[post++] = u;
            continue;
        }
        u32 v = succ[ci[u]++];
        if (!vis[v]) {
            vis[v] = 1;
            stk[sp++] = v;
        }
    }
    for (u32 i = 0; i < post / 2; i++) {
        u32 tmp = rpo[i];
        rpo[i] = rpo[post - 1 - i];
        rpo[post - 1 - i] = tmp;
    }
    for (u32 i = 0; i < post; i++)
        rpo_pos[rpo[i]] = i;
    *out_reached = post;

    u32 total_edges = 0;
    for (u32 i = 0; i < post; i++) {
        u32 sc = irred_node_succs(p, plan, rpo[i], succ, N);
        for (u32 k = 0; k < sc; k++) {
            pred_at[succ[k] + 1]++;
            total_edges++;
        }
    }
    for (u32 i = 0; i < N; i++)
        pred_at[i + 1] += pred_at[i];
    preds = (u32*)malloc(sizeof(u32) * (total_edges + 1));
    fill = (u32*)malloc(sizeof(u32) * (N + 1));
    if (!preds || !fill) {
        free(stk);
        free(ci);
        free(vis);
        free(succ);
        free(pred_at);
        free(preds);
        free(fill);
        return false;
    }
    memcpy(fill, pred_at, sizeof(u32) * (N + 1));
    for (u32 i = 0; i < post; i++) {
        u32 u = rpo[i];
        u32 sc = irred_node_succs(p, plan, u, succ, N);
        for (u32 k = 0; k < sc; k++)
            preds[fill[succ[k]]++] = u;
    }

    idom[plan.entry_node] = plan.entry_node;
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 i = 1; i < post; i++) {
            u32 b = rpo[i];
            u32 dom = IRRED_NONE;
            for (u32 k = pred_at[b]; k < pred_at[b + 1]; k++) {
                u32 q = preds[k];
                if (idom[q] == IRRED_NONE)
                    continue;
                if (dom == IRRED_NONE) {
                    dom = q;
                    continue;
                }
                u32 a = q;
                while (a != dom) {
                    while (rpo_pos[a] > rpo_pos[dom])
                        a = idom[a];
                    while (rpo_pos[dom] > rpo_pos[a])
                        dom = idom[dom];
                }
            }
            if (idom[b] != dom) {
                idom[b] = dom;
                changed = true;
            }
        }
    }
    free(stk);
    free(ci);
    free(vis);
    free(succ);
    free(pred_at);
    free(preds);
    free(fill);
    return true;
}

static IrredPlan* plan_irreducible(const Translator& t) {
    const Program& p = t.program;
    u32 max_nodes = p.block_count + IRRED_MAX_HEADERS;
    IrredPlan* plan = (IrredPlan*)calloc(1, sizeof(IrredPlan));
    if (!plan)
        return nullptr;
    plan->real_count = p.block_count;
    plan->node_count = p.block_count;
    plan->redirect = (IrredEdge*)malloc(sizeof(IrredEdge) * (p.block_count * 2 + 1));
    plan->final_rpo = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    plan->final_rpo_pos = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u32* idom = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u32* succ = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u8* peeled = (u8*)malloc(max_nodes + 1);
    u32* t_index = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u32* t_low = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u8* t_on_stk = (u8*)malloc(max_nodes + 1);
    u32* t_stk = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u32* dfs_u = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u32* dfs_ci = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u32* scc_id = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u32* scc_nodes = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u32* entries = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    u32* t_sel = (u32*)malloc(sizeof(u32) * (max_nodes + 1));
    auto free_scratch = [&]() {
        free(idom);
        free(succ);
        free(peeled);
        free(t_index);
        free(t_low);
        free(t_on_stk);
        free(t_stk);
        free(dfs_u);
        free(dfs_ci);
        free(scc_id);
        free(scc_nodes);
        free(entries);
        free(t_sel);
    };
    if (!plan->redirect || !plan->final_rpo || !plan->final_rpo_pos || !idom || !succ || !peeled ||
        !t_index || !t_low || !t_on_stk || !t_stk || !dfs_u || !dfs_ci || !scc_id || !scc_nodes || !entries ||
        !t_sel) {
        free_scratch();
        irred_release(plan);
        return nullptr;
    }
    for (u32 i = 0; i < p.block_count * 2; i++)
        plan->redirect[i] = {IRRED_NONE, 0, 0};

    bool ok = false;
    for (u32 iter = 0; iter <= IRRED_MAX_HEADERS; iter++) {
        if (!irred_compute_rpo_dom(p, *plan, plan->final_rpo, plan->final_rpo_pos, idom,
                                   &plan->final_reached))
            break;
        bool reducible = true;
        for (u32 i = 0; i < plan->final_reached && reducible; i++) {
            u32 u = plan->final_rpo[i];
            u32 sc = irred_node_succs(p, *plan, u, succ, max_nodes);
            for (u32 k = 0; k < sc; k++) {
                u32 v = succ[k];
                if (plan->final_rpo_pos[v] <= plan->final_rpo_pos[u] &&
                    !irred_dom(idom, v, u, plan->entry_node)) {
                    reducible = false;
                    break;
                }
            }
        }
        if (reducible) {
            ok = true;
            break;
        }
        if (plan->header_count == IRRED_MAX_HEADERS)
            break;

        // Peel single-entry reducible loop headers until an SCC with >= 2 external entries is exposed.
        u32 N = plan->node_count;
        memset(peeled, 0, N);
        u32 found_count = 0;
        for (u32 peel_round = 0; peel_round < N && !found_count; peel_round++) {
            for (u32 i = 0; i < N; i++) {
                t_index[i] = IRRED_NONE;
                t_on_stk[i] = 0;
                scc_id[i] = IRRED_NONE;
            }
            u32 next_idx = 0, t_sp = 0, scc_num = 0;
            bool peeled_any = false;
            for (u32 ri = 0; ri < plan->final_reached && !found_count; ri++) {
                u32 start = plan->final_rpo[ri];
                if (peeled[start] || t_index[start] != IRRED_NONE)
                    continue;
                u32 d_sp = 0;
                t_index[start] = t_low[start] = next_idx++;
                t_stk[t_sp++] = start;
                t_on_stk[start] = 1;
                dfs_u[d_sp] = start;
                dfs_ci[d_sp] = 0;
                d_sp++;
                while (d_sp && !found_count) {
                    u32 u = dfs_u[d_sp - 1];
                    u32 sc = irred_node_succs(p, *plan, u, succ, max_nodes);
                    if (dfs_ci[d_sp - 1] < sc) {
                        u32 v = succ[dfs_ci[d_sp - 1]++];
                        if (peeled[v])
                            continue;
                        if (t_index[v] == IRRED_NONE) {
                            t_index[v] = t_low[v] = next_idx++;
                            t_stk[t_sp++] = v;
                            t_on_stk[v] = 1;
                            dfs_u[d_sp] = v;
                            dfs_ci[d_sp] = 0;
                            d_sp++;
                        } else if (t_on_stk[v] && t_index[v] < t_low[u]) {
                            t_low[u] = t_index[v];
                        }
                        continue;
                    }
                    d_sp--;
                    if (d_sp) {
                        u32 parent = dfs_u[d_sp - 1];
                        if (t_low[u] < t_low[parent])
                            t_low[parent] = t_low[u];
                    }
                    if (t_low[u] == t_index[u]) {
                        u32 sz = 0;
                        u32 cur_scc = scc_num++;
                        for (;;) {
                            u32 w = t_stk[--t_sp];
                            t_on_stk[w] = 0;
                            scc_id[w] = cur_scc;
                            scc_nodes[sz++] = w;
                            if (w == u)
                                break;
                        }
                        if (sz < 2)
                            continue;
                        // Collect entries of this SCC: nodes with an incoming edge from outside the SCC.
                        u32 ec = 0;
                        for (u32 j = 0; j < sz; j++)
                            t_sel[scc_nodes[j]] = 0;
                        if (scc_id[plan->entry_node] == cur_scc)
                            t_sel[plan->entry_node] = 1;
                        for (u32 bi = 0; bi < plan->final_reached; bi++) {
                            u32 src = plan->final_rpo[bi];
                            if (scc_id[src] == cur_scc)
                                continue;
                            u32 esc = irred_node_succs(p, *plan, src, succ, max_nodes);
                            for (u32 ek = 0; ek < esc; ek++) {
                                u32 dst = succ[ek];
                                if (scc_id[dst] == cur_scc)
                                    t_sel[dst] = 1;
                            }
                        }
                        for (u32 j = 0; j < sz; j++)
                            if (t_sel[scc_nodes[j]])
                                entries[ec++] = scc_nodes[j];
                        if (ec == 1) {
                            peeled[entries[0]] = 1;
                            peeled_any = true;
                        } else if (ec >= 2) {
                            found_count = ec;
                        }
                    }
                }
            }
            if (!found_count && !peeled_any)
                break;
        }
        if (found_count < 2)
            break;

        // Sort entries by RPO position; bail safely if an existing synthetic header is itself an entry.
        for (u32 a = 0; a < found_count; a++)
            for (u32 b = a + 1; b < found_count; b++)
                if (plan->final_rpo_pos[entries[b]] < plan->final_rpo_pos[entries[a]]) {
                    u32 tmp = entries[a];
                    entries[a] = entries[b];
                    entries[b] = tmp;
                }
        bool all_real = true;
        for (u32 a = 0; a < found_count; a++)
            if (entries[a] >= plan->real_count)
                all_real = false;
        if (!all_real)
            break;

        u32 h = plan->header_count++;
        u32 h_node = plan->node_count++;
        IrredHeader& hdr = plan->headers[h];
        hdr.targets = (u32*)malloc(sizeof(u32) * found_count);
        hdr.target_hdr = (u32*)malloc(sizeof(u32) * found_count);
        hdr.target_sel = (u32*)calloc(found_count, sizeof(u32));
        if (!hdr.targets || !hdr.target_hdr || !hdr.target_sel)
            break;
        hdr.target_count = found_count;
        hdr.site_offset = p.insts[p.blocks[entries[0]].first].offset;
        for (u32 i = 0; i < plan->real_count; i++)
            t_sel[i] = IRRED_NONE;
        for (u32 j = 0; j < found_count; j++) {
            hdr.targets[j] = entries[j];
            hdr.target_hdr[j] = IRRED_NONE;
            t_sel[entries[j]] = j;
        }
        if (plan->entry_node < plan->real_count && t_sel[plan->entry_node] != IRRED_NONE) {
            plan->entry_sel = t_sel[plan->entry_node];
            plan->entry_node = h_node;
        }
        for (u32 b = 0; b < plan->real_count; b++) {
            const Block& blk = p.blocks[b];
            for (u32 k = 0; k < 2; k++) {
                if (blk.next[k] < 0)
                    continue;
                if (plan->redirect[b * 2 + k].header == IRRED_NONE && t_sel[(u32)blk.next[k]] != IRRED_NONE)
                    plan->redirect[b * 2 + k] = {h, t_sel[(u32)blk.next[k]], (u32)blk.next[k]};
            }
        }
        for (u32 ph = 0; ph < h; ph++) {
            IrredHeader& prev = plan->headers[ph];
            for (u32 k = 0; k < prev.target_count; k++) {
                if (prev.target_hdr[k] == IRRED_NONE && t_sel[prev.targets[k]] != IRRED_NONE) {
                    prev.target_hdr[k] = h;
                    prev.target_sel[k] = t_sel[prev.targets[k]];
                }
            }
        }
    }
    free_scratch();
    if (!ok) {
        irred_release(plan);
        return nullptr;
    }
    return plan;
}

static u32 default_stage_loop_cap(ShaderStage stage) {
    if (stage == SHADER_PIXEL)
        return SHADER_LOOP_CAP_PIXEL;
    if (stage == SHADER_COMPUTE)
        return SHADER_LOOP_CAP_COMPUTE;
    return SHADER_LOOP_CAP_VERTEX;
}

static void emit_irred_hdr_latch(IrTranslator& x, IrredHeader& hdr) {
    IrVal runs = x.add(ir_var_read(x.m, hdr.loop_counter), x.k(1));
    ir_var_write(x.m, hdr.loop_counter, runs);
    ir_var_write(x.m, x.capped_site, x.k(hdr.site_offset));
    ir_var_write(x.m, x.capped_info, x.k(loop_cap_info(x.t, hdr.loop_cap)));
    ir_var_write(x.m, x.capped_compare[0], x.k(0));
    ir_var_write(x.m, x.capped_compare[1], x.k(0));
    ir_var_write(x.m, x.capped_compare[2], x.k(0));
    ir_cbr(x.m, x.icmp(IR_ICMP_ULT, runs, x.k(hdr.loop_cap)), hdr.ir_block, capped_block(x));
}

static void emit_irred_arm(IrTranslator& x, IrredPlan& plan, u32 b, u32 arm) {
    const Block& blk = x.t.program.blocks[b];
    s32 next = blk.next[arm];
    if (next < 0) {
        if (x.ends_at_exit)
            ir_br(x.m, exit_block(x));
        else
            ir_ret(x.m);
        return;
    }
    const IrredEdge& e = plan.redirect[b * 2 + arm];
    if (e.header == IRRED_NONE) {
        join_conversions(x, next, true);
        if (!x.break_at_cap && capped_back_edge(x, b, next)) {
            emit_latch(x, b, next);
        } else {
            if (x.loop_cap[next] && !capped_back_edge(x, b, next))
                ir_var_write(x.m, x.loop_counter[next], x.k(0));
            ir_br(x.m, x.block_ir[next]);
        }
        return;
    }
    IrredHeader& hdr = plan.headers[e.header];
    u32 h_node = plan.real_count + e.header;
    join_conversions(x, (s32)e.orig_blk, true);
    ir_var_write(x.m, hdr.sel_var, x.k(e.sel));
    bool back = plan.final_rpo_pos[h_node] <= plan.final_rpo_pos[b];
    if (back && hdr.loop_cap) {
        emit_irred_hdr_latch(x, hdr);
    } else {
        if (!back && hdr.loop_cap)
            ir_var_write(x.m, hdr.loop_counter, x.k(0));
        ir_br(x.m, hdr.ir_block);
    }
}

static void emit_irred_jump(IrTranslator& x, IrredPlan& plan, u32 b) {
    const Program& p = x.t.program;
    const Block& blk = p.blocks[b];
    const RdnaInst& last = p.insts[blk.end - 1];
    s32 taken = blk.next[0], other = blk.next[1];
    bool conditional = last.op >= OP_S_CBRANCH_SCC0 && last.op <= OP_S_CBRANCH_EXECNZ && taken != other;
    if (!conditional) {
        emit_irred_arm(x, plan, b, 0);
        return;
    }
    IrVal cond = branch_taken(x, last);
    IrBlock e0 = ir_block(x.m), e1 = ir_block(x.m);
    ir_cbr(x.m, cond, e0, e1);
    ir_seal(x.m, e0);
    ir_set_block(x.m, e0);
    emit_irred_arm(x, plan, b, 0);
    ir_seal(x.m, e1);
    ir_set_block(x.m, e1);
    emit_irred_arm(x, plan, b, 1);
}

static void emit_irred_header(IrTranslator& x, IrredPlan& plan, u32 h) {
    IrredHeader& hdr = plan.headers[h];
    u32 h_node = plan.real_count + h;
    ir_set_block(x.m, hdr.ir_block);
    IrVal sel = ir_var_read(x.m, hdr.sel_var);
    auto arm_block = [&](u32 j) -> IrBlock {
        if (hdr.target_hdr[j] == IRRED_NONE)
            return x.block_ir[hdr.targets[j]];
        IrBlock edge = ir_block(x.m);
        IrBlock saved = ir_current_block(x.m);
        ir_seal(x.m, edge);
        ir_set_block(x.m, edge);
        IrredHeader& sub = plan.headers[hdr.target_hdr[j]];
        u32 sub_node = plan.real_count + hdr.target_hdr[j];
        ir_var_write(x.m, sub.sel_var, x.k(hdr.target_sel[j]));
        bool back = plan.final_rpo_pos[sub_node] <= plan.final_rpo_pos[h_node];
        if (back && sub.loop_cap)
            emit_irred_hdr_latch(x, sub);
        else {
            if (!back && sub.loop_cap)
                ir_var_write(x.m, sub.loop_counter, x.k(0));
            ir_br(x.m, sub.ir_block);
        }
        ir_set_block(x.m, saved);
        return edge;
    };
    for (u32 j = 0; j + 1 < hdr.target_count; j++) {
        IrBlock t_blk = arm_block(j);
        IrBlock f_blk = (j + 2 == hdr.target_count) ? arm_block(j + 1) : ir_block(x.m);
        ir_cbr(x.m, x.eq(sel, x.k(j)), t_blk, f_blk);
        if (j + 2 < hdr.target_count) {
            ir_seal(x.m, f_blk);
            ir_set_block(x.m, f_blk);
        }
    }
}

// --- flat programs -----------------------------------------------------------------------------------
//
// The driver compilers' analyses of control flow keep a dense set per block over every value of the
// program, so their memory grows with blocks times values. Compute programs whose optimized IR has more
// than BRANCHY_MAX_COST blocks times instructions are built again, flat (see shader_translate_ir): the
// blocks one after another in reverse postorder, each run where `live` holds (control reached it in order)
// or `pc` names it (a jump over the blocks in between). Only loop headers keep their own IR block, for the
// back edges, which stay branches. Regions that only compute and load retain guest SSA edges but
// emit straight-line IR. Observable operations remain guarded by real branches.
// Few branches then remain for the driver, and a skip branch every FLAT_SKIP_INSTS instructions jumps over
// runs no path can enter, so that waves step through the code their path takes rather than through all of
// it. Branches stay wherever the driver can afford them: a wave runs only the blocks its path takes, and
// none of the selects, while a flat program runs every predicated block of each run its path enters.

// Measured on one driver (peak memory of a pipeline creation): 2.4e9 took 1.4 GiB, 8.4e9 took 4.7 GiB and
// the same program flat (14,000 blocks, 5.9e9) 2.9 GiB; another driver was reported at 2.3-2.5 GiB for
// that flat program. The pipeline helpers are held to 3 GiB. The next largest programs seen are below
// 0.3e9, ten times under the limit.
#define BRANCHY_MAX_COST 4000000000ull
// The skip branches' spacing: shorter runs mean more branches for the driver, longer ones more code each
// wave steps through for nothing (200 kept the largest programs both quick to compile and to run).
#define FLAT_SKIP_INSTS 200

// Indexed by reverse postorder. The jump PC survives real IR branches; within straight-line
// runs, incoming predicates carry control and register versions follow the original edges.
struct FlatBlock {
    bool header;
    bool target;    // receives a forward jump from another run
    bool predicated;
    bool converged; // all paths admitted by the enclosing skip reach this place
    u32 skip_to;    // zero if no skip branch starts here
    u32 region;     // first place of a branch-free run
    u32 lookup;     // instruction + 1 of the first indexed formatted load in this block
    u32 depth;      // number of preceding lookup frontiers on the longest internal path
    IrVal incoming; // disjunction of its internal forward edges, not a PC comparison
    u32 first_edge; // 1-based list of internal predecessors
    u64 cap_live[2]; // extra SGPR live-ins for diagnostics inserted at capped latches
};

static bool scalar_load(RdnaOp op) {
    return (op >= OP_S_LOAD_DWORD && op <= OP_S_LOAD_DWORDX16) ||
           (op >= OP_S_BUFFER_LOAD_DWORD && op <= OP_S_BUFFER_LOAD_DWORDX16);
}

static bool buffer_load(RdnaOp op) {
    return (op >= OP_BUFFER_LOAD_FORMAT_X && op <= OP_BUFFER_LOAD_FORMAT_XYZW) ||
           (op >= OP_BUFFER_LOAD_UBYTE && op <= OP_BUFFER_LOAD_DWORDX3) ||
           (op >= OP_BUFFER_LOAD_UBYTE_D16 && op <= OP_BUFFER_LOAD_SHORT_D16_HI) ||
           (op >= OP_BUFFER_LOAD_FORMAT_D16_X && op <= OP_BUFFER_LOAD_FORMAT_D16_XYZW);
}

// Whether a block may run where control doesn't reach it, its writes selected away there: it computes and
// loads (through views, which read the null view there; see ti_heap_handle), and nothing else.
static bool predicable(const Program& p, const Block& blk) {
    for (u32 i = blk.first; i < blk.end; i++) {
        const RdnaInst& in = p.insts[i];
        switch (in.enc) {
        case ENC_SOP1:
        case ENC_SOP2:
        case ENC_SOPC:
        case ENC_SOPK:
        case ENC_VOP1:
        case ENC_VOP2:
        case ENC_VOPC:
        case ENC_VOP3:
        case ENC_VOP3P:
            if (in.op == OP_S_SETREG_B32 || in.op == OP_S_SETREG_IMM32_B32 || in.op == OP_S_SWAPPC_B64)
                return false;
            break;
        case ENC_SOPP:
            if (in.op != OP_S_NOP && in.op != OP_S_WAITCNT && in.op != OP_S_WAITCNT_DEPCTR &&
                in.op != OP_S_CLAUSE && in.op != OP_S_INST_PREFETCH && in.op != OP_S_BRANCH &&
                !(in.op >= OP_S_CBRANCH_SCC0 && in.op <= OP_S_CBRANCH_EXECNZ))
                return false;
            break;
        case ENC_SMEM:
            if (!scalar_load(in.op))
                return false;
            break;
        case ENC_MUBUF:
            if (!buffer_load(in.op) || in.mem.lds)
                return false;
            break;
        default:
            return false;
        }
    }
    return true;
}

// Limit the width of the virtual SSA table even in a long sequence of one-instruction blocks.
static constexpr u32 FLAT_REGION_BLOCKS = 64;

// The plan of a flat program (nullptr: out of memory).
static FlatBlock* plan_flat(IrTranslator& x, const u32* rpo, u32 reached) {
    const Program& p = x.t.program;
    FlatBlock* f = (FlatBlock*)calloc(reached, sizeof(FlatBlock));
    u32* last_latch = (u32*)calloc(reached, sizeof(u32)); // per loop header's place
    u32* arrivals = (u32*)calloc(reached, sizeof(u32));   // jumps over other blocks to the place
    if (!f || !last_latch || !arrivals) {
        free(f);
        free(last_latch);
        free(arrivals);
        return nullptr;
    }
    for (u32 i = 0; i < reached; i++) {
        const Block& blk = p.blocks[rpo[i]];
        bool forward = true;
        for (u32 k = 0; k < 2; k++) {
            if (blk.next[k] < 0)
                continue;
            u32 j = x.rpo_index[blk.next[k]];
            if (j <= i) {
                f[j].header = true;
                last_latch[j] = i > last_latch[j] ? i : last_latch[j];
                // The cap report reads the original comparison's SGPRs at the
                // latch, even if the guest itself no longer observes them.
                if (x.loop_cap[blk.next[k]]) {
                    if (const RdnaInst* cmp = exit_compare(x, rpo[i], blk.next[k])) {
                        for (u32 a = 0; a < 2; ++a) {
                            const RdnaOperand& src = cmp->src[a];
                            if (src.kind == OPND_SGPR)
                                f[i].cap_live[src.reg / 64] |= 1ull << (src.reg % 64);
                        }
                    }
                }
                forward = false;
            } else if (j != i + 1) {
                arrivals[j]++;
            }
        }
        // (A lifted ray query traces where it runs: its header keeps a branch.)
        u32 query;
        f[i].predicated = forward && !ti_rt_lifted_header(x, rpo[i], &query) && predicable(p, blk);
    }
    // Propagate report operands only as far as their reaching definitions. These
    // are raw latch reads, not guest uses: they must not trigger tag conversions.
    if (x.t.flat_defs) {
        for (bool changed = true; changed;) {
            changed = false;
            for (u32 i = reached; i--;) {
                for (u32 word = 0; word < 2; ++word) {
                    u64 live = f[i].cap_live[word];
                    for (s32 next : p.blocks[rpo[i]].next)
                        if (next >= 0)
                            live |= f[x.rpo_index[next]].cap_live[word];
                    live &= ~x.t.flat_defs[rpo[i]][word];
                    changed |= live != f[i].cap_live[word];
                    f[i].cap_live[word] = live;
                }
            }
        }
    }
    // Skip branches end before a loop that goes on past them (a jump into a loop past its header would give
    // it a second entry), and runs too short to be worth a branch have none.
    for (u32 i = 0; i < reached;) {
        u32 j = i, n = 0;
        while (j < reached && n < FLAT_SKIP_INSTS) {
            n += p.blocks[rpo[j]].end - p.blocks[rpo[j]].first;
            j++;
        }
        for (u32 h = i + 1; h < j; h++) {
            if (f[h].header && last_latch[h] >= j) {
                j = h;
                h = i;
            }
        }
        n = 0;
        for (u32 k = i; k < j; k++)
            n += p.blocks[rpo[k]].end - p.blocks[rpo[k]].first;
        if (j > i + 1 && n >= FLAT_SKIP_INSTS / 2)
            f[i].skip_to = j;
        i = j;
    }
    // Keep windows disjoint. A second level of guards would extend the
    // lifetimes of all bypassed registers to the outer join.
    // A run has no internal entry from the emitted CFG. A skip's landing pad, a loop header and
    // the join after a guarded operation all cut it. Only cross-run jumps need a persistent PC.
    u32 start = 0, landing = 0;
    for (u32 i = 0; i < reached; ++i) {
        if (i == landing || f[i].skip_to || f[i].header || !f[i].predicated ||
            i - start == FLAT_REGION_BLOCKS || (i && !f[i - 1].predicated))
            start = i;
        if (f[i].skip_to)
            landing = f[i].skip_to;
        f[i].region = start;
        f[i].target = false;
    }
    for (u32 i = 0; i < reached; ++i) {
        for (s32 next : p.blocks[rpo[i]].next) {
            if (next < 0)
                continue;
            u32 j = x.rpo_index[next];
            if (j > i + 1 && f[j].region != f[i].region)
                f[j].target = true;
        }
    }
    // A flat run is an acyclic, wave-uniform decision graph. Two lookups at
    // the same depth cannot reach one another: every outgoing path of a
    // lookup advances the depth. Outside entries are already disjoint by PC.
    if (x.t.lanes == 1 && !x.t.ray_tracing && !x.stub_memory && !x.coherent_views) {
        for (u32 i = 0; i < reached; ++i) {
            if (!f[i].predicated)
                continue;
            const Block& blk = p.blocks[rpo[i]];
            for (u32 a = blk.first; a < blk.end; ++a) {
                const RdnaInst& in = p.insts[a];
                if (in.op == OP_BUFFER_LOAD_FORMAT_X && in.mem.idxen && !in.mem.offen &&
                    !in.mem.lds && !in.mem.tfe && !in.mem.glc && !in.mem.slc) {
                    f[i].lookup = a + 1;
                    break;
                }
            }
            u32 depth = f[i].depth + (f[i].lookup != 0);
            for (s32 next : blk.next) {
                if (next < 0)
                    continue;
                u32 j = x.rpo_index[next];
                if (f[j].region == f[i].region && f[j].depth < depth)
                    f[j].depth = depth;
            }
        }
    }
    // Keep straight-line chains in guest order. Only suspend a block if
    // there is another candidate at that depth in the same bounded region.
    for (u32 start = 0; start < reached;) {
        u32 count[FLAT_REGION_BLOCKS + 1] = {};
        u32 end = start, last = 0;
        while (end < reached && f[end].region == start) {
            if (f[end].lookup)
                ++count[f[end].depth];
            if (last < f[end].depth)
                last = f[end].depth;
            ++end;
        }
        u32 level[FLAT_REGION_BLOCKS + 1] = {};
        for (u32 d = 0; d < last; ++d)
            level[d + 1] = level[d] + (count[d] > 1);
        for (u32 j = start; j < end; ++j) {
            if (count[f[j].depth] < 2)
                f[j].lookup = 0;
            f[j].depth = level[f[j].depth];
        }
        start = end;
    }
    // Inside a skip window only internal jumps and entries from outside can bypass
    // a block. Track the furthest outstanding jump and discount internal arrivals.
    for (u32 first = 0; first < reached; ++first) {
        u32 end = f[first].skip_to;
        if (!end)
            continue;
        u32 farthest = first;
        for (u32 i = first; i < end; ++i) {
            f[i].converged = farthest <= i;
            const Block& blk = p.blocks[rpo[i]];
            const RdnaOp op = p.insts[blk.end - 1].op;
            if (blk.next[0] < 0 || (op >= OP_S_CBRANCH_SCC0 && op <= OP_S_CBRANCH_EXECNZ && blk.next[1] < 0))
                farthest = end;
            for (s32 next : blk.next) {
                if (next < 0 || x.rpo_index[next] <= i + 1)
                    continue;
                u32 j = x.rpo_index[next];
                if (j > farthest)
                    farthest = j;
                if (j < end)
                    --arrivals[j];
            }
        }
        bool later_entry = false;
        for (u32 i = end; i-- > first;) {
            if (later_entry)
                f[i].converged = false;
            later_entry |= arrivals[i] != 0;
        }
    }
    free(last_latch);
    free(arrivals);
    return f;
}

// Where a forward jump from block b to block `next` (-1: the program's end) leaves `live` and `pc`.
static void flat_target(IrTranslator& x, u32 b, s32 next, IrVal* live, IrVal* pc) {
    if (next < 0) {
        *live = x.kbool(false);
        *pc = x.k(0xFFFFFFFFu);
    } else if (x.rpo_index[next] == x.rpo_index[b] + 1) {
        *live = x.kbool(true);
        *pc = ir_var_read(x.m, x.flat_pc);
    } else {
        *live = x.kbool(false);
        *pc = x.k(x.rpo_index[next]);
    }
}

// Whether a jump from block b to `next` sets `live` and `pc` and nothing else.
static bool flat_plain(IrTranslator& x, u32 b, s32 next) {
    return next < 0 || (x.rpo_index[next] > x.rpo_index[b] && !join_conversions(x, next, false));
}

// One jump from block b to `next`, after its join conversions: back to a loop header, a branch (true: the
// IR block ends); ahead, `live` and `pc` for the blocks in between and the target.
static bool flat_edge(IrTranslator& x, const FlatBlock* f, u32 b, s32 next) {
    join_conversions(x, next, true);
    if (next >= 0 && x.rpo_index[next] <= x.rpo_index[b]) {
        ir_var_write(x.m, x.flat_live, x.kbool(true));
        // A PC consumed on the previous iteration may name a later place in this one.
        ir_var_write(x.m, x.flat_pc, x.k(0));
        if (capped_back_edge(x, b, next))
            emit_latch(x, b, next, f);
        else {
            prune_flat_latch(x, f, next);
            ir_br(x.m, x.block_ir[next]);
        }
        return true;
    }
    IrVal live, pc;
    flat_target(x, b, next, &live, &pc);
    ir_var_write(x.m, x.flat_live, live);
    ir_var_write(x.m, x.flat_pc, pc);
    return false;
}

// The join conversions of a predicated block's two jumps, without a branch to each (two blocks more for the
// driver): each register either converts takes the value of the jump `cond` picks. Both read the registers
// where the block ends, so neither's are written before both are made.
static void flat_conversions(IrTranslator& x, IrVal cond, s32 taken, s32 other) {
    x.conversions.clear();
    x.taking_conversions = true;
    join_conversions(x, taken, true);
    u32 split = x.conversions.count;
    join_conversions(x, other, true);
    x.taking_conversions = false;
    // The other jump's where `cond` is false first, so that the taken jump's go over them where it holds.
    for (u32 i = split; i < x.conversions.count; i++) {
        const TiConversion& c = x.conversions[i];
        write_var(x, c.var, x.sel(cond, ir_var_read(x.m, c.var), c.value));
    }
    for (u32 i = 0; i < split; i++) {
        const TiConversion& c = x.conversions[i];
        write_var(x, c.var, x.sel(cond, c.value, ir_var_read(x.m, c.var)));
    }
}

// Recover the acyclic guest CFG inside each straight-line run without giving the driver
// a basic block per guest branch. A register has a column only once written. Its row is the
// *unmasked* value leaving a guest block: only real multi-entry joins and exits need selects.
// In particular, siblings never read a value merged with the other sibling's temporaries.
struct FlatRegister {
    IrVar var;
    IrVal entry;
    IrVal values[FLAT_REGION_BLOCKS];
};

struct FlatEdge {
    u32 source;
    s32 target;
    IrVal condition;
    u32 previous;
};

struct FlatRegion {
    Array<FlatRegister> regs;
    FlatEdge edges[2 * FLAT_REGION_BLOCKS];
    u32 count;
    u32 exits;
};

static void begin_flat_block(IrTranslator& x, FlatRegion& run, const FlatBlock& block, u32 i) {
    u32 row = i - block.region;
    for (u32 j = 0; j < run.regs.count; ++j) {
        FlatRegister& r = run.regs[j];
        IrVal v = block.target ? r.entry : IR_NONE;
        for (u32 e = block.first_edge; e; e = run.edges[e - 1].previous) {
            const FlatEdge& edge = run.edges[e - 1];
            IrVal incoming = r.values[edge.source];
            v = v ? x.sel(edge.condition, incoming, v) : incoming;
        }
        r.values[row] = v ? v : r.entry;
        ir_var_write(x.m, r.var, r.values[row]);
    }
}

static bool flat_observed(const IrTranslator& x, const FlatBlock* f, IrVar var, s32 next) {
    const Translator& t = x.t;
    if (next < 0 || t.ray_tracing)
        return true;
    if (var >= x.sgpr_var[0] && var <= x.sgpr_var[SRC_VCC_HI]) {
        u32 reg = var - x.sgpr_var[0];
        return !t.flat_defs || sgpr_live_in(t, next, reg) ||
               ((f[x.rpo_index[next]].cap_live[reg / 64] >> (reg % 64)) & 1);
    }
    if (var == x.scc_var) {
        u32 first = t.program.blocks[next].first;
        const RdnaInst& in = t.program.insts[first];
        return reads_scc(in) || (!always_writes_scc(in) && x.scc_live_after[first]);
    }
    if (t.exec_nesting && !t.keep_exec_guards && var >= x.vgpr_var[0][0] &&
        var <= x.vgpr_var[255][t.lanes - 1])
        return exec_nesting_live(t.exec_nesting, next, (var - x.vgpr_var[0][0]) / t.lanes);
    return true;
}

// A forward PC can bypass the loop while carrying registers to its exits.
// On a real backedge there is no bypass: the only target is h. Cut false
// recurrences for registers that no guest lane reads before a definition.
// Use concrete zeros (not undef) because speculative code can still use
// these values as addresses. Capture the current latch's diagnostics first.
static void prune_flat_latch(IrTranslator& x, const FlatBlock* f, u32 h) {
    const Translator& t = x.t;
    if (!t.flat_defs || t.ray_tracing || t.lanes != 1)
        return;
    IrVal zero = x.k(0);
    for (u32 r = 0; r <= SRC_VCC_HI; ++r)
        if (!flat_observed(x, f, x.sgpr_var[r], h))
            ir_var_write(x.m, x.sgpr_var[r], zero);
    if (t.exec_nesting && !t.keep_exec_guards) {
        u32 count = t.vgpr_count ? t.vgpr_count : 256;
        for (u32 r = 0; r < count; ++r)
            if (!exec_nesting_live(t.exec_nesting, h, r))
                ir_var_write(x.m, x.vgpr_var[r][0], zero);
    }
}

// Only one region exit can fire. Coalesce masks per destination, not per branch:
// a decision tree can have hundreds of edges to the same continuation.
struct FlatChoice {
    IrVal value;
    IrVal mask;
};

static IrVal flat_merge(IrTranslator& x, FlatChoice* arms, u32 count, IrVal fallback) {
    IrVal initial = fallback;
    for (u32 j = 0; j < count; ++j) {
        if (arms[j].value == initial)
            continue;
        for (u32 k = j + 1; k < count; ++k)
            if (arms[k].value == arms[j].value) {
                arms[j].mask = x.lor(arms[j].mask, arms[k].mask);
                arms[k].value = initial;
            }
        fallback = x.sel(arms[j].mask, arms[j].value, fallback);
    }
    return fallback;
}

static void end_flat_region(IrTranslator& x, const FlatBlock* f, FlatRegion& run, bool entered, u32 end) {
    FlatChoice arms[2 * FLAT_REGION_BLOCKS];
    u32 targets = 0;
    for (u32 e = run.exits; e; e = run.edges[e - 1].previous) {
        const FlatEdge& edge = run.edges[e - 1];
        u32 pc = edge.target < 0 ? ~0u : x.rpo_index[edge.target];
        if (pc == end)
            ir_var_write(x.m, x.flat_live, x.lor(ir_var_read(x.m, x.flat_live), edge.condition));
        else
            arms[targets++] = {x.k(pc), edge.condition};
    }
    if (targets)
        ir_var_write(x.m, x.flat_pc, flat_merge(x, arms, targets, ir_var_read(x.m, x.flat_pc)));
    for (u32 j = 0; j < run.regs.count; ++j) {
        FlatRegister& r = run.regs[j];
        // Disjoint exits can share a definition. Keep the entry version as the
        // default when possible, without inserting a select per unchanged edge.
        IrVal v = r.entry;
        u32 count = 0;
        bool keep = !entered;
        for (u32 e = run.exits; e; e = run.edges[e - 1].previous) {
            const FlatEdge& edge = run.edges[e - 1];
            if (!flat_observed(x, f, r.var, edge.target))
                continue;
            if (r.values[edge.source] == r.entry)
                keep = true;
            else
                arms[count++] = {r.values[edge.source], edge.condition};
        }
        if (!keep && count)
            v = arms[--count].value;
        ir_var_write(x.m, r.var, flat_merge(x, arms, count, v));
    }
    run.count = run.exits = 0;
    run.regs.clear();
}

// Save the row both at a lookup suspension and at block exit. Rows are no
// longer emitted in numerical order, so a newly touched register inherits
// the entry version even in siblings already waiting for their read.
static void save_flat_row(IrTranslator& x, FlatRegion& run, u32 row, u32 width) {
    IrVar var;
    IrVal before, after;
    while (ir_take_write(x.m, &var, &before, &after)) {
        u32 j = 0;
        while (j < run.regs.count && run.regs[j].var != var)
            ++j;
        if (j == run.regs.count) {
            FlatRegister& r = *run.regs.grow(1);
            r.var = var;
            r.entry = before;
            for (u32 k = 0; k < width; ++k)
                r.values[k] = before;
        }
        run.regs[j].values[row] = after;
    }
}

static void route_flat(IrTranslator& x, FlatBlock* f, FlatRegion& run, u32 b, IrVal live, u32 width) {
    const Program& p = x.t.program;
    const Block& blk = p.blocks[b];
    const RdnaInst& last = p.insts[blk.end - 1];
    bool conditional = last.op >= OP_S_CBRANCH_SCC0 && last.op <= OP_S_CBRANCH_EXECNZ &&
                       blk.next[0] != blk.next[1];
    enter_loops(x, b);
    IrVal cond = IR_NONE;
    if (conditional) {
        cond = branch_taken(x, last);
        flat_conversions(x, cond, blk.next[0], blk.next[1]);
    } else {
        join_conversions(x, blk.next[0], true);
    }
    u32 i = x.rpo_index[b];
    u32 row = i - f[i].region;
    save_flat_row(x, run, row, width);
    IrVal taken = conditional ? x.land(live, cond) : live;
    for (u32 k = 0; k < (conditional ? 2u : 1u); ++k) {
        s32 next = blk.next[k];
        u32 j = next < 0 ? ~0u : x.rpo_index[next];
        // Taken is a subset of live. Subtracting it avoids rebuilding an inverse
        // comparison and a second EXEC intersection for the other edge.
        IrVal edge = k ? x.bxor(live, taken) : taken;
        bool inside = next >= 0 && f[j].region == f[i].region;
        u32& head = inside ? f[j].first_edge : run.exits;
        run.edges[run.count++] = {row, next, edge, head};
        head = run.count;
        if (inside)
            f[j].incoming = f[j].incoming ? x.lor(f[j].incoming, edge) : edge;
    }
}

struct FlatLookup {
    u32 place;
    IrVal live, slot, index, old;
};

static IrVal flat_arrival(IrTranslator& x, const FlatBlock& block, u32 i) {
    if (block.converged)
        return x.kbool(true);
    IrVal live = i == block.region ? ir_var_read(x.m, x.flat_live) : x.kbool(false);
    if (block.target)
        live = x.lor(live, x.eq(ir_var_read(x.m, x.flat_pc), x.k(i)));
    return block.incoming ? x.lor(live, block.incoming) : live;
}

// Multiplex the *inputs* to a lookup instead of selecting among separately
// loaded results. The OR guard keeps all three desktop views null when no
// member runs. The previous VGPR is part of the tuple: an empty EXEC reads
// lane zero of that old value. Ordinary IR numbering and the wave cache can
// then share the load and election, without treating UAV reads as invariant.
static void finish_lookups(IrTranslator& x, const u32* rpo, FlatBlock* f, FlatRegion& run,
                           FlatLookup* pending, u32 count, u32 width) {
    const Program& p = x.t.program;
    for (u32 j = 0; j < count && !x.t.failed; ++j) {
        FlatLookup& head = pending[j];
        if (!head.live)
            continue;
        IrVal active = head.live, slot = head.slot, index = head.index, old = head.old;
        u32 members = 1;
        for (u32 k = j + 1; k < count; ++k) {
            const FlatLookup& other = pending[k];
            if (!head.slot || !other.slot || !other.live)
                continue;
            slot = x.sel(other.live, other.slot, slot);
            index = x.sel(other.live, other.index, index);
            old = x.sel(other.live, other.old, old);
            active = x.lor(active, other.live);
            ++members;
        }
        // Emit the shared lookup in all mutually exclusive siblings before
        // their tails. A tail can contain a guarded root/directory load or
        // diagnostic, which opens an IR block or advances the memory epoch.
        // If that happens between otherwise identical loads, numbering
        // cannot share them and *each* sibling reads the real view on the
        // union predicate instead of only the selected sibling doing so.
        // Eligible single FORMAT_X loads are branchless (`element_access`,
        // `emit_element_run`); multiplex their bounded descriptor slots along
        // with index and old destination so their format, raw bias, compatible
        // null view and active guard match across the sibling emissions.
        auto restore = [&](u32 b, u32 row, u32 stop) {
            start_body(x, b);
            for (u32 n = p.blocks[b].first; n < stop; ++n)
                tags_transfer(x.t, x.t.tags, p.insts[n], n);
            for (u32 n = 0; n < run.regs.count; ++n)
                ir_var_write(x.m, run.regs[n].var, run.regs[n].values[row]);
        };
        auto member = [&](u32 k) {
            return pending[k].live && (k == j || (head.slot && pending[k].slot));
        };
        // Emit the shared lookup once when all siblings share the same EXEC mask, so guarded
        // lookups don't rely on GVN across separate blocks to deduplicate them.
        bool share_once = members > 1 && head.slot;
        IrVal shared_exec_lo = IR_NONE, shared_exec_hi = IR_NONE;
        if (share_once) {
            for (u32 k = j; k < count; ++k) {
                if (!member(k))
                    continue;
                u32 a = f[pending[k].place].lookup - 1;
                const RdnaInst& kin = p.insts[a];
                const RdnaOperand& so = kin.src[2];
                bool no_soffset = (so.kind == OPND_SPECIAL && so.reg == SRC_NULL) ||
                                  (so.kind == OPND_INLINE && so.reg == SRC_ZERO);
                if (kin.mem.offset || !no_soffset) {
                    share_once = false;
                    break;
                }
                u32 row = pending[k].place - f[pending[k].place].region;
                IrVal elo = IR_NONE, ehi = IR_NONE;
                for (u32 n = 0; n < run.regs.count; ++n) {
                    if (run.regs[n].var == x.sgpr_var[SRC_EXEC_LO])
                        elo = run.regs[n].values[row];
                    else if (!x.t.wave32 && run.regs[n].var == x.sgpr_var[SRC_EXEC_HI])
                        ehi = run.regs[n].values[row];
                }
                if (k == j) {
                    shared_exec_lo = elo;
                    shared_exec_hi = ehi;
                } else if (elo != shared_exec_lo || ehi != shared_exec_hi) {
                    share_once = false;
                    break;
                }
            }
        }
        IrVal shared_result = IR_NONE;
        for (u32 k = j; k < count && !x.t.failed; ++k) {
            if (!member(k))
                continue;
            FlatLookup& q = pending[k];
            u32 i = q.place, b = rpo[i], row = i - f[i].region, a = f[i].lookup - 1;
            restore(b, row, a);
            ir_begin_writes(x.m, active);
            if (share_once && shared_result != IR_NONE) {
                ir_var_write(x.m, x.vgpr_var[p.insts[a].dst[0].reg][0], shared_result);
            } else {
                if (head.slot) {
                    x.lookup_slot = slot;
                    x.lookup_index = index;
                    ir_var_write(x.m, x.vgpr_var[p.insts[a].dst[0].reg][0], old);
                }
                emit_range(x, a, a + 1);
                x.lookup_slot = IR_NONE;
                x.lookup_index = IR_NONE;
                if (share_once)
                    shared_result = ir_var_read(x.m, x.vgpr_var[p.insts[a].dst[0].reg][0]);
            }
            if (members == 1) {
                // No sibling to share this load: keep the original suspension path.
                ir_begin_writes(x.m, q.live);
                emit_range(x, a + 1, p.blocks[b].end);
                if (!x.t.failed)
                    route_flat(x, f, run, b, q.live, width);
                q.live = IR_NONE;
            } else {
                save_flat_row(x, run, row, width);
            }
        }
        for (u32 k = j; k < count && !x.t.failed; ++k) {
            if (!member(k))
                continue;
            FlatLookup& q = pending[k];
            u32 i = q.place, b = rpo[i], row = i - f[i].region, a = f[i].lookup - 1;
            restore(b, row, a + 1);
            ir_begin_writes(x.m, q.live);
            emit_range(x, a + 1, p.blocks[b].end);
            if (!x.t.failed)
                route_flat(x, f, run, b, q.live, width);
            q.live = IR_NONE;
        }
    }
}

static void emit_flat_region(IrTranslator& x, const u32* rpo, FlatBlock* f, FlatRegion& run, u32 start,
                             u32 end) {
    FlatLookup pending[FLAT_REGION_BLOCKS];
    u32 width = end - start;
    for (u32 depth = 0;; ++depth) {
        u32 count = 0;
        for (u32 i = start; i < end && !x.t.failed; ++i) {
            if (f[i].depth != depth)
                continue;
            u32 b = rpo[i];
            IrVal live = flat_arrival(x, f[i], i);
            begin_flat_block(x, run, f[i], i);
            ir_begin_writes(x.m, live);
            if (!f[i].lookup) {
                emit_block_body(x, b);
                if (!x.t.failed)
                    route_flat(x, f, run, b, live, width);
                continue;
            }
            const Block& blk = x.t.program.blocks[b];
            u32 a = f[i].lookup - 1;
            start_body(x, b);
            emit_range(x, blk.first, a);
            if (x.t.failed)
                return;
            const RdnaInst& in = x.t.program.insts[a];
            IrVal slot = ti_lookup_slot(x, in);
            pending[count++] = {i, live, slot, ti_vgpr(x, in.src[0].reg), ti_vgpr(x, in.dst[0].reg)};
            save_flat_row(x, run, i - start, width);
        }
        if (x.t.failed)
            return;
        if (!count)
            break;
        finish_lookups(x, rpo, f, run, pending, count, width);
    }
    ir_var_write(x.m, x.flat_live, x.kbool(false));
    end_flat_region(x, f, run, f[start].converged || f[start].skip_to == end, end);
}

// A guarded block's exits: control is known to have reached this block.
static void flat_jump(IrTranslator& x, const FlatBlock* f, u32 b, IrBlock next) {
    const Program& p = x.t.program;
    const Block& blk = p.blocks[b];
    const RdnaInst& last = p.insts[blk.end - 1];
    s32 taken = blk.next[0], other = blk.next[1];
    bool conditional = last.op >= OP_S_CBRANCH_SCC0 && last.op <= OP_S_CBRANCH_EXECNZ && taken != other;
    enter_loops(x, b);
    if (!conditional) {
        if (!flat_edge(x, f, b, taken))
            ir_br(x.m, next);
        return;
    }
    IrVal cond = branch_taken(x, last);
    if (flat_plain(x, b, taken) && flat_plain(x, b, other)) {
        IrVal live[2], pc[2];
        flat_target(x, b, taken, &live[0], &pc[0]);
        flat_target(x, b, other, &live[1], &pc[1]);
        ir_var_write(x.m, x.flat_live, x.sel(cond, live[0], live[1]));
        ir_var_write(x.m, x.flat_pc, x.sel(cond, pc[0], pc[1]));
        ir_br(x.m, next);
        return;
    }
    IrBlock arms[2] = {ir_block(x.m), ir_block(x.m)};
    s32 targets[2] = {taken, other};
    ir_cbr(x.m, cond, arms[0], arms[1]);
    for (u32 a = 0; a < 2; a++) {
        ir_seal(x.m, arms[a]);
        ir_set_block(x.m, arms[a]);
        if (!flat_edge(x, f, b, targets[a]))
            ir_br(x.m, next);
    }
}

// The IR block where the flat order reaches place j (`end` past the last), made when first needed.
static IrBlock flat_block_at(IrTranslator& x, const u32* rpo, u32 reached, u32 j, IrBlock end) {
    if (j >= reached)
        return end;
    if (x.block_ir[rpo[j]] == IR_NO_BLOCK)
        x.block_ir[rpo[j]] = ir_block(x.m);
    return x.block_ir[rpo[j]];
}

// The blocks of a flat program, in the IR block the prologue jumps to (block_ir of the first).
static void emit_flat(IrTranslator& x, const u32* rpo, u32 reached, FlatBlock* f) {
    Translator& t = x.t;
    IrModule* m = x.m;
    IrBlock end = ir_block(m);
    bool open = false; // the current IR block goes on into the next program block
    FlatRegion region{};
    for (u32 i = 0; i < reached && !t.failed; i++) {
        u32 b = rpo[i];
        if (x.block_ir[b] == IR_NO_BLOCK) {
            x.block_ir[b] = ir_current_block(m);
        } else {
            if (open)
                ir_br(m, x.block_ir[b]);
            ir_set_block(m, x.block_ir[b]);
            if (!f[i].header) // (headers once their back edges are in: see build)
                ir_seal(m, x.block_ir[b]);
        }
        if (u32 j = f[i].skip_to) {
            IrVal ahead = x.icmp(IR_ICMP_ULT, x.sub(ir_var_read(m, x.flat_pc), x.k(i)), x.k(j - i));
            IrBlock run = ir_block(m);
            ir_cbr(m, x.lor(ir_var_read(m, x.flat_live), ahead), run, flat_block_at(x, rpo, reached, j, end));
            ir_seal(m, run);
            ir_set_block(m, run);
        }
        if (f[i].predicated) {
            u32 stop = i + 1;
            while (stop < reached && f[stop].region == i)
                ++stop;
            emit_flat_region(x, rpo, f, region, i, stop);
            i = stop - 1;
            open = true;
            continue;
        }
        IrVal live = flat_arrival(x, f[i], i);
        ir_var_write(m, x.flat_live, live);
        IrBlock next = flat_block_at(x, rpo, reached, i + 1, end);
        IrBlock body = ir_block(m);
        ir_cbr(m, live, body, next);
        ir_seal(m, body);
        ir_set_block(m, body);
        u32 query;
        if (ti_rt_lifted_header(x, b, &query))
            ti_rt_emit(x, query);
        else
            emit_block_body(x, b);
        if (!t.failed)
            flat_jump(x, f, b, next);
        open = false;
    }
    region.regs.release();
    if (t.failed)
        return;
    if (open)
        ir_br(m, end);
    ir_seal(m, end);
    ir_set_block(m, end);
    if (x.ends_at_exit)
        ir_br(m, exit_block(x));
    else
        ir_ret(m);
}

// --- the prologue ------------------------------------------------------------------------------------

// Wave permutations use LDS hardware but not its memory. DS_NOP uses neither.
static bool program_uses_lds(const Translator& t) {
    const Program& p = t.program;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++)
            if (p.insts[i].enc == ENC_DS && p.insts[i].op != OP_DS_NOP &&
                p.insts[i].op != OP_DS_BPERMUTE_B32 && p.insts[i].op != OP_DS_SWIZZLE_B32 &&
                !p.insts[i].mem.gds)
                return true;
    }
    return false;
}

// Whether anything reads the console thread IDs: the thread ID VGPRs, or EXEC where a group's last console
// wave is partial. Where nothing does, the waves need no numbering (the HLSL numbers them all the same; the
// result is the same).
static bool thread_ids_read(const Translator& t) {
    if (t.wave_threads % (t.lanes * (u32)t.wave_lanes) != 0)
        return true;
    const Program& p = t.program;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            if (picks_registers_at_run_time(p.insts[i].op))
                return true;
            u8 regs[256] = {};
            vector_registers_read(p.insts[i], regs);
            for (u32 r = 0; r < t.info->thread_id_count && r < 3; r++)
                if (regs[r])
                    return true;
        }
    }
    return false;
}

// The console thread ID VGPR of `axis` for the half's lane, from the flat index (thread_id).
static IrVal thread_id(IrTranslator& x, u32 axis, u32 half) {
    const ShaderInfo& info = *x.t.info;
    u32 tx = info.threads[0] ? info.threads[0] : 1u;
    u32 ty = info.threads[1] ? info.threads[1] : 1u;
    u32 tz = info.threads[2] ? info.threads[2] : 1u;
    IrVal c = x.thread[half];
    if (axis == 0)
        return ty * tz == 1 ? c : x.urem(c, x.k(tx));
    if (axis == 1)
        return ty == 1 ? x.k(0) : tz == 1 ? x.udiv(c, x.k(tx)) : x.urem(x.udiv(c, x.k(tx)), x.k(ty));
    return tz == 1 ? x.k(0) : x.udiv(c, x.k(tx * ty));
}

// Exact lanes (write_compute_head / write_mesh_head and the register declarations): desktop groups of whole
// desktop waves of 32, one console wave each, numbered from a counter in groupshared memory; then every
// register's starting value.
static void emit_prologue(IrTranslator& x) {
    Translator& t = x.t;
    const ShaderInfo& info = *t.info;
    IrModule* m = x.m;
    if (!t.exact) {
        // Graphics: each desktop thread runs a console lane (see translate.h).
        x.lane = x.raw_lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
        x.subwave_base = IR_NONE;
        ti_graphics_prologue(x);
        write_var(x, x.scc_var, x.kbool(false));
        for (u32 slot = 0; slot < t.spill_vgpr_count; slot++)
            for (u32 lane = 0; lane < 64; lane++)
                if (t.spill_lanes[slot] & (1ull << lane))
                    write_var(x, x.spill_var[slot][lane], x.k(0));
        if (!x.stub_memory)
            ti_memory_prologue(x);
        return;
    }
    bool mesh = info.stage == SHADER_MESH;
    u32 tg_size_sgpr = ~0u;
    if (mesh) {
        ti_mesh_start(x);
    } else {
        // User SGPRs from the root constants, the group's IDs after them, the rest 0.
        for (u32 r = 0; r < 128; r++)
            write_var(x, x.sgpr_var[r], r < info.user_sgprs ? ti_user_data(x, r) : x.k(0));
        u32 at = info.user_sgprs;
        for (u32 axis = 0; axis < 3; axis++)
            if (info.group_id_mask & (1u << axis))
                write_var(x, x.sgpr_var[at++ & 127], x.dx(DXOP_GroupId, IR_I32, x.k(axis)));
        if (info.group_id_mask & 8u)
            tg_size_sgpr = at & 127; // written once the wave knows its place
    }

    bool subwave = mesh_subwave(t);
    x.raw_lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
    x.lane = subwave ? x.band(x.raw_lane, x.k(31)) : x.raw_lane;
    x.subwave_base = subwave ? x.band(x.raw_lane, x.k(32)) : IR_NONE;
    u32 lds_bytes = program_lds_bytes(t);
    if (lds_bytes) {
        x.lds = ir_array(m, IR_ARRAY_GROUPSHARED, lds_bytes / 4);
        x.lds_dwords = lds_bytes / 4;
    }
    IrVal wave_index = x.k(0);
    // Mesh shaders always number their waves: the outputs go by thread index.
    if (t.group_waves > 1 && (mesh || t.split || thread_ids_read(t) || tg_size_sgpr != ~0u)) {
        // Without room for the counter next to the program's LDS, its first dword holds it at the start:
        // console LDS starts undefined. (Mesh shaders keep it apart: check_mesh_program counts it.)
        bool borrow = !mesh && lds_bytes + 4 > DESKTOP_MAX_LDS_BYTES;
        IrArray counter = borrow ? x.lds : ir_array(m, IR_ARRAY_GROUPSHARED, 1);
        IrVal gi = ir_dxop(m, DXOP_FlattenedThreadIdInGroup, IR_VOID, nullptr, 0);
        ti_begin_guard(x, x.eq(gi, x.k(0)));
        ir_store(m, counter, x.k(0), x.k(0));
        ti_end_guard(x);
        x.dx(DXOP_Barrier, IR_VOID, x.k(9));
        IrVar first = ir_var(m, IR_I32);
        write_var(x, first, x.k(0));
        IrVal step = x.k(1);
        if (subwave) {
            IrVal active_hi = ir_extract(m, x.dx(DXOP_WaveActiveBallot, IR_VOID, x.kbool(true)), 1);
            step = x.sel(x.nonzero(active_hi), x.k(2), x.k(1));
        }
        ti_begin_guard(x, ir_dxop(m, DXOP_WaveIsFirstLane, IR_VOID, nullptr, 0));
        write_var(x, first, ir_atomic(m, IR_ATOMIC_ADD, counter, x.k(0), step));
        ti_end_guard(x);
        wave_index = x.dx(DXOP_WaveReadLaneFirst, IR_I32, ir_var_read(m, first));
        if (subwave)
            wave_index = x.add(wave_index, x.lshri(x.raw_lane, 5u));
        if (borrow)
            x.dx(DXOP_Barrier, IR_VOID, x.k(9));
    }
    IrVal console_wave = t.split ? x.lshri(wave_index, 1u) : wave_index;
    u32 console_waves = t.split ? t.group_waves / 2 : t.group_waves;
    x.upper_half = t.split ? x.nonzero(x.band(wave_index, x.k(1))) : IR_NONE;
    if (tg_size_sgpr != ~0u)
        write_var(x, x.sgpr_var[tg_size_sgpr], x.bor(x.shli(console_wave, 6u), x.k(console_waves & 0x3Fu)));
    x.thread_base = x.mul(wave_index, x.k(t.lanes * (u32)t.wave_lanes));
    x.thread[0] = x.add(x.thread_base, x.lane);
    x.thread[1] = x.add(x.thread[0], x.k(32));
    if (mesh)
        ti_mesh_registers(x, console_wave);

    // EXEC starts with the lanes that run: a group that doesn't fill its last console wave has its last
    // lanes off.
    bool partial = t.wave_threads % (t.lanes * (u32)t.wave_lanes) != 0;
    for (u32 h = 0; h < 2; h++) {
        IrVal exec = x.k(0xFFFFFFFFu);
        // When each host lane models both halves, a final guest wave with
        // 32..63 live lanes has *all* its low lanes. All earlier waves are full.
        // Leave the upper mask and partial low tails (including native64) alone.
        bool full_half = !mesh && t.lanes == 2 && h == 0 &&
                         t.wave_threads % 64u >= 32u;
        if (partial && !full_half)
            exec = x.mask_of(x.icmp(IR_ICMP_ULT, x.thread[t.lanes == 2 ? h : 0], x.k(t.wave_threads)));
        write_var(x, x.sgpr_var[SRC_EXEC_LO + h], exec);
    }
    write_var(x, x.scc_var, x.kbool(false));
    for (u32 r = 0; r < 256; r++)
        for (u32 h = 0; h < t.lanes; h++) {
            IrVal v = x.k(0);
            if (mesh && r == MESH_VERTEX_VGPR)
                v = x.mesh_vertex[h];
            else if (!mesh && r < info.thread_id_count)
                v = thread_id(x, r, h);
            write_var(x, x.vgpr_var[r][h], v);
        }
    for (u32 slot = 0; slot < t.spill_vgpr_count; slot++)
        for (u32 lane = 0; lane < 64; lane++)
            if (t.spill_lanes[slot] & (1ull << lane))
                write_var(x, x.spill_var[slot][lane], x.k(0));
    if (!x.stub_memory)
        ti_memory_prologue(x);
}

// --- the module's description ------------------------------------------------------------------------

// What module_flags needs to know about a handle value (a byte per value).
enum : u8 {
    HANDLE_FROM_HEAP = 1, // createHandleFromHeap, or annotated from one
    HANDLE_UAV = 2,       // annotated as an unordered access view
    HANDLE_TYPED = 4,     // annotated as a typed buffer or a texture
};

// Handles by value: what each annotateHandle says about its resource (two sweeps: block order needn't put
// a handle's creation before its annotation). Null if out of memory.
static u8* handle_kinds(const IrModule* m) {
    u8* kinds = (u8*)calloc(ir_value_count(m) + 1, 1);
    if (!kinds)
        return nullptr;
    for (u32 sweep = 0; sweep < 2; sweep++)
        for (u32 b = 0; b < ir_block_count(m); b++) {
            u32 n = ir_inst_count(m, b);
            for (u32 i = 0; i < n; i++) {
                IrInstView in = ir_inst(m, b, i);
                if (in.opcode != IR_OP_DXOP)
                    continue;
                if (sweep == 0 && in.aux == DXOP_CreateHandleFromHeap) {
                    kinds[in.value] = HANDLE_FROM_HEAP;
                } else if (sweep == 1 && in.aux == DXOP_AnnotateHandle) {
                    // args: opcode, handle, properties (see dxil_resource_properties_fields).
                    u32 props[2] = {};
                    ir_const_fields(m, in.args[2], props, 2);
                    u32 kind = props[0] & 0xFF;
                    u8 k = kinds[in.args[1]] & HANDLE_FROM_HEAP;
                    if (props[0] & (1u << 12))
                        k |= HANDLE_UAV;
                    if ((kind >= DXIL_KIND_TEXTURE1D && kind <= DXIL_KIND_TYPED_BUFFER) ||
                        kind == DXIL_KIND_TBUFFER)
                        k |= HANDLE_TYPED;
                    kinds[in.value] = k;
                }
            }
        }
    return kinds;
}

// The shader flags the module needs, from what it uses (the validator recomputes them, so they must be
// exact), and whether it still reads user data after ir_optimize; false if out of memory. Families that
// add operations needing other flags extend this.
static bool module_flags(const IrModule* m, bool raw_buffers, u64* out, bool* reads_user_data) {
    u64 flags = raw_buffers ? DXIL_FLAG_RAW_STRUCTURED_BUFFERS : 0;
    *reads_user_data = false;
    u8* kinds = handle_kinds(m);
    if (!kinds)
        return false;
    for (u32 b = 0; b < ir_block_count(m); b++) {
        u32 n = ir_inst_count(m, b);
        for (u32 i = 0; i < n; i++) {
            IrInstView in = ir_inst(m, b, i);
            if (in.type == IR_I64)
                flags |= DXIL_FLAG_INT64;
            for (u32 a = 0; a < in.arg_count; a++)
                if (ir_type(m, in.args[a]) == IR_I64)
                    flags |= DXIL_FLAG_INT64;
            if (in.opcode != IR_OP_DXOP)
                continue;
            // args[0] is the opcode; resource operations take their handle in args[1].
            switch (in.aux) {
            case DXOP_CBufferLoadLegacy:
                *reads_user_data = true; // the only constant buffer
                break;
            case DXOP_RawBufferLoad:
            case DXOP_RawBufferStore:
                // Raw views from the heap count as the validator counts them: shader resource views do,
                // unordered access views don't (declared ones count through `raw_buffers`).
                if (!(kinds[in.args[1]] & HANDLE_UAV))
                    flags |= DXIL_FLAG_RAW_STRUCTURED_BUFFERS;
                break;
            case DXOP_CreateHandleFromHeap: {
                u64 sampler = 0;
                ir_const_value(m, in.args[2], &sampler);
                flags |= sampler ? DXIL_FLAG_SAMPLER_HEAP : DXIL_FLAG_RESOURCE_HEAP;
                break;
            }
            case DXOP_TextureLoad:
            case DXOP_BufferLoad:
                // Typed views of four components read through unordered access views.
                if ((kinds[in.args[1]] & (HANDLE_UAV | HANDLE_TYPED)) == (HANDLE_UAV | HANDLE_TYPED))
                    flags |= DXIL_FLAG_TYPED_UAV_LOAD_FORMATS;
                break;
            case DXOP_AtomicBinOp:
            case DXOP_AtomicCompareExchange:
                if (in.overload == IR_I64) {
                    if (kinds[in.args[1]] & HANDLE_TYPED)
                        flags |= DXIL_FLAG_ATOMIC64_TYPED;
                    if (kinds[in.args[1]] & HANDLE_FROM_HEAP)
                        flags |= DXIL_FLAG_ATOMIC64_HEAP;
                }
                break;
            default:
                if (dxil_is_wave_op(in.aux))
                    flags |= DXIL_FLAG_WAVE_OPS;
                break;
            }
        }
    }
    free(kinds);
    *out = flags;
    return true;
}

static u32 count_insts(const IrModule* m) {
    u32 n = 0;
    for (u32 b = 0; b < ir_block_count(m); b++)
        n += ir_inst_count(m, b);
    return n;
}

// Blocks times instructions of the optimized module (blocks ir_optimize removed are empty): what the
// driver's dense sets grow with (see BRANCHY_MAX_COST).
static u64 driver_cost(const IrModule* m, u32 insts) {
    u64 blocks = 0;
    for (u32 b = 0; b < ir_block_count(m); b++)
        blocks += ir_inst_count(m, b) != 0;
    return blocks * insts;
}

static bool describe(IrTranslator& x) {
    const Translator& t = x.t;
    IrShaderDesc& d = *x.desc;
    u32 n = 0;
    bool raw = x.uses_shadow || t.root_used != 0 || t.out->uses_address_directory || t.out->uses_miss_record;
    // The prologue reads every user SGPR: the buffer is declared only if a read survives ir_optimize.
    bool reads_user_data = false;
    u64 flags = 0;
    if (!module_flags(x.m, raw, &flags, &reads_user_data))
        return false;
    if (reads_user_data && user_data_dwords(*t.info))
        d.resources[n++] = user_data_resource(t);
    if (x.uses_shadow) {
        d.resources[n++] = shadow_resource();
    }
    if (t.out->uses_address_directory)
        d.resources[n++] = directory_resource(false);
    if (t.out->uses_miss_record)
        d.resources[n++] = directory_resource(true);
    for (u32 i = 0; i < t.info->parameter_count && i < SHADER_MAX_ROOT_PARAMETERS; i++)
        if (t.root_used & (1ull << i))
            d.resources[n++] = root_resource(t, i, x.coherent_views);
    for (u32 i = 0; i < SHADER_MAX_INLINE_SAMPLERS; i++)
        if (x.inline_samplers_used & (1u << i))
            d.resources[n++] = sampler_resource(i, (t.sampler_compare >> i) & 1);
    // Vertex and geometry shaders declaring an unordered access view (the miss record of a capped loop, a
    // root UAV) say so, as DXC marks them and the validator checks.
    if (t.info->stage == SHADER_VERTEX || t.info->stage == SHADER_GEOMETRY)
        for (u32 i = 0; i < n; i++)
            if (d.resources[i].resource_class == DXIL_CLASS_UAV)
                flags |= DXIL_FLAG_UAVS_EVERY_STAGE;
    DxilShaderDesc& s = d.desc;
    s.sm_minor = 6;
    s.flags = flags;
    s.resources = d.resources;
    s.resource_count = n;
    if (t.info->stage == SHADER_MESH) {
        ti_mesh_finish(x);
        return true;
    }
    if (!t.exact)
        return ti_graphics_describe(x, s);
    s.kind = DXIL_SHADER_COMPUTE;
    s.numthreads[0] = t.group_waves * t.wave_lanes;
    s.numthreads[1] = s.numthreads[2] = 1;
    s.wave_size = t.wave_lanes;
    return true;
}

// --- driver ------------------------------------------------------------------------------------------

// Prologue, blocks in reverse postorder, jumps. False on failure (t.failed or an allocation).
static bool build(IrTranslator& x) {
    Translator& t = x.t;
    const Program& p = t.program;
    IrModule* m = x.m;
    u32* rpo = (u32*)malloc(sizeof(u32) * (p.block_count + 1));
    x.block_ir = (IrBlock*)malloc(sizeof(IrBlock) * (p.block_count + 1));
    x.edges_expected = (u32*)calloc(p.block_count + 1, sizeof(u32));
    x.edges_emitted = (u32*)calloc(p.block_count + 1, sizeof(u32));
    x.loop_cap = (u32*)calloc(p.block_count + 1, sizeof(u32));
    x.loop_counter = (IrVar*)calloc(p.block_count + 1, sizeof(IrVar));
    x.rpo_index = (u32*)calloc(p.block_count + 1, sizeof(u32));
    x.lds_written_at = (u8*)calloc(p.block_count + 1, 1);
    x.no_barrier = (u8*)calloc(p.block_count + 1, 1);
    if (!rpo || !x.block_ir || !x.edges_expected || !x.edges_emitted || !x.loop_cap || !x.loop_counter ||
        !x.rpo_index || !x.lds_written_at || !analyze_scc(x)) {
        free(rpo);
        translator_fail(t, "out of memory");
        return false;
    }
    u32 reached = 0;
    bool cfg_reducible = true;
    ti_rt_redirect(x);
    const char* why = flow_block_order(t, rpo, &reached, x.loop_cap, &cfg_reducible);
    if (why) {
        free(rpo);
        translator_fail(t, "IR: control flow with %s", why);
        return false;
    }
    IrredPlan* irred = nullptr;
    if (!cfg_reducible) {
        irred = plan_irreducible(t);
        if (irred) {
            for (u32 b = 0; b < p.block_count; b++)
                x.rpo_index[b] = irred->final_rpo_pos[b] == IRRED_NONE ? 0u : irred->final_rpo_pos[b];
        }
    }
    ti_rt_cap_feeds(x);
    bool capped = false;
    if (!irred) {
        for (u32 i = 0; i < reached; i++) {
            x.rpo_index[rpo[i]] = i;
            capped |= x.loop_cap[rpo[i]] != 0;
        }
    } else {
        for (u32 i = 0; i < reached; i++)
            capped |= x.loop_cap[rpo[i]] != 0;
    }
    t.uses_lds = t.exact && program_uses_lds(t);
    plan_memory_ordering(x);
    // (Mesh shaders' smaller limit is check_mesh_program's, after building, as in the HLSL.)
    if (t.info->stage != SHADER_MESH && program_lds_bytes(t) > DESKTOP_MAX_LDS_BYTES) {
        irred_release(irred);
        free(rpo);
        translator_fail(t, "%u bytes of LDS, more than a desktop group has", program_lds_bytes(t));
        return false;
    }

    // Variables, then the blocks: the prologue first (the IR's entry), one per reached program block.
    for (u32 r = 0; r < 128; r++)
        x.sgpr_var[r] = ir_var(m, IR_I32);
    x.scc_var = ir_var(m, IR_I1);
    for (u32 r = 0; r < 256; r++)
        for (u32 h = 0; h < t.lanes; h++)
            x.vgpr_var[r][h] = ir_var(m, IR_I32);
    for (u32 slot = 0; slot < t.spill_vgpr_count; slot++)
        for (u32 lane = 0; lane < 64; lane++)
            if (t.spill_lanes[slot] & (1ull << lane))
                x.spill_var[slot][lane] = ir_var(m, IR_I32);
    for (u32 i = 0; i < reached; i++)
        if (x.loop_cap[rpo[i]])
            x.loop_counter[rpo[i]] = ir_var(m, IR_I32);
    x.capped_site = ir_var(m, IR_I32);
    x.capped_info = ir_var(m, IR_I32);
    for (u32 i = 0; i < 3; i++)
        x.capped_compare[i] = ir_var(m, IR_I32);
    x.break_at_cap = has_groups(t) && t.group_waves > 1 && program_has_barrier(t);
    x.capped_hit = ir_var(m, IR_I1);
    x.float_mode_init = t.info->has_initial_float_mode ? t.info->initial_float_mode : 0xC0u;
    x.float_mode_const = true;
    for (u32 i = 0; i < p.count; i++) {
        const RdnaInst& in = p.insts[i];
        if (in.op == OP_S_ROUND_MODE || in.op == OP_S_DENORM_MODE) {
            x.float_mode_const = false;
            break;
        }
        if (in.op == OP_S_SETREG_B32 || in.op == OP_S_SETREG_IMM32_B32) {
            u32 h = (u32)in.simm16 & 0xFFFFu;
            if ((h & 0x3Fu) == 1 && ((h >> 6) & 0x1Fu) < 8) {
                x.float_mode_const = false;
                break;
            }
        }
    }
    if (!x.float_mode_const)
        x.float_mode = ir_var(m, IR_I32);
    if (t.info->stage == SHADER_MESH)
        ti_mesh_outputs(x);
    // Flat programs are compute programs (the only ones that get near the size) whose waves never break out
    // of capped loops (whose ways out the flat order doesn't have).
    x.flat_possible = !irred && t.info->stage == SHADER_COMPUTE && !x.break_at_cap;
    x.flat = x.flat_possible && x.flat_choice == IR_FLAT_ALWAYS;
    FlatBlock* flat = x.flat ? plan_flat(x, rpo, reached) : nullptr;
    if (x.flat && !flat) {
        irred_release(irred);
        free(rpo);
        translator_fail(t, "out of memory");
        return false;
    }
    IrBlock prologue = ir_block(m);
    if (irred) {
        u32 cap_val = x.break_at_cap ? 0u : default_stage_loop_cap(t.info->stage);
        for (u32 h = 0; h < irred->header_count; h++) {
            irred->headers[h].ir_block = ir_block(m);
            irred->headers[h].sel_var = ir_var(m, IR_I32);
            irred->headers[h].loop_cap = cap_val;
            if (cap_val) {
                irred->headers[h].loop_counter = ir_var(m, IR_I32);
                capped = true;
            }
        }
        // Cap any reducible back-edges between real blocks in an irreducible shader too.
        if (cap_val) {
            for (u32 i = 0; i < irred->final_reached; i++) {
                u32 u = irred->final_rpo[i];
                if (u >= p.block_count)
                    continue;
                const Block& blk = p.blocks[u];
                for (u32 k = 0; k < 2; k++) {
                    if (blk.next[k] >= 0 && irred->redirect[u * 2 + k].header == IRRED_NONE) {
                        u32 v = (u32)blk.next[k];
                        if (irred->final_rpo_pos[v] <= irred->final_rpo_pos[u] && !x.loop_cap[v]) {
                            x.loop_cap[v] = cap_val;
                            x.loop_counter[v] = ir_var(m, IR_I32);
                            capped = true;
                        }
                    }
                }
            }
        }
    }
    for (u32 b = 0; b < p.block_count; b++)
        x.block_ir[b] = IR_NO_BLOCK;
    if (irred) {
        for (u32 i = 0; i < irred->final_reached; i++)
            if (irred->final_rpo[i] < p.block_count)
                x.block_ir[irred->final_rpo[i]] = ir_block(m);
    } else {
        for (u32 i = 0; i < reached; i++)
            if (!flat || i == 0 || flat[i].header)
                x.block_ir[rpo[i]] = ir_block(m);
    }
    x.edges_expected[0] = 1; // from the prologue
    for (u32 i = 0; i < reached; i++) {
        const Block& blk = p.blocks[rpo[i]];
        if (blk.next[0] >= 0)
            x.edges_expected[blk.next[0]]++;
        if (blk.next[1] >= 0 && blk.next[1] != blk.next[0])
            x.edges_expected[blk.next[1]]++;
    }

    // Only the first guest block, and only when its sole predecessor is the
    // reconverged prologue. A later host-divergent path might not contain the
    // lane selected by WaveReadLaneAt. Do not extrapolate into that path.
    x.whole_entry = !flat && (!irred || irred->entry_node == 0) && x.edges_expected[0] == 1
                        ? x.block_ir[0] : IR_NO_BLOCK;
    ir_set_block(m, prologue);
    ir_seal(m, prologue);
    if (!x.float_mode_const)
        ir_var_write(m, x.float_mode, x.k(x.float_mode_init));
    emit_prologue(x);
    ti_rt_prologue(x);
    // (The prologue decides store_outputs.) Programs that store outputs, mesh shaders with capped loops,
    // and programs with flat/global memory ops (which can defer directory miss recording to one exit flush)
    // converge at a single exit block.
    x.ends_at_exit = x.store_outputs || (capped && t.info->stage == SHADER_MESH) || program_has_flat_ops(p);
    if (x.ends_at_exit) {
        for (u32 h = 0; h < 2; h++) {
            x.deferred_miss_first[h] = ir_var(m, IR_I32);
            ir_var_write(m, x.deferred_miss_first[h], x.k(0));
            x.deferred_miss_last[h] = ir_var(m, IR_I32);
            ir_var_write(m, x.deferred_miss_last[h], x.k(0));
        }
        x.deferred_miss_oob = ir_var(m, IR_I1);
        ir_var_write(m, x.deferred_miss_oob, x.kbool(false));
    } else {
        for (u32 h = 0; h < 2; h++) {
            x.deferred_miss_first[h] = IR_NONE;
            x.deferred_miss_last[h] = IR_NONE;
        }
        x.deferred_miss_oob = IR_NONE;
    }
    x.deferred_miss_used = false;
    // Loop counters start at 0 here too, so that no path reads one unwritten (a loop at the first block is
    // entered from here).
    for (u32 i = 0; i < reached; i++)
        if (x.loop_cap[rpo[i]])
            write_var(x, x.loop_counter[rpo[i]], x.k(0));
    if (irred) {
        for (u32 h = 0; h < irred->header_count; h++) {
            write_var(x, irred->headers[h].sel_var, x.k(0));
            if (irred->headers[h].loop_cap)
                write_var(x, irred->headers[h].loop_counter, x.k(0));
        }
    }
    if (x.break_at_cap)
        write_var(x, x.capped_hit, x.kbool(false));
    plan_lds_fences(x, rpo, reached); // (once the prologue made the LDS)
    plan_mesh_barriers(x);
    if (flat) {
        x.flat_live = ir_var(m, IR_I1);
        x.flat_pc = ir_var(m, IR_I32);
        ir_var_write(m, x.flat_live, x.kbool(true));
        ir_var_write(m, x.flat_pc, x.k(0));
        ir_br(m, x.block_ir[0]);
        emit_flat(x, rpo, reached, flat);
        free(flat);
    } else if (irred) {
        if (irred->entry_node < p.block_count) {
            ir_br(m, x.block_ir[irred->entry_node]);
        } else {
            IrredHeader& eh = irred->headers[irred->entry_node - p.block_count];
            ir_var_write(m, eh.sel_var, x.k(irred->entry_sel));
            ir_br(m, eh.ir_block);
        }
        for (u32 i = 0; i < irred->final_reached && !t.failed; i++) {
            u32 n = irred->final_rpo[i];
            if (n >= p.block_count) {
                emit_irred_header(x, *irred, n - p.block_count);
                continue;
            }
            ir_set_block(m, x.block_ir[n]);
            u32 query;
            if (ti_rt_lifted_header(x, n, &query)) {
                ti_rt_emit(x, query);
                if (!t.failed && !x.rt_feeds[query])
                    emit_lifted_jump(x, n);
                if (!x.rt_feeds[query])
                    continue;
            }
            emit_block_body(x, n);
            if (!t.failed)
                emit_irred_jump(x, *irred, n);
        }
        irred_release(irred);
    } else {
        ir_br(m, x.block_ir[0]);
        edge_done(x, 0);
        for (u32 i = 0; i < reached && !t.failed; i++) {
            u32 b = rpo[i];
            ir_set_block(m, x.block_ir[b]);
            u32 query;
            if (ti_rt_lifted_header(x, b, &query)) {
                ti_rt_emit(x, query);
                if (!t.failed && !x.rt_feeds[query])
                    emit_lifted_jump(x, b);
                if (!x.rt_feeds[query])
                    continue;
            }
            emit_block_body(x, b);
            if (!t.failed)
                emit_jump(x, b, capped);
        }
    }
    free(rpo);
    if (!t.failed && x.capped_block != IR_NO_BLOCK)
        emit_capped(x);
    if (t.failed || (!t.exact && !ti_graphics_finish(x)))
        return false;
    if (x.ends_at_exit && x.exit_block != IR_NO_BLOCK) {
        // Every jump to the end is in: flush outputs (if any) and any deferred directory miss record.
        ir_seal(m, x.exit_block);
        ir_set_block(m, x.exit_block);
        if (x.store_outputs)
            ti_graphics_exit(x);
        ti_flush_directory_miss(x, IR_NONE);
        ir_ret(m);
    }
    // Blocks whose expected edges didn't all come (jumps on known conditions) are complete now.
    for (IrBlock b = 0; b < ir_block_count(m); b++)
        ir_seal(m, b);
    return t.info->stage != SHADER_MESH || ti_mesh_check(x);
}

// Lossless delta encoding of normalized tag snapshots. Adjacent guest blocks commonly
// keep most fields unchanged. Bound speculative packing memory and retain the original
// allocation when the input is incompressible. No probabilistic equality is used.
struct FlatTagProof {
    static constexpr usize CHUNK = 64;
    static constexpr usize CHUNKS = (sizeof(TagState) + CHUNK - 1) / CHUNK;
    static constexpr usize BITMAP_BYTES = (CHUNKS + 7) / 8;
    u8* data = nullptr;
    usize size = 0;
    const TagState* dense = nullptr;
    TagState decoded;
    usize cursor = 0;
    u32 count = 0, next = 0;

    void capture(const TagState* old, u32 n) {
        dense = old;
        count = n;
        usize capacity = (usize)n * sizeof(TagState) / 2;
        data = (u8*)malloc(capacity);
        if (!data) return;
        TagState prev = {};
        memset(&prev, 0, sizeof(prev));
        for (u32 b = 0; b < n; ++b) {
            TagState cur = old[b];
            normalize_flat_tail_state(cur);
            if (BITMAP_BYTES > capacity - size) break;
            u8* bitmap = data + size;
            memset(bitmap, 0, BITMAP_BYTES);
            size += BITMAP_BYTES;
            bool ok = true;
            for (usize k = 0; k < CHUNKS; ++k) {
                usize offset = k * CHUNK;
                usize bytes = sizeof(TagState) - offset;
                if (bytes > CHUNK) bytes = CHUNK;
                const u8* src = (const u8*)&cur + offset;
                if (!memcmp(src, (const u8*)&prev + offset, bytes)) continue;
                if (bytes > capacity - size) { ok = false; break; }
                bitmap[k / 8] |= (u8)(1u << (k & 7));
                memcpy(data + size, src, bytes);
                size += bytes;
            }
            if (!ok) break;
            memcpy(&prev, &cur, sizeof(prev));
            if (b + 1 == n) {
                dense = nullptr;
                memset(&decoded, 0, sizeof(decoded));
                return;
            }
        }
        free(data);
        data = nullptr;
        size = 0;
    }

    bool decode(u32 block) {
        if (!data || block != next || block >= count || BITMAP_BYTES > size - cursor)
            return false;
        const u8* bitmap = data + cursor;
        cursor += BITMAP_BYTES;
        for (usize k = 0; k < CHUNKS; ++k) {
            if (!(bitmap[k / 8] & (1u << (k & 7)))) continue;
            usize offset = k * CHUNK;
            usize bytes = sizeof(TagState) - offset;
            if (bytes > CHUNK) bytes = CHUNK;
            if (bytes > size - cursor) return false;
            memcpy((u8*)&decoded + offset, data + cursor, bytes);
            cursor += bytes;
        }
        ++next;
        return true;
    }

    bool check(u32 block, bool reached, const TagState& state) {
        if (dense) return !reached || same_flat_tail_state(dense[block], state);
        return decode(block) && (!reached || same_flat_tail_state(decoded, state));
    }
    bool complete() const { return dense || (next == count && cursor == size); }
    ~FlatTagProof() { free(data); }
};

// Cheap preliminary screen before building the full dominance and proof information.
// A few duplicate ALU operations do not justify another analysis of a giant shader.
static bool flat_tail_loads(const Program& p, u32 minimum) {
    for (u32 i = 0, loads = 0; i < p.count; ++i)
        if (p.insts[i].op == OP_BUFFER_LOAD_FORMAT_X && ++loads >= minimum)
            return true;
    return false;
}

static bool translate_ir_once(const void* code, u32 size, const ShaderInfo& info, const ShaderTarget& target,
                              IrModule* ir, IrShaderDesc* desc, TranslatedShader* out,
                              const IrTranslateOptions& options, bool keep_exec_guards, bool* recheck,
                              bool* too_big, bool try_flat_tails, bool* shared_flat_tails, FlatRetryTags* retry) {
    Text keep = out->hlsl;
    memset(out, 0, sizeof(*out));
    out->hlsl = keep;
    out->hlsl.clear();
    memset(desc, 0, sizeof(*desc));
    ir_reset(ir);
    // The float math of translated programs keeps NaNs, infinities and signed zeros, as the console's
    // does (dxil_from_ir declares no fast math): the IR folds only what holds for every value.
    ir_set_fast_math(ir, false);
    // Compute waves are pinned to 32 lanes (describe: wave_size); mesh programs on GPUs whose waves may
    // exceed 32 lanes run in 32-lane subwaves (mesh_subwave), so WaveGetLaneIndex is not bounded to 32;
    // vertex, geometry and pixel shader waves have the size the device picks.
    bool any_wave_size = info.stage == SHADER_VERTEX || info.stage == SHADER_GEOMETRY ||
                         info.stage == SHADER_PIXEL ||
                         (info.stage == SHADER_MESH && (target.wave_min != 32 || target.wave_max != 32));
    *recheck = false;
    *too_big = false;
    *shared_flat_tails = false;
    IrTranslator* x = (IrTranslator*)calloc(1, sizeof(IrTranslator));
    if (!x) {
        snprintf(out->error, sizeof(out->error), "out of memory");
        return false;
    }
    x->m = ir;
    x->desc = desc;
    x->exit_block = IR_NO_BLOCK;
    x->capped_block = IR_NO_BLOCK;
    x->guard_join = IR_NO_BLOCK;
    x->wave_cache_block = IR_NO_BLOCK;
    x->lds = ~0u;
    x->stub_memory = options.stub_memory;
    x->flat_choice = options.flat;
    x->stub_sink = ~0u;
    x->t.may_split = !options.whole_waves;
    x->t.keep_lane_liveness = options.flat == IR_FLAT_ALWAYS && !keep_exec_guards;
    bool ok = translate_prepare(x->t, code, size, info, target, out, keep_exec_guards, nullptr, true, retry);
    // This is a second front-end analysis, only warranted on very large flat programs. Bound the
    // extra retained state per compile: worker scheduling must not get an unbounded allocation.
    const Program& guest = x->t.program;
    u64 proof_bytes = (u64)guest.block_count * (sizeof(TagState) + sizeof(Block) + 2 * sizeof(FlatCapProof)) +
                      guest.count;
    if (ok && try_flat_tails && x->t.keep_lane_liveness && !x->t.ray_tracing && !info.gfx7 &&
        info.stage == SHADER_COMPUTE && guest.block_count >= 1024 && guest.count <= 262144 &&
        proof_bytes <= MiB(144) && flat_tail_loads(guest, 64)) {
        u32 n = x->t.program.block_count;
        Program& p = x->t.program;
        // Plan against a small copy of the edges. Skip the expensive proof/re-analysis unless
        // enough expensive loads actually disappear (rather than only a few empty blocks).
        Block* original = p.blocks;
        Block* planned = (Block*)malloc((usize)n * sizeof(Block));
        bool profitable = false;
        if (planned) {
            memcpy(planned, original, (usize)n * sizeof(Block));
            p.blocks = planned;
            profitable = flow_share_flat_tails(x->t, 16);
            p.blocks = original;
        }
        FlatCapProof* caps = profitable ? (FlatCapProof*)calloc(2ull * n, sizeof(FlatCapProof)) : nullptr;
        u8* annotations = profitable ? (u8*)malloc(p.count) : nullptr;
        if (caps && annotations && flat_cap_proof(x->t, caps)) {
            for (u32 i = 0; i < p.count; ++i)
                annotations[i] = flat_tail_annotation(x->t, i);
            u8 spill_slot[256];
            u64 spill_lanes[SHADER_MAX_SPILL_VGPRS];
            memcpy(spill_slot, x->t.spill_slot, sizeof(spill_slot));
            memcpy(spill_lanes, x->t.spill_lanes, sizeof(spill_lanes));
            *shared_flat_tails = true;
            FlatTagProof old;
            old.capture(x->t.block_entry, n);
            if (old.dense)
                x->t.block_entry = nullptr;
            Program guest_program = p;
            guest_program.blocks = planned;
            planned = nullptr;
            free(original);
            p = {};
            translate_release(x->t);
            memset(&x->t, 0, sizeof(x->t));
            Text keep_hlsl = out->hlsl;
            memset(out, 0, sizeof(*out));
            out->hlsl = keep_hlsl;
            x->t.may_split = !options.whole_waves;
            x->t.keep_lane_liveness = true;
            ok = translate_prepare(x->t, code, size, info, target, out, keep_exec_guards, &guest_program, true);
            // Do not change the compiler's representation of retained blocks downstream either:
            // a join can lose information yet still *successfully* emit different code.
            ok = ok && !memcmp(spill_slot, x->t.spill_slot, sizeof(spill_slot)) &&
                 !memcmp(spill_lanes, x->t.spill_lanes, sizeof(spill_lanes));
            for (u32 b = 0; ok && b < n; ++b) {
                bool reached = x->t.block_reached[b];
                ok = old.check(b, reached, x->t.block_entry[b]);
                if (!reached) continue;
                const Block& blk = x->t.program.blocks[b];
                for (u32 i = blk.first; ok && i < blk.end; ++i)
                    ok = annotations[i] == flat_tail_annotation(x->t, i);
            }
            if (ok)
                ok = old.complete() && flat_cap_proof(x->t, caps + n) && !memcmp(caps, caps + n, n * sizeof(*caps));
            free(const_cast<TagState*>(old.dense));
        }
        free(planned);
        free(caps);
        free(annotations);
    }
    if (ok)
        flatten_descriptor_loops(x->t);
    if (ok && !x->t.ray_tracing)
        translate_memory_summary(x->t);

    if (ok) {
        ir_set_wave_lanes(ir, any_wave_size ? 0 : x->t.wave_lanes);
        ir_set_full_wave_votes(ir, info.stage != SHADER_PIXEL || target.helper_lane_waves);
        ir_set_single_wave_group(ir, info.stage == SHADER_COMPUTE && x->t.group_waves == 1);
    }
    if (ok && !x->t.exact)
        ok = ti_graphics_prepare(*x);
    if (ok) {
        u64 t_build0 = 0;
        unsigned int aux = 0;
#if defined(_M_X64)
        _mm_lfence();
        t_build0 = __rdtsc();
        _mm_lfence();
#endif
        ok = build(*x) && !x->t.failed;
#if defined(_M_X64)
        u64 t_build1 = __rdtscp(&aux);
        _mm_lfence();
        if (t_build1 >= t_build0)
            out->ir_build_ticks = t_build1 - t_build0;
#endif
    }
    if (ok) {
        desc->insts_built = count_insts(ir);
        u64 t_opt0 = 0;
        unsigned int aux = 0;
#if defined(_M_X64)
        _mm_lfence();
        t_opt0 = __rdtsc();
        _mm_lfence();
#endif
        ir_optimize(ir);
#if defined(_M_X64)
        u64 t_opt1 = __rdtscp(&aux);
        _mm_lfence();
        if (t_opt1 >= t_opt0)
            out->ir_opt_ticks = t_opt1 - t_opt0;
#endif
        if (ir_error(ir)) {
            snprintf(out->error, sizeof(out->error), "IR: %s", ir_error(ir));
            ok = false;
        } else if (!ir_is_reducible(ir)) {
            snprintf(out->error, sizeof(out->error), "IR: control flow with a loop with several entries");
            ok = false;
        }
    }
    if (ok) {
        desc->insts_final = count_insts(ir);
        u64 limit = options.branchy_max_cost ? options.branchy_max_cost : BRANCHY_MAX_COST;
        *too_big = x->flat_possible && !x->flat && x->flat_choice == IR_FLAT_BY_COST &&
                   driver_cost(ir, desc->insts_final) > limit;
    }
    if (ok && !*too_big) {
        if (!describe(*x)) {
            if (!out->error[0])
                snprintf(out->error, sizeof(out->error), "out of memory");
            ok = false;
        }
    }
    *recheck = x->t.lane_check_failed;
    if (ok && *too_big && !*recheck && !keep_exec_guards && !info.gfx7 && info.stage == SHADER_COMPUTE &&
        !x->t.ray_tracing && !*shared_flat_tails) {
        // The size decision was made by the original branchy build, not a
        // guessed threshold. Non-RT emission reads the decoded graph and its
        // block-entry tags; mutable lane-write annotations and all IR state
        // are intentionally not retained. The next flat analysis rebuilds
        // liveness, lane annotations and its own memory summary.
        retry->program = x->t.program;
        retry->entry = x->t.block_entry;
        retry->reached = x->t.block_reached;
        retry->xor_role = x->t.xor_swap_role;
        retry->lane_read = x->t.lane_read_value;
        memcpy(retry->spill_slot, x->t.spill_slot, sizeof(retry->spill_slot));
        memcpy(retry->spill_lanes, x->t.spill_lanes, sizeof(retry->spill_lanes));
        retry->vgpr_count = x->t.vgpr_count;
        retry->group_waves = x->t.group_waves;
        retry->wave_threads = x->t.wave_threads;
        retry->lanes = x->t.lanes;
        retry->wave_lanes = x->t.wave_lanes;
        retry->wave32 = x->t.wave32;
        retry->exact = x->t.exact;
        retry->split = x->t.split;
        x->t.program = {};
        x->t.block_entry = nullptr;
        x->t.block_reached = nullptr;
        x->t.xor_swap_role = nullptr;
        x->t.lane_read_value = nullptr;
    }
    translate_release(x->t);
    free(x->block_ir);
    free(x->edges_expected);
    free(x->edges_emitted);
    free(x->loop_cap);
    free(x->loop_counter);
    free(x->rpo_index);
    free(x->lds_written_at);
    free(x->no_barrier);
    free(x->scc_live_after);
    x->conversions.release();
    free(x);
    return ok;
}

bool shader_translate_ir(const void* code, u32 size, const ShaderInfo& info, const ShaderTarget& target,
                         IrModule* ir, IrShaderDesc* desc, TranslatedShader* out,
                         const IrTranslateOptions* options) {
    IrTranslateOptions defaults = {};
    const IrTranslateOptions& o = options ? *options : defaults;
    if (info.stage == SHADER_MESH && info.mesh_root_end != mesh_user_end(info)) {
        Text keep = out->hlsl;
        memset(out, 0, sizeof(*out));
        out->hlsl = keep;
        out->hlsl.clear();
        // As shader_translate refuses it.
        snprintf(out->error, sizeof(out->error),
                 "mesh shader whose root data ends at s%u, but its user SGPRs at s%u", info.mesh_root_end,
                 mesh_user_end(info));
        return false;
    }
    IrTranslateOptions choice = o;
    if (info.cs_flat && choice.flat == IR_FLAT_BY_COST)
        choice.flat = IR_FLAT_ALWAYS;
    bool keep_exec_guards = false, recheck = false, too_big = false, ok = false;
    bool try_flat_tails = true, shared_flat_tails = false;
    FlatRetryTags retry = {};
    u64 total_build_ticks = 0;
    u64 total_opt_ticks = 0;
    for (;;) {
        ok = translate_ir_once(code, size, info, target, ir, desc, out, choice, keep_exec_guards, &recheck,
                               &too_big, try_flat_tails, &shared_flat_tails, &retry);
        total_build_ticks += out->ir_build_ticks;
        total_opt_ticks += out->ir_opt_ticks;
        // New join points can make static descriptor tags less precise. Retain every program that
        // translated before: on failure retry the original guest CFG before other fallbacks.
        if (!ok && shared_flat_tails) {
            translate_release_retry(retry);
            try_flat_tails = false;
            continue;
        }
        // The lane analysis is only an optimization: where emission disagrees with it, do without.
        if (recheck && !keep_exec_guards) {
            translate_release_retry(retry);
            keep_exec_guards = true;
            continue;
        }
        // Too big for the driver with its branches: flat (see BRANCHY_MAX_COST).
        if (ok && too_big) {
            choice.flat = IR_FLAT_ALWAYS;
            continue;
        }
        out->ir_build_ticks = total_build_ticks;
        out->ir_opt_ticks = total_opt_ticks;
        translate_release_retry(retry);
        return ok;
    }
}
