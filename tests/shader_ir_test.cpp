// Shader IR: folding, SSA construction, value numbering, dead code removal, the verifier, dumps, a
// randomized check that optimized programs compute what their source does, and build/optimize speed.

#include <initializer_list>
#include <math.h>
#include <string.h>
#include <windows.h>

#include "common/log.h"
#include "shader/dxil_ops.h"
#include "shader/ir.h"
#include "shader/text.h"
#include "test.h"

// --- helpers --------------------------------------------------------------------------------------------

static IrModule* g_m;

static void begin(IrModule* m) {
    ir_reset(m);
    IrBlock entry = ir_block(m);
    ir_set_block(m, entry);
    ir_seal(m, entry);
}

static IrVal thread_id(IrModule* m, u32 component) {
    IrVal arg = ir_const_i32(m, component);
    return ir_dxop(m, DXOP_ThreadId, IR_VOID, &arg, 1);
}

static IrVal i32c(u32 v) {
    return ir_const_i32(g_m, v);
}

static bool dump_equals(IrModule* m, const char* expected, const char* what) {
    Text t;
    ir_dump(m, &t);
    bool same = t.data && !strcmp(t.data, expected);
    if (!same) {
        printf("FAIL %s: dump differs.\n--- expected\n%s--- actual\n%s---\n", what, expected,
               t.data ? t.data : "");
        g_failures++;
    }
    t.release();
    return same;
}

static bool verifies(IrModule* m) {
    char error[256];
    bool ok = ir_verify(m, error, sizeof error);
    if (!ok)
        printf("  verify: %s\n", error);
    return ok;
}

static u32 count_insts(IrModule* m) {
    u32 n = 0;
    for (u32 b = 0; b < ir_block_count(m); b++)
        n += ir_inst_count(m, b);
    return n;
}

static u32 count_opcode(IrModule* m, IrOpcode op) {
    u32 n = 0;
    for (u32 b = 0; b < ir_block_count(m); b++) {
        for (u32 i = 0; i < ir_inst_count(m, b); i++)
            n += ir_inst(m, b, i).opcode == op;
    }
    return n;
}

// --- op table --------------------------------------------------------------------------------------------

static void test_op_table() {
    const DxilOpInfo* op = dxil_op_info(DXOP_ThreadId);
    CHECK(op && !strcmp(op->op_class, "threadId") && op->opcode == 93);
    CHECK(op && dxil_op_default_overload(op) == IR_I32 && dxil_op_ir_attr(op) == IR_OP_READNONE);
    op = dxil_op_info(DXOP_BufferLoad);
    CHECK(op && dxil_op_result_type(op, IR_F32) == IR_RESRET_F32 && dxil_op_param_count(op) == 3);
    CHECK(op && dxil_op_ir_attr(op) == IR_OP_READONLY);
    op = dxil_op_info(DXOP_RawBufferStore);
    CHECK(op && dxil_op_param_type(op, 7, IR_I32) == IR_I8 && dxil_op_param_type(op, 3, IR_I32) == IR_I32);
    op = dxil_op_info(DXOP_CreateHandleFromHeap);
    CHECK(op && op->opcode == 218 && dxil_op_result_type(op, IR_VOID) == IR_HANDLE);
    op = dxil_op_info(DXOP_WaveActiveBallot);
    CHECK(op && dxil_op_ir_attr(op) == IR_OP_SIDE_EFFECTS && dxil_op_result_type(op, IR_VOID) == IR_FOURI32);
    op = dxil_op_info(DXOP_Barrier);
    CHECK(op && op->attr == DXIL_ATTR_NODUPLICATE);
    op = dxil_op_info(DXOP_UMul);
    CHECK(op && dxil_op_result_type(op, IR_I32) == IR_TWOI32);
    CHECK(dxil_op_info(DXOP_SetMeshOutputCounts) && dxil_op_info(DXOP_EmitIndices) &&
          dxil_op_info(DXOP_StoreVertexOutput) && dxil_op_info(DXOP_StorePrimitiveOutput) &&
          dxil_op_info(DXOP_CBufferLoadLegacy) && dxil_op_info(DXOP_IsHelperLane) &&
          dxil_op_info(DXOP_AnnotateHandle) && dxil_op_info(DXOP_QuadOp) && dxil_op_info(DXOP_Ubfe));
    CHECK(!dxil_op_info(226)); // reserved
    CHECK(!dxil_op_info(DXIL_OPCODE_LIMIT + 5));
    CHECK(!strcmp(dxil_overload_suffix(IR_F32), "f32") && !dxil_overload_suffix(IR_VOID)[0]);
}

// --- folding --------------------------------------------------------------------------------------------

static void test_folding() {
    IrModule* m = g_m;
    begin(m);
    IrVal x = thread_id(m, 0), y = thread_id(m, 1);
    u64 bits = 0;

    // Constants.
    CHECK(ir_binop(m, IR_ADD, i32c(5), i32c(7)) == i32c(12));
    CHECK(ir_binop(m, IR_SUB, i32c(5), i32c(7)) == i32c(0xFFFFFFFE));
    CHECK(ir_binop(m, IR_ASHR, i32c(0x80000000), i32c(4)) == i32c(0xF8000000));
    CHECK(ir_binop(m, IR_SDIV, i32c((u32)-9), i32c(2)) == i32c((u32)-4));
    CHECK(ir_binop(m, IR_UDIV, i32c(9), i32c(0)) != i32c(0)); // undefined: not folded
    CHECK(ir_binop(m, IR_SHL, i32c(1), i32c(32)) != i32c(0)); // poison: not folded
    CHECK(ir_icmp(m, IR_ICMP_SLT, i32c(0xFFFFFFFF), i32c(0)) == ir_const_bool(m, true));
    CHECK(ir_icmp(m, IR_ICMP_ULT, i32c(0xFFFFFFFF), i32c(0)) == ir_const_bool(m, false));
    IrVal one = ir_const_f32(m, 0x3F800000), two = ir_const_f32(m, 0x40000000);
    CHECK(ir_binop(m, IR_FADD, one, two) == ir_const_f32(m, 0x40400000));
    CHECK(ir_fcmp(m, IR_FCMP_OLT, one, two) == ir_const_bool(m, true));
    IrVal nan = ir_const_f32(m, 0x7FC00000);
    CHECK(ir_fcmp(m, IR_FCMP_OEQ, nan, nan) == ir_const_bool(m, false));
    CHECK(ir_fcmp(m, IR_FCMP_UNO, nan, one) == ir_const_bool(m, true));
    CHECK(ir_cast(m, IR_FPTOSI, IR_I32, ir_const_f32(m, 0xC0200000)) == i32c((u32)-2)); // -2.5
    CHECK(ir_cast(m, IR_SITOFP, IR_F32, i32c((u32)-3)) == ir_const_f32(m, 0xC0400000));
    CHECK(ir_cast(m, IR_SEXT, IR_I32, ir_const_i16(m, 0x8000)) == i32c(0xFFFF8000));
    CHECK(ir_cast(m, IR_TRUNC, IR_I16, i32c(0x12345678)) == ir_const_i16(m, 0x5678));
    CHECK(ir_cast(m, IR_BITCAST, IR_F32, i32c(0x3F800000)) == one);
    CHECK(ir_cast(m, IR_FPTOUI, IR_I32, ir_const_f32(m, 0xBF800000)) != i32c(0)); // -1.0: poison
    u32 fields[2] = {0x1234, 7};
    IrVal props = ir_const_struct(m, IR_RESPROPS, fields, 2);
    CHECK(ir_const_struct(m, IR_RESPROPS, fields, 2) == props);
    CHECK(ir_extract(m, props, 1) == i32c(7));
    CHECK(ir_extract(m, ir_undef(m, IR_RESRET_F32), 4) == ir_undef(m, IR_I32));
    CHECK(ir_const_value(m, i32c(0xABCD), &bits) && bits == 0xABCD);
    CHECK(!ir_const_value(m, x, &bits));

    // Identities.
    CHECK(ir_binop(m, IR_ADD, x, i32c(0)) == x);
    CHECK(ir_binop(m, IR_ADD, i32c(0), x) == x);
    CHECK(ir_binop(m, IR_MUL, x, i32c(1)) == x);
    CHECK(ir_binop(m, IR_MUL, x, i32c(0)) == i32c(0));
    CHECK(ir_binop(m, IR_AND, x, i32c(0xFFFFFFFF)) == x);
    CHECK(ir_binop(m, IR_AND, x, i32c(0)) == i32c(0));
    CHECK(ir_binop(m, IR_OR, x, i32c(0)) == x);
    CHECK(ir_binop(m, IR_OR, x, i32c(0xFFFFFFFF)) == i32c(0xFFFFFFFF));
    CHECK(ir_binop(m, IR_XOR, x, i32c(0)) == x);
    CHECK(ir_binop(m, IR_XOR, x, x) == i32c(0));
    CHECK(ir_binop(m, IR_SUB, x, x) == i32c(0));
    CHECK(ir_binop(m, IR_AND, x, x) == x);
    CHECK(ir_binop(m, IR_SHL, x, i32c(0)) == x);
    CHECK(ir_binop(m, IR_LSHR, x, i32c(0)) == x);
    CHECK(ir_binop(m, IR_UDIV, x, i32c(1)) == x);
    CHECK(ir_binop(m, IR_SHL, i32c(0), x) == i32c(0));
    CHECK(ir_binop(m, IR_LSHR, i32c(0), x) == i32c(0));
    CHECK(ir_binop(m, IR_ASHR, i32c(0), x) == i32c(0));
    IrVal aligned = ir_binop(m, IR_AND, x, i32c(~3u));
    for (u32 off : {4u, 32u, 0xfffffffcu}) {
        IrVal sum = ir_binop(m, IR_ADD, x, i32c(off));
        CHECK(ir_binop(m, IR_AND, sum, i32c(~3u)) == ir_binop(m, IR_ADD, aligned, i32c(off)));
        CHECK(ir_binop(m, IR_AND, sum, i32c(3)) == ir_binop(m, IR_AND, x, i32c(3)));
    }
    IrVal upper_lane = ir_binop(m, IR_ADD, x, i32c(32));
    CHECK(ir_binop(m, IR_AND, upper_lane, i32c(7)) == ir_binop(m, IR_AND, x, i32c(7)));
    CHECK(ir_binop(m, IR_AND, upper_lane, i32c(64)) != ir_binop(m, IR_AND, x, i32c(64)));
    IrVal low = ir_binop(m, IR_AND, x, i32c(0xffff));
    IrVal high = ir_binop(m, IR_SHL, y, i32c(16));
    auto unpack = [&](IrVal v) { return ir_dxop(m, DXOP_LegacyF16ToF32, IR_VOID, &v, 1); };
    CHECK(unpack(ir_binop(m, IR_OR, low, high)) == unpack(x));
    CHECK(unpack(ir_binop(m, IR_ADD, high, low)) == unpack(x));
    CHECK(unpack(ir_binop(m, IR_OR, low, ir_binop(m, IR_SHL, y, i32c(15)))) != unpack(x));
    // A materialized dynamic integer sum may be reused for a constant byte offset.
    // Test both operand orientations, modular wrap, and leave the floating-point tree alone.
    IrVal base_sum = ir_binop(m, IR_ADD, x, y);
    const u32 offsets[] = {4u, 32u, 0x80000000u, 0xfffffffcu};
    for (u32 off : offsets) {
        IrVal x_off = ir_binop(m, IR_ADD, x, i32c(off));
        IrVal shifted = ir_binop(m, IR_ADD, base_sum, i32c(off));
        CHECK(ir_binop(m, IR_ADD, x_off, y) == shifted);
        CHECK(ir_binop(m, IR_ADD, y, x_off) == shifted);
    }
    IrVal fx = ir_cast(m, IR_BITCAST, IR_F32, x), fy = ir_cast(m, IR_BITCAST, IR_F32, y);
    IrVal fxy = ir_binop(m, IR_FADD, fx, fy), fx1 = ir_binop(m, IR_FADD, fx, one);
    CHECK(ir_binop(m, IR_FADD, fx1, fy) != ir_binop(m, IR_FADD, fxy, one));
    // Bit counts of constants.
    CHECK(ir_dxop(m, DXOP_Countbits, IR_I32, &x, 1) != i32c(0));
    IrVal k0 = i32c(0), k6 = i32c(0x60), kall = i32c(0xFFFFFFFF);
    CHECK(ir_dxop(m, DXOP_Countbits, IR_I32, &k6, 1) == i32c(2));
    CHECK(ir_dxop(m, DXOP_Countbits, IR_I32, &kall, 1) == i32c(32));
    CHECK(ir_dxop(m, DXOP_FirstbitLo, IR_I32, &k6, 1) == i32c(5));
    CHECK(ir_dxop(m, DXOP_FirstbitLo, IR_I32, &k0, 1) == i32c(0xFFFFFFFF));
    CHECK(ir_dxop(m, DXOP_FirstbitHi, IR_I32, &k6, 1) == i32c(25)); // counted from the top
    CHECK(ir_dxop(m, DXOP_FirstbitHi, IR_I32, &k0, 1) == i32c(0xFFFFFFFF));
    // Roundings of float constants: ties to even (-0.5 to -0), down, up, toward zero; denormals and
    // NaNs are left to the GPU.
    struct Rounding {
        u32 op, in, out;
    };
    static const Rounding k_roundings[] = {
        {DXOP_Round_ne, 0xBF000000, 0x80000000}, {DXOP_Round_ne, 0x40200000, 0x40000000},
        {DXOP_Round_ne, 0x3FC00000, 0x40000000}, {DXOP_Round_ne, 0x3F000000, 0x00000000},
        {DXOP_Round_ne, 0xBEE66666, 0x80000000}, {DXOP_Round_ne, 0x4B000001, 0x4B000001},
        {DXOP_Round_ni, 0xBF000000, 0xBF800000}, {DXOP_Round_pi, 0xBF000000, 0x80000000},
        {DXOP_Round_pi, 0x3F000001, 0x3F800000}, {DXOP_Round_z, 0xC0300000, 0xC0000000},
    };
    for (u32 i = 0; i < ARRAY_COUNT(k_roundings); i++) {
        IrVal in = ir_const_f32(m, k_roundings[i].in);
        CHECK(ir_dxop(m, k_roundings[i].op, IR_F32, &in, 1) == ir_const_f32(m, k_roundings[i].out));
    }
    IrVal denormal = ir_const_f32(m, 0x80000001);
    u64 denormal_bits = 0;
    CHECK(!ir_const_value(m, ir_dxop(m, DXOP_Round_ni, IR_F32, &denormal, 1), &denormal_bits));
    IrVal xf = ir_cast(m, IR_BITCAST, IR_F32, x);
    CHECK(ir_binop(m, IR_FMUL, xf, one) == xf);
    CHECK(ir_binop(m, IR_FADD, xf, ir_const_f32(m, 0x80000000)) == xf);
    CHECK(ir_binop(m, IR_FADD, xf, ir_const_f32(m, 0)) != xf); // -0 + 0 is +0
    CHECK(ir_cast(m, IR_BITCAST, IR_I32, xf) == x);

    // Shift amount masks merge, constants reassociate.
    IrVal amount = ir_binop(m, IR_AND, y, i32c(31));
    CHECK(ir_binop(m, IR_AND, amount, i32c(31)) == amount);
    CHECK(ir_binop(m, IR_AND, ir_binop(m, IR_AND, y, i32c(15)), i32c(31)) ==
          ir_binop(m, IR_AND, y, i32c(15)));
    CHECK(ir_binop(m, IR_AND, ir_binop(m, IR_AND, y, i32c(0xFF)), i32c(0x0F)) ==
          ir_binop(m, IR_AND, y, i32c(0x0F)));
    CHECK(ir_binop(m, IR_ADD, ir_binop(m, IR_ADD, x, i32c(3)), i32c(4)) == ir_binop(m, IR_ADD, x, i32c(7)));
    CHECK(ir_binop(m, IR_SUB, x, i32c(1)) == ir_binop(m, IR_ADD, x, i32c(0xFFFFFFFF)));
    CHECK(ir_binop(m, IR_ADD, ir_binop(m, IR_SUB, x, i32c(4)), i32c(4)) == x);

    // Casts in pairs.
    IrVal wide = ir_cast(m, IR_ZEXT, IR_I64, x);
    CHECK(ir_cast(m, IR_TRUNC, IR_I32, wide) == x);
    IrVal narrow = ir_cast(m, IR_TRUNC, IR_I16, x);
    CHECK(ir_cast(m, IR_TRUNC, IR_I16, wide) == narrow);
    CHECK(ir_cast(m, IR_TRUNC, IR_I8, ir_cast(m, IR_TRUNC, IR_I16, x)) == ir_cast(m, IR_TRUNC, IR_I8, x));
    CHECK(ir_cast(m, IR_ZEXT, IR_I64, ir_cast(m, IR_ZEXT, IR_I32, narrow)) ==
          ir_cast(m, IR_ZEXT, IR_I64, narrow));
    CHECK(ir_cast(m, IR_BITCAST, IR_I32, ir_undef(m, IR_F32)) == ir_undef(m, IR_I32));

    // Selects and broadcast masks.
    IrVal c = ir_icmp(m, IR_ICMP_ULT, x, y), d = ir_icmp(m, IR_ICMP_EQ, x, i32c(3));
    CHECK(ir_select(m, c, x, x) == x);
    CHECK(ir_select(m, ir_const_bool(m, true), x, y) == x);
    CHECK(ir_select(m, ir_const_bool(m, false), x, y) == y);
    CHECK(ir_select(m, c, x, ir_undef(m, IR_I32)) == x);
    CHECK(ir_select(m, c, ir_const_bool(m, true), ir_const_bool(m, false)) == c);
    IrVal mask_c = ir_select(m, c, i32c(0xFFFFFFFF), i32c(0));
    IrVal mask_d = ir_select(m, d, i32c(0xFFFFFFFF), i32c(0));
    CHECK(ir_icmp(m, IR_ICMP_NE, mask_c, i32c(0)) == c);
    CHECK(ir_icmp(m, IR_ICMP_EQ, mask_c, i32c(0xFFFFFFFF)) == c);
    CHECK(ir_icmp(m, IR_ICMP_EQ, mask_c, i32c(0)) == ir_icmp(m, IR_ICMP_UGE, x, y)); // the inverted compare
    CHECK(ir_icmp(m, IR_ICMP_UGT, mask_c, i32c(0xFFFFFFFF)) == ir_const_bool(m, false));
    CHECK(ir_icmp(m, IR_ICMP_NE, ir_cast(m, IR_ZEXT, IR_I32, d), i32c(0)) == d);
    CHECK(ir_icmp(m, IR_ICMP_NE, ir_cast(m, IR_SEXT, IR_I32, d), i32c(0)) == d);
    IrVal both = ir_binop(m, IR_AND, mask_c, mask_d);
    CHECK(ir_icmp(m, IR_ICMP_NE, both, i32c(0)) == ir_binop(m, IR_AND, c, d));
    CHECK(ir_binop(m, IR_AND, mask_c, y) == ir_select(m, c, y, i32c(0)));
    CHECK(ir_binop(m, IR_XOR, mask_c, i32c(0xFFFFFFFF)) == ir_select(m, c, i32c(0), i32c(0xFFFFFFFF)));
    CHECK(ir_icmp(m, IR_ICMP_NE, ir_binop(m, IR_XOR, mask_c, i32c(0xFFFFFFFF)), i32c(0)) ==
          ir_icmp(m, IR_ICMP_UGE, x, y));
    IrVal inner = ir_select(m, c, y, i32c(9));
    CHECK(ir_select(m, ir_binop(m, IR_OR, c, d), inner, i32c(9)) == inner);
    CHECK(ir_select(m, ir_binop(m, IR_OR, c, d), inner, i32c(8)) != inner);
    IrVal invalid = ir_cast(m, IR_FPTOUI, IR_I32, ir_const_f32(m, 0xBF800000));
    IrVal poison = ir_icmp(m, IR_ICMP_NE, invalid, i32c(0));
    IrVal masked = ir_select(m, ir_binop(m, IR_AND, c, poison), y, i32c(9));
    CHECK(ir_select(m, c, masked, i32c(9)) != masked);
    CHECK(ir_select(m, d, inner, i32c(9)) != inner);
    CHECK(ir_select(m, c, x, inner) == ir_select(m, c, x, i32c(9)));
    CHECK(ir_select(m, c, inner, x) == ir_select(m, c, y, x));
    IrVal not_c = ir_binop(m, IR_XOR, c, ir_const_bool(m, true));
    CHECK(ir_select(m, not_c, x, y) == ir_select(m, c, y, x));
    CHECK(ir_icmp(m, IR_ICMP_EQ, c, ir_const_bool(m, true)) == c);
    // An arm that is the condition is known there, and a select of booleans with a known arm is logic.
    CHECK(ir_select(m, c, c, d) == ir_binop(m, IR_OR, c, d));
    CHECK(ir_select(m, c, d, c) == ir_binop(m, IR_AND, c, d));
    CHECK(ir_select(m, c, ir_const_bool(m, true), c) == c);
    CHECK(ir_select(m, c, c, ir_const_bool(m, true)) == ir_const_bool(m, true));

    // Numbering within the block: equal pure values, commuted operands, readonly ops between side effects.
    CHECK(ir_binop(m, IR_ADD, x, y) == ir_binop(m, IR_ADD, y, x));
    CHECK(thread_id(m, 0) == x);
    IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 64);
    IrVal l1 = ir_load(m, lds, x);
    CHECK(ir_load(m, lds, x) == l1);
    ir_store(m, lds, y, x);
    IrVal l2 = ir_load(m, lds, x);
    CHECK(l2 != l1);
    CHECK(ir_load(m, lds, x) == l2);
    IrVal lane1 = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
    CHECK(ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0) == lane1);
    IrVal ballot_arg = c;
    CHECK(ir_dxop(m, DXOP_WaveActiveBallot, IR_VOID, &ballot_arg, 1) !=
          ir_dxop(m, DXOP_WaveActiveBallot, IR_VOID, &ballot_arg, 1)); // convergent: never merged

    // dx.op argument conversion: i32 constants for i8 parameters.
    IrVal heap_args[3] = {x, ir_const_bool(m, false), ir_const_bool(m, false)};
    IrVal handle = ir_dxop(m, DXOP_CreateHandleFromHeap, IR_VOID, heap_args, 3);
    IrVal annotate_args[2] = {handle, props};
    handle = ir_dxop(m, DXOP_AnnotateHandle, IR_VOID, annotate_args, 2);
    IrVal undef = ir_undef(m, IR_I32);
    IrVal store[9] = {handle, y, undef, x, x, x, x, i32c(15), i32c(4)}; // mask 15 is an i8 parameter
    ir_dxop(m, DXOP_RawBufferStore, IR_I32, store, 9);
    ir_ret(m);
    IrBlock b = ir_current_block(m);
    IrInstView last = ir_inst(m, b, ir_inst_count(m, b) - 2);
    CHECK(last.opcode == IR_OP_DXOP && last.aux == DXOP_RawBufferStore && last.arg_count == 10);
    CHECK(last.arg_count == 10 && ir_type(m, last.args[8]) == IR_I8 && ir_type(m, last.args[9]) == IR_I32);
    CHECK(verifies(m));
}

// --- SSA construction
// ---------------------------------------------------------------------------------------

static void test_ssa_diamond() {
    IrModule* m = g_m;
    begin(m);
    IrVar v = ir_var(m, IR_I32), w = ir_var(m, IR_I32);
    IrVal x = thread_id(m, 0);
    ir_var_write(m, v, i32c(1));
    ir_var_write(m, w, x);
    IrBlock then_b = ir_block(m), else_b = ir_block(m), join = ir_block(m);
    ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, x, i32c(0)), then_b, else_b);
    ir_seal(m, then_b);
    ir_seal(m, else_b);
    ir_set_block(m, then_b);
    ir_var_write(m, v, i32c(2));
    ir_br(m, join);
    ir_set_block(m, else_b);
    ir_br(m, join);
    ir_seal(m, join);
    ir_set_block(m, join);
    IrVal r = ir_var_read(m, v);
    CHECK(ir_var_read(m, w) == x); // same on both paths: no phi
    IrArray out = ir_array(m, IR_ARRAY_LOCAL, 4);
    ir_store(m, out, i32c(0), r);
    ir_ret(m);
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    dump_equals(m,
                "@local0 = local [4 x i32]\n"
                "block0:\n"
                "  %5 = call i32 @dx.op.threadId.i32(i32 93, i32 0)\n"
                "  %6 = icmp eq i32 %5, 0\n"
                "  br i1 %6, block1, block2\n"
                "block1:  ; preds = block0\n"
                "  br block3\n"
                "block2:  ; preds = block0\n"
                "  br block3\n"
                "block3:  ; preds = block1, block2\n"
                "  %7 = phi i32 [ 2, block1 ], [ 1, block2 ]\n"
                "  store i32 %7, @local0[0]\n"
                "  ret void\n",
                "diamond");
}

static void test_ssa_loop() {
    IrModule* m = g_m;
    begin(m);
    IrVar i = ir_var(m, IR_I32), sum = ir_var(m, IR_I32), k = ir_var(m, IR_I32), dead = ir_var(m, IR_I32);
    IrVal x = thread_id(m, 0);
    ir_var_write(m, i, i32c(0));
    ir_var_write(m, sum, i32c(0));
    ir_var_write(m, k, x);
    ir_var_write(m, dead, i32c(5));
    IrBlock header = ir_block(m), body = ir_block(m), exit = ir_block(m);
    ir_br(m, header);
    ir_set_block(m, header); // not sealed: the back edge comes later
    IrVal iv = ir_var_read(m, i);
    ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, iv, i32c(10)), body, exit);
    ir_seal(m, body);
    ir_set_block(m, body);
    // k is read in the loop but never written there: its incomplete phi becomes trivial. (Temporaries keep
    // the creation order, and so the value ids, independent of argument evaluation order.)
    IrVal old_sum = ir_var_read(m, sum);
    IrVal iv2 = ir_var_read(m, i);
    IrVal kv = ir_var_read(m, k);
    IrVal prod = ir_binop(m, IR_MUL, iv2, kv);
    ir_var_write(m, sum, ir_binop(m, IR_ADD, old_sum, prod));
    ir_var_write(m, i, ir_binop(m, IR_ADD, ir_var_read(m, i), i32c(1)));
    ir_var_write(m, dead, ir_binop(m, IR_ADD, ir_var_read(m, dead), i32c(1))); // a dead loop-carried value
    ir_br(m, header);
    ir_seal(m, header);
    ir_seal(m, exit);
    ir_set_block(m, exit);
    IrArray out = ir_array(m, IR_ARRAY_LOCAL, 4);
    ir_store(m, out, i32c(0), ir_var_read(m, sum));
    ir_store(m, out, i32c(1), ir_var_read(m, k));
    ir_ret(m);
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    CHECK(count_opcode(m, IR_OP_PHI) == 2);
    dump_equals(m,
                "@local0 = local [4 x i32]\n"
                "block0:\n"
                "  %5 = call i32 @dx.op.threadId.i32(i32 93, i32 0)\n"
                "  br block1\n"
                "block1:  ; preds = block0, block2\n"
                "  %6 = phi i32 [ 0, block0 ], [ %11, block2 ]\n"
                "  %7 = phi i32 [ 0, block0 ], [ %10, block2 ]\n"
                "  %8 = icmp ult i32 %6, 10\n"
                "  br i1 %8, block2, block3\n"
                "block2:  ; preds = block1\n"
                "  %9 = mul i32 %5, %6\n"
                "  %10 = add i32 %7, %9\n"
                "  %11 = add i32 %6, 1\n"
                "  br block1\n"
                "block3:  ; preds = block1\n"
                "  store i32 %7, @local0[0]\n"
                "  store i32 %5, @local0[1]\n"
                "  ret void\n",
                "loop");
}

// A variable only passed around a loop nest (no writes inside) needs no phi at all, even when the
// trivial phis are only found after the inner ones are removed.
static void test_trivial_phi_chain() {
    IrModule* m = g_m;
    begin(m);
    IrVar v = ir_var(m, IR_I32), n = ir_var(m, IR_I32);
    ir_var_write(m, v, thread_id(m, 1));
    ir_var_write(m, n, i32c(0));
    IrBlock outer = ir_block(m), inner = ir_block(m), inner_body = ir_block(m), outer_latch = ir_block(m),
            exit = ir_block(m);
    ir_br(m, outer);
    ir_set_block(m, outer);
    IrVal c1 = ir_icmp(m, IR_ICMP_ULT, ir_var_read(m, n), i32c(4));
    ir_br(m, inner);
    ir_set_block(m, inner);
    ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, ir_var_read(m, v), i32c(100)), inner_body, outer_latch);
    ir_seal(m, inner_body);
    ir_set_block(m, inner_body);
    ir_var_write(m, v, ir_var_read(m, v)); // a copy: no new value
    ir_br(m, inner);
    ir_seal(m, inner);
    ir_seal(m, outer_latch);
    ir_set_block(m, outer_latch);
    ir_var_write(m, n, ir_binop(m, IR_ADD, ir_var_read(m, n), i32c(1)));
    ir_cbr(m, c1, outer, exit);
    ir_seal(m, outer);
    ir_seal(m, exit);
    ir_set_block(m, exit);
    IrArray out = ir_array(m, IR_ARRAY_LOCAL, 1);
    ir_store(m, out, i32c(0), ir_var_read(m, v));
    ir_ret(m);
    ir_optimize(m);
    CHECK(verifies(m));
    CHECK(count_opcode(m, IR_OP_PHI) == 1); // only n's
}

// --- value numbering and dead code ------------------------------------------------------------------------

static void test_numbering_and_dce() {
    IrModule* m = g_m;
    begin(m);
    IrVal x = thread_id(m, 0);
    IrVal a = ir_binop(m, IR_MUL, x, i32c(5));
    IrArray out = ir_array(m, IR_ARRAY_GROUPSHARED, 8);
    IrBlock then_b = ir_block(m), else_b = ir_block(m), join = ir_block(m);
    ir_cbr(m, ir_icmp(m, IR_ICMP_UGT, x, i32c(3)), then_b, else_b);
    ir_seal(m, then_b);
    ir_seal(m, else_b);
    ir_set_block(m, then_b);
    IrVal b = ir_binop(m, IR_MUL, x, i32c(5));  // dominated by a: merged by ir_optimize
    IrVal s1 = ir_binop(m, IR_ADD, x, i32c(9)); // common to both immediate arms: share before the fork
    ir_store(m, out, i32c(1), ir_binop(m, IR_XOR, b, s1));
    ir_binop(m, IR_SHL, x, i32c(3)); // unused: removed
    ir_load(m, out, i32c(2));        // unused readonly: removed
    IrVal ballot_arg = ir_icmp(m, IR_ICMP_EQ, x, i32c(1));
    ir_dxop(m, DXOP_WaveActiveBallot, IR_VOID, &ballot_arg, 1); // unused, unlike the barrier below
    ir_br(m, join);
    ir_set_block(m, else_b);
    IrVal s2 = ir_binop(m, IR_ADD, x, i32c(9));
    ir_store(m, out, i32c(2), s2);
    ir_br(m, join);
    ir_seal(m, join);
    ir_set_block(m, join);
    IrVal j = ir_binop(m, IR_MUL, x, i32c(5)); // merged with a
    ir_store(m, out, i32c(3), j);
    IrVal barrier_arg = i32c(9);
    ir_dxop(m, DXOP_Barrier, IR_VOID, &barrier_arg, 1);
    ir_ret(m);
    CHECK(a != b && a != j); // the builder numbers per block only
    ir_optimize(m);
    CHECK(verifies(m));
    dump_equals(m,
                "@lds0 = groupshared [8 x i32]\n"
                "block0:\n"
                "  %9 = call i32 @dx.op.threadId.i32(i32 93, i32 0)\n"
                "  %10 = mul i32 %9, 5\n"
                "  %11 = icmp ugt i32 %9, 3\n"
                "  %12 = add i32 %9, 9\n"
                "  br i1 %11, block1, block2\n"
                "block1:  ; preds = block0\n"
                "  %13 = xor i32 %10, %12\n"
                "  store i32 %13, @lds0[1]\n"
                "  br block3\n"
                "block2:  ; preds = block0\n"
                "  store i32 %12, @lds0[2]\n"
                "  br block3\n"
                "block3:  ; preds = block1, block2\n"
                "  store i32 %10, @lds0[3]\n"
                "  call void @dx.op.barrier(i32 80, i32 9)\n"
                "  ret void\n",
                "numbering");
}

// Unreachable code (a branch on a constant, a block nobody enters) disappears with its phi entries.
static void test_unreachable() {
    IrModule* m = g_m;
    begin(m);
    IrVar v = ir_var(m, IR_I32);
    IrVal x = thread_id(m, 0);
    ir_var_write(m, v, x);
    IrBlock a = ir_block(m), dead = ir_block(m), join = ir_block(m), orphan = ir_block(m);
    ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, i32c(1), i32c(1)), a, dead); // folds to br a
    ir_seal(m, a);
    ir_seal(m, dead);
    ir_set_block(m, a);
    ir_br(m, join);
    ir_set_block(m, dead); // no predecessors: the variable is undef here
    ir_var_write(m, v, ir_binop(m, IR_ADD, ir_var_read(m, v), i32c(1)));
    ir_br(m, join);
    ir_seal(m, join);
    ir_seal(m, orphan); // created, never filled or entered
    ir_set_block(m, join);
    IrArray out = ir_array(m, IR_ARRAY_LOCAL, 1);
    ir_store(m, out, i32c(0), ir_var_read(m, v));
    ir_ret(m);
    ir_optimize(m);
    CHECK(verifies(m));
    // dead and orphan are dropped; entry, a and join form a chain of unconditional branches: one block.
    CHECK(ir_block_count(m) == 1);
    CHECK(count_opcode(m, IR_OP_PHI) == 0);

    // A loop nothing enters (its header's only predecessor is its latch): reads inside climb a cycle of
    // single-predecessor blocks and must stop with undef.
    begin(m);
    v = ir_var(m, IR_I32);
    ir_var_write(m, v, thread_id(m, 0));
    IrBlock header = ir_block(m), latch = ir_block(m), after = ir_block(m), live = ir_block(m);
    ir_br(m, live);
    ir_set_block(m, header);
    ir_br(m, latch);
    ir_seal(m, latch);
    ir_set_block(m, latch);
    ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, thread_id(m, 1), i32c(0)), header, after);
    ir_seal(m, header);
    ir_seal(m, after);
    ir_set_block(m, after);
    IrArray dead_out = ir_array(m, IR_ARRAY_LOCAL, 1);
    ir_store(m, dead_out, i32c(0), ir_var_read(m, v));
    ir_ret(m);
    ir_seal(m, live);
    ir_set_block(m, live);
    ir_store(m, dead_out, i32c(0), ir_var_read(m, v));
    ir_ret(m);
    CHECK(verifies(m));
    ir_optimize(m);
    // The loop is dropped and live merges into the entry.
    CHECK(verifies(m) && ir_block_count(m) == 1);
}

// --- edge cases --------------------------------------------------------------------------------------------

// The longest dx.op signatures (SampleGrad takes 16 arguments after the opcode, SampleCmpGrad 17).
static void test_long_dxops() {
    IrModule* m = g_m;
    begin(m);
    IrVal heap_args[3] = {i32c(0), ir_const_bool(m, false), ir_const_bool(m, false)};
    IrVal tex = ir_dxop(m, DXOP_CreateHandleFromHeap, IR_VOID, heap_args, 3);
    heap_args[1] = ir_const_bool(m, true);
    IrVal smp = ir_dxop(m, DXOP_CreateHandleFromHeap, IR_VOID, heap_args, 3);
    IrVal f = ir_cast(m, IR_BITCAST, IR_F32, thread_id(m, 0));
    IrVal args[17] = {tex, smp};
    for (u32 i = 2; i < 17; i++)
        args[i] = f;
    for (u32 i = 6; i < 9; i++)
        args[i] = i32c(0); // offsets
    IrVal query[2] = {tex, i32c(0)};
    IrVal dims = ir_dxop(m, DXOP_GetDimensions, IR_VOID, query, 2);
    IrVal grad = ir_dxop(m, DXOP_SampleGrad, IR_F32, args, 16);
    IrVal cmp = ir_dxop(m, DXOP_SampleCmpGrad, IR_F32, args, 17);
    IrVal predicate = ir_icmp(m, IR_ICMP_EQ, thread_id(m, 0), i32c(3));
    IrVal vote = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &predicate, 1);
    CHECK(ir_dxop(m, DXOP_SampleGrad, IR_F32, args, 16) == grad);
    IrArray out = ir_array(m, IR_ARRAY_LOCAL, 4);
    ir_store(m, out, i32c(0), ir_cast(m, IR_BITCAST, IR_I32, ir_extract(m, grad, 0)));
    ir_store(m, out, i32c(1), ir_cast(m, IR_BITCAST, IR_I32, ir_extract(m, cmp, 0)));
    IrVal after_store = ir_dxop(m, DXOP_SampleGrad, IR_F32, args, 16);
    CHECK(after_store != grad);
    IrVal sync = i32c(9);
    ir_dxop(m, DXOP_Barrier, IR_VOID, &sync, 1);
    IrVal after_fence = ir_dxop(m, DXOP_SampleGrad, IR_F32, args, 16);
    CHECK(after_fence != after_store);
    CHECK(ir_dxop(m, DXOP_GetDimensions, IR_VOID, query, 2) == dims);
    query[1] = i32c(1);
    CHECK(ir_dxop(m, DXOP_GetDimensions, IR_VOID, query, 2) != dims);
    IrVal x = ir_extract(m, after_store, 1), y = ir_extract(m, after_fence, 1);
    ir_store(m, out, i32c(2), ir_cast(m, IR_BITCAST, IR_I32, ir_select(m, vote, x, y)));
    ir_ret(m);
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    u32 samples = 0;
    for (u32 j = 0; j < ir_inst_count(m, 0); ++j) {
        IrInstView in = ir_inst(m, 0, j);
        samples += in.opcode == IR_OP_DXOP && in.aux == DXOP_SampleGrad;
    }
    CHECK(samples == 3 && count_opcode(m, IR_OP_DXOP) == 9);
}

static void check_back_edge_values(IrModule* m);

// A loop entered from several places that also continues from two places: the header's phis take one
// operand per edge, in the order the edges were made.
static void test_ssa_multiple_back_edges() {
    IrModule* m = g_m;
    begin(m);
    IrVar i = ir_var(m, IR_I32), s = ir_var(m, IR_I32);
    IrVal x = thread_id(m, 0);
    ir_var_write(m, i, i32c(0));
    ir_var_write(m, s, x);
    IrBlock pre = ir_block(m), header = ir_block(m), body = ir_block(m), even = ir_block(m),
            odd = ir_block(m), exit = ir_block(m);
    ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, x, i32c(7)), pre, header); // header entered twice from outside
    ir_seal(m, pre);
    ir_set_block(m, pre);
    ir_var_write(m, i, i32c(3));
    ir_br(m, header);
    ir_set_block(m, header);
    IrVal iv = ir_var_read(m, i);
    ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, iv, i32c(10)), body, exit);
    ir_seal(m, body);
    ir_set_block(m, body);
    ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, ir_binop(m, IR_AND, ir_var_read(m, i), i32c(1)), i32c(0)), even, odd);
    ir_seal(m, even);
    ir_seal(m, odd);
    ir_set_block(m, even);
    ir_var_write(m, s, ir_binop(m, IR_ADD, ir_var_read(m, s), ir_var_read(m, i)));
    ir_var_write(m, i, ir_binop(m, IR_ADD, ir_var_read(m, i), i32c(1)));
    ir_br(m, header);
    ir_set_block(m, odd);
    ir_var_write(m, i, ir_binop(m, IR_ADD, ir_var_read(m, i), i32c(1)));
    ir_br(m, header); // s unchanged on this back edge
    ir_seal(m, header);
    ir_seal(m, exit);
    ir_set_block(m, exit);
    IrArray out = ir_array(m, IR_ARRAY_LOCAL, 2);
    ir_store(m, out, i32c(0), ir_var_read(m, s));
    ir_store(m, out, i32c(1), ir_var_read(m, i));
    ir_ret(m);
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    dump_equals(m,
                "@local0 = local [2 x i32]\n"
                "block0:\n"
                "  %7 = call i32 @dx.op.threadId.i32(i32 93, i32 0)\n"
                "  %8 = icmp eq i32 %7, 7\n"
                "  br i1 %8, block1, block2\n"
                "block1:  ; preds = block0\n"
                "  br block2\n"
                "block2:  ; preds = block0, block1, block4, block5\n"
                "  %9 = phi i32 [ 0, block0 ], [ 3, block1 ], [ %14, block4 ], [ %14, block5 ]\n"
                "  %10 = phi i32 [ %7, block0 ], [ %7, block1 ], [ %15, block4 ], [ %10, block5 ]\n"
                "  %11 = icmp ult i32 %9, 10\n"
                "  br i1 %11, block3, block6\n"
                "block3:  ; preds = block2\n"
                "  %12 = and i32 %9, 1\n"
                "  %13 = icmp eq i32 %12, 0\n"
                "  %14 = add i32 %9, 1\n"
                "  br i1 %13, block4, block5\n"
                "block4:  ; preds = block3\n"
                "  %15 = add i32 %9, %10\n"
                "  br block2\n"
                "block5:  ; preds = block3\n"
                "  br block2\n"
                "block6:  ; preds = block2\n"
                "  store i32 %10, @local0[0]\n"
                "  store i32 %9, @local0[1]\n"
                "  ret void\n",
                "multiple back edges");
    check_back_edge_values(m);
}

// Reads that walk back through thousands of blocks (a value defined at the top of a long program, read at
// the bottom for the first time) must not exhaust a shader worker's 1 MiB stack.
static DWORD WINAPI deep_program_main(void* param) {
    IrModule* m = (IrModule*)param;
    begin(m);
    IrVar v = ir_var(m, IR_I32), w = ir_var(m, IR_I32);
    IrVal x = thread_id(m, 0);
    ir_var_write(m, v, x);
    ir_var_write(m, w, x);
    for (u32 n = 0; n < 6000; n++) {
        // A diamond that writes w on one side, then a chain block.
        IrBlock t = ir_block(m), e = ir_block(m), j = ir_block(m), c = ir_block(m);
        ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, x, i32c(n)), t, e);
        ir_seal(m, t);
        ir_seal(m, e);
        ir_set_block(m, t);
        ir_br(m, j);
        ir_set_block(m, e);
        if (n % 1000 == 999)
            ir_var_write(m, w, i32c(n));
        ir_br(m, j);
        ir_seal(m, j);
        ir_set_block(m, j);
        ir_br(m, c);
        ir_seal(m, c);
        ir_set_block(m, c);
    }
    IrArray out = ir_array(m, IR_ARRAY_LOCAL, 2);
    ir_store(m, out, i32c(0), ir_var_read(m, v));
    ir_store(m, out, i32c(1), ir_var_read(m, w));
    ir_ret(m);
    ir_optimize(m);
    return verifies(m) && count_opcode(m, IR_OP_PHI) == 6 ? 0 : 1;
}

static void test_deep_reads() {
    HANDLE thread = CreateThread(nullptr, 1 << 20, deep_program_main, g_m, 0, nullptr);
    CHECK(thread != nullptr);
    if (!thread)
        return;
    WaitForSingleObject(thread, INFINITE);
    DWORD code = 1;
    GetExitCodeThread(thread, &code);
    CloseHandle(thread);
    CHECK(code == 0);
}

// --- verifier
// -----------------------------------------------------------------------------------------------

static void test_verify_catches() {
    IrModule* m = g_m;
    char error[256];
    log_set_level(LOG_LEVEL_FATAL); // the builder errors below are intended

    begin(m);
    ir_seal(m, ir_block(m)); // never terminated
    ir_ret(m);
    CHECK(!ir_verify(m, error, sizeof error) && strstr(error, "terminator"));

    begin(m);
    IrBlock b1 = ir_block(m);
    ir_br(m, b1);
    ir_set_block(m, b1);
    ir_ret(m);
    CHECK(!ir_verify(m, error, sizeof error) && strstr(error, "sealed"));

    begin(m);
    ir_binop(m, IR_ADD, i32c(1), ir_const_f32(m, 0)); // mixed types
    ir_ret(m);
    CHECK(!ir_verify(m, error, sizeof error) && strstr(error, "builder"));

    begin(m);
    ir_ret(m);
    ir_ret(m); // after the terminator
    CHECK(!ir_verify(m, error, sizeof error));

    begin(m);
    ir_dxop(m, DXOP_ThreadId, IR_VOID, nullptr, 0); // missing argument
    ir_ret(m);
    CHECK(!ir_verify(m, error, sizeof error));

    // A value used where its definition does not dominate.
    begin(m);
    IrVal x = thread_id(m, 0);
    IrBlock t = ir_block(m), e = ir_block(m), j = ir_block(m);
    ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, x, i32c(0)), t, e);
    ir_seal(m, t);
    ir_seal(m, e);
    ir_set_block(m, t);
    IrVal only_here = ir_binop(m, IR_MUL, x, x);
    ir_br(m, j);
    ir_set_block(m, e);
    IrArray out = ir_array(m, IR_ARRAY_LOCAL, 1);
    ir_store(m, out, i32c(0), only_here);
    ir_br(m, j);
    ir_seal(m, j);
    ir_set_block(m, j);
    ir_ret(m);
    CHECK(!ir_verify(m, error, sizeof error) && strstr(error, "dominate"));

    // The entry block cannot be a branch target (LLVM), even before it is sealed.
    ir_reset(m);
    IrBlock entry = ir_block(m), loop = ir_block(m);
    ir_set_block(m, entry);
    ir_br(m, loop);
    ir_seal(m, loop);
    ir_set_block(m, loop);
    ir_br(m, entry);
    ir_seal(m, entry);
    CHECK(!ir_verify(m, error, sizeof error) && strstr(error, "entry"));

    // Repeated switch cases.
    begin(m);
    IrBlock targets[2] = {ir_block(m), ir_block(m)};
    u32 cases[2] = {4, 4};
    ir_switch(m, thread_id(m, 0), targets[0], cases, targets, 2);
    for (u32 i = 0; i < 2; i++) {
        ir_seal(m, targets[i]);
        ir_set_block(m, targets[i]);
        ir_ret(m);
    }
    CHECK(!ir_verify(m, error, sizeof error) && strstr(error, "twice"));

    log_set_level(LOG_LEVEL_WARN);
}

// --- dump
// ---------------------------------------------------------------------------------------------------

static void test_dump() {
    IrModule* m = g_m;
    begin(m);
    IrVal x = thread_id(m, 0);
    IrVal f = ir_cast(m, IR_BITCAST, IR_F32, x);
    IrVal g = ir_binop(m, IR_FMUL, f, ir_const_f32(m, 0x3FC00000)); // 1.5
    IrVal h = ir_binop(m, IR_FADD, g, ir_const_f32(m, 0x00000001)); // a denormal: printed as bits
    IrVal r = ir_cast(m, IR_BITCAST, IR_I32, h);
    IrVal cbuf_args[2] = {ir_undef(m, IR_HANDLE), i32c(3)};
    IrVal row = ir_dxop(m, DXOP_CBufferLoadLegacy, IR_I32, cbuf_args, 2);
    IrVal comp = ir_extract(m, row, 2);
    IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 16);
    IrVal old = ir_atomic(m, IR_ATOMIC_ADD, lds, comp, r);
    ir_cmpxchg(m, lds, i32c(1), old, i32c(0xFFFFFFFF));
    IrBlock a = ir_block(m), b = ir_block(m);
    u32 cases[1] = {7};
    ir_switch(m, comp, a, cases, &b, 1);
    ir_seal(m, a);
    ir_seal(m, b);
    ir_set_block(m, a);
    ir_ret(m);
    ir_set_block(m, b);
    ir_store(m, lds, i32c(0x12345678),
             ir_cast(m, IR_ZEXT, IR_I32, ir_icmp(m, IR_ICMP_SLT, comp, i32c((u32)-5))));
    ir_ret(m);
    ir_optimize(m);
    CHECK(verifies(m));
    dump_equals(m,
                "@lds0 = groupshared [16 x i32]\n"
                "block0:\n"
                "  %12 = call i32 @dx.op.threadId.i32(i32 93, i32 0)\n"
                "  %13 = bitcast i32 %12 to float\n"
                "  %14 = fmul float %13, 1.5\n"
                "  %15 = fadd float %14, 1.40129846e-45\n"
                "  %16 = bitcast float %15 to i32\n"
                "  %17 = call %dx.types.CBufRet.i32 @dx.op.cbufferLoadLegacy.i32(i32 59, %dx.types.Handle "
                "undef, i32 3)\n"
                "  %18 = extractvalue %dx.types.CBufRet.i32 %17, 2\n"
                "  %19 = atomicrmw add @lds0[%18], i32 %16\n"
                "  %20 = cmpxchg @lds0[1], i32 %19, i32 -1\n"
                "  switch i32 %18, block1 [ 7: block2 ]\n"
                "block1:  ; preds = block0\n"
                "  ret void\n"
                "block2:  ; preds = block0\n"
                "  %21 = icmp slt i32 %18, -5\n"
                "  %22 = zext i1 %21 to i32\n"
                "  store i32 %22, @lds0[0x12345678]\n"
                "  ret void\n",
                "dump");
    // Dense values: constants and undefs first, then instruction results in block order.
    IrVal first_inst = 1;
    while (first_inst < ir_value_count(m) && ir_value_kind(m, first_inst) != IR_VALUE_INST)
        first_inst++;
    for (IrVal v = first_inst; v < ir_value_count(m); v++)
        CHECK(ir_value_kind(m, v) == IR_VALUE_INST);
    IrVal expect = first_inst;
    for (u32 b = 0; b < ir_block_count(m); b++) {
        for (u32 i = 0; i < ir_inst_count(m, b); i++) {
            IrInstView in = ir_inst(m, b, i);
            if (in.value)
                CHECK(in.value == expect++);
        }
    }
    CHECK(expect == ir_value_count(m));
}

// --- randomized differential test
// ----------------------------------------------------------------------------
//
// Random source programs over eight i32 variables (assignments, if/else, counted loops with conditional
// break and continue, switches, loads and stores of a small array) are run by a reference evaluator, then
// built into IR, optimized, and run by an IR interpreter. Every store must match.

struct Rng {
    u64 s;
    u32 next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (u32)(s >> 16);
    }
    u32 below(u32 n) { return next() % n; }
};

enum ExprKind : u8 { E_CONST, E_VAR, E_INPUT, E_BIN, E_SELECT, E_MASK, E_FLOAT, E_CAST16, E_MULHI, E_LOAD };
// S_BREAK and S_CONTINUE (only inside loops) leave the loop or go to its next iteration when their
// compare holds; continue jumps straight back to the header, so loops get several back edges.
enum StmtKind : u8 { S_ASSIGN, S_IF, S_LOOP, S_SWITCH, S_STORE, S_BREAK, S_CONTINUE };

struct Expr {
    ExprKind kind;
    u8 op; // IrBinOp / IrPred / float op / signedness
    u32 value;
    u32 a, b, c, d;
};

struct Stmt {
    StmtKind kind;
    u32 var;
    u32 expr;
    u32 expr2;
    u32 child[3]; // if: then, else; loop: body; switch: case 0, case 1, default (lists, ~0 when empty)
    u32 next;     // ~0 ends the list
    u32 trips;
};

#define NO_STMT   0xFFFFFFFFu
#define VAR_COUNT 8
#define MEM_SIZE  8
#define MAX_DEPTH 6

struct Program {
    Expr exprs[4096];
    u32 expr_count;
    Stmt stmts[2048];
    u32 stmt_count;
    u32 root;
};

static Program g_program;
static u32 g_straight_percent; // share of statements forced to be assignments (speed test)
static u32 g_gen_loops;        // loops around the statement being generated

static u32 gen_expr(Program& p, Rng& r, u32 depth) {
    if (p.expr_count + 1 >= ARRAY_COUNT(p.exprs))
        return r.below(p.expr_count); // full: share an existing expression
    if (p.expr_count + 64 >= ARRAY_COUNT(p.exprs))
        depth = 0;
    u32 index = p.expr_count++;
    Expr e = {};
    u32 pick = depth == 0 ? r.below(3) : r.below(10);
    static const u32 interesting[] = {0,          1,          2,          3,          31,  32,
                                      0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0x3F800000, 0xFF};
    switch (pick) {
    case 0:
        e.kind = E_CONST;
        e.value = r.below(2) ? interesting[r.below(ARRAY_COUNT(interesting))] : r.next();
        break;
    case 1:
        e.kind = E_VAR;
        e.value = r.below(VAR_COUNT);
        break;
    case 2:
        e.kind = E_INPUT;
        e.value = r.below(3);
        break;
    case 3:
    case 4: {
        static const IrBinOp ops[] = {IR_ADD, IR_SUB,  IR_MUL,  IR_AND,  IR_OR,  IR_XOR,
                                      IR_SHL, IR_LSHR, IR_ASHR, IR_UDIV, IR_UREM};
        e.kind = E_BIN;
        e.op = ops[r.below(ARRAY_COUNT(ops))];
        e.a = gen_expr(p, r, depth - 1);
        e.b = gen_expr(p, r, depth - 1);
        break;
    }
    case 5: {
        e.kind = E_SELECT;
        e.op = (u8)(IR_ICMP_EQ + r.below(10));
        e.a = gen_expr(p, r, depth - 1);
        e.b = gen_expr(p, r, depth - 1);
        e.c = gen_expr(p, r, depth - 1);
        e.d = gen_expr(p, r, depth - 1);
        break;
    }
    case 6:
        // A broadcast mask of a != 0 applied to b with and/or/xor (the EXEC idioms).
        e.kind = E_MASK;
        e.op = (u8)r.below(4);
        e.a = gen_expr(p, r, depth - 1);
        e.b = gen_expr(p, r, depth - 1);
        e.value = r.below(2);
        break;
    case 7:
        e.kind = E_FLOAT;
        e.op = (u8)r.below(3);
        e.a = gen_expr(p, r, depth - 1);
        e.b = r.below(3) ? gen_expr(p, r, depth - 1) : 0xFFFFFFFF; // or the constant 1.0
        break;
    case 8:
        e.kind = r.below(2) ? E_CAST16 : E_MULHI;
        e.op = (u8)r.below(2);
        e.a = gen_expr(p, r, depth - 1);
        e.b = gen_expr(p, r, depth - 1);
        break;
    default:
        e.kind = E_LOAD;
        e.a = gen_expr(p, r, depth - 1);
        break;
    }
    p.exprs[index] = e;
    return index;
}

static u32 gen_list(Program& p, Rng& r, u32 depth, u32 budget);

static u32 gen_stmt(Program& p, Rng& r, u32 depth, u32 budget) {
    u32 index = p.stmt_count++;
    Stmt s = {};
    s.next = NO_STMT;
    s.child[0] = s.child[1] = s.child[2] = NO_STMT;
    bool leaf =
        depth >= MAX_DEPTH || p.stmt_count + 16 >= ARRAY_COUNT(p.stmts) || r.below(100) < g_straight_percent;
    u32 pick = leaf ? 0 : r.below(12);
    if (pick <= 5) {
        s.kind = S_ASSIGN;
        s.var = r.below(VAR_COUNT);
        s.expr = gen_expr(p, r, 1 + r.below(3));
    } else if (pick <= 7) {
        s.kind = S_IF;
        s.expr = gen_expr(p, r, 2);
        s.expr2 = gen_expr(p, r, 1);
        s.var = IR_ICMP_EQ + r.below(10); // the predicate
        s.child[0] = gen_list(p, r, depth + 1, budget / 2);
        s.child[1] = r.below(3) ? gen_list(p, r, depth + 1, budget / 2) : NO_STMT;
    } else if (pick == 8) {
        s.kind = S_LOOP;
        s.trips = r.below(4);
        g_gen_loops++;
        s.child[0] = gen_list(p, r, depth + 1, budget / 2);
        g_gen_loops--;
    } else if (pick == 9) {
        s.kind = S_SWITCH;
        s.expr = gen_expr(p, r, 2);
        for (u32 i = 0; i < 3; i++)
            s.child[i] = r.below(4) ? gen_list(p, r, depth + 1, budget / 3) : NO_STMT;
    } else if (pick == 11 && g_gen_loops) {
        s.kind = r.below(2) ? S_BREAK : S_CONTINUE;
        s.expr = gen_expr(p, r, 2);
        s.expr2 = gen_expr(p, r, 1);
        s.var = IR_ICMP_EQ + r.below(10);
    } else {
        s.kind = S_STORE;
        s.expr = gen_expr(p, r, 1);
        s.expr2 = gen_expr(p, r, 2);
    }
    p.stmts[index] = s;
    return index;
}

static u32 gen_list(Program& p, Rng& r, u32 depth, u32 budget) {
    u32 n = 1 + r.below(budget > 1 ? budget : 1);
    u32 head = NO_STMT, tail = NO_STMT;
    for (u32 i = 0; i < n && p.stmt_count + 1 < ARRAY_COUNT(p.stmts); i++) {
        u32 s = gen_stmt(p, r, depth, budget);
        if (tail == NO_STMT)
            head = s;
        else
            p.stmts[tail].next = s;
        tail = s;
    }
    return head;
}

// Float results go through a NaN canonicalization in both the source semantics and the IR, so folds that
// keep a signaling NaN unquieted (x * 1.0 -> x, as LLVM does) cannot change a result.
static u32 float_result(f32 v) {
    if (isnan(v))
        return 0x7FC00000;
    u32 b;
    memcpy(&b, &v, 4);
    return b;
}

static f32 as_f32(u32 b) {
    f32 v;
    memcpy(&v, &b, 4);
    return v;
}

struct RefState {
    u32 vars[VAR_COUNT];
    u32 loop_counters[MAX_DEPTH + 2];
    u32 mem[MEM_SIZE];
    u32 inputs[3];
    u32 stores[4096][2];
    u32 store_count;
};

static u32 ref_binop(IrBinOp op, u32 a, u32 b) {
    switch (op) {
    case IR_ADD:
        return a + b;
    case IR_SUB:
        return a - b;
    case IR_MUL:
        return a * b;
    case IR_AND:
        return a & b;
    case IR_OR:
        return a | b;
    case IR_XOR:
        return a ^ b;
    case IR_SHL:
        return a << (b & 31);
    case IR_LSHR:
        return a >> (b & 31);
    case IR_ASHR:
        return (u32)((s32)a >> (b & 31));
    case IR_UDIV:
        return a / (b | 1);
    case IR_UREM:
        return a % (b | 1);
    default:
        return 0;
    }
}

static bool ref_compare(u32 pred, u32 a, u32 b) {
    switch (pred) {
    case IR_ICMP_EQ:
        return a == b;
    case IR_ICMP_NE:
        return a != b;
    case IR_ICMP_UGT:
        return a > b;
    case IR_ICMP_UGE:
        return a >= b;
    case IR_ICMP_ULT:
        return a < b;
    case IR_ICMP_ULE:
        return a <= b;
    case IR_ICMP_SGT:
        return (s32)a > (s32)b;
    case IR_ICMP_SGE:
        return (s32)a >= (s32)b;
    case IR_ICMP_SLT:
        return (s32)a < (s32)b;
    default:
        return (s32)a <= (s32)b;
    }
}

static u32 ref_expr(const Program& p, RefState& st, u32 index) {
    const Expr& e = p.exprs[index];
    switch (e.kind) {
    case E_CONST:
        return e.value;
    case E_VAR:
        return st.vars[e.value];
    case E_INPUT:
        return st.inputs[e.value];
    case E_BIN:
        return ref_binop((IrBinOp)e.op, ref_expr(p, st, e.a), ref_expr(p, st, e.b));
    case E_SELECT: {
        bool c = ref_compare(e.op, ref_expr(p, st, e.a), ref_expr(p, st, e.b));
        u32 t = ref_expr(p, st, e.c), f = ref_expr(p, st, e.d);
        return c ? t : f;
    }
    case E_MASK: {
        u32 a = ref_expr(p, st, e.a), b = ref_expr(p, st, e.b);
        u32 mask = (a != 0) ? 0xFFFFFFFF : 0;
        if (e.value)
            mask = ~mask;
        switch (e.op) {
        case 0:
            return mask & b;
        case 1:
            return mask | b;
        case 2:
            return mask ^ b;
        default:
            return (mask != 0) ? b : a;
        }
    }
    case E_FLOAT: {
        f32 a = as_f32(ref_expr(p, st, e.a));
        f32 b = e.b == 0xFFFFFFFF ? 1.0f : as_f32(ref_expr(p, st, e.b));
        f32 r = e.op == 0 ? a + b : e.op == 1 ? a - b : a * b;
        return float_result(r);
    }
    case E_CAST16: {
        u32 a = ref_expr(p, st, e.a) + ref_expr(p, st, e.b);
        return e.op ? (u32)(s32)(s16)(u16)a : (u32)(u16)a;
    }
    case E_MULHI: {
        u64 a = ref_expr(p, st, e.a), b = ref_expr(p, st, e.b);
        return e.op ? (u32)((a * b) >> 32) : (u32)(a * b);
    }
    case E_LOAD:
        return st.mem[ref_expr(p, st, e.a) & (MEM_SIZE - 1)];
    }
    return 0;
}

// What a statement does to the enclosing loop.
enum RefFlow : u8 { FLOW_NEXT, FLOW_BREAK, FLOW_CONTINUE };

static RefFlow ref_list(const Program& p, RefState& st, u32 s, u32 depth);

static RefFlow ref_stmt(const Program& p, RefState& st, const Stmt& s, u32 depth) {
    switch (s.kind) {
    case S_ASSIGN:
        st.vars[s.var] = ref_expr(p, st, s.expr);
        break;
    case S_IF: {
        u32 a = ref_expr(p, st, s.expr), b = ref_expr(p, st, s.expr2);
        return ref_list(p, st, ref_compare(s.var, a, b) ? s.child[0] : s.child[1], depth + 1);
    }
    case S_LOOP:
        for (st.loop_counters[depth] = 0; st.loop_counters[depth] < s.trips; st.loop_counters[depth]++) {
            if (ref_list(p, st, s.child[0], depth + 1) == FLOW_BREAK)
                break;
        }
        break;
    case S_SWITCH: {
        u32 sel = ref_expr(p, st, s.expr) & 3;
        return ref_list(p, st, s.child[sel < 2 ? sel : 2], depth + 1);
    }
    case S_BREAK:
    case S_CONTINUE: {
        u32 a = ref_expr(p, st, s.expr), b = ref_expr(p, st, s.expr2);
        if (ref_compare(s.var, a, b))
            return s.kind == S_BREAK ? FLOW_BREAK : FLOW_CONTINUE;
        break;
    }
    case S_STORE: {
        u32 index = ref_expr(p, st, s.expr) & (MEM_SIZE - 1);
        u32 value = ref_expr(p, st, s.expr2);
        st.mem[index] = value;
        if (st.store_count < ARRAY_COUNT(st.stores)) {
            st.stores[st.store_count][0] = index;
            st.stores[st.store_count][1] = value;
        }
        st.store_count++;
        break;
    }
    }
    return FLOW_NEXT;
}

static RefFlow ref_list(const Program& p, RefState& st, u32 s, u32 depth) {
    for (; s != NO_STMT; s = p.stmts[s].next) {
        RefFlow flow = ref_stmt(p, st, p.stmts[s], depth);
        if (flow != FLOW_NEXT)
            return flow;
    }
    return FLOW_NEXT;
}

// Building IR from the source program.
struct Builder {
    IrModule* m;
    const Program* p;
    IrVar vars[VAR_COUNT];
    IrVar counters[MAX_DEPTH + 2];
    IrArray mem;
    IrArray out;
    // The enclosing loops, innermost last.
    IrBlock loop_header[MAX_DEPTH + 2];
    IrBlock loop_exit[MAX_DEPTH + 2];
    IrVar loop_counter[MAX_DEPTH + 2];
    u32 loops;
};

static IrVal build_expr(Builder& b, u32 index) {
    IrModule* m = b.m;
    const Expr& e = b.p->exprs[index];
    switch (e.kind) {
    case E_CONST:
        return ir_const_i32(m, e.value);
    case E_VAR:
        return ir_var_read(m, b.vars[e.value]);
    case E_INPUT:
        return thread_id(m, e.value);
    case E_BIN: {
        IrVal x = build_expr(b, e.a), y = build_expr(b, e.b);
        IrBinOp op = (IrBinOp)e.op;
        if (op == IR_SHL || op == IR_LSHR || op == IR_ASHR)
            y = ir_binop(m, IR_AND, y, ir_const_i32(m, 31));
        if (op == IR_UDIV || op == IR_UREM)
            y = ir_binop(m, IR_OR, y, ir_const_i32(m, 1));
        return ir_binop(m, op, x, y);
    }
    case E_SELECT: {
        IrVal c = ir_icmp(m, (IrPred)e.op, build_expr(b, e.a), build_expr(b, e.b));
        IrVal t = build_expr(b, e.c), f = build_expr(b, e.d);
        return ir_select(m, c, t, f);
    }
    case E_MASK: {
        IrVal a = build_expr(b, e.a), y = build_expr(b, e.b);
        IrVal nz = ir_icmp(m, IR_ICMP_NE, a, ir_const_i32(m, 0));
        IrVal mask = e.value ? ir_select(m, nz, ir_const_i32(m, 0), ir_const_i32(m, 0xFFFFFFFF))
                             : ir_select(m, nz, ir_const_i32(m, 0xFFFFFFFF), ir_const_i32(m, 0));
        switch (e.op) {
        case 0:
            return ir_binop(m, IR_AND, mask, y);
        case 1:
            return ir_binop(m, IR_OR, mask, y);
        case 2:
            return ir_binop(m, IR_XOR, mask, y);
        default:
            return ir_select(m, ir_icmp(m, IR_ICMP_NE, mask, ir_const_i32(m, 0)), y, a);
        }
    }
    case E_FLOAT: {
        IrVal a = ir_cast(m, IR_BITCAST, IR_F32, build_expr(b, e.a));
        IrVal y = e.b == 0xFFFFFFFF ? ir_const_f32(m, 0x3F800000)
                                    : ir_cast(m, IR_BITCAST, IR_F32, build_expr(b, e.b));
        IrVal r = ir_binop(m, e.op == 0 ? IR_FADD : e.op == 1 ? IR_FSUB : IR_FMUL, a, y);
        IrVal is_nan = ir_fcmp(m, IR_FCMP_UNO, r, r);
        return ir_select(m, is_nan, ir_const_i32(m, 0x7FC00000), ir_cast(m, IR_BITCAST, IR_I32, r));
    }
    case E_CAST16: {
        IrVal sum = ir_binop(m, IR_ADD, build_expr(b, e.a), build_expr(b, e.b));
        IrVal half = ir_cast(m, IR_TRUNC, IR_I16, sum);
        return ir_cast(m, e.op ? IR_SEXT : IR_ZEXT, IR_I32, half);
    }
    case E_MULHI: {
        IrVal x = ir_cast(m, IR_ZEXT, IR_I64, build_expr(b, e.a));
        IrVal y = ir_cast(m, IR_ZEXT, IR_I64, build_expr(b, e.b));
        IrVal prod = ir_binop(m, IR_MUL, x, y);
        if (e.op)
            prod = ir_binop(m, IR_LSHR, prod, ir_const_i64(m, 32));
        return ir_cast(m, IR_TRUNC, IR_I32, prod);
    }
    case E_LOAD:
        return ir_load(m, b.mem, ir_binop(m, IR_AND, build_expr(b, e.a), ir_const_i32(m, MEM_SIZE - 1)));
    }
    return IR_NONE;
}

static void build_list(Builder& b, u32 s, u32 depth);

static void build_stmt(Builder& b, const Stmt& s, u32 depth) {
    IrModule* m = b.m;
    switch (s.kind) {
    case S_ASSIGN:
        ir_var_write(m, b.vars[s.var], build_expr(b, s.expr));
        break;
    case S_IF: {
        IrVal x = build_expr(b, s.expr), y = build_expr(b, s.expr2);
        IrVal c = ir_icmp(m, (IrPred)s.var, x, y);
        IrBlock t = ir_block(m), e = ir_block(m), j = ir_block(m);
        ir_cbr(m, c, t, e);
        ir_seal(m, t);
        ir_seal(m, e);
        ir_set_block(m, t);
        build_list(b, s.child[0], depth + 1);
        ir_br(m, j);
        ir_set_block(m, e);
        build_list(b, s.child[1], depth + 1);
        ir_br(m, j);
        ir_seal(m, j);
        ir_set_block(m, j);
        break;
    }
    case S_LOOP: {
        IrVar counter = b.counters[depth];
        ir_var_write(m, counter, ir_const_i32(m, 0));
        IrBlock header = ir_block(m), body = ir_block(m), exit = ir_block(m);
        ir_br(m, header);
        ir_set_block(m, header);
        ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, ir_var_read(m, counter), ir_const_i32(m, s.trips)), body, exit);
        ir_seal(m, body);
        ir_set_block(m, body);
        b.loop_header[b.loops] = header;
        b.loop_exit[b.loops] = exit;
        b.loop_counter[b.loops] = counter;
        b.loops++;
        build_list(b, s.child[0], depth + 1);
        b.loops--;
        ir_var_write(m, counter, ir_binop(m, IR_ADD, ir_var_read(m, counter), ir_const_i32(m, 1)));
        ir_br(m, header);
        ir_seal(m, header);
        ir_seal(m, exit);
        ir_set_block(m, exit);
        break;
    }
    case S_SWITCH: {
        IrVal sel = ir_binop(m, IR_AND, build_expr(b, s.expr), ir_const_i32(m, 3));
        IrBlock c0 = ir_block(m), c1 = ir_block(m), dflt = ir_block(m), j = ir_block(m);
        u32 cases[2] = {0, 1};
        IrBlock targets[2] = {c0, c1};
        ir_switch(m, sel, dflt, cases, targets, 2);
        IrBlock order[3] = {c0, c1, dflt};
        for (u32 i = 0; i < 3; i++) {
            ir_seal(m, order[i]);
            ir_set_block(m, order[i]);
            build_list(b, s.child[i], depth + 1);
            ir_br(m, j);
        }
        ir_seal(m, j);
        ir_set_block(m, j);
        break;
    }
    case S_STORE: {
        IrVal index = ir_binop(m, IR_AND, build_expr(b, s.expr), ir_const_i32(m, MEM_SIZE - 1));
        IrVal value = build_expr(b, s.expr2);
        ir_store(m, b.mem, index, value);
        break;
    }
    case S_BREAK:
    case S_CONTINUE: {
        IrVal x = build_expr(b, s.expr), y = build_expr(b, s.expr2);
        IrVal c = ir_icmp(m, (IrPred)s.var, x, y);
        u32 loop = b.loops - 1;
        IrBlock rest = ir_block(m);
        if (s.kind == S_BREAK) {
            ir_cbr(m, c, b.loop_exit[loop], rest);
        } else {
            IrBlock next = ir_block(m);
            ir_cbr(m, c, next, rest);
            ir_seal(m, next);
            ir_set_block(m, next);
            IrVar counter = b.loop_counter[loop];
            ir_var_write(m, counter, ir_binop(m, IR_ADD, ir_var_read(m, counter), ir_const_i32(m, 1)));
            ir_br(m, b.loop_header[loop]);
        }
        ir_seal(m, rest);
        ir_set_block(m, rest);
        break;
    }
    }
}

static void build_list(Builder& b, u32 s, u32 depth) {
    for (; s != NO_STMT; s = b.p->stmts[s].next)
        build_stmt(b, b.p->stmts[s], depth);
}

// Initial variable values come from the inputs, so nothing folds away before the program starts.
static void build_program(IrModule* m, const Program& p) {
    begin(m);
    Builder b = {m, &p, {}, {}, 0, 0, {}, {}, {}, 0};
    for (u32 i = 0; i < VAR_COUNT; i++)
        b.vars[i] = ir_var(m, IR_I32);
    for (u32 i = 0; i < ARRAY_COUNT(b.counters); i++)
        b.counters[i] = ir_var(m, IR_I32);
    b.mem = ir_array(m, IR_ARRAY_LOCAL, MEM_SIZE);
    b.out = ir_array(m, IR_ARRAY_LOCAL, VAR_COUNT);
    for (u32 i = 0; i < VAR_COUNT; i++)
        ir_var_write(m, b.vars[i],
                     ir_binop(m, IR_ADD, thread_id(m, i % 3), ir_const_i32(m, i * 0x9E3779B9u)));
    build_list(b, p.root, 0);
    for (u32 i = 0; i < VAR_COUNT; i++)
        ir_store(m, b.out, ir_const_i32(m, i), ir_var_read(m, b.vars[i]));
    ir_ret(m);
}

static void ref_program(const Program& p, RefState& st) {
    for (u32 i = 0; i < VAR_COUNT; i++)
        st.vars[i] = st.inputs[i % 3] + i * 0x9E3779B9u;
    memset(st.mem, 0, sizeof st.mem);
    st.store_count = 0;
    ref_list(p, st, p.root, 0);
}

// The IR interpreter, on the read interface. Stores go to `mem` (array 0) and `out` (array 1).
struct InterpState {
    u32 input_bits[2]; // raw float shader inputs for choice/bitcast tests
    u64* values;
    u32 mem[MEM_SIZE];
    u32 out[VAR_COUNT];
    u32 stores[4096][2];
    u32 store_count;
    bool failed;
};

static u64 interp_value(IrModule* m, InterpState& st, IrVal v) {
    u64 bits = 0;
    if (ir_const_value(m, v, &bits))
        return bits;
    if (ir_value_kind(m, v) == IR_VALUE_UNDEF)
        return 0xDEADBEEF; // programs never read undefined values on executed paths
    return st.values[v];
}

static u64 mask_of(IrType t) {
    switch (t) {
    case IR_I1:
        return 1;
    case IR_I8:
        return 0xFF;
    case IR_I16:
        return 0xFFFF;
    case IR_I64:
        return ~0ull;
    default:
        return 0xFFFFFFFF;
    }
}

static s64 sext_of(u64 v, IrType t) {
    switch (t) {
    case IR_I1:
        return (v & 1) ? -1 : 0;
    case IR_I8:
        return (s8)v;
    case IR_I16:
        return (s16)v;
    case IR_I32:
        return (s32)v;
    default:
        return (s64)v;
    }
}

static u64 interp_inst(IrModule* m, InterpState& st, const IrInstView& in) {
    u64 a = in.arg_count > 0 ? interp_value(m, st, in.args[0]) : 0;
    u64 b = in.arg_count > 1 ? interp_value(m, st, in.args[1]) : 0;
    IrType at = in.arg_count > 0 ? ir_type(m, in.args[0]) : IR_VOID;
    u64 mask = mask_of(in.type);
    switch (in.opcode) {
    case IR_OP_BINOP:
        switch (in.sub) {
        case IR_ADD:
            return (a + b) & mask;
        case IR_SUB:
            return (a - b) & mask;
        case IR_MUL:
            return (a * b) & mask;
        case IR_UDIV:
            return b ? a / b : (st.failed = true, 0);
        case IR_UREM:
            return b ? a % b : (st.failed = true, 0);
        case IR_SHL:
            return b < 64 ? (a << b) & mask : (st.failed = true, 0);
        case IR_LSHR:
            return b < 64 ? a >> b : (st.failed = true, 0);
        case IR_ASHR:
            return b < 64 ? (u64)(sext_of(a, in.type) >> b) & mask : (st.failed = true, 0);
        case IR_AND:
            return a & b;
        case IR_OR:
            return a | b;
        case IR_XOR:
            return a ^ b;
        case IR_FADD:
            return float_result(as_f32((u32)a) + as_f32((u32)b));
        case IR_FSUB:
            return float_result(as_f32((u32)a) - as_f32((u32)b));
        case IR_FMUL:
            return float_result(as_f32((u32)a) * as_f32((u32)b));
        default:
            st.failed = true;
            return 0;
        }
    case IR_OP_ICMP: {
        s64 sa = sext_of(a, at), sb = sext_of(b, at);
        switch (in.sub) {
        case IR_ICMP_EQ:
            return a == b;
        case IR_ICMP_NE:
            return a != b;
        case IR_ICMP_UGT:
            return a > b;
        case IR_ICMP_UGE:
            return a >= b;
        case IR_ICMP_ULT:
            return a < b;
        case IR_ICMP_ULE:
            return a <= b;
        case IR_ICMP_SGT:
            return sa > sb;
        case IR_ICMP_SGE:
            return sa >= sb;
        case IR_ICMP_SLT:
            return sa < sb;
        default:
            return sa <= sb;
        }
    }
    case IR_OP_FCMP: {
        f32 x = as_f32((u32)a), y = as_f32((u32)b);
        if (in.sub == IR_FCMP_UNO)
            return isnan(x) || isnan(y);
        st.failed = true;
        return 0;
    }
    case IR_OP_SELECT:
        return a ? b : interp_value(m, st, in.args[2]);
    case IR_OP_CAST:
        switch (in.sub) {
        case IR_TRUNC:
        case IR_ZEXT:
        case IR_BITCAST:
            return a & mask;
        case IR_SEXT:
            return (u64)sext_of(a, at) & mask;
        default:
            st.failed = true;
            return 0;
        }
    case IR_OP_DXOP:
        if (in.aux == DXOP_ThreadId)
            return st.values[0] >> (b * 16) & 0xFFFF; // inputs packed into the reserved slot
        if (in.aux == DXOP_LoadInput && b < 2) return st.input_bits[b];
        if (in.aux == DXOP_StoreOutput && b == 0) {
            st.out[0] = (u32)interp_value(m, st, in.args[4]);
            return 0;
        }
        st.failed = true;
        return 0;
    case IR_OP_LOAD:
        return in.aux == 0 ? st.mem[a & (MEM_SIZE - 1)] : st.out[a & (VAR_COUNT - 1)];
    case IR_OP_STORE:
        if (in.aux == 0) {
            st.mem[a & (MEM_SIZE - 1)] = (u32)b;
            if (st.store_count < ARRAY_COUNT(st.stores)) {
                st.stores[st.store_count][0] = (u32)a;
                st.stores[st.store_count][1] = (u32)b;
            }
            st.store_count++;
        } else {
            st.out[a & (VAR_COUNT - 1)] = (u32)b;
        }
        return 0;
    default:
        st.failed = true;
        return 0;
    }
}

static void interp_program(IrModule* m, InterpState& st, const u32 inputs[3]) {
    static u64 values[1 << 16];
    st.values = values;
    if (ir_value_count(m) > ARRAY_COUNT(values)) {
        st.failed = true;
        return;
    }
    // Inputs are 16-bit so they pack into slot 0 (never a real value).
    values[0] = (u64)inputs[0] | (u64)inputs[1] << 16 | (u64)inputs[2] << 32;
    memset(st.mem, 0, sizeof st.mem);
    memset(st.out, 0, sizeof st.out);
    st.store_count = 0;
    st.failed = false;
    IrBlock block = 0, prev = IR_NO_BLOCK;
    u64 phi_values[256];
    for (u32 steps = 0; steps < 1000000 && !st.failed; steps++) {
        u32 n = ir_inst_count(m, block);
        u32 phis = 0;
        while (phis < n && ir_inst(m, block, phis).opcode == IR_OP_PHI)
            phis++;
        // Phis read their incoming values together, before any of them is written.
        for (u32 i = 0; i < phis && i < ARRAY_COUNT(phi_values); i++) {
            IrInstView in = ir_inst(m, block, i);
            u32 k = 0;
            while (k < in.block_count && in.blocks[k] != prev)
                k++;
            if (k == in.block_count) {
                st.failed = true;
                return;
            }
            phi_values[i] = interp_value(m, st, in.args[k]);
        }
        for (u32 i = 0; i < phis && i < ARRAY_COUNT(phi_values); i++)
            values[ir_inst(m, block, i).value] = phi_values[i];
        for (u32 i = phis; i < n; i++) {
            IrInstView in = ir_inst(m, block, i);
            if (in.opcode == IR_OP_BR) {
                prev = block;
                block = in.blocks[0];
                break;
            }
            if (in.opcode == IR_OP_CBR) {
                prev = block;
                block = interp_value(m, st, in.args[0]) ? in.blocks[0] : in.blocks[1];
                break;
            }
            if (in.opcode == IR_OP_SWITCH) {
                u64 v = interp_value(m, st, in.args[0]);
                IrBlock target = in.blocks[0];
                for (u32 c = 1; c < in.block_count; c++) {
                    if (in.cases[c - 1] == v) {
                        target = in.blocks[c];
                        break;
                    }
                }
                prev = block;
                block = target;
                break;
            }
            if (in.opcode == IR_OP_RET)
                return;
            u64 r = interp_inst(m, st, in);
            if (in.value)
                values[in.value] = r;
        }
    }
    st.failed = true; // ran away
}

static RefState g_ref;
static InterpState g_interp;

static void check_back_edge_values(IrModule* m) {
    // Both arms increment the counter; only even iterations add to the sum.
    for (u32 x : {0u, 7u, 65535u}) { // interpreter thread IDs occupy 16 bits
        u32 inputs[3] = {x};
        interp_program(m, g_interp, inputs);
        CHECK(!g_interp.failed && g_interp.store_count == 2);
        CHECK(g_interp.mem[0] == x + (x == 7 ? 18u : 20u) && g_interp.mem[1] == 10);
    }
}

// The switch is emitted before its selector's incomplete phi is resolved. Two cases
// share the default target, so folding must drop exactly one predecessor per lost edge.
static void test_late_switch() {
    IrModule* m = g_m;
    for (u32 selector : {2u, 3u, 4u}) {
        begin(m);
        IrArray mem = ir_array(m, IR_ARRAY_LOCAL, 4);
        IrVar key = ir_var(m, IR_I32);
        ir_var_write(m, key, i32c(selector));
        IrBlock dispatch = ir_block(m), other = ir_block(m), hit = ir_block(m);
        IrVar result = ir_var(m, IR_I32);
        ir_var_write(m, result, i32c(33));
        ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, thread_id(m, 0), i32c(0)), dispatch, other);
        ir_set_block(m, dispatch);
        ir_var_write(m, result, i32c(22));
        u32 cases[] = {1, 2, 3};
        IrBlock targets[] = {other, hit, other};
        ir_switch(m, ir_var_read(m, key), other, cases, targets, 3);
        ir_seal(m, dispatch);
        for (IrBlock arm : {other, hit}) {
            ir_seal(m, arm);
            ir_set_block(m, arm);
            ir_store(m, mem, i32c(0), arm == hit ? i32c(11) : ir_var_read(m, result));
            ir_ret(m);
        }
        ir_optimize(m);
        CHECK(verifies(m) && !count_opcode(m, IR_OP_SWITCH));
        for (u32 b = 0; b < ir_block_count(m); ++b) {
            IrInstView first = ir_inst(m, b, 0);
            if (first.opcode == IR_OP_PHI)
                CHECK(first.block_count == 2 && first.blocks[0] != first.blocks[1]);
        }
        for (u32 input : {0u, 1u}) {
            u32 inputs[3] = {input};
            interp_program(m, g_interp, inputs);
            CHECK(!g_interp.failed && g_interp.store_count == 1 &&
                  g_interp.stores[0][1] == (input ? 33u : selector == 2 ? 11u : 22u));
        }
    }
}

// Control flow cleanup in ir_optimize: guards on one condition in a row (lane-masked writes) become one
// region, branches on conditions numbering folds become plain ones, and chains of blocks merge.
static void test_cfg_cleanup() {
    IrModule* m = g_m;
    begin(m);
    IrArray mem = ir_array(m, IR_ARRAY_LOCAL, 16); // array 0: the interpreter records its stores
    IrVal x = thread_id(m, 0);
    IrVal c = ir_icmp(m, IR_ICMP_ULT, x, i32c(8));
    for (u32 k = 0; k < 4; k++) {
        // Computed before each guard, so the joins between guards hold arithmetic: it moves up front.
        IrVal value = ir_binop(m, IR_MUL, x, i32c(k + 3));
        IrBlock then = ir_block(m), join = ir_block(m);
        ir_cbr(m, c, then, join);
        ir_seal(m, then);
        ir_set_block(m, then);
        ir_store(m, mem, i32c(k), value);
        ir_br(m, join);
        ir_seal(m, join);
        ir_set_block(m, join);
    }
    // A condition only numbering finds constant: (x & 0) == 0 is built from a value numbered later.
    IrVar v = ir_var(m, IR_I32);
    ir_var_write(m, v, i32c(1));
    IrBlock then = ir_block(m), join = ir_block(m);
    ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, ir_binop(m, IR_AND, x, i32c(0)), i32c(0)), then, join);
    ir_seal(m, then);
    ir_set_block(m, then);
    ir_var_write(m, v, i32c(2));
    ir_br(m, join);
    ir_seal(m, join);
    ir_set_block(m, join);
    ir_store(m, mem, i32c(10), ir_var_read(m, v));
    ir_ret(m);
    ir_optimize(m);
    CHECK(verifies(m));
    // entry (cbr), the four stores, the rest.
    CHECK(ir_block_count(m) == 3);
    CHECK(count_opcode(m, IR_OP_CBR) == 1);
    CHECK(count_opcode(m, IR_OP_STORE) == 5);
    for (u32 input = 3; input < 40; input += 17) {
        u32 inputs[3] = {input, 0, 0};
        InterpState& st = g_interp;
        interp_program(m, st, inputs);
        u32 n = st.store_count;
        bool inside = input < 8;
        CHECK(!st.failed && n == (inside ? 5u : 1u));
        for (u32 k = 0; inside && k < 4 && k < n; k++)
            CHECK(st.stores[k][0] == k && st.stores[k][1] == input * (k + 3));
        CHECK(n && st.stores[n - 1][0] == 10 && st.stores[n - 1][1] == 2);
    }

    // A guard reached through a block that defines what the guard's arithmetic reads: the guard's only
    // predecessor is that block, not the one deciding the condition, so the arithmetic can't move up there.
    begin(m);
    mem = ir_array(m, IR_ARRAY_LOCAL, 16);
    x = thread_id(m, 0);
    c = ir_icmp(m, IR_ICMP_ULT, x, i32c(8));
    {
        IrBlock mid = ir_block(m), guard = ir_block(m), yes = ir_block(m), no = ir_block(m), out = ir_block(m);
        ir_cbr(m, c, mid, out);
        ir_seal(m, mid);
        ir_set_block(m, mid);
        IrVal loaded = ir_load(m, mem, x); // stays in mid: a memory read
        ir_br(m, guard);
        ir_seal(m, guard);
        ir_set_block(m, guard);
        IrVal sum = ir_binop(m, IR_ADD, loaded, i32c(7));
        ir_cbr(m, c, yes, no);
        ir_seal(m, yes);
        ir_seal(m, no);
        ir_set_block(m, yes);
        ir_store(m, mem, i32c(0), sum);
        ir_br(m, out);
        ir_set_block(m, no);
        ir_store(m, mem, i32c(1), sum);
        ir_br(m, out);
        ir_seal(m, out);
        ir_set_block(m, out);
        ir_ret(m);
    }
    ir_optimize(m);
    CHECK(verifies(m));
    for (u32 input = 3; input < 40; input += 17) {
        u32 inputs[3] = {input, 0, 0};
        InterpState& st = g_interp;
        interp_program(m, st, inputs);
        CHECK(!st.failed && st.store_count == (input < 8 ? 1u : 0u));
        if (input < 8 && st.store_count)
            CHECK(st.stores[0][0] == 0 && st.stores[0][1] == 7); // the local array starts zeroed
    }

    // Folds that replace division: unsigned division and remainder by powers of two, and 64-bit arithmetic
    // whose high half is cut off.
    begin(m);
    x = thread_id(m, 0);
    CHECK(ir_binop(m, IR_UDIV, x, i32c(8)) == ir_binop(m, IR_LSHR, x, i32c(3)));
    CHECK(ir_binop(m, IR_UREM, x, i32c(8)) == ir_binop(m, IR_AND, x, i32c(7)));
    CHECK(ir_binop(m, IR_UREM, x, i32c(1)) == i32c(0));
    IrVal wide = ir_binop(m, IR_SHL, ir_cast(m, IR_ZEXT, IR_I64, x), ir_const_i64(m, 4));
    wide = ir_binop(m, IR_ADD, wide, ir_const_i64(m, 0x100000040ull));
    CHECK(ir_cast(m, IR_TRUNC, IR_I32, wide) ==
          ir_binop(m, IR_ADD, ir_binop(m, IR_SHL, x, i32c(4)), i32c(0x40)));
    // Compares decided by the lane index's range, once the wave size is known.
    IrVal lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
    IrVal upper = ir_binop(m, IR_ADD, lane, i32c(32)); // the lane's second console lane
    CHECK(ir_icmp(m, IR_ICMP_EQ, upper, i32c(0)) != ir_const_bool(m, false));
    ir_set_wave_lanes(m, 32);
    CHECK(ir_icmp(m, IR_ICMP_EQ, ir_binop(m, IR_ADD, lane, i32c(33)), i32c(0)) == ir_const_bool(m, false));
    CHECK(ir_icmp(m, IR_ICMP_ULT, lane, i32c(32)) == ir_const_bool(m, true));
    IrVal row = ir_binop(m, IR_LSHR, lane, i32c(3));
    CHECK(ir_binop(m, IR_LSHR, upper, i32c(3)) == ir_binop(m, IR_ADD, row, i32c(4)));
    CHECK(ir_binop(m, IR_LSHR, ir_binop(m, IR_ADD, lane, i32c(33)), i32c(3)) !=
          ir_binop(m, IR_ADD, row, i32c(4)));
    CHECK(ir_binop(m, IR_LSHR, ir_binop(m, IR_ADD, lane, i32c(0xfffffff8u)), i32c(3)) !=
          ir_binop(m, IR_ADD, row, i32c(0x1fffffffu)));
    CHECK(ir_icmp(m, IR_ICMP_UGT, ir_binop(m, IR_SHL, ir_binop(m, IR_ADD, lane, i32c(32)), i32c(1)), i32c(63)) ==
          ir_const_bool(m, true));
    CHECK(ir_icmp(m, IR_ICMP_SLT, ir_binop(m, IR_AND, x, i32c(15)), i32c(16)) == ir_const_bool(m, true));
    CHECK(ir_icmp(m, IR_ICMP_ULT, lane, i32c(20)) != ir_const_bool(m, true)); // undecided
    // Directory range proofs: only remove a page crossing if every possible lane stays in one interval.
    IrVal lane_bytes = ir_binop(m, IR_SHL, lane, i32c(2));
    IrVal page_local = ir_binop(m, IR_ADD, lane_bytes, i32c(0x80010400u));
    CHECK(ir_binop(m, IR_LSHR, page_local, i32c(16)) == i32c(0x8001));
    CHECK(ir_binop(m, IR_AND, page_local, i32c(0x80010000u)) == i32c(0x80010000u));
    IrVal off = ir_binop(m, IR_AND, page_local, i32c(0xfffcu));
    CHECK(ir_icmp(m, IR_ICMP_UGE, off, i32c(0x400)) == ir_const_bool(m, true));
    CHECK(ir_icmp(m, IR_ICMP_ULE, off, i32c(0x47c)) == ir_const_bool(m, true));
    IrVal edge = ir_binop(m, IR_ADD, lane_bytes, i32c(0x8001fff8u));
    off = ir_binop(m, IR_AND, edge, i32c(0xfffcu));
    u64 ignored;
    CHECK(!ir_const_value(m, ir_icmp(m, IR_ICMP_UGE, off, i32c(0xfff4)), &ignored));
    // Both endpoints of [0,31] masked by 0x12 are not enough to prove any interior bit constant.
    IrVal mid = ir_binop(m, IR_AND, ir_binop(m, IR_ADD, lane, i32c(7)), i32c(0x12));
    CHECK(!ir_const_value(m, ir_icmp(m, IR_ICMP_EQ, mid, i32c(0x12)), &ignored));
    IrVal u32wrap = ir_binop(m, IR_ADD, lane_bytes, i32c(0xfffffff8u));
    CHECK(!ir_const_value(m, ir_binop(m, IR_LSHR, u32wrap, i32c(16)), &ignored));
    // Tile-byte arithmetic: retain the carry/wrap truncation unless the full shift-plus-offset fits.
    IrVal perm = ir_binop(m, IR_OR, ir_binop(m, IR_SHL, ir_binop(m, IR_AND, lane, i32c(7)), i32c(2)),
                          ir_binop(m, IR_LSHR, lane, i32c(3)));
    CHECK(ir_icmp(m, IR_ICMP_ULT, perm, i32c(32)) == ir_const_bool(m, true));
    IrVal base = ir_binop(m, IR_SHL, perm, i32c(2));
    CHECK(ir_binop(m, IR_LSHR, ir_binop(m, IR_ADD, base, i32c(131)), i32c(2)) ==
          ir_binop(m, IR_ADD, perm, i32c(32))); // unaligned offset: only its complete dwords contribute
    CHECK(ir_binop(m, IR_LSHR, ir_binop(m, IR_ADD, base, i32c(0xffffffc0u)), i32c(2)) !=
          ir_binop(m, IR_ADD, perm, i32c(0x3ffffff0u))); // wraps for half the lanes
    // OR of the *endpoints* of two ranges is not a valid maximum: both <=8, but 7|8 is 15.
    IrVal pair[] = {thread_id(m, 1), i32c(8)};
    IrVal clipped1 = ir_dxop(m, DXOP_UMin, IR_I32, pair, 2);
    pair[0] = thread_id(m, 2);
    IrVal clipped2 = ir_dxop(m, DXOP_UMin, IR_I32, pair, 2);
    const IrBinOp mix_ops[] = {IR_OR, IR_XOR};
    for (IrBinOp op : mix_ops) {
        IrVal mix = ir_binop(m, op, clipped1, clipped2);
        CHECK(ir_icmp(m, IR_ICMP_ULE, mix, i32c(15)) == ir_const_bool(m, true));
        CHECK(ir_icmp(m, IR_ICMP_ULE, mix, i32c(8)) != ir_const_bool(m, true));
    }
    ir_set_wave_lanes(m, 0);
    // lshr (and x, -32), 5 is lshr x, 5.
    CHECK(ir_binop(m, IR_LSHR, ir_binop(m, IR_AND, x, i32c(0xFFFFFFE0)), i32c(5)) ==
          ir_binop(m, IR_LSHR, x, i32c(5)));
    // Fast math (a module setting): x + 0, 0 + x, x * 0 and mad(0, y, z).
    IrVal f = ir_cast(m, IR_BITCAST, IR_F32, x), g = ir_cast(m, IR_BITCAST, IR_F32, thread_id(m, 1));
    IrVal fzero = ir_const_f32(m, 0), fneg_zero = ir_const_f32(m, 0x80000000);
    CHECK(ir_binop(m, IR_FADD, f, fzero) != f); // exact: -0 + 0 is +0
    CHECK(ir_binop(m, IR_FADD, f, fneg_zero) == f);
    ir_set_fast_math(m, true);
    CHECK(ir_binop(m, IR_FADD, fzero, f) == f);
    CHECK(ir_binop(m, IR_FMUL, f, fneg_zero) == fzero);
    IrVal mad[3] = {fzero, f, g};
    CHECK(ir_dxop(m, DXOP_FMad, IR_F32, mad, 3) == g);
    ir_set_fast_math(m, false);
    CHECK(ir_binop(m, IR_FMUL, f, fzero) != fzero);
    ir_ret(m);

    // Invariant reads (ir_dxop_invariant) are numbered across blocks; ordinary reads only between side
    // effects in one block.
    for (u32 invariant = 0; invariant < 2; invariant++) {
        begin(m);
        u32 bind[4] = {0, 0, 101, 0};
        IrVal args[3] = {ir_const_struct(m, IR_RESBIND, bind, 4), i32c(0), ir_const_bool(m, false)};
        IrVal handle = ir_dxop(m, DXOP_CreateHandleFromBinding, IR_VOID, args, 3);
        IrVal load[5] = {handle, thread_id(m, 0), ir_undef(m, IR_I32), i32c(1), i32c(4)};
        IrArray out = ir_array(m, IR_ARRAY_LOCAL, 4);
        IrVal first = invariant ? ir_dxop_invariant(m, DXOP_RawBufferLoad, IR_I32, load, 5)
                                : ir_dxop(m, DXOP_RawBufferLoad, IR_I32, load, 5);
        ir_store(m, out, i32c(0), ir_extract(m, first, 0));
        IrBlock then = ir_block(m), join = ir_block(m);
        ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, thread_id(m, 1), i32c(0)), then, join);
        ir_seal(m, then);
        ir_set_block(m, then);
        IrVal again = invariant ? ir_dxop_invariant(m, DXOP_RawBufferLoad, IR_I32, load, 5)
                                : ir_dxop(m, DXOP_RawBufferLoad, IR_I32, load, 5);
        ir_store(m, out, i32c(1), ir_extract(m, again, 0));
        ir_br(m, join);
        ir_seal(m, join);
        ir_set_block(m, join);
        ir_ret(m);
        ir_optimize(m);
        CHECK(verifies(m));
        u32 loads = 0;
        for (u32 b = 0; b < ir_block_count(m); b++)
            for (u32 i = 0; i < ir_inst_count(m, b); i++)
                loads += ir_inst(m, b, i).opcode == IR_OP_DXOP && ir_inst(m, b, i).aux == DXOP_RawBufferLoad;
        CHECK(loads == (invariant ? 1u : 2u));
    }
    begin(m);
    IrVal ops[1] = {i32c(0)};
    CHECK(!ir_dxop_invariant(m, DXOP_ThreadId, IR_VOID, ops, 1) && ir_error(m)); // not a memory read

    // Bit-exact float properties, extreme icmp folds, (x | K) & M non-zero range, is_nan fold, UMin/select
    // fold.
    begin(m);
    IrVal tid = thread_id(m, 0);
    // Unsigned and signed extreme compares fold without a value range.
    CHECK(ir_icmp(m, IR_ICMP_UGE, tid, i32c(0)) == ir_const_bool(m, true));
    CHECK(ir_icmp(m, IR_ICMP_ULT, tid, i32c(0)) == ir_const_bool(m, false));
    CHECK(ir_icmp(m, IR_ICMP_ULE, tid, i32c(0xFFFFFFFFu)) == ir_const_bool(m, true));
    CHECK(ir_icmp(m, IR_ICMP_UGT, tid, i32c(0xFFFFFFFFu)) == ir_const_bool(m, false));
    CHECK(ir_icmp(m, IR_ICMP_SGE, tid, i32c(0x80000000u)) == ir_const_bool(m, true));
    CHECK(ir_icmp(m, IR_ICMP_SLT, tid, i32c(0x80000000u)) == ir_const_bool(m, false));
    CHECK(ir_icmp(m, IR_ICMP_SLE, tid, i32c(0x7FFFFFFFu)) == ir_const_bool(m, true));
    CHECK(ir_icmp(m, IR_ICMP_SGT, tid, i32c(0x7FFFFFFFu)) == ir_const_bool(m, false));
    // ((x | 0x3F800000) & 0x7FFFFFFF) == 0 is always false (non-zero constant OR survives mask).
    IrVal or_nz = ir_binop(m, IR_OR, tid, i32c(0x3F800000u));
    IrVal masked_nz = ir_binop(m, IR_AND, or_nz, i32c(0x7FFFFFFFu));
    CHECK(ir_icmp(m, IR_ICMP_EQ, masked_nz, i32c(0)) == ir_const_bool(m, false));
    CHECK(ir_icmp(m, IR_ICMP_NE, masked_nz, i32c(0)) == ir_const_bool(m, true));
    // Sign-bit-only OR does NOT survive 0x7FFFFFFF mask: must remain undecided.
    IrVal masked_sign = ir_binop(m, IR_AND, ir_binop(m, IR_OR, tid, i32c(0x80000000u)), i32c(0x7FFFFFFFu));
    CHECK(ir_icmp(m, IR_ICMP_EQ, masked_sign, i32c(0)) != ir_const_bool(m, false));
    // Bit 6 is fixed even though the interval spans almost the entire word.
    u64 bits;
    IrVal packed = ir_binop(m, IR_SHL, ir_binop(m, IR_OR, tid, i32c(1)), i32c(6));
    CHECK(ir_binop(m, IR_AND, packed, i32c(0x7f)) == i32c(64));
    CHECK(ir_icmp(m, IR_ICMP_EQ, packed, i32c(128)) == ir_const_bool(m, false));
    CHECK(!ir_const_value(m, ir_binop(m, IR_AND, packed, i32c(128)), &bits));
    IrVal low = ir_binop(m, IR_AND, tid, i32c(255));
    IrVal wrap = ir_binop(m, IR_ADD, low, i32c(~0u));
    CHECK(!ir_const_value(m, ir_icmp(m, IR_ICMP_ULT, wrap, i32c(255)), &bits));
    IrVal positive = ir_binop(m, IR_OR, low, i32c(256));
    IrVal wrapped = ir_binop(m, IR_ADD, positive, i32c(0xffffff00u));
    CHECK(ir_icmp(m, IR_ICMP_ULT, wrapped, i32c(256)) == ir_const_bool(m, true));
    IrVal top = ir_binop(m, IR_LSHR, tid, i32c(24));
    CHECK(ir_icmp(m, IR_ICMP_UGT, top, i32c(255)) == ir_const_bool(m, false));
    IrVal narrow = ir_cast(m, IR_ZEXT, IR_I32, ir_cast(m, IR_TRUNC, IR_I16, tid));
    CHECK(ir_icmp(m, IR_ICMP_ULT, narrow, i32c(65536)) == ir_const_bool(m, true));
    // UMin identities, range subsumption, and select(ult(x, K), x, K) -> UMin(x, K).
    IrVal umin_zero[2] = {tid, i32c(0)};
    IrVal umin_all[2] = {tid, i32c(0xFFFFFFFFu)};
    IrVal umin_self[2] = {tid, tid};
    CHECK(ir_dxop(m, DXOP_UMin, IR_I32, umin_zero, 2) == i32c(0));
    CHECK(ir_dxop(m, DXOP_UMin, IR_I32, umin_all, 2) == tid);
    CHECK(ir_dxop(m, DXOP_UMin, IR_I32, umin_self, 2) == tid);
    IrVal umin_64_args[2] = {tid, i32c(64)};
    IrVal umin_64 = ir_dxop(m, DXOP_UMin, IR_I32, umin_64_args, 2);
    IrVal umin_128_args[2] = {umin_64, i32c(128)};
    CHECK(ir_dxop(m, DXOP_UMin, IR_I32, umin_128_args, 2) == umin_64);
    IrVal clamp_sel = ir_select(m, ir_icmp(m, IR_ICMP_ULT, tid, i32c(64)), tid, i32c(64));
    CHECK(clamp_sel == umin_64);
    // f32 properties and bitwise is_nan fold.
    IrVal uf = ir_cast(m, IR_UITOFP, IR_F32, tid);
    u32 ufp = ir_f32_props(m, uf);
    CHECK((ufp & (IR_F32_NEVER_NAN | IR_F32_NEVER_INF | IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO)) ==
          (IR_F32_NEVER_NAN | IR_F32_NEVER_INF | IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO));
    IrVal neg0_f = ir_const_f32(m, 0x80000000u);
    CHECK((ir_f32_props(m, neg0_f) & IR_F32_NEVER_NEG_ZERO) == 0);
    IrVal pos_f = ir_const_f32(m, 0x3F800000u);
    CHECK((ir_f32_props(m, pos_f) &
           (IR_F32_NEVER_NAN | IR_F32_NEVER_INF | IR_F32_NONNEG | IR_F32_NEVER_ZERO)) ==
          (IR_F32_NEVER_NAN | IR_F32_NEVER_INF | IR_F32_NONNEG | IR_F32_NEVER_ZERO));
    // A nonzero finite denominator is not a bound on the magnitude of the result.
    // tid=0: FLT_MAX / 0.25 overflows; multiplying this infinity by 0 must still allow NaN.
    IrVal denom_args[] = {uf, ir_const_f32(m, 0x3e800000u)};
    IrVal denom = ir_dxop(m, DXOP_FMax, IR_F32, denom_args, 2);
    IrVal quotient = ir_binop(m, IR_FDIV, ir_const_f32(m, 0x7f7fffffu), denom);
    CHECK(!(ir_f32_props(m, quotient) & IR_F32_NEVER_INF));
    IrVal prod = ir_binop(m, IR_FMUL, quotient, uf);
    CHECK(!(ir_f32_props(m, prod) & IR_F32_NEVER_NAN));
    // With DAZ, a positive binary32 subnormal divided by 0 is 0/0.
    IrVal tiny_quotient = ir_binop(m, IR_FDIV, ir_const_f32(m, 1u), uf);
    CHECK(!(ir_f32_props(m, tiny_quotient) & IR_F32_NEVER_NAN));
    IrVal abs_uf_bits = ir_binop(m, IR_AND, ir_cast(m, IR_BITCAST, IR_I32, uf), i32c(0x7FFFFFFFu));
    CHECK(ir_icmp(m, IR_ICMP_UGT, abs_uf_bits, i32c(0x7F800000u)) == ir_const_bool(m, false));
    ir_ret(m);
}

// The select that settles which zero a maximum gives goes where no use can tell, and stays where one can.
static void test_zero_signs() {
    IrModule* m = g_m;
    enum { COMPARED, LEGACY_FACTOR, ADDED_TO_ONE, STORED, DIVISOR, FACTOR, MIXED, OTHER_GUARDED, USES };
    for (u32 use = 0; use < USES; use++) {
        ir_reset(m);
        IrBlock entry = ir_block(m);
        ir_seal(m, entry);
        ir_set_block(m, entry);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal zero = ir_const_f32(m, 0), one = ir_const_f32(m, 0x3F800000u);
        IrVal bits[3], f[3];
        for (u32 i = 0; i < 3; i++) {
            bits[i] = ir_load(m, lds, ir_const_i32(m, i));
            f[i] = ir_cast(m, IR_BITCAST, IR_F32, bits[i]);
        }
        IrVal either =
            ir_binop(m, IR_AND, ir_binop(m, IR_OR, bits[0], bits[1]), ir_const_i32(m, 0x7FFFFFFFu));
        IrVal both = ir_cast(m, IR_BITCAST, IR_F32, ir_binop(m, IR_AND, bits[0], bits[1]));
        IrVal max = ir_select(m, ir_icmp(m, IR_ICMP_EQ, either, ir_const_i32(m, 0)), both,
                              ir_dxop(m, DXOP_FMax, IR_F32, f, 2));
        IrVal product = ir_binop(m, IR_FMUL, max, f[2]), r = max;
        if (use == COMPARED)
            r = ir_select(m, ir_fcmp(m, IR_FCMP_OLT, max, one), one, f[2]);
        else if (use == LEGACY_FACTOR || use == MIXED) {
            r = ir_select(
                m,
                ir_binop(m, IR_OR, ir_fcmp(m, IR_FCMP_OEQ, max, zero), ir_fcmp(m, IR_FCMP_OEQ, f[2], zero)),
                zero, product);
            if (use == MIXED)
                ir_store(m, lds, ir_const_i32(m, 0), ir_cast(m, IR_BITCAST, IR_I32, product));
        } else if (use == OTHER_GUARDED)
            r = ir_select(m, ir_fcmp(m, IR_FCMP_OEQ, f[2], zero), zero, product);
        else if (use == ADDED_TO_ONE)
            r = ir_binop(m, IR_FADD, max, one);
        else if (use == DIVISOR)
            r = ir_binop(m, IR_FDIV, one, max);
        else if (use == FACTOR)
            r = product;
        ir_store(m, lds, ir_const_i32(m, 3), ir_cast(m, IR_BITCAST, IR_I32, r));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        bool settled = false;
        for (IrBlock b = 0; b < ir_block_count(m); b++) {
            for (u32 i = 0; i < ir_inst_count(m, b); i++) {
                IrInstView in = ir_inst(m, b, i);
                settled |= in.opcode == IR_OP_ICMP;
            }
        }
        CHECK(settled == (use >= STORED));
    }
}

static void test_f32_abs_bound() {
    IrModule* m = g_m;
    ir_reset(m);
    IrBlock entry = ir_block(m);
    ir_seal(m, entry);
    ir_set_block(m, entry);
    IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
    IrVal l0 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 0)));
    IrVal l1 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 1)));
    IrVal l2 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 2)));
    IrVal s0 = ir_dxop(m, DXOP_Saturate, IR_F32, &l0, 1);
    IrVal s1 = ir_dxop(m, DXOP_Saturate, IR_F32, &l1, 1);
    IrVal s2 = ir_dxop(m, DXOP_Saturate, IR_F32, &l2, 1);
    IrVal prod_sat = ir_binop(m, IR_FMUL, s0, s1);
    IrVal sin_sat = ir_dxop(m, DXOP_Sin, IR_F32, &s2, 1);
    IrVal sum_sat = ir_binop(m, IR_FADD, prod_sat, sin_sat);
    constexpr u32 k_fin = IR_F32_NEVER_NAN | IR_F32_NEVER_INF;
    CHECK((ir_f32_props(m, sum_sat) & k_fin) == k_fin);

    // sin(unknown load) is bounded when non-NaN, but sin(Inf) is NaN so it must not gain NEVER_NAN.
    IrVal sin_unk = ir_dxop(m, DXOP_Sin, IR_F32, &l2, 1);
    IrVal sum_unk = ir_binop(m, IR_FADD, prod_sat, sin_unk);
    CHECK((ir_f32_props(m, sum_unk) & IR_F32_NEVER_INF) != 0);
    CHECK((ir_f32_props(m, sum_unk) & IR_F32_NEVER_NAN) == 0);

    IrVal prod_unk = ir_binop(m, IR_FMUL, s0, l1);
    CHECK((ir_f32_props(m, prod_unk) & IR_F32_NEVER_INF) == 0);

    IrVal big = ir_const_f32(m, 0x7F61B268u); // ~3.0e38f
    IrVal over = ir_binop(m, IR_FADD, ir_binop(m, IR_FMUL, s0, big), big);
    CHECK((ir_f32_props(m, over) & IR_F32_NEVER_INF) == 0);
    ir_ret(m);
}

static void test_legacy_guard_unseen_zero() {
    IrModule* m = g_m;
    auto count_ops = [&](u32* fcmps, u32* selects) {
        *fcmps = *selects = 0;
        for (IrBlock b = 0; b < ir_block_count(m); b++) {
            for (u32 i = 0; i < ir_inst_count(m, b); i++) {
                IrInstView in = ir_inst(m, b, i);
                if (in.opcode == IR_OP_FCMP)
                    (*fcmps)++;
                if (in.opcode == IR_OP_SELECT)
                    (*selects)++;
            }
        }
    };
    auto build_case = [&](bool b_sat, u32 use) {
        ir_reset(m);
        IrBlock entry = ir_block(m);
        ir_seal(m, entry);
        ir_set_block(m, entry);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal l0 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 0)));
        IrVal l1 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 1)));
        IrVal u2 = ir_cast(m, IR_UITOFP, IR_F32, ir_load(m, lds, ir_const_i32(m, 2)));
        IrVal a = ir_dxop(m, DXOP_Saturate, IR_F32, &l0, 1);
        IrVal b = b_sat ? ir_dxop(m, DXOP_Saturate, IR_F32, &l1, 1) : l1;
        IrVal zero = ir_const_f32(m, 0), one = ir_const_f32(m, 0x3F800000u);
        IrVal cond = ir_binop(m, IR_OR, ir_fcmp(m, IR_FCMP_OEQ, a, zero), ir_fcmp(m, IR_FCMP_OEQ, b, zero));
        IrVal prod = ir_binop(m, IR_FMUL, a, b);
        IrVal sel = ir_select(m, cond, zero, prod);
        IrVal out = sel;
        if (use == 0) // only fcmp observes result: zero sign unseen
            out = ir_select(m, ir_fcmp(m, IR_FCMP_OLT, sel, one), one, l0);
        else if (use == 1) // added to NEVER_NEG_ZERO (uitofp): zero sign unseen
            out = ir_binop(m, IR_FADD, sel, u2);
        // use == 2: stored raw: zero sign visible
        ir_store(m, lds, ir_const_i32(m, 3), ir_cast(m, IR_BITCAST, IR_I32, out));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
    };
    u32 fcmps = 0, selects = 0;
    // One finite factor, zero sign unseen via fcmp: 1 guard fcmp oeq remains (plus the OLT).
    build_case(false, 0);
    count_ops(&fcmps, &selects);
    CHECK(fcmps == 2 && selects == 2);
    // One finite factor, stored raw: guard stays (compacted to single FMin(FAbs(a), FAbs(b)) == 0).
    build_case(false, 2);
    count_ops(&fcmps, &selects);
    CHECK(fcmps == 1 && selects == 1);
    // Both finite factors, zero sign unseen via fcmp: guard select and both oeq fcmps removed.
    build_case(true, 0);
    count_ops(&fcmps, &selects);
    CHECK(fcmps == 1 && selects == 1);
    // Added to dynamic NEVER_NEG_ZERO (uitofp): treated as unseen, both finite -> guard removed.
    build_case(true, 1);
    count_ops(&fcmps, &selects);
    CHECK(fcmps == 0 && selects == 0);
    // One finite factor, added to uitofp: only 1 guard fcmp remains.
    build_case(false, 1);
    count_ops(&fcmps, &selects);
    CHECK(fcmps == 1 && selects == 1);

    // Soundness regression 1: negative subnormal constant flushes to -0.0 under FTZ, so it must NOT
    // hide zero-sign of a mul_legacy added to it.
    {
        ir_reset(m);
        IrBlock entry = ir_block(m);
        ir_seal(m, entry);
        ir_set_block(m, entry);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal l0 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 0)));
        IrVal a = ir_dxop(m, DXOP_Saturate, IR_F32, &l0, 1);
        IrVal zero = ir_const_f32(m, 0), neg_half = ir_const_f32(m, 0xBF000000u);
        IrVal sel = ir_select(m, ir_fcmp(m, IR_FCMP_OEQ, a, zero), zero, ir_binop(m, IR_FMUL, a, neg_half));
        IrVal neg_sub = ir_const_f32(m, 0x80000001u); // -1.4e-45 (flushes to -0.0 under FTZ)
        IrVal out = ir_binop(m, IR_FADD, sel, neg_sub);
        ir_store(m, lds, ir_const_i32(m, 3), ir_cast(m, IR_BITCAST, IR_I32, out));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        count_ops(&fcmps, &selects);
        CHECK(fcmps == 1 && selects == 1);
        CHECK(!ir_f32_hides_neg_zero(m, neg_sub));
    }

    // Soundness regression 2: two guarded mul_legacy results added together and observed must NOT
    // treat each other as hiding -0.0 simultaneously (or (-0)+(-0) would become -0 instead of +0).
    {
        ir_reset(m);
        IrBlock entry = ir_block(m);
        ir_seal(m, entry);
        ir_set_block(m, entry);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal l0 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 0)));
        IrVal l1 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 1)));
        IrVal zero = ir_const_f32(m, 0), neg_half = ir_const_f32(m, 0xBF000000u);
        IrVal s0 = ir_select(m, ir_fcmp(m, IR_FCMP_OEQ, l0, zero), zero, ir_binop(m, IR_FMUL, l0, neg_half));
        IrVal s1 = ir_select(m, ir_fcmp(m, IR_FCMP_OEQ, l1, zero), zero, ir_binop(m, IR_FMUL, l1, neg_half));
        IrVal out = ir_binop(m, IR_FADD, s0, s1);
        ir_store(m, lds, ir_const_i32(m, 3), ir_cast(m, IR_BITCAST, IR_I32, out));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        count_ops(&fcmps, &selects);
        CHECK(fcmps == 2 && selects == 2);
    }

    // Normal finite non-zero factor (e.g. 0.5) * unknown factor: guard removed when zero-sign unseen
    // (including when squared or subtracted by a normal constant), kept when stored raw.
    for (u32 mode = 0; mode < 3; mode++) {
        ir_reset(m);
        IrBlock entry = ir_block(m);
        ir_seal(m, entry);
        ir_set_block(m, entry);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal x = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 0)));
        IrVal zero = ir_const_f32(m, 0), k = ir_const_f32(m, 0xBF000000u); // -0.5 (normal finite non-zero)
        IrVal sel = ir_select(m, ir_fcmp(m, IR_FCMP_OEQ, x, zero), zero, ir_binop(m, IR_FMUL, x, k));
        IrVal out = sel;
        if (mode == 0)
            out = ir_binop(m, IR_FMUL, sel, sel); // squaring hides zero sign
        else if (mode == 1)
            out = ir_binop(m, IR_FSUB, sel, ir_const_f32(m, 0x3F800000u)); // sel - 1.0 hides zero sign
        ir_store(m, lds, ir_const_i32(m, 3), ir_cast(m, IR_BITCAST, IR_I32, out));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        count_ops(&fcmps, &selects);
        CHECK(fcmps == (mode == 2 ? 1u : 0u) && selects == (mode == 2 ? 1u : 0u));
    }

    // Clamped unknown value FMin(FMax(x, 1e-4), 1.0) is proven normal finite non-zero.
    {
        ir_reset(m);
        IrBlock entry = ir_block(m);
        ir_seal(m, entry);
        ir_set_block(m, entry);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal x = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, ir_const_i32(m, 0)));
        IrVal mx_args[] = {x, ir_const_f32(m, 0x38D1B717u)}; // 1e-4f
        IrVal mx = ir_dxop(m, DXOP_FMax, IR_F32, mx_args, 2);
        IrVal mn_args[] = {mx, ir_const_f32(m, 0x3F800000u)}; // 1.0f
        IrVal clamped = ir_dxop(m, DXOP_FMin, IR_F32, mn_args, 2);
        CHECK((ir_f32_props(m, clamped) & IR_F32_NORMAL_NZ) != 0);
        IrVal inv = ir_binop(m, IR_FDIV, ir_const_f32(m, 0x3F800000u), mx);
        CHECK((ir_f32_props(m, inv) & (IR_F32_NEVER_NAN | IR_F32_NEVER_INF)) ==
              (IR_F32_NEVER_NAN | IR_F32_NEVER_INF));
        ir_ret(m);
    }
}

static void test_random_programs() {
    IrModule* m = g_m;
    Rng r = {0x5EED1234ABCDull};
    u32 mismatches = 0, programs = 0;
    u64 insts_before = 0, insts_after = 0;
    for (u32 iter = 0; iter < 400 && mismatches < 3; iter++) {
        Program& p = g_program;
        p.expr_count = 0;
        p.stmt_count = 0;
        p.root = gen_list(p, r, 0, 2 + r.below(10));
        build_program(m, p);
        insts_before += count_insts(m);
        char error[256];
        if (!ir_verify(m, error, sizeof error)) {
            printf("FAIL random program %u does not verify before ir_optimize: %s\n", iter, error);
            g_failures++;
            mismatches++;
            continue;
        }
        ir_optimize(m);
        insts_after += count_insts(m);
        if (!ir_verify(m, error, sizeof error)) {
            printf("FAIL random program %u does not verify after ir_optimize: %s\n", iter, error);
            g_failures++;
            mismatches++;
            continue;
        }
        programs++;
        for (u32 run = 0; run < 4; run++) {
            u32 inputs[3] = {r.below(0x10000), r.below(4), run == 0 ? 0 : r.below(0x10000)};
            memcpy(g_ref.inputs, inputs, sizeof inputs);
            ref_program(p, g_ref);
            interp_program(m, g_interp, inputs);
            bool same = !g_interp.failed && g_interp.store_count == g_ref.store_count;
            for (u32 i = 0; same && i < g_ref.store_count && i < ARRAY_COUNT(g_ref.stores); i++)
                same = g_interp.stores[i][0] == g_ref.stores[i][0] &&
                       g_interp.stores[i][1] == g_ref.stores[i][1];
            for (u32 i = 0; same && i < VAR_COUNT; i++)
                same = g_interp.out[i] == g_ref.vars[i];
            if (!same) {
                printf("FAIL random program %u run %u: optimized IR disagrees with the source%s\n", iter, run,
                       g_interp.failed ? " (interpreter failed)" : "");
                for (u32 i = 0; i < VAR_COUNT; i++)
                    printf("  var %u: source 0x%08X ir 0x%08X\n", i, g_ref.vars[i], g_interp.out[i]);
                Text t;
                ir_dump(m, &t);
                if (t.data && t.length < 20000)
                    printf("%s", t.data);
                t.release();
                g_failures++;
                mismatches++;
                break;
            }
        }
    }
    printf("  shader IR: %u random programs match their source (%llu instructions built, %llu after "
           "ir_optimize)\n",
           programs, (unsigned long long)insts_before, (unsigned long long)insts_after);
}

// --- loop-invariant code motion ----------------------------------------------------------------------------

// Marks the blocks of every natural loop (a back edge's target dominates its source) in `in_loop` and, for
// blocks of the loop headed by `header`, in `in_header_loop` too (either may be null).
static void mark_loops(IrModule* m, IrBlock header, u8* in_loop, u8* in_header_loop) {
    u32 n = ir_block_count(m);
    static u8 body[4096];
    static IrBlock stack[4096];
    for (IrBlock h = 0; h < n; h++) {
        memset(body, 0, n);
        body[h] = 1;
        u32 top = 0;
        bool loop = false;
        for (IrBlock b = 0; b < n; b++) {
            IrInstView t = ir_inst(m, b, ir_inst_count(m, b) - 1);
            for (u32 s = 0; s < t.block_count; s++) {
                if (t.blocks[s] != h || !ir_dominates(m, h, b))
                    continue;
                loop = true;
                if (!body[b]) {
                    body[b] = 1;
                    stack[top++] = b;
                }
            }
        }
        if (!loop)
            continue;
        while (top) {
            IrBlock b = stack[--top];
            for (IrBlock p = 0; p < n; p++) {
                IrInstView t = ir_inst(m, p, ir_inst_count(m, p) - 1);
                for (u32 s = 0; s < t.block_count; s++)
                    if (t.blocks[s] == b && !body[p]) {
                        body[p] = 1;
                        stack[top++] = p;
                    }
            }
        }
        for (IrBlock b = 0; b < n; b++) {
            if (in_loop)
                in_loop[b] |= body[b];
            if (in_header_loop && h == header)
                in_header_loop[b] |= body[b];
        }
    }
}

// The block of the first instruction with `opcode` and `sub` (binops, casts) or `aux` (dx.op calls), or
// IR_NO_BLOCK.
static IrBlock block_of(IrModule* m, IrOpcode opcode, u32 sub_or_aux) {
    for (IrBlock b = 0; b < ir_block_count(m); b++)
        for (u32 i = 0; i < ir_inst_count(m, b); i++) {
            IrInstView in = ir_inst(m, b, i);
            if (in.opcode == opcode && (opcode == IR_OP_DXOP ? in.aux : in.sub) == sub_or_aux)
                return b;
        }
    return IR_NO_BLOCK;
}

// Whether `v` is the result of a binop `op`.
static bool defined_by_binop(IrModule* m, IrVal v, IrBinOp op) {
    for (IrBlock b = 0; b < ir_block_count(m); b++)
        for (u32 i = 0; i < ir_inst_count(m, b); i++) {
            IrInstView in = ir_inst(m, b, i);
            if (in.value == v)
                return in.opcode == IR_OP_BINOP && in.sub == op;
        }
    return false;
}

static u32 count_binop(IrModule* m, IrBinOp op) {
    u32 n = 0;
    for (IrBlock b = 0; b < ir_block_count(m); b++)
        for (u32 i = 0; i < ir_inst_count(m, b); i++)
            n += ir_inst(m, b, i).opcode == IR_OP_BINOP && ir_inst(m, b, i).sub == op;
    return n;
}

// A loop that counts `counter` from 0 while it is below `trips`: makes the header (sealed by loop_end), the
// body (left current) and the exit; the caller fills the body, then calls loop_end.
struct TestLoop {
    IrBlock header, body, exit;
    IrVar counter;
};

static TestLoop loop_begin(IrModule* m, u32 trips) {
    TestLoop l;
    l.counter = ir_var(m, IR_I32);
    ir_var_write(m, l.counter, i32c(0));
    l.header = ir_block(m);
    l.body = ir_block(m);
    l.exit = ir_block(m);
    ir_br(m, l.header);
    ir_set_block(m, l.header);
    ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, ir_var_read(m, l.counter), i32c(trips)), l.body, l.exit);
    ir_seal(m, l.body);
    ir_set_block(m, l.body);
    return l;
}

// Ends the body where the builder is: counter + 1, back to the header; continues in the exit.
static void loop_end(IrModule* m, const TestLoop& l) {
    ir_var_write(m, l.counter, ir_binop(m, IR_ADD, ir_var_read(m, l.counter), i32c(1)));
    ir_br(m, l.header);
    ir_seal(m, l.header);
    ir_seal(m, l.exit);
    ir_set_block(m, l.exit);
}

// Carry independent accumulators through a loop. A float invariant is worth
// keeping in a register in the small loop, but not across the wide backedge.
static void test_loop_pressure() {
    IrModule* m = g_m;
    struct Case {
        u32 width, adds;
        bool keep_float;
    };
    for (Case c : {Case{2, 0, false}, Case{40, 0, true}, Case{40, 10, false}, Case{80, 10, true}}) {
        u32 width = c.width;
        begin(m);
        IrArray out = ir_array(m, IR_ARRAY_LOCAL, 83);
        IrVal x = thread_id(m, 0), y = thread_id(m, 1);
        IrVal base = ir_binop(m, IR_AND, x, i32c(0xffff));
        IrVar accum[80];
        for (u32 i = 0; i < width; ++i) {
            accum[i] = ir_var(m, IR_I32);
            ir_var_write(m, accum[i], i32c(i));
        }
        TestLoop loop = loop_begin(m, 10);
        IrVal product = ir_binop(m, IR_FMUL, ir_cast(m, IR_BITCAST, IR_F32, x),
                                 ir_cast(m, IR_BITCAST, IR_F32, y));
        // A chain of invariant arithmetic costs more to repeat than a single
        // multiply. At intermediate pressure it should leave the loop intact.
        for (u32 i = 0; i < c.adds; ++i)
            product = ir_binop(m, IR_FADD, product, ir_cast(m, IR_BITCAST, IR_F32, y));
        IrVal bits = ir_cast(m, IR_BITCAST, IR_I32, product);
        ir_store(m, out, i32c(80), ir_binop(m, IR_ADD, base, i32c(4095)));
        ir_store(m, out, i32c(81), ir_binop(m, IR_ADD, base, i32c(4096)));
        ir_store(m, out, i32c(82), ir_binop(m, IR_ADD, x, i32c(4094)));
        for (u32 i = 0; i < width; ++i)
            ir_var_write(m, accum[i], ir_binop(m, IR_XOR, bits, ir_var_read(m, accum[i])));
        loop_end(m, loop);
        for (u32 i = 0; i < width; ++i)
            ir_store(m, out, i32c(i), ir_var_read(m, accum[i]));
        ir_ret(m);
        ir_optimize(m);
        CHECK(verifies(m));
        u8 in_loop[4096] = {};
        mark_loops(m, IR_NO_BLOCK, in_loop, nullptr);
        IrBlock mul = block_of(m, IR_OP_BINOP, IR_FMUL);
        CHECK(mul != IR_NO_BLOCK && bool(in_loop[mul]) == c.keep_float);
        if (c.adds) {
            IrBlock add = block_of(m, IR_OP_BINOP, IR_FADD);
            CHECK(add != IR_NO_BLOCK && bool(in_loop[add]) == c.keep_float);
        }
        u32 offsets = 0;
        for (IrBlock b = 0; b < ir_block_count(m); ++b)
            for (u32 j = 0; j < ir_inst_count(m, b); ++j) {
                IrInstView in = ir_inst(m, b, j);
                u64 k;
                if (in.opcode == IR_OP_BINOP && in.sub == IR_ADD && ir_const_value(m, in.args[1], &k) &&
                    k >= 4094 && k <= 4096) {
                    CHECK(bool(in_loop[b]) == (width >= 40 && k == 4095));
                    ++offsets;
                }
            }
        CHECK(offsets == 3);
    }
}

static void test_loop_invariants() {
    IrModule* m = g_m;
    static u8 in_loop[4096];

    // What moves out of a loop and what stays. The loop stores to `mem` and reads it; it also reads a host
    // filled buffer both as invariant memory and as ordinary memory.
    begin(m);
    IrArray mem = ir_array(m, IR_ARRAY_LOCAL, 8);
    IrVal x = thread_id(m, 0), y = thread_id(m, 1);
    u32 bind[4] = {0, 0, 101, 0};
    IrVal bargs[3] = {ir_const_struct(m, IR_RESBIND, bind, 4), i32c(0), ir_const_bool(m, false)};
    IrVal handle = ir_dxop(m, DXOP_CreateHandleFromBinding, IR_VOID, bargs, 3);
    TestLoop l = loop_begin(m, 10);
    IrVal i = ir_var_read(m, l.counter);
    IrVal inv = ir_binop(m, IR_ADD, ir_binop(m, IR_MUL, x, i32c(7)), i32c(3)); // moves
    IrVal at = ir_binop(m, IR_SHL, x, i32c(2));
    IrVal shadow_args[5] = {handle, at, ir_undef(m, IR_I32), i32c(1), i32c(4)};
    IrVal shadow =
        ir_extract(m, ir_dxop_invariant(m, DXOP_RawBufferLoad, IR_I32, shadow_args, 5), 0); // moves
    IrVal ordinary_args[5] = {handle, ir_binop(m, IR_ADD, at, i32c(64)), ir_undef(m, IR_I32), i32c(1),
                              i32c(4)};
    IrVal ordinary = ir_extract(m, ir_dxop(m, DXOP_RawBufferLoad, IR_I32, ordinary_args, 5), 0); // stays
    IrVal loaded = ir_load(m, mem, y);                    // stays: memory
    IrVal quotient = ir_binop(m, IR_UDIV, i32c(1000), y); // stays: may fault
    IrVal lanes_arg = ir_icmp(m, IR_ICMP_EQ, x, i32c(5));
    IrVal lanes = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &lanes_arg, 1); // stays: sees the running lanes
    IrVal sum = ir_binop(m, IR_ADD, ir_binop(m, IR_ADD, inv, shadow), ir_binop(m, IR_ADD, ordinary, loaded));
    sum = ir_binop(m, IR_ADD, sum, ir_binop(m, IR_ADD, quotient, ir_cast(m, IR_ZEXT, IR_I32, lanes)));
    ir_store(m, mem, i, sum);
    loop_end(m, l);
    // After the loop, the same arithmetic again: numbered onto the moved copy.
    ir_store(m, mem, i32c(7), ir_binop(m, IR_ADD, ir_binop(m, IR_MUL, x, i32c(7)), i32c(3)));
    ir_ret(m);
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    memset(in_loop, 0, sizeof in_loop);
    mark_loops(m, IR_NO_BLOCK, in_loop, nullptr);
    IrBlock mul = block_of(m, IR_OP_BINOP, IR_MUL), div = block_of(m, IR_OP_BINOP, IR_UDIV);
    IrBlock load = block_of(m, IR_OP_LOAD, 0), wave = block_of(m, IR_OP_DXOP, DXOP_WaveAnyTrue);
    CHECK(mul != IR_NO_BLOCK && !in_loop[mul]);
    CHECK(count_binop(m, IR_MUL) == 1);
    CHECK(div != IR_NO_BLOCK && in_loop[div]);
    CHECK(load != IR_NO_BLOCK && in_loop[load]);
    CHECK(wave != IR_NO_BLOCK && in_loop[wave]);
    // The reads (args: opcode, handle, offset, ...): the ordinary one's offset is an add of 64, the invariant
    // one's the shift itself.
    u32 invariant_reads_out = 0, ordinary_reads_in = 0;
    for (IrBlock b = 0; b < ir_block_count(m); b++)
        for (u32 k = 0; k < ir_inst_count(m, b); k++) {
            IrInstView in = ir_inst(m, b, k);
            if (in.opcode != IR_OP_DXOP || in.aux != DXOP_RawBufferLoad)
                continue;
            bool ordinary_read = defined_by_binop(m, in.args[2], IR_ADD);
            invariant_reads_out += !ordinary_read && !in_loop[b];
            ordinary_reads_in += ordinary_read && in_loop[b];
        }
    CHECK(invariant_reads_out == 1 && ordinary_reads_in == 1);

    // Nested loops, the inner one with a second exit leaving both: arithmetic invariant in both leaves both,
    // arithmetic of the outer counter leaves only the inner loop, and the division (guarded by y != 0 in the
    // body) stays where it is: moved out, it would divide by zero where y is 0 (the interpreter fails then).
    begin(m);
    mem = ir_array(m, IR_ARRAY_LOCAL, 8);
    x = thread_id(m, 0);
    y = thread_id(m, 1);
    TestLoop outer = loop_begin(m, 4);
    IrVal j = ir_var_read(m, outer.counter);
    IrBlock out_of_both = ir_block(m);
    TestLoop inner = loop_begin(m, 6);
    IrVal ii = ir_var_read(m, inner.counter);
    IrVal both = ir_binop(m, IR_MUL, x, i32c(5));                               // leaves both loops
    IrVal outer_only = ir_binop(m, IR_ADD, ir_binop(m, IR_SHL, j, i32c(3)), x); // leaves the inner loop
    IrVar q = ir_var(m, IR_I32);
    ir_var_write(m, q, i32c(0));
    IrBlock divide = ir_block(m), joined = ir_block(m);
    ir_cbr(m, ir_icmp(m, IR_ICMP_NE, y, i32c(0)), divide, joined);
    ir_seal(m, divide);
    ir_set_block(m, divide);
    ir_var_write(m, q, ir_binop(m, IR_UDIV, i32c(1000), y));
    ir_br(m, joined);
    ir_seal(m, joined);
    ir_set_block(m, joined);
    IrVal v = ir_binop(m, IR_ADD, ir_binop(m, IR_ADD, both, outer_only),
                       ir_binop(m, IR_ADD, ir_var_read(m, q), ii));
    ir_store(m, mem, ii, v);
    IrBlock next = ir_block(m);
    ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, v, i32c(1077)), out_of_both, next); // the second exit
    ir_seal(m, next);
    ir_set_block(m, next);
    loop_end(m, inner);
    loop_end(m, outer);
    ir_br(m, out_of_both);
    ir_seal(m, out_of_both);
    ir_set_block(m, out_of_both);
    ir_ret(m);
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    memset(in_loop, 0, sizeof in_loop);
    static u8 in_outer[4096], in_inner[4096];
    memset(in_outer, 0, sizeof in_outer);
    memset(in_inner, 0, sizeof in_inner);
    // Headers after optimization: the inner one holds the inner counter's phi (the second phi block).
    IrBlock headers[2] = {IR_NO_BLOCK, IR_NO_BLOCK};
    u32 found = 0;
    for (IrBlock b = 0; b < ir_block_count(m) && found < 2; b++)
        if (ir_inst_count(m, b) && ir_inst(m, b, 0).opcode == IR_OP_PHI)
            headers[found++] = b;
    CHECK(found == 2);
    if (found == 2) {
        mark_loops(m, headers[0], in_loop, in_outer);
        mark_loops(m, headers[1], nullptr, in_inner);
        IrBlock b_both = block_of(m, IR_OP_BINOP, IR_MUL), b_outer = block_of(m, IR_OP_BINOP, IR_SHL);
        IrBlock b_div = block_of(m, IR_OP_BINOP, IR_UDIV);
        CHECK(b_both != IR_NO_BLOCK && !in_loop[b_both]);
        CHECK(b_outer != IR_NO_BLOCK && in_outer[b_outer] && !in_inner[b_outer]);
        CHECK(b_div != IR_NO_BLOCK && in_inner[b_div]);
    }
    for (u32 run = 0; run < 3; run++) {
        u32 xs = run == 2 ? 155 : 3 + run * 40, ys = run == 0 ? 0 : 7; // run 2 leaves at j 0, k 5
        u32 inputs[3] = {xs, ys, 0};
        InterpState& st = g_interp;
        interp_program(m, st, inputs);
        // The reference: the same loops in C.
        u32 expect[64][2], n = 0;
        bool left = false;
        for (u32 jj = 0; jj < 4 && !left; jj++)
            for (u32 k = 0; k < 6 && !left; k++) {
                u32 value = xs * 5 + (jj << 3) + xs + (ys ? 1000 / ys : 0) + k;
                expect[n][0] = k;
                expect[n][1] = value;
                n++;
                left = value == 1077;
            }
        bool same = !st.failed && st.store_count == n;
        for (u32 k = 0; same && k < n; k++)
            same = st.stores[k][0] == expect[k][0] && st.stores[k][1] == expect[k][1];
        CHECK(same);
    }

    // An irreducible cycle (two blocks branching to each other, both entered from outside): no header
    // dominates the other block, so it is no loop and its arithmetic stays inside.
    begin(m);
    mem = ir_array(m, IR_ARRAY_LOCAL, 8);
    x = thread_id(m, 0);
    y = thread_id(m, 1);
    {
        IrVar n_var = ir_var(m, IR_I32);
        ir_var_write(m, n_var, i32c(0));
        IrBlock a = ir_block(m), b = ir_block(m), out = ir_block(m), a_next = ir_block(m),
                b_next = ir_block(m);
        ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, x, i32c(4)), a, b);
        ir_set_block(m, a);
        IrVal na = ir_binop(m, IR_ADD, ir_var_read(m, n_var), i32c(1));
        ir_var_write(m, n_var, na);
        ir_store(m, mem, i32c(0), ir_binop(m, IR_MUL, y, i32c(9))); // invariant, but stays
        ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, na, i32c(5)), a_next, out);
        ir_seal(m, a_next);
        ir_set_block(m, a_next);
        ir_br(m, b);
        ir_set_block(m, b);
        IrVal nb = ir_binop(m, IR_ADD, ir_var_read(m, n_var), i32c(2));
        ir_var_write(m, n_var, nb);
        ir_store(m, mem, i32c(1), nb);
        ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, nb, i32c(9)), b_next, out);
        ir_seal(m, b_next);
        ir_set_block(m, b_next);
        ir_br(m, a);
        ir_seal(m, a);
        ir_seal(m, b);
        ir_seal(m, out);
        ir_set_block(m, out);
        ir_ret(m);
    }
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    CHECK(!ir_is_reducible(m));
    IrBlock b_mul = block_of(m, IR_OP_BINOP, IR_MUL);
    CHECK(b_mul != IR_NO_BLOCK && b_mul != 0);
    for (u32 run = 0; run < 2; run++) {
        u32 inputs[3] = {run ? 2u : 9u, 11, 0};
        InterpState& st = g_interp;
        interp_program(m, st, inputs);
        CHECK(!st.failed && st.store_count >= 2);
    }
}

// --- speed
// ----------------------------------------------------------------------------------------------------

// Builds and optimizes one program 20 times (reusing the module, as a worker does) and reports the best
// times. `straight` biases the source toward long blocks of assignments, like translated programs; the
// default mix is branch heavy (hundreds of blocks and phis), a harder case.
static void measure_speed(u32 straight, u64 seed, const char* what) {
    IrModule* m = g_m;
    Program& p = g_program;
    // Grow the random source until it builds to roughly 5000 instructions.
    Rng r = {seed};
    g_straight_percent = straight;
    u32 built = 0;
    for (u32 tries = 0; tries < 400; tries++) {
        p.expr_count = 0;
        p.stmt_count = 0;
        p.root = gen_list(p, r, 0, straight ? 400 : 60);
        build_program(m, p);
        built = count_insts(m);
        if (built >= 4000 && built <= 7000)
            break;
    }
    g_straight_percent = 0;
    LARGE_INTEGER freq, t0, t1, t2;
    QueryPerformanceFrequency(&freq);
    f64 best_build = 1e9, best_opt = 1e9;
    u32 after = 0;
    for (u32 rep = 0; rep < 20; rep++) {
        QueryPerformanceCounter(&t0);
        build_program(m, p);
        QueryPerformanceCounter(&t1);
        ir_optimize(m);
        QueryPerformanceCounter(&t2);
        f64 build_ms = (f64)(t1.QuadPart - t0.QuadPart) * 1000.0 / (f64)freq.QuadPart;
        f64 opt_ms = (f64)(t2.QuadPart - t1.QuadPart) * 1000.0 / (f64)freq.QuadPart;
        if (build_ms < best_build)
            best_build = build_ms;
        if (opt_ms < best_opt)
            best_opt = opt_ms;
        after = count_insts(m);
    }
    CHECK(verifies(m));
    printf("  shader IR (%s): %u instructions in %u blocks built in %.3f ms, optimized in %.3f ms to %u\n",
           what, built, ir_block_count(m), best_build, best_opt, after);
    CHECK(built >= 4000);
    CHECK(best_build + best_opt < 8.0); // the target is well under 2 ms on a fast core; this only catches regressions
}

static void test_pool_release() {
    IrModule* m = g_m;
    auto build = [&]() {
        begin(m);
        IrVal acc = thread_id(m, 0);
        for (u32 i = 1; i <= 8192; i++)
            acc = ir_binop(m, IR_ADD, acc, i32c(i));
        CHECK(acc != IR_NONE);
        IrBlock then_b = ir_block(m), else_b = ir_block(m), join = ir_block(m);
        ir_cbr(m, ir_icmp(m, IR_ICMP_NE, acc, i32c(0)), then_b, else_b);
        ir_seal(m, then_b);
        ir_seal(m, else_b);
        ir_set_block(m, then_b);
        ir_br(m, join);
        ir_set_block(m, else_b);
        ir_br(m, join);
        ir_seal(m, join);
        ir_set_block(m, join);
        ir_ret(m);
    };
    ir_release_pools(m); // both arms start from empty, whatever earlier tests populated
    build();
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    Text before;
    ir_dump(m, &before);
    ir_reset(m); // capacities survive reset: the release below measures exactly what reset retained
    u64 released1 = ir_release_pools(m);
    CHECK(released1 != 0);
    CHECK(ir_release_pools(m) == 0);
    build();
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    Text after;
    ir_dump(m, &after);
    CHECK(before.data && after.data && !strcmp(before.data, after.data));
    u64 released2 = ir_release_pools(m);
    CHECK(released2 == released1);
    printf("IR pool release: identical workload retained %llu bytes across ir_reset, rebuilt released %llu bytes\n",
           (unsigned long long)released1, (unsigned long long)released2);
    before.release();
    after.release();
}

// Large: 100,000 constants and as many distinct additions (both tables well past 64K slots), and a variable
// written in many blocks (the definition map too).
static void build_large_program(IrModule* m) {
    begin(m);
    IrVar v = ir_var(m, IR_I32);
    IrVal tid = thread_id(m, 0);
    ir_var_write(m, v, tid);
    for (u32 i = 1; i <= 100000; i++) {
        IrVal sum = ir_binop(m, IR_ADD, tid, ir_const_i32(m, i * 7));
        if (i % 64 == 0) { // a new block every so often, the variable written there
            IrBlock next = ir_block(m);
            ir_br(m, next);
            ir_seal(m, next);
            ir_set_block(m, next);
        }
        ir_var_write(m, v, ir_binop(m, IR_XOR, ir_var_read(m, v), sum));
    }
    ir_store(m, ir_array(m, IR_ARRAY_GROUPSHARED, 1), ir_const_i32(m, 0), ir_var_read(m, v));
    ir_ret(m);
}

static void build_small_program(IrModule* m) {
    begin(m);
    IrVal tid = thread_id(m, 0);
    IrVal a = ir_binop(m, IR_ADD, tid, ir_const_i32(m, 5));
    IrVal b = ir_binop(m, IR_ADD, tid, ir_const_i32(m, 5)); // numbered into a
    ir_store(m, ir_array(m, IR_ARRAY_GROUPSHARED, 1), ir_const_i32(m, 0), ir_binop(m, IR_MUL, a, b));
    ir_ret(m);
}

// Verifies and optimizes the module built, and dumps it to `t`.
static void optimized_dump(IrModule* m, Text* t) {
    CHECK(verifies(m));
    ir_optimize(m);
    CHECK(verifies(m));
    t->clear();
    ir_dump(m, t);
}

// A module reused after a very large program releases the tables that program grew instead of zeroing them
// for every small one after it (see table_clear); what it builds must not depend on that.
static void test_table_reuse() {
    IrModule* m = g_m;
    ir_release_pools(m);
    Text small_fresh = {}, large_fresh = {}, t = {};
    build_small_program(m);
    optimized_dump(m, &small_fresh);
    build_large_program(m);
    optimized_dump(m, &large_fresh);
    for (u32 round = 0; round < 2; round++) { // grown tables zeroed, then released
        build_small_program(m);
        optimized_dump(m, &t);
        CHECK(t.length == small_fresh.length && !strcmp(t.data, small_fresh.data));
    }
    build_large_program(m); // grown again
    optimized_dump(m, &t);
    CHECK(t.length == large_fresh.length && !strcmp(t.data, large_fresh.data));
    small_fresh.release();
    large_fresh.release();
    t.release();
}

static void test_speed() {
    measure_speed(90, 0x57A1647ull, "straight");
    measure_speed(0, 0xFA57C0DEull, "branchy");
}

static void test_private_lds() {
    // All non-positive controls must retain the shared interlocked operation.
    // 0: isolated; 1: other waves; 2: overlapping affine slot; 3: uniform alias;
    // 4: unknown address; 5/6: true OOB / 32-bit wrap; 7: read before init;
    // 8: cmpxchg observer; 9: duplicate barrier with an intervening uniform store.
    IrModule* m = g_m;
    for (u32 mode = 0; mode <= 10; mode++) {
        begin(m);
        ir_set_wave_lanes(m, 32);
        if (mode != 1)
            ir_set_single_wave_group(m, true); // reset must clear the prior certificate
        IrArray a = ir_array(m, IR_ARRAY_GROUPSHARED, 128);
        IrVal lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
        IrVal i = ir_binop(m, IR_ADD, lane, i32c(mode == 5 ? 120 : mode == 6 ? ~3u : 32));
        IrVal axis = i32c(1);
        IrVal v = mode == 10 ? thread_id(m, 1) : ir_dxop(m, DXOP_GroupId, IR_VOID, &axis, 1);
        IrVal first = mode == 7 ? ir_load(m, a, i) : i32c(0);
        ir_store(m, a, i, v);
        if (mode == 2)
            ir_store(m, a, ir_binop(m, IR_ADD, lane, i32c(40)), i32c(5));
        if (mode == 3)
            ir_store(m, a, i32c(48), i32c(5));
        if (mode == 4)
            ir_store(m, a, v, i32c(5));
        if (mode == 8)
            ir_cmpxchg(m, a, i, i32c(2), i32c(7));
        IrVal arg = i32c(9);
        ir_dxop(m, DXOP_Barrier, IR_VOID, &arg, 1);
        IrVal old = ir_atomic(m, IR_ATOMIC_SMIN, a, i, i32c(9));
        if (mode == 9)
            ir_store(m, a, i32c(126), i32c(11));
        ir_dxop(m, DXOP_Barrier, IR_VOID, &arg, 1);
        IrVal after = ir_load(m, a, i);
        ir_store(m, a, i32c(127), ir_binop(m, IR_XOR, ir_binop(m, IR_XOR, first, old), after));
        ir_ret(m);
        ir_optimize(m);
        CHECK(verifies(m));
        CHECK(count_opcode(m, IR_OP_ATOMIC) == (mode == 0 || mode == 9 ? 0u : 1u));
        u32 fences = 0;
        for (u32 b = 0; b < ir_block_count(m); ++b) {
            for (u32 idx = 0; idx < ir_inst_count(m, b); ++idx) {
                IrInstView op = ir_inst(m, b, idx);
                if (op.opcode == IR_OP_DXOP && op.aux == DXOP_Barrier)
                    ++fences;
            }
        }
        CHECK(fences == (mode == 0 ? 1u : 2u));
    }
    ir_set_wave_lanes(m, 0);
}

// Constant integer loop evaluation must preserve actual exits, simultaneous phis and
// stores. A dynamic bound, dynamic live-in, unbounded cycle or traversal exceeding
// the compile-time budget is never grounds to erase a loop or its runtime watchdog.
static void test_exact_short_loop_folding() {
    enum { EARLY, UNVISITED, SWITCH_EXIT, STORES, DYNAMIC_BOUND, DYNAMIC_PHI, OVER_BUDGET, MULTI_ENTRY };
    IrModule* m = g_m;
    for (u32 kind = EARLY; kind <= MULTI_ENTRY; ++kind) {
        begin(m);
        IrArray mem = ir_array(m, IR_ARRAY_LOCAL, 8);
        IrVal x = thread_id(m, 0), start = i32c(~1u);
        IrVal stop = kind == DYNAMIC_BOUND ? x : i32c(kind == OVER_BUDGET ? 300u : 1u);
        IrVar counter = ir_var(m, IR_I32), a = ir_var(m, IR_I32), b = ir_var(m, IR_I32);
        ir_var_write(m, counter, start);
        ir_var_write(m, a, kind == DYNAMIC_PHI ? x : i32c(3));
        ir_var_write(m, b, i32c(7));
        IrBlock head = ir_block(m), body = ir_block(m), step = ir_block(m), alt = ir_block(m),
                done = ir_block(m);
        // Entry through either the header or body is a genuine irreducible two-entry
        // cycle; the counter and register values differ on the bypass.
        if (kind == MULTI_ENTRY) {
            IrBlock bypass = ir_block(m);
            ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, x, i32c(0)), head, bypass);
            ir_seal(m, bypass);
            ir_set_block(m, bypass);
            ir_var_write(m, counter, i32c(0));
            ir_var_write(m, a, i32c(17));
            ir_br(m, body);
        } else
            ir_br(m, head);
        ir_set_block(m, head);
        if (kind == SWITCH_EXIT) {
            u32 exit_case = 1;
            ir_switch(m, ir_var_read(m, counter), body, &exit_case, &done, 1);
        } else
            ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, ir_var_read(m, counter), stop), done, body);
        ir_seal(m, body);
        ir_set_block(m, body);
        IrVal i = ir_var_read(m, counter), av = ir_var_read(m, a), bv = ir_var_read(m, b);
        // EARLY takes the alternative exit on its third visit. UNVISITED has a
        // statically reachable side-effect path which no actual iteration executes.
        ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, i, i32c(kind == EARLY ? 0u : 999u)), alt, step);
        ir_seal(m, alt);
        ir_set_block(m, alt);
        ir_store(m, mem, i32c(1), ir_binop(m, IR_ADD, av, i32c(100)));
        ir_ret(m);
        ir_seal(m, step);
        ir_set_block(m, step);
        if (kind == STORES)
            ir_store(m, mem, i, av);
        ir_var_write(m, a, bv);
        ir_var_write(m, b, av);
        ir_var_write(m, counter, ir_binop(m, IR_ADD, i, i32c(1)));
        ir_br(m, head);
        ir_seal(m, head);
        ir_seal(m, done);
        ir_set_block(m, done);
        ir_store(m, mem, i32c(2), ir_var_read(m, a));
        ir_store(m, mem, i32c(3), ir_var_read(m, b));
        ir_ret(m);
        CHECK(verifies(m));
        for (u32 phase = 0; phase < 2; ++phase) {
            if (phase) {
                ir_optimize(m);
                CHECK(verifies(m));
                CHECK((count_opcode(m, IR_OP_PHI) == 0) ==
                      (kind == EARLY || kind == UNVISITED || kind == SWITCH_EXIT));
            }
            const u32 inputs_to_try[] = {0, 1, 4, 11};
            for (u32 input : inputs_to_try) {
                u32 inputs[3] = {input, 0, 0}, aa = kind == DYNAMIC_PHI ? input : 3u, bb = 7;
                u32 k = ~1u, limit = kind == DYNAMIC_BOUND ? input : (kind == OVER_BUDGET ? 300u : 1u);
                if (kind == MULTI_ENTRY && input) {
                    aa = 17;
                    k = 0;
                }
                u32 expected[16][2]{}, n = 0;
                bool early = false;
                while (k != limit) {
                    if (k == (kind == EARLY ? 0u : 999u)) {
                        expected[n][0] = 1;
                        expected[n++][1] = aa + 100;
                        early = true;
                        break;
                    }
                    if (kind == STORES) {
                        expected[n][0] = k;
                        expected[n++][1] = aa;
                    }
                    u32 tmp = aa;
                    aa = bb;
                    bb = tmp;
                    ++k;
                }
                if (!early) {
                    expected[n][0] = 2;
                    expected[n++][1] = aa;
                    expected[n][0] = 3;
                    expected[n++][1] = bb;
                }
                interp_program(m, g_interp, inputs);
                bool same = !g_interp.failed && g_interp.store_count == n;
                for (u32 j = 0; same && j < n; ++j)
                    same = g_interp.stores[j][0] == expected[j][0] && g_interp.stores[j][1] == expected[j][1];
                CHECK(same);
            }
        }
    }
}

static void test_wave_bit_demand() {
    enum { ANY, ALL, BOTH, ESCAPE, VARYING, HELPERS, XOR_WORD };
    IrModule* m = g_m;
    for (u32 mode = ANY; mode <= XOR_WORD; ++mode) {
        begin(m);
        ir_set_full_wave_votes(m, mode != HELPERS);
        IrArray out = ir_array(m, IR_ARRAY_LOCAL, 2);
        IrVal x = thread_id(m, 0);
        IrVal mask = mode == VARYING ? thread_id(m, 1) : i32c(0x80000002u);
        IrVal args[] = {x, ir_const_i8(m, mode == XOR_WORD ? 2 : 1)};
        IrVal word = ir_dxop(m, DXOP_WaveActiveBit, IR_I32, args, 2);
        IrVal bits = ir_binop(m, IR_AND, word, mask);
        IrVal p = ir_icmp(m, mode == ALL ? IR_ICMP_EQ : IR_ICMP_NE, bits, i32c(0));
        IrVal q = mode == BOTH ? ir_icmp(m, IR_ICMP_EQ, bits, i32c(0)) : IR_NONE;
        ir_store(m, out, i32c(0), ir_select(m, p, x, i32c(3)));
        if (q || mode == ESCAPE)
            ir_store(m, out, i32c(1), q ? ir_select(m, q, i32c(5), x) : bits);
        ir_ret(m);
        ir_optimize(m);
        CHECK(verifies(m));
        CHECK((block_of(m, IR_OP_DXOP, DXOP_WaveActiveBit) != IR_NO_BLOCK) == (mode >= ESCAPE));
        CHECK((block_of(m, IR_OP_DXOP, DXOP_WaveAnyTrue) != IR_NO_BLOCK) == (mode == ANY || mode == BOTH));
        CHECK((block_of(m, IR_OP_DXOP, DXOP_WaveAllTrue) != IR_NO_BLOCK) == (mode == ALL));
    }
}

static void test_first_lane_broadcast() {
    enum { SIMPLE, MASKED, WIDE, HELPERS, FENCE, BRANCH, OTHER_OP, NONZERO };
    IrModule* m = g_m;
    for (u32 mode = SIMPLE; mode <= NONZERO; ++mode) {
        begin(m);
        ir_set_wave_lanes(m, mode == WIDE ? 64 : 32);
        ir_set_full_wave_votes(m, mode != HELPERS);
        IrArray out = ir_array(m, IR_ARRAY_LOCAL, 1);
        IrVal x = thread_id(m, 0);
        IrVal lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
        IrVal active = ir_icmp(m, IR_ICMP_NE, x, i32c(0));
        IrVal p = mode == MASKED ? active : ir_const_bool(m, true);
        IrVal lo = ir_extract(m, ir_dxop(m, DXOP_WaveActiveBallot, IR_VOID, &p, 1), 0);
        IrVal bit = ir_dxop(m, DXOP_FirstbitLo, IR_I32, &lo, 1);
        IrVal elected = ir_select(m, ir_icmp(m, IR_ICMP_EQ, bit, i32c(~0u)), i32c(0), bit);
        IrVal selected = ir_select(m, ir_icmp(m, IR_ICMP_EQ, lane, elected), x, i32c(mode == NONZERO));
        if (mode == FENCE) {
            IrVal flags = i32c(9);
            ir_dxop(m, DXOP_Barrier, IR_VOID, &flags, 1);
        }
        IrBlock join = IR_NO_BLOCK;
        if (mode == BRANCH) {
            IrBlock arm = ir_block(m);
            join = ir_block(m);
            ir_cbr(m, active, arm, join);
            ir_set_block(m, arm);
            ir_seal(m, arm);
        }
        IrVal args[] = {selected, i32c(mode == OTHER_OP ? 2 : 1)};
        ir_store(m, out, i32c(0), ir_dxop(m, DXOP_WaveActiveBit, IR_I32, args, 2));
        if (mode == BRANCH) {
            ir_br(m, join);
            ir_set_block(m, join);
            ir_seal(m, join);
        }
        ir_ret(m);
        ir_optimize(m);
        CHECK(verifies(m));
        CHECK((block_of(m, IR_OP_DXOP, DXOP_WaveReadLaneFirst) != IR_NO_BLOCK) == (mode == SIMPLE));
        CHECK((block_of(m, IR_OP_DXOP, DXOP_WaveActiveBit) != IR_NO_BLOCK) == (mode != SIMPLE));
    }
    ir_set_wave_lanes(m, 0);
}

// Only a total, register-only arm whose select uses exactly the voted predicate
// can lose its bypass edge. Count the branch; never delete an observable store,
// mismatched previous value, mismatched mask, or lane-sensitive operation.
static void test_exact_wave_skip_folding() {
    enum { PURE, EXCLUDED_HELPERS, STORE, WRONG_OLD, WRONG_MASK, WAVE_READ };
    IrModule* m = g_m;
    for (u32 kind = PURE; kind <= WAVE_READ; ++kind) {
        begin(m);
        if (kind != EXCLUDED_HELPERS)
            ir_set_full_wave_votes(m, true);
        IrArray mem = ir_array(m, IR_ARRAY_LOCAL, 8);
        IrVal x = thread_id(m, 0), old = ir_binop(m, IR_ADD, x, i32c(7));
        IrVal p = ir_icmp(m, IR_ICMP_ULT, x, i32c(11));
        IrVal vote = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &p, 1);
        IrVar reg = ir_var(m, IR_I32);
        ir_var_write(m, reg, old);
        IrBlock arm = ir_block(m), done = ir_block(m);
        ir_cbr(m, vote, arm, done);
        ir_seal(m, arm);
        ir_set_block(m, arm);
        IrVal computed = ir_binop(m, IR_XOR, x, i32c(17));
        if (kind == STORE)
            ir_store(m, mem, i32c(1), computed);
        if (kind == WAVE_READ) {
            IrVal args[] = {computed, i32c(1)};
            computed = ir_dxop(m, DXOP_WaveReadLaneAt, IR_I32, args, 2);
        }
        IrVal pred = kind == WRONG_MASK ? ir_icmp(m, IR_ICMP_ULT, x, i32c(12)) : p;
        ir_var_write(m, reg, ir_select(m, pred, computed, kind == WRONG_OLD ? x : old));
        ir_br(m, done);
        ir_seal(m, done);
        ir_set_block(m, done);
        ir_store(m, mem, i32c(0), ir_var_read(m, reg));
        ir_ret(m);
        CHECK(verifies(m));
        ir_optimize(m);
        CHECK(verifies(m));
        CHECK(count_opcode(m, IR_OP_CBR) == (kind == PURE ? 0u : 1u));
        CHECK(count_opcode(m, IR_OP_STORE) == (kind == STORE ? 2u : 1u));
        if (kind == WAVE_READ)
            CHECK(block_of(m, IR_OP_DXOP, DXOP_WaveReadLaneAt) != IR_NO_BLOCK);
    }
}

static void test_masked_demand() {
    IrModule* m = g_m;
    enum { NESTED, MIXED, CROSS_LANE, OUTSIDE };
    for (u32 mode = NESTED; mode <= OUTSIDE; ++mode) {
        begin(m);
        IrArray mem = ir_array(m, IR_ARRAY_LOCAL, 4);
        IrVal x = thread_id(m, 0), y = thread_id(m, 1);
        IrVal p = ir_icmp(m, IR_ICMP_ULT, x, i32c(8));
        IrVal q = ir_icmp(m, IR_ICMP_NE, y, i32c(0));
        IrVal nested = ir_binop(m, IR_AND, p, q);
        IrVal reg = ir_select(m, mode == OUTSIDE ? nested : p, x, i32c(99));
        IrVal sum = ir_binop(m, IR_ADD, reg, i32c(7));
        if (mode == MIXED)
            ir_store(m, mem, i32c(1), sum);
        if (mode == CROSS_LANE) {
            IrVal args[] = {sum, i32c(12)};
            sum = ir_dxop(m, DXOP_WaveReadLaneAt, IR_I32, args, 2);
        }
        ir_store(m, mem, i32c(0), mode == OUTSIDE ? ir_select(m, p, y, sum) : ir_select(m, nested, sum, y));
        ir_ret(m);
        ir_optimize(m);
        CHECK(verifies(m));
        CHECK(count_opcode(m, IR_OP_SELECT) == (mode == NESTED || mode == OUTSIDE ? 1u : 2u));
        if (mode != CROSS_LANE)
            for (u32 a : {0u, 7u, 8u, 31u})
                for (u32 b : {0u, 1u}) {
                    u32 inputs[] = {a, b, 0};
                    interp_program(m, g_interp, inputs);
                    u32 expected = mode == OUTSIDE ? (a < 8 ? b : 106) : (a < 8 && b ? a + 7 : b);
                    CHECK(!g_interp.failed && g_interp.mem[0] == expected);
                    if (mode == MIXED)
                        CHECK(g_interp.mem[1] == (a < 8 ? a + 7 : 106));
                }
    }
}

// A pruned select can leave a phi with one value, which goes too.
static void test_masked_phi() {
    IrModule* m = g_m;
    begin(m);
    IrArray mem = ir_array(m, IR_ARRAY_LOCAL, 2);
    IrVal x = thread_id(m, 0), y = thread_id(m, 1);
    IrVal p = ir_icmp(m, IR_ICMP_ULT, x, i32c(8)), q = ir_icmp(m, IR_ICMP_NE, y, i32c(0));
    IrVar reg = ir_var(m, IR_I32);
    ir_var_write(m, reg, i32c(99));
    IrBlock arm = ir_block(m), join = ir_block(m);
    ir_cbr(m, q, arm, join);
    ir_seal(m, arm);
    ir_set_block(m, arm);
    ir_store(m, mem, i32c(1), y);
    ir_var_write(m, reg, ir_select(m, ir_binop(m, IR_AND, p, ir_icmp(m, IR_ICMP_ULT, y, x)), x, i32c(99)));
    ir_br(m, join);
    ir_seal(m, join);
    ir_set_block(m, join);
    ir_store(m, mem, i32c(0), ir_select(m, p, y, ir_var_read(m, reg)));
    ir_ret(m);
    ir_optimize(m);
    CHECK(verifies(m));
    CHECK(count_opcode(m, IR_OP_SELECT) == 1 && count_opcode(m, IR_OP_PHI) == 0);
}

// A value consumed under p in iteration 1 was produced under !p in iteration 0.
// The same SSA condition names both dynamic instances.
static void test_masked_back_edge() {
    IrModule* m = g_m;
    begin(m);
    IrArray out = ir_array(m, IR_ARRAY_LOCAL, 1);
    IrVar index = ir_var(m, IR_I32), carried = ir_var(m, IR_I32);
    ir_var_write(m, index, i32c(0));
    ir_var_write(m, carried, i32c(0));
    IrBlock loop = ir_block(m), done = ir_block(m);
    ir_br(m, loop);
    ir_set_block(m, loop);
    IrVal i = ir_var_read(m, index);
    IrVal p = ir_icmp(m, IR_ICMP_NE, i, i32c(0));
    IrVal old = ir_var_read(m, carried);
    ir_store(m, out, i32c(0), ir_select(m, p, old, i32c(0)));
    ir_var_write(m, carried, ir_select(m, p, i32c(7), i32c(99)));
    ir_var_write(m, index, ir_binop(m, IR_ADD, i, i32c(1)));
    ir_cbr(m, p, done, loop);
    ir_seal(m, loop);
    ir_seal(m, done);
    ir_set_block(m, done);
    ir_ret(m);
    ir_optimize(m);
    CHECK(verifies(m));
    u32 inputs[3] = {};
    interp_program(m, g_interp, inputs);
    CHECK(!g_interp.failed && g_interp.mem[0] == 99);
}

static void test_selected_phi_edge() {
    IrModule* m = g_m;
    for (u32 mode = 0; mode < 3; ++mode) {
        begin(m);
        IrArray out = ir_array(m, IR_ARRAY_LOCAL, 2);
        IrVal x = thread_id(m, 0), y = thread_id(m, 1);
        IrVal c = ir_icmp(m, IR_ICMP_NE, x, i32c(0));
        IrVal p = mode == 2 ? ir_icmp(m, IR_ICMP_NE, y, i32c(0)) : c;
        IrVar reg = ir_var(m, IR_I32);
        ir_var_write(m, reg, ir_select(m, p, i32c(7), i32c(9)));
        IrBlock arm = ir_block(m), join = ir_block(m);
        ir_cbr(m, c, mode == 1 ? arm : join, mode == 1 ? join : arm);
        ir_seal(m, arm);
        ir_set_block(m, arm);
        ir_store(m, out, i32c(1), x);
        ir_var_write(m, reg, i32c(3));
        ir_br(m, join);
        ir_seal(m, join);
        ir_set_block(m, join);
        ir_store(m, out, i32c(0), ir_var_read(m, reg));
        ir_ret(m);
        ir_optimize(m);
        CHECK(verifies(m));
        CHECK(count_opcode(m, IR_OP_SELECT) == (mode == 2 ? 1u : 0u));
        for (u32 a = 0; a <= 1; ++a)
            for (u32 b = 0; b <= 1; ++b) {
                u32 inputs[] = {a, b, 0};
                interp_program(m, g_interp, inputs);
                bool direct = mode == 1 ? !a : a;
                CHECK(!g_interp.failed && g_interp.mem[0] == (direct ? ((mode == 2 ? b : a) ? 7u : 9u) : 3u));
            }
    }
}

// Guest registers carry raw 32-bit payloads, including signed zeros and unusual NaNs.
// Keep a cyclic choice with a real integer observer; both types of exit must agree.
static void test_float_choice_bits() {
    const u32 patterns[] = {0,           0x80000000u, 1,           0x807fffffu, 0x00800000u, 0x7f800000u,
                            0xff800000u, 0x7fc12345u, 0xffa12345u, 0x3f800000u, 0xdeadbeefu};
    IrModule* m = g_m;
    u32 checked = 0;
    for (u32 mode = 0; mode < 3; ++mode) {
        begin(m);
        IrArray out = ir_array(m, IR_ARRAY_LOCAL, 4);
        auto load_bits = [&](u32 index) {
            IrVal args[] = {i32c(index), i32c(0), i32c(0), ir_undef(m, IR_I32)};
            return ir_cast(m, IR_BITCAST, IR_I32, ir_dxop(m, DXOP_LoadInput, IR_F32, args, 4));
        };
        IrVal x = load_bits(0), y = load_bits(1);
        IrVal mask = ir_icmp(m, IR_ICMP_NE, thread_id(m, 0), i32c(0));
        IrVal trips = thread_id(m, 1);
        if (mode == 1)
            y = thread_id(m, 2); // integer source poisons the entire loop component
        if (mode == 2) {         // entry casts used independently; a mixed exit gives zero net savings
            ir_store(m, out, i32c(2), x);
            ir_store(m, out, i32c(3), y);
        }
        IrVar bits = ir_var(m, IR_I32), iteration = ir_var(m, IR_I32);
        ir_var_write(m, bits, x);
        ir_var_write(m, iteration, i32c(0));
        IrBlock header = ir_block(m), body = ir_block(m), exit = ir_block(m);
        ir_br(m, header);
        ir_set_block(m, header);
        IrVal count = ir_var_read(m, iteration), prior = ir_var_read(m, bits);
        ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, count, trips), body, exit);
        ir_set_block(m, body);
        ir_seal(m, body);
        // Keep the condition variant within the loop. A repeated mask still must not
        // change the output payload, and the backedge carries either dword unmodified.
        IrVal alternate = ir_icmp(m, IR_ICMP_NE, ir_binop(m, IR_AND, count, i32c(1)), i32c(0));
        IrVal use_y = ir_binop(m, IR_XOR, alternate, mask);
        ir_var_write(m, bits, ir_select(m, use_y, y, prior));
        ir_var_write(m, iteration, ir_binop(m, IR_ADD, count, i32c(1)));
        ir_br(m, header);
        ir_seal(m, header);
        ir_set_block(m, exit);
        ir_seal(m, exit);
        IrVal result = ir_var_read(m, bits);
        ir_store(m, out, i32c(0), ir_binop(m, IR_XOR, result, i32c(0x55aa55aa)));
        IrVal args[] = {i32c(0), i32c(0), i32c(0), ir_cast(m, IR_BITCAST, IR_F32, result)};
        ir_dxop(m, DXOP_StoreOutput, IR_F32, args, 4);
        ir_ret(m);
        CHECK(verifies(m));
        ir_optimize(m);
        CHECK(verifies(m)); // also enforces mixed-use operand types and dominance
        u32 float_phis = 0, float_selects = 0;
        for (u32 b = 0; b < ir_block_count(m); ++b) {
            for (u32 j = 0; j < ir_inst_count(m, b); ++j) {
                IrInstView in = ir_inst(m, b, j);
                float_phis += in.opcode == IR_OP_PHI && in.type == IR_F32;
                float_selects += in.opcode == IR_OP_SELECT && in.type == IR_F32;
            }
        }
        CHECK(float_phis == (mode == 0 ? 1u : 0u));
        CHECK(float_selects == (mode == 0 ? 1u : 0u));
        for (u32 a : patterns)
            for (u32 b : patterns)
                for (u32 n = 0; n < 4; ++n)
                    for (u32 flag = 0; flag < 2; ++flag) {
                        u32 inputs[] = {flag, n, 0xe103};
                        g_interp.input_bits[0] = a;
                        g_interp.input_bits[1] = b;
                        interp_program(m, g_interp, inputs);
                        u32 expected = a, rhs = mode == 1 ? inputs[2] : b;
                        for (u32 i = 0; i < n; ++i)
                            if ((i & 1u) != flag)
                                expected = rhs;
                        CHECK(!g_interp.failed && g_interp.out[0] == expected);
                        CHECK(g_interp.mem[0] == (expected ^ 0x55aa55aau));
                        if (mode == 2)
                            CHECK(g_interp.mem[2] == a && g_interp.mem[3] == b);
                        ++checked;
                    }
    }
    printf("  shader IR: %u masked loop, mixed-type and float bit-pattern cases passed\n", checked);
}

static void test_phase2_ir_opts() {
    IrModule* m = g_m;
    auto count_dxop = [&](u32 aux) {
        u32 n = 0;
        for (u32 b = 0; b < ir_block_count(m); b++)
            for (u32 i = 0; i < ir_inst_count(m, b); i++) {
                IrInstView in = ir_inst(m, b, i);
                if (in.opcode == IR_OP_DXOP && in.aux == aux)
                    n++;
            }
        return n;
    };
    auto count_op = [&](IrOpcode op) {
        u32 n = 0;
        for (u32 b = 0; b < ir_block_count(m); b++)
            for (u32 i = 0; i < ir_inst_count(m, b); i++)
                if (ir_inst(m, b, i).opcode == op)
                    n++;
        return n;
    };

    // 1. Dominator branch facts fold lane-local selects, but NEVER cross-lane wave ops.
    {
        begin(m);
        ir_set_wave_lanes(m, 32);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal tid = thread_id(m, 0);
        IrVal cond = ir_icmp(m, IR_ICMP_NE, tid, i32c(0));
        IrVal sel = ir_select(m, cond, i32c(11), i32c(22));
        IrBlock then_b = ir_block(m), join_b = ir_block(m);
        ir_cbr(m, cond, then_b, join_b);
        ir_set_block(m, then_b);
        ir_seal(m, then_b);
        // Lane-local use of `sel`: folds to 11.
        ir_store(m, lds, i32c(0), sel);
        // Cross-lane read of `sel` from lane 0: must NOT fold `sel` to 11 under lane-local DomFact.
        IrVal lane0_args[2] = {sel, i32c(0)};
        IrVal read0 = ir_dxop(m, DXOP_WaveReadLaneAt, IR_I32, lane0_args, 2);
        ir_store(m, lds, i32c(1), read0);
        ir_br(m, join_b);
        ir_set_block(m, join_b);
        ir_seal(m, join_b);
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        // Store 0 must store constant 11 directly; WaveReadLaneAt must still take non-constant `sel`.
        bool stored_11 = false, wave_nonconst = false;
        for (u32 b = 0; b < ir_block_count(m); b++)
            for (u32 i = 0; i < ir_inst_count(m, b); i++) {
                IrInstView in = ir_inst(m, b, i);
                u64 bits = 0;
                if (in.opcode == IR_OP_STORE && ir_const_value(m, in.args[1], &bits) && bits == 11)
                    stored_11 = true;
                if (in.opcode == IR_OP_DXOP && in.aux == DXOP_WaveReadLaneAt &&
                    !ir_const_value(m, in.args[1], &bits))
                    wave_nonconst = true;
            }
        CHECK(stored_11);
        CHECK(wave_nonconst);
    }

    // 2. Reconvergence-safe NUMBER_WAVE GVN: shares across a clean diamond, never across Discard/Barrier.
    for (int mode = 0; mode < 3; mode++) {
        begin(m);
        ir_set_wave_lanes(m, 32);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal tid = thread_id(m, 0);
        IrVal pred = ir_icmp(m, IR_ICMP_ULT, tid, i32c(16));
        IrVal w0 = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &pred, 1);
        IrBlock arm = ir_block(m), join = ir_block(m);
        ir_cbr(m, pred, arm, join);
        ir_set_block(m, arm);
        ir_seal(m, arm);
        if (mode == 1)
            ir_dxop(m, DXOP_Discard, IR_VOID, &pred, 1);
        else if (mode == 2) {
            IrVal flags = i32c(8);
            ir_dxop(m, DXOP_Barrier, IR_VOID, &flags, 1);
        } else {
            ir_store(m, lds, i32c(0), tid);
        }
        ir_br(m, join);
        ir_set_block(m, join);
        ir_seal(m, join);
        IrVal w1 = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &pred, 1);
        ir_store(m, lds, i32c(1),
                 ir_binop(m, IR_ADD, ir_select(m, w0, i32c(1), i32c(0)),
                          ir_select(m, w1, i32c(2), i32c(0))));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_dxop(DXOP_WaveAnyTrue) == (mode == 0 ? 1u : 2u));
    }

    // 3. Single-lane predicate + proven-active lane broadcast inside a uniform loop (and negative cases).
    // mode 0: lane 0 in uniform loop -> WaveReadLaneFirst (0 WaveActiveBit, 0 WaveActiveBallot)
    // mode 1: lane 5 in uniform loop -> WaveReadLaneAt(..., 5)
    // mode 2: Discard before WaveActiveBit -> must keep WaveActiveBit
    // mode 3: Divergent loop exit -> must keep WaveActiveBit
    // mode 4: Multi-lane predicate ((lane & 1) == 0) -> must keep WaveActiveBit
    for (int mode = 0; mode < 5; mode++) {
        begin(m);
        ir_set_wave_lanes(m, 32);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
        IrVal zero = i32c(0);
        IrVal gid = ir_dxop(m, DXOP_GroupId, IR_I32, &zero, 1);
        IrVal idx = ir_binop(m, IR_ADD, lane, ir_binop(m, IR_MUL, gid, i32c(64)));
        u32 target_lane = mode == 1 ? 5u : 0u;
        IrVal single = mode == 4 ? ir_icmp(m, IR_ICMP_EQ, ir_binop(m, IR_AND, lane, i32c(1)), i32c(0))
                                 : ir_icmp(m, IR_ICMP_EQ, idx, i32c(target_lane));
        IrVal any = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &single, 1);
        IrBlock pre = ir_block(m), hdr = ir_block(m), exit_b = ir_block(m);
        ir_cbr(m, any, pre, exit_b);
        ir_set_block(m, pre);
        ir_seal(m, pre);
        IrVar iv = ir_var(m, IR_I32);
        IrVar acc = ir_var(m, IR_I32);
        ir_var_write(m, iv, i32c(0));
        ir_var_write(m, acc, i32c(0));
        ir_br(m, hdr);
        ir_set_block(m, hdr);
        IrVal cur_i = ir_var_read(m, iv);
        IrVal cur_acc = ir_var_read(m, acc);
        IrVal val = ir_binop(m, IR_ADD, ir_load(m, lds, i32c(0)), cur_acc);
        if (mode == 2)
            ir_dxop(m, DXOP_Discard, IR_VOID, &single, 1);
        IrVal elected;
        if (mode == 0) {
            IrVal bal = ir_extract(m, ir_dxop(m, DXOP_WaveActiveBallot, IR_VOID, &single, 1), 0);
            IrVal fb = ir_dxop(m, DXOP_FirstbitLo, IR_I32, &bal, 1);
            elected = ir_select(m, ir_icmp(m, IR_ICMP_NE, bal, i32c(0)), fb, i32c(0));
        } else {
            elected = i32c(target_lane);
        }
        IrVal masked = ir_select(m, ir_icmp(m, IR_ICMP_EQ, lane, elected), val, i32c(0));
        IrVal bargs[2] = {masked, i32c(1)};
        IrVal bc = ir_dxop(m, DXOP_WaveActiveBit, IR_I32, bargs, 2);
        ir_var_write(m, acc, bc);
        IrVal next_i = ir_binop(m, IR_ADD, cur_i, i32c(1));
        ir_var_write(m, iv, next_i);
        IrVal cont = mode == 3 ? ir_icmp(m, IR_ICMP_ULT, next_i, lane)
                               : ir_icmp(m, IR_ICMP_ULT, next_i, i32c(8));
        ir_cbr(m, cont, hdr, exit_b);
        ir_seal(m, hdr);
        ir_set_block(m, exit_b);
        ir_seal(m, exit_b);
        ir_store(m, lds, i32c(1), ir_var_read(m, acc));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        if (mode == 0) {
            CHECK(count_dxop(DXOP_WaveActiveBit) == 0);
            CHECK(count_dxop(DXOP_WaveActiveBallot) == 0);
            CHECK(count_dxop(DXOP_WaveReadLaneFirst) == 1);
        } else if (mode == 1) {
            CHECK(count_dxop(DXOP_WaveActiveBit) == 0);
            CHECK(count_dxop(DXOP_WaveReadLaneAt) == 1);
        } else {
            CHECK(count_dxop(DXOP_WaveActiveBit) == 1);
        }
    }

    // 4. F32Range simplify_fcmp: uitofp(x & 0xFFFF) < 2^32 folds, while full u32 uitofp(x) >= 2^32
    // MUST NOT fold to false because (float)0xFFFFFFFFu rounds up to 4294967296.0f.
    {
        begin(m);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal raw = ir_load(m, lds, i32c(0));
        IrVal small = ir_binop(m, IR_AND, raw, i32c(0xFFFFu));
        IrVal f_small = ir_cast(m, IR_UITOFP, IR_F32, small);
        IrVal f_full = ir_cast(m, IR_UITOFP, IR_F32, raw);
        IrVal two32 = ir_const_f32(m, 0x4F800000u); // 4294967296.0f
        IrVal c_small = ir_fcmp(m, IR_FCMP_OGE, f_small, two32);
        IrVal c_full = ir_fcmp(m, IR_FCMP_OGE, f_full, two32);
        ir_store(m, lds, i32c(1), ir_select(m, c_small, i32c(1), i32c(0)));
        ir_store(m, lds, i32c(2), ir_select(m, c_full, i32c(1), i32c(0)));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_op(IR_OP_FCMP) == 1); // c_small folded away, c_full kept
    }

    // 5. NORMAL_NZ mul_legacy drops guard even when stored raw, and ir_simplify_under / and(a, !(a & b)).
    {
        begin(m);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal l0 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, i32c(0)));
        IrVal l1 = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, i32c(1)));
        IrVal one = ir_const_f32(m, 0x3F800000u), zero = ir_const_f32(m, 0);
        IrVal s0 = ir_dxop(m, DXOP_Saturate, IR_F32, &l0, 1);
        IrVal s1 = ir_dxop(m, DXOP_Saturate, IR_F32, &l1, 1);
        IrVal a = ir_binop(m, IR_FADD, s0, one); // [1.0, 2.0] -> NORMAL_NZ
        IrVal b = ir_binop(m, IR_FADD, s1, one); // [1.0, 2.0] -> NORMAL_NZ
        IrVal cond = ir_binop(m, IR_OR, ir_fcmp(m, IR_FCMP_OEQ, a, zero), ir_fcmp(m, IR_FCMP_OEQ, b, zero));
        IrVal sel = ir_select(m, cond, zero, ir_binop(m, IR_FMUL, a, b));
        ir_store(m, lds, i32c(2), ir_cast(m, IR_BITCAST, IR_I32, sel));
        IrVal p = ir_icmp(m, IR_ICMP_NE, ir_load(m, lds, i32c(0)), i32c(0));
        IrVal q = ir_icmp(m, IR_ICMP_NE, ir_load(m, lds, i32c(1)), i32c(0));
        CHECK(ir_simplify_under(m, ir_binop(m, IR_AND, p, q), p, true) == q);
        IrVal neg_pq = ir_binop(m, IR_XOR, ir_binop(m, IR_AND, p, q), ir_const_bool(m, true));
        IrVal pruned = ir_binop(m, IR_AND, p, neg_pq);
        ir_store(m, lds, i32c(3), ir_select(m, pruned, i32c(1), i32c(0)));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_op(IR_OP_FCMP) == 0);
        CHECK(count_dxop(DXOP_FMin) == 0);
    }

    // 6. WaveActiveBallot(false) folds through extractvalue even when pred simplifies to false in
    // ir_optimize (e.g. via a trivial PHI after building the extract).
    {
        begin(m);
        ir_set_wave_lanes(m, 32);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 2);
        IrVar pv = ir_var(m, IR_I1);
        ir_var_write(m, pv, ir_const_bool(m, false));
        IrBlock loop = ir_block(m), exit_b = ir_block(m);
        ir_br(m, loop);
        ir_set_block(m, loop);
        IrVal p = ir_var_read(m, pv);
        IrVal b0 = ir_extract(m, ir_dxop(m, DXOP_WaveActiveBallot, IR_VOID, &p, 1), 0);
        ir_store(m, lds, i32c(1), b0);
        ir_var_write(m, pv, ir_const_bool(m, false));
        IrVal cond = ir_icmp(m, IR_ICMP_NE, ir_load(m, lds, i32c(0)), i32c(0));
        ir_cbr(m, cond, loop, exit_b);
        ir_seal(m, loop);
        ir_set_block(m, exit_b);
        ir_seal(m, exit_b);
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_dxop(DXOP_WaveActiveBallot) == 0);
    }

    // 7. Regression tests for soundness bugs in Phase 2 IR analyses:
    // 7a. Stale WaveAnyTrue DomFact across an intervening divergent branch that excludes lane K
    //     must NOT prove lane K active in the inner block.
    {
        begin(m);
        ir_set_wave_lanes(m, 32);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
        IrVal is5 = ir_icmp(m, IR_ICMP_EQ, lane, i32c(5));
        IrVal any5 = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &is5, 1);
        IrVal not5 = ir_icmp(m, IR_ICMP_NE, lane, i32c(5));
        IrBlock b_no5 = ir_block(m), b_use = ir_block(m), b_exit = ir_block(m);
        ir_cbr(m, not5, b_no5, b_exit);
        ir_set_block(m, b_no5);
        ir_seal(m, b_no5);
        ir_cbr(m, any5, b_use, b_exit);
        ir_set_block(m, b_use);
        ir_seal(m, b_use);
        IrVal val = ir_load(m, lds, i32c(0));
        IrVal masked = ir_select(m, is5, val, i32c(0));
        IrVal bargs[2] = {masked, i32c(1)};
        IrVal bc = ir_dxop(m, DXOP_WaveActiveBit, IR_I32, bargs, 2);
        ir_store(m, lds, i32c(1), bc);
        ir_br(m, b_exit);
        ir_set_block(m, b_exit);
        ir_seal(m, b_exit);
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_dxop(DXOP_WaveActiveBit) == 1);
        CHECK(count_dxop(DXOP_WaveReadLaneAt) == 0);
    }

    // 7b. Loop whose exit edge has a wave-uniform condition inside a DIVERGENT arm breaks
    //     lane_group preservation on subsequent iterations (lane 5 exits while other lanes continue).
    {
        begin(m);
        ir_set_wave_lanes(m, 32);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
        IrVal is5 = ir_icmp(m, IR_ICMP_EQ, lane, i32c(5));
        IrVal any5 = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &is5, 1);
        IrBlock pre = ir_block(m), hdr = ir_block(m), arm_div = ir_block(m), arm_stay = ir_block(m),
                latch = ir_block(m), exit_b = ir_block(m);
        ir_cbr(m, any5, pre, exit_b);
        ir_set_block(m, pre);
        ir_seal(m, pre);
        IrVar iv = ir_var(m, IR_I32), acc = ir_var(m, IR_I32);
        ir_var_write(m, iv, i32c(0));
        ir_var_write(m, acc, i32c(0));
        ir_br(m, hdr);
        ir_set_block(m, hdr);
        IrVal cur_i = ir_var_read(m, iv), cur_acc = ir_var_read(m, acc);
        IrVal val = ir_binop(m, IR_ADD, ir_load(m, lds, i32c(0)), cur_acc);
        IrVal masked = ir_select(m, is5, val, i32c(0));
        IrVal bargs[2] = {masked, i32c(1)};
        IrVal bc = ir_dxop(m, DXOP_WaveActiveBit, IR_I32, bargs, 2);
        ir_var_write(m, acc, bc);
        ir_cbr(m, is5, arm_div, arm_stay);
        ir_set_block(m, arm_div);
        ir_seal(m, arm_div);
        // Uniform condition `cur_i == 0`, but only lane 5 reaches arm_div -> lane 5 exits on iter 0!
        ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, cur_i, i32c(0)), exit_b, latch);
        ir_set_block(m, arm_stay);
        ir_seal(m, arm_stay);
        ir_br(m, latch);
        ir_set_block(m, latch);
        ir_seal(m, latch);
        IrVal next_i = ir_binop(m, IR_ADD, cur_i, i32c(1));
        ir_var_write(m, iv, next_i);
        ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, next_i, i32c(8)), hdr, exit_b);
        ir_seal(m, hdr);
        ir_set_block(m, exit_b);
        ir_seal(m, exit_b);
        ir_store(m, lds, i32c(1), ir_var_read(m, acc));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_dxop(DXOP_WaveActiveBit) == 1);
        CHECK(count_dxop(DXOP_WaveReadLaneAt) == 0);
    }

    // 7c. WaveReadLaneAt with a divergent lane index is NOT wave-uniform and must NOT make a loop
    //     exit count as uniform for lane_group preservation.
    {
        begin(m);
        ir_set_wave_lanes(m, 32);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
        IrVal is5 = ir_icmp(m, IR_ICMP_EQ, lane, i32c(5));
        IrVal any5 = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &is5, 1);
        IrVal div_lane = ir_binop(m, IR_XOR, lane, i32c(1));
        IrVal rargs[2] = {ir_load(m, lds, i32c(0)), div_lane};
        IrVal div_val = ir_dxop(m, DXOP_WaveReadLaneAt, IR_I32, rargs, 2);
        IrBlock pre = ir_block(m), hdr = ir_block(m), exit_b = ir_block(m);
        ir_cbr(m, any5, pre, exit_b);
        ir_set_block(m, pre);
        ir_seal(m, pre);
        IrVar iv = ir_var(m, IR_I32), acc = ir_var(m, IR_I32);
        ir_var_write(m, iv, i32c(0));
        ir_var_write(m, acc, i32c(0));
        ir_br(m, hdr);
        ir_set_block(m, hdr);
        IrVal cur_i = ir_var_read(m, iv), cur_acc = ir_var_read(m, acc);
        IrVal val = ir_binop(m, IR_ADD, ir_load(m, lds, i32c(2)), cur_acc);
        IrVal masked = ir_select(m, is5, val, i32c(0));
        IrVal bargs[2] = {masked, i32c(1)};
        IrVal bc = ir_dxop(m, DXOP_WaveActiveBit, IR_I32, bargs, 2);
        ir_var_write(m, acc, bc);
        IrVal next_i = ir_binop(m, IR_ADD, cur_i, i32c(1));
        ir_var_write(m, iv, next_i);
        ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, next_i, div_val), hdr, exit_b);
        ir_seal(m, hdr);
        ir_set_block(m, exit_b);
        ir_seal(m, exit_b);
        ir_store(m, lds, i32c(1), ir_var_read(m, acc));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_dxop(DXOP_WaveActiveBit) == 1);
    }

    // 7d. F32Range soundness: i64 uitofp/sitofp, exp2(127.0f), rsqrt(-0.0f), subnormal rounding
    //     under denorm-preserve, and subnormal fcmp constants under FTZ.
    {
        begin(m);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 10);
        IrVal lo32 = ir_load(m, lds, i32c(0));
        IrVal hi32 = ir_load(m, lds, i32c(1));
        IrVal v64 = ir_binop(m, IR_OR, ir_cast(m, IR_ZEXT, IR_I64, lo32),
                             ir_binop(m, IR_SHL, ir_cast(m, IR_ZEXT, IR_I64, hi32), ir_const_i64(m, 32)));
        IrVal f_u64 = ir_cast(m, IR_UITOFP, IR_F32, v64);
        IrVal f_s64 = ir_cast(m, IR_SITOFP, IR_F32, v64);
        IrVal five_b = ir_const_f32(m, 0x4F9502F9u); // 5e9f
        ir_store(m, lds, i32c(2), ir_select(m, ir_fcmp(m, IR_FCMP_OLT, f_u64, five_b), i32c(1), i32c(0)));
        ir_store(m, lds, i32c(3), ir_select(m, ir_fcmp(m, IR_FCMP_OGT, f_s64, five_b), i32c(1), i32c(0)));

        // exp2(127.0f) = 1.701e38f < 3.0e38f (finite, NOT +Inf), while exp2(128.0f) = +Inf.
        IrVal cond = ir_icmp(m, IR_ICMP_NE, lo32, i32c(0));
        IrVal e_in = ir_select(m, cond, ir_const_f32(m, 0x42FE0000u), ir_const_f32(m, 0x43000000u)); // 127, 128
        IrVal e_out = ir_dxop(m, DXOP_Exp, IR_F32, &e_in, 1);
        ir_store(m, lds, i32c(4),
                 ir_select(m, ir_fcmp(m, IR_FCMP_OLT, e_out, ir_const_f32(m, 0x7F61B0A2u)), i32c(1), i32c(0)));
        // And exp2([127.0, 127.5]) < 3.0e38f must fold to constant 1 (true), NEVER 0 (false).
        IrVal e_fin = ir_select(m, cond, ir_const_f32(m, 0x42FE0000u), ir_const_f32(m, 0x42FF0000u)); // 127, 127.5
        IrVal e_fin_out = ir_dxop(m, DXOP_Exp, IR_F32, &e_fin, 1);
        ir_store(m, lds, i32c(9),
                 ir_select(m, ir_fcmp(m, IR_FCMP_OLT, e_fin_out, ir_const_f32(m, 0x7F61B0A2u)), i32c(1), i32c(0)));

        // rsqrt(-0.0f) = -Inf (NOT > 0.0f), even though lo == 0.0 and hi == 1.0.
        IrVal r_in = ir_select(m, cond, ir_const_f32(m, 0x80000000u), ir_const_f32(m, 0x3F800000u)); // -0.0, 1.0
        IrVal r_out = ir_dxop(m, DXOP_Rsqrt, IR_F32, &r_in, 1);
        ir_store(m, lds, i32c(5),
                 ir_select(m, ir_fcmp(m, IR_FCMP_OGT, r_out, ir_const_f32(m, 0)), i32c(1), i32c(0)));

        // Subnormal 1-ULP upward rounding in denorm-preserve mode:
        // (2^-126 / (1.5 * 2^23)) rounds up to 2^-149, then * 2^24 == 2^-125 (normal).
        IrVal num = ir_select(m, cond, ir_const_f32(m, 0x00800000u), ir_const_f32(m, 0)); // 2^-126 or +0.0
        IrVal q = ir_binop(m, IR_FDIV, num, ir_const_f32(m, 0x4B400000u));                // / (1.5 * 2^23)
        IrVal scaled = ir_binop(m, IR_FMUL, q, ir_const_f32(m, 0x4B800000u));             // * 2^24
        ir_store(m, lds, i32c(6),
                 ir_select(m, ir_fcmp(m, IR_FCMP_OLT, scaled, ir_const_f32(m, 0x01000000u)), i32c(1), i32c(0)));

        // Subnormal constant under FTZ: non-constant value in [-1.0, +0.0] compared == +min_subnormal
        // must NOT fold to false because +0.0 == +min_subnormal is TRUE under FTZ.
        IrVal le_zero = ir_select(m, cond, ir_const_f32(m, 0), ir_const_f32(m, 0xBF800000u));
        ir_store(m, lds, i32c(7),
                 ir_select(m, ir_fcmp(m, IR_FCMP_OEQ, le_zero, ir_const_f32(m, 1u)), i32c(1), i32c(0)));

        // known_bits on FirstbitLo.i64 must allow values 32..63 (must NOT fold == 40 to false).
        IrVal fb64 = ir_dxop(m, DXOP_FirstbitLo, IR_I64, &v64, 1);
        IrVal fb_sel = ir_select(m, ir_icmp(m, IR_ICMP_NE, v64, ir_const_i64(m, 0)), fb64, i32c(0));
        ir_store(m, lds, i32c(8), ir_select(m, ir_icmp(m, IR_ICMP_EQ, fb_sel, i32c(40)), i32c(1), i32c(0)));

        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_op(IR_OP_FCMP) == 6); // NONE of the 6 indeterminate fcmps above may fold!
        // Confirm lds[9] folded to constant 1 (true), NOT 0.
        bool folded_exp127_true = false;
        for (u32 b = 0; b < ir_block_count(m); b++)
            for (u32 i = 0; i < ir_inst_count(m, b); i++) {
                IrInstView in = ir_inst(m, b, i);
                u64 idx_bits = 0, val_bits = 0;
                if (in.opcode == IR_OP_STORE && ir_const_value(m, in.args[0], &idx_bits) && idx_bits == 9 &&
                    ir_const_value(m, in.args[1], &val_bits) && val_bits == 1)
                    folded_exp127_true = true;
            }
        CHECK(folded_exp127_true);
        // fb_sel == 40 must NOT fold to constant 0.
        bool kept_eq40 = false;
        for (u32 b = 0; b < ir_block_count(m); b++)
            for (u32 i = 0; i < ir_inst_count(m, b); i++) {
                IrInstView in = ir_inst(m, b, i);
                u64 bits = 0;
                if (in.opcode == IR_OP_ICMP && in.sub == IR_ICMP_EQ &&
                    ((ir_const_value(m, in.args[1], &bits) && bits == 40) ||
                     (ir_const_value(m, in.args[0], &bits) && bits == 40)))
                    kept_eq40 = true;
            }
        CHECK(kept_eq40);
    }

    // 7e. CBufferLoadLegacy with a divergent handle is NOT wave-uniform (even with constant offset).
    {
        begin(m);
        ir_set_wave_lanes(m, 32);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
        IrVal is5 = ir_icmp(m, IR_ICMP_EQ, lane, i32c(5));
        IrVal any5 = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &is5, 1);
        IrVal hargs[3] = {lane, ir_const_bool(m, false), ir_const_bool(m, true)};
        IrVal div_h = ir_dxop(m, DXOP_CreateHandleFromHeap, IR_VOID, hargs, 3);
        IrVal cbargs[2] = {div_h, i32c(0)};
        IrVal cb_div = ir_extract(m, ir_dxop(m, DXOP_CBufferLoadLegacy, IR_I32, cbargs, 2), 0);
        IrBlock pre = ir_block(m), hdr = ir_block(m), exit_b = ir_block(m);
        ir_cbr(m, any5, pre, exit_b);
        ir_set_block(m, pre);
        ir_seal(m, pre);
        IrVar iv = ir_var(m, IR_I32), acc = ir_var(m, IR_I32);
        ir_var_write(m, iv, i32c(0));
        ir_var_write(m, acc, i32c(0));
        ir_br(m, hdr);
        ir_set_block(m, hdr);
        IrVal cur_i = ir_var_read(m, iv), cur_acc = ir_var_read(m, acc);
        IrVal val = ir_binop(m, IR_ADD, ir_load(m, lds, i32c(2)), cur_acc);
        IrVal masked = ir_select(m, is5, val, i32c(0));
        IrVal bargs[2] = {masked, i32c(1)};
        IrVal bc = ir_dxop(m, DXOP_WaveActiveBit, IR_I32, bargs, 2);
        ir_var_write(m, acc, bc);
        IrVal next_i = ir_binop(m, IR_ADD, cur_i, i32c(1));
        ir_var_write(m, iv, next_i);
        ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, next_i, cb_div), hdr, exit_b);
        ir_seal(m, hdr);
        ir_set_block(m, exit_b);
        ir_seal(m, exit_b);
        ir_store(m, lds, i32c(1), ir_var_read(m, acc));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_dxop(DXOP_WaveActiveBit) == 1);
    }

    // 7f. Uniform loop containing a local divergent diamond that reconverges before the uniform
    //     exit STILL preserves lane_group and folds WaveActiveBitOr to WaveReadLaneAt.
    {
        begin(m);
        ir_set_wave_lanes(m, 32);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal lane = ir_dxop(m, DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
        IrVal is5 = ir_icmp(m, IR_ICMP_EQ, lane, i32c(5));
        IrVal any5 = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &is5, 1);
        IrBlock pre = ir_block(m), hdr = ir_block(m), arm_a = ir_block(m), arm_b = ir_block(m),
                latch = ir_block(m), exit_b = ir_block(m);
        ir_cbr(m, any5, pre, exit_b);
        ir_set_block(m, pre);
        ir_seal(m, pre);
        IrVar iv = ir_var(m, IR_I32), acc = ir_var(m, IR_I32);
        ir_var_write(m, iv, i32c(0));
        ir_var_write(m, acc, i32c(0));
        ir_br(m, hdr);
        ir_set_block(m, hdr);
        IrVal cur_i = ir_var_read(m, iv), cur_acc = ir_var_read(m, acc);
        IrVal val = ir_binop(m, IR_ADD, ir_load(m, lds, i32c(0)), cur_acc);
        IrVal masked = ir_select(m, is5, val, i32c(0));
        IrVal bargs[2] = {masked, i32c(1)};
        IrVal bc = ir_dxop(m, DXOP_WaveActiveBit, IR_I32, bargs, 2);
        ir_var_write(m, acc, bc);
        ir_cbr(m, is5, arm_a, arm_b);
        ir_set_block(m, arm_a);
        ir_seal(m, arm_a);
        ir_store(m, lds, i32c(2), bc);
        ir_br(m, latch);
        ir_set_block(m, arm_b);
        ir_seal(m, arm_b);
        ir_br(m, latch);
        ir_set_block(m, latch);
        ir_seal(m, latch);
        IrVal next_i = ir_binop(m, IR_ADD, cur_i, i32c(1));
        ir_var_write(m, iv, next_i);
        ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, next_i, i32c(8)), hdr, exit_b);
        ir_seal(m, hdr);
        ir_set_block(m, exit_b);
        ir_seal(m, exit_b);
        ir_store(m, lds, i32c(1), ir_var_read(m, acc));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        CHECK(count_dxop(DXOP_WaveActiveBit) == 0);
        CHECK(count_dxop(DXOP_WaveReadLaneAt) == 1);
    }

    // 7g. DomFact must NOT fold coordinate operands of implicit-derivative DXOP_Sample.
    {
        begin(m);
        IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
        IrVal tid = thread_id(m, 0);
        IrVal cond = ir_icmp(m, IR_ICMP_NE, tid, i32c(0));
        IrVal u = ir_select(m, cond, ir_const_f32(m, 0x3F000000u), ir_const_f32(m, 0x3E800000u));
        IrBlock then_b = ir_block(m), join_b = ir_block(m);
        ir_cbr(m, cond, then_b, join_b);
        ir_set_block(m, then_b);
        ir_seal(m, then_b);
        IrVal h0_args[3] = {i32c(0), ir_const_bool(m, false), ir_const_bool(m, false)};
        IrVal h1_args[3] = {i32c(0), ir_const_bool(m, true), ir_const_bool(m, false)};
        IrVal tex = ir_dxop(m, DXOP_CreateHandleFromHeap, IR_VOID, h0_args, 3);
        IrVal smp = ir_dxop(m, DXOP_CreateHandleFromHeap, IR_VOID, h1_args, 3);
        IrVal zf = ir_const_f32(m, 0);
        IrVal sargs[10] = {tex, smp, u, zf, ir_undef(m, IR_F32), ir_undef(m, IR_F32),
                           ir_undef(m, IR_I32), ir_undef(m, IR_I32), ir_undef(m, IR_I32), ir_undef(m, IR_F32)};
        IrVal res = ir_extract(m, ir_dxop(m, DXOP_Sample, IR_F32, sargs, 10), 0);
        ir_store(m, lds, i32c(0), ir_cast(m, IR_BITCAST, IR_I32, res));
        ir_br(m, join_b);
        ir_set_block(m, join_b);
        ir_seal(m, join_b);
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        bool sample_kept_select = false;
        for (u32 b = 0; b < ir_block_count(m); b++)
            for (u32 i = 0; i < ir_inst_count(m, b); i++) {
                IrInstView in = ir_inst(m, b, i);
                u64 bits = 0;
                if (in.opcode == IR_OP_DXOP && in.aux == DXOP_Sample &&
                    !ir_const_value(m, in.args[3], &bits))
                    sample_kept_select = true;
            }
        CHECK(sample_kept_select);
    }

    // 7h. drop_unseen_zero_signs must preserve zero-sign guards feeding cubemap Sample coordinates,
    //     while dropping them on non-cube Texture2D Sample coordinates.
    {
        auto run_sample_zsign = [&](u32 res_kind) -> u32 {
            begin(m);
            IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 2);
            IrVal x = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, i32c(0)));
            IrVal z = ir_const_f32(m, 0);
            IrVal two = ir_const_f32(m, 0x40000000u);
            IrVal settled = ir_select(m, ir_fcmp(m, IR_FCMP_OEQ, x, z), z, ir_binop(m, IR_FMUL, x, two));
            IrVal h0_args[3] = {i32c(0), ir_const_bool(m, false), ir_const_bool(m, false)};
            IrVal h1_args[3] = {i32c(0), ir_const_bool(m, true), ir_const_bool(m, false)};
            IrVal raw_tex = ir_dxop(m, DXOP_CreateHandleFromHeap, IR_VOID, h0_args, 3);
            u32 props[2] = {res_kind, 0};
            IrVal ann_args[2] = {raw_tex, ir_const_struct(m, IR_RESPROPS, props, 2)};
            IrVal tex = ir_dxop(m, DXOP_AnnotateHandle, IR_VOID, ann_args, 2);
            IrVal smp = ir_dxop(m, DXOP_CreateHandleFromHeap, IR_VOID, h1_args, 3);
            IrVal sargs[10] = {tex, smp, z, z, settled, ir_undef(m, IR_F32),
                               ir_undef(m, IR_I32), ir_undef(m, IR_I32), ir_undef(m, IR_I32), ir_undef(m, IR_F32)};
            IrVal res = ir_extract(m, ir_dxop(m, DXOP_Sample, IR_F32, sargs, 10), 0);
            ir_store(m, lds, i32c(1), ir_cast(m, IR_BITCAST, IR_I32, res));
            ir_ret(m);
            ir_optimize(m);
            CHECK(!ir_error(m));
            return count_op(IR_OP_SELECT);
        };
        CHECK(run_sample_zsign(5) == 1); // DXIL_KIND_TEXTURECUBE: must keep zero-sign guard
        CHECK(run_sample_zsign(9) == 1); // DXIL_KIND_TEXTURECUBEARRAY: must keep zero-sign guard
        CHECK(run_sample_zsign(2) == 0); // DXIL_KIND_TEXTURE2D: may drop zero-sign guard
    }

    // 7i. Step 1 wave CSE (WavePrefixBitCount), N-way uniform merge, DomFact WaveAnyTrue folding,
    //     WaveReadLaneFirst lowering, and negative discard / divergent WaveIsFirstLane tests.
    {
        auto group_id = [&](u32 c) {
            IrVal a = i32c(c);
            return ir_dxop(m, DXOP_GroupId, IR_VOID, &a, 1);
        };
        // (a) Duplicate WavePrefixBitCount across an N-way uniform switch+merge CSEs to 1.
        for (int with_discard = 0; with_discard < 2; with_discard++) {
            begin(m);
            IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
            IrVal tid = thread_id(m, 0);
            IrVal gid = group_id(0);
            IrVal pred = ir_icmp(m, IR_ICMP_NE, ir_binop(m, IR_AND, tid, i32c(1)), i32c(0));
            IrVal p0 = ir_dxop(m, DXOP_WavePrefixBitCount, IR_VOID, &pred, 1);
            IrBlock a0 = ir_block(m), a1 = ir_block(m), a2 = ir_block(m), merge = ir_block(m);
            u32 cases[2] = {0, 1};
            IrBlock targets[2] = {a0, a1};
            ir_switch(m, gid, a2, cases, targets, 2);
            ir_set_block(m, a0); ir_seal(m, a0);
            if (with_discard)
                ir_dxop(m, DXOP_Discard, IR_VOID, &pred, 1);
            ir_store(m, lds, i32c(0), p0);
            ir_br(m, merge);
            ir_set_block(m, a1); ir_seal(m, a1);
            ir_store(m, lds, i32c(1), p0);
            ir_br(m, merge);
            ir_set_block(m, a2); ir_seal(m, a2);
            ir_br(m, merge);
            ir_set_block(m, merge); ir_seal(m, merge);
            IrVal p1 = ir_dxop(m, DXOP_WavePrefixBitCount, IR_VOID, &pred, 1);
            ir_store(m, lds, i32c(2), p1);
            ir_ret(m);
            ir_optimize(m);
            CHECK(!ir_error(m));
            CHECK(count_dxop(DXOP_WavePrefixBitCount) == (with_discard ? 2u : 1u));
        }

        // (b) Inside `if (WaveAnyTrue(p))`, repeated WaveAnyTrue(p) folds away.
        {
            begin(m);
            IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
            IrVal pred = ir_icmp(m, IR_ICMP_NE, ir_binop(m, IR_AND, thread_id(m, 0), i32c(1)), i32c(0));
            IrVal any0 = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &pred, 1);
            IrBlock tb = ir_block(m), fb = ir_block(m);
            ir_cbr(m, any0, tb, fb);
            ir_set_block(m, tb); ir_seal(m, tb);
            IrVal any1 = ir_dxop(m, DXOP_WaveAnyTrue, IR_VOID, &pred, 1);
            ir_store(m, lds, i32c(0), ir_select(m, any1, i32c(7), i32c(9)));
            ir_br(m, fb);
            ir_set_block(m, fb); ir_seal(m, fb);
            ir_ret(m);
            ir_optimize(m);
            CHECK(!ir_error(m));
            CHECK(count_dxop(DXOP_WaveAnyTrue) == 1u);
            CHECK(count_op(IR_OP_SELECT) == 0u);
        }

        // (c) WaveActiveBitOr(select(and(p, WavePrefixBitCount(p)==0), v, 0)) under `if (p)` lowers
        //     to WaveReadLaneFirst(v) for varying v, and directly to v for uniform v.
        for (int uniform_val = 0; uniform_val < 2; uniform_val++) {
            begin(m);
            IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
            IrVal tid = thread_id(m, 0);
            IrVal p = ir_icmp(m, IR_ICMP_NE, ir_load(m, lds, i32c(3)), i32c(0));
            IrBlock tb = ir_block(m), fb = ir_block(m);
            ir_cbr(m, p, tb, fb);
            ir_set_block(m, tb); ir_seal(m, tb);
            IrVal pbc = ir_dxop(m, DXOP_WavePrefixBitCount, IR_VOID, &p, 1);
            IrVal elected = ir_binop(m, IR_AND, p, ir_icmp(m, IR_ICMP_EQ, pbc, i32c(0)));
            IrVal v = uniform_val ? group_id(0) : tid;
            IrVal bargs[2] = {ir_select(m, elected, v, i32c(0)), ir_const_i8(m, 1)};
            IrVal bc = ir_dxop(m, DXOP_WaveActiveBit, IR_I32, bargs, 2);
            ir_store(m, lds, i32c(0), bc);
            ir_br(m, fb);
            ir_set_block(m, fb); ir_seal(m, fb);
            ir_ret(m);
            ir_optimize(m);
            CHECK(!ir_error(m));
            CHECK(count_dxop(DXOP_WaveActiveBit) == 0u);
            CHECK(count_dxop(DXOP_WaveReadLaneFirst) == (uniform_val ? 0u : 1u));
        }

        // (d) Negative: WaveIsFirstLane() computed before a divergent branch must NOT fold
        //     WaveActiveBitOr inside that branch to WaveReadLaneFirst.
        {
            begin(m);
            IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
            IrVal tid = thread_id(m, 0);
            IrVal first = ir_dxop(m, DXOP_WaveIsFirstLane, IR_VOID, nullptr, 0);
            IrVal div = ir_icmp(m, IR_ICMP_NE, ir_binop(m, IR_AND, tid, i32c(1)), i32c(0));
            IrBlock tb = ir_block(m), fb = ir_block(m);
            ir_cbr(m, div, tb, fb);
            ir_set_block(m, tb); ir_seal(m, tb);
            IrVal bargs[2] = {ir_select(m, first, tid, i32c(0)), ir_const_i8(m, 1)};
            IrVal bc = ir_dxop(m, DXOP_WaveActiveBit, IR_I32, bargs, 2);
            ir_store(m, lds, i32c(0), bc);
            ir_br(m, fb);
            ir_set_block(m, fb); ir_seal(m, fb);
            ir_ret(m);
            ir_optimize(m);
            CHECK(!ir_error(m));
            CHECK(count_dxop(DXOP_WaveActiveBit) == 1u);
            CHECK(count_dxop(DXOP_WaveReadLaneFirst) == 0u);
        }

        // (e) Step 2: F32Range bitcast-magnitude folding, 0x7C00 clamp elision, normal-range integer
        //     RNE rewrite, sign-bit fold (and NaN negative test), and Step 3 Log/Dot2/f16-roundtrip.
        {
            // saturate(x) in [0, 1] -> UMin(..., 0x47800000) and UMin(..., 0x7C00) fold away;
            // NaN test folds away; sign bit stays unless hides_nz & nonneg & never_nan.
            begin(m);
            IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
            IrVal x = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, i32c(0)));
            IrVal sat = ir_dxop(m, DXOP_Saturate, IR_F32, &x, 1);
            IrVal bits = ir_cast(m, IR_BITCAST, IR_I32, sat);
            IrVal mag = ir_binop(m, IR_AND, bits, i32c(0x7FFFFFFFu));
            IrVal exp_b = ir_binop(m, IR_AND, bits, i32c(0x7F800000u));
            IrVal lo_args[2] = {exp_b, i32c(0x38800000u)};
            IrVal e_lo = ir_dxop(m, DXOP_UMax, IR_I32, lo_args, 2);
            IrVal hi_args[2] = {e_lo, i32c(0x47800000u)};
            IrVal e_clamped = ir_dxop(m, DXOP_UMin, IR_I32, hi_args, 2);
            IrVal nan_t = ir_icmp(m, IR_ICMP_UGT, mag, i32c(0x7F800000u));
            ir_store(m, lds, i32c(1), ir_select(m, nan_t, i32c(1), e_clamped));
            // Positive normal constant-bounded value [2.0, 10.0]: integer RNE rewrite + sign=0.
            IrVal fpos = ir_binop(m, IR_FADD, ir_dxop(m, DXOP_Saturate, IR_F32, &x, 1), ir_const_f32(m, 0x40000000u));
            IrVal pbits = ir_cast(m, IR_BITCAST, IR_I32, fpos);
            IrVal psign = ir_binop(m, IR_AND, ir_binop(m, IR_LSHR, pbits, i32c(16)), i32c(0x8000u));
            IrVal pa = ir_binop(m, IR_AND, pbits, i32c(0x7FFFFFFFu));
            IrVal pe = ir_binop(m, IR_AND, pbits, i32c(0x7F800000u));
            IrVal p_pow = ir_binop(m, IR_ADD, pe, i32c(13u << 23));
            IrVal p_sum = ir_cast(m, IR_BITCAST, IR_I32,
                                  ir_binop(m, IR_FADD, ir_cast(m, IR_BITCAST, IR_F32, pa),
                                           ir_cast(m, IR_BITCAST, IR_F32, p_pow)));
            IrVal p_r = ir_binop(m, IR_ADD, ir_binop(m, IR_ADD, ir_binop(m, IR_SUB, p_sum, pe),
                                                     ir_binop(m, IR_LSHR, pe, i32c(13))),
                                 i32c(0xF97E3C00u));
            IrVal clamp_args[2] = {p_r, i32c(0x7C00u)};
            IrVal p_out = ir_binop(m, IR_OR, ir_dxop(m, DXOP_UMin, IR_I32, clamp_args, 2), psign);
            ir_store(m, lds, i32c(2), p_out);
            // Negative test: raw load (may be negative NaN!) must NOT fold sign bit to 0.
            IrVal raw_sign = ir_binop(m, IR_AND, ir_binop(m, IR_LSHR, ir_cast(m, IR_BITCAST, IR_I32, x), i32c(16)),
                                      i32c(0x8000u));
            ir_store(m, lds, i32c(3), raw_sign);
            ir_ret(m);
            ir_optimize(m);
            CHECK(!ir_error(m));
            CHECK(count_dxop(DXOP_UMin) == 0u);
            CHECK(count_op(IR_OP_SELECT) == 0u);
            bool saw_int_rne = false;
            for (u32 b = 0; b < ir_block_count(m); b++)
                for (u32 i = 0; i < ir_inst_count(m, b); i++) {
                    IrInstView iv = ir_inst(m, b, i);
                    u64 c = 0;
                    if (iv.opcode == IR_OP_BINOP && iv.sub == IR_ADD && ir_const_value(m, iv.args[1], &c) &&
                        (u32)c == 0xC8000FFFu)
                        saw_int_rne = true;
                }
            CHECK(saw_int_rne);
        }

        // (f) Step 3: DXOP_Log on [2, 8] -> [1, 3] (finite, never_nan, nonneg), Dot2 finite,
        //     and LegacyF16ToF32(LegacyF32ToF16(saturate(x))) finite in [0, 65504].
        {
            begin(m);
            IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
            IrVal x = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, i32c(0)));
            IrVal sat = ir_dxop(m, DXOP_Saturate, IR_F32, &x, 1);
            IrVal pos = ir_binop(m, IR_FADD, sat, ir_const_f32(m, 0x40000000u)); // [2, 3]
            IrVal lg = ir_dxop(m, DXOP_Log, IR_F32, &pos, 1);
            CHECK((ir_f32_props(m, lg) & (IR_F32_NEVER_NAN | IR_F32_NEVER_INF | IR_F32_NONNEG)) ==
                  (IR_F32_NEVER_NAN | IR_F32_NEVER_INF | IR_F32_NONNEG));
            IrVal dargs[4] = {sat, sat, pos, pos};
            IrVal d2 = ir_dxop(m, DXOP_Dot2, IR_F32, dargs, 4);
            CHECK((ir_f32_props(m, d2) & (IR_F32_NEVER_NAN | IR_F32_NEVER_INF)) ==
                  (IR_F32_NEVER_NAN | IR_F32_NEVER_INF));
            IrVal dargs_pos[4] = {pos, pos, pos, pos};
            IrVal d2p = ir_dxop(m, DXOP_Dot2, IR_F32, dargs_pos, 4);
            CHECK((ir_f32_props(m, d2p) & (IR_F32_NEVER_NAN | IR_F32_NEVER_INF | IR_F32_NONNEG)) ==
                  (IR_F32_NEVER_NAN | IR_F32_NEVER_INF | IR_F32_NONNEG));
            IrVal h = ir_dxop(m, DXOP_LegacyF32ToF16, IR_VOID, &sat, 1);
            IrVal back = ir_dxop(m, DXOP_LegacyF16ToF32, IR_VOID, &h, 1);
            CHECK((ir_f32_props(m, back) & (IR_F32_NEVER_NAN | IR_F32_NEVER_INF)) ==
                  (IR_F32_NEVER_NAN | IR_F32_NEVER_INF));
            ir_store(m, lds, i32c(1), ir_cast(m, IR_BITCAST, IR_I32, lg));
            ir_store(m, lds, i32c(2), ir_cast(m, IR_BITCAST, IR_I32, d2));
            ir_store(m, lds, i32c(3), ir_cast(m, IR_BITCAST, IR_I32, back));
            ir_ret(m);
            ir_optimize(m);
            CHECK(!ir_error(m));
        }

        // (g) Step 4D: post-GVN !zsign_unseen mul_legacy guard folding.
        //     When zero sign IS observed (1.0 / mul_legacy(a, b)), two finite nonneg never-neg-zero
        //     factors drop the guard completely; one negative-possible factor keeps its own zero test.
        {
            begin(m);
            IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 4);
            IrVal u = ir_cast(m, IR_UITOFP, IR_F32, ir_load(m, lds, i32c(0)));
            IrVal raw = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, i32c(1)));
            IrVal fmax_args[2] = {ir_dxop(m, DXOP_Saturate, IR_F32, &raw, 1), ir_const_f32(m, 0u)};
            IrVal f0 = ir_dxop(m, DXOP_FMax, IR_F32, fmax_args, 2);
            // Positive case: mul_legacy(u, f0) with observed zero sign via 1.0 / res.
            IrVal z = ir_const_f32(m, 0u);
            IrVal cond_pos = ir_binop(m, IR_OR, ir_fcmp(m, IR_FCMP_OEQ, u, z), ir_fcmp(m, IR_FCMP_OEQ, f0, z));
            IrVal sel_pos = ir_select(m, cond_pos, z, ir_binop(m, IR_FMUL, u, f0));
            IrVal recip_pos = ir_binop(m, IR_FDIV, ir_const_f32(m, 0x3F800000u), sel_pos);
            ir_store(m, lds, i32c(2), ir_cast(m, IR_BITCAST, IR_I32, recip_pos));
            // Negative case: raw can be negative/Inf/NaN, so guard must remain (at least one zero test).
            IrVal cond_neg = ir_binop(m, IR_OR, ir_fcmp(m, IR_FCMP_OEQ, u, z), ir_fcmp(m, IR_FCMP_OEQ, raw, z));
            IrVal sel_neg = ir_select(m, cond_neg, z, ir_binop(m, IR_FMUL, u, raw));
            IrVal recip_neg = ir_binop(m, IR_FDIV, ir_const_f32(m, 0x3F800000u), sel_neg);
            ir_store(m, lds, i32c(3), ir_cast(m, IR_BITCAST, IR_I32, recip_neg));
            ir_ret(m);
            ir_optimize(m);
            CHECK(!ir_error(m));
            // Exactly 1 mul_legacy select remains (for the negative case; positive case folded away).
            CHECK(count_op(IR_OP_SELECT) == 1u);
            // And the remaining negative-case select still compares `raw` against 0.0.
            CHECK(count_op(IR_OP_FCMP) == 1u || count_dxop(DXOP_FMin) == 1u);
        }

        // (h) Phase 5: exact LegacyF16ToF32 constant folding, int+0.5 NORMAL_NZ, finite |v|>=1,
        //     and sign-only mul_legacy unwrapping in -0.0-oblivious consumers.
        {
            begin(m);
            IrVal h_zero = i32c(0x0000u), h_nzero = i32c(0x8000u);
            IrVal h_one = i32c(0x3C00u), h_ninf = i32c(0xFC00u);
            IrVal h_sub = i32c(0x0001u), h_nan = i32c(0x7E01u);
            u64 bits = 0;
            CHECK(ir_const_value(m, ir_dxop(m, DXOP_LegacyF16ToF32, IR_VOID, &h_zero, 1), &bits) &&
                  bits == 0x00000000u);
            CHECK(ir_const_value(m, ir_dxop(m, DXOP_LegacyF16ToF32, IR_VOID, &h_nzero, 1), &bits) &&
                  bits == 0x80000000u);
            CHECK(ir_const_value(m, ir_dxop(m, DXOP_LegacyF16ToF32, IR_VOID, &h_one, 1), &bits) &&
                  bits == 0x3F800000u);
            CHECK(ir_const_value(m, ir_dxop(m, DXOP_LegacyF16ToF32, IR_VOID, &h_ninf, 1), &bits) &&
                  bits == 0xFF800000u);
            // Subnormal and NaN must remain runtime ops.
            CHECK(!ir_const_value(m, ir_dxop(m, DXOP_LegacyF16ToF32, IR_VOID, &h_sub, 1), &bits));
            CHECK(!ir_const_value(m, ir_dxop(m, DXOP_LegacyF16ToF32, IR_VOID, &h_nan, 1), &bits));

            // sitofp(x) + 0.5f is always finite and |v| >= 0.5f >= 2^-126 (IR_F32_NORMAL_NZ).
            IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, 8);
            IrVal si = ir_cast(m, IR_SITOFP, IR_F32, ir_load(m, lds, i32c(0)));
            IrVal half_shifted = ir_binop(m, IR_FADD, si, ir_const_f32(m, 0x3F000000u));
            CHECK((ir_f32_props(m, half_shifted) & IR_F32_NORMAL_NZ) != 0);
            // u + 1.0f is always finite with |v| >= 1.0f.
            IrVal ui = ir_cast(m, IR_UITOFP, IR_F32, ir_load(m, lds, i32c(1)));
            IrVal ge_one = ir_binop(m, IR_FADD, ui, ir_const_f32(m, 0x3F800000u));
            CHECK(ir_f32_finite_ge_one(m, ge_one));
            CHECK(!ir_f32_finite_ge_one(m, half_shifted));

            // Sign-only mul_legacy select used by BOTH a raw store (observes -0.0, keeps select alive)
            // and a -0.0-oblivious fmad(..., finite_k, 1.0) (unwraps straight to fmul).
            IrVal z = ir_const_f32(m, 0u);
            IrVal raw_f = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, lds, i32c(2)));
            IrVal prod = ir_binop(m, IR_FMUL, raw_f, half_shifted);
            IrVal c = ir_binop(m, IR_OR, ir_fcmp(m, IR_FCMP_OEQ, raw_f, z),
                               ir_fcmp(m, IR_FCMP_OEQ, half_shifted, z));
            IrVal ml = ir_select(m, c, z, prod);
            ir_store(m, lds, i32c(3), ir_cast(m, IR_BITCAST, IR_I32, ml)); // keeps select alive
            IrVal fmad_args[3] = {ml, ir_const_f32(m, 0x40000000u), ir_const_f32(m, 0x3F800000u)};
            IrVal mad = ir_dxop(m, DXOP_FMad, IR_F32, fmad_args, 3);
            ir_store(m, lds, i32c(4), ir_cast(m, IR_BITCAST, IR_I32, mad));
            ir_ret(m);
            ir_optimize(m);
            CHECK(!ir_error(m));
            // Verify FMad's first operand was unwrapped from `ml` (select) directly to an fmul.
            bool unwrapped = false;
            for (u32 bi = 0; bi < ir_block_count(m); bi++)
                for (u32 ii = 0; ii < ir_inst_count(m, bi); ii++) {
                    IrInstView iv = ir_inst(m, bi, ii);
                    if (iv.opcode == IR_OP_DXOP && iv.aux == DXOP_FMad && iv.arg_count == 4) {
                        IrVal arg0 = iv.args[1];
                        for (u32 b2 = 0; b2 < ir_block_count(m); b2++)
                            for (u32 i2 = 0; i2 < ir_inst_count(m, b2); i2++) {
                                IrInstView dv = ir_inst(m, b2, i2);
                                if (dv.value == arg0 && dv.opcode == IR_OP_BINOP && dv.sub == IR_FMUL)
                                    unwrapped = true;
                            }
                    }
                }
            CHECK(unwrapped);
        }
    }

    ir_set_wave_lanes(m, 0);
}

void test_shader_ir() {
    g_m = ir_create();
    test_op_table();
    test_private_lds();
    test_folding();
    test_ssa_diamond();
    test_ssa_loop();
    test_trivial_phi_chain();
    test_numbering_and_dce();
    test_unreachable();
    test_long_dxops();
    test_ssa_multiple_back_edges();
    test_deep_reads();
    test_verify_catches();
    test_dump();
    test_selected_phi_edge();
    test_masked_demand();
    test_masked_phi();
    test_masked_back_edge();
    test_float_choice_bits();
    test_zero_signs();
    test_f32_abs_bound();
    test_legacy_guard_unseen_zero();
    test_phase2_ir_opts();
    test_random_programs();
    test_late_switch();
    test_cfg_cleanup();
    test_loop_pressure();
    test_loop_invariants();
    test_exact_short_loop_folding();
    test_wave_bit_demand();
    test_first_lane_broadcast();
    test_exact_wave_skip_folding();
    test_pool_release();
    test_table_reuse();
    test_speed();
    ir_destroy(g_m);
    g_m = nullptr;
}
