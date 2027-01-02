// Lowering the shader IR to DXIL (shader/dxil/dxil_from_ir.h): the DXIL writer tests' shaders rebuilt
// through the IR builder, then ir_optimize -> dxil_from_ir -> dxil.dll validation -> D3D12 pipeline ->
// GPU results against what the CPU computes:
//   - out[tid] = tid * 3 + 1 through a root UAV and through a heap UAV (heap flag implied), through
//     doubles and in native 16-bit arithmetic (their flags implied too);
//   - a root constant buffer, a loop with phis, a switch, selects, groupshared atomics and barriers,
//     wave ops under [WaveSize(32)], local arrays, i64 and float casts;
//   - a heap texture sampled with a static sampler, plus a root SRV;
//   - float math lowered in precise mode (binops without fast-math flags, dx.precise on dx.op calls);
//   - a mesh shader with a pixel shader, drawn and read back;
//   - a program of several thousand instructions, for the lowering time.
//   - one small program per op that implies a shader flag (msad, residency checks, advanced texture
//     ops, register texel offsets, derivatives in mesh shaders, ...), checked by the validator.
// Also: deterministic output, refusal of unoptimized modules and of ops the writer cannot declare.
// GPU parts are skipped without a shader model 6.6 device; validation without dxil.dll.

#include <math.h>
#include <string.h>

#include "dxil_test_gpu.h"
#include "shader/dxil/dxil_from_ir.h"
#include "shader/dxil_ops.h"
#include "shader/ir.h"
#include "test.h"

// --- building
// -----------------------------------------------------------------------------------------------

static IrModule* g_ir;
static DxilLowering* g_lowering;

static IrVal c32(u32 v) {
    return ir_const_i32(g_ir, v);
}

static IrVal f32c(f32 v) {
    u32 bits;
    memcpy(&bits, &v, 4);
    return ir_const_f32(g_ir, bits);
}

static IrVal op(u32 opcode, IrType overload, const IrVal* args, u32 count) {
    return ir_dxop(g_ir, opcode, overload, args, count);
}

static IrVal binop(IrBinOp o, IrVal a, IrVal b) {
    return ir_binop(g_ir, o, a, b);
}

// A fresh module whose entry block is current (and sealed: nothing branches to it).
static void begin() {
    ir_reset(g_ir);
    IrBlock entry = ir_block(g_ir);
    ir_set_block(g_ir, entry);
    ir_seal(g_ir, entry);
}

static IrVal annotate(IrVal handle, const DxilResource& r) {
    u32 fields[2];
    dxil_resource_properties_fields(r, fields);
    IrVal args[2] = {handle, ir_const_struct(g_ir, IR_RESPROPS, fields, 2)};
    return op(DXOP_AnnotateHandle, IR_VOID, args, 2);
}

static IrVal binding_handle(const DxilResource& r) {
    u32 fields[4];
    dxil_resource_bind_fields(r, fields);
    IrVal args[3] = {ir_const_struct(g_ir, IR_RESBIND, fields, 4), c32(r.lower_bound),
                     ir_const_bool(g_ir, false)};
    return annotate(op(DXOP_CreateHandleFromBinding, IR_VOID, args, 3), r);
}

static IrVal heap_handle(IrVal index, const DxilResource& r) {
    bool sampler = r.resource_class == DXIL_CLASS_SAMPLER;
    IrVal args[3] = {index, ir_const_bool(g_ir, sampler), ir_const_bool(g_ir, false)};
    return annotate(op(DXOP_CreateHandleFromHeap, IR_VOID, args, 3), r);
}

static IrVal thread_id_x() {
    IrVal zero = c32(0);
    return op(DXOP_ThreadId, IR_VOID, &zero, 1);
}

static IrVal flat_thread_id() {
    return op(DXOP_FlattenedThreadIdInGroup, IR_VOID, nullptr, 0);
}

// rawBufferStore of one dword at byte `offset`.
static void store_dword(IrVal handle, IrVal offset, IrVal value) {
    IrVal undef = ir_undef(g_ir, IR_I32);
    IrVal args[9] = {handle, offset, undef, value, undef, undef, undef, c32(1), c32(4)};
    op(DXOP_RawBufferStore, IR_I32, args, 9);
}

static DxilResource raw_uav_u0() {
    DxilResource r = {};
    r.resource_class = DXIL_CLASS_UAV;
    r.kind = DXIL_KIND_RAW_BUFFER;
    r.count = 1;
    return r;
}

static DxilShaderDesc compute_desc(u64 flags, const DxilResource* resources, u32 count) {
    DxilShaderDesc d = {};
    d.kind = DXIL_SHADER_COMPUTE;
    d.sm_minor = 6;
    d.flags = flags;
    d.numthreads[0] = THREADS;
    d.numthreads[1] = d.numthreads[2] = 1;
    d.resources = resources;
    d.resource_count = count;
    return d;
}

// Optimizes and verifies the module, then lowers it with both digests, and once more to check that
// lowering is deterministic (the context's reuse leaves nothing behind).
static bool lower(const char* what, const DxilShaderDesc& desc, DxilBytes out[2]) {
    char error[256];
    ir_optimize(g_ir);
    if (!ir_verify(g_ir, error, sizeof error)) {
        printf("FAIL dxil from ir: %s: the IR does not verify: %s\n", what, error);
        return false;
    }
    for (u32 h = 0; h < 2; h++) {
        if (!dxil_from_ir(g_lowering, g_ir, desc, h ? DXIL_HASH_RETAIL : DXIL_HASH_BYPASS, &out[h], error,
                          sizeof error)) {
            printf("FAIL dxil from ir: %s: %s\n", what, error);
            return false;
        }
    }
    DxilBytes again;
    bool same = dxil_from_ir(g_lowering, g_ir, desc, DXIL_HASH_BYPASS, &again, error, sizeof error) &&
                again.size == out[0].size && !memcmp(again.data, out[0].data, again.size);
    again.release();
    if (!same)
        printf("FAIL dxil from ir: %s: lowering twice gives different bytes\n", what);
    CHECK(same);
    return true;
}

// --- programs
// -------------------------------------------------------------------------------------------------

// out[tid] = tid * 3 + 1 through a root UAV or heap slot 0 (whose heap flag the lowering adds).
static bool build_store(bool from_heap, DxilBytes out[2]) {
    begin();
    DxilResource uav = raw_uav_u0();
    IrVal h = from_heap ? heap_handle(c32(0), uav) : binding_handle(uav);
    IrVal tid = thread_id_x();
    store_dword(h, binop(IR_SHL, tid, c32(2)), binop(IR_ADD, binop(IR_MUL, tid, c32(3)), c32(1)));
    ir_ret(g_ir);
    DxilShaderDesc d =
        from_heap ? compute_desc(0, nullptr, 0) : compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, &uav, 1);
    bool ok = lower(from_heap ? "heap store" : "root store", d, out);
    if (ok && from_heap)
        CHECK(dxil_lowering_stats(g_lowering).implied_flags == DXIL_FLAG_RESOURCE_HEAP);
    return ok;
}

// The same stores in native 16-bit integers: out[tid] = zext(i16(tid) * 3) + 1 (flags implied).
static bool build_store16(DxilBytes out[2]) {
    begin();
    DxilResource uav = raw_uav_u0();
    IrVal h = binding_handle(uav);
    IrVal tid = thread_id_x();
    IrVal narrow = binop(IR_MUL, ir_cast(g_ir, IR_TRUNC, IR_I16, tid), ir_const_i16(g_ir, 3));
    store_dword(h, binop(IR_SHL, tid, c32(2)), binop(IR_ADD, ir_cast(g_ir, IR_ZEXT, IR_I32, narrow), c32(1)));
    ir_ret(g_ir);
    bool ok = lower("16-bit store", compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, &uav, 1), out);
    if (ok)
        CHECK(dxil_lowering_stats(g_lowering).implied_flags ==
              (DXIL_FLAG_LOW_PRECISION | DXIL_FLAG_NATIVE_LOW_PRECISION));
    return ok;
}

// The same stores through doubles: out[tid] = fptoui(fptrunc(fpext(float(tid) * 6) / 2.0)) + 1. The
// division implies the double extensions on top of the doubles flag.
static bool build_store_doubles(DxilBytes out[2]) {
    begin();
    IrModule* m = g_ir;
    DxilResource uav = raw_uav_u0();
    IrVal h = binding_handle(uav);
    IrVal tid = thread_id_x();
    IrVal six = ir_cast(m, IR_FPEXT, IR_F64, binop(IR_FMUL, ir_cast(m, IR_UITOFP, IR_F32, tid), f32c(6.0f)));
    IrVal two = ir_const_f64(m, 0x4000000000000000ull);
    IrVal three = ir_cast(m, IR_FPTRUNC, IR_F32, binop(IR_FDIV, six, two));
    store_dword(h, binop(IR_SHL, tid, c32(2)), binop(IR_ADD, ir_cast(m, IR_FPTOUI, IR_I32, three), c32(1)));
    ir_ret(m);
    bool ok = lower("double store", compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, &uav, 1), out);
    if (ok)
        CHECK(dxil_lowering_stats(g_lowering).implied_flags ==
              (DXIL_FLAG_DOUBLES | DXIL_FLAG_DOUBLE_EXTENSIONS));
    return ok;
}

// Program C (64 threads, waves of 32, constants c[0] = FLOW_X, c[1] = FLOW_Y):
//     first = WaveReadLaneFirst(tid); odd = WaveActiveBallot(tid & 1).x
//     lds[tid] = tid * x; barrier
//     old = atomic add lds[tid ^ 1], 1; barrier      (each slot gets one add: old = (tid ^ 1) * x)
//     swapped = cmpxchg lds[tid], tid * x + 1, 5      (= tid * x + 1)
//     local[k] = table[k] for k < 4; looked_up = local[tid & 3]; mine[tid & 3] = 5 * tid
//     high_half = (zext(tid) * 0x100000001) >> 32; doubled = fptoui(uitofp(tid) * 2.0)
//     halved = sext(-tid) >> 1 (i64, truncated); toward = fptosi(sitofp(-tid) * 0.5)
//     sum = 0 + 1 + ... + (tid & 3)                   (do-while loop: phis on a self-loop)
//     pick = switch (tid & 3) {0: 10, 1: 20, default: 30}
//     high = tid > 31 ? 1000 : 0; low = float(tid) < 16.0 ? 70000 : 0  (selects on icmp and fcmp)
//     out[tid] = the sum of all of them + y
#define FLOW_X 7
#define FLOW_Y 100

static const u32 k_flow_table[4] = {3, 1, 4, 1};

static u32 flow_expected(u32 tid) {
    u32 n = tid & 3;
    u32 pick = n == 0 ? 10 : n == 1 ? 20 : 30;
    u32 halved = (u32)((s32)(0u - tid) >> 1);
    u32 toward = 0u - (tid >> 1);
    return (tid ^ 1) * FLOW_X + tid * FLOW_X + 1 + n * (n + 1) / 2 + pick + (tid > 31 ? 1000 : 0) +
           (tid & ~31u) + 0xAAAAAAAAu + FLOW_Y + k_flow_table[n] + 5 * tid + tid + 2 * tid + halved + toward +
           (tid < 16 ? 70000 : 0);
}

static bool build_flow(DxilBytes out[2]) {
    begin();
    IrModule* m = g_ir;
    DxilResource uav = raw_uav_u0();
    DxilResource cb = {};
    cb.resource_class = DXIL_CLASS_CBV;
    cb.kind = DXIL_KIND_CBUFFER;
    cb.space = 100;
    cb.count = 1;
    cb.size = 32;
    DxilResource resources[2] = {uav, cb};
    IrArray lds = ir_array(m, IR_ARRAY_GROUPSHARED, THREADS);
    IrArray table = ir_array_constant(m, k_flow_table, 4); // an internal constant global
    IrArray mine = ir_array(m, IR_ARRAY_LOCAL, 4);
    IrArray unused = ir_array(m, IR_ARRAY_GROUPSHARED, 1024); // dead: must not reach the module
    (void)unused;
    IrBlock loop = ir_block(m), dispatch = ir_block(m);
    IrBlock case0 = ir_block(m), case1 = ir_block(m), other = ir_block(m), merge = ir_block(m);

    IrVal out_handle = binding_handle(uav);
    IrVal cb_handle = binding_handle(cb);
    IrVal tid = thread_id_x();
    IrVal gi = flat_thread_id();
    // Exercise the guest first-lane idiom through lowering and GPU execution.
    // The CPU oracle still expects the first thread ID of each wave.
    ir_set_wave_lanes(m, 32);
    ir_set_full_wave_votes(m, true);
    IrVal active = ir_const_bool(m, true);
    IrVal ballot = ir_extract(m, op(DXOP_WaveActiveBallot, IR_VOID, &active, 1), 0);
    IrVal bit = op(DXOP_FirstbitLo, IR_I32, &ballot, 1);
    IrVal elected = ir_select(m, ir_icmp(m, IR_ICMP_EQ, bit, c32(~0u)), c32(0), bit);
    IrVal index = op(DXOP_WaveGetLaneIndex, IR_VOID, nullptr, 0);
    IrVal args[] = {ir_select(m, ir_icmp(m, IR_ICMP_EQ, index, elected), tid, c32(0)), c32(1)};
    IrVal first = op(DXOP_WaveActiveBit, IR_I32, args, 2);
    IrVal is_odd = ir_icmp(m, IR_ICMP_NE, binop(IR_AND, tid, c32(1)), c32(0));
    IrVal odd_lanes = ir_extract(m, op(DXOP_WaveActiveBallot, IR_VOID, &is_odd, 1), 0);
    IrVal row_args[2] = {cb_handle, c32(0)};
    IrVal row = op(DXOP_CBufferLoadLegacy, IR_I32, row_args, 2);
    IrVal x = ir_extract(m, row, 0);
    IrVal y = ir_extract(m, row, 1);
    IrVal sync = c32(9); // sync the group + groupshared fence
    IrVal tx = binop(IR_MUL, tid, x);
    ir_store(m, lds, gi, tx);
    op(DXOP_Barrier, IR_VOID, &sync, 1);
    IrVal old = ir_atomic(m, IR_ATOMIC_ADD, lds, binop(IR_XOR, gi, c32(1)), c32(1));
    op(DXOP_Barrier, IR_VOID, &sync, 1);
    IrVal swapped = ir_cmpxchg(m, lds, gi, binop(IR_ADD, tx, c32(1)), c32(5));
    IrVal lane = binop(IR_AND, tid, c32(3));
    IrVal looked_up = ir_load(m, table, lane);
    ir_store(m, mine, lane, binop(IR_MUL, tid, c32(5)));
    IrVal stored = ir_load(m, mine, lane);
    IrVal wide = binop(IR_MUL, ir_cast(m, IR_ZEXT, IR_I64, tid), ir_const_i64(m, 0x100000001ull));
    IrVal high_half = ir_cast(m, IR_TRUNC, IR_I32, binop(IR_LSHR, wide, ir_const_i64(m, 32)));
    IrVal doubled =
        ir_cast(m, IR_FPTOUI, IR_I32, binop(IR_FMUL, ir_cast(m, IR_UITOFP, IR_F32, tid), f32c(2.0f)));
    IrVal negated = binop(IR_SUB, c32(0), tid);
    IrVal halved = ir_cast(m, IR_TRUNC, IR_I32,
                           binop(IR_ASHR, ir_cast(m, IR_SEXT, IR_I64, negated), ir_const_i64(m, 1)));
    IrVal toward =
        ir_cast(m, IR_FPTOSI, IR_I32, binop(IR_FMUL, ir_cast(m, IR_SITOFP, IR_F32, negated), f32c(0.5f)));
    IrVal n1 = binop(IR_ADD, lane, c32(1));
    IrVar vi = ir_var(m, IR_I32), vsum = ir_var(m, IR_I32), vpick = ir_var(m, IR_I32);
    ir_var_write(m, vi, c32(0));
    ir_var_write(m, vsum, c32(0));
    ir_br(m, loop);

    // The loop: i and sum become phis over the entry edge and the back edge.
    ir_set_block(m, loop);
    IrVal i = ir_var_read(m, vi);
    IrVal sum = binop(IR_ADD, ir_var_read(m, vsum), i);
    IrVal i_next = binop(IR_ADD, i, c32(1));
    ir_var_write(m, vi, i_next);
    ir_var_write(m, vsum, sum);
    ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, i_next, n1), loop, dispatch);
    ir_seal(m, loop);

    ir_set_block(m, dispatch);
    ir_seal(m, dispatch);
    u32 cases[2] = {0, 1};
    IrBlock targets[2] = {case0, case1};
    ir_switch(m, lane, other, cases, targets, 2);
    IrBlock arms[3] = {case0, case1, other};
    u32 picks[3] = {10, 20, 30};
    for (u32 k = 0; k < 3; k++) {
        ir_set_block(m, arms[k]);
        ir_seal(m, arms[k]);
        ir_var_write(m, vpick, c32(picks[k]));
        ir_br(m, merge);
    }

    ir_set_block(m, merge);
    ir_seal(m, merge);
    IrVal high = ir_select(m, ir_icmp(m, IR_ICMP_UGT, tid, c32(31)), c32(1000), c32(0));
    IrVal low = ir_select(m, ir_fcmp(m, IR_FCMP_OLT, ir_cast(m, IR_UITOFP, IR_F32, tid), f32c(16.0f)),
                          c32(70000), c32(0));
    IrVal terms[] = {old,
                     swapped,
                     ir_var_read(m, vsum),
                     ir_var_read(m, vpick),
                     high,
                     first,
                     odd_lanes,
                     y,
                     looked_up,
                     stored,
                     high_half,
                     doubled,
                     halved,
                     toward,
                     low};
    IrVal total = c32(0);
    for (u32 t = 0; t < ARRAY_COUNT(terms); t++)
        total = binop(IR_ADD, total, terms[t]);
    store_dword(out_handle, binop(IR_SHL, tid, c32(2)), total);
    ir_ret(m);

    DxilShaderDesc d = compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, resources, 2);
    d.wave_size = 32;
    bool ok = lower("flow", d, out);
    ir_set_wave_lanes(m, 0);
    if (ok)
        CHECK(dxil_lowering_stats(g_lowering).implied_flags == (DXIL_FLAG_WAVE_OPS | DXIL_FLAG_INT64));
    return ok;
}

// Precise mode: out[tid] = fptosi(Round_ne(FMax(float(tid) * 0.5 - 8.0, -2.5))) + 100, the float binops
// without fast-math flags and the dx.op calls marked dx.precise (which the validator checks).
static bool build_precise(DxilBytes out[2]) {
    begin();
    DxilResource uav = raw_uav_u0();
    IrVal h = binding_handle(uav);
    IrVal tid = thread_id_x();
    IrVal x =
        ir_binop(g_ir, IR_FADD, ir_binop(g_ir, IR_FMUL, ir_cast(g_ir, IR_SITOFP, IR_F32, tid), f32c(0.5f)),
                 f32c(-8.0f));
    IrVal max_args[2] = {x, f32c(-2.5f)};
    IrVal m = op(DXOP_FMax, IR_F32, max_args, 2);
    IrVal r = op(DXOP_Round_ne, IR_F32, &m, 1);
    store_dword(h, binop(IR_SHL, tid, c32(2)), binop(IR_ADD, ir_cast(g_ir, IR_FPTOSI, IR_I32, r), c32(100)));
    ir_ret(g_ir);
    dxil_lowering_set_precise(g_lowering, true);
    bool ok = lower("precise", compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, &uav, 1), out);
    dxil_lowering_set_precise(g_lowering, false);
    return ok;
}

// out[tid] = asuint(heap Texture2D[1].SampleLevel(s0 space102, (0.5, 0.5), 0).x) + info[tid] where info
// is a raw root SRV (t0 space101) and heap slot 1 holds a null texture (samples are 0).
static bool build_sample(DxilBytes out[2]) {
    begin();
    IrModule* m = g_ir;
    DxilResource uav = raw_uav_u0();
    DxilResource info = {};
    info.resource_class = DXIL_CLASS_SRV;
    info.kind = DXIL_KIND_RAW_BUFFER;
    info.space = 101;
    info.count = 1;
    DxilResource sampler = {};
    sampler.resource_class = DXIL_CLASS_SAMPLER;
    sampler.kind = DXIL_KIND_SAMPLER;
    sampler.space = 102;
    sampler.count = 1;
    DxilResource texture = {}; // a heap view: only its annotation
    texture.resource_class = DXIL_CLASS_SRV;
    texture.kind = DXIL_KIND_TEXTURE2D;
    texture.component_type = DXIL_COMP_F32;
    texture.component_count = 4;
    DxilResource resources[3] = {uav, info, sampler};

    IrVal out_handle = binding_handle(uav);
    IrVal info_handle = binding_handle(info);
    IrVal sampler_handle = binding_handle(sampler);
    IrVal texture_handle = heap_handle(c32(1), texture);
    IrVal tid = thread_id_x();
    IrVal half = f32c(0.5f), fundef = ir_undef(m, IR_F32), iundef = ir_undef(m, IR_I32);
    IrVal sample_args[10] = {texture_handle, sampler_handle, half,   half,   fundef,
                             fundef,         c32(0),         c32(0), iundef, f32c(0.0f)};
    IrVal texel = op(DXOP_SampleLevel, IR_F32, sample_args, 10);
    IrVal red = ir_cast(m, IR_BITCAST, IR_I32, ir_extract(m, texel, 0));
    IrVal offset = binop(IR_SHL, tid, c32(2));
    IrVal load_args[5] = {info_handle, offset, iundef, c32(1), c32(4)};
    IrVal loaded = ir_extract(m, op(DXOP_RawBufferLoad, IR_I32, load_args, 5), 0);
    store_dword(out_handle, offset, binop(IR_ADD, loaded, red));
    ir_ret(m);
    return lower("sample", compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, resources, 3), out);
}

// --- mesh + pixel
// --------------------------------------------------------------------------------------------
//
// A mesh shader (32 threads) that outputs one triangle covering the viewport: threads 0-2 write a
// vertex, thread 0 the indices and a per-primitive value (PSG1). The pixel shader writes SV_Position.

static const DxilSigElement k_ms_vertices[] = {
    {"SV_Position", 0, DXIL_SEM_POSITION, DXIL_COMP_F32, DXIL_INTERP_LINEAR_NOPERSPECTIVE, 1, 4, 0, 0, 0},
};
static const DxilSigElement k_ms_primitives[] = {
    {"PRIMITIVE_TAG", 0, DXIL_SEM_ARBITRARY, DXIL_COMP_U32, DXIL_INTERP_CONSTANT, 1, 1, 0, 0, 0},
};
static const DxilSigElement k_ps_inputs[] = {
    {"SV_Position", 0, DXIL_SEM_POSITION, DXIL_COMP_F32, DXIL_INTERP_LINEAR_NOPERSPECTIVE, 1, 4, 0, 0, 0},
};
static const DxilSigElement k_ps_outputs[] = {
    {"SV_Target", 0, DXIL_SEM_TARGET, DXIL_COMP_F32, DXIL_INTERP_UNDEFINED, 1, 4, 0, 0, 0},
};

static bool build_ms(DxilBytes out[2]) {
    begin();
    IrModule* m = g_ir;
    IrBlock vertex = ir_block(m), after_vertex = ir_block(m), primitive = ir_block(m), done = ir_block(m);
    IrVal counts[2] = {c32(3), c32(1)};
    op(DXOP_SetMeshOutputCounts, IR_VOID, counts, 2);
    IrVal tid = flat_thread_id();
    ir_cbr(m, ir_icmp(m, IR_ICMP_ULT, tid, c32(3)), vertex, after_vertex);

    // Vertices (-1, -1), (-1, 3), (3, -1): one triangle over the whole viewport.
    ir_set_block(m, vertex);
    ir_seal(m, vertex);
    IrVal fx = ir_select(m, ir_icmp(m, IR_ICMP_EQ, tid, c32(2)), f32c(3.0f), f32c(-1.0f));
    IrVal fy = ir_select(m, ir_icmp(m, IR_ICMP_EQ, tid, c32(1)), f32c(3.0f), f32c(-1.0f));
    IrVal comps[4] = {fx, fy, f32c(0.0f), f32c(1.0f)};
    for (u32 c = 0; c < 4; c++) {
        IrVal args[5] = {c32(0), c32(0), c32(c), comps[c], tid};
        op(DXOP_StoreVertexOutput, IR_F32, args, 5);
    }
    ir_br(m, after_vertex);

    ir_set_block(m, after_vertex);
    ir_seal(m, after_vertex);
    ir_cbr(m, ir_icmp(m, IR_ICMP_EQ, tid, c32(0)), primitive, done);

    ir_set_block(m, primitive);
    ir_seal(m, primitive);
    IrVal indices[4] = {c32(0), c32(0), c32(1), c32(2)};
    op(DXOP_EmitIndices, IR_VOID, indices, 4);
    IrVal tag[5] = {c32(0), c32(0), c32(0), c32(0xC0FFEE), c32(0)};
    op(DXOP_StorePrimitiveOutput, IR_I32, tag, 5);
    ir_br(m, done);

    ir_set_block(m, done);
    ir_seal(m, done);
    ir_ret(m);

    DxilShaderDesc d = {};
    d.kind = DXIL_SHADER_MESH;
    d.sm_minor = 6;
    d.numthreads[0] = 32;
    d.numthreads[1] = d.numthreads[2] = 1;
    d.outputs = {k_ms_vertices, ARRAY_COUNT(k_ms_vertices)};
    d.primitives = {k_ms_primitives, ARRAY_COUNT(k_ms_primitives)};
    d.max_vertices = 3;
    d.max_primitives = 1;
    d.mesh_topology = 2;
    return lower("mesh", d, out);
}

// SV_Target = (SV_Position.xyz, 1).
static bool build_ps(DxilBytes out[2]) {
    begin();
    IrVal undef = ir_undef(g_ir, IR_I32);
    for (u32 c = 0; c < 4; c++) {
        IrVal value = f32c(1.0f);
        if (c < 3) {
            IrVal in_args[4] = {c32(0), c32(0), c32(c), undef};
            value = op(DXOP_LoadInput, IR_F32, in_args, 4);
        }
        IrVal out_args[4] = {c32(0), c32(0), c32(c), value};
        op(DXOP_StoreOutput, IR_F32, out_args, 4);
    }
    ir_ret(g_ir);
    DxilShaderDesc d = {};
    d.kind = DXIL_SHADER_PIXEL;
    d.sm_minor = 6;
    d.inputs = {k_ps_inputs, ARRAY_COUNT(k_ps_inputs)};
    d.outputs = {k_ps_outputs, ARRAY_COUNT(k_ps_outputs)};
    return lower("mesh pixel shader", d, out);
}

// --- a large program ---------------------------------------------------------------------------------------
//
// v = tid, then `steps` arithmetic steps with a diamond (branch on v's low bit, +1 or -1 on each side,
// a phi at the merge through a variable) every 16 steps; out[tid] = v.

static u32 big_step(u32 v, u32 k) {
    switch (k % 4) {
    case 0:
        return v * (2 * k + 3) + k;
    case 1:
        return v ^ (v >> (k % 13 + 1));
    case 2:
        return v + (v << (k % 7 + 1));
    default:
        return (v - k) | (k & 0xF0u);
    }
}

static u32 big_expected(u32 tid, u32 steps) {
    u32 v = tid;
    for (u32 k = 0; k < steps; k++) {
        v = big_step(v, k);
        if (k % 16 == 15)
            v = (v & 1) ? v + 1 : v - 1;
    }
    return v;
}

static void build_big(u32 steps) {
    begin();
    IrModule* m = g_ir;
    DxilResource uav = raw_uav_u0();
    IrVal h = binding_handle(uav);
    IrVal tid = thread_id_x();
    IrVar v = ir_var(m, IR_I32);
    ir_var_write(m, v, tid);
    for (u32 k = 0; k < steps; k++) {
        IrVal x = ir_var_read(m, v);
        switch (k % 4) {
        case 0:
            x = binop(IR_ADD, binop(IR_MUL, x, c32(2 * k + 3)), c32(k));
            break;
        case 1:
            x = binop(IR_XOR, x, binop(IR_LSHR, x, c32(k % 13 + 1)));
            break;
        case 2:
            x = binop(IR_ADD, x, binop(IR_SHL, x, c32(k % 7 + 1)));
            break;
        default:
            x = binop(IR_OR, binop(IR_SUB, x, c32(k)), c32(k & 0xF0u));
            break;
        }
        ir_var_write(m, v, x);
        if (k % 16 == 15) {
            IrBlock odd = ir_block(m), even = ir_block(m), merge = ir_block(m);
            ir_cbr(m, ir_cast(m, IR_TRUNC, IR_I1, x), odd, even);
            ir_set_block(m, odd);
            ir_seal(m, odd);
            ir_var_write(m, v, binop(IR_ADD, ir_var_read(m, v), c32(1)));
            ir_br(m, merge);
            ir_set_block(m, even);
            ir_seal(m, even);
            ir_var_write(m, v, binop(IR_SUB, ir_var_read(m, v), c32(1)));
            ir_br(m, merge);
            ir_set_block(m, merge);
            ir_seal(m, merge);
        }
    }
    store_dword(h, binop(IR_SHL, tid, c32(2)), ir_var_read(m, v));
    ir_ret(m);
}

static f64 seconds_now() {
    LARGE_INTEGER t, f;
    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&f);
    return (f64)t.QuadPart / (f64)f.QuadPart;
}

static u32 count_ir_insts() {
    u32 n = 0;
    for (u32 b = 0; b < ir_block_count(g_ir); b++)
        n += ir_inst_count(g_ir, b);
    return n;
}

// Builds, lowers (timed, cold and warm), validates and, given a GPU, runs the large program.
static void test_large(Gpu* g, IDxcValidator* validator) {
    const u32 steps = 3000;
    f64 t0 = seconds_now();
    build_big(steps);
    f64 t1 = seconds_now();
    ir_optimize(g_ir);
    f64 t2 = seconds_now();
    char error[256];
    CHECK(ir_verify(g_ir, error, sizeof error));
    DxilResource uav = raw_uav_u0();
    DxilShaderDesc d = compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, &uav, 1);
    DxilBytes code;
    f64 cold = 0, best = 1e9;
    const u32 runs = 20;
    bool ok = true;
    for (u32 r = 0; r < runs && ok; r++) {
        code.clear();
        f64 s = seconds_now();
        ok = dxil_from_ir(g_lowering, g_ir, d, DXIL_HASH_BYPASS, &code, error, sizeof error);
        f64 e = (seconds_now() - s) * 1000.0;
        if (r == 0)
            cold = e;
        best = e < best ? e : best;
    }
    if (!ok)
        printf("FAIL dxil from ir: large program: %s\n", error);
    CHECK(ok);
    if (!ok) {
        code.release();
        return;
    }
    DxilLoweringStats st = dxil_lowering_stats(g_lowering);
    CHECK(st.instructions > 5000);
    printf("dxil from ir: %u steps = %u IR instructions in %u blocks -> %u DXIL instructions, %u bytes "
           "of bitcode; IR build %.2f ms, optimize %.2f ms, lowering + container %.2f ms (first %.2f ms)\n",
           steps, count_ir_insts(), ir_block_count(g_ir), st.instructions, st.bitcode_bytes,
           (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, best, cold);
    if (validator)
        CHECK(dxil_validate(validator, "large program", code));
    if (g && g->bypass) {
        u32 out[THREADS];
        bool ran = run_compute(*g, "large program", code, BIND_ROOT_UAV, nullptr, out);
        CHECK(ran);
        u32 wrong = 0;
        for (u32 t = 0; ran && t < THREADS; t++)
            if (out[t] != big_expected(t, steps) && wrong++ < 4)
                printf("FAIL dxil from ir: large program: out[%u] = %u, expected %u\n", t, out[t],
                       big_expected(t, steps));
        CHECK(wrong == 0);
    }
    code.release();
}

// --- flags implied by single ops
// --------------------------------------------------------------------------------
//
// One small compute (or mesh) program per op-specific rule, validated only: dxil.dll recomputes the
// flags from the module and rejects any difference ("Flags must match usage").

enum OpFlagCase : u32 {
    OF_MSAD,
    OF_CHECK_ACCESS,
    OF_SAMPLE_CMP_LEVEL,
    OF_SAMPLE_CMP_GRAD,
    OF_GATHER_RAW,
    OF_STORE_SAMPLE,
    OF_RAY_QUERY,
    OF_SAMPLE_OFFSET, // register texel offsets...
    OF_SAMPLE_LEVEL_OFFSET,
    OF_SAMPLE_GRAD_OFFSET,
    OF_SAMPLE_CMP_LZ_OFFSET,
    OF_LOAD_OFFSET,
    OF_GATHER_OFFSET, // ...which gathers always allowed
    OF_MESH_DERIVATIVE,
    OF_MESH_SAMPLE,
    OF_MESH_LOD,
    OF_COUNT
};

struct OpFlagTest {
    const char* name;
    u64 implied; // beyond the heap flags the texture cases need
};

static const OpFlagTest k_op_flag_tests[OF_COUNT] = {
    {"msad", DXIL_FLAG_SHADER_EXTENSIONS_11_1},
    {"checkAccessFullyMapped", DXIL_FLAG_TILED_RESOURCES},
    {"sampleCmpLevel", DXIL_FLAG_ADVANCED_TEXTURE_OPS},
    {"sampleCmpGrad", DXIL_FLAG_SAMPLECMP_GRADIENT_BIAS},
    {"textureGatherRaw", DXIL_FLAG_ADVANCED_TEXTURE_OPS},
    {"textureStoreSample", DXIL_FLAG_ADVANCED_TEXTURE_OPS | DXIL_FLAG_WRITEABLE_MSAA},
    {"allocateRayQuery", DXIL_FLAG_RAYTRACING_1_1},
    {"sample with register offset", DXIL_FLAG_ADVANCED_TEXTURE_OPS},
    {"sampleLevel with register offset", DXIL_FLAG_ADVANCED_TEXTURE_OPS},
    {"sampleGrad with register offset", DXIL_FLAG_ADVANCED_TEXTURE_OPS},
    {"sampleCmpLevelZero with register offset", DXIL_FLAG_ADVANCED_TEXTURE_OPS},
    {"textureLoad with register offset", DXIL_FLAG_ADVANCED_TEXTURE_OPS},
    {"textureGather with register offset", 0},
    {"derivative in a mesh shader", DXIL_FLAG_DERIVATIVES_IN_MESH},
    {"sample in a mesh shader", DXIL_FLAG_DERIVATIVES_IN_MESH},
    {"calculateLOD in a mesh shader", DXIL_FLAG_DERIVATIVES_IN_MESH},
};

static DxilResource heap_texture(DxilResourceClass resource_class, DxilResourceKind kind,
                                 DxilComponentType component_type) {
    DxilResource r = {};
    r.resource_class = resource_class;
    r.kind = kind;
    r.component_type = component_type;
    r.component_count = 4;
    if (kind == DXIL_KIND_TEXTURE2DMS)
        r.sample_count = 4;
    return r;
}

// An i32 the program stores: what op `c` computes in compute shader cases.
static IrVal op_flag_value(OpFlagCase c, IrVal tid) {
    IrModule* m = g_ir;
    IrVal fz = f32c(0.0f), half = f32c(0.5f), fundef = ir_undef(m, IR_F32), iundef = ir_undef(m, IR_I32);
    IrVal reg = binop(IR_AND, tid, c32(3)); // an offset from a register
    DxilResource smp = {};
    smp.resource_class = DXIL_CLASS_SAMPLER;
    smp.kind = DXIL_KIND_SAMPLER;
    smp.comparison = c == OF_SAMPLE_CMP_LEVEL || c == OF_SAMPLE_CMP_GRAD || c == OF_SAMPLE_CMP_LZ_OFFSET;
    IrVal t = heap_handle(c32(1), heap_texture(DXIL_CLASS_SRV, DXIL_KIND_TEXTURE2D,
                                               c == OF_GATHER_RAW ? DXIL_COMP_U32 : DXIL_COMP_F32));
    IrVal s = heap_handle(c32(0), smp);
    IrVal r = IR_NONE;
    switch (c) {
    case OF_MSAD: {
        IrVal a[3] = {tid, c32(0x01020304), c32(5)};
        return op(DXOP_Msad, IR_I32, a, 3);
    }
    case OF_CHECK_ACCESS: {
        // Mixed raw data users can share a float load, but the access status is
        // always i32 and must go directly to CheckAccessFullyMapped.
        IrVal a[5] = {binding_handle(raw_uav_u0()), c32(0), iundef, c32(7), c32(4)};
        IrVal raw = op(DXOP_RawBufferLoad, IR_I32, a, 5);
        IrVal status = ir_extract(m, raw, 4);
        IrVal mapped = op(DXOP_CheckAccessFullyMapped, IR_I32, &status, 1);
        IrVal x = ir_cast(m, IR_BITCAST, IR_F32, ir_extract(m, raw, 0));
        IrVal y = ir_cast(m, IR_BITCAST, IR_F32, ir_extract(m, raw, 1));
        IrVal sum = ir_cast(m, IR_BITCAST, IR_I32, binop(IR_FADD, x, y));
        return ir_select(m, mapped, sum, ir_extract(m, raw, 2));
    }
    case OF_RAY_QUERY: {
        IrVal flags = c32(0);
        return op(DXOP_AllocateRayQuery, IR_VOID, &flags, 1);
    }
    case OF_STORE_SAMPLE: {
        IrVal ms = heap_handle(c32(2), heap_texture(DXIL_CLASS_UAV, DXIL_KIND_TEXTURE2DMS, DXIL_COMP_F32));
        IrVal a[10] = {ms, c32(0), c32(0), iundef, fz, fz, fz, fz, ir_const_i8(m, 15), c32(0)};
        op(DXOP_TextureStoreSample, IR_F32, a, 10);
        return tid;
    }
    case OF_GATHER_RAW: {
        IrVal a[8] = {t, s, half, half, fundef, fundef, c32(0), c32(0)};
        return ir_extract(m, op(DXOP_TextureGatherRaw, IR_I32, a, 8), 0);
    }
    case OF_SAMPLE_CMP_LEVEL: {
        IrVal a[11] = {t, s, half, half, fundef, fundef, c32(0), c32(0), iundef, half, fz};
        r = op(DXOP_SampleCmpLevel, IR_F32, a, 11);
        break;
    }
    case OF_SAMPLE_CMP_GRAD: {
        IrVal a[17] = {t,    s,  half, half,   fundef, fundef, c32(0), c32(0), iundef,
                       half, fz, fz,   fundef, fz,     fz,     fundef, fundef};
        r = op(DXOP_SampleCmpGrad, IR_F32, a, 17);
        break;
    }
    case OF_SAMPLE_OFFSET: {
        IrVal a[10] = {t, s, half, half, fundef, fundef, reg, c32(0), iundef, fundef};
        r = op(DXOP_Sample, IR_F32, a, 10);
        break;
    }
    case OF_SAMPLE_LEVEL_OFFSET: {
        IrVal a[10] = {t, s, half, half, fundef, fundef, c32(0), reg, iundef, fz};
        r = op(DXOP_SampleLevel, IR_F32, a, 10);
        break;
    }
    case OF_SAMPLE_GRAD_OFFSET: {
        IrVal a[16] = {t,      s,  half, half,   fundef, fundef, reg,    c32(0),
                       iundef, fz, fz,   fundef, fz,     fz,     fundef, fundef};
        r = op(DXOP_SampleGrad, IR_F32, a, 16);
        break;
    }
    case OF_SAMPLE_CMP_LZ_OFFSET: {
        IrVal a[10] = {t, s, half, half, fundef, fundef, reg, c32(0), iundef, half};
        r = op(DXOP_SampleCmpLevelZero, IR_F32, a, 10);
        break;
    }
    case OF_LOAD_OFFSET: {
        IrVal a[8] = {t, c32(0), c32(1), c32(1), iundef, reg, c32(0), iundef};
        r = op(DXOP_TextureLoad, IR_F32, a, 8);
        break;
    }
    case OF_GATHER_OFFSET: {
        IrVal a[9] = {t, s, half, half, fundef, fundef, reg, c32(0), c32(0)};
        r = op(DXOP_TextureGather, IR_F32, a, 9);
        break;
    }
    default:
        return tid;
    }
    return ir_cast(m, IR_FPTOUI, IR_I32, ir_extract(m, r, 0));
}

// A mesh shader writing one vertex whose x comes from a derivative-taking op.
static void build_op_flag_mesh(OpFlagCase c) {
    IrModule* m = g_ir;
    IrVal counts[2] = {c32(1), c32(0)};
    op(DXOP_SetMeshOutputCounts, IR_VOID, counts, 2);
    IrVal x = ir_cast(m, IR_UITOFP, IR_F32, flat_thread_id());
    if (c == OF_MESH_DERIVATIVE) {
        x = op(DXOP_DerivCoarseX, IR_F32, &x, 1);
    } else {
        DxilResource smp = {};
        smp.resource_class = DXIL_CLASS_SAMPLER;
        smp.kind = DXIL_KIND_SAMPLER;
        IrVal t = heap_handle(c32(1), heap_texture(DXIL_CLASS_SRV, DXIL_KIND_TEXTURE2D, DXIL_COMP_F32));
        IrVal s = heap_handle(c32(0), smp);
        IrVal fundef = ir_undef(m, IR_F32), iundef = ir_undef(m, IR_I32);
        if (c == OF_MESH_SAMPLE) {
            IrVal a[10] = {t, s, x, x, fundef, fundef, c32(0), c32(0), iundef, fundef};
            x = ir_extract(m, op(DXOP_Sample, IR_F32, a, 10), 0);
        } else {
            IrVal a[6] = {t, s, x, x, fundef, ir_const_bool(m, true)};
            x = op(DXOP_CalculateLOD, IR_F32, a, 6);
        }
    }
    IrVal comps[4] = {x, f32c(0.0f), f32c(0.0f), f32c(1.0f)};
    for (u32 k = 0; k < 4; k++) {
        IrVal args[5] = {c32(0), c32(0), c32(k), comps[k], c32(0)};
        op(DXOP_StoreVertexOutput, IR_F32, args, 5);
    }
}

static u32 test_implied_op_flags(IDxcValidator* validator) {
    u32 validated = 0;
    DxilResource uav = raw_uav_u0();
    const u64 heap_flags = DXIL_FLAG_RESOURCE_HEAP | DXIL_FLAG_SAMPLER_HEAP;
    for (u32 c = 0; c < OF_COUNT; c++) {
        const OpFlagTest& test = k_op_flag_tests[c];
        bool mesh = c >= OF_MESH_DERIVATIVE;
        begin();
        DxilShaderDesc d;
        if (mesh) {
            build_op_flag_mesh((OpFlagCase)c);
            d = {};
            d.kind = DXIL_SHADER_MESH;
            d.numthreads[0] = 32;
            d.numthreads[1] = d.numthreads[2] = 1;
            d.outputs = {k_ms_vertices, ARRAY_COUNT(k_ms_vertices)};
            d.primitives = {k_ms_primitives, ARRAY_COUNT(k_ms_primitives)};
            d.max_vertices = 3;
            d.max_primitives = 1;
            d.mesh_topology = 2;
        } else {
            IrVal tid = thread_id_x();
            IrVal value = op_flag_value((OpFlagCase)c, tid);
            store_dword(binding_handle(uav), binop(IR_SHL, tid, c32(2)), value);
            d = compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, &uav, 1);
        }
        ir_ret(g_ir);
        d.sm_minor = 8; // the newest ops among the cases
        DxilBytes out[2];
        if (lower(test.name, d, out)) {
            if (c == OF_CHECK_ACCESS) {
                u32 fields = 0;
                for (u32 j = 0; j < ir_inst_count(g_ir, 0); ++j) {
                    IrInstView in = ir_inst(g_ir, 0, j);
                    if (in.opcode == IR_OP_EXTRACT) {
                        CHECK(in.type == (in.aux == 4 ? IR_I32 : IR_F32));
                        fields |= 1u << in.aux;
                    }
                }
                CHECK(fields == 0x17);
            }
            u64 implied = dxil_lowering_stats(g_lowering).implied_flags & ~heap_flags;
            if (implied != test.implied)
                printf("FAIL dxil from ir: %s implies flags 0x%llx, expected 0x%llx\n", test.name,
                       (unsigned long long)implied, (unsigned long long)test.implied);
            CHECK(implied == test.implied);
            bool valid = validator && dxil_validate(validator, test.name, out[0]);
            CHECK(valid || !validator);
            validated += valid;
        }
        out[0].release();
        out[1].release();
    }
    return validated;
}

// --- refusals
// ---------------------------------------------------------------------------------------------------

static void test_refusals() {
    char error[256];
    DxilBytes code;
    DxilResource uav = raw_uav_u0();
    DxilShaderDesc d = compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, &uav, 1);

    // Not optimized: the module is not numbered for reading yet.
    begin();
    store_dword(binding_handle(uav), c32(0), thread_id_x());
    ir_ret(g_ir);
    CHECK(!dxil_from_ir(g_lowering, g_ir, d, DXIL_HASH_BYPASS, &code, error, sizeof error));
    CHECK(strstr(error, "not optimized") != nullptr);
    CHECK(code.size == 0);

    // A noreturn op (ray tracing): the writer has no attribute for it.
    begin();
    op(DXOP_IgnoreHit, IR_VOID, nullptr, 0);
    ir_ret(g_ir);
    ir_optimize(g_ir);
    CHECK(!dxil_from_ir(g_lowering, g_ir, d, DXIL_HASH_BYPASS, &code, error, sizeof error));
    CHECK(strstr(error, "noreturn") != nullptr);
    CHECK(code.size == 0);
    code.release();
}

// --- the test
// -------------------------------------------------------------------------------------------------

static void check_output(const char* what, const u32* out, u32 (*expected)(u32)) {
    u32 wrong = 0;
    for (u32 t = 0; t < THREADS; t++)
        if (out[t] != expected(t) && wrong++ < 4)
            printf("FAIL dxil from ir: %s: out[%u] = 0x%x, expected 0x%x\n", what, t, out[t], expected(t));
    CHECK(wrong == 0);
}

// A device capability a run needs.
enum Need { NEED_NOTHING, NEED_WAVE32, NEED_NATIVE16, NEED_DOUBLES };

static bool device_has(const Gpu& g, Need need) {
    switch (need) {
    case NEED_WAVE32:
        return g.wave32;
    case NEED_NATIVE16:
        return g.native16;
    case NEED_DOUBLES:
        return g.doubles;
    default:
        return true;
    }
}

static u32 store_expected(u32 tid) {
    return tid * 3 + 1;
}

static u32 sample_expected(u32 tid) {
    return INFO_VALUE(tid);
}

static u32 precise_expected(u32 tid) {
    f32 m = (f32)tid * 0.5f - 8.0f;
    m = m > -2.5f ? m : -2.5f;
    return (u32)((s32)rintf(m) + 100); // the C runtime rounds to nearest even
}

// Exhaustive GPU bit-exact test for compacted legacy multiply guards (`FMin(FAbs(a), FAbs(b)) == 0.0`)
// across all 121 combinations of +/-0, +/-subnorm, +/-1, +/-Inf, +/-qNaN, +sNaN, and for canonical
// `IR_TRUNC -> IR_I1` lowering (bit 0 only, not != 0).
static void test_mul_legacy_and_trunc_gpu(Gpu* g, IDxcValidator* validator) {
    static const u32 k_cases[11] = {
        0x00000000u, // +0.0
        0x80000000u, // -0.0
        0x00000001u, // +min subnormal
        0x80000001u, // -min subnormal
        0x3F800000u, // +1.0
        0xBF800000u, // -1.0
        0x7F800000u, // +Inf
        0xFF800000u, // -Inf
        0x7FC00000u, // +qNaN
        0xFFC00000u, // -qNaN
        0x7F800001u, // +sNaN
    };

    // Part 1: mul_legacy compacted guard on all 121 pairs (two dispatches of 64 via cbuffer offset).
    {
        begin();
        IrModule* m = g_ir;
        DxilResource uav = raw_uav_u0();
        DxilResource cb = {};
        cb.resource_class = DXIL_CLASS_CBV;
        cb.kind = DXIL_KIND_CBUFFER;
        cb.space = 100;
        cb.count = 1;
        cb.size = 32;
        DxilResource resources[2] = {uav, cb};
        IrArray table = ir_array_constant(m, k_cases, 11);
        IrVal out_h = binding_handle(uav);
        IrVal cb_h = binding_handle(cb);
        IrVal tid = thread_id_x();
        IrVal row_args[2] = {cb_h, c32(0)};
        IrVal base = ir_extract(m, op(DXOP_CBufferLoadLegacy, IR_I32, row_args, 2), 0);
        IrVal pair = binop(IR_ADD, base, tid);
        IrVal safe = ir_select(m, ir_icmp(m, IR_ICMP_ULT, pair, c32(121)), pair, c32(0));
        IrVal ai = binop(IR_UDIV, safe, c32(11));
        IrVal bi = binop(IR_UREM, safe, c32(11));
        IrVal a = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, table, ai));
        IrVal b = ir_cast(m, IR_BITCAST, IR_F32, ir_load(m, table, bi));
        IrVal zero = ir_const_f32(m, 0);
        IrVal guard = binop(IR_OR, ir_fcmp(m, IR_FCMP_OEQ, a, zero), ir_fcmp(m, IR_FCMP_OEQ, b, zero));
        IrVal res = ir_select(m, guard, zero, binop(IR_FMUL, a, b));
        store_dword(out_h, binop(IR_SHL, tid, c32(2)), ir_cast(m, IR_BITCAST, IR_I32, res));
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        u32 n_fmin = 0, n_fabs = 0, n_fcmp = 0;
        for (u32 blk = 0; blk < ir_block_count(m); blk++)
            for (u32 i = 0; i < ir_inst_count(m, blk); i++) {
                IrInstView in = ir_inst(m, blk, i);
                if (in.opcode == IR_OP_DXOP && in.aux == DXOP_FMin)
                    n_fmin++;
                if (in.opcode == IR_OP_DXOP && in.aux == DXOP_FAbs)
                    n_fabs++;
                if (in.opcode == IR_OP_FCMP)
                    n_fcmp++;
            }
        CHECK(n_fmin == 1 && n_fabs == 2 && n_fcmp == 1);

        DxilShaderDesc d = compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, resources, 2);
        DxilBytes code;
        char error[256];
        bool ok = dxil_from_ir(g_lowering, m, d, g && g->bypass ? DXIL_HASH_BYPASS : DXIL_HASH_RETAIL,
                               &code, error, sizeof error);
        CHECK(ok);
        if (ok && validator)
            CHECK(dxil_validate(validator, "mul_legacy matrix", code));
        if (ok && g) {
            u32 wrong = 0;
            for (u32 base_idx = 0; base_idx < 121; base_idx += THREADS) {
                u32 constants[8] = {base_idx};
                u32 out[THREADS] = {};
                bool ran = run_compute(*g, "mul_legacy matrix", code, BIND_ROOT_UAV_AND_CONSTANTS,
                                       constants, out);
                CHECK(ran);
                for (u32 t = 0; ran && t < THREADS && base_idx + t < 121; t++) {
                    u32 idx = base_idx + t;
                    u32 ab = k_cases[idx / 11], bb = k_cases[idx % 11];
                    u32 got = out[t];
                    auto is_z = [](u32 u) { return (u & 0x7FFFFFFFu) == 0; };
                    auto is_sub = [](u32 u) { return (u & 0x7F800000u) == 0 && (u & 0x007FFFFFu) != 0; };
                    auto is_n = [](u32 u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; };
                    bool match = false;
                    if (is_z(ab) || is_z(bb)) {
                        match = (got == 0x00000000u); // exact +0.0 even against Inf/NaN/-0
                    } else if (is_n(ab) || is_n(bb)) {
                        // Under FTZ a subnormal flushes to zero, so legacy zero-wins forces +0.0.
                        match = is_n(got) || ((is_sub(ab) || is_sub(bb)) && got == 0x00000000u);
                    } else {
                        f32 af, bf;
                        memcpy(&af, &ab, 4);
                        memcpy(&bf, &bb, 4);
                        f32 prod = af * bf;
                        u32 pb;
                        memcpy(&pb, &prod, 4);
                        if (is_sub(ab) || is_sub(bb))
                            match = (got == pb) || (got == 0x00000000u); // denorm-preserve or FTZ zero-wins
                        else
                            match = (got == pb);
                    }
                    if (!match && wrong++ < 6)
                        printf("FAIL dxil from ir: mul_legacy(0x%08x, 0x%08x) = 0x%08x\n", ab, bb, got);
                }
            }
            CHECK(wrong == 0);
        }
        code.release();
    }

    // Part 2: IR_TRUNC -> IR_I1 must test bit 0 only (not `!= 0`).
    {
        begin();
        IrModule* m = g_ir;
        DxilResource uav = raw_uav_u0();
        IrVal out_h = binding_handle(uav);
        IrVal tid = thread_id_x();
        IrVal hi = binop(IR_ADD, c32(0xFFFFFFE0u), binop(IR_SUB, tid, c32(32)));
        IrVal v = ir_select(m, ir_icmp(m, IR_ICMP_UGE, tid, c32(32)), hi, tid);
        IrVal bit0 = ir_cast(m, IR_TRUNC, IR_I1, v);
        IrVal res = ir_select(m, bit0, c32(0x11111111u), c32(0x22222222u));
        store_dword(out_h, binop(IR_SHL, tid, c32(2)), res);
        ir_ret(m);
        ir_optimize(m);
        CHECK(!ir_error(m));
        DxilShaderDesc d = compute_desc(DXIL_FLAG_RAW_STRUCTURED_BUFFERS, &uav, 1);
        DxilBytes code;
        char error[256];
        bool ok = dxil_from_ir(g_lowering, m, d, g && g->bypass ? DXIL_HASH_BYPASS : DXIL_HASH_RETAIL,
                               &code, error, sizeof error);
        CHECK(ok);
        if (ok && validator)
            CHECK(dxil_validate(validator, "trunc i1", code));
        if (ok && g) {
            u32 out[THREADS] = {};
            bool ran = run_compute(*g, "trunc i1", code, BIND_ROOT_UAV, nullptr, out);
            CHECK(ran);
            u32 wrong = 0;
            for (u32 t = 0; ran && t < THREADS; t++) {
                u32 v_exp = t >= 32 ? (0xFFFFFFE0u + (t - 32)) : t;
                u32 exp = (v_exp & 1u) ? 0x11111111u : 0x22222222u;
                if (out[t] != exp && wrong++ < 4)
                    printf("FAIL dxil from ir: trunc i1(0x%08x) = 0x%08x, expected 0x%08x\n", v_exp, out[t],
                           exp);
            }
            CHECK(wrong == 0);
        }
        code.release();
    }
}

void test_dxil_from_ir() {
    g_ir = ir_create();
    g_lowering = dxil_lowering_create();
    enum : u32 {
        S_STORE_ROOT,
        S_STORE_HEAP,
        S_STORE16,
        S_STORE_DOUBLES,
        S_FLOW,
        S_SAMPLE,
        S_PRECISE,
        S_MS,
        S_PS,
        S_COUNT
    };
    static const char* const k_names[S_COUNT] = {"ir_store_root",    "ir_store_heap", "ir_store16",
                                                 "ir_store_doubles", "ir_flow",       "ir_sample",
                                                 "ir_precise",       "ir_ms",         "ir_ps"};
    DxilBytes code[S_COUNT][2];
    bool built[S_COUNT];
    built[S_STORE_ROOT] = build_store(false, code[S_STORE_ROOT]);
    built[S_STORE_HEAP] = build_store(true, code[S_STORE_HEAP]);
    built[S_STORE16] = build_store16(code[S_STORE16]);
    built[S_STORE_DOUBLES] = build_store_doubles(code[S_STORE_DOUBLES]);
    built[S_FLOW] = build_flow(code[S_FLOW]);
    built[S_SAMPLE] = build_sample(code[S_SAMPLE]);
    built[S_PRECISE] = build_precise(code[S_PRECISE]);
    built[S_MS] = build_ms(code[S_MS]);
    built[S_PS] = build_ps(code[S_PS]);
    for (u32 s = 0; s < S_COUNT; s++)
        CHECK(built[s]);

    // dxil.dll: zero validation errors, and its digest equals our retail hash.
    u32 validated = 0, runs = 0, pipelines = 0;
    DxcCreateInstanceProc create_validator = dxc_entry(L"dxil.dll");
    IDxcValidator* validator = nullptr;
    if (!create_validator || FAILED(create_validator(CLSID_DxcValidator, IID_PPV_ARGS(&validator))))
        validator = nullptr;
    if (validator) {
        for (u32 s = 0; s < S_COUNT; s++) {
            if (!built[s])
                continue;
            dxil_dump(k_names[s], code[s][0]);
            bool valid = dxil_validate(validator, k_names[s], code[s][0]);
            CHECK(valid);
            validated += valid;
            DxilBytes signed_copy;
            signed_copy.append(code[s][1].data, code[s][1].size);
            if (dxil_validate(validator, k_names[s], signed_copy, true))
                CHECK(memcmp(signed_copy.data + 4, code[s][1].data + 4, 16) == 0);
            signed_copy.release();
        }
    } else {
        printf("skip dxil from ir validation: no dxil.dll\n");
    }

    // The runtime and the GPU, with the digest the runtime takes.
    Gpu g = {};
    const char* why = "";
    bool gpu = gpu_init(g, &why);
    if (gpu) {
        u32 h = g.bypass ? 0 : 1;
        u32 out[THREADS];
        struct Run {
            u32 shader;
            Binding binding;
            u32 (*expected)(u32);
            Need needs;
        };
        static const Run k_runs[] = {
            {S_STORE_ROOT, BIND_ROOT_UAV, store_expected, NEED_NOTHING},
            {S_STORE_HEAP, BIND_HEAP, store_expected, NEED_NOTHING},
            {S_STORE16, BIND_ROOT_UAV, store_expected, NEED_NATIVE16},
            {S_STORE_DOUBLES, BIND_ROOT_UAV, store_expected, NEED_DOUBLES},
            {S_FLOW, BIND_ROOT_UAV_AND_CONSTANTS, flow_expected, NEED_WAVE32},
            {S_SAMPLE, BIND_SAMPLE, sample_expected, NEED_NOTHING},
            {S_PRECISE, BIND_ROOT_UAV, precise_expected, NEED_NOTHING},
        };
        u32 constants[8] = {FLOW_X, FLOW_Y};
        for (u32 r = 0; r < ARRAY_COUNT(k_runs); r++) {
            const Run& run = k_runs[r];
            if (!built[run.shader])
                continue;
            if (!device_has(g, run.needs)) {
                printf("skip dxil from ir %s: not supported by this device\n", k_names[run.shader]);
                continue;
            }
            bool ran = run_compute(g, k_names[run.shader], code[run.shader][h], run.binding, constants, out);
            CHECK(ran);
            if (ran)
                check_output(k_names[run.shader], out, run.expected);
            runs += ran;
        }
        if (g.mesh && built[S_MS] && built[S_PS]) {
            f32 pixels[MESH_TARGET_SIZE * MESH_TARGET_SIZE * 4];
            bool ran = run_mesh(g, "ir mesh", code[S_MS][h], code[S_PS][h], pixels);
            CHECK(ran);
            u32 wrong = 0;
            for (u32 y = 0; ran && y < MESH_TARGET_SIZE; y++)
                for (u32 x = 0; x < MESH_TARGET_SIZE; x++) {
                    const f32* p = pixels + (y * MESH_TARGET_SIZE + x) * 4;
                    if ((p[0] != x + 0.5f || p[1] != y + 0.5f || p[2] != 0.0f || p[3] != 1.0f) && wrong++ < 4)
                        printf("FAIL dxil from ir: mesh pixel (%u, %u) = (%g, %g, %g, %g)\n", x, y, p[0],
                               p[1], p[2], p[3]);
                }
            CHECK(wrong == 0);
            pipelines += ran;
        } else if (!g.mesh) {
            printf("skip dxil from ir mesh draw: no mesh shaders\n");
        }
    } else {
        printf("skip dxil from ir GPU runs: %s\n", why);
    }

    test_large(gpu ? &g : nullptr, validator);
    test_mul_legacy_and_trunc_gpu(gpu ? &g : nullptr, validator);
    u32 flag_cases = test_implied_op_flags(validator);
    test_refusals();
    gpu_release(g);
    if (validator)
        validator->Release();
    printf("dxil from ir: %u shaders validated (+%u single-op flag cases), %u compute runs, %u mesh draws\n",
           validated, flag_cases, runs, pipelines);
    for (u32 s = 0; s < S_COUNT; s++)
        for (u32 h = 0; h < 2; h++)
            code[s][h].release();
    dxil_lowering_destroy(g_lowering);
    ir_destroy(g_ir);
}
