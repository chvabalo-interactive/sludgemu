// Lowering the shader IR to DXIL (see dxil_from_ir.h).

#include "shader/dxil/dxil_from_ir.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shader/dxil/dxil_module.h"
#include "shader/dxil_ops.h"
#include "shader/ir.h"

// --- data ----------------------------------------------------------------------------------------------

// A phi written before its incoming values exist (they may come from blocks filled later).
struct PendingPhi {
    DxilValue phi;
    IrBlock block;
    u32 index;
};

// One block of the depth-first walk that orders blocks for filling.
struct DfsFrame {
    const IrBlock* successors;
    u32 successor_count;
    u32 next;
    IrBlock block;
};

// An element pointer already made: later accesses of the same element in blocks its block dominates reuse
// it, as DXC's CSE would (the IR has no pointers, so ir_optimize can't number them).
struct GepCacheEntry {
    u32 array; // ~0u: empty
    DxilValue index;
    DxilValue pointer;
    IrBlock block;
};

#define GEP_CACHE_SIZE 1024

struct DxilLowering {
    DxilModule* module;
    bool precise;
    DxilMd precise_node;        // !{i32 1} of this program's dx.precise attachments, made on first use
    bool mesh_or_amplification; // the program's stage: derivatives there need a flag
    // Per program, kept for the next one.
    DxilArray<DxilValue> values; // IrVal -> DxilValue; DXIL_NO_VALUE until written
    DxilArray<DxilValue> arrays; // IrArray -> its pointer (global or alloca); DXIL_NO_VALUE if unused
    DxilArray<u32> order;        // blocks in fill order (reverse post order)
    DxilArray<DfsFrame> stack;
    DxilArray<u8> marks;
    DxilArray<PendingPhi> phis;
    DxilArray<u32> declared;    // slots of `functions` filled for this program
    DxilArray<DxilValue> cases; // a switch's case constants
    DxilBytes bitcode;
    DxilType types[IR_TYPE_COUNT];
    DxilValue zero; // i32 0, the first index of every array access
    u64 flags;      // shader flags the instructions imply
    IrBlock block;  // the block being filled
    GepCacheEntry gep_cache[GEP_CACHE_SIZE];
    DxilLoweringStats stats;
    char error[256];
    // dx.op declarations by opcode and overload: declared once per program, reused by every call.
    DxilValue functions[DXIL_OPCODE_LIMIT * IR_TYPE_COUNT];
};

// IR operations in the writer's numbering. Float binops use the integer opcode slots (fadd = add,
// fdiv = sdiv, frem = srem): the operand type tells them apart in bitcode.
static const DxilBinOp k_binops[] = {
    DXIL_ADD,  DXIL_SUB, DXIL_MUL, DXIL_UDIV, DXIL_SDIV, DXIL_UREM, DXIL_SREM, DXIL_SHL,  DXIL_LSHR,
    DXIL_ASHR, DXIL_AND, DXIL_OR,  DXIL_XOR,  DXIL_ADD,  DXIL_SUB,  DXIL_MUL,  DXIL_SDIV, DXIL_SREM,
};
static_assert(ARRAY_COUNT(k_binops) == IR_FREM + 1, "one writer opcode per IrBinOp");

static const DxilCastOp k_casts[] = {
    DXIL_TRUNC,  DXIL_ZEXT,   DXIL_SEXT,    DXIL_FPTOUI, DXIL_FPTOSI,
    DXIL_UITOFP, DXIL_SITOFP, DXIL_FPTRUNC, DXIL_FPEXT,  DXIL_BITCAST,
};
static_assert(ARRAY_COUNT(k_casts) == IR_BITCAST + 1, "one writer opcode per IrCastOp");

static const DxilAtomicOp k_atomics[] = {
    DXIL_ATOMIC_XCHG, DXIL_ATOMIC_ADD, DXIL_ATOMIC_SUB, DXIL_ATOMIC_AND,  DXIL_ATOMIC_OR,
    DXIL_ATOMIC_XOR,  DXIL_ATOMIC_MAX, DXIL_ATOMIC_MIN, DXIL_ATOMIC_UMAX, DXIL_ATOMIC_UMIN,
};
static_assert(ARRAY_COUNT(k_atomics) == IR_ATOMIC_UMIN + 1, "one writer opcode per IrAtomicOp");

static_assert((u32)IR_ICMP_SLE == (u32)DXIL_ICMP_SLE && (u32)IR_FCMP_TRUE == (u32)DXIL_FCMP_TRUE,
              "IR and writer predicates share LLVM's numbering");

// --- helpers --------------------------------------------------------------------------------------------

static void fail(DxilLowering* l, const char* format, ...) {
    if (l->error[0])
        return; // the first error is the useful one
    va_list args;
    va_start(args, format);
    vsnprintf(l->error, sizeof l->error, format, args);
    va_end(args);
}

template <typename T> static bool resize_zeroed(DxilArray<T>& a, u32 count) {
    if (!a.reserve(count))
        return false;
    a.count = count;
    memset((void*)a.data, 0, (usize)count * sizeof(T));
    return true;
}

static DxilType lower_type(DxilLowering* l, IrType t) {
    if (l->types[t] != DXIL_NO_TYPE)
        return l->types[t];
    DxilModule* m = l->module;
    DxilType r = DXIL_NO_TYPE;
    switch (t) {
    case IR_VOID:
        r = dxil_type_void(m);
        break;
    case IR_I1:
        r = dxil_type_int(m, 1);
        break;
    case IR_I8:
        r = dxil_type_int(m, 8);
        break;
    case IR_I16:
        r = dxil_type_int(m, 16);
        break;
    case IR_I32:
        r = dxil_type_int(m, 32);
        break;
    case IR_I64:
        r = dxil_type_int(m, 64);
        break;
    case IR_F16:
        r = dxil_type_float(m, 16);
        break;
    case IR_F32:
        r = dxil_type_float(m, 32);
        break;
    case IR_F64:
        r = dxil_type_float(m, 64);
        break;
    case IR_HANDLE:
        r = dxil_type_named(m, DXIL_TYPE_HANDLE);
        break;
    case IR_RESBIND:
        r = dxil_type_named(m, DXIL_TYPE_RESBIND);
        break;
    case IR_RESPROPS:
        r = dxil_type_named(m, DXIL_TYPE_RESPROPS);
        break;
    case IR_RESRET_I32:
        r = dxil_type_named(m, DXIL_TYPE_RESRET_I32);
        break;
    case IR_RESRET_F32:
        r = dxil_type_named(m, DXIL_TYPE_RESRET_F32);
        break;
    case IR_RESRET_F16:
        r = dxil_type_named(m, DXIL_TYPE_RESRET_F16);
        break;
    case IR_RESRET_I16:
        r = dxil_type_named(m, DXIL_TYPE_RESRET_I16);
        break;
    case IR_CBUFRET_I32:
        r = dxil_type_named(m, DXIL_TYPE_CBUFRET_I32);
        break;
    case IR_CBUFRET_F32:
        r = dxil_type_named(m, DXIL_TYPE_CBUFRET_F32);
        break;
    case IR_DIMENSIONS:
        r = dxil_type_named(m, DXIL_TYPE_DIMENSIONS);
        break;
    case IR_FOURI32:
        r = dxil_type_named(m, DXIL_TYPE_FOURI32);
        break;
    case IR_SPLITDOUBLE:
        r = dxil_type_named(m, DXIL_TYPE_SPLITDOUBLE);
        break;
    case IR_SAMPLEPOS:
        r = dxil_type_named(m, DXIL_TYPE_SAMPLEPOS);
        break;
    case IR_I32C: { // the writer has no enum entry for these two; same names and members as DXC's
        DxilType members[2] = {dxil_type_int(m, 32), dxil_type_int(m, 1)};
        r = dxil_type_struct(m, "dx.types.i32c", members, 2);
        break;
    }
    case IR_TWOI32: {
        DxilType members[2] = {dxil_type_int(m, 32), dxil_type_int(m, 32)};
        r = dxil_type_struct(m, "dx.types.twoi32", members, 2);
        break;
    }
    default:
        fail(l, "IR type %u has no DXIL type", t);
        return DXIL_NO_TYPE;
    }
    l->types[t] = r;
    return r;
}

static bool is_float_type(IrType t) {
    return t == IR_F16 || t == IR_F32 || t == IR_F64;
}

static DxilValue scalar_constant(DxilLowering* l, IrType type, u64 bits) {
    DxilType t = lower_type(l, type);
    return is_float_type(type) ? dxil_const_float(l->module, t, bits) : dxil_const_int(l->module, t, bits);
}

// Constants and undefs get their DXIL values before any instruction, so instructions only look up.
static void map_constants(DxilLowering* l, const IrModule* ir) {
    u32 count = ir_value_count(ir);
    for (IrVal v = 1; v < count; v++) {
        IrValueKind kind = ir_value_kind(ir, v);
        if (kind == IR_VALUE_INST)
            continue;
        IrType type = ir_type(ir, v);
        if (kind == IR_VALUE_UNDEF) {
            l->values[v] = dxil_const_undef(l->module, lower_type(l, type));
            continue;
        }
        u32 fields[8];
        u32 field_count = ir_const_fields(ir, v, fields, 8);
        if (field_count) {
            IrType field_types[8];
            DxilValue members[8];
            u32 n = ir_aggregate_fields(type, field_types);
            if (n != field_count) {
                fail(l, "struct constant %%%u of type %u has %u fields", v, type, field_count);
                return;
            }
            for (u32 i = 0; i < n; i++)
                members[i] = scalar_constant(l, field_types[i], fields[i]);
            l->values[v] = dxil_const_aggregate(l->module, lower_type(l, type), members, n);
            continue;
        }
        u64 bits = 0;
        ir_const_value(ir, v, &bits);
        l->values[v] = scalar_constant(l, type, bits);
    }
}

// The DXIL value of an operand. Everything but phi inputs is defined before use in fill order, so a
// missing value means the IR broke dominance (ir_verify would say where).
static DxilValue operand(DxilLowering* l, IrVal v) {
    DxilValue d = l->values.data[v];
    if (d == DXIL_NO_VALUE)
        fail(l, "operand %%%u is used before its definition", v);
    return d;
}

// --- shader flags the instructions imply -------------------------------------------------------------------

static u64 type_flags(IrType t) {
    switch (t) {
    case IR_I64:
        return DXIL_FLAG_INT64;
    case IR_F64:
        return DXIL_FLAG_DOUBLES;
    case IR_I16:
    case IR_F16:
        // The IR's 16-bit types are real 16-bit arithmetic: native low precision (adjusted in
        // dxil_from_ir when the description asks for minimum precision instead).
        return DXIL_FLAG_LOW_PRECISION | DXIL_FLAG_NATIVE_LOW_PRECISION;
    default:
        return 0;
    }
}

// Ops that take implicit derivatives (DXC's OP::IsDxilOpGradient): mesh and amplification shaders that
// use them need their own feature flag.
static bool is_gradient_op(u32 opcode) {
    switch (opcode) {
    case DXOP_Sample:
    case DXOP_SampleBias:
    case DXOP_SampleCmp:
    case DXOP_SampleCmpBias:
    case DXOP_CalculateLOD:
    case DXOP_DerivCoarseX:
    case DXOP_DerivCoarseY:
    case DXOP_DerivFineX:
    case DXOP_DerivFineY:
    case DXOP_WriteSamplerFeedback:
    case DXOP_WriteSamplerFeedbackBias:
        return true;
    default:
        return false;
    }
}

// The argument (counting the opcode) holding the LOD clamp of the sampling calls that take one, 0 for
// others. A clamp (anything but undef) is a resource min-LOD clamp, which the validator counts as a tiled
// resources feature.
static u32 lod_clamp_arg(u32 opcode) {
    switch (opcode) {
    case DXOP_Sample:
        return 10; // handle, sampler, 4 coordinates, 3 offsets
    case DXOP_SampleBias:
    case DXOP_SampleCmp:
        return 11; // ... and the bias or reference
    case DXOP_SampleCmpBias:
        return 12;
    case DXOP_SampleGrad:
        return 16; // ... and 6 gradients
    case DXOP_SampleCmpGrad:
        return 17;
    default:
        return 0;
    }
}

// The first of the three texel offset arguments (the opcode is argument 0) of the sampling and load ops
// whose offsets must be immediate unless the module declares advanced texture ops; 0 for other ops.
// Gathers are not among them: their offsets were always programmable.
static u32 texel_offset_arg(u32 opcode) {
    switch (opcode) {
    case DXOP_Sample:
    case DXOP_SampleBias:
    case DXOP_SampleLevel:
    case DXOP_SampleGrad:
    case DXOP_SampleCmp:
    case DXOP_SampleCmpLevelZero:
    case DXOP_SampleCmpLevel:
    case DXOP_SampleCmpGrad:
    case DXOP_SampleCmpBias:
        return 7; // handle, sampler, 4 coordinates
    case DXOP_TextureLoad:
        return 6; // handle, mip or sample, 3 coordinates
    default:
        return 0;
    }
}

// What an instruction implies, as the validator collects it (DxilShaderFlags.cpp): the types of its
// result and operands, double conversions and divisions, and op-specific features. Each op-specific
// rule was checked against dxil.dll's "Flags must match usage" (tests/dxil_from_ir_test.cpp).
static void collect_flags(DxilLowering* l, const IrModule* ir, const IrInstView& in) {
    u64 f = type_flags(in.type);
    for (u32 a = 0; a < in.arg_count; a++)
        f |= type_flags(ir_type(ir, in.args[a]));
    if (f & DXIL_FLAG_DOUBLES) {
        bool extension = (in.opcode == IR_OP_BINOP && in.sub == IR_FDIV) ||
                         (in.opcode == IR_OP_CAST && in.sub >= IR_FPTOUI && in.sub <= IR_SITOFP) ||
                         (in.opcode == IR_OP_DXOP && in.aux == DXOP_Fma);
        if (extension)
            f |= DXIL_FLAG_DOUBLE_EXTENSIONS;
    }
    if (in.opcode == IR_OP_DXOP) {
        if (dxil_is_wave_op(in.aux))
            f |= DXIL_FLAG_WAVE_OPS;
        if (l->mesh_or_amplification && is_gradient_op(in.aux))
            f |= DXIL_FLAG_DERIVATIVES_IN_MESH;
        // Offsets from registers (an instruction result; constants and undef count as immediate).
        u32 offsets = texel_offset_arg(in.aux);
        for (u32 k = offsets; offsets && k < offsets + 3 && k < in.arg_count; k++)
            if (ir_value_kind(ir, in.args[k]) == IR_VALUE_INST)
                f |= DXIL_FLAG_ADVANCED_TEXTURE_OPS;
        u32 clamp = lod_clamp_arg(in.aux);
        if (clamp && clamp < in.arg_count && ir_value_kind(ir, in.args[clamp]) != IR_VALUE_UNDEF)
            f |= DXIL_FLAG_TILED_RESOURCES;
        switch (in.aux) {
        case DXOP_CreateHandleFromHeap: {
            u64 sampler = 0;
            if (!ir_const_value(ir, in.args[2], &sampler)) // args: opcode, index, sampler, nonuniform
                fail(l, "createHandleFromHeap with a non-constant sampler flag");
            f |= sampler ? DXIL_FLAG_SAMPLER_HEAP : DXIL_FLAG_RESOURCE_HEAP;
            break;
        }
        case DXOP_ViewID:
            f |= DXIL_FLAG_VIEW_ID;
            break;
        case DXOP_AttributeAtVertex:
            f |= DXIL_FLAG_BARYCENTRICS;
            break;
        case DXOP_InnerCoverage:
            f |= DXIL_FLAG_INNER_COVERAGE;
            break;
        case DXOP_Msad:
            f |= DXIL_FLAG_SHADER_EXTENSIONS_11_1;
            break;
        case DXOP_CheckAccessFullyMapped:
            f |= DXIL_FLAG_TILED_RESOURCES;
            break;
        case DXOP_SampleCmpLevel:
        case DXOP_TextureGatherRaw:
            f |= DXIL_FLAG_ADVANCED_TEXTURE_OPS;
            break;
        case DXOP_TextureStoreSample:
            f |= DXIL_FLAG_ADVANCED_TEXTURE_OPS | DXIL_FLAG_WRITEABLE_MSAA;
            break;
        case DXOP_SampleCmpGrad:
        case DXOP_SampleCmpBias:
            f |= DXIL_FLAG_SAMPLECMP_GRADIENT_BIAS;
            break;
        case DXOP_StartVertexLocation:
        case DXOP_StartInstanceLocation:
            f |= DXIL_FLAG_EXTENDED_COMMAND_INFO;
            break;
        case DXOP_AllocateRayQuery:
        case DXOP_GeometryIndex:
            f |= DXIL_FLAG_RAYTRACING_1_1;
            break;
        default:
            break;
        }
    }
    l->flags |= f;
}

// --- declarations
// -------------------------------------------------------------------------------------------

static u32 function_attrs(const DxilOpInfo* op, bool* ok) {
    *ok = true;
    switch (op->attr) {
    case DXIL_ATTR_NONE:
        return DXIL_FN_NOUNWIND;
    case DXIL_ATTR_READNONE:
        return DXIL_FN_NOUNWIND | DXIL_FN_READNONE;
    case DXIL_ATTR_READONLY:
        return DXIL_FN_NOUNWIND | DXIL_FN_READONLY;
    case DXIL_ATTR_NODUPLICATE:
        return DXIL_FN_NOUNWIND | DXIL_FN_NODUPLICATE;
    default:
        *ok = false; // noreturn: ray tracing only, and the writer has no such attribute
        return 0;
    }
}

// dx.op.<class>[.<overload>] for `opcode`, declared on its first call in the program. Ops of one class
// share the declaration (FAbs and Sin both call dx.op.unary.f32), which the writer dedups by name.
static DxilValue dxop_function(DxilLowering* l, u32 opcode, IrType overload) {
    u32 slot = opcode * IR_TYPE_COUNT + overload;
    if (opcode < DXIL_OPCODE_LIMIT && overload < IR_TYPE_COUNT && l->functions[slot])
        return l->functions[slot];
    const DxilOpInfo* op = dxil_op_info(opcode);
    if (!op || overload >= IR_TYPE_COUNT) {
        fail(l, "dx.op %u (overload %u) is not in the op table", opcode, overload);
        return DXIL_NO_VALUE;
    }
    bool ok = false;
    u32 attrs = function_attrs(op, &ok);
    if (!ok) {
        fail(l, "dx.op %s is noreturn, which the DXIL writer cannot declare", op->name);
        return DXIL_NO_VALUE;
    }
    DxilType params[24];
    u32 count = dxil_op_param_count(op) + 1;
    if (count > ARRAY_COUNT(params)) {
        fail(l, "dx.op %s takes %u parameters", op->name, count);
        return DXIL_NO_VALUE;
    }
    params[0] = lower_type(l, IR_I32);
    for (u32 i = 1; i < count; i++)
        params[i] = lower_type(l, dxil_op_param_type(op, i - 1, overload));
    DxilType result = lower_type(l, dxil_op_result_type(op, overload));
    char name[96];
    const char* suffix = dxil_overload_suffix(overload);
    snprintf(name, sizeof name, "dx.op.%s%s%s", op->op_class, suffix[0] ? "." : "", suffix);
    DxilModule* m = l->module;
    DxilValue fn = dxil_function_declare(m, name, dxil_type_function(m, result, params, count), attrs);
    l->functions[slot] = fn;
    l->declared.push(slot);
    return fn;
}

// Arrays the program uses become globals (groupshared) and entry-block allocas (local), so they are
// made before any instruction; arrays nothing accesses any more (dead code) are left out, since every
// groupshared byte counts against the limit.
static void make_arrays(DxilLowering* l, const IrModule* ir) {
    u32 count = ir_array_count(ir);
    if (!resize_zeroed(l->arrays, count) || !count)
        return;
    if (!resize_zeroed(l->marks, count))
        return;
    u32 blocks = ir_block_count(ir);
    for (IrBlock b = 0; b < blocks; b++) {
        u32 n = ir_inst_count(ir, b);
        for (u32 i = 0; i < n; i++) {
            IrInstView in = ir_inst(ir, b, i);
            if (in.opcode >= IR_OP_LOAD && in.opcode <= IR_OP_CMPXCHG && in.aux < count)
                l->marks[in.aux] = 1;
        }
    }
    DxilModule* m = l->module;
    DxilType i32 = lower_type(l, IR_I32);
    for (IrArray a = 0; a < count; a++) {
        if (!l->marks[a])
            continue;
        IrArrayKind kind;
        u32 elements;
        ir_array_info(ir, a, &kind, &elements);
        DxilType type = dxil_type_array(m, i32, elements);
        if (kind == IR_ARRAY_GROUPSHARED) {
            char name[32];
            snprintf(name, sizeof name, "g_shared%u", a);
            l->arrays[a] = dxil_global(m, name, type, DXIL_AS_GROUPSHARED, 4, DXIL_NO_VALUE, false);
        } else if (kind == IR_ARRAY_CONSTANT) {
            // An internal constant global with the data as its initializer, as DXC writes a static
            // const array.
            const u32* data = ir_array_values(ir, a);
            DxilValue* members = l->cases.reserve(elements) ? l->cases.data : nullptr;
            if (!members) {
                fail(l, "out of memory");
                return;
            }
            for (u32 i = 0; i < elements; i++)
                members[i] = dxil_const_i32(m, data[i]);
            char name[32];
            snprintf(name, sizeof name, "g_data%u", a);
            l->arrays[a] = dxil_global(m, name, type, DXIL_AS_DEFAULT, 4,
                                       dxil_const_aggregate(m, type, members, elements), true);
        } else {
            l->arrays[a] = dxil_alloca(m, type, 4);
        }
    }
}

// Blocks in reverse post order of a depth-first walk from the entry: a block's dominators come before
// it, so filling in this order defines every non-phi operand before its use.
static void order_blocks(DxilLowering* l, const IrModule* ir, u32 blocks) {
    l->order.clear();
    l->stack.clear();
    if (!resize_zeroed(l->marks, blocks))
        return;
    l->marks[0] = 1;
    DfsFrame* entry = l->stack.push();
    if (!entry)
        return;
    IrInstView t = ir_inst(ir, 0, ir_inst_count(ir, 0) - 1);
    *entry = {t.blocks, t.block_count, 0, 0};
    while (l->stack.count) {
        DfsFrame& f = l->stack[l->stack.count - 1];
        if (f.next == f.successor_count) {
            l->order.push(f.block);
            l->stack.count--;
            continue;
        }
        IrBlock s = f.successors[f.next++];
        if (l->marks[s])
            continue;
        l->marks[s] = 1;
        IrInstView st = ir_inst(ir, s, ir_inst_count(ir, s) - 1);
        DfsFrame* next = l->stack.push(); // `f` is not used past this point (the push may move it)
        if (!next)
            return;
        *next = {st.blocks, st.block_count, 0, s};
    }
    for (u32 i = 0, j = l->order.count - 1; i < j; i++, j--) {
        u32 tmp = l->order[i];
        l->order[i] = l->order[j];
        l->order[j] = tmp;
    }
    // ir_optimize removes unreachable blocks; any left over still need their instructions.
    for (IrBlock b = 0; b < blocks; b++)
        if (!l->marks[b])
            l->order.push(b);
}

// --- instructions
// -------------------------------------------------------------------------------------------

static DxilValue element_pointer(DxilLowering* l, const IrModule* ir, u32 array, IrVal index) {
    if (array >= l->arrays.count || l->arrays[array] == DXIL_NO_VALUE) {
        fail(l, "access to unknown array %u", array);
        return DXIL_NO_VALUE;
    }
    DxilValue element = operand(l, index);
    GepCacheEntry& e = l->gep_cache[((array * 2654435761u) ^ (element * 40503u)) & (GEP_CACHE_SIZE - 1)];
    if (e.array == array && e.index == element && ir_dominates(ir, e.block, l->block))
        return e.pointer;
    DxilValue indices[2] = {l->zero, element};
    DxilValue pointer = dxil_gep(l->module, l->arrays[array], indices, 2, true);
    e = {array, element, pointer, l->block};
    return pointer;
}

static void lower_block(DxilLowering* l, const IrModule* ir, IrBlock b) {
    DxilModule* m = l->module;
    dxil_set_block(m, b);
    l->block = b;
    u32 count = ir_inst_count(ir, b);
    for (u32 i = 0; i < count && !l->error[0]; i++) {
        IrInstView in = ir_inst(ir, b, i);
        collect_flags(l, ir, in);
        const IrVal* a = in.args;
        DxilValue r = DXIL_NO_VALUE;
        switch (in.opcode) {
        case IR_OP_BINOP: {
            // No fast-math flags: the console's float math keeps NaNs, infinities and signed zeros, and
            // titles rely on it (NaN tests, infinities clamped later).
            r = dxil_binop(m, k_binops[in.sub], operand(l, a[0]), operand(l, a[1]), 0);
            break;
        }
        case IR_OP_ICMP:
        case IR_OP_FCMP:
            r = dxil_cmp(m, (DxilPred)in.sub, operand(l, a[0]), operand(l, a[1]));
            break;
        case IR_OP_SELECT:
            r = dxil_select(m, operand(l, a[0]), operand(l, a[1]), operand(l, a[2]));
            break;
        case IR_OP_CAST:
            if (in.sub == IR_TRUNC && in.type == IR_I1) {
                // DXC lowers bool truncation as `(x & 1) != 0`; Microsoft WARP miscompiles raw
                // `trunc iN %x to i1` as `icmp ne %x, 0`. Emit the canonical form.
                DxilType st = lower_type(l, ir_type(ir, a[0]));
                DxilValue bit = dxil_binop(m, DXIL_AND, operand(l, a[0]), dxil_const_int(m, st, 1), 0);
                r = dxil_cmp(m, DXIL_ICMP_NE, bit, dxil_const_int(m, st, 0));
            } else {
                r = dxil_cast(m, k_casts[in.sub], lower_type(l, in.type), operand(l, a[0]));
            }
            break;
        case IR_OP_EXTRACT:
            r = dxil_extract(m, operand(l, a[0]), in.aux);
            break;
        case IR_OP_PHI: {
            r = dxil_phi(m, lower_type(l, in.type), in.arg_count);
            PendingPhi* p = l->phis.push();
            if (p)
                *p = {r, b, i};
            break;
        }
        case IR_OP_DXOP: {
            DxilValue fn = dxop_function(l, in.aux, in.overload);
            DxilValue args[24];
            if (in.arg_count > ARRAY_COUNT(args)) {
                fail(l, "dx.op %u with %u arguments", in.aux, in.arg_count);
                break;
            }
            for (u32 k = 0; k < in.arg_count; k++)
                args[k] = operand(l, a[k]);
            if (fn != DXIL_NO_VALUE)
                r = dxil_call(m, fn, args, in.arg_count);
            // Precise: float operations get dx.precise, as DXC marks them with -Gis (without it the
            // driver may treat them as fast math, as it may the binops without flags).
            if (l->precise && r != DXIL_NO_VALUE && is_float_type(in.type)) {
                if (l->precise_node == DXIL_MD_NULL) {
                    DxilMd one = dxil_md_i32(m, 1);
                    l->precise_node = dxil_md_node(m, &one, 1);
                }
                dxil_md_attach(m, r, "dx.precise", l->precise_node);
            }
            break;
        }
        case IR_OP_LOAD:
            r = dxil_load(m, element_pointer(l, ir, in.aux, a[0]), 4);
            break;
        case IR_OP_STORE:
            dxil_store(m, element_pointer(l, ir, in.aux, a[0]), operand(l, a[1]), 4);
            break;
        case IR_OP_ATOMIC:
            r = dxil_atomic(m, k_atomics[in.sub], element_pointer(l, ir, in.aux, a[0]), operand(l, a[1]));
            break;
        case IR_OP_CMPXCHG:
            r = dxil_cmpxchg(m, element_pointer(l, ir, in.aux, a[0]), operand(l, a[1]), operand(l, a[2]));
            break;
        case IR_OP_BR:
            dxil_br(m, in.blocks[0]);
            break;
        case IR_OP_CBR:
            dxil_cbr(m, operand(l, a[0]), in.blocks[0], in.blocks[1]);
            break;
        case IR_OP_SWITCH: {
            // Case values are constants of the condition's type; targets follow the fallback, and IR
            // block numbers are the writer's.
            u32 n = in.block_count - 1;
            if (!l->cases.reserve(n))
                break;
            IrType type = ir_type(ir, a[0]);
            for (u32 k = 0; k < n; k++)
                l->cases.data[k] = scalar_constant(l, type, in.cases[k]);
            dxil_switch(m, operand(l, a[0]), in.blocks[0], l->cases.data, in.blocks + 1, n);
            break;
        }
        case IR_OP_RET:
            dxil_ret(m);
            break;
        default:
            fail(l, "IR opcode %u has no lowering", in.opcode);
            break;
        }
        if (in.value) {
            if (r == DXIL_NO_VALUE && !l->error[0])
                fail(l, "writing %%%u in block%u: %s", in.value, b,
                     dxil_module_error(m) ? dxil_module_error(m) : "no value");
            l->values[in.value] = r;
        }
    }
}

// Incoming values and blocks of every phi, now that all values exist.
static void complete_phis(DxilLowering* l, const IrModule* ir) {
    for (u32 p = 0; p < l->phis.count && !l->error[0]; p++) {
        const PendingPhi& phi = l->phis[p];
        IrInstView in = ir_inst(ir, phi.block, phi.index);
        for (u32 k = 0; k < in.arg_count; k++)
            dxil_phi_incoming(l->module, phi.phi, k, operand(l, in.args[k]), in.blocks[k]);
    }
}

// --- interface
// ----------------------------------------------------------------------------------------------

DxilLowering* dxil_lowering_create() {
    DxilLowering* l = (DxilLowering*)calloc(1, sizeof(DxilLowering));
    if (!l)
        return nullptr;
    l->module = dxil_module_create();
    if (!l->module) {
        free(l);
        return nullptr;
    }
    return l;
}

void dxil_lowering_destroy(DxilLowering* l) {
    if (!l)
        return;
    dxil_module_destroy(l->module);
    l->values.release();
    l->arrays.release();
    l->order.release();
    l->stack.release();
    l->marks.release();
    l->phis.release();
    l->declared.release();
    l->cases.release();
    l->bitcode.release();
    free(l);
}

void dxil_lowering_set_precise(DxilLowering* l, bool precise) {
    l->precise = precise;
}

DxilLoweringStats dxil_lowering_stats(const DxilLowering* l) {
    return l->stats;
}

// Empties the per-program state; pools keep their memory.
static void begin_program(DxilLowering* l) {
    dxil_module_reset(l->module);
    for (u32 i = 0; i < l->declared.count; i++)
        l->functions[l->declared[i]] = DXIL_NO_VALUE;
    l->declared.clear();
    l->phis.clear();
    for (u32 t = 0; t < IR_TYPE_COUNT; t++)
        l->types[t] = DXIL_NO_TYPE;
    l->flags = 0;
    l->precise_node = DXIL_MD_NULL;
    l->error[0] = 0;
    memset(l->gep_cache, 0xFF, sizeof l->gep_cache); // array ~0u: empty (values and blocks are per program)
    memset(&l->stats, 0, sizeof l->stats);
}

static bool pools_failed(const DxilLowering* l) {
    return l->values.failed || l->arrays.failed || l->order.failed || l->stack.failed || l->marks.failed ||
           l->phis.failed || l->declared.failed || l->cases.failed || l->bitcode.failed;
}

bool dxil_from_ir(DxilLowering* l, const IrModule* ir, const DxilShaderDesc& desc, DxilHashMode hash,
                  DxilBytes* out, char* error, u32 error_size) {
    begin_program(l);
    DxilModule* m = l->module;
    u32 blocks = ir_block_count(ir);
    if (ir_error(ir))
        fail(l, "the IR has an error: %s", ir_error(ir));
    else if (!ir_is_optimized(ir))
        fail(l, "the IR is not optimized (ir_optimize numbers it for lowering)");
    else if (!blocks)
        fail(l, "the IR has no blocks");

    l->mesh_or_amplification = desc.kind == DXIL_SHADER_MESH || desc.kind == DXIL_SHADER_AMPLIFICATION;
    DxilValue entry = DXIL_NO_VALUE;
    if (!l->error[0] && resize_zeroed(l->values, ir_value_count(ir))) {
        entry = dxil_function_define(m, desc.entry_name ? desc.entry_name : "main",
                                     desc.wave_ops_include_helper_lanes ? DXIL_FN_WAVE_OPS_INCLUDE_HELPER_LANES : 0);
        // IR block b is writer block b: the entry exists, the others are made in order.
        for (IrBlock b = 1; b < blocks; b++)
            dxil_block(m);
        l->zero = dxil_const_i32(m, 0);
        map_constants(l, ir);
        make_arrays(l, ir); // allocas go first in the entry block, which is current
        order_blocks(l, ir, blocks);
        for (u32 i = 0; i < l->order.count && !l->error[0]; i++)
            lower_block(l, ir, l->order[i]);
        complete_phis(l, ir);
    }
    if (!l->error[0] && pools_failed(l))
        fail(l, "out of memory");
    if (!l->error[0] && dxil_module_error(m))
        fail(l, "%s", dxil_module_error(m));

    // The instructions' flags join the description's. Minimum precision stays what the description
    // asked for: the IR's 16-bit types are then its min16 values.
    DxilShaderDesc d = desc;
    u64 implied = l->flags;
    if (desc.flags & DXIL_FLAG_LOW_PRECISION)
        implied &= ~DXIL_FLAG_NATIVE_LOW_PRECISION;
    d.flags |= implied;

    u32 out_size = out->size;
    bool ok = !l->error[0];
    if (ok) {
        l->bitcode.clear();
        ok = dxil_shader_metadata(m, entry, d) && dxil_module_write(m, &l->bitcode);
        if (!ok)
            fail(l, "%s", dxil_module_error(m) ? dxil_module_error(m) : "module write failed");
    }
    if (ok) {
        ok = dxil_write_container(d, l->bitcode.data, l->bitcode.size, dxil_groupshared_bytes(m), hash, out,
                                  l->error, sizeof l->error);
        if (!ok && !l->error[0])
            fail(l, "container write failed");
    }
    if (!ok) {
        out->size = out_size;
        snprintf(error, error_size, "%s", l->error);
        return false;
    }
    DxilModuleStats ms = dxil_module_stats(m);
    l->stats.instructions = ms.instructions;
    l->stats.blocks = ms.blocks;
    l->stats.functions = l->declared.count;
    l->stats.implied_flags = implied & ~desc.flags;
    l->stats.bitcode_bytes = l->bitcode.size;
    return true;
}
