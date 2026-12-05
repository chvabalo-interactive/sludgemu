// LLVM 3.7 module writer for DXIL.
//
// DXIL is LLVM 3.7 bitcode with conventions on top (DXIL.rst in the DirectXShaderCompiler repository):
// scalar SSA instructions, 32-bit pointers, `dx.op.*` intrinsic declarations whose first argument is
// the opcode, and named metadata describing the shader. This writer builds such a module in memory and
// serializes it; it knows the bitcode encoding, not DXIL's rules (dxil_shader.h writes the DXIL
// metadata from a shader description, dxil_container.h wraps the result).
//
// Model:
//   - Types are uniqued: asking twice for i32 gives the same DxilType.
//   - Values (DxilValue) are global variables, functions, constants and instruction results, all in
//     one handle space. Constants are uniqued. Ids in the bitcode are assigned only when the module is
//     written, so constants, declarations and instructions can be created in any order.
//   - One function definition (the entry point, `void()`) with basic blocks. Instructions go to the
//     current block (dxil_set_block) and may be added to any block at any time; blocks are written in
//     creation order, the first one is the entry. Phis must come first in their block; their incoming
//     values are set separately (dxil_phi_incoming) since they may refer to values defined later.
//     Operands may be defined later in the block order (forward references, legal in bitcode).
//   - Metadata: strings, value references, nodes and named nodes, numbered in creation order; nodes
//     attached to instructions by kind name.
//
// Errors (a wrong operand type, an unknown handle, out of memory) do not stop building: the first one
// is recorded and dxil_module_write fails with it, so callers check once at the end.
//
// Not thread safe; one module per worker, reusable with dxil_module_reset.

#pragma once

#include "common/types.h"
#include "shader/dxil/dxil_buffer.h"

typedef u32 DxilType;  // a type; DXIL_NO_TYPE is none
typedef u32 DxilValue; // a value; DXIL_NO_VALUE is none (and the result of void instructions)
typedef u32 DxilBlock; // a basic block of the function definition, 0 = entry
typedef u32 DxilMd;    // a metadata node; DXIL_MD_NULL is the null operand

#define DXIL_NO_TYPE  0xFFFFFFFFu
#define DXIL_NO_VALUE 0u
#define DXIL_MD_NULL  0u

struct DxilModule;

// LLVM instruction opcodes and flags, numbered as the bitcode encodes them.
enum DxilBinOp : u8 {
    DXIL_ADD = 0, // also fadd (float operands)
    DXIL_SUB = 1, // also fsub
    DXIL_MUL = 2, // also fmul
    DXIL_UDIV = 3,
    DXIL_SDIV = 4, // also fdiv
    DXIL_UREM = 5,
    DXIL_SREM = 6, // also frem
    DXIL_SHL = 7,
    DXIL_LSHR = 8,
    DXIL_ASHR = 9,
    DXIL_AND = 10,
    DXIL_OR = 11,
    DXIL_XOR = 12,
};

// Binop flags: integer ops take NUW/NSW (add, sub, mul, shl) or EXACT (div, shr); float ops take the
// fast-math bits (DXC writes all five, "fast", for HLSL float math unless `precise`).
enum DxilBinOpFlags : u8 {
    DXIL_FLAG_NUW = 1,
    DXIL_FLAG_NSW = 2,
    DXIL_FLAG_EXACT = 1,
    DXIL_FAST_UNSAFE_ALGEBRA = 1,
    DXIL_FAST_NO_NANS = 2,
    DXIL_FAST_NO_INFS = 4,
    DXIL_FAST_NO_SIGNED_ZEROS = 8,
    DXIL_FAST_ALLOW_RECIPROCAL = 16,
    DXIL_FAST = 31,
};

enum DxilCastOp : u8 {
    DXIL_TRUNC = 0,
    DXIL_ZEXT = 1,
    DXIL_SEXT = 2,
    DXIL_FPTOUI = 3,
    DXIL_FPTOSI = 4,
    DXIL_UITOFP = 5,
    DXIL_SITOFP = 6,
    DXIL_FPTRUNC = 7,
    DXIL_FPEXT = 8,
    DXIL_PTRTOINT = 9,
    DXIL_INTTOPTR = 10,
    DXIL_BITCAST = 11,
    DXIL_ADDRSPACECAST = 12,
};

// Compare predicates: LLVM's numbering (FCMP 0-15, ICMP 32-41), the same as IrPred in shader/ir.h.
enum DxilPred : u8 {
    DXIL_FCMP_FALSE = 0,
    DXIL_FCMP_OEQ,
    DXIL_FCMP_OGT,
    DXIL_FCMP_OGE,
    DXIL_FCMP_OLT,
    DXIL_FCMP_OLE,
    DXIL_FCMP_ONE,
    DXIL_FCMP_ORD,
    DXIL_FCMP_UNO,
    DXIL_FCMP_UEQ,
    DXIL_FCMP_UGT,
    DXIL_FCMP_UGE,
    DXIL_FCMP_ULT,
    DXIL_FCMP_ULE,
    DXIL_FCMP_UNE,
    DXIL_FCMP_TRUE,
    DXIL_ICMP_EQ = 32,
    DXIL_ICMP_NE,
    DXIL_ICMP_UGT,
    DXIL_ICMP_UGE,
    DXIL_ICMP_ULT,
    DXIL_ICMP_ULE,
    DXIL_ICMP_SGT,
    DXIL_ICMP_SGE,
    DXIL_ICMP_SLT,
    DXIL_ICMP_SLE,
};

enum DxilAtomicOp : u8 {
    DXIL_ATOMIC_XCHG = 0,
    DXIL_ATOMIC_ADD = 1,
    DXIL_ATOMIC_SUB = 2,
    DXIL_ATOMIC_AND = 3,
    DXIL_ATOMIC_NAND = 4,
    DXIL_ATOMIC_OR = 5,
    DXIL_ATOMIC_XOR = 6,
    DXIL_ATOMIC_MAX = 7,
    DXIL_ATOMIC_MIN = 8,
    DXIL_ATOMIC_UMAX = 9,
    DXIL_ATOMIC_UMIN = 10,
};

// Address spaces DXIL uses.
enum DxilAddressSpace : u8 {
    DXIL_AS_DEFAULT = 0, // allocas
    DXIL_AS_DEVICE = 1,
    DXIL_AS_CBUFFER = 2,
    DXIL_AS_GROUPSHARED = 3,
};

// Function attributes (the sets DXIL declarations carry: dx.op functions are "nounwind" plus readnone
// or readonly when the op does not write memory; barriers add noduplicate). The entry may carry
// "waveops-include-helper-lanes" (shader model 6.7 pixel shaders: helper lanes take part in wave ops).
enum DxilFnAttr : u32 {
    DXIL_FN_NOUNWIND = 1,
    DXIL_FN_READNONE = 2,
    DXIL_FN_READONLY = 4,
    DXIL_FN_NODUPLICATE = 8,
    DXIL_FN_WAVE_OPS_INCLUDE_HELPER_LANES = 16,
};

// DXIL's named struct types (%dx.types.*), created with their exact member lists.
enum DxilNamedType : u8 {
    DXIL_TYPE_HANDLE,      // %dx.types.Handle = { i8* }
    DXIL_TYPE_RESBIND,     // %dx.types.ResBind = { i32 lower, i32 upper, i32 space, i8 class }
    DXIL_TYPE_RESPROPS,    // %dx.types.ResourceProperties = { i32, i32 }
    DXIL_TYPE_RESRET_I32,  // %dx.types.ResRet.i32 = { i32 x4, i32 status }
    DXIL_TYPE_RESRET_F32,  // %dx.types.ResRet.f32 = { float x4, i32 }
    DXIL_TYPE_RESRET_I16,  // %dx.types.ResRet.i16 = { i16 x4, i32 }
    DXIL_TYPE_RESRET_F16,  // %dx.types.ResRet.f16 = { half x4, i32 }
    DXIL_TYPE_RESRET_I64,  // %dx.types.ResRet.i64 = { i64 x4, i32 }
    DXIL_TYPE_RESRET_F64,  // %dx.types.ResRet.f64 = { double x4, i32 }
    DXIL_TYPE_CBUFRET_I32, // %dx.types.CBufRet.i32 = { i32 x4 }
    DXIL_TYPE_CBUFRET_F32, // %dx.types.CBufRet.f32 = { float x4 }
    DXIL_TYPE_CBUFRET_I16, // %dx.types.CBufRet.i16 = { i16 x8 }
    DXIL_TYPE_CBUFRET_F16, // %dx.types.CBufRet.f16 = { half x8 }
    DXIL_TYPE_CBUFRET_I64, // %dx.types.CBufRet.i64 = { i64 x2 }
    DXIL_TYPE_CBUFRET_F64, // %dx.types.CBufRet.f64 = { double x2 }
    DXIL_TYPE_DIMENSIONS,  // %dx.types.Dimensions = { i32 x4 }
    DXIL_TYPE_FOURI32,     // %dx.types.fouri32 = { i32 x4 }
    DXIL_TYPE_SPLITDOUBLE, // %dx.types.splitdouble = { i32, i32 }
    DXIL_TYPE_SAMPLEPOS,   // %dx.types.SamplePos = { float, float }
    DXIL_NAMED_TYPE_COUNT,
};

// --- module -------------------------------------------------------------------------------------------

DxilModule* dxil_module_create();
void dxil_module_destroy(DxilModule* m);
// Empties the module for the next shader, keeping its pools' memory.
void dxil_module_reset(DxilModule* m);
// The first error, or nullptr.
const char* dxil_module_error(const DxilModule* m);
// Native 16-bit types (DXC's -enable-16bit-types): selects the data layout with naturally aligned
// i8/i16/half. dxil_shader_metadata sets it from DXIL_FLAG_NATIVE_LOW_PRECISION.
void dxil_module_set_native_16bit(DxilModule* m, bool native);
// Records an error (if none yet), for layers built on the module (metadata, lowering).
void dxil_module_fail(DxilModule* m, const char* format, ...);

// --- types --------------------------------------------------------------------------------------------

DxilType dxil_type_void(DxilModule* m);
DxilType dxil_type_int(DxilModule* m, u32 bits);   // 1, 8, 16, 32, 64
DxilType dxil_type_float(DxilModule* m, u32 bits); // 16 (half), 32, 64
DxilType dxil_type_pointer(DxilModule* m, DxilType pointee, u32 address_space);
DxilType dxil_type_array(DxilModule* m, DxilType element, u32 count);
// A named struct (`name` without the leading %) or, with name nullptr, a literal struct. Named structs
// are uniqued by name.
DxilType dxil_type_struct(DxilModule* m, const char* name, const DxilType* members, u32 count);
DxilType dxil_type_function(DxilModule* m, DxilType result, const DxilType* params, u32 count);
DxilType dxil_type_named(DxilModule* m, DxilNamedType which);

// The ".<type>" suffix of dx.op overload names ("i32", "f32", "f16", ...); "" for void.
const char* dxil_overload_name(const DxilModule* m, DxilType type);
bool dxil_type_is_int(const DxilModule* m, DxilType t, u32 bits);
bool dxil_type_is_float(const DxilModule* m, DxilType t);
// The type of a value.
DxilType dxil_value_type(const DxilModule* m, DxilValue v);

// --- constants ----------------------------------------------------------------------------------------

// An integer constant of `type` (i1..i64); `bits` above the type's width are ignored.
DxilValue dxil_const_int(DxilModule* m, DxilType type, u64 bits);
// A float constant of `type` from its IEEE bits (half: low 16 bits, float: low 32).
DxilValue dxil_const_float(DxilModule* m, DxilType type, u64 bits);
DxilValue dxil_const_undef(DxilModule* m, DxilType type);
DxilValue dxil_const_null(DxilModule* m, DxilType type); // zero / null pointer / zeroinitializer
// A struct or array constant from constant members.
DxilValue dxil_const_aggregate(DxilModule* m, DxilType type, const DxilValue* members, u32 count);
// Shorthands.
DxilValue dxil_const_i1(DxilModule* m, bool v);
DxilValue dxil_const_i8(DxilModule* m, u8 v);
DxilValue dxil_const_i32(DxilModule* m, u32 v);
DxilValue dxil_const_i64(DxilModule* m, u64 v);
DxilValue dxil_const_f32(DxilModule* m, f32 v);

// --- globals and functions ----------------------------------------------------------------------------

// A global variable of `value_type` in `address_space` (its value is a pointer to it). Without an
// initializer it is an external declaration, which is how DXIL declares groupshared memory.
DxilValue dxil_global(DxilModule* m, const char* name, DxilType value_type, u32 address_space, u32 align,
                      DxilValue initializer, bool constant);
// A function declaration with attributes (DxilFnAttr bits); declaring a name twice returns the first.
DxilValue dxil_function_declare(DxilModule* m, const char* name, DxilType function_type, u32 attrs);
// The function definition (exactly one, `void()`, with attributes `attrs`); creates the entry block and
// makes it current.
DxilValue dxil_function_define(DxilModule* m, const char* name, u32 attrs);
// The size in bytes of all groupshared (address space 3) globals: what PSV0 and the validator count.
u32 dxil_groupshared_bytes(const DxilModule* m);

// --- blocks and instructions -------------------------------------------------------------------------

DxilBlock dxil_block(DxilModule* m);
void dxil_set_block(DxilModule* m, DxilBlock b);
DxilBlock dxil_current_block(const DxilModule* m);

DxilValue dxil_binop(DxilModule* m, DxilBinOp op, DxilValue a, DxilValue b, u8 flags = 0);
DxilValue dxil_cast(DxilModule* m, DxilCastOp op, DxilType to, DxilValue v);
DxilValue dxil_cmp(DxilModule* m, DxilPred pred, DxilValue a, DxilValue b); // icmp or fcmp, i1 result
DxilValue dxil_select(DxilModule* m, DxilValue cond, DxilValue if_true, DxilValue if_false);
DxilValue dxil_extract(DxilModule* m, DxilValue aggregate, u32 index);
// A phi with `count` incoming edges, filled in with dxil_phi_incoming (all of them before writing).
DxilValue dxil_phi(DxilModule* m, DxilType type, u32 count);
void dxil_phi_incoming(DxilModule* m, DxilValue phi, u32 index, DxilValue value, DxilBlock from);
// A call; returns the result, or DXIL_NO_VALUE for void functions.
DxilValue dxil_call(DxilModule* m, DxilValue function, const DxilValue* args, u32 count);
// Memory. `align` in bytes (a power of two).
DxilValue dxil_alloca(DxilModule* m, DxilType type, u32 align); // one element, address space 0
DxilValue dxil_load(DxilModule* m, DxilValue pointer, u32 align);
void dxil_store(DxilModule* m, DxilValue pointer, DxilValue value, u32 align);
// getelementptr [inbounds] from `pointer` through `indices` (struct indices must be i32 constants).
DxilValue dxil_gep(DxilModule* m, DxilValue pointer, const DxilValue* indices, u32 count, bool inbounds);
// atomicrmw / cmpxchg, sequentially consistent across threads like DXC's; both return the old value
// (cmpxchg writes the extractvalue of the {value, success} pair itself).
DxilValue dxil_atomic(DxilModule* m, DxilAtomicOp op, DxilValue pointer, DxilValue value);
DxilValue dxil_cmpxchg(DxilModule* m, DxilValue pointer, DxilValue compare, DxilValue value);
// Terminators.
void dxil_br(DxilModule* m, DxilBlock target);
void dxil_cbr(DxilModule* m, DxilValue cond, DxilBlock if_true, DxilBlock if_false);
// `case_values` are integer constants of the condition's type.
void dxil_switch(DxilModule* m, DxilValue value, DxilBlock fallback, const DxilValue* case_values,
                 const DxilBlock* targets, u32 count);
void dxil_ret(DxilModule* m, DxilValue value = DXIL_NO_VALUE);

// --- metadata -----------------------------------------------------------------------------------------

DxilMd dxil_md_string(DxilModule* m, const char* s);
DxilMd dxil_md_value(DxilModule* m, DxilValue v); // a constant or global/function reference
// A node of operands (DXIL_MD_NULL for null operands).
DxilMd dxil_md_node(DxilModule* m, const DxilMd* ops, u32 count);
// A named metadata list (`!name = !{...}`); operands must not be null.
void dxil_md_named(DxilModule* m, const char* name, const DxilMd* ops, u32 count);
// Instruction metadata: `inst` (an instruction's result) gets `node` under the kind named `kind`, e.g.
// "dx.precise" with !{i32 1}. One node per kind and instruction.
void dxil_md_attach(DxilModule* m, DxilValue inst, const char* kind, DxilMd node);
// Shorthands for constants in metadata.
DxilMd dxil_md_i1(DxilModule* m, bool v);
DxilMd dxil_md_i8(DxilModule* m, u8 v);
DxilMd dxil_md_i32(DxilModule* m, u32 v);
DxilMd dxil_md_i64(DxilModule* m, u64 v);

// --- output -------------------------------------------------------------------------------------------

// Serializes the module as LLVM 3.7 bitcode ('BC' 0xC0DE ...) into `out` (appended). False with the
// first error (dxil_module_error) if the module is incomplete or inconsistent.
bool dxil_module_write(DxilModule* m, DxilBytes* out);
// Size statistics of the last write, for measurements.
struct DxilModuleStats {
    u32 types, constants, instructions, blocks, metadata, bitcode_bytes;
};
DxilModuleStats dxil_module_stats(const DxilModule* m);
