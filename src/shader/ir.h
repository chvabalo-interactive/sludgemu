// The shader IR: what the translator builds from console programs and the DXIL backend writes out.
//
// A thin SSA layer over DXIL's own semantics (LLVM 3.7 instructions and dx.op intrinsics), so lowering
// to DXIL is one to one. The translator writes registers as variables (ir_var_read/ir_var_write) and the
// builder turns them into SSA values as it goes (Braun et al., "Simple and Efficient Construction of SSA
// Form", CC 2013): blocks are created up front from the console block graph, filled in order, and
// sealed once all their predecessors are known. Building folds what it can (constants, identities,
// bitcast pairs, selects on known conditions, compares of broadcast masks) and numbers pure values
// within a block; ir_optimize then removes dead code and numbers pure values along the dominator tree.
//
// Values are typed scalars (DXIL is scalar): i1 conditions, i32 register bits, i64, f32 and f64 for
// arithmetic (registers stay i32 and float math goes through bitcasts, which folding cancels), and the
// DXIL aggregate types that some dx.op calls return, read with ir_extract. Resources are handles made by
// dx.op calls (createHandleFromHeap/annotateHandle, createHandleFromBinding); groupshared memory and
// local arrays are i32 arrays addressed by element.
//
// Plain data, no device, no allocation per instruction: everything lives in a few growable pools owned
// by the IrModule. One module per program; not thread safe (one per worker).

#pragma once

#include "common/types.h"

struct Text;

typedef u32 IrVal;   // a value; IR_NONE is no value
typedef u32 IrBlock; // a basic block; IR_NO_BLOCK is none
typedef u32 IrVar;   // a variable (a console register, spill slot, ...) the builder turns into SSA
typedef u32 IrArray; // an i32 array: groupshared memory or a function-local array

#define IR_NONE     0u
#define IR_NO_BLOCK 0xFFFFFFFFu

enum IrType : u8 {
    IR_VOID,
    IR_I1,
    IR_I8, // only as dx.op parameters (column indices, write masks); see ir_const_i8
    IR_I16,
    IR_I32,
    IR_I64,
    IR_F16,
    IR_F32,
    IR_F64,
    // DXIL's named types, which dx.op calls take and return.
    IR_HANDLE,      // %dx.types.Handle
    IR_RESBIND,     // %dx.types.ResBind {i32 lower, i32 upper, i32 space, i8 class}
    IR_RESPROPS,    // %dx.types.ResourceProperties {i32, i32}
    IR_RESRET_I32,  // %dx.types.ResRet.i32 {i32 x4, i32 status}
    IR_RESRET_F32,  // %dx.types.ResRet.f32 {f32 x4, i32 status}
    IR_RESRET_F16,  // %dx.types.ResRet.f16
    IR_RESRET_I16,  // %dx.types.ResRet.i16
    IR_CBUFRET_I32, // %dx.types.CBufRet.i32 {i32 x4}
    IR_CBUFRET_F32, // %dx.types.CBufRet.f32 {f32 x4}
    IR_DIMENSIONS,  // %dx.types.Dimensions {i32 x4}
    IR_FOURI32,     // %dx.types.fouri32 {i32 x4} (ballots)
    IR_SPLITDOUBLE, // %dx.types.splitdouble {i32, i32}
    IR_SAMPLEPOS,   // %dx.types.SamplePos {f32, f32}
    IR_I32C,        // %dx.types.i32c {i32, i1} (UAddc/USubb: carry and borrow)
    IR_TWOI32, // %dx.types.twoi32 {i32, i32} (IMul/UMul/UDiv: high and low words, quotient and remainder)
    IR_TYPE_COUNT,
};

enum IrBinOp : u8 {
    IR_ADD,
    IR_SUB,
    IR_MUL,
    IR_UDIV,
    IR_SDIV,
    IR_UREM,
    IR_SREM,
    IR_SHL,
    IR_LSHR,
    IR_ASHR,
    IR_AND,
    IR_OR,
    IR_XOR,
    IR_FADD,
    IR_FSUB,
    IR_FMUL,
    IR_FDIV,
    IR_FREM,
};

enum IrCastOp : u8 {
    IR_TRUNC,
    IR_ZEXT,
    IR_SEXT,
    IR_FPTOUI,
    IR_FPTOSI,
    IR_UITOFP,
    IR_SITOFP,
    IR_FPTRUNC,
    IR_FPEXT,
    IR_BITCAST,
};

// LLVM's predicate numbering (FCMP 0-15, ICMP 32-41), as bitcode records take them.
enum IrPred : u8 {
    IR_FCMP_FALSE = 0,
    IR_FCMP_OEQ,
    IR_FCMP_OGT,
    IR_FCMP_OGE,
    IR_FCMP_OLT,
    IR_FCMP_OLE,
    IR_FCMP_ONE,
    IR_FCMP_ORD,
    IR_FCMP_UNO,
    IR_FCMP_UEQ,
    IR_FCMP_UGT,
    IR_FCMP_UGE,
    IR_FCMP_ULT,
    IR_FCMP_ULE,
    IR_FCMP_UNE,
    IR_FCMP_TRUE,
    IR_ICMP_EQ = 32,
    IR_ICMP_NE,
    IR_ICMP_UGT,
    IR_ICMP_UGE,
    IR_ICMP_ULT,
    IR_ICMP_ULE,
    IR_ICMP_SGT,
    IR_ICMP_SGE,
    IR_ICMP_SLT,
    IR_ICMP_SLE,
};

enum IrAtomicOp : u8 {
    IR_ATOMIC_XCHG,
    IR_ATOMIC_ADD,
    IR_ATOMIC_SUB,
    IR_ATOMIC_AND,
    IR_ATOMIC_OR,
    IR_ATOMIC_XOR,
    IR_ATOMIC_SMAX,
    IR_ATOMIC_SMIN,
    IR_ATOMIC_UMAX,
    IR_ATOMIC_UMIN,
};

enum IrArrayKind : u8 {
    IR_ARRAY_GROUPSHARED, // addrspace(3) global
    IR_ARRAY_LOCAL,       // a function-local alloca (indexed registers)
    IR_ARRAY_CONSTANT,    // read-only data (ir_array_constant): an internal constant global
};

// What a dx.op call does, from the op table (shader/dxil_ops.inc), which drives folding, value numbering
// and dead code removal: readnone calls are pure, readonly ones read memory (numbered only between
// writes), others have side effects and are never removed.
enum IrOpAttr : u8 {
    IR_OP_READNONE,
    IR_OP_READONLY,
    IR_OP_SIDE_EFFECTS,
};

struct IrModule;

// --- module ---------------------------------------------------------------------------------------------

IrModule* ir_create();
void ir_destroy(IrModule* m);
// Empties the module for the next program, keeping its pools' memory.
void ir_reset(IrModule* m);
// Frees every pool's capacity (what ir_reset keeps), allocating nothing, and returns the capacity
// freed (counted in the same pass). The module must be ir_reset before reuse (the next translation
// always does); destroying or releasing again after this is safe and returns 0. For a worker going
// idle, so a finished program's high-water pools do not stay committed for the process's life.
u64 ir_release_pools(IrModule* m);
// The first building error (wrong operand types, an instruction after a terminator, ...), or nullptr.
// Building goes on after one (results are undef), so a front end can check once at the end.
const char* ir_error(const IrModule* m);
// Float folding with fast-math assumptions (no NaNs, infinities or signed zeros), which is what the DXIL
// backend's default float flags declare: x + 0 is x, x * 0 and mad(0, y, z)'s product are 0. Off by default
// (only exact identities are folded); a setting of the module that ir_reset keeps.
void ir_set_fast_math(IrModule* m, bool fast);
// The number of lanes every wave of the program has (a WaveSize the DXIL declares), 0 if unknown (the
// default): compares of values derived from the lane index fold where the range decides them. A setting
// of the module that ir_reset keeps.
 void ir_set_wave_lanes(IrModule* m, u32 lanes);

// Per-program guarantees, cleared by ir_reset. Pixel shaders need helper participation
// before a false wave vote implies a false predicate in every executing lane.
void ir_set_full_wave_votes(IrModule* m, bool full);
void ir_set_single_wave_group(IrModule* m, bool single);

// --- constants and types ----------------------------------------------------------------------------------

IrVal ir_const_bool(IrModule* m, bool v);
IrVal ir_const_i8(IrModule* m, u8 v);
IrVal ir_const_i16(IrModule* m, u16 v);
IrVal ir_const_i32(IrModule* m, u32 v);
IrVal ir_const_i64(IrModule* m, u64 v);
IrVal ir_const_f16(IrModule* m, u16 bits);
IrVal ir_const_f32(IrModule* m, u32 bits);
IrVal ir_const_f64(IrModule* m, u64 bits);
IrVal ir_undef(IrModule* m, IrType type);
// A constant of a DXIL aggregate (IR_RESBIND, IR_RESPROPS), from its fields' values.
IrVal ir_const_struct(IrModule* m, IrType type, const u32* fields, u32 count);

IrType ir_type(const IrModule* m, IrVal v);
// The constant's bits (zero extended) if `v` is an integer, float or bool constant.
bool ir_const_value(const IrModule* m, IrVal v, u64* bits);
// Proven low zero bits of an integer value before sealing.
bool ir_known_aligned(const IrModule* m, IrVal v, u32 bits);
// The fields of a struct constant (ir_const_struct), at most `max` of them: how many it has, 0 if `v` is
// not one.
u32 ir_const_fields(const IrModule* m, IrVal v, u32* fields, u32 max);

// Bit-exact f32 value properties proven statically from constants and producing instructions.
enum IrF32Prop : u32 {
    IR_F32_NEVER_NAN = 1u << 0,
    IR_F32_NEVER_INF = 1u << 1,
    IR_F32_NEVER_NEG_ZERO = 1u << 2, // bit pattern is never 0x80000000
    IR_F32_NEVER_ZERO = 1u << 3,     // bit pattern is neither +0.0 nor -0.0
    IR_F32_NONNEG = 1u << 4,         // sign bit 0 whenever non-NaN (implies IR_F32_NEVER_NEG_ZERO)
    IR_F32_NORMAL_NZ = 1u << 5,      // finite, never NaN, |v| >= 2^-126 (nonzero under FTZ and denorm)
};
u32 ir_f32_props(const IrModule* m, IrVal v);
// True when `v` is neither -0.0 nor a negative subnormal (which flushes to -0.0 under FTZ), so
// (+0.0) + v === (-0.0) + v in every float mode. Independent of zero-sign selects dropped by ir_optimize.
bool ir_f32_hides_neg_zero(const IrModule* m, IrVal v);
// True when `v` is proven finite (never NaN, never Inf) and |v| >= 1.0f under every float mode.
bool ir_f32_finite_ge_one(const IrModule* m, IrVal v);
// Returns operand `arg_index` (0-based after the dx.op opcode constant) if `v` is a call to `dxop_aux`.
IrVal ir_dxop_arg(const IrModule* m, IrVal v, u32 dxop_aux, u32 arg_index);
// Examine a float select, including an i32 register select bitcast to f32.
// Arms retain their original scalar type; no IR is emitted on a failed match.
bool ir_f32_select_bits(const IrModule* m, IrVal v, IrVal* condition, IrVal* yes, IrVal* no);


// --- blocks and control flow ----------------------------------------------------------------------------
//
// The entry block is the first one created. Every block ends with exactly one terminator.

IrBlock ir_block(IrModule* m);
void ir_set_block(IrModule* m, IrBlock b); // where instructions go from now on
IrBlock ir_current_block(const IrModule* m);
// All predecessors of `b` are known (their terminators are emitted): its incomplete phis get operands.
void ir_seal(IrModule* m, IrBlock b);

void ir_br(IrModule* m, IrBlock target);
void ir_cbr(IrModule* m, IrVal cond, IrBlock if_true, IrBlock if_false);
void ir_switch(IrModule* m, IrVal value, IrBlock fallback, const u32* cases, const IrBlock* targets,
               u32 count);
void ir_ret(IrModule* m);

// --- variables (SSA construction) ------------------------------------------------------------------------

IrVar ir_var(IrModule* m, IrType type);
void ir_var_write(IrModule* m, IrVar var, IrVal value);
// Record a virtual block's register definitions. The predicate also guards speculative
// resource accesses. Drain all writes before routing the block's outgoing edges.
void ir_begin_writes(IrModule* m, IrVal predicate);
IrVal ir_write_predicate(const IrModule* m);
bool ir_take_write(IrModule* m, IrVar* var, IrVal* before, IrVal* after);
// The variable's value at the current position; undef if it was never written on some path.
IrVal ir_var_read(IrModule* m, IrVar var);

// --- instructions ----------------------------------------------------------------------------------------
//
// Builders fold and number values: the result may be an existing value or a constant.

IrVal ir_binop(IrModule* m, IrBinOp op, IrVal a, IrVal b);
IrVal ir_icmp(IrModule* m, IrPred pred, IrVal a, IrVal b);
IrVal ir_fcmp(IrModule* m, IrPred pred, IrVal a, IrVal b);
IrVal ir_select(IrModule* m, IrVal cond, IrVal if_true, IrVal if_false);
// Simplifies a pure lane-local i1 expression assuming `fact == val` (e.g., dropping redundant EXEC terms
// from mask predicates under active EXEC). Never touches memory, wave, quad, or derivative operations.
IrVal ir_simplify_under(IrModule* m, IrVal v, IrVal fact, bool val);
IrVal ir_cast(IrModule* m, IrCastOp op, IrType to, IrVal v);
IrVal ir_extract(IrModule* m, IrVal aggregate, u32 index);

// A call of dx.op `opcode` (DXIL's numbering) with `overload` (the type the op is overloaded on, IR_VOID
// for ops without one). The opcode constant is added as the first argument by the builder; `args` are
// the rest. The result type comes from the op table. Convenience for the front end: IR_VOID also selects
// the only overload of ops that have exactly one (threadId is i32), and integer constant arguments are
// converted to the parameter's type (an i32 constant passed for an i8 column index becomes i8).
IrVal ir_dxop(IrModule* m, u32 opcode, IrType overload, const IrVal* args, u32 count);
// ir_dxop for a readonly op reading memory that nothing writes while the program runs (a buffer only the
// host fills): numbered like a pure value, across blocks along the dominator tree, instead of only between
// side effects in one block. The caller vouches for the memory; any other op is an error.
IrVal ir_dxop_invariant(IrModule* m, u32 opcode, IrType overload, const IrVal* args, u32 count);

// Arrays of i32, addressed by element index (an i32 value).
IrArray ir_array(IrModule* m, IrArrayKind kind, u32 elements);
// A constant array holding `values` (copied): data embedded in a program. Loads of a constant index fold to
// the element, others are numbered as pure values; writing to it is a building error.
IrArray ir_array_constant(IrModule* m, const u32* values, u32 elements);
IrVal ir_load(IrModule* m, IrArray array, IrVal index);
void ir_store(IrModule* m, IrArray array, IrVal index, IrVal value);
IrVal ir_atomic(IrModule* m, IrAtomicOp op, IrArray array, IrVal index, IrVal value);  // the old value
IrVal ir_cmpxchg(IrModule* m, IrArray array, IrVal index, IrVal compare, IrVal value); // the old value

// --- passes ---------------------------------------------------------------------------------------------

// Dead code removal and dominator-scoped value numbering of pure values; folds selects of selects on the
// same condition. Call once the program is built (every block sealed and terminated).
void ir_optimize(IrModule* m);
// Checks structure and types (every block terminated, operands defined before use on all paths,
// types match); false with a reason.
bool ir_verify(const IrModule* m, char* error, u32 error_size);
// Readable listing, LLVM-like, for debugging and tests.
void ir_dump(const IrModule* m, Text* out);

// --- reading the module (for the DXIL backend) ------------------------------------------------------------
//
// After ir_optimize, blocks and instructions are read in order; values are numbered densely so the
// writer can map them to bitcode value ids: constants and undefs first, then instruction results in
// block order (phis first in each block). Before ir_optimize the operands may still name values that
// were replaced (trivial phis), so only ir_verify and ir_dump should look at an unoptimized module.
// ir_optimize also ends building: the module is final until ir_reset.

enum IrOpcode : u8 {
    IR_OP_BINOP,
    IR_OP_ICMP,
    IR_OP_FCMP,
    IR_OP_SELECT,
    IR_OP_CAST,
    IR_OP_EXTRACT,
    IR_OP_PHI,
    IR_OP_DXOP,
    IR_OP_LOAD,
    IR_OP_STORE,
    IR_OP_ATOMIC,
    IR_OP_CMPXCHG,
    IR_OP_BR,
    IR_OP_CBR,
    IR_OP_SWITCH,
    IR_OP_RET,
};

enum IrValueKind : u8 {
    IR_VALUE_CONST,
    IR_VALUE_UNDEF,
    IR_VALUE_INST,
};

struct IrInstView {
    IrVal value; // the instruction's own value (IR_NONE for void instructions)
    IrOpcode opcode;
    IrType type;     // result type
    u8 sub;          // IrBinOp / IrPred / IrCastOp / IrAtomicOp
    u32 aux;         // dx opcode (IR_OP_DXOP; its overload is in `overload`), extract index, array id
    IrType overload; // IR_OP_DXOP
    const IrVal* args;
    u32 arg_count;
    const IrBlock* blocks; // successors (BR/CBR/SWITCH; SWITCH: fallback first) or phi incoming blocks
    u32 block_count;
    const u32* cases; // IR_OP_SWITCH: case values, one per target after the fallback
};

u32 ir_block_count(const IrModule* m);
u32 ir_inst_count(const IrModule* m, IrBlock b);
IrInstView ir_inst(const IrModule* m, IrBlock b, u32 index);
u32 ir_value_count(const IrModule* m); // values are 1..count-1
IrValueKind ir_value_kind(const IrModule* m, IrVal v);
u32 ir_array_count(const IrModule* m);
void ir_array_info(const IrModule* m, IrArray a, IrArrayKind* kind, u32* elements);
// A constant array's values (`elements` of them), nullptr for other arrays.
const u32* ir_array_values(const IrModule* m, IrArray a);
// The field types of a DXIL aggregate type (`fields` has room for 8); returns the count, 0 for scalars.
u32 ir_aggregate_fields(IrType type, IrType* fields);
// ir_optimize ran (and succeeded): the module is final and numbered for reading.
bool ir_is_optimized(const IrModule* m);
// After ir_optimize: whether block `a` dominates block `b` (every block dominates itself).
bool ir_dominates(const IrModule* m, IrBlock a, IrBlock b);
bool ir_is_reducible(const IrModule* m);
