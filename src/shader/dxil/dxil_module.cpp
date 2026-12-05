#include "shader/dxil/dxil_module.h"

#include <stdarg.h>
#include <stdio.h>

#include "shader/dxil/dxil_bitstream.h"

// --- bitcode numbering (LLVM 3.7 LLVMBitCodes.h) -----------------------------------------------------------

enum BlockId : u32 {
    BLOCK_MODULE = 8,
    BLOCK_PARAMATTR = 9,
    BLOCK_PARAMATTR_GROUP = 10,
    BLOCK_CONSTANTS = 11,
    BLOCK_FUNCTION = 12,
    BLOCK_VALUE_SYMTAB = 14,
    BLOCK_METADATA = 15,
    BLOCK_METADATA_ATTACHMENT = 16,
    BLOCK_TYPE = 17, // TYPE_BLOCK_ID_NEW
};

enum ModuleCode : u32 {
    MODULE_VERSION = 1,
    MODULE_TRIPLE = 2,
    MODULE_DATALAYOUT = 3,
    MODULE_GLOBALVAR = 7,
    MODULE_FUNCTION = 8,
};

enum TypeCode : u32 {
    TYPE_NUMENTRY = 1,
    TYPE_VOID = 2,
    TYPE_FLOAT = 3,
    TYPE_DOUBLE = 4,
    TYPE_INTEGER = 7,
    TYPE_POINTER = 8,
    TYPE_HALF = 10,
    TYPE_ARRAY = 11,
    TYPE_STRUCT_ANON = 18,
    TYPE_STRUCT_NAME = 19,
    TYPE_STRUCT_NAMED = 20,
    TYPE_FUNCTION = 21,
};

enum ConstCode : u32 {
    CST_SETTYPE = 1,
    CST_NULL = 2,
    CST_UNDEF = 3,
    CST_INTEGER = 4,
    CST_FLOAT = 6,
    CST_AGGREGATE = 7,
};

enum FuncCode : u32 {
    FUNC_DECLAREBLOCKS = 1,
    FUNC_BINOP = 2,
    FUNC_CAST = 3,
    FUNC_RET = 10,
    FUNC_BR = 11,
    FUNC_SWITCH = 12,
    FUNC_PHI = 16,
    FUNC_ALLOCA = 19,
    FUNC_LOAD = 20,
    FUNC_EXTRACTVAL = 26,
    FUNC_CMP2 = 28,
    FUNC_VSELECT = 29,
    FUNC_CALL = 34,
    FUNC_ATOMICRMW = 38,
    FUNC_GEP = 43,
    FUNC_STORE = 44,
    FUNC_CMPXCHG = 46,
};

enum MetadataCode : u32 {
    MD_STRING = 1,
    MD_VALUE = 2,
    MD_NODE = 3,
    MD_NAME = 4,
    MD_KIND = 6,
    MD_NAMED_NODE = 10,
    MD_ATTACHMENT = 11,
};

enum AttrKind : u32 { // LLVM 3.7 attribute kind encoding
    ATTR_NO_DUPLICATE = 12,
    ATTR_NO_UNWIND = 18,
    ATTR_READ_NONE = 20,
    ATTR_READ_ONLY = 21,
};

#define ORDERING_SEQ_CST     6
#define SYNCHSCOPE_CROSS     1
#define CALL_EXPLICIT_TYPE   (1u << 15)
#define ALLOCA_EXPLICIT_TYPE (1u << 6)

// DXIL's target strings. The data layout is DXC's: without native 16-bit types, i8/i16/half are
// 32-bit aligned (minimum precision); with them, naturally aligned.
static const char k_triple[] = "dxil-ms-dx";
static const char k_datalayout[] =
    "e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64";
static const char k_datalayout_16bit[] =
    "e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64";

// --- module representation ---------------------------------------------------------------------------------

enum TypeKind : u8 { TK_VOID, TK_INT, TK_FLOAT, TK_POINTER, TK_ARRAY, TK_STRUCT, TK_FUNCTION };

struct TypeEntry {
    TypeKind kind;
    u32 a;     // INT/FLOAT: bits; POINTER: pointee; ARRAY: element; FUNCTION: result
    u32 b;     // POINTER: address space; ARRAY: count
    u32 first; // STRUCT members / FUNCTION params in type_ops
    u32 count;
    u32 name; // STRUCT: offset + 1 in strings, 0 = literal struct
};

enum ValueKind : u8 { VK_NONE, VK_GLOBAL, VK_FUNCTION, VK_CONST, VK_INST };

struct ValueEntry {
    ValueKind kind;
    DxilType type;
    u32 index; // into globals / functions / consts / insts
    u32 id;    // bitcode value id, assigned by dxil_module_write
};

enum ConstKind : u8 { CK_INT, CK_FLOAT, CK_UNDEF, CK_NULL, CK_AGGREGATE };

struct ConstEntry {
    ConstKind kind;
    DxilType type;
    u64 bits;
    u32 first; // aggregate members in const_ops
    u32 count;
    DxilValue value;
};

struct GlobalEntry {
    u32 name;
    DxilType value_type;
    u32 address_space;
    u32 align;
    DxilValue init;
    bool constant;
    DxilValue value;
};

struct FunctionEntry {
    u32 name;
    DxilType type;
    u32 attr_set; // 0 = none, else index + 1 into attr_sets
    bool defined;
    DxilValue value;
};

enum InstOp : u8 {
    IO_BINOP,
    IO_CAST,
    IO_CMP,
    IO_SELECT,
    IO_EXTRACT,
    IO_PHI,
    IO_CALL,
    IO_ALLOCA,
    IO_LOAD,
    IO_STORE,
    IO_GEP,
    IO_ATOMIC,
    IO_CMPXCHG,
    IO_BR,
    IO_CBR,
    IO_SWITCH,
    IO_RET,
};

// Operand layout in ops per instruction (value handles unless noted):
//   BINOP a b | CAST v | CMP a b | SELECT cond t f | EXTRACT agg | PHI (v block)* | CALL fn args...
//   ALLOCA (type) | LOAD ptr | STORE ptr v | GEP ptr idx... | ATOMIC ptr v | CMPXCHG ptr cmp new
//   BR (block) | CBR cond (block) (block) | SWITCH v (block) (case target)* | RET [v]
struct InstEntry {
    InstOp op;
    u8 sub;        // binop / cast / predicate / atomic op
    u8 flags;      // binop flags, GEP inbounds
    DxilType type; // result type (void for no result)
    u32 first;
    u32 count;
    u32 extra; // EXTRACT index, ALLOCA/LOAD/STORE alignment, GEP source element type
    DxilValue value;
    u32 next; // next instruction of the block, or ~0u
};

struct BlockEntry {
    u32 first, last; // instruction list, ~0u if empty
    bool terminated;
    bool has_non_phi;
};

enum MdKind : u8 { MK_STRING, MK_VALUE, MK_NODE };

struct MdEntry {
    MdKind kind;
    u32 a; // STRING: offset in strings; VALUE: value handle
    u32 first, count;
};

struct NamedMd {
    u32 name;
    u32 first, count;
};

// A node attached to an instruction (dxil_md_attach).
struct MdAttachment {
    u32 inst; // index into insts
    u32 kind; // index into md_kinds
    DxilMd node;
};

struct DxilModule {
    DxilBytes strings; // NUL-terminated names
    DxilArray<TypeEntry> types;
    DxilArray<u32> type_ops;
    DxilArray<ValueEntry> values; // [0] is the "no value" placeholder
    DxilArray<ConstEntry> consts;
    DxilArray<u32> const_ops;
    DxilArray<u32> const_table; // open-addressing hash of constant value handles (0 = empty)
    DxilArray<GlobalEntry> globals;
    DxilArray<FunctionEntry> functions;
    DxilArray<u32> attr_sets; // DxilFnAttr masks
    DxilArray<InstEntry> insts;
    DxilArray<u32> ops;
    DxilArray<BlockEntry> blocks;
    DxilArray<MdEntry> mds;
    DxilArray<u32> md_ops;
    DxilArray<NamedMd> named;
    DxilArray<u32> md_kinds; // kind names (offsets in strings), numbered by position
    DxilArray<MdAttachment> attachments;
    DxilType named_types[DXIL_NAMED_TYPE_COUNT];
    // Scalar types by kind and width, since constants ask for them all the time: void, i1, i8, i16,
    // i32, i64, half, float, double.
    DxilType scalar_types[9];
    u32 definition;    // index + 1 of the defined function, 0 = none yet
    bool native_16bit; // the native 16-bit data layout
    DxilBlock current;
    char error[160];
    DxilModuleStats stats;
    // Scratch for writing.
    DxilArray<u32> order;
    DxilArray<u32> inst_position; // per instruction: its number among all written ones (void too)
    DxilArray<u64> record;
};

static const u32 k_none = 0xFFFFFFFFu;

static void fail_v(DxilModule* m, const char* format, va_list args) {
    if (!m->error[0])
        vsnprintf(m->error, sizeof(m->error), format, args);
}

static void fail(DxilModule* m, const char* format, ...) {
    va_list args;
    va_start(args, format);
    fail_v(m, format, args);
    va_end(args);
}

void dxil_module_set_native_16bit(DxilModule* m, bool native) {
    m->native_16bit = native;
}

void dxil_module_fail(DxilModule* m, const char* format, ...) {
    va_list args;
    va_start(args, format);
    fail_v(m, format, args);
    va_end(args);
}

static bool pools_failed(const DxilModule* m) {
    return m->strings.failed || m->types.failed || m->type_ops.failed || m->values.failed ||
           m->consts.failed || m->const_ops.failed || m->const_table.failed || m->globals.failed ||
           m->functions.failed || m->attr_sets.failed || m->insts.failed || m->ops.failed ||
           m->blocks.failed || m->mds.failed || m->md_ops.failed || m->named.failed || m->order.failed ||
           m->record.failed;
}

static u32 add_string(DxilModule* m, const char* s) {
    u32 offset = m->strings.size;
    m->strings.append(s, (u32)strlen(s) + 1);
    return offset;
}

static const char* string_at(const DxilModule* m, u32 offset) {
    return m->strings.failed ? "" : (const char*)m->strings.data + offset;
}

DxilModule* dxil_module_create() {
    DxilModule* m = (DxilModule*)calloc(1, sizeof(DxilModule));
    if (m)
        dxil_module_reset(m);
    return m;
}

void dxil_module_destroy(DxilModule* m) {
    if (!m)
        return;
    m->strings.release();
    m->types.release();
    m->type_ops.release();
    m->values.release();
    m->consts.release();
    m->const_ops.release();
    m->const_table.release();
    m->globals.release();
    m->functions.release();
    m->attr_sets.release();
    m->insts.release();
    m->ops.release();
    m->blocks.release();
    m->mds.release();
    m->md_ops.release();
    m->named.release();
    m->md_kinds.release();
    m->attachments.release();
    m->order.release();
    m->inst_position.release();
    m->record.release();
    free(m);
}

void dxil_module_reset(DxilModule* m) {
    m->strings.clear();
    m->types.clear();
    m->type_ops.clear();
    m->values.clear();
    m->values.push(); // handle 0 = no value
    m->consts.clear();
    m->const_ops.clear();
    m->const_table.clear();
    m->globals.clear();
    m->functions.clear();
    m->attr_sets.clear();
    m->insts.clear();
    m->ops.clear();
    m->blocks.clear();
    m->mds.clear();
    m->md_ops.clear();
    m->named.clear();
    m->md_kinds.clear();
    m->attachments.clear();
    for (u32 i = 0; i < DXIL_NAMED_TYPE_COUNT; i++)
        m->named_types[i] = DXIL_NO_TYPE;
    for (u32 i = 0; i < ARRAY_COUNT(m->scalar_types); i++)
        m->scalar_types[i] = DXIL_NO_TYPE;
    m->definition = 0;
    m->native_16bit = false;
    m->current = 0;
    m->error[0] = 0;
    memset(&m->stats, 0, sizeof(m->stats));
}

const char* dxil_module_error(const DxilModule* m) {
    if (m->error[0])
        return m->error;
    return pools_failed(m) ? "out of memory" : nullptr;
}

// --- types -------------------------------------------------------------------------------------------------

static bool valid_type(const DxilModule* m, DxilType t) {
    return t < m->types.count;
}

static const TypeEntry* type_at(const DxilModule* m, DxilType t) {
    static const TypeEntry k_void_entry = {};
    return valid_type(m, t) ? &m->types[t] : &k_void_entry;
}

// Finds or adds a type with no operand list.
static DxilType simple_type(DxilModule* m, TypeKind kind, u32 a, u32 b) {
    for (u32 i = 0; i < m->types.count; i++) {
        const TypeEntry& e = m->types[i];
        if (e.kind == kind && e.a == a && e.b == b && e.count == 0 && e.name == 0)
            return i;
    }
    TypeEntry* e = m->types.push();
    if (!e)
        return DXIL_NO_TYPE;
    e->kind = kind;
    e->a = a;
    e->b = b;
    return m->types.count - 1;
}

// Finds or adds a type with an operand list (literal structs, functions).
static DxilType list_type(DxilModule* m, TypeKind kind, u32 a, const DxilType* list, u32 count) {
    for (u32 i = 0; i < m->types.count; i++) {
        const TypeEntry& e = m->types[i];
        if (e.kind != kind || e.a != a || e.count != count || e.name != 0)
            continue;
        if (count == 0 || memcmp(&m->type_ops[e.first], list, count * sizeof(u32)) == 0)
            return i;
    }
    for (u32 i = 0; i < count; i++)
        if (!valid_type(m, list[i])) {
            fail(m, "type list has an invalid member type");
            return DXIL_NO_TYPE;
        }
    TypeEntry* e = m->types.push();
    if (!e)
        return DXIL_NO_TYPE;
    e->kind = kind;
    e->a = a;
    e->first = m->type_ops.count;
    e->count = count;
    for (u32 i = 0; i < count; i++)
        m->type_ops.push(list[i]);
    return m->types.count - 1;
}

static DxilType cached_scalar(DxilModule* m, u32 slot, TypeKind kind, u32 bits) {
    if (m->scalar_types[slot] == DXIL_NO_TYPE)
        m->scalar_types[slot] = simple_type(m, kind, bits, 0);
    return m->scalar_types[slot];
}

DxilType dxil_type_void(DxilModule* m) {
    return cached_scalar(m, 0, TK_VOID, 0);
}

DxilType dxil_type_int(DxilModule* m, u32 bits) {
    switch (bits) {
    case 1:
        return cached_scalar(m, 1, TK_INT, 1);
    case 8:
        return cached_scalar(m, 2, TK_INT, 8);
    case 16:
        return cached_scalar(m, 3, TK_INT, 16);
    case 32:
        return cached_scalar(m, 4, TK_INT, 32);
    case 64:
        return cached_scalar(m, 5, TK_INT, 64);
    default:
        fail(m, "unsupported integer width %u", bits);
        return DXIL_NO_TYPE;
    }
}

DxilType dxil_type_float(DxilModule* m, u32 bits) {
    switch (bits) {
    case 16:
        return cached_scalar(m, 6, TK_FLOAT, 16);
    case 32:
        return cached_scalar(m, 7, TK_FLOAT, 32);
    case 64:
        return cached_scalar(m, 8, TK_FLOAT, 64);
    default:
        fail(m, "unsupported float width %u", bits);
        return DXIL_NO_TYPE;
    }
}

DxilType dxil_type_pointer(DxilModule* m, DxilType pointee, u32 address_space) {
    if (!valid_type(m, pointee)) {
        fail(m, "pointer to an invalid type");
        return DXIL_NO_TYPE;
    }
    return simple_type(m, TK_POINTER, pointee, address_space);
}

DxilType dxil_type_array(DxilModule* m, DxilType element, u32 count) {
    if (!valid_type(m, element)) {
        fail(m, "array of an invalid type");
        return DXIL_NO_TYPE;
    }
    return simple_type(m, TK_ARRAY, element, count);
}

DxilType dxil_type_struct(DxilModule* m, const char* name, const DxilType* members, u32 count) {
    if (!name)
        return list_type(m, TK_STRUCT, 0, members, count);
    for (u32 i = 0; i < m->types.count; i++) {
        const TypeEntry& e = m->types[i];
        if (e.kind == TK_STRUCT && e.name && strcmp(string_at(m, e.name - 1), name) == 0)
            return i;
    }
    DxilType t = list_type(m, TK_STRUCT, 0xFFFFFFFFu, members, count); // `a` keeps it apart from literals
    if (t == DXIL_NO_TYPE)
        return t;
    m->types[t].name = add_string(m, name) + 1;
    return t;
}

DxilType dxil_type_function(DxilModule* m, DxilType result, const DxilType* params, u32 count) {
    if (!valid_type(m, result)) {
        fail(m, "function with an invalid result type");
        return DXIL_NO_TYPE;
    }
    return list_type(m, TK_FUNCTION, result, params, count);
}

DxilType dxil_type_named(DxilModule* m, DxilNamedType which) {
    if (which >= DXIL_NAMED_TYPE_COUNT) {
        fail(m, "unknown named type");
        return DXIL_NO_TYPE;
    }
    if (m->named_types[which] != DXIL_NO_TYPE)
        return m->named_types[which];
    DxilType i8 = dxil_type_int(m, 8);
    DxilType i16 = dxil_type_int(m, 16);
    DxilType i32 = dxil_type_int(m, 32);
    DxilType i64 = dxil_type_int(m, 64);
    DxilType f16 = dxil_type_float(m, 16);
    DxilType f32 = dxil_type_float(m, 32);
    DxilType f64 = dxil_type_float(m, 64);
    DxilType members[8];
    u32 count = 0;
    const char* name = "";
    // A ResRet: four components of `t` and the i32 status.
#define RESRET(t, n)                                                                                         \
    for (u32 i = 0; i < 4; i++)                                                                              \
        members[count++] = (t);                                                                              \
    members[count++] = i32;                                                                                  \
    name = (n)
#define REPEAT(t, k, n)                                                                                      \
    for (u32 i = 0; i < (k); i++)                                                                            \
        members[count++] = (t);                                                                              \
    name = (n)
    switch (which) {
    case DXIL_TYPE_HANDLE:
        members[count++] = dxil_type_pointer(m, i8, 0);
        name = "dx.types.Handle";
        break;
    case DXIL_TYPE_RESBIND:
        members[0] = members[1] = members[2] = i32;
        members[3] = i8;
        count = 4;
        name = "dx.types.ResBind";
        break;
    case DXIL_TYPE_RESPROPS:
        REPEAT(i32, 2, "dx.types.ResourceProperties");
        break;
    case DXIL_TYPE_RESRET_I32:
        RESRET(i32, "dx.types.ResRet.i32");
        break;
    case DXIL_TYPE_RESRET_F32:
        RESRET(f32, "dx.types.ResRet.f32");
        break;
    case DXIL_TYPE_RESRET_I16:
        RESRET(i16, "dx.types.ResRet.i16");
        break;
    case DXIL_TYPE_RESRET_F16:
        RESRET(f16, "dx.types.ResRet.f16");
        break;
    case DXIL_TYPE_RESRET_I64:
        RESRET(i64, "dx.types.ResRet.i64");
        break;
    case DXIL_TYPE_RESRET_F64:
        RESRET(f64, "dx.types.ResRet.f64");
        break;
    case DXIL_TYPE_CBUFRET_I32:
        REPEAT(i32, 4, "dx.types.CBufRet.i32");
        break;
    case DXIL_TYPE_CBUFRET_F32:
        REPEAT(f32, 4, "dx.types.CBufRet.f32");
        break;
    case DXIL_TYPE_CBUFRET_I16:
        REPEAT(i16, 8, "dx.types.CBufRet.i16");
        break;
    case DXIL_TYPE_CBUFRET_F16:
        REPEAT(f16, 8, "dx.types.CBufRet.f16");
        break;
    case DXIL_TYPE_CBUFRET_I64:
        REPEAT(i64, 2, "dx.types.CBufRet.i64");
        break;
    case DXIL_TYPE_CBUFRET_F64:
        REPEAT(f64, 2, "dx.types.CBufRet.f64");
        break;
    case DXIL_TYPE_DIMENSIONS:
        REPEAT(i32, 4, "dx.types.Dimensions");
        break;
    case DXIL_TYPE_FOURI32:
        REPEAT(i32, 4, "dx.types.fouri32");
        break;
    case DXIL_TYPE_SPLITDOUBLE:
        REPEAT(i32, 2, "dx.types.splitdouble");
        break;
    case DXIL_TYPE_SAMPLEPOS:
        REPEAT(f32, 2, "dx.types.SamplePos");
        break;
    default:
        break;
    }
#undef RESRET
#undef REPEAT
    DxilType t = dxil_type_struct(m, name, members, count);
    m->named_types[which] = t;
    return t;
}

const char* dxil_overload_name(const DxilModule* m, DxilType type) {
    const TypeEntry* e = type_at(m, type);
    if (e->kind == TK_INT) {
        switch (e->a) {
        case 1:
            return "i1";
        case 8:
            return "i8";
        case 16:
            return "i16";
        case 32:
            return "i32";
        default:
            return "i64";
        }
    }
    if (e->kind == TK_FLOAT)
        return e->a == 16 ? "f16" : e->a == 32 ? "f32" : "f64";
    return "";
}

bool dxil_type_is_int(const DxilModule* m, DxilType t, u32 bits) {
    const TypeEntry* e = type_at(m, t);
    return valid_type(m, t) && e->kind == TK_INT && (bits == 0 || e->a == bits);
}

bool dxil_type_is_float(const DxilModule* m, DxilType t) {
    return valid_type(m, t) && type_at(m, t)->kind == TK_FLOAT;
}

static bool valid_value(const DxilModule* m, DxilValue v) {
    return v != DXIL_NO_VALUE && v < m->values.count;
}

DxilType dxil_value_type(const DxilModule* m, DxilValue v) {
    return valid_value(m, v) ? m->values[v].type : DXIL_NO_TYPE;
}

static DxilValue add_value(DxilModule* m, ValueKind kind, DxilType type, u32 index) {
    ValueEntry* e = m->values.push();
    if (!e)
        return DXIL_NO_VALUE;
    e->kind = kind;
    e->type = type;
    e->index = index;
    return m->values.count - 1;
}

// Allocation size under DXIL's data layout (i8/i16/half occupy 4 bytes unless the native 16-bit layout
// is in use; i1 always does).
static u32 type_alloc_size(const DxilModule* m, DxilType t, u32* align) {
    const TypeEntry* e = type_at(m, t);
    switch (e->kind) {
    case TK_INT:
    case TK_FLOAT:
        if (m->native_16bit && (e->a == 8 || e->a == 16))
            *align = e->a / 8;
        else
            *align = e->a == 64 ? 8 : 4;
        return *align;
    case TK_POINTER:
        *align = 4;
        return 4;
    case TK_ARRAY: {
        u32 size = type_alloc_size(m, e->a, align);
        return size * e->b;
    }
    case TK_STRUCT: {
        u32 size = 0, max_align = 1;
        for (u32 i = 0; i < e->count; i++) {
            u32 a = 1;
            u32 s = type_alloc_size(m, m->type_ops[e->first + i], &a);
            size = ALIGN_UP(size, a) + s;
            max_align = a > max_align ? a : max_align;
        }
        *align = max_align;
        return ALIGN_UP(size, max_align);
    }
    default:
        *align = 1;
        return 0;
    }
}

// --- constants ---------------------------------------------------------------------------------------------

static u32 hash_const(ConstKind kind, DxilType type, u64 bits, const u32* members, u32 count) {
    u64 h = 0xcbf29ce484222325ull ^ ((u64)kind << 32) ^ type;
    h = (h ^ bits) * 0x100000001b3ull;
    for (u32 i = 0; i < count; i++)
        h = (h ^ members[i]) * 0x100000001b3ull;
    h ^= h >> 29;
    return (u32)h;
}

static bool const_equal(const DxilModule* m, const ConstEntry& c, ConstKind kind, DxilType type, u64 bits,
                        const u32* members, u32 count) {
    return c.kind == kind && c.type == type && c.bits == bits && c.count == count &&
           (count == 0 || memcmp(&m->const_ops[c.first], members, count * sizeof(u32)) == 0);
}

static void const_table_insert(DxilModule* m, u32 hash, DxilValue v) {
    u32 mask = m->const_table.count - 1;
    for (u32 i = hash & mask;; i = (i + 1) & mask)
        if (m->const_table[i] == 0) {
            m->const_table[i] = v;
            return;
        }
}

static DxilValue make_const(DxilModule* m, ConstKind kind, DxilType type, u64 bits, const u32* members,
                            u32 count) {
    if (!valid_type(m, type)) {
        fail(m, "constant of an invalid type");
        return DXIL_NO_VALUE;
    }
    u32 hash = hash_const(kind, type, bits, members, count);
    if (m->const_table.count) {
        u32 mask = m->const_table.count - 1;
        for (u32 i = hash & mask; m->const_table[i] != 0; i = (i + 1) & mask) {
            DxilValue v = m->const_table[i];
            const ConstEntry& c = m->consts[m->values[v].index];
            if (const_equal(m, c, kind, type, bits, members, count))
                return v;
        }
    }
    // Keep the table at most half full.
    if ((m->consts.count + 1) * 2 > m->const_table.count) {
        u32 size = m->const_table.count ? m->const_table.count * 2 : 256;
        if (!m->const_table.reserve(size))
            return DXIL_NO_VALUE;
        m->const_table.count = size;
        memset(m->const_table.data, 0, size * sizeof(u32));
        for (u32 i = 0; i < m->consts.count; i++) {
            const ConstEntry& c = m->consts[i];
            const u32* ops = c.count ? &m->const_ops[c.first] : nullptr;
            const_table_insert(m, hash_const(c.kind, c.type, c.bits, ops, c.count), c.value);
        }
    }
    ConstEntry* c = m->consts.push();
    if (!c)
        return DXIL_NO_VALUE;
    c->kind = kind;
    c->type = type;
    c->bits = bits;
    c->first = m->const_ops.count;
    c->count = count;
    for (u32 i = 0; i < count; i++)
        m->const_ops.push(members[i]);
    c->value = add_value(m, VK_CONST, type, m->consts.count - 1);
    const_table_insert(m, hash, c->value);
    return c->value;
}

DxilValue dxil_const_int(DxilModule* m, DxilType type, u64 bits) {
    if (!dxil_type_is_int(m, type, 0)) {
        fail(m, "integer constant of a non-integer type");
        return DXIL_NO_VALUE;
    }
    u32 width = type_at(m, type)->a;
    if (width < 64)
        bits &= (1ull << width) - 1;
    return make_const(m, CK_INT, type, bits, nullptr, 0);
}

DxilValue dxil_const_float(DxilModule* m, DxilType type, u64 bits) {
    if (!dxil_type_is_float(m, type)) {
        fail(m, "float constant of a non-float type");
        return DXIL_NO_VALUE;
    }
    u32 width = type_at(m, type)->a;
    if (width < 64)
        bits &= (1ull << width) - 1;
    return make_const(m, CK_FLOAT, type, bits, nullptr, 0);
}

DxilValue dxil_const_undef(DxilModule* m, DxilType type) {
    return make_const(m, CK_UNDEF, type, 0, nullptr, 0);
}

DxilValue dxil_const_null(DxilModule* m, DxilType type) {
    return make_const(m, CK_NULL, type, 0, nullptr, 0);
}

DxilValue dxil_const_aggregate(DxilModule* m, DxilType type, const DxilValue* members, u32 count) {
    const TypeEntry* e = type_at(m, type);
    if (!valid_type(m, type) || (e->kind != TK_STRUCT && e->kind != TK_ARRAY)) {
        fail(m, "aggregate constant of a non-aggregate type");
        return DXIL_NO_VALUE;
    }
    u32 expected = e->kind == TK_STRUCT ? e->count : e->b;
    if (count != expected) {
        fail(m, "aggregate constant has %u members, its type %u", count, expected);
        return DXIL_NO_VALUE;
    }
    for (u32 i = 0; i < count; i++) {
        DxilType want = e->kind == TK_STRUCT ? m->type_ops[e->first + i] : e->a;
        if (!valid_value(m, members[i]) || m->values[members[i]].kind != VK_CONST ||
            m->values[members[i]].type != want) {
            fail(m, "aggregate constant member %u is not a constant of the member type", i);
            return DXIL_NO_VALUE;
        }
    }
    return make_const(m, CK_AGGREGATE, type, 0, members, count);
}

DxilValue dxil_const_i1(DxilModule* m, bool v) {
    return dxil_const_int(m, dxil_type_int(m, 1), v ? 1 : 0);
}

DxilValue dxil_const_i8(DxilModule* m, u8 v) {
    return dxil_const_int(m, dxil_type_int(m, 8), v);
}

DxilValue dxil_const_i32(DxilModule* m, u32 v) {
    return dxil_const_int(m, dxil_type_int(m, 32), v);
}

DxilValue dxil_const_i64(DxilModule* m, u64 v) {
    return dxil_const_int(m, dxil_type_int(m, 64), v);
}

DxilValue dxil_const_f32(DxilModule* m, f32 v) {
    u32 bits;
    memcpy(&bits, &v, 4);
    return dxil_const_float(m, dxil_type_float(m, 32), bits);
}

// --- globals and functions ---------------------------------------------------------------------------------

DxilValue dxil_global(DxilModule* m, const char* name, DxilType value_type, u32 address_space, u32 align,
                      DxilValue initializer, bool constant) {
    if (!valid_type(m, value_type)) {
        fail(m, "global %s of an invalid type", name);
        return DXIL_NO_VALUE;
    }
    if (initializer != DXIL_NO_VALUE &&
        (!valid_value(m, initializer) || m->values[initializer].kind != VK_CONST ||
         m->values[initializer].type != value_type)) {
        fail(m, "global %s: initializer is not a constant of its type", name);
        return DXIL_NO_VALUE;
    }
    DxilType pointer = dxil_type_pointer(m, value_type, address_space);
    GlobalEntry* g = m->globals.push();
    if (!g)
        return DXIL_NO_VALUE;
    g->name = add_string(m, name);
    g->value_type = value_type;
    g->address_space = address_space;
    g->align = align;
    g->init = initializer;
    g->constant = constant;
    g->value = add_value(m, VK_GLOBAL, pointer, m->globals.count - 1);
    return g->value;
}

static u32 attr_set(DxilModule* m, u32 attrs) {
    if (attrs == 0)
        return 0;
    for (u32 i = 0; i < m->attr_sets.count; i++)
        if (m->attr_sets[i] == attrs)
            return i + 1;
    m->attr_sets.push(attrs);
    return m->attr_sets.count;
}

static DxilValue add_function(DxilModule* m, const char* name, DxilType type, u32 attrs, bool defined) {
    for (u32 i = 0; i < m->functions.count; i++)
        if (strcmp(string_at(m, m->functions[i].name), name) == 0) {
            if (m->functions[i].type != type || defined)
                fail(m, "function %s declared twice with different types", name);
            return m->functions[i].value;
        }
    if (!valid_type(m, type) || type_at(m, type)->kind != TK_FUNCTION) {
        fail(m, "function %s without a function type", name);
        return DXIL_NO_VALUE;
    }
    DxilType pointer = dxil_type_pointer(m, type, 0);
    FunctionEntry* f = m->functions.push();
    if (!f)
        return DXIL_NO_VALUE;
    f->name = add_string(m, name);
    f->type = type;
    f->attr_set = attr_set(m, attrs);
    f->defined = defined;
    f->value = add_value(m, VK_FUNCTION, pointer, m->functions.count - 1);
    return f->value;
}

DxilValue dxil_function_declare(DxilModule* m, const char* name, DxilType function_type, u32 attrs) {
    return add_function(m, name, function_type, attrs, false);
}

DxilValue dxil_function_define(DxilModule* m, const char* name, u32 attrs) {
    if (m->definition) {
        fail(m, "a module has one function definition");
        return DXIL_NO_VALUE;
    }
    DxilType type = dxil_type_function(m, dxil_type_void(m), nullptr, 0);
    DxilValue f = add_function(m, name, type, attrs, true);
    if (f == DXIL_NO_VALUE)
        return f;
    m->definition = m->values[f].index + 1;
    m->current = dxil_block(m);
    return f;
}

u32 dxil_groupshared_bytes(const DxilModule* m) {
    u32 total = 0;
    for (u32 i = 0; i < m->globals.count; i++)
        if (m->globals[i].address_space == DXIL_AS_GROUPSHARED) {
            u32 align = 1;
            total += type_alloc_size(m, m->globals[i].value_type, &align);
        }
    return total;
}

// --- instructions ------------------------------------------------------------------------------------------

DxilBlock dxil_block(DxilModule* m) {
    BlockEntry* b = m->blocks.push();
    if (!b)
        return 0;
    b->first = b->last = k_none;
    return m->blocks.count - 1;
}

void dxil_set_block(DxilModule* m, DxilBlock b) {
    if (b >= m->blocks.count) {
        fail(m, "unknown block %u", b);
        return;
    }
    m->current = b;
}

DxilBlock dxil_current_block(const DxilModule* m) {
    return m->current;
}

// Appends an instruction with `count` operand slots to the current block.
static InstEntry* add_inst(DxilModule* m, InstOp op, DxilType type, u32 count, bool terminator) {
    if (!m->definition || m->current >= m->blocks.count) {
        fail(m, "instruction outside the function definition");
        return nullptr;
    }
    BlockEntry& b = m->blocks[m->current];
    if (b.terminated) {
        fail(m, "instruction after the terminator of block %u", m->current);
        return nullptr;
    }
    if (op == IO_PHI && b.has_non_phi) {
        fail(m, "phi after other instructions in block %u", m->current);
        return nullptr;
    }
    if (!m->ops.reserve(m->ops.count + count))
        return nullptr;
    InstEntry* e = m->insts.push();
    if (!e)
        return nullptr;
    u32 index = m->insts.count - 1;
    e->op = op;
    e->type = type;
    e->first = m->ops.count;
    e->count = count;
    e->next = k_none;
    m->ops.count += count;
    memset(&m->ops[e->first], 0, count * sizeof(u32));
    if (b.last == k_none)
        b.first = index;
    else
        m->insts[b.last].next = index;
    b.last = index;
    b.terminated = terminator;
    b.has_non_phi |= op != IO_PHI;
    if (type != DXIL_NO_TYPE && type_at(m, type)->kind != TK_VOID) {
        e->value = add_value(m, VK_INST, type, index);
        e = &m->insts[index];
    }
    return e;
}

static bool check_values(DxilModule* m, const char* what, const DxilValue* v, u32 count) {
    for (u32 i = 0; i < count; i++)
        if (!valid_value(m, v[i])) {
            fail(m, "%s: operand %u is not a value", what, i);
            return false;
        }
    return true;
}

DxilValue dxil_binop(DxilModule* m, DxilBinOp op, DxilValue a, DxilValue b, u8 flags) {
    DxilValue v[2] = {a, b};
    if (!check_values(m, "binop", v, 2))
        return DXIL_NO_VALUE;
    DxilType t = m->values[a].type;
    if (m->values[b].type != t || (!dxil_type_is_int(m, t, 0) && !dxil_type_is_float(m, t))) {
        fail(m, "binop %u on mismatched or non-arithmetic types", op);
        return DXIL_NO_VALUE;
    }
    InstEntry* e = add_inst(m, IO_BINOP, t, 2, false);
    if (!e)
        return DXIL_NO_VALUE;
    e->sub = op;
    e->flags = flags;
    m->ops[e->first] = a;
    m->ops[e->first + 1] = b;
    return e->value;
}

DxilValue dxil_cast(DxilModule* m, DxilCastOp op, DxilType to, DxilValue v) {
    if (!check_values(m, "cast", &v, 1))
        return DXIL_NO_VALUE;
    if (!valid_type(m, to)) {
        fail(m, "cast to an invalid type");
        return DXIL_NO_VALUE;
    }
    InstEntry* e = add_inst(m, IO_CAST, to, 1, false);
    if (!e)
        return DXIL_NO_VALUE;
    e->sub = op;
    m->ops[e->first] = v;
    return e->value;
}

DxilValue dxil_cmp(DxilModule* m, DxilPred pred, DxilValue a, DxilValue b) {
    DxilValue v[2] = {a, b};
    if (!check_values(m, "cmp", v, 2))
        return DXIL_NO_VALUE;
    DxilType t = m->values[a].type;
    bool is_float = pred <= DXIL_FCMP_TRUE;
    if (m->values[b].type != t || (is_float ? !dxil_type_is_float(m, t) : !dxil_type_is_int(m, t, 0))) {
        fail(m, "compare %u on mismatched types", pred);
        return DXIL_NO_VALUE;
    }
    InstEntry* e = add_inst(m, IO_CMP, dxil_type_int(m, 1), 2, false);
    if (!e)
        return DXIL_NO_VALUE;
    e->sub = pred;
    m->ops[e->first] = a;
    m->ops[e->first + 1] = b;
    return e->value;
}

DxilValue dxil_select(DxilModule* m, DxilValue cond, DxilValue if_true, DxilValue if_false) {
    DxilValue v[3] = {cond, if_true, if_false};
    if (!check_values(m, "select", v, 3))
        return DXIL_NO_VALUE;
    if (!dxil_type_is_int(m, m->values[cond].type, 1) ||
        m->values[if_true].type != m->values[if_false].type) {
        fail(m, "select needs an i1 condition and operands of one type");
        return DXIL_NO_VALUE;
    }
    InstEntry* e = add_inst(m, IO_SELECT, m->values[if_true].type, 3, false);
    if (!e)
        return DXIL_NO_VALUE;
    memcpy(&m->ops[e->first], v, sizeof(v));
    return e->value;
}

DxilValue dxil_extract(DxilModule* m, DxilValue aggregate, u32 index) {
    if (!check_values(m, "extractvalue", &aggregate, 1))
        return DXIL_NO_VALUE;
    const TypeEntry* t = type_at(m, m->values[aggregate].type);
    DxilType member = DXIL_NO_TYPE;
    if (t->kind == TK_STRUCT && index < t->count)
        member = m->type_ops[t->first + index];
    else if (t->kind == TK_ARRAY && index < t->b)
        member = t->a;
    if (member == DXIL_NO_TYPE) {
        fail(m, "extractvalue %u out of range or not from an aggregate", index);
        return DXIL_NO_VALUE;
    }
    InstEntry* e = add_inst(m, IO_EXTRACT, member, 1, false);
    if (!e)
        return DXIL_NO_VALUE;
    e->extra = index;
    m->ops[e->first] = aggregate;
    return e->value;
}

DxilValue dxil_phi(DxilModule* m, DxilType type, u32 count) {
    if (!valid_type(m, type) || count == 0) {
        fail(m, "phi of an invalid type or without incoming edges");
        return DXIL_NO_VALUE;
    }
    InstEntry* e = add_inst(m, IO_PHI, type, count * 2, false);
    if (!e)
        return DXIL_NO_VALUE;
    for (u32 i = 0; i < count; i++)
        m->ops[e->first + i * 2 + 1] = k_none;
    return e->value;
}

void dxil_phi_incoming(DxilModule* m, DxilValue phi, u32 index, DxilValue value, DxilBlock from) {
    if (!valid_value(m, phi) || m->values[phi].kind != VK_INST ||
        m->insts[m->values[phi].index].op != IO_PHI) {
        fail(m, "dxil_phi_incoming on a non-phi");
        return;
    }
    const InstEntry& e = m->insts[m->values[phi].index];
    if (index * 2 >= e.count || !valid_value(m, value) || m->values[value].type != e.type ||
        from >= m->blocks.count) {
        fail(m, "phi incoming %u: bad index, value or block", index);
        return;
    }
    m->ops[e.first + index * 2] = value;
    m->ops[e.first + index * 2 + 1] = from;
}

DxilValue dxil_call(DxilModule* m, DxilValue function, const DxilValue* args, u32 count) {
    if (!valid_value(m, function) || m->values[function].kind != VK_FUNCTION) {
        fail(m, "call of a non-function");
        return DXIL_NO_VALUE;
    }
    const FunctionEntry& f = m->functions[m->values[function].index];
    const TypeEntry* ft = type_at(m, f.type);
    if (ft->count != count) {
        fail(m, "call of %s with %u arguments, it takes %u", string_at(m, f.name), count, ft->count);
        return DXIL_NO_VALUE;
    }
    if (!check_values(m, "call", args, count))
        return DXIL_NO_VALUE;
    for (u32 i = 0; i < count; i++)
        if (m->values[args[i]].type != m->type_ops[ft->first + i]) {
            fail(m, "call of %s: argument %u has the wrong type", string_at(m, f.name), i);
            return DXIL_NO_VALUE;
        }
    InstEntry* e = add_inst(m, IO_CALL, ft->a, count + 1, false);
    if (!e)
        return DXIL_NO_VALUE;
    m->ops[e->first] = function;
    memcpy(&m->ops[e->first + 1], args, count * sizeof(u32));
    return e->value;
}

static u32 encode_align(u32 align) {
    if (align == 0)
        return 0; // unspecified (log2 + 1 would claim 1-byte alignment)
    u32 log = 0;
    while (align > 1) {
        align >>= 1;
        log++;
    }
    return log + 1; // 0 means "no alignment" in bitcode
}

DxilValue dxil_alloca(DxilModule* m, DxilType type, u32 align) {
    if (!valid_type(m, type)) {
        fail(m, "alloca of an invalid type");
        return DXIL_NO_VALUE;
    }
    DxilType pointer = dxil_type_pointer(m, type, 0);
    dxil_const_i32(m, 1); // the element count operand, created before the instruction for clarity
    InstEntry* e = add_inst(m, IO_ALLOCA, pointer, 1, false);
    if (!e)
        return DXIL_NO_VALUE;
    m->ops[e->first] = type;
    e->extra = encode_align(align);
    return e->value;
}

DxilValue dxil_load(DxilModule* m, DxilValue pointer, u32 align) {
    if (!check_values(m, "load", &pointer, 1))
        return DXIL_NO_VALUE;
    const TypeEntry* p = type_at(m, m->values[pointer].type);
    if (p->kind != TK_POINTER) {
        fail(m, "load from a non-pointer");
        return DXIL_NO_VALUE;
    }
    InstEntry* e = add_inst(m, IO_LOAD, p->a, 1, false);
    if (!e)
        return DXIL_NO_VALUE;
    m->ops[e->first] = pointer;
    e->extra = encode_align(align);
    return e->value;
}

void dxil_store(DxilModule* m, DxilValue pointer, DxilValue value, u32 align) {
    DxilValue v[2] = {pointer, value};
    if (!check_values(m, "store", v, 2))
        return;
    const TypeEntry* p = type_at(m, m->values[pointer].type);
    if (p->kind != TK_POINTER || p->a != m->values[value].type) {
        fail(m, "store of a value through a pointer of another type");
        return;
    }
    InstEntry* e = add_inst(m, IO_STORE, dxil_type_void(m), 2, false);
    if (!e)
        return;
    memcpy(&m->ops[e->first], v, sizeof(v));
    e->extra = encode_align(align);
}

DxilValue dxil_gep(DxilModule* m, DxilValue pointer, const DxilValue* indices, u32 count, bool inbounds) {
    if (!check_values(m, "getelementptr", &pointer, 1) || !check_values(m, "getelementptr", indices, count))
        return DXIL_NO_VALUE;
    const TypeEntry* p = type_at(m, m->values[pointer].type);
    if (p->kind != TK_POINTER || count == 0) {
        fail(m, "getelementptr from a non-pointer or without indices");
        return DXIL_NO_VALUE;
    }
    DxilType source = p->a;
    u32 address_space = p->b;
    // The first index steps over the pointer; the others walk into arrays and structs.
    DxilType t = source;
    for (u32 i = 1; i < count; i++) {
        const TypeEntry* e = type_at(m, t);
        if (e->kind == TK_ARRAY) {
            t = e->a;
        } else if (e->kind == TK_STRUCT) {
            const ValueEntry& iv = m->values[indices[i]];
            if (iv.kind != VK_CONST || m->consts[iv.index].kind != CK_INT ||
                m->consts[iv.index].bits >= e->count) {
                fail(m, "getelementptr into a struct needs a constant member index");
                return DXIL_NO_VALUE;
            }
            t = m->type_ops[e->first + (u32)m->consts[iv.index].bits];
        } else {
            fail(m, "getelementptr index %u into a non-aggregate", i);
            return DXIL_NO_VALUE;
        }
    }
    DxilType result = dxil_type_pointer(m, t, address_space);
    InstEntry* e = add_inst(m, IO_GEP, result, count + 1, false);
    if (!e)
        return DXIL_NO_VALUE;
    e->flags = inbounds ? 1 : 0;
    e->extra = source;
    m->ops[e->first] = pointer;
    memcpy(&m->ops[e->first + 1], indices, count * sizeof(u32));
    return e->value;
}

DxilValue dxil_atomic(DxilModule* m, DxilAtomicOp op, DxilValue pointer, DxilValue value) {
    DxilValue v[2] = {pointer, value};
    if (!check_values(m, "atomicrmw", v, 2))
        return DXIL_NO_VALUE;
    const TypeEntry* p = type_at(m, m->values[pointer].type);
    if (p->kind != TK_POINTER || p->a != m->values[value].type) {
        fail(m, "atomicrmw on a pointer of another type");
        return DXIL_NO_VALUE;
    }
    InstEntry* e = add_inst(m, IO_ATOMIC, p->a, 2, false);
    if (!e)
        return DXIL_NO_VALUE;
    e->sub = op;
    memcpy(&m->ops[e->first], v, sizeof(v));
    return e->value;
}

DxilValue dxil_cmpxchg(DxilModule* m, DxilValue pointer, DxilValue compare, DxilValue value) {
    DxilValue v[3] = {pointer, compare, value};
    if (!check_values(m, "cmpxchg", v, 3))
        return DXIL_NO_VALUE;
    const TypeEntry* p = type_at(m, m->values[pointer].type);
    DxilType t = p->a;
    if (p->kind != TK_POINTER || m->values[compare].type != t || m->values[value].type != t) {
        fail(m, "cmpxchg on a pointer of another type");
        return DXIL_NO_VALUE;
    }
    // cmpxchg yields { value, success }; callers want the old value.
    DxilType pair_members[2] = {t, dxil_type_int(m, 1)};
    DxilType pair = dxil_type_struct(m, nullptr, pair_members, 2);
    InstEntry* e = add_inst(m, IO_CMPXCHG, pair, 3, false);
    if (!e)
        return DXIL_NO_VALUE;
    memcpy(&m->ops[e->first], v, sizeof(v));
    return dxil_extract(m, e->value, 0);
}

void dxil_br(DxilModule* m, DxilBlock target) {
    if (target >= m->blocks.count) {
        fail(m, "branch to an unknown block");
        return;
    }
    InstEntry* e = add_inst(m, IO_BR, dxil_type_void(m), 1, true);
    if (e)
        m->ops[e->first] = target;
}

void dxil_cbr(DxilModule* m, DxilValue cond, DxilBlock if_true, DxilBlock if_false) {
    if (!check_values(m, "br", &cond, 1))
        return;
    if (!dxil_type_is_int(m, m->values[cond].type, 1) || if_true >= m->blocks.count ||
        if_false >= m->blocks.count) {
        fail(m, "conditional branch needs an i1 condition and known blocks");
        return;
    }
    InstEntry* e = add_inst(m, IO_CBR, dxil_type_void(m), 3, true);
    if (!e)
        return;
    m->ops[e->first] = cond;
    m->ops[e->first + 1] = if_true;
    m->ops[e->first + 2] = if_false;
}

void dxil_switch(DxilModule* m, DxilValue value, DxilBlock fallback, const DxilValue* case_values,
                 const DxilBlock* targets, u32 count) {
    if (!check_values(m, "switch", &value, 1) || !check_values(m, "switch", case_values, count))
        return;
    DxilType t = m->values[value].type;
    if (!dxil_type_is_int(m, t, 0) || fallback >= m->blocks.count) {
        fail(m, "switch needs an integer condition and a known default block");
        return;
    }
    for (u32 i = 0; i < count; i++) {
        const ValueEntry& c = m->values[case_values[i]];
        if (c.kind != VK_CONST || m->consts[c.index].kind != CK_INT || c.type != t ||
            targets[i] >= m->blocks.count) {
            fail(m, "switch case %u: not an integer constant of the condition's type, or unknown block", i);
            return;
        }
    }
    InstEntry* e = add_inst(m, IO_SWITCH, dxil_type_void(m), 2 + count * 2, true);
    if (!e)
        return;
    m->ops[e->first] = value;
    m->ops[e->first + 1] = fallback;
    for (u32 i = 0; i < count; i++) {
        m->ops[e->first + 2 + i * 2] = case_values[i];
        m->ops[e->first + 3 + i * 2] = targets[i];
    }
}

void dxil_ret(DxilModule* m, DxilValue value) {
    if (value != DXIL_NO_VALUE && !check_values(m, "ret", &value, 1))
        return;
    InstEntry* e = add_inst(m, IO_RET, dxil_type_void(m), value != DXIL_NO_VALUE ? 1 : 0, true);
    if (e && value != DXIL_NO_VALUE)
        m->ops[e->first] = value;
}

// --- metadata ----------------------------------------------------------------------------------------------

// Metadata handles are index + 1, so that 0 stays the null operand.
DxilMd dxil_md_string(DxilModule* m, const char* s) {
    for (u32 i = 0; i < m->mds.count; i++)
        if (m->mds[i].kind == MK_STRING && strcmp(string_at(m, m->mds[i].a), s) == 0)
            return i + 1;
    MdEntry* e = m->mds.push();
    if (!e)
        return DXIL_MD_NULL;
    e->kind = MK_STRING;
    e->a = add_string(m, s);
    return m->mds.count;
}

DxilMd dxil_md_value(DxilModule* m, DxilValue v) {
    if (!valid_value(m, v) || m->values[v].kind == VK_INST) {
        fail(m, "metadata value must be a constant, global or function");
        return DXIL_MD_NULL;
    }
    for (u32 i = 0; i < m->mds.count; i++)
        if (m->mds[i].kind == MK_VALUE && m->mds[i].a == v)
            return i + 1;
    MdEntry* e = m->mds.push();
    if (!e)
        return DXIL_MD_NULL;
    e->kind = MK_VALUE;
    e->a = v;
    return m->mds.count;
}

DxilMd dxil_md_node(DxilModule* m, const DxilMd* ops, u32 count) {
    for (u32 i = 0; i < count; i++)
        if (ops[i] > m->mds.count) {
            fail(m, "metadata node operand %u is unknown", i);
            return DXIL_MD_NULL;
        }
    MdEntry* e = m->mds.push();
    if (!e)
        return DXIL_MD_NULL;
    e->kind = MK_NODE;
    e->first = m->md_ops.count;
    e->count = count;
    for (u32 i = 0; i < count; i++)
        m->md_ops.push(ops[i]);
    return m->mds.count;
}

void dxil_md_named(DxilModule* m, const char* name, const DxilMd* ops, u32 count) {
    for (u32 i = 0; i < count; i++)
        if (ops[i] == DXIL_MD_NULL || ops[i] > m->mds.count) {
            fail(m, "named metadata %s: operand %u is null or unknown", name, i);
            return;
        }
    NamedMd* n = m->named.push();
    if (!n)
        return;
    n->name = add_string(m, name);
    n->first = m->md_ops.count;
    n->count = count;
    for (u32 i = 0; i < count; i++)
        m->md_ops.push(ops[i]);
}

void dxil_md_attach(DxilModule* m, DxilValue inst, const char* kind, DxilMd node) {
    if (inst >= m->values.count || m->values[inst].kind != VK_INST) {
        fail(m, "metadata %s attached to a value that is not an instruction", kind);
        return;
    }
    if (node == DXIL_MD_NULL || node > m->mds.count) {
        fail(m, "metadata %s: the node is null or unknown", kind);
        return;
    }
    u32 k = 0;
    while (k < m->md_kinds.count && strcmp(string_at(m, m->md_kinds[k]), kind) != 0)
        k++;
    if (k == m->md_kinds.count) {
        u32* name = m->md_kinds.push();
        if (!name)
            return;
        *name = add_string(m, kind);
    }
    MdAttachment* a = m->attachments.push();
    if (!a)
        return;
    a->inst = m->values[inst].index;
    a->kind = k;
    a->node = node;
}

DxilMd dxil_md_i1(DxilModule* m, bool v) {
    return dxil_md_value(m, dxil_const_i1(m, v));
}

DxilMd dxil_md_i8(DxilModule* m, u8 v) {
    return dxil_md_value(m, dxil_const_i8(m, v));
}

DxilMd dxil_md_i32(DxilModule* m, u32 v) {
    return dxil_md_value(m, dxil_const_i32(m, v));
}

DxilMd dxil_md_i64(DxilModule* m, u64 v) {
    return dxil_md_value(m, dxil_const_i64(m, v));
}

// --- writing -----------------------------------------------------------------------------------------------

// Abbreviations: records that are frequent or carry long operand lists get a compact layout (the
// same choices as LLVM's writer). Ids are fixed per block by the definition order below.
enum AbbrevId : u32 {
    // VALUE_SYMTAB (BLOCKINFO)
    A_VST_ENTRY_8 = DXIL_FIRST_APPLICATION_ABBREV,
    A_VST_ENTRY_7,
    A_VST_ENTRY_6,
    // CONSTANTS (BLOCKINFO)
    A_CST_SETTYPE = DXIL_FIRST_APPLICATION_ABBREV,
    A_CST_INTEGER,
    A_CST_NULL,
    A_CST_UNDEF,
    // FUNCTION (BLOCKINFO)
    A_FUNC_LOAD = DXIL_FIRST_APPLICATION_ABBREV,
    A_FUNC_BINOP,
    A_FUNC_BINOP_FLAGS,
    A_FUNC_CAST,
    A_FUNC_RET_VOID,
    A_FUNC_RET_VAL,
    A_FUNC_GEP,
    A_FUNC_CALL,
    // METADATA (defined in the block)
    A_MD_STRING = DXIL_FIRST_APPLICATION_ABBREV,
    A_MD_NAME,
};

struct Writer {
    DxilModule* m;
    DxilBitWriter w;
    DxilArray<u64>& r; // the record being assembled: [0] receives the code, operands follow
    u32 inst_id;       // value id the current instruction has (or would have)
    u32 type_bits;     // width of a fixed field that holds any type index
    bool forward;      // the record has a forward reference (an operand followed by its type)
};

static void rec_begin(Writer& wr) {
    wr.r.clear();
    wr.r.push(0);
    wr.forward = false;
}

static void rec_push(Writer& wr, u64 v) {
    wr.r.push(v);
}

static void rec_string(Writer& wr, const char* s) {
    for (; *s; s++)
        wr.r.push((u8)*s);
}

static void rec_emit(Writer& wr, u32 code) {
    wr.w.record(code, wr.r.data + 1, wr.r.count - 1);
}

static void rec_emit_abbrev(Writer& wr, u32 code, u32 abbrev) {
    wr.r[0] = code;
    wr.w.record_abbrev(abbrev, wr.r.data, wr.r.count);
}

static DxilAbbrevOp lit(u64 v) {
    return {DXIL_ABBREV_LITERAL, v};
}
static DxilAbbrevOp fixed(u64 bits) {
    return {DXIL_ABBREV_FIXED, bits};
}
static DxilAbbrevOp vbr(u64 bits) {
    return {DXIL_ABBREV_VBR, bits};
}
static DxilAbbrevOp array() {
    return {DXIL_ABBREV_ARRAY, 0};
}
static DxilAbbrevOp char6() {
    return {DXIL_ABBREV_CHAR6, 0};
}

static void define(Writer& wr, u32 expected_id, const DxilAbbrevOp* ops, u32 count) {
    DxilAbbrev a = {};
    a.count = count;
    for (u32 i = 0; i < count; i++)
        a.ops[i] = ops[i];
    if (wr.w.define_abbrev(a) != expected_id)
        fail(wr.m, "abbreviation numbering mismatch");
}

static void write_blockinfo(Writer& wr) {
    u32 tb = wr.type_bits;
    wr.w.enter_block(DXIL_BLOCKINFO_BLOCK_ID, 2);
    wr.w.blockinfo_target(BLOCK_VALUE_SYMTAB);
    DxilAbbrevOp vst8[4] = {lit(1), vbr(8), array(), fixed(8)};
    DxilAbbrevOp vst7[4] = {lit(1), vbr(8), array(), fixed(7)};
    DxilAbbrevOp vst6[4] = {lit(1), vbr(8), array(), char6()};
    define(wr, A_VST_ENTRY_8, vst8, 4);
    define(wr, A_VST_ENTRY_7, vst7, 4);
    define(wr, A_VST_ENTRY_6, vst6, 4);
    wr.w.blockinfo_target(BLOCK_CONSTANTS);
    DxilAbbrevOp settype[2] = {lit(CST_SETTYPE), fixed(tb)};
    DxilAbbrevOp integer[2] = {lit(CST_INTEGER), vbr(8)};
    DxilAbbrevOp null_value[1] = {lit(CST_NULL)};
    DxilAbbrevOp undef[1] = {lit(CST_UNDEF)};
    define(wr, A_CST_SETTYPE, settype, 2);
    define(wr, A_CST_INTEGER, integer, 2);
    define(wr, A_CST_NULL, null_value, 1);
    define(wr, A_CST_UNDEF, undef, 1);
    wr.w.blockinfo_target(BLOCK_FUNCTION);
    DxilAbbrevOp load[5] = {lit(FUNC_LOAD), vbr(6), fixed(tb), vbr(4), fixed(1)};
    DxilAbbrevOp binop[4] = {lit(FUNC_BINOP), vbr(6), vbr(6), fixed(4)};
    DxilAbbrevOp binop_flags[5] = {lit(FUNC_BINOP), vbr(6), vbr(6), fixed(4), fixed(7)};
    DxilAbbrevOp cast[4] = {lit(FUNC_CAST), vbr(6), fixed(tb), fixed(4)};
    DxilAbbrevOp ret_void[1] = {lit(FUNC_RET)};
    DxilAbbrevOp ret_val[2] = {lit(FUNC_RET), vbr(6)};
    DxilAbbrevOp gep[5] = {lit(FUNC_GEP), fixed(1), fixed(tb), array(), vbr(6)};
    define(wr, A_FUNC_LOAD, load, 5);
    define(wr, A_FUNC_BINOP, binop, 4);
    define(wr, A_FUNC_BINOP_FLAGS, binop_flags, 5);
    define(wr, A_FUNC_CAST, cast, 4);
    define(wr, A_FUNC_RET_VOID, ret_void, 1);
    define(wr, A_FUNC_RET_VAL, ret_val, 2);
    define(wr, A_FUNC_GEP, gep, 5);
    // Calls (most DXIL records are dx.op calls): no call-site attributes and explicit-type flags are
    // constant in our records, so they become literals.
    DxilAbbrevOp call[5] = {lit(FUNC_CALL), lit(0), lit(CALL_EXPLICIT_TYPE), array(), vbr(6)};
    define(wr, A_FUNC_CALL, call, 5);
    wr.w.end_block();
}

static u64 signed_vbr(s64 v) {
    return v >= 0 ? (u64)v << 1 : ((0 - (u64)v) << 1) | 1;
}

static u32 value_id(const Writer& wr, DxilValue v) {
    return wr.m->values[v].id;
}

// An operand relative to the current instruction (LLVM's pushValue). Forward references wrap around
// in 32 bits, as the reader computes them.
static void rec_value(Writer& wr, DxilValue v) {
    rec_push(wr, (u32)(wr.inst_id - value_id(wr, v)));
}

// An operand followed by its type if it is a forward reference (pushValueAndType).
static void rec_value_type(Writer& wr, DxilValue v) {
    u32 id = value_id(wr, v);
    rec_push(wr, (u32)(wr.inst_id - id));
    if (id >= wr.inst_id) {
        rec_push(wr, wr.m->values[v].type);
        wr.forward = true;
    }
}

static void write_attributes(Writer& wr) {
    DxilModule* m = wr.m;
    if (m->attr_sets.count == 0)
        return;
    wr.w.enter_block(BLOCK_PARAMATTR_GROUP, 3);
    static const struct {
        u32 flag, kind;
    } k_attrs[] = {
        // in LLVM's kind order, as attribute sets are sorted
        {DXIL_FN_NODUPLICATE, ATTR_NO_DUPLICATE},
        {DXIL_FN_NOUNWIND, ATTR_NO_UNWIND},
        {DXIL_FN_READNONE, ATTR_READ_NONE},
        {DXIL_FN_READONLY, ATTR_READ_ONLY},
    };
    for (u32 i = 0; i < m->attr_sets.count; i++) {
        rec_begin(wr);
        rec_push(wr, i + 1);       // group id
        rec_push(wr, 0xFFFFFFFFu); // applies to the function itself
        for (u32 a = 0; a < ARRAY_COUNT(k_attrs); a++)
            if (m->attr_sets[i] & k_attrs[a].flag) {
                rec_push(wr, 0); // enum attribute
                rec_push(wr, k_attrs[a].kind);
            }
        // String attributes after the enum ones (sorted by key, as LLVM keeps them).
        if (m->attr_sets[i] & DXIL_FN_WAVE_OPS_INCLUDE_HELPER_LANES) {
            rec_push(wr, 3); // string attribute without a value: the key's characters, then 0
            for (const char* c = "waveops-include-helper-lanes"; *c; c++)
                rec_push(wr, (u8)*c);
            rec_push(wr, 0);
        }
        rec_emit(wr, 3); // PARAMATTR_GRP_CODE_ENTRY
    }
    wr.w.end_block();
    wr.w.enter_block(BLOCK_PARAMATTR, 3);
    for (u32 i = 0; i < m->attr_sets.count; i++) {
        rec_begin(wr);
        rec_push(wr, i + 1);
        rec_emit(wr, 2); // PARAMATTR_CODE_ENTRY: the groups of attribute list i + 1
    }
    wr.w.end_block();
}

static void write_types(Writer& wr) {
    DxilModule* m = wr.m;
    wr.w.enter_block(BLOCK_TYPE, 4);
    rec_begin(wr);
    rec_push(wr, m->types.count);
    rec_emit(wr, TYPE_NUMENTRY);
    for (u32 i = 0; i < m->types.count; i++) {
        const TypeEntry& t = m->types[i];
        rec_begin(wr);
        switch (t.kind) {
        case TK_VOID:
            rec_emit(wr, TYPE_VOID);
            break;
        case TK_INT:
            rec_push(wr, t.a);
            rec_emit(wr, TYPE_INTEGER);
            break;
        case TK_FLOAT:
            rec_emit(wr, t.a == 16 ? TYPE_HALF : t.a == 32 ? TYPE_FLOAT : TYPE_DOUBLE);
            break;
        case TK_POINTER:
            rec_push(wr, t.a);
            rec_push(wr, t.b);
            rec_emit(wr, TYPE_POINTER);
            break;
        case TK_ARRAY:
            rec_push(wr, t.b);
            rec_push(wr, t.a);
            rec_emit(wr, TYPE_ARRAY);
            break;
        case TK_STRUCT:
            if (t.name) {
                rec_string(wr, string_at(m, t.name - 1));
                rec_emit(wr, TYPE_STRUCT_NAME);
                rec_begin(wr);
            }
            rec_push(wr, 0); // not packed
            for (u32 k = 0; k < t.count; k++)
                rec_push(wr, m->type_ops[t.first + k]);
            rec_emit(wr, t.name ? TYPE_STRUCT_NAMED : TYPE_STRUCT_ANON);
            break;
        case TK_FUNCTION:
            rec_push(wr, 0); // not vararg
            rec_push(wr, t.a);
            for (u32 k = 0; k < t.count; k++)
                rec_push(wr, m->type_ops[t.first + k]);
            rec_emit(wr, TYPE_FUNCTION);
            break;
        }
    }
    wr.w.end_block();
}

static void write_globals_and_functions(Writer& wr) {
    DxilModule* m = wr.m;
    rec_begin(wr);
    rec_string(wr, k_triple);
    rec_emit(wr, MODULE_TRIPLE);
    rec_begin(wr);
    rec_string(wr, m->native_16bit ? k_datalayout_16bit : k_datalayout);
    rec_emit(wr, MODULE_DATALAYOUT);
    for (u32 i = 0; i < m->globals.count; i++) {
        const GlobalEntry& g = m->globals[i];
        rec_begin(wr);
        rec_push(wr, g.value_type);
        rec_push(wr, (g.address_space << 2) | 2 /* explicit type */ | (g.constant ? 1 : 0));
        rec_push(wr, g.init ? value_id(wr, g.init) + 1 : 0);
        rec_push(wr, g.init ? 3 /* internal */ : 0 /* external */);
        rec_push(wr, encode_align(g.align));
        rec_push(wr, 0); // section
        rec_emit(wr, MODULE_GLOBALVAR);
    }
    for (u32 i = 0; i < m->functions.count; i++) {
        const FunctionEntry& f = m->functions[i];
        rec_begin(wr);
        rec_push(wr, f.type);
        rec_push(wr, 0);                 // calling convention: C
        rec_push(wr, f.defined ? 0 : 1); // is a declaration
        rec_push(wr, 0);                 // linkage: external
        rec_push(wr, f.attr_set);        // attribute list
        for (u32 k = 0; k < 10; k++)     // alignment, section, visibility, gc, unnamed_addr,
            rec_push(wr, 0);             // prologue, dll storage, comdat, prefix, personality
        rec_emit(wr, MODULE_FUNCTION);
    }
}

// Numbers globals, functions, constants (grouped by type, aggregates last so their members precede
// them) and instruction results the way the reader will. Fills m->order with the constant order.
static void assign_ids(DxilModule* m, u32* first_inst_id) {
    u32 id = 0;
    for (u32 i = 0; i < m->globals.count; i++)
        m->values[m->globals[i].value].id = id++;
    for (u32 i = 0; i < m->functions.count; i++)
        m->values[m->functions[i].value].id = id++;
    // Counting sort of the constants by (aggregate, type).
    u32 keys = m->types.count * 2;
    DxilArray<u32>& order = m->order;
    order.clear();
    if (!order.reserve(m->consts.count + keys + 1))
        return;
    u32* counts = order.data + m->consts.count; // scratch after the order itself
    memset(counts, 0, (keys + 1) * sizeof(u32));
    for (u32 i = 0; i < m->consts.count; i++) {
        const ConstEntry& c = m->consts[i];
        counts[(c.kind == CK_AGGREGATE ? m->types.count : 0) + c.type + 1]++;
    }
    for (u32 k = 1; k <= keys; k++)
        counts[k] += counts[k - 1];
    for (u32 i = 0; i < m->consts.count; i++) {
        const ConstEntry& c = m->consts[i];
        order.data[counts[(c.kind == CK_AGGREGATE ? m->types.count : 0) + c.type]++] = i;
    }
    order.count = m->consts.count;
    for (u32 i = 0; i < order.count; i++)
        m->values[m->consts[order[i]].value].id = id++;
    *first_inst_id = id;
    for (u32 b = 0; b < m->blocks.count; b++)
        for (u32 i = m->blocks[b].first; i != k_none; i = m->insts[i].next)
            if (m->insts[i].value)
                m->values[m->insts[i].value].id = id++;
}

static void write_constants(Writer& wr) {
    DxilModule* m = wr.m;
    if (m->order.count == 0)
        return;
    wr.w.enter_block(BLOCK_CONSTANTS, 4);
    DxilType current = DXIL_NO_TYPE;
    for (u32 i = 0; i < m->order.count; i++) {
        const ConstEntry& c = m->consts[m->order[i]];
        if (c.type != current) {
            rec_begin(wr);
            rec_push(wr, c.type);
            rec_emit_abbrev(wr, CST_SETTYPE, A_CST_SETTYPE);
            current = c.type;
        }
        rec_begin(wr);
        switch (c.kind) {
        case CK_INT: {
            u32 width = type_at(m, c.type)->a;
            s64 v = width < 64 ? (s64)(c.bits << (64 - width)) >> (64 - width) : (s64)c.bits;
            rec_push(wr, signed_vbr(v));
            rec_emit_abbrev(wr, CST_INTEGER, A_CST_INTEGER);
            break;
        }
        case CK_FLOAT:
            rec_push(wr, c.bits);
            rec_emit(wr, CST_FLOAT);
            break;
        case CK_UNDEF:
            rec_emit_abbrev(wr, CST_UNDEF, A_CST_UNDEF);
            break;
        case CK_NULL:
            rec_emit_abbrev(wr, CST_NULL, A_CST_NULL);
            break;
        case CK_AGGREGATE:
            for (u32 k = 0; k < c.count; k++)
                rec_push(wr, value_id(wr, m->const_ops[c.first + k]));
            rec_emit(wr, CST_AGGREGATE);
            break;
        }
    }
    wr.w.end_block();
}

static void write_metadata(Writer& wr) {
    DxilModule* m = wr.m;
    if (m->mds.count == 0 && m->named.count == 0 && m->md_kinds.count == 0)
        return;
    wr.w.enter_block(BLOCK_METADATA, 3);
    DxilAbbrevOp string_ops[3] = {lit(MD_STRING), array(), fixed(8)};
    DxilAbbrevOp name_ops[3] = {lit(MD_NAME), array(), fixed(8)};
    define(wr, A_MD_STRING, string_ops, 3);
    define(wr, A_MD_NAME, name_ops, 3);
    for (u32 i = 0; i < m->mds.count; i++) {
        const MdEntry& e = m->mds[i];
        rec_begin(wr);
        switch (e.kind) {
        case MK_STRING:
            rec_string(wr, string_at(m, e.a));
            rec_emit_abbrev(wr, MD_STRING, A_MD_STRING);
            break;
        case MK_VALUE:
            rec_push(wr, m->values[e.a].type);
            rec_push(wr, value_id(wr, e.a));
            rec_emit(wr, MD_VALUE);
            break;
        case MK_NODE:
            for (u32 k = 0; k < e.count; k++)
                rec_push(wr, m->md_ops[e.first + k]); // handle = id + 1, 0 = null: the encoding
            rec_emit(wr, MD_NODE);
            break;
        }
    }
    for (u32 i = 0; i < m->named.count; i++) {
        const NamedMd& n = m->named[i];
        rec_begin(wr);
        rec_string(wr, string_at(m, n.name));
        rec_emit_abbrev(wr, MD_NAME, A_MD_NAME);
        rec_begin(wr);
        for (u32 k = 0; k < n.count; k++)
            rec_push(wr, m->md_ops[n.first + k] - 1);
        rec_emit(wr, MD_NAMED_NODE);
    }
    // The kinds of instruction metadata: [kind, name...] (LLVM 3.7 writes them in this block too).
    for (u32 k = 0; k < m->md_kinds.count; k++) {
        rec_begin(wr);
        rec_push(wr, k);
        rec_string(wr, string_at(m, m->md_kinds[k]));
        rec_emit(wr, MD_KIND);
    }
    wr.w.end_block();
}

// The function's instruction metadata: [instruction, (kind, node)...] per instruction, the instruction
// numbered among all of the function's (void ones too), the node by its id.
static void write_attachments(Writer& wr) {
    DxilModule* m = wr.m;
    if (m->attachments.count == 0)
        return;
    wr.w.enter_block(BLOCK_METADATA_ATTACHMENT, 3);
    for (u32 i = 0; i < m->attachments.count; i++) {
        const MdAttachment& a = m->attachments[i];
        rec_begin(wr);
        rec_push(wr, m->inst_position[a.inst]);
        rec_push(wr, a.kind);
        rec_push(wr, a.node - 1);
        rec_emit(wr, MD_ATTACHMENT);
    }
    wr.w.end_block();
}

// A VST_CODE_ENTRY record [value id, name...] with the narrowest name encoding that fits.
static void emit_symbol(Writer& wr) {
    bool is_char6 = true, is_char7 = true;
    for (u32 i = 2; i < wr.r.count; i++) {
        u64 c = wr.r[i];
        is_char6 &= (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
                    c == '_';
        is_char7 &= c < 128;
    }
    rec_emit_abbrev(wr, 1, is_char6 ? A_VST_ENTRY_6 : is_char7 ? A_VST_ENTRY_7 : A_VST_ENTRY_8);
}

static void write_symbol_table(Writer& wr) {
    DxilModule* m = wr.m;
    if (m->globals.count == 0 && m->functions.count == 0)
        return;
    wr.w.enter_block(BLOCK_VALUE_SYMTAB, 4);
    for (u32 i = 0; i < m->globals.count; i++) {
        rec_begin(wr);
        rec_push(wr, value_id(wr, m->globals[i].value));
        rec_string(wr, string_at(m, m->globals[i].name));
        emit_symbol(wr);
    }
    for (u32 i = 0; i < m->functions.count; i++) {
        rec_begin(wr);
        rec_push(wr, value_id(wr, m->functions[i].value));
        rec_string(wr, string_at(m, m->functions[i].name));
        emit_symbol(wr);
    }
    wr.w.end_block();
}

static void write_instruction(Writer& wr, const InstEntry& e) {
    DxilModule* m = wr.m;
    const u32* op = &m->ops[e.first];
    rec_begin(wr);
    switch (e.op) {
    case IO_BINOP:
        rec_value_type(wr, op[0]);
        rec_value(wr, op[1]);
        rec_push(wr, e.sub);
        if (e.flags)
            rec_push(wr, e.flags);
        if (wr.forward)
            rec_emit(wr, FUNC_BINOP);
        else
            rec_emit_abbrev(wr, FUNC_BINOP, e.flags ? A_FUNC_BINOP_FLAGS : A_FUNC_BINOP);
        break;
    case IO_CAST:
        rec_value_type(wr, op[0]);
        rec_push(wr, e.type);
        rec_push(wr, e.sub);
        if (wr.forward)
            rec_emit(wr, FUNC_CAST);
        else
            rec_emit_abbrev(wr, FUNC_CAST, A_FUNC_CAST);
        break;
    case IO_CMP:
        rec_value_type(wr, op[0]);
        rec_value(wr, op[1]);
        rec_push(wr, e.sub);
        rec_emit(wr, FUNC_CMP2);
        break;
    case IO_SELECT:
        rec_value_type(wr, op[1]);
        rec_value(wr, op[2]);
        rec_value_type(wr, op[0]);
        rec_emit(wr, FUNC_VSELECT);
        break;
    case IO_EXTRACT:
        rec_value_type(wr, op[0]);
        rec_push(wr, e.extra);
        rec_emit(wr, FUNC_EXTRACTVAL);
        break;
    case IO_PHI:
        rec_push(wr, e.type);
        for (u32 i = 0; i < e.count; i += 2) {
            rec_push(wr, signed_vbr((s64)wr.inst_id - (s64)value_id(wr, op[i])));
            rec_push(wr, op[i + 1]);
        }
        rec_emit(wr, FUNC_PHI);
        break;
    case IO_CALL:
        rec_push(wr, 0); // no call-site attributes
        rec_push(wr, CALL_EXPLICIT_TYPE);
        rec_push(wr, m->functions[m->values[op[0]].index].type);
        rec_value_type(wr, op[0]);
        for (u32 i = 1; i < e.count; i++)
            rec_value(wr, op[i]);
        rec_emit_abbrev(wr, FUNC_CALL, A_FUNC_CALL);
        break;
    case IO_ALLOCA:
        rec_push(wr, op[0]);
        rec_push(wr, dxil_type_int(m, 32));
        rec_push(wr, value_id(wr, dxil_const_i32(m, 1))); // absolute
        rec_push(wr, e.extra | ALLOCA_EXPLICIT_TYPE);
        rec_emit(wr, FUNC_ALLOCA);
        break;
    case IO_LOAD:
        rec_value_type(wr, op[0]);
        rec_push(wr, e.type);
        rec_push(wr, e.extra);
        rec_push(wr, 0); // not volatile
        if (wr.forward)
            rec_emit(wr, FUNC_LOAD);
        else
            rec_emit_abbrev(wr, FUNC_LOAD, A_FUNC_LOAD);
        break;
    case IO_STORE:
        rec_value_type(wr, op[0]);
        rec_value_type(wr, op[1]);
        rec_push(wr, e.extra);
        rec_push(wr, 0);
        rec_emit(wr, FUNC_STORE);
        break;
    case IO_GEP:
        rec_push(wr, e.flags);
        rec_push(wr, e.extra);
        for (u32 i = 0; i < e.count; i++)
            rec_value_type(wr, op[i]);
        rec_emit_abbrev(wr, FUNC_GEP, A_FUNC_GEP); // the array takes any operand list
        break;
    case IO_ATOMIC:
        rec_value_type(wr, op[0]);
        rec_value(wr, op[1]);
        rec_push(wr, e.sub);
        rec_push(wr, 0); // not volatile
        rec_push(wr, ORDERING_SEQ_CST);
        rec_push(wr, SYNCHSCOPE_CROSS);
        rec_emit(wr, FUNC_ATOMICRMW);
        break;
    case IO_CMPXCHG:
        rec_value_type(wr, op[0]);
        rec_value_type(wr, op[1]);
        rec_value(wr, op[2]);
        rec_push(wr, 0); // not volatile
        rec_push(wr, ORDERING_SEQ_CST);
        rec_push(wr, SYNCHSCOPE_CROSS);
        rec_push(wr, ORDERING_SEQ_CST); // failure ordering
        rec_push(wr, 0);                // strong
        rec_emit(wr, FUNC_CMPXCHG);
        break;
    case IO_BR:
        rec_push(wr, op[0]);
        rec_emit(wr, FUNC_BR);
        break;
    case IO_CBR:
        rec_push(wr, op[1]);
        rec_push(wr, op[2]);
        rec_value(wr, op[0]);
        rec_emit(wr, FUNC_BR);
        break;
    case IO_SWITCH:
        rec_push(wr, m->values[op[0]].type);
        rec_value(wr, op[0]);
        rec_push(wr, op[1]);
        for (u32 i = 2; i < e.count; i += 2) {
            rec_push(wr, value_id(wr, op[i])); // case values are absolute ids
            rec_push(wr, op[i + 1]);
        }
        rec_emit(wr, FUNC_SWITCH);
        break;
    case IO_RET:
        if (e.count)
            rec_value_type(wr, op[0]);
        if (wr.forward)
            rec_emit(wr, FUNC_RET);
        else
            rec_emit_abbrev(wr, FUNC_RET, e.count ? A_FUNC_RET_VAL : A_FUNC_RET_VOID);
        break;
    }
}

static void write_function(Writer& wr, u32 first_inst_id) {
    DxilModule* m = wr.m;
    wr.w.enter_block(BLOCK_FUNCTION, 4);
    rec_begin(wr);
    rec_push(wr, m->blocks.count);
    rec_emit(wr, FUNC_DECLAREBLOCKS);
    wr.inst_id = first_inst_id;
    bool attached = m->attachments.count != 0 && m->inst_position.reserve(m->insts.count);
    if (attached)
        m->inst_position.count = m->insts.count;
    u32 position = 0;
    for (u32 b = 0; b < m->blocks.count; b++)
        for (u32 i = m->blocks[b].first; i != k_none; i = m->insts[i].next) {
            const InstEntry& e = m->insts[i];
            write_instruction(wr, e);
            if (e.value)
                wr.inst_id++;
            if (attached)
                m->inst_position[i] = position;
            position++;
        }
    if (attached)
        write_attachments(wr);
    else if (m->attachments.count)
        fail(m, "out of memory");
    wr.w.end_block();
}

// Everything the bitcode needs that building cannot check as it goes.
static bool check_complete(DxilModule* m) {
    if (!m->definition) {
        fail(m, "the module has no function definition");
        return false;
    }
    for (u32 b = 0; b < m->blocks.count; b++) {
        if (!m->blocks[b].terminated) {
            fail(m, "block %u has no terminator", b);
            return false;
        }
        for (u32 i = m->blocks[b].first; i != k_none; i = m->insts[i].next) {
            const InstEntry& e = m->insts[i];
            if (e.op != IO_PHI)
                continue;
            for (u32 k = 0; k < e.count; k += 2)
                if (m->ops[e.first + k + 1] == k_none) {
                    fail(m, "phi in block %u is missing incoming edge %u", b, k / 2);
                    return false;
                }
        }
    }
    return true;
}

bool dxil_module_write(DxilModule* m, DxilBytes* out) {
    if (dxil_module_error(m) || !check_complete(m))
        return false;
    // Types and constants written lazily below (alloca's i32 1) must exist before numbering.
    for (u32 i = 0; i < m->insts.count; i++)
        if (m->insts[i].op == IO_ALLOCA)
            dxil_const_i32(m, 1);
    dxil_type_int(m, 32);
    u32 first_inst_id = 0;
    assign_ids(m, &first_inst_id);
    if (dxil_module_error(m))
        return false;

    u32 type_bits = 1;
    while ((1u << type_bits) < m->types.count)
        type_bits++;
    Writer wr = {m, DxilBitWriter(), m->record, 0, type_bits, false};
    wr.w.magic('B', 'C', 0xC0, 0xDE);
    wr.w.enter_block(BLOCK_MODULE, 3);
    rec_begin(wr);
    rec_push(wr, 1); // version 1: relative operand ids
    rec_emit(wr, MODULE_VERSION);
    write_blockinfo(wr);
    write_attributes(wr);
    write_types(wr);
    write_globals_and_functions(wr);
    write_constants(wr);
    write_metadata(wr);
    write_symbol_table(wr);
    write_function(wr, first_inst_id);
    wr.w.end_block();

    bool ok = !wr.w.failed() && !dxil_module_error(m);
    if (!ok)
        fail(m, "bitcode: %s", wr.w.failed() ? wr.w.error() : "out of memory");
    else
        out->append(wr.w.out.data, wr.w.out.size);
    m->stats.types = m->types.count;
    m->stats.constants = m->consts.count;
    m->stats.instructions = m->insts.count;
    m->stats.blocks = m->blocks.count;
    m->stats.metadata = m->mds.count;
    m->stats.bitcode_bytes = wr.w.out.size;
    wr.w.release();
    return ok && !out->failed;
}

DxilModuleStats dxil_module_stats(const DxilModule* m) {
    return m->stats;
}
