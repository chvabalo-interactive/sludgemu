// The shader IR (see ir.h): pools, builders that fold and number values, SSA construction, the passes and
// the read interface.
//
// Layout: values, instructions and every variable-length list (operands, phi and branch block lists,
// switch cases, struct constant fields) live in a few growable pools owned by the module, so building a
// program allocates nothing per instruction once the pools have grown. Instructions refer to values by
// id; a value replaced later (a trivial phi, a value numbered onto an equal one) gets a forward link that
// operands follow, which saves keeping use lists. ir_optimize resolves every operand, compacts the blocks
// and renumbers values densely for the writer.

#include "shader/ir.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/array.h"
#include "common/log.h"
#include "shader/dxil/dxil_shader.h"
#include "shader/dxil_ops.h"
#include "shader/text.h"

// --- data ---------------------------------------------------------------------------------------------

enum : u8 {
    INST_DEAD = 1,       // folded, forwarded or dead code: in no block list
    INST_INCOMPLETE = 2, // a phi of an unsealed block, completed by ir_seal
    INST_LIVE = 4,       // dead code removal mark
    INST_INVARIANT = 8,  // a dx.op read of memory nothing writes while the program runs (ir_dxop_invariant)
};

// When two instructions with the same operands compute the same value.
enum NumberKind : u8 {
    NUMBER_NEVER,  // side effects and terminators
    NUMBER_PURE,   // always
    NUMBER_MEMORY, // when no side effect lies between them (same block)
    NUMBER_WAVE,   // pure wave query (same active lanes, no intervening discard/barrier)
    NUMBER_PHI,    // in the same block
};

// 16 bytes: the passes walk values at random, so their size is cache traffic.
struct Value {
    u64 bits;      // constants: the bits (zero extended); struct constants: offset of the fields;
                   // instruction results: the instruction (see value_def)
    IrVal forward; // IR_NONE, or the value this one was replaced by
    IrType type;
    IrValueKind kind;
    u8 field_count; // struct constants
};

static u32 value_def(const Value& v) {
    return (u32)v.bits;
}

struct Inst {
    IrOpcode opcode;
    IrType type;
    u8 sub;
    IrType overload;
    u8 flags;
    IrBlock block;
    IrVal value;
    u32 aux;
    u32 epoch; // NUMBER_MEMORY: the side effect count it was built after
    u32 args;  // offsets into IrModule::operands
    u32 arg_count;
    u32 blocks; // a phi's blocks are always its block's predecessor list
    u32 block_count;
    u32 cases;
};

struct Block {
    Array<u32> phis; // instruction indices
    Array<u32> body; // the terminator is last
    u32 pred_head;   // predecessor links, in edge order, until sealed
    u32 pred_tail;
    u32 pred_count;
    u32 preds;      // once sealed: offset of the predecessor list in operands
    u32 incomplete; // head of the incomplete phi list (1 + index into IrModule::incomplete)
    u32 epoch;      // the side effect count, for numbering memory reads
    bool sealed;
    bool terminated;
    bool removed;
};

struct PredLink {
    IrBlock pred;
    u32 next; // 1 + index, 0 ends
};

struct IncompletePhi {
    IrVar var;
    u32 inst;
    u32 next;
};

// A phi whose operands read_var is reading: the predecessor it reads next, and where the chain of
// blocks that led to the phi's block starts (they get the phi's final value).
struct ReadFrame {
    u32 phi;
    IrBlock block;
    u32 next;
    u32 chain_begin;
};

// A variable keeps its newest definition at hand: most reads and writes happen in the block being built,
// and this way the definition map is written once per variable and block instead of once per write.
struct Var {
    IrType type;
    IrBlock last_block; // IR_NO_BLOCK: none yet
    IrVal last_value;   // the definition in last_block, newer than any entry in the map for that block
    IrVal unpredicated; // written under the write predicate: the value from before (else IR_NONE)
};

struct ArrayInfo {
    IrArrayKind kind;
    u32 elements;
    u32 data; // IR_ARRAY_CONSTANT: offset of the values in IrModule::array_data
};

// Open addressing table of ids (instruction indices or value ids); 0 is an empty slot. The owner hashes
// and compares, the table only stores.
struct IdTable {
    Array<u32> slots;
    u32 used;
};

// (variable, block) -> value, for SSA construction. Key and value share a slot, so a probe touches one
// cache line.
struct DefSlot {
    u64 key;
    IrVal value; // IR_NONE: empty
};

struct DefMap {
    Array<DefSlot> slots;
    u32 used;
};

// Dominator tree of the reachable blocks.
struct Dominators {
    Array<u32> rpo_index; // per block; ~0 when unreachable
    Array<u32> order;     // reachable blocks in reverse post order
    Array<u32> idom;
    Array<u32> pre; // dominator tree preorder and postorder numbers
    Array<u32> post;
    Array<u32> first_child;
    Array<u32> next_sibling;
    Array<u32> preorder; // blocks in dominator tree preorder
    Array<u32> stack;
};

// A direct-mapped cache in front of the constant table: front ends ask for the same few constants all the
// time (0, 1, -1, masks, opcodes), and this avoids the table's probing.
struct ConstCacheEntry {
    u64 bits;
    IrVal id; // 0: empty
    IrType type;
};

// Keep an outer mask across short chains of nested writes, including the
// intervening arithmetic guards. Losing a fact only forgoes an optimization.
struct Demand {
    static constexpr u32 limit = 4;
    IrVal condition[limit];
    bool truth[limit];
    bool seen;
};

struct IrModule {
    Array<Value> values;
    Array<Inst> insts;
    Array<u32> operands;
    Array<Block> blocks;
    u32 blocks_initialized; // block slots whose arrays exist (kept over ir_reset)
    Array<PredLink> pred_links;
    Array<IncompletePhi> incomplete;
    Array<Var> vars;
    Array<ArrayInfo> arrays;
    Array<u32> array_data; // constant arrays' values
    DefMap defs;
    IdTable consts;
    IdTable numbered;
    bool numbering_scoped;            // ir_optimize's table: dominator scoped instead of per block
    bool consts_stale;                // after ir_optimize renumbered the values
    ConstCacheEntry const_cache[256]; // recent constants, ahead of the table
    IrVal undefs[IR_TYPE_COUNT];
    IrBlock current;
    IrVal write_predicate;   // ir_begin_writes
    Array<IrVar> predicated; // the variables written under it
    u32 epoch;
    bool optimized;
    bool fast_math; // ir_set_fast_math (a setting: ir_reset keeps it)
    bool single_wave_group; // one guest wave issued as exactly lanes threads; cleared on reset
    bool full_wave_votes; // WaveAnyTrue includes every executing lane, including helpers
    u32 lanes;      // ir_set_wave_lanes (a setting), 0: unknown
    char error[256];

    // Scratch for the passes, kept for the next program.
    Dominators dom;
    Array<u32> work;
    Array<u32> remap;
    Array<Demand> demands;
    Array<u32> loops; // hoist_loop_invariants: the loop forest
    Array<u8> marks;
    Array<Block> blocks_scratch; // shallow copies while sweep_and_compact permutes the blocks
    Array<ReadFrame> read_frames; // read_var's explicit stack
    Array<IrBlock> read_chain;
};

// --- helpers --------------------------------------------------------------------------------------------

static void set_error(IrModule* m, const char* format, ...) {
    if (m->error[0])
        return; // the first error is the useful one
    va_list args;
    va_start(args, format);
    vsnprintf(m->error, sizeof m->error, format, args);
    va_end(args);
    LOG_E("shader", "IR: %s", m->error);
}

static u64 mix64(u64 h) {
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 33;
    return h;
}

static u32 type_bits(IrType t) {
    switch (t) {
    case IR_I1:
        return 1;
    case IR_I8:
        return 8;
    case IR_I16:
    case IR_F16:
        return 16;
    case IR_I32:
    case IR_F32:
        return 32;
    case IR_I64:
    case IR_F64:
        return 64;
    default:
        return 0;
    }
}

static u64 type_mask(IrType t) {
    u32 bits = type_bits(t);
    return bits >= 64 ? ~0ull : (1ull << bits) - 1;
}

static bool is_int(IrType t) {
    return t == IR_I1 || t == IR_I8 || t == IR_I16 || t == IR_I32 || t == IR_I64;
}

static bool is_float(IrType t) {
    return t == IR_F16 || t == IR_F32 || t == IR_F64;
}

static s64 sign_extend(u64 bits, IrType t) {
    u32 n = type_bits(t);
    if (n >= 64)
        return (s64)bits;
    u64 sign = 1ull << (n - 1);
    return (s64)((bits ^ sign) - sign);
}

// Field types of DXIL's aggregates; 0 fields for scalars.
static u32 aggregate_fields(IrType t, IrType* fields) {
    IrType f = IR_VOID;
    u32 n = 0;
    switch (t) {
    case IR_RESRET_I32:
        f = IR_I32;
        n = 5;
        break;
    case IR_RESRET_F32:
        f = IR_F32;
        n = 5;
        break;
    case IR_RESRET_F16:
        f = IR_F16;
        n = 5;
        break;
    case IR_RESRET_I16:
        f = IR_I16;
        n = 5;
        break;
    case IR_CBUFRET_I32:
    case IR_DIMENSIONS:
    case IR_FOURI32:
        f = IR_I32;
        n = 4;
        break;
    case IR_CBUFRET_F32:
        f = IR_F32;
        n = 4;
        break;
    case IR_SPLITDOUBLE:
    case IR_RESPROPS:
    case IR_TWOI32:
        f = IR_I32;
        n = 2;
        break;
    case IR_SAMPLEPOS:
        f = IR_F32;
        n = 2;
        break;
    case IR_RESBIND:
        f = IR_I32;
        n = 4;
        break;
    case IR_I32C:
        f = IR_I32;
        n = 2;
        break;
    default:
        return 0;
    }
    for (u32 i = 0; i < n; i++)
        fields[i] = f;
    if (t >= IR_RESRET_I32 && t <= IR_RESRET_I16)
        fields[4] = IR_I32; // the status word
    if (t == IR_RESBIND)
        fields[3] = IR_I8; // the resource class
    if (t == IR_I32C)
        fields[1] = IR_I1;
    return n;
}

static IrVal resolve(const IrModule* m, IrVal v) {
    while (m->values.data[v].forward)
        v = m->values.data[v].forward;
    return v;
}

// Resolves and shortens the chain, so long chains of replaced phis are walked once.
static IrVal resolve_compress(IrModule* m, IrVal v) {
    IrVal root = resolve(m, v);
    while (v != root) {
        IrVal next = m->values[v].forward;
        m->values[v].forward = root;
        v = next;
    }
    return root;
}

static void forward_value(IrModule* m, IrVal from, IrVal to) {
    if (from != to)
        m->values[from].forward = to;
}

static const Inst* def_of(const IrModule* m, IrVal v) {
    const Value& val = m->values.data[v];
    return val.kind == IR_VALUE_INST ? &m->insts.data[value_def(val)] : nullptr;
}

static bool is_const(const IrModule* m, IrVal v) {
    const Value& val = m->values.data[v];
    return val.kind == IR_VALUE_CONST && val.field_count == 0;
}

static bool is_undef(const IrModule* m, IrVal v) {
    return m->values.data[v].kind == IR_VALUE_UNDEF;
}

static u64 const_bits(const IrModule* m, IrVal v) {
    return m->values.data[v].bits;
}

static bool is_terminator(IrOpcode op) {
    return op == IR_OP_BR || op == IR_OP_CBR || op == IR_OP_SWITCH || op == IR_OP_RET;
}

static NumberKind number_kind(const Inst& in) {
    switch (in.opcode) {
    case IR_OP_BINOP:
    case IR_OP_ICMP:
    case IR_OP_FCMP:
    case IR_OP_SELECT:
    case IR_OP_CAST:
    case IR_OP_EXTRACT:
        return NUMBER_PURE;
    case IR_OP_PHI:
        return NUMBER_PHI;
    case IR_OP_LOAD:
        return (in.flags & INST_INVARIANT) ? NUMBER_PURE : NUMBER_MEMORY;
    case IR_OP_DXOP: {
        // Stores and barriers change texels, not the dimensions of a bound view.
        // Reuse a dominating query with the same handle and mip, but don't mark it
        // speculatable: a descriptor may only be valid inside its guard.
        if ((in.flags & INST_INVARIANT) || in.aux == DXOP_GetDimensions)
            return NUMBER_PURE;
        if (in.aux == DXOP_WaveAnyTrue || in.aux == DXOP_WaveAllTrue || in.aux == DXOP_WaveActiveBallot ||
            in.aux == DXOP_WaveActiveBit || in.aux == DXOP_WaveReadLaneFirst || in.aux == DXOP_WaveReadLaneAt ||
            in.aux == DXOP_WavePrefixBitCount || in.aux == DXOP_WaveActiveOp || in.aux == DXOP_WavePrefixOp ||
            in.aux == DXOP_WaveIsFirstLane)
            return NUMBER_WAVE;
        const DxilOpInfo* op = dxil_op_info(in.aux);
        IrOpAttr attr = op ? dxil_op_ir_attr(op) : IR_OP_SIDE_EFFECTS;
        return attr == IR_OP_READNONE ? NUMBER_PURE : attr == IR_OP_READONLY ? NUMBER_MEMORY : NUMBER_NEVER;
    }
    default:
        return NUMBER_NEVER;
    }
}

static bool has_side_effects(const Inst& in) {
    switch (in.opcode) {
    case IR_OP_STORE:
    case IR_OP_ATOMIC:
    case IR_OP_CMPXCHG:
    case IR_OP_BR:
    case IR_OP_CBR:
    case IR_OP_SWITCH:
    case IR_OP_RET:
        return true;
    case IR_OP_DXOP:
        // A wave query cannot be numbered or moved, but it does not write memory,
        // change the active lanes or fence a repeated load/sample in this block.
        return number_kind(in) == NUMBER_NEVER && !dxil_is_wave_op(in.aux);
    default:
        return false;
    }
}

// --- tables ---------------------------------------------------------------------------------------------

typedef u32 (*IdHash)(const IrModule* m, u32 id);

// A table past this many slots that the last program filled to less than an eighth (it grew for a larger
// one before) is released when cleared rather than zeroed: a module reused after a very large program
// would otherwise zero tens of megabytes for every small one after it. One that was needed is kept (and
// zeroed), so that a large program built twice doesn't grow it again.
#define IR_TABLE_KEEP_SLOTS (1u << 16)

static bool table_oversized(u32 slots, u32 used) {
    return slots > IR_TABLE_KEEP_SLOTS && used < slots / 8;
}

static void table_clear(IdTable& t) {
    if (table_oversized(t.slots.count, t.used))
        t.slots.release();
    else if (t.slots.count)
        memset(t.slots.data, 0, (usize)t.slots.count * sizeof(u32));
    t.used = 0;
}

static void table_insert_raw(IdTable& t, u32 hash, u32 id) {
    u32 mask = t.slots.count - 1;
    u32 i = hash & mask;
    while (t.slots[i])
        i = (i + 1) & mask;
    t.slots[i] = id;
    t.used++;
}

// Makes room for one more id, rehashing the stored ones with `hash`.
static void table_reserve(const IrModule* m, IdTable& t, IdHash hash) {
    if ((t.used + 1) * 2 <= t.slots.count)
        return;
    u32 old_count = t.slots.count;
    u32* old = (u32*)malloc((usize)old_count * sizeof(u32) + 1);
    if (!old)
        FATAL("out of memory rehashing an IR table");
    if (old_count)
        memcpy(old, t.slots.data, (usize)old_count * sizeof(u32));
    u32 count = old_count ? old_count * 2 : 1024;
    t.slots.clear();
    t.slots.resize_zeroed(count);
    t.used = 0;
    for (u32 i = 0; i < old_count; i++) {
        if (old[i])
            table_insert_raw(t, hash(m, old[i]), old[i]);
    }
    free(old);
}

static u64 def_key(IrVar var, IrBlock block) {
    return ((u64)var << 32) | block;
}

static void defs_clear(DefMap& d) {
    if (table_oversized(d.slots.count, d.used))
        d.slots.release();
    else if (d.slots.count)
        memset(d.slots.data, 0, (usize)d.slots.count * sizeof(DefSlot));
    d.used = 0;
}

static u32 def_hash(u64 key) {
    return (u32)((key * 0x9E3779B97F4A7C15ull) >> 32);
}

static IrVal defs_get(const DefMap& d, u64 key) {
    if (!d.used)
        return IR_NONE;
    u32 mask = d.slots.count - 1;
    for (u32 i = def_hash(key) & mask;; i = (i + 1) & mask) {
        const DefSlot& slot = d.slots.data[i];
        if (!slot.value)
            return IR_NONE;
        if (slot.key == key)
            return slot.value;
    }
}

static void defs_put_raw(DefMap& d, u64 key, IrVal value) {
    u32 mask = d.slots.count - 1;
    for (u32 i = def_hash(key) & mask;; i = (i + 1) & mask) {
        DefSlot& slot = d.slots[i];
        if (!slot.value) {
            slot.key = key;
            slot.value = value;
            d.used++;
            return;
        }
        if (slot.key == key) {
            slot.value = value;
            return;
        }
    }
}

static void defs_put(DefMap& d, u64 key, IrVal value) {
    if ((d.used + 1) * 2 > d.slots.count) {
        u32 old_count = d.slots.count;
        DefSlot* old = (DefSlot*)malloc((usize)old_count * sizeof(DefSlot) + 1);
        if (!old)
            FATAL("out of memory growing the IR definition map");
        if (old_count)
            memcpy(old, d.slots.data, (usize)old_count * sizeof(DefSlot));
        d.slots.clear();
        d.slots.resize_zeroed(old_count ? old_count * 2 : 1024);
        d.used = 0;
        for (u32 i = 0; i < old_count; i++) {
            if (old[i].value)
                defs_put_raw(d, old[i].key, old[i].value);
        }
        free(old);
    }
    defs_put_raw(d, key, value);
}

// --- constants ------------------------------------------------------------------------------------------

static u32 const_hash(const IrModule* m, u32 id) {
    const Value& v = m->values.data[id];
    if (!v.field_count)
        return (u32)mix64(v.bits ^ ((u64)v.type << 56)); // as get_const computes it
    // Struct constants: by their fields (`bits` is only where they are stored).
    u64 h = mix64(((u64)v.type << 56) ^ 0x5157);
    const u32* fields = m->operands.data + v.bits;
    for (u32 i = 0; i < v.field_count; i++)
        h = mix64(h ^ fields[i] ^ ((u64)i << 40));
    return (u32)h;
}

static IrVal new_value(IrModule* m, IrValueKind kind, IrType type, u64 bits, u32 def) {
    IrVal id = m->values.count;
    Value* v = m->values.grow(1);
    v->bits = kind == IR_VALUE_INST ? def : bits;
    v->forward = IR_NONE;
    v->type = type;
    v->kind = kind;
    v->field_count = 0;
    return id;
}

static IrVal find_or_add_const(IrModule* m, IrType type, u64 bits, u64 h);

static void rebuild_consts(IrModule* m) {
    memset(m->const_cache, 0, sizeof m->const_cache);
    table_clear(m->consts);
    for (u32 v = 1; v < m->values.count; v++) {
        if (m->values[v].kind == IR_VALUE_CONST) {
            table_reserve(m, m->consts, const_hash);
            table_insert_raw(m->consts, const_hash(m, v), v);
        }
    }
    m->consts_stale = false;
}

static IrVal get_const(IrModule* m, IrType type, u64 bits) {
    if (m->consts_stale)
        rebuild_consts(m);
    bits &= type_mask(type);
    u64 h = mix64(bits ^ ((u64)type << 56));
    ConstCacheEntry& cached = m->const_cache[h >> 56];
    if (cached.id && cached.bits == bits && cached.type == type)
        return cached.id;
    IrVal id = find_or_add_const(m, type, bits, h);
    cached.bits = bits;
    cached.id = id;
    cached.type = type;
    return id;
}

static IrVal find_or_add_const(IrModule* m, IrType type, u64 bits, u64 h) {
    if (m->consts.used) {
        u32 mask = m->consts.slots.count - 1;
        for (u32 i = (u32)h & mask;; i = (i + 1) & mask) {
            u32 id = m->consts.slots.data[i];
            if (!id)
                break;
            const Value& v = m->values.data[id];
            if (v.type == type && v.bits == bits && !v.field_count)
                return id;
        }
    }
    table_reserve(m, m->consts, const_hash);
    IrVal id = new_value(m, IR_VALUE_CONST, type, bits, 0);
    table_insert_raw(m->consts, (u32)h, id);
    return id;
}

IrVal ir_const_bool(IrModule* m, bool v) {
    return get_const(m, IR_I1, v ? 1 : 0);
}
IrVal ir_const_i8(IrModule* m, u8 v) {
    return get_const(m, IR_I8, v);
}
IrVal ir_const_i16(IrModule* m, u16 v) {
    return get_const(m, IR_I16, v);
}
IrVal ir_const_i32(IrModule* m, u32 v) {
    return get_const(m, IR_I32, v);
}
IrVal ir_const_i64(IrModule* m, u64 v) {
    return get_const(m, IR_I64, v);
}
IrVal ir_const_f16(IrModule* m, u16 bits) {
    return get_const(m, IR_F16, bits);
}
IrVal ir_const_f32(IrModule* m, u32 bits) {
    return get_const(m, IR_F32, bits);
}
IrVal ir_const_f64(IrModule* m, u64 bits) {
    return get_const(m, IR_F64, bits);
}

IrVal ir_undef(IrModule* m, IrType type) {
    if (type >= IR_TYPE_COUNT || type == IR_VOID) {
        set_error(m, "undef of type %u", type);
        type = IR_I32;
    }
    if (!m->undefs[type])
        m->undefs[type] = new_value(m, IR_VALUE_UNDEF, type, 0, 0);
    return m->undefs[type];
}

IrVal ir_const_struct(IrModule* m, IrType type, const u32* fields, u32 count) {
    IrType field_types[8];
    u32 n = aggregate_fields(type, field_types);
    if (!n || n != count) {
        set_error(m, "struct constant of type %u with %u fields", type, count);
        return ir_undef(m, type == IR_VOID ? IR_I32 : type);
    }
    if (m->consts_stale)
        rebuild_consts(m);
    // Hash as a candidate first, so an existing equal constant costs no pool space.
    IrVal id = new_value(m, IR_VALUE_CONST, type, m->operands.count, 0);
    m->values[id].field_count = (u8)count;
    u32* dst = m->operands.grow(count);
    for (u32 i = 0; i < count; i++)
        dst[i] = (u32)(fields[i] & type_mask(field_types[i]));
    u32 h = const_hash(m, id);
    if (m->consts.used) {
        u32 mask = m->consts.slots.count - 1;
        for (u32 i = h & mask;; i = (i + 1) & mask) {
            u32 other = m->consts.slots.data[i];
            if (!other)
                break;
            const Value& v = m->values.data[other];
            if (v.type == type && v.field_count == count &&
                !memcmp(m->operands.data + v.bits, dst, count * sizeof(u32))) {
                m->operands.count -= count;
                m->values.count--;
                return other;
            }
        }
    }
    table_reserve(m, m->consts, const_hash);
    table_insert_raw(m->consts, h, id);
    return id;
}

IrType ir_type(const IrModule* m, IrVal v) {
    return m->values.data[v].type;
}

bool ir_const_value(const IrModule* m, IrVal v, u64* bits) {
    v = resolve(m, v);
    if (!is_const(m, v))
        return false;
    *bits = const_bits(m, v);
    return true;
}

u32 ir_const_fields(const IrModule* m, IrVal v, u32* fields, u32 max) {
    v = resolve(m, v);
    const Value& val = m->values.data[v];
    if (val.kind != IR_VALUE_CONST || !val.field_count)
        return 0;
    for (u32 i = 0; i < val.field_count && i < max; i++)
        fields[i] = m->operands.data[val.bits + i];
    return val.field_count;
}

// --- module -----------------------------------------------------------------------------------------------

IrModule* ir_create() {
    // Aggregates of plain arrays: zeroed memory is their empty state.
    IrModule* m = (IrModule*)calloc(1, sizeof(IrModule));
    if (!m)
        FATAL("out of memory creating an IR module");
    ir_reset(m);
    return m;
}

static void release_dominators(Dominators& d) {
    d.rpo_index.release();
    d.order.release();
    d.idom.release();
    d.pre.release();
    d.post.release();
    d.first_child.release();
    d.next_sibling.release();
    d.preorder.release();
    d.stack.release();
}

static u64 release_module_pools(IrModule* m) {
    if (!m)
        return 0;
    u64 bytes = 0;
    auto release = [&](auto& a) {
        bytes += (u64)a.capacity * (u64)sizeof(a.data[0]);
        a.release();
    };
    for (u32 i = 0; i < m->blocks_initialized; i++) {
        release(m->blocks.data[i].phis);
        release(m->blocks.data[i].body);
    }
    release(m->values);
    release(m->insts);
    release(m->operands);
    release(m->blocks);
    release(m->pred_links);
    release(m->incomplete);
    release(m->vars);
    release(m->predicated);
    release(m->arrays);
    release(m->array_data);
    release(m->defs.slots);
    m->defs.used = 0;
    release(m->consts.slots);
    m->consts.used = 0;
    release(m->numbered.slots);
    m->numbered.used = 0;
    release(m->dom.rpo_index);
    release(m->dom.order);
    release(m->dom.idom);
    release(m->dom.pre);
    release(m->dom.post);
    release(m->dom.first_child);
    release(m->dom.next_sibling);
    release(m->dom.preorder);
    release(m->dom.stack);
    release(m->work);
    release(m->remap);
    release(m->demands);
    release(m->loops);
    release(m->marks);
    release(m->blocks_scratch);
    release(m->read_frames);
    release(m->read_chain);
    m->blocks_initialized = 0;
    return bytes;
}

void ir_reset(IrModule* m) {
    m->values.clear();
    m->insts.clear();
    m->operands.clear();
    m->blocks.clear();
    m->pred_links.clear();
    m->incomplete.clear();
    m->vars.clear();
    m->arrays.clear();
    m->array_data.clear();
    defs_clear(m->defs);
    table_clear(m->consts);
    table_clear(m->numbered);
    memset(m->const_cache, 0, sizeof m->const_cache);
    m->consts_stale = false;
    m->numbering_scoped = false;
    memset(m->undefs, 0, sizeof m->undefs);
    m->current = IR_NO_BLOCK;
    m->write_predicate = IR_NONE;
    m->predicated.clear();
    m->epoch = 0;
    m->optimized = false;
    m->single_wave_group = false;
    m->full_wave_votes = false;
    m->error[0] = 0;
    // Id 0 of values and instructions means "none" (and an empty table slot).
    new_value(m, IR_VALUE_UNDEF, IR_VOID, 0, 0);
    Inst* none = m->insts.grow(1);
    memset(none, 0, sizeof *none);
    none->flags = INST_DEAD;
}

void ir_destroy(IrModule* m) {
    if (!m)
        return;
    release_module_pools(m);
    free(m);
}

u64 ir_release_pools(IrModule* m) {
    // The module must be ir_reset before reuse (the next translation always does); destroying or
    // releasing again after this is safe and returns 0.
    return release_module_pools(m);
}

void ir_set_fast_math(IrModule* m, bool fast) {
    m->fast_math = fast;
}

void ir_set_single_wave_group(IrModule* m, bool single) {
    m->single_wave_group = single;
}

void ir_set_full_wave_votes(IrModule* m, bool full) {
    m->full_wave_votes = full;
}

void ir_set_wave_lanes(IrModule* m, u32 lanes) {
    m->lanes = lanes;
}

const char* ir_error(const IrModule* m) {
    return m->error[0] ? m->error : nullptr;
}

// --- blocks -----------------------------------------------------------------------------------------------

IrBlock ir_block(IrModule* m) {
    IrBlock id = m->blocks.count;
    Block* b = m->blocks.grow(1);
    if (id >= m->blocks_initialized) {
        memset(b, 0, sizeof *b);
        m->blocks_initialized = id + 1;
    } else {
        // Reuse the slot's lists from an earlier program.
        b->phis.clear();
        b->body.clear();
    }
    b->pred_head = 0;
    b->pred_tail = 0;
    b->pred_count = 0;
    b->preds = 0;
    b->incomplete = 0;
    b->epoch = 0;
    b->sealed = false;
    b->terminated = false;
    b->removed = false;
    return id;
}

void ir_set_block(IrModule* m, IrBlock b) {
    if (b >= m->blocks.count) {
        set_error(m, "set_block of unknown block %u", b);
        return;
    }
    m->current = b;
}

IrBlock ir_current_block(const IrModule* m) {
    return m->current;
}

static void add_edge(IrModule* m, IrBlock from, IrBlock to) {
    if (to >= m->blocks.count) {
        set_error(m, "branch to unknown block %u", to);
        return;
    }
    if (to == 0) {
        // LLVM requires an entry block without predecessors; a front end whose first console block is a
        // loop header starts with an extra block that branches to it.
        set_error(m, "edge block%u -> block0: the entry block cannot have predecessors", from);
        return;
    }
    Block& b = m->blocks[to];
    if (b.sealed) {
        set_error(m, "edge block%u -> block%u into a sealed block", from, to);
        return;
    }
    u32 link = m->pred_links.count;
    PredLink* l = m->pred_links.grow(1);
    l->pred = from;
    l->next = 0;
    if (b.pred_tail)
        m->pred_links[b.pred_tail - 1].next = link + 1;
    else
        b.pred_head = link + 1;
    b.pred_tail = link + 1;
    b.pred_count++;
}

// --- instructions
// -------------------------------------------------------------------------------------------

// One multiply per word and a final mix: called for every instruction built and numbered.
static u32 inst_hash(const IrModule* m, const Inst& in, const u32* args, NumberKind kind) {
    const u64 k = 0x9E3779B97F4A7C15ull;
    u64 h = ((u64)in.opcode | (u64)in.type << 8 | (u64)in.sub << 16 | (u64)in.overload << 24 |
             (u64)in.aux << 32) *
            k;
    for (u32 i = 0; i < in.arg_count; i++)
        h = (h ^ args[i]) * k;
    if (kind == NUMBER_MEMORY || kind == NUMBER_WAVE)
        h = (h ^ ((u64)in.epoch << 32)) * k;
    // Per block while building; ir_optimize compares pure values across dominating blocks.
    if (!m->numbering_scoped || kind == NUMBER_PHI)
        h = (h ^ ((u64)in.block << 32 | 1)) * k;
    return (u32)mix64(h);
}

static u32 inst_hash(const IrModule* m, u32 index) {
    const Inst& in = m->insts[index];
    return inst_hash(m, in, m->operands.data + in.args, number_kind(in));
}

static bool inst_same_content(const IrModule* m, const Inst& a, const Inst& b, const u32* args) {
    if (a.opcode != b.opcode || a.type != b.type || a.sub != b.sub || a.overload != b.overload ||
        a.aux != b.aux || a.arg_count != b.arg_count)
        return false;
    if (a.arg_count && memcmp(m->operands.data + a.args, args, a.arg_count * sizeof(u32)))
        return false;
    NumberKind kind = number_kind(a);
    if ((kind == NUMBER_MEMORY || kind == NUMBER_WAVE) && a.epoch != b.epoch)
        return false;
    if ((!m->numbering_scoped || kind == NUMBER_PHI) && a.block != b.block)
        return false;
    return true;
}

// Starts an instruction in the pools; the caller places it in a block.
static u32 append_inst(IrModule* m, Inst& in, const IrVal* args) {
    u32 index = m->insts.count;
    in.args = m->operands.count;
    m->insts.push(in);
    if (in.arg_count)
        memcpy(m->operands.grow(in.arg_count), args, in.arg_count * sizeof(IrVal));
    return index;
}

static u32 new_inst(IrModule* m, IrOpcode op, IrType type, u8 sub, u32 aux, const IrVal* args, u32 count) {
    Inst in = {.opcode = op, .type = type, .sub = sub, .block = m->current, .aux = aux, .arg_count = count};
    return append_inst(m, in, args);
}

static IrVal place_inst(IrModule* m, u32 index) {
    Inst& in = m->insts[index];
    if (in.type != IR_VOID)
        in.value = new_value(m, IR_VALUE_INST, in.type, 0, index);
    m->blocks[in.block].body.push(index);
    return in.value;
}

static bool can_emit(IrModule* m) {
    if (m->current == IR_NO_BLOCK || m->current >= m->blocks.count) {
        set_error(m, "instruction without a current block");
        return false;
    }
    if (m->blocks[m->current].terminated) {
        set_error(m, "instruction after the terminator of block%u", m->current);
        return false;
    }
    return true;
}

// Places a new instruction unless an equal one exists in the block (then its value is returned). `flags`:
// INST_INVARIANT or 0.
static IrVal emit_numbered(IrModule* m, IrOpcode op, IrType type, u8 sub, u32 aux, IrType overload,
                           const IrVal* args, u32 count, u8 flags = 0, bool lookup_only = false) {
    if (!can_emit(m))
        return type == IR_VOID ? IR_NONE : ir_undef(m, type);
    // Probe with the caller's operands; equal values and lookup-only misses don't need pool space.
    Inst in = {.opcode = op, .type = type, .sub = sub, .overload = overload, .flags = flags,
               .block = m->current, .aux = aux, .arg_count = count};
    Block& b = m->blocks[m->current];
    NumberKind kind = number_kind(in);
    if (kind == NUMBER_NEVER || kind == NUMBER_WAVE) {
        if (has_side_effects(in))
            b.epoch = ++m->epoch;
        return place_inst(m, append_inst(m, in, args));
    }
    in.epoch = b.epoch;
    u32 h = inst_hash(m, in, args, kind);
    if (m->numbered.used) {
        u32 mask = m->numbered.slots.count - 1;
        for (u32 i = h & mask;; i = (i + 1) & mask) {
            u32 other = m->numbered.slots.data[i];
            if (!other)
                break;
            const Inst& o = m->insts.data[other];
            if (!(o.flags & INST_DEAD) && inst_same_content(m, o, in, args))
                return o.value;
        }
    }
    if (lookup_only)
        return IR_NONE;
    u32 index = append_inst(m, in, args);
    IrVal v = place_inst(m, index);
    table_reserve(m, m->numbered, inst_hash);
    table_insert_raw(m->numbered, h, index);
    return v;
}

// --- folding
// ------------------------------------------------------------------------------------------------
//
// The simplify_* functions return an existing or constant value equal to the operation, or IR_NONE. With
// `create` they may also build simpler instructions (only while building: ir_optimize cannot insert).

static IrVal build_binop(IrModule* m, IrBinOp op, IrVal a, IrVal b);
static IrVal build_icmp(IrModule* m, IrPred pred, IrVal a, IrVal b);
static IrVal build_select(IrModule* m, IrVal c, IrVal t, IrVal f);
static IrVal build_cast(IrModule* m, IrCastOp op, IrType to, IrVal v);

static bool fold_int_binop(IrBinOp op, IrType t, u64 a, u64 b, u64* out) {
    u32 n = type_bits(t);
    u64 mask = type_mask(t);
    s64 sa = sign_extend(a, t), sb = sign_extend(b, t);
    s64 smin = n >= 64 ? (s64)(1ull << 63) : -(s64)(1ull << (n - 1));
    switch (op) {
    case IR_ADD:
        *out = a + b;
        break;
    case IR_SUB:
        *out = a - b;
        break;
    case IR_MUL:
        *out = a * b;
        break;
    case IR_UDIV:
        if (!b)
            return false; // undefined: leave it to the program
        *out = a / b;
        break;
    case IR_UREM:
        if (!b)
            return false;
        *out = a % b;
        break;
    case IR_SDIV:
        if (!b || (sa == smin && sb == -1))
            return false;
        *out = (u64)(sa / sb);
        break;
    case IR_SREM:
        if (!b || (sa == smin && sb == -1))
            return false;
        *out = (u64)(sa % sb);
        break;
    case IR_SHL:
        if (b >= n)
            return false; // poison in LLVM; the front end masks amounts
        *out = a << b;
        break;
    case IR_LSHR:
        if (b >= n)
            return false;
        *out = a >> b;
        break;
    case IR_ASHR:
        if (b >= n)
            return false;
        *out = (u64)(sa >> b);
        break;
    case IR_AND:
        *out = a & b;
        break;
    case IR_OR:
        *out = a | b;
        break;
    case IR_XOR:
        *out = a ^ b;
        break;
    default:
        return false;
    }
    *out &= mask;
    return true;
}

static bool fold_float_binop(IrBinOp op, IrType t, u64 a, u64 b, u64* out) {
    if (t == IR_F32) {
        f32 x, y, r;
        u32 xa = (u32)a, xb = (u32)b, xr;
        memcpy(&x, &xa, 4);
        memcpy(&y, &xb, 4);
        switch (op) {
        case IR_FADD:
            r = x + y;
            break;
        case IR_FSUB:
            r = x - y;
            break;
        case IR_FMUL:
            r = x * y;
            break;
        case IR_FDIV:
            r = x / y;
            break;
        case IR_FREM:
            r = fmodf(x, y);
            break;
        default:
            return false;
        }
        memcpy(&xr, &r, 4);
        *out = xr;
        return true;
    }
    if (t == IR_F64) {
        f64 x, y, r;
        memcpy(&x, &a, 8);
        memcpy(&y, &b, 8);
        switch (op) {
        case IR_FADD:
            r = x + y;
            break;
        case IR_FSUB:
            r = x - y;
            break;
        case IR_FMUL:
            r = x * y;
            break;
        case IR_FDIV:
            r = x / y;
            break;
        case IR_FREM:
            r = fmod(x, y);
            break;
        default:
            return false;
        }
        memcpy(out, &r, 8);
        return true;
    }
    return false; // half arithmetic: the host has none, keep the instruction
}

static bool eval_icmp(IrPred pred, IrType t, u64 a, u64 b) {
    s64 sa = sign_extend(a, t), sb = sign_extend(b, t);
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
        return sa > sb;
    case IR_ICMP_SGE:
        return sa >= sb;
    case IR_ICMP_SLT:
        return sa < sb;
    case IR_ICMP_SLE:
        return sa <= sb;
    default:
        return false;
    }
}

static bool float_value(IrType t, u64 bits, f64* out) {
    if (t == IR_F32) {
        u32 b = (u32)bits;
        f32 f;
        memcpy(&f, &b, 4);
        *out = f;
        return true;
    }
    if (t == IR_F64) {
        memcpy(out, &bits, 8);
        return true;
    }
    return false;
}

static bool eval_fcmp(IrPred pred, f64 x, f64 y) {
    bool unordered = isnan(x) || isnan(y);
    bool eq = !unordered && x == y, lt = !unordered && x < y, gt = !unordered && x > y;
    switch (pred) {
    case IR_FCMP_FALSE:
        return false;
    case IR_FCMP_OEQ:
        return eq;
    case IR_FCMP_OGT:
        return gt;
    case IR_FCMP_OGE:
        return gt || eq;
    case IR_FCMP_OLT:
        return lt;
    case IR_FCMP_OLE:
        return lt || eq;
    case IR_FCMP_ONE:
        return lt || gt;
    case IR_FCMP_ORD:
        return !unordered;
    case IR_FCMP_UNO:
        return unordered;
    case IR_FCMP_UEQ:
        return unordered || eq;
    case IR_FCMP_UGT:
        return unordered || gt;
    case IR_FCMP_UGE:
        return unordered || gt || eq;
    case IR_FCMP_ULT:
        return unordered || lt;
    case IR_FCMP_ULE:
        return unordered || lt || eq;
    case IR_FCMP_UNE:
        return unordered || lt || gt;
    case IR_FCMP_TRUE:
        return true;
    default:
        return false;
    }
}

static IrPred swap_pred(IrPred p) {
    switch (p) {
    case IR_ICMP_UGT:
        return IR_ICMP_ULT;
    case IR_ICMP_UGE:
        return IR_ICMP_ULE;
    case IR_ICMP_ULT:
        return IR_ICMP_UGT;
    case IR_ICMP_ULE:
        return IR_ICMP_UGE;
    case IR_ICMP_SGT:
        return IR_ICMP_SLT;
    case IR_ICMP_SGE:
        return IR_ICMP_SLE;
    case IR_ICMP_SLT:
        return IR_ICMP_SGT;
    case IR_ICMP_SLE:
        return IR_ICMP_SGE;
    case IR_FCMP_OGT:
        return IR_FCMP_OLT;
    case IR_FCMP_OGE:
        return IR_FCMP_OLE;
    case IR_FCMP_OLT:
        return IR_FCMP_OGT;
    case IR_FCMP_OLE:
        return IR_FCMP_OGE;
    case IR_FCMP_UGT:
        return IR_FCMP_ULT;
    case IR_FCMP_UGE:
        return IR_FCMP_ULE;
    case IR_FCMP_ULT:
        return IR_FCMP_UGT;
    case IR_FCMP_ULE:
        return IR_FCMP_UGE;
    default:
        return p; // symmetric
    }
}

static IrPred inverse_pred(IrPred p) {
    if (p <= IR_FCMP_TRUE)
        return (IrPred)(p ^ 15); // LLVM's encoding: the inverse flips every condition bit
    switch (p) {
    case IR_ICMP_EQ:
        return IR_ICMP_NE;
    case IR_ICMP_NE:
        return IR_ICMP_EQ;
    case IR_ICMP_UGT:
        return IR_ICMP_ULE;
    case IR_ICMP_UGE:
        return IR_ICMP_ULT;
    case IR_ICMP_ULT:
        return IR_ICMP_UGE;
    case IR_ICMP_ULE:
        return IR_ICMP_UGT;
    case IR_ICMP_SGT:
        return IR_ICMP_SLE;
    case IR_ICMP_SGE:
        return IR_ICMP_SLT;
    case IR_ICMP_SLT:
        return IR_ICMP_SGE;
    case IR_ICMP_SLE:
        return IR_ICMP_SGT;
    default:
        return p;
    }
}

// `v` is xor c, true: returns c.
static IrVal negated_operand(const IrModule* m, IrVal v) {
    const Inst* in = def_of(m, v);
    if (in && in->opcode == IR_OP_BINOP && in->sub == IR_XOR && in->type == IR_I1) {
        IrVal b = m->operands.data[in->args + 1];
        if (is_const(m, b) && const_bits(m, b) == 1)
            return m->operands.data[in->args];
    }
    return IR_NONE;
}

// The negation of an i1 value: a constant, an existing operand, an inverted compare or xor c, true.
static IrVal make_not(IrModule* m, IrVal c, bool create) {
    if (is_const(m, c))
        return ir_const_bool(m, !const_bits(m, c));
    IrVal inner = negated_operand(m, c);
    if (inner)
        return inner;
    if (!create)
        return IR_NONE;
    const Inst* in = def_of(m, c);
    if (in && (in->opcode == IR_OP_ICMP || in->opcode == IR_OP_FCMP)) {
        IrVal a = m->operands.data[in->args], b = m->operands.data[in->args + 1];
        IrPred p = inverse_pred((IrPred)in->sub);
        return in->opcode == IR_OP_ICMP ? build_icmp(m, p, a, b) : ir_fcmp(m, p, a, b);
    }
    return build_binop(m, IR_XOR, c, ir_const_bool(m, true));
}

// `v` is select c, K1, K2 with constant arms, or zext/sext of the i1 c (arms 1 or -1, and 0).
static bool constant_arms(const IrModule* m, IrVal v, IrVal* c, u64* k1, u64* k2) {
    const Inst* in = def_of(m, v);
    if (!in)
        return false;
    const u32* args = m->operands.data + in->args;
    if (in->opcode == IR_OP_SELECT && is_const(m, args[1]) && is_const(m, args[2])) {
        *c = args[0];
        *k1 = const_bits(m, args[1]);
        *k2 = const_bits(m, args[2]);
        return true;
    }
    if (in->opcode == IR_OP_CAST && (in->sub == IR_ZEXT || in->sub == IR_SEXT) &&
        ir_type(m, args[0]) == IR_I1) {
        *c = args[0];
        *k1 = in->sub == IR_ZEXT ? 1 : type_mask(in->type);
        *k2 = 0;
        return true;
    }
    return false;
}

// `v` is a broadcast mask: a select of all ones and zero on an i1 condition (either way round).
static bool is_mask(const IrModule* m, IrVal v) {
    IrVal c;
    u64 k1, k2;
    if (!constant_arms(m, v, &c, &k1, &k2))
        return false;
    u64 ones = type_mask(ir_type(m, v));
    return (k1 == ones && k2 == 0) || (k1 == 0 && k2 == ones);
}

// The condition under which the broadcast mask `v` is all ones.
static IrVal mask_condition(IrModule* m, IrVal v) {
    IrVal c;
    u64 k1, k2;
    constant_arms(m, v, &c, &k1, &k2);
    return k1 ? c : make_not(m, c, true);
}

static bool is_commutative(IrBinOp op) {
    return op == IR_ADD || op == IR_MUL || op == IR_AND || op == IR_OR || op == IR_XOR;
}

// An upper bound on the significant bits of integer `v`: every bit at or above it is zero. Packed 16-bit
// values live in 32-bit registers as or(lo, shl(hi, 16)); knowing that each half has no bits above 16
// lets a half taken back out of such a register be the half that was put in, without the round trip.
static u32 active_bits(const IrModule* m, IrVal v, u32 depth = 0) {
    IrType t = ir_type(m, v);
    u32 bits = type_bits(t);
    if (is_const(m, v)) {
        u64 c = const_bits(m, v) & type_mask(t);
        u32 n = 0;
        while (n < 64 && (c >> n))
            n++;
        return n;
    }
    const Inst* in = def_of(m, v);
    if (!in || depth >= 4)
        return bits;
    if (in->opcode == IR_OP_CAST && in->sub == IR_ZEXT)
        return active_bits(m, m->operands.data[in->args], depth + 1);
    if (in->opcode != IR_OP_BINOP)
        return bits;
    IrVal x = m->operands.data[in->args], y = m->operands.data[in->args + 1];
    switch ((IrBinOp)in->sub) {
    case IR_AND: {
        u32 a = active_bits(m, x, depth + 1), b = active_bits(m, y, depth + 1);
        return a < b ? a : b;
    }
    case IR_OR:
    case IR_XOR: {
        u32 a = active_bits(m, x, depth + 1), b = active_bits(m, y, depth + 1);
        return a > b ? a : b;
    }
    case IR_LSHR:
        if (is_const(m, y)) {
            u64 k = const_bits(m, y);
            u32 a = active_bits(m, x, depth + 1);
            return k >= a ? 0 : a - (u32)k;
        }
        return bits;
    case IR_SHL:
        if (is_const(m, y)) {
            u64 k = const_bits(m, y);
            u32 a = active_bits(m, x, depth + 1);
            return k >= bits || a + k >= bits ? bits : a + (u32)k;
        }
        return bits;
    default:
        return bits;
    }
}

static bool value_range(const IrModule* m, IrVal v, u64* lo, u64* hi, u32 depth);

// Unlike an interval, a pair of masks retains holes in packed fields. Bound the walk: this is
// queried while building addresses and before value numbering, when definitions can still change.
struct KnownBits {
    u32 zero, one;
};

static KnownBits known_bits(const IrModule* m, IrVal v, u32 depth);

// True if `(v & mask) == WaveGetLaneIndex()` for every lane.
static bool is_lane_mod(const IrModule* m, IrVal v, u32 mask, u32 depth) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_I32 || !depth)
        return false;
    const Inst* in = def_of(m, v);
    if (!in)
        return false;
    if (in->opcode == IR_OP_DXOP && in->aux == DXOP_WaveGetLaneIndex)
        return true;
    if (in->opcode == IR_OP_BINOP) {
        IrVal a0 = resolve(m, m->operands[in->args]);
        IrVal a1 = resolve(m, m->operands[in->args + 1]);
        if (in->sub == IR_ADD || in->sub == IR_OR || in->sub == IR_XOR) {
            if (is_lane_mod(m, a0, mask, depth - 1) && (known_bits(m, a1, 3).zero & mask) == mask)
                return true;
            if (is_lane_mod(m, a1, mask, depth - 1) && (known_bits(m, a0, 3).zero & mask) == mask)
                return true;
        } else if (in->sub == IR_AND) {
            if (is_lane_mod(m, a0, mask, depth - 1) && (known_bits(m, a1, 3).one & mask) == mask)
                return true;
            if (is_lane_mod(m, a1, mask, depth - 1) && (known_bits(m, a0, 3).one & mask) == mask)
                return true;
        }
    }
    return false;
}

// True if `pred` can only evaluate to `true` on at most one lane `*lane_out` in [0, m->lanes).
static bool single_lane_pred(const IrModule* m, IrVal pred, u32* lane_out, u32 depth) {
    if (!m->lanes || (m->lanes & (m->lanes - 1u)) != 0 || !depth)
        return false;
    pred = resolve(m, pred);
    const Inst* in = def_of(m, pred);
    if (!in)
        return false;
    const IrVal* args = m->operands.data + in->args;
    u32 mask = m->lanes - 1u;
    if (in->opcode == IR_OP_BINOP && in->sub == IR_AND && in->type == IR_I1)
        return single_lane_pred(m, args[0], lane_out, depth - 1) ||
               single_lane_pred(m, args[1], lane_out, depth - 1);
    if (in->opcode == IR_OP_ICMP && in->sub == IR_ICMP_EQ && ir_type(m, args[0]) == IR_I32) {
        IrVal a0 = resolve(m, args[0]), a1 = resolve(m, args[1]);
        if (is_const(m, a1) && is_lane_mod(m, a0, mask, 4)) {
            *lane_out = (u32)const_bits(m, a1) & mask;
            return true;
        }
        if (is_const(m, a0) && is_lane_mod(m, a1, mask, 4)) {
            *lane_out = (u32)const_bits(m, a0) & mask;
            return true;
        }
    }
    if (in->opcode == IR_OP_ICMP && in->sub == IR_ICMP_NE && ir_type(m, args[0]) == IR_I32) {
        IrVal a0 = resolve(m, args[0]), a1 = resolve(m, args[1]);
        IrVal var = IR_NONE;
        if (is_const(m, a1) && const_bits(m, a1) == 0)
            var = a0;
        else if (is_const(m, a0) && const_bits(m, a0) == 0)
            var = a1;
        const Inst* vd = var ? def_of(m, var) : nullptr;
        auto select_zero_false_cond = [&](IrVal s) -> IrVal {
            const Inst* sd = def_of(m, resolve(m, s));
            if (sd && sd->opcode == IR_OP_SELECT && is_const(m, m->operands[sd->args + 2]) &&
                const_bits(m, m->operands[sd->args + 2]) == 0)
                return resolve(m, m->operands[sd->args]);
            return IR_NONE;
        };
        if (vd) {
            if (IrVal c = select_zero_false_cond(var))
                return single_lane_pred(m, c, lane_out, depth - 1);
            if (vd->opcode == IR_OP_BINOP && vd->sub == IR_AND) {
                for (u32 s = 0; s < 2; s++)
                    if (IrVal c = select_zero_false_cond(m->operands[vd->args + s]))
                        if (single_lane_pred(m, c, lane_out, depth - 1))
                            return true;
            }
        }
    }
    return false;
}

static KnownBits known_bits(const IrModule* m, IrVal v, u32 depth) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_I32)
        return {};
    if (is_const(m, v)) {
        u32 k = (u32)const_bits(m, v);
        return {~k, k};
    }
    const Inst* in = def_of(m, v);
    if (!in || !depth)
        return {};
    const IrVal* args = m->operands.data + in->args;
    if (in->opcode == IR_OP_DXOP && in->aux == DXOP_WaveGetLaneIndex && m->lanes &&
        (m->lanes & (m->lanes - 1)) == 0)
        return {~(m->lanes - 1u), 0};
    if (in->opcode == IR_OP_EXTRACT) {
        const Inst* agg = def_of(m, resolve(m, args[0]));
        if (agg && agg->opcode == IR_OP_DXOP && agg->aux == DXOP_WaveActiveBallot) {
            u32 idx = in->aux;
            if (m->lanes && idx * 32u >= m->lanes)
                return {0xFFFFFFFFu, 0};
            IrVal pred = resolve(m, m->operands[agg->args + 1]);
            if (is_const(m, pred) && const_bits(m, pred) == 0)
                return {0xFFFFFFFFu, 0};
            u32 lane_k = 0;
            if (single_lane_pred(m, pred, &lane_k, 6)) {
                if (lane_k / 32u != idx)
                    return {0xFFFFFFFFu, 0};
                return {~(1u << (lane_k & 31u)), 0};
            }
        }
        return {};
    }
    if (in->opcode == IR_OP_CAST && in->sub == IR_ZEXT)
        return {~(u32)type_mask(ir_type(m, args[0])), 0};
    if (in->opcode == IR_OP_SELECT) {
        KnownBits a = known_bits(m, args[1], depth - 1), b = known_bits(m, args[2], depth - 1);
        // select(x != 0, FirstbitLo/Hi(x), B): when x != 0, bit position is in [0, bitwidth(x) - 1].
        const Inst* cond = def_of(m, resolve(m, args[0]));
        if (cond && cond->opcode == IR_OP_ICMP && (cond->sub == IR_ICMP_NE || cond->sub == IR_ICMP_EQ) &&
            is_const(m, m->operands[cond->args + 1]) && const_bits(m, m->operands[cond->args + 1]) == 0) {
            IrVal x = resolve(m, m->operands[cond->args]);
            IrType xt = ir_type(m, x);
            const Inst* arm = def_of(m, resolve(m, args[cond->sub == IR_ICMP_NE ? 1 : 2]));
            if (arm && arm->opcode == IR_OP_DXOP &&
                (arm->aux == DXOP_FirstbitLo || arm->aux == DXOP_FirstbitHi) &&
                resolve(m, m->operands[arm->args + 1]) == x) {
                u32 hi_zero = xt == IR_I64 ? 0xFFFFFFC0u : xt == IR_I16 ? 0xFFFFFFF0u : 0xFFFFFFE0u;
                if (cond->sub == IR_ICMP_NE)
                    a.zero |= hi_zero;
                else
                    b.zero |= hi_zero;
            }
        }
        return {a.zero & b.zero, a.one & b.one};
    }
    if (in->opcode != IR_OP_BINOP)
        return {};
    if (in->sub == IR_AND || in->sub == IR_OR || in->sub == IR_XOR) {
        KnownBits a = known_bits(m, args[0], depth - 1), b = known_bits(m, args[1], depth - 1);
        if (in->sub == IR_AND)
            return {a.zero | b.zero, a.one & b.one};
        if (in->sub == IR_OR)
            return {a.zero & b.zero, a.one | b.one};
        return {(a.zero & b.zero) | (a.one & b.one), (a.zero & b.one) | (a.one & b.zero)};
    }
    if (in->sub == IR_ADD || in->sub == IR_SUB) {
        KnownBits a = known_bits(m, args[0], depth - 1), b = known_bits(m, args[1], depth - 1);
        if (in->sub == IR_ADD) {
            u32 min_a = a.one, max_a = ~a.zero;
            u32 min_b = b.one, max_b = ~b.zero;
            u32 min_sum = min_a + min_b;
            u32 max_sum = max_a + max_b;
            u32 min_carry = min_sum ^ min_a ^ min_b;
            u32 max_carry = max_sum ^ max_a ^ max_b;
            u32 known = (a.zero | a.one) & (b.zero | b.one) & ~(min_carry ^ max_carry);
            return {known & ~min_sum, known & min_sum};
        }
        // a - b = a + (~b) + 1
        u32 min_a = a.one, max_a = ~a.zero;
        u32 min_nb = b.zero, max_nb = ~b.one;
        u32 min_diff = min_a + min_nb + 1u;
        u32 max_diff = max_a + max_nb + 1u;
        u32 min_carry = min_diff ^ min_a ^ min_nb;
        u32 max_carry = max_diff ^ max_a ^ max_nb;
        u32 known = (a.zero | a.one) & (b.zero | b.one) & ~(min_carry ^ max_carry);
        return {known & ~min_diff, known & min_diff};
    }
    if (in->sub == IR_MUL) {
        IrVal a0 = resolve(m, args[0]), a1 = resolve(m, args[1]);
        if (is_const(m, a1)) {
            u32 k = (u32)const_bits(m, a1);
            if (k && (k & (k - 1u)) == 0) {
                u32 shift = 0;
                while (((k >> shift) & 1u) == 0)
                    shift++;
                KnownBits a = known_bits(m, a0, depth - 1);
                return {~(~a.zero << shift), a.one << shift};
            }
        }
        KnownBits a = known_bits(m, a0, depth - 1), b = known_bits(m, a1, depth - 1);
        auto trail_zeros = [](u32 z) {
            u32 n = 0;
            while (n < 32 && ((z >> n) & 1u))
                n++;
            return n;
        };
        u32 tz = trail_zeros(a.zero) + trail_zeros(b.zero);
        if (tz >= 32)
            return {0xFFFFFFFFu, 0};
        return {tz ? ((1u << tz) - 1u) : 0u, (a.one & b.one & 1u)};
    }
    if ((in->sub == IR_SHL || in->sub == IR_LSHR) && is_const(m, args[1])) {
        u32 shift = (u32)const_bits(m, args[1]);
        if (shift < 32) {
            KnownBits a = known_bits(m, args[0], depth - 1);
            if (in->sub == IR_SHL)
                return {~(~a.zero << shift), a.one << shift};
            return {~(~a.zero >> shift), a.one >> shift};
        }
    }
    return {};
}

static bool predicate_fact(const IrModule* m, IrVal known, bool value, IrVal query, bool* result, u32 depth);
static bool fold_cast(IrCastOp op, IrType from, IrType to, u64 x, u64* out);

// Evaluates pure integer/boolean expression `v` to a constant assuming `cond == val`, collapsing any
// `select(cond, A, B)` to its active arm. Never touches memory, wave/quad ops, or loop PHIs.
struct EvalCondMemo {
    IrVal v;
    u8 depth;
    u8 ok;
    u64 val;
};

static bool eval_under_cond_memo(const IrModule* m, IrVal v, IrVal cond, bool val, u32 depth, u64* out,
                                 EvalCondMemo* memo, u32* valid_mask) {
    v = resolve(m, v);
    if (v == cond) {
        *out = val ? 1u : 0u;
        return true;
    }
    if (is_const(m, v)) {
        if (!is_int(ir_type(m, v)))
            return false;
        *out = const_bits(m, v);
        return true;
    }
    const Inst* in = def_of(m, v);
    if (!in || !depth || !is_int(in->type))
        return false;
    u32 idx = 0;
    EvalCondMemo* slot = nullptr;
    if (memo) {
        idx = (v * 2654435761u) >> 27;
        u32 bit = 1u << idx;
        if ((*valid_mask & bit) && memo[idx].v == v && memo[idx].depth >= depth) {
            if (memo[idx].ok) {
                *out = memo[idx].val;
                return true;
            }
            return false;
        }
        slot = &memo[idx];
    }
    const IrVal* args = m->operands.data + in->args;
    bool ok = false;
    u64 res = 0;
    if (in->opcode == IR_OP_SELECT) {
        IrVal sc = resolve(m, args[0]);
        bool sv = false;
        u64 sc_val = 0;
        if (predicate_fact(m, cond, val, sc, &sv, 3))
            ok = eval_under_cond_memo(m, args[sv ? 1 : 2], cond, val, depth - 1, &res, memo, valid_mask);
        else if (eval_under_cond_memo(m, sc, cond, val, depth - 1, &sc_val, memo, valid_mask))
            ok = eval_under_cond_memo(m, args[sc_val ? 1 : 2], cond, val, depth - 1, &res, memo, valid_mask);
    } else if (in->opcode == IR_OP_BINOP) {
        u64 a = 0, b = 0;
        bool ha = eval_under_cond_memo(m, args[0], cond, val, depth - 1, &a, memo, valid_mask);
        if (in->type == IR_I1 && ha) {
            if (in->sub == IR_AND && !a) {
                res = 0;
                ok = true;
            } else if (in->sub == IR_OR && a) {
                res = 1;
                ok = true;
            }
        }
        if (!ok && (ha || in->type == IR_I1)) {
            bool hb = eval_under_cond_memo(m, args[1], cond, val, depth - 1, &b, memo, valid_mask);
            if (in->type == IR_I1 && hb) {
                if (in->sub == IR_AND && !b) {
                    res = 0;
                    ok = true;
                } else if (in->sub == IR_OR && b) {
                    res = 1;
                    ok = true;
                }
            }
            if (!ok && ha && hb)
                ok = fold_int_binop((IrBinOp)in->sub, in->type, a, b, &res);
        }
    } else if (in->opcode == IR_OP_ICMP) {
        u64 a = 0, b = 0;
        if (eval_under_cond_memo(m, args[0], cond, val, depth - 1, &a, memo, valid_mask) &&
            eval_under_cond_memo(m, args[1], cond, val, depth - 1, &b, memo, valid_mask)) {
            res = eval_icmp((IrPred)in->sub, ir_type(m, args[0]), a, b) ? 1u : 0u;
            ok = true;
        }
    } else if (in->opcode == IR_OP_CAST && is_int(ir_type(m, args[0]))) {
        u64 a = 0;
        if (eval_under_cond_memo(m, args[0], cond, val, depth - 1, &a, memo, valid_mask))
            ok = fold_cast((IrCastOp)in->sub, ir_type(m, args[0]), in->type, a, &res);
    }
    if (slot) {
        slot->v = v;
        slot->depth = (u8)depth;
        slot->ok = ok ? 1 : 0;
        slot->val = res;
        *valid_mask |= (1u << idx);
    }
    if (ok)
        *out = res;
    return ok;
}

static bool eval_under_cond(const IrModule* m, IrVal v, IrVal cond, bool val, u32 depth, u64* out) {
    v = resolve(m, v);
    if (v == cond) {
        *out = val ? 1u : 0u;
        return true;
    }
    if (is_const(m, v)) {
        if (!is_int(ir_type(m, v)))
            return false;
        *out = const_bits(m, v);
        return true;
    }
    const Inst* in = def_of(m, v);
    if (!in || !depth || !is_int(in->type))
        return false;
    if (depth >= 4) {
        EvalCondMemo memo[32];
        u32 valid_mask = 0;
        return eval_under_cond_memo(m, v, cond, val, depth, out, memo, &valid_mask);
    }
    return eval_under_cond_memo(m, v, cond, val, depth, out, nullptr, nullptr);
}

// Prove address alignment without trusting loop PHIs or unknown producer masks.
static bool known_aligned(const IrModule* m, IrVal v, u32 bits, u32 budget) {
    v = resolve(m, v);
    if (!bits)
        return true;
    if (bits >= 32 || ir_type(m, v) != IR_I32)
        return false;
    u32 mask = (1u << bits) - 1;
    if (is_const(m, v))
        return (const_bits(m, v) & mask) == 0;
    if (!budget)
        return false;
    const Inst* in = def_of(m, v);
    if (!in)
        return false;
    const IrVal* args = m->operands.data + in->args;
    if (in->opcode == IR_OP_SELECT)
        return known_aligned(m, args[1], bits, budget - 1) && known_aligned(m, args[2], bits, budget - 1);
    if (in->opcode != IR_OP_BINOP)
        return false;
    switch (in->sub) {
    case IR_SHL:
        if (is_const(m, args[1])) {
            u32 shift = (u32)const_bits(m, args[1]);
            return shift < 32 && (shift >= bits || known_aligned(m, args[0], bits - shift, budget - 1));
        }
        return false;
    case IR_AND:
    case IR_MUL:
        return known_aligned(m, args[0], bits, budget - 1) || known_aligned(m, args[1], bits, budget - 1);
    case IR_ADD:
    case IR_SUB:
    case IR_OR:
    case IR_XOR:
        return known_aligned(m, args[0], bits, budget - 1) && known_aligned(m, args[1], bits, budget - 1);
    default:
        return false;
    }
}

bool ir_known_aligned(const IrModule* m, IrVal v, u32 bits) {
    return known_aligned(m, v, bits, 4);
}

static bool f32_always_pos_sign(const IrModule* m, IrVal fv);
static IrVal simplify_binop(IrModule* m, IrBinOp op, IrVal a, IrVal b, bool create) {
    IrType t = ir_type(m, a);
    bool ca = is_const(m, a), cb = is_const(m, b);
    u64 r;
    if (ca && cb) {
        u64 x = const_bits(m, a), y = const_bits(m, b);
        if (is_int(t) ? fold_int_binop(op, t, x, y, &r) : fold_float_binop(op, t, x, y, &r))
            return get_const(m, t, r);
        return IR_NONE;
    }
    if (is_float(t)) {
        if (t == IR_F16)
            return IR_NONE;
        if (ca && (op == IR_FADD || op == IR_FMUL)) {
            IrVal tmp = a;
            a = b;
            b = tmp;
            ca = false;
            cb = true;
        }
        if (!cb)
            return IR_NONE;
        // Exact identities: x * 1 and x + -0 are x for every x (signaling NaNs aside, as in LLVM). Fast
        // math also takes x + 0 and x - -0 as x (no signed zeros) and x * 0 as 0 (no NaNs or infinities).
        u64 y = const_bits(m, b);
        u64 one = t == IR_F32 ? 0x3F800000ull : 0x3FF0000000000000ull;
        u64 sign = t == IR_F32 ? 0x80000000ull : 0x8000000000000000ull;
        bool zero = (y & ~sign) == 0;
        if ((op == IR_FMUL || op == IR_FDIV) && y == one)
            return a;
        if ((op == IR_FADD && y == sign) || (op == IR_FSUB && y == 0))
            return a;
        if (m->fast_math && zero && (op == IR_FADD || op == IR_FSUB))
            return a;
        if (m->fast_math && zero && op == IR_FMUL)
            return get_const(m, t, 0);
        return IR_NONE;
    }
    u64 ones = type_mask(t);
    if (is_commutative(op) && ca) {
        IrVal tmp = a;
        a = b;
        b = tmp;
        ca = false;
        cb = true;
    }
    if (cb) {
        u64 y = const_bits(m, b);
        switch (op) {
        case IR_ADD:
        case IR_SUB:
        case IR_OR:
        case IR_XOR:
        case IR_SHL:
        case IR_LSHR:
        case IR_ASHR:
            if (y == 0)
                return a;
            break;
        case IR_MUL:
            if (y == 0)
                return b;
            if (y == 1)
                return a;
            break;
        case IR_UDIV:
        case IR_SDIV:
            if (y == 1)
                return a;
            break;
        case IR_AND:
            if (y == 0)
                return b;
            if (y == ones)
                return a;
            break;
        default:
            break;
        }
        if (op == IR_OR && y == ones)
            return b;
        // An unsigned interval has a common prefix. Extracting only those prefix bits
        // is constant, even if the offset/lane itself is not.
        if (t == IR_I32 && ((op == IR_LSHR && y < 32) || op == IR_AND)) {
            u64 lo, hi;
            if (value_range(m, a, &lo, &hi, 0)) {
                if (op == IR_LSHR && (lo >> y) == (hi >> y))
                    return get_const(m, t, lo >> y);
                if (op == IR_AND) {
                    u64 vary = lo ^ hi;
                    vary |= vary >> 1;
                    vary |= vary >> 2;
                    vary |= vary >> 4;
                    vary |= vary >> 8;
                    vary |= vary >> 16;
                    if (!(y & vary))
                        return get_const(m, t, lo & y);
                    if (((lo | vary) & ~y) == 0)
                        return a; // The mask can only clear bits already known zero.
                }
            }
        }
        if (t == IR_I32 && (op == IR_AND || op == IR_OR)) {
            KnownBits bits = known_bits(m, a, 4);
            u32 mask = (u32)y;
            u32 kept = op == IR_AND ? mask : ~mask;
            if (!(kept & ~(bits.zero | bits.one)))
                return ir_const_i32(m, op == IR_AND ? bits.one & mask : bits.one | mask);
            if (!(~kept & ~(op == IR_AND ? bits.zero : bits.one)))
                return a;
        }
        // Sign bit extraction `(bitcast(f) >> 16) & 0x8000` is 0 when f is nonneg and provably not -0.0.
        if (t == IR_I32 && op == IR_AND && y == 0x8000u) {
            const Inst* shr = def_of(m, a);
            if (shr && shr->opcode == IR_OP_BINOP && shr->sub == IR_LSHR &&
                is_const(m, m->operands.data[shr->args + 1]) &&
                const_bits(m, m->operands.data[shr->args + 1]) == 16) {
                const Inst* bc = def_of(m, resolve(m, m->operands.data[shr->args]));
                if (bc && bc->opcode == IR_OP_CAST && bc->sub == IR_BITCAST) {
                    IrVal fv = resolve(m, m->operands.data[bc->args]);
                    if (ir_type(m, fv) == IR_F32 && f32_always_pos_sign(m, fv))
                        return ir_const_i32(m, 0);
                }
            }
        }
        // Unsigned division and remainder by a power of two are a shift and a mask.
        if ((op == IR_UDIV || op == IR_UREM) && y && !(y & (y - 1))) {
            if (op == IR_UREM && y == 1)
                return get_const(m, t, 0);
            if (!create)
                return IR_NONE;
            u32 shift = 0;
            while ((1ull << shift) != y)
                shift++;
            return op == IR_UDIV ? build_binop(m, IR_LSHR, a, get_const(m, t, shift))
                                 : build_binop(m, IR_AND, a, get_const(m, t, y - 1));
        }
        // (x op c1) op c2 -> x op (c1 op c2) for the associative ops: this also merges repeated
        // masks of shift amounts.
        const Inst* in = def_of(m, a);
        if (create && in && in->opcode == IR_OP_BINOP && in->sub == op && is_commutative(op)) {
            IrVal inner_b = m->operands.data[in->args + 1];
            if (is_const(m, inner_b) && fold_int_binop(op, t, const_bits(m, inner_b), y, &r))
                return build_binop(m, op, m->operands.data[in->args], get_const(m, t, r));
        }
        // The two halves of a wave often form tile coordinates from lane and
        // lane + 32. Adding a multiple of 2^k preserves the low k bits even
        // on wrap. No such guarantee for a mask spanning the carry.
        if (create && t == IR_I32 && op == IR_AND && in && in->opcode == IR_OP_BINOP && in->sub == IR_ADD) {
            IrVal off = m->operands[in->args + 1];
            if (is_const(m, off) && y < (const_bits(m, off) & -const_bits(m, off)))
                return build_binop(m, IR_AND, m->operands[in->args], b);
        }
        // Align the shared byte base once, not every dword access. An aligned
        // displacement cannot carry from the masked-off low bits, even on wrap.
        if (create && t == IR_I32 && op == IR_AND && (y | (y - 1)) == ones &&
            in && in->opcode == IR_OP_BINOP && in->sub == IR_ADD) {
            IrVal off = m->operands[in->args + 1], base = m->operands[in->args];
            if (is_const(m, off) && !(const_bits(m, off) & ~y))
                return build_binop(m, IR_ADD, build_binop(m, IR_AND, base, b), off);
        }
        if (op == IR_LSHR && in && in->opcode == IR_OP_BINOP && in->sub == IR_AND && y < type_bits(t)) {
            // lshr (and x, c), k where c keeps every bit the shift keeps: lshr x, k (aligned addresses
            // turned into indices).
            IrVal inner_b = m->operands.data[in->args + 1];
            if (is_const(m, inner_b) && (const_bits(m, inner_b) >> y) == (ones >> y)) {
                IrVal x = m->operands.data[in->args];
                return create ? build_binop(m, IR_LSHR, x, b) : IR_NONE;
            }
        }
        // A tiled byte address converted back to a dword index: ((i << s) + c) >> s.
        // Keep the original operation if 32-bit modular arithmetic could wrap.
        if (create && t == IR_I32 && op == IR_LSHR && y && y < 32 && in && in->opcode == IR_OP_BINOP) {
            IrVal base = a;
            u64 c = 0;
            if (in->sub == IR_ADD) {
                IrVal off = m->operands.data[in->args + 1];
                if (is_const(m, off)) {
                    base = m->operands.data[in->args];
                    c = const_bits(m, off);
                }
            }
            // Split waves use (lane + 32) >> s for the second tile row.
            // Reuse lane >> s only when the offset is a whole number of
            // rows and the lane addition cannot wrap.
            const Inst* sh = def_of(m, base);
            if (c && !(c & ((1ull << y) - 1)) && m->lanes && c + m->lanes <= (1ull << 32) &&
                sh && sh->opcode == IR_OP_DXOP && sh->aux == DXOP_WaveGetLaneIndex)
                return build_binop(m, IR_ADD, build_binop(m, IR_LSHR, base, b), get_const(m, t, c >> y));
            if (sh && sh->opcode == IR_OP_BINOP && sh->sub == IR_SHL) {
                IrVal i = m->operands.data[sh->args], shift = m->operands.data[sh->args + 1];
                u64 lo, hi;
                if (is_const(m, shift) && const_bits(m, shift) == y && value_range(m, i, &lo, &hi, 0) &&
                    hi <= ((0xffffffffull - c) >> y)) {
                    return (c >> y) == 0 ? i : build_binop(m, IR_ADD, i, get_const(m, t, c >> y));
                }
            }
        }
        // A half taken out of a packed register: lshr (or lo, hi), k where one side has no bits at or
        // above k is the other side shifted; lshr (shl z, k), k is z where z has no bits the shl drops.
        if (op == IR_LSHR && in && in->opcode == IR_OP_BINOP && y < type_bits(t)) {
            IrVal p = m->operands.data[in->args], q = m->operands.data[in->args + 1];
            if (in->sub == IR_OR && active_bits(m, p) <= y)
                return create ? build_binop(m, IR_LSHR, q, b) : IR_NONE;
            if (in->sub == IR_OR && active_bits(m, q) <= y)
                return create ? build_binop(m, IR_LSHR, p, b) : IR_NONE;
            if (in->sub == IR_SHL && is_const(m, q) && const_bits(m, q) == y && active_bits(m, p) + y <= type_bits(t))
                return p;
        }
        // and x, c where x has no bits outside c: x. and (or lo, shl(hi, k)), c where c keeps only bits
        // below k: and lo, c.
        if (op == IR_AND && y == (y | (y >> 1) | (y >> 2) | (y >> 4) | (y >> 8) | (y >> 16) | (y >> 32))) {
            u32 kept = 0;
            while (kept < 64 && (y >> kept))
                kept++;
            if (active_bits(m, a) <= kept)
                return a;
            if (create && in && in->opcode == IR_OP_BINOP && in->sub == IR_OR) {
                IrVal p = m->operands.data[in->args], q = m->operands.data[in->args + 1];
                const Inst* qi = def_of(m, q);
                if (qi && qi->opcode == IR_OP_BINOP && qi->sub == IR_SHL &&
                    is_const(m, m->operands.data[qi->args + 1]) &&
                    const_bits(m, m->operands.data[qi->args + 1]) >= kept)
                    return build_binop(m, IR_AND, p, b);
            }
        }
        if (op == IR_AND && in && in->opcode == IR_OP_BINOP && in->sub == IR_AND) {
            // and (and x, c1), c2 where c1 already clears what c2 clears: the inner and.
            IrVal inner_b = m->operands.data[in->args + 1];
            if (is_const(m, inner_b) && (const_bits(m, inner_b) & ~y) == 0)
                return a;
        }
    }
    // Zero shifted either way is zero (lane selects of all-zero patterns, for one).
    if (ca && const_bits(m, a) == 0 && (op == IR_SHL || op == IR_LSHR || op == IR_ASHR))
        return a;
    if (a == b) {
        if (op == IR_AND || op == IR_OR)
            return a;
        if (op == IR_SUB || op == IR_XOR)
            return get_const(m, t, 0);
    }
    // Nested EXEC masks: x & (x & y) and x & (x | y), and their duals.
    if (!ca && !cb && (op == IR_AND || op == IR_OR)) {
        for (u32 side = 0; side < 2; side++) {
            IrVal x = side ? a : b, y = side ? b : a;
            const Inst* inner = def_of(m, y);
            if (inner && inner->opcode == IR_OP_BINOP && (inner->sub == IR_AND || inner->sub == IR_OR) &&
                (m->operands[inner->args] == x || m->operands[inner->args + 1] == x))
                return inner->sub == op ? y : x;
        }
        // Boolean guard folding: `and(c, expr)` where `expr` evaluates to a constant under `c == true`
        // (e.g. an LDS bounds check whose address comes from `select(c, const_base, old)`), and
        // `and(a, !(x & y))` where `a` implies `x` (else-branch `s_andn2` of nested EXEC masks).
        if (t == IR_I1) {
            bool assume = op == IR_AND;
            for (u32 side = 0; side < 2; side++) {
                IrVal x = side ? b : a, y = side ? a : b;
                u64 res = 0;
                if (eval_under_cond(m, y, x, assume, 6, &res)) {
                    if (op == IR_AND)
                        return res ? x : ir_const_bool(m, false);
                    return res ? ir_const_bool(m, true) : x;
                }
                if (create) {
                    IrVal neg = negated_operand(m, y);
                    const Inst* inner = neg ? def_of(m, neg) : nullptr;
                    if (inner && inner->opcode == IR_OP_BINOP && inner->sub == op) {
                        IrVal u0 = resolve(m, m->operands[inner->args]);
                        IrVal u1 = resolve(m, m->operands[inner->args + 1]);
                        bool k = false;
                        if (predicate_fact(m, x, assume, u0, &k, 3) && k == assume)
                            return ir_binop(m, op, x, make_not(m, u1, true));
                        if (predicate_fact(m, x, assume, u1, &k, 3) && k == assume)
                            return ir_binop(m, op, x, make_not(m, u0, true));
                    }
                }
            }
        }
    }
    if (!ca && !cb && (op == IR_AND || op == IR_OR || op == IR_XOR)) {
        // EXEC reconvergence often joins two complementary masks. This identity holds for
        // arbitrary bit patterns, not only for one-bit booleans or all-ones lane masks.
        auto complements = [&](IrVal x, IrVal y) {
            const Inst* in = def_of(m, y);
            if (!in || in->opcode != IR_OP_BINOP || in->sub != IR_XOR)
                return false;
            IrVal k = m->operands.data[in->args + 1];
            return m->operands.data[in->args] == x && is_const(m, k) && const_bits(m, k) == ones;
        };
        if (complements(a, b) || complements(b, a))
            return get_const(m, t, op == IR_AND ? 0 : ones);
    }
    // Operations on selects with constant arms (broadcast masks, booleans widened by select) fold into
    // the arms: op (select c, K1, K2), K3 -> select c, K1 op K3, K2 op K3.
    IrVal c;
    u64 k1, k2;
    if (constant_arms(m, a, &c, &k1, &k2)) {
        u64 r1, r2;
        if (cb && fold_int_binop(op, t, k1, const_bits(m, b), &r1) &&
            fold_int_binop(op, t, k2, const_bits(m, b), &r2)) {
            if (r1 == r2)
                return get_const(m, t, r1);
            if (create)
                return build_select(m, c, get_const(m, t, r1), get_const(m, t, r2));
            return IR_NONE;
        }
        IrVal c2;
        u64 k3, k4;
        if (constant_arms(m, b, &c2, &k3, &k4)) {
            if (c2 == c && fold_int_binop(op, t, k1, k3, &r1) && fold_int_binop(op, t, k2, k4, &r2)) {
                if (r1 == r2)
                    return get_const(m, t, r1);
                if (create)
                    return build_select(m, c, get_const(m, t, r1), get_const(m, t, r2));
                return IR_NONE;
            }
            if ((op == IR_AND || op == IR_OR) && k1 == ones && k2 == 0 && k3 == ones && k4 == 0) {
                bool v = false;
                if (predicate_fact(m, c2, true, c, &v, 3) && v)
                    return op == IR_AND ? b : a;
                if (predicate_fact(m, c, true, c2, &v, 3) && v)
                    return op == IR_AND ? a : b;
            }
        }
    }
    if (create && t != IR_I1 && (op == IR_AND || op == IR_OR || op == IR_XOR)) {
        // Broadcast masks combine as their conditions do; a mask applied to a value is a select.
        bool ma = is_mask(m, a), mb = is_mask(m, b);
        if (!ma && mb && op != IR_XOR) {
            IrVal tmp = a;
            a = b;
            b = tmp;
            ma = true;
            mb = false;
        }
        if (ma) {
            IrVal ca = mask_condition(m, a);
            IrVal zero = get_const(m, t, 0), all = get_const(m, t, ones);
            if (mb)
                return build_select(m, build_binop(m, op, ca, mask_condition(m, b)), all, zero);
            if (op == IR_AND)
                return build_select(m, ca, b, zero);
            if (op == IR_OR)
                return build_select(m, ca, all, b);
        }
    }
    return IR_NONE;
}

// The unsigned range [*lo, *hi] an i32 value is known to lie in: constants, the lane index (when the wave
// size is known), and what masks, shifts, remainders, additions and multiplications by constants and
// selects make of known ranges (without wrapping). False if nothing is known. Lane-split programs compare
// lane + 32 and the like against constants, which this decides.
static bool value_range(const IrModule* m, IrVal v, u64* lo, u64* hi, u32 depth) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_I32)
        return false;
    if (is_const(m, v)) {
        *lo = *hi = const_bits(m, v);
        return true;
    }
    const Inst* in = def_of(m, v);
    if (!in || depth >= 6)
        return false;
    const u32* args = m->operands.data + in->args;
    const u64 max = 0xFFFFFFFFull;
    u64 a0, a1, b0, b1;
    switch (in->opcode) {
    case IR_OP_DXOP:
        if (in->aux == DXOP_WaveGetLaneIndex && m->lanes) {
            *lo = 0;
            *hi = m->lanes - 1;
            return true;
        }
        if (in->aux == DXOP_LegacyF32ToF16) {
            *lo = 0;
            *hi = 0xFFFF;
            return true;
        }
        if (in->aux == DXOP_UMin && in->arg_count == 3) {
            bool ra = value_range(m, args[1], &a0, &a1, depth + 1);
            bool rb = value_range(m, args[2], &b0, &b1, depth + 1);
            if (ra && rb) {
                *lo = a0 < b0 ? a0 : b0;
                *hi = a1 < b1 ? a1 : b1;
                return true;
            }
            if (ra || rb) {
                *lo = 0;
                *hi = ra ? a1 : b1;
                return true;
            }
        }
        return false;
    case IR_OP_CAST:
        if (in->sub != IR_ZEXT)
            return false;
        *lo = 0;
        *hi = type_mask(ir_type(m, args[0]));
        return true;
    case IR_OP_SELECT:
        if (!value_range(m, args[1], &a0, &a1, depth + 1) || !value_range(m, args[2], &b0, &b1, depth + 1))
            return false;
        *lo = a0 < b0 ? a0 : b0;
        *hi = a1 > b1 ? a1 : b1;
        return true;
    case IR_OP_BINOP:
        break;
    default:
        return false;
    }
    bool kb = is_const(m, args[1]);
    u64 k = kb ? const_bits(m, args[1]) : 0;
    switch ((IrBinOp)in->sub) {
    case IR_AND: {
        // The mask alone bounds it; a known operand range tightens the top, and (y | c) & k >= (c & k).
        *lo = 0;
        *hi = kb ? k : max;
        if (kb) {
            const Inst* lhs = def_of(m, resolve(m, args[0]));
            if (lhs && lhs->opcode == IR_OP_BINOP && lhs->sub == IR_OR) {
                IrVal oa = resolve(m, m->operands.data[lhs->args]);
                IrVal ob = resolve(m, m->operands.data[lhs->args + 1]);
                if (is_const(m, ob))
                    *lo = const_bits(m, ob) & k;
                else if (is_const(m, oa))
                    *lo = const_bits(m, oa) & k;
            }
        }
        if (value_range(m, args[0], &a0, &a1, depth + 1)) {
            if (a1 < *hi)
                *hi = a1;
            if (kb) {
                u64 varying = a0 ^ a1;
                varying |= varying >> 1;
                varying |= varying >> 2;
                varying |= varying >> 4;
                varying |= varying >> 8;
                varying |= varying >> 16;
                u64 known = (a0 & ~varying) & k;
                u64 high = known | (varying & k);
                if (known > *lo)
                    *lo = known;
                if (high < *hi)
                    *hi = high;
                // A contiguous bitfield is monotone while both ends stay in
                // the same period; unlike simply masking an interval's ends,
                // this cannot miss a wrap at a page boundary.
                u64 period = k + (k & (0ull - k));
                if (period && !(period & (period - 1)) && (a0 / period) == (a1 / period)) {
                    *lo = a0 & k;
                    *hi = a1 & k;
                }
            }
        }
        if (*lo > *hi)
            *lo = 0;
        return kb || *hi < max;
    }
    case IR_OR:
    case IR_XOR: {
        // Every possible set bit lies at/below the highest possible set bit of either input.
        // Simply OR-ing the endpoints is *not* an upper bound (e.g. 7 | 8 > 8 | 8).
        bool left = value_range(m, args[0], &a0, &a1, depth + 1);
        bool right = value_range(m, args[1], &b0, &b1, depth + 1);
        bool is_or = in->sub == IR_OR;
        if (!left || !right) {
            if (!is_or || (!left && !right))
                return false;
            *lo = left ? a0 : b0;
            *hi = max;
            return true;
        }
        *lo = is_or ? (a0 > b0 ? a0 : b0) : 0;
        u64 h = a1 > b1 ? a1 : b1;
        h |= h >> 1;
        h |= h >> 2;
        h |= h >> 4;
        h |= h >> 8;
        *hi = h | (h >> 16);
        // A constant bitwise operation preserves the common high prefix of
        // an interval exactly. Enumerating its varying suffix is unnecessary:
        // every possible result shares the computed fixed-one/fixed-zero bits.
        if (kb) {
            u64 vary = a0 ^ a1;
            vary |= vary >> 1;
            vary |= vary >> 2;
            vary |= vary >> 4;
            vary |= vary >> 8;
            vary |= vary >> 16;
            u64 fixed = is_or ? (a0 | k) : (a0 ^ k);
            u64 result_lo = (fixed & ~vary) | (is_or ? k : 0);
            u64 result_hi = fixed | vary;
            if (result_lo > *lo)
                *lo = result_lo;
            if (result_hi < *hi)
                *hi = result_hi;
        }
        return true;
    }
    case IR_UREM:
        if (!kb || k == 0)
            return false;
        *lo = 0;
        *hi = k - 1;
        return true;
    case IR_LSHR:
        if (!kb || k >= 32)
            return false;
        if (!value_range(m, args[0], &a0, &a1, depth + 1)) {
            a0 = 0;
            a1 = max;
        }
        *lo = a0 >> k;
        *hi = a1 >> k;
        return true;
    case IR_ADD:
        if (!value_range(m, args[0], &a0, &a1, depth + 1) ||
            !value_range(m, args[1], &b0, &b1, depth + 1))
            return false;
        // A constant negative displacement often wraps the entire interval, not just one end.
        if ((a0 + b0 > max) != (a1 + b1 > max))
            return false;
        *lo = (u32)(a0 + b0);
        *hi = (u32)(a1 + b1);
        return true;
    case IR_MUL:
    case IR_SHL:
        if (!kb || (in->sub == IR_SHL && k >= 32) || !value_range(m, args[0], &a0, &a1, depth + 1))
            return false;
        if (in->sub == IR_SHL)
            k = 1ull << k;
        if (a1 && k > max / a1)
            return false;
        *lo = a0 * k;
        *hi = a1 * k;
        return true;
    default:
        return false;
    }
}

// An integer compare with a constant that a known range of the other operand decides: 1 true, 0 false,
// -1 undecided.
static int compare_by_range(const IrModule* m, IrPred pred, IrVal a, u64 k) {
    u64 lo, hi;
    if (!value_range(m, a, &lo, &hi, 0))
        return -1;
    // Signed predicates read like unsigned ones while both sides are non-negative.
    if (pred >= IR_ICMP_SGT) {
        if (hi >= 0x80000000ull || k >= 0x80000000ull)
            return -1;
        pred = (IrPred)(pred - IR_ICMP_SGT + IR_ICMP_UGT);
    }
    switch (pred) {
    case IR_ICMP_EQ:
        return k < lo || k > hi ? 0 : (lo == hi ? 1 : -1);
    case IR_ICMP_NE:
        return k < lo || k > hi ? 1 : (lo == hi ? 0 : -1);
    case IR_ICMP_UGT:
        return lo > k ? 1 : hi <= k ? 0 : -1;
    case IR_ICMP_UGE:
        return lo >= k ? 1 : hi < k ? 0 : -1;
    case IR_ICMP_ULT:
        return hi < k ? 1 : lo >= k ? 0 : -1;
    case IR_ICMP_ULE:
        return hi <= k ? 1 : lo > k ? 0 : -1;
    default:
        return -1;
    }
}

static bool is_unit_f32_const(const IrModule* m, IrVal val) {
    val = resolve(m, val);
    return is_const(m, val) && (const_bits(m, val) & 0x7FFFFFFFu) <= 0x3F800000u;
}

static bool is_sub_unit_nz_f32_const(const IrModule* m, IrVal val) {
    val = resolve(m, val);
    if (!is_const(m, val))
        return false;
    u32 mag = (u32)const_bits(m, val) & 0x7FFFFFFFu;
    return mag > 0 && mag < 0x3F800000u;
}

static bool is_int_to_f32(const IrModule* m, IrVal val) {
    val = resolve(m, val);
    const Inst* in = def_of(m, val);
    return in && in->opcode == IR_OP_CAST && (in->sub == IR_UITOFP || in->sub == IR_SITOFP);
}

static bool is_bounded_f32(const IrModule* m, IrVal val, u32 depth = 2) {
    val = resolve(m, val);
    if (ir_type(m, val) != IR_F32)
        return false;
    if (is_const(m, val))
        return ((u32)const_bits(m, val) & 0x7FFFFFFFu) <= 0x70000000u; // |k| <= ~1.58e29
    const Inst* in = def_of(m, val);
    if (!in || depth == 0)
        return false;
    const IrVal* args = &m->operands.data[in->args];
    if (in->opcode == IR_OP_CAST) {
        if (in->sub == IR_UITOFP || in->sub == IR_SITOFP)
            return true;
        if (in->sub == IR_BITCAST) {
            const Inst* src = def_of(m, resolve(m, args[0]));
            if (src && src->opcode == IR_OP_CAST && src->sub == IR_BITCAST &&
                ir_type(m, m->operands.data[src->args]) == IR_F32)
                return is_bounded_f32(m, m->operands.data[src->args], depth - 1);
        }
        return false;
    }
    if (in->opcode == IR_OP_DXOP) {
        return in->aux == DXOP_Saturate || in->aux == DXOP_Sin || in->aux == DXOP_Cos || in->aux == DXOP_Frc;
    }
    if (in->opcode == IR_OP_BINOP && in->sub == IR_FMUL) {
        return (is_unit_f32_const(m, args[0]) && is_bounded_f32(m, args[1], depth - 1)) ||
               (is_unit_f32_const(m, args[1]) && is_bounded_f32(m, args[0], depth - 1));
    }
    return false;
}

static u32 f32_const_props(u32 bits) {
    constexpr u32 k_fin = IR_F32_NEVER_NAN | IR_F32_NEVER_INF;
    u32 exp = (bits >> 23) & 0xFFu;
    u32 mant = bits & 0x7FFFFFu;
    bool sign = (bits >> 31) != 0;
    if (exp != 0xFFu) {
        u32 p = k_fin;
        if (!sign)
            p |= IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO;
        if ((bits & 0x7FFFFFFFu) != 0)
            p |= IR_F32_NEVER_ZERO | IR_F32_NEVER_NEG_ZERO;
        if (exp != 0)
            p |= IR_F32_NORMAL_NZ;
        return p;
    }
    if (mant == 0)
        return IR_F32_NEVER_NAN | IR_F32_NEVER_ZERO | IR_F32_NEVER_NEG_ZERO | (sign ? 0u : IR_F32_NONNEG);
    return IR_F32_NEVER_INF | IR_F32_NEVER_ZERO | IR_F32_NEVER_NEG_ZERO;
}

static u32 f32_mul_props(const IrModule* m, IrVal a0, IrVal a1, u32 p0, u32 p1) {
    constexpr u32 k_fin = IR_F32_NEVER_NAN | IR_F32_NEVER_INF;
    if (a0 == a1)
        return IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO | (p0 & IR_F32_NEVER_NAN);
    u32 r = 0;
    if ((p0 & p1) & IR_F32_NONNEG)
        r |= IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO;
    if ((p0 & k_fin) == k_fin && (p1 & k_fin) == k_fin) {
        r |= IR_F32_NEVER_NAN;
        if (is_unit_f32_const(m, a0) || is_unit_f32_const(m, a1))
            r |= IR_F32_NEVER_INF;
    }
    return r;
}

// Conservative [lo, hi] interval + sign/NaN analysis for f32 values. Models both FTZ and denorm-preserve
// modes (subnormals widen toward 0, and `nonneg`/`hides_nz` never trust negative subnormals or selects that
// drop_unseen_zero_signs may rewrite).
struct F32Range {
    double lo;
    double hi;
    bool never_nan;
    bool nonneg;   // sign bit 0 whenever non-NaN (never negative, never -0.0, never -subnormal)
    bool hides_nz; // never -0.0 and never -subnormal under any float mode
};

static constexpr double k_f32_min_normal = 1.17549435082228750797e-38; // 2^-126
static constexpr double k_f32_safe_max = 3.0e38;                       // well below FLT_MAX (~3.4028e38)
static constexpr double k_f32_widen_eps = 1.0 / (double)(1u << 20);    // ~9.54e-7 (> 8 ULP of f32)

static F32Range f32_range_unknown() {
    return {-INFINITY, INFINITY, false, false, false};
}

static bool f32_range_is_finite(const F32Range& r) {
    return r.lo > -k_f32_safe_max && r.hi < k_f32_safe_max;
}

static bool f32_range_is_normal_nz(const F32Range& r) {
    return r.never_nan && ((r.lo >= k_f32_min_normal && r.hi < k_f32_safe_max) ||
                           (r.hi <= -k_f32_min_normal && r.lo > -k_f32_safe_max));
}

static double f32_widen_lo(double x) {
    if (isnan(x) || x <= -3.3e38)
        return -INFINITY;
    if (x == INFINITY)
        return INFINITY;
    if (x > 0.0) {
        double v = x * (1.0 - k_f32_widen_eps);
        return v >= k_f32_min_normal ? v : 0.0;
    }
    if (x < 0.0) {
        // Subnormal 1-ULP rounding in denorm-preserve mode (2^-149) exceeds x * k_f32_widen_eps.
        if (x > -k_f32_min_normal)
            return -k_f32_min_normal * (1.0 + k_f32_widen_eps);
        double v = x * (1.0 + k_f32_widen_eps);
        return v > -3.3e38 ? v : -INFINITY;
    }
    return 0.0;
}

static double f32_widen_hi(double x) {
    return -f32_widen_lo(-x);
}

static F32Range f32_range_const(u32 bits) {
    u32 exp = (bits >> 23) & 0xFFu;
    u32 mant = bits & 0x7FFFFFu;
    bool sign = (bits >> 31) != 0;
    if (exp == 0xFFu) {
        if (mant == 0) {
            double inf = sign ? -INFINITY : INFINITY;
            return {inf, inf, true, !sign, true};
        }
        return {-INFINITY, INFINITY, false, false, true}; // NaN hides -0.0
    }
    f32 f;
    memcpy(&f, &bits, 4);
    double d = (double)f;
    if (exp == 0) {
        if (mant == 0)
            return {0.0, 0.0, true, !sign, !sign};
        // Subnormal: may flush to signed zero under FTZ or stay exact under denorm-preserve.
        return sign ? F32Range{d, 0.0, true, false, false} : F32Range{0.0, d, true, true, true};
    }
    return {d, d, true, !sign, true};
}

static F32Range f32_range_union(const F32Range& a, const F32Range& b) {
    double lo = a.lo < b.lo ? a.lo : b.lo;
    double hi = a.hi > b.hi ? a.hi : b.hi;
    bool nonneg = (a.nonneg && b.nonneg) || lo >= k_f32_min_normal;
    bool hides_nz = (a.hides_nz && b.hides_nz) || nonneg || hi <= -k_f32_min_normal;
    return {lo, hi, a.never_nan && b.never_nan, nonneg, hides_nz};
}

static F32Range f32_range_fabs(const F32Range& x) {
    double lo, hi;
    if (x.lo >= 0.0) {
        lo = x.lo;
        hi = x.hi;
    } else if (x.hi <= 0.0) {
        lo = -x.hi;
        hi = -x.lo;
    } else {
        lo = 0.0;
        hi = (-x.lo > x.hi) ? -x.lo : x.hi;
    }
    return {lo, hi, x.never_nan, true, true};
}

static F32Range f32_range_neg(const F32Range& x) {
    double lo = -x.hi, hi = -x.lo;
    bool nonneg = lo >= k_f32_min_normal;
    bool hides_nz = nonneg || hi <= -k_f32_min_normal;
    return {lo, hi, x.never_nan, nonneg, hides_nz};
}

static F32Range f32_range_add(const F32Range& a, const F32Range& b) {
    bool opp_inf = (a.lo == -INFINITY && b.hi == INFINITY) || (a.hi == INFINITY && b.lo == -INFINITY);
    bool never_nan = a.never_nan && b.never_nan && !opp_inf;
    double lo = (a.lo == -INFINITY || b.lo == -INFINITY) ? -INFINITY : f32_widen_lo(a.lo + b.lo);
    double hi = (a.hi == INFINITY || b.hi == INFINITY) ? INFINITY : f32_widen_hi(a.hi + b.hi);
    // IEEE-754 addition is monotone: adding >= 0 never lowers the result, adding <= 0 never raises it.
    if (a.lo >= 0.0 && lo < b.lo)
        lo = b.lo;
    if (b.lo >= 0.0 && lo < a.lo)
        lo = a.lo;
    if (a.hi <= 0.0 && hi > b.hi)
        hi = b.hi;
    if (b.hi <= 0.0 && hi > a.hi)
        hi = a.hi;
    bool nonneg = (a.nonneg && b.nonneg) || lo >= k_f32_min_normal;
    bool hides_nz = nonneg || hi <= -k_f32_min_normal;
    return {lo, hi, never_nan, nonneg, hides_nz};
}

static F32Range f32_range_sub(const F32Range& a, const F32Range& b, bool same) {
    if (same) {
        if (a.never_nan && isfinite(a.lo) && isfinite(a.hi))
            return {0.0, 0.0, true, true, true};
        return {0.0, 0.0, false, true, true};
    }
    bool opp_inf = (a.lo == -INFINITY && b.lo == -INFINITY) || (a.hi == INFINITY && b.hi == INFINITY);
    bool never_nan = a.never_nan && b.never_nan && !opp_inf;
    double lo = (a.lo == -INFINITY || b.hi == INFINITY) ? -INFINITY : f32_widen_lo(a.lo - b.hi);
    double hi = (a.hi == INFINITY || b.lo == -INFINITY) ? INFINITY : f32_widen_hi(a.hi - b.lo);
    // In IEEE RNE, a - b >= +0.0 whenever finite a >= b and not (-0.0) - (+0.0).
    bool exact_nonneg = isfinite(a.lo) && isfinite(b.hi) && a.lo >= b.hi && (a.lo > 0.0 || a.nonneg);
    if (exact_nonneg && lo < 0.0)
        lo = 0.0;
    bool nonneg = exact_nonneg || lo >= k_f32_min_normal;
    bool hides_nz = nonneg || hi <= -k_f32_min_normal;
    return {lo, hi, never_nan, nonneg, hides_nz};
}

static F32Range f32_range_mul(const F32Range& a, const F32Range& b, bool same) {
    if (same) {
        double min_abs, max_abs;
        if (a.lo >= 0.0) {
            min_abs = a.lo;
            max_abs = a.hi;
        } else if (a.hi <= 0.0) {
            min_abs = -a.hi;
            max_abs = -a.lo;
        } else {
            min_abs = 0.0;
            max_abs = (-a.lo > a.hi) ? -a.lo : a.hi;
        }
        double lo = min_abs == 0.0 ? 0.0 : (isfinite(min_abs) ? f32_widen_lo(min_abs * min_abs) : INFINITY);
        double hi = max_abs < 1.8e19 ? f32_widen_hi(max_abs * max_abs) : INFINITY;
        return {lo, hi, a.never_nan, true, true};
    }
    if (isfinite(a.lo) && isfinite(a.hi) && isfinite(b.lo) && isfinite(b.hi)) {
        double p0 = a.lo * b.lo, p1 = a.lo * b.hi, p2 = a.hi * b.lo, p3 = a.hi * b.hi;
        double mn = p0 < p1 ? p0 : p1;
        double mn2 = p2 < p3 ? p2 : p3;
        double mx = p0 > p1 ? p0 : p1;
        double mx2 = p2 > p3 ? p2 : p3;
        double lo = f32_widen_lo(mn < mn2 ? mn : mn2);
        double hi = f32_widen_hi(mx > mx2 ? mx : mx2);
        bool nonneg = (a.nonneg && b.nonneg) || lo >= k_f32_min_normal;
        bool hides_nz = nonneg || hi <= -k_f32_min_normal;
        return {lo, hi, a.never_nan && b.never_nan, nonneg, hides_nz};
    }
    bool a_nz = a.lo >= k_f32_min_normal || a.hi <= -k_f32_min_normal;
    bool b_nz = b.lo >= k_f32_min_normal || b.hi <= -k_f32_min_normal;
    bool a_inf = !isfinite(a.lo) || !isfinite(a.hi);
    bool b_inf = !isfinite(b.lo) || !isfinite(b.hi);
    bool never_nan = a.never_nan && b.never_nan && (!a_inf || b_nz) && (!b_inf || a_nz);
    if (a.nonneg && b.nonneg) {
        double lo = (a.lo >= k_f32_min_normal && b.lo >= k_f32_min_normal) ? f32_widen_lo(a.lo * b.lo) : 0.0;
        return {lo, INFINITY, never_nan, true, true};
    }
    return {-INFINITY, INFINITY, never_nan, false, false};
}

struct F32RangeCache {
    struct Entry {
        IrVal v;
        u8 depth;
        F32Range r;
    };
    Entry entries[64];
    F32RangeCache() { memset(entries, 0, sizeof(entries)); }
};

static F32Range f32_range(const IrModule* m, IrVal v, u32 depth, F32RangeCache& cache);

static F32Range i32_as_f32_range(const IrModule* m, IrVal v, u32 depth, F32RangeCache& cache) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_I32)
        return f32_range_unknown();
    if (is_const(m, v))
        return f32_range_const((u32)const_bits(m, v));
    const Inst* in = def_of(m, v);
    if (!in || depth == 0)
        return f32_range_unknown();
    F32RangeCache::Entry& slot = cache.entries[v & 63u];
    if (slot.v == v && slot.depth >= depth)
        return slot.r;
    slot = {v, (u8)depth, f32_range_unknown()};
    const IrVal* args = &m->operands.data[in->args];
    F32Range r = f32_range_unknown();
    if (in->opcode == IR_OP_CAST && in->sub == IR_BITCAST && ir_type(m, args[0]) == IR_F32)
        r = f32_range(m, args[0], depth - 1, cache);
    else if (in->opcode == IR_OP_SELECT)
        r = f32_range_union(i32_as_f32_range(m, args[1], depth - 1, cache),
                            i32_as_f32_range(m, args[2], depth - 1, cache));
    else if (in->opcode == IR_OP_PHI && in->arg_count > 0 && in->arg_count <= 8) {
        r = i32_as_f32_range(m, args[0], depth - 1, cache);
        for (u32 i = 1; i < in->arg_count; i++)
            r = f32_range_union(r, i32_as_f32_range(m, args[i], depth - 1, cache));
    } else if (in->opcode == IR_OP_BINOP) {
        IrVal a0 = resolve(m, args[0]), a1 = resolve(m, args[1]);
        if (in->sub == IR_AND) {
            if (is_const(m, a1) && (u32)const_bits(m, a1) == 0x7FFFFFFFu)
                r = f32_range_fabs(i32_as_f32_range(m, a0, depth - 1, cache));
            else if (is_const(m, a0) && (u32)const_bits(m, a0) == 0x7FFFFFFFu)
                r = f32_range_fabs(i32_as_f32_range(m, a1, depth - 1, cache));
        } else if (in->sub == IR_XOR) {
            if (is_const(m, a1) && (u32)const_bits(m, a1) == 0x80000000u)
                r = f32_range_neg(i32_as_f32_range(m, a0, depth - 1, cache));
            else if (is_const(m, a0) && (u32)const_bits(m, a0) == 0x80000000u)
                r = f32_range_neg(i32_as_f32_range(m, a1, depth - 1, cache));
        } else if (in->sub == IR_OR) {
            if (is_const(m, a1) && (u32)const_bits(m, a1) == 0x80000000u)
                r = f32_range_neg(f32_range_fabs(i32_as_f32_range(m, a0, depth - 1, cache)));
            else if (is_const(m, a0) && (u32)const_bits(m, a0) == 0x80000000u)
                r = f32_range_neg(f32_range_fabs(i32_as_f32_range(m, a1, depth - 1, cache)));
        }
    }
    slot = {v, (u8)depth, r};
    return r;
}

static F32Range f32_range(const IrModule* m, IrVal v, u32 depth, F32RangeCache& cache) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_F32)
        return f32_range_unknown();
    if (is_const(m, v))
        return f32_range_const((u32)const_bits(m, v));
    const Inst* in = def_of(m, v);
    if (!in || depth == 0)
        return f32_range_unknown();
    F32RangeCache::Entry& slot = cache.entries[v & 63u];
    if (slot.v == v && slot.depth >= depth)
        return slot.r;
    slot = {v, (u8)depth, f32_range_unknown()};
    const IrVal* args = &m->operands.data[in->args];
    F32Range r = f32_range_unknown();
    switch (in->opcode) {
    case IR_OP_CAST:
        if (in->sub == IR_UITOFP) {
            IrType st = ir_type(m, args[0]);
            if (st == IR_I32) {
                KnownBits kb = known_bits(m, args[0], 4);
                r = {(double)(float)kb.one, (double)(float)(~kb.zero), true, true, true};
            } else if (st == IR_I16) {
                r = {0.0, 65535.0, true, true, true};
            } else if (st == IR_I8) {
                r = {0.0, 255.0, true, true, true};
            } else if (st == IR_I1) {
                r = {0.0, 1.0, true, true, true};
            } else if (st == IR_I64) {
                r = {0.0, 18446744073709551616.0, true, true, true}; // 2^64 (exact float(UINT64_MAX))
            }
        } else if (in->sub == IR_SITOFP) {
            IrType st = ir_type(m, args[0]);
            if (st == IR_I32) {
                KnownBits kb = known_bits(m, args[0], 4);
                if ((kb.zero & 0x80000000u) != 0)
                    r = {(double)(float)(s32)kb.one, (double)(float)(s32)(~kb.zero), true, true, true};
                else
                    r = {-2147483648.0, 2147483648.0, true, false, true}; // integers never convert to -0.0 or subnormals
            } else if (st == IR_I16) {
                r = {-32768.0, 32767.0, true, false, true};
            } else if (st == IR_I8) {
                r = {-128.0, 127.0, true, false, true};
            } else if (st == IR_I1) {
                r = {-1.0, 0.0, true, false, true};
            } else if (st == IR_I64) {
                r = {-9223372036854775808.0, 9223372036854775808.0, true, false, true}; // +-2^63
            }
        } else if (in->sub == IR_BITCAST) {
            r = i32_as_f32_range(m, args[0], depth - 1, cache);
        } else if (in->sub == IR_FPEXT && ir_type(m, args[0]) == IR_F16 && is_const(m, args[0])) {
            f64 x;
            if (float_value(IR_F16, const_bits(m, args[0]), &x)) {
                u32 fbits;
                float xf = (float)x;
                memcpy(&fbits, &xf, 4);
                r = f32_range_const(fbits);
            }
        }
        break;
    case IR_OP_SELECT:
        r = f32_range_union(f32_range(m, args[1], depth - 1, cache), f32_range(m, args[2], depth - 1, cache));
        break;
    case IR_OP_PHI:
        if (in->arg_count > 0 && in->arg_count <= 8) {
            r = f32_range(m, args[0], depth - 1, cache);
            for (u32 i = 1; i < in->arg_count; i++)
                r = f32_range_union(r, f32_range(m, args[i], depth - 1, cache));
        }
        break;
    case IR_OP_BINOP: {
        IrVal a0 = resolve(m, args[0]), a1 = resolve(m, args[1]);
        if (in->sub == IR_FSUB && is_const(m, a0) && const_bits(m, a0) == 0x80000000ull) {
            r = f32_range_neg(f32_range(m, a1, depth - 1, cache));
            break;
        }
        F32Range ra = f32_range(m, a0, depth - 1, cache);
        F32Range rb = (a0 == a1) ? ra : f32_range(m, a1, depth - 1, cache);
        if (in->sub == IR_FADD)
            r = f32_range_add(ra, rb);
        else if (in->sub == IR_FSUB)
            r = f32_range_sub(ra, rb, a0 == a1);
        else if (in->sub == IR_FMUL)
            r = f32_range_mul(ra, rb, a0 == a1);
        else if (in->sub == IR_FDIV) {
            if (isfinite(ra.lo) && isfinite(ra.hi) && rb.never_nan) {
                if (rb.lo >= k_f32_min_normal) {
                    double lo, hi;
                    if (isfinite(rb.hi)) {
                        double q0 = ra.lo / rb.lo, q1 = ra.lo / rb.hi, q2 = ra.hi / rb.lo, q3 = ra.hi / rb.hi;
                        double mn = (q0 < q1 ? q0 : q1), mn2 = (q2 < q3 ? q2 : q3);
                        double mx = (q0 > q1 ? q0 : q1), mx2 = (q2 > q3 ? q2 : q3);
                        lo = f32_widen_lo(mn < mn2 ? mn : mn2);
                        hi = f32_widen_hi(mx > mx2 ? mx : mx2);
                    } else {
                        double q0 = ra.lo / rb.lo, q1 = ra.hi / rb.lo;
                        double mn = q0 < q1 ? q0 : q1;
                        double mx = q0 > q1 ? q0 : q1;
                        lo = f32_widen_lo(mn < 0.0 ? mn : 0.0);
                        hi = f32_widen_hi(mx > 0.0 ? mx : 0.0);
                    }
                    bool nonneg = ra.nonneg || lo >= k_f32_min_normal;
                    r = {lo, hi, ra.never_nan, nonneg, nonneg || hi <= -k_f32_min_normal};
                } else if (rb.hi <= -k_f32_min_normal) {
                    double lo, hi;
                    if (isfinite(rb.lo)) {
                        double q0 = ra.lo / rb.lo, q1 = ra.lo / rb.hi, q2 = ra.hi / rb.lo, q3 = ra.hi / rb.hi;
                        double mn = (q0 < q1 ? q0 : q1), mn2 = (q2 < q3 ? q2 : q3);
                        double mx = (q0 > q1 ? q0 : q1), mx2 = (q2 > q3 ? q2 : q3);
                        lo = f32_widen_lo(mn < mn2 ? mn : mn2);
                        hi = f32_widen_hi(mx > mx2 ? mx : mx2);
                    } else {
                        double q0 = ra.lo / rb.hi, q1 = ra.hi / rb.hi;
                        double mn = q0 < q1 ? q0 : q1;
                        double mx = q0 > q1 ? q0 : q1;
                        lo = f32_widen_lo(mn < 0.0 ? mn : 0.0);
                        hi = f32_widen_hi(mx > 0.0 ? mx : 0.0);
                    }
                    bool nonneg = lo >= k_f32_min_normal;
                    r = {lo, hi, ra.never_nan, nonneg, nonneg || hi <= -k_f32_min_normal};
                }
            }
        }
        break;
    }
    case IR_OP_DXOP:
        switch (in->aux) {
        case DXOP_Saturate: {
            F32Range a = f32_range(m, args[1], depth - 1, cache);
            // Keep `nonneg`/`hides_nz` conservative unless input is already nonneg (in case a backend
            // preserves -0.0 through saturate); bounds [0, 1] and never_nan always hold.
            r = {0.0, 1.0, true, a.nonneg, a.nonneg};
            break;
        }
        case DXOP_Sin:
        case DXOP_Cos: {
            F32Range a = f32_range(m, args[1], depth - 1, cache);
            r = {-1.0, 1.0, a.never_nan && f32_range_is_finite(a), false, false};
            break;
        }
        case DXOP_Frc: {
            F32Range a = f32_range(m, args[1], depth - 1, cache);
            r = {0.0, 1.0, a.never_nan && f32_range_is_finite(a), true, true};
            break;
        }
        case DXOP_FAbs:
            r = f32_range_fabs(f32_range(m, args[1], depth - 1, cache));
            break;
        case DXOP_FMin:
        case DXOP_FMax: {
            F32Range a = f32_range(m, args[1], depth - 1, cache);
            F32Range b = f32_range(m, args[2], depth - 1, cache);
            bool never_nan = a.never_nan || b.never_nan;
            double lo, hi;
            if (in->aux == DXOP_FMin) {
                lo = a.lo < b.lo ? a.lo : b.lo;
                if (a.never_nan && b.never_nan)
                    hi = a.hi < b.hi ? a.hi : b.hi;
                else if (a.never_nan)
                    hi = a.hi;
                else if (b.never_nan)
                    hi = b.hi;
                else
                    hi = a.hi > b.hi ? a.hi : b.hi;
            } else {
                hi = a.hi > b.hi ? a.hi : b.hi;
                if (a.never_nan && b.never_nan)
                    lo = a.lo > b.lo ? a.lo : b.lo;
                else if (a.never_nan)
                    lo = a.lo;
                else if (b.never_nan)
                    lo = b.lo;
                else
                    lo = a.lo < b.lo ? a.lo : b.lo;
            }
            bool nonneg = (a.nonneg && b.nonneg) || lo >= k_f32_min_normal;
            bool hides_nz = (a.hides_nz && b.hides_nz) || nonneg || hi <= -k_f32_min_normal;
            r = {lo, hi, never_nan, nonneg, hides_nz};
            break;
        }
        case DXOP_FMad:
        case DXOP_Fma: {
            IrVal a0 = resolve(m, args[1]), a1 = resolve(m, args[2]), a2 = resolve(m, args[3]);
            F32Range ra = f32_range(m, a0, depth - 1, cache);
            F32Range rb = (a0 == a1) ? ra : f32_range(m, a1, depth - 1, cache);
            F32Range rc = f32_range(m, a2, depth - 1, cache);
            r = f32_range_add(f32_range_mul(ra, rb, a0 == a1), rc);
            break;
        }
        case DXOP_Sqrt: {
            F32Range a = f32_range(m, args[1], depth - 1, cache);
            if (a.lo >= 0.0) {
                double lo = a.lo == 0.0 ? 0.0 : (isfinite(a.lo) ? f32_widen_lo(sqrt(a.lo)) : INFINITY);
                double hi = isfinite(a.hi) ? f32_widen_hi(sqrt(a.hi)) : INFINITY;
                bool nonneg = a.nonneg || lo >= k_f32_min_normal;
                r = {lo, hi, a.never_nan, nonneg, nonneg};
            }
            break;
        }
        case DXOP_Rsqrt: {
            // rsqrt never produces -0.0 or a negative subnormal for any input (-0 -> -Inf, <0 -> NaN,
            // +finite -> >= ~5.4e-20, +Inf -> +0.0).
            F32Range a = f32_range(m, args[1], depth - 1, cache);
            if (a.lo >= k_f32_min_normal) {
                double lo = isfinite(a.hi) ? f32_widen_lo(1.0 / sqrt(a.hi)) : 0.0;
                double hi = f32_widen_hi(1.0 / sqrt(a.lo));
                r = {lo, hi, a.never_nan, true, true};
            } else if (a.nonneg && a.lo >= 0.0) {
                double lo = (isfinite(a.hi) && a.hi > 0.0) ? f32_widen_lo(1.0 / sqrt(a.hi)) : 0.0;
                r = {lo, INFINITY, a.never_nan, true, true};
            } else {
                r = {-INFINITY, INFINITY, false, false, true};
            }
            break;
        }
        case DXOP_Exp: {
            F32Range a = f32_range(m, args[1], depth - 1, cache);
            double lo = a.lo <= -126.0  ? 0.0
                        : a.lo < 127.9  ? f32_widen_lo(exp2(a.lo))
                        : a.lo >= 128.5 ? INFINITY
                                        : 3.0e38;
            double hi = a.hi < 127.9 ? f32_widen_hi(exp2(a.hi)) : INFINITY;
            r = {lo, hi, a.never_nan, true, true};
            break;
        }
        case DXOP_Log: {
            F32Range a = f32_range(m, args[1], depth - 1, cache);
            if (a.never_nan && a.lo >= k_f32_min_normal && isfinite(a.hi)) {
                double lo = f32_widen_lo(log2(a.lo));
                double hi = f32_widen_hi(log2(a.hi));
                bool nonneg = a.lo >= 1.0;
                r = {lo, hi, true, nonneg, nonneg || a.hi < 1.0};
            }
            break;
        }
        case DXOP_Dot2:
        case DXOP_Dot3:
        case DXOP_Dot4: {
            u32 n = in->aux == DXOP_Dot2 ? 2u : in->aux == DXOP_Dot3 ? 3u : 4u;
            if (in->arg_count >= 1u + 2u * n) {
                F32Range acc = {0.0, 0.0, true, true, true};
                for (u32 i = 0; i < n; i++) {
                    IrVal a0 = resolve(m, args[1 + i]);
                    IrVal b0 = resolve(m, args[1 + n + i]);
                    F32Range ra = f32_range(m, a0, depth - 1, cache);
                    F32Range rb = (a0 == b0) ? ra : f32_range(m, b0, depth - 1, cache);
                    F32Range prod = f32_range_mul(ra, rb, a0 == b0);
                    acc = i == 0 ? prod : f32_range_add(acc, prod);
                }
                r = acc;
            }
            break;
        }
        case DXOP_LegacyF16ToF32: {
            IrVal hv = resolve(m, args[1]);
            if (is_const(m, hv)) {
                f64 x;
                if (float_value(IR_F16, const_bits(m, hv) & 0xFFFFu, &x)) {
                    float xf = (float)x;
                    u32 fbits;
                    memcpy(&fbits, &xf, 4);
                    r = f32_range_const(fbits);
                }
            } else {
                const Inst* hd = def_of(m, hv);
                if (hd && hd->opcode == IR_OP_DXOP && hd->aux == DXOP_LegacyF32ToF16 && hd->arg_count >= 2) {
                    F32Range x = f32_range(m, m->operands.data[hd->args + 1], depth - 1, cache);
                    if (f32_range_is_finite(x) && fabs(x.lo) < 65504.0 && fabs(x.hi) < 65504.0)
                        r = {-65504.0, 65504.0, true, x.nonneg, x.hides_nz};
                    if (f32_range_is_finite(x) && x.lo >= 0.0 && x.hi < 65504.0)
                        r.lo = 0.0;
                }
            }
            break;
        }
        case DXOP_Round_ne:
        case DXOP_Round_ni:
        case DXOP_Round_pi:
        case DXOP_Round_z: {
            F32Range a = f32_range(m, args[1], depth - 1, cache);
            double lo = -INFINITY, hi = INFINITY;
            if (isfinite(a.lo))
                lo = in->aux == DXOP_Round_pi ? ceil(a.lo)
                     : in->aux == DXOP_Round_z ? trunc(a.lo)
                                               : floor(a.lo);
            if (isfinite(a.hi))
                hi = in->aux == DXOP_Round_ni ? floor(a.hi)
                     : in->aux == DXOP_Round_z ? trunc(a.hi)
                                               : ceil(a.hi);
            bool nonneg = a.nonneg || lo >= 1.0;
            bool hides_nz = nonneg || hi <= -1.0;
            r = {lo, hi, a.never_nan, nonneg, hides_nz};
            break;
        }
        default:
            break;
        }
        break;
    default:
        break;
    }
    cache.entries[v & 63u] = {v, (u8)depth, r};
    return r;
}

static bool is_f32_analyzable(const Inst* in) {
    if (!in)
        return false;
    return in->opcode == IR_OP_CAST || in->opcode == IR_OP_SELECT || in->opcode == IR_OP_PHI ||
           in->opcode == IR_OP_BINOP || in->opcode == IR_OP_DXOP;
}

static F32Range ir_f32_range(const IrModule* m, IrVal v, u32 depth = 8) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_F32)
        return f32_range_unknown();
    if (is_const(m, v))
        return f32_range_const((u32)const_bits(m, v));
    if (!depth || !is_f32_analyzable(def_of(m, v)))
        return f32_range_unknown();
    F32RangeCache cache;
    return f32_range(m, v, depth, cache);
}

static bool f32_always_pos_sign(const IrModule* m, IrVal fv) {
    F32Range r = ir_f32_range(m, fv, 8);
    return r.never_nan && r.nonneg && r.hides_nz;
}

bool ir_f32_hides_neg_zero(const IrModule* m, IrVal v) {
    return ir_f32_range(m, v, 8).hides_nz;
}

bool ir_f32_finite_ge_one(const IrModule* m, IrVal v) {
    F32Range r = ir_f32_range(m, v, 8);
    return r.never_nan && f32_range_is_finite(r) && (r.lo >= 1.0 || r.hi <= -1.0);
}

struct F32AnalysisCache {
    F32RangeCache range;
    struct PropEntry {
        IrVal v;
        u8 depth;
        u32 props;
    };
    PropEntry props[64];
    F32AnalysisCache() { memset(props, 0, sizeof(props)); }
};

static u32 f32_props(const IrModule* m, IrVal v, u32 depth, F32AnalysisCache& cache);

static u32 i32_as_f32_props(const IrModule* m, IrVal v, u32 depth, F32AnalysisCache& cache) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_I32)
        return 0;
    if (is_const(m, v))
        return f32_const_props((u32)const_bits(m, v));
    const Inst* in = def_of(m, v);
    if (!in || depth == 0)
        return 0;
    const IrVal* args = &m->operands.data[in->args];
    if (in->opcode == IR_OP_CAST && in->sub == IR_BITCAST && ir_type(m, args[0]) == IR_F32)
        return f32_props(m, args[0], depth - 1, cache);
    if (in->opcode == IR_OP_SELECT)
        return i32_as_f32_props(m, args[1], depth - 1, cache) & i32_as_f32_props(m, args[2], depth - 1, cache);
    if (in->opcode == IR_OP_PHI && in->arg_count > 0 && in->arg_count <= 8) {
        u32 p = i32_as_f32_props(m, args[0], depth - 1, cache);
        for (u32 i = 1; i < in->arg_count && p; i++)
            p &= i32_as_f32_props(m, args[i], depth - 1, cache);
        return p;
    }
    return 0;
}

static u32 f32_props_core(const IrModule* m, IrVal v, u32 depth, F32AnalysisCache& cache) {
    constexpr u32 k_fin = IR_F32_NEVER_NAN | IR_F32_NEVER_INF;
    constexpr u32 k_pos_fin = IR_F32_NONNEG | IR_F32_NEVER_ZERO | k_fin;
    v = resolve(m, v);
    if (ir_type(m, v) != IR_F32)
        return 0;
    if (is_const(m, v))
        return f32_const_props((u32)const_bits(m, v));
    const Inst* in = def_of(m, v);
    if (!in || depth == 0)
        return 0;
    const IrVal* args = &m->operands.data[in->args];
    switch (in->opcode) {
    case IR_OP_CAST:
        if (in->sub == IR_UITOFP)
            return k_fin | IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO;
        if (in->sub == IR_SITOFP)
            return k_fin | IR_F32_NEVER_NEG_ZERO;
        if (in->sub == IR_BITCAST)
            return i32_as_f32_props(m, args[0], depth - 1, cache);
        return 0;
    case IR_OP_SELECT:
        return f32_props(m, args[1], depth - 1, cache) & f32_props(m, args[2], depth - 1, cache);
    case IR_OP_PHI:
        if (in->arg_count > 0 && in->arg_count <= 8) {
            u32 p = f32_props(m, args[0], depth - 1, cache);
            for (u32 i = 1; i < in->arg_count && p; i++)
                p &= f32_props(m, args[i], depth - 1, cache);
            return p;
        }
        return 0;
    case IR_OP_BINOP: {
        IrVal a0 = resolve(m, args[0]), a1 = resolve(m, args[1]);
        if (in->sub == IR_FMUL) {
            u32 p0 = f32_props(m, a0, depth - 1, cache);
            u32 p1 = (a0 == a1) ? p0 : f32_props(m, a1, depth - 1, cache);
            return f32_mul_props(m, a0, a1, p0, p1);
        }
        if (in->sub == IR_FADD) {
            u32 p0 = f32_props(m, a0, depth - 1, cache), p1 = f32_props(m, a1, depth - 1, cache);
            u32 r = 0;
            if ((p0 | p1) & IR_F32_NEVER_NEG_ZERO)
                r |= IR_F32_NEVER_NEG_ZERO;
            if ((p0 & p1) & IR_F32_NONNEG) {
                r |= IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO | ((p0 & p1) & IR_F32_NEVER_NAN);
                if ((p0 & k_pos_fin) == k_pos_fin || (p1 & k_pos_fin) == k_pos_fin)
                    r |= IR_F32_NEVER_ZERO;
            }
            if ((p0 & k_fin) == k_fin && (p1 & k_fin) == k_fin)
                r |= IR_F32_NEVER_NAN;
            if (is_bounded_f32(m, a0) && is_bounded_f32(m, a1))
                r |= IR_F32_NEVER_INF;
            if ((is_int_to_f32(m, a0) && is_sub_unit_nz_f32_const(m, a1)) ||
                (is_int_to_f32(m, a1) && is_sub_unit_nz_f32_const(m, a0))) {
                r |= IR_F32_NEVER_ZERO;
                IrVal kc = is_int_to_f32(m, a0) ? a1 : a0;
                u32 kmag = (u32)const_bits(m, kc) & 0x7FFFFFFFu;
                // |int + k| >= min(|k|, 1 - |k|) >= 2^-24 >> 2^-126 for normal k in [2^-126, 1 - 2^-24].
                if (kmag >= 0x00800000u && kmag <= 0x3F7FFFFFu)
                    r |= IR_F32_NORMAL_NZ | k_fin | IR_F32_NEVER_NEG_ZERO;
            }
            return r;
        }
        if (in->sub == IR_FSUB) {
            if (is_const(m, a0) && const_bits(m, a0) == 0x80000000ull)
                return f32_props(m, a1, depth - 1, cache) & (k_fin | IR_F32_NEVER_ZERO);
            u32 p0 = f32_props(m, a0, depth - 1, cache), p1 = f32_props(m, a1, depth - 1, cache);
            u32 r = 0;
            if ((p0 & IR_F32_NEVER_NEG_ZERO) || (p1 & IR_F32_NEVER_ZERO))
                r |= IR_F32_NEVER_NEG_ZERO;
            if ((p0 & k_fin) == k_fin && (p1 & k_fin) == k_fin)
                r |= IR_F32_NEVER_NAN;
            if (is_bounded_f32(m, a0) && is_bounded_f32(m, a1))
                r |= IR_F32_NEVER_INF;
            return r;
        }
        if (in->sub == IR_FDIV) {
            u32 p0 = f32_props(m, a0, depth - 1, cache), p1 = f32_props(m, a1, depth - 1, cache);
            if ((p0 & k_pos_fin) == k_pos_fin &&
                (p1 & (IR_F32_NONNEG | IR_F32_NEVER_NAN)) == (IR_F32_NONNEG | IR_F32_NEVER_NAN)) {
                u32 r = IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO;
                // Nonzero as raw bits does not rule out a flushed subnormal. In particular,
                // +subnormal / +0 can be 0/0. Nonzero converted integers and normal constants
                // remain nonzero under either denormal mode.
                if (is_int_to_f32(m, a0) || (is_const(m, a0) && const_bits(m, a0) >= 0x00800000u))
                    r |= IR_F32_NEVER_NAN;
                // A finite positive numerator divided by a nonzero denominator may still
                // overflow: FLT_MAX / 0.25 is +infinity. Do not infer NEVER_INF from sign.
                if (is_const(m, a0) && ((u32)const_bits(m, a0) & 0x7FFFFFFFu) >= 0x3F800000u &&
                    is_int_to_f32(m, a1))
                    r |= IR_F32_NEVER_ZERO;
                return r;
            }
        }
        return 0;
    }
    case IR_OP_DXOP:
        switch (in->aux) {
        case DXOP_Saturate:
            return k_fin | IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO;
        case DXOP_FAbs:
            return IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO |
                   (f32_props(m, args[1], depth - 1, cache) & (k_fin | IR_F32_NEVER_ZERO));
        case DXOP_Exp: {
            u32 p = f32_props(m, args[1], depth - 1, cache);
            return IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO | (p & IR_F32_NEVER_NAN);
        }
        case DXOP_Frc: {
            u32 p = f32_props(m, args[1], depth - 1, cache);
            return (p & k_fin) == k_fin ? (k_fin | IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO) : 0;
        }
        case DXOP_Sin:
        case DXOP_Cos: {
            u32 p = f32_props(m, args[1], depth - 1, cache);
            return (p & k_fin) == k_fin ? k_fin : 0;
        }
        case DXOP_Rsqrt: {
            u32 p = f32_props(m, args[1], depth - 1, cache);
            if (!(p & IR_F32_NONNEG))
                return 0;
            u32 r = IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO | (p & IR_F32_NEVER_NAN);
            if (p & IR_F32_NEVER_INF)
                r |= IR_F32_NEVER_ZERO;
            if (p & IR_F32_NEVER_ZERO)
                r |= IR_F32_NEVER_INF;
            return r;
        }
        case DXOP_Sqrt: {
            u32 p = f32_props(m, args[1], depth - 1, cache);
            if (!(p & IR_F32_NONNEG))
                return 0;
            return IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO | (p & k_fin);
        }
        case DXOP_FMin:
        case DXOP_FMax: {
            u32 p0 = f32_props(m, args[1], depth - 1, cache), p1 = f32_props(m, args[2], depth - 1, cache);
            u32 r =
                (p0 & p1) & (IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO | IR_F32_NEVER_ZERO | IR_F32_NEVER_INF);
            if ((p0 | p1) & IR_F32_NEVER_NAN)
                r |= IR_F32_NEVER_NAN;
            if (in->aux == DXOP_FMin) {
                if (((p0 & IR_F32_NONNEG) && (p1 & k_fin) == k_fin) ||
                    ((p1 & IR_F32_NONNEG) && (p0 & k_fin) == k_fin))
                    r |= IR_F32_NEVER_INF;
            } else {
                constexpr u32 k_pos = IR_F32_NEVER_NAN | IR_F32_NONNEG | IR_F32_NEVER_ZERO;
                if ((p0 & k_pos) == k_pos || (p1 & k_pos) == k_pos)
                    r |= IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO | IR_F32_NEVER_ZERO | IR_F32_NEVER_NAN;
            }
            return r;
        }
        case DXOP_FMad:
        case DXOP_Fma: {
            IrVal a0 = resolve(m, args[1]), a1 = resolve(m, args[2]), a2 = resolve(m, args[3]);
            u32 p0 = f32_props(m, a0, depth - 1, cache);
            u32 p1 = (a0 == a1) ? p0 : f32_props(m, a1, depth - 1, cache);
            u32 pm = f32_mul_props(m, a0, a1, p0, p1);
            u32 p2 = f32_props(m, a2, depth - 1, cache);
            u32 r = 0;
            if ((pm | p2) & IR_F32_NEVER_NEG_ZERO)
                r |= IR_F32_NEVER_NEG_ZERO;
            if ((pm & p2) & IR_F32_NONNEG) {
                r |= IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO | ((pm & p2) & IR_F32_NEVER_NAN);
                if ((p2 & k_pos_fin) == k_pos_fin)
                    r |= IR_F32_NEVER_ZERO;
            }
            if ((p0 & k_fin) == k_fin && (p1 & k_fin) == k_fin && (p2 & k_fin) == k_fin)
                r |= IR_F32_NEVER_NAN;
            if (((is_bounded_f32(m, a0) && is_unit_f32_const(m, a1)) ||
                 (is_bounded_f32(m, a1) && is_unit_f32_const(m, a0))) &&
                is_bounded_f32(m, a2))
                r |= IR_F32_NEVER_INF;
            return r;
        }
        case DXOP_Round_ne:
        case DXOP_Round_ni:
        case DXOP_Round_pi:
        case DXOP_Round_z: {
            u32 p = f32_props(m, args[1], depth - 1, cache);
            u32 r = p & (k_fin | IR_F32_NONNEG);
            if (r & IR_F32_NONNEG)
                r |= IR_F32_NEVER_NEG_ZERO;
            return r;
        }
        default:
            return 0;
        }
    default:
        return 0;
    }
}

static u32 f32_props(const IrModule* m, IrVal v, u32 depth, F32AnalysisCache& cache) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_F32)
        return 0;
    if (is_const(m, v))
        return f32_const_props((u32)const_bits(m, v));
    if (!depth || !is_f32_analyzable(def_of(m, v)))
        return 0;
    F32AnalysisCache::PropEntry& slot = cache.props[v & 63u];
    if (slot.v == v && slot.depth >= depth)
        return slot.props;
    // Seed with conservative 0 before recursing so PHI cycles terminate soundly.
    slot = {v, (u8)depth, 0};
    // Populate cache.range top-down first so recursive f32_props children hit at >= needed depth.
    F32Range rng = f32_range(m, v, depth + 2, cache.range);
    u32 r = f32_props_core(m, v, depth, cache);
    if (rng.never_nan)
        r |= IR_F32_NEVER_NAN;
    if (f32_range_is_finite(rng))
        r |= IR_F32_NEVER_INF;
    if (rng.nonneg)
        r |= IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO;
    if (f32_range_is_normal_nz(rng))
        r |= IR_F32_NORMAL_NZ | IR_F32_NEVER_ZERO | IR_F32_NEVER_NEG_ZERO | IR_F32_NEVER_NAN | IR_F32_NEVER_INF;
    cache.props[v & 63u] = {v, (u8)depth, r};
    return r;
}

IrVal ir_dxop_arg(const IrModule* m, IrVal v, u32 dxop_aux, u32 arg_index) {
    v = resolve(m, v);
    const Inst* in = def_of(m, v);
    if (!in || in->opcode != IR_OP_DXOP || in->aux != dxop_aux || 1u + arg_index >= in->arg_count)
        return IR_NONE;
    return resolve(m, m->operands.data[in->args + 1u + arg_index]);
}

bool ir_f32_select_bits(const IrModule* m, IrVal v, IrVal* condition, IrVal* yes, IrVal* no) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_F32) return false;
    const Inst* in = def_of(m, v);
    if (in && in->opcode == IR_OP_CAST && in->sub == IR_BITCAST) {
        v = resolve(m, m->operands.data[in->args]);
        if (ir_type(m, v) != IR_I32) return false;
        in = def_of(m, v);
    }
    if (!in || in->opcode != IR_OP_SELECT) return false;
    const IrVal* args = &m->operands.data[in->args];
    *condition = resolve(m, args[0]);
    *yes = resolve(m, args[1]);
    *no = resolve(m, args[2]);
    return true;
}

u32 ir_f32_props(const IrModule* m, IrVal v) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_F32)
        return 0;
    if (is_const(m, v))
        return f32_const_props((u32)const_bits(m, v));
    if (!is_f32_analyzable(def_of(m, v)))
        return 0;
    F32AnalysisCache cache;
    return f32_props(m, v, 6, cache);
}

static IrVal simplify_icmp(IrModule* m, IrPred pred, IrVal a, IrVal b, bool create) {
    IrType t = ir_type(m, a);
    if (is_const(m, a) && is_const(m, b))
        return ir_const_bool(m, eval_icmp(pred, t, const_bits(m, a), const_bits(m, b)));
    if (a == b) {
        bool r = pred == IR_ICMP_EQ || pred == IR_ICMP_UGE || pred == IR_ICMP_ULE || pred == IR_ICMP_SGE ||
                 pred == IR_ICMP_SLE;
        return ir_const_bool(m, r);
    }
    if (!is_const(m, b))
        return IR_NONE;
    u64 k = const_bits(m, b);
    if (t == IR_I1 && (pred == IR_ICMP_EQ || pred == IR_ICMP_NE)) {
        bool same = (pred == IR_ICMP_NE) == (k == 0); // ne false, eq true: the value itself
        return same ? a : make_not(m, a, create);
    }
    if (t != IR_I1 && is_int(t)) {
        u64 mask = type_mask(t);
        u64 smin = 1ull << (type_bits(t) - 1);
        u64 smax = smin - 1;
        if (pred == IR_ICMP_UGE && k == 0)
            return ir_const_bool(m, true);
        if (pred == IR_ICMP_ULT && k == 0)
            return ir_const_bool(m, false);
        if (pred == IR_ICMP_ULE && k == mask)
            return ir_const_bool(m, true);
        if (pred == IR_ICMP_UGT && k == mask)
            return ir_const_bool(m, false);
        if (pred == IR_ICMP_SGE && k == smin)
            return ir_const_bool(m, true);
        if (pred == IR_ICMP_SLT && k == smin)
            return ir_const_bool(m, false);
        if (pred == IR_ICMP_SLE && k == smax)
            return ir_const_bool(m, true);
        if (pred == IR_ICMP_SGT && k == smax)
            return ir_const_bool(m, false);
    }
    if (t == IR_I32 && (pred == IR_ICMP_EQ || pred == IR_ICMP_NE)) {
        KnownBits bits = known_bits(m, a, 6);
        if ((bits.zero & k) || (bits.one & ~k))
            return ir_const_bool(m, pred == IR_ICMP_NE);
    }
    // Bitwise NaN test: ((bitcast f32->i32 v) & 0x7FFFFFFF) > 0x7F800000 is false when v is never NaN.
    if (t == IR_I32 && pred == IR_ICMP_UGT && k == 0x7F800000ull) {
        const Inst* and_in = def_of(m, resolve(m, a));
        if (and_in && and_in->opcode == IR_OP_BINOP && and_in->sub == IR_AND) {
            IrVal lhs = resolve(m, m->operands.data[and_in->args]);
            IrVal rhs = resolve(m, m->operands.data[and_in->args + 1]);
            if (is_const(m, rhs) && const_bits(m, rhs) == 0x7FFFFFFFull) {
                const Inst* bc = def_of(m, lhs);
                if (bc && bc->opcode == IR_OP_CAST && bc->sub == IR_BITCAST) {
                    IrVal fv = resolve(m, m->operands.data[bc->args]);
                    if (ir_type(m, fv) == IR_F32 && (ir_f32_props(m, fv) & IR_F32_NEVER_NAN))
                        return ir_const_bool(m, false);
                }
            }
        }
    }
    // Compares of selects with constant arms (broadcast masks above all) are compares of the arms: the
    // result is a constant, the select's condition or its negation.
    IrVal c;
    u64 k1, k2;
    if (constant_arms(m, a, &c, &k1, &k2)) {
        bool r1 = eval_icmp(pred, t, k1, k), r2 = eval_icmp(pred, t, k2, k);
        if (r1 == r2)
            return ir_const_bool(m, r1);
        return r1 ? c : make_not(m, c, create);
    }
    int decided = compare_by_range(m, pred, a, k);
    if (decided >= 0)
        return ir_const_bool(m, decided != 0);
    return IR_NONE;
}

// Whether `v` can't be a NaN: a constant that isn't, an integer converted, or the negation, absolute
// value or rounding of such a value (what LLVM's isKnownNeverNaN sees through, as far as translated
// programs need it). `depth` bounds the walk.
static bool never_nan(const IrModule* m, IrVal v, u32 depth) {
    v = resolve(m, v); // operands may name values ir_optimize replaced
    IrType t = ir_type(m, v);
    if (is_const(m, v)) {
        f64 x;
        return float_value(t, const_bits(m, v), &x) && !isnan(x);
    }
    const Inst* in = def_of(m, v);
    if (!in || depth == 0)
        return false;
    const IrVal* args = &m->operands.data[in->args];
    switch (in->opcode) {
    case IR_OP_CAST:
        return in->sub == IR_SITOFP || in->sub == IR_UITOFP;
    case IR_OP_BINOP: // fsub -0.0, x: the negation
        if (in->sub != IR_FSUB || !is_const(m, args[0]))
            return false;
        return const_bits(m, args[0]) == (t == IR_F32 ? 0x80000000ull : 0x8000000000000000ull) &&
               never_nan(m, args[1], depth - 1);
    case IR_OP_DXOP:
        if (in->aux != DXOP_FAbs && in->aux != DXOP_Round_ne && in->aux != DXOP_Round_ni &&
            in->aux != DXOP_Round_pi && in->aux != DXOP_Round_z)
            return false;
        return never_nan(m, args[1], depth - 1);
    default:
        return false;
    }
}

static IrVal simplify_fcmp(IrModule* m, IrPred pred, IrVal a, IrVal b) {
    if (pred == IR_FCMP_FALSE || pred == IR_FCMP_TRUE)
        return ir_const_bool(m, pred == IR_FCMP_TRUE);
    IrType t = ir_type(m, a);
    f64 x, y;
    if (is_const(m, a) && is_const(m, b) && float_value(t, const_bits(m, a), &x) &&
        float_value(t, const_bits(m, b), &y))
        return ir_const_bool(m, eval_fcmp(pred, x, y));
    // Ordered or not, of values that are never NaN.
    if ((pred == IR_FCMP_ORD || pred == IR_FCMP_UNO) && never_nan(m, a, 4) && never_nan(m, b, 4))
        return ir_const_bool(m, pred == IR_FCMP_ORD);
    // Interval bounds against a finite constant (F32Range widens subnormals to 0, sound in FTZ and denorm).
    if (t == IR_F32 && (is_const(m, a) || is_const(m, b))) {
        IrVal var = a, cst = b;
        IrPred p = pred;
        if (is_const(m, a)) {
            var = b;
            cst = a;
            p = swap_pred(pred);
        }
        f64 k;
        // Skip subnormal constants `0 < |k| < 2^-126`, which flush to 0.0 under FTZ.
        if (float_value(t, const_bits(m, cst), &k) && !isnan(k) && !isinf(k) &&
            (k == 0.0 || fabs(k) >= k_f32_min_normal)) {
            F32Range r = ir_f32_range(m, var, 6);
            switch (p) {
            case IR_FCMP_OGE:
                if (r.hi < k)
                    return ir_const_bool(m, false);
                if (r.never_nan && r.lo >= k)
                    return ir_const_bool(m, true);
                break;
            case IR_FCMP_OGT:
                if (r.hi <= k)
                    return ir_const_bool(m, false);
                if (r.never_nan && r.lo > k)
                    return ir_const_bool(m, true);
                break;
            case IR_FCMP_OLE:
                if (r.lo > k)
                    return ir_const_bool(m, false);
                if (r.never_nan && r.hi <= k)
                    return ir_const_bool(m, true);
                break;
            case IR_FCMP_OLT:
                if (r.lo >= k)
                    return ir_const_bool(m, false);
                if (r.never_nan && r.hi < k)
                    return ir_const_bool(m, true);
                break;
            case IR_FCMP_OEQ:
                if (r.hi < k || r.lo > k)
                    return ir_const_bool(m, false);
                break;
            case IR_FCMP_ONE:
                if (r.never_nan && (r.hi < k || r.lo > k))
                    return ir_const_bool(m, true);
                break;
            case IR_FCMP_UGE:
                if (r.lo >= k)
                    return ir_const_bool(m, true);
                if (r.never_nan && r.hi < k)
                    return ir_const_bool(m, false);
                break;
            case IR_FCMP_UGT:
                if (r.lo > k)
                    return ir_const_bool(m, true);
                if (r.never_nan && r.hi <= k)
                    return ir_const_bool(m, false);
                break;
            case IR_FCMP_ULE:
                if (r.hi <= k)
                    return ir_const_bool(m, true);
                if (r.never_nan && r.lo > k)
                    return ir_const_bool(m, false);
                break;
            case IR_FCMP_ULT:
                if (r.hi < k)
                    return ir_const_bool(m, true);
                if (r.never_nan && r.lo >= k)
                    return ir_const_bool(m, false);
                break;
            case IR_FCMP_UEQ:
                if (r.never_nan && (r.hi < k || r.lo > k))
                    return ir_const_bool(m, false);
                break;
            case IR_FCMP_UNE:
                if (r.hi < k || r.lo > k)
                    return ir_const_bool(m, true);
                break;
            default:
                break;
            }
        }
    }
    return IR_NONE;
}

// A known value of an i1 can force a value for one of its component predicates.
// Restrict recursion to AND-true and OR-false: the other two cases cannot force either input.
// This is a local algebraic proof only; never move the instructions which produced the masks.
static bool predicate_fact(const IrModule* m, IrVal known, bool value, IrVal query, bool* result, u32 depth) {
    if (known == query) {
        *result = value;
        return true;
    }
    if (!depth)
        return false;
    if (IrVal nk = negated_operand(m, known))
        return predicate_fact(m, nk, !value, query, result, depth - 1);
    if (IrVal nq = negated_operand(m, query)) {
        bool inner = false;
        if (predicate_fact(m, known, value, nq, &inner, depth - 1)) {
            *result = !inner;
            return true;
        }
    }
    const Inst* a = def_of(m, known);
    const Inst* q = def_of(m, query);
    if (!a)
        return false;
    if (q && a->opcode == q->opcode && (a->opcode == IR_OP_ICMP || a->opcode == IR_OP_FCMP) &&
        inverse_pred((IrPred)a->sub) == (IrPred)q->sub &&
        m->operands.data[a->args] == m->operands.data[q->args] &&
        m->operands.data[a->args + 1] == m->operands.data[q->args + 1]) {
        *result = !value;
        return true;
    }
    if (a->opcode == IR_OP_BINOP && ((a->sub == IR_AND && value) || (a->sub == IR_OR && !value)))
        return predicate_fact(m, m->operands.data[a->args], value, query, result, depth - 1) ||
               predicate_fact(m, m->operands.data[a->args + 1], value, query, result, depth - 1);
    return false;
}

// May replace the arms (select chains on the same condition).
static IrVal simplify_select(IrModule* m, IrVal c, IrVal* t, IrVal* f, bool create) {
    if (is_const(m, c))
        return const_bits(m, c) ? *t : *f;
    // select c, (select c, x, _), y -> select c, x, y; and the same on the false arm.
    for (u32 guard = 0; guard < 8; guard++) {
        const Inst* in = def_of(m, *t);
        bool value;
        if (in && in->opcode == IR_OP_SELECT &&
            predicate_fact(m, c, true, m->operands.data[in->args], &value, 3)) {
            *t = m->operands.data[in->args + (value ? 1 : 2)];
            continue;
        }
        in = def_of(m, *f);
        if (in && in->opcode == IR_OP_SELECT &&
            predicate_fact(m, c, false, m->operands.data[in->args], &value, 3)) {
            *f = m->operands.data[in->args + (value ? 1 : 2)];
            continue;
        }
        break;
    }
    // A masked write inside a wider EXEC region already preserves the old
    // register outside that region: select(c, select(p, x, old), old).
    // Prove this from c's operands only. Looking through p = c & q would
    // expose poison from q on lanes where c was false.
    const Inst* write = def_of(m, *t);
    if (write && write->opcode == IR_OP_SELECT && m->operands[write->args + 2] == *f) {
        IrVal p = m->operands[write->args];
        bool value;
        if (predicate_fact(m, c, false, p, &value, 4) && !value)
            return *t;
    }
    // The condition itself is true in the first arm and false in the second.
    if (*t == c)
        *t = ir_const_bool(m, true);
    if (*f == c)
        *f = ir_const_bool(m, false);
    if (*t == *f)
        return *t;
    // select(x != 0, FirstbitLo(x), B): when only a single bit of x can be set, FirstbitLo(x) is constant.
    if (ir_type(m, *t) == IR_I32) {
        const Inst* ci = def_of(m, resolve(m, c));
        if (ci && ci->opcode == IR_OP_ICMP && (ci->sub == IR_ICMP_NE || ci->sub == IR_ICMP_EQ) &&
            ir_type(m, m->operands[ci->args]) == IR_I32 &&
            is_const(m, m->operands[ci->args + 1]) && const_bits(m, m->operands[ci->args + 1]) == 0) {
            IrVal x = resolve(m, m->operands[ci->args]);
            IrVal* nz_arm = ci->sub == IR_ICMP_NE ? t : f;
            const Inst* fb = def_of(m, resolve(m, *nz_arm));
            if (fb && fb->opcode == IR_OP_DXOP && fb->aux == DXOP_FirstbitLo &&
                resolve(m, m->operands[fb->args + 1]) == x) {
                u32 possible = ~known_bits(m, x, 4).zero;
                if (possible && (possible & (possible - 1u)) == 0) {
                    u32 bit = 0;
                    while (((possible >> bit) & 1u) == 0)
                        bit++;
                    *nz_arm = ir_const_i32(m, bit);
                    if (*t == *f)
                        return *t;
                }
            }
        }
    }
    if (is_undef(m, *t))
        return *f;
    if (is_undef(m, *f))
        return *t;
    if (ir_type(m, *t) == IR_I1 && is_const(m, *t) && is_const(m, *f))
        return const_bits(m, *t) ? c : make_not(m, c, create);
    if (create && ir_type(m, *t) == IR_I1) {
        if (is_const(m, *f) && !const_bits(m, *f))
            return ir_binop(m, IR_AND, c, *t);
        if (is_const(m, *t) && const_bits(m, *t))
            return ir_binop(m, IR_OR, c, *f);
    }
    if (create && ir_type(m, *t) == IR_I32) {
        const Inst* ci = def_of(m, resolve(m, c));
        if (ci && ci->opcode == IR_OP_ICMP) {
            IrVal ca = resolve(m, m->operands.data[ci->args]);
            IrVal cb = resolve(m, m->operands.data[ci->args + 1]);
            IrVal tv = resolve(m, *t), fv = resolve(m, *f);
            if (ir_type(m, ca) == IR_I32) {
                IrVal mm[2] = {ca, cb};
                IrPred p = (IrPred)ci->sub;
                // On the equality side of the test the operands are bit-identical.
                if ((p == IR_ICMP_EQ || p == IR_ICMP_NE) &&
                    ((tv == ca && fv == cb) || (tv == cb && fv == ca)))
                    return p == IR_ICMP_EQ ? fv : tv;
                bool slt = p == IR_ICMP_SLT || p == IR_ICMP_SLE;
                bool sgt = p == IR_ICMP_SGT || p == IR_ICMP_SGE;
                if ((slt && tv == ca && fv == cb) || (sgt && tv == cb && fv == ca))
                    return ir_dxop(m, DXOP_IMin, IR_I32, mm, 2);
                if ((sgt && tv == ca && fv == cb) || (slt && tv == cb && fv == ca))
                    return ir_dxop(m, DXOP_IMax, IR_I32, mm, 2);
                bool lt = p == IR_ICMP_ULT || p == IR_ICMP_ULE;
                bool gt = p == IR_ICMP_UGT || p == IR_ICMP_UGE;
                if ((lt && tv == ca && fv == cb) || (gt && tv == cb && fv == ca))
                    return ir_dxop(m, DXOP_UMin, IR_I32, mm, 2);
                if ((gt && tv == ca && fv == cb) || (lt && tv == cb && fv == ca))
                    return ir_dxop(m, DXOP_UMax, IR_I32, mm, 2);
            }
        }
    }
    return IR_NONE;
}

static bool cast_types_valid(IrCastOp op, IrType from, IrType to) {
    u32 fb = type_bits(from), tb = type_bits(to);
    switch (op) {
    case IR_TRUNC:
        return is_int(from) && is_int(to) && tb < fb;
    case IR_ZEXT:
    case IR_SEXT:
        return is_int(from) && is_int(to) && tb > fb;
    case IR_FPTOUI:
    case IR_FPTOSI:
        return is_float(from) && is_int(to);
    case IR_UITOFP:
    case IR_SITOFP:
        return is_int(from) && is_float(to);
    case IR_FPTRUNC:
        return is_float(from) && is_float(to) && tb < fb;
    case IR_FPEXT:
        return is_float(from) && is_float(to) && tb > fb;
    case IR_BITCAST:
        return fb && fb == tb && from != IR_I1;
    default:
        return false;
    }
}

static bool fold_cast(IrCastOp op, IrType from, IrType to, u64 x, u64* out) {
    switch (op) {
    case IR_TRUNC:
    case IR_ZEXT:
    case IR_BITCAST:
        *out = x & type_mask(to);
        return true;
    case IR_SEXT:
        *out = (u64)sign_extend(x, from) & type_mask(to);
        return true;
    case IR_FPTOUI:
    case IR_FPTOSI: {
        f64 d;
        u32 n = type_bits(to);
        if (!float_value(from, x, &d) || isnan(d) || n < 8)
            return false;
        d = trunc(d);
        // Out of range is poison in LLVM: keep those for the program to decide.
        if (op == IR_FPTOUI) {
            if (d < 0 || d >= ldexp(1.0, (int)n))
                return false;
            *out = (u64)d & type_mask(to);
        } else {
            if (d < -ldexp(1.0, (int)n - 1) || d >= ldexp(1.0, (int)n - 1))
                return false;
            *out = (u64)(s64)d & type_mask(to);
        }
        return true;
    }
    case IR_UITOFP:
    case IR_SITOFP: {
        if (to == IR_F32) {
            f32 f = op == IR_UITOFP ? (f32)x : (f32)sign_extend(x, from);
            u32 b;
            memcpy(&b, &f, 4);
            *out = b;
            return true;
        }
        if (to == IR_F64) {
            f64 d = op == IR_UITOFP ? (f64)x : (f64)sign_extend(x, from);
            memcpy(out, &d, 8);
            return true;
        }
        return false;
    }
    case IR_FPTRUNC:
        if (from == IR_F64 && to == IR_F32) {
            f64 d;
            memcpy(&d, &x, 8);
            f32 f = (f32)d;
            u32 b;
            memcpy(&b, &f, 4);
            *out = b;
            return true;
        }
        return false;
    case IR_FPEXT:
        if (from == IR_F32 && to == IR_F64) {
            u32 b = (u32)x;
            f32 f;
            memcpy(&f, &b, 4);
            f64 d = f;
            memcpy(out, &d, 8);
            return true;
        }
        return false;
    default:
        return false;
    }
}

// trunc v to `to` computed without a trunc instruction: constants, the sources of extensions from `to`, and
// add, sub, mul, and, or, xor and shl by a constant redone in `to` on narrowed operands (their low bits
// depend only on the operands' low bits). Wide address arithmetic whose high half nothing reads becomes
// 32-bit this way. IR_NONE where some operand would need a trunc of its own. With `build` false it only
// checks (and returns 1 for yes), so that nothing is built for a narrowing that fails halfway.
static IrVal narrow_int(IrModule* m, IrVal v, IrType to, u32 depth, bool build) {
    if (is_const(m, v))
        return build ? get_const(m, to, const_bits(m, v) & type_mask(to)) : 1;
    const Inst* in = def_of(m, v);
    if (!in)
        return IR_NONE;
    IrVal x = m->operands.data[in->args];
    if (in->opcode == IR_OP_CAST && (in->sub == IR_ZEXT || in->sub == IR_SEXT) && ir_type(m, x) == to)
        return build ? x : 1;
    if (in->opcode != IR_OP_BINOP || depth >= 3)
        return IR_NONE;
    IrBinOp op = (IrBinOp)in->sub;
    IrVal y = m->operands.data[in->args + 1];
    if (op == IR_SHL && is_const(m, y) && const_bits(m, y) >= type_bits(to))
        return build ? get_const(m, to, 0) : 1; // every bit `to` keeps is shifted out
    if (op == IR_AND && is_const(m, y) && (const_bits(m, y) & type_mask(to)) == 0)
        return build ? get_const(m, to, 0) : 1; // the mask clears every bit `to` keeps
    if (op == IR_SHL) {
        if (!is_const(m, y))
            return IR_NONE;
    } else if (op != IR_ADD && op != IR_SUB && op != IR_MUL && op != IR_AND && op != IR_OR && op != IR_XOR) {
        return IR_NONE;
    }
    // `in` may move while operands are built: everything needed is read above.
    IrVal a = narrow_int(m, x, to, depth + 1, build);
    IrVal b = a ? narrow_int(m, y, to, depth + 1, build) : IR_NONE;
    if (!a || !b)
        return IR_NONE;
    return build ? build_binop(m, op, a, b) : 1;
}

static IrVal build_select(IrModule* m, IrVal c, IrVal t, IrVal f);

static IrVal simplify_cast(IrModule* m, IrCastOp op, IrType to, IrVal v, bool create) {
    IrType from = ir_type(m, v);
    if (op == IR_BITCAST && from == to)
        return v;
    if (is_undef(m, v))
        return ir_undef(m, to);
    u64 r;
    if (is_const(m, v)) {
        if (fold_cast(op, from, to, const_bits(m, v), &r))
            return get_const(m, to, r);
        return IR_NONE;
    }
    const Inst* in = def_of(m, v);
    if (create && op == IR_TRUNC && in && in->opcode == IR_OP_BINOP && narrow_int(m, v, to, 0, false))
        return narrow_int(m, v, to, 0, true);
    if (create && op == IR_BITCAST && in && in->opcode == IR_OP_SELECT) {
        // bitcast(to, select(c, a, b)) -> select(c, bitcast(to, a), bitcast(to, b)) when both arms fold
        // away without creating new casts (eliminates redundant i32<->f32 casts around exec selects).
        IrVal c = m->operands.data[in->args];
        IrVal a = m->operands.data[in->args + 1];
        IrVal b = m->operands.data[in->args + 2];
        IrVal fa = simplify_cast(m, IR_BITCAST, to, a, false);
        IrVal fb = fa ? simplify_cast(m, IR_BITCAST, to, b, false) : IR_NONE;
        if (fa && fb)
            return build_select(m, c, fa, fb);
    }
    if (!in || in->opcode != IR_OP_CAST)
        return IR_NONE;
    IrVal x = m->operands.data[in->args];
    IrType xt = ir_type(m, x);
    IrCastOp inner = (IrCastOp)in->sub;
    if (op == IR_BITCAST && inner == IR_BITCAST) {
        if (xt == to)
            return x;
        return create ? build_cast(m, IR_BITCAST, to, x) : IR_NONE;
    }
    if (op == IR_TRUNC && (inner == IR_ZEXT || inner == IR_SEXT)) {
        if (xt == to)
            return x;
        if (!create)
            return IR_NONE;
        return type_bits(xt) < type_bits(to) ? build_cast(m, inner, to, x) : build_cast(m, IR_TRUNC, to, x);
    }
    if (!create)
        return IR_NONE;
    if ((op == IR_TRUNC && inner == IR_TRUNC) || (op == IR_ZEXT && inner == IR_ZEXT) ||
        (op == IR_SEXT && inner == IR_SEXT))
        return build_cast(m, op, to, x);
    if (op == IR_FPTRUNC && inner == IR_FPEXT && xt == to)
        return x; // widening is exact, so narrowing back restores the value
    return IR_NONE;
}

static IrVal simplify_extract(IrModule* m, IrVal agg, u32 index, IrType field) {
    agg = resolve(m, agg);
    const Value& v = m->values[agg];
    if (v.kind == IR_VALUE_UNDEF)
        return ir_undef(m, field);
    if (v.kind == IR_VALUE_CONST && v.field_count)
        return get_const(m, field, m->operands[(u32)v.bits + index]);
    const Inst* d = def_of(m, agg);
    if (d && d->opcode == IR_OP_DXOP && d->aux == DXOP_WaveActiveBallot) {
        IrVal pred = resolve(m, m->operands[d->args + 1]);
        u32 lane_k = 0;
        if ((is_const(m, pred) && const_bits(m, pred) == 0) || (m->lanes && index * 32u >= m->lanes) ||
            (single_lane_pred(m, pred, &lane_k, 6) && lane_k / 32u != index))
            return get_const(m, field, 0);
    }
    return IR_NONE;
}

// Round to nearest, ties to even, without depending on the host's rounding mode. `x` is finite.
static f32 round_even(f32 x) {
    f32 a = fabsf(x);
    if (a >= 8388608.0f) // 2^23 and above are whole numbers
        return x;
    f32 r = floorf(a);
    f32 fraction = a - r; // exact
    if (fraction > 0.5f || (fraction == 0.5f && fmodf(r, 2.0f) != 0.0f))
        r += 1.0f;
    return copysignf(r, x); // -0.4 and -0.5 round to -0
}

// Float operations of a constant, as DXC's constant folder does them: the roundings (Round_ne, Round_ni,
// Round_pi, Round_z), FAbs, and Frc where it is exact (x >= 0). Not only better code: a desktop compiler
// (seen on NVIDIA) folds Round_ne of a constant as rounding half away from zero (-0.5 to -1, 2.5 to 3),
// while it rounds values computed at run time to even; whatever it can fold to a constant on its own
// still meets that, so the less is left for it to fold, the better. Denormals, infinities and NaNs stay
// with the GPU (its denormal mode decides them).
static IrVal simplify_float_dxop(IrModule* m, u32 opcode, IrVal arg) {
    u32 bits = (u32)const_bits(m, arg);
    u32 exponent = (bits >> 23) & 0xFF;
    if (exponent == 0xFF || (exponent == 0 && (bits & 0x7FFFFF) != 0))
        return IR_NONE;
    f32 x;
    memcpy(&x, &bits, 4);
    f32 r;
    switch (opcode) {
    case DXOP_Round_ne:
        r = round_even(x);
        break;
    case DXOP_Round_ni:
        r = floorf(x);
        break;
    case DXOP_Round_pi:
        r = ceilf(x);
        break;
    case DXOP_Round_z:
        r = truncf(x);
        break;
    case DXOP_FAbs:
        r = fabsf(x);
        break;
    case DXOP_Frc:
        if (x < 0.0f) // x + n may round (to 1.0 for a tiny negative x)
            return IR_NONE;
        r = x - floorf(x); // exact for x >= 0
        break;
    default:
        return IR_NONE;
    }
    memcpy(&bits, &r, 4);
    return get_const(m, IR_F32, bits);
}

// The bit counts of a constant (what DXC's constant folder does with them): Countbits, FirstbitLo (~0 for
// 0), FirstbitHi (the first set bit counted from the top, ~0 for 0) and FirstbitSHi (the same of the bits
// that differ from the sign bit); the float operations above; and, with fast math, FMad/Fma with a zero
// factor. `args` follow the opcode.
// Returns true if `v` is `(bitcast f32->i32 f) & 0x7FFFFFFF` or `0x7F800000` (or `UMax` of that),
// and computes sound unsigned bit bounds `[min_bits, max_bits]` for `|f|` when `f` is proven finite.
static bool f32_abs_bits_range(const F32Range& r, u32* min_bits, u32* max_bits) {
    if (!f32_range_is_finite(r))
        return false;
    double hi_abs = fmax(fabs(r.lo), fabs(r.hi));
    float mf = (float)hi_abs;
    if (!isfinite(mf))
        return false;
    u32 max_b;
    memcpy(&max_b, &mf, 4);
    if ((double)mf < hi_abs)
        max_b++; // float rounding went down: +1 ULP rounds up soundly
    u32 min_b = 0;
    if (r.lo >= k_f32_min_normal) {
        float lf = (float)r.lo;
        memcpy(&min_b, &lf, 4);
        if ((double)lf > r.lo && min_b > 0)
            min_b--;
    } else if (r.hi <= -k_f32_min_normal) {
        float lf = (float)(-r.hi);
        memcpy(&min_b, &lf, 4);
        if ((double)lf > -r.hi && min_b > 0)
            min_b--;
    }
    *min_bits = min_b;
    *max_bits = max_b;
    return true;
}

static bool f32_abs_bits_of(const IrModule* m, IrVal v, u32* min_bits, u32* max_bits, IrVal* out_f = nullptr) {
    v = resolve(m, v);
    const Inst* in = def_of(m, v);
    if (!in)
        return false;
    if (in->opcode == IR_OP_CAST && in->sub == IR_BITCAST) {
        IrVal fv = resolve(m, m->operands.data[in->args]);
        if (ir_type(m, fv) == IR_F32) {
            F32Range r = ir_f32_range(m, fv, 8);
            if (r.nonneg && f32_abs_bits_range(r, min_bits, max_bits)) {
                if (out_f)
                    *out_f = fv;
                return true;
            }
        }
    }
    if (in->opcode == IR_OP_BINOP && in->sub == IR_AND) {
        IrVal lhs = resolve(m, m->operands.data[in->args]);
        IrVal rhs = resolve(m, m->operands.data[in->args + 1]);
        if (is_const(m, rhs)) {
            u64 mask = const_bits(m, rhs);
            if (mask == 0x7FFFFFFFull || mask == 0x7F800000ull) {
                const Inst* bc = def_of(m, lhs);
                if (bc && bc->opcode == IR_OP_CAST && bc->sub == IR_BITCAST) {
                    IrVal fv = resolve(m, m->operands.data[bc->args]);
                    if (ir_type(m, fv) == IR_F32) {
                        F32Range r = ir_f32_range(m, fv, 8);
                        if (!f32_abs_bits_range(r, min_bits, max_bits))
                            return false;
                        if (mask == 0x7F800000ull) {
                            *min_bits &= 0x7F800000u;
                            *max_bits &= 0x7F800000u;
                        }
                        if (out_f)
                            *out_f = fv;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

static bool is_f16_rne_add_pattern(const IrModule* m, IrVal r_val, IrVal* out_a, IrVal* out_e) {
    // Matches ti_f16_bits(..., false):
    //   r = add(add(sub(bitcast(fadd(bitcast(a), bitcast(add(e, 0x06800000)))), e), lshr(e, 13)), 0xF97E3C00)
    const Inst* outer = def_of(m, resolve(m, r_val));
    if (!outer || outer->opcode != IR_OP_BINOP || outer->sub != IR_ADD)
        return false;
    IrVal o0 = resolve(m, m->operands.data[outer->args]);
    IrVal o1 = resolve(m, m->operands.data[outer->args + 1]);
    if (!is_const(m, o1) || (u32)const_bits(m, o1) != 0xF97E3C00u)
        return false;
    const Inst* mid = def_of(m, o0);
    if (!mid || mid->opcode != IR_OP_BINOP || mid->sub != IR_ADD)
        return false;
    IrVal m0 = resolve(m, m->operands.data[mid->args]);
    IrVal m1 = resolve(m, m->operands.data[mid->args + 1]);
    const Inst* shr = nullptr;
    IrVal sub_v = IR_NONE;
    for (int side = 0; side < 2; side++) {
        IrVal c_shr = side ? m0 : m1;
        IrVal c_sub = side ? m1 : m0;
        const Inst* d = def_of(m, c_shr);
        if (d && d->opcode == IR_OP_BINOP && d->sub == IR_LSHR &&
            is_const(m, m->operands.data[d->args + 1]) && const_bits(m, m->operands.data[d->args + 1]) == 13) {
            shr = d;
            sub_v = c_sub;
            break;
        }
    }
    if (!shr)
        return false;
    IrVal e_val = resolve(m, m->operands.data[shr->args]);
    const Inst* sub_in = def_of(m, sub_v);
    if (!sub_in || sub_in->opcode != IR_OP_BINOP || sub_in->sub != IR_SUB)
        return false;
    if (resolve(m, m->operands.data[sub_in->args + 1]) != e_val)
        return false;
    const Inst* sum_bc = def_of(m, resolve(m, m->operands.data[sub_in->args]));
    if (!sum_bc || sum_bc->opcode != IR_OP_CAST || sum_bc->sub != IR_BITCAST)
        return false;
    const Inst* fadd_in = def_of(m, resolve(m, m->operands.data[sum_bc->args]));
    if (!fadd_in || fadd_in->opcode != IR_OP_BINOP || fadd_in->sub != IR_FADD)
        return false;
    IrVal fa0 = resolve(m, m->operands.data[fadd_in->args]);
    IrVal fa1 = resolve(m, m->operands.data[fadd_in->args + 1]);
    for (int side = 0; side < 2; side++) {
        const Inst* a_bc = def_of(m, side ? fa1 : fa0);
        const Inst* p_bc = def_of(m, side ? fa0 : fa1);
        if (!a_bc || a_bc->opcode != IR_OP_CAST || a_bc->sub != IR_BITCAST ||
            !p_bc || p_bc->opcode != IR_OP_CAST || p_bc->sub != IR_BITCAST)
            continue;
        IrVal p_i = resolve(m, m->operands.data[p_bc->args]);
        const Inst* p_add = def_of(m, p_i);
        if (p_add && p_add->opcode == IR_OP_BINOP && p_add->sub == IR_ADD &&
            resolve(m, m->operands.data[p_add->args]) == e_val &&
            is_const(m, m->operands.data[p_add->args + 1]) &&
            (u32)const_bits(m, m->operands.data[p_add->args + 1]) == 0x06800000u) {
            *out_a = resolve(m, m->operands.data[a_bc->args]);
            *out_e = e_val;
            return true;
        }
    }
    return false;
}

static IrVal simplify_dxop(IrModule* m, u32 opcode, IrType overload, const IrVal* args, u32 count,
                           bool create) {
    // Exact constant folding for LegacyF16ToF32: normals, +-0, and +-Inf. Leave subnormals and NaNs
    // to the GPU so host/device denormal mode and NaN payload behavior remain exact.
    if (opcode == DXOP_LegacyF16ToF32 && count == 1 && is_const(m, args[0])) {
        u32 h = (u32)const_bits(m, args[0]) & 0xFFFFu;
        u32 exp = (h >> 10) & 0x1Fu;
        u32 mant = h & 0x3FFu;
        u32 sign = (h & 0x8000u) << 16;
        if (exp > 0 && exp < 31)
            return get_const(m, IR_F32, sign | ((exp + 112u) << 23) | (mant << 13));
        if (exp == 0 && mant == 0)
            return get_const(m, IR_F32, sign);
        if (exp == 31 && mant == 0)
            return get_const(m, IR_F32, sign | 0x7F800000u);
        return IR_NONE;
    }
    if ((opcode == DXOP_FMad || opcode == DXOP_Fma) && count == 3 && m->fast_math &&
        (overload == IR_F32 || overload == IR_F64)) {
        // Fast math: a product with a zero factor is zero (no NaNs or infinities, no signed zeros).
        u64 sign = overload == IR_F32 ? 0x80000000ull : 0x8000000000000000ull;
        for (u32 i = 0; i < 2; i++)
            if (is_const(m, args[i]) && (const_bits(m, args[i]) & ~sign) == 0)
                return args[2];
        return IR_NONE;
    }
    if (count == 2 && overload == IR_F32 && (opcode == DXOP_FMin || opcode == DXOP_FMax)) {
        if (args[0] == args[1] && (ir_f32_props(m, args[0]) & IR_F32_NEVER_NAN))
            return args[0];
        return IR_NONE;
    }
    if (count == 2 && overload == IR_I32 &&
        (opcode == DXOP_UMin || opcode == DXOP_UMax || opcode == DXOP_IMin || opcode == DXOP_IMax)) {
        IrVal a = resolve(m, args[0]), b = resolve(m, args[1]);
        if (a == b)
            return a;
        if (is_const(m, a) && is_const(m, b)) {
            u32 ua = (u32)const_bits(m, a), ub = (u32)const_bits(m, b);
            u32 r = 0;
            if (opcode == DXOP_UMin)
                r = ua < ub ? ua : ub;
            else if (opcode == DXOP_UMax)
                r = ua > ub ? ua : ub;
            else if (opcode == DXOP_IMin)
                r = (s32)ua < (s32)ub ? ua : ub;
            else
                r = (s32)ua > (s32)ub ? ua : ub;
            return get_const(m, IR_I32, r);
        }
        if (opcode == DXOP_UMin || opcode == DXOP_UMax) {
            for (u32 side = 0; side < 2; side++) {
                IrVal k_val = side == 0 ? b : a;
                IrVal other = side == 0 ? a : b;
                if (!is_const(m, k_val))
                    continue;
                u32 k = (u32)const_bits(m, k_val);
                if (opcode == DXOP_UMin) {
                    if (k == 0)
                        return k_val;
                    if (k == 0xFFFFFFFFu)
                        return other;
                    u64 lo, hi;
                    if (value_range(m, other, &lo, &hi, 0)) {
                        if (hi <= k)
                            return other;
                        if (lo >= k)
                            return k_val;
                    }
                    u32 fmin_b, fmax_b;
                    if (f32_abs_bits_of(m, other, &fmin_b, &fmax_b)) {
                        if (fmax_b <= k)
                            return other;
                        if (fmin_b >= k)
                            return k_val;
                    }
                    // UMin(UMax(x, lo_k), hi_k) where x is a finite float's exponent bits.
                    const Inst* od = def_of(m, other);
                    if (od && od->opcode == IR_OP_DXOP && od->aux == DXOP_UMax && od->overload == IR_I32 &&
                        od->arg_count == 3) {
                        IrVal u0 = resolve(m, m->operands.data[od->args + 1]);
                        IrVal u1 = resolve(m, m->operands.data[od->args + 2]);
                        if (is_const(m, u1) && const_bits(m, u1) <= k &&
                            f32_abs_bits_of(m, u0, &fmin_b, &fmax_b) && fmax_b <= k)
                            return other;
                    }
                    // ti_f16_bits overflow clamp / normal-range integer RNE rewrite.
                    if (k == 0x7C00u) {
                        IrVal a_val = IR_NONE, e_val = IR_NONE;
                        if (is_f16_rne_add_pattern(m, other, &a_val, &e_val) &&
                            f32_abs_bits_of(m, a_val, &fmin_b, &fmax_b) && fmax_b < 0x477FF000u) {
                            if (create && fmin_b >= 0x38800000u) {
                                IrVal odd = build_binop(m, IR_AND,
                                                        build_binop(m, IR_LSHR, a_val, ir_const_i32(m, 13)),
                                                        ir_const_i32(m, 1));
                                IrVal rounded = build_binop(m, IR_ADD,
                                                            build_binop(m, IR_ADD, a_val,
                                                                        ir_const_i32(m, 0xC8000FFFu)),
                                                            odd);
                                return build_binop(m, IR_LSHR, rounded, ir_const_i32(m, 13));
                            }
                            return other;
                        }
                    }
                } else {
                    if (k == 0)
                        return other;
                    if (k == 0xFFFFFFFFu)
                        return k_val;
                    u64 lo, hi;
                    if (value_range(m, other, &lo, &hi, 0)) {
                        if (lo >= k)
                            return other;
                        if (hi <= k)
                            return k_val;
                    }
                    u32 fmin_b, fmax_b;
                    if (f32_abs_bits_of(m, other, &fmin_b, &fmax_b)) {
                        if (fmin_b >= k)
                            return other;
                        if (fmax_b <= k)
                            return k_val;
                    }
                }
            }
        }
        return IR_NONE;
    }
    if (count != 1 || !is_const(m, args[0]))
        return IR_NONE;
    if (overload == IR_F32)
        return simplify_float_dxop(m, opcode, args[0]);
    if (overload != IR_I32)
        return IR_NONE;
    u32 v = (u32)const_bits(m, args[0]);
    u32 r = 0;
    switch (opcode) {
    case DXOP_Countbits:
        for (u32 b = v; b; b &= b - 1)
            r++;
        break;
    case DXOP_FirstbitLo:
        r = ~0u;
        for (u32 i = 0; i < 32 && r == ~0u; i++)
            if (v & (1u << i))
                r = i;
        break;
    case DXOP_FirstbitSHi: // FirstbitHi of the bits that differ from the sign
        v = (v & 0x80000000u) ? ~v : v;
        [[fallthrough]];
    case DXOP_FirstbitHi:
        r = ~0u;
        for (u32 i = 0; i < 32 && r == ~0u; i++)
            if (v & (0x80000000u >> i))
                r = i;
        break;
    default:
        return IR_NONE;
    }
    return get_const(m, IR_I32, r);
}

// --- builders
// -----------------------------------------------------------------------------------------------

static IrVal bad_operand(IrModule* m, IrType type) {
    return ir_undef(m, type == IR_VOID || type >= IR_TYPE_COUNT ? IR_I32 : type);
}

static bool check_value(IrModule* m, IrVal v, const char* what) {
    if (v == IR_NONE || v >= m->values.count) {
        set_error(m, "%s: operand %u is not a value", what, v);
        return false;
    }
    return true;
}

static IrVal build_binop(IrModule* m, IrBinOp op, IrVal a, IrVal b) {
    IrType t = ir_type(m, a);
    IrVal folded = simplify_binop(m, op, a, b, true);
    if (folded)
        return folded;
    if (is_int(t)) {
        // Canonical forms let numbering find more equal values: constants on the right, other
        // operands of commutative ops ordered by id, and subtraction of a constant as addition.
        if (op == IR_SUB && is_const(m, b)) {
            op = IR_ADD;
            b = get_const(m, t, (0 - const_bits(m, b)));
            folded = simplify_binop(m, op, a, b, true);
            if (folded)
                return folded;
        }
        if (is_commutative(op) && (is_const(m, a) || (!is_const(m, b) && a > b))) {
            IrVal tmp = a;
            a = b;
            b = tmp;
        }
    }
    // Expose an already-available dynamic base without moving a load: (x+c)+y -> (x+y)+c.
    // Probe only for an existing same-block sum. Integer add is modular, including address wrap.
    if (op == IR_ADD && t == IR_I32 && !is_const(m, a) && !is_const(m, b)) {
        const IrVal vs[2] = {a, b};
        for (u32 j = 0; j < 2; ++j) {
            const Inst* child = def_of(m, vs[j]);
            if (!child || child->opcode != IR_OP_BINOP || child->sub != IR_ADD)
                continue;
            IrVal x = m->operands.data[child->args], c = m->operands.data[child->args + 1], y = vs[j ^ 1];
            if (!is_const(m, c) || is_const(m, x))
                continue;
            IrVal terms[2] = {x < y ? x : y, x < y ? y : x};
            if (IrVal base = emit_numbered(m, IR_OP_BINOP, t, IR_ADD, 0, IR_VOID, terms, 2, 0, true))
                return build_binop(m, IR_ADD, base, c);
        }
    }
    IrVal args[2] = {a, b};
    return emit_numbered(m, IR_OP_BINOP, t, op, 0, IR_VOID, args, 2);
}

IrVal ir_binop(IrModule* m, IrBinOp op, IrVal a, IrVal b) {
    if (!check_value(m, a, "binop") || !check_value(m, b, "binop"))
        return bad_operand(m, IR_I32);
    a = resolve_compress(m, a);
    b = resolve_compress(m, b);
    IrType t = ir_type(m, a);
    bool float_op = op >= IR_FADD;
    if (t != ir_type(m, b) || (float_op ? !is_float(t) : !is_int(t))) {
        set_error(m, "binop %u on types %u and %u", op, t, ir_type(m, b));
        return bad_operand(m, t);
    }
    return build_binop(m, op, a, b);
}

static IrVal build_icmp(IrModule* m, IrPred pred, IrVal a, IrVal b) {
    if (is_const(m, a) && !is_const(m, b)) {
        IrVal tmp = a;
        a = b;
        b = tmp;
        pred = swap_pred(pred);
    }
    IrVal folded = simplify_icmp(m, pred, a, b, true);
    if (folded)
        return folded;
    IrVal args[2] = {a, b};
    return emit_numbered(m, IR_OP_ICMP, IR_I1, pred, 0, IR_VOID, args, 2);
}

IrVal ir_icmp(IrModule* m, IrPred pred, IrVal a, IrVal b) {
    if (!check_value(m, a, "icmp") || !check_value(m, b, "icmp"))
        return bad_operand(m, IR_I1);
    a = resolve_compress(m, a);
    b = resolve_compress(m, b);
    IrType t = ir_type(m, a);
    if (t != ir_type(m, b) || !is_int(t) || pred < IR_ICMP_EQ || pred > IR_ICMP_SLE) {
        set_error(m, "icmp %u on types %u and %u", pred, t, ir_type(m, b));
        return bad_operand(m, IR_I1);
    }
    return build_icmp(m, pred, a, b);
}

IrVal ir_fcmp(IrModule* m, IrPred pred, IrVal a, IrVal b) {
    if (!check_value(m, a, "fcmp") || !check_value(m, b, "fcmp"))
        return bad_operand(m, IR_I1);
    a = resolve_compress(m, a);
    b = resolve_compress(m, b);
    IrType t = ir_type(m, a);
    if (t != ir_type(m, b) || !is_float(t) || pred > IR_FCMP_TRUE) {
        set_error(m, "fcmp %u on types %u and %u", pred, t, ir_type(m, b));
        return bad_operand(m, IR_I1);
    }
    if (is_const(m, a) && !is_const(m, b)) {
        IrVal tmp = a;
        a = b;
        b = tmp;
        pred = swap_pred(pred);
    }
    IrVal folded = simplify_fcmp(m, pred, a, b);
    if (folded)
        return folded;
    IrVal args[2] = {a, b};
    return emit_numbered(m, IR_OP_FCMP, IR_I1, pred, 0, IR_VOID, args, 2);
}

static IrVal build_select(IrModule* m, IrVal c, IrVal t, IrVal f) {
    IrVal folded = simplify_select(m, c, &t, &f, true);
    if (folded)
        return folded;
    IrVal inner = negated_operand(m, c);
    if (inner) {
        // select (not c), x, y -> select c, y, x
        c = inner;
        IrVal tmp = t;
        t = f;
        f = tmp;
        folded = simplify_select(m, c, &t, &f, true);
        if (folded)
            return folded;
    }
    IrVal args[3] = {c, t, f};
    return emit_numbered(m, IR_OP_SELECT, ir_type(m, t), 0, 0, IR_VOID, args, 3);
}

static IrVal simplify_under_rec(IrModule* m, IrVal v, IrVal fact, bool val, u32 depth) {
    v = resolve(m, v);
    if (ir_type(m, v) != IR_I1 || is_const(m, v))
        return v;
    bool known = false;
    if (predicate_fact(m, fact, val, v, &known, 4))
        return ir_const_bool(m, known);
    if (!depth)
        return v;
    u64 ev = 0;
    if (eval_under_cond(m, v, fact, val, depth < 4 ? depth : 4, &ev))
        return ir_const_bool(m, ev != 0);
    const Inst* in = def_of(m, v);
    if (!in)
        return v;
    const IrVal* args = m->operands.data + in->args;
    if (in->opcode == IR_OP_BINOP && (in->sub == IR_AND || in->sub == IR_OR || in->sub == IR_XOR)) {
        IrVal a0 = args[0], a1 = args[1];
        IrBinOp op = (IrBinOp)in->sub;
        IrVal s0 = simplify_under_rec(m, a0, fact, val, depth - 1);
        if (op == IR_AND && is_const(m, s0) && !const_bits(m, s0))
            return s0;
        if (op == IR_OR && is_const(m, s0) && const_bits(m, s0))
            return s0;
        IrVal s1 = simplify_under_rec(m, a1, fact, val, depth - 1);
        if (s0 == resolve(m, a0) && s1 == resolve(m, a1))
            return v;
        return ir_binop(m, op, s0, s1);
    }
    if (in->opcode == IR_OP_SELECT) {
        IrVal sc0 = args[0], st0 = args[1], sf0 = args[2];
        IrVal sc = simplify_under_rec(m, sc0, fact, val, depth - 1);
        if (is_const(m, sc))
            return simplify_under_rec(m, const_bits(m, sc) ? st0 : sf0, fact, val, depth - 1);
        IrVal st = simplify_under_rec(m, st0, fact, val, depth - 1);
        IrVal sf = simplify_under_rec(m, sf0, fact, val, depth - 1);
        if (sc == resolve(m, sc0) && st == resolve(m, st0) && sf == resolve(m, sf0))
            return v;
        return ir_select(m, sc, st, sf);
    }
    return v;
}

IrVal ir_simplify_under(IrModule* m, IrVal v, IrVal fact, bool val) {
    v = resolve_compress(m, v);
    fact = resolve_compress(m, fact);
    if (ir_type(m, v) != IR_I1 || ir_type(m, fact) != IR_I1 || is_const(m, fact))
        return v;
    return simplify_under_rec(m, v, fact, val, 6);
}

IrVal ir_select(IrModule* m, IrVal cond, IrVal if_true, IrVal if_false) {
    if (!check_value(m, cond, "select") || !check_value(m, if_true, "select") ||
        !check_value(m, if_false, "select"))
        return bad_operand(m, IR_I32);
    cond = resolve_compress(m, cond);
    if_true = resolve_compress(m, if_true);
    if_false = resolve_compress(m, if_false);
    IrType t = ir_type(m, if_true);
    if (ir_type(m, cond) != IR_I1 || t != ir_type(m, if_false)) {
        set_error(m, "select of types %u ? %u : %u", ir_type(m, cond), t, ir_type(m, if_false));
        return bad_operand(m, t);
    }
    return build_select(m, cond, if_true, if_false);
}

static IrVal build_cast(IrModule* m, IrCastOp op, IrType to, IrVal v) {
    IrVal folded = simplify_cast(m, op, to, v, true);
    if (folded)
        return folded;
    return emit_numbered(m, IR_OP_CAST, to, op, 0, IR_VOID, &v, 1);
}

IrVal ir_cast(IrModule* m, IrCastOp op, IrType to, IrVal v) {
    if (!check_value(m, v, "cast"))
        return bad_operand(m, to);
    v = resolve_compress(m, v);
    if (!cast_types_valid(op, ir_type(m, v), to)) {
        set_error(m, "cast %u from type %u to %u", op, ir_type(m, v), to);
        return bad_operand(m, to);
    }
    return build_cast(m, op, to, v);
}

IrVal ir_extract(IrModule* m, IrVal aggregate, u32 index) {
    if (!check_value(m, aggregate, "extract"))
        return bad_operand(m, IR_I32);
    aggregate = resolve_compress(m, aggregate);
    IrType fields[8];
    u32 n = aggregate_fields(ir_type(m, aggregate), fields);
    if (index >= n) {
        set_error(m, "extract %u from type %u", index, ir_type(m, aggregate));
        return bad_operand(m, IR_I32);
    }
    IrVal folded = simplify_extract(m, aggregate, index, fields[index]);
    if (folded)
        return folded;
    return emit_numbered(m, IR_OP_EXTRACT, fields[index], 0, index, IR_VOID, &aggregate, 1);
}

static IrVal build_dxop(IrModule* m, u32 opcode, IrType overload, const IrVal* args, u32 count, u8 flags) {
    const DxilOpInfo* op = dxil_op_info(opcode);
    if (!op) {
        set_error(m, "dx.op %u is not in the op table", opcode);
        return IR_NONE;
    }
    if ((flags & INST_INVARIANT) && dxil_op_ir_attr(op) != IR_OP_READONLY) {
        set_error(m, "dx.op %s read as invariant memory, but it does not read memory", op->name);
        return IR_NONE;
    }
    if (overload == IR_VOID && !dxil_op_allows(op, IR_VOID))
        overload = dxil_op_default_overload(op);
    IrType result = dxil_op_result_type(op, overload);
    if (!dxil_op_allows(op, overload) || result >= IR_TYPE_COUNT) {
        set_error(m, "dx.op %s with overload %u", op->name, overload);
        return IR_NONE;
    }
    // The opcode and up to 23 arguments: the longest signature (SampleCmpGrad) has 17.
    IrVal all[24];
    u32 params = dxil_op_param_count(op);
    if (count != params || count + 1 > ARRAY_COUNT(all)) {
        set_error(m, "dx.op %s with %u arguments (takes %u)", op->name, count, params);
        return result == IR_VOID ? IR_NONE : ir_undef(m, result);
    }
    all[0] = ir_const_i32(m, opcode);
    for (u32 i = 0; i < count; i++) {
        if (!check_value(m, args[i], op->name))
            return result == IR_VOID ? IR_NONE : ir_undef(m, result);
        IrVal v = resolve_compress(m, args[i]);
        IrType want = dxil_op_param_type(op, i, overload);
        IrType have = ir_type(m, v);
        if (have != want && is_int(want) && is_int(have) && (is_const(m, v) || is_undef(m, v)))
            v = is_const(m, v) ? get_const(m, want, const_bits(m, v)) : ir_undef(m, want);
        if (ir_type(m, v) != want) {
            set_error(m, "dx.op %s argument %u has type %u, wants %u", op->name, i, ir_type(m, v), want);
            return result == IR_VOID ? IR_NONE : ir_undef(m, result);
        }
        all[i + 1] = v;
    }
    // f16tof32 consumes only bits 0..15. Look through packed VGPR writes without
    // changing the stored register or converting through a different FP format.
    if (opcode == DXOP_LegacyF16ToF32) {
        for (u32 n = 0; n < 4; ++n) {
            const Inst* pack = def_of(m, all[1]);
            if (!pack || pack->opcode != IR_OP_BINOP)
                break;
            IrVal lo = m->operands[pack->args], hi = m->operands[pack->args + 1];
            if (pack->sub == IR_AND && is_const(m, hi) && (const_bits(m, hi) & 0xffff) == 0xffff)
                all[1] = lo;
            else if (pack->sub == IR_OR || pack->sub == IR_XOR || pack->sub == IR_ADD) {
                if ((known_bits(m, hi, 3).zero & 0xffff) == 0xffff)
                    all[1] = lo;
                else if ((known_bits(m, lo, 3).zero & 0xffff) == 0xffff)
                    all[1] = hi;
                else
                    break;
            } else
                break;
        }
    }
    IrVal folded = simplify_dxop(m, opcode, overload, all + 1, count, true);
    if (folded)
        return folded;
    return emit_numbered(m, IR_OP_DXOP, result, 0, opcode, overload, all, count + 1, flags);
}

IrVal ir_dxop(IrModule* m, u32 opcode, IrType overload, const IrVal* args, u32 count) {
    return build_dxop(m, opcode, overload, args, count, 0);
}

IrVal ir_dxop_invariant(IrModule* m, u32 opcode, IrType overload, const IrVal* args, u32 count) {
    return build_dxop(m, opcode, overload, args, count, INST_INVARIANT);
}

IrArray ir_array(IrModule* m, IrArrayKind kind, u32 elements) {
    if (kind == IR_ARRAY_CONSTANT) {
        set_error(m, "constant arrays are made by ir_array_constant");
        kind = IR_ARRAY_LOCAL;
    }
    ArrayInfo info = {kind, elements, 0};
    m->arrays.push(info);
    return m->arrays.count - 1;
}

IrArray ir_array_constant(IrModule* m, const u32* values, u32 elements) {
    ArrayInfo info = {IR_ARRAY_CONSTANT, elements, m->array_data.count};
    u32* dst = m->array_data.grow(elements);
    for (u32 i = 0; i < elements; i++)
        dst[i] = values[i];
    m->arrays.push(info);
    return m->arrays.count - 1;
}

static bool check_array(IrModule* m, IrArray a, IrVal index, const char* what) {
    if (a >= m->arrays.count) {
        set_error(m, "%s of unknown array %u", what, a);
        return false;
    }
    if (!check_value(m, index, what))
        return false;
    if (ir_type(m, resolve(m, index)) != IR_I32) {
        set_error(m, "%s with an index of type %u", what, ir_type(m, index));
        return false;
    }
    return true;
}

static bool check_i32(IrModule* m, IrVal v, const char* what) {
    if (!check_value(m, v, what))
        return false;
    if (ir_type(m, v) != IR_I32) {
        set_error(m, "%s of a value of type %u", what, ir_type(m, v));
        return false;
    }
    return true;
}

IrVal ir_load(IrModule* m, IrArray array, IrVal index) {
    if (!check_array(m, array, index, "load"))
        return bad_operand(m, IR_I32);
    IrVal i = resolve_compress(m, index);
    const ArrayInfo& info = m->arrays[array];
    if (info.kind != IR_ARRAY_CONSTANT)
        return emit_numbered(m, IR_OP_LOAD, IR_I32, 0, array, IR_VOID, &i, 1);
    // Constant data: a known element is its value, others are read like pure values.
    if (is_const(m, i) && const_bits(m, i) < info.elements)
        return get_const(m, IR_I32, m->array_data[info.data + (u32)const_bits(m, i)]);
    return emit_numbered(m, IR_OP_LOAD, IR_I32, 0, array, IR_VOID, &i, 1, INST_INVARIANT);
}

// Writes to constant arrays are building errors.
static bool check_writable(IrModule* m, IrArray array, const char* what) {
    if (array < m->arrays.count && m->arrays[array].kind == IR_ARRAY_CONSTANT) {
        set_error(m, "%s to constant array %u", what, array);
        return false;
    }
    return true;
}

void ir_store(IrModule* m, IrArray array, IrVal index, IrVal value) {
    if (!check_array(m, array, index, "store") || !check_i32(m, value, "store") ||
        !check_writable(m, array, "store"))
        return;
    IrVal args[2] = {resolve_compress(m, index), resolve_compress(m, value)};
    emit_numbered(m, IR_OP_STORE, IR_VOID, 0, array, IR_VOID, args, 2);
}

IrVal ir_atomic(IrModule* m, IrAtomicOp op, IrArray array, IrVal index, IrVal value) {
    if (!check_array(m, array, index, "atomic") || !check_i32(m, value, "atomic") ||
        !check_writable(m, array, "atomic"))
        return bad_operand(m, IR_I32);
    IrVal args[2] = {resolve_compress(m, index), resolve_compress(m, value)};
    return emit_numbered(m, IR_OP_ATOMIC, IR_I32, op, array, IR_VOID, args, 2);
}

IrVal ir_cmpxchg(IrModule* m, IrArray array, IrVal index, IrVal compare, IrVal value) {
    if (!check_array(m, array, index, "cmpxchg") || !check_i32(m, compare, "cmpxchg") ||
        !check_i32(m, value, "cmpxchg") || !check_writable(m, array, "cmpxchg"))
        return bad_operand(m, IR_I32);
    IrVal args[3] = {resolve_compress(m, index), resolve_compress(m, compare), resolve_compress(m, value)};
    return emit_numbered(m, IR_OP_CMPXCHG, IR_I32, 0, array, IR_VOID, args, 3);
}

// --- terminators
// --------------------------------------------------------------------------------------------

static void emit_terminator(IrModule* m, IrOpcode op, const IrVal* args, u32 arg_count,
                            const IrBlock* targets, u32 target_count, const u32* cases) {
    if (!can_emit(m))
        return;
    u32 index = new_inst(m, op, IR_VOID, 0, 0, args, arg_count);
    Inst& in = m->insts[index];
    in.blocks = m->operands.count;
    in.block_count = target_count;
    u32* dst = m->operands.grow(target_count);
    for (u32 i = 0; i < target_count; i++)
        dst[i] = targets[i];
    if (cases) {
        m->insts[index].cases = m->operands.count;
        dst = m->operands.grow(target_count - 1);
        for (u32 i = 0; i + 1 < target_count; i++)
            dst[i] = cases[i];
    }
    place_inst(m, index);
    IrBlock from = m->current;
    m->blocks[from].terminated = true;
    for (u32 i = 0; i < target_count; i++)
        add_edge(m, from, targets[i]);
}

void ir_br(IrModule* m, IrBlock target) {
    emit_terminator(m, IR_OP_BR, nullptr, 0, &target, 1, nullptr);
}

void ir_cbr(IrModule* m, IrVal cond, IrBlock if_true, IrBlock if_false) {
    if (!check_value(m, cond, "cbr"))
        return;
    cond = resolve_compress(m, cond);
    if (ir_type(m, cond) != IR_I1) {
        set_error(m, "cbr on a value of type %u", ir_type(m, cond));
        return;
    }
    // Known conditions and equal targets are plain branches: the dead edge never reaches SSA.
    if (is_const(m, cond) || if_true == if_false) {
        ir_br(m, is_const(m, cond) && !const_bits(m, cond) ? if_false : if_true);
        return;
    }
    IrVal inner = negated_operand(m, cond);
    if (inner) {
        IrBlock tmp = if_true;
        if_true = if_false;
        if_false = tmp;
        cond = inner;
    }
    IrBlock targets[2] = {if_true, if_false};
    emit_terminator(m, IR_OP_CBR, &cond, 1, targets, 2, nullptr);
}

// Successor zero is the default. Match case bits at the selector's width.
static u32 switch_edge(IrType type, u64 value, const u32* cases, u32 count) {
    u64 mask = type_mask(type);
    for (u32 i = 0; i < count; i++)
        if ((cases[i] & mask) == value)
            return i + 1;
    return 0;
}

void ir_switch(IrModule* m, IrVal value, IrBlock fallback, const u32* cases, const IrBlock* targets,
               u32 count) {
    if (!check_value(m, value, "switch"))
        return;
    value = resolve_compress(m, value);
    if (!is_int(ir_type(m, value))) {
        set_error(m, "switch on a value of type %u", ir_type(m, value));
        return;
    }
    if (is_const(m, value)) {
        u32 edge = switch_edge(ir_type(m, value), const_bits(m, value), cases, count);
        ir_br(m, edge ? targets[edge - 1] : fallback);
        return;
    }
    // The successor list starts with the fallback. `work` is free scratch while building (only the
    // passes use it), and emit_terminator does not touch it.
    Array<IrBlock>& all = m->work;
    all.clear();
    all.push(fallback);
    for (u32 i = 0; i < count; i++)
        all.push(targets[i]);
    emit_terminator(m, IR_OP_SWITCH, &value, 1, all.data, count + 1, cases);
}

void ir_ret(IrModule* m) {
    emit_terminator(m, IR_OP_RET, nullptr, 0, nullptr, 0, nullptr);
}

// --- SSA construction
// -----------------------------------------------------------------------------------------

IrVar ir_var(IrModule* m, IrType type) {
    Var v = {type, IR_NO_BLOCK, IR_NONE, IR_NONE};
    m->vars.push(v);
    return m->vars.count - 1;
}

static IrVal get_def(const IrModule* m, IrVar var, IrBlock block) {
    const Var& v = m->vars.data[var];
    if (v.last_block == block)
        return v.last_value;
    return defs_get(m->defs, def_key(var, block));
}

static void write_def(IrModule* m, IrVar var, IrBlock block, IrVal value) {
    Var& v = m->vars[var];
    if (v.last_block != block) {
        if (v.last_block != IR_NO_BLOCK)
            defs_put(m->defs, def_key(var, v.last_block), v.last_value);
        v.last_block = block;
    }
    v.last_value = value;
}

static u32 new_phi(IrModule* m, IrBlock block, IrType type) {
    u32 index = m->insts.count;
    Inst* in = m->insts.grow(1);
    memset(in, 0, sizeof *in);
    in->opcode = IR_OP_PHI;
    in->type = type;
    in->block = block;
    in->value = new_value(m, IR_VALUE_INST, type, 0, index);
    m->blocks[block].phis.push(index);
    return index;
}

// Gives the phi its operand list (one per predecessor edge) once the block is sealed.
static void size_phi(IrModule* m, u32 phi) {
    const Block& b = m->blocks[m->insts[phi].block];
    u32 args = m->operands.count;
    u32* dst = m->operands.grow(b.pred_count);
    for (u32 i = 0; i < b.pred_count; i++)
        dst[i] = IR_NONE;
    Inst& in = m->insts[phi];
    in.args = args;
    in.arg_count = b.pred_count;
    in.blocks = b.preds;
    in.block_count = b.pred_count;
    in.flags &= (u8)~INST_INCOMPLETE;
}

static void remove_phi_from_block(IrModule* m, u32 phi) {
    Array<u32>& phis = m->blocks[m->insts[phi].block].phis;
    for (u32 i = 0; i < phis.count; i++) {
        if (phis[i] == phi) {
            memmove(phis.data + i, phis.data + i + 1, (usize)(phis.count - i - 1) * sizeof(u32));
            phis.count--;
            break;
        }
    }
}

// A phi whose operands are all one value (or itself) is that value (Braun et al., section 3.1). Users of a
// removed phi that become trivial in turn are caught by ir_optimize's phi pass, which saves use lists.
static IrVal try_remove_trivial_phi(IrModule* m, u32 phi) {
    Inst& in = m->insts[phi];
    IrVal self = in.value;
    IrVal same = IR_NONE;
    for (u32 i = 0; i < in.arg_count; i++) {
        IrVal op = resolve_compress(m, m->operands[in.args + i]);
        m->operands[in.args + i] = op;
        if (op == same || op == self)
            continue;
        if (same != IR_NONE)
            return self;
        same = op;
    }
    if (same == IR_NONE)
        same = ir_undef(m, in.type); // unreachable, or the variable was never written
    forward_value(m, self, same);
    m->insts[phi].flags |= INST_DEAD;
    remove_phi_from_block(m, phi);
    return same;
}

// Braun et al.'s readVariableRecursive without recursion: a program's blocks can nest and chain thousands
// deep, and a worker's stack is 1 MiB. The walk climbs single-predecessor chains in a loop and keeps a
// frame per phi whose operands it is reading; every block it passes gets the value as its definition, as
// the recursive version does on the way back.
static IrVal read_var(IrModule* m, IrVar var, IrBlock block) {
    IrVal v = get_def(m, var, block);
    if (v)
        return resolve_compress(m, v);
    IrType type = m->vars[var].type;
    u32 frame_base = m->read_frames.count;
    IrBlock b = block;
    for (;;) {
        // Climb to a block that has a definition or decides the value; the blocks passed form the chain.
        u32 chain_begin = m->read_chain.count;
        // `v` already holds the lookup for `b`. Only probe again after moving to a predecessor.
        for (;; v = get_def(m, var, b)) {
            if (v) {
                v = resolve_compress(m, v);
                break;
            }
            const Block& blk = m->blocks[b];
            if (!blk.sealed) {
                // More predecessors may come: an incomplete phi, completed by ir_seal.
                u32 phi = new_phi(m, b, type);
                m->insts[phi].flags |= INST_INCOMPLETE;
                IncompletePhi* p = m->incomplete.grow(1);
                p->var = var;
                p->inst = phi;
                p->next = m->blocks[b].incomplete;
                m->blocks[b].incomplete = m->incomplete.count;
                v = m->insts[phi].value;
                write_def(m, var, b, v);
                break;
            }
            if (blk.pred_count == 0 || m->read_chain.count - chain_begin > m->blocks.count) {
                // No predecessor, or a cycle of single-predecessor blocks (unreachable): never written.
                v = ir_undef(m, type);
                write_def(m, var, b, v);
                break;
            }
            if (blk.pred_count == 1) {
                m->read_chain.push(b);
                b = m->operands[blk.preds];
                continue;
            }
            // Several predecessors: a phi, which is the definition while its operands are read (this
            // breaks cycles through loops).
            u32 phi = new_phi(m, b, type);
            size_phi(m, phi);
            write_def(m, var, b, m->insts[phi].value);
            ReadFrame* f = m->read_frames.grow(1);
            f->phi = phi;
            f->block = b;
            f->next = 0;
            f->chain_begin = chain_begin;
            chain_begin = m->read_chain.count;
            b = m->operands[m->blocks[b].preds];
        }
        // `v` is the value for the chain climbed last and for the operand it was read for.
        for (;;) {
            for (u32 i = chain_begin; i < m->read_chain.count; i++)
                write_def(m, var, m->read_chain[i], v);
            m->read_chain.count = chain_begin;
            if (m->read_frames.count == frame_base)
                return v;
            ReadFrame& f = m->read_frames.last();
            m->operands[m->insts[f.phi].args + f.next] = v;
            f.next++;
            const Block& phi_block = m->blocks[f.block];
            if (f.next < phi_block.pred_count) {
                b = m->operands[phi_block.preds + f.next]; // read the next operand
                v = get_def(m, var, b);
                break;
            }
            v = try_remove_trivial_phi(m, f.phi);
            write_def(m, var, f.block, v);
            chain_begin = f.chain_begin;
            m->read_frames.count--;
        }
    }
}

// Reads the operands of a phi made incomplete in an unsealed block, now that the block is sealed.
static IrVal add_phi_operands(IrModule* m, IrVar var, u32 phi) {
    IrBlock block = m->insts[phi].block;
    u32 count = m->blocks[block].pred_count;
    for (u32 i = 0; i < count; i++) {
        // Re-read the offsets every time: reading grows the pools.
        IrBlock pred = m->operands[m->blocks[block].preds + i];
        IrVal v = read_var(m, var, pred);
        m->operands[m->insts[phi].args + i] = v;
    }
    return try_remove_trivial_phi(m, phi);
}

void ir_var_write(IrModule* m, IrVar var, IrVal value) {
    if (var >= m->vars.count || !check_value(m, value, "var_write")) {
        set_error(m, "write of unknown variable %u", var);
        return;
    }
    if (m->current == IR_NO_BLOCK) {
        set_error(m, "variable write without a current block");
        return;
    }
    value = resolve_compress(m, value);
    if (ir_type(m, value) != m->vars[var].type) {
        set_error(m, "variable %u of type %u written with type %u", var, m->vars[var].type,
                  ir_type(m, value));
        return;
    }
    if (m->write_predicate != IR_NONE && m->vars[var].unpredicated == IR_NONE) {
        IrVal before = read_var(m, var, m->current);
        m->vars[var].unpredicated = before;
        m->predicated.push(var);
    }
    write_def(m, var, m->current, value);
}

void ir_begin_writes(IrModule* m, IrVal predicate) {
    m->write_predicate = predicate;
}

bool ir_take_write(IrModule* m, IrVar* var, IrVal* before, IrVal* after) {
    if (!m->predicated.count) {
        m->write_predicate = IR_NONE;
        return false;
    }
    *var = m->predicated.pop();
    *before = m->vars[*var].unpredicated;
    *after = read_var(m, *var, m->current);
    m->vars[*var].unpredicated = IR_NONE;
    return true;
}

IrVal ir_write_predicate(const IrModule* m) {
    return m->write_predicate;
}

IrVal ir_var_read(IrModule* m, IrVar var) {
    if (var >= m->vars.count) {
        set_error(m, "read of unknown variable %u", var);
        return ir_undef(m, IR_I32);
    }
    if (m->current == IR_NO_BLOCK) {
        set_error(m, "variable read without a current block");
        return ir_undef(m, m->vars[var].type);
    }
    return read_var(m, var, m->current);
}

void ir_seal(IrModule* m, IrBlock block) {
    if (block >= m->blocks.count) {
        set_error(m, "seal of unknown block %u", block);
        return;
    }
    Block& b = m->blocks[block];
    if (b.sealed)
        return;
    // The predecessor list becomes contiguous: phis share it as their incoming block list.
    u32 preds = m->operands.count;
    u32* dst = m->operands.grow(b.pred_count);
    u32 n = 0;
    for (u32 link = b.pred_head; link; link = m->pred_links[link - 1].next)
        dst[n++] = m->pred_links[link - 1].pred;
    b.preds = preds;
    // Mark sealed first: reads through a single predecessor back into this block (loops) see it sealed
    // and find the incomplete phi as the block's definition.
    b.sealed = true;
    u32 head = b.incomplete;
    b.incomplete = 0;
    for (u32 i = head; i; i = m->incomplete[i - 1].next) {
        u32 phi = m->incomplete[i - 1].inst;
        size_phi(m, phi);
        add_phi_operands(m, m->incomplete[i - 1].var, phi);
    }
}

// --- passes
// -------------------------------------------------------------------------------------------------------

// Removes phis that became trivial (their operands were replaced since), until none is left.
static void remove_trivial_phis(IrModule* m) {
    bool changed = true;
    while (changed) {
        changed = false;
        for (u32 b = 0; b < m->blocks.count; b++) {
            Array<u32>& phis = m->blocks[b].phis;
            for (u32 i = 0; i < phis.count;) {
                u32 phi = phis[i];
                if (m->insts[phi].flags & INST_INCOMPLETE) {
                    i++;
                    continue;
                }
                IrVal self = m->insts[phi].value;
                if (try_remove_trivial_phi(m, phi) != self)
                    changed = true; // removed from `phis`: the same index holds the next one
                else
                    i++;
            }
        }
    }
}

static const Inst& terminator_of(const IrModule* m, IrBlock b) {
    const Block& blk = m->blocks.data[b];
    return m->insts.data[blk.body.data[blk.body.count - 1]];
}

// Dominators of the reachable blocks (Cooper, Harvey and Kennedy, "A Simple, Fast Dominance Algorithm"),
// with the tree's preorder/postorder numbers for O(1) dominance tests. Blocks must be terminated and
// sealed.
static void compute_dominators(const IrModule* m, Dominators& d) {
    u32 n = m->blocks.count;
    const u32 none = ~0u;
    d.rpo_index.clear();
    d.rpo_index.grow(n);
    d.idom.clear();
    d.idom.grow(n);
    d.pre.clear();
    d.pre.grow(n);
    d.post.clear();
    d.post.grow(n);
    d.first_child.clear();
    d.first_child.grow(n);
    d.next_sibling.clear();
    d.next_sibling.grow(n);
    for (u32 i = 0; i < n; i++) {
        d.rpo_index[i] = none;
        d.idom[i] = none;
        d.pre[i] = none;
        d.post[i] = none;
        d.first_child[i] = none;
        d.next_sibling[i] = none;
    }
    d.order.clear();
    d.preorder.clear();
    if (!n)
        return;
    // Post order by an explicit stack of (block, next successor); rpo_index doubles as "visited".
    d.stack.clear();
    d.stack.push(0);
    d.stack.push(0);
    d.rpo_index[0] = 0;
    while (d.stack.count) {
        u32 next = d.stack.pop();
        u32 b = d.stack.pop();
        const Inst& t = terminator_of(m, b);
        if (next < t.block_count) {
            d.stack.push(b);
            d.stack.push(next + 1);
            u32 s = m->operands.data[t.blocks + next];
            if (d.rpo_index[s] == none) {
                d.rpo_index[s] = 0;
                d.stack.push(s);
                d.stack.push(0);
            }
        } else {
            d.order.push(b);
        }
    }
    for (u32 i = 0, j = d.order.count - 1; i < j; i++, j--) {
        u32 tmp = d.order[i];
        d.order[i] = d.order[j];
        d.order[j] = tmp;
    }
    for (u32 i = 0; i < d.order.count; i++)
        d.rpo_index[d.order[i]] = i;
    d.idom[0] = 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (u32 i = 1; i < d.order.count; i++) {
            u32 b = d.order[i];
            const Block& blk = m->blocks.data[b];
            u32 new_idom = none;
            for (u32 p = 0; p < blk.pred_count; p++) {
                u32 pred = m->operands.data[blk.preds + p];
                if (d.rpo_index[pred] == none || d.idom[pred] == none)
                    continue;
                if (new_idom == none) {
                    new_idom = pred;
                    continue;
                }
                u32 f1 = pred, f2 = new_idom;
                while (f1 != f2) {
                    while (d.rpo_index[f1] > d.rpo_index[f2])
                        f1 = d.idom[f1];
                    while (d.rpo_index[f2] > d.rpo_index[f1])
                        f2 = d.idom[f2];
                }
                new_idom = f1;
            }
            if (d.idom[b] != new_idom) {
                d.idom[b] = new_idom;
                changed = true;
            }
        }
    }
    // Children in reverse post order (pushed backwards so the lists come out in order).
    for (u32 i = d.order.count; i-- > 1;) {
        u32 b = d.order[i];
        u32 parent = d.idom[b];
        d.next_sibling[b] = d.first_child[parent];
        d.first_child[parent] = b;
    }
    u32 counter = 0;
    d.stack.clear();
    d.stack.push(0);
    d.pre[0] = counter++;
    d.preorder.push(0);
    while (d.stack.count) {
        u32 b = d.stack.last();
        // first_child is consumed as the iteration cursor; next_sibling keeps the structure.
        u32 child = d.first_child[b];
        if (child != none) {
            d.first_child[b] = d.next_sibling[child];
            d.pre[child] = counter++;
            d.preorder.push(child);
            d.stack.push(child);
        } else {
            d.post[b] = counter++;
            d.stack.pop();
        }
    }
}

static bool dominates(const Dominators& d, u32 a, u32 b) {
    return d.pre[a] <= d.pre[b] && d.post[b] <= d.post[a];
}

// Drops unreachable blocks' instructions and their entries in reachable blocks' phis. `reachable` has one
// flag per block.
static void remove_unreachable(IrModule* m, const u8* reachable) {
    for (u32 b = 0; b < m->blocks.count; b++) {
        Block& blk = m->blocks[b];
        if (!reachable[b]) {
            blk.removed = true;
            for (u32 i = 0; i < blk.phis.count; i++)
                m->insts[blk.phis[i]].flags |= INST_DEAD;
            for (u32 i = 0; i < blk.body.count; i++)
                m->insts[blk.body[i]].flags |= INST_DEAD;
            blk.phis.clear();
            blk.body.clear();
            continue;
        }
        u32 kept = 0;
        for (u32 p = 0; p < blk.pred_count; p++)
            kept += reachable[m->operands[blk.preds + p]];
        if (kept == blk.pred_count)
            continue;
        u32 preds = m->operands.count;
        m->operands.grow(kept);
        u32 n = 0;
        for (u32 p = 0; p < blk.pred_count; p++) {
            u32 pred = m->operands[blk.preds + p];
            if (reachable[pred])
                m->operands[preds + n++] = pred;
        }
        for (u32 i = 0; i < blk.phis.count; i++) {
            u32 args = m->operands.count;
            m->operands.grow(kept);
            Inst& in = m->insts[blk.phis[i]];
            n = 0;
            for (u32 p = 0; p < blk.pred_count; p++) {
                if (reachable[m->operands[blk.preds + p]])
                    m->operands[args + n++] = m->operands[in.args + p];
            }
            in.args = args;
            in.arg_count = kept;
            in.blocks = preds;
            in.block_count = kept;
        }
        blk.preds = preds;
        blk.pred_count = kept;
    }
}

static bool can_speculate(const Inst& in);

// Both immediate arms compute this exact value (often texture coordinates or
// descriptor offsets). Identical SSA inputs must already dominate the fork.
// Keep memory, handles, convergent operations and derivatives in their arms.
static bool share_sibling_value(IrModule* m, u32 index, IrBlock b, IrBlock& moved_from) {
    Inst& other = m->insts[index];
    const Block& a = m->blocks[other.block];
    const Block& z = m->blocks[b];
    if (a.pred_count != 1 || z.pred_count != 1 || other.opcode == IR_OP_DXOP || !can_speculate(other))
        return false;
    IrBlock fork = m->operands[a.preds];
    if (fork != m->operands[z.preds] || terminator_of(m, fork).opcode != IR_OP_CBR)
        return false;
    moved_from = other.block;
    other.block = fork;
    auto& body = m->blocks[fork].body;
    u32 term = body.last();
    body.last() = index;
    body.push(term);
    return true;
}

// After phis resolve, an EXEC ballot may turn out to cover every participating
// lane. In wave32 its low word is then nonempty, and OR-ing just the value
// elected by firstbitlow is a broadcast from the first active lane. Keep the
// broadcast at the reduction site, with no change of participation since the vote.
static IrVal first_lane_source(const IrModule* m, const Inst& in, u32 epoch) {
    if (m->lanes != 32 || !m->full_wave_votes || in.overload != IR_I32)
        return IR_NONE;
    auto arg = [&](const Inst& i, u32 n) { return resolve(m, m->operands[i.args + n]); };
    auto eq = [&](IrVal v, u32 k) { return is_const(m, v) && const_bits(m, v) == k; };
    auto dx = [](const Inst* i, u32 op) { return i && i->opcode == IR_OP_DXOP && i->aux == op; };

    // WaveActiveBitOr(lane == elected ? value : 0).
    const Inst* sel = def_of(m, arg(in, 1));
    if (!eq(arg(in, 2), 1) || !sel || sel->opcode != IR_OP_SELECT || !eq(arg(*sel, 2), 0))
        return IR_NONE;
    const Inst* test = def_of(m, arg(*sel, 0));
    if (!test || test->opcode != IR_OP_ICMP || test->sub != IR_ICMP_EQ ||
        !dx(def_of(m, arg(*test, 0)), DXOP_WaveGetLaneIndex))
        return IR_NONE;

    // elected = bit == -1 ? 0 : bit, bit = firstbitlow(ballot(true).x).
    const Inst* elected = def_of(m, arg(*test, 1));
    if (!elected || elected->opcode != IR_OP_SELECT || !eq(arg(*elected, 1), 0))
        return IR_NONE;
    const Inst* empty = def_of(m, arg(*elected, 0));
    IrVal bit = arg(*elected, 2);
    if (!empty || empty->opcode != IR_OP_ICMP || empty->sub != IR_ICMP_EQ ||
        arg(*empty, 0) != bit || !eq(arg(*empty, 1), ~0u))
        return IR_NONE;
    const Inst* first = def_of(m, bit);
    if (!dx(first, DXOP_FirstbitLo))
        return IR_NONE;
    const Inst* lo = def_of(m, arg(*first, 1));
    if (!lo || lo->opcode != IR_OP_EXTRACT || lo->aux != 0)
        return IR_NONE;
    const Inst* ballot = def_of(m, arg(*lo, 0));
    if (!dx(ballot, DXOP_WaveActiveBallot) || ballot->block != in.block || ballot->epoch != epoch ||
        !eq(arg(*ballot, 1), 1))
        return IR_NONE;
    return arg(*sel, 1);
}

// Value numbering along the dominator tree: an instruction equal to one in a dominating position is
// replaced by it. Instructions whose operands were replaced since they were built are folded again
// first (the builder already folded the others with the same operands). With `roots` (a flag per block),
// only the dominator subtrees of the flagged blocks are numbered: after numbering the whole program, moving
// instructions into those blocks makes new equalities only there.
static bool is_lane_local_inst(const Inst& in) {
    if (in.opcode != IR_OP_DXOP)
        return true;
    switch (in.aux) {
    case DXOP_DerivCoarseX:
    case DXOP_DerivCoarseY:
    case DXOP_DerivFineX:
    case DXOP_DerivFineY:
    case DXOP_Sample:
    case DXOP_SampleBias:
    case DXOP_SampleCmp:
    case DXOP_SampleCmpBias:
    case DXOP_CalculateLOD:
    case DXOP_WriteSamplerFeedback:
    case DXOP_WriteSamplerFeedbackBias:
        return false;
    default:
        break;
    }
    const DxilOpInfo* op = dxil_op_info(in.aux);
    return op && strncmp(op->op_class, "wave", 4) != 0 && strncmp(op->op_class, "quad", 4) != 0 &&
           strncmp(op->op_class, "eval", 4) != 0;
}

static bool dxop_kills_lanes(u32 aux) {
    return aux == DXOP_Discard || aux == DXOP_IgnoreHit || aux == DXOP_AcceptHitAndEndSearch;
}

static bool dxop_breaks_wave_epoch(u32 aux) {
    return dxop_kills_lanes(aux) || aux == DXOP_Barrier || aux == DXOP_BarrierByMemoryType ||
           aux == DXOP_BarrierByMemoryHandle;
}

static void number_values(IrModule* m, const u8* roots = nullptr) {
    Dominators& d = m->dom;
    m->numbering_scoped = true;
    table_clear(m->numbered);
    Array<u32> wave_epochs{};
    wave_epochs.resize_zeroed(m->blocks.count);
    Array<u32> lane_group{};
    Array<u64> uniform_phi_mask{};
    Array<u8> loop_mark{};
    Array<IrBlock> loop_blocks{};
    if (!roots) {
        lane_group.resize_zeroed(m->blocks.count);
        uniform_phi_mask.resize_zeroed(m->blocks.count);
        loop_mark.resize_zeroed(m->blocks.count);
    }
    u32 next_lane_group = 0;
    auto block_has_discard = [&](IrBlock blk) {
        const auto& body = m->blocks[blk].body;
        for (u32 k = 0; k < body.count; k++) {
            const Inst& inst = m->insts[body[k]];
            if (!(inst.flags & INST_DEAD) && inst.opcode == IR_OP_DXOP && dxop_kills_lanes(inst.aux))
                return true;
        }
        return false;
    };
    auto block_preserves_lanes = [&](IrBlock blk) {
        const auto& body = m->blocks[blk].body;
        for (u32 k = 0; k < body.count; k++) {
            const Inst& inst = m->insts[body[k]];
            if (!(inst.flags & INST_DEAD) && inst.opcode == IR_OP_DXOP && dxop_breaks_wave_epoch(inst.aux))
                return false;
        }
        return true;
    };
    auto is_wave_uniform = [&](auto&& self, IrVal v, u32 ref_group, IrBlock loop_hdr, u64 hdr_phi_mask,
                               u32 depth) -> bool {
        v = resolve(m, v);
        if (is_const(m, v))
            return true;
        if (!depth)
            return false;
        const Inst* in = def_of(m, v);
        if (!in)
            return false;
        const IrVal* args = m->operands.data + in->args;
        if (in->opcode == IR_OP_PHI) {
            u64 mask = in->block == loop_hdr ? hdr_phi_mask : uniform_phi_mask[in->block];
            if (!mask)
                return false;
            const auto& phis = m->blocks[in->block].phis;
            for (u32 k = 0; k < phis.count && k < 64; k++)
                if (m->insts[phis[k]].value == v)
                    return (mask & (1ull << k)) != 0;
            return false;
        }
        if (in->opcode == IR_OP_DXOP) {
            if (in->aux == DXOP_GroupId)
                return true;
            if (in->aux == DXOP_AnnotateHandle)
                return self(self, args[1], ref_group, loop_hdr, hdr_phi_mask, depth - 1);
            if (in->aux == DXOP_CreateHandleFromBinding)
                return is_const(m, args[3]) && !const_bits(m, args[3]) &&
                       self(self, args[2], ref_group, loop_hdr, hdr_phi_mask, depth - 1);
            if (in->aux == DXOP_CreateHandleFromHeap)
                return is_const(m, args[3]) && !const_bits(m, args[3]) &&
                       self(self, args[1], ref_group, loop_hdr, hdr_phi_mask, depth - 1);
            if (in->aux == DXOP_CreateHandle)
                return is_const(m, args[4]) && !const_bits(m, args[4]) &&
                       self(self, args[3], ref_group, loop_hdr, hdr_phi_mask, depth - 1);
            if (in->aux == DXOP_CBufferLoadLegacy)
                return self(self, args[1], ref_group, loop_hdr, hdr_phi_mask, depth - 1) &&
                       self(self, args[2], ref_group, loop_hdr, hdr_phi_mask, depth - 1);
            if (in->aux == DXOP_WaveReadLaneAt)
                return ref_group != 0 && lane_group[in->block] == ref_group &&
                       self(self, args[2], ref_group, loop_hdr, hdr_phi_mask, depth - 1);
            if (in->aux == DXOP_WaveAnyTrue || in->aux == DXOP_WaveAllTrue ||
                in->aux == DXOP_WaveActiveBallot || in->aux == DXOP_WaveActiveBit ||
                in->aux == DXOP_WaveActiveOp || in->aux == DXOP_WaveReadLaneFirst)
                return ref_group != 0 && lane_group[in->block] == ref_group;
            return false;
        }
        if (in->opcode == IR_OP_BINOP || in->opcode == IR_OP_ICMP || in->opcode == IR_OP_FCMP ||
            in->opcode == IR_OP_SELECT || in->opcode == IR_OP_CAST || in->opcode == IR_OP_EXTRACT) {
            for (u32 a = 0; a < in->arg_count; a++)
                if (!self(self, args[a], ref_group, loop_hdr, hdr_phi_mask, depth - 1))
                    return false;
            return true;
        }
        return false;
    };
    struct DomFact {
        IrVal cond;
        bool value;
        u32 post_end;
    };
    DomFact dom_facts[32];
    u32 dom_fact_count = 0;
    u32 subtree_end = 0; // the post order number of the root whose subtree the walk is in, 0: none
    for (u32 o = 0; o < d.preorder.count; o++) {
        IrBlock b = d.preorder[o];
        while (dom_fact_count && d.post[b] > dom_facts[dom_fact_count - 1].post_end)
            dom_fact_count--;
        if (roots) {
            // A subtree is contiguous in preorder and its blocks' post order numbers are below its root's.
            if (subtree_end && d.post[b] > subtree_end)
                subtree_end = 0;
            if (!subtree_end && roots[b])
                subtree_end = d.post[b];
            if (!subtree_end)
                continue;
        }
        auto term_is_uniform_edge = [&](IrBlock p, u32 grp) {
            const Inst& term = terminator_of(m, p);
            if (term.opcode == IR_OP_BR)
                return true;
            if ((term.opcode == IR_OP_CBR || term.opcode == IR_OP_SWITCH) && term.arg_count > 0)
                return is_wave_uniform(is_wave_uniform, term.args ? m->operands[term.args] : IR_NONE, grp,
                                       IR_NO_BLOCK, 0, 8);
            return false;
        };
        u32 cur_lane_group = 0;
        bool all_preds_uniform_merge = false;
        if (!roots) {
            const Block& bb = m->blocks[b];
            if (b == 0) {
                cur_lane_group = ++next_lane_group;
            } else if (bb.pred_count == 1) {
                IrBlock p = m->operands[bb.preds];
                if (p != b && lane_group[p] && term_is_uniform_edge(p, lane_group[p]))
                    cur_lane_group = lane_group[p];
            } else if (bb.pred_count >= 2) {
                bool has_back = false;
                for (u32 pi = 0; pi < bb.pred_count; pi++) {
                    if (dominates(d, b, m->operands[bb.preds + pi])) {
                        has_back = true;
                        break;
                    }
                }
                if (!has_back) {
                    u32 g0 = lane_group[m->operands[bb.preds]];
                    bool same_g = g0 != 0;
                    for (u32 pi = 0; pi < bb.pred_count && same_g; pi++) {
                        IrBlock p = m->operands[bb.preds + pi];
                        if (p == b || lane_group[p] != g0 || !term_is_uniform_edge(p, g0))
                            same_g = false;
                    }
                    if (same_g) {
                        cur_lane_group = g0;
                        all_preds_uniform_merge = true;
                    } else if (bb.pred_count == 2) {
                        IrBlock p0 = m->operands[bb.preds], p1 = m->operands[bb.preds + 1];
                        IrBlock dom = d.idom[b];
                        if (dom != IR_NO_BLOCK && lane_group[dom] && terminator_of(m, dom).opcode == IR_OP_CBR) {
                            auto simple_arm = [&](IrBlock arm) {
                                return arm != dom && arm != b && m->blocks[arm].pred_count == 1 &&
                                       m->operands[m->blocks[arm].preds] == dom &&
                                       terminator_of(m, arm).opcode == IR_OP_BR && !block_has_discard(arm);
                            };
                            if ((p0 == dom && simple_arm(p1)) || (p1 == dom && simple_arm(p0)) ||
                                (p0 != p1 && simple_arm(p0) && simple_arm(p1)))
                                cur_lane_group = lane_group[dom];
                        }
                    }
                } else if (bb.pred_count == 2) {
                    IrBlock p0 = m->operands[bb.preds], p1 = m->operands[bb.preds + 1];
                    IrBlock dom = d.idom[b];
                    bool back0 = dominates(d, b, p0), back1 = dominates(d, b, p1);
                    if (back0 != back1) {
                    // Single-entry, single-latch natural loop: preserves active lanes iff no discard
                    // inside the loop and every exit decision (including any branch inside the loop
                    // choosing between reaching an exit block and avoiding it) is wave-uniform.
                    IrBlock pre = back0 ? p1 : p0;
                    IrBlock latch = back0 ? p0 : p1;
                    u32 pre_group = lane_group[pre];
                    bool pre_uniform = false;
                    if (pre == dom && pre_group) {
                        const Inst& pt = terminator_of(m, pre);
                        pre_uniform = pt.opcode == IR_OP_BR ||
                                      (pt.opcode == IR_OP_CBR &&
                                       is_wave_uniform(is_wave_uniform, m->operands[pt.args], pre_group,
                                                       IR_NO_BLOCK, 0, 8));
                    }
                    if (pre_uniform) {
                        loop_blocks.clear();
                        bool ok = true;
                        loop_mark[b] = 1;
                        loop_blocks.push(b);
                        if (latch != b) {
                            loop_mark[latch] = 2;
                            loop_blocks.push(latch);
                        }
                        for (u32 q = 1; q < loop_blocks.count && ok; q++) {
                            IrBlock cur = loop_blocks[q];
                            const Block& cb = m->blocks[cur];
                            for (u32 pi = 0; pi < cb.pred_count; pi++) {
                                IrBlock pred = m->operands[cb.preds + pi];
                                if (!dominates(d, b, pred)) {
                                    ok = false;
                                    break;
                                }
                                if (!loop_mark[pred]) {
                                    if (loop_blocks.count >= 64) {
                                        ok = false;
                                        break;
                                    }
                                    loop_mark[pred] = (u8)(loop_blocks.count + 1);
                                    loop_blocks.push(pred);
                                }
                            }
                        }
                        for (u32 q = 0; q < loop_blocks.count && ok; q++)
                            if (block_has_discard(loop_blocks[q]))
                                ok = false;
                        u64 phi_mask = 0;
                        if (ok) {
                            u32 nphis = bb.phis.count < 64 ? bb.phis.count : 64;
                            for (u32 k = 0; k < nphis; k++)
                                phi_mask |= 1ull << k;
                            bool reduced = true;
                            while (reduced && phi_mask) {
                                reduced = false;
                                for (u32 k = 0; k < nphis; k++) {
                                    if (!(phi_mask & (1ull << k)))
                                        continue;
                                    const Inst& phi = m->insts[bb.phis[k]];
                                    bool u = true;
                                    for (u32 a = 0; a < phi.arg_count; a++) {
                                        IrBlock pb = m->operands[phi.blocks + a];
                                        u64 allow = pb == pre ? 0 : phi_mask;
                                        if (!is_wave_uniform(is_wave_uniform, m->operands[phi.args + a],
                                                             pre_group, b, allow, 8)) {
                                            u = false;
                                            break;
                                        }
                                    }
                                    if (!u) {
                                        phi_mask &= ~(1ull << k);
                                        reduced = true;
                                    }
                                }
                            }
                            u64 exit_blocks = 0;
                            for (u32 q = 0; q < loop_blocks.count && ok; q++) {
                                const Inst& lt = terminator_of(m, loop_blocks[q]);
                                if (lt.opcode == IR_OP_BR) {
                                    if (!loop_mark[m->operands[lt.blocks]])
                                        ok = false;
                                } else if (lt.opcode == IR_OP_CBR) {
                                    bool in0 = loop_mark[m->operands[lt.blocks]] != 0;
                                    bool in1 = loop_mark[m->operands[lt.blocks + 1]] != 0;
                                    if (!in0 || !in1) {
                                        exit_blocks |= 1ull << q;
                                        if (!is_wave_uniform(is_wave_uniform, m->operands[lt.args], pre_group, b,
                                                             phi_mask, 8))
                                            ok = false;
                                    }
                                } else {
                                    ok = false;
                                }
                            }
                            // For every exiting block `e`, any CBR inside the loop that can send some
                            // lanes toward `e` while letting other lanes bypass `e` (reaching `b` or
                            // exiting elsewhere) must itself be wave-uniform.
                            for (u32 e_idx = 0; e_idx < loop_blocks.count && ok; e_idx++) {
                                if (!(exit_blocks & (1ull << e_idx)))
                                    continue;
                                IrBlock e_blk = loop_blocks[e_idx];
                                u64 reach = 1ull << e_idx;
                                bool grow = true;
                                while (grow) {
                                    grow = false;
                                    for (u32 q = 0; q < loop_blocks.count; q++) {
                                        if (reach & (1ull << q))
                                            continue;
                                        const Inst& lt = terminator_of(m, loop_blocks[q]);
                                        for (u32 s = 0; s < lt.block_count; s++) {
                                            IrBlock succ = m->operands[lt.blocks + s];
                                            if (succ != b && loop_mark[succ] &&
                                                (reach & (1ull << (loop_mark[succ] - 1)))) {
                                                reach |= 1ull << q;
                                                grow = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                u64 avoid = 0;
                                grow = true;
                                while (grow) {
                                    grow = false;
                                    for (u32 q = 0; q < loop_blocks.count; q++) {
                                        if (q == e_idx || (avoid & (1ull << q)))
                                            continue;
                                        const Inst& lt = terminator_of(m, loop_blocks[q]);
                                        for (u32 s = 0; s < lt.block_count; s++) {
                                            IrBlock succ = m->operands[lt.blocks + s];
                                            if (succ == b || !loop_mark[succ] ||
                                                (succ != e_blk && (avoid & (1ull << (loop_mark[succ] - 1))))) {
                                                avoid |= 1ull << q;
                                                grow = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                for (u32 q = 0; q < loop_blocks.count && ok; q++) {
                                    if (q == e_idx)
                                        continue;
                                    const Inst& lt = terminator_of(m, loop_blocks[q]);
                                    if (lt.opcode != IR_OP_CBR)
                                        continue;
                                    IrBlock t0 = m->operands[lt.blocks], t1 = m->operands[lt.blocks + 1];
                                    bool r0 = t0 != b && loop_mark[t0] && (reach & (1ull << (loop_mark[t0] - 1)));
                                    bool r1 = t1 != b && loop_mark[t1] && (reach & (1ull << (loop_mark[t1] - 1)));
                                    bool a0 = t0 == b || !loop_mark[t0] ||
                                              (t0 != e_blk && (avoid & (1ull << (loop_mark[t0] - 1))));
                                    bool a1 = t1 == b || !loop_mark[t1] ||
                                              (t1 != e_blk && (avoid & (1ull << (loop_mark[t1] - 1))));
                                    if (((r0 && a1) || (r1 && a0)) &&
                                        !is_wave_uniform(is_wave_uniform, m->operands[lt.args], pre_group, b,
                                                         phi_mask, 8))
                                        ok = false;
                                }
                            }
                        }
                        for (u32 q = 0; q < loop_blocks.count; q++)
                            loop_mark[loop_blocks[q]] = 0;
                        if (ok) {
                            cur_lane_group = pre_group;
                            uniform_phi_mask[b] = phi_mask;
                        }
                    }
                    }
                }
            }
            if (!cur_lane_group)
                cur_lane_group = ++next_lane_group;
        }
        // Record branch conditions that dominate `b` (single-predecessor conditional edge).
        if (!roots && m->blocks[b].pred_count == 1 && dom_fact_count < 32) {
            IrBlock p = m->operands[m->blocks[b].preds];
            if (p != b) {
                const Inst& term = terminator_of(m, p);
                if (term.opcode == IR_OP_CBR && m->operands[term.blocks] != m->operands[term.blocks + 1]) {
                    IrVal cond = resolve(m, m->operands[term.args]);
                    if (!is_const(m, cond))
                        dom_facts[dom_fact_count++] = {cond, m->operands[term.blocks] == b, d.post[b]};
                }
            }
        }
        IrBlock moved_from = IR_NO_BLOCK;
        u32 epoch = ++m->epoch;
        // Propagate active-lane wave epoch across unconditional edges, uniform branches, N-way uniform
        // merges where all predecessors agree on lane_group and wave_epoch, and simple
        // discard/barrier-free reconvergence diamonds (dom -> [arm] -> b).
        u32 cur_wave_epoch = 0;
        if (!roots && b != 0) {
            const Block& bb = m->blocks[b];
            if (bb.pred_count == 1) {
                IrBlock p = m->operands[bb.preds];
                if (p != b && wave_epochs[p] &&
                    (terminator_of(m, p).opcode == IR_OP_BR ||
                     (lane_group[p] && term_is_uniform_edge(p, lane_group[p]))))
                    cur_wave_epoch = wave_epochs[p];
            } else if (all_preds_uniform_merge) {
                u32 e0 = wave_epochs[m->operands[bb.preds]];
                bool same_e = e0 != 0;
                for (u32 pi = 1; pi < bb.pred_count && same_e; pi++) {
                    if (wave_epochs[m->operands[bb.preds + pi]] != e0)
                        same_e = false;
                }
                if (same_e)
                    cur_wave_epoch = e0;
            }
            if (!cur_wave_epoch && bb.pred_count == 2) {
                IrBlock p0 = m->operands[bb.preds], p1 = m->operands[bb.preds + 1];
                IrBlock dom = d.idom[b];
                if (dom != IR_NO_BLOCK && wave_epochs[dom] && terminator_of(m, dom).opcode == IR_OP_CBR) {
                    auto simple_arm = [&](IrBlock arm) {
                        return arm != dom && arm != b && m->blocks[arm].pred_count == 1 &&
                               m->operands[m->blocks[arm].preds] == dom &&
                               terminator_of(m, arm).opcode == IR_OP_BR && block_preserves_lanes(arm);
                    };
                    if ((p0 == dom && simple_arm(p1)) || (p1 == dom && simple_arm(p0)) ||
                        (p0 != p1 && simple_arm(p0) && simple_arm(p1)))
                        cur_wave_epoch = wave_epochs[dom];
                }
            }
        }
        if (!cur_wave_epoch)
            cur_wave_epoch = ++m->epoch;
        for (u32 pass = 0; pass < 2; pass++) {
            Array<u32>* list = pass ? &m->blocks[b].body : &m->blocks[b].phis;
            for (u32 i = 0; i < list->count; i++) {
                u32 index = (*list)[i];
                Inst* in = &m->insts[index];
                if (in->flags & INST_DEAD)
                    continue; // replaced by an earlier run (ir_optimize numbers again after simplify_cfg)
                u32* args = m->operands.data + in->args;
                bool changed = false;
                for (u32 a = 0; a < in->arg_count; a++) {
                    IrVal r = resolve_compress(m, args[a]);
                    changed |= r != args[a];
                    args[a] = r;
                }
                // Simplify lane-local operands under dominating branch conditions (e.g. selects and
                // address arithmetic inside an `if (exec)` store block). Never cross-lane ops.
                if (pass == 1 && dom_fact_count && is_lane_local_inst(*in)) {
                    u32 scan_lo = dom_fact_count > 8 ? dom_fact_count - 8 : 0;
                    for (u32 a = 0; a < in->arg_count; a++) {
                        IrVal v = args[a];
                        if (is_const(m, v))
                            continue;
                        IrType vt = ir_type(m, v);
                        const Inst* vd = def_of(m, v);
                        for (u32 f = dom_fact_count; f-- > scan_lo;) {
                            const DomFact& df = dom_facts[f];
                            if (vd && vd->opcode == IR_OP_SELECT) {
                                bool sv = false;
                                if (predicate_fact(m, df.cond, df.value,
                                                   resolve(m, m->operands[vd->args]), &sv, 3)) {
                                    args[a] = resolve(m, m->operands[vd->args + (sv ? 1 : 2)]);
                                    changed = true;
                                    break;
                                }
                            }
                            if (is_int(vt)) {
                                u64 k = 0;
                                if (eval_under_cond(m, v, df.cond, df.value, 6, &k)) {
                                    args[a] = get_const(m, vt, k);
                                    changed = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                NumberKind kind = number_kind(*in);
                if (kind == NUMBER_NEVER) {
                    if (in->opcode == IR_OP_DXOP && dxop_breaks_wave_epoch(in->aux))
                        cur_wave_epoch = ++m->epoch;
                    if (in->opcode == IR_OP_DXOP && dxop_kills_lanes(in->aux))
                        cur_lane_group = 0;
                    if (has_side_effects(*in))
                        epoch = ++m->epoch;
                    continue;
                }
                if (kind == NUMBER_WAVE && in->opcode == IR_OP_DXOP && !roots && cur_lane_group) {
                    // Fold WaveAnyTrue(p) when a dominating branch already established its value in the
                    // same lane_group (e.g. inside `if (WaveAnyTrue(p)) { ... read_first ... }`).
                    if (in->aux == DXOP_WaveAnyTrue) {
                        IrVal pred = resolve(m, args[1]);
                        bool folded = false;
                        for (u32 f = dom_fact_count; f-- > 0;) {
                            const DomFact& df = dom_facts[f];
                            const Inst* wat = def_of(m, df.cond);
                            if (wat && wat->opcode == IR_OP_DXOP && wat->aux == DXOP_WaveAnyTrue &&
                                lane_group[wat->block] == cur_lane_group &&
                                resolve(m, m->operands[wat->args + 1]) == pred) {
                                forward_value(m, in->value, ir_const_bool(m, df.value));
                                in->flags |= INST_DEAD;
                                folded = true;
                                break;
                            }
                        }
                        if (folded)
                            continue;
                    }
                    // When WavePrefixBitCount(p) is compared against 0 and DomFact proves p == true on
                    // all active lanes of this block, replace the icmp with WaveIsFirstLane().
                    // (Done on WaveActiveBit / icmp below.)
                }
                if (kind == NUMBER_PURE && in->opcode == IR_OP_ICMP && in->sub == IR_ICMP_EQ && !roots &&
                    dom_fact_count && is_const(m, args[1]) && const_bits(m, args[1]) == 0) {
                    const Inst* pbc = def_of(m, args[0]);
                    if (pbc && pbc->opcode == IR_OP_DXOP && pbc->aux == DXOP_WavePrefixBitCount &&
                        pbc->block == b) {
                        IrVal p = resolve(m, m->operands[pbc->args + 1]);
                        bool all_true = false;
                        for (u32 f = dom_fact_count; f-- > 0;) {
                            bool tv = false;
                            if (predicate_fact(m, dom_facts[f].cond, dom_facts[f].value, p, &tv, 3) && tv) {
                                all_true = true;
                                break;
                            }
                        }
                        if (all_true) {
                            in->opcode = IR_OP_DXOP;
                            in->aux = DXOP_WaveIsFirstLane;
                            in->overload = IR_VOID;
                            in->sub = 0;
                            in->arg_count = 1;
                            args[0] = ir_const_i32(m, DXOP_WaveIsFirstLane);
                            kind = NUMBER_WAVE;
                        }
                    }
                }
                if (kind == NUMBER_WAVE && in->opcode == IR_OP_DXOP && in->aux == DXOP_WaveActiveBit) {
                    auto same_lane_group = [&](IrBlock blk) {
                        return cur_lane_group != 0 && (blk == b || lane_group[blk] == cur_lane_group);
                    };
                    auto is_first_lane_of_wave = [&](IrVal pred) -> bool {
                        const Inst* pd = def_of(m, resolve(m, pred));
                        if (!pd)
                            return false;
                        if (pd->opcode == IR_OP_DXOP && pd->aux == DXOP_WaveIsFirstLane)
                            return same_lane_group(pd->block);
                        // and(p, icmp eq WavePrefixBitCount(p), 0) where p is proven true on all active lanes.
                        if (pd->opcode == IR_OP_BINOP && pd->sub == IR_AND && !roots && dom_fact_count) {
                            IrVal a0 = resolve(m, m->operands[pd->args]);
                            IrVal a1 = resolve(m, m->operands[pd->args + 1]);
                            for (int side = 0; side < 2; side++) {
                                IrVal p = side ? a1 : a0;
                                const Inst* eqz = def_of(m, side ? a0 : a1);
                                if (eqz && eqz->opcode == IR_OP_ICMP && eqz->sub == IR_ICMP_EQ &&
                                    is_const(m, m->operands[eqz->args + 1]) &&
                                    const_bits(m, m->operands[eqz->args + 1]) == 0) {
                                    const Inst* pbc = def_of(m, m->operands[eqz->args]);
                                    if (pbc && pbc->opcode == IR_OP_DXOP &&
                                        pbc->aux == DXOP_WavePrefixBitCount &&
                                        same_lane_group(pbc->block) &&
                                        resolve(m, m->operands[pbc->args + 1]) == p) {
                                        for (u32 f = dom_fact_count; f-- > 0;) {
                                            bool tv = false;
                                            if (predicate_fact(m, dom_facts[f].cond, dom_facts[f].value, p,
                                                               &tv, 3) && tv)
                                                return true;
                                        }
                                    }
                                }
                            }
                        }
                        return false;
                    };
                    auto is_elected_nonempty = [&](IrVal pred) -> bool {
                        if (is_first_lane_of_wave(pred))
                            return true;
                        if (roots || !cur_lane_group || !dom_fact_count)
                            return false;
                        const Inst* pd = def_of(m, resolve(m, pred));
                        if (pd && pd->opcode == IR_OP_BINOP && pd->sub == IR_AND) {
                            IrVal a0 = resolve(m, m->operands[pd->args]);
                            IrVal a1 = resolve(m, m->operands[pd->args + 1]);
                            for (int side = 0; side < 2; side++) {
                                IrVal p = side ? a1 : a0;
                                const Inst* eqz = def_of(m, side ? a0 : a1);
                                if (eqz && eqz->opcode == IR_OP_ICMP && eqz->sub == IR_ICMP_EQ &&
                                    is_const(m, m->operands[eqz->args + 1]) &&
                                    const_bits(m, m->operands[eqz->args + 1]) == 0) {
                                    const Inst* pbc = def_of(m, m->operands[eqz->args]);
                                    if (pbc && pbc->opcode == IR_OP_DXOP &&
                                        pbc->aux == DXOP_WavePrefixBitCount &&
                                        same_lane_group(pbc->block) &&
                                        resolve(m, m->operands[pbc->args + 1]) == p) {
                                        for (u32 f = dom_fact_count; f-- > 0;) {
                                            const DomFact& df = dom_facts[f];
                                            const Inst* wat = def_of(m, df.cond);
                                            if (df.value && wat && wat->opcode == IR_OP_DXOP &&
                                                wat->aux == DXOP_WaveAnyTrue &&
                                                same_lane_group(wat->block) &&
                                                resolve(m, m->operands[wat->args + 1]) == p)
                                                return true;
                                        }
                                    }
                                }
                            }
                        }
                        return false;
                    };
                    if (!roots && cur_lane_group && in->overload == IR_I32 && is_const(m, args[2]) &&
                        const_bits(m, args[2]) == 1) {
                        const Inst* sel = def_of(m, args[1]);
                        if (sel && sel->opcode == IR_OP_SELECT &&
                            is_const(m, m->operands[sel->args + 2]) &&
                            const_bits(m, m->operands[sel->args + 2]) == 0) {
                            IrVal sc = resolve(m, m->operands[sel->args]);
                            IrVal val_arm = resolve(m, m->operands[sel->args + 1]);
                            if (is_elected_nonempty(sc) &&
                                is_wave_uniform(is_wave_uniform, val_arm, cur_lane_group, IR_NO_BLOCK, 0,
                                                8)) {
                                forward_value(m, in->value, val_arm);
                                in->flags |= INST_DEAD;
                                continue;
                            }
                            if (is_first_lane_of_wave(sc)) {
                                in->aux = DXOP_WaveReadLaneFirst;
                                args[0] = ir_const_i32(m, in->aux);
                                args[1] = val_arm;
                                in->arg_count = 2;
                            }
                        }
                    }
                    if (in->aux == DXOP_WaveActiveBit) {
                        if (IrVal source = first_lane_source(m, *in, cur_wave_epoch)) {
                            in->aux = DXOP_WaveReadLaneFirst;
                            args[0] = ir_const_i32(m, in->aux);
                            args[1] = source;
                            in->arg_count = 2;
                        } else if (!roots && cur_lane_group && m->lanes && in->overload == IR_I32 &&
                                   is_const(m, args[2]) && const_bits(m, args[2]) == 1) {
                        // WaveActiveBitOr(lane == K ? val : 0) when lane K is proven active by a
                        // dominating WaveAnyTrue(p) whose predicate p can only hold on lane K.
                        const Inst* sel = def_of(m, args[1]);
                        if (sel && sel->opcode == IR_OP_SELECT) {
                            IrVal sc = resolve(m, m->operands[sel->args]);
                            IrVal st = resolve(m, m->operands[sel->args + 1]);
                            IrVal sf = resolve(m, m->operands[sel->args + 2]);
                            const Inst* cmp = def_of(m, sc);
                            if (cmp && cmp->opcode == IR_OP_ICMP &&
                                (cmp->sub == IR_ICMP_EQ || cmp->sub == IR_ICMP_NE)) {
                                IrVal zero_arm = cmp->sub == IR_ICMP_EQ ? sf : st;
                                IrVal val_arm = cmp->sub == IR_ICMP_EQ ? st : sf;
                                IrVal c0 = resolve(m, m->operands[cmp->args]);
                                IrVal c1 = resolve(m, m->operands[cmp->args + 1]);
                                const Inst* d0 = def_of(m, c0);
                                const Inst* d1 = def_of(m, c1);
                                u32 lane_k = ~0u;
                                if (is_const(m, zero_arm) && const_bits(m, zero_arm) == 0) {
                                    if (d0 && d0->opcode == IR_OP_DXOP && d0->aux == DXOP_WaveGetLaneIndex &&
                                        is_const(m, c1))
                                        lane_k = (u32)const_bits(m, c1);
                                    else if (d1 && d1->opcode == IR_OP_DXOP &&
                                             d1->aux == DXOP_WaveGetLaneIndex && is_const(m, c0))
                                        lane_k = (u32)const_bits(m, c0);
                                }
                                if (lane_k < m->lanes) {
                                    bool lane_active = false;
                                    for (u32 f = dom_fact_count; f-- > 0;) {
                                        const DomFact& df = dom_facts[f];
                                        if (!df.value)
                                            continue;
                                        const Inst* wat = def_of(m, df.cond);
                                        u32 pk = ~0u;
                                        if (wat && wat->opcode == IR_OP_DXOP && wat->aux == DXOP_WaveAnyTrue &&
                                            lane_group[wat->block] == cur_lane_group &&
                                            single_lane_pred(m, m->operands[wat->args + 1], &pk, 6) &&
                                            pk == lane_k) {
                                            lane_active = true;
                                            break;
                                        }
                                    }
                                    if (lane_active) {
                                        const Inst* vd = def_of(m, val_arm);
                                        if (vd && vd->opcode == IR_OP_DXOP && vd->aux == DXOP_WaveGetLaneIndex) {
                                            forward_value(m, in->value, ir_const_i32(m, lane_k));
                                            in->flags |= INST_DEAD;
                                            continue;
                                        }
                                        if (lane_k == 0) {
                                            in->aux = DXOP_WaveReadLaneFirst;
                                            args[0] = ir_const_i32(m, in->aux);
                                            args[1] = val_arm;
                                            in->arg_count = 2;
                                        } else {
                                            in->aux = DXOP_WaveReadLaneAt;
                                            args[0] = ir_const_i32(m, in->aux);
                                            args[1] = val_arm;
                                            args[2] = ir_const_i32(m, lane_k);
                                            in->arg_count = 3;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    }
                }
                if (kind == NUMBER_PHI) {
                    // A phi observes its input only on that edge. Avoid keeping both
                    // register versions live when the predecessor decides the select.
                    for (u32 j = 0; j < in->arg_count; ++j) {
                        const Inst* s = def_of(m, args[j]);
                        if (!s || s->opcode != IR_OP_SELECT)
                            continue;
                        const Inst& term = terminator_of(m, m->operands[in->blocks + j]);
                        if (term.opcode != IR_OP_CBR || m->operands[term.blocks] == m->operands[term.blocks + 1])
                            continue;
                        bool value;
                        if (predicate_fact(m, resolve(m, m->operands[term.args]), m->operands[term.blocks] == b,
                                           resolve(m, m->operands[s->args]), &value, 3))
                            args[j] = resolve(m, m->operands[s->args + (value ? 1 : 2)]);
                    }
                    IrVal self = in->value;
                    // try_remove_trivial_phi edits the list in place; step back if it removed this one.
                    if (try_remove_trivial_phi(m, index) != self) {
                        i--;
                        continue;
                    }
                    in = &m->insts[index];
                }
                bool refold = changed || in->opcode == IR_OP_EXTRACT;
                if (!refold && in->opcode == IR_OP_SELECT && in->type == IR_I32) {
                    const Inst* dt = def_of(m, args[1]);
                    const Inst* df = def_of(m, args[2]);
                    refold = (dt && dt->opcode == IR_OP_DXOP && dt->aux == DXOP_FirstbitLo) ||
                             (df && df->opcode == IR_OP_DXOP && df->aux == DXOP_FirstbitLo);
                }
                if (refold) {
                    IrVal simple = IR_NONE;
                    switch (in->opcode) {
                    case IR_OP_BINOP:
                        simple = simplify_binop(m, (IrBinOp)in->sub, args[0], args[1], false);
                        break;
                    case IR_OP_ICMP:
                        simple = simplify_icmp(m, (IrPred)in->sub, args[0], args[1], false);
                        break;
                    case IR_OP_FCMP:
                        simple = simplify_fcmp(m, (IrPred)in->sub, args[0], args[1]);
                        break;
                    case IR_OP_SELECT:
                        simple = simplify_select(m, args[0], &args[1], &args[2], false);
                        break;
                    case IR_OP_CAST:
                        simple = simplify_cast(m, (IrCastOp)in->sub, in->type, args[0], false);
                        break;
                    case IR_OP_EXTRACT: {
                        IrType fields[8];
                        aggregate_fields(ir_type(m, args[0]), fields);
                        simple = simplify_extract(m, args[0], in->aux, fields[in->aux]);
                        break;
                    }
                    case IR_OP_DXOP:
                        simple = simplify_dxop(m, in->aux, in->overload, args + 1, in->arg_count - 1, false);
                        break;
                    default:
                        break;
                    }
                    if (simple && simple != in->value) {
                        forward_value(m, in->value, simple);
                        in->flags |= INST_DEAD;
                        continue;
                    }
                    if (in->opcode == IR_OP_BINOP && is_int(in->type) && is_commutative((IrBinOp)in->sub) &&
                        (is_const(m, args[0]) || (!is_const(m, args[1]) && args[0] > args[1]))) {
                        // Keep the canonical operand order the builder uses.
                        IrVal tmp = args[0];
                        args[0] = args[1];
                        args[1] = tmp;
                    }
                }
                in->epoch = kind == NUMBER_WAVE ? cur_wave_epoch : epoch;
                args = m->operands.data + in->args;
                u32 h = inst_hash(m, *in, args, kind);
                IrVal found = IR_NONE;
                // Keep probing past recyclable slots: a dominating definition may follow.
                u32 reusable = ~0u;
                if (m->numbered.used) {
                    u32 mask = m->numbered.slots.count - 1;
                    for (u32 s = h & mask;; s = (s + 1) & mask) {
                        u32 other = m->numbered.slots.data[s];
                        if (!other)
                            break;
                        const Inst& o2 = m->insts.data[other];
                        if (o2.flags & INST_DEAD) {
                            if (reusable == ~0u)
                                reusable = s;
                            continue;
                        }
                        if (!inst_same_content(m, o2, *in, args))
                            continue;
                        if (dominates(d, o2.block, in->block) ||
                            (kind == NUMBER_PURE && share_sibling_value(m, other, b, moved_from))) {
                            found = o2.value;
                            break;
                        }
                        // Equal, but its block does not dominate this one. The walk is a dominator tree
                        // preorder, so that block's whole subtree was numbered before this block and it
                        // cannot dominate anything numbered later: the slot is free.
                        if (reusable == ~0u)
                            reusable = s;
                    }
                }
                if (found) {
                    forward_value(m, in->value, found);
                    in->flags |= INST_DEAD;
                    continue;
                }
                if (reusable != ~0u) {
                    // Already on this probe sequence; occupancy and other probe chains don't change.
                    m->numbered.slots.data[reusable] = index;
                    continue;
                }
                table_reserve(m, m->numbered, inst_hash);
                table_insert_raw(m->numbered, h, index);
            }
        }
        wave_epochs[b] = cur_wave_epoch;
        if (!roots)
            lane_group[b] = cur_lane_group;
        // A binary fork has only one sibling. Compact its already visited list once.
        if (moved_from != IR_NO_BLOCK) {
            auto& body = m->blocks[moved_from].body;
            u32 kept = 0;
            for (u32 i = 0; i < body.count; ++i)
                if (m->insts[body[i]].block == moved_from)
                    body[kept++] = body[i];
            body.count = kept;
        }
    }
    wave_epochs.release();
    lane_group.release();
    uniform_phi_mask.release();
    loop_mark.release();
    loop_blocks.release();
}

// A root handle made by binding_handle(): bound range [i,i], constant index i, uniform.
static bool static_root_binding(const IrModule* m, const Inst& in) {
    if (in.opcode != IR_OP_DXOP || in.aux != DXOP_CreateHandleFromBinding || in.arg_count != 4)
        return false;
    const u32* arg = m->operands.data + in.args;
    u32 fields[4];
    return ir_const_fields(m, arg[1], fields, 4) == 4 && fields[0] == fields[1] && is_const(m, arg[2]) &&
           const_bits(m, arg[2]) == fields[0] && is_const(m, arg[3]) && const_bits(m, arg[3]) == 0;
}

// Mutually exclusive translation paths (such as the page directory) often construct identical
// handles. Share only known static root bindings and their static annotations. Do not move any
// descriptor lookup, resource access, dynamic heap handle, wave operation or synchronization.
// Two bounded scans; exceeding the group limit merely leaves additional handles as they were.
static void share_root_handles(IrModule* m) {
    for (u32 phase = 0; phase < 2; ++phase) {
        struct Group {
            u32 rep, count;
        } groups[64]{};
        u32 ng = 0;
        for (u32 b = 0; b < m->blocks.count; ++b) {
            Block& blk = m->blocks[b];
            if (blk.removed)
                continue;
            for (u32 j = 0; j < blk.body.count; ++j) {
                u32 ix = blk.body[j];
                Inst& in = m->insts[ix];
                if ((in.flags & INST_DEAD) || in.opcode != IR_OP_DXOP)
                    continue;
                if (!phase) {
                    if (!static_root_binding(m, in))
                        continue;
                } else {
                    if (in.aux != DXOP_AnnotateHandle || in.arg_count != 3)
                        continue;
                    u32* arg = m->operands.data + in.args;
                    u32 props[2];
                    if (ir_const_fields(m, arg[2], props, 2) != 2)
                        continue;
                    arg[1] = resolve(m, arg[1]);
                    const Inst* h = def_of(m, arg[1]);
                    if (!h || h->block != 0 || !static_root_binding(m, *h))
                        continue;
                }
                u32 k = 0;
                for (; k < ng; ++k)
                    if (inst_same_content(m, m->insts[groups[k].rep], in, m->operands.data + in.args))
                        break;
                if (k == ng) {
                    if (ng < 64)
                        groups[ng++] = {ix, 1};
                } else {
                    ++groups[k].count;
                    forward_value(m, in.value, m->insts[groups[k].rep].value);
                    in.flags |= INST_DEAD;
                }
            }
        }
        for (u32 k = 0; k < ng; ++k) {
            if (groups[k].count < 2)
                continue;
            u32 ix = groups[k].rep;
            Inst& in = m->insts[ix];
            if (!in.block)
                continue;
            auto& from = m->blocks[in.block].body;
            u32 f = 0;
            while (from[f] != ix)
                ++f;
            memmove(from.data + f, from.data + f + 1, (from.count - f - 1) * sizeof(u32));
            --from.count;
            u32 pos = 0;
            auto& to = m->blocks[0].body;
            if (phase) {
                const u32 raw = value_def(m->values[m->operands[in.args + 1]]);
                while (to[pos] != raw)
                    ++pos;
                ++pos; // the fixed raw handle must dominate its annotation
            }
            to.grow(1);
            memmove(to.data + pos + 1, to.data + pos, (to.count - pos - 1) * sizeof(u32));
            to[pos] = ix;
            in.block = 0;
        }
    }
}

// --- control flow cleanup -------------------------------------------------------------------------------
//
// The front end gives every console block (and every lane-masked memory write) its own blocks, and numbering
// turns some branch conditions into constants. What a driver compiles is smaller without the leftovers:
// - a block that only branches on a condition its predecessor already decided is skipped (each run of
//   lane-masked writes guards every write with the same condition: the guards become one region);
// - branches on constants become plain branches, and blocks nothing reaches any more are dropped;
// - a block whose only predecessor branches to it unconditionally is appended to that predecessor.

static u32 find_pred(const IrModule* m, IrBlock b, IrBlock pred) {
    const Block& blk = m->blocks.data[b];
    for (u32 p = 0; p < blk.pred_count; p++)
        if (m->operands.data[blk.preds + p] == pred)
            return p;
    return ~0u;
}

// Removes predecessor entry `p` of `b` and the phi operands that come with it.
static void remove_pred_entry(IrModule* m, IrBlock b, u32 p) {
    Block& blk = m->blocks[b];
    u32* preds = m->operands.data + blk.preds;
    for (u32 i = p; i + 1 < blk.pred_count; i++)
        preds[i] = preds[i + 1];
    for (u32 k = 0; k < blk.phis.count; k++) {
        Inst& in = m->insts[blk.phis[k]];
        u32* args = m->operands.data + in.args;
        for (u32 i = p; i + 1 < in.arg_count; i++)
            args[i] = args[i + 1];
        in.arg_count--;
        in.block_count--;
    }
    blk.pred_count--;
}

// Adds `pred` to the predecessors of `b`, its phis taking the operands they have for entry `like`. The
// lists move to the end of the operand pool (they are contiguous; phis share the predecessor list).
static void add_pred_like(IrModule* m, IrBlock b, IrBlock pred, u32 like) {
    Block& blk = m->blocks[b];
    u32 n = blk.pred_count;
    u32 preds = m->operands.count;
    m->operands.grow(n + 1);
    memcpy(m->operands.data + preds, m->operands.data + blk.preds, n * sizeof(u32));
    m->operands[preds + n] = pred;
    for (u32 k = 0; k < blk.phis.count; k++) {
        Inst& in = m->insts[blk.phis[k]];
        u32 args = m->operands.count;
        m->operands.grow(n + 1);
        memcpy(m->operands.data + args, m->operands.data + in.args, n * sizeof(u32));
        m->operands[args + n] = m->operands[in.args + like];
        in.args = args;
        in.arg_count = n + 1;
        in.blocks = preds;
        in.block_count = n + 1;
    }
    blk.preds = preds;
    blk.pred_count = n + 1;
}

// Whether condition `c` is decided on the edge from `p` into `into`: 1 true, 0 false, -1 unknown. It is
// when `p` branches on `c`, or when `p` is reached only through a chain of unconditional branches from a
// block that branches on `c`. `*decider` gets the block that branches on `c`.
static int known_on_edge(const IrModule* m, IrBlock p, IrBlock into, IrVal c, IrBlock* decider) {
    for (u32 steps = 0; steps < 16; steps++) {
        const Inst& t = terminator_of(m, p);
        if (t.opcode == IR_OP_CBR) {
            IrBlock a = m->operands.data[t.blocks], b = m->operands.data[t.blocks + 1];
            if (resolve(m, m->operands.data[t.args]) != c || a == b)
                return -1;
            *decider = p;
            return a == into ? 1 : 0;
        }
        const Block& pb = m->blocks.data[p];
        if (t.opcode != IR_OP_BR || pb.pred_count != 1)
            return -1;
        IrBlock q = m->operands.data[pb.preds];
        if (q == p)
            return -1;
        into = p;
        p = q;
    }
    return -1;
}

// An instruction that may run where (and in lanes where) it did not before: plain arithmetic but division
// (undefined by zero), and invariant buffer reads (out of bounds they read zero). Other dx.op calls stay:
// wave operations and derivatives see the lanes that run them. Array loads stay too (an index that is
// only in bounds under the branch is undefined behaviour elsewhere).
static bool can_speculate(const Inst& in) {
    switch (in.opcode) {
    case IR_OP_BINOP:
        return in.sub != IR_UDIV && in.sub != IR_SDIV && in.sub != IR_UREM && in.sub != IR_SREM &&
               in.sub != IR_FDIV && in.sub != IR_FREM;
    case IR_OP_ICMP:
    case IR_OP_FCMP:
    case IR_OP_SELECT:
    case IR_OP_CAST:
    case IR_OP_EXTRACT:
        return true;
    case IR_OP_DXOP:
        return (in.flags & INST_INVARIANT) != 0;
    default:
        return false;
    }
}

// Skips blocks J that branch on a condition their predecessors decide: such a predecessor branches straight
// to the target the condition picks, and the target's phis take for the new edge what they took from J.
// A J with instructions before its branch is skipped only when every predecessor is decided by one block
// D that is J's immediate dominator: J's instructions (pure ones only) move to the end of D, where their
// operands (defined in dominators of J, so in D or its dominators) are available and which dominates all
// their uses. D is J's immediate dominator when it is J's only predecessor, or when J has a predecessor on
// each of D's edges; a J whose only predecessor is reached from D through unconditional branches is not
// moved (the blocks in between dominate J and may define its operands). Loop headers stay (redirecting their back edges could make loops with two
// entries); for every other J the graph stays reducible.
static bool thread_known_branches(IrModule* m) {
    const Dominators& d = m->dom;
    bool changed = false;
    auto merge_single_pred = [&](IrBlock target) {
        if (!target || m->blocks[target].removed || m->blocks[target].pred_count != 1)
            return;
        IrBlock p = m->operands[m->blocks[target].preds];
        if (p == target || m->blocks[p].removed || !m->blocks[p].body.count)
            return;
        Inst& pt = m->insts[m->blocks[p].body.last()];
        if (pt.opcode != IR_OP_BR || m->operands[pt.blocks] != target)
            return;
        Block& pb = m->blocks[p];
        Block& tb = m->blocks[target];
        for (u32 k = 0; k < tb.phis.count; k++) {
            Inst& phi = m->insts[tb.phis[k]];
            forward_value(m, phi.value, m->operands[phi.args]);
            phi.flags |= INST_DEAD;
        }
        tb.phis.clear();
        pt.flags |= INST_DEAD;
        pb.body.pop();
        for (u32 i = 0; i < tb.body.count; i++) {
            m->insts[tb.body[i]].block = p;
            pb.body.push(tb.body[i]);
        }
        const Inst& bt = m->insts[pb.body.last()];
        for (u32 s = 0; s < bt.block_count; s++) {
            Block& sb = m->blocks[m->operands[bt.blocks + s]];
            for (u32 q = 0; q < sb.pred_count; q++)
                if (m->operands[sb.preds + q] == target)
                    m->operands[sb.preds + q] = p;
        }
        tb.body.clear();
        tb.removed = true;
    };
    for (u32 o = 1; o < d.order.count; o++) {
        IrBlock j = d.order[o];
        Block& jb = m->blocks[j];
        if (jb.removed || jb.phis.count || !jb.body.count)
            continue;
        const Inst& t = m->insts[jb.body.last()];
        if (t.opcode != IR_OP_CBR)
            continue;
        IrVal c = resolve(m, m->operands[t.args]);
        IrBlock x = m->operands[t.blocks], y = m->operands[t.blocks + 1];
        if (x == y || x == j || y == j)
            continue;
        bool header = false;
        for (u32 p = 0; p < jb.pred_count && !header; p++)
            header = dominates(d, j, m->operands[jb.preds + p]);
        if (header)
            continue;
        // Instructions to move: then every edge must be decided, by one block.
        bool moves = false, movable = true;
        for (u32 i = 0; i + 1 < jb.body.count && movable; i++) {
            const Inst& in = m->insts[jb.body[i]];
            if (in.flags & INST_DEAD)
                continue;
            moves = true;
            movable = can_speculate(in);
        }
        if (!movable)
            continue;
        if (moves) {
            IrBlock decider = IR_NO_BLOCK;
            bool all = jb.pred_count > 0;
            for (u32 i = 0; i < jb.pred_count && all; i++) {
                IrBlock p = m->operands[jb.preds + i], by = IR_NO_BLOCK;
                int known = known_on_edge(m, p, j, c, &by);
                all = known >= 0 && (decider == IR_NO_BLOCK || by == decider) &&
                      find_pred(m, known ? x : y, p) == ~0u;
                decider = by;
            }
            if (!all || decider == j || (jb.pred_count == 1 && m->operands[jb.preds] != decider))
                continue;
            // Before the decider's branch, in order.
            Block& db = m->blocks[decider];
            u32 branch = db.body.pop();
            for (u32 i = 0; i + 1 < jb.body.count; i++) {
                Inst& in = m->insts[jb.body[i]];
                if (in.flags & INST_DEAD)
                    continue;
                in.block = decider;
                db.body.push(jb.body[i]);
            }
            db.body.push(branch);
            jb.body[0] = jb.body.last();
            jb.body.count = 1;
        }
        for (u32 i = 0; i < m->blocks[j].pred_count;) {
            IrBlock p = m->operands[m->blocks[j].preds + i], by;
            int known = known_on_edge(m, p, j, c, &by);
            IrBlock target = known == 1 ? x : y;
            if (known < 0 || find_pred(m, target, p) != ~0u) {
                i++;
                continue;
            }
            const Inst& pt = terminator_of(m, p);
            for (u32 s = 0; s < pt.block_count; s++) {
                if (m->operands[pt.blocks + s] == j) {
                    m->operands[pt.blocks + s] = target;
                    break;
                }
            }
            add_pred_like(m, target, p, find_pred(m, target, j));
            remove_pred_entry(m, j, i);
            changed = true;
        }
        // A block left without predecessors goes now, so that its targets see their real predecessors (a
        // run of guards threads one after the other). Merging single-predecessor chains inline keeps the
        // distance to the decider O(1) across arbitrarily long runs of guarded stores.
        Block& left = m->blocks[j];
        if (left.pred_count == 0) {
            remove_pred_entry(m, x, find_pred(m, x, j));
            remove_pred_entry(m, y, find_pred(m, y, j));
            m->insts[left.body.last()].flags |= INST_DEAD; // the branch (dead instructions may precede it)
            left.body.clear();
            left.removed = true;
            merge_single_pred(x);
            merge_single_pred(y);
        }
    }
    return changed;
}

// Conditional branches on constants (or to one block twice) become plain branches.
static bool fold_constant_branches(IrModule* m) {
    bool changed = false;
    for (IrBlock b = 0; b < m->blocks.count; b++) {
        Block& blk = m->blocks[b];
        if (blk.removed || !blk.body.count)
            continue;
        Inst& t = m->insts[blk.body.last()];
        if (t.opcode != IR_OP_CBR && t.opcode != IR_OP_SWITCH)
            continue;
        IrVal c = resolve(m, m->operands[t.args]);
        u32 edge = 0;
        if (is_const(m, c)) {
            u64 value = const_bits(m, c);
            edge = t.opcode == IR_OP_CBR ? (value ? 0u : 1u)
                                        : switch_edge(ir_type(m, c), value, m->operands.data + t.cases,
                                                      t.block_count - 1);
        } else if (t.opcode != IR_OP_CBR || m->operands[t.blocks] != m->operands[t.blocks + 1])
            continue;
        IrBlock kept = m->operands[t.blocks + edge];
        // add_edge records one predecessor per edge, even for repeated switch targets.
        for (u32 i = 0; i < t.block_count; i++) {
            if (i == edge)
                continue;
            IrBlock dropped = m->operands[t.blocks + i];
            u32 entry = find_pred(m, dropped, b);
            if (entry != ~0u)
                remove_pred_entry(m, dropped, entry);
        }
        t.opcode = IR_OP_BR;
        t.arg_count = 0;
        m->operands[t.blocks] = kept;
        t.block_count = 1;
        changed = true;
    }
    return changed;
}

// Appends each block whose only predecessor branches to it unconditionally to that predecessor.
static void merge_block_chains(IrModule* m) {
    for (IrBlock a = 0; a < m->blocks.count; a++) {
        if (m->blocks[a].removed)
            continue;
        for (;;) {
            Block& ab = m->blocks[a];
            Inst& t = m->insts[ab.body.last()];
            if (t.opcode != IR_OP_BR)
                break;
            IrBlock b = m->operands[t.blocks];
            Block& bb = m->blocks[b];
            if (b == a || b == 0 || bb.pred_count != 1)
                break;
            for (u32 k = 0; k < bb.phis.count; k++) {
                Inst& phi = m->insts[bb.phis[k]];
                forward_value(m, phi.value, m->operands[phi.args]);
                phi.flags |= INST_DEAD;
            }
            bb.phis.clear();
            t.flags |= INST_DEAD;
            ab.body.pop();
            for (u32 i = 0; i < bb.body.count; i++) {
                m->insts[bb.body[i]].block = a;
                ab.body.push(bb.body[i]);
            }
            const Inst& bt = m->insts[ab.body.last()];
            for (u32 s = 0; s < bt.block_count; s++) {
                Block& sb = m->blocks[m->operands[bt.blocks + s]];
                for (u32 p = 0; p < sb.pred_count; p++)
                    if (m->operands[sb.preds + p] == b)
                        m->operands[sb.preds + p] = a;
            }
            bb.body.clear();
            bb.removed = true;
        }
    }
}

// Marks the blocks reachable from the entry (blocks must be terminated).
static void mark_reachable(IrModule* m, Array<u8>& reachable) {
    Array<u32>& stack = m->work;
    reachable.clear();
    reachable.resize_zeroed(m->blocks.count);
    stack.clear();
    stack.push(0);
    reachable[0] = 1;
    while (stack.count) {
        const Inst& t = terminator_of(m, stack.pop());
        for (u32 s = 0; s < t.block_count; s++) {
            u32 succ = m->operands[t.blocks + s];
            if (!reachable[succ]) {
                reachable[succ] = 1;
                stack.push(succ);
            }
        }
    }
}

// Scalar EXEC skips of short register-only regions lower to
//   if (WaveAnyTrue(p)) r = select(p, new_value, old_r);
// When the wave vote is false every participating lane has p=false. The select
// already preserves old_r for all of them. Only speculate a handful of total
// register ops, never instructions that observe lane participation or resources.
static bool fold_wave_masked_diamonds(IrModule* m) {
    // Excluded pixel helpers can still supply values for another lane's derivatives.
    if (!m->full_wave_votes)
        return false;
    bool changed = false;
    for (IrBlock b = 0; b < m->blocks.count; ++b) {
        Block& head = m->blocks[b];
        if (head.removed || !head.body.count)
            continue;
        Inst& t = m->insts[head.body.last()];
        if (t.opcode != IR_OP_CBR)
            continue;
        const Inst* vote = def_of(m, resolve(m, m->operands[t.args]));
        if (!vote || vote->opcode != IR_OP_DXOP || vote->aux != DXOP_WaveAnyTrue || vote->block != b)
            continue;
        IrVal pred = resolve(m, m->operands[vote->args + 1]);
        IrBlock a = m->operands[t.blocks], z = m->operands[t.blocks + 1];
        if (a == b || z == b || a == z)
            continue;
        const Block& arm = m->blocks[a];
        const Block& join = m->blocks[z];
        if (arm.pred_count != 1 || arm.phis.count || !arm.body.count || !join.phis.count ||
            arm.body.count > 16 || join.pred_count != 2)
            continue;
        const Inst& at = terminator_of(m, a);
        if (at.opcode != IR_OP_BR || m->operands[at.blocks] != z)
            continue;
        bool ok = true;
        for (u32 j = 0; j + 1 < arm.body.count && ok; ++j) {
            const Inst& in = m->insts[arm.body[j]];
            if (in.flags & INST_DEAD)
                continue;
            ok = in.opcode == IR_OP_ICMP || in.opcode == IR_OP_SELECT ||
                 (in.opcode == IR_OP_BINOP && (in.sub == IR_ADD || in.sub == IR_SUB || in.sub == IR_MUL ||
                                               in.sub == IR_AND || in.sub == IR_OR || in.sub == IR_XOR));
        }
        u32 skip = find_pred(m, z, b), take = find_pred(m, z, a);
        if (!ok || skip == ~0u || take == ~0u)
            continue;
        for (u32 j = 0; j < join.phis.count && ok; ++j) {
            const Inst& phi = m->insts[join.phis[j]];
            if (phi.flags & INST_DEAD)
                continue;
            IrVal old = resolve(m, m->operands[phi.args + skip]),
                  v = resolve(m, m->operands[phi.args + take]);
            if (v == old)
                continue;
            const Inst* s = def_of(m, v);
            ok = s && s->opcode == IR_OP_SELECT && resolve(m, m->operands[s->args]) == pred &&
                 resolve(m, m->operands[s->args + 2]) == old;
        }
        if (!ok)
            continue;
        t.opcode = IR_OP_BR;
        t.arg_count = 0;
        t.block_count = 1;
        remove_pred_entry(m, z, skip);
        changed = true;
    }
    return changed;
}

// Evaluate short *uniform constant* integer loops rather than unrolling runtime work.
// A single outside entry, the complete natural loop, and the actual exit edge are
// proved before changing the CFG. No wave op, load, store, barrier, FP operation,
// undefined value, or non-constant branch is executed by this evaluator. Every
// visited iteration reads all phis in parallel. Saturating work budgets merely
// cause the original program, including any loop watchdog, to remain untouched.
static bool fold_constant_loop(IrModule* m, IrBlock h, u32& budget) {
    constexpr u32 max_blocks = 32, max_values = 128;
    IrBlock loop[max_blocks] = {h}, from = IR_NO_BLOCK;
    u32 count = 1;
    auto member = [&](IrBlock b) {
        for (u32 j = 0; j < count; ++j)
            if (loop[j] == b)
                return true;
        return false;
    };
    bool back = false;
    for (u32 i = 0; i < count; ++i) {
        const Block& b = m->blocks[loop[i]];
        for (u32 j = 0; j < b.pred_count; ++j) {
            IrBlock p = m->operands[b.preds + j];
            if (!dominates(m->dom, h, p)) {
                if (loop[i] != h || from != IR_NO_BLOCK)
                    return false;
                from = p;
                continue;
            }
            if (loop[i] == h)
                back = true;
            if (!member(p)) {
                if (count == max_blocks)
                    return false;
                loop[count++] = p;
            }
        }
    }
    if (!back || from == IR_NO_BLOCK)
        return false;
    struct Slot {
        IrVal key;
        u64 bits;
    };
    Slot vars[max_values]{};
    u32 n = 0;
    auto read = [&](IrVal id, u64& bits) {
        id = resolve(m, id);
        if (is_const(m, id) && is_int(ir_type(m, id))) {
            bits = const_bits(m, id);
            return true;
        }
        for (u32 j = 0; j < n; ++j)
            if (vars[j].key == id) {
                bits = vars[j].bits;
                return true;
            }
        return false;
    };
    auto write = [&](IrVal id, u64 bits) {
        for (u32 j = 0; j < n; ++j)
            if (vars[j].key == id) {
                vars[j].bits = bits;
                return true;
            }
        if (n == max_values)
            return false;
        vars[n++] = {id, bits};
        return true;
    };
    IrBlock prev = from, b = h;
    u32 steps = 0;
    while (member(b)) {
        const Block& blk = m->blocks[b];
        u32 cost = 1 + blk.body.count + blk.phis.count;
        if (cost > budget || cost > 512 - steps || blk.phis.count > max_values)
            return false;
        budget -= cost;
        steps += cost;
        u32 edge = find_pred(m, b, prev);
        if (edge == ~0u)
            return false;
        u64 phis[max_values];
        for (u32 j = 0; j < blk.phis.count; ++j) {
            const Inst& phi = m->insts[blk.phis[j]];
            if (!(phi.flags & INST_DEAD) && !read(m->operands[phi.args + edge], phis[j]))
                return false;
        }
        for (u32 j = 0; j < blk.phis.count; ++j) {
            const Inst& phi = m->insts[blk.phis[j]];
            if (!(phi.flags & INST_DEAD) && !write(phi.value, phis[j]))
                return false;
        }
        for (u32 j = 0; j + 1 < blk.body.count; ++j) {
            const Inst& in = m->insts[blk.body[j]];
            if (in.flags & INST_DEAD)
                continue;
            if (!is_int(in.type))
                return false;
            const IrVal* args = m->operands.data + in.args;
            u64 a, c, result;
            if (!in.arg_count || !read(args[0], a))
                return false;
            if (in.opcode == IR_OP_SELECT) {
                if (!read(args[a ? 1 : 2], result))
                    return false;
            } else if (in.opcode == IR_OP_ICMP || in.opcode == IR_OP_BINOP) {
                if (!read(args[1], c))
                    return false;
                if (in.opcode == IR_OP_ICMP)
                    result = eval_icmp((IrPred)in.sub, ir_type(m, args[0]), a, c);
                else if (!fold_int_binop((IrBinOp)in.sub, in.type, a, c, &result))
                    return false;
            } else if (in.opcode == IR_OP_CAST && is_int(ir_type(m, args[0]))) {
                if (!fold_cast((IrCastOp)in.sub, ir_type(m, args[0]), in.type, a, &result))
                    return false;
            } else
                return false;
            if (!write(in.value, result))
                return false;
        }
        const Inst& term = terminator_of(m, b);
        u32 which = 0;
        if (term.opcode == IR_OP_CBR) {
            u64 cond;
            if (!read(m->operands[term.args], cond))
                return false;
            which = cond ? 0u : 1u;
        } else if (term.opcode == IR_OP_SWITCH) {
            IrVal selector = m->operands[term.args];
            u64 value;
            if (term.block_count > budget || term.block_count > 512 - steps || !read(selector, value))
                return false;
            budget -= term.block_count;
            steps += term.block_count;
            which = switch_edge(ir_type(m, selector), value, m->operands.data + term.cases, term.block_count - 1);
        } else if (term.opcode != IR_OP_BR)
            return false;
        prev = b;
        b = m->operands[term.blocks + which];
    }
    // Preserve every other incoming edge to the selected exit. If our new edge
    // would alias another edge, don't attempt to distinguish their phi operands.
    if (b == from || find_pred(m, b, from) != ~0u)
        return false;
    const Inst& pt = terminator_of(m, from);
    u32 slot = ~0u;
    for (u32 j = 0; j < pt.block_count; ++j)
        if (m->operands[pt.blocks + j] == h) {
            if (slot != ~0u)
                return false;
            slot = pt.blocks + j;
        }
    u32 old = find_pred(m, b, prev);
    if (slot == ~0u || old == ~0u)
        return false;
    for (u32 j = 0; j < n; ++j)
        forward_value(m, vars[j].key, get_const(m, ir_type(m, vars[j].key), vars[j].bits));
    m->operands[slot] = b;
    add_pred_like(m, b, from, old);
    mark_reachable(m, m->marks);
    remove_unreachable(m, m->marks.data);
    remove_trivial_phis(m);
    compute_dominators(m, m->dom);
    number_values(m);
    return true;
}

static bool fold_constant_loops(IrModule* m) {
    u32 budget = 8192, changes = 0;
    for (u32 j = 0; j < m->dom.order.count && budget && changes < 16; ++j) {
        IrBlock h = m->dom.order[j];
        const Block& b = m->blocks[h];
        if (!h || b.pred_count < 2)
            continue;
        bool back = false;
        for (u32 i = 0; i < b.pred_count && !back; ++i)
            back = dominates(m->dom, h, m->operands[b.preds + i]);
        if (back && fold_constant_loop(m, h, budget)) {
            ++changes;
            j = ~0u; // reachability, value numbers and traversal order changed
        }
    }
    return changes != 0;
}

// The cleanup above, after numbering (conditions resolved and folded, dominators current). Returns whether
// anything but block merging changed, which can make phis trivial and instructions foldable.
static bool simplify_cfg(IrModule* m) {
    bool changed = fold_constant_branches(m);
    if (changed) {
        mark_reachable(m, m->marks);
        remove_unreachable(m, m->marks.data);
        merge_block_chains(m);
        compute_dominators(m, m->dom);
    }
    bool step = thread_known_branches(m);
    step |= fold_wave_masked_diamonds(m);
    step |= fold_constant_branches(m);
    if (step) {
        mark_reachable(m, m->marks);
        remove_unreachable(m, m->marks.data);
    }
    merge_block_chains(m);
    return changed || step;
}

// --- loop-invariant code motion -------------------------------------------------------------------------
//
// Console loops recompute values that do not change between iterations: descriptor slots, kinds and
// addresses, shadow and directory reads, masks and offsets made of registers set before the loop. Value
// numbering cannot share them (nothing equal dominates the loop), so every iteration runs them again; this
// pass moves them in front of the loop.
//
// Loops are natural loops: a back edge's target (the header) dominates its source. A cycle without such a
// header (an irreducible region) is not a loop here, and nothing moves out of it. An instruction moves when
// it may run where it did not (can_hoist) and each operand is defined outside the loop or by an instruction
// that moved; it goes to the end of the header's immediate dominator D, before D's terminator. D is outside
// the loop and dominates all of it, and a definition outside the loop that dominates a use inside also
// dominates D (it dominates the header, and the header's dominators are D and D's dominators), so operands
// stay available. Moved instructions are speculated: on paths that skip the loop, and in iterations that
// skip their block or leave the loop before it, they now run anyway. That is why only instructions that
// compute the same value anywhere, cannot fault and do nothing but compute it may move; it also makes the
// loop's exits irrelevant (loops left from several places, as console loops are, move like any other).

// can_speculate, and readnone dx.op calls (math, handles, thread and group ids): they read no memory and
// cannot fault. Not derivatives and wave or quad operations: they see the lanes that run them, and the
// lanes in an iteration are not the lanes before the loop once some have left it.
static bool can_hoist(const Inst& in) {
    if (can_speculate(in))
        return true;
    if (in.opcode != IR_OP_DXOP || (in.aux >= DXOP_DerivCoarseX && in.aux <= DXOP_DerivFineY))
        return false;
    const DxilOpInfo* op = dxil_op_info(in.aux);
    return op && dxil_op_ir_attr(op) == IR_OP_READNONE && strncmp(op->op_class, "wave", 4) != 0 &&
           strncmp(op->op_class, "quad", 4) != 0;
}

// Whether the program has a loop: a block with a back edge into it. Needs current dominators.
static bool has_loops(const IrModule* m) {
    const Dominators& d = m->dom;
    for (u32 o = 0; o < d.order.count; o++) {
        const Block& blk = m->blocks.data[d.order[o]];
        for (u32 p = 0; p < blk.pred_count; p++) {
            u32 pred = m->operands.data[blk.preds + p];
            if (d.rpo_index[pred] != ~0u && d.rpo_index[pred] >= o && dominates(d, d.order[o], pred))
                return true;
        }
    }
    return false;
}

// Whether an instruction whose operands are defined in blocks `defs` is invariant in the loop headed by
// `header`: no operand is defined inside it. A definition dominates its uses, so it lies inside the loop
// exactly when the header dominates it (blocks the header dominates outside the loop come after its exits
// and dominate nothing inside).
static bool invariant_in(const Dominators& d, const u32* defs, u32 count, IrBlock header) {
    for (u32 i = 0; i < count; i++)
        if (dominates(d, header, defs[i]))
            return false;
    return true;
}

// Whether loop `outer` is `inner` or holds it (hoist_loop_invariants' forest: parents from loops[n + h]).
static bool loop_holds(const Array<u32>& loops, u32 n, u32 outer, u32 inner) {
    for (u32 l = inner; l != ~0u; l = loops[n + l])
        if (l == outer)
            return true;
    return false;
}

// Many accesses use one base with different small displacements. Hoisting
// each add keeps a family of pointers live across the loop instead of one
// base. Leave 12-bit offsets available for folding into buffer instructions.
static bool cheap_loop_offset(const IrModule* m, const Inst& in) {
    if (in.opcode != IR_OP_BINOP || in.sub != IR_ADD || in.type != IR_I32)
        return false;
    IrVal offset = m->operands[in.args + 1];
    if (!is_const(m, offset) || const_bits(m, offset) > 0xfff)
        return false;
    // Restrict rematerialization to small base indices and view biases.
    // Full-width pointer arithmetic also feeds descriptor lookups: keeping
    // those adds in the loop can pin an entire chain of invariant loads there.
    return (known_bits(m, m->operands[in.args], 2).zero & 0xffff0000u) == 0xffff0000u;
}

// Estimate the work we'd repeat by keeping float results local. Charge the
// whole invariant chain: leaving even a bitcast in the loop can pin many
// expensive users there. This is a relative cost, not a target cycle count.
static u32 repeated_float_cost(const Inst& in) {
    if (in.type != IR_F32 || (in.opcode == IR_OP_CAST && in.sub == IR_BITCAST))
        return 0;
    if (in.opcode == IR_OP_DXOP && in.aux != DXOP_FAbs && in.aux != DXOP_FMin &&
        in.aux != DXOP_FMax && in.aux != DXOP_FMad)
        return 4;
    return 1;
}

// Header phis approximate pressure across the backedge. Allow one unit of
// repeated arithmetic per two carried values above the pressure threshold.
// Estimate before moving anything so the decision doesn't depend on which
// invariant happens to come first. Only the innermost loop pays for a value.
static constexpr u32 loop_pressure_threshold = 32;

static void estimate_loop_costs(IrModule* m, const Array<u32>& loops, Array<u32>& costs) {
    const Dominators& d = m->dom;
    Array<u32>& invariant = m->remap;
    invariant.clear();
    invariant.resize_zeroed(m->values.count);
    costs.clear();
    costs.resize_zeroed(m->blocks.count);
    for (u32 o = 1; o < d.order.count; o++) {
        IrBlock b = d.order[o];
        u32 h = loops[b];
        if (h == ~0u || m->blocks[h].phis.count < loop_pressure_threshold)
            continue;
        const auto& body = m->blocks[b].body;
        for (u32 i = 0; i < body.count; i++) {
            const Inst& in = m->insts[body[i]];
            if ((in.flags & INST_DEAD) || !in.value || in.arg_count > 8 || !can_hoist(in))
                continue;
            // Non-phi definitions precede uses in RPO. Only accept operands
            // outside this loop or already found invariant in the same loop.
            bool fixed = true;
            for (u32 a = 0; a < in.arg_count; a++) {
                IrVal v = resolve(m, m->operands[in.args + a]);
                const Inst* def = def_of(m, v);
                if (def && dominates(d, h, def->block) && invariant[v] != h) {
                    fixed = false;
                    break;
                }
            }
            if (fixed) {
                invariant[in.value] = h;
                costs[h] += repeated_float_cost(in);
            }
        }
    }
}

// Needs current dominators. Returns whether anything moved (equal values may now dominate each other).
//
// One walk builds the loop forest: headers in reverse post order (outer loops first), each marking its body,
// so a block keeps the innermost loop holding it and a header its parent loop (the loop holding it when its
// own turn comes). A second walk takes each instruction of a loop once and moves it out of the outermost
// loop it is invariant in: loops nest, so it is invariant in every loop up to the first one holding one of
// its operands' definitions. Instructions go in reverse post order, so an operand that moves has moved
// before its users, to the same block (earlier in it) or to one dominating theirs.
static bool hoist_loop_invariants(IrModule* m) {
    const Dominators& d = m->dom;
    const u32 none = ~0u;
    u32 n = m->blocks.count;
    // loops[b]: the innermost loop (its header) holding block b; loops[n + h]: the loop holding header h's.
    Array<u32>& loops = m->loops;
    loops.clear();
    loops.grow(2 * n);
    for (u32 i = 0; i < 2 * n; i++)
        loops[i] = none;
    Array<u32>& stack = m->work;
    bool any = false, wide = false;
    for (u32 o = 1; o < d.order.count; o++) { // the entry has no dominator to move into
        IrBlock h = d.order[o];
        const Block& hb = m->blocks[h];
        // The body: the header, then everything that reaches a back edge's source without passing it.
        // A header has a back edge (a block looping to itself has one too).
        bool header = false;
        for (u32 p = 0; p < hb.pred_count && !header; p++) {
            IrBlock src = m->operands[hb.preds + p];
            header = d.rpo_index[src] != none && dominates(d, h, src);
        }
        if (!header)
            continue;
        any = true;
        wide |= hb.phis.count >= loop_pressure_threshold;
        loops[n + h] = loops[h];
        loops[h] = h;
        stack.clear();
        for (u32 p = 0; p < hb.pred_count; p++) {
            IrBlock src = m->operands[hb.preds + p];
            if (d.rpo_index[src] != none && loops[src] != h && dominates(d, h, src)) {
                loops[src] = h;
                stack.push(src);
            }
        }
        while (stack.count) {
            const Block& bb = m->blocks[stack.pop()];
            for (u32 p = 0; p < bb.pred_count; p++) {
                IrBlock q = m->operands[bb.preds + p];
                if (d.rpo_index[q] != none && loops[q] != h) {
                    loops[q] = h;
                    stack.push(q);
                }
            }
        }
    }
    if (!any)
        return false;
    Array<u32>& costs = m->work; // loop discovery no longer needs the stack
    if (wide)
        estimate_loop_costs(m, loops, costs);
    // The blocks instructions move into, for numbering again (number_values' roots).
    Array<u8>& receivers = m->marks;
    receivers.clear();
    receivers.resize_zeroed(n);
    bool changed = false;
    for (u32 o = 1; o < d.order.count; o++) {
        IrBlock b = d.order[o];
        u32 innermost = loops[b];
        if (innermost == none)
            continue;
        u32 pressure = m->blocks[innermost].phis.count;
        bool high_pressure = pressure >= loop_pressure_threshold;
        bool keep_float = high_pressure && costs[innermost] <= (pressure - loop_pressure_threshold) / 2;
        Array<u32>& body = m->blocks[b].body;
        u32 kept = 0;
        for (u32 i = 0; i < body.count; i++) {
            u32 index = body[i];
            Inst& in = m->insts[index];
            IrBlock to = b; // where it goes: before the terminator of the block in front of a loop it leaves
            u32 defs[8];    // the blocks defining its operands (instructions only; more operands: no move)
            u32 def_count = 0;
            if (!(in.flags & INST_DEAD) && in.arg_count <= 8 && can_hoist(in) &&
                !(keep_float && in.type == IR_F32) && !(high_pressure && cheap_loop_offset(m, in))) {
                u32* args = m->operands.data + in.args;
                for (u32 a = 0; a < in.arg_count; a++) {
                    args[a] = resolve(m, args[a]);
                    if (const Inst* def = def_of(m, args[a]))
                        defs[def_count++] = def->block;
                }
                bool invariant = invariant_in(d, defs, def_count, innermost);
                for (u32 l = innermost; l != none && invariant;) {
                    // The block in front of a loop can lie in another loop that does not hold this one (an
                    // exit of that loop enters this one): the instruction would run in every iteration of
                    // it, so it goes there only to leave that loop too.
                    IrBlock up = d.idom[l];
                    u32 outer = loops[up];
                    invariant = outer != none && invariant_in(d, defs, def_count, outer);
                    if (outer != none && !invariant && !loop_holds(loops, n, outer, innermost))
                        break;
                    to = up;
                    l = outer;
                }
            }
            if (to == b) {
                body[kept++] = index;
                continue;
            }
            Array<u32>& dest = m->blocks[to].body;
            u32 branch = dest.pop();
            dest.push(index);
            dest.push(branch);
            in.block = to;
            receivers[to] = 1;
            changed = true;
        }
        body.count = kept;
    }
    return changed;
}

// A register version can have many intervening lane-local users before the next masked write.
// A value consumed only outside p cannot observe the true arm of a nested p && q.
// Unlike simplifying the enclosing select, discarding the inner choice cannot expose
// the other operand of q to a previously masked use. Never infer a lane fact from a vote.
static bool demanded_arm(const IrModule* m, IrVal known, bool truth, IrVal query, bool* arm, u32 depth) {
    if (predicate_fact(m, known, truth, query, arm, 4))
        return true;
    const Inst* op = def_of(m, query);
    if (!depth || !op || op->opcode != IR_OP_BINOP || (op->sub != IR_AND && op->sub != IR_OR))
        return false;
    bool decisive = op->sub == IR_OR;
    for (u32 j = 0; j < 2; ++j) {
        IrVal input = resolve(m, m->operands[op->args + j]);
        if (demanded_arm(m, known, truth, input, arm, depth - 1) && *arm == decisive)
            return true;
    }
    return false;
}

// Work backwards from observations, intersecting the conditions required by *all* uses. A select
// arm adds a fact. Carry demand across forward joins but cut every back edge: a loop can change
// the predicate on the next iteration. Treat a value used by a back edge as unconditionally live.
// Nothing here moves instructions, changes participation, or treats a wave vote as a lane fact.
static void prune_masked_values(IrModule* m) {
    Array<Demand>& demands = m->demands;
    demands.clear();
    demands.resize_zeroed(m->values.count);
    const Demand all = {{}, {}, true};
    auto observe = [&](IrVal v, Demand use) {
        v = resolve(m, v);
        if (m->values[v].kind != IR_VALUE_INST)
            return;
        Demand& d = demands[v];
        if (!d.seen) {
            d = use;
            return;
        }
        u32 keep = 0;
        for (u32 i = 0; i < Demand::limit && d.condition[i]; ++i) {
            for (u32 j = 0; j < Demand::limit && use.condition[j]; ++j) {
                if (d.condition[i] != use.condition[j] || d.truth[i] != use.truth[j])
                    continue;
                d.condition[keep] = d.condition[i];
                d.truth[keep++] = d.truth[i];
                break;
            }
        }
        while (keep < Demand::limit)
            d.condition[keep++] = IR_NONE;
    };
    auto guarded = [](Demand d, IrVal c, bool truth) -> Demand {
        u32 n = 0;
        while (n < Demand::limit - 1 && d.condition[n] && d.condition[n] != c)
            ++n;
        for (; n; --n) {
            d.condition[n] = d.condition[n - 1];
            d.truth[n] = d.truth[n - 1];
        }
        d.condition[0] = c;
        d.truth[0] = truth;
        return d;
    };
    const Dominators& dom = m->dom;
    for (u32 o = 0; o < dom.order.count; ++o) {
        const Block& block = m->blocks[dom.order[o]];
        for (u32 a = 0; a < block.pred_count && block.phis.count; ++a) {
            if (dom.rpo_index[m->operands[block.preds + a]] < o)
                continue;
            for (u32 j = 0; j < block.phis.count; ++j) {
                const Inst& phi = m->insts[block.phis[j]];
                if (!(phi.flags & INST_DEAD))
                    observe(m->operands[phi.args + a], all);
            }
        }
    }
    auto edge = [&](Demand d, IrBlock from, IrBlock to) {
        const Inst& t = terminator_of(m, from);
        if (t.opcode == IR_OP_CBR && m->operands[t.blocks] != m->operands[t.blocks + 1])
            return guarded(d, resolve(m, m->operands[t.args]), m->operands[t.blocks] == to);
        return d;
    };
    for (u32 o = m->dom.order.count; o--;) {
        const Block& block = m->blocks[m->dom.order[o]];
        if (block.removed)
            continue;
        for (u32 j = block.body.count; j--;) {
            Inst& in = m->insts[block.body[j]];
            if (in.flags & INST_DEAD)
                continue;
            Demand d = demands[in.value];
            if (has_side_effects(in))
                d = all;
            if (!d.seen)
                continue;
            const IrVal* args = m->operands.data + in.args;
            if (in.opcode == IR_OP_SELECT) {
                IrVal c = resolve(m, args[0]);
                bool take = false;
                bool known = false;
                for (u32 i = 0; i < Demand::limit && d.condition[i] && !known; ++i)
                    known = demanded_arm(m, d.condition[i], d.truth[i], c, &take, 3);
                if (known) {
                    IrVal arm = resolve(m, args[take ? 1 : 2]);
                    forward_value(m, in.value, arm);
                    in.flags |= INST_DEAD;
                    observe(arm, d);
                    continue;
                }
                observe(c, d);
                observe(args[1], guarded(d, c, true));
                observe(args[2], guarded(d, c, false));
                continue;
            }
            // Memory addresses, shift counts, divisors, wave/quad inputs and derivatives are
            // observations even if their result is subsequently masked. Only propagate through
            // total per-lane calculations. In particular a readnone dx.op need not be lane-local.
            bool local = in.opcode == IR_OP_ICMP || in.opcode == IR_OP_FCMP ||
                         (in.opcode == IR_OP_CAST && in.sub != IR_FPTOUI && in.sub != IR_FPTOSI) ||
                         (in.opcode == IR_OP_BINOP && can_speculate(in)) ||
                         (in.opcode == IR_OP_DXOP &&
                          (in.aux == DXOP_FMad || in.aux == DXOP_FAbs || in.aux == DXOP_FMin ||
                           in.aux == DXOP_FMax || in.aux == DXOP_LegacyF32ToF16 || in.aux == DXOP_LegacyF16ToF32));
            bool shift = in.opcode == IR_OP_BINOP && (in.sub == IR_SHL || in.sub == IR_LSHR || in.sub == IR_ASHR);
            for (u32 a = 0; a < in.arg_count; ++a)
                observe(args[a], local && !(shift && a == 1) ? d : all);
        }
        for (u32 j = 0; j < block.phis.count; ++j) {
            const Inst& phi = m->insts[block.phis[j]];
            Demand d = demands[phi.value];
            if (!d.seen || (phi.flags & INST_DEAD))
                continue;
            for (u32 a = 0; a < phi.arg_count; ++a) {
                IrBlock pred = m->operands[block.preds + a];
                if (dom.rpo_index[pred] < o)
                    observe(m->operands[phi.args + a], edge(d, pred, dom.order[o]));
            }
        }
    }
}

// The console orders -0 below +0 in a minimum or maximum, where the desktop's may give either zero: the
// translator follows each with a select that settles the sign (min_max). Whether `in` is one: where its
// condition holds, both arms are zeros.
static bool settles_zero_sign(const IrModule* m, const Inst& in) {
    if (in.opcode != IR_OP_SELECT || in.type != IR_F32)
        return false;
    auto arg = [&](const Inst* i, u32 a) { return resolve(m, m->operands[i->args + a]); };
    auto zero = [&](IrVal v) { return is_const(m, v) && !(const_bits(m, v) & 0x7FFFFFFF); };
    auto bits_of = [&](IrVal f) { // the register a float was made from, or the float itself
        const Inst* d = def_of(m, f);
        return d && d->opcode == IR_OP_CAST && d->sub == IR_BITCAST ? arg(d, 0) : f;
    };
    auto binop = [&](IrVal v, u32 sub) -> const Inst* {
        const Inst* d = def_of(m, v);
        return d && d->opcode == IR_OP_BINOP && d->sub == sub ? d : nullptr;
    };
    const Inst* test = def_of(m, arg(&in, 0));
    const Inst* r = def_of(m, arg(&in, 2));
    if (!test || test->opcode != IR_OP_ICMP || test->sub != IR_ICMP_EQ || !r || r->opcode != IR_OP_DXOP ||
        (r->aux != DXOP_FMin && r->aux != DXOP_FMax))
        return false;
    IrVal a = arg(r, 1), b = arg(r, 2), settled = arg(&in, 1);
    if (zero(a) || zero(b)) // the other one is the opposite zero
        return zero(settled) && zero(arg(test, 1)) && bits_of(arg(test, 0)) == bits_of(zero(a) ? b : a);
    const Inst* magnitude = binop(arg(test, 0), IR_AND);
    const Inst* either = magnitude ? binop(arg(magnitude, 0), IR_OR) : nullptr;
    IrVal sign = bits_of(settled);
    const Inst* both = binop(sign, IR_AND);
    if (!both)
        both = binop(sign, IR_OR);
    auto of_both = [&](const Inst* i) {
        IrVal p = bits_of(arg(i, 0)), q = bits_of(arg(i, 1)), u = bits_of(a), v = bits_of(b);
        return (p == u && q == v) || (p == v && q == u);
    };
    return either && both && is_const(m, arg(magnitude, 1)) &&
           const_bits(m, arg(magnitude, 1)) == 0x7FFFFFFF && is_const(m, arg(test, 1)) &&
           !const_bits(m, arg(test, 1)) && of_both(either) && of_both(both);
}

// Drops the selects that settle a zero's sign (settles_zero_sign) where nothing can tell: works back from
// what the program does, marking the values some use of which depends on the sign of a zero in them. An
// unmarked value may change from one zero to the other, which reaches only other unmarked values.
static void drop_unseen_zero_signs(IrModule* m) {
    // A product seen only where a select found it has no zero factor (mul_legacy) shows the sign of a zero
    // in factor 0 or 1 alone (SEEN_FACTOR << factor), if the select doesn't test that one.
    enum : u8 { REACHED = 1, SEEN = 2, SEEN_FACTOR = 4 };
    Array<u8>& marks = m->marks;
    marks.clear();
    marks.resize_zeroed(m->values.count);
    Array<u32>& work = m->work;
    work.clear();
    auto mark = [&](IrVal v, u32 how) {
        v = resolve(m, v);
        if (m->values[v].kind != IR_VALUE_INST || (marks[v] | how | REACHED) == marks[v])
            return;
        marks[v] |= how | REACHED;
        work.push(value_def(m->values[v]));
    };
    auto tests_zero = [&](IrVal c, IrVal v) {
        const Inst* d = def_of(m, resolve(m, c));
        if (!d || d->opcode != IR_OP_FCMP || d->sub != IR_FCMP_OEQ)
            return false;
        IrVal a = resolve(m, m->operands[d->args]), b = resolve(m, m->operands[d->args + 1]);
        return a == v && is_const(m, b) && !(const_bits(m, b) & 0x7FFFFFFF);
    };
    // mul_legacy emits one comparison or an OR of two. Don't recursively expand shared OR trees.
    auto guards_factor = [&](IrVal c, IrVal v) {
        const Inst* d = def_of(m, c);
        if (d && d->opcode == IR_OP_BINOP && d->sub == IR_OR)
            return tests_zero(m->operands[d->args], v) || tests_zero(m->operands[d->args + 1], v);
        return tests_zero(c, v);
    };
    F32AnalysisCache cache;
    // Whether `v` hides the sign of a zero added to it (never -0.0 and never -subnormal under FTZ,
    // and invariant under every rewrite below because F32Range unions select arms conservatively).
    auto hides = [&](IrVal v) { return f32_range(m, v, 8, cache.range).hides_nz; };
    // Whether `(+-0.0) - v` hides the sign of zero on the LHS: `v` is never +0.0 and never +subnormal.
    auto hides_sub_lhs = [&](IrVal v) {
        v = resolve(m, v);
        if (ir_type(m, v) != IR_F32)
            return false;
        if (is_const(m, v)) {
            u32 bits = (u32)const_bits(m, v);
            return (bits >> 31) != 0 || (bits & 0x7F800000u) != 0;
        }
        F32Range rng = f32_range(m, v, 8, cache.range);
        return rng.lo >= k_f32_min_normal || rng.hi <= -k_f32_min_normal;
    };
    for (u32 b = 0; b < m->blocks.count; b++) {
        const Array<u32>& body = m->blocks[b].body;
        for (u32 i = 0; i < body.count; i++) {
            u32 index = body[i];
            if (!(m->insts[index].flags & INST_DEAD) && has_side_effects(m->insts[index]))
                work.push(index);
        }
    }
    while (work.count) {
        const Inst& in = m->insts[work.pop()];
        const IrVal* args = m->operands.data + in.args;
        u32 how = has_side_effects(in) ? (u32)SEEN : marks[in.value], seen = how & SEEN;
        if (in.opcode == IR_OP_SELECT) {
            if (!seen && settles_zero_sign(m, in)) {
                mark(args[2], 0);
                continue;
            }
            mark(args[0], SEEN);
            mark(args[1], seen);
            IrVal other = resolve(m, args[2]);
            const Inst* product = def_of(m, other);
            if (seen && product && product->opcode == IR_OP_BINOP && product->sub == IR_FMUL) {
                seen = 0;
                for (u32 a = 0; a < 2; a++) {
                    if (!guards_factor(resolve(m, args[0]), resolve(m, m->operands[product->args + a])))
                        seen |= SEEN_FACTOR << a;
                }
            }
            mark(other, seen);
            continue;
        }
        for (u32 a = 0; a < in.arg_count; a++) {
            u32 use = SEEN;
            if (in.opcode == IR_OP_FCMP ||
                (in.opcode == IR_OP_CAST && (in.sub == IR_FPTOUI || in.sub == IR_FPTOSI)))
                use = 0;
            else if (in.opcode == IR_OP_PHI ||
                     (in.opcode == IR_OP_CAST &&
                      (in.sub == IR_BITCAST || in.sub == IR_FPEXT || in.sub == IR_FPTRUNC)))
                use = seen;
            else if (in.opcode == IR_OP_BINOP && in.sub == IR_FADD)
                use = hides(args[!a]) ? 0 : seen;
            else if (in.opcode == IR_OP_BINOP && in.sub == IR_FSUB)
                use = (a ? hides(args[0]) : hides_sub_lhs(args[1])) ? 0 : seen;
            else if (in.opcode == IR_OP_BINOP && in.sub == IR_FMUL)
                use = resolve(m, args[0]) == resolve(m, args[1])
                          ? 0
                          : (seen || (how & (SEEN_FACTOR << a)) ? SEEN : 0);
            else if (in.opcode == IR_OP_BINOP && in.sub == IR_AND) {
                IrVal mask = resolve(m, args[!a]);
                use = in.type == IR_I32 && is_const(m, mask) && !(const_bits(m, mask) >> 31) ? 0 : SEEN;
            } else if (in.opcode == IR_OP_BINOP && in.sub == IR_FDIV && !a)
                use = seen;
            else if (in.opcode == IR_OP_DXOP &&
                     (in.aux == DXOP_FAbs || in.aux == DXOP_Exp || in.aux == DXOP_Log || in.aux == DXOP_Cos ||
                      in.aux == DXOP_Frc))
                use = 0;
            else if (in.opcode == IR_OP_DXOP && a > 2 &&
                     (in.aux == DXOP_Sample || in.aux == DXOP_SampleBias || in.aux == DXOP_SampleLevel ||
                      in.aux == DXOP_SampleGrad || in.aux == DXOP_SampleCmp ||
                      in.aux == DXOP_SampleCmpLevelZero || in.aux == DXOP_TextureGather ||
                      in.aux == DXOP_TextureGatherCmp)) {
                // Cubemap face selection at (0, 0, +-0) observes the sign bit of zero; non-cube
                // texture addressing and compare operations treat -0.0 and +0.0 identically.
                const Inst* hd = in.arg_count >= 2 ? def_of(m, resolve(m, args[1])) : nullptr;
                u32 props[2] = {};
                if (hd && hd->opcode == IR_OP_DXOP && hd->aux == DXOP_AnnotateHandle && hd->arg_count == 3 &&
                    ir_const_fields(m, m->operands[hd->args + 2], props, 2) == 2) {
                    u32 kind = props[0] & 0xFFu;
                    if (kind != DXIL_KIND_TEXTURECUBE && kind != DXIL_KIND_TEXTURECUBEARRAY)
                        use = 0;
                }
            }
            else if (in.opcode == IR_OP_DXOP && (in.aux == DXOP_FMad || in.aux == DXOP_Fma)) {
                IrVal m0 = resolve(m, args[1]), m1 = resolve(m, args[2]);
                if (a == 1 || a == 2)
                    use = (m0 == m1 || hides(args[3])) ? 0 : seen;
                else if (a == 3) {
                    F32Range ra = f32_range(m, m0, 8, cache.range);
                    F32Range rb = (m0 == m1) ? ra : f32_range(m, m1, 8, cache.range);
                    use = f32_range_mul(ra, rb, m0 == m1).hides_nz ? 0 : seen;
                } else
                    use = seen;
            }
            else if (in.opcode == IR_OP_DXOP && in.aux == DXOP_FMax) {
                F32Range other = a >= 1 && a <= 2 ? f32_range(m, args[3 - a], 8, cache.range) : f32_range_unknown();
                use = (other.never_nan && other.lo >= k_f32_min_normal) ? 0 : seen;
            } else if (in.opcode == IR_OP_DXOP && in.aux == DXOP_FMin) {
                F32Range other = a >= 1 && a <= 2 ? f32_range(m, args[3 - a], 8, cache.range) : f32_range_unknown();
                use = (other.never_nan && other.hi <= -k_f32_min_normal) ? 0 : seen;
            } else if (in.opcode == IR_OP_DXOP &&
                       (in.aux == DXOP_Saturate || in.aux == DXOP_Sqrt || in.aux == DXOP_Sin ||
                        in.aux == DXOP_Round_ne || in.aux == DXOP_Round_ni || in.aux == DXOP_Round_pi ||
                        in.aux == DXOP_Round_z))
                use = seen;
            mark(args[a], use);
        }
    }
    auto is_f32_arith = [&](IrVal v) {
        const Inst* d = def_of(m, v);
        if (!d || d->type != IR_F32)
            return false;
        if (d->opcode == IR_OP_BINOP)
            return d->sub >= IR_FADD;
        if (d->opcode == IR_OP_DXOP)
            return d->aux == DXOP_FMad || d->aux == DXOP_Fma || d->aux == DXOP_Saturate ||
                   d->aux == DXOP_Sqrt || d->aux == DXOP_Rsqrt || d->aux == DXOP_Exp || d->aux == DXOP_Log ||
                   d->aux == DXOP_Sin || d->aux == DXOP_Cos;
        return false;
    };
    constexpr u32 k_fin = IR_F32_NEVER_NAN | IR_F32_NEVER_INF;
    for (u32 b = 0; b < m->blocks.count; b++) {
        const Array<u32>& body = m->blocks[b].body;
        for (u32 i = 0; i < body.count; i++) {
            Inst& in = m->insts[body[i]];
            if (in.flags & INST_DEAD)
                continue;
            bool zsign_unseen = marks[in.value] == REACHED;
            // Drop `fadd(arith, +0.0)` emitted for mul_legacy(|k| >= 1.0) when zero sign is unobserved.
            // Because `arith` is a float op in the same FP mode, NaNs are already quieted and FTZ
            // denormals are already flushed.
            if (zsign_unseen && in.opcode == IR_OP_BINOP && in.sub == IR_FADD && in.type == IR_F32) {
                IrVal a0 = resolve(m, m->operands[in.args]);
                IrVal a1 = resolve(m, m->operands[in.args + 1]);
                if (is_const(m, a1) && const_bits(m, a1) == 0 && is_f32_arith(a0)) {
                    forward_value(m, in.value, a0);
                    in.flags |= INST_DEAD;
                    continue;
                }
                if (is_const(m, a0) && const_bits(m, a0) == 0 && is_f32_arith(a1)) {
                    forward_value(m, in.value, a1);
                    in.flags |= INST_DEAD;
                    continue;
                }
            }
            if (in.opcode != IR_OP_SELECT)
                continue;
            if (zsign_unseen && settles_zero_sign(m, in)) {
                forward_value(m, in.value, resolve(m, m->operands[in.args + 2]));
                in.flags |= INST_DEAD;
                continue;
            }
            if (in.type != IR_F32)
                continue;
            IrVal arm1 = resolve(m, m->operands[in.args + 1]);
            if (!is_const(m, arm1) || (const_bits(m, arm1) & 0x7FFFFFFFu))
                continue;
            IrVal arm2 = resolve(m, m->operands[in.args + 2]);
            const Inst* prod = def_of(m, arm2);
            if (!prod || prod->opcode != IR_OP_BINOP || prod->sub != IR_FMUL)
                continue;
            IrVal fa = resolve(m, m->operands[prod->args]);
            IrVal fb = resolve(m, m->operands[prod->args + 1]);
            IrVal cond = resolve(m, m->operands[in.args]);
            IrVal tz_a = IR_NONE, tz_b = IR_NONE;
            const Inst* cd = def_of(m, cond);
            if (cd && cd->opcode == IR_OP_BINOP && cd->sub == IR_OR) {
                IrVal c0 = resolve(m, m->operands[cd->args]);
                IrVal c1 = resolve(m, m->operands[cd->args + 1]);
                if (tests_zero(c0, fa) && tests_zero(c1, fb)) {
                    tz_a = c0;
                    tz_b = c1;
                } else if (tests_zero(c0, fb) && tests_zero(c1, fa)) {
                    tz_a = c1;
                    tz_b = c0;
                } else
                    continue;
            } else if (!tests_zero(cond, fa) && !tests_zero(cond, fb))
                continue;
            u32 pa = f32_props(m, fa, 6, cache), pb = f32_props(m, fb, 6, cache);
            constexpr u32 k_fin_nn = k_fin | IR_F32_NONNEG | IR_F32_NEVER_NEG_ZERO;
            constexpr u32 k_pos_norm = IR_F32_NORMAL_NZ | IR_F32_NONNEG;
            bool fa_fin = (pa & k_fin) == k_fin;
            bool fb_fin = (pb & k_fin) == k_fin;
            bool fa_nnz = (pa & IR_F32_NORMAL_NZ) != 0;
            bool fb_nnz = (pb & IR_F32_NORMAL_NZ) != 0;
            bool fa_fin_nn = (pa & k_fin_nn) == k_fin_nn;
            bool fb_fin_nn = (pb & k_fin_nn) == k_fin_nn;
            // Even when zero sign is observed, these combinations match mul_legacy bit-exactly
            // (including +0.0 vs -0.0 and FTZ/denorm modes) without a zero guard.
            if ((fa_nnz && fb_nnz) || (fa_fin_nn && fb_fin_nn) ||
                ((pa & k_pos_norm) == k_pos_norm && hides(fb)) ||
                ((pb & k_pos_norm) == k_pos_norm && hides(fa))) {
                forward_value(m, in.value, arm2);
                in.flags |= INST_DEAD;
                continue;
            }
            if (!zsign_unseen) {
                if (tz_a != IR_NONE) {
                    if (fa_nnz || (fb_fin_nn && hides(fa)))
                        m->operands[in.args] = tz_b;
                    else if (fb_nnz || (fa_fin_nn && hides(fb)))
                        m->operands[in.args] = tz_a;
                }
                continue;
            }
            // With both factors finite, or with either factor normal finite non-zero (|x| >= 2^-126,
            // non-zero even under FTZ), a*b matches mul_legacy for every 32-bit float input except
            // possibly the sign of a zero result, which is unobserved here (marks == REACHED).
            // With one finite (possibly-zero) factor `a`, testing `a == 0` still preserves 0*Inf/NaN -> +0.
            if ((fa_fin && fb_fin) || fa_nnz || fb_nnz) {
                forward_value(m, in.value, arm2);
                in.flags |= INST_DEAD;
            } else if (tz_a != IR_NONE) {
                if (fa_fin)
                    m->operands[in.args] = tz_a;
                else if (fb_fin)
                    m->operands[in.args] = tz_b;
            }
        }
    }
    // Unwrap sign-only mul_legacy selects and `fadd(arith, +0.0)` inside -0.0-oblivious consumers even
    // when another use still observes the sign of zero, removing the select/fadd from the consumer's chain.
    auto unwrap_sign_only = [&](IrVal v) -> IrVal {
        v = resolve(m, v);
        const Inst* d = def_of(m, v);
        if (!d || d->type != IR_F32)
            return IR_NONE;
        if (d->opcode == IR_OP_BINOP && d->sub == IR_FADD) {
            IrVal a0 = resolve(m, m->operands[d->args]);
            IrVal a1 = resolve(m, m->operands[d->args + 1]);
            if (is_const(m, a1) && const_bits(m, a1) == 0 && is_f32_arith(a0))
                return a0;
            if (is_const(m, a0) && const_bits(m, a0) == 0 && is_f32_arith(a1))
                return a1;
            return IR_NONE;
        }
        if (d->opcode != IR_OP_SELECT)
            return IR_NONE;
        IrVal arm1 = resolve(m, m->operands[d->args + 1]);
        if (!is_const(m, arm1) || (const_bits(m, arm1) & 0x7FFFFFFFu))
            return IR_NONE;
        IrVal arm2 = resolve(m, m->operands[d->args + 2]);
        const Inst* prod = def_of(m, arm2);
        if (!prod || prod->opcode != IR_OP_BINOP || prod->sub != IR_FMUL)
            return IR_NONE;
        IrVal fa = resolve(m, m->operands[prod->args]);
        IrVal fb = resolve(m, m->operands[prod->args + 1]);
        IrVal cond = resolve(m, m->operands[d->args]);
        const Inst* cd = def_of(m, cond);
        bool matches = false;
        if (cd && cd->opcode == IR_OP_BINOP && cd->sub == IR_OR) {
            IrVal c0 = resolve(m, m->operands[cd->args]);
            IrVal c1 = resolve(m, m->operands[cd->args + 1]);
            matches = (tests_zero(c0, fa) && tests_zero(c1, fb)) ||
                      (tests_zero(c0, fb) && tests_zero(c1, fa));
        } else {
            matches = tests_zero(cond, fa) || tests_zero(cond, fb);
        }
        if (!matches)
            return IR_NONE;
        u32 pa = f32_props(m, fa, 6, cache), pb = f32_props(m, fb, 6, cache);
        if (((pa & k_fin) == k_fin && (pb & k_fin) == k_fin) || (pa & IR_F32_NORMAL_NZ) ||
            (pb & IR_F32_NORMAL_NZ))
            return arm2;
        return IR_NONE;
    };
    for (u32 b = 0; b < m->blocks.count; b++) {
        const Array<u32>& body = m->blocks[b].body;
        for (u32 i = 0; i < body.count; i++) {
            Inst& in = m->insts[body[i]];
            if (in.flags & INST_DEAD)
                continue;
            if (in.opcode == IR_OP_FCMP && in.arg_count == 2 && ir_type(m, m->operands[in.args]) == IR_F32) {
                for (u32 a = 0; a < 2; a++)
                    if (IrVal inner = unwrap_sign_only(m->operands[in.args + a]))
                        m->operands[in.args + a] = inner;
            } else if (in.opcode == IR_OP_BINOP && in.type == IR_F32 && in.sub == IR_FADD) {
                if (hides(m->operands[in.args + 1])) {
                    if (IrVal inner = unwrap_sign_only(m->operands[in.args]))
                        m->operands[in.args] = inner;
                }
                if (hides(m->operands[in.args])) {
                    if (IrVal inner = unwrap_sign_only(m->operands[in.args + 1]))
                        m->operands[in.args + 1] = inner;
                }
            } else if (in.opcode == IR_OP_BINOP && in.type == IR_F32 && in.sub == IR_FSUB) {
                if (hides_sub_lhs(m->operands[in.args + 1])) {
                    if (IrVal inner = unwrap_sign_only(m->operands[in.args]))
                        m->operands[in.args] = inner;
                }
                if (hides(m->operands[in.args])) {
                    if (IrVal inner = unwrap_sign_only(m->operands[in.args + 1]))
                        m->operands[in.args + 1] = inner;
                }
            } else if (in.opcode == IR_OP_DXOP && in.type == IR_F32 && in.aux == DXOP_FAbs &&
                       in.arg_count == 2) {
                if (IrVal inner = unwrap_sign_only(m->operands[in.args + 1]))
                    m->operands[in.args + 1] = inner;
            } else if (in.opcode == IR_OP_DXOP && in.type == IR_F32 &&
                       (in.aux == DXOP_FMad || in.aux == DXOP_Fma) && in.arg_count == 4) {
                IrVal c = m->operands[in.args + 3];
                if (hides(c)) {
                    IrVal m0 = m->operands[in.args + 1], m1 = m->operands[in.args + 2];
                    if ((f32_props(m, m1, 6, cache) & k_fin) == k_fin) {
                        if (IrVal inner = unwrap_sign_only(m0))
                            m->operands[in.args + 1] = inner;
                    }
                    if ((f32_props(m, m0, 6, cache) & k_fin) == k_fin) {
                        if (IrVal inner = unwrap_sign_only(m1))
                            m->operands[in.args + 2] = inner;
                    }
                }
            }
        }
    }
}

// Rewrites `(a == 0.0) || (b == 0.0)` on f32 values to `FMin(FAbs(a), FAbs(b)) == 0.0`.
// Bit-exact for every IEEE-754 pair (including NaN, Inf, +-0, and both FTZ and denorm-preserve modes)
// because DXIL FMin is minNum (skips NaN, so min(|0|, |NaN|) == +0.0 and min(|NaN|, |nz|) == |nz| > 0).
// Eliminates one v_cmp_eq_f32, the s_nor_b64/b32, the SALU-to-VALU stall, and 4-6 SGPRs per mul_legacy.
static void compact_legacy_mul_guards(IrModule* m) {
    auto zero_test_operand = [&](IrVal c) -> IrVal {
        const Inst* d = def_of(m, resolve(m, c));
        if (!d || d->opcode != IR_OP_FCMP || d->sub != IR_FCMP_OEQ)
            return IR_NONE;
        IrVal a = resolve(m, m->operands[d->args]);
        IrVal b = resolve(m, m->operands[d->args + 1]);
        if (ir_type(m, a) != IR_F32)
            return IR_NONE;
        if (is_const(m, b) && !(const_bits(m, b) & 0x7FFFFFFFu) && !is_const(m, a))
            return a;
        if (is_const(m, a) && !(const_bits(m, a) & 0x7FFFFFFFu) && !is_const(m, b))
            return b;
        return IR_NONE;
    };
    IrVal k_fabs = IR_NONE, k_fmin = IR_NONE, k_zero = IR_NONE;
    Array<u32> new_body{};
    for (IrBlock b = 0; b < m->blocks.count; b++) {
        u32 n = m->blocks[b].body.count;
        bool any = false;
        for (u32 i = 0; i < n; i++) {
            const Inst& in = m->insts[m->blocks[b].body[i]];
            if ((in.flags & INST_DEAD) || in.opcode != IR_OP_BINOP || in.sub != IR_OR || in.type != IR_I1)
                continue;
            IrVal fa = zero_test_operand(m->operands[in.args]);
            IrVal fb = zero_test_operand(m->operands[in.args + 1]);
            if (fa != IR_NONE && fb != IR_NONE && fa != fb) {
                any = true;
                break;
            }
        }
        if (!any)
            continue;
        if (k_fabs == IR_NONE) {
            k_fabs = ir_const_i32(m, DXOP_FAbs);
            k_fmin = ir_const_i32(m, DXOP_FMin);
            k_zero = ir_const_f32(m, 0);
        }
        new_body.clear();
        auto emit_in = [&](IrOpcode op, IrType type, u8 sub, u32 aux, IrType overload, const IrVal* args,
                           u32 count) -> IrVal {
            Inst ni = {.opcode = op, .type = type, .sub = sub, .overload = overload, .block = b,
                       .aux = aux, .arg_count = count};
            u32 nidx = append_inst(m, ni, args);
            IrVal nv = new_value(m, IR_VALUE_INST, type, 0, nidx);
            m->insts[nidx].value = nv;
            new_body.push(nidx);
            return nv;
        };
        auto abs_val = [&](IrVal v) -> IrVal {
            const Inst* d = def_of(m, v);
            if (d && d->opcode == IR_OP_DXOP && d->aux == DXOP_FAbs)
                return v;
            IrVal args[2] = {k_fabs, v};
            return emit_in(IR_OP_DXOP, IR_F32, 0, DXOP_FAbs, IR_F32, args, 2);
        };
        for (u32 i = 0; i < n; i++) {
            u32 idx = m->blocks[b].body[i];
            const Inst& in = m->insts[idx];
            if (!(in.flags & INST_DEAD) && in.opcode == IR_OP_BINOP && in.sub == IR_OR && in.type == IR_I1) {
                IrVal fa = zero_test_operand(m->operands[in.args]);
                IrVal fb = zero_test_operand(m->operands[in.args + 1]);
                if (fa != IR_NONE && fb != IR_NONE && fa != fb) {
                    IrVal old_val = in.value;
                    IrVal aa = abs_val(fa);
                    IrVal ab = abs_val(fb);
                    IrVal min_args[3] = {k_fmin, aa, ab};
                    IrVal mn = emit_in(IR_OP_DXOP, IR_F32, 0, DXOP_FMin, IR_F32, min_args, 3);
                    IrVal cmp_args[2] = {mn, k_zero};
                    IrVal cmp = emit_in(IR_OP_FCMP, IR_I1, IR_FCMP_OEQ, 0, IR_VOID, cmp_args, 2);
                    forward_value(m, old_val, cmp);
                    m->insts[idx].flags |= INST_DEAD;
                    continue;
                }
            }
            new_body.push(idx);
        }
        m->blocks[b].body.clear();
        memcpy(m->blocks[b].body.grow(new_body.count), new_body.data, new_body.count * sizeof(u32));
    }
    new_body.release();
}

// Scalar control often observes an elected lane's word only through a
// bit test. OR distributes over a uniform mask, so vote on that predicate
// instead of communicating 32 bits and rebuilding the predicate afterwards.
// Match only adjacent live instructions: no change of wave participation,
// and the mask must already be available at the old reduction. Both senses
// of the test can share one vote. Any escaping data use keeps the word.
static void project_wave_tests(IrModule* m, const Array<u8>& uses) {
    auto constant = [&](IrVal v, u32 k) { return is_const(m, v) && const_bits(m, v) == k; };
    for (IrBlock b = 0; b < m->blocks.count; ++b) {
        const auto& body = m->blocks[b].body;
        for (u32 j = 0; j < body.count; ++j) {
            Inst& r = m->insts[body[j]];
            if (!(r.flags & INST_LIVE) || r.opcode != IR_OP_DXOP || r.aux != DXOP_WaveActiveBit ||
                r.overload != IR_I32 || uses[r.value] != 1 || !constant(m->operands[r.args + 2], 1))
                continue;
            u32 next = j + 1;
            auto take = [&]() -> Inst* {
                while (next < body.count) {
                    Inst& i = m->insts[body[next++]];
                    if (i.flags & INST_LIVE)
                        return &i;
                }
                return nullptr;
            };
            Inst* a = take();
            if (!a || a->opcode != IR_OP_BINOP || a->sub != IR_AND || uses[a->value] > 2)
                continue;
            IrVal* args = m->operands.data + a->args;
            if (args[0] != r.value && args[1] != r.value)
                continue;
            IrVal mask = args[args[0] == r.value];
            const Inst* rev = def_of(m, mask);
            if (!is_const(m, mask) && !(rev && rev->opcode == IR_OP_DXOP && rev->aux == DXOP_Bfrev &&
                                        is_const(m, m->operands[rev->args + 1])))
                continue;
            auto test = [&](Inst* i) {
                return i && i->opcode == IR_OP_ICMP && (i->sub == IR_ICMP_EQ || i->sub == IR_ICMP_NE) &&
                       m->operands[i->args] == a->value && constant(m->operands[i->args + 1], 0);
            };
            Inst* z = take();
            Inst* inv = uses[a->value] == 2 ? take() : nullptr;
            if (!test(z) || (uses[a->value] == 2 && (!test(inv) || inv->sub == z->sub)))
                continue;

            u32 vote = z->sub == IR_ICMP_NE ? DXOP_WaveAnyTrue : DXOP_WaveAllTrue;
            r.opcode = IR_OP_BINOP;
            r.sub = IR_AND;
            r.aux = 0;
            r.overload = IR_VOID;
            r.arg_count = 2;
            m->operands[r.args] = m->operands[r.args + 1];
            m->operands[r.args + 1] = mask;
            a->opcode = IR_OP_ICMP;
            a->sub = z->sub;
            m->values[a->value].type = a->type = IR_I1;
            args[0] = r.value;
            args[1] = m->operands[z->args + 1];
            z->opcode = IR_OP_DXOP;
            z->sub = 0;
            z->aux = vote;
            m->operands[z->args] = ir_const_i32(m, vote);
            m->operands[z->args + 1] = a->value;
            if (inv) {
                inv->opcode = IR_OP_BINOP;
                inv->sub = IR_XOR;
                m->operands[inv->args] = z->value;
                m->operands[inv->args + 1] = ir_const_bool(m, true);
            }
            // The new constants may not have been live before projection.
            if (m->remap.count < m->values.count)
                m->remap.resize_zeroed(m->values.count);
            m->remap[m->operands[z->args]] = 1;
            if (inv)
                m->remap[m->operands[inv->args + 1]] = 1;
        }
    }
}

// Dead code removal and the final layout in one go: marks what side effects and terminators need
// (resolving operands on the way), then keeps only marked instructions, drops removed blocks and
// renumbers values densely: referenced constants and undefs first (in creation order), then instruction
// results in block order.
static void sweep_and_compact(IrModule* m) {
    Array<u32>& map = m->remap; // old value id -> new; first a "referenced" flag for non-instructions
    map.clear();
    map.resize_zeroed(m->values.count);
    Array<u8>& uses = m->marks;
    uses.clear();
    if (m->full_wave_votes)
        uses.resize_zeroed(m->values.count);
    bool has_word_vote = false;
    Array<u32>& work = m->work;
    work.clear();
    for (u32 b = 0; b < m->blocks.count; b++) {
        Block& blk = m->blocks[b];
        for (u32 i = 0; i < blk.body.count; i++) {
            Inst& in = m->insts[blk.body[i]];
            if (!(in.flags & INST_DEAD) && has_side_effects(in)) {
                in.flags |= INST_LIVE;
                work.push(blk.body[i]);
            }
        }
    }
    while (work.count) {
        const Inst& in = m->insts[work.pop()];
        u32* args = m->operands.data + in.args;
        for (u32 a = 0; a < in.arg_count; a++) {
            IrVal v = resolve_compress(m, args[a]);
            args[a] = v;
            const Value& val = m->values[v];
            if (val.kind != IR_VALUE_INST) {
                map[v] = 1;
                continue;
            }
            Inst& def = m->insts[value_def(val)];
            if (m->full_wave_votes && uses[v] < 3)
                ++uses[v];
            if (!(def.flags & INST_LIVE)) {
                has_word_vote |= def.opcode == IR_OP_DXOP && def.aux == DXOP_WaveActiveBit;
                def.flags |= INST_LIVE;
                work.push(value_def(val));
            }
        }
    }

    if (has_word_vote && m->full_wave_votes)
        project_wave_tests(m, uses);

    // Compact the referenced constants and undefs in place, in creation order. The mark already
    // distinguishes them from instructions. After this only their old IDs (in map) are needed.
    u32 next_value = 1;
    map[IR_NONE] = IR_NONE;
    for (u32 v = 1; v < m->values.count; v++) {
        if (map[v]) {
            if (next_value != v)
                m->values[next_value] = m->values[v];
            map[v] = next_value++;
        }
    }
    m->values.count = next_value;

    // Blocks go in reverse post order from the entry: each block after its dominators and a loop's body
    // after its header, the layout DXC writes and drivers expect (blocks in creation order, with branch
    // regions placed where the front end made them, cost the NVIDIA compiler measurably more). The slots
    // are permuted, not copied, so each block's lists keep exactly one owner; removed blocks' slots go
    // after the kept ones and stay initialized for reuse.
    u32 n = m->blocks.count;
    Array<u32>& order = m->dom.order; // dominator scratch: they are computed again after the sweep
    Array<u32>& stack = m->dom.stack;
    Array<u8>& seen = m->marks;
    order.clear();
    stack.clear();
    seen.clear();
    seen.resize_zeroed(n);
    seen[0] = 1;
    stack.push(0);
    stack.push(0);
    while (stack.count) {
        u32 next = stack.pop();
        u32 b = stack.pop();
        const Inst& t = terminator_of(m, b);
        if (next < t.block_count) {
            stack.push(b);
            stack.push(next + 1);
            // Successors are walked last first, so that the first one (a branch's true arm) comes first.
            u32 succ = m->operands[t.blocks + t.block_count - 1 - next];
            if (!seen[succ] && !m->blocks[succ].removed) {
                seen[succ] = 1;
                stack.push(succ);
                stack.push(0);
            }
        } else {
            order.push(b);
        }
    }
    for (u32 i = 0, j = order.count ? order.count - 1 : 0; i < j; i++, j--) {
        u32 tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
    for (u32 b = 0; b < n; b++) // nothing should be left over (ir_optimize removed unreachable blocks)
        if (!seen[b] && !m->blocks[b].removed)
            order.push(b);
    u32 kept = order.count;
    Array<u32>& block_map = m->work;
    block_map.clear();
    block_map.grow(n);
    for (u32 b = 0; b < n; b++)
        block_map[b] = IR_NO_BLOCK;
    for (u32 i = 0; i < kept; i++)
        block_map[order[i]] = i;
    Array<Block>& slots = m->blocks_scratch;
    slots.clear();
    memcpy(slots.grow(n), m->blocks.data, (usize)n * sizeof(Block));
    for (u32 i = 0; i < kept; i++)
        m->blocks[i] = slots[order[i]];
    u32 next_slot = kept;
    for (u32 b = 0; b < n; b++)
        if (block_map[b] == IR_NO_BLOCK)
            m->blocks[next_slot++] = slots[b];
    m->blocks.count = kept;

    // Keep the marked instructions and number their results in layout order.
    for (u32 b = 0; b < kept; b++) {
        Block& blk = m->blocks[b];
        for (u32 pass = 0; pass < 2; pass++) {
            Array<u32>& list = pass ? blk.body : blk.phis;
            u32 n = 0;
            for (u32 i = 0; i < list.count; i++) {
                Inst& in = m->insts[list[i]];
                if (!(in.flags & INST_LIVE)) {
                    in.flags |= INST_DEAD;
                    continue;
                }
                in.flags &= (u8)~INST_LIVE;
                in.block = b;
                if (in.value) {
                    // The live instruction holds all we need to recreate its value in layout order,
                    // including when a block moved before one whose old value slots it overwrites.
                    IrVal v = new_value(m, IR_VALUE_INST, in.type, 0, list[i]);
                    map[in.value] = v;
                    in.value = v;
                }
                list[n++] = list[i];
            }
            list.count = n;
        }
    }

    // Operands and block references in the new numbering (phis share their block's list).
    for (u32 b = 0; b < kept; b++) {
        Block& blk = m->blocks[b];
        for (u32 p = 0; p < blk.pred_count; p++)
            m->operands[blk.preds + p] = block_map[m->operands[blk.preds + p]];
        for (u32 pass = 0; pass < 2; pass++) {
            const Array<u32>& list = pass ? blk.body : blk.phis;
            for (u32 i = 0; i < list.count; i++) {
                const Inst& in = m->insts[list[i]];
                u32* args = m->operands.data + in.args;
                for (u32 a = 0; a < in.arg_count; a++)
                    args[a] = map[args[a]];
            }
        }
        const Inst& t = m->insts[blk.body.last()];
        for (u32 s = 0; s < t.block_count; s++)
            m->operands[t.blocks + s] = block_map[m->operands[t.blocks + s]];
    }
    for (u32 t = 0; t < IR_TYPE_COUNT; t++)
        m->undefs[t] = m->undefs[t] ? map[m->undefs[t]] : IR_NONE;
    // The constant table refers to the old ids: rebuilt if a constant is asked for again. The instruction
    // table and the variable definitions are dead (the module is final); ir_reset clears them.
    m->consts_stale = true;
}

// Promote statically lane-private LDS to SSA. A groupshared index is not private
// merely because it includes WaveGetLaneIndex: a partially occupied hardware wave
// could repeat the index. Use unique SV_GroupIndex for lane-isomorphic kernels.
// Restrict the first version to straight-line kernels, disjoint in-bounds
// intervals lane+constant, and a slot whose first access initializes it.
static void promote_private_lds(IrModule* m) {
    if (!m->single_wave_group || !m->lanes || m->arrays.count != 1 ||
        m->arrays[0].kind != IR_ARRAY_GROUPSHARED || terminator_of(m, 0).opcode != IR_OP_RET)
        return;
    Block& b = m->blocks[0];
    if (b.body.count > 2048)
        return;
    struct Slot {
        IrVal index, current;
        u32 lo, hi;
        bool promote;
    } slots[32] = {};
    u32 count = 0;
    for (u32 j = 0; j < b.body.count; j++) {
        const Inst& in = m->insts[b.body[j]];
        if (in.flags & INST_DEAD)
            continue;
        // A straight-line kernel made exclusively of these builtins cannot
        // communicate through physical wave topology or observe any other
        // per-thread ID. A permutation of physical lanes therefore leaves the
        // logical guest work unchanged. Reject wave collectives, other system
        // values, implicit derivatives and unknown operations.
        if (in.opcode == IR_OP_DXOP) {
            switch (in.aux) {
            case DXOP_WaveGetLaneIndex:
            case DXOP_GroupId:
            case DXOP_CreateHandleFromBinding:
            case DXOP_AnnotateHandle:
            case DXOP_CBufferLoadLegacy:
            case DXOP_RawBufferStore:
            case DXOP_IMin:
            case DXOP_IMax:
            case DXOP_Barrier:
                break;
            default:
                return;
            }
        }
        if (in.opcode != IR_OP_STORE && in.opcode != IR_OP_LOAD && in.opcode != IR_OP_ATOMIC &&
            in.opcode != IR_OP_CMPXCHG)
            continue;
        IrVal index = resolve(m, m->operands[in.args]), base_lane = index;
        bool uniform = is_const(m, index);
        u32 offset = uniform ? (u32)const_bits(m, index) : 0;
        if (!uniform) {
            const Inst* a = def_of(m, index);
            if (a && a->opcode == IR_OP_BINOP && a->sub == IR_ADD) {
                IrVal c = resolve(m, m->operands[a->args + 1]);
                if (!is_const(m, c))
                    return;
                offset = (u32)const_bits(m, c);
                base_lane = resolve(m, m->operands[a->args]);
            }
            const Inst* lane = def_of(m, base_lane);
            if (!lane || lane->opcode != IR_OP_DXOP || lane->aux != DXOP_WaveGetLaneIndex)
                return;
        }
        // Check before doing a potentially wrapping add.
        u32 extent = uniform ? 1 : m->lanes;
        if (m->arrays[0].elements < extent || offset > m->arrays[0].elements - extent)
            return;
        u32 end = offset + extent - 1;
        u32 k = 0;
        while (k < count && slots[k].index != index)
            k++;
        if (k == count) {
            if (count == 32)
                return;
            slots[count++] = {index, IR_NONE, offset, end, !uniform && in.opcode == IR_OP_STORE};
            for (u32 p = 0; p < k; p++) {
                if (offset <= slots[p].hi && end >= slots[p].lo) {
                    slots[p].promote = slots[k].promote = false;
                }
            }
        }
        if (in.opcode == IR_OP_CMPXCHG ||
            (in.opcode == IR_OP_ATOMIC && in.sub != IR_ATOMIC_SMIN && in.sub != IR_ATOMIC_SMAX))
            slots[k].promote = false;
    }
    bool any = false;
    for (u32 k = 0; k < count; ++k)
        any |= slots[k].promote;
    if (!any)
        return;
    for (u32 j = 0; j < b.body.count; j++) {
        u32 ix = b.body[j];
        Inst& in = m->insts[ix];
        if (in.flags & INST_DEAD)
            continue;
        if (in.opcode == IR_OP_DXOP && in.aux == DXOP_WaveGetLaneIndex) {
            // The group contains exactly lanes logical threads. Unlike a
            // physical lane ID, GroupIndex is unique across that whole group,
            // even if the driver schedules it as multiple partial waves.
            in.aux = DXOP_FlattenedThreadIdInGroup;
            in.overload = IR_I32;
            in.flags &= (u8)~INST_INVARIANT;
            m->operands[in.args] = get_const(m, IR_I32, in.aux);
            continue;
        }
        if (in.opcode != IR_OP_STORE && in.opcode != IR_OP_LOAD && in.opcode != IR_OP_ATOMIC)
            continue;
        IrVal index = resolve(m, m->operands[in.args]);
        u32 k = 0;
        while (k < count && slots[k].index != index)
            ++k;
        if (k == count || !slots[k].promote)
            continue;
        IrVal& current = slots[k].current;
        if (in.opcode == IR_OP_STORE) {
            current = resolve(m, m->operands[in.args + 1]);
            in.flags |= INST_DEAD;
        } else if (in.opcode == IR_OP_LOAD) {
            forward_value(m, in.value, current);
            in.flags |= INST_DEAD;
        } else {
            // Old-value users observe the previous private value, not the min/max.
            IrVal operand = resolve(m, m->operands[in.args + 1]);
            u32 op = in.sub == IR_ATOMIC_SMIN ? DXOP_IMin : DXOP_IMax;
            forward_value(m, in.value, current);
            IrVal imm = get_const(m, IR_I32, op);
            in.opcode = IR_OP_DXOP;
            in.aux = op;
            in.sub = 0;
            in.overload = IR_I32;
            in.args = m->operands.count;
            in.arg_count = 3;
            IrVal args[] = {imm, current, operand};
            memcpy(m->operands.grow(3), args, sizeof(args));
            in.value = new_value(m, IR_VALUE_INST, IR_I32, 0, ix);
            current = in.value;
        }
    }
    // Private updates can leave adjacent identical TGSM+group-sync fences with
    // nothing but lane-local min/max between. Every invocation of the group
    // reaches both barriers in the same straight-line block. Retain the first fence, every wider fence,
    // and all fences separated by any other operation.
    bool fenced = false;
    for (u32 j = 0; j < b.body.count; ++j) {
        Inst& in = m->insts[b.body[j]];
        if (in.flags & INST_DEAD)
            continue;
        if (in.opcode == IR_OP_DXOP && (in.aux == DXOP_IMin || in.aux == DXOP_IMax))
            continue;
        bool tgsm = in.opcode == IR_OP_DXOP && in.aux == DXOP_Barrier && in.arg_count == 2 &&
                    is_const(m, m->operands[in.args + 1]) && const_bits(m, m->operands[in.args + 1]) == 9;
        if (tgsm && fenced)
            in.flags |= INST_DEAD;
        fenced = tgsm;
    }
}

// Carry raw guest 32-bit register values through phi/select using the bit-identical
// f32 representation where this removes conversions. Only raw dword loads may
// change overload, never arithmetic, typed accesses, wave operations or IO. A mixed integer
// consumer keeps an explicit inverse bitcast at the definition. Positive savings
// are required independently for each connected component.
static void coalesce_float_choices(IrModule* m) {
    const u32 n = m->values.count;
    struct Node {
        u32 parent, dependent, remaining;
        s32 score;
        bool choice, invalid, needs_int;
    };
    struct Edge {
        u32 to, next;
    };
    Array<Node> nodes{};
    nodes.resize_zeroed(n);
    Array<Edge> edges{};
    edges.push({0, 0});
    Array<u32> queue{};
    auto walk = [&](auto fn) {
        for (u32 b = 0; b < m->blocks.count; ++b) {
            Block& blk = m->blocks[b];
            for (u32 k = 0; k < 2; ++k) {
                const auto& list = k ? blk.body : blk.phis;
                for (u32 j = 0; j < list.count; ++j)
                    fn(m->insts[list[j]]);
            }
        }
    };
    auto cast_from = [&](IrVal v, IrType t) -> IrVal {
        const Inst* i = def_of(m, v);
        if (!i || i->opcode != IR_OP_CAST || i->sub != IR_BITCAST)
            return IR_NONE;
        IrVal a = m->operands[i->args];
        return ir_type(m, a) == t ? a : IR_NONE;
    };
    // Raw and constant buffers transport bits. Changing the overload changes neither the
    // address nor the access width. Keep typed resources and the i32 status field untouched.
    auto raw_load = [](const Inst& i) {
        return i.opcode == IR_OP_DXOP && i.overload == IR_I32 &&
               (i.aux == DXOP_RawBufferLoad || i.aux == DXOP_CBufferLoadLegacy);
    };
    u32 choices = 0;
    walk([&](const Inst& i) {
        if (raw_load(i) || (i.type == IR_I32 && (i.opcode == IR_OP_SELECT || i.opcode == IR_OP_PHI ||
                                                 (i.opcode == IR_OP_EXTRACT && i.aux < 4 &&
                                                  nodes[m->operands[i.args]].choice)))) {
            nodes[i.value].choice = true;
            nodes[i.value].parent = i.value;
            ++choices;
        }
    });
    if (!choices) {
        nodes.release();
        edges.release();
        return;
    }
    // A choice may only transport float producers, raw constants, undef, or other
    // such choices. Propagate rejection around loop phis once per edge.
    walk([&](const Inst& i) {
        // An aggregate flowing through a phi or select cannot change type independently.
        if (i.opcode == IR_OP_PHI || i.opcode == IR_OP_SELECT) {
            for (u32 j = i.opcode == IR_OP_SELECT; j < i.arg_count; ++j) {
                IrVal v = m->operands[i.args + j];
                if (nodes[v].choice && ir_type(m, v) != IR_I32 && !nodes[v].invalid) {
                    nodes[v].invalid = true;
                    queue.push(v);
                }
            }
        }
        if (!nodes[i.value].choice || raw_load(i))
            return;
        for (u32 j = i.opcode == IR_OP_SELECT; j < i.arg_count; ++j) {
            IrVal v = m->operands[i.args + j];
            if (nodes[v].choice) {
                edges.push({i.value, nodes[v].dependent});
                nodes[v].dependent = edges.count - 1;
            } else if (!is_const(m, v) && !is_undef(m, v) && !cast_from(v, IR_F32)) {
                if (!nodes[i.value].invalid) {
                    nodes[i.value].invalid = true;
                    queue.push(i.value);
                }
            }
        }
    });
    while (queue.count) {
        u32 v = queue.pop();
        for (u32 e = nodes[v].dependent; e; e = edges[e].next)
            if (!nodes[edges[e].to].invalid) {
                nodes[edges[e].to].invalid = true;
                queue.push(edges[e].to);
            }
    }
    auto ok = [&](u32 v) { return nodes[v].choice && !nodes[v].invalid; };
    auto root = [&](u32 v) {
        while (v != nodes[v].parent) {
            nodes[v].parent = nodes[nodes[v].parent].parent;
            v = nodes[v].parent;
        }
        return v;
    };
    auto unite = [&](u32 a, u32 b) {
        a = root(a);
        b = root(b);
        if (a != b)
            nodes[a].parent = b;
    };
    Array<IrVal> first{};
    first.resize_zeroed(n);
    walk([&](const Inst& i) {
        for (u32 j = 0; j < i.arg_count; ++j) {
            IrVal a = m->operands[i.args + j];
            bool edge = ok(i.value) && !raw_load(i) && (i.opcode != IR_OP_SELECT || j != 0);
            if (edge && ok(a))
                unite(i.value, a);
            else if (edge && cast_from(a, IR_F32)) {
                if (first[a])
                    unite(i.value, first[a]);
                else
                    first[a] = i.value;
            } else {
                ++nodes[a].remaining;
                if (ok(a) && ir_type(m, a) == IR_I32 &&
                    !(i.opcode == IR_OP_CAST && i.sub == IR_BITCAST && i.type == IR_F32))
                    nodes[a].needs_int = true;
            }
        }
    });
    walk([&](const Inst& i) {
        if (!i.value)
            return;
        if (first[i.value] && !nodes[i.value].remaining)
            ++nodes[root(first[i.value])].score;
        if (i.opcode == IR_OP_CAST && i.sub == IR_BITCAST && i.type == IR_F32 && ok(m->operands[i.args]))
            ++nodes[root(m->operands[i.args])].score;
        if (ok(i.value) && nodes[i.value].needs_int)
            --nodes[root(i.value)].score;
    });
    bool any = false;
    for (u32 v = 1; v < n; ++v)
        if (ok(v) && nodes[root(v)].score > 0) {
            nodes[v].parent = root(v);
            any = true;
        }
    if (any) {
        auto chosen = [&](u32 v) { return ok(v) && nodes[root(v)].score > 0; };
        Array<IrVal> reverse{};
        reverse.resize_zeroed(n);
        Array<u32> cast_ids{};
        cast_ids.resize_zeroed(n);
        for (u32 v = 1; v < n; ++v)
            if (chosen(v) && nodes[v].needs_int) {
                u32 i = new_inst(m, IR_OP_CAST, IR_I32, IR_BITCAST, 0, &v, 1);
                m->insts[i].block = def_of(m, v)->block;
                reverse[v] = m->insts[i].value = new_value(m, IR_VALUE_INST, IR_I32, 0, i);
                cast_ids[v] = i;
            }
        walk([&](Inst& i) {
            if (chosen(i.value) && !raw_load(i)) {
                for (u32 j = i.opcode == IR_OP_SELECT; j < i.arg_count; ++j) {
                    IrVal& v = m->operands[i.args + j];
                    if (chosen(v))
                        continue;
                    if (is_undef(m, v))
                        v = ir_undef(m, IR_F32);
                    else if (is_const(m, v))
                        v = ir_const_f32(m, (u32)const_bits(m, v));
                    else
                        v = cast_from(v, IR_F32);
                }
                i.type = IR_F32;
                m->values[i.value].type = IR_F32;
            } else if (i.opcode == IR_OP_CAST && i.sub == IR_BITCAST && i.type == IR_F32 &&
                       chosen(m->operands[i.args])) {
                forward_value(m, i.value, m->operands[i.args]);
                i.flags |= INST_DEAD;
            } else {
                if (chosen(i.value)) {
                    i.overload = IR_F32;
                    i.type = i.aux == DXOP_RawBufferLoad ? IR_RESRET_F32 : IR_CBUFRET_F32;
                    m->values[i.value].type = i.type;
                }
                for (u32 j = 0; j < i.arg_count; ++j) {
                    IrVal& v = m->operands[i.args + j];
                    if (v < n && reverse[v])
                        v = reverse[v];
                }
            }
        });
        // Insert each mixed-use boundary cast just after its definition. SSA phis
        // stay together before all body instructions, including on loop backedges.
        Array<u32> out{};
        for (u32 b = 0; b < m->blocks.count; ++b) {
            Block& blk = m->blocks[b];
            out.clear();
            for (u32 k = 0; k < 2; ++k) {
                const auto& list = k ? blk.body : blk.phis;
                for (u32 j = 0; j < list.count; ++j) {
                    u32 ix = list[j];
                    if (k)
                        out.push(ix);
                    IrVal v = m->insts[ix].value;
                    if (v < n && reverse[v])
                        out.push(cast_ids[v]);
                }
            }
            Array<u32> tmp = blk.body;
            blk.body = out;
            out = tmp;
        }
        out.release();
        cast_ids.release();
        reverse.release();
        sweep_and_compact(m);
    }
    first.release();
    queue.release();
    edges.release();
    nodes.release();
}

void ir_optimize(IrModule* m) {
    if (m->optimized || m->error[0] || !m->blocks.count)
        return;
    // Reachability first. Unfinished blocks that nothing branches to are tolerated (dropped below);
    // reachable ones must be terminated, sealed and without incomplete phis.
    Array<u32>& stack = m->work;
    Array<u8>& reachable = m->marks;
    reachable.clear();
    reachable.resize_zeroed(m->blocks.count);
    stack.clear();
    stack.push(0);
    reachable[0] = 1;
    while (stack.count) {
        u32 b = stack.pop();
        const Block& blk = m->blocks[b];
        if (!blk.terminated || !blk.sealed || blk.incomplete) {
            set_error(m, "ir_optimize with block%u %s", b,
                      !blk.terminated ? "unterminated"
                      : !blk.sealed   ? "unsealed"
                                      : "holding incomplete phis");
            return;
        }
        const Inst& t = terminator_of(m, b);
        for (u32 s = 0; s < t.block_count; s++) {
            u32 succ = m->operands[t.blocks + s];
            if (!reachable[succ]) {
                reachable[succ] = 1;
                stack.push(succ);
            }
        }
    }
    // Unreachable predecessors would keep phis alive, so they go before the trivial phis.
    remove_unreachable(m, reachable.data);
    remove_trivial_phis(m);
    compute_dominators(m, m->dom);
    number_values(m);
    share_root_handles(m);
    // Whether there are loops is asked before the cleanup, so that programs without them skip dominators the
    // cleanup doesn't otherwise need: it only shortens paths, folds branches and merges chains, which makes
    // no loop where there was none.
    bool loops = has_loops(m);
    bool evaluated = loops && fold_constant_loops(m);
    bool changed = simplify_cfg(m) || evaluated;
    if (changed) // fewer edges: phis that became trivial, and what their users fold to
        remove_trivial_phis(m);
    if (changed || loops)
        compute_dominators(m, m->dom); // merged block chains leave the tree stale too
    // After the cleanup, which can move arithmetic into loops (from blocks it skips). Moved instructions
    // dominate more of the program: numbering again shares them with equal ones after the loop or in
    // sibling loops.
    bool hoisted = loops && hoist_loop_invariants(m);
    if (changed)
        number_values(m);
    else if (hoisted)
        number_values(m, m->marks.data);
    remove_trivial_phis(m);
    promote_private_lds(m);
    prune_masked_values(m);
    drop_unseen_zero_signs(m);
    compact_legacy_mul_guards(m);
    remove_trivial_phis(m); // a pruned select can leave phis of one value: AMD's compiler crashes on some
    compute_dominators(m, m->dom);
    if (simplify_cfg(m))
        remove_trivial_phis(m);
    sweep_and_compact(m);
    coalesce_float_choices(m);
    // Dominators of the final layout, for readers (ir_dominates).
    compute_dominators(m, m->dom);
    m->optimized = true;
}

// --- verifier
// ---------------------------------------------------------------------------------------------------

struct VerifyContext {
    const IrModule* m;
    char* error;
    u32 error_size;
    bool ok;
};

static void verify_fail(VerifyContext& c, const char* format, ...) {
    if (!c.ok)
        return;
    c.ok = false;
    va_list args;
    va_start(args, format);
    vsnprintf(c.error, c.error_size, format, args);
    va_end(args);
}

static bool verify_types(VerifyContext& c, const Inst& in, const IrVal* args) {
    const IrModule* m = c.m;
    IrType t0 = in.arg_count > 0 ? ir_type(m, args[0]) : IR_VOID;
    IrType t1 = in.arg_count > 1 ? ir_type(m, args[1]) : IR_VOID;
    switch (in.opcode) {
    case IR_OP_BINOP:
        return in.arg_count == 2 && t0 == t1 && t0 == in.type &&
               (in.sub >= IR_FADD ? is_float(in.type) : is_int(in.type));
    case IR_OP_ICMP:
        return in.arg_count == 2 && t0 == t1 && is_int(t0) && in.type == IR_I1;
    case IR_OP_FCMP:
        return in.arg_count == 2 && t0 == t1 && is_float(t0) && in.type == IR_I1;
    case IR_OP_SELECT:
        return in.arg_count == 3 && t0 == IR_I1 && t1 == in.type && ir_type(m, args[2]) == in.type;
    case IR_OP_CAST:
        return in.arg_count == 1 && cast_types_valid((IrCastOp)in.sub, t0, in.type);
    case IR_OP_EXTRACT: {
        IrType fields[8];
        u32 n = aggregate_fields(t0, fields);
        return in.arg_count == 1 && in.aux < n && fields[in.aux] == in.type;
    }
    case IR_OP_PHI:
        for (u32 i = 0; i < in.arg_count; i++) {
            if (ir_type(m, args[i]) != in.type)
                return false;
        }
        return true;
    case IR_OP_DXOP: {
        const DxilOpInfo* op = dxil_op_info(in.aux);
        if (!op || !dxil_op_allows(op, in.overload) || dxil_op_result_type(op, in.overload) != in.type)
            return false;
        u32 params = dxil_op_param_count(op);
        if (in.arg_count != params + 1 || t0 != IR_I32 || !is_const(m, args[0]) ||
            const_bits(m, args[0]) != in.aux)
            return false;
        for (u32 i = 0; i < params; i++) {
            if (ir_type(m, args[i + 1]) != dxil_op_param_type(op, i, in.overload))
                return false;
        }
        return true;
    }
    case IR_OP_LOAD:
        return in.arg_count == 1 && t0 == IR_I32 && in.type == IR_I32 && in.aux < m->arrays.count;
    case IR_OP_STORE:
        return in.arg_count == 2 && t0 == IR_I32 && t1 == IR_I32 && in.aux < m->arrays.count &&
               m->arrays.data[in.aux].kind != IR_ARRAY_CONSTANT;
    case IR_OP_ATOMIC:
        return in.arg_count == 2 && t0 == IR_I32 && t1 == IR_I32 && in.aux < m->arrays.count &&
               m->arrays.data[in.aux].kind != IR_ARRAY_CONSTANT;
    case IR_OP_CMPXCHG:
        return in.arg_count == 3 && t0 == IR_I32 && t1 == IR_I32 && ir_type(m, args[2]) == IR_I32 &&
               in.aux < m->arrays.count && m->arrays.data[in.aux].kind != IR_ARRAY_CONSTANT;
    case IR_OP_BR:
        return in.arg_count == 0 && in.block_count == 1;
    case IR_OP_CBR:
        return in.arg_count == 1 && t0 == IR_I1 && in.block_count == 2;
    case IR_OP_SWITCH:
        return in.arg_count == 1 && is_int(t0) && in.block_count >= 1;
    case IR_OP_RET:
        return in.arg_count == 0 && in.block_count == 0;
    default:
        return false;
    }
}

bool ir_verify(const IrModule* m, char* error, u32 error_size) {
    VerifyContext c = {m, error, error_size, true};
    if (error_size)
        error[0] = 0;
    if (m->error[0]) {
        verify_fail(c, "builder error: %s", m->error);
        return false;
    }
    u32 nb = m->blocks.count;
    if (!nb) {
        verify_fail(c, "no blocks");
        return false;
    }
    for (u32 b = 0; b < nb && c.ok; b++) {
        const Block& blk = m->blocks.data[b];
        if (!blk.sealed)
            verify_fail(c, "block%u is not sealed", b);
        else if (!blk.terminated || !blk.body.count ||
                 !is_terminator(m->insts.data[blk.body.data[blk.body.count - 1]].opcode))
            verify_fail(c, "block%u has no terminator", b);
        else if (blk.incomplete)
            verify_fail(c, "block%u has incomplete phis", b);
    }
    if (c.ok && m->blocks.data[0].pred_count)
        verify_fail(c, "the entry block has predecessors");
    if (!c.ok)
        return false;

    // Where each live instruction sits, for the dominance checks.
    Dominators d = {};
    compute_dominators(m, d);
    u32* position = (u32*)calloc(m->insts.count, sizeof(u32));
    u32* home = (u32*)calloc(m->insts.count, sizeof(u32));
    if (!position || !home)
        FATAL("out of memory verifying IR");
    for (u32 b = 0; b < nb; b++) {
        const Block& blk = m->blocks.data[b];
        u32 n = 0;
        for (u32 pass = 0; pass < 2; pass++) {
            const Array<u32>& list = pass ? blk.body : blk.phis;
            for (u32 i = 0; i < list.count; i++) {
                position[list.data[i]] = ++n;
                home[list.data[i]] = b;
            }
        }
    }
    IrVal* args = nullptr;
    u32 args_capacity = 0;
    for (u32 b = 0; b < nb && c.ok; b++) {
        const Block& blk = m->blocks.data[b];
        bool reachable = d.rpo_index.data[b] != ~0u;
        for (u32 pass = 0; pass < 2 && c.ok; pass++) {
            const Array<u32>& list = pass ? blk.body : blk.phis;
            for (u32 i = 0; i < list.count && c.ok; i++) {
                u32 index = list.data[i];
                const Inst& in = m->insts.data[index];
                if ((pass == 0) != (in.opcode == IR_OP_PHI)) {
                    verify_fail(c, "block%u: phi outside the block head", b);
                    break;
                }
                if (is_terminator(in.opcode) != (pass == 1 && i == list.count - 1)) {
                    verify_fail(c, "block%u: terminator in the middle", b);
                    break;
                }
                if (in.flags & INST_DEAD) {
                    verify_fail(c, "block%u: removed instruction %u still listed", b, index);
                    break;
                }
                if (in.arg_count > args_capacity) {
                    args_capacity = in.arg_count * 2;
                    args = (IrVal*)realloc(args, args_capacity * sizeof(IrVal));
                    if (!args)
                        FATAL("out of memory verifying IR");
                }
                for (u32 a = 0; a < in.arg_count; a++) {
                    IrVal v = m->operands.data[in.args + a];
                    if (v == IR_NONE || v >= m->values.count) {
                        verify_fail(c, "block%u: instruction %u operand %u is not a value", b, index, a);
                        break;
                    }
                    args[a] = resolve(m, v);
                }
                if (!c.ok)
                    break;
                if (!verify_types(c, in, args)) {
                    verify_fail(c, "block%u: instruction %u (opcode %u) has mismatched types", b, index,
                                in.opcode);
                    break;
                }
                if (in.value &&
                    (in.value >= m->values.count || value_def(m->values.data[in.value]) != index)) {
                    verify_fail(c, "block%u: instruction %u has a broken value", b, index);
                    break;
                }
                if (in.opcode == IR_OP_PHI) {
                    if (in.arg_count != blk.pred_count || in.block_count != blk.pred_count) {
                        verify_fail(c, "block%u: phi %%%u has %u operands for %u predecessors", b, in.value,
                                    in.arg_count, blk.pred_count);
                        break;
                    }
                    for (u32 p = 0; p < blk.pred_count; p++) {
                        if (m->operands.data[in.blocks + p] != m->operands.data[blk.preds + p])
                            verify_fail(c, "block%u: phi %%%u incoming blocks differ from the predecessors",
                                        b, in.value);
                    }
                }
                if (in.opcode == IR_OP_BR || in.opcode == IR_OP_CBR || in.opcode == IR_OP_SWITCH) {
                    for (u32 s = 0; s < in.block_count; s++) {
                        if (m->operands.data[in.blocks + s] >= nb)
                            verify_fail(c, "block%u branches to an unknown block", b);
                    }
                }
                if (in.opcode == IR_OP_SWITCH) {
                    // LLVM rejects repeated case values and the writer emits them in the switched type.
                    const u32* cases = m->operands.data + in.cases;
                    u64 mask = type_mask(ir_type(m, args[0]));
                    for (u32 i = 0; i + 1 < in.block_count && c.ok; i++) {
                        if (cases[i] & ~mask)
                            verify_fail(c, "block%u: switch case %u does not fit the switched type", b,
                                        cases[i]);
                        for (u32 j = 0; j < i; j++) {
                            if (cases[j] == cases[i])
                                verify_fail(c, "block%u: switch case %u appears twice", b, cases[i]);
                        }
                    }
                }
                if (!reachable)
                    continue; // dominance means nothing there
                for (u32 a = 0; a < in.arg_count && c.ok; a++) {
                    const Value& v = m->values.data[args[a]];
                    if (v.kind != IR_VALUE_INST)
                        continue;
                    u32 def_index = value_def(v);
                    const Inst& def = m->insts.data[def_index];
                    if ((def.flags & INST_DEAD) || !position[def_index]) {
                        verify_fail(c, "block%u: instruction %u uses %%%u, which is not in any block", b,
                                    index, args[a]);
                        break;
                    }
                    u32 def_block = home[def_index];
                    if (in.opcode == IR_OP_PHI) {
                        // The value must be available at the end of the incoming block; entries for
                        // unreachable predecessors are never taken.
                        u32 pred = m->operands.data[blk.preds + a];
                        if (d.rpo_index.data[pred] == ~0u)
                            continue;
                        if (d.rpo_index.data[def_block] == ~0u || !dominates(d, def_block, pred))
                            verify_fail(c, "block%u: phi operand %%%u does not dominate block%u", b, args[a],
                                        pred);
                        continue;
                    }
                    if (d.rpo_index.data[def_block] == ~0u) {
                        verify_fail(c, "block%u: %%%u is defined in an unreachable block", b, args[a]);
                        break;
                    }
                    bool ok =
                        def_block == b ? position[def_index] < position[index] : dominates(d, def_block, b);
                    if (!ok)
                        verify_fail(c, "block%u: %%%u is used where its definition does not dominate", b,
                                    args[a]);
                }
            }
        }
    }
    free(args);
    free(position);
    free(home);
    release_dominators(d);
    return c.ok;
}

// --- dump
// -------------------------------------------------------------------------------------------------------

static const char* type_name(IrType t) {
    switch (t) {
    case IR_VOID:
        return "void";
    case IR_I1:
        return "i1";
    case IR_I8:
        return "i8";
    case IR_I16:
        return "i16";
    case IR_I32:
        return "i32";
    case IR_I64:
        return "i64";
    case IR_F16:
        return "half";
    case IR_F32:
        return "float";
    case IR_F64:
        return "double";
    case IR_HANDLE:
        return "%dx.types.Handle";
    case IR_RESBIND:
        return "%dx.types.ResBind";
    case IR_RESPROPS:
        return "%dx.types.ResourceProperties";
    case IR_RESRET_I32:
        return "%dx.types.ResRet.i32";
    case IR_RESRET_F32:
        return "%dx.types.ResRet.f32";
    case IR_RESRET_F16:
        return "%dx.types.ResRet.f16";
    case IR_RESRET_I16:
        return "%dx.types.ResRet.i16";
    case IR_CBUFRET_I32:
        return "%dx.types.CBufRet.i32";
    case IR_CBUFRET_F32:
        return "%dx.types.CBufRet.f32";
    case IR_DIMENSIONS:
        return "%dx.types.Dimensions";
    case IR_FOURI32:
        return "%dx.types.fouri32";
    case IR_SPLITDOUBLE:
        return "%dx.types.splitdouble";
    case IR_SAMPLEPOS:
        return "%dx.types.SamplePos";
    case IR_I32C:
        return "%dx.types.i32c";
    case IR_TWOI32:
        return "%dx.types.twoi32";
    default:
        return "?";
    }
}

static void dump_constant(const IrModule* m, Text* out, IrVal v) {
    const Value& val = m->values.data[v];
    if (val.field_count) {
        IrType fields[8];
        aggregate_fields(val.type, fields);
        out->put("{ ");
        for (u32 i = 0; i < val.field_count; i++)
            out->put("%s%s %u", i ? ", " : "", type_name(fields[i]), m->operands.data[(u32)val.bits + i]);
        out->put(" }");
        return;
    }
    u64 bits = val.bits;
    switch (val.type) {
    case IR_I1:
        out->put(bits ? "true" : "false");
        return;
    case IR_I8:
    case IR_I16:
    case IR_I32:
    case IR_I64: {
        s64 s = sign_extend(bits, val.type);
        if (s >= -65536 && s <= 65535)
            out->put("%lld", (long long)s);
        else
            out->put("0x%llX", (unsigned long long)bits);
        return;
    }
    case IR_F32: {
        // Decimal when it reads back exactly, the bits otherwise (as LLVM does with hex floats).
        u32 b = (u32)bits;
        f32 f;
        memcpy(&f, &b, 4);
        char text[48];
        snprintf(text, sizeof text, "%.9g", f);
        f32 back = strtof(text, nullptr);
        u32 back_bits;
        memcpy(&back_bits, &back, 4);
        if (back_bits == b && !isnan(f) && !isinf(f)) {
            out->put("%s%s", text, strpbrk(text, ".e") ? "" : ".0");
            return;
        }
        out->put("0x%08X", b);
        return;
    }
    case IR_F64: {
        f64 d;
        memcpy(&d, &bits, 8);
        char text[48];
        snprintf(text, sizeof text, "%.17g", d);
        f64 back = strtod(text, nullptr);
        if (!memcmp(&back, &d, 8) && !isnan(d) && !isinf(d)) {
            out->put("%s%s", text, strpbrk(text, ".e") ? "" : ".0");
            return;
        }
        out->put("0x%016llX", (unsigned long long)bits);
        return;
    }
    case IR_F16:
        out->put("0xH%04X", (u32)bits);
        return;
    default:
        out->put("?");
        return;
    }
}

static void dump_operand(const IrModule* m, Text* out, IrVal v) {
    v = resolve(m, v);
    const Value& val = m->values.data[v];
    if (val.kind == IR_VALUE_CONST)
        dump_constant(m, out, v);
    else if (val.kind == IR_VALUE_UNDEF)
        out->put("undef");
    else
        out->put("%%%u", v);
}

static void dump_typed(const IrModule* m, Text* out, IrVal v) {
    out->put("%s ", type_name(ir_type(m, v)));
    dump_operand(m, out, v);
}

static void dump_array_ref(const IrModule* m, Text* out, const Inst& in) {
    const ArrayInfo& a = m->arrays.data[in.aux];
    static const char* const k_prefix[3] = {"lds", "local", "const"};
    out->put("@%s%u[", k_prefix[a.kind], in.aux);
    dump_operand(m, out, m->operands.data[in.args]);
    out->put("]");
}

static void dump_inst(const IrModule* m, Text* out, const Inst& in) {
    static const char* const binops[] = {"add",  "sub",  "mul",  "udiv", "sdiv", "urem",
                                         "srem", "shl",  "lshr", "ashr", "and",  "or",
                                         "xor",  "fadd", "fsub", "fmul", "fdiv", "frem"};
    static const char* const casts[] = {"trunc",  "zext",   "sext",    "fptoui", "fptosi",
                                        "uitofp", "sitofp", "fptrunc", "fpext",  "bitcast"};
    static const char* const fpreds[] = {"false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord",
                                         "uno",   "ueq", "ugt", "uge", "ult", "ule", "une", "true"};
    static const char* const ipreds[] = {"eq", "ne", "ugt", "uge", "ult", "ule", "sgt", "sge", "slt", "sle"};
    static const char* const atomics[] = {"xchg", "add", "sub", "and",  "or",
                                          "xor",  "max", "min", "umax", "umin"};
    const IrVal* args = m->operands.data + in.args;
    out->put("  ");
    if (in.value)
        out->put("%%%u = ", in.value);
    switch (in.opcode) {
    case IR_OP_BINOP:
        out->put("%s %s ", binops[in.sub], type_name(in.type));
        dump_operand(m, out, args[0]);
        out->put(", ");
        dump_operand(m, out, args[1]);
        break;
    case IR_OP_ICMP:
    case IR_OP_FCMP:
        out->put("%s %s %s ", in.opcode == IR_OP_ICMP ? "icmp" : "fcmp",
                 in.opcode == IR_OP_ICMP ? ipreds[in.sub - IR_ICMP_EQ] : fpreds[in.sub],
                 type_name(ir_type(m, resolve(m, args[0]))));
        dump_operand(m, out, args[0]);
        out->put(", ");
        dump_operand(m, out, args[1]);
        break;
    case IR_OP_SELECT:
        out->put("select ");
        dump_typed(m, out, resolve(m, args[0]));
        out->put(", ");
        dump_typed(m, out, resolve(m, args[1]));
        out->put(", ");
        dump_typed(m, out, resolve(m, args[2]));
        break;
    case IR_OP_CAST:
        out->put("%s ", casts[in.sub]);
        dump_typed(m, out, resolve(m, args[0]));
        out->put(" to %s", type_name(in.type));
        break;
    case IR_OP_EXTRACT:
        out->put("extractvalue ");
        dump_typed(m, out, resolve(m, args[0]));
        out->put(", %u", in.aux);
        break;
    case IR_OP_PHI:
        out->put("phi %s ", type_name(in.type));
        for (u32 i = 0; i < in.arg_count; i++) {
            out->put("%s[ ", i ? ", " : "");
            dump_operand(m, out, args[i]);
            out->put(", block%u ]", m->operands.data[in.blocks + i]);
        }
        break;
    case IR_OP_DXOP: {
        const DxilOpInfo* op = dxil_op_info(in.aux);
        const char* suffix = dxil_overload_suffix(in.overload);
        out->put("call %s @dx.op.%s%s%s(", type_name(in.type), op ? op->op_class : "?", suffix[0] ? "." : "",
                 suffix);
        for (u32 i = 0; i < in.arg_count; i++) {
            if (i)
                out->put(", ");
            dump_typed(m, out, resolve(m, args[i]));
        }
        out->put(")");
        break;
    }
    case IR_OP_LOAD:
        out->put("load i32 ");
        dump_array_ref(m, out, in);
        break;
    case IR_OP_STORE:
        out->put("store ");
        dump_typed(m, out, resolve(m, args[1]));
        out->put(", ");
        dump_array_ref(m, out, in);
        break;
    case IR_OP_ATOMIC:
        out->put("atomicrmw %s ", atomics[in.sub]);
        dump_array_ref(m, out, in);
        out->put(", ");
        dump_typed(m, out, resolve(m, args[1]));
        break;
    case IR_OP_CMPXCHG:
        out->put("cmpxchg ");
        dump_array_ref(m, out, in);
        out->put(", ");
        dump_typed(m, out, resolve(m, args[1]));
        out->put(", ");
        dump_typed(m, out, resolve(m, args[2]));
        break;
    case IR_OP_BR:
        out->put("br block%u", m->operands.data[in.blocks]);
        break;
    case IR_OP_CBR:
        out->put("br ");
        dump_typed(m, out, resolve(m, args[0]));
        out->put(", block%u, block%u", m->operands.data[in.blocks], m->operands.data[in.blocks + 1]);
        break;
    case IR_OP_SWITCH:
        out->put("switch ");
        dump_typed(m, out, resolve(m, args[0]));
        out->put(", block%u [", m->operands.data[in.blocks]);
        for (u32 i = 1; i < in.block_count; i++)
            out->put("%s %u: block%u", i > 1 ? "," : "", m->operands.data[in.cases + i - 1],
                     m->operands.data[in.blocks + i]);
        out->put(" ]");
        break;
    case IR_OP_RET:
        out->put("ret void");
        break;
    default:
        out->put("<opcode %u>", in.opcode);
        break;
    }
    out->put("\n");
}

void ir_dump(const IrModule* m, Text* out) {
    for (u32 a = 0; a < m->arrays.count; a++) {
        const ArrayInfo& info = m->arrays.data[a];
        if (info.kind == IR_ARRAY_CONSTANT) {
            out->put("@const%u = constant [%u x i32] [", a, info.elements);
            for (u32 i = 0; i < info.elements; i++)
                out->put("%s0x%x", i ? ", " : "", m->array_data.data[info.data + i]);
            out->put("]\n");
            continue;
        }
        bool shared = info.kind == IR_ARRAY_GROUPSHARED;
        out->put("@%s%u = %s [%u x i32]\n", shared ? "lds" : "local", a, shared ? "groupshared" : "local",
                 info.elements);
    }
    for (u32 b = 0; b < m->blocks.count; b++) {
        const Block& blk = m->blocks.data[b];
        out->put("block%u:", b);
        if (blk.sealed && blk.pred_count) {
            out->put("  ; preds =");
            for (u32 p = 0; p < blk.pred_count; p++)
                out->put("%s block%u", p ? "," : "", m->operands.data[blk.preds + p]);
        }
        out->put("\n");
        for (u32 i = 0; i < blk.phis.count; i++)
            dump_inst(m, out, m->insts.data[blk.phis.data[i]]);
        for (u32 i = 0; i < blk.body.count; i++)
            dump_inst(m, out, m->insts.data[blk.body.data[i]]);
    }
}

// --- read interface
// -----------------------------------------------------------------------------------------------

u32 ir_block_count(const IrModule* m) {
    return m->blocks.count;
}

u32 ir_inst_count(const IrModule* m, IrBlock b) {
    const Block& blk = m->blocks.data[b];
    return blk.phis.count + blk.body.count;
}

IrInstView ir_inst(const IrModule* m, IrBlock b, u32 index) {
    const Block& blk = m->blocks.data[b];
    u32 i = index < blk.phis.count ? blk.phis.data[index] : blk.body.data[index - blk.phis.count];
    const Inst& in = m->insts.data[i];
    IrInstView v;
    v.value = in.value;
    v.opcode = in.opcode;
    v.type = in.type;
    v.sub = in.sub;
    v.aux = in.aux;
    v.overload = in.overload;
    v.args = m->operands.data + in.args;
    v.arg_count = in.arg_count;
    v.blocks = m->operands.data + in.blocks;
    v.block_count = in.block_count;
    v.cases = in.opcode == IR_OP_SWITCH ? m->operands.data + in.cases : nullptr;
    return v;
}

u32 ir_value_count(const IrModule* m) {
    return m->values.count;
}

IrValueKind ir_value_kind(const IrModule* m, IrVal v) {
    return m->values.data[v].kind;
}

u32 ir_array_count(const IrModule* m) {
    return m->arrays.count;
}

void ir_array_info(const IrModule* m, IrArray a, IrArrayKind* kind, u32* elements) {
    *kind = m->arrays.data[a].kind;
    *elements = m->arrays.data[a].elements;
}

const u32* ir_array_values(const IrModule* m, IrArray a) {
    const ArrayInfo& info = m->arrays.data[a];
    return info.kind == IR_ARRAY_CONSTANT ? m->array_data.data + info.data : nullptr;
}

u32 ir_aggregate_fields(IrType type, IrType* fields) {
    return aggregate_fields(type, fields);
}

bool ir_is_optimized(const IrModule* m) {
    return m->optimized;
}

bool ir_dominates(const IrModule* m, IrBlock a, IrBlock b) {
    return m->optimized && a < m->blocks.count && b < m->blocks.count && dominates(m->dom, a, b);
}

bool ir_is_reducible(const IrModule* m) {
    if (!m->optimized)
        return false;
    const Dominators& d = m->dom;
    for (u32 b = 0; b < m->blocks.count; b++) {
        if (d.rpo_index.data[b] == ~0u)
            continue;
        const Block& blk = m->blocks.data[b];
        for (u32 p = 0; p < blk.pred_count; p++) {
            u32 pred = m->operands.data[blk.preds + p];
            if (d.rpo_index.data[pred] != ~0u && d.rpo_index.data[b] <= d.rpo_index.data[pred] &&
                !dominates(d, b, pred))
                return false;
        }
    }
    return true;
}
