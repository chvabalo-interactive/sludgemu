// shader_tool lane-diff: wave64 compute programs translated both ways (two console lanes per desktop thread
// on desktop waves of 32, and console lanes on desktop waves of 64), each run by an IR interpreter over the
// same synthetic memory; what the two translations store must agree. The two-lane mapping is what devices
// without 64-lane waves run, so a difference is a bug they alone see. With --flat, every compute program (of
// any wave size, two lanes per thread where it has 64) is translated flat and with its branches instead (see
// emit_flat): both must store the same, and the wave instructions each run counts how much of the code
// the waves stepped through (--work: the lane instructions a run may take before it counts as runaway).
//
// The interpreter runs a desktop group the way the hardware does: each wave in lockstep with an active mask,
// divergent branches split the mask and the lanes meet again at the branch's immediate post-dominator, wave
// and quad operations look at the active lanes, and group barriers hold a wave until every wave of the group
// gets there. Memory never stored to reads a hash of where it is (the same in both runs), so the two runs see
// the same inputs as long as they access the same places. Resource operations are modelled only as far as a
// comparison needs: loads and stores by handle and address, sampling as a hash of its arguments.

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "shader/dxil_ops.h"
#include "shader/ir.h"
#include "shader/translate.h"
#include "shader/translate_ir.h"

bool shader_tool_load_dump(const char* dir, const char* key, ShaderInfo* info, u8** code, u32* size);

// --- bits ------------------------------------------------------------------------------------------------

static f32 f32_of(u64 bits) {
    u32 b = (u32)bits;
    f32 f;
    memcpy(&f, &b, 4);
    return f;
}

static u64 bits_of(f32 f) {
    u32 b;
    memcpy(&b, &f, 4);
    return b;
}

static f64 f64_of(u64 bits) {
    f64 d;
    memcpy(&d, &bits, 8);
    return d;
}

static u64 bits_of64(f64 d) {
    u64 b;
    memcpy(&b, &d, 8);
    return b;
}

static u16 f32_to_f16(f32 f) {
    u32 x = (u32)bits_of(f);
    u32 sign = (x >> 16) & 0x8000u, exp = (x >> 23) & 0xFFu, man = x & 0x7FFFFFu;
    if (exp == 255)
        return (u16)(sign | 0x7C00u | (man ? 0x200u | (man >> 13) : 0u));
    s32 e = (s32)exp - 127 + 15;
    if (e >= 31)
        return (u16)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10)
            return (u16)sign;
        man |= 0x800000u;
        u32 shift = (u32)(14 - e);
        u32 h = man >> shift, rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1)))
            h++;
        return (u16)(sign | h);
    }
    u32 h = ((u32)e << 10) | (man >> 13), rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1)))
        h++;
    return (u16)(sign | h);
}

static f32 f16_to_f32(u16 h) {
    u32 sign = (u32)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    u32 x;
    if (exp == 0) {
        if (!man) {
            x = sign;
        } else {
            u32 e = 127 - 15 + 1;
            while (!(man & 0x400u)) {
                man <<= 1;
                e--;
            }
            x = sign | (e << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (man << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    return f32_of(x);
}

static bool is_float(IrType t) {
    return t == IR_F16 || t == IR_F32 || t == IR_F64;
}

static u32 int_bits(IrType t) {
    switch (t) {
    case IR_I1:
        return 1;
    case IR_I8:
        return 8;
    case IR_I16:
    case IR_F16:
        return 16;
    case IR_I64:
    case IR_F64:
    case IR_HANDLE:
        return 64;
    default:
        return 32;
    }
}

static u64 mask_of(IrType t) {
    u32 b = int_bits(t);
    return b == 64 ? ~0ull : (1ull << b) - 1;
}

static s64 sext(u64 v, IrType t) {
    u32 b = int_bits(t);
    return b == 64 ? (s64)v : (s64)(v << (64 - b)) >> (64 - b);
}

// A float value of type `t` as a double (exact for all three widths).
static f64 fval(u64 bits, IrType t) {
    if (t == IR_F16)
        return f16_to_f32((u16)bits);
    if (t == IR_F32)
        return f32_of(bits);
    return f64_of(bits);
}

// A double result rounded to type `t`. f32 math goes through fop32 instead, for exact single rounding.
static u64 fbits(f64 v, IrType t) {
    if (t == IR_F16)
        return f32_to_f16((f32)v);
    if (t == IR_F32)
        return bits_of((f32)v);
    return bits_of64(v);
}

static u64 mix64(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// With --uniform every address of a resource holds the same (what programs take from one lane for all of
// them is then the same in all of them, as it is in the data they are written for).
static bool g_uniform_memory;

// What memory never stored to holds: small integers, floats around one, and some raw bits.
static u32 synth_dword(u64 handle, u64 address) {
    if (g_uniform_memory)
        address = 0;
    u64 x = mix64(handle * 0x2545F4914F6CDD1Dull ^ mix64(address));
    u32 y = (u32)(x >> 32);
    switch (x & 7) {
    case 0:
    case 1:
    case 2:
    case 3:
        return y & 63;
    case 4:
    case 5:
        return (u32)bits_of((f32)(y >> 8) * (1.0f / 16777216.0f));
    case 6:
        return (u32)bits_of((f32)(y >> 8) * (16.0f / 16777216.0f) - 8.0f);
    default:
        return y;
    }
}

static u32 synth_float(u64 seed) {
    return (u32)bits_of((f32)(mix64(seed) >> 40) * (1.0f / 16777216.0f));
}

// --- memory ----------------------------------------------------------------------------------------------
//
// Dwords by (handle, address). Handles carry a tag in their top bits for the address space (raw buffer bytes,
// typed buffer elements, texels, constant buffer rows) so that keys of different spaces never meet.

#define SPACE_RAW   (0ull << 56)
#define SPACE_TYPED (1ull << 56)
#define SPACE_TEXEL (2ull << 56)
#define SPACE_CB    (3ull << 56)
#define SPACE_IO    (4ull << 56) // graphics outputs by element and thread (handle = element key)

struct MemEntry {
    u64 handle;
    u64 address;
    u32 value;
    bool used;
};

struct Memory {
    MemEntry* entries;
    u32 capacity; // a power of two
    u32 count;
};

static void mem_init(Memory* m) {
    m->capacity = 1u << 12;
    m->count = 0;
    m->entries = (MemEntry*)calloc(m->capacity, sizeof(MemEntry));
}

static void mem_free(Memory* m) {
    free(m->entries);
    m->entries = nullptr;
}

static u32 mem_slot(const Memory* m, u64 handle, u64 address) {
    u32 i = (u32)mix64(handle ^ (address * 0x9E3779B97F4A7C15ull)) & (m->capacity - 1);
    while (m->entries[i].used && (m->entries[i].handle != handle || m->entries[i].address != address))
        i = (i + 1) & (m->capacity - 1);
    return i;
}

static bool mem_find(const Memory* m, u64 handle, u64 address, u32* value) {
    u32 i = mem_slot(m, handle, address);
    if (!m->entries[i].used)
        return false;
    *value = m->entries[i].value;
    return true;
}

static u32 mem_load(const Memory* m, u64 handle, u64 address) {
    u32 v;
    return mem_find(m, handle, address, &v) ? v : synth_dword(handle, address);
}

static void mem_store(Memory* m, u64 handle, u64 address, u32 value) {
    if (m->count * 2 >= m->capacity) {
        MemEntry* old = m->entries;
        u32 old_capacity = m->capacity;
        m->capacity *= 2;
        m->entries = (MemEntry*)calloc(m->capacity, sizeof(MemEntry));
        m->count = 0;
        for (u32 i = 0; i < old_capacity; i++)
            if (old[i].used)
                mem_store(m, old[i].handle, old[i].address, old[i].value);
        free(old);
    }
    u32 i = mem_slot(m, handle, address);
    if (!m->entries[i].used) {
        m->entries[i].used = true;
        m->entries[i].handle = handle;
        m->entries[i].address = address;
        m->count++;
    }
    m->entries[i].value = value;
}

// --- the program -----------------------------------------------------------------------------------------

#define MAX_LANES  64
#define STACK_SIZE 512

struct LaneProgram {
    const IrModule* m;
    u32 values;
    u32 blocks;   // also the virtual exit block's number
    u32* ipdom;   // per block: its immediate post-dominator (blocks = the exit)
    u8* kind;     // per value: 0 instruction, 1 constant, 2 undef
    u64* consts;  // per value: constant bits
    u32* agg;     // per value: aggregate slot + 1, 0 for scalars
    u32 agg_slots;
    u32 arrays;
    IrArrayKind* array_kind;
    u32* array_size;
    const u32** array_values; // constant arrays
    u32 max_phis;
};

static bool is_aggregate(IrType t) {
    return t >= IR_RESBIND;
}

static IrBlock terminator_targets(const LaneProgram& p, IrBlock b, IrBlock* out, u32* count) {
    u32 n = ir_inst_count(p.m, b);
    IrInstView in = ir_inst(p.m, b, n - 1);
    *count = in.opcode == IR_OP_RET ? 0 : in.block_count;
    for (u32 i = 0; i < *count; i++)
        out[i] = in.blocks[i];
    return b;
}

// Immediate post-dominators (Cooper, Harvey and Kennedy over the reverse graph, from a virtual exit every
// returning block leads to). Blocks that never reach a return get the exit.
static void compute_ipdom(LaneProgram& p) {
    u32 n = p.blocks, exit = n;
    u32* succ_start = (u32*)calloc(n + 2, sizeof(u32));
    IrBlock targets[256];
    u32 total = 0;
    for (u32 b = 0; b < n; b++) {
        u32 c;
        terminator_targets(p, b, targets, &c);
        succ_start[b] = total;
        total += c ? c : 1; // returning blocks lead to the exit
    }
    succ_start[n] = total;
    u32* succ = (u32*)malloc(sizeof(u32) * (total + 1));
    for (u32 b = 0; b < n; b++) {
        u32 c;
        terminator_targets(p, b, targets, &c);
        if (!c)
            succ[succ_start[b]] = exit;
        for (u32 i = 0; i < c; i++)
            succ[succ_start[b] + i] = targets[i];
    }
    // Forward predecessors: the reverse graph's successors.
    u32* pred_count = (u32*)calloc(n + 1, sizeof(u32));
    for (u32 i = 0; i < total; i++)
        pred_count[succ[i]]++;
    u32* pred_start = (u32*)calloc(n + 2, sizeof(u32));
    for (u32 b = 0; b <= n; b++)
        pred_start[b + 1] = pred_start[b] + pred_count[b];
    u32* pred = (u32*)malloc(sizeof(u32) * (total + 1));
    memset(pred_count, 0, sizeof(u32) * (n + 1));
    for (u32 b = 0; b < n; b++)
        for (u32 i = succ_start[b]; i < succ_start[b + 1]; i++) {
            u32 s = succ[i];
            pred[pred_start[s] + pred_count[s]++] = b;
        }
    // Postorder of the reverse graph from the exit.
    u32* po = (u32*)malloc(sizeof(u32) * (n + 1));
    u32* order = (u32*)malloc(sizeof(u32) * (n + 1));
    u32* stack = (u32*)malloc(sizeof(u32) * (n + 1));
    u32* next = (u32*)calloc(n + 1, sizeof(u32));
    u8* seen = (u8*)calloc(n + 1, 1);
    for (u32 b = 0; b <= n; b++)
        po[b] = ~0u;
    u32 sp = 0, numbered = 0;
    stack[sp++] = exit;
    seen[exit] = 1;
    while (sp) {
        u32 b = stack[sp - 1];
        if (next[b] < pred_count[b]) {
            u32 q = pred[pred_start[b] + next[b]++];
            if (!seen[q]) {
                seen[q] = 1;
                stack[sp++] = q;
            }
        } else {
            po[b] = numbered;
            order[numbered++] = b;
            sp--;
        }
    }
    for (u32 b = 0; b <= n; b++)
        p.ipdom[b] = ~0u;
    p.ipdom[exit] = exit;
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 k = numbered; k-- > 0;) {
            u32 b = order[k];
            if (b == exit)
                continue;
            u32 best = ~0u;
            for (u32 i = succ_start[b]; i < succ_start[b + 1]; i++) {
                u32 s = succ[i];
                if (p.ipdom[s] == ~0u)
                    continue;
                if (best == ~0u) {
                    best = s;
                    continue;
                }
                u32 x = s, y = best;
                while (x != y) {
                    while (po[x] < po[y])
                        x = p.ipdom[x];
                    while (po[y] < po[x])
                        y = p.ipdom[y];
                }
                best = x;
            }
            if (best != ~0u && p.ipdom[b] != best) {
                p.ipdom[b] = best;
                changed = true;
            }
        }
    }
    for (u32 b = 0; b < n; b++)
        if (p.ipdom[b] == ~0u)
            p.ipdom[b] = exit;
    free(succ_start);
    free(succ);
    free(pred_count);
    free(pred_start);
    free(pred);
    free(po);
    free(order);
    free(stack);
    free(next);
    free(seen);
}

static bool program_init(LaneProgram& p, const IrModule* m) {
    memset(&p, 0, sizeof(p));
    p.m = m;
    p.values = ir_value_count(m);
    p.blocks = ir_block_count(m);
    p.ipdom = (u32*)malloc(sizeof(u32) * (p.blocks + 1));
    p.kind = (u8*)calloc(p.values, 1);
    p.consts = (u64*)calloc(p.values, sizeof(u64));
    p.agg = (u32*)calloc(p.values, sizeof(u32));
    for (u32 v = 1; v < p.values; v++) {
        IrValueKind k = ir_value_kind(m, v);
        if (k == IR_VALUE_CONST) {
            p.kind[v] = 1;
            ir_const_value(m, v, &p.consts[v]);
        } else if (k == IR_VALUE_UNDEF) {
            p.kind[v] = 2;
        } else if (is_aggregate(ir_type(m, v))) {
            p.agg[v] = ++p.agg_slots;
        }
    }
    p.arrays = ir_array_count(m);
    p.array_kind = (IrArrayKind*)calloc(p.arrays + 1, sizeof(IrArrayKind));
    p.array_size = (u32*)calloc(p.arrays + 1, sizeof(u32));
    p.array_values = (const u32**)calloc(p.arrays + 1, sizeof(u32*));
    for (u32 a = 0; a < p.arrays; a++) {
        ir_array_info(m, a, &p.array_kind[a], &p.array_size[a]);
        p.array_values[a] = ir_array_values(m, a);
    }
    for (u32 b = 0; b < p.blocks; b++) {
        u32 n = ir_inst_count(m, b), phis = 0;
        while (phis < n && ir_inst(m, b, phis).opcode == IR_OP_PHI)
            phis++;
        if (phis > p.max_phis)
            p.max_phis = phis;
    }
    compute_ipdom(p);
    return true;
}

static void program_free(LaneProgram& p) {
    free(p.ipdom);
    free(p.kind);
    free(p.consts);
    free(p.agg);
    free(p.array_kind);
    free(p.array_size);
    free(p.array_values);
}

// --- a run -----------------------------------------------------------------------------------------------

struct Entry {
    IrBlock block;
    IrBlock reconv;
    u32 inst; // where to go on in the block (0: not started, phis not taken yet)
    u64 mask;
};

struct Wave {
    u32 first; // its first thread in the group
    u32 lanes;
    Entry stack[STACK_SIZE];
    u32 depth;
    IrBlock prev[MAX_LANES]; // the block each lane came from
    bool done;
    bool blocked; // at a group barrier
};

struct Run {
    const LaneProgram* p;
    u32 wave_lanes;
    u32 threads;
    u32 waves;
    u32 numthreads[3];
    u32 group[3];
    u64* vals;      // threads * values
    u32* aggs;      // agg_slots * threads * 5
    u32** arrays;   // per array: groupshared (one), local (per thread)
    u64* phi_tmp;   // max_phis
    Wave* wave;
    Memory mem;
    u64 work;      // lane instructions
    u64 wave_work; // wave instructions (what a GPU issues), branches left out
    u64 work_limit;
    bool failed;
    char why[160];
};

static void fail(Run& r, const char* fmt, ...) {
    if (r.failed)
        return;
    r.failed = true;
    va_list args;
    va_start(args, fmt);
    vsnprintf(r.why, sizeof(r.why), fmt, args);
    va_end(args);
}

static u64 rd(const Run& r, u32 t, IrVal v) {
    const LaneProgram& p = *r.p;
    if (p.kind[v] == 1)
        return p.consts[v];
    if (p.kind[v] == 2)
        return 0;
    return r.vals[(u64)t * p.values + v];
}

static u32* agg_of(const Run& r, u32 t, IrVal v) {
    u32 slot = r.p->agg[v];
    return slot ? &r.aggs[((u64)(slot - 1) * r.threads + t) * 5] : nullptr;
}

static bool is_undef(const Run& r, IrVal v) {
    return r.p->kind[v] == 2;
}

static u64 fop32(u32 op, f32 a, f32 b) {
    switch (op) {
    case IR_FADD:
        return bits_of(a + b);
    case IR_FSUB:
        return bits_of(a - b);
    case IR_FMUL:
        return bits_of(a * b);
    case IR_FDIV:
        return bits_of(a / b);
    default:
        return bits_of(fmodf(a, b));
    }
}

static u64 binop(Run& r, u32 op, IrType t, u64 a, u64 b) {
    u64 mask = mask_of(t);
    u32 width = int_bits(t);
    if (op >= IR_FADD) {
        if (t == IR_F32)
            return fop32(op, f32_of(a), f32_of(b));
        f64 x = fval(a, t), y = fval(b, t), z;
        switch (op) {
        case IR_FADD:
            z = x + y;
            break;
        case IR_FSUB:
            z = x - y;
            break;
        case IR_FMUL:
            z = x * y;
            break;
        case IR_FDIV:
            z = x / y;
            break;
        default:
            z = fmod(x, y);
            break;
        }
        return fbits(z, t);
    }
    a &= mask;
    b &= mask;
    s64 sa = sext(a, t), sb = sext(b, t);
    switch (op) {
    case IR_ADD:
        return (a + b) & mask;
    case IR_SUB:
        return (a - b) & mask;
    case IR_MUL:
        return (a * b) & mask;
    case IR_UDIV:
        return b ? a / b : mask;
    case IR_UREM:
        return b ? a % b : mask;
    case IR_SDIV:
        return b && !(sb == -1 && sa == sext(1ull << (width - 1), t)) ? (u64)(sa / sb) & mask : mask;
    case IR_SREM:
        return b && sb != -1 ? (u64)(sa % sb) & mask : 0;
    case IR_SHL:
        return (a << (b & (width - 1))) & mask;
    case IR_LSHR:
        return a >> (b & (width - 1));
    case IR_ASHR:
        return (u64)(sa >> (b & (width - 1))) & mask;
    case IR_AND:
        return a & b;
    case IR_OR:
        return a | b;
    case IR_XOR:
        return a ^ b;
    default:
        fail(r, "binop %u", op);
        return 0;
    }
}

static bool fcmp(u32 pred, f64 x, f64 y) {
    bool uno = isnan(x) || isnan(y);
    switch (pred) {
    case IR_FCMP_FALSE:
        return false;
    case IR_FCMP_OEQ:
        return !uno && x == y;
    case IR_FCMP_OGT:
        return !uno && x > y;
    case IR_FCMP_OGE:
        return !uno && x >= y;
    case IR_FCMP_OLT:
        return !uno && x < y;
    case IR_FCMP_OLE:
        return !uno && x <= y;
    case IR_FCMP_ONE:
        return !uno && x != y;
    case IR_FCMP_ORD:
        return !uno;
    case IR_FCMP_UNO:
        return uno;
    case IR_FCMP_UEQ:
        return uno || x == y;
    case IR_FCMP_UGT:
        return uno || x > y;
    case IR_FCMP_UGE:
        return uno || x >= y;
    case IR_FCMP_ULT:
        return uno || x < y;
    case IR_FCMP_ULE:
        return uno || x <= y;
    case IR_FCMP_UNE:
        return uno || x != y;
    default:
        return true;
    }
}

static bool icmp(u32 pred, u64 a, u64 b, IrType t) {
    a &= mask_of(t);
    b &= mask_of(t);
    s64 sa = sext(a, t), sb = sext(b, t);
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
    default:
        return sa <= sb;
    }
}

// Float to integer, saturating and NaN to zero (the IR guards the cases where it matters).
static u64 ftoi(f64 v, IrType to, bool is_signed) {
    u32 w = int_bits(to);
    if (isnan(v))
        return 0;
    v = trunc(v);
    if (is_signed) {
        f64 lo = -ldexp(1.0, (int)w - 1), hi = ldexp(1.0, (int)w - 1) - 1;
        s64 s = v <= lo ? (s64)lo : v >= hi ? (s64)hi : (s64)v;
        return (u64)s & mask_of(to);
    }
    f64 hi = ldexp(1.0, (int)w) - 1;
    if (v <= 0)
        return 0;
    if (w == 64)
        return v >= 18446744073709551615.0 ? ~0ull : (u64)v;
    return v >= hi ? mask_of(to) : (u64)v;
}

static u64 cast(u32 op, IrType from, IrType to, u64 a) {
    switch (op) {
    case IR_TRUNC:
    case IR_BITCAST:
        return a & mask_of(to);
    case IR_ZEXT:
        return a & mask_of(from);
    case IR_SEXT:
        return (u64)sext(a, from) & mask_of(to);
    case IR_FPTOUI:
        return ftoi(fval(a, from), to, false);
    case IR_FPTOSI:
        return ftoi(fval(a, from), to, true);
    case IR_UITOFP:
        return to == IR_F32 ? bits_of((f32)(a & mask_of(from))) : fbits((f64)(a & mask_of(from)), to);
    case IR_SITOFP:
        return to == IR_F32 ? bits_of((f32)sext(a, from)) : fbits((f64)sext(a, from), to);
    case IR_FPTRUNC:
        if (from == IR_F64 && to == IR_F32)
            return bits_of((f32)f64_of(a));
        return fbits(fval(a, from), to);
    default: // IR_FPEXT
        return fbits(fval(a, from), to);
    }
}

static u64 handle_from_heap(u64 index, bool sampler) {
    return (1ull << 52) | ((u64)sampler << 40) | (index & 0xFFFFFFFFull);
}

static u32 lowest(u64 mask) {
    unsigned long i;
    _BitScanForward64(&i, mask);
    return (u32)i;
}

// Texel keys: mip, slice/depth, y and x packed.
static u64 texel_key(u64 mip, u64 x, u64 y, u64 z) {
    return ((mip & 0xF) << 60) | ((z & 0xFFFFF) << 40) | ((y & 0xFFFFF) << 20) | (x & 0xFFFFF);
}

static u64 arg(const Run& r, u32 t, const IrInstView& in, u32 i) {
    return i < in.arg_count ? rd(r, t, in.args[i]) : 0;
}

// Fills a ResRet (4 components and a status) from 32-bit memory for the overload's component width.
static void load_components(Run& r, u64 handle, u64 byte_address, IrType overload, u32* out) {
    u32 width = int_bits(overload);
    for (u32 c = 0; c < 4; c++) {
        if (width == 16) {
            u64 at = byte_address + 2 * c;
            u32 d = mem_load(&r.mem, handle, at & ~3ull);
            out[c] = (at & 2) ? d >> 16 : d & 0xFFFF;
        } else {
            out[c] = mem_load(&r.mem, handle, byte_address + 4 * c);
        }
    }
    out[4] = 1;
}

static void store_component(Run& r, u64 handle, u64 byte_address, IrType overload, u32 c, u64 v) {
    if (int_bits(overload) == 16) {
        u64 at = byte_address + 2 * c, dw = at & ~3ull;
        u32 d = mem_load(&r.mem, handle, dw);
        d = (at & 2) ? (d & 0xFFFFu) | ((u32)(v & 0xFFFF) << 16) : (d & 0xFFFF0000u) | (u32)(v & 0xFFFF);
        mem_store(&r.mem, handle, dw, d);
    } else {
        mem_store(&r.mem, handle, byte_address + 4 * c, (u32)v);
    }
}

static u64 unary_float(u32 op, IrType t, u64 a) {
    if (t == IR_F32) {
        f32 x = f32_of(a);
        switch (op) {
        case DXOP_FAbs:
            return bits_of(fabsf(x));
        case DXOP_Saturate:
            return bits_of(x > 1.0f ? 1.0f : x > 0.0f ? x : 0.0f);
        case DXOP_Sqrt:
            return bits_of(sqrtf(x));
        case DXOP_Rsqrt:
            return bits_of(1.0f / sqrtf(x));
        case DXOP_Exp:
            return bits_of(exp2f(x));
        case DXOP_Log:
            return bits_of(log2f(x));
        case DXOP_Frc:
            return bits_of(x - floorf(x));
        case DXOP_Sin:
            return bits_of(sinf(x));
        case DXOP_Cos:
            return bits_of(cosf(x));
        case DXOP_Round_ne:
            return bits_of(nearbyintf(x));
        case DXOP_Round_ni:
            return bits_of(floorf(x));
        case DXOP_Round_pi:
            return bits_of(ceilf(x));
        default:
            return bits_of(truncf(x));
        }
    }
    f64 x = fval(a, t), z;
    switch (op) {
    case DXOP_FAbs:
        z = fabs(x);
        break;
    case DXOP_Saturate:
        z = x > 1.0 ? 1.0 : x > 0.0 ? x : 0.0;
        break;
    case DXOP_Sqrt:
        z = sqrt(x);
        break;
    case DXOP_Rsqrt:
        z = 1.0 / sqrt(x);
        break;
    case DXOP_Exp:
        z = exp2(x);
        break;
    case DXOP_Log:
        z = log2(x);
        break;
    case DXOP_Frc:
        z = x - floor(x);
        break;
    case DXOP_Sin:
        z = sin(x);
        break;
    case DXOP_Cos:
        z = cos(x);
        break;
    case DXOP_Round_ne:
        z = nearbyint(x);
        break;
    case DXOP_Round_ni:
        z = floor(x);
        break;
    case DXOP_Round_pi:
        z = ceil(x);
        break;
    default:
        z = trunc(x);
        break;
    }
    return fbits(z, t);
}

static u64 bit_count_op(u32 op, IrType t, u64 a) {
    u32 w = int_bits(t);
    a &= mask_of(t);
    switch (op) {
    case DXOP_Countbits:
        return (u64)__popcnt64(a);
    case DXOP_Bfrev: {
        u64 r = 0;
        for (u32 i = 0; i < w; i++)
            if (a >> i & 1)
                r |= 1ull << (w - 1 - i);
        return r;
    }
    case DXOP_FirstbitLo:
        return a ? lowest(a) : 0xFFFFFFFFu;
    case DXOP_FirstbitHi: {
        if (!a)
            return 0xFFFFFFFFu;
        u32 i = w;
        while (!(a >> (i - 1) & 1))
            i--;
        return w - i; // counted from the top, as DXIL does
    }
    default: { // FirstbitSHi
        u64 v = (sext(a, t) < 0) ? ~a & mask_of(t) : a;
        if (!v)
            return 0xFFFFFFFFu;
        u32 i = w;
        while (!(v >> (i - 1) & 1))
            i--;
        return w - i;
    }
    }
}

// A ResRet or scalar result of a sampling operation: a hash of every argument.
static void sample_result(Run& r, u32 t, const IrInstView& in, u32* out) {
    u64 h = in.aux;
    for (u32 i = 1; i < in.arg_count; i++)
        h = mix64(h ^ rd(r, t, in.args[i]));
    for (u32 c = 0; c < 4; c++) {
        u32 f = synth_float(h + c);
        if (int_bits(in.overload) == 16)
            out[c] = f32_to_f16(f32_of(f));
        else if (!is_float(in.overload))
            out[c] = (u32)(mix64(h + c) & 255);
        else
            out[c] = f;
    }
    out[4] = 1;
}

static u64 atomic_apply(u32 op, IrType t, u64 old, u64 v) {
    u64 mask = mask_of(t);
    switch (op) {
    case 0:
        return (old + v) & mask;
    case 1:
        return old & v;
    case 2:
        return old | v;
    case 3:
        return old ^ v;
    case 4:
        return sext(old, t) < sext(v, t) ? old : v & mask;
    case 5:
        return sext(old, t) > sext(v, t) ? old : v & mask;
    case 6:
        return (old & mask) < (v & mask) ? old : v & mask;
    case 7:
        return (old & mask) > (v & mask) ? old : v & mask;
    default:
        return v & mask;
    }
}

// The address of a resource atomic or store: raw buffers take a byte offset alone, textures coordinates.
static void resource_address(const Run& r, u32 t, const IrInstView& in, u32 first, u64 handle, u64* h,
                             u64* address) {
    if (is_undef(r, in.args[first + 1])) {
        *h = handle | SPACE_RAW;
        *address = rd(r, t, in.args[first]) & 0xFFFFFFFFull;
    } else {
        *h = handle | SPACE_TEXEL;
        *address = texel_key(0, rd(r, t, in.args[first]), rd(r, t, in.args[first + 1]),
                             is_undef(r, in.args[first + 2]) ? 0 : rd(r, t, in.args[first + 2])) *
                   4;
    }
}

static u64 atomic64_load(Run& r, u64 h, u64 address, bool wide) {
    u64 v = mem_load(&r.mem, h, address);
    if (wide)
        v |= (u64)mem_load(&r.mem, h, address + 4) << 32;
    return v;
}

static void atomic64_store(Run& r, u64 h, u64 address, bool wide, u64 v) {
    mem_store(&r.mem, h, address, (u32)v);
    if (wide)
        mem_store(&r.mem, h, address + 4, (u32)(v >> 32));
}

// One lane's dx.op call that isn't a wave operation. Aggregates go to `agg`.
static u64 lane_dxop(Run& r, u32 t, u32 lane, const IrInstView& in, u32* agg) {
    u32 op = in.aux;
    IrType ol = in.overload;
    switch (op) {
    case DXOP_ThreadId: {
        u32 c = (u32)arg(r, t, in, 1);
        u32 local = c == 0   ? t % r.numthreads[0]
                    : c == 1 ? t / r.numthreads[0] % r.numthreads[1]
                             : t / (r.numthreads[0] * r.numthreads[1]);
        return r.group[c] * r.numthreads[c] + local;
    }
    case DXOP_GroupId:
        return r.group[arg(r, t, in, 1) % 3];
    case 95: { // ThreadIdInGroup
        u32 c = (u32)arg(r, t, in, 1);
        return c == 0 ? t % r.numthreads[0]
               : c == 1 ? t / r.numthreads[0] % r.numthreads[1]
                        : t / (r.numthreads[0] * r.numthreads[1]);
    }
    case DXOP_FlattenedThreadIdInGroup:
        return t;
    case DXOP_WaveGetLaneIndex:
        return lane;
    case DXOP_WaveGetLaneCount:
        return r.wave_lanes;
    case DXOP_CreateHandleFromHeap:
        return handle_from_heap(arg(r, t, in, 1), arg(r, t, in, 2) & 1);
    case DXOP_CreateHandleFromBinding: {
        u32 fields[4] = {};
        ir_const_fields(r.p->m, in.args[1], fields, 4);
        return (2ull << 52) | ((u64)(fields[2] & 0xFFF) << 40) | ((u64)(fields[3] & 0xFF) << 32) |
               (arg(r, t, in, 2) & 0xFFFFFFFFull);
    }
    case DXOP_AnnotateHandle:
        return arg(r, t, in, 1);
    case DXOP_CBufferLoadLegacy: {
        u64 h = arg(r, t, in, 1) | SPACE_CB, row = arg(r, t, in, 2) & 0xFFFFFFFFull;
        load_components(r, h, row * 16, ol, agg);
        return 0;
    }
    case DXOP_RawBufferLoad: {
        u64 h = arg(r, t, in, 1) | SPACE_RAW;
        u64 address = arg(r, t, in, 2) & 0xFFFFFFFFull;
        if (!is_undef(r, in.args[3]))
            address = address * 65536 + (arg(r, t, in, 3) & 0xFFFFFFFFull);
        if (int_bits(ol) == 64) {
            fail(r, "64-bit raw buffer load");
            return 0;
        }
        load_components(r, h, address, ol, agg);
        return 0;
    }
    case DXOP_RawBufferStore: {
        u64 h = arg(r, t, in, 1) | SPACE_RAW;
        u64 address = arg(r, t, in, 2) & 0xFFFFFFFFull;
        if (!is_undef(r, in.args[3]))
            address = address * 65536 + (arg(r, t, in, 3) & 0xFFFFFFFFull);
        u32 mask = (u32)arg(r, t, in, 8);
        for (u32 c = 0; c < 4; c++)
            if (mask >> c & 1)
                store_component(r, h, address, ol, c, arg(r, t, in, 4 + c));
        return 0;
    }
    case DXOP_BufferLoad: {
        u64 h = arg(r, t, in, 1) | SPACE_TYPED, element = arg(r, t, in, 2) & 0xFFFFFFFFull;
        load_components(r, h, element * 16, IR_I32, agg);
        if (is_float(ol))
            for (u32 c = 0; c < 4; c++) {
                u32 v;
                if (!mem_find(&r.mem, h, element * 16 + 4 * c, &v))
                    agg[c] = synth_float(h ^ (element * 16 + 4 * c));
                if (ol == IR_F16)
                    agg[c] = f32_to_f16(f32_of(agg[c]));
            }
        return 0;
    }
    case DXOP_BufferStore: {
        u64 h = arg(r, t, in, 1) | SPACE_TYPED, element = arg(r, t, in, 2) & 0xFFFFFFFFull;
        u32 mask = (u32)arg(r, t, in, 8);
        for (u32 c = 0; c < 4; c++)
            if (mask >> c & 1) {
                u64 v = arg(r, t, in, 4 + c);
                if (ol == IR_F16)
                    v = bits_of(f16_to_f32((u16)v));
                mem_store(&r.mem, h, element * 16 + 4 * c, (u32)v);
            }
        return 0;
    }
    case DXOP_TextureLoad: {
        u64 h = arg(r, t, in, 1) | SPACE_TEXEL;
        u64 mip = is_undef(r, in.args[2]) ? 0 : arg(r, t, in, 2);
        u64 c[3], o[3];
        for (u32 i = 0; i < 3; i++) {
            c[i] = is_undef(r, in.args[3 + i]) ? 0 : arg(r, t, in, 3 + i);
            o[i] = is_undef(r, in.args[6 + i]) ? 0 : arg(r, t, in, 6 + i);
        }
        u64 key = texel_key(mip, c[0] + o[0], c[1] + o[1], c[2] + o[2]) * 4;
        for (u32 k = 0; k < 4; k++) { // stored as 32-bit values (halves widened)
            u32 v;
            if (!mem_find(&r.mem, h, key + k, &v))
                v = is_float(ol) ? synth_float(h ^ (key + k)) : synth_dword(h, key + k) & 255;
            if (ol == IR_F16)
                v = f32_to_f16(f32_of(v));
            else if (ol == IR_I16)
                v &= 0xFFFF;
            agg[k] = v;
        }
        agg[4] = 1;
        return 0;
    }
    case DXOP_TextureStore: {
        u64 h = arg(r, t, in, 1) | SPACE_TEXEL;
        u64 c[3];
        for (u32 i = 0; i < 3; i++)
            c[i] = is_undef(r, in.args[2 + i]) ? 0 : arg(r, t, in, 2 + i);
        u64 key = texel_key(0, c[0], c[1], c[2]) * 4;
        u32 mask = (u32)arg(r, t, in, 9);
        for (u32 k = 0; k < 4; k++)
            if (mask >> k & 1) {
                u64 v = arg(r, t, in, 5 + k);
                if (ol == IR_F16)
                    v = bits_of(f16_to_f32((u16)v));
                mem_store(&r.mem, h, key + k, (u32)v);
            }
        return 0;
    }
    case DXOP_Sample:
    case DXOP_SampleBias:
    case DXOP_SampleLevel:
    case DXOP_SampleGrad:
    case DXOP_SampleCmp:
    case DXOP_SampleCmpLevelZero:
    case DXOP_SampleCmpLevel:
    case DXOP_SampleCmpBias:
    case DXOP_SampleCmpGrad:
    case DXOP_TextureGather:
    case DXOP_TextureGatherCmp:
    case DXOP_TextureGatherRaw:
        sample_result(r, t, in, agg);
        return 0;
    case DXOP_CalculateLOD: {
        u32 tmp[5];
        sample_result(r, t, in, tmp);
        return bits_of(f32_of(tmp[0]) * 8.0f);
    }
    case DXOP_GetDimensions: {
        u64 h = mix64(arg(r, t, in, 1));
        agg[0] = 16u << (h % 5);
        agg[1] = 16u << (h >> 8 & 3);
        agg[2] = 1 + (u32)(h >> 16 & 3);
        agg[3] = 1 + (u32)(h >> 24 & 7);
        agg[4] = 0;
        return 0;
    }
    case DXOP_AtomicBinOp: {
        u64 h, address;
        resource_address(r, t, in, 3, arg(r, t, in, 1), &h, &address);
        bool wide = int_bits(ol) == 64;
        u64 old = atomic64_load(r, h, address, wide);
        atomic64_store(r, h, address, wide, atomic_apply((u32)arg(r, t, in, 2), ol, old, arg(r, t, in, 6)));
        return old;
    }
    case DXOP_AtomicCompareExchange: {
        u64 h, address;
        resource_address(r, t, in, 2, arg(r, t, in, 1), &h, &address);
        bool wide = int_bits(ol) == 64;
        u64 old = atomic64_load(r, h, address, wide);
        if ((old & mask_of(ol)) == (arg(r, t, in, 5) & mask_of(ol)))
            atomic64_store(r, h, address, wide, arg(r, t, in, 6));
        return old;
    }
    case DXOP_Barrier:
        return 0; // fences, or a sync the scheduler handled
    case DXOP_FAbs:
    case DXOP_Saturate:
    case DXOP_Sqrt:
    case DXOP_Rsqrt:
    case DXOP_Exp:
    case DXOP_Log:
    case DXOP_Frc:
    case DXOP_Sin:
    case DXOP_Cos:
    case DXOP_Round_ne:
    case DXOP_Round_ni:
    case DXOP_Round_pi:
    case DXOP_Round_z:
        return unary_float(op, ol, arg(r, t, in, 1));
    case DXOP_FMax:
    case DXOP_FMin: {
        f64 a = fval(arg(r, t, in, 1), ol), b = fval(arg(r, t, in, 2), ol);
        u64 ab = arg(r, t, in, 1), bb = arg(r, t, in, 2);
        if (isnan(a))
            return bb;
        if (isnan(b))
            return ab;
        return (op == DXOP_FMax ? a >= b : a <= b) ? ab : bb;
    }
    case DXOP_IMax:
    case DXOP_IMin: {
        s64 a = sext(arg(r, t, in, 1), ol), b = sext(arg(r, t, in, 2), ol);
        return (u64)(op == DXOP_IMax ? (a > b ? a : b) : (a < b ? a : b)) & mask_of(ol);
    }
    case DXOP_UMax:
    case DXOP_UMin: {
        u64 a = arg(r, t, in, 1) & mask_of(ol), b = arg(r, t, in, 2) & mask_of(ol);
        return op == DXOP_UMax ? (a > b ? a : b) : (a < b ? a : b);
    }
    case DXOP_FMad:
    case DXOP_Fma: {
        if (ol == IR_F32) {
            f32 a = f32_of(arg(r, t, in, 1)), b = f32_of(arg(r, t, in, 2)), c = f32_of(arg(r, t, in, 3));
            return bits_of(op == DXOP_Fma ? fmaf(a, b, c) : a * b + c);
        }
        return fbits(fma(fval(arg(r, t, in, 1), ol), fval(arg(r, t, in, 2), ol), fval(arg(r, t, in, 3), ol)),
                     ol);
    }
    case DXOP_Bfrev:
    case DXOP_Countbits:
    case DXOP_FirstbitLo:
    case DXOP_FirstbitHi:
    case DXOP_FirstbitSHi:
        return bit_count_op(op, ol, arg(r, t, in, 1));
    case DXOP_LegacyF32ToF16:
        return f32_to_f16(f32_of(arg(r, t, in, 1)));
    case DXOP_LegacyF16ToF32:
        return bits_of(f16_to_f32((u16)arg(r, t, in, 1)));
    case DXOP_Msad: {
        u32 ref = (u32)arg(r, t, in, 1), src = (u32)arg(r, t, in, 2), acc = (u32)arg(r, t, in, 3);
        for (u32 i = 0; i < 4; i++) {
            u32 a = ref >> (8 * i) & 255, b = src >> (8 * i) & 255;
            if (a)
                acc += a > b ? a - b : b - a;
        }
        return acc;
    }
    case DXOP_CheckAccessFullyMapped:
        return 1;
    case DXOP_IsHelperLane:
        return 0;
    case DXOP_LoadInput:
    case DXOP_AttributeAtVertex: {
        // Per thread (pixel or vertex) and element: the same in both runs, whatever wave it is in.
        u64 element = (u64)op << 48 | (arg(r, t, in, 1) & 0xFFFF) << 32 | (arg(r, t, in, 2) & 0xFFFF) << 8 |
                      (arg(r, t, in, 3) & 0xFF) | (op == DXOP_AttributeAtVertex ? (arg(r, t, in, 4) & 3) << 4 : 0);
        u64 seed = mix64(element) ^ t;
        if (is_float(ol)) {
            u32 f = synth_float(seed);
            return ol == IR_F16 ? f32_to_f16(f32_of(f)) : f;
        }
        return mix64(seed) & 255;
    }
    case DXOP_StoreOutput: {
        u64 element = (arg(r, t, in, 1) & 0xFFFF) << 32 | (arg(r, t, in, 2) & 0xFFFF) << 8 | (arg(r, t, in, 3) & 0xFF);
        mem_store(&r.mem, SPACE_IO | element, t, (u32)arg(r, t, in, 4));
        return 0;
    }
    case DXOP_StoreVertexOutput: {
        u64 element =
            (arg(r, t, in, 1) & 0xFFFF) << 32 | (arg(r, t, in, 2) & 0xFFFF) << 8 | (arg(r, t, in, 3) & 0xFF);
        mem_store(&r.mem, SPACE_IO | element, arg(r, t, in, 5), (u32)arg(r, t, in, 4));
        return 0;
    }
    case DXOP_EmitIndices:
        for (u32 i = 0; i < 3; i++)
            mem_store(&r.mem, SPACE_IO | (0xFFFEull << 32) | i, arg(r, t, in, 1), (u32)arg(r, t, in, 2 + i));
        return 0;
    case DXOP_SetMeshOutputCounts:
        return 0;
    case DXOP_Discard:
        if (arg(r, t, in, 1) & 1)
            mem_store(&r.mem, SPACE_IO | (0xFFFFull << 32), t, 1);
        return 0;
    case DXOP_Coverage:
    case DXOP_InnerCoverage:
        return 1;
    case DXOP_ViewID:
    case DXOP_StartVertexLocation:
    case DXOP_StartInstanceLocation:
        return 0;
    default:
        fail(r, "dx.op %u", op);
        return 0;
    }
}

static bool is_wave_op(u32 op) {
    switch (op) {
    case DXOP_WaveActiveBallot:
    case DXOP_WaveActiveBit:
    case DXOP_WaveActiveOp:
    case DXOP_WaveAllBitCount:
    case DXOP_WaveAnyTrue:
    case DXOP_WaveIsFirstLane:
    case DXOP_WaveMatch:
    case DXOP_WaveMultiPrefixBitCount:
    case DXOP_WaveMultiPrefixOp:
    case DXOP_WavePrefixBitCount:
    case DXOP_WaveReadLaneAt:
    case DXOP_WaveReadLaneFirst:
    case DXOP_QuadOp:
    case DXOP_QuadReadLaneAt:
    case DXOP_QuadVote:
    case 114: // WaveAllTrue
    case 115: // WaveActiveAllEqual
    case 121: // WavePrefixOp
    case DXOP_DerivCoarseX:
    case DXOP_DerivCoarseY:
    case DXOP_DerivFineX:
    case DXOP_DerivFineY:
        return true;
    default:
        return false;
    }
}

static u64 reduce(u32 op, bool is_unsigned, IrType t, u64 acc, u64 v) {
    if (is_float(t)) {
        f64 a = fval(acc, t), b = fval(v, t);
        if (t == IR_F32) {
            f32 x = f32_of(acc), y = f32_of(v);
            switch (op) {
            case 0:
                return bits_of(x + y);
            case 1:
                return bits_of(x * y);
            case 2:
                return isnan(x) ? v : isnan(y) ? acc : x <= y ? acc : v;
            default:
                return isnan(x) ? v : isnan(y) ? acc : x >= y ? acc : v;
            }
        }
        switch (op) {
        case 0:
            return fbits(a + b, t);
        case 1:
            return fbits(a * b, t);
        case 2:
            return a <= b ? acc : v;
        default:
            return a >= b ? acc : v;
        }
    }
    u64 mask = mask_of(t);
    switch (op) {
    case 0:
        return (acc + v) & mask;
    case 1:
        return (acc * v) & mask;
    case 2:
        return is_unsigned ? ((acc & mask) <= (v & mask) ? acc : v) : (sext(acc, t) <= sext(v, t) ? acc : v);
    default:
        return is_unsigned ? ((acc & mask) >= (v & mask) ? acc : v) : (sext(acc, t) >= sext(v, t) ? acc : v);
    }
}

// A wave or quad operation over the active lanes `mask` of wave `w`.
static void wave_dxop(Run& r, Wave& w, u64 mask, const IrInstView& in) {
    const LaneProgram& p = *r.p;
    u32 op = in.aux;
    IrType ol = in.overload;
    u64 a[MAX_LANES] = {}, b[MAX_LANES] = {};
    for (u32 l = 0; l < w.lanes; l++) {
        a[l] = arg(r, w.first + l, in, 1);
        b[l] = arg(r, w.first + l, in, 2);
    }
    u32 first = lowest(mask);
    for (u64 m = mask; m; m &= m - 1) {
        u32 l = lowest(m), t = w.first + l;
        u64 result = 0;
        u32* agg = in.value ? agg_of(r, t, in.value) : nullptr;
        switch (op) {
        case DXOP_WaveActiveBallot:
        case DXOP_WaveMatch: {
            u64 bits = 0;
            for (u64 k = mask; k; k &= k - 1) {
                u32 j = lowest(k);
                bool on = op == DXOP_WaveActiveBallot ? (a[j] & 1) != 0
                                                      : (a[j] & mask_of(ol)) == (a[l] & mask_of(ol));
                if (on)
                    bits |= 1ull << j;
            }
            agg[0] = (u32)bits;
            agg[1] = (u32)(bits >> 32);
            agg[2] = agg[3] = 0;
            break;
        }
        case DXOP_WaveAnyTrue:
        case 114: {
            bool any = false, all = true;
            for (u64 k = mask; k; k &= k - 1) {
                bool on = (a[lowest(k)] & 1) != 0;
                any |= on;
                all &= on;
            }
            result = op == DXOP_WaveAnyTrue ? any : all;
            break;
        }
        case 115: {
            bool equal = true;
            for (u64 k = mask; k; k &= k - 1)
                equal &= (a[lowest(k)] & mask_of(ol)) == (a[first] & mask_of(ol));
            result = equal;
            break;
        }
        case DXOP_WaveIsFirstLane:
            result = l == first;
            break;
        case DXOP_WaveReadLaneFirst:
            result = a[first];
            break;
        case DXOP_WaveReadLaneAt:
            result = a[b[l] % w.lanes];
            break;
        case DXOP_WaveAllBitCount:
        case DXOP_WavePrefixBitCount: {
            u32 n = 0;
            for (u64 k = mask; k; k &= k - 1) {
                u32 j = lowest(k);
                if ((op == DXOP_WaveAllBitCount || j < l) && (a[j] & 1))
                    n++;
            }
            result = n;
            break;
        }
        case DXOP_WaveActiveBit: {
            u32 kind = (u32)b[l];
            u64 acc = kind == 0 ? mask_of(ol) : 0;
            for (u64 k = mask; k; k &= k - 1) {
                u64 v = a[lowest(k)];
                acc = kind == 0 ? acc & v : kind == 1 ? acc | v : acc ^ v;
            }
            result = acc & mask_of(ol);
            break;
        }
        case DXOP_WaveActiveOp:
        case 121: {
            u32 kind = (u32)b[l];
            bool is_unsigned = arg(r, t, in, 3) == 1;
            bool started = false;
            u64 acc = 0;
            for (u64 k = mask; k; k &= k - 1) {
                u32 j = lowest(k);
                if (op == 121 && j >= l)
                    break;
                acc = started ? reduce(kind, is_unsigned, ol, acc, a[j]) : a[j];
                started = true;
            }
            if (!started) { // an empty prefix: the operation's identity
                if (kind == 0)
                    acc = is_float(ol) ? fbits(0.0, ol) : 0;
                else if (kind == 1)
                    acc = is_float(ol) ? fbits(1.0, ol) : 1;
                else if (is_float(ol))
                    acc = fbits(kind == 2 ? INFINITY : -INFINITY, ol);
                else if (is_unsigned)
                    acc = kind == 2 ? mask_of(ol) : 0;
                else
                    acc = (kind == 2 ? mask_of(ol) >> 1 : (mask_of(ol) >> 1) + 1) & mask_of(ol);
            }
            result = acc;
            break;
        }
        case DXOP_WaveMultiPrefixBitCount:
        case DXOP_WaveMultiPrefixOp: {
            u32 base = op == DXOP_WaveMultiPrefixOp ? 2 : 2;
            u64 group = arg(r, t, in, base) | arg(r, t, in, base + 1) << 32;
            u64 lanes = group & mask;
            if (op == DXOP_WaveMultiPrefixBitCount) {
                u32 n = 0;
                for (u64 k = lanes; k; k &= k - 1) {
                    u32 j = lowest(k);
                    if (j < l && (a[j] & 1))
                        n++;
                }
                result = n;
            } else {
                u32 kind = (u32)arg(r, t, in, 6);
                u64 acc = kind == 1 ? mask_of(ol) : kind == 4 ? 1 : 0;
                if (is_float(ol) && kind == 4)
                    acc = fbits(1.0, ol);
                if (is_float(ol) && kind == 0)
                    acc = fbits(0.0, ol);
                for (u64 k = lanes; k; k &= k - 1) {
                    u32 j = lowest(k);
                    if (j >= l)
                        break;
                    u64 v = a[j];
                    switch (kind) {
                    case 0:
                        acc = reduce(0, false, ol, acc, v);
                        break;
                    case 1:
                        acc &= v;
                        break;
                    case 2:
                        acc |= v;
                        break;
                    case 3:
                        acc ^= v;
                        break;
                    default:
                        acc = reduce(1, false, ol, acc, v);
                        break;
                    }
                }
                result = acc;
            }
            break;
        }
        case DXOP_QuadOp: {
            u32 kind = (u32)b[l];
            result = a[l ^ (kind == 0 ? 1u : kind == 1 ? 2u : 3u)];
            break;
        }
        case DXOP_QuadReadLaneAt:
            result = a[(l & ~3u) | (u32)(b[l] & 3)];
            break;
        case DXOP_DerivCoarseX:
        case DXOP_DerivCoarseY:
        case DXOP_DerivFineX:
        case DXOP_DerivFineY: { // quad lanes: 0 top left, 1 top right, 2 bottom left, 3 bottom right
            u32 q = l & ~3u, i = l & 3u, from, to;
            if (op == DXOP_DerivCoarseX)
                from = q, to = q + 1;
            else if (op == DXOP_DerivCoarseY)
                from = q, to = q + 2;
            else if (op == DXOP_DerivFineX)
                from = q + (i & 2), to = q + (i & 2) + 1;
            else
                from = q + (i & 1), to = q + (i & 1) + 2;
            result = ol == IR_F32 ? bits_of(f32_of(a[to]) - f32_of(a[from]))
                                  : fbits(fval(a[to], ol) - fval(a[from], ol), ol);
            break;
        }
        case DXOP_QuadVote: {
            bool any = false, all = true;
            for (u32 j = l & ~3u; j < (l & ~3u) + 4; j++) {
                if (!(mask >> j & 1))
                    continue;
                bool on = (a[j] & 1) != 0;
                any |= on;
                all &= on;
            }
            result = b[l] == 0 ? any : all;
            break;
        }
        default:
            fail(r, "wave op %u", op);
            return;
        }
        if (in.value && !p.agg[in.value])
            r.vals[(u64)t * p.values + in.value] = result;
    }
}

static void exec_inst(Run& r, Wave& w, u64 mask, const IrInstView& in) {
    const LaneProgram& p = *r.p;
    r.wave_work++;
    if (in.opcode == IR_OP_DXOP && is_wave_op(in.aux)) {
        wave_dxop(r, w, mask, in);
        r.work += __popcnt64(mask);
        return;
    }
    for (u64 m = mask; m; m &= m - 1) {
        u32 l = lowest(m), t = w.first + l;
        u64 result = 0;
        switch (in.opcode) {
        case IR_OP_BINOP:
            result = binop(r, in.sub, in.type, rd(r, t, in.args[0]), rd(r, t, in.args[1]));
            break;
        case IR_OP_ICMP:
            result = icmp(in.sub, rd(r, t, in.args[0]), rd(r, t, in.args[1]), ir_type(p.m, in.args[0]));
            break;
        case IR_OP_FCMP: {
            IrType at = ir_type(p.m, in.args[0]);
            result = fcmp(in.sub, fval(rd(r, t, in.args[0]), at), fval(rd(r, t, in.args[1]), at));
            break;
        }
        case IR_OP_SELECT:
            if (p.agg[in.value]) {
                const u32* src = agg_of(r, t, (rd(r, t, in.args[0]) & 1) ? in.args[1] : in.args[2]);
                memcpy(agg_of(r, t, in.value), src, 5 * sizeof(u32));
            } else {
                result = (rd(r, t, in.args[0]) & 1) ? rd(r, t, in.args[1]) : rd(r, t, in.args[2]);
            }
            break;
        case IR_OP_CAST:
            result = cast(in.sub, ir_type(p.m, in.args[0]), in.type, rd(r, t, in.args[0]));
            break;
        case IR_OP_EXTRACT: {
            const u32* src = agg_of(r, t, in.args[0]);
            if (!src) {
                fail(r, "extract from a non-aggregate");
                return;
            }
            result = src[in.aux];
            break;
        }
        case IR_OP_DXOP:
            result = lane_dxop(r, t, l, in, in.value && p.agg[in.value] ? agg_of(r, t, in.value) : nullptr);
            break;
        case IR_OP_LOAD:
        case IR_OP_STORE:
        case IR_OP_ATOMIC:
        case IR_OP_CMPXCHG: {
            u32 a = in.aux;
            u32 size = p.array_size[a];
            u32 index = (u32)rd(r, t, in.args[0]);
            if (index >= size) { // out of bounds: reads zero, writes vanish (as DXIL's bounds leave it)
                result = 0;
                break;
            }
            u32* base = p.array_kind[a] == IR_ARRAY_CONSTANT ? (u32*)p.array_values[a]
                        : p.array_kind[a] == IR_ARRAY_LOCAL ? r.arrays[a] + (u64)t * size
                                                             : r.arrays[a];
            if (in.opcode == IR_OP_LOAD) {
                result = base[index];
            } else if (in.opcode == IR_OP_STORE) {
                base[index] = (u32)rd(r, t, in.args[1]);
            } else if (in.opcode == IR_OP_ATOMIC) {
                u32 old = base[index], v = (u32)rd(r, t, in.args[1]);
                static const u8 map[] = {8, 0, 0, 1, 2, 3, 5, 4, 7, 6};
                if (in.sub == IR_ATOMIC_SUB)
                    base[index] = old - v;
                else
                    base[index] = (u32)atomic_apply(map[in.sub], IR_I32, old, v);
                result = old;
            } else {
                u32 old = base[index];
                if (old == (u32)rd(r, t, in.args[1]))
                    base[index] = (u32)rd(r, t, in.args[2]);
                result = old;
            }
            break;
        }
        default:
            fail(r, "opcode %u", in.opcode);
            return;
        }
        if (r.failed)
            return;
        if (in.value && !p.agg[in.value])
            r.vals[(u64)t * p.values + in.value] = result;
    }
    r.work += __popcnt64(mask);
}

static void push(Run& r, Wave& w, IrBlock block, IrBlock reconv, u64 mask) {
    if (w.depth == STACK_SIZE) {
        fail(r, "divergence stack overflow");
        return;
    }
    Entry& e = w.stack[w.depth++];
    e.block = block;
    e.reconv = reconv;
    e.inst = 0;
    e.mask = mask;
}

// Runs wave `w` until it finishes (0), waits at a group barrier (1) or the run fails (-1).
static int run_wave(Run& r, Wave& w) {
    const LaneProgram& p = *r.p;
    while (w.depth) {
        Entry& e = w.stack[w.depth - 1];
        if (!e.mask || e.block == e.reconv || e.block >= p.blocks) {
            w.depth--;
            continue;
        }
        if (r.work > r.work_limit) {
            fail(r, "ran away");
            return -1;
        }
        IrBlock block = e.block;
        u64 mask = e.mask;
        u32 n = ir_inst_count(p.m, block);
        u32 i = e.inst;
        if (i == 0) {
            u32 phis = 0;
            while (phis < n && ir_inst(p.m, block, phis).opcode == IR_OP_PHI)
                phis++;
            for (u64 m = mask; m; m &= m - 1) {
                u32 l = lowest(m), t = w.first + l;
                for (u32 k = 0; k < phis; k++) {
                    IrInstView in = ir_inst(p.m, block, k);
                    u32 j = 0;
                    while (j < in.block_count && in.blocks[j] != w.prev[l])
                        j++;
                    if (j == in.block_count) {
                        fail(r, "phi without the lane's predecessor");
                        return -1;
                    }
                    r.phi_tmp[k] = rd(r, t, in.args[j]);
                }
                for (u32 k = 0; k < phis; k++)
                    r.vals[(u64)t * p.values + ir_inst(p.m, block, k).value] = r.phi_tmp[k];
            }
            i = phis;
        }
        for (; i < n; i++) {
            IrInstView in = ir_inst(p.m, block, i);
            if (in.opcode == IR_OP_BR || in.opcode == IR_OP_CBR || in.opcode == IR_OP_SWITCH ||
                in.opcode == IR_OP_RET)
                break;
            if (in.opcode == IR_OP_DXOP && in.aux == DXOP_Barrier && (arg(r, w.first + lowest(mask), in, 1) & 1) &&
                r.waves > 1) {
                e.inst = i + 1;
                w.blocked = true;
                return 1;
            }
            exec_inst(r, w, mask, in);
            if (r.failed)
                return -1;
        }
        IrInstView term = ir_inst(p.m, block, n - 1);
        if (term.opcode == IR_OP_RET) {
            for (u32 k = 0; k < w.depth; k++)
                w.stack[k].mask &= ~mask;
            continue; // the entry pops with an empty mask
        }
        // Each lane's target.
        IrBlock targets[MAX_LANES];
        for (u64 m = mask; m; m &= m - 1) {
            u32 l = lowest(m), t = w.first + l;
            IrBlock to = term.blocks[0];
            if (term.opcode == IR_OP_CBR) {
                to = (rd(r, t, term.args[0]) & 1) ? term.blocks[0] : term.blocks[1];
            } else if (term.opcode == IR_OP_SWITCH) {
                u64 v = rd(r, t, term.args[0]) & mask_of(ir_type(p.m, term.args[0]));
                for (u32 c = 1; c < term.block_count; c++)
                    if (term.cases[c - 1] == v) {
                        to = term.blocks[c];
                        break;
                    }
            }
            targets[l] = to;
            w.prev[l] = block;
        }
        IrBlock first = targets[lowest(mask)];
        bool uniform = true;
        for (u64 m = mask; m; m &= m - 1)
            uniform &= targets[lowest(m)] == first;
        if (uniform) {
            e.block = first;
            e.inst = 0;
            continue;
        }
        IrBlock reconv = p.ipdom[block];
        e.block = reconv;
        e.inst = 0;
        u64 left = mask;
        // Push in reverse lane order of first appearance so the lowest lane's path runs first.
        IrBlock order[MAX_LANES];
        u64 masks[MAX_LANES];
        u32 count = 0;
        while (left) {
            IrBlock to = targets[lowest(left)];
            u64 group = 0;
            for (u64 m = left; m; m &= m - 1)
                if (targets[lowest(m)] == to)
                    group |= 1ull << lowest(m);
            left &= ~group;
            if (to != reconv) {
                order[count] = to;
                masks[count++] = group;
            }
        }
        for (u32 k = count; k-- > 0;) {
            push(r, w, order[k], reconv, masks[k]);
            if (r.failed)
                return -1;
        }
    }
    w.done = true;
    return 0;
}

static bool run_group(Run& r, const LaneProgram& p, u32 wave_lanes, const u32 numthreads[3], const u32 group[3],
                      u64 work_limit) {
    r.p = &p;
    r.wave_lanes = wave_lanes;
    memcpy(r.numthreads, numthreads, sizeof(r.numthreads));
    memcpy(r.group, group, sizeof(r.group));
    r.threads = numthreads[0] * numthreads[1] * numthreads[2];
    r.waves = (r.threads + wave_lanes - 1) / wave_lanes;
    r.work = 0;
    r.wave_work = 0;
    r.work_limit = work_limit;
    r.failed = false;
    r.why[0] = 0;
    u64 bytes = (u64)r.threads * p.values * 8;
    if (bytes > (1ull << 31)) {
        fail(r, "too big to run (%llu MiB of values)", (unsigned long long)(bytes >> 20));
        return false;
    }
    r.vals = (u64*)calloc((u64)r.threads * p.values, 8);
    r.aggs = (u32*)calloc((u64)(p.agg_slots ? p.agg_slots : 1) * r.threads * 5, 4);
    r.arrays = (u32**)calloc(p.arrays + 1, sizeof(u32*));
    for (u32 a = 0; a < p.arrays; a++)
        if (p.array_kind[a] != IR_ARRAY_CONSTANT)
            r.arrays[a] = (u32*)calloc((u64)p.array_size[a] * (p.array_kind[a] == IR_ARRAY_LOCAL ? r.threads : 1),
                                       4);
    r.phi_tmp = (u64*)calloc(p.max_phis + 1, 8);
    r.wave = (Wave*)calloc(r.waves, sizeof(Wave));
    mem_init(&r.mem);
    if (!r.vals || !r.aggs || !r.wave) {
        fail(r, "out of memory");
        return false;
    }
    for (u32 k = 0; k < r.waves; k++) {
        Wave& w = r.wave[k];
        w.first = k * wave_lanes;
        w.lanes = r.threads - w.first < wave_lanes ? r.threads - w.first : wave_lanes;
        w.depth = 0;
        u64 all = w.lanes == 64 ? ~0ull : (1ull << w.lanes) - 1;
        push(r, w, 0, p.blocks, all);
        for (u32 l = 0; l < MAX_LANES; l++)
            w.prev[l] = IR_NO_BLOCK;
    }
    for (;;) {
        bool all_done = true, any_ran = false;
        for (u32 k = 0; k < r.waves; k++) {
            Wave& w = r.wave[k];
            if (w.done || w.blocked)
                continue;
            any_ran = true;
            if (run_wave(r, w) < 0)
                return false;
        }
        for (u32 k = 0; k < r.waves; k++)
            all_done &= r.wave[k].done;
        if (all_done)
            return true;
        if (!any_ran) { // every wave left waits at a barrier: release them
            for (u32 k = 0; k < r.waves; k++)
                r.wave[k].blocked = false;
        }
    }
}

static void run_free(Run& r, const LaneProgram& p) {
    free(r.vals);
    free(r.aggs);
    if (r.arrays)
        for (u32 a = 0; a < p.arrays; a++)
            free(r.arrays[a]);
    free(r.arrays);
    free(r.phi_tmp);
    free(r.wave);
    mem_free(&r.mem);
    memset(&r, 0, sizeof(r));
}

// --- the command -----------------------------------------------------------------------------------------

struct LaneDiffTotals {
    u32 programs, untranslated, unrun, ran_away, same, different, nothing_stored;
};

static u32 compare_memory(const Memory& a, const Memory& b, bool verbose, const char* key) {
    u32 diffs = 0, shown = 0;
    for (u32 i = 0; i < a.capacity; i++) {
        const MemEntry& e = a.entries[i];
        if (!e.used)
            continue;
        u32 v;
        bool found = mem_find(&b, e.handle, e.address, &v);
        if (!found || v != e.value) {
            diffs++;
            if (verbose && shown++ < 6)
                printf("    %s: handle %016llx address %llx: two-lane %08x, wave64 %s%08x\n", key,
                       (unsigned long long)e.handle, (unsigned long long)e.address, e.value,
                       found ? "" : "(not stored) ", found ? v : synth_dword(e.handle, e.address));
        }
    }
    for (u32 i = 0; i < b.capacity; i++) {
        const MemEntry& e = b.entries[i];
        u32 v;
        if (e.used && !mem_find(&a, e.handle, e.address, &v)) {
            diffs++;
            if (verbose && shown++ < 6)
                printf("    %s: handle %016llx address %llx: two-lane (not stored), wave64 %08x\n", key,
                       (unsigned long long)e.handle, (unsigned long long)e.address, e.value);
        }
    }
    return diffs;
}

int lane_diff_command(int argc, char** argv, const ShaderTarget& target) {
    const char* dir = argv[2];
    const char* only = nullptr;
    bool verbose = false;
    bool graphics = false; // pixel and vertex shaders: the same translation run in waves of 32 and of 64
    bool split = false;    // compute and mesh programs: whole waves (two lanes per thread) and split ones
    bool flat = false;     // compute programs: the default lowering against one that is never flat
    bool predicate = false; // identical desktop wave mapping, compatibility vs predicate SSA
    u32 group[3] = {1, 0, 0};
    u64 work_limit = 40000000;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "-v") == 0)
            verbose = true;
        else if (strcmp(argv[i], "--key") == 0 && i + 1 < argc)
            only = argv[++i];
        else if (strcmp(argv[i], "--graphics") == 0)
            graphics = true;
        else if (strcmp(argv[i], "--split") == 0)
            split = true;
        else if (strcmp(argv[i], "--uniform") == 0)
            g_uniform_memory = true;
        else if (strcmp(argv[i], "--predicate") == 0)
            predicate = true;
        else if (strcmp(argv[i], "--flat") == 0)
            flat = true;
        else if (strcmp(argv[i], "--work") == 0 && i + 1 < argc)
            work_limit = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--group") == 0 && i + 3 < argc) {
            for (u32 k = 0; k < 3; k++)
                group[k] = (u32)atoi(argv[++i]);
        }
    }
    if (predicate && (flat || split || graphics)) {
        fprintf(stderr, "--predicate compares compute backends; do not combine with other modes\n");
        return 1;
    }
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\%s*.info", dir, only ? only : "");
    WIN32_FIND_DATAA fd;
    HANDLE find = FindFirstFileA(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "no dumps match %s\n", pattern);
        return 1;
    }
    IrModule* two = ir_create();
    IrModule* wide = ir_create();
    static IrShaderDesc desc_two, desc_wide;
    TranslatedShader out = {};
    ShaderTarget target_two = {32, 32, true, true}, target_wide = {32, 64, true, true};
    LaneDiffTotals n = {};
    do {
        char key[32] = {};
        snprintf(key, sizeof(key), "%.16s", fd.cFileName);
        ShaderInfo info;
        u8* code = nullptr;
        u32 size = 0;
        if (!shader_tool_load_dump(dir, key, &info, &code, &size))
            continue;
        bool wanted =
            graphics ? info.stage == SHADER_PIXEL || info.stage == SHADER_VERTEX
            : split  ? info.stage == SHADER_MESH || (info.stage == SHADER_COMPUTE && info.wave_size != 32)
                     : info.stage == SHADER_COMPUTE && (predicate || flat || info.wave_size == 64);
        if (!wanted) {
            free(code);
            continue;
        }
        n.programs++;
        bool ok;
        if (predicate) {
            IrTranslateOptions options = {};
            options.predicate = true;
            ok = shader_translate_ir(code, size, info, target, two, &desc_two, &out);
            if (ok)
                ok = shader_translate_ir(code, size, info, target, wide, &desc_wide, &out, &options);
            if (ok && !desc_wide.predicate_backend) {
                printf("%s: compatibility fallback (not compared)\n", key);
                n.untranslated++;
                free(code);
                continue;
            }
        } else if (flat) { // both with two lanes per thread where the program has 64; "two" is the flat one
            IrTranslateOptions flat_options = {}, branchy = {};
            flat_options.flat = IR_FLAT_ALWAYS;
            branchy.flat = IR_FLAT_NEVER;
            ok = shader_translate_ir(code, size, info, target_two, two, &desc_two, &out, &flat_options);
            if (ok)
                ok = shader_translate_ir(code, size, info, target_two, wide, &desc_wide, &out, &branchy);
        } else if (split) {
            IrTranslateOptions whole = {};
            whole.whole_waves = true;
            ok = shader_translate_ir(code, size, info, target_two, two, &desc_two, &out, &whole);
            if (ok)
                ok = shader_translate_ir(code, size, info, target_two, wide, &desc_wide, &out);
        } else {
            ok = shader_translate_ir(code, size, info, target_two, two, &desc_two, &out);
            if (ok)
                ok = shader_translate_ir(code, size, info, target_wide, wide, &desc_wide, &out);
        }
        free(code);
        if (graphics && ok) { // graphics translations don't depend on the wave size: 256 threads (64 quads)
            desc_two.desc.numthreads[0] = desc_wide.desc.numthreads[0] = 256;
            desc_two.desc.numthreads[1] = desc_wide.desc.numthreads[1] = 1;
            desc_two.desc.numthreads[2] = desc_wide.desc.numthreads[2] = 1;
            desc_wide.desc.wave_size = 64;
        }
        if (ok && split && desc_two.desc.numthreads[0] == desc_wide.desc.numthreads[0]) {
            n.programs--;
            continue; // its waves stay whole
        }
        if (!ok || (!predicate && !flat && !split && desc_wide.desc.wave_size != 64)) {
            n.untranslated++;
            if (verbose)
                printf("%s: not translated both ways (%s)\n", key, ok ? "no wave64 translation" : out.error);
            continue;
        }
        LaneProgram pa, pb;
        program_init(pa, two);
        program_init(pb, wide);
        static Run ra, rb;
        u32 wave_a = predicate ? desc_two.desc.wave_size : 32;
        u32 wave_b = predicate ? desc_wide.desc.wave_size : (flat || split ? 32 : 64);
        bool a_ok = run_group(ra, pa, wave_a, desc_two.desc.numthreads, group, work_limit);
        bool b_ok = run_group(rb, pb, wave_b, desc_wide.desc.numthreads, group, work_limit);
        if (!a_ok || !b_ok) {
            bool away = (!a_ok && strcmp(ra.why, "ran away") == 0) || (!b_ok && strcmp(rb.why, "ran away") == 0);
            if (away)
                n.ran_away++;
            else
                n.unrun++;
            if (verbose || !away)
                printf("%s: not run (two-lane: %s, wave64: %s)\n", key, a_ok ? "ok" : ra.why, b_ok ? "ok" : rb.why);
        } else {
            u32 diffs = compare_memory(ra.mem, rb.mem, true, key);
            if (diffs && graphics && verbose) { // same module: the first values the runs disagree on
                u32 shown = 0;
                for (u32 v = 1; v < pa.values && shown < 12; v++) {
                    if (pa.kind[v] || pa.agg[v])
                        continue;
                    for (u32 t = 0; t < ra.threads; t++) {
                        u64 x = ra.vals[(u64)t * pa.values + v], y = rb.vals[(u64)t * pa.values + v];
                        if (x != y) {
                            printf("    value %%%u thread %u: waves of 32 %llx, of 64 %llx\n", v, t,
                                   (unsigned long long)x, (unsigned long long)y);
                            shown++;
                            break;
                        }
                    }
                }
            }
            if (diffs) {
                n.different++;
                printf("%s: %u stored dwords differ (two-lane %u stores, wave64 %u; %llu / %llu lane instructions)\n",
                       key, diffs, ra.mem.count, rb.mem.count, (unsigned long long)ra.work,
                       (unsigned long long)rb.work);
            } else {
                if (!ra.mem.count)
                    n.nothing_stored++;
                n.same++;
                if (verbose || (flat && desc_two.insts_final != desc_wide.insts_final))
                    printf("%s: same (%u dwords stored; %u / %u instructions, %llu / %llu wave instructions "
                           "run)\n",
                           key, ra.mem.count, desc_two.insts_final, desc_wide.insts_final,
                           (unsigned long long)ra.wave_work, (unsigned long long)rb.wave_work);
            }
        }
        run_free(ra, pa);
        run_free(rb, pb);
        program_free(pa);
        program_free(pb);
        fflush(stdout);
    } while (FindNextFileA(find, &fd));
    FindClose(find);
    ir_destroy(two);
    ir_destroy(wide);
    printf("lane-diff: %u %s programs: %u the same (%u stored nothing), %u differ, %u not translated "
           "both ways, %u not run, %u ran away\n",
           n.programs,
           predicate ? "compute backend"
           : graphics ? "pixel and vertex"
           : flat   ? "compute"
           : split  ? "split"
                    : "wave64 compute",
           n.same, n.nothing_stored, n.different, n.untranslated, n.unrun, n.ran_away);
    return n.different || (predicate && n.same == n.nothing_stored) ? 1 : 0;
}
