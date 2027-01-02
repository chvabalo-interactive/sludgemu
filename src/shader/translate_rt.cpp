// Ray tracing programs: finding the traversal loops titles compile from console ray queries, which the
// translation lifts onto desktop inline ray queries (see translate_rt.h).
//
// A console ray query is HLSL the title compiles into its own program: the query's state lives in
// registers, and one step of the traversal (Proceed) is a loop that hands node addresses to
// image_bvh*_intersect_ray and reads the structure's memory for everything else (instance transforms,
// metadata, the parent links its stack falls back on). That loop is the traversal region: the lifting
// replaces it as a whole, and the program's code before and after it (the query's set-up, and the getters
// reading the committed hit) stays translated code.

#include "shader/translate_rt.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shader/text.h"
#include "shader/translate_internal.h"

// --- control flow ------------------------------------------------------------------------------------

static bool bit_test(const u64* set, u32 i) {
    return (set[i / 64] >> (i % 64)) & 1;
}

static void bit_set(u64* set, u32 i) {
    set[i / 64] |= 1ull << (i % 64);
}

// Block numbers in reverse postorder from the entry (unreached blocks left out), and each block's place in
// it (~0u where unreached).
static u32 reverse_postorder(const Program& p, u32* order, u32* index) {
    u32 n = p.block_count;
    u32* stack = (u32*)malloc(n * 2 * sizeof(u32));
    u8* state = (u8*)calloc(n, 1); // 0 new, 1 on the stack, 2 done
    if (!stack || !state) {
        free(stack);
        free(state);
        return 0;
    }
    u32 count = 0, top = 0;
    stack[top++] = 0;
    stack[top++] = 0;
    state[0] = 1;
    while (top) {
        u32 b = stack[top - 2];
        u32& edge = stack[top - 1];
        if (edge < 2) {
            s32 next = p.blocks[b].next[edge++];
            if (next >= 0 && !state[next]) {
                state[next] = 1;
                stack[top++] = (u32)next;
                stack[top++] = 0;
            }
            continue;
        }
        state[b] = 2;
        order[count++] = b;
        top -= 2;
    }
    for (u32 i = 0; i < n; i++)
        index[i] = ~0u;
    for (u32 i = 0; i < count / 2; i++) {
        u32 swap = order[i];
        order[i] = order[count - 1 - i];
        order[count - 1 - i] = swap;
    }
    for (u32 i = 0; i < count; i++)
        index[order[i]] = i;
    free(stack);
    free(state);
    return count;
}

// Immediate dominators by the iterative algorithm of Cooper, Harvey and Kennedy ("A Simple, Fast Dominance
// Algorithm"), over the reverse postorder. idom[entry] = entry; unreached blocks get ~0u.
static void dominators(const Program& p, const RtFlow& f, u32* idom) {
    for (u32 b = 0; b < p.block_count; b++)
        idom[b] = ~0u;
    if (!f.order_count)
        return;
    idom[f.order[0]] = f.order[0];
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 i = 1; i < f.order_count; i++) {
            u32 b = f.order[i];
            u32 found = ~0u;
            for (u32 k = f.pred_first[b]; k < f.pred_first[b + 1]; k++) {
                u32 q = f.preds[k];
                if (idom[q] == ~0u)
                    continue;
                if (found == ~0u) {
                    found = q;
                    continue;
                }
                u32 a = q, c = found;
                while (a != c) {
                    while (f.rpo_index[a] > f.rpo_index[c])
                        a = idom[a];
                    while (f.rpo_index[c] > f.rpo_index[a])
                        c = idom[c];
                }
                found = a;
            }
            if (found != idom[b]) {
                idom[b] = found;
                changed = true;
            }
        }
    }
}

bool rt_dominates(const RtFlow& f, u32 a, u32 b) {
    if (f.idom[b] == ~0u || f.idom[a] == ~0u)
        return false;
    while (true) {
        if (a == b)
            return true;
        if (f.idom[b] == b)
            return false;
        b = f.idom[b];
    }
}

// Natural loops: one per header (the target of an edge from a block it dominates), its body every block
// reaching a back edge's source without passing the header. Loops sharing a header are one loop. Parents
// are the smallest enclosing loop.
static bool find_loops(const Program& p, RtFlow& f) {
    u32 n = p.block_count;
    u32 words = (n + 63) / 64;
    f.body_words = words;
    u32* work = (u32*)malloc(n * sizeof(u32));
    if (!work)
        return false;
    for (u32 i = 0; i < f.order_count; i++) {
        u32 h = f.order[i];
        bool header = false;
        for (u32 k = f.pred_first[h]; k < f.pred_first[h + 1]; k++)
            header |= rt_dominates(f, h, f.preds[k]);
        if (!header)
            continue;
        if (f.loop_count == RT_MAX_LOOPS) {
            free(work);
            return false;
        }
        RtLoop& l = f.loops[f.loop_count];
        l.header = h;
        l.parent = ~0u;
        l.body = (u64*)calloc(words, sizeof(u64));
        if (!l.body) {
            free(work);
            return false;
        }
        f.loop_count++;
        bit_set(l.body, h);
        u32 top = 0;
        for (u32 k = f.pred_first[h]; k < f.pred_first[h + 1]; k++) {
            u32 q = f.preds[k];
            if (rt_dominates(f, h, q) && !bit_test(l.body, q)) {
                bit_set(l.body, q);
                work[top++] = q;
            }
        }
        while (top) {
            u32 b = work[--top];
            for (u32 k = f.pred_first[b]; k < f.pred_first[b + 1]; k++) {
                u32 q = f.preds[k];
                if (f.rpo_index[q] != ~0u && !bit_test(l.body, q)) {
                    bit_set(l.body, q);
                    work[top++] = q;
                }
            }
        }
        l.blocks = 0;
        for (u32 b = 0; b < n; b++)
            l.blocks += bit_test(l.body, b);
    }
    free(work);
    // Parents: the smallest other loop whose body holds the header.
    for (u32 i = 0; i < f.loop_count; i++) {
        RtLoop& l = f.loops[i];
        for (u32 j = 0; j < f.loop_count; j++) {
            const RtLoop& o = f.loops[j];
            if (j == i || !bit_test(o.body, l.header) || o.blocks <= l.blocks)
                continue;
            if (l.parent == ~0u || o.blocks < f.loops[l.parent].blocks)
                l.parent = j;
        }
    }
    return true;
}

bool rt_flow_build(const Program& p, RtFlow& f) {
    memset(&f, 0, sizeof(f));
    u32 n = p.block_count;
    f.order = (u32*)malloc(n * sizeof(u32));
    f.rpo_index = (u32*)malloc(n * sizeof(u32));
    f.idom = (u32*)malloc(n * sizeof(u32));
    f.pred_first = (u32*)calloc(n + 1, sizeof(u32));
    f.preds = (u32*)malloc((2 * n + 1) * sizeof(u32));
    if (!f.order || !f.rpo_index || !f.idom || !f.pred_first || !f.preds)
        return false;
    f.order_count = reverse_postorder(p, f.order, f.rpo_index);
    // Predecessors of reached blocks, counted then placed.
    for (u32 b = 0; b < n; b++)
        for (u32 k = 0; k < 2; k++) {
            s32 next = p.blocks[b].next[k];
            if (next >= 0 && f.rpo_index[b] != ~0u && !(k == 1 && p.blocks[b].next[0] == next))
                f.pred_first[next + 1]++;
        }
    for (u32 b = 0; b < n; b++)
        f.pred_first[b + 1] += f.pred_first[b];
    u32* fill = (u32*)malloc(n * sizeof(u32));
    if (!fill)
        return false;
    memcpy(fill, f.pred_first, n * sizeof(u32));
    for (u32 b = 0; b < n; b++)
        for (u32 k = 0; k < 2; k++) {
            s32 next = p.blocks[b].next[k];
            if (next >= 0 && f.rpo_index[b] != ~0u && !(k == 1 && p.blocks[b].next[0] == next))
                f.preds[fill[next]++] = b;
        }
    free(fill);
    dominators(p, f, f.idom);
    return find_loops(p, f);
}

void rt_flow_release(RtFlow& f) {
    for (u32 i = 0; i < f.loop_count; i++)
        free(f.loops[i].body);
    free(f.order);
    free(f.rpo_index);
    free(f.idom);
    free(f.pred_first);
    free(f.preds);
    memset(&f, 0, sizeof(f));
}

bool rt_loop_holds(const RtFlow& f, u32 loop, u32 block) {
    return bit_test(f.loops[loop].body, block);
}

// --- registers ---------------------------------------------------------------------------------------

static void reg_add(RegSet& s, u32 reg) {
    s.w[reg / 64] |= 1ull << (reg % 64);
}

static bool reg_has(const RegSet& s, u32 reg) {
    return (s.w[reg / 64] >> (reg % 64)) & 1;
}

static void add_operand(RegSet& s, const RdnaOperand& o, u32 count) {
    if (o.kind == OPND_VGPR) {
        for (u32 k = 0; k < count; k++)
            reg_add(s, REG_VGPR((o.reg + k) & 255));
    } else if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL)) {
        for (u32 k = 0; k < count; k++)
            reg_add(s, (o.reg + k) & 127);
    } else if (o.kind == OPND_SPECIAL && o.reg == SRC_SCC) {
        reg_add(s, REG_SCC);
    } else if (o.kind == OPND_SPECIAL && o.reg == SRC_VCCZ) {
        reg_add(s, SRC_VCC_LO);
    } else if (o.kind == OPND_SPECIAL && o.reg == SRC_EXECZ) {
        reg_add(s, SRC_EXEC_LO);
    }
}

static u32 operand_count(const RdnaOperand& o) {
    return o.count ? o.count : 1u;
}

static bool is_scalar_alu(const RdnaInst& in) {
    return in.enc == ENC_SOP1 || in.enc == ENC_SOP2 || in.enc == ENC_SOPC || in.enc == ENC_SOPK;
}

// The registers an instruction reads and writes. Vector instructions read EXEC; scalar ALU instructions
// write SCC (more than do, which only makes it live less long), and those choosing by it read it.
// Wave32 lane masks are one SGPR, whatever the operand says.
static u32 mask_count(const Translator& t, const RdnaInst& in, const RdnaOperand& o, bool is_dst, u32 index) {
    u32 count = operand_count(o);
    if (!t.wave32 || count != 2 || o.kind == OPND_VGPR)
        return count;
    const char* name = rdna_op_name(in.op);
    bool compare = strncmp(name, "v_cmp", 5) == 0;
    if (is_dst && (index == 1 || compare))
        return 1;
    if (!is_dst && index == 2 &&
        (in.op == OP_V_CNDMASK_B32 || in.op == OP_V_ADD_CO_CI_U32 || in.op == OP_V_SUB_CO_CI_U32 ||
         in.op == OP_V_SUBREV_CO_CI_U32))
        return 1;
    return count;
}

static void inst_registers(const Translator& t, const RdnaInst& in, RegSet& reads, RegSet& writes) {
    memset(&reads, 0, sizeof(reads));
    memset(&writes, 0, sizeof(writes));
    for (u32 j = 0; j < in.num_src; j++)
        add_operand(reads, in.src[j], mask_count(t, in, in.src[j], false, j));
    if (in.enc == ENC_MIMG) {
        if (in.mem.nsa_count)
            for (u32 k = 0; k < in.mem.nsa_count && k < sizeof(in.mem.nsa_addr); k++)
                reg_add(reads, REG_VGPR(in.mem.nsa_addr[k]));
        else if (in.src[0].kind == OPND_VGPR)
            for (u32 k = 0; k < rdna_image_address_count(in.op, in.mem.dim); k++)
                reg_add(reads, REG_VGPR((in.src[0].reg + k) & 255));
    }
    const char* name = rdna_op_name(in.op);
    bool store = strstr(name, "store") || strstr(name, "atomic") || strncmp(name, "ds_write", 8) == 0 ||
                 in.enc == ENC_EXP;
    bool vector = !is_scalar_alu(in) && in.enc != ENC_SOPP && in.enc != ENC_SMEM;
    if (vector)
        reg_add(reads, SRC_EXEC_LO);
    for (u32 d = 0; d < 2; d++) {
        if (store && d == 0)
            add_operand(reads, in.dst[0], operand_count(in.dst[0])); // the data
        else
            add_operand(writes, in.dst[d], mask_count(t, in, in.dst[d], true, d));
    }
    if (is_scalar_alu(in)) {
        if (in.op == OP_S_CSELECT_B32 || in.op == OP_S_CSELECT_B64 || in.op == OP_S_CMOV_B32 ||
            in.op == OP_S_CMOV_B64 || in.op == OP_S_ADDC_U32 || in.op == OP_S_SUBB_U32 ||
            in.op == OP_S_CMOVK_I32)
            reg_add(reads, REG_SCC);
        if (in.op == OP_S_CMOV_B32 || in.op == OP_S_CMOV_B64 || in.op == OP_S_CMOVK_I32)
            add_operand(reads, in.dst[0], operand_count(in.dst[0]));
        if (in.enc == ENC_SOPK && in.op >= OP_S_CMPK_EQ_I32 && in.op <= OP_S_CMPK_LE_U32) {
            add_operand(reads, in.dst[0], 1);
            memset(&writes, 0, sizeof(writes));
        }
        if (in.op != OP_S_MOV_B32 && in.op != OP_S_MOV_B64 && in.op != OP_S_MOVK_I32 &&
            in.op != OP_S_CSELECT_B32 && in.op != OP_S_CSELECT_B64 && in.op != OP_S_CMOV_B32 &&
            in.op != OP_S_CMOV_B64)
            reg_add(writes, REG_SCC);
    }
    if (in.op == OP_S_CBRANCH_SCC0 || in.op == OP_S_CBRANCH_SCC1)
        reg_add(reads, REG_SCC);
    if (in.op == OP_S_CBRANCH_VCCZ || in.op == OP_S_CBRANCH_VCCNZ)
        reg_add(reads, SRC_VCC_LO);
    if (in.op == OP_S_CBRANCH_EXECZ || in.op == OP_S_CBRANCH_EXECNZ)
        reg_add(reads, SRC_EXEC_LO);
    // Partial vector writes keep part of the destination.
    if (in.dst[0].kind == OPND_VGPR &&
        (strstr(name, "mac") || strstr(name, "fmac") || (in.enc == ENC_VOP3 && (in.op_sel & 8)) ||
         (in.has_sdwa && in.sdwa.dst_sel != SDWA_DWORD)))
        add_operand(reads, in.dst[0], operand_count(in.dst[0]));
}

static void put_register(Text& out, u32 reg) {
    if (reg == REG_SCC)
        out.put(" scc");
    else if (reg >= 128)
        out.put(" v%u", reg - 128);
    else if (reg == SRC_VCC_LO)
        out.put(" vcc");
    else if (reg == SRC_EXEC_LO)
        out.put(" exec");
    else if (reg == SRC_M0)
        out.put(" m0");
    else if (reg < 106)
        out.put(" s%u", reg);
}

// --- traversal regions -------------------------------------------------------------------------------

static bool is_intersection(RdnaOp op) {
    return op == OP_IMAGE_BVH_INTERSECT_RAY || op == OP_IMAGE_BVH64_INTERSECT_RAY;
}

// What a loop's body does that a traversal step doesn't: memory writes (but LDS ones), atomics, exports
// and barriers.
struct LoopTraits {
    u32 stores, atomics, exports, barriers;
};

static LoopTraits loop_traits(const Program& p, const RtFlow& f, u32 loop) {
    LoopTraits r = {};
    for (u32 b = 0; b < p.block_count; b++) {
        if (!rt_loop_holds(f, loop, b))
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& in = p.insts[i];
            const char* name = rdna_op_name(in.op);
            bool lds = strncmp(name, "ds_", 3) == 0;
            if (!lds && (strstr(name, "_store") || strstr(name, "store_")))
                r.stores++;
            if (!lds && strstr(name, "atomic"))
                r.atomics++;
            if (in.enc == ENC_EXP)
                r.exports++;
            if (in.op == OP_S_BARRIER)
                r.barriers++;
        }
    }
    return r;
}

// --- value roles -------------------------------------------------------------------------------------

// What a register holds where a traversal region ends, as far as the region's code tells: what the
// lifting has to write into it from the desktop query.
enum RtRole : u32 {
    ROLE_ENTRY = 1u << 0,   // the value from before the region (what a miss leaves)
    ROLE_ZERO = 1u << 1,    // constant 0
    ROLE_CONST = 1u << 2,   // another constant
    ROLE_NODE = 1u << 3,    // a node pointer the traversal visits, as its intersection read it
    ROLE_RESULT0 = 1u << 4, // intersection results: a triangle's t numerator and denominator,
    ROLE_RESULT1 = 1u << 5, // its barycentric numerators, or a box's children
    ROLE_RESULT2 = 1u << 6,
    ROLE_RESULT3 = 1u << 7,
    ROLE_RCP_DEN = 1u << 8, // 1 / the t denominator
    ROLE_T = 1u << 9,       // the hit distance
    ROLE_BARY_I = 1u << 10, // the barycentrics
    ROLE_BARY_J = 1u << 11,
    ROLE_HIT_KIND = 1u << 12,   // 0xFE (front face) or 0xFF
    ROLE_ITERATIONS = 1u << 13, // the iteration counter
    ROLE_MEMORY = 1u << 14,     // loaded from memory (structure data, the LDS stack)
    ROLE_OTHER = 1u << 15,      // computed some other way
    ROLE_NODE_TOP = 1u << 16,   // an HT TLAS intersection's node pointer (an instance)
    ROLE_CLEARED = 1u << 17,    // cleared in place (v_cndmask r, r, 0): ShortStack's pending instance
};

static const char* const k_role_names[] = {"entry", "zero", "const", "node",  "res0", "res1",
                                           "res2",  "res3", "rcp",   "t",     "bi",   "bj",
                                           "hk",    "iter", "mem",   "other", "top",  "clr"};

struct RdCacheSlot {
    u64 key;
    u32 offset;
    u32 count;
    u8 used;
};

struct NpCacheSlot {
    u64 key;
    u32 value;
    u8 used;
};

struct Scan {
    const Translator* t;
    const Program* p;
    const RtFlow* f;
    RegSet* reads;  // per instruction
    RegSet* writes; // per instruction
    u32 loop;       // the region
    u32 ix[2];      // its intersections
    u32 ix_count;
    // Role memo per instruction (results of one-register writes; others aren't traced through).
    u32* memo;
    u8* memo_state; // 0 none, 1 in progress, 2 done
    bool changed;
    // Reaching definition search scratch.
    u8* visited; // per block: bit 0 searched on paths within one iteration, bit 1 around the loop
    const ExecNesting* nesting;
    // Per intersection: the register holding its node pointer and the instruction reading it there.
    u32 node_reg[2];
    u32 node_at[2];
    // HT: the scalar register the TLAS intersection's node pointer is copied from (the TLAS walk's current
    // node, an instance while the BLAS loop runs); ~0u if none.
    u32 top_scalar;
    // Per-loop memoization caches for reaching_defs and node_pointer_read (cleared in scan_begin).
    RdCacheSlot* rd_slots;
    u32 rd_cap;
    u32 rd_count;
    u32* rd_defs;
    u32 rd_defs_count;
    u32 rd_defs_cap;
    NpCacheSlot* np_slots;
    u32 np_cap;
    u32 np_count;
};

static u32 scan_hash_key(u64 k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ull;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebull;
    k ^= k >> 31;
    return (u32)k;
}

static void scan_clear_caches(Scan& s) {
    if (s.rd_slots && s.rd_cap)
        memset(s.rd_slots, 0, s.rd_cap * sizeof(RdCacheSlot));
    s.rd_count = 0;
    s.rd_defs_count = 0;
    if (s.np_slots && s.np_cap)
        memset(s.np_slots, 0, s.np_cap * sizeof(NpCacheSlot));
    s.np_count = 0;
}

static void scan_clear_np_cache(Scan& s) {
    if (s.np_slots && s.np_cap)
        memset(s.np_slots, 0, s.np_cap * sizeof(NpCacheSlot));
    s.np_count = 0;
}

static void scan_release(Scan& s) {
    free(s.rd_slots);
    free(s.rd_defs);
    free(s.np_slots);
    s.rd_slots = nullptr;
    s.rd_defs = nullptr;
    s.np_slots = nullptr;
    s.rd_cap = s.rd_count = s.rd_defs_count = s.rd_defs_cap = 0;
    s.np_cap = s.np_count = 0;
}

static bool rd_cache_grow(Scan& s) {
    u32 new_cap = s.rd_cap ? s.rd_cap * 2 : 256;
    RdCacheSlot* ns = (RdCacheSlot*)calloc(new_cap, sizeof(RdCacheSlot));
    if (!ns)
        return false;
    u32 mask = new_cap - 1;
    for (u32 i = 0; i < s.rd_cap; i++) {
        if (!s.rd_slots[i].used)
            continue;
        u32 idx = scan_hash_key(s.rd_slots[i].key) & mask;
        while (ns[idx].used)
            idx = (idx + 1) & mask;
        ns[idx] = s.rd_slots[i];
    }
    free(s.rd_slots);
    s.rd_slots = ns;
    s.rd_cap = new_cap;
    return true;
}

static bool np_cache_grow(Scan& s) {
    u32 new_cap = s.np_cap ? s.np_cap * 2 : 256;
    NpCacheSlot* ns = (NpCacheSlot*)calloc(new_cap, sizeof(NpCacheSlot));
    if (!ns)
        return false;
    u32 mask = new_cap - 1;
    for (u32 i = 0; i < s.np_cap; i++) {
        if (!s.np_slots[i].used)
            continue;
        u32 idx = scan_hash_key(s.np_slots[i].key) & mask;
        while (ns[idx].used)
            idx = (idx + 1) & mask;
        ns[idx] = s.np_slots[i];
    }
    free(s.np_slots);
    s.np_slots = ns;
    s.np_cap = new_cap;
    return true;
}

#define DEF_ENTRY 0xFFFFFFFFu
#define MAX_DEFS  64

static bool vector_destination(const RdnaInst& in) {
    return in.dst[0].kind == OPND_VGPR;
}

static void add_def(u32* defs, u32* count, u32 def) {
    for (u32 k = 0; k < *count; k++)
        if (defs[k] == def)
            return;
    if (*count < MAX_DEFS)
        defs[(*count)++] = def;
}

// Searches back from instruction `at` (exclusive) of block `b` for writes of `reg` reaching instruction
// `use`, within the region. A scalar write ends the path; so does a vector write if every lane `use` runs
// with ran it, which the EXEC nesting tells on paths that don't go around the loop (lanes outside a
// write's EXEC keep the older value, which the search goes on to find). Paths into the region's header
// from outside reach the entry value.
static void search_defs(Scan& s, u32 reg, u32 use, u32 b, u32 at, bool around, u32* defs, u32* count) {
    const Program& p = *s.p;
    bool covered = false; // a vector write found later in this block, with EXEC unchanged since here
    for (u32 i = at; i-- > p.blocks[b].first;) {
        if (reg_has(s.writes[i], reg) && !covered) {
            add_def(defs, count, i);
            if (!vector_destination(p.insts[i]) ||
                (!around && s.nesting && exec_nesting_inside(s.nesting, use, i)))
                return;
            covered = true;
        }
        if (reg_has(s.writes[i], SRC_EXEC_LO))
            covered = false;
    }
    const RtFlow& f = *s.f;
    bool header = b == f.loops[s.loop].header;
    if (header)
        add_def(defs, count, DEF_ENTRY);
    for (u32 k = f.pred_first[b]; k < f.pred_first[b + 1]; k++) {
        u32 q = f.preds[k];
        if (!rt_loop_holds(f, s.loop, q))
            continue;
        bool q_around = around || header; // into the header from inside: a back edge
        u8 bit = q_around ? 2 : 1;
        if (s.visited[q] & bit)
            continue;
        s.visited[q] |= bit;
        search_defs(s, reg, use, q, p.blocks[q].end, q_around, defs, count);
    }
}

static u32 reaching_defs(Scan& s, u32 reg, u32 at, u32* defs) {
    u64 key = ((u64)reg << 32) | (u64)at;
    if (s.rd_slots && s.rd_cap) {
        u32 mask = s.rd_cap - 1;
        u32 idx = scan_hash_key(key) & mask;
        while (s.rd_slots[idx].used) {
            if (s.rd_slots[idx].key == key) {
                u32 count = s.rd_slots[idx].count;
                if (count)
                    memcpy(defs, s.rd_defs + s.rd_slots[idx].offset, count * sizeof(u32));
                return count;
            }
            idx = (idx + 1) & mask;
        }
    }
    memset(s.visited, 0, s.p->block_count);
    u32 count = 0;
    search_defs(s, reg, at, s.p->block_of[at], at, false, defs, &count);
    if (s.rd_count * 4 >= s.rd_cap * 3)
        rd_cache_grow(s);
    if (s.rd_defs_count + count > s.rd_defs_cap) {
        u32 ncap = s.rd_defs_cap ? s.rd_defs_cap * 2 : 1024;
        while (ncap < s.rd_defs_count + count)
            ncap *= 2;
        u32* nd = (u32*)realloc(s.rd_defs, ncap * sizeof(u32));
        if (nd) {
            s.rd_defs = nd;
            s.rd_defs_cap = ncap;
        }
    }
    if (s.rd_slots && s.rd_cap && s.rd_count * 4 < s.rd_cap * 3 &&
        s.rd_defs_count + count <= s.rd_defs_cap) {
        u32 offset = s.rd_defs_count;
        if (count) {
            memcpy(s.rd_defs + offset, defs, count * sizeof(u32));
            s.rd_defs_count += count;
        }
        u32 mask = s.rd_cap - 1;
        u32 idx = scan_hash_key(key) & mask;
        while (s.rd_slots[idx].used)
            idx = (idx + 1) & mask;
        s.rd_slots[idx] = {key, offset, count, 1};
        s.rd_count++;
    }
    return count;
}

static u32 operand_register(const RdnaOperand& o) {
    if (o.kind == OPND_VGPR)
        return REG_VGPR(o.reg & 255);
    if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128))
        return o.reg & 127;
    return ~0u;
}

static bool operand_constant(const RdnaOperand& o, u32* value) {
    if (o.kind == OPND_LITERAL) {
        *value = o.value;
        return true;
    }
    if (o.kind == OPND_INLINE) {
        if (o.reg >= 128 && o.reg <= 192) {
            *value = o.reg - 128;
            return true;
        }
        if (o.reg >= 193 && o.reg <= 208) {
            *value = (u32)(192 - (s32)o.reg);
            return true;
        }
        static const u32 floats[] = {0x3F000000, 0xBF000000, 0x3F800000, 0xBF800000,
                                     0x40000000, 0xC0000000, 0x40800000, 0xC0800000};
        if (o.reg >= 240 && o.reg <= 247) {
            *value = floats[o.reg - 240];
            return true;
        }
    }
    return false;
}

static u32 eval_register(Scan& s, u32 reg, u32 at);

// The intersection results' dword `k` written by intersection `i`.
static u32 result_role(u32 k) {
    return ROLE_RESULT0 << k;
}

// Where each intersection reads its node pointer. bvh32 takes it as its first address operand; bvh64 takes
// a 64-bit address, which the ShortStack variant computes as the structure's base (shifted left by 5)
// plus the pointer.
static void find_node_pointers(Scan& s) {
    const Program& p = *s.p;
    for (u32 k = 0; k < s.ix_count; k++) {
        const RdnaInst& ix = p.insts[s.ix[k]];
        u32 first = REG_VGPR(ix.src[0].reg & 255); // NSA forms list the addresses after the first
        s.node_reg[k] = first;
        s.node_at[k] = s.ix[k];
        if (ix.op != OP_IMAGE_BVH64_INTERSECT_RAY)
            continue;
        s.node_reg[k] = ~0u;
        u32 defs[MAX_DEFS];
        u32 n = reaching_defs(s, first, s.ix[k], defs);
        if (n != 1 || defs[0] == DEF_ENTRY)
            continue;
        const RdnaInst& add = p.insts[defs[0]];
        if (add.op != OP_V_ADD_CO_U32 || add.num_src < 2)
            continue;
        for (u32 j = 0; j < 2; j++) {
            u32 base = operand_register(add.src[j]), node = operand_register(add.src[1 - j]);
            if (base == ~0u || node == ~0u)
                continue;
            u32 bd[MAX_DEFS];
            u32 bn = reaching_defs(s, base, defs[0], bd);
            if (bn == 1 && bd[0] != DEF_ENTRY && p.insts[bd[0]].op == OP_V_LSHLREV_B64) {
                s.node_reg[k] = node;
                s.node_at[k] = defs[0];
            }
        }
    }
    // HT walks the TLAS a wave at a time: its node pointer is a scalar, moved into the intersection's
    // address.
    s.top_scalar = ~0u;
    if (s.ix_count == 2 && s.node_reg[0] != ~0u) {
        u32 defs[MAX_DEFS];
        u32 n = reaching_defs(s, s.node_reg[0], s.ix[0], defs);
        if (n == 1 && defs[0] != DEF_ENTRY && p.insts[defs[0]].op == OP_V_MOV_B32) {
            u32 src = operand_register(p.insts[defs[0]].src[0]);
            if (src != ~0u && src < REG_VGPR(0))
                s.top_scalar = src;
        }
    }
}

// Whether every path within one iteration into instruction `at` passes instruction `from` and no write of
// `reg` after it: `reg` holds the value it held at `from`.
static bool unchanged_since(Scan& s, u32 reg, u32 from, u32 b, u32 at) {
    const Program& p = *s.p;
    for (u32 i = at; i-- > p.blocks[b].first;) {
        if (i == from)
            return true;
        if (reg_has(s.writes[i], reg))
            return false;
    }
    const RtFlow& f = *s.f;
    if (b == f.loops[s.loop].header)
        return false; // a path from the loop's start that skips `from`
    for (u32 k = f.pred_first[b]; k < f.pred_first[b + 1]; k++) {
        u32 q = f.preds[k];
        if (!rt_loop_holds(f, s.loop, q))
            return false;
        if (s.visited[q])
            continue;
        s.visited[q] = 1;
        if (!unchanged_since(s, reg, from, q, p.blocks[q].end))
            return false;
    }
    return true;
}

// The node pointer role of `reg` read at instruction `at`: ROLE_NODE_TOP if it holds the node pointer an
// HT TLAS intersection read, ROLE_NODE if another intersection's, 0 if neither.
static u32 node_pointer_read(Scan& s, u32 reg, u32 at) {
    u64 key = ((u64)reg << 32) | (u64)at;
    if (s.np_slots && s.np_cap) {
        u32 mask = s.np_cap - 1;
        u32 idx = scan_hash_key(key) & mask;
        while (s.np_slots[idx].used) {
            if (s.np_slots[idx].key == key)
                return s.np_slots[idx].value;
            idx = (idx + 1) & mask;
        }
    }
    u32 result = 0;
    for (u32 k = 0; k < s.ix_count; k++) {
        if (s.node_reg[k] != reg)
            continue;
        memset(s.visited, 0, s.p->block_count);
        if (unchanged_since(s, reg, s.node_at[k], s.p->block_of[at], at)) {
            result = s.ix_count == 2 && k == 0 ? ROLE_NODE_TOP : ROLE_NODE;
            break;
        }
    }
    if (s.np_count * 4 >= s.np_cap * 3)
        np_cache_grow(s);
    if (s.np_slots && s.np_cap && s.np_count * 4 < s.np_cap * 3) {
        u32 mask = s.np_cap - 1;
        u32 idx = scan_hash_key(key) & mask;
        while (s.np_slots[idx].used)
            idx = (idx + 1) & mask;
        s.np_slots[idx] = {key, result, 1};
        s.np_count++;
    }
    return result;
}

static u32 eval_source(Scan& s, const RdnaInst& in, u32 j, u32 at) {
    const RdnaOperand& o = in.src[j];
    u32 value;
    if (operand_constant(o, &value))
        return value == 0 ? ROLE_ZERO : value == 0xFE || value == 0xFF ? ROLE_HIT_KIND : ROLE_CONST;
    u32 reg = operand_register(o);
    if (reg == ~0u)
        return ROLE_OTHER;
    if (o.neg || o.abs)
        return ROLE_OTHER;
    // Copies of the TLAS walk's node into BLAS hits are the hit's instance.
    if (reg == s.top_scalar)
        return ROLE_NODE_TOP;
    u32 node = node_pointer_read(s, reg, at);
    return node ? node : eval_register(s, reg, at);
}

// The roles of the value instruction `i` writes into its destination register `reg`.
static u32 eval_def(Scan& s, u32 i, u32 reg) {
    const RdnaInst& in = s.p->insts[i];
    const char* name = rdna_op_name(in.op);
    if (is_intersection(in.op))
        return result_role((reg - operand_register(in.dst[0])) & 3);
    if (in.enc == ENC_SMEM || in.enc == ENC_GLOBAL || in.enc == ENC_FLAT || in.enc == ENC_MUBUF ||
        in.enc == ENC_MTBUF || in.enc == ENC_DS || in.enc == ENC_MIMG)
        return ROLE_MEMORY;
    if (operand_count(in.dst[0]) != 1 || reg != operand_register(in.dst[0]))
        return ROLE_OTHER;
    if (s.memo_state[i] == 1)
        return s.memo[i];
    if (s.memo_state[i] == 2)
        return s.memo[i];
    s.memo_state[i] = 1;
    u32 r = ROLE_OTHER;
    switch (in.op) {
    case OP_V_MOV_B32:
    case OP_S_MOV_B32:
        r = eval_source(s, in, 0, i);
        break;
    case OP_V_CNDMASK_B32: {
        r = eval_source(s, in, 0, i) | eval_source(s, in, 1, i);
        u32 value;
        for (u32 j = 0; j < 2; j++)
            if (operand_constant(in.src[j], &value) && value == 0 && operand_register(in.src[1 - j]) == reg)
                r |= ROLE_CLEARED;
        break;
    }
    case OP_S_CSELECT_B32:
        r = eval_source(s, in, 0, i) | eval_source(s, in, 1, i);
        break;
    // Paths the EXEC nesting can't tell apart (the arms of an if and else) bring other values along with
    // the intersection's results: the results decide.
    case OP_V_RCP_F32:
        r = eval_source(s, in, 0, i) & ROLE_RESULT1 ? ROLE_RCP_DEN : ROLE_OTHER;
        break;
    case OP_V_MUL_F32:
    case OP_V_MUL_LEGACY_F32: {
        u32 a = eval_source(s, in, 0, i), b = eval_source(s, in, 1, i);
        if ((b & ROLE_RCP_DEN) && !(a & ROLE_RCP_DEN)) {
            u32 swap = a;
            a = b;
            b = swap;
        }
        if ((a & ROLE_RCP_DEN) && (b & ROLE_RESULT0))
            r = ROLE_T;
        else if ((a & ROLE_RCP_DEN) && (b & ROLE_RESULT2))
            r = ROLE_BARY_I;
        else if ((a & ROLE_RCP_DEN) && (b & ROLE_RESULT3))
            r = ROLE_BARY_J;
        break;
    }
    case OP_V_ADD_NC_U32:
    case OP_S_ADD_I32:
    case OP_S_ADD_U32: {
        u32 one;
        for (u32 j = 0; j < 2; j++)
            if (operand_constant(in.src[j], &one) && one == 1 && operand_register(in.src[1 - j]) == reg)
                r = ROLE_ITERATIONS;
        break;
    }
    case OP_V_XOR_B32: {
        u32 a = eval_source(s, in, 0, i), b = eval_source(s, in, 1, i);
        if ((a | b) & ROLE_HIT_KIND)
            r = ROLE_HIT_KIND;
        break;
    }
    default:
        (void)name;
        break;
    }
    if (r != s.memo[i])
        s.changed = true;
    s.memo[i] = r;
    s.memo_state[i] = 2;
    return r;
}

static u32 eval_register(Scan& s, u32 reg, u32 at) {
    u32 defs[MAX_DEFS];
    u32 n = reaching_defs(s, reg, at, defs);
    u32 roles = 0;
    for (u32 k = 0; k < n; k++)
        roles |= defs[k] == DEF_ENTRY ? ROLE_ENTRY : eval_def(s, defs[k], reg);
    return n == MAX_DEFS ? roles | ROLE_OTHER : roles;
}

// The roles of `reg` where the region's exit edge from block `b` leaves it.
static u32 eval_at_exit(Scan& s, u32 reg, u32 b) {
    u32 defs[MAX_DEFS];
    u32 count = 0;
    memset(s.visited, 0, s.p->block_count);
    // Lanes that left the loop in earlier iterations are back where it ends: vector writes may have
    // missed them, as on paths around the loop.
    search_defs(s, reg, ~0u, b, s.p->blocks[b].end, true, defs, &count);
    u32 roles = 0;
    for (u32 k = 0; k < count; k++)
        roles |= defs[k] == DEF_ENTRY ? ROLE_ENTRY : eval_def(s, defs[k], reg);
    return roles;
}

static void put_roles(Text& out, u32 roles) {
    out.put("{");
    bool first = true;
    for (u32 k = 0; k < ARRAY_COUNT(k_role_names); k++)
        if (roles & (1u << k)) {
            out.put(first ? "%s" : ",%s", k_role_names[k]);
            first = false;
        }
    out.put("}");
}

// --- queries -----------------------------------------------------------------------------------------

// A block that only jumps on (s_branch, s_nop): where it leads.
static u32 through_trampolines(const Program& p, u32 b) {
    for (u32 hops = 0; hops < 8; hops++) {
        const Block& blk = p.blocks[b];
        bool jump_only = true;
        for (u32 i = blk.first; i < blk.end && jump_only; i++) {
            RdnaOp op = p.insts[i].op;
            jump_only = op == OP_S_BRANCH || op == OP_S_NOP;
        }
        if (!jump_only || blk.next[0] < 0 || blk.next[1] >= 0)
            return b;
        b = (u32)blk.next[0];
    }
    return b;
}

static void query_fail(RtQuery& q, const char* format, ...) {
    if (q.failure[0])
        return;
    va_list args;
    va_start(args, format);
    vsnprintf(q.failure, sizeof(q.failure), format, args);
    va_end(args);
}

static void scan_begin(Scan& s, const Translator& t, const RtAnalysis& a, u32 loop) {
    s.t = &t;
    s.p = &t.program;
    s.f = &a.flow;
    s.reads = a.reads;
    s.writes = a.writes;
    s.loop = loop;
    s.nesting = t.exec_nesting;
    s.memo = a.memo;
    s.memo_state = a.memo_state;
    s.visited = a.visited;
    memset(s.memo, 0, t.program.count * sizeof(u32));
    memset(s.memo_state, 0, t.program.count);
    s.ix_count = 0;
    scan_clear_caches(s);
    const Program& p = t.program;
    for (u32 b = 0; b < p.block_count; b++)
        if (rt_loop_holds(a.flow, loop, b))
            for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++)
                if (is_intersection(p.insts[i].op) && s.ix_count < 2)
                    s.ix[s.ix_count++] = i;
    find_node_pointers(s);
    scan_clear_np_cache(s);
}

// The registers whose values from before the region the intersections read: the ray, the structure's
// address and the first node pointer.
static void find_inputs(Scan& s, RtQuery& q) {
    const Program& p = *s.p;
    memset(&q.inputs, 0, sizeof(q.inputs));
    reg_add(q.inputs, SRC_EXEC_LO);
    for (u32 k = 0; k < s.ix_count; k++) {
        const RdnaInst& ix = p.insts[s.ix[k]];
        RegSet r, w;
        inst_registers(*s.t, ix, r, w);
        for (u32 reg = 0; reg < REG_SCC; reg++) {
            if (!reg_has(r, reg) || reg == SRC_EXEC_LO)
                continue;
            u32 defs[MAX_DEFS];
            u32 n = reaching_defs(s, reg, s.ix[k], defs);
            for (u32 d = 0; d < n; d++)
                if (defs[d] == DEF_ENTRY)
                    reg_add(q.inputs, reg);
        }
    }
    // Values the intersection's operands are computed from in the loop (the ShortStack variant's address).
    for (u32 k = 0; k < s.ix_count; k++) {
        if (s.node_reg[k] == ~0u || s.node_at[k] == s.ix[k])
            continue;
        const RdnaInst& add = p.insts[s.node_at[k]];
        for (u32 j = 0; j < 2; j++) {
            u32 reg = operand_register(add.src[j]);
            if (reg == ~0u)
                continue;
            u32 defs[MAX_DEFS];
            u32 n = reaching_defs(s, reg, s.node_at[k], defs);
            for (u32 d = 0; d < n; d++) {
                if (defs[d] == DEF_ENTRY) {
                    reg_add(q.inputs, reg);
                    continue;
                }
                // The base: a shift of the structure's address (two registers).
                const RdnaInst& shift = p.insts[defs[d]];
                if (shift.op != OP_V_LSHLREV_B64)
                    continue;
                for (u32 m = 0; m < shift.num_src; m++) {
                    u32 base = operand_register(shift.src[m]);
                    if (base == ~0u)
                        continue;
                    for (u32 h = 0; h < operand_count(shift.src[m]); h++) {
                        u32 bd[MAX_DEFS];
                        u32 bn = reaching_defs(s, base + h, defs[d], bd);
                        for (u32 e = 0; e < bn; e++)
                            if (bd[e] == DEF_ENTRY)
                                reg_add(q.inputs, base + h);
                    }
                }
            }
        }
    }
}

// The register of an intersection's address dword `k`: node pointer (one dword, two for bvh64), t max,
// origin, direction, inverse direction. NSA forms list the dwords after the first.
static u32 ix_address(const RdnaInst& ix, u32 k) {
    if (k == 0 || !ix.mem.nsa_count)
        return REG_VGPR((ix.src[0].reg + k) & 255);
    return k - 1 < ix.mem.nsa_count ? REG_VGPR(ix.mem.nsa_addr[k - 1]) : ~0u;
}

// Registers whose values from before the region reach `reg` read at instruction `at` through copies and
// selects (on any path, around the loop too).
static void entry_sources(Scan& s, u32 reg, u32 at, RegSet& out, u32 depth) {
    if (depth > 16)
        return;
    u32 defs[MAX_DEFS];
    u32 n = reaching_defs(s, reg, at, defs);
    for (u32 k = 0; k < n; k++) {
        if (defs[k] == DEF_ENTRY) {
            reg_add(out, reg);
            continue;
        }
        const RdnaInst& in = s.p->insts[defs[k]];
        u32 first = 0, count = 0;
        if (in.op == OP_V_MOV_B32 || in.op == OP_S_MOV_B32)
            count = 1;
        else if (in.op == OP_V_CNDMASK_B32 || in.op == OP_S_CSELECT_B32)
            count = 2;
        for (u32 j = first; j < first + count; j++) {
            u32 src = operand_register(in.src[j]);
            if (src != ~0u && !in.src[j].neg && !in.src[j].abs)
                entry_sources(s, src, defs[k], out, depth + 1);
        }
    }
}

// The register whose value from before the region the operand `reg` read at `at` starts with: `reg`
// itself where that reaches it, else the one register that does.
static u32 entry_register(Scan& s, u32 reg, u32 at) {
    RegSet sources = {};
    entry_sources(s, reg, at, sources, 0);
    if (reg_has(sources, reg))
        return reg;
    u32 found = ~0u;
    for (u32 r = 0; r < REG_SCC; r++) {
        if (!reg_has(sources, r))
            continue;
        if (found != ~0u)
            return ~0u;
        found = r;
    }
    return found;
}

// The ray the query starts with: the world-space operands of its first intersection where the region
// starts (the TLAS intersection of HT; ShortStack's one, before instances move the ray into object space),
// and the structure: HT names the TLAS in its descriptor's base, ShortStack adds it (shifted) to the node
// pointer.
static void find_ray(Scan& s, RtQuery& q) {
    const Program& p = *s.p;
    const RdnaInst& ix = p.insts[q.ix[0]];
    u32 first = ix.op == OP_IMAGE_BVH64_INTERSECT_RAY ? 2 : 1; // t max, after the node pointer
    u32 regs[7];
    for (u32 k = 0; k < 7; k++) {
        u32 operand = ix_address(ix, first + k);
        regs[k] = operand == ~0u ? ~0u : entry_register(s, operand, q.ix[0]);
        if (regs[k] == ~0u) {
            query_fail(q, "the ray's %s at 0x%x doesn't come from before the loop",
                       k == 0  ? "t max"
                       : k < 4 ? "origin"
                               : "direction",
                       ix.offset);
            return;
        }
    }
    q.tmax = (u16)regs[0];
    for (u32 k = 0; k < 3; k++) {
        q.origin[k] = (u16)regs[1 + k];
        q.direction[k] = (u16)regs[4 + k];
    }
    q.tlas = 0xFFFF;
    if (ix.op == OP_IMAGE_BVH_INTERSECT_RAY) {
        u32 base = operand_register(ix.src[1]); // the descriptor's first dword: address >> 8
        u32 reg = base == ~0u ? ~0u : entry_register(s, base, q.ix[0]);
        if (reg != ~0u)
            q.tlas = (u16)reg;
    } else if (s.node_reg[0] != ~0u) {
        const RdnaInst& add = p.insts[s.node_at[0]];
        for (u32 j = 0; j < 2; j++) {
            u32 reg = operand_register(add.src[j]);
            if (reg == ~0u || reg == s.node_reg[0])
                continue;
            u32 defs[MAX_DEFS];
            u32 n = reaching_defs(s, reg, s.node_at[0], defs);
            if (n != 1 || defs[0] == DEF_ENTRY || p.insts[defs[0]].op != OP_V_LSHLREV_B64)
                continue;
            u32 shifted = operand_register(p.insts[defs[0]].src[1]);
            u32 entry = shifted == ~0u ? ~0u : entry_register(s, shifted, defs[0]);
            if (entry != ~0u)
                q.tlas = (u16)entry;
        }
    }
    if (q.tlas == 0xFFFF)
        query_fail(q, "the structure's address at 0x%x doesn't come from before the loop", ix.offset);
}

static bool is_float_compare(RdnaOp op) {
    const char* name = rdna_op_name(op);
    return strncmp(name, "v_cmp", 5) == 0 && strstr(name, "_f32") != nullptr;
}

// Whether `reg` read at `at` holds a hit distance computed (t numerator times 1 / denominator) earlier in
// the same block, as the header's tests read it right away; any-hit code runs in blocks of its own.
static bool fresh_hit_distance(Scan& s, u32 reg, u32 at) {
    u32 defs[MAX_DEFS];
    u32 n = reaching_defs(s, reg, at, defs);
    for (u32 k = 0; k < n; k++) {
        if (defs[k] == DEF_ENTRY || s.p->block_of[defs[k]] != s.p->block_of[at])
            return false;
        RdnaOp op = s.p->insts[defs[k]].op;
        if ((op != OP_V_MUL_F32 && op != OP_V_MUL_LEGACY_F32) || !(eval_def(s, defs[k], reg) & ROLE_T))
            return false;
    }
    return n != 0;
}

// T min: what the header compares hit distances with besides the committed distance (the t max operand's
// register). A constant, or a register nothing in the region writes (any-hit code compares hit distances
// with values of its own, which it keeps updating).
static void find_tmin(Scan& s, RtQuery& q) {
    const Program& p = *s.p;
    const RtFlow& f = *s.f;
    q.tmin_reg = 0xFFFF;
    q.tmin_value = 0;
    u32 found = 0;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!rt_loop_holds(f, q.loop, b))
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& in = p.insts[i];
            if (!is_float_compare(in.op) || in.num_src < 2)
                continue;
            for (u32 j = 0; j < 2; j++) {
                const RdnaOperand& t = in.src[j];
                const RdnaOperand& o = in.src[1 - j];
                u32 treg = operand_register(t);
                if (treg == ~0u || t.neg || t.abs || !fresh_hit_distance(s, treg, i))
                    continue;
                u32 value, reg = operand_register(o);
                if (operand_constant(o, &value) && !o.neg && !o.abs) {
                    if (found && (q.tmin_reg != 0xFFFF || q.tmin_value != value))
                        query_fail(q, "t min both 0x%x and another at 0x%x", value, in.offset);
                    q.tmin_value = value;
                    found++;
                    continue;
                }
                if (reg == ~0u || reg == q.tmax || o.neg || o.abs)
                    continue;
                u32 defs[MAX_DEFS];
                u32 n = reaching_defs(s, reg, i, defs);
                if (n != 1 || defs[0] != DEF_ENTRY)
                    continue; // written in the loop: not the query's
                if (found && q.tmin_reg != reg)
                    query_fail(q, "t min in v%u and another at 0x%x", reg - 128, in.offset);
                q.tmin_reg = (u16)reg;
                found++;
            }
        }
    }
    if (!found)
        query_fail(q, "no t min test found");
}

// The instance mask AND at `k` tests, if it is one: the register a mask was shifted into the top byte from
// (s_lshl_b32 by 24; `*reg`, as it is before the loop), or with `constants`, a constant with the mask in its
// top byte (`*value`). False if `k` is neither.
static bool mask_and(Scan& s, RtQuery& q, u32 k, bool constants, u32* reg, u32* value) {
    const Program& p = *s.p;
    const RdnaInst& a = p.insts[k];
    // Constant masks of a few bits compile to other tests of the dword's top bits: dword > 2^n - 1 (any of
    // bits n-31), dword >> n, or a field of it.
    u32 c0 = 0, c1 = 0, c2 = 0;
    if (constants && a.num_src >= 2) {
        bool k0 = operand_constant(a.src[0], &c0), k1 = operand_constant(a.src[1], &c1);
        u32 n = 32;
        if (a.op == OP_V_CMP_LT_U32 && k0 && !k1 && !(c0 & (c0 + 1)))
            n = (u32)__builtin_popcount(c0); // c0 = 2^n - 1
        else if (a.op == OP_V_CMP_GT_U32 && k1 && !k0 && !(c1 & (c1 + 1)))
            n = (u32)__builtin_popcount(c1);
        else if (a.op == OP_V_LSHRREV_B32 && k0 && !k1)
            n = c0;
        if (n >= 24 && n < 32) {
            *reg = ~0u;
            *value = (0xFFu << (n - 24)) & 0xFFu;
            return true;
        }
        if (a.op == OP_V_BFE_U32 && a.num_src >= 3 && !k0 && k1 && operand_constant(a.src[2], &c2) &&
            c1 >= 24 && c2 && c1 + c2 <= 32) {
            *reg = ~0u;
            *value = ((1u << c2) - 1) << (c1 - 24);
            return true;
        }
    }
    if ((a.op != OP_V_AND_B32 && a.op != OP_S_AND_B32) || a.num_src < 2)
        return false;
    for (u32 j = 0; j < 2; j++) {
        u32 c;
        if (operand_constant(a.src[j], &c)) {
            if (constants && c && !(c & 0xFFFFFFu)) {
                *reg = ~0u;
                *value = c >> 24;
                return true;
            }
            continue;
        }
        u32 r = operand_register(a.src[j]);
        u32 defs[MAX_DEFS], by;
        if (r == ~0u || reaching_defs(s, r, k, defs) != 1 || defs[0] == DEF_ENTRY)
            continue;
        const RdnaInst& shift = p.insts[defs[0]];
        if (shift.op != OP_S_LSHL_B32 || !operand_constant(shift.src[1], &by) || by != 24)
            continue;
        u32 src = operand_register(shift.src[0]);
        *reg = src == ~0u ? ~0u : entry_register(s, src, defs[0]);
        if (*reg == ~0u)
            query_fail(q, "the instance mask at 0x%x doesn't come from before the loop", shift.offset);
        return *reg != ~0u;
    }
    return false;
}

// The instance inclusion mask: on reaching an instance node, the walk ANDs the instance's InstanceID-and-mask
// dword with the mask in its top byte and skips the instance on 0. The mask is a register shifted by 24 from
// one nothing in the loop writes, or a constant, which only an AND right after the loop's test of the node
// type against 6 is taken for (others test sign bits and flags); every instance (0xFF) where the walk tests
// none.
static void find_mask(Scan& s, RtQuery& q) {
    const Program& p = *s.p;
    const RtFlow& f = *s.f;
    q.mask_reg = 0xFFFF;
    q.mask_value = 0xFF;
    bool found = false;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!rt_loop_holds(f, q.loop, b))
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& test = p.insts[i];
            u32 type;
            bool instance_test = (test.op == OP_V_CMPX_EQ_U32 || test.op == OP_S_CMP_EQ_U32) &&
                                 test.num_src >= 2 &&
                                 ((operand_constant(test.src[0], &type) && type == SHADER_RT_INSTANCE_TYPE) ||
                                  (operand_constant(test.src[1], &type) && type == SHADER_RT_INSTANCE_TYPE));
            // An AND with a shifted register anywhere; one with a constant a few instructions past the test
            // (past the branch on it).
            u32 at = ~0u, reg = ~0u, value = 0;
            if (mask_and(s, q, i, false, &reg, &value)) {
                at = i;
            } else if (instance_test) {
                for (u32 k = i + 1; k < p.count && k <= i + 12 && rt_loop_holds(f, q.loop, p.block_of[k]);
                     k++) {
                    if (mask_and(s, q, k, true, &reg, &value)) {
                        at = k;
                        break;
                    }
                }
            }
            if (at == ~0u)
                continue;
            if (found && (reg == ~0u ? q.mask_reg != 0xFFFF || q.mask_value != value : q.mask_reg != reg))
                query_fail(q, "instance masks differ at 0x%x", p.insts[at].offset);
            if (reg == ~0u)
                q.mask_value = (u8)value;
            else
                q.mask_reg = (u16)reg;
            found = true;
        }
    }
}

// Title memory reads inside a region's loop: what any-hit code (or intersection code) the query's loop holds
// reads. The walk itself reads only the structure's nodes (global loads) and its LDS stack.
static u32 title_accesses(const Program& p, const RtFlow& f, u32 loop) {
    u32 count = 0;
    for (u32 b = 0; b < p.block_count; b++)
        if (rt_loop_holds(f, loop, b))
            for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
                const RdnaInst& in = p.insts[i];
                count += in.enc == ENC_MUBUF || in.enc == ENC_MTBUF ||
                         (in.enc == ENC_MIMG && !is_intersection(in.op)) ||
                         (in.enc == ENC_SMEM && in.op >= OP_S_BUFFER_LOAD_DWORD &&
                          in.op <= OP_S_BUFFER_LOAD_DWORDX16);
            }
    return count;
}

// Whether instructions [first, at) of the program write `reg`.
static bool written_between(const RtAnalysis& a, u32 reg, u32 first, u32 at) {
    for (u32 i = first; i < at; i++)
        if (reg_has(a.writes[i], reg))
            return true;
    return false;
}

// Whether the region's header tests for a node to visit (a positive node pointer in `reg`) before it pops
// one from the stack.
static bool header_tests_node(const Program& p, u32 header, u32 reg) {
    for (u32 i = p.blocks[header].first; i < p.blocks[header].end; i++) {
        const RdnaInst& in = p.insts[i];
        u32 one = 0;
        if (in.op == OP_V_CMPX_GT_I32 && operand_constant(in.src[0], &one) && one == 1 &&
            operand_register(in.src[1]) == reg)
            return true;
    }
    return false;
}

// Whether a ShortStack region can take fed nodes (see RtQuery::feed): its header visits the node its node
// register holds, popping the stack only where that holds none, its intersection's block computes the
// intersection's address from the node pointer and the base as they are where the block starts, and no path
// through one iteration comes back to that block but through the header.
static void find_feed(const Translator& t, const RtAnalysis& a, RtQuery& q) {
    const Program& p = t.program;
    const RtFlow& f = a.flow;
    q.title_accesses = title_accesses(p, f, q.loop);
    if (q.failure[0] || !q.title_accesses || q.variant != RT_VARIANT_SHORT_STACK || q.ix_count != 1)
        return;
    const RdnaInst& ix = p.insts[q.ix[0]];
    u32 block = p.block_of[q.ix[0]];
    u32 first = p.blocks[block].first;
    if (block == q.header || q.node_reg[0] == ~0u || p.block_of[q.node_at[0]] != block ||
        written_between(a, q.node_reg[0], first, q.node_at[0]) ||
        !header_tests_node(p, q.header, q.node_reg[0]))
        return;
    // The base: the add's other operand, a 64-bit shift in this block of a register pair from before it.
    const RdnaInst& add = p.insts[q.node_at[0]];
    u32 base = ~0u;
    for (u32 j = 0; j < 2 && base == ~0u; j++) {
        u32 reg = operand_register(add.src[j]);
        if (reg == ~0u || reg == q.node_reg[0])
            continue;
        for (u32 i = q.node_at[0]; i-- > first;) {
            if (!reg_has(a.writes[i], reg))
                continue;
            const RdnaInst& shift = p.insts[i];
            u32 shifted = shift.op == OP_V_LSHLREV_B64 ? operand_register(shift.src[1]) : ~0u;
            if (shifted != ~0u && shifted >= REG_VGPR(0) && !written_between(a, shifted, first, i))
                base = shifted;
            break;
        }
    }
    if (base == ~0u)
        return;
    // No way back into the block within an iteration: blocks reached from it without passing the header.
    u8* seen = (u8*)calloc(p.block_count, 1);
    u32* stack = (u32*)malloc(p.block_count * sizeof(u32));
    if (!seen || !stack) {
        free(seen);
        free(stack);
        return;
    }
    u32 top = 0;
    stack[top++] = block;
    seen[block] = 1;
    bool back = false;
    while (top && !back) {
        u32 b = stack[--top];
        for (u32 k = 0; k < 2; k++) {
            s32 next = p.blocks[b].next[k];
            if (next < 0 || (u32)next == q.header || !rt_loop_holds(f, q.loop, (u32)next))
                continue;
            if ((u32)next == block)
                back = true;
            if (!seen[next]) {
                seen[next] = 1;
                stack[top++] = (u32)next;
            }
        }
    }
    free(seen);
    free(stack);
    if (back)
        return;
    q.feed_node = (u16)q.node_reg[0];
    q.feed_base = (u16)base;
    q.feed_tmax = (u16)ix_address(ix, 2);
    for (u32 k = 0; k < 9; k++) {
        u32 reg = ix_address(ix, 3 + k);
        if (reg == ~0u)
            return;
        q.feed_ray[k] = (u16)reg;
    }
    q.feed_result = (u16)REG_VGPR(ix.dst[0].reg);
    q.feed = q.feed_tmax != 0xFFFF;
}

// Liveness with each traversal region as one node: it reads its inputs, and everything live after it
// (what it writes keeps its value from before on misses, the rest passes through), and its own blocks
// read nothing else. Vector writes count as whole writes elsewhere, as if EXEC held every lane that
// matters, which the code around traversals bears out.
static bool region_liveness(const Translator& t, RtAnalysis& a, RegSet* live_in) {
    const Program& p = t.program;
    const RtFlow& f = a.flow;
    u32 n = p.block_count;
    RegSet* use = (RegSet*)calloc(n, sizeof(RegSet));
    RegSet* def = (RegSet*)calloc(n, sizeof(RegSet));
    if (!use || !def) {
        free(use);
        free(def);
        return false;
    }
    for (u32 b = 0; b < n; b++) {
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RegSet& r = a.reads[i];
            const RegSet& w = a.writes[i];
            for (u32 k = 0; k < 7; k++) {
                use[b].w[k] |= r.w[k] & ~def[b].w[k];
                def[b].w[k] |= w.w[k];
            }
        }
    }
    memset(live_in, 0, n * sizeof(RegSet));
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 i = f.order_count; i-- > 0;) {
            u32 b = f.order[i];
            u32 q = a.block_query[b];
            RegSet live = {};
            if (q) {
                const RtQuery& query = a.queries[q - 1];
                if (b != query.header)
                    continue;
                live = query.inputs;
                for (u32 r = 0; r < n; r++) {
                    if (a.block_query[r] != q)
                        continue;
                    for (u32 k = 0; k < 2; k++) {
                        s32 next = p.blocks[r].next[k];
                        if (next >= 0 && a.block_query[next] != q)
                            for (u32 w = 0; w < 7; w++)
                                live.w[w] |= live_in[next].w[w];
                    }
                }
            } else {
                RegSet out = {};
                for (u32 k = 0; k < 2; k++) {
                    s32 next = p.blocks[b].next[k];
                    if (next >= 0)
                        for (u32 w = 0; w < 7; w++)
                            out.w[w] |= live_in[next].w[w];
                }
                for (u32 w = 0; w < 7; w++)
                    live.w[w] = use[b].w[w] | (out.w[w] & ~def[b].w[w]);
            }
            if (memcmp(&live, &live_in[b], sizeof(live)) != 0) {
                live_in[b] = live;
                changed = true;
            }
        }
    }
    free(use);
    free(def);
    return true;
}

// What the lifting writes into a live-out, from what it may hold. ShortStack keeps the pending instance in a
// register the traversal clears in place on its way back to the TLAS, which tells it from the leaf.
static RtOutputKind classify_output(const RtQuery& q, u32 reg, u32 roles) {
    if (reg == q.tmax)
        return RT_OUT_T;
    if (reg < REG_VGPR(0) || reg >= REG_SCC)
        return RT_OUT_KEEP; // scalar state of the walk itself (EXEC, lane masks, counters)
    if (roles & ROLE_BARY_I)
        return RT_OUT_BARY_I;
    if (roles & ROLE_BARY_J)
        return RT_OUT_BARY_J;
    if (roles & ROLE_HIT_KIND)
        return RT_OUT_HIT_KIND;
    if (roles & ROLE_NODE_TOP)
        return RT_OUT_INSTANCE;
    if (roles & ROLE_NODE)
        return q.variant == RT_VARIANT_SHORT_STACK && (roles & ROLE_CLEARED) ? RT_OUT_INSTANCE : RT_OUT_LEAF;
    if (roles & ROLE_T)
        return RT_OUT_T;
    return RT_OUT_KEEP;
}

// The region's live-outs (registers it writes that are live where it exits) and what each holds there.
static void find_outputs(Scan& s, RtAnalysis& a, RtQuery& q, const RegSet* live) {
    const Program& p = *s.p;
    const RtFlow& f = a.flow;
    RegSet written = {}, out = {};
    q.exit = ~0u;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!rt_loop_holds(f, q.loop, b))
            continue;
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++)
            for (u32 w = 0; w < 7; w++)
                written.w[w] |= a.writes[i].w[w];
        for (u32 k = 0; k < 2; k++) {
            s32 next = p.blocks[b].next[k];
            if (next < 0 || rt_loop_holds(f, q.loop, (u32)next))
                continue;
            u32 target = through_trampolines(p, (u32)next);
            if (q.exit == ~0u)
                q.exit = target;
            else if (q.exit != target)
                query_fail(q, "exits to 0x%x and 0x%x", p.insts[p.blocks[q.exit].first].offset,
                           p.insts[p.blocks[target].first].offset);
            for (u32 w = 0; w < 7; w++)
                out.w[w] |= live[next].w[w];
        }
    }
    if (q.exit == ~0u) {
        query_fail(q, "never exits");
        return;
    }
    q.output_count = 0;
    for (u32 reg = 0; reg < REG_SCC; reg++) {
        if (!reg_has(written, reg) || !reg_has(out, reg))
            continue;
        if (q.output_count == RT_MAX_OUTPUTS) {
            query_fail(q, "more than %u live-outs", RT_MAX_OUTPUTS);
            return;
        }
        u32 roles = 0;
        for (u32 pass = 0; pass < 4; pass++) {
            s.changed = false;
            memset(s.memo_state, 0, p.count);
            roles = 0;
            for (u32 b = 0; b < p.block_count; b++) {
                if (!rt_loop_holds(f, q.loop, b))
                    continue;
                for (u32 k = 0; k < 2; k++) {
                    s32 next = p.blocks[b].next[k];
                    if (next >= 0 && !rt_loop_holds(f, q.loop, (u32)next) && reg_has(live[next], reg))
                        roles |= eval_at_exit(s, reg, b);
                }
            }
            if (!s.changed)
                break;
        }
        q.outputs[q.output_count++] = {(u16)reg, roles, classify_output(q, reg, roles)};
    }
}

bool rt_analyze(const Translator& t, RtAnalysis& a) {
    const Program& p = t.program;
    memset(&a, 0, sizeof(a));
    if (!rt_flow_build(p, a.flow))
        return false;
    a.reads = (RegSet*)calloc(p.count, sizeof(RegSet));
    a.writes = (RegSet*)calloc(p.count, sizeof(RegSet));
    a.memo = (u32*)calloc(p.count, sizeof(u32));
    a.memo_state = (u8*)calloc(p.count, 1);
    a.visited = (u8*)calloc(p.block_count, 1);
    a.block_query = (u16*)calloc(p.block_count, sizeof(u16));
    a.live = (RegSet*)calloc(p.block_count, sizeof(RegSet));
    if (!a.reads || !a.writes || !a.memo || !a.memo_state || !a.visited || !a.block_query || !a.live)
        return false;
    for (u32 i = 0; i < p.count; i++)
        inst_registers(t, p.insts[i], a.reads[i], a.writes[i]);
    // Regions: the innermost loop around a ShortStack intersection, the loop around an HT TLAS
    // intersection (the BLAS one is in an inner loop of it).
    const RtFlow& f = a.flow;
    for (u32 i = 0; i < p.count; i++) {
        const RdnaInst& in = p.insts[i];
        if (!is_intersection(in.op))
            continue;
        u32 b = p.block_of[i];
        if (a.block_query[b])
            continue; // an HT BLAS intersection, or a second one of a region
        u32 inner = ~0u;
        for (u32 l = 0; l < f.loop_count; l++)
            if (rt_loop_holds(f, l, b) && (inner == ~0u || f.loops[l].blocks < f.loops[inner].blocks))
                inner = l;
        if (a.query_count == RT_MAX_QUERIES)
            return false;
        RtQuery& q = a.queries[a.query_count++];
        memset(&q, 0, sizeof(q));
        q.variant = in.op == OP_IMAGE_BVH64_INTERSECT_RAY ? RT_VARIANT_SHORT_STACK : RT_VARIANT_HT;
        if (inner == ~0u) {
            q.loop = ~0u;
            query_fail(q, "intersection at 0x%x in no loop", in.offset);
            continue;
        }
        q.loop = inner;
        q.header = f.loops[inner].header;
        for (u32 r = 0; r < p.block_count; r++)
            if (rt_loop_holds(f, inner, r)) {
                if (a.block_query[r])
                    query_fail(q, "overlaps another traversal");
                a.block_query[r] = (u16)a.query_count;
            }
    }
    Scan s = {};
    for (u32 k = 0; k < a.query_count; k++) {
        RtQuery& q = a.queries[k];
        if (q.loop == ~0u)
            continue;
        scan_begin(s, t, a, q.loop);
        q.ix_count = s.ix_count;
        for (u32 x = 0; x < s.ix_count; x++) {
            q.ix[x] = s.ix[x];
            q.node_reg[x] = s.node_reg[x];
            q.node_at[x] = s.node_at[x];
            if (s.node_reg[x] == ~0u)
                query_fail(q, "no node pointer found for the intersection at 0x%x", p.insts[s.ix[x]].offset);
        }
        if ((q.variant == RT_VARIANT_HT && s.ix_count != 2) ||
            (q.variant == RT_VARIANT_SHORT_STACK && s.ix_count != 1))
            query_fail(q, "%u intersections", s.ix_count);
        // The lifting leaves the region's code out: only work the desktop query does in its place (LDS writes
        // are the traversal's stack).
        LoopTraits traits = loop_traits(p, a.flow, q.loop);
        if (traits.stores || traits.atomics || traits.exports || traits.barriers)
            query_fail(q, "the loop stores (%u), runs atomics (%u), exports (%u) or syncs (%u)",
                       traits.stores, traits.atomics, traits.exports, traits.barriers);
        find_inputs(s, q);
        if (!q.failure[0])
            find_ray(s, q);
        if (!q.failure[0])
            find_tmin(s, q);
        if (!q.failure[0])
            find_mask(s, q);
    }
    if (!region_liveness(t, a, a.live)) {
        scan_release(s);
        return false;
    }
    for (u32 k = 0; k < a.query_count; k++) {
        RtQuery& q = a.queries[k];
        if (q.loop == ~0u)
            continue;
        scan_begin(s, t, a, q.loop);
        find_outputs(s, a, q, a.live);
        find_feed(t, a, q);
    }
    scan_release(s);
    return true;
}

void rt_release(RtAnalysis& a) {
    rt_flow_release(a.flow);
    free(a.reads);
    free(a.writes);
    free(a.memo);
    free(a.memo_state);
    free(a.visited);
    free(a.block_query);
    free(a.live);
    memset(&a, 0, sizeof(a));
}

// --- report ------------------------------------------------------------------------------------------

void rt_report(const Translator& t, Text& out) {
    const Program& p = t.program;
    RtAnalysis* a = (RtAnalysis*)calloc(1, sizeof(RtAnalysis));
    if (!a || !rt_analyze(t, *a)) {
        out.put("  (analysis failed)\n");
        if (a)
            rt_release(*a);
        free(a);
        return;
    }
    out.put("  wave%u, %u blocks, %u loops, %u queries%s\n", t.wave32 ? 32u : 64u, p.block_count,
            a->flow.loop_count, a->query_count, t.exec_nesting ? "" : " (no EXEC nesting)");
    for (u32 k = 0; k < a->query_count; k++) {
        const RtQuery& q = a->queries[k];
        out.put("  %s", q.variant == RT_VARIANT_HT ? "HT" : "SS");
        if (q.loop != ~0u) {
            out.put(" 0x%x", p.insts[p.blocks[q.header].first].offset);
            if (q.exit != ~0u)
                out.put("->0x%x", p.insts[p.blocks[q.exit].first].offset);
            if (!q.failure[0]) {
                out.put(" ray:");
                for (u32 k = 0; k < 3; k++)
                    put_register(out, q.origin[k]);
                out.put(" /");
                for (u32 k = 0; k < 3; k++)
                    put_register(out, q.direction[k]);
                out.put(" tmax");
                put_register(out, q.tmax);
                out.put(" tlas");
                put_register(out, q.tlas);
                if (q.tmin_reg != 0xFFFF) {
                    out.put(" tmin");
                    put_register(out, q.tmin_reg);
                } else {
                    out.put(" tmin 0x%x", q.tmin_value);
                }
                if (q.mask_reg != 0xFFFF) {
                    out.put(" mask");
                    put_register(out, q.mask_reg);
                } else {
                    out.put(" mask 0x%x", q.mask_value);
                }
            }
            out.put(" out:");
            static const char* const kinds[] = {"keep", "T", "LEAF", "INST", "BI", "BJ", "HK"};
            for (u32 o = 0; o < q.output_count; o++) {
                put_register(out, q.outputs[o].reg);
                put_roles(out, q.outputs[o].roles);
                out.put("=%s", kinds[q.outputs[o].kind]);
            }
        }
        if (q.loop != ~0u) {
            // Title memory accesses inside the region: inline any-hit (or intersection) code.
            u32 title = 0;
            for (u32 b = 0; b < p.block_count; b++)
                if (rt_loop_holds(a->flow, q.loop, b))
                    for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
                        const RdnaInst& in = p.insts[i];
                        title += in.enc == ENC_MUBUF || in.enc == ENC_MTBUF ||
                                 (in.enc == ENC_MIMG && !is_intersection(in.op)) ||
                                 (in.enc == ENC_SMEM && in.op >= OP_S_BUFFER_LOAD_DWORD &&
                                  in.op <= OP_S_BUFFER_LOAD_DWORDX16);
                    }
            if (title)
                out.put(" AHS(%u)", title);
            if (q.feed)
                out.put(" FEED");
        }
        if (q.failure[0])
            out.put(" FAIL: %s", q.failure);
        out.put("\n");
    }
    rt_release(*a);
    free(a);
}
