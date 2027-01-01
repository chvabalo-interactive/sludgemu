// Console shader translation: control flow. A program is a graph of blocks, each ending in a jump on a
// wave-uniform condition (SCC, VCCZ, EXECZ), in an unconditional jump or in the program's end. The
// graph is emitted as nested if/else, loops and labelled exits rebuilt from its dominator tree, the way
// "Beyond Relooper" (N. Ramsey, ICFP 2022) rebuilds structured control flow:
// - a block reached by one forward edge is emitted in line, where that edge leaves the block before it;
// - a block reached by several (a merge point), or by an edge leaving a loop, is labelled: a
//   `switch (0u) { default: ... }` goes around the code of the block that dominates it, a jump to it is
//   a `break`, and its own code follows the switch. Labels of blocks outside a loop go around the loop,
//   so that its exits are `break`s too;
// - a loop header wraps its code and the labels inside the loop in `[loop] for (;;)`: a jump back to
//   it is `continue`, and so is falling off the end of the body;
// - a jump to where control goes anyway (the code right after) is left out, and so is a label nothing
//   breaks to.
// A jump that has to leave more than the innermost loop or label sets `go_` and breaks; each statement
// it leaves passes it on. Conditions are evaluated where the blocks end, as with the dispatcher, so the
// lanes of a wave all go the same way. Graphs that are not reducible (a loop entered at more than one
// block), which compilers don't produce, fall back to the dispatcher: a loop over a switch on the block
// number. So do graphs with a loop that nothing leaves, which the desktop compiler rejects (compute
// programs' endless paths that nothing outside the wave sees were already ended where they are entered,
// see end_endless_paths in translate.cpp; what is left are endless paths that write memory, and those of
// graphics and mesh programs).

#include <stdlib.h>
#include <string.h>

#include "shader/translate_internal.h"

#define FLOW_NONE 0xFFFFFFFFu
#define FLOW_EXIT 0xFFFFFFFEu // the program's end as a jump target
// Loops, labels and arms open at once, and blocks emitted in line inside each other. Deeper programs
// fall back to the dispatcher: the desktop compiler takes 256 levels of brackets, and instructions add
// a few levels of their own.
#define FLOW_MAX_FRAMES  160
#define FLOW_MAX_NESTING 256

// --- the graph ---------------------------------------------------------------------------------------

struct Flow {
    u32 count;    // blocks
    u32 reached;  // blocks the program can get to, all in `rpo`
    u32* rpo;     // reached blocks in reverse postorder: each before the blocks it jumps forward to
    u32* order;   // each block's place in `rpo` (FLOW_NONE: never reached)
    u32* pred_at; // the predecessors of block b: preds[pred_at[b] .. pred_at[b + 1])
    u32* preds;
    u32* idom;        // immediate dominator (the first block: itself)
    u32* loop;        // the innermost loop holding the block, by header, or FLOW_NONE
    u32* loop_parent; // headers: the loop around theirs, or FLOW_NONE
    bool* header;
    bool* leaves;     // headers: some edge leaves their loop
    bool* labeled;    // reached through a label (see the top of the file)
    u32* place;       // labeled blocks: the block whose code their label goes around...
    bool* after_loop; // ... or whose loop, for blocks outside it
    u32* child_at;    // the labels placed at block b: children[child_at[b] .. child_at[b + 1]), those
    u32* children;    // around its loop first, then the others, each part in reverse postorder
    bool* wrapped;    // labeled blocks some jump breaks to (the others need no switch)
    bool* flatten;    // blocks whose jump to where control goes anyway is written out (see flatten)
    bool* emitted;
};

static void flow_release(Flow& f) {
    free(f.rpo);
    free(f.order);
    free(f.pred_at);
    free(f.preds);
    free(f.idom);
    free(f.loop);
    free(f.loop_parent);
    free(f.header);
    free(f.leaves);
    free(f.labeled);
    free(f.place);
    free(f.after_loop);
    free(f.child_at);
    free(f.children);
    free(f.wrapped);
    free(f.flatten);
    free(f.emitted);
}

static bool flow_alloc(Flow& f, u32 count) {
    memset(&f, 0, sizeof(f));
    f.count = count;
    usize n = count + 1;
    f.rpo = (u32*)calloc(n, sizeof(u32));
    f.order = (u32*)calloc(n, sizeof(u32));
    f.pred_at = (u32*)calloc(n + 1, sizeof(u32));
    f.preds = (u32*)calloc(2 * n, sizeof(u32));
    f.idom = (u32*)calloc(n, sizeof(u32));
    f.loop = (u32*)calloc(n, sizeof(u32));
    f.loop_parent = (u32*)calloc(n, sizeof(u32));
    f.header = (bool*)calloc(n, 1);
    f.leaves = (bool*)calloc(n, 1);
    f.labeled = (bool*)calloc(n, 1);
    f.place = (u32*)calloc(n, sizeof(u32));
    f.after_loop = (bool*)calloc(n, 1);
    f.child_at = (u32*)calloc(n + 1, sizeof(u32));
    f.children = (u32*)calloc(n, sizeof(u32));
    f.wrapped = (bool*)calloc(n, 1);
    f.flatten = (bool*)calloc(n, 1);
    f.emitted = (bool*)calloc(n, 1);
    return f.rpo && f.order && f.pred_at && f.preds && f.idom && f.loop && f.loop_parent && f.header &&
           f.leaves && f.labeled && f.place && f.after_loop && f.child_at && f.children && f.wrapped &&
           f.flatten && f.emitted;
}

// Block b's successors other than the program's end: up to two, a jump taken both ways counted once.
static u32 successors(const Program& p, u32 b, u32 out[2]) {
    const Block& blk = p.blocks[b];
    u32 n = 0;
    if (blk.next[0] >= 0)
        out[n++] = (u32)blk.next[0];
    if (blk.next[1] >= 0 && blk.next[1] != blk.next[0])
        out[n++] = (u32)blk.next[1];
    return n;
}

// Depth-first from the first block. Of two successors the later one is visited first, so that the
// reverse postorder keeps the program's own order where it can.
static bool flow_order(Flow& f, const Program& p) {
    u32* stack = (u32*)malloc(sizeof(u32) * f.count);
    u8* step = (u8*)calloc(f.count, 1);
    u32* post = f.order; // postorder first, in the order array's space
    if (!stack || !step) {
        free(stack);
        free(step);
        return false;
    }
    u32 depth = 0, done = 0;
    stack[depth++] = 0;
    step[0] = 1;
    while (depth) {
        u32 b = stack[depth - 1];
        u32 succ[2];
        u32 n = successors(p, b, succ);
        if (n == 2 && succ[0] < succ[1]) {
            u32 later = succ[1];
            succ[1] = succ[0];
            succ[0] = later;
        }
        u32 k = step[b] - 1u;
        if (k >= n) {
            depth--;
            post[done++] = b;
            continue;
        }
        step[b]++;
        u32 s = succ[k];
        if (!step[s]) {
            step[s] = 1;
            stack[depth++] = s;
        }
    }
    f.reached = done;
    for (u32 i = 0; i < done; i++)
        f.rpo[i] = post[done - 1 - i];
    for (u32 b = 0; b < f.count; b++)
        f.order[b] = FLOW_NONE;
    for (u32 i = 0; i < done; i++)
        f.order[f.rpo[i]] = i;
    free(stack);
    free(step);
    return true;
}

static void flow_predecessors(Flow& f, const Program& p) {
    for (u32 i = 0; i < f.reached; i++) {
        u32 succ[2];
        u32 n = successors(p, f.rpo[i], succ);
        for (u32 k = 0; k < n; k++)
            f.pred_at[succ[k] + 1]++;
    }
    for (u32 b = 0; b < f.count; b++)
        f.pred_at[b + 1] += f.pred_at[b];
    u32* fill = f.child_at; // scratch until the children are placed
    memcpy(fill, f.pred_at, sizeof(u32) * f.count);
    for (u32 i = 0; i < f.reached; i++) {
        u32 b = f.rpo[i];
        u32 succ[2];
        u32 n = successors(p, b, succ);
        for (u32 k = 0; k < n; k++)
            f.preds[fill[succ[k]]++] = b;
    }
    memset(f.child_at, 0, sizeof(u32) * (f.count + 1));
}

// Dominators by the iterative algorithm of Cooper, Harvey and Kennedy ("A Simple, Fast Dominance
// Algorithm"), over the reverse postorder.
static void flow_dominators(Flow& f) {
    for (u32 b = 0; b < f.count; b++)
        f.idom[b] = FLOW_NONE;
    f.idom[0] = 0;
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 i = 1; i < f.reached; i++) {
            u32 b = f.rpo[i];
            u32 dom = FLOW_NONE;
            for (u32 k = f.pred_at[b]; k < f.pred_at[b + 1]; k++) {
                u32 q = f.preds[k];
                if (f.idom[q] == FLOW_NONE)
                    continue;
                if (dom == FLOW_NONE) {
                    dom = q;
                    continue;
                }
                u32 a = q;
                while (a != dom) {
                    while (f.order[a] > f.order[dom])
                        a = f.idom[a];
                    while (f.order[dom] > f.order[a])
                        dom = f.idom[dom];
                }
            }
            if (f.idom[b] != dom) {
                f.idom[b] = dom;
                changed = true;
            }
        }
    }
}

static bool dominates(const Flow& f, u32 a, u32 b) {
    while (b != a && b != 0)
        b = f.idom[b];
    return b == a;
}

static bool is_back_edge(const Flow& f, u32 from, u32 to) {
    return f.order[to] <= f.order[from];
}

// Whether every edge going back in the reverse postorder goes to a block dominating where it starts:
// every loop has one entry, its header.
static bool flow_reducible(const Flow& f) {
    for (u32 b = 0; b < f.count; b++) {
        if (f.order[b] == FLOW_NONE)
            continue;
        for (u32 k = f.pred_at[b]; k < f.pred_at[b + 1]; k++) {
            u32 q = f.preds[k];
            if (is_back_edge(f, q, b) && !dominates(f, b, q))
                return false;
        }
    }
    return true;
}

static bool in_loop(const Flow& f, u32 b, u32 header) {
    for (u32 l = f.loop[b]; l != FLOW_NONE; l = f.loop_parent[l])
        if (l == header)
            return true;
    return false;
}

// Natural loops: a header and the blocks reaching a jump back to it without passing it. Headers come in
// reverse postorder, outer ones first, so each block ends up with its innermost loop.
static bool flow_loops(Flow& f) {
    u32* work = (u32*)malloc(sizeof(u32) * f.count);
    u32* mark = (u32*)malloc(sizeof(u32) * f.count);
    if (!work || !mark) {
        free(work);
        free(mark);
        return false;
    }
    for (u32 b = 0; b < f.count; b++) {
        f.loop[b] = f.loop_parent[b] = FLOW_NONE;
        mark[b] = FLOW_NONE;
    }
    for (u32 i = 0; i < f.reached; i++) {
        u32 h = f.rpo[i];
        bool loops = false;
        for (u32 k = f.pred_at[h]; k < f.pred_at[h + 1]; k++)
            loops = loops || is_back_edge(f, f.preds[k], h);
        if (!loops)
            continue;
        f.header[h] = true;
        f.loop_parent[h] = f.loop[h];
        f.loop[h] = h;
        // The walk stops at the header (marked first): what comes before it isn't in the loop.
        mark[h] = h;
        u32 n = 0;
        for (u32 k = f.pred_at[h]; k < f.pred_at[h + 1]; k++) {
            u32 q = f.preds[k];
            if (is_back_edge(f, q, h) && mark[q] != h) {
                mark[q] = h;
                work[n++] = q;
            }
        }
        while (n) {
            u32 b = work[--n];
            f.loop[b] = h;
            for (u32 k = f.pred_at[b]; k < f.pred_at[b + 1]; k++) {
                u32 q = f.preds[k];
                if (mark[q] != h) {
                    mark[q] = h;
                    work[n++] = q;
                }
            }
        }
    }
    free(work);
    free(mark);
    return true;
}

// Tail merging on *guest* register code, before tag, liveness and EXEC analyses. Large
// shaders contain duplicated decision subtrees. Keeping those copies distinct through
// flattening builds masks, resource lookups and live-value selects for every copy.
// Compare instructions AND the resolved successors; this never speculates or elides a
// load on an executed path. Keep PCs, observable diagnostic sites and loop edges distinct.
static bool tail_op(const RdnaInst& in) {
    switch (in.enc) {
    case ENC_SOP1:
        return (in.op >= OP_S_MOV_B32 && in.op <= OP_S_BITSET1_B64) ||
               (in.op >= OP_S_AND_SAVEEXEC_B64 && in.op <= OP_S_MOVRELSD_2_B32);
    case ENC_SOP2: case ENC_SOPC: case ENC_VOP1: case ENC_VOP2:
    case ENC_VOP3: case ENC_VOP3P: case ENC_VOPC:
        return true;
    case ENC_SOPP:
        return in.op == OP_S_BRANCH || in.op == OP_S_NOP || in.op == OP_S_WAITCNT ||
               (in.op >= OP_S_CBRANCH_SCC0 && in.op <= OP_S_CBRANCH_EXECNZ);
    case ENC_SMEM:
        return (in.op >= OP_S_LOAD_DWORD && in.op <= OP_S_LOAD_DWORDX16) ||
               (in.op >= OP_S_BUFFER_LOAD_DWORD && in.op <= OP_S_BUFFER_LOAD_DWORDX16);
    case ENC_MUBUF:
        return in.op == OP_BUFFER_LOAD_FORMAT_X && !in.mem.lds && !in.mem.tfe;
    default:
        return false;
    }
}

static bool tail_nop(RdnaOp op) { return op == OP_S_NOP || op == OP_V_NOP || op == OP_S_BRANCH; }

static bool tail_cond(RdnaOp op) {
    return op >= OP_S_CBRANCH_SCC0 && op <= OP_S_CBRANCH_EXECNZ;
}

// A known address or descriptor can have an entirely different representation from a plain
// register with the same bits (e.g. a code-pool offset versus a guest VA). Equal guest opcodes
// alone are not sufficient. Ignore only stale values behind unset validity bits and unreferenced
// EXEC identities, never a descriptor class, spill, conflict, or a live constant.
void normalize_flat_tail_state(TagState& s) {
    for (u32 r = 0; r < 128; ++r)
        if (!((s.constant_known[r / 64] | s.sampler_known[r / 64]) & (1ull << (r % 64))))
            s.constant[r] = 0;
    bool version_observed = s.exec_full || s.exec_saved;
    for (u32 r = 0; r < 256; ++r)
        if (!s.vgpr_const[r])
            s.vgpr_val[r] = s.vgpr_exec[r] = 0;
        else
            version_observed |= s.vgpr_exec[r] != EXEC_ANY;
    if (!version_observed)
        s.exec_version = 0;
    if (!s.exec_saved)
        s.exec_saved_version = 0;
}

bool same_flat_tail_state(const TagState& a, const TagState& b) {
    TagState x = a, y = b;
    normalize_flat_tail_state(x);
    normalize_flat_tail_state(y);
    return memcmp(&x, &y, sizeof(x)) == 0;
}

static bool same_tail(const Translator& t, const Block& a, const Block& b) {
    const RdnaInst* in = t.program.insts;
    u32 i = a.first, j = b.first;
    for (;;) {
        while (i != a.end && tail_nop(in[i].op)) ++i;
        while (j != b.end && tail_nop(in[j].op)) ++j;
        if (i == a.end || j == b.end)
            return i == a.end && j == b.end;
        const RdnaInst& x = in[i++];
        const RdnaInst& y = in[j++];
        if (x.op != y.op || x.dwords != y.dwords ||
            flat_tail_annotation(t, i - 1) != flat_tail_annotation(t, j - 1))
            return false;
        // The encoded displacement is position-relative. The destination itself is
        // part of the key; every non-branch instruction must match byte for byte.
        if (!tail_cond(x.op) && memcmp(t.code + x.offset, t.code + y.offset, 4u * x.dwords))
            return false;
    }
}

bool flow_share_flat_tails(Translator& t, u32 minimum_loads) {
    Program& p = t.program;
    if (p.block_count < 4)
        return false;
    Flow f;
    if (!flow_alloc(f, p.block_count) || !flow_order(f, p)) {
        flow_release(f);
        return false;
    }
    flow_predecessors(f, p);
    flow_dominators(f);
    if (!flow_reducible(f) || !flow_loops(f)) {
        flow_release(f);
        return false;
    }
    u32 slots = 1;
    while (slots < f.reached && slots < 0x40000000u) slots *= 2;
    slots *= 2;
    u32* rep = (u32*)malloc(sizeof(u32) * p.block_count);
    u32* table = (u32*)calloc(slots, sizeof(u32));
    bool changed = false;
    if (rep && table) {
        for (u32 b = 0; b < p.block_count; ++b) rep[b] = b;
        for (u32 o = f.reached; o--;) {
            u32 b = f.rpo[o];
            Block& blk = p.blocks[b];
            bool allow = b && !f.header[b];
            for (s32& next : blk.next) {
                if (next < 0) continue;
                // Do not share latch bodies, nor change backedge targets. Their identities
                // matter to dynamic iteration limits and diagnostics.
                if (f.order[next] <= o) allow = false;
                else if (rep[next] != (u32)next) {
                    next = (s32)rep[next];
                    changed = true;
                }
            }
            if (!allow) continue;
            u32 hash = 2166136261u;
            auto mix = [&](u32 value) { hash = (hash ^ value) * 16777619u; };
            mix((u32)blk.next[0]); mix((u32)blk.next[1]); mix(f.loop[b]);
            bool empty = true;
            for (u32 i = blk.first; i < blk.end; ++i) {
                const RdnaInst& in = p.insts[i];
                if (!tail_op(in)) { allow = false; break; }
                if (tail_nop(in.op)) continue;
                empty = false;
                mix((u32)in.op);
                if (!tail_cond(in.op)) {
                    for (u32 w = 0; w < in.dwords; ++w) {
                        u32 word;
                        memcpy(&word, t.code + in.offset + 4 * w, sizeof(word));
                        mix(word);
                    }
                }
            }
            if (!allow) continue;
            if (empty && blk.next[0] >= 0 && blk.next[1] < 0 &&
                f.loop[blk.next[0]] == f.loop[b] &&
                same_flat_tail_state(t.block_entry[b], t.block_entry[blk.next[0]])) {
                rep[b] = (u32)blk.next[0];
                continue;
            }
            for (u32 slot = (hash ^ (hash >> 16)) & (slots - 1);; slot = (slot + 1) & (slots - 1)) {
                if (!table[slot]) { table[slot] = b + 1; break; }
                u32 other = table[slot] - 1;
                const Block& hit = p.blocks[other];
                if (f.loop[other] == f.loop[b] && hit.next[0] == blk.next[0] && hit.next[1] == blk.next[1] &&
                    same_tail(t, blk, hit) && same_flat_tail_state(t.block_entry[b], t.block_entry[other])) {
                    rep[b] = other;
                    break;
                }
            }
        }
    }
    if (changed && minimum_loads) {
        // Count only bodies actually removed from the structural graph. The original RPO
        // remains available, independently of annotation-induced reachability.
        Flow after;
        changed = flow_alloc(after, p.block_count) && flow_order(after, p);
        u32 loads = 0;
        for (u32 o = 0; changed && o < f.reached; ++o) {
            u32 b = f.rpo[o];
            if (after.order[b] != FLOW_NONE)
                continue;
            const Block& blk = p.blocks[b];
            for (u32 i = blk.first; i < blk.end; ++i)
                loads += p.insts[i].op == OP_BUFFER_LOAD_FORMAT_X;
        }
        flow_release(after);
        changed = changed && loads >= minimum_loads;
    }
    free(rep);
    free(table);
    flow_release(f);
    return changed;
}

// Whether every loop has a way out: an edge leaving it, or the program's end. The desktop compiler
// rejects a loop without one (a console program that got there would never end, but may never get
// there), while the dispatcher's loop always has one. Compute programs only have such loops where what
// they do is seen outside the wave (end_endless_paths ended the others at their entry).
static bool flow_loops_leave(Flow& f, const Program& p) {
    for (u32 i = 0; i < f.reached; i++) {
        u32 b = f.rpo[i];
        if (f.loop[b] == FLOW_NONE)
            continue;
        const Block& blk = p.blocks[b];
        for (u32 k = 0; k < 2; k++) {
            s32 next = blk.next[k];
            if (next < 0 && k == 1)
                continue; // no second way (a first one below zero is the program's end)
            // Loops nest: the first one around b that holds `next` holds it in all those around it too.
            for (u32 l = f.loop[b]; l != FLOW_NONE; l = f.loop_parent[l]) {
                if (next >= 0 && in_loop(f, (u32)next, l))
                    break;
                f.leaves[l] = true;
            }
        }
    }
    for (u32 i = 0; i < f.reached; i++)
        if (f.header[f.rpo[i]] && !f.leaves[f.rpo[i]])
            return false;
    return true;
}

// --- loop caps ---------------------------------------------------------------------------------------
//
// Every loop gets an iteration cap (SHADER_LOOP_CAP_PIXEL ...), but for loops whose trip count the program
// fixes itself: a counter in an SGPR, started at a constant on every way into the loop, stepped by constants
// every iteration, and compared with a constant by a branch that leaves the loop. Such a loop
// runs the same count on desktop as on console, which the translator works out by running the counter; up
// to SHADER_LOOP_CAP_FIXED iterations it needs no counter of ours, and longer ones are capped there.

#define LOOP_TOO_LONG 0xFFFFFFFFu // fixed_iterations: fixed, but past SHADER_LOOP_CAP_FIXED

static bool is_cmpk(RdnaOp op) {
    return op >= OP_S_CMPK_EQ_I32 && op <= OP_S_CMPK_LE_U32;
}

// An integer held in the instruction itself (a literal or an inline integer).
static bool loop_immediate(const RdnaOperand& o, u32* value) {
    if (o.kind == OPND_LITERAL) {
        *value = o.value;
        return true;
    }
    if (o.kind != OPND_INLINE || o.reg < SRC_ZERO || o.reg > SRC_INT_NEG_MAX)
        return false;
    *value = o.reg <= SRC_INT_MAX ? o.reg - SRC_ZERO : (u32)(SRC_INT_MAX - (s32)o.reg);
    return true;
}

static bool is_loop_sgpr(const RdnaOperand& o) {
    return o.kind == OPND_SGPR && o.reg < SRC_VCC_LO;
}

// A loop counter's test: SCC = reg <cmp> bound, cmp an index into eq, lg, gt, ge, lt, le.
struct LoopTest {
    u32 reg;
    u32 bound;
    u32 cmp;
    bool is_signed;
};

// s_cmp_* of an SGPR with a constant (either side) or s_cmpk_*, as a LoopTest.
static bool loop_test(const RdnaInst& in, LoopTest* out) {
    if (is_cmpk(in.op)) {
        u32 k = (u32)(in.op - OP_S_CMPK_EQ_I32);
        if (!is_loop_sgpr(in.dst[0]))
            return false;
        out->reg = in.dst[0].reg;
        out->is_signed = k < 6;
        out->cmp = k % 6;
        out->bound = out->is_signed ? (u32)in.simm16 : (u32)(u16)in.simm16;
        return true;
    }
    if (in.op < OP_S_CMP_EQ_I32 || in.op > OP_S_CMP_LE_U32)
        return false;
    u32 k = (u32)(in.op - OP_S_CMP_EQ_I32);
    out->is_signed = k < 6;
    out->cmp = k % 6;
    if (is_loop_sgpr(in.src[0]) && loop_immediate(in.src[1], &out->bound)) {
        out->reg = in.src[0].reg;
        return true;
    }
    if (is_loop_sgpr(in.src[1]) && loop_immediate(in.src[0], &out->bound)) {
        // k < r is r > k: the order compares swap, equality stays.
        static const u8 k_swapped[6] = {0, 1, 4, 5, 2, 3};
        out->reg = in.src[1].reg;
        out->cmp = k_swapped[out->cmp];
        return true;
    }
    return false;
}

static bool loop_test_holds(const LoopTest& test, u32 v) {
    bool lt = test.is_signed ? (s32)v < (s32)test.bound : v < test.bound;
    bool eq = v == test.bound;
    switch (test.cmp) {
    case 0:
        return eq;
    case 1:
        return !eq;
    case 2:
        return !lt && !eq;
    case 3:
        return !lt;
    case 4:
        return lt;
    default:
        return lt || eq;
    }
}

// The constant step of an update of `reg` (s_add/s_sub of itself and a constant, s_addk_i32).
static bool loop_step(const RdnaInst& in, u32 reg, u32* step) {
    if (in.op == OP_S_ADDK_I32) {
        *step = (u32)in.simm16;
        return in.dst[0].reg == reg;
    }
    bool add = in.op == OP_S_ADD_U32 || in.op == OP_S_ADD_I32;
    bool sub = in.op == OP_S_SUB_U32 || in.op == OP_S_SUB_I32;
    if ((!add && !sub) || !is_loop_sgpr(in.dst[0]) || in.dst[0].reg != reg)
        return false;
    u32 k = 0;
    if (is_loop_sgpr(in.src[0]) && in.src[0].reg == reg && loop_immediate(in.src[1], &k)) {
        *step = sub ? 0u - k : k;
        return true;
    }
    if (add && is_loop_sgpr(in.src[1]) && in.src[1].reg == reg && loop_immediate(in.src[0], &k)) {
        *step = k;
        return true;
    }
    return false;
}

// Whether an instruction may write SGPR `reg` (s_cmpk names the register it compares as its destination).
static bool loop_writes(const RdnaInst& in, u32 reg) {
    return !is_cmpk(in.op) && (writes_sgpr(in, reg) || picks_registers_at_run_time(in.op));
}

// The iterations (runs of the body per entry) of loop `h` if block `x` (in the loop, not in a loop inside
// it, ending in a jump on SCC that leaves the loop one way) ends it on a counter the program fixes; 0 where
// it doesn't tell, LOOP_TOO_LONG past SHADER_LOOP_CAP_FIXED. `latch` is the loop's only block jumping back.
static u32 iterations_by(const Translator& t, const Flow& f, u32 h, u32 latch, u32 x, TagState* scratch) {
    const Program& p = t.program;
    const Block& xb = p.blocks[x];
    const RdnaInst& branch = p.insts[xb.end - 1];
    if ((branch.op != OP_S_CBRANCH_SCC0 && branch.op != OP_S_CBRANCH_SCC1) || xb.next[0] == xb.next[1])
        return 0;
    bool stays[2];
    for (u32 k = 0; k < 2; k++)
        stays[k] = xb.next[k] >= 0 && in_loop(f, (u32)xb.next[k], h);
    if (stays[0] == stays[1])
        return 0;
    // The way that stays is taken where SCC is `stay_scc`.
    bool stay_scc = (branch.op == OP_S_CBRANCH_SCC1) == stays[0];
    // The compare setting SCC for the branch; nothing between them may write SCC (scalar ALU instructions
    // are taken to).
    u32 cmp_at = ~0u;
    for (u32 i = xb.end - 1; i-- > xb.first;) {
        const RdnaInst& in = p.insts[i];
        if (in.enc == ENC_SOPC || is_cmpk(in.op)) {
            cmp_at = i;
            break;
        }
        if (in.enc == ENC_SOP1 || in.enc == ENC_SOP2 || in.enc == ENC_SOPK)
            return 0;
    }
    LoopTest test;
    if (cmp_at == ~0u || !loop_test(p.insts[cmp_at], &test))
        return 0;
    // The counter's writes in the loop: constant steps, each in a block every iteration runs once (not in a
    // loop inside this one, and dominating the latch). Compilers unroll counted loops into several steps
    // per test; per iteration they add up to the steps before the test and the steps after it. Blocks
    // dominating the latch lie on one chain of dominators with `x`, so each step is on one side of it.
    u32 before = 0, after = 0;
    bool stepped = false;
    for (u32 i = 0; i < f.reached; i++) {
        u32 b = f.rpo[i];
        if (!in_loop(f, b, h))
            continue;
        for (u32 j = p.blocks[b].first; j < p.blocks[b].end; j++) {
            if (!loop_writes(p.insts[j], test.reg))
                continue;
            u32 step = 0;
            if (f.loop[b] != h || !dominates(f, b, latch) || !loop_step(p.insts[j], test.reg, &step))
                return 0;
            bool first;
            if (b == x)
                first = j < cmp_at;
            else if (dominates(f, b, x))
                first = true;
            else if (dominates(f, x, b))
                first = false;
            else
                return 0;
            if (first)
                before += step;
            else
                after += step;
            stepped = true;
        }
    }
    if (!stepped || before + after == 0)
        return 0;
    // Its start on every way in: a constant where each block entering the loop ends.
    u32 most = 0;
    for (u32 k = f.pred_at[h]; k < f.pred_at[h + 1]; k++) {
        u32 e = f.preds[k];
        if (is_back_edge(f, e, h))
            continue;
        const Block& eb = p.blocks[e];
        *scratch = t.block_entry[e];
        for (u32 i = eb.first; i < eb.end; i++)
            tags_transfer(t, *scratch, p.insts[i], i);
        u32 v = 0;
        if (!sgpr_constant(*scratch, test.reg, &v))
            return 0;
        // Run the counter: iteration n runs the body, steps and tests once.
        u32 n = 1;
        for (;; n++) {
            v += before;
            bool stay = loop_test_holds(test, v) == stay_scc;
            v += after;
            if (!stay)
                break;
            if (n == SHADER_LOOP_CAP_FIXED)
                return LOOP_TOO_LONG;
        }
        most = n > most ? n : most;
    }
    return most;
}

// The iterations loop `h` runs if the program fixes them (see iterations_by): the fewest any block ending
// it on a fixed counter allows, 0 where none does.
static u32 fixed_iterations(const Translator& t, const Flow& f, u32 h, TagState* scratch) {
    // The program's first block is entered from the start, where no counter holds a known constant.
    if (h == 0)
        return 0;
    u32 latch = FLOW_NONE, back_edges = 0;
    for (u32 k = f.pred_at[h]; k < f.pred_at[h + 1]; k++)
        if (is_back_edge(f, f.preds[k], h)) {
            latch = f.preds[k];
            back_edges++;
        }
    if (back_edges != 1 || f.loop[latch] != h)
        return 0;
    u32 fewest = 0;
    for (u32 i = 0; i < f.reached; i++) {
        u32 x = f.rpo[i];
        if (f.loop[x] != h || !dominates(f, x, latch))
            continue;
        u32 n = iterations_by(t, f, h, latch, x, scratch);
        if (n && (!fewest || n < fewest))
            fewest = n;
    }
    return fewest;
}

static u32 stage_loop_cap(ShaderStage stage) {
    switch (stage) {
    case SHADER_PIXEL:
        return SHADER_LOOP_CAP_PIXEL;
    case SHADER_COMPUTE:
        return SHADER_LOOP_CAP_COMPUTE;
    default:
        return SHADER_LOOP_CAP_VERTEX;
    }
}

// Per block: the cap of the loop it heads, 0 for no loop or one the program runs a fixed count of within
// SHADER_LOOP_CAP_FIXED. False when out of memory.
static bool flow_loop_caps(const Translator& t, const Flow& f, u32* caps) {
    TagState* scratch = (TagState*)malloc(sizeof(TagState));
    if (!scratch)
        return false;
    for (u32 b = 0; b < f.count; b++)
        caps[b] = 0;
    for (u32 i = 0; i < f.reached; i++) {
        u32 h = f.rpo[i];
        if (!f.header[h])
            continue;
        u32 n = fixed_iterations(t, f, h, scratch);
        caps[h] = n == LOOP_TOO_LONG ? SHADER_LOOP_CAP_FIXED : n ? 0 : stage_loop_cap(t.info->stage);
    }
    free(scratch);
    return true;
}

// Which blocks get labels, and where the labels go: around the code of the block's immediate dominator,
// or, for a block outside loops that dominator is in, around the outermost of those loops.
static void flow_labels(Flow& f) {
    for (u32 i = 1; i < f.reached; i++) {
        u32 y = f.rpo[i];
        u32 forward = 0;
        bool exits = false;
        for (u32 k = f.pred_at[y]; k < f.pred_at[y + 1]; k++) {
            u32 q = f.preds[k];
            if (is_back_edge(f, q, y))
                continue;
            forward++;
            exits = exits || (f.loop[q] != FLOW_NONE && !in_loop(f, y, f.loop[q]));
        }
        f.labeled[y] = forward >= 2 || exits;
        if (!f.labeled[y])
            continue;
        u32 dom = f.idom[y];
        u32 outside = FLOW_NONE;
        for (u32 l = f.loop[dom]; l != FLOW_NONE && !in_loop(f, y, l); l = f.loop_parent[l])
            outside = l;
        f.place[y] = outside != FLOW_NONE ? outside : dom;
        f.after_loop[y] = outside != FLOW_NONE;
    }
    // How many labels each block gets (flow_children fills them in).
    for (u32 i = 1; i < f.reached; i++) {
        u32 y = f.rpo[i];
        if (f.labeled[y])
            f.child_at[f.place[y] + 1]++;
    }
    for (u32 b = 0; b < f.count; b++)
        f.child_at[b + 1] += f.child_at[b];
}

// Fills the children lists (counts already in child_at): two passes over the reverse postorder, the
// labels around loops first.
static bool flow_children(Flow& f) {
    u32* fill = (u32*)malloc(sizeof(u32) * (f.count + 1));
    if (!fill)
        return false;
    memcpy(fill, f.child_at, sizeof(u32) * (f.count + 1));
    for (u32 pass = 0; pass < 2; pass++)
        for (u32 i = 1; i < f.reached; i++) {
            u32 y = f.rpo[i];
            if (f.labeled[y] && f.after_loop[y] == (pass == 0))
                f.children[fill[f.place[y]]++] = y;
        }
    free(fill);
    return true;
}

// --- join conversions and the dispatcher -----------------------------------------------------------

#define PC_EXIT 0xFFFFFFFFu

// Scalar registers whose form changes where block `next` starts, converted on the way there (t.tags holds
// the state where the current block ends), where something may still read them:
// - loaded descriptor dwords, held as heap addresses here but values there (another way in holds a
//   value, see tags_merge): read from the shadow, unless only descriptor operands read them, which take
//   the address (see tags_prepare);
// - with exact lanes, masks here that are data there (see merge_tag): their bits.
// With `emitting` false, only whether there are any.
bool emit_join_conversions(Translator& t, s32 next, bool emitting) {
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
            if (emitting) {
                t.needs_descriptor_info = true;
                emit(t, "%s = g_descriptor_info.Load(shadow_at(%s));", sgpr(t, r), sgpr(t, r));
            }
        } else if (r != SRC_EXEC_LO && r != SRC_EXEC_HI && edge_converts(t, t.tags.sgpr[r], entry.sgpr[r])) {
            any = true;
            if (emitting)
                emit(t, "%s = %s;", sgpr(t, r), mask_bits_of(t, sgpr(t, r), t.tags.sgpr[r]));
        }
    }
    // Vector registers: every lane (see tags_merge).
    for (u32 r = 0; r < 256; r++) {
        if (t.spill_slot[r] != 0xFF || !join_converts(t.tags.vgpr[r]) || heap_loaded(entry.vgpr[r]))
            continue;
        any = true;
        if (emitting) {
            t.needs_descriptor_info = true;
            for (u32 half = 0; half < t.lanes; half++)
                emit(t, "%s = g_descriptor_info.Load(shadow_at(%s));", vgpr_half(t, r, half),
                     vgpr_half(t, r, half));
        }
    }
    for (u32 slot = 0; slot < t.spill_vgpr_count; slot++)
        for (u32 lane = 0; lane < 64; lane++) {
            if (!(t.spill_lanes[slot] & (1ull << lane)))
                continue;
            Tag out = t.tags.spill_tag[slot][lane], in = entry.spill_tag[slot][lane];
            if (join_converts(out) && !heap_loaded(in)) {
                any = true;
                if (emitting) {
                    t.needs_descriptor_info = true;
                    emit(t, "spill%u_%u = g_descriptor_info.Load(shadow_at(spill%u_%u));", slot, lane, slot,
                         lane);
                }
            } else if (edge_converts(t, out, in)) {
                any = true;
                if (emitting) {
                    const char* sp = fmt(t, "spill%u_%u", slot, lane);
                    emit(t, "%s = %s;", sp, mask_bits_of(t, sp, out));
                }
            }
        }
    return any;
}

// The dispatcher: a loop over a switch on the block number. Branch conditions are uniform, so the whole
// wave always takes the same case.
static void emit_dispatcher(Translator& t) {
    const Program& p = t.program;
    emit(t, "uint pc = 0;");
    emit(t, "[loop] while (pc != 0x%08xu) {", PC_EXIT);
    t.depth++;
    emit(t, "switch (pc) {");
    for (u32 b = 0; b < p.block_count && !t.failed; b++) {
        // Blocks nothing jumps to (padding after a long branch's trampoline, say) get no case: no tags
        // reach them, and neither can the program.
        if (!t.block_reached[b])
            continue;
        emit(t, "case %u: {", b);
        t.depth++;
        emit_block(t, b);
        const Block& blk = p.blocks[b];
        const RdnaInst& last = p.insts[blk.end - 1];
        u32 next0 = blk.next[0] < 0 ? PC_EXIT : (u32)blk.next[0];
        bool convert0 = emit_join_conversions(t, blk.next[0], false);
        bool convert1 = emit_join_conversions(t, blk.next[1], false);
        if (blk.next[1] >= 0 && (convert0 || convert1)) {
            emit(t, "{ bool taken_ = %s;", branch_condition(t, last, false));
            t.depth++;
            emit(t, "if (taken_) {");
            t.depth++;
            emit_join_conversions(t, blk.next[0], true);
            t.depth--;
            emit(t, "} else {");
            t.depth++;
            emit_join_conversions(t, blk.next[1], true);
            t.depth--;
            emit(t, "}");
            emit(t, "pc = taken_ ? %uu : %uu;", next0, (u32)blk.next[1]);
            t.depth--;
            emit(t, "}");
        } else if (blk.next[1] >= 0) {
            emit(t, "pc = %s ? %uu : %uu;", branch_condition(t, last, false), next0, (u32)blk.next[1]);
        } else {
            emit_join_conversions(t, blk.next[0], true);
            emit(t, "pc = %uu;", next0);
        }
        emit(t, "break;");
        t.depth--;
        emit(t, "}");
    }
    emit(t, "default: pc = 0x%08xu; break;", PC_EXIT);
    emit(t, "}");
    t.depth--;
    emit(t, "}");
}

// --- structured emission -----------------------------------------------------------------------------

enum FrameKind : u8 {
    FRAME_ROOT,  // the program: falling off its end ends it
    FRAME_LOOP,  // [loop] for (;;) around a header's code
    FRAME_LABEL, // a labeled block's switch (when something breaks to it), its code after
    FRAME_ARM,   // an arm of an if/else: falls off where the if does
};

struct Frame {
    FrameKind kind;
    bool breakable; // `break` leaves it: loops, and labels something breaks to
    u32 block;      // loops: the header; labels: the labeled block
};

enum JumpKind : u8 {
    JUMP_NONE,     // no way there: not a structure this emission knows
    JUMP_NATURAL,  // control goes there anyway
    JUMP_RETURN,   // the program's end
    JUMP_BREAK,    // out of the innermost loop or label
    JUMP_CONTINUE, // back to the innermost loop's header
    JUMP_FAR,      // further out: through `go_`
};

struct Jump {
    JumpKind kind;
    u32 code;   // JUMP_FAR: the value of go_ (see far_code)
    u32 holder; // JUMP_FAR: the frame the first break leaves
    u32 to;     // the frame that breaking out of arrives, or FLOW_NONE
};

struct Structurer {
    Translator* t;
    Flow* f;
    u32* loop_caps; // see flow_loop_caps
    bool break_at_cap; // multi-wave groups with s_barrier: break out of loops instead of returning
    bool emitting; // pass 2: writing the program; pass 1 only decides which labels need a switch
    bool ok;
    const char* why; // what made it give up
    Frame frames[FLOW_MAX_FRAMES];
    u32 depth;
    u32 nesting;
    // Far jumps on their way out: (frame index << 16) | code, for each breakable frame they still have
    // to leave, handled where that frame closes.
    u32* pending;
    u32 pending_count;
    u32 pending_capacity;
};

// A far jump's go_ value: the frame it goes to, and whether it continues that frame's loop.
static u32 far_code(u32 frame, bool to_continue) {
    return frame * 2u + (to_continue ? 2u : 1u);
}

// Where control goes from the end of frame i: a loop's body continues, a label's switch goes to the
// labeled block's code, an arm goes wherever its if statement does, the program ends.
static u32 fall_target(const Structurer& s, u32 i) {
    for (;; i--) {
        const Frame& fr = s.frames[i];
        if (fr.kind == FRAME_ROOT)
            return FLOW_EXIT;
        if (fr.kind != FRAME_ARM)
            return fr.block;
    }
}

// Where `break` out of breakable frame i goes: past a loop (to where its statement falls), or to the
// labeled block.
static u32 break_target(const Structurer& s, u32 i) {
    return s.frames[i].kind == FRAME_LOOP ? fall_target(s, i - 1) : s.frames[i].block;
}

static void give_up(Structurer& s, const char* why) {
    if (s.ok)
        s.why = why;
    s.ok = false;
}

static bool push_frame(Structurer& s, FrameKind kind, bool breakable, u32 block) {
    if (s.depth == FLOW_MAX_FRAMES) {
        give_up(s, "nested too deep");
        return false;
    }
    s.frames[s.depth++] = {kind, breakable, block};
    return true;
}

static void innermost(const Structurer& s, u32 below, u32* breakable, u32* loop) {
    *breakable = *loop = FLOW_NONE;
    for (u32 i = below; i-- > 1;) {
        if (*breakable == FLOW_NONE && s.frames[i].breakable)
            *breakable = i;
        if (*loop == FLOW_NONE && s.frames[i].kind == FRAME_LOOP)
            *loop = i;
    }
}

// How a jump from the current position (the end of the innermost frame) to `target` is written. With
// `natural` false, also a jump to where control goes anyway. Kind JUMP_NONE: no way there.
static Jump find_jump(const Structurer& s, u32 target, bool natural) {
    Jump j = {JUMP_NATURAL, 0, 0, FLOW_NONE};
    if (natural && target == fall_target(s, s.depth - 1))
        return j;
    if (target == FLOW_EXIT) {
        j.kind = JUMP_RETURN;
        return j;
    }
    u32 inner, loop;
    innermost(s, s.depth, &inner, &loop);
    if (inner != FLOW_NONE && break_target(s, inner) == target) {
        j.kind = JUMP_BREAK;
        j.to = inner;
        return j;
    }
    // `continue` goes through labels' switches to the loop around them.
    if (loop != FLOW_NONE && s.frames[loop].block == target) {
        j.kind = JUMP_CONTINUE;
        return j;
    }
    for (u32 i = inner == FLOW_NONE ? 0 : inner; i-- > 1;) {
        const Frame& fr = s.frames[i];
        bool to_break = fr.breakable && break_target(s, i) == target;
        bool to_continue = fr.kind == FRAME_LOOP && fr.block == target;
        if (to_break || to_continue) {
            j.kind = JUMP_FAR;
            j.code = far_code(i, !to_break);
            j.holder = inner;
            j.to = to_break ? i : FLOW_NONE;
            return j;
        }
    }
    j.kind = JUMP_NONE;
    return j;
}

// A jump the program takes: pass 1 learns from these which labels need their switch.
static Jump resolve(Structurer& s, u32 target, bool natural = true) {
    Jump j = find_jump(s, target, natural);
    if (j.kind == JUMP_NONE)
        give_up(s, "a jump to no loop or label around it");
    if (j.to != FLOW_NONE && s.frames[j.to].kind == FRAME_LABEL)
        s.f->wrapped[s.frames[j.to].block] = true;
    return j;
}

static void add_pending(Structurer& s, u32 frame, u32 code) {
    u32 entry = frame << 16 | code;
    for (u32 i = 0; i < s.pending_count; i++)
        if (s.pending[i] == entry)
            return;
    if (s.pending_count == s.pending_capacity) {
        u32 capacity = s.pending_capacity ? s.pending_capacity * 2 : 16;
        u32* grown = (u32*)realloc(s.pending, sizeof(u32) * capacity);
        if (!grown) {
            give_up(s, "out of memory");
            return;
        }
        s.pending = grown;
        s.pending_capacity = capacity;
    }
    s.pending[s.pending_count++] = entry;
}

// The statement for a jump that leaves (not JUMP_NATURAL).
static const char* jump_statement(Structurer& s, const Jump& j) {
    Translator& t = *s.t;
    switch (j.kind) {
    case JUMP_RETURN:
        return t.info->stage == SHADER_COMPUTE || t.info->stage == SHADER_MESH || t.ps_without_outputs
                   ? "return;"
                   : "return output;";
    case JUMP_BREAK:
        return "break;";
    case JUMP_CONTINUE:
        return "continue;";
    case JUMP_FAR:
        t.far_jumps = true;
        add_pending(s, j.holder, j.code);
        return fmt(t, "{ go_ = %uu; break; }", j.code);
    default:
        return "";
    }
}

// After the closing brace of the breakable frame that was at index `frame`: the far jumps that left it
// either arrive (their frame is now the innermost one to break or continue) or leave the next one too.
static void pass_far_jumps(Structurer& s, u32 frame) {
    if (!s.emitting)
        return;
    Translator& t = *s.t;
    u32 inner, loop;
    innermost(s, s.depth, &inner, &loop);
    bool onward = false;
    for (u32 i = 0; i < s.pending_count; i++) {
        u32 entry = s.pending[i];
        if (entry >> 16 != frame)
            continue;
        u32 code = entry & 0xFFFF;
        u32 target = (code - 1) / 2;
        bool to_continue = ((code - 1) & 1) != 0;
        if (to_continue ? loop == target : inner == target) {
            emit(t, "if (go_ == %uu) { go_ = 0u; %s }", code, to_continue ? "continue;" : "break;");
            s.pending[i] = FLOW_NONE;
        } else if (inner != FLOW_NONE && inner > target) {
            s.pending[i] = inner << 16 | code;
            onward = true;
        } else {
            s.pending[i] = FLOW_NONE;
            give_up(s, "a far jump with nowhere to go");
        }
    }
    u32 kept = 0;
    for (u32 i = 0; i < s.pending_count; i++) {
        u32 entry = s.pending[i];
        bool known = entry == FLOW_NONE;
        for (u32 k = 0; k < kept && !known; k++)
            known = s.pending[k] == entry;
        if (!known)
            s.pending[kept++] = entry;
    }
    s.pending_count = kept;
    if (onward)
        emit(t, "if (go_ != 0u) break;");
}

static void emit_tree(Structurer& s, u32 x);

static void restore_exit_tags(Translator& t, u32 b) {
    const Block& blk = t.program.blocks[b];
    t.tags = t.block_entry[b];
    for (u32 i = blk.first; i < blk.end; i++)
        tags_transfer(t, t.tags, t.program.insts[i], i);
}

// One way out of a block: the join conversions on the edge, then the jump, or the target's own code
// when the edge is the only way there.
struct Arm {
    u32 target;
    bool in_line;  // the target's code goes here
    bool converts; // join conversions on the edge
    Jump jump;
};

static Arm arm_of(Structurer& s, u32 x, u32 target) {
    const Flow& f = *s.f;
    Arm a = {};
    a.target = target;
    a.in_line = target != FLOW_EXIT && !f.labeled[target] && !is_back_edge(f, x, target);
    a.converts = s.emitting && emit_join_conversions(*s.t, target == FLOW_EXIT ? -1 : (s32)target, false);
    if (!a.in_line)
        a.jump = resolve(s, target);
    return a;
}

// Nothing to write: the target's code comes next anyway.
static bool arm_empty(const Arm& a) {
    return !a.in_line && !a.converts && a.jump.kind == JUMP_NATURAL;
}

// Jumps away (after its conversions): what follows its if statement is only for the other arm.
static bool arm_leaves(const Arm& a) {
    return !a.in_line && a.jump.kind != JUMP_NATURAL;
}

// Arm `a` goes where control goes anyway, and the other arm's code comes in line. Unless that is a
// skip-over within the block's own code (to a label placed at it), `a` is written as a jump all the
// same, so that the code in line (often the rest of a loop or of the program) doesn't nest inside an if:
// `if (c) break;` and the code after it. Pass 1 decides, and pass 2 repeats its decision.
static bool flatten(Structurer& s, u32 x, Arm& a) {
    Flow& f = *s.f;
    u32 target = a.target;
    if (!s.emitting) {
        bool own = target != FLOW_EXIT && f.labeled[target] && f.place[target] == x && !f.after_loop[target];
        JumpKind kind = own ? JUMP_NONE : find_jump(s, target, false).kind;
        f.flatten[x] = kind == JUMP_RETURN || kind == JUMP_BREAK || kind == JUMP_CONTINUE;
    }
    if (!f.flatten[x])
        return false;
    a.jump = resolve(s, target, false);
    if (a.jump.kind != JUMP_RETURN && a.jump.kind != JUMP_BREAK && a.jump.kind != JUMP_CONTINUE)
        give_up(s, "a jump the first pass wrote differently");
    return true;
}

static void emit_arm(Structurer& s, u32 x, const Arm& a) {
    Translator& t = *s.t;
    if (s.emitting && a.converts) {
        restore_exit_tags(t, x);
        emit_join_conversions(t, (s32)a.target, true);
    }
    if (a.in_line) {
        if (s.f->idom[a.target] != x) {
            give_up(s, "a block in line away from its dominator");
            return;
        }
        emit_tree(s, a.target);
    } else if (s.emitting && a.jump.kind != JUMP_NATURAL) {
        emit(t, "%s", jump_statement(s, a.jump));
    }
}

// An arm inside braces of its own.
static void emit_braced_arm(Structurer& s, u32 x, const Arm& a) {
    if (!push_frame(s, FRAME_ARM, false, 0))
        return;
    if (s.emitting)
        s.t->depth++;
    emit_arm(s, x, a);
    if (!s.ok)
        return;
    if (s.emitting)
        s.t->depth--;
    s.depth--;
}

static void emit_if_else(Structurer& s, u32 x, const RdnaInst& last, const Arm arm[2]) {
    Translator& t = *s.t;
    if (s.emitting)
        emit(t, "if (%s) {", branch_condition(t, last, false));
    emit_braced_arm(s, x, arm[0]);
    if (s.emitting)
        emit(t, "} else {");
    emit_braced_arm(s, x, arm[1]);
    if (s.emitting)
        emit(t, "}");
}

// A block's instructions, then where it goes.
static void emit_node(Structurer& s, u32 x) {
    Translator& t = *s.t;
    const Program& p = t.program;
    const Block& blk = p.blocks[x];
    if (s.emitting)
        emit_block(t, x);
    u32 taken = blk.next[0] < 0 ? FLOW_EXIT : (u32)blk.next[0];
    if (blk.next[1] < 0 || blk.next[1] == blk.next[0]) {
        Arm a = arm_of(s, x, taken);
        emit_arm(s, x, a);
        return;
    }
    // Arm k is taken where branch_condition(k == 1) holds.
    const RdnaInst& last = p.insts[blk.end - 1];
    Arm arm[2] = {arm_of(s, x, taken), arm_of(s, x, (u32)blk.next[1])};
    if (!s.ok || (arm_empty(arm[0]) && arm_empty(arm[1])))
        return;
    u32 k = 0; // the arm written first
    if (arm[0].in_line && arm[1].in_line) {
        emit_if_else(s, x, last, arm);
        return;
    }
    if (arm[0].in_line || arm[1].in_line) {
        k = arm[0].in_line ? 1 : 0;
        if (arm[k].jump.kind == JUMP_NATURAL && !flatten(s, x, arm[k])) {
            if (arm[k].converts) {
                emit_if_else(s, x, last, arm);
            } else {
                if (s.emitting)
                    emit(t, "if (%s) {", branch_condition(t, last, k == 0));
                emit_braced_arm(s, x, arm[k ^ 1]);
                if (s.emitting)
                    emit(t, "}");
            }
            return;
        }
    } else if (!arm_leaves(arm[0])) {
        k = 1; // both jump, at most one of them where control goes anyway
    }
    // Arm k leaves: `if (c) jump;`, and the other arm after it at the end of the current frame.
    if (s.emitting) {
        const char* condition = branch_condition(t, last, k == 1);
        if (arm[k].converts) {
            emit(t, "if (%s) {", condition);
            t.depth++;
            emit_arm(s, x, arm[k]);
            t.depth--;
            emit(t, "}");
        } else {
            emit(t, "if (%s) %s", condition, jump_statement(s, arm[k].jump));
        }
    }
    emit_arm(s, x, arm[k ^ 1]);
}

static u32 block_offset(const Translator& t, u32 b) {
    return t.program.insts[t.program.blocks[b].first].offset;
}

static void open_label(Structurer& s, u32 y) {
    bool wrap = !s.emitting || s.f->wrapped[y];
    if (!push_frame(s, FRAME_LABEL, wrap, y))
        return;
    if (s.emitting && wrap) {
        emit(*s.t, "switch (0u) { default: // break: to 0x%x", block_offset(*s.t, y));
        s.t->depth++;
    }
}

static void close_label(Structurer& s) {
    Frame fr = s.frames[--s.depth];
    if (s.emitting && fr.breakable) {
        s.t->depth--;
        emit(*s.t, "}");
        pass_far_jumps(s, s.depth);
    }
}

// A block, the labels placed at it and their blocks, inside its loop if it heads one.
static void emit_tree(Structurer& s, u32 x) {
    Flow& f = *s.f;
    Translator& t = *s.t;
    if (!s.ok)
        return;
    if (f.emitted[x]) {
        give_up(s, "a block reached twice");
        return;
    }
    if (s.nesting == FLOW_MAX_NESTING) {
        give_up(s, "nested too deep");
        return;
    }
    f.emitted[x] = true;
    s.nesting++;
    u32 first = f.child_at[x], end = f.child_at[x + 1];
    u32 split = first;
    while (split < end && f.after_loop[f.children[split]])
        split++;
    for (u32 i = split; i-- > first && s.ok;)
        open_label(s, f.children[i]);
    if (f.header[x] && push_frame(s, FRAME_LOOP, true, x) && s.emitting) {
        u32 cap = s.loop_caps[x];
        if (cap)
            emit(t, "uint loop_%u = 0u;", x);
        emit(t, "[loop] for (;;) { // 0x%x", block_offset(t, x));
        t.depth++;
        if (cap) {
            // A wave about to run the body more often than the cap notes the program and skips the rest of
            // it (see SHADER_LOOP_CAP_PIXEL and emit_capped in translate_ir.cpp). Multi-wave groups with
            // s_barrier break out of loops instead of returning so waves still converge at s_barrier.
            t.needs_loop_cap_note = true;
            t.out->uses_miss_record = true;
            if (s.break_at_cap) {
                t.needs_loop_cap_flag = true;
                emit(t,
                     "if (capped_ || ++loop_%u > %uu) { if (!capped_) { capped_ = true; note_loop_cap(%uu, "
                     "%uu); } break; }",
                     x, cap, block_offset(t, x), loop_cap_info(t, cap));
            } else {
                Jump end = {JUMP_RETURN, 0, 0, FLOW_NONE};
                emit(t, "if (++loop_%u > %uu) { note_loop_cap(%uu, %uu); %s%s }", x, cap, block_offset(t, x),
                     loop_cap_info(t, cap), t.info->stage == SHADER_PIXEL ? "discard; " : "",
                     jump_statement(s, end));
            }
        }
    }
    for (u32 i = end; i-- > split && s.ok;)
        open_label(s, f.children[i]);
    if (s.ok)
        emit_node(s, x);
    for (u32 i = split; i < end && s.ok; i++) {
        close_label(s);
        emit_tree(s, f.children[i]);
    }
    if (f.header[x] && s.ok) {
        s.depth--;
        if (s.emitting) {
            t.depth--;
            emit(t, "}");
            pass_far_jumps(s, s.depth);
        }
    }
    for (u32 i = first; i < split && s.ok; i++) {
        close_label(s);
        emit_tree(s, f.children[i]);
    }
    s.nesting--;
}

// One pass over the tree from the first block. False where the graph isn't a structure this knows.
static bool structure_pass(Structurer& s, bool emitting) {
    Flow& f = *s.f;
    s.emitting = emitting;
    s.ok = true;
    s.why = nullptr;
    s.depth = 0;
    s.nesting = 0;
    s.pending_count = 0;
    memset(f.emitted, 0, f.count);
    push_frame(s, FRAME_ROOT, false, 0);
    emit_tree(s, 0);
    if (s.ok && (s.depth != 1 || s.pending_count))
        give_up(s, "unbalanced");
    for (u32 i = 0; i < f.reached && s.ok; i++)
        if (!f.emitted[f.rpo[i]])
            give_up(s, "a block left out");
    return s.ok;
}

// --- the program's control flow ----------------------------------------------------------------------

// For irreducible CFGs (where natural-loop analysis does not apply): verify every reachable block can
// reach a program exit, preserving the infinite-loop check ("a loop with no way out").
static bool flow_all_reach_exit(const Flow& f, const Program& p, bool* out_of_memory) {
    *out_of_memory = false;
    u8* can_exit = (u8*)calloc(f.count, 1);
    u32* queue = (u32*)malloc(sizeof(u32) * (f.count ? f.count : 1));
    if (!can_exit || !queue) {
        free(can_exit);
        free(queue);
        *out_of_memory = true;
        return false;
    }
    u32 head = 0, tail = 0;
    for (u32 i = 0; i < f.reached; i++) {
        u32 b = f.rpo[i];
        if (p.blocks[b].next[0] < 0) {
            can_exit[b] = 1;
            queue[tail++] = b;
        }
    }
    while (head < tail) {
        u32 b = queue[head++];
        for (u32 k = f.pred_at[b]; k < f.pred_at[b + 1]; k++) {
            u32 q = f.preds[k];
            if (f.order[q] != FLOW_NONE && !can_exit[q]) {
                can_exit[q] = 1;
                queue[tail++] = q;
            }
        }
    }
    bool ok = true;
    for (u32 i = 0; i < f.reached && ok; i++)
        ok = can_exit[f.rpo[i]] != 0;
    free(can_exit);
    free(queue);
    return ok;
}

const char* flow_block_order(const Translator& t, u32* rpo, u32* count, u32* loop_caps, bool* out_reducible) {
    const Program& p = t.program;
    Flow f;
    const char* why = nullptr;
    bool reducible = true;
    if (!flow_alloc(f, p.block_count) || !flow_order(f, p)) {
        why = "out of memory";
    } else {
        flow_predecessors(f, p);
        flow_dominators(f);
        reducible = flow_reducible(f);
        if (!reducible) {
            // Raw RDNA CFGs can appear irreducible before IR constant-branch folding and dead-edge
            // pruning (ir_optimize); allow them through with loop_caps zeroed and verify every block
            // can exit, then check reducibility on the final IR CFG (ir_is_reducible) before DXIL.
            bool oom = false;
            if (!flow_all_reach_exit(f, p, &oom))
                why = oom ? "out of memory" : "a loop with no way out";
        } else if (!flow_loops(f)) {
            why = "out of memory";
        } else if (!flow_loops_leave(f, p)) {
            why = "a loop with no way out";
        } else if (loop_caps && !flow_loop_caps(t, f, loop_caps)) {
            why = "out of memory";
        }
    }
    if (!why) {
        memcpy(rpo, f.rpo, sizeof(u32) * f.reached);
        *count = f.reached;
        if (out_reducible)
            *out_reducible = reducible;
    }
    flow_release(f);
    return why;
}

void emit_control_flow(Translator& t) {
    const Program& p = t.program;
    if (p.block_count == 1) {
        emit_block(t, 0);
        return;
    }
    Flow f;
    const char* why = nullptr;
    if (!flow_alloc(f, p.block_count) || !flow_order(f, p)) {
        why = "out of memory";
    } else {
        flow_predecessors(f, p);
        flow_dominators(f);
        if (!flow_reducible(f))
            why = "a loop with several entries";
        else if (!flow_loops(f))
            why = "out of memory";
        else if (!flow_loops_leave(f, p))
            why = "a loop with no way out";
        else {
            flow_labels(f);
            if (!flow_children(f))
                why = "out of memory";
        }
    }
    // Loop caps (see SHADER_LOOP_CAP_PIXEL), but for mesh shaders: they leave a loop at its cap by a block
    // after it in the IR front end (a return inside a loop can lose the group's outputs on some drivers),
    // which the structured HLSL has no simple place for. The dispatcher (below) caps nothing.
    u32* loop_caps = (u32*)calloc(p.block_count + 1, sizeof(u32));
    if (!why && (!loop_caps || (t.info->stage != SHADER_MESH && !flow_loop_caps(t, f, loop_caps))))
        why = "out of memory";
    Structurer s = {};
    s.t = &t;
    s.f = &f;
    s.loop_caps = loop_caps;
    if ((t.info->stage == SHADER_COMPUTE || t.info->stage == SHADER_MESH) && t.group_waves > 1) {
        for (u32 b = 0; b < p.block_count && !s.break_at_cap; b++) {
            if (!t.block_reached[b])
                continue;
            for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
                if (p.insts[i].enc == ENC_SOPP && p.insts[i].op == OP_S_BARRIER) {
                    s.break_at_cap = true;
                    break;
                }
            }
        }
    }
    if (!why && !structure_pass(s, false))
        why = s.why;
    if (!why) {
        if (!structure_pass(s, true) && !t.failed)
            translator_fail(t, "control flow: %s, in a structure the first pass took", s.why ? s.why : "?");
    }
    free(s.pending);
    free(loop_caps);
    flow_release(f);
    if (why) {
        emit(t, "// blocks dispatched: %s", why);
        emit_dispatcher(t);
    }
}
