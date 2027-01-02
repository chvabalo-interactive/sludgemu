// Console shader translation: which vector writes may skip their EXEC guard.
//
// A vector instruction only writes the lanes whose EXEC bit is set; the others keep their old value.
// Translated literally (`if (EXEC) v = x;`), every vector register written while some lanes are off
// carries its old value along, so to the desktop compiler nearly every register is live across the
// whole program: long programs then take minutes to compile (its loop and jump threading passes scale
// with the values live across loops), and the extra values cost registers on the GPU as well.
//
// Most of those old values are never seen again: a temporary written and read under the same EXEC,
// then overwritten. The analysis here finds the writes whose skipped lanes nobody reads before they
// are overwritten; those are emitted unguarded, writing every lane. It is a backward liveness of the
// vector registers that knows which lanes a later read can see:
//
// - EXEC versions (forward). Every instruction that writes EXEC, and every join where the paths bring
//   different EXECs, starts a version of EXEC. The usual masking code nests: a version made by ANDing
//   EXEC (s_and_saveexec, s_and/s_andn2 of EXEC, v_cmpx) holds a subset of the lanes of the one before,
//   and moving a saved copy back (s_mov exec, s[n:n+1], s_or exec, exec, s[n:n+1]) returns to the saved
//   version. So at each point the analysis keeps a chain of versions, outermost first, each a subset of
//   the one before and the last one EXEC itself, and which SGPRs hold a copy of which version (or a
//   mask inside one: EXEC & x, compare results); copies travel through moves, swaps and spill lanes. A
//   version's name stands for its latest instance: making a version again drops the chain entries and
//   copies of the previous one. Whole-wave code (EXEC = -1) keeps the chain to return to.
// - Liveness (backward). Per vector register, the lanes later reads may see of its current value:
//   none (dead), those within version Z of the chain (a read under EXEC Z, or under a version inside
//   it), or any. A read outside its EXEC (lane reads, DPP, permutes, image sampling with derivatives
//   from neighbouring lanes, exports) sees any lane. A write under EXEC X whose register is then dead
//   or seen within X only may write every lane: the lanes outside X are never looked at again. Moving
//   back over a narrowing that made version X, "within X" becomes "within the version it narrowed".
//
// Instructions that keep part of their destination (16-bit halves, accumulators, SDWA preserving the
// other bits) read the destination as well. Anything not modelled exactly keeps its EXEC guards, which
// is always correct: only the writes the analysis marks change. Emission double-checks that a write
// the analysis treated as replacing its destination doesn't read it and that every destination
// register is written (see lane_write_replaces, lane_write_complete); translation starts over without
// the analysis if not.

#include <bit>
#include <stdlib.h>
#include <string.h>

#include "shader/translate_internal.h"

#define CHAIN_MAX 64

// Version names: the start of the program, every lane of the wave, instructions (FIRST_MADE + index)
// and joins (JOIN_VERSION | block). Compute waves start with every lane (in whole waves).
enum : u32 {
    NO_VERSION = 0,
    START_VERSION = 1,
    ALL_VERSION = 2,
    FIRST_MADE = 3,
    JOIN_VERSION = 0x80000000u,
};

// Liveness of a register's value: DEAD, ANY_LANE, or the version its lanes seen are within.
enum : u32 {
    DEAD = 0,
    ANY_LANE = 0xFFFFFFFFu,
};

struct ExecChain {
    u32 version[CHAIN_MAX]; // outermost first; the last is EXEC's own version
    u8 depth;
    u8 nonempty; // prefix proved to contain an active lane, even after restoring a saved EXEC
    bool all; // EXEC holds every lane (whole-wave code); `version` is the chain to go back to
};

// What an SGPR pair holds (one SGPR for wave32): a copy of a version's EXEC, or with HELD_INSIDE a mask
// inside it (EXEC & something, compare results, which are clear outside EXEC), or NO_VERSION.
enum : u32 {
    HELD_INSIDE = 0x40000000u,
};

// SGPRs parked in lanes of spill VGPRs (v_writelane/v_readlane at constant lanes) keep what they hold,
// in the first SPILL_HELD lanes used.
#define SPILL_HELD 256
#define HELD_SLOTS (128 + SPILL_HELD)

struct ExecState {
    ExecChain chain;
    u32 held[HELD_SLOTS]; // per SGPR, then per spill lane
};

static u32 held_version(u32 held) {
    return held & ~HELD_INSIDE;
}

static bool chain_has(const ExecChain& c, u32 v, u32* at = nullptr) {
    for (u32 i = 0; i < c.depth; i++)
        if (c.version[i] == v) {
            if (at)
                *at = i;
            return true;
        }
    return false;
}

static bool same_chain(const ExecChain& a, const ExecChain& b) {
    return a.depth == b.depth && a.all == b.all && a.nonempty == b.nonempty &&
           memcmp(a.version, b.version, a.depth * sizeof(u32)) == 0;
}

// The version EXEC is, for reads and writes: NO_VERSION in whole-wave code.
static u32 current(const ExecChain& c) {
    return c.all || c.depth == 0 ? NO_VERSION : c.version[c.depth - 1];
}

// Forgets the previous instance of `v`, about to be made again.
static void drop_version(ExecState& s, u32 v, u32 held_slots) {
    u32 at;
    if (chain_has(s.chain, v, &at)) {
        memmove(&s.chain.version[at], &s.chain.version[at + 1], (s.chain.depth - at - 1) * sizeof(u32));
        if (at < s.chain.nonempty)
            --s.chain.nonempty;
        s.chain.depth--;
    }
    for (u32 r = 0; r < held_slots; r++)
        if (s.held[r] != NO_VERSION && held_version(s.held[r]) == v)
            s.held[r] = NO_VERSION;
}

// EXEC becomes version `v`, a subset of the current one (in whole-wave code: of every lane).
static void narrow(ExecState& s, u32 v, u32 held_slots) {
    bool inside = !s.chain.all;
    drop_version(s, v, held_slots);
    if (!inside)
        s.chain.depth = s.chain.depth && s.chain.version[0] == ALL_VERSION ? 1 : 0;
    s.chain.all = false;
    if (s.chain.depth == CHAIN_MAX) {
        memmove(&s.chain.version[0], &s.chain.version[1], (CHAIN_MAX - 1) * sizeof(u32));
        if (s.chain.nonempty)
            --s.chain.nonempty;
        s.chain.depth--;
    }
    if (s.chain.nonempty > s.chain.depth)
        s.chain.nonempty = s.chain.depth;
    s.chain.version[s.chain.depth++] = v;
}

// EXEC becomes version `v`, related to none before (but inside every lane).
static void restart(ExecState& s, u32 v, u32 held_slots) {
    drop_version(s, v, held_slots);
    s.chain.all = false;
    s.chain.depth = s.chain.depth && s.chain.version[0] == ALL_VERSION ? 1 : 0;
    if (s.chain.nonempty > s.chain.depth)
        s.chain.nonempty = s.chain.depth;
    s.chain.version[s.chain.depth++] = v;
}

// EXEC goes back to version `v` of the chain.
static void return_to(ExecState& s, u32 at) {
    s.chain.depth = (u8)(at + 1);
    if (s.chain.nonempty > s.chain.depth)
        s.chain.nonempty = s.chain.depth;
    s.chain.all = false;
}

static bool is_exec_operand(const RdnaOperand& o) {
    return o.kind == OPND_SPECIAL && o.reg == SRC_EXEC_LO;
}

static bool is_minus_one(const RdnaOperand& o) {
    return o.kind == OPND_INLINE && o.reg == 193;
}

static bool is_mask_register(const RdnaOperand& o) {
    return o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg == SRC_VCC_LO);
}

static u32 held_of(const Translator& t, const ExecState& s, const RdnaOperand& o) {
    if (!is_mask_register(o))
        return NO_VERSION;
    u32 reg = o.reg & 127;
    u32 v = s.held[reg];
    if (!t.wave32 && (reg + 1 >= 128 || s.held[reg + 1] != v))
        return NO_VERSION;
    return v;
}

static void set_held(const Translator& t, ExecState& s, const RdnaOperand& o, u32 v) {
    if (!is_mask_register(o))
        return;
    u32 reg = o.reg & 127;
    s.held[reg] = v;
    if (!t.wave32 && reg + 1 < 128)
        s.held[reg + 1] = v;
}

static bool writes_exec_register(const RdnaInst& in) {
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& o = in.dst[d];
        if (o.kind == OPND_SPECIAL && (o.reg == SRC_EXEC_LO || o.reg == SRC_EXEC_HI))
            return true;
    }
    return false;
}

static bool is_cmpx(const RdnaInst& in) {
    return rdna_op_encoding(in.op) == ENC_VOPC && strstr(rdna_op_name(in.op), "_cmpx_") != nullptr;
}

static bool is_saveexec(RdnaOp op) {
    return (op >= OP_S_AND_SAVEEXEC_B64 && op <= OP_S_XNOR_SAVEEXEC_B64) ||
           (op >= OP_S_ANDN1_SAVEEXEC_B64 && op <= OP_S_ANDN2_WREXEC_B64) ||
           (op >= OP_S_AND_SAVEEXEC_B32 && op <= OP_S_ANDN2_WREXEC_B32);
}

// The masking forms of this wave size: 64-bit operations for wave64, 32-bit ones for wave32.
static bool mask_op(const Translator& t, RdnaOp op, RdnaOp op64, RdnaOp op32) {
    return op == (t.wave32 ? op32 : op64);
}

static u32 inside(u32 held) {
    return held == NO_VERSION ? NO_VERSION : held | HELD_INSIDE;
}

// What a masking instruction of this wave size leaves in its scalar destination (see held_of), from the
// state before it.
static u32 result_held(const Translator& t, const ExecState& s, const RdnaInst& in, u32 cur) {
    const RdnaOperand& a = in.src[0];
    const RdnaOperand& b = in.src[1];
    if (mask_op(t, in.op, OP_S_AND_SAVEEXEC_B64, OP_S_AND_SAVEEXEC_B32) ||
        mask_op(t, in.op, OP_S_OR_SAVEEXEC_B64, OP_S_OR_SAVEEXEC_B32))
        return cur;
    if (mask_op(t, in.op, OP_S_AND_B64, OP_S_AND_B32)) {
        if (is_exec_operand(a) || is_exec_operand(b))
            return inside(cur);
        u32 v = held_of(t, s, a);
        return inside(v != NO_VERSION ? v : held_of(t, s, b));
    }
    if (mask_op(t, in.op, OP_S_ANDN2_B64, OP_S_ANDN2_B32))
        return is_exec_operand(a) ? inside(cur) : inside(held_of(t, s, a));
    // Compares write the running lanes' results and clear the others.
    if (rdna_op_encoding(in.op) == ENC_VOPC && !is_cmpx(in))
        return inside(cur);
    return NO_VERSION;
}

// Moves copy what each source dword holds, whatever their width (masks of wave64 are register pairs,
// spilled and reloaded in pieces; EXEC's dwords hold its version). Returns whether `in` is such a move.
static bool copy_held(const Translator& t, ExecState& s, const RdnaInst& in, u32 cur) {
    if ((in.op != OP_S_MOV_B32 && in.op != OP_S_MOV_B64) || !is_mask_register(in.dst[0]))
        return false;
    const RdnaOperand& src = in.src[0];
    u32 dwords = in.op == OP_S_MOV_B64 ? 2 : 1;
    u32 copied[2] = {NO_VERSION, NO_VERSION};
    for (u32 k = 0; k < dwords; k++) {
        u32 reg = (src.reg + k) & 127;
        if (src.kind == OPND_SPECIAL && (reg == SRC_EXEC_LO || reg == SRC_EXEC_HI))
            copied[k] = reg == SRC_EXEC_LO || !t.wave32 ? cur : NO_VERSION;
        else if (is_mask_register(src) || (src.kind == OPND_SPECIAL && reg == SRC_VCC_HI))
            copied[k] = s.held[reg];
    }
    for (u32 k = 0; k < dwords; k++)
        s.held[(in.dst[0].reg + k) & 127] = copied[k];
    return true;
}

static u32 count_bits(u64 v) {
    u32 n = 0;
    for (; v; v &= v - 1)
        n++;
    return n;
}

// The held slot of the spill VGPR lane a v_writelane/v_readlane (instruction `at`) parks an SGPR in or
// reloads one from, or ~0u.
static u32 spill_held_slot(const Translator& t, const RdnaInst& in, u32 at) {
    u32 slot, lane;
    if (!spill_access(t, in, at, &slot, &lane))
        return ~0u;
    u32 index = count_bits(t.spill_lanes[slot] & ((1ull << lane) - 1));
    for (u32 k = 0; k < slot; k++)
        index += count_bits(t.spill_lanes[k]);
    return index < SPILL_HELD ? 128 + index : ~0u;
}

static u32 active_held_slots(const Translator& t) {
    u32 spill = 0;
    for (u32 k = 0; k < t.spill_vgpr_count; k++)
        spill += count_bits(t.spill_lanes[k]);
    return 128u + (spill < SPILL_HELD ? spill : SPILL_HELD);
}

// EXEC becomes what `held` says: a version of the chain again, or a mask inside one. False if it names
// none of the chain.
static bool set_exec_from(ExecState& s, u32 held, u32 made, u32 held_slots) {
    u32 at;
    if (held == NO_VERSION || !chain_has(s.chain, held_version(held), &at))
        return false;
    return_to(s, at);
    if (held & HELD_INSIDE)
        narrow(s, made, held_slots);
    return true;
}

// Moves the EXEC state over one instruction (which is instruction `index`).
static void exec_transfer(const Translator& t, ExecState& s, const RdnaInst& in, u32 index, u32 held_slots) {
    u32 made = FIRST_MADE + index;
    u32 cur = current(s.chain);
    // A call: nothing is known about what it leaves.
    if (in.op == OP_S_SWAPPC_B64 || in.op == OP_S_CALL_B64) {
        for (u32 r = 0; r < held_slots; r++)
            s.held[r] = NO_VERSION;
        restart(s, made, held_slots);
        return;
    }
    // What EXEC's sources hold, before the destinations are written.
    const RdnaOperand& a = in.src[0];
    const RdnaOperand& b = in.src[1];
    u32 held_a = in.num_src > 0 ? held_of(t, s, a) : NO_VERSION;
    u32 held_b = in.num_src > 1 ? held_of(t, s, b) : NO_VERSION;
    u32 result = result_held(t, s, in, cur);
    bool exec_dst = writes_exec_register(in);
    u32 swap_a, swap_b, swap_width;
    if (!exec_dst && copy_held(t, s, in, cur))
        return;
    if (in.op == OP_V_WRITELANE_B32 || in.op == OP_V_READLANE_B32) {
        // Spills and reloads of SGPRs keep what they hold.
        u32 slot = spill_held_slot(t, in, index);
        if (in.op == OP_V_WRITELANE_B32) {
            if (slot != ~0u)
                s.held[slot] = is_mask_register(a) ? s.held[a.reg & 127] : NO_VERSION;
            return;
        }
        if (is_mask_register(in.dst[0]) && !exec_dst) {
            s.held[in.dst[0].reg & 127] = slot != ~0u ? s.held[slot] : NO_VERSION;
            return;
        }
    }
    if (xor_swap_registers(t, index, &swap_a, &swap_b, &swap_width)) {
        // One XOR of a swap exchanges the registers (the other two leave them alone).
        for (u32 k = 0; k < swap_width; k++) {
            u32 held = s.held[(swap_a + k) & 127];
            s.held[(swap_a + k) & 127] = s.held[(swap_b + k) & 127];
            s.held[(swap_b + k) & 127] = held;
        }
        return;
    }
    if (t.xor_swap_role && t.xor_swap_role[index] == SWAP_STEP)
        return;
    // Destination SGPRs lose what they held (the decoder names implicit VCC writes as destinations).
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& o = in.dst[d];
        if (o.kind != OPND_SGPR && !(o.kind == OPND_SPECIAL && o.reg < 128))
            continue;
        u32 count = t.wave32 && writes_lane_mask(in, d) ? 1u : o.count ? o.count : 1u;
        for (u32 k = 0; k < count; k++)
            s.held[(o.reg + k) & 127] = NO_VERSION;
    }
    if (result != NO_VERSION && !exec_dst)
        set_held(t, s, in.dst[0], result);
    if (!exec_dst && !is_saveexec(in.op) && !is_cmpx(in))
        return;

    // A whole EXEC write of this wave size, or anything else (a dword of a wave64 EXEC, other forms).
    const RdnaOperand& d = in.dst[0];
    bool whole =
        is_saveexec(in.op) || is_cmpx(in) || (is_exec_operand(d) && (t.wave32 ? d.count <= 1 : d.count == 2));
    bool exec_a = is_exec_operand(a), exec_b = in.num_src > 1 && is_exec_operand(b);
    if (!whole) {
        restart(s, made, held_slots);
    } else if (mask_op(t, in.op, OP_S_AND_SAVEEXEC_B64, OP_S_AND_SAVEEXEC_B32) || is_cmpx(in) ||
               mask_op(t, in.op, OP_S_ANDN1_WREXEC_B64, OP_S_ANDN1_WREXEC_B32)) {
        narrow(s, made, held_slots); // EXEC & source, EXEC & ~source
    } else if (mask_op(t, in.op, OP_S_ANDN2_WREXEC_B64, OP_S_ANDN2_WREXEC_B32)) {
        if (!set_exec_from(s, inside(held_a), made, held_slots)) // source & ~EXEC
            restart(s, made, held_slots);
    } else if (mask_op(t, in.op, OP_S_OR_SAVEEXEC_B64, OP_S_OR_SAVEEXEC_B32) && is_minus_one(a)) {
        s.chain.all = true;
    } else if (mask_op(t, in.op, OP_S_MOV_B64, OP_S_MOV_B32)) {
        if (is_minus_one(a))
            s.chain.all = true;
        else if (!set_exec_from(s, held_a, made, held_slots))
            restart(s, made, held_slots);
    } else if (mask_op(t, in.op, OP_S_OR_B64, OP_S_OR_B32) && (exec_a || exec_b)) {
        // EXEC | (a mask inside a version EXEC is inside of) is inside that version; | a copy is it.
        if (!s.chain.all && !set_exec_from(s, exec_a ? held_b : held_a, made, held_slots))
            restart(s, made, held_slots);
    } else if (mask_op(t, in.op, OP_S_AND_B64, OP_S_AND_B32)) {
        if (exec_a || exec_b)
            narrow(s, made, held_slots);
        else if (!set_exec_from(s, inside(held_a != NO_VERSION ? held_a : held_b), made, held_slots))
            restart(s, made, held_slots);
    } else if (mask_op(t, in.op, OP_S_ANDN2_B64, OP_S_ANDN2_B32)) {
        // EXEC & ~x is inside EXEC; saved & ~EXEC is inside the saved version (the other side of an if).
        if (exec_a)
            narrow(s, made, held_slots);
        else if (!set_exec_from(s, inside(held_a), made, held_slots))
            restart(s, made, held_slots);
    } else if (mask_op(t, in.op, OP_S_WQM_B64, OP_S_WQM_B32) && exec_a &&
               (s.chain.all || cur == ALL_VERSION)) {
        // Every lane is already active, so whole-quad mode leaves EXEC unchanged.
    } else if (mask_op(t, in.op, OP_S_WQM_B64, OP_S_WQM_B32) && !exec_a) {
        // A saved mask's whole quads: every lane for a copy of every lane, else a version the mask is inside.
        if (held_a != ALL_VERSION || !set_exec_from(s, held_a, made, held_slots)) {
            restart(s, made, held_slots);
            set_held(t, s, a, inside(made));
        }
    } else {
        restart(s, made, held_slots);
    }
    // WREXEC writes the new EXEC to its destination as well.
    if ((mask_op(t, in.op, OP_S_ANDN1_WREXEC_B64, OP_S_ANDN1_WREXEC_B32) ||
         mask_op(t, in.op, OP_S_ANDN2_WREXEC_B64, OP_S_ANDN2_WREXEC_B32)) &&
        current(s.chain) != NO_VERSION)
        set_held(t, s, d, current(s.chain));
}

// What an SGPR holding `held` on a path with chain `own` holds as far as the joined chain `joined_chain`
// can tell: the same, or a mask inside the innermost version of the joined chain that holds it (the
// join's own version is a new instance: the path's one is a different mask).
static u32 held_after_join(const ExecChain& own, const ExecChain& joined_chain, u32 held, u32 joined) {
    if (held == NO_VERSION)
        return NO_VERSION;
    u32 v = held_version(held), at;
    if (v != joined && chain_has(joined_chain, v))
        return held;
    if (!chain_has(own, v, &at))
        return NO_VERSION;
    while (at-- > 0)
        if (own.version[at] != joined && chain_has(joined_chain, own.version[at]))
            return own.version[at] | HELD_INSIDE;
    return NO_VERSION;
}

// What an SGPR holds after a join: the same on both paths, or a mask inside the outer of the versions
// each path's value is inside of.
static u32 merged_held(const ExecChain& c, const ExecChain& own_a, u32 a, const ExecChain& own_b, u32 b,
                       u32 joined) {
    a = held_after_join(own_a, c, a, joined);
    b = held_after_join(own_b, c, b, joined);
    if (a == NO_VERSION || b == NO_VERSION)
        return NO_VERSION;
    if (a == b)
        return a;
    u32 at_a, at_b;
    chain_has(c, held_version(a), &at_a);
    chain_has(c, held_version(b), &at_b);
    return (at_a < at_b ? held_version(a) : held_version(b)) | HELD_INSIDE;
}

// Joins the EXEC state of another path into a block's entry state. Returns whether it changed.
static bool exec_merge(ExecState& into, const ExecState& from, u32 block, u32 held_slots) {
    ExecState old = into;
    u32 joined = JOIN_VERSION | block;
    bool same_exec = into.chain.all == from.chain.all && current(into.chain) == current(from.chain) &&
                     (into.chain.all || current(into.chain) != NO_VERSION);
    if (same_exec && !into.chain.all) {
        // The same version on both paths: it stays, inside the versions both chains share.
        u32 top = current(into.chain);
        u32 n = 0;
        while (n + 1 < into.chain.depth && n + 1 < from.chain.depth &&
               into.chain.version[n] == from.chain.version[n])
            n++;
        into.chain.version[n] = top;
        into.chain.depth = (u8)(n + 1);
    } else if (same_exec) {
        u32 n = 0;
        while (n < into.chain.depth && n < from.chain.depth && into.chain.version[n] == from.chain.version[n])
            n++;
        into.chain.depth = (u8)n;
    } else if (into.chain.all || from.chain.all) {
        // Every lane on one path, some on the other: a version of its own, inside every lane only.
        bool both_all = into.chain.depth && into.chain.version[0] == ALL_VERSION && from.chain.depth &&
                        from.chain.version[0] == ALL_VERSION;
        into.chain.all = false;
        into.chain.depth = 0;
        if (both_all)
            into.chain.version[into.chain.depth++] = ALL_VERSION;
        into.chain.version[into.chain.depth++] = joined;
    } else {
        // Different versions: one of the join's own, inside what both chains share (its previous
        // instance, which a loop may bring around, ends the shared part).
        u32 into_depth = into.chain.depth;
        if (into_depth && into.chain.version[into_depth - 1] == joined)
            into_depth--;
        u32 n = 0;
        while (n < into_depth && n < from.chain.depth && n + 1 < CHAIN_MAX &&
               into.chain.version[n] == from.chain.version[n] && from.chain.version[n] != joined)
            n++;
        into.chain.version[n] = joined;
        into.chain.depth = (u8)(n + 1);
    }
    // Only the shared prefix retains proofs about saved versions. The
    // incoming edges establish whether the new current version is nonempty.
    into.chain.nonempty = 0;
    while (into.chain.nonempty < into.chain.depth) {
        u32 i = into.chain.nonempty;
        if (i >= old.chain.nonempty || i >= from.chain.nonempty ||
            old.chain.version[i] != into.chain.version[i] || from.chain.version[i] != into.chain.version[i])
            break;
        ++into.chain.nonempty;
    }
    for (u32 r = 0; r < held_slots; r++)
        into.held[r] = merged_held(into.chain, old.chain, into.held[r], from.chain, from.held[r], joined);
    return !same_chain(old.chain, into.chain) || memcmp(old.held, into.held, held_slots * sizeof(u32)) != 0;
}

// --- what instructions read and write ----------------------------------------------------------------

// How an instruction writes its vector destination.
enum VectorWrite : u8 {
    WRITE_NONE,    // no vector destination
    WRITE_REPLACE, // every bit of the destination registers, in the lanes running
    WRITE_KEEP,    // part of the bits (or reads the destination): the old value is read too
    WRITE_OTHER,   // anything else: not modelled as a write, the destination counts as read
};

static bool is_vector_alu(const RdnaInst& in) {
    RdnaEncoding base = rdna_op_encoding(in.op);
    return base == ENC_VOP1 || base == ENC_VOP2 || base == ENC_VOP3 || base == ENC_VOP3P;
}

// Memory loads that write every destination register outright: not 16-bit halves (d16), packed image
// loads, loads with a status register (TFE/LWE) or into LDS.
static bool loads_whole_destination(const RdnaInst& in) {
    const char* name = rdna_op_name(in.op);
    if (strstr(name, "d16") || strstr(name, "pck") || in.mem.tfe || in.mem.lwe || in.mem.lds)
        return false;
    switch (rdna_op_encoding(in.op)) {
    case ENC_DS:
        return strncmp(name, "ds_read", 7) == 0;
    case ENC_MUBUF:
    case ENC_MTBUF:
    case ENC_FLAT:
    case ENC_GLOBAL:
        return strstr(name, "_load_") != nullptr;
    case ENC_MIMG:
        return !in.mem.d16 && strncmp(name, "image_store", 11) != 0 && strncmp(name, "image_atomic", 12) != 0;
    default:
        return false;
    }
}

// How an instruction writes its vector destination, whatever register it is.
static VectorWrite destination_write(const RdnaInst& in) {
    const RdnaOperand& d = in.dst[0];
    if (d.kind != OPND_VGPR)
        return WRITE_NONE;
    if (!is_vector_alu(in))
        return loads_whole_destination(in) ? WRITE_REPLACE : WRITE_OTHER;
    if (in.has_dpp)
        return WRITE_OTHER;
    switch (in.op) {
    case OP_V_WRITELANE_B32:
    case OP_V_SWAP_B32:
    case OP_V_SWAPREL_B32:
    case OP_V_PERMLANE16_B32:
    case OP_V_PERMLANEX16_B32:
    case OP_V_MOVRELD_B32:
    case OP_V_MOVRELS_B32:
    case OP_V_MOVRELSD_B32:
    case OP_V_MOVRELSD_2_B32:
    case OP_V_INTERP_P1LL_F16:
    case OP_V_INTERP_P1LV_F16:
    case OP_V_INTERP_P2_F16:
        return WRITE_OTHER;
    default:
        break;
    }
    if (in.enc == ENC_VOP3 && (in.op_sel & 8))
        return WRITE_KEEP;
    if (in.has_sdwa && in.sdwa.dst_sel != SDWA_DWORD && in.sdwa.dst_unused == 2)
        return WRITE_KEEP;
    // 32-bit full-overwrite ops whose names contain "mix" or "16" (never read the old destination).
    switch (in.op) {
    case OP_V_FMA_MIX_F32:
    case OP_V_CVT_F32_F16:
    case OP_V_PACK_B32_F16:
    case OP_V_PK_FMA_F16:
    case OP_V_PK_ADD_F16:
    case OP_V_PK_MUL_F16:
    case OP_V_PK_MIN_F16:
    case OP_V_PK_MAX_F16:
        return WRITE_REPLACE;
    default:
        break;
    }
    // Accumulators, 16-bit results (half writes, keeping the other half) and mixed precision FMAs.
    const char* name = rdna_op_name(in.op);
    if (strstr(name, "mac") || strstr(name, "mix") || strstr(name, "16"))
        return WRITE_KEEP;
    return WRITE_REPLACE;
}

static VectorWrite vector_write(const Translator& t, const RdnaInst& in) {
    if (in.dst[0].kind == OPND_VGPR && t.spill_slot[in.dst[0].reg & 255] != 0xFF)
        return WRITE_OTHER;
    return destination_write(in);
}

// Reads that may see other lanes than the reader's own, or lanes outside EXEC: DPP, lane reads and
// permutes, exports, and image sampling and LOD queries with an implicit LOD (derivatives come from
// the neighbouring lanes).
static bool reads_any_lane(const Translator& t, const RdnaInst& in) {
    if (in.has_dpp || in.enc == ENC_EXP)
        return true;
    switch (in.op) {
    case OP_V_READLANE_B32:
    case OP_V_PERMLANE16_B32:
    case OP_V_PERMLANEX16_B32:
    case OP_DS_SWIZZLE_B32:
    case OP_DS_PERMUTE_B32:
    case OP_DS_BPERMUTE_B32:
        return true;
    default:
        break;
    }
    return rdna_op_encoding(in.op) == ENC_MIMG && image_reads_neighbours(t, in.op);
}

// Calls: code the analysis doesn't see, which may read any register.
static bool leaves_the_program(const RdnaInst& in) {
    return in.op == OP_S_SWAPPC_B64 || in.op == OP_S_CALL_B64;
}

static bool changes_exec(const RdnaInst& in) {
    return writes_exec_register(in) || is_saveexec(in.op) || is_cmpx(in) || leaves_the_program(in);
}

template <typename Mark> static void mark_range(const Mark& mark, u32 first, u32 count) {
    for (u32 k = 0; k < count; k++)
        mark((first + k) & 255);
}

// The vector registers an instruction reads (destinations counted where vector_write says so).
template <typename Mark> static void vector_reads(const RdnaInst& in, VectorWrite write, const Mark& mark) {
    if (in.enc == ENC_EXP) {
        if (in.exp.compressed) {
            if (in.exp.enable & 3u)
                mark(in.src[0].reg & 255);
            if (in.exp.enable & 0xCu)
                mark(in.src[1].reg & 255);
        } else {
            for (u32 j = 0; j < 4; j++)
                if (in.exp.enable & (1u << j))
                    mark(in.src[j].reg & 255);
        }
        return;
    }
    for (u32 j = 0; j < in.num_src; j++)
        if (in.src[j].kind == OPND_VGPR)
            mark_range(mark, in.src[j].reg, in.src[j].count ? in.src[j].count : 1u);
    if (rdna_op_encoding(in.op) == ENC_MIMG) {
        if (in.mem.nsa_count)
            for (u32 k = 0; k < in.mem.nsa_count && k < sizeof(in.mem.nsa_addr); k++)
                mark(in.mem.nsa_addr[k]);
        else if (in.src[0].kind == OPND_VGPR)
            mark_range(mark, in.src[0].reg, rdna_image_address_count(in.op, in.mem.dim));
    }
    // Stores name their data as the destination; partial writes keep part of it.
    if (in.dst[0].kind == OPND_VGPR && (write == WRITE_KEEP || write == WRITE_OTHER))
        mark_range(mark, in.dst[0].reg, in.dst[0].count ? in.dst[0].count : 1u);
    if (in.dst[1].kind == OPND_VGPR)
        mark_range(mark, in.dst[1].reg, in.dst[1].count ? in.dst[1].count : 1u);
}

void vector_registers_read(const RdnaInst& in, u8* regs) {
    vector_reads(in, destination_write(in), [&](u32 r) { regs[r] = 1; });
}

// --- the analysis ------------------------------------------------------------------------------------

struct LaneAnalysis {
    u32* pred_first; // per block (and one more): where its predecessors start in `preds`
    u32* preds;
    ExecState* exit; // per block: EXEC state where it ends
    ExecState* entry; // per block: EXEC state where it starts
    bool* reached;     // per block
    ExecChain* chains; // snapshots of the chain
    u32 chain_count;
    u32* chain_before; // per instruction: its snapshots before and after it
    u32* chain_after;
    u32 (*live)[256]; // per block: liveness where it starts
    u32 vgpr_limit;   // 1 + highest VGPR index referenced (<= 256)
};

// What ray tracing programs keep of the analysis (see exec_nesting_inside).
struct ExecNesting {
    LaneAnalysis a;
};

// Two liveness values at a point with chain `c`: the wider.
static u32 live_join(u32 a, u32 b, const ExecChain& c) {
    if (a == DEAD || a == b)
        return b;
    if (b == DEAD)
        return a;
    if (a == ANY_LANE || b == ANY_LANE)
        return ANY_LANE;
    u32 ia, ib;
    if (!chain_has(c, a, &ia) || !chain_has(c, b, &ib))
        return ANY_LANE;
    return ia < ib ? a : b;
}

// A liveness value at the start of block `next`, seen at the end of a block whose chain is `c`: the
// join's own version is the EXEC this path brings.
static u32 live_on_edge(u32 v, u32 next, const ExecChain& c) {
    if (v == DEAD || v == ANY_LANE)
        return v;
    if (v == (JOIN_VERSION | next))
        return current(c) == NO_VERSION ? ANY_LANE : current(c);
    return chain_has(c, v) ? v : ANY_LANE;
}

// What the derivatives of samples under chain `c` see, the lanes of EXEC's quads: lanes within the innermost
// version of whole quads (made by s_wqm) that EXEC is inside of.
static u32 whole_quads(const Translator& t, const ExecChain& c) {
    for (u32 k = c.all ? 0 : c.depth; k-- > 0;) {
        u32 v = c.version[k];
        if (v >= FIRST_MADE && v < JOIN_VERSION &&
            mask_op(t, t.program.insts[v - FIRST_MADE].op, OP_S_WQM_B64, OP_S_WQM_B32))
            return v;
    }
    return ANY_LANE;
}

// Moves liveness `live` backward over instruction `i`. With `decide`, records whether its vector write
// may write every lane.
static void live_transfer(Translator& t, const LaneAnalysis& a, u32 i, u32* live, bool decide) {
    const RdnaInst& in = t.program.insts[i];
    const ExecChain& before = a.chains[a.chain_before[i]];
    const ExecChain& after = a.chains[a.chain_after[i]];
    const u32 limit = a.vgpr_limit;
    if (leaves_the_program(in)) {
        for (u32 r = 0; r < limit; r++)
            live[r] = ANY_LANE;
        return;
    }
    if (changes_exec(in)) {
        u32 made = FIRST_MADE + i;
        // Every register in this transfer sees the same chains. Resolve the
        // newly made version once, and reuse the last carried-version lookup.
        bool narrowed = !after.all && after.depth >= 2 && after.version[after.depth - 1] == made;
        u32 parent = narrowed ? after.version[after.depth - 2] : NO_VERSION;
        u32 widened = narrowed && chain_has(before, parent) ? parent : ANY_LANE;
        u32 last = NO_VERSION;
        bool retained = false;
        for (u32 r = 0; r < limit; r++) {
            u32 v = live[r];
            if (v == DEAD || v == ANY_LANE)
                continue;
            if (v == made) {
                live[r] = widened;
            } else {
                if (last != v) {
                    last = v;
                    retained = chain_has(before, v);
                }
                if (!retained)
                    live[r] = ANY_LANE;
            }
        }
    }
    u32 cur = current(before);
    VectorWrite write = vector_write(t, in);
    if (write == WRITE_REPLACE || write == WRITE_KEEP) {
        const RdnaOperand& d = in.dst[0];
        u32 count = d.count ? d.count : 1u;
        bool every_lane = true;
        for (u32 k = 0; k < count; k++) {
            u32 r = (d.reg + k) & 255;
            bool unseen = before.all || cur == ALL_VERSION || live[r] == DEAD || live[r] == cur;
            every_lane = every_lane && unseen;
            // Its lanes outside EXEC are never seen again: the old value is dead, written there or not.
            if (unseen)
                live[r] = DEAD;
        }
        if (decide)
            t.lane_write[i] = every_lane ? 1 : 0;
    }
    u64 reads[4] = {};
    vector_reads(in, write, [&](u32 r) { reads[r / 64] |= 1ull << (r % 64); });
    if (!(reads[0] | reads[1] | reads[2] | reads[3]))
        return;
    u32 seen = cur;
    // With empty EXEC, readfirstlane observes the previous lane zero, even
    // on a backedge. A nonempty wave reads only within the current version.
    bool fallback = in.op == OP_V_READFIRSTLANE_B32 && t.info->stage == SHADER_COMPUTE &&
                    before.nonempty < before.depth;
    if (reads_any_lane(t, in) || cur == NO_VERSION || fallback)
        // shortcut: true of every program, but it changes most pixel shaders, which then compile again on
        // every PC; drop the check along with another change that does.
        seen = t.info->gfx7 && rdna_op_encoding(in.op) == ENC_MIMG ? whole_quads(t, before) : ANY_LANE;
    for (u32 w = 0; w < 4; ++w)
        for (u64 set = reads[w]; set; set &= set - 1) {
            u32 r = w * 64 + (u32)std::countr_zero(set);
            live[r] = live_join(live[r], seen, before);
        }
}

static u32 add_chain(LaneAnalysis& a, const ExecChain& c) {
    if (a.chain_count && same_chain(a.chains[a.chain_count - 1], c))
        return a.chain_count - 1;
    a.chains[a.chain_count] = c;
    return a.chain_count++;
}

static bool same_state(const ExecState& a, const ExecState& b, u32 held_slots) {
    return same_chain(a.chain, b.chain) && memcmp(a.held, b.held, held_slots * sizeof(u32)) == 0;
}

// EXEC states where blocks start: recomputed each round from what the paths into each block bring now
// (keeping earlier rounds' states would mix in the versions of loop iterations before the join's own
// version was known). Blocks are visited in reverse postorder; when a loop header first acquires its
// JOIN_VERSION, the blocks strictly inside its natural loop are marked unreached so inner loops don't
// intersect with stale pre-join backedges. False if it doesn't settle.
static bool forward(const Translator& t, LaneAnalysis& a) {
    const Program& p = t.program;
    u32 held_slots = active_held_slots(t);
    ExecState start = {};
    // Pixel shaders start with helper lanes off (not whole waves), even though wave_threads is 0.
    bool whole_waves = (t.exact && t.info->stage != SHADER_PIXEL &&
                        t.wave_threads % (t.wave32 ? 32u : 64u) == 0) ||
                       t.info->stage == SHADER_VERTEX;
    start.chain.version[0] = whole_waves ? ALL_VERSION : START_VERSION;
    start.chain.depth = 1;
    start.chain.nonempty = whole_waves;
    ExecState* s = (ExecState*)malloc(sizeof(ExecState) * 2);
    u32* rpo = (u32*)malloc(p.block_count * sizeof(u32));
    u32* rpo_pos = (u32*)malloc(p.block_count * sizeof(u32));
    u32* stk = (u32*)malloc(p.block_count * sizeof(u32)); // DFS stack, then loop-body reset stack
    u8* dfs_ci = (u8*)malloc(p.block_count);
    u8* flags = (u8*)calloc(p.block_count, 1); // DFS visited, then loop-header reset_done
    u32* body_mark = (u32*)calloc(p.block_count, sizeof(u32));
    auto cleanup = [&]() {
        free(s);
        free(rpo);
        free(rpo_pos);
        free(stk);
        free(dfs_ci);
        free(flags);
        free(body_mark);
    };
    if (!s || !rpo || !rpo_pos || !stk || !dfs_ci || !flags || !body_mark) {
        cleanup();
        return false;
    }
    // Iterative DFS to build reverse postorder of blocks reachable from block 0.
    for (u32 b = 0; b < p.block_count; b++)
        rpo_pos[b] = ~0u;
    u32 rpo_count = 0;
    if (p.block_count > 0) {
        u32 sp = 0;
        flags[0] = 1;
        stk[sp] = 0;
        dfs_ci[sp] = 0;
        sp++;
        while (sp > 0) {
            u32 b = stk[sp - 1];
            u8 ci = dfs_ci[sp - 1];
            if (ci < 2) {
                dfs_ci[sp - 1] = (u8)(ci + 1);
                s32 n = p.blocks[b].next[ci];
                if (n >= 0 && !flags[n]) {
                    flags[n] = 1;
                    stk[sp] = (u32)n;
                    dfs_ci[sp] = 0;
                    sp++;
                }
            } else {
                sp--;
                rpo[rpo_count++] = b;
            }
        }
        for (u32 i = 0; i < rpo_count / 2; i++) {
            u32 tmp = rpo[i];
            rpo[i] = rpo[rpo_count - 1 - i];
            rpo[rpo_count - 1 - i] = tmp;
        }
        for (u32 i = 0; i < rpo_count; i++)
            rpo_pos[rpo[i]] = i;
        memset(flags, 0, p.block_count);
    }
    ExecState& in = s[0];
    ExecState& state = s[1];
    u32 mark_id = 0;
    bool settled = false;
    for (u32 round = 0; round < 100 && !settled; round++) {
        settled = true;
        for (u32 oi = 0; oi < rpo_count; oi++) {
            u32 b = rpo[oi];
            bool any = b == 0;
            bool active = b != 0 && t.info->stage == SHADER_COMPUTE;
            if (any)
                in = start;
            for (u32 k = a.pred_first[b]; k < a.pred_first[b + 1]; k++) {
                u32 from = a.preds[k];
                if (!a.reached[from])
                    continue;
                if (active) {
                    const ExecChain& c = a.exit[from].chain;
                    const Block& pred = p.blocks[from];
                    RdnaOp last = p.insts[pred.end - 1].op;
                    bool tested = pred.next[0] != pred.next[1] &&
                                  ((last == OP_S_CBRANCH_EXECZ && pred.next[1] == (s32)b) ||
                                   (last == OP_S_CBRANCH_EXECNZ && pred.next[0] == (s32)b));
                    // At a capped latch the normal exit can be forced even
                    // when the guest branch would have taken the backedge.
                    if (tested)
                        for (s32 n : pred.next)
                            if (n >= 0 && rpo_pos[n] <= rpo_pos[from])
                                tested = false;
                    active = tested || c.all || (c.depth && c.nonempty == c.depth);
                }
                if (!any)
                    in = a.exit[from];
                else
                    exec_merge(in, a.exit[from], b, held_slots);
                any = true;
            }
            if (any && active && !in.chain.all)
                in.chain.nonempty = in.chain.depth;
            if (!any || (a.reached[b] && same_state(in, a.entry[b], held_slots)))
                continue;
            bool was_reached = a.reached[b];
            bool had_join = was_reached && current(a.entry[b].chain) == (JOIN_VERSION | b);
            bool has_join = current(in.chain) == (JOIN_VERSION | b);
            a.entry[b] = in;
            a.reached[b] = true;
            settled = false;
            state = in;
            for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++)
                exec_transfer(t, state, p.insts[i], i, held_slots);
            a.exit[b] = state;
            if (was_reached && has_join && !had_join && !flags[b]) {
                u32 bsp = 0;
                bool has_back = false;
                mark_id++;
                for (u32 k = a.pred_first[b]; k < a.pred_first[b + 1]; k++) {
                    u32 pred = a.preds[k];
                    if (rpo_pos[pred] != ~0u && rpo_pos[pred] >= oi) {
                        has_back = true;
                        if (pred != b && body_mark[pred] != mark_id) {
                            body_mark[pred] = mark_id;
                            stk[bsp++] = pred;
                        }
                    }
                }
                if (has_back) {
                    flags[b] = 1;
                    while (bsp > 0) {
                        u32 u = stk[--bsp];
                        a.reached[u] = false;
                        for (u32 k = a.pred_first[u]; k < a.pred_first[u + 1]; k++) {
                            u32 pu = a.preds[k];
                            if (pu != b && rpo_pos[pu] != ~0u && rpo_pos[pu] > oi &&
                                body_mark[pu] != mark_id) {
                                body_mark[pu] = mark_id;
                                stk[bsp++] = pu;
                            }
                        }
                    }
                }
            }
        }
    }
    if (!settled) {
        cleanup();
        return false;
    }
    // Snapshots of the chain around every instruction.
    for (u32 b = 0; b < p.block_count; b++) {
        if (!a.reached[b])
            continue;
        state = a.entry[b];
        u32 at = add_chain(a, state.chain);
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            a.chain_before[i] = at;
            exec_transfer(t, state, p.insts[i], i, held_slots);
            if (changes_exec(p.insts[i]))
                at = add_chain(a, state.chain);
            a.chain_after[i] = at;
        }
    }
    cleanup();
    return true;
}

// Liveness where block `b` ends: what its successors need, or nothing after the program's end.
static void live_out(const Translator& t, const LaneAnalysis& a, u32 b, u32* live) {
    const Program& p = t.program;
    const Block& blk = p.blocks[b];
    const ExecChain& c = a.chains[a.chain_after[blk.end - 1]];
    const u32 limit = a.vgpr_limit;
    s32 n0 = blk.next[0], n1 = blk.next[1];
    bool r0 = n0 >= 0 && a.reached[n0];
    bool r1 = n1 >= 0 && a.reached[n1] && n1 != n0;
    if (r0 && !r1) {
        const u32* src = a.live[n0];
        for (u32 r = 0; r < limit; r++)
            live[r] = live_on_edge(src[r], (u32)n0, c);
        return;
    }
    if (r1 && !r0) {
        const u32* src = a.live[n1];
        for (u32 r = 0; r < limit; r++)
            live[r] = live_on_edge(src[r], (u32)n1, c);
        return;
    }
    if (r0 && r1) {
        const u32* s0 = a.live[n0];
        const u32* s1 = a.live[n1];
        for (u32 r = 0; r < limit; r++) {
            u32 v = live_on_edge(s0[r], (u32)n0, c);
            live[r] = live_join(v, live_on_edge(s1[r], (u32)n1, c), c);
        }
        return;
    }
    RdnaOp last = p.insts[blk.end - 1].op;
    bool ends = last == OP_S_ENDPGM || last == OP_S_ENDPGM_SAVED || last == OP_S_ENDPGM_ORDERED_PS_DONE;
    u32 fill = ends ? DEAD : ANY_LANE;
    for (u32 r = 0; r < limit; r++)
        live[r] = fill;
}

static u32 compute_vgpr_limit(const Translator& t) {
    const Program& p = t.program;
    u32 limit = 0;
    auto bump = [&](u32 r) {
        if (r + 1u > limit)
            limit = r + 1u;
    };
    for (u32 i = 0; i < p.count && limit < 256u; i++) {
        const RdnaInst& in = p.insts[i];
        VectorWrite write = vector_write(t, in);
        vector_reads(in, write, bump);
        if (in.dst[0].kind == OPND_VGPR && (write == WRITE_REPLACE || write == WRITE_KEEP)) {
            u32 count = in.dst[0].count ? in.dst[0].count : 1u;
            for (u32 k = 0; k < count; k++)
                bump((in.dst[0].reg + k) & 255u);
        }
    }
    return limit;
}

static bool backward(Translator& t, LaneAnalysis& a) {
    const Program& p = t.program;
    const usize live_bytes = (usize)a.vgpr_limit * sizeof(u32);
    u32 live[256] = {};
    // a.live[b] already holds the last computed transfer result; when both
    // exact successor versions agree, neither re-joining their live sets nor
    // copying a second cache of this result can change it. The forward EXEC
    // snapshots are fixed for the duration of this pass.
    u32* live_ver = (u32*)calloc(p.block_count, sizeof(u32));
    struct LiveStamp { u32 key[2]; bool valid; };
    LiveStamp* stamps = (LiveStamp*)calloc(p.block_count, sizeof(LiveStamp));
    bool cache_ok = live_ver && stamps;
    for (u32 round = 0;; round++) {
        if (round == 64) {
            free(live_ver);
            free(stamps);
            return false;
        }
        bool changed = false;
        for (u32 b = p.block_count; b-- != 0;) {
            if (!a.reached[b])
                continue;
            if (cache_ok) {
                s32 n0 = p.blocks[b].next[0], n1 = p.blocks[b].next[1];
                u32 key0 = n0 < 0 ? 0 : live_ver[n0];
                u32 key1 = n1 < 0 ? 0 : live_ver[n1];
                LiveStamp& stamp = stamps[b];
                if (stamp.valid && stamp.key[0] == key0 && stamp.key[1] == key1)
                    continue;
                // Capture before the transfer: even a self edge must see the
                // exact old live set during this iteration.
                stamp = {{key0, key1}, true};
            }
            live_out(t, a, b, live);
            for (u32 i = p.blocks[b].end; i != p.blocks[b].first;) {
                i--;
                live_transfer(t, a, i, live, false);
            }
            if (live_bytes && memcmp(live, a.live[b], live_bytes) != 0) {
                memcpy(a.live[b], live, live_bytes);
                if (cache_ok)
                    live_ver[b]++;
                changed = true;
            }
        }
        if (!changed)
            break;
    }
    free(live_ver);
    free(stamps);
    for (u32 b = 0; b != p.block_count; b++) {
        if (!a.reached[b])
            continue;
        live_out(t, a, b, live);
        for (u32 i = p.blocks[b].end; i != p.blocks[b].first;) {
            i--;
            live_transfer(t, a, i, live, true);
        }
    }
    return true;
}

// Fills the predecessor lists from the blocks' successors.
static bool find_predecessors(const Program& p, LaneAnalysis& a) {
    a.pred_first = (u32*)calloc(p.block_count + 1, sizeof(u32));
    a.preds = (u32*)calloc(p.block_count * 2 + 1, sizeof(u32));
    if (!a.pred_first || !a.preds)
        return false;
    for (u32 b = 0; b < p.block_count; b++)
        for (u32 k = 0; k < 2; k++)
            if (p.blocks[b].next[k] >= 0)
                a.pred_first[p.blocks[b].next[k] + 1]++;
    for (u32 b = 0; b < p.block_count; b++)
        a.pred_first[b + 1] += a.pred_first[b];
    u32* fill = (u32*)calloc(p.block_count, sizeof(u32));
    if (!fill)
        return false;
    for (u32 b = 0; b < p.block_count; b++)
        for (u32 k = 0; k < 2; k++) {
            s32 n = p.blocks[b].next[k];
            if (n >= 0)
                a.preds[a.pred_first[n] + fill[n]++] = b;
        }
    free(fill);
    return true;
}

static void release_analysis(LaneAnalysis& a) {
    free(a.pred_first);
    free(a.preds);
    free(a.exit);
    free(a.entry);
    free(a.reached);
    free(a.chains);
    free(a.chain_before);
    free(a.chain_after);
    free(a.live);
    memset(&a, 0, sizeof(a));
}

bool analyze_lane_writes(Translator& t) {
    const Program& p = t.program;
    t.lane_write = (u8*)calloc(p.count + 1, 1);
    if (!t.lane_write)
        return false;
    // Ray tracing programs keep the analysis for the traversal lifting (see exec_nesting_inside), with
    // or without the writes it decides.
    bool keep = (t.ray_tracing || t.keep_lane_liveness) && t.exact;
    // The HLSL front end sets keep_exec_guards for graphics stages (where DXC merges branches on EXEC);
    // the IR front end runs the analysis on all stages to eliminate EXEC-masked selects.
    if (t.keep_exec_guards && !keep)
        return true;
    for (u32 i = 0; i < p.count; i++)
        if (picks_registers_at_run_time(p.insts[i].op))
            return true; // any register may be read anywhere: every write keeps its guard
    ExecNesting* n = (ExecNesting*)calloc(1, sizeof(ExecNesting));
    if (!n)
        return false;
    LaneAnalysis& a = n->a;
    u32 snapshots = p.block_count + 1;
    for (u32 i = 0; i < p.count; i++)
        snapshots += changes_exec(p.insts[i]) ? 1u : 0u;
    a.exit = (ExecState*)calloc(p.block_count, sizeof(ExecState));
    a.entry = (ExecState*)calloc(p.block_count, sizeof(ExecState));
    a.reached = (bool*)calloc(p.block_count, 1);
    a.chains = (ExecChain*)calloc(snapshots, sizeof(ExecChain));
    a.chain_before = (u32*)calloc(p.count, sizeof(u32));
    a.chain_after = (u32*)calloc(p.count, sizeof(u32));
    a.live = (u32(*)[256])calloc(p.block_count, sizeof(u32[256]));
    a.vgpr_limit = compute_vgpr_limit(t);
    // Out of memory, or an analysis that doesn't settle: every write keeps its guard.
    bool ok = a.exit && a.entry && a.reached && a.chains && a.chain_before && a.chain_after && a.live &&
              find_predecessors(p, a) && forward(t, a) && backward(t, a);
    if (!ok || t.keep_exec_guards)
        memset(t.lane_write, 0, p.count + 1);
    if (ok && keep) {
        // The states where blocks start and end aren't needed after.
        free(a.exit);
        free(a.entry);
        a.exit = a.entry = nullptr;
        t.exec_nesting = n;
        return true;
    }
    release_analysis(a);
    free(n);
    return true;
}

// --- EXEC nesting for other analyses -------------------------------------------------------------------

void exec_nesting_release(ExecNesting* n) {
    if (!n)
        return;
    release_analysis(n->a);
    free(n);
}

bool exec_nesting_live(const ExecNesting* n, u32 block, u32 vgpr) {
    return n->a.live[block][vgpr & 255] != DEAD;
}

bool exec_nesting_inside(const ExecNesting* n, u32 use, u32 def) {
    const LaneAnalysis& a = n->a;
    const ExecChain& at_def = a.chains[a.chain_before[def]];
    const ExecChain& at_use = a.chains[a.chain_before[use]];
    if (at_def.all)
        return true;
    u32 v = current(at_def);
    return v != NO_VERSION && !at_use.all && chain_has(at_use, v);
}

bool lane_write_replaces(const Translator& t, const RdnaInst& in) {
    return vector_write(t, in) == WRITE_REPLACE;
}

bool lane_write_complete(const Translator& t, const RdnaInst& in, u32 written) {
    VectorWrite write = vector_write(t, in);
    if (write != WRITE_REPLACE && write != WRITE_KEEP)
        return true;
    u32 count = in.dst[0].count ? in.dst[0].count : 1u;
    return count < 32 && written == (1u << count) - 1;
}

