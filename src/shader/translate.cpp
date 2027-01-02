// Console shader translation: program analysis and HLSL emission (see translate.h for the model).

#include "shader/translate.h"

#include <bit>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shader/console_pipeline.h"
#include "shader/rdna.h"
#include "shader/translate_internal.h"
#include "shader/translate_rt.h"

// The wave size went into what used to be padding, so that dumps of older builds still load.
static_assert(offsetof(ShaderInfo, wave_size) == 3 && offsetof(ShaderInfo, parameters) == 4,
              "ShaderInfo layout");

// --- program structure -------------------------------------------------------------------------------

static bool is_branch(RdnaOp op) {
    switch (op) {
    case OP_S_BRANCH:
    case OP_S_CBRANCH_SCC0:
    case OP_S_CBRANCH_SCC1:
    case OP_S_CBRANCH_VCCZ:
    case OP_S_CBRANCH_VCCNZ:
    case OP_S_CBRANCH_EXECZ:
    case OP_S_CBRANCH_EXECNZ:
        return true;
    default:
        return false;
    }
}

static bool ends_program(RdnaOp op) {
    return op == OP_S_ENDPGM || op == OP_S_ENDPGM_SAVED || op == OP_S_ENDPGM_ORDERED_PS_DONE;
}

// Whether an instruction writes its destination: all do but the SOPK forms whose register field is only
// read (compares, hardware register and counter writes) or unused.
static bool writes_destination(const RdnaInst& in) {
    if (in.enc != ENC_SOPK)
        return true;
    switch (in.op) {
    case OP_S_MOVK_I32:
    case OP_S_CMOVK_I32:
    case OP_S_ADDK_I32:
    case OP_S_MULK_I32:
    case OP_S_GETREG_B32:
    case OP_S_CALL_B64:
        return true;
    default:
        return false;
    }
}

// Instructions that read their destination: conditional moves (which may keep it), bit sets, SOPK
// arithmetic and compares, hardware register and counter writes.
static bool reads_destination(const RdnaInst& in) {
    if (in.op >= OP_S_CMPK_EQ_I32 && in.op <= OP_S_CMPK_LE_U32)
        return true;
    if (in.op >= OP_S_WAITCNT_VSCNT && in.op <= OP_S_WAITCNT_LGKMCNT)
        return true;
    switch (in.op) {
    case OP_S_CMOV_B32:
    case OP_S_CMOV_B64:
    case OP_S_CMOVK_I32:
    case OP_S_ADDK_I32:
    case OP_S_MULK_I32:
    case OP_S_BITSET0_B32:
    case OP_S_BITSET0_B64:
    case OP_S_BITSET1_B32:
    case OP_S_BITSET1_B64:
    case OP_S_SETREG_B32:
        return true;
    default:
        return false;
    }
}

// A jump to a place known at translation time: the SOPP branches, and s_setpc_b64 long branches, whose
// targets decode_program resolves (see long_branch_target).
static bool is_jump(const RdnaInst& in) {
    return is_branch(in.op) || in.op == OP_S_SETPC_B64;
}

// Whether control never falls through to the next instruction.
static bool is_unconditional_jump(const RdnaInst& in) {
    return in.op == OP_S_BRANCH || in.op == OP_S_SETPC_B64;
}

// The target of the s_setpc_b64 at `i`, or ~0u. Programs bigger than a branch's reach (+-128 KiB) jump
// with s_getpc_b64 s[n:n+1]; s_add_u32 (or s_sub_u32) sn, sn, literal; s_addc_u32 (s_subb_u32) sn+1,
// sn+1, 0; s_setpc_b64 s[n:n+1]: a target relative to the instruction after the s_getpc_b64. Only that
// exact sequence is a long branch; anything else jumps to an address computed at run time.
static u32 long_branch_target(const RdnaInst* insts, u32 i) {
    if (i < 3 || insts[i].op != OP_S_SETPC_B64 || insts[i].src[0].kind != OPND_SGPR)
        return ~0u;
    const RdnaInst& pc = insts[i - 3];
    const RdnaInst& lo = insts[i - 2];
    const RdnaInst& hi = insts[i - 1];
    u32 r = insts[i].src[0].reg;
    bool add = lo.op == OP_S_ADD_U32;
    if (pc.op != OP_S_GETPC_B64 || pc.dst[0].kind != OPND_SGPR || pc.dst[0].reg != r)
        return ~0u;
    if ((!add && lo.op != OP_S_SUB_U32) || lo.dst[0].kind != OPND_SGPR || lo.dst[0].reg != r ||
        lo.src[0].kind != OPND_SGPR || lo.src[0].reg != r || lo.src[1].kind != OPND_LITERAL)
        return ~0u;
    if (hi.op != (add ? OP_S_ADDC_U32 : OP_S_SUBB_U32) || hi.dst[0].kind != OPND_SGPR ||
        hi.dst[0].reg != r + 1 || hi.src[0].kind != OPND_SGPR || hi.src[0].reg != r + 1 ||
        hi.src[1].kind != OPND_INLINE || hi.src[1].reg != SRC_ZERO)
        return ~0u;
    u32 base = pc.offset + 4;
    return add ? base + lo.src[1].value : base - lo.src[1].value;
}

static s32 find_instruction(const Program& p, u32 offset) {
    u32 lo = 0, hi = p.count;
    while (lo < hi) {
        u32 mid = (lo + hi) / 2;
        if (p.insts[mid].offset < offset)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < p.count && p.insts[lo].offset == offset ? (s32)lo : -1;
}

// `returns`: the program ends by jumping back to what called it, at an s_setpc_b64 that is no long branch
// (a vertex shader that feeds a geometry shader: the geometry stage goes on with that one).
static bool decode_program(const void* code, u32 size, bool gfx7, bool returns, Program& p, char* error,
                           usize error_size) {
    const u32* words = (const u32*)code;
    u32 dwords = size / 4;
    p.capacity = dwords + 1;
    p.insts = (RdnaInst*)malloc(sizeof(RdnaInst) * p.capacity);
    if (!p.insts) {
        snprintf(error, error_size, "out of memory");
        return false;
    }
    p.count = 0;
    u32 offset = 0;
    u32 furthest_target = 0;
    while (offset / 4 < dwords) {
        RdnaInst& in = p.insts[p.count];
        if (!rdna_decode(words, dwords, offset, &in, gfx7)) {
            snprintf(error, error_size, "undecodable instruction at 0x%x: %08x", offset, words[offset / 4]);
            return false;
        }
        if (in.op == OP_S_CODE_END)
            break;
        p.count++;
        offset += in.dwords * 4u;
        if (in.op == OP_S_SETPC_B64) {
            u32 target = long_branch_target(p.insts, p.count - 1);
            if (target == ~0u && returns) {
                in.op = OP_S_ENDPGM;
                in.enc = ENC_SOPP;
                in.num_src = 0;
            } else if (target == ~0u) {
                snprintf(error, error_size, "s_setpc_b64 at 0x%x to a computed address", in.offset);
                return false;
            }
            in.branch_target = target;
        }
        if (is_jump(in) && in.branch_target > furthest_target)
            furthest_target = in.branch_target;
        // The program ends where control can't go on and no branch jumps past: at an s_endpgm, or after
        // an unconditional jump (long branches go to trampolines after the last s_endpgm, and what
        // follows the last one may be data).
        if ((ends_program(in.op) || is_unconditional_jump(in)) && offset > furthest_target)
            break;
    }
    return true;
}

static bool build_blocks(Program& p, char* error, usize error_size) {
    bool* leader = (bool*)calloc(p.count + 1, 1);
    if (!leader)
        return false;
    leader[0] = true;
    for (u32 i = 0; i < p.count; i++) {
        const RdnaInst& in = p.insts[i];
        if (is_jump(in)) {
            s32 target = find_instruction(p, in.branch_target);
            if (target < 0) {
                snprintf(error, error_size, "branch at 0x%x into the middle of an instruction", in.offset);
                free(leader);
                return false;
            }
            leader[target] = true;
            leader[i + 1] = true;
        } else if (ends_program(in.op)) {
            leader[i + 1] = true;
        }
    }
    p.block_count = 0;
    for (u32 i = 0; i < p.count; i++)
        if (leader[i])
            p.block_count++;
    p.blocks = (Block*)calloc(p.block_count, sizeof(Block));
    p.block_of = (u32*)malloc(sizeof(u32) * (p.count + 1));
    if (!p.blocks || !p.block_of) {
        free(leader);
        return false;
    }
    u32 b = 0;
    for (u32 i = 0; i < p.count; i++) {
        if (leader[i] && i > 0)
            b++;
        if (leader[i])
            p.blocks[b].first = i;
        p.blocks[b].end = i + 1;
        p.block_of[i] = b;
    }
    free(leader);
    for (u32 i = 0; i < p.block_count; i++) {
        Block& blk = p.blocks[i];
        const RdnaInst& last = p.insts[blk.end - 1];
        blk.next[0] = blk.next[1] = -1;
        if (ends_program(last.op))
            continue;
        if (is_jump(last)) {
            s32 target = (s32)p.block_of[find_instruction(p, last.branch_target)];
            blk.next[0] = target;
            if (!is_unconditional_jump(last))
                blk.next[1] = i + 1 < p.block_count ? (s32)(i + 1) : -1;
        } else {
            blk.next[0] = i + 1 < p.block_count ? (s32)(i + 1) : -1;
        }
    }
    return true;
}

// Whether others can see what an instruction does: memory and LDS writes and atomics, exports, messages,
// barriers, traps, calls (unknown code). An allowlist of what stays inside the wave (scalar and vector
// ALU work, interpolation, loads); anything else counts as seen.
static bool seen_outside_wave(const RdnaInst& in) {
    const char* name = rdna_op_name(in.op);
    switch (rdna_op_encoding(in.op)) {
    case ENC_SOP1:
    case ENC_SOP2:
    case ENC_SOPC:
        return in.op == OP_S_SWAPPC_B64;
    case ENC_SOPK:
        return in.op == OP_S_CALL_B64;
    case ENC_SOPP:
        return in.op == OP_S_BARRIER || in.op == OP_S_SENDMSG || in.op == OP_S_SENDMSGHALT ||
               in.op == OP_S_TRAP || in.op == OP_S_TTRACEDATA || in.op == OP_S_TTRACEDATA_IMM ||
               in.op == OP_S_SETHALT;
    case ENC_VOP1:
    case ENC_VOP2:
    case ENC_VOPC:
    case ENC_VOP3:
    case ENC_VOP3P:
    case ENC_VINTRP:
        return false;
    case ENC_SMEM:
        return strncmp(name, "s_load_", 7) != 0 && strncmp(name, "s_buffer_load_", 14) != 0;
    case ENC_MUBUF:
    case ENC_MTBUF:
        return stores_data(in) || in.mem.lds || strstr(name, "_load_") == nullptr;
    case ENC_MIMG:
        return stores_data(in);
    case ENC_FLAT:
    case ENC_GLOBAL:
        return strstr(name, "_load_") == nullptr || strstr(name, "atomic") != nullptr;
    case ENC_DS:
        return strncmp(name, "ds_read", 7) != 0 && in.op != OP_DS_SWIZZLE_B32 && in.op != OP_DS_PERMUTE_B32 &&
               in.op != OP_DS_BPERMUTE_B32 && in.op != OP_DS_NOP;
    default:
        return true;
    }
}

// Compilers sometimes leave paths that never end: a long branch back to the wrong place (a trampoline
// returning to the `then` arm's own start instead of the `else` arm) makes a loop nothing leaves. A
// console wave that takes such a path runs on forever, and if nothing it does there is seen outside the
// wave, the wave ending where it enters the path leaves everything exactly as the console would (memory,
// LDS, the other waves) - except that the dispatch completes, where the console GPU would hang. The
// desktop compiler rejects loops without a way out and a desktop GPU would hang on them, so each edge
// from a block that can still reach the program's end into such a path goes to an s_endpgm appended to
// the program instead, and the path is never reached. Compute programs only: a graphics or mesh
// program's end exports outputs the console never would. Paths whose work is seen stay (the IR front end
// refuses them).
static bool end_endless_paths(Program& p, bool compute, char* error, usize error_size) {
    enum : u8 { REACHES_END = 1, REACHES_SEEN = 2 };
    if (!compute || p.count == 0)
        return true;
    u8* state = (u8*)calloc(p.block_count, 1);
    if (!state) {
        snprintf(error, error_size, "out of memory");
        return false;
    }
    // Which blocks can reach the end: a backward fixpoint over the edges (blocks are in code order and
    // most edges go forward, so it settles in a few passes). A conditional jump at the last instruction
    // falls through to the end (next[1] < 0).
    bool endless = false;
    for (u32 pass = 0; pass < 2; pass++) {
        u8 bit = pass == 0 ? REACHES_END : REACHES_SEEN;
        for (u32 b = 0; b < p.block_count; b++) {
            const Block& blk = p.blocks[b];
            const RdnaInst& last = p.insts[blk.end - 1];
            bool seed = false;
            if (pass == 0) {
                seed = blk.next[0] < 0 || (is_jump(last) && !is_unconditional_jump(last) && blk.next[1] < 0);
            } else {
                for (u32 i = blk.first; i < blk.end && !seed; i++)
                    seed = seen_outside_wave(p.insts[i]);
            }
            if (seed)
                state[b] |= bit;
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (u32 b = p.block_count; b-- > 0;)
                for (u32 k = 0; k < 2; k++) {
                    s32 n = p.blocks[b].next[k];
                    if (n >= 0 && (state[n] & bit) && !(state[b] & bit)) {
                        state[b] |= bit;
                        changed = true;
                    }
                }
        }
        if (pass == 0) {
            // The common case: every block can reach the end, nothing to look for.
            for (u32 b = 0; b < p.block_count && !endless; b++)
                endless = !(state[b] & REACHES_END);
            if (!endless)
                break;
        }
    }
    u32 retargets = 0;
    if (endless && (state[0] & REACHES_END)) {
        for (u32 b = 0; b < p.block_count; b++)
            for (u32 k = 0; k < 2; k++) {
                s32 n = p.blocks[b].next[k];
                if ((state[b] & REACHES_END) && n >= 0 && state[n] == 0)
                    retargets++;
            }
    }
    if (retargets == 0) {
        free(state);
        return true;
    }
    // decode_program leaves room for one more instruction, build_blocks for its block number. No branch
    // targets its offset (past the decoded code), which keeps the offsets sorted.
    static const u32 k_endpgm = 0xBF810000u;
    Block* blocks = (Block*)realloc(p.blocks, sizeof(Block) * (p.block_count + 1));
    if (blocks)
        p.blocks = blocks;
    if (!blocks || p.count >= p.capacity || !rdna_decode(&k_endpgm, 1, 0, &p.insts[p.count])) {
        free(state);
        snprintf(error, error_size, "cannot append an s_endpgm (out of memory)");
        return false;
    }
    const RdnaInst& last = p.insts[p.count - 1];
    RdnaInst& end = p.insts[p.count];
    end.offset = last.offset + last.dwords * 4u;
    s32 end_block = (s32)p.block_count;
    for (u32 b = 0; b < p.block_count; b++)
        for (u32 k = 0; k < 2; k++) {
            s32 n = p.blocks[b].next[k];
            if ((state[b] & REACHES_END) && n >= 0 && state[n] == 0)
                p.blocks[b].next[k] = end_block;
        }
    Block& blk = p.blocks[p.block_count];
    memset(&blk, 0, sizeof(blk));
    blk.first = p.count;
    blk.end = p.count + 1;
    blk.next[0] = blk.next[1] = -1;
    p.block_of[p.count] = p.block_count;
    p.count++;
    p.block_count++;
    free(state);
    return true;
}

// --- static register tags ----------------------------------------------------------------------------

static Tag tag_of(const TagState& s, const RdnaOperand& o, u32 part = 0) {
    if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128))
        return s.sgpr[(o.reg + part) & 127];
    if (o.kind == OPND_VGPR)
        return s.vgpr[(o.reg + part) & 255];
    return TAG_NONE;
}

// Every scalar write goes through here, which also forgets the register's constant value.
static void set_tag(TagState& s, const RdnaOperand& o, u32 part, Tag t) {
    if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL)) {
        u32 reg = (o.reg + part) & 127;
        s.sgpr[reg] = t;
        if (s.exec_saved == reg + 1 || s.exec_saved == reg)
            s.exec_saved = 0;
        s.constant_known[reg / 64] &= ~(1ull << (reg % 64));
        s.sampler_known[reg / 64] &= ~(1ull << (reg % 64));
        s.sampler_conflict[reg / 64] &= ~(1ull << (reg % 64));
        s.lane_index[reg / 64] &= ~(1ull << (reg % 64));
        s.unwritten[reg / 64] &= ~(1ull << (reg % 64));
        s.neutral[reg / 64] &= ~(1ull << (reg % 64));
        s.loaded_source_sgpr[reg] = heap_loaded(t) ? t : TAG_NONE;
        s.source_conflict_sgpr[reg / 64] &= ~(1ull << (reg % 64));
    } else if (o.kind == OPND_VGPR) {
        u32 reg = (o.reg + part) & 255;
        s.vgpr[reg] = t;
        s.vgpr_const[reg] = false;
        s.loaded_source_vgpr[reg] = heap_loaded(t) ? t : TAG_NONE;
        s.source_conflict_vgpr[reg / 64] &= ~(1ull << (reg % 64));
    }
}

// A register's loaded source (see TagState::loaded_source_sgpr): the tag, and whether paths conflict.
static Tag source_of(const TagState& s, const RdnaOperand& o, u32 part, bool* conflict) {
    if (o.kind == OPND_SGPR) {
        u32 reg = (o.reg + part) & 127;
        *conflict = (s.source_conflict_sgpr[reg / 64] >> (reg % 64)) & 1;
        return s.loaded_source_sgpr[reg];
    }
    if (o.kind == OPND_VGPR) {
        u32 reg = (o.reg + part) & 255;
        *conflict = (s.source_conflict_vgpr[reg / 64] >> (reg % 64)) & 1;
        return s.loaded_source_vgpr[reg];
    }
    *conflict = false;
    return TAG_NONE;
}

// A move of `src` into `dst` (after its set_tag): the destination's loaded source is the source's.
static void move_source(TagState& s, const RdnaOperand& dst, const RdnaOperand& src) {
    bool conflict = false;
    Tag tag = source_of(s, src, 0, &conflict);
    if (dst.kind == OPND_SGPR) {
        u32 reg = dst.reg & 127;
        s.loaded_source_sgpr[reg] = tag;
        s.source_conflict_sgpr[reg / 64] = (s.source_conflict_sgpr[reg / 64] & ~(1ull << (reg % 64))) |
                                           ((u64)conflict << (reg % 64));
    } else if (dst.kind == OPND_VGPR) {
        u32 reg = dst.reg & 255;
        s.loaded_source_vgpr[reg] = tag;
        s.source_conflict_vgpr[reg / 64] = (s.source_conflict_vgpr[reg / 64] & ~(1ull << (reg % 64))) |
                                           ((u64)conflict << (reg % 64));
    }
}

// Scalar registers whose values the analysis tracks: SGPRs and VCC (compilers build descriptors in VCC
// when SGPRs run short; translated code holds VCC as a plain value unless a compare writes it, which
// forgets the constant). EXEC, held as a broadcast mask, and M0 are left out: nothing reads their
// constants. `part` picks a dword of a wider operand.
static bool is_scalar_value_reg(const RdnaOperand& o, u32 part = 0) {
    if (o.kind == OPND_SGPR)
        return true;
    u32 reg = o.reg + part;
    return o.kind == OPND_SPECIAL && ((reg >= SRC_VCC_LO && reg <= SRC_VCC_HI) || reg == SRC_M0);
}

// The value of an integer operand known at translation time: literals (zero-extended for 64-bit
// operations), inline integers (sign-extended), and SGPRs, VCC and M0 holding constants.
static bool constant_of(const TagState& s, const RdnaOperand& o, u32 part, u32* value) {
    switch (o.kind) {
    case OPND_LITERAL:
        *value = part ? 0 : o.value;
        return true;
    case OPND_INLINE:
        if (o.reg > SRC_INT_NEG_MAX)
            return false; // float constants
        {
            s32 v = o.reg <= SRC_INT_MAX ? (s32)o.reg - SRC_ZERO : SRC_INT_MAX - (s32)o.reg;
            *value = part ? (v < 0 ? 0xFFFFFFFFu : 0) : (u32)v;
        }
        return true;
    case OPND_SGPR:
    case OPND_SPECIAL:
        return is_scalar_value_reg(o, part) && sgpr_constant(s, o.reg + part, value);
    default:
        return false;
    }
}

// Constants are known where values are tracked (is_scalar_value_reg): SGPRs and VCC (with exact lanes a
// cleared VCC is also a cleared mask, see merge_tag). Never EXEC: compares and saveexec write it without
// naming it.
static void set_constant(TagState& s, const RdnaOperand& o, u32 part, u32 value) {
    if (!is_scalar_value_reg(o, part))
        return;
    u32 reg = (o.reg + part) & 127;
    s.constant[reg] = value;
    s.constant_known[reg / 64] |= 1ull << (reg % 64);
    s.sampler_known[reg / 64] |= 1ull << (reg % 64);
    s.sampler_conflict[reg / 64] &= ~(1ull << (reg % 64));
}

// Swaps bits `a` and `b` of a 128-bit register set.
static void swap_bits(u64 bits[2], u32 a, u32 b) {
    u64 ba = (bits[a / 64] >> (a % 64)) & 1ull, bb = (bits[b / 64] >> (b % 64)) & 1ull;
    bits[a / 64] = (bits[a / 64] & ~(1ull << (a % 64))) | (bb << (a % 64));
    bits[b / 64] = (bits[b / 64] & ~(1ull << (b % 64))) | (ba << (b % 64));
}

static u32 descriptor_of(const TagState& s, const RdnaOperand& o, u32 part = 0) {
    if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL))
        return s.descriptor[(o.reg + part) & 127];
    return NO_DESCRIPTOR;
}

static void set_descriptor(TagState& s, const RdnaOperand& o, u32 part, u32 index) {
    if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL))
        s.descriptor[(o.reg + part) & 127] = (u16)index;
}

static bool is_exec_or_vcc(const RdnaOperand& o) {
    return o.kind == OPND_SPECIAL &&
           (o.reg == SRC_EXEC_LO || o.reg == SRC_EXEC_HI || o.reg == SRC_VCC_LO || o.reg == SRC_VCC_HI);
}

static bool is_exec(const RdnaOperand& o) {
    return o.kind == OPND_SPECIAL && (o.reg == SRC_EXEC_LO || o.reg == SRC_EXEC_HI);
}

static inline Tag mask_tag(const Translator& t, u32 part) {
    return make_tag(TAG_MASK, native_wave64(t) ? (part & 1u) : 0u);
}

// EXEC is always a lane mask; VCC and SGPRs are one when their tag says so (compilers also park other
// values in VCC, descriptors among them, and with exact lanes programs keep data in it too).
static bool mask_source(const Translator& t, const TagState& s, const RdnaOperand& o) {
    if (is_exec(o))
        return true;
    u32 cnt = native_wave64(t) && o.count ? o.count : 1u;
    for (u32 i = 0; i < cnt; i++)
        if (tag_kind(tag_of(s, o, i)) == TAG_MASK)
            return true;
    return false;
}

// Destinations that make a bitwise result a mask by where it goes: EXEC; without exact lanes VCC too.
static bool mask_destination(const Translator& t, const RdnaOperand& o) {
    return t.exact ? is_exec(o) : is_exec_or_vcc(o);
}

// A vector destination never holds a mask with exact lanes: masks moved into vector registers are their
// bits (see translate.h).
static Tag vector_tag(const Translator& t, Tag tag) {
    if (t.exact && tag_kind(tag) == TAG_MASK)
        return TAG_NONE;
    return tag;
}

// Address-like results keep their source's tag (heap offsets, root buffer high dwords). A loaded
// descriptor dword is read as its value (register_data), so arithmetic on one gives a plain value: a
// descriptor rebuilt from such values is no longer the slot's (see descriptor_origin). A value computed
// from a descriptor (TAG_BVH) counts as a plain value next to any other tag.
static Tag carried(Tag a, Tag b) {
    if (tag_kind(a) == TAG_BVH && b != TAG_NONE && tag_kind(b) != TAG_BVH)
        a = TAG_NONE;
    if (tag_kind(b) == TAG_BVH && a != TAG_NONE && tag_kind(a) != TAG_BVH)
        b = TAG_NONE;
    Tag r = TAG_NONE;
    if (a != TAG_NONE && b == TAG_NONE)
        r = a;
    else if (b != TAG_NONE && a == TAG_NONE)
        r = b;
    else if (a == b)
        r = a;
    return heap_loaded(r) ? TAG_NONE : r;
}

static const u32 k_const_f32[9] = {0x3f000000, 0xbf000000, 0x3f800000, 0xbf800000, 0x40000000,
                                   0xc0000000, 0x40800000, 0xc0800000, 0x3e22f983};
static const u32 k_const_f64_hi[9] = {0x3fe00000, 0xbfe00000, 0x3ff00000, 0xbff00000, 0x40000000,
                                      0xc0000000, 0x40100000, 0xc0100000, 0x3fc45f30};

// The value of an operand known at translation time: what constant_of knows, plus inline float
// constants, vector registers holding a constant in every lane that runs, and the null register.
static bool eval_const_u32(const TagState& s, const RdnaOperand& o, OperandType type, u32 part, u32* out) {
    if (constant_of(s, o, part, out))
        return true;
    switch (o.kind) {
    case OPND_VGPR:
        return vgpr_constant(s, o.reg + part, out);
    case OPND_INLINE:
        if (o.reg >= SRC_HALF && o.reg - SRC_HALF < 9) {
            u32 index = o.reg - SRC_HALF;
            if (type == TYPE_64)
                *out = part ? k_const_f64_hi[index] : (index == 8 ? 0x6dc9c882u : 0u);
            else
                *out = part ? 0u : k_const_f32[index];
            return true;
        }
        return false;
    case OPND_SPECIAL:
        if (o.reg == SRC_NULL) {
            *out = 0u;
            return true;
        }
        return o.reg < 128 && sgpr_constant(s, o.reg + part, out);
    default:
        return false;
    }
}

// Scalar integer results of constant operands, evaluated at translation time (programs build sampler
// descriptors and the like from constants with arithmetic, not only with moves).
static bool fold_scalar(const TagState& s, const RdnaInst& in, u32* out) {
    if (!is_scalar_value_reg(in.dst[0]) || in.dst[0].count != 1)
        return false;
    u32 a = 0, b = 0;
    if (in.num_src < 1 || !eval_const_u32(s, in.src[0], TYPE_32, 0, &a))
        return false;
    bool two = in.num_src > 1;
    if (two && !eval_const_u32(s, in.src[1], TYPE_32, 0, &b))
        return false;
    switch (in.op) {
    case OP_S_NOT_B32:
        *out = ~a;
        return true;
    case OP_S_BREV_B32: {
        u32 r = 0;
        for (u32 i = 0; i < 32; i++)
            r |= ((a >> i) & 1u) << (31 - i);
        *out = r;
        return true;
    }
    default:
        break;
    }
    if (!two)
        return false;
    switch (in.op) {
    case OP_S_ADD_U32:
    case OP_S_ADD_I32:
        *out = a + b;
        return true;
    case OP_S_SUB_U32:
    case OP_S_SUB_I32:
        *out = a - b;
        return true;
    case OP_S_MIN_U32:
        *out = a < b ? a : b;
        return true;
    case OP_S_MAX_U32:
        *out = a > b ? a : b;
        return true;
    case OP_S_MIN_I32:
        *out = (s32)a < (s32)b ? a : b;
        return true;
    case OP_S_MAX_I32:
        *out = (s32)a > (s32)b ? a : b;
        return true;
    case OP_S_AND_B32:
        *out = a & b;
        return true;
    case OP_S_OR_B32:
        *out = a | b;
        return true;
    case OP_S_XOR_B32:
        *out = a ^ b;
        return true;
    case OP_S_ANDN2_B32:
        *out = a & ~b;
        return true;
    case OP_S_ORN2_B32:
        *out = a | ~b;
        return true;
    case OP_S_NAND_B32:
        *out = ~(a & b);
        return true;
    case OP_S_NOR_B32:
        *out = ~(a | b);
        return true;
    case OP_S_XNOR_B32:
        *out = ~(a ^ b);
        return true;
    case OP_S_LSHL_B32:
        *out = a << (b & 31);
        return true;
    case OP_S_LSHR_B32:
        *out = a >> (b & 31);
        return true;
    case OP_S_ASHR_I32:
        *out = (u32)((s32)a >> (b & 31));
        return true;
    case OP_S_BFM_B32:
        *out = ((1u << (a & 31)) - 1u) << (b & 31);
        return true;
    case OP_S_MUL_I32:
        *out = a * b;
        return true;
    case OP_S_MUL_HI_U32:
        *out = (u32)(((u64)a * b) >> 32);
        return true;
    case OP_S_BFE_U32:
    case OP_S_BFE_I32: {
        u32 offset = b & 31, width = (b >> 16) & 127;
        if (width == 0) {
            *out = 0;
            return true;
        }
        u32 v = a >> offset;
        if (width < 32) {
            v &= (1u << width) - 1u;
            if (in.op == OP_S_BFE_I32 && (v >> (width - 1)) & 1u)
                v |= ~((1u << width) - 1u);
        }
        *out = v;
        return true;
    }
    case OP_S_LSHL1_ADD_U32:
    case OP_S_LSHL2_ADD_U32:
    case OP_S_LSHL3_ADD_U32:
    case OP_S_LSHL4_ADD_U32:
        *out = (a << (in.op - OP_S_LSHL1_ADD_U32 + 1)) + b;
        return true;
    case OP_S_PACK_LL_B32_B16:
        *out = (a & 0xFFFFu) | (b << 16);
        return true;
    case OP_S_PACK_LH_B32_B16:
        *out = (a & 0xFFFFu) | (b & 0xFFFF0000u);
        return true;
    case OP_S_PACK_HH_B32_B16:
        *out = (a >> 16) | (b & 0xFFFF0000u);
        return true;
    default:
        return false;
    }
}

static void set_any_constant(TagState& s, const RdnaOperand& o, u32 part, u32 value) {
    if (is_scalar_value_reg(o, part)) {
        set_constant(s, o, part, value);
    } else if (o.kind == OPND_VGPR) {
        // Lanes outside EXEC keep their old value: the value holds everywhere only if written while
        // all lanes ran, otherwise only while EXEC stays as it is.
        u32 r = (o.reg + part) & 255;
        s.vgpr_const[r] = true;
        s.vgpr_val[r] = value;
        s.vgpr_exec[r] = s.exec_full ? EXEC_ANY : s.exec_version;
    }
}

static bool writes_exec(const RdnaInst& in) {
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& o = in.dst[d];
        if (o.kind == OPND_SPECIAL && (o.reg == SRC_EXEC_LO || o.reg == SRC_EXEC_HI))
            return true;
    }
    if ((in.op >= OP_S_AND_SAVEEXEC_B64 && in.op <= OP_S_XNOR_SAVEEXEC_B64) ||
        (in.op >= OP_S_ANDN1_SAVEEXEC_B64 && in.op <= OP_S_ANDN2_WREXEC_B64) ||
        (in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32))
        return true;
    return rdna_op_encoding(in.op) == ENC_VOPC && strstr(rdna_op_name(in.op), "_cmpx_") != nullptr;
}

bool constant_lane(const Translator& t, const RdnaOperand& o, u32* lane) {
    u32 value;
    if (o.kind == OPND_LITERAL)
        value = o.value;
    else if (o.kind == OPND_INLINE && o.reg >= SRC_ZERO && o.reg <= SRC_INT_MAX)
        value = o.reg - SRC_ZERO;
    else
        return false;
    *lane = value & (t.wave32 ? 31u : 63u);
    return true;
}

bool spill_access(const Translator& t, const RdnaInst& in, u32 index, u32* slot, u32* lane) {
    bool write = in.op == OP_V_WRITELANE_B32;
    if (!write && in.op != OP_V_READLANE_B32)
        return false;
    const RdnaOperand& v = write ? in.dst[0] : in.src[0];
    if (v.kind != OPND_VGPR || t.spill_slot[v.reg & 255] == 0xFF || !constant_lane(t, in.src[1], lane))
        return false;
    if (!write && index != ~0u && t.lane_read_value && t.lane_read_value[index])
        return false;
    *slot = t.spill_slot[v.reg & 255];
    return true;
}

static void clear_spill(const Translator& t, TagState& s, const RdnaOperand& o, u32 part) {
    if (o.kind != OPND_VGPR)
        return;
    u8 slot = t.spill_slot[(o.reg + part) & 255];
    if (slot == 0xFF)
        return;
    memset(s.spill_tag[slot], 0, sizeof(s.spill_tag[slot]));
    memset(s.spill_desc[slot], 0xFF, sizeof(s.spill_desc[slot]));
}

// Lane mask results: compares, carries (VOP2 and VOP3 second destinations) and saveexec.
bool writes_lane_mask(const RdnaInst& in, u32 d) {
    RdnaEncoding base = rdna_op_encoding(in.op);
    return base == ENC_VOPC || (d == 1 && (in.enc == ENC_VOP3 || base == ENC_VOP2)) ||
           (in.op >= OP_S_AND_SAVEEXEC_B64 && in.op <= OP_S_XNOR_SAVEEXEC_B64) ||
           (in.op >= OP_S_ANDN1_SAVEEXEC_B64 && in.op <= OP_S_ANDN2_WREXEC_B64) ||
           (in.op >= OP_S_AND_SAVEEXEC_B32 && in.op <= OP_S_ANDN2_WREXEC_B32);
}

static void transfer(const Translator& t, TagState& s, const RdnaInst& in, u32 inst_idx);

bool join_converts(Tag tag) {
    return heap_loaded(tag) && (tag_payload(tag) & (1 | HEAP_MODIFIED)) == HEAP_RESOURCES;
}

// Whether two tags don't name different tables (or heaps), which would make their slot indices
// incomparable.
static bool same_table(Tag a, Tag b) {
    if (tag_kind(a) != TAG_HEAP || tag_kind(b) != TAG_HEAP)
        return true;
    return ((tag_payload(a) ^ tag_payload(b)) & 1) == 0 && heap_parameter(a) == heap_parameter(b);
}

// A register's tag where two paths join (or where an instruction leaves either of two values): what both
// agree on, or nothing. Every table indexes the same desktop heap, so table addresses of one heap on both
// paths stay a heap address, of a table not known (HEAP_NO_TABLE) where the paths' tables differ. Loaded
// descriptor dwords are held as heap addresses, which must not pass for values: a loaded dword on both
// paths stays one, of its table (of a table not known where the paths' tables differ). On one path only, a
// register at a join of blocks becomes a value
// (`converting`: the path holding the address reads the dword from the shadow at the jump, see
// emit_join_conversions); otherwise it is marked HEAP_MODIFIED, which nothing can use.
//
// A dword that can't be converted (a sampler's, which no shadow holds, or one already an address on
// some paths only) joins as a value all the same, holding its heap address on
// that path, as before the shadow: compilers leave such dwords in registers on paths where they are
// dead, and liveness over the block graph can't tell (exec-masked skips of a loop's body join with
// stale registers).
//
// A value computed from descriptors (TAG_BVH) is one on any path: it stays one where it joins anything but
// a descriptor dword kept as an address, with the descriptors of both paths.
static Tag merged_tag(Tag a, Tag b, bool converting = false) {
    if (a == b)
        return a;
    bool la = heap_loaded(a), lb = heap_loaded(b);
    if (!la && !lb) {
        if (tag_kind(a) == TAG_BVH || tag_kind(b) == TAG_BVH)
            return bvh_union(a, b);
        bool tables = tag_kind(a) == TAG_HEAP && tag_kind(b) == TAG_HEAP;
        if (tables && ((tag_payload(a) ^ tag_payload(b)) & 1) == 0)
            return make_tag(TAG_HEAP, (tag_payload(a) & 1) | HEAP_NO_TABLE << 1);
        return TAG_NONE;
    }
    if (converting && la != lb) {
        Tag value = la ? b : a;
        return tag_kind(value) == TAG_BVH ? value : TAG_NONE;
    }
    u32 pa = la ? tag_payload(a) : 0, pb = lb ? tag_payload(b) : 0;
    u32 parameter = la ? heap_parameter(a) : heap_parameter(b);
    if (la && lb && !same_table(a, b))
        parameter = HEAP_NO_TABLE;
    u32 payload = ((pa | pb) & 1) | parameter << 1 | HEAP_LOADED | ((pa | pb) & HEAP_MODIFIED);
    payload |= pa & pb & HEAP_EDITED;
    if (!la || !lb || ((pa ^ pb) & (1 | HEAP_EDITED)))
        payload |= HEAP_MODIFIED;
    return make_tag(TAG_HEAP, payload);
}

// A conditional move (s_cmov) of a value with `tag`, `descriptor` and maybe a constant into one dword of
// `dst`: the register then holds either value, so it keeps only what both have, as at a join.
static void conditional_move(TagState& s, const RdnaOperand& dst, u32 part, Tag tag, u32 descriptor,
                             bool known, u32 value) {
    u32 old_value = 0;
    bool old_known = constant_of(s, dst, part, &old_value);
    u32 old_descriptor = descriptor_of(s, dst, part);
    Tag old_tag = tag_of(s, dst, part);
    set_tag(s, dst, part, merged_tag(old_tag, tag));
    set_descriptor(s, dst, part,
                   old_descriptor == descriptor && same_table(old_tag, tag) ? descriptor : NO_DESCRIPTOR);
    if (known && old_known && value == old_value)
        set_constant(s, dst, part, value);
}

// A vector move without modifiers: the value as it is.
static bool plain_vector_move(const RdnaInst& in) {
    return !in.has_sdwa && !in.has_dpp && !in.src[0].abs && !in.src[0].neg && !in.omod && !in.clamp;
}

// An s_cselect between loaded descriptor dwords of one heap (picking one of two descriptors): it leaves
// either heap address, copied as it is. Between anything else it computes a value.
static bool selects_descriptors(const TagState& s, const RdnaInst& in) {
    if ((in.op != OP_S_CSELECT_B32 && in.op != OP_S_CSELECT_B64) || is_exec_or_vcc(in.dst[0]))
        return false;
    for (u32 i = 0; i < in.dst[0].count; i++) {
        Tag a = tag_of(s, in.src[0], i), b = tag_of(s, in.src[1], i);
        if (!heap_loaded(a) || !heap_loaded(b) || ((tag_payload(a) ^ tag_payload(b)) & 1))
            return false;
    }
    return true;
}

// An equality comparison between loaded sampler descriptor dwords (as in a waterfall loop over a
// non-uniform sampler): the sampler heap has no descriptor shadow, and every loaded sampler dword holds
// its unique byte offset in the single desktop sampler heap, so comparing raw heap addresses partitions
// lanes safely and always matches the first active lane read by v_readfirstlane_b32.
static bool compares_sampler_descriptors(const TagState& s, const RdnaInst& in) {
    if (in.num_src < 2 || in.has_sdwa || in.has_dpp || in.src[0].abs || in.src[0].neg || in.src[1].abs ||
        in.src[1].neg)
        return false;
    u32 width = 0;
    switch (in.op) {
    case OP_V_CMP_EQ_U32:
    case OP_V_CMP_NE_U32:
    case OP_V_CMP_EQ_I32:
    case OP_V_CMP_NE_I32:
    case OP_V_CMPX_EQ_U32:
    case OP_V_CMPX_NE_U32:
    case OP_V_CMPX_EQ_I32:
    case OP_V_CMPX_NE_I32:
    case OP_S_CMP_EQ_U32:
    case OP_S_CMP_LG_U32:
    case OP_S_CMP_EQ_I32:
    case OP_S_CMP_LG_I32:
        width = 1;
        break;
    case OP_V_CMP_EQ_U64:
    case OP_V_CMP_NE_U64:
    case OP_V_CMP_EQ_I64:
    case OP_V_CMP_NE_I64:
    case OP_V_CMPX_EQ_U64:
    case OP_V_CMPX_NE_U64:
    case OP_V_CMPX_EQ_I64:
    case OP_V_CMPX_NE_I64:
    case OP_S_CMP_EQ_U64:
    case OP_S_CMP_LG_U64:
        width = 2;
        break;
    default:
        return false;
    }
    for (u32 i = 0; i < width; i++) {
        Tag a = tag_of(s, in.src[0], i), b = tag_of(s, in.src[1], i);
        if (!heap_loaded(a) || !heap_loaded(b) || (tag_payload(a) & (1 | HEAP_MODIFIED)) != HEAP_SAMPLERS ||
            (tag_payload(b) & (1 | HEAP_MODIFIED)) != HEAP_SAMPLERS)
            return false;
    }
    return true;
}

bool descriptor_edit(const Translator& t, const TagState& s, const RdnaInst& in) {
    if (!t.info->gfx7_uses || (in.op != OP_S_AND_B32 && in.op != OP_S_OR_B32))
        return false;
    Tag tag = tag_of(s, in.src[0]);
    u32 value = 0, heap = in.op == OP_S_AND_B32 ? HEAP_RESOURCES : HEAP_SAMPLERS;
    return heap_loaded(tag) && (tag_payload(tag) & (1 | HEAP_MODIFIED)) == heap &&
           constant_of(s, in.src[1], 0, &value) &&
           value == (heap == HEAP_RESOURCES ? GFX7_IMAGE_UNORM_MASK : GFX7_SAMPLER_TRUNCATION);
}

bool copies_tags(const Translator& t, const TagState& s, const RdnaInst& in, u32 inst_idx) {
    if (inst_idx != ~0u && t.xor_swap_role && t.xor_swap_role[inst_idx])
        return true;
    if (selects_descriptors(s, in))
        return true;
    if (compares_sampler_descriptors(s, in))
        return true;
    u32 slot, lane;
    switch (in.op) {
    case OP_S_MOV_B32:
    case OP_S_CMOV_B32:
    case OP_S_MOV_B64:
    case OP_S_CMOV_B64:
    case OP_V_READLANE_B32:
        return true;
    case OP_V_MOV_B32:
    case OP_V_READFIRSTLANE_B32:
        return plain_vector_move(in);
    case OP_V_WRITELANE_B32: // into a spill slot, which keeps the tag; elsewhere one lane of a value
        return spill_access(t, in, inst_idx, &slot, &lane);
    default:
        return false;
    }
}

// The value of a float operand known at translation time (literals, inline constants, SGPRs and
// VGPRs holding constants), without modifiers.
static bool float_constant(const TagState& s, const RdnaOperand& o, f32* value) {
    u32 bits;
    if (o.abs || o.neg || !eval_const_u32(s, o, TYPE_32, 0, &bits))
        return false;
    memcpy(value, &bits, sizeof(bits));
    return true;
}

// Cube array faces are index * 8 + face. A variable index is folded in by a multiply-add with 8.0; a
// constant one by adding index * 8 (0 included: the compiler keeps the add).
static bool cube_index_scale(const TagState& s, const RdnaOperand& o) {
    f32 v;
    return float_constant(s, o, &v) && v == 8.0f;
}

static bool cube_index_offset(const TagState& s, const RdnaOperand& o) {
    f32 v;
    return float_constant(s, o, &v) && v >= 0.0f && v < 16777216.0f && v == 8.0f * floorf(v / 8.0f);
}

// Exact lanes: a scalar operand dword that is all clear or all set, the same as data and as a mask.
static bool operand_neutral(const TagState& s, const RdnaOperand& o, u32 part) {
    u32 value;
    if (constant_of(s, o, part, &value))
        return value == 0 || value == 0xFFFFFFFFu;
    bool scalar = o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL);
    return scalar && tag_kind(tag_of(s, o, part)) != TAG_MASK && sgpr_neutral(s, o.reg + part);
}

// Moves, selects and bitwise operations of such dwords make more of them (uniform booleans: s_cselect
// of -1 and 0 and the like).
static bool result_neutral(const TagState& s, const RdnaInst& in, u32 part) {
    bool forms = in.op == OP_S_MOV_B32 || in.op == OP_S_MOV_B64 || in.op == OP_S_CSELECT_B32 ||
                 in.op == OP_S_CSELECT_B64 || in.op == OP_S_NOT_B32 || in.op == OP_S_NOT_B64 ||
                 (in.op >= OP_S_AND_B32 && in.op <= OP_S_XNOR_B64);
    if (!forms || in.num_src == 0)
        return false;
    for (u32 i = 0; i < in.num_src; i++)
        if (!operand_neutral(s, in.src[i], part))
            return false;
    return true;
}

// Ray tracing programs: the TAG_BVH bit of the descriptor `descriptor` (its root parameter << 6 | its slot),
// given the next free one when the analysis meets it first.
static u32 bvh_descriptor_bit(const Translator& t, u32 descriptor) {
    for (u32 i = 0; i < t.bvh_descriptor_count; i++)
        if (t.bvh_descriptor[i] == descriptor)
            return 1u << i;
    if (t.bvh_descriptor_count == BVH_MAX_DESCRIPTORS)
        return BVH_OTHER_DESCRIPTORS;
    t.bvh_descriptor[t.bvh_descriptor_count] = (u16)descriptor;
    return 1u << t.bvh_descriptor_count++;
}

// Ray tracing programs: the descriptors (TAG_BVH bits) operand `o`'s dword `part` is computed from: a
// TAG_BVH value's, or a loaded resource descriptor dword's own descriptor (read as a value by what
// computes with it). 0 for none.
static u32 operand_bvh_descriptors(const Translator& t, const TagState& s, const RdnaOperand& o, u32 part) {
    Tag tag = tag_of(s, o, part);
    if (tag_kind(tag) == TAG_BVH)
        return bvh_descriptors(tag);
    if (!heap_loaded(tag) || (tag_payload(tag) & (1 | HEAP_MODIFIED)) != HEAP_RESOURCES)
        return 0;
    u32 slot = descriptor_of(s, o, part);
    return bvh_descriptor_bit(t,
                              heap_parameter(tag) << 6 | (slot < BVH_SLOT_UNKNOWN ? slot : BVH_SLOT_UNKNOWN));
}

// Integer arithmetic that forms addresses from others: offsets added, bits masked, shifted or merged,
// selections, scaled indices. Float math, conversions and the like make other values.
static bool forms_addresses(RdnaOp op) {
    switch (op) {
    case OP_S_ADD_U32:
    case OP_S_ADD_I32:
    case OP_S_ADDC_U32:
    case OP_S_SUB_U32:
    case OP_S_SUB_I32:
    case OP_S_SUBB_U32:
    case OP_S_ADDK_I32:
    case OP_S_MULK_I32:
    case OP_S_MUL_I32:
    case OP_S_AND_B32:
    case OP_S_AND_B64:
    case OP_S_OR_B32:
    case OP_S_OR_B64:
    case OP_S_XOR_B32:
    case OP_S_XOR_B64:
    case OP_S_ANDN2_B32:
    case OP_S_ANDN2_B64:
    case OP_S_NOT_B32:
    case OP_S_LSHL_B32:
    case OP_S_LSHL_B64:
    case OP_S_LSHR_B32:
    case OP_S_LSHR_B64:
    case OP_S_ASHR_I32:
    case OP_S_ASHR_I64:
    case OP_S_BFE_U32:
    case OP_S_BFE_I32:
    case OP_S_BFE_U64:
    case OP_S_BFE_I64:
    case OP_S_LSHL1_ADD_U32:
    case OP_S_LSHL2_ADD_U32:
    case OP_S_LSHL3_ADD_U32:
    case OP_S_LSHL4_ADD_U32:
    case OP_S_PACK_LL_B32_B16:
    case OP_S_PACK_LH_B32_B16:
    case OP_S_PACK_HH_B32_B16:
    case OP_S_CSELECT_B32:
    case OP_S_CSELECT_B64:
    case OP_S_MIN_I32:
    case OP_S_MIN_U32:
    case OP_S_MAX_I32:
    case OP_S_MAX_U32:
    case OP_V_ADD_NC_U32:
    case OP_V_SUB_NC_U32:
    case OP_V_SUBREV_NC_U32:
    case OP_V_ADD_CO_U32:
    case OP_V_SUB_CO_U32:
    case OP_V_SUBREV_CO_U32:
    case OP_V_ADD_CO_CI_U32:
    case OP_V_SUB_CO_CI_U32:
    case OP_V_SUBREV_CO_CI_U32:
    case OP_V_ADD3_U32:
    case OP_V_LSHL_ADD_U32:
    case OP_V_ADD_LSHL_U32:
    case OP_V_XAD_U32:
    case OP_V_AND_B32:
    case OP_V_OR_B32:
    case OP_V_XOR_B32:
    case OP_V_NOT_B32:
    case OP_V_OR3_B32:
    case OP_V_AND_OR_B32:
    case OP_V_LSHL_OR_B32:
    case OP_V_LSHLREV_B32:
    case OP_V_LSHRREV_B32:
    case OP_V_ASHRREV_I32:
    case OP_V_LSHLREV_B64:
    case OP_V_LSHRREV_B64:
    case OP_V_ASHRREV_I64:
    case OP_V_BFE_U32:
    case OP_V_BFE_I32:
    case OP_V_BFI_B32:
    case OP_V_ALIGNBIT_B32:
    case OP_V_CNDMASK_B32:
    case OP_V_MIN_U32:
    case OP_V_MAX_U32:
    case OP_V_MIN_I32:
    case OP_V_MAX_I32:
    case OP_V_MIN3_U32:
    case OP_V_MAX3_U32:
    case OP_V_MED3_U32:
    case OP_V_MUL_LO_U32:
    case OP_V_MUL_U32_U24:
    case OP_V_MUL_I32_I24:
    case OP_V_MAD_U32_U24:
    case OP_V_MAD_I32_I24:
    case OP_V_MAD_U64_U32:
        return true;
    default:
        return false;
    }
}

// An intersection names its acceleration structure by address: 32-bit ones by the base in their
// descriptor (the structure's address shifted right by 8 in dword 0, its top bits in dword 1), 64-bit ones
// by the node address they take whole (the structure's address plus the node's offset; their descriptor's
// base is 0). The descriptors (TAG_BVH bits) that address is computed from, 0 if none.
u32 intersection_descriptors(const TagState& s, const RdnaInst& in) {
    Tag tags[2];
    if (in.op == OP_IMAGE_BVH64_INTERSECT_RAY) {
        // The first two address VGPRs; in non-sequential-address form the second is listed apart.
        u32 hi = in.mem.nsa_count ? in.mem.nsa_addr[0] : in.src[0].reg + 1;
        tags[0] = s.vgpr[in.src[0].reg & 255];
        tags[1] = s.vgpr[hi & 255];
    } else {
        tags[0] = s.sgpr[in.src[1].reg & 127];
        tags[1] = s.sgpr[(in.src[1].reg + 1) & 127];
    }
    u32 descriptors = 0;
    for (u32 i = 0; i < 2; i++)
        if (tag_kind(tags[i]) == TAG_BVH)
            descriptors |= bvh_descriptors(tags[i]);
    return descriptors;
}

// Ray tracing programs: the descriptors (TAG_BVH bits) an instruction's results are computed from. Address
// arithmetic (forms_addresses): its sources'. Loads: their address's, so that data loaded from an
// acceleration structure (child pointers, the bottom level structures' addresses in instance nodes) is of
// the structure too; buffers and other memory are not. Intersections: their structure's (the node pointers
// they return).
static u32 results_bvh_descriptors(const Translator& t, const TagState& s, const RdnaInst& in) {
    u32 first = 0, count = in.num_src;
    switch (in.enc) {
    case ENC_SMEM:
        if (in.op >= OP_S_BUFFER_LOAD_DWORD && in.op <= OP_S_BUFFER_LOAD_DWORDX16)
            return 0; // through a buffer's view
        count = 1;    // the address (soffset is an offset into the memory there)
        break;
    case ENC_GLOBAL:
        first = in.src[2].kind == OPND_SGPR ? 2 : 0; // the 64-bit base: saddr, else the address VGPRs
        count = 1;
        break;
    case ENC_MIMG:
        if (in.op != OP_IMAGE_BVH_INTERSECT_RAY && in.op != OP_IMAGE_BVH64_INTERSECT_RAY)
            return 0;
        return intersection_descriptors(s, in);
    default:
        if (!forms_addresses(in.op))
            return 0;
        break;
    }
    u32 descriptors = 0;
    for (u32 i = first; i < first + count && i < in.num_src; i++) {
        const RdnaOperand& o = in.src[i];
        for (u32 k = 0; k < (o.count ? o.count : 1u) && k < 16; k++)
            descriptors |= operand_bvh_descriptors(t, s, o, k);
    }
    return descriptors;
}

// Ray tracing programs: results computed from the descriptors `descriptors` (TAG_BVH bits) get TAG_BVH,
// and so do vector registers that keep values computed from the descriptors `kept` (by destination and
// register) in some lanes, where nothing else is known about them (lane masks aren't values).
static void bvh_results(TagState& s, const RdnaInst& in, u32 descriptors, const u32 (*kept)[16]) {
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& o = in.dst[d];
        if (writes_lane_mask(in, d) || is_exec(o))
            continue;
        bool scalar = o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL);
        if (!scalar && o.kind != OPND_VGPR)
            continue;
        for (u32 k = 0; k < (o.count ? o.count : 1u) && k < 16; k++) {
            Tag& tag = scalar ? s.sgpr[(o.reg + k) & 127] : s.vgpr[(o.reg + k) & 255];
            u32 bits = descriptors | (scalar ? 0 : kept[d][k]);
            if (bits && (tag == TAG_NONE || tag_kind(tag) == TAG_BVH))
                tag = bvh_union(tag, make_tag(TAG_BVH, bits));
        }
    }
}

// Descriptor operands: registers the instruction reads as a descriptor whose paths bring loaded
// descriptor dwords of one table, and on others plain data in all of them (see
// TagState::loaded_source_sgpr), hold those dwords here. A descriptor with only some of its dwords
// replaced on a path is a changed one, which stays refused.
static void promote_descriptor(TagState& s, const RdnaOperand& o) {
    if (o.kind != OPND_SGPR)
        return;
    u32 count = o.count ? o.count : 1u;
    Tag first = loaded_source(s, o.reg);
    for (u32 i = 0; i < count; i++) {
        u32 reg = (o.reg + i) & 127;
        u64 bit = 1ull << (reg % 64);
        Tag source = loaded_source(s, reg);
        if (s.sgpr[reg] != TAG_NONE || !heap_loaded(source) || (s.constant_known[reg / 64] & bit) ||
            (s.sampler_known[reg / 64] & bit) || (tag_payload(source) & 1) != (tag_payload(first) & 1) ||
            heap_parameter(source) != heap_parameter(first))
            return;
    }
    for (u32 i = 0; i < count; i++)
        s.sgpr[(o.reg + i) & 127] = loaded_source(s, o.reg + i);
}

void tags_prepare(TagState& s, const RdnaInst& in) {
    if (in.enc == ENC_MIMG) {
        promote_descriptor(s, in.src[1]);
        if (in.op >= OP_IMAGE_SAMPLE) // the others name no sampler, whatever the sampler field holds
            promote_descriptor(s, in.src[2]);
    } else if (in.enc == ENC_MUBUF || in.enc == ENC_MTBUF) {
        promote_descriptor(s, in.src[1]);
    } else if (in.enc == ENC_SMEM && in.op >= OP_S_BUFFER_LOAD_DWORD && in.op <= OP_S_BUFFER_LOAD_DWORDX16) {
        promote_descriptor(s, in.src[0]);
    }
}

void tags_transfer(const Translator& t, TagState& s, const RdnaInst& in, u32 inst_idx) {
    tags_prepare(s, in);
    // A three-XOR swap moves tags and constants as a whole; folding its steps one by one would undo it.
    bool swap = inst_idx != ~0u && t.xor_swap_role && t.xor_swap_role[inst_idx] != 0;
    u32 folded = 0;
    bool fold = !swap && fold_scalar(s, in, &folded);
    bool neutral[2] = {t.exact && !swap && result_neutral(s, in, 0),
                       t.exact && !swap && result_neutral(s, in, 1)};
    if (!t.ray_tracing) {
        transfer(t, s, in, inst_idx);
    } else {
        // Vector registers written under a partial EXEC keep their values in the other lanes: values
        // computed from descriptors stay so (with what the write adds).
        u32 bvh = !copies_tags(t, s, in, inst_idx) ? results_bvh_descriptors(t, s, in) : 0;
        bool partial = !s.exec_full || in.op == OP_V_WRITELANE_B32;
        u32 kept[2][16] = {};
        for (u32 d = 0; d < 2 && partial; d++) {
            const RdnaOperand& o = in.dst[d];
            for (u32 k = 0; o.kind == OPND_VGPR && k < (o.count ? o.count : 1u) && k < 16; k++) {
                Tag old = s.vgpr[(o.reg + k) & 255];
                kept[d][k] = tag_kind(old) == TAG_BVH ? bvh_descriptors(old) : 0;
            }
        }
        transfer(t, s, in, inst_idx);
        if (writes_destination(in))
            bvh_results(s, in, bvh, kept);
    }
    if (fold)
        set_constant(s, in.dst[0], 0, folded);
    // Exact lanes: EXEC is a mask whatever was written to it (data is converted on the way in), and
    // masks have no constant value (the broadcast form differs from lane to lane).
    if (t.exact) {
        for (u32 d = 0; d < 2; d++) {
            const RdnaOperand& o = in.dst[d];
            if (o.kind != OPND_SGPR && !(o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL))
                continue;
            for (u32 k = 0; k < (o.count ? o.count : 1u); k++) {
                u32 reg = (o.reg + k) & 127;
                if (reg == SRC_EXEC_LO)
                    s.sgpr[reg] = mask_tag(t, 0);
                else if (reg == SRC_EXEC_HI)
                    s.sgpr[reg] = mask_tag(t, 1);
                if (tag_kind(s.sgpr[reg]) == TAG_MASK) {
                    s.constant_known[reg / 64] &= ~(1ull << (reg % 64));
                    s.sampler_known[reg / 64] &= ~(1ull << (reg % 64));
                }
                else if (d == 0 && k < 2 && neutral[k])
                    s.neutral[reg / 64] |= 1ull << (reg % 64);
            }
        }
    }
    // A new EXEC: vector constants written from now on hold only in its lanes (see vgpr_constant).
    const RdnaOperand& src = in.src[0];
    bool move = in.op == (t.wave32 ? OP_S_MOV_B32 : OP_S_MOV_B64);
    if (writes_exec(in)) {
        bool whole = in.dst[0].kind == OPND_SPECIAL && in.dst[0].reg == SRC_EXEC_LO;
        bool saved = whole && s.exec_saved && src.kind == OPND_SGPR && src.reg + 1 == s.exec_saved;
        u32 version = inst_idx != ~0u ? inst_idx + 1 : 0x7FFFFFFFu;
        if (saved && move) {
            // The saved EXEC again: what was written in its whole quads was written in its lanes.
            version = s.exec_saved_version;
            for (u32 r = 0; r < 256 && s.exec_quads; r++)
                if (s.vgpr_exec[r] == s.exec_version)
                    s.vgpr_exec[r] = version;
        }
        s.exec_quads = saved && in.op == (t.wave32 ? OP_S_WQM_B32 : OP_S_WQM_B64);
        s.exec_full = false;
        s.exec_version = version;
    } else if (move && in.dst[0].kind == OPND_SGPR && src.kind == OPND_SPECIAL && src.reg == SRC_EXEC_LO) {
        s.exec_saved = in.dst[0].reg + 1;
        s.exec_saved_version = s.exec_version;
        s.exec_quads = false;
    }
}

const Gfx7Use* find_gfx7_use(const Translator& t, u32 at) {
    const Gfx7Use* uses = (const Gfx7Use*)(t.code + t.code_size + t.info->gfx7_images * sizeof(Gfx7Image));
    for (u32 i = 0; i < t.info->gfx7_uses; i++)
        if (at - uses[i].at < uses[i].dwords)
            return &uses[i];
    return nullptr;
}

// The tag of a root parameter's user data dword.
static Tag parameter_tag(const UserDataParameter& p, u32 parameter, u32 part) {
    switch (p.kind) {
    case USER_DATA_RESOURCE_TABLE:
        return part == 0 ? make_tag(TAG_HEAP, HEAP_RESOURCES | (parameter << 1)) : TAG_NONE;
    case USER_DATA_SAMPLER_TABLE:
        return part == 0 ? make_tag(TAG_HEAP, HEAP_SAMPLERS | (parameter << 1)) : TAG_NONE;
    case USER_DATA_ROOT_CBV:
    case USER_DATA_ROOT_SRV:
    case USER_DATA_ROOT_UAV:
        return part == 1 ? make_tag(TAG_ROOT_HI, parameter) : TAG_NONE;
    default:
        return TAG_NONE;
    }
}

static Tag user_data_tag(const ShaderInfo& info, u32 dword) {
    for (u32 i = 0; i < info.parameter_count; i++)
        if (dword - info.parameters[i].sgpr < info.parameters[i].dwords)
            return parameter_tag(info.parameters[i], i, dword - info.parameters[i].sgpr);
    return TAG_NONE;
}

static void transfer(const Translator& t, TagState& s, const RdnaInst& in, u32 inst_idx) {
    u32 value;
    if (inst_idx != ~0u && t.xor_swap_role) {
        u8 role = t.xor_swap_role[inst_idx];
        if (role != SWAP_NONE && role != SWAP_STEP) {
            // The whole swap happens here: the source that is not the destination is the register
            // exchanged with it, dword by dword.
            const RdnaOperand& other = in.src[0].reg == in.dst[0].reg ? in.src[1] : in.src[0];
            u32 width = in.op == OP_S_XOR_B64 ? 2 : 1;
            for (u32 part = 0; part < width; part++) {
                u32 a = (in.dst[0].reg + part) & 127, b = (other.reg + part) & 127;
                Tag st = s.sgpr[a];
                s.sgpr[a] = s.sgpr[b];
                s.sgpr[b] = st;
                u16 sd = s.descriptor[a];
                s.descriptor[a] = s.descriptor[b];
                s.descriptor[b] = sd;
                u32 sv = s.constant[a];
                s.constant[a] = s.constant[b];
                s.constant[b] = sv;
                s.unwritten[a / 64] &= ~(1ull << (a % 64));
                s.unwritten[b / 64] &= ~(1ull << (b % 64));
                u64 ka = (s.constant_known[a / 64] >> (a % 64)) & 1ull;
                u64 kb = (s.constant_known[b / 64] >> (b % 64)) & 1ull;
                s.constant_known[a / 64] =
                    (s.constant_known[a / 64] & ~(1ull << (a % 64))) | (kb << (a % 64));
                s.constant_known[b / 64] =
                    (s.constant_known[b / 64] & ~(1ull << (b % 64))) | (ka << (b % 64));
                swap_bits(s.sampler_known, a, b);
                swap_bits(s.sampler_conflict, a, b);
                swap_bits(s.lane_index, a, b);
                swap_bits(s.source_conflict_sgpr, a, b);
                Tag ss = s.loaded_source_sgpr[a];
                s.loaded_source_sgpr[a] = s.loaded_source_sgpr[b];
                s.loaded_source_sgpr[b] = ss;
                u64 na = (s.neutral[a / 64] >> (a % 64)) & 1ull;
                u64 nb = (s.neutral[b / 64] >> (b % 64)) & 1ull;
                s.neutral[a / 64] = (s.neutral[a / 64] & ~(1ull << (a % 64))) | (nb << (a % 64));
                s.neutral[b / 64] = (s.neutral[b / 64] & ~(1ull << (b % 64))) | (na << (b % 64));
            }
            return;
        }
        if (role == SWAP_STEP)
            return;
    }
    // A register only read keeps what is known about it.
    if (!writes_destination(in))
        return;
    switch (in.op) {
    case OP_V_MOVRELD_B32:
    case OP_V_MOVRELS_B32:
    case OP_V_MOVRELSD_B32:
    case OP_V_MOVRELSD_2_B32: {
        // A dynamic destination may write any allocated register at or above its base. Forget
        // the static facts for all candidates, not just for the register named in the encoding.
        const RdnaOperand& dst = in.dst[0];
        u32 end = relative_vgpr_dst(in.op) ? t.vgpr_count : (dst.reg < t.vgpr_count ? dst.reg + 1u : 0u);
        for (u32 r = dst.reg; r < end; r++)
            set_tag(s, dst, r - dst.reg, TAG_NONE);
        return;
    }
    case OP_S_MOV_B32:
    case OP_S_CMOV_B32: {
        // (With exact lanes, the emitter refuses conditional moves between masks and data.)
        Tag tag = is_exec(in.src[0]) ? mask_tag(t, in.src[0].reg == SRC_EXEC_HI ? 1u : 0u) : tag_of(s, in.src[0]);
        if (native_wave64(t) && tag_kind(tag) == TAG_MASK)
            tag = TAG_NONE;
        u32 descriptor = descriptor_of(s, in.src[0]);
        bool known = constant_of(s, in.src[0], 0, &value);
        if (in.op == OP_S_CMOV_B32) {
            conditional_move(s, in.dst[0], 0, tag, descriptor, known, value);
            return;
        }
        set_tag(s, in.dst[0], 0, tag);
        set_descriptor(s, in.dst[0], 0, descriptor);
        move_source(s, in.dst[0], in.src[0]);
        if (known)
            set_constant(s, in.dst[0], 0, value);
        return;
    }
    case OP_V_MOV_B32:
    case OP_V_READFIRSTLANE_B32: {
        bool raw = plain_vector_move(in);
        u32 cv = 0;
        clear_spill(t, s, in.dst[0], 0);
        set_tag(s, in.dst[0], 0, raw ? vector_tag(t, tag_of(s, in.src[0])) : TAG_NONE);
        set_descriptor(s, in.dst[0], 0, raw ? descriptor_of(s, in.src[0]) : NO_DESCRIPTOR);
        if (raw)
            move_source(s, in.dst[0], in.src[0]);
        if (!t.exact && is_exec(in.src[0]))
            set_tag(s, in.dst[0], 0, make_tag(TAG_MASK, 0));
        if (raw && eval_const_u32(s, in.src[0], TYPE_32, 0, &cv))
            set_any_constant(s, in.dst[0], 0, cv);
        return;
    }
    case OP_V_CUBEID_F32:
        clear_spill(t, s, in.dst[0], 0);
        set_tag(s, in.dst[0], 0, make_tag(TAG_CUBE_FACE, 0));
        set_descriptor(s, in.dst[0], 0, NO_DESCRIPTOR);
        return;
    case OP_V_FMAC_F32:
    case OP_V_MAC_F32:
    case OP_V_FMA_F32:
    case OP_V_MAD_F32:
    case OP_V_FMAMK_F32:
    case OP_V_MADMK_F32: {
        // index * 8 + face: the face of a cube in a cube array, as cube sampling takes it.
        bool accumulate = in.op == OP_V_FMAC_F32 || in.op == OP_V_MAC_F32;
        Tag addend = accumulate ? tag_of(s, in.dst[0]) : tag_of(s, in.src[2]);
        bool cube = tag_kind(addend) == TAG_CUBE_FACE &&
                    (cube_index_scale(s, in.src[0]) || cube_index_scale(s, in.src[1]));
        clear_spill(t, s, in.dst[0], 0);
        set_tag(s, in.dst[0], 0, cube ? make_tag(TAG_CUBE_FACE, 1) : TAG_NONE);
        set_descriptor(s, in.dst[0], 0, NO_DESCRIPTOR);
        return;
    }
    case OP_V_ADD_F32: {
        // Constant index * 8 + face (see cube_index_offset).
        bool cube = (tag_kind(tag_of(s, in.src[0])) == TAG_CUBE_FACE && cube_index_offset(s, in.src[1])) ||
                    (tag_kind(tag_of(s, in.src[1])) == TAG_CUBE_FACE && cube_index_offset(s, in.src[0]));
        clear_spill(t, s, in.dst[0], 0);
        set_tag(s, in.dst[0], 0, cube ? make_tag(TAG_CUBE_FACE, 1) : TAG_NONE);
        set_descriptor(s, in.dst[0], 0, NO_DESCRIPTOR);
        return;
    }
    case OP_V_SWAP_B32: {
        // Both registers change; under a partial EXEC neither holds one value, so forget both. Swapped
        // as they are, a loaded dword's address may end up in either (see merged_tag).
        Tag a = tag_of(s, in.dst[0]), b = tag_of(s, in.src[0]);
        Tag either = heap_loaded(a) || heap_loaded(b) ? merged_tag(a, b) : TAG_NONE;
        clear_spill(t, s, in.dst[0], 0);
        clear_spill(t, s, in.src[0], 0);
        set_tag(s, in.dst[0], 0, either);
        set_tag(s, in.src[0], 0, either);
        return;
    }
    case OP_S_MOVK_I32:
        set_tag(s, in.dst[0], 0, TAG_NONE);
        set_descriptor(s, in.dst[0], 0, NO_DESCRIPTOR);
        set_constant(s, in.dst[0], 0, (u32)(s32)in.simm16);
        return;
    case OP_S_CMOVK_I32:
        conditional_move(s, in.dst[0], 0, TAG_NONE, NO_DESCRIPTOR, true, (u32)(s32)in.simm16);
        return;
    case OP_S_ADDK_I32: {
        // Adds to the register in place: a constant stays one, an offset stays one; a loaded descriptor
        // dword becomes a value (see carried), and so does a mask.
        set_descriptor(s, in.dst[0], 0, NO_DESCRIPTOR);
        bool known = constant_of(s, in.dst[0], 0, &value);
        Tag tag = carried(tag_of(s, in.dst[0]), TAG_NONE);
        set_tag(s, in.dst[0], 0, tag_kind(tag) == TAG_MASK ? TAG_NONE : tag);
        if (known)
            set_constant(s, in.dst[0], 0, value + (u32)(s32)in.simm16);
        return;
    }
    case OP_S_SWAPPC_B64: // the fetch subroutine: the return address, and the inputs it loads
        for (u32 i = 0; i < 2; i++) {
            set_tag(s, in.dst[0], i, TAG_NONE);
            set_descriptor(s, in.dst[0], i, NO_DESCRIPTOR);
        }
        set_constant(s, in.dst[0], 0, in.offset + 4);
        set_constant(s, in.dst[0], 1, 0u);
        if (t.info->gfx7_uses) { // it comes back with the packed table's address
            set_tag(s, in.dst[0], 0, make_tag(TAG_HEAP, HEAP_RESOURCES));
            set_descriptor(s, in.dst[0], 0, 0);
        } else if (t.info->gfx7) { // with the address of the root data in memory
            set_tag(s, in.dst[0], 0, make_tag(TAG_USER_DATA, 0));
        }
        for (u32 i = 0; i < t.info->element_count; i++)
            for (u32 c = 0; c < t.info->fetch_components[i]; c++) {
                u32 r = (t.info->fetch_vgpr[i] + c) & 255;
                s.vgpr[r] = TAG_NONE;
                s.vgpr_const[r] = false;
            }
        return;
    case OP_S_GETPC_B64:
        set_tag(s, in.dst[0], 0, make_tag(TAG_PC, 0));
        set_tag(s, in.dst[0], 1, TAG_NONE);
        set_descriptor(s, in.dst[0], 0, NO_DESCRIPTOR);
        set_descriptor(s, in.dst[0], 1, NO_DESCRIPTOR);
        set_constant(s, in.dst[0], 0, in.offset + 4);
        set_constant(s, in.dst[0], 1, 0u);
        return;
    case OP_V_READLANE_B32: {
        Tag rt = TAG_NONE;
        u32 rd = NO_DESCRIPTOR;
        u32 slot, lane;
        if (spill_access(t, in, inst_idx, &slot, &lane)) {
            rt = s.spill_tag[slot][lane];
            rd = s.spill_desc[slot][lane];
        } else if (in.src[0].kind == OPND_VGPR) {
            rt = tag_of(s, in.src[0]);
        }
        set_tag(s, in.dst[0], 0, rt);
        set_descriptor(s, in.dst[0], 0, rd);
        if (in.src[0].kind == OPND_VGPR && !spill_access(t, in, inst_idx, &slot, &lane))
            move_source(s, in.dst[0], in.src[0]);
        return;
    }
    case OP_V_WRITELANE_B32: {
        if (in.dst[0].kind == OPND_VGPR) {
            u32 r = in.dst[0].reg & 255;
            u32 slot, lane;
            if (spill_access(t, in, inst_idx, &slot, &lane)) {
                s.spill_tag[slot][lane] = tag_of(s, in.src[0]);
                s.spill_desc[slot][lane] = (u16)descriptor_of(s, in.src[0]);
            } else {
                clear_spill(t, s, in.dst[0], 0);
            }
            s.vgpr[r] = TAG_NONE;
            s.vgpr_const[r] = false;
        }
        return;
    }
    case OP_S_MOV_B64:
    case OP_S_CMOV_B64: {
        u32 values[2];
        bool constant = constant_of(s, in.src[0], 0, &values[0]) && constant_of(s, in.src[0], 1, &values[1]);
        bool mask = mask_source(t, s, in.src[0]);
        Tag tags[2];
        u32 descriptors[2];
        for (u32 i = 0; i < 2; i++) {
            // With exact lanes each dword keeps its own form (EXEC's are masks by their tags).
            tags[i] = mask && !t.exact ? make_tag(TAG_MASK, 0) : tag_of(s, in.src[0], i);
            descriptors[i] = descriptor_of(s, in.src[0], i);
        }
        for (u32 i = 0; i < 2; i++) {
            if (in.op == OP_S_CMOV_B64) {
                conditional_move(s, in.dst[0], i, tags[i], descriptors[i], constant, values[i]);
                continue;
            }
            set_tag(s, in.dst[0], i, tags[i]);
            set_descriptor(s, in.dst[0], i, descriptors[i]);
            if (constant)
                set_constant(s, in.dst[0], i, values[i]);
        }
        return;
    }
    case OP_S_BFM_B64: {
        u32 a = 0, b = 0;
        bool ok =
            eval_const_u32(s, in.src[0], TYPE_32, 0, &a) && eval_const_u32(s, in.src[1], TYPE_32, 0, &b);
        u64 v = ok ? ((((u64)1 << (a & 63u)) - 1ull) << (b & 63u)) : 0ull;
        for (u32 i = 0; i < 2; i++) {
            set_tag(s, in.dst[0], i, TAG_NONE);
            set_descriptor(s, in.dst[0], i, NO_DESCRIPTOR);
            if (ok)
                set_constant(s, in.dst[0], i, (u32)(v >> (32 * i)));
        }
        return;
    }
    case OP_S_BITSET0_B32:
    case OP_S_BITSET1_B32: {
        // These update the destination in place. Editing the buffer stride
        // (bits 16..29 of word 1) leaves the root address unchanged.
        Tag old = tag_of(s, in.dst[0]);
        if (tag_kind(old) == TAG_ROOT_HI && constant_of(s, in.src[0], 0, &value) &&
            (value & 31) >= 16 && (value & 31) < 30) {
            set_tag(s, in.dst[0], 0, old);
            set_descriptor(s, in.dst[0], 0, NO_DESCRIPTOR);
            return;
        }
        break;
    }
    case OP_S_ADD_U32:
    case OP_S_ADD_I32:
    case OP_S_OR_B32:
    case OP_S_AND_B32:
    case OP_S_BFE_U32:
    case OP_S_LSHL1_ADD_U32:
    case OP_S_LSHL2_ADD_U32:
    case OP_S_LSHL3_ADD_U32:
    case OP_S_LSHL4_ADD_U32:
    case OP_S_ADDC_U32:
    case OP_S_SUB_U32:
    case OP_S_SUB_I32:
    case OP_V_ADD_NC_U32:
    case OP_V_OR_B32:
    case OP_V_LSHL_ADD_U32:
    case OP_V_ADD3_U32: {
        clear_spill(t, s, in.dst[0], 0);
        Tag a = tag_of(s, in.src[0]), b = tag_of(s, in.src[1]);
        if (descriptor_edit(t, s, in)) {
            u32 descriptor = descriptor_of(s, in.src[0]);
            set_tag(s, in.dst[0], 0, a | HEAP_EDITED);
            set_descriptor(s, in.dst[0], 0, descriptor);
            return;
        }
        if (tag_kind(a) == TAG_MASK || tag_kind(b) == TAG_MASK) {
            bool keep_mask = !native_wave64(t) && (in.op == OP_S_AND_B32 || in.op == OP_S_OR_B32);
            set_tag(s, in.dst[0], 0, keep_mask ? make_tag(TAG_MASK, 0) : TAG_NONE);
            return;
        }
        // Cube faces are floats: integer arithmetic on them makes something else.
        set_tag(s, in.dst[0], 0,
                tag_kind(a) == TAG_CUBE_FACE || tag_kind(b) == TAG_CUBE_FACE ? TAG_NONE : carried(a, b));
        set_descriptor(s, in.dst[0], 0, NO_DESCRIPTOR);
        // Scalar results are folded in tags_transfer; vector ones here (texel offsets are built so).
        u32 va = 0, vb = 0;
        bool vector = in.op == OP_V_ADD_NC_U32 || in.op == OP_V_OR_B32;
        if (vector && !in.has_sdwa && !in.has_dpp && !in.clamp &&
            eval_const_u32(s, in.src[0], TYPE_32, 0, &va) && eval_const_u32(s, in.src[1], TYPE_32, 0, &vb))
            set_any_constant(s, in.dst[0], 0, in.op == OP_V_ADD_NC_U32 ? va + vb : va | vb);
        return;
    }
    case OP_S_LSHL_B32:
    case OP_S_LSHR_B32:
    case OP_S_PACK_LL_B32_B16:
    case OP_S_PACK_LH_B32_B16:
    case OP_S_PACK_HH_B32_B16:
        set_tag(s, in.dst[0], 0, TAG_NONE);
        set_descriptor(s, in.dst[0], 0, NO_DESCRIPTOR);
        return;
    case OP_S_CSELECT_B32:
    case OP_S_CSELECT_B64:
        if (!mask_source(t, s, in.src[0]) && !mask_source(t, s, in.src[1]) && !is_exec_or_vcc(in.dst[0])) {
            // Either value: what both have, as at a join. Two descriptors' dwords stay addresses (the
            // instruction copies them, see selects_descriptors), and so do two table addresses (read
            // as they are); a descriptor dword with anything else is read as its value.
            bool descriptors = selects_descriptors(s, in);
            u32 parts = in.dst[0].count;
            Tag tags[2];
            u32 descriptors_at[2], values[2];
            bool known[2];
            for (u32 i = 0; i < parts; i++) {
                Tag a = tag_of(s, in.src[0], i), b = tag_of(s, in.src[1], i);
                bool tables =
                    tag_kind(a) == TAG_HEAP && tag_kind(b) == TAG_HEAP && !heap_loaded(a) && !heap_loaded(b);
                tags[i] = descriptors || tables ? merged_tag(a, b) : TAG_NONE;
                u32 da = descriptor_of(s, in.src[0], i), db = descriptor_of(s, in.src[1], i);
                descriptors_at[i] = tags[i] != TAG_NONE && da == db && same_table(a, b) ? da : NO_DESCRIPTOR;
                u32 va = 0, vb = 0;
                known[i] = constant_of(s, in.src[0], i, &va) && constant_of(s, in.src[1], i, &vb) && va == vb;
                values[i] = va;
            }
            for (u32 i = 0; i < parts; i++) {
                set_tag(s, in.dst[0], i, tags[i]);
                set_descriptor(s, in.dst[0], i, descriptors_at[i]);
                if (known[i])
                    set_constant(s, in.dst[0], i, values[i]);
            }
            return;
        }
        [[fallthrough]];
    case OP_S_AND_B64:
    case OP_S_OR_B64:
    case OP_S_XOR_B64:
    case OP_S_ANDN2_B64:
    case OP_S_ORN2_B64:
    case OP_S_NAND_B64:
    case OP_S_NOR_B64:
    case OP_S_XNOR_B64:
    case OP_S_NOT_B64:
    case OP_S_WQM_B64:
    case OP_S_BITREPLICATE_B64_B32:
    case OP_S_ANDN2_B32:
    case OP_S_ORN2_B32:
    case OP_S_XOR_B32:
    case OP_S_NAND_B32:
    case OP_S_NOR_B32:
    case OP_S_XNOR_B32:
    case OP_S_NOT_B32:
    case OP_S_WQM_B32: {
        // With exact lanes, bit replication (of wave32 masks into wave64 ones) works on data: a mask
        // source is read as its bits, and the result is bits.
        bool sources = mask_source(t, s, in.src[0]) || (in.num_src > 1 && mask_source(t, s, in.src[1]));
        bool mask = mask_destination(t, in.dst[0]) || in.op == OP_S_WQM_B64 || in.op == OP_S_WQM_B32 ||
                    (in.op == OP_S_BITREPLICATE_B64_B32 ? !t.exact : sources);
        u32 parts = in.dst[0].count;
        if (native_wave64(t) && parts == 1)
            mask = false;
        for (u32 i = 0; i < parts; i++) {
            set_tag(s, in.dst[0], i, mask ? mask_tag(t, i) : TAG_NONE);
            set_descriptor(s, in.dst[0], i, NO_DESCRIPTOR);
        }
        return;
    }
    case OP_S_LOAD_DWORD:
    case OP_S_LOAD_DWORDX2:
    case OP_S_LOAD_DWORDX4:
    case OP_S_LOAD_DWORDX8:
    case OP_S_LOAD_DWORDX16: {
        Tag base = tag_of(s, in.src[0], 0);
        Tag hi = tag_of(s, in.src[0], 1);
        Tag result = TAG_NONE;
        u32 first = NO_DESCRIPTOR, slot = 32;
        // Loads through a loaded descriptor read the memory it points to: plain values (emission fails
        // on them).
        bool null_soffset = in.src[1].kind == OPND_SPECIAL && in.src[1].reg == SRC_NULL;
        if (tag_kind(base) == TAG_HEAP && !heap_loaded(base) && t.info->gfx7_uses && null_soffset) {
            for (u32 i = 0; i < in.dst[0].count; i++) {
                u32 at = (u32)in.mem.offset / 4 + i;
                const Gfx7Use* use = find_gfx7_use(t, at);
                set_tag(s, in.dst[0], i,
                        use ? (Tag)(parameter_tag(t.info->parameters[use->parameter], use->parameter, 0) |
                                    HEAP_LOADED)
                            : TAG_NONE);
                set_descriptor(s, in.dst[0], i, use ? use->index : NO_DESCRIPTOR);
            }
            return;
        }
        if (tag_kind(base) == TAG_HEAP && !heap_loaded(base)) {
            // Descriptors from the heap: each register holds its own byte address.
            result = (Tag)(base | HEAP_LOADED);
            // At a known place when loaded from the table's start with a constant offset.
            slot = (tag_payload(base) & 1) == HEAP_SAMPLERS ? 16 : 32;
            u32 at = descriptor_of(s, in.src[0]);
            if (at != NO_DESCRIPTOR && null_soffset && in.mem.offset >= 0)
                first = at * slot + (u32)in.mem.offset;
        }
        if (tag_kind(base) == TAG_USER_DATA && null_soffset && in.mem.offset >= 0) {
            for (u32 i = 0; i < in.dst[0].count; i++) {
                Tag tag = user_data_tag(*t.info, CONSOLE_GFX7_USER_SGPRS + (u32)in.mem.offset / 4 + i);
                set_tag(s, in.dst[0], i, tag);
                set_descriptor(s, in.dst[0], i, tag_kind(tag) == TAG_HEAP ? 0 : NO_DESCRIPTOR);
            }
            return;
        }
        // Vertex buffer descriptors are 16 bytes: a load can cover several (s_load_dwordx8 at 0x20 =
        // slots 2 and 3), so each dword is tagged with the slot it belongs to.
        bool vb_table =
            tag_kind(base) == TAG_VB_TABLE && null_soffset && in.mem.offset >= 0 && in.mem.offset % 16 == 0;
        (void)hi;
        for (u32 i = 0; i < in.dst[0].count; i++) {
            Tag tag = vb_table ? make_tag(TAG_VB_DESC, ((u32)in.mem.offset + 4 * i) / 16) : result;
            set_tag(s, in.dst[0], i, tag);
            set_descriptor(s, in.dst[0], i, first == NO_DESCRIPTOR ? NO_DESCRIPTOR : (first + 4 * i) / slot);
        }
        return;
    }
    default:
        break;
    }
    // A code address plus a per-lane offset (an index into constant data in the code) stays a code
    // address: translated code holds code addresses as offsets into the program, whose high dword is 0,
    // so the carry and the high dword it goes into don't matter.
    bool code_address = false;
    if (in.op == OP_V_ADD_CO_U32 && !in.has_sdwa && !in.has_dpp && !in.clamp) {
        Tag a = tag_of(s, in.src[0]), b = tag_of(s, in.src[1]);
        code_address = (tag_kind(a) == TAG_PC && b == TAG_NONE) || (tag_kind(b) == TAG_PC && a == TAG_NONE);
    }
    // The first lane set in a mask (before the write, which may be over the mask).
    bool lane_of_mask = (in.op == OP_S_FF1_I32_B64 || in.op == OP_S_FF1_I32_B32) &&
                        (is_exec(in.src[0]) || tag_kind(tag_of(s, in.src[0])) == TAG_MASK);
    // Compares and saveexec write masks; everything else writes plain values.
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& dst = in.dst[d];
        if (dst.kind == OPND_NONE)
            continue;
        bool mask = writes_lane_mask(in, d);
        u32 count = (mask && t.wave32) ? 1 : dst.count;
        for (u32 i = 0; i < count; i++) {
            clear_spill(t, s, dst, i);
            set_tag(s, dst, i, mask ? mask_tag(t, i) : TAG_NONE);
            set_descriptor(s, dst, i, NO_DESCRIPTOR);
        }
    }
    if (code_address)
        set_tag(s, in.dst[0], 0, make_tag(TAG_PC, 0));
    if (lane_of_mask && in.dst[0].kind == OPND_SGPR)
        s.lane_index[(in.dst[0].reg & 127) / 64] |= 1ull << ((in.dst[0].reg & 127) % 64);
}

// A register's tag where paths join: what both paths agree on (merged_tag; `converting` as there). With
// exact lanes, also a mask on one path and data on another join as data: the paths bringing the mask
// convert it to its bits on the way (edge_converts; conversions either way lose nothing in whole desktop
// waves of 32 lanes, and data is what other uses read registers as). Except where the data path has all
// bits clear or all set (`neutral`), which is the same value in both forms: then the join is a mask.
static Tag merge_tag(const Translator& t, Tag into, Tag from, bool into_neutral, bool from_neutral,
                     bool converting) {
    if (t.exact && into != from) {
        bool into_mask = tag_kind(into) == TAG_MASK, from_mask = tag_kind(from) == TAG_MASK;
        if (into_mask && !from_mask && from_neutral)
            return into;
        if (from_mask && !into_mask && into_neutral)
            return from;
    }
    return merged_tag(into, from, converting);
}

// Lowers `into` to `joined`; whether it changed.
static bool lower_tag(Tag& into, Tag joined) {
    if (joined == into)
        return false;
    into = joined;
    return true;
}

bool edge_converts(const Translator& t, Tag out, Tag entry) {
    return t.exact && tag_kind(out) == TAG_MASK && tag_kind(entry) != TAG_MASK;
}

// Registers with all bits clear or all set, or none written yet (0 in the translation).
bool sgpr_neutral(const TagState& s, u32 reg) {
    u32 value;
    reg &= 127;
    if ((s.unwritten[reg / 64] | s.neutral[reg / 64]) & (1ull << (reg % 64)))
        return true;
    return sgpr_constant(s, reg, &value) && (value == 0 || value == 0xFFFFFFFFu);
}

// Registers that hold loaded dwords where a block starts until a join makes them values (see analyze_tags):
// a bit per SGPR and per VGPR.
struct JoinValues {
    u64 sgpr[2];
    u64 vgpr[4];
};

// What SGPR `reg` brings to a join where it is read as a sampler (see TagState::sampler_known).
enum SamplerClass : u8 { SAMPLER_PLAIN, SAMPLER_KNOWN, SAMPLER_CONFLICT };
static SamplerClass sampler_class(const TagState& s, u32 reg) {
    u64 bit = 1ull << (reg % 64);
    if (s.sampler_known[reg / 64] & bit)
        return SAMPLER_KNOWN;
    Tag tag = s.sgpr[reg];
    if ((s.sampler_conflict[reg / 64] & bit) || (tag_kind(tag) != TAG_NONE && tag_kind(tag) != TAG_MASK))
        return SAMPLER_CONFLICT;
    return SAMPLER_PLAIN;
}

// Joins the sampler constants of `from` into `into` (before their tags join): a constant with a plain value
// stays the constant, two constants stay one where they agree. Whether that changed `into`.
static bool samplers_merge(TagState& into, const TagState& from) {
    bool changed = false;
    static_assert(TAG_NONE == 0 && TAG_MASK == 1 && sizeof(Tag) == 2);
    // A group of four tags whose upper three kind bits are clear cannot
    // implicitly conflict (only NONE/MASK). Plain+plain with no metadata
    // performs no writes; visit just the lanes that might change.
    for (u32 w = 0; w < 2; ++w) {
        u64 possible = into.sampler_known[w] | from.sampler_known[w] |
                       into.sampler_conflict[w] | from.sampler_conflict[w];
        for (u32 k = 0; k < 64; k += 4) {
            u64 a, b;
            memcpy(&a, into.sgpr + w * 64 + k, sizeof(a));
            memcpy(&b, from.sgpr + w * 64 + k, sizeof(b));
            if ((a | b) & 0xE000E000E000E000ull)
                possible |= 15ull << k;
        }
        while (possible) {
            u32 i = w * 64 + (u32)std::countr_zero(possible);
            possible &= possible - 1;
            SamplerClass a = sampler_class(into, i), b = sampler_class(from, i);
            SamplerClass joined = SAMPLER_CONFLICT;
            if (a == SAMPLER_PLAIN && b == SAMPLER_PLAIN)
                joined = SAMPLER_PLAIN;
            else if ((a == SAMPLER_KNOWN && b == SAMPLER_PLAIN) || (a == SAMPLER_PLAIN && b == SAMPLER_KNOWN) ||
                     (a == SAMPLER_KNOWN && b == SAMPLER_KNOWN && into.constant[i] == from.constant[i]))
                joined = SAMPLER_KNOWN;
            u64 bit = 1ull << (i % 64);
            u64 known = joined == SAMPLER_KNOWN ? bit : 0, conflict = joined == SAMPLER_CONFLICT ? bit : 0;
            if (joined == SAMPLER_KNOWN && a == SAMPLER_PLAIN && into.constant[i] != from.constant[i]) {
                into.constant[i] = from.constant[i]; // (not a constant of into's: its bit is clear)
                changed = true;
            }
            if ((into.sampler_known[i / 64] & bit) != known || (into.sampler_conflict[i / 64] & bit) != conflict) {
                into.sampler_known[i / 64] = (into.sampler_known[i / 64] & ~bit) | known;
                into.sampler_conflict[i / 64] = (into.sampler_conflict[i / 64] & ~bit) | conflict;
                changed = true;
            }
        }
    }
    return changed;
}

// Bulk form of sgpr_neutral for the two 64-register words. Neutral
// flags and unwritten registers win; only remaining known constants need
// their actual value checked.
static u64 neutral_word(const TagState& s, u32 w) {
    u64 bits = s.unwritten[w] | s.neutral[w];
    for (u64 known = s.constant_known[w] & ~bits; known; known &= known - 1) {
        u32 k = (u32)std::countr_zero(known);
        u32 v = s.constant[w * 64 + k];
        if (v == 0 || v == 0xFFFFFFFFu)
            bits |= 1ull << k;
    }
    return bits;
}

// Merges the state `from` (where a predecessor ends) into block `block`'s entry `into`; whether that changed
// it. Adds to `late` the registers that held a loaded dword on entry until this join made them a value.
static bool tags_merge(const Translator& t, TagState& into, const TagState& from, u32 block, JoinValues& late) {
    bool changed = false;
    // EXEC: still the starting one only if on both paths; a version of its own where they differ.
    if (into.exec_full && !from.exec_full) {
        into.exec_full = false;
        changed = true;
    }
    u32 joined = 0x80000000u | block;
    if (into.exec_version != from.exec_version && into.exec_version != joined) {
        into.exec_version = joined;
        changed = true;
    }
    if (into.exec_saved && (into.exec_saved != from.exec_saved || into.exec_quads != from.exec_quads ||
                            into.exec_saved_version != from.exec_saved_version)) {
        into.exec_saved = 0;
        changed = true;
    }
    // Sampler constants and slot indices first, while the tags still tell what each register holds.
    changed |= samplers_merge(into, from);
    for (u32 i = 0; i < 128; i++)
        if (into.descriptor[i] != NO_DESCRIPTOR &&
            (into.descriptor[i] != from.descriptor[i] || !same_table(into.sgpr[i], from.sgpr[i]))) {
            into.descriptor[i] = NO_DESCRIPTOR;
            changed = true;
        }
    for (u32 w = 0; w < 2; ++w) {
        u64 a = neutral_word(into, w), b = neutral_word(from, w);
        u64 neutral = a & b;
        for (u32 r = 0; r < 64; ++r) {
            u32 i = w * 64 + r;
            u64 bit = 1ull << r;
            Tag& tag = into.sgpr[i];
            // Identical tags cannot convert and merged_tag returns that tag.
            if (tag != from.sgpr[i]) {
                Tag v = merge_tag(t, tag, from.sgpr[i], (a & bit) != 0, (b & bit) != 0, true);
                if (join_converts(tag) && !heap_loaded(v))
                    late.sgpr[w] |= bit;
                changed |= lower_tag(tag, v);
            }
            if (tag_kind(tag) == TAG_MASK)
                neutral &= ~bit;
        }
        if (into.neutral[w] != neutral) {
            into.neutral[w] = neutral;
            changed = true;
        }
    }
    // Vector registers convert too (where a path holds a loaded dword and another a value, say a loop that
    // copies a descriptor's size into the lanes it is done with): every lane, as reads of a loaded dword
    // as a value do, lanes outside EXEC included (they may hold anything, and shadow reads stay in its
    // bounds whatever the address). Spill VGPRs hold their lanes' tags apart.
    for (u32 i = 0; i < 256; i++) {
        if (into.vgpr[i] == from.vgpr[i])
            continue;
        Tag joined_tag = merged_tag(into.vgpr[i], from.vgpr[i], t.spill_slot[i] == 0xFF);
        if (join_converts(into.vgpr[i]) && !heap_loaded(joined_tag))
            late.vgpr[i / 64] |= 1ull << (i % 64);
        changed |= lower_tag(into.vgpr[i], joined_tag);
    }
    for (u32 w = 0; w < 2; w++) {
        u64 unwritten = into.unwritten[w] & from.unwritten[w];
        if (unwritten != into.unwritten[w]) {
            into.unwritten[w] = unwritten;
            changed = true;
        }
    }
    // Loaded sources: a loaded dword joined with plain data stays the dword; dwords of different tables
    // conflict.
    for (u32 i = 0; i < 128 + 256; i++) {
        bool vector = i >= 128;
        u32 r = vector ? i - 128 : i;
        Tag& into_tag = vector ? into.loaded_source_vgpr[r] : into.loaded_source_sgpr[r];
        Tag from_tag = vector ? from.loaded_source_vgpr[r] : from.loaded_source_sgpr[r];
        u64* into_conflict = vector ? into.source_conflict_vgpr : into.source_conflict_sgpr;
        const u64* from_conflict = vector ? from.source_conflict_vgpr : from.source_conflict_sgpr;
        u64 bit = 1ull << (r % 64);
        bool conflict = ((into_conflict[r / 64] | from_conflict[r / 64]) & bit) != 0;
        Tag joined = into_tag;
        if (!conflict && from_tag != TAG_NONE) {
            if (into_tag == TAG_NONE)
                joined = from_tag;
            else if (same_table(into_tag, from_tag))
                joined = merged_tag(into_tag, from_tag);
            else
                conflict = true;
        }
        if (joined != into_tag) {
            into_tag = joined;
            changed = true;
        }
        if (conflict != ((into_conflict[r / 64] & bit) != 0)) {
            into_conflict[r / 64] ^= bit;
            changed = true;
        }
    }
    // Lane indices too.
    for (u32 w = 0; w < 2; w++) {
        u64 keep = into.lane_index[w] & from.lane_index[w];
        if (keep != into.lane_index[w]) {
            into.lane_index[w] = keep;
            changed = true;
        }
    }
    // Constants survive a join only where both paths agree.
    for (u32 w = 0; w < 2; w++) {
        u64 keep = into.constant_known[w] & from.constant_known[w];
        for (u64 known = keep; known; known &= known - 1) {
            u32 b = (u32)std::countr_zero(known);
            if (into.constant[w * 64 + b] != from.constant[w * 64 + b])
                keep &= ~(1ull << b);
        }
        if (keep != into.constant_known[w]) {
            into.constant_known[w] = keep;
            changed = true;
        }
    }
    for (u32 i = 0; i < 256; i++)
        if (into.vgpr_const[i] && (!from.vgpr_const[i] || into.vgpr_val[i] != from.vgpr_val[i] ||
                                   into.vgpr_exec[i] != from.vgpr_exec[i])) {
            into.vgpr_const[i] = false;
            changed = true;
        }
    for (u32 slot = 0; slot < t.spill_vgpr_count; slot++)
        for (u32 lane = 0; lane < 64; lane++) {
            if ((into.spill_desc[slot][lane] != from.spill_desc[slot][lane] ||
                 !same_table(into.spill_tag[slot][lane], from.spill_tag[slot][lane])) &&
                into.spill_desc[slot][lane] != NO_DESCRIPTOR) {
                into.spill_desc[slot][lane] = NO_DESCRIPTOR;
                changed = true;
            }
            changed |= lower_tag(
                into.spill_tag[slot][lane],
                merge_tag(t, into.spill_tag[slot][lane], from.spill_tag[slot][lane], false, false, true));
        }
    return changed;
}

static void tags_entry(const Translator& t, const ShaderInfo& info, TagState& s) {
    memset(&s, 0, sizeof(s));
    memset(s.descriptor, 0xFF, sizeof(s.descriptor));
    memset(s.spill_desc, 0xFF, sizeof(s.spill_desc));
    s.exec_full = true;
    for (u32 i = 0; i < info.parameter_count; i++) {
        const UserDataParameter& p = info.parameters[i];
        for (u32 part = 0; part < 2; part++) {
            Tag tag = parameter_tag(p, i, part);
            if (tag == TAG_NONE ||
                (info.gfx7 && p.sgpr + part >= (info.gfx7_uses ? info.user_sgprs : CONSOLE_GFX7_USER_SGPRS)))
                continue;
            s.sgpr[p.sgpr + part] = tag;
            if (tag_kind(tag) == TAG_HEAP)
                s.descriptor[p.sgpr + part] = 0;
        }
    }
    // Heap bases: no table (the place in the heap is unknown).
    if (info.resource_heap_sgpr != NO_HEAP_SGPR)
        s.sgpr[info.resource_heap_sgpr & 127] = make_tag(TAG_HEAP, HEAP_RESOURCES | (HEAP_NO_TABLE << 1));
    if (info.sampler_heap_sgpr != NO_HEAP_SGPR)
        s.sgpr[info.sampler_heap_sgpr & 127] = make_tag(TAG_HEAP, HEAP_SAMPLERS | (HEAP_NO_TABLE << 1));
    if (info.es_item_dwords) {
        // Geometry pipelines: the driver's own table, which says where the wave's ring starts (0 here).
        s.sgpr[8] = make_tag(TAG_VB_TABLE, 0);
        s.sgpr[9] = make_tag(TAG_VB_TABLE, 1);
    } else if (info.gfx7 && !info.gfx7_uses) {
        s.sgpr[0] = make_tag(TAG_USER_DATA, 0);
    } else if (info.stage == SHADER_VERTEX && !info.gfx7) {
        s.sgpr[0] = make_tag(TAG_VB_TABLE, 0);
        s.sgpr[1] = make_tag(TAG_VB_TABLE, 1);
    }
    s.sgpr[SRC_EXEC_LO] = mask_tag(t, 0);
    s.sgpr[SRC_EXEC_HI] = mask_tag(t, 1);
    if (!t.exact)
        s.sgpr[SRC_VCC_LO] = s.sgpr[SRC_VCC_HI] = make_tag(TAG_MASK, 0);
    // Exact lanes: the registers the program starts without a value in are 0 in the translation, the
    // same as a mask or as data (see merge_tag). Code joins paths that wrote a mask with paths that left
    // the register alone (and masks it with an empty EXEC there).
    if (t.exact && info.stage == SHADER_MESH) {
        // Mesh shaders start with the wave's place in the group (s3) and their user SGPRs; the console
        // driver's own registers among them (s8..s15) hold nothing translated code can have.
        for (u32 r = 0; r < SRC_EXEC_LO; r++)
            if (r != MESH_WAVE_INFO_SGPR && (r < CONSOLE_MESH_FIRST_ROOT_SGPR || r >= mesh_user_end(info)))
                s.unwritten[r / 64] |= 1ull << (r % 64);
    } else if (t.exact) {
        u32 inputs = info.user_sgprs;
        for (u32 bit = 0; bit < 4; bit++) // the group IDs, then the group's size
            inputs += (info.group_id_mask >> bit) & 1u;
        for (u32 r = inputs; r < SRC_EXEC_LO; r++)
            s.unwritten[r / 64] |= 1ull << (r % 64);
    }
}

// An operand of a scalar XOR that can take part in a swap: SGPRs or VCC (never EXEC), `width` dwords.
static bool xor_register(const RdnaOperand& o, u32 width, u32* reg) {
    bool vcc = o.kind == OPND_SPECIAL && (o.reg == SRC_VCC_LO || (o.reg == SRC_VCC_HI && width == 1));
    if (o.kind != OPND_SGPR && !vcc)
        return false;
    *reg = o.reg;
    return true;
}

// A scalar XOR of registers: destination, sources and width in dwords.
static bool xor_operands(const RdnaInst& in, u32* dst, u32* s0, u32* s1, u32* width) {
    if (in.op != OP_S_XOR_B32 && in.op != OP_S_XOR_B64)
        return false;
    *width = in.op == OP_S_XOR_B64 ? 2 : 1;
    return xor_register(in.dst[0], *width, dst) && xor_register(in.src[0], *width, s0) &&
           xor_register(in.src[1], *width, s1);
}

bool xor_swap_registers(const Translator& t, u32 inst_idx, u32* a, u32* b, u32* width) {
    u32 d, s0, s1;
    if (!t.xor_swap_role || t.xor_swap_role[inst_idx] == SWAP_NONE ||
        t.xor_swap_role[inst_idx] == SWAP_STEP ||
        !xor_operands(t.program.insts[inst_idx], &d, &s0, &s1, width))
        return false;
    *a = d;
    *b = d == s0 ? s1 : s0;
    return true;
}

static bool overlaps(const RdnaOperand& o, u32 reg, u32 width, u32 count = 0) {
    if (o.kind != OPND_SGPR && !(o.kind == OPND_SPECIAL && o.reg < 128))
        return false;
    u32 first = o.reg;
    if (count == 0)
        count = o.count ? o.count : 1u; // special registers may come with count 0
    return first < reg + width && reg < first + count;
}

// Whether an instruction writes any of the scalar registers [reg, reg + width). Wave32 lane mask results of
// vector instructions are one dword, whatever the operand names (a 64-bit saveexec writes two in any wave).
static bool writes_any(const Translator& t, const RdnaInst& in, u32 reg, u32 width) {
    bool valu_mask = t.wave32 && rdna_op_encoding(in.op) != ENC_SOP1;
    for (u32 d = 0; d < 2; d++)
        if (overlaps(in.dst[d], reg, width, valu_mask && writes_lane_mask(in, d) ? 1u : 0u))
            return true;
    return false;
}

// Whether an instruction reads any of the scalar registers [reg, reg + width), including the VCC reads the
// decoder leaves implicit.
bool reads_any(const RdnaInst& in, u32 reg, u32 width) {
    bool vcc = reg <= SRC_VCC_HI && SRC_VCC_LO < reg + width;
    for (u32 k = 0; k < in.num_src; k++)
        if (overlaps(in.src[k], reg, width) ||
            (vcc && in.src[k].kind == OPND_SPECIAL && in.src[k].reg == SRC_VCCZ))
            return true;
    return vcc && (in.op == OP_S_CBRANCH_VCCZ || in.op == OP_S_CBRANCH_VCCNZ || in.op == OP_V_DIV_FMAS_F32 ||
                   in.op == OP_V_DIV_FMAS_F64);
}

bool relative_vgpr_move(RdnaOp op) {
    return op == OP_V_MOVRELD_B32 || op == OP_V_MOVRELS_B32 || op == OP_V_MOVRELSD_B32 ||
           op == OP_V_MOVRELSD_2_B32;
}

bool relative_vgpr_read(const Translator& t, const RdnaInst& in, u32 reg) {
    const RdnaOperand& src = in.src[0];
    return relative_vgpr_move(in.op) && src.kind == OPND_VGPR &&
           (relative_vgpr_src(in.op) ? reg == 0 || (reg >= src.reg && reg < t.vgpr_count)
                                     : reg == (src.reg < t.vgpr_count ? src.reg : 0u));
}

bool check_relative_vgpr_move(Translator& t, const RdnaInst& in) {
    const char* name = rdna_op_name(in.op);
    if (!t.vgpr_count) {
        translator_fail(t, "%s at 0x%x: VGPR allocation is unknown or unsupported", name, in.offset);
        return false;
    }
    const RdnaOperand& src = in.src[0];
    if ((relative_vgpr_src(in.op) && src.kind != OPND_VGPR) || in.has_sdwa || in.has_dpp ||
        in.op_sel || src.abs || src.neg || in.clamp || in.omod) {
        translator_fail(t, "%s at 0x%x: unsupported operand or modifiers", name, in.offset);
        return false;
    }
    // A selected register may hold an address in sludgemu's descriptor representation rather
    // than guest bits. Do not lose that information silently at a dynamic read or write.
    if (t.tags.sgpr[SRC_M0] != TAG_NONE ||
        (src.kind != OPND_VGPR && tag_kind(tag_of(t.tags, src)) != TAG_MASK &&
         tag_of(t.tags, src) != TAG_NONE)) {
        translator_fail(t, "%s at 0x%x: translated address used as index or source", name, in.offset);
        return false;
    }
    u32 end = relative_vgpr_dst(in.op) ? t.vgpr_count : in.dst[0].reg + 1u;
    for (u32 r = 0; r < t.vgpr_count; r++) {
        if ((relative_vgpr_read(t, in, r) || (r >= in.dst[0].reg && r < end)) && t.tags.vgpr[r] != TAG_NONE) {
            translator_fail(t, "%s at 0x%x: dynamically addressed v%u has a non-data tag", name, in.offset, r);
            return false;
        }
    }
    return true;
}

bool picks_registers_at_run_time(RdnaOp op) {
    return op == OP_S_MOVRELS_B32 || op == OP_S_MOVRELS_B64 || op == OP_S_MOVRELD_B32 ||
           op == OP_S_MOVRELD_B64 || op == OP_S_MOVRELSD_2_B32 || relative_vgpr_move(op);
}

// Three-XOR register swaps (a ^= b; b ^= a; a ^= b), which compilers emit to exchange two registers
// without a spare one. Folded step by step the tags would be lost, so one XOR swaps the tags and the other
// two leave them alone (xor_swap_role); the XORs themselves are still emitted, on the registers as they are
// held (in_xor_swap), so that each value keeps its form, as its tag does. All three must be in one block.
// The instructions between them write neither register (a wave32 lane mask result is one dword, whatever
// pair the operand names) and don't read a, which holds a mix of both until the third XOR. They may read b,
// which holds its old value until the second XOR and a's after it: where something reads it before the
// second XOR, that one exchanges the tags (SWAP_EXCHANGE_SECOND), so that b's tag stays its value's until
// then; otherwise the first does (SWAP_EXCHANGE).
static void find_xor_swaps(Translator& t) {
    const Program& p = t.program;
    for (u32 i = 0; i < p.count; i++)
        if (picks_registers_at_run_time(p.insts[i].op))
            return; // any register may change anywhere: no swap is certain
    for (u32 b = 0; b < p.block_count; b++) {
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            u32 d, s0, s1, w;
            if (t.xor_swap_role[i] || !xor_operands(p.insts[i], &d, &s0, &s1, &w) || s0 == s1 ||
                (d != s0 && d != s1))
                continue;
            u32 other = d == s0 ? s1 : s0;
            if (d < other + w && other < d + w)
                continue; // partly the same registers
            u32 steps[3] = {i, 0, 0};
            u32 n = 1;
            bool read_before_exchange = false;
            for (u32 j = i + 1; j < p.blocks[b].end && n < 3; j++) {
                const RdnaInst& in = p.insts[j];
                if (in.op == OP_S_SETPC_B64 || in.op == OP_S_SWAPPC_B64 || in.op == OP_S_GETPC_B64)
                    break;
                // The next step: an XOR of the same two registers into `other`, then into `d`.
                u32 jd, j0, j1, jw;
                if (!t.xor_swap_role[j] && xor_operands(in, &jd, &j0, &j1, &jw) && jw == w &&
                    ((j0 == d && j1 == other) || (j0 == other && j1 == d)) && jd == (n == 1 ? other : d)) {
                    steps[n++] = j;
                    continue;
                }
                if (writes_any(t, in, d, w) || writes_any(t, in, other, w) || reads_any(in, d, w))
                    break;
                if (n == 1 && reads_any(in, other, w))
                    read_before_exchange = true;
            }
            if (n < 3)
                continue;
            t.xor_swap_role[steps[0]] = read_before_exchange ? SWAP_STEP : SWAP_EXCHANGE;
            t.xor_swap_role[steps[1]] = read_before_exchange ? SWAP_EXCHANGE_SECOND : SWAP_STEP;
            t.xor_swap_role[steps[2]] = SWAP_STEP;
        }
    }
}

// --- whole-wave reductions in wave64 programs without exact lanes -------------------------------------

// The registers a step of a reduction must leave alone: up to two VGPRs (~0u: none), SGPRs [sgpr, sgpr +
// sgpr_count), and EXEC if `exec`.
struct ReductionRegs {
    u32 vgpr[2];
    u32 sgpr, sgpr_count;
    bool exec;
};

static bool writes_reduction_regs(const RdnaInst& in, const ReductionRegs& r) {
    if (r.exec && writes_exec(in))
        return true;
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& o = in.dst[d];
        if (o.kind == OPND_VGPR) {
            u32 count = o.count ? o.count : 1u;
            for (u32 k = 0; k < 2; k++)
                if (r.vgpr[k] != ~0u && o.reg <= r.vgpr[k] && r.vgpr[k] < o.reg + count)
                    return true;
        } else if (r.sgpr_count && overlaps(o, r.sgpr, r.sgpr_count)) {
            return true;
        }
    }
    return false;
}

// The last instruction in [first, at) that writes one of `r`, or -1.
static s32 previous_write(const Program& p, u32 first, u32 at, const ReductionRegs& r) {
    while (at > first)
        if (writes_reduction_regs(p.insts[--at], r))
            return (s32)at;
    return -1;
}

// A VALU instruction without modifiers (DPP only if `dpp`).
static bool plain_valu(const RdnaInst& in, bool dpp) {
    if (in.has_sdwa || in.clamp || in.omod || in.has_dpp != dpp || in.dst[0].kind != OPND_VGPR)
        return false;
    for (u32 i = 0; i < in.num_src; i++)
        if (in.src[i].abs || in.src[i].neg)
            return false;
    return true;
}

static bool is_vgpr(const RdnaOperand& o, u32 reg) {
    return o.kind == OPND_VGPR && (o.reg & 255) == reg;
}

// An integer the operand holds in the instruction itself (a literal or an inline integer).
static bool immediate_value(const RdnaOperand& o, u32* value) {
    if (o.kind == OPND_LITERAL) {
        *value = o.value;
        return true;
    }
    if (o.kind != OPND_INLINE || o.reg < SRC_ZERO || o.reg > SRC_INT_NEG_MAX)
        return false;
    *value = o.reg <= SRC_INT_MAX ? o.reg - SRC_ZERO : (u32)(SRC_INT_MAX - (s32)o.reg);
    return true;
}

// The operations reductions combine lanes with, and their identities. Only idempotent ones: the low half
// of the result combines the low half's reduction with itself (see wave64_reduction_read).
static bool reduction_identity(RdnaOp op, u32* identity) {
    switch (op) {
    case OP_V_MIN_U32:
    case OP_V_AND_B32:
        *identity = 0xFFFFFFFFu;
        return true;
    case OP_V_MAX_U32:
    case OP_V_OR_B32:
        *identity = 0;
        return true;
    case OP_V_MIN_I32:
        *identity = 0x7FFFFFFFu;
        return true;
    case OP_V_MAX_I32:
        *identity = 0x80000000u;
        return true;
    default:
        return false;
    }
}

// Compilers reduce over a wave64 (WaveActiveMin and the like) with these steps, in one block, others
// between them leaving their registers (and until the last op, EXEC) alone:
//   s_or_saveexec_b64 sX, -1                    every lane takes part
//   v_cndmask_b32 vA, identity, vS, sX          the lanes that were off hold the identity
//   op vA, vA, vA quad_perm:[1,0,3,2]           each row reduced (with quad_perm:[2,3,0,1],
//   ...                                         row_half_mirror and row_mirror)
//   v_permlanex16_b32 vB, vA, 0, 0              lane 0 of the other row of the half
//   op vA, vA, vB                               each half reduced
//   v_readlane_b32 sR, vA, 0                    the low half's
//   op vA, sR, vA                               the upper half: the whole wave's; the low half: its own
//   ... v_readlane_b32 sD, vA, <upper lane>     the whole wave's reduction
// Whether the v_readlane_b32 at instruction `index` is the last step: `*combine` is the operation.
bool wave64_reduction_read(const Translator& t, u32 index, RdnaOp* combine) {
    const Program& p = t.program;
    const RdnaInst& read = p.insts[index];
    u32 first = p.blocks[p.block_of[index]].first, lane = 0;
    if (read.src[0].kind != OPND_VGPR || !constant_lane(t, read.src[1], &lane) || lane < 32)
        return false;
    u32 a = read.src[0].reg & 255, identity = 0;
    // op vA, sR, vA (sources either way round).
    s32 i = previous_write(p, first, index, ReductionRegs{{a, ~0u}, 0, 0, false});
    if (i < 0)
        return false;
    const RdnaInst* in = &p.insts[i];
    RdnaOp op = in->op;
    u32 scalar = in->src[0].kind == OPND_SGPR ? 0u : 1u;
    if (!reduction_identity(op, &identity) || !plain_valu(*in, false) || !is_vgpr(in->dst[0], a) ||
        in->num_src != 2 || in->src[scalar].kind != OPND_SGPR || !is_vgpr(in->src[scalar ^ 1], a))
        return false;
    u32 sr = in->src[scalar].reg;
    // v_readlane_b32 sR, vA, 0
    i = previous_write(p, first, (u32)i, ReductionRegs{{a, ~0u}, sr, 1, true});
    if (i < 0)
        return false;
    in = &p.insts[i];
    if (in->op != OP_V_READLANE_B32 || in->has_dpp || in->dst[0].kind != OPND_SGPR || in->dst[0].reg != sr ||
        !is_vgpr(in->src[0], a) || !constant_lane(t, in->src[1], &lane) || lane != 0)
        return false;
    // op vA, vA, vB
    i = previous_write(p, first, (u32)i, ReductionRegs{{a, ~0u}, 0, 0, true});
    if (i < 0)
        return false;
    in = &p.insts[i];
    u32 other = is_vgpr(in->src[0], a) ? 1u : 0u;
    if (in->op != op || !plain_valu(*in, false) || !is_vgpr(in->dst[0], a) || in->num_src != 2 ||
        !is_vgpr(in->src[other ^ 1], a) || in->src[other].kind != OPND_VGPR ||
        (in->src[other].reg & 255) == a)
        return false;
    u32 b = in->src[other].reg & 255, zero = 1;
    // v_permlanex16_b32 vB, vA, 0, 0
    i = previous_write(p, first, (u32)i, ReductionRegs{{a, b}, 0, 0, true});
    if (i < 0)
        return false;
    in = &p.insts[i];
    if (in->op != OP_V_PERMLANEX16_B32 || !is_vgpr(in->dst[0], b) || !is_vgpr(in->src[0], a) ||
        !immediate_value(in->src[1], &zero) || zero != 0 || !immediate_value(in->src[2], &zero) || zero != 0)
        return false;
    // The rows, last step first.
    static const u16 k_row_steps[4] = {0x140, 0x141, 0x4E, 0xB1}; // row_mirror, row_half_mirror, quad_perms
    for (u32 k = 0; k < 4; k++) {
        i = previous_write(p, first, (u32)i, ReductionRegs{{a, ~0u}, 0, 0, true});
        if (i < 0)
            return false;
        in = &p.insts[i];
        if (in->op != op || !plain_valu(*in, true) || in->dpp.dpp8 || in->dpp.ctrl != k_row_steps[k] ||
            in->dpp.row_mask != 0xF || in->dpp.bank_mask != 0xF || !is_vgpr(in->dst[0], a) ||
            !is_vgpr(in->src[0], a) || !is_vgpr(in->src[1], a))
            return false;
    }
    // v_cndmask_b32 vA, identity, vS, sX
    i = previous_write(p, first, (u32)i, ReductionRegs{{a, ~0u}, 0, 0, true});
    if (i < 0)
        return false;
    in = &p.insts[i];
    u32 value = 0;
    const RdnaOperand& saved = in->src[2];
    if (in->op != OP_V_CNDMASK_B32 || !plain_valu(*in, false) || !is_vgpr(in->dst[0], a) ||
        !immediate_value(in->src[0], &value) || value != identity ||
        !(saved.kind == OPND_SGPR || (saved.kind == OPND_SPECIAL && saved.reg == SRC_VCC_LO)))
        return false;
    // s_or_saveexec_b64 sX, -1
    i = previous_write(p, first, (u32)i, ReductionRegs{{~0u, ~0u}, saved.reg, 2, true});
    if (i < 0)
        return false;
    in = &p.insts[i];
    if (in->op != OP_S_OR_SAVEEXEC_B64 || in->dst[0].reg != saved.reg ||
        !immediate_value(in->src[0], &value) || value != 0xFFFFFFFFu)
        return false;
    *combine = op;
    return true;
}
// --- whole-wave sections of wave64 programs on 32-wide desktop waves ----------------------------------
//
// Between s_or_saveexec_b64 sX, -1 and the restore of EXEC every lane of the console's wave runs, which is
// how compilers expand wave reductions and prefix sums: the lanes that were off take an identity
// (v_cndmask), then DPP, v_permlane(x)16 and v_readlane steps combine lanes. Without exact lanes a wave64
// program's wave may run as a desktop wave of 32, as a console wave whose upper lanes hold no pixel: they
// hold the identity, so whatever an upper lane holds is what it combined from the low lanes. The section is
// simulated on the console's 64 lanes with symbolic values (which input lanes each value combines, by which
// operation) up to a read of an upper lane, which then reads a low lane holding the same combination of
// low lanes, or the identity where it combines none. No instruction sequence is matched; a step the
// simulation doesn't model leaves what it writes unknown.

enum LaneSymKind : u8 { SYM_UNKNOWN, SYM_CONST, SYM_SET };

// One lane's value: a constant, or the inputs (the lanes of `mask`) of the section's v_cndmask at
// instruction `base`, combined by `op` (OP_INVALID while a single input).
struct LaneSym {
    u8 kind;
    RdnaOp op;
    u32 value; // SYM_CONST
    u32 base;  // SYM_SET
    u64 mask;  // SYM_SET
};

// The associative operations lanes combine with: their identities, and whether counting a lane twice
// changes the result.
static bool combine_op(RdnaOp op, bool* counts) {
    switch (op) {
    case OP_V_ADD_NC_U32:
    case OP_V_ADD_F32:
    case OP_V_XOR_B32:
        *counts = true;
        return true;
    case OP_V_MIN_U32:
    case OP_V_MAX_U32:
    case OP_V_MIN_I32:
    case OP_V_MAX_I32:
    case OP_V_MIN_F32:
    case OP_V_MAX_F32:
    case OP_V_AND_B32:
    case OP_V_OR_B32:
        *counts = false;
        return true;
    default:
        return false;
    }
}

static bool is_identity(RdnaOp op, u32 k) {
    switch (op) {
    case OP_V_ADD_NC_U32:
    case OP_V_XOR_B32:
    case OP_V_OR_B32:
    case OP_V_MAX_U32:
        return k == 0;
    case OP_V_ADD_F32:
        return k == 0 || k == 0x80000000u;
    case OP_V_MIN_U32:
    case OP_V_AND_B32:
        return k == 0xFFFFFFFFu;
    case OP_V_MIN_I32:
        return k == 0x7FFFFFFFu;
    case OP_V_MAX_I32:
        return k == 0x80000000u;
    case OP_V_MIN_F32:
        return k == 0x7F800000u;
    case OP_V_MAX_F32:
        return k == 0xFF800000u;
    default:
        return false;
    }
}

static LaneSym sym_unknown() {
    LaneSym s = {};
    s.kind = SYM_UNKNOWN;
    return s;
}

static LaneSym sym_const(u32 value) {
    LaneSym s = sym_unknown();
    s.kind = SYM_CONST;
    s.value = value;
    return s;
}

#define SECTION_INPUTS 8

// The section's inputs: the instructions putting them into the lanes, and the identity each put into the
// lanes that were off.
struct SectionInputs {
    u32 base[SECTION_INPUTS];
    u32 identity[SECTION_INPUTS];
    u32 count;
};

static bool input_identity(const SectionInputs& in, u32 base, u32* identity) {
    for (u32 i = 0; i < in.count; i++)
        if (in.base[i] == base) {
            *identity = in.identity[i];
            return true;
        }
    return false;
}

static LaneSym combine_syms(RdnaOp op, const LaneSym& a, const LaneSym& b, const SectionInputs& inputs) {
    bool counts = false;
    combine_op(op, &counts);
    if (a.kind == SYM_CONST && is_identity(op, a.value))
        return b;
    if (b.kind == SYM_CONST && is_identity(op, b.value))
        return a;
    if (a.kind != SYM_SET || b.kind != SYM_SET || a.base != b.base)
        return sym_unknown();
    if ((a.op != OP_INVALID && a.op != op) || (b.op != OP_INVALID && b.op != op))
        return sym_unknown();
    if (counts && (a.mask & b.mask))
        return sym_unknown();
    // The input's stand-in for lanes that were off must be the operation's identity.
    u32 identity;
    if (!input_identity(inputs, a.base, &identity) || !is_identity(op, identity))
        return sym_unknown();
    LaneSym s = a;
    s.op = op;
    s.mask = a.mask | b.mask;
    return s;
}

// The lane DPP has lane `i` read (in a row of 16 or a group of 8); false where it reads none.
static bool dpp_source(const RdnaDpp& d, u32 i, u32* j) {
    u32 c = d.ctrl;
    if (d.dpp8) {
        *j = (i & ~7u) | (d.sel8[i & 7] & 7u);
        return true;
    }
    if (c <= 0xFF) {
        *j = (i & ~3u) | ((c >> ((i & 3) * 2)) & 3u);
        return true;
    }
    if (c >= 0x101 && c <= 0x10F) {
        *j = i + (c - 0x100);
        return (i & 15) < 16 - (c - 0x100);
    }
    if (c >= 0x111 && c <= 0x11F) {
        *j = i - (c - 0x110);
        return (i & 15) >= c - 0x110;
    }
    if (c >= 0x121 && c <= 0x12F) {
        *j = (i & ~15u) | ((i + 16 - (c - 0x120)) & 15u);
        return true;
    }
    if (c == 0x140 || c == 0x141) {
        *j = i ^ (c == 0x140 ? 15u : 7u);
        return true;
    }
    if (c >= 0x150 && c <= 0x15F) {
        *j = (i & ~15u) | (c - 0x150);
        return true;
    }
    if (c >= 0x160 && c <= 0x16F) {
        *j = i ^ (c - 0x160);
        return true;
    }
    return false;
}

#define SECTION_REGS 24

// The section's registers and their lanes' values (registers not listed hold unknown values).
struct WaveSection {
    u32 vgpr[SECTION_REGS];
    LaneSym lanes[SECTION_REGS][64];
    u32 vgpr_count;
    LaneSym sgpr[128];
    SectionInputs inputs;
    bool overflow;
};

static LaneSym* section_lanes(WaveSection& w, u32 reg, bool create) {
    for (u32 i = 0; i < w.vgpr_count; i++)
        if (w.vgpr[i] == reg)
            return w.lanes[i];
    if (!create)
        return nullptr;
    if (w.vgpr_count == SECTION_REGS) {
        w.overflow = true;
        return nullptr;
    }
    w.vgpr[w.vgpr_count] = reg;
    LaneSym* l = w.lanes[w.vgpr_count++];
    for (u32 i = 0; i < 64; i++)
        l[i] = sym_unknown();
    return l;
}

// What operand `o` holds in lane `i` (a constant in every lane, an SGPR's value, or a VGPR's lane).
static LaneSym operand_sym(WaveSection& w, const RdnaOperand& o, u32 i) {
    u32 value;
    if (immediate_value(o, &value))
        return sym_const(value);
    if (o.kind == OPND_SGPR)
        return w.sgpr[o.reg & 127];
    if (o.kind == OPND_VGPR) {
        LaneSym* l = section_lanes(w, o.reg & 255, false);
        return l ? l[i] : sym_unknown();
    }
    return sym_unknown();
}

// Every register `in` writes now holds unknown values.
static void section_forget(WaveSection& w, const RdnaInst& in) {
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& o = in.dst[d];
        u32 n = o.count ? o.count : 1u;
        for (u32 k = 0; k < n; k++) {
            if (o.kind == OPND_VGPR) {
                LaneSym* l = section_lanes(w, (o.reg + k) & 255, false);
                if (l)
                    for (u32 i = 0; i < 64; i++)
                        l[i] = sym_unknown();
            } else if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128)) {
                w.sgpr[(o.reg + k) & 127] = sym_unknown();
            }
        }
    }
}

static bool no_modifiers(const RdnaInst& in) {
    if (in.has_sdwa || in.clamp || in.omod)
        return false;
    for (u32 i = 0; i < in.num_src; i++)
        if (in.src[i].abs || in.src[i].neg)
            return false;
    return true;
}

// Simulates instruction `in` of the section.
static void section_step(const Translator& t, WaveSection& w, const RdnaInst& in, u32 index) {
    LaneSym out[64];
    bool counts;
    if (in.op == OP_V_CNDMASK_B32 && no_modifiers(in) && !in.has_dpp && in.dst[0].kind == OPND_VGPR &&
        in.src[1].kind == OPND_VGPR) {
        // v_cndmask vD, identity, vS, mask: the section's input, the identity where the lane was off.
        u32 value;
        if (immediate_value(in.src[0], &value) && w.inputs.count < SECTION_INPUTS) {
            w.inputs.base[w.inputs.count] = index;
            w.inputs.identity[w.inputs.count++] = value;
            LaneSym* d = section_lanes(w, in.dst[0].reg & 255, true);
            if (!d)
                return;
            for (u32 i = 0; i < 64; i++) {
                d[i] = sym_unknown();
                d[i].kind = SYM_SET;
                d[i].op = OP_INVALID;
                d[i].base = index;
                d[i].mask = 1ull << i;
            }
            return;
        }
    } else if (in.op == OP_V_MOV_B32 && no_modifiers(in) && in.dst[0].kind == OPND_VGPR) {
        LaneSym* d = section_lanes(w, in.dst[0].reg & 255, true);
        if (!d)
            return;
        for (u32 i = 0; i < 64; i++) {
            u32 j = i;
            bool from = !in.has_dpp || dpp_source(in.dpp, i, &j);
            bool enabled = !in.has_dpp || in.dpp.dpp8 ||
                           (((in.dpp.row_mask >> (i >> 4)) & 1) && ((in.dpp.bank_mask >> ((i >> 2) & 3)) & 1));
            if (!enabled || (!from && !in.dpp.bound_ctrl))
                out[i] = d[i];
            else
                out[i] = from ? operand_sym(w, in.src[0], j) : sym_const(0);
        }
        memcpy(d, out, sizeof(out));
        return;
    } else if (combine_op(in.op, &counts) && no_modifiers(in) && in.dst[0].kind == OPND_VGPR &&
               in.num_src == 2) {
        LaneSym* d = section_lanes(w, in.dst[0].reg & 255, true);
        if (!d)
            return;
        for (u32 i = 0; i < 64; i++) {
            u32 j = i;
            bool from = !in.has_dpp || dpp_source(in.dpp, i, &j);
            bool enabled = !in.has_dpp || in.dpp.dpp8 ||
                           (((in.dpp.row_mask >> (i >> 4)) & 1) && ((in.dpp.bank_mask >> ((i >> 2) & 3)) & 1));
            if (!enabled || (!from && !in.dpp.bound_ctrl)) {
                out[i] = d[i];
                continue;
            }
            LaneSym a = from ? operand_sym(w, in.src[0], j) : sym_const(0);
            out[i] = combine_syms(in.op, a, operand_sym(w, in.src[1], i), w.inputs);
        }
        memcpy(d, out, sizeof(out));
        return;
    } else if ((in.op == OP_V_PERMLANEX16_B32 || in.op == OP_V_PERMLANE16_B32) && !in.has_dpp &&
               in.dst[0].kind == OPND_VGPR && in.src[0].kind == OPND_VGPR) {
        u32 lo, hi;
        if (immediate_value(in.src[1], &lo) && immediate_value(in.src[2], &hi) && !in.op_sel) {
            LaneSym* d = section_lanes(w, in.dst[0].reg & 255, true);
            if (!d)
                return;
            u64 sel = (u64)hi << 32 | lo;
            for (u32 i = 0; i < 64; i++) {
                u32 row = in.op == OP_V_PERMLANEX16_B32 ? (i & 0x30u) ^ 0x10u : i & 0x30u;
                out[i] = operand_sym(w, in.src[0], row | (u32)((sel >> ((i & 15) * 4)) & 15u));
            }
            memcpy(d, out, sizeof(out));
            return;
        }
    } else if (in.op == OP_V_READLANE_B32 && in.dst[0].kind == OPND_SGPR) {
        u32 lane;
        LaneSym s = sym_unknown();
        if (constant_lane(t, in.src[1], &lane))
            s = operand_sym(w, in.src[0], lane);
        section_forget(w, in);
        w.sgpr[in.dst[0].reg & 127] = s;
        return;
    } else if (in.op == OP_S_MOV_B32 && in.dst[0].kind == OPND_SGPR) {
        LaneSym s = operand_sym(w, in.src[0], 0);
        w.sgpr[in.dst[0].reg & 127] = s;
        return;
    }
    section_forget(w, in);
}

// Simulates the whole-wave section the v_readlane_b32 at instruction `index` ends: `w` holds what the lanes
// hold there. False where it isn't in one.
static bool simulate_section(const Translator& t, u32 index, WaveSection* w) {
    const Program& p = t.program;
    // The section: from s_or_saveexec_b32/b64 sX, -1 in this block, EXEC left alone since.
    RdnaOp enter = t.wave32 ? OP_S_OR_SAVEEXEC_B32 : OP_S_OR_SAVEEXEC_B64;
    u32 first = p.blocks[p.block_of[index]].first;
    s32 start = -1;
    for (u32 i = index; i > first;) {
        const RdnaInst& in = p.insts[--i];
        u32 value;
        if (in.op == enter && immediate_value(in.src[0], &value) && value == 0xFFFFFFFFu) {
            start = (s32)i;
            break;
        }
        if (writes_exec(in))
            return false;
    }
    if (start < 0)
        return false;
    for (u32 r = 0; r < 128; r++)
        w->sgpr[r] = sym_unknown();
    for (u32 i = (u32)start + 1; i < index && !w->overflow; i++)
        section_step(t, *w, p.insts[i], i);
    return !w->overflow;
}

bool wave32_reduction_read(const Translator& t, u32 index, RdnaOp* combine) {
    const RdnaInst& read = t.program.insts[index];
    u32 lane = 0, identity;
    if (read.src[0].kind != OPND_VGPR || !constant_lane(t, read.src[1], &lane))
        return false;
    WaveSection* w = (WaveSection*)calloc(1, sizeof(WaveSection));
    if (!w)
        return false;
    LaneSym* v = simulate_section(t, index, w) ? section_lanes(*w, read.src[0].reg & 255, false) : nullptr;
    bool found = v && v[lane].kind == SYM_SET && v[lane].mask == 0xFFFFFFFFull &&
                 reduction_identity(v[lane].op, &identity);
    if (found)
        *combine = v[lane].op;
    free(w);
    return found;
}

bool wave64_upper_read(const Translator& t, u32 index, UpperLaneRead* out) {
    const RdnaInst& read = t.program.insts[index];
    u32 lane = 0;
    if (read.src[0].kind != OPND_VGPR || !constant_lane(t, read.src[1], &lane) || lane < 32)
        return false;
    WaveSection* w = (WaveSection*)calloc(1, sizeof(WaveSection));
    if (!w)
        return false;
    bool found = false;
    LaneSym* v = simulate_section(t, index, w) ? section_lanes(*w, read.src[0].reg & 255, false) : nullptr;
    if (v && v[lane].kind == SYM_CONST) {
        out->identity = true;
        out->value = v[lane].value;
        found = true;
    } else if (v && v[lane].kind == SYM_SET) {
        const LaneSym& s = v[lane];
        u64 low = s.mask & 0xFFFFFFFFull;
        u32 identity;
        if (!low && input_identity(w->inputs, s.base, &identity)) {
            out->identity = true;
            out->value = identity;
            found = s.op == OP_INVALID || is_identity(s.op, identity);
        }
        for (u32 k = 0; k < 32 && !found; k++) {
            const LaneSym& c = v[k];
            if (c.kind == SYM_SET && c.base == s.base && (c.mask & 0xFFFFFFFFull) == low &&
                (c.op == s.op || c.op == OP_INVALID || s.op == OP_INVALID)) {
                out->identity = false;
                out->lane = k;
                found = true;
            }
        }
    }
    free(w);
    return found;
}

// A bit per vector register.
struct VgprSet {
    u64 w[4];
};

static bool vgpr_set_has(const VgprSet& s, u32 r) {
    return (s.w[(r & 255) >> 6] >> (r & 63)) & 1ull;
}

static void vgpr_set_put(VgprSet& s, u32 r, bool on) {
    u64 bit = 1ull << (r & 63);
    s.w[(r & 255) >> 6] = on ? s.w[(r & 255) >> 6] | bit : s.w[(r & 255) >> 6] & ~bit;
}

// Which writes may have left the value of each register: the spill lanes, or anything else (including
// the value at the start).
struct SpillReach {
    VgprSet spill, other;
};

static bool is_spill_access(const Translator& t, const RdnaInst& in) {
    u32 lane;
    if (in.op == OP_V_WRITELANE_B32)
        return in.dst[0].kind == OPND_VGPR && in.dst[0].count <= 1 && constant_lane(t, in.src[1], &lane);
    if (in.op == OP_V_READLANE_B32)
        return in.src[0].kind == OPND_VGPR && in.src[0].count <= 1 && constant_lane(t, in.src[1], &lane);
    return false;
}

// The vector registers whose values an instruction uses, for telling a spill register's uses apart. DPP
// and lane permutes count their destination as read (a lane whose source is invalid may keep it), but
// compilers leave that old value undefined unless they ask for it, and a spill's lanes are never one
// they ask for: for this, such writes replace the register.
static void spill_value_reads(const RdnaInst& in, u8* reads) {
    vector_registers_read(in, reads);
    bool permute = in.has_dpp || in.op == OP_V_PERMLANE16_B32 || in.op == OP_V_PERMLANEX16_B32;
    if (!permute || in.dst[0].kind != OPND_VGPR || in.dst[0].count > 1)
        return;
    reads[in.dst[0].reg & 255] = 0;
    for (u32 j = 0; j < in.num_src; j++)
        if (in.src[j].kind == OPND_VGPR)
            for (u32 k = 0; k < (in.src[j].count ? in.src[j].count : 1u); k++)
                reads[(in.src[j].reg + k) & 255] = 1;
}

// Moves the reach over one instruction (instruction `index`), adding to `mixed` the registers it reads a
// value of the other kind from, and flagging in `value_read` the lane reads of candidates that read
// another write's value.
static void spill_reach_transfer(const Translator& t, const RdnaInst& in, u32 index, const u32* candidates,
                                 u32 count, const VgprSet& candidate, SpillReach& s, VgprSet& mixed,
                                 u8* value_read) {
    if (is_spill_access(t, in)) {
        if (in.op == OP_V_READLANE_B32) {
            // A reload reads what a spill left; a lane read of a value something else wrote is the
            // register's other use (compilers read a wave reduction's result with v_readlane_b32 at the
            // last lane). Either alone keeps the uses apart; both reaching one read mix them. Registers
            // only lane accesses touch aren't candidates: their reads stay reloads (the value at the
            // start reaches the first ones).
            u32 r = in.src[0].reg;
            if (vgpr_set_has(candidate, r) && vgpr_set_has(s.other, r)) {
                value_read[index] = 1;
                if (vgpr_set_has(s.spill, r))
                    vgpr_set_put(mixed, r, true);
            }
        } else {
            vgpr_set_put(s.spill, in.dst[0].reg, true);
            vgpr_set_put(s.other, in.dst[0].reg, false);
        }
        return;
    }
    u8 reads[256];
    memset(reads, 0, sizeof(reads));
    spill_value_reads(in, reads);
    for (u32 c = 0; c < count; c++)
        if (reads[candidates[c]] && vgpr_set_has(s.spill, candidates[c]))
            vgpr_set_put(mixed, candidates[c], true);
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& o = in.dst[d];
        if (o.kind != OPND_VGPR)
            continue;
        for (u32 k = 0; k < (o.count ? o.count : 1u); k++) {
            vgpr_set_put(s.other, o.reg + k, true);
            vgpr_set_put(s.spill, o.reg + k, false);
        }
    }
}

// Spill VGPRs that other instructions use as well: register allocators reuse them for ordinary values
// outside the spill's live range (before the first spill, after the last reload). The two uses keep
// apart, and each part can keep its own variables, if no value a spill left is read by another
// instruction and no value anything else wrote (or the value at the start) by a reload: a forward pass
// over which kinds of writes reach each point. Writes as a whole register count here, which the spills
// of compilers' live ranges are. Sets `apart` for the `candidates` that pass, and t.lane_read_value for
// the lane reads that read their other use. Flags set during the fixpoint stay right: reach only grows,
// so a read another write reaches still does at the end, and of registers that stay apart no spill
// reaches a flagged read (that would have mixed them).
static bool find_spills_apart(Translator& t, const u32* candidates, u32 count, bool* apart) {
    const Program& p = t.program;
    SpillReach* entry = (SpillReach*)calloc(p.block_count, sizeof(SpillReach));
    if (!entry)
        return false;
    memset(&entry[0].other, 0xFF, sizeof(entry[0].other));
    VgprSet mixed = {}, candidate = {};
    for (u32 c = 0; c < count; c++)
        vgpr_set_put(candidate, candidates[c], true);
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 b = 0; b < p.block_count; b++) {
            SpillReach s = entry[b];
            for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++)
                spill_reach_transfer(t, p.insts[i], i, candidates, count, candidate, s, mixed,
                                     t.lane_read_value);
            for (u32 k = 0; k < 2; k++) {
                s32 n = p.blocks[b].next[k];
                if (n < 0)
                    continue;
                for (u32 w = 0; w < 4; w++) {
                    u64 spill = entry[n].spill.w[w] | s.spill.w[w];
                    u64 other = entry[n].other.w[w] | s.other.w[w];
                    changed |= spill != entry[n].spill.w[w] || other != entry[n].other.w[w];
                    entry[n].spill.w[w] = spill;
                    entry[n].other.w[w] = other;
                }
            }
        }
    }
    free(entry);
    for (u32 c = 0; c < count; c++)
        apart[candidates[c]] = !vgpr_set_has(mixed, candidates[c]);
    return true;
}

// Spill VGPRs: registers v_writelane_b32 writes and v_readlane_b32 reads at constant lanes, otherwise
// untouched (or apart from their other uses, see find_spills_apart). Scalar code parks SGPRs in their
// lanes; the translation keeps one variable per lane used instead of cross-lane operations (exact
// whatever the desktop wave size and whichever lanes run, and masks keep each lane's own bit), and
// tracks the parked registers' tags and descriptors through them.
static void find_spill_vgprs(Translator& t) {
    const Program& p = t.program;
    memset(t.spill_slot, 0xFF, sizeof(t.spill_slot));
    memset(t.spill_lanes, 0, sizeof(t.spill_lanes));
    t.spill_vgpr_count = 0;
    free(t.lane_read_value);
    t.lane_read_value = nullptr;
    bool written[256] = {}, other[256] = {};
    for (u32 i = 0; i < p.count; i++) {
        const RdnaInst& in = p.insts[i];
        if (relative_vgpr_move(in.op))
            return; // registers picked at run time: any VGPR may be touched
        u32 lane;
        bool writelane = in.op == OP_V_WRITELANE_B32 && constant_lane(t, in.src[1], &lane);
        bool readlane = in.op == OP_V_READLANE_B32 && constant_lane(t, in.src[1], &lane);
        for (u32 d = 0; d < 2; d++) {
            const RdnaOperand& o = in.dst[d];
            if (o.kind != OPND_VGPR)
                continue;
            if (writelane && d == 0 && o.count <= 1) {
                written[o.reg & 255] = true;
                continue;
            }
            for (u32 k = 0; k < (o.count ? o.count : 1u); k++)
                other[(o.reg + k) & 255] = true;
        }
        for (u32 j = 0; j < in.num_src; j++) {
            const RdnaOperand& o = in.src[j];
            if (o.kind != OPND_VGPR || (readlane && j == 0 && o.count <= 1))
                continue;
            for (u32 k = 0; k < (o.count ? o.count : 1u); k++)
                other[(o.reg + k) & 255] = true;
        }
        if (rdna_op_encoding(in.op) == ENC_MIMG)
            for (u32 k = 0; k < in.mem.nsa_count && k < sizeof(in.mem.nsa_addr); k++)
                other[in.mem.nsa_addr[k]] = true;
    }
    u32 candidates[256];
    u32 count = 0;
    for (u32 r = 0; r < 256; r++)
        if (written[r] && other[r])
            candidates[count++] = r;
    bool apart[256] = {};
    if (count) {
        t.lane_read_value = (u8*)calloc(p.count + 1, 1);
        if (t.lane_read_value)
            find_spills_apart(t, candidates, count, apart); // out of memory: none apart
    }
    // Registers only lane accesses touch take the slots first: a register shared with other uses must
    // not push one of them out (which would lose the tags parked in it).
    for (u32 pass = 0; pass < 2; pass++) {
        for (u32 r = 0; r < 256; r++) {
            bool take = pass == 0 ? written[r] && !other[r] : written[r] && other[r] && apart[r];
            if (!take || t.spill_vgpr_count >= SHADER_MAX_SPILL_VGPRS)
                continue;
            t.spill_slot[r] = t.spill_vgpr_count;
            t.spill_vgprs[t.spill_vgpr_count++] = (u8)r;
        }
    }
    for (u32 i = 0; i < p.count; i++) {
        const RdnaInst& in = p.insts[i];
        u32 slot, lane;
        if (spill_access(t, in, i, &slot, &lane))
            t.spill_lanes[slot] |= 1ull << lane;
    }
}

// --- scalar register liveness ------------------------------------------------------------------------

static void mark_sgprs(u64 set[2], const RdnaOperand& o, u32 count) {
    if (o.kind == OPND_SPECIAL && o.reg == SRC_VCCZ) {
        set[SRC_VCC_LO / 64] |= 3ull << (SRC_VCC_LO % 64);
        return;
    }
    bool scalar = o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128 && o.reg != SRC_NULL);
    if (!scalar)
        return;
    for (u32 k = 0; k < count; k++) {
        u32 reg = (o.reg + k) & 127;
        set[reg / 64] |= 1ull << (reg % 64);
    }
}

static u32 operand_count(const RdnaOperand& o) {
    return o.count ? o.count : 1u;
}

// Registers live where each block starts, from those it reads before writing them and those it writes.
static void solve_liveness(const Program& p, const u64 (*use)[2], const u64 (*def)[2], u64 (*live_in)[2]) {
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 b = p.block_count; b-- > 0;) {
            u64 out[2] = {};
            for (u32 k = 0; k < 2; k++) {
                s32 n = p.blocks[b].next[k];
                if (n >= 0)
                    for (u32 w = 0; w < 2; w++)
                        out[w] |= live_in[n][w];
            }
            for (u32 w = 0; w < 2; w++) {
                u64 live = use[b][w] | (out[w] & ~def[b][w]);
                if (live != live_in[b][w]) {
                    live_in[b][w] = live;
                    changed = true;
                }
            }
        }
    }
}

// Scalar registers live where each block starts (read before written on some path from there): only
// there are values worth converting at joins (masks to bits with exact lanes, loaded descriptor dwords
// to values; see emit_join_conversions). Reads the decoder leaves implicit count: VCC by its branches
// and v_div_fmas, the destination of conditional moves, bit sets and SOPK arithmetic and compares; M0,
// which many instructions read without naming it (LDS, interpolation, messages), counts as read by
// every instruction. Unmodelled writes just keep registers live longer, and writes that may not happen
// (conditional moves) are reads as well. Everything is live where the program picks registers at run
// time.
//
// value_live_in leaves out registers whose next read takes the loaded descriptor dword they hold (see
// tags_prepare): those stay heap addresses, and what reads their value after that finds them loaded.
static bool analyze_liveness(Translator& t) {
    const Program& p = t.program;
    t.live_in = (u64(*)[2])calloc(p.block_count, sizeof(u64[2]));
    t.value_live_in = (u64(*)[2])calloc(p.block_count, sizeof(u64[2]));
    if (!t.live_in || !t.value_live_in)
        return false;
    for (u32 i = 0; i < p.count; i++) {
        if (picks_registers_at_run_time(p.insts[i].op)) {
            memset(t.live_in, 0xFF, p.block_count * sizeof(u64[2]));
            memset(t.value_live_in, 0xFF, p.block_count * sizeof(u64[2]));
            return true;
        }
    }
    u64(*use)[2] = (u64(*)[2])calloc(p.block_count, sizeof(u64[2]));
    u64(*def)[2] = (u64(*)[2])calloc(p.block_count, sizeof(u64[2]));
    u64(*value_use)[2] = (u64(*)[2])calloc(p.block_count, sizeof(u64[2]));
    u64(*value_def)[2] = (u64(*)[2])calloc(p.block_count, sizeof(u64[2]));
    if (!use || !def || !value_use || !value_def) {
        free(use);
        free(def);
        free(value_use);
        free(value_def);
        return false;
    }
    for (u32 b = 0; b < p.block_count; b++) {
        TagState s = t.block_entry[b];
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& in = p.insts[i];
            u64 reads[2] = {}, writes[2] = {};
            // Image loads, stores and atomics name no sampler, whatever the sampler field holds.
            bool sampler_unused = in.enc == ENC_MIMG && in.op < OP_IMAGE_SAMPLE;
            for (u32 j = 0; j < in.num_src; j++)
                if (!(sampler_unused && j == 2))
                    mark_sgprs(reads, in.src[j], operand_count(in.src[j]));
            if (in.op == OP_S_CBRANCH_VCCZ || in.op == OP_S_CBRANCH_VCCNZ || in.op == OP_V_DIV_FMAS_F32 ||
                in.op == OP_V_DIV_FMAS_F64)
                reads[SRC_VCC_LO / 64] |= 3ull << (SRC_VCC_LO % 64);
            reads[SRC_M0 / 64] |= 1ull << (SRC_M0 % 64);
            if (reads_destination(in))
                mark_sgprs(reads, in.dst[0], operand_count(in.dst[0]));
            for (u32 d = 0; d < 2 && writes_destination(in); d++) {
                // Wave32 lane masks are one dword, whatever the operand says.
                u32 count = operand_count(in.dst[d]);
                if (t.wave32 && writes_lane_mask(in, d))
                    count = 1;
                mark_sgprs(writes, in.dst[d], count);
            }
            u64 loaded[2] = {};
            if (t.block_reached[b]) {
                tags_prepare(s, in);
                // Only reads & loaded enters the value-use/def equations below.
                // Check the actual (including implicit and wrapping) SGPR reads
                // instead of classifying all 128 registers on every instruction.
                for (u32 w = 0; w < 2; ++w)
                    for (u64 pending = reads[w]; pending; pending &= pending - 1) {
                        u32 bit = (u32)std::countr_zero(pending);
                        if (heap_loaded(s.sgpr[w * 64 + bit]))
                            loaded[w] |= 1ull << bit;
                    }
                tags_transfer(t, s, in, i);
            }
            for (u32 w = 0; w < 2; w++) {
                use[b][w] |= reads[w] & ~def[b][w];
                def[b][w] |= writes[w];
                value_use[b][w] |= reads[w] & ~loaded[w] & ~value_def[b][w];
                value_def[b][w] |= writes[w] | (reads[w] & loaded[w]);
            }
        }
    }
    solve_liveness(p, use, def, t.live_in);
    solve_liveness(p, value_use, value_def, t.value_live_in);
    free(use);
    if (t.keep_lane_liveness)
        t.flat_defs = def;
    else
        free(def);
    free(value_use);
    free(value_def);
    return true;
}

bool sgpr_live_in(const Translator& t, u32 block, u32 reg) {
    reg &= 127;
    return (t.live_in[block][reg / 64] >> (reg % 64)) & 1ull;
}

bool sgpr_value_live_in(const Translator& t, u32 block, u32 reg) {
    reg &= 127;
    return (t.value_live_in[block][reg / 64] >> (reg % 64)) & 1ull;
}

// A block's entry where a path first reaches it: the state `s` that path brings, with the registers in
// `values` that hold loaded dwords made values (see analyze_tags).
static void tags_first_entry(TagState& entry, const TagState& s, const JoinValues& values) {
    entry = s;
    for (u32 r = 0; r < 128; r++) {
        if (!((values.sgpr[r / 64] >> (r % 64)) & 1ull) || !join_converts(entry.sgpr[r]))
            continue;
        entry.sgpr[r] = TAG_NONE;
        entry.descriptor[r] = NO_DESCRIPTOR;
    }
    for (u32 r = 0; r < 256; r++)
        if (((values.vgpr[r / 64] >> (r % 64)) & 1ull) && join_converts(entry.vgpr[r]))
            entry.vgpr[r] = TAG_NONE;
}

// Standard RDNA if/else EXEC inversion block: `s_andn2_b64 exec, s[saved], exec` (or b32 in wave32)
// followed by `s_cbranch_execz` without intervening writes to EXEC or `s[saved]`. Returns `saved`, or -1.
static s32 else_invert_saved_sgpr(const Translator& t, const Program& p, u32 b) {
    const Block& blk = p.blocks[b];
    if (blk.end <= blk.first + 1 || p.insts[blk.end - 1].op != OP_S_CBRANCH_EXECZ)
        return -1;
    for (u32 i = blk.end - 1; i > blk.first; i--) {
        const RdnaInst& in = p.insts[i - 1];
        if ((in.op == OP_S_ANDN2_B64 || in.op == OP_S_ANDN2_B32) && is_exec(in.dst[0]) &&
            in.src[0].kind == OPND_SGPR && is_exec(in.src[1])) {
            u32 saved = in.src[0].reg;
            u32 width = in.op == OP_S_ANDN2_B64 ? 2u : 1u;
            bool clobbered = false;
            for (u32 k = i; k < blk.end - 1 && !clobbered; k++)
                clobbered = writes_exec(p.insts[k]) || writes_any(t, p.insts[k], saved, width);
            if (!clobbered)
                return (s32)saved;
            return -1;
        }
        if (writes_exec(in))
            return -1;
    }
    return -1;
}

// Block ending with `s_and_saveexec_b64 s[saved], ...` (or b32) followed by `s_cbranch_execz` without
// intervening writes to EXEC or `s[saved]`. Returns `saved`, or -1.
static s32 saveexec_branch_sgpr(const Translator& t, const Program& p, u32 b) {
    const Block& blk = p.blocks[b];
    if (blk.end <= blk.first + 1 || p.insts[blk.end - 1].op != OP_S_CBRANCH_EXECZ)
        return -1;
    for (u32 i = blk.end - 1; i > blk.first; i--) {
        const RdnaInst& in = p.insts[i - 1];
        if ((in.op == OP_S_AND_SAVEEXEC_B64 || in.op == OP_S_AND_SAVEEXEC_B32) &&
            in.dst[0].kind == OPND_SGPR) {
            u32 saved = in.dst[0].reg;
            u32 width = in.op == OP_S_AND_SAVEEXEC_B64 ? 2u : 1u;
            bool clobbered = false;
            for (u32 k = i; k < blk.end - 1 && !clobbered; k++)
                clobbered = writes_exec(p.insts[k]) || writes_any(t, p.insts[k], saved, width);
            if (!clobbered)
                return (s32)saved;
            return -1;
        }
        if (writes_exec(in))
            return -1;
    }
    return -1;
}

// Iterates the tags to a fixed point from the program's start. `late` (per block): registers to take as
// values where blocks start (they become values there anyway); adds those that joins made values after the
// block had passed on a loaded dword to its successors. Whether it added any. `passed`: scratch, a flag per
// block.
static bool tags_fixpoint(Translator& t, JoinValues* late, bool* passed) {
    Program& p = t.program;
    bool* reached = t.block_reached;
    memset(reached, 0, p.block_count);
    memset(passed, 0, p.block_count);
    s32* else_saved = (s32*)malloc(p.block_count * sizeof(s32));
    s32* save_branch = (s32*)malloc(p.block_count * sizeof(s32));
    u32* else_slot = (u32*)malloc(p.block_count * sizeof(u32));
    u32 else_count = 0;
    if (else_saved && save_branch && else_slot) {
        for (u32 b = 0; b < p.block_count; b++) {
            else_saved[b] = else_invert_saved_sgpr(t, p, b);
            save_branch[b] = saveexec_branch_sgpr(t, p, b);
            else_slot[b] = else_saved[b] >= 0 ? else_count++ : ~0u;
        }
    }
    TagState* then_entry = else_count ? (TagState*)calloc(else_count, sizeof(TagState)) : nullptr;
    bool* then_reached = else_count ? (bool*)calloc(else_count, sizeof(bool)) : nullptr;
    if (else_count && (!then_entry || !then_reached))
        else_count = 0;
    // Exit-state cache: tags_transfer is a pure function of the entry state, so a block whose entry
    // has not changed since it was last processed reuses its exit state; merges still run every round.
    TagState* exit_cache = (TagState*)malloc((usize)p.block_count * sizeof(TagState));
    u32* entry_ver = (u32*)calloc(p.block_count, sizeof(u32));
    u32* done_ver = (u32*)calloc(p.block_count, sizeof(u32));
    bool cache_ok =
        p.block_count != 0 && exit_cache != nullptr && entry_ver != nullptr && done_ver != nullptr;
    if (!cache_ok) {
        free(exit_cache);
        free(entry_ver);
        free(done_ver);
        exit_cache = nullptr;
        entry_ver = nullptr;
        done_ver = nullptr;
    } else {
        entry_ver[0] = 1; // block 0's entry is set below, before any processing
    }

    // If an ordinary CFG edge previously left the destination and its late
    // conversion set unchanged, repeat merging only when either exact version
    // changes. The special if/else entry states have separate transfer rules
    // and intentionally retain their original computation/order.
    struct EdgeStamp { u32 source, destination; };
    EdgeStamp* edge_stamps = cache_ok ? (EdgeStamp*)calloc(2ull * p.block_count, sizeof(EdgeStamp)) : nullptr;
    u64 added = 0;
    tags_entry(t, *t.info, t.block_entry[0]);
    reached[0] = true;
    // Joins only ever lower tags (table addresses to a table not known, loaded dwords to modified ones,
    // anything to TAG_NONE), so this terminates.
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 b = 0; b < p.block_count; b++) {
            if (!reached[b])
                continue;
            TagState s;
            const TagState* state = &s;
            if (cache_ok && done_ver[b] == entry_ver[b]) {
                // The cached exit is immutable until this block is processed
                // again; edge merges only write destination entry snapshots.
                state = &exit_cache[b];
            } else {
                s = t.block_entry[b];
                for (u32 i = p.blocks[b].first; i != p.blocks[b].end; i++)
                    tags_transfer(t, s, p.insts[i], i);
                if (cache_ok) {
                    exit_cache[b] = s;
                    done_ver[b] = entry_ver[b];
                    state = &exit_cache[b];
                }
            }
            passed[b] = true;
            for (u32 k = 0; k < 2; k++) {
                s32 n = p.blocks[b].next[k];
                if (n < 0)
                    continue;
                // In an RDNA if/else EXEC diamond (`s_and_saveexec s[saved]; s_cbranch_execz else` ->
                // `else: s_andn2 exec, s[saved], exec; s_cbranch_execz end`), a wave that skipped the
                // then-branch with EXEC=0 enters `else` with EXEC=s[saved] != 0 and never takes the
                // `s_cbranch_execz end` edge with live lanes. Propagate only the then-branch state on k==0.
                bool ordinary = !else_count || ((else_saved[b] < 0 || k != 0) && else_saved[n] < 0);
                EdgeStamp* stamp = edge_stamps && ordinary ? &edge_stamps[b * 2 + k] : nullptr;
                if (stamp && stamp->source == done_ver[b] && stamp->destination == entry_ver[n])
                    continue;
                const TagState* out = state;
                TagState s_then;
                if (else_count && else_saved[b] >= 0 && k == 0) {
                    u32 slot = else_slot[b];
                    if (!then_reached[slot])
                        continue;
                    s_then = then_entry[slot];
                    for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++)
                        tags_transfer(t, s_then, p.insts[i], i);
                    out = &s_then;
                }
                if (else_count && else_saved[n] >= 0 && !(k == 0 && save_branch[b] == else_saved[n])) {
                    u32 nslot = else_slot[n];
                    if (!then_reached[nslot]) {
                        tags_first_entry(then_entry[nslot], *out, late[n]);
                        then_reached[nslot] = true;
                        changed = true;
                    } else {
                        JoinValues dummy = {};
                        if (tags_merge(t, then_entry[nslot], *out, (u32)n, dummy))
                            changed = true;
                    }
                }
                if (!reached[n]) {
                    tags_first_entry(t.block_entry[n], *out, late[n]);
                    if (cache_ok)
                        entry_ver[n]++;
                    reached[n] = true;
                    changed = true;
                    continue;
                }
                JoinValues made = {};
                bool entry_changed = tags_merge(t, t.block_entry[n], *out, (u32)n, made);
                if (entry_changed) {
                    changed = true;
                    if (cache_ok)
                        entry_ver[n]++;
                } else if (stamp) {
                    bool conversion = false;
                    for (u64 v : made.sgpr) conversion |= v != 0;
                    for (u64 v : made.vgpr) conversion |= v != 0;
                    if (!conversion)
                        *stamp = {done_ver[b], entry_ver[n]};
                }
                if (passed[n]) {
                    for (u32 w = 0; w < 2; w++) {
                        added |= made.sgpr[w] & ~late[n].sgpr[w];
                        late[n].sgpr[w] |= made.sgpr[w];
                    }
                    for (u32 w = 0; w < 4; w++) {
                        added |= made.vgpr[w] & ~late[n].vgpr[w];
                        late[n].vgpr[w] |= made.vgpr[w];
                    }
                }
            }
        }
    }
    free(then_reached);
    free(then_entry);
    free(else_slot);
    free(save_branch);
    free(else_saved);
    free(exit_cache);
    free(entry_ver);
    free(done_ver);
    free(edge_stamps);
    return added != 0;
}

static bool modified_dword(Tag tag) {
    return heap_loaded(tag) && (tag_payload(tag) & HEAP_MODIFIED);
}

// Whether an instruction reads (other than copying it) a register holding a loaded dword on some paths only,
// which nothing can use.
static bool reads_modified(const Translator& t, const TagState& s, const RdnaInst& in, u32 index) {
    if (copies_tags(t, s, in, index))
        return false;
    for (u32 i = 0; i < in.num_src; i++) {
        const RdnaOperand& o = in.src[i];
        u32 count = o.count ? o.count : 1u;
        for (u32 k = 0; k < count && k < 16; k++)
            if ((o.kind == OPND_SGPR && modified_dword(s.sgpr[(o.reg + k) & 127])) ||
                (o.kind == OPND_VGPR && modified_dword(s.vgpr[(o.reg + k) & 255])))
                return true;
    }
    return false;
}

// Whether an instruction the program reaches reads a register holding a loaded dword on some paths only.
static bool modified_read(const Translator& t) {
    const Program& p = t.program;
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        TagState s = t.block_entry[b];
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            if (reads_modified(t, s, p.insts[i], i))
                return true;
            tags_transfer(t, s, p.insts[i], i);
        }
    }
    return false;
}

// GFX7 image instructions don't say what dimension their descriptor has: it comes from the container's list
// (ShaderInfo::gfx7_images).
static bool name_image_dimensions(Translator& t) {
    if (!t.info->gfx7)
        return true;
    Program& p = t.program;
    const Gfx7Image* images = (const Gfx7Image*)(t.code + t.code_size);
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        TagState s = t.block_entry[b];
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            RdnaInst& in = p.insts[i];
            if (in.enc == ENC_MIMG) {
                Tag tag = tag_of(s, in.src[1]);
                u32 index = descriptor_of(s, in.src[1]), dims = 0;
                for (u32 k = 0; heap_loaded(tag) && k < t.info->gfx7_images; k++)
                    if (images[k].parameter == heap_parameter(tag) &&
                        (index == NO_DESCRIPTOR || images[k].index == index))
                        dims |= 1u << images[k].dim;
                // shortcut: one of several descriptors, picked at run time, needs all of its table's images
                // to have one dimension; follow the loads that reach the instruction when a program mixes
                // them.
                if (!dims || (dims & (dims - 1))) {
                    translator_fail(t, "%s at 0x%x through a descriptor of unknown dimension",
                                    rdna_op_name(in.op), in.offset);
                    return false;
                }
                in.mem.dim = (u8)__builtin_ctz(dims);
            }
            tags_transfer(t, s, in, i);
        }
    }
    return true;
}

static bool analyze_tags(Translator& t, FlatRetryTags* retry) {
    Program& p = t.program;
    if (retry && retry->entry) {
        // Same decoded graph, target and native non-RT guest inputs. Neither tag
        // propagation nor xor analysis depends on the IR flat/branchy choice.
        // Spill discovery can fall back under allocation pressure; reuse only
        // when the newly selected lane/representation inputs agree exactly.
        bool same = retry->wave32 == t.wave32 && retry->exact == t.exact && retry->split == t.split &&
                    retry->lanes == t.lanes && retry->wave_lanes == t.wave_lanes &&
                    retry->vgpr_count == t.vgpr_count && retry->group_waves == t.group_waves &&
                    retry->wave_threads == t.wave_threads &&
                    !memcmp(retry->spill_slot, t.spill_slot, sizeof(t.spill_slot)) &&
                    !memcmp(retry->spill_lanes, t.spill_lanes, sizeof(t.spill_lanes)) &&
                    ((!retry->lane_read && !t.lane_read_value) ||
                     (retry->lane_read && t.lane_read_value &&
                      !memcmp(retry->lane_read, t.lane_read_value, p.count)));
        if (same) {
            t.block_entry = retry->entry;
            t.block_reached = retry->reached;
            t.xor_swap_role = retry->xor_role;
            retry->entry = nullptr;
            retry->reached = nullptr;
            retry->xor_role = nullptr;
            translate_release_retry(*retry);
            return name_image_dimensions(t) && analyze_liveness(t) && analyze_lane_writes(t);
        }
        translate_release_retry(*retry);
    }
    t.xor_swap_role = (u8*)calloc(p.count + 1, 1);
    if (!t.xor_swap_role)
        return false;
    find_xor_swaps(t);
    t.block_entry = (TagState*)calloc(p.block_count, sizeof(TagState));
    t.block_reached = (bool*)calloc(p.block_count, 1);
    JoinValues* late = (JoinValues*)calloc(p.block_count, sizeof(JoinValues));
    bool* passed = (bool*)calloc(p.block_count, 1);
    if (!t.block_entry || !t.block_reached || !late || !passed) {
        free(late);
        free(passed);
        return false;
    }
    // A loaded dword that a join makes a value (see merged_tag) at a block that has already passed on the
    // address (the path bringing the value came later, a loop's back edge, say): the blocks after it saw
    // the address, and registers it was copied to keep it there, which their joins only lower to neither
    // (HEAP_MODIFIED) once the value comes, though every path holds the value. Where something reads a
    // register left so, iterate again with such registers values from where those blocks start, until no join
    // makes another one a value late (elsewhere the tags are right, if less precise than they could be).
    if (tags_fixpoint(t, late, passed) && modified_read(t))
        while (tags_fixpoint(t, late, passed))
            continue;
    free(late);
    free(passed);
    return name_image_dimensions(t) && analyze_liveness(t) && analyze_lane_writes(t);
}

// --- failure details ---------------------------------------------------------------------------------

static const char* tag_text(Tag tag) {
    switch (tag_kind(tag)) {
    case TAG_MASK:
        return "a lane mask";
    case TAG_HEAP:
        if (!heap_loaded(tag))
            return "a table address";
        return tag_payload(tag) & HEAP_MODIFIED ? "a descriptor on some paths" : "a descriptor";
    case TAG_ROOT_HI:
        return "a root buffer address";
    case TAG_VB_TABLE:
    case TAG_VB_DESC:
        return "vertex buffers";
    case TAG_PC:
        return "a code address";
    case TAG_BVH:
        return "a value computed from a descriptor";
    default:
        return "a value";
    }
}

static bool writes_register(const RdnaInst& in, bool vector, u32 reg) {
    if (!writes_destination(in))
        return false;
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& o = in.dst[d];
        if (vector && o.kind == OPND_VGPR) {
            u32 count = o.count ? o.count : 1u;
            if (reg >= o.reg && reg < o.reg + count)
                return true;
        } else if (!vector && overlaps(o, reg, 1)) {
            return true;
        }
    }
    return false;
}

void describe_tag_loss(const Translator& t, bool vector, u32 reg, char* out, usize size) {
    const Program& p = t.program;
    out[0] = 0;
    s32 at = find_instruction(p, t.inst_offset);
    if (at < 0)
        return;
    u32 b = p.block_of[at];
    for (u32 i = (u32)at; i-- > p.blocks[b].first;) {
        if (writes_register(p.insts[i], vector, reg)) {
            snprintf(out, size, " (written at 0x%x by %s)", p.insts[i].offset, rdna_op_name(p.insts[i].op));
            return;
        }
    }
    // What each way into the block brings. The first block is also entered at the program's start, and
    // only there unless a loop comes back to it.
    bool loops_back = false;
    for (u32 k = 0; k < p.block_count && b == 0; k++)
        loops_back |= t.block_reached[k] && (p.blocks[k].next[0] == 0 || p.blocks[k].next[1] == 0);
    if (b == 0 && !loops_back) {
        snprintf(out, size, " (not written since the program's start)");
        return;
    }
    usize n = (usize)snprintf(out, size, " (joining at 0x%x:%s", p.insts[p.blocks[b].first].offset,
                              b == 0 ? " the program's start" : "");
    u32 listed = b == 0 ? 1 : 0;
    for (u32 k = 0; k < p.block_count && n < size; k++) {
        const Block& from = p.blocks[k];
        if (!t.block_reached[k] || (from.next[0] != (s32)b && from.next[1] != (s32)b))
            continue;
        TagState s = t.block_entry[k];
        for (u32 i = from.first; i < from.end; i++)
            tags_transfer(t, s, p.insts[i], i);
        Tag tag = vector ? s.vgpr[reg & 255] : s.sgpr[reg & 127];
        n += (usize)snprintf(out + n, size - n, "%s %s at 0x%x", listed++ ? "," : "", tag_text(tag),
                             p.insts[from.end - 1].offset);
    }
    if (n < size)
        snprintf(out + n, size - n, ")");
}

// --- driver ------------------------------------------------------------------------------------------

void translator_fail(Translator& t, const char* format, ...) {
    if (t.failed)
        return;
    t.failed = true;
    va_list args;
    va_start(args, format);
    vsnprintf(t.out->error, sizeof(t.out->error), format, args);
    va_end(args);
}

void translate_release_retry(FlatRetryTags& retry) {
    free(retry.program.insts);
    free(retry.program.blocks);
    free(retry.program.block_of);
    free(retry.entry);
    free(retry.reached);
    free(retry.xor_role);
    free(retry.lane_read);
    retry = {};
}

void translate_release(Translator& t) {
    free(t.program.insts);
    free(t.program.blocks);
    free(t.program.block_of);
    free(t.block_entry);
    free(t.block_reached);
    free(t.xor_swap_role);
    free(t.live_in);
    free(t.value_live_in);
    free(t.flat_defs);
    free(t.lane_write);
    free(t.lane_read_value);
    exec_nesting_release(t.exec_nesting);
    t.exec_nesting = nullptr;
    if (t.rt)
        rt_release(*t.rt);
    free(t.rt);
    t.rt = nullptr;
    t.body.release();
}

// The group size a mesh program's prologue assumes, where it says: it turns the first thread's vertex
// index (v5) into the group's index with a shift by log2 of the threads per group. 0 if it doesn't.
static u32 mesh_prologue_threads(const Translator& t) {
    const Program& p = t.program;
    for (u32 i = 0; i < p.count && i < 32; i++) {
        const RdnaInst& in = p.insts[i];
        bool shift = in.op == OP_V_LSHRREV_B32 && in.dst[0].kind == OPND_VGPR &&
                     in.dst[0].reg == MESH_VERTEX_VGPR && in.src[1].kind == OPND_VGPR &&
                     in.src[1].reg == MESH_VERTEX_VGPR;
        // Inline integers 0..30 are encoded as 128..158.
        if (shift && in.src[0].kind == OPND_INLINE && in.src[0].reg >= 128 && in.src[0].reg <= 158)
            return 1u << (in.src[0].reg - 128);
    }
    return 0;
}

// Exact lanes for compute and mesh shaders (see translate.h): desktop waves of 32 lanes (or 64 lanes for
// Wave64 compute on GPUs supporting Wave64), one console wave each.
static bool choose_lanes(Translator& t) {
    const ShaderInfo& info = *t.info;
    t.lanes = 1;
    t.wave_lanes = 32;
    t.exact = info.stage == SHADER_COMPUTE || info.stage == SHADER_MESH;
    if (!t.exact)
        return true;
    u32 console_wave = t.wave32 ? 32u : 64u;
    u32 threads = 1;
    for (u32 i = 0; i < 3; i++)
        threads *= info.threads[i] ? info.threads[i] : 1u;
    if (info.stage == SHADER_MESH) {
        threads = info.mesh_threads;
        u32 assumed = mesh_prologue_threads(t);
        if (assumed && assumed != threads) {
            translator_fail(t, "mesh program assumes %u threads per group, its pipeline launches %u", assumed,
                            threads);
            return false;
        }
        if (!threads || info.mesh_max_vertices > MESH_MAX_OUTPUTS ||
            info.mesh_max_primitives > MESH_MAX_OUTPUTS) {
            translator_fail(t, "mesh groups of %u threads, %u vertices, %u primitives", threads,
                            info.mesh_max_vertices, info.mesh_max_primitives);
            return false;
        }
    }
    t.wave_threads = threads;
    t.group_waves = (threads + console_wave - 1) / console_wave;
    u32 desktop_max = info.stage == SHADER_MESH ? MESH_MAX_DESKTOP_THREADS : 1024u;
    bool can_wave64 = info.stage == SHADER_COMPUTE && !t.wave32 && t.target->wave_min <= 64 &&
                      t.target->wave_max >= 64 && t.group_waves * 64u <= 1024u;
    if (can_wave64) {
        t.wave_lanes = 64;
        t.lanes = 1;
    } else {
        if (t.target->wave_min > 32 || t.target->wave_max < 32) {
            translator_fail(t, "desktop waves of %u-%u lanes cannot run a wave%u program lane for lane",
                            t.target->wave_min, t.target->wave_max, console_wave);
            return false;
        }
        t.wave_lanes = 32;
        t.lanes = t.wave32 ? 1 : 2;
        // A group of one console wave has no barriers between its lanes, which two desktop waves would need.
        if (t.lanes == 2 && t.may_split && t.group_waves > 1 && threads % 64 == 0 && threads <= desktop_max &&
            waves_split(t)) {
            t.split = true;
            t.lanes = 1;
            t.group_waves *= 2;
        }
    }
    if (t.group_waves * (u32)t.wave_lanes > desktop_max) {
        translator_fail(t, "%u threads per group", threads);
        return false;
    }
    return true;
}

// Ray tracing programs: those with an intersection (see TAG_BVH).
static bool has_bvh_intersection(const Program& p) {
    for (u32 i = 0; i < p.count; i++)
        if (p.insts[i].op == OP_IMAGE_BVH_INTERSECT_RAY || p.insts[i].op == OP_IMAGE_BVH64_INTERSECT_RAY)
            return true;
    return false;
}

// 32-bit FNV-1a: cheap next to a translation, and the host computes the same once per program.
u32 shader_code_tag(const void* code, u32 size) {
    const u8* p = (const u8*)code;
    u32 h = 0x811C9DC5u;
    for (u32 i = 0; i < size; i++)
        h = (h ^ p[i]) * 0x01000193u;
    return h ? h : 1; // 0 marks an empty entry
}

u32 write_miss_entry(const Translator& t) {
    u32 entry = (t.code_tag * SHADER_DIRECTORY_MISS_HASH) >> (32 - SHADER_WRITE_MISS_ENTRY_BITS);
    return SHADER_WRITE_MISS_OFFSET + entry * SHADER_WRITE_MISS_ENTRY_BYTES;
}

u32 loop_cap_entry(const Translator& t) {
    u32 entry = (t.code_tag * SHADER_DIRECTORY_MISS_HASH) >> (32 - SHADER_WRITE_MISS_ENTRY_BITS);
    return SHADER_LOOP_CAP_OFFSET + entry * SHADER_LOOP_CAP_ENTRY_BYTES;
}

u32 loop_cap_info(const Translator& t, u32 cap) {
    return ((u32)(t.info->stage + 1) << 24) | cap;
}

void translate_memory_summary(Translator& t) {
    find_slot_uses(t);
    find_memory_ordering(t);
    if (t.out)
        t.out->writes_memory = t.writes_memory;
}

bool translate_prepare(Translator& t, const void* code, u32 size, const ShaderInfo& info,
                       const ShaderTarget& target, TranslatedShader* out, bool keep_exec_guards,
                       Program* prepared, bool defer_summary, FlatRetryTags* retry) {
    t.info = &info;
    t.target = &target;
    t.out = out;
    t.code = (const u8*)code;
    t.code_tag = shader_code_tag(code, size);
    size -= info.gfx7_images * (u32)sizeof(Gfx7Image) + info.gfx7_uses * (u32)sizeof(Gfx7Use);
    t.code_size = size;
    t.keep_exec_guards = keep_exec_guards;
    bool ok = true;
    if (retry && retry->program.insts)
        prepared = &retry->program;
    if (prepared) {
        t.program = *prepared;
        *prepared = {};
    } else {
        ok = decode_program(code, size, info.gfx7 != 0, info.stage == SHADER_VERTEX && info.es_item_dwords,
                            t.program, out->error, sizeof(out->error)) &&
             build_blocks(t.program, out->error, sizeof(out->error)) &&
             end_endless_paths(t.program, info.stage == SHADER_COMPUTE, out->error, sizeof(out->error));
    }
    // Ray tracing programs walk the acceleration structure's console memory themselves (see TAG_BVH), which
    // no desktop structure has the layout of. Until they are lifted onto desktop ray queries, they run
    // against an empty structure: whatever node they ask about holds nothing, and every ray misses.
    t.ray_tracing = ok && has_bvh_intersection(t.program);
    if (ok) {
        detect_wave_size(t);
        // PGM_RSRC1.VGPRS is in blocks of four (wave64) or eight (wave32); see AMDGPU Usage,
        // GRANULATED_WORKITEM_VGPR_COUNT. A container already carries a decoded count.
        u32 count = info.vgpr_count ? info.vgpr_count : info.vgpr_blocks * (t.wave32 ? 8u : 4u);
        t.vgpr_count = count <= 256 ? count : 0;
        find_spill_vgprs(t);
        ok = choose_lanes(t) && analyze_tags(t, retry);
    }
    if (ok && (!defer_summary || t.ray_tracing))
        translate_memory_summary(t);
    if (ok && t.ray_tracing)
        ok = find_acceleration_structures(t);
    if (ok && t.ray_tracing) {
        // Traversal loops lifted onto desktop ray queries (translate_rt.h); those that can't be keep tracing
        // an empty structure, and so does all of a program the analysis can't follow.
        t.rt = (RtAnalysis*)calloc(1, sizeof(RtAnalysis));
        if (t.rt && !rt_analyze(t, *t.rt)) {
            rt_release(*t.rt);
            free(t.rt);
            t.rt = nullptr;
        }
        bool empty = !t.rt;
        for (u32 q = 0; t.rt && q < t.rt->query_count; q++)
            empty |= t.rt->queries[q].failure[0] != 0;
        out->empty_acceleration_structure = empty;
        t.rt_memory = !empty;
    }
    return ok;
}

// One translation; with `keep_exec_guards`, every vector write keeps its EXEC guard. Sets `*recheck` if
// emission found an instruction the lane analysis modelled wrongly.
static bool translate_once(const void* code, u32 size, const ShaderInfo& info, const ShaderTarget& target,
                           TranslatedShader* out, bool keep_exec_guards, bool* recheck) {
    Text keep = out->hlsl;
    memset(out, 0, sizeof(*out));
    out->hlsl = keep;
    out->hlsl.clear();
    Translator t = {};
    bool hlsl_keep = keep_exec_guards || (info.stage != SHADER_COMPUTE && info.stage != SHADER_MESH);
    bool ok = translate_prepare(t, code, size, info, target, out, hlsl_keep);
    if (ok) {
        emit_program(t);
        ok = !t.failed && !t.body.failed && !out->hlsl.failed;
    }
    *recheck = t.lane_check_failed;
    translate_release(t);
    return ok;
}

bool shader_translate(const void* code, u32 size, const ShaderInfo& info, const ShaderTarget& target,
                      TranslatedShader* out) {
    // A console driver value the root signature doesn't know following a mesh shader's user data: the
    // program would read root data the desktop signature doesn't have. The linked parameters of mesh
    // pipelines are narrower than a row, each on a row of its own (ShaderInfo::mesh_param_link), which DXC
    // doesn't keep when it packs HLSL declarations: the IR front end declares them.
    // Quad sample masks (ShaderInfo::ps_quad_mask), geometry pipelines and GFX7 code are the IR front end's
    // only.
    bool unknown_root = info.stage == SHADER_MESH && info.mesh_root_end != mesh_user_end(info);
    if (unknown_root || mesh_params_linked(info) || info.ps_quad_mask || info.es_item_dwords || info.gfx7) {
        Text keep = out->hlsl;
        memset(out, 0, sizeof(*out));
        out->hlsl = keep;
        out->hlsl.clear();
        if (unknown_root)
            snprintf(out->error, sizeof(out->error),
                     "mesh shader whose root data ends at s%u, but its user SGPRs at s%u", info.mesh_root_end,
                     mesh_user_end(info));
        else if (info.es_item_dwords)
            snprintf(out->error, sizeof(out->error), "a vertex or geometry shader of a geometry pipeline");
        else if (info.gfx7)
            snprintf(out->error, sizeof(out->error), "GFX7 code");
        else if (info.ps_quad_mask)
            snprintf(out->error, sizeof(out->error), "a pixel shader under a per-pixel quad sample mask");
        else
            snprintf(out->error, sizeof(out->error), "a program of a mesh pipeline with linked parameters");
        return false;
    }
    bool recheck = false;
    bool ok = translate_once(code, size, info, target, out, false, &recheck);
    // The lane analysis is only an optimization: where emission disagrees with it, do without.
    if (recheck)
        ok = translate_once(code, size, info, target, out, true, &recheck);
    return ok;
}
