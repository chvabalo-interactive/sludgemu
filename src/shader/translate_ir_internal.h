// The IR front end's internals (see translate_ir.h): the translation context and the API instruction
// emitters build on. The emitters mirror the HLSL ones (translate_alu.cpp, translate_memory.cpp, ...) op
// for op: same decisions, same failures, same results; only the vocabulary differs.
//
// How the model maps onto the IR (see translate.h for the model itself):
//
// - Registers are IR variables (ir_var/ir_var_read/ir_var_write), which the IR builder turns into SSA
//   values as blocks are filled: every SGPR, EXEC (s126/s127) and VCC included, is an i32 variable, SCC
//   an i1 variable, every VGPR one i32 variable per half (one for wave32 programs), every spill lane in
//   use one. The prologue block writes all of them (user data, system values, the rest 0), so reads never
//   see undef. Read registers with ti_sgpr / ti_vgpr (as held) or through the operand readers below.
// - Masks are i32 broadcast masks as in the HLSL (all ones or zero per lane); ti_exec_cond compares
//   EXEC with 0, which folds to the condition while EXEC is a known select. Mask bits are ballots.
// - Vector writes go through ti_write_vgpr: a select of the new value under EXEC (and the lane analysis'
//   whole writes), so the code has no branches on EXEC. Values that may not be computed in lanes outside
//   EXEC (side effects, faulting reads, derivatives) go inside ti_begin_guard / ti_end_guard, a real
//   branch, where writes are plain.
// - Blocks are the program's blocks 1:1 (plus edge blocks where joins convert registers, and a prologue
//   block first). Branch conditions are wave-uniform as in the HLSL. Emitters only add blocks through
//   the guard API.
// - Wave operations (ballots, WaveAnyTrue, WaveReadLaneAt, ...) are side effects to the IR: never merged,
//   never removed. Emitters compute them only where their value is used: ti_mask_bits/ti_wave_any reuse
//   one ballot per mask value and block, and SCC results are only built where SCC is read before being
//   written again (ti_scc_needed).
// - Resources: the user data constant buffer (b0 space100, read as cbufferLoadLegacy rows), the
//   descriptor shadow (t0 space101), root descriptors (raw views t/u<register> space100), inline
//   samplers (s<i> space103) and the descriptor heaps (createHandleFromHeap). Handles are made where they
//   are used (ir_optimize merges them along the dominator tree); the helpers record which root-bound
//   resources the program declares.
// - Memory accesses (translate_ir_memory.cpp) are one dx.op call each, its components extracted. Buffer
//   accesses go through read-write handles (every buffer view is an unordered access view on desktop).
//   Reads through a descriptor whose desktop view the shadow's kind decides (formatted buffer loads, image
//   reads) branch on the kind; the block driver puts a run of them through one descriptor under one branch
//   (ti_emit_view_region), each arm emitting the run with its view forced (view_forced), the registers they
//   write meeting at the join. Image loads, stores and gathers branch the same way on the type of value
//   their slot's view holds (ti_emit_element_region, element_forced).
//
// Adding an instruction family: write `bool ti_emit_<family>(IrTranslator& x, const RdnaInst& in)` in a
// translate_ir_<family>.cpp mirroring the HLSL emitter, using the operand readers, ti_write_vgpr /
// ti_write_sgpr and the resource helpers, and dispatch to it from ti_emit_instruction (translate_ir.cpp).
// Fail with translator_fail(x.t, ...) exactly where the HLSL emitter fails, and with a reason where the
// IR front end doesn't port something yet.

#pragma once

#include <string.h>

#include "common/array.h"
#include "shader/dxil_ops.h"
#include "shader/translate_internal.h"
#include "shader/translate_ir.h"
#include "shader/translate_rt.h"

struct TiConversion {
    IrVar var;
    IrVal value;
};

#define TI_MAX_HOISTED          16 // masks one vector instruction reads as data
#define TI_MAX_WAVE_CACHE       16
#define TI_MAX_KIND_CACHE       16 // descriptors whose view kind one program block tests
#define TI_MAX_WRITE_MISS_CACHE 16 // (descriptor, active) pairs already checked in one program block
#define TI_MAX_CAPTURE          8  // destination registers of one buffer load

// DXIL's atomicBinOp operations on resources (DXIL.rst, AtomicBinOpCode; not LLVM's atomicrmw numbering).
enum DxilResourceAtomic : u32 {
    DX_ATOMIC_ADD = 0,
    DX_ATOMIC_AND = 1,
    DX_ATOMIC_OR = 2,
    DX_ATOMIC_XOR = 3,
    DX_ATOMIC_IMIN = 4,
    DX_ATOMIC_IMAX = 5,
    DX_ATOMIC_UMIN = 6,
    DX_ATOMIC_UMAX = 7,
    DX_ATOMIC_EXCHANGE = 8,
};

// What the wave operation cache remembers (see ti_mask_bits).
enum TiWaveOp : u8 {
    TI_WAVE_BALLOT,     // extracted dword (part 0 or 1) of WaveActiveBallot(key != 0)
    TI_WAVE_BALLOT_RAW, // raw uint4 WaveActiveBallot(key != 0) shared across part 0 and part 1
    TI_WAVE_ANY,        // WaveAnyTrue(key), key an i1
    TI_WAVE_LANE,       // WaveReadLaneAt(key, key2)
};

struct TiWaveEntry {
    TiWaveOp op;
    IrVal key, key2;
    IrVal value;
};

struct TiLazyVgpr {
    IrVal old_val;   // committed vgpr_var value before deferred writes
    IrVal exec_val;  // SSA IrVal of ti_sgpr(x, SRC_EXEC_LO + part) under which new_val was written
    IrVal exec_cond; // cached i1 (exec_val != 0)
    IrVal new_val;   // latest unmasked value written for active lanes
    bool active;
    bool in_list;
};

// A fed traversal region's state (see translate_ir_rt.cpp), per lane: whether the region was entered (the
// desktop query traced), whether the lane's query still runs, whether its candidate's triangle node comes
// next (phase 1) or a new candidate (0), whether the last fed node was a triangle and the committed distance
// before it, the candidate's triangle node pointer and intersection results, the node and results fed this
// time (has: any; instance: an instance node), and the values the walk's base and ray registers had where
// the region was entered (instance nodes start from them) with the top-level structure's address >> 8.
struct TiFeed {
    IrVar active, phase, was_triangle, t_before, triangle, results[4], fed_results[4], base[2], ray[9], tlas;
};

struct IrTranslator {
    // The analyses and the emission state shared with the HLSL emitter: tags before the instruction being
    // emitted (t.tags), the half (t.half), whether it is a per-lane instruction (t.in_lane_op), the lane
    // analysis' verdict (t.write_all_lanes, t.lane_written, t.lane_check_failed), t.exec_bits, t.copying,
    // t.dpp_active / t.dpp_has_mask, t.root_used, t.uses_lds. Failures go through translator_fail(x.t).
    Translator t;
    IrModule* m;
    IrShaderDesc* desc;

    // Register variables.
    IrVar sgpr_var[128];
    IrVar scc_var;
    IrVar vgpr_var[256][2]; // [register][half]; half 1 only with two lanes per thread
    IrVar spill_var[SHADER_MAX_SPILL_VGPRS][64];

    // Lazy EXEC-masked VGPR commits within one IR basic block: avoids emitting redundant
    // select(exec, new, old) + bitcast chains between consecutive lane-local VALU ops under the same EXEC.
    TiLazyVgpr lazy_vgpr[256][2];
    u16 lazy_list[512];
    u32 lazy_count;
    bool lazy_vgpr_ok;

    // Blocks: the IR block of each program block (IR_NO_BLOCK where unreached), the program's end as a
    // jump target (made when needed), and how many edges into each block are expected and emitted (a block
    // is sealed when all are).
    IrBlock* block_ir;
    u32* edges_expected;
    u32* edges_emitted;
    IrBlock exit_block;

    // Loop caps (see SHADER_LOOP_CAP_PIXEL): per program block, the cap of the loop it heads (0: none, or a
    // loop that needs no counter) and its counter variable, and the block's place in the reverse postorder
    // (an edge to a header placed no later than the edge's start goes back). Waves at a cap leave by one
    // block (made when needed), which notes the loop the variables name.
    u32* loop_cap;
    // Per block: whether LDS may have been written since the last fence on some path into it (see
    // plan_lds_fences), where IrTranslator::lds_written starts.
    u8* lds_written_at;
    // Mesh shaders: per block, whether its s_barrier is left out (plan_mesh_barriers); the block emitted.
    u8* no_barrier;
    u32 block;
    IrVar* loop_counter;
    u32* rpo_index;
    IrBlock capped_block;
    IrVar capped_site;       // the capped loop header's code offset
    IrVar capped_info;       // loop_cap_info of its cap
    IrVar capped_compare[3]; // the way out's compare: its operands, one more than its code offset (or 0s)
    IrVar capped_hit;        // multi-wave groups with s_barrier: wave hit a cap and breaks enclosing loops
    bool break_at_cap;     // multi-wave groups with s_barrier: break out of capped loops instead of returning
    IrVar float_mode;      // MODE bits 7:0; scalar writes follow the shader's control flow
    u8 float_mode_init;    // initial MODE bits 7:0
    bool float_mode_const; // no instruction in the program modifies MODE bits 7:0
    bool capped_compares;  // some latch has one (the capped block notes them)
    // The program's ends jump to the exit block rather than return where they are: graphics stages that
    // store their outputs there, and mesh shaders with a capped loop (see emit_capped).
    bool ends_at_exit;
    // Deferred directory-miss recording (see directory_miss / ti_flush_directory_miss): holds up to two
    // distinct in-bounds missed pages per sub-lane (handles straddling dual-page misses and split waves)
    // plus an out-of-bounds (>= 1 TiB) flag, flushed once at shader exit or discard via atomic CAS so an
    // unmapped/OOB page never starves a valid unrouted page and concurrent stores never race.
    IrVar deferred_miss_first[2];
    IrVar deferred_miss_last[2];
    IrVar deferred_miss_oob;
    bool deferred_miss_used;

    // Lifted ray queries (translate_ir_rt.cpp): the desktop ray query object of each query and half.
    IrVal rt_query[RT_MAX_QUERIES][2];
    // Regions fed candidates (RtQuery::feed, where the translation can: one lane per thread, not flat).
    bool rt_feeds[RT_MAX_QUERIES];
    TiFeed rt_feed[RT_MAX_QUERIES];

    // Values the prologue computes once (they dominate every block).
    IrVal lane;         // WaveGetLaneIndex (masked to 0..31 when mesh_subwave)
    IrVal upper_half;   // split waves: whether this one is the console wave's lanes 32..63
    IrVal raw_lane;     // raw WaveGetLaneIndex (0..63 on Wave64); equals `lane` unless mesh_subwave
    IrVal subwave_base; // raw_lane & 32u (0 or 32) when mesh_subwave, else IR_NONE
    IrVal thread[2];    // the console flat thread index of each half's lane
    IrArray lds;        // groupshared memory, program_lds_bytes / 4 dwords; ~0u without LDS
    u32 lds_dwords;     // its size, which LDS accesses are bounded to (see translate_ir_memory.cpp)
    bool lds_wraps;     // accesses past the end start over (see ti_geometry_lds)

    // How the program orders memory between waves (plan_memory_ordering, before building): the DXIL
    // barrier bits that fence unordered access memory where the program syncs or invalidates caches (0 when
    // it writes no such memory: no other wave of the dispatch can then change what it reads), and whether
    // its read-write views are globally coherent (it reads past the near caches somewhere, glc/dlc).
    u32 uav_fence;
    bool coherent_views;
    // LDS was written since the last barrier or fence in program order (see emit_lds): console lanes of a
    // wave see each other's LDS writes in order, desktop threads only after a fence.
    bool lds_written;

    // SCC liveness (see ti_scc_needed): per instruction, whether SCC is read after it before it is written.
    u8* scc_live_after;
    bool scc_live; // for the instruction being emitted

    // The instruction being emitted.
    // Masks read as data by a per-lane instruction (their bits) and scalars its lane mask result overwrites
    // (their values), read before the halves (see ti_sgpr_data).
    u8 hoisted_reg[TI_MAX_HOISTED];
    IrVal hoisted_bits[TI_MAX_HOISTED];
    u32 hoisted_count;
    IrVal dpp_value;  // DPP: source operand 0 as read across lanes (t.dpp_active)
    IrVal dpp_enable; // DPP: the i1 lane enable (t.dpp_has_mask)

    // Wave operations already computed in the current block.
    IrBlock wave_cache_block;
    u32 wave_cache_count;
    TiWaveEntry wave_cache[TI_MAX_WAVE_CACHE];

    // Guards (ti_begin_guard): the block after the guarded one, while inside.
    IrBlock guard_join;

    bool stub_memory;  // IrTranslateOptions::stub_memory
    IrArray stub_sink; // its stand-in memory, ~0u until used

    // A run of reads whose view the descriptor shadow's kind decides (ti_emit_view_region): emitted once
    // per arm of one branch on the kind, each arm with its view forced; the tags before the run.
    bool view_forced;
    bool view_read_write;
    bool scalar_window, scalar_constant;
    IrVal scalar_handle, scalar_base, scalar_kind;
    TagState region_tags;
    // A run of image loads, stores and gathers through one descriptor (ti_emit_element_region): emitted
    // once per arm of one branch on the type of value the slot's view holds, each arm with its type forced
    // (integer or float); the tags before the run.
    bool element_forced;
    bool element_integer;
    bool element_float3; // in a typed buffer region's arm for SHADOW_ELEMENT_FLOAT3 views
    IrVal element_header; // original aligned descriptor shared by a typed store run, or IR_NONE
    TagState element_tags;
    // Flat programs (see emit_flat): whether this is one, and its state where the block being emitted
    // starts: `flat_live`, control reached it in order; `flat_pc`, the reverse postorder place a jump over
    // the blocks in between goes to.
    bool flat;
    bool flat_possible;       // the program may be built flat (a compute program, see build)
    IrFlatChoice flat_choice; // IrTranslateOptions::flat, or IR_FLAT_ALWAYS when built again flat
    IrVar flat_live;
    IrVar flat_pc;
    // A predicated block's join conversions (flat_conversions): taken from its write_var calls, not made.
    bool taking_conversions;
    Array<TiConversion> conversions;
    // A branchless typed buffer load's arm (emit_branchless_load): the condition under which the arm's view
    // is the slot's (the null view's elsewhere), and the destination writes it makes, held back.
    IrVal view_cond;
    bool each_lane;    // the instruction being emitted is in a flattened descriptor loop
    IrVal lookup_slot; // bounded active-arm descriptor slot across exclusive indexed lookups
    IrVal lookup_index; // index selected across exclusive flat paths, only during their formatted load
    bool capturing;
    u32 capture_count;
    u32 capture_reg[TI_MAX_CAPTURE];
    IrVal capture_value[TI_MAX_CAPTURE];
    // SSA addresses of base, stride and count from one aligned descriptor load. A tag
    // alone doesn't prove adjacency after moves, so compare all three at the access.
    IrVal bounds_words[32][3];

    // The kind conditions of the regions in one program block (kind_cache_block: that block + 1), by
    // descriptor value: tested once per value (see region_kind_is_uav).
    u32 kind_cache_block;
    u32 kind_cache_count;
    IrVal kind_cache_descriptor[TI_MAX_KIND_CACHE];
    IrVal kind_cache_cond[TI_MAX_KIND_CACHE];
    // Per-block deduplication of read-only heap buffer store/atomic checks (note_read_only_store) and
    // hoisting out of emit_element_run's 3-way typed-buffer switch.
    bool element_write_miss_noted;
    u32 write_miss_cache_block;
    u32 write_miss_cache_count;
    IrVal write_miss_cache_descriptor[TI_MAX_WRITE_MISS_CACHE];
    IrVal write_miss_cache_exec[TI_MAX_WRITE_MISS_CACHE];
    // Constant data in the code read at run-time offsets: a local array per pool (t.pc_pools), ~0u where
    // every read is at a known offset.
    IrArray pc_array[SHADER_MAX_PC_POOLS];

    // Root-bound resources the program uses (root descriptors are t.root_used; user data is declared where
    // a read of it survives ir_optimize).
    bool uses_shadow;
    u32 inline_samplers_used; // by index

    // Mesh shaders (translate_ir_mesh.cpp): each vertex output's element in desc->outputs (0xFF where the
    // program declares none), and the vertex index (v5) each half starts with.
    u8 mesh_out_position;
    u8 mesh_out_clip[2];
    u8 mesh_out_cull[2];
    u8 mesh_out_param[32];
    IrVal mesh_vertex[2];

    // Vertex and pixel shaders (translate_ir_graphics.cpp). The input signature is known before emission
    // (ti_graphics_prepare), so loads name their elements as they are emitted; outputs are variables the
    // exports write (0 until then, as the HLSL's `(Output)0`), stored where the program ends.
    u8 input_count;
    u8 input_id[32];    // vertex shaders: element e<i>'s signature element; pixel shaders: attribute p<i>'s
    u8 input_vertex_id; // vertex shaders: SV_VertexID's element, then SV_InstanceID's
    u8 input_instance_id;
    u8 input_barycentrics; // pixel shaders: SV_Barycentrics' element (0xFF: not declared)
    u8 input_front_face;
    u8 input_layer;     // the parameter holding the render target array index
    bool store_outputs; // the exit stores the outputs (graphics stages but pixel shaders without any)
    IrVar out_position[4];
    IrVar out_clip[8], out_cull[8]; // components of the clip and cull distance arrays
    IrVar out_param[32][4];
    // Geometry pipelines (translate_ir_graphics.cpp): the ES's item or the geometry shader's input vertices'
    // items, the geometry shader's ring and its count of emitted vertices.
    IrArray geometry_lds;
    IrArray geometry_ring;
    IrVar geometry_emitted;
    IrVar out_target[8][4];
    IrVar out_depth;
    // Pixel shaders: the title address (low, high) and stride of what ti_direct_read reads.
    IrVar direct[3];

    IrBlock whole_entry; // Single-entry guest block backed by complete physical compute waves.
    IrVal thread_base; // Logical wave ordinal times simulated lanes (compute and mesh).
    IrVal entry_live_exec; // Pixel shader entry-time mask of non-helper lanes (before any discard).

    // --- value helpers -------------------------------------------------------------------------------
    // Short names for the IR builder calls the emitters make all the time. Integer ops take i32 (or i64)
    // values; shifts mask their amount to the width as HLSL shifts do (a constant amount folds).

    IrVal k(u32 v) { return ir_const_i32(m, v); }
    IrVal k64(u64 v) { return ir_const_i64(m, v); }
    IrVal kf(f32 v) {
        u32 bits;
        memcpy(&bits, &v, 4);
        return ir_const_f32(m, bits);
    }
    IrVal kbool(bool v) { return ir_const_bool(m, v); }

    IrVal add(IrVal a, IrVal b) { return ir_binop(m, IR_ADD, a, b); }
    IrVal sub(IrVal a, IrVal b) { return ir_binop(m, IR_SUB, a, b); }
    IrVal mul(IrVal a, IrVal b) { return ir_binop(m, IR_MUL, a, b); }
    IrVal udiv(IrVal a, IrVal b) { return ir_binop(m, IR_UDIV, a, b); }
    IrVal urem(IrVal a, IrVal b) { return ir_binop(m, IR_UREM, a, b); }
    IrVal band(IrVal a, IrVal b) { return ir_binop(m, IR_AND, a, b); }
    IrVal bor(IrVal a, IrVal b) { return ir_binop(m, IR_OR, a, b); }
    IrVal bxor(IrVal a, IrVal b) { return ir_binop(m, IR_XOR, a, b); }
    IrVal bnot(IrVal a) {
        return ir_binop(m, IR_XOR, a, ir_type(m, a) == IR_I64 ? k64(~0ull) : k(0xFFFFFFFFu));
    }
    IrVal shift_amount(IrVal a, IrVal n) {
        bool wide = ir_type(m, a) == IR_I64;
        if (wide && ir_type(m, n) != IR_I64)
            n = zext(n, IR_I64);
        return band(n, wide ? k64(63) : k(31));
    }
    IrVal shl(IrVal a, IrVal n) { return ir_binop(m, IR_SHL, a, shift_amount(a, n)); }
    IrVal lshr(IrVal a, IrVal n) { return ir_binop(m, IR_LSHR, a, shift_amount(a, n)); }
    IrVal ashr(IrVal a, IrVal n) { return ir_binop(m, IR_ASHR, a, shift_amount(a, n)); }
    // By a number (IrVal is a u32 too: these have their own names so that a number is never taken for a
    // value).
    IrVal shli(IrVal a, u32 n) { return shl(a, k(n)); }
    IrVal lshri(IrVal a, u32 n) { return lshr(a, k(n)); }
    IrVal ashri(IrVal a, u32 n) { return ashr(a, k(n)); }

    IrVal icmp(IrPred p, IrVal a, IrVal b) { return ir_icmp(m, p, a, b); }
    IrVal eq(IrVal a, IrVal b) { return ir_icmp(m, IR_ICMP_EQ, a, b); }
    IrVal ne(IrVal a, IrVal b) { return ir_icmp(m, IR_ICMP_NE, a, b); }
    IrVal fcmp(IrPred p, IrVal a, IrVal b) { return ir_fcmp(m, p, a, b); }
    // Conditions (i1): the IR folds negation into compares and selects.
    IrVal lnot(IrVal c) { return ir_icmp(m, IR_ICMP_EQ, c, kbool(false)); }
    IrVal land(IrVal a, IrVal b) { return ir_binop(m, IR_AND, a, b); }
    IrVal lor(IrVal a, IrVal b) { return ir_binop(m, IR_OR, a, b); }
    IrVal sel(IrVal c, IrVal a, IrVal b) { return ir_select(m, c, a, b); }
    IrVal mask_of(IrVal c) { return sel(c, k(0xFFFFFFFFu), k(0)); } // a condition as a broadcast mask
    IrVal nonzero(IrVal v) { return ne(v, ir_type(m, v) == IR_I64 ? k64(0) : k(0)); }

    IrVal zext(IrVal v, IrType to) { return ir_cast(m, IR_ZEXT, to, v); }
    IrVal sext(IrVal v, IrType to) { return ir_cast(m, IR_SEXT, to, v); }
    IrVal trunc(IrVal v) { return ir_cast(m, IR_TRUNC, IR_I32, v); } // i64 to i32
    IrVal bool32(IrVal c) { return zext(c, IR_I32); }                // false/true as 0/1
    IrVal as_f(IrVal v) { return ir_cast(m, IR_BITCAST, IR_F32, v); }
    IrVal as_u(IrVal v) { return ir_cast(m, IR_BITCAST, IR_I32, v); }
    // 64-bit values from and to dword pairs.
    IrVal wide(IrVal lo, IrVal hi) {
        return bor(zext(lo, IR_I64), ir_binop(m, IR_SHL, zext(hi, IR_I64), k64(32)));
    }
    IrVal hi32(IrVal v) { return trunc(ir_binop(m, IR_LSHR, v, k64(32))); }

    IrVal fadd(IrVal a, IrVal b) { return ir_binop(m, IR_FADD, a, b); }
    IrVal fsub(IrVal a, IrVal b) { return ir_binop(m, IR_FSUB, a, b); }
    IrVal fmul(IrVal a, IrVal b) { return ir_binop(m, IR_FMUL, a, b); }
    IrVal fdiv(IrVal a, IrVal b) { return ir_binop(m, IR_FDIV, a, b); }
    IrVal fneg(IrVal a) { return fsub(kf(-0.0f), a); } // LLVM 3.7 negates as -0.0 - x (as DXC does)

    IrVal dx(DxilOpcode op, IrType overload, IrVal a) { return ir_dxop(m, op, overload, &a, 1); }
    IrVal dx(DxilOpcode op, IrType overload, IrVal a, IrVal b) {
        IrVal args[2] = {a, b};
        return ir_dxop(m, op, overload, args, 2);
    }
    IrVal dx(DxilOpcode op, IrType overload, IrVal a, IrVal b, IrVal c) {
        IrVal args[3] = {a, b, c};
        return ir_dxop(m, op, overload, args, 3);
    }
    // HLSL intrinsics as DXC lowers them.
    IrVal fmin(IrVal a, IrVal b) { return dx(DXOP_FMin, IR_F32, a, b); }
    IrVal fmax(IrVal a, IrVal b) { return dx(DXOP_FMax, IR_F32, a, b); }
    IrVal fmad(IrVal a, IrVal b, IrVal c) { return dx(DXOP_FMad, IR_F32, a, b, c); } // HLSL mad()
    IrVal fabs(IrVal a) { return dx(DXOP_FAbs, IR_F32, a); }
    IrVal saturate(IrVal a) { return dx(DXOP_Saturate, IR_F32, a); }
    IrVal funary(DxilOpcode op, IrVal a) { return dx(op, IR_F32, a); } // Frc, Round_*, Exp, Log, Sqrt, ...
    IrVal imin(IrVal a, IrVal b) { return dx(DXOP_IMin, ir_type(m, a), a, b); }
    IrVal imax(IrVal a, IrVal b) { return dx(DXOP_IMax, ir_type(m, a), a, b); }
    IrVal umin(IrVal a, IrVal b) { return dx(DXOP_UMin, ir_type(m, a), a, b); }
    IrVal umax(IrVal a, IrVal b) { return dx(DXOP_UMax, ir_type(m, a), a, b); }
    IrVal f32tof16(IrVal f) { return dx(DXOP_LegacyF32ToF16, IR_VOID, f); }       // i32, high half clear
    IrVal f16tof32(IrVal bits) { return dx(DXOP_LegacyF16ToF32, IR_VOID, bits); } // the low half's value
    // Single-store typed-buffer region only. SSA holds the executed arm's exact original
    // dirty mark operands; the mark is emitted at the immediately following switch join.
    IrVar* single_store_eager_tail;

};

// --- driver (translate_ir.cpp) -----------------------------------------------------------------------

// One instruction (both halves are the caller's business: see emit_lanes). Dispatches by encoding.
bool ti_emit_instruction(IrTranslator& x, const RdnaInst& in);
// Lifted ray queries (translate_ir_rt.cpp). ti_rt_redirect: before block order is decided, each lifted
// region's header jumps straight to its exit (the rest of the region is left out), but for fed regions,
// which keep their code (x.rt_feeds). ti_rt_prologue: the
// desktop ray query objects. ti_rt_lifted_header: whether a program block is a lifted region's header (and
// which query); ti_rt_emit emits the query there, instead of the block, or a fed region's feeder, before it.
void ti_rt_redirect(IrTranslator& x);
void ti_rt_prologue(IrTranslator& x);
bool ti_rt_lifted_header(const IrTranslator& x, u32 block, u32* query);
void ti_rt_emit(IrTranslator& x, u32 query);
// Fed regions: their loop walks two nodes per candidate of the desktop query; ti_rt_cap_feeds gives their
// headers the compute cap whatever the stage, after the block order is decided (the feeder also tells by the
// loop's counter when it is entered). ti_rt_fed_intersection: emits a fed region's intersection (the fed
// results); false for other instructions.
void ti_rt_cap_feeds(IrTranslator& x);
bool ti_rt_fed_intersection(IrTranslator& x, const RdnaInst& in);

// `f` as a 16-bit float in the low bits, rounded on the bits toward zero (`rtz`) or to nearest even. The
// host's own conversion (LegacyF32ToF16) may round as it likes, and drivers round toward zero; the console
// rounds 16-bit results as MODE says. f32 denormals read as zero, an overflow is infinity to nearest (the
// largest half toward zero), a NaN keeps the top of its payload, quieted.
IrVal ti_f16_bits(IrTranslator& x, IrVal f, bool rtz);
// A 16-bit float result from f32 `f` (the exact result of halves, or a value narrowed), rounded as MODE says
// at this point of the program (round16).
IrVal ti_f16_narrow(IrTranslator& x, IrVal f);
// Float to integer as the console converts: NaN 0, saturating, rounding toward zero (translate_ir_alu.cpp).
IrVal ti_f32_to_u32(IrTranslator& x, IrVal v);
IrVal ti_f32_to_i32(IrTranslator& x, IrVal v);
// MODE written: `value` (bits at `offset`, `size` of them) of hardware register `id`.
void ti_set_mode(IrTranslator& x, u32 id, u32 offset, u32 size, IrVal value);
// Program instruction `i` with all the bookkeeping around it (lane analysis, halves, tags after it), as
// a block emits it.
void ti_emit_one(IrTranslator& x, u32 i);
// buffer_gl0_inv, buffer_gl1_inv, s_dcache_inv and s_gl1_inv (the instruction being emitted): what the wave
// reads after them may be what other waves wrote, so a fence on unordered access memory where the program
// writes any (x.uav_fence).
// Orders the program's LDS writes so far before its next LDS read, as within a console wave (see
// IrTranslator::lds_written).
void ti_emit_lds_fence(IrTranslator& x);
// Whether `in` reads and writes LDS as emit_lds sees it (GDS and the wave operations of DS encoding touch
// none of the program's LDS).
void ti_lds_effect(const RdnaInst& in, bool* reads, bool* writes);
void ti_emit_cache_invalidation(IrTranslator& x);

// --- operands (translate_ir.cpp) ---------------------------------------------------------------------

// The IR counterparts of src_u32, mask_operand and friends (translate_internal.h): same arguments, same
// decisions, values instead of text. Values are i32 unless said otherwise.

IrVal ti_sgpr(IrTranslator& x, u32 reg); // as held (a mask stays a mask)
IrVal ti_vgpr(IrTranslator& x, u32 reg); // the half being emitted
IrVal ti_vgpr_half(IrTranslator& x, u32 reg, u32 half);
IrVal ti_spill(IrTranslator& x, u32 slot, u32 lane); // a spill lane's variable
// A register read as a value (register_data): loaded descriptor dwords read the descriptor shadow.
IrVal ti_register_data(IrTranslator& x, Tag tag, IrVal raw, bool vector);
IrVal ti_sgpr_data(IrTranslator& x, u32 reg); // masks read as their bits
IrVal ti_vgpr_data(IrTranslator& x, u32 reg);
IrVal ti_src_u32(IrTranslator& x, const RdnaInst& in, u32 i, OperandType type = TYPE_32, u32 part = 0);
IrVal ti_src_f32(IrTranslator& x, const RdnaInst& in, u32 i); // f32, with abs/neg
IrVal ti_raw_operand(IrTranslator& x, const RdnaInst& in, u32 i, u32 part);
IrVal ti_mask_operand(IrTranslator& x, const RdnaInst& in, u32 i, u32 part);
IrVal ti_mask_half(IrTranslator& x, const RdnaInst& in, u32 i, u32 src_part, u32 dst_part);
IrVal ti_mask_operand64(IrTranslator& x, const RdnaInst& in, u32 i);
// A float result (f32) with the instruction's output modifier and clamp, as i32 bits.
IrVal ti_float_result(IrTranslator& x, const RdnaInst& in, IrVal value);
// The EXEC test (i1) of the half being emitted.
IrVal ti_exec_cond(IrTranslator& x);

// --- masks (translate_ir.cpp) ------------------------------------------------------------------------

IrVal ti_mask_bits(IrTranslator& x, IrVal mask, u32 part = 0); // a broadcast mask as 32 bits (.x or .y)
IrVal ti_wave_any(IrTranslator& x, IrVal cond);                // WaveAnyTrue of an i1
IrVal ti_ballot_for(IrTranslator& x, IrVal cond);      // active-lane ballot bits of an i1, part-selected
IrVal ti_first_in_ballot(IrTranslator& x, IrVal bits); // this lane holds the ballot's first set bit
IrVal ti_first_active_lane(IrTranslator& x,
                           IrVal cond); // first active lane of a per-lane predicate (one per wave)
// WaveReadLaneAt(value, lane) (i32): reused for the same value and lane in a block, and a constant read
// from any lane is itself. Lane reads run in every lane of the desktop wave: a lane may only be read while
// it takes part (keep them out of guards).
IrVal ti_read_lane(IrTranslator& x, IrVal value, IrVal lane);
// Uniform-lane read (v_readfirstlane, v_readlane, ds_append/ds_consume): uses WaveReadLaneAt when `lane` is
// constant, and WaveActiveBitOr(lane_idx == lane ? value : 0) when `lane` is dynamic under exact lanes.
IrVal ti_read_uniform_lane(IrTranslator& x, IrVal value, IrVal lane);
IrVal ti_lane_mask(IrTranslator& x, IrVal bits); // bits as a broadcast mask (this lane's bit); folds
// `lo` in lanes 0..31 of a 64-lane wave, `hi` in the others (a lane mask's dword for the lane).
IrVal ti_lane_half(IrTranslator& x, IrVal lo, IrVal hi);
IrVal ti_mask_nonzero(IrTranslator& x, u32 reg); // i1: any lane of the mask (pair) set, in scalar code
bool ti_sgpr_is_mask(IrTranslator& x, u32 reg);  // sgpr_is_mask

// --- writes (translate_ir.cpp) -----------------------------------------------------------------------

// A vector destination (write_vgpr): EXEC-selected, or whole where the lane analysis allows, honoring
// SDWA destination selects and DPP lane enables; plain inside a guard.
void ti_write_vgpr(IrTranslator& x, const RdnaInst& in, u32 reg, IrVal value);
// Commits any pending lazy EXEC-masked VGPR writes into vgpr_var.
void ti_flush_lazy_vgpr(IrTranslator& x, u32 r, u32 h);
void ti_flush_lazy_vgprs(IrTranslator& x);
// A scalar destination dword (write_sgpr); writes to null are dropped, data written to EXEC under
// t.exec_bits becomes the mask form.
void ti_write_sgpr(IrTranslator& x, const RdnaOperand& dst, u32 part, IrVal value);
// Writes a full 64-lane mask value to both halves of a scalar register pair (native wave64).
void ti_write_mask64(IrTranslator& x, const RdnaOperand& dst, IrVal value);
// Whether SCC is read before it is written again after the instruction being emitted. Wave operations
// for an SCC result must only be built when it is (they are never removed).
bool ti_scc_needed(const IrTranslator& x);
void ti_set_scc(IrTranslator& x, IrVal cond); // an i1; dropped where SCC is dead
IrVal ti_scc(IrTranslator& x);                // i1

// --- guards (translate_ir.cpp) -----------------------------------------------------------------------

// A region only the lanes where `cond` holds run: side effects, and values that may not be computed in the
// other lanes. Vector writes inside are plain (the join keeps the old values elsewhere), so the `cond` of a
// guard around them must include the EXEC test (ti_exec_cond) of the half being emitted. Masks can't be read
// as bits nor tested for any lane inside (only the guarded lanes would take part: ti_mask_bits and
// ti_wave_any fail there); read them before the guard. Not nested. The current block changes: emitters keep
// no block of their own across a guard.

void ti_begin_guard(IrTranslator& x, IrVal cond);
void ti_end_guard(IrTranslator& x);

// --- resources (translate_ir.cpp) --------------------------------------------------------------------

// User data dword `slot` (the user SGPR image's dword, b0 space100).
IrVal ti_user_data(IrTranslator& x, u32 slot);
// The draw's sample mask for the pixel at integer position (`px`, `py`), from its 2x2 quad's masks
// (ShaderInfo::ps_quad_mask): 16 bits, one per sample.
IrVal ti_quad_sample_mask(IrTranslator& x, IrVal px, IrVal py);
// The descriptor shadow's dword at console heap byte address `address` (shadow_at is applied here).
IrVal ti_shadow_dword(IrTranslator& x, IrVal address);
// The descriptor shadow at shadow byte offset `offset` (no shadow_at): for the kind dword of a record.
IrVal ti_shadow_raw(IrTranslator& x, IrVal offset);
IrVal ti_shadow_raw_load(IrTranslator& x, IrVal offset, u32 mask);
// shadow_at: the shadow byte offset of the dword at console heap byte address `address`, addresses from the
// slot SHADER_HEAP_NULL_SLOT on reading its (zero) record.
IrVal ti_shadow_at(IrTranslator& x, IrVal address);
// The resource heap slot of the descriptor at console heap byte address `address`: address / 32, bounded to
// SHADER_HEAP_NULL_SLOT (see translate.h). Plain arithmetic, so that equal addresses give one value.
IrVal ti_heap_slot(IrTranslator& x, IrVal address);
// The shadow's dwords from console heap byte address `address` on (mask: a bit per dword, which must stay
// in one slot's descriptor): a ResRet.i32, as ti_raw_load.
IrVal ti_shadow_load(IrTranslator& x, IrVal address, u32 mask);
// The raw view of root descriptor parameter `parameter` (a ByteAddressBuffer, or an RW one for root
// UAVs); records the use.
IrVal ti_root_handle(IrTranslator& x, u32 parameter);
// The host-filled address directory (see translate.h): raw ResRet.i32 at a byte offset, a single
// dword, and the miss record's handle.
IrVal ti_directory_raw(IrTranslator& x, IrVal offset, u32 mask);
IrVal ti_directory_dword(IrTranslator& x, IrVal offset);
IrVal ti_directory_misses(IrTranslator& x);
// `dwords` dwords at title GPU address (lo, hi) through the directory, into `out`; `record` (i1): whether the
// lane's read counts (notes a page the directory lacks). Opens guards of its own: call outside one.
// translate_ir_memory.cpp
void ti_directory_load(IrTranslator& x, IrVal lo, IrVal hi, u32 dwords, IrVal record, IrVal* out);
// Flushes deferred directory-miss records (if any directory miss was recorded) before exit or discard.
// When `clear_after` is true, clears the deferred variables after flushing so a subsequent exit block
// does not emit a duplicate flush on the same lane.
void ti_flush_directory_miss(IrTranslator& x, IrVal extra_cond, bool clear_after = false);
// A view in the resource heap at slot `index` with the shape `shape` (its class, kind and formats; the
// binding fields are unused; `offset` slots on: SHADER_READ_VIEW_OFFSET for a buffer's read-only view), or a
// sampler in the sampler heap.
IrVal ti_heap_handle(IrTranslator& x, IrVal index, const DxilResource& shape, bool nonuniform,
                     u32 offset = 0);
IrVal ti_heap_sampler(IrTranslator& x, IrVal index, bool comparison, bool nonuniform);
// Inline sampler `index` (s<index> space103); records the use.
IrVal ti_inline_sampler(IrTranslator& x, u32 index, bool comparison);
// rawBufferLoad.i32 of `mask` components (bit per dword) at byte `offset`: a ResRet.i32, read with
// ir_extract (one load, then its components).
IrVal ti_raw_load(IrTranslator& x, IrVal handle, IrVal offset, u32 mask);
// rawBufferStore.i32 of values[i] for each bit i of `mask` (the others are not read) at byte `offset`. A
// side effect: under a guard where EXEC applies.
void ti_raw_store(IrTranslator& x, IrVal handle, IrVal offset, const IrVal values[4], u32 mask);

// --- instruction families ----------------------------------------------------------------------------

bool ti_emit_alu(IrTranslator& x, const RdnaInst& in);    // translate_ir_alu.cpp
bool ti_emit_memory(IrTranslator& x, const RdnaInst& in); // translate_ir_memory.cpp
// The dword at m0 of the parameter memory a pixel shader filled (see emit_direct_load).
IrVal ti_direct_read(IrTranslator& x);
// Reads through a heap descriptor whose view the shadow's kind decides (VIEW_BY_SHADOW) branch on the
// kind. Where program instruction `first` is one, this emits it and the reads through the same descriptor
// right after it (up to `block_end`) under one such branch, each arm reading through its view, and sets
// *next past them; false (nothing emitted) for any other instruction. translate_ir_memory.cpp
bool ti_emit_view_region(IrTranslator& x, u32 first, u32 block_end, u32 block_first, u8* emitted, u32* next);
// A run of image loads, stores and gathers through one heap descriptor, from instruction `first` (of a
// block ending at `block_end`), under one branch on the type of value its view holds (see
// SHADER_SHADOW_ELEMENT_SHIFT): false (nothing emitted) if `first` doesn't start one; else `*next` is the
// instruction after the run.
bool ti_emit_element_region(IrTranslator& x, u32 first, u32 block_end, u32 block_first, u8* emitted, u32* next);
// Heap slot of a formatted lookup eligible for a flat read frontier, or IR_NONE.
IrVal ti_lookup_slot(IrTranslator& x, const RdnaInst& in);
// What the memory instructions need from the prologue (called at its end): the constant data in the code
// that loads read at run-time offsets, as local arrays. Leaves t.tags undefined. translate_ir_memory.cpp
void ti_memory_prologue(IrTranslator& x);
// --- vertex and pixel shaders (translate_ir_graphics.cpp) ---------------------------------------------
//
// The HLSL front end's stage inputs and outputs (write_declarations, write_attribute_declarations, the
// exports) as DXIL signatures, laid out as DXC lays out what the HLSL declares: desktop stages link by
// register as well as by semantic, so a stage translated here must link with one DXC compiled.

// After translate_prepare: what the program reads (pixel shader attributes, vertex elements) and the input
// signature. False with the reason.
bool ti_graphics_prepare(IrTranslator& x);
// The prologue's part for graphics stages: system value registers, EXEC, the output variables.
void ti_graphics_prologue(IrTranslator& x);
// Instructions only graphics stages have. ti_emit_export takes every stage's exports (mesh shaders'
// go to ti_mesh_export; compute programs fail as in the HLSL).
bool ti_emit_interpolation(IrTranslator& x, const RdnaInst& in);
bool ti_emit_export(IrTranslator& x, const RdnaInst& in);
bool ti_emit_vertex_fetch(IrTranslator& x, const RdnaInst& in, u32 slot); // a load through a VB descriptor
bool ti_emit_fetch_subroutine(IrTranslator& x, const RdnaInst& in);       // s_swappc_b64 in vertex shaders
// The program's end (the exit block, current): the outputs stored.
void ti_graphics_exit(IrTranslator& x);
// After emission: the checks the HLSL front end makes there and the output signature. False with the reason.
bool ti_graphics_finish(IrTranslator& x);
// After ir_optimize: the signatures' usage masks and the description's stage fields; false with the reason
// for what the stage can't run.
bool ti_graphics_describe(IrTranslator& x, DxilShaderDesc& s);
// Geometry pipelines: the local array the ES's and the geometry shader's next LDS access is on, and the
// geometry shader's messages (emit, cut, done; false with the reason).
void ti_geometry_lds(IrTranslator& x, bool writes);
bool ti_geometry_message(IrTranslator& x, const RdnaInst& in);

// Mesh shaders (translate_ir_mesh.cpp), in the order the driver calls them:
// - ti_mesh_outputs, before building: the vertex outputs the exports of the reached blocks declare (as the
//   HLSL front end declares them), in desc->outputs where DXC places that declaration;
// - ti_mesh_start, first in the prologue: SetMeshOutputCounts with the most outputs, and on devices that may
//   launch mesh waves of another size, groups whose waves aren't 32 lanes output degenerate primitives and
//   end (the prologue goes on in a new block);
// - ti_mesh_registers, once the console threads are numbered (x.thread): degenerate primitives, the SGPRs
//   (user data from s16 at slot 8, s3 = wave_index << 24) and x.mesh_vertex;
// - ti_mesh_export for each export (ti_emit_export sends mesh exports there);
// - ti_mesh_check after building (check_mesh_program and the distance arrays), ti_mesh_finish after
//   ir_optimize (the components the stores left write, the mesh fields of desc->desc).
void ti_mesh_outputs(IrTranslator& x);
void ti_mesh_start(IrTranslator& x);
void ti_mesh_registers(IrTranslator& x, IrVal wave_index);
bool ti_mesh_export(IrTranslator& x, const RdnaInst& in);
bool ti_mesh_check(IrTranslator& x);
void ti_mesh_finish(IrTranslator& x);
// DS instructions that work across lanes, not on the group's memory (ds_bpermute_b32, ds_append,
// ds_consume; ds_permute_b32 and ds_swizzle_b32 fail as in the HLSL): translate_ir_wave.cpp. The driver
// sends them there before ti_emit_memory, which never sees them.
bool ti_is_wave_ds(RdnaOp op);
bool ti_emit_wave_ds(IrTranslator& x, const RdnaInst& in);
