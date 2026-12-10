// Console shader translation to the IR: memory instructions (scalar and buffer loads, images, LDS, global
// memory), mirroring translate_memory.cpp decision for decision (the decisions themselves are shared, see
// translate_internal.h) with the resource helpers of translate_ir_internal.h.
//
// What differs from the HLSL is only how the same thing is said:
// - One load per access: a raw load of up to four dwords, a typed load, a sample is one dx.op call whose
//   components are extracted, never a call per component.
// - Side effects (stores, atomics) and reads that may fault (root descriptors aren't bounds-checked) run
//   under a guard on EXEC; bounds-checked reads (heap views, the descriptor shadow, LDS) and sampling run
//   in every lane, their results written under EXEC, as the HLSL does.
// - Reads through a descriptor whose view the shadow's kind decides (formatted buffer loads, image reads)
//   branch on the kind, as the HLSL does; ti_emit_view_region puts a run of them through one descriptor
//   under one branch.
// - Image loads, stores and gathers through a heap descriptor branch on the type of value the slot's view
//   holds (float or integer, see SHADER_SHADOW_ELEMENT_SHIFT), as the HLSL does; ti_emit_element_region
//   puts a run of them through one descriptor under one branch.

#include <string.h>

#include "shader/translate_ir_internal.h"

static Tag sgpr_tag(const Translator& t, u32 reg) {
    return t.tags.sgpr[reg & 127];
}

static u32 dword_mask(u32 dwords) {
    return (1u << dwords) - 1;
}

static IrVal undef_i(IrTranslator& x) {
    return ir_undef(x.m, IR_I32);
}

static IrVal undef_f(IrTranslator& x) {
    return ir_undef(x.m, IR_F32);
}

static IrVal soffset(IrTranslator& x, const RdnaInst& in, u32 i) {
    const RdnaOperand& o = in.src[i];
    if (o.kind == OPND_SPECIAL && o.reg == SRC_NULL)
        return x.k(0);
    return ti_src_u32(x, in, i);
}

static IrVal sitofp(IrTranslator& x, IrVal v) {
    return ir_cast(x.m, IR_SITOFP, IR_F32, v);
}

static IrVal uitofp(IrTranslator& x, IrVal v) {
    return ir_cast(x.m, IR_UITOFP, IR_F32, v);
}

// UNORM code `c` of `w` bits (1-16) as the hardware decodes it: c / (2^w - 1) rounded to the nearest float.
// A division isn't exact in DXIL (2.5 ulp), and titles turn such values back into integers (x * 255): a
// result just below the exact quotient truncates to the integer below. The quotient's binary fraction is
// c's bits repeated, so they are laid out to 64 places, normalized and rounded to 24 bits, never a tie: the
// bits past any point repeat c, which has a set bit. c = 2^w - 1 comes out as 1.0 by the same steps.
static IrVal exact_unorm(IrTranslator& x, IrVal c, u32 w) {
    IrVal c64 = x.zext(c, IR_I64);
    IrVal bits = x.k64(0);
    for (s32 at = 64 - (s32)w; at > -(s32)w; at -= (s32)w)
        bits = x.bor(bits, at >= 0 ? ir_binop(x.m, IR_SHL, c64, x.k64((u64)at))
                                   : ir_binop(x.m, IR_LSHR, c64, x.k64((u64)-at)));
    // Leading zeros of c within its w bits (FirstbitHi counts them from bit 31).
    IrVal lz = x.sub(x.dx(DXOP_FirstbitHi, IR_I32, c), x.k(32 - w));
    IrVal top = x.shl(bits, lz);
    IrVal q = x.add(x.trunc(ir_binop(x.m, IR_LSHR, top, x.k64(40))),
                    x.trunc(x.band(ir_binop(x.m, IR_LSHR, top, x.k64(39)), x.k64(1))));
    // q (at most 2^24, exact as a float) times 2^-(24 + lz): an exact scaling.
    IrVal scale = x.as_f(x.shli(x.sub(x.k(127 - 24), lz), 23));
    return x.sel(x.eq(c, x.k(0)), x.kf(0.0f), x.fmul(uitofp(x, q), scale));
}

// SNORM code `c` (sign-extended) of `w` bits (2-17) as the hardware decodes it: c / (2^(w-1) - 1) rounded to
// the nearest float, the most negative code -1.0 like the one above it.
static IrVal exact_snorm(IrTranslator& x, IrVal c, u32 w) {
    IrVal negative = x.icmp(IR_ICMP_SLT, c, x.k(0));
    IrVal magnitude = x.sel(negative, x.sub(x.k(0), c), c);
    u32 most = (1u << (w - 1)) - 1u;
    IrVal clamped = x.sel(x.icmp(IR_ICMP_UGT, magnitude, x.k(most)), x.k(most), magnitude);
    IrVal v = exact_unorm(x, clamped, w - 1);
    return x.sel(negative, x.fneg(v), v);
}

static IrVal fptoui(IrTranslator& x, IrVal v) {
    return ir_cast(x.m, IR_FPTOUI, IR_I32, v);
}

// The HLSL preamble's f32_to_u32 / f32_to_i32 (as translate_ir_alu.cpp builds them): NaN 0, saturating,
// rounding toward zero.
static IrVal f32_to_u32(IrTranslator& x, IrVal v) {
    return x.sel(
        x.fcmp(IR_FCMP_UNE, v, v), x.k(0),
        x.sel(x.fcmp(IR_FCMP_OGE, v, x.kf(4294967040.0f)), x.k(0xFFFFFFFFu),
              x.sel(x.fcmp(IR_FCMP_OLE, v, x.kf(0.0f)), x.k(0), ir_cast(x.m, IR_FPTOUI, IR_I32, v))));
}

static IrVal f32_to_i32(IrTranslator& x, IrVal v) {
    return x.sel(x.fcmp(IR_FCMP_UNE, v, v), x.k(0),
                 x.sel(x.fcmp(IR_FCMP_OGE, v, x.kf(2147483520.0f)), x.k(0x7FFFFFFFu),
                       x.sel(x.fcmp(IR_FCMP_OLE, v, x.kf(-2147483648.0f)), x.k(0x80000000u),
                             ir_cast(x.m, IR_FPTOSI, IR_I32, v))));
}

// Loaded components (a ResRet's first `n`) into the vector registers from `first` on, under EXEC.
static void write_loaded(IrTranslator& x, const RdnaInst& in, u32 first, IrVal ret, u32 n) {
    for (u32 i = 0; i < n; i++)
        ti_write_vgpr(x, in, first + i, ir_extract(x.m, ret, i));
}

// The guard on EXEC around side effects and reads that may fault: none where every lane is known to run
// (EXEC as at the start), whose writes fold to plain ones anyway. Returns whether one was opened.
static bool begin_exec_guard(IrTranslator& x) {
    IrVal cond = ti_exec_cond(x);
    u64 all;
    if (ir_const_value(x.m, cond, &all) && all)
        return false;
    ti_begin_guard(x, cond);
    return true;
}

static void end_exec_guard(IrTranslator& x, bool opened) {
    if (opened)
        ti_end_guard(x);
}

// --- resources ---------------------------------------------------------------------------------------

static DxilResource view_shape(bool read_write, DxilResourceKind kind, DxilComponentType type, u8 count) {
    DxilResource r = {};
    r.resource_class = read_write ? DXIL_CLASS_UAV : DXIL_CLASS_SRV;
    r.kind = kind;
    r.component_type = type;
    r.component_count = count;
    return r;
}

static DxilResource raw_shape(bool read_write) {
    return view_shape(read_write, DXIL_KIND_RAW_BUFFER, DXIL_COMP_INVALID, 0);
}

// The desktop view of the heap descriptor in `reg` (translated code holds its heap byte address; its slot
// is bounded, see ti_heap_slot). Descriptors are in scalar registers: uniform indices.
static IrVal heap_view(IrTranslator& x, u32 reg, const DxilResource& shape) {
    IrVal slot = ti_heap_slot(x, ti_sgpr(x, reg));
    if (x.view_cond != IR_NONE)
        slot = x.sel(x.view_cond, slot, x.k(SHADER_HEAP_NULL_SLOT));
    return ti_heap_handle(x, slot, shape, false);
}

// The shadow's kind dword of the slot of the loaded descriptor in `reg`: the desktop view's kind and bias. A
// uniform read, invariant (one per descriptor where its uses are dominated). Found from the slot's index,
// which the descriptor's handle takes too (the same value, numbered once).
static IrVal shadow_kind_dword(IrTranslator& x, u32 reg) {
    IrVal slot = ti_heap_slot(x, ti_sgpr(x, reg));
    return ti_shadow_raw(x,
                         x.add(x.mul(slot, x.k(SHADER_SHADOW_RECORD_BYTES)), x.k(SHADER_SHADOW_KIND_OFFSET)));
}

// The type of value the desktop view in the slot of the loaded descriptor in `reg` holds (ShadowElement),
// from the shadow's kind dword.
static IrVal shadow_element(IrTranslator& x, u32 reg) {
    return x.band(x.lshri(shadow_kind_dword(x, reg), SHADER_SHADOW_ELEMENT_SHIFT),
                  x.k(SHADER_SHADOW_ELEMENT_MASK));
}

// A byte offset into the console range of the heap buffer descriptor in `reg` as an offset into its desktop
// view: a raw view starts at the descriptor's base rounded down to 16 bytes, so the view's bias, which the
// shadow records with its kind (SHADER_SHADOW_BIAS_SHIFT; 0 for typed views), is added. Offsets clamp first
// (SHADER_RAW_VIEW_OFFSET_LIMIT), so that negative ones stay out of bounds instead of reaching the bias
// bytes.
static IrVal view_offset(IrTranslator& x, u32 reg, IrVal offset) {
    IrVal bias =
        x.band(x.lshri(shadow_kind_dword(x, reg), SHADER_SHADOW_BIAS_SHIFT), x.k(SHADER_RAW_VIEW_BIAS_MASK));
    // Constant offsets (most scalar loads) clamp here: nothing folds the min of constants later.
    u64 k = 0;
    IrVal clamped = ir_const_value(x.m, offset, &k)
                        ? x.k(k < SHADER_RAW_VIEW_OFFSET_LIMIT ? (u32)k : SHADER_RAW_VIEW_OFFSET_LIMIT)
                        : x.umin(offset, x.k(SHADER_RAW_VIEW_OFFSET_LIMIT));
    return x.add(clamped, bias);
}

// Before a store or atomic (at code offset `site`) through the heap buffer descriptor in `reg`: where the
// slot's shadow record says the host registered the view's memory for GPU reads only
// (SHADER_SHADOW_READ_ONLY) and a lane runs the instruction, the wave's first such lane notes the program
// in its miss record entry (SHADER_WRITE_MISS_OFFSET). A uniform branch on a value the access mostly reads
// anyway (the bias shares the dword); the noting itself only runs where the host's registration is wrong.
static void note_read_only_store(IrTranslator& x, u32 reg, u32 site) {
    IrVal read_only = x.ne(x.band(shadow_kind_dword(x, reg), x.k(SHADER_SHADOW_READ_ONLY)), x.k(0));
    IrVal slot = ti_heap_slot(x, ti_sgpr(x, reg));
    ti_begin_guard(x, x.land(read_only, ti_exec_cond(x)));
    IrBlock first = ir_block(x.m), join = ir_block(x.m);
    ir_cbr(x.m, ir_dxop(x.m, DXOP_WaveIsFirstLane, IR_VOID, nullptr, 0), first, join);
    ir_seal(x.m, first);
    ir_set_block(x.m, first);
    IrVal handle = ti_directory_misses(x);
    IrVal undef = undef_i(x);
    u32 entry = write_miss_entry(x.t), tag = x.t.code_tag;
    IrVal claim[6] = {handle, x.k(entry), undef, undef, x.k(0), x.k(tag)};
    IrVal owner = ir_dxop(x.m, DXOP_AtomicCompareExchange, IR_I32, claim, 6);
    // Another program's entry: the compare value ~0 never matches (slots and offsets are smaller), and adding
    // 0 changes nothing, so no branch is needed.
    IrVal mine = x.lor(x.eq(owner, x.k(0)), x.eq(owner, x.k(tag)));
    IrVal empty = x.sel(mine, x.k(0), x.k(0xFFFFFFFFu));
    IrVal first_slot[6] = {handle, x.k(entry + 4), undef, undef, empty, x.add(slot, x.k(1))};
    ir_dxop(x.m, DXOP_AtomicCompareExchange, IR_I32, first_slot, 6);
    IrVal count[6] = {handle, x.k(DX_ATOMIC_ADD), x.k(entry + 8), undef, undef, x.sel(mine, x.k(1), x.k(0))};
    ir_dxop(x.m, DXOP_AtomicBinOp, IR_I32, count, 6);
    IrVal first_site[6] = {handle, x.k(entry + 12), undef, undef, empty, x.k(site + 1)};
    ir_dxop(x.m, DXOP_AtomicCompareExchange, IR_I32, first_site, 6);
    ir_br(x.m, join);
    ir_seal(x.m, join);
    ir_set_block(x.m, join);
    ti_end_guard(x);
}

// Every cube view is a cube array on desktop (see k_texture_types in translate_memory.cpp); read-write views
// by dimension: a cube's is an array of its faces, multisampled images have none.
static const DxilResourceKind k_texture_kinds[8] = {
    DXIL_KIND_TEXTURE1D,      DXIL_KIND_TEXTURE2D,      DXIL_KIND_TEXTURE3D,   DXIL_KIND_TEXTURECUBEARRAY,
    DXIL_KIND_TEXTURE1DARRAY, DXIL_KIND_TEXTURE2DARRAY, DXIL_KIND_TEXTURE2DMS, DXIL_KIND_TEXTURE2DMSARRAY};
static const DxilResourceKind k_rw_texture_kinds[8] = {
    DXIL_KIND_TEXTURE1D,      DXIL_KIND_TEXTURE2D,      DXIL_KIND_TEXTURE3D, DXIL_KIND_TEXTURE2DARRAY,
    DXIL_KIND_TEXTURE1DARRAY, DXIL_KIND_TEXTURE2DARRAY, DXIL_KIND_INVALID,   DXIL_KIND_INVALID};

static bool has_rw_view(u32 dim) {
    return k_rw_texture_kinds[dim & 7] != DXIL_KIND_INVALID;
}

// --- view kinds --------------------------------------------------------------------------------------

// The condition (uniform) that the slot of the loaded descriptor in `reg` holds an unordered access view,
// from the kind the shadow records after the slot's descriptor.
static IrVal shadow_kind_is_uav(IrTranslator& x, u32 reg) {
    IrVal kind = x.band(shadow_kind_dword(x, reg), x.k(SHADER_SHADOW_KIND_MASK));
    return x.eq(kind, x.k(SHADOW_VIEW_UAV));
}

// shadow_kind_is_uav for a view region in program block `block`, computed once per descriptor value there.
// Within a program block the IR blocks that view regions and guards add are diamonds, so each region
// starts in a block every earlier region's start dominates: an earlier condition is still valid. (ir_optimize
// would merge the shadow reads too, as they are invariant, but this saves building them.)
static IrVal region_kind_is_uav(IrTranslator& x, u32 reg, u32 block) {
    IrVal descriptor = ti_sgpr(x, reg);
    if (x.kind_cache_block != block + 1) {
        x.kind_cache_block = block + 1;
        x.kind_cache_count = 0;
    }
    for (u32 i = 0; i < x.kind_cache_count; i++)
        if (x.kind_cache_descriptor[i] == descriptor)
            return x.kind_cache_cond[i];
    IrVal cond = shadow_kind_is_uav(x, reg);
    if (x.kind_cache_count < TI_MAX_KIND_CACHE) {
        x.kind_cache_descriptor[x.kind_cache_count] = descriptor;
        x.kind_cache_cond[x.kind_cache_count++] = cond;
    }
    return cond;
}

// Opens the branch on the slot's kind (`is_uav`): the current block is the read-write arm after it. The
// arms annotate one handle (made here, where it dominates both; ir_optimize merges theirs into it).
static void open_view_branch(IrTranslator& x, u32 reg, IrVal is_uav, IrBlock* read_only, IrBlock* join) {
    IrVal slot = ti_heap_slot(x, ti_sgpr(x, reg));
    x.dx(DXOP_CreateHandleFromHeap, IR_VOID, slot, x.kbool(false), x.kbool(false));
    IrBlock read_write = ir_block(x.m);
    *read_only = ir_block(x.m);
    *join = ir_block(x.m);
    ir_cbr(x.m, is_uav, read_write, *read_only);
    ir_seal(x.m, read_write);
    ir_seal(x.m, *read_only);
    ir_set_block(x.m, read_write);
}

// Emitting an access for each view it may take (view_next in translate_memory.cpp): once for a known
// view, or under a forced one inside a view region; for VIEW_BY_SHADOW in both arms of a branch on the
// slot's kind, read-write first. Registers the arms write meet at the join. Usage:
// for (ViewPass v = view_begin(x, access, reg); view_next(x, v);) {...}
struct ViewPass {
    ViewAccess access;
    u32 reg;
    u32 pass;
    bool read_write; // the view of the current pass
    IrBlock read_only_arm, join;
};

static ViewPass view_begin(IrTranslator& x, ViewAccess access, u32 reg) {
    if (access == VIEW_BY_SHADOW && x.view_forced)
        access = x.view_read_write ? VIEW_READ_WRITE : VIEW_READ_ONLY;
    return {access, reg, 0, false, IR_NO_BLOCK, IR_NO_BLOCK};
}

static bool view_next(IrTranslator& x, ViewPass& v) {
    bool branch = v.access == VIEW_BY_SHADOW;
    if (branch && v.pass > 0)
        ir_br(x.m, v.join);
    if (v.pass == (branch ? 2u : 1u)) {
        if (branch) {
            ir_seal(x.m, v.join);
            ir_set_block(x.m, v.join);
        }
        return false;
    }
    if (branch) {
        if (v.pass == 0)
            open_view_branch(x, v.reg, shadow_kind_is_uav(x, v.reg), &v.read_only_arm, &v.join);
        else
            ir_set_block(x.m, v.read_only_arm);
    }
    v.read_write = v.access == VIEW_READ_WRITE || (branch && v.pass == 0);
    v.pass++;
    return !x.t.failed;
}

// Whether `in`, with t.tags the state before it, reads through a heap descriptor of `*dwords` dwords from
// `*reg` whose view the shadow's kind decides: the emitters below take VIEW_BY_SHADOW for it (or fail).
// Buffers take read-write views whatever they hold (see ShadowViewKind): only image reads are decided here.
static bool reads_by_shadow(const Translator& t, const RdnaInst& in, u32* reg, u32* dwords) {
    u32 r = 0, n = 4, may_change = 0;
    u8 decided_by = SLOT_WRITTEN | SLOT_SAMPLED; // what the program does elsewhere that picks the view
    switch (in.enc) {
    case ENC_MIMG: {
        // Loads and size queries; multisampled images have only read-only views, and cube loads only
        // read-write ones.
        ImageForm form = image_form(in.op);
        bool load = form.load && in.op != OP_IMAGE_MSAA_LOAD;
        if (!(load || in.op == OP_IMAGE_GET_RESINFO) || !has_rw_view(in.mem.dim) || in.mem.tfe ||
            in.mem.lwe || (load && in.mem.dim == DIM_CUBE))
            return false;
        r = in.src[1].reg;
        n = in.src[1].count ? in.src[1].count : 8;
        break;
    }
    default:
        return false;
    }
    Tag tag = sgpr_tag(t, r);
    if (tag_kind(tag) != TAG_HEAP || (tag_payload(tag) & 1) != HEAP_RESOURCES ||
        descriptor_origin(t, r, n, HEAP_RESOURCES, may_change) != ORIGIN_HEAP ||
        (slot_flags(t, t.tags, r) & decided_by))
        return false;
    *reg = r;
    *dwords = n;
    return true;
}

// Instructions that emit nothing (waits and hints), which a view region may span.
static bool emits_nothing(const RdnaInst& in) {
    switch (in.op) {
    case OP_S_NOP:
    case OP_DS_NOP:
    case OP_S_WAITCNT:
    case OP_S_WAITCNT_DEPCTR:
    case OP_S_INST_PREFETCH:
    case OP_S_CLAUSE:
        return true;
    default:
        return in.op >= OP_S_WAITCNT_VSCNT && in.op <= OP_S_WAITCNT_LGKMCNT;
    }
}

// A formatted buffer load or store (not a tbuffer access: those name their format and read raw views).
static bool typed_buffer_access(const RdnaInst& in) {
    return in.enc == ENC_MUBUF && is_format_access(in.op) && !in.mem.lds && !in.mem.tfe;
}

// Whether `in`, with t.tags the state before it, moves texel values through a heap descriptor in `*reg`
// (image_takes_element): emit_image_pass takes it through a view of the type of value its slot's view
// holds (see SHADER_SHADOW_ELEMENT_SHIFT), which an element region may put under one branch with others
// through it.
// Formatted buffer accesses through a heap descriptor (through a typed desktop view, emit_typed_heap_access)
// are element accesses too.
static bool element_access(const Translator& t, const RdnaInst& in, u32* reg) {
    u32 r = in.src[1].reg, n = 0, may_change = 0;
    if (in.enc == ENC_MIMG && !in.mem.tfe && !in.mem.lwe && image_takes_element(image_form(in.op))) {
        n = in.src[1].count ? in.src[1].count : 8;
    } else if (typed_buffer_access(in)) {
        n = 4;
        may_change = buffer_fields_unused(true, in.mem.idxen);
        if (tag_kind(sgpr_tag(t, r)) == TAG_VB_DESC || tag_kind(sgpr_tag(t, r + 1)) == TAG_ROOT_HI)
            return false;
    } else {
        return false;
    }
    Tag tag = sgpr_tag(t, r);
    if (tag_kind(tag) != TAG_HEAP || (tag_payload(tag) & 1) != HEAP_RESOURCES ||
        descriptor_origin(t, r, n, HEAP_RESOURCES, may_change) != ORIGIN_HEAP)
        return false;
    *reg = r;
    return true;
}

// Whether `in`, with t.tags the state before it, continues a run through the descriptor in `reg`, whose
// registers the run has written so far by bit from `reg` (`written`).
typedef bool RunContinues(const Translator& t, const RdnaInst& in, u32 reg, u32 written);

// A view region's run: reads through the same descriptor whose view the shadow's kind decides.
static bool continues_view_run(const Translator& t, const RdnaInst& in, u32 reg, u32 written) {
    u32 r, n;
    return reads_by_shadow(t, in, &r, &n) && r == reg && !(written & dword_mask(n));
}

// An element region's run: element accesses through the same descriptor, but reads whose view the
// shadow's kind decides (which a view region puts under its own branch).
static bool continues_element_run(const Translator& t, const RdnaInst& in, u32 reg, u32 written) {
    u32 r, n;
    return element_access(t, in, &r) && r == reg && !(written & 0xFFu) && !reads_by_shadow(t, in, &r, &n);
}

// The end of the run from instruction `first` (of a block ending at `block_end`) through the descriptor
// in `reg`: past the last instruction `continues` takes before one that emits something else or changes
// the descriptor. Walks the tags along from t.tags, then restores them from `start` (a copy of them).
// Most runs are one instruction: the scan only starts where the next instruction may continue the run.
static u32 run_end(Translator& t, u32 first, u32 block_end, u32 reg, RunContinues* continues,
                   const TagState& start) {
    const RdnaInst* insts = t.program.insts;
    u32 end = first + 1, written = 0;
    const RdnaInst* after = first + 1 < block_end ? &insts[first + 1] : nullptr;
    if (!after || !(emits_nothing(*after) || after->enc == ENC_SMEM || after->enc == ENC_MUBUF ||
                    after->enc == ENC_MTBUF || after->enc == ENC_MIMG))
        return end;
    for (u32 i = first; i < block_end; i++) {
        const RdnaInst& in = insts[i];
        if (i > first) {
            if (continues(t, in, reg, written))
                end = i + 1;
            else if (!emits_nothing(in))
                break;
        }
        for (u32 k = 0; k < 8; k++)
            if (writes_sgpr(in, (reg + k) & 127))
                written |= 1u << k;
        tags_transfer(t, t.tags, in, i);
    }
    t.tags = start;
    return end;
}

// Emits instructions [first, end), from the tags in t.tags: where some are element accesses through the
// heap descriptor in `reg` (element_access), the run goes under one branch on the type of value the
// slot's view holds, once per arm with the type forced; the registers the arms write meet at the join.
// A typed buffer load in a flat program (see emit_flat), without the branch on the type of value its view
// holds, which would be three blocks more for the driver: every arm loads, through the slot's view where
// the type is the arm's and the null view elsewhere, and the destination takes the right arm's values.
static void emit_branchless_load(IrTranslator& x, u32 i, IrVal element) {
    Translator& t = x.t;
    const RdnaInst& in = t.program.insts[i];
    IrVal is_float = x.eq(element, x.k(SHADOW_ELEMENT_FLOAT));
    IrVal is_float3 = x.eq(element, x.k(SHADOW_ELEMENT_FLOAT3));
    IrVal conds[3] = {is_float, x.lnot(x.lor(is_float, is_float3)), is_float3};
    IrVal values[3][TI_MAX_CAPTURE];
    x.element_tags = t.tags;
    x.element_forced = true;
    x.capturing = true;
    for (u32 a = 0; a < 3 && !t.failed; a++) {
        t.tags = x.element_tags;
        x.element_integer = a == 1;
        x.element_float3 = a == 2;
        x.view_cond = conds[a];
        x.capture_count = 0;
        ti_emit_one(x, i);
        memcpy(values[a], x.capture_value, sizeof(IrVal) * x.capture_count);
    }
    x.capturing = false;
    x.view_cond = IR_NONE;
    x.element_float3 = false;
    x.element_forced = false;
    // (Every arm writes the instruction's destination, the same registers in the same order.)
    for (u32 k = 0; k < x.capture_count && !t.failed; k++)
        ti_write_vgpr(x, in, x.capture_reg[k],
                      x.sel(is_float, values[0][k], x.sel(is_float3, values[2][k], values[1][k])));
}

static void emit_element_run(IrTranslator& x, u32 reg, u32 first, u32 end) {
    Translator& t = x.t;
    bool elements = false, buffers = false;
    for (u32 i = first; i < end; i++) {
        const RdnaInst& in = t.program.insts[i];
        buffers |= typed_buffer_access(in);
        elements |= (in.enc == ENC_MIMG && image_takes_element(image_form(in.op))) || typed_buffer_access(in);
    }
    if (!elements || x.element_forced) {
        for (u32 i = first; i < end && !t.failed; i++)
            ti_emit_one(x, i);
        return;
    }
    ti_flush_lazy_vgprs(x);
    IrVal element = shadow_element(x, reg);
    if (x.flat && buffers && end == first + 1 && t.lanes == 1 && !is_store(t.program.insts[first].op)) {
        emit_branchless_load(x, first, element);
        return;
    }
    // The arms annotate one handle, made where it dominates them (ir_optimize merges theirs into it).
    x.dx(DXOP_CreateHandleFromHeap, IR_VOID, ti_heap_slot(x, ti_sgpr(x, reg)), x.kbool(false),
         x.kbool(false));
    // Arms: float, integer, and for typed buffers 3-channel floats (SHADOW_ELEMENT_FLOAT3).
    IrBlock arms[3] = {ir_block(x.m), ir_block(x.m), ir_block(x.m)}, join = ir_block(x.m);
    u32 arm_count = buffers ? 3 : 2;
    if (buffers) {
        u32 cases[2] = {SHADOW_ELEMENT_FLOAT, SHADOW_ELEMENT_FLOAT3};
        IrBlock targets[2] = {arms[0], arms[2]};
        ir_switch(x.m, element, arms[1], cases, targets, 2);
    } else {
        ir_cbr(x.m, x.eq(element, x.k(SHADOW_ELEMENT_FLOAT)), arms[0], arms[1]);
    }
    for (u32 a = 0; a < arm_count; a++)
        ir_seal(x.m, arms[a]);
    x.element_tags = t.tags;
    x.element_forced = true;
    for (u32 a = 0; a < arm_count && !t.failed; a++) {
        t.tags = x.element_tags;
        ir_set_block(x.m, arms[a]);
        x.element_integer = a == 1;
        x.element_float3 = a == 2;
        for (u32 i = first; i < end && !t.failed; i++)
            ti_emit_one(x, i);
        ti_flush_lazy_vgprs(x);
        ir_br(x.m, join);
    }
    x.element_float3 = false;
    x.element_forced = false;
    ir_seal(x.m, join);
    ir_set_block(x.m, join);
}

bool ti_emit_element_region(IrTranslator& x, u32 first, u32 block_end, u32* next) {
    Translator& t = x.t;
    u32 reg;
    if (x.stub_memory || x.element_forced || !element_access(t, t.program.insts[first], &reg))
        return false;
    x.element_tags = t.tags;
    u32 end = run_end(t, first, block_end, reg, continues_element_run, x.element_tags);
    emit_element_run(x, reg, first, end);
    *next = end;
    return true;
}

struct LazyVgprSnapshot {
    u32 count;
    u16 list[256];
    TiLazyVgpr entries[256];
};

static void save_lazy_state(const IrTranslator& x, LazyVgprSnapshot& snap) {
    snap.count = x.lazy_count;
    for (u32 i = 0; i < snap.count; i++) {
        u16 entry = x.lazy_list[i];
        snap.list[i] = entry;
        snap.entries[i] = x.lazy_vgpr[entry >> 1][entry & 1];
    }
}

static void restore_lazy_state(IrTranslator& x, const LazyVgprSnapshot& snap) {
    for (u32 i = 0; i < x.lazy_count; i++) {
        u16 entry = x.lazy_list[i];
        x.lazy_vgpr[entry >> 1][entry & 1].active = false;
        x.lazy_vgpr[entry >> 1][entry & 1].in_list = false;
    }
    x.lazy_count = snap.count;
    for (u32 i = 0; i < snap.count; i++) {
        u16 entry = snap.list[i];
        x.lazy_list[i] = entry;
        x.lazy_vgpr[entry >> 1][entry & 1] = snap.entries[i];
    }
}

bool ti_emit_view_region(IrTranslator& x, u32 first, u32 block_end, u32* next) {
    Translator& t = x.t;
    u32 reg, dwords;
    if (x.stub_memory || !reads_by_shadow(t, t.program.insts[first], &reg, &dwords))
        return false;
    x.region_tags = t.tags; // for subsequent arms
    u32 end = run_end(t, first, block_end, reg, continues_view_run, x.region_tags);
    bool elements = false;
    if (!x.element_forced) {
        for (u32 i = first; i < end && !elements; i++) {
            const RdnaInst& in = t.program.insts[i];
            elements =
                (in.enc == ENC_MIMG && image_takes_element(image_form(in.op))) || typed_buffer_access(in);
        }
    }

    // Pure read-only view regions never alter EXEC or open guards: preserve lazy EXEC-masked VGPRs across
    // arms so address computations avoid pre-branch selects and loaded results join as raw values before
    // staying lazy under the same EXEC.
    bool preserve_lazy = (x.guard_join == IR_NO_BLOCK && t.lanes == 1);
    IrVal exec_val = IR_NONE;
    IrVal exec_cond = IR_NONE;
    u8 written_regs[64];
    IrVal pre_old[64];
    u32 written_count = 0;
    if (preserve_lazy) {
        exec_val = ti_sgpr(x, SRC_EXEC_LO + lane_mask_part(t));
        u64 c;
        if (ir_const_value(x.m, exec_val, &c))
            preserve_lazy = false;
    }
    if (preserve_lazy) {
        u8 seen[256] = {};
        for (u32 i = first; i < end && preserve_lazy; i++) {
            if (t.lane_write[i] != 0) {
                preserve_lazy = false;
                break;
            }
            const RdnaInst& in = t.program.insts[i];
            if (in.dst[0].kind == OPND_VGPR) {
                u32 cnt = in.dst[0].count ? in.dst[0].count : 4u;
                for (u32 k = 0; k < cnt; k++) {
                    u8 r = (u8)((in.dst[0].reg + k) & 255);
                    if (!seen[r]) {
                        if (written_count == ARRAY_COUNT(written_regs)) {
                            preserve_lazy = false;
                            break;
                        }
                        seen[r] = 1;
                        written_regs[written_count++] = r;
                    }
                }
            }
        }
    }

    LazyVgprSnapshot snap;
    if (!preserve_lazy) {
        ti_flush_lazy_vgprs(x);
    } else {
        // Defensive: flush any stale lazy VGPR written under a different EXEC before snapshotting.
        for (u32 i = 0; i < x.lazy_count; i++) {
            u16 entry = x.lazy_list[i];
            u32 r = entry >> 1, h = entry & 1;
            if (x.lazy_vgpr[r][h].active && x.lazy_vgpr[r][h].exec_val != exec_val)
                ti_flush_lazy_vgpr(x, r, h);
        }
        exec_cond = x.ne(exec_val, x.k(0));
        save_lazy_state(x, snap);
        for (u32 w = 0; w < written_count; w++) {
            u8 r = written_regs[w];
            const TiLazyVgpr& l = x.lazy_vgpr[r][0];
            pre_old[w] = l.active ? l.old_val : ir_var_read(x.m, x.vgpr_var[r][0]);
        }
    }

    auto commit_arm = [&]() {
        if (!preserve_lazy) {
            ti_flush_lazy_vgprs(x);
            return;
        }
        for (u32 w = 0; w < written_count; w++) {
            u8 r = written_regs[w];
            const TiLazyVgpr& l = x.lazy_vgpr[r][0];
            if (l.active)
                ir_var_write(x.m, x.vgpr_var[r][0], l.new_val);
        }
    };
    auto finish_join = [&]() {
        if (!preserve_lazy)
            return;
        restore_lazy_state(x, snap);
        for (u32 w = 0; w < written_count; w++) {
            u8 r = written_regs[w];
            IrVal joined = ir_var_read(x.m, x.vgpr_var[r][0]);
            ir_var_write(x.m, x.vgpr_var[r][0], pre_old[w]);
            TiLazyVgpr& l = x.lazy_vgpr[r][0];
            if (joined == pre_old[w]) {
                l.active = false;
            } else {
                l.old_val = pre_old[w];
                l.exec_val = exec_val;
                l.exec_cond = exec_cond;
                l.new_val = joined;
                l.active = true;
                if (!l.in_list) {
                    l.in_list = true;
                    x.lazy_list[x.lazy_count++] = (u16)(r << 1);
                }
            }
        }
    };

    IrVal is_uav = region_kind_is_uav(x, reg, t.program.block_of[first]);
    if (elements) {
        // Combine view kind (UAV vs SRV) and element type (float vs integer) into one flat 4-way switch:
        // 5 blocks and 1 phi join instead of nested diamonds (9 blocks and 3 phi joins).
        IrVal element = shadow_element(x, reg);
        IrVal is_float = x.eq(element, x.k(SHADOW_ELEMENT_FLOAT));
        IrVal slot = ti_heap_slot(x, ti_sgpr(x, reg));
        x.dx(DXOP_CreateHandleFromHeap, IR_VOID, slot, x.kbool(false), x.kbool(false));
        IrVal key = x.bor(x.sel(is_uav, x.k(2), x.k(0)), x.sel(is_float, x.k(0), x.k(1)));
        IrBlock arms[4] = {ir_block(x.m), ir_block(x.m), ir_block(x.m), ir_block(x.m)};
        IrBlock join = ir_block(x.m);
        u32 cases[3] = {0, 1, 2};
        ir_switch(x.m, key, arms[3], cases, arms, 3);
        for (u32 a = 0; a < 4; a++)
            ir_seal(x.m, arms[a]);
        x.view_forced = true;
        x.element_forced = true;
        for (u32 a = 0; a < 4 && !t.failed; a++) {
            t.tags = x.region_tags;
            ir_set_block(x.m, arms[a]);
            if (preserve_lazy && a > 0)
                restore_lazy_state(x, snap);
            x.view_read_write = (a & 2) != 0;
            x.element_integer = (a & 1) != 0;
            for (u32 i = first; i < end && !t.failed; i++)
                ti_emit_one(x, i);
            commit_arm();
            ir_br(x.m, join);
        }
        x.element_forced = false;
        x.view_forced = false;
        ir_seal(x.m, join);
        ir_set_block(x.m, join);
        finish_join();
        *next = end;
        return true;
    }
    IrBlock read_only, join;
    open_view_branch(x, reg, is_uav, &read_only, &join);
    x.view_forced = true;
    for (u32 pass = 0; pass < 2 && !t.failed; pass++) {
        if (pass == 1) {
            t.tags = x.region_tags;
            ir_set_block(x.m, read_only);
        }
        if (preserve_lazy && pass > 0)
            restore_lazy_state(x, snap);
        x.view_read_write = pass == 0;
        for (u32 i = first; i < end && !t.failed; i++)
            ti_emit_one(x, i);
        commit_arm();
        ir_br(x.m, join);
    }
    x.view_forced = false;
    ir_seal(x.m, join);
    ir_set_block(x.m, join);
    finish_join();
    *next = end;
    return true;
}

// --- atomics -----------------------------------------------------------------------------------------

// Where a compare-exchange loop works: a resource (raw buffer at c0, or a texel), or an LDS dword.
struct CasTarget {
    IrVal handle; // IR_NONE for LDS
    IrVal c[3];
    IrVal index; // LDS dword
};

static IrVal compare_exchange(IrTranslator& x, const CasTarget& at, IrVal compare, IrVal value) {
    if (at.handle == IR_NONE)
        return ir_cmpxchg(x.m, x.lds, at.index, compare, value);
    IrVal args[6] = {at.handle, at.c[0], at.c[1], at.c[2], compare, value};
    return ir_dxop(x.m, DXOP_AtomicCompareExchange, IR_I32, args, 6);
}

enum CasUpdate : u8 {
    CAS_INC,   // c >= a ? 0 : c + 1
    CAS_DEC,   // (c == 0 || c > a) ? a : c - 1
    CAS_MERGE, // (c & ~a) | b
    CAS_SMIN,
    CAS_UMIN,
    CAS_SMAX,
    CAS_UMAX,
};

// An update no atomic does, as a compare-exchange loop from the guess `start`: every round one of the lanes
// updating the same dword gets through. Returns the value the update replaced. Builds blocks: emitters
// keep none across it.
static IrVal cas_loop(IrTranslator& x, const CasTarget& at, IrVal start, CasUpdate update, IrVal a, IrVal b) {
    IrModule* m = x.m;
    IrVar guess = ir_var(m, IR_I32);
    ir_var_write(m, guess, start);
    IrBlock loop = ir_block(m), done = ir_block(m);
    ir_br(m, loop);
    ir_set_block(m, loop);
    IrVal c = ir_var_read(m, guess);
    IrVal next;
    if (update == CAS_INC)
        next = x.sel(x.icmp(IR_ICMP_UGE, c, a), x.k(0), x.add(c, x.k(1)));
    else if (update == CAS_DEC)
        next = x.sel(x.lor(x.eq(c, x.k(0)), x.icmp(IR_ICMP_UGT, c, a)), a, x.sub(c, x.k(1)));
    else if (update == CAS_MERGE)
        next = x.bor(x.band(c, x.bnot(a)), b);
    else {
        static const DxilOpcode k_minmax[] = {DXOP_IMin, DXOP_UMin, DXOP_IMax, DXOP_UMax};
        next = x.dx(k_minmax[update - CAS_SMIN], IR_I32, c, a);
    }
    IrVal previous = compare_exchange(x, at, c, next);
    ir_var_write(m, guess, previous);
    ir_cbr(m, x.eq(previous, c), done, loop);
    ir_seal(m, loop);
    ir_seal(m, done);
    ir_set_block(m, done);
    return c;
}

static IrVal atomic_op(IrTranslator& x, IrVal handle, u32 op, const IrVal c[3], IrVal value) {
    IrVal args[6] = {handle, x.k(op), c[0], c[1], c[2], value};
    return ir_dxop(x.m, DXOP_AtomicBinOp, ir_type(x.m, value), args, 6);
}

// A buffer atomic at byte (raw) or element (typed) coordinate `address`, under the caller's guard.
static IrVal buffer_atomic(IrTranslator& x, const RdnaInst& in, IrVal handle, IrVal address,
                           DxilComponentType type) {
    IrVal d0 = ti_vgpr(x, in.dst[0].reg);
    IrVal c[3] = {address, undef_i(x), undef_i(x)};
    bool typed = type != DXIL_COMP_INVALID;
    if (typed && in.op >= OP_BUFFER_ATOMIC_SMIN && in.op <= OP_BUFFER_ATOMIC_UMAX) {
        u32 mode = in.op - OP_BUFFER_ATOMIC_SMIN; // signed min, unsigned min, signed max, unsigned max
        // The atomic opcode must agree with the typed UAV format. CAS compares/exchanges bits, so
        // use it with a min/max of the instruction's signedness where they differ.
        if ((type == DXIL_COMP_I32) != ((mode & 1) == 0)) {
            CasTarget at = {handle, {c[0], c[1], c[2]}, IR_NONE};
            return cas_loop(x, at, x.k(0), (CasUpdate)(CAS_SMIN + mode), d0, IR_NONE);
        }
    }
    IrVal old;
    switch (in.op) {
    case OP_BUFFER_ATOMIC_CMPSWAP: {
        IrVal args[6] = {handle, c[0], c[1], c[2], ti_vgpr(x, in.dst[0].reg + 1), d0};
        old = ir_dxop(x.m, DXOP_AtomicCompareExchange, IR_I32, args, 6);
        break;
    }
    case OP_BUFFER_ATOMIC_INC:
    case OP_BUFFER_ATOMIC_DEC: {
        CasTarget at = {handle, {c[0], c[1], c[2]}, IR_NONE};
        // The first CAS yields a usable guess even without a load. Use the existing raw load for raw/root.
        IrVal start = typed ? x.k(0) : ir_extract(x.m, ti_raw_load(x, handle, address, 1), 0);
        old = cas_loop(x, at, start, in.op == OP_BUFFER_ATOMIC_INC ? CAS_INC : CAS_DEC, d0, IR_NONE);
        break;
    }
    case OP_BUFFER_ATOMIC_SWAP:
        old = atomic_op(x, handle, DX_ATOMIC_EXCHANGE, c, d0);
        break;
    case OP_BUFFER_ATOMIC_ADD:
        old = atomic_op(x, handle, DX_ATOMIC_ADD, c, d0);
        break;
    case OP_BUFFER_ATOMIC_SUB:
        old = atomic_op(x, handle, DX_ATOMIC_ADD, c, x.sub(x.k(0), d0));
        break;
    case OP_BUFFER_ATOMIC_SMIN:
        old = atomic_op(x, handle, DX_ATOMIC_IMIN, c, d0);
        break;
    case OP_BUFFER_ATOMIC_UMIN:
        old = atomic_op(x, handle, DX_ATOMIC_UMIN, c, d0);
        break;
    case OP_BUFFER_ATOMIC_SMAX:
        old = atomic_op(x, handle, DX_ATOMIC_IMAX, c, d0);
        break;
    case OP_BUFFER_ATOMIC_UMAX:
        old = atomic_op(x, handle, DX_ATOMIC_UMAX, c, d0);
        break;
    case OP_BUFFER_ATOMIC_AND:
        old = atomic_op(x, handle, DX_ATOMIC_AND, c, d0);
        break;
    case OP_BUFFER_ATOMIC_OR:
        old = atomic_op(x, handle, DX_ATOMIC_OR, c, d0);
        break;
    case OP_BUFFER_ATOMIC_XOR:
        old = atomic_op(x, handle, DX_ATOMIC_XOR, c, d0);
        break;
    default:
        translator_fail(x.t, "unsupported %s", rdna_op_name(in.op));
        return IR_NONE;
    }
    return old;
}

// --- constant data in the code -----------------------------------------------------------------------

// Constant data in the code (a buffer descriptor based on s_getpc_b64 plus an offset, see register_pc_pool)
// reads as the code's dwords from the pool's base, 0 past its end (as the HLSL's static arrays with their
// clamped index). Where an access' index is known, the values are constants; other accesses read a local
// array of the pool, which the prologue fills (ti_memory_prologue).

// The pool a load reads constant data in the code from, as the emitters below decide (-1 for none), and
// whether its index may only be known at run time. The pools registered here before emission are the
// ones emission finds, at their final sizes.
static s32 pc_pool_of(Translator& t, const RdnaInst& in, bool* dynamic) {
    const TagState& s = t.tags;
    if (in.enc == ENC_SMEM) {
        u32 base = in.src[0].reg;
        bool load = in.op >= OP_S_LOAD_DWORD && in.op <= OP_S_LOAD_DWORDX16;
        if (load && tag_kind(s.sgpr[base & 127]) == TAG_PC &&
            tag_kind(s.sgpr[(base + 1) & 127]) != TAG_ROOT_HI) {
            *dynamic = true;
            return register_code_pool(t);
        }
        if (in.op < OP_S_BUFFER_LOAD_DWORD || in.op > OP_S_BUFFER_LOAD_DWORDX16 ||
            tag_kind(s.sgpr[(base + 1) & 127]) == TAG_ROOT_HI || tag_kind(s.sgpr[base & 127]) != TAG_PC)
            return -1;
        *dynamic = is_scalar_register(in.src[1]);
        s32 pool = register_pc_pool(t, base);
        if (pool < 0 && reads_code_pool(t, base)) {
            *dynamic = true;
            pool = register_code_pool(t);
        }
        return pool;
    }
    if (in.enc == ENC_GLOBAL) {
        bool vector = in.src[2].kind != OPND_SGPR;
        u32 reg = vector ? in.src[0].reg : in.src[2].reg;
        Tag lo = vector ? s.vgpr[reg & 255] : s.sgpr[reg & 127];
        Tag hi = vector ? s.vgpr[(reg + 1) & 255] : s.sgpr[(reg + 1) & 127];
        if (in.op < OP_GLOBAL_LOAD_UBYTE || in.op > OP_GLOBAL_LOAD_DWORDX3 || tag_kind(lo) != TAG_PC ||
            tag_kind(hi) == TAG_ROOT_HI)
            return -1;
        *dynamic = true;
        return register_code_pool(t);
    }
    if (in.enc != ENC_MUBUF && in.enc != ENC_MTBUF)
        return -1;
    u32 rsrc = in.src[1].reg;
    if (in.op == OP_BUFFER_GL0_INV || in.op == OP_BUFFER_GL1_INV || in.mem.lds || in.mem.tfe ||
        is_store(in.op) || is_buffer_atomic(in.op) || is_format_access(in.op) ||
        tag_kind(s.sgpr[(rsrc + 1) & 127]) == TAG_ROOT_HI || tag_kind(s.sgpr[rsrc & 127]) != TAG_PC)
        return -1;
    *dynamic = in.mem.idxen || in.mem.offen || is_scalar_register(in.src[2]);
    s32 pool = register_pc_pool(t, rsrc);
    if (pool < 0 && reads_code_pool(t, rsrc)) {
        *dynamic = true;
        pool = register_code_pool(t);
    }
    return pool;
}

void ti_memory_prologue(IrTranslator& x) {
    Translator& t = x.t;
    const Program& p = t.program;
    for (u32 i = 0; i < SHADER_MAX_PC_POOLS; i++)
        x.pc_array[i] = ~0u;
    // Code addresses come from s_getpc_b64 only: without one, there is nothing to look for.
    bool getpc = false;
    for (u32 i = 0; i < p.count && !getpc; i++)
        getpc = p.insts[i].op == OP_S_GETPC_B64;
    if (!getpc)
        return;
    bool dynamic_pool[SHADER_MAX_PC_POOLS] = {};
    for (u32 b = 0; b < p.block_count; b++) {
        if (!t.block_reached[b])
            continue;
        t.tags = t.block_entry[b];
        for (u32 i = p.blocks[b].first; i < p.blocks[b].end; i++) {
            const RdnaInst& in = p.insts[i];
            bool dynamic = false;
            s32 pool =
                in.enc == ENC_SMEM || in.enc == ENC_MUBUF || in.enc == ENC_MTBUF || in.enc == ENC_GLOBAL
                    ? pc_pool_of(t, in, &dynamic)
                    : -1;
            if (pool >= 0 && dynamic)
                dynamic_pool[pool] = true;
            tags_transfer(t, t.tags, in, i);
        }
    }
    for (u32 i = 0; i < t.pc_pool_count; i++) {
        if (!dynamic_pool[i])
            continue;
        // A constant array (a static const table in DXIL), not stores into a local one in every thread.
        const PcPool& pool = t.pc_pools[i];
        u32* values = (u32*)calloc(pool.dwords + 1, sizeof(u32));
        if (!values) {
            translator_fail(t, "out of memory");
            return;
        }
        for (u32 w = 0; w < pool.dwords; w++) {
            u32 off = pool.base_off + w * 4;
            if (off + 4 <= t.code_size)
                memcpy(&values[w], t.code + off, 4);
        }
        x.pc_array[i] = ir_array_constant(x.m, values, pool.dwords + 1);
        free(values);
    }
}

// The `dwords` values of pool `pool` from dword `index` on.
static bool pc_values(IrTranslator& x, const RdnaInst& in, s32 pool, IrVal index, u32 dwords, IrVal* out) {
    Translator& t = x.t;
    const PcPool& p = t.pc_pools[pool];
    u64 at;
    bool known = ir_const_value(x.m, index, &at);
    if (!known && x.pc_array[pool] == ~0u) {
        translator_fail(t, "IR: %s at 0x%x reads constant data in the code at an unexpected run-time offset",
                        rdna_op_name(in.op), in.offset);
        return false;
    }
    for (u32 i = 0; i < dwords; i++) {
        if (!known) {
            out[i] = ir_load(x.m, x.pc_array[pool], x.umin(x.add(index, x.k(i)), x.k(p.dwords)));
            continue;
        }
        u32 w = (u32)at + i; // wrapping as the HLSL index does
        u32 v = 0;
        u32 off = p.base_off + w * 4;
        if (w < p.dwords && off + 4 <= t.code_size)
            memcpy(&v, t.code + off, 4);
        out[i] = x.k(v);
    }
    return true;
}

// --- the address directory (see translate_memory.cpp) ----------------------------------------------------

// The directory entry of the page holding title GPU address (lo, hi).
static IrVal directory_entry(IrTranslator& x, IrVal lo, IrVal hi) {
    IrVal granule = x.sel(x.icmp(IR_ICMP_ULT, hi, x.k(SHADER_DIRECTORY_GRANULES / 2)),
                          x.bor(x.shli(hi, 1), x.lshri(lo, 31)), x.k(SHADER_DIRECTORY_GRANULES));
    IrVal block = ti_directory_dword(x, x.add(x.k(SHADER_DIRECTORY_GRANULES_OFFSET), x.shli(granule, 2)));
    IrVal at =
        x.add(x.add(x.k(SHADER_DIRECTORY_BLOCKS_OFFSET), x.mul(block, x.k(SHADER_DIRECTORY_BLOCK_BYTES))),
              x.band(x.lshri(lo, 14), x.k(0x1FFFCu)));
    return ti_directory_dword(x, at);
}

// Where `cond` holds: notes the page of (lo, hi) in the miss record, in its slot if that is empty.
static void directory_miss(IrTranslator& x, IrVal cond, IrVal lo, IrVal hi) {
    // (In a predicated block, only where it runs: elsewhere its registers hold no address of the program's.)
    IrVal pred = ir_write_predicate(x.m);
    if (pred != IR_NONE)
        cond = x.land(cond, pred);
    ti_begin_guard(x, cond);
    IrVal handle = ti_directory_misses(x);
    IrVal undef = ir_undef(x.m, IR_I32);
    IrVal page = x.sel(x.icmp(IR_ICMP_ULT, hi, x.k(SHADER_DIRECTORY_GRANULES / 2)),
                       x.bor(x.shli(hi, 16), x.lshri(lo, 16)), x.k(0xFFFFFFFFu));
    IrVal slot = x.lshri(x.mul(page, x.k(SHADER_DIRECTORY_MISS_HASH)), 32 - SHADER_DIRECTORY_MISS_SLOT_BITS);
    IrVal args[6] = {handle, x.shli(slot, 2), undef, undef, x.k(0), page};
    ir_dxop(x.m, DXOP_AtomicCompareExchange, IR_I32, args, 6);
    ti_end_guard(x);
}

// The dword at title GPU address `a` through directory entry `e`: through the entry's view, or from the
// descriptor shadow for a page of descriptor heap memory (SHADER_DIRECTORY_DESCRIPTORS). Both are read; the
// one not taken reads the null view, or the shadow's first dword (the same for every lane), costing little.
static IrVal directory_read(IrTranslator& x, IrVal e, IrVal a) {
    IrVal view = x.lshri(e, 16);
    IrVal descriptors = x.eq(view, x.k(SHADER_DIRECTORY_DESCRIPTORS));
    IrVal index = x.add(ti_directory_dword(x, x.k(0)), x.sel(descriptors, x.k(0), view));
    IrVal handle = ti_heap_handle(x, index, raw_shape(false), true);
    IrVal offset = x.bor(x.shli(x.band(e, x.k(0xFFFFu)), 16), x.band(a, x.k(0xFFFCu)));
    IrVal memory = ir_extract(x.m, ti_raw_load(x, handle, offset, 1), 0);
    return x.sel(descriptors, ti_shadow_dword(x, x.sel(descriptors, offset, x.k(0))), memory);
}

// Reads `dwords` dwords at title GPU address (lo, hi) into `out` (see emit_directory_read in
// translate_memory.cpp): `in_range` (i1 per dword, or nullptr) zeroes dwords out of a buffer's range, which
// note no misses; `record` (i1) is whether the lane runs the instruction.
static void directory_read_dwords(IrTranslator& x, IrVal lo, IrVal hi, u32 dwords, const IrVal* in_range,
                                  IrVal record, IrVal* out) {
    IrVal e0 = directory_entry(x, lo, hi);
    IrVal first = in_range ? x.land(record, in_range[0]) : record;
    directory_miss(x, x.land(first, x.eq(x.lshri(e0, 16), x.k(0))), lo, hi);
    IrVal e1 = e0;
    IrVal low = x.band(lo, x.k(0xFFFFu));
    if (dwords > 1) {
        u32 last = 4 * (dwords - 1);
        IrVal bl = x.add(lo, x.k(last));
        IrVal bh = x.add(hi, x.bool32(x.icmp(IR_ICMP_ULT, bl, lo)));
        IrVal straddle = x.icmp(IR_ICMP_UGE, x.add(low, x.k(last)), x.k(0x10000u));
        IrVar entry = ir_var(x.m, IR_I32);
        ir_var_write(x.m, entry, e0);
        ti_begin_guard(x, straddle);
        ir_var_write(x.m, entry, directory_entry(x, bl, bh));
        ti_end_guard(x);
        e1 = ir_var_read(x.m, entry);
        IrVal end = in_range ? x.land(record, in_range[dwords - 1]) : record;
        directory_miss(x, x.land(x.land(end, straddle), x.eq(x.lshri(e1, 16), x.k(0))), bl, bh);
    }
    for (u32 i = 0; i < dwords; i++) {
        IrVal e = i == 0 ? e0 : x.sel(x.icmp(IR_ICMP_UGE, x.add(low, x.k(4 * i)), x.k(0x10000u)), e1, e0);
        IrVal value = directory_read(x, e, x.add(lo, x.k(4 * i)));
        out[i] = in_range ? x.sel(in_range[i], value, x.k(0)) : value;
    }
}

// The 64-bit address (lo, hi) plus a sign-extended 32-bit `offset` and an unsigned `add`.
static void address_sum(IrTranslator& x, IrVal lo, IrVal hi, s32 offset, IrVal add, IrVal* out_lo,
                        IrVal* out_hi) {
    IrVal ql = x.add(lo, x.k((u32)offset));
    IrVal qh = x.add(x.add(hi, x.bool32(x.icmp(IR_ICMP_ULT, ql, lo))), x.k(offset < 0 ? 0xFFFFFFFFu : 0));
    IrVal qs = x.add(ql, add);
    *out_hi = x.add(qh, x.bool32(x.icmp(IR_ICMP_ULT, qs, ql)));
    *out_lo = qs;
}

// A buffer descriptor's dwords known only at run time: base low and high, stride, records, OOB_SELECT.
struct RuntimeDescriptor {
    IrVal lo, hi, stride, records, oob;
};

static RuntimeDescriptor runtime_descriptor(IrTranslator& x, u32 rsrc) {
    RuntimeDescriptor d;
    IrVal d1 = ti_sgpr_data(x, rsrc + 1);
    d.lo = ti_sgpr_data(x, rsrc);
    d.hi = x.band(d1, x.k(0xFFFFu));
    d.stride = x.band(x.lshri(d1, 16), x.k(0x3FFFu));
    d.records = ti_sgpr_data(x, rsrc + 2);
    d.oob = x.band(x.lshri(ti_sgpr_data(x, rsrc + 3), 28), x.k(3));
    return d;
}

static bool emit_directory_scalar_buffer(IrTranslator& x, const RdnaInst& in) {
    u32 rsrc = in.src[0].reg, dwords = in.dst[0].count;
    RuntimeDescriptor d = runtime_descriptor(x, rsrc);
    IrVal o = x.add(x.k((u32)in.mem.offset), soffset(x, in, 1));
    IrVal size = x.mul(d.records, x.umax(d.stride, x.k(1)));
    IrVal lo, hi;
    address_sum(x, d.lo, d.hi, 0, o, &lo, &hi);
    IrVal in_range[16], values[16];
    for (u32 i = 0; i < dwords; i++)
        in_range[i] = x.icmp(IR_ICMP_ULT, x.add(o, x.k(4 * i)), size);
    directory_read_dwords(x, lo, hi, dwords, in_range, x.kbool(true), values);
    for (u32 i = 0; i < dwords; i++)
        ti_write_sgpr(x, in.dst[0], i, values[i]);
    return true;
}

static bool emit_directory_scalar_load(IrTranslator& x, const RdnaInst& in) {
    u32 base = in.src[0].reg, dwords = in.dst[0].count;
    IrVal lo, hi, values[16];
    address_sum(x, ti_sgpr_data(x, base), ti_sgpr_data(x, base + 1), in.mem.offset, soffset(x, in, 1), &lo,
                &hi);
    directory_read_dwords(x, lo, hi, dwords, nullptr, x.kbool(true), values);
    for (u32 i = 0; i < dwords; i++)
        ti_write_sgpr(x, in.dst[0], i, values[i]);
    return true;
}

// Code pool reads through a descriptor whose base is known only at run time (see register_code_pool):
// the `dwords` values at byte offset `offset` into the buffer, those at or past its size (its records,
// times its stride if it has one) 0.
static bool code_pool_values(IrTranslator& x, const RdnaInst& in, s32 pool, u32 rsrc, IrVal offset,
                             u32 dwords, IrVal* out) {
    Translator& t = x.t;
    IrVal index = x.lshri(x.sub(x.add(ti_sgpr(x, rsrc), offset), x.k(t.pc_pools[pool].base_off)), 2);
    IrVal stride = x.umax(x.band(x.lshri(ti_sgpr_data(x, rsrc + 1), 16), x.k(0x3FFFu)), x.k(1));
    IrVal size = x.mul(ti_sgpr_data(x, rsrc + 2), stride);
    if (!pc_values(x, in, pool, index, dwords, out))
        return false;
    for (u32 i = 0; i < dwords; i++)
        out[i] = x.sel(x.icmp(IR_ICMP_ULT, x.add(offset, x.k(4 * i)), size), out[i], x.k(0));
    return true;
}

static bool emit_scalar_memory(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    if (in.op == OP_S_DCACHE_INV || in.op == OP_S_GL1_INV) {
        ti_emit_cache_invalidation(x);
        return true;
    }
    if (in.op == OP_S_MEMTIME || in.op == OP_S_MEMREALTIME) {
        ti_write_sgpr(x, in.dst[0], 0, x.k(0));
        ti_write_sgpr(x, in.dst[0], 1, x.k(0));
        return true;
    }
    u32 base = in.src[0].reg;
    u32 dwords = in.dst[0].count;
    bool buffer = in.op >= OP_S_BUFFER_LOAD_DWORD && in.op <= OP_S_BUFFER_LOAD_DWORDX16;
    Tag lo = sgpr_tag(t, base), hi = sgpr_tag(t, base + 1);

    if (!buffer && heap_loaded(lo)) {
        translator_fail(t, "%s at 0x%x through a descriptor's address", rdna_op_name(in.op), in.offset);
        return false;
    }
    if (!buffer && tag_kind(lo) == TAG_HEAP) {
        note_table_reach(t, in);
        // Descriptors: each destination dword holds its own heap byte address.
        IrVal a = x.add(ti_sgpr(x, base), x.add(x.k((u32)in.mem.offset), soffset(x, in, 1)));
        for (u32 i = 0; i < dwords; i++)
            ti_write_sgpr(x, in.dst[0], i, x.add(a, x.k(4 * i)));
        return true;
    }
    if (!buffer && tag_kind(lo) == TAG_VB_TABLE) {
        for (u32 i = 0; i < dwords; i++)
            ti_write_sgpr(x, in.dst[0], i, x.k(0)); // vertex buffer descriptors: tracked statically
        return true;
    }
    if (tag_kind(hi) == TAG_ROOT_HI) {
        // Scalar: the same address in every lane, read in every lane as on console.
        IrVal a = x.add(ti_sgpr(x, base), x.add(x.k((u32)in.mem.offset), soffset(x, in, 1)));
        IrVal handle = ti_root_handle(x, tag_payload(hi));
        for (u32 i = 0; i < dwords; i += 4) {
            u32 n = dwords - i < 4 ? dwords - i : 4;
            IrVal ret = ti_raw_load(x, handle, x.add(a, x.k(4 * i)), dword_mask(n));
            for (u32 k = 0; k < n; k++)
                ti_write_sgpr(x, in.dst[0], i + k, ir_extract(x.m, ret, k));
        }
        return true;
    }
    if (buffer && tag_kind(lo) == TAG_HEAP && (tag_payload(lo) & 1) == HEAP_RESOURCES) {
        DescriptorOrigin origin =
            descriptor_origin(t, base, 4, HEAP_RESOURCES, buffer_fields_unused(false, false));
        if (origin != ORIGIN_HEAP && descriptor_readable(t, base))
            return emit_directory_scalar_buffer(x, in);
        if (origin != ORIGIN_HEAP) {
            translator_fail(t, "%s at 0x%x through a buffer descriptor %s", rdna_op_name(in.op), in.offset,
                            origin_text(origin));
            return false;
        }
        // Constant buffers too are raw buffer views on desktop, unordered access views as every buffer view.
        // All loads (and the shadow read) before any write: the destination may be the descriptor.
        // Scalar loads ignore the offset's two low bits, and dwords at or past the descriptor's size read 0.
        // When dwords 0-2 come unmodified from the heap (every normal CBV/raw/structured view), the desktop
        // raw view created by raw_view_range() already ends at ALIGN_UP(size, 4) — identical to `o + 4*i <
        // size` for dword-aligned `o` — and view_offset() clamps negative/huge offsets past the view's end.
        // Only when the program modified stride or records (dwords 1-2) in registers do we still need the
        // explicit per-dword software bounds check.
        bool bounds_unmodified = descriptor_origin(t, base, 4, HEAP_RESOURCES, 1u << 3) == ORIGIN_HEAP;
        IrVal o = x.band(x.add(x.k((u32)in.mem.offset), soffset(x, in, 1)), x.k(~3u));
        IrVal size = IR_NONE;
        if (!bounds_unmodified) {
            RuntimeDescriptor d = runtime_descriptor(x, base);
            size = x.mul(d.records, x.umax(d.stride, x.k(1)));
        }
        IrVal a = view_offset(x, base, o);
        IrVal handle = heap_view(x, base, raw_shape(true));
        IrVal ret[4];
        for (u32 i = 0; i < dwords; i += 4)
            ret[i / 4] =
                ti_raw_load(x, handle, x.add(a, x.k(4 * i)), dword_mask(dwords - i < 4 ? dwords - i : 4));
        IrVal values[16];
        for (u32 i = 0; i < dwords; i++) {
            IrVal v = ir_extract(x.m, ret[i / 4], i % 4);
            values[i] =
                bounds_unmodified ? v : x.sel(x.icmp(IR_ICMP_ULT, x.add(o, x.k(4 * i)), size), v, x.k(0));
        }
        for (u32 i = 0; i < dwords; i++)
            ti_write_sgpr(x, in.dst[0], i, values[i]);
        return true;
    }
    if (buffer && tag_kind(lo) == TAG_PC) {
        s32 pool = register_pc_pool(t, base);
        if (pool >= 0) {
            IrVal values[16];
            IrVal index = x.lshri(x.add(x.k((u32)in.mem.offset), soffset(x, in, 1)), 2);
            if (!pc_values(x, in, pool, index, dwords, values))
                return false;
            for (u32 i = 0; i < dwords; i++)
                ti_write_sgpr(x, in.dst[0], i, values[i]);
            return true;
        }
        pool = reads_code_pool(t, base) ? register_code_pool(t) : -1;
        if (pool >= 0) {
            IrVal values[16];
            IrVal offset = x.add(x.k((u32)in.mem.offset), soffset(x, in, 1));
            if (!code_pool_values(x, in, pool, base, offset, dwords, values))
                return false;
            for (u32 i = 0; i < dwords; i++)
                ti_write_sgpr(x, in.dst[0], i, values[i]);
            return true;
        }
    }
    // Constant data in the code at a code address plus an offset.
    s32 code_pool = !buffer && tag_kind(lo) == TAG_PC ? register_code_pool(t) : -1;
    if (code_pool >= 0) {
        IrVal a = x.add(ti_sgpr(x, base), x.add(x.k((u32)in.mem.offset), soffset(x, in, 1)));
        IrVal index = x.lshri(x.sub(a, x.k(t.pc_pools[code_pool].base_off)), 2);
        IrVal values[16];
        if (!pc_values(x, in, code_pool, index, dwords, values))
            return false;
        for (u32 i = 0; i < dwords; i++)
            ti_write_sgpr(x, in.dst[0], i, values[i]);
        return true;
    }
    // Nothing else holds the address: an acceleration structure's memory, if computed from its descriptor.
    if (!buffer && bvh_address(t, lo, hi)) {
        for (u32 i = 0; i < dwords; i++)
            ti_write_sgpr(x, in.dst[0], i, x.k(0)); // an empty acceleration structure (its header, its nodes)
        return true;
    }
    // Memory at an address or through a descriptor the program computed: through the address directory.
    if (buffer && descriptor_readable(t, base))
        return emit_directory_scalar_buffer(x, in);
    if (!buffer && directory_address(t, false, base))
        return emit_directory_scalar_load(x, in);
    char why[96];
    describe_tag_loss(t, false, base, why, sizeof(why));
    translator_fail(t, "%s at 0x%x from an address the translator cannot place%s", rdna_op_name(in.op),
                    in.offset, why);
    return false;
}

// --- buffers -----------------------------------------------------------------------------------------

static void write_mtbuf_load(IrTranslator& x, const RdnaInst& in, const MtbufFmt& f, u32 comps, bool d16,
                             const IrVal* words);

// A formatted access in a unified buffer format (emit_mtbuf_access) through the raw view `handle` at byte
// `address`. A store goes under a guard of its own with `guard_store` (else the caller's guard covers it).
static bool emit_mtbuf_access(IrTranslator& x, const RdnaInst& in, IrVal handle, IrVal address, bool store,
                              bool guard_store) {
    Translator& t = x.t;
    MtbufFmt f;
    if (!mtbuf_format_info(in.mem.format, &f)) {
        translator_fail(t, "%s with unsupported format %u at 0x%x", rdna_op_name(in.op), in.mem.format,
                        in.offset);
        return false;
    }
    bool d16 = is_d16_format(in.op);
    u32 comps =
        store ? (u32)(d16 ? in.op - OP_TBUFFER_STORE_FORMAT_D16_X : in.op - OP_TBUFFER_STORE_FORMAT_X) + 1
              : (u32)(d16 ? in.op - OP_TBUFFER_LOAD_FORMAT_D16_X : in.op - OP_TBUFFER_LOAD_FORMAT_X) + 1;
    if (comps == 0 || comps > 4) {
        translator_fail(t, "%s at 0x%x: bad component count", rdna_op_name(in.op), in.offset);
        return false;
    }
    u32 total_bits = 0;
    for (u32 i = 0; i < f.channels; i++)
        total_bits += f.bits[i];
    u32 dwords = (total_bits + 31) / 32;
    bool int_fmt = f.num == MTBUF_UINT || f.num == MTBUF_SINT;
    if (store) {
        if (total_bits % 32 != 0) {
            translator_fail(t, "sub-dword %s at 0x%x", rdna_op_name(in.op), in.offset);
            return false;
        }
        // The components as stored: integer bits, or floats for the other formats.
        IrVal in_c[4];
        for (u32 i = 0; i < 4; i++) {
            if (i < comps) {
                if (d16) {
                    IrVal r = ti_vgpr(x, in.dst[0].reg + i / 2);
                    IrVal half = (i & 1) ? x.lshri(r, 16) : x.band(r, x.k(0xFFFFu));
                    in_c[i] = int_fmt ? half : x.f16tof32(half);
                } else {
                    IrVal r = ti_vgpr(x, in.dst[0].reg + i);
                    in_c[i] = int_fmt ? r : x.as_f(r);
                }
            } else {
                in_c[i] = int_fmt ? x.k(0) : x.kf(0.0f);
            }
        }
        IrVal w[4] = {x.k(0), x.k(0), x.k(0), x.k(0)};
        u32 bit_at = 0;
        for (u32 i = 0; i < f.channels; i++) {
            u32 bits = f.bits[i];
            u32 max_u = bits == 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
            s32 max_s = (s32)((1u << (bits - 1)) - 1u);
            IrVal enc;
            switch (f.num) {
            case MTBUF_FLOAT:
                // 11- and 10-bit floats are unsigned halves without the low mantissa bits (truncated).
                if (bits == 32)
                    enc = x.as_u(in_c[i]);
                else if (bits == 16)
                    enc = x.f32tof16(in_c[i]);
                else
                    enc = x.band(x.lshri(x.f32tof16(x.fmax(in_c[i], x.kf(0.0f))), 15u - bits), x.k(max_u));
                break;
            case MTBUF_UNORM:
                enc = fptoui(x, x.funary(DXOP_Round_ne, x.fmul(x.saturate(in_c[i]), x.kf((f32)max_u))));
                break;
            case MTBUF_SNORM: {
                IrVal clamped = x.fmin(x.fmax(in_c[i], x.kf(-1.0f)), x.kf(1.0f));
                IrVal scaled = x.funary(DXOP_Round_ne, x.fmul(clamped, x.kf((f32)max_s)));
                enc = x.band(ir_cast(x.m, IR_FPTOSI, IR_I32, scaled), x.k(max_u));
                break;
            }
            case MTBUF_USCALED:
                enc = x.band(f32_to_u32(x, in_c[i]), x.k(max_u));
                break;
            case MTBUF_SSCALED:
                enc = x.band(f32_to_i32(x, in_c[i]), x.k(max_u));
                break;
            default:
                enc = bits == 32 ? in_c[i] : x.band(in_c[i], x.k(max_u));
                break;
            }
            u32 dw = bit_at / 32, sh = bit_at % 32;
            w[dw] = x.bor(w[dw], x.shli(enc, sh));
            bit_at += bits;
        }
        bool guarded = guard_store && begin_exec_guard(x);
        ti_raw_store(x, handle, address, w, dword_mask(dwords));
        end_exec_guard(x, guarded);
        return true;
    }
    IrVal ret = ti_raw_load(x, handle, address, dword_mask(dwords));
    IrVal words[4];
    for (u32 i = 0; i < dwords; i++)
        words[i] = ir_extract(x.m, ret, i);
    write_mtbuf_load(x, in, f, comps, d16, words);
    return true;
}

// The components of a formatted load in format `f`, decoded from the element's dwords `words`, into the
// destination registers (`comps` of them, d16: two halves per register).
static void write_mtbuf_load(IrTranslator& x, const RdnaInst& in, const MtbufFmt& f, u32 comps, bool d16,
                             const IrVal* words) {
    bool int_fmt = f.num == MTBUF_UINT || f.num == MTBUF_SINT;
    IrVal out_c[4];
    u32 bit_at = 0;
    for (u32 i = 0; i < comps; i++) {
        if (i >= f.channels) {
            out_c[i] = x.k(i == 3 ? (int_fmt ? 1u : (d16 ? 0x3C00u : 0x3F800000u)) : 0u);
            continue;
        }
        u32 bits = f.bits[i], dw = bit_at / 32, sh = bit_at % 32;
        bit_at += bits;
        IrVal word = words[dw];
        u32 mask = bits == 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
        IrVal raw = bits == 32 ? word : x.band(x.lshri(word, sh), x.k(mask));
        IrVal sraw = bits == 32 ? word : x.ashri(x.shli(word, 32u - sh - bits), 32u - bits);
        IrVal flt = IR_NONE;
        switch (f.num) {
        case MTBUF_FLOAT:
            if (d16 && bits == 16)
                out_c[i] = raw;
            else if (bits == 32)
                flt = x.as_f(raw);
            else if (bits == 16)
                flt = x.f16tof32(raw);
            else // 11- and 10-bit floats: unsigned halves without the low mantissa bits
                flt = x.f16tof32(x.shli(raw, 15u - bits));
            break;
        case MTBUF_UNORM:
            flt = bits <= 16 ? exact_unorm(x, raw, bits) : x.fdiv(uitofp(x, raw), x.kf((f32)mask));
            break;
        case MTBUF_SNORM:
            flt =
                bits >= 2 && bits <= 17
                    ? exact_snorm(x, sraw, bits)
                    : x.fmax(x.fdiv(sitofp(x, sraw), x.kf((f32)(s32)((1u << (bits - 1)) - 1u))), x.kf(-1.0f));
            break;
        case MTBUF_USCALED:
            flt = uitofp(x, raw);
            break;
        case MTBUF_SSCALED:
            flt = sitofp(x, sraw);
            break;
        case MTBUF_UINT:
            out_c[i] = d16 ? x.band(raw, x.k(0xFFFFu)) : raw;
            break;
        case MTBUF_SINT:
            out_c[i] = d16 ? x.band(sraw, x.k(0xFFFFu)) : sraw;
            break;
        }
        if (flt != IR_NONE)
            out_c[i] = d16 ? x.f32tof16(flt) : x.as_u(flt);
    }
    if (d16) {
        for (u32 i = 0; i < comps; i += 2) {
            IrVal packed = i + 1 < comps ? x.bor(out_c[i], x.shli(out_c[i + 1], 16)) : out_c[i];
            ti_write_vgpr(x, in, in.dst[0].reg + i / 2, packed);
        }
    } else {
        for (u32 i = 0; i < comps; i++)
            ti_write_vgpr(x, in, in.dst[0].reg + i, out_c[i]);
    }
}

// A formatted access through the desktop typed view of a heap buffer descriptor in `rsrc`, at index
// `index`, of `comps` components, declared with float values or (`integer`) integer ones, as the slot's view
// holds (`element`, its ShadowElement): D3D12 requires the declared type to match the view's format, and
// integer bits travelling as floats can be flushed as denormals. 16-bit data through integer views moves as
// integers, the low 16 bits (stores sign-extend for signed views, which clamp), as console hardware does;
// through float views as halves.
enum ElementArm : u32 { ELEMENT_ARM_FLOAT, ELEMENT_ARM_INTEGER, ELEMENT_ARM_FLOAT3 };

// A formatted access through a SHADOW_ELEMENT_FLOAT3 view (a raw view of 3-channel 32-bit floats) of the
// heap buffer descriptor in `rsrc`: the element's three dwords at index * 12, a missing fourth component
// 1.0. The raw view ends where the console's range does, so elements past it read zeros and take no
// stores; the index is bounded first so that the product can't wrap back into the view.
static void emit_float3_heap_access(IrTranslator& x, const RdnaInst& in, u32 rsrc, IrVal index, u32 comps,
                                    bool store, bool d16) {
    IrVal handle = heap_view(x, rsrc, raw_shape(true));
    IrVal at = view_offset(x, rsrc, x.mul(x.umin(index, x.k(SHADER_RAW_VIEW_OFFSET_LIMIT / 12)), x.k(12)));
    if (store) {
        IrVal values[4] = {x.k(0), x.k(0), x.k(0), x.k(0)};
        for (u32 i = 0; i < 3; i++) {
            if (i >= comps)
                values[i] = x.k(0);
            else if (d16)
                values[i] = x.as_u(x.f16tof32(x.band(x.lshri(ti_vgpr(x, in.dst[0].reg + i / 2), 16 * (i & 1)),
                                                     x.k(0xFFFFu))));
            else
                values[i] = ti_vgpr(x, in.dst[0].reg + i);
        }
        bool guarded = begin_exec_guard(x);
        ti_raw_store(x, handle, at, values, 7);
        end_exec_guard(x, guarded);
        return;
    }
    IrVal ret = ti_raw_load(x, handle, at, 7);
    IrVal v[4];
    for (u32 i = 0; i < comps; i++) {
        IrVal bits = i < 3 ? ir_extract(x.m, ret, i) : x.k(0x3F800000u);
        v[i] = d16 ? x.f32tof16(x.as_f(bits)) : bits;
    }
    if (d16) {
        for (u32 i = 0; i < comps; i += 2)
            ti_write_vgpr(x, in, in.dst[0].reg + i / 2, i + 1 < comps ? x.bor(v[i], x.shli(v[i + 1], 16)) : v[i]);
    } else {
        for (u32 i = 0; i < comps; i++)
            ti_write_vgpr(x, in, in.dst[0].reg + i, v[i]);
    }
}

static void emit_typed_heap_access(IrTranslator& x, const RdnaInst& in, bool read_write, u32 rsrc,
                                   IrVal element, IrVal index, u32 comps, bool store, bool d16, ElementArm arm) {
    if (arm == ELEMENT_ARM_FLOAT3) {
        emit_float3_heap_access(x, in, rsrc, index, comps, store, d16);
        return;
    }
    bool integer = arm == ELEMENT_ARM_INTEGER;
    DxilComponentType type = integer ? DXIL_COMP_U32 : DXIL_COMP_F32;
    IrType value_type = integer ? IR_I32 : IR_F32;
    IrVal handle = heap_view(x, rsrc, view_shape(read_write, DXIL_KIND_TYPED_BUFFER, type, 4));
    if (store) {
        IrVal c[4];
        for (u32 i = 0; i < 4; i++) {
            if (i >= comps) {
                c[i] = integer ? x.k(0) : x.kf(0.0f);
            } else if (d16) {
                IrVal r = ti_vgpr(x, in.dst[0].reg + i / 2);
                IrVal half = (i & 1) ? x.lshri(r, 16) : x.band(r, x.k(0xFFFFu));
                if (integer)
                    c[i] = x.sel(x.eq(element, x.k(SHADOW_ELEMENT_SINT)), x.ashri(x.shli(half, 16u), 16u), half);
                else
                    c[i] = x.f16tof32(half);
            } else {
                IrVal r = ti_vgpr(x, in.dst[0].reg + i);
                c[i] = integer ? r : x.as_f(r);
            }
        }
        bool guarded = begin_exec_guard(x);
        IrVal args[8] = {handle, index, undef_i(x), c[0], c[1], c[2], c[3], x.k(0xF)};
        ir_dxop(x.m, DXOP_BufferStore, value_type, args, 8);
        end_exec_guard(x, guarded);
        return;
    }
    IrVal ret = x.dx(DXOP_BufferLoad, value_type, handle, index, undef_i(x));
    IrVal v[4];
    for (u32 i = 0; i < comps; i++) {
        IrVal e = ir_extract(x.m, ret, i);
        if (integer)
            v[i] = d16 ? x.band(e, x.k(0xFFFFu)) : e;
        else
            v[i] = d16 ? x.f32tof16(e) : x.as_u(e);
    }
    if (d16) {
        for (u32 i = 0; i < comps; i += 2)
            ti_write_vgpr(x, in, in.dst[0].reg + i / 2, i + 1 < comps ? x.bor(v[i], x.shli(v[i + 1], 16)) : v[i]);
    } else {
        for (u32 i = 0; i < comps; i++)
            ti_write_vgpr(x, in, in.dst[0].reg + i, v[i]);
    }
}

// Match the descriptor's actual host format (the raw/typed validation mismatch). A typed R32 view
// takes element, not byte, coordinates.
static bool emit_heap_buffer_atomic(IrTranslator& x, const RdnaInst& in, u32 rsrc, IrVal address) {
    IrModule* m = x.m;
    IrVal kind = shadow_kind_dword(x, rsrc);
    IrVal key = x.band(kind, x.k(SHADER_SHADOW_BUFFER_R32 |
                                (SHADER_SHADOW_ELEMENT_MASK << SHADER_SHADOW_ELEMENT_SHIFT)));
    IrVal slot = ti_heap_slot(x, ti_sgpr(x, rsrc));
    x.dx(DXOP_CreateHandleFromHeap, IR_VOID, slot, x.kbool(false), x.kbool(false));
    bool guarded = begin_exec_guard(x);
    IrBlock typed[2] = {ir_block(m), ir_block(m)}, raw = ir_block(m), join = ir_block(m);
    u32 cases[2] = {SHADER_SHADOW_BUFFER_R32 | (SHADOW_ELEMENT_UINT << SHADER_SHADOW_ELEMENT_SHIFT),
                    SHADER_SHADOW_BUFFER_R32 | (SHADOW_ELEMENT_SINT << SHADER_SHADOW_ELEMENT_SHIFT)};
    ir_switch(m, key, raw, cases, typed, 2);

    IrVar result = in.mem.glc ? ir_var(m, IR_I32) : 0;
    for (u32 i = 0; i < 2; i++) {
        ir_seal(m, typed[i]);
        ir_set_block(m, typed[i]);
        DxilComponentType type = i ? DXIL_COMP_I32 : DXIL_COMP_U32;
        IrVal handle = heap_view(x, rsrc, view_shape(true, DXIL_KIND_TYPED_BUFFER, type, 1));
        IrVal index = x.lshri(address, 2); // the view bias is zero for this arm
        IrVal elements = ir_extract(m, x.dx(DXOP_GetDimensions, IR_VOID, handle, undef_i(x)), 0);
        IrVal aligned = x.eq(x.band(address, x.k(3)), x.k(0));
        // Out-of-bounds atomic results are undefined in DXIL. Return zero without touching memory, and
        // never enter a CAS retry loop at a location that can't be updated.
        if (in.mem.glc)
            ir_var_write(m, result, x.k(0));
        IrBlock body = ir_block(m);
        ir_cbr(m, x.land(aligned, x.icmp(IR_ICMP_ULT, index, elements)), body, join);
        ir_seal(m, body);
        ir_set_block(m, body);
        IrVal previous = buffer_atomic(x, in, handle, index, type);
        if (previous == IR_NONE)
            return false;
        if (in.mem.glc)
            ir_var_write(m, result, previous);
        ir_br(m, join);
    }

    ir_seal(m, raw);
    ir_set_block(m, raw);
    IrVal previous = buffer_atomic(x, in, heap_view(x, rsrc, raw_shape(true)), address, DXIL_COMP_INVALID);
    if (previous == IR_NONE)
        return false;
    if (in.mem.glc)
        ir_var_write(m, result, previous);
    ir_br(m, join);
    ir_seal(m, join);
    ir_set_block(m, join);
    if (in.mem.glc)
        ti_write_vgpr(x, in, in.dst[0].reg, ir_var_read(m, result));
    end_exec_guard(x, guarded);
    return true;
}

// One access through the desktop view of a heap buffer descriptor in `rsrc` (emit_heap_buffer_access):
// formatted through a typed view (`comps` components at index `element_index`), or raw at byte `address`.
static bool emit_heap_buffer_access(IrTranslator& x, const RdnaInst& in, bool read_write, u32 rsrc,
                                    IrVal element_index, IrVal address, u32 dwords, u32 comps) {
    bool store = is_store(in.op);
    bool d16 = is_d16_format(in.op);
    if (comps) {
        // Through a view of the type of value the slot's view holds (see SHADER_SHADOW_ELEMENT_SHIFT): in an
        // element region's arm (the block driver puts them there, element_access) the arm's type, else one
        // uniform branch, the arms annotating one handle made where it dominates them.
        IrVal element = shadow_element(x, rsrc);
        if (x.element_forced) {
            emit_typed_heap_access(x, in, read_write, rsrc, element, element_index, comps, store, d16,
                                   x.element_float3 ? ELEMENT_ARM_FLOAT3
                                   : x.element_integer ? ELEMENT_ARM_INTEGER
                                                       : ELEMENT_ARM_FLOAT);
            return true;
        }
        x.dx(DXOP_CreateHandleFromHeap, IR_VOID, ti_heap_slot(x, ti_sgpr(x, rsrc)), x.kbool(false),
             x.kbool(false));
        // Lazy VGPR writes stay out of the arms (as in emit_element_run): one arm's would stand for the
        // others' at the join, where it doesn't dominate.
        ti_flush_lazy_vgprs(x);
        IrBlock arms[3] = {ir_block(x.m), ir_block(x.m), ir_block(x.m)}, join = ir_block(x.m);
        u32 cases[2] = {SHADOW_ELEMENT_FLOAT, SHADOW_ELEMENT_FLOAT3};
        IrBlock targets[2] = {arms[ELEMENT_ARM_FLOAT], arms[ELEMENT_ARM_FLOAT3]};
        ir_switch(x.m, element, arms[ELEMENT_ARM_INTEGER], cases, targets, 2);
        for (u32 a = 0; a < 3; a++)
            ir_seal(x.m, arms[a]);
        for (u32 a = 0; a < 3; a++) {
            ir_set_block(x.m, arms[a]);
            emit_typed_heap_access(x, in, read_write, rsrc, element, element_index, comps, store, d16,
                                   (ElementArm)a);
            ti_flush_lazy_vgprs(x);
            ir_br(x.m, join);
        }
        ir_seal(x.m, join);
        ir_set_block(x.m, join);
        return true;
    }
    if (is_buffer_atomic(in.op))
        return emit_heap_buffer_atomic(x, in, rsrc, address);
    IrVal handle = heap_view(x, rsrc, raw_shape(read_write));
    if (in.enc == ENC_MTBUF)
        return emit_mtbuf_access(x, in, handle, address, store, true);
    if (store) {
        IrVal values[4];
        for (u32 i = 0; i < dwords; i++)
            values[i] = ti_vgpr(x, in.dst[0].reg + i);
        bool guarded = begin_exec_guard(x);
        ti_raw_store(x, handle, address, values, dword_mask(dwords));
        end_exec_guard(x, guarded);
        return true;
    }
    write_loaded(x, in, in.dst[0].reg, ti_raw_load(x, handle, address, dword_mask(dwords)), dwords);
    return true;
}

// A buffer load through a descriptor known only at run time (see emit_directory_buffer in
// translate_memory.cpp).
static bool emit_directory_buffer(IrTranslator& x, const RdnaInst& in) {
    u32 rsrc = in.src[1].reg, vaddr = in.src[0].reg, dwords = buffer_dwords(in);
    // A formatted load (its format in the instruction) reads its element's dwords, then decodes them.
    MtbufFmt f = {};
    u32 comps = 0;
    bool d16 = false, formatted = in.enc == ENC_MTBUF;
    if (formatted) {
        if (!mtbuf_format_info(in.mem.format, &f)) {
            translator_fail(x.t, "%s with unsupported format %u at 0x%x", rdna_op_name(in.op), in.mem.format,
                            in.offset);
            return false;
        }
        d16 = is_d16_format(in.op);
        comps = (u32)(d16 ? in.op - OP_TBUFFER_LOAD_FORMAT_D16_X : in.op - OP_TBUFFER_LOAD_FORMAT_X) + 1;
        u32 bits = 0;
        for (u32 i = 0; i < f.channels; i++)
            bits += f.bits[i];
        dwords = (bits + 31) / 32;
        if (comps == 0 || comps > 4 || dwords == 0 || dwords > 4) {
            translator_fail(x.t, "%s at 0x%x: bad component count", rdna_op_name(in.op), in.offset);
            return false;
        }
    }
    u32 voffset_reg = vaddr + (in.mem.idxen ? 1 : 0);
    RuntimeDescriptor d = runtime_descriptor(x, rsrc);
    IrVal index = in.mem.idxen ? ti_vgpr_data(x, vaddr) : x.k(0);
    IrVal voffset = in.mem.offen ? ti_vgpr_data(x, voffset_reg) : x.k(0);
    IrVal o = x.add(x.add(voffset, x.k((u32)in.mem.offset)), soffset(x, in, 2));
    IrVal b = x.add(x.mul(index, d.stride), o);
    IrVal lo, hi;
    address_sum(x, d.lo, d.hi, 0, b, &lo, &hi);
    IrVal raw = x.eq(d.oob, x.k(3)), unchecked = x.eq(d.oob, x.k(2)), index_only = x.eq(d.oob, x.k(1));
    IrVal index_ok = x.icmp(IR_ICMP_ULT, index, d.records);
    IrVal in_range[4], values[4];
    for (u32 i = 0; i < dwords; i++) {
        IrVal end = x.k(4 * (i + 1));
        IrVal structured = x.land(index_ok, x.lor(index_only, x.icmp(IR_ICMP_ULE, x.add(o, end), d.stride)));
        in_range[i] = x.sel(raw, x.icmp(IR_ICMP_ULE, x.add(b, end), d.records),
                            x.sel(unchecked, x.ne(d.records, x.k(0)), structured));
    }
    directory_read_dwords(x, lo, hi, dwords, in_range, ti_exec_cond(x), values);
    if (formatted) {
        write_mtbuf_load(x, in, f, comps, d16, values);
        return true;
    }
    for (u32 i = 0; i < dwords; i++)
        ti_write_vgpr(x, in, in.dst[0].reg + i, values[i]);
    return true;
}

// The byte offset of an indexed access through the heap buffer descriptor in `rsrc` (index * stride +
// offset), checked against the console's bounds as emit_directory_buffer checks them: out of range, an
// offset past every desktop view (SHADER_RAW_VIEW_OFFSET_LIMIT), so loads read 0 and stores and atomics
// do nothing, as on console. The desktop view alone isn't enough: a structured buffer's view is records *
// stride bytes, so an offset past the stride would reach the next record, and index * stride wraps at 32
// bits back into the view. OOB_SELECT (dword 3) picks the check: 0 the index against the records and the
// offset against the stride, 1 the index only, 2 none but an empty buffer, 3 the byte offset against the
// records. The record's first byte decides (formatted accesses may be narrower than a dword); the desktop
// view bounds the rest. A stride of 0 (which the shadow gives raw views, with OOB_SELECT 0 and records in
// bytes) checks the byte offset.
static IrVal indexed_offset(IrTranslator& x, u32 rsrc, IrVal index, IrVal stride, IrVal offset,
                            bool oob_zero) {
    IrVal records = ti_sgpr_data(x, rsrc + 2);
    // index * stride + offset must not wrap past 32 bits. The stride has 14 bits, so the product's high
    // half is zero exactly when (index_hi * stride + (index_lo * stride >> 16)) fits in 16 bits; the add
    // wraps exactly when the sum ends below the offset. 32-bit math only: NVIDIA's compiler refuses some
    // programs (E_OUTOFMEMORY) whose bounds used a 64-bit product here.
    IrVal low = x.mul(x.band(index, x.k(0xFFFFu)), stride);
    IrVal high = x.add(x.mul(x.lshri(index, 16), stride), x.lshri(low, 16));
    IrVal b = x.add(x.mul(index, stride), offset);
    IrVal fits = x.land(x.eq(x.lshri(high, 16), x.k(0)), x.icmp(IR_ICMP_UGE, b, offset));
    IrVal stride_zero = x.eq(stride, x.k(0));
    IrVal lhs, off_ok;
    if (oob_zero) {
        // Heap descriptors written by shadow_buffer_descriptor() / NATIVE_CBV_FORMAT_BITS always have
        // OOB_SELECT == 0 (dword 3 == 0x0002403C): skip the dword-3 shadow load and 4-mode decode.
        lhs = x.sel(stride_zero, b, index);
        off_ok = x.lor(stride_zero, x.icmp(IR_ICMP_ULT, offset, stride));
    } else {
        // Collapse all 4 OOB_SELECT modes + stride==0 into one `lhs < records_eff` compare so scalar mode
        // bits never build nested `select i1` chains that lower to VGPR 0/-1 masks and cross-pipe waits:
        //   stride==0 || oob==3: b < records
        //   stride!=0 && oob==2: 0 < records   (records != 0)
        //   stride!=0 && oob==1: index < records
        //   stride!=0 && oob==0: index < records && offset < stride
        IrVal oob = x.band(x.lshri(ti_sgpr_data(x, rsrc + 3), 28), x.k(3));
        IrVal use_bytes = x.lor(stride_zero, x.eq(oob, x.k(3)));
        lhs = x.sel(use_bytes, b, x.sel(x.eq(oob, x.k(2)), x.k(0), index));
        off_ok = x.lor(x.lor(stride_zero, x.ne(oob, x.k(0))), x.icmp(IR_ICMP_ULT, offset, stride));
    }
    IrVal records_eff = x.sel(off_ok, records, x.k(0));
    IrVal ok = x.land(fits, x.icmp(IR_ICMP_ULT, lhs, records_eff));
    return x.sel(ok, b, x.k(SHADER_RAW_VIEW_OFFSET_LIMIT));
}

static bool emit_buffer(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    if (in.op == OP_BUFFER_GL0_INV || in.op == OP_BUFFER_GL1_INV) {
        ti_emit_cache_invalidation(x);
        return true;
    }
    u32 rsrc = in.src[1].reg;
    Tag lo = sgpr_tag(t, rsrc), hi = sgpr_tag(t, rsrc + 1);
    if (tag_kind(lo) == TAG_VB_DESC) {
        if (!vertex_descriptor_whole(t, in))
            return false;
        return ti_emit_vertex_fetch(x, in, tag_payload(lo)); // vertex shaders only (fails elsewhere)
    }
    if (in.mem.lds || in.mem.tfe) {
        translator_fail(t, "buffer access with LDS or TFE at 0x%x", in.offset);
        return false;
    }
    bool store = is_store(in.op);
    bool format = is_format_access(in.op);
    bool d16 = is_d16_format(in.op);
    bool atomic = is_buffer_atomic(in.op);
    u32 dwords = store ? in.src[1].count : buffer_dwords(in);
    if (store)
        dwords = (u32)((in.op >= OP_TBUFFER_STORE_FORMAT_D16_X)  ? in.op - OP_TBUFFER_STORE_FORMAT_D16_X + 1
                       : (in.op >= OP_TBUFFER_STORE_FORMAT_X)    ? in.op - OP_TBUFFER_STORE_FORMAT_X + 1
                       : (in.op >= OP_BUFFER_STORE_FORMAT_D16_X) ? in.op - OP_BUFFER_STORE_FORMAT_D16_X + 1
                       : (in.op <= OP_BUFFER_STORE_FORMAT_XYZW)  ? in.op - OP_BUFFER_STORE_FORMAT_X + 1
                       : in.op == OP_BUFFER_STORE_DWORDX2        ? 2
                       : in.op == OP_BUFFER_STORE_DWORDX3        ? 3
                       : in.op == OP_BUFFER_STORE_DWORDX4        ? 4
                                                                 : 1);
    bool sub_dword = (in.op >= OP_BUFFER_LOAD_UBYTE && in.op <= OP_BUFFER_LOAD_SSHORT) ||
                     (in.op >= OP_BUFFER_STORE_BYTE && in.op <= OP_BUFFER_STORE_SHORT_D16_HI) ||
                     (in.op >= OP_BUFFER_LOAD_UBYTE_D16 && in.op <= OP_BUFFER_LOAD_SHORT_D16_HI);
    if (sub_dword || (in.op >= OP_BUFFER_ATOMIC_FCMPSWAP && in.op <= OP_BUFFER_ATOMIC_FMAX)) {
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
    if (dwords == 0 || dwords > 4) {
        translator_fail(t, "%s at 0x%x with %u data registers", rdna_op_name(in.op), in.offset, dwords);
        return false;
    }
    u32 vaddr = in.src[0].reg;
    u32 voffset_reg = vaddr + (in.mem.idxen ? 1 : 0);
    IrVal index = in.mem.idxen ? ti_vgpr_data(x, vaddr) : x.k(0);
    IrVal voffset = in.mem.offen ? ti_vgpr_data(x, voffset_reg) : x.k(0);

    if (tag_kind(hi) == TAG_ROOT_HI) {
        if (format && in.enc != ENC_MTBUF) {
            translator_fail(t, "formatted access to a root buffer at 0x%x", in.offset);
            return false;
        }
        u32 parameter = tag_payload(hi);
        bool read_write = t.info->parameters[parameter].kind == USER_DATA_ROOT_UAV;
        if (atomic && !read_write) {
            translator_fail(t, "atomic on a read-only root buffer at 0x%x", in.offset);
            return false;
        }
        if (store && !read_write) {
            translator_fail(t, "store to a read-only root buffer at 0x%x", in.offset);
            return false;
        }
        // Stride comes from the descriptor's second dword, which the program built itself. Root views
        // aren't bounds-checked: the access, loads too, runs in the lanes of EXEC only.
        IrVal offset = x.add(x.add(voffset, x.k((u32)in.mem.offset)), soffset(x, in, 2));
        IrVal stride = x.band(x.lshri(ti_sgpr(x, rsrc + 1), 16), x.k(0x3FFFu));
        IrVal a = x.add(x.add(ti_sgpr(x, rsrc), x.mul(index, stride)), offset);
        IrVal handle = ti_root_handle(x, parameter);
        IrVal values[4];
        if (store && !atomic && in.enc != ENC_MTBUF)
            for (u32 i = 0; i < dwords; i++)
                values[i] = ti_vgpr(x, in.dst[0].reg + i);
        bool guarded = begin_exec_guard(x);
        bool ok = true;
        if (atomic) {
            IrVal old = buffer_atomic(x, in, handle, a, DXIL_COMP_INVALID);
            ok = old != IR_NONE;
            if (ok && in.mem.glc)
                ti_write_vgpr(x, in, in.dst[0].reg, old);
        } else if (in.enc == ENC_MTBUF)
            ok = emit_mtbuf_access(x, in, handle, a, store, false);
        else if (store)
            ti_raw_store(x, handle, a, values, dword_mask(dwords));
        else
            write_loaded(x, in, in.dst[0].reg, ti_raw_load(x, handle, a, dword_mask(dwords)), dwords);
        end_exec_guard(x, guarded);
        return ok;
    }
    // Loads through a descriptor the program put together read its memory through the address directory;
    // formatted ones only with their format in the instruction (tbuffer), not the descriptor's.
    bool directory = !store && !atomic && (!format || in.enc == ENC_MTBUF) && descriptor_readable(t, rsrc);
    if (tag_kind(lo) == TAG_HEAP && (tag_payload(lo) & 1) == HEAP_RESOURCES) {
        bool typed = format && in.enc != ENC_MTBUF; // through a typed desktop view
        DescriptorOrigin origin =
            descriptor_origin(t, rsrc, 4, HEAP_RESOURCES, buffer_fields_unused(typed, in.mem.idxen));
        if (origin != ORIGIN_HEAP && directory)
            return emit_directory_buffer(x, in);
        if (origin != ORIGIN_HEAP) {
            translator_fail(t, "%s at 0x%x through a buffer descriptor %s", rdna_op_name(in.op), in.offset,
                            origin_text(origin));
            return false;
        }
        ViewAccess access = VIEW_READ_WRITE; // every buffer view is one (see ShadowViewKind)
        u32 comps = 0;
        IrVal address = IR_NONE;
        if (typed) {
            const RdnaOperand& so = in.src[2];
            bool no_soffset = (so.kind == OPND_SPECIAL && so.reg == SRC_NULL) ||
                              (so.kind == OPND_INLINE && so.reg == SRC_ZERO);
            if (in.mem.offen || in.mem.offset || !no_soffset) {
                translator_fail(t, "%s with an offset or format at 0x%x", rdna_op_name(in.op), in.offset);
                return false;
            }
            comps =
                store
                    ? dwords
                    : (u32)(d16 ? in.op - OP_BUFFER_LOAD_FORMAT_D16_X : in.op - OP_BUFFER_LOAD_FORMAT_X) + 1;
            if (comps == 0 || comps > 4) {
                translator_fail(t, "%s at 0x%x: bad component count", rdna_op_name(in.op), in.offset);
                return false;
            }
        } else {
            // Indexed: the console's stride, from the descriptor's second dword as the program has it
            // (the shadow's copy of the slot's while it is unchanged), and the console's bounds.
            IrVal offset = x.add(x.add(voffset, x.k((u32)in.mem.offset)), soffset(x, in, 2));
            IrVal stride =
                in.mem.idxen ? x.band(x.lshri(ti_sgpr_data(x, rsrc + 1), 16), x.k(0x3FFFu)) : x.k(0);
            IrVal b;
            if (in.mem.idxen && buffer_bounds_readable(t, rsrc)) {
                bool oob_zero = descriptor_origin(t, rsrc, 4, HEAP_RESOURCES, 0) == ORIGIN_HEAP;
                b = indexed_offset(x, rsrc, index, stride, offset, oob_zero);
            } else
                b = x.add(x.mul(index, stride), offset);
            address = view_offset(x, rsrc, b);
        }
        if (store || atomic)
            note_read_only_store(x, rsrc, in.offset);
        for (ViewPass v = view_begin(x, access, rsrc); view_next(x, v);)
            if (!emit_heap_buffer_access(x, in, v.read_write, rsrc, index, address, dwords, comps))
                return false;
        return !t.failed;
    }
    if (!store && !atomic && !format && tag_kind(lo) == TAG_PC) {
        s32 pool = register_pc_pool(t, rsrc);
        if (pool >= 0) {
            IrVal offset = x.add(x.add(voffset, x.k((u32)in.mem.offset)), soffset(x, in, 2));
            IrVal stride = x.band(x.lshri(ti_sgpr(x, rsrc + 1), 16), x.k(0x3FFFu));
            IrVal values[4];
            if (!pc_values(x, in, pool, x.lshri(x.add(x.mul(index, stride), offset), 2), dwords, values))
                return false;
            for (u32 i = 0; i < dwords; i++)
                ti_write_vgpr(x, in, in.dst[0].reg + i, values[i]);
            return true;
        }
        pool = reads_code_pool(t, rsrc) ? register_code_pool(t) : -1;
        if (pool >= 0) {
            IrVal offset = x.add(x.add(voffset, x.k((u32)in.mem.offset)), soffset(x, in, 2));
            IrVal stride = x.band(x.lshri(ti_sgpr_data(x, rsrc + 1), 16), x.k(0x3FFFu));
            IrVal values[4];
            if (!code_pool_values(x, in, pool, rsrc, x.add(x.mul(index, stride), offset), dwords, values))
                return false;
            for (u32 i = 0; i < dwords; i++)
                ti_write_vgpr(x, in, in.dst[0].reg + i, values[i]);
            return true;
        }
    }
    // A descriptor the program put together: its memory through the address directory.
    if (directory)
        return emit_directory_buffer(x, in);
    DescriptorOrigin origin = descriptor_origin(t, rsrc, 4, HEAP_RESOURCES);
    if (origin == ORIGIN_MODIFIED || origin == ORIGIN_MIXED) {
        translator_fail(t, "%s at 0x%x through a buffer descriptor %s", rdna_op_name(in.op), in.offset,
                        origin_text(origin));
    } else {
        char why[96];
        describe_tag_loss(t, false, rsrc, why, sizeof(why));
        translator_fail(t, "%s at 0x%x through a descriptor the translator cannot place%s",
                        rdna_op_name(in.op), in.offset, why);
    }
    return false;
}

// --- images ------------------------------------------------------------------------------------------

// Image address registers (see ImageAddress in translate_memory.cpp). With 16-bit addresses, components
// after the first `unpacked` share registers two by two (low half first); the bias among the unpacked ones
// is a half in the low 16 bits of its register.
struct ImageAddress {
    u32 regs[16];
    u32 unpacked;
    s32 half_at; // the bias component, or -1
    bool a16;
};

// Component `i` as i32 bits.
static IrVal address_bits(IrTranslator& x, const ImageAddress& a, s32 i) {
    if (!a.a16 || (u32)i < a.unpacked)
        return ti_vgpr_data(x, a.regs[i]);
    u32 j = (u32)i - a.unpacked;
    IrVal reg = ti_vgpr_data(x, a.regs[a.unpacked + j / 2]);
    return j & 1 ? x.lshri(reg, 16) : x.band(reg, x.k(0xFFFFu));
}

// Component `i` as an f32.
static IrVal address_value(IrTranslator& x, const ImageAddress& a, s32 i) {
    if (a.a16 && i == a.half_at)
        return x.f16tof32(ti_vgpr_data(x, a.regs[i]));
    if (!a.a16 || (u32)i < a.unpacked)
        return x.as_f(address_bits(x, a, i));
    return x.f16tof32(address_bits(x, a, i));
}

// The layout of an image instruction's address and what it does (emit_image's locals).
struct ImageAccess {
    ImageForm form;
    ImageAddress addr;
    u32 coords, coord_at, grads;
    s32 offset_at, bias_at, compare_at, lod_at, clamp_at, grad_at;
    s32 offset[3]; // texel offsets (form.offset)
};

// Cube coordinates (cube_coord, cube_grad in the HLSL preamble): console cube sampling takes face
// coordinates (s, t in [1, 2] across the face, then slice * 8 + face), desktop a direction.
static IrVal cube_face(IrTranslator& x, IrVal f) {
    return fptoui(x, x.funary(DXOP_Round_ne, x.fmax(f, x.kf(0.0f))));
}

// The face's plane at face coordinates (sc, tc) for face `id` (0..5).
static void cube_plane(IrTranslator& x, IrVal id, IrVal sc, IrVal tc, IrVal out[3]) {
    IrVal zero = x.kf(0.0f);
    IrVal nsc = x.fneg(sc), ntc = x.fneg(tc);
    out[0] = x.sel(x.icmp(IR_ICMP_ULT, id, x.k(2)), zero, x.sel(x.eq(id, x.k(5)), nsc, sc));
    out[1] = x.sel(x.lor(x.eq(id, x.k(2)), x.eq(id, x.k(3))), zero, ntc);
    out[2] =
        x.sel(x.eq(id, x.k(0)), nsc,
              x.sel(x.eq(id, x.k(1)), sc, x.sel(x.eq(id, x.k(2)), tc, x.sel(x.eq(id, x.k(3)), ntc, zero))));
}

// The direction and cube index (c[0..3]) for face coordinates s, t and face.
static void cube_coord(IrTranslator& x, IrVal s, IrVal tc, IrVal face, IrVal c[4]) {
    IrVal f = cube_face(x, face);
    IrVal id = x.umin(x.band(f, x.k(7)), x.k(5));
    IrVal plane[3];
    cube_plane(x, id, x.fsub(x.fmul(x.kf(2.0f), s), x.kf(3.0f)), x.fsub(x.fmul(x.kf(2.0f), tc), x.kf(3.0f)),
               plane);
    IrVal m = x.sel(x.nonzero(x.band(id, x.k(1))), x.kf(-1.0f), x.kf(1.0f));
    IrVal zero = x.kf(0.0f);
    IrVal major[3] = {
        x.sel(x.icmp(IR_ICMP_ULT, id, x.k(2)), m, zero),
        x.sel(x.land(x.icmp(IR_ICMP_UGE, id, x.k(2)), x.icmp(IR_ICMP_ULT, id, x.k(4))), m, zero),
        x.sel(x.icmp(IR_ICMP_UGE, id, x.k(4)), m, zero)};
    for (u32 i = 0; i < 3; i++)
        c[i] = x.fadd(major[i], plane[i]);
    c[3] = uitofp(x, x.lshri(f, 3));
}

// Face-space gradients (ds, dt per screen axis) in the plane of the face.
static void cube_grad(IrTranslator& x, IrVal face, IrVal ds, IrVal dt, IrVal out[3]) {
    IrVal id = x.umin(x.band(cube_face(x, face), x.k(7)), x.k(5));
    cube_plane(x, id, x.fmul(x.kf(2.0f), ds), x.fmul(x.kf(2.0f), dt), out);
}

// The sampler of a sampling instruction (emit_sampler): a static sampler for a descriptor made of
// constants, the heap's sampler for one loaded from a sampler table. IR_NONE after failing translation.
static IrVal sampler_handle(IrTranslator& x, const RdnaInst& in, bool compare) {
    Translator& t = x.t;
    u32 samp = in.src[2].reg;
    DescriptorOrigin origin = descriptor_origin(t, samp, 4, HEAP_SAMPLERS);
    if (origin == ORIGIN_CONSTANT) {
        u32 words[4];
        for (u32 i = 0; i < 4; i++)
            sgpr_constant(t.tags, samp + i, &words[i]);
        s32 index = inline_sampler(t, in, words, compare);
        return index < 0 ? IR_NONE : ti_inline_sampler(x, (u32)index, compare);
    }
    if (origin == ORIGIN_HEAP)
        return ti_heap_sampler(x, x.lshri(ti_sgpr(x, samp), 4), compare, false);
    // A constant sampler on the paths where the program sets it, a mask or plain data where it doesn't
    // (see TagState::sampler_known): the constant is the only sampler the register can be.
    u32 words[4];
    bool known = true;
    for (u32 i = 0; i < 4; i++)
        known &= sampler_constant(t.tags, samp + i, &words[i]);
    if (known) {
        s32 index = inline_sampler(t, in, words, compare);
        return index < 0 ? IR_NONE : ti_inline_sampler(x, (u32)index, compare);
    }
    translator_fail(t, "%s at 0x%x with a sampler %s", rdna_op_name(in.op), in.offset, origin_text(origin));
    return IR_NONE;
}

// Coordinates for sampling: the address' (float), or a cube's direction and index; undef past them.
static void sample_coords(IrTranslator& x, const RdnaInst& in, const ImageAccess& a, IrVal c[4]) {
    if (in.mem.dim == DIM_CUBE) {
        cube_coord(x, address_value(x, a.addr, (s32)a.coord_at),
                   address_value(x, a.addr, (s32)a.coord_at + 1),
                   address_value(x, a.addr, (s32)a.coord_at + 2), c);
        return;
    }
    for (u32 i = 0; i < 4; i++)
        c[i] = i < a.coords ? address_value(x, a.addr, (s32)(a.coord_at + i)) : undef_f(x);
}

// Texel offset arguments as DXC passes them: the offset (0 without one) per gradient dimension, undef
// past them and on cubes (which take none).
static void offset_args(IrTranslator& x, const RdnaInst& in, const ImageAccess& a, IrVal o[3]) {
    for (u32 i = 0; i < 3; i++)
        o[i] = in.mem.dim != DIM_CUBE && i < a.grads ? x.k((u32)a.offset[i]) : undef_i(x);
}

// The calls that sample with a sampler: their common arguments, then the variant's.
static IrVal sample_call(IrTranslator& x, DxilOpcode op, IrVal tex, IrVal smp, const IrVal c[4],
                         const IrVal o[3], const IrVal* extra, u32 extra_count) {
    IrVal args[18] = {tex, smp, c[0], c[1], c[2], c[3], o[0], o[1], o[2]};
    for (u32 i = 0; i < extra_count; i++)
        args[9 + i] = extra[i];
    return ir_dxop(x.m, op, IR_F32, args, 9 + extra_count);
}

static IrVal calculate_lod(IrTranslator& x, IrVal tex, IrVal smp, const IrVal c[3], bool clamped) {
    IrVal args[6] = {tex, smp, c[0], c[1], c[2], x.kbool(clamped)};
    return ir_dxop(x.m, DXOP_CalculateLOD, IR_F32, args, 6);
}

// Sampling and gathers from the view's most detailed mip (the sample branch of emit_image) through `tex`:
// the four floats of the result in r[], or for a gather through an `integer` view (a uint handle), the
// four integers. False after failing translation.
static bool emit_sample(IrTranslator& x, const RdnaInst& in, const ImageAccess& a, IrVal tex, bool integer,
                        IrVal r[4]) {
    Translator& t = x.t;
    const ImageForm& form = a.form;
    const ImageAddress& addr = a.addr;
    IrVal smp = sampler_handle(x, in, form.compare);
    if (smp == IR_NONE)
        return false;
    IrVal c[4], o[3];
    sample_coords(x, in, a, c);
    offset_args(x, in, a, o);
    bool cube = in.mem.dim == DIM_CUBE;
    bool implicit_lod_ok = implicit_lod_usable(t);
    IrVal none = undef_f(x); // no clamp
    IrVal ret = IR_NONE;
    bool splat = false; // comparisons: one result for all four
    if (form.gather) {
        if (form.lod || form.bias || form.grad || form.clamp) {
            translator_fail(t, "%s variant at 0x%x", rdna_op_name(in.op), in.offset);
            return false;
        }
        u32 channel = in.mem.dmask & 2 ? 1 : in.mem.dmask & 4 ? 2 : in.mem.dmask & 8 ? 3 : 0;
        IrVal args[11] = {tex, smp, c[0], c[1], c[2], c[3], o[0], o[1], x.k(channel)};
        if (form.compare) {
            args[8] = x.k(0); // the red channel compared
            args[9] = address_value(x, addr, a.compare_at);
            ret = ir_dxop(x.m, DXOP_TextureGatherCmp, IR_F32, args, 10);
        } else {
            ret = ir_dxop(x.m, DXOP_TextureGather, integer ? IR_I32 : IR_F32, args, 9);
        }
    } else if (form.compare) {
        // Comparisons with an explicit LOD, bias or gradients need shader model 6.7/6.8 on desktop: those
        // variants fail. Without usable derivatives the plain one samples level 0.
        IrVal ref = address_value(x, addr, a.compare_at);
        bool plain = !form.lod && !form.bias && !form.grad && !form.clamp;
        splat = true;
        if (form.lod_zero || (plain && !implicit_lod_ok)) {
            ret = sample_call(x, DXOP_SampleCmpLevelZero, tex, smp, c, o, &ref, 1);
        } else if (plain) {
            IrVal extra[2] = {ref, none};
            ret = sample_call(x, DXOP_SampleCmp, tex, smp, c, o, extra, 2);
        }
    } else if (form.lod_zero || (!form.lod && !form.grad && !implicit_lod_ok)) {
        // Without usable derivatives the LOD is the bias alone, at least the clamp.
        IrVal level = form.bias && !form.lod_zero ? address_value(x, addr, a.bias_at) : x.kf(0.0f);
        if (form.clamp && !form.lod_zero)
            level = x.fmax(level, address_value(x, addr, a.clamp_at));
        ret = sample_call(x, DXOP_SampleLevel, tex, smp, c, o, &level, 1);
    } else if (form.lod) {
        IrVal level = address_value(x, addr, a.lod_at);
        ret = sample_call(x, DXOP_SampleLevel, tex, smp, c, o, &level, 1);
    } else if (form.bias) {
        IrVal extra[2] = {address_value(x, addr, a.bias_at),
                          form.clamp ? address_value(x, addr, a.clamp_at) : none};
        ret = sample_call(x, DXOP_SampleBias, tex, smp, c, o, extra, 2);
    } else if (form.grad) {
        IrVal dx[3], dy[3];
        if (cube) {
            IrVal face = address_value(x, addr, (s32)a.coord_at + 2);
            cube_grad(x, face, address_value(x, addr, a.grad_at), address_value(x, addr, a.grad_at + 1), dx);
            cube_grad(x, face, address_value(x, addr, a.grad_at + 2), address_value(x, addr, a.grad_at + 3),
                      dy);
        } else {
            for (u32 i = 0; i < 3; i++) {
                dx[i] = i < a.grads ? address_value(x, addr, a.grad_at + (s32)i) : undef_f(x);
                dy[i] = i < a.grads ? address_value(x, addr, a.grad_at + (s32)(a.grads + i)) : undef_f(x);
            }
        }
        IrVal extra[7] = {
            dx[0], dx[1], dx[2], dy[0], dy[1], dy[2], form.clamp ? address_value(x, addr, a.clamp_at) : none};
        ret = sample_call(x, DXOP_SampleGrad, tex, smp, c, o, extra, 7);
    } else {
        IrVal clamp = form.clamp ? address_value(x, addr, a.clamp_at) : none;
        ret = sample_call(x, DXOP_Sample, tex, smp, c, o, &clamp, 1);
    }
    if (ret == IR_NONE) {
        translator_fail(t, "%s variant at 0x%x", rdna_op_name(in.op), in.offset);
        return false;
    }
    for (u32 i = 0; i < 4; i++)
        r[i] = ir_extract(x.m, ret, splat ? 0 : i);
    return true;
}

// A gather that picks a mip (emit_gather_at_mip): four point samples at the centres of the 2x2 texels the
// console gathers from that mip, keeping the sampler's address modes and border. r[] gets the result.
static bool emit_gather_at_mip(IrTranslator& x, const RdnaInst& in, const ImageAccess& a, IrVal tex,
                               IrVal r[4]) {
    Translator& t = x.t;
    const RdnaMemory& m = in.mem;
    const ImageForm& form = a.form;
    const ImageAddress& addr = a.addr;
    if (form.compare) {
        translator_fail(t, "%s at 0x%x: a comparing gather from a mip it picks", rdna_op_name(in.op),
                        in.offset);
        return false;
    }
    if (m.dim != DIM_2D && m.dim != DIM_2D_ARRAY) {
        translator_fail(t, "%s at 0x%x of dimension %u", rdna_op_name(in.op), in.offset, m.dim);
        return false;
    }
    bool array = m.dim == DIM_2D_ARRAY;
    // A sampler made of constants applies its bias and LOD clamps here, to pick the mip; the taps go
    // through a copy without them (and without filtering). A heap sampler is used as it is: exact unless
    // it biases or clamps the LOD itself, which translated code can't see.
    u32 samp = in.src[2].reg;
    DescriptorOrigin origin = descriptor_origin(t, samp, 4, HEAP_SAMPLERS);
    InlineSampler constant = {};
    IrVal smp;
    if (origin == ORIGIN_CONSTANT) {
        u32 words[4];
        for (u32 i = 0; i < 4; i++)
            sgpr_constant(t.tags, samp + i, &words[i]);
        const char* why = nullptr;
        if (!decode_sampler(words, false, &constant, &why)) {
            translator_fail(t, "%s at 0x%x with a constant sampler using %s", rdna_op_name(in.op), in.offset,
                            why);
            return false;
        }
        InlineSampler tap = constant;
        tap.filter = 0; // point min, mag and mip filters, no min/max reduction
        tap.max_anisotropy = 1;
        tap.mip_bias = 0.0f;
        tap.min_lod = 0.0f;
        tap.max_lod = 3.402823466e+38f;
        tap.unnormalized = false; // taps are placed in normalized coordinates
        s32 index = add_inline_sampler(t, tap, false);
        if (index < 0)
            return false;
        smp = ti_inline_sampler(x, (u32)index, false);
    } else if (origin == ORIGIN_HEAP) {
        smp = ti_heap_sampler(x, x.lshri(ti_sgpr(x, samp), 4), false, false);
    } else {
        translator_fail(t, "%s at 0x%x with a sampler %s", rdna_op_name(in.op), in.offset,
                        origin_text(origin));
        return false;
    }
    IrVal u = address_value(x, addr, (s32)a.coord_at), v = address_value(x, addr, (s32)a.coord_at + 1);
    IrVal level;
    if (form.lod) {
        level = address_value(x, addr, a.lod_at);
    } else {
        IrVal uv[3] = {u, v, undef_f(x)};
        level = implicit_lod_usable(t) ? calculate_lod(x, tex, smp, uv, false) : x.kf(0.0f);
        if (form.bias)
            level = x.fadd(level, address_value(x, addr, a.bias_at));
    }
    if (origin == ORIGIN_CONSTANT)
        level = x.fmin(x.fmax(x.fadd(level, x.kf(constant.mip_bias)), x.kf(constant.min_lod)),
                       x.kf(constant.max_lod));
    if (form.clamp)
        level = x.fmax(level, address_value(x, addr, a.clamp_at));
    // The mip: the level rounded, within the view's mips.
    IrVal levels = ir_extract(x.m, x.dx(DXOP_GetDimensions, IR_VOID, tex, x.k(0)), 3);
    IrVal last = uitofp(x, x.sub(x.umax(levels, x.k(1)), x.k(1)));
    IrVal rounded = x.funary(DXOP_Round_ni, x.fadd(level, x.kf(0.5f)));
    IrVal mip = fptoui(x, x.fmin(x.fmax(rounded, x.kf(0.0f)), last));
    IrVal size = x.dx(DXOP_GetDimensions, IR_VOID, tex, mip);
    IrVal sz[2] = {uitofp(x, ir_extract(x.m, size, 0)), uitofp(x, ir_extract(x.m, size, 1))};
    // The top-left texel of the footprint (texel coordinates of its centre); unnormalized coordinates are
    // in texels already, and keep to mip 0 (see decode_sampler).
    IrVal uvs[2] = {u, v};
    IrVal b[2];
    for (u32 i = 0; i < 2; i++) {
        IrVal texels = constant.unnormalized ? uvs[i] : x.fmul(uvs[i], sz[i]);
        b[i] = x.fadd(x.funary(DXOP_Round_ni, x.fsub(texels, x.kf(0.5f))), x.kf((f32)a.offset[i] + 0.5f));
    }
    IrVal slice = array ? address_value(x, addr, (s32)a.coord_at + 2) : undef_f(x);
    IrVal o[3] = {x.k(0), x.k(0), undef_i(x)};
    IrVal lod = uitofp(x, mip);
    // Gather order: (0, 1), (1, 1), (1, 0), (0, 0) from the top-left texel.
    static const u32 k_corner[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
    u32 channel = m.dmask & 2 ? 1 : m.dmask & 4 ? 2 : m.dmask & 8 ? 3 : 0;
    for (u32 i = 0; i < 4; i++) {
        IrVal c[4] = {x.fdiv(x.fadd(b[0], x.kf((f32)k_corner[i][0])), sz[0]),
                      x.fdiv(x.fadd(b[1], x.kf((f32)k_corner[i][1])), sz[1]), slice, undef_f(x)};
        IrVal tap = sample_call(x, DXOP_SampleLevel, tex, smp, c, o, &lod, 1);
        r[i] = ir_extract(x.m, tap, channel);
    }
    return true;
}

// An image atomic through a read-write view of 32- or 64-bit integer texels (emit_image_atomic).
static bool emit_image_atomic(IrTranslator& x, const RdnaInst& in, const ImageAccess& a) {
    Translator& t = x.t;
    const RdnaMemory& m = in.mem;
    bool cmpswap = in.op == OP_IMAGE_ATOMIC_CMPSWAP;
    u32 data_dwords = m.dmask == 0x1 ? 1 : m.dmask == 0x3 ? 2 : m.dmask == 0xF ? 4 : 0;
    u32 dwords = cmpswap ? data_dwords / 2 : data_dwords; // per value
    if ((dwords != 1 && dwords != 2) || m.d16 || !has_rw_view(m.dim)) {
        translator_fail(t, "%s at 0x%x with dmask 0x%x%s, dimension %u", rdna_op_name(in.op), in.offset,
                        m.dmask, m.d16 ? " (16-bit)" : "", m.dim);
        return false;
    }
    bool wide = dwords == 2;
    bool is_signed = in.op == OP_IMAGE_ATOMIC_SMIN || in.op == OP_IMAGE_ATOMIC_SMAX;
    bool inc_dec = in.op == OP_IMAGE_ATOMIC_INC || in.op == OP_IMAGE_ATOMIC_DEC;
    if (wide && inc_dec) {
        translator_fail(t, "64-bit %s at 0x%x", rdna_op_name(in.op), in.offset);
        return false;
    }
    u32 op;
    switch (in.op) {
    case OP_IMAGE_ATOMIC_SWAP:
        op = DX_ATOMIC_EXCHANGE;
        break;
    case OP_IMAGE_ATOMIC_ADD:
    case OP_IMAGE_ATOMIC_SUB:
        op = DX_ATOMIC_ADD;
        break;
    case OP_IMAGE_ATOMIC_SMIN:
        op = DX_ATOMIC_IMIN;
        break;
    case OP_IMAGE_ATOMIC_UMIN:
        op = DX_ATOMIC_UMIN;
        break;
    case OP_IMAGE_ATOMIC_SMAX:
        op = DX_ATOMIC_IMAX;
        break;
    case OP_IMAGE_ATOMIC_UMAX:
        op = DX_ATOMIC_UMAX;
        break;
    case OP_IMAGE_ATOMIC_AND:
        op = DX_ATOMIC_AND;
        break;
    case OP_IMAGE_ATOMIC_OR:
        op = DX_ATOMIC_OR;
        break;
    case OP_IMAGE_ATOMIC_XOR:
        op = DX_ATOMIC_XOR;
        break;
    default:
        op = ~0u; // compare-swap, increment and decrement
        if (!cmpswap && !inc_dec) {
            translator_fail(t, "unsupported %s", rdna_op_name(in.op));
            return false;
        }
        break;
    }
    // Typed atomics take their signedness from the view's element type.
    DxilComponentType type =
        wide ? (is_signed ? DXIL_COMP_I64 : DXIL_COMP_U64) : (is_signed ? DXIL_COMP_I32 : DXIL_COMP_U32);
    if (wide)
        t.out->uses_int64_atomics = true;
    u32 data = in.dst[0].reg;
    IrVal value = wide ? x.wide(ti_vgpr(x, data), ti_vgpr(x, data + 1)) : ti_vgpr(x, data);
    IrVal compare = IR_NONE;
    if (cmpswap)
        compare = wide ? x.wide(ti_vgpr(x, data + 2), ti_vgpr(x, data + 3)) : ti_vgpr(x, data + 1);
    if (in.op == OP_IMAGE_ATOMIC_SUB)
        value = x.sub(wide ? x.k64(0) : x.k(0), value);
    IrVal c[3];
    for (u32 i = 0; i < 3; i++)
        c[i] = i < a.coords ? address_bits(x, a.addr, (s32)(a.coord_at + i)) : undef_i(x);
    IrVal tex = heap_view(x, in.src[1].reg, view_shape(true, k_rw_texture_kinds[m.dim], type, 1));
    bool guarded = begin_exec_guard(x);
    IrVal old;
    if (cmpswap) {
        IrVal args[6] = {tex, c[0], c[1], c[2], compare, value};
        old = ir_dxop(x.m, DXOP_AtomicCompareExchange, wide ? IR_I64 : IR_I32, args, 6);
    } else if (inc_dec) {
        // No typed atomic does these: a compare-exchange loop, which needs no typed load to start from (the
        // first exchange returns the texel unless it already holds the guess).
        CasTarget at = {tex, {c[0], c[1], c[2]}, IR_NONE};
        old = cas_loop(x, at, x.k(0), in.op == OP_IMAGE_ATOMIC_INC ? CAS_INC : CAS_DEC, value, IR_NONE);
    } else {
        old = atomic_op(x, tex, op, c, value);
    }
    if (m.glc) {
        ti_write_vgpr(x, in, data, wide ? x.trunc(old) : old);
        if (wide)
            ti_write_vgpr(x, in, data + 1, x.hi32(old));
    }
    end_exec_guard(x, guarded);
    return true;
}

// An image size query (emit_image_size) through `tex`: width, height, depth (slices) and mips, with the
// defaults 0, 0, 1, 1 for what the dimension doesn't have.
static bool emit_image_size(IrTranslator& x, const RdnaInst& in, IrVal tex, bool read_write, IrVal out[4]) {
    // Read-only views have mips to ask about, read-write views are of one mip.
    IrVal dims =
        x.dx(DXOP_GetDimensions, IR_VOID, tex, read_write ? undef_i(x) : ti_vgpr_data(x, in.src[0].reg));
    IrVal w = ir_extract(x.m, dims, 0), h = ir_extract(x.m, dims, 1);
    IrVal d = ir_extract(x.m, dims, 2), levels = ir_extract(x.m, dims, 3);
    out[0] = w;
    out[1] = x.k(0);
    out[2] = x.k(1);
    out[3] = read_write ? x.k(1) : levels;
    switch (in.mem.dim) {
    case DIM_1D:
        return true;
    case DIM_2D:
    case DIM_1D_ARRAY:
        out[1] = h;
        return true;
    case DIM_CUBE:
        // A cube's read-write view is an array of its faces (one cube); desktop counts cubes, the hardware
        // faces, one per slice as for 2D arrays.
        out[1] = h;
        out[2] = read_write ? x.k(1) : x.mul(d, x.k(6));
        return true;
    case DIM_3D:
    case DIM_2D_ARRAY:
        out[1] = h;
        out[2] = d;
        return true;
    default:
        translator_fail(x.t, "resource info of dimension %u", in.mem.dim);
        return false;
    }
}

// A texel load or store (emit_image_texels) through `tex`, at texel coordinates `c` and mip (or sample)
// `mip`: a uint view for an `integer` view (the shadow's element type tells signed ones apart), a float one
// otherwise. Console hardware converts by the descriptor's format, so registers hold integer views' values
// as they are and float views' as float bits. 16-bit data (d16) are two components to a register, low half
// first: integers (sign-extended for signed views, which convert the 32-bit value) or halves.
static void emit_texel_access(IrTranslator& x, const RdnaInst& in, IrVal tex, const IrVal c[3], IrVal mip,
                              bool integer) {
    const RdnaMemory& m = in.mem;
    IrType type = integer ? IR_I32 : IR_F32;
    u32 dst = in.dst[0].reg;
    if (image_form(in.op).store) {
        IrVal zero = integer ? x.k(0) : x.kf(0.0f);
        IrVal v[4] = {zero, zero, zero, zero};
        IrVal is_signed =
            integer && m.d16 ? x.eq(shadow_element(x, in.src[1].reg), x.k(SHADOW_ELEMENT_SINT)) : IR_NONE;
        u32 source = 0;
        for (u32 i = 0; i < 4; i++) {
            if (!(m.dmask & (1u << i)))
                continue;
            IrVal reg = ti_vgpr(x, dst + (m.d16 ? source / 2 : source));
            bool high = (source & 1) != 0;
            if (!m.d16) {
                v[i] = integer ? reg : x.as_f(reg);
            } else {
                IrVal half = high ? x.lshri(reg, 16) : x.band(reg, x.k(0xFFFFu));
                if (integer)
                    v[i] = x.sel(is_signed, x.ashri(high ? reg : x.shli(reg, 16), 16), half);
                else
                    v[i] = x.f16tof32(half);
            }
            source++;
        }
        bool guarded = begin_exec_guard(x);
        IrVal args[9] = {tex, c[0], c[1], c[2], v[0], v[1], v[2], v[3], x.k(0xF)};
        ir_dxop(x.m, DXOP_TextureStore, type, args, 9);
        end_exec_guard(x, guarded);
        return;
    }
    IrVal args[8] = {tex, mip, c[0], c[1], c[2], undef_i(x), undef_i(x), undef_i(x)};
    IrVal ret = ir_dxop(x.m, DXOP_TextureLoad, type, args, 8);
    IrVal results[4];
    u32 n = 0;
    for (u32 i = 0; i < 4; i++)
        if (m.dmask & (1u << i))
            results[n++] = ir_extract(x.m, ret, i);
    if (!m.d16) {
        for (u32 i = 0; i < n; i++)
            ti_write_vgpr(x, in, dst + i, integer ? results[i] : x.as_u(results[i]));
        return;
    }
    for (u32 i = 0; i < n; i += 2) {
        IrVal half[2];
        for (u32 j = 0; j < 2 && i + j < n; j++)
            half[j] = integer ? x.band(results[i + j], x.k(0xFFFFu)) : x.f32tof16(results[i + j]);
        ti_write_vgpr(x, in, dst + i / 2, i + 1 < n ? x.bor(half[0], x.shli(half[1], 16)) : half[0]);
    }
}

// A texel load or store through the heap image descriptor in `in.src[1]`, through its read-write view or
// not (`read_write`), in an arm of an element region (emit_element_run): through a float handle for float
// views, a uint one for integer views. Signed views take a uint handle too, which saves a third copy of
// every access: a view converts the 32-bit integer it is given by its own format (a signed one clamps it as
// signed), so the same bits go in and come out whichever integer type the program declares; what matters
// is that it declares an integer one (see SHADER_SHADOW_ELEMENT_SHIFT).
static void emit_image_texels(IrTranslator& x, const RdnaInst& in, const ImageAccess& a, bool read_write) {
    const RdnaMemory& m = in.mem;
    IrVal c[3];
    for (u32 i = 0; i < 3; i++)
        c[i] = i < a.coords ? address_bits(x, a.addr, (s32)(a.coord_at + i)) : undef_i(x);
    // The mip (or sample) argument of loads: read-write views have one mip.
    IrVal mip = in.op == OP_IMAGE_MSAA_LOAD  ? address_bits(x, a.addr, a.lod_at)
                : read_write || a.form.store ? undef_i(x)
                : a.form.mip                 ? address_bits(x, a.addr, a.lod_at)
                                             : x.k(0);
    DxilResourceKind kind = read_write ? k_rw_texture_kinds[m.dim] : k_texture_kinds[m.dim];
    DxilComponentType type = x.element_integer ? DXIL_COMP_U32 : DXIL_COMP_F32;
    emit_texel_access(x, in, heap_view(x, in.src[1].reg, view_shape(read_write, kind, type, 4)), c, mip,
                      x.element_integer);
}

// One pass of emit_image's loop through the view `read_write` decides: the access and its writes.
static bool emit_image_pass(IrTranslator& x, const RdnaInst& in, const ImageAccess& a, bool read_write) {
    Translator& t = x.t;
    const RdnaMemory& m = in.mem;
    const ImageForm& form = a.form;
    if (read_write && !has_rw_view(m.dim)) {
        translator_fail(t, "storage image of dimension %u", m.dim);
        return false;
    }
    bool by_element = image_takes_element(form);
    if (by_element && !x.element_forced) { // the block driver puts every one in a region (element_access)
        translator_fail(t, "IR: %s at 0x%x outside an element region", rdna_op_name(in.op), in.offset);
        return false;
    }
    if (form.load || form.store) {
        emit_image_texels(x, in, a, read_write);
        return !t.failed;
    }
    // Gathers from mip 0 that compare nothing read integer views through a uint view (an element region's
    // integer arm), as they read their texels unfiltered. Samples, compares, gathers from a mip they pick
    // (point samples, see emit_gather_at_mip) and LOD queries go through float views alone: desktop
    // samples no integer views, so a program sampling one (console hardware returns its values as
    // integers) reads what the desktop leaves undefined. Size queries read no values.
    bool integer = by_element && x.element_integer;
    DxilResourceKind kind = read_write ? k_rw_texture_kinds[m.dim] : k_texture_kinds[m.dim];
    IrVal tex =
        heap_view(x, in.src[1].reg, view_shape(read_write, kind, integer ? DXIL_COMP_U32 : DXIL_COMP_F32, 4));
    u32 dst = in.dst[0].reg;
    IrVal r[4];
    if (form.gather && !form.lod_zero) {
        if (!emit_gather_at_mip(x, in, a, tex, r))
            return false;
    } else if (form.sample || form.gather) {
        if (!emit_sample(x, in, a, tex, integer, r))
            return false;
    } else if (in.op == OP_IMAGE_GET_RESINFO) {
        IrVal size[4];
        if (!emit_image_size(x, in, tex, read_write, size))
            return false;
        for (u32 i = 0; i < 4; i++)
            if (m.dmask & (1u << i))
                ti_write_vgpr(x, in, dst++, size[i]);
        return true;
    } else if (in.op == OP_IMAGE_GET_LOD) {
        IrVal smp = sampler_handle(x, in, false);
        if (smp == IR_NONE)
            return false;
        IrVal c[4];
        sample_coords(x, in, a, c);
        if (m.dim != DIM_CUBE) // the location: as many components as the view's coordinates have
            for (u32 i = a.grads; i < 3; i++)
                c[i] = undef_f(x);
        r[0] = calculate_lod(x, tex, smp, c, true);
        r[1] = calculate_lod(x, tex, smp, c, false);
        r[2] = r[3] = x.kf(0.0f);
    } else {
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
    u32 mask = form.gather ? 0xF : m.dmask;
    IrVal results[4];
    u32 n = 0;
    for (u32 i = 0; i < 4; i++)
        if (mask & (1u << i))
            results[n++] = r[i];
    if (!m.d16) {
        for (u32 i = 0; i < n; i++)
            ti_write_vgpr(x, in, dst + i, integer ? results[i] : x.as_u(results[i]));
    } else {
        // 16-bit data: two components to a register, low half first (integers' low 16 bits, or halves).
        for (u32 i = 0; i < n; i += 2) {
            IrVal half[2];
            for (u32 j = 0; j < 2 && i + j < n; j++)
                half[j] = integer ? x.band(results[i + j], x.k(0xFFFFu)) : x.f32tof16(results[i + j]);
            ti_write_vgpr(x, in, dst + i / 2, i + 1 < n ? x.bor(half[0], x.shli(half[1], 16)) : half[0]);
        }
    }
    return true;
}

// An intersection with an empty acceleration structure (see k_bvh_triangle_miss): a miss for a triangle
// node, no children for any other.
static bool emit_empty_intersection(IrTranslator& x, const RdnaInst& in) {
    if (!check_intersection_form(x.t, in))
        return false;
    // The node pointer first: the results may overwrite it.
    IrVal type = x.band(ti_vgpr_data(x, in.src[0].reg), x.k(BVH_NODE_TYPE_MASK));
    IrVal triangle = x.icmp(IR_ICMP_ULT, type, x.k(BVH_FIRST_BOX_NODE));
    IrVal results[4];
    for (u32 i = 0; i < 4; i++)
        results[i] = x.sel(triangle, x.k(k_bvh_triangle_miss[i]), x.k(BVH_INVALID_NODE));
    for (u32 i = 0; i < 4; i++)
        ti_write_vgpr(x, in, in.dst[0].reg + i, results[i]);
    return true;
}

static bool emit_image(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    const RdnaMemory& m = in.mem;
    ImageAccess a = {};
    a.form = image_form(in.op);
    const ImageForm& form = a.form;
    if (in.op == OP_IMAGE_BVH_INTERSECT_RAY || in.op == OP_IMAGE_BVH64_INTERSECT_RAY)
        return emit_empty_intersection(x, in);
    if (m.tfe || m.lwe) {
        translator_fail(t, "%s with residency feedback at 0x%x", rdna_op_name(in.op), in.offset);
        return false;
    }
    // Packed loads and stores move texel data as memory holds it, which typed desktop views can't (they
    // convert by their format); no title seen uses them.
    if (form.packed) {
        translator_fail(t, "%s at 0x%x: texel data without format conversion", rdna_op_name(in.op),
                        in.offset);
        return false;
    }
    // Desktop cube sampling takes no texel offsets (no title uses them).
    if (m.dim == DIM_CUBE && form.offset) {
        translator_fail(t, "%s at 0x%x: cube sampling with texel offsets", rdna_op_name(in.op), in.offset);
        return false;
    }
    u32 rsrc = in.src[1].reg;
    Tag tag = sgpr_tag(t, rsrc);
    u32 rsrc_dwords = in.src[1].count ? in.src[1].count : 8;
    if (tag_kind(tag) != TAG_HEAP || (tag_payload(tag) & 1) != HEAP_RESOURCES) {
        DescriptorOrigin origin = descriptor_origin(t, rsrc, rsrc_dwords, HEAP_RESOURCES);
        char why[96];
        describe_tag_loss(t, false, rsrc, why, sizeof(why));
        if (origin == ORIGIN_MODIFIED)
            translator_fail(t, "%s at 0x%x with an image descriptor %s%s", rdna_op_name(in.op), in.offset,
                            origin_text(origin), why);
        else
            translator_fail(t, "%s at 0x%x with a resource not from a descriptor table%s",
                            rdna_op_name(in.op), in.offset, why);
        return false;
    }
    DescriptorOrigin origin = descriptor_origin(t, rsrc, rsrc_dwords, HEAP_RESOURCES);
    if (origin != ORIGIN_HEAP) {
        translator_fail(t, "%s at 0x%x with an image descriptor %s", rdna_op_name(in.op), in.offset,
                        origin_text(origin));
        return false;
    }
    // Address components in order: texel offsets, bias, comparison reference, gradients, then coordinates,
    // LOD (or mip, or sample index) and clamp; with 16-bit addresses only those from the coordinates on
    // are packed two to a register.
    u32 components = rdna_image_address_count(in.op, m.dim);
    a.grads = k_dim_grads[m.dim];
    u32 unpacked =
        (form.offset ? 1 : 0) + (form.bias ? 1 : 0) + (form.compare ? 1 : 0) + (form.grad ? a.grads * 2 : 0);
    if (components > 16 || unpacked > components) {
        translator_fail(t, "%s at 0x%x: too many image address registers", rdna_op_name(in.op), in.offset);
        return false;
    }
    u32 registers = m.a16 ? unpacked + (components - unpacked + 1) / 2 : components;
    if (m.nsa_count && registers - 1 > m.nsa_count) {
        translator_fail(t, "%s at 0x%x: fewer address registers than the address needs", rdna_op_name(in.op),
                        in.offset);
        return false;
    }
    ImageAddress& addr = a.addr;
    for (u32 i = 0; i < registers; i++)
        addr.regs[i] = m.nsa_count && i > 0 ? m.nsa_addr[i - 1] : in.src[0].reg + i;
    addr.unpacked = unpacked;
    addr.a16 = m.a16;
    addr.half_at = -1;
    u32 at = 0;
    a.offset_at = a.bias_at = a.compare_at = a.lod_at = a.clamp_at = a.grad_at = -1;
    if (form.offset)
        a.offset_at = (s32)at++;
    if (form.bias) {
        a.bias_at = (s32)at++;
        addr.half_at = a.bias_at;
    }
    if (form.compare)
        a.compare_at = (s32)at++;
    if (form.grad) {
        a.grad_at = (s32)at;
        at += a.grads * 2;
    }
    // Size queries name a mip alone, whatever the dimension.
    a.coords = in.op == OP_IMAGE_GET_RESINFO ? 0 : k_dim_coords[m.dim];
    a.coord_at = at;
    at += a.coords;
    if (form.lod || form.mip || in.op == OP_IMAGE_MSAA_LOAD)
        a.lod_at = (s32)at++;
    if (form.clamp)
        a.clamp_at = (s32)at++;
    if (at > components) {
        translator_fail(t, "%s at 0x%x: address layout mismatch", rdna_op_name(in.op), in.offset);
        return false;
    }
    // Cube arrays sampled through the 2D array dimension (layer = cube index * 8 + face): the hardware
    // samples by the descriptor's type, a cube here, as only a v_cubeid face with an index folded in says
    // for certain. The address is laid out as a cube's (the same coordinates and gradients), so the
    // instruction is the cube one.
    if (m.dim == DIM_2D_ARRAY && !m.a16 && (form.sample || form.gather || in.op == OP_IMAGE_GET_LOD)) {
        Tag layer = t.tags.vgpr[addr.regs[a.coord_at + 2] & 255];
        if (tag_kind(layer) == TAG_CUBE_FACE && tag_payload(layer) == 1) {
            RdnaInst cube = in;
            cube.mem.dim = DIM_CUBE;
            return emit_image(x, cube);
        }
    }
    // Texel offsets: 6-bit signed fields at bits 0, 8 and 16 of a register whose value is known.
    if (form.offset) {
        u32 value;
        if (!vgpr_constant(t.tags, addr.regs[a.offset_at], &value)) {
            translator_fail(t, "%s at 0x%x with non-constant texel offsets", rdna_op_name(in.op), in.offset);
            return false;
        }
        for (u32 i = 0; i < 3; i++)
            a.offset[i] = (s32)(((value >> (8 * i)) & 0x3Fu) << 26) >> 26;
        // Desktop sampling takes offsets in [-8, 7] only; gathers take the whole console range.
        for (u32 i = 0; i < a.grads && !form.gather; i++) {
            if (a.offset[i] < -8 || a.offset[i] > 7) {
                translator_fail(t, "%s at 0x%x with texel offset %d outside [-8, 7]", rdna_op_name(in.op),
                                in.offset, a.offset[i]);
                return false;
            }
        }
    }
    // Sampling reads through shader resource views only; stores need unordered access views.
    bool sampled = form.sample || form.gather || in.op == OP_IMAGE_GET_LOD;
    if (sampled && m.unorm) {
        // Texel coordinates (UNRM): not carried out yet, and reading them as normalized ones would be wrong.
        translator_fail(t, "%s at 0x%x with unnormalized coordinates", rdna_op_name(in.op), in.offset);
        return false;
    }
    ViewAccess access;
    if (!view_access(t, in, rsrc, form.store || is_image_atomic(in.op), sampled, &access))
        return false;
    if (access == VIEW_BY_SHADOW && !has_rw_view(m.dim))
        access = VIEW_READ_ONLY; // no read-write views of multisampled images
    if (m.dim == DIM_CUBE && form.load && access != VIEW_READ_WRITE) {
        // Cube views take no texel loads on desktop, so neither can a slot whose view the shadow decides.
        translator_fail(t, "%s at 0x%x: image load from a cube view%s", rdna_op_name(in.op), in.offset,
                        access == VIEW_BY_SHADOW ? " (or a view of a kind the program doesn't say)" : "");
        return false;
    }
    if (is_image_atomic(in.op)) // always through a read-write view (see view_access)
        return emit_image_atomic(x, in, a);
    for (ViewPass v = view_begin(x, access, rsrc); view_next(x, v);)
        if (!emit_image_pass(x, in, a, v.read_write))
            return false;
    return !t.failed;
}

// --- LDS ---------------------------------------------------------------------------------------------

static IrVal lds_index(IrTranslator& x, IrVal address, u32 offset) {
    return x.lshri(x.add(address, x.k(offset)), 2);
}

// LDS bounds: console hardware reads 0 at LDS addresses past the group's allocation and drops writes
// there, while an index past a desktop groupshared array is undefined behaviour (which can hang the GPU).
// An access of `dwords` dwords at dword `index` is checked whole: a partly outside one only comes from a
// broken program, which then reads zeros (or writes nothing) for all of it.
static IrVal lds_fits(IrTranslator& x, IrVal index, u32 dwords) {
    if (x.lds_dwords < dwords)
        return x.kbool(false);
    return x.icmp(IR_ICMP_ULE, index, x.k(x.lds_dwords - dwords));
}

static bool known(IrTranslator& x, IrVal cond, bool value) {
    u64 v;
    return ir_const_value(x.m, cond, &v) && (v != 0) == value;
}

// Loads `dwords` dwords at dword `index` into `out`, zeros out of range. The array is read in every lane,
// so at an index brought in range.
static void lds_load(IrTranslator& x, IrVal index, u32 dwords, IrVal* out) {
    IrVal fits = lds_fits(x, index, dwords);
    bool always = known(x, fits, true);
    if (known(x, fits, false)) {
        for (u32 i = 0; i < dwords; i++)
            out[i] = x.k(0);
        return;
    }
    IrVal at = always ? index : x.sel(fits, index, x.k(0));
    for (u32 i = 0; i < dwords; i++) {
        IrVal v = ir_load(x.m, x.lds, x.add(at, x.k(i)));
        out[i] = always ? v : x.sel(fits, v, x.k(0));
    }
}

// Opens the guard of a write (or atomic) of `dwords` dwords at dword `index`: the lanes of EXEC whose access
// is in range (begin_exec_guard). Returns whether one was opened.
static bool begin_lds_guard(IrTranslator& x, IrVal index, u32 dwords) {
    IrVal cond = x.land(ti_exec_cond(x), lds_fits(x, index, dwords));
    if (known(x, cond, true))
        return false;
    ti_begin_guard(x, cond);
    return true;
}

enum LdsAccess { LDS_READS, LDS_WRITES, LDS_READS_AND_WRITES };

// Whether a DS instruction reads LDS, writes it, or both (atomics, compare-stores and the rest).
static LdsAccess lds_access(RdnaOp op) {
    switch (op) {
    case OP_DS_WRITE_B32:
    case OP_DS_WRITE_B64:
    case OP_DS_WRITE_B96:
    case OP_DS_WRITE_B128:
    case OP_DS_WRITE2_B32:
    case OP_DS_WRITE2ST64_B32:
    case OP_DS_WRITE2_B64:
    case OP_DS_WRITE2ST64_B64:
    case OP_DS_WRITE_B8:
    case OP_DS_WRITE_B16:
    case OP_DS_WRITE_B8_D16_HI:
    case OP_DS_WRITE_B16_D16_HI:
        return LDS_WRITES;
    case OP_DS_READ_B32:
    case OP_DS_READ_B64:
    case OP_DS_READ_B96:
    case OP_DS_READ_B128:
    case OP_DS_READ2_B32:
    case OP_DS_READ2ST64_B32:
    case OP_DS_READ2_B64:
    case OP_DS_READ2ST64_B64:
    case OP_DS_READ_I8:
    case OP_DS_READ_U8:
    case OP_DS_READ_I16:
    case OP_DS_READ_U16:
    case OP_DS_READ_U8_D16:
    case OP_DS_READ_U8_D16_HI:
    case OP_DS_READ_I8_D16:
    case OP_DS_READ_I8_D16_HI:
    case OP_DS_READ_U16_D16:
    case OP_DS_READ_U16_D16_HI:
        return LDS_READS;
    default:
        return LDS_READS_AND_WRITES;
    }
}

void ti_lds_effect(const RdnaInst& in, bool* reads, bool* writes) {
    *reads = *writes = false;
    if (in.enc != ENC_DS || in.op == OP_DS_NOP || in.mem.gds || ti_is_wave_ds(in.op))
        return;
    LdsAccess access = lds_access(in.op);
    *reads = access != LDS_WRITES;
    *writes = access != LDS_READS;
}

static bool emit_lds(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    if (in.mem.gds) {
        translator_fail(t, "GDS access at 0x%x", in.offset);
        return false;
    }
    u32 off0 = (u32)in.mem.offset, off1 = in.mem.offset1;
    u32 offset = off0 | (off1 << 8);
    if (x.lds == ~0u) {
        translator_fail(t, "IR: %s at 0x%x without LDS", rdna_op_name(in.op), in.offset);
        return false;
    }
    IrModule* m = x.m;
    // Lanes of a console wave exchange data through LDS without barriers: the hardware runs a wave's LDS
    // accesses in program order, so one lane reads what another lane wrote just before. Desktop threads of
    // a wave aren't ordered that way (they may run apart, and compilers keep values in registers), so a read
    // after a write gets a fence first. A group of one console wave (one desktop wave) syncs too, which is
    // legal there since translated branches are uniform per wave; larger groups only fence, as a sync would
    // wait for waves on other paths.
    LdsAccess access = lds_access(in.op);
    bool lds_reads = access != LDS_WRITES, lds_writes = access != LDS_READS;
    if (lds_reads && x.lds_written)
        ti_emit_lds_fence(x);
    if (lds_writes)
        x.lds_written = true;
    IrVal addr = ti_vgpr(x, in.src[0].reg);
    u32 d0r = in.src[1].reg, d1r = in.src[2].reg;
    u32 dst = in.dst[0].reg;
    switch (in.op) {
    case OP_DS_WRITE_B32:
    case OP_DS_WRITE_B64:
    case OP_DS_WRITE_B96:
    case OP_DS_WRITE_B128: {
        u32 n = in.op == OP_DS_WRITE_B32   ? 1
                : in.op == OP_DS_WRITE_B64 ? 2
                : in.op == OP_DS_WRITE_B96 ? 3
                                           : 4;
        IrVal index = lds_index(x, addr, offset);
        bool guarded = begin_lds_guard(x, index, n);
        for (u32 i = 0; i < n; i++)
            ir_store(m, x.lds, x.add(index, x.k(i)), ti_vgpr(x, d0r + i));
        end_exec_guard(x, guarded);
        return true;
    }
    case OP_DS_WRITE2_B32:
    case OP_DS_WRITE2ST64_B32:
    case OP_DS_WRITE2_B64:
    case OP_DS_WRITE2ST64_B64: {
        bool b64 = in.op == OP_DS_WRITE2_B64 || in.op == OP_DS_WRITE2ST64_B64;
        bool st64 = in.op == OP_DS_WRITE2ST64_B32 || in.op == OP_DS_WRITE2ST64_B64;
        u32 unit = (b64 ? 8 : 4) * (st64 ? 64 : 1);
        u32 n = b64 ? 2 : 1;
        // In order: where the two places overlap, the second one's data stays. Each place is checked on its
        // own, as the hardware checks each address.
        IrVal i0 = lds_index(x, addr, off0 * unit), i1 = lds_index(x, addr, off1 * unit);
        IrVal v0[2], v1[2];
        for (u32 i = 0; i < n; i++) {
            v0[i] = ti_vgpr(x, d0r + i);
            v1[i] = ti_vgpr(x, d1r + i);
        }
        bool guarded = begin_lds_guard(x, i0, n);
        for (u32 i = 0; i < n; i++)
            ir_store(m, x.lds, x.add(i0, x.k(i)), v0[i]);
        end_exec_guard(x, guarded);
        guarded = begin_lds_guard(x, i1, n);
        for (u32 i = 0; i < n; i++)
            ir_store(m, x.lds, x.add(i1, x.k(i)), v1[i]);
        end_exec_guard(x, guarded);
        return true;
    }
    case OP_DS_WRITE_B8:
    case OP_DS_WRITE_B16:
    case OP_DS_WRITE_B8_D16_HI:
    case OP_DS_WRITE_B16_D16_HI: {
        bool is_16 = in.op == OP_DS_WRITE_B16 || in.op == OP_DS_WRITE_B16_D16_HI;
        bool hi = in.op == OP_DS_WRITE_B8_D16_HI || in.op == OP_DS_WRITE_B16_D16_HI;
        u32 mask = is_16 ? 0xFFFFu : 0xFFu;
        // One compare-exchange per lane makes the store a single update: lanes writing the same bytes leave
        // one lane's value, and no other wave sees the bytes cleared halfway.
        IrVal byte_address = x.add(addr, x.k(offset));
        IrVal index = x.lshri(byte_address, 2);
        bool guarded = begin_lds_guard(x, index, 1);
        IrVal shift = x.mul(x.band(byte_address, x.k(is_16 ? 2u : 3u)), x.k(8));
        IrVal d0 = ti_vgpr(x, d0r);
        IrVal field = x.shl(x.k(mask), shift);
        IrVal bits = x.shl(x.band(hi ? x.lshri(d0, 16) : d0, x.k(mask)), shift);
        CasTarget target = {IR_NONE, {IR_NONE, IR_NONE, IR_NONE}, index};
        cas_loop(x, target, ir_load(m, x.lds, index), CAS_MERGE, field, bits);
        end_exec_guard(x, guarded);
        return true;
    }
    case OP_DS_READ_B32:
    case OP_DS_READ_B64:
    case OP_DS_READ_B96:
    case OP_DS_READ_B128: {
        // Every dword read before any is written: the destination may overlap the address.
        u32 n = in.op == OP_DS_READ_B32 ? 1 : in.op == OP_DS_READ_B64 ? 2 : in.op == OP_DS_READ_B96 ? 3 : 4;
        IrVal r[4];
        lds_load(x, lds_index(x, addr, offset), n, r);
        for (u32 i = 0; i < n; i++)
            ti_write_vgpr(x, in, dst + i, r[i]);
        return true;
    }
    case OP_DS_READ2_B32:
    case OP_DS_READ2ST64_B32:
    case OP_DS_READ2_B64:
    case OP_DS_READ2ST64_B64: {
        bool b64 = in.op == OP_DS_READ2_B64 || in.op == OP_DS_READ2ST64_B64;
        bool st64 = in.op == OP_DS_READ2ST64_B32 || in.op == OP_DS_READ2ST64_B64;
        u32 unit = (b64 ? 8 : 4) * (st64 ? 64 : 1);
        u32 n = b64 ? 2 : 1;
        IrVal r[4];
        lds_load(x, lds_index(x, addr, off0 * unit), n, r);
        lds_load(x, lds_index(x, addr, off1 * unit), n, r + n);
        for (u32 i = 0; i < 2 * n; i++)
            ti_write_vgpr(x, in, dst + i, r[i]);
        return true;
    }
    case OP_DS_READ_I8:
    case OP_DS_READ_U8:
    case OP_DS_READ_I16:
    case OP_DS_READ_U16:
    case OP_DS_READ_U8_D16:
    case OP_DS_READ_U8_D16_HI:
    case OP_DS_READ_I8_D16:
    case OP_DS_READ_I8_D16_HI:
    case OP_DS_READ_U16_D16:
    case OP_DS_READ_U16_D16_HI: {
        bool is_16 = in.op == OP_DS_READ_I16 || in.op == OP_DS_READ_U16 || in.op == OP_DS_READ_U16_D16 ||
                     in.op == OP_DS_READ_U16_D16_HI;
        bool is_signed = in.op == OP_DS_READ_I8 || in.op == OP_DS_READ_I16 || in.op == OP_DS_READ_I8_D16 ||
                         in.op == OP_DS_READ_I8_D16_HI;
        bool d16_lo = in.op == OP_DS_READ_U8_D16 || in.op == OP_DS_READ_I8_D16 || in.op == OP_DS_READ_U16_D16;
        bool d16_hi =
            in.op == OP_DS_READ_U8_D16_HI || in.op == OP_DS_READ_I8_D16_HI || in.op == OP_DS_READ_U16_D16_HI;
        u32 bits = is_16 ? 16u : 8u;
        IrVal byte_address = x.add(addr, x.k(offset));
        IrVal w;
        lds_load(x, x.lshri(byte_address, 2), 1, &w);
        IrVal shift = x.mul(x.band(byte_address, x.k(is_16 ? 2u : 3u)), x.k(8));
        IrVal value = is_signed ? x.ashri(x.shl(w, x.sub(x.k(32u - bits), shift)), 32u - bits)
                                : x.band(x.lshr(w, shift), x.k((1u << bits) - 1u));
        IrVal old = ti_vgpr(x, dst);
        if (d16_lo)
            value = x.bor(x.band(old, x.k(0xFFFF0000u)), x.band(value, x.k(0xFFFFu)));
        else if (d16_hi)
            value = x.bor(x.band(old, x.k(0xFFFFu)), x.shli(x.band(value, x.k(0xFFFFu)), 16));
        ti_write_vgpr(x, in, dst, value);
        return true;
    }
    case OP_DS_CMPST_B32:
    case OP_DS_CMPST_RTN_B32: {
        // Compare and store: DATA0 is the value compared with, DATA1 the one stored (the opposite of the
        // buffer and global compare-swaps).
        // Lanes whose address is out of range return 0.
        IrVal index = lds_index(x, addr, offset);
        IrVal compare = ti_vgpr(x, d0r), value = ti_vgpr(x, d1r);
        IrVar old = ir_var(m, IR_I32);
        ir_var_write(m, old, x.k(0));
        bool guarded = begin_lds_guard(x, index, 1);
        ir_var_write(m, old, ir_cmpxchg(m, x.lds, index, compare, value));
        end_exec_guard(x, guarded);
        if (in.op == OP_DS_CMPST_RTN_B32)
            ti_write_vgpr(x, in, dst, ir_var_read(m, old));
        return true;
    }
    case OP_DS_ADD_U32:
    case OP_DS_SUB_U32:
    case OP_DS_MIN_U32:
    case OP_DS_MAX_U32:
    case OP_DS_MIN_I32:
    case OP_DS_MAX_I32:
    case OP_DS_AND_B32:
    case OP_DS_OR_B32:
    case OP_DS_XOR_B32:
    case OP_DS_ADD_RTN_U32:
    case OP_DS_SUB_RTN_U32:
    case OP_DS_MIN_RTN_I32:
    case OP_DS_MAX_RTN_I32:
    case OP_DS_MIN_RTN_U32:
    case OP_DS_MAX_RTN_U32:
    case OP_DS_AND_RTN_B32:
    case OP_DS_OR_RTN_B32:
    case OP_DS_XOR_RTN_B32:
    case OP_DS_WRXCHG_RTN_B32: {
        bool rtn = in.op >= OP_DS_ADD_RTN_U32;
        IrAtomicOp op;
        bool negate = false;
        switch (in.op) {
        case OP_DS_ADD_U32:
        case OP_DS_ADD_RTN_U32:
            op = IR_ATOMIC_ADD;
            break;
        case OP_DS_SUB_U32:
        case OP_DS_SUB_RTN_U32:
            op = IR_ATOMIC_ADD; // of the negated data, which wraps the same way
            negate = true;
            break;
        case OP_DS_MIN_I32:
        case OP_DS_MIN_RTN_I32:
            op = IR_ATOMIC_SMIN;
            break;
        case OP_DS_MAX_I32:
        case OP_DS_MAX_RTN_I32:
            op = IR_ATOMIC_SMAX;
            break;
        case OP_DS_MIN_U32:
        case OP_DS_MIN_RTN_U32:
            op = IR_ATOMIC_UMIN;
            break;
        case OP_DS_MAX_U32:
        case OP_DS_MAX_RTN_U32:
            op = IR_ATOMIC_UMAX;
            break;
        case OP_DS_AND_B32:
        case OP_DS_AND_RTN_B32:
            op = IR_ATOMIC_AND;
            break;
        case OP_DS_OR_B32:
        case OP_DS_OR_RTN_B32:
            op = IR_ATOMIC_OR;
            break;
        case OP_DS_WRXCHG_RTN_B32:
            op = IR_ATOMIC_XCHG;
            break;
        default:
            op = IR_ATOMIC_XOR;
            break;
        }
        // Lanes whose address is out of range return 0.
        IrVal index = lds_index(x, addr, offset);
        IrVal d0 = ti_vgpr(x, d0r);
        IrVar old = ir_var(m, IR_I32);
        ir_var_write(m, old, x.k(0));
        bool guarded = begin_lds_guard(x, index, 1);
        ir_var_write(m, old, ir_atomic(m, op, x.lds, index, negate ? x.sub(x.k(0), d0) : d0));
        end_exec_guard(x, guarded);
        if (rtn)
            ti_write_vgpr(x, in, dst, ir_var_read(m, old));
        return true;
    }
    default:
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
}

// --- global memory -----------------------------------------------------------------------------------

// Descriptor heap memory read as data (emit_heap_global_load): from the descriptor shadow, which holds
// each slot's descriptor. The address is a heap address with a high dword of zero.
static bool emit_heap_global_load(IrTranslator& x, const RdnaInst& in, IrVal address) {
    Translator& t = x.t;
    u32 dwords = in.dst[0].count;
    u32 at = (u32)in.mem.offset % SHADER_SHADOW_DESCRIPTOR_BYTES;
    if (!(in.op >= OP_GLOBAL_LOAD_DWORD && in.op <= OP_GLOBAL_LOAD_DWORDX3)) {
        translator_fail(t, "%s at 0x%x to descriptor heap memory", rdna_op_name(in.op), in.offset);
        return false;
    }
    // Programs address slots whole, so the offset tells the dwords' place in the slot. The shadow keeps a
    // slot's dwords together, but its record ends with the kind, not the next slot's first dwords.
    if (at + 4 * dwords > SHADER_SHADOW_DESCRIPTOR_BYTES) {
        translator_fail(t, "%s at 0x%x reads across two descriptor slots", rdna_op_name(in.op), in.offset);
        return false;
    }
    // The load runs in lanes outside EXEC too, whose address registers hold anything, and the shadow has
    // no bounds: they read the first record instead.
    IrVal load_address = x.sel(ti_exec_cond(x), x.add(address, x.k((u32)in.mem.offset)), x.k(0));
    write_loaded(x, in, in.dst[0].reg, ti_shadow_load(x, load_address, dword_mask(dwords)), dwords);
    return true;
}

// A global access at an acceleration structure's address (bvh_address): its memory is empty, loads read 0.
static bool emit_bvh_global(IrTranslator& x, const RdnaInst& in) {
    if (!(in.op >= OP_GLOBAL_LOAD_UBYTE && in.op <= OP_GLOBAL_LOAD_DWORDX3)) {
        translator_fail(x.t, "%s at 0x%x into an acceleration structure", rdna_op_name(in.op), in.offset);
        return false;
    }
    for (u32 i = 0; i < in.dst[0].count; i++)
        ti_write_vgpr(x, in, in.dst[0].reg + i, x.k(0));
    return true;
}

// A global load at an address the program computed (see emit_directory_global in translate_memory.cpp).
static bool emit_directory_global(IrTranslator& x, const RdnaInst& in) {
    const RdnaOperand& saddr = in.src[2];
    u32 dwords = in.dst[0].count;
    IrVal lo, hi, values[4];
    if (saddr.kind == OPND_SGPR) {
        IrVal base_lo = ti_sgpr_data(x, saddr.reg);
        IrVal gl = x.add(base_lo, ti_vgpr_data(x, in.src[0].reg));
        IrVal gh = x.add(ti_sgpr_data(x, saddr.reg + 1), x.bool32(x.icmp(IR_ICMP_ULT, gl, base_lo)));
        address_sum(x, gl, gh, in.mem.offset, x.k(0), &lo, &hi);
    } else {
        address_sum(x, ti_vgpr_data(x, in.src[0].reg), ti_vgpr_data(x, in.src[0].reg + 1), in.mem.offset,
                    x.k(0), &lo, &hi);
    }
    directory_read_dwords(x, lo, hi, dwords, nullptr, ti_exec_cond(x), values);
    for (u32 i = 0; i < dwords; i++)
        ti_write_vgpr(x, in, in.dst[0].reg + i, values[i]);
    return true;
}

// A global load at a code address plus a per-lane offset: constant data in the code, from the code pool
// (see emit_code_global in translate_memory.cpp).
static bool emit_code_global(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    s32 pool = in.op >= OP_GLOBAL_LOAD_UBYTE && in.op <= OP_GLOBAL_LOAD_DWORDX3 ? register_code_pool(t) : -1;
    if (pool < 0) {
        translator_fail(t, "%s at 0x%x from a code address", rdna_op_name(in.op), in.offset);
        return false;
    }
    const RdnaOperand& saddr = in.src[2];
    IrVal address = ti_vgpr_data(x, in.src[0].reg);
    if (saddr.kind == OPND_SGPR)
        address = x.add(ti_sgpr(x, saddr.reg), address);
    IrVal byte = x.sub(x.add(address, x.k((u32)in.mem.offset)), x.k(t.pc_pools[pool].base_off));
    IrVal index = x.lshri(byte, 2);
    IrVal values[4];
    if (in.op < OP_GLOBAL_LOAD_DWORD) {
        // Bytes and halves (aligned ones never cross a dword): from the dword holding them.
        if (!pc_values(x, in, pool, index, 1, values))
            return false;
        bool half = in.op == OP_GLOBAL_LOAD_USHORT || in.op == OP_GLOBAL_LOAD_SSHORT;
        bool sign = in.op == OP_GLOBAL_LOAD_SBYTE || in.op == OP_GLOBAL_LOAD_SSHORT;
        u32 bits = half ? 16 : 8;
        IrVal v = x.shl(values[0], x.sub(x.k(32 - bits), x.shli(x.band(byte, x.k(3)), 3)));
        v = sign ? x.ashr(v, x.k(32 - bits)) : x.lshr(v, x.k(32 - bits));
        ti_write_vgpr(x, in, in.dst[0].reg, v);
        return true;
    }
    if (!pc_values(x, in, pool, index, in.dst[0].count, values))
        return false;
    for (u32 i = 0; i < in.dst[0].count; i++)
        ti_write_vgpr(x, in, in.dst[0].reg + i, values[i]);
    return true;
}

static bool emit_global(IrTranslator& x, const RdnaInst& in) {
    Translator& t = x.t;
    const RdnaOperand& saddr = in.src[2];
    u32 parameter = ~0u;
    IrVal base = IR_NONE;
    u32 hi_value = ~0u;
    if (saddr.kind == OPND_SGPR) {
        Tag lo = sgpr_tag(t, saddr.reg), hi = sgpr_tag(t, saddr.reg + 1);
        if (tag_kind(hi) == TAG_ROOT_HI) {
            parameter = tag_payload(hi);
            base = x.add(ti_sgpr(x, saddr.reg), ti_vgpr(x, in.src[0].reg));
        } else if (tag_kind(lo) == TAG_HEAP && !heap_loaded(lo) && (tag_payload(lo) & 1) == HEAP_RESOURCES &&
                   sgpr_constant(t.tags, saddr.reg + 1, &hi_value) && hi_value == 0) {
            return emit_heap_global_load(x, in, x.add(ti_sgpr(x, saddr.reg), ti_vgpr_data(x, in.src[0].reg)));
        }
    } else {
        Tag lo = t.tags.vgpr[in.src[0].reg & 255], hi = t.tags.vgpr[(in.src[0].reg + 1) & 255];
        if (tag_kind(hi) == TAG_ROOT_HI) {
            parameter = tag_payload(hi);
            base = ti_vgpr(x, in.src[0].reg);
        } else if (tag_kind(lo) == TAG_HEAP && !heap_loaded(lo) && (tag_payload(lo) & 1) == HEAP_RESOURCES &&
                   vgpr_constant(t.tags, in.src[0].reg + 1, &hi_value) && hi_value == 0) {
            return emit_heap_global_load(x, in, ti_vgpr(x, in.src[0].reg));
        }
    }
    if (parameter == ~0u) {
        // Nothing else holds the address: an acceleration structure's memory, if computed from its
        // descriptor.
        bool vector = saddr.kind != OPND_SGPR;
        u32 reg = vector ? in.src[0].reg : saddr.reg;
        Tag lo = vector ? t.tags.vgpr[reg & 255] : sgpr_tag(t, reg);
        Tag hi = vector ? t.tags.vgpr[(reg + 1) & 255] : sgpr_tag(t, reg + 1);
        if (bvh_address(t, lo, hi))
            return emit_bvh_global(x, in);
        if (tag_kind(lo) == TAG_PC)
            return emit_code_global(x, in);
        // An address the program computed: through the address directory.
        bool plain =
            directory_address(t, vector, reg) && (vector || t.tags.vgpr[in.src[0].reg & 255] == TAG_NONE);
        if (plain && in.op >= OP_GLOBAL_LOAD_DWORD && in.op <= OP_GLOBAL_LOAD_DWORDX3)
            return emit_directory_global(x, in);
        char why[96];
        if (saddr.kind == OPND_SGPR)
            describe_tag_loss(t, false, saddr.reg, why, sizeof(why));
        else
            describe_tag_loss(t, true, in.src[0].reg, why, sizeof(why));
        translator_fail(t, "%s at 0x%x from an address the translator cannot place%s", rdna_op_name(in.op),
                        in.offset, why);
        return false;
    }
    if (!(in.op >= OP_GLOBAL_LOAD_DWORD && in.op <= OP_GLOBAL_LOAD_DWORDX3)) {
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
    // Root views aren't bounds-checked: the load runs in the lanes of EXEC only.
    u32 dwords = in.dst[0].count;
    IrVal a = x.add(base, x.k((u32)in.mem.offset));
    IrVal handle = ti_root_handle(x, parameter);
    bool guarded = begin_exec_guard(x);
    write_loaded(x, in, in.dst[0].reg, ti_raw_load(x, handle, a, dword_mask(dwords)), dwords);
    end_exec_guard(x, guarded);
    return true;
}

// --- dispatch ----------------------------------------------------------------------------------------

// Development stand-in (IrTranslateOptions::stub_memory) with the data flow of a memory access, so that
// coverage reports see the rest of the program and its instruction counts mean something: every source
// register is stored to a sink (a side effect, which keeps what computes it alive) and every destination
// register gets a value read from it (unknown, so nothing folds through it).
static bool stub(IrTranslator& x, const RdnaInst& in) {
    if (x.stub_sink == ~0u)
        x.stub_sink = ir_array(x.m, IR_ARRAY_GROUPSHARED, 64);
    // Vector registers read, store data (in dst[0]) included.
    u8 read[256] = {};
    vector_registers_read(in, read);
    for (u32 r = 0; r < 256; r++)
        if (read[r])
            ir_store(x.m, x.stub_sink, x.k(0), ti_vgpr(x, r));
    for (u32 i = 0; i < in.num_src; i++) {
        const RdnaOperand& o = in.src[i];
        u32 count = o.count ? o.count : 1u;
        for (u32 k = 0; k < count && k < 16 && is_scalar_register(o); k++)
            ir_store(x.m, x.stub_sink, x.k(0), ti_sgpr(x, o.reg + k));
    }
    if (strstr(rdna_op_name(in.op), "store"))
        return true; // writes no register
    for (u32 d = 0; d < 2; d++) {
        const RdnaOperand& o = in.dst[d];
        u32 count = o.count ? o.count : 1u;
        for (u32 k = 0; k < count; k++) {
            IrVal v = ir_load(x.m, x.stub_sink, x.k((d * 16 + k + 1) & 63));
            if (o.kind == OPND_VGPR)
                ti_write_vgpr(x, in, o.reg + k, v);
            else if (o.kind == OPND_SGPR || (o.kind == OPND_SPECIAL && o.reg < 128))
                ti_write_sgpr(x, o, k, v);
        }
    }
    return true;
}

bool ti_emit_memory(IrTranslator& x, const RdnaInst& in) {
    if (x.stub_memory)
        return stub(x, in);
    Translator& t = x.t;
    if (stores_data(in) && !check_stored_registers(t, in, in.dst[0]))
        return false;
    if (in.enc == ENC_DS &&
        !(check_stored_registers(t, in, in.src[1]) && check_stored_registers(t, in, in.src[2])))
        return false;
    switch (in.enc) {
    case ENC_SMEM:
        return emit_scalar_memory(x, in);
    case ENC_MUBUF:
    case ENC_MTBUF:
        return emit_buffer(x, in);
    case ENC_MIMG:
        return emit_image(x, in);
    case ENC_DS:
        return emit_lds(x, in);
    case ENC_GLOBAL:
        return emit_global(x, in);
    default:
        translator_fail(t, "unsupported %s", rdna_op_name(in.op));
        return false;
    }
}
