// Shader translation internals shared by the translator's source files.

#pragma once

#include <stdarg.h>

#include "shader/console_pipeline.h"
#include "shader/rdna.h"
#include "shader/translate.h"

struct Block {
    u32 first, end; // instruction range
    s32 next[2];    // successors: branch target (or fallthrough), then fallthrough of a conditional
};

struct Program {
    RdnaInst* insts;
    u32 count;
    u32 capacity;
    Block* blocks;
    u32 block_count;
    u32* block_of; // instruction -> block
};

// What the translator knows statically about a register's value.
typedef u16 Tag;

enum TagKind : u16 {
    TAG_NONE = 0,
    TAG_MASK,      // a lane mask (broadcast form)
    TAG_HEAP,      // a byte address in a desktop descriptor heap; payload: see HEAP_* below
    TAG_ROOT_HI,   // the high dword of a root descriptor (maybe with stride bits); payload: parameter
    TAG_VB_TABLE,  // the vertex buffer table address
    TAG_VB_DESC,   // a vertex buffer descriptor dword; payload: slot
    TAG_PC,        // code-relative constant data offset (s_getpc_b64 + offset)
    TAG_CUBE_FACE, // a v_cubeid face (VGPR); payload 1 once a cube index is folded in (index * 8 + face)
    TAG_BVH,       // computed from resource descriptors (ray tracing programs); payload: see below
    TAG_USER_DATA, // the address of root data past the user SGPRs (see ShaderInfo::gfx7)
};

// TAG_HEAP payload bits:
//   bit 0      which heap (HEAP_RESOURCES or HEAP_SAMPLERS)
//   bits 1-6   the root parameter of the table the address is in (HEAP_NO_TABLE: a directly indexed
//              heap, or a table not known)
//   bit 7      HEAP_LOADED: a descriptor dword loaded from the heap (translated code holds its byte
//              address), as opposed to a table address. Arithmetic on table addresses indexes the table;
//              reading a loaded dword as a value reads the descriptor shadow at that address instead
//              (see register_data), and the result is a plain value.
//   bit 8      HEAP_MODIFIED: the register holds a loaded dword's address on some paths only (set only
//              with HEAP_LOADED, by joins): neither a descriptor nor a value translated code can use
//   bit 9      HEAP_EDITED: a loaded dword the program made an edit to that a view or sampler made for it can
//              hold (see descriptor_edit)
//   bits 10-11 free
// The bits travel with the tag through moves, spills and swaps (see tags_merge for joins).
enum : u16 {
    HEAP_RESOURCES = 0,
    HEAP_SAMPLERS = 1,
    HEAP_NO_TABLE = 0x3F, // the parameter field's value for no table
    HEAP_LOADED = 0x80,
    HEAP_MODIFIED = 0x100,
    HEAP_EDITED = 0x200,
};

inline Tag make_tag(TagKind kind, u32 payload) {
    return (Tag)((kind << 12) | (payload & 0xFFF));
}
inline TagKind tag_kind(Tag t) {
    return (TagKind)(t >> 12);
}
inline u32 tag_payload(Tag t) {
    return t & 0xFFF;
}
inline u32 heap_parameter(Tag t) {
    return (tag_payload(t) >> 1) & 0x3F;
}
inline bool heap_loaded(Tag t) {
    return tag_kind(t) == TAG_HEAP && (tag_payload(t) & HEAP_LOADED);
}

// Ray tracing programs (Translator::ray_tracing) walk acceleration structures themselves: they take the
// structure's address from its descriptor (the base address bits, shifted and masked), read its header and
// nodes at addresses computed from it, and hand node addresses to image_bvh*_intersect_ray. Values the
// program computes from resource descriptors' dwords with address arithmetic carry TAG_BVH, which names
// the descriptors: a bit each (see bvh_descriptor_bit), in the payload. So do values computed from those,
// and data loaded from addresses that carry it. Only intersections tell which descriptors are acceleration
// structures (see find_acceleration_structures); to everything else the tag is a plain value, as TAG_NONE
// is, and it takes the back seat in arithmetic with other tags (see carried).
//
// The tag says the value is computed from the descriptors on some path: where paths join, the
// descriptors add up (see merged_tag). Programs reuse registers for the structures of different
// descriptors (one traversal after another, in a loop over bounces).
#define BVH_MAX_DESCRIPTORS   11
#define BVH_OTHER_DESCRIPTORS (1u << BVH_MAX_DESCRIPTORS) // past the first BVH_MAX_DESCRIPTORS
#define BVH_SLOT_UNKNOWN      0x3F

inline u32 bvh_descriptors(Tag t) {
    return tag_payload(t);
}

// The tag of a value that is `a` or `b`, one of them TAG_BVH, neither a loaded descriptor dword.
inline Tag bvh_union(Tag a, Tag b) {
    if (tag_kind(a) != TAG_BVH)
        return b;
    if (tag_kind(b) != TAG_BVH)
        return a;
    return make_tag(TAG_BVH, bvh_descriptors(a) | bvh_descriptors(b));
}

#define SHADER_MAX_SPILL_VGPRS 16

struct ExecNesting;
struct RtAnalysis;

struct TagState {
    Tag sgpr[128];
    Tag vgpr[256];
    // Registers loaded from a descriptor table at a known place: the descriptor's index in the table
    // (by heap slot), or NO_DESCRIPTOR. Decides the HLSL resource type from the table's ranges.
    u16 descriptor[128];
    // SGPRs holding a value known at translation time (moved from constants).
    u32 constant[128];
    u64 constant_known[2];
    // SGPRs read as a sampler: the constant in `constant` holds where paths join a constant with paths
    // holding a lane mask or plain data, which no sampler is made of (sampler_constant). Compilers sink a
    // constant sampler into a block skipped while EXEC is empty, where the register keeps what it held.
    // Paths with different constants (or a descriptor) conflict.
    u64 sampler_known[2];
    u64 sampler_conflict[2];
    // SGPRs holding a lane index found in a lane mask (s_ff1 of one): a lane of the desktop wave, whose
    // masks hold its lanes alone.
    u64 lane_index[2];
    // The loaded descriptor dword a register holds where paths join one with plain data: a descriptor
    // operand is no plain data, so it holds the dword (as its heap address) wherever it is read as one.
    // Waterfall loops pick a lane's with v_readfirstlane; paths skipping the access leave other values.
    // TAG_NONE: plain data; registers whose paths bring dwords of different tables are in source_conflict.
    Tag loaded_source_sgpr[128];
    Tag loaded_source_vgpr[256];
    u64 source_conflict_sgpr[2];
    u64 source_conflict_vgpr[4];
    // Exact lanes: SGPRs nothing has written yet (0 in the translation; see merge_tag), and SGPRs
    // holding data that is all clear or all set (uniform booleans): the same in mask form.
    u64 unwritten[2];
    u64 neutral[2];
    // Constant 32-bit values carried in vector registers (for MIMG texel offsets). Vector writes skip
    // lanes outside EXEC, so a value holds in every lane only if written while all lanes ran
    // (vgpr_exec == EXEC_ANY), or while reading under the EXEC it was written with.
    u32 vgpr_val[256];
    u32 vgpr_exec[256];
    bool vgpr_const[256];
    bool exec_full;   // EXEC is still the starting one (no instruction has written it)
    u32 exec_version; // which EXEC: 0 at the start, then where it was last written (see tags_transfer)
    // The SGPR (pair) EXEC was last saved to, plus one (0: none), and which EXEC that was. exec_quads: EXEC
    // is the whole quads of the saved one.
    u32 exec_saved;
    u32 exec_saved_version;
    bool exec_quads;
    // Scalar tags and descriptors parked in lanes of spill VGPRs via v_writelane_b32.
    Tag spill_tag[SHADER_MAX_SPILL_VGPRS][64];
    u16 spill_desc[SHADER_MAX_SPILL_VGPRS][64];
};

// A successful branchy native compute translation may exceed the driver-cost limit.
// Its decoded graph and tag fixedpoint are immutable during non-RT emission, and
// the flat retry has identical guest inputs. Keep ownership only for that retry.
struct FlatRetryTags {
    Program program;
    TagState* entry;
    bool* reached;
    u8* xor_role;
    u8* lane_read;
    u8 spill_slot[256];
    u64 spill_lanes[SHADER_MAX_SPILL_VGPRS];
    u32 vgpr_count, group_waves, wave_threads;
    u8 lanes, wave_lanes;
    bool wave32, exact, split;
};

void translate_release_retry(FlatRetryTags& retry);

#define EXEC_ANY 0xFFFFFFFFu

inline bool vgpr_constant(const TagState& s, u32 reg, u32* value) {
    reg &= 255;
    if (!s.vgpr_const[reg] || (s.vgpr_exec[reg] != EXEC_ANY && s.vgpr_exec[reg] != s.exec_version))
        return false;
    *value = s.vgpr_val[reg];
    return true;
}

// The loaded descriptor dword SGPR `reg` holds where it is read as a descriptor (see
// TagState::loaded_source_sgpr), or TAG_NONE.
inline Tag loaded_source(const TagState& s, u32 reg) {
    reg &= 127;
    return (s.source_conflict_sgpr[reg / 64] >> (reg % 64)) & 1 ? TAG_NONE : s.loaded_source_sgpr[reg];
}

// Whether SGPR `reg` holds a lane index found in a lane mask (see TagState::lane_index).
inline bool sgpr_lane_index(const TagState& s, u32 reg) {
    reg &= 127;
    return (s.lane_index[reg / 64] >> (reg % 64)) & 1;
}

// The constant SGPR `reg` holds where it is read as a sampler (see TagState::sampler_known).
inline bool sampler_constant(const TagState& s, u32 reg, u32* value) {
    reg &= 127;
    if (!(s.sampler_known[reg / 64] & (1ull << (reg % 64))))
        return false;
    *value = s.constant[reg];
    return true;
}

inline bool sgpr_constant(const TagState& s, u32 reg, u32* value) {
    reg &= 127;
    if (!(s.constant_known[reg / 64] & (1ull << (reg % 64))))
        return false;
    *value = s.constant[reg];
    return true;
}

#define NO_DESCRIPTOR 0xFFFF

// Mesh shaders (see write_mesh_head): the SGPR holding the wave's index in the group (bits 27:24), the
// VGPR holding the thread's vertex index (the group's index times its threads, plus the thread's), the
// most vertices or primitives a desktop group outputs and the most threads it has.
#define MESH_WAVE_INFO_SGPR      3
#define MESH_VERTEX_VGPR         5
#define MESH_INPUT_VGPRS         8 // VGPRs the geometry stage starts with
#define MESH_MAX_OUTPUTS         256
#define MESH_MAX_DESKTOP_THREADS 128
#define MESH_TOPOLOGY_LINES      2 // ShaderInfo::mesh_topology (else triangles)
#define SENDMSG_GS_ALLOC_REQ     9 // s_sendmsg: the group's vertex and primitive counts (in m0)

// One past the last user SGPR.
inline u32 mesh_user_end(const ShaderInfo& info) {
    return info.user_sgpr_first + info.user_sgprs;
}

// The first user SGPR that root data can be in.
inline u32 gfx7_first_root_sgpr(const ShaderInfo& info) {
    return info.gfx7_uses ? 0 : CONSOLE_GFX7_FIRST_ROOT_SGPR;
}

// The dwords of the user data constant buffer. GFX7 root data can go on past the user SGPRs, and end before
// them (see ShaderInfo::gfx7). Xbox One has no per-pixel quad sample masks, whose slot it would share.
inline u32 user_data_dwords(const ShaderInfo& info) {
    if (!info.gfx7)
        return info.ps_quad_mask && info.user_sgprs < SHADER_QUAD_MASK_SLOT + 2 ? SHADER_QUAD_MASK_SLOT + 2
                                                                                : info.user_sgprs;
    if (!info.parameter_count)
        return 0;
    const UserDataParameter& last = info.parameters[info.parameter_count - 1];
    return (u32)last.sgpr + last.dwords;
}

// A pixel shader attribute read: which components, and how it is interpolated.
enum Interpolation : u8 {
    INTERP_NONE,
    INTERP_PERSPECTIVE,
    INTERP_PERSPECTIVE_CENTROID,
    INTERP_PERSPECTIVE_SAMPLE,
    INTERP_LINEAR,
    INTERP_LINEAR_CENTROID,
    INTERP_LINEAR_SAMPLE,
    INTERP_FLAT,
};

// The pixel shader input VGPRs: SPI_PS_INPUT_ADDR bits, which bring k_ps_input_vgprs[bit] VGPRs each, in
// this order.
enum PsInput : u8 {
    PS_PERSP_SAMPLE,
    PS_PERSP_CENTER,
    PS_PERSP_CENTROID,
    PS_PERSP_PULL_MODEL,
    PS_LINEAR_SAMPLE,
    PS_LINEAR_CENTER,
    PS_LINEAR_CENTROID,
    PS_LINE_STIPPLE,
    PS_POS_X,
    PS_POS_Y,
    PS_POS_Z,
    PS_POS_W,
    PS_FRONT_FACE,
    PS_ANCILLARY,
    PS_SAMPLE_COVERAGE,
    PS_POS_FIXED_PT,
};

extern const u8 k_ps_input_vgprs[16];

#define SHADER_MAX_PC_POOLS 16

struct PcPool {
    u32 base_off;
    u32 dwords;
    bool code; // the code pool (register_code_pool), read at offsets known only at run time
};

// What a program does with the descriptor at a known place in a table (see find_slot_uses).
enum : u8 {
    SLOT_WRITTEN = 1, // stores or atomics through it: it must be an unordered access view
    SLOT_SAMPLED = 2, // sampled through it: it must be a shader resource view
};

struct SlotUse {
    u8 parameter;
    u8 flags;
    u16 index;
};

#define SHADER_MAX_SLOT_USES 256

// Masks a vector instruction reads as data: their bits are ballots, computed before the instruction
// (outside its EXEC guards, where every lane takes part).
#define SHADER_MAX_HOISTED 8

// The XORs of three-XOR register swaps (see find_xor_swaps in translate.cpp).
enum XorSwapRole : u8 {
    SWAP_NONE,
    SWAP_EXCHANGE,        // the first XOR, which exchanges the registers' tags
    SWAP_STEP,            // the other two
    SWAP_EXCHANGE_SECOND, // the second XOR exchanging them: the second register is read between the first two
};

struct Translator {
    const ShaderInfo* info;
    const ShaderTarget* target;
    TranslatedShader* out;
    const u8* code;
    u32 code_size;
    u32 code_tag; // shader_code_tag of the code: the program's name in the miss record
    Program program;
    u32 vgpr_count; // logical guest allocation, 0 if unknown
    TagState* block_entry; // tags at each block's start
    bool* block_reached;   // per block: control can get there (the others aren't emitted)
    u8* xor_swap_role;     // per-instruction: a XorSwapRole
    // SGPRs each block may read before writing them (directly or in blocks after it).
    u64 (*live_in)[2];
    // Those of them it may read as plain values (see analyze_liveness).
    u64 (*value_live_in)[2];
    u64 (*flat_defs)[2]; // retained to account for injected loop-cap reads after planning
    TagState tags;   // tags before the instruction being emitted
    u32 inst_offset; // the instruction being emitted, for messages
    u32 inst_index;  // and its index in the program
    bool copying;    // it copies registers as they are (copies_tags): descriptor addresses too
    Text body;       // the program's statements; declarations are written around them
    u32 depth;       // indentation of emitted statements
    bool failed;

    u8 sgpr_used[128];
    u8 vgpr_used[256];
    bool scc_used;
    bool far_jumps;         // the control flow jumps through go_ (see translate_flow.cpp)
    u32 ps_input_vgpr[16];  // pixel shaders: first VGPR of each SPI_PS_INPUT_ADDR input, or ~0u
    u8 attribute_modes[32]; // pixel shaders: interpolations each attribute is read with (1 << mode)
    u32 attribute_halves;   // pixel shaders: attributes interpolated as 16-bit halves of their dwords
    u8 vs_fetch_components[SHADER_MAX_VERTEX_ELEMENTS]; // vertex shaders: dwords fetched per element
    bool fetch_typed[SHADER_MAX_VERTEX_ELEMENTS];
    u8 fetch_class[SHADER_MAX_VERTEX_ELEMENTS]; // typed fetches: 0 float, 1 uint, 2 sint
    u8 param_components[32];
    u8 position_exported;
    bool clip_written; // vertex shaders: clip (cull) distances exported, declared from vs_out_cntl
    bool cull_written;
    bool mesh_primitive_exported;
    u8 target_compressed[8];
    // Pixel shaders: per render target, 0 for float outputs, 1 unsigned and 2 signed integer ones (the
    // export formats UINT16 and SINT16 are integer targets').
    u8 target_integer[8];
    // Pixel shaders without a color or depth export: main returns nothing (see emit_program).
    bool ps_without_outputs;
    bool needs_descriptor_info;
    bool needs_indexed_offset; // the HLSL helper indexed_offset (see buffer_bounds_readable)
    bool needs_write_miss;     // the HLSL helper note_read_only_store (see SHADER_SHADOW_READ_ONLY)
    bool needs_loop_cap_note;  // the HLSL helper note_loop_cap (see SHADER_LOOP_CAP_PIXEL)
    bool needs_loop_cap_flag;  // the HLSL local capped_ for breaking loops in groups with s_barrier
    bool uses_lds;
    // How the program orders memory between the waves of its dispatch (find_memory_ordering): whether it
    // writes memory other waves read (stores and atomics through descriptors), invalidates L1 (gl1_inv:
    // it wants stores of other groups, device scope) or the scalar cache (dcache_inv: its scalar loads
    // want new stores), and loads past the near caches (glc/dlc).
    bool writes_memory;
    bool device_scope;
    bool scalar_invalidation;
    bool coherent_loads;
    bool wave32; // the console wave size
    // Console lanes map exactly onto desktop lanes (compute, see translate.h): masks are tracked as
    // masks or data and converted between, cross-lane operations reach the whole console wave. Without
    // it (graphics) each desktop thread runs a console lane of whatever desktop wave it lands in.
    bool exact;
    u8 lanes;      // console lanes per desktop thread: 2 for emulated wave64 in exact mode, else 1
    u8 wave_lanes; // desktop wave size in exact mode: 64 for native wave64 compute, else 32
    u8 half;       // the half (console lanes 32 * half + desktop lane) a per-lane instruction is emitted for
    bool in_lane_op;  // emitting a per-lane instruction (inside its EXEC guards)
    bool exec_bits;   // the scalar result being written is data: written to EXEC, it is converted
    u32 wave_threads; // exact mode: threads per group, console waves per group
    u32 group_waves;
    bool may_split; // set before translate_prepare: the front end can run wave64 programs as split waves
    // Wave64 program run as two independent desktop waves of 32 per console wave, one lane per thread (see
    // waves_split). Of a mask's two dwords only the first is used, whichever half the wave is; group_waves
    // counts the desktop waves.
    bool split;
    u8 hoisted[SHADER_MAX_HOISTED]; // SGPRs read before the halves of the instruction being emitted
    u32 hoisted_count;
    bool dpp_active;
    bool dpp_has_mask;
    u64 root_used;       // root descriptor parameters read
    u32 sampler_compare; // inline samplers used for comparisons, by index
    PcPool pc_pools[SHADER_MAX_PC_POOLS];
    u32 pc_pool_count;
    // Spill VGPRs (see analyze_tags): slot of each VGPR (0xFF: none) and the lanes each slot uses.
    u8 spill_vgprs[SHADER_MAX_SPILL_VGPRS];
    u8 spill_vgpr_count;
    u8 spill_slot[256];
    u64 spill_lanes[SHADER_MAX_SPILL_VGPRS];
    // Per instruction (see find_spills_apart): 1 for a v_readlane_b32 at a constant lane of a spill VGPR
    // that reads what ordinary instructions left in the register (a wave reduction's result, say), not a
    // parked SGPR. Null: none.
    u8* lane_read_value;
    // Descriptors at known places that the program writes or samples through (find_slot_uses); with
    // more than fit, the rest count as unknown.
    SlotUse slot_uses[SHADER_MAX_SLOT_USES];
    u32 slot_use_count;
    // Ray tracing (the program has image_bvh*_intersect_ray, see TAG_BVH). The descriptors TAG_BVH names,
    // in the order the analysis meets them (their root parameter << 6 | their slot in the table), which it
    // adds to as it goes: the order only decides which descriptors are BVH_OTHER_DESCRIPTORS. Then the
    // descriptors whose structures the intersections go through (find_acceleration_structures), by
    // their TAG_BVH bits. Translated code runs them against an empty structure: memory read through them
    // reads 0, every intersection misses.
    bool ray_tracing;
    mutable u16 bvh_descriptor[BVH_MAX_DESCRIPTORS];
    mutable u32 bvh_descriptor_count;
    u32 bvh_structures;
    ExecNesting* exec_nesting;
    // The traversal regions and what goes in and out of them (translate_rt.h), for the IR front end, which
    // lifts them onto desktop ray queries.
    RtAnalysis* rt;
    // Every traversal region is lifted: the structures' memory holds the stand-in nodes builds write (see
    // SHADER_RT_NODE_BYTES), which reads through the descriptors go to as to any title memory (through
    // the address directory) rather than reading 0.
    bool rt_memory;

    // Vector writes that may write every lane (see translate_lanes.cpp): per instruction, and for the
    // instruction being emitted. keep_exec_guards turns the analysis off; lane_check_failed: emission
    // found an instruction the analysis modelled wrongly (translation starts over without it).
    u8* lane_write;
    bool keep_lane_liveness; // flat IR needs live-in sets at guest joins
    bool keep_exec_guards;
    bool write_all_lanes;
    bool lane_check_failed;
    u32 lane_written; // destination registers write_vgpr wrote for the instruction being emitted

    // Scratch strings for operand expressions (a ring: an expression stays valid for a while).
    char ring[32][320];
    u32 ring_at;
};

// Value types of operands, which decide how inline constants read.
enum OperandType : u8 {
    TYPE_32,
    TYPE_16,
    TYPE_64,
};

// The descriptor that dword `at` of a packed table is of (ShaderInfo::gfx7_uses), nullptr for none.
const Gfx7Use* find_gfx7_use(const Translator& t, u32 at);

void translator_fail(Translator& t, const char* format, ...);
// Everything before emission, shared by the HLSL and IR front ends: decodes the program, builds its blocks,
// picks the wave size and lanes, runs the tag, liveness and lane analyses and find_slot_uses. False with
// out->error set. translate_release frees what it allocated (also after a failure).
bool translate_prepare(Translator& t, const void* code, u32 size, const ShaderInfo& info,
                       const ShaderTarget& target, TranslatedShader* out, bool keep_exec_guards,
                       Program* prepared = nullptr, bool defer_summary = false, FlatRetryTags* retry = nullptr);
void translate_memory_summary(Translator& t);
void normalize_flat_tail_state(TagState& s);
bool same_flat_tail_state(const TagState& a, const TagState& b);
// The complete per-instruction lane/spill/idiom choices; absent tables mean conservative defaults.
inline u8 flat_tail_annotation(const Translator& t, u32 i) {
    return (t.lane_write ? t.lane_write[i] : 0) | (t.lane_read_value ? t.lane_read_value[i] << 1 : 0) |
           (t.xor_swap_role ? t.xor_swap_role[i] << 2 : 0);
}
bool flow_share_flat_tails(Translator& t, u32 minimum_loads = 0);
void translate_release(Translator& t);
void detect_wave_size(Translator& t);
// The tags an instruction's operands have where it reads them (descriptor operands, see
// TagState::loaded_source_sgpr): emitters apply it before emitting an instruction, tags_transfer first.
void tags_prepare(TagState& s, const RdnaInst& in);
void tags_transfer(const Translator& t, TagState& s, const RdnaInst& in, u32 inst_idx = ~0u);
// Whether an instruction copies register values as they are, so that its results keep their sources'
// tags (moves, spills, recognized swaps). Everything else computes values: its sources are read as
// values (register_data). tags_transfer and emission both decide by this.
bool copies_tags(const Translator& t, const TagState& s, const RdnaInst& in, u32 inst_idx);
// GFX7: whether the instruction edits a loaded descriptor dword in one of the ways translated code follows:
// clearing the number format of an image's dword 1 (UNORM, to read stored values without their gamma), for
// which the slot after the image's has a view, and setting a sampler's coordinate truncation in dword 0,
// which desktop samplers have already where it changes anything. The register keeps the dword's address.
#define GFX7_IMAGE_UNORM_MASK   0xC3FFFFFFu
#define GFX7_SAMPLER_TRUNCATION 0x08000000u
bool descriptor_edit(const Translator& t, const TagState& s, const RdnaInst& in);
// Whether a scalar register holding a loaded descriptor dword on one path into a block only becomes a
// value there: the path reads the dword from the descriptor shadow as it jumps (see tags_merge).
bool join_converts(Tag tag);
// A register read as a value by the instruction being emitted: `raw` (its HLSL variable), or, for a
// loaded descriptor dword (which translated code holds the heap address of), the dword from the
// descriptor shadow. Fails translation where neither is the register's value. `vector`: a vector
// register, whose lanes outside EXEC hold no address to read.
const char* register_data(Translator& t, Tag tag, const char* raw, bool vector);
// An SGPR read as a value (register_data); with exact lanes, a mask reads as its bits.
const char* sgpr_data(Translator& t, u32 reg);
const char* vgpr_data(Translator& t, u32 reg);
// Records which descriptors at known places the program writes or samples through (SLOT_* flags), which
// decides the desktop view of accesses through them. translate_memory.cpp
void find_slot_uses(Translator& t);
// The descriptors (TAG_BVH bits) an intersection's acceleration structure address is computed from, 0 if
// none. translate.cpp
u32 intersection_descriptors(const TagState& s, const RdnaInst& in);
// Ray tracing programs: the descriptors whose acceleration structures the intersections go through
// (t.bvh_structures), from the TAG_BVH of each intersection's structure address. Fails translation for
// an intersection whose address the translator can't trace to descriptors. translate_memory.cpp
bool find_acceleration_structures(Translator& t);
// Whether an address (its low and high dwords' tags) is computed from the descriptor of an acceleration
// structure the program's intersections go through: memory an empty structure has nothing in, which reads
// 0.
bool bvh_address(const Translator& t, Tag lo, Tag hi);
// An intersection with an empty acceleration structure: the node it tests holds nothing, whatever the
// node. The node pointer's low three bits are its type. Triangle nodes (0-3) report a miss as the hardware
// does: a distance t_num / t_denom of +inf / 1.0, past any ray's extent, and barycentrics of 0. Box nodes
// (4, 5) report no children, and so do the types the hardware doesn't test (6 instance, 7 procedural):
// four invalid node pointers (all bits set), which traversal takes as nothing to visit.
#define BVH_NODE_TYPE_MASK 7u
#define BVH_FIRST_BOX_NODE 4u
#define BVH_INVALID_NODE   0xFFFFFFFFu
extern const u32 k_bvh_triangle_miss[4];
// Intersections write four dwords (the hardware has no other form); fails translation for anything else.
bool check_intersection_form(Translator& t, const RdnaInst& in);
// Whether the instruction being emitted is an XOR of a register swap (see find_xor_swaps), which works on
// registers as they are held: with exact lanes, a lane mask with data exchanges their bits as they are, the
// mask's form going with its tag (converting the operands to one form would leave the other register in
// the wrong one).
inline bool in_xor_swap(const Translator& t) {
    return t.xor_swap_role && t.xor_swap_role[t.inst_index] != SWAP_NONE;
}

// Mesh shaders cannot pin [WaveSize(32)] in DXIL, so on GPUs whose waves may exceed 32 lanes (e.g. AMD
// RDNA Wave64), each 64-lane desktop wave runs two independent 32-lane subwaves (lanes 0..31 and 32..63),
// one console wave each.
inline bool mesh_subwave(const Translator& t) {
    return t.info->stage == SHADER_MESH && (t.target->wave_min != 32 || t.target->wave_max != 32);
}
// True when a Wave64 compute shader runs directly on 64-lane desktop waves ([WaveSize(64)], 1 console
// lane per desktop thread) instead of emulating two lanes per thread in Wave32.
inline bool native_wave64(const Translator& t) {
    return t.exact && !t.wave32 && t.wave_lanes == 64;
}
inline u32 mask_tag_part(const Translator& t, Tag tag) {
    return native_wave64(t) ? (tag_payload(tag) & 1u) : 0u;
}
// A v_readlane/v_writelane lane operand known at translation time (a literal or inline integer), in the
// wave's lane range.
bool constant_lane(const Translator& t, const RdnaOperand& o, u32* lane);
// The spill slot and lane the v_writelane_b32/v_readlane_b32 at instruction `index` (~0u: unknown) parks
// an SGPR in or reloads one from (see find_spill_vgprs); false for any other lane access.
bool spill_access(const Translator& t, const RdnaInst& in, u32 index, u32* slot, u32* lane);
// Wave64 programs: whether the v_readlane_b32 at instruction `index` reads an upper lane holding the result
// of a whole-wave reduction as compilers emit it; `*combine` is the VALU operation it combines lanes with.
// translate.cpp
bool wave64_reduction_read(const Translator& t, u32 index, RdnaOp* combine);
// Wave32 programs without exact lanes: whether the v_readlane_b32 at instruction `index` reads a value the
// whole wave combined by `*combine`. A desktop wave of 64 lanes runs two console waves, so any one lane holds
// one half's; the desktop wave's reduction covers both.
bool wave32_reduction_read(const Translator& t, u32 index, RdnaOp* combine);
// A v_readlane_b32 of an upper lane (instruction `index`) in a whole-wave section of a wave64 program
// without exact lanes: what it reads on a 32-wide desktop wave, the identity (`identity`, `value`) or what a
// low lane (`lane`) holds (see translate.cpp). False where the simulation can't tell.
struct UpperLaneRead {
    bool identity;
    u32 value;
    u32 lane;
};
bool wave64_upper_read(const Translator& t, u32 index, UpperLaneRead* out);
// Exact lanes: whether a register holding `out` where a block ends goes into a block starting with
// `entry` as a mask converted to its bits (see merge_tag in translate.cpp).
bool edge_converts(const Translator& t, Tag out, Tag entry);
bool sgpr_live_in(const Translator& t, u32 block, u32 reg);
bool sgpr_value_live_in(const Translator& t, u32 block, u32 reg);
// Exact lanes: whether an SGPR holds data that reads the same as a mask (all bits clear or set).
bool sgpr_neutral(const TagState& s, u32 reg);
bool picks_registers_at_run_time(RdnaOp op);
bool relative_vgpr_move(RdnaOp op);
inline bool relative_vgpr_src(RdnaOp op) { return relative_vgpr_move(op) && op != OP_V_MOVRELD_B32; }
inline bool relative_vgpr_dst(RdnaOp op) { return relative_vgpr_move(op) && op != OP_V_MOVRELS_B32; }
bool check_relative_vgpr_move(Translator& t, const RdnaInst& in);
bool relative_vgpr_read(const Translator& t, const RdnaInst& in, u32 reg);
// Whether destination `d` is a lane mask result (compares, carries, saveexec): one dword in wave32,
// whatever the operand says.
bool writes_lane_mask(const RdnaInst& in, u32 d);
// The registers [a, a + width) and [b, b + width) a recognized three-XOR swap exchanges, at its first
// XOR (see find_xor_swaps); false for any other instruction.
bool xor_swap_registers(const Translator& t, u32 inst_idx, u32* a, u32* b, u32* width);
// Decides which vector writes may write every lane: those whose lanes outside EXEC nothing reads before
// they are overwritten. translate_lanes.cpp
bool analyze_lane_writes(Translator& t);
// Whether the analysis takes an instruction's vector write to replace its destination outright (not
// reading the old value): emission must not read it then (see lane_check_failed).
// EXEC nesting retained for ray queries and flat register merges (Translator::exec_nesting,
// null where the analysis doesn't settle): its chains of EXEC versions before each
// instruction and its liveness of vector registers where blocks start. exec_nesting_inside: whether
// instruction `use` runs with its EXEC inside the EXEC instruction `def` ran with, assuming no path between
// them makes `def`'s version again (callers rule out paths around loops). exec_nesting_live: whether some
// lanes of a vector register are live where a block starts.
bool exec_nesting_inside(const ExecNesting* n, u32 use, u32 def);
bool exec_nesting_live(const ExecNesting* n, u32 block, u32 vgpr);
void exec_nesting_release(ExecNesting* n);
bool lane_write_replaces(const Translator& t, const RdnaInst& in);
// Whether emission wrote every destination register the analysis takes an instruction to write
// (`written`: a bit per register, from write_vgpr).
bool lane_write_complete(const Translator& t, const RdnaInst& in, u32 written);
// Marks (a byte per register) the vector registers an instruction reads, destinations it keeps part of
// (or stores from) included.
void vector_registers_read(const RdnaInst& in, u8* regs);
void emit_program(Translator& t);
// A block's instructions; t.tags ends as the state where it ends. translate_emit.cpp
void emit_block(Translator& t, u32 b);
// The condition under which the jump ending a block is taken (with `negate`: not taken).
const char* branch_condition(Translator& t, const RdnaInst& in, bool negate);
// The program's blocks as structured control flow (or the dispatcher). translate_flow.cpp
void emit_control_flow(Translator& t);
// For front ends that keep the block graph as it is (the IR, which needs only a reducible graph): the
// blocks reached from the first one in reverse postorder (`rpo`, room for block_count entries; `*count`
// of them). Returns why the graph can't be kept (a loop with several entries, a loop with no way out, out
// of memory), or nullptr. With `loop_caps` (block_count entries), also each block's loop cap (see
// SHADER_LOOP_CAP_PIXEL): the most runs of the body of the loop it heads per entry, 0 for blocks heading no
// loop and for loops whose trip count the program fixes within SHADER_LOOP_CAP_FIXED, which need no
// counter. translate_flow.cpp
const char* flow_block_order(const Translator& t, u32* rpo, u32* count, u32* loop_caps = nullptr,
                             bool* out_reducible = nullptr);
// Join conversions on the edge to block `next` (see translate_flow.cpp); with `emitting` false, only
// whether there are any.
bool emit_join_conversions(Translator& t, s32 next, bool emitting);
// For failure messages: why register `reg` (a VGPR if `vector`) holds nothing the translator can place
// where the instruction being emitted reads it: the instruction that last wrote it in the block, or
// what each path into the block brings. Failure paths only (it repeats analysis).
void describe_tag_loss(const Translator& t, bool vector, u32 reg, char* out, usize size);

// Formatting into the scratch ring.
const char* fmt(Translator& t, const char* format, ...);
// Statements at the current depth.
void emit(Translator& t, const char* format, ...);
void use_sgpr(Translator& t, u32 reg);
void use_vgpr(Translator& t, u32 reg);
// Source operand `i` as a uint expression (dword `part` of a wider operand), without modifiers.
const char* src_u32(Translator& t, const RdnaInst& in, u32 i, OperandType type = TYPE_32, u32 part = 0);
// Source operand `i` as a float expression with its abs/neg modifiers.
const char* src_f32(Translator& t, const RdnaInst& in, u32 i);
const char* sgpr(Translator& t, u32 reg);
const char* vgpr(Translator& t, u32 reg);
// A vector register's variable for one half (two lanes per thread; the half is ignored otherwise).
const char* vgpr_half(Translator& t, u32 reg, u32 half);
// Writes a vector destination (EXEC-guarded, honoring SDWA destination selects).
void write_vgpr(Translator& t, const RdnaInst& in, u32 reg, const char* value);
// Writes a scalar destination dword; writes to null are dropped.
void write_sgpr(Translator& t, const RdnaOperand& dst, u32 part, const char* value);
// Writes a full 64-lane mask value to a scalar register pair (native wave64).
void write_mask64(Translator& t, const RdnaOperand& dst, const char* value);
// A float result with the instruction's output modifier and clamp, as uint bits.
const char* float_result(Translator& t, const RdnaInst& in, const char* value);
// Lane mask registers in this wave size.
u32 mask_dwords(const Translator& t);

// The EXEC test for the lanes being emitted: one per half for two lanes per thread.
const char* exec_cond(const Translator& t);
// Operand `i` (dword `part`) in mask form: masks as they are, data bits converted to this lane's bit
// broadcast.
const char* mask_operand(Translator& t, const RdnaInst& in, u32 i, u32 part);
// Operand `i` as a 64-lane mask value (native wave64).
const char* mask_operand64(Translator& t, const RdnaInst& in, u32 i);
// Operand `i` (dword `part`) in mask form for half `dst_part` (0: lanes 0..31, 1: lanes 32..63) in native wave64.
const char* mask_half_operand(Translator& t, const RdnaInst& in, u32 i, u32 src_part, u32 dst_part);
// Converts a TAG_MASK expression `expr` (with tag `tag`) to its 32-bit scalar bits (ballot .x or .y).
const char* mask_bits_of(Translator& t, const char* expr, Tag tag);
// Operand `i` (dword `part`) as it is held, mask or data (moves keep the form, the tags follow).
const char* raw_operand(Translator& t, const RdnaInst& in, u32 i, u32 part);
// The value of a constant expression as operands are written ("0u", "0x%08xu").
bool literal_value(const char* expr, u32* value);
// A dword of bits in mask form (constants fold).
const char* lane_mask_of(Translator& t, const char* bits);
// Whether a wave64 program may run each of its waves as two of 32 lanes that know nothing of each other
// (translate_split.cpp).
bool waves_split(const Translator& t);
// Whether an SGPR holds a mask in this exact-mode program (EXEC always does).
bool sgpr_is_mask(Translator& t, u32 reg);
// The mask dword a per-lane instruction's lane mask result goes to (0 for one lane per thread).
u32 lane_mask_part(const Translator& t);

bool is_scalar_register(const RdnaOperand& o); // SGPRs and special registers below 128 but null
// Some graphics operands represent one predicate per host lane rather than a numeric dword.
inline bool graphics_mask_operand(Translator& t, const RdnaOperand& o) {
    if (o.kind == OPND_VGPR)
        return tag_kind(t.tags.vgpr[o.reg & 255]) == TAG_MASK;
    return is_scalar_register(o) && sgpr_is_mask(t, o.reg);
}
// Exact lanes: instructions emitted once for the console wave. Scalar ones, and vector ones reaching
// across lanes in ways one half at a time can't (they name both halves themselves).
bool whole_wave(const Translator& t, const RdnaInst& in);
bool is_valu(const RdnaInst& in);
// Operands vector instructions read as lane masks (the lane's bit): selects and carries in.
bool mask_position(const RdnaInst& in, u32 i);
bool reads_any(const RdnaInst& in, u32 reg, u32 width); // reads a scalar in [reg, reg + width)
bool writes_sgpr(const RdnaInst& in, u32 reg); // whether a destination covers scalar register `reg`

// Desktop groups get 32 KiB of LDS, console ones up to 64 KiB.
#define DESKTOP_MAX_LDS_BYTES 32768

// The LDS the program's group allocates (all of it where the pipeline doesn't say), or 0 without LDS
// accesses (t.uses_lds).
u32 program_lds_bytes(const Translator& t);

// --- vertex and mesh outputs, shared by the front ends (translate_emit.cpp) ----------------------------

// Clip and cull distances, by PA_CL_VS_OUT_CNTL: position exports after pos0 hold, in this order and
// each only if enabled, the misc vector (point size, edge flag, layer, viewport), distances 0-3 and
// distances 4-7. A distance clips if its clip bit is set, else culls if its cull bit is, else nothing
// uses it. An export after pos0 that no enabled vector lands on is not read at all (dropped).
#define VS_OUT_MISC_VECTOR (1u << 21)
#define VS_OUT_DISTANCES_0 (1u << 22)
#define VS_OUT_DISTANCES_4 (1u << 23)

enum PositionSlot : u8 {
    POSITION_SLOT_NONE,
    POSITION_SLOT_MISC,
    POSITION_SLOT_DISTANCES_0,
    POSITION_SLOT_DISTANCES_4,
};

// What position export `pos` (1..4) holds.
PositionSlot position_slot(u32 vs_out_cntl, u32 pos);
u32 clip_distance_mask(u32 vs_out_cntl);
u32 cull_distance_mask(u32 vs_out_cntl);

// The desktop arrays of one kind of distance (clip or cull). The eight hardware distances are shared by
// both kinds, so cull distances that follow clip distances (the usual order) don't start at 0: each array
// starts at its kind's first enabled distance, else it would begin with a hole per distance of the other
// kind, and legal mixes would pass the desktop's limit of eight in total. Holes between enabled distances
// of one kind keep their place (written as 0).
struct DistanceArray {
    u32 mask;  // the hardware distances of this kind
    u32 first; // the hardware distance at component 0
    u32 count; // components declared: through the highest enabled distance
};

DistanceArray distance_array(u32 mask);

// Desktop mesh groups have 28 KiB of group shared memory.
#define DESKTOP_MAX_MESH_LDS_BYTES 28672

// Whether the program is one of a mesh pipeline, its parameters linked (ShaderInfo::mesh_param_link).
inline bool mesh_params_linked(const ShaderInfo& info) {
    return info.mesh_param_link[0] != 0;
}

// Desktop mesh shader output limits (DirectX-Specs MeshShader.md, checked by DXIL validation as
// SmMeshVSigRowCount / SmMeshShaderOutputSize): 32 vertex signature rows, and 4 bytes per declared
// vertex component times the vertex count rounded up to a multiple of 32, plus the same for per-primitive
// components (translated programs declare none), within 32 KiB.
#define DESKTOP_MAX_MESH_OUTPUT_ROWS  32
#define DESKTOP_MAX_MESH_OUTPUT_BYTES 32768
inline u32 mesh_output_bytes(u32 vertex_components, u32 vertices) {
    return 4u * vertex_components * ((vertices + 31u) & ~31u);
}

// What a translated mesh program needs that only emission finds out (exports, the input registers it
// reads, its group shared memory), from t.position_exported, t.mesh_primitive_exported, t.vgpr_used and
// t.uses_lds; fails translation where it falls short.
bool check_mesh_program(Translator& t);

bool emit_alu(Translator& t, const RdnaInst& in);    // translate_alu.cpp
bool emit_memory(Translator& t, const RdnaInst& in); // translate_memory.cpp

// --- graphics stage decisions shared by the front ends (translate_emit.cpp, translate_memory.cpp) -------

// Pixel shaders: the first VGPR of each SPI_PS_INPUT_ADDR input (t.ps_input_vgpr, ~0u if absent).
void layout_ps_inputs(Translator& t);
// Whether the program reads `reg` before writing it, taken in program order (input VGPRs are read where
// the program starts, before their registers are reused).
bool vgpr_live_in(const Translator& t, u32 reg, bool relative = true);
// The interpolation the I/J VGPR pair holding `reg` where instruction `at` reads it stands for, INTERP_NONE
// if none.
Interpolation interpolation_of(const Translator& t, u32 reg, u32 at);
// Raw dword vertex fetches read their element as this many 32-bit unsigned integers (a DXGI_FORMAT).
u32 raw_element_format(u32 components);

// Vertex element formats: components and bytes per component (0 for packed formats), and which input
// assembler component each component in memory becomes.
struct FormatLayout {
    u8 components;
    u8 component_bytes;
    u8 order[4];
    u8 value_class; // 0 float (also unorm/snorm), 1 uint, 2 sint
};

bool vertex_format_layout(u32 format, FormatLayout* out);

// Where the bytes a vertex fetch through `slot` reads at `offset` in the vertex come from: the layout
// element, its layout, and the component (formatted fetches) or dword (raw ones) they start at. A formatted
// fetch converts components of the element holding its bytes. A raw fetch reads bytes as they are, which a
// raw element (raw_element_format) read from the same start reads too, whichever element or padding they
// belong to: a raw fetch's dword is placed in the element its previous dword went to (`previous`, ~0u for
// the first) while within that element's first four dwords, and else in the element holding it. False if
// the bytes can't be placed (with the reason if `report`).
bool vertex_fetch_place(Translator& t, const RdnaInst& in, u32 slot, u32 offset, u32 previous, bool report,
                        u32* element, FormatLayout* layout, u32* first);

// --- memory decisions shared by the front ends (translate_memory.cpp) ---------------------------------
//
// What an access goes through and how desktop views it: the IR front end takes the same decisions as the
// HLSL one from these.

// Where the descriptor in registers [reg, reg + dwords) comes from. Translated code keeps only the heap
// address of a descriptor loaded from the heap (in its first register), so a descriptor works as one
// only if every dword was loaded from the same slot and left alone, except the dwords in `may_change`
// (by bit), which the access at hand reads as values or not at all.
enum DescriptorOrigin {
    ORIGIN_HEAP,            // loaded from one slot of the heap `heap`, unchanged
    ORIGIN_CONSTANT,        // every dword known at translation time
    ORIGIN_PARTLY_CONSTANT, // some dwords known, others not
    ORIGIN_MODIFIED,        // loaded from the heap, then changed
    ORIGIN_MIXED,           // loaded from the heap on some paths only
    ORIGIN_OTHER_HEAP,      // loaded from the other heap
    ORIGIN_ASSEMBLED,       // dwords from different slots or tables
    ORIGIN_UNKNOWN,         // nothing the translator can place
};

DescriptorOrigin descriptor_origin(const Translator& t, u32 reg, u32 dwords, u32 heap, u32 may_change = 0);
const char* origin_text(DescriptorOrigin origin);
// Buffer descriptor dwords an access through a desktop view of the slot's buffer ignores (may_change).
u32 buffer_fields_unused(bool typed, bool indexed);

// How an access views a descriptor from the heap on desktop: read-only (shader resource views), read-write
// (unordered access views), or by the kind the shadow records for the slot, which translated code branches
// on (uniformly: descriptors are in scalar registers).
enum ViewAccess {
    VIEW_READ_ONLY,
    VIEW_READ_WRITE,
    VIEW_BY_SHADOW,
};

// What the program does through the descriptor in `reg` elsewhere (SLOT_* flags), if it is at a known
// place.
u8 slot_flags(const Translator& t, const TagState& s, u32 reg);
// The view for an image access through the descriptor in `reg` that writes, samples or only reads; fails
// translation for a slot the program both writes and samples through.
bool view_access(Translator& t, const RdnaInst& in, u32 reg, bool writes, bool samples, ViewAccess* out);
// The view for a buffer access through the descriptor in `reg` (scalar and vector buffer instructions):
// read-write, as every buffer view is an unordered access view on desktop (see ShadowViewKind), but for
// formatted loads (`typed_load`, through a typed view) from a slot the program doesn't write through, which
// take the kind the shadow records (typed views of formats the device can't load through unordered access
// views are shader resource views).

// A scalar load of descriptors from a table (its address in src[0]): how far into the table the program
// reads (TranslatedShader::table_reach). Console tables are plain memory, and programs may read past the
// ranges their root signature declares.
void note_table_reach(Translator& t, const RdnaInst& in);

// Constant data in the code (a buffer descriptor based on s_getpc_b64 plus an offset): its pool in
// t.pc_pools, added on first use, or -1.
s32 register_pc_pool(Translator& t, u32 rsrc_reg);
// Constant data in the code at a code address known only at run time (one of several picked on different
// paths, or one plus a per-lane index): the pool of the code's dwords from the lowest address the program
// makes from s_getpc_b64 to the end of the code (registered on first use), or -1. Translated code holds code
// addresses as offsets into the program, so a read at run-time offset A takes dword (A - base) / 4; reads
// below the base or past the end read 0.
s32 register_code_pool(Translator& t);
// Whether a load through a code address descriptor (TAG_PC) reads the code pool: its address is known only
// at run time.
bool reads_code_pool(const Translator& t, u32 rsrc_reg);
// Whether the buffer descriptor in registers [reg, reg + 4) can be read as its dwords at run time, for
// accesses through the address directory (see translate.h): each dword a plain value, or one loaded from a
// resource slot and unchanged (read from the descriptor shadow, see register_data).
bool descriptor_readable(const Translator& t, u32 reg);
// Whether the 64-bit address in registers [reg, reg + 2) (VGPRs if `vector`) reads through the address
// directory: plain values both, and not known to be below 4 GiB, where only descriptor heaps are (translated
// code holds addresses in them as desktop heap offsets, which joins of different heaps' addresses leave
// behind as plain values).
bool directory_address(const Translator& t, bool vector, u32 reg);

// Buffer instructions.
u32 buffer_dwords(const RdnaInst& in); // data registers a load writes (without the TFE status)
bool is_d16_format(RdnaOp op);         // formatted, two 16-bit components per register
bool is_store(RdnaOp op);
bool is_format_access(RdnaOp op);
bool is_buffer_atomic(RdnaOp op);
bool is_image_atomic(RdnaOp op);

enum MtbufNum : u8 {
    MTBUF_UNORM,
    MTBUF_SNORM,
    MTBUF_USCALED,
    MTBUF_SSCALED,
    MTBUF_UINT,
    MTBUF_SINT,
    MTBUF_FLOAT,
};

// A unified buffer format: channels, their widths from bit 0 up, and how they read.
struct MtbufFmt {
    u8 channels;
    u8 bits[4];
    MtbufNum num;
};

bool mtbuf_format_info(u32 fmt_id, MtbufFmt* out);

// Samplers made of constants (see decode_sampler in translate_memory.cpp): decoded to D3D12 terms, false
// with the reason for what a desktop static sampler can't express. add_inline_sampler gives the program's
// sampler for one (added on first use), inline_sampler decodes and adds; both -1 after failing translation.
bool decode_sampler(const u32 w[4], bool compare, InlineSampler* out, const char** why);
s32 add_inline_sampler(Translator& t, const InlineSampler& s, bool compare);
s32 inline_sampler(Translator& t, const RdnaInst& in, const u32 words[4], bool compare);

// What an image instruction does, from its name.
struct ImageForm {
    bool sample, gather, load, store, mip, lod, bias, lod_zero, compare, grad, clamp, offset;
    bool packed; // the _pck loads and stores: data without format conversion
};

ImageForm image_form(RdnaOp op);
// Whether an image instruction of `form` moves texel values through a view of the type of value its
// slot's view holds (see SHADER_SHADOW_ELEMENT_SHIFT): loads, stores and gathers from mip 0 that compare
// nothing. Desktop gathers from integer views, but samples, compares and filters float ones only.
bool image_takes_element(const ImageForm& form);
// Whether implicit LODs can take derivatives (compute groups of a shape desktop quads fit).
bool implicit_lod_usable(const Translator& t);

// Image address components by dimension (RdnaImageDim): coordinates, and gradient (and texel offset)
// components.
static const u8 k_dim_coords[8] = {1, 2, 3, 3, 2, 3, 2, 3};
static const u8 k_dim_grads[8] = {1, 2, 3, 2, 1, 2, 2, 2};

// Whether an instruction writes its data registers to memory (stores and atomics), and the check that
// none of them holds a loaded descriptor dword (translated code would store its heap address).
bool stores_data(const RdnaInst& in);
// buffer_gl0_inv, buffer_gl1_inv, s_dcache_inv, s_gl1_inv. Desktop caches need no invalidation, but what
// the wave reads after one may be what other waves wrote: DXIL orders that only at a fence on unordered
// access memory, which the front ends emit for them in programs that write such memory.
bool is_cache_invalidation(RdnaOp op);
// Sets t.writes_memory, t.device_scope, t.scalar_invalidation and t.coherent_loads from the reached blocks
// (translate_prepare).
void find_memory_ordering(Translator& t);
// Both backends keep scalar loads on the UAV when the program bypasses or invalidates its cache.
inline bool scalar_read_views(const Translator& t) {
    return t.target->read_views && !t.coherent_loads && !t.scalar_invalidation;
}
// Whether a fence on unordered access memory comes right before program instruction `i` (only waits
// between): an invalidation's, or the one an s_barrier carries in stages with groups (`group_barrier`).
// Front ends emit one fence per run of invalidations, none right after a fenced barrier.
bool follows_fence(const Translator& t, u32 i, bool group_barrier);
// The HLSL qualifier of the program's read-write views: "globallycoherent " where it loads past the near
// caches (t.coherent_loads), else "".
const char* coherence(const Translator& t);
// Whether the record count and OOB_SELECT dwords (2 and 3) of the buffer descriptor in `rsrc` can be read
// as the program has them (plain values, or loaded from the resource heap on every path): indexed accesses
// through heap descriptors then check the console's bounds (see indexed_offset in translate_ir_memory.cpp).
bool buffer_bounds_readable(const Translator& t, u32 rsrc);
// The byte offset in the miss record of the program's entry for stores through views registered read-only
// (SHADER_WRITE_MISS_OFFSET): one per program, from its code tag.
u32 write_miss_entry(const Translator& t);
// The byte offset in the miss record of the program's entry for loops left at their cap
// (SHADER_LOOP_CAP_OFFSET), and the entry's dword 3 for a loop capped at `cap`.
u32 loop_cap_entry(const Translator& t);
u32 loop_cap_info(const Translator& t, u32 cap);
// A buffer access through a vertex buffer descriptor (TAG_VB_DESC): false (and fails) if its registers
// hold dwords of different slots' descriptors. translate_memory.cpp
bool vertex_descriptor_whole(Translator& t, const RdnaInst& in);
bool check_stored_registers(Translator& t, const RdnaInst& in, const RdnaOperand& o);
// Whether an image instruction's translation takes derivatives across the quad (an implicit LOD): it
// reads its address registers in the neighbouring lanes too. translate_memory.cpp
bool image_reads_neighbours(const Translator& t, RdnaOp op);
// A vertex shader's call of the driver's fetch subroutine (see ShaderInfo::fetch_vgpr): its loads, in
// line. translate_memory.cpp
bool emit_fetch_subroutine(Translator& t, const RdnaInst& in);
