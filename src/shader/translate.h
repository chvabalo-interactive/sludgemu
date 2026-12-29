// Console shader translation: RDNA 2 machine code to HLSL for the desktop compiler.
//
// The model, in short:
//
// - Every register becomes a 32-bit HLSL variable of the same name. Each desktop thread runs the
//   console program for one console lane; scalar registers hold the same value in every thread.
// - Lane masks (EXEC, compare results) hold, in each thread, all ones or zero: that lane's bit,
//   broadcast. Bitwise mask operations then work unchanged, and the operations that look at the
//   whole mask (branches on EXECZ/VCCZ, bit counts) use wave intrinsics.
// - Scalar branches are uniform, so desktop waves stay converged; vector instructions only write
//   lanes whose EXEC bit is set, except where nothing reads the other lanes before they are written
//   again (see translate_lanes.cpp). The blocks between branches become structured HLSL control flow:
//   if/else, loops and labelled exits rebuilt from the dominator tree (see translate_flow.cpp).
//
// Compute (and mesh) programs run with console waves mapped exactly onto desktop waves, so that cross-lane
// operations and whole-mask queries see the console wave and nothing else:
// - The desktop wave size is pinned to 32 ([WaveSize]). A wave32 program runs one console lane per
//   desktop thread; a wave64 program runs two, console lanes L and L + 32 in desktop lane L: every
//   vector register has a variable per half (v<n>_0, v<n>_1) and vector instructions are emitted once
//   per half. Desktop groups are whole desktop waves, each one console wave (numbered at the start);
//   the console thread IDs are computed from the console wave and lane.
//   Emitting everything twice doubles the code and the registers alive, so the IR front end splits the
//   waves of programs that can't tell (most; see translate_split.cpp): two desktop waves, one console lane
//   per thread.
// - Mask dword h (exec_lo/exec_hi, vcc_lo/vcc_hi, ...) belongs to half h: in desktop lane L it holds
//   bit L of that dword, broadcast. 32-bit mask operations then work dword by dword unchanged.
// - Which registers hold masks is tracked statically (written by compares, carries, saveexec, moves
//   and bitwise operations of masks; EXEC always). Other values are plain bits, the same in every
//   thread: they are converted to the broadcast form where used as a mask (and when written to EXEC),
//   and masks are converted to bits (with ballots) where used as data. A register that holds a mask
//   on one path and data on another fails translation where a conversion would depend on it.
// - User data (the console's user SGPRs) comes from a desktop root constant block holding the same
//   values, except that descriptor tables hold byte offsets into the desktop descriptor heaps:
//   console code computes descriptor addresses with its own arithmetic, and the address of a loaded
//   descriptor, divided by the slot size, is its desktop heap index. Registers loaded from the heap
//   hold the byte address of each dword instead of descriptor bits, so translation fails where a
//   program changes a loaded descriptor or puts one together (except buffer descriptor fields a raw
//   desktop view ignores). Where a program reads a descriptor's dwords as values, translated code
//   reads them from the descriptor shadow (below) for that address.
// - The descriptor shadow: a record per desktop heap slot holding the console descriptor as console
//   heap memory would (the slot's 32 bytes: image descriptors' eight dwords, buffer descriptors' four and
//   the title's own bytes after them), followed by the kind of the desktop view in the slot. Console buffer
//   descriptors are the same whatever view the title made, so every buffer view is an unordered access view
//   on desktop and buffer accesses read and write through read-write views (but formatted loads, see
//   ShadowViewKind). A desktop raw view of a console buffer descriptor starts at the descriptor's base
//   address rounded down to 16 bytes (desktop raw views start 16-byte aligned, console buffers 4-byte
//   aligned), so translated code adds the view's bias, which the shadow records with the kind, to every byte
//   offset into a heap buffer (SHADER_SHADOW_BIAS_SHIFT). For images, root signature ranges don't say
//   reliably what a slot holds (titles label them loosely, and console hardware never looks), so a program's
//   own accesses decide: a slot written through is an unordered access view, one sampled through a shader
//   resource view, and one only read takes the kind the shadow records.
// - Root descriptors (buffer addresses in user data) become desktop root SRVs/UAVs read as raw
//   buffers; registers holding their high address dword are tracked statically.
// - Memory at a 64-bit address a program computes, or through a buffer descriptor whose dwords it only has
//   at run time (put together, changed, picked on different paths), is read through the address directory
//   (below), which maps title GPU addresses to desktop views page by page. Constant data in the code at a
//   code address known only at run time reads from the code itself (register_code_pool).
// - Vertex fetches (loads through the vertex buffer table) become desktop input assembler inputs.
// - Graphics user SGPRs s0..s7 hold console system values (the vertex buffer table, base vertex, ...)
//   that the desktop doesn't provide: translated vertex and pixel shaders read them as 0.
// - Clip and cull distances: PA_CL_VS_OUT_CNTL (ShaderInfo::vs_out_cntl) says which position exports
//   after pos0 hold them and which distances clip or cull (see emit_export).
//
// Geometry pipelines run their vertex shader as the console's export shader (ES) and their geometry shader
// (GS) together in the geometry stage, handing vertices over through LDS: the ES writes its outputs to an
// item of LDS per vertex, the GS reads the items of its primitive's vertices (at offsets it starts with in
// v0, v1 and v4) and writes each vertex it emits to its lane's part of a ring in LDS before telling the
// hardware with s_sendmsg. On desktop the ES is a vertex shader and the GS a geometry shader, each with
// its LDS in a local array: the ES's item (whatever lane it is, its writes land in its own item, so their
// place in the item is the address modulo the item's size) becomes its outputs, the input vertices fill
// the GS's array before it starts, and each emit outputs the vertex the ring holds at that place (see
// translate_ir_graphics.cpp). Only the IR front end translates them.
//
// Mesh shaders (console geometry-stage programs of mesh pipelines) run with exact lanes as compute
// does. The console hardware puts what a thread exports in the output slot of its index in the group, so
// each desktop thread writes the vertices and primitives of its console lanes; the group declares the
// most outputs up front, and primitives nothing exports stay degenerate (see write_mesh_head).

#pragma once

#include "common/types.h"
#include "shader/text.h"

enum ShaderStage : u8 {
    SHADER_VERTEX,
    SHADER_PIXEL,
    SHADER_COMPUTE,
    SHADER_MESH,
    SHADER_GEOMETRY,
};

// What a root parameter places in user SGPRs.
enum UserDataKind : u8 {
    USER_DATA_NONE,
    USER_DATA_RESOURCE_TABLE, // byte offset of the table in the desktop CBV/SRV/UAV heap
    USER_DATA_SAMPLER_TABLE,  // byte offset of the table in the desktop sampler heap
    USER_DATA_CONSTANTS,
    USER_DATA_ROOT_CBV, // root descriptors: 2 SGPRs, read through desktop root SRVs/UAVs
    USER_DATA_ROOT_SRV,
    USER_DATA_ROOT_UAV,
};

// The kind of descriptor a resource table range holds.
enum TableRangeKind : u8 {
    RANGE_SRV,
    RANGE_UAV,
    RANGE_CBV,
};

struct TableRange {
    TableRangeKind kind;
    u32 offset; // in descriptors from the table start
    u32 count;  // UINT32_MAX: unbounded
};

#define SHADER_MAX_ROOT_PARAMETERS 64
#define SHADER_MAX_VERTEX_ELEMENTS 32
#define NO_HEAP_SGPR               0xFF

struct UserDataParameter {
    UserDataKind kind;
    u8 sgpr;          // first user SGPR
    u8 dwords;        // SGPRs used
    u8 root_register; // root descriptors: desktop register (t or u) in the translated shader's space
    u32 range_count;
    u32 range_start; // in ShaderInfo::ranges
};

struct VertexElement {
    u8 slot;
    u32 offset; // byte offset in the vertex
    u32 format; // DXGI_FORMAT
};

// An entry of ShaderInfo::gfx7_images: the descriptor's place (root parameter, index in the table) and its
// RdnaImageDim.
struct Gfx7Image {
    u8 parameter;
    u8 dim;
    u16 index;
};

// An entry of ShaderInfo::gfx7_uses: the dwords of the program's one packed table a descriptor takes, and
// its place in the translated program's (root parameter, index in the table).
struct Gfx7Use {
    u8 at;
    u8 dwords;
    u8 parameter;
    u8 index;
};

// Everything about the program that is not in its code.
struct ShaderInfo {
    ShaderStage stage;
    u8 user_sgprs; // user SGPR count; system SGPRs follow
    u8 parameter_count;
    // Compute shaders: the wave size the pipeline launches with (32 or 64), 0 if unknown. (Here so that
    // it fills what used to be padding: dumps of older builds load with 0.)
    u8 wave_size;
    UserDataParameter parameters[SHADER_MAX_ROOT_PARAMETERS];
    // Directly indexed heaps: the user SGPR holding the heap's base (the translated program's value
    // is 0, the start of the desktop heap), or NO_HEAP_SGPR.
    u8 resource_heap_sgpr;
    u8 sampler_heap_sgpr;

    // Vertex shaders: the input layout; fetches are matched to elements by slot and offset.
    u8 element_count;
    VertexElement elements[SHADER_MAX_VERTEX_ELEMENTS];
    // Vertex shaders that leave loading their inputs to the driver's fetch subroutine (they call it with
    // s_swappc_b64): the subroutine loads element i into fetch_components[i] VGPRs from fetch_vgpr[i]
    // (0: not loaded), converted by the element's format.
    u8 fetch_vgpr[SHADER_MAX_VERTEX_ELEMENTS];
    u8 fetch_components[SHADER_MAX_VERTEX_ELEMENTS];

    // Pixel shaders: which input VGPRs exist (SPI_PS_INPUT_ADDR layout) and the export formats.
    u32 ps_input_addr;
    u32 ps_color_format; // SPI_SHADER_COL_FORMAT: 4 bits per render target

    // Compute shaders.
    u16 threads[3];
    // Which of x/y/z workgroup IDs follow the user SGPRs (bits 0-2), and bit 3: the group's size SGPR
    // (TG_SIZE: waves in the group in bits 5:0, the wave's place among them in bits 11:6) follows those.
    u8 group_id_mask;
    u8 thread_id_count; // thread ID VGPRs: 1..3
    u32 lds_bytes;

    // Mixed-interpolation split: 0 = keep flat reads on P<i>, 1 + dst = route flat reads/exports
    // of attribute i onto P<dst> so VS/PS don't need SV_Barycentrics / GetAttributeAtVertex.
    u8 flat_remap[32];

    // Fields added later go below, so that dumps of older builds (shorter) load zero-extended.

    // The first user SGPR (user_sgprs follow from it): 0, except mesh shaders (8).
    u8 user_sgpr_first;
    // Mesh shaders: the primitive topology type (D3D12_PRIMITIVE_TOPOLOGY_TYPE: 2 lines, 3 triangles),
    // threads per group and the most vertices and primitives a group outputs. LDS is lds_bytes.
    u8 mesh_topology;
    u16 mesh_threads;
    u16 mesh_max_vertices;
    u16 mesh_max_primitives;
    // Vertex and mesh shaders: PA_CL_VS_OUT_CNTL. Clip distance enables in bits 7:0, cull distance
    // enables in 15:8; position exports after pos0 hold, in order, the misc vector (bit 21: point size,
    // layer, viewport), distances 0-3 (bit 22) and distances 4-7 (bit 23), each only if enabled;
    // exports past the enabled vectors are dropped (TranslatedShader::dropped_position_exports).
    u32 vs_out_cntl;
    // Mesh shaders: the SGPR after the root signature's user data as the pipeline lays it out (root
    // parameters from s16, then the heap SGPRs). Translation refuses programs where this isn't
    // user_sgpr_first + user_sgprs: the console driver puts a value there that the layout doesn't know, so
    // the translated program would expect root data the desktop signature doesn't give.
    u8 mesh_root_end;
    // Pixel shaders: 1 + the vertex shader export attribute i reads where that isn't export i (the
    // console runtime links container pipelines by semantic), else 0.
    u8 ps_input_param[32];
    // Compute shaders: 1 to build the program flat whatever its size (see emit_flat), for drivers whose
    // compiler can't take its branches (the pipeline warm-up finds which). It sits where the struct had
    // padding, so programs translated without it keep their keys and stored entries.
    u8 cs_flat;
    // Xbox One programs: 1 for GFX7 code. Root parameters start at s3 in every stage; those past s15 are in
    // memory at the address in s0, s16's first. The code ends with gfx7_images Gfx7Images naming its
    // image descriptors' dimensions, which its instructions don't hold. Both sit where the struct had
    // padding, as above.
    u8 gfx7;
    u8 gfx7_images;
    // Pixel shaders: DB_SHADER_CONTROL. Bit 12 (DEPTH_BEFORE_SHADER, HLSL's [earlydepthstencil]) runs the
    // depth and stencil tests before the program, unless it exports depth, stencil or a coverage mask
    // (bits 0-2, 8): pixels the tests reject don't run it, so its unordered access stores are skipped too.
    // So does the order "early, then late" (bits 5:4 = 1) for programs that can't kill pixels (bit 6 clear).
    // Pipelines with alpha to coverage get bit 6 set: their coverage comes from the program's alpha.
    u32 ps_db_shader_control;
    u16 vgpr_count; // logical allocation from the launch, 0 if not recorded
    u8 initial_float_mode;
    bool has_initial_float_mode; // older captures and raw code retain the default 0xC0
    u8 vgpr_blocks; // encoded packet VGPRS + 1; translated using the program's wave size
    // Pixel shaders of pipelines drawn under a per-pixel sample mask (OMSetSampleMaskX gives each pixel of a
    // 2x2 quad a mask of its own, which desktop sample masks can't): 1 to read the draw's quad mask from
    // the user data's SHADER_QUAD_MASK_SLOT (the masks of pixels (0,0), (1,0), (0,1), (1,1), 16 bits each, in
    // two dwords) and drop the pixels it leaves no sample of. 0 elsewhere. It sits where the struct had
    // padding, so programs translated without it keep their keys and stored entries.
    u8 ps_quad_mask;
    // Pixel shaders: the number type of each render target the pipeline is made for, 2 bits per target (0
    // float, unorm or snorm; 1 unsigned integer; 2 signed integer). 32-bit exports carry an integer target's
    // bits, which its output is declared as: a float output to an integer target is converted by value.
    u16 ps_integer_targets;
    // Mesh pipelines, in the mesh and the pixel program alike: for each export parameter, 1 + the components
    // the pixel shader reads of it (through the last it reads; 1: none); 0 everywhere outside mesh pipelines.
    // Both programs declare these parameters alone, with these components, each in a row of its own, so that
    // their signatures link: a desktop mesh shader group outputs at most 32 KiB, which declaring every export
    // whole exceeds.
    u8 mesh_param_link[32];
    // Geometry pipelines (see the model above): in the vertex shader (the ES) and the geometry shader alike,
    // the dwords of the LDS item a vertex's outputs take, output register r's components at dwords 4r..4r+3;
    // 0 elsewhere. Both stages start their user SGPRs at s8 (user_sgpr_first) with root parameters from s16,
    // as mesh shaders do.
    u8 es_item_dwords;
    // Geometry shaders: the vertices of an input primitive (1, 2 or 3; 4 and 6 with adjacency), the output
    // topology (D3D12_PRIMITIVE_TOPOLOGY_TYPE: 1 points, 2 lines, 3 triangles) and the most vertices one
    // emits; the ring a lane writes them to, gs_vertex_dwords per vertex (laid out as the items) and
    // gs_lane_dwords per lane.
    u8 gs_input_vertices;
    u8 gs_output_topology;
    u8 gs_vertex_dwords;
    u16 gs_max_vertices;
    u16 gs_lane_dwords;
    // Geometry shaders: 1 + the ring register holding the position, the render target array index and the
    // viewport index (0: none), and 1 + the register parameter export i holds (0: not exported).
    u8 gs_position_reg;
    u8 gs_layer_reg;
    u8 gs_viewport_reg;
    u8 gs_param_reg[32];
    // Pixel shaders after a geometry shader: 1 + the parameter export holding the render target array index
    // (0: none), which the console gives them in the ancillary input.
    u8 ps_layer_param;
    // Xbox One programs of Direct3D 11: their descriptors, of 4 or 8 dwords, are packed in one table whose
    // address is in a pair of user SGPRs. The code ends, after gfx7_images, with gfx7_uses Gfx7Uses naming
    // them. Resources are parameter 0, a table of 32-byte slots as elsewhere; each sampler has a parameter
    // of its own past the user SGPRs, in user data only. Root parameters start at s0. 0 for others.
    u8 gfx7_uses;

    // The host can refine a plan once it knows the actual descriptor shapes. Each bit
    // names a selected root parameter, never a descriptor-table slot.
    u64 integer_views;
    u64 bounded_views;
    u64 generic_views; // selected slots that must keep the original descriptor path
    // Spare desktop root-signature DWORDs for a specialized compute variant. Zero: generic.
    u32 binding_dwords;
    // Variable input follows the fixed prefix on disk. These spans borrow the root signature
    // and container until shader_program_get copies them into the program's input allocation.
    u32 range_count;
    u32 native_layout_count;
    u32 native_used_count;
    const TableRange* ranges;
    const u8* native_layout; // FSSM root layout and used-resource records, 20 bytes each
    const u8* native_used;
};

// Mesh shaders: groups along X per row of a desktop dispatch. A translated mesh program's group is
// group_id.x + group_id.y * SHADER_MESH_GROUP_ROW + user data slot 0 (a base for dispatches split into
// several, else 0): console dispatches launch more groups along X than desktop ones take.
#define SHADER_MESH_GROUP_ROW 65535

// User data dwords (two) of a draw's per-pixel quad sample mask (ShaderInfo::ps_quad_mask). Root parameters
// of graphics programs start past them and programs get 0 for the registers there. In root constants of
// their own they would need another root signature, for which drivers compile the other stage again.
#define SHADER_QUAD_MASK_SLOT 4

// A sampler built into the program: console code can sample with a sampler descriptor made from
// constants (static samplers are compiled that way). Decoded to D3D12 terms (filter, address modes,
// comparison and border are the D3D12 enumerations); the pipeline's desktop root signature carries it
// as a static sampler.
struct InlineSampler {
    u32 filter;
    u8 address[3];
    u8 max_anisotropy;
    u8 comparison;
    u8 border_color;
    bool unnormalized;
    u8 unused[3];
    f32 mip_bias;
    f32 min_lod;
    f32 max_lod;
};

#define SHADER_MAX_INLINE_SAMPLERS  16
#define TABLE_REACH_UNKNOWN         0xFFFFFFFFu
#define SHADER_INLINE_SAMPLER_SPACE 103 // register s<i> holds inline sampler i

// The descriptor shadow (see the model above): a raw buffer at register t0 of this space, a record per
// desktop resource heap slot. Dwords 1-8: the slot's 32 bytes as console memory holds them (an image
// descriptor whole; a buffer descriptor then the title's own bytes; slots holding no descriptor,
// their bytes as they are, with kind SHADOW_VIEW_UAV for the null view they get); dword 0: the
// desktop view's kind (ShadowViewKind, bits 0-7), its bias (bits 8-11, see SHADER_SHADOW_BIAS_SHIFT),
// SHADER_SHADOW_READ_ONLY, the type of its values (bits 13-14, see SHADER_SHADOW_ELEMENT_SHIFT), and
// SHADER_SHADOW_BUFFER_R32, then the optional scalar window. One four-dword read therefore
// supplies kind, bias, base, stride and count. Console byte A is at A + (A / 32 + 1) * 4.
#define SHADER_DESCRIPTOR_SHADOW_SPACE 101
#define SHADER_SHADOW_DESCRIPTOR_BYTES 32
#define SHADER_SHADOW_RECORD_BYTES     36
#define SHADER_SHADOW_KIND_OFFSET      0
#define SHADER_SHADOW_DATA_OFFSET      4
#define SHADER_SHADOW_KIND_MASK        0xFFu
// A desktop raw view of a console buffer descriptor starts at the descriptor's base address rounded down to
// 16 bytes, the alignment desktop raw views need: the byte at console offset o is at view offset o + bias,
// bias = base & SHADER_RAW_VIEW_BIAS_MASK. Its end is the console's, so bounds stay the console's. The
// shadow records the bias of the view the slot holds next to its kind (in the kind dword's bits from
// SHADER_SHADOW_BIAS_SHIFT) rather than leaving programs to take it from the base: a typed view starts at
// its first element, unrounded, and programs reach it with unformatted accesses too (atomics on typed
// buffers), so its bias is 0, as are image views' and null views'.
#define SHADER_RAW_VIEW_BIAS_MASK 15u
#define SHADER_SHADOW_BIAS_SHIFT  8
// In the kind dword: the buffer view's memory is registered with the host for GPU reads only (a view the
// title made to read, a constant buffer view), so the host may keep its pages read-only to the GPU, where
// GPU writes can be lost or overwritten from the CPU's copy. Console buffer descriptors carry no such
// distinction and programs may store through any of them: translated programs test the bit before each
// store or atomic through a heap buffer descriptor and note the ones that hit it in the miss record
// (SHADER_WRITE_MISS_OFFSET), which the host logs. Never set for image views, null views or data slots.
#define SHADER_SHADOW_READ_ONLY (1u << 12)
// In the kind dword of an image view: the type of the values its desktop view's format holds
// (ShadowElement). Console image loads, stores and gathers convert by the descriptor's format, so registers
// hold a texel's integer bits for integer formats and float bits for the others. Desktop views convert by
// their format too, but the program's values travel in the type it declares for the view (which D3D12
// requires to match the format's): declared float, integer bits that make a denormal are flushed to zero.
// Translated loads, stores and gathers from mip 0 that compare nothing, through heap image descriptors,
// branch on this field (one uniform test) to a float handle or, for integer views, a uint one. Signed views
// take a uint handle too: the DXIL calls are the same (32-bit integers), and the view converts by its own
// format. Typed buffer views carry it too (formatted heap buffer accesses branch the same way). 0 (float)
// for null views, raw buffer views and data slots.
#define SHADER_SHADOW_ELEMENT_SHIFT 13
#define SHADER_SHADOW_ELEMENT_MASK  3u
// The live desktop view is a typed buffer UAV of exactly R32_UINT or R32_SINT (signedness comes from
// ShadowElement). A stride of 4 and integer values alone also describe packed formats like R16G16_UINT.
#define SHADER_SHADOW_BUFFER_R32 (1u << 15)
// In dword 1 of a GFX7 buffer descriptor, above the bits of an address: how the bytes of each dword
// change places in loads and stores: 0 not at all, 3 only its halves.
#define GFX7_BUFFER_SWAP_SHIFT 14
#define GFX7_BUFFER_SWAP_16    1u // the bytes of each half
#define GFX7_BUFFER_SWAP_32    2u // all four
// Console byte offsets into heap buffers clamp to this before the bias is added: an offset this large is
// out of bounds on both sides (desktop buffer views hold at most 2^29 bytes), and clamping keeps a negative
// offset from wrapping into the bias bytes before the base.
#define SHADER_RAW_VIEW_OFFSET_LIMIT 0x80000000u
// Heap slots translated programs compute from descriptor addresses are bounded before they reach a handle
// or the shadow: the console reads a descriptor at any address, but a desktop heap index past the heap (or
// a shadow read past its records, through a root view without bounds) can fault and hang the GPU. Slots
// from this one on go to this one, which holds a null view in every shader-visible resource heap (the
// address directory's view 0, gpu/address_directory.h: title slots stay below it) and a zero record in its
// shadow, which therefore holds a record for it. Garbage descriptor addresses then read zeros.
#define SHADER_HEAP_NULL_SLOT 995904u
// Where the device's heaps have the room (ShaderTarget::read_views), each slot up to SHADER_HEAP_NULL_SLOT
// has a read-only view of its buffer view's memory this many slots on, a null view where it holds no buffer
// view. Scalar buffer loads read through it: driver compilers load a value the whole wave shares once per
// wave through read-only views only, and through read-write ones into a register per lane.
#define SHADER_READ_VIEW_OFFSET    1000000u
#define SHADER_READ_VIEW_HEAP_SIZE (SHADER_READ_VIEW_OFFSET + SHADER_HEAP_NULL_SLOT + 1u)

// Every buffer view is an unordered access view on desktop (constant buffer views too, as raw views; typed
// views the device can't load through one are null views, see BufferViewPlan): translated programs read
// buffers through read-write handles, scalar loads through the slot's read-only view where it has one
// (SHADER_READ_VIEW_OFFSET), and test the kind only for image reads.
enum ShadowViewKind : u32 {
    SHADOW_VIEW_NONE = 0, // nothing written (slots holding data get a null UAV and SHADOW_VIEW_UAV)
    SHADOW_VIEW_SRV = 1,
    SHADOW_VIEW_UAV = 2,
};

// The type of the values a desktop image view's format holds (see SHADER_SHADOW_ELEMENT_SHIFT).
enum ShadowElement : u32 {
    SHADOW_ELEMENT_FLOAT = 0, // float, unorm and snorm formats
    SHADOW_ELEMENT_UINT = 1,
    SHADOW_ELEMENT_SINT = 2,
    // A typed buffer view of 3-channel 32-bit floats, which no device loads through a typed read-write view:
    // a raw view of the console's range (biased, see SHADER_RAW_VIEW_BIAS_MASK), whose elements formatted
    // accesses read and write as their three dwords (32-bit floats need no conversion).
    SHADOW_ELEMENT_FLOAT3 = 3,
};

// The GPU address directory (gpu/address_directory.h): how translated code reads title GPU memory at an
// address it computes, or through a buffer descriptor it only has the dwords of at run time. A raw buffer at
// register t0 of this space maps each 64 KiB page of title GPU address space to a raw buffer view in the
// resource heap that holds the page, and where:
// - dword 0: the heap index of view 0, the null view (which reads 0); views follow it;
// - from SHADER_DIRECTORY_GRANULES_OFFSET, a dword per 2 GiB granule of address space, then one more for
//   addresses past them (always 0): the granule's block;
// - from SHADER_DIRECTORY_BLOCKS_OFFSET, blocks of an entry per page of a granule; block 0 is all zeros.
// An entry is (view << 16) | the page's index in the view, 0 where nothing is known of the page. Translated
// code reads a page through view 0 (as zeros) and notes it in the miss record, a raw buffer at register u0
// of this space: SHADER_DIRECTORY_MISS_SLOTS dwords, 0 where empty, which the host reads and clears now and
// then. Page P (title address >> 16, or 0xffffffff past the granules) goes into slot
// (P * SHADER_DIRECTORY_MISS_HASH) >> (32 - SHADER_DIRECTORY_MISS_SLOT_BITS) if that slot is empty (a
// compare-exchange): every lane reading a page notes it in the same slot, so a page is noted once however
// many lanes miss it, and pages that collide with one noted first wait for the next clear.
//
// Pages of a shader-visible resource heap's memory hold our slot markers, not console descriptors (see
// hle/d3d12/descriptor_shadow.h), yet titles read descriptors there through addresses of their own (a
// table's address kept in constant data, then loaded from). Their entries are
// (SHADER_DIRECTORY_DESCRIPTORS << 16) | the page's index in the heap's memory: translated code reads such
// a page from the descriptor shadow, where the slot's console descriptor is (heap byte address
// index << 16 | the address' low 16 bits).
// Lifted ray queries (shader/translate_rt.h) trace desktop acceleration structures through views of the
// directory too. The directory's header holds a table, from SHADER_RT_TABLE_OFFSET, of
// SHADER_RT_TABLE_ENTRIES entries of two dwords: a top-level structure's title address >> 8 and the
// directory view of its desktop structure (free entries: 0 and SHADER_RT_EMPTY_VIEW). A structure's entry is the first free or
// matching one of SHADER_RT_PROBES from (key * SHADER_DIRECTORY_MISS_HASH) >> (32 -
// SHADER_RT_TABLE_BITS); keys the table doesn't hold trace view SHADER_RT_EMPTY_VIEW, an empty structure.
#define SHADER_RT_TABLE_OFFSET  3072
#define SHADER_RT_TABLE_BITS    7
#define SHADER_RT_TABLE_ENTRIES (1u << SHADER_RT_TABLE_BITS)
#define SHADER_RT_PROBES        4
#define SHADER_RT_EMPTY_VIEW    4095u

// Title code reads what a hit names from the console structures' nodes: after a query, from the instance and
// triangle nodes the traversal leaves pointers to (a node pointer is the node's offset in the structure / 8,
// with the node's type in its low 3 bits). Desktop structures have no such nodes, so builds write stand-ins
// (gpu/shaders/rt_instances.hlsl, rt_nodes.hlsl) and lifted queries name them: a top-level structure's in
// its title memory, which the desktop structure leaves unused; a bottom-level structure's in memory of their
// own that title code reads at title GPU addresses no title memory has (gpu/rt_structures.h), as a loaded
// structure's title memory holds the console's own nodes:
// - top-level structures: a header of SHADER_RT_INSTANCE_NODE_BYTES, zero but for the root node pointer at
//   SHADER_RT_ROOT_OFFSET (SHADER_RT_ROOT_POINTER: title code walks a structure only if its root pointer
//   is positive; lifted walks never read the node it names, a box node's type past the header), then
//   instance i's node at (i + 1) times that: the transform, the InstanceID and mask dword, the hit group
//   contribution and flags dword, 0, the address >> 8 of its bottom-level structure's nodes, the inverse
//   transform, then i;
// - bottom-level structures (nodes of SHADER_RT_NODE_BYTES): a zeroed header node (which title code reads
//   as an unscaled structure), from SHADER_RT_NODE_BYTES a dword per geometry, the node index of its first
//   triangle's node, then a node per triangle of each geometry in order (a pointer type of 0): its vertices
//   in the first three of the node's four vertex slots, (geometry index << 8) | geometry flags, the
//   primitive index twice, then SHADER_RT_LEAF_ORDER (vertex slots 0, 1 and 2 make the triangle).
// The desktop instances hold the address >> 8 of their bottom-level structure's nodes: bits 0-23 in
// InstanceID, the rest in the hit group contribution.
#define SHADER_RT_NODE_BYTES          64u
#define SHADER_RT_INSTANCE_NODE_BYTES 128u
#define SHADER_RT_INSTANCE_TYPE       6u
#define SHADER_RT_ROOT_OFFSET            48u
#define SHADER_RT_ROOT_POINTER           ((SHADER_RT_INSTANCE_NODE_BYTES / 8) | 5u)
#define SHADER_RT_LEAF_ORDER          1u
#define SHADER_DIRECTORY_DESCRIPTORS     0xFFFFu
#define SHADER_DIRECTORY_SPACE           104
#define SHADER_DIRECTORY_PAGE_SHIFT      16
#define SHADER_DIRECTORY_GRANULE_SHIFT   31
#define SHADER_DIRECTORY_GRANULES        512 // title GPU addresses below 1 TiB
#define SHADER_DIRECTORY_GRANULES_OFFSET 64
#define SHADER_DIRECTORY_BLOCKS_OFFSET   4096
#define SHADER_DIRECTORY_BLOCK_BYTES                                                                         \
    ((1u << (SHADER_DIRECTORY_GRANULE_SHIFT - SHADER_DIRECTORY_PAGE_SHIFT)) * 4u)
#define SHADER_DIRECTORY_MISS_SLOT_BITS 6
#define SHADER_DIRECTORY_MISS_SLOTS     (1u << SHADER_DIRECTORY_MISS_SLOT_BITS)
#define SHADER_DIRECTORY_MISS_HASH      0x9E3779B1u
#define SHADER_DIRECTORY_MISS_BYTES     (SHADER_DIRECTORY_MISS_SLOTS * 4u)
// The miss record's second part: stores and atomics through heap buffer descriptors whose shadow record
// has SHADER_SHADOW_READ_ONLY. An entry of 4 dwords per program, at entry
// (tag * SHADER_DIRECTORY_MISS_HASH) >> (32 - SHADER_WRITE_MISS_ENTRY_BITS), tag = shader_code_tag of its
// code: dword 0 the tag (claimed by a compare-exchange from 0), dword 1 one more than the first desktop
// heap slot noted, dword 2 how many waves noted one, dword 3 one more than the code offset of the first
// store noted (0 stays "empty"). Only the first active lane of a wave notes, and only the program owning
// the entry adds to it: programs colliding with one noted first wait for the next clear, as pages do.
#define SHADER_WRITE_MISS_OFFSET      SHADER_DIRECTORY_MISS_BYTES
#define SHADER_WRITE_MISS_ENTRY_BITS  4
#define SHADER_WRITE_MISS_ENTRIES     (1u << SHADER_WRITE_MISS_ENTRY_BITS)
#define SHADER_WRITE_MISS_ENTRY_BYTES 16u
// The miss record's third part: waves that left a loop at its iteration cap (below). An entry of 8 dwords
// per program, placed and claimed as write miss entries are (same hash, same entry index): dword 0 the tag,
// dword 1 how many waves hit a cap, dword 2 one more than the code offset of the first capped loop's header
// noted, dword 3 ((stage + 1) << 24) | that loop's cap (the ShaderStage; 0 stays "empty"); where the back
// edge the wave left from is decided by a 32-bit scalar compare, dwords 4 and 5 the compare's operands then
// (the loop's counter and bound, usually: what ran away), dword 6 one more than the compare's code offset.
#define SHADER_LOOP_CAP_OFFSET                                                                               \
    (SHADER_WRITE_MISS_OFFSET + SHADER_WRITE_MISS_ENTRIES * SHADER_WRITE_MISS_ENTRY_BYTES)
#define SHADER_LOOP_CAP_ENTRIES     SHADER_WRITE_MISS_ENTRIES
#define SHADER_LOOP_CAP_ENTRY_BYTES 32u
#define SHADER_MISS_RECORD_BYTES                                                                             \
    (SHADER_LOOP_CAP_OFFSET + SHADER_LOOP_CAP_ENTRIES * SHADER_LOOP_CAP_ENTRY_BYTES)

// Eager units (gpu/eager_units.h): pages of title memory the CPU keeps reaching while GPU work writes them,
// served from video memory with the GPU's writes carried to title memory at every point where the title
// may see the work done. Translated stores and atomics note the dwords they write there, in the buffer of
// the miss record (u0 of SHADER_DIRECTORY_SPACE), from SHADER_EAGER_OFFSET:
// - SHADER_EAGER_GRANULES_OFFSET: a dword per 2 GiB granule of title address space (SHADER_DIRECTORY_GRANULES,
//   then one more for addresses past them, always 0): the granule's block of eager entries, 0 for none;
// - SHADER_EAGER_BLOCKS_OFFSET: blocks of a dword per 64 KiB page of a granule, one more than the page's
//   eager slot, 0 if it has none (block 0 is all zeros);
// - SHADER_EAGER_SUMMARY_OFFSET: a dword per slot, a bit per 4 KiB of its page holding a written dword;
// - SHADER_EAGER_BITS_OFFSET: per slot, a bit per dword of its page (SHADER_EAGER_SLOT_BITS_BYTES).
// The host writes the granules and blocks; programs OR bits in, the flush pass (gpu/shaders) takes them.
#define SHADER_EAGER_OFFSET           4096u
#define SHADER_EAGER_SLOTS            2048u
#define SHADER_EAGER_BLOCKS           8u
#define SHADER_EAGER_GRANULES_OFFSET  SHADER_EAGER_OFFSET
#define SHADER_EAGER_BLOCKS_OFFSET    (SHADER_EAGER_OFFSET + 4096u)
#define SHADER_EAGER_SUMMARY_OFFSET   (SHADER_EAGER_BLOCKS_OFFSET + SHADER_EAGER_BLOCKS * SHADER_DIRECTORY_BLOCK_BYTES)
#define SHADER_EAGER_SLOT_BITS_BYTES  ((1u << SHADER_DIRECTORY_PAGE_SHIFT) / 32u)
#define SHADER_EAGER_BITS_OFFSET      (SHADER_EAGER_SUMMARY_OFFSET + SHADER_EAGER_SLOTS * 4u)
#define SHADER_EAGER_END              (SHADER_EAGER_BITS_OFFSET + SHADER_EAGER_SLOTS * SHADER_EAGER_SLOT_BITS_BYTES)
// The whole buffer at u0 of SHADER_DIRECTORY_SPACE: the miss record, then the eager units' part.
#define SHADER_MISS_BUFFER_BYTES SHADER_EAGER_END

// Loop iteration caps. A loop whose trip count comes from data (a bound read from memory the desktop side
// holds stale, zero or garbage) can run for billions of iterations where the console's ran a few: the
// desktop GPU hangs and the device is lost. Translated programs count, per wave, how often each loop has
// run its body since it was entered (branches are uniform, so one plain variable counts for the whole
// wave). A wave about to run a body more often than its stage's cap leaves the loop and skips the rest of
// the program's side effects: pixel shaders discard, the others go to the program's end (mesh shaders keep
// what they output so far). It notes the program in the miss record (SHADER_LOOP_CAP_OFFSET), which the
// host logs, so that the cause can be found. The caps are far above what real loops of each stage run
// (pixel shaders run per pixel; compute programs may walk whole lists), yet end a runaway wave long before
// the GPU's timeout. A loop whose trip count the program fixes itself (one back edge, an SGPR counter with
// constant start, step and bound) runs that count without a counter, up to SHADER_LOOP_CAP_FIXED, which
// caps longer ones.
#define SHADER_LOOP_CAP_PIXEL   256u
#define SHADER_LOOP_CAP_VERTEX  512u // vertex and mesh shaders
#define SHADER_LOOP_CAP_COMPUTE 65536u
#define SHADER_LOOP_CAP_FIXED   65536u

// A program's identity in the miss record: a hash of its code, never 0. The host finds the programs of a
// tag it reads back (gpu/shader_programs.h) to name them.
u32 shader_code_tag(const void* code, u32 size);

// One root parameter per promoted binding; the desktop root signature has at most 64 DWORDs.
#define SHADER_BINDING_SPACE 105
#define SHADER_ROOT_DWORDS 64

enum ShaderBindingKind : u8 { BIND_ROOT_CBV, BIND_ROOT_SRV, BIND_TABLE_RAW, BIND_TABLE_FLOAT, BIND_TABLE_INT };
struct ShaderBinding {
    u32 slot;
    u32 bytes; // root views: exclusive upper bound of all static accesses
    u8 parameter;
    ShaderBindingKind kind;
};
struct ShaderBindings {
    u32 count;
    ShaderBinding entries[SHADER_ROOT_DWORDS];
    u32 converted_loads; // guest reads in units of one four-component buffer load
    // Half-open spans of slots potentially written by this program, by root parameter.
    // Resolution must rule out aliases before selecting the specialized PSO.
    // A residue collision can only make us check additional slots, never miss one.
    struct Writes { u32 first, end; u64 residues; } writes[SHADER_MAX_ROOT_PARAMETERS];
    bool unknown_writes;
};

// A CBV's desktop root address is 256-byte aligned. Each nibble holds the displacement
// in 16-byte rows for a console CBV, in declaration order. No descriptor metadata reads.
inline u32 binding_cbvs(const ShaderBindings& plan, u32 end) {
    u32 count = 0;
    for (u32 i = 0; i < end; i++)
        count += plan.entries[i].kind == BIND_ROOT_CBV;
    return count;
}
inline u32 binding_bias_words(const ShaderBindings& plan) {
    return (binding_cbvs(plan, plan.count) + 7) / 8;
}

// The translation's result: HLSL source plus what the pipeline needs to know about it.
struct TranslatedShader {
    Text hlsl;
    ShaderBindings bindings;
    u32 vertex_element_mask; // vertex shaders: input layout elements the shader reads (by index)
    u32 vs_param_mask;       // vertex shaders: exported parameters
    u32 ps_attribute_mask;   // pixel shaders: attributes read
    u32 ps_mixed_mask;       // pixel shaders: attributes declared flat, interpolated in the shader
    u32 ps_target_mask;      // pixel shaders: render targets written
    bool ps_writes_depth;
    bool ps_discards;
    bool uses_int64_atomics; // 64-bit atomics on typed views of the descriptor heap (an optional feature)
    // Vertex shaders: the desktop input format of each element read (raw fetches read dwords).
    u32 element_format[SHADER_MAX_VERTEX_ELEMENTS];
    u32 sampler_count;
    InlineSampler samplers[SHADER_MAX_INLINE_SAMPLERS];
    // Per root parameter: descriptor tables' slots the program loads from (one past the last), which
    // can be more than the root signature declares; TABLE_REACH_UNKNOWN if not all at known places.
    u32 table_reach[SHADER_MAX_ROOT_PARAMETERS];
    // The wave size the code itself proves (32 or 64; 0 if it doesn't tell). ShaderInfo::wave_size
    // decides only where the code doesn't.
    u8 code_wave_size;
    // A ray tracing program with traversal loops not lifted onto desktop ray queries (shader/translate_rt.h):
    // those run against an empty acceleration structure, reads of its memory read 0, every intersection
    // misses.
    bool empty_acceleration_structure;
    // Reads title GPU memory through the address directory (SHADER_DIRECTORY_SPACE): declares the
    // directory's SRV.
    bool uses_address_directory;
    // Notes misses in the directory's miss record (SHADER_DIRECTORY_SPACE): directory reads missing a page,
    // and stores through views registered read-only (SHADER_WRITE_MISS_OFFSET); declares the record's UAV. A
    // separate root parameter from the directory's, so that programs only noting stores still build where a
    // root signature has room for the record alone.
    bool uses_miss_record;
    // Vertex and mesh shaders: position exports after pos0 (bit N: posN) that ShaderInfo::vs_out_cntl places
    // no vector on, dropped as the hardware drops them. The console compiler enables a vector for every
    // position export it makes, so a drop means the register value doesn't match the program: worth a
    // warning.
    u8 dropped_position_exports;
    char error[160]; // why translation failed
};

// What the desktop device runs: the wave sizes (lanes) it may launch compute waves with.
struct ShaderTarget {
    u8 wave_min;
    u8 wave_max;
    // Shader model 6.7: pixel shaders have helper lanes take part in wave operations, as console helper
    // lanes do (see ti_graphics_describe). Without it they run as shader model 6.6, helper lanes left out.
    bool helper_lane_waves;
    // Native 16-bit shader ops (D3D12_OPTIONS4::Native16BitShaderOpsSupported, SM 6.2+): enables
    // native half-precision ALU ops (fadd/fsub/fmul/FMad/FMin/FMax) on IR_F16 in RNE float mode.
    bool native_16bit;
    // Resource heaps hold SHADER_READ_VIEW_HEAP_SIZE views, buffers' read-only ones among them.
    bool read_views;
};

// Translates `code` (RDNA 2 instructions, `size` bytes) for `target`. Returns false with `out->error`
// set if the program uses something the translator does not handle.
bool shader_translate(const void* code, u32 size, const ShaderInfo& info, const ShaderTarget& target,
                      TranslatedShader* out);
