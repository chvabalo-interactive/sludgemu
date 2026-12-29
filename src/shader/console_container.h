// Console shader containers: the shader bytecode titles pass in pipeline state streams.
//
// The container is a DXBC file whose DXIL part carries, compressed, the console compiler's shader
// object: machine code plus the hardware register values and link-time patches the console runtime
// applies when it makes a pipeline. Pixel shaders leave their color exports as patch points, with
// one code variant per export format.

#pragma once

#include "common/types.h"
#include "shader/translate.h"

// A vertex shader input from the container's input signature.
struct ContainerInput {
    const char* semantic; // in the container, NUL terminated
    u32 semantic_index;
    u8 reg;  // input register
    u8 mask; // components the shader reads
    u8 used; // pixel shader inputs: components the code reads (inputs it never reads get no attribute)
};

#define CONTAINER_MAX_INPUTS 32

// How the console compiler laid out a stage's interpolated values in hardware slots (its stage data): a
// pixel shader's attribute, or a vertex or mesh shader's parameter export, holding signature register
// `row`. The compiler packs 16-bit values: a slot may hold two registers' values as 16-bit halves
// (`pack2`; for attributes, `row2` is the second register). Slots aren't in register order.
struct ContainerSlot {
    u8 slot; // attribute (v_interp attr<slot>) or parameter (exp param<slot>)
    u8 row;
    u8 row2;
    bool pack2;
};

// A descriptor the code of a Direct3D 11 container reads, in the order of its place in the translated
// program (ShaderInfo::gfx7_uses): resources by index, samplers by parameter. Entries of 8 dwords have two
// slots: an image's second one is its view with the number format UNORM.
enum ContainerUseKind : u8 {
    CONTAINER_VIEW,
    CONTAINER_SAMPLER,
    CONTAINER_CONSTANTS,
    CONTAINER_UNORDERED_VIEW = 4,
};
struct ContainerUse {
    ContainerUseKind kind;
    u8 reg;
    u8 dim; // images: RdnaImageDim
    bool image;
    bool typed;   // buffers: read as elements of the view's format
    bool address; // read for the memory its first two dwords point to alone
    bool two_slots;
};

#define CONTAINER_MAX_USES 127 // their slots fit 8 bits

struct ConsoleContainerShader {
    u8* object; // the decompressed shader object (owned: console_container_close)
    u32 object_size;
    u8* code; // machine code, inside `object`; pixel shader exports patched
    u32 code_size; // with the lists of gfx7_images and gfx7_uses at its end
    u8 gfx7;       // Xbox One objects: these three as ShaderInfo's
    u8 gfx7_images;
    u8 gfx7_uses;
    u8 table_sgpr;                         // the first of the user SGPRs with the packed table's address
    u8 table_slots;                        // of the resources
    ContainerUse uses[CONTAINER_MAX_USES]; // gfx7_uses of them
    u8 user_sgprs;
    bool wave32;   // the code runs 32 lanes per wave (else 64)
    u16 vgpr_count;
    u8 float_mode;
    u32 lds_bytes; // LDS the stage uses (mesh shaders)
    u32 compute_rsrc2; // compute shaders: COMPUTE_PGM_RSRC2 (system SGPRs and VGPRs, LDS size)
    u32 threads[3];    // compute shaders: the thread group size
    u16 mesh_threads;  // mesh shaders: the thread group size in lanes
    u16 mesh_max_vertices, mesh_max_primitives;
    bool mesh_lines; // mesh shaders: the primitives are lines (else triangles)
    u32 ps_input_addr;   // pixel shaders: SPI_PS_INPUT_ADDR layout of the input VGPRs
    u32 ps_color_format; // pixel shaders: export format per render target (4 bits each)
    u32 db_shader_control; // pixel shaders: DB_SHADER_CONTROL (see ShaderInfo::ps_db_shader_control)
    u32 vs_out_cntl;       // vertex, mesh and geometry shaders: PA_CL_VS_OUT_CNTL (ShaderInfo::vs_out_cntl)
    // Vertex shaders that feed a geometry shader (the ES) and geometry shaders: ShaderInfo::es_item_dwords.
    // Geometry shaders: the ShaderInfo fields of the same names.
    u8 es_item_dwords;
    u8 gs_input_vertices;
    u8 gs_output_topology;
    u8 gs_vertex_dwords;
    u16 gs_max_vertices;
    u16 gs_lane_dwords;
    u8 gs_position_reg;
    u8 gs_layer_reg;
    u8 gs_viewport_reg;
    // Vertex shaders: the inputs the input layout feeds; pixel shaders: the inputs vertex shader
    // exports feed (system values left out).
    u8 input_count;
    ContainerInput inputs[CONTAINER_MAX_INPUTS];
    // Vertex and mesh shaders: the outputs, exported as parameters in register order (system values left
    // out).
    u8 output_count;
    ContainerInput outputs[CONTAINER_MAX_INPUTS];
    // Pixel shaders: their attributes; vertex, mesh and geometry shaders: their parameter exports (0 if the
    // stage data doesn't list them).
    u8 slot_count;
    ContainerSlot slots[CONTAINER_MAX_INPUTS];
    // FSSM root layout and used-resource records, 20 bytes each, borrowed from `object`; zero for other
    // containers. Empty tables have a null pointer.
    u32 native_layout_count;
    u32 native_used_count;
    const u8* native_layout;
    const u8* native_used;
};

// Where the driver's fetch subroutine leaves vertex shader inputs: four VGPRs per input register,
// after the system values (vertex ID, two others, instance ID). Vertex shaders that run as the ES start
// after the geometry stage's VGPRs (the geometry shader's five, then the vertex's four).
#define CONTAINER_FETCH_FIRST_VGPR    4
#define CONTAINER_ES_FETCH_FIRST_VGPR 9

// Opens a container for `stage` (vertex, pixel, mesh, geometry or compute). A vertex shader compiled to
// feed a geometry shader opens as its ES (es_item_dwords set). Pixel shader exports are patched to export
// all four components as 32-bit values, which desktop render target writes convert. False, with the
// reason in `error`, if the container is not in a known form.
bool console_container_open(const void* bytecode, usize size, ShaderStage stage, ConsoleContainerShader* out,
                            const char** error);
void console_container_close(ConsoleContainerShader* shader);
