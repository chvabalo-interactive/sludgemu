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

struct ConsoleContainerShader {
    u8* object; // the decompressed shader object (owned: console_container_close)
    u32 object_size;
    u8* code; // machine code, inside `object`; pixel shader exports patched
    u32 code_size;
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
    u32 vs_out_cntl;     // vertex and mesh shaders: PA_CL_VS_OUT_CNTL (ShaderInfo::vs_out_cntl)
    // Vertex shaders: the inputs the input layout feeds; pixel shaders: the inputs vertex shader
    // exports feed (system values left out).
    u8 input_count;
    ContainerInput inputs[CONTAINER_MAX_INPUTS];
    // Vertex and mesh shaders: the outputs, exported as parameters in register order (system values left
    // out).
    u8 output_count;
    ContainerInput outputs[CONTAINER_MAX_INPUTS];
};

// Where the driver's fetch subroutine leaves vertex shader inputs: four VGPRs per input register,
// after the system values (vertex ID, two others, instance ID).
#define CONTAINER_FETCH_FIRST_VGPR 4

// Opens a container for `stage` (vertex, pixel, mesh or compute). Pixel shader exports are patched to export
// all four components as 32-bit values, which desktop render target writes convert. False, with the
// reason in `error`, if the container is not in a known form.
bool console_container_open(const void* bytecode, usize size, ShaderStage stage, ConsoleContainerShader* out,
                            const char** error);
void console_container_close(ConsoleContainerShader* shader);
