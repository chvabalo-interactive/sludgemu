#pragma once

#include "shader/console_container.h"
#include "shader/translate.h"

// Links pixel shader hardware attributes to vertex/mesh shader hardware param exports.
// Validates unpacked DXBC OSG1/ISG1 semantic ranks against decoded RDNA machine code,
// falling back to hardware-export matching when the console compiler packed 16-bit
// interpolators into fewer slots than logical signature registers.
void console_link_pixel_inputs(const ConsoleContainerShader& exporter,
                               const ConsoleContainerShader& ps, ShaderInfo* info);

// ShaderInfo::mesh_param_link of a mesh pipeline from its pixel shader's code (nullptr: it has none), whose
// attributes read the export parameters `ps_input_param` names (ShaderInfo's; nullptr: each attribute
// reads the parameter of its own number).
void console_link_mesh_params(const u8* ps_code, u32 ps_code_size, const u8 ps_input_param[32], u8 link[32]);
