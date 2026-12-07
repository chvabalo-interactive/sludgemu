#pragma once

#include "shader/console_container.h"
#include "shader/translate.h"

// Links pixel shader hardware attributes to vertex/mesh shader hardware param exports.
// Validates unpacked DXBC OSG1/ISG1 semantic ranks against decoded RDNA machine code,
// falling back to hardware-export matching when the console compiler packed 16-bit
// interpolators into fewer slots than logical signature registers.
void console_link_pixel_inputs(const ConsoleContainerShader& exporter,
                               const ConsoleContainerShader& ps, ShaderInfo* info);
