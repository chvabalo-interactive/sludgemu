#pragma once

#include <wchar.h>

#include "common/types.h"
#include "gpu/shader_cache.h"
#include "shader/translate.h"

// What decides a program's binary besides the translator itself: the profile and options its HLSL is
// compiled with, and what a binary keeps of its translation. The cache generation hashes these sources
// with the translator's (src/CMakeLists.txt, SLUDGE_TRANSLATOR_SOURCES): a change here makes new
// binaries, a change to how programs are scheduled and cached (gpu/shader_programs.cpp) doesn't.

// The shader model profile programs of `stage` are compiled for.
const wchar_t* shader_build_profile(ShaderStage stage, const ShaderTarget& target);

// DXC's options for a translation of `stage`, into `out`; returns how many.
#define SHADER_BUILD_OPTIONS 9
u32 shader_build_options(ShaderStage stage, const ShaderTarget& target, const wchar_t* out[SHADER_BUILD_OPTIONS]);

// The built program `dxil` with what pipelines need to know about it from its translation into `out`;
// false if out of memory.
bool shader_build_binary(const TranslatedShader& t, const void* dxil, usize size, ShaderBinary* out);
