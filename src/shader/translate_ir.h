// Console shader translation to the shader IR (shader/ir.h), for the DXIL backend: the same model as the
// HLSL translation (see translate.h), built as SSA values instead of text.
//
// The IR front end shares everything before emission with the HLSL one (decoding, blocks, wave size and
// lanes, the tag, liveness and lane analyses, slot uses) and gives the same results instruction by
// instruction. It covers what has been ported so far; anything else fails translation with the reason,
// and the caller takes the HLSL path for that program. Compute, vertex, pixel and mesh programs for now.

#pragma once

#include "common/types.h"
#include "shader/dxil/dxil_shader.h"
#include "shader/ir.h"
#include "shader/translate.h"

// Root-bound resources a translated program can declare: the user data constant buffer, the descriptor
// shadow, a raw view per root descriptor and the inline samplers.
#define IR_SHADER_MAX_RESOURCES (2 + SHADER_MAX_ROOT_PARAMETERS + SHADER_MAX_INLINE_SAMPLERS)

// Signature elements a translated program declares, per signature. Vertex and pixel shaders: 32 attributes
// or elements, plus the position and the system values. Mesh shader outputs: the position, two arrays each
// of clip and cull distances and 32 parameters (37).
#define IR_SHADER_MAX_ELEMENTS 40

// What the DXIL writer needs besides the module. desc.resources and the signatures point into this struct:
// it must stay where shader_translate_ir filled it (or the caller points them at the copy).
struct IrShaderDesc {
    DxilShaderDesc desc;
    DxilResource resources[IR_SHADER_MAX_RESOURCES];
    // The stage signatures: what DXC gives the HLSL front end's declarations (names, rows, columns,
    // interpolation, system values), so that a stage translated here links with one DXC compiled.
    DxilSigElement inputs[IR_SHADER_MAX_ELEMENTS];
    DxilSigElement outputs[IR_SHADER_MAX_ELEMENTS];
    // Instructions in the module as built (folded and numbered within blocks while building) and after
    // ir_optimize, for reports.
    u32 insts_built;
    u32 insts_final;
    bool predicate_backend;
};

enum IrFlatChoice : u8 {
    IR_FLAT_BY_COST,
    IR_FLAT_NEVER,
    IR_FLAT_ALWAYS,
};

// Development options (shader_tool's coverage reports, tests).
struct IrTranslateOptions {
    // Memory instructions keep their sources alive and give their destinations unknown values instead of
    // failing translation, so that the rest of a program is translated as far as it goes. The result is
    // not a working program.
    bool stub_memory;
    // For programs lowered in precise mode (dxil_lowering_set_precise). The IR folds only what holds for
    // every value (signed zeros, NaNs and infinities kept) whatever this says.
    bool precise;
    // Whether a compute program is built flat (see emit_flat): by what its branches would cost the driver
    // (the default), never or always, so that tools can compare the two lowerings.
    IrFlatChoice flat;
    // With IR_FLAT_BY_COST: the most blocks times instructions a compute program keeps its branches with
    // (0: BRANCHY_MAX_COST, see emit_flat).
    u64 branchy_max_cost;
    // Keep every wave64 program's waves whole, two lanes per thread on desktop waves of 32, where they
    // could be split (see waves_split), so that tools can compare the two.
    bool whole_waves;
    // Opt into the predicate SSA compute front end. Check desc.predicate_backend for fallback.
    bool predicate;
};

// Translates `code` to `ir` (reset first, optimized on success) and `desc`. `out` gets what the pipeline
// needs to know about the program, as shader_translate gives it (out->hlsl stays empty); returns false
// with out->error set where the program uses something the IR front end does not handle yet.
bool shader_translate_ir(const void* code, u32 size, const ShaderInfo& info, const ShaderTarget& target,
                         IrModule* ir, IrShaderDesc* desc, TranslatedShader* out,
                         const IrTranslateOptions* options = nullptr);
