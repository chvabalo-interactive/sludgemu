#include "gpu/shader_build.h"

#include <stdlib.h>
#include <string.h>

#include "common/types.h"

const wchar_t* shader_build_profile(ShaderStage stage, const ShaderTarget& target) {
    switch (stage) {
    case SHADER_VERTEX:
        return L"vs_6_6";
    case SHADER_PIXEL:
        return target.helper_lane_waves ? L"ps_6_7" : L"ps_6_6"; // see ShaderTarget
    case SHADER_MESH:
        return L"ms_6_6";
    default:
        return L"cs_6_6";
    }
}

u32 shader_build_options(ShaderStage stage, const ShaderTarget& target,
                         const wchar_t* out[SHADER_BUILD_OPTIONS]) {
    const wchar_t* options[SHADER_BUILD_OPTIONS] = {L"-E", L"main", L"-T", shader_build_profile(stage, target),
                                                    L"-O3", L"-HV", L"2021", L"-Qstrip_debug", L"-Qstrip_reflect"};
    memcpy(out, options, sizeof(options));
    return SHADER_BUILD_OPTIONS;
}

bool shader_build_binary(const TranslatedShader& t, const void* dxil, usize size, ShaderBinary* out) {
    out->dxil = shader_binary_alloc(size);
    if (!out->dxil)
        return false;
    out->dxil_owner = out->dxil;
    memcpy(out->dxil, dxil, size);
    out->dxil_size = size;
    out->vertex_element_mask = t.vertex_element_mask;
    memcpy(out->element_format, t.element_format, sizeof(out->element_format));
    out->ps_target_mask = t.ps_target_mask;
    out->ps_writes_depth = t.ps_writes_depth;
    out->sampler_count = t.sampler_count;
    memcpy(out->samplers, t.samplers, sizeof(out->samplers));
    memcpy(out->table_reach, t.table_reach, sizeof(out->table_reach));
    out->bindings = nullptr;
    if (t.bindings.count) {
        out->bindings = (ShaderBindings*)shader_binary_alloc(sizeof(ShaderBindings));
        if (!out->bindings) {
            shader_binary_free(out);
            return false;
        }
        *out->bindings = t.bindings;
    }
    out->vs_param_mask = t.vs_param_mask;
    out->empty_acceleration_structure = t.empty_acceleration_structure;
    return true;
}
