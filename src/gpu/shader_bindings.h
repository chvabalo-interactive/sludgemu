#pragma once

#include <d3d12.h>
#include "shader/translate.h"

// The translation numbers the appended parameters, registers and runtime values in the same order.
// Volatile ranges keep hardware bounds checks, including on drivers that promote static tables.
inline bool append_shader_bindings(const ShaderBindings& plan, D3D12_ROOT_PARAMETER1* params,
                                   D3D12_DESCRIPTOR_RANGE1* ranges, u32& count, u32& dwords) {
    for (u32 i = 0; i < plan.count; i++) {
        ShaderBindingKind kind = plan.entries[i].kind;
        bool table = kind >= BIND_TABLE_RAW;
        dwords += table ? 1 : 2;
        if (dwords > SHADER_ROOT_DWORDS)
            return false;
        D3D12_ROOT_PARAMETER1& p = params[count++];
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        if (table) {
            ranges[i] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, i, SHADER_BINDING_SPACE,
                         D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
            p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            p.DescriptorTable = {1, &ranges[i]};
        } else {
            p.ParameterType = kind == BIND_ROOT_CBV ? D3D12_ROOT_PARAMETER_TYPE_CBV : D3D12_ROOT_PARAMETER_TYPE_SRV;
            p.Descriptor = {i, SHADER_BINDING_SPACE, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
        }
    }
    if (u32 words = binding_bias_words(plan)) {
        dwords += words;
        if (dwords > SHADER_ROOT_DWORDS)
            return false;
        D3D12_ROOT_PARAMETER1& p = params[count++];
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p.Constants = {SHADER_ROOT_DWORDS, SHADER_BINDING_SPACE, words};
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    return true;
}
