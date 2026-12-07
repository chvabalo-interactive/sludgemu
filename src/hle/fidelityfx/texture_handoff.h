#pragma once

#include <d3d12.h>

#include "common/types.h"

struct FfxTextureHandoff {
    ID3D12Resource* texture;
    D3D12_BARRIER_LAYOUT layout;
    D3D12_BARRIER_ACCESS access;
};

// The native SDK uses legacy ResourceBarrier and restores imported resources to their declared
// state. Give it COMMON on entry and take the resources back from COMMON on return.
inline void ffx_texture_handoff(ID3D12GraphicsCommandList7* list, const FfxTextureHandoff* textures,
                                u32 count, bool to_sdk) {
    D3D12_TEXTURE_BARRIER barriers[7];
    if (!count)
        return;
    for (u32 i = 0; i < count; i++) {
        const FfxTextureHandoff& t = textures[i];
        barriers[i] = {D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_ALL,
                       to_sdk ? t.access : D3D12_BARRIER_ACCESS_COMMON,
                       to_sdk ? D3D12_BARRIER_ACCESS_COMMON : t.access,
                       to_sdk ? t.layout : D3D12_BARRIER_LAYOUT_COMMON,
                       to_sdk ? D3D12_BARRIER_LAYOUT_COMMON : t.layout,
                       t.texture, {D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES}, D3D12_TEXTURE_BARRIER_FLAG_NONE};
    }
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, count};
    group.pTextureBarriers = barriers;
    list->Barrier(1, &group);
}
