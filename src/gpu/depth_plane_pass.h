#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// Draws depth values into the depth plane of a depth texture from a buffer, and takes them back.
//
// For depth planes no colour format copies to (24-bit depth): a twin's contents reach the plane by a draw
// (hle/d3d12/depth_twins.h). One triangle covers subresource (`mip`, `slice`) of `depth`, every pixel writing
// the value its texel holds in `source`: rows `row_pitch` bytes apart, 16-bit unsigned normalized steps
// (`steps`) or 32-bit floats. The depth test passes always; stencil is left as it is.
//
// `depth` must be in the depth-stencil write layout and `source` readable by pixel shaders. The pass sets
// the list's pipeline, graphics root signature and arguments, targets, viewport, scissor and topology,
// putting none back: the caller restores the list's own. False, logged once, if the pipeline can't be made
// (nothing recorded then).
bool depth_plane_pass_record(ID3D12GraphicsCommandList* list, ID3D12Resource* depth, u32 mip, u32 slice,
                             D3D12_GPU_VIRTUAL_ADDRESS source, u32 row_pitch, bool steps);

// The other way: a dispatch converting one subresource of a 24-bit depth plane, copied into `buffer` at
// footprint `plane` (32-bit texels, depth in the low 24 bits), into its twin's texels at footprint `twin` of
// the same buffer: 16-bit unsigned normalized steps (`steps`) or 32-bit floats, ready to be copied into the
// twin.
//
// `buffer` must allow and be in unordered access. The dispatch sets the list's pipeline, compute root
// signature and arguments, putting none back: the caller restores the list's own. False, logged once, if
// the pipeline can't be made (nothing recorded then).
bool depth_plane_take_record(ID3D12GraphicsCommandList* list, ID3D12Resource* buffer,
                             const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& plane,
                             const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& twin, bool steps);
