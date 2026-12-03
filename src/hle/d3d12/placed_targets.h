#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// Views of placed memory over render target, depth and UAV textures.
//
// Titles also read the memory of a texture the GPU renders to through views that name only an address and
// a description (views of placed memory). The texture's contents exist only in its desktop texture, so
// such a view must show that texture, not a texture of its own filled from the title memory (which never
// sees what the GPU wrote). It can where the view describes the same texture: the same place, the same
// layout of elements in memory, and a format desktop lets a shader read the texture as: its own (or of
// its family, for textures created typeless), or one of the castable formats it was created with. Anything
// else keeps a texture of its own.
//
// Castable formats go to written colour textures whose console memory is never compressed: there a view
// in another format of the same element size reads the very texels the GPU wrote (titles pack data into
// integer UAV textures, as typed UAV stores can't write every format, and sample it as that format).

enum PlacedTargetMatch : u8 {
    PLACED_TARGET_SAME,         // the view shows the texture: view it
    PLACED_TARGET_CAST,         // the view shows the texture through one of its castable formats
    PLACED_TARGET_OTHER_SHAPE,  // another dimension, size, mip count, sample count, element size or swizzle
    PLACED_TARGET_OTHER_FORMAT, // the same memory layout, but desktop can't show the texture in the view's
                                // format: none of its castable formats (or a copy, for depth read as colour)
    PLACED_TARGET_STENCIL,      // a view of a stencil format (its plane is elsewhere on console)
    PLACED_TARGET_UNREADABLE,   // the texture denies shader reads
};

// How a view at a written texture's address relates to it. `written` and `view` are the console
// descriptions, `written_swizzle` and `view_swizzle` their swizzle modes as laid out in memory (with the
// bank rotation; see placed_target_swizzle), `view_format` the console format the view reads in. `casts`
// are the desktop formats the written texture's desktop texture was created castable to (cast_count of
// them; none: nullptr, 0).
PlacedTargetMatch placed_target_match(const D3D12_RESOURCE_DESC1& written, u32 written_swizzle,
                                      const D3D12_RESOURCE_DESC1& view, u32 view_swizzle,
                                      DXGI_FORMAT view_format, const DXGI_FORMAT* casts, u32 cast_count);

// The element size of the castable formats (format_cast_allow_list) a written texture of console
// description `written` gets; 0 for none. Those are colour textures the GPU renders to or writes as UAVs,
// single-sampled, whose console memory is never compressed (no render target access, or colour
// compression data denied, and no DCC allowed) and whose desktop texture holds the console texels as they
// are (no stand-in).
u32 placed_target_cast_size(const D3D12_RESOURCE_DESC1& written);

// The swizzle value placed_target_match compares: the swizzle mode (console_swizzle_mode) and the bank
// rotation the description's layout names.
u32 placed_target_swizzle(const D3D12_RESOURCE_DESC1& desc);
