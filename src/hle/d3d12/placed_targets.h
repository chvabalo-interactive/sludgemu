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
// descriptions, `view_format` the console format the view reads in. `casts` are the desktop formats the
// written texture's desktop texture was created castable to (cast_count of them; none: nullptr, 0).
//
// The swizzle modes the two descriptions resolve to aren't compared: a GPU-written texture's views see what
// the GPU wrote. Titles describe a target's views as plain sampled textures, whose layout rules pick
// another swizzle mode than the target's (console layout rules too), and they show the target all the same.
// Where title memory holds what the CPU wrote (texture_sync.h), the mode decides where texels are, and
// callers compare it.
PlacedTargetMatch placed_target_match(const D3D12_RESOURCE_DESC1& written, const D3D12_RESOURCE_DESC1& view,
                                      DXGI_FORMAT view_format, const DXGI_FORMAT* casts, u32 cast_count);

// The element size of the castable formats (format_cast_allow_list) a written texture of console
// description `written` gets; 0 for none. Those are colour textures the GPU renders to or writes as UAVs,
// single-sampled, whose console memory is never compressed (no render target access, or colour
// compression data denied, and no DCC allowed) and whose desktop texture holds the console texels as they
// are (no stand-in).
u32 placed_target_cast_size(const D3D12_RESOURCE_DESC1& written);

// The swizzle mode (console_swizzle_mode) and bank rotation a description's layout names: where its
// texels are in memory.
u32 placed_target_swizzle(const D3D12_RESOURCE_DESC1& desc);

// Whether two descriptions hold the same elements, for the array slices both have (the view may have
// fewer): the same dimension, size, mip count, sample count and element size.
bool placed_target_same_shape(const D3D12_RESOURCE_DESC1& written, const D3D12_RESOURCE_DESC1& view);

// --- copies into textures of placed views ---------------------------------------------------------------
//
// GPU copies into a texture whose contents come from title memory (see texture_sync.h) write its desktop
// texture only. Views of placed memory over the same memory have desktop textures of their own, which on
// console would read what the copy wrote: copies are replayed into them, where they lay the texels out the
// same way and desktop copies move bytes between their formats.

// Whether a copy into a texture of console description `written` can be replayed into the texture of a view
// of placed memory described as `view` at the same address: the same shape (placed_target_same_shape) and
// swizzle (`written_swizzle`, `view_swizzle`: placed_target_swizzle), and desktop formats of one family,
// neither of them a stand-in.
bool placed_copy_compatible(const D3D12_RESOURCE_DESC1& written, u32 written_swizzle,
                            const D3D12_RESOURCE_DESC1& view, u32 view_swizzle);

// The view texture's desktop subresource holding desktop subresource `subresource` of the written texture,
// which has `mips` mips and `slices` array slices on desktop (1 for volumes); the view texture holds console
// mips from `view_first_mip` on, `view_mips` of them, and `view_slices` slices. ~0u if it doesn't hold it.
u32 placed_copy_subresource(u32 subresource, u32 mips, u32 slices, u32 view_first_mip, u32 view_mips,
                            u32 view_slices);

// The facts about an existing materialized texture (`existing_first_mip < wanted_first_mip`) that
// the coarser-mip reuse decision below needs, snapshotted by the caller (see resource.cpp) only
// after the desktop texture has actually been made and published, never predicted under
// g_placed.lock.
struct PlacedCoarserReuse {
    bool placed_view;
    bool reserved;
    bool target;
    u32 slot_count;
    u32 depth_or_array;
    u64 gpu_address;
    u64 sync_size;
    u64 tile_size;
};

// Whether an existing read-only texture may be reused for a coarser-mip placed view.
//
// A title-owned texture that materialized as reserved (`!placed_view && reserved`) only maps VRAM
// tiles for currently resident title pages and unmaps demoted fine mips automatically in
// texture_sync, so reusing it for a coarser-mip view (via a relative MostDetailedMip) pins no
// unmapped fine-mip tiles and avoids duplicating multi-MiB reserved textures. Any other texture
// (including view-owned `placed_view` textures and whole title textures whose reserved creation
// fell back) is only reused for a coarser mip when it is already materialized as a small
// (<= 64 KiB tile-pool-slotted), single-slice texture confined to a single 64 KiB physical page,
// so demoted fine-mip tiles or whole multi-MiB textures aren't pinned.
inline bool placed_texture_reusable_for_coarser_mip(const PlacedCoarserReuse& c) {
    if (!c.placed_view && !c.target && c.reserved)
        return true;
    if (c.reserved || c.target || !c.slot_count || c.depth_or_array > 1)
        return false;
    if (!c.sync_size || c.sync_size > c.tile_size)
        return false;
    return ((c.gpu_address ^ (c.gpu_address + c.sync_size - 1)) >> 16) == 0;
}

// Whether a newly placed title-owned read-only texture may share the desktop texture, texture_sync
// entry, and ViewRecords of an existing canonical placed title texture at the same address.
inline bool placed_resource_can_share_backing(bool candidate_placed_view, bool candidate_is_alias,
                                              bool candidate_host_written, u32 candidate_first_mip,
                                              bool same_desc_and_swizzle) {
    return !candidate_placed_view && !candidate_is_alias && !candidate_host_written &&
           candidate_first_mip == 0 && same_desc_and_swizzle;
}

// Whether a multi-slice Texture2DArray is far smaller as a committed whole texture than as a
// D3D12 reserved texture (which allocates at least one 64 KiB tile per array slice). Capped at
// 4 MiB so large streamable texture arrays keep demand-paged reserved tiles.
inline bool placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION dimension, u32 depth_or_array, u64 whole_bytes,
                                      u64 tile_size) {
    if (dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || depth_or_array <= 1 || !tile_size)
        return false;
    if (!whole_bytes || whole_bytes > MiB(4))
        return false;
    return whole_bytes * 2ull <= (u64)depth_or_array * tile_size;
}
