#include "hle/d3d12/placed_targets.h"

#include "gpu/console_layout.h"
#include "gpu/formats.h"

// Mips of a description: 0 names the full chain.
static u32 mip_count(const D3D12_RESOURCE_DESC1& d) {
    if (d.MipLevels)
        return d.MipLevels;
    u64 largest = d.Width > d.Height ? d.Width : d.Height;
    if (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && d.DepthOrArraySize > largest)
        largest = d.DepthOrArraySize;
    u32 mips = 1;
    while (largest > 1) {
        largest >>= 1;
        mips++;
    }
    return mips;
}

// Whether two descriptions hold the same elements for the slices both have: console layouts put the
// smallest mips first, so mip offsets depend on the mip count; a slice holds a whole mip chain, so a view of
// fewer array slices sees the first ones (volumes lay out depth inside each mip).
bool placed_target_same_shape(const D3D12_RESOURCE_DESC1& written, const D3D12_RESOURCE_DESC1& view) {
    if (written.Dimension != view.Dimension || written.Width != view.Width || written.Height != view.Height ||
        written.SampleDesc.Count != view.SampleDesc.Count || written.SampleDesc.Quality != view.SampleDesc.Quality ||
        mip_count(written) != mip_count(view))
        return false;
    if (written.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? view.DepthOrArraySize != written.DepthOrArraySize
                                                                 : view.DepthOrArraySize > written.DepthOrArraySize)
        return false;
    FormatInfo a = format_info(written.Format), b = format_info(view.Format);
    return a.kind != FORMAT_KIND_UNKNOWN && a.bytes_per_element == b.bytes_per_element &&
           a.block_width == b.block_width && a.block_height == b.block_height;
}

PlacedTargetMatch placed_target_match(const D3D12_RESOURCE_DESC1& written, const D3D12_RESOURCE_DESC1& view,
                                      DXGI_FORMAT view_format, const DXGI_FORMAT* casts, u32 cast_count) {
    if (!placed_target_same_shape(written, view))
        return PLACED_TARGET_OTHER_SHAPE;
    if (written.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        return PLACED_TARGET_UNREADABLE;
    if (view_format == DXGI_FORMAT_UNKNOWN)
        view_format = view.Format;
    if (format_info(view_format).kind == FORMAT_KIND_STENCIL)
        return PLACED_TARGET_STENCIL;
    if (format_viewable_uncast(written.Format, written.Flags, view_format))
        return PLACED_TARGET_SAME;
    // A castable format: the texture's own must be one too (a list makes a texture take only listed views),
    // and the view's must read the console bits as they are (no stand-in).
    if (format_has_stand_in(view_format))
        return PLACED_TARGET_OTHER_FORMAT;
    DXGI_FORMAT created = format_desktop_target(written.Format, written.Flags);
    DXGI_FORMAT shown = format_desktop_shader_read(view_format);
    bool created_listed = false, shown_listed = false;
    for (u32 i = 0; i < cast_count; i++) {
        created_listed = created_listed || casts[i] == created;
        shown_listed = shown_listed || casts[i] == shown;
    }
    return created_listed && shown_listed ? PLACED_TARGET_CAST : PLACED_TARGET_OTHER_FORMAT;
}

u32 placed_target_cast_size(const D3D12_RESOURCE_DESC1& d) {
    const u32 written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER || !(d.Flags & written) ||
        (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || d.SampleDesc.Count != 1)
        return 0;
    // The views show the desktop texture, which holds no console compression metadata: a title that reads
    // a target in another format has it decompressed on console first. Lists can cost a desktop render
    // target its own compression, though, so render targets get one only where the title says its memory is
    // plain texels anyway: it denies compression data and DCC, or it writes the texture through unordered
    // access too (console UAV writes need uncompressed memory, and its passes read what they wrote).
    bool plain = (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
                 (!(d.Flags & CONSOLE_RESOURCE_FLAG_ALLOW_DCC) &&
                  (!(d.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
                   (d.Flags & CONSOLE_RESOURCE_FLAG_DENY_COLOR_COMPRESSION_DATA)));
    if (!plain)
        return 0;
    FormatInfo f = format_info(d.Format);
    if (f.kind != FORMAT_KIND_COLOR || format_has_stand_in(d.Format))
        return 0;
    // Writable formats desktop can't write get a stand-in of another size (R9G9B9E5 as R16G16B16A16_FLOAT).
    DXGI_FORMAT created = format_desktop_target(d.Format, d.Flags);
    if (created == DXGI_FORMAT_UNKNOWN || created != format_desktop_resource(d.Format) ||
        format_info(created).bytes_per_element != f.bytes_per_element)
        return 0;
    return f.bytes_per_element;
}

u32 placed_target_swizzle(const D3D12_RESOURCE_DESC1& desc) {
    ConsoleTextureDesc t = {};
    t.dimension = desc.Dimension;
    t.width = desc.Width;
    t.height = desc.Height;
    t.depth_or_array_size = desc.DepthOrArraySize;
    t.mip_levels = desc.MipLevels;
    t.format = desc.Format;
    t.sample_count = desc.SampleDesc.Count;
    t.layout = desc.Layout;
    t.flags = desc.Flags;
    u32 rotation = desc.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR ? 0 : (u32)desc.Layout & 0xF000u;
    return console_swizzle_mode(t) | rotation;
}

bool placed_copy_compatible(const D3D12_RESOURCE_DESC1& written, u32 written_swizzle,
                            const D3D12_RESOURCE_DESC1& view, u32 view_swizzle) {
    if (written_swizzle != view_swizzle || !placed_target_same_shape(written, view))
        return false;
    // Copies move bytes between formats of one family; stand-ins hold other bytes than title memory.
    DXGI_FORMAT a = format_desktop_target(written.Format, written.Flags);
    DXGI_FORMAT b = format_desktop_target(view.Format, view.Flags);
    return a != DXGI_FORMAT_UNKNOWN && b != DXGI_FORMAT_UNKNOWN && !format_has_stand_in(written.Format) &&
           !format_has_stand_in(view.Format) && format_cast_family(a) == format_cast_family(b);
}

u32 placed_copy_subresource(u32 subresource, u32 mips, u32 slices, u32 view_first_mip, u32 view_mips,
                            u32 view_slices) {
    if (!mips || subresource >= mips * slices)
        return ~0u; // (another plane: the textures this serves have one)
    u32 mip = subresource % mips, slice = subresource / mips;
    if (mip < view_first_mip || mip - view_first_mip >= view_mips || slice >= view_slices)
        return ~0u;
    return (mip - view_first_mip) + slice * view_mips;
}
