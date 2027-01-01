#include "gpu/formats.h"

#include <d3d12.h>

static FormatInfo color(u8 bytes) {
    return {FORMAT_KIND_COLOR, bytes, 1, 1};
}

FormatInfo format_info(DXGI_FORMAT f) {
    switch ((u32)f) { // console-only formats are outside the DXGI enum
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32A32_SINT:
        return color(16);
    case DXGI_FORMAT_R32G32B32_TYPELESS:
    case DXGI_FORMAT_R32G32B32_FLOAT:
    case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32_SINT:
        return color(12);
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM:
    case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32_SINT:
        return color(8);
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        return {FORMAT_KIND_DEPTH_STENCIL, 4, 1, 1};
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        return {FORMAT_KIND_DEPTH, 4, 1, 1};
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
        return {FORMAT_KIND_STENCIL, 1, 1, 1};
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
    case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R11G11B10_FLOAT:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R8G8B8A8_SNORM:
    case DXGI_FORMAT_R8G8B8A8_SINT:
    case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT:
    case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R16G16_SNORM:
    case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8X8_UNORM:
    case DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM:
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
    case CONSOLE_FORMAT_R10G10B10_7E3_A2_FLOAT:
    case CONSOLE_FORMAT_R10G10B10_6E4_A2_FLOAT:
    case CONSOLE_FORMAT_R10G10B10_SNORM_A2_UNORM:
        return color(4);
    case DXGI_FORMAT_D32_FLOAT:
        return {FORMAT_KIND_DEPTH, 4, 1, 1};
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case CONSOLE_FORMAT_R24G8_UNORM:
        return {FORMAT_KIND_DEPTH_STENCIL, 4, 1, 1};
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
        return {FORMAT_KIND_DEPTH, 4, 1, 1};
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
        return {FORMAT_KIND_STENCIL, 1, 1, 1};
    case DXGI_FORMAT_R8G8_TYPELESS:
    case DXGI_FORMAT_R8G8_UNORM:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R8G8_SINT:
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_R16_FLOAT:
    case DXGI_FORMAT_R16_UNORM:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R16_SNORM:
    case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_B5G6R5_UNORM:
    case DXGI_FORMAT_B5G5R5A1_UNORM:
    case DXGI_FORMAT_B4G4R4A4_UNORM:
        return color(2);
    case DXGI_FORMAT_D16_UNORM:
        return {FORMAT_KIND_DEPTH, 2, 1, 1};
    case CONSOLE_FORMAT_D16_UNORM_S8_UINT:
        return {FORMAT_KIND_DEPTH_STENCIL, 2, 1, 1};
    case CONSOLE_FORMAT_R16_UNORM_X8_TYPELESS:
        return {FORMAT_KIND_DEPTH, 2, 1, 1};
    case CONSOLE_FORMAT_X16_TYPELESS_G8_UINT:
        return {FORMAT_KIND_STENCIL, 1, 1, 1};
    case DXGI_FORMAT_R8_TYPELESS:
    case DXGI_FORMAT_R8_UNORM:
    case DXGI_FORMAT_R8_UINT:
    case DXGI_FORMAT_R8_SNORM:
    case DXGI_FORMAT_R8_SINT:
    case DXGI_FORMAT_A8_UNORM:
    case CONSOLE_FORMAT_R4G4_UNORM:
        return color(1);
    case DXGI_FORMAT_R8G8_B8G8_UNORM:
    case DXGI_FORMAT_G8R8_G8B8_UNORM:
    case DXGI_FORMAT_YUY2:
        return {FORMAT_KIND_PACKED_422, 4, 2, 1};
    case DXGI_FORMAT_Y210:
    case DXGI_FORMAT_Y216:
        return {FORMAT_KIND_PACKED_422, 8, 2, 1};
    case DXGI_FORMAT_AYUV:
    case DXGI_FORMAT_Y410:
        return color(4);
    case DXGI_FORMAT_Y416:
        return color(8);
    case DXGI_FORMAT_BC1_TYPELESS:
    case DXGI_FORMAT_BC1_UNORM:
    case DXGI_FORMAT_BC1_UNORM_SRGB:
    case DXGI_FORMAT_BC4_TYPELESS:
    case DXGI_FORMAT_BC4_UNORM:
    case DXGI_FORMAT_BC4_SNORM:
        return {FORMAT_KIND_BLOCK_COMPRESSED, 8, 4, 4};
    case DXGI_FORMAT_BC2_TYPELESS:
    case DXGI_FORMAT_BC2_UNORM:
    case DXGI_FORMAT_BC2_UNORM_SRGB:
    case DXGI_FORMAT_BC3_TYPELESS:
    case DXGI_FORMAT_BC3_UNORM:
    case DXGI_FORMAT_BC3_UNORM_SRGB:
    case DXGI_FORMAT_BC5_TYPELESS:
    case DXGI_FORMAT_BC5_UNORM:
    case DXGI_FORMAT_BC5_SNORM:
    case DXGI_FORMAT_BC6H_TYPELESS:
    case DXGI_FORMAT_BC6H_UF16:
    case DXGI_FORMAT_BC6H_SF16:
    case DXGI_FORMAT_BC7_TYPELESS:
    case DXGI_FORMAT_BC7_UNORM:
    case DXGI_FORMAT_BC7_UNORM_SRGB:
        return {FORMAT_KIND_BLOCK_COMPRESSED, 16, 4, 4};
    case DXGI_FORMAT_NV12:
    case DXGI_FORMAT_420_OPAQUE:
    case DXGI_FORMAT_NV11:
        return {FORMAT_KIND_VIDEO, 1, 1, 1};
    case DXGI_FORMAT_P010:
    case DXGI_FORMAT_P016:
        return {FORMAT_KIND_VIDEO, 2, 1, 1};
    default:
        return {FORMAT_KIND_UNKNOWN, 0, 1, 1};
    }
}

// --- desktop equivalents ---------------------------------------------------------------------------

DXGI_FORMAT format_desktop(DXGI_FORMAT f) {
    switch ((u32)f) {
    case CONSOLE_FORMAT_R10G10B10_7E3_A2_FLOAT:
    case CONSOLE_FORMAT_R10G10B10_6E4_A2_FLOAT:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case CONSOLE_FORMAT_R10G10B10_SNORM_A2_UNORM:
        return DXGI_FORMAT_R16G16B16A16_SNORM; // alpha's 0..1 fits the signed range
    case CONSOLE_FORMAT_R4G4_UNORM:
        return DXGI_FORMAT_R8G8_UNORM;
    case DXGI_FORMAT_B5G6R5_UNORM: // optional on desktop, and never UAVs there
    case DXGI_FORMAT_B5G5R5A1_UNORM:
    case DXGI_FORMAT_B4G4R4A4_UNORM:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case CONSOLE_FORMAT_D16_UNORM_S8_UINT:
    case CONSOLE_FORMAT_R24G8_UNORM:
        return DXGI_FORMAT_D24_UNORM_S8_UINT;
    case CONSOLE_FORMAT_R16_UNORM_X8_TYPELESS:
        return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case CONSOLE_FORMAT_X16_TYPELESS_G8_UINT:
        return DXGI_FORMAT_X24_TYPELESS_G8_UINT;
    case CONSOLE_FORMAT_SAMPLER_FEEDBACK_MIN_MIP:
        return DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE;
    case CONSOLE_FORMAT_SAMPLER_FEEDBACK_REGIONS:
        return DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE;
    default:
        // The rest share their values; past the last shared one, desktop's meanings differ.
        if ((u32)f <= DXGI_FORMAT_B4G4R4A4_UNORM || (f >= DXGI_FORMAT_P208 && f <= DXGI_FORMAT_V408))
            return f;
        return DXGI_FORMAT_UNKNOWN;
    }
}

DXGI_FORMAT format_desktop_resource(DXGI_FORMAT f) {
    DXGI_FORMAT d = format_desktop(f);
    switch (d) {
    case DXGI_FORMAT_D32_FLOAT:
        return DXGI_FORMAT_R32_TYPELESS;
    case DXGI_FORMAT_D16_UNORM:
        return DXGI_FORMAT_R16_TYPELESS;
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
        return DXGI_FORMAT_R24G8_TYPELESS;
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        return DXGI_FORMAT_R32G8X24_TYPELESS;
    default:
        return d;
    }
}

DXGI_FORMAT format_desktop_target(DXGI_FORMAT f, u32 resource_flags) {
    // Console titles render/UAV-write R9G9B9E5_SHAREDEXP (e.g. FSR output); desktop only allows
    // sampled reads, so stand in R16G16B16A16_FLOAT when RT or UAV access is requested.
    const u32 writable = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (f == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && (resource_flags & writable))
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    if (format_srgb_typeless(f, resource_flags))
        return format_cast_family(format_desktop_resource(f));
    return format_desktop_resource(f);
}

DXGI_FORMAT format_zero_rtv(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R32G32B32_TYPELESS: return DXGI_FORMAT_R32G32B32_FLOAT;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R8G8_TYPELESS: return DXGI_FORMAT_R8G8_UNORM;
    case DXGI_FORMAT_R16_TYPELESS: return DXGI_FORMAT_R16_FLOAT;
    case DXGI_FORMAT_R8_TYPELESS: return DXGI_FORMAT_R8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_TYPELESS: return DXGI_FORMAT_B8G8R8X8_UNORM;
    default: return f;
    }
}

bool format_is_srgb(DXGI_FORMAT f) {
    return format_srgb_linear(f) != f;
}

DXGI_FORMAT format_srgb_linear(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8X8_UNORM;
    case DXGI_FORMAT_BC1_UNORM_SRGB:
        return DXGI_FORMAT_BC1_UNORM;
    case DXGI_FORMAT_BC2_UNORM_SRGB:
        return DXGI_FORMAT_BC2_UNORM;
    case DXGI_FORMAT_BC3_UNORM_SRGB:
        return DXGI_FORMAT_BC3_UNORM;
    case DXGI_FORMAT_BC7_UNORM_SRGB:
        return DXGI_FORMAT_BC7_UNORM;
    default:
        return f;
    }
}

bool format_srgb_typeless(DXGI_FORMAT f, u32 resource_flags) {
    return (resource_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && format_is_srgb(format_desktop(f));
}

DXGI_FORMAT format_desktop_uav(DXGI_FORMAT view) {
    return format_srgb_linear(view);
}

DXGI_FORMAT format_desktop_shader_read(DXGI_FORMAT f) {
    DXGI_FORMAT d = format_desktop(f);
    switch (d) {
    case DXGI_FORMAT_D32_FLOAT:
        return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_D16_UNORM:
        return DXGI_FORMAT_R16_UNORM;
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
        return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    default:
        return d;
    }
}

bool format_has_stand_in(DXGI_FORMAT f) {
    switch ((u32)f) {
    case CONSOLE_FORMAT_R10G10B10_7E3_A2_FLOAT:
    case CONSOLE_FORMAT_R10G10B10_6E4_A2_FLOAT:
    case CONSOLE_FORMAT_R10G10B10_SNORM_A2_UNORM:
    case CONSOLE_FORMAT_R4G4_UNORM:
    case DXGI_FORMAT_B5G6R5_UNORM:
    case DXGI_FORMAT_B5G5R5A1_UNORM:
    case DXGI_FORMAT_B4G4R4A4_UNORM:
    case CONSOLE_FORMAT_D16_UNORM_S8_UINT:
    case CONSOLE_FORMAT_R16_UNORM_X8_TYPELESS:
    case CONSOLE_FORMAT_X16_TYPELESS_G8_UINT:
        return true;
    default:
        return false;
    }
}

static bool is_d16_s8_family(DXGI_FORMAT f) {
    return f == CONSOLE_FORMAT_D16_UNORM_S8_UINT || f == CONSOLE_FORMAT_R16_UNORM_X8_TYPELESS ||
           f == CONSOLE_FORMAT_X16_TYPELESS_G8_UINT;
}

bool format_view_compatible(DXGI_FORMAT resource, DXGI_FORMAT view) {
    if (view == DXGI_FORMAT_UNKNOWN || view == resource)
        return true;
    if (!format_has_stand_in(resource) && !format_has_stand_in(view)) {
        // The planes of a depth-stencil texture are viewed in its own family only: desktop removes the
        // device for any other. It checks the rest itself.
        DXGI_FORMAT from = format_cast_family(format_desktop(resource));
        DXGI_FORMAT to = format_cast_family(format_desktop(view));
        return from == to || (from != DXGI_FORMAT_R24G8_TYPELESS && from != DXGI_FORMAT_R32G8X24_TYPELESS);
    }
    return is_d16_s8_family(resource) && is_d16_s8_family(view);
}

// --- casting between formats -------------------------------------------------------------------------

DXGI_FORMAT format_cast_family(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32A32_SINT:
        return DXGI_FORMAT_R32G32B32A32_TYPELESS;
    case DXGI_FORMAT_R32G32B32_TYPELESS:
    case DXGI_FORMAT_R32G32B32_FLOAT:
    case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32_SINT:
        return DXGI_FORMAT_R32G32B32_TYPELESS;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM:
    case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R16G16B16A16_SINT:
        return DXGI_FORMAT_R16G16B16A16_TYPELESS;
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32_SINT:
        return DXGI_FORMAT_R32G32_TYPELESS;
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
        return DXGI_FORMAT_R32G8X24_TYPELESS;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
    case DXGI_FORMAT_R10G10B10A2_UINT:
        return DXGI_FORMAT_R10G10B10A2_TYPELESS;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R8G8B8A8_SNORM:
    case DXGI_FORMAT_R8G8B8A8_SINT:
        return DXGI_FORMAT_R8G8B8A8_TYPELESS;
    case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT:
    case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R16G16_SNORM:
    case DXGI_FORMAT_R16G16_SINT:
        return DXGI_FORMAT_R16G16_TYPELESS;
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_R32_SINT:
        return DXGI_FORMAT_R32_TYPELESS;
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
        return DXGI_FORMAT_R24G8_TYPELESS;
    case DXGI_FORMAT_R8G8_TYPELESS:
    case DXGI_FORMAT_R8G8_UNORM:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R8G8_SINT:
        return DXGI_FORMAT_R8G8_TYPELESS;
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_R16_FLOAT:
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_UNORM:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R16_SNORM:
    case DXGI_FORMAT_R16_SINT:
        return DXGI_FORMAT_R16_TYPELESS;
    case DXGI_FORMAT_R8_TYPELESS:
    case DXGI_FORMAT_R8_UNORM:
    case DXGI_FORMAT_R8_UINT:
    case DXGI_FORMAT_R8_SNORM:
    case DXGI_FORMAT_R8_SINT:
        return DXGI_FORMAT_R8_TYPELESS;
    case DXGI_FORMAT_BC1_TYPELESS:
    case DXGI_FORMAT_BC1_UNORM:
    case DXGI_FORMAT_BC1_UNORM_SRGB:
        return DXGI_FORMAT_BC1_TYPELESS;
    case DXGI_FORMAT_BC2_TYPELESS:
    case DXGI_FORMAT_BC2_UNORM:
    case DXGI_FORMAT_BC2_UNORM_SRGB:
        return DXGI_FORMAT_BC2_TYPELESS;
    case DXGI_FORMAT_BC3_TYPELESS:
    case DXGI_FORMAT_BC3_UNORM:
    case DXGI_FORMAT_BC3_UNORM_SRGB:
        return DXGI_FORMAT_BC3_TYPELESS;
    case DXGI_FORMAT_BC4_TYPELESS:
    case DXGI_FORMAT_BC4_UNORM:
    case DXGI_FORMAT_BC4_SNORM:
        return DXGI_FORMAT_BC4_TYPELESS;
    case DXGI_FORMAT_BC5_TYPELESS:
    case DXGI_FORMAT_BC5_UNORM:
    case DXGI_FORMAT_BC5_SNORM:
        return DXGI_FORMAT_BC5_TYPELESS;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8A8_TYPELESS;
    case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM:
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8X8_TYPELESS;
    case DXGI_FORMAT_BC6H_TYPELESS:
    case DXGI_FORMAT_BC6H_UF16:
    case DXGI_FORMAT_BC6H_SF16:
        return DXGI_FORMAT_BC6H_TYPELESS;
    case DXGI_FORMAT_BC7_TYPELESS:
    case DXGI_FORMAT_BC7_UNORM:
    case DXGI_FORMAT_BC7_UNORM_SRGB:
        return DXGI_FORMAT_BC7_TYPELESS;
    default:
        return f; // a family of its own
    }
}

bool format_viewable_uncast(DXGI_FORMAT resource, u32 resource_flags, DXGI_FORMAT view) {
    if (view == DXGI_FORMAT_UNKNOWN || view == resource)
        return true; // the texture's own format: its views are made as for every texture
    if (!format_view_compatible(resource, view))
        return false;
    DXGI_FORMAT created = format_desktop_target(resource, resource_flags);
    DXGI_FORMAT shown = format_desktop_shader_read(view);
    if (created == DXGI_FORMAT_UNKNOWN || shown == DXGI_FORMAT_UNKNOWN)
        return false;
    if (shown == created)
        return true;
    // Fully typed textures take views of their own format only; typeless ones, any of their family (a
    // format that is its own family is typeless or alone in it).
    return format_cast_family(created) == created && format_cast_family(shown) == created;
}

// Listed by hand rather than derived from the format tables: a cast list only takes formats whose bits a
// shader reads as plain texels, and the tables also hold depth-plane, palette and video formats of the
// same sizes.
static const DXGI_FORMAT k_cast_1[] = {DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8_SNORM,
                                       DXGI_FORMAT_R8_SINT};
static const DXGI_FORMAT k_cast_2[] = {DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8_UINT, DXGI_FORMAT_R8G8_SNORM,
                                       DXGI_FORMAT_R8G8_SINT,  DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_UNORM,
                                       DXGI_FORMAT_R16_UINT,   DXGI_FORMAT_R16_SNORM, DXGI_FORMAT_R16_SINT};
static const DXGI_FORMAT k_cast_4[] = {DXGI_FORMAT_R8G8B8A8_UNORM,
                                       DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                                       DXGI_FORMAT_R8G8B8A8_UINT,
                                       DXGI_FORMAT_R8G8B8A8_SNORM,
                                       DXGI_FORMAT_R8G8B8A8_SINT,
                                       DXGI_FORMAT_R16G16_FLOAT,
                                       DXGI_FORMAT_R16G16_UNORM,
                                       DXGI_FORMAT_R16G16_UINT,
                                       DXGI_FORMAT_R16G16_SNORM,
                                       DXGI_FORMAT_R16G16_SINT,
                                       DXGI_FORMAT_R32_FLOAT,
                                       DXGI_FORMAT_R32_UINT,
                                       DXGI_FORMAT_R32_SINT,
                                       DXGI_FORMAT_R10G10B10A2_UNORM,
                                       DXGI_FORMAT_R10G10B10A2_UINT,
                                       DXGI_FORMAT_R11G11B10_FLOAT,
                                       DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                                       DXGI_FORMAT_B8G8R8A8_UNORM,
                                       DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
                                       DXGI_FORMAT_B8G8R8X8_UNORM,
                                       DXGI_FORMAT_B8G8R8X8_UNORM_SRGB};
static const DXGI_FORMAT k_cast_8[] = {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_UNORM,
                                       DXGI_FORMAT_R16G16B16A16_UINT,  DXGI_FORMAT_R16G16B16A16_SNORM,
                                       DXGI_FORMAT_R16G16B16A16_SINT,  DXGI_FORMAT_R32G32_FLOAT,
                                       DXGI_FORMAT_R32G32_UINT,        DXGI_FORMAT_R32G32_SINT};
static const DXGI_FORMAT k_cast_16[] = {DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32B32A32_UINT,
                                        DXGI_FORMAT_R32G32B32A32_SINT};

u32 format_cast_allow_list(u32 bytes, DXGI_FORMAT* out, u32 capacity) {
    struct List {
        u32 bytes;
        const DXGI_FORMAT* formats;
        u32 count;
    };
    static const List k_lists[] = {{1, k_cast_1, (u32)ARRAY_COUNT(k_cast_1)},
                                   {2, k_cast_2, (u32)ARRAY_COUNT(k_cast_2)},
                                   {4, k_cast_4, (u32)ARRAY_COUNT(k_cast_4)},
                                   {8, k_cast_8, (u32)ARRAY_COUNT(k_cast_8)},
                                   {16, k_cast_16, (u32)ARRAY_COUNT(k_cast_16)}};
    static_assert(ARRAY_COUNT(k_cast_4) <= FORMAT_CAST_LIST_MAX,
                  "FORMAT_CAST_LIST_MAX holds the longest list");
    for (u32 l = 0; l < ARRAY_COUNT(k_lists); l++) {
        if (k_lists[l].bytes != bytes)
            continue;
        u32 n = k_lists[l].count < capacity ? k_lists[l].count : capacity;
        for (u32 i = 0; i < n; i++)
            out[i] = k_lists[l].formats[i];
        return n;
    }
    return 0;
}
