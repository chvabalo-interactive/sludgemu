// Descriptor shadow records (see descriptor_shadow.h).

#include "hle/d3d12/descriptor_shadow.h"

#include <string.h>

#include "common/log.h"
#include "gpu/console_layout.h"
#include "gpu/formats.h"
#include "gpu/image_formats.h"

void shadow_buffer_descriptor(u64 base, u32 stride, u32 records, u32 out[4]) {
    out[0] = (u32)base;
    out[1] = ((u32)(base >> 32) & 0xFFFFu) | (stride & 0x3FFFu) << 16;
    out[2] = records;
    out[3] = (u32)NATIVE_CBV_FORMAT_BITS;
}

RawViewFit raw_view_range(u64 offset, u64 bytes, u64* first_dword, u32* dword_count) {
    static_assert(SHADER_RAW_VIEW_BIAS_MASK + 1 == D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT,
                  "translated programs add the bias of the alignment desktop raw views need");
    if (offset & 3)
        return RAW_VIEW_UNALIGNED;
    u64 start = offset & ~(u64)SHADER_RAW_VIEW_BIAS_MASK;
    u64 dwords = (ALIGN_UP(offset + bytes, 4) - start) / 4;
    const u64 most = 1ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    *first_dword = start / 4;
    *dword_count = (u32)(dwords < most ? dwords : most);
    return dwords <= most ? RAW_VIEW_FITS : RAW_VIEW_CUT;
}

BufferViewPlan buffer_view_plan(ShadowViewKind made, bool typed, bool typed_uav_load) {
    BufferViewPlan plan;
    plan.gpu_writes = made == SHADOW_VIEW_UAV;
    plan.kind = SHADOW_VIEW_UAV;
    // An unordered access view of a format the device can't load from still takes typed stores: the title
    // made it to write.
    plan.unreadable = typed && !typed_uav_load && !plan.gpu_writes;
    return plan;
}

u32 buffer_marker_plan_bits(const BufferViewPlan& plan) {
    return (u32)plan.kind << 8 | (plan.gpu_writes ? 0u : DESCRIPTOR_MARKER_READ_ONLY);
}

BufferViewPlan buffer_marker_plan(u32 type_word) {
    BufferViewPlan plan;
    plan.kind = (ShadowViewKind)((type_word >> 8) & 0xFF);
    plan.gpu_writes = !(type_word & DESCRIPTOR_MARKER_READ_ONLY);
    plan.unreadable = false; // the view record keeps what was made of it
    return plan;
}

// --- image descriptors -------------------------------------------------------------------------------
//
// RDNA 2 image descriptor layout, by dword:
//   0      base address bits 8-39 (textures are 256-byte aligned)
//   1      base address bits 40-47 (0-7), minimum LOD in 4.8 fixed point (8-19), image format (20-28),
//          width - 1 bits 0-1 (30-31)
//   2      width - 1 bits 2-15 (0-13), height - 1 (14-29), resource level, set (31)
//   3      component selects x/y/z/w (3 bits each, 0-11), base level (12-15), last level (16-19),
//          swizzle mode (20-24), border color swizzle (25-27), type (28-31)
//   4      depth - 1 for 3D, else the last array slice (0-15), first array slice (16-31)
//   5      array pitch (0-3: 1 for a 3D view of some of its slices), mip count - 1 (4-7), ...
//   6, 7   counters and compression metadata
// Multisampled images keep log2 of the sample count where others have mip levels.

// Border color swizzles: where the border color's alpha and colors go, given the component selects.
enum : u32 {
    BORDER_XYZW = 0,
    BORDER_XWYZ = 1,
    BORDER_WZYX = 2,
    BORDER_WXYZ = 3,
    BORDER_ZYXW = 4,
    BORDER_YXWZ = 5,
};

// What a view picks out of its texture.
struct ImageView {
    DXGI_FORMAT format; // UNKNOWN: the texture's
    u32 type;
    u32 first_mip;
    u32 mips;         // UINT32_MAX: to the last
    u32 first_slice;  // array slices (cube faces); 3D: slices of a range
    u32 slices;       // UINT32_MAX: to the last
    bool slice_range; // a 3D view of some of its slices (unordered access views)
    f32 min_lod;
    u32 mapping; // D3D12 component mapping
};

static u32 log2_floor(u64 v) {
    u32 n = 0;
    while (v > 1) {
        v >>= 1;
        n++;
    }
    return n;
}

// How many mips or slices of `total` a view sees from `first`: UINT32_MAX runs to the last one, and a
// view sees one at least (also where `first` is past the end, which only invalid views ask for).
static u32 viewed_count(u32 count, u32 first, u32 total) {
    if (count == UINT32_MAX)
        count = first < total ? total - first : 1;
    return count ? count : 1;
}

// Mip levels of a texture: the description's, or the full chain.
static u32 texture_mips(const D3D12_RESOURCE_DESC1& r) {
    if (r.MipLevels)
        return r.MipLevels;
    u64 largest = r.Width > r.Height ? r.Width : r.Height;
    if (r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && r.DepthOrArraySize > largest)
        largest = r.DepthOrArraySize;
    return log2_floor(largest) + 1;
}

// The border color swizzle that goes with the selects: what matters is where alpha ends up (the
// predefined border colors have equal color channels).
static u32 border_swizzle(const u8 select[4]) {
    if (select[3] == IMAGE_SELECT_X)
        return select[2] == IMAGE_SELECT_Y ? BORDER_WZYX : BORDER_WXYZ;
    if (select[0] == IMAGE_SELECT_X)
        return select[1] == IMAGE_SELECT_Y ? BORDER_XYZW : BORDER_XWYZ;
    if (select[1] == IMAGE_SELECT_X)
        return BORDER_YXWZ;
    if (select[2] == IMAGE_SELECT_X)
        return BORDER_ZYXW;
    return BORDER_XYZW;
}

static u32 fixed_4_8(f32 lod) {
    if (!(lod > 0.0f)) // NaN too
        return 0;
    return lod >= 15.99609375f ? 0xFFFu : (u32)(lod * 256.0f);
}

static void image_descriptor(const D3D12_RESOURCE_DESC1& r, u64 address, const ImageView& v, u32 image_format,
                             u32 out[8]) {
    memset(out, 0, 8 * sizeof(u32));
    DXGI_FORMAT format = v.format != DXGI_FORMAT_UNKNOWN ? v.format : r.Format;
    ImageFormat f = format_image(format);
    if (image_format)
        f.format = image_format;
    else if (!f.format)
        LOG_W_ONCE("d3d12",
                   "no console image format for format %d: image descriptors of its views read as "
                   "null views where programs look at their bits",
                   format);

    // The view's channels, each taking the format channel the view's mapping picks (or a constant).
    u8 select[4];
    for (u32 c = 0; c < 4; c++) {
        u32 from = D3D12_DECODE_SHADER_4_COMPONENT_MAPPING(c, v.mapping);
        select[c] = from < 4 ? f.select[from]
                             : (u8)(from == D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1 ? IMAGE_SELECT_ONE
                                                                                         : IMAGE_SELECT_ZERO);
    }

    u32 texture_levels = texture_mips(r);
    u32 samples = r.SampleDesc.Count ? r.SampleDesc.Count : 1;
    bool multisampled = v.type == IMAGE_TYPE_2D_MSAA || v.type == IMAGE_TYPE_2D_MSAA_ARRAY;
    u32 base_level = 0, last_level = 0, max_mip = 0;
    if (multisampled) {
        last_level = max_mip = log2_floor(samples);
    } else {
        base_level = v.first_mip;
        last_level = v.first_mip + viewed_count(v.mips, v.first_mip, texture_levels) - 1;
        max_mip = texture_levels - 1;
    }

    bool volume = r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    // A volume's mips halve its depth too, down to one slice (depths have 16 bits).
    u32 layers = r.DepthOrArraySize;
    if (volume)
        layers = v.first_mip < 16 && layers >> v.first_mip ? layers >> v.first_mip : 1;
    u32 last_slice = v.first_slice + viewed_count(v.slices, v.first_slice, layers) - 1;
    // 3D views of the whole volume: its depth - 1; others: the slices viewed, the last one in the depth.
    bool whole_volume = v.type == IMAGE_TYPE_3D && !v.slice_range;
    u32 depth = whole_volume ? r.DepthOrArraySize - 1u : last_slice;
    u32 first_slice = whole_volume ? 0 : v.first_slice;

    ConsoleTextureDesc layout = {};
    layout.dimension = r.Dimension;
    layout.width = r.Width;
    layout.height = r.Height;
    layout.depth_or_array_size = r.DepthOrArraySize;
    layout.mip_levels = r.MipLevels;
    layout.format = r.Format;
    layout.sample_count = samples;
    layout.layout = r.Layout;
    layout.flags = r.Flags;

    u32 width = (u32)r.Width - 1;
    u32 height = r.Height ? r.Height - 1 : 0;
    u32 selects = (u32)select[0] | (u32)select[1] << 3 | (u32)select[2] << 6 | (u32)select[3] << 9;
    if (console_tile_modes()) {
        // Xbox One's: formats in two parts, the pitch, both ends of the slices, and the address of the image
        // plane, which metadata may precede. The bank arrangement of tile modes (dword 4, bits 27-31) is left
        // out: it only matters to the GPU.
        ConsoleTextureLayout planes;
        u32 pitch = 1;
        if (console_texture_layout(layout, &planes)) {
            u32 image = planes.planes[0].usage == CONSOLE_PLANE_HTILE ? 1 : 0;
            address += planes.planes[image].base_offset;
            pitch = planes.planes[image].mips[0].pitch_pixels;
        }
        bool target =
            (r.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) !=
            0;
        u32 hardware_format = image_format ? image_format : format_image_xbox_one(f.format);
        out[0] = (u32)(address >> 8);
        out[1] =
            ((u32)(address >> 40) & 0xFFu) | fixed_4_8(v.min_lod) << 8 | (hardware_format & 0x3FFu) << 20;
        out[2] = (width & 0x3FFFu) | (height & 0x3FFFu) << 14 | (target ? 0u : 4u) << 28;
        out[3] = selects | (base_level & 15u) << 12 | (last_level & 15u) << 16 |
                 (console_swizzle_mode(layout) & 0x1Fu) << 20 | (texture_levels > 1 ? 1u : 0u) << 25 |
                 1u << 27 | v.type << 28;
        out[4] = (depth & 0x1FFFu) | ((pitch - 1) & 0x3FFFu) << 13;
        out[5] = whole_volume ? 0 : (first_slice & 0x1FFFu) | (last_slice & 0x1FFFu) << 13;
        return;
    }
    out[0] = (u32)(address >> 8);
    out[1] = ((u32)(address >> 40) & 0xFFu) | fixed_4_8(v.min_lod) << 8 | (f.format & 0x1FFu) << 20 |
             (width & 3u) << 30;
    out[2] = ((width >> 2) & 0x3FFFu) | (height & 0xFFFFu) << 14 | 1u << 31;
    out[3] = selects | (base_level & 15u) << 12 | (last_level & 15u) << 16 |
             (console_swizzle_mode(layout) & 0x1Fu) << 20 | border_swizzle(select) << 25 | v.type << 28;
    out[4] = (depth & 0xFFFFu) | (first_slice & 0xFFFFu) << 16;
    out[5] = (v.slice_range ? 1u : 0u) | (max_mip & 15u) << 4;
}

void shadow_texture_srv(const D3D12_RESOURCE_DESC1& texture, u64 address,
                        const D3D12_SHADER_RESOURCE_VIEW_DESC& d, u32 image_format, u32 out[8]) {
    ImageView v = {d.Format, 0, 0, UINT32_MAX, 0, 1, false, 0.0f, d.Shader4ComponentMapping};
    switch (d.ViewDimension) {
    case D3D12_SRV_DIMENSION_TEXTURE1D:
        v.type = IMAGE_TYPE_1D;
        v.first_mip = d.Texture1D.MostDetailedMip;
        v.mips = d.Texture1D.MipLevels;
        v.min_lod = d.Texture1D.ResourceMinLODClamp;
        break;
    case D3D12_SRV_DIMENSION_TEXTURE1DARRAY:
        v.type = IMAGE_TYPE_1D_ARRAY;
        v.first_mip = d.Texture1DArray.MostDetailedMip;
        v.mips = d.Texture1DArray.MipLevels;
        v.first_slice = d.Texture1DArray.FirstArraySlice;
        v.slices = d.Texture1DArray.ArraySize;
        v.min_lod = d.Texture1DArray.ResourceMinLODClamp;
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2D:
        v.type = IMAGE_TYPE_2D;
        v.first_mip = d.Texture2D.MostDetailedMip;
        v.mips = d.Texture2D.MipLevels;
        v.min_lod = d.Texture2D.ResourceMinLODClamp;
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
        v.type = IMAGE_TYPE_2D_ARRAY;
        v.first_mip = d.Texture2DArray.MostDetailedMip;
        v.mips = d.Texture2DArray.MipLevels;
        v.first_slice = d.Texture2DArray.FirstArraySlice;
        v.slices = d.Texture2DArray.ArraySize;
        v.min_lod = d.Texture2DArray.ResourceMinLODClamp;
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2DMS:
        v.type = IMAGE_TYPE_2D_MSAA;
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY:
        v.type = IMAGE_TYPE_2D_MSAA_ARRAY;
        v.first_slice = d.Texture2DMSArray.FirstArraySlice;
        v.slices = d.Texture2DMSArray.ArraySize;
        break;
    case D3D12_SRV_DIMENSION_TEXTURE3D:
        v.type = IMAGE_TYPE_3D;
        v.first_mip = d.Texture3D.MostDetailedMip;
        v.mips = d.Texture3D.MipLevels;
        v.min_lod = d.Texture3D.ResourceMinLODClamp;
        break;
    case D3D12_SRV_DIMENSION_TEXTURECUBE:
        v.type = IMAGE_TYPE_CUBE;
        v.first_mip = d.TextureCube.MostDetailedMip;
        v.mips = d.TextureCube.MipLevels;
        v.slices = 6;
        v.min_lod = d.TextureCube.ResourceMinLODClamp;
        break;
    case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY:
        v.type = IMAGE_TYPE_CUBE;
        v.first_mip = d.TextureCubeArray.MostDetailedMip;
        v.mips = d.TextureCubeArray.MipLevels;
        v.first_slice = d.TextureCubeArray.First2DArrayFace;
        v.slices = 6 * d.TextureCubeArray.NumCubes;
        v.min_lod = d.TextureCubeArray.ResourceMinLODClamp;
        break;
    default:
        LOG_W_ONCE("d3d12", "no image descriptor for shader resource views of dimension %d", d.ViewDimension);
        memset(out, 0, 8 * sizeof(u32));
        return;
    }
    image_descriptor(texture, address, v, image_format, out);
}

void shadow_texture_uav(const D3D12_RESOURCE_DESC1& texture, u64 address,
                        const D3D12_UNORDERED_ACCESS_VIEW_DESC& d, u32 out[8]) {
    // Unordered access views see one mip, with the texture's own components.
    ImageView v = {d.Format, 0, 0, 1, 0, 1, false, 0.0f, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
    switch (d.ViewDimension) {
    case D3D12_UAV_DIMENSION_TEXTURE1D:
        v.type = IMAGE_TYPE_1D;
        v.first_mip = d.Texture1D.MipSlice;
        break;
    case D3D12_UAV_DIMENSION_TEXTURE1DARRAY:
        v.type = IMAGE_TYPE_1D_ARRAY;
        v.first_mip = d.Texture1DArray.MipSlice;
        v.first_slice = d.Texture1DArray.FirstArraySlice;
        v.slices = d.Texture1DArray.ArraySize;
        break;
    case D3D12_UAV_DIMENSION_TEXTURE2D:
        v.type = IMAGE_TYPE_2D;
        v.first_mip = d.Texture2D.MipSlice;
        break;
    case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
        v.type = IMAGE_TYPE_2D_ARRAY;
        v.first_mip = d.Texture2DArray.MipSlice;
        v.first_slice = d.Texture2DArray.FirstArraySlice;
        v.slices = d.Texture2DArray.ArraySize;
        break;
    case D3D12_UAV_DIMENSION_TEXTURE2DMS:
        v.type = IMAGE_TYPE_2D_MSAA;
        break;
    case D3D12_UAV_DIMENSION_TEXTURE2DMSARRAY:
        v.type = IMAGE_TYPE_2D_MSAA_ARRAY;
        v.first_slice = d.Texture2DMSArray.FirstArraySlice;
        v.slices = d.Texture2DMSArray.ArraySize;
        break;
    case D3D12_UAV_DIMENSION_TEXTURE3D:
        // The slices of the mip it names, whose depth programs take from the slice range.
        v.type = IMAGE_TYPE_3D;
        v.first_mip = d.Texture3D.MipSlice;
        v.first_slice = d.Texture3D.FirstWSlice;
        v.slices = d.Texture3D.WSize;
        v.slice_range = true;
        break;
    default:
        LOG_W_ONCE("d3d12", "no image descriptor for unordered access views of dimension %d",
                   d.ViewDimension);
        memset(out, 0, 8 * sizeof(u32));
        return;
    }
    image_descriptor(texture, address, v, 0, out);
}

// --- records -----------------------------------------------------------------------------------------
//
// A shadow record holds what the console GPU would read from the slot's memory, so that programs reading
// descriptor memory as values (translate.h) see the console bytes:
//   dwords 1-4  the slot's first 16 bytes: a buffer descriptor whole, an image descriptor's first half. Our
//               marker hides them in slots of views we made: there they are the view record's dwords 0-3,
//               zeros (a null view's) where the record is gone.
//   dwords 5-8  the slot's last 16 bytes, verbatim: titles keep their own data after a buffer descriptor
//               (16 bytes) and read it back. Only an image view's slot takes them from its view record (an
//               image descriptor fills the slot), zeros where the record is gone.
//   dword 0     the desktop view's kind (ShadowViewKind, bits 0-7), a raw view's bias (from
//               SHADER_SHADOW_BIAS_SHIFT, the base's low bits), SHADER_SHADOW_READ_ONLY, the desktop
//               view's element type and the R32 typed buffer UAV flag, all from the view's marker.
// The kind and bias: a constant buffer view the title wrote is a raw unordered access view, biased by its
// base; a slot of a view we made takes them from its marker; anything else (zeros, data, descriptors we
// don't decode) gets the null raw unordered access view the mirror writes there, unbiased.
// SHADER_SHADOW_READ_ONLY marks the buffer views whose memory the host registers for GPU reads only, as
// the view's desktop view was made: constant buffer views the title wrote (the mirror makes them reading),
// and our buffer views the title made to read (DESCRIPTOR_MARKER_READ_ONLY) while their record lives. A
// gone record leaves a null view, which nothing writes through.

ShadowElement desktop_view_element(DXGI_FORMAT format) {
    switch (format) {
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
    case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R8_UINT:
        return SHADOW_ELEMENT_UINT;
    case DXGI_FORMAT_R32G32B32A32_SINT:
    case DXGI_FORMAT_R32G32B32_SINT:
    case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32G32_SINT:
    case DXGI_FORMAT_R8G8B8A8_SINT:
    case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R8G8_SINT:
    case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_R8_SINT:
        return SHADOW_ELEMENT_SINT;
    default:
        return SHADOW_ELEMENT_FLOAT;
    }
}

u32 typed_buffer_marker_format(ShadowViewKind kind, DXGI_FORMAT format) {
    u32 bits = (u32)desktop_view_element(format) << DESCRIPTOR_MARKER_ELEMENT_SHIFT;
    if (kind == SHADOW_VIEW_UAV && (format == DXGI_FORMAT_R32_UINT || format == DXGI_FORMAT_R32_SINT))
        bits |= DESCRIPTOR_MARKER_BUFFER_R32;
    return bits;
}

void shadow_record(const u8* slot, const u32* view, u32 out[SHADER_SHADOW_RECORD_BYTES / 4]) {
    static_assert(SHADER_SHADOW_DESCRIPTOR_BYTES == 32 && SHADER_SHADOW_DATA_OFFSET == 4 &&
                  SHADER_SHADOW_KIND_OFFSET == 0 && SHADER_SHADOW_RECORD_BYTES == 36);
    u32* record = out + SHADER_SHADOW_DATA_OFFSET / 4;
    memcpy(record, slot, SHADER_SHADOW_DESCRIPTOR_BYTES);
    u64 q0, q1;
    memcpy(&q0, slot, 8);
    memcpy(&q1, slot + 8, 8);
    u32 type_word = (u32)(q0 >> 32);
    u32 kind = SHADOW_VIEW_UAV;
    u32 bias = 0;
    u32 read_only = 0;
    u32 element = SHADOW_ELEMENT_FLOAT;
    u32 buffer_r32 = 0;
    u32 hi1 = (u32)(q1 >> 32);
    if ((q0 >> 48) == NATIVE_CBV_STRIDE_BITS && hi1 == NATIVE_CBV_FORMAT_BITS) {
        bias = record[0] & SHADER_RAW_VIEW_BIAS_MASK;
        read_only = SHADER_SHADOW_READ_ONLY;
    } else if (u32 buf_kind = native_buffer_kind(q0, q1)) {
        record[3] = (u32)NATIVE_CBV_FORMAT_BITS;
        bias = record[0] & SHADER_RAW_VIEW_BIAS_MASK;
        if (buf_kind != NATIVE_BUF_KIND_UAV)
            read_only = SHADER_SHADOW_READ_ONLY;
    } else if ((u32)q0 == DESCRIPTOR_MARKER_MAGIC &&
               (type_word & 0xFF) == (u32)D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV &&
               (type_word & DESCRIPTOR_MARKER_RECORD)) {
        u32 hidden = (type_word & DESCRIPTOR_MARKER_IMAGE ? 8 : 4) * sizeof(u32);
        if (view)
            memcpy(record, view, hidden);
        else
            memset(record, 0, hidden);
        kind = (type_word >> 8) & 0xFF;
        if (view && (type_word & DESCRIPTOR_MARKER_RAW_VIEW))
            bias = record[0] & SHADER_RAW_VIEW_BIAS_MASK;
        if (view && !(type_word & DESCRIPTOR_MARKER_IMAGE) && (type_word & DESCRIPTOR_MARKER_READ_ONLY))
            read_only = SHADER_SHADOW_READ_ONLY;
        // A slot whose record is gone gets a null view, of a float format. (Raw views' markers carry 0.)
        if (view) {
            element = (type_word >> DESCRIPTOR_MARKER_ELEMENT_SHIFT) & SHADER_SHADOW_ELEMENT_MASK;
            if (kind == SHADOW_VIEW_UAV && !(type_word & (DESCRIPTOR_MARKER_IMAGE | DESCRIPTOR_MARKER_RAW_VIEW)) &&
                (type_word & DESCRIPTOR_MARKER_BUFFER_R32))
                buffer_r32 = SHADER_SHADOW_BUFFER_R32;
        }
    }
    out[SHADER_SHADOW_KIND_OFFSET / 4] = kind | bias << SHADER_SHADOW_BIAS_SHIFT | read_only |
                                           element << SHADER_SHADOW_ELEMENT_SHIFT | buffer_r32;
}
