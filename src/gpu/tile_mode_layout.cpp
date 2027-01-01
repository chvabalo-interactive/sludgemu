#include "gpu/tile_mode_layout.h"

#include <d3d12.h>
#include <stdlib.h>
#include <string.h>

#include "addrinterface.h"
#include "gpu/formats.h"

// addrlib chip identification: the last desktop chips with tile modes, whose colour compression the Xbox
// One X shares.
#define ADDR_ENGINE_BEFORE_GFX9 0x0A
#define ADDR_FAMILY_VI          0x82
#define ADDR_REVISION_POLARIS10 0x50

// The GPUs' address configurations, matched against the console's layouts: 256-byte pipe interleave, 2 KiB
// rows, up to 16 banks.
#define BANKS          16u
#define SPLIT_SAMPLES  2u         // samples of a multisampled colour tile kept together
#define GB_ADDR_CONFIG (1u << 28) // log2 pipes in bits 0-2, row size in bits 28-29

// GB_MACROTILE_MODE register values: log2 bank height and macro tile aspect, log2 banks, log2 bank width.
static constexpr u32 macro_tile_register(u32 bank_height, u32 aspect, u32 banks, u32 bank_width = 0) {
    return bank_width | bank_height << 2 | aspect << 4 | (banks - 1) << 6;
}

struct TileModeGpu {
    AddrPipeCfg pipe_config;
    u32 pipes;
    u32 macro_tile_modes[16]; // by the bytes of a tile, from 64 on; the second half is for reserved resources
};

static const TileModeGpu k_xbox_one_x = {
    ADDR_PIPECFG_P8_32x32_16x16,
    8,
    {
        macro_tile_register(2, 2, 4),
        macro_tile_register(2, 1, 4),
        macro_tile_register(1, 1, 4),
        macro_tile_register(1, 1, 4),
        macro_tile_register(0, 1, 4),
        macro_tile_register(0, 1, 3),
        macro_tile_register(0, 1, 3),
        macro_tile_register(0, 1, 3),
        macro_tile_register(3, 2, 4),
        macro_tile_register(2, 2, 4),
        macro_tile_register(1, 1, 4),
        macro_tile_register(0, 1, 4),
        macro_tile_register(0, 0, 3),
        macro_tile_register(0, 0, 2),
        macro_tile_register(0, 0, 2),
        macro_tile_register(0, 0, 2),
    },
};
static const TileModeGpu k_xbox_one = {
    ADDR_PIPECFG_P4_16x16,
    4,
    {
        macro_tile_register(2, 2, 3),
        macro_tile_register(1, 1, 3),
        macro_tile_register(0, 1, 3),
        macro_tile_register(0, 1, 3),
        macro_tile_register(0, 1, 3),
        macro_tile_register(0, 1, 3),
        macro_tile_register(0, 1, 3),
        macro_tile_register(0, 1, 3),
        macro_tile_register(3, 2, 4, 1),
        macro_tile_register(2, 2, 4, 1),
        macro_tile_register(2, 2, 4),
        macro_tile_register(1, 2, 4),
        macro_tile_register(0, 1, 4),
        macro_tile_register(0, 1, 3),
        macro_tile_register(0, 1, 3),
        macro_tile_register(0, 1, 3),
    },
};
static const TileModeGpu* g_gpu;

// GB_TILE_MODE register values: how a tile mode arranges tiles (array mode), the order of texels in a
// tile (micro mode), and the bytes (depth, 64 << split) or samples (colour, 1 << split) of a tile kept
// together.
#define ARRAY_LINEAR   1u
#define ARRAY_1D       2u
#define ARRAY_2D       4u
#define ARRAY_RESERVED 5u
#define MICRO_DISPLAY  0u
#define MICRO_THIN     1u
#define MICRO_DEPTH    2u

static u32 tile_mode_register(u32 array, u32 micro, u32 split) {
    u32 split_shift = micro == MICRO_DEPTH ? 11 : 25;
    return array << 2 | (u32)(g_gpu->pipe_config - 1) << 6 | micro << 22 | split << split_shift;
}

static ADDR_HANDLE g_tile_addrlib = nullptr;

static u32 log2_ceil(u32 v) {
    u32 n = 0;
    while ((1u << n) < v)
        n++;
    return n;
}

static VOID* ADDR_API addrlib_alloc(const ADDR_ALLOCSYSMEM_INPUT* in) {
    return malloc(in->sizeInBytes);
}

static ADDR_E_RETURNCODE ADDR_API addrlib_free(const ADDR_FREESYSMEM_INPUT* in) {
    free(in->pVirtAddr);
    return ADDR_OK;
}

// shortcut: the display, thick, extra thick and pipe-rotated modes are missing, which the runtime never
// picks; add them when a title asks for one.
static bool mode_supported(u32 mode) {
    const u32 modes =
        1u << TILE_MODE_DEPTH_SPLIT_64 | 1u << TILE_MODE_DEPTH_SPLIT_128 | 1u << TILE_MODE_DEPTH_SPLIT_256 |
        1u << TILE_MODE_DEPTH_SPLIT_512 | 1u << TILE_MODE_DEPTH_WHOLE | 1u << TILE_MODE_DEPTH_1D |
        1u << TILE_MODE_RESERVED_DEPTH | 1u << TILE_MODE_LINEAR | 1u << TILE_MODE_THIN_1D |
        1u << TILE_MODE_THIN_2D | 1u << TILE_MODE_RESERVED_THIN_1D | 1u << TILE_MODE_RESERVED_THIN_2D;
    return mode < TILE_MODE_COUNT && (modes >> mode & 1);
}

bool tile_mode_color_metadata(const ConsoleTextureDesc& d, u32 mips, u32 mode) {
    return mips == 1 && d.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && !tile_mode_reserved(mode);
}

bool tile_mode_reserved(u32 mode) {
    return mode == TILE_MODE_RESERVED_DEPTH || mode == TILE_MODE_RESERVED_THIN_1D ||
           mode == TILE_MODE_RESERVED_THIN_2D;
}

bool tile_mode_layout_init(bool one_x) {
    const TileModeGpu* gpu = one_x ? &k_xbox_one_x : &k_xbox_one;
    if (g_gpu == gpu)
        return true;
    if (g_tile_addrlib)
        AddrDestroy(g_tile_addrlib);
    g_gpu = gpu;
    u32 modes[TILE_MODE_COUNT];
    for (u32& m : modes)
        m = tile_mode_register(ARRAY_LINEAR, MICRO_DISPLAY, 0);
    for (u32 split = 0; split < 4; split++)
        modes[TILE_MODE_DEPTH_SPLIT_64 + split] = tile_mode_register(ARRAY_2D, MICRO_DEPTH, split);
    modes[TILE_MODE_DEPTH_WHOLE] = tile_mode_register(ARRAY_2D, MICRO_DEPTH, 5);
    modes[TILE_MODE_DEPTH_1D] = tile_mode_register(ARRAY_1D, MICRO_DEPTH, 0);
    modes[TILE_MODE_RESERVED_DEPTH] = tile_mode_register(ARRAY_RESERVED, MICRO_DEPTH, 5);
    modes[TILE_MODE_THIN_1D] = tile_mode_register(ARRAY_1D, MICRO_THIN, 0);
    modes[TILE_MODE_THIN_2D] = tile_mode_register(ARRAY_2D, MICRO_THIN, 1);
    modes[TILE_MODE_RESERVED_THIN_1D] = tile_mode_register(ARRAY_RESERVED, MICRO_THIN, 3);
    modes[TILE_MODE_RESERVED_THIN_2D] = tile_mode_register(ARRAY_RESERVED, MICRO_THIN, 3);

    ADDR_CREATE_INPUT in = {};
    ADDR_CREATE_OUTPUT out = {};
    in.size = sizeof(in);
    out.size = sizeof(out);
    in.chipEngine = ADDR_ENGINE_BEFORE_GFX9;
    in.chipFamily = ADDR_FAMILY_VI;
    in.chipRevision = ADDR_REVISION_POLARIS10;
    in.callbacks.allocSysMem = addrlib_alloc;
    in.callbacks.freeSysMem = addrlib_free;
    in.createFlags.useTileIndex = 1;
    in.regValue.gbAddrConfig = GB_ADDR_CONFIG | log2_ceil(gpu->pipes);
    in.regValue.noOfBanks = 2; // 16
    in.regValue.pTileConfig = modes;
    in.regValue.noOfEntries = TILE_MODE_COUNT;
    in.regValue.pMacroTileConfig = gpu->macro_tile_modes;
    in.regValue.noOfMacroEntries = ARRAY_COUNT(gpu->macro_tile_modes);
    if (AddrCreate(&in, &out) != ADDR_OK)
        return false;
    g_tile_addrlib = out.hLib;
    return true;
}

u32 tile_mode_suggest(const ConsoleTextureDesc& d) {
    bool reserved = d.layout == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    if (d.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
        if (reserved)
            return TILE_MODE_RESERVED_DEPTH;
        if (d.flags & CONSOLE_RESOURCE_FLAG_FORCE_TEXTURE_COMPATIBILITY)
            return TILE_MODE_DEPTH_WHOLE;
        return d.sample_count >= 8   ? TILE_MODE_DEPTH_SPLIT_256
               : d.sample_count >= 2 ? TILE_MODE_DEPTH_SPLIT_128
                                     : TILE_MODE_DEPTH_SPLIT_64;
    }
    if (d.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D)
        return TILE_MODE_LINEAR;
    if (d.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
        return reserved ? TILE_MODE_RESERVED_THIN_2D : TILE_MODE_THIN_2D;
    return reserved ? TILE_MODE_RESERVED_THIN_1D : TILE_MODE_THIN_1D;
}

static u32 at_least_1(u32 v) {
    return v ? v : 1;
}

static u32 next_pow2(u32 v) {
    return 1u << log2_ceil(v);
}

static u64 align_up(u64 v, u64 alignment) {
    return (v + alignment - 1) & ~(alignment - 1);
}

// The surface of one mip, in elements, and the banks and tiles of its tile mode. `base_pitch` is mip 0's
// (ignored for it).
static bool mip_surface(const ConsoleTextureDesc& d, const FormatInfo& info, u32 mode, u32 bpe, u32 mips,
                        u32 mip, u32 base_pitch, ADDR_COMPUTE_SURFACE_INFO_OUTPUT* out, ADDR_TILEINFO* tile) {
    bool volume = d.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    bool depth = (d.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
    ADDR_COMPUTE_SURFACE_INFO_INPUT in = {};
    in.size = sizeof(in);
    in.tileIndex = (INT_32)mode;
    in.bpp = bpe * 8;
    in.numSamples = d.sample_count ? d.sample_count : 1;
    in.numFrags = in.numSamples;
    // Mip chains are laid out from sizes padded to powers of two.
    u32 width = at_least_1((u32)(d.width >> mip)), height = at_least_1(d.height >> mip);
    u32 slices = volume ? at_least_1(d.depth_or_array_size >> mip) : d.depth_or_array_size;
    if (mips > 1) {
        width = next_pow2(width);
        height = next_pow2(height);
        slices = next_pow2(slices);
    }
    in.width = (width + info.block_width - 1) / info.block_width;
    in.height = (height + info.block_height - 1) / info.block_height;
    in.numSlices = slices;
    in.numMipLevels = mips;
    in.mipLevel = mip;
    in.basePitch = base_pitch;
    in.flags.color = !depth;
    in.flags.depth = depth;
    // The top mip of a chain is padded to line up with its stencil, everything else on its own.
    in.flags.noStencil = mips == 1 || mip > 0 || info.kind != FORMAT_KIND_DEPTH_STENCIL;
    in.flags.texture = 1;
    in.flags.volume = volume;
    in.flags.prt = tile_mode_reserved(mode);
    *out = {};
    *tile = {};
    out->size = sizeof(*out);
    out->pTileInfo = tile;
    return AddrComputeSurfaceInfo(g_tile_addrlib, &in, out) == ADDR_OK && mode_supported((u32)out->tileIndex);
}

static bool macro_tiled(u32 mode) {
    return mode != TILE_MODE_LINEAR && mode != TILE_MODE_DEPTH_1D && mode != TILE_MODE_THIN_1D;
}

// Array and depth slices of macro tiled surfaces start in different banks: the address bits a slice's
// bank rotation can change, and how much it adds from one slice to the next.
static u32 bank_rotation_mask(const ADDR_TILEINFO& t) {
    return (t.banks - 1) * g_gpu->pipes * 256;
}

static u32 bank_rotation_step(const ADDR_TILEINFO& t) {
    return (t.banks / 2 - 1) * g_gpu->pipes * 256;
}

// The bank of a tile in bank-sized units: x's bits against y's in reverse, y's top one counting twice.
static u32 tile_bank(const ADDR_TILEINFO& t, u32 x, u32 y) {
    u32 bits = log2_ceil(t.banks), bank = x & (t.banks - 1);
    for (u32 i = 0; i < bits; i++)
        bank ^= (y >> (bits - 1 - i) & 1) << i;
    if (bits > 2)
        bank ^= (y >> (bits - 1) & 1) << 1;
    return bank;
}

// One image plane, mip by mip.
static bool image_plane(const ConsoleTextureDesc& d, const FormatInfo& info, u32 mode, u32 bpe, u32 mips,
                        ConsolePlaneUsage usage, ConsolePlaneLayout* p) {
    bool volume = d.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    p->usage = usage;
    p->bytes_per_element = bpe;
    u32 base_pitch = 0;
    for (u32 m = 0; m < mips; m++) {
        ADDR_COMPUTE_SURFACE_INFO_OUTPUT out;
        ADDR_TILEINFO tile;
        if (!mip_surface(d, info, mode, bpe, mips, m, base_pitch, &out, &tile))
            return false;
        if (m == 0) {
            base_pitch = out.pitch;
            p->base_alignment = out.baseAlign;
        }
        ConsoleMipLayout& ml = p->mips[m];
        u32 width_pixels = at_least_1((u32)(d.width >> m)), height_pixels = at_least_1(d.height >> m);
        ml.sample_count = d.sample_count ? d.sample_count : 1;
        ml.slice_2d_size = (u64)out.pitch * out.height * bpe * ml.sample_count;
        ml.padded_depth_or_array_size = out.depth;
        ml.size = ml.slice_2d_size * (volume ? out.depth : 1);
        ml.offset = align_up(p->size, out.baseAlign);
        p->size = ml.offset + ml.slice_2d_size * out.depth;
        ml.pitch_pixels = out.pitch * info.block_width;
        ml.pitch_bytes = out.pitch * bpe;
        ml.alignment = out.baseAlign;
        ml.padded_width = out.pitch;
        ml.padded_height = out.height;
        ml.width = (width_pixels + info.block_width - 1) / info.block_width;
        ml.height = (height_pixels + info.block_height - 1) / info.block_height;
        ml.width_pixels = width_pixels;
        ml.height_pixels = height_pixels;
        ml.depth_or_array_size = volume ? at_least_1(d.depth_or_array_size >> m) : d.depth_or_array_size;
        ml.swizzle_mode = (u32)out.tileIndex;
        // A reserved resource's mips too small for pages of their own are packed.
        if (tile_mode_reserved(mode) && !tile_mode_reserved(ml.swizzle_mode))
            p->tail_mip_count++;
        else
            p->standard_mip_count++;
        if (macro_tiled(ml.swizzle_mode) && !tile_mode_reserved(ml.swizzle_mode)) {
            ml.bank_rotation_address_mask = bank_rotation_mask(tile);
            ml.bank_rotation_bytes_per_slice = bank_rotation_step(tile);
        }
        ml.slice_depth = 1;
    }
    return true;
}

static void metadata_plane(ConsolePlaneUsage usage, u64 size, u64 alignment, ConsolePlaneLayout* p) {
    p->usage = usage;
    p->size = size;
    p->base_alignment = alignment;
    p->mips[0].size = size;
    p->mips[0].alignment = (u32)alignment;
}

// FMask: which fragment each sample of a multisampled render target uses.
static bool fmask_plane(const ConsoleTextureDesc& d, const ConsoleMipLayout& image, ConsolePlaneLayout* p) {
    ADDR_COMPUTE_FMASK_INFO_INPUT in = {};
    ADDR_COMPUTE_FMASK_INFO_OUTPUT out = {};
    ADDR_TILEINFO tile = {};
    in.size = sizeof(in);
    out.size = sizeof(out);
    out.pTileInfo = &tile;
    in.tileMode = ADDR_TM_2D_TILED_THIN1;
    in.tileIndex = TILE_MODE_THIN_2D;
    in.pitch = image.width;
    in.height = image.height;
    in.numSlices = d.depth_or_array_size;
    in.numSamples = d.sample_count;
    in.numFrags = d.sample_count;
    if (AddrComputeFmaskInfo(g_tile_addrlib, &in, &out) != ADDR_OK)
        return false;
    metadata_plane(CONSOLE_PLANE_FRAGMENT_MASK, out.fmaskBytes, out.baseAlign, p);
    p->bytes_per_element = d.sample_count == 8 ? 4 : 1;
    ConsoleMipLayout& m = p->mips[0];
    m.slice_2d_size = out.fmaskBytes / d.depth_or_array_size;
    m.pitch_pixels = m.padded_width = out.pitch;
    m.pitch_bytes = out.pitch * p->bytes_per_element;
    m.padded_height = out.height;
    m.padded_depth_or_array_size = m.depth_or_array_size = d.depth_or_array_size;
    m.width = m.width_pixels = image.width;
    m.height = m.height_pixels = image.height;
    m.sample_count = 1;
    m.swizzle_mode = TILE_MODE_THIN_2D;
    m.bank_rotation_address_mask = bank_rotation_mask(tile);
    m.bank_rotation_bytes_per_slice = bank_rotation_step(tile);
    m.slice_depth = 1;
    return true;
}

// CMask: fast clear state of a render target, 4 bits for each 8x8 tile, each slice padded to whole cache
// lines.
static void cmask_plane(const ConsoleTextureDesc& d, const ConsoleMipLayout& image, ConsolePlaneLayout* p) {
    u64 slice_size = align_up(image.padded_width, 1024) * align_up(image.padded_height, 512) / 128;
    metadata_plane(CONSOLE_PLANE_COLOR_MASK, slice_size * d.depth_or_array_size, g_gpu->pipes * 256, p);
}

// DCC: delta colour compression keys, a byte for every 256 of the image's samples that share a tile split,
// each slice padded to a quarter of the image's banks.
static void dcc_plane(const ConsoleTextureDesc& d, const ConsolePlaneLayout& image, const ADDR_TILEINFO& tile,
                      ConsolePlaneLayout* p) {
    const ConsoleMipLayout& color = image.mips[0];
    u64 sample_size = color.slice_2d_size / color.sample_count;
    u32 samples = color.sample_count < SPLIT_SAMPLES ? color.sample_count : SPLIT_SAMPLES;
    u32 banks_size = tile.banks * g_gpu->pipes * 256;
    u64 slice_size = align_up(sample_size * samples / 256, banks_size * tile.bankHeight / 4);
    metadata_plane(CONSOLE_PLANE_DCC, slice_size * d.depth_or_array_size,
                   banks_size > image.base_alignment ? banks_size : image.base_alignment, p);
    p->bytes_per_element = 1;
    ConsoleMipLayout& m = p->mips[0];
    m.slice_2d_size = slice_size;
    m.swizzle_mode = color.swizzle_mode;
    m.bank_rotation_address_mask = color.bank_rotation_address_mask;
    m.bank_rotation_bytes_per_slice = color.bank_rotation_bytes_per_slice;
}

// HTile: depth compression metadata, 4 bytes for each 8x8 tile. A single slice of up to 2 Mi pixels is
// packed closer than others. For shaders to read it, it fills all the memory's banks.
static void htile_plane(const ConsoleTextureDesc& d, const ConsoleMipLayout& depth, ConsolePlaneLayout* p) {
    bool shader_readable = (d.flags & CONSOLE_RESOURCE_FLAG_FORCE_TEXTURE_COMPATIBILITY) != 0;
    u64 alignment = shader_readable ? BANKS * g_gpu->pipes * 256 : g_gpu->pipes * 256;
    u64 slices = d.depth_or_array_size;
    bool packed = slices == 1 && d.width * d.height <= 2048 * 1024;
    u64 height_step = packed ? 64 : 512;
    u64 pitch = align_up(depth.padded_width, packed ? 128 : 512);
    u64 height = align_up(depth.padded_height, height_step);
    while (shader_readable && pitch * height * slices / 16 % alignment)
        height += height_step;
    metadata_plane(CONSOLE_PLANE_HTILE, align_up(pitch * height * slices / 16, KiB(16)), alignment, p);
}

static void place_plane(ConsoleTextureLayout* out, const ConsolePlaneLayout& plane) {
    ConsolePlaneLayout& p = out->planes[out->plane_count++];
    p = plane;
    p.base_offset = align_up(out->size, plane.base_alignment);
    out->size = p.base_offset + p.size;
    if (plane.base_alignment > out->base_alignment)
        out->base_alignment = plane.base_alignment;
}

bool tile_mode_texture_layout(const ConsoleTextureDesc& d, u32 mode, ConsoleTextureLayout* out) {
    FormatInfo info = format_info(d.format);
    if (!g_tile_addrlib || !mode_supported(mode) || info.kind == FORMAT_KIND_VIDEO)
        return false;
    u32 mips = out->mip_levels;
    // The tile arrangement of mip 0, which the metadata planes follow.
    ADDR_COMPUTE_SURFACE_INFO_OUTPUT surface;
    ADDR_TILEINFO tile;
    if (!mip_surface(d, info, mode, info.bytes_per_element, mips, 0, 0, &surface, &tile))
        return false;

    if (d.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
        // HTile first, then depth, then stencil. Mipped depth buffers get no HTile.
        bool stencil_planes = info.kind == FORMAT_KIND_DEPTH_STENCIL;
        ConsolePlaneUsage usage = stencil_planes || mips == 1 ? CONSOLE_PLANE_DEPTH : CONSOLE_PLANE_DEFAULT;
        ConsolePlaneLayout depth = {}, stencil = {}, htile = {};
        if (!image_plane(d, info, mode, info.bytes_per_element, mips, usage, &depth))
            return false;
        if (mips == 1 && !tile_mode_reserved(mode) &&
            !(d.flags & CONSOLE_RESOURCE_FLAG_DENY_DEPTH_STENCIL_HTILE)) {
            htile_plane(d, depth.mips[0], &htile);
            place_plane(out, htile);
        }
        place_plane(out, depth);
        if (stencil_planes) {
            if (!image_plane(d, info, mode, 1, mips, CONSOLE_PLANE_STENCIL, &stencil))
                return false;
            place_plane(out, stencil);
        }
        return true;
    }

    ConsolePlaneLayout image = {};
    if (!image_plane(d, info, mode, info.bytes_per_element, mips, CONSOLE_PLANE_DEFAULT, &image))
        return false;
    place_plane(out, image);

    // Compression metadata of render targets: FMask with multisampling, CMask unless DCC takes its place, DCC
    // where the title allows it.
    if (!(d.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
        (d.flags & CONSOLE_RESOURCE_FLAG_DENY_COLOR_COMPRESSION_DATA) || !tile_mode_color_metadata(d, mips, mode))
        return true;
    bool msaa = d.sample_count > 1;
    bool dcc = (d.flags & CONSOLE_RESOURCE_FLAG_ALLOW_DCC) != 0;
    if (msaa) {
        ConsolePlaneLayout fmask = {};
        if (!fmask_plane(d, image.mips[0], &fmask))
            return false;
        place_plane(out, fmask);
    }
    if (msaa || !dcc) {
        ConsolePlaneLayout cmask = {};
        cmask_plane(d, image.mips[0], &cmask);
        place_plane(out, cmask);
    }
    if (dcc) {
        ConsolePlaneLayout keys = {};
        dcc_plane(d, image, tile, &keys);
        place_plane(out, keys);
    }
    return true;
}

u64 tile_mode_texel_offset(const ConsoleTextureDesc& d, const ConsoleTextureLayout& layout, u32 plane,
                           u32 mip, u32 x, u32 y, u32 z_or_slice, u32 sample, u32* bit_position) {
    const ConsolePlaneLayout& p = layout.planes[plane];
    const ConsoleMipLayout& m = p.mips[mip];
    if (!p.bytes_per_element || !m.padded_width)
        return ~0ull; // metadata planes have no texels
    ADDR_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT in = {};
    ADDR_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT out = {};
    in.size = sizeof(in);
    out.size = sizeof(out);
    in.x = x;
    in.y = y;
    in.slice = z_or_slice;
    in.sample = sample;
    in.bpp = p.bytes_per_element * 8;
    in.pitch = m.padded_width;
    in.height = m.padded_height;
    in.numSlices = m.padded_depth_or_array_size;
    in.numSamples = m.sample_count;
    in.numFrags = m.sample_count;
    in.tileIndex = (INT_32)m.swizzle_mode;
    if (AddrComputeSurfaceAddrFromCoord(g_tile_addrlib, &in, &out) != ADDR_OK)
        return ~0ull;
    // addrlib doesn't rotate the banks of reserved resources, the "2D" modes do: from slice to slice, and
    // from macro tile to macro tile by the bits of the bank equation that lie outside of one.
    if (m.swizzle_mode == TILE_MODE_RESERVED_DEPTH || m.swizzle_mode == TILE_MODE_RESERVED_THIN_2D) {
        if (m.sample_count > 1)
            return ~0ull; // shortcut: samples and pipes rotate too, add that when a title places them itself
        ADDR_COMPUTE_SURFACE_INFO_OUTPUT surface;
        ADDR_TILEINFO tile;
        if (!mip_surface(d, format_info(d.format), m.swizzle_mode, p.bytes_per_element, 1, 0, 0, &surface,
                         &tile))
            return ~0ull;
        u32 tile_width = 8 * tile.bankWidth * g_gpu->pipes, tile_height = 8 * tile.bankHeight;
        u32 macro_width = tile_width * tile.macroAspectRatio;
        u32 macro_height = tile_height * tile.banks / tile.macroAspectRatio;
        u32 bank = tile_bank(tile, x / tile_width, y / tile_height) ^
                   tile_bank(tile, x % macro_width / tile_width, y % macro_height / tile_height);
        out.addr ^= bank * g_gpu->pipes * 256 ^ (z_or_slice * bank_rotation_step(tile) & bank_rotation_mask(tile));
    }
    if (bit_position)
        *bit_position = out.bitPosition;
    return p.base_offset + m.offset + out.addr;
}

bool tile_mode_addressing(const ConsoleTextureDesc& d, const ConsoleTextureLayout& layout, u32 plane, u32 mip,
                          u32 slice, ConsoleSubresourceAddressing* out) {
    const ConsolePlaneLayout& p = layout.planes[plane];
    const ConsoleMipLayout& m = p.mips[mip];
    bool volume = d.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    u32 bpe = p.bytes_per_element;
    out->base = console_subresource_start(p, mip, volume ? 0 : slice);
    if (m.swizzle_mode == TILE_MODE_LINEAR) {
        out->linear = true;
        out->pitch = m.pitch_bytes;
        out->slice_pitch = (u32)m.slice_2d_size;
        return true;
    }
    // Blocks are 8x8 element tiles, or macro tiles: as many of those as there are pipes and banks.
    u32 block_width = 8, block_height = 8;
    if (macro_tiled(m.swizzle_mode)) {
        ADDR_COMPUTE_SURFACE_INFO_OUTPUT surface;
        ADDR_TILEINFO tile;
        if (!mip_surface(d, format_info(d.format), m.swizzle_mode, bpe, 1, 0, 0, &surface, &tile))
            return false;
        if (tile.tileSplitBytes < 64 * bpe)
            return false; // tiles split over several macro tiles
        block_width *= tile.bankWidth * g_gpu->pipes * tile.macroAspectRatio;
        block_height *= tile.bankHeight * tile.banks / tile.macroAspectRatio;
        if (m.swizzle_mode != TILE_MODE_RESERVED_THIN_1D)
            out->slice_rotation = bank_rotation_step(tile) | bank_rotation_mask(tile) << 16;
    }
    out->block_shift[0] = (u8)log2_ceil(block_width);
    out->block_shift[1] = (u8)log2_ceil(block_height);
    out->block_bytes_shift = (u8)log2_ceil(block_width * block_height * bpe);
    out->row_blocks = m.padded_width / block_width;
    out->slice_stride = volume ? m.slice_2d_size : 0;
    // The pattern of every coordinate bit the mip has, measured by placing elements with only it set.
    u32 element_shift = log2_ceil(bpe);
    for (u32 k = 0; k < 2; k++) {
        u32 size = k ? m.padded_height : m.padded_width;
        for (u32 bit = 0; bit < 14 && (1u << bit) < size; bit++) {
            u32 x = k ? 0 : 1u << bit, y = k ? 1u << bit : 0;
            u64 at = tile_mode_texel_offset(d, layout, plane, mip, x, y, 0, 0, nullptr);
            u64 own = p.base_offset + m.offset +
                      ((u64)(y / block_height * out->row_blocks + x / block_width) << out->block_bytes_shift);
            if (at == ~0ull || at < own || (at - own) >> out->block_bytes_shift ||
                (at - own) >> element_shift > 0xFFFF)
                return false;
            (k ? out->bits_y : out->bits_x)[bit] = (u16)((at - own) >> element_shift);
        }
    }
    if (!volume) { // an array slice's rotation is the same for all of it
        u32 step = out->slice_rotation & 0xFFFF, mask = out->slice_rotation >> 16;
        out->block_xor = (slice * step & mask) >> element_shift;
        out->slice_rotation = 0;
    }
    return true;
}

bool tile_mode_copy(const ConsoleSubresourceAddressing& a, u8* texture, u8* linear, u64 row_pitch,
                    u64 slice_pitch, bool into_texture) {
    // Where an element is in its row doesn't depend on the row: its block's offset and its pattern.
    struct Column {
        u32 block, in_block;
    };
    Column* columns = (Column*)malloc(a.width * sizeof(Column));
    if (!columns)
        return false;
    ConsoleSubresourceAddressing row = a;
    row.base = 0;
    row.block_xor = 0;
    u32 block_mask = a.linear ? 0 : (1u << a.block_bytes_shift) - 1;
    for (u32 x = 0; x < a.width; x++) {
        u32 at = (u32)console_subresource_offset(row, x, 0, 0);
        columns[x] = {at & ~block_mask, at & block_mask};
    }
    for (u32 z = 0; z < a.depth; z++) {
        for (u32 y = 0; y < a.height; y++) {
            u64 start = console_subresource_offset(a, 0, y, z) - a.base;
            u8* blocks = texture + a.base + (start & ~(u64)block_mask);
            u32 in_block = (u32)start & block_mask;
            u8* line = linear + z * slice_pitch + y * row_pitch;
            for (u32 x = 0; x < a.width; x++) {
                u8* element = blocks + columns[x].block + (columns[x].in_block ^ in_block);
                if (into_texture)
                    memcpy(element, line + (usize)x * a.bytes_per_element, a.bytes_per_element);
                else
                    memcpy(line + (usize)x * a.bytes_per_element, element, a.bytes_per_element);
            }
        }
    }
    free(columns);
    return true;
}
