#pragma once

#include "gpu/console_layout.h"

// Texture layouts of the Xbox Ones' GPUs: tile modes instead of swizzle modes
// (ConsoleMipLayout::swizzle_mode holds one). Every mip is a surface of its own, largest first, with all its
// array slices or depth slices one after another, and small mips fall back to a simpler tile mode.
// gpu/console_layout calls these when it is set up for an Xbox One; everything else goes through it.

enum ConsoleTileMode : u32 {
    TILE_MODE_DEPTH_SPLIT_64 = 0, // depth, by the bytes of a tile kept together
    TILE_MODE_DEPTH_SPLIT_128 = 1,
    TILE_MODE_DEPTH_SPLIT_256 = 2,
    TILE_MODE_DEPTH_SPLIT_512 = 3,
    TILE_MODE_DEPTH_WHOLE = 4, // shaders can read it compressed
    TILE_MODE_DEPTH_1D = 5,
    TILE_MODE_RESERVED_DEPTH = 7, // 64 KiB macro tiles, for reserved resources (as are 16 and 17)
    TILE_MODE_LINEAR = 8,
    TILE_MODE_THIN_1D = 13,
    TILE_MODE_THIN_2D = 14,
    TILE_MODE_RESERVED_THIN_1D = 16,
    TILE_MODE_RESERVED_THIN_2D = 17,
    TILE_MODE_COUNT = 32,
};

bool tile_mode_layout_init(bool one_x); // or as all models before the X

// Whether a tile mode is one of reserved resources.
bool tile_mode_reserved(u32 mode);

// Whether the dimensions and tile mode admit render-target compression metadata.
bool tile_mode_color_metadata(const ConsoleTextureDesc& d, u32 mips, u32 mode);

// The tile mode the console runtime picks for a texture.
u32 tile_mode_suggest(const ConsoleTextureDesc& desc);

// console_texture_layout, console_texel_offset and console_subresource_addressing (without the check).
bool tile_mode_texture_layout(const ConsoleTextureDesc& desc, u32 mode, ConsoleTextureLayout* out);
u64 tile_mode_texel_offset(const ConsoleTextureDesc& desc, const ConsoleTextureLayout& layout, u32 plane,
                           u32 mip, u32 x, u32 y, u32 z_or_slice, u32 sample, u32* bit_position);
bool tile_mode_addressing(const ConsoleTextureDesc& desc, const ConsoleTextureLayout& layout, u32 plane,
                          u32 mip, u32 slice, ConsoleSubresourceAddressing* out);

// console_copy_subresource, of the subresource `a` addresses.
bool tile_mode_copy(const ConsoleSubresourceAddressing& a, u8* texture, u8* linear, u64 row_pitch,
                    u64 slice_pitch, bool into_texture);
