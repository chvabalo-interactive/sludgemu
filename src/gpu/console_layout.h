#pragma once

#include <windows.h>
#include <dxgiformat.h>

#include "common/types.h"
#include "core/console_profile.h"

// Console GPU texture layouts.
//
// Console textures live in title memory in the GPU's own layout: RDNA2 swizzle modes, mip chains
// laid out smallest first, compression metadata planes next to the image. Titles size and place
// textures from these layouts, stream data into them, and read texels back, so they have to come
// out exactly as on console. They are computed with AMD's address library (addrlib), configured
// as the console GPU (the two Xbox Series models differ in memory pipes and packers; the Xbox One X
// has tile modes instead of swizzle modes, see gpu/tile_mode_layout.h).
//
// The layout structs below follow the Xbox Series layout library's ABI, so they can be handed to
// its titles as they are.

// Swizzle mode (Xbox One X: tile mode) as stored in a texture layout value: CONSOLE_LAYOUT_SWIZZLE | mode,
// with the bank rotation in bits 12-15.
#define CONSOLE_LAYOUT_SWIZZLE      0x100u
#define CONSOLE_LAYOUT_MODE_MASK    0x1Fu

// Console resource flags. DENY_COLOR_COMPRESSION_DATA: no fast-clear or multisample compression metadata
// (CMask, FMask) for a render target. ALLOW_DCC: the render target may use delta colour compression, a
// separate opt-in the deny flag isn't documented to turn off. FORCE_TEXTURE_COMPATIBILITY (Xbox One X):
// shaders read the depth buffer while it is compressed. DENY_DEPTH_STENCIL_HTILE: no metadata for a depth
// buffer.
#define CONSOLE_RESOURCE_FLAG_DENY_COLOR_COMPRESSION_DATA 0x100000u
#define CONSOLE_RESOURCE_FLAG_ALLOW_DCC                   0x400000u
#define CONSOLE_RESOURCE_FLAG_FORCE_TEXTURE_COMPATIBILITY 0x800000u
#define CONSOLE_RESOURCE_FLAG_DENY_DEPTH_STENCIL_HTILE    0x80000000u

// Whether a barrier that discards a texture of these flags leaves it reading zero: the console initializes
// its compression metadata, whose first value says every block holds zeros. Without metadata its texels stay
// what the memory held.
bool console_discard_zeroes(u32 flags);

enum ConsolePlaneUsage : u32 {
    CONSOLE_PLANE_UNUSED = 0,
    CONSOLE_PLANE_DEFAULT = 1,
    CONSOLE_PLANE_COLOR_MASK = 2,    // CMask: fast clear state per tile
    CONSOLE_PLANE_FRAGMENT_MASK = 3, // FMask: MSAA fragment indices
    CONSOLE_PLANE_HTILE = 4,         // depth compression metadata
    CONSOLE_PLANE_LUMA = 5,
    CONSOLE_PLANE_CHROMA = 6,
    CONSOLE_PLANE_DEPTH = 7,
    CONSOLE_PLANE_STENCIL = 8,
    CONSOLE_PLANE_DCC = 9, // delta color compression metadata
};

struct ConsoleMipLayout {
    u64 size;
    u64 offset; // from the start of the plane
    u64 slice_2d_size;
    u32 pitch_pixels;
    u32 pitch_bytes;
    u32 alignment;
    u32 padded_width; // in elements
    u32 padded_height;
    u32 padded_depth_or_array_size;
    u32 width; // in elements
    u32 height;
    u32 width_pixels;
    u32 height_pixels;
    u32 depth_or_array_size;
    u32 sample_count;
    u32 swizzle_mode;
    u64 bank_rotation_address_mask;
    u64 bank_rotation_bytes_per_slice;
    u32 slice_depth; // in elements
    u32 in_mip_tail;
    u32 tail_x : 11; // position inside the mip tail, in elements
    u32 tail_y : 11;
    u32 tail_z : 10;
};
static_assert(sizeof(ConsoleMipLayout) == 112, "console mip layout ABI");

#define CONSOLE_MAX_MIPS   15
#define CONSOLE_MAX_PLANES 4

struct ConsolePlaneLayout {
    ConsolePlaneUsage usage;
    u64 size;
    u64 slice_size; // one array slice: a whole mip chain; 0 when each mip holds its slices (tile modes)
    u64 base_offset;
    u64 base_alignment;
    u32 bytes_per_element;
    u32 standard_mip_count; // mips before the mip tail
    u32 tail_mip_count;
    ConsoleMipLayout mips[CONSOLE_MAX_MIPS];
};

struct ConsoleTextureLayout {
    u64 size;
    u64 base_alignment;
    u32 mip_levels;
    u32 plane_count;
    ConsolePlaneLayout planes[CONSOLE_MAX_PLANES];
    u32 dimension; // D3D12_RESOURCE_DIMENSION
};

// Where a mip of an array slice starts, from the start of the texture.
inline u64 console_subresource_start(const ConsolePlaneLayout& p, u32 mip, u32 slice) {
    return p.base_offset + p.mips[mip].offset +
           slice * (p.slice_size ? p.slice_size : p.mips[mip].slice_2d_size);
}

// What a layout is computed from (a D3D12 resource description).
struct ConsoleTextureDesc {
    u32 dimension; // D3D12_RESOURCE_DIMENSION
    u64 width;
    u32 height;
    u32 depth_or_array_size;
    u32 mip_levels; // 0 = full chain
    DXGI_FORMAT format;
    u32 sample_count;
    u32 layout; // D3D12_TEXTURE_LAYOUT, or a console swizzle mode (CONSOLE_LAYOUT_SWIZZLE | mode)
    u32 flags;  // D3D12 resource flags, console flags included
};

// Sets up layout computation for a console model. Call once, before any layout is computed.
// Titles of the Xbox One's first system layer have the first model's layouts on all of them: their textures
// come laid out for it.
bool console_layout_init(ConsoleModel model, bool first_system_layer = false);
// Monotonically incremented on each console_layout_init(); used to version layout-derived caches.
u32 console_layout_generation();

// The swizzle mode the console runtime picks for a texture (a CONSOLE_LAYOUT_SWIZZLE value), or 0.
u32 console_suggest_layout(const ConsoleTextureDesc& desc);

// The swizzle mode a texture is laid out in, as the hardware numbers them (addrlib's AddrSwizzleMode, or
// ConsoleTileMode): the description's own, linear for row-major layouts, else the console runtime's pick.
u32 console_swizzle_mode(const ConsoleTextureDesc& desc);

// Whether the console's GPU lays textures out in tile modes (Xbox One) rather than swizzle modes.
bool console_tile_modes();

// Whether a swizzle mode is the linear one, or a layout value names it.
bool console_mode_linear(u32 mode);
inline bool console_layout_linear(u32 layout) {
    return (layout & CONSOLE_LAYOUT_SWIZZLE) && console_mode_linear(layout & CONSOLE_LAYOUT_MODE_MASK);
}

// The layout value of the swizzle mode a texture is laid out in (CONSOLE_LAYOUT_SWIZZLE | mode, with the
// description's bank rotation): what the console runtime reports as a resource's placement layout, so
// that a description made from it lays the texture out the same whatever its flags. Row-major layouts
// stay row-major; descriptions without a swizzle mode for them keep their layout.
u32 console_placement_layout(const ConsoleTextureDesc& desc);

// Computes the layout of a texture. Fails for descriptions the console can't create.
bool console_texture_layout(const ConsoleTextureDesc& desc, ConsoleTextureLayout* out);

// Byte offset of a texel element from the start of the texture, or ~0 if out of range.
u64 console_texel_offset(const ConsoleTextureDesc& desc, const ConsoleTextureLayout& layout, u32 plane,
                         u32 mip, u32 x, u32 y, u32 z_or_slice, u32 sample, u32* bit_position);

// How the elements of one subresource (a mip of an array slice; a whole volume mip for 3D) of a plane
// are laid out in texture memory, in a form a GPU shader evaluates. Swizzled layouts (as the layout
// library computes them) put elements in blocks, row after row of blocks, volumes block slice after
// block slice; inside a block, an element's place is the XOR of a fixed address pattern for every set
// bit of its coordinates (all of them: higher bits pick pipes and banks), coordinates counted from the
// mip's place in the mip tail, the array slice's own bits XORed in as well. Patterns count in elements.
// Volumes in tile modes move to other banks from slice to slice, by slice_rotation: the bytes a slice adds in
// bits 0-15, the address bits they stay in in bits 16-31. Linear layouts are rows of `pitch` bytes.
//
//   x' = x + tail[0], y' = y + tail[1], z' = z + tail[2]
//   offset = base + (z >> block_shift[2]) * slice_stride
//          + ((y >> block_shift[1]) * row_blocks + (x >> block_shift[0])) << block_bytes_shift
//          + (((pattern(x') ^ pattern(y') ^ pattern(z') ^ block_xor) * bytes_per_element)
//             ^ ((z >> block_shift[2]) * (slice_rotation & 0xFFFF) & (slice_rotation >> 16)))
struct ConsoleSubresourceAddressing {
    u64 base;
    u32 bytes_per_element;
    u32 width, height, depth; // in elements
    bool linear;
    u32 pitch;       // linear: bytes per row
    u32 slice_pitch; // linear volumes: bytes per depth slice
    u8 block_shift[3];
    u8 block_bytes_shift;
    u32 row_blocks;                         // blocks per row
    u64 slice_stride;                       // volumes: bytes from one block slice to the next
    u32 block_xor;                          // the array slice's pattern
    u32 tail[3];                            // where the mip sits in its block
    u16 bits_x[14], bits_y[14], bits_z[12]; // the pattern of each coordinate bit
    u32 slice_rotation;
};

// The addressing of a subresource. Fails for layouts it doesn't describe (planes of other than 1, 2,
// 4, 8 or 16 bytes per element, multisampled textures) and, with `check`, logged, if a spread of
// elements doesn't come out where the layout puts them (checking costs layout computations; a kind
// of texture checked once needn't be again).
bool console_subresource_addressing(const ConsoleTextureDesc& desc, const ConsoleTextureLayout& layout,
                                    u32 plane, u32 mip, u32 slice, ConsoleSubresourceAddressing* out,
                                    bool check);

// Byte offset of element (x, y, z) of a subresource from the start of the texture.
u64 console_subresource_offset(const ConsoleSubresourceAddressing& a, u32 x, u32 y, u32 z);

// The bytes the elements of a subresource can occupy, [start, end) from the start of the texture: what a
// copy of its memory has to hold for the addressing to read from it (counted from `start`). Swizzled
// layouts are bounded by whole rows of blocks and every pattern bit the coordinates can set.
void console_subresource_extent(const ConsoleSubresourceAddressing& a, u64* start, u64* end);

// Copies one subresource (mip `mip` of array slice `slice`; a whole volume mip for 3D) of a plane
// between linear memory and texture memory in console layout.
bool console_copy_subresource(const ConsoleTextureDesc& desc, const ConsoleTextureLayout& layout, u32 plane,
                              u32 mip, u32 slice, void* texture, void* linear, u64 row_pitch, u64 slice_pitch,
                              bool into_texture);
