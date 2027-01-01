// Texture addressing for shaders (console_subresource_addressing) against the layout library's own
// addressing, across formats, swizzle modes, sizes, mips, array slices and volumes.

#include <windows.h>
#include <d3d12.h>
#include <stdio.h>

#include <vector>

#include "addrinterface.h"
#include "gpu/console_layout.h"
#include "gpu/tile_mode_layout.h"
#include "test.h"

static u32 g_compared = 0;

// Every element of small subresources, a spread of elements of large ones.
static void check_texture(const ConsoleTextureDesc& d) {
    ConsoleTextureLayout layout;
    if (!console_texture_layout(d, &layout)) {
        printf("FAIL layout: format %d %llux%ux%u layout 0x%x\n", d.format, d.width, d.height,
               d.depth_or_array_size, d.layout);
        g_failures++;
        return;
    }
    bool volume = d.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    u32 slices = volume ? 1 : d.depth_or_array_size;
    for (u32 slice = 0; slice < slices; slice++) {
        for (u32 mip = 0; mip < layout.mip_levels; mip++) {
            ConsoleSubresourceAddressing a;
            if (!console_subresource_addressing(d, layout, 0, mip, slice, &a, true)) {
                printf("FAIL addressing: format %d %llux%ux%u layout 0x%x mip %u slice %u\n", d.format,
                       d.width, d.height, d.depth_or_array_size, d.layout, mip, slice);
                g_failures++;
                continue;
            }
            // Every element lies in the subresource's extent, and the extent in the texture.
            u64 extent_start, extent_end;
            console_subresource_extent(a, &extent_start, &extent_end);
            if (extent_end > layout.size || extent_start >= extent_end) {
                printf("FAIL extent: format %d %llux%ux%u layout 0x%x mip %u slice %u: 0x%llx-0x%llx of "
                       "0x%llx\n",
                       d.format, d.width, d.height, d.depth_or_array_size, d.layout, mip, slice, extent_start,
                       extent_end, layout.size);
                g_failures++;
            }
            u64 elements = (u64)a.width * a.height * a.depth;
            u64 step = elements <= 8192 ? 1 : elements / 4096;
            for (u64 e = 0; e < elements; e += step) {
                u32 x = (u32)(e % a.width), y = (u32)(e / a.width % a.height),
                    z = (u32)(e / a.width / a.height);
                u64 expect = console_texel_offset(d, layout, 0, mip, x, y, volume ? z : slice, 0, nullptr);
                u64 got = console_subresource_offset(a, x, y, z);
                g_compared++;
                if (got < extent_start || got + a.bytes_per_element > extent_end) {
                    printf("FAIL extent: format %d %llux%ux%u layout 0x%x mip %u slice %u (%u,%u,%u): 0x%llx "
                           "outside 0x%llx-0x%llx\n",
                           d.format, d.width, d.height, d.depth_or_array_size, d.layout, mip, slice, x, y, z,
                           got, extent_start, extent_end);
                    g_failures++;
                    return;
                }
                if (expect != got) {
                    printf(
                        "FAIL offset: format %d %llux%ux%u layout 0x%x mip %u slice %u (%u,%u,%u): 0x%llx, "
                        "expected 0x%llx\n",
                        d.format, d.width, d.height, d.depth_or_array_size, d.layout, mip, slice, x, y, z,
                        got, expect);
                    g_failures++;
                    return;
                }
            }
        }
    }
}

// A placement layout names the swizzle mode the texture's own flags picked, so a description made from
// it with other flags and a format of the same element size lays the memory out the same.
// Descriptions come from the title: more mips than a texture can have are refused, not written.
static void test_mip_limit() {
    ConsoleTextureDesc d = {};
    d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.width = d.height = 2048;
    d.depth_or_array_size = d.sample_count = 1;
    d.format = DXGI_FORMAT_A8_UNORM;
    d.mip_levels = 12;
    ConsoleTextureLayout layout;
    CHECK(console_texture_layout(d, &layout));
    d.mip_levels = 0xF801;
    CHECK(!console_texture_layout(d, &layout));
}

static void test_placement_layout() {
    ConsoleTextureDesc target = {};
    target.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    target.width = 2560;
    target.height = 1440;
    target.depth_or_array_size = 1;
    target.mip_levels = 1;
    target.format = DXGI_FORMAT_R32_UINT;
    target.sample_count = 1;
    target.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    target.flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    u32 placement = console_placement_layout(target);
    CHECK(placement == (CONSOLE_LAYOUT_SWIZZLE | ADDR_SW_64KB_R_X));

    ConsoleTextureDesc view = target;
    view.format = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    view.flags = D3D12_RESOURCE_FLAG_NONE;
    CHECK(console_swizzle_mode(view) == ADDR_SW_4KB_S); // without the layout: another swizzle mode
    view.layout = placement;
    CHECK(console_swizzle_mode(view) == console_swizzle_mode(target));
    ConsoleTextureLayout a, b;
    CHECK(console_texture_layout(target, &a) && console_texture_layout(view, &b));
    // The image planes match (the render target alone has compression metadata planes after its image).
    CHECK(a.planes[0].size == b.planes[0].size && a.planes[0].mips[0].offset == b.planes[0].mips[0].offset &&
          a.planes[0].mips[0].swizzle_mode == b.planes[0].mips[0].swizzle_mode);

    // Sampled textures get their own default; set layouts and row-major ones are kept as they are.
    CHECK(console_placement_layout(view) == placement);
    ConsoleTextureDesc sampled = view;
    sampled.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    CHECK(console_placement_layout(sampled) == (CONSOLE_LAYOUT_SWIZZLE | ADDR_SW_4KB_S));
    sampled.layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    CHECK(console_placement_layout(sampled) == D3D12_TEXTURE_LAYOUT_ROW_MAJOR);
    sampled.layout = 0x3000u | CONSOLE_LAYOUT_SWIZZLE | ADDR_SW_64KB_S_X;
    CHECK(console_placement_layout(sampled) == sampled.layout);

    // 1D textures left to the runtime are linear; formats without a swizzle mode keep their layout.
    ConsoleTextureDesc line = sampled;
    line.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    line.height = 1;
    line.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    CHECK(console_placement_layout(line) == (CONSOLE_LAYOUT_SWIZZLE | ADDR_SW_LINEAR));
    ConsoleTextureDesc unknown = sampled;
    unknown.format = DXGI_FORMAT_UNKNOWN;
    unknown.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    CHECK(console_placement_layout(unknown) == D3D12_TEXTURE_LAYOUT_UNKNOWN);
}

// Tile mode layouts against the console library's own answers: sizes, planes, and where a texel lands. The
// addressing shaders and copies use then has to agree with the texel offsets everywhere.
static void test_tile_modes() {
    const u32 D1 = D3D12_RESOURCE_DIMENSION_TEXTURE1D, D2 = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
              D3 = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    struct Expected {
        ConsoleTextureDesc desc;
        u64 size, alignment;
        u32 planes, plane;
        u32 at[5]; // mip, x, y, z or slice, sample
        u64 offset;
    };
    auto check = [](const Expected& e) {
        ConsoleTextureLayout l;
        CHECK(console_texture_layout(e.desc, &l));
        CHECK(l.size == e.size && l.base_alignment == e.alignment && l.plane_count == e.planes);
        CHECK(console_texel_offset(e.desc, l, e.plane, e.at[0], e.at[1], e.at[2], e.at[3], e.at[4],
                                   nullptr) == e.offset);
    };
    // The first Xbox One's.
    const Expected expected_first[] = {
        {{D2, 1024, 512, 1, 8, DXGI_FORMAT_BC1_UNORM, 1, 0x10d, 0},
         0x55a00,
         0x100,
         1,
         0,
         {1, 100, 50, 0, 0},
         0x4d8c0},
        {{D2, 1920, 1080, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0x10e, 0x1},
         0x7fe000,
         0x2000,
         2,
         0,
         {0, 1234, 567, 0, 0},
         0x423db8},
        {{D2, 1920, 1080, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, 4, 0x10e, 0x1},
         0x41c4000,
         0x8000,
         3,
         0,
         {0, 1500, 900, 0, 3},
         0x3adee80},
    };
    CHECK(console_layout_init(CONSOLE_ONE_X, true));
    for (const Expected& e : expected_first)
        check(e);

    const Expected expected[] = {
        {{D2, 512, 512, 1, 10, DXGI_FORMAT_BC1_UNORM, 1, 0x10d, 0},
         0x2b400,
         0x100,
         1,
         0,
         {1, 37, 21, 0, 0},
         0x22998},
        {{D2, 300, 200, 6, 0, DXGI_FORMAT_BC7_UNORM, 1, 0, 0},
         0x15e000,
         0x100,
         1,
         0,
         {2, 9, 5, 4, 0},
         0x148630},
        {{D1, 777, 1, 3, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0, 0},
         0x2700,
         0x100,
         1,
         0,
         {0, 500, 0, 2, 0},
         0x21d0},
        {{D3, 100, 60, 33, 3, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 0, 0},
         0x448000,
         0x100,
         1,
         0,
         {1, 45, 29, 11, 0},
         0x42fb98},
        {{D3, 128, 128, 32, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 0x10e, 0},
         0x800000,
         0x20000,
         1,
         0,
         {0, 99, 101, 21, 0},
         0x571870},
        {{D2, 1920, 1080, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0, 0x1},
         0x876000,
         0x10000,
         2,
         0,
         {0, 1234, 567, 0, 0},
         0x457db8},
        {{D2, 1920, 1080, 2, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 0, 0x400001},
         0x21e8000,
         0x20000,
         2,
         0,
         {0, 1234, 567, 1, 0},
         0x198c570},
        {{D2, 1920, 1080, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 4, 0, 0x1},
         0x2406000,
         0x20000,
         3,
         0,
         {0, 1234, 567, 0, 3},
         0x198b5b8},
        {{D2, 1024, 512, 3, 0, DXGI_FORMAT_R8_UNORM, 1, 0x111, 0},
         0x2abc00,
         0x10000,
         1,
         0,
         {1, 400, 200, 2, 0},
         0x252240},
        {{D2, 1000, 700, 5, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 0x110, 0},
         0x3700000,
         0x10000,
         1,
         0,
         {0, 900, 600, 3, 0},
         0x2ae7300},
        {{D2, 1920, 1080, 1, 1, DXGI_FORMAT_D32_FLOAT, 1, 0, 0x2},
         0x928000,
         0x8000,
         2,
         1,
         {0, 1234, 567, 0, 0},
         0x5ccdb8},
        {{D2, 1920, 1080, 1, 1, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 1, 0, 0x2},
         0xb68000,
         0x8000,
         3,
         2,
         {0, 1234, 567, 0, 0},
         0xa4ddae},
        {{D2, 2560, 1440, 1, 1, DXGI_FORMAT_D16_UNORM, 1, 0, 0x800002},
         0x7d0000,
         0x10000,
         2,
         1,
         {0, 1234, 567, 0, 0},
         0x36dd5c},
        {{D2, 2048, 2048, 4, 1, DXGI_FORMAT_D32_FLOAT, 1, 0x2, 0x2},
         0x4000000,
         0x10000,
         1,
         0,
         {0, 1234, 567, 3, 0},
         0x34955b8},
    };
    CHECK(console_layout_init(CONSOLE_ONE_X));
    for (const Expected& e : expected)
        check(e);

    const DXGI_FORMAT formats[] = {DXGI_FORMAT_R8_UNORM,           DXGI_FORMAT_R8G8_UNORM,
                                   DXGI_FORMAT_R8G8B8A8_UNORM,     DXGI_FORMAT_R16G16B16A16_FLOAT,
                                   DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_BC1_UNORM};
    const u32 modes[] = {TILE_MODE_LINEAR, TILE_MODE_THIN_1D, TILE_MODE_THIN_2D, TILE_MODE_RESERVED_THIN_1D,
                         TILE_MODE_RESERVED_THIN_2D};
    const u32 sizes[][3] = {{1, 1, 1}, {64, 64, 1}, {300, 200, 5}, {1024, 512, 3}};
    for (DXGI_FORMAT format : formats) {
        for (u32 mode : modes) {
            for (const auto& size : sizes) {
                ConsoleTextureDesc d = {
                    D2, size[0], size[1], size[2], 0, format, 1, CONSOLE_LAYOUT_SWIZZLE | mode, 0};
                check_texture(d);
                d.dimension = D3;
                if (!tile_mode_reserved(mode))
                    check_texture(d);
            }
        }
    }

    // A copy into a texture puts every element where the texel offsets say, and one out of it gets them back.
    ConsoleTextureDesc d = {
        D3, 300, 70, 9, 1, DXGI_FORMAT_R32_UINT, 1, CONSOLE_LAYOUT_SWIZZLE | TILE_MODE_THIN_2D, 0};
    ConsoleTextureLayout l;
    CHECK(console_texture_layout(d, &l));
    std::vector<u8> texture(l.size);
    std::vector<u32> linear(300 * 70 * 9), back(linear.size());
    for (u32 i = 0; i < linear.size(); i++)
        linear[i] = i;
    CHECK(console_copy_subresource(d, l, 0, 0, 0, texture.data(), linear.data(), 1200, 84000, true));
    CHECK(console_copy_subresource(d, l, 0, 0, 0, texture.data(), back.data(), 1200, 84000, false));
    CHECK(back == linear);
    bool placed = true;
    for (u32 i = 0; i < linear.size(); i++) {
        u64 at = console_texel_offset(d, l, 0, 0, i % 300, i / 300 % 70, i / 21000, 0, nullptr);
        placed &= *(const u32*)&texture[at] == i;
    }
    CHECK(placed);
    CHECK(console_layout_init(CONSOLE_SERIES_X));
}

void test_layout_addressing() {
    const u32 dcc = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | CONSOLE_RESOURCE_FLAG_ALLOW_DCC;
    ConsoleTextureDesc rt = {D3D12_RESOURCE_DIMENSION_TEXTURE2D, 128, 128, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM,
                             1, CONSOLE_LAYOUT_SWIZZLE | TILE_MODE_THIN_2D, dcc};
    CHECK(console_layout_init(CONSOLE_ONE_X));
    CHECK(console_discard_zeroes(rt));
    rt.layout = CONSOLE_LAYOUT_SWIZZLE | TILE_MODE_RESERVED_THIN_2D;
    CHECK(!console_discard_zeroes(rt));
    rt.layout = 0;
    rt.mip_levels = 0; // full chain
    CHECK(!console_discard_zeroes(rt));
    rt.mip_levels = 1;
    rt.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    rt.depth_or_array_size = 8;
    CHECK(!console_discard_zeroes(rt));
    if (!console_layout_init(CONSOLE_SERIES_X)) {
        printf("FAIL console_layout_init\
");
        g_failures++;
        return;
    }
    CHECK(console_discard_zeroes(rt));
    rt.flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    CHECK(!console_discard_zeroes(rt));
    rt.flags = CONSOLE_RESOURCE_FLAG_ALLOW_DCC;
    CHECK(!console_discard_zeroes(rt));
    rt.flags = dcc | CONSOLE_RESOURCE_FLAG_DENY_COLOR_COMPRESSION_DATA;
    CHECK(!console_discard_zeroes(rt));
    test_mip_limit();
    test_placement_layout();
    const DXGI_FORMAT formats[] = {DXGI_FORMAT_R8_UNORM,           DXGI_FORMAT_R8G8_UNORM,
                                   DXGI_FORMAT_R8G8B8A8_UNORM,     DXGI_FORMAT_R16G16B16A16_FLOAT,
                                   DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_BC1_UNORM,
                                   DXGI_FORMAT_BC3_UNORM,          DXGI_FORMAT_BC7_UNORM};
    const u32 modes[] = {ADDR_SW_LINEAR,   ADDR_SW_4KB_S,    ADDR_SW_4KB_S_X, ADDR_SW_64KB_S,
                         ADDR_SW_64KB_S_X, ADDR_SW_64KB_R_X, ADDR_SW_64KB_D_X};
    const u32 sizes[][2] = {{1, 1}, {7, 5}, {64, 64}, {300, 200}, {1024, 512}, {4096, 4096}};
    for (DXGI_FORMAT format : formats) {
        for (u32 mode : modes) {
            for (u32 si = 0; si < ARRAY_COUNT(sizes); si++) {
                for (u32 arrays = 1; arrays <= 3; arrays += 2) {
                    ConsoleTextureDesc d = {};
                    d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                    d.width = sizes[si][0];
                    d.height = sizes[si][1];
                    d.depth_or_array_size = arrays;
                    d.mip_levels = 0;
                    d.format = format;
                    d.sample_count = 1;
                    d.layout = CONSOLE_LAYOUT_SWIZZLE | mode;
                    if (mode == ADDR_SW_64KB_R_X)
                        d.flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
                    bool compressed =
                        format >= DXGI_FORMAT_BC1_TYPELESS && format <= DXGI_FORMAT_BC7_UNORM_SRGB;
                    if (compressed && d.flags) // block compressed formats can't be render targets
                        continue;
                    check_texture(d);
                }
            }
        }
    }
    // Volumes: thick and thin swizzles. (The layout library has no addressing for 64 KiB display
    // swizzled volumes of 8 and 16-byte elements, so there is nothing to compare those with.)
    const u32 volume_modes[] = {ADDR_SW_LINEAR, ADDR_SW_4KB_S, ADDR_SW_64KB_S, ADDR_SW_64KB_S_X};
    const u32 volume_sizes[][3] = {{8, 8, 8}, {64, 32, 16}, {33, 17, 9}};
    for (DXGI_FORMAT format : formats) {
        for (u32 mode : volume_modes) {
            for (u32 si = 0; si < ARRAY_COUNT(volume_sizes); si++) {
                ConsoleTextureDesc d = {};
                d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
                d.width = volume_sizes[si][0];
                d.height = volume_sizes[si][1];
                d.depth_or_array_size = volume_sizes[si][2];
                d.format = format;
                d.sample_count = 1;
                d.layout = CONSOLE_LAYOUT_SWIZZLE | mode;
                check_texture(d);
            }
        }
    }
    // Layout cache: repeated lookups return bit-identical layouts, and switching console models
    // increments console_layout_generation() and invalidates cached entries.
    {
        ConsoleTextureDesc cd = {};
        cd.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        cd.width = 1024;
        cd.height = 1024;
        cd.depth_or_array_size = 1;
        cd.mip_levels = 9;
        cd.format = DXGI_FORMAT_BC7_UNORM;
        cd.sample_count = 1;
        cd.layout = CONSOLE_LAYOUT_SWIZZLE | ADDR_SW_64KB_S_X;
        u32 gen_x = console_layout_generation();
        ConsoleTextureLayout lx1 = {}, lx2 = {};
        CHECK(console_texture_layout(cd, &lx1));
        CHECK(console_texture_layout(cd, &lx2));
        CHECK(memcmp(&lx1, &lx2, sizeof(ConsoleTextureLayout)) == 0);

        CHECK(console_layout_init(CONSOLE_SERIES_S));
        u32 gen_s = console_layout_generation();
        CHECK(gen_s != gen_x);
        ConsoleTextureLayout ls1 = {}, ls2 = {};
        CHECK(console_texture_layout(cd, &ls1));
        CHECK(console_texture_layout(cd, &ls2));
        CHECK(memcmp(&ls1, &ls2, sizeof(ConsoleTextureLayout)) == 0);

        CHECK(console_layout_init(CONSOLE_SERIES_X));
        CHECK(console_layout_generation() != gen_s);
        ConsoleTextureLayout lx3 = {};
        CHECK(console_texture_layout(cd, &lx3));
        CHECK(memcmp(&lx1, &lx3, sizeof(ConsoleTextureLayout)) == 0);
    }

    test_tile_modes();

    printf("texture addressing: %u elements compared\n", g_compared);
}
