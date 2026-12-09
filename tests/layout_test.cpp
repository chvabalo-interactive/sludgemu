// Texture addressing for shaders (console_subresource_addressing) against the layout library's own
// addressing, across formats, swizzle modes, sizes, mips, array slices and volumes.

#include <windows.h>
#include <d3d12.h>
#include <stdio.h>

#include "addrinterface.h"
#include "gpu/console_layout.h"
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

void test_layout_addressing() {
    if (!console_layout_init(CONSOLE_SERIES_X)) {
        printf("FAIL console_layout_init\
");
        g_failures++;
        return;
    }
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

    printf("texture addressing: %u elements compared\n", g_compared);
}
