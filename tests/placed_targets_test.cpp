// Tests for views of placed memory over render target textures (hle/d3d12/placed_targets) and the format
// casting rules they use (gpu/formats).

#include "gpu/console_layout.h"
#include "gpu/formats.h"
#include "hle/d3d12/placed_targets.h"
#include "test.h"

static D3D12_RESOURCE_DESC1 texture_2d(u64 width, u32 height, u16 slices, u16 mips, DXGI_FORMAT format,
                                       D3D12_RESOURCE_FLAGS flags) {
    D3D12_RESOURCE_DESC1 d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = width;
    d.Height = height;
    d.DepthOrArraySize = slices;
    d.MipLevels = mips;
    d.Format = format;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = flags;
    return d;
}

// The view as titles describe it: the target's description without the write flags, in the swizzle
// mode the target was laid out in.
static D3D12_RESOURCE_DESC1 view_of(const D3D12_RESOURCE_DESC1& written) {
    D3D12_RESOURCE_DESC1 v = written;
    v.Flags = D3D12_RESOURCE_FLAG_NONE;
    v.Layout = (D3D12_TEXTURE_LAYOUT)(CONSOLE_LAYOUT_SWIZZLE | (placed_target_swizzle(written) & 0x1F));
    return v;
}

static PlacedTargetMatch match(const D3D12_RESOURCE_DESC1& written, const D3D12_RESOURCE_DESC1& view,
                               DXGI_FORMAT view_format) {
    return placed_target_match(written, view, view_format, nullptr, 0);
}

// The castable formats a device that loads every format gives `written` (count of them in `out`).
static u32 casts_of(const D3D12_RESOURCE_DESC1& written, DXGI_FORMAT* out) {
    u32 bytes = placed_target_cast_size(written);
    return bytes ? format_cast_allow_list(bytes, out, FORMAT_CAST_LIST_MAX) : 0;
}

static PlacedTargetMatch match_cast(const D3D12_RESOURCE_DESC1& written, const D3D12_RESOURCE_DESC1& view,
                                    DXGI_FORMAT view_format) {
    DXGI_FORMAT casts[FORMAT_CAST_LIST_MAX];
    u32 count = casts_of(written, casts);
    return placed_target_match(written, view, view_format, count ? casts : nullptr, count);
}

static bool listed(const DXGI_FORMAT* list, u32 count, DXGI_FORMAT f) {
    for (u32 i = 0; i < count; i++)
        if (list[i] == f)
            return true;
    return false;
}

static void test_cast_families() {
    CHECK(format_cast_family(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) == DXGI_FORMAT_R8G8B8A8_TYPELESS);
    CHECK(format_cast_family(DXGI_FORMAT_D32_FLOAT) == DXGI_FORMAT_R32_TYPELESS);
    CHECK(format_cast_family(DXGI_FORMAT_R32_UINT) == DXGI_FORMAT_R32_TYPELESS);
    CHECK(format_cast_family(DXGI_FORMAT_X24_TYPELESS_G8_UINT) == DXGI_FORMAT_R24G8_TYPELESS);
    CHECK(format_cast_family(DXGI_FORMAT_R16_TYPELESS) == DXGI_FORMAT_R16_TYPELESS);
    CHECK(format_cast_family(DXGI_FORMAT_R11G11B10_FLOAT) == DXGI_FORMAT_R11G11B10_FLOAT);
    CHECK(format_cast_family(DXGI_FORMAT_BC7_UNORM_SRGB) == DXGI_FORMAT_BC7_TYPELESS);

    const u32 rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    const u32 ds = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    // Fully typed textures: their own format only.
    CHECK(format_viewable_uncast(DXGI_FORMAT_R8G8B8A8_UNORM, rt, DXGI_FORMAT_UNKNOWN));
    CHECK(format_viewable_uncast(DXGI_FORMAT_R8G8B8A8_UNORM, rt, DXGI_FORMAT_R8G8B8A8_UNORM));
    CHECK(!format_viewable_uncast(DXGI_FORMAT_R8G8B8A8_UNORM, rt, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB));
    CHECK(!format_viewable_uncast(DXGI_FORMAT_R11G11B10_FLOAT, rt, DXGI_FORMAT_R32_UINT));
    // Typeless ones (depth textures are created typeless): their family.
    CHECK(format_viewable_uncast(DXGI_FORMAT_R8G8B8A8_TYPELESS, rt, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB));
    CHECK(format_viewable_uncast(DXGI_FORMAT_D32_FLOAT, ds, DXGI_FORMAT_D32_FLOAT));
    CHECK(format_viewable_uncast(DXGI_FORMAT_D32_FLOAT, ds, DXGI_FORMAT_R32_FLOAT));
    CHECK(format_viewable_uncast(DXGI_FORMAT_D32_FLOAT, ds, DXGI_FORMAT_R32_UINT));
    CHECK(!format_viewable_uncast(DXGI_FORMAT_D32_FLOAT, ds, DXGI_FORMAT_R16G16_UNORM));
    CHECK(format_viewable_uncast(DXGI_FORMAT_D24_UNORM_S8_UINT, ds, DXGI_FORMAT_R24_UNORM_X8_TYPELESS));
    CHECK(!format_viewable_uncast(DXGI_FORMAT_D16_UNORM, ds, DXGI_FORMAT_R16G16_UNORM));
    // Stand-ins: their own family only.
    CHECK(format_viewable_uncast(CONSOLE_FORMAT_D16_UNORM_S8_UINT, ds, CONSOLE_FORMAT_R16_UNORM_X8_TYPELESS));
    CHECK(!format_viewable_uncast(CONSOLE_FORMAT_D16_UNORM_S8_UINT, ds, DXGI_FORMAT_R16_UNORM));
    CHECK(format_viewable_uncast(CONSOLE_FORMAT_R10G10B10_7E3_A2_FLOAT, rt, CONSOLE_FORMAT_R10G10B10_7E3_A2_FLOAT));
    CHECK(!format_viewable_uncast(CONSOLE_FORMAT_R10G10B10_7E3_A2_FLOAT, rt, DXGI_FORMAT_R10G10B10A2_UNORM));
    CHECK(format_viewable_uncast(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, rt, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
}

static void test_colour_targets() {
    const D3D12_RESOURCE_FLAGS rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_RESOURCE_DESC1 w = texture_2d(1920, 1080, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, rt);
    D3D12_RESOURCE_DESC1 v = view_of(w);
    CHECK(match(w, v, DXGI_FORMAT_R8G8B8A8_UNORM) == PLACED_TARGET_SAME);
    CHECK(match(w, v, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME); // the view description's format
    CHECK(match(w, w, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME); // described with its flags
    CHECK(match(w, v, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) == PLACED_TARGET_OTHER_FORMAT);

    // A plain sampled description, whose layout rules pick another swizzle mode, or another bank rotation:
    // views of a written target show what was written all the same.
    D3D12_RESOURCE_DESC1 unswizzled = w;
    unswizzled.Flags = D3D12_RESOURCE_FLAG_NONE;
    CHECK(placed_target_swizzle(unswizzled) != placed_target_swizzle(w));
    CHECK(match(w, unswizzled, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);
    D3D12_RESOURCE_DESC1 rotated = v;
    rotated.Layout = (D3D12_TEXTURE_LAYOUT)((u32)v.Layout | 0x3000u);
    CHECK(match(w, rotated, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);

    D3D12_RESOURCE_DESC1 other = v;
    other.Width = 1280;
    CHECK(match(w, other, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_OTHER_SHAPE);
    other = v;
    other.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; // other element size
    CHECK(match(w, other, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_OTHER_SHAPE);
    other = v;
    other.Format = DXGI_FORMAT_R32_UINT; // same element size, another family
    CHECK(match(w, other, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_OTHER_FORMAT);

    // Mips: console layouts put the smallest first, so the count must be the same; 0 is the full chain.
    D3D12_RESOURCE_DESC1 wm = texture_2d(1024, 512, 1, 11, DXGI_FORMAT_R16G16B16A16_FLOAT, rt);
    D3D12_RESOURCE_DESC1 vm = view_of(wm);
    CHECK(match(wm, vm, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);
    vm.MipLevels = 0;
    CHECK(match(wm, vm, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);
    vm.MipLevels = 1;
    CHECK(match(wm, vm, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_OTHER_SHAPE);

    // Arrays: the first slices of a target are viewable; more than it has aren't.
    D3D12_RESOURCE_DESC1 wa = texture_2d(512, 512, 6, 1, DXGI_FORMAT_R8G8B8A8_UNORM, rt);
    D3D12_RESOURCE_DESC1 va = view_of(wa);
    va.DepthOrArraySize = 2;
    CHECK(match(wa, va, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);
    va.DepthOrArraySize = 7;
    CHECK(match(wa, va, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_OTHER_SHAPE);
    // Volumes: depth is inside every mip, so it must be the same.
    D3D12_RESOURCE_DESC1 w3 = wa;
    w3.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    w3.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    D3D12_RESOURCE_DESC1 v3 = view_of(w3);
    CHECK(match(w3, v3, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);
    v3.DepthOrArraySize = 2;
    CHECK(match(w3, v3, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_OTHER_SHAPE);

    // Multisampled: the sample count is part of the layout.
    D3D12_RESOURCE_DESC1 ws = w;
    ws.SampleDesc.Count = 4;
    D3D12_RESOURCE_DESC1 vs = view_of(ws);
    CHECK(match(ws, vs, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);
    vs.SampleDesc.Count = 1;
    CHECK(match(ws, vs, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_OTHER_SHAPE);

    D3D12_RESOURCE_DESC1 denied = w;
    denied.Flags = (D3D12_RESOURCE_FLAGS)(rt | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
    CHECK(match(denied, view_of(denied), DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_UNREADABLE);

    // Formats with stand-ins: their own family.
    D3D12_RESOURCE_DESC1 wf = texture_2d(256, 256, 1, 1, CONSOLE_FORMAT_R10G10B10_7E3_A2_FLOAT, rt);
    D3D12_RESOURCE_DESC1 vf = view_of(wf);
    CHECK(match(wf, vf, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);
    CHECK(match(wf, vf, DXGI_FORMAT_R10G10B10A2_UNORM) == PLACED_TARGET_OTHER_FORMAT);
}

static void test_depth_targets() {
    const D3D12_RESOURCE_FLAGS ds = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_RESOURCE_DESC1 w = texture_2d(1920, 1080, 1, 1, DXGI_FORMAT_D32_FLOAT, ds);
    D3D12_RESOURCE_DESC1 v = view_of(w);
    CHECK(match(w, v, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);
    CHECK(match(w, v, DXGI_FORMAT_R32_FLOAT) == PLACED_TARGET_SAME);
    v.Format = DXGI_FORMAT_R32_FLOAT; // described in the format it is read in
    CHECK(match(w, v, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_SAME);

    D3D12_RESOURCE_DESC1 wds = texture_2d(1920, 1080, 1, 1, DXGI_FORMAT_D24_UNORM_S8_UINT, ds);
    D3D12_RESOURCE_DESC1 vds = view_of(wds);
    CHECK(match(wds, vds, DXGI_FORMAT_R24_UNORM_X8_TYPELESS) == PLACED_TARGET_SAME);
    CHECK(match(wds, vds, DXGI_FORMAT_X24_TYPELESS_G8_UINT) == PLACED_TARGET_STENCIL);

    D3D12_RESOURCE_DESC1 w16 = texture_2d(640, 360, 1, 1, CONSOLE_FORMAT_D16_UNORM_S8_UINT, ds);
    D3D12_RESOURCE_DESC1 v16 = view_of(w16);
    CHECK(match(w16, v16, CONSOLE_FORMAT_R16_UNORM_X8_TYPELESS) == PLACED_TARGET_SAME);
    CHECK(match(w16, v16, DXGI_FORMAT_R16_UNORM) == PLACED_TARGET_OTHER_FORMAT);
    CHECK(match(w16, v16, CONSOLE_FORMAT_X16_TYPELESS_G8_UINT) == PLACED_TARGET_STENCIL);
}

static void test_cast_lists() {
    DXGI_FORMAT list[FORMAT_CAST_LIST_MAX];
    u32 sizes[] = {1, 2, 4, 8, 16};
    for (u32 s = 0; s < ARRAY_COUNT(sizes); s++) {
        u32 n = format_cast_allow_list(sizes[s], list, FORMAT_CAST_LIST_MAX);
        CHECK(n > 0 && n <= FORMAT_CAST_LIST_MAX);
        for (u32 i = 0; i < n; i++) {
            FormatInfo f = format_info(list[i]);
            CHECK(f.kind == FORMAT_KIND_COLOR && f.bytes_per_element == sizes[s]);
            CHECK(format_cast_family(list[i]) != list[i] || list[i] == DXGI_FORMAT_R11G11B10_FLOAT ||
                  list[i] == DXGI_FORMAT_R9G9B9E5_SHAREDEXP); // typed, never a typeless root
            CHECK(!format_has_stand_in(list[i]));
        }
        // Depth-plane read formats, palette formats and the odd ones are never cast to.
        CHECK(!listed(list, n, DXGI_FORMAT_R24_UNORM_X8_TYPELESS));
        CHECK(!listed(list, n, DXGI_FORMAT_X24_TYPELESS_G8_UINT));
        CHECK(!listed(list, n, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS));
        CHECK(!listed(list, n, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT));
        CHECK(!listed(list, n, DXGI_FORMAT_D32_FLOAT));
        CHECK(!listed(list, n, DXGI_FORMAT_R32_TYPELESS));
        CHECK(!listed(list, n, DXGI_FORMAT_A8P8));
        CHECK(!listed(list, n, DXGI_FORMAT_P8));
        CHECK(!listed(list, n, DXGI_FORMAT_AI44));
        CHECK(!listed(list, n, DXGI_FORMAT_IA44));
        CHECK(!listed(list, n, DXGI_FORMAT_R1_UNORM));
        CHECK(!listed(list, n, DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM));
        CHECK(!listed(list, n, DXGI_FORMAT_R8G8_B8G8_UNORM));
        CHECK(!listed(list, n, DXGI_FORMAT_BC1_UNORM));
    }
    CHECK(format_cast_allow_list(12, list, FORMAT_CAST_LIST_MAX) == 0);
    CHECK(format_cast_allow_list(4, list, 3) == 3); // never more than it wrote
    u32 n4 = format_cast_allow_list(4, list, FORMAT_CAST_LIST_MAX);
    CHECK(listed(list, n4, DXGI_FORMAT_R9G9B9E5_SHAREDEXP) && listed(list, n4, DXGI_FORMAT_R32_UINT) &&
          listed(list, n4, DXGI_FORMAT_R11G11B10_FLOAT) &&
          listed(list, n4, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) && listed(list, n4, DXGI_FORMAT_R16G16_FLOAT) &&
          listed(list, n4, DXGI_FORMAT_B8G8R8X8_UNORM));
    u32 n8 = format_cast_allow_list(8, list, FORMAT_CAST_LIST_MAX);
    CHECK(listed(list, n8, DXGI_FORMAT_R16G16B16A16_FLOAT) && listed(list, n8, DXGI_FORMAT_R32G32_UINT));

    // Which written textures get a list: a UAV whose memory is never compressed does.
    const u32 uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const u32 rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    // Titles deny colour and stencil compression data together (the stencil half is 0x200000).
    const u32 deny_stencil_compression = 0x200000u;
    const u32 deny = CONSOLE_RESOURCE_FLAG_DENY_COLOR_COMPRESSION_DATA | deny_stencil_compression;
    D3D12_RESOURCE_DESC1 light =
        texture_2d(1920, 1080, 1, 1, DXGI_FORMAT_R32_UINT, (D3D12_RESOURCE_FLAGS)(uav | deny));
    DXGI_FORMAT casts[FORMAT_CAST_LIST_MAX];
    u32 n = casts_of(light, casts);
    CHECK(placed_target_cast_size(light) == 4);
    CHECK(listed(casts, n, DXGI_FORMAT_R9G9B9E5_SHAREDEXP) && listed(casts, n, DXGI_FORMAT_R32_UINT));
    D3D12_RESOURCE_DESC1 uav_only =
        texture_2d(256, 256, 1, 1, DXGI_FORMAT_R16G16_FLOAT, (D3D12_RESOURCE_FLAGS)uav);
    CHECK(placed_target_cast_size(uav_only) == 4); // no render target access: no compression metadata
    // Render targets only when the title denies colour compression.
    D3D12_RESOURCE_DESC1 target =
        texture_2d(256, 256, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_RESOURCE_FLAGS)rt);
    CHECK(placed_target_cast_size(target) == 0);
    target.Flags = (D3D12_RESOURCE_FLAGS)(rt | CONSOLE_RESOURCE_FLAG_DENY_COLOR_COMPRESSION_DATA);
    CHECK(placed_target_cast_size(target) == 4);
    // DCC is a separate opt-in the deny flag doesn't turn off: no list.
    target.Flags = (D3D12_RESOURCE_FLAGS)(rt | CONSOLE_RESOURCE_FLAG_DENY_COLOR_COMPRESSION_DATA |
                                          CONSOLE_RESOURCE_FLAG_ALLOW_DCC);
    CHECK(placed_target_cast_size(target) == 0);
    // Textures written through unordered access too get one whatever the compression flags say: the views
    // show the desktop texture, and console UAV writes leave plain texels.
    D3D12_RESOURCE_DESC1 uav_dcc = uav_only;
    uav_dcc.Flags = (D3D12_RESOURCE_FLAGS)(uav | CONSOLE_RESOURCE_FLAG_ALLOW_DCC);
    CHECK(placed_target_cast_size(uav_dcc) == 4);
    target.Flags = (D3D12_RESOURCE_FLAGS)(rt | uav);
    CHECK(placed_target_cast_size(target) == 4);
    // Writable R9G9B9E5 has a stand-in of another size: no list.
    D3D12_RESOURCE_DESC1 e5 =
        texture_2d(256, 256, 1, 1, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, (D3D12_RESOURCE_FLAGS)(uav | deny));
    CHECK(placed_target_cast_size(e5) == 0);
    // Nor do console-only formats with stand-ins, depth, multisampled or sampled-only textures.
    D3D12_RESOURCE_DESC1 f7e3 =
        texture_2d(256, 256, 1, 1, CONSOLE_FORMAT_R10G10B10_7E3_A2_FLOAT, (D3D12_RESOURCE_FLAGS)uav);
    CHECK(placed_target_cast_size(f7e3) == 0);
    D3D12_RESOURCE_DESC1 depth =
        texture_2d(256, 256, 1, 1, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    CHECK(placed_target_cast_size(depth) == 0);
    D3D12_RESOURCE_DESC1 msaa = uav_only;
    msaa.SampleDesc.Count = 4;
    CHECK(placed_target_cast_size(msaa) == 0);
    D3D12_RESOURCE_DESC1 sampled = texture_2d(256, 256, 1, 1, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE);
    CHECK(placed_target_cast_size(sampled) == 0);

    // Matching: the light texture read as R9G9B9E5 shows the texture through a cast.
    D3D12_RESOURCE_DESC1 v = view_of(light);
    CHECK(match_cast(light, v, DXGI_FORMAT_R9G9B9E5_SHAREDEXP) == PLACED_TARGET_CAST);
    CHECK(match_cast(light, v, DXGI_FORMAT_R32_UINT) == PLACED_TARGET_SAME);
    CHECK(match_cast(light, v, DXGI_FORMAT_R16G16_FLOAT) == PLACED_TARGET_CAST);
    CHECK(match(light, v, DXGI_FORMAT_R9G9B9E5_SHAREDEXP) ==
          PLACED_TARGET_OTHER_FORMAT); // created without a list
    // A compressed render target gets no list: other formats keep textures of their own.
    D3D12_RESOURCE_DESC1 rt_plain =
        texture_2d(1920, 1080, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_RESOURCE_FLAGS)rt);
    CHECK(match_cast(rt_plain, view_of(rt_plain), DXGI_FORMAT_R32_UINT) == PLACED_TARGET_OTHER_FORMAT);
    D3D12_RESOURCE_DESC1 rt_raw = rt_plain;
    rt_raw.Flags = (D3D12_RESOURCE_FLAGS)(rt | CONSOLE_RESOURCE_FLAG_DENY_COLOR_COMPRESSION_DATA);
    CHECK(match_cast(rt_raw, view_of(rt_raw), DXGI_FORMAT_R32_UINT) == PLACED_TARGET_CAST);
    // Console stand-in formats aren't cast to, and other element sizes or layouts stay other shapes.
    CHECK(match_cast(light, v, CONSOLE_FORMAT_R10G10B10_7E3_A2_FLOAT) == PLACED_TARGET_OTHER_FORMAT);
    D3D12_RESOURCE_DESC1 wide = v;
    wide.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    CHECK(match_cast(light, wide, DXGI_FORMAT_UNKNOWN) == PLACED_TARGET_OTHER_SHAPE);
    // An R32 target read as packed HDR colour through a plain sampled description (another swizzle mode).
    D3D12_RESOURCE_DESC1 unswizzled = light;
    unswizzled.Flags = D3D12_RESOURCE_FLAG_NONE;
    CHECK(match_cast(light, unswizzled, DXGI_FORMAT_R9G9B9E5_SHAREDEXP) == PLACED_TARGET_CAST);
    // Depth read as colour stays another format.
    CHECK(match_cast(depth, view_of(depth), DXGI_FORMAT_R16G16_UNORM) == PLACED_TARGET_OTHER_FORMAT);
}

// sRGB textures with UAV access: created typeless, UAV views in the UNORM sibling, other views sRGB.
static void test_srgb_uav_formats() {
    const u32 uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const u32 rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    struct Case {
        DXGI_FORMAT srgb, typeless, unorm;
    };
    const Case cases[] = {
        {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM},
        {DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM},
        {DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, DXGI_FORMAT_B8G8R8X8_TYPELESS, DXGI_FORMAT_B8G8R8X8_UNORM},
        {DXGI_FORMAT_BC1_UNORM_SRGB, DXGI_FORMAT_BC1_TYPELESS, DXGI_FORMAT_BC1_UNORM},
        {DXGI_FORMAT_BC2_UNORM_SRGB, DXGI_FORMAT_BC2_TYPELESS, DXGI_FORMAT_BC2_UNORM},
        {DXGI_FORMAT_BC3_UNORM_SRGB, DXGI_FORMAT_BC3_TYPELESS, DXGI_FORMAT_BC3_UNORM},
        {DXGI_FORMAT_BC7_UNORM_SRGB, DXGI_FORMAT_BC7_TYPELESS, DXGI_FORMAT_BC7_UNORM},
    };
    for (u32 i = 0; i < ARRAY_COUNT(cases); i++) {
        const Case& c = cases[i];
        CHECK(format_is_srgb(c.srgb));
        CHECK(!format_is_srgb(c.unorm));
        CHECK(format_srgb_linear(c.srgb) == c.unorm);
        CHECK(format_srgb_typeless(c.srgb, uav));
        CHECK(format_srgb_typeless(c.srgb, uav | rt));
        CHECK(!format_srgb_typeless(c.srgb, rt));
        CHECK(!format_srgb_typeless(c.unorm, uav));
        CHECK(format_desktop_target(c.srgb, uav) == c.typeless);
        CHECK(format_desktop_target(c.srgb, rt) == c.srgb);
        CHECK(format_desktop_target(c.srgb, 0) == c.srgb);
        CHECK(format_desktop_target(c.unorm, uav) == c.unorm);
        CHECK(format_desktop_uav(c.srgb) == c.unorm);
        CHECK(format_desktop_uav(c.unorm) == c.unorm);
        // Views of the typeless texture: the sRGB format and its family read it.
        CHECK(format_viewable_uncast(c.srgb, uav, DXGI_FORMAT_UNKNOWN));
        CHECK(format_viewable_uncast(c.srgb, uav, c.srgb));
        CHECK(format_viewable_uncast(c.srgb, uav, c.unorm));
    }
    CHECK(format_desktop_uav(DXGI_FORMAT_R16G16B16A16_FLOAT) == DXGI_FORMAT_R16G16B16A16_FLOAT);
    CHECK(format_desktop_uav(DXGI_FORMAT_R8G8B8A8_UINT) == DXGI_FORMAT_R8G8B8A8_UINT);
    CHECK(format_viewable_uncast(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, uav, DXGI_FORMAT_R8G8B8A8_UINT));
    CHECK(!format_viewable_uncast(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, uav, DXGI_FORMAT_R32_UINT));
    // Typeless textures take no castable formats (their family covers the sRGB and UNORM views).
    D3D12_RESOURCE_DESC1 srgb_uav = texture_2d(256, 256, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    CHECK(placed_target_cast_size(srgb_uav) == 0);
    CHECK(match(srgb_uav, view_of(srgb_uav), DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) == PLACED_TARGET_SAME);
    CHECK(match(srgb_uav, view_of(srgb_uav), DXGI_FORMAT_R8G8B8A8_UNORM) == PLACED_TARGET_SAME);
}

// Copies into textures replayed into the textures of placed views over the same memory.
static void test_placed_copies() {
    D3D12_RESOURCE_DESC1 bc1 = texture_2d(256, 256, 4, 5, DXGI_FORMAT_BC1_UNORM, D3D12_RESOURCE_FLAG_NONE);
    u32 sw = placed_target_swizzle(bc1);
    D3D12_RESOURCE_DESC1 v = view_of(bc1);
    CHECK(placed_copy_compatible(bc1, sw, v, placed_target_swizzle(v)));
    D3D12_RESOURCE_DESC1 srgb = v;
    srgb.Format = DXGI_FORMAT_BC1_UNORM_SRGB;
    CHECK(placed_copy_compatible(bc1, sw, srgb, placed_target_swizzle(srgb)));
    D3D12_RESOURCE_DESC1 fewer_slices = v;
    fewer_slices.DepthOrArraySize = 2;
    CHECK(placed_copy_compatible(bc1, sw, fewer_slices, placed_target_swizzle(fewer_slices)));
    // Same element size and block, other family: copies can't move the bytes.
    D3D12_RESOURCE_DESC1 bc4 = v;
    bc4.Format = DXGI_FORMAT_BC4_UNORM;
    CHECK(!placed_copy_compatible(bc1, sw, bc4, placed_target_swizzle(bc4)));
    // Fewer mips lay the texture out otherwise (small mips first), other element sizes too.
    D3D12_RESOURCE_DESC1 fewer_mips = v;
    fewer_mips.MipLevels = 3;
    CHECK(!placed_copy_compatible(bc1, sw, fewer_mips, placed_target_swizzle(fewer_mips)));
    D3D12_RESOURCE_DESC1 wide = v;
    wide.Format = DXGI_FORMAT_R32G32_UINT;
    CHECK(!placed_copy_compatible(bc1, sw, wide, placed_target_swizzle(wide)));
    // Stand-ins hold other bytes than title memory.
    D3D12_RESOURCE_DESC1 b565 = texture_2d(64, 64, 1, 1, DXGI_FORMAT_B5G6R5_UNORM, D3D12_RESOURCE_FLAG_NONE);
    D3D12_RESOURCE_DESC1 b565_view = view_of(b565);
    CHECK(!placed_copy_compatible(b565, placed_target_swizzle(b565), b565_view,
                                  placed_target_swizzle(b565_view)));

    // Subresources: 5 mips x 4 slices into a texture holding mips 1.. of 2 slices.
    CHECK(placed_copy_subresource(2 + 1 * 5, 5, 4, 0, 5, 4) == 2 + 1 * 5);
    CHECK(placed_copy_subresource(2 + 1 * 5, 5, 4, 1, 4, 2) == 1 + 1 * 4);
    CHECK(placed_copy_subresource(0 + 1 * 5, 5, 4, 1, 4, 2) == ~0u); // mip 0 isn't held
    CHECK(placed_copy_subresource(4 + 0 * 5, 5, 4, 1, 4, 2) == 3);
    CHECK(placed_copy_subresource(1 + 3 * 5, 5, 4, 1, 4, 2) == ~0u); // slice 3 isn't held
    CHECK(placed_copy_subresource(20, 5, 4, 0, 5, 4) == ~0u);        // past the texture
    CHECK(placed_copy_subresource(4, 5, 1, 0, 3, 1) == ~0u);         // past the held mips
}

static void test_placed_coarser_mip_reuse() {
    const u64 tile = 65536;
    // A title-owned texture that actually materialized as reserved is reusable for a coarser-mip view
    // even when multi-MiB, multi-slice, or spanning 64 KiB pages: its tiles follow title residency.
    // (Snapshots exist only for materialized textures; unmaterialized candidates are gated by the
    // caller -- see coarser_mip_candidate/verify_coarser_reuse in resource.cpp.)
    CHECK(placed_texture_reusable_for_coarser_mip({.reserved = true, .depth_or_array = 6,
                                                   .gpu_address = 0x208200000ull, .sync_size = 11 << 20,
                                                   .tile_size = tile}));
    // A whole-texture fallback (reserved creation failed, hence not reserved and unslotted) and
    // targets are rejected: the predicate decides on actuals, never predictions.
    CHECK(!placed_texture_reusable_for_coarser_mip(
        {.gpu_address = 0x208200000ull, .sync_size = 4 << 20, .tile_size = tile}));
    CHECK(!placed_texture_reusable_for_coarser_mip({.reserved = true, .target = true, .tile_size = tile}));
    // Small single-page slotted title textures remain reusable via the slotted path.
    CHECK(placed_texture_reusable_for_coarser_mip({.slot_count = 4, .depth_or_array = 1,
                                                   .gpu_address = 0x10001000ull, .sync_size = 16384,
                                                   .tile_size = tile}));

    // View-owned textures (placed_view) must NOT reuse reserved, target, unslotted, multi-slice,
    // empty, >64 KiB, or cross-page textures.
    CHECK(!placed_texture_reusable_for_coarser_mip({.placed_view = true, .reserved = true, .depth_or_array = 1,
                                                    .gpu_address = 0x208200000ull, .sync_size = 11 << 20,
                                                    .tile_size = tile}));
    CHECK(!placed_texture_reusable_for_coarser_mip({.placed_view = true, .target = true, .slot_count = 4,
                                                    .depth_or_array = 1, .gpu_address = 0x10001000ull,
                                                    .sync_size = 16384, .tile_size = tile}));
    CHECK(!placed_texture_reusable_for_coarser_mip({.placed_view = true, .depth_or_array = 1,
                                                    .gpu_address = 0x10001000ull, .sync_size = 16384,
                                                    .tile_size = tile}));
    CHECK(!placed_texture_reusable_for_coarser_mip({.placed_view = true, .slot_count = 4, .depth_or_array = 2,
                                                    .gpu_address = 0x10001000ull, .sync_size = 16384,
                                                    .tile_size = tile}));
    CHECK(!placed_texture_reusable_for_coarser_mip({.placed_view = true, .slot_count = 4, .depth_or_array = 1,
                                                    .gpu_address = 0x10001000ull, .sync_size = 0,
                                                    .tile_size = tile}));
    CHECK(!placed_texture_reusable_for_coarser_mip({.placed_view = true, .slot_count = 16, .depth_or_array = 1,
                                                    .gpu_address = 0x10000000ull, .sync_size = tile + 4096,
                                                    .tile_size = tile}));
    CHECK(!placed_texture_reusable_for_coarser_mip({.placed_view = true, .slot_count = 2, .depth_or_array = 1,
                                                    .gpu_address = 0x1000F000ull, .sync_size = 8192,
                                                    .tile_size = tile}));

    // View-owned small single-page slotted textures remain reusable.
    CHECK(placed_texture_reusable_for_coarser_mip({.placed_view = true, .slot_count = 4, .depth_or_array = 1,
                                                   .gpu_address = 0x10001000ull, .sync_size = 16384,
                                                   .tile_size = tile}));
    CHECK(placed_texture_reusable_for_coarser_mip({.placed_view = true, .slot_count = 16, .depth_or_array = 1,
                                                   .gpu_address = 0x10000000ull, .sync_size = tile,
                                                   .tile_size = tile}));
}

static void test_placed_resource_backing_sharing() {
    // Canonical title-owned read-only texture (first_mip == 0, not placed_view, not alias, not host_written).
    CHECK(placed_resource_can_share_backing(false, false, false, 0, true));
    // Placed-view resources may be parked dormant and must never back title-owned placed resources.
    CHECK(!placed_resource_can_share_backing(true, false, false, 0, true));
    // Never chain aliases onto another alias.
    CHECK(!placed_resource_can_share_backing(false, true, false, 0, true));
    // Never share a host-written texture that new title memory supersedes.
    CHECK(!placed_resource_can_share_backing(false, false, true, 0, true));
    // Never share a mip-trimmed texture.
    CHECK(!placed_resource_can_share_backing(false, false, false, 1, true));
    // Mismatched description or swizzle must not share.
    CHECK(!placed_resource_can_share_backing(false, false, false, 0, false));
}

static void test_placed_array_prefer_whole() {
    const u64 tile = KiB(64);
    // Small-slice Texture2DArray shapes that bloat 8x-16x under 1-tile-per-slice reserved tiling.
    CHECK(placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 156, KiB(640), tile));
    CHECK(placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 53, KiB(256), tile));
    CHECK(placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 32, KiB(256), tile));
    // Single-slice Texture2D and non-Texture2D dimensions keep reserved tiling.
    CHECK(!placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1, KiB(16), tile));
    CHECK(!placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE1D, 64, KiB(64), tile));
    CHECK(!placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 64, KiB(64), tile));
    CHECK(!placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_BUFFER, 64, KiB(64), tile));
    // Exact 2x savings boundary: 8 slices * 64 KiB = 512 KiB -> <= 256 KiB prefers whole.
    CHECK(placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 8, KiB(256), tile));
    CHECK(!placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 8, KiB(256) + 1, tile));
    // Exact 4 MiB cap: large streamable arrays stay reserved.
    CHECK(placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 200, MiB(4), tile));
    CHECK(!placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 200, MiB(4) + 1, tile));
    // Invalid / zero inputs.
    CHECK(!placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 0, tile));
    CHECK(!placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, UINT64_MAX, tile));
    CHECK(!placed_array_prefer_whole(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, KiB(64), 0));
}

void test_placed_targets() {
    test_cast_families();
    test_cast_lists();
    test_colour_targets();
    test_depth_targets();
    test_srgb_uav_formats();
    test_placed_copies();
    test_placed_coarser_mip_reuse();
    test_placed_resource_backing_sharing();
    test_placed_array_prefer_whole();
}
