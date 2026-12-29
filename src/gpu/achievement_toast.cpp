#include "gpu/achievement_toast.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdio>

#include "generated/achievement_logo.h" // Project-owned sludgemu64.png, embedded at build time.
#include "gpu/achievement_toast_motion.h"
#include "gpu/achievement_toast_asset.h"
#include "hle/xgameruntime/achievements.h"
#include "imgui.h"

// Private preview only: generated from exact assets supplied by the user.
// No third-party artwork is included by the core source commit.
#if defined(SLUDGE_PRIVATE_TOAST_ART_PRESENT) || __has_include("gpu/private_toast_assets/packed_art.h")
#include "gpu/private_toast_assets/packed_art.h"
#define SLUDGE_PRIVATE_TOAST_ART 1
#endif


namespace {
struct Color {
    int r, g, b;
};

constexpr Color shell{57, 150, 12};
constexpr Color badge{66, 174, 14};
constexpr Color glow{64, 169, 14};
constexpr Color white{255, 255, 255};

ImU32 color(Color c, float alpha) {
    return IM_COL32(c.r, c.g, c.b, (int)std::lround(255.f * std::clamp(alpha, 0.f, 1.f)));
}

Color blend(Color a, Color b, float t) {
    auto channel = [t](int x, int y) { return (int)std::lround(x + (y - x) * t); };
    return {channel(a.r, b.r), channel(a.g, b.g), channel(a.b, b.b)};
}

// Slot 1 is reserved for old local payloads: the opening/closing logo is
// always SludgeMu's own art, never a user-supplied Xbox logo.
enum class ToastArt { Gamerscore, ReservedLogo, TrophyFull, TrophyCup, RareSheet, Count };

ImFontAtlasRectId project_logo_rect = ImFontAtlasRectId_Invalid;
bool project_logo_ready = false;

constexpr u8 project_logo_coverage(u8 r, u8 g, u8 b, u8 alpha) {
    // Preserve the mascot's black outlines as negative space; convert its
    // gray face (RGB ~103) and orange hair to white. This is not a silhouette.
    const u32 ink = std::max({(u32)r, (u32)g, (u32)b});
    const u32 mask = std::min(255u, (ink * 255u + 51u) / 103u);
    return (u8)((alpha * mask + 127u) / 255u);
}
static_assert(project_logo_coverage(0, 0, 0, 255) == 0);
static_assert(project_logo_coverage(103, 102, 103, 255) == 255);
static_assert(project_logo_coverage(255, 100, 61, 128) == 128);
static_assert(project_logo_coverage(255, 255, 255, 0) == 0);

void project_logo(ImDrawList* dl, ImVec2 center, float radius, float alpha) {
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    ImFontAtlasRect rect;
    if (!project_logo_ready || !atlas->GetCustomRect(project_logo_rect, &rect))
        return;
    // The white mask includes the original transparent padding. Preserve
    // its aspect ratio and use precisely the existing badge icon extent.
    const float max_dimension = (float)std::max(ACHIEVEMENT_LOGO_WIDTH, ACHIEVEMENT_LOGO_HEIGHT);
    const float w = radius * ACHIEVEMENT_LOGO_WIDTH / max_dimension;
    const float h = radius * ACHIEVEMENT_LOGO_HEIGHT / max_dimension;
    const float du = (rect.uv1.x - rect.uv0.x) / rect.w;
    const float dv = (rect.uv1.y - rect.uv0.y) / rect.h;
    dl->AddImage(atlas->TexRef, ImVec2(center.x - w, center.y - h),
                 ImVec2(center.x + w, center.y + h), ImVec2(rect.uv0.x + du, rect.uv0.y + dv),
                 ImVec2(rect.uv1.x - du, rect.uv1.y - dv), color(white, alpha));
}

#ifdef SLUDGE_PRIVATE_TOAST_ART
using achievement_banner::PackedImage;
struct AssetRect {
    ImFontAtlasRectId id = ImFontAtlasRectId_Invalid;
    bool ready = false;
};
std::array<AssetRect, (size_t)ToastArt::Count> asset_rects{};
constexpr auto& supplied = private_toast_assets::images;
static_assert(supplied.size() == asset_rects.size());

bool supplied_rect(ImFontAtlas* atlas, ToastArt art, ImFontAtlasRect& rect) {
    const auto& slot = asset_rects[(size_t)art];
    const auto& image = supplied[(size_t)art];
    return slot.ready && atlas->GetCustomRect(slot.id, &rect) &&
           rect.w == image.width && rect.h == image.height;
}
#endif

bool supplied_present(ToastArt art) {
#ifdef SLUDGE_PRIVATE_TOAST_ART
    const auto& slot = asset_rects[(size_t)art];
    return slot.ready;
#else
    (void)art;
    return false;
#endif
}

bool supplied_icon(ImDrawList* dl, ToastArt art, ImVec2 center, float radius, float alpha,
                   double elapsed = 0) {
#ifdef SLUDGE_PRIVATE_TOAST_ART
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    ImFontAtlasRect rect;
    if (!supplied_rect(atlas, art, rect))
        return false;
    const float du = (rect.uv1.x - rect.uv0.x) / rect.w;
    const float dv = (rect.uv1.y - rect.uv0.y) / rect.h;
    // The alpha masks have a one-pixel transparent gutter. Sprite frames have
    // extruded border texels, so bilinear sampling never sees the adjacent frame.
    u32 x = 1, y = 1, w = rect.w - 2, h = rect.h - 2;
    if (art == ToastArt::RareSheet) {
        const auto offset = achievement_banner::rare_frame_offset(elapsed);
        x = offset.x; y = offset.y;
        w = h = achievement_banner::sprite_frame_size;
    }
    if (x + w >= rect.w || y + h >= rect.h)
        return false;
    const ImVec2 uv0(rect.uv0.x + x * du, rect.uv0.y + y * dv);
    const ImVec2 uv1(uv0.x + w * du, uv0.y + h * dv);
    const ImVec2 lo(center.x - radius, center.y - radius), hi(center.x + radius, center.y + radius);
    const ImU32 tint = color(white, alpha);
    if (art == ToastArt::RareSheet) {
        // The supplied frames deliberately have an opaque green background.
        // Clip the square to the existing circular badge; never draw a green box.
        dl->AddImageRounded(atlas->TexRef, lo, hi, uv0, uv1, tint, radius);
    } else {
        dl->AddImage(atlas->TexRef, lo, hi, uv0, uv1, tint);
    }
    return true;
#else
    (void)dl; (void)art; (void)center; (void)radius; (void)alpha; (void)elapsed;
    return false;
#endif
}

// Original native vector fallbacks remain complete for builds without the
// optional private-preview artwork or if the atlas cannot reserve it.
void trophy(ImDrawList* dl, ImVec2 center, float radius, float alpha) {
    auto p = [&](float x, float y) { return ImVec2(center.x + x * radius, center.y + y * radius); };
    const ImU32 ink = color(white, alpha);
    const float stroke = radius * .115f;
    // Handles are separate from the filled cup, ending behind its sides.
    for (float side : {-1.f, 1.f}) {
        dl->AddBezierCubic(p(side * .48f, -.55f), p(side * 1.2f, -.75f), p(side * .93f, .12f),
                           p(side * .34f, .05f), ink, stroke);
    }
    dl->PathLineTo(p(-.55f, -.83f));
    dl->PathLineTo(p(.55f, -.83f));
    dl->PathBezierCubicCurveTo(p(.58f, -.16f), p(.36f, .27f), p(0.f, .30f));
    dl->PathBezierCubicCurveTo(p(-.36f, .27f), p(-.58f, -.16f), p(-.55f, -.83f));
    dl->PathFillConvex(ink);
    dl->AddRectFilled(p(-.10f, .22f), p(.10f, .73f), ink);
    dl->AddRectFilled(p(-.38f, .70f), p(.38f, .85f), ink, radius * .05f);
}

void gem(ImDrawList* dl, ImVec2 center, float radius, Color background, double t, float alpha) {
    // Animate the facet lighting and the apparent width, keeping the outer
    // silhouette centered; unlike a texture sequence this is resolution-independent.
    const float turn = std::sin((float)(t - 2.1) * 2.3f);
    const float width = .92f + .08f * std::cos((float)(t - 2.1) * 2.3f);
    auto p = [&](float x, float y) { return ImVec2(center.x + x * radius * width, center.y + y * radius); };
    const ImVec2 left = p(-1.f, -.25f), right = p(1.f, -.25f), tip = p(0.f, .87f);
    const ImVec2 top_l = p(-.55f, -.76f), top_r = p(.55f, -.76f);
    const ImVec2 mid = p(.24f * turn, -.76f);
    const ImVec2 l = p(-.41f + .16f * turn, -.25f), r = p(.41f + .16f * turn, -.25f);
    auto facet = [&](float light) { return color(blend(background, white, light), alpha); };
    dl->AddTriangleFilled(left, l, tip, facet(.62f - turn * .12f));
    dl->AddTriangleFilled(r, right, tip, facet(.62f + turn * .12f));
    dl->AddTriangleFilled(l, r, tip, facet(.94f));
    dl->AddTriangleFilled(left, top_l, l, facet(.88f));
    dl->AddQuadFilled(top_l, mid, r, l, facet(.73f + .1f * turn));
    dl->AddQuadFilled(mid, top_r, right, r, facet(.94f - .1f * turn));
    const ImU32 ink = color(white, alpha);
    ImVec2 outline[] = {left, top_l, top_r, right, tip};
    dl->AddPolyline(outline, 5, ink, radius * .075f, ImDrawFlags_Closed);
    dl->AddLine(left, right, ink, radius * .045f);
    for (ImVec2 point : {l, r})
        dl->AddLine(point, tip, ink, radius * .045f);
}

void ellipsized(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, ImU32 ink, const char* text,
                float available) {
    if (available <= 0.f)
        return;
    if (font->CalcTextSizeA(size, FLT_MAX, 0.f, text).x <= available) {
        dl->AddText(font, size, pos, ink, text);
        return;
    }
    constexpr const char* dots = "...";
    const float dots_width = font->CalcTextSizeA(size, FLT_MAX, 0.f, dots).x;
    if (available < dots_width)
        return;
    const char* end = text;
    // CalcTextSizeA returns a UTF-8 character boundary. Reserve the dots before
    // fitting the title so long names never push the ellipsis outside the pill.
    const float used = available > dots_width ?
        font->CalcTextSizeA(size, available - dots_width, 0.f, text, nullptr, &end).x : 0.f;
    if (end > text)
        dl->AddText(font, size, pos, ink, text, end);
    dl->AddText(font, size, ImVec2(pos.x + used, pos.y), ink, dots);
}

void gamerscore(ImDrawList* dl, ImFont* font, ImVec2 center, float unit, float alpha) {
    dl->AddCircleFilled(center, 9.5f * unit, color(white, alpha));
    const float size = 15.f * unit;
    ImFontBaked* baked = font->GetFontBaked(size);
    const ImFontGlyph* glyph = baked->FindGlyph('G');
    if (!glyph)
        return;
    const float half = size / (2.f * baked->Size);
    const ImVec2 origin(center.x - (glyph->X0 + glyph->X1) * half,
                        center.y - (glyph->Y0 + glyph->Y1) * half);
    const ImDrawListFlags flags = dl->Flags;
    dl->Flags |= ImDrawListFlags_TextNoPixelSnap;
    dl->AddText(font, size, origin, color(shell, alpha), "G");
    dl->Flags = flags;
}
} // namespace

void achievement_toast_assets_init(ImFontAtlas* atlas) {
    project_logo_ready = false;
    // Transparent one-pixel gutter isolates the icon from neighboring glyphs.
    project_logo_rect = atlas->AddCustomRect(ACHIEVEMENT_LOGO_WIDTH + 2, ACHIEVEMENT_LOGO_HEIGHT + 2);
#ifdef SLUDGE_PRIVATE_TOAST_ART
    for (size_t i = 0; i < asset_rects.size(); ++i) {
        asset_rects[i] = {};
        const auto& image = supplied[i];
        if (i != (size_t)ToastArt::ReservedLogo && !image.data.empty())
            asset_rects[i].id = atlas->AddCustomRect(image.width, image.height);
    }
#endif
}

void achievement_toast_assets_ready(ImFontAtlas* atlas) {
    ImTextureData* tex = atlas->TexData;
    ImFontAtlasRect logo;
    project_logo_ready = tex && tex->Pixels && tex->Format == ImTextureFormat_RGBA32 &&
        project_logo_rect != ImFontAtlasRectId_Invalid && atlas->GetCustomRect(project_logo_rect, &logo) &&
        logo.w == ACHIEVEMENT_LOGO_WIDTH + 2 && logo.h == ACHIEVEMENT_LOGO_HEIGHT + 2;
    if (project_logo_ready) {
        for (u32 y = 0; y < (u32)logo.h; ++y) {
            u8* row = (u8*)tex->GetPixelsAt(logo.x, logo.y + y);
            for (u32 x = 0; x < (u32)logo.w; ++x) {
                u8* pixel = row + x * 4;
                pixel[0] = pixel[1] = pixel[2] = 255;
                pixel[3] = 0;
                if (x != 0 && y != 0 && x <= ACHIEVEMENT_LOGO_WIDTH && y <= ACHIEVEMENT_LOGO_HEIGHT) {
                    const u8* src = k_achievement_logo_rgba + ((y - 1) * ACHIEVEMENT_LOGO_WIDTH + x - 1) * 4;
                    pixel[3] = project_logo_coverage(src[0], src[1], src[2], src[3]);
                }
            }
        }
    }
#ifdef SLUDGE_PRIVATE_TOAST_ART
    for (size_t i = 0; i < asset_rects.size(); ++i) {
        auto& slot = asset_rects[i];
        const auto& image = supplied[i];
        ImFontAtlasRect rect;
        slot.ready = i != (size_t)ToastArt::ReservedLogo && tex && tex->Pixels && tex->Format == ImTextureFormat_RGBA32 &&
            slot.id != ImFontAtlasRectId_Invalid && atlas->GetCustomRect(slot.id, &rect) &&
            rect.w == image.width && rect.h == image.height &&
            achievement_banner::unpack_image(image, (u8*)tex->GetPixelsAt(rect.x, rect.y), tex->GetPitch());
    }
#endif
}

void draw_achievement_toast(ImDrawList* dl, ImFont* regular, ImFont* heading, ImVec2 screen,
                            const Achievement& achievement, u32 position, double elapsed) {
    using namespace achievement_banner;
    const Motion m = motion(elapsed);
    if (m.opacity <= 0.f)
        return;
    const Geometry g = geometry(screen.x, screen.y, position, m);
    if (g.height <= 0.f || g.width <= 0.f)
        return;
    const float unit = g.unit;
    const float radius = g.height * .5f;
    const ImVec2 badge_center(g.center_x, g.center_y);
    const ImVec2 lo(g.x, g.y), hi(g.x + g.width, g.y + g.height);
    const Rarity detail = rarity(achievement.rare, achievement.rarity_percent);
    // The actual supplied rare frame's solid green background is #42AF0D.
    const Color disk_color = detail.rare && supplied_present(ToastArt::RareSheet) ? Color{66, 175, 13} : badge;
    const Color disk = blend(blend(shell, glow, m.pulse), disk_color, m.expansion);
    dl->AddRectFilled(lo, hi, color(shell, m.opacity), radius);
    dl->AddCircleFilled(badge_center, radius, color(disk, m.opacity));
    const float icon_radius = radius * .5f;
    if (m.logo > 0.f)
        // The mascot has transparent padding and more visual mass below its antenna.
        project_logo(dl, ImVec2(badge_center.x, badge_center.y - radius * .05f),
                     icon_radius * 1.28f, m.logo * m.opacity);
    if (m.emblem > 0.f) {
        const float alpha = m.emblem * m.opacity;
        const float size = icon_radius * (.78f + .22f * m.emblem);
        if (detail.rare) {
            if (!supplied_icon(dl, ToastArt::RareSheet, badge_center, radius, alpha, elapsed))
                gem(dl, badge_center, size, disk, elapsed, alpha);
        } else {
            // The handleless cup leads the entrance silhouette; finish with
            // the complete supplied trophy once the emblem has settled.
            const ToastArt art = m.emblem < .65f ? ToastArt::TrophyCup : ToastArt::TrophyFull;
            if (!supplied_icon(dl, art, badge_center, size, alpha) &&
                !supplied_icon(dl, ToastArt::TrophyFull, badge_center, size, alpha))
                trophy(dl, badge_center, size, alpha);
        }
    }

    if (m.text <= 0.f || !regular)
        return;
    if (!heading)
        heading = regular;
    const float text_x = lo.x + 95.f * unit;
    const float right = hi.x - 20.f * unit;
    if (right <= text_x)
        return;
    const float alpha = m.text * m.opacity;
    const ImU32 ink = color(white, alpha);
    const float slide = m.text_offset * unit;
    const float title_y = g.center_y + 1.f * unit + slide;
    const float label_y = g.center_y - 20.f * unit + slide;
    float label_size = 16.f * unit;
    char label[80];
    if (detail.percentage)
        snprintf(label, sizeof(label), "Rare achievement unlocked (%.2f%%)", achievement.rarity_percent);
    else
        snprintf(label, sizeof(label), "%s", detail.rare ? "Rare achievement unlocked" : "Achievement unlocked");
    // Match the fixed reference width; scale a rarity percentage label only
    // against the final width, not the changing reveal clip.
    const float label_width = regular->CalcTextSizeA(label_size, FLT_MAX, 0.f, label).x;
    const float full_text_width = (logical_width - 115.f) * unit;
    if (label_width > full_text_width)
        label_size *= std::max(.83f, full_text_width / label_width);
    dl->PushClipRect(ImVec2(text_x, lo.y + 3.f * unit), ImVec2(right, hi.y - 3.f * unit), true);
    ellipsized(dl, regular, label_size, ImVec2(text_x, label_y), ink, label, full_text_width);

    float x = text_x;
    const float size = 17.f * unit;
    if (achievement.score) {
        const ImVec2 score_center(x + 9.5f * unit, title_y + size * .5f);
        if (!supplied_icon(dl, ToastArt::Gamerscore, score_center, 10.5f * unit, alpha))
            gamerscore(dl, heading, score_center, unit, alpha);
        x += 25.f * unit;
        char score[24];
        snprintf(score, sizeof(score), "%u - ", achievement.score);
        dl->AddText(regular, size, ImVec2(x, title_y), ink, score);
        x += regular->CalcTextSizeA(size, FLT_MAX, 0.f, score).x;
    }
    const char* name = achievement.secret && !achievement.unlocked ? "Secret achievement" :
        achievement.name.empty() ? "Achievement unlocked" : achievement.name.c_str();
    ellipsized(dl, regular, size, ImVec2(x, title_y), ink, name,
               full_text_width - (x - text_x));
    dl->PopClipRect();
}
