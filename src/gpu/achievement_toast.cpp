#include "gpu/achievement_toast.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>

#include "gpu/achievement_toast_motion.h"
#include "hle/xgameruntime/achievements.h"
#include "imgui.h"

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

// Native vector shapes drawn from simple curves; no console sprite, SVG,
// external raster or third-party animation code is needed.
void orb(ImDrawList* dl, ImVec2 center, float radius, Color background, float alpha) {
    auto p = [&](float x, float y) { return ImVec2(center.x + x * radius, center.y + y * radius); };
    const ImU32 ink = color(white, alpha), cut = color(background, alpha);
    dl->AddCircleFilled(center, radius, ink);
    // Two arcing paths describe the X cut into the white sphere. Their ends
    // leave the disk rather than drawing a solid X inside a white outline.
    dl->AddBezierCubic(p(-.80f, -.71f), p(-.15f, -.53f), p(.58f, .29f), p(.70f, .80f),
                       cut, radius * .28f);
    dl->AddBezierCubic(p(.80f, -.71f), p(.15f, -.53f), p(-.58f, .29f), p(-.70f, .80f),
                       cut, radius * .28f);
}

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
    const Color disk = blend(blend(shell, glow, m.pulse), badge, m.expansion);
    dl->AddRectFilled(lo, hi, color(shell, m.opacity), radius);
    dl->AddCircleFilled(badge_center, radius, color(disk, m.opacity));
    const float icon_radius = radius * .5f;
    if (m.logo > 0.f)
        orb(dl, badge_center, icon_radius, disk, m.logo * m.opacity);
    const Rarity detail = rarity(achievement.rare, achievement.rarity_percent);
    if (m.emblem > 0.f) {
        const float alpha = m.emblem * m.opacity;
        const float size = icon_radius * (.78f + .22f * m.emblem);
        if (detail.rare)
            gem(dl, badge_center, size, disk, elapsed, alpha);
        else
            trophy(dl, badge_center, size, alpha);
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
        gamerscore(dl, heading, ImVec2(x + 9.5f * unit, title_y + size * .5f), unit, alpha);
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
