#pragma once

#include "common/types.h"

struct ImDrawList;
struct ImFont;
struct ImVec2;
struct ImFontAtlas;
struct Achievement;

// Reserve optional private-preview asset rectangles before the first font bake,
// then fill once before the ordinary atlas upload. Absent payload is a no-op.
void achievement_toast_assets_init(ImFontAtlas* atlas);
void achievement_toast_assets_ready(ImFontAtlas* atlas);

// Pure native foreground drawing: no title input window or web UI.
// The caller owns the playback queue and existing sound.
void draw_achievement_toast(ImDrawList* dl, ImFont* regular, ImFont* heading, ImVec2 screen,
                            const Achievement& achievement, u32 position, double elapsed);
