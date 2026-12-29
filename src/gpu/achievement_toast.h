#pragma once

#include "common/types.h"

struct ImDrawList;
struct ImFont;
struct ImVec2;
struct Achievement;

// Pure native foreground drawing: no title input window, texture or web UI.
// The caller owns the playback queue and existing sound.
void draw_achievement_toast(ImDrawList* dl, ImFont* regular, ImFont* heading, ImVec2 screen,
                            const Achievement& achievement, u32 position, double elapsed);
