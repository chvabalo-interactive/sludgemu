// Optional local compatibility profiles for overriding a title's internal render scale before it
// allocates render targets. No title names, IDs, or executable offsets live in the emulator.

#pragma once

#include <windows.h>

#include "common/types.h"
#include "core/console_profile.h"
#include "gpu/user_settings.h"
#include "loader/pe_image.h"

struct RenderScaleImage {
    const u8* base = nullptr;
    u32 size = 0;
    u32 entry_point = 0;
    u32 timestamp = 0;
    u32 checksum = 0;
    u32 section_count = 0;
    const IMAGE_SECTION_HEADER* sections = nullptr;
};

struct RenderScalePlan {
    bool write = false;
    u32 operand_rva = 0;
    s32 displacement = 0;
    float scale = 0.0f;
    UpscaleMode mode = UpscaleMode::Automatic;
    char error[192] = {};
};

// Pure validation and planning against a mapped image descriptor. Never mutates `image`.
bool render_scale_plan(const char* json_text, usize json_size, const RenderScaleImage& image,
                       ConsoleModel model, UpscaleMode mode, RenderScalePlan* out);

// Loads the optional local profile (SLUDGE_RENDER_SCALE_PROFILE or <title_data_dir>/compat/render_scale.json),
// validates it against `image`, and applies the in-memory operand redirect if valid.
// Returns true when a valid profile matched and is active for this session.
bool render_scale_configure(const PeImage& image, ConsoleModel model, UpscaleMode mode);

bool render_scale_override_active();
float render_scale_override_scale();
UpscaleMode render_scale_override_mode();
