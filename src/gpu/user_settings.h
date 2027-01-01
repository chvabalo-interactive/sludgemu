#pragma once

#include "gpu/achievement_toast_position.h"

enum class UpscaleMode : int { Automatic, Quality, Balanced, Performance, UltraPerformance };
inline constexpr unsigned output_heights[] = {0, 720, 900, 1080, 1440, 2160};

// Shared fields for saved preferences and effective session settings. Overrides are not saved.
struct UserSettings {
    float opacity = 0.92f, scale = 1.0f;
    bool graph = true, memory = true, streaming = true;
    // Optional extra HUD rows. Legacy preferences keep the compact layout.
    bool hud_frame_details = false, hud_memory_details = false, hud_storage_details = false;
    bool fullscreen = false, dlss = true, no_warm_pipelines = false;
    unsigned output_height = 0;
    bool vsync = true;
    UpscaleMode dlss_mode = UpscaleMode::Quality, fsr_mode = UpscaleMode::Automatic;
    bool gpu_debug = false, gpu_dred = false, gpu_serialize = false, frame_stats = false;
    // Normalized [0,1] position of the HUD within its margins.
    float hud_x = 0.0f, hud_y = 0.0f;
    // Unset follows the title's notification hint (bottom-center initially).
    // An explicit choice is shared by launcher and native CLI, not a game override.
    AchievementToastPosition achievement_toast_position = AchievementToastPosition::GameDefault;
    // Global only; shader notices do not follow the title's notification hint.
    AchievementToastPosition shader_notice_position = AchievementToastPosition::TopCenter;
};

UserSettings user_settings_load();
// Initialize before any presenter thread starts. Only explicit overlay edits
// may cross from effective (possibly per-game) settings into saved preferences.
void user_settings_begin_session(const UserSettings& settings);
UserSettings user_settings_current();
bool user_settings_save_edits(const UserSettings& settings);
