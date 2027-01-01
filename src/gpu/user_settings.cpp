#include "gpu/user_settings.h"

#include <windows.h>
#include <stdio.h>
#include <string.h>

namespace {
struct Toggle {
    const char* name;
    bool UserSettings::*field;
};
constexpr Toggle toggles[] = {
    {"graph", &UserSettings::graph}, {"memory", &UserSettings::memory},
    {"vsync", &UserSettings::vsync},
    {"hud_frame_details", &UserSettings::hud_frame_details},
    {"hud_memory_details", &UserSettings::hud_memory_details},
    {"hud_storage_details", &UserSettings::hud_storage_details},
    {"streaming", &UserSettings::streaming}, {"fullscreen", &UserSettings::fullscreen},
    {"dlss", &UserSettings::dlss}, {"no_warm_pipelines", &UserSettings::no_warm_pipelines},
    {"gpu_debug", &UserSettings::gpu_debug}, {"gpu_dred", &UserSettings::gpu_dred},
    {"gpu_serialize", &UserSettings::gpu_serialize}, {"frame_stats", &UserSettings::frame_stats},
};

bool settings_path(wchar_t* path, bool create) {
    wchar_t base[MAX_PATH];
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
    if (!n || n >= MAX_PATH || _snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%s\\sludgemu", base) < 0)
        return false;
    if (create && !CreateDirectoryW(path, nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
        return false;
    return _snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%s\\sludgemu\\settings.ini", base) >= 0;
}

void parse_line(UserSettings& settings, char* line) {
    char* value = strchr(line, '=');
    if (!value)
        return;
    *value++ = 0;
    // Integer percentages avoid dependencies on the title's numeric locale.
    int number = 0;
    size_t digits = strspn(value, "0123456789");
    if (!digits || digits > 4 || value[digits])
        return;
    for (size_t i = 0; i < digits; ++i)
        number = number * 10 + value[i] - '0';
    if (!strcmp(line, "opacity") && number >= 35 && number <= 100)
        settings.opacity = number / 100.0f;
    else if (!strcmp(line, "scale") && number >= 80 && number <= 160)
        settings.scale = number / 100.0f;
    else if (!strcmp(line, "output_height")) {
        for (unsigned height : output_heights)
            if (height == (unsigned)number)
                settings.output_height = height;
    } else if (!strcmp(line, "dlss_mode") && number <= (int)UpscaleMode::UltraPerformance)
        settings.dlss_mode = (UpscaleMode)number;
    else if (!strcmp(line, "fsr_mode") && number <= (int)UpscaleMode::UltraPerformance)
        settings.fsr_mode = (UpscaleMode)number;
    else if (!strcmp(line, "hud_x") && number <= 1000)
        settings.hud_x = number / 1000.0f;
    else if (!strcmp(line, "hud_y") && number <= 1000)
        settings.hud_y = number / 1000.0f;
    else if (!strcmp(line, "achievement_toast_position")) {
        if (const auto position = achievement_toast_position_from_ini((unsigned)number))
            settings.achievement_toast_position = *position;
    } else if (!strcmp(line, "shader_notice_position")) {
        if (const auto position = achievement_toast_position_from_ini((unsigned)number))
            settings.shader_notice_position = *position;
    } else if (number <= 1) {
        for (const Toggle& toggle : toggles)
            if (!strcmp(line, toggle.name))
                settings.*toggle.field = number != 0;
    }
}
} // namespace

UserSettings user_settings_load() {
    UserSettings settings;
    wchar_t path[MAX_PATH];
    if (!settings_path(path, false))
        return settings;
    FILE* file = _wfopen(path, L"rb");
    if (!file)
        return settings;
    char buffer[4096];
    size_t n = fread(buffer, 1, sizeof(buffer), file);
    bool complete = n < sizeof(buffer) && !ferror(file);
    fclose(file);
    if (!complete)
        return settings;
    buffer[n] = 0;
    char* context = nullptr;
    for (char* line = strtok_s(buffer, "\r\n", &context); line; line = strtok_s(nullptr, "\r\n", &context))
        parse_line(settings, line);
    return settings;
}

static bool save_preferences(const UserSettings& settings) {
    wchar_t path[MAX_PATH], temp[MAX_PATH];
    if (!settings_path(path, true) ||
        _snwprintf_s(temp, MAX_PATH, _TRUNCATE, L"%s.%lu.tmp", path, GetCurrentProcessId()) < 0)
        return false;
    FILE* file = _wfopen(temp, L"wb");
    if (!file)
        return false;
    fprintf(file, "opacity=%.0f\nscale=%.0f\n", settings.opacity * 100.0, settings.scale * 100.0);
    fprintf(file, "output_height=%u\n", settings.output_height);
    fprintf(file, "dlss_mode=%d\nfsr_mode=%d\n", (int)settings.dlss_mode, (int)settings.fsr_mode);
    fprintf(file, "hud_x=%.0f\nhud_y=%.0f\n", settings.hud_x * 1000.0, settings.hud_y * 1000.0);
    if (valid_achievement_toast_anchor((unsigned)settings.achievement_toast_position))
        fprintf(file, "achievement_toast_position=%u\n", (unsigned)settings.achievement_toast_position);
    if (valid_achievement_toast_anchor((unsigned)settings.shader_notice_position))
        fprintf(file, "shader_notice_position=%u\n", (unsigned)settings.shader_notice_position);
    for (const Toggle& toggle : toggles)
        fprintf(file, "%s=%d\n", toggle.name, settings.*toggle.field);
    bool ok = !ferror(file);
    if (fclose(file) || !ok || !MoveFileExW(temp, path, MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileW(temp);
        return false;
    }
    return true;
}

static UserSettings current;

void user_settings_begin_session(const UserSettings& settings) {
    current = settings;
}

UserSettings user_settings_current() {
    return current;
}

bool user_settings_save_edits(const UserSettings& settings) {
    UserSettings saved = user_settings_load();
    auto merge = [&](auto field) {
        if (settings.*field != current.*field)
            saved.*field = settings.*field;
    };
    for (const Toggle& toggle : toggles)
        merge(toggle.field);
    merge(&UserSettings::opacity);
    merge(&UserSettings::scale);
    merge(&UserSettings::output_height);
    merge(&UserSettings::dlss_mode);
    merge(&UserSettings::fsr_mode);
    merge(&UserSettings::hud_x);
    merge(&UserSettings::hud_y);
    merge(&UserSettings::achievement_toast_position);
    merge(&UserSettings::shader_notice_position);
    if (!save_preferences(saved))
        return false;
    current = settings;
    return true;
}
