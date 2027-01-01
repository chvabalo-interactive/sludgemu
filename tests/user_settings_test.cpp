#include "gpu/user_settings.h"
#include "gpu/appearance_theme.h"

#include <windows.h>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <utility>

namespace {
int failures;
#define CHECK(test) do { if (!(test)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #test); ++failures; } } while (0)

struct IsolatedSettings {
    wchar_t previous[MAX_PATH]{}, root[MAX_PATH]{}, folder[MAX_PATH]{}, ini[MAX_PATH]{}, theme[MAX_PATH]{};
    bool redirected = false, created = false;

    bool init() {
        wchar_t temp[MAX_PATH]{};
        const DWORD length = GetEnvironmentVariableW(L"LOCALAPPDATA", previous, MAX_PATH);
        const DWORD temp_length = GetTempPathW(MAX_PATH, temp);
        if (length >= MAX_PATH || !temp_length || temp_length >= MAX_PATH ||
            !GetTempFileNameW(temp, L"smu", 0, root) || !DeleteFileW(root) ||
            !CreateDirectoryW(root, nullptr))
            return false;
        created = true;
        if (_snwprintf_s(folder, MAX_PATH, _TRUNCATE, L"%s\\sludgemu", root) < 0 ||
            _snwprintf_s(ini, MAX_PATH, _TRUNCATE, L"%s\\settings.ini", folder) < 0 ||
            _snwprintf_s(theme, MAX_PATH, _TRUNCATE, L"%s\\appearance-theme", folder) < 0 ||
            !CreateDirectoryW(folder, nullptr))
            return false;
        redirected = SetEnvironmentVariableW(L"LOCALAPPDATA", root) != FALSE;
        return redirected;
    }

    ~IsolatedSettings() {
        if (redirected)
            SetEnvironmentVariableW(L"LOCALAPPDATA", previous[0] ? previous : nullptr);
        if (created) {
            DeleteFileW(ini);
            DeleteFileW(theme);
            RemoveDirectoryW(folder);
            RemoveDirectoryW(root);
        }
    }

    void write(const char* body) {
        FILE* file = _wfopen(ini, L"wb");
        CHECK(file);
        if (file) {
            CHECK(std::fputs(body, file) >= 0);
            CHECK(std::fclose(file) == 0);
        }
    }

    void write_theme(std::string_view bytes) {
        FILE* file = _wfopen(theme, L"wb");
        CHECK(file);
        if (file) {
            CHECK(std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size());
            CHECK(std::fclose(file) == 0);
        }
    }

    bool contains_position() {
        FILE* file = _wfopen(ini, L"rb");
        CHECK(file);
        if (!file)
            return false;
        char data[4096]{};
        const size_t n = std::fread(data, 1, sizeof(data) - 1, file);
        std::fclose(file);
        data[n] = 0;
        return std::strstr(data, "achievement_toast_position=") != nullptr;
    }
};
} // namespace

int main() {
    IsolatedSettings temp;
    if (!temp.init()) {
        std::fputs("Could not isolate settings.ini test; refusing to touch real user settings.\n", stderr);
        return 1;
    }
    using Theme = AppearanceTheme;
    CHECK(appearance_theme_load() == Theme::Midnight);
    for (const auto& test : {std::pair{"midnight", Theme::Midnight}, {"xbox-carbon", Theme::XboxCarbon},
                             {"molten", Theme::Molten}, {"arctic", Theme::Arctic}, {"crimson", Theme::Crimson},
                             {"crimson\r\n", Theme::Crimson}, {"Crimson", Theme::Midnight},
                             {"midnight-tinted", Theme::MidnightTinted}, {"midnight-tinted\r\n", Theme::MidnightTinted},
                             {"xbox-carbon-tinted", Theme::XboxCarbonTinted}, {"xbox-carbon-tinted\r\n", Theme::XboxCarbonTinted},
                             {"molten-tinted", Theme::MoltenTinted}, {"molten-tinted\r\n", Theme::MoltenTinted},
                             {"arctic-tinted", Theme::ArcticTinted}, {"arctic-tinted\r\n", Theme::ArcticTinted},
                             {"crimson-tinted", Theme::CrimsonTinted}, {"crimson-tinted\r\n", Theme::CrimsonTinted},
                             {"crimson-tinted\n\n", Theme::Midnight}, {"xbox-carbon-tinted!", Theme::Midnight}, {"arctic\n", Theme::Arctic},
                             {"xbox-carbon\r\n", Theme::XboxCarbon}, {"Arctic", Theme::Midnight},
                             {"arctic\n\n", Theme::Midnight}, {"arctic\r", Theme::Midnight},
                             {"molten012345678901234567890123456789", Theme::Midnight}}) {
        temp.write_theme(test.first);
        CHECK(appearance_theme_load() == test.second);
    }
    temp.write_theme(std::string_view("arctic\0garbage", 14));
    CHECK(appearance_theme_load() == Theme::Midnight);
    temp.write_theme("molten");
    using Position = AchievementToastPosition;
    // Legacy/missing settings retain guest toast hints but default shader notices to top-center.
    UserSettings defaults = user_settings_load();
    CHECK(defaults.achievement_toast_position == Position::GameDefault);
    CHECK(defaults.shader_notice_position == Position::TopCenter);
    temp.write("scale=110\nachievement_toast_position=-1\nachievement_toast_position=6\n"
               "achievement_toast_position=bogus\nachievement_toast_position=2x\n"
               "shader_notice_position=-1\nshader_notice_position=6\n"
               "shader_notice_position=bogus\nshader_notice_position=2x\n");
    UserSettings malformed = user_settings_load();
    CHECK(malformed.achievement_toast_position == Position::GameDefault);
    CHECK(malformed.shader_notice_position == Position::TopCenter);
    CHECK(malformed.scale == 1.10f);

    for (unsigned i = 0; i < 6; ++i) {
        char text[160];
        std::snprintf(text, sizeof(text),
                      "achievement_toast_position=%u\nachievement_toast_position=garbage\n"
                      "shader_notice_position=%u\nshader_notice_position=garbage\n", i, 5 - i);
        temp.write(text);
        UserSettings positions = user_settings_load();
        CHECK(positions.achievement_toast_position == (Position)i);
        CHECK(positions.shader_notice_position == (Position)(5 - i));
    }
    // An effective CLI override is never written back by an unrelated overlay
    // edit; the global user's explicit saved setting survives.
    UserSettings effective = user_settings_load();
    CHECK(effective.achievement_toast_position == Position::TopRight);
    effective.achievement_toast_position = Position::BottomLeft;
    user_settings_begin_session(effective);
    effective.opacity = .81f;
    CHECK(user_settings_save_edits(effective));
    CHECK(user_settings_load().achievement_toast_position == Position::TopRight);

    // Explicit native edits round-trip, including bottom-center (zero).
    effective.achievement_toast_position = Position::BottomCenter;
    CHECK(user_settings_save_edits(effective));
    CHECK(user_settings_load().achievement_toast_position == Position::BottomCenter);
    CHECK(temp.contains_position());

    // Game default is absence, never the private sentinel on disk.
    effective.achievement_toast_position = Position::GameDefault;
    CHECK(user_settings_save_edits(effective));
    CHECK(user_settings_load().achievement_toast_position == Position::GameDefault);
    CHECK(!temp.contains_position());
    CHECK(user_settings_load().shader_notice_position == Position::BottomCenter);

    // In-game edits must preserve a shader notice position changed in the launcher.
    temp.write("shader_notice_position=4\n");
    effective.opacity = .78f;
    CHECK(user_settings_save_edits(effective));
    UserSettings saved = user_settings_load();
    CHECK(saved.shader_notice_position == Position::TopLeft);
    CHECK(saved.opacity == .78f);

    // Existing users retain the exact compact HUD. Only explicit extra metrics are saved.
    temp.write("graph=1\nmemory=1\nstreaming=0\n");
    UserSettings compact = user_settings_load();
    CHECK(!compact.hud_frame_details && !compact.hud_memory_details && !compact.hud_storage_details);
    CHECK(compact.graph && compact.memory && !compact.streaming);
    user_settings_begin_session(compact);
    compact.hud_frame_details = compact.hud_memory_details = compact.hud_storage_details = true;
    CHECK(user_settings_save_edits(compact));
    UserSettings expanded = user_settings_load();
    CHECK(expanded.hud_frame_details && expanded.hud_memory_details && expanded.hud_storage_details);
    CHECK(expanded.graph && expanded.memory && !expanded.streaming);
    // The launcher or another saved preference edit can update fields during a session.
    temp.write("hud_frame_details=1\nhud_memory_details=0\nhud_storage_details=1\n"
               "hud_frame_details=2\nhud_memory_details=garbage\n");
    compact.opacity = .76f;
    CHECK(user_settings_save_edits(compact));
    expanded = user_settings_load();
    CHECK(expanded.hud_frame_details && !expanded.hud_memory_details && expanded.hud_storage_details);
    compact.hud_frame_details = compact.hud_storage_details = false;
    CHECK(user_settings_save_edits(compact));
    expanded = user_settings_load();
    CHECK(!expanded.hud_frame_details && !expanded.hud_memory_details && !expanded.hud_storage_details);
    CHECK(appearance_theme_load() == Theme::Molten); // Native INI saves do not overwrite appearance.
    if (!failures)
        std::puts("native settings: missing/malformed, all six anchors, session override, reset round-trip PASS");
    return failures != 0;
}
