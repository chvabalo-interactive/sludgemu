#include "gpu/appearance_theme.h"

#include <windows.h>
#include <string>
#include <string_view>

namespace {
// Same byte contract as launcher/src-tauri/src/appearance_theme.rs: one exact
// ASCII ID, optionally followed by one LF or CRLF. Trailing junk isn't a theme.
constexpr AppearanceTheme parse_theme(std::string_view text) {
    if (text.ends_with("\r\n"))
        text.remove_suffix(2);
    else if (text.ends_with('\n'))
        text.remove_suffix(1);
    if (text == "xbox-carbon")
        return AppearanceTheme::XboxCarbon;
    if (text == "molten")
        return AppearanceTheme::Molten;
    if (text == "arctic")
        return AppearanceTheme::Arctic;
    if (text == "crimson")
        return AppearanceTheme::Crimson;
    if (text == "midnight-tinted")
        return AppearanceTheme::MidnightTinted;
    if (text == "xbox-carbon-tinted")
        return AppearanceTheme::XboxCarbonTinted;
    if (text == "molten-tinted")
        return AppearanceTheme::MoltenTinted;
    if (text == "arctic-tinted")
        return AppearanceTheme::ArcticTinted;
    if (text == "crimson-tinted")
        return AppearanceTheme::CrimsonTinted;
    return AppearanceTheme::Midnight;
}
} // namespace

AppearanceTheme appearance_theme_load() {
    const DWORD capacity = GetEnvironmentVariableW(L"LOCALAPPDATA", nullptr, 0);
    if (!capacity)
        return AppearanceTheme::Midnight;
    std::wstring path(capacity, L'\0');
    const DWORD length = GetEnvironmentVariableW(L"LOCALAPPDATA", path.data(), capacity);
    if (!length || length >= capacity)
        return AppearanceTheme::Midnight;
    path.resize(length);
    path += L"\\sludgemu\\appearance-theme";
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        return AppearanceTheme::Midnight;
    // Longest ID is 18 bytes; allow one LF or CRLF and reject oversized files.
    // Keep the bound identical to the launcher reader.
    char bytes[32];
    DWORD read = 0;
    const bool ok = ReadFile(file, bytes, sizeof(bytes), &read, nullptr) != FALSE;
    CloseHandle(file);
    return ok && read < sizeof(bytes) ? parse_theme({bytes, read}) : AppearanceTheme::Midnight;
}
