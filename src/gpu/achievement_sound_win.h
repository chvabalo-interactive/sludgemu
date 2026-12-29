#pragma once

#include <windows.h>
#include <array>
#include <algorithm>

#include "gpu/achievement_sound.h"

// One bounded header read at notification start, not a decoder and never
// called from the idle/draw-frame path. Unsupported WAVs keep old behavior.
inline double achievement_pcm_wave_duration(const wchar_t* path) {
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        return 0;
    LARGE_INTEGER size{};
    std::array<u8, 4096> prefix;
    DWORD read = 0;
    const bool success = GetFileSizeEx(file, &size) && size.QuadPart >= 44 &&
        ReadFile(file, prefix.data(), (DWORD)std::min<u64>((u64)size.QuadPart, prefix.size()), &read, nullptr);
    CloseHandle(file);
    return success ? achievement_banner::pcm_wave_duration({prefix.data(), read}, (u64)size.QuadPart) : 0;
}
