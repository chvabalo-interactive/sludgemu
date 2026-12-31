#pragma once

#include <stdint.h>

#include "gpu/appearance_theme.h"

// Native UI equivalents of the launcher's semantic colors. Values are sRGB 0xRRGGBB,
// not Win32 COLORREF or ImGui's ImU32; each renderer supplies its own packing/opacity.
struct AppearancePalette {
    uint32_t bg, chrome, panel, popup, secondary, hover, selected;
    uint32_t border, input, muted, accent, ink, fg, sub;
};

namespace appearance_palettes {
inline constexpr AppearancePalette midnight {
    0x121117, 0x0d0c12, 0x201e29, 0x292635, 0x302c3d, 0x3d374d, 0x362c48,
    0x40394f, 0x7a708d, 0xb9b0c7, 0xb4a0f8, 0x1c1533, 0xf4f0fb, 0xe2daef,
};
inline constexpr AppearancePalette xbox_carbon {
    0x101211, 0x0c0e0d, 0x1b201d, 0x222924, 0x28332c, 0x303d34, 0x26382b,
    0x35443a, 0x69786d, 0xaab8ae, 0x65d479, 0x102117, 0xf0f5f1, 0xd9e5dc,
};
inline constexpr AppearancePalette molten {
    0x141414, 0x101010, 0x202020, 0x292929, 0x303030, 0x3a3a3a, 0x362d25,
    0x3b3b3b, 0x737373, 0xb6b6b6, 0xf5a45b, 0x28180a, 0xf3f3f3, 0xe0e0e0,
};
inline constexpr AppearancePalette arctic {
    0x11151c, 0x0b1017, 0x1c2330, 0x242e3c, 0x2a3648, 0x334258, 0x263a50,
    0x344358, 0x6b7e96, 0xafbbcb, 0x7cc4f5, 0x102336, 0xeff5fd, 0xd9e3f0,
};
}

constexpr const AppearancePalette& appearance_palette(AppearanceTheme theme) {
    switch (theme) {
    case AppearanceTheme::XboxCarbon: return appearance_palettes::xbox_carbon;
    case AppearanceTheme::Molten:     return appearance_palettes::molten;
    case AppearanceTheme::Arctic:     return appearance_palettes::arctic;
    case AppearanceTheme::Midnight:   break;
    }
    return appearance_palettes::midnight;
}
