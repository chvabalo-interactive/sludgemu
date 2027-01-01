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
inline constexpr AppearancePalette crimson {
    0x141416, 0x101012, 0x202023, 0x29292d, 0x303035, 0x3b393e, 0x3d252b,
    0x3e3a40, 0x82777e, 0xb9b3b7, 0xf65d69, 0x20070d, 0xf5f2f4, 0xe7dee3,
};
inline constexpr AppearancePalette midnight_tinted {
    0x252039, 0x1b172d, 0x302844, 0x3a3050, 0x42375a, 0x4d4067, 0x493760,
    0x524567, 0x85749d, 0xc8bbdb, 0xc5adff, 0x23143d, 0xf8f4ff, 0xe8dff8,
};
inline constexpr AppearancePalette xbox_carbon_tinted {
    0x203429, 0x17291e, 0x2a4032, 0x324b3a, 0x3a5140, 0x435e4b, 0x30543a,
    0x46614d, 0x7a9880, 0xc0d2c3, 0x83e89e, 0x102c1a, 0xf1faf2, 0xdfede1,
};
inline constexpr AppearancePalette molten_tinted {
    0x36271e, 0x2a1e18, 0x443025, 0x50392b, 0x5b4332, 0x69503b, 0x63412b,
    0x71533c, 0xa58b72, 0xd8c4ac, 0xffc18a, 0x321b09, 0xfff4e8, 0xf3deca,
};
inline constexpr AppearancePalette arctic_tinted {
    0x2a4057, 0x203247, 0x344d65, 0x3e5874, 0x47617a, 0x54708a, 0x3b5f82,
    0x55728b, 0x8ea9c0, 0xccdeeb, 0x9fdcff, 0x142a3d, 0xf2faff, 0xe0eef7,
};
inline constexpr AppearancePalette crimson_tinted {
    0x37232b, 0x2a1a22, 0x462d37, 0x543641, 0x5f3d4a, 0x6b4653, 0x62333e,
    0x734e59, 0xab8791, 0xe4c8ce, 0xff8d98, 0x330e1b, 0xfff3f5, 0xf6e0e5,
};
}

constexpr const AppearancePalette& appearance_palette(AppearanceTheme theme) {
    switch (theme) {
    case AppearanceTheme::XboxCarbon: return appearance_palettes::xbox_carbon;
    case AppearanceTheme::Molten:     return appearance_palettes::molten;
    case AppearanceTheme::Arctic:     return appearance_palettes::arctic;
    case AppearanceTheme::Crimson: return appearance_palettes::crimson;
    case AppearanceTheme::MidnightTinted: return appearance_palettes::midnight_tinted;
    case AppearanceTheme::XboxCarbonTinted: return appearance_palettes::xbox_carbon_tinted;
    case AppearanceTheme::MoltenTinted: return appearance_palettes::molten_tinted;
    case AppearanceTheme::ArcticTinted: return appearance_palettes::arctic_tinted;
    case AppearanceTheme::CrimsonTinted: return appearance_palettes::crimson_tinted;
    case AppearanceTheme::Midnight:   break;
    }
    return appearance_palettes::midnight;
}
