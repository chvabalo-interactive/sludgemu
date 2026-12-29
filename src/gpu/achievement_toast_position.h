#pragma once

#include <optional>
#include <string_view>

// The explicit values are the long-standing guest notification-hint and
// native banner geometry order. GameDefault is local-only: omit the INI key
// rather than passing this sentinel to the guest or desktop wire protocol.
enum class AchievementToastPosition : int {
    GameDefault = -1,
    BottomCenter = 0,
    BottomLeft = 1,
    BottomRight = 2,
    TopCenter = 3,
    TopLeft = 4,
    TopRight = 5,
};

constexpr bool valid_achievement_toast_anchor(unsigned value) {
    return value <= (unsigned)AchievementToastPosition::TopRight;
}

constexpr std::optional<AchievementToastPosition> achievement_toast_position_from_ini(unsigned value) {
    return valid_achievement_toast_anchor(value)
        ? std::optional((AchievementToastPosition)value) : std::nullopt;
}

constexpr unsigned resolve_achievement_toast_position(AchievementToastPosition preference, unsigned title_hint) {
    const unsigned chosen = (unsigned)preference;
    if (valid_achievement_toast_anchor(chosen))
        return chosen;
    return valid_achievement_toast_anchor(title_hint)
        ? title_hint : (unsigned)AchievementToastPosition::BottomCenter;
}

// Exact independent native CLI choices. GUI settings are persisted in the
// shared preferences, never encoded as raw title/host arguments.
constexpr std::optional<AchievementToastPosition> parse_achievement_toast_position(std::wstring_view value) {
    if (value == L"game-default")
        return AchievementToastPosition::GameDefault;
    constexpr std::wstring_view anchors[] = {
        L"bottom-center", L"bottom-left", L"bottom-right",
        L"top-center", L"top-left", L"top-right",
    };
    for (unsigned i = 0; i < sizeof(anchors) / sizeof(anchors[0]); ++i)
        if (value == anchors[i])
            return (AchievementToastPosition)i;
    return std::nullopt;
}
