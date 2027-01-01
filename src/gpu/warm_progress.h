#pragma once

#include "common/types.h"

// The four warm-up sets, in the order the window shows them. Cached is the later load of
// already compiled pipelines into this process, not one of those sets.
enum class WarmUiSet : u8 {
    None,
    DispatchedCompute,
    DrawnGraphics,
    UnusedCompute,
    UnusedGraphics,
    Cached,
};

enum class WarmUiAction : u8 { Checking, Translating, Creating, Retrying, Loading };

// Heading names the set. Two compute sets must not share a label: the count resets between them.
inline const wchar_t* warm_ui_heading(WarmUiSet set) {
    switch (set) {
    case WarmUiSet::DispatchedCompute:
        return L"Compute the game ran";
    case WarmUiSet::DrawnGraphics:
        return L"Graphics the game drew";
    case WarmUiSet::UnusedCompute:
        return L"Compute not yet run";
    case WarmUiSet::UnusedGraphics:
        return L"Graphics not yet drawn";
    case WarmUiSet::Cached:
        return L"Cached pipelines";
    case WarmUiSet::None:
        break;
    }
    return L"Preparing shaders";
}

inline const wchar_t* warm_ui_action(WarmUiAction action) {
    switch (action) {
    case WarmUiAction::Translating:
        return L"Translating shaders";
    case WarmUiAction::Creating:
        return L"Creating pipelines";
    case WarmUiAction::Retrying:
        return L"Retrying large pipelines";
    case WarmUiAction::Loading:
        return L"Loading into this process";
    case WarmUiAction::Checking:
        break;
    }
    return L"Checking cache";
}
