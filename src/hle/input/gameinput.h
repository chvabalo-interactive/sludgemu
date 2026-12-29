#pragma once

#include "common/types.h"
#include "hle/hle.h"

extern const HleModule g_hle_module_gameinput;

// GameInput gamepad button bits (GameInput.h), shared by gameinput.cpp and the pad-script parser.
static const u32 GI_BTN_MENU = 0x0001u;
static const u32 GI_BTN_VIEW = 0x0002u;
static const u32 GI_BTN_A = 0x0004u;
static const u32 GI_BTN_B = 0x0008u;
static const u32 GI_BTN_X = 0x0010u;
static const u32 GI_BTN_Y = 0x0020u;
static const u32 GI_BTN_DPAD_UP = 0x0040u;
static const u32 GI_BTN_DPAD_DOWN = 0x0080u;
static const u32 GI_BTN_DPAD_LEFT = 0x0100u;
static const u32 GI_BTN_DPAD_RIGHT = 0x0200u;
static const u32 GI_BTN_LB = 0x0400u;
static const u32 GI_BTN_RB = 0x0800u;
static const u32 GI_BTN_LS = 0x1000u;
static const u32 GI_BTN_RS = 0x2000u;

struct GiGamepadState {
    u32 buttons;
    f32 left_trigger;
    f32 right_trigger;
    f32 left_thumbstick_x;
    f32 left_thumbstick_y;
    f32 right_thumbstick_x;
    f32 right_thumbstick_y;
};

// What the player holds right now, on whichever of keyboard and pad is in use.
GiGamepadState gameinput_gamepad_state();
// The host's gamepad alone, also while the title may not read it (hle/xgameruntime/message_dialog.h).
GiGamepadState gameinput_host_pad_state();

// Stable non-zero 32-byte APP_LOCAL_DEVICE_ID for the virtual Xbox gamepad.
inline constexpr u8 k_virtual_gamepad_id[32] = {
    'S', 'L', 'U', 'D', 'G', 'E', 'M', 'U', '-', 'V', 'I', 'R', 'T', 'U', 'A', 'L',
    '-', 'G', 'A', 'M', 'E', 'P', 'A', 'D', '-', '0', '0', '0', '0', '0', '0', '1',
};

inline const u8* gameinput_virtual_gamepad_id() {
    return k_virtual_gamepad_id;
}
