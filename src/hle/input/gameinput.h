#pragma once

#include "common/types.h"
#include "hle/hle.h"

extern const HleModule g_hle_module_gameinput;

// Stable non-zero 32-byte APP_LOCAL_DEVICE_ID for the virtual Xbox gamepad.
const u8* gameinput_virtual_gamepad_id();
