// GameInput.dll HLE: passes real host input devices (physical gamepads, keyboard, mouse) through
// to Windows' System32 GameInput.dll while also exposing a virtual Xbox Wireless Controller driven
// by live keyboard bindings and HID gamepads (when the title window is focused) and optional
// SLUDGE_PAD_SCRIPT events for deterministic testing.

#include "hle/input/gameinput.h"
#include "hle/input/hid_pad.h"
#include "hle/input/pad_script.h"
#include "hle/xgameruntime/message_dialog.h"
#include "hle/xgameruntime/text_entry.h"
#include "hle/xgameruntime/user.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unknwn.h>

#include "common/array.h"
#include "common/log.h"
#include "common/str.h"
#include "platform/window.h"

namespace {

// --- GameInput ABI definitions (matching Xbox/Windows GameInput.h) -------------------------------

static const HRESULT GI_E_DEVICE_NOT_FOUND = (HRESULT)0x838A0002L;
static const HRESULT GI_E_READING_NOT_FOUND = (HRESULT)0x838A0003L;

static const u32 GI_KIND_KEYBOARD = 0x00000010u;
static const u32 GI_KIND_MOUSE = 0x00000020u;
static const u32 GI_KIND_GAMEPAD = 0x00040000u;
static const u32 GI_KIND_UI_NAVIGATION = 0x01000000u;
static const u32 GI_KIND_VIRTUAL_PAD = GI_KIND_GAMEPAD | GI_KIND_UI_NAVIGATION;

static const u32 GI_STATUS_NO_STATUS = 0x00000000u;
static const u32 GI_STATUS_CONNECTED = 0x00000001u;
static const u32 GI_STATUS_INPUT_ENABLED = 0x00000002u;

static const u32 GI_BLOCKING_ENUMERATION = 2;

// GI_BTN_* button masks are defined in gameinput.h, shared with the pad-script parser.

static const u32 GI_UI_MENU = 0x0001u;
static const u32 GI_UI_VIEW = 0x0002u;
static const u32 GI_UI_ACCEPT = 0x0004u;
static const u32 GI_UI_CANCEL = 0x0008u;
static const u32 GI_UI_UP = 0x0010u;
static const u32 GI_UI_DOWN = 0x0020u;
static const u32 GI_UI_LEFT = 0x0040u;
static const u32 GI_UI_RIGHT = 0x0080u;
static const u32 GI_UI_CONTEXT1 = 0x0100u;
static const u32 GI_UI_CONTEXT2 = 0x0200u;
static const u32 GI_UI_PAGE_LEFT = 0x4000u;
static const u32 GI_UI_PAGE_RIGHT = 0x8000u;

static const GUID k_iid_unknown = {
    0x00000000, 0x0000, 0x0000, {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
static const GUID k_iid_gameinput = {
    0x11be2a7e, 0x4254, 0x445a, {0x9c, 0x09, 0xff, 0xc4, 0x0f, 0x00, 0x69, 0x18}};
static const GUID k_iid_reading = {
    0x2156947a, 0xe1fa, 0x4de0, {0xa3, 0x0b, 0xd8, 0x12, 0x93, 0x1d, 0xbd, 0x8d}};
static const GUID k_iid_device = {
    0x31dd86fb, 0x4c1b, 0x408a, {0x86, 0x8f, 0x43, 0x9b, 0x3c, 0xd4, 0x71, 0x25}};

struct GiUiNavigationState {
    u32 buttons;
};

struct GiRumbleParams {
    f32 low_frequency;
    f32 high_frequency;
    f32 left_trigger;
    f32 right_trigger;
};

struct GiBatteryState {
    f32 charge_rate;
    f32 max_charge_rate;
    f32 remaining_capacity;
    f32 full_charge_capacity;
    s32 status;
};

struct GiString {
    u32 size_in_bytes;
    u32 code_point_count;
    const char* data;
};

struct GiGamepadInfo {
    s32 menu_label;
    s32 view_label;
    s32 a_label;
    s32 b_label;
    s32 x_label;
    s32 y_label;
    s32 dpad_up_label;
    s32 dpad_down_label;
    s32 dpad_left_label;
    s32 dpad_right_label;
    s32 lb_label;
    s32 rb_label;
    s32 ls_label;
    s32 rs_label;
};

struct GiUiNavigationInfo {
    s32 labels[21];
};

struct GiDeviceInfo {
    u32 info_size;
    u16 vendor_id;
    u16 product_id;
    u16 revision_number;
    u8 interface_number;
    u8 collection_number;
    u16 usage_page;
    u16 usage_id;
    u16 hw_major;
    u16 hw_minor;
    u16 hw_build;
    u16 hw_revision;
    u16 fw_major;
    u16 fw_minor;
    u16 fw_build;
    u16 fw_revision;
    u8 device_id[32];
    u8 device_root_id[32];
    s32 device_family;
    u32 capabilities;
    u32 supported_input;
    u32 supported_rumble_motors;
    u32 counts[12];
    const void* input_report_info;
    const void* output_report_info;
    const void* feature_report_info;
    const void* controller_axis_info;
    const void* controller_button_info;
    const void* controller_switch_info;
    const void* keyboard_info;
    const void* mouse_info;
    const void* touch_sensor_info;
    const void* motion_info;
    const void* arcade_stick_info;
    const void* flight_stick_info;
    const GiGamepadInfo* gamepad_info;
    const void* racing_wheel_info;
    const GiUiNavigationInfo* ui_navigation_info;
    const void* force_feedback_motor_info;
    const void* haptic_feedback_motor_info;
    const GiString* display_name;
    const GiString* device_strings;
    const void* device_descriptor_data;
};

static_assert(sizeof(GiGamepadState) == 28, "GiGamepadState size mismatch");
static_assert(sizeof(GiUiNavigationState) == 4, "GiUiNavigationState size mismatch");
static_assert(offsetof(GiDeviceInfo, device_id) == 0x20, "GiDeviceInfo::device_id offset mismatch");
static_assert(sizeof(GiDeviceInfo) == 0x140, "GiDeviceInfo size mismatch");

typedef void(CALLBACK* GiDeviceCallback)(u64 token, void* context, void* device, u64 timestamp,
                                         u32 current_status, u32 previous_status);

// Host IGameInput vtable layout (22 slots, matching GameInput.h).
struct HostGameInput;
struct HostGameInputVtbl {
    HRESULT(WINAPI* QueryInterface)(HostGameInput*, const GUID*, void**);
    ULONG(WINAPI* AddRef)(HostGameInput*);
    ULONG(WINAPI* Release)(HostGameInput*);
    u64(WINAPI* GetCurrentTimestamp)(HostGameInput*);
    HRESULT(WINAPI* GetCurrentReading)(HostGameInput*, u32, void*, void**);
    HRESULT(WINAPI* GetNextReading)(HostGameInput*, void*, u32, void*, void**);
    HRESULT(WINAPI* GetPreviousReading)(HostGameInput*, void*, u32, void*, void**);
    HRESULT(WINAPI* GetTemporalReading)(HostGameInput*, u64, void*, void**);
    HRESULT(WINAPI* RegisterReadingCallback)(HostGameInput*, void*, u32, f32, void*, void*, u64*);
    HRESULT(WINAPI* RegisterDeviceCallback)(HostGameInput*, void*, u32, u32, u32, void*, GiDeviceCallback,
                                            u64*);
    HRESULT(WINAPI* RegisterGuideButtonCallback)(HostGameInput*, void*, void*, void*, u64*);
    HRESULT(WINAPI* RegisterKeyboardLayoutCallback)(HostGameInput*, void*, void*, void*, u64*);
    void(WINAPI* StopCallback)(HostGameInput*, u64);
    bool(WINAPI* UnregisterCallback)(HostGameInput*, u64, u64);
    HRESULT(WINAPI* CreateDispatcher)(HostGameInput*, void**);
    HRESULT(WINAPI* CreateAggregateDevice)(HostGameInput*, u32, void**);
    HRESULT(WINAPI* FindDeviceFromId)(HostGameInput*, const void*, void**);
    HRESULT(WINAPI* FindDeviceFromObject)(HostGameInput*, void*, void**);
    HRESULT(WINAPI* FindDeviceFromPlatformHandle)(HostGameInput*, HANDLE, void**);
    HRESULT(WINAPI* FindDeviceFromPlatformString)(HostGameInput*, LPCWSTR, void**);
    HRESULT(WINAPI* EnableOemDeviceSupport)(HostGameInput*, u16, u16, u8, u8);
    void(WINAPI* SetFocusPolicy)(HostGameInput*, u32);
};

struct HostGameInput {
    const HostGameInputVtbl* vtbl;
};

static bool guid_eq(const GUID& a, const GUID& b) {
    return memcmp(&a, &b, sizeof(GUID)) == 0;
}

// --- Virtual gamepad static metadata -------------------------------------------------------------

static const char k_virtual_gamepad_name_str[] = "Xbox Wireless Controller";
static const GiString k_virtual_gamepad_name = {
    sizeof(k_virtual_gamepad_name_str) - 1,
    sizeof(k_virtual_gamepad_name_str) - 1,
    k_virtual_gamepad_name_str,
};

static const GiGamepadInfo k_virtual_gamepad_info = {
    4,  // Menu
    5,  // View
    7,  // A
    8,  // B
    9,  // X
    10, // Y
    11, // DPadUp
    12, // DPadDown
    13, // DPadLeft
    14, // DPadRight
    15, // LeftShoulder
    18, // RightShoulder
    17, // LeftStickButton
    20, // RightStickButton
};

static const GiUiNavigationInfo k_virtual_ui_nav_info = {{
    4,  5,  7,  8,  11, 12, 13, 14, 9,  10, 0,
    0,  16, 19, 15, 18, 0,  0,  0,  0,  1,
}};

static GiDeviceInfo g_virtual_device_info;

// --- Scripted pad events (SLUDGE_PAD_SCRIPT) -----------------------------------------------------

// PadScriptEvent is defined in pad_script.h.

#define RING_CAPACITY             64
#define TOKEN_SLOTS               32

struct ReadingSnapshot {
    u64 seq;
    u64 timestamp;
    GiGamepadState state;
};

struct CallbackSlot {
    bool in_use;
    u64 token;
    bool has_host;
    u64 host_token;
};

static SRWLOCK g_gi_lock = SRWLOCK_INIT;
static bool g_gi_initialized = false;
static HostGameInput* g_host_gi = nullptr;
static u64 g_start_tick_ms = 0;
static u64 g_qpc_freq = 0;

static PadScript g_pad_script;

static ReadingSnapshot g_ring[RING_CAPACITY];
static u32 g_ring_count = 0;
static u32 g_ring_head = 0; // index of newest entry when g_ring_count > 0
static u64 g_next_seq = 0;

static CallbackSlot g_tokens[TOKEN_SLOTS];
static volatile LONG64 g_next_token_id = 0;
static volatile long g_vpad_read_logged = 0;

static u64 now_us() {
    if (g_host_gi)
        return g_host_gi->vtbl->GetCurrentTimestamp(g_host_gi);
    LARGE_INTEGER ctr = {};
    QueryPerformanceCounter(&ctr);
    u64 freq = g_qpc_freq ? g_qpc_freq : 10000000ull;
    return (u64)ctr.QuadPart * 1000000ull / freq;
}

static void parse_pad_script() {
    DWORD need = GetEnvironmentVariableA("SLUDGE_PAD_SCRIPT", nullptr, 0);
    if (!need)
        return;
    char* raw = (char*)malloc((usize)need);
    if (!raw) {
        LOG_W("input", "pad script allocation failed (%lu bytes)", (unsigned long)need);
        return;
    }
    DWORD len = GetEnvironmentVariableA("SLUDGE_PAD_SCRIPT", raw, need);
    if (!len || len >= need) {
        LOG_W("input", "pad script changed while reading; skipped");
        free(raw);
        return;
    }
    PadScriptParseStats stats = parse_pad_script_source(raw, len, &g_pad_script);
    if (stats.file_status == PAD_SCRIPT_FILE_OPEN_FAILED)
        LOG_W("input", "pad script file could not be opened: %s", raw + 1);
    else if (stats.file_status == PAD_SCRIPT_FILE_READ_FAILED)
        LOG_W("input", "pad script file read failed: %s", raw + 1);
    else if (stats.file_status == PAD_SCRIPT_FILE_TOO_LARGE)
        LOG_W("input", "pad script file exceeds %u KiB: %s", (unsigned)(PAD_SCRIPT_FILE_MAX_BYTES >> 10),
              raw + 1);
    else if (stats.file_status == PAD_SCRIPT_FILE_ALLOC_FAILED)
        LOG_W("input", "pad script file allocation failed: %s", raw + 1);
    else if (stats.file_empty)
        LOG_W("input", "pad script file empty: %s", raw + 1);
    free(raw);
    if (stats.rejected)
        LOG_W("input", "pad script: %u malformed token(s) skipped (first at offset %llu)", stats.rejected,
              (unsigned long long)stats.first_rejected_offset);
    if (stats.capped)
        LOG_W("input", "pad script truncated at %u events (max %u)", g_pad_script.count,
              PAD_SCRIPT_MAX_EVENTS);
    if (stats.alloc_failed)
        LOG_W("input", "pad script: allocation failed; truncated at %u events", g_pad_script.count);
    if (g_pad_script.count)
        LOG_I("input", "pad script loaded: %u scripted button events", g_pad_script.count);
}

static bool key_down(int vk) {
    return !g_local_play.kbm && (GetAsyncKeyState(vk) & 0x8000) != 0;
}

// Takes the kinds of input the title isn't to see out of what it asks for. False if that was all.
static bool visible_kinds(u32* kinds) {
    if (g_local_play.kbm || !(*kinds & (GI_KIND_KEYBOARD | GI_KIND_MOUSE)))
        return true;
    *kinds &= ~(GI_KIND_KEYBOARD | GI_KIND_MOUSE);
    return *kinds != 0;
}

// The kinds the title can read now: the system keyboard takes the keys while it is open.
static bool readable_kinds(u32* kinds) {
    if (text_entry_open() && (*kinds & GI_KIND_KEYBOARD)) {
        *kinds &= ~GI_KIND_KEYBOARD;
        if (!*kinds)
            return false;
    }
    return visible_kinds(kinds);
}

static bool gamepad_state_active(const GiGamepadState& s) {
    return s.buttons != 0 || s.left_trigger != 0.0f || s.right_trigger != 0.0f ||
           s.left_thumbstick_x != 0.0f || s.left_thumbstick_y != 0.0f || s.right_thumbstick_x != 0.0f ||
           s.right_thumbstick_y != 0.0f;
}

// The host's gamepad through GameInput; what `s` was if there is none.
static void read_host_gamepad(GiGamepadState* s) {
    void* reading = nullptr;
    if (g_host_gi &&
        SUCCEEDED(g_host_gi->vtbl->GetCurrentReading(g_host_gi, GI_KIND_GAMEPAD, nullptr, &reading)) &&
        reading) {
        typedef bool(WINAPI * GetGamepadStateFn)(void*, GiGamepadState*);
        typedef ULONG(WINAPI * ReleaseFn)(void*);
        void* const* vtbl = *(void* const* const*)reading;
        GiGamepadState host = {};
        if (((GetGamepadStateFn)vtbl[22])(reading, &host))
            *s = host;
        ((ReleaseFn)vtbl[2])(reading);
    }
}

// The host's GameInput as the title may read it: not while a dialog has the input.
static HostGameInput* readable_host() {
    return message_dialog_open() ? nullptr : g_host_gi;
}

static GiGamepadState sample_live_gamepad_state() {
    GiGamepadState s = {};
    if (message_dialog_open())
        return s;
    HWND main_hwnd = window_main();
    if (main_hwnd && GetForegroundWindow() == main_hwnd) {
        if (key_down(VK_RETURN) || key_down(VK_SPACE))
            s.buttons |= GI_BTN_A;
        if (key_down(VK_ESCAPE) || key_down(VK_BACK))
            s.buttons |= GI_BTN_B;
        if (key_down('X') || key_down('E'))
            s.buttons |= GI_BTN_X;
        if (key_down('Y') || key_down('F'))
            s.buttons |= GI_BTN_Y;
        if (key_down(VK_UP))
            s.buttons |= GI_BTN_DPAD_UP;
        if (key_down(VK_DOWN))
            s.buttons |= GI_BTN_DPAD_DOWN;
        if (key_down(VK_LEFT))
            s.buttons |= GI_BTN_DPAD_LEFT;
        if (key_down(VK_RIGHT))
            s.buttons |= GI_BTN_DPAD_RIGHT;
        if (key_down('Q'))
            s.buttons |= GI_BTN_LB;
        if (key_down('R'))
            s.buttons |= GI_BTN_RB;
        if (key_down('V'))
            s.buttons |= GI_BTN_LS;
        if (key_down('B'))
            s.buttons |= GI_BTN_RS;
        if (key_down('P') || key_down(VK_F1))
            s.buttons |= GI_BTN_MENU;
        if (key_down(VK_TAB))
            s.buttons |= GI_BTN_VIEW;
        if (key_down('W'))
            s.left_thumbstick_y += 1.0f;
        if (key_down('S'))
            s.left_thumbstick_y -= 1.0f;
        if (key_down('D'))
            s.left_thumbstick_x += 1.0f;
        if (key_down('A'))
            s.left_thumbstick_x -= 1.0f;
        if (key_down('I'))
            s.right_thumbstick_y += 1.0f;
        if (key_down('K'))
            s.right_thumbstick_y -= 1.0f;
        if (key_down('L'))
            s.right_thumbstick_x += 1.0f;
        if (key_down('J'))
            s.right_thumbstick_x -= 1.0f;
        if (key_down(VK_LSHIFT))
            s.left_trigger = 1.0f;
        if (key_down(VK_LCONTROL))
            s.right_trigger = 1.0f;
        if (g_local_play.players == 1 && !gamepad_state_active(s))
            s = hid_pad_state();
    }

    if (g_pad_script.count) {
        u64 elapsed = GetTickCount64() - g_start_tick_ms;
        for (u32 i = 0; i < g_pad_script.count; i++) {
            PadScriptEvent& ev = g_pad_script.events[i];
            if (ev.start_ms > elapsed)
                break;
            if (pad_script_event_active(ev, elapsed)) {
                s.buttons |= ev.button_mask;
                if (ev.left_trigger)
                    s.left_trigger = 1.0f;
                if (ev.right_trigger)
                    s.right_trigger = 1.0f;
                s.left_thumbstick_x += ev.left_x;
                s.left_thumbstick_y += ev.left_y;
                s.right_thumbstick_x += ev.right_x;
                s.right_thumbstick_y += ev.right_y;
                if (!ev.logged) {
                    ev.logged = true;
                    LOG_I("input", "pad script: pressing %s at %llu ms (hold %llu ms)", ev.name, elapsed,
                          ev.hold_ms);
                }
            }
        }
        auto clamp_axis = [](float v) { return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v); };
        s.left_thumbstick_x = clamp_axis(s.left_thumbstick_x);
        s.left_thumbstick_y = clamp_axis(s.left_thumbstick_y);
        s.right_thumbstick_x = clamp_axis(s.right_thumbstick_x);
        s.right_thumbstick_y = clamp_axis(s.right_thumbstick_y);
    }

    // Titles keep the gamepad they were first given: when no host pad was connected at startup that is
    // this one, so it follows a host pad connected since while the keyboard is idle.
    if (g_local_play.players == 1 && !gamepad_state_active(s))
        read_host_gamepad(&s);
    return s;
}

// --- Virtual IGameInputDevice (22 vtable slots) --------------------------------------------------

struct VirtualDevice {
    const void* const* vtbl;
};

static VirtualDevice g_virtual_gamepad;

static HRESULT WINAPI vdev_QueryInterface(VirtualDevice* self, const GUID* riid, void** out) {
    if (!out)
        return E_POINTER;
    if (riid && (guid_eq(*riid, k_iid_unknown) || guid_eq(*riid, k_iid_device))) {
        *out = self;
        return S_OK;
    }
    *out = nullptr;
    return E_NOINTERFACE;
}

static ULONG WINAPI vdev_AddRef(VirtualDevice*) { return 1; }
static ULONG WINAPI vdev_Release(VirtualDevice*) { return 1; }
static const GiDeviceInfo* WINAPI vdev_GetDeviceInfo(VirtualDevice*) { return &g_virtual_device_info; }
static u32 WINAPI vdev_GetDeviceStatus(VirtualDevice*) {
    return GI_STATUS_CONNECTED | GI_STATUS_INPUT_ENABLED;
}

static void WINAPI vdev_GetBatteryState(VirtualDevice*, GiBatteryState* state) {
    if (!state)
        return;
    memset(state, 0, sizeof(*state));
    state->remaining_capacity = 1.0f;
    state->full_charge_capacity = 1.0f;
    state->status = 0; // GameInputBatteryNotPresent (wired)
}

static HRESULT WINAPI vdev_CreateForceFeedbackEffect(VirtualDevice*, u32, const void*, void** out) {
    if (out)
        *out = nullptr;
    return E_NOTIMPL;
}
static bool WINAPI vdev_IsForceFeedbackMotorPoweredOn(VirtualDevice*, u32) { return false; }
static void WINAPI vdev_SetForceFeedbackMotorGain(VirtualDevice*, u32, f32) {}
static HRESULT WINAPI vdev_SetHapticMotorState(VirtualDevice*, u32, const void*) { return S_OK; }
static void WINAPI vdev_SetRumbleState(VirtualDevice*, const GiRumbleParams* params) {
    if (params)
        hid_pad_set_rumble(params->low_frequency, params->high_frequency);
    else
        hid_pad_set_rumble(0.0f, 0.0f);
}
static void WINAPI vdev_SetInputSynchronizationState(VirtualDevice*, bool) {}
static void WINAPI vdev_SendInputSynchronizationHint(VirtualDevice*) {}
static void WINAPI vdev_PowerOff(VirtualDevice*) {}
static HRESULT WINAPI vdev_CreateRawDeviceReport(VirtualDevice*, u32, u32, void** out) {
    if (out)
        *out = nullptr;
    return E_NOTIMPL;
}
static HRESULT WINAPI vdev_GetRawDeviceFeature(VirtualDevice*, u32, void** out) {
    if (out)
        *out = nullptr;
    return E_NOTIMPL;
}
static HRESULT WINAPI vdev_SetRawDeviceFeature(VirtualDevice*, void*) { return E_NOTIMPL; }
static HRESULT WINAPI vdev_SendRawDeviceOutput(VirtualDevice*, void*) { return E_NOTIMPL; }
static HRESULT WINAPI vdev_SendRawDeviceOutputWithResponse(VirtualDevice*, void*, void** out) {
    if (out)
        *out = nullptr;
    return E_NOTIMPL;
}
static HRESULT WINAPI vdev_ExecuteRawDeviceIoControl(VirtualDevice*, u32, usize, const void*, usize, void*,
                                                     usize* out_size) {
    if (out_size)
        *out_size = 0;
    return E_NOTIMPL;
}
static bool WINAPI vdev_AcquireExclusiveRawDeviceAccess(VirtualDevice*, u64) { return false; }
static void WINAPI vdev_ReleaseExclusiveRawDeviceAccess(VirtualDevice*) {}

static const void* const k_virtual_device_vtbl[22] = {
    (const void*)&vdev_QueryInterface,
    (const void*)&vdev_AddRef,
    (const void*)&vdev_Release,
    (const void*)&vdev_GetDeviceInfo,
    (const void*)&vdev_GetDeviceStatus,
    (const void*)&vdev_GetBatteryState,
    (const void*)&vdev_CreateForceFeedbackEffect,
    (const void*)&vdev_IsForceFeedbackMotorPoweredOn,
    (const void*)&vdev_SetForceFeedbackMotorGain,
    (const void*)&vdev_SetHapticMotorState,
    (const void*)&vdev_SetRumbleState,
    (const void*)&vdev_SetInputSynchronizationState,
    (const void*)&vdev_SendInputSynchronizationHint,
    (const void*)&vdev_PowerOff,
    (const void*)&vdev_CreateRawDeviceReport,
    (const void*)&vdev_GetRawDeviceFeature,
    (const void*)&vdev_SetRawDeviceFeature,
    (const void*)&vdev_SendRawDeviceOutput,
    (const void*)&vdev_SendRawDeviceOutputWithResponse,
    (const void*)&vdev_ExecuteRawDeviceIoControl,
    (const void*)&vdev_AcquireExclusiveRawDeviceAccess,
    (const void*)&vdev_ReleaseExclusiveRawDeviceAccess,
};

// --- Virtual IGameInputReading (25 vtable slots) -------------------------------------------------

struct VirtualReading {
    const void* const* vtbl;
    volatile LONG refs;
    u64 seq;
    u64 timestamp;
    GiGamepadState state;
    void* host_reading; // referenced only for a neutral physical-device reading
};

static HRESULT WINAPI vread_QueryInterface(VirtualReading* self, const GUID* riid, void** out) {
    if (!out)
        return E_POINTER;
    if (riid && (guid_eq(*riid, k_iid_unknown) || guid_eq(*riid, k_iid_reading))) {
        InterlockedIncrement(&self->refs);
        *out = self;
        return S_OK;
    }
    *out = nullptr;
    return E_NOINTERFACE;
}

static ULONG WINAPI vread_AddRef(VirtualReading* self) {
    return (ULONG)InterlockedIncrement(&self->refs);
}

static ULONG WINAPI vread_Release(VirtualReading* self) {
    LONG r = InterlockedDecrement(&self->refs);
    if (r == 0) {
        if (self->host_reading)
            ((IUnknown*)self->host_reading)->Release();
        free(self);
    }
    return (ULONG)r;
}

static u32 WINAPI vread_GetInputKind(VirtualReading* self) {
    if (self->host_reading) {
        using GetKind = u32(WINAPI*)(void*);
        return ((GetKind)(*(void***)self->host_reading)[3])(self->host_reading) & GI_KIND_VIRTUAL_PAD;
    }
    return GI_KIND_VIRTUAL_PAD;
}
static u64 WINAPI vread_GetSequenceNumber(VirtualReading* self, u32 kind) {
    if (self->host_reading) {
        using GetSeq = u64(WINAPI*)(void*, u32);
        return ((GetSeq)(*(void***)self->host_reading)[4])(self->host_reading, kind);
    }
    return self->seq;
}
static u64 WINAPI vread_GetTimestamp(VirtualReading* self) { return self->timestamp; }
static void WINAPI vread_GetDevice(VirtualReading* self, void** device) {
    if (!device)
        return;
    if (self->host_reading) {
        using GetDevice = void(WINAPI*)(void*, void**);
        ((GetDevice)(*(void***)self->host_reading)[6])(self->host_reading, device);
    } else {
        *device = &g_virtual_gamepad;
    }
}
static bool WINAPI vread_GetRawReport(VirtualReading*, void** report) {
    if (report)
        *report = nullptr;
    return false;
}
static u32 WINAPI vread_GetControllerAxisCount(VirtualReading*) { return 0; }
static u32 WINAPI vread_GetControllerAxisState(VirtualReading*, u32, f32*) { return 0; }
static u32 WINAPI vread_GetControllerButtonCount(VirtualReading*) { return 0; }
static u32 WINAPI vread_GetControllerButtonState(VirtualReading*, u32, bool*) { return 0; }
static u32 WINAPI vread_GetControllerSwitchCount(VirtualReading*) { return 0; }
static u32 WINAPI vread_GetControllerSwitchState(VirtualReading*, u32, u32*) { return 0; }
static u32 WINAPI vread_GetKeyCount(VirtualReading*) { return 0; }
static u32 WINAPI vread_GetKeyState(VirtualReading*, u32, void*) { return 0; }
static bool WINAPI vread_GetMouseState(VirtualReading*, void*) { return false; }
static u32 WINAPI vread_GetTouchCount(VirtualReading*) { return 0; }
static u32 WINAPI vread_GetTouchState(VirtualReading*, u32, void*) { return 0; }
static bool WINAPI vread_GetMotionState(VirtualReading*, void*) { return false; }
static bool WINAPI vread_GetArcadeStickState(VirtualReading*, void*) { return false; }
static bool WINAPI vread_GetFlightStickState(VirtualReading*, void*) { return false; }

static bool WINAPI vread_GetGamepadState(VirtualReading* self, GiGamepadState* state) {
    if (!state)
        return false;
    *state = self->state;
    return true;
}

static bool WINAPI vread_GetRacingWheelState(VirtualReading*, void*) { return false; }

static bool WINAPI vread_GetUiNavigationState(VirtualReading* self, GiUiNavigationState* state) {
    if (!state)
        return false;
    u32 b = self->state.buttons;
    u32 ui = 0;
    if (b & GI_BTN_MENU)
        ui |= GI_UI_MENU;
    if (b & GI_BTN_VIEW)
        ui |= GI_UI_VIEW;
    if (b & GI_BTN_A)
        ui |= GI_UI_ACCEPT;
    if (b & GI_BTN_B)
        ui |= GI_UI_CANCEL;
    if (b & GI_BTN_DPAD_UP)
        ui |= GI_UI_UP;
    if (b & GI_BTN_DPAD_DOWN)
        ui |= GI_UI_DOWN;
    if (b & GI_BTN_DPAD_LEFT)
        ui |= GI_UI_LEFT;
    if (b & GI_BTN_DPAD_RIGHT)
        ui |= GI_UI_RIGHT;
    if (b & GI_BTN_X)
        ui |= GI_UI_CONTEXT1;
    if (b & GI_BTN_Y)
        ui |= GI_UI_CONTEXT2;
    if (b & GI_BTN_LB)
        ui |= GI_UI_PAGE_LEFT;
    if (b & GI_BTN_RB)
        ui |= GI_UI_PAGE_RIGHT;
    state->buttons = ui;
    return true;
}

static const void* const k_virtual_reading_vtbl[25] = {
    (const void*)&vread_QueryInterface,
    (const void*)&vread_AddRef,
    (const void*)&vread_Release,
    (const void*)&vread_GetInputKind,
    (const void*)&vread_GetSequenceNumber,
    (const void*)&vread_GetTimestamp,
    (const void*)&vread_GetDevice,
    (const void*)&vread_GetRawReport,
    (const void*)&vread_GetControllerAxisCount,
    (const void*)&vread_GetControllerAxisState,
    (const void*)&vread_GetControllerButtonCount,
    (const void*)&vread_GetControllerButtonState,
    (const void*)&vread_GetControllerSwitchCount,
    (const void*)&vread_GetControllerSwitchState,
    (const void*)&vread_GetKeyCount,
    (const void*)&vread_GetKeyState,
    (const void*)&vread_GetMouseState,
    (const void*)&vread_GetTouchCount,
    (const void*)&vread_GetTouchState,
    (const void*)&vread_GetMotionState,
    (const void*)&vread_GetArcadeStickState,
    (const void*)&vread_GetFlightStickState,
    (const void*)&vread_GetGamepadState,
    (const void*)&vread_GetRacingWheelState,
    (const void*)&vread_GetUiNavigationState,
};

static bool is_virtual_reading(const void* p) {
    return p && *(const void* const*)p == k_virtual_reading_vtbl;
}

static VirtualReading* make_virtual_reading(const ReadingSnapshot& snap) {
    VirtualReading* r = (VirtualReading*)malloc(sizeof(VirtualReading));
    if (!r)
        return nullptr;
    r->vtbl = k_virtual_reading_vtbl;
    r->refs = 1;
    r->seq = snap.seq;
    r->timestamp = snap.timestamp;
    r->state = snap.state;
    r->host_reading = nullptr;
    return r;
}

// Keep the physical reading's device and sequence identity while returning neutral
// gamepad values to the title. Holding the host reading keeps its device alive.
static HRESULT neutralize_host_reading(HRESULT hr, void** reading) {
    if (FAILED(hr) || !*reading)
        return hr;
    void* host = *reading;
    using GetKind = u32(WINAPI*)(void*);
    if (!(((GetKind)(*(void***)host)[3])(host)&GI_KIND_VIRTUAL_PAD)) {
        ((IUnknown*)host)->Release();
        *reading = nullptr;
        return GI_E_READING_NOT_FOUND;
    }
    using GetTimestamp = u64(WINAPI*)(void*);
    u64 timestamp = ((GetTimestamp)(*(void***)host)[5])(host);
    VirtualReading* neutral = make_virtual_reading({0, timestamp, {}});
    if (!neutral) {
        ((IUnknown*)host)->Release();
        *reading = nullptr;
        return E_OUTOFMEMORY;
    }
    neutral->host_reading = host;
    *reading = neutral;
    return S_OK;
}

// --- Reading ring buffer helpers (call with g_gi_lock held exclusive) ----------------------------

static ReadingSnapshot sample_and_record_locked() {
    GiGamepadState state = sample_live_gamepad_state();
    if (g_ring_count == 0 || memcmp(&state, &g_ring[g_ring_head].state, sizeof(state)) != 0) {
        u32 next_idx = g_ring_count == 0 ? 0 : (g_ring_head + 1) % RING_CAPACITY;
        g_ring_head = next_idx;
        if (g_ring_count < RING_CAPACITY)
            g_ring_count++;
        g_ring[g_ring_head].seq = ++g_next_seq;
        g_ring[g_ring_head].timestamp = now_us();
        g_ring[g_ring_head].state = state;
    }
    return g_ring[g_ring_head];
}

static bool find_snapshot_by_seq_locked(u64 seq, ReadingSnapshot* out) {
    for (u32 i = 0; i < g_ring_count; i++) {
        u32 idx = (g_ring_head + RING_CAPACITY - i) % RING_CAPACITY;
        if (g_ring[idx].seq == seq) {
            *out = g_ring[idx];
            return true;
        }
    }
    return false;
}

// --- Wrapper IGameInput (22 vtable slots) --------------------------------------------------------

struct WrapperGameInput {
    const void* const* vtbl;
};

static WrapperGameInput g_wrapper_gi;

static HRESULT WINAPI gi_QueryInterface(WrapperGameInput* self, const GUID* riid, void** out) {
    if (!out)
        return E_POINTER;
    if (riid && (guid_eq(*riid, k_iid_unknown) || guid_eq(*riid, k_iid_gameinput))) {
        *out = self;
        return S_OK;
    }
    *out = nullptr;
    return E_NOINTERFACE;
}

static ULONG WINAPI gi_AddRef(WrapperGameInput*) { return 1; }
static ULONG WINAPI gi_Release(WrapperGameInput*) { return 1; }
static u64 WINAPI gi_GetCurrentTimestamp(WrapperGameInput*) { return now_us(); }

static HRESULT WINAPI gi_GetCurrentReading(WrapperGameInput*, u32 input_kind, void* device,
                                           void** reading) {
    if (!reading)
        return E_POINTER;
    *reading = nullptr;
    if (!readable_kinds(&input_kind))
        return GI_E_READING_NOT_FOUND;

    if (device == &g_virtual_gamepad) {
        if (!(input_kind & GI_KIND_VIRTUAL_PAD))
            return GI_E_READING_NOT_FOUND;
        AcquireSRWLockExclusive(&g_gi_lock);
        ReadingSnapshot snap = sample_and_record_locked();
        ReleaseSRWLockExclusive(&g_gi_lock);
        if (InterlockedIncrement(&g_vpad_read_logged) == 1)
            LOG_I("input", "GameInput: first GetCurrentReading on virtual Xbox gamepad (kind=0x%x)",
                  input_kind);
        VirtualReading* r = make_virtual_reading(snap);
        if (!r)
            return E_OUTOFMEMORY;
        *reading = r;
        return S_OK;
    }

    if (device != nullptr) {
        if (HostGameInput* host = readable_host())
            return host->vtbl->GetCurrentReading(host, input_kind, device, reading);
        if (g_host_gi && message_dialog_open()) {
            if (!(input_kind & GI_KIND_VIRTUAL_PAD))
                return GI_E_READING_NOT_FOUND;
            HRESULT hr = g_host_gi->vtbl->GetCurrentReading(g_host_gi, input_kind & GI_KIND_VIRTUAL_PAD,
                                                            device, reading);
            return neutralize_host_reading(hr, reading);
        }
        return GI_E_DEVICE_NOT_FOUND;
    }

    if (input_kind & GI_KIND_VIRTUAL_PAD) {
        AcquireSRWLockExclusive(&g_gi_lock);
        ReadingSnapshot snap = sample_and_record_locked();
        ReleaseSRWLockExclusive(&g_gi_lock);
        if (!gamepad_state_active(snap.state) && readable_host()) {
            HRESULT hr = g_host_gi->vtbl->GetCurrentReading(g_host_gi, input_kind, nullptr, reading);
            if (SUCCEEDED(hr) && *reading)
                return hr;
        }
        VirtualReading* r = make_virtual_reading(snap);
        if (!r)
            return E_OUTOFMEMORY;
        *reading = r;
        return S_OK;
    }

    if (HostGameInput* host = readable_host())
        return host->vtbl->GetCurrentReading(host, input_kind, nullptr, reading);
    return GI_E_READING_NOT_FOUND;
}

static HRESULT WINAPI gi_GetNextReading(WrapperGameInput*, void* ref_reading, u32 input_kind,
                                        void* device, void** reading) {
    if (!reading)
        return E_POINTER;
    *reading = nullptr;
    if (!ref_reading)
        return E_INVALIDARG;

    if (!readable_kinds(&input_kind))
        return GI_E_READING_NOT_FOUND;

    if (is_virtual_reading(ref_reading) && ((VirtualReading*)ref_reading)->host_reading) {
        auto* ref = (VirtualReading*)ref_reading;
        if (!g_host_gi)
            return GI_E_READING_NOT_FOUND;
        // Don't replay input accumulated while the dialog was open on its dismissal.
        if (!message_dialog_open()) {
            void* selected = device;
            if (!selected)
                vread_GetDevice(ref, &selected);
            HRESULT hr = g_host_gi->vtbl->GetCurrentReading(g_host_gi, input_kind, selected, reading);
            if (!device && selected)
                ((IUnknown*)selected)->Release();
            return hr;
        }
        ref_reading = ref->host_reading;
    }
    if (!is_virtual_reading(ref_reading) && message_dialog_open() && g_host_gi &&
        (input_kind & GI_KIND_VIRTUAL_PAD)) {
        HRESULT hr = g_host_gi->vtbl->GetNextReading(g_host_gi, ref_reading, input_kind & GI_KIND_VIRTUAL_PAD,
                                                     device, reading);
        return neutralize_host_reading(hr, reading);
    }

    if (is_virtual_reading(ref_reading)) {
        if (!(input_kind & GI_KIND_VIRTUAL_PAD))
            return GI_E_READING_NOT_FOUND;
        const VirtualReading* ref = (const VirtualReading*)ref_reading;
        AcquireSRWLockExclusive(&g_gi_lock);
        sample_and_record_locked();
        ReadingSnapshot snap = {};
        bool found = find_snapshot_by_seq_locked(ref->seq + 1, &snap);
        ReleaseSRWLockExclusive(&g_gi_lock);
        if (!found)
            return GI_E_READING_NOT_FOUND;
        VirtualReading* r = make_virtual_reading(snap);
        if (!r)
            return E_OUTOFMEMORY;
        *reading = r;
        return S_OK;
    }

    if (HostGameInput* host = readable_host())
        return host->vtbl->GetNextReading(host, ref_reading, input_kind, device, reading);
    return GI_E_READING_NOT_FOUND;
}

static HRESULT WINAPI gi_GetPreviousReading(WrapperGameInput*, void* ref_reading, u32 input_kind,
                                            void* device, void** reading) {
    if (!reading)
        return E_POINTER;
    *reading = nullptr;
    if (!ref_reading)
        return E_INVALIDARG;

    if (!readable_kinds(&input_kind))
        return GI_E_READING_NOT_FOUND;

    // A masked host reading has no guest-visible input history during the modal.
    if (is_virtual_reading(ref_reading) && ((VirtualReading*)ref_reading)->host_reading)
        return GI_E_READING_NOT_FOUND;

    if (is_virtual_reading(ref_reading)) {
        if (!(input_kind & GI_KIND_VIRTUAL_PAD))
            return GI_E_READING_NOT_FOUND;
        const VirtualReading* ref = (const VirtualReading*)ref_reading;
        if (ref->seq <= 1)
            return GI_E_READING_NOT_FOUND;
        AcquireSRWLockShared(&g_gi_lock);
        ReadingSnapshot snap = {};
        bool found = find_snapshot_by_seq_locked(ref->seq - 1, &snap);
        ReleaseSRWLockShared(&g_gi_lock);
        if (!found)
            return GI_E_READING_NOT_FOUND;
        VirtualReading* r = make_virtual_reading(snap);
        if (!r)
            return E_OUTOFMEMORY;
        *reading = r;
        return S_OK;
    }

    if (HostGameInput* host = readable_host())
        return host->vtbl->GetPreviousReading(host, ref_reading, input_kind, device, reading);
    return GI_E_READING_NOT_FOUND;
}

static HRESULT WINAPI gi_GetTemporalReading(WrapperGameInput*, u64 timestamp, void* device,
                                            void** reading) {
    if (!reading)
        return E_POINTER;
    *reading = nullptr;
    if (device == &g_virtual_gamepad) {
        AcquireSRWLockExclusive(&g_gi_lock);
        ReadingSnapshot best = sample_and_record_locked();
        for (u32 i = 0; i < g_ring_count; i++) {
            u32 idx = (g_ring_head + RING_CAPACITY - i) % RING_CAPACITY;
            best = g_ring[idx];
            if (best.timestamp <= timestamp)
                break;
        }
        ReleaseSRWLockExclusive(&g_gi_lock);
        VirtualReading* r = make_virtual_reading(best);
        if (!r)
            return E_OUTOFMEMORY;
        *reading = r;
        return S_OK;
    }
    if (HostGameInput* host = readable_host())
        return host->vtbl->GetTemporalReading(host, timestamp, device, reading);
    if (g_host_gi && device && message_dialog_open()) {
        HRESULT hr = g_host_gi->vtbl->GetTemporalReading(g_host_gi, timestamp, device, reading);
        return neutralize_host_reading(hr, reading);
    }
    return GI_E_READING_NOT_FOUND;
}

static u64 register_token(bool has_host, u64 host_token) {
    u64 tok = 0x534C000000000000ull | (u64)InterlockedIncrement64(&g_next_token_id);
    AcquireSRWLockExclusive(&g_gi_lock);
    for (u32 i = 0; i < TOKEN_SLOTS; i++) {
        if (!g_tokens[i].in_use) {
            g_tokens[i] = {true, tok, has_host, host_token};
            ReleaseSRWLockExclusive(&g_gi_lock);
            return tok;
        }
    }
    ReleaseSRWLockExclusive(&g_gi_lock);
    return 0;
}

static void release_token(u64 token) {
    AcquireSRWLockExclusive(&g_gi_lock);
    for (CallbackSlot& s : g_tokens)
        if (s.in_use && s.token == token)
            s = {};
    ReleaseSRWLockExclusive(&g_gi_lock);
}

static void set_host_token(u64 token, u64 host_token) {
    AcquireSRWLockExclusive(&g_gi_lock);
    for (CallbackSlot& s : g_tokens)
        if (s.in_use && s.token == token) {
            s.has_host = true;
            s.host_token = host_token;
        }
    ReleaseSRWLockExclusive(&g_gi_lock);
}

// --- Device callbacks ----------------------------------------------------------------------------
//
// The host calls device callbacks on a thread of its own with its lock held, which registering one takes too.
// Titles share a lock of theirs between a callback and code that registers another: called straight from the
// host, the two wait for each other. So what the host reports is queued, and delivered with no lock held.
// shortcut: reading, guide button and keyboard layout callbacks still come straight from the host; queue them
// too when a title locks in one.

struct DeviceCallback {
    u64 token; // 0: free
    GiDeviceCallback cb;
    void* context;
    bool registering; // its events wait for the registration, which delivers them
    u64 ready_at;     // initial asynchronous events wait until the title can finish registration
};

struct DeviceEvent {
    u64 token;
    void* device; // referenced
    u64 timestamp;
    u32 current;
    u32 previous;
};

// Guards what follows. The host's lock may be held around it, so nothing calls the host inside it.
static SRWLOCK g_device_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_device_delivered = CONDITION_VARIABLE_INIT;
static DeviceCallback g_device_callbacks[TOKEN_SLOTS];
static Array<DeviceEvent> g_device_events;
static u64 g_device_delivering; // the token whose callback the pool runs, or 0
static DWORD g_device_delivery_thread;

static DeviceCallback* find_device_callback_locked(u64 token) {
    for (DeviceCallback& c : g_device_callbacks)
        if (c.token == token)
            return &c;
    return nullptr;
}

// Takes the oldest event of `token`'s, or of any registered callback with 0. Drops those of callbacks gone.
static bool take_device_event_locked(u64 token, DeviceEvent* event, DeviceCallback* callback) {
    for (u32 i = 0; i < g_device_events.count; i++) {
        const DeviceCallback* c = find_device_callback_locked(g_device_events[i].token);
        if (c && (token ? c->token != token : c->registering || GetTickCount64() < c->ready_at))
            continue;
        *event = g_device_events[i];
        *callback = c ? *c : DeviceCallback{};
        g_device_events.count--;
        memmove(&g_device_events[i], &g_device_events[i] + 1,
                (g_device_events.count - i) * sizeof(DeviceEvent));
        return true;
    }
    return false;
}

static void call_device_callback(const DeviceEvent& e, const DeviceCallback& c) {
    if (c.cb)
        c.cb(e.token, c.context, e.device, e.timestamp, e.current, e.previous);
    ((IUnknown*)e.device)->Release();
}

// One pool thread at a time delivers, in order.
static void CALLBACK deliver_device_events(PTP_CALLBACK_INSTANCE, void*) {
    AcquireSRWLockExclusive(&g_device_lock);
    DeviceEvent event;
    DeviceCallback callback;
    while (!g_device_delivering && take_device_event_locked(0, &event, &callback)) {
        g_device_delivering = event.token;
        g_device_delivery_thread = GetCurrentThreadId();
        ReleaseSRWLockExclusive(&g_device_lock);
        call_device_callback(event, callback);
        AcquireSRWLockExclusive(&g_device_lock);
        g_device_delivering = 0;
        WakeAllConditionVariable(&g_device_delivered);
    }
    ReleaseSRWLockExclusive(&g_device_lock);
}

static void schedule_device_events() {
    if (!TrySubmitThreadpoolCallback(deliver_device_events, nullptr, nullptr))
        LOG_E("input", "cannot deliver device callbacks (%lu)", GetLastError());
}

static void CALLBACK host_device_changed(u64, void* token, void* device, u64 timestamp, u32 current,
                                         u32 previous) {
    ((IUnknown*)device)->AddRef();
    AcquireSRWLockExclusive(&g_device_lock);
    g_device_events.push({(u64)token, device, timestamp, current, previous});
    ReleaseSRWLockExclusive(&g_device_lock);
    schedule_device_events();
}

// Keep the virtual connection at the head of the event queue, but allow a title
// time to finish its registration before an asynchronous enumeration reaches it.
static const u64 VIRTUAL_GAMEPAD_FOUND_MS = 100;

static void CALLBACK deliver_initial_events(PTP_CALLBACK_INSTANCE, void* context) {
    const u64 token = (u64)context;
    for (;;) {
        AcquireSRWLockShared(&g_device_lock);
        DeviceCallback* c = find_device_callback_locked(token);
        u64 due = c ? c->ready_at : 0;
        ReleaseSRWLockShared(&g_device_lock);
        u64 now = GetTickCount64();
        if (due <= now)
            break;
        Sleep((DWORD)(due - now));
    }
    deliver_device_events(nullptr, nullptr);
}

// No call of the callback starts after this.
static void remove_device_callback(u64 token) {
    AcquireSRWLockExclusive(&g_device_lock);
    if (DeviceCallback* c = find_device_callback_locked(token))
        *c = {};
    ReleaseSRWLockExclusive(&g_device_lock);
}

// Waits for a call of the callback under way, unless this is it. False if it took longer.
static bool wait_device_callback(u64 token, u64 timeout_us) {
    u64 start = GetTickCount64(), timeout = timeout_us / 1000;
    AcquireSRWLockExclusive(&g_device_lock);
    bool done;
    while (!(done = g_device_delivering != token || g_device_delivery_thread == GetCurrentThreadId())) {
        u64 waited = GetTickCount64() - start;
        if (waited >= timeout)
            break;
        u64 left = timeout - waited;
        SleepConditionVariableSRW(&g_device_delivered, &g_device_lock,
                                  left < INFINITE ? (DWORD)left : INFINITE, 0);
    }
    ReleaseSRWLockExclusive(&g_device_lock);
    return done;
}

static HRESULT WINAPI gi_RegisterReadingCallback(WrapperGameInput*, void* device, u32 input_kind,
                                                 f32 threshold, void* context, void* cb, u64* out_token) {
    if (visible_kinds(&input_kind) && g_host_gi && device != &g_virtual_gamepad) {
        u64 host_tok = 0;
        HRESULT hr = g_host_gi->vtbl->RegisterReadingCallback(g_host_gi, device, input_kind, threshold,
                                                              context, cb, &host_tok);
        if (SUCCEEDED(hr)) {
            u64 tok = register_token(true, host_tok);
            if (!tok) {
                g_host_gi->vtbl->UnregisterCallback(g_host_gi, host_tok, UINT64_MAX);
                return E_OUTOFMEMORY;
            }
            if (out_token)
                *out_token = tok;
        }
        return hr;
    }
    u64 tok = register_token(false, 0);
    if (!tok)
        return E_OUTOFMEMORY;
    if (out_token)
        *out_token = tok;
    return S_OK;
}

static HRESULT WINAPI gi_RegisterDeviceCallback(WrapperGameInput*, void* device, u32 input_kind,
                                                u32 status_filter, u32 enum_kind, void* context,
                                                GiDeviceCallback cb, u64* out_token) {
    if (!cb)
        return E_INVALIDARG;

    u64 tok = register_token(false, 0);
    if (!tok)
        return E_OUTOFMEMORY;
    AcquireSRWLockExclusive(&g_device_lock);
    DeviceCallback* c = find_device_callback_locked(0);
    if (c)
        *c = {tok, cb, context, true, 0};
    ReleaseSRWLockExclusive(&g_device_lock);
    if (!c) {
        release_token(tok);
        return E_OUTOFMEMORY;
    }
    if (out_token)
        *out_token = tok;

    const bool virtual_pad = (device == nullptr || device == &g_virtual_gamepad) &&
                             (input_kind & GI_KIND_VIRTUAL_PAD) && (status_filter & GI_STATUS_CONNECTED) &&
                             enum_kind != 0;
    auto enqueue_virtual = [&] {
        LOG_I("input", "GameInput: reporting virtual Xbox gamepad to device callback (kind=0x%x, enum=%u)",
              input_kind, enum_kind);
        host_device_changed(0, (void*)tok, &g_virtual_gamepad, now_us(),
                            GI_STATUS_CONNECTED | GI_STATUS_INPUT_ENABLED, GI_STATUS_NO_STATUS);
    };
    // A single-player title often keeps the first gamepad forever. Queue the
    // virtual one first, even if a warm host runtime enumerates synchronously.
    if (virtual_pad && g_local_play.players == 1)
        enqueue_virtual();
    u64 host_tok = 0;
    bool has_host = false;
    if (visible_kinds(&input_kind) && g_host_gi && device != &g_virtual_gamepad) {
        has_host = SUCCEEDED(g_host_gi->vtbl->RegisterDeviceCallback(g_host_gi, device, input_kind,
                                                                     status_filter, enum_kind, (void*)tok,
                                                                     host_device_changed, &host_tok));
        if (has_host)
            set_host_token(tok, host_tok);
    }
    if (virtual_pad && g_local_play.players != 1)
        enqueue_virtual();

    AcquireSRWLockExclusive(&g_device_lock);
    // A blocking enumeration's callbacks have run when the registration returns.
    DeviceEvent event;
    DeviceCallback callback;
    while (enum_kind == GI_BLOCKING_ENUMERATION && take_device_event_locked(tok, &event, &callback)) {
        ReleaseSRWLockExclusive(&g_device_lock);
        call_device_callback(event, callback);
        AcquireSRWLockExclusive(&g_device_lock);
    }
    c = find_device_callback_locked(tok);
    HRESULT hr = S_OK;
    if (c) {
        // Use the time of this registration, not the age of the input singleton.
        if (virtual_pad && enum_kind != GI_BLOCKING_ENUMERATION) {
            c->ready_at = GetTickCount64() + VIRTUAL_GAMEPAD_FOUND_MS;
            if (!TrySubmitThreadpoolCallback(deliver_initial_events, (void*)tok, nullptr)) {
                hr = HRESULT_FROM_WIN32(GetLastError());
                *c = {};
            }
        }
        c->registering = false;
    }
    ReleaseSRWLockExclusive(&g_device_lock);
    if (FAILED(hr)) {
        if (has_host)
            g_host_gi->vtbl->UnregisterCallback(g_host_gi, host_tok, UINT64_MAX);
        release_token(tok);
        if (out_token)
            *out_token = 0;
    }
    schedule_device_events();
    if (FAILED(hr))
        return hr;
    return S_OK;
}

static HRESULT WINAPI gi_RegisterGuideButtonCallback(WrapperGameInput*, void* device, void* context,
                                                     void* cb, u64* out_token) {
    if (g_host_gi && device != &g_virtual_gamepad) {
        u64 host_tok = 0;
        HRESULT hr = g_host_gi->vtbl->RegisterGuideButtonCallback(g_host_gi, device, context, cb, &host_tok);
        if (SUCCEEDED(hr)) {
            u64 tok = register_token(true, host_tok);
            if (!tok) {
                g_host_gi->vtbl->UnregisterCallback(g_host_gi, host_tok, UINT64_MAX);
                return E_OUTOFMEMORY;
            }
            if (out_token)
                *out_token = tok;
        }
        return hr;
    }
    u64 tok = register_token(false, 0);
    if (!tok)
        return E_OUTOFMEMORY;
    if (out_token)
        *out_token = tok;
    return S_OK;
}

static HRESULT WINAPI gi_RegisterKeyboardLayoutCallback(WrapperGameInput*, void* device, void* context,
                                                        void* cb, u64* out_token) {
    if (g_host_gi && device != &g_virtual_gamepad) {
        u64 host_tok = 0;
        HRESULT hr =
            g_host_gi->vtbl->RegisterKeyboardLayoutCallback(g_host_gi, device, context, cb, &host_tok);
        if (SUCCEEDED(hr)) {
            u64 tok = register_token(true, host_tok);
            if (!tok) {
                g_host_gi->vtbl->UnregisterCallback(g_host_gi, host_tok, UINT64_MAX);
                return E_OUTOFMEMORY;
            }
            if (out_token)
                *out_token = tok;
        }
        return hr;
    }
    u64 tok = register_token(false, 0);
    if (!tok)
        return E_OUTOFMEMORY;
    if (out_token)
        *out_token = tok;
    return S_OK;
}

static void WINAPI gi_StopCallback(WrapperGameInput*, u64 token) {
    remove_device_callback(token);
    bool has_host = false;
    u64 host_tok = 0;
    AcquireSRWLockShared(&g_gi_lock);
    for (u32 i = 0; i < TOKEN_SLOTS; i++) {
        if (g_tokens[i].in_use && g_tokens[i].token == token) {
            has_host = g_tokens[i].has_host;
            host_tok = g_tokens[i].host_token;
            break;
        }
    }
    ReleaseSRWLockShared(&g_gi_lock);
    if (has_host && g_host_gi)
        g_host_gi->vtbl->StopCallback(g_host_gi, host_tok);
}

static bool WINAPI gi_UnregisterCallback(WrapperGameInput*, u64 token, u64 timeout_us) {
    remove_device_callback(token);
    bool has_host = false;
    u64 host_tok = 0;
    AcquireSRWLockExclusive(&g_gi_lock);
    for (u32 i = 0; i < TOKEN_SLOTS; i++) {
        if (g_tokens[i].in_use && g_tokens[i].token == token) {
            has_host = g_tokens[i].has_host;
            host_tok = g_tokens[i].host_token;
            g_tokens[i].in_use = false;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_gi_lock);
    if (has_host && g_host_gi && !g_host_gi->vtbl->UnregisterCallback(g_host_gi, host_tok, timeout_us))
        return false;
    return wait_device_callback(token, timeout_us);
}

static HRESULT WINAPI gi_CreateDispatcher(WrapperGameInput*, void** out) {
    if (g_host_gi)
        return g_host_gi->vtbl->CreateDispatcher(g_host_gi, out);
    if (out)
        *out = nullptr;
    return E_NOTIMPL;
}

static HRESULT WINAPI gi_CreateAggregateDevice(WrapperGameInput*, u32 kind, void** out) {
    if (!out)
        return E_POINTER;
    if (kind & GI_KIND_VIRTUAL_PAD) {
        *out = &g_virtual_gamepad;
        return S_OK;
    }
    if (visible_kinds(&kind) && g_host_gi)
        return g_host_gi->vtbl->CreateAggregateDevice(g_host_gi, kind, out);
    *out = nullptr;
    return E_NOTIMPL;
}

static HRESULT WINAPI gi_FindDeviceFromId(WrapperGameInput*, const void* id, void** out) {
    if (!out)
        return E_POINTER;
    *out = nullptr;
    if (!id)
        return E_INVALIDARG;
    if (memcmp(id, k_virtual_gamepad_id, sizeof(k_virtual_gamepad_id)) == 0) {
        *out = &g_virtual_gamepad;
        return S_OK;
    }
    if (g_host_gi)
        return g_host_gi->vtbl->FindDeviceFromId(g_host_gi, id, out);
    return GI_E_DEVICE_NOT_FOUND;
}

static HRESULT WINAPI gi_FindDeviceFromObject(WrapperGameInput*, void* obj, void** out) {
    if (g_host_gi)
        return g_host_gi->vtbl->FindDeviceFromObject(g_host_gi, obj, out);
    if (out)
        *out = nullptr;
    return GI_E_DEVICE_NOT_FOUND;
}

static HRESULT WINAPI gi_FindDeviceFromPlatformHandle(WrapperGameInput*, HANDLE h, void** out) {
    if (g_host_gi)
        return g_host_gi->vtbl->FindDeviceFromPlatformHandle(g_host_gi, h, out);
    if (out)
        *out = nullptr;
    return GI_E_DEVICE_NOT_FOUND;
}

static HRESULT WINAPI gi_FindDeviceFromPlatformString(WrapperGameInput*, LPCWSTR s, void** out) {
    if (g_host_gi)
        return g_host_gi->vtbl->FindDeviceFromPlatformString(g_host_gi, s, out);
    if (out)
        *out = nullptr;
    return GI_E_DEVICE_NOT_FOUND;
}

static HRESULT WINAPI gi_EnableOemDeviceSupport(WrapperGameInput*, u16 vid, u16 pid, u8 iface, u8 col) {
    if (g_host_gi)
        return g_host_gi->vtbl->EnableOemDeviceSupport(g_host_gi, vid, pid, iface, col);
    return S_OK;
}

static void WINAPI gi_SetFocusPolicy(WrapperGameInput*, u32 policy) {
    if (g_host_gi)
        g_host_gi->vtbl->SetFocusPolicy(g_host_gi, policy);
}

static const void* const k_wrapper_gi_vtbl[22] = {
    (const void*)&gi_QueryInterface,
    (const void*)&gi_AddRef,
    (const void*)&gi_Release,
    (const void*)&gi_GetCurrentTimestamp,
    (const void*)&gi_GetCurrentReading,
    (const void*)&gi_GetNextReading,
    (const void*)&gi_GetPreviousReading,
    (const void*)&gi_GetTemporalReading,
    (const void*)&gi_RegisterReadingCallback,
    (const void*)&gi_RegisterDeviceCallback,
    (const void*)&gi_RegisterGuideButtonCallback,
    (const void*)&gi_RegisterKeyboardLayoutCallback,
    (const void*)&gi_StopCallback,
    (const void*)&gi_UnregisterCallback,
    (const void*)&gi_CreateDispatcher,
    (const void*)&gi_CreateAggregateDevice,
    (const void*)&gi_FindDeviceFromId,
    (const void*)&gi_FindDeviceFromObject,
    (const void*)&gi_FindDeviceFromPlatformHandle,
    (const void*)&gi_FindDeviceFromPlatformString,
    (const void*)&gi_EnableOemDeviceSupport,
    (const void*)&gi_SetFocusPolicy,
};

// --- Initialization & exported GameInputCreate ---------------------------------------------------

static void init_gameinput_locked() {
    if (g_gi_initialized)
        return;
    g_gi_initialized = true;
    g_start_tick_ms = GetTickCount64();
    LARGE_INTEGER freq = {};
    QueryPerformanceFrequency(&freq);
    g_qpc_freq = (u64)freq.QuadPart;

    g_virtual_gamepad.vtbl = k_virtual_device_vtbl;
    g_wrapper_gi.vtbl = k_wrapper_gi_vtbl;

    memset(&g_virtual_device_info, 0, sizeof(g_virtual_device_info));
    g_virtual_device_info.info_size = sizeof(GiDeviceInfo);
    g_virtual_device_info.vendor_id = 0x045Eu;  // Microsoft
    g_virtual_device_info.product_id = 0x0B12u; // Xbox Wireless Controller (Series X|S)
    g_virtual_device_info.revision_number = 0x0500u;
    memcpy(g_virtual_device_info.device_id, k_virtual_gamepad_id, sizeof(k_virtual_gamepad_id));
    memcpy(g_virtual_device_info.device_root_id, k_virtual_gamepad_id, sizeof(k_virtual_gamepad_id));
    g_virtual_device_info.device_family = 1; // GameInputFamilyXboxOne
    g_virtual_device_info.supported_input = GI_KIND_VIRTUAL_PAD;
    g_virtual_device_info.supported_rumble_motors = 0x0Fu;
    g_virtual_device_info.gamepad_info = &k_virtual_gamepad_info;
    g_virtual_device_info.ui_navigation_info = &k_virtual_ui_nav_info;
    g_virtual_device_info.display_name = &k_virtual_gamepad_name;

    parse_pad_script();
    if (g_local_play.players == 1)
        hid_pad_start();

    HMODULE host_mod = LoadLibraryExW(L"GameInput.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (host_mod) {
        typedef HRESULT(WINAPI* GameInputCreateFn)(HostGameInput**);
        GameInputCreateFn create_fn = (GameInputCreateFn)GetProcAddress(host_mod, "GameInputCreate");
        if (!create_fn)
            create_fn = (GameInputCreateFn)GetProcAddress(host_mod, (LPCSTR)(uintptr_t)1);
        if (create_fn) {
            HostGameInput* host = nullptr;
            HRESULT hr = create_fn(&host);
            if (SUCCEEDED(hr) && host) {
                g_host_gi = host;
                LOG_I("input", "GameInput HLE initialized (host GameInput.dll active + virtual Xbox gamepad)");
            } else {
                LOG_W("input", "host GameInputCreate failed (0x%08lx); using virtual Xbox gamepad only",
                      (unsigned long)hr);
            }
        }
    } else {
        LOG_I("input", "GameInput HLE initialized (virtual Xbox gamepad only)");
    }
}

static void CALLBACK pad_changed(u64, void*, void* device, u64, u32 current, u32) {
    using GetInfo = const GiDeviceInfo*(WINAPI*)(void*);
    auto get_info = (GetInfo)(*(void***)device)[3];
    const GiDeviceInfo* info = get_info(device);
    xuser_gamepad_changed(info->device_id, (current & GI_STATUS_CONNECTED) != 0);
}

static void watch_gamepads() {
    // Process-lifetime host GameInput object. Enumerate already connected devices before returning.
    u64 token;
    HRESULT hr =
        g_host_gi->vtbl->RegisterDeviceCallback(g_host_gi, nullptr, GI_KIND_GAMEPAD, GI_STATUS_CONNECTED,
                                                GI_BLOCKING_ENUMERATION, nullptr, pad_changed, &token);
    if (FAILED(hr))
        LOG_W("input", "GameInput association registration failed (0x%08lx)", (unsigned long)hr);
}

static HRESULT WINAPI hk_GameInputCreate(void** game_input) {
    if (!game_input)
        return E_POINTER;
    AcquireSRWLockExclusive(&g_gi_lock);
    init_gameinput_locked();
    ReleaseSRWLockExclusive(&g_gi_lock);
    // Blocking enumeration may re-enter GameInputCreate through immediate XUser callbacks.
    static volatile LONG watching;
    if (g_local_play.players > 1 && g_host_gi && !InterlockedExchange(&watching, 1))
        watch_gamepads();
    *game_input = &g_wrapper_gi;
    return S_OK;
}

static const HleExport k_gameinput_exports[] = {
    HLE_EXPORT_ORDINAL(hk_GameInputCreate, "GameInputCreate", 1),
};

} // namespace

GiGamepadState gameinput_gamepad_state() {
    AcquireSRWLockExclusive(&g_gi_lock);
    init_gameinput_locked();
    GiGamepadState state = sample_live_gamepad_state();
    ReleaseSRWLockExclusive(&g_gi_lock);
    return state;
}

GiGamepadState gameinput_host_pad_state() {
    AcquireSRWLockExclusive(&g_gi_lock);
    init_gameinput_locked();
    GiGamepadState state = hid_pad_state();
    if (!gamepad_state_active(state))
        read_host_gamepad(&state);
    ReleaseSRWLockExclusive(&g_gi_lock);
    return state;
}

extern const HleModule g_hle_module_gameinput = {"GameInput.dll", k_gameinput_exports,
                                                 ARRAY_COUNT(k_gameinput_exports)};
