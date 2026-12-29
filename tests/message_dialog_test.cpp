// The console's message dialog (hle/xgameruntime/message_dialog), answered with a scripted gamepad.

#include "hle/xgameruntime/message_dialog.h"

#include <atomic>
#include <initializer_list>

#include "hle/input/gameinput.h"
#include "hle/xgameruntime/async.h"
#include "test.h"

static std::atomic<u32> g_buttons;

GiGamepadState gameinput_host_pad_state() {
    return {.buttons = g_buttons};
}

static void press(u32 buttons) {
    for (u32 state : {buttons, 0u}) {
        g_buttons = state;
        Sleep(100); // the dialog reads the gamepad every 16 ms
    }
}

static u32 ask(XAsyncBlock* block, u32 default_button) {
    *block = {};
    HRESULT hr = XGameUiShowMessageDialogAsync(nullptr, block, "sludgemu test", "Closes by itself.", "A & B",
                                               "C", nullptr, default_button, 1);
    CHECK(hr == S_OK);
    for (u32 i = 0; i < 500 && !message_dialog_open(); i++)
        Sleep(10);
    CHECK(message_dialog_open());
    Sleep(300);
    return 0;
}

static u32 answer(XAsyncBlock* block) {
    u32 button = ~0u;
    CHECK(XAsyncGetStatus(nullptr, block, true) == S_OK && !message_dialog_open());
    CHECK(XGameUiShowMessageDialogResult(nullptr, block, &button) == S_OK);
    return button;
}

void test_message_dialog() {
    XAsyncBlock block;
    CHECK(XGameUiShowMessageDialogAsync(nullptr, &block, "", "", nullptr, nullptr, nullptr, 3, 0) ==
          E_INVALIDARG);
    g_buttons = GI_BTN_A; // down since before the dialog: not an answer
    ask(&block, 0);
    g_buttons = 0;
    Sleep(100);
    CHECK(XAsyncGetStatus(nullptr, &block, false) == E_PENDING);
    press(GI_BTN_A);
    CHECK(answer(&block) == 0);
    ask(&block, 0);
    press(GI_BTN_DPAD_RIGHT);
    press(GI_BTN_A);
    CHECK(answer(&block) == 1);
    ask(&block, 0);
    press(GI_BTN_B);
    CHECK(answer(&block) == 1);
    ask(&block, 0);
    XAsyncCancel(nullptr, &block);
    CHECK(XAsyncGetStatus(nullptr, &block, true) == E_ABORT);
}
