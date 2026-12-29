#include "hle/xgameruntime/message_dialog.h"

#include <commctrl.h>
#include <stdio.h>
#include <string.h>

#include <atomic>
#include <string>

#include "hle/input/gameinput.h"
#include "hle/xgameruntime/async.h"

// Task dialogs are only in the common controls a manifest asks for.
#pragma comment(linker, "/manifestdependency:\"type='win32' name='Microsoft.Windows.Common-Controls' "       \
                        "version='6.0.0.0' processorArchitecture='amd64' publicKeyToken='6595b64144ccf1df' " \
                        "language='*'\"")

#define BUTTON_ID 100 // of the first button

namespace {
struct MessageDialog {
    XAsyncBlock* async;
    std::wstring title, content;
    std::wstring buttons[3]; // empty: no such button
    u32 default_button, cancel_button;
    u32 chosen;
    u32 result_size; // what the title reads back; an error dialog has no answer
    std::atomic<bool> cancelled;
    std::atomic<HWND> hwnd;
};

SRWLOCK g_screen = SRWLOCK_INIT; // one dialog at a time
std::atomic<bool> g_open;
const char k_message_identity[] = "XGameUiShowMessageDialogAsync";
const char k_error_identity[] = "XGameUiShowErrorDialogAsync";

std::wstring widen(const char* text) {
    std::wstring out;
    int size = text ? MultiByteToWideChar(CP_UTF8, 0, text, -1, nullptr, 0) : 0;
    if (size > 1) {
        out.resize((usize)size);
        MultiByteToWideChar(CP_UTF8, 0, text, -1, out.data(), size);
        out.pop_back();
    }
    return out;
}

std::wstring button_label(const char* text) {
    std::wstring out;
    for (wchar_t c : widen(text))
        out.append(c == L'&' ? 2 : 1, c); // a single one would underline the next letter
    return out;
}

// The gamepad's buttons for the open dialog: held in it, and still held from before it.
u32 g_held, g_ignored;

// The gamepad as the keys the dialog takes. A key goes in once its button is up again, so that no press
// ends in the title.
void CALLBACK read_gamepad(HWND, UINT, UINT_PTR, DWORD) {
    GiGamepadState pad = gameinput_host_pad_state();
    u32 now = pad.buttons;
    if (pad.left_thumbstick_x > 0.5f)
        now |= GI_BTN_DPAD_RIGHT;
    if (pad.left_thumbstick_x < -0.5f)
        now |= GI_BTN_DPAD_LEFT;
    g_ignored &= now;
    now &= ~g_ignored;
    u32 released = g_held & ~now;
    g_held = now;
    WPARAM key = released & GI_BTN_A            ? VK_RETURN
                 : released & GI_BTN_B          ? VK_ESCAPE
                 : released & GI_BTN_DPAD_RIGHT ? VK_RIGHT
                 : released & GI_BTN_DPAD_LEFT  ? VK_LEFT
                                                : 0;
    if (key)
        PostMessageW(GetFocus(), WM_KEYDOWN, key, 0);
}

HRESULT CALLBACK on_dialog(HWND hwnd, UINT message, WPARAM, LPARAM, LONG_PTR context) {
    MessageDialog* d = (MessageDialog*)context;
    if (message == TDN_CREATED) {
        // Over the title's window, which may be fullscreen.
        SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
        SetForegroundWindow(hwnd);
        SetTimer(hwnd, 1, 16, read_gamepad);
        d->hwnd = hwnd;
        if (d->cancelled)
            PostMessageW(hwnd, TDM_CLICK_BUTTON, IDCANCEL, 0);
    } else if (message == TDN_DESTROYED) {
        d->hwnd = nullptr;
    }
    return S_OK;
}

bool answer_held() {
    for (int key : {VK_RETURN, VK_ESCAPE, VK_SPACE, VK_LBUTTON})
        if (GetAsyncKeyState(key) & 0x8000)
            return true;
    return false;
}

DWORD WINAPI show(void* context) {
    MessageDialog* d = (MessageDialog*)context;
    TASKDIALOG_BUTTON buttons[3];
    TASKDIALOGCONFIG config = {sizeof(config)};
    for (u32 i = 0; i < 3; i++)
        if (!d->buttons[i].empty())
            buttons[config.cButtons++] = {(int)(BUTTON_ID + i), d->buttons[i].c_str()};
    config.pButtons = buttons;
    config.nDefaultButton = (int)(BUTTON_ID + d->default_button);
    // No owner: a dialog waits for its owner's thread, and the title may have that one wait for the dialog.
    config.dwFlags = TDF_ALLOW_DIALOG_CANCELLATION | TDF_SIZE_TO_CONTENT;
    config.pszWindowTitle = L"sludgemu";
    config.pszMainInstruction = d->title.c_str();
    config.pszContent = d->content.c_str();
    config.pfCallback = on_dialog;
    config.lpCallbackData = (LONG_PTR)d;

    HRESULT hr = S_OK;
    int pressed = IDCANCEL;
    AcquireSRWLockExclusive(&g_screen);
    if (!d->cancelled) {
        g_open = true;
        g_held = 0;
        g_ignored = ~0u;
        hr = TaskDialogIndirect(&config, &pressed, nullptr, nullptr);
        // The key or click that answered isn't the title's either.
        while (answer_held())
            Sleep(10);
        g_open = false;
    }
    ReleaseSRWLockExclusive(&g_screen);
    d->chosen = pressed == IDCANCEL ? d->cancel_button : (u32)(pressed - BUTTON_ID);
    if (d->cancelled)
        hr = E_ABORT;
    XAsyncComplete(nullptr, d->async, hr, SUCCEEDED(hr) ? d->result_size : 0);
    return 0;
}

HRESULT CALLBACK dialog_provider(XAsyncOp op, const XAsyncProviderData* data) {
    MessageDialog* d = (MessageDialog*)data->context;
    switch (op) {
    case XASYNC_OP_BEGIN: {
        d->async = data->async;
        HANDLE thread = CreateThread(nullptr, 0, show, d, 0, nullptr);
        if (!thread)
            return HRESULT_FROM_WIN32(GetLastError());
        CloseHandle(thread);
        return S_OK;
    }
    case XASYNC_OP_GET_RESULT:
        memcpy(data->buffer, &d->chosen, sizeof(d->chosen));
        return S_OK;
    case XASYNC_OP_CANCEL:
        d->cancelled = true;
        if (HWND hwnd = d->hwnd)
            PostMessageW(hwnd, TDM_CLICK_BUTTON, IDCANCEL, 0);
        return S_OK;
    case XASYNC_OP_CLEANUP:
        delete d;
        return S_OK;
    default:
        return S_OK;
    }
}

HRESULT begin(XAsyncBlock* async, MessageDialog* d, const char* identity) {
    HRESULT hr = XAsyncBegin(nullptr, async, d, identity, identity, dialog_provider);
    if (FAILED(hr))
        delete d; // never started: no cleanup comes
    return hr;
}
} // namespace

bool message_dialog_open() {
    return g_open;
}

HRESULT WINAPI XGameUiShowMessageDialogAsync(RuntimeSelf, XAsyncBlock* async, const char* title,
                                             const char* content, const char* first, const char* second,
                                             const char* third, u32 default_button, u32 cancel_button) {
    if (!async || !title || !content || default_button > 2 || cancel_button > 2)
        return E_INVALIDARG;
    MessageDialog* d = new MessageDialog{};
    d->title = widen(title);
    d->content = widen(content);
    const char* labels[3] = {first, second, third};
    for (u32 i = 0; i < 3; i++)
        d->buttons[i] = button_label(labels[i]);
    if (d->buttons[0].empty() && d->buttons[1].empty() && d->buttons[2].empty())
        d->buttons[0] = L"OK";
    d->default_button = default_button;
    d->cancel_button = cancel_button;
    d->result_size = sizeof(d->chosen);
    return begin(async, d, k_message_identity);
}

HRESULT WINAPI XGameUiShowMessageDialogResult(RuntimeSelf, XAsyncBlock* async, u32* button) {
    if (!button)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_message_identity, sizeof(*button), button, nullptr);
}

HRESULT WINAPI XGameUiShowErrorDialogAsync(RuntimeSelf, XAsyncBlock* async, HRESULT error,
                                           const char* context) {
    if (!async)
        return E_INVALIDARG;
    MessageDialog* d = new MessageDialog{};
    wchar_t text[512];
    d->title = L"Something went wrong";
    if (FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, (DWORD)error, 0,
                       text, ARRAY_COUNT(text), nullptr))
        d->content = text;
    _snwprintf_s(text, _TRUNCATE, L"Error code: 0x%08X", (u32)error);
    d->content += text;
    if (context && *context)
        d->content += L"\n" + widen(context);
    d->buttons[0] = L"OK";
    return begin(async, d, k_error_identity);
}

HRESULT WINAPI XGameUiShowErrorDialogResult(RuntimeSelf, XAsyncBlock* async) {
    return XAsyncGetStatus(nullptr, async, false);
}
