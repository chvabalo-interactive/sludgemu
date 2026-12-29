#include "hle/xgameruntime/text_entry.h"

#include <string.h>

#include <atomic>

#include "hle/xgameruntime/async.h"
#include "hle/xgameruntime/user.h"

#define INPUT_SCOPE_PASSWORD 31

static SRWLOCK g_lock = SRWLOCK_INIT;
static TextEntry* g_entry; // the open one; its operation owns it
static std::atomic<bool> g_open;
static const char k_identity[] = "XGameUiShowTextEntryAsync";

bool text_entry_open() {
    return g_open;
}

const TextEntry* text_entry_lock() {
    AcquireSRWLockShared(&g_lock);
    return g_entry;
}

void text_entry_unlock() {
    ReleaseSRWLockShared(&g_lock);
}

static bool continuation(char c) {
    return ((u8)c & 0xC0) == 0x80;
}

static void type_character(TextEntry* e, wchar_t c) {
    if (c == L'\b') {
        if (e->text.empty())
            return;
        while (e->text.size() > 1 && continuation(e->text.back()))
            e->text.pop_back();
        e->text.pop_back();
        e->length--;
        return;
    }
    if (IS_HIGH_SURROGATE(c)) {
        e->high_surrogate = c;
        return;
    }
    wchar_t units[2] = {e->high_surrogate, c};
    e->high_surrogate = 0;
    bool pair = IS_LOW_SURROGATE(c);
    if (c < L' ' || c == 0x7F || (pair && !units[0]) || e->length >= e->max_length)
        return;
    char utf8[4];
    int bytes = WideCharToMultiByte(CP_UTF8, 0, pair ? units : &c, pair ? 2 : 1, utf8, sizeof(utf8), nullptr,
                                    nullptr);
    e->text.append(utf8, (usize)bytes);
    e->length++;
}

bool text_entry_message(UINT msg, WPARAM wp, LPARAM lp) {
    if (!g_open || (msg != WM_CHAR && msg != WM_KEYDOWN && msg != WM_KEYUP))
        return false;
    AcquireSRWLockExclusive(&g_lock);
    TextEntry* e = g_entry;
    bool taken = e && msg != WM_KEYUP; // keys held since before the box opened go up for the title too
    XAsyncBlock* done = nullptr;
    HRESULT result = S_OK;
    usize size = 0;
    if (taken && msg == WM_CHAR) {
        type_character(e, (wchar_t)wp);
    } else if (taken) {
        bool repeat = (lp & (1 << 30)) != 0;
        if (!repeat && (wp == VK_RETURN || wp == VK_ESCAPE))
            e->closing_key = wp;
    } else if (e && wp == e->closing_key) {
        taken = true;
        done = e->async;
        result = wp == VK_RETURN ? S_OK : E_ABORT;
        size = e->text.size() + 1;
        g_entry = nullptr;
        g_open = false;
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (done)
        XAsyncComplete(nullptr, done, result, SUCCEEDED(result) ? size : 0);
    return taken;
}

static HRESULT CALLBACK text_entry_provider(XAsyncOp op, const XAsyncProviderData* data) {
    TextEntry* e = (TextEntry*)data->context;
    HRESULT hr = S_OK;
    switch (op) {
    case XASYNC_OP_BEGIN:
        AcquireSRWLockExclusive(&g_lock);
        if (g_entry) {
            hr = HRESULT_FROM_WIN32(ERROR_BUSY); // one keyboard
        } else {
            g_entry = e;
            g_open = true;
        }
        ReleaseSRWLockExclusive(&g_lock);
        return hr;
    case XASYNC_OP_GET_RESULT:
        memcpy(data->buffer, e->text.c_str(), e->text.size() + 1);
        return S_OK;
    case XASYNC_OP_CANCEL: {
        AcquireSRWLockExclusive(&g_lock);
        bool open = g_entry == e;
        if (open) {
            g_entry = nullptr;
            g_open = false;
        }
        ReleaseSRWLockExclusive(&g_lock);
        if (open)
            XAsyncComplete(nullptr, data->async, E_ABORT, 0);
        return S_OK;
    }
    case XASYNC_OP_CLEANUP:
        delete e;
        return S_OK;
    default:
        return S_OK;
    }
}

HRESULT WINAPI XGameUiShowTextEntryAsync(RuntimeSelf, XAsyncBlock* async, const char* title,
                                         const char* description, const char* text, u32 input_scope,
                                         u32 max_length) {
    if (!async)
        return E_INVALIDARG;
    if (!g_local_play.kbm)
        return E_NOTIMPL; // the keyboard plays the controller
    TextEntry* e = new TextEntry{};
    e->async = async;
    e->title = title ? title : "";
    e->description = description ? description : "";
    e->max_length = max_length;
    e->password = input_scope == INPUT_SCOPE_PASSWORD;
    for (const char* c = text ? text : ""; *c; c++) {
        if (!continuation(*c) && e->length++ == max_length) {
            e->length = max_length;
            break;
        }
        e->text += *c;
    }
    HRESULT hr = XAsyncBegin(nullptr, async, e, k_identity, k_identity, text_entry_provider);
    if (FAILED(hr))
        delete e; // never started: no cleanup comes
    return hr;
}

HRESULT WINAPI XGameUiShowTextEntryResultSize(RuntimeSelf, XAsyncBlock* async, u32* size) {
    if (!size)
        return E_INVALIDARG;
    usize bytes = 0;
    HRESULT hr = XAsyncGetResultSize(nullptr, async, &bytes);
    *size = (u32)bytes;
    return hr;
}

HRESULT WINAPI XGameUiShowTextEntryResult(RuntimeSelf, XAsyncBlock* async, u32 size, char* buffer,
                                          u32* used) {
    if (!buffer)
        return E_INVALIDARG;
    usize bytes = 0;
    HRESULT hr = XAsyncGetResult(nullptr, async, k_identity, size, buffer, &bytes);
    if (used)
        *used = (u32)bytes;
    return hr;
}
