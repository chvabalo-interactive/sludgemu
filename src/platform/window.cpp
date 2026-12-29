#include "platform/window.h"

#include <stdlib.h>

#include "common/log.h"
#include "common/profile.h"
#include "common/str.h"
#include "gpu/overlay.h"
#include "hle/kernel/overrides.h"
#include "hle/xgameruntime/display_timeout.h"
#include "hle/xgameruntime/message_dialog.h"
#include "hle/xgameruntime/text_entry.h"
#include "hle/xgameruntime/user.h"

#ifdef SLUDGE_RECORD_PROFILE
extern "C" int __llvm_profile_write_file(void); // see CMakeLists.txt
#endif

#define MIN_CLIENT_WIDTH 320
#define MIN_CLIENT_HEIGHT 180

struct Hotkey {
    const char* name;
    WPARAM vk;
};

// F1 is GameInput's menu button, F9 captures dumps, F10 activates the system menu.
static constexpr Hotkey k_hotkeys[] = {
    {"Insert", VK_INSERT}, {"Home", VK_HOME}, {"F2", VK_F2}, {"F3", VK_F3}, {"F4", VK_F4},
    {"F5", VK_F5}, {"F6", VK_F6}, {"F7", VK_F7}, {"F8", VK_F8},
};

static const Hotkey* hotkey(const char* variable, const Hotkey* fallback) {
    const char* value = getenv(variable);
    if (!value || !*value)
        return fallback;
    for (const Hotkey& key : k_hotkeys)
        if (str_ieq(key.name, value))
            return &key;
    return nullptr;
}

struct WindowState {
    wchar_t display_name[256];
    HWND hwnd;
    DWORD thread_id;
    WNDPROC title_proc;
    volatile LONG fullscreen_request; // asked for (main, overlay menu, F11): thread-safe
    bool fullscreen;                  // actually applied; the window thread's own state
    WINDOWPLACEMENT windowed_placement;
    UINT fullscreen_message;
    const Hotkey* overlay_key;
    const Hotkey* settings_key;
    volatile LONG client_width;  // real (host) client area, what the presenter scales to
    volatile LONG client_height;
    volatile LONG guest_width;   // client size the title itself sees (WM_SIZE, GetClientRect)
    volatile LONG guest_height;
};

static WindowState g_window;

void window_init(const wchar_t* display_name) {
    memset(&g_window, 0, sizeof(g_window));
    g_window.windowed_placement.length = sizeof(WINDOWPLACEMENT);
    if (display_name)
        str_copy_w(g_window.display_name, ARRAY_COUNT(g_window.display_name), display_name);
    g_window.fullscreen_message = RegisterWindowMessageW(L"sludgemu.Window.Fullscreen");
    g_window.overlay_key = hotkey("SLUDGE_OVERLAY_KEY", &k_hotkeys[0]);
    g_window.settings_key = hotkey("SLUDGE_SETTINGS_KEY", &k_hotkeys[1]);
    if (!g_window.overlay_key || !g_window.settings_key || g_window.overlay_key == g_window.settings_key) {
        LOG_W("window", "invalid or conflicting shortcuts; using Insert and Home");
        g_window.overlay_key = &k_hotkeys[0];
        g_window.settings_key = &k_hotkeys[1];
    }
}

const char* window_overlay_key_name() { return g_window.overlay_key->name; }
const char* window_settings_key_name() { return g_window.settings_key->name; }

HWND window_main() { return g_window.hwnd; }

void window_client_size(u32* width, u32* height) {
    *width = (u32)g_window.client_width;
    *height = (u32)g_window.client_height;
}

bool window_is_fullscreen() { return InterlockedCompareExchange(&g_window.fullscreen_request, 0, 0) != 0; }

static const DWORD k_windowed_style = WS_OVERLAPPEDWINDOW;

// Window thread only: changes the window's style and placement to match `on`.
static void apply_fullscreen(bool on) {
    HWND hwnd = g_window.hwnd;
    if (!hwnd || on == g_window.fullscreen)
        return;
    DWORD style = (DWORD)GetWindowLongPtrW(hwnd, GWL_STYLE);
    if (on) {
        MONITORINFO mi = {sizeof(mi)};
        if (!GetWindowPlacement(hwnd, &g_window.windowed_placement) ||
            !GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &mi))
            return;
        SetWindowLongPtrW(hwnd, GWL_STYLE, (style & ~k_windowed_style) | WS_POPUP);
        const RECT& r = mi.rcMonitor;
        SetWindowPos(hwnd, HWND_TOP, r.left, r.top, r.right - r.left, r.bottom - r.top,
                     SWP_NOOWNERZORDER | SWP_FRAMECHANGED | SWP_SHOWWINDOW);
        g_window.fullscreen = true;
        LOG_I("window", "entered borderless fullscreen (%ldx%ld)", r.right - r.left, r.bottom - r.top);
    } else {
        SetWindowLongPtrW(hwnd, GWL_STYLE, (style & ~WS_POPUP) | k_windowed_style);
        SetWindowPlacement(hwnd, &g_window.windowed_placement);
        SetWindowPos(hwnd, nullptr, 0, 0, 0, 0,
                     SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        g_window.fullscreen = false;
        LOG_I("window", "left fullscreen");
    }
}

void window_set_fullscreen(bool fullscreen) {
    // The request is the cross-thread state; the window thread applies it. Before the title has
    // created its window there is nothing to apply to, so apply it when the window appears.
    InterlockedExchange(&g_window.fullscreen_request, fullscreen ? 1 : 0);
    HWND hwnd = g_window.hwnd;
    if (!hwnd)
        return;
    if (GetCurrentThreadId() == g_window.thread_id) {
        apply_fullscreen(fullscreen);
        return;
    }
    // Present-thread caller (the overlay menu): SetWindowPos and friends send synchronously to
    // the window thread, which the presenter must never wait on. Post, and let it converge on
    // the latest request.
    if (!g_window.fullscreen_message || !PostMessageW(hwnd, g_window.fullscreen_message, 0, 0))
        LOG_W("window", "cannot post fullscreen change");
}

void window_toggle_fullscreen() { window_set_fullscreen(!window_is_fullscreen()); }

u32 window_refresh_rate() {
    MONITORINFOEXW mi = {};
    mi.cbSize = sizeof(mi);
    DEVMODEW mode = {};
    mode.dmSize = sizeof(mode);
    if (!GetMonitorInfoW(MonitorFromWindow(g_window.hwnd, MONITOR_DEFAULTTOPRIMARY), &mi) ||
        !EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &mode))
        return 60;
    return mode.dmDisplayFrequency;
}

static volatile long g_capture_requests; // F12 presses not taken yet

bool window_take_capture_request() {
    long n = g_capture_requests;
    return n > 0 && InterlockedCompareExchange(&g_capture_requests, n - 1, n) == n;
}

static volatile long g_overlay_toggles;      // Insert presses not taken yet
static volatile long g_overlay_panel_toggles; // Home presses not taken yet

bool window_take_overlay_toggle() {
    long n = g_overlay_toggles;
    return n > 0 && InterlockedCompareExchange(&g_overlay_toggles, n - 1, n) == n;
}

bool window_take_overlay_panel_toggle() {
    long n = g_overlay_panel_toggles;
    return n > 0 && InterlockedCompareExchange(&g_overlay_panel_toggles, n - 1, n) == n;
}

// Text in messages is in the encoding the title registered the window's class with.
static LRESULT call_title_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto call = IsWindowUnicode(hwnd) ? CallWindowProcW : CallWindowProcA;
    return call(g_window.title_proc, hwnd, msg, wp, lp);
}

static LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (g_window.fullscreen_message && msg == g_window.fullscreen_message) {
        apply_fullscreen(window_is_fullscreen());
        return 0;
    }
    switch (msg) {
    case WM_KEYDOWN:
    case WM_SYSKEYDOWN: {
        bool repeat = (lp & (1 << 30)) != 0;
        bool alt = (lp & (1 << 29)) != 0;
        if (!repeat && (wp == VK_F11 || (wp == VK_RETURN && alt && msg == WM_SYSKEYDOWN))) {
            window_toggle_fullscreen();
            return 0;
        }
        if (!repeat && wp == VK_F12) {
            InterlockedIncrement(&g_capture_requests);
            return 0;
        }
        // Overlay hotkeys are ours even while the panel is open (handled before any forwarding).
        if (wp == g_window.overlay_key->vk || wp == g_window.settings_key->vk) {
            if (!repeat)
                InterlockedIncrement(wp == g_window.overlay_key->vk ? &g_overlay_toggles
                                                                    : &g_overlay_panel_toggles);
            return 0;
        }
        break;
    }
    case WM_KEYUP:
    case WM_SYSKEYUP:
        if (wp == g_window.overlay_key->vk || wp == g_window.settings_key->vk)
            return 0;
        break;
    case WM_ACTIVATE:
        if (hwnd == g_window.hwnd)
            display_timeout_set_active(LOWORD(wp) != WA_INACTIVE);
        if (g_local_play.kbm && LOWORD(wp) == WA_INACTIVE)
            ClipCursor(nullptr);
        break;
    case WM_SHOWWINDOW:
        if (wp && window_is_fullscreen() && g_window.fullscreen_message)
            PostMessageW(hwnd, g_window.fullscreen_message, 0, 0);
        break;
    case WM_SYSCHAR:
        if (wp == VK_RETURN)
            return 0; // suppress the Alt+Enter beep
        break;
    case WM_SIZE: {
        InterlockedExchange(&g_window.client_width, LOWORD(lp));
        InterlockedExchange(&g_window.client_height, HIWORD(lp));
        // Host resizes and fullscreen never reach the title: it keeps its own (console) client
        // size, which its swap chain, resolve destinations and viewport math are built around.
        WORD gw = (WORD)g_window.guest_width;
        WORD gh = (WORD)g_window.guest_height;
        if (wp == SIZE_MINIMIZED)
            gw = gh = 0;
        LOG_I("window", "resize: host client %ux%u, title keeps %ux%u", (u32)g_window.client_width,
              (u32)g_window.client_height, (u32)gw, (u32)gh);
        return call_title_proc(hwnd, msg, wp, MAKELPARAM(gw, gh));
    }
    case WM_GETMINMAXINFO: {
        MINMAXINFO* mmi = (MINMAXINFO*)lp;
        RECT r = {0, 0, MIN_CLIENT_WIDTH, MIN_CLIENT_HEIGHT};
        AdjustWindowRectEx(&r, k_windowed_style, FALSE, 0);
        mmi->ptMinTrackSize.x = r.right - r.left;
        mmi->ptMinTrackSize.y = r.bottom - r.top;
        return 0;
    }
    case WM_DESTROY:
        if (hwnd == g_window.hwnd) {
            // Console titles never expect their window to go away; treat it as quitting the game.
            LOG_I("window", "main window destroyed, exiting");
            call_title_proc(hwnd, msg, wp, lp);
            prof_dump_summary("window_destroy");
            // Overlay resources are process-lifetime (gpu/overlay.cpp): exiting now is their teardown.
            log_shutdown();
#ifdef SLUDGE_RECORD_PROFILE
            __llvm_profile_write_file(); // ExitProcess skips the runtime's own exit handler
#endif
            ExitProcess(0);
        }
        break;
    default:
        break;
    }
    if (hwnd == g_window.hwnd && text_entry_message(msg, wp, lp))
        return 0;
    // The key that answered a dialog can still be down, and repeating.
    if (message_dialog_open() && (msg == WM_KEYDOWN || msg == WM_CHAR))
        return 0;
    // Panel open: mouse input is the overlay's (bounded handoff, gpu/overlay.h); the title must
    // not also react to it. Everything else, keys included, still goes to the title.
    if (msg == WM_SETCURSOR && overlay_panel_open()) {
        static HCURSOR arrow; // POD static, lazily set on this (the window) thread only
        if (!arrow)
            arrow = LoadCursorW(nullptr, IDC_ARROW);
        SetCursor(arrow);
        if (g_local_play.kbm)
            ClipCursor(nullptr);
        return TRUE;
    }
    // The console has no cursor. Kept inside, the mouse can't leave the window or click outside it while it
    // plays the title.
    if (msg == WM_SETCURSOR && g_local_play.kbm && hwnd == g_window.hwnd && LOWORD(lp) == HTCLIENT &&
        GetForegroundWindow() == hwnd) {
        RECT client;
        GetClientRect(hwnd, &client);
        MapWindowPoints(hwnd, nullptr, (POINT*)&client, 2);
        ClipCursor(&client);
        SetCursor(nullptr);
        return TRUE;
    }
    if (overlay_panel_open() && overlay_window_message(hwnd, msg, wp, lp))
        return 0;
    return call_title_proc(hwnd, msg, wp, lp);
}

// The client size the title itself sees: the size it asked for, with the same fallback the host
// fit uses. The host window may be smaller; the title must never be told so.
static void guest_client_size(int req_w, int req_h, int* out_w, int* out_h) {
    if (req_w <= 0 || req_h <= 0 || req_w == CW_USEDEFAULT || req_h == CW_USEDEFAULT) {
        req_w = 1920;
        req_h = 1080;
    }
    *out_w = req_w;
    *out_h = req_h;
}

// Picks a windowed client size: the title's requested size, shrunk (keeping aspect) to fit 85%
// of the primary monitor's work area.
static void initial_client_size(int req_w, int req_h, int* out_w, int* out_h) {
    RECT work;
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    int max_w = (work.right - work.left) * 85 / 100;
    int max_h = (work.bottom - work.top) * 85 / 100;
    f64 scale = 1.0;
    if (req_w > max_w)
        scale = (f64)max_w / req_w;
    if (req_h * scale > max_h)
        scale = (f64)max_h / req_h;
    *out_w = (int)(req_w * scale);
    *out_h = (int)(req_h * scale);
}

// `create`: CreateWindowExA or CreateWindowExW, whichever the title called.
template <typename Create, typename Str>
static HWND create_window(Create create, DWORD ex_style, Str class_name, Str window_name, DWORD style, int x,
                          int y, int w, int h, HWND parent, HMENU menu, HINSTANCE instance, LPVOID param) {
    bool top_level = !(style & WS_CHILD) && !parent;
    if (!top_level || g_window.hwnd)
        return create(ex_style, class_name, window_name, style, x, y, w, h, parent, menu, instance, param);

    LOG_I("window", "title creates top-level window: style=0x%08lx ex=0x%08lx %dx%d", style, ex_style, w, h);

    int gw, gh;
    guest_client_size(w, h, &gw, &gh);
    int cw, ch;
    initial_client_size(gw, gh, &cw, &ch);
    DWORD new_style = k_windowed_style | (style & WS_VISIBLE);
    DWORD new_ex = (ex_style & ~(WS_EX_TOPMOST | WS_EX_TOOLWINDOW)) | WS_EX_APPWINDOW;
    // Created at the guest size and hidden, so creation-time messages (WM_SIZE, GetClientRect)
    // already carry the size the title asked for. The host is fitted right after, and the fit's
    // WM_SIZE is rewritten for the title (window_proc), which never sees the host size.
    RECT gr = {0, 0, gw, gh};
    AdjustWindowRectEx(&gr, new_style, FALSE, new_ex);
    HWND hwnd = create(new_ex, class_name, window_name, new_style & ~WS_VISIBLE, 0, 0, gr.right - gr.left,
                       gr.bottom - gr.top, nullptr, menu, instance, param);
    if (!hwnd) {
        LOG_E("window", "cannot create the main window (%lu)", GetLastError());
        return nullptr;
    }
    g_window.hwnd = hwnd;
    g_window.thread_id = GetCurrentThreadId();
    g_window.guest_width = gw;
    g_window.guest_height = gh;
    g_window.title_proc = (WNDPROC)(IsWindowUnicode(hwnd) ? SetWindowLongPtrW : SetWindowLongPtrA)(
        hwnd, GWLP_WNDPROC, (LONG_PTR)&window_proc);
    if (g_window.display_name[0])
        // Straight to the default procedure: titles can register an ANSI class whose procedure hands its
        // messages to DefWindowProcW, which would read the converted text as UTF-16.
        DefWindowProcW(hwnd, WM_SETTEXT, 0, (LPARAM)g_window.display_name);
    RECT r = {0, 0, cw, ch};
    AdjustWindowRectEx(&r, new_style, FALSE, new_ex);
    int ww = r.right - r.left, wh = r.bottom - r.top;
    RECT work;
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    int wx = work.left + ((work.right - work.left) - ww) / 2;
    int wy = work.top + ((work.bottom - work.top) - wh) / 2;
    SetWindowPos(hwnd, nullptr, wx, wy, ww, wh, SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
    RECT cr;
    GetClientRect(hwnd, &cr);
    g_window.client_width = cr.right;
    g_window.client_height = cr.bottom;
    LOG_I("window", "main window %p, guest client %dx%d, host client %ldx%ld", hwnd, gw, gh, cr.right,
          cr.bottom);
    if (style & WS_VISIBLE) {
        ShowWindow(hwnd, SW_SHOWNORMAL);
        if (window_is_fullscreen())
            apply_fullscreen(true);
    }
    return hwnd;
}

static HWND WINAPI hk_CreateWindowExA(DWORD ex_style, LPCSTR class_name, LPCSTR window_name, DWORD style, int x,
                                      int y, int w, int h, HWND parent, HMENU menu, HINSTANCE instance, LPVOID param) {
    return create_window(CreateWindowExA, ex_style, class_name, window_name, style, x, y, w, h, parent, menu,
                         instance, param);
}

static HWND WINAPI hk_CreateWindowExW(DWORD ex_style, LPCWSTR class_name, LPCWSTR window_name, DWORD style,
                                      int x, int y, int w, int h, HWND parent, HMENU menu, HINSTANCE instance,
                                      LPVOID param) {
    return create_window(CreateWindowExW, ex_style, class_name, window_name, style, x, y, w, h, parent, menu,
                         instance, param);
}

static BOOL WINAPI hk_ShowWindow(HWND hwnd, int cmd) {
    // Titles ask for SW_SHOWMAXIMIZED / fullscreen-ish states meant for the console shell.
    if (hwnd == g_window.hwnd &&
        (cmd == SW_SHOWMAXIMIZED || cmd == SW_MAXIMIZE || cmd == SW_SHOWDEFAULT))
        cmd = SW_SHOWNORMAL;
    BOOL prev = ShowWindow(hwnd, cmd);
    // The first ShowWindow call in a process ignores cmd when the parent passed
    // STARTF_USESHOWWINDOW=SW_HIDE; call once more so the title window actually appears.
    if (hwnd == g_window.hwnd && cmd != SW_HIDE && !IsWindowVisible(hwnd)) {
        ShowWindow(hwnd, SW_SHOWNORMAL);
        SetForegroundWindow(hwnd);
    }
    return prev;
}

void window_ensure_visible() {
    HWND hwnd = g_window.hwnd;
    if (hwnd && !IsWindowVisible(hwnd))
        ShowWindowAsync(hwnd, SW_SHOWNORMAL);
}

static BOOL WINAPI hk_GetClientRect(HWND hwnd, LPRECT rect) {
    if (!rect)
        return FALSE;
    // The title's own window reports the guest client size, not the fitted host size.
    if (hwnd && hwnd == g_window.hwnd) {
        rect->left = 0;
        rect->top = 0;
        rect->right = g_window.guest_width;
        rect->bottom = g_window.guest_height;
        return TRUE;
    }
    return GetClientRect(hwnd, rect);
}

const HleExport g_window_overrides[] = {
    HLE_EXPORT_AS(hk_CreateWindowExA, "CreateWindowExA"),
    HLE_EXPORT_AS(hk_CreateWindowExW, "CreateWindowExW"),
    HLE_EXPORT_AS(hk_ShowWindow, "ShowWindow"),
    HLE_EXPORT_AS(hk_GetClientRect, "GetClientRect"),
};
const u32 g_window_override_count = ARRAY_COUNT(g_window_overrides);
