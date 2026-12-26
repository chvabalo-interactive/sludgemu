// Windows.ApplicationModel.Core.CoreApplication and Windows.UI.Core.CoreWindow: how a title of the first
// Xbox One system starts, and its one window.

#include "hle/winrt/winrt.h"

#include <shlwapi.h>
#include <windows.applicationmodel.core.h>
#include <windows.ui.core.h>

#include "hle/hle.h"
#include "hle/xgameruntime/user.h"
#include "loader/loader.h"

using namespace ABI::Windows::ApplicationModel::Activation;
using namespace ABI::Windows::ApplicationModel::Core;
using namespace ABI::Windows::Foundation;
namespace ui = ABI::Windows::UI::Core;

typedef __FIEventHandler_1_IInspectable ObjectHandler;
typedef __FIEventHandler_1_Windows__CApplicationModel__CSuspendingEventArgs SuspendingHandler;
typedef __FITypedEventHandler_2_Windows__CApplicationModel__CCore__CCoreApplicationView_Windows__CApplicationModel__CActivation__CIActivatedEventArgs
    ActivatedHandler;

#define WINDOW_WIDTH  1920
#define WINDOW_HEIGHT 1080

// The console's window interfaces are Windows' without the pointer cursor, capture and touch members.
struct DispatcherInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_HasThreadAccess(boolean* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE ProcessEvents(ui::CoreProcessEventsOption option) = 0;
    virtual HRESULT STDMETHODCALLTYPE RunAsync(ui::CoreDispatcherPriority priority,
                                               ui::IDispatchedHandler* handler, IAsyncAction** action) = 0;
    virtual HRESULT STDMETHODCALLTYPE RunIdleAsync(ui::IIdleDispatchedHandler* handler,
                                                   IAsyncAction** action) = 0;
};

struct WindowInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_Bounds(Rect* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Dispatcher(DispatcherInterface** value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsInputEnabled(boolean* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE set_IsInputEnabled(boolean value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Visible(boolean* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE Activate() = 0;
    virtual HRESULT STDMETHODCALLTYPE Close() = 0;
    virtual HRESULT STDMETHODCALLTYPE GetAsyncKeyState(int key, ui::CoreVirtualKeyStates* state) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetKeyState(int key, ui::CoreVirtualKeyStates* state) = 0;
    WINRT_EVENT_SLOTS(Activated);
    WINRT_EVENT_SLOTS(CharacterReceived);
    WINRT_EVENT_SLOTS(Closed);
    WINRT_EVENT_SLOTS(InputEnabled);
    WINRT_EVENT_SLOTS(KeyDown);
    WINRT_EVENT_SLOTS(KeyUp);
    WINRT_EVENT_SLOTS(PointerMoved);
    WINRT_EVENT_SLOTS(PointerEntered);
    WINRT_EVENT_SLOTS(PointerExited);
    WINRT_EVENT_SLOTS(SizeChanged);
    WINRT_EVENT_SLOTS(VisibilityChanged);
};

MIDL_INTERFACE("4d239005-3c2a-41b1-9022-536bb9cf93b1")
WindowStaticsInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE GetForCurrentThread(WindowInterface * *window) = 0;
};

MIDL_INTERFACE("42a6a529-3cc6-4867-b5b7-6d1faf5325f9")
GpuPolicyInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_DisableKinectGpuReservation(boolean * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE set_DisableKinectGpuReservation(boolean value) = 0;
};

#define RESOURCE_AVAILABILITY_FULL 0
MIDL_INTERFACE("9ff3799e-6e83-468c-a5b0-501ce6bb0fa1")
ResourceAvailabilityInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_ResourceAvailability(int* value) = 0;
    WINRT_EVENT_SLOTS(ResourceAvailabilityChanged);
};

// Key and character events: what was pressed, and how.
struct KeyArgsInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_Key(u32* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_KeyStatus(ui::CorePhysicalKeyStatus* value) = 0;
};

struct KeyArgs : WinRtObject<KeyArgsInterface> {
    u32 m_key;
    ui::CorePhysicalKeyStatus m_status;
    KeyArgs(const wchar_t* name, u32 key, LPARAM lp) : WinRtObject(name), m_key(key), m_status() {
        m_status.RepeatCount = LOWORD(lp);
        m_status.ScanCode = (lp >> 16) & 0xFF;
        m_status.IsExtendedKey = (lp >> 24) & 1;
        m_status.IsMenuKeyDown = (lp >> 29) & 1;
        m_status.WasKeyDown = (lp >> 30) & 1;
        m_status.IsKeyReleased = (lp >> 31) & 1;
    }
    HRESULT STDMETHODCALLTYPE get_Key(u32* value) override {
        *value = m_key;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_KeyStatus(ui::CorePhysicalKeyStatus* value) override {
        *value = m_status;
        return S_OK;
    }
};

struct Dispatcher : WinRtObject<DispatcherInterface> {
    DWORD m_thread = 0;
    Dispatcher() : WinRtObject(L"Windows.UI.Core.CoreDispatcher") {}

    HRESULT STDMETHODCALLTYPE get_HasThreadAccess(boolean* value) override {
        *value = GetCurrentThreadId() == m_thread;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE ProcessEvents(ui::CoreProcessEventsOption option) override {
        // The window exits the process when it closes, so waiting for the title to quit needs no way out.
        bool wait = option == ui::CoreProcessEventsOption_ProcessOneAndAllPending ||
                    option == ui::CoreProcessEventsOption_ProcessUntilQuit;
        bool one = option == ui::CoreProcessEventsOption_ProcessOneIfPresent;
        MSG msg;
        do {
            if (wait)
                WaitMessage();
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
                if (one)
                    return S_OK;
            }
        } while (option == ui::CoreProcessEventsOption_ProcessUntilQuit);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE RunAsync(ui::CoreDispatcherPriority, ui::IDispatchedHandler*,
                                       IAsyncAction**) override {
        return WINRT_NOT_IMPLEMENTED();
    }
    HRESULT STDMETHODCALLTYPE RunIdleAsync(ui::IIdleDispatchedHandler*, IAsyncAction**) override {
        return WINRT_NOT_IMPLEMENTED();
    }
};

struct CoreWindow : WinRtObject<WindowInterface> {
    HWND m_hwnd = nullptr;
    Dispatcher m_dispatcher;
    boolean m_input_enabled = true;
    CoreWindow() : WinRtObject(L"Windows.UI.Core.CoreWindow") {}

    HRESULT STDMETHODCALLTYPE get_Bounds(Rect* value) override {
        *value = {0, 0, WINDOW_WIDTH, WINDOW_HEIGHT};
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_Dispatcher(DispatcherInterface** value) override {
        m_dispatcher.AddRef();
        *value = &m_dispatcher;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_IsInputEnabled(boolean* value) override {
        *value = m_input_enabled;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE set_IsInputEnabled(boolean value) override {
        m_input_enabled = value;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_Visible(boolean* value) override {
        *value = IsWindowVisible(m_hwnd) != 0;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Activate() override {
        typedef BOOL(WINAPI * Fn)(HWND, int);
        ((Fn)hle_find_host_override("ShowWindow"))(m_hwnd, SW_SHOWNORMAL);
        // On the console a title keeps its focus until the shell takes over, which never happens here.
        raise(VisibilityChanged,
              new WinRtValue<boolean>(L"Windows.UI.Core.VisibilityChangedEventArgs", true));
        raise(Activated, new WinRtValue<int>(L"Windows.UI.Core.WindowActivatedEventArgs",
                                             ui::CoreWindowActivationState_CodeActivated));
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Close() override {
        DestroyWindow(m_hwnd);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetAsyncKeyState(int key, ui::CoreVirtualKeyStates* state) override {
        *state = key_states(::GetAsyncKeyState(key));
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetKeyState(int key, ui::CoreVirtualKeyStates* state) override {
        *state = key_states(::GetKeyState(key));
        return S_OK;
    }
    WINRT_EVENT(Activated)
    WINRT_EVENT(CharacterReceived)
    WINRT_EVENT(Closed)
    WINRT_EVENT(InputEnabled)
    WINRT_EVENT(KeyDown)
    WINRT_EVENT(KeyUp)
    WINRT_EVENT(PointerMoved)
    WINRT_EVENT(PointerEntered)
    WINRT_EVENT(PointerExited)
    WINRT_EVENT(SizeChanged)
    WINRT_EVENT(VisibilityChanged)

    static ui::CoreVirtualKeyStates key_states(SHORT host) {
        if (!g_local_play.kbm)
            return ui::CoreVirtualKeyStates_None;
        return (ui::CoreVirtualKeyStates)((host < 0 ? ui::CoreVirtualKeyStates_Down : 0) |
                                          ((host & 1) ? ui::CoreVirtualKeyStates_Locked : 0));
    }
    void raise(WinRtEvent& event, IInspectable* args) { // takes over the reference to `args`
        event.InvokeAll(this, args);
        args->Release();
    }
};

static CoreWindow g_core_window;

#define WM_FULL_RESOURCES (WM_APP + 0) // see Application::Run

static void raise_resource_availability();

static LRESULT CALLBACK core_window_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    CoreWindow& w = g_core_window;
    if (msg == WM_FULL_RESOURCES)
        raise_resource_availability();
    if (!g_local_play.kbm)
        return DefWindowProcW(hwnd, msg, wp, lp);
    switch (msg) {
    case WM_KEYDOWN:
    case WM_SYSKEYDOWN:
        w.raise(w.KeyDown, new KeyArgs(L"Windows.UI.Core.KeyEventArgs", (u32)wp, lp));
        break;
    case WM_KEYUP:
    case WM_SYSKEYUP:
        w.raise(w.KeyUp, new KeyArgs(L"Windows.UI.Core.KeyEventArgs", (u32)wp, lp));
        break;
    case WM_CHAR:
        w.raise(w.CharacterReceived, new KeyArgs(L"Windows.UI.Core.CharacterReceivedEventArgs", (u32)wp, lp));
        break;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static bool core_window_create() {
    WNDCLASSEXW wc = {sizeof(wc)};
    wc.lpfnWndProc = core_window_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = L"sludgemu.CoreWindow";
    RegisterClassExW(&wc);
    typedef HWND(WINAPI * Fn)(DWORD, LPCWSTR, LPCWSTR, DWORD, int, int, int, int, HWND, HMENU, HINSTANCE,
                              LPVOID);
    g_core_window.m_dispatcher.m_thread = GetCurrentThreadId();
    g_core_window.m_hwnd = ((Fn)hle_find_host_override("CreateWindowExW"))(
        0, wc.lpszClassName, L"", WS_OVERLAPPEDWINDOW, 0, 0, WINDOW_WIDTH, WINDOW_HEIGHT, nullptr, nullptr,
        wc.hInstance, nullptr);
    return g_core_window.m_hwnd != nullptr;
}

struct WindowStatics : WinRtObject<WindowStaticsInterface> {
    WindowStatics() : WinRtObject(L"Windows.UI.Core.CoreWindow") {}
    HRESULT STDMETHODCALLTYPE GetForCurrentThread(WindowInterface** window) override {
        *window = nullptr;
        if (g_core_window.m_dispatcher.m_thread == GetCurrentThreadId()) {
            g_core_window.AddRef();
            *window = &g_core_window;
        }
        return S_OK;
    }
};

struct ApplicationView : WinRtObject<ICoreApplicationView> {
    WinRtEvent m_activated;
    ApplicationView() : WinRtObject(L"Windows.ApplicationModel.Core.CoreApplicationView") {}
    HRESULT STDMETHODCALLTYPE get_CoreWindow(ui::ICoreWindow** value) override {
        g_core_window.AddRef();
        *value = (ui::ICoreWindow*)&g_core_window;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE add_Activated(ActivatedHandler* handler,
                                            EventRegistrationToken* token) override {
        return m_activated.Add((WinRtHandler*)handler, token);
    }
    HRESULT STDMETHODCALLTYPE remove_Activated(EventRegistrationToken token) override {
        return m_activated.Remove(token);
    }
    HRESULT STDMETHODCALLTYPE get_IsMain(boolean* value) override {
        *value = true;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_IsHosted(boolean* value) override {
        *value = false;
        return S_OK;
    }
};

static ApplicationView g_view;

// The app was launched, as opposed to opened by a link or an invite.
MIDL_INTERFACE("fbc93e26-a14a-4b4f-82b0-33bed920af52")
LaunchArgsInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_Arguments(HSTRING * value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_TileId(HSTRING * value) = 0;
};

struct LaunchArgs : WinRtObject<LaunchArgsInterface> {
    struct Activated : WinRtObject<IActivatedEventArgs> {
        Activated()
            : WinRtObject(L"Windows.ApplicationModel.Activation.LaunchActivatedEventArgs",
                          __uuidof(IActivatedEventArgs)) {}
        HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override;
        HRESULT STDMETHODCALLTYPE get_Kind(ActivationKind* value) override {
            *value = ActivationKind_Launch;
            return S_OK;
        }
        HRESULT STDMETHODCALLTYPE get_PreviousExecutionState(ApplicationExecutionState* value) override {
            *value = ApplicationExecutionState_NotRunning;
            return S_OK;
        }
        HRESULT STDMETHODCALLTYPE get_SplashScreen(ISplashScreen**) override {
            return WINRT_NOT_IMPLEMENTED();
        }
    };
    LaunchArgs()
        : WinRtObject(L"Windows.ApplicationModel.Activation.LaunchActivatedEventArgs",
                      __uuidof(LaunchArgsInterface)) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override;
    HRESULT STDMETHODCALLTYPE get_Arguments(HSTRING* value) override {
        const wchar_t* args = PathGetArgsW(g_loader.command_line_w());
        return WindowsCreateString(args, (UINT32)wcslen(args), value);
    }
    HRESULT STDMETHODCALLTYPE get_TileId(HSTRING* value) override {
        *value = nullptr; // the empty string
        return S_OK;
    }
};

static LaunchArgs g_launch_args;
static LaunchArgs::Activated g_activated_args;

HRESULT STDMETHODCALLTYPE LaunchArgs::QueryInterface(REFIID iid, void** out) {
    return iid == __uuidof(LaunchArgsInterface) ? WinRtObject::QueryInterface(iid, out)
                                                : g_activated_args.QueryInterface(iid, out);
}

HRESULT STDMETHODCALLTYPE LaunchArgs::Activated::QueryInterface(REFIID iid, void** out) {
    return iid == __uuidof(LaunchArgsInterface) ? g_launch_args.QueryInterface(iid, out)
                                                : WinRtObject::QueryInterface(iid, out);
}

struct Application : WinRtObject<ICoreApplication> {
    WinRtEvent m_suspending;
    WinRtEvent m_resuming;
    Application() : WinRtObject(L"Windows.ApplicationModel.Core.CoreApplication") {}

    HRESULT STDMETHODCALLTYPE get_Id(HSTRING* value) override { return WINRT_NOT_IMPLEMENTED(); }
    HRESULT STDMETHODCALLTYPE add_Suspending(SuspendingHandler* handler,
                                             EventRegistrationToken* token) override {
        return m_suspending.Add((WinRtHandler*)handler, token);
    }
    HRESULT STDMETHODCALLTYPE remove_Suspending(EventRegistrationToken token) override {
        return m_suspending.Remove(token);
    }
    HRESULT STDMETHODCALLTYPE add_Resuming(ObjectHandler* handler, EventRegistrationToken* token) override {
        return m_resuming.Add((WinRtHandler*)handler, token);
    }
    HRESULT STDMETHODCALLTYPE remove_Resuming(EventRegistrationToken token) override {
        return m_resuming.Remove(token);
    }
    HRESULT STDMETHODCALLTYPE get_Properties(Collections::IPropertySet** value) override {
        return WINRT_NOT_IMPLEMENTED();
    }
    HRESULT STDMETHODCALLTYPE GetCurrentView(ICoreApplicationView** value) override {
        g_view.AddRef();
        *value = &g_view;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Run(IFrameworkViewSource* source) override {
        if (!core_window_create())
            return HRESULT_FROM_WIN32(GetLastError());
        Microsoft::WRL::ComPtr<IFrameworkView> view;
        HRESULT hr = source->CreateView(&view);
        if (SUCCEEDED(hr))
            hr = view->Initialize(&g_view);
        if (SUCCEEDED(hr))
            hr = view->SetWindow((ui::ICoreWindow*)&g_core_window);
        if (SUCCEEDED(hr))
            hr = view->Load(nullptr);
        if (SUCCEEDED(hr))
            hr = g_view.m_activated.InvokeAll(&g_view, &g_activated_args);
        // The console starts titles with constrained resources and gives them all once they are active.
        // Titles are told when they next process events, and some are silent until then.
        PostMessageW(g_core_window.m_hwnd, WM_FULL_RESOURCES, 0, 0);
        if (SUCCEEDED(hr))
            hr = view->Run();
        if (SUCCEEDED(hr))
            hr = view->Uninitialize();
        LOG_I("winrt", "the title's view ended (0x%08lx)", hr);
        return hr;
    }
    HRESULT STDMETHODCALLTYPE RunWithActivationFactories(IGetActivationFactory* factories) override {
        return WINRT_NOT_IMPLEMENTED();
    }
};

struct ApplicationExit : WinRtObject<ICoreApplicationExit> {
    WinRtEvent m_exiting;
    ApplicationExit() : WinRtObject(L"Windows.ApplicationModel.Core.CoreApplication") {}
    HRESULT STDMETHODCALLTYPE Exit() override {
        m_exiting.InvokeAll(nullptr, nullptr);
        g_core_window.Close(); // ends the process
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE add_Exiting(ObjectHandler* handler, EventRegistrationToken* token) override {
        return m_exiting.Add((WinRtHandler*)handler, token);
    }
    HRESULT STDMETHODCALLTYPE remove_Exiting(EventRegistrationToken token) override {
        return m_exiting.Remove(token);
    }
};

struct GpuPolicy : WinRtObject<GpuPolicyInterface> {
    boolean m_disable_reservation = false; // no such reservation here
    GpuPolicy() : WinRtObject(L"Windows.ApplicationModel.Core.CoreApplication") {}
    HRESULT STDMETHODCALLTYPE get_DisableKinectGpuReservation(boolean* value) override {
        *value = m_disable_reservation;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE set_DisableKinectGpuReservation(boolean value) override {
        m_disable_reservation = value;
        return S_OK;
    }
};

struct ApplicationResources : WinRtObject<ResourceAvailabilityInterface> {
    ApplicationResources() : WinRtObject(L"Windows.ApplicationModel.Core.CoreApplication") {}
    HRESULT STDMETHODCALLTYPE get_ResourceAvailability(int* value) override {
        *value = RESOURCE_AVAILABILITY_FULL;
        return S_OK;
    }
    WINRT_EVENT(ResourceAvailabilityChanged)
};

static Application g_application;
static ApplicationExit g_exit;
static GpuPolicy g_gpu_policy;
static ApplicationResources g_resources;

static void raise_resource_availability() {
    g_resources.ResourceAvailabilityChanged.InvokeAll(nullptr, nullptr);
}

static WindowStatics g_window_statics;

static IInspectable* application_statics(REFIID iid) {
    if (iid == __uuidof(ICoreApplication))
        return &g_application;
    if (iid == __uuidof(ICoreApplicationExit))
        return &g_exit;
    if (iid == __uuidof(GpuPolicyInterface))
        return &g_gpu_policy;
    if (iid == __uuidof(ResourceAvailabilityInterface))
        return &g_resources;
    return nullptr;
}

static IInspectable* window_statics(REFIID iid) {
    return iid == __uuidof(WindowStaticsInterface) ? &g_window_statics : nullptr;
}

// Windows.Xbox.Graphics.Display.DisplayConfiguration: the mode of the display.
MIDL_INTERFACE("081b331e-db52-49ed-ba5f-2c656b14b232")
DisplayStaticsInterface : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE TrySetHdrModeAsync(WinRtAsyncInterface * *operation) = 0;
};
struct DisplayStatics : WinRtObject<DisplayStaticsInterface> {
    DisplayStatics() : WinRtObject(L"Windows.Xbox.Graphics.Display.DisplayConfiguration") {}
    // The swap chains of these titles are presented in SDR only, as on a display without HDR.
    HRESULT STDMETHODCALLTYPE TrySetHdrModeAsync(WinRtAsyncInterface** operation) override {
        *operation =
            new WinRtAsync(new WinRtValue<boolean>(L"Windows.Xbox.Graphics.Display.HdrModeResult", false));
        return S_OK;
    }
};

static IInspectable* display_statics(REFIID iid) {
    static DisplayStatics s_statics;
    return iid == __uuidof(DisplayStaticsInterface) ? &s_statics : nullptr;
}

const WinRtClass g_core_classes[] = {
    {L"Windows.Xbox.Graphics.Display.DisplayConfiguration", display_statics, nullptr},
    {L"Windows.ApplicationModel.Core.CoreApplication", application_statics, nullptr},
    {L"Windows.UI.Core.CoreWindow", window_statics, nullptr},
};
const u32 g_core_class_count = ARRAY_COUNT(g_core_classes);
