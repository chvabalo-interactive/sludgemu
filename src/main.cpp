// sludgemu — runs Xbox Series X|S titles on Windows desktop.
//
//   sludgemu.exe [options] <package dir | title exe> [-- title arguments]
//
//   --console          open a console window with the live log
//   --xbox-sign-in     use the official PC runtime for a trusted title with matching host identity
//   --log-level=LEVEL  trace | debug | info | warn | error   (default: info)
//   --break-on-stub    break into the debugger when an unimplemented import is called
//   --no-store-patches leave title code that stores to GPU-visible memory as it is (see docs/USAGE.md)
//   --gpu-debug        enable the D3D12 debug layer (and device removal reports)
//   --gpu-dred         enable device removal reports (DRED) without the D3D12 debug layer
//   --gpu-serialize    wait for the GPU after every title submission (timing diagnostics)
//   --gpu-warp         render with the software rasterizer (WARP) instead of the GPU
//   --upscaler=MODE    fsr | dlss (default: dlss; dlss sends the title's upscale calls to DLSS where it can
//                      take them, FidelityFX does the rest; see gpu/streamline.h)
//   --frame-stats      log presents per second and the longest frame interval, every second
//   --frame-dump[=DIR] F9 dumps what every pass of the next frame wrote (default DIR: frame_dumps next to
//                      sludgemu.exe; see gpu/frame_dump.h)
//   --frame-dump-at=S  also dump the frame presented S seconds after the title's first present (implies
//                      --frame-dump)
//   --model=MODEL      console to present as: series-x or series-s (default: what the host fits)
//   --no-warm-pipelines  start the title without first making the compute pipelines earlier runs
//                        recorded that the driver doesn't have cached (gpu/pipeline_warmup.h)
//   --warm-all-pipelines  first make every pipeline earlier runs recorded, used or not, however long it
//                         takes (once per driver, then what is new)
//   --dump-threads-after=N   log every thread's backtrace every N seconds (hang diagnosis)
//   --watch-write=SPEC       log every write to an 8-byte location ("module.dll+0xRVA" or "0xADDR")
//   --trace-exec=SPEC[,...]  log registers when up to three code locations run
//                            (SLUDGE_TRACE_SKIP=N skips the first N hits, SLUDGE_TRACE_DUMP=BYTES
//                            also dumps memory at pointer registers)

#include <windows.h>
#include <shellapi.h>
#include <timeapi.h>
#include <stdio.h>
#include <stdlib.h>

#include "common/log.h"
#include "common/profile.h"
#include "common/str.h"
#include "core/store_patch.h"
#include "core/console_profile.h"
#include "hle/xgameruntime/achievements.h"
#include "hle/xgameruntime/xbl.h"
#include "core/cpu_compat.h"
#include "core/title.h"
#include "gpu/console_layout.h"
#include "gpu/frame_dump.h"
#include "gpu/gpu.h"
#include "gpu/gpu_window.h"
#include "gpu/pipeline_warmup.h"
#include "gpu/presenter.h"
#include "gpu/streamline.h"
#include "gpu/user_settings.h"
#include "gpu/warm_pool.h"
#include "hle/fidelityfx/fidelityfx.h"
#include "hle/hle.h"
#include "hle/kernel/overrides.h"
#include "hle/xgameruntime/user.h"
#include "hle/xmem/xmem.h"
#include "loader/crash.h"
#include "loader/loader.h"
#include "loader/stubs.h"
#include "platform/window.h"

struct Options {
    bool console;
    bool xbox_sign_in;
    bool launcher_profile;
    bool selected_xbox_user;
    bool no_store_patches;
    bool break_on_stub;
    bool kbm;
    bool gpu_debug;
    bool gpu_dred;
    bool gpu_serialize;
    bool gpu_warp;
    bool dlss;
    bool force_fsr;
    UpscaleMode dlss_mode, fsr_mode;
    u32 output_height;
    bool vsync;
    bool fullscreen;
    bool frame_stats;
    bool profile;
    wchar_t profile_path[MAX_PATH];
    bool frame_dump;
    wchar_t frame_dump_dir[MAX_PATH];
    u32 frame_dump_at;
    bool no_warm_pipelines;
    bool warm_all_pipelines;
    ConsoleModel model;
    bool model_given;
    u32 dump_threads_after;
    char watch_write[128];
    char trace_exec[256];
    LogLevel log_level;
    const wchar_t* title_path;
    wchar_t title_args[4096];
};

static void error_box(const wchar_t* fmt, const wchar_t* arg) {
    wchar_t msg[2048];
    _snwprintf(msg, ARRAY_COUNT(msg), fmt, arg);
    msg[ARRAY_COUNT(msg) - 1] = 0;
    char narrow[2048];
    str_to_narrow(narrow, sizeof(narrow), msg);
    LOG_E("main", "%s", narrow);
    MessageBoxW(nullptr, msg, L"sludgemu", MB_OK | MB_ICONERROR);
}

// No arguments at all: open the separate launcher shipped beside this executable and return.
// Any argument keeps the direct path below unchanged (including --warm-pipelines helpers,
// environment, profiling flags and exit codes); the launcher in turn always invokes this
// executable with a title path, so it can never recurse into here. The child inherits this
// process's environment and handles nothing (handles are not inherited).
static bool open_launcher() {
    wchar_t self_path[MAX_PATH], self_dir[MAX_PATH], launcher_path[MAX_PATH], cmdline[MAX_PATH + 3];
    GetModuleFileNameW(nullptr, self_path, ARRAY_COUNT(self_path));
    path_dir_w(self_dir, ARRAY_COUNT(self_dir), self_path);
    _snwprintf(launcher_path, ARRAY_COUNT(launcher_path), L"%s\\sludgemu-launcher.exe", self_dir);
    if (GetFileAttributesW(launcher_path) == INVALID_FILE_ATTRIBUTES) {
        error_box(L"Launcher not found: %s\nPlace sludgemu-launcher.exe beside sludgemu.exe, "
                  L"or pass a title path to launch directly.",
                  launcher_path);
        return false;
    }
    _snwprintf(cmdline, ARRAY_COUNT(cmdline), L"\"%s\"", launcher_path);
    STARTUPINFOW startup = {sizeof(startup)};
    PROCESS_INFORMATION proc = {};
    if (!CreateProcessW(nullptr, cmdline, nullptr, nullptr, FALSE, 0, nullptr, self_dir, &startup, &proc)) {
        error_box(L"Could not start the launcher: %s", launcher_path);
        return false;
    }
    CloseHandle(proc.hThread);
    CloseHandle(proc.hProcess);
    return true;
}

static bool parse_options(int argc, wchar_t** argv, Options* opt) {
    memset(opt, 0, sizeof(*opt));
    opt->log_level = LOG_LEVEL_INFO;
    const UserSettings defaults = user_settings_load();
    opt->dlss = defaults.dlss;
    opt->dlss_mode = defaults.dlss_mode;
    opt->fsr_mode = defaults.fsr_mode;
    opt->output_height = defaults.output_height;
    opt->vsync = defaults.vsync;
    opt->fullscreen = defaults.fullscreen;
    opt->gpu_debug = defaults.gpu_debug;
    opt->gpu_dred = defaults.gpu_dred;
    opt->gpu_serialize = defaults.gpu_serialize;
    opt->frame_stats = defaults.frame_stats;
    opt->no_warm_pipelines = defaults.no_warm_pipelines;
    int i = 1;
    for (; i < argc; i++) {
        const wchar_t* a = argv[i];
        if (wcscmp(a, L"--") == 0) {
            i++;
            break;
        }
        if (wcscmp(a, L"--console") == 0) {
            opt->console = true;
        } else if (wcscmp(a, L"--xbox-sign-in") == 0) {
            opt->xbox_sign_in = true;
        } else if (wcscmp(a, L"--xbox-sign-in-selected") == 0) {
            opt->xbox_sign_in = true;
            opt->selected_xbox_user = true;
        } else if (wcscmp(a, L"--launcher-profile") == 0) {
            opt->launcher_profile = true;
        } else if (wcscmp(a, L"--no-store-patches") == 0) {
            opt->no_store_patches = true;
        } else if (wcsncmp(a, L"--upscaler=", 11) == 0) {
            const wchar_t* mode = a + 11;
            if (wcscmp(mode, L"fsr") != 0 && wcscmp(mode, L"dlss") != 0) {
                error_box(L"Unknown upscaler: %s\nUse fsr or dlss.", mode);
                return false;
            }
            opt->dlss = wcscmp(mode, L"dlss") == 0;
            opt->force_fsr = !opt->dlss;
        } else if (wcsncmp(a, L"--model=", 8) == 0) {
            opt->model_given = true;
            if (!console_model_parse(a + 8, &opt->model)) {
                error_box(L"Unknown console model: %s\nUse series-x or series-s.", a + 8);
                return false;
            }
        } else if (wcscmp(a, L"--gpu-debug") == 0) {
            opt->gpu_debug = true;
        } else if (wcscmp(a, L"--gpu-dred") == 0) {
            opt->gpu_dred = true;

        } else if (wcscmp(a, L"--gpu-serialize") == 0) {
            opt->gpu_serialize = true;
        } else if (wcscmp(a, L"--gpu-warp") == 0) {
            opt->gpu_warp = true;
        } else if (wcscmp(a, L"--frame-stats") == 0) {
            opt->frame_stats = true;
        } else if (wcscmp(a, L"--profile") == 0) {
            opt->profile = true;
        } else if (wcsncmp(a, L"--profile=", 10) == 0) {
            opt->profile = true;
            if (!GetFullPathNameW(a + 10, MAX_PATH, opt->profile_path, nullptr))
                opt->profile_path[0] = 0;
        } else if (wcscmp(a, L"--frame-dump") == 0) {
            opt->frame_dump = true;
        } else if (wcsncmp(a, L"--frame-dump-at=", 16) == 0) {
            opt->frame_dump = true;
            opt->frame_dump_at = (u32)_wtoi(a + 16);
        } else if (wcsncmp(a, L"--frame-dump=", 13) == 0) {
            opt->frame_dump = true;
            // Relative to where sludgemu started: the working directory becomes the title's later.
            if (!GetFullPathNameW(a + 13, MAX_PATH, opt->frame_dump_dir, nullptr))
                opt->frame_dump_dir[0] = 0;
        } else if (wcscmp(a, L"--no-warm-pipelines") == 0) {
            opt->no_warm_pipelines = true;
        } else if (wcscmp(a, L"--warm-all-pipelines") == 0) {
            opt->warm_all_pipelines = true;
        } else if (wcscmp(a, L"--kbm") == 0) {
            opt->kbm = true;
        } else if (wcscmp(a, L"--break-on-stub") == 0) {
            opt->break_on_stub = true;
        } else if (wcsncmp(a, L"--dump-threads-after=", 21) == 0) {
            opt->dump_threads_after = (u32)_wtoi(a + 21);
        } else if (wcsncmp(a, L"--watch-write=", 14) == 0) {
            str_to_narrow(opt->watch_write, sizeof(opt->watch_write), a + 14);
        } else if (wcsncmp(a, L"--trace-exec=", 13) == 0) {
            str_to_narrow(opt->trace_exec, sizeof(opt->trace_exec), a + 13);
        } else if (wcsncmp(a, L"--log-level=", 12) == 0) {
            const wchar_t* l = a + 12;
            if (str_ieq_w(l, L"trace"))
                opt->log_level = LOG_LEVEL_TRACE;
            else if (str_ieq_w(l, L"debug"))
                opt->log_level = LOG_LEVEL_DEBUG;
            else if (str_ieq_w(l, L"info"))
                opt->log_level = LOG_LEVEL_INFO;
            else if (str_ieq_w(l, L"warn"))
                opt->log_level = LOG_LEVEL_WARN;
            else if (str_ieq_w(l, L"error"))
                opt->log_level = LOG_LEVEL_ERROR;
        } else if (a[0] == L'-' && a[1] == L'-') {
            error_box(L"Unknown option: %s", a);
            return false;
        } else if (!opt->title_path) {
            opt->title_path = a;
        } else {
            break; // first unknown positional starts the title's own arguments
        }
    }
    // Everything left goes to the title, re-quoted where needed.
    usize used = 0;
    for (; i < argc; i++) {
        bool quote = wcschr(argv[i], L' ') != nullptr;
        int n = _snwprintf(opt->title_args + used, ARRAY_COUNT(opt->title_args) - used,
                           quote ? L"%s\"%s\"" : L"%s%s", used ? L" " : L"", argv[i]);
        if (n < 0)
            break;
        used += (usize)n;
    }
    return true;
}

// Opts the process and this thread out of execution-speed throttling (EcoQoS): on hybrid CPUs, efficiency
// mode runs shader translation, DXC, and driver PSO compiles several times slower, especially in headless
// --warm-pipelines helpers. Issued separately from IGNORE_TIMER_RESOLUTION so an unsupported timer flag
// cannot prevent execution-speed opt-out.
static void host_full_speed() {
    PROCESS_POWER_THROTTLING_STATE p = {PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &p, sizeof(p));
    THREAD_POWER_THROTTLING_STATE t = {THREAD_POWER_THROTTLING_CURRENT_VERSION,
                                       THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t));
}

// Console titles pace frames and poll with Sleep(N ms) and expect about a millisecond of granularity.
// Windows rounds sleeps up to its timer interval (15.6 ms unless a process asks for less), which turns a
// 4 ms sleep into 15.6 and quantizes frame pacing. Ask for 1 ms, and keep it while the window is covered
// or minimized (Windows otherwise ignores the request for such processes).
static void host_timer_init() {
    PROCESS_POWER_THROTTLING_STATE throttling = {};
    throttling.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    throttling.ControlMask = PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
    throttling.StateMask = 0;
    if (!SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &throttling, sizeof(throttling)))
        LOG_W("main", "cannot keep the timer resolution while the window is hidden (%lu)", GetLastError());
    if (timeBeginPeriod(1) != TIMERR_NOERROR)
        LOG_W("main", "cannot raise the timer resolution to 1 ms: title sleeps run long");
}

// The image holding `rip` and its exception data (for store patches).
static bool title_image_of(u64 rip, StorePatchImage* out) {
    PeImage* image = g_loader.find_containing((const void*)rip);
    if (!image)
        return false;
    const IMAGE_DATA_DIRECTORY& d = image->dir(IMAGE_DIRECTORY_ENTRY_EXCEPTION);
    out->base = image->base;
    out->size = image->size;
    out->functions = image->at_rva<RUNTIME_FUNCTION>(d.VirtualAddress);
    out->function_count = d.Size / sizeof(RUNTIME_FUNCTION);
    return out->function_count != 0;
}

// A launcher query shares the runtime's cache, progress and metadata rules. No title is loaded.
static int launcher_achievements(const wchar_t* id) {
    if (!*id || wcslen(id) > 8 || id[wcsspn(id, L"0123456789abcdefABCDEF")])
        return 1;
    u32 title_id = (u32)wcstoul(id, nullptr, 16);
    str_to_narrow(g_title.title_id, sizeof(g_title.title_id), id);
    wchar_t dir[MAX_PATH];
    if (!title_id || !title_data_dir(L"achievements", dir, ARRAY_COUNT(dir)))
        return 1;
    bool requested = GetEnvironmentVariableW(L"SLUDGE_XBL_AUTHORIZATION", nullptr, 0) > 1;
    xbl_sync(dir, title_id);
    if (!achievements_init(dir, title_id))
        return 1;
    auto response = achievements_launcher_json(requested);
    DWORD written = 0;
    return WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), response.data(), (DWORD)response.size(), &written, nullptr)
           && written == response.size() ? 0 : 1;
}

// Another program a title starts (CreateProcessW in hle/kernel/module_overrides.cpp): with system calls, but
// no window or graphics, and a log of its own.
static int title_process(const wchar_t* path) {
    wchar_t self_dir[MAX_PATH], log_path[MAX_PATH], dump_path[MAX_PATH], error[1024];
    GetModuleFileNameW(nullptr, log_path, MAX_PATH);
    path_dir_w(self_dir, MAX_PATH, log_path);
    _snwprintf(log_path, MAX_PATH, L"%s\\sludgemu_program.log", self_dir);
    _snwprintf(dump_path, MAX_PATH, L"%s\\sludgemu_program_crash.dmp", self_dir);
    log_init(log_path, LOG_LEVEL_INFO);
    if (!title_resolve(path, &g_title, error, ARRAY_COUNT(error)))
        return 1;
    host_timer_init();
    crash_install(dump_path);
    cpu_compat_init();
    stubs_init(false);
    console_profile_select(g_title.xbox_one ? CONSOLE_ONE_X : console_model_for_host());
    xmem_init();
    hle_init();
    g_loader.init(g_title.dir);
    if (!g_loader.load_main(path))
        return 1;
    g_loader.set_command_line(L"");
    g_loader.run_main();
}

// Release ZIPs include the three Microsoft redistributable agreements. Source builds
// acquire the SDKs directly. Remember consent per Windows user and set of terms.
static bool accept_runtime_terms(const wchar_t* dir) {
    wchar_t terms[MAX_PATH];
    if (_snwprintf_s(terms, MAX_PATH, _TRUNCATE, L"%s\\Microsoft-runtime-terms.txt", dir) < 0)
        return false;
    if (GetFileAttributesW(terms) == INVALID_FILE_ATTRIBUTES && GetLastError() == ERROR_FILE_NOT_FOUND)
        return true;
    char id[65] = {};
    FILE* file = _wfopen(terms, L"rb");
    bool valid = file && fread(id, 1, 64, file) == 64 && strspn(id, "0123456789ABCDEF") == 64;
    if (file)
        fclose(file);
    if (!valid) {
        error_box(L"Cannot read %s. Extract the complete release again.", terms);
        return false;
    }
    wchar_t base[MAX_PATH], folder[MAX_PATH], marker[MAX_PATH];
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH);
    bool remember = n && n < MAX_PATH &&
                    _snwprintf_s(folder, MAX_PATH, _TRUNCATE, L"%s\\sludgemu", base) >= 0 &&
                    _snwprintf_s(marker, MAX_PATH, _TRUNCATE, L"%s\\accepted-%hs", folder, id) >= 0;
    if (remember && GetFileAttributesW(marker) != INVALID_FILE_ATTRIBUTES)
        return true;
    wchar_t message[1024];
    _snwprintf_s(message, ARRAY_COUNT(message), _TRUNCATE,
                 L"To play, you must agree to Microsoft's terms for the included Direct3D, DirectStorage "
                 L"and shader compiler runtimes. Read them here before agreeing:\n\n%s\n\n"
                 L"These terms apply only to Microsoft's components, not SludgeMu's GPL code. "
                 L"Do you agree to the Microsoft runtime terms?", terms);
    if (MessageBoxW(nullptr, message, L"SludgeMu - Microsoft runtime terms", MB_YESNO | MB_DEFBUTTON2) != IDYES)
        return false;
    if (remember) {
        CreateDirectoryW(folder, nullptr);
        HANDLE saved = CreateFileW(marker, GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (saved != INVALID_HANDLE_VALUE)
            CloseHandle(saved);
        else
            LOG_W("main", "could not remember runtime terms acceptance (%lu)", GetLastError());
    }
    return true;
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, LPWSTR, int) {
    host_full_speed();
    int argc = 0;
    wchar_t** argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argc == 3 && !wcscmp(argv[1], L"--launcher-achievements"))
        return launcher_achievements(argv[2]);

    // A pipeline warm-up helper (gpu/warm_pool.h): its device as the title's process makes it, nothing else.
    if (argc >= 4 && argc <= 7 && wcscmp(argv[1], L"--warm-pipelines") == 0) {
        GpuOptions helper = {};
        helper.device_only = true;
        u32 helper_threads = 1;
        bool valid_args = true;
        for (int a = 4; a < argc; a++) {
            if (wcscmp(argv[a], L"--gpu-dred") == 0) {
                helper.dred = true;
            } else if (wcscmp(argv[a], L"--alone") == 0) {
                helper.device_alone = true;
            } else if (wcsncmp(argv[a], L"--threads=", 10) == 0) {
                int t = _wtoi(argv[a] + 10);
                helper_threads = t > 1 ? (u32)t : 1u;
            } else {
                valid_args = false;
                break;
            }
        }
        if (valid_args) {
            gpu_set_options(helper);
            ID3D12Device* device = gpu_device();
            int code = warm_helper_main(argv[2], argv[3], device, gpu_driver_fingerprint(), helper_threads);
            gpu_shutdown_helper();
            return code;
        }
    }

    if (argc == 3 && wcscmp(argv[1], L"--title-process") == 0)
        return title_process(argv[2]);

    if (argc == 1)
        return open_launcher() ? 0 : 1;

    Options opt;
    if (!parse_options(argc, argv, &opt))
        return 1;
    if (!opt.title_path) {
        MessageBoxW(
            nullptr,
            L"Usage: sludgemu.exe [--console] [--log-level=LEVEL] <package directory | title exe> [-- args]",
            L"sludgemu", MB_OK | MB_ICONINFORMATION);
        return 1;
    }

    // Consume the private launch pipe before console allocation or guest code can change stdin.
    u64 selected = 0;
    if (opt.launcher_profile || opt.selected_xbox_user) {
        HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
        if ((opt.launcher_profile && opt.xbox_sign_in) ||
            !(opt.selected_xbox_user ? xuser_read_selector(input, &selected) : xuser_read_profile(input))) {
            error_box(L"%s", L"Cannot load the selected launcher profile. Check Accounts before playing.");
            return 1;
        }
        SetStdHandle(STD_INPUT_HANDLE, nullptr);
        CloseHandle(input);
    }
    wchar_t user_name[257]; // UNLEN + 1
    DWORD user_name_size = ARRAY_COUNT(user_name);
    if (GetUserNameW(user_name, &user_name_size))
        xuser_name_offline(user_name);

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    if (opt.console) {
        AllocConsole();
        SetConsoleTitleW(L"sludgemu log");
    }

    wchar_t self_path[MAX_PATH], self_dir[MAX_PATH], log_path[MAX_PATH], dump_path[MAX_PATH];
    GetModuleFileNameW(nullptr, self_path, MAX_PATH);
    path_dir_w(self_dir, MAX_PATH, self_path);
    _snwprintf(log_path, MAX_PATH, L"%s\\sludgemu.log", self_dir);
    _snwprintf(dump_path, MAX_PATH, L"%s\\sludgemu_crash.dmp", self_dir);
    log_init(log_path, opt.log_level);
    cpu_hybrid_init();
    prof_set_thread_name(GetCurrentThreadId(), "sludgemu main");
    prof_init(opt.profile, opt.profile_path[0] ? opt.profile_path : nullptr);
    LOG_I("main", "sludgemu starting");
    if (!accept_runtime_terms(self_dir))
        return 1;

    TitleInfo& title = g_title;
    wchar_t error[1024];
    if (!title_resolve(opt.title_path, &title, error, ARRAY_COUNT(error))) {
        error_box(L"%s", error);
        return 1;
    }
    char narrow[MAX_PATH * 2];
    str_to_narrow(narrow, sizeof(narrow), title.exe_path);
    LOG_I("main", "title executable: %s", narrow);
    str_to_narrow(narrow, sizeof(narrow), title.display_name);
    LOG_I("main", "title: %s (title id %s)", narrow, title.title_id[0] ? title.title_id : "unknown");

    if (opt.xbox_sign_in) {
        SignInStage stage;
        HRESULT hr = xuser_sign_in(self_dir, title.title_id, selected, &stage);
        if (FAILED(hr)) {
            const wchar_t* reason = L"Windows could not sign in the Xbox user. Check the account and sandbox.";
            switch (stage) {
            case SignInStage::Guest: reason = L"The guest requires a valid Xbox title ID."; break;
            case SignInStage::Provider: reason = L"Check the matching sludgemu_account.dll and Gaming Runtime."; break;
            case SignInStage::Initialize: reason = L"Windows Gaming Runtime initialization failed."; break;
            case SignInStage::HostTitle:
                reason = hr == HRESULT_FROM_WIN32(ERROR_NOT_FOUND)
                    ? L"No Xbox title ID is configured for the Windows host. No user sign-in was attempted."
                    : L"Windows could not read the host Xbox title ID. No user sign-in was attempted.";
                break;
            case SignInStage::TitleMismatch: reason = L"Host and guest Xbox title IDs differ. Sign-in stopped."; break;
            case SignInStage::User:
                if (hr == (HRESULT)0x89245104L && selected)
                    reason = L"Sign into the Xbox app with the same account as the launcher.";
                break;
            case SignInStage::UserMismatch: reason = L"Windows did not return the required Xbox user."; break;
            case SignInStage::Events: reason = L"Windows could not register Xbox user change notifications."; break;
            }
            _snwprintf(error, ARRAY_COUNT(error), L"Xbox sign-in failed (0x%08lX).\n%s\n\n"
                       L"To play offline, launch without --xbox-sign-in.", (unsigned long)hr, reason);
            error_box(L"%s", error);
            return 1;
        }
        LOG_I("xgr", "using the signed-in Windows Gaming Runtime account");
    }
    if (!local_play_configure()) {
        error_box(L"%s", L"Invalid local multiplayer settings: use 1-4 players and port 0 or 1024-65535.");
        return 1;
    }
    wchar_t achievement_dir[MAX_PATH];
    u32 achievement_title = (u32)strtoul(title.title_id, nullptr, 16);
    if (achievement_title && title_data_dir(L"achievements", achievement_dir, ARRAY_COUNT(achievement_dir))) {
        xbl_sync(achievement_dir, achievement_title);
        if (!achievements_init(achievement_dir, achievement_title))
            LOG_W("xgr", "local achievements unavailable; check the title's achievement files");
    } else {
        SetEnvironmentVariableW(L"SLUDGE_XBL_AUTHORIZATION", nullptr);
        SetEnvironmentVariableW(L"SLUDGE_XBL_XUID", nullptr);
        if (achievement_title)
            LOG_W("xgr", "local achievement directory unavailable");
    }
    SetCurrentDirectoryW(title.dir);
    host_timer_init();
    crash_install(dump_path);
    cpu_compat_init();
    stubs_init(opt.break_on_stub);
    g_local_play.kbm = opt.kbm;
    // The Xbox One models below the X have ESRAM, which isn't emulated.
    console_profile_select(title.xbox_one    ? CONSOLE_ONE_X
                           : opt.model_given ? opt.model
                                             : console_model_for_host());
    LOG_I("main", "presenting as %s, title memory %llu MiB", console_profile().name,
          console_title_memory() >> 20);
    xmem_init();
    if (title.fission && !reserve_32bit_space()) { // before any module takes addresses there
        error_box(L"%s", L"The address space this title needs is taken by another module.");
        return 1;
    }
    if (!console_layout_init(console_profile().model, title.kernelx))
        return 1;
    hle_init();
    GpuOptions gpu_options = {};
    gpu_options.debug_layer = opt.gpu_debug;
    gpu_options.dred = opt.gpu_dred;
    gpu_options.warp = opt.gpu_warp;
    gpu_options.serialize = opt.gpu_serialize;
    gpu_options.frame_stats = opt.frame_stats;
    gpu_set_options(gpu_options);
    if (opt.frame_dump) {
        wchar_t frame_dumps[MAX_PATH];
        if (opt.frame_dump_dir[0])
            str_copy_w(frame_dumps, MAX_PATH, opt.frame_dump_dir);
        else
            _snwprintf(frame_dumps, MAX_PATH, L"%s\\frame_dumps", self_dir);
        frame_dump_set_directory(frame_dumps);
        if (opt.frame_dump_at)
            frame_dump_schedule(opt.frame_dump_at);
    }
    window_init(title.display_name);
    presenter_set_output_height(opt.output_height);
    presenter_set_vsync(opt.vsync);
    ffx_set_quality_mode(opt.fsr_mode);
    if (opt.fullscreen)
        window_set_fullscreen(true);

    // Before the title is mapped, so this helper thread never runs title thread-attach code.
    crash_start_thread_dump_timer(opt.dump_threads_after);
    // Loader-entry watches are armed before loading, to also catch writes during import binding.
    bool watch_early = strncmp(opt.watch_write, "ldrentry:", 9) == 0;
    if (watch_early)
        crash_arm_write_watch(opt.watch_write);

    g_loader.init(title.dir);
    if (!g_loader.load_main(title.exe_path)) {
        error_box(L"Failed to load the title executable. See the log for details:\n%s", log_path);
        return 1;
    }
    g_loader.set_command_line(opt.title_args);
    // Title code that keeps storing to write-watched memory is patched as it shows up (core/store_patch).
    if (!opt.no_store_patches)
        store_patch_init(g_loader.main_image()->base + g_loader.main_image()->size, title_image_of);
    LocalFree(argv);
    if (opt.watch_write[0] && !watch_early)
        crash_arm_write_watch(opt.watch_write);
    if (opt.trace_exec[0])
        crash_arm_exec_trace(opt.trace_exec);

    // With the title mapped (its address ranges taken) and before its entry point: the pipeline store
    // is filled before the title's loads wait on it.
    if (!opt.no_warm_pipelines || opt.warm_all_pipelines)
        pipeline_warmup_run(title.display_name, self_path, opt.warm_all_pipelines);
    // Before the title makes its queues and the presenter its swap chain: both go through Streamline's proxies.
    // A saved FSR preference can be changed in-game. An explicit FSR launch skips
    // the interposer entirely, including the proxy device and swap chain.
    if (!opt.force_fsr && !opt.gpu_warp) {
        if (streamline_start(gpu_device())) {
            streamline_set_dlss_mode(opt.dlss_mode);
            streamline_set_dlss_enabled(opt.dlss);
        } else if (opt.dlss)
            LOG_W("main", "DLSS is unavailable; FidelityFX upscales");
    }

    // Before the title takes memory: the heaps over physical memory open while nothing uses it.
    if (gpu_device())
        gpu_window_init();
    g_loader.run_main();
}
