#include "runtime.h"
#include <shellapi.h>
#include <timeapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "common/str.h"
#include "core/console_profile.h"
#include "core/cpu_compat.h"
#include "core/store_patch.h"
#include "core/title.h"
#include "gpu/console_layout.h"
#include "gpu/frame_dump.h"
#include "gpu/gpu.h"
#include "gpu/gpu_window.h"
#include "gpu/pipeline_warmup.h"
#include "gpu/presenter.h"
#include "gpu/shader_notice.h"
#include "gpu/streamline.h"
#include "gpu/user_settings.h"
#include "gpu/warm_pool.h"
#include "core/render_scale_profile.h"
#include "hle/fidelityfx/fidelityfx.h"
#include "hle/hle.h"
#include "hle/kernel/overrides.h"
#include "hle/xgameruntime/achievements.h"
#include "hle/xgameruntime/user.h"
#include "hle/xgameruntime/xbl.h"
#include "hle/xmem/xmem.h"
#include "loader/crash.h"
#include "loader/loader.h"
#include "loader/stubs.h"
#include "platform/window.h"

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

// A new metadata-only child receives one explicit local owner selector, independent of
// the existing catalog credentials. Old launchers (with no stdin pipe) remain supported.
static bool read_progress_selector(HANDLE input, char (&folder)[69]) {
    auto read = [&](void* dest, DWORD size) {
        auto* p = (u8*)dest;
        while (size) {
            DWORD n;
            if (!ReadFile(input, p, size, &n, nullptr) || !n)
                return false;
            size -= n;
            p += n;
        }
        return true;
    };
    u8 header[5];
    if (!read(header, sizeof(header)) || memcmp(header, "SMI1", 4) ||
        (header[4] != 16 && header[4] != 68) || !read(folder, header[4]))
        return false;
    folder[header[4]] = 0;
    if (!valid_achievement_owner(std::string_view(folder, header[4])))
        return false;
    u8 extra;
    DWORD n;
    return ReadFile(input, &extra, sizeof(extra), &n, nullptr) ? !n : GetLastError() == ERROR_BROKEN_PIPE;
}

// A desktop query shares the runtime's cache, progress and metadata rules. No title is loaded.
static int launcher_achievements(const wchar_t* id) {
    if (!*id || wcslen(id) > 8 || id[wcsspn(id, L"0123456789abcdefABCDEF")])
        return 1;
    u32 title_id = (u32)wcstoul(id, nullptr, 16);
    snprintf(g_title.title_id, sizeof(g_title.title_id), "%08X", title_id);
    wchar_t dir[MAX_PATH];
    if (!title_id || !title_data_dir(L"achievements", dir, ARRAY_COUNT(dir)))
        return 1;
    bool requested = GetEnvironmentVariableW(L"SLUDGE_XBL_AUTHORIZATION", nullptr, 0) > 1;
    wchar_t xuid[21] = {};
    DWORD count = GetEnvironmentVariableW(L"SLUDGE_XBL_XUID", xuid, ARRAY_COUNT(xuid));
    u64 selected = count && count < ARRAY_COUNT(xuid) && xuid[wcsspn(xuid, L"0123456789")] == 0
        ? _wcstoui64(xuid, nullptr, 10) : 0;
    HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    bool explicit_owner = GetFileType(input) == FILE_TYPE_PIPE;
    char folder[69]{};
    if (explicit_owner && !read_progress_selector(input, folder))
        return 1;
    xbl_sync(dir, title_id); // Also clears the environment variables.
    if (explicit_owner ? !achievements_init_for_owner(dir, title_id, folder) : !achievements_init(dir, title_id, selected))
        return 1;
    auto response = achievements_launcher_json(requested, explicit_owner);
    DWORD written = 0;
    return WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), response.data(), (DWORD)response.size(), &written, nullptr)
           && written == response.size() ? 0 : 1;
}

// Another program a title starts: system calls, but no window or graphics, and a log of its own.
static int title_process(const wchar_t* path) {
    wchar_t self_dir[MAX_PATH], log_path[MAX_PATH], dump_path[MAX_PATH], error[1024];
    GetModuleFileNameW(nullptr, log_path, MAX_PATH);
    path_dir_w(self_dir, MAX_PATH, log_path);
    _snwprintf(log_path, MAX_PATH, L"%s\\sludgemu_program.log", self_dir);
    _snwprintf(dump_path, MAX_PATH, L"%s\\sludgemu_program_crash.dmp", self_dir);
    log_init(log_path, LOG_LEVEL_INFO);
    if (!title_resolve(path, &g_title, error, ARRAY_COUNT(error)))
        return 1;
    title_find_add_ons();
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

static int dispatch(int argc, wchar_t** argv) {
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
    return launch_main(argc, argv);
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, LPWSTR, int) {
    host_full_speed();
    int argc = 0;
    wchar_t** argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv)
        return 1;
    int result = dispatch(argc, argv);
    LocalFree(argv);
    return result;
}

bool runtime_read_account(LaunchConfig& opt, HANDLE input) {
    if (opt.account == LaunchAccount::Profile)
        return xuser_read_profile(input);
    if (opt.account == LaunchAccount::Linked)
        return xuser_read_selector(input, &opt.selected_user);
    return true;
}

int runtime_run(const LaunchConfig& opt, LaunchReport observer) {
    auto report = [observer](LaunchPhase phase, const wchar_t* detail = nullptr) {
        if (observer)
            observer(phase, detail);
    };
    auto fail = [&](const wchar_t* detail) {
        char message[4096];
        str_to_narrow(message, ARRAY_COUNT(message), detail);
        LOG_E("main", "%s", message);
        report(LaunchPhase::Failed, detail);
        return 1;
    };
    wchar_t user_name[257]; // UNLEN + 1
    DWORD user_name_size = ARRAY_COUNT(user_name);
    if (opt.account == LaunchAccount::Offline && opt.offline_gamertag[0]) {
        if (!valid_offline_gamertag(opt.offline_gamertag))
            return fail(L"Invalid offline gamertag.");
        xuser_name_offline(opt.offline_gamertag);
    } else if (GetUserNameW(user_name, &user_name_size)) {
        xuser_name_offline(user_name);
    }
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    if (opt.console && AllocConsole()) {
        SetConsoleTitleW(L"sludgemu log");
        // Redirected startup handles (desktop session) survive AllocConsole.
        HANDLE console = CreateFileW(L"CONOUT$", GENERIC_READ | GENERIC_WRITE,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (console != INVALID_HANDLE_VALUE)
            SetStdHandle(STD_ERROR_HANDLE, console);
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

    report(LaunchPhase::Resolving);
    TitleInfo& title = g_title;
    wchar_t error[1024];
    if (!title_resolve(opt.title_path, &title, error, ARRAY_COUNT(error)))
        return fail(error);
    char narrow[MAX_PATH * 2];
    str_to_narrow(narrow, sizeof(narrow), title.exe_path);
    LOG_I("main", "title executable: %s", narrow);
    str_to_narrow(narrow, sizeof(narrow), title.display_name);
    LOG_I("main", "title: %s (title id %s)", narrow, title.title_id[0] ? title.title_id : "unknown");
    title_find_add_ons();

    report(LaunchPhase::Initializing);
    if (opt.account == LaunchAccount::Native || opt.account == LaunchAccount::Linked) {
        SignInStage stage;
        HRESULT hr = xuser_sign_in(self_dir, title.title_id, opt.selected_user, &stage);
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
                if (hr == (HRESULT)0x89245104L && opt.selected_user)
                    reason = L"Sign into the Xbox app with the same account as the launcher.";
                break;
            case SignInStage::UserMismatch: reason = L"Windows did not return the required Xbox user."; break;
            case SignInStage::Events: reason = L"Windows could not register Xbox user change notifications."; break;
            }
            const wchar_t* offline = observer ? L"To play offline, change the account mode before playing."
                                              : L"To play offline, launch without --xbox-sign-in.";
            _snwprintf_s(error, ARRAY_COUNT(error), _TRUNCATE, L"Xbox sign-in failed (0x%08lX).\n%s\n\n%s",
                         (unsigned long)hr, reason, offline);
            return fail(error);
        }
        LOG_I("xgr", "using the signed-in Windows Gaming Runtime account");
    }
    if (!local_play_configure(opt.local_players, opt.lan_port, opt.kbm))
        return fail(L"Invalid local multiplayer settings: use 1-4 players and port 0 or 1024-65535.");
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
    // The Xbox One models below the X have ESRAM, which isn't emulated.
    console_profile_select(title.xbox_one    ? CONSOLE_ONE_X
                           : opt.model_given ? opt.model
                                             : console_model_for_host());
    LOG_I("main", "presenting as %s, title memory %llu MiB", console_profile().name,
          console_title_memory() >> 20);
    xmem_init();
    if (title.fission && !reserve_32bit_space()) // before any module takes addresses there
        return fail(L"The address space this title needs is taken by another module.");
    if (!console_layout_init(console_profile().model, title.kernelx))
        return fail(L"Could not initialize the console memory layout.");
    hle_init();
    GpuOptions gpu_options = {};
    gpu_options.debug_layer = opt.settings.gpu_debug;
    gpu_options.dred = opt.settings.gpu_dred;
    gpu_options.warp = opt.gpu_warp;
    gpu_options.serialize = opt.settings.gpu_serialize;
    gpu_options.frame_stats = opt.settings.frame_stats;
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
    user_settings_begin_session(opt.settings);
    window_init(title.display_name);
    presenter_set_output_height(opt.settings.output_height);
    presenter_set_vsync(opt.settings.vsync);
    ffx_set_quality_mode(opt.settings.fsr_mode);
    if (opt.settings.fullscreen)
        window_set_fullscreen(true);

    // Before the title is mapped, so this helper thread never runs title thread-attach code.
    crash_start_thread_dump_timer(opt.dump_threads_after);
    // Loader-entry watches are armed before loading, to also catch writes during import binding.
    bool watch_early = strncmp(opt.watch_write, "ldrentry:", 9) == 0;
    if (watch_early)
        crash_arm_write_watch(opt.watch_write);

    report(LaunchPhase::Loading);
    g_loader.init(title.dir);
    if (!g_loader.load_main(title.exe_path)) {
        _snwprintf_s(error, ARRAY_COUNT(error), _TRUNCATE,
                     L"Failed to load the title executable. See the log for details:\n%s", log_path);
        return fail(error);
    }
    g_loader.set_command_line(opt.title_args);
    // Title code that keeps storing to write-watched memory is patched as it shows up (core/store_patch).
    if (!opt.no_store_patches)
        store_patch_init(g_loader.main_image()->base + g_loader.main_image()->size, title_image_of);
    if (opt.watch_write[0] && !watch_early)
        crash_arm_write_watch(opt.watch_write);
    if (opt.trace_exec[0])
        crash_arm_exec_trace(opt.trace_exec);

    // With the title mapped (its address ranges taken) and before its entry point: the pipeline store
    // is filled before the title's loads wait on it.
    if (!opt.settings.no_warm_pipelines || opt.warm_all_pipelines) {
        report(LaunchPhase::Warming);
        pipeline_warmup_run(title.display_name, self_path, opt.warm_all_pipelines);
    }
    report(LaunchPhase::Graphics);
    // Before the title makes its queues and the presenter its swap chain: both go through Streamline's proxies.
    // A saved FSR preference can be changed in-game. An explicit FSR launch skips
    // the interposer entirely, including the proxy device and swap chain.
    if (!opt.force_fsr && !opt.gpu_warp) {
        if (streamline_start(gpu_device())) {
            streamline_set_dlss_mode(opt.settings.dlss_mode);
            streamline_set_dlss_enabled(opt.settings.dlss);
        } else if (opt.settings.dlss)
            LOG_W("main", "DLSS is unavailable; FidelityFX upscales");
    }

    const auto mode = streamline_dlss_enabled() ? opt.settings.dlss_mode : opt.settings.fsr_mode;
    render_scale_configure(*g_loader.main_image(), console_profile().model, mode);

    // Before the title takes memory: the heaps over physical memory open while nothing uses it.
    if (gpu_device())
        gpu_window_init();
    // Do not announce startup warm-up on the first game frame.
    shader_activity.completed.store(0, std::memory_order_relaxed);
    report(LaunchPhase::Running);
    g_loader.run_main();
}
