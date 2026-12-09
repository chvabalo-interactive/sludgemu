// sludgemu — runs Xbox Series X|S titles on Windows desktop.
//
//   sludgemu.exe [options] <package dir | title exe> [-- title arguments]
//
//   --console          open a console window with the live log
//   --log-level=LEVEL  trace | debug | info | warn | error   (default: info)
//   --break-on-stub    break into the debugger when an unimplemented import is called
//   --gpu-debug        enable the D3D12 debug layer (and device removal reports)
//   --gpu-dred         enable device removal reports (DRED) without the D3D12 debug layer
//   --gpu-serialize    wait for the GPU after every title submission (timing diagnostics)
//   --gpu-warp         render with the software rasterizer (WARP) instead of the GPU
//   --upscaler=MODE    auto | fsr | dlss (default: auto; dlss sends upscale calls to DLSS where it can take
//                      them, FidelityFX does the rest and any DLSS failure)
//   --frame-stats      log presents per second and the longest frame interval, every second
//   --frame-dump[=DIR] F9 dumps what every pass of the next frame wrote (default DIR: frame_dumps next to
//                      sludgemu.exe; see gpu/frame_dump.h)
//   --frame-dump-at=S  also dump the frame presented S seconds after the title's first present (implies
//                      --frame-dump)
//   --model=MODEL      console to present as: series-x or series-s (default: what the host fits)
//   --no-warm-pipelines  start the title without first making the compute pipelines earlier runs
//                        recorded that the driver doesn't have cached (gpu/pipeline_warmup.h)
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
#include "core/console_profile.h"
#include "core/cpu_compat.h"
#include "core/title.h"
#include "gpu/console_layout.h"
#include "gpu/frame_dump.h"
#include "gpu/gpu.h"
#include "gpu/pipeline_warmup.h"
#include "gpu/streamline_probe.h"
#include "gpu/warm_pool.h"
#include "hle/hle.h"
#include "hle/xmem/xmem.h"
#include "loader/crash.h"
#include "loader/loader.h"
#include "loader/stubs.h"
#include "platform/window.h"

enum class Upscaler { Auto, Fsr, Dlss };

struct Options {
    bool console;
    bool break_on_stub;
    bool gpu_debug;
    bool gpu_dred;
    bool gpu_serialize;
    bool gpu_warp;
    Upscaler upscaler;
    bool frame_stats;
    bool profile;
    wchar_t profile_path[MAX_PATH];
    bool frame_dump;
    wchar_t frame_dump_dir[MAX_PATH];
    u32 frame_dump_at;
    bool no_warm_pipelines;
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

static bool parse_options(int argc, wchar_t** argv, Options* opt) {
    memset(opt, 0, sizeof(*opt));
    opt->log_level = LOG_LEVEL_INFO;
    int i = 1;
    for (; i < argc; i++) {
        const wchar_t* a = argv[i];
        if (wcscmp(a, L"--") == 0) {
            i++;
            break;
        }
        if (wcscmp(a, L"--console") == 0) {
            opt->console = true;
        } else if (wcsncmp(a, L"--upscaler=", 11) == 0) {
            const wchar_t* mode = a + 11;
            if (wcscmp(mode, L"auto") == 0)
                opt->upscaler = Upscaler::Auto;
            else if (wcscmp(mode, L"fsr") == 0)
                opt->upscaler = Upscaler::Fsr;
            else if (wcscmp(mode, L"dlss") == 0)
                opt->upscaler = Upscaler::Dlss;
            else {
                error_box(L"Unknown upscaler: %s\nUse auto, fsr, or dlss.", mode);
                return false;
            }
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

int WINAPI wWinMain(HINSTANCE, HINSTANCE, LPWSTR, int) {
    host_full_speed();
    int argc = 0;
    wchar_t** argv = CommandLineToArgvW(GetCommandLineW(), &argc);

    // A pipeline warm-up helper (gpu/warm_pool.h): its device as the title's process makes it, nothing else.
    if ((argc == 4 || (argc == 5 && wcscmp(argv[4], L"--gpu-dred") == 0)) &&
        wcscmp(argv[1], L"--warm-pipelines") == 0) {
        GpuOptions helper = {};
        helper.device_only = true;
        helper.dred = argc == 5;
        gpu_set_options(helper);
        ID3D12Device* device = gpu_device();
        int code = warm_helper_main(argv[2], argv[3], device, gpu_driver_fingerprint());
        gpu_shutdown_helper();
        return code;
    }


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
    prof_set_thread_name(GetCurrentThreadId(), "sludgemu main");
    prof_init(opt.profile, opt.profile_path[0] ? opt.profile_path : nullptr);
    LOG_I("main", "sludgemu starting");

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

    SetCurrentDirectoryW(title.dir);
    host_timer_init();
    crash_install(dump_path);
    cpu_compat_init();
    stubs_init(opt.break_on_stub);
    console_profile_select(opt.model_given ? opt.model : console_model_for_host());
    LOG_I("main", "presenting as %s, title memory %llu MiB", console_profile().name,
          console_title_memory() >> 20);
    xmem_init();
    if (!console_layout_init(console_profile().model))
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
    LocalFree(argv);
    if (opt.watch_write[0] && !watch_early)
        crash_arm_write_watch(opt.watch_write);
    if (opt.trace_exec[0])
        crash_arm_exec_trace(opt.trace_exec);

    // With the title mapped (its address ranges taken) and before its entry point: the pipeline store
    // is filled before the title's loads wait on it.
    if (!opt.no_warm_pipelines)
        pipeline_warmup_run(title.display_name, self_path);
    if (opt.upscaler == Upscaler::Dlss) {
        ID3D12Device* device = gpu_device();
        if (device)
            streamline_probe(device);
        else
            LOG_W("main", "DLSS hardware support could not be checked: device creation failed");
        if (streamline_active()) {
            // The session, its device proxy and the queue and swap chain proxies made from it stay up for
            // the title's run. The title's upscale calls become DLSS evaluations where DLSS can take them
            // (hle/fidelityfx), and FidelityFX handles the rest.
            LOG_I("main", "Streamline session kept for rendering; DLSS supported on the device: %s; upscale calls go to DLSS where possible",
                  streamline_dlss_supported() ? "yes" : "no");
        } else if (!streamline_shutdown()) {
            // A session without proxies can't hook presentation; never enter unhooked rendering after a failed
            // shutdown.
            LOG_E("main", "Cannot start native rendering after Streamline shutdown failed");
            return 1;
        } else {
            LOG_W("main", "DLSS is unavailable; using the existing FidelityFX provider");
        }
    }

    g_loader.run_main();
}
