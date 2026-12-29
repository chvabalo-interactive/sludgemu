// sludgemu — runs Xbox Series X|S titles on Windows desktop.
//
//   sludgemu-cli.exe [options] <package dir | title exe> [-- title arguments]
//
//   --console            open a console window if none is attached
//   --xbox-sign-in       use the official PC runtime for a trusted title with matching host identity
//   --log-level=LEVEL    trace | debug | info | warn | error (default: info)
//   --break-on-stub      break into the debugger when an unimplemented import is called
//   --no-store-patches   leave title code that stores to GPU-visible memory as it is (see docs/USAGE.md)
//   --gpu-debug          enable the D3D12 debug layer (and device removal reports)
//   --gpu-dred           enable device removal reports (DRED) without the D3D12 debug layer
//   --gpu-serialize      wait for the GPU after every title submission (timing diagnostics)
//   --gpu-warp           render with the software rasterizer (WARP) instead of the GPU
//   --upscaler=MODE      fsr | dlss (default: dlss; use FidelityFX for calls DLSS cannot take)
//   --frame-stats        log presents per second and the longest frame interval, every second
//   --frame-dump[=DIR]   F9 dumps what every pass of the next frame wrote (default DIR: frame_dumps)
//   --frame-dump-at=S    also dump the frame presented S seconds after the title's first present
//   --model=MODEL        console to present as: series-x or series-s (default: what the host fits)
//   --achievement-toast-position=POSITION  override the saved achievement notification placement for this run
//   --no-warm-pipelines  skip precompiling the compute pipelines earlier runs recorded
//   --warm-all-pipelines  first make every pipeline earlier runs recorded, used or not
//   --kbm                give the title a keyboard and mouse instead of mapping them to gamepad input
//   --dump-threads-after=N   log every thread's backtrace every N seconds (hang diagnosis)
//   --watch-write=SPEC       log each write to an 8-byte location ("module.dll+0xRVA" or "0xADDR")
//   --trace-exec=SPEC[,...]  log registers when up to three code locations run
//                            (SLUDGE_TRACE_SKIP=N skips the first N hits, SLUDGE_TRACE_DUMP=BYTES
//                            also dumps memory at pointer registers)

#include "runtime.h"
#include "common/str.h"

#include <stdio.h>
#include <stdlib.h>

static void cli_error(const wchar_t* fmt, const wchar_t* arg) {
    wchar_t msg[2048];
    _snwprintf_s(msg, ARRAY_COUNT(msg), _TRUNCATE, fmt, arg);
    char narrow[ARRAY_COUNT(msg) * 3];
    str_to_narrow(narrow, ARRAY_COUNT(narrow), msg);
    LOG_E("main", "%s", narrow);
}

static bool parse_options(int argc, wchar_t** argv, LaunchConfig* opt) {
    bool profile_account = false;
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
            if (opt->account == LaunchAccount::Offline)
                opt->account = LaunchAccount::Native;
        } else if (wcscmp(a, L"--xbox-sign-in-selected") == 0) {
            opt->account = LaunchAccount::Linked;
        } else if (wcscmp(a, L"--launcher-profile") == 0) {
            profile_account = true;
        } else if (wcscmp(a, L"--no-store-patches") == 0) {
            opt->no_store_patches = true;
        } else if (wcsncmp(a, L"--upscaler=", 11) == 0) {
            const wchar_t* mode = a + 11;
            if (wcscmp(mode, L"fsr") != 0 && wcscmp(mode, L"dlss") != 0) {
                cli_error(L"Unknown upscaler: %s\nUse fsr or dlss.", mode);
                return false;
            }
            opt->settings.dlss = wcscmp(mode, L"dlss") == 0;
            opt->force_fsr = !opt->settings.dlss;
        } else if (wcsncmp(a, L"--model=", 8) == 0) {
            opt->model_given = true;
            if (!console_model_parse(a + 8, &opt->model)) {
                cli_error(L"Unknown console model: %s\nUse series-x or series-s.", a + 8);
                return false;
            }
        } else if (std::wstring_view(a).starts_with(L"--achievement-toast-position=")) {
            const auto value = std::wstring_view(a).substr(std::wstring_view(L"--achievement-toast-position=").size());
            const auto position = parse_achievement_toast_position(value);
            if (!position) {
                cli_error(L"Unknown achievement toast position: %s\nUse game-default, bottom-center, bottom-left, bottom-right, top-center, top-left or top-right.", a);
                return false;
            }
            opt->settings.achievement_toast_position = *position;
        } else if (wcscmp(a, L"--gpu-debug") == 0) {
            opt->settings.gpu_debug = true;
        } else if (wcscmp(a, L"--gpu-dred") == 0) {
            opt->settings.gpu_dred = true;
        } else if (wcscmp(a, L"--gpu-serialize") == 0) {
            opt->settings.gpu_serialize = true;
        } else if (wcscmp(a, L"--gpu-warp") == 0) {
            opt->gpu_warp = true;
        } else if (wcscmp(a, L"--frame-stats") == 0) {
            opt->settings.frame_stats = true;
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
            opt->settings.no_warm_pipelines = true;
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
            cli_error(L"Unknown option: %s", a);
            return false;
        } else if (!opt->title_path) {
            opt->title_path = a;
        } else {
            break; // first unknown positional starts the title's own arguments
        }
    }
    if (profile_account) {
        if (opt->account != LaunchAccount::Offline) {
            cli_error(L"%s", L"Cannot combine --launcher-profile and --xbox-sign-in.");
            return false;
        }
        opt->account = LaunchAccount::Profile;
    }
    // Everything left goes to the title, re-quoted where needed.
    usize used = 0;
    for (; i < argc; i++) {
        bool quote = wcschr(argv[i], L' ') != nullptr;
        int n = _snwprintf_s(opt->title_args + used, ARRAY_COUNT(opt->title_args) - used, _TRUNCATE,
                             quote ? L"%s\"%s\"" : L"%s%s", used ? L" " : L"", argv[i]);
        if (n < 0) {
            opt->title_args[used] = 0;
            break;
        }
        used += (usize)n;
    }
    return true;
}

int launch_main(int argc, wchar_t** argv) {
    LaunchConfig opt{};
    if (!parse_options(argc, argv, &opt))
        return 1;
    if (!opt.title_path) {
        cli_error(L"Usage: %s [--console] [--log-level=LEVEL] <package directory | title exe> [-- args]",
                  L"sludgemu-cli.exe");
        return 1;
    }
    // Legacy direct account flags take the same snapshot or selector as the desktop protocol.
    if (opt.account == LaunchAccount::Profile || opt.account == LaunchAccount::Linked) {
        HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
        if (!runtime_read_account(opt, input)) {
            cli_error(L"%s", launch_account_error);
            return 1;
        }
        SetStdHandle(STD_INPUT_HANDLE, nullptr);
        CloseHandle(input);
    }
    return runtime_run(opt, nullptr);
}
