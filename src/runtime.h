#pragma once

#include <windows.h>
#include "common/log.h"
#include "core/console_profile.h"
#include "gpu/user_settings.h"

enum class LaunchAccount : u32 { Offline = 0, Profile, Native, Linked };

// One launch per process. title_path is borrowed until runtime_run returns or enters the title.
struct LaunchConfig {
    UserSettings settings = user_settings_load();
    LaunchAccount account;
    u64 selected_user;
    wchar_t offline_gamertag[25]; // Optional v3 UTF-16 display label; never a save key.
    u32 local_players; // zero reads the CLI's environment instead
    u32 lan_port;
    bool console;
    bool no_store_patches;
    bool warm_all_pipelines;
    bool kbm;
    bool break_on_stub;
    bool gpu_warp;
    bool force_fsr;
    bool profile;
    wchar_t profile_path[MAX_PATH];
    bool frame_dump;
    wchar_t frame_dump_dir[MAX_PATH];
    u32 frame_dump_at;
    ConsoleModel model;
    bool model_given;
    u32 dump_threads_after;
    char watch_write[128];
    char trace_exec[256];
    LogLevel log_level = LOG_LEVEL_INFO;
    const wchar_t* title_path;
    wchar_t title_args[4096];
};

// Wire values are stable across session protocol versions.
enum class LaunchPhase : u16 { Resolving = 1, Initializing, Loading, Warming, Graphics, Running, Failed };
using LaunchReport = void (*)(LaunchPhase phase, const wchar_t* detail);

// Consume the optional length-prefixed identity payload before starting the title.
inline constexpr wchar_t launch_account_error[] =
    L"Cannot load the selected launcher profile. Check Accounts before playing.";
bool runtime_read_account(LaunchConfig& config, HANDLE input);
int runtime_run(const LaunchConfig& config, LaunchReport report);
// Supplied by either the standalone CLI or the private desktop session adapter.
int launch_main(int argc, wchar_t** argv);
