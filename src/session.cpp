// Private desktop adapter. No paths, settings or title arguments on the host command line.
#include "runtime.h"
#include "hle/xgameruntime/user.h"
#include "common/str.h"

#include <stdlib.h>

namespace {
HANDLE events;

// One bounded v2/v3 request on stdin (launcher/src-tauri/src/launch.rs): little-endian u32
// scalars, text_units of NUL-terminated UTF-16 fields, and the optional account payload.
// v3 appends a validated offline-only gamertag; the v2 layout remains accepted.
struct Request {
    u32 version, console, break_on_stub, gpu_warp, profile, frame_dump, frame_dump_at, dump_threads_after;
    u32 gpu_debug, gpu_dred, gpu_serialize, frame_stats, no_warm_pipelines, dxil_validate;
    u32 fullscreen, vsync, output_height, dlss_mode, fsr_mode;
    u32 text_units, account_mode, no_store_patches, warm_all_pipelines, kbm, local_players, lan_port;
};
static_assert(sizeof(Request) == 26 * sizeof(u32));
static_assert(sizeof(wchar_t) == sizeof(u16));
constexpr u32 inherit = UINT32_MAX;

bool read_exact(HANDLE input, void* dest, DWORD size) {
    auto* out = static_cast<u8*>(dest);
    while (size) {
        DWORD n;
        if (!ReadFile(input, out, size, &n, nullptr) || !n)
            return false;
        size -= n;
        out += n;
    }
    return true;
}

bool valid_height(u32 value) {
    for (unsigned height : output_heights)
        if (value == height)
            return true;
    return value == inherit;
}

bool valid_key(const wchar_t* key) {
    return !wcscmp(key, L"Home") || !wcscmp(key, L"Insert") ||
           (key[0] == 'F' && key[1] >= '2' && key[1] <= '8' && !key[2]);
}

bool toggle(const char* key, const wchar_t* value) {
    if (!wcscmp(value, L"inherit"))
        return true;
    if (!wcscmp(value, L"on"))
        return !_putenv_s(key, "1");
    return !wcscmp(value, L"off") && !_putenv_s(key, "0");
}

bool decode(const Request& r, const wchar_t* text, LaunchConfig& opt) {
    if (r.console > 1 || r.break_on_stub > 1 || r.gpu_warp > 1 || r.profile > 1 ||
        r.frame_dump > 1 || r.frame_dump_at > 86400 || r.dump_threads_after > 86400 || r.gpu_debug > 1 ||
        r.gpu_dred > 1 || r.gpu_serialize > 1 || r.frame_stats > 1 || r.no_warm_pipelines > 1 ||
        r.dxil_validate > 1 || (r.fullscreen != inherit && r.fullscreen > 1) ||
        (r.vsync != inherit && r.vsync > 1) || !valid_height(r.output_height) ||
        (r.dlss_mode != inherit && r.dlss_mode > (u32)UpscaleMode::UltraPerformance) ||
        (r.fsr_mode != inherit && r.fsr_mode > (u32)UpscaleMode::UltraPerformance) ||
        r.account_mode > (u32)LaunchAccount::Linked || r.no_store_patches > 1 || r.warm_all_pipelines > 1 ||
        r.kbm > 1 || r.local_players < 1 || r.local_players > 4 || (r.lan_port && r.lan_port < 1024) ||
        r.lan_port > 65535)
        return false;

    enum Field { Path, Model, Upscaler, Level, Watch, Trace, Args, Overlay, Cache, Backend, HudKey, PanelKey, Gamertag, Count };
    const wchar_t* field[Count]{};
    const usize field_count = r.version == 3 ? Count : Gamertag;
    const wchar_t* end = text + r.text_units;
    for (usize i = 0; i < field_count; ++i) {
        field[i] = text;
        while (text != end && *text)
            ++text;
        if (text == end)
            return false;
        ++text;
    }
    if (text != end || !*field[Path] || wcslen(field[Path]) >= MAX_PATH ||
        wcslen(field[Watch]) >= ARRAY_COUNT(opt.watch_write) || wcslen(field[Trace]) >= ARRAY_COUNT(opt.trace_exec) ||
        wcslen(field[Args]) >= ARRAY_COUNT(opt.title_args) || !valid_key(field[HudKey]) || !valid_key(field[PanelKey]) ||
        !wcscmp(field[HudKey], field[PanelKey]))
        return false;
    if (r.version == 3) {
        if (r.account_mode != (u32)LaunchAccount::Offline || !valid_offline_gamertag(field[Gamertag]))
            return false;
        str_copy_w(opt.offline_gamertag, ARRAY_COUNT(opt.offline_gamertag), field[Gamertag]);
    }
    opt.title_path = field[Path];
    opt.model_given = wcscmp(field[Model], L"auto") != 0;
    if (opt.model_given && !console_model_parse(field[Model], &opt.model))
        return false;
    UserSettings& s = opt.settings;
    if (wcscmp(field[Upscaler], L"auto")) {
        opt.force_fsr = !wcscmp(field[Upscaler], L"fsr");
        s.dlss = !wcscmp(field[Upscaler], L"dlss");
        if (!opt.force_fsr && !s.dlss)
            return false;
    }
    constexpr const wchar_t* levels[] = {L"trace", L"debug", L"info", L"warn", L"error"};
    u32 level = 0;
    while (level < ARRAY_COUNT(levels) && wcscmp(field[Level], levels[level]))
        ++level;
    if (level == ARRAY_COUNT(levels))
        return false;
    opt.log_level = (LogLevel)level;
    opt.account = (LaunchAccount)r.account_mode;
    opt.no_store_patches = r.no_store_patches != 0;
    opt.warm_all_pipelines = r.warm_all_pipelines != 0;
    opt.kbm = r.kbm != 0;
    opt.local_players = r.local_players;
    opt.lan_port = r.lan_port;
    opt.console = r.console != 0;
    opt.break_on_stub = r.break_on_stub != 0;
    opt.gpu_warp = r.gpu_warp != 0;
    opt.profile = r.profile != 0;
    opt.frame_dump = r.frame_dump || r.frame_dump_at;
    opt.frame_dump_at = r.frame_dump_at;
    opt.dump_threads_after = r.dump_threads_after;
    s.gpu_debug = r.gpu_debug != 0;
    s.gpu_dred = r.gpu_dred != 0;
    s.gpu_serialize = r.gpu_serialize != 0;
    s.frame_stats = r.frame_stats != 0;
    s.no_warm_pipelines = r.no_warm_pipelines != 0;
    if (r.fullscreen != inherit)
        s.fullscreen = r.fullscreen != 0;
    if (r.vsync != inherit)
        s.vsync = r.vsync != 0;
    if (r.output_height != inherit)
        s.output_height = r.output_height;
    if (r.dlss_mode != inherit)
        s.dlss_mode = (UpscaleMode)r.dlss_mode;
    if (r.fsr_mode != inherit)
        s.fsr_mode = (UpscaleMode)r.fsr_mode;
    if ((*field[Watch] && !str_to_narrow(opt.watch_write, ARRAY_COUNT(opt.watch_write), field[Watch])) ||
        (*field[Trace] && !str_to_narrow(opt.trace_exec, ARRAY_COUNT(opt.trace_exec), field[Trace])))
        return false;
    str_copy_w(opt.title_args, ARRAY_COUNT(opt.title_args), field[Args]);

    // Existing subsystems and warm helpers consume these via both getenv and Win32.
    // Set only known keys in this isolated process, never in the frontend.
    char hud[8], panel[8];
    str_to_narrow(hud, ARRAY_COUNT(hud), field[HudKey]);
    str_to_narrow(panel, ARRAY_COUNT(panel), field[PanelKey]);
    if (wcscmp(field[Backend], L"inherit")) {
        const bool dxil = !wcscmp(field[Backend], L"dxil");
        if ((!dxil && wcscmp(field[Backend], L"hlsl")) || _putenv_s("SLUDGE_SHADER_BACKEND", dxil ? "dxil" : "hlsl"))
            return false;
    }
    return toggle("SLUDGE_OVERLAY", field[Overlay]) && toggle("SLUDGE_SHADER_CACHE", field[Cache]) &&
           (!r.dxil_validate || !_putenv_s("SLUDGE_DXIL_VALIDATE", "1")) &&
           !_putenv_s("SLUDGE_OVERLAY_KEY", hud) && !_putenv_s("SLUDGE_SETTINGS_KEY", panel);
}

void report(LaunchPhase phase, const wchar_t* detail) {
    u16 header[] = {(u16)phase, (u16)(detail ? wcslen(detail) : 0)};
    DWORD written;
    if (WriteFile(events, header, sizeof(header), &written, nullptr) && written == sizeof(header) && header[1])
        WriteFile(events, detail, header[1] * sizeof(wchar_t), &written, nullptr);
}
} // namespace

int launch_main(int argc, wchar_t**) {
    HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    events = GetStdHandle(STD_OUTPUT_HANDLE);
    if (argc != 1 || GetFileType(input) != FILE_TYPE_PIPE || GetFileType(events) != FILE_TYPE_PIPE)
        return 1;
    if (!SetHandleInformation(events, HANDLE_FLAG_INHERIT, 0) || !SetStdHandle(STD_OUTPUT_HANDLE, nullptr)) {
        report(LaunchPhase::Failed, L"Could not isolate the desktop event pipe.");
        return 1;
    }
    // Read the settings before the account payload, which can include profile pictures. The
    // account reader allocates only its validated length and owns any views it retains.
    Request request;
    wchar_t text[4096];
    LaunchConfig config{};
    constexpr wchar_t invalid_request[] = L"Invalid or incompatible sludgemu launch request.";
    const wchar_t* error = nullptr;
    if (!read_exact(input, &request, sizeof(request)) || (request.version != 2 && request.version != 3) ||
        request.text_units > ARRAY_COUNT(text) ||
        !read_exact(input, text, (DWORD)(request.text_units * sizeof(wchar_t))) ||
        !decode(request, text, config)) {
        error = invalid_request;
    } else if (!runtime_read_account(config, input)) {
        error = launch_account_error;
    } else {
        u8 extra;
        DWORD n;
        if (ReadFile(input, &extra, sizeof(extra), &n, nullptr) ? n != 0 : GetLastError() != ERROR_BROKEN_PIPE)
            error = invalid_request;
    }
    SetStdHandle(STD_INPUT_HANDLE, nullptr);
    CloseHandle(input);
    if (error) {
        report(LaunchPhase::Failed, error);
        return 1;
    }
    return runtime_run(config, report);
}
