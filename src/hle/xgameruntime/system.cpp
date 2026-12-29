// System-level runtime APIs: console identity, title identity, launching, display, feature
// availability, error reporting, game events, persistent local storage and networking.

#include "hle/xgameruntime/runtime_api.h"

#include <stdio.h>
#include <stdlib.h>

#include "common/log.h"
#include "core/console_profile.h"
#include "core/title.h"
#include "gpu/presenter.h"
#include "hle/xgameruntime/display_timeout.h"
#include "hle/xgameruntime/launch.h"
#include "hle/xgameruntime/user.h"

// --- display -------------------------------------------------------------------------------------

enum HdrModeResult : u32 {
    HDR_MODE_UNKNOWN = 0,
    HDR_MODE_ENABLED = 1,
    HDR_MODE_DISABLED = 2,
};

struct HdrModeInfo {
    f32 min_tone_map_luminance;
    f32 max_tone_map_luminance;
    f32 max_full_frame_tone_map_luminance;
};

// HDR is the user's choice in Windows' display settings: titles get it where it is on. The preference is
// for displays that can't do HDR at high refresh rates.
static u32 WINAPI XDisplayTryEnableHdrMode(RuntimeSelf, u32, HdrModeInfo* info) {
    DisplayLuminance l = {};
    bool hdr = presenter_display_hdr(&l);
    if (info)
        *info = {l.min, l.max, l.max_full_frame};
    LOG_I("xgr", "XDisplayTryEnableHdrMode: %s (%.4f to %.0f nits, %.0f full frame)",
          hdr ? "enabled" : "disabled, the display is in SDR mode", l.min, l.max, l.max_full_frame);
    return hdr ? HDR_MODE_ENABLED : HDR_MODE_DISABLED;
}

// --- persistent local storage --------------------------------------------------------------------
// A per-title directory under the user's local app data, with the quota the package declares. It is
// the title data folder's storage\, the name other compatibility layers use, so a copied folder works
// as it is. Builds before called it PersistentLocalStorage: that folder is moved once.

struct PlsSpaceInfo {
    u64 available_free_bytes;
    u64 total_free_bytes;
    u64 used_bytes;
    u64 total_bytes;
};

static BOOL CALLBACK move_old_pls(INIT_ONCE*, void*, void**) {
    wchar_t dir[MAX_PATH], old[MAX_PATH];
    if (!title_data_dir(L"storage", dir, MAX_PATH))
        return TRUE;
    usize n = wcslen(dir);
    if (n < 9)
        return TRUE;
    dir[n - 1] = 0; // no trailing backslash
    _snwprintf(old, MAX_PATH, L"%.*sPersistentLocalStorage", (int)(n - 8), dir);
    old[MAX_PATH - 1] = 0;
    // Only into an empty storage folder (RemoveDirectoryW refuses others).
    if (GetFileAttributesW(old) != INVALID_FILE_ATTRIBUTES && RemoveDirectoryW(dir)) {
        if (MoveFileW(old, dir))
            LOG_I("xgr", "persistent local storage moved to the storage folder");
        else
            CreateDirectoryW(dir, nullptr);
    }
    return TRUE;
}

static bool pls_dir(wchar_t* out, usize cap) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    InitOnceExecuteOnce(&once, move_old_pls, nullptr, nullptr);
    return title_data_dir(L"storage", out, cap);
}

static u64 directory_size(const wchar_t* dir) {
    wchar_t pattern[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s*", dir);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE)
        return 0;
    u64 total = 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0)
                continue;
            wchar_t sub[MAX_PATH];
            _snwprintf(sub, MAX_PATH, L"%s%s\\", dir, fd.cFileName);
            sub[MAX_PATH - 1] = 0;
            total += directory_size(sub);
        } else {
            total += ((u64)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return total;
}

// A drive's root, as on the console: titles take the drive out of the path and build theirs from it.
static const char k_pls_path[] = "P:\\";

static HRESULT WINAPI XPersistentLocalStorageGetPathSize(RuntimeSelf, usize* size) {
    if (!size)
        return E_FAIL;
    *size = sizeof(k_pls_path);
    return S_OK;
}

static HRESULT WINAPI XPersistentLocalStorageGetPath(RuntimeSelf, usize size, char* path, usize* used) {
    wchar_t dir[MAX_PATH];
    if (!path || !pls_dir(dir, MAX_PATH))
        return E_FAIL;
    if (size < sizeof(k_pls_path))
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    memcpy(path, k_pls_path, sizeof(k_pls_path));
    if (used)
        *used = sizeof(k_pls_path);
    LOG_I("xgr", "persistent local storage: %s is %ls", k_pls_path, dir);
    return S_OK;
}

static HRESULT WINAPI XPersistentLocalStorageGetSpaceInfo(RuntimeSelf, PlsSpaceInfo* info) {
    wchar_t dir[MAX_PATH];
    if (!info || !pls_dir(dir, MAX_PATH))
        return E_FAIL;
    u64 used = directory_size(dir);
    u64 free_bytes = g_title.pls_quota > used ? g_title.pls_quota - used : 0;
    info->available_free_bytes = free_bytes;
    info->total_free_bytes = free_bytes;
    info->used_bytes = used;
    info->total_bytes = g_title.pls_quota;
    return S_OK;
}

// --- XSystem ------------------------------------------------------------------------------------

struct RuntimeVersion {
    u16 major;
    u16 minor;
    u16 build;
    u16 revision;
};

struct SystemAnalyticsInfo {
    RuntimeVersion os_version;
    RuntimeVersion hosting_os_version;
    char family[64];
    char form[64];
};

// Runtime interfaces are compiled C++ classes, so a struct return comes back through a hidden
// pointer passed after the object.
static SystemAnalyticsInfo* WINAPI XSystemGetAnalyticsInfo(RuntimeSelf, SystemAnalyticsInfo* ret) {
    memset(ret, 0, sizeof(*ret));
    const RuntimeVersion console_os = {10, 0, 25398, 0}; // the console OS's Windows core version
    ret->os_version = console_os;
    ret->hosting_os_version = console_os;
    strcpy(ret->family, "Xbox");
    strcpy(ret->form, console_profile().name);
    return ret;
}

// Only a native session has a host sandbox. The emulated offline console defaults to retail.
static HRESULT WINAPI XSystemGetXboxLiveSandboxId(RuntimeSelf, usize size, char* sandbox, usize* used) {
    static const char k_retail[] = "RETAIL";
    if (!sandbox)
        return E_INVALIDARG;
    if (size < 16) // XSystemXboxLiveSandboxIdMaxBytes, even for shorter sandbox names
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    if (g_account.native_session())
        return g_account.native.sandbox(size, sandbox, used);
    memcpy(sandbox, k_retail, sizeof(k_retail));
    if (used)
        *used = sizeof(k_retail);
    return S_OK;
}

static HRESULT WINAPI XSystemGetConsoleId(RuntimeSelf, usize size, char* console_id, usize* used) {
    static const char k_console_id[] = "534C5544.47454D55.00000000.00000001.01";
    static_assert(sizeof(k_console_id) == 39, "XSystemConsoleIdBytes mismatch");
    if (!console_id)
        return E_INVALIDARG;
    if (size < sizeof(k_console_id))
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    memcpy(console_id, k_console_id, sizeof(k_console_id));
    if (used)
        *used = sizeof(k_console_id);
    return S_OK;
}

static HRESULT WINAPI XSystemGetAppSpecificDeviceId(RuntimeSelf, usize size, char* device_id, usize* used) {
    static const char k_device_id[] = "c2x1ZGdlbXUtZGV2aWNlLWlkLTAwMDAwMDAwMDAwMDA=";
    static_assert(sizeof(k_device_id) == 45, "XSystemAppSpecificDeviceIdBytes mismatch");
    if (!device_id)
        return E_INVALIDARG;
    if (size < sizeof(k_device_id))
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    memcpy(device_id, k_device_id, sizeof(k_device_id));
    if (used)
        *used = sizeof(k_device_id);
    return S_OK;
}

// Offline telemetry events are dropped silently, matching retail offline behavior.
static HRESULT WINAPI XGameEventWrite(RuntimeSelf, void* user, const char* service_config_id,
                                      const char* play_session_id, const char* event_name,
                                      const char* dimensions_json, const char* measurements_json) {
    (void)user;
    (void)service_config_id;
    (void)play_session_id;
    (void)event_name;
    (void)dimensions_json;
    (void)measurements_json;
    return S_OK;
}

// --- feature availability ------------------------------------------------------------------------

// Runtime feature areas, numbered as titles pass them.
enum RuntimeFeature : u32 {
    FEATURE_GAME_STREAMING = 21,
};

// A console has every feature area. Game streaming is the exception: it only exists when the
// title runs in a cloud streaming session, which never applies here.
static bool WINAPI XGameRuntimeIsFeatureAvailable(RuntimeSelf, u32 feature) {
    return feature != FEATURE_GAME_STREAMING;
}

// --- interface tables ----------------------------------------------------------------------------

static const GUID k_XSystem_provider = {
    0xe349bd1a, 0xfc20, 0x4e40, {0xb9, 0x9c, 0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f}};
static const GUID k_XSystem_iids[] = {
    {0x1861cf2e, 0xe18b, 0x4834, {0xa9, 0xf5, 0xb4, 0xa4, 0xe6, 0xef, 0xb4, 0xcf}},
    {0x6fd71f09, 0x7513, 0x49f0, {0x89, 0xbc, 0xbf, 0xaf, 0x5d, 0xf6, 0xf8, 0x52}},
};
static const RuntimeMethod k_XSystem_methods[] = {
    {3, "XSystemGetConsoleId", (void*)&XSystemGetConsoleId},
    {4, "XSystemGetXboxLiveSandboxId", (void*)&XSystemGetXboxLiveSandboxId},
    {5, "XSystemGetAppSpecificDeviceId", (void*)&XSystemGetAppSpecificDeviceId},
    {6, "XSystemHandleTrack", nullptr},
    {7, "XSystemIsHandleValid", nullptr},
    {8, "XSystemAllowFullDownloadBandwidth", nullptr},
};
extern const RuntimeApi g_runtime_api_XSystem =
    RUNTIME_API("XSystem", &k_XSystem_provider, k_XSystem_iids, k_XSystem_methods);

static const GUID k_XSystemAnalytics_provider = {
    0xb884675d, 0xb738, 0x4a9c, {0x81, 0x5d, 0x9a, 0x9a, 0x1e, 0x0c, 0x6c, 0x9b}};
static const GUID k_XSystemAnalytics_iids[] = {
    {0xb884675d, 0xb738, 0x4a9c, {0x81, 0x5d, 0x9a, 0x9a, 0x1e, 0x0c, 0x6c, 0x9b}},
};
static const RuntimeMethod k_XSystemAnalytics_methods[] = {
    {3, "XSystemGetAnalyticsInfo", (void*)&XSystemGetAnalyticsInfo},
};
extern const RuntimeApi g_runtime_api_XSystemAnalytics = RUNTIME_API(
    "XSystemAnalytics", &k_XSystemAnalytics_provider, k_XSystemAnalytics_iids, k_XSystemAnalytics_methods);

static const GUID k_XLaunch_provider = {
    0x1b339674, 0x328d, 0x4283, {0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39}};
static const GUID k_XLaunch_iids[] = {
    {0x1b339674, 0x328d, 0x4283, {0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39}},
};
static const RuntimeMethod k_XLaunch_methods[] = {
    {3, "XLaunchUri", (void*)&XLaunchUri},
    {4, "XDisplayAcquireTimeoutDeferral", (void*)&XDisplayAcquireTimeoutDeferral},
    {5, "XDisplayCloseTimeoutDeferralHandle", (void*)&XDisplayCloseTimeoutDeferralHandle},
};
extern const RuntimeApi g_runtime_api_XLaunch =
    RUNTIME_API("XLaunch", &k_XLaunch_provider, k_XLaunch_iids, k_XLaunch_methods);

static const GUID k_XDisplay_provider = {
    0x03f0fe74, 0xfdd9, 0x4e5c, {0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5}};
static const GUID k_XDisplay_iids[] = {
    {0x35f07670, 0x706e, 0x4bfb, {0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3}},
};
static const RuntimeMethod k_XDisplay_methods[] = {
    {4, "XDisplayTryEnableHdrMode", (void*)&XDisplayTryEnableHdrMode},
};
extern const RuntimeApi g_runtime_api_XDisplay =
    RUNTIME_API("XDisplay", &k_XDisplay_provider, k_XDisplay_iids, k_XDisplay_methods);

static const GUID k_XGameRuntimeFeature_provider = {
    0x8836fe87, 0xedb9, 0x4fe3, {0x8d, 0xad, 0x05, 0xf0, 0xd2, 0xcd, 0x5b, 0x40}};
static const GUID k_XGameRuntimeFeature_iids[] = {
    {0x8836fe87, 0xedb9, 0x4fe3, {0x8d, 0xad, 0x05, 0xf0, 0xd2, 0xcd, 0x5b, 0x40}},
};
static const RuntimeMethod k_XGameRuntimeFeature_methods[] = {
    {3, "XGameRuntimeIsFeatureAvailable", (void*)&XGameRuntimeIsFeatureAvailable},
};
extern const RuntimeApi g_runtime_api_XGameRuntimeFeature =
    RUNTIME_API("XGameRuntimeFeature", &k_XGameRuntimeFeature_provider, k_XGameRuntimeFeature_iids,
                k_XGameRuntimeFeature_methods);

static const GUID k_XError_provider = {
    0x8ca467f7, 0x22e8, 0x4096, {0x84, 0x56, 0xbb, 0x8a, 0xa1, 0x3f, 0x79, 0xd8}};
static const GUID k_XError_iids[] = {
    {0x8ca467f7, 0x22e8, 0x4096, {0x84, 0x56, 0xbb, 0x8a, 0xa1, 0x3f, 0x79, 0xd8}},
};
static const RuntimeMethod k_XError_methods[] = {
    {3, "XErrorReport", nullptr},
    {4, "XErrorSetCallback", nullptr},
    {5, "XErrorSetOptions", nullptr},
};
extern const RuntimeApi g_runtime_api_XError =
    RUNTIME_API("XError", &k_XError_provider, k_XError_iids, k_XError_methods);

static const GUID k_XGameEvent_provider = {
    0xbbfbdcc7, 0xbfe7, 0x409b, {0xa5, 0xca, 0xed, 0xf0, 0x54, 0x96, 0x0b, 0x4d}};
static const GUID k_XGameEvent_iids[] = {
    {0xbbfbdcc7, 0xbfe7, 0x409b, {0xa5, 0xca, 0xed, 0xf0, 0x54, 0x96, 0x0b, 0x4d}},
};
static const RuntimeMethod k_XGameEvent_methods[] = {
    {3, "XGameEventWrite", (void*)&XGameEventWrite},
};
extern const RuntimeApi g_runtime_api_XGameEvent =
    RUNTIME_API("XGameEvent", &k_XGameEvent_provider, k_XGameEvent_iids, k_XGameEvent_methods);

static const GUID k_XPersistentLocalStorage_provider = {
    0xf4faf4d4, 0x2d04, 0x4fce, {0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84}};
static const GUID k_XPersistentLocalStorage_iids[] = {
    {0xd29411df, 0x0794, 0x4553, {0x8b, 0x27, 0x95, 0xfc, 0x02, 0xd0, 0xf7, 0x5d}}, // older thunk libraries
    {0x41a4e10c, 0x5a7e, 0x41d9, {0x8c, 0x37, 0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6}},
};
static const RuntimeMethod k_XPersistentLocalStorage_methods[] = {
    {3, "XPersistentLocalStorageGetPathSize", (void*)&XPersistentLocalStorageGetPathSize},
    {4, "XPersistentLocalStorageGetPath", (void*)&XPersistentLocalStorageGetPath},
    {5, "XPersistentLocalStorageGetSpaceInfo", (void*)&XPersistentLocalStorageGetSpaceInfo},
    {6, "XPersistentLocalStoragePromptUserForSpaceAsync", nullptr},
    {7, "XPersistentLocalStoragePromptUserForSpaceResult", nullptr},
    {8, "XPersistentLocalStorageMountForPackage", nullptr},
};
extern const RuntimeApi g_runtime_api_XPersistentLocalStorage =
    RUNTIME_API("XPersistentLocalStorage", &k_XPersistentLocalStorage_provider, k_XPersistentLocalStorage_iids,
                k_XPersistentLocalStorage_methods);
