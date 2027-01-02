// XPackage: package identity, install chunks and mounting.

#include "hle/xgameruntime/runtime_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/str.h"
#include "core/title.h"
#include "core/vfs.h"
#include "hle/xgameruntime/async.h"

namespace {

static HRESULT WINAPI XGameGetXboxTitleId(RuntimeSelf, u32* title_id) {
    if (!title_id)
        return E_INVALIDARG;
    if (!g_title.title_id[0]) {
        LOG_W("xgr", "XGameGetXboxTitleId: the package does not declare a title id");
        return HRESULT_FROM_WIN32(ERROR_NOT_FOUND);
    }
    *title_id = (u32)strtoul(g_title.title_id, nullptr, 16);
    return S_OK;
}

enum PackageKind : u32 {
    PACKAGE_KIND_GAME = 0,
    PACKAGE_KIND_CONTENT = 1,
    PACKAGE_KIND_PUBLISHER_CONTENT = 2,
};

enum PackageChunkAvailability : u32 {
    PACKAGE_CHUNK_READY = 0,
};

struct PackageVersion {
    union {
        struct {
            u16 major;
            u16 minor;
            u16 build;
            u16 revision;
        };
        u64 value;
    };
};

struct PackageDetails {
    const char* package_identifier;
    PackageVersion version;
    u32 kind;
    const char* display_name;
    const char* description;
    const char* publisher;
    const char* store_id;
    bool installing;
    u32 index;
    u32 count;
    bool age_restricted;
    const char* title_id;
};

struct PackageInstallationProgress {
    u64 total_bytes;
    u64 installed_bytes;
    u64 launch_bytes;
    bool launchable;
    bool completed;
};

static_assert(sizeof(PackageVersion) == 8, "PackageVersion size mismatch");
static_assert(sizeof(PackageDetails) == 0x50, "PackageDetails size mismatch");
static_assert(sizeof(PackageInstallationProgress) == 32, "PackageInstallationProgress size mismatch");

static void* const k_install_monitor_handle = (void*)(uintptr_t)0x504B474Dull;
static volatile LONG64 g_install_progress_token = 0;

typedef bool(CALLBACK* PackageEnumerationCallback)(void* context, const PackageDetails* details);

// Stable opaque package identifier (<= 32 chars + NUL, XPACKAGE_IDENTIFIER_MAX_LENGTH = 33).
static void current_package_id(char* out, usize cap) {
    const char* src = g_title.store_id[0]   ? g_title.store_id
                      : g_title.title_id[0] ? g_title.title_id
                                            : "00000000";
    snprintf(out, cap, "%.32s", src);
}

static HRESULT WINAPI XPackageGetCurrentProcessPackageIdentifier(RuntimeSelf, usize buffer_size,
                                                                 char* buffer) {
    if (!buffer)
        return E_INVALIDARG;
    char id[33];
    current_package_id(id, sizeof(id));
    usize need = strlen(id) + 1;
    if (buffer_size < need)
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    memcpy(buffer, id, need);
    return S_OK;
}

static bool WINAPI XPackageIsPackagedProcess(RuntimeSelf) {
    return true;
}

static HRESULT WINAPI XPackageCreateInstallationMonitor(RuntimeSelf, const char* package_identifier,
                                                        u32 selector_count, const void* selectors,
                                                        u32 min_update_interval_ms, void* queue,
                                                        void** monitor) {
    (void)selector_count;
    (void)selectors;
    (void)min_update_interval_ms;
    (void)queue;
    if (!package_identifier || !monitor)
        return E_INVALIDARG;
    *monitor = k_install_monitor_handle;
    return S_OK;
}

static void WINAPI XPackageCloseInstallationMonitorHandle(RuntimeSelf, void* monitor) {
    (void)monitor;
}

static void WINAPI XPackageGetInstallationProgress(RuntimeSelf, void* monitor,
                                                   PackageInstallationProgress* progress) {
    (void)monitor;
    if (!progress)
        return;
    memset(progress, 0, sizeof(*progress));
    progress->total_bytes = 1024;
    progress->installed_bytes = 1024;
    progress->launch_bytes = 1024;
    progress->launchable = true;
    progress->completed = true;
}

static bool WINAPI XPackageUpdateInstallationMonitor(RuntimeSelf, void* monitor) {
    (void)monitor;
    return false;
}

struct PackageRegistrationToken {
    u64 value;
};

static HRESULT WINAPI XPackageRegisterInstallationProgressChanged(RuntimeSelf, void* monitor, void* context,
                                                                  void* callback,
                                                                  PackageRegistrationToken* token) {
    (void)context;
    if (!monitor || !callback || !token)
        return E_INVALIDARG;
    token->value = (u64)InterlockedIncrement64(&g_install_progress_token);
    return S_OK;
}

static bool WINAPI XPackageUnregisterInstallationProgressChanged(RuntimeSelf, void* monitor,
                                                                 PackageRegistrationToken token, bool wait) {
    (void)monitor;
    (void)token;
    (void)wait;
    return true;
}

static HRESULT WINAPI XPackageGetUserLocale(RuntimeSelf, usize locale_size, char* locale) {
    if (!locale)
        return E_INVALIDARG;
    wchar_t wide[LOCALE_NAME_MAX_LENGTH] = {};
    char utf8[LOCALE_NAME_MAX_LENGTH * 3] = {};
    if (GetUserDefaultLocaleName(wide, LOCALE_NAME_MAX_LENGTH) > 0 &&
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, utf8, (int)sizeof(utf8), nullptr, nullptr) > 0 &&
        utf8[0]) {
        // converted host locale
    } else {
        strcpy(utf8, "en-US");
    }
    usize need = strlen(utf8) + 1;
    if (locale_size < need)
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    memcpy(locale, utf8, need);
    return S_OK;
}

static HRESULT WINAPI XPackageFindChunkAvailability(RuntimeSelf, const char* package_identifier,
                                                    u32 selector_count, const void* selectors,
                                                    u32* availability) {
    (void)selector_count;
    (void)selectors;
    if (!package_identifier || !availability)
        return E_INVALIDARG;
    *availability = PACKAGE_CHUNK_READY;
    return S_OK;
}

// Returns whether the title wants more.
static bool report_package(const TitleInfo& package, const char* id, u32 kind, u32 index, u32 count,
                           void* context, PackageEnumerationCallback callback) {
    char display_utf8[512] = {};
    if (package.display_name[0])
        WideCharToMultiByte(CP_UTF8, 0, package.display_name, -1, display_utf8, (int)sizeof(display_utf8),
                            nullptr, nullptr);

    PackageDetails details = {};
    details.package_identifier = id;
    details.version.major = package.version_major;
    details.version.minor = package.version_minor;
    details.version.build = package.version_build;
    details.version.revision = package.version_revision;
    details.kind = kind;
    details.display_name = display_utf8;
    details.description = package.description[0] ? package.description : display_utf8;
    details.publisher = package.publisher_display_name;
    details.store_id = package.store_id;
    details.installing = false;
    details.index = index;
    details.count = count;
    details.age_restricted = false;
    details.title_id = package.title_id[0] ? package.title_id : g_title.title_id;
    return callback(context, &details);
}

static HRESULT WINAPI XPackageEnumeratePackages(RuntimeSelf, u32 kind, u32 scope, void* context,
                                                PackageEnumerationCallback callback) {
    (void)scope;
    if (!callback)
        return E_INVALIDARG;
    if (kind == PACKAGE_KIND_GAME) {
        char id[33];
        current_package_id(id, sizeof(id));
        report_package(g_title, id, kind, 0, 1, context, callback);
    } else if (kind == PACKAGE_KIND_CONTENT) {
        for (u32 i = 0; i < g_add_ons.count; i++)
            if (!report_package(g_add_ons[i], g_add_ons[i].store_id, kind, i, g_add_ons.count, context,
                                callback))
                break;
    }
    return S_OK;
}

static HRESULT WINAPI XPackageGetPackageKind(RuntimeSelf, const char* package_identifier, u32* kind) {
    if (!package_identifier || !kind)
        return E_INVALIDARG;
    *kind = title_add_on(package_identifier) ? PACKAGE_KIND_CONTENT : PACKAGE_KIND_GAME;
    return S_OK;
}

static const char k_mount_identity[] = "XPackageMountWithUiAsync";

// An add-on is always mounted, so its entry in g_add_ons is the mount handle.
static HRESULT CALLBACK mount_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        XAsyncComplete(nullptr, data->async, S_OK, sizeof(void*));
        return S_OK;
    case XASYNC_OP_GET_RESULT:
        *(void**)data->buffer = data->context;
        return S_OK;
    default:
        return S_OK;
    }
}

static HRESULT WINAPI XPackageMountWithUiAsync(RuntimeSelf, const char* package_identifier,
                                               XAsyncBlock* async) {
    if (!package_identifier || !async)
        return E_INVALIDARG;
    const TitleInfo* add_on = title_add_on(package_identifier);
    if (!add_on) {
        LOG_W("xgr", "XPackageMountWithUiAsync: no add-on %s", package_identifier);
        return HRESULT_FROM_WIN32(ERROR_NOT_FOUND);
    }
    return XAsyncBegin(nullptr, async, (void*)add_on, k_mount_identity, k_mount_identity, mount_provider);
}

static HRESULT WINAPI XPackageMountWithUiResult(RuntimeSelf, XAsyncBlock* async, void** mount) {
    if (!mount)
        return E_INVALIDARG;
    return XAsyncGetResult(nullptr, async, k_mount_identity, sizeof(void*), mount, nullptr);
}

static HRESULT WINAPI XPackageGetMountPathSize(RuntimeSelf, const TitleInfo* mount, usize* path_size) {
    if (!mount || !path_size)
        return E_INVALIDARG;
    char path[MAX_PATH];
    vfs_add_on_path(*mount, path, sizeof(path));
    *path_size = strlen(path) + 1;
    return S_OK;
}

static HRESULT WINAPI XPackageGetMountPath(RuntimeSelf, const TitleInfo* mount, usize path_size, char* path) {
    usize need;
    HRESULT hr = XPackageGetMountPathSize(nullptr, mount, &need);
    if (FAILED(hr) || !path)
        return E_INVALIDARG;
    if (path_size < need)
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);
    vfs_add_on_path(*mount, path, path_size);
    return S_OK;
}

static void WINAPI XPackageCloseMountHandle(RuntimeSelf, const TitleInfo* mount) {
    (void)mount;
}

} // namespace

// --- interface tables ----------------------------------------------------------------------------

static const GUID k_XGame_provider = {
    0x973a344e, 0x24bf, 0x4d0f, {0x84, 0x57, 0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29}};
static const GUID k_XGame_iids[] = {
    {0x2549f142, 0x6419, 0x4a06, {0x97, 0xb5, 0x93, 0x1a, 0xab, 0x7c, 0x2f, 0x34}},
};
static const RuntimeMethod k_XGame_methods[] = {
    {3, "XGameGetXboxTitleId", (void*)&XGameGetXboxTitleId},
    {4, "XLaunchNewGame", nullptr},
    {5, "XLaunchRestartOnCrash", nullptr},
};
extern const RuntimeApi g_runtime_api_XGame =
    RUNTIME_API("XGame", &k_XGame_provider, k_XGame_iids, k_XGame_methods);

static const GUID k_XPackage_provider = {
    0xaf406016, 0xe850, 0x4aa8, {0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e}};
static const GUID k_XPackage_iids[] = {
    {0x0b9d556e, 0xab70, 0x43f4, {0xba, 0xa0, 0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40}},
    {0x3720de07, 0xe8e4, 0x44a3, {0xad, 0x32, 0xb3, 0x59, 0xe8, 0xad, 0xbe, 0x55}},
};
static const RuntimeMethod k_XPackage_methods[] = {
    {3, "XPackageGetCurrentProcessPackageIdentifier", (void*)&XPackageGetCurrentProcessPackageIdentifier},
    {4, "XPackageIsPackagedProcess", (void*)&XPackageIsPackagedProcess},
    {5, "XPackageCreateInstallationMonitor", (void*)&XPackageCreateInstallationMonitor},
    {6, "XPackageCloseInstallationMonitorHandle", (void*)&XPackageCloseInstallationMonitorHandle},
    {7, "XPackageGetInstallationProgress", (void*)&XPackageGetInstallationProgress},
    {8, "XPackageUpdateInstallationMonitor", (void*)&XPackageUpdateInstallationMonitor},
    {9, "XPackageRegisterInstallationProgressChanged", (void*)&XPackageRegisterInstallationProgressChanged},
    {10, "XPackageUnregisterInstallationProgressChanged",
     (void*)&XPackageUnregisterInstallationProgressChanged},
    {11, "XPackageGetUserLocale", (void*)&XPackageGetUserLocale},
    {12, "XPackageFindChunkAvailability", (void*)&XPackageFindChunkAvailability},
    {13, "XPackageEnumerateChunkAvailability", nullptr},
    {14, "XPackageChangeChunkInstallOrder", nullptr},
    {15, "XPackageInstallChunks", nullptr},
    {16, "XPackageInstallChunksAsync", nullptr},
    {17, "XPackageInstallChunksResult", nullptr},
    {18, "XPackageEstimateDownloadSize", nullptr},
    {19, "XPackageUninstallChunks", nullptr},
    {22, "XPackageUnregisterPackageInstalled", nullptr},
    {24, "XPackageGetMountPathSize", (void*)&XPackageGetMountPathSize},
    {25, "XPackageGetMountPath", (void*)&XPackageGetMountPath},
    {26, "XPackageCloseMountHandle", (void*)&XPackageCloseMountHandle},
    {27, "XPackageGetIdentifier", nullptr},
    {30, "XPackageGetWriteStats", nullptr},
    {32, "XPackageUninstallUWPInstance", nullptr},
    {33, "XPackageEnumerateFeatures", nullptr},
    {34, "XPackageUninstallPackage", nullptr},
    {37, "XPackageMountWithUiAsync", (void*)&XPackageMountWithUiAsync},
    {38, "XPackageMountWithUiResult", (void*)&XPackageMountWithUiResult},
    {39, "XPackageEnumeratePackages", (void*)&XPackageEnumeratePackages},
    {40, "XPackageRegisterPackageInstalled", nullptr},
    {41, "XPackageGetPackageKind", (void*)&XPackageGetPackageKind},
};
extern const RuntimeApi g_runtime_api_XPackage =
    RUNTIME_API("XPackage", &k_XPackage_provider, k_XPackage_iids, k_XPackage_methods);
