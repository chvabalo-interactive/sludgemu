#include "gpu/streamline.h"

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include <sl.h>
#include <sl_dlss.h>
#include <sl_security.h>

#include "common/log.h"
#include "common/str.h"
#include "gpu/dlss_params.h"

// What an upscale context's evaluations were set up for: a new size picks the mode again.
struct DlssViewport {
    u32 render_width, render_height, output_width, output_height;
    sl::DLSSMode mode;
};

// Session state: written by streamline_start on the main thread before the title's threads exist, then
// only read, except what the evaluations change (under `lock`).
static struct {
    HMODULE module;
    ID3D12Device* proxy_device;
    PFun_slUpgradeInterface* upgrade;
    PFun_slGetNativeInterface* get_native;
    bool dlss_supported; // slIsFeatureSupported after slSetD3DDevice (support can shrink once it is set)

    PFun_slGetNewFrameToken* new_token;
    PFun_slSetConstants* set_constants;
    PFun_slSetTagForFrame* set_tags;
    PFun_slEvaluateFeature* evaluate;
    PFun_slFreeResources* free_resources;
    PFun_slDLSSSetOptions* set_options;
    PFun_slDLSSGetOptimalSettings* get_optimal;

    SRWLOCK lock; // evaluations and releases (Streamline's per-viewport state, `viewports`, `frame`)
    volatile bool dlss_failed; // set by the first failed evaluation: later upscales go to FidelityFX
    u32 frame;
    DlssViewport viewports[DLSS_MAX_VIEWPORTS];
} g_sl = {};

static const char* result_name(sl::Result r) {
    switch (r) {
    case sl::Result::eOk:
        return "ok";
    case sl::Result::eErrorIO:
        return "IO error";
    case sl::Result::eErrorDriverOutOfDate:
        return "driver out of date";
    case sl::Result::eErrorOSOutOfDate:
        return "OS out of date";
    case sl::Result::eErrorOSDisabledHWS:
        return "hardware scheduling disabled";
    case sl::Result::eErrorDeviceNotCreated:
        return "device not created";
    case sl::Result::eErrorNoSupportedAdapterFound:
        return "no supported adapter";
    case sl::Result::eErrorAdapterNotSupported:
        return "adapter not supported";
    case sl::Result::eErrorNoPlugins:
        return "no plugins";
    case sl::Result::eErrorD3DAPI:
        return "D3D error";
    case sl::Result::eErrorDXGIAPI:
        return "DXGI error";
    case sl::Result::eErrorNVAPI:
        return "NVAPI error";
    case sl::Result::eErrorNGXFailed:
        return "NGX failed";
    case sl::Result::eErrorMissingProxy:
        return "missing proxy";
    case sl::Result::eErrorMissingResourceState:
        return "missing resource state";
    case sl::Result::eErrorInvalidIntegration:
        return "invalid integration";
    case sl::Result::eErrorMissingInputParameter:
        return "missing input parameter";
    case sl::Result::eErrorNotInitialized:
        return "not initialized";
    case sl::Result::eErrorComputeFailed:
        return "compute failed";
    case sl::Result::eErrorInitNotCalled:
        return "slInit not called";
    case sl::Result::eErrorInvalidParameter:
        return "invalid parameter";
    case sl::Result::eErrorMissingConstants:
        return "missing constants";
    case sl::Result::eErrorFeatureMissing:
        return "feature missing";
    case sl::Result::eErrorFeatureNotSupported:
        return "feature not supported";
    case sl::Result::eErrorFeatureFailedToLoad:
        return "feature failed to load";
    case sl::Result::eErrorInvalidState:
        return "invalid state";
    case sl::Result::eWarnOutOfVRAM:
        return "out of VRAM";
    default:
        return "error";
    }
}

static void on_sl_log(sl::LogType type, const char* message) {
    if (type == sl::LogType::eError)
        LOG_W("streamline", "%s", message);
    else
        LOG_D("streamline", "%s", message);
}

static FARPROC sl_proc(const char* name) {
    return GetProcAddress(g_sl.module, name);
}

// The DLSS functions evaluations use; false if one is missing.
static bool resolve_dlss_functions(PFun_slGetFeatureFunction* get_feature_function) {
    void* set_options = nullptr;
    void* get_optimal = nullptr;
    if (get_feature_function(sl::kFeatureDLSS, "slDLSSSetOptions", set_options) != sl::Result::eOk ||
        get_feature_function(sl::kFeatureDLSS, "slDLSSGetOptimalSettings", get_optimal) != sl::Result::eOk)
        return false;
    g_sl.set_options = (PFun_slDLSSSetOptions*)set_options;
    g_sl.get_optimal = (PFun_slDLSSGetOptimalSettings*)get_optimal;
    g_sl.new_token = (PFun_slGetNewFrameToken*)sl_proc("slGetNewFrameToken");
    g_sl.set_constants = (PFun_slSetConstants*)sl_proc("slSetConstants");
    g_sl.set_tags = (PFun_slSetTagForFrame*)sl_proc("slSetTagForFrame");
    g_sl.evaluate = (PFun_slEvaluateFeature*)sl_proc("slEvaluateFeature");
    g_sl.free_resources = (PFun_slFreeResources*)sl_proc("slFreeResources");
    return g_sl.set_options && g_sl.get_optimal && g_sl.new_token && g_sl.set_constants && g_sl.set_tags &&
           g_sl.evaluate && g_sl.free_resources;
}

// Loads the interposer from next to sludgemu.exe if NVIDIA signed it. The file stays open (no writes
// shared) from the check until it is loaded, so the checked image is the one loaded.
static HMODULE load_interposer(wchar_t* dir, usize dir_cap) {
    wchar_t exe[MAX_PATH], path[MAX_PATH];
    DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    if (!n || n >= MAX_PATH)
        return nullptr;
    path_dir_w(dir, dir_cap, exe);
    _snwprintf(path, MAX_PATH, L"%s\\sl.interposer.dll", dir);
    path[MAX_PATH - 1] = 0;
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        LOG_W("streamline", "no sl.interposer.dll next to sludgemu.exe (see THIRD_PARTY.md)");
        return nullptr;
    }
    HMODULE module = nullptr;
    if (!sl::security::verifyEmbeddedSignature(path))
        LOG_W("streamline", "sl.interposer.dll doesn't carry a valid NVIDIA signature; not loaded");
    else if (!(module = LoadLibraryExW(path, nullptr,
                                       LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)))
        LOG_W("streamline", "cannot load sl.interposer.dll (%lu)", GetLastError());
    CloseHandle(file);
    return module;
}

// Undoes a session that started but can't be used. A failed slShutdown leaves Streamline's state unknown:
// the module stays loaded then (with manual hooking it intercepts nothing we don't route to it).
static void end_session(PFun_slShutdown* shutdown) {
    if (g_sl.proxy_device) {
        g_sl.proxy_device->Release();
        g_sl.proxy_device = nullptr;
    }
    sl::Result r = shutdown();
    if (r == sl::Result::eOk)
        FreeLibrary(g_sl.module);
    else
        LOG_W("streamline", "slShutdown failed (%s); the runtime stays loaded", result_name(r));
    g_sl.module = nullptr;
}

bool streamline_start(ID3D12Device* device) {
    InitializeSRWLock(&g_sl.lock);
    if (!device || g_sl.module)
        return false;
    LUID luid = device->GetAdapterLuid();
    IDXGIFactory4* factory = nullptr;
    IDXGIAdapter1* adapter = nullptr;
    DXGI_ADAPTER_DESC1 desc = {};
    bool described = SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) &&
                     SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) &&
                     SUCCEEDED(adapter->GetDesc1(&desc));
    if (adapter)
        adapter->Release();
    if (factory)
        factory->Release();
    if (!described || desc.VendorId != 0x10DE) {
        LOG_W("streamline", "DLSS needs an NVIDIA GPU");
        return false;
    }

    wchar_t dir[MAX_PATH];
    g_sl.module = load_interposer(dir, MAX_PATH);
    if (!g_sl.module)
        return false;
    PFun_slInit* init = (PFun_slInit*)sl_proc("slInit");
    PFun_slShutdown* shutdown = (PFun_slShutdown*)sl_proc("slShutdown");
    PFun_slIsFeatureSupported* is_supported = (PFun_slIsFeatureSupported*)sl_proc("slIsFeatureSupported");
    PFun_slSetD3DDevice* set_device = (PFun_slSetD3DDevice*)sl_proc("slSetD3DDevice");
    PFun_slGetFeatureFunction* get_feature_function =
        (PFun_slGetFeatureFunction*)sl_proc("slGetFeatureFunction");
    g_sl.upgrade = (PFun_slUpgradeInterface*)sl_proc("slUpgradeInterface");
    g_sl.get_native = (PFun_slGetNativeInterface*)sl_proc("slGetNativeInterface");
    if (!init || !shutdown || !is_supported || !set_device || !get_feature_function || !g_sl.upgrade ||
        !g_sl.get_native) {
        LOG_W("streamline", "sl.interposer.dll lacks functions this build uses");
        FreeLibrary(g_sl.module);
        g_sl.module = nullptr;
        return false;
    }

    const wchar_t* plugin_dir = dir;
    const sl::Feature feature = sl::kFeatureDLSS;
    sl::Preferences pref = {};
    // Manual hooking: Streamline sees only the objects we route through its proxies. Command list state
    // tracking is off: the plugin restores what it changes, and our lists track their own state.
    pref.flags = sl::PreferenceFlags::eUseManualHooking | sl::PreferenceFlags::eDisableCLStateTracking |
                 sl::PreferenceFlags::eDisableDebugText | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
    pref.pathsToPlugins = &plugin_dir;
    pref.numPathsToPlugins = 1;
    pref.featuresToLoad = &feature;
    pref.numFeaturesToLoad = 1;
    pref.logLevel = sl::LogLevel::eDefault;
    pref.logMessageCallback = on_sl_log;
    pref.engine = sl::EngineType::eCustom;
    pref.engineVersion = "0";
    pref.projectId = "a22ab7a2-569d-4a05-bb13-781faf95b70f"; // sludgemu's own, not a title's
    pref.renderAPI = sl::RenderAPI::eD3D12;
    sl::Result r = init(pref, sl::kSDKVersion);
    if (r != sl::Result::eOk) {
        LOG_W("streamline", "slInit failed (%s)", result_name(r));
        FreeLibrary(g_sl.module);
        g_sl.module = nullptr;
        return false;
    }
    r = set_device(device);
    if (r != sl::Result::eOk) {
        LOG_W("streamline", "slSetD3DDevice failed (%s)", result_name(r));
        end_session(shutdown);
        return false;
    }
    sl::AdapterInfo info = {};
    info.deviceLUID = (uint8_t*)&luid;
    info.deviceLUIDSizeInBytes = sizeof(luid);
    r = is_supported(feature, info);
    if (r != sl::Result::eOk) {
        LOG_W("streamline", "DLSS isn't supported on this device (%s)", result_name(r));
        end_session(shutdown);
        return false;
    }
    if (!resolve_dlss_functions(get_feature_function)) {
        LOG_W("streamline", "the DLSS plugin lacks functions this build uses");
        end_session(shutdown);
        return false;
    }
    void* proxy = device;
    device->AddRef(); // slUpgradeInterface replaces the reference it is given
    r = g_sl.upgrade(&proxy);
    if (r != sl::Result::eOk || !proxy) {
        device->Release();
        LOG_W("streamline", "cannot get the Streamline device proxy (%s)", result_name(r));
        end_session(shutdown);
        return false;
    }
    if (proxy != device)
        device->Release(); // the proxy holds its own reference to the device
    g_sl.proxy_device = (ID3D12Device*)proxy;
    g_sl.dlss_supported = true;
    LOG_I("streamline", "DLSS is ready; the title's upscale calls go to DLSS where it can take them");
    return true;
}

bool streamline_active() {
    return g_sl.proxy_device != nullptr;
}

ID3D12Device* streamline_proxy_device() {
    return g_sl.proxy_device;
}

bool streamline_upgrade_interface(void** object) {
    if (!g_sl.proxy_device)
        return false;
    sl::Result r = g_sl.upgrade(object);
    if (r != sl::Result::eOk)
        LOG_W("streamline", "slUpgradeInterface failed (%s)", result_name(r));
    return r == sl::Result::eOk;
}

bool streamline_native_interface(void* proxy, void** native) {
    if (!g_sl.proxy_device)
        return false;
    sl::Result r = g_sl.get_native(proxy, native);
    if (r != sl::Result::eOk)
        LOG_W("streamline", "slGetNativeInterface failed (%s)", result_name(r));
    return r == sl::Result::eOk;
}

bool streamline_dlss_ready() {
    return g_sl.proxy_device && g_sl.dlss_supported && !g_sl.dlss_failed;
}

// The DLSS mode for a render size: the one whose optimal size it is, else the first whose range holds it.
// eOff: none does.
static sl::DLSSMode choose_mode(sl::DLSSOptions& options, u32 render_width, u32 render_height) {
    static const sl::DLSSMode modes[] = {sl::DLSSMode::eMaxPerformance, sl::DLSSMode::eBalanced,
                                         sl::DLSSMode::eMaxQuality,     sl::DLSSMode::eUltraPerformance,
                                         sl::DLSSMode::eUltraQuality,   sl::DLSSMode::eDLAA};
    sl::DLSSMode in_range = sl::DLSSMode::eOff;
    for (u32 i = 0; i < ARRAY_COUNT(modes); i++) {
        options.mode = modes[i];
        sl::DLSSOptimalSettings s = {};
        if (g_sl.get_optimal(options, s) != sl::Result::eOk)
            continue;
        if (s.optimalRenderWidth == render_width && s.optimalRenderHeight == render_height)
            return modes[i];
        if (in_range == sl::DLSSMode::eOff &&
            dlss_size_in_range(render_width, render_height, s.renderWidthMin, s.renderHeightMin,
                               s.renderWidthMax, s.renderHeightMax))
            in_range = modes[i];
    }
    return in_range;
}

bool streamline_dlss_upscale(const DlssUpscale& u) {
    if (!streamline_dlss_ready() || u.viewport >= DLSS_MAX_VIEWPORTS)
        return false;
    if (!u.list || !u.color || !u.depth || !u.motion || !u.output || !u.render_width || !u.render_height ||
        !u.output_width || !u.output_height) {
        LOG_W_ONCE("streamline", "an upscale call lacks a texture or size DLSS needs; FidelityFX takes it");
        return false;
    }
    AcquireSRWLockExclusive(&g_sl.lock);
    sl::ViewportHandle viewport(u.viewport);
    sl::DLSSOptions options = {};
    options.outputWidth = u.output_width;
    options.outputHeight = u.output_height;
    DlssViewport& vp = g_sl.viewports[u.viewport];
    if (vp.render_width != u.render_width || vp.render_height != u.render_height ||
        vp.output_width != u.output_width || vp.output_height != u.output_height) {
        sl::DLSSMode mode = choose_mode(options, u.render_width, u.render_height);
        if (mode == sl::DLSSMode::eOff) {
            ReleaseSRWLockExclusive(&g_sl.lock);
            LOG_W_ONCE("streamline",
                       "no DLSS mode takes a %ux%u render size for a %ux%u output; FidelityFX takes it",
                       u.render_width, u.render_height, u.output_width, u.output_height);
            return false;
        }
        vp.render_width = u.render_width;
        vp.render_height = u.render_height;
        vp.output_width = u.output_width;
        vp.output_height = u.output_height;
        vp.mode = mode;
        LOG_I("streamline", "viewport %u: DLSS mode %u for %ux%u -> %ux%u", u.viewport, (u32)mode,
              u.render_width, u.render_height, u.output_width, u.output_height);
    }
    options.mode = vp.mode;
    options.preExposure = u.pre_exposure;
    options.colorBuffersHDR = u.hdr ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    // As with FidelityFX, an exposure texture counts only when the title didn't ask for auto exposure.
    bool use_exposure = u.exposure && !u.auto_exposure;
    options.useAutoExposure = use_exposure ? sl::Boolean::eFalse : sl::Boolean::eTrue;

    // Only what the call gives. No matrices: with camera motion in the motion vectors (which FidelityFX
    // requires too) the DLSS plugin doesn't read them.
    sl::Constants c = {};
    c.jitterOffset = {u.jitter_x, u.jitter_y};
    c.mvecScale = {u.mvec_scale_x, u.mvec_scale_y};
    if (u.camera_near > 0.0f)
        c.cameraNear = u.camera_near;
    if (u.camera_far > 0.0f)
        c.cameraFar = u.camera_far;
    if (u.camera_fov > 0.0f)
        c.cameraFOV = u.camera_fov;
    c.cameraAspectRatio = (f32)u.render_width / (f32)u.render_height;
    c.depthInverted = u.depth_inverted ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    c.cameraMotionIncluded = sl::Boolean::eTrue;
    c.motionVectors3D = sl::Boolean::eFalse;
    c.motionVectorsJittered = u.mvec_jittered ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    c.reset = u.reset ? sl::Boolean::eTrue : sl::Boolean::eFalse;

    const u32 state = D3D12_RESOURCE_STATE_COMMON; // how the caller handed the textures over
    sl::Resource color(sl::ResourceType::eTex2d, u.color, state);
    sl::Resource depth(sl::ResourceType::eTex2d, u.depth, state);
    sl::Resource motion(sl::ResourceType::eTex2d, u.motion, state);
    sl::Resource output(sl::ResourceType::eTex2d, u.output, state);
    sl::Resource exposure(sl::ResourceType::eTex2d, u.exposure, state);
    sl::Extent render_extent = {0, 0, u.render_width, u.render_height};
    sl::Extent output_extent = {0, 0, u.output_width, u.output_height};
    sl::Extent exposure_extent = {0, 0, 1, 1};
    const sl::ResourceLifecycle life = sl::ResourceLifecycle::eValidUntilEvaluate;
    sl::ResourceTag tags[] = {{&color, sl::kBufferTypeScalingInputColor, life, &render_extent},
                              {&depth, sl::kBufferTypeDepth, life, &render_extent},
                              {&motion, sl::kBufferTypeMotionVectors, life, &render_extent},
                              {&output, sl::kBufferTypeScalingOutputColor, life, &output_extent},
                              {&exposure, sl::kBufferTypeExposure, life, &exposure_extent}};

    sl::FrameToken* token = nullptr;
    uint32_t frame = g_sl.frame++;
    sl::Result r = g_sl.new_token(token, &frame);
    if (r == sl::Result::eOk)
        r = g_sl.set_options(viewport, options);
    if (r == sl::Result::eOk)
        r = g_sl.set_constants(c, *token, viewport);
    if (r == sl::Result::eOk)
        r = g_sl.set_tags(*token, viewport, tags, use_exposure ? 5 : 4, u.list);
    const sl::BaseStructure* inputs[] = {&viewport};
    if (r == sl::Result::eOk)
        r = g_sl.evaluate(sl::kFeatureDLSS, *token, inputs, 1, u.list);
    if (r == sl::Result::eWarnOutOfVRAM) {
        // A warning after a recorded evaluation, not a failure.
        LOG_W_ONCE("streamline", "Streamline reports the video memory budget is exceeded");
        r = sl::Result::eOk;
    }
    if (r != sl::Result::eOk)
        g_sl.dlss_failed = true;
    ReleaseSRWLockExclusive(&g_sl.lock);
    if (r != sl::Result::eOk) {
        // What the plugin recorded before failing stays in the list; it restores the states it changed.
        LOG_W("streamline", "DLSS evaluation failed (%s); FidelityFX upscales from now on", result_name(r));
        return false;
    }
    return true;
}

void streamline_dlss_release(u32 viewport) {
    if (!g_sl.proxy_device || !g_sl.dlss_supported || viewport >= DLSS_MAX_VIEWPORTS)
        return;
    AcquireSRWLockExclusive(&g_sl.lock);
    g_sl.free_resources(sl::kFeatureDLSS, sl::ViewportHandle(viewport));
    memset(&g_sl.viewports[viewport], 0, sizeof(g_sl.viewports[viewport]));
    ReleaseSRWLockExclusive(&g_sl.lock);
}
