#include "gpu/streamline_probe.h"

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <string>
#include <vector>

#include <sl.h>
#include <sl_dlss.h>
#include <sl_security.h>

#include "common/log.h"
#include "gpu/dlss_params.h"
#include "gpu/gpu.h"
#include "gpu/presenter.h"

namespace {

// The Streamline initialization and support APIs, and the SDK signature helper, are not thread safe.
SRWLOCK probe_mutex = SRWLOCK_INIT;
HMODULE session_module = nullptr;
PFun_slShutdown* session_shutdown = nullptr;
PFun_slUpgradeInterface* session_upgrade = nullptr;
PFun_slGetNativeInterface* session_get_native = nullptr;
ID3D12Device* session_device = nullptr;
bool session_shutdown_failed = false;
bool session_dlss_supported = false; // slIsFeatureSupported result re-queried after slSetD3DDevice
std::wstring session_log_dir;         // pathToLogsAndData storage; must outlive the session

struct ProbeLock {
    ProbeLock() { AcquireSRWLockExclusive(&probe_mutex); }
    ~ProbeLock() { ReleaseSRWLockExclusive(&probe_mutex); }
};

std::wstring executable_directory() {
    std::vector<wchar_t> path(512);
    for (;;) {
        DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
        if (!length)
            return {};
        if (length < path.size()) {
            std::wstring result(path.data(), length);
            auto separator = result.find_last_of(L"\\/");
            return separator == std::wstring::npos ? std::wstring{} : result.substr(0, separator);
        }
        if (path.size() >= 32768)
            return {};
        path.resize(path.size() * 2);
    }
}

const char* sl_result_name(sl::Result result) {
    switch (result) {
    case sl::Result::eOk: return "eOk";
    case sl::Result::eErrorIO: return "eErrorIO";
    case sl::Result::eErrorDriverOutOfDate: return "eErrorDriverOutOfDate";
    case sl::Result::eErrorOSOutOfDate: return "eErrorOSOutOfDate";
    case sl::Result::eErrorOSDisabledHWS: return "eErrorOSDisabledHWS";
    case sl::Result::eErrorDeviceNotCreated: return "eErrorDeviceNotCreated";
    case sl::Result::eErrorNoSupportedAdapterFound: return "eErrorNoSupportedAdapterFound";
    case sl::Result::eErrorAdapterNotSupported: return "eErrorAdapterNotSupported";
    case sl::Result::eErrorNoPlugins: return "eErrorNoPlugins";
    case sl::Result::eErrorVulkanAPI: return "eErrorVulkanAPI";
    case sl::Result::eErrorDXGIAPI: return "eErrorDXGIAPI";
    case sl::Result::eErrorD3DAPI: return "eErrorD3DAPI";
    case sl::Result::eErrorNRDAPI: return "eErrorNRDAPI";
    case sl::Result::eErrorNVAPI: return "eErrorNVAPI";
    case sl::Result::eErrorReflexAPI: return "eErrorReflexAPI";
    case sl::Result::eErrorNGXFailed: return "eErrorNGXFailed";
    case sl::Result::eErrorJSONParsing: return "eErrorJSONParsing";
    case sl::Result::eErrorMissingProxy: return "eErrorMissingProxy";
    case sl::Result::eErrorMissingResourceState: return "eErrorMissingResourceState";
    case sl::Result::eErrorInvalidIntegration: return "eErrorInvalidIntegration";
    case sl::Result::eErrorMissingInputParameter: return "eErrorMissingInputParameter";
    case sl::Result::eErrorNotInitialized: return "eErrorNotInitialized";
    case sl::Result::eErrorComputeFailed: return "eErrorComputeFailed";
    case sl::Result::eErrorInitNotCalled: return "eErrorInitNotCalled";
    case sl::Result::eErrorExceptionHandler: return "eErrorExceptionHandler";
    case sl::Result::eErrorInvalidParameter: return "eErrorInvalidParameter";
    case sl::Result::eErrorMissingConstants: return "eErrorMissingConstants";
    case sl::Result::eErrorDuplicatedConstants: return "eErrorDuplicatedConstants";
    case sl::Result::eErrorMissingOrInvalidAPI: return "eErrorMissingOrInvalidAPI";
    case sl::Result::eErrorCommonConstantsMissing: return "eErrorCommonConstantsMissing";
    case sl::Result::eErrorUnsupportedInterface: return "eErrorUnsupportedInterface";
    case sl::Result::eErrorFeatureMissing: return "eErrorFeatureMissing";
    case sl::Result::eErrorFeatureNotSupported: return "eErrorFeatureNotSupported";
    case sl::Result::eErrorFeatureMissingHooks: return "eErrorFeatureMissingHooks";
    case sl::Result::eErrorFeatureFailedToLoad: return "eErrorFeatureFailedToLoad";
    case sl::Result::eErrorFeatureWrongPriority: return "eErrorFeatureWrongPriority";
    case sl::Result::eErrorFeatureMissingDependency: return "eErrorFeatureMissingDependency";
    case sl::Result::eErrorFeatureManagerInvalidState: return "eErrorFeatureManagerInvalidState";
    case sl::Result::eErrorInvalidState: return "eErrorInvalidState";
    case sl::Result::eWarnOutOfVRAM: return "eWarnOutOfVRAM";
    }
    return "eUnknown";
}

void streamline_log(sl::LogType type, const char* message) {
    if (type == sl::LogType::eError)
        LOG_W("streamline", "SDK error: %s", message);
    else if (type == sl::LogType::eWarn)
        LOG_W("streamline", "SDK: %s", message);
    else
        LOG_D("streamline", "SDK: %s", message);
}

} // namespace

void streamline_probe(ID3D12Device* device) {
    ProbeLock lock;
    if (session_module) {
        LOG_W("streamline", "A Streamline session is already active");
        return;
    }
    LOG_I("streamline", "DLSS capability probe only; DLSS rendering is not implemented");
    if (!device) {
        LOG_W("streamline", "Cannot probe without a D3D12 device");
        return;
    }

    LUID luid = device->GetAdapterLuid();
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr)) {
        LOG_W("streamline", "Cannot create DXGI factory for device adapter (0x%08lx)", static_cast<unsigned long>(hr));
        return;
    }
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    hr = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
    if (FAILED(hr)) {
        LOG_W("streamline", "Cannot find the device adapter by LUID (0x%08lx)", static_cast<unsigned long>(hr));
        return;
    }
    DXGI_ADAPTER_DESC1 desc{};
    hr = adapter->GetDesc1(&desc);
    if (FAILED(hr)) {
        LOG_W("streamline", "Cannot describe the device adapter (0x%08lx)", static_cast<unsigned long>(hr));
        return;
    }
    LOG_I("streamline", "Device adapter vendor 0x%04x, device 0x%04x, LUID %08lx:%08lx",
          desc.VendorId, desc.DeviceId, static_cast<unsigned long>(luid.HighPart),
          static_cast<unsigned long>(luid.LowPart));
    if (desc.VendorId != 0x10de) {
        LOG_I("streamline", "DLSS probe unavailable on this non-NVIDIA adapter");
        return;
    }

    const std::wstring directory = executable_directory();
    if (directory.empty()) {
        LOG_W("streamline", "Cannot determine executable directory");
        return;
    }
    const std::wstring path = directory + L"\\sl.interposer.dll";
    // Deny writes and replacement between signature verification and loading. Keep the handle
    // open through LoadLibraryExW so the checked image cannot be swapped out in that interval.
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        LOG_W("streamline", "Cannot open executable-local sl.interposer.dll (Win32 %lu)", GetLastError());
        return;
    }
    if (GetModuleHandleW(L"sl.interposer.dll")) {
        LOG_W("streamline", "An interposer is already loaded; refusing to reuse an unverified module");
        CloseHandle(file);
        return;
    }
    if (!sl::security::verifyEmbeddedSignature(path.c_str())) {
        LOG_W("streamline", "Interposer NVIDIA signature verification failed");
        CloseHandle(file);
        return;
    }
    HMODULE module = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    DWORD load_error = module ? ERROR_SUCCESS : GetLastError();
    CloseHandle(file);
    if (!module) {
        LOG_W("streamline", "Cannot load verified interposer (Win32 %lu)", load_error);
        return;
    }

    auto init = reinterpret_cast<PFun_slInit*>(GetProcAddress(module, "slInit"));
    auto shutdown = reinterpret_cast<PFun_slShutdown*>(GetProcAddress(module, "slShutdown"));
    auto is_supported = reinterpret_cast<PFun_slIsFeatureSupported*>(GetProcAddress(module, "slIsFeatureSupported"));
    auto set_device = reinterpret_cast<PFun_slSetD3DDevice*>(GetProcAddress(module, "slSetD3DDevice"));
    auto get_feature_function =
        reinterpret_cast<PFun_slGetFeatureFunction*>(GetProcAddress(module, "slGetFeatureFunction"));
    auto upgrade = reinterpret_cast<PFun_slUpgradeInterface*>(GetProcAddress(module, "slUpgradeInterface"));
    auto get_native = reinterpret_cast<PFun_slGetNativeInterface*>(GetProcAddress(module, "slGetNativeInterface"));
    if (!init || !shutdown || !is_supported || !set_device || !get_feature_function || !upgrade || !get_native) {
        LOG_W("streamline", "Interposer is missing required session exports");
        FreeLibrary(module);
        return;
    }

    const wchar_t* plugin_path = directory.c_str();
    const sl::Feature feature = sl::kFeatureDLSS;
    sl::Preferences preferences{};
    preferences.flags = sl::PreferenceFlags::eUseManualHooking | sl::PreferenceFlags::eDisableCLStateTracking |
                        sl::PreferenceFlags::eDisableDebugText | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
    preferences.pathsToPlugins = &plugin_path;
    preferences.numPathsToPlugins = 1;
    preferences.featuresToLoad = &feature;
    preferences.numFeaturesToLoad = 1;
    preferences.logMessageCallback = streamline_log;
    // Verbose SDK logging, to the callback above and to a file; a null pathToLogsAndData disables the file.
    preferences.logLevel = sl::LogLevel::eVerbose;
    session_log_dir = directory;
    preferences.pathToLogsAndData = session_log_dir.c_str();
    preferences.engine = sl::EngineType::eCustom;
    preferences.renderAPI = sl::RenderAPI::eD3D12;
    // This identifies Sludgemu itself, not an NVIDIA-issued application ID or a title.
    preferences.projectId = "a22ab7a2-569d-4a05-bb13-781faf95b70f";
    preferences.engineVersion = SLUDGE_ENGINE_VERSION;
    sl::Result result = init(preferences, sl::kSDKVersion);
    if (result != sl::Result::eOk) {
        LOG_W("streamline", "slInit failed (result %d %s); DLSS support is unknown",
              int(result), sl_result_name(result));
        FreeLibrary(module);
        return;
    }
    session_module = module;
    session_shutdown = shutdown;

    sl::AdapterInfo info{};
    info.deviceLUID = reinterpret_cast<uint8_t*>(&luid);
    info.deviceLUIDSizeInBytes = sizeof(luid);
    result = is_supported(feature, info);
    if (result == sl::Result::eOk) {
        LOG_I("streamline", "Streamline reports DLSS feature support for the selected adapter; "
                            "this does not establish DLSS runtime availability or enable rendering");
    } else {
        LOG_W("streamline", "DLSS feature support query returned result %d %s; runtime availability is not established",
              int(result), sl_result_name(result));
    }
    result = set_device(device);
    if (result != sl::Result::eOk) {
        LOG_W("streamline", "slSetD3DDevice failed (result %d %s); DLSS runtime availability is not established",
              int(result), sl_result_name(result));
        return;
    }
    LOG_I("streamline", "Streamline registered the selected D3D12 device");
    // Support can shrink once the device initializes the plugins (see the SDK lifecycle): re-query now,
    // and gate evaluations on this result, not the pre-device one above.
    result = is_supported(feature, info);
    session_dlss_supported = result == sl::Result::eOk;
    if (session_dlss_supported)
        LOG_I("streamline", "DLSS feature support re-query after slSetD3DDevice: supported (result %d %s)",
              int(result), sl_result_name(result));
    else
        LOG_W("streamline", "DLSS feature support re-query after slSetD3DDevice returned result %d %s; DLSS evaluations stay disabled",
              int(result), sl_result_name(result));
    void* function = nullptr;
    result = get_feature_function(feature, "slDLSSGetOptimalSettings", function);
    if (result != sl::Result::eOk || !function) {
        LOG_W("streamline", "DLSS optimal-settings function unavailable (result %d %s); DLSS evaluation remains unverified",
              int(result), sl_result_name(result));
        return;
    }
    LOG_I("streamline", "DLSS optimal-settings function is available; DLSS evaluation remains unverified");
    device->AddRef();
    void* proxy = device;
    result = upgrade(&proxy);
    if (result != sl::Result::eOk) {
        device->Release();
        LOG_W("streamline", "Cannot upgrade D3D12 device (result %d %s)", int(result), sl_result_name(result));
        return;
    }
    if (proxy != device)
        device->Release(); // The proxy holds its own native-device reference.
    session_device = static_cast<ID3D12Device*>(proxy);
    session_upgrade = upgrade;
    session_get_native = get_native;
}

namespace {

// Resolved once per session, under probe_mutex.
struct DlssApi {
    PFun_slGetNewFrameToken* new_token;
    PFun_slSetConstants* set_constants;
    PFun_slSetTagForFrame* set_tags;
    PFun_slEvaluateFeature* evaluate;
    PFun_slFreeResources* free_resources;
    PFun_slDLSSSetOptions* set_options;
    PFun_slDLSSGetOptimalSettings* get_optimal;
};
DlssApi dlss_api;
bool dlss_api_resolved = false;
bool dlss_disabled = false; // set by the first failure: later upscales go to FidelityFX
uint32_t dlss_frame = 0;
struct DlssViewport {
    u32 render_width, render_height, output_width, output_height;
    sl::DLSSMode mode;
    sl::DLSSOptimalSettings optimal; // settings of the chosen mode for the render/output sizes above
};
DlssViewport dlss_viewports[DLSS_MAX_VIEWPORTS];

bool resolve_dlss_api() {
    if (dlss_api_resolved)
        return dlss_api.evaluate != nullptr;
    dlss_api_resolved = true;
    auto proc = [](const char* name) { return GetProcAddress(session_module, name); };
    auto get_function = reinterpret_cast<PFun_slGetFeatureFunction*>(proc("slGetFeatureFunction"));
    void* set_options = nullptr;
    void* get_optimal = nullptr;
    if (!get_function || get_function(sl::kFeatureDLSS, "slDLSSSetOptions", set_options) != sl::Result::eOk ||
        get_function(sl::kFeatureDLSS, "slDLSSGetOptimalSettings", get_optimal) != sl::Result::eOk)
        return false;
    DlssApi api = {reinterpret_cast<PFun_slGetNewFrameToken*>(proc("slGetNewFrameToken")),
                   reinterpret_cast<PFun_slSetConstants*>(proc("slSetConstants")),
                   reinterpret_cast<PFun_slSetTagForFrame*>(proc("slSetTagForFrame")),
                   reinterpret_cast<PFun_slEvaluateFeature*>(proc("slEvaluateFeature")),
                   reinterpret_cast<PFun_slFreeResources*>(proc("slFreeResources")),
                   reinterpret_cast<PFun_slDLSSSetOptions*>(set_options),
                   reinterpret_cast<PFun_slDLSSGetOptimalSettings*>(get_optimal)};
    if (!api.new_token || !api.set_constants || !api.set_tags || !api.evaluate || !api.free_resources ||
        !api.set_options || !api.get_optimal)
        return false;
    dlss_api = api;
    return true;
}

} // namespace

bool streamline_dlss_ready() {
    AcquireSRWLockShared(&probe_mutex);
    bool ready = session_device && session_dlss_supported && !dlss_disabled;
    ReleaseSRWLockShared(&probe_mutex);
    return ready;
}

bool streamline_dlss_upscale(const DlssUpscale& u) {
    ProbeLock lock;
    if (!session_device || !session_dlss_supported || dlss_disabled || u.viewport >= DLSS_MAX_VIEWPORTS)
        return false;
    if (!u.list || !u.color || !u.depth || !u.motion || !u.output || !u.render_width || !u.render_height ||
        !u.output_width || !u.output_height) {
        LOG_W_ONCE("streamline", "DLSS evaluation skipped: a required texture or size is missing");
        return false;
    }
    if (!resolve_dlss_api()) {
        LOG_W("streamline", "DLSS evaluation functions are unavailable; upscaling stays on FidelityFX");
        dlss_disabled = true;
        return false;
    }
    const sl::ViewportHandle viewport(u.viewport);
    DlssViewport& vp = dlss_viewports[u.viewport];
    sl::DLSSOptions options{};
    options.outputWidth = u.output_width;
    options.outputHeight = u.output_height;
    if (vp.render_width != u.render_width || vp.render_height != u.render_height ||
        vp.output_width != u.output_width || vp.output_height != u.output_height) {
        // The mode whose optimal render size is this one, else the first whose range holds it.
        static const sl::DLSSMode modes[] = {sl::DLSSMode::eMaxPerformance, sl::DLSSMode::eBalanced,
                                             sl::DLSSMode::eMaxQuality,     sl::DLSSMode::eUltraPerformance,
                                             sl::DLSSMode::eUltraQuality,   sl::DLSSMode::eDLAA};
        sl::DLSSMode chosen = sl::DLSSMode::eOff;
        sl::DLSSOptimalSettings chosen_settings{};
        for (sl::DLSSMode mode : modes) {
            options.mode = mode;
            sl::DLSSOptimalSettings s{};
            if (dlss_api.get_optimal(options, s) != sl::Result::eOk)
                continue;
            if (s.optimalRenderWidth == u.render_width && s.optimalRenderHeight == u.render_height) {
                chosen = mode;
                chosen_settings = s;
                break;
            }
            if (chosen == sl::DLSSMode::eOff &&
                dlss_size_in_range(u.render_width, u.render_height, s.renderWidthMin, s.renderHeightMin,
                                   s.renderWidthMax, s.renderHeightMax)) {
                chosen = mode;
                chosen_settings = s;
            }
        }
        if (chosen == sl::DLSSMode::eOff) {
            LOG_W_ONCE("streamline", "no DLSS mode takes a %ux%u render size for a %ux%u output; using FidelityFX",
                       u.render_width, u.render_height, u.output_width, u.output_height);
            return false;
        }
        vp = {u.render_width, u.render_height, u.output_width, u.output_height, chosen, chosen_settings};
        LOG_I("streamline", "viewport %u: DLSS mode %u optimal %ux%u (range %ux%u..%ux%u) for %ux%u -> %ux%u",
              u.viewport, (unsigned)chosen, chosen_settings.optimalRenderWidth,
              chosen_settings.optimalRenderHeight, chosen_settings.renderWidthMin,
              chosen_settings.renderHeightMin, chosen_settings.renderWidthMax, chosen_settings.renderHeightMax,
              u.render_width, u.render_height, u.output_width, u.output_height);
    }
    options.mode = vp.mode;
    options.preExposure = u.pre_exposure;
    options.colorBuffersHDR = u.hdr ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    // Like FidelityFX, an exposure texture is used only when the title didn't ask for auto exposure.
    const bool use_exposure = u.exposure && !u.auto_exposure;
    options.useAutoExposure = use_exposure ? sl::Boolean::eFalse : sl::Boolean::eTrue;

    // Only what the title's call gives. No matrices: with camera motion in the motion vectors (what
    // FidelityFX requires of them too) the 2.14.16 DLSS plugin doesn't read them.
    sl::Constants c{};
    c.jitterOffset = {u.jitter_x, u.jitter_y};
    c.mvecScale = {u.mvec_scale_x, u.mvec_scale_y};
    // TODO(capture-verify): jitterOffset copies the title's subpixel jitter as-is (sign and Y orientation
    // unverified); mvecScale assumes the FidelityFX scale semantics converted in dlss_params.h (render
    // size = UV-space vectors, 1 = pixel vectors); depthInverted below assumes the FFX create flag matches
    // the title's depth encoding. No value is adjusted here until a capture confirms the semantics.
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

    // The caller handed the textures over in COMMON (as it does for FidelityFX).
    const uint32_t state = D3D12_RESOURCE_STATE_COMMON;
    sl::Resource color(sl::ResourceType::eTex2d, u.color, state);
    sl::Resource depth(sl::ResourceType::eTex2d, u.depth, state);
    sl::Resource motion(sl::ResourceType::eTex2d, u.motion, state);
    sl::Resource output(sl::ResourceType::eTex2d, u.output, state);
    sl::Resource exposure(sl::ResourceType::eTex2d, u.exposure, state);
    const sl::Extent render_extent{0, 0, u.render_width, u.render_height};
    const sl::Extent output_extent{0, 0, u.output_width, u.output_height};
    const sl::Extent exposure_extent{0, 0, 1, 1};
    const auto life = sl::ResourceLifecycle::eValidUntilEvaluate;
    const sl::ResourceTag tags[] = {{&color, sl::kBufferTypeScalingInputColor, life, &render_extent},
                                    {&depth, sl::kBufferTypeDepth, life, &render_extent},
                                    {&motion, sl::kBufferTypeMotionVectors, life, &render_extent},
                                    {&output, sl::kBufferTypeScalingOutputColor, life, &output_extent},
                                    {&exposure, sl::kBufferTypeExposure, life, &exposure_extent}};

    sl::FrameToken* token = nullptr;
    uint32_t frame = dlss_frame++;
    sl::Result result = dlss_api.new_token(token, &frame);
    if (result == sl::Result::eOk)
        result = dlss_api.set_options(viewport, options);
    if (result == sl::Result::eOk)
        result = dlss_api.set_constants(c, *token, viewport);
    if (result == sl::Result::eOk)
        result = dlss_api.set_tags(*token, viewport, tags, use_exposure ? 5 : 4, u.list);
    const sl::BaseStructure* inputs[] = {&viewport};
    if (result == sl::Result::eOk)
        result = dlss_api.evaluate(sl::kFeatureDLSS, *token, inputs, 1, u.list);
    if (result == sl::Result::eWarnOutOfVRAM) {
        // Not a failure: the SDK reports it after a successful evaluate without replacing that result.
        LOG_W_ONCE("streamline", "Streamline reports the VRAM budget is exceeded (the evaluation was recorded)");
        result = sl::Result::eOk;
    }
    if (result != sl::Result::eOk) {
        // What the plugin recorded before failing stays in the list; it restores the states it changed.
        LOG_W("streamline", "DLSS evaluation failed (result %d %s); upscaling goes back to FidelityFX",
              int(result), sl_result_name(result));
        dlss_disabled = true;
        return false;
    }
    // Recorded, not executed: the list may be submitted later or not at all.
    static uint32_t recorded = 0;
    if (++recorded == 1 || recorded % 3600 == 0)
        LOG_I("streamline", "DLSS evaluations recorded: %u (viewport %u, %ux%u -> %ux%u)", recorded, u.viewport,
              u.render_width, u.render_height, u.output_width, u.output_height);
    return true;
}

void streamline_dlss_release(u32 viewport) {
    ProbeLock lock;
    if (!session_device || !dlss_api_resolved || !dlss_api.free_resources || viewport >= DLSS_MAX_VIEWPORTS)
        return;
    dlss_api.free_resources(sl::kFeatureDLSS, sl::ViewportHandle(viewport));
    dlss_viewports[viewport] = {};
}

bool streamline_dlss_supported() {
    AcquireSRWLockShared(&probe_mutex);
    bool supported = session_dlss_supported;
    ReleaseSRWLockShared(&probe_mutex);
    return supported;
}

bool streamline_active() {
    AcquireSRWLockShared(&probe_mutex);
    bool active = session_device != nullptr;
    ReleaseSRWLockShared(&probe_mutex);
    return active;
}

bool streamline_initialized() {
    AcquireSRWLockShared(&probe_mutex);
    bool initialized = session_module != nullptr;
    ReleaseSRWLockShared(&probe_mutex);
    return initialized;
}

ID3D12Device* streamline_proxy_device() {
    AcquireSRWLockShared(&probe_mutex);
    ID3D12Device* device = session_device;
    ReleaseSRWLockShared(&probe_mutex);
    return device;
}

bool streamline_upgrade_interface(void** interface_ptr) {
    ProbeLock lock;
    if (!session_upgrade)
        return false;
    sl::Result result = session_upgrade(interface_ptr);
    if (result != sl::Result::eOk)
        LOG_W("streamline", "Cannot upgrade interface (result %d %s)", int(result), sl_result_name(result));
    return result == sl::Result::eOk;
}

bool streamline_get_native_interface(void* proxy, void** native) {
    ProbeLock lock;
    if (!session_get_native)
        return false;
    sl::Result result = session_get_native(proxy, native);
    if (result != sl::Result::eOk)
        LOG_W("streamline", "Cannot obtain native interface (result %d %s)", int(result), sl_result_name(result));
    return result == sl::Result::eOk;
}

bool streamline_shutdown() {
    ProbeLock lock;
    session_dlss_supported = false;
    if (!session_module)
        return true;
    // A failed shutdown leaves the SDK's state unknown. Do not retry or unload it.
    if (session_shutdown_failed)
        return false;
    if (session_device) {
        session_device->Release();
        session_device = nullptr;
    }
    session_upgrade = nullptr;
    session_get_native = nullptr;
    sl::Result result = session_shutdown();
    if (result != sl::Result::eOk) {
        session_shutdown_failed = true;
        LOG_W("streamline", "slShutdown failed (result %d %s); retaining the interposer because it may still be active",
              int(result), sl_result_name(result));
        return false;
    }
    FreeLibrary(session_module);
    session_module = nullptr;
    session_shutdown = nullptr;
    return true;
}

void streamline_shutdown_for_exit(const char* why) {
    if (!streamline_initialized())
        return;
    if (gpu_quiesce(3000) != GPU_QUIESCE_IDLE) {
        // Producers were not stopped on this path; never tear the session down under running threads.
        LOG_W("streamline", "queues not idle at exit (%s); leaving the Streamline session to process exit", why);
        return;
    }
    presenter_shutdown();
    if (!streamline_shutdown())
        LOG_W("streamline", "Streamline shutdown at exit (%s) failed; no further teardown follows", why);
}
