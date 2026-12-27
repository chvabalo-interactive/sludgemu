#include "gpu/presenter.h"
#include "gpu/pix_capture.h"
#include "gpu/pix_events.h"

#include <dxgi1_6.h>
#include <stdio.h>
#include <stdlib.h>

#include "common/log.h"
#include "common/str.h"
#include "gpu/gpu.h"
#include "gpu/overlay.h"
#include "gpu/shader_programs.h"
#include "gpu/streamline.h"
#include "platform/window.h"
#include "shaders/present_ps.h"
#include "shaders/present_vs.h"

#define FRAME_COUNT    3
#define QUEUED_FRAMES  16 // presented frames waiting to flip; titles keep at most a few
#define BACK_FORMAT    DXGI_FORMAT_R10G10B10A2_UNORM
#define DISPLAY_ASPECT (16.0f / 9.0f)

// A presented frame that hasn't flipped yet. Its planes' textures are held until it is drawn.
struct QueuedFrame {
    PresentPlane planes[PRESENT_MAX_PLANES];
    u32 count;
    u64 value;          // presenter_present returned it: `fence` reaches it once the frame is drawn
    u64 present_us;     // when it was presented
    ID3D12Fence* ready; // the source queue signals it after the work that produced the planes
    u64 ready_value;
};

struct Presenter {
    SRWLOCK lock;
    bool failed; // setup failed once; presents are dropped (logged then)

    ID3D12CommandQueue* queue;
    IDXGISwapChain4* swap_chain;
    IDXGISwapChain4* native_swap_chain; // aliases swap_chain unless Streamline supplies a proxy
    UINT swap_flags;
    bool tearing;
    bool hdr;                           // the swap chain's color space is HDR10 instead of SDR
    volatile bool vrr;                  // presenter_display_vrr
    DXGI_FRAME_STATISTICS refresh_from; // where watch_refresh counts from
    u32 width;
    u32 height;
    u32 output_height;
    u32 failed_width, failed_height;
    bool unsynced;
    bool single_buffer; // presenter_set_single_buffer
    ID3D12Resource* buffers[FRAME_COUNT];

    ID3D12DescriptorHeap* rtv_heap;
    ID3D12DescriptorHeap* srv_heap; // shader-visible: PRESENT_MAX_PLANES per frame
    u32 rtv_stride;
    u32 srv_stride;

    ID3D12RootSignature* root_signature;
    ID3D12PipelineState* opaque; // the scene
    ID3D12PipelineState* blend;  // planes above it: premultiplied alpha

    ID3D12CommandAllocator* allocators[FRAME_COUNT];
    ID3D12GraphicsCommandList7* list;
    ID3D12Fence* fence;
    u64 fence_value;
    u64 frame_fence[FRAME_COUNT]; // when each back buffer's last frame is done
    // The swap chain's own direct queue: the presenter's lists run there, never on a title queue (a
    // back buffer may only be written by the queue its swap chain was created on).
    u32 slot;
    // Frames show when they flip (presenter_flip). Only the current back buffer may be drawn to, so one
    // frame, the front, is drawn ahead of its flip.
    QueuedFrame queued[QUEUED_FRAMES];
    u32 queued_first;
    u32 queued_count;
    bool front_shown;    // the front was drawn and not dropped
    bool front_overlay;  // with the overlay on it
    bool front_captured; // and copied for capture_write, as frame front_capture_index
    u64 front_capture_index;
    u64 drawn_value; // of the last frame drawn or dropped
    // One incoming fence per queued frame (QueuedFrame::ready), reused once the frame flipped.
    ID3D12Fence* incoming[QUEUED_FRAMES];
    u64 incoming_value[QUEUED_FRAMES];
};

static Presenter g_presenter = {SRWLOCK_INIT};

void presenter_set_output_height(u32 height) {
    g_presenter.output_height = height;
}

void presenter_set_vsync(bool enabled) {
    g_presenter.unsynced = !enabled;
}

void presenter_set_single_buffer() {
    g_presenter.single_buffer = true;
}

bool presenter_tearing_supported() {
    return g_presenter.tearing;
}

static void output_size(u32 target, u32* width, u32* height) {
    window_client_size(width, height);
    if (!target || !*width || !*height)
        return;
    const u32 limit = target * 16 / 9;
    if ((u64)*width * target > (u64)*height * limit) {
        *height = (u32)(((u64)*height * limit + *width / 2) / *width);
        *width = limit;
    } else {
        *width = (u32)(((u64)*width * target + *height / 2) / *height);
        *height = target;
    }
}

static ID3D12PipelineState* create_pipeline(ID3D12Device* device, ID3D12RootSignature* root, bool blend) {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = root;
    d.VS = {k_present_vs, sizeof(k_present_vs)};
    d.PS = {k_present_ps, sizeof(k_present_ps)};
    D3D12_RENDER_TARGET_BLEND_DESC& rt = d.BlendState.RenderTarget[0];
    rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    if (blend) {
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D12_BLEND_ONE;
        rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ONE;
        rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
        rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.DepthClipEnable = TRUE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = BACK_FORMAT;
    d.SampleDesc.Count = 1;
    ID3D12PipelineState* pso = nullptr;
    if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso))))
        LOG_E("present", "cannot create the presentation pipeline");
    return pso;
}

static void acquire_buffers(Presenter* p) {
    ID3D12Device* device = gpu_device();
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = p->rtv_heap->GetCPUDescriptorHandleForHeapStart();
    for (u32 i = 0; i < FRAME_COUNT; i++) {
        p->swap_chain->GetBuffer(i, IID_PPV_ARGS(&p->buffers[i]));
        device->CreateRenderTargetView(p->buffers[i], nullptr, {rtv.ptr + i * p->rtv_stride});
    }
}

static void capture_init();

// Releases whatever setup created, after a failure: the presenter never retries, so nothing may stay
// half-built (a registered queue slot, a swap chain on a released queue, fences).
static void release_setup(Presenter* p) {
    if (p->native_swap_chain && p->native_swap_chain != p->swap_chain)
        p->native_swap_chain->Release();
    p->native_swap_chain = nullptr;
    if (p->swap_chain) {
        p->swap_chain->Release();
        p->swap_chain = nullptr;
    }
    for (u32 i = 0; i < FRAME_COUNT; i++) {
        if (p->buffers[i]) {
            p->buffers[i]->Release();
            p->buffers[i] = nullptr;
        }
        if (p->allocators[i]) {
            p->allocators[i]->Release();
            p->allocators[i] = nullptr;
        }
    }
    for (ID3D12Fence*& incoming : p->incoming) {
        if (incoming) {
            incoming->Release();
            incoming = nullptr;
        }
    }
    if (p->list) {
        p->list->Release();
        p->list = nullptr;
    }
    if (p->fence) {
        p->fence->Release();
        p->fence = nullptr;
    }
    if (p->opaque) {
        p->opaque->Release();
        p->opaque = nullptr;
    }
    if (p->blend) {
        p->blend->Release();
        p->blend = nullptr;
    }
    if (p->root_signature) {
        p->root_signature->Release();
        p->root_signature = nullptr;
    }
    if (p->srv_heap) {
        p->srv_heap->Release();
        p->srv_heap = nullptr;
    }
    if (p->rtv_heap) {
        p->rtv_heap->Release();
        p->rtv_heap = nullptr;
    }
    if (p->slot != GPU_NO_QUEUE) {
        gpu_queue_unregister(p->slot);
        p->slot = GPU_NO_QUEUE;
    }
    if (p->queue) {
        p->queue->Release();
        p->queue = nullptr;
    }
}

static bool setup_resources(Presenter* p) {
    capture_init();
    p->slot = GPU_NO_QUEUE;
    ID3D12Device13* device = gpu_device();
    IDXGIFactory6* factory = gpu_factory();
    HWND hwnd = window_main();
    if (!device || !factory || !hwnd)
        return false;

    // The presentation queue: the swap chain is created on it, so only it may write the back buffers.
    // Under Streamline the swap chain goes through the proxy device, whose queues Streamline tracks.
    {
        D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_DIRECT};
        ID3D12Device* create_device = streamline_active() ? streamline_proxy_device() : device;
        if (!create_device || FAILED(create_device->CreateCommandQueue(&qd, IID_PPV_ARGS(&p->queue)))) {
            LOG_E("present", "cannot create the presentation queue");
            return false;
        }
        gpu_set_name(p->queue, "presentation");
        p->slot = gpu_queue_register(p->queue);
        if (p->slot == GPU_NO_QUEUE) {
            LOG_E("present", "no queue slot for the presentation queue");
            return false;
        }
        // A frame may include reserved or streamed planes.
        gpu_queue_follow_tiles(p->slot);
        for (u32 i = 0; i < QUEUED_FRAMES; i++)
            if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&p->incoming[i])))) {
                LOG_E("present", "cannot create the present fences");
                return false;
            }
    }

    BOOL tearing = FALSE;
    factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing));
    p->tearing = tearing != FALSE;
    p->swap_flags = p->tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;

    DXGI_SWAP_CHAIN_DESC1 sd = {};
    sd.Format = BACK_FORMAT;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = FRAME_COUNT;
    // Start at the native size so an unsupported saved preset cannot prevent startup.
    sd.Scaling = DXGI_SCALING_STRETCH;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = p->swap_flags;
    IDXGIFactory6* create_factory = factory;
    if (streamline_active()) {
        // The shared factory has already been used. Upgrade a fresh reference immediately after
        // creation, without replacing the native factory used by the rest of the GPU layer.
        IDXGIFactory6* native_factory = nullptr;
        HRESULT hr = CreateDXGIFactory2(factory->GetCreationFlags(), IID_PPV_ARGS(&native_factory));
        if (FAILED(hr)) {
            LOG_E("present", "cannot create the Streamline factory (0x%08lx)", (unsigned long)hr);
            return false;
        }
        create_factory = native_factory;
        bool upgraded = streamline_upgrade_interface((void**)&create_factory);
        if (!upgraded || create_factory == native_factory) {
            LOG_E("present", "cannot upgrade the Streamline factory");
            native_factory->Release();
            return false;
        }
        // slUpgradeInterface's proxy holds its own native reference.
        native_factory->Release();
    }
    IDXGISwapChain1* sc1 = nullptr;
    HRESULT hr = create_factory->CreateSwapChainForHwnd(p->queue, hwnd, &sd, nullptr, nullptr, &sc1);
    if (create_factory != factory)
        create_factory->Release();
    if (FAILED(hr)) {
        LOG_E("present", "cannot create the swap chain (0x%08lx)", (unsigned long)hr);
        return false;
    }
    IDXGISwapChain* native_sc = nullptr;
    if (streamline_active()) {
        // Do not silently present through a native swap chain if the factory did not supply a proxy.
        if (!streamline_native_interface(sc1, (void**)&native_sc) || !native_sc || native_sc == sc1) {
            LOG_E("present", "Streamline factory did not return a swap chain proxy");
            if (native_sc)
                native_sc->Release();
            sc1->Release();
            return false;
        }
        hr = native_sc->QueryInterface(IID_PPV_ARGS(&p->native_swap_chain));
        native_sc->Release();
        if (FAILED(hr)) {
            sc1->Release();
            return false;
        }
    }
    hr = sc1->QueryInterface(IID_PPV_ARGS(&p->swap_chain));
    sc1->Release();
    if (FAILED(hr)) {
        if (p->native_swap_chain) {
            p->native_swap_chain->Release();
            p->native_swap_chain = nullptr;
        }
        return false;
    }
    if (!p->native_swap_chain)
        p->native_swap_chain = p->swap_chain;
    // The window handles Alt+Enter itself (borderless fullscreen).
    factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);

    DXGI_SWAP_CHAIN_DESC1 actual;
    p->native_swap_chain->GetDesc1(&actual);
    p->width = actual.Width;
    p->height = actual.Height;

    D3D12_DESCRIPTOR_HEAP_DESC rh = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, FRAME_COUNT};
    D3D12_DESCRIPTOR_HEAP_DESC sh = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, FRAME_COUNT * PRESENT_MAX_PLANES,
                                     D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    if (FAILED(device->CreateDescriptorHeap(&rh, IID_PPV_ARGS(&p->rtv_heap))) ||
        FAILED(device->CreateDescriptorHeap(&sh, IID_PPV_ARGS(&p->srv_heap))))
        return false;
    p->rtv_stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    p->srv_stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    acquire_buffers(p);

    // The root signature is part of the shaders.
    if (FAILED(device->CreateRootSignature(0, k_present_vs, sizeof(k_present_vs),
                                           IID_PPV_ARGS(&p->root_signature))))
        return false;
    p->opaque = create_pipeline(device, p->root_signature, false);
    p->blend = create_pipeline(device, p->root_signature, true);
    if (!p->opaque || !p->blend)
        return false;

    for (u32 i = 0; i < FRAME_COUNT; i++)
        if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                  IID_PPV_ARGS(&p->allocators[i]))))
            return false;
    if (FAILED(device->CreateCommandList1(0, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_FLAG_NONE,
                                          IID_PPV_ARGS(&p->list))) ||
        FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&p->fence))))
        return false;

    LOG_I("present", "swap chain %ux%u on its own queue, %s", p->width, p->height,
          p->tearing ? "tearing allowed" : "no tearing");
    window_ensure_visible();
    return true;
}

static bool setup(Presenter* p) {
    if (setup_resources(p))
        return true;
    release_setup(p);
    return false;
}

// Graphics debugger captures. Under RenderDoc (renderdoccmd or its UI launching us) or PIX (pixtool or
// its UI), F12 captures the next frame, and SLUDGE_RENDERDOC_FRAME=<n>[,<n>...] the frames after those
// presents (up to 16, ascending). The debuggers' own capture keys are left alone: F12 goes through the
// window, which owns the keyboard. PIX writes its captures next to the native host. Title rendering runs on
// its own queues, so a capture spans the whole frame.
typedef int(__cdecl* RenderDocGetApi)(int version, void** api);
typedef void(__cdecl* RenderDocSetCaptureKeys)(void* keys, int count);
typedef HRESULT(WINAPI* PixCaptureNextFrame)(const wchar_t* file, u32 frames); // WinPixGpuCapturer.dll
#define RENDERDOC_API_VERSION_1_1_2 10102
#define RENDERDOC_SET_CAPTURE_KEYS  6 // entries of the API function table
#define RENDERDOC_TRIGGER_CAPTURE   15
#define CAPTURE_MAX_FRAMES          16

static void capture_frame() {
    static void** s_renderdoc = nullptr;
    static PixCaptureNextFrame s_pix = nullptr;
    static wchar_t s_pix_dir[MAX_PATH];
    static u64 s_frames[CAPTURE_MAX_FRAMES];
    static u32 s_frame_count = 0, s_next = 0;
    static u64 s_frame = 0;
    static bool s_checked = false;
    if (!s_checked) {
        s_checked = true;
        HMODULE renderdoc = GetModuleHandleW(L"renderdoc.dll");
        RenderDocGetApi get_api =
            renderdoc ? (RenderDocGetApi)GetProcAddress(renderdoc, "RENDERDOC_GetAPI") : nullptr;
        if (!get_api || get_api(RENDERDOC_API_VERSION_1_1_2, (void**)&s_renderdoc) != 1)
            s_renderdoc = nullptr;
        HMODULE pix = GetModuleHandleW(L"WinPixGpuCapturer.dll");
        s_pix = pix && !s_renderdoc ? (PixCaptureNextFrame)GetProcAddress(pix, "CaptureNextFrame") : nullptr;
        if (!s_renderdoc && !s_pix)
            return;
        if (s_renderdoc)
            ((RenderDocSetCaptureKeys)s_renderdoc[RENDERDOC_SET_CAPTURE_KEYS])(nullptr, 0);
        if (s_pix) {
            wchar_t self[MAX_PATH];
            GetModuleFileNameW(nullptr, self, MAX_PATH); // once, at the first present
            path_dir_w(s_pix_dir, MAX_PATH, self);
        }
        char value[256];
        if (GetEnvironmentVariableA("SLUDGE_RENDERDOC_FRAME", value, sizeof(value))) {
            for (const char* p = value; *p && s_frame_count < CAPTURE_MAX_FRAMES;) {
                char* end = nullptr;
                u64 frame = strtoull(p, &end, 10);
                if (end == p)
                    break;
                s_frames[s_frame_count++] = frame;
                p = *end == ',' ? end + 1 : end;
            }
        }
        LOG_I("present", "%s: F12 captures a frame (%u frames listed)", s_renderdoc ? "RenderDoc" : "PIX",
              s_frame_count);
    }
    if (!s_renderdoc && !s_pix)
        return;
    ++s_frame;
    bool trigger = window_take_capture_request();
    while (s_next < s_frame_count && s_frames[s_next] < s_frame)
        s_next++; // passed (not ascending)
    if (s_next < s_frame_count && s_frames[s_next] == s_frame) {
        trigger = true;
        s_next++;
    }
    if (!trigger)
        return;
    if (s_renderdoc) {
        ((void(__cdecl*)())s_renderdoc[RENDERDOC_TRIGGER_CAPTURE])();
    } else {
        wchar_t file[MAX_PATH];
        _snwprintf(file, MAX_PATH, L"%s\\sludgemu_frame%llu.wpix", s_pix_dir, (unsigned long long)s_frame + 1);
        HRESULT hr = s_pix(file, 1);
        if (FAILED(hr)) {
            LOG_E("present", "PIX refused to capture frame %llu (0x%08lx)", (unsigned long long)s_frame + 1,
                  (unsigned long)hr);
            return;
        }
        g_pix_capture.requested(GetTickCount64() + STALL_NO_PROGRESS_FAILSAFE_US / 1000);
    }
    LOG_I("present", "%s: capturing frame %llu", s_renderdoc ? "RenderDoc" : "PIX", (unsigned long long)s_frame + 1);
}

static void wait_frame(Presenter* p, u64 value) {
    if (p->fence->GetCompletedValue() < value)
        p->fence->SetEventOnCompletion(value, nullptr);
}

// Follows the window's size; the swap chain's buffers must be idle and unreferenced to resize. False
// while the GPU still runs presents: waiting for them could wait for title work submitted after this
// present (see presenter_present).
static bool fit_window(Presenter* p) {
    u32 w, h;
    output_size(p->output_height, &w, &h);
    if (!w || !h || (w == p->failed_width && h == p->failed_height))
        return true;
    p->failed_width = p->failed_height = 0;
    if (w == p->width && h == p->height)
        return true;
    if (p->fence->GetCompletedValue() < p->drawn_value)
        return false;
    for (u32 i = 0; i < FRAME_COUNT; i++) {
        p->buffers[i]->Release();
        p->buffers[i] = nullptr;
    }
    HRESULT hr = p->swap_chain->ResizeBuffers(FRAME_COUNT, w, h, BACK_FORMAT, p->swap_flags);
    if (FAILED(hr)) {
        // Keep presenting the old buffers until the requested dimensions change.
        p->failed_width = w;
        p->failed_height = h;
        LOG_E("present", "cannot resize the swap chain to %ux%u (0x%08lx)", w, h, (unsigned long)hr);
    }
    DXGI_SWAP_CHAIN_DESC1 actual;
    p->native_swap_chain->GetDesc1(&actual);
    p->width = actual.Width;
    p->height = actual.Height;
    acquire_buffers(p);
    return true;
}

// Shows HDR10 frames as such: Windows converts them where the display isn't in HDR mode.
static void set_output_hdr(Presenter* p, bool hdr) {
    if (hdr == p->hdr)
        return;
    DXGI_COLOR_SPACE_TYPE space =
        hdr ? DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    HRESULT hr = p->swap_chain->SetColorSpace1(space);
    if (FAILED(hr)) {
        LOG_W_ONCE("present", "cannot present in color space %d (0x%08lx)", space, (unsigned long)hr);
        return;
    }
    p->hdr = hdr;
    LOG_I("present", "output is %s", hdr ? "HDR10" : "SDR");
}

// Windows has no query for variable refresh, but counts the display's refreshes: a fixed display makes its
// mode's rate of them whatever is presented, a variable one fewer, following the frames.
static void watch_refresh(Presenter* p) {
    DXGI_FRAME_STATISTICS now;
    if (FAILED(p->native_swap_chain->GetFrameStatistics(&now))) {
        p->refresh_from = {}; // the counts start over (a mode change)
        return;
    }
    DXGI_FRAME_STATISTICS from = p->refresh_from;
    if (!from.SyncQPCTime.QuadPart) {
        p->refresh_from = now;
        return;
    }
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    f64 seconds = (f64)(now.SyncQPCTime.QuadPart - from.SyncQPCTime.QuadPart) / (f64)frequency.QuadPart;
    if (seconds < 0.5)
        return;
    p->refresh_from = now;
    f64 limit = window_refresh_rate() * 0.9;
    if ((now.PresentCount - from.PresentCount) / seconds >= limit)
        return; // frames at the display's full rate look the same on both
    bool vrr = (now.SyncRefreshCount - from.SyncRefreshCount) / seconds < limit;
    if (vrr != p->vrr)
        LOG_I("present", "the display's refresh rate is %s", vrr ? "variable" : "fixed");
    p->vrr = vrr;
}

bool presenter_display_vrr() {
    return g_presenter.vrr;
}

bool presenter_display_hdr(DisplayLuminance* out) {
    // A new factory: an older one keeps the outputs as they were when it was made.
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
        return false;
    HMONITOR monitor = MonitorFromWindow(window_main(), MONITOR_DEFAULTTOPRIMARY);
    bool hdr = false;
    IDXGIAdapter1* adapter;
    for (u32 a = 0; SUCCEEDED(factory->EnumAdapters1(a, &adapter)); a++) {
        IDXGIOutput* output;
        for (u32 o = 0; SUCCEEDED(adapter->EnumOutputs(o, &output)); o++) {
            IDXGIOutput6* output6 = nullptr;
            DXGI_OUTPUT_DESC1 d;
            if (SUCCEEDED(output->QueryInterface(IID_PPV_ARGS(&output6))) &&
                SUCCEEDED(output6->GetDesc1(&d)) && d.Monitor == monitor &&
                d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) {
                *out = {d.MinLuminance, d.MaxLuminance, d.MaxFullFrameLuminance};
                hdr = true;
            }
            if (output6)
                output6->Release();
            output->Release();
        }
        adapter->Release();
    }
    factory->Release();
    return hdr;
}

// A view that reads the stored values as they are: the swap chain shows them unconverted.
static DXGI_FORMAT plane_view_format(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8X8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
        return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    default:
        return f;
    }
}

static void draw_plane(Presenter* p, u32 frame, u32 index, const PresentPlane& plane, const f32 display[4],
                       const OverlayBackdrop& panel) {
    ID3D12Device* device = gpu_device();
    D3D12_RESOURCE_DESC desc = plane.texture->GetDesc();
    D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
    v.Format = plane_view_format(desc.Format);
    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    v.Texture2D.MipLevels = 1;
    u32 slot = frame * PRESENT_MAX_PLANES + index;
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = p->srv_heap->GetCPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE gpu = p->srv_heap->GetGPUDescriptorHandleForHeapStart();
    cpu.ptr += slot * p->srv_stride;
    gpu.ptr += slot * p->srv_stride;
    device->CreateShaderResourceView(plane.texture, &v, cpu);

    // Destination: the plane's rectangle of the display area, in clip space (y up).
    f32 dw = display[2] - display[0], dh = display[3] - display[1];
    f32 x0 = display[0] + plane.dest[0] * dw, x1 = display[0] + plane.dest[2] * dw;
    f32 y0 = display[1] + plane.dest[1] * dh, y1 = display[1] + plane.dest[3] * dh;
    f32 tw = (f32)desc.Width, th = (f32)desc.Height;
    const D3D12_RECT& s = plane.source;
    bool whole = s.right <= s.left || s.bottom <= s.top;
    f32 constants[] = {
        x0 / p->width * 2.0f - 1.0f,
        1.0f - y0 / p->height * 2.0f,
        x1 / p->width * 2.0f - 1.0f,
        1.0f - y1 / p->height * 2.0f,
        whole ? 0.0f : s.left / tw,
        whole ? 0.0f : s.top / th,
        whole ? 1.0f : s.right / tw,
        whole ? 1.0f : s.bottom / th,
        p->hdr && !plane.hdr ? PRESENT_SDR_WHITE_NITS : 0.0f,
        panel.radius, panel.left, panel.top, panel.right, panel.bottom,
    };
    p->list->SetPipelineState(index == 0 ? p->opaque : p->blend);
    p->list->SetGraphicsRoot32BitConstants(0, ARRAY_COUNT(constants), constants, 0);
    p->list->SetGraphicsRootDescriptorTable(1, gpu);
    SLUDGE_PIX_GPU(p->list, "Present/Composite plane");
    p->list->DrawInstanced(4, 1, 0, 0);
}

static void buffer_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* buffer, bool to_target) {
    D3D12_TEXTURE_BARRIER b = {};
    b.SyncBefore = to_target ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_RENDER_TARGET;
    b.SyncAfter = to_target ? D3D12_BARRIER_SYNC_RENDER_TARGET : D3D12_BARRIER_SYNC_NONE;
    b.AccessBefore = to_target ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_RENDER_TARGET;
    b.AccessAfter = to_target ? D3D12_BARRIER_ACCESS_RENDER_TARGET : D3D12_BARRIER_ACCESS_NO_ACCESS;
    b.LayoutBefore = to_target ? D3D12_BARRIER_LAYOUT_PRESENT : D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    b.LayoutAfter = to_target ? D3D12_BARRIER_LAYOUT_RENDER_TARGET : D3D12_BARRIER_LAYOUT_PRESENT;
    b.pResource = buffer;
    b.Subresources.IndexOrFirstMipLevel = 0xffffffff; // all
    D3D12_BARRIER_GROUP g = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    g.pTextureBarriers = &b;
    list->Barrier(1, &g);
}

// Console titles hand over planes in the present layout (desktop's common layout) with no access
// after their last write. The composite reads them as shader resources in between and gives them
// back as they came, which is what the title's next barrier on them names as its starting point.
static void plane_barriers(ID3D12GraphicsCommandList7* list, const PresentPlane* planes, u32 count,
                           bool to_read) {
    D3D12_TEXTURE_BARRIER b[PRESENT_MAX_PLANES] = {};
    u32 n = 0;
    for (u32 i = 0; i < count && i < PRESENT_MAX_PLANES; i++) {
        ID3D12Resource* t = planes[i].texture;
        if (!t || (n == 1 && b[0].pResource == t)) // both planes may show one texture
            continue;
        D3D12_TEXTURE_BARRIER& o = b[n++];
        o.SyncBefore = to_read ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_PIXEL_SHADING;
        o.SyncAfter = to_read ? D3D12_BARRIER_SYNC_PIXEL_SHADING : D3D12_BARRIER_SYNC_NONE;
        o.AccessBefore = to_read ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        o.AccessAfter = to_read ? D3D12_BARRIER_ACCESS_SHADER_RESOURCE : D3D12_BARRIER_ACCESS_NO_ACCESS;
        o.LayoutBefore = to_read ? D3D12_BARRIER_LAYOUT_PRESENT : D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        o.LayoutAfter = to_read ? D3D12_BARRIER_LAYOUT_SHADER_RESOURCE : D3D12_BARRIER_LAYOUT_PRESENT;
        o.pResource = t;
        o.Subresources.IndexOrFirstMipLevel = 0xffffffff; // all
    }
    if (!n)
        return;
    D3D12_BARRIER_GROUP g = {D3D12_BARRIER_TYPE_TEXTURE, n};
    g.pTextureBarriers = b;
    list->Barrier(1, &g);
}

// --- frame capture (diagnostics) ---------------------------------------------------------------------
//
// SLUDGE_CAPTURE_FRAMES=<first>,<count>[,<stride>] writes <count> presented frames starting at
// <first>, spaced by <stride> (default 1), as BMP files (to SLUDGE_CAPTURE_DIR, or next to the
// log): what reaches the window frame by frame, for flicker and other things window screenshots
// don't show. Captured frames wait for the GPU.

static struct {
    u64 first, count, stride;
    char dir[260];
    u64 presented;
    ID3D12Resource* readback;
    u64 readback_bytes;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
    u64 width, height;
} g_capture;

static void capture_init() {
    // The CRT's copy of the environment: the title may change the process's own by now.
    const char* spec = getenv("SLUDGE_CAPTURE_FRAMES");
    if (!spec)
        return;
    char* comma = nullptr;
    g_capture.first = strtoull(spec, &comma, 10);
    g_capture.count = 1;
    g_capture.stride = 1;
    if (comma && *comma == ',') {
        char* comma2 = nullptr;
        g_capture.count = strtoull(comma + 1, &comma2, 10);
        if (comma2 && *comma2 == ',') {
            u64 s = strtoull(comma2 + 1, nullptr, 10);
            g_capture.stride = s ? s : 1;
        }
    }
    const char* dir = getenv("SLUDGE_CAPTURE_DIR");
    strcpy_s(g_capture.dir, dir && strlen(dir) < sizeof(g_capture.dir) ? dir : ".");
    if (g_capture.stride > 1)
        LOG_I("present", "capturing %llu frames from %llu (stride %llu) to %s", g_capture.count,
              g_capture.first, g_capture.stride, g_capture.dir);
    else
        LOG_I("present", "capturing frames %llu..%llu to %s", g_capture.first,
              g_capture.first + g_capture.count - 1, g_capture.dir);
}

// Whether to capture the frame being presented; makes the readback buffer for its size.
static bool capture_this_frame(ID3D12Resource* buffer) {
    u64 index = g_capture.presented++;
    if (!g_capture.count || index < g_capture.first)
        return false;
    u64 delta = index - g_capture.first;
    if (delta % g_capture.stride != 0 || delta / g_capture.stride >= g_capture.count)
        return false;
    D3D12_RESOURCE_DESC desc = buffer->GetDesc();
    if (!g_capture.readback || desc.Width != g_capture.width || desc.Height != g_capture.height) {
        if (g_capture.readback)
            gpu_retire(g_capture.readback);
        g_capture.readback = nullptr;
        u64 bytes = 0;
        gpu_device()->GetCopyableFootprints(&desc, 0, 1, 0, &g_capture.footprint, nullptr, nullptr, &bytes);
        D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        HRESULT hr = gpu_device()->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd,
                                                           D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                           IID_PPV_ARGS(&g_capture.readback));
        if (FAILED(hr)) {
            LOG_E("present", "cannot create the frame capture buffer (0x%08lx)", (unsigned long)hr);
            g_capture.count = 0;
            return false;
        }
        g_capture.readback_bytes = bytes;
        g_capture.width = desc.Width;
        g_capture.height = desc.Height;
    }
    return true;
}

static void capture_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* buffer, bool before_copy) {
    D3D12_TEXTURE_BARRIER b = {};
    b.SyncBefore = before_copy ? D3D12_BARRIER_SYNC_RENDER_TARGET : D3D12_BARRIER_SYNC_COPY;
    b.SyncAfter = before_copy ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_RENDER_TARGET;
    b.AccessBefore = before_copy ? D3D12_BARRIER_ACCESS_RENDER_TARGET : D3D12_BARRIER_ACCESS_COPY_SOURCE;
    b.AccessAfter = before_copy ? D3D12_BARRIER_ACCESS_COPY_SOURCE : D3D12_BARRIER_ACCESS_RENDER_TARGET;
    b.LayoutBefore = before_copy ? D3D12_BARRIER_LAYOUT_RENDER_TARGET : D3D12_BARRIER_LAYOUT_COPY_SOURCE;
    b.LayoutAfter = before_copy ? D3D12_BARRIER_LAYOUT_COPY_SOURCE : D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    b.pResource = buffer;
    b.Subresources.IndexOrFirstMipLevel = 0xffffffff;
    D3D12_BARRIER_GROUP g = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    g.pTextureBarriers = &b;
    list->Barrier(1, &g);
}

static void capture_record(ID3D12GraphicsCommandList7* list, ID3D12Resource* buffer) {
    capture_barrier(list, buffer, true);
    D3D12_TEXTURE_COPY_LOCATION dst = {g_capture.readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = g_capture.footprint;
    D3D12_TEXTURE_COPY_LOCATION src = {buffer, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    capture_barrier(list, buffer, false);
}

// Writes the captured frame (10-bit channels, cut to 8) once the GPU is done with it.
static void capture_write(u64 index) {
    u8* data = nullptr;
    D3D12_RANGE all = {0, (SIZE_T)g_capture.readback_bytes};
    HRESULT hr = g_capture.readback->Map(0, &all, (void**)&data);
    if (FAILED(hr)) {
        LOG_E("present", "cannot map the frame capture buffer (0x%08lx)", (unsigned long)hr);
        return;
    }
    char path[320];
    snprintf(path, sizeof(path), "%s/frame_%06llu.bmp", g_capture.dir, index);
    FILE* f = nullptr;
    if (fopen_s(&f, path, "wb") != 0 || !f)
        LOG_E("present", "cannot write %s", path);
    if (f) {
        u32 w = (u32)g_capture.width, h = (u32)g_capture.height, row = w * 3, pad = (4 - row % 4) % 4;
        u32 image = (row + pad) * h;
        u8 header[54] = {'B', 'M'};
        *(u32*)(header + 2) = 54 + image;
        *(u32*)(header + 10) = 54;
        *(u32*)(header + 14) = 40;
        *(s32*)(header + 18) = (s32)w;
        *(s32*)(header + 22) = -(s32)h; // top down
        *(u16*)(header + 26) = 1;
        *(u16*)(header + 28) = 24;
        *(u32*)(header + 34) = image;
        fwrite(header, 1, sizeof(header), f);
        u8* line = (u8*)malloc(row + pad);
        for (u32 y = 0; line && y < h; y++) {
            const u32* px = (const u32*)(data + (u64)y * g_capture.footprint.Footprint.RowPitch);
            for (u32 x = 0; x < w; x++) {
                u32 v = px[x];
                line[x * 3 + 0] = (u8)(((v >> 20) & 0x3ff) >> 2); // B
                line[x * 3 + 1] = (u8)(((v >> 10) & 0x3ff) >> 2); // G
                line[x * 3 + 2] = (u8)((v & 0x3ff) >> 2);         // R
            }
            memset(line + row, 0, pad);
            fwrite(line, 1, row + pad, f);
        }
        free(line);
        fclose(f);
    }
    D3D12_RANGE none = {0, 0};
    g_capture.readback->Unmap(0, &none);
}

u32 presenter_frame_count() {
    return FRAME_COUNT;
}

u64 presenter_completed() {
    // Created once with the swap chain and kept, so it can be read without the lock.
    ID3D12Fence* fence = g_presenter.fence;
    return fence ? fence->GetCompletedValue() : UINT64_MAX;
}

void presenter_signal_completed(u64 value, HANDLE event) {
    ID3D12Fence* fence = g_presenter.fence;
    if (!fence || FAILED(fence->SetEventOnCompletion(value, event)))
        SetEvent(event);
}

// Completes the present's submission number on the source queue's slot. The drawing runs on the
// presentation queue, so nothing is recorded on the slot here: a present dropped still signals the
// number reserved for it (later numbers would otherwise complete before it), and a direct present
// (number 0) has no reserved number to complete.
static void submit_present(ID3D12CommandQueue* queue, u32 slot, u64 number) {
    if (number)
        gpu_queue_execute_reserved(queue, slot, number, 0, nullptr);
}

const void* presenter_root_signature(usize* size) {
    *size = sizeof(k_present_vs);
    return k_present_vs;
}

// Draws the oldest queued frame into the back buffer, which is the next to show: DXGI has only the current
// one written. Lock held.
static void draw_front(Presenter* p) {
    QueuedFrame& f = p->queued[p->queued_first];
    p->front_shown = p->front_overlay = p->front_captured = false;
    // The presenter never waits for the GPU, which may be waiting for title work submitted after the frame.
    // While the back buffer's allocator and descriptors are still in use, or a resize waits for the GPU,
    // frames are dropped; the GPU catches up meanwhile.
    u32 frame = p->swap_chain->GetCurrentBackBufferIndex();
    GpuListAccess access = GpuListAccess::Independent;
    HRESULT hr = E_FAIL;
    if (!fit_window(p) || p->fence->GetCompletedValue() < p->frame_fence[frame]) {
        LOG_W_ONCE("present", "the GPU is behind the presents; presents are dropped until it catches up");
    } else {
        frame = p->swap_chain->GetCurrentBackBufferIndex(); // resizing starts the buffers over
        bool hdr = false;
        for (u32 i = 0; i < f.count; i++) {
            if (!f.planes[i].texture)
                continue;
            hdr |= f.planes[i].hdr;
            if (!f.planes[i].independent)
                access = GpuListAccess::Texture;
        }
        set_output_hdr(p, hdr);
        p->allocators[frame]->Reset();
        p->list->Reset(p->allocators[frame], nullptr);

        ID3D12Resource* buffer = p->buffers[frame];
        D3D12_CPU_DESCRIPTOR_HANDLE rtv = p->rtv_heap->GetCPUDescriptorHandleForHeapStart();
        rtv.ptr += frame * p->rtv_stride;
        buffer_barrier(p->list, buffer, true);
        plane_barriers(p->list, f.planes, f.count, true);
        static const f32 k_black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        p->list->ClearRenderTargetView(rtv, k_black, 0, nullptr);
        p->list->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
        D3D12_VIEWPORT viewport = {0.0f, 0.0f, (f32)p->width, (f32)p->height, 0.0f, 1.0f};
        D3D12_RECT scissor = {0, 0, (LONG)p->width, (LONG)p->height};
        p->list->RSSetViewports(1, &viewport);
        p->list->RSSetScissorRects(1, &scissor);
        p->list->SetGraphicsRootSignature(p->root_signature);
        p->list->SetDescriptorHeaps(1, &p->srv_heap);
        p->list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);

        // The display area: the largest 16:9 rectangle centered in the window.
        f32 w = (f32)p->width, h = (f32)p->height;
        f32 dw = w, dh = w / DISPLAY_ASPECT;
        if (dh > h) {
            dh = h;
            dw = h * DISPLAY_ASPECT;
        }
        f32 display[4] = {(w - dw) * 0.5f, (h - dh) * 0.5f, (w + dw) * 0.5f, (h + dh) * 0.5f};
        OverlayBackdrop panel = {};
        p->front_overlay = overlay_active() && overlay_prepare(p->queue, BACK_FORMAT, p->hdr, p->width,
                                                               p->height, f.present_us, panel);
        for (u32 i = 0; i < f.count; i++)
            if (f.planes[i].texture)
                draw_plane(p, frame, i, f.planes[i], display, panel);
        // On top of the planes, before the optional capture copy below (so captures show the HUD).
        // Same list and queue slot: the presenter's fence signal after Close covers the overlay too.
        if (p->front_overlay) {
            SLUDGE_PIX_GPU(p->list, "Present/Overlay");
            overlay_draw(p->list);
        }
        p->front_capture_index = g_capture.presented;
        p->front_captured = capture_this_frame(buffer);
        if (p->front_captured)
            capture_record(p->list, buffer);

        plane_barriers(p->list, f.planes, f.count, false);
        buffer_barrier(p->list, buffer, false);
        hr = p->list->Close();
        if (FAILED(hr))
            LOG_E("present", "presentation list failed to close (0x%08lx)", (unsigned long)hr);
        p->frame_fence[frame] = f.value;
    }
    if (SUCCEEDED(hr)) {
        gpu_queue_wait_on(p->queue, f.ready, f.ready_value);
        ID3D12CommandList* lists[1] = {p->list};
        gpu_queue_execute(p->queue, p->slot, 1, lists, access);
        capture_frame(); // called under the presenter lock
        p->front_shown = true;
    }
    gpu_queue_signal_on(p->queue, p->fence, f.value);
    p->drawn_value = f.value;
    for (u32 i = 0; i < f.count; i++)
        if (f.planes[i].texture)
            gpu_retire(f.planes[i].texture);
}

// Shows the queued frames up to `value`, and draws the one after them. Lock held.
static void show_frames(Presenter* p, u64 value) {
    while (p->queued_count && p->queued[p->queued_first].value <= value) {
        const QueuedFrame& f = p->queued[p->queued_first];
        if (p->front_shown) {
            UINT flags = p->unsynced && p->tearing ? DXGI_PRESENT_ALLOW_TEARING : 0;
            HRESULT hr;
            {
                PixDriverCall capture(g_pix_capture);
                hr = p->swap_chain->Present(p->unsynced ? 0 : 1, flags);
            }
            g_pix_capture.presented(FAILED(hr));
            // DXGI_STATUS_OCCLUDED is not a displayed frame. Neither are failed closes or presents.
            if (p->front_overlay && hr == S_OK)
                overlay_presented(f.present_us);
            if (FAILED(hr) && !gpu_device_lost(hr))
                LOG_E("present", "Present failed (0x%08lx)", (unsigned long)hr);
            watch_refresh(p);
            if (p->front_captured) {
                wait_frame(p, f.value);
                capture_write(p->front_capture_index);
            }
        }
        p->queued_first = (p->queued_first + 1) % QUEUED_FRAMES;
        p->queued_count--;
        if (p->queued_count)
            draw_front(p);
    }
}

void presenter_flip(u64 value) {
    Presenter* p = &g_presenter;
    AcquireSRWLockExclusive(&p->lock);
    show_frames(p, value);
    ReleaseSRWLockExclusive(&p->lock);
}

u64 presenter_present(ID3D12CommandQueue* queue, u32 slot, u64 number, const PresentPlane* planes,
                      u32 count) {
    const u64 present_us = shader_wait_now_us();
    Presenter* p = &g_presenter;
    AcquireSRWLockExclusive(&p->lock);
    // Two volatile reads while the overlay was never activated (see gpu/overlay.h).
    overlay_poll_toggles();
    if (!p->swap_chain && !p->failed && !setup(p)) {
        LOG_E("present", "presentation unavailable; frames are dropped");
        p->failed = true;
    }
    if (p->failed) {
        submit_present(queue, slot, number);
        ReleaseSRWLockExclusive(&p->lock);
        return 0;
    }
    if (p->queued_count == QUEUED_FRAMES)
        show_frames(p, p->queued[p->queued_first].value);
    u32 index = (p->queued_first + p->queued_count) % QUEUED_FRAMES;
    QueuedFrame& f = p->queued[index];
    f.count = count < PRESENT_MAX_PLANES ? count : PRESENT_MAX_PLANES;
    for (u32 i = 0; i < f.count; i++) {
        f.planes[i] = planes[i];
        if (planes[i].texture)
            planes[i].texture->AddRef();
    }
    f.present_us = present_us;
    u64 value = f.value = ++p->fence_value;
    f.ready = p->incoming[index];
    f.ready_value = ++p->incoming_value[index];
    gpu_queue_signal_on(queue, f.ready, f.ready_value);
    if (p->single_buffer)
        gpu_queue_wait_on(queue, p->fence, value);
    submit_present(queue, slot, number);
    p->queued_count++;
    if (p->queued_count == 1)
        draw_front(p);
    if (p->unsynced || !count) // (no flip follows a present without planes)
        show_frames(p, value);
    ReleaseSRWLockExclusive(&p->lock);
    return value;
}
