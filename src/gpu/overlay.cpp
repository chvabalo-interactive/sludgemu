#include "gpu/overlay.h"

#include <float.h>
#include <math.h>
#include <psapi.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "backends/imgui_impl_dx12.h"
#include "common/log.h"
#include "common/str.h"
#include "gpu/achievement_ui.h"
#include "gpu/appearance_palette.h"
#include "hle/xgameruntime/achievements.h"
#include "hle/xgameruntime/text_entry.h"
#include "gpu/gpu.h"
#include "gpu/hud_memory.h"
#include "gpu/overlay_telemetry.h"
#include "generated/overlay_icon.h" // build-time RGBA pixels of sludgemu32.png (src/CMakeLists.txt)
#include "gpu/presenter.h"
#include "gpu/shader_notice.h"
#include "gpu/streamline.h"
#include "gpu/user_settings.h"
#include "core/render_scale_profile.h"
#include "hle/fidelityfx/fidelityfx.h"
#include "implot.h"
#include "imgui.h"
#include "platform/window.h"

// Threading model (deliberate): the present thread owns the ImGui context end to end. The window
// thread never touches ImGui: the official Win32 backend's WndProcHandler mutates IO on the
// message thread and can answer a mouse-down with SetCapture, which synchronously sends
// WM_CAPTURECHANGED back into the window procedure - reentrancy that would deadlock any lock
// held across frame building and invert locks against cross-thread SendMessage paths. Instead
// the window thread translates mouse messages into POD events on a bounded ring
// (overlay_window_message: no Win32 calls, no ImGui calls, the ring lock is held only to copy
// one small struct), and the present thread drains and feeds them to IO. The official Win32
// backend is therefore not compiled in, and its per-frame polling (cursor/key state) never runs.
//
// Queues: the D3D12 backend executes its one-time font-atlas upload on the queue given at Init
// and CPU-waits for its own fence. That queue is the runtime's setup queue (gpu_setup_queue, whose
// header contract is the proof): a direct queue that waits for no title work, made at device creation
// (target_tiles_init) long before the first present, owned by the gpu module and never released
// by us. Reusing it instead of a private queue avoids a second queue's driver allocation at
// activation (measured ~20 MiB private on the reference driver). Safety for the backend's direct
// ExecuteCommandLists/Signal on it, bypassing gpu_queue_execute's slot accounting:
// - The upload list references only backend-private resources (its upload buffer, the atlas
//   texture, its command list/allocator), all retained for the process life and reused only
//   after the backend's own fence wait, so no retire point needs to cover it and no tile/title
//   resource is ever referenced by it.
// - Ordering against setup work is queue order either way: submissions queued before the copy do
//   not touch the atlas, and the only waits that can sit ahead of the copy target tile queue
//   submissions counted before those waits were queued - never work of the present thread after
//   this present. So the
//   backend's fence wait cannot deadlock on work submitted later, exactly as on a private queue.
//   (On the title/presenter queue it could: queued title work may wait for submissions the title
//   has not made yet, and the presenter never waits for the GPU.)
// - The copy must complete before the presenter list reads the atlas, and it does: the backend
//   waits its fence on this thread inside RenderDrawData, before returning, and the presenter
//   list is submitted afterwards.
// After that one upload the backend submits nothing anywhere: steady-state draws are recorded
// into the presenter's list on the presenter's queue. Only if the setup queue is unavailable
// (its creation already failed and was logged by the gpu module) does init fall back to a
// dedicated queue retained for the process life, as before.
//
// Frame-ring safety (the backend does not fence its ring): ImGui_ImplDX12_RenderDrawData cycles
// pFrameResources[frameIndex++ % NumFramesInFlight] and overwrites the slot's upload buffers
// with no completion wait. Safety here is by construction:
// - NumFramesInFlight is presenter_frame_count(), the swap chain's frame count (no local copy).
// - RenderDrawData is called exactly once per successfully submitted present, in presenter
//   order, always on the same queue. Draws on other queues are skipped: the presenter draws
//   on the swap chain's own queue, and the presenter fence is only ever signalled there, so
//   the gate below cannot be satisfied by another queue's work.
// - The presenter draws into back buffer f only after its fence reached frame_fence[f], the
//   signal of the last submitted present that used f - which, with both rings advancing once
//   per submitted present, is exactly the present that last used this backend slot.
// So when a slot is overwritten, the GPU has completed the list that last read it - the same
// condition the presenter already relies on to reuse its per-frame command allocator and back
// buffer descriptors. (With the overlay hidden for a few presents the rings drift out of
// lockstep, but the gate still waits for a present at or after the slot's last use: reuse is
// always at least one full frame cycle after it.) Dropped presents advance neither ring and
// are not stamped.
// The font glyph set is fixed: fonts carry ImFontFlags_LockBakedSizes (one baked size for
// life - FontScaleMain/DPI/user-scale changes reuse it scaled, never rebake), and the first
// frame pre-touches every glyph the overlay can emit (see overlay_prepare). The atlas texture is
// therefore created once by that upload and never updated or destroyed while the process
// lives: no cross-queue lifetime question arises for it. Overlay resources are process-lifetime on
// purpose: there is no shutdown free racing the GPU (the destroy path simply exits).
// The HUD icon (sludgemu32.png, decoded to RGBA at build time) lives in that same atlas as a
// custom rectangle: no second texture, upload or decoder. Its pixels are (re)written after
// NewFrame whenever the rectangle's packed position or texture changes (see
// overlay_icon_write_pixels), always before the frame that uploads the texture, and drawn
// with ImGui::Image at an explicit size, so DPI/UI-scale changes never rebake anything.
//
// Two independent surfaces (HUD and settings panel): each hotkey toggles only its own flag, so
// closing one never closes the other, and the panel's "Show performance HUD" action brings the
// HUD back without closing the panel. The frametime ring only records presents while the HUD is
// visible: a hidden HUD never reports FPS for frames nobody was watching, and showing it starts
// from an empty ring. The panel never feeds the graph from its own presents.

#define OVERLAY_SRV_SLOTS 16
#define OVERLAY_EVENT_RING 256
#define OVERLAY_FONT_PIXELS 32.0f
#define OVERLAY_FONT_BASE_PX 15.0f

enum OverlayEventKind : u32 { OV_EV_POS, OV_EV_BUTTON, OV_EV_WHEEL };
struct OverlayEvent {
    u32 kind;
    f32 x, y;    // POS: client coordinates; WHEEL: x/y are wheel deltas
    u32 button;  // BUTTON: ImGui mouse button index
    bool down;
};

struct OverlayState {
    SRWLOCK event_lock;
    OverlayEvent events[OVERLAY_EVENT_RING];
    u32 ev_head, ev_tail, ev_count, ev_dropped;
    u32 ev_overflow; // ring was reset on overflow; drain synthesises button-ups (under event_lock)

    volatile long env_checked;
    volatile long active;      // HUD visible
    volatile long panel;       // settings panel open (independent of active)
    volatile long initialized; // published (InterlockedExchange) only once the backend is ready
    volatile long failed;      // init failed once; never retried (logged then)
    bool release_buttons;      // present thread only: feed synthetic button-ups next draw
    bool prewarmed;            // present thread only: first-draw glyph prebake done

    ID3D12CommandQueue* presenter_queue; // AddRef'ed; the only queue overlay draws execute on
    ID3D12CommandQueue* upload_queue;    // backend-only queue (the setup queue, or our fallback below)
    bool upload_queue_owned;             // true only for the fallback queue we created ourselves
    ID3D12DescriptorHeap* srv_heap;
    u32 srv_stride;
    u32 srv_used_mask;

    ImFont* font_regular; // also ImGui's default font: most HUD text
    ImFont* font_semibold; // headings and the FPS value
    ImFontAtlasRectId icon_rect_id; // custom atlas rect holding the icon; -1 until registered
    ImTextureData* icon_tex;        // present thread only: texture the icon pixels were written to
    int icon_x, icon_y;             // ... and the rect position they were written at

    UserSettings settings;    // persisted preferences (gpu/user_settings.h)
    bool hud_dragging;
    ImVec2 hud_grab;          // pointer offset within the card, in client pixels
    ImVec2 hud_size;
    ImGuiStyle base_style;    // unscaled style for DPI and user scale changes
    f32 ui_scale;             // current dpi * settings.scale, set before NewFrame, used by ui()
    ShaderNotice shader_notice;
    bool show_shader_notice;
    bool settings_dirty;      // an edit awaits its debounced save
    bool save_failed;         // last save attempt failed (shown in the panel footer)
    double saved_at;          // ImGui time of the last successful save (for the "Saved" cue)
    int category;             // visible settings section or Achievements
    int settings_category;    // restore last subsection after leaving Achievements
    int last_category;        // page the content scroll position belongs to

    OverlayFrames frames;
    u64 last_draw_us;
    f32 delta_time;
    u32 dpi;

    u64 last_poll_us;
    u64 ram_private, ram_working, ram_peak, sys_avail;
    u32 refresh_rate;
    GpuVideoMemory video;
    bool video_ok;
    f32 p50_ms, p95_ms; // cached at poll time (sorting per frame would be wasted present work)
    OverlayStreamStats stream_cur, stream_prev;
    f32 stream_req_rate, stream_mib_rate;
};

static OverlayState g_overlay = {SRWLOCK_INIT};

static void flag_set(volatile long* flag, long value) {
    InterlockedExchange(flag, value);
}

// Chosen once, at first overlay activation on the present thread. Custom-painted
// controls and the ImGui/ImPlot styles all consume the same immutable session colors.
static AppearancePalette palette = appearance_palette(AppearanceTheme::Midnight);
constexpr u32 k_warning = 0xffc781, k_error = 0xff9288, k_success = 0x85d99a;

static ImVec4 rgba(u32 rgb, f32 a = 1.0f) {
    return ImVec4((f32)((rgb >> 16) & 0xff) / 255.0f, (f32)((rgb >> 8) & 0xff) / 255.0f,
                  (f32)(rgb & 0xff) / 255.0f, a);
}
static ImU32 rgba32(u32 rgb, f32 a = 1.0f) {
    return IM_COL32((rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255, (int)(a * 255.0f + 0.5f));
}
// Design-space (96 dpi, scale 1.0) pixels to current scaled pixels.
static f32 ui(f32 v) {
    return v * g_overlay.ui_scale;
}

static void srv_alloc(ImGui_ImplDX12_InitInfo*, D3D12_CPU_DESCRIPTOR_HANDLE* out_cpu,
                      D3D12_GPU_DESCRIPTOR_HANDLE* out_gpu) {
    OverlayState* g = &g_overlay;
    for (u32 i = 0; i < OVERLAY_SRV_SLOTS; i++) {
        if (g->srv_used_mask & (1u << i))
            continue;
        g->srv_used_mask |= 1u << i;
        *out_cpu = g->srv_heap->GetCPUDescriptorHandleForHeapStart();
        *out_gpu = g->srv_heap->GetGPUDescriptorHandleForHeapStart();
        out_cpu->ptr += i * g->srv_stride;
        out_gpu->ptr += i * g->srv_stride;
        return;
    }
    LOG_E_ONCE("overlay", "SRV heap exhausted");
    return;
}

static void srv_free(ImGui_ImplDX12_InitInfo*, D3D12_CPU_DESCRIPTOR_HANDLE cpu,
                     D3D12_GPU_DESCRIPTOR_HANDLE) {
    OverlayState* g = &g_overlay;
    u64 base = g->srv_heap->GetCPUDescriptorHandleForHeapStart().ptr;
    if (cpu.ptr < base || g->srv_stride == 0)
        return;
    u32 slot = (u32)((cpu.ptr - base) / g->srv_stride);
    if (slot < OVERLAY_SRV_SLOTS)
        g->srv_used_mask &= ~(1u << slot);
}

static ImFont* load_font(const wchar_t* dir, const wchar_t* file, float pixels) {
    wchar_t path[MAX_PATH * 2];
    _snwprintf(path, ARRAY_COUNT(path), L"%s\\assets\\fonts\\%s", dir, file);
    path[ARRAY_COUNT(path) - 1] = 0;
    char narrow[MAX_PATH * 2];
    str_to_narrow(narrow, sizeof(narrow), path);
    ImFontConfig cfg = {};
    cfg.OversampleH = 1;
    cfg.OversampleV = 1;
    // Fixed glyph set only (printable ASCII + Latin-1 supplement, which covers every string
    // the HUD emits including the middle dot): the default ranges would bake thousands of
    // glyphs per font into a multi-megabyte atlas we neither need nor want to upload.
    static const ImWchar k_glyph_ranges[] = {0x20, 0xff, 0};
    cfg.GlyphRanges = k_glyph_ranges;
    ImFont* font = ImGui::GetIO().Fonts->AddFontFromFileTTF(narrow, pixels, &cfg);
    if (font)
        font->Flags |= ImFontFlags_LockBakedSizes; // one baked size for life: FontScaleMain/DPI changes reuse it, never rebake
    if (!font)
        LOG_W("overlay", "font %s not loaded (ImGui default font is used)", narrow);
    return font;
}

// Base style in design pixels: copied (see OverlayState::base_style) and scaled every frame by
// dpi * the user's UI scale, so a scale change applies live without rebuilding anything.
static void apply_style(ImGuiStyle& s) {
    ImGui::StyleColorsDark(&s);
    s.Colors[ImGuiCol_WindowBg] = rgba(palette.bg);
    s.Colors[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
    s.Colors[ImGuiCol_PopupBg] = rgba(palette.popup, 0.98f);
    s.Colors[ImGuiCol_Border] = rgba(palette.border);
    s.Colors[ImGuiCol_FrameBg] = rgba(palette.panel);
    s.Colors[ImGuiCol_FrameBgHovered] = rgba(palette.hover);
    s.Colors[ImGuiCol_FrameBgActive] = rgba(palette.selected);
    s.Colors[ImGuiCol_Text] = rgba(palette.fg);
    s.Colors[ImGuiCol_TextDisabled] = rgba(palette.muted);
    s.Colors[ImGuiCol_TextLink] = rgba(palette.accent);
    s.Colors[ImGuiCol_CheckMark] = rgba(palette.accent);
    s.Colors[ImGuiCol_SliderGrab] = rgba(palette.accent);
    s.Colors[ImGuiCol_SliderGrabActive] = rgba(palette.accent);
    s.Colors[ImGuiCol_Button] = rgba(palette.panel);
    s.Colors[ImGuiCol_ButtonHovered] = rgba(palette.hover);
    s.Colors[ImGuiCol_ButtonActive] = rgba(palette.selected);
    s.Colors[ImGuiCol_Header] = rgba(palette.accent, 0.14f);
    s.Colors[ImGuiCol_HeaderHovered] = rgba(palette.accent, 0.20f);
    s.Colors[ImGuiCol_HeaderActive] = rgba(palette.accent, 0.28f);
    s.Colors[ImGuiCol_Separator] = rgba(palette.border);
    s.Colors[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
    s.Colors[ImGuiCol_ScrollbarGrab] = rgba(palette.input);
    s.Colors[ImGuiCol_ScrollbarGrabHovered] = rgba(palette.muted, 0.55f);
    s.Colors[ImGuiCol_ScrollbarGrabActive] = rgba(palette.muted, 0.75f);
    s.Colors[ImGuiCol_PlotLines] = rgba(palette.accent);
    s.Colors[ImGuiCol_PlotHistogram] = rgba(palette.accent);
    s.Colors[ImGuiCol_PlotLinesHovered] = rgba(palette.sub);
    s.Colors[ImGuiCol_PlotHistogramHovered] = rgba(palette.sub);
    s.Colors[ImGuiCol_SeparatorHovered] = rgba(palette.input);
    s.Colors[ImGuiCol_SeparatorActive] = rgba(palette.accent);
    s.Colors[ImGuiCol_TextSelectedBg] = rgba(palette.accent, 0.24f);
    s.Colors[ImGuiCol_InputTextCursor] = rgba(palette.accent);
    s.Colors[ImGuiCol_NavCursor] = rgba(palette.accent);
    s.WindowRounding = 8.0f;
    s.ChildRounding = 6.0f;
    s.FrameRounding = 5.0f;
    s.GrabRounding = 5.0f;
    s.PopupRounding = 6.0f;
    s.ScrollbarRounding = 6.0f;
    s.ScrollbarSize = 10.0f;
    s.GrabMinSize = 12.0f;
    s.WindowBorderSize = 1.0f;
    s.ChildBorderSize = 1.0f;
    s.WindowPadding = {14.0f, 12.0f};
    s.FramePadding = {9.0f, 5.0f};
    s.ItemSpacing = {10.0f, 8.0f};
    s.ItemInnerSpacing = {6.0f, 5.0f};
    s.SeparatorTextBorderSize = 1.0f;
    s.SeparatorTextPadding = {10.0f, 6.0f};
    s.DisabledAlpha = 0.45f;
}

static bool overlay_init(ID3D12CommandQueue* queue, DXGI_FORMAT rtv_format) {
    OverlayState* g = &g_overlay;
    ID3D12Device* device = gpu_device();
    HWND hwnd = window_main();
    if (!device || !hwnd || !queue) {
        LOG_E("overlay", "cannot initialise (device %p, window %p)", (void*)device, (void*)hwnd);
        return false;
    }
    D3D12_DESCRIPTOR_HEAP_DESC heap_desc = {};
    heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heap_desc.NumDescriptors = OVERLAY_SRV_SLOTS;
    heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&g->srv_heap)))) {
        LOG_E("overlay", "cannot create the SRV heap");
        return false;
    }
    g->srv_stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    // The backend's queue for its one-time atlas upload (see the file header): the setup queue,
    // owned by the gpu module (never released by us). Its creation at device init has normally
    // happened long before the first present; the InitOnce inside makes a first call here safe
    // in any case (registration takes the submission lock briefly, which no path holding it
    // ever waits on the presenter lock for). Only when the setup queue is unavailable do we fall
    // back to a dedicated queue of our own, retained for the process life like every other
    // overlay resource.
    g->upload_queue = gpu_setup_queue();
    g->upload_queue_owned = false;
    if (!g->upload_queue) {
        D3D12_COMMAND_QUEUE_DESC queue_desc = {};
        queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        queue_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
        if (FAILED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&g->upload_queue)))) {
            LOG_E("overlay", "cannot create the backend upload queue (no setup queue either)");
            gpu_retire(g->srv_heap);
            g->srv_heap = nullptr;
            return false;
        }
        g->upload_queue_owned = true;
        LOG_W("overlay", "no setup queue; backend atlas upload uses a dedicated queue");
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr; // no imgui.ini in the title's current directory
    io.LogFilename = nullptr;
    io.ConfigInputTrickleEventQueue = false; // bounded ring: drain fully each frame so drags register this frame
    io.Fonts->TexPixelsUseColors = true; // the atlas also holds the colored icon (see file header)
    // No keyboard/gamepad navigation: the title keeps the keyboard; the panel is mouse-only.
    g->dpi = GetDpiForWindow(hwnd);
    {
        wchar_t self[MAX_PATH], dir[MAX_PATH];
        GetModuleFileNameW(nullptr, self, MAX_PATH);
        path_dir_w(dir, MAX_PATH, self);
        g->font_regular = load_font(dir, L"Inter-Regular.ttf", OVERLAY_FONT_PIXELS);
        g->font_semibold = load_font(dir, L"Inter-SemiBold.ttf", OVERLAY_FONT_PIXELS);
    }
    // Reserve the icon's rectangle in the atlas now (packing is immediate in 1.92); its pixels
    // are written in overlay_prepare after the first frame's glyph bake, when positions are final.
    g->icon_rect_id = io.Fonts->AddCustomRect(OVERLAY_ICON_WIDTH, OVERLAY_ICON_HEIGHT);
    if (g->icon_rect_id == ImFontAtlasRectId_Invalid)
        LOG_W("overlay", "icon rect unavailable; no icon is drawn");
    // Achievement card artwork reserves its rectangles here too (bounded, see achievement_ui.cpp):
    // registered before the first frame, filled once after the glyph bake, immutable afterwards.
    achievement_art_init(io.Fonts);
    palette = appearance_palette(appearance_theme_load());
    apply_style(g->base_style);
    ImGui::GetStyle() = g->base_style;
    {
        ImPlotStyle& ps = ImPlot::GetStyle();
        // AddColormap requires at least two colors (upstream assert); the line samples index 0.
        const ImVec4 line[] = {rgba(palette.accent), rgba(palette.sub)};
        ps.Colormap = ImPlot::AddColormap("overlay", line, ARRAY_COUNT(line));
        ps.Colors[ImPlotCol_FrameBg] = rgba(palette.bg);
        ps.Colors[ImPlotCol_PlotBg] = rgba(palette.chrome);
        ps.Colors[ImPlotCol_AxisBg] = rgba(palette.chrome);
        ps.Colors[ImPlotCol_AxisGrid] = rgba(palette.border, 0.6f);
        ps.Colors[ImPlotCol_AxisText] = rgba(palette.muted);
        ps.Colors[ImPlotCol_PlotBorder] = rgba(palette.border);
        ps.PlotPadding = {0.0f, 0.0f};
        ps.PlotBorderSize = 0.0f;
        ps.UseLocalTime = false;
    }
    g->settings = user_settings_current();
    g->delta_time = 1.0f / 60.0f;
    g->saved_at = -100.0;

    ImGui_ImplDX12_InitInfo init_info = {};
    init_info.Device = device;
    init_info.CommandQueue = g->upload_queue; // setup queue (never the title/presenter queue; see header)
    init_info.NumFramesInFlight = presenter_frame_count();
    init_info.RTVFormat = rtv_format;
    init_info.DSVFormat = DXGI_FORMAT_UNKNOWN;
    init_info.SrvDescriptorHeap = g->srv_heap;
    init_info.SrvDescriptorAllocFn = srv_alloc;
    init_info.SrvDescriptorFreeFn = srv_free;
    if (!ImGui_ImplDX12_Init(&init_info)) {
        LOG_E("overlay", "the D3D12 backend refused to initialise");
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
        gpu_retire(g->srv_heap);
        g->srv_heap = nullptr;
        if (g->upload_queue_owned)
            g->upload_queue->Release();
        g->upload_queue = nullptr;
        return false;
    }
    queue->AddRef();
    g->presenter_queue = queue;
    flag_set(&g->initialized, 1);
    LOG_I("overlay", "shown (%s HUD, %s settings; dpi %lu)", window_overlay_key_name(),
          window_settings_key_name(), (unsigned long)g->dpi);
    return true;
}

static void overlay_poll(u64 now_us) {
    OverlayState* g = &g_overlay;
    if (!overlay_poll_due(now_us, g->last_poll_us, OVERLAY_POLL_INTERVAL_US))
        return;
    u64 dt = g->last_poll_us && now_us > g->last_poll_us ? now_us - g->last_poll_us : 0;
    g->last_poll_us = now_us;
    g->refresh_rate = window_refresh_rate();
    if (HWND hwnd = window_main()) {
        if (u32 dpi = GetDpiForWindow(hwnd))
            g->dpi = dpi;
    }
    if (!g->active)
        return;
    g->stream_prev = g->stream_cur;
    dstorage_overlay_stats(&g->stream_cur);
    g->stream_req_rate = overlay_rate_per_second(g->stream_cur.requests, g->stream_prev.requests, dt);
    g->stream_mib_rate = overlay_rate_per_second(g->stream_cur.bytes, g->stream_prev.bytes, dt) / (f32)MiB(1);
    g->p50_ms = overlay_frames_percentile_ms(&g->frames, 50.0f);
    g->p95_ms = overlay_frames_percentile_ms(&g->frames, 95.0f);
    PROCESS_MEMORY_COUNTERS m = {};
    m.cb = sizeof(m);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof(m))) {
        g->ram_private = m.PagefileUsage;
        g->ram_working = m.WorkingSetSize;
        g->ram_peak = m.PeakWorkingSetSize;
    }
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms))
        g->sys_avail = ms.ullAvailPhys;
    g->video_ok = gpu_video_memory(&g->video);
}

static void drain_events() {
    OverlayState* g = &g_overlay;
    OverlayEvent local[OVERLAY_EVENT_RING];
    u32 n = 0;
    AcquireSRWLockExclusive(&g->event_lock);
    while (g->ev_count && n < OVERLAY_EVENT_RING) {
        local[n++] = g->events[g->ev_tail];
        g->ev_tail = (g->ev_tail + 1) % OVERLAY_EVENT_RING;
        g->ev_count--;
    }
    bool overflowed = g->ev_overflow != 0;
    g->ev_overflow = 0;
    ReleaseSRWLockExclusive(&g->event_lock);
    ImGuiIO& io = ImGui::GetIO();
    for (u32 i = 0; i < n; i++) {
        const OverlayEvent& e = local[i];
        switch (e.kind) {
        case OV_EV_POS:
            io.AddMousePosEvent(e.x, e.y);
            break;
        case OV_EV_BUTTON:
            io.AddMouseButtonEvent((int)e.button, e.down);
            break;
        case OV_EV_WHEEL:
            io.AddMouseWheelEvent(e.x, e.y);
            break;
        }
    }
    // Panel closed (or capture lost, below) while a button was down: the matching up may never
    // be queued again (the window procedure stops forwarding), so synthesise all ups here, after
    // any queued downs, rather than leaving ImGui with a stuck button.
    if (g->release_buttons || overflowed) {
        for (int i = 0; i < 5; i++)
            io.AddMouseButtonEvent(i, false);
        g->release_buttons = false;
    }
}

// Writes the icon pixels into the font atlas texture when the custom rect moved or the texture
// was rebuilt. Present thread only, called after NewFrame (atlas built for this frame) and
// before RenderDrawData uploads, so a rewritten rect is always part of that upload; in steady
// state the rect never moves (fixed glyph set, see the file header) and this is one rect query.
static void overlay_icon_write_pixels() {
    OverlayState* g = &g_overlay;
    if (g->icon_rect_id == ImFontAtlasRectId_Invalid)
        return;
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    ImTextureData* tex = atlas->TexData;
    if (!tex || !tex->Pixels || tex->Format != ImTextureFormat_RGBA32)
        return;
    ImFontAtlasRect r;
    if (!atlas->GetCustomRect(g->icon_rect_id, &r))
        return;
    if ((int)r.w != OVERLAY_ICON_WIDTH || (int)r.h != OVERLAY_ICON_HEIGHT)
        return;
    if (g->icon_tex == tex && g->icon_x == (int)r.x && g->icon_y == (int)r.y)
        return;
    for (int y = 0; y < OVERLAY_ICON_HEIGHT; y++)
        memcpy(tex->GetPixelsAt((int)r.x, (int)r.y + y),
               k_overlay_icon_rgba + (size_t)y * OVERLAY_ICON_WIDTH * 4, OVERLAY_ICON_WIDTH * 4);
    g->icon_tex = tex;
    g->icon_x = (int)r.x;
    g->icon_y = (int)r.y;
}

// ---------------------------------------------------------------------------------------------
// Shared UI helpers. Everything here runs inside a frame: sizes are scaled by ui() and text
// colors go through the palette so the HUD and the panel stay one visual language.

static void help_tooltip(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort) &&
        ImGui::BeginTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 22.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

static void push_panel_font(ImFont* font, float design_pixels) {
    ImGui::PushFont(font ? font : ImGui::GetFont(), OVERLAY_FONT_PIXELS * design_pixels / OVERLAY_FONT_BASE_PX);
}

static void section(const char* title) {
    ImGui::Dummy(ImVec2(0, ui(4)));
    push_panel_font(g_overlay.font_semibold, 14.0f);
    ImGui::TextColored(rgba(palette.sub), "%s", title);
    ImGui::PopFont();
    ImGui::Separator();
}

static void page_heading(const char* title) {
    push_panel_font(g_overlay.font_semibold, 23.0f);
    ImGui::TextUnformatted(title);
    ImGui::PopFont();
}

static void note(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, rgba(palette.muted));
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

// Right-aligns `text` on the current row. `y` (>= 0) re-applies a baseline offset, since SameLine
// resets the cursor Y to the line top.
static void same_line_right(const char* text, u32 color, f32 y = -1.0f) {
    ImGui::SameLine();
    f32 avail = ImGui::GetContentRegionAvail().x;
    f32 tw = ImGui::CalcTextSize(text).x;
    if (avail > tw)
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - tw);
    if (y >= 0.0f)
        ImGui::SetCursorPosY(y);
    ImGui::TextColored(rgba(color), "%s", text);
}

static void info_row(const char* label, const char* fmt, ...) {
    char value[128];
    va_list args;
    va_start(args, fmt);
    vsnprintf(value, sizeof(value), fmt, args);
    va_end(args);
    ImGui::TextDisabled("%s", label);
    same_line_right(value, palette.fg);
}

static void status_line(const char* text, u32 color) {
    f32 h = ImGui::GetTextLineHeight();
    ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddCircleFilled(
        ImVec2(p.x + h * 0.35f, p.y + h * 0.52f), h * 0.20f, rgba32(color));
    ImGui::Dummy(ImVec2(h * 0.75f, h));
    ImGui::SameLine(0.0f, 0.0f);
    ImGui::TextColored(rgba(color), "%s", text);
}

static bool row_check(const char* label, const char* help, bool* value) {
    const f32 width = ImGui::GetContentRegionAvail().x, height = ImGui::GetFrameHeight();
    ImVec2 p = ImGui::GetCursorScreenPos();
    bool changed = ImGui::InvisibleButton(label, ImVec2(width, height));
    if (changed)
        *value = !*value;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float x = p.x + width, y = p.y + height * 0.5f;
    if (ImGui::IsItemHovered())
        dl->AddRectFilled(ImVec2(p.x - ui(5), p.y), ImVec2(x + ui(5), p.y + height),
                          rgba32(palette.hover, 0.45f), ui(6));
    dl->AddText(ImVec2(p.x, y - ImGui::GetTextLineHeight() * 0.5f), rgba32(palette.fg), label);
    const ImVec2 lo(x - ui(40), y - ui(11)), hi(x, y + ui(11));
    dl->AddRectFilled(lo, hi, rgba32(*value ? palette.accent : palette.secondary), ui(11));
    if (!*value)
        dl->AddRect(lo, hi, rgba32(palette.input), ui(11));
    dl->AddCircleFilled(ImVec2(x - ui(*value ? 11 : 29), y), ui(7.5f),
                        rgba32(*value ? palette.ink : palette.fg));
    help_tooltip(help);
    return changed;
}

template <size_t N>
static int row_choice(const char* label, const char* help, const char* const (&items)[N], int current,
                      int unavailable = -1) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    help_tooltip(help);
    ImGui::SameLine();
    float avail = ImGui::GetContentRegionAvail().x;
    float width = fminf(ui(196), avail);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + avail - width);
    ImGui::PushID(label);
    ImGui::SetNextItemWidth(width);
    int choice = current;
    if (ImGui::BeginCombo("##choice", items[current])) {
        for (int i = 0; i < (int)N; ++i) {
            ImGui::BeginDisabled(i == unavailable);
            if (ImGui::Selectable(items[i], i == current))
                choice = i;
            if (i == current)
                ImGui::SetItemDefaultFocus();
            ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    } else {
        help_tooltip(help);
    }
    ImGui::PopID();
    return choice;
}

static void row_slider(const char* label, const char* help, float* value, float lo, float hi) {
    ImGui::TextUnformatted(label);
    help_tooltip(help);
    char percent[16];
    snprintf(percent, sizeof(percent), "%.0f%%", *value * 100.0);
    same_line_right(percent, palette.accent);
    ImGui::PushID(label);
    // Preserve native slider input while using a slim visual track.
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(0, ui(2)));
    ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, ui(14));
    ImGui::PushStyleVar(ImGuiStyleVar_GrabRounding, ui(7));
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImVec4(0, 0, 0, 0));
    ImVec2 p = ImGui::GetCursorScreenPos();
    float width = ImGui::GetContentRegionAvail().x, y = p.y + ImGui::GetFrameHeight() * 0.5f;
    float x0 = p.x + ui(9), x1 = p.x + width - ui(9);
    float t = fmaxf(0.0f, fminf(1.0f, (*value - lo) / (hi - lo)));
    auto* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(ImVec2(x0, y - ui(2)), ImVec2(x1, y + ui(2)), rgba32(palette.secondary), ui(2));
    dl->AddRectFilled(ImVec2(x0, y - ui(2)), ImVec2(x0 + (x1 - x0) * t, y + ui(2)), rgba32(palette.accent), ui(2));
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::SliderFloat("##value", value, lo, hi, "", ImGuiSliderFlags_NoInput))
        g_overlay.settings_dirty = true;
    help_tooltip(help);
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(3);
    ImGui::PopID();
}

static void frame_graph(const char* id, f32 height, bool interactive) {
    OverlayState* g = &g_overlay;
    f32 ys[OVERLAY_FRAME_RING - 1];
    u32 n = overlay_frames_intervals_ms(&g->frames, ys, OVERLAY_FRAME_RING - 1);
    if (n < 2) {
        ImGui::TextDisabled("Collecting frame samples...");
        return;
    }
    f32 avg_ms = 0.0f;
    for (u32 i = 0; i < n; i++)
        avg_ms += ys[i];
    avg_ms /= (f32)n;
    f32 ymax = avg_ms * 2.5f;
    if (g->p95_ms * 1.25f > ymax)
        ymax = g->p95_ms * 1.25f;
    if (ymax < 8.0f)
        ymax = 8.0f;
    if (!interactive) {
        if (ImPlot::BeginPlot(id, ImVec2(ImGui::GetContentRegionAvail().x, height),
                              ImPlotFlags_CanvasOnly | ImPlotFlags_NoInputs)) {
            ImPlot::SetupAxis(ImAxis_X1, nullptr, ImPlotAxisFlags_NoDecorations);
            ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_NoDecorations);
            ImPlot::SetupAxesLimits(0, (double)(n - 1), 0, (double)ymax, ImPlotCond_Always);
            ImPlot::PlotLine("ms", ys, (int)n);
            ImPlot::EndPlot();
        }
        return;
    }
    ImPlotFlags flags = ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect |
                        ImPlotFlags_NoMouseText | ImPlotFlags_NoTitle;
    if (ImPlot::BeginPlot(id, ImVec2(-FLT_MIN, height), flags)) {
        ImPlot::SetupAxis(ImAxis_X1, nullptr, ImPlotAxisFlags_NoDecorations);
        ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_Lock);
        ImPlot::SetupAxesLimits(0, (double)(n - 1), 0, (double)ymax, ImPlotCond_Always);
        ImPlot::SetupAxisFormat(ImAxis_Y1, "%.0f ms");
        ImPlot::PlotLine("ms", ys, (int)n);
        ImPlot::EndPlot();
    }
}

// ---------------------------------------------------------------------------------------------
// Performance HUD: a movable card, mouse-transparent unless the panel is
// open. Its layout follows the saved preferences; the panel edits the same record.

static void build_hud() {
    OverlayState* g = &g_overlay;
    UserSettings& set = g->settings;
    f32 fps = overlay_frames_fps(&g->frames, g->frames.last_us, 1000000);
    f32 avg_ms = fps > 0.0f ? 1000.0f / fps : 0.0f;

    // For the expanded HUD only, fit optional rows even on a short handheld display.
    // The published compact HUD uses its exact original metrics, size and layout.
    const f32 original_scale = g->ui_scale;
    const HudGpuMemory gpu_row = hud_gpu_memory(gpu_uma(), g->video.local_budget, g->video.local_dedicated);
    const unsigned memory_detail_rows = 3 + ((g->video_ok && gpu_row.detail_label) ? 1 : 0);
    const unsigned groups = set.hud_frame_details + set.hud_memory_details + set.hud_storage_details;
    const unsigned rows =
        2 * set.hud_frame_details + memory_detail_rows * set.hud_memory_details + 3 * set.hud_storage_details;
    const f32 estimate = ui(190.0f + rows * 24.0f + groups * 12.0f);
    const f32 room = ImGui::GetIO().DisplaySize.y - ui(24.0f);
    const f32 fit = groups && estimate > 0.0f ? fminf(1.0f, fmaxf(0.1f, room / estimate)) : 1.0f;
    if (fit < 1.0f) {
        ImVec2 spacing = ImGui::GetStyle().ItemSpacing;
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(spacing.x * fit, spacing.y * fit));
        ImGui::PushFont(ImGui::GetFont(), ImGui::GetStyle().FontSizeBase * fit);
        g->ui_scale *= fit;
    }
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize |
                             ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
    if (!g->panel)
        flags |= ImGuiWindowFlags_NoInputs;
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, set.opacity);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui(12.0f), ui(10.0f)));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, ui(8.0f));
    // Fixed width (scaled with the font, so FPS digits cannot make the HUD breathe); height is
    // free but capped so a small window or large scale still keeps the HUD on screen.
    const ImGuiIO& io = ImGui::GetIO();
    ImVec2 limit = io.DisplaySize;
    const f32 inset = ui(12.0f);
    if (g->hud_dragging) {
        if (io.MouseDelta.x || io.MouseDelta.y) {
            auto fraction = [inset](f32 pos, f32 travel) {
                return travel > 0 ? fminf(1.0f, fmaxf(0.0f, (pos - inset) / travel)) : 0.0f;
            };
            set.hud_x = fraction(io.MousePos.x - g->hud_grab.x, limit.x - 2 * inset - g->hud_size.x);
            set.hud_y = fraction(io.MousePos.y - g->hud_grab.y, limit.y - 2 * inset - g->hud_size.y);
            g->settings_dirty = true;
        }
        g->hud_dragging = io.MouseDown[0];
    }
    // Matching the pivot to the anchor keeps the entire auto-sized card inside the margins.
    ImGui::SetNextWindowPos({inset + set.hud_x * (limit.x - 2 * inset),
                             inset + set.hud_y * (limit.y - 2 * inset)},
                            ImGuiCond_Always, {set.hud_x, set.hud_y});
    f32 w = ui(288);
    if (w > limit.x - ui(24.0f) && limit.x > ui(24.0f))
        w = limit.x - ui(24.0f);
    f32 max_h = limit.y > ui(24.0f) ? limit.y - ui(24.0f) : limit.y;
    ImGui::SetNextWindowSizeConstraints(ImVec2(w, 0.0f), ImVec2(w, max_h));
    if (ImGui::Begin("##hud", nullptr, flags)) {
        if (g->panel && ImGui::IsWindowHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            ImVec2 pos = ImGui::GetWindowPos();
            g->hud_grab = {io.MousePos.x - pos.x, io.MousePos.y - pos.y};
            g->hud_size = ImGui::GetWindowSize();
            g->hud_dragging = true;
            ImGui::SetWindowFocus();
        }
        ImFontAtlasRect icon_r;
        bool have_icon = g->icon_rect_id != ImFontAtlasRectId_Invalid &&
                         ImGui::GetIO().Fonts->GetCustomRect(g->icon_rect_id, &icon_r);
        f32 line_y = ImGui::GetCursorPosY();
        f32 icon_h = 0.0f;
        if (have_icon) {
            f32 icon_px = ui(22.0f);
            icon_h = icon_px * (f32)OVERLAY_ICON_HEIGHT / (f32)OVERLAY_ICON_WIDTH;
            ImGui::Image(ImGui::GetIO().Fonts->TexRef, ImVec2(icon_px, icon_h), icon_r.uv0, icon_r.uv1);
            ImGui::SameLine(0.0f, ui(8.0f));
        }
        // Align the FPS value and its smaller unit on the same baseline.
        ImFont* big_font = g->font_semibold ? g->font_semibold : g->font_regular;
        f32 big_base = ImGui::GetStyle().FontSizeBase * 1.55f;
        if (big_font)
            ImGui::PushFont(big_font, big_base);
        f32 big_h = ImGui::GetFontSize();
        f32 row_h = icon_h > big_h ? icon_h : big_h;
        f32 big_y = line_y + (row_h - big_h) * 0.5f;
        ImGui::SetCursorPosY(big_y);
        ImGui::TextColored(rgba(palette.accent), "%.1f", (double)fps);
        if (big_font)
            ImGui::PopFont();
        f32 small_y = big_y + big_h - ImGui::GetFontSize();
        char ms[32];
        snprintf(ms, sizeof(ms), "%.2f ms", (double)avg_ms);
        ImGui::SameLine(0.0f, ui(5.0f));
        ImGui::SetCursorPosY(small_y);
        ImGui::TextDisabled("native FPS");
        same_line_right(ms, palette.fg, small_y);

        if (set.graph) {
            ImGui::Spacing();
            frame_graph("##hudgraph", ui(36.0f), false);
        }
        if (set.hud_frame_details) {
            ImGui::Separator();
            if (g->p50_ms > 0.0f)
                info_row("Median / P95", "%.2f / %.2f ms", (double)g->p50_ms, (double)g->p95_ms);
            else
                info_row("Median / P95", "--");
            info_row("Native presents", "%llu", g->frames.total);
        }
        if (set.memory) {
            info_row("Private memory", "%.0f MiB", (double)g->ram_private / MiB(1));
            if (g->video_ok)
                info_row(gpu_row.label, "%.0f / %.0f MiB", (double)g->video.local_usage / MiB(1),
                         (double)gpu_row.ceiling / MiB(1));
        }
        if (set.hud_memory_details) {
            ImGui::Separator();
            info_row("Working set", "%.0f MiB", (double)g->ram_working / MiB(1));
            info_row("Peak working set", "%.0f MiB", (double)g->ram_peak / MiB(1));
            info_row("System available", "%.0f MiB", (double)g->sys_avail / MiB(1));
            if (g->video_ok && gpu_row.detail_label)
                info_row(gpu_row.detail_label, "%.0f MiB", (double)gpu_row.detail / MiB(1));
        }
        if (set.streaming) {
            ImGui::TextDisabled("stream");
            ImGui::SameLine(0.0f, ui(5.0f));
            ImGui::Text("%.0f req/s", (double)g->stream_req_rate);
            ImGui::SameLine(0.0f, ui(4.0f));
            ImGui::TextDisabled("·");
            ImGui::SameLine(0.0f, ui(4.0f));
            ImGui::Text("%.1f MiB/s", (double)g->stream_mib_rate);
        }
        if (set.hud_storage_details) {
            ImGui::Separator();
            info_row("Storage requests", "%llu", g->stream_cur.requests);
            info_row("Zlib / BCPack", "%llu / %llu", g->stream_cur.zlib, g->stream_cur.bcpack);
            info_row("Tiled pages", "%llu", g->stream_cur.pages);
        }
    }
    ImGui::End();
    ImGui::PopStyleVar(3);
    if (fit < 1.0f) {
        ImGui::PopFont();
        ImGui::PopStyleVar();
        g->ui_scale = original_scale;
    }
}

// ---------------------------------------------------------------------------------------------
// Settings panel: sidebar of categories, a scrollable page per category and a footer that
// reports the save state.

enum PanelCategory { Graphics, Display, Hud, Compatibility, Diagnostics, Achievements, CategoryCount };
static const char* const k_categories[] = {
    "Graphics", "Display", "HUD & UI", "Compatibility", "Diagnostics",
};
static_assert(ARRAY_COUNT(k_categories) == Achievements);

// Showing the performance HUD starts telemetry from empty: no interval may span the hidden
// period, and the first poll is immediate. Present thread only (the sole writer of these fields).
static void hud_show() {
    OverlayState* g = &g_overlay;
    overlay_frames_init(&g->frames);
    g->last_draw_us = 0;
    g->last_poll_us = 0;
    g->delta_time = 1.0f / 60.0f;
    flag_set(&g->active, 1);
}
static void hud_hide() {
    g_overlay.hud_dragging = false;
    flag_set(&g_overlay.active, 0);
}
static void save_edits() {
    OverlayState* g = &g_overlay;
    if (!g->settings_dirty)
        return;
    g->settings_dirty = false;
    g->save_failed = !user_settings_save_edits(g->settings);
    if (g->save_failed)
        LOG_W("overlay", "could not save settings");
    else
        g->saved_at = ImGui::GetTime();
}

static void panel_close() {
    OverlayState* g = &g_overlay;
    g->hud_dragging = false;
    save_edits();
    flag_set(&g->panel, 0);
    g->release_buttons = true;
}

static void select_page(int page) {
    if (page < Achievements)
        g_overlay.settings_category = page;
    g_overlay.category = page;
}

static void nav_item(const char* label, int index, float width, float height) {
    ImGui::PushID(index);
    ImVec2 p = ImGui::GetCursorScreenPos();
    if (ImGui::InvisibleButton(label, ImVec2(width, height)))
        select_page(index);
    bool hovered = ImGui::IsItemHovered(), selected = g_overlay.category == index;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (selected || hovered)
        dl->AddRectFilled(p, ImVec2(p.x + width, p.y + height),
                          rgba32(selected ? palette.selected : palette.secondary), ui(6));
    if (selected)
        dl->AddRectFilled(ImVec2(p.x, p.y + ui(7)), ImVec2(p.x + ui(3), p.y + height - ui(7)),
                          rgba32(palette.accent), ui(1.5f));
    dl->AddText(ImVec2(p.x + ui(12), p.y + (height - ImGui::GetTextLineHeight()) * 0.5f),
                rgba32(selected ? palette.accent : hovered ? palette.fg : palette.sub), label);
    ImGui::PopID();
}

static void top_tab(const char* label, int page, bool selected, float height) {
    ImVec2 p = ImGui::GetCursorScreenPos();
    const float width = ImGui::CalcTextSize(label).x + ui(24);
    if (ImGui::InvisibleButton(label, ImVec2(width, height)))
        select_page(page);
    auto* dl = ImGui::GetWindowDrawList();
    dl->AddText(ImVec2(p.x + ui(12), p.y + (height - ImGui::GetTextLineHeight()) / 2),
                rgba32(selected ? palette.accent : ImGui::IsItemHovered() ? palette.fg : palette.muted), label);
    if (selected)
        dl->AddRectFilled(ImVec2(p.x + ui(10), p.y + height - ui(3)),
                          ImVec2(p.x + width - ui(10), p.y + height), rgba32(palette.accent), ui(1.5f));
}

static void build_page(int category) {
    OverlayState& g = g_overlay;
    UserSettings& set = g.settings;
    const GpuOptions& options = gpu_options();
    switch (category) {
    case Graphics: {
        page_heading("Graphics");
        const bool ready = streamline_dlss_ready();
        bool dlss = ready && streamline_dlss_enabled();
        static const char* const providers[] = {"AMD FSR", "NVIDIA DLSS"};
        static const char* const modes[] = {"Automatic", "Quality", "Balanced", "Performance", "Ultra Performance"};
        section("Super resolution");
        static_assert(ARRAY_COUNT(modes) == (int)UpscaleMode::UltraPerformance + 1);
        int provider = row_choice("Upscaler", "Select the reconstruction method for compatible game frames.",
                                  providers, dlss, ready ? -1 : 1);
        if (provider != dlss) {
            set.dlss = dlss = provider != 0;
            streamline_set_dlss_enabled(dlss);
            g.settings_dirty = true;
        }
        UpscaleMode& mode = dlss ? set.dlss_mode : set.fsr_mode;
        bool override_active = render_scale_override_active();
        int choice = row_choice("Upscaling mode",
                                override_active
                                    ? "Change the internal 3D resolution next launch from the active compatibility profile. Automatic keeps the title's default."
                                : dlss ? "Prefer this DLSS mode when it accepts the game's render size. Automatic prefers Quality."
                                     : "Request this render ratio when the game asks FSR for its render size. Automatic uses the game's choice.",
                                modes, (int)mode);
        if (choice != (int)mode) {
            mode = (UpscaleMode)choice;
            if (dlss)
                streamline_set_dlss_mode(mode);
            g.settings_dirty = true;
        }
        if (override_active) {
            info_row("Internal render scale", "%.3f", render_scale_override_scale());
            note("Restart the game to change its internal 3D resolution.");
            if (mode != render_scale_override_mode())
                note("Saved mode differs from the active launch mode until restart.");
        }
        if (dlss) {
            UpscaleMode last = streamline_last_dlss_mode();
            if (last != UpscaleMode::Automatic)
                info_row("Last DLSS evaluation", "%s", modes[(int)last]);
            note("Unsupported DLSS frames fall back to FSR.");
        } else {
            if (!override_active) {
                status_line(ffx_quality_queried() ? "Game requested an FSR render ratio" : "No FSR size request yet",
                            palette.muted);
                note("Applies next launch if the game requests an FSR render ratio.");
            }
            if (!ready) {
                const char* why = options.warp ? "DLSS can't run on WARP; launch without --gpu-warp"
                                               : streamline_dlss_unavailable_reason();
                ImGui::PushStyleColor(ImGuiCol_Text, rgba(k_warning));
                ImGui::TextWrapped("%s", why);
                ImGui::PopStyleColor();
            }
        }
        section("Pipeline preparation");
        bool warm = !set.no_warm_pipelines;
        if (row_check("Prepare pipelines before launch",
                      "Use recorded pipelines during startup to reduce first-use delays in game.", &warm)) {
            set.no_warm_pipelines = !warm;
            g.settings_dirty = true;
        }
        note("Applies next launch; preloading trades startup time for fewer first-use stalls.");
        break;
    }
    case Display: {
        page_heading("Display");
        section("Presentation");
        static const char* const windows[] = {"Windowed", "Borderless fullscreen"};
        bool fullscreen = window_is_fullscreen();
        if (row_choice("Window mode", "Borderless fills the current monitor.", windows, fullscreen) != fullscreen) {
            set.fullscreen = !fullscreen;
            window_set_fullscreen(set.fullscreen);
            g.settings_dirty = true;
        }
        static const char* const sizes[] = {"Match window", "1280 × 720", "1600 × 900", "1920 × 1080",
                                            "2560 × 1440", "3840 × 2160"};
        static_assert(ARRAY_COUNT(sizes) == ARRAY_COUNT(output_heights));
        int current = 0;
        for (int i = 1; i < (int)ARRAY_COUNT(sizes); ++i)
            if (set.output_height == output_heights[i])
                current = i;
        int size = row_choice("Output resolution",
                              "Fit the presentation buffer inside this size, preserving the window aspect ratio. "
                              "This scales the final image, not the game's internal resolution.", sizes, current);
        if (size != current) {
            set.output_height = output_heights[size];
            presenter_set_output_height(set.output_height);
            g.settings_dirty = true;
        }
        if (row_check("VSync", presenter_tearing_supported()
                                   ? "Wait for vertical refresh. Off permits tearing without changing the game's frame limit."
                                   : "Wait for vertical refresh. This display path does not support tearing.", &set.vsync)) {
            presenter_set_vsync(set.vsync);
            g.settings_dirty = true;
        }
        ImGuiIO& io = ImGui::GetIO();
        info_row("Active output", "%.0f × %.0f", io.DisplaySize.x * io.DisplayFramebufferScale.x,
                 io.DisplaySize.y * io.DisplayFramebufferScale.y);
        info_row("Monitor refresh", "%u Hz", g.refresh_rate);
        break;
    }
    case Hud: {
        page_heading("HUD & interface");
        section("Floating HUD");
        bool visible = g.active != 0;
        if (row_check("Show HUD", "Toggle for this session. Set startup visibility in the launcher.", &visible))
            visible ? hud_show() : hud_hide();
        g.settings_dirty |= row_check("Frame time graph", "Show intervals between native presents.", &set.graph);
        g.settings_dirty |= row_check("Memory usage",
                                      "Show private bytes and GPU memory. Discrete GPUs show VRAM against the OS "
                                      "budget; unified GPUs show usage against dedicated memory.",
                                      &set.memory);
        g.settings_dirty |= row_check("Streaming", "Show DirectStorage requests and throughput.", &set.streaming);
        section("Additional metrics");
        g.settings_dirty |= row_check("Frame time details", "Add median, 95th percentile and total native presents.",
                                      &set.hud_frame_details);
        g.settings_dirty |= row_check("Memory details",
                                      "Add working set, peak working set, available system RAM, and on unified "
                                      "GPUs the GPU figure the main row does not show.",
                                      &set.hud_memory_details);
        g.settings_dirty |= row_check("Storage details", "Add cumulative requests, Zlib, BCPack and tiled pages.",
                                      &set.hud_storage_details);
        section("Appearance");
        row_slider("HUD opacity", "Change HUD transparency without dimming the menu.", &set.opacity, 0.35f, 1.0f);
        row_slider("Interface scale", "Scale the menu and HUD relative to Windows display scaling.", &set.scale, 0.8f, 1.6f);
        if (set.hud_x || set.hud_y) {
            if (ImGui::Button("Reset HUD position")) {
                set.hud_x = set.hud_y = 0.0f;
                g.settings_dirty = true;
            }
        }
        note("Drag the HUD while this menu is open to move it.");
        break;
    }
    case Compatibility:
        page_heading("Compatibility");
        section("GPU synchronization");
        g.settings_dirty |= row_check("Serialize GPU submissions",
                                      "Wait for each submission to finish before continuing. This can be very slow.",
                                      &set.gpu_serialize);
        note("Use only to investigate timing issues. Applies next launch.");
        section("Current session");
        info_row("Renderer", "%s", options.warp ? "WARP" : "Hardware");
        info_row("Submission mode", "%s", options.serialize ? "Serialized" : "Normal");
        break;
    case Achievements:
        achievement_page(g.font_semibold);
        break;
    case Diagnostics:
        page_heading("Diagnostics");
        section("Next launch");
        g.settings_dirty |= row_check("D3D12 debug layer", "Validate graphics API calls. Also enables DRED.",
                                      &set.gpu_debug);
        g.settings_dirty |= row_check("Device removal reports", "Collect DRED breadcrumbs and GPU page faults.",
                                      &set.gpu_dred);
        g.settings_dirty |= row_check("Log frame statistics", "Log present rates and frame intervals each second.",
                                      &set.frame_stats);
        note("Debugging can slow rendering. Explicit launch flags take precedence.");
        section("Current session");
        info_row("Debug layer requested", "%s", options.debug_layer ? "On" : "Off");
        info_row("DRED requested", "%s", options.dred || options.debug_layer ? "On" : "Off");
        info_row("Frame logging", "%s", options.frame_stats ? "On" : "Off");
        break;
    }
}

static void build_panel(OverlayBackdrop& backdrop) {
    OverlayState* g = &g_overlay;
    ImGuiIO& io = ImGui::GetIO();
    const f32 pad = ui(16.0f), header_h = ui(54), footer_h = ui(34), margin = ui(20);
    const f32 desired_heights[] = {432, 356, 582, 350, 432, 582};
    static_assert(ARRAY_COUNT(desired_heights) == CategoryCount);
    const f32 max_h = fminf(ui(582), io.DisplaySize.y - 2 * margin);
    const f32 w = fminf(ui(620), io.DisplaySize.x - 2 * margin);
    const f32 h = fminf(ui(desired_heights[g->category]), max_h);
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - w - margin, (io.DisplaySize.y - max_h) * 0.5f),
                            ImGuiCond_Always);
    // Keep an overlapping HUD from showing through on narrow displays.
    const bool compact = io.DisplaySize.x < w + ui(288 + 32);
    ImGui::SetNextWindowBgAlpha(compact ? 1.0f : 0.93f);
    ImGui::SetNextWindowSize(ImVec2(w, h), ImGuiCond_Always);
    push_panel_font(g->font_regular, 16.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, ui(12.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, ui(7));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ui(10), ui(7)));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui(10), ui(7)));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin("##settings", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar |
                     ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoNav);
    ImGui::PopStyleVar();
    ImVec2 wp = ImGui::GetWindowPos();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 scale = io.DisplayFramebufferScale, size = ImGui::GetWindowSize();
    backdrop = {ui(10) * scale.x, wp.x * scale.x, wp.y * scale.y,
                (wp.x + size.x) * scale.x, (wp.y + size.y) * scale.y};
    dl->AddRectFilled(wp, ImVec2(wp.x + w, wp.y + header_h), rgba32(palette.chrome, 0.78f), ui(12),
                      ImDrawFlags_RoundCornersTop);
    dl->AddLine(ImVec2(wp.x, wp.y + header_h), ImVec2(wp.x + w, wp.y + header_h), rgba32(palette.border));

    f32 tx = wp.x + pad;
    ImFontAtlasRect ir;
    if (g->icon_rect_id != ImFontAtlasRectId_Invalid && io.Fonts->GetCustomRect(g->icon_rect_id, &ir)) {
        const f32 ip = ui(28), ih = ip * (f32)OVERLAY_ICON_HEIGHT / (f32)OVERLAY_ICON_WIDTH;
        ImGui::SetCursorScreenPos(ImVec2(tx, wp.y + (header_h - ih) * 0.5f));
        ImGui::Image(io.Fonts->TexRef, ImVec2(ip, ih), ir.uv0, ir.uv1);
        tx += ip + ui(8);
    }
    ImGui::SetCursorScreenPos(ImVec2(tx, wp.y));
    push_panel_font(g->font_semibold, 16.0f);
    top_tab("Settings", g->settings_category, g->category < Achievements, header_h);
    ImGui::SameLine(0, ui(2));
    top_tab("Achievements", Achievements, g->category == Achievements, header_h);
    ImGui::PopFont();
    const f32 close_w = ui(30);
    ImGui::SetCursorScreenPos(ImVec2(wp.x + w - pad - close_w, wp.y + (header_h - close_w) * 0.5f));
    bool close = ImGui::InvisibleButton("Close overlay", ImVec2(close_w, close_w));
    ImVec2 cp = ImGui::GetItemRectMin();
    bool hovered = ImGui::IsItemHovered();
    if (hovered)
        dl->AddRectFilled(cp, ImGui::GetItemRectMax(), rgba32(palette.hover), ui(6));
    const float xc = cp.x + close_w * 0.5f, yc = cp.y + close_w * 0.5f, r = ui(6);
    const ImU32 ink = rgba32(hovered ? palette.fg : palette.muted);
    dl->AddLine(ImVec2(xc - r, yc - r), ImVec2(xc + r, yc + r), ink, ui(1.6f));
    dl->AddLine(ImVec2(xc + r, yc - r), ImVec2(xc - r, yc + r), ink, ui(1.6f));
    char close_hint[64];
    snprintf(close_hint, sizeof(close_hint), "Close overlay (%s)", window_settings_key_name());
    help_tooltip(close_hint);

    const f32 body_y = wp.y + header_h, body_h = fmaxf(ui(40), h - header_h - footer_h);
    const bool in_settings = g->category < Achievements;
    const f32 sw = in_settings ? ui(140) : 0.0f;
    if (in_settings) {
        dl->AddRectFilled(ImVec2(wp.x, body_y), ImVec2(wp.x + sw, body_y + body_h), rgba32(palette.chrome, 0.58f));
        dl->AddLine(ImVec2(wp.x + sw, body_y), ImVec2(wp.x + sw, body_y + body_h), rgba32(palette.border));
        ImGui::SetCursorScreenPos(ImVec2(wp.x + ui(8), body_y + ui(10)));
        ImGui::BeginChild("##categories", ImVec2(sw - ui(16), body_h - ui(16)));
        for (int i = 0; i < (int)ARRAY_COUNT(k_categories); ++i)
            nav_item(k_categories[i], i, ImGui::GetContentRegionAvail().x, ui(36));
        ImGui::EndChild();
    }
    ImGui::SetCursorScreenPos(ImVec2(wp.x + sw + pad, body_y + ui(12)));
    ImGui::BeginChild("##page", ImVec2(w - sw - pad * 2, body_h - ui(18)));
    if (g->category != g->last_category) {
        ImGui::SetScrollY(0.0f);
        g->last_category = g->category;
    }
    build_page(g->category);
    ImGui::EndChild();

    const f32 fy = wp.y + h - footer_h;
    dl->AddRectFilled(ImVec2(wp.x, fy), ImVec2(wp.x + w, fy + footer_h), rgba32(palette.chrome, 0.78f),
                      ui(12), ImDrawFlags_RoundCornersBottom);
    dl->AddLine(ImVec2(wp.x, fy), ImVec2(wp.x + w, fy), rgba32(palette.border));
    ImGui::SetCursorScreenPos(ImVec2(wp.x + pad, fy + (footer_h - ImGui::GetTextLineHeight()) * 0.5f));
    if (g->save_failed)
        status_line("Could not save", k_error);
    else if (g->settings_dirty)
        status_line("Unsaved changes", palette.muted);
    else if (ImGui::GetTime() - g->saved_at < 2.0)
        status_line("Saved", k_success);
    else if (in_settings)
        status_line("Autosave", palette.muted);
    else
        ImGui::TextDisabled("Local achievements");
    ImGui::End();
    ImGui::PopStyleVar(5);
    ImGui::PopFont();
    if (close)
        panel_close();
    else if (!g->hud_dragging && !ImGui::IsAnyItemActive())
        save_edits();
}

// The system keyboard's box (hle/xgameruntime/text_entry.h), which the window thread types into.
static void build_text_entry() {
    const TextEntry* e = text_entry_lock();
    if (e) {
        ImGuiIO& io = ImGui::GetIO();
        f32 w = fminf(ui(520.0f), io.DisplaySize.x * 0.9f);
        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f), ImGuiCond_Always,
                                ImVec2(0.5f, 0.5f));
        ImGui::SetNextWindowSize(ImVec2(w, 0));
        ImGui::SetNextWindowBgAlpha(0.95f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, ui(10.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(ui(18.0f), ui(16.0f)));
        ImGui::Begin("##text-entry", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoSavedSettings);
        ImGui::PushTextWrapPos(0.0f);
        if (!e->title.empty()) {
            ImGui::PushFont(g_overlay.font_semibold, 0.0f);
            ImGui::TextUnformatted(e->title.c_str());
            ImGui::PopFont();
        }
        if (!e->description.empty())
            ImGui::TextColored(rgba(palette.muted), "%s", e->description.c_str());
        ImGui::Separator();
        std::string shown = e->password ? std::string(e->length, '*') : e->text;
        shown += fmod(ImGui::GetTime(), 1.0) < 0.5 ? "|" : " ";
        ImGui::TextUnformatted(shown.c_str());
        ImGui::Separator();
        ImGui::TextDisabled("Enter: OK    Esc: Cancel");
        ImGui::PopTextWrapPos();
        ImGui::End();
        ImGui::PopStyleVar(2);
    }
    text_entry_unlock();
}

static void draw_shader_notice() {
    const unsigned anchor = (unsigned)g_overlay.settings.shader_notice_position;
    const ImVec2 screen = ImGui::GetIO().DisplaySize;
    ImGui::PushFont(g_overlay.font_semibold, 0.0f);
    const u32 active = g_overlay.shader_notice.active;
    char label[40] = "Recent shader activity";
    if (active)
        snprintf(label, sizeof(label), "Compiling shaders (%u)", active);
    const ImVec2 text = ImGui::CalcTextSize(label);
    const float h = text.y + ui(16), w = text.x + ui(50), margin = ui(16);
    const float x = anchor % 3 == 1 ? margin : anchor % 3 == 2 ? screen.x - w - margin : (screen.x - w) * .5f;
    const float y = anchor >= 3 ? margin : screen.y - h - margin;
    const ImVec2 lo(roundf(x), roundf(y)), hi(lo.x + w, lo.y + h);
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    dl->AddRectFilled(lo, hi, rgba32(palette.bg, .96f), h * .5f);
    dl->AddRect(lo, hi, rgba32(palette.border), h * .5f);
    const ImVec2 center(lo.x + ui(19), lo.y + h * .5f);
    if (active) {
        const float angle = (float)fmod(ImGui::GetTime() * 5.0, 6.283185);
        dl->AddCircle(center, ui(6), rgba32(palette.secondary), 24, ui(2));
        dl->PathArcTo(center, ui(6), angle, angle + 4.2f, 16);
        dl->PathStroke(rgba32(palette.accent), ui(2));
    } else {
        dl->AddCircleFilled(center, ui(4), rgba32(palette.accent));
    }
    dl->AddText(ImVec2(lo.x + ui(34), lo.y + ui(8)), rgba32(palette.fg), label);
    ImGui::PopFont();
}

static void build_ui(OverlayBackdrop& backdrop) {
    OverlayState* g = &g_overlay;
    if (g->active)
        build_hud();
    if (g->show_shader_notice)
        draw_shader_notice();
    if (g->panel)
        build_panel(backdrop);
    if (achievement_toast_active())
        achievement_toast(g->font_semibold);
    if (text_entry_open())
        build_text_entry();
}

bool overlay_active() {
    OverlayState& g = g_overlay;
    if (g.failed)
        return false;
    const u32 active = shader_activity.active.load(std::memory_order_acquire);
    const u32 completed = shader_activity.completed.load(std::memory_order_relaxed);
    g.show_shader_notice = g.shader_notice.update(active, completed, GetTickCount64());
    return g.show_shader_notice || g.active || g.panel || achievement_toast_active() || text_entry_open();
}

void overlay_presented(u64 now_us) {
    if (g_overlay.active)
        overlay_frames_record(&g_overlay.frames, now_us);
}

bool overlay_panel_open() {
    return g_overlay.panel != 0 && g_overlay.initialized != 0 && g_overlay.failed == 0;
}

void overlay_poll_toggles() {
    OverlayState* g = &g_overlay;
    if (!g->env_checked) {
        g->env_checked = 1;
        const char* env = getenv("SLUDGE_OVERLAY");
        if (env && env[0] && env[0] != '0') {
            hud_show();
            LOG_I("overlay", "SLUDGE_OVERLAY enabled");
        }
    }
    // Each hotkey toggles its own surface only: hiding the HUD never closes the panel and
    // closing the panel never hides the HUD.
    if (window_take_overlay_toggle()) {
        if (g->active) {
            hud_hide();
            LOG_I("overlay", "HUD hidden");
        } else {
            hud_show();
            LOG_I("overlay", "HUD shown");
        }
    }
    if (achievements_take_open()) {
        g->category = Achievements;
        flag_set(&g->panel, 1);
    }
    if (window_take_overlay_panel_toggle()) {
        if (g->panel) {
            panel_close();
            LOG_I("overlay", "settings closed");
        } else {
            flag_set(&g->panel, 1);
            LOG_I("overlay", "settings open");
        }
    }
}

// The backend writes colors as they are, so an HDR10 target gets them converted (as present.hlsl
// converts SDR planes).
static ImU32 color_to_hdr10(ImU32 color) {
    f32 c[3];
    for (u32 i = 0; i < 3; i++) {
        f32 v = (f32)((color >> (8 * i)) & 0xff) / 255.0f;
        c[i] = v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
    }
    static const f32 k_bt709_to_bt2020[3][3] = {{0.6274040f, 0.3292820f, 0.0433136f},
                                                {0.0690970f, 0.9195400f, 0.0113612f},
                                                {0.0163916f, 0.0880132f, 0.8955950f}};
    ImU32 out = color & 0xff000000u;
    for (u32 i = 0; i < 3; i++) {
        const f32* m = k_bt709_to_bt2020[i];
        f32 y = (m[0] * c[0] + m[1] * c[1] + m[2] * c[2]) * PRESENT_SDR_WHITE_NITS / 10000.0f;
        y = powf(y, 0.1593017578f);
        y = powf((0.8359375f + 18.8515625f * y) / (1.0f + 18.6875f * y), 78.84375f);
        out |= (ImU32)(y * 255.0f + 0.5f) << (8 * i);
    }
    return out;
}

static void draw_data_to_hdr10(ImDrawData* data) {
    ImU32 from = 0, to = color_to_hdr10(0); // runs of vertices share a color
    for (ImDrawList* list : data->CmdLists)
        for (ImDrawVert& v : list->VtxBuffer) {
            if (v.col != from) {
                from = v.col;
                to = color_to_hdr10(from);
            }
            v.col = to;
        }
}

bool overlay_prepare(ID3D12CommandQueue* queue, DXGI_FORMAT rtv_format, bool hdr, u32 width, u32 height,
                     u64 now_us, OverlayBackdrop& backdrop) {
    OverlayState* g = &g_overlay;
    if (g->failed)
        return false;
    if (!g->initialized) {
        if (!overlay_init(queue, rtv_format)) {
            flag_set(&g->failed, 1);
            flag_set(&g->active, 0);
            return false;
        }
    }
    // Single-queue ring (see the file header): a present executing on another queue draws no
    // overlay this frame. Checked before any ImGui frame call, so the ring does not advance.
    if (queue != g->presenter_queue) {
        LOG_W_ONCE("overlay", "present on a second queue; overlay draw skipped for it");
        return false;
    }
    // ImGui time advances for either surface. Only completed presents feed the HUD.
    if (g->last_draw_us && now_us > g->last_draw_us) {
        f32 dt = (f32)(now_us - g->last_draw_us) / 1000000.0f;
        g->delta_time = dt < 0.001f ? 0.001f : dt > 0.25f ? 0.25f : dt;
    }
    g->last_draw_us = now_us;
    overlay_poll(now_us);
    if (g->panel || g->release_buttons)
        drain_events();
    if (g->panel) {
        // Release-outside: without capture, an up outside the window is never delivered.
        // While the panel (interactive mode) is open, reconcile ImGui's tracked buttons
        // against the physical state each frame; this is present-thread and lock-free.
        static const int k_vk[5] = {VK_LBUTTON, VK_RBUTTON, VK_MBUTTON, 0x05, 0x06}; // X1, X2
        ImGuiIO& mio = ImGui::GetIO();
        for (int i = 0; i < 5; i++)
            if (mio.MouseDown[i] && !(GetAsyncKeyState(k_vk[i]) & 0x8000))
                mio.AddMouseButtonEvent(i, false);
    }

    ImGuiIO& io = ImGui::GetIO();
    // Keep input, font sizes and layout in client pixels even when DXGI stretches the output.
    u32 cw, ch;
    window_client_size(&cw, &ch);
    if (!cw || !ch) {
        cw = width;
        ch = height;
    }
    io.DisplaySize = {(f32)cw, (f32)ch};
    io.DisplayFramebufferScale = {(f32)width / cw, (f32)height / ch};
    io.DeltaTime = g->delta_time;
    // Scale metrics from their original values, never from a previous rounded size.
    f32 dpi_scale = g->dpi ? (f32)g->dpi / 96.0f : 1.0f;
    // Keep both columns usable even in a small window at high Windows DPI.
    f32 scale = fminf(dpi_scale * g->settings.scale, fminf(cw / 580.0f, ch / 280.0f));
    // Moving the slider under the pointer during a scale drag changes the value again.
    if (g->ui_scale != scale && (!g->settings_dirty || !g->ui_scale)) {
        g->ui_scale = scale;
        ImGuiStyle& style = ImGui::GetStyle();
        style = g->base_style;
        style.ScaleAllSizes(g->ui_scale);
        style.FontScaleMain = OVERLAY_FONT_BASE_PX * g->ui_scale / OVERLAY_FONT_PIXELS;
    }
    // The prebuilt atlas uploads during the first RenderDrawData, on the isolated upload queue
    // (see the file header); steady-state draws add no submission of their own.
    ImGui_ImplDX12_NewFrame();
    ImGui::NewFrame();
    if (!g->prewarmed) {
        // Prebake the fixed glyph set (printable ASCII + Latin-1 supplement) into the atlas on
        // this first frame, in every font we push: afterwards no glyph can be missing, so the
        // atlas texture is created by the one-time upload below and never updated again. (The
        // legacy io.Fonts->Build() preload is an assert with texture backends - do not use it.)
        g->prewarmed = true;
        // Text measurement can load only the advance. Bake the pixels explicitly, then prevent
        // title-provided achievement text outside the atlas from triggering cross-queue uploads.
        for (ImFont* font : io.Fonts->Fonts) {
            ImFontBaked* baked = font->GetFontBaked(OVERLAY_FONT_PIXELS);
            for (int c = 0x20; c <= 0xff; ++c)
                if (c < 0x7f || c >= 0xa0)
                    baked->FindGlyph((ImWchar)c);
            font->Flags |= ImFontFlags_LockBakedSizes | ImFontFlags_NoLoadGlyphs;
        }
        achievement_art_ready();
    }
    overlay_icon_write_pixels();
    build_ui(backdrop);
    ImGui::Render();
    if (hdr)
        draw_data_to_hdr10(ImGui::GetDrawData());
    return true;
}

void overlay_draw(ID3D12GraphicsCommandList* list) {
    OverlayState* g = &g_overlay;
    // The presenter bound its own SRV heap for the title planes; the backend draws text from ours.
    // Nothing draws after this on the list except barriers (and an optional capture copy, which
    // needs no heap), so no state restore is owed.
    list->SetDescriptorHeaps(1, &g->srv_heap);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), list);
}

static bool push_event(const OverlayEvent& e) {
    OverlayState* g = &g_overlay;
    AcquireSRWLockExclusive(&g->event_lock);
    if (g->ev_count >= OVERLAY_EVENT_RING) {
        // Overflow: drop the whole stale queue rather than any single transition (a dropped
        // up would latch a button down in ImGui). The drain synthesises button-ups when it
        // sees ev_overflow, so a reset can never leave a button stuck either.
        g->ev_dropped++;
        g->ev_overflow = 1;
        g->ev_head = g->ev_tail = 0;
        g->ev_count = 0;
    }
    g->events[g->ev_head] = e;
    g->ev_head = (g->ev_head + 1) % OVERLAY_EVENT_RING;
    g->ev_count++;
    ReleaseSRWLockExclusive(&g->event_lock);
    return true;
}

bool overlay_window_message(HWND, UINT msg, WPARAM wp, LPARAM lp) {
    if (!overlay_panel_open())
        return false;
    OverlayEvent e = {};
    switch (msg) {
    case WM_MOUSEMOVE:
        e.kind = OV_EV_POS;
        e.x = (f32)(s16)LOWORD(lp);
        e.y = (f32)(s16)HIWORD(lp);
        return push_event(e);
    case WM_LBUTTONDOWN:
    case WM_LBUTTONDBLCLK:
        e.kind = OV_EV_BUTTON;
        e.button = 0;
        e.down = true;
        return push_event(e);
    case WM_LBUTTONUP:
        e.kind = OV_EV_BUTTON;
        e.button = 0;
        return push_event(e);
    case WM_RBUTTONDOWN:
        e.kind = OV_EV_BUTTON;
        e.button = 1;
        e.down = true;
        return push_event(e);
    case WM_RBUTTONUP:
        e.kind = OV_EV_BUTTON;
        e.button = 1;
        return push_event(e);
    case WM_MBUTTONDOWN:
        e.kind = OV_EV_BUTTON;
        e.button = 2;
        e.down = true;
        return push_event(e);
    case WM_MBUTTONUP:
        e.kind = OV_EV_BUTTON;
        e.button = 2;
        return push_event(e);
    case WM_XBUTTONDOWN:
    case WM_XBUTTONUP:
        e.kind = OV_EV_BUTTON;
        e.button = HIWORD(wp) == 1 ? 3 : 4;
        e.down = msg == WM_XBUTTONDOWN;
        return push_event(e);
    case WM_MOUSEWHEEL:
        e.kind = OV_EV_WHEEL;
        e.y = (f32)(s16)HIWORD(wp) / (f32)WHEEL_DELTA;
        return push_event(e);
    case WM_MOUSEHWHEEL:
        e.kind = OV_EV_WHEEL;
        e.x = (f32)(s16)HIWORD(wp) / (f32)WHEEL_DELTA;
        return push_event(e);
    case WM_CAPTURECHANGED:
        // Capture went away (title or OS): queue a button-up for every button (the push
        // path evicts stale events rather than dropping these), so none can stick down.
        for (u32 i = 0; i < 5; i++) {
            OverlayEvent up = {};
            up.kind = OV_EV_BUTTON;
            up.button = i;
            push_event(up);
        }
        return true;
    default:
        return false;
    }
}
