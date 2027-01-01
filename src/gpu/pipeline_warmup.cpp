#include "gpu/pipeline_warmup.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include <dwmapi.h>
#include <psapi.h>

#include "common/log.h"
#include "gpu/appearance_palette.h"
#include "gpu/code_store.h"
#include "gpu/gpu.h"
#include "gpu/pipeline_admission.h"
#include "gpu/pipeline_book.h"
#include "gpu/pipeline_store.h"
#include "gpu/replay_signature_cache.h"
#include "gpu/shader_cache.h"
#include "gpu/shader_programs.h"
#include "gpu/shader_schedule.h"
#include "gpu/static_samplers.h"
#include "gpu/warm_pool.h"
#include "gpu/warm_progress.h"
#include "gpu/warm_programs.h"

#define WARM_BATCH_LIGHT      256u         // fast small-PSO batch per multi-threaded helper
#define WARM_BATCH_HEAVY      32u          // heavy isolated-PSO batch per helper before recycling
#define WARM_BATCH_GRAPHICS   1024u        // graphics pipelines for the one helper before recycling
#define WARM_HEAVY_DXIL_BYTES  KiB(128) // >= 128 KiB DXIL, or a >= 1 s history, shares a device
#define WARM_HEAVY_DRIVER_MS   1000u
#define WARM_HEAVY_THREADS     2u      // this driver's compiler overlaps compiles in one process; two stay
                                       // near the 3 GiB helper cap (a compute compile can reach ~2 GiB)
#define WARM_MONSTER_DRIVER_MS 10000u  // >= 10 s stays one-at-a-time, so a pair of them can't trip that cap
#define WARM_SILENCE_MS       (120 * 1000) // a helper this long on one pipeline is taken for hung
#define WARM_RECYCLE_MS       (180 * 1000) // recycle helpers cleanly after 3 min to flush driver caches
#define WARM_STOP_DRAIN_MS    (25 * 1000)  // let in-flight helpers finish and flush caches on timeout stop
#define WARM_STUB_MAX_BYTES   4096u        // small cache-key stubs dropped if a helper dies before flushing
#define WARM_SHOW_AFTER_MS    1000
// The longest the title waits for the warm-up once the dispatched compute pipelines are made. After a
// translator change every pipeline is new to the driver, which takes about an hour on a laptop to make them
// all: past this the title starts, making what it needs itself, and the next run's warm-up goes on with the
// rest. Dispatched compute pipelines go first, followed immediately by drawn graphics recipes.
#define WARM_TITLE_WAIT_MS           (180 * 1000)
#define WARM_COMMIT_HEADROOM         GiB(3) // keep 3 GiB RAM & commit free before starting another helper
#define WARM_COMPILE_COMMIT_LIMIT GiB(3) // cap runaway driver shader compiles in a helper process
#define WARM_MEMORY_PER_HELPER_HEAVY MiB(512) // typical rises are tens-to-hundreds of MiB; the 3 GiB commit cap stops the rare monsters
#define WARM_MEMORY_PER_HELPER_LIGHT GiB(1)
// The graphics helper's threads share its device and finished shaders: about 110 MiB each was measured. The
// least it gets fits beside the 4 GiB or so that a 16 GB PC has free with other programs open.
#define WARM_MEMORY_PER_THREAD_GRAPHICS MiB(256)
#define WARM_MIN_THREADS_GRAPHICS       4u

// What became of one phase's pipelines.
struct WarmCounts {
    u32 count; // handed to the helpers
    u32 finished, made, reused, bad, skipped, later, unflushed;
    u64 driver_ms_sum;
    u32 driver_ms_max;
};

// Dispatched compute first, then drawn graphics, then the compute pipelines no run dispatched, then the
// undrawn graphics recipes (gpu/pipeline_book.h) recorded next to drawn ones. Asked to make everything, all
// undrawn ones, and nothing is cut short.
struct Warmup {
    bool everything;
    bool dispatched; // the phase running makes dispatched compute pipelines, which isn't cut short
    LUID adapter;
    bool graphics;         // the phase running
    BookPipeline* entries; // dispatched compute pipelines (list order)
    BookRecipe* recipes;   // graphics pipelines for the active sub-pass (list order)
    WarmCounts counts[2];  // compute, graphics
    // Compute pipelines earlier runs dispatched whose compile went past the helpers' commit cap: the title
    // makes them anyway, in its own process mid-frame, so they are tried again after the others, one at a
    // time without the cap. `solo` set during that pass.
    BookPipeline* again;
    u32 again_count;
    bool solo;
    // Translating the programs this generation's shader cache lacks, before any pipeline is made.
    bool translating;
    u32 programs, programs_done;
    LARGE_INTEGER start, frequency;
    bool device_behind; // helpers added to the driver's cache since this process made its device
    // The progress window.
    HWND window;
    bool shown;
    bool closed;
    u32 cut_from_ms;    // start of the shared budget after dispatched compute
    bool out_of_time;   // WARM_TITLE_WAIT_MS passed since: the helpers are ended, the title starts
    // Owned by the progress window, on the warm-up thread only.
    HWND heading, stage, amount;
    HFONT heading_font, detail_font;
    bool high_contrast;
    const AppearancePalette* palette = &appearance_palette(AppearanceTheme::Midnight);
    WarmUiSet ui_set = WarmUiSet::None;
    u32 ui_index = 0; // 1-based among the sets this launch will actually run
    u32 ui_sets = 0;
    const wchar_t* shown_heading = nullptr;
    const wchar_t* shown_stage;
    u32 shown_done, shown_total;
    volatile LONG* live_finished;
    const wchar_t* display_name;
    wchar_t list_path[MAX_PATH]; // the helpers' list of the pass running
};

static Warmup* g_warmup; // for the window procedure

static u32 elapsed_ms(const Warmup* w) {
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (u32)((now.QuadPart - w->start.QuadPart) * 1000 / w->frequency.QuadPart);
}

// --- the window --------------------------------------------------------------------------------------

static WarmCounts& phase(Warmup* w) {
    return w->counts[w->graphics ? 1 : 0];
}

// The count is this set's, not a percent of the launch. The heading names the set, so a reset is a
// new set rather than the same job starting over.
static void update_progress(Warmup* w) {
    u32 done = w->translating ? w->programs_done : phase(w).finished;
    u32 total = w->translating ? w->programs : phase(w).count;
    WarmUiAction action = WarmUiAction::Creating;
    if (w->translating)
        action = WarmUiAction::Translating;
    else if (w->live_finished)
        action = WarmUiAction::Loading;
    else if (w->solo)
        action = WarmUiAction::Retrying;
    else if (!total)
        action = WarmUiAction::Checking;
    const wchar_t* heading = warm_ui_heading(w->ui_set);
    const wchar_t* stage = warm_ui_action(action);
    bool changed = heading != w->shown_heading || stage != w->shown_stage;
    if (!changed && done == w->shown_done && total == w->shown_total)
        return;
    if (w->heading && heading != w->shown_heading) {
        wchar_t titled[80];
        if (w->ui_sets > 1 && w->ui_index && w->ui_set != WarmUiSet::Cached && w->ui_set != WarmUiSet::None)
            _snwprintf(titled, ARRAY_COUNT(titled), L"%u/%u  %s", w->ui_index, w->ui_sets, heading);
        else
            _snwprintf(titled, ARRAY_COUNT(titled), L"%s", heading);
        SetWindowTextW(w->heading, titled);
    }
    if (w->stage && stage != w->shown_stage)
        SetWindowTextW(w->stage, stage);
    wchar_t text[40] = {};
    if (total)
        _snwprintf(text, ARRAY_COUNT(text), L"%u of %u", done, total);
    if (w->amount)
        SetWindowTextW(w->amount, text);
    w->shown_heading = heading;
    w->shown_stage = stage;
    w->shown_done = done;
    w->shown_total = total;
    if (w->window)
        InvalidateRect(w->window, nullptr, FALSE);
}

static void begin_ui_set(Warmup* w, WarmUiSet set) {
    w->ui_set = set;
    if (w->ui_index < w->ui_sets)
        w->ui_index++;
}

// AppearancePalette is 0xRRGGBB; Win32 COLORREF stores red in the low byte.
static constexpr COLORREF to_colorref(u32 rgb) {
    return RGB((rgb >> 16) & 0xff, (rgb >> 8) & 0xff, rgb & 0xff);
}

static COLORREF window_color(const Warmup* w, int system_color, u32 palette_rgb) {
    return w->high_contrast ? GetSysColor(system_color) : to_colorref(palette_rgb);
}

static void refresh_theme(HWND hwnd, Warmup* w) {
    HIGHCONTRASTW hc = {sizeof(hc)};
    w->high_contrast = SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof(hc), &hc, 0) &&
                       (hc.dwFlags & HCF_HIGHCONTRASTON);
    // Keep the OS caption and buttons. Older builds simply ignore unsupported attributes.
    HMODULE dwm = LoadLibraryExW(L"dwmapi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (dwm) {
        auto set = (decltype(&DwmSetWindowAttribute))GetProcAddress(dwm, "DwmSetWindowAttribute");
        if (set) {
            BOOL dark = !w->high_contrast;
            COLORREF caption = w->high_contrast ? 0xFFFFFFFFu : to_colorref(w->palette->chrome);
            // Documented DWM attribute IDs; older SDK headers may not name these yet.
            constexpr DWORD kDwmImmersiveDarkMode = 20, kDwmCaptionColor = 35;
            set(hwnd, kDwmImmersiveDarkMode, &dark, sizeof(dark));
            set(hwnd, kDwmCaptionColor, &caption, sizeof(caption));
        }
        FreeLibrary(dwm);
    }
    RedrawWindow(hwnd, nullptr, nullptr, RDW_INVALIDATE | RDW_ALLCHILDREN);
}

static void layout_progress(HWND hwnd, Warmup* w, UINT dpi) {
    auto px = [dpi](int dip) { return MulDiv(dip, (int)dpi, 96); };
    RECT r;
    GetClientRect(hwnd, &r);
    const int width = r.right - 2 * px(24);
    const int value_width = width / 2;
    const UINT flags = SWP_NOZORDER | SWP_NOACTIVATE;
    SetWindowPos(w->heading, nullptr, px(24), px(18), width, px(32), flags);
    SetWindowPos(w->stage, nullptr, px(24), px(65), width - value_width, px(22), flags);
    SetWindowPos(w->amount, nullptr, r.right - px(24) - value_width, px(65), value_width, px(22), flags);
    auto font = [&](int size, int weight) {
        return CreateFontW(-px(size), 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                           OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, DEFAULT_QUALITY,
                           DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
    };
    HFONT heading_font = font(23, FW_SEMIBOLD), detail_font = font(14, FW_NORMAL);
    auto apply = [](HWND label, HFONT f) {
        SendMessageW(label, WM_SETFONT, (WPARAM)(f ? (HGDIOBJ)f : GetStockObject(DEFAULT_GUI_FONT)), TRUE);
    };
    apply(w->heading, heading_font);
    apply(w->stage, detail_font);
    apply(w->amount, detail_font);
    if (w->heading_font)
        DeleteObject(w->heading_font);
    if (w->detail_font)
        DeleteObject(w->detail_font);
    w->heading_font = heading_font;
    w->detail_font = detail_font;
}

// Quick starts never show a window. Don't load DWM or create any controls or fonts for them.
static void show_progress(Warmup* w) {
    // Load only when the delayed window is actually going to be displayed.
    // Repaints, DPI changes and system high-contrast changes reuse this palette.
    w->palette = &appearance_palette(appearance_theme_load());
    auto label = [w](const wchar_t* text, DWORD align) {
        return CreateWindowExW(0, L"STATIC", text, WS_CHILD | WS_VISIBLE | SS_NOPREFIX | align, 0, 0, 0, 0,
                               w->window, nullptr, GetModuleHandleW(nullptr), nullptr);
    };
    // Standard text controls expose the current phase and count to screen readers.
    w->heading = label(L"Preparing shaders", SS_LEFT);
    w->stage = label(L"", SS_LEFT);
    w->amount = label(L"", SS_RIGHT);
    layout_progress(w->window, w, GetDpiForWindow(w->window));
    refresh_theme(w->window, w);
    update_progress(w);
    ShowWindow(w->window, SW_SHOWNORMAL);
    w->shown = true;
}

static LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    Warmup* w = g_warmup;
    if (!w)
        return DefWindowProcW(hwnd, msg, wp, lp);
    switch (msg) {
    case WM_DPICHANGED: {
        const RECT* r = (const RECT*)lp;
        SetWindowPos(hwnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                     SWP_NOACTIVATE | SWP_NOZORDER);
        if (w->heading)
            layout_progress(hwnd, w, HIWORD(wp));
        return 0;
    }
    case WM_SETTINGCHANGE:
    case WM_SYSCOLORCHANGE:
        if (w->heading)
            refresh_theme(hwnd, w);
        break;
    case WM_CTLCOLORSTATIC: {
        HDC dc = (HDC)wp;
        COLORREF bg = window_color(w, COLOR_WINDOW, w->palette->bg);
        SetBkColor(dc, bg);
        SetTextColor(dc, window_color(w, COLOR_WINDOWTEXT, (HWND)lp == w->stage ? w->palette->muted
                                                                                : w->palette->fg));
        SetDCBrushColor(dc, bg);
        return (LRESULT)GetStockObject(DC_BRUSH);
    }
    case WM_CLOSE:
        // Quitting: noted here, acted on once the helpers are stopped.
        w->closed = true;
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(hwnd, &ps);
        RECT r;
        GetClientRect(hwnd, &r);
        HBRUSH brush = (HBRUSH)GetStockObject(DC_BRUSH);
        SetDCBrushColor(dc, window_color(w, COLOR_WINDOW, w->palette->bg));
        FillRect(dc, &r, brush);
        UINT dpi = GetDpiForWindow(hwnd);
        auto px = [dpi](int dip) { return MulDiv(dip, (int)dpi, 96); };
        RECT bar = {px(24), px(94), r.right - px(24), px(99)};
        SetDCBrushColor(dc, window_color(w, COLOR_GRAYTEXT, w->palette->border));
        FillRect(dc, &bar, brush);
        if (w->shown_total && w->shown_done && bar.right > bar.left) {
            u32 bounded = w->shown_done < w->shown_total ? w->shown_done : w->shown_total;
            bar.right = bar.left + (LONG)((u64)(bar.right - bar.left) * bounded / w->shown_total);
            SetDCBrushColor(dc, window_color(w, COLOR_HIGHLIGHT, w->palette->accent));
            FillRect(dc, &bar, brush);
        }
        EndPaint(hwnd, &ps);
        return 0;
    }
    case WM_NCDESTROY:
        if (w->heading_font)
            DeleteObject(w->heading_font);
        if (w->detail_font)
            DeleteObject(w->detail_font);
        break;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

// Created hidden: shown only once the warm-up takes long enough to be noticed.
static HWND create_window() {
    WNDCLASSW wc = {};
    wc.lpfnWndProc = window_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wc.lpszClassName = L"sludgemu_pipeline_warmup";
    RegisterClassW(&wc); // fails harmlessly if registered already
    UINT dpi = GetDpiForSystem();
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPCHILDREN;
    RECT r = {0, 0, MulDiv(480, (int)dpi, 96), MulDiv(124, (int)dpi, 96)};
    AdjustWindowRectExForDpi(&r, style, FALSE, 0, dpi);
    int width = r.right - r.left, height = r.bottom - r.top;
    RECT work;
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    int x = work.left + (work.right - work.left - width) / 2;
    int y = work.top + (work.bottom - work.top - height) / 2;
    return CreateWindowExW(0, wc.lpszClassName, g_warmup->display_name, style, x, y, width, height, nullptr,
                           nullptr, wc.hInstance, nullptr);
}

// --- the pool's calls --------------------------------------------------------------------------------

static const char* status_name(WarmStatus status) {
    switch (status) {
    case WARM_FAILED:
        return "the driver refused it";
    case WARM_BAD_SIGNATURE:
        return "the driver refused its root signature";
    case WARM_LOST:
        return "its helper process crashed";
    case WARM_HUNG:
        return "its helper process hung on it and was stopped";
    case WARM_TOO_MUCH_MEMORY:
        return "its helper process exceeded the compile commit limit";
    default:
        return "?";
    }
}

// A pipeline that failed in an earlier run and is made now is the title's again.
static void forget_failure(u64 id) {
    if (!warm_log_is_bad(id))
        return;
    warm_log_append(id, WARM_OUTCOME_MADE);
    LOG_I("gpu", "pipeline warm-up: %016llx failed in an earlier run and is made now", (unsigned long long)id);
}

static void on_done(void* context, u32 index, WarmStatus status, u32 ms) {
    Warmup* w = (Warmup*)context;
    WarmCounts& c = phase(w);
    u64 id = 0, program = 0, pixel = 0;
    if (w->graphics) {
        id = book_recipe_id(w->recipes[index]);
        program = w->recipes[index].programs[0];
        pixel = w->recipes[index].programs[1];
    } else {
        id = book_entry_id(w->entries[index]);
        program = w->entries[index].program;
    }
    // Every compute pipeline of the phase was dispatched: one whose compile went past the helpers' commit
    // cap is made again, uncapped, by the solo pass.
    if (status == WARM_TOO_MUCH_MEMORY && !w->graphics && !w->solo && w->again) {
        w->again[w->again_count++] = w->entries[index]; // not finished: the solo pass makes it
        return;
    }
    c.finished++;
    if (status == WARM_MADE) {
        c.made++; // kept in the pipeline store by the helper
        c.driver_ms_sum += ms;
        if (ms > c.driver_ms_max)
            c.driver_ms_max = ms;
        pipeline_store_note(id);
        forget_failure(id);
        // The time of a cold compile, which the book keeps the longest of (slow pipelines are scheduled
        // apart in the title's process).
        if (w->graphics) {
            BookRecipe r = w->recipes[index];
            r.driver_ms = ms;
            pipeline_book_note_recipe(r, nullptr, 0);
        } else {
            BookPipeline entry = w->entries[index];
            entry.flags = 0;
            entry.driver_ms = ms;
            pipeline_book_note(entry, nullptr, 0);
        }
    } else if (status == WARM_LATER) {
        // The helper's device was lost or out of memory, or the helper was ended from outside: nothing
        // known about the pipeline, tried again next run (a new helper goes on with the rest).
        if (c.later++ == 0)
            LOG_W("gpu",
                  "pipeline warm-up: a helper process lost its device, ran out of memory or was ended on "
                  "%016llx (program %016llx); its pipeline is tried again next run",
                  (unsigned long long)id, (unsigned long long)program);
    } else if (status == WARM_NO_PROGRAM) {
        // Not in the shader cache (deleted, or never stored): the title translates it again, and later
        // runs try again.
        if (c.skipped++ == 0)
            LOG_W("gpu",
                  "pipeline warm-up: a program of %016llx %016llx is missing from the shader cache; "
                  "skipped",
                  (unsigned long long)program, (unsigned long long)pixel);
    } else if (status == WARM_FAILED || status == WARM_BAD_SIGNATURE) {
        // The driver returned an error, which is safe to meet in the title's process: it makes the pipeline
        // when it is used, with the root signature its programs need now (a book entry may name the
        // signature of an earlier generation of a program, before it took an inline sampler). Recorded as a
        // refusal, never as a failure: later warm-ups skip it for this driver/generation, while the title's
        // process still makes it (warm_log_is_bad stays false for it).
        c.bad++;
        if (!warm_log_append(id, WARM_OUTCOME_REFUSED))
            LOG_W("gpu", "pipeline warm-up: could not record refusal of %016llx", (unsigned long long)id);
        LOG_W("gpu",
              "pipeline warm-up: %s pipeline of programs %016llx %016llx not made (%s); the title's process "
              "makes it when it is used",
              w->graphics ? "graphics" : "compute", (unsigned long long)program, (unsigned long long)pixel,
              status_name(status));
    } else {
        // Crashes, hangs and runaway compiles are what the helpers keep away from the title's process.
        c.bad++;
        bool again = warm_log_is_bad(id);
        warm_log_append(id, WARM_OUTCOME_BAD);
        LOG_W("gpu", "pipeline warm-up: %s pipeline of programs %016llx %016llx not made (%s); %s",
              w->graphics ? "graphics" : "compute", (unsigned long long)program, (unsigned long long)pixel,
              status_name(status),
              again ? "not tried again for this driver"
                    : "left out of this run, tried once more by the next");
    }
}

static void on_unflushed(void* context, u32 index) {
    Warmup* w = (Warmup*)context;
    WarmCounts& c = phase(w);
    u64 id = w->graphics ? book_recipe_id(w->recipes[index]) : book_entry_id(w->entries[index]);
    if (pipeline_store_drop_if_small(id, WARM_STUB_MAX_BYTES)) {
        if (c.made)
            c.made--;
        c.unflushed++;
    }
}

static bool on_tick(void* context) {
    Warmup* w = (Warmup*)context;
    MSG msg;
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (w->live_finished)
        phase(w).finished = (u32)*w->live_finished;
    if (w->window) {
        if (!w->shown && elapsed_ms(w) >= WARM_SHOW_AFTER_MS)
            show_progress(w);
        else if (w->shown)
            update_progress(w);
    }
    // Translating compute programs and making dispatched compute pipelines aren't cut short: the title's
    // dispatches wait for them (and large ones can exceed title GPU watchdogs). The others are cut off
    // WARM_TITLE_WAIT_MS after they began, whatever the first took (it would leave them no time on a cold
    // cache, and the title's first draws all compile in play), and continue next run.
    if (!w->dispatched && !w->everything && !w->out_of_time &&
        elapsed_ms(w) - w->cut_from_ms >= WARM_TITLE_WAIT_MS) {
        w->out_of_time = true;
        LOG_I("gpu", "pipeline warm-up: the title starts after %u s; the rest waits for the next run",
              elapsed_ms(w) / 1000);
    }
    return !w->closed && !w->out_of_time;
}

// --- the warm-up -------------------------------------------------------------------------------------

// Distribute independent cache reads or final-device replay. Leave workers for translations queued
// by the readers. The caller pumps the window and joins even on cancellation: jobs borrow the
// phase's arrays and, during validation, the caller's shared hold on the book.
struct WarmReads {
    SRWLOCK lock;
    CONDITION_VARIABLE drained;
    volatile LONG next;
    u32 count, active;
    void (*read)(void*, u32);
    void* context;
};

static void read_batch(void* context) {
    WarmReads* b = (WarmReads*)context;
    for (;;) {
        u32 i = (u32)InterlockedIncrement(&b->next) - 1;
        if (i >= b->count)
            break;
        b->read(b->context, i);
    }
    AcquireSRWLockExclusive(&b->lock);
    if (!--b->active)
        WakeConditionVariable(&b->drained);
    ReleaseSRWLockExclusive(&b->lock);
}

static bool warm_reads(Warmup* w, u32 count, void (*read)(void*, u32), void* context) {
    WarmReads b = {};
    b.count = count;
    b.read = read;
    b.context = context;
    ShaderSchedule s = shader_programs_schedule();
    u32 readers = s.background < s.workers / 2 ? s.background : s.workers / 2;
    AcquireSRWLockExclusive(&b.lock);
    while (b.active < readers && b.active < count && gpu_job_queue(read_batch, &b))
        b.active++;
    if (!b.active && count) {
        ReleaseSRWLockExclusive(&b.lock);
        for (u32 i = 0; i < count && on_tick(w); i++)
            read(context, i);
        return !w->closed && !w->out_of_time;
    }
    while (b.active) {
        SleepConditionVariableSRW(&b.drained, &b.lock, 100, 0);
        ReleaseSRWLockExclusive(&b.lock);
        if (!on_tick(w))
            InterlockedExchange(&b.next, (LONG)count);
        AcquireSRWLockExclusive(&b.lock);
    }
    ReleaseSRWLockExclusive(&b.lock);
    return !w->closed && !w->out_of_time;
}

// The program `key` from the code store, created as a title creates it (shader_program_get) and hurried:
// built on every worker (nothing else runs before the title), DXIL written into this generation's shader
// cache, where the helpers load it. The title's own request for it later finds it built. nullptr if the
// store doesn't have it.
static ShaderProgram* program_from_store(u64 key, u32 expected_size) {
    u8* code = nullptr;
    u32 code_size = 0;
    ShaderInfo info;
    if (!code_store_get(key, &code, &code_size, &info))
        return nullptr;
    ShaderProgram* p =
        code_size == expected_size ? shader_program_get_stored(code, code_size, info) : nullptr;
    free(code);
    if (p && p->key != key) {
        // The store checked the entry: only a change in how programs are keyed gets here, and the
        // program built would never be the one the book names.
        LOG_W_ONCE("gpu",
                   "pipeline warm-up: program %016llx from the code store comes out as %016llx; "
                   "programs keyed otherwise are skipped",
                   (unsigned long long)key, (unsigned long long)p->key);
        return nullptr;
    }
    if (p)
        shader_program_hurry(p);
    return p;
}

static bool program_final(const ShaderProgram* p) {
    return p->state == PROGRAM_READY || p->state == PROGRAM_FAILED;
}

// Compute pipeline `e`, which went past the helpers' commit cap, with its program built flat: driver
// compilers' memory can grow far more with a program's branches than its size suggests (see
// BRANCHY_MAX_COST), and the flat build is what they were measured to take. Recorded for this driver, so
// that the title's process builds the program flat too (shader_program_get). `e` itself when the flat
// program can't be had.
static BookPipeline flat_entry(Warmup* w, BookPipeline e) {
    u8* code = nullptr;
    u32 code_size = 0;
    ShaderInfo info;
    if (!code_store_get(e.program, &code, &code_size, &info))
        return e;
    ShaderProgram* p = nullptr;
    if (code_size == e.code_size && info.stage == SHADER_COMPUTE && !info.cs_flat) {
        info.cs_flat = 1;
        p = shader_program_get_stored(code, code_size, info);
    }
    free(code);
    if (!p)
        return e;
    shader_program_hurry(p);
    while (!program_final(p) && on_tick(w))
        shader_program_wait(p, shader_wait_now_us() + 100 * 1000);
    if (p->state != PROGRAM_READY)
        return e;
    warm_log_append(e.program, WARM_OUTCOME_FLAT);
    LOG_I("gpu", "pipeline warm-up: compute program %016llx is built flat for this driver, as %016llx",
          (unsigned long long)e.program, (unsigned long long)p->key);
    e.program = p->key;
    pipeline_book_note(e, nullptr, 0); // later warm-ups find the pipeline made, from this program
    return e;
}

// The programs pipeline `i` of the running phase is made from (1 or 2). Returns the count.
static u32 item_programs(const Warmup* w, u32 i, u64* keys, u32* sizes) {
    if (!w->graphics) {
        keys[0] = w->entries[i].program;
        sizes[0] = w->entries[i].code_size;
        return 1;
    }
    const BookRecipe& r = w->recipes[i];
    keys[0] = r.programs[0];
    sizes[0] = r.code_sizes[0];
    keys[1] = r.programs[1];
    sizes[1] = r.code_sizes[1];
    return r.programs[1] ? 2 : 1;
}

static void move_item(Warmup* w, u32 to, u32 from) {
    if (w->graphics)
        w->recipes[to] = w->recipes[from];
    else
        w->entries[to] = w->entries[from];
}

// Makes sure the programs of the running phase's `count` pipelines are in this generation's shader cache,
// translating from the code store what isn't (a new translator build starts with an empty cache, while
// the pipeline book carries over). Pipelines whose programs can't be had are dropped (counted as
// skipped). Returns the pipelines left, compacted in order: none when the window was closed meanwhile
// (`*quit` set), or when the time for the warm-up ran out (graphics programs: the rest wait for the next
// run).
static u32 provide_programs(Warmup* w, u32 count, bool* quit, WarmPrograms& batch) {
    *quit = false;
    if (!batch.init(count, w->graphics))
        return 0;
    bool stopped = false;
    for (u32 i = 0; i < count && !stopped; i++) {
        if ((i & 63) == 63 && !on_tick(w)) {
            stopped = true;
            break;
        }
        u64 keys[2];
        u32 sizes[2];
        u32 n = item_programs(w, i, keys, sizes);
        for (u32 k = 0; k < n; k++)
            batch.add(keys[k], sizes[k]);
    }
    if (!stopped && w->graphics && !batch.allocate_layouts())
        return 0;
    if (!stopped && batch.count)
        stopped = !warm_reads(w, batch.count, [](void* data, u32 i) {
            auto& programs = *(WarmPrograms*)data;
            WarmProgram& item = programs.items[i];
            if (!programs.read(i))
                item.program = program_from_store(item.key, item.code_size);
        }, &batch);
    // A concurrent pack append or replacement invalidates the snapshot. No metadata hint reaches
    // geometry construction or the pipeline store's digest filter unless the pack remains exactly
    // the same. Re-read only hinted entries, preserving full validation and normal miss handling.
    if (!stopped) {
        bool hinted = false;
        for (u32 i = 0; i < batch.count; i++)
            hinted |= batch.items[i].metadata_hint;
        if (hinted && !shader_cache_warm_current())
            stopped = !warm_reads(w, batch.count, [](void* data, u32 i) {
                auto& programs = *(WarmPrograms*)data;
                WarmProgram& item = programs.items[i];
                if (item.metadata_hint && !programs.read(i, false))
                    item.program = program_from_store(item.key, item.code_size);
            }, &batch);
    }
    u32 translating = 0;
    for (u32 i = 0; i < batch.count; i++)
        translating += batch.items[i].program != nullptr;
    LARGE_INTEGER start;
    QueryPerformanceCounter(&start);
    if (translating && !stopped) {
        LOG_I("gpu",
              "pipeline warm-up: translating %u %s programs that this generation's shader cache lacks, from "
              "the code store",
              translating, w->graphics ? "graphics" : "compute");
        w->translating = true;
        w->programs = translating;
        w->programs_done = 0;
        u32 progress_ms = elapsed_ms(w);
        for (;;) {
            u32 done = 0;
            ShaderProgram* next = nullptr;
            for (u32 i = 0; i < batch.count; i++) {
                ShaderProgram* p = batch.items[i].program;
                if (p && program_final(p))
                    done++;
                else if (p && !next)
                    next = p;
            }
            if (done != w->programs_done)
                progress_ms = elapsed_ms(w);
            w->programs_done = done;
            if (done == translating)
                break;
            if (!on_tick(w)) {
                stopped = true;
                break;
            }
            // A build that never ends (a compile held back for memory that never frees up) mustn't keep
            // the title from starting: the programs left go on building for it, their pipelines skipped.
            if (elapsed_ms(w) - progress_ms > WARM_SILENCE_MS) {
                LOG_W("gpu",
                      "pipeline warm-up: no program translated for %u s; %u programs left to the title",
                      WARM_SILENCE_MS / 1000, translating - done);
                // The pool may have no runnable workers. Don't queue more reads, filtering
                // or live replay and then block startup joining them, even with --warm-all.
                w->out_of_time = true;
                stopped = true;
                break;
            }
            // Blocked on one, as a title thread would be: a compile put aside for want of commit is then
            // admitted (one at a time). Briefly, to keep the window answering.
            shader_program_wait(next, shader_wait_now_us() + 100 * 1000);
        }
        w->translating = false;
        // Helpers need the persisted result, not merely a successful in-memory translation.
        if (!stopped)
            stopped = !warm_reads(w, batch.count, [](void* data, u32 i) {
                auto& programs = *(WarmPrograms*)data;
                ShaderProgram* p = programs.items[i].program;
                if (p && p->state == PROGRAM_READY)
                    programs.read(i, false);
            }, &batch);
    }
    if (!stopped && translating) {
        // A program already available when this phase began can be lost during the build of other
        // programs. Treat that concurrent loss as a missing record rather than starting an endless
        // new translation wait; the title's normal demand path rebuilds it (as WARM_NO_PROGRAM would).
        bool hinted = false;
        for (u32 i = 0; i < batch.count; i++)
            hinted |= batch.items[i].metadata_hint;
        if (hinted && !shader_cache_warm_current())
            stopped = !warm_reads(w, batch.count, [](void* data, u32 i) {
                auto& programs = *(WarmPrograms*)data;
                if (programs.items[i].metadata_hint)
                    programs.read(i, false);
            }, &batch);
    }
    *quit = w->closed;
    u32 kept = 0, missing = 0, failed = 0, late = 0;
    for (u32 i = 0; i < count && !stopped; i++) {
        u64 keys[2];
        u32 sizes[2];
        u32 n = item_programs(w, i, keys, sizes);
        bool ready = true, any_failed = false, any_late = false;
        for (u32 k = 0; k < n; k++) {
            const WarmProgram& item = *batch.find(keys[k], sizes[k]);
            if (item.dxil_size)
                continue;
            ready = false;
            const ShaderProgram* p = item.program;
            any_failed |= p && p->state == PROGRAM_FAILED;
            any_late |= p && !program_final(p);
        }
        if (ready)
            move_item(w, kept++, i);
        else if (any_failed)
            failed++;
        else if (any_late)
            late++;
        else
            missing++;
    }
    if (translating && !stopped) {
        LARGE_INTEGER end, frequency;
        QueryPerformanceCounter(&end);
        QueryPerformanceFrequency(&frequency);
        u32 programs_ready = 0, programs_failed = 0;
        for (u32 i = 0; i < batch.count; i++) {
            const ShaderProgram* p = batch.items[i].program;
            programs_ready += p && p->state == PROGRAM_READY;
            programs_failed += p && p->state == PROGRAM_FAILED;
        }
        LOG_I("gpu", "pipeline warm-up: %u programs translated in %.1f s, %u failed", programs_ready,
              (f64)(end.QuadPart - start.QuadPart) / (f64)frequency.QuadPart, programs_failed);
    }
    const char* kind = w->graphics ? "graphics" : "compute";
    if (missing)
        LOG_W("gpu",
              "pipeline warm-up: %u %s pipelines skipped: their programs are unavailable on disk",
              missing, kind);
    if (failed)
        LOG_W("gpu", "pipeline warm-up: %u %s pipelines skipped: their programs failed to translate", failed,
              kind);
    if (late)
        LOG_W("gpu", "pipeline warm-up: %u %s pipelines skipped: their programs weren't translated in time",
              late, kind);
    phase(w).skipped += missing + failed + late;
    if (stopped && !w->closed)
        LOG_I("gpu",
              "pipeline warm-up: out of time while %s %s programs; their pipelines wait for the next run",
              translating ? "translating" : "looking up", kind);
    return stopped ? 0 : kept;
}

// The rectangle list geometry shader a recipe's pipeline needs (a vertex pipeline drawn as rectangle
// lists), from its vertex program in this generation's shader cache: compiled here, where the shader
// workers run, for the helpers. `*needed` false for the others. nullptr if it can't be had.
static const D3D12_SHADER_BYTECODE* recipe_geometry(const WarmPrograms& batch, const BookRecipe& r, bool* needed) {
    *needed = r.outputs.rect_list && !(r.flags & RECIPE_MESH);
    if (!*needed)
        return nullptr;
    const WarmProgram& vs = *batch.find(r.programs[0], r.code_sizes[0]);
    return shader_rect_list_gs(batch.layout(vs).vs_param_mask);
}

// Writes the helpers' list of the phase's first `count` pipelines (w->entries or w->recipes, `geometry` per
// recipe) to w->list_path, with the root signatures from the book (which only grows: what was ordered is
// there). False, logged, if it can't be written.
static bool write_phase_list(Warmup* w, const D3D12_SHADER_BYTECODE* const* geometry,
                             u32 count) {
    const char* kind = w->graphics ? "graphics" : "compute";
    _snwprintf(w->list_path, MAX_PATH, L"%swarm.%lu.list", shader_cache_folder(), GetCurrentProcessId());
    w->list_path[MAX_PATH - 1] = 0;
    WarmListEntry* list = count ? (WarmListEntry*)calloc(count, sizeof(WarmListEntry)) : nullptr;
    if (!list) {
        if (count)
            LOG_W("gpu", "pipeline warm-up: out of memory for its list; %s pipelines skipped", kind);
        return false;
    }
    // Every pipeline has its signature: the warm orders took only those, and the book only grows.
    const PipelineBook* book = pipeline_book_hold();
    for (u32 i = 0; i < count; i++) {
        WarmListEntry& e = list[i];
        if (!w->graphics) {
            const BookPipeline& p = w->entries[i];
            const BookSignature* s = book_find_signature(book, p.signature);
            e = {book_entry_id(p), p.program, p.code_size, book->blobs.data + s->offset, s->size};
            continue;
        }
        const BookRecipe& r = w->recipes[i];
        const D3D12_SHADER_BYTECODE* gs = geometry ? geometry[i] : nullptr;
        const BookSignature* s = book_find_signature(book, r.signature);
        e.key = book_recipe_id(r);
        e.program = r.programs[0];
        e.code_size = r.code_sizes[0];
        e.signature = book->blobs.data + s->offset;
        e.signature_size = s->size;
        e.fixed = &r.fixed;
        e.outputs = r.outputs;
        e.mesh = (r.flags & RECIPE_MESH) != 0;
        e.pixel_program = r.programs[1];
        e.pixel_code_size = r.code_sizes[1];
        e.geometry = gs ? gs->pShaderBytecode : nullptr;
        e.geometry_size = gs ? (u32)gs->BytecodeLength : 0;
    }
    bool listed = warm_list_write(w->list_path, shader_cache_root(), shader_cache_generation(),
                                  w->adapter, list, count);
    if (!listed)
        LOG_W("gpu", "pipeline warm-up: cannot write its list (error %lu); %s pipelines skipped", GetLastError(),
              kind);
    pipeline_book_release();
    free(list);
    return listed;
}

// Checks whether the shared pipeline store already holds a kept blob for compute pipeline `p` whose
// PipelineDigest matches this generation's DXIL and root signature. Also returns the program's DXIL byte
// size in `*out_dxil_bytes` when present in the shader cache.
static bool pipeline_store_matches_compute(const WarmPrograms& batch, const BookPipeline& p,
                                           const PipelineBook* book, u64* out_dxil_bytes) {
    const WarmProgram& cs = *batch.find(p.program, p.code_size);
    *out_dxil_bytes = cs.dxil_size;
    const BookSignature* s = book_find_signature(book, p.signature);
    if (!s)
        return false;
    u64 kept[PIPELINE_DIGEST_PARTS];
    bool stored = pipeline_store_warm_read_digest(book_entry_id(p), kept);
    PipelineDigest digest = {};
    digest.parts[0] = cs.digest;
    digest.parts[PIPELINE_DIGEST_SIGNATURE] = pipeline_digest_hash(book->blobs.data + s->offset, s->size);
    return (stored && !memcmp(kept, digest.parts, sizeof(kept))) || pipeline_store_warm_has_digest(digest);
}

static bool pipeline_store_matches_recipe(const WarmPrograms& batch, const BookRecipe& r,
                                          const D3D12_SHADER_BYTECODE* rect_gs, const PipelineBook* book,
                                          u64* out_dxil_bytes) {
    const BookSignature* s = book_find_signature(book, r.signature);
    PipelineDigest digest;
    if (!s || !batch.recipe_digest(r, rect_gs, pipeline_digest_hash(book->blobs.data + s->offset, s->size),
                                    &digest, out_dxil_bytes))
        return false;
    u64 kept[PIPELINE_DIGEST_PARTS];
    return (pipeline_store_warm_read_digest(book_recipe_id(r), kept) && !memcmp(kept, digest.parts, sizeof(kept))) ||
           pipeline_store_warm_has_digest(digest);
}

// Makes the `count` pipelines of w->list_path in up to `processes` helpers (`helper_threads` workers each),
// each held to `commit_limit` of compile commit (0: uncapped); outcomes go to on_done. Deletes the list
// after.
static void run_pool(Warmup* w, const wchar_t* exe_path, u32 count, u32 processes, u32 helper_threads,
                     u32 batch, u64 commit_limit, bool alone = false) {
    WarmPool pool = {};
    pool.exe = exe_path;
    pool.list = w->list_path;
    pool.count = count;
    pool.processes = processes;
    pool.helper_threads = helper_threads;
    pool.batch = batch;
    pool.silence_ms = WARM_SILENCE_MS;
    pool.commit_headroom = WARM_COMMIT_HEADROOM;
    pool.compile_commit_limit = commit_limit;
    pool.recycle_ms = WARM_RECYCLE_MS;
    pool.stop_drain_ms = WARM_STOP_DRAIN_MS;
    pool.done = on_done;
    pool.tick = on_tick;
    pool.unflushed = on_unflushed;
    pool.context = w;
    pool.dred = gpu_options().dred;
    pool.alone = alone;
    warm_pool_run(pool);
    DeleteFileW(w->list_path);
}

struct HeavySortItem {
    u32 index;
    u32 driver_ms;
    u64 dxil_bytes;
};

static int compare_heavy_desc(const void* a, const void* b) {
    const HeavySortItem* x = (const HeavySortItem*)a;
    const HeavySortItem* y = (const HeavySortItem*)b;
    if (x->driver_ms != y->driver_ms)
        return x->driver_ms > y->driver_ms ? -1 : 1;
    if (x->dxil_bytes != y->dxil_bytes)
        return x->dxil_bytes > y->dxil_bytes ? -1 : 1;
    return x->index < y->index ? -1 : x->index > y->index ? 1 : 0;
}

// Runs the phase w->graphics names over its `count` pipelines (of `recorded` in the book): programs
// provided, content-addressed store checked for unchanged DXIL, then partitioned into a light multi-threaded
// tier (< 128 KiB DXIL & < 1 s) and a heavy isolated tier (>= 128 KiB DXIL or >= 1 s). False when closed.
//
// Graphics pipelines all go to one helper, on many threads, and it is the only process with a device
// meanwhile. The pipeline store alone isn't enough for them on NVIDIA's driver: a mesh shader isn't in what
// the driver hands out to keep, and a pipeline made of two known shaders for the first time takes them from
// the driver's own disk cache. That has a file per process with a device at once, and a process finds only
// what is in the file it gets: the title's, starting alone, gets the first.
static bool run_phase(Warmup* w, const wchar_t* exe_path, u32 count, u32 recorded) {
    struct PhaseTiming {
        Warmup* w;
        u32 start;
        u32 programs_done = ~0u, filter_done = ~0u;
        u64 driver_before;
        ~PhaseTiming() {
            u32 end = elapsed_ms(w);
            u32 programs = programs_done != ~0u ? programs_done : end;
            u32 filter = filter_done != ~0u ? filter_done : end;
            const WarmCounts& c = phase(w);
            LOG_I("gpu", "pipeline warm-up timing (%s): program %u ms, filter %u ms, "
                  "helper lifecycle %u ms; successful driver creates %llu ms summed, %u ms max",
                  w->graphics ? "graphics" : "compute", programs - start, filter - programs, end - filter,
                  (unsigned long long)(c.driver_ms_sum - driver_before), c.driver_ms_max);
        }
    } timing = {w, elapsed_ms(w), ~0u, ~0u, phase(w).driver_ms_sum};
    bool quit = false;
    WarmPrograms batch = {};
    count = provide_programs(w, count, &quit, batch);
    timing.programs_done = elapsed_ms(w);
    if (quit) {
        batch.release();
        return false;
    }
    // Rectangle list pipelines' geometry shaders, compiled before the book is held (a compile takes a
    // while): those that can't be had are dropped, the rest compacted in order (on_done finds a recipe
    // by its index in the list).
    const D3D12_SHADER_BYTECODE** geometry =
        w->graphics ? (const D3D12_SHADER_BYTECODE**)calloc((usize)count + 1, sizeof(void*)) : nullptr;
    if (w->graphics && !geometry)
        count = 0;
    if (geometry) {
        u32 kept = 0;
        for (u32 i = 0; i < count; i++) {
            bool needed;
            const D3D12_SHADER_BYTECODE* gs = recipe_geometry(batch, w->recipes[i], &needed);
            if (needed && !gs) {
                LOG_W_ONCE("gpu", "pipeline warm-up: a pipeline drawn as rectangle lists has no geometry "
                                  "shader; such pipelines are skipped");
                w->counts[1].skipped++;
                continue;
            }
            w->recipes[kept] = w->recipes[i];
            geometry[kept++] = gs;
        }
        count = kept;
    }

    if (!count) {
        batch.release();
        free(geometry);
        return !w->closed;
    }

    // Content-addressed digest filter (cross-generation reuse of unchanged DXIL) + light/heavy split.
    u32* light_idx = (u32*)malloc((usize)count * sizeof(u32));
    HeavySortItem* heavy_items = (HeavySortItem*)malloc((usize)count * sizeof(HeavySortItem));
    u32 light_count = 0, heavy_count = 0, reused = 0;
    if (!light_idx || !heavy_items) {
        batch.release();
        free(light_idx);
        free(heavy_items);
        free(geometry);
        return !w->closed;
    }
    // Each reader owns one result slot. Compact in demand order, never in I/O completion order.
    struct Filter {
        Warmup* warm;
        const PipelineBook* book;
        const D3D12_SHADER_BYTECODE** geometry;
        HeavySortItem* results;
        const WarmPrograms& programs;
    } filter = {w, pipeline_book_hold(), geometry, heavy_items, batch};
    // The formats and blending the device has go into the descriptions compared.
    if (w->graphics)
        graphics_pipeline_init(gpu_device());
    pipeline_store_warm_prefix_begin();
    auto filter_one = [](void* data, u32 i) {
        Filter& f = *(Filter*)data;
        Warmup* warm = f.warm;
        u64 bytes = 0;
        bool match = warm->graphics
            ? pipeline_store_matches_recipe(f.programs, warm->recipes[i], f.geometry[i], f.book, &bytes)
            : pipeline_store_matches_compute(f.programs, warm->entries[i], f.book, &bytes);
        // Asked to make everything, kept graphics pipelines are made again too: milliseconds each while the
        // driver's cache has their shaders, and nothing else tells whether it still does.
        if (match && warm->everything && warm->graphics)
            match = !pipeline_store_has(book_recipe_id(warm->recipes[i]));
        u32 ms = warm->graphics ? warm->recipes[i].driver_ms : warm->entries[i].driver_ms;
        f.results[i] = {match ? ~0u : i, ms, bytes};
    };
    bool complete = warm_reads(w, count, filter_one, &filter);
    bool retry = pipeline_store_warm_prefix_retry_needed();
    // A watch can complete after some workers returned cached matches. Redo the entire filter
    // with ordinary reads before consuming its results, not just the workers which observed the event.
    if (retry || !complete) {
        pipeline_store_warm_prefix_end();
        if (complete)
            complete = warm_reads(w, count, filter_one, &filter);
    }
    pipeline_book_release();
    batch.release();
    if (w->graphics)
        graphics_pipeline_init(nullptr);
    if (!complete) {
        free(light_idx);
        free(heavy_items);
        free(geometry);
        return !w->closed;
    }
    for (u32 i = 0; i < count; i++) {
        HeavySortItem item = heavy_items[i];
        if (item.index == ~0u) {
            reused++;
            forget_failure(w->graphics ? book_recipe_id(w->recipes[i]) : book_entry_id(w->entries[i]));
        } else if (item.dxil_bytes >= WARM_HEAVY_DXIL_BYTES || item.driver_ms >= WARM_HEAVY_DRIVER_MS)
            heavy_items[heavy_count++] = item;
        else
            light_idx[light_count++] = i;
    }

    phase(w).reused += reused;
    timing.filter_done = elapsed_ms(w);
    u32 to_compile = light_count + heavy_count;
    if (!to_compile) {
        if (reused)
            LOG_I("gpu",
                  "pipeline warm-up: all %u %s pipelines reused from content-addressed pipeline store (0 "
                  "compiled)",
                  reused, w->graphics ? "graphics" : "compute");
        free(light_idx);
        free(heavy_items);
        free(geometry);
        return !w->closed;
    }
    // The following compiler helpers may change the store or reopen the device. Do not retain
    // the snapshot across them; all-reused phases above can share it without a second directory walk.
    pipeline_store_warm_prefix_end();
    if (heavy_count > 1)
        qsort(heavy_items, heavy_count, sizeof(HeavySortItem), compare_heavy_desc);
    u32 monster_count = 0;
    if (w->graphics) {
        // One list for the one helper, the quick ones first: the most are ready when the time runs out.
        for (u32 i = 0; i < heavy_count; i++)
            light_idx[light_count++] = heavy_items[i].index;
        heavy_count = 0;
    } else if (heavy_count) {
        // A >= 10 s history is isolated. The rest of this tier shares a device, two compiles at a time:
        // one thread per process left the heavy tier at the D3D12 device cap (8 here) and made the round
        // take minutes. Graphics on the same adapter overlapped 12 compiles in one process.
        u32 i = 0;
        while (i < heavy_count) {
            if (heavy_items[i].driver_ms < WARM_MONSTER_DRIVER_MS) {
                i++;
                continue;
            }
            HeavySortItem swapped = heavy_items[i];
            heavy_items[i] = heavy_items[heavy_count - 1];
            heavy_items[--heavy_count] = swapped;
            monster_count++;
        }
        if (heavy_count > 1)
            qsort(heavy_items, heavy_count, sizeof(HeavySortItem), compare_heavy_desc);
        if (monster_count > 1)
            qsort(heavy_items + heavy_count, monster_count, sizeof(HeavySortItem), compare_heavy_desc);
    }

    // Snapshot original arrays before rewriting w->entries / w->recipes per sub-pass.
    BookPipeline* orig_entries = nullptr;
    BookRecipe* orig_recipes = nullptr;
    const D3D12_SHADER_BYTECODE** sub_geometry = nullptr;
    if (!w->graphics) {
        orig_entries = (BookPipeline*)malloc((usize)count * sizeof(BookPipeline));
        if (orig_entries)
            memcpy(orig_entries, w->entries, (usize)count * sizeof(BookPipeline));
    } else {
        orig_recipes = (BookRecipe*)malloc((usize)count * sizeof(BookRecipe));
        sub_geometry = (const D3D12_SHADER_BYTECODE**)calloc((usize)count + 1, sizeof(void*));
        if (orig_recipes)
            memcpy(orig_recipes, w->recipes, (usize)count * sizeof(BookRecipe));
    }
    if ((!w->graphics && !orig_entries) || (w->graphics && (!orig_recipes || !sub_geometry))) {
        free(orig_entries);
        free(orig_recipes);
        free(sub_geometry);
        free(light_idx);
        free(heavy_items);
        free(geometry);
        return !w->closed;
    }

    // The graphics helper is the only process with a device. Closed before looking at the free memory: the
    // driver's cache file is out of this process then.
    bool alone = w->graphics && gpu_close_device();
    ShaderSchedule schedule = shader_programs_schedule();
    u64 spare_phys = 0;
    MEMORYSTATUSEX memory = {sizeof(memory)};
    if (GlobalMemoryStatusEx(&memory)) {
        u64 reserve = memory.ullTotalPhys / 4;
        spare_phys = memory.ullAvailPhys > reserve ? memory.ullAvailPhys - reserve : 0;
    } else {
        spare_phys = GiB(8);
    }

    // Light tier: multi-threaded small-PSO helper(s) sharing one D3D12 device and root-sig cache.
    u32 max_light_threads = schedule.workers < 8 ? schedule.workers : 8;
    if (max_light_threads == 0)
        max_light_threads = 1;
    u32 light_procs = (light_count >= 32 && max_light_threads >= 4) ? 2u : 1u;
    if (spare_phys / WARM_MEMORY_PER_HELPER_LIGHT < light_procs)
        light_procs = (u32)(spare_phys / WARM_MEMORY_PER_HELPER_LIGHT);
    if (light_procs == 0)
        light_procs = 1;
    if (light_procs > light_count && light_count)
        light_procs = light_count;
    u32 light_threads = max_light_threads / light_procs;
    if (light_threads == 0)
        light_threads = 1;
    if (light_threads > 6)
        light_threads = 6;
    if (light_count && light_threads > (light_count + light_procs - 1) / light_procs)
        light_threads = (light_count + light_procs - 1) / light_procs;
    if (w->graphics) { // one helper with a thread per shader worker, as far as memory goes
        light_procs = 1;
        light_threads = (u32)(spare_phys / WARM_MEMORY_PER_THREAD_GRAPHICS);
        if (light_threads < WARM_MIN_THREADS_GRAPHICS)
            light_threads = WARM_MIN_THREADS_GRAPHICS;
        if (light_threads > schedule.workers)
            light_threads = schedule.workers;
    }

    // Heavy tier shares a device, two compiles at a time. A >= 10 s history stays one-at-a-time.
    // The spare-memory guard keeps the process count honest on small machines.
    u32 heavy_procs = schedule.workers;
    if (spare_phys / WARM_MEMORY_PER_HELPER_HEAVY < heavy_procs)
        heavy_procs = (u32)(spare_phys / WARM_MEMORY_PER_HELPER_HEAVY);
    if (heavy_procs == 0)
        heavy_procs = 1;
    u32 heavy_jobs = heavy_count + monster_count;
    if (heavy_jobs && heavy_procs > heavy_jobs)
        heavy_procs = heavy_jobs;

    if (!w->graphics) {
        w->again = (BookPipeline*)malloc(((usize)to_compile + 1) * sizeof(BookPipeline));
        w->again_count = 0;
    }
    phase(w).count = to_compile;
    if (w->graphics)
        LOG_I("gpu",
              "pipeline warm-up: graphics phase (%u recorded) — %u reused from store, %u in one helper of "
              "%u threads",
              recorded, reused, light_count, light_threads);
    else {
        u32 heavy_helpers = heavy_procs > heavy_count ? heavy_count : heavy_procs;
        LOG_I("gpu",
              "pipeline warm-up: compute phase (%u recorded) — %u reused from store, %u light in %ux%u "
              "threads, %u heavy in %u helpers of %u threads, %u isolated (>=%u s)",
              recorded, reused, light_count, light_procs, light_threads, heavy_count, heavy_helpers,
              WARM_HEAVY_THREADS, monster_count, WARM_MONSTER_DRIVER_MS / 1000);
    }

    // Light first, then heavy sharing a device two-at-a-time, then the >= 10 s compiles one-at-a-time.
    for (u32 pass = 0; pass < 2; pass++) {
        bool heavy = pass == 1;
        u32 n = heavy ? heavy_count : light_count;
        if (!n || w->closed || w->out_of_time)
            continue;
        for (u32 k = 0; k < n; k++) {
            u32 src = heavy ? heavy_items[k].index : light_idx[k];
            if (!w->graphics) {
                w->entries[k] = orig_entries[src];
            } else {
                w->recipes[k] = orig_recipes[src];
                sub_geometry[k] = geometry[src];
            }
        }
        if (!write_phase_list(w, w->graphics ? sub_geometry : nullptr, n))
            continue;
        if (w->graphics) {
            run_pool(w, exe_path, n, 1, light_threads, WARM_BATCH_GRAPHICS, 0, alone);
        } else {
            u32 procs = heavy ? heavy_procs : light_procs;
            if (procs > n)
                procs = n;
            run_pool(w, exe_path, n, procs, heavy ? WARM_HEAVY_THREADS : light_threads,
                     heavy ? WARM_BATCH_HEAVY : WARM_BATCH_LIGHT, WARM_COMPILE_COMMIT_LIMIT);
        }
    }
    if (!w->graphics && monster_count && !w->closed && !w->out_of_time) {
        for (u32 k = 0; k < monster_count; k++)
            w->entries[k] = orig_entries[heavy_items[heavy_count + k].index];
        u32 procs = heavy_procs > monster_count ? monster_count : heavy_procs;
        if (write_phase_list(w, nullptr, monster_count))
            run_pool(w, exe_path, monster_count, procs, 1, WARM_BATCH_HEAVY, WARM_COMPILE_COMMIT_LIMIT);
    }

    // Sub-pass 3: Dispatched compute pipelines past the 3 GiB cap, their programs built flat: one helper,
    // one at a time, uncapped.
    if (!w->graphics && w->again_count && !w->closed && !w->out_of_time) {
        u32 n = w->again_count;
        for (u32 k = 0; k < n; k++)
            w->entries[k] = flat_entry(w, w->again[k]);
        LOG_I("gpu",
              "pipeline warm-up: %u compute pipeline(s) the title dispatched went past the helpers' commit cap; "
              "made again one at a time without it",
              n);
        w->solo = true;
        if (write_phase_list(w, nullptr, n))
            run_pool(w, exe_path, n, 1, 1, WARM_BATCH_HEAVY, 0);
        w->solo = false;
    }

    if (w->graphics) {
        gpu_reopen_device();
        w->device_behind = false;
    } else if (phase(w).made) {
        w->device_behind = true;
    }

    free(w->again);
    w->again = nullptr;
    w->again_count = 0;
    free(orig_entries);
    free(orig_recipes);
    free(sub_geometry);
    free(light_idx);
    free(heavy_items);
    free(geometry);
    return !w->closed;
}

static void add_counts(WarmCounts* to, const WarmCounts& c) {
    to->count += c.count;
    to->finished += c.finished;
    to->made += c.made;
    to->reused += c.reused;
    to->bad += c.bad;
    to->skipped += c.skipped;
    to->later += c.later;
    to->unflushed += c.unflushed;
    to->driver_ms_sum += c.driver_ms_sum;
    if (c.driver_ms_max > to->driver_ms_max)
        to->driver_ms_max = c.driver_ms_max;
}

// One snapshot per title, compacted before the cold workers start. Only stable book indices
// cross phases; the driver never sees borrowed book storage or a helper's device objects.
static Array<BookReplay> g_replay;

u32 pipeline_replay_remaining() {
    if (!g_replay.data) {
        const PipelineBook* book = pipeline_book_hold();
        book_replay_order(book, &g_replay);
        pipeline_book_release();
    }
    return g_replay.count;
}

using StartupSignatures = ReplaySignatureCache<ID3D12Device, ID3D12RootSignature>;

static ID3D12RootSignature* create_replay_signature(ID3D12Device* device, u64 signature,
                                                    const void* bytes, u32 size) {
    ID3D12RootSignature* rs = nullptr;
    if (!bytes || !device || book_hash(bytes, size) != signature)
        return nullptr;
    if (FAILED(device->CreateRootSignature(0, bytes, size, IID_PPV_ARGS(&rs))) || !rs) {
        if (rs)
            rs->Release();
        return nullptr;
    }
    pipeline_note_signature(rs, bytes, size);
    return rs;
}

static ReplayResult pipeline_replay_one(u32 index, StartupSignatures* signatures = nullptr) {
    const BookReplay item = g_replay[index];
    ID3D12Device* device = gpu_device();
    const PipelineBook* book = pipeline_book_hold();
    BookPipeline p = {};
    BookRecipe r;
    if (item.compute)
        p = book->pipelines[item.index];
    else
        r = book->recipes[item.index];
    u64 signature = item.compute ? p.signature : r.signature;
    u64 key = item.compute ? book_entry_id(p) : book_recipe_id(r);
    const BookSignature* sig = book_find_signature(book, signature);
    if (sig && (!sig->size || sig->offset > book->blobs.count ||
                sig->size > book->blobs.count - sig->offset))
        sig = nullptr;
    u32 size = sig ? sig->size : 0;
    const void* serialized = sig ? book->blobs.data + sig->offset : nullptr;
    u32 slot = sig && signatures
        ? signatures->match(device, (u32)(sig - book->signatures.data), signature, serialized, size)
        : StartupSignatures::invalid;
    // Unavailable/changed snapshots and all later runtime replays use the
    // original copy and verification path. No driver call holds the book.
    void* bytes = size && slot == StartupSignatures::invalid ? malloc(size) : nullptr;
    if (bytes)
        memcpy(bytes, serialized, size);
    pipeline_book_release();
    ID3D12RootSignature* rs = nullptr;
    if (device && !warm_log_is_bad(key))
        rs = slot != StartupSignatures::invalid
            ? signatures->get(device, slot, create_replay_signature)
            : create_replay_signature(device, signature, bytes, size);
    free(bytes);
    if (!rs)
        return ReplayResult::Unavailable;

    ReplayResult result = ReplayResult::Unavailable;
    ShaderBinary first = {}, pixel = {};
    if (item.compute) {
        if (shader_cache_load(p.program, p.code_size, &first)) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
            desc.pRootSignature = rs;
            desc.CS = {first.dxil, first.dxil_size};
            result = pipeline_store_prefetch_compute(device, desc, key, item.driver_ms);
        }
    } else if (shader_cache_load(r.programs[0], r.code_sizes[0], &first) &&
               (!r.programs[1] || shader_cache_load(r.programs[1], r.code_sizes[1], &pixel))) {
        GraphicsPipelineDesc desc;
        bool mesh = (r.flags & RECIPE_MESH) != 0;
        bool rect = r.outputs.rect_list && !mesh;
        const auto* gs = rect ? shader_rect_list_gs(first.vs_param_mask) : nullptr;
        if ((!rect || gs) && graphics_pipeline_describe(r.fixed, r.outputs, mesh, rs, first,
                                                       r.programs[1] ? &pixel : nullptr, gs, &desc))
            result = graphics_pipeline_prefetch(desc, key, item.driver_ms);
    }
    shader_binary_free(&pixel);
    shader_binary_free(&first);
    rs->Release();
    if (result == ReplayResult::OutOfMemory)
        return g_replay[index].oom_retries++ < PIPELINE_COMPILE_OOM_RETRIES ? ReplayResult::Deferred
                                                                           : ReplayResult::Unavailable;
    return result;
}

// Only one cold worker owns replay. A large deferred compile must not block smaller ones.
ReplayResult pipeline_replay_next(u32 index) {
    // No item can fit right now. Preserve cost order without loading DXIL or
    // rotating the remaining plan on each memory recheck.
    if (!pipeline_live_has_room())
        return ReplayResult::Deferred;
    ReplayResult result = pipeline_replay_one(index);
    if (result == ReplayResult::Deferred && index + 1 < g_replay.count) {
        BookReplay item = g_replay[index];
        memmove(g_replay.data + index, g_replay.data + index + 1, (g_replay.count - index - 1) * sizeof(item));
        g_replay[g_replay.count - 1] = item;
    }
    return result;
}

static void prepare_live(Warmup* w) {
    u32 count = pipeline_replay_remaining();
    if (!count || !on_tick(w))
        return;
    // A snapshot of the exact root-signature bytes, held only for startup
    // prefetch on this final device. Drivers see the same descriptions as
    // demand; no retained device objects cross a reopen or into runtime replay.
    u32 started = elapsed_ms(w);
    w->ui_set = WarmUiSet::Cached;
    StartupSignatures signatures;
    ID3D12Device* device = gpu_device();
    const PipelineBook* book = pipeline_book_hold();
    signatures.init(device, book->signatures.data, book->signatures.count,
                    book->blobs.data, book->blobs.count);
    pipeline_book_release();
    struct Batch {
        ReplayResult* results;
        volatile LONG finished;
        u32 first;
        StartupSignatures* signatures;
    } batch = {};
    batch.signatures = &signatures;
    batch.results = (ReplayResult*)malloc(count * sizeof(ReplayResult));
    if (!batch.results)
        return;
    for (u32 i = 0; i < count; i++)
        batch.results[i] = ReplayResult::Deferred;
    // warm_reads pumps the window and joins every worker before returning, including
    // when the shared startup deadline stops new work. No device reopens after this point.
    graphics_pipeline_init(gpu_device());
    w->graphics = true;
    phase(w) = {};
    phase(w).count = count;
    w->live_finished = &batch.finished;
    // Before the title starts, process commit growth includes driver allocations that
    // the slot estimate cannot see. Measure between drained batches, not during compiles.
    PROCESS_MEMORY_COUNTERS counters = {};
    bool measured = K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters));
    u64 initial = counters.PagefileUsage;
    u64 budget = shader_programs_schedule().compile_budget;
    while (batch.first < count && measured && pipeline_live_has_room()) {
        u32 n = count - batch.first;
        if (n > WARM_BATCH_HEAVY)
            n = WARM_BATCH_HEAVY;
        bool complete = warm_reads(w, n, [](void* data, u32 i) {
            auto& b = *(Batch*)data;
            u32 index = b.first + i;
            b.results[index] = pipeline_replay_one(index, b.signatures);
            InterlockedIncrement(&b.finished);
        }, &batch);
        batch.first += n;
        if (!complete)
            break;
        measured = K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters));
        if (measured && counters.PagefileUsage >= initial + budget) {
            // Limit the live working set, not the work list. As title objects take
            // ownership, the cold worker can reuse consumed slots for the remaining
            // recipes rather than abandoning them or evicting pending preparations.
            pipeline_store_bound_live(batch.first);
            LOG_I("gpu", "pipeline readiness: process commit grew by %llu MiB after %u requests",
                  (unsigned long long)((counters.PagefileUsage - initial) / MiB(1)), batch.first);
            break;
        }
    }
    w->live_finished = nullptr;
    graphics_pipeline_init(nullptr);
    u32 left = 0, ready = 0;
    for (u32 i = 0; i < count; i++) {
        if (batch.results[i] == ReplayResult::Deferred)
            g_replay[left++] = g_replay[i];
        else if (batch.results[i] == ReplayResult::Ready)
            ready++;
    }
    g_replay.count = left;
    free(batch.results);
    if (signatures.attempts() || signatures.hits())
        LOG_I("gpu", "pipeline readiness: %u root signatures created (%u attempts, %u reused)",
              signatures.created(), signatures.attempts(), signatures.hits());
    LOG_I("gpu", "pipeline readiness: %u selected, %u live, %u deferred, %u unavailable; %u ms", count, ready,
          left, count - ready - left, elapsed_ms(w) - started);
}

void pipeline_warmup_run(const wchar_t* display_name, const wchar_t* exe_path, bool everything) {
    if (gpu_options().warp)
        return;                          // nothing to cache for the software rasterizer
    ID3D12Device* device = gpu_device(); // opens the shader cache and the pipeline book
    if (!device || !shader_cache_folder()[0])
        return;
    // The helpers create the listed static samplers before any root signature, as this process did at
    // device creation (gpu/static_samplers.h): the book's root signatures' samplers are listed first, so
    // that the helpers' list is the one this process has, whatever the book holds from before the list.
    const PipelineBook* signatures = pipeline_book_hold();
    for (u32 i = 0; i < signatures->signatures.count; i++) {
        const BookSignature& s = signatures->signatures[i];
        static_samplers_note_signature(signatures->blobs.data + s.offset, s.size);
    }
    pipeline_book_release();
    // Whether a pipeline fails depends on its DXIL (the generation) and the driver.
    u64 what[2] = {shader_cache_generation(), gpu_driver_fingerprint()};
    u64 fingerprint = book_hash(what, sizeof(what));
    WarmSet done = {};
    if (!warm_log_open(shader_cache_folder(), fingerprint, &done)) {
        LOG_I("gpu", "pipeline warm-up: skipped (another sludgemu uses this shader cache)");
        return;
    }
    warm_lists_remove_stale(shader_cache_folder());

    Warmup w = {};
    w.everything = everything;
    w.adapter = device->GetAdapterLuid();
    w.display_name = display_name && display_name[0] ? display_name : L"sludgemu";
    const PipelineBook* book = pipeline_book_hold();
    u32 recorded = book->pipelines.count, recorded_recipes = book->recipes.count;
    u32 recorded_dispatched = 0;
    // Filter the book before touching the disk. Check each eligible blob once, after its programs
    // are available, including the actual rectangle geometry shader for recipes that require it.
    for (u32 i = 0; i < recorded; i++)
        recorded_dispatched += (book->pipelines[i].flags & BOOK_DISPATCHED) != 0;
    u32 recorded_undrawn = book->undrawn.count;
    u32* order = (u32*)malloc(
        ((usize)(recorded_dispatched > recorded_recipes ? recorded_dispatched : recorded_recipes) + 1) *
        sizeof(u32));
    // The compute pipelines a dispatch used, the longest to create first.
    u32 ordered_compute = order ? book_warm_order(book, &done, order) : 0;
    BookPipeline* entries = (BookPipeline*)malloc(((usize)ordered_compute + 1) * sizeof(BookPipeline));
    if (!entries)
        ordered_compute = 0;
    for (u32 i = 0; i < ordered_compute; i++)
        entries[i] = book->pipelines[order[i]];
    w.entries = entries;
    u32 ordered_recipes = order ? book_recipe_warm_order(book, &done, order) : 0;
    w.recipes = (BookRecipe*)malloc(((usize)ordered_recipes + 1) * sizeof(BookRecipe));
    if (!w.recipes)
        ordered_recipes = 0;
    for (u32 i = 0; i < ordered_recipes; i++)
        w.recipes[i] = book->recipes[order[i]];
    // The compute pipelines no run dispatched: large ones hold a queue for seconds each when the title does
    // come to them (a time of day, an effect), and a start meets many new ones. Only the store gets them.
    u32 ordered_rest = 0;
    BookPipeline* rest = nullptr;
    u32* rest_order = (u32*)malloc(((usize)recorded + 1) * sizeof(u32));
    if (rest_order)
        ordered_rest = book_warm_order(book, &done, rest_order, true);
    if (ordered_rest)
        rest = (BookPipeline*)malloc((usize)ordered_rest * sizeof(BookPipeline));
    if (!rest)
        ordered_rest = 0;
    for (u32 i = 0; i < ordered_rest; i++)
        rest[i] = book->pipelines[rest_order[i]];
    free(rest_order);
    // For large programs and root signatures no draw used yet, a pipeline of them: the title's own then takes
    // milliseconds, where a first draw waited up to seconds. Not all of them unless asked to: titles create
    // far more than they draw with, and the driver's cache grows with each.
    u32 ordered_undrawn = 0;
    BookRecipe* undrawn = nullptr;
    u32* undrawn_order = recorded_undrawn ? (u32*)malloc((usize)recorded_undrawn * sizeof(u32)) : nullptr;
    if (undrawn_order)
        ordered_undrawn = book_undrawn_warm_order(book, &done, undrawn_order, !everything);
    if (ordered_undrawn)
        undrawn = (BookRecipe*)malloc((usize)ordered_undrawn * sizeof(BookRecipe));
    if (!undrawn)
        ordered_undrawn = 0;
    for (u32 i = 0; i < ordered_undrawn; i++)
        undrawn[i] = book->undrawn[undrawn_order[i]];
    free(undrawn_order);
    pipeline_book_release();
    free(order);
    done.ids.release();
    if (!ordered_compute && !ordered_recipes && !ordered_rest && !ordered_undrawn) {
        if (recorded || recorded_recipes)
            LOG_I("gpu",
                  "pipeline warm-up: nothing eligible to warm (%u dispatched compute of %u recorded, "
                  "%u drawn graphics)",
                  recorded_dispatched, recorded, recorded_recipes);
        free(entries);
        free(w.recipes);
        shader_programs_shrink_dxil();
        return; // the warm log stays open: the title's process notes the pipelines it makes
    }
    LOG_I("gpu",
          "pipeline warm-up: %u dispatched compute, %u drawn graphics, %u never dispatched compute and %u "
          "never drawn graphics pipelines to check/warm",
          ordered_compute, ordered_recipes, ordered_rest, ordered_undrawn);

    QueryPerformanceFrequency(&w.frequency);
    QueryPerformanceCounter(&w.start);
    shader_cache_warm_begin();
    g_warmup = &w;
    w.window = create_window();
    bool open = true;
    w.ui_sets = (ordered_compute ? 1u : 0) + (ordered_recipes ? 1u : 0) + (ordered_rest ? 1u : 0) +
                (ordered_undrawn ? 1u : 0);
    w.dispatched = true;
    if (ordered_compute) {
        begin_ui_set(&w, WarmUiSet::DispatchedCompute);
        open = run_phase(&w, exe_path, ordered_compute, recorded_dispatched);
    }
    w.dispatched = false;
    w.cut_from_ms = elapsed_ms(&w);
    // Graphics pipelines immediately after dispatched compute: what isn't made goes on in the next run.
    if (open && ordered_recipes && !w.out_of_time) {
        w.graphics = true;
        begin_ui_set(&w, WarmUiSet::DrawnGraphics);
        open = run_phase(&w, exe_path, ordered_recipes, recorded_recipes);
    }
    WarmCounts c = w.counts[0];
    u32 recipes_left_out = w.graphics ? 0 : ordered_recipes;
    if (open && ordered_rest && !w.out_of_time) {
        w.graphics = false;
        w.entries = rest;
        w.counts[0] = {};
        begin_ui_set(&w, WarmUiSet::UnusedCompute);
        open = run_phase(&w, exe_path, ordered_rest, recorded - recorded_dispatched);
        add_counts(&c, w.counts[0]);
    }
    WarmCounts g = w.counts[1];
    BookRecipe* drawn = w.recipes;
    if (open && ordered_undrawn && !w.out_of_time) {
        w.graphics = true;
        w.recipes = undrawn;
        w.counts[1] = {};
        begin_ui_set(&w, WarmUiSet::UnusedGraphics);
        open = run_phase(&w, exe_path, ordered_undrawn, recorded_undrawn);
        add_counts(&g, w.counts[1]);
    }
    pipeline_store_warm_prefix_end();
    free(entries);
    free(drawn);
    free(undrawn);
    free(rest);
    shader_cache_warm_end();
    if (c.count || c.reused || c.skipped || g.count || g.reused || g.skipped)
        LOG_I("gpu",
              "pipeline warm-up: compute %u made (%u reused), %u failed, %u skipped, %u for next run, %u "
              "left; graphics %u made (%u reused), %u failed, %u skipped, %u for next run, %u left (%u not "
              "started); %.1f s",
              c.made, c.reused, c.bad, c.skipped, c.later, c.count - c.finished, g.made, g.reused, g.bad,
              g.skipped, g.later, g.count - g.finished, recipes_left_out,
              (f64)elapsed_ms(&w) / 1000.0);
    if (c.unflushed || g.unflushed)
        LOG_I("gpu",
              "pipeline warm-up: dropped %u compute and %u graphics unflushed cache-key stubs from "
              "terminated helpers (retried next run)",
              c.unflushed, g.unflushed);
    if (open && w.device_behind)
        gpu_reopen_device();
    shader_programs_shrink_dxil();
    if (open && !w.out_of_time && gpu_device()) {
        prepare_live(&w);
        open = !w.closed;
    }
    if (w.window)
        DestroyWindow(w.window);
    g_warmup = nullptr;
    if (!open) {
        LOG_I("gpu", "pipeline warm-up: window closed; quitting");
        log_shutdown();
        ExitProcess(0);
    }
}
