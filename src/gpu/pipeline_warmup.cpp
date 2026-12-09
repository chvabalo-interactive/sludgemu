#include "gpu/pipeline_warmup.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>

#include "common/log.h"
#include "gpu/code_store.h"
#include "gpu/gpu.h"
#include "gpu/pipeline_book.h"
#include "gpu/pipeline_store.h"
#include "gpu/shader_cache.h"
#include "gpu/shader_programs.h"
#include "gpu/shader_schedule.h"
#include "gpu/static_samplers.h"
#include "gpu/warm_pool.h"

#define WARM_BATCH                40          // pipelines per helper: then it ends, giving back the compiler's memory
#define WARM_SILENCE_MS           (120 * 1000) // a helper this long on one pipeline is taken for hung
#define WARM_RECYCLE_MS           (30 * 1000) // cleanly recycle helpers periodically so driver caches flush
#define WARM_STOP_DRAIN_MS        (25 * 1000) // let in-flight helpers finish and flush caches on timeout stop
#define WARM_STUB_MAX_BYTES       4096u       // small cache-key stubs dropped if a helper dies before flushing
#define WARM_SHOW_AFTER_MS        1000
// The longest the title waits for the warm-up. After a translator change every pipeline is new to the driver,
// which takes about an hour on a laptop to make them all: past this the title starts, making what it needs
// itself, and the next run's warm-up goes on with the rest. Pipelines earlier runs dispatched go first
// (book_warm_order), so the wait is spent on those the title is known to need.
#define WARM_TITLE_WAIT_MS        (180 * 1000)
#define WARM_COMMIT_HEADROOM      GiB(3) // keep 3 GiB RAM & commit free before starting another helper
#define WARM_COMPILE_COMMIT_LIMIT GiB(3) // cap runaway driver shader compiles in a helper process
// Estimated steady-state RAM per helper: compute helpers average ~0.75-1.15 GiB WS (capped at 3 GiB by
// WARM_COMPILE_COMMIT_LIMIT and gated live by WARM_COMMIT_HEADROOM); 2 GiB caps compute warm-up at ~3 helpers
// on 16 GiB hosts to avoid AMD driver contention; graphics helpers use less (~0.4-0.6 GiB).
#define WARM_MEMORY_PER_HELPER_COMPUTE  GiB(2)
#define WARM_MEMORY_PER_HELPER_GRAPHICS GiB(1)

// What became of one phase's pipelines.
struct WarmCounts {
    u32 count; // handed to the helpers
    u32 finished, made, bad, skipped, later, unflushed;
};

// Compute pipelines are made first (dispatches wait until theirs are made), then graphics pipelines (draws
// skip what isn't made, showing stale memory meanwhile): a phase each, with the same steps.
struct Warmup {
    bool graphics;         // the phase running
    BookPipeline* entries; // compute pipelines, in the order handed out (list order)
    BookRecipe* recipes;   // graphics pipelines, the same
    WarmCounts counts[2];  // compute, graphics
    u32 dispatched, dispatched_done; // compute: known-dispatched pipelines handed to helpers and finished
    // Compute pipelines earlier runs dispatched whose compile went past the helpers' commit cap: the title
    // makes them anyway, in its own process mid-frame, so they are tried again after the others, one at a
    // time without the cap (their indices into `entries`). `solo` set during that pass.
    u32* again;
    u32 again_count;
    bool solo;
    // Translating the programs this generation's shader cache lacks, before any pipeline is made.
    bool translating;
    u32 programs, programs_done;
    LARGE_INTEGER start, frequency;
    // The progress window.
    HWND window;
    bool shown;
    bool closed;
    bool out_of_time; // WARM_TITLE_WAIT_MS passed: the helpers are ended, the title starts
    u32 title_finished; // the progress the window shows (on_tick)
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

static const WarmCounts& phase(const Warmup* w) {
    return w->counts[w->graphics];
}

static void progress_text(const Warmup* w, wchar_t* out, usize size, bool with_name) {
    u32 done = w->translating ? w->programs_done : phase(w).finished;
    u32 count = w->translating ? w->programs : phase(w).count;
    if (with_name)
        _snwprintf(out, size, L"%s - %s shaders %u/%u", w->display_name,
                   w->translating ? L"translating" : L"preparing", done, count);
    else
        _snwprintf(out, size, L"%s shaders: %u of %u", w->translating ? L"Translating" : L"Preparing", done,
                   count);
    out[size - 1] = 0;
}

static LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CLOSE:
        // Quitting: noted here, acted on once the helpers are stopped.
        if (g_warmup)
            g_warmup->closed = true;
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(hwnd, &ps);
        RECT r;
        GetClientRect(hwnd, &r);
        FillRect(dc, &r, (HBRUSH)(COLOR_WINDOW + 1));
        if (g_warmup) {
            wchar_t text[128];
            progress_text(g_warmup, text, ARRAY_COUNT(text), false);
            SetBkMode(dc, TRANSPARENT);
            SelectObject(dc, GetStockObject(DEFAULT_GUI_FONT));
            DrawTextW(dc, text, -1, &r, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        }
        EndPaint(hwnd, &ps);
        return 0;
    }
    default:
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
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
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT r = {0, 0, MulDiv(560, (int)dpi, 96), MulDiv(96, (int)dpi, 96)};
    AdjustWindowRectEx(&r, style, FALSE, 0);
    int width = r.right - r.left, height = r.bottom - r.top;
    RECT work;
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    return CreateWindowExW(0, wc.lpszClassName, L"", style, work.left + (work.right - work.left - width) / 2,
                           work.top + (work.bottom - work.top - height) / 2, width, height, nullptr, nullptr,
                           wc.hInstance, nullptr);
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

static void on_done(void* context, u32 index, WarmStatus status, u32 ms) {
    Warmup* w = (Warmup*)context;
    WarmCounts& c = w->counts[w->graphics];
    u64 id = 0, program = 0, pixel = 0;
    if (w->graphics) {
        id = book_recipe_id(w->recipes[index]);
        program = w->recipes[index].programs[0];
        pixel = w->recipes[index].programs[1];
    } else {
        id = book_entry_id(w->entries[index]);
        program = w->entries[index].program;
    }
    if (status == WARM_TOO_MUCH_MEMORY && !w->graphics && !w->solo && w->again &&
        (w->entries[index].flags & BOOK_DISPATCHED)) {
        w->again[w->again_count++] = index; // not finished: the solo pass makes it
        return;
    }
    c.finished++;
    if (!w->graphics && (w->entries[index].flags & BOOK_DISPATCHED))
        w->dispatched_done++;
    if (status == WARM_MADE) {
        c.made++; // kept in the pipeline store by the helper
        pipeline_store_note(id);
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
        // The helper's device was lost or out of memory: nothing known about the pipeline, tried again
        // next run (a new helper goes on with the rest).
        if (c.later++ == 0)
            LOG_W("gpu",
                  "pipeline warm-up: a helper process lost its device or ran out of memory on %016llx "
                  "(program %016llx); its pipeline is tried again next run",
                  (unsigned long long)id, (unsigned long long)program);
    } else if (status == WARM_NO_PROGRAM) {
        // Not in the shader cache (deleted, or never stored): the title translates it again, and later
        // runs try again.
        if (c.skipped++ == 0)
            LOG_W("gpu",
                  "pipeline warm-up: a program of %016llx %016llx is missing from the shader cache; "
                  "skipped",
                  (unsigned long long)program, (unsigned long long)pixel);
    } else {
        c.bad++;
        warm_log_append(id, WARM_OUTCOME_BAD);
        LOG_W("gpu",
              "pipeline warm-up: %s pipeline of programs %016llx %016llx not made (%s); not tried again for "
              "this driver",
              w->graphics ? "graphics" : "compute", (unsigned long long)program, (unsigned long long)pixel,
              status_name(status));
    }
}

static void on_unflushed(void* context, u32 index) {
    Warmup* w = (Warmup*)context;
    WarmCounts& c = w->counts[w->graphics];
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
    if (w->window) {
        if (!w->shown && elapsed_ms(w) >= WARM_SHOW_AFTER_MS) {
            ShowWindow(w->window, SW_SHOWNORMAL);
            w->shown = true;
            w->title_finished = ~0u;
        }
        // What the window shows changes with the count and with the phase.
        u32 progress = (w->graphics ? 0x80000000u : 0) | (w->translating ? 0x40000000u : 0) |
                       (w->translating ? w->programs_done : phase(w).finished);
        if (w->shown && w->title_finished != progress) {
            wchar_t title[256];
            progress_text(w, title, ARRAY_COUNT(title), true);
            SetWindowTextW(w->window, title);
            InvalidateRect(w->window, nullptr, FALSE);
            w->title_finished = progress;
        }
    }
    // Translating compute programs and making compute pipelines earlier runs dispatched aren't cut short:
    // the title's dispatches wait for them (and large ones can exceed title GPU watchdogs). Graphics
    // programs and undispatched compute pipelines are cut off at WARM_TITLE_WAIT_MS and continue next run.
    bool must_finish = !w->graphics && (w->translating || w->dispatched_done < w->dispatched);
    if (!must_finish && !w->out_of_time && elapsed_ms(w) >= WARM_TITLE_WAIT_MS) {
        w->out_of_time = true;
        LOG_I("gpu", "pipeline warm-up: the title starts after %u s; the rest waits for the next run",
              elapsed_ms(w) / 1000);
    }
    return !w->closed && !w->out_of_time;
}

// --- the warm-up -------------------------------------------------------------------------------------

// Removes the lists of runs that ended while warming (only the warm log's owner warms: none is in use).
static void remove_stale_lists(const wchar_t* folder) {
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%swarm.*.list", folder);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return;
    do {
        _snwprintf(path, MAX_PATH, L"%s%s", folder, fd.cFileName);
        path[MAX_PATH - 1] = 0;
        DeleteFileW(path);
    } while (FindNextFileW(find, &fd));
    FindClose(find);
}

// A program the warm-up asked for: built from the code store, or nullptr when it couldn't be.
struct WarmProgram {
    u64 key;
    ShaderProgram* program;
};

static ShaderProgram* asked_for(const Array<WarmProgram>& asked, u64 key, bool* found) {
    // After a translator change every program of the book (a few thousand) is asked for: some millions of
    // compares, once per run of a new generation, against seconds of reading and translating them.
    for (u32 i = 0; i < asked.count; i++)
        if (asked[i].key == key) {
            *found = true;
            return asked[i].program;
        }
    *found = false;
    return nullptr;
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

// Where one program of a pipeline stands.
enum ProgramSource : u8 {
    SOURCE_MISSING, // in neither this generation's shader cache nor the code store
    SOURCE_CACHED,  // in this generation's shader cache
    SOURCE_BUILT,   // asked for from the code store: see its program
};

// Makes sure the programs of the running phase's `count` pipelines are in this generation's shader cache,
// translating from the code store what isn't (a new translator build starts with an empty cache, while
// the pipeline book carries over). Pipelines whose programs can't be had are dropped (counted as
// skipped). Returns the pipelines left, compacted in order: none when the window was closed meanwhile
// (`*quit` set), or when the time for the warm-up ran out (graphics programs: the rest wait for the next
// run).
static u32 provide_programs(Warmup* w, u32 count, bool* quit) {
    *quit = false;
    Array<WarmProgram> asked = {};
    // Per pipeline and program.
    ShaderProgram** built = (ShaderProgram**)calloc((usize)count * 2 + 2, sizeof(ShaderProgram*));
    u8* source = (u8*)calloc((usize)count * 2 + 2, 1);
    if (!built || !source) {
        free(built);
        free(source);
        return count; // the helpers skip what the cache lacks, as before
    }
    bool stopped = false;
    for (u32 i = 0; i < count && !stopped; i++) {
        // Thousands of small reads after a translator change: the window keeps answering meanwhile.
        if ((i & 63) == 63 && !on_tick(w)) {
            stopped = true;
            break;
        }
        u64 keys[2];
        u32 sizes[2];
        u32 n = item_programs(w, i, keys, sizes);
        for (u32 k = 0; k < n; k++) {
            u32 at = i * 2 + k;
            if (shader_cache_has(keys[k], sizes[k])) {
                source[at] = SOURCE_CACHED;
                continue;
            }
            bool found;
            built[at] = asked_for(asked, keys[k], &found);
            if (!found) {
                built[at] = program_from_store(keys[k], sizes[k]);
                asked.push({keys[k], built[at]});
            }
            source[at] = built[at] ? SOURCE_BUILT : SOURCE_MISSING;
        }
    }
    u32 translating = 0;
    for (u32 i = 0; i < asked.count; i++)
        translating += asked[i].program != nullptr;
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
            for (u32 i = 0; i < asked.count; i++) {
                ShaderProgram* p = asked[i].program;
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
                break;
            }
            // Blocked on one, as a title thread would be: a compile put aside for want of commit is then
            // admitted (one at a time). Briefly, to keep the window answering; a deadline passed here is
            // no draw's budget (compute programs ignore it anyway).
            if (shader_program_wait(next, shader_wait_now_us() + 100 * 1000) == SHADER_WAIT_LATE)
                next->wait_ran_out = false;
        }
        w->translating = false;
    }
    *quit = w->closed;
    u32 kept = 0, missing = 0, failed = 0, late = 0;
    for (u32 i = 0; i < count && !stopped; i++) {
        u64 keys[2];
        u32 sizes[2];
        u32 n = item_programs(w, i, keys, sizes);
        bool ready = true, any_failed = false, any_late = false;
        for (u32 k = 0; k < n; k++) {
            u32 at = i * 2 + k;
            const ShaderProgram* p = built[at];
            bool ok = source[at] == SOURCE_CACHED || (p && p->state == PROGRAM_READY);
            ready &= ok;
            any_failed |= !ok && p && p->state == PROGRAM_FAILED;
            any_late |= !ok && p && p->state != PROGRAM_FAILED;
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
        for (u32 i = 0; i < asked.count; i++) {
            const ShaderProgram* p = asked[i].program;
            programs_ready += p && p->state == PROGRAM_READY;
            programs_failed += p && p->state == PROGRAM_FAILED;
        }
        LOG_I("gpu", "pipeline warm-up: %u programs translated in %.1f s, %u failed", programs_ready,
              (f64)(end.QuadPart - start.QuadPart) / (f64)frequency.QuadPart, programs_failed);
    }
    const char* kind = w->graphics ? "graphics" : "compute";
    if (missing)
        LOG_W("gpu",
              "pipeline warm-up: %u %s pipelines skipped: their programs are neither in this generation's "
              "shader cache nor in the code store (the title translates them when it creates them)",
              missing, kind);
    if (failed)
        LOG_W("gpu", "pipeline warm-up: %u %s pipelines skipped: their programs failed to translate", failed,
              kind);
    if (late)
        LOG_W("gpu", "pipeline warm-up: %u %s pipelines skipped: their programs weren't translated in time",
              late, kind);
    w->counts[w->graphics].skipped += missing + failed + late;
    if (stopped && !w->closed)
        LOG_I("gpu",
              "pipeline warm-up: out of time while %s %s programs; their pipelines wait for the next run",
              translating ? "translating" : "looking up", kind);
    asked.release();
    free(built);
    free(source);
    return stopped ? 0 : kept;
}

// The rectangle list geometry shader a recipe's pipeline needs (a vertex pipeline drawn as rectangle
// lists), from its vertex program in this generation's shader cache: compiled here, where the shader
// workers run, for the helpers. `*needed` false for the others. nullptr if it can't be had.
static const D3D12_SHADER_BYTECODE* recipe_geometry(const BookRecipe& r, bool* needed) {
    *needed = r.outputs.rect_list && !(r.flags & RECIPE_MESH);
    if (!*needed)
        return nullptr;
    ShaderBinary vs;
    if (!shader_cache_load(r.programs[0], r.code_sizes[0], &vs))
        return nullptr;
    u32 mask = vs.vs_param_mask;
    shader_binary_free(&vs);
    return shader_rect_list_gs(mask);
}

// Writes the helpers' list of the phase's first `count` pipelines (w->entries or w->recipes, `geometry` per
// recipe) to w->list_path, with the root signatures from the book (which only grows: what was ordered is
// there). `*dispatched` counts the compute pipelines earlier runs dispatched. False, logged, if it can't be
// written.
static bool write_phase_list(Warmup* w, ID3D12Device* device, const D3D12_SHADER_BYTECODE* const* geometry,
                             u32 count, u32* dispatched) {
    const char* kind = w->graphics ? "graphics" : "compute";
    *dispatched = 0;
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
            *dispatched += (p.flags & BOOK_DISPATCHED) != 0;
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
                                  device->GetAdapterLuid(), list, count);
    if (!listed)
        LOG_W("gpu", "pipeline warm-up: cannot write its list (error %lu); %s pipelines skipped", GetLastError(),
              kind);
    pipeline_book_release();
    free(list);
    return listed;
}

// Makes the `count` pipelines of w->list_path in up to `processes` helpers, each held to `commit_limit` of
// compile commit (0: uncapped); outcomes go to on_done. Deletes the list after.
static void run_pool(Warmup* w, const wchar_t* exe_path, u32 count, u32 processes, u64 commit_limit) {
    WarmPool pool = {};
    pool.exe = exe_path;
    pool.list = w->list_path;
    pool.count = count;
    pool.processes = processes;
    pool.batch = WARM_BATCH;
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
    warm_pool_run(pool);
    DeleteFileW(w->list_path);
}

// Runs the phase w->graphics names over its `count` pipelines (of `recorded` in the book): programs
// provided, the list written, the helpers run. False when the window was closed.
static bool run_phase(Warmup* w, ID3D12Device* device, const wchar_t* exe_path, u32 count, u32 recorded) {
    bool quit = false;
    count = provide_programs(w, count, &quit);
    if (quit)
        return false;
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
            const D3D12_SHADER_BYTECODE* gs = recipe_geometry(w->recipes[i], &needed);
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

    u32 dispatched = 0;
    bool listed = write_phase_list(w, device, geometry, count, &dispatched);
    free(geometry);
    if (!listed)
        return !w->closed;

    // As many helpers as shader workers: nothing else runs before the title. Bounded by per-phase
    // steady-state RAM per helper over available RAM less a quarter kept for the system, with live
    // WARM_COMMIT_HEADROOM gating in warm_pool_run() before each helper starts.
    ShaderSchedule schedule = shader_programs_schedule();
    u32 processes = schedule.workers;
    MEMORYSTATUSEX memory = {sizeof(memory)};
    if (GlobalMemoryStatusEx(&memory)) {
        u64 reserve = memory.ullTotalPhys / 4;
        u64 spare = memory.ullAvailPhys > reserve ? memory.ullAvailPhys - reserve : 0;
        u64 per_helper = w->graphics ? WARM_MEMORY_PER_HELPER_GRAPHICS : WARM_MEMORY_PER_HELPER_COMPUTE;
        if (spare / per_helper < processes)
            processes = (u32)(spare / per_helper);
    }
    if (processes > count)
        processes = count;
    if (processes == 0)
        processes = 1;
    if (!w->graphics) {
        w->dispatched = dispatched;
        w->dispatched_done = 0;
        w->again = (u32*)malloc(((usize)count + 1) * sizeof(u32));
        w->again_count = 0;
    }
    w->counts[w->graphics].count = count;
    if (w->graphics)
        LOG_I("gpu",
              "pipeline warm-up: making %u of %u recorded graphics pipelines for this driver in %u helper "
              "processes",
              count, recorded, processes);
    else
        LOG_I("gpu",
              "pipeline warm-up: making %u of %u recorded compute pipelines (%u dispatched before) for this "
              "driver in %u helper processes",
              count, recorded, dispatched, processes);
    run_pool(w, exe_path, count, processes, WARM_COMPILE_COMMIT_LIMIT);

    // The dispatched pipelines past the cap: one helper makes them one at a time, uncapped (the commit
    // headroom still holds it back while the system lacks the commit).
    if (w->again_count && !w->closed) {
        u32 n = w->again_count;
        for (u32 k = 0; k < n; k++)
            w->entries[k] = w->entries[w->again[k]];
        LOG_I("gpu",
              "pipeline warm-up: %u compute pipeline(s) the title dispatched went past the helpers' commit cap; "
              "made again one at a time without it",
              n);
        w->solo = true;
        if (write_phase_list(w, device, nullptr, n, &dispatched))
            run_pool(w, exe_path, n, 1, 0);
        w->solo = false;
    }
    free(w->again);
    w->again = nullptr;
    w->again_count = 0;
    return !w->closed;
}

static int compare_untimed_size(const void* a, const void* b) {
    const BookPipeline* x = (const BookPipeline*)a;
    const BookPipeline* y = (const BookPipeline*)b;
    if (x->code_size != y->code_size)
        return x->code_size < y->code_size ? -1 : 1;
    if (x->identity != y->identity)
        return x->identity < y->identity ? -1 : 1;
    return x->signature < y->signature ? -1 : x->signature > y->signature;
}

void pipeline_warmup_run(const wchar_t* display_name, const wchar_t* exe_path) {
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
    remove_stale_lists(shader_cache_folder());

    Warmup w = {};
    w.display_name = display_name && display_name[0] ? display_name : L"sludgemu";
    const PipelineBook* book = pipeline_book_hold();
    u32 recorded = book->pipelines.count, recorded_recipes = book->recipes.count;
    // Made: the pipeline store holds them (besides the failures the warm log lists, never tried again).
    for (u32 i = 0; i < recorded; i++) {
        u64 id = book_entry_id(book->pipelines[i]);
        if (pipeline_store_has(id))
            done.ids.push(id);
    }
    for (u32 i = 0; i < recorded_recipes; i++) {
        u64 id = book_recipe_id(book->recipes[i]);
        if (pipeline_store_has(id))
            done.ids.push(id);
    }
    warm_set_sort(&done);
    u32* order =
        (u32*)malloc(((usize)(recorded > recorded_recipes ? recorded : recorded_recipes) + 1) * sizeof(u32));
    u32 ordered = order ? book_warm_order(book, &done, order) : 0;
    w.entries = (BookPipeline*)malloc(((usize)ordered + 1) * sizeof(BookPipeline));
    if (!w.entries)
        ordered = 0;
    for (u32 i = 0; i < ordered; i++)
        w.entries[i] = book->pipelines[order[i]];
    // Keep dispatched and previously timed compute pipelines in book_warm_order; sort the trailing
    // undispatched untimed slice smallest-first so thousands of fast shaders aren't trapped behind
    // huge undispatched shaders.
    u32 untimed = 0;
    while (untimed < ordered &&
           ((w.entries[untimed].flags & BOOK_DISPATCHED) || w.entries[untimed].driver_ms != 0))
        untimed++;
    if (ordered - untimed > 1)
        qsort(w.entries + untimed, ordered - untimed, sizeof(BookPipeline), compare_untimed_size);
    u32 ordered_recipes = order ? book_recipe_warm_order(book, &done, order) : 0;
    w.recipes = (BookRecipe*)malloc(((usize)ordered_recipes + 1) * sizeof(BookRecipe));
    if (!w.recipes)
        ordered_recipes = 0;
    for (u32 i = 0; i < ordered_recipes; i++)
        w.recipes[i] = book->recipes[order[i]];
    pipeline_book_release();
    free(order);
    done.ids.release();
    if (!ordered && !ordered_recipes) {
        if (recorded || recorded_recipes)
            LOG_I("gpu",
                  "pipeline warm-up: all %u recorded compute and %u graphics pipelines are made for this "
                  "driver",
                  recorded, recorded_recipes);
        free(w.entries);
        free(w.recipes);
        return; // the warm log stays open: the title's process notes the pipelines it makes
    }

    QueryPerformanceFrequency(&w.frequency);
    QueryPerformanceCounter(&w.start);
    g_warmup = &w;
    w.window = create_window();
    bool open = true;
    if (ordered)
        open = run_phase(&w, device, exe_path, ordered, recorded);
    // Graphics pipelines in the time left: what isn't made goes on in the next run's warm-up.
    if (open && ordered_recipes && !w.out_of_time) {
        w.graphics = true;
        open = run_phase(&w, device, exe_path, ordered_recipes, recorded_recipes);
    }
    if (w.window)
        DestroyWindow(w.window);
    g_warmup = nullptr;
    free(w.entries);
    free(w.recipes);
    const WarmCounts& c = w.counts[0];
    const WarmCounts& g = w.counts[1];
    if (c.count || c.skipped || g.count || g.skipped)
        LOG_I(
            "gpu",
            "pipeline warm-up: compute pipelines %u made, %u failed, %u skipped (no program to make them "
            "from), %u for next run (device lost or out of memory), %u left; graphics pipelines %u made, %u "
            "failed, %u skipped, %u for next run, %u left (%u not started); %.1f s",
            c.made, c.bad, c.skipped, c.later, c.count - c.finished, g.made, g.bad, g.skipped, g.later,
            g.count - g.finished, w.graphics ? 0 : ordered_recipes, (f64)elapsed_ms(&w) / 1000.0);
    if (c.unflushed || g.unflushed)
        LOG_I("gpu",
              "pipeline warm-up: dropped %u compute and %u graphics unflushed cache-key stubs from terminated "
              "helpers (retried next run)",
              c.unflushed, g.unflushed);
    if (open && (c.made || g.made))
        gpu_reopen_device();
    if (!open) {
        LOG_I("gpu", "pipeline warm-up: window closed; quitting");
        log_shutdown();
        ExitProcess(0);
    }
}
