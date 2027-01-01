#include "gpu/warm_pool.h"

#include <windows.h>
#include <psapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "gpu/graphics_pipeline.h"
#include "gpu/pipeline_store.h"
#include "gpu/shader_cache.h"
#include "gpu/static_samplers.h"

// --- the list ----------------------------------------------------------------------------------------

#define LIST_MAGIC  0x4c574c53u // "SLWL"
#define LIST_FORMAT 3u
#define LIST_MAX    (64u << 20)
#define LIST_ALIGN  8 // every part starts aligned: entries are read in place

struct ListHeader {
    u32 magic;
    u32 format;
    u64 generation;
    u32 luid_low;
    s32 luid_high;
    u32 count;
    u32 root_chars; // the shader cache root follows, without a terminator
};

// Then per entry: an EntryHead, the signature, and for graphics pipelines a GraphicsTail and the geometry
// shader, each part padded to LIST_ALIGN. Written and read by the same executable: plain structures.
struct EntryHead {
    u64 key;
    u64 program;
    u32 code_size;
    u32 signature_size;
    u32 graphics;      // a GraphicsTail follows the signature
    u32 geometry_size; // graphics: the geometry shader's bytes follow the tail
};

struct GraphicsTail {
    u64 pixel_program;
    u32 pixel_code_size;
    u32 mesh;
    PipelineOutputs outputs;
    PipelineFixedState fixed;
};

static_assert(sizeof(ListHeader) == 32, "warm list header layout");
static_assert(sizeof(EntryHead) % LIST_ALIGN == 0 && sizeof(GraphicsTail) % LIST_ALIGN == 0,
              "warm list parts stay aligned");

static usize padded(usize size) {
    return ALIGN_UP(size, (usize)LIST_ALIGN);
}

static usize entry_bytes(u32 signature_size, bool graphics, u32 geometry_size) {
    usize size = sizeof(EntryHead) + padded(signature_size);
    if (graphics)
        size += sizeof(GraphicsTail) + padded(geometry_size);
    return size;
}

bool warm_list_write(const wchar_t* path, const wchar_t* cache_root, u64 generation, LUID adapter,
                     const WarmListEntry* entries, u32 count) {
    ListHeader h = {LIST_MAGIC,
                    LIST_FORMAT,
                    generation,
                    adapter.LowPart,
                    adapter.HighPart,
                    count,
                    (u32)wcslen(cache_root)};
    usize first = padded(sizeof(h) + h.root_chars * sizeof(wchar_t));
    usize size = first;
    for (u32 i = 0; i < count; i++)
        size += entry_bytes(entries[i].signature_size, entries[i].fixed != nullptr,
                            entries[i].fixed ? entries[i].geometry_size : 0);
    if (size > LIST_MAX)
        return false;
    u8* data = (u8*)calloc(1, size); // padding zero
    if (!data)
        return false;
    memcpy(data, &h, sizeof(h));
    memcpy(data + sizeof(h), cache_root, h.root_chars * sizeof(wchar_t));
    u8* at = data + first;
    for (u32 i = 0; i < count; i++) {
        const WarmListEntry& e = entries[i];
        EntryHead head = {e.key,
                          e.program,
                          e.code_size,
                          e.signature_size,
                          e.fixed ? 1u : 0u,
                          e.fixed ? e.geometry_size : 0u};
        memcpy(at, &head, sizeof(head));
        at += sizeof(head);
        memcpy(at, e.signature, e.signature_size);
        at += padded(e.signature_size);
        if (!e.fixed)
            continue;
        GraphicsTail tail;
        memset(&tail, 0, sizeof(tail));
        tail.pixel_program = e.pixel_program;
        tail.pixel_code_size = e.pixel_code_size;
        tail.mesh = e.mesh;
        tail.outputs = e.outputs;
        tail.fixed = *e.fixed;
        memcpy(at, &tail, sizeof(tail));
        at += sizeof(tail);
        if (head.geometry_size)
            memcpy(at, e.geometry, head.geometry_size);
        at += padded(head.geometry_size);
    }
    HANDLE f = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    DWORD written = 0;
    bool ok =
        f != INVALID_HANDLE_VALUE && WriteFile(f, data, (DWORD)size, &written, nullptr) && written == size;
    if (f != INVALID_HANDLE_VALUE)
        CloseHandle(f);
    free(data);
    return ok;
}

bool warm_list_read(const wchar_t* path, WarmList* list) {
    memset(list, 0, sizeof(*list));
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    LARGE_INTEGER size;
    DWORD read = 0;
    // malloc'ed: aligned for every part, read in place.
    bool ok = GetFileSizeEx(f, &size) && size.QuadPart >= (LONGLONG)sizeof(ListHeader) &&
              size.QuadPart <= LIST_MAX && (list->data = (u8*)malloc((usize)size.QuadPart)) != nullptr &&
              ReadFile(f, list->data, (DWORD)size.QuadPart, &read, nullptr) && read == (DWORD)size.QuadPart;
    CloseHandle(f);
    if (!ok) {
        warm_list_free(list);
        return false;
    }
    list->size = (usize)size.QuadPart;
    ListHeader h;
    memcpy(&h, list->data, sizeof(h));
    usize at = padded(sizeof(h) + (usize)h.root_chars * sizeof(wchar_t));
    if (h.magic != LIST_MAGIC || h.format != LIST_FORMAT || h.root_chars == 0 || h.root_chars >= MAX_PATH ||
        at > list->size || h.count > list->size / sizeof(EntryHead) ||
        !(list->offsets = (u32*)malloc((usize)h.count * sizeof(u32) + 4))) {
        warm_list_free(list);
        return false;
    }
    list->generation = h.generation;
    list->adapter.LowPart = h.luid_low;
    list->adapter.HighPart = h.luid_high;
    list->count = h.count;
    memcpy(list->root, list->data + sizeof(h), h.root_chars * sizeof(wchar_t));
    list->root[h.root_chars] = 0;
    for (u32 i = 0; i < h.count; i++) {
        EntryHead head;
        if (list->size - at < sizeof(EntryHead)) {
            warm_list_free(list);
            return false;
        }
        memcpy(&head, list->data + at, sizeof(head));
        bool valid = head.signature_size && head.signature_size <= LIST_MAX && head.geometry_size <= LIST_MAX;
        usize bytes = valid ? entry_bytes(head.signature_size, head.graphics != 0, head.geometry_size) : 0;
        if (!valid || bytes > list->size - at) {
            warm_list_free(list);
            return false;
        }
        list->offsets[i] = (u32)at;
        at += bytes;
    }
    return true;
}

void warm_list_free(WarmList* list) {
    free(list->data);
    free(list->offsets);
    memset(list, 0, sizeof(*list));
}

void warm_list_entry(const WarmList& list, u32 i, WarmListEntry* out) {
    memset(out, 0, sizeof(*out));
    const u8* at = list.data + list.offsets[i];
    const EntryHead* head = (const EntryHead*)at;
    out->key = head->key;
    out->program = head->program;
    out->code_size = head->code_size;
    out->signature = at + sizeof(EntryHead);
    out->signature_size = head->signature_size;
    if (!head->graphics)
        return;
    const GraphicsTail* tail = (const GraphicsTail*)(at + sizeof(EntryHead) + padded(head->signature_size));
    out->fixed = &tail->fixed;
    out->outputs = tail->outputs;
    out->mesh = tail->mesh != 0;
    out->pixel_program = tail->pixel_program;
    out->pixel_code_size = tail->pixel_code_size;
    out->geometry = head->geometry_size ? (const u8*)(tail + 1) : nullptr;
    out->geometry_size = head->geometry_size;
}

// --- the protocol ------------------------------------------------------------------------------------
//
// The parent writes an entry index (u32) per pipeline; the helper replies to each. Its first reply, sent
// before it takes any, says whether it can make pipelines at all.

#define HELLO_ENTRY 0xFFFFFFFFu

enum HelloStatus : u32 {
    HELLO_READY,
    HELLO_NO_DEVICE,
    HELLO_OTHER_ADAPTER, // the device isn't on the parent's adapter
    HELLO_BAD_LIST,
    HELLO_NO_CACHE,
};

static const char* hello_reason(u32 status) {
    switch (status) {
    case HELLO_NO_DEVICE:
        return "it has no D3D12 device";
    case HELLO_OTHER_ADAPTER:
        return "its device is on another adapter";
    case HELLO_BAD_LIST:
        return "it cannot read the list";
    case HELLO_NO_CACHE:
        return "it cannot open the shader cache";
    default:
        return "unknown status";
    }
}

struct Reply {
    u32 entry;
    u32 status; // WarmStatus, or HelloStatus for the hello
    u32 ms;
};

// --- the pool ----------------------------------------------------------------------------------------

#define WARM_MAX_HELPER_THREADS 24u // SHADER_MAX_WORKERS

static u32 clamped_helper_threads(u32 threads) {
    if (threads <= 1)
        return 1;
    return threads > WARM_MAX_HELPER_THREADS ? WARM_MAX_HELPER_THREADS : threads;
}

struct Helper {
    HANDLE process; // nullptr: the slot is free
    HANDLE pipe;    // our end (overlapped)
    HANDLE read_event;
    OVERLAPPED read;
    Reply reply;
    u32 received; // bytes of `reply` read
    bool ready;       // said hello
    bool stopped;     // terminated by us (silent too long or exceeded compile_commit_limit)
    bool mem_stopped; // terminated because compile_commit_limit was exceeded
    bool terminated;  // TerminateProcess was called on this helper
    bool closing;     // given its batch: the pipe is closed, waiting for it to end
    u32 inflight[WARM_MAX_HELPER_THREADS];
    u64 inflight_since[WARM_MAX_HELPER_THREADS];
    u32 inflight_count;
    u32 given;        // entries handed to it
    u64 since;        // GetTickCount64 at its start or last state change
    u64 started_at;   // GetTickCount64 when it said hello
    u64 commit_at_hello; // its commit when it said hello, before its first pipeline
    u32* made_entries;   // entries this helper reported WARM_MADE since starting
    u32 made_count;
    u32 made_cap;
    u64 cpu_time;        // its CPU time (100 ns units) at cpu_at
    u64 cpu_at;          // GetTickCount64 of the last CPU time sample, 0 before the first
    bool compiling;      // used at least a quarter of a core over the last sample window
};

struct Pool {
    const WarmPool* desc;
    Helper helpers[MAXIMUM_WAIT_OBJECTS - 1];
    u32 next;       // the next entry to hand out
    u32 started;    // helpers started
    u32 max_processes; // dynamically lowered if the adapter hits its concurrent D3D12 device limit
    bool capped_logged;
    bool any_ready; // a helper said hello
    bool broken;    // a helper couldn't start: no more are started
    bool stopping;  // stopped early (`tick`): helpers are ended, their entries left without an outcome
    u64 stopping_at; // GetTickCount64 when `stopping` was entered
    HANDLE job;
    HANDLE write_event;
    // The largest peak commit rise of any helper beyond its commit at hello.
    u64 compile_commit_peak;
    u32 measured; // helpers that peak was read from
};

static void close_handle(HANDLE* h) {
    if (*h)
        CloseHandle(*h);
    *h = nullptr;
}

// Issues the read of the rest of the helper's next reply. False if the pipe is broken.
static bool start_read(Helper* h) {
    memset(&h->read, 0, sizeof(h->read));
    h->read.hEvent = h->read_event;
    if (ReadFile(h->pipe, (u8*)&h->reply + h->received, sizeof(Reply) - h->received, nullptr, &h->read))
        return true; // done already; the event is set and the next look finds it
    return GetLastError() == ERROR_IO_PENDING;
}

static bool give(Pool* pool, Helper* h, u32 entry) {
    if (h->inflight_count >= WARM_MAX_HELPER_THREADS)
        return false;
    OVERLAPPED w = {};
    w.hEvent = pool->write_event;
    DWORD n = 0;
    // Four bytes into a pipe whose buffer holds thousands: done at once.
    bool ok = WriteFile(h->pipe, &entry, sizeof(entry), nullptr, &w) || GetLastError() == ERROR_IO_PENDING;
    ok = ok && GetOverlappedResult(h->pipe, &w, &n, TRUE) && n == sizeof(entry);
    if (ok) {
        u64 now = GetTickCount64();
        h->inflight[h->inflight_count] = entry;
        h->inflight_since[h->inflight_count] = now;
        h->inflight_count++;
        h->given++;
        h->since = now;
    }
    return ok;
}

// Room for another helper: commit, and RAM (driver compiles use what they commit, and paging them out
// stalls the whole system).
static bool commit_room(u64 headroom) {
    MEMORYSTATUSEX m = {sizeof(m)};
    return !GlobalMemoryStatusEx(&m) || (m.ullAvailPageFile >= headroom && m.ullAvailPhys >= headroom);
}

static volatile long g_warm_pipe_seq = 0;

static bool start_helper(Pool* pool, Helper* h) {
    const WarmPool& d = *pool->desc;
    wchar_t name[96];
    long seq = InterlockedIncrement(&g_warm_pipe_seq);
    _snwprintf(name, ARRAY_COUNT(name), L"\\\\.\\pipe\\sludgemu-warm-%lu-%ld", GetCurrentProcessId(), seq);
    pool->started++;
    memset(h, 0, sizeof(*h));
    h->pipe =
        CreateNamedPipeW(name, PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
                         PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1,
                         4096, 4096, 0, nullptr);
    if (h->pipe == INVALID_HANDLE_VALUE) {
        h->pipe = nullptr;
        LOG_W("gpu", "pipeline warm-up: cannot create a pipe (error %lu)", GetLastError());
        return false;
    }
    SECURITY_ATTRIBUTES inherit = {sizeof(inherit), nullptr, TRUE};
    HANDLE theirs = CreateFileW(name, GENERIC_READ | GENERIC_WRITE, 0, &inherit, OPEN_EXISTING,
                                FILE_FLAG_OVERLAPPED, nullptr);
    h->read_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    // Only their end is inherited, whatever else other threads leave inheritable: a helper holding
    // another one's pipe end would keep that pipe open after we close ours.
    SIZE_T attributes_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attributes_size);
    LPPROC_THREAD_ATTRIBUTE_LIST attributes = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attributes_size);
    bool ok = theirs != INVALID_HANDLE_VALUE && h->read_event && attributes &&
              InitializeProcThreadAttributeList(attributes, 1, 0, &attributes_size);
    if (ok && !UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &theirs,
                                         sizeof(theirs), nullptr, nullptr)) {
        DeleteProcThreadAttributeList(attributes);
        ok = false;
    }
    PROCESS_INFORMATION pi = {};
    if (ok) {
        STARTUPINFOEXW si = {};
        si.StartupInfo.cb = sizeof(si);
        // No standard handles at all (not ours either): the pipe goes by its value on the command line.
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.lpAttributeList = attributes;
        wchar_t command[2 * MAX_PATH + 112];
        u32 threads = clamped_helper_threads(d.helper_threads);
        int pos = _snwprintf(command, ARRAY_COUNT(command), L"\"%s\" --warm-pipelines \"%s\" %llu", d.exe,
                             d.list, (unsigned long long)(uintptr_t)theirs);
        if (pos > 0 && d.dred && (usize)pos < ARRAY_COUNT(command))
            pos += _snwprintf(command + pos, ARRAY_COUNT(command) - (usize)pos, L" --gpu-dred");
        if (pos > 0 && d.alone && (usize)pos < ARRAY_COUNT(command))
            pos += _snwprintf(command + pos, ARRAY_COUNT(command) - (usize)pos, L" --alone");
        if (pos > 0 && threads > 1 && (usize)pos < ARRAY_COUNT(command))
            _snwprintf(command + pos, ARRAY_COUNT(command) - (usize)pos, L" --threads=%u", threads);
        command[ARRAY_COUNT(command) - 1] = 0;
        // Suspended until it is in the job: a helper must never outlive us.
        ok = CreateProcessW(d.exe, command, nullptr, nullptr, TRUE,
                            EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | BELOW_NORMAL_PRIORITY_CLASS |
                                CREATE_NO_WINDOW,
                            nullptr, nullptr, &si.StartupInfo, &pi);
        DeleteProcThreadAttributeList(attributes);
        if (ok && !AssignProcessToJobObject(pool->job, pi.hProcess)) {
            TerminateProcess(pi.hProcess, 1);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
            ok = false;
        }
    }
    DWORD error = GetLastError();
    free(attributes);
    if (theirs != INVALID_HANDLE_VALUE)
        CloseHandle(theirs);
    if (!ok) {
        LOG_W("gpu", "pipeline warm-up: cannot start a helper process (error %lu)", error);
        close_handle(&h->pipe);
        close_handle(&h->read_event);
        return false;
    }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    h->process = pi.hProcess;
    h->since = GetTickCount64();
    if (!start_read(h)) {
        // Broken at once: found as such by the next look.
        SetEvent(h->read_event);
    }
    return true;
}

// Frees the slot once the helper ended (stopping it if it won't).
// Its peak commit beyond the commit it said hello with (the process must still be open).
static void measure_helper(Pool* pool, Helper* h) {
    PROCESS_MEMORY_COUNTERS m = {};
    m.cb = sizeof(m);
    if (!h->ready || !h->given || !K32GetProcessMemoryInfo(h->process, &m, sizeof(m)))
        return;
    u64 above = m.PeakPagefileUsage > h->commit_at_hello ? m.PeakPagefileUsage - h->commit_at_hello : 0;
    if (above > pool->compile_commit_peak)
        pool->compile_commit_peak = above;
    pool->measured++;
}

static void note_made(Helper* h, u32 entry) {
    if (h->made_count == h->made_cap) {
        u32 next = h->made_cap ? h->made_cap * 2 : 64;
        u32* grown = (u32*)realloc(h->made_entries, (usize)next * sizeof(u32));
        if (!grown)
            return;
        h->made_entries = grown;
        h->made_cap = next;
    }
    h->made_entries[h->made_count++] = entry;
}

static void end_helper(Pool* pool, Helper* h) {
    bool clean = false;
    DWORD wait_ms = (h->closing && !h->terminated) ? 5000 : 2000;
    if (WaitForSingleObject(h->process, wait_ms) != WAIT_OBJECT_0) {
        h->terminated = true;
        TerminateProcess(h->process, 1);
        WaitForSingleObject(h->process, 1000);
    } else if (h->closing && !h->terminated) {
        DWORD code = 1;
        clean = GetExitCodeProcess(h->process, &code) && code == 0;
    }
    if (!clean && h->made_count && pool->desc->unflushed) {
        for (u32 i = 0; i < h->made_count; i++)
            pool->desc->unflushed(pool->desc->context, h->made_entries[i]);
    }
    measure_helper(pool, h);
    if (h->pipe)
        CancelIoEx(h->pipe, &h->read);
    close_handle(&h->pipe);
    close_handle(&h->read_event);
    close_handle(&h->process);
    free(h->made_entries);
    h->made_entries = nullptr;
    h->made_count = 0;
    h->made_cap = 0;
}

// Whether a helper whose pipe broke by itself crashed. Ended from outside (its process tree in the task
// manager, a log-off), its exit code is no exception's, and the pipeline it was making is not to blame.
static bool helper_crashed(const Helper* h) {
    DWORD code = 0;
    WaitForSingleObject(h->process, 2000);
    if (!GetExitCodeProcess(h->process, &code) || code == STILL_ACTIVE || code == FATAL_EXIT_CODE)
        return true;
    return code >> 30 == 3 && code != (DWORD)STATUS_CONTROL_C_EXIT;
}

// The helper's pipe broke: it ended, crashed or was stopped.
static void helper_gone(Pool* pool, Helper* h) {
    if (!h->ready && !pool->broken && !pool->stopping) {
        DWORD code = 0;
        WaitForSingleObject(h->process, 2000);
        GetExitCodeProcess(h->process, &code);
        if (h->stopped)
            LOG_W("gpu", "pipeline warm-up: a helper process was stopped: silent for %u s while starting",
                  pool->desc->silence_ms / 1000);
        else
            LOG_W("gpu",
                  "pipeline warm-up: a helper process ended before it could make pipelines (exit code 0x%lx)",
                  code);
        pool->broken = true;
    }
    if (h->inflight_count > 0 && !pool->stopping) {
        // When a single entry was in flight, blame it accurately; when multiple entries shared a
        // multi-threaded small-PSO helper, report WARM_LATER so innocent shaders are never blacklisted.
        WarmStatus st = WARM_LATER;
        if (h->inflight_count == 1)
            st = h->mem_stopped ? WARM_TOO_MUCH_MEMORY
                 : h->stopped   ? WARM_HUNG
                 : helper_crashed(h) ? WARM_LOST
                                     : WARM_LATER;
        for (u32 k = 0; k < h->inflight_count; k++)
            pool->desc->done(pool->desc->context, h->inflight[k], st, 0);
    }
    h->inflight_count = 0;
    end_helper(pool, h);
}

// Hands the helper its next entry (up to helper_threads in flight), or closes its pipe once its batch or
// time slice is done or nothing is left and all in-flight replies have arrived.
static void hand_next(Pool* pool, Helper* h) {
    const WarmPool& d = *pool->desc;
    u32 threads = clamped_helper_threads(d.helper_threads);
    bool time_up = h->given > 0 && d.recycle_ms && (GetTickCount64() - h->started_at >= d.recycle_ms);
    while (!pool->stopping && !time_up && h->given < d.batch && pool->next < d.count &&
           h->inflight_count < threads) {
        if (!give(pool, h, pool->next)) {
            helper_gone(pool, h);
            return;
        }
        pool->next++;
        time_up = d.recycle_ms && (GetTickCount64() - h->started_at >= d.recycle_ms);
    }
    if (h->inflight_count > 0)
        return; // wait for remaining in-flight replies before closing the pipe
    // Its end of the pipe sees the end of input, releases its device (flushing driver caches), and ends.
    CancelIoEx(h->pipe, &h->read);
    close_handle(&h->pipe);
    h->closing = true;
    h->since = GetTickCount64();
}

// A reply arrived whole.
static void on_reply(Pool* pool, Helper* h) {
    const WarmPool& d = *pool->desc;
    Reply r = h->reply;
    h->received = 0;
    if (!h->ready) {
        if (r.entry != HELLO_ENTRY || r.status != HELLO_READY) {
            u32 ready_other = 0;
            for (u32 k = 0; k < ARRAY_COUNT(pool->helpers); k++)
                ready_other += (&pool->helpers[k] != h && pool->helpers[k].process && pool->helpers[k].ready);
            if (pool->any_ready && r.entry == HELLO_ENTRY && r.status == HELLO_NO_DEVICE && ready_other > 0) {
                if (ready_other < pool->max_processes)
                    pool->max_processes = ready_other;
                if (!pool->capped_logged) {
                    pool->capped_logged = true;
                    LOG_I("gpu",
                          "pipeline warm-up: capping concurrent helpers at %u after D3D12 device limit",
                          pool->max_processes);
                }
            } else {
                if (!pool->broken)
                    LOG_W("gpu", "pipeline warm-up: a helper process cannot make pipelines: %s",
                          r.entry == HELLO_ENTRY ? hello_reason(r.status) : "it doesn't follow the protocol");
                pool->broken = true;
            }
            h->terminated = true;
            TerminateProcess(h->process, 1);
            end_helper(pool, h);
            return;
        }
        h->ready = true;
        h->started_at = GetTickCount64();
        pool->any_ready = true;
        PROCESS_MEMORY_COUNTERS m = {};
        m.cb = sizeof(m);
        h->commit_at_hello = K32GetProcessMemoryInfo(h->process, &m, sizeof(m)) ? m.PagefileUsage : 0;
    } else {
        u32 slot = h->inflight_count;
        for (u32 k = 0; k < h->inflight_count; k++) {
            if (h->inflight[k] == r.entry) {
                slot = k;
                break;
            }
        }
        if (slot == h->inflight_count || r.status > WARM_LATER) {
            LOG_W_ONCE("gpu", "pipeline warm-up: a helper process replied out of turn; stopped");
            h->terminated = true;
            TerminateProcess(h->process, 1);
            helper_gone(pool, h);
            return;
        }
        h->inflight_count--;
        if (slot < h->inflight_count) {
            h->inflight[slot] = h->inflight[h->inflight_count];
            h->inflight_since[slot] = h->inflight_since[h->inflight_count];
        }
        WarmStatus raw_status = (WarmStatus)r.status;
        WarmStatus status = raw_status;
        // A pair sharing a device can cross the cap together. Both are retried alone; neither is blamed.
        bool over_commit = false;
        if (status == WARM_LATER && d.compile_commit_limit) {
            PROCESS_MEMORY_COUNTERS m = {};
            m.cb = sizeof(m);
            if (K32GetProcessMemoryInfo(h->process, &m, sizeof(m)) &&
                m.PeakPagefileUsage > h->commit_at_hello + d.compile_commit_limit)
                over_commit = true;
        }
        if (over_commit)
            status = WARM_TOO_MUCH_MEMORY;
        if (status == WARM_MADE)
            note_made(h, r.entry);
        d.done(d.context, r.entry, status, r.ms);
        if (raw_status == WARM_LATER) {
            // The helper is exiting (code 6) and will not process further entries.
            WarmStatus rest = over_commit ? WARM_TOO_MUCH_MEMORY : WARM_LATER;
            if (!pool->stopping) {
                for (u32 k = 0; k < h->inflight_count; k++)
                    d.done(d.context, h->inflight[k], rest, 0);
            }
            h->inflight_count = 0;
            end_helper(pool, h);
            return;
        }
    }
    hand_next(pool, h);
}

// A helper silent on one pipeline but still using CPU is compiling, only slowly: a cold compile of a
// giant program among many helpers on a busy CPU takes minutes. Only an idle helper is hung; one that
// keeps compiling for many times the silence is a runaway.
#define HELPER_CPU_SAMPLE_MS 10000u
#define HELPER_RUNAWAY_FACTOR 5u

static void sample_cpu(Helper* h, u64 now) {
    if (h->cpu_at && now - h->cpu_at < HELPER_CPU_SAMPLE_MS)
        return;
    FILETIME created, exited, kernel, user;
    if (!GetProcessTimes(h->process, &created, &exited, &kernel, &user)) {
        h->compiling = false;
        return;
    }
    u64 cpu = (((u64)kernel.dwHighDateTime << 32) | kernel.dwLowDateTime) +
              (((u64)user.dwHighDateTime << 32) | user.dwLowDateTime);
    if (h->cpu_at)
        h->compiling = (cpu - h->cpu_time) * 4 >= (now - h->cpu_at) * 10000;
    h->cpu_time = cpu;
    h->cpu_at = now;
}

// Looks at a helper after a wait: replies, a broken pipe, silence, its end.
static void look_at(Pool* pool, Helper* h) {
    const WarmPool& d = *pool->desc;
    if (h->closing) {
        u32 close_timeout = pool->stopping ? (d.stop_drain_ms ? 10000u : 5000u) : d.silence_ms;
        if (WaitForSingleObject(h->process, 0) == WAIT_OBJECT_0 ||
            GetTickCount64() - h->since > close_timeout)
            end_helper(pool, h);
        return;
    }
    DWORD n = 0;
    if (GetOverlappedResult(h->pipe, &h->read, &n, FALSE)) {
        h->received += n;
        if (h->received == sizeof(Reply))
            on_reply(pool, h);
        if (h->process && !h->closing && !start_read(h))
            helper_gone(pool, h);
        return;
    }
    if (GetLastError() != ERROR_IO_INCOMPLETE) {
        helper_gone(pool, h);
        return;
    }
    if (d.compile_commit_limit && h->ready && h->inflight_count > 0 && !h->stopped) {
        PROCESS_MEMORY_COUNTERS m = {};
        m.cb = sizeof(m);
        if (K32GetProcessMemoryInfo(h->process, &m, sizeof(m))) {
            u64 above = m.PagefileUsage > h->commit_at_hello ? m.PagefileUsage - h->commit_at_hello : 0;
            if (above > d.compile_commit_limit) {
                h->stopped = true;
                h->mem_stopped = true;
                h->terminated = true;
                TerminateProcess(h->process, 1);
                return;
            }
        }
    }
    if (pool->stopping && d.stop_drain_ms && !h->stopped &&
        GetTickCount64() - pool->stopping_at >= d.stop_drain_ms) {
        // Draining helper still busy past stop_drain_ms: stop it now so startup stays bounded.
        h->stopped = true;
        h->terminated = true;
        TerminateProcess(h->process, 1);
        return;
    }
    u64 oldest = h->since;
    if (h->ready && h->inflight_count > 0) {
        oldest = h->inflight_since[0];
        for (u32 k = 1; k < h->inflight_count; k++)
            if (h->inflight_since[k] < oldest)
                oldest = h->inflight_since[k];
    }
    u64 now = GetTickCount64();
    bool working = false;
    if (h->ready && h->inflight_count > 0) {
        sample_cpu(h, now);
        working = h->compiling && now - oldest <= (u64)d.silence_ms * HELPER_RUNAWAY_FACTOR;
    }
    if (now - oldest > d.silence_ms && !working && !h->stopped) {
        // Hung in the driver (or starting): stopped, which breaks the pipe; the next look reports it.
        h->stopped = true;
        h->terminated = true;
        TerminateProcess(h->process, 1);
    }
}

bool warm_pool_run(const WarmPool& desc) {
    Pool* pool = (Pool*)calloc(1, sizeof(Pool));
    if (!pool)
        return false;
    pool->desc = &desc;
    u32 processes = desc.processes ? desc.processes : 1;
    if (processes > ARRAY_COUNT(pool->helpers))
        processes = ARRAY_COUNT(pool->helpers);
    pool->max_processes = processes;
    // Helpers die with the job, which closes with this process whatever way it ends.
    pool->job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (desc.compile_commit_limit) {
        limits.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        limits.ProcessMemoryLimit = (SIZE_T)(desc.compile_commit_limit + GiB(1));
    }
    pool->write_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!pool->job || !pool->write_event ||
        !SetInformationJobObject(pool->job, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
        LOG_W("gpu", "pipeline warm-up: cannot make a job object for helper processes (error %lu)",
              GetLastError());
        close_handle(&pool->job);
        close_handle(&pool->write_event);
        free(pool);
        return false;
    }

    for (;;) {
        u32 running = 0;
        for (u32 i = 0; i < processes; i++)
            running += pool->helpers[i].process != nullptr;
        // New helpers while entries are left to hand out (counting those the running ones will take).
        // Cap concurrent starting helpers to 2 so D3D12CreateDevice isn't thundering-herd hammered
        // and commit_room() sees real post-init memory before admitting more helpers.
        for (u32 i = 0; i < processes && running < pool->max_processes && !pool->stopping && !pool->broken;
             i++) {
            Helper* h = &pool->helpers[i];
            u32 waiting = 0;
            for (u32 k = 0; k < processes; k++)
                waiting += pool->helpers[k].process && !pool->helpers[k].ready;
            if (waiting >= 2)
                break;
            if (h->process || pool->next + waiting >= desc.count)
                continue;
            if (running && !commit_room(desc.commit_headroom))
                break;
            if (!start_helper(pool, h)) {
                pool->broken = true;
                break;
            }
            running++;
        }
        if (!running)
            break;

        HANDLE events[ARRAY_COUNT(pool->helpers)];
        u32 count = 0;
        for (u32 i = 0; i < processes; i++)
            if (pool->helpers[i].process)
                events[count++] =
                    pool->helpers[i].closing ? pool->helpers[i].process : pool->helpers[i].read_event;
        DWORD wait_ms = (desc.silence_ms && desc.silence_ms < 100) ? desc.silence_ms : 100;
        MsgWaitForMultipleObjects(count, events, FALSE, wait_ms, QS_ALLINPUT);
        for (u32 i = 0; i < processes; i++)
            if (pool->helpers[i].process)
                look_at(pool, &pool->helpers[i]);
        if (!pool->stopping && desc.tick && !desc.tick(desc.context)) {
            pool->stopping = true;
            pool->stopping_at = GetTickCount64();
            for (u32 i = 0; i < processes; i++) {
                Helper* h = &pool->helpers[i];
                if (!h->process || h->closing)
                    continue;
                if (desc.stop_drain_ms) {
                    // Idle helpers close their pipes at once; busy ones finish their in-flight compile (up
                    // to stop_drain_ms) and release their D3D12 device cleanly so driver caches flush.
                    if (h->ready && h->inflight_count == 0) {
                        CancelIoEx(h->pipe, &h->read);
                        close_handle(&h->pipe);
                        h->closing = true;
                        h->since = pool->stopping_at;
                    }
                } else {
                    h->terminated = true;
                    TerminateProcess(h->process, 1);
                }
            }
        }
    }
    if (pool->measured)
        LOG_I("gpu", "pipeline warm-up: a helper process took up to %llu MiB of commit for its pipelines (of %u "
                     "helpers)",
              (unsigned long long)(pool->compile_commit_peak >> 20), pool->measured);
    bool any = pool->any_ready || pool->stopping;
    if (!any)
        LOG_W("gpu", "pipeline warm-up: no helper process could make pipelines");
    CloseHandle(pool->job);
    CloseHandle(pool->write_event);
    free(pool);
    return any;
}

// --- the helper --------------------------------------------------------------------------------------

static bool read_exact(HANDLE f, HANDLE ev, void* data, u32 size) {
    u8* at = (u8*)data;
    while (size) {
        OVERLAPPED ov = {};
        ov.hEvent = ev;
        DWORD n = 0;
        if (!ReadFile(f, at, size, &n, &ov)) {
            if (GetLastError() != ERROR_IO_PENDING || !GetOverlappedResult(f, &ov, &n, TRUE))
                return false;
        }
        if (n == 0)
            return false;
        at += n;
        size -= n;
    }
    return true;
}

static bool send(HANDLE f, HANDLE ev, u32 entry, u32 status, u32 ms) {
    Reply r = {entry, status, ms};
    OVERLAPPED ov = {};
    ov.hEvent = ev;
    DWORD n = 0;
    if (!WriteFile(f, &r, sizeof(r), &n, &ov)) {
        if (GetLastError() != ERROR_IO_PENDING || !GetOverlappedResult(f, &ov, &n, TRUE))
            return false;
    }
    return n == sizeof(r);
}

// A refusal that says nothing about the pipeline: the device is gone (a reset), or memory ran out (other
// helpers, the title's process). Neither the pipeline nor its root signature is to blame.
static bool no_verdict(ID3D12Device* device, HRESULT hr) {
    return hr == E_OUTOFMEMORY || FAILED(device->GetDeviceRemovedReason());
}

static u32 elapsed_ms(const LARGE_INTEGER& start) {
    LARGE_INTEGER end, frequency;
    QueryPerformanceCounter(&end);
    QueryPerformanceFrequency(&frequency);
    return (u32)((end.QuadPart - start.QuadPart) * 1000 / frequency.QuadPart);
}

// Makes the graphics pipeline of `e`, described as the title's process describes it, from programs in
// the shader cache.
static WarmStatus make_graphics(ID3D12Device* device, const WarmListEntry& e, ID3D12RootSignature* rs,
                                const ShaderBinary& first, u32* ms) {
    ShaderBinary pixel = {};
    if (e.pixel_program && !shader_cache_load(e.pixel_program, e.pixel_code_size, &pixel))
        return WARM_NO_PROGRAM;
    D3D12_SHADER_BYTECODE gs = {e.geometry, e.geometry_size};
    GraphicsPipelineDesc d;
    WarmStatus status = WARM_FAILED;
    if (graphics_pipeline_describe(*e.fixed, e.outputs, e.mesh, rs, first, e.pixel_program ? &pixel : nullptr,
                                   e.geometry_size ? &gs : nullptr, &d)) {
        ID3D12PipelineState* pso = nullptr;
        LARGE_INTEGER start;
        HRESULT hr = graphics_pipeline_create_for_warmup(d, e.key, &pso, &start);
        *ms = elapsed_ms(start);
        status = SUCCEEDED(hr) ? WARM_MADE : no_verdict(device, hr) ? WARM_LATER : WARM_FAILED;
        if (pso)
            pso->Release();
    }
    shader_binary_free(&pixel);
    return status;
}

// Per-helper root signature cache: avoids recreating identical root signatures across thousands of PSOs.
struct RootSigCacheEntry {
    u64 hash;
    u32 size;
    u8* bytes;
    ID3D12RootSignature* rs;
};

struct RootSigCache {
    SRWLOCK lock;
    RootSigCacheEntry* items;
    u32 count;
    u32 cap;
};

static ID3D12RootSignature* root_sig_cache_get(RootSigCache* cache, ID3D12Device* device, const void* sig,
                                               u32 size, HRESULT* out_hr) {
    *out_hr = S_OK;
    u64 h = pipeline_digest_hash(sig, size);
    AcquireSRWLockShared(&cache->lock);
    for (u32 i = 0; i < cache->count; i++) {
        const RootSigCacheEntry& e = cache->items[i];
        if (e.hash == h && e.size == size && memcmp(e.bytes, sig, size) == 0) {
            e.rs->AddRef();
            ID3D12RootSignature* found = e.rs;
            ReleaseSRWLockShared(&cache->lock);
            return found;
        }
    }
    ReleaseSRWLockShared(&cache->lock);

    ID3D12RootSignature* rs = nullptr;
    HRESULT hr = device->CreateRootSignature(0, sig, size, IID_PPV_ARGS(&rs));
    *out_hr = hr;
    if (FAILED(hr) || !rs)
        return nullptr;
    pipeline_note_signature(rs, sig, size);

    u8* copy = (u8*)malloc(size);
    AcquireSRWLockExclusive(&cache->lock);
    for (u32 i = 0; i < cache->count; i++) {
        const RootSigCacheEntry& e = cache->items[i];
        if (e.hash == h && e.size == size && memcmp(e.bytes, sig, size) == 0) {
            e.rs->AddRef();
            ID3D12RootSignature* existing = e.rs;
            ReleaseSRWLockExclusive(&cache->lock);
            free(copy);
            rs->Release();
            return existing;
        }
    }
    if (copy) {
        memcpy(copy, sig, size);
        if (cache->count == cache->cap) {
            u32 nc = cache->cap ? cache->cap * 2 : 32;
            RootSigCacheEntry* grown =
                (RootSigCacheEntry*)realloc(cache->items, (usize)nc * sizeof(RootSigCacheEntry));
            if (grown) {
                cache->items = grown;
                cache->cap = nc;
            }
        }
        if (cache->count < cache->cap) {
            rs->AddRef(); // cache owns a ref; caller owns the original ref
            cache->items[cache->count++] = {h, size, copy, rs};
            copy = nullptr;
        }
    }
    ReleaseSRWLockExclusive(&cache->lock);
    free(copy);
    return rs;
}

static void root_sig_cache_free(RootSigCache* cache) {
    for (u32 i = 0; i < cache->count; i++) {
        if (cache->items[i].rs)
            cache->items[i].rs->Release();
        free(cache->items[i].bytes);
    }
    free(cache->items);
    cache->items = nullptr;
    cache->count = 0;
    cache->cap = 0;
}

// Makes the list's entry `i`: the outcome, and the driver's time over the pipeline in `*ms`.
static WarmStatus make(ID3D12Device* device, const WarmList& list, u32 i, RootSigCache* rs_cache, u32* ms) {
    *ms = 0;
    WarmListEntry e;
    warm_list_entry(list, i, &e);
    ShaderBinary binary;
    if (!shader_cache_load(e.program, e.code_size, &binary))
        return WARM_NO_PROGRAM;
    HRESULT made = S_OK;
    ID3D12RootSignature* rs = root_sig_cache_get(rs_cache, device, e.signature, e.signature_size, &made);
    WarmStatus status = WARM_BAD_SIGNATURE;
    if (FAILED(made) && no_verdict(device, made))
        status = WARM_LATER;
    if (SUCCEEDED(made) && rs && e.fixed) {
        status = make_graphics(device, e, rs, binary, ms);
        rs->Release();
    } else if (SUCCEEDED(made) && rs) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
        d.pRootSignature = rs;
        d.CS = {binary.dxil, binary.dxil_size};
        ID3D12PipelineState* pso = nullptr;
        LARGE_INTEGER start;
        QueryPerformanceCounter(&start);
        PipelineOrigin origin;
        HRESULT hr = pipeline_store_make_compute(device, d, e.key, &pso, &origin);
        *ms = elapsed_ms(start);
        status = SUCCEEDED(hr) ? WARM_MADE : no_verdict(device, hr) ? WARM_LATER : WARM_FAILED;
        if (pso)
            pso->Release();
        rs->Release();
    }
    shader_binary_free(&binary);
    return status;
}

#define HELPER_QUEUE_CAP 64u

struct HelperWorkerCtx {
    ID3D12Device* device;
    const WarmList* list;
    RootSigCache* rs_cache;
    HANDLE out;
    HANDLE write_ev;
    SRWLOCK q_lock;
    CONDITION_VARIABLE cv_nonempty;
    CONDITION_VARIABLE cv_nonfull;
    CRITICAL_SECTION send_cs;
    u32 queue[HELPER_QUEUE_CAP];
    u32 q_head;
    u32 q_count;
    bool eof;
    bool send_failed;
    volatile long fatal_code;
};

static DWORD WINAPI helper_worker_proc(LPVOID param) {
    HelperWorkerCtx* ctx = (HelperWorkerCtx*)param;
    for (;;) {
        AcquireSRWLockExclusive(&ctx->q_lock);
        while (ctx->q_count == 0 && !ctx->eof && !ctx->fatal_code)
            SleepConditionVariableSRW(&ctx->cv_nonempty, &ctx->q_lock, INFINITE, 0);
        if ((ctx->q_count == 0 && ctx->eof) || ctx->fatal_code) {
            ReleaseSRWLockExclusive(&ctx->q_lock);
            break;
        }
        u32 entry = ctx->queue[ctx->q_head];
        ctx->q_head = (ctx->q_head + 1) % HELPER_QUEUE_CAP;
        ctx->q_count--;
        WakeConditionVariable(&ctx->cv_nonfull);
        ReleaseSRWLockExclusive(&ctx->q_lock);

        u32 ms = 0;
        WarmStatus status = make(ctx->device, *ctx->list, entry, ctx->rs_cache, &ms);
        EnterCriticalSection(&ctx->send_cs);
        bool sent = !ctx->send_failed && send(ctx->out, ctx->write_ev, entry, status, ms);
        if (!sent)
            ctx->send_failed = true;
        LeaveCriticalSection(&ctx->send_cs);
        if (!sent || status == WARM_LATER) {
            InterlockedCompareExchange(&ctx->fatal_code, status == WARM_LATER ? 6 : 5, 0);
            AcquireSRWLockExclusive(&ctx->q_lock);
            ctx->eof = true;
            WakeAllConditionVariable(&ctx->cv_nonempty);
            WakeAllConditionVariable(&ctx->cv_nonfull);
            ReleaseSRWLockExclusive(&ctx->q_lock);
            break;
        }
    }
    return 0;
}

int warm_helper_main(const wchar_t* list_path, const wchar_t* pipe, ID3D12Device* device, u64 driver,
                     u32 threads) {
    // A crash in the driver ends this helper quietly; the parent reports the pipeline it was on.
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    wchar_t* end = nullptr;
    HANDLE in = (HANDLE)(uintptr_t)wcstoull(pipe, &end, 10);
    HANDLE out = in;
    if (!in || *end || GetFileType(in) != FILE_TYPE_PIPE)
        return 2; // not started by a parent
    HANDLE read_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE write_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!read_ev || !write_ev) {
        close_handle(&read_ev);
        close_handle(&write_ev);
        return 2;
    }
    WarmList list;
    u32 hello = HELLO_READY;
    if (!warm_list_read(list_path, &list)) {
        hello = HELLO_BAD_LIST;
    } else if (!device) {
        hello = HELLO_NO_DEVICE;
    } else {
        LUID luid = device->GetAdapterLuid();
        if (luid.LowPart != list.adapter.LowPart || luid.HighPart != list.adapter.HighPart)
            hello = HELLO_OTHER_ADAPTER;
        else if (!shader_cache_open(list.root, list.generation, false))
            hello = HELLO_NO_CACHE;
        else
            static_samplers_open(device, list.root,
                                 false); // before any root signature: as the title's process
        if (hello == HELLO_READY)
            pipeline_store_open(driver);
        if (hello == HELLO_READY)
            graphics_pipeline_init(
                device); // what graphics descriptions ask the device, as the title's process
    }
    if (!send(out, write_ev, HELLO_ENTRY, hello, 0) || hello != HELLO_READY) {
        graphics_pipeline_init(nullptr);
        static_samplers_rebind(nullptr);
        warm_list_free(&list);
        close_handle(&read_ev);
        close_handle(&write_ev);
        return 3;
    }
    RootSigCache rs_cache = {SRWLOCK_INIT};
    u32 worker_count = clamped_helper_threads(threads);
    int exit_code = 0;
    HelperWorkerCtx ctx = {};
    HANDLE workers[WARM_MAX_HELPER_THREADS] = {};
    u32 started = 0;
    bool cs_init = false;
    if (worker_count > 1) {
        ctx.device = device;
        ctx.list = &list;
        ctx.rs_cache = &rs_cache;
        ctx.out = out;
        ctx.write_ev = write_ev;
        InitializeSRWLock(&ctx.q_lock);
        InitializeConditionVariable(&ctx.cv_nonempty);
        InitializeConditionVariable(&ctx.cv_nonfull);
        InitializeCriticalSection(&ctx.send_cs);
        cs_init = true;
        for (u32 i = 0; i < worker_count; i++) {
            HANDLE th = CreateThread(nullptr, 0, helper_worker_proc, &ctx, 0, nullptr);
            if (!th)
                break;
            workers[started++] = th;
        }
    }
    if (started == 0) {
        u32 entry;
        while (read_exact(in, read_ev, &entry, sizeof(entry))) {
            if (entry >= list.count) {
                exit_code = 4;
                break;
            }
            u32 ms = 0;
            WarmStatus status = make(device, list, entry, &rs_cache, &ms);
            if (!send(out, write_ev, entry, status, ms)) {
                exit_code = 5;
                break;
            }
            if (status == WARM_LATER) {
                exit_code = 6; // a lost device stays lost: a new helper makes the rest
                break;
            }
        }
    } else {
        u32 entry;
        while (!ctx.fatal_code && read_exact(in, read_ev, &entry, sizeof(entry))) {
            if (entry >= list.count) {
                exit_code = 4;
                break;
            }
            AcquireSRWLockExclusive(&ctx.q_lock);
            while (ctx.q_count == HELPER_QUEUE_CAP && !ctx.eof && !ctx.fatal_code)
                SleepConditionVariableSRW(&ctx.cv_nonfull, &ctx.q_lock, INFINITE, 0);
            if (ctx.eof || ctx.fatal_code) {
                ReleaseSRWLockExclusive(&ctx.q_lock);
                break;
            }
            ctx.queue[(ctx.q_head + ctx.q_count) % HELPER_QUEUE_CAP] = entry;
            ctx.q_count++;
            WakeConditionVariable(&ctx.cv_nonempty);
            ReleaseSRWLockExclusive(&ctx.q_lock);
        }
        AcquireSRWLockExclusive(&ctx.q_lock);
        ctx.eof = true;
        WakeAllConditionVariable(&ctx.cv_nonempty);
        ReleaseSRWLockExclusive(&ctx.q_lock);
        WaitForMultipleObjects(started, workers, TRUE, INFINITE);
        for (u32 i = 0; i < started; i++)
            CloseHandle(workers[i]);
        if (!exit_code && ctx.fatal_code)
            exit_code = (int)ctx.fatal_code;
    }
    if (cs_init)
        DeleteCriticalSection(&ctx.send_cs);
    root_sig_cache_free(&rs_cache);
    graphics_pipeline_init(nullptr);
    static_samplers_rebind(nullptr);
    warm_list_free(&list);
    close_handle(&read_ev);
    close_handle(&write_ev);
    return exit_code; // 0 when the parent closed the pipe: the batch or time slice is done
}
