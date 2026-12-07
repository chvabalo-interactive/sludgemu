// CPU topology and memory status as a console title expects to see them.
//
// Titles size job systems and per-thread tables from the processor topology. The console gives a
// title 7 SMT cores (14 hardware threads) in two core complexes; reporting the host's topology
// (e.g. 20 threads on a hybrid CPU) overflows those tables. Affinity requests use console
// processor numbers, so they are recorded but not applied: the host scheduler places threads
// better on hybrid CPUs than a fixed console-to-host mapping would.

#include <windows.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/console_profile.h"
#include "common/thread_slot.h"
#include "core/memory.h"
#include "gpu/shader_programs.h"
#include "hle/kernel/overrides.h"
#include "loader/crash.h"

#define CONSOLE_CORES            7
#define CONSOLE_THREADS_PER_CORE 2
#define CONSOLE_LOGICAL          (CONSOLE_CORES * CONSOLE_THREADS_PER_CORE)
#define CONSOLE_CORES_PER_CCX    4
#define CONSOLE_ALL_MASK         ((1ull << CONSOLE_LOGICAL) - 1)

static u32 build_topology(SYSTEM_LOGICAL_PROCESSOR_INFORMATION* out, u32 cap) {
    u32 n = 0;
#define EMIT(mask_, rel_)                                                                                    \
    if (out && n < cap) {                                                                                    \
        memset(&out[n], 0, sizeof(out[n]));                                                                  \
        out[n].ProcessorMask = (ULONG_PTR)(mask_);                                                           \
        out[n].Relationship = rel_;                                                                          \
    }
    for (u32 core = 0; core < CONSOLE_CORES; core++) {
        u64 mask = 3ull << (core * CONSOLE_THREADS_PER_CORE);
        EMIT(mask, RelationProcessorCore)
        if (out && n < cap)
            out[n].ProcessorCore.Flags = 1; // SMT siblings share the core
        n++;

        struct CacheDesc {
            BYTE level;
            BYTE assoc;
            DWORD size;
            PROCESSOR_CACHE_TYPE type;
        };
        static const CacheDesc k_core_caches[] = {
            {1, 8, (DWORD)KiB(32), CacheData},
            {1, 8, (DWORD)KiB(32), CacheInstruction},
            {2, 8, (DWORD)KiB(512), CacheUnified},
        };
        for (u32 c = 0; c < ARRAY_COUNT(k_core_caches); c++) {
            EMIT(mask, RelationCache)
            if (out && n < cap) {
                out[n].Cache.Level = k_core_caches[c].level;
                out[n].Cache.Associativity = k_core_caches[c].assoc;
                out[n].Cache.LineSize = 64;
                out[n].Cache.Size = k_core_caches[c].size;
                out[n].Cache.Type = k_core_caches[c].type;
            }
            n++;
        }
    }
    // L3 per core complex.
    for (u32 first = 0; first < CONSOLE_CORES; first += CONSOLE_CORES_PER_CCX) {
        u32 last = first + CONSOLE_CORES_PER_CCX;
        if (last > CONSOLE_CORES)
            last = CONSOLE_CORES;
        u64 mask = 0;
        for (u32 core = first; core < last; core++)
            mask |= 3ull << (core * CONSOLE_THREADS_PER_CORE);
        EMIT(mask, RelationCache)
        if (out && n < cap) {
            out[n].Cache.Level = 3;
            out[n].Cache.Associativity = 16;
            out[n].Cache.LineSize = 64;
            out[n].Cache.Size = (DWORD)MiB(4);
            out[n].Cache.Type = CacheUnified;
        }
        n++;
    }
    EMIT(CONSOLE_ALL_MASK, RelationProcessorPackage)
    n++;
    EMIT(CONSOLE_ALL_MASK, RelationNumaNode)
    if (out && n < cap)
        out[n].NumaNode.NodeNumber = 0;
    n++;
#undef EMIT
    return n;
}

static BOOL WINAPI hk_GetLogicalProcessorInformation(PSYSTEM_LOGICAL_PROCESSOR_INFORMATION buffer,
                                                     PDWORD length) {
    if (!length) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    u32 count = build_topology(nullptr, 0);
    DWORD needed = count * (DWORD)sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
    if (!buffer || *length < needed) {
        *length = needed;
        SetLastError(ERROR_INSUFFICIENT_BUFFER);
        return FALSE;
    }
    build_topology(buffer, count);
    *length = needed;
    static volatile long s_logged = 0;
    if (log_once_flag(&s_logged))
        LOG_I("kernel", "GetLogicalProcessorInformation: reporting console topology (%u cores, %u threads)",
              CONSOLE_CORES, CONSOLE_LOGICAL);
    return TRUE;
}

// Last affinity the title asked for, per thread (only for reporting it back). Stored as
// mask + 1 so an untouched slot (0) means "all processors".
static ThreadSlot g_title_affinity;

void cpu_overrides_init() {
    g_title_affinity.init();
}

static u64 title_affinity() {
    uptr v = g_title_affinity.get();
    return v ? (u64)(v - 1) : CONSOLE_ALL_MASK;
}

static BOOL WINAPI hk_SetThreadGroupAffinity(HANDLE thread, const GROUP_AFFINITY* affinity,
                                             PGROUP_AFFINITY previous) {
    if (!affinity || affinity->Group != 0 || !(affinity->Mask & CONSOLE_ALL_MASK)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    bool self = thread == GetCurrentThread() || GetThreadId(thread) == GetCurrentThreadId();
    if (previous) {
        memset(previous, 0, sizeof(*previous));
        previous->Mask = (KAFFINITY)(self ? title_affinity() : CONSOLE_ALL_MASK);
    }
    // Only tracked for the calling thread; other-thread requests just succeed.
    if (self)
        g_title_affinity.set((uptr)(affinity->Mask & CONSOLE_ALL_MASK) + 1);
    LOG_T("kernel", "SetThreadGroupAffinity(tid %lu, mask 0x%llx) recorded, not applied", GetThreadId(thread),
          (u64)affinity->Mask);
    return TRUE;
}

static BOOL WINAPI hk_GetThreadGroupAffinity(HANDLE thread, PGROUP_AFFINITY affinity) {
    if (!affinity) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    memset(affinity, 0, sizeof(*affinity));
    bool self = thread == GetCurrentThread() || GetThreadId(thread) == GetCurrentThreadId();
    affinity->Mask = (KAFFINITY)(self ? title_affinity() : CONSOLE_ALL_MASK);
    return TRUE;
}

static BOOL WINAPI hk_GlobalMemoryStatusEx(LPMEMORYSTATUSEX status) {
    if (!status || status->dwLength != sizeof(MEMORYSTATUSEX)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    u64 used = mem_physical_used_pages() << MEM_PAGE_SHIFT;
    // Same numbers as the xmem working-set statistics: the console profile's budget.
    u64 total = console_profile().physical_memory;
    u64 budget = console_title_memory();
    u64 avail = used < budget ? budget - used : 0;
    status->dwMemoryLoad = (DWORD)((used * 100) / total);
    status->ullTotalPhys = total;
    status->ullAvailPhys = avail;
    status->ullTotalPageFile = total; // no paging on console: commit == physical
    status->ullAvailPageFile = avail;
    status->ullTotalVirtual = 1ull << 47;
    status->ullAvailVirtual = (1ull << 47) - GiB(64);
    status->ullAvailExtendedVirtual = 0;
    return TRUE;
}

// --- hang-detect forensics & scoped watchdog-stall mitigation ----------------------------------------

static void log_caller_context(const char* api, u64 code) {
    char info[192] = "";
    prof_thread_activity(GetCurrentThreadId(), info, sizeof(info));
    LOG_E("crash", "title called %s(0x%llx) on thread %lu (%s)", api, (unsigned long long)code,
          GetCurrentThreadId(), info[0] ? info : "unnamed");
    void* frames[20];
    USHORT n = RtlCaptureStackBackTrace(1, ARRAY_COUNT(frames), frames, nullptr);
    for (USHORT i = 0; i < n; i++) {
        char sym[200];
        describe_address(frames[i], sym, sizeof(sym));
        LOG_E("crash", "  #%02u %s", (unsigned)i, sym);
    }
}

static HRESULT WINAPI hk_SetThreadDescription(HANDLE thread, PCWSTR desc) {
    if (desc && desc[0]) {
        DWORD tid = thread == GetCurrentThread() ? GetCurrentThreadId() : GetThreadId(thread);
        if (tid)
            prof_set_thread_name_w(tid, desc);
    }
    return SetThreadDescription(thread, desc);
}

static BOOL WINAPI hk_TerminateProcess(HANDLE process, UINT code) {
    bool self = process == GetCurrentProcess() || GetProcessId(process) == GetCurrentProcessId();
    if (self) {
        log_caller_context("TerminateProcess", code);
        crash_dump_all_threads("TerminateProcess");
        prof_dump_summary("TerminateProcess");
        log_flush();
    }
    return TerminateProcess(process, code);
}

static void WINAPI hk_ExitProcess(UINT code) {
    if (code != 0) {
        log_caller_context("ExitProcess", code);
        crash_dump_all_threads("ExitProcess");
    }
    prof_dump_summary("ExitProcess");
    log_flush();
    ExitProcess(code);
}

static void WINAPI hk_RaiseFailFastException(PEXCEPTION_RECORD er, PCONTEXT ctx, DWORD flags) {
    log_caller_context("RaiseFailFastException", er ? er->ExceptionCode : 0);
    crash_dump_all_threads("RaiseFailFastException");
    prof_dump_summary("RaiseFailFastException");
    log_flush();
    RaiseFailFastException(er, ctx, flags);
}

// Monotonic virtual QPC and GetTickCount64 clocks for the title: frozen strictly while a title thread
// or GPU queue is stalled on active shader/PSO compilation (bounded by shader_translation_stall_active's
// failsafe ceiling), so cold-cache shader compiles never trip title hang-detect watchdogs while genuine
// deadlocks still surface and dump.
static SRWLOCK g_qpc_lock = SRWLOCK_INIT;
static s64 g_qpc_offset = 0;
static s64 g_qpc_freeze_start = 0;
static volatile LONG64 g_qpc_last_returned = 0;
static volatile long g_qpc_frozen = 0;

static s64 bump_monotonic_qpc(s64 candidate) {
    for (;;) {
        LONG64 prev = g_qpc_last_returned;
        if (candidate <= prev)
            return prev;
        if (InterlockedCompareExchange64(&g_qpc_last_returned, candidate, prev) == prev)
            return candidate;
    }
}

static BOOL WINAPI hk_QueryPerformanceCounter(LARGE_INTEGER* out) {
    if (!out)
        return FALSE;
    LARGE_INTEGER raw;
    if (!QueryPerformanceCounter(&raw))
        return FALSE;
    bool stalled = shader_translation_stall_active();
    // Steady-state shared-lock fast path for both normal (1x) and dilated (1/16x) modes so
    // hot QPC spin loops never contend on an exclusive lock and always make forward progress.
    if ((!stalled && !g_qpc_frozen) || (stalled && g_qpc_frozen)) {
        AcquireSRWLockShared(&g_qpc_lock);
        if (!stalled && !g_qpc_frozen) {
            s64 val = raw.QuadPart - g_qpc_offset;
            ReleaseSRWLockShared(&g_qpc_lock);
            out->QuadPart = bump_monotonic_qpc(val);
            return TRUE;
        }
        if (stalled && g_qpc_frozen) {
            s64 elapsed = raw.QuadPart > g_qpc_freeze_start ? (raw.QuadPart - g_qpc_freeze_start) : 0;
            s64 val = (g_qpc_freeze_start - g_qpc_offset) + (elapsed >> 4);
            ReleaseSRWLockShared(&g_qpc_lock);
            out->QuadPart = bump_monotonic_qpc(val);
            return TRUE;
        }
        ReleaseSRWLockShared(&g_qpc_lock);
    }
    AcquireSRWLockExclusive(&g_qpc_lock);
    if (stalled && !g_qpc_frozen) {
        g_qpc_freeze_start = raw.QuadPart;
        g_qpc_frozen = 1;
    } else if (!stalled && g_qpc_frozen) {
        s64 elapsed = raw.QuadPart > g_qpc_freeze_start ? (raw.QuadPart - g_qpc_freeze_start) : 0;
        s64 discounted = elapsed - (elapsed >> 4);
        if (discounted > 0)
            g_qpc_offset += discounted;
        g_qpc_frozen = 0;
        LARGE_INTEGER freq;
        if (QueryPerformanceFrequency(&freq) && freq.QuadPart) {
            s64 disc_ms = discounted * 1000 / freq.QuadPart;
            s64 tot_ms = elapsed * 1000 / freq.QuadPart;
            if (disc_ms >= 1000)
                LOG_I("kernel",
                      "watchdog mitigation: dilated title QPC clock (discounted %lld ms of %lld ms) during "
                      "active shader/PSO compile stall",
                      (long long)disc_ms, (long long)tot_ms);
        }
    }
    s64 val;
    if (g_qpc_frozen) {
        s64 elapsed = raw.QuadPart > g_qpc_freeze_start ? (raw.QuadPart - g_qpc_freeze_start) : 0;
        val = (g_qpc_freeze_start - g_qpc_offset) + (elapsed >> 4);
    } else {
        val = raw.QuadPart - g_qpc_offset;
    }
    ReleaseSRWLockExclusive(&g_qpc_lock);
    out->QuadPart = bump_monotonic_qpc(val);
    return TRUE;
}

static SRWLOCK g_tick_lock = SRWLOCK_INIT;
static u64 g_tick_offset = 0;
static u64 g_tick_freeze_start = 0;
static volatile LONG64 g_tick_last_returned = 0;
static volatile long g_tick_frozen = 0;

static u64 bump_monotonic_tick(u64 candidate) {
    for (;;) {
        LONG64 prev = g_tick_last_returned;
        if ((s64)candidate <= prev)
            return (u64)prev;
        if (InterlockedCompareExchange64(&g_tick_last_returned, (LONG64)candidate, prev) == prev)
            return candidate;
    }
}

static ULONGLONG WINAPI hk_GetTickCount64() {
    u64 raw = GetTickCount64();
    bool stalled = shader_translation_stall_active();
    if ((!stalled && !g_tick_frozen) || (stalled && g_tick_frozen)) {
        AcquireSRWLockShared(&g_tick_lock);
        if (!stalled && !g_tick_frozen) {
            u64 val = raw > g_tick_offset ? raw - g_tick_offset : 0;
            ReleaseSRWLockShared(&g_tick_lock);
            return bump_monotonic_tick(val);
        }
        if (stalled && g_tick_frozen) {
            u64 elapsed = raw > g_tick_freeze_start ? raw - g_tick_freeze_start : 0;
            u64 base = g_tick_freeze_start > g_tick_offset ? g_tick_freeze_start - g_tick_offset : 0;
            u64 val = base + (elapsed >> 4);
            ReleaseSRWLockShared(&g_tick_lock);
            return bump_monotonic_tick(val);
        }
        ReleaseSRWLockShared(&g_tick_lock);
    }
    AcquireSRWLockExclusive(&g_tick_lock);
    if (stalled && !g_tick_frozen) {
        g_tick_freeze_start = raw;
        g_tick_frozen = 1;
    } else if (!stalled && g_tick_frozen) {
        u64 elapsed = raw > g_tick_freeze_start ? raw - g_tick_freeze_start : 0;
        u64 discounted = elapsed - (elapsed >> 4);
        g_tick_offset += discounted;
        g_tick_frozen = 0;
    }
    u64 val;
    if (g_tick_frozen) {
        u64 elapsed = raw > g_tick_freeze_start ? raw - g_tick_freeze_start : 0;
        u64 base = g_tick_freeze_start > g_tick_offset ? g_tick_freeze_start - g_tick_offset : 0;
        val = base + (elapsed >> 4);
    } else {
        val = raw > g_tick_offset ? raw - g_tick_offset : 0;
    }
    ReleaseSRWLockExclusive(&g_tick_lock);
    return bump_monotonic_tick(val);
}

static DWORD WINAPI hk_SleepEx(DWORD ms, BOOL alertable) {
    DWORD tid = (prof_enabled() && ms > 0) ? GetCurrentThreadId() : 0;
    bool is_present = tid && tid == prof_present_tid();
    bool is_worker = tid && !is_present && prof_is_present_signaler(tid);
    u64 t0 = (is_present || is_worker) ? prof_now_qpc() : 0;
    DWORD rc = SleepEx(ms, alertable);
    if (rc == 0 && !alertable && ms >= 500 && shader_translation_stall_active()) {
        u64 w0 = GetTickCount64();
        while (shader_translation_stall_active()) {
            SleepEx(100, FALSE);
        }
        u64 extra = GetTickCount64() - w0;
        if (extra >= 1000)
            LOG_I("kernel",
                  "watchdog mitigation: extended title Sleep(%lu ms) by %llu ms on thread %lu during "
                  "held shader/PSO compile stall",
                  ms, (unsigned long long)extra, GetCurrentThreadId());
    }
    if (t0) {
        u64 dur_us = prof_qpc_to_us(prof_now_qpc() - t0);
        if (is_present)
            prof_record(PROF_SLEEP_PRESENT, dur_us, ms, "sync", "SleepPresent");
        else
            prof_record(PROF_WORKER_SLEEP, dur_us, ms, "sync", "WorkerSleep");
    }
    return rc;
}

static void WINAPI hk_Sleep(DWORD ms) {
    hk_SleepEx(ms, FALSE);
}

static BOOL WINAPI hk_SetEvent(HANDLE handle) {
    if (prof_enabled())
        prof_note_event_signal(handle, GetCurrentThreadId());
    return SetEvent(handle);
}

static BOOL WINAPI hk_ReleaseSemaphore(HANDLE handle, LONG release_count, LPLONG prev_count) {
    if (prof_enabled())
        prof_note_event_signal(handle, GetCurrentThreadId());
    return ReleaseSemaphore(handle, release_count, prev_count);
}

static DWORD WINAPI hk_WaitForSingleObjectEx(HANDLE handle, DWORD ms, BOOL alertable) {
    if (!prof_enabled() || ms == 0)
        return WaitForSingleObjectEx(handle, ms, alertable);
    u64 t0 = prof_now_qpc();
    DWORD rc = WaitForSingleObjectEx(handle, ms, alertable);
    if (rc != WAIT_FAILED) {
        u64 dur_us = prof_qpc_to_us(prof_now_qpc() - t0);
        u64 fval = 0;
        if (prof_match_fence_event(handle, rc == WAIT_OBJECT_0, &fval)) {
            prof_record(PROF_WAIT_GPU_FENCE, dur_us, fval, "sync", "WaitGpuFence");
        } else {
            DWORD tid = GetCurrentThreadId();
            if (tid == prof_present_tid()) {
                DWORD sig = prof_last_event_signaler(handle);
                if (sig)
                    prof_mark_present_signaler(sig);
                u64 key = ((u64)sig << 32) | ((u64)(uintptr_t)handle & 0xFFFFFFFFull);
                prof_record(PROF_WAIT_OS_EVENT, dur_us, key, "sync", "WaitOsEvent");
            } else if (prof_is_present_signaler(tid)) {
                if (dur_us < 500) {
                    prof_add_batch(PROF_WORKER_OS_WAIT, 1, dur_us);
                } else {
                    u64 key = ((u64)prof_last_event_signaler(handle) << 32) |
                              ((u64)(uintptr_t)handle & 0xFFFFFFFFull);
                    prof_record(PROF_WORKER_OS_WAIT, dur_us, key, "sync", "WorkerOsWait");
                }
            }
        }
    }
    return rc;
}

static DWORD WINAPI hk_WaitForSingleObject(HANDLE handle, DWORD ms) {
    return hk_WaitForSingleObjectEx(handle, ms, FALSE);
}

static DWORD WINAPI hk_WaitForMultipleObjects(DWORD count, const HANDLE* handles, BOOL wait_all, DWORD ms) {
    if (!prof_enabled() || ms == 0)
        return WaitForMultipleObjects(count, handles, wait_all, ms);
    u64 t0 = prof_now_qpc();
    DWORD rc = WaitForMultipleObjects(count, handles, wait_all, ms);
    if (rc != WAIT_FAILED && handles) {
        u64 dur_us = prof_qpc_to_us(prof_now_qpc() - t0);
        u32 n = count <= MAXIMUM_WAIT_OBJECTS ? count : MAXIMUM_WAIT_OBJECTS;
        bool signaled = rc >= WAIT_OBJECT_0 && rc < WAIT_OBJECT_0 + n;
        bool is_fence = false;
        u64 fval = 0;
        for (u32 i = 0; i < n; i++) {
            bool consume = signaled && (wait_all || rc == WAIT_OBJECT_0 + i);
            u64 v = 0;
            if (prof_match_fence_event(handles[i], consume, &v)) {
                is_fence = true;
                fval = v;
            }
        }
        if (is_fence) {
            prof_record(PROF_WAIT_GPU_FENCE, dur_us, fval, "sync", "WaitGpuFence");
        } else {
            DWORD tid = GetCurrentThreadId();
            if (tid == prof_present_tid()) {
                HANDLE woken =
                    (signaled && !wait_all) ? handles[rc - WAIT_OBJECT_0] : (n ? handles[0] : nullptr);
                DWORD sig = prof_last_event_signaler(woken);
                if (sig)
                    prof_mark_present_signaler(sig);
                u64 key = ((u64)sig << 32) | ((u64)(uintptr_t)woken & 0xFFFFFFFFull);
                prof_record(PROF_WAIT_OS_EVENT, dur_us, key, "sync", "WaitOsEvent");
            } else if (prof_is_present_signaler(tid)) {
                if (dur_us < 500) {
                    prof_add_batch(PROF_WORKER_OS_WAIT, 1, dur_us);
                } else {
                    HANDLE woken =
                        (signaled && !wait_all) ? handles[rc - WAIT_OBJECT_0] : (n ? handles[0] : nullptr);
                    u64 key = ((u64)prof_last_event_signaler(woken) << 32) |
                              ((u64)(uintptr_t)woken & 0xFFFFFFFFull);
                    prof_record(PROF_WORKER_OS_WAIT, dur_us, key, "sync", "WorkerOsWait");
                }
            }
        }
    }
    return rc;
}

const HleExport g_cpu_overrides[] = {
    HLE_EXPORT_AS(hk_GetLogicalProcessorInformation, "GetLogicalProcessorInformation"),
    HLE_EXPORT_AS(hk_SetThreadGroupAffinity, "SetThreadGroupAffinity"),
    HLE_EXPORT_AS(hk_GetThreadGroupAffinity, "GetThreadGroupAffinity"),
    HLE_EXPORT_AS(hk_GlobalMemoryStatusEx, "GlobalMemoryStatusEx"),
    HLE_EXPORT_AS(hk_SetThreadDescription, "SetThreadDescription"),
    HLE_EXPORT_AS(hk_TerminateProcess, "TerminateProcess"),
    HLE_EXPORT_AS(hk_ExitProcess, "ExitProcess"),
    HLE_EXPORT_AS(hk_RaiseFailFastException, "RaiseFailFastException"),
    HLE_EXPORT_AS(hk_QueryPerformanceCounter, "QueryPerformanceCounter"),
    HLE_EXPORT_AS(hk_GetTickCount64, "GetTickCount64"),
    HLE_EXPORT_AS(hk_Sleep, "Sleep"),
    HLE_EXPORT_AS(hk_SleepEx, "SleepEx"),
    HLE_EXPORT_AS(hk_SetEvent, "SetEvent"),
    HLE_EXPORT_AS(hk_ReleaseSemaphore, "ReleaseSemaphore"),
    HLE_EXPORT_AS(hk_WaitForSingleObject, "WaitForSingleObject"),
    HLE_EXPORT_AS(hk_WaitForSingleObjectEx, "WaitForSingleObjectEx"),
    HLE_EXPORT_AS(hk_WaitForMultipleObjects, "WaitForMultipleObjects"),
};
const u32 g_cpu_override_count = ARRAY_COUNT(g_cpu_overrides);
