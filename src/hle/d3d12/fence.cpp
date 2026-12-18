// Console ID3D12Fence / ID3D12Fence1.
//
// Console fences keep their value in GPU-visible memory, whose address titles hand to command lists
// to signal and wait from the GPU. Each fence gets an 8-byte slot in blocks of title memory; the
// slot's address finds the fence again when a command list names it.

#include <stdlib.h>

#include "common/log.h"
#include "common/profile.h"
#include "gpu/gpu.h"
#include "core/memory.h"
#include "gpu/page_tables.h"
#include "hle/d3d12/counter_watch.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/d3d12_tables.h"
#include "hle/d3d12/texture_sync.h"
#include "hle/xmem/xmem.h"

#define FENCE_BLOCK_SIZE  MEM_PAGE_SIZE
#define FENCE_BLOCK_SLOTS (FENCE_BLOCK_SIZE / sizeof(u64))
#define FENCE_MAX_BLOCKS  8

struct FenceBlock {
    u64* memory;
    ConsoleFence* owners[FENCE_BLOCK_SLOTS]; // nullptr: free slot
};

static SRWLOCK g_fence_lock = SRWLOCK_INIT;
static FenceBlock* g_blocks[FENCE_MAX_BLOCKS];

// GPU work the CPU releases reads what the CPU wrote before: tiled memory, and descriptors the title
// wrote by memory after the work was submitted.
static void release_cpu_writes() {
    console_descriptor_sync_written();
    gpu_page_tables_release();
    texture_sync_note_release();
}

// The same for GPU work only `desktop` runs, not yet submitted: the page tables' copies are waited for on
// that queue's timeline instead of by this thread.
static void release_cpu_writes_for_queue(ID3D12CommandQueue* desktop) {
    console_descriptor_sync_written();
    gpu_page_tables_submit(desktop);
    texture_sync_note_release();
}

static u64 fence_memory_attributes() {
    return xmem_d3d_attributes(XMEM_D3D_OBJECT_RESOURCE, XMEM_TYPE_GRAPHICS_CACHEABLE, FENCE_BLOCK_SIZE,
                               MEM_PAGE_SIZE, false);
}

// A free value slot, claimed for `fence`; nullptr if there's no memory.
static volatile u64* claim_slot(ConsoleFence* fence) {
    volatile u64* slot = nullptr;
    AcquireSRWLockExclusive(&g_fence_lock);
    for (u32 b = 0; b < FENCE_MAX_BLOCKS && !slot; b++) {
        if (!g_blocks[b]) {
            FenceBlock* block = (FenceBlock*)calloc(1, sizeof(FenceBlock));
            u64* memory = block ? (u64*)xmem_alloc(FENCE_BLOCK_SIZE, fence_memory_attributes()) : nullptr;
            if (!memory) {
                free(block);
                break;
            }
            block->memory = memory;
            InterlockedExchangePointer((void* volatile*)&g_blocks[b], block);
        }
        FenceBlock* block = g_blocks[b];
        for (u32 i = 0; i < FENCE_BLOCK_SLOTS; i++) {
            if (!block->owners[i]) {
                block->owners[i] = fence;
                slot = &block->memory[i];
                break;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_fence_lock);
    return slot;
}

static void release_slot(volatile u64* slot) {
    AcquireSRWLockExclusive(&g_fence_lock);
    for (u32 b = 0; b < FENCE_MAX_BLOCKS && g_blocks[b]; b++) {
        u64 base = (u64)g_blocks[b]->memory;
        if ((u64)slot >= base && (u64)slot < base + FENCE_BLOCK_SIZE)
            g_blocks[b]->owners[((u64)slot - base) / sizeof(u64)] = nullptr;
    }
    ReleaseSRWLockExclusive(&g_fence_lock);
}

ConsoleFence* console_fence_at(u64 address) {
    if (!address || address % sizeof(u64) != 0)
        return nullptr;
    // Fence blocks are append-only and never freed: check ranges lock-free first so counter addresses
    // outside our fence blocks skip g_fence_lock completely.
    u32 hit_block = FENCE_MAX_BLOCKS;
    for (u32 b = 0; b < FENCE_MAX_BLOCKS; b++) {
        FenceBlock* blk = *(FenceBlock* volatile*)&g_blocks[b];
        if (!blk)
            break;
        u64 base = (u64)blk->memory;
        if (address >= base && address < base + FENCE_BLOCK_SIZE) {
            hit_block = b;
            break;
        }
    }
    if (hit_block == FENCE_MAX_BLOCKS)
        return nullptr;
    AcquireSRWLockShared(&g_fence_lock);
    FenceBlock* blk = g_blocks[hit_block];
    ConsoleFence* fence = blk->owners[(address - (u64)blk->memory) / sizeof(u64)];
    ReleaseSRWLockShared(&g_fence_lock);
    return fence;
}

// --- counters in title memory ------------------------------------------------------------------------
//
// Titles also keep their own 64-bit counters in GPU memory, which command lists write once work is
// done and wait on. Each gets a desktop fence on first use, kept for the process lifetime (titles
// use a fixed set of them).

#define COUNTER_CAPACITY 1024 // power of two
#define COUNTER_POLL_CPU_MS 1u
#define COUNTER_POLL_GPU_MS 10u

struct CounterFence {
    u64 address; // 0: free
    ID3D12Fence* fence;
    u64 waited; // the highest value queued GPU work waits for
    CounterWatchState watch;
    u16 poll_slot;              // index in g_polled_indices, or 0xFFFFu when not polled
    bool poll_is_cpu;           // true while polled with gpu_signaled == 0 (needs fast 1 ms cadence)
    volatile long gpu_signaled; // a queue signals it (once set, for good; see console_counter_note_gpu_signal)
};

static CounterFence g_counters[COUNTER_CAPACITY];
static u32 g_counter_count = 0;
// The counters by desktop fence: index + 1 into g_counters (0: free), entries never removed.
static volatile long g_counter_by_fence[COUNTER_CAPACITY];

// Lightweight watcher thread for GPU-signaled and false-shared counters (sleeps INFINITE while idle).
static CONDITION_VARIABLE g_watcher_cv = CONDITION_VARIABLE_INIT;
static bool g_watcher_started = false;
static u16 g_polled_indices[COUNTER_CAPACITY];
static u32 g_polled_count = 0;
static u32 g_polled_cpu_count = 0;

static DWORD WINAPI counter_watcher_proc(void*);

static u32 counter_hash(u64 address) {
    return (u32)((address >> 3) * 0x9E3779B97F4A7C15ull >> 54) & (COUNTER_CAPACITY - 1);
}

static u32 fence_hash(const ID3D12Fence* fence) {
    return (u32)(((u64)(uintptr_t)fence >> 4) * 0x9E3779B97F4A7C15ull >> 54) & (COUNTER_CAPACITY - 1);
}

// Caller holds g_fence_lock (shared or exclusive).
static CounterFence* find_counter(u64 address) {
    for (u32 i = counter_hash(address), n = 0; n < COUNTER_CAPACITY;
         i = (i + 1) & (COUNTER_CAPACITY - 1), n++) {
        if (g_counters[i].address == address || g_counters[i].address == 0)
            return &g_counters[i];
    }
    return nullptr;
}

ID3D12Fence* console_sync_fence(u64 address) {
    if (ConsoleFence* fence = console_fence_at(address))
        return fence->desktop;
    if (!address || address % sizeof(u64))
        return nullptr;
    // Counter fences are permanent for the process lifetime and published via release store on
    // `address` after `fence` is initialized, so steady-state lookups are lock-free.
    for (u32 i = counter_hash(address), n = 0; n < COUNTER_CAPACITY;
         i = (i + 1) & (COUNTER_CAPACITY - 1), n++) {
        u64 a = (u64) * (const volatile LONG64*)&g_counters[i].address;
        if (a == address)
            return *(ID3D12Fence* const volatile*)&g_counters[i].fence; // read after the address
        if (a == 0)
            break;
    }

    // The counter's current value starts the fence; GPU-visible memory is mapped and readable. CPU
    // stores to it signal the fence while GPU work waits for it (console_counter_wait).
    u64 desktop;
    if (!console_translate_coherent(address, sizeof(u64), &desktop))
        return nullptr;
    ID3D12Fence* fence = nullptr;
    AcquireSRWLockExclusive(&g_fence_lock);
    CounterFence* c = find_counter(address);
    if (c && c->address == address) {
        fence = c->fence;
    } else if (c && g_counter_count < COUNTER_CAPACITY / 2) {
        if (SUCCEEDED(gpu_device()->CreateFence(*(volatile u64*)address, D3D12_FENCE_FLAG_NONE,
                                                IID_PPV_ARGS(&fence)))) {
            c->fence = fence;
            c->waited = 0;
            c->watch = {};
            c->poll_slot = 0xFFFFu;
            c->poll_is_cpu = false;
            c->gpu_signaled = 0;
            g_counter_count++;
            for (u32 i = fence_hash(fence), n = 0; n < COUNTER_CAPACITY; i = (i + 1) & (COUNTER_CAPACITY - 1), n++) {
                if (!g_counter_by_fence[i]) {
                    InterlockedExchange(&g_counter_by_fence[i], (long)(c - g_counters) + 1);
                    break;
                }
            }
            InterlockedExchange64((volatile LONG64*)&c->address, (LONG64)address);
        }
    } else {
        LOG_W_ONCE("d3d12", "more than %u GPU counters; waits on 0x%llx are skipped", COUNTER_CAPACITY / 2,
                   address);
    }
    ReleaseSRWLockExclusive(&g_fence_lock);
    return fence;
}

// --- object ------------------------------------------------------------------------------------------

static const GUID* const k_fence_iids[] = {&__uuidof(ID3D12Object), &__uuidof(ID3D12DeviceChild),
                                           &__uuidof(ID3D12Pageable), &__uuidof(ID3D12Fence),
                                           &__uuidof(ID3D12Fence1)};

static void fence_destroy(void* object);

static const ConsoleClass k_fence_class = {"ID3D12Fence", k_fence_iids, ARRAY_COUNT(k_fence_iids),
                                           fence_destroy};

static void* const* g_fence_table = nullptr;

static void fence_destroy(void* object) {
    ConsoleFence* fence = (ConsoleFence*)object;
    if (fence->value)
        release_slot(fence->value);
}

static UINT64 WINAPI fence_get_completed_value(ConsoleFence* self) {
    return self->desktop->GetCompletedValue();
}

static HRESULT WINAPI fence_set_event_on_completion(ConsoleFence* self, UINT64 value, HANDLE event) {
    if (!event && prof_enabled()) {
        ProfActivityGuard act("fence_wait", value);
        u64 t0 = prof_now_qpc();
        HRESULT hr = self->desktop->SetEventOnCompletion(value, event);
        prof_record(PROF_FENCE_WAIT, prof_qpc_to_us(prof_now_qpc() - t0), value, "sync", "FenceWait");
        return hr;
    }
    if (event && prof_enabled())
        prof_note_fence_event(event, value);
    return self->desktop->SetEventOnCompletion(value, event);
}

static HRESULT WINAPI fence_signal(ConsoleFence* self, UINT64 value) {
    u64 prev = self->desktop->GetCompletedValue();
    if (prev != UINT64_MAX && value < prev)
        LOG_W("d3d12", "CPU signaled ConsoleFence desktop=0x%llx addr=0x%llx backwards: %llu -> %llu",
              (unsigned long long)(uintptr_t)self->desktop, (unsigned long long)(uintptr_t)self->value,
              (unsigned long long)prev, (unsigned long long)value);
    *self->value = value;
    release_cpu_writes();
    return self->desktop->Signal(value);
}

HRESULT console_fence_signal_cpu(ConsoleFence* fence, u64 value) {
    return fence_signal(fence, value);
}

static D3D12_FENCE_FLAGS WINAPI fence_get_creation_flags(ConsoleFence* self) {
    return self->desktop->GetCreationFlags();
}

static UINT64 WINAPI fence_get_gpu_address_x(ConsoleFence* self) {
    return (u64)self->value;
}

static const ConsoleEntry k_fence_impl[] = {
    CONSOLE_ENTRY(8, fence_get_completed_value),
    CONSOLE_ENTRY(9, fence_set_event_on_completion),
    CONSOLE_ENTRY(10, fence_signal),
    CONSOLE_ENTRY(11, fence_get_creation_flags),
    CONSOLE_ENTRY(12, fence_get_gpu_address_x),
};

// Removes counter `idx` from the active polling list. g_fence_lock held exclusively.
static void watcher_remove_locked(u32 idx) {
    CounterFence& c = g_counters[idx];
    if (!c.watch.polling)
        return;
    if (c.poll_is_cpu) {
        g_polled_cpu_count--;
        c.poll_is_cpu = false;
    }
    u32 slot = c.poll_slot;
    if (slot < g_polled_count) {
        u32 last = --g_polled_count;
        if (slot != last) {
            u16 moved = g_polled_indices[last];
            g_polled_indices[slot] = moved;
            g_counters[moved].poll_slot = (u16)slot;
        }
    }
    c.poll_slot = 0xFFFFu;
    c.watch.polling = false;
}

// Adds `c` to the active polling list, lazily spawning the watcher thread. Returns false only if
// thread creation fails (caller falls back to mem_trap_stores). Sets `*wake_out` only on a 0 -> 1
// active transition (or 0 -> 1 CPU-only counter transition) so steady-state GPU-signaled waits do
// not repeatedly wake the watcher while it is sleeping. g_fence_lock held exclusively.
static bool watcher_add_locked(CounterFence* c, bool* wake_out) {
    if (c->watch.polling)
        return true;
    if (!g_watcher_started) {
        HANDLE th = CreateThread(nullptr, 0, counter_watcher_proc, nullptr, 0, nullptr);
        if (!th)
            return false;
        CloseHandle(th);
        g_watcher_started = true;
    }
    bool was_empty = (g_polled_count == 0);
    bool was_cpu_empty = (g_polled_cpu_count == 0);
    u16 idx = (u16)(c - g_counters);
    c->poll_slot = (u16)g_polled_count;
    g_polled_indices[g_polled_count++] = idx;
    c->watch.polling = true;
    c->poll_is_cpu = (c->gpu_signaled == 0);
    if (c->poll_is_cpu)
        g_polled_cpu_count++;
    if (wake_out && (was_empty || (c->poll_is_cpu && was_cpu_empty)))
        *wake_out = true;
    return true;
}

// Stops any active store trap or polling watch on `c`. g_fence_lock held exclusively.
static void stop_watch_locked(CounterFence* c) {
    if (c->watch.trapped) {
        mem_untrap_stores((const void*)c->address, sizeof(u64));
        c->watch.trapped = false;
    }
    if (c->watch.polling)
        watcher_remove_locked((u32)(c - g_counters));
}

static DWORD WINAPI counter_watcher_proc(void*) {
    struct PollItem {
        u32 index;
        u64 address;
        ID3D12Fence* fence;
        u64 waited;
        bool gpu_signaled;
    };
    PollItem items[COUNTER_CAPACITY];
    u32 done_indices[COUNTER_CAPACITY];
    u64 done_waited[COUNTER_CAPACITY];

    bool slept_initial = false;
    for (;;) {
        u32 n = 0;
        AcquireSRWLockExclusive(&g_fence_lock);
        while (g_polled_count == 0) {
            slept_initial = false;
            SleepConditionVariableSRW(&g_watcher_cv, &g_fence_lock, INFINITE, 0);
        }
        // GPU-signaled counters normally complete on the GPU within a couple of milliseconds; give
        // them an initial grace sleep so the watcher does not contend with submit threads unless a
        // CPU-only counter arrives or a GPU counter actually stalls past the grace window.
        if (!slept_initial && g_polled_cpu_count == 0) {
            slept_initial = true;
            SleepConditionVariableSRW(&g_watcher_cv, &g_fence_lock, COUNTER_POLL_GPU_MS, 0);
            ReleaseSRWLockExclusive(&g_fence_lock);
            continue;
        }
        for (u32 i = 0; i < g_polled_count; i++) {
            u32 idx = g_polled_indices[i];
            const CounterFence& c = g_counters[idx];
            items[n++] = {idx, c.address, c.fence, c.waited, c.gpu_signaled != 0};
        }
        ReleaseSRWLockExclusive(&g_fence_lock);

        u32 done_n = 0;
        for (u32 i = 0; i < n; i++) {
            const PollItem& it = items[i];
            u64 comp = it.fence->GetCompletedValue();
            if (comp == UINT64_MAX || comp >= it.waited || gpu_fence_wait_covered(it.fence, it.waited)) {
                done_indices[done_n] = it.index;
                done_waited[done_n] = it.waited;
                done_n++;
                continue;
            }
            u64 now = 0;
            if (!mem_read_u64((const void*)it.address, &now)) {
                done_indices[done_n] = it.index;
                done_waited[done_n] = it.waited;
                done_n++;
                continue;
            }
            if (now > comp && (!it.gpu_signaled || !gpu_fence_wait_covered(it.fence, now))) {
                release_cpu_writes();
                u64 comp2 = it.fence->GetCompletedValue();
                if (comp2 != UINT64_MAX && now > comp2 &&
                    (!it.gpu_signaled || !gpu_fence_wait_covered(it.fence, now))) {
                    it.fence->Signal(now);
                }
                if (now >= it.waited) {
                    done_indices[done_n] = it.index;
                    done_waited[done_n] = it.waited;
                    done_n++;
                }
            }
        }

        AcquireSRWLockExclusive(&g_fence_lock);
        for (u32 i = 0; i < done_n; i++) {
            CounterFence* c = &g_counters[done_indices[i]];
            if (c->watch.polling && c->waited <= done_waited[i])
                watcher_remove_locked(done_indices[i]);
        }
        if (g_polled_count > 0) {
            DWORD delay = g_polled_cpu_count > 0 ? COUNTER_POLL_CPU_MS : COUNTER_POLL_GPU_MS;
            SleepConditionVariableSRW(&g_watcher_cv, &g_fence_lock, delay, 0);
        } else {
            slept_initial = false;
        }
        ReleaseSRWLockExclusive(&g_fence_lock);
    }
    return 0;
}

void console_counter_note_gpu_signal(ID3D12Fence* fence) {
    for (u32 i = fence_hash(fence), n = 0; n < COUNTER_CAPACITY; i = (i + 1) & (COUNTER_CAPACITY - 1), n++) {
        long entry = g_counter_by_fence[i];
        if (!entry)
            return;
        CounterFence* c = &g_counters[entry - 1];
        if (*(ID3D12Fence* const volatile*)&c->fence == fence) {
            if (!c->gpu_signaled && InterlockedExchange(&c->gpu_signaled, 1) == 0) {
                bool wake_watcher = false;
                AcquireSRWLockExclusive(&g_fence_lock);
                if (c->watch.polling && c->poll_is_cpu) {
                    c->poll_is_cpu = false;
                    g_polled_cpu_count--;
                }
                u64 comp = c->fence->GetCompletedValue();
                CounterWatchAction act =
                    counter_watch_on_gpu_signal(&c->watch, comp == UINT64_MAX ? c->waited : comp, c->waited);
                if (act == COUNTER_WATCH_STOP) {
                    stop_watch_locked(c);
                } else if (act == COUNTER_WATCH_UNTRAP_AND_POLL) {
                    mem_untrap_stores((const void*)c->address, sizeof(u64));
                    c->watch.trapped = false;
                    if (!watcher_add_locked(c, &wake_watcher)) {
                        mem_trap_stores((const void*)c->address, sizeof(u64));
                        c->watch.trapped = true;
                    }
                }
                ReleaseSRWLockExclusive(&g_fence_lock);
                if (wake_watcher)
                    WakeConditionVariable(&g_watcher_cv);
            }
            return;
        }
    }
}

// GPU work on a queue waits for the counter at `address` to reach `value`. Titles release such work
// by storing the value from the CPU, which the trap or counter watcher reports; armed before the
// counter is read, so no store is missed.
//
// Where the CPU stored the value already, signaling the fence releases that work at once, so the page
// tables' copies must be done first. Only the waiting queue's work needs them when no queue ever signals
// the counter and no other wait on it is pending (every pending wait on such a counter armed a watch):
// then they are waited for on `desktop`'s timeline (if given) instead of by this thread. A counter a queue
// signals too may have waits on other queues that are covered by that signal and armed nothing; those
// would run before the copies land.
bool console_counter_wait(u64 address, u64 value, ID3D12CommandQueue* desktop) {
    bool queue_synced = false;
    bool wake_watcher = false;
    AcquireSRWLockExclusive(&g_fence_lock);
    CounterFence* c = find_counter(address);
    ID3D12Fence* fence = c && c->address == address ? c->fence : nullptr;
    if (fence) {
        bool only_this_wait = desktop && !c->watch.trapped && !c->watch.polling && !c->gpu_signaled;
        if (value > c->waited) {
            c->waited = value;
            c->watch.false_share_streak = 0;
        }
        u64 completed = fence->GetCompletedValue();
        u64 now = *(volatile u64*)address;
        CounterWatchAction act = counter_watch_on_wait(
            &c->watch, c->gpu_signaled != 0, now, completed == UINT64_MAX ? c->waited : completed, c->waited);
        if (act == COUNTER_WATCH_ARM_TRAP) {
            mem_trap_stores((const void*)address, sizeof(u64));
            c->watch.trapped = true;
            // Re-read after arming the trap so a store racing with mem_trap_stores isn't missed.
            now = *(volatile u64*)address;
        } else if (act == COUNTER_WATCH_START_POLL || act == COUNTER_WATCH_UNTRAP_AND_POLL) {
            if (c->watch.trapped) {
                mem_untrap_stores((const void*)c->address, sizeof(u64));
                c->watch.trapped = false;
            }
            if (!watcher_add_locked(c, &wake_watcher) && !c->watch.trapped) {
                mem_trap_stores((const void*)address, sizeof(u64));
                c->watch.trapped = true;
                now = *(volatile u64*)address;
            }
        }
        if (completed != UINT64_MAX && now > completed &&
            (!c->gpu_signaled || !gpu_fence_wait_covered(fence, now))) {
            if (only_this_wait) {
                release_cpu_writes_for_queue(desktop);
                queue_synced = true;
            } else {
                release_cpu_writes();
            }
            fence->Signal(now);
            completed = now;
        }
        u64 reached = (completed != UINT64_MAX && completed > now) ? completed : now;
        if (reached >= c->waited)
            stop_watch_locked(c);
        if (g_polled_count == 0)
            wake_watcher = false;
    }
    ReleaseSRWLockExclusive(&g_fence_lock);
    if (wake_watcher)
        WakeConditionVariable(&g_watcher_cv);
    return queue_synced;
}

// A CPU store into a counter GPU work waits on: the counter's fence follows it.
static void on_counter_store(u64 base, u64) {
    bool wake_watcher = false;
    AcquireSRWLockExclusive(&g_fence_lock);
    CounterFence* c = find_counter(base);
    if (c && c->address == base) {
        u64 value = *(volatile u64*)base;
        u64 comp = c->fence->GetCompletedValue();
        bool signaled_cpu = false;
        if (comp != UINT64_MAX && value > comp &&
            (!c->gpu_signaled || !gpu_fence_wait_covered(c->fence, value))) {
            release_cpu_writes();
            c->fence->Signal(value);
            comp = value;
            signaled_cpu = true;
        }
        CounterWatchAction act =
            counter_watch_on_store(&c->watch, c->gpu_signaled != 0, value, comp == UINT64_MAX ? value : comp,
                                   c->waited, signaled_cpu);
        if (act == COUNTER_WATCH_STOP) {
            stop_watch_locked(c);
        } else if (act == COUNTER_WATCH_UNTRAP_AND_POLL) {
            mem_untrap_stores((const void*)c->address, sizeof(u64));
            c->watch.trapped = false;
            if (!watcher_add_locked(c, &wake_watcher)) {
                mem_trap_stores((const void*)c->address, sizeof(u64));
                c->watch.trapped = true;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_fence_lock);
    if (wake_watcher)
        WakeConditionVariable(&g_watcher_cv);
}

void console_fences_dump() {
    bool locked = TryAcquireSRWLockShared(&g_fence_lock) != 0;
    LOG_I("d3d12", "---- console fences/counters%s (counters=%u) ----",
          locked ? "" : " (g_fence_lock held)", g_counter_count);
    if (locked) {
        u32 live_fences = 0;
        u32 mismatched = 0;
        for (u32 b = 0; b < FENCE_MAX_BLOCKS && g_blocks[b]; b++) {
            FenceBlock* block = g_blocks[b];
            for (u32 i = 0; i < FENCE_BLOCK_SLOTS; i++) {
                ConsoleFence* f = block->owners[i];
                if (!f || !f->desktop)
                    continue;
                live_fences++;
                u64 comp = f->desktop->GetCompletedValue();
                u64 mem_val = f->value ? *f->value : 0;
                if (comp != mem_val)
                    mismatched++;
                LOG_I("d3d12", "  fence desktop=0x%llx addr=0x%llx completed=%llu mem=%llu",
                      (unsigned long long)(uintptr_t)f->desktop, (unsigned long long)(uintptr_t)f->value,
                      (unsigned long long)comp, (unsigned long long)mem_val);
            }
        }
        u32 stuck_counters = 0;
        for (u32 i = 0; i < COUNTER_CAPACITY; i++) {
            const CounterFence& c = g_counters[i];
            if (!c.address || !c.fence)
                continue;
            u64 comp = c.fence->GetCompletedValue();
            if (comp < c.waited || c.watch.trapped || c.watch.polling)
                stuck_counters++;
            if (mem_is_mapped((const void*)c.address, sizeof(u64))) {
                u64 mem_val = *(volatile u64*)c.address;
                LOG_I("d3d12",
                      "  counter addr=0x%llx desktop=0x%llx completed=%llu waited=%llu mem=%llu trapped=%d "
                      "polling=%d",
                      (unsigned long long)c.address, (unsigned long long)(uintptr_t)c.fence,
                      (unsigned long long)comp, (unsigned long long)c.waited, (unsigned long long)mem_val,
                      (int)c.watch.trapped, (int)c.watch.polling);
            } else {
                LOG_I("d3d12",
                      "  counter addr=0x%llx desktop=0x%llx completed=%llu waited=%llu mem=<unmapped> "
                      "trapped=%d polling=%d",
                      (unsigned long long)c.address, (unsigned long long)(uintptr_t)c.fence,
                      (unsigned long long)comp, (unsigned long long)c.waited, (int)c.watch.trapped,
                      (int)c.watch.polling);
            }
        }
        LOG_I("d3d12", "  live_fences=%u mismatched=%u stuck_or_trapped_counters=%u counters=%u", live_fences,
              mismatched, stuck_counters, g_counter_count);
        ReleaseSRWLockShared(&g_fence_lock);
    }
}

void console_fence_init() {
    mem_set_store_listener(on_counter_store);
    g_fence_table = console_build_table("ID3D12Fence", k_fence_entries, ARRAY_COUNT(k_fence_entries),
                                        k_fence_impl, ARRAY_COUNT(k_fence_impl));
}

HRESULT console_create_fence(ConsoleDevice* device, UINT64 initial_value, D3D12_FENCE_FLAGS flags, REFIID iid,
                             void** out) {
    const D3D12_FENCE_FLAGS desktop_flags =
        D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER | D3D12_FENCE_FLAG_NON_MONITORED;
    if (flags & ~desktop_flags)
        LOG_W("d3d12", "CreateFence: ignoring console fence flags 0x%x", flags & ~desktop_flags);

    ID3D12Fence1* desktop = nullptr;
    HRESULT hr = device->desktop->CreateFence(initial_value, flags & desktop_flags, IID_PPV_ARGS(&desktop));
    if (FAILED(hr)) {
        LOG_E("d3d12", "CreateFence(%llu, 0x%x) failed (0x%08lx)", initial_value, flags, (unsigned long)hr);
        return hr;
    }
    ConsoleFence* fence =
        (ConsoleFence*)console_alloc(sizeof(ConsoleFence), &k_fence_class, g_fence_table, desktop);
    fence->desktop = desktop;
    fence->value = claim_slot(fence);
    if (!fence->value) {
        LOG_E("d3d12", "CreateFence: no memory for the fence value");
        console_release(fence);
        return E_OUTOFMEMORY;
    }
    *fence->value = initial_value;
    return console_return(fence, iid, out);
}
