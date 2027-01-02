// XTaskQueue: callback queues with per-port dispatch modes, built on the Windows thread pool.
//
// Lifetime: a queue is reference counted by its handles and by every callback submitted through
// it, so it stays alive until its last callback has run. Ports are reference counted by the
// queues using them (composite queues share ports) and by pending thread-pool callbacks.
// Delayed callbacks wait in one runtime-wide list driven by a single thread-pool timer.

#include "hle/xgameruntime/task_queue.h"

#include <atomic>
#include <stdlib.h>

#include "common/log.h"
#include "common/thread_slot.h"
#include "hle/xgameruntime/async.h"
#include "hle/xgameruntime/runtime_api.h"

#define QUEUE_MAGIC  0x51545851u // "QXTQ"
#define PORT_MAGIC   0x50545851u // "QXTP"
#define MAX_MONITORS 32

typedef void CALLBACK TaskMonitorCallback(void* context, TaskQueue* queue, TaskPortId port);

struct TaskPort;

struct TaskEntry {
    TaskEntry* next;
    TaskCallback* callback;
    void* context;
    TaskQueue* owner; // queue the callback was submitted through; holds a reference to it
    TaskPort* port;
    u64 due; // GetTickCount64() time, for delayed entries
};

// A registration is shared by the queue's two port slots. Snapshot references
// preserve the record, but unregister disables future calls and drains active ones.
struct TaskMonitorCall {
    TaskMonitorCall* next;
    DWORD thread;
};

struct TaskMonitor {
    u64 token;
    void* context;
    TaskMonitorCallback* callback;
    TaskQueue* queue;
    u32 refs; // registration + snapshots, guarded by g_monitor_lock
    bool registered;
    TaskMonitorCall* running;
};

struct MonitorSlot {
    TaskMonitor* monitor;
    TaskPortId port_id;
};

static SRWLOCK g_monitor_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_monitor_idle = CONDITION_VARIABLE_INIT;

struct TaskPort {
    u32 magic;
    TaskDispatchMode mode;
    volatile long refs;
    SRWLOCK lock;
    TaskEntry* head;
    TaskEntry* tail;
    volatile long ready_seq; // bumped on every enqueue; XTaskQueueDispatch waits on it
    volatile long waiters;   // threads currently waiting in XTaskQueueDispatch
    bool draining;           // serialized mode: a thread-pool callback is draining the port
    // Kept by port: a monitor hears of every callback on its queue's ports, also those submitted
    // through composite queues that share them.
    MonitorSlot monitors[MAX_MONITORS];
    std::atomic<u32> monitor_count;
};

struct TaskWaiter {
    TaskWaiter* next;
    TaskQueue* queue;
    TaskPortId port;
    HANDLE handle;
    PTP_WAIT wait;
    TaskCallback* callback;
    void* context;
    u64 token;
    volatile LONG refs; // registration plus any submitted callback
    DWORD running_thread;
    CONDITION_VARIABLE idle;
};

struct TaskQueue {
    u32 magic;
    volatile long refs;
    volatile long active; // callbacks submitted and not yet finished
    volatile long terminated;
    TaskPort* ports[2];
    SRWLOCK waiter_lock;
    TaskWaiter* waiters;
};

static TaskQueue* g_process_queue = nullptr;
static SRWLOCK g_process_queue_lock = SRWLOCK_INIT;

static SRWLOCK g_delayed_lock = SRWLOCK_INIT;
static TaskEntry* g_delayed = nullptr; // sorted by due time
static PTP_TIMER g_delayed_timer = nullptr;

static volatile s64 g_next_token = 1;

// --- ports ---------------------------------------------------------------------------------------

static TaskPort* port_create(TaskDispatchMode mode) {
    TaskPort* p = new TaskPort{};
    p->magic = PORT_MAGIC;
    p->mode = mode;
    p->refs = 1;
    InitializeSRWLock(&p->lock);
    return p;
}

static void port_add_ref(TaskPort* p) {
    InterlockedIncrement(&p->refs);
}

static void port_release(TaskPort* p) {
    if (InterlockedDecrement(&p->refs) == 0) {
        p->magic = 0;
        delete p;
    }
}

static TaskEntry* port_pop(TaskPort* p) {
    AcquireSRWLockExclusive(&p->lock);
    TaskEntry* e = p->head;
    if (e) {
        p->head = e->next;
        if (!p->head)
            p->tail = nullptr;
    }
    ReleaseSRWLockExclusive(&p->lock);
    return e;
}

// --- running callbacks ---------------------------------------------------------------------------

static void queue_add_ref(TaskQueue* q) {
    InterlockedIncrement(&q->refs);
}

// Takes a reference unless the last one is already gone and the queue is being torn down.
static bool queue_try_add_ref(TaskQueue* q) {
    LONG refs;
    do {
        refs = q->refs;
        if (!refs)
            return false;
    } while (InterlockedCompareExchange(&q->refs, refs + 1, refs) != refs);
    return true;
}

static void remove_waiters(TaskQueue* q, u64 token);

static void monitor_release_locked(TaskMonitor* m) {
    if (--m->refs == 0)
        free(m);
}

// Remove both port entries together. No new invocation can enter after the
// registration is disabled, including a notification that already took a snapshot.
static void remove_monitors(TaskQueue* q, u64 token) {
    TaskMonitor* removed[MAX_MONITORS * 2];
    u32 count = 0;
    AcquireSRWLockExclusive(&g_monitor_lock);
    for (TaskPort* p : q->ports) {
        for (u32 i = 0; i < p->monitor_count;) {
            TaskMonitor* m = p->monitors[i].monitor;
            if (m->queue == q && (!token || m->token == token)) {
                if (m->registered) {
                    m->registered = false;
                    removed[count++] = m;
                }
                p->monitors[i] = p->monitors[--p->monitor_count];
            } else {
                ++i;
            }
        }
    }
    const DWORD current = GetCurrentThreadId();
    for (u32 i = 0; i < count; ++i) {
        TaskMonitor* m = removed[i];
        // An invocation may unregister itself; don't join that invocation.
        for (;;) {
            bool other = false;
            for (TaskMonitorCall* call = m->running; call; call = call->next)
                other |= call->thread != current;
            if (!other)
                break;
            SleepConditionVariableSRW(&g_monitor_idle, &g_monitor_lock, INFINITE, 0);
        }
        monitor_release_locked(m); // registration
    }
    ReleaseSRWLockExclusive(&g_monitor_lock);
}

static void queue_release(TaskQueue* q) {
    if (InterlockedDecrement(&q->refs) == 0) {
        remove_waiters(q, 0);
        remove_monitors(q, 0);
        port_release(q->ports[TASK_PORT_WORK]);
        port_release(q->ports[TASK_PORT_COMPLETION]);
        q->magic = 0;
        free(q);
    }
}

static void finish_active(TaskQueue* q) {
    if (InterlockedDecrement(&q->active) == 0)
        WakeByAddressAll((void*)&q->active);
}

#define TASK_ENTRY_POOL_MAX 256u
static SRWLOCK g_entry_pool_lock = SRWLOCK_INIT;
static TaskEntry* g_entry_pool;
static u32 g_entry_pool_count;

static TaskEntry* entry_alloc() {
    AcquireSRWLockExclusive(&g_entry_pool_lock);
    TaskEntry* e = g_entry_pool;
    if (e) {
        g_entry_pool = e->next;
        g_entry_pool_count--;
    }
    ReleaseSRWLockExclusive(&g_entry_pool_lock);
    if (e) {
        e->next = nullptr;
        e->due = 0;
        return e;
    }
    return (TaskEntry*)calloc(1, sizeof(TaskEntry));
}

static void entry_free(TaskEntry* e) {
    AcquireSRWLockExclusive(&g_entry_pool_lock);
    if (g_entry_pool_count < TASK_ENTRY_POOL_MAX) {
        e->next = g_entry_pool;
        g_entry_pool = e;
        g_entry_pool_count++;
        ReleaseSRWLockExclusive(&g_entry_pool_lock);
        return;
    }
    ReleaseSRWLockExclusive(&g_entry_pool_lock);
    free(e);
}

static void run_entry(TaskEntry* e, bool canceled) {
    TaskQueue* q = e->owner;
    TaskCallback* cb = e->callback;
    void* ctx = e->context;
    entry_free(e);
    cb(ctx, canceled);
    finish_active(q);
    queue_release(q);
}

static void CALLBACK pool_run_one(PTP_CALLBACK_INSTANCE, void* context) {
    TaskPort* p = (TaskPort*)context;
    if (TaskEntry* e = port_pop(p))
        run_entry(e, false);
    port_release(p);
}

static void CALLBACK pool_drain(PTP_CALLBACK_INSTANCE, void* context) {
    TaskPort* p = (TaskPort*)context;
    for (;;) {
        AcquireSRWLockExclusive(&p->lock);
        TaskEntry* e = p->head;
        if (!e) {
            p->draining = false;
            ReleaseSRWLockExclusive(&p->lock);
            break;
        }
        p->head = e->next;
        if (!p->head)
            p->tail = nullptr;
        ReleaseSRWLockExclusive(&p->lock);
        run_entry(e, false);
    }
    port_release(p);
}

static void submit_to_pool(TaskPort* p, PTP_SIMPLE_CALLBACK fn) {
    port_add_ref(p);
    if (!TrySubmitThreadpoolCallback(fn, p, nullptr))
        FATAL("TrySubmitThreadpoolCallback failed (%lu)", GetLastError());
}

static void notify_monitors(TaskPort* p) {
    // Only the empty snapshot is lock-free. Slot contents and lifetime still require the lock.
    if (!p->monitor_count.load())
        return;
    MonitorSlot monitors[MAX_MONITORS];
    u32 count = 0;
    AcquireSRWLockExclusive(&g_monitor_lock);
    for (u32 i = 0; i < p->monitor_count; i++) {
        TaskMonitor* m = p->monitors[i].monitor;
        if (queue_try_add_ref(m->queue)) {
            ++m->refs;
            monitors[count++] = p->monitors[i];
        }
    }
    ReleaseSRWLockExclusive(&g_monitor_lock);
    for (u32 i = 0; i < count; i++) {
        TaskMonitor* m = monitors[i].monitor;
        TaskQueue* queue = m->queue;
        AcquireSRWLockExclusive(&g_monitor_lock);
        if (m->registered) {
            TaskMonitorCall call = {m->running, GetCurrentThreadId()};
            m->running = &call;
            ReleaseSRWLockExclusive(&g_monitor_lock);
            m->callback(m->context, queue, monitors[i].port_id);
            AcquireSRWLockExclusive(&g_monitor_lock);
            for (TaskMonitorCall** link = &m->running; *link; link = &(*link)->next) {
                if (*link == &call) {
                    *link = call.next;
                    break;
                }
            }
            WakeAllConditionVariable(&g_monitor_idle);
        }
        monitor_release_locked(m);
        ReleaseSRWLockExclusive(&g_monitor_lock);
        queue_release(queue);
    }
}

// Makes an entry runnable on its port according to the port's dispatch mode.
static void schedule_entry(TaskEntry* e) {
    TaskPort* p = e->port;
    port_add_ref(p); // for the monitors: running the entry can drop its queue's last reference
    if (p->mode == TASK_DISPATCH_IMMEDIATE) {
        run_entry(e, false);
        notify_monitors(p);
        port_release(p);
        return;
    }

    bool start_drain = false;
    AcquireSRWLockExclusive(&p->lock);
    // A native wait may have fired just before termination drained this port.
    if (e->owner->terminated) {
        ReleaseSRWLockExclusive(&p->lock);
        run_entry(e, true);
        port_release(p);
        return;
    }
    e->next = nullptr;
    if (p->tail)
        p->tail->next = e;
    else
        p->head = e;
    p->tail = e;
    InterlockedIncrement(&p->ready_seq);
    if (p->mode == TASK_DISPATCH_SERIALIZED_THREAD_POOL && !p->draining) {
        p->draining = true;
        start_drain = true;
    }
    bool wake = p->waiters > 0;
    ReleaseSRWLockExclusive(&p->lock);
    if (wake)
        WakeByAddressAll((void*)&p->ready_seq);

    if (p->mode == TASK_DISPATCH_THREAD_POOL)
        submit_to_pool(p, pool_run_one);
    else if (start_drain)
        submit_to_pool(p, pool_drain);

    notify_monitors(p);
    port_release(p);
}

// --- delayed callbacks ---------------------------------------------------------------------------

static void arm_delayed_timer_locked() {
    if (!g_delayed) {
        SetThreadpoolTimer(g_delayed_timer, nullptr, 0, 0);
        return;
    }
    u64 now = GetTickCount64();
    u64 wait_ms = g_delayed->due > now ? g_delayed->due - now : 0;
    LARGE_INTEGER due;
    due.QuadPart = -(s64)(wait_ms * 10000); // relative, 100 ns units
    FILETIME ft;
    ft.dwLowDateTime = due.LowPart;
    ft.dwHighDateTime = (DWORD)due.HighPart;
    SetThreadpoolTimer(g_delayed_timer, &ft, 0, 0);
}

static void CALLBACK delayed_timer_fired(PTP_CALLBACK_INSTANCE, void*, PTP_TIMER) {
    AcquireSRWLockExclusive(&g_delayed_lock);
    u64 now = GetTickCount64();
    TaskEntry* due = nullptr;
    TaskEntry** due_tail = &due;
    while (g_delayed && g_delayed->due <= now) {
        TaskEntry* e = g_delayed;
        g_delayed = e->next;
        e->next = nullptr;
        *due_tail = e;
        due_tail = &e->next;
    }
    arm_delayed_timer_locked();
    ReleaseSRWLockExclusive(&g_delayed_lock);

    while (due) {
        TaskEntry* e = due;
        due = e->next;
        schedule_entry(e);
    }
}

static void add_delayed(TaskEntry* e) {
    AcquireSRWLockExclusive(&g_delayed_lock);
    // Termination may already have swept the timer list since admission.
    if (e->owner->terminated) {
        ReleaseSRWLockExclusive(&g_delayed_lock);
        run_entry(e, true);
        return;
    }
    TaskEntry** link = &g_delayed;
    while (*link && (*link)->due <= e->due)
        link = &(*link)->next;
    e->next = *link;
    *link = e;
    if (g_delayed == e)
        arm_delayed_timer_locked();
    ReleaseSRWLockExclusive(&g_delayed_lock);
}

// --- queues --------------------------------------------------------------------------------------

static TaskQueue* queue_create(TaskPort* work, TaskPort* completion) {
    TaskQueue* q = (TaskQueue*)calloc(1, sizeof(TaskQueue));
    q->magic = QUEUE_MAGIC;
    q->refs = 1;
    q->ports[TASK_PORT_WORK] = work;
    q->ports[TASK_PORT_COMPLETION] = completion;
    return q;
}

static bool valid_queue(const TaskQueue* q) {
    return q && q->magic == QUEUE_MAGIC;
}
static bool valid_port(const TaskPort* p) {
    return p && p->magic == PORT_MAGIC;
}
static bool valid_mode(u32 mode) {
    return mode <= TASK_DISPATCH_IMMEDIATE;
}

static ThreadSlot g_time_sensitive;

void task_queue_init() {
    g_time_sensitive.init();
    g_delayed_timer = CreateThreadpoolTimer(delayed_timer_fired, nullptr, nullptr);
    if (!g_delayed_timer)
        FATAL("CreateThreadpoolTimer failed (%lu)", GetLastError());
    g_process_queue =
        queue_create(port_create(TASK_DISPATCH_THREAD_POOL), port_create(TASK_DISPATCH_THREAD_POOL));
}

TaskQueue* task_queue_acquire(TaskQueue* handle) {
    if (handle) {
        if (!valid_queue(handle))
            return nullptr;
        queue_add_ref(handle);
        return handle;
    }
    AcquireSRWLockShared(&g_process_queue_lock);
    TaskQueue* q = g_process_queue;
    if (q)
        queue_add_ref(q);
    ReleaseSRWLockShared(&g_process_queue_lock);
    return q;
}

void task_queue_release(TaskQueue* queue) {
    queue_release(queue);
}

HRESULT task_queue_submit(TaskQueue* q, TaskPortId port, u32 delay_ms, void* context,
                          TaskCallback* callback) {
    if (!valid_queue(q) || port > TASK_PORT_COMPLETION || !callback)
        return E_INVALIDARG;
    if (q->terminated)
        return E_ABORT;
    // Recheck after reserving: the idle wait must include every accepted
    // submission, even one that hasn't reached the port or timer list yet.
    InterlockedIncrement(&q->active);
    if (q->terminated) {
        finish_active(q);
        return E_ABORT;
    }

    TaskEntry* e = entry_alloc();
    e->callback = callback;
    e->context = context;
    e->owner = q;
    e->port = q->ports[port];
    queue_add_ref(q);

    if (delay_ms) {
        e->due = GetTickCount64() + delay_ms;
        add_delayed(e);
    } else {
        schedule_entry(e);
    }
    return S_OK;
}

// --- handle waits --------------------------------------------------------------------------------
//
// One native wait per registration. It is one-shot: only the dispatched callback re-arms it,
// so a signaled manual-reset event can't fill an undrained port or run its callback concurrently.
static void waiter_release(TaskWaiter* w) {
    if (!InterlockedDecrement(&w->refs))
        free(w);
}

static void CALLBACK dispatch_waiter(void* context, bool canceled) {
    TaskWaiter* w = (TaskWaiter*)context;
    TaskQueue* q = w->queue;
    AcquireSRWLockExclusive(&q->waiter_lock);
    if (w->wait) {
        w->running_thread = GetCurrentThreadId();
        ReleaseSRWLockExclusive(&q->waiter_lock);
        w->callback(w->context, canceled);
        AcquireSRWLockExclusive(&q->waiter_lock);
        w->running_thread = 0;
        WakeAllConditionVariable(&w->idle);
        if (w->wait && !q->terminated)
            SetThreadpoolWait(w->wait, w->handle, nullptr);
    }
    ReleaseSRWLockExclusive(&q->waiter_lock);
    waiter_release(w);
}

static void CALLBACK waiter_signaled(PTP_CALLBACK_INSTANCE instance, void* context, PTP_WAIT, TP_WAIT_RESULT) {
    TaskWaiter* w = (TaskWaiter*)context;
    TaskQueue* q = w->queue;
    // The last queue close drains the native waits before freeing q. Don't resurrect a queue
    // whose last reference is already gone, or hold a permanent queue -> waiter -> queue cycle.
    if (!queue_try_add_ref(q))
        return;
    InterlockedIncrement(&w->refs);
    // Immediate dispatch, monitors and the final queue release can all unregister this wait.
    DisassociateCurrentThreadFromCallback(instance);
    if (FAILED(task_queue_submit(q, w->port, 0, w, dispatch_waiter)))
        waiter_release(w);
    queue_release(q);
}

static void remove_waiters(TaskQueue* q, u64 token) {
    AcquireSRWLockExclusive(&q->waiter_lock);
    TaskWaiter** link = &q->waiters;
    while (*link && token && (*link)->token != token)
        link = &(*link)->next;
    while (*link) {
        TaskWaiter* w = *link;
        *link = w->next;
        PTP_WAIT wait = w->wait;
        w->wait = nullptr; // queued deliveries may outlive unregister; never touch guest context
        SetThreadpoolWait(wait, nullptr, nullptr);
        while (w->running_thread && w->running_thread != GetCurrentThreadId())
            SleepConditionVariableSRW(&w->idle, &q->waiter_lock, INFINITE, 0);
        ReleaseSRWLockExclusive(&q->waiter_lock);
        WaitForThreadpoolWaitCallbacks(wait, TRUE);
        CloseThreadpoolWait(wait);
        waiter_release(w);
        if (token)
            return;
        AcquireSRWLockExclusive(&q->waiter_lock);
    }
    ReleaseSRWLockExclusive(&q->waiter_lock);
}

static HRESULT WINAPI XTaskQueueRegisterWaiter(RuntimeSelf, TaskQueue* q, u32 port, HANDLE handle,
                                               void* context, TaskCallback* callback, u64* token) {
    if (!valid_queue(q) || port > TASK_PORT_COMPLETION || !handle || handle == INVALID_HANDLE_VALUE ||
        !callback || !token)
        return E_INVALIDARG;
    TaskWaiter* w = (TaskWaiter*)calloc(1, sizeof(TaskWaiter));
    if (!w)
        return E_OUTOFMEMORY;
    w->wait = CreateThreadpoolWait(waiter_signaled, w, nullptr);
    if (!w->wait) {
        HRESULT hr = HRESULT_FROM_WIN32(GetLastError());
        free(w);
        return hr;
    }
    w->refs = 1;
    w->queue = q;
    w->port = (TaskPortId)port;
    w->handle = handle;
    w->callback = callback;
    w->context = context;
    AcquireSRWLockExclusive(&q->waiter_lock);
    if (q->terminated) {
        ReleaseSRWLockExclusive(&q->waiter_lock);
        CloseThreadpoolWait(w->wait);
        free(w);
        return E_ABORT;
    }
    *token = w->token = (u64)InterlockedIncrement64(&g_next_token);
    w->next = q->waiters;
    q->waiters = w;
    SetThreadpoolWait(w->wait, handle, nullptr);
    ReleaseSRWLockExclusive(&q->waiter_lock);
    return S_OK;
}

static void WINAPI XTaskQueueUnregisterWaiter(RuntimeSelf, TaskQueue* q, u64 token) {
    if (valid_queue(q) && token)
        remove_waiters(q, token);
}

// Removes every pending callback submitted through q, from its ports and the delayed list.
static TaskEntry* take_pending(TaskQueue* q) {
    TaskEntry* taken = nullptr;
    for (u32 i = 0; i < 2; i++) {
        TaskPort* p = q->ports[i];
        AcquireSRWLockExclusive(&p->lock);
        TaskEntry** link = &p->head;
        p->tail = nullptr;
        while (*link) {
            TaskEntry* e = *link;
            if (e->owner == q) {
                *link = e->next;
                e->next = taken;
                taken = e;
            } else {
                p->tail = e;
                link = &e->next;
            }
        }
        ReleaseSRWLockExclusive(&p->lock);
    }
    AcquireSRWLockExclusive(&g_delayed_lock);
    TaskEntry** link = &g_delayed;
    while (*link) {
        TaskEntry* e = *link;
        if (e->owner == q) {
            *link = e->next;
            e->next = taken;
            taken = e;
        } else {
            link = &e->next;
        }
    }
    arm_delayed_timer_locked();
    ReleaseSRWLockExclusive(&g_delayed_lock);
    return taken;
}

static void wait_until_idle(TaskQueue* q) {
    for (;;) {
        long active = q->active;
        if (active == 0)
            return;
        WaitOnAddress(&q->active, &active, sizeof(active), INFINITE);
    }
}

struct TerminateRequest {
    TaskQueue* queue;
    void* context;
    void(CALLBACK* callback)(void* context);
};

static void finish_terminate(TaskQueue* q, void* context, void(CALLBACK* callback)(void*)) {
    wait_until_idle(q);
    remove_waiters(q, 0);
    if (callback)
        callback(context);
}

static void CALLBACK pool_finish_terminate(PTP_CALLBACK_INSTANCE, void* param) {
    TerminateRequest* req = (TerminateRequest*)param;
    finish_terminate(req->queue, req->context, req->callback);
    queue_release(req->queue);
    free(req);
}

// --- XTaskQueue API ------------------------------------------------------------------------------

static HRESULT WINAPI XTaskQueueCreate(RuntimeSelf, u32 work_mode, u32 completion_mode, TaskQueue** out) {
    if (!out || !valid_mode(work_mode) || !valid_mode(completion_mode))
        return E_INVALIDARG;
    *out = queue_create(port_create((TaskDispatchMode)work_mode),
                        port_create((TaskDispatchMode)completion_mode));
    return S_OK;
}

static HRESULT WINAPI XTaskQueueCreateComposite(RuntimeSelf, TaskPort* work, TaskPort* completion,
                                                TaskQueue** out) {
    if (!out || !valid_port(work) || !valid_port(completion))
        return E_INVALIDARG;
    port_add_ref(work);
    port_add_ref(completion);
    *out = queue_create(work, completion);
    return S_OK;
}

static HRESULT WINAPI XTaskQueueGetPort(RuntimeSelf, TaskQueue* q, u32 port, TaskPort** out) {
    if (!out || !valid_queue(q) || port > TASK_PORT_COMPLETION)
        return E_INVALIDARG;
    *out = q->ports[port];
    return S_OK;
}

static HRESULT WINAPI XTaskQueueDuplicateHandle(RuntimeSelf, TaskQueue* q, TaskQueue** out) {
    if (!out || !valid_queue(q))
        return E_INVALIDARG;
    queue_add_ref(q);
    *out = q;
    return S_OK;
}

static bool WINAPI XTaskQueueDispatch(RuntimeSelf, TaskQueue* q, u32 port, u32 timeout_ms) {
    if (!valid_queue(q) || port > TASK_PORT_COMPLETION)
        return false;
    TaskPort* p = q->ports[port];
    u64 start = GetTickCount64();
    for (;;) {
        long seq = p->ready_seq;
        if (TaskEntry* e = port_pop(p)) {
            run_entry(e, false);
            return true;
        }
        if (timeout_ms == 0)
            return false;
        DWORD wait_ms = INFINITE;
        if (timeout_ms != INFINITE) {
            u64 elapsed = GetTickCount64() - start;
            if (elapsed >= timeout_ms)
                return false;
            wait_ms = (DWORD)(timeout_ms - elapsed);
        }
        InterlockedIncrement(&p->waiters);
        if (p->ready_seq == seq)
            WaitOnAddress(&p->ready_seq, &seq, sizeof(seq), wait_ms);
        InterlockedDecrement(&p->waiters);
    }
}

static void WINAPI XTaskQueueCloseHandle(RuntimeSelf, TaskQueue* q) {
    if (valid_queue(q))
        queue_release(q);
}

static HRESULT WINAPI XTaskQueueSubmitCallback(RuntimeSelf, TaskQueue* q, u32 port, void* context,
                                               TaskCallback* callback) {
    return task_queue_submit(q, (TaskPortId)port, 0, context, callback);
}

static HRESULT WINAPI XTaskQueueSubmitDelayedCallback(RuntimeSelf, TaskQueue* q, u32 port, u32 delay_ms,
                                                      void* context, TaskCallback* callback) {
    return task_queue_submit(q, (TaskPortId)port, delay_ms, context, callback);
}

// Cancels pending callbacks (invoking them with canceled = true), waits for running ones, then
// invokes the terminated callback. With wait = false the waiting happens on the thread pool.
static HRESULT WINAPI XTaskQueueTerminate(RuntimeSelf, TaskQueue* q, bool wait, void* context,
                                          void(CALLBACK* callback)(void*)) {
    if (!valid_queue(q))
        return E_INVALIDARG;
    if (InterlockedExchange(&q->terminated, 1))
        return E_ABORT;

    queue_add_ref(q);
    TaskEntry* canceled = take_pending(q);
    while (canceled) {
        TaskEntry* e = canceled;
        canceled = e->next;
        run_entry(e, true);
    }

    if (wait) {
        finish_terminate(q, context, callback);
        queue_release(q);
        return S_OK;
    }
    TerminateRequest* req = (TerminateRequest*)calloc(1, sizeof(TerminateRequest));
    req->queue = q;
    req->context = context;
    req->callback = callback;
    if (!TrySubmitThreadpoolCallback(pool_finish_terminate, req, nullptr))
        FATAL("TrySubmitThreadpoolCallback failed (%lu)", GetLastError());
    return S_OK;
}

static HRESULT WINAPI XTaskQueueRegisterMonitor(RuntimeSelf, TaskQueue* q, void* context,
                                                TaskMonitorCallback* callback, u64* token) {
    if (!valid_queue(q) || !callback || !token)
        return E_INVALIDARG;
    TaskMonitor* m = (TaskMonitor*)calloc(1, sizeof(TaskMonitor));
    if (!m)
        return E_OUTOFMEMORY;
    m->token = (u64)InterlockedIncrement64(&g_next_token);
    m->context = context;
    m->callback = callback;
    m->queue = q;
    m->refs = 1;
    m->registered = true;
    AcquireSRWLockExclusive(&g_monitor_lock);
    TaskPort *work = q->ports[TASK_PORT_WORK], *completion = q->ports[TASK_PORT_COMPLETION];
    // Both checks precede either publication, even for a composite using one port twice.
    if (work->monitor_count >= MAX_MONITORS || completion->monitor_count >= MAX_MONITORS ||
        (work == completion && work->monitor_count + 2 > MAX_MONITORS)) {
        ReleaseSRWLockExclusive(&g_monitor_lock);
        free(m);
        LOG_E("xgr", "XTaskQueueRegisterMonitor: more than %u monitors on one port", MAX_MONITORS);
        return E_OUTOFMEMORY;
    }
    work->monitors[work->monitor_count++] = {m, TASK_PORT_WORK};
    completion->monitors[completion->monitor_count++] = {m, TASK_PORT_COMPLETION};
    *token = m->token;
    ReleaseSRWLockExclusive(&g_monitor_lock);
    return S_OK;
}

static void WINAPI XTaskQueueUnregisterMonitor(RuntimeSelf, TaskQueue* q, u64 token) {
    if (valid_queue(q) && token)
        remove_monitors(q, token);
}

// Returns a new handle to the process queue, which the caller closes.
static bool WINAPI XTaskQueueGetCurrentProcessTaskQueue(RuntimeSelf, TaskQueue** out) {
    TaskQueue* q = task_queue_acquire(nullptr);
    *out = q;
    return q != nullptr;
}

static void WINAPI XTaskQueueSetCurrentProcessTaskQueue(RuntimeSelf, TaskQueue* q) {
    if (q && !valid_queue(q))
        return;
    if (q)
        queue_add_ref(q);
    AcquireSRWLockExclusive(&g_process_queue_lock);
    TaskQueue* old = g_process_queue;
    g_process_queue = q;
    ReleaseSRWLockExclusive(&g_process_queue_lock);
    if (old)
        queue_release(old);
}

// --- XThread -------------------------------------------------------------------------------------
// "Time sensitive" threads must not call runtime APIs that may block. The flag is only used for
// the title's own diagnostics, so we track it and never complain.

static HRESULT WINAPI XThreadSetTimeSensitive(RuntimeSelf, bool value) {
    g_time_sensitive.set(value ? 1 : 0);
    return S_OK;
}

static bool WINAPI XThreadIsTimeSensitive(RuntimeSelf) {
    return g_time_sensitive.get() != 0;
}
static HRESULT WINAPI XThreadVerifyNotTimeSensitive(RuntimeSelf) {
    return S_OK;
}
static void WINAPI XThreadAssertNotTimeSensitive(RuntimeSelf) {}

// --- interface table -----------------------------------------------------------------------------

static const GUID k_XTaskQueue_iids[] = {
    {0x073b7dcb, 0x1fcf, 0x4030, {0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28}},
};

static const RuntimeMethod k_XTaskQueue_methods[] = {
    {3, "XAsyncGetStatus", (void*)&XAsyncGetStatus},
    {4, "XAsyncGetResultSize", (void*)&XAsyncGetResultSize},
    {5, "XAsyncCancel", (void*)&XAsyncCancel},
    {6, "XAsyncRun", (void*)&XAsyncRun},
    {7, "XAsyncBegin", (void*)&XAsyncBegin},
    {9, "XAsyncSchedule", (void*)&XAsyncSchedule},
    {10, "XAsyncComplete", (void*)&XAsyncComplete},
    {11, "XAsyncGetResult", (void*)&XAsyncGetResult},
    {12, "XTaskQueueCreate", (void*)&XTaskQueueCreate},
    {13, "XTaskQueueCreateComposite", (void*)&XTaskQueueCreateComposite},
    {14, "XTaskQueueGetPort", (void*)&XTaskQueueGetPort},
    {15, "XTaskQueueDuplicateHandle", (void*)&XTaskQueueDuplicateHandle},
    {16, "XTaskQueueDispatch", (void*)&XTaskQueueDispatch},
    {17, "XTaskQueueCloseHandle", (void*)&XTaskQueueCloseHandle},
    {18, "XTaskQueueSubmitCallback", (void*)&XTaskQueueSubmitCallback},
    {19, "XTaskQueueSubmitDelayedCallback", (void*)&XTaskQueueSubmitDelayedCallback},
    {20, "XTaskQueueRegisterWaiter", (void*)&XTaskQueueRegisterWaiter},
    {21, "XTaskQueueUnregisterWaiter", (void*)&XTaskQueueUnregisterWaiter},
    {22, "XTaskQueueTerminate", (void*)&XTaskQueueTerminate},
    {23, "XTaskQueueRegisterMonitor", (void*)&XTaskQueueRegisterMonitor},
    {24, "XTaskQueueUnregisterMonitor", (void*)&XTaskQueueUnregisterMonitor},
    {25, "XTaskQueueGetCurrentProcessTaskQueue", (void*)&XTaskQueueGetCurrentProcessTaskQueue},
    {26, "XTaskQueueSetCurrentProcessTaskQueue", (void*)&XTaskQueueSetCurrentProcessTaskQueue},
    {27, "XThreadSetTimeSensitive", (void*)&XThreadSetTimeSensitive},
    {28, "XThreadVerifyNotTimeSensitive", (void*)&XThreadVerifyNotTimeSensitive},
    {29, "XThreadAssertNotTimeSensitive", (void*)&XThreadAssertNotTimeSensitive},
    {30, "XThreadIsTimeSensitive", (void*)&XThreadIsTimeSensitive},
};

extern const RuntimeApi g_runtime_api_XTaskQueue =
    RUNTIME_API("XTaskQueue", &k_XTaskQueue_iids[0], k_XTaskQueue_iids, k_XTaskQueue_methods);
