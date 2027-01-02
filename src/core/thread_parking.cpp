#include "core/thread_parking.h"
#include "common/thread_slot.h"

// What a thread is held by.
enum : LONG {
    RUNNING,
    SUSPENDED, // by another thread
    WAITING,   // in park_self
    DELAYED,   // not yet: it parks itself at the end of its ParkingDelay
};

struct alignas(64) ParkedThread {
    volatile LONG id;
    volatile LONG state;
    volatile LONG delays;
    volatile LONG priority; // the last it got, 0 before that; Windows has the last to run at
};

// By thread id, never removed: a thread that ended was running, so one that gets its id starts right.
static ParkedThread g_threads[4096];
static SetPriorityFn g_set;
static ThreadSlot g_self_slot;
static INIT_ONCE g_slot_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK init_self_slot(PINIT_ONCE, void*, void**) {
    g_self_slot.init();
    return TRUE;
}

void thread_parking_enable(SetPriorityFn set) {
    InitOnceExecuteOnce(&g_slot_once, init_self_slot, nullptr, nullptr);
    InterlockedExchangePointer((void* volatile*)&g_set, (void*)set);
}

// Without locks: the thread that holds one could be stopped.
static ParkedThread* find_thread(DWORD id) {
    for (u32 i = 0; id && i < ARRAY_COUNT(g_threads); i++) {
        ParkedThread* t = &g_threads[(id / 4 + i) % ARRAY_COUNT(g_threads)];
        LONG found = t->id;
        if (!found)
            found = InterlockedCompareExchange(&t->id, (LONG)id, 0);
        if (!found || found == (LONG)id)
            return t;
    }
    return nullptr; // it keeps Windows' behavior
}

static bool change_state(ParkedThread* t, LONG from, LONG to) {
    return InterlockedCompareExchange(&t->state, to, from) == from;
}

// Whoever changes the state looks at the priority after that, and whoever changes the priority at the state:
// when two threads set it at the same time, the last one's holds.

// The calling thread.
static void park_self(ParkedThread* t) {
    while (t->priority <= PARKED_PRIORITY && !change_state(t, RUNNING, WAITING) &&
           !change_state(t, DELAYED, WAITING))
        SwitchToThread(); // it's being suspended
    LONG waiting = WAITING;
    while (t->state == WAITING) {
        if (t->priority > PARKED_PRIORITY)
            change_state(t, WAITING, RUNNING);
        else
            WaitOnAddress(&t->state, &waiting, sizeof(waiting), INFINITE);
    }
}

// Doesn't wait for the thread to stop: it can't while busier ones keep it off its processor, but it won't
// get back to its code either.
static void park_other(ParkedThread* t, HANDLE thread) {
    if (t->state != RUNNING || SuspendThread(thread) == (DWORD)-1)
        return;
    if (!change_state(t, RUNNING, SUSPENDED) || (t->delays && change_state(t, SUSPENDED, DELAYED)) ||
        (t->priority > PARKED_PRIORITY && change_state(t, SUSPENDED, RUNNING)))
        ResumeThread(thread);
}

bool thread_set_priority(HANDLE thread, LONG priority, LONG* status) {
    // It's a system call to the title: a thread that is parked in it has done what it called it for.
    ParkingDelay delay;
    DWORD id = g_set ? GetThreadId(thread) : 0;
    ParkedThread* t = find_thread(id);
    if (!t)
        return false;
    *status = 0;
    InterlockedExchange(&t->priority, priority);
    if (priority > PARKED_PRIORITY) {
        *status = g_set(thread, priority);
        LONG state = InterlockedExchange(&t->state, RUNNING);
        if (state == SUSPENDED)
            ResumeThread(thread);
        else if (state == WAITING)
            WakeByAddressAll((void*)&t->state);
        if (t->priority > PARKED_PRIORITY)
            return true;
    }
    if (id == GetCurrentThreadId())
        park_self(t);
    else
        park_other(t, thread);
    return true;
}

bool thread_parked_priority(HANDLE thread, LONG* priority) {
    ParkedThread* t = find_thread(g_set ? GetThreadId(thread) : 0);
    if (!t)
        return false;
    *priority = t->priority; // also while it's still being parked
    return *priority && *priority <= PARKED_PRIORITY;
}

static ParkedThread* find_self_thread() {
    if (ParkedThread* cached = (ParkedThread*)g_self_slot.get())
        return cached;
    ParkedThread* t = find_thread(GetCurrentThreadId());
    if (t)
        g_self_slot.set((uptr)t);
    return t;
}

ParkingDelay::ParkingDelay() : m_thread(g_set ? find_self_thread() : nullptr) {
    if (!m_thread)
        return;
    InterlockedIncrement(&m_thread->delays);
    while (m_thread->state == SUSPENDED) // by one that saw no delay: before we take any lock
        SwitchToThread();
}

ParkingDelay::~ParkingDelay() {
    // Who parks this thread may have seen the delay and not have got to DELAYED yet.
    if (m_thread && !InterlockedDecrement(&m_thread->delays) && m_thread->state != RUNNING)
        park_self(m_thread);
}
