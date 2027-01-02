#include "runtime_test.h"
#include "test.h"

namespace {
using Register = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, u32, HANDLE, void*, TaskCallback*, u64*);
using Unregister = void(WINAPI*)(RuntimeSelf, TaskQueue*, u64);
using Terminate = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, bool, void*, void(CALLBACK*)(void*));
using Monitor = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, void*, void(CALLBACK*)(void*, TaskQueue*, TaskPortId), u64*);

struct WaitState {
    TaskQueue* queue;
    u64 token;
    int calls;
    bool canceled;
    bool unregister_self;
    HANDLE finished;
};

static void CALLBACK on_signal(void* context, bool canceled) {
    auto* state = (WaitState*)context;
    ++state->calls;
    state->canceled = canceled;
    if (state->unregister_self)
        xtask_queue<Unregister>(21)(nullptr, state->queue, state->token);
    if (state->finished)
        SetEvent(state->finished);
}

static void CALLBACK submitted(void* event, TaskQueue*, TaskPortId) {
    SetEvent(event);
}

struct Heard {
    TaskQueue* queue;
    TaskPortId port;
    int calls;
};

// A title that dispatches one callback per notification must hear of callbacks submitted through
// composite queues on its ports, or they wait forever.
static void test_shared_port_monitor() {
    TaskQueue *owner = nullptr, *composite = nullptr;
    void* port = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &owner) ==
          S_OK);
    using GetPort = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, u32, void**);
    CHECK(xtask_queue<GetPort>(14)(nullptr, owner, TASK_PORT_WORK, &port) == S_OK);
    using Composite = HRESULT(WINAPI*)(RuntimeSelf, void*, void*, TaskQueue**);
    CHECK(xtask_queue<Composite>(13)(nullptr, port, port, &composite) == S_OK);
    Heard heard = {};
    u64 token = 0;
    CHECK(xtask_queue<Monitor>(23)(
              nullptr, owner, &heard,
              [](void* context, TaskQueue* q, TaskPortId id) {
                  auto* h = (Heard*)context;
                  *h = {q, id, h->calls + 1};
              },
              &token) == S_OK);
    using Submit = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, u32, void*, TaskCallback*);
    auto submit = xtask_queue<Submit>(18);
    auto nothing = [](void*, bool) {};
    CHECK(submit(nullptr, composite, TASK_PORT_COMPLETION, nullptr, nothing) == S_OK);
    CHECK(heard.calls == 1 && heard.queue == owner && heard.port == TASK_PORT_WORK);
    CHECK(xtask_queue<FnQueueDispatch>(16)(nullptr, owner, TASK_PORT_WORK, 0));
    xtask_queue<Unregister>(24)(nullptr, owner, token);
    CHECK(submit(nullptr, composite, TASK_PORT_WORK, nullptr, nothing) == S_OK);
    CHECK(heard.calls == 1);
    CHECK(xtask_queue<FnQueueDispatch>(16)(nullptr, owner, TASK_PORT_WORK, 0));

    // A closed queue's monitors go with it, though the composite keeps the port.
    CHECK(xtask_queue<Monitor>(23)(
              nullptr, owner, &heard, [](void*, TaskQueue*, TaskPortId) { CHECK(false); }, &token) == S_OK);
    xtask_queue<FnQueueClose>(17)(nullptr, owner);
    CHECK(submit(nullptr, composite, TASK_PORT_WORK, nullptr, nothing) == S_OK);
    CHECK(xtask_queue<FnQueueDispatch>(16)(nullptr, composite, TASK_PORT_WORK, 0));
    xtask_queue<FnQueueClose>(17)(nullptr, composite);
}
// A monitor may be removed while a notification is between callbacks. A snapshot
// must not invoke a removed callback using a context the guest can now free.
static void test_monitor_snapshot_unregister() {
    struct State {
        TaskQueue* queue;
        HANDLE entered, release;
        volatile LONG calls;
    } state = {nullptr, CreateEventW(nullptr, TRUE, FALSE, nullptr),
               CreateEventW(nullptr, TRUE, FALSE, nullptr), 0};
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &state.queue) ==
          S_OK);
    u64 first = 0, second = 0;
    CHECK(xtask_queue<Monitor>(23)(
              nullptr, state.queue, &state,
              [](void* context, TaskQueue*, TaskPortId) {
                  auto* s = (State*)context;
                  SetEvent(s->entered);
                  WaitForSingleObject(s->release, INFINITE);
              },
              &first) == S_OK);
    CHECK(xtask_queue<Monitor>(23)(
              nullptr, state.queue, &state,
              [](void* context, TaskQueue*, TaskPortId) { InterlockedIncrement(&((State*)context)->calls); },
              &second) == S_OK);
    auto submit = [](void* context) -> DWORD {
        auto* s = (State*)context;
        using Submit = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, u32, void*, TaskCallback*);
        xtask_queue<Submit>(18)(nullptr, s->queue, TASK_PORT_WORK, nullptr, [](void*, bool) {});
        return 0;
    };
    HANDLE thread = CreateThread(nullptr, 0, submit, &state, 0, nullptr);
    CHECK(thread && WaitForSingleObject(state.entered, 5000) == WAIT_OBJECT_0);
    xtask_queue<Unregister>(24)(nullptr, state.queue, second);
    SetEvent(state.release);
    if (thread) {
        WaitForSingleObject(thread, INFINITE);
        CloseHandle(thread);
    }
    CHECK(state.calls == 0);
    xtask_queue<Unregister>(24)(nullptr, state.queue, first);
    CHECK(xtask_queue<FnQueueDispatch>(16)(nullptr, state.queue, TASK_PORT_WORK, 0));
    xtask_queue<FnQueueClose>(17)(nullptr, state.queue);
    CloseHandle(state.entered);
    CloseHandle(state.release);
}

static void test_dispatch_wait() {
    TaskQueue* q = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &q) == S_OK);
    auto dispatch = xtask_queue<FnQueueDispatch>(16);
    CHECK(!dispatch(nullptr, q, TASK_PORT_WORK, 10));
    WaitState state = {q};
    CHECK(task_queue_submit(q, TASK_PORT_WORK, 20, &state, on_signal) == S_OK);
    CHECK(dispatch(nullptr, q, TASK_PORT_WORK, 5000));
    CHECK(state.calls == 1 && !state.canceled);
    CHECK(!dispatch(nullptr, q, TASK_PORT_WORK, 0));
    task_queue_release(q);
}

static void test_pool_dispatch(TaskDispatchMode mode) {
    TaskQueue* q = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, mode, TASK_DISPATCH_MANUAL, &q) == S_OK);
    struct State {
        HANDLE entered, release, done;
        volatile LONG first_finished, calls, errors;
    } state = {CreateEventW(nullptr, TRUE, FALSE, nullptr), CreateEventW(nullptr, TRUE, FALSE, nullptr),
               CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    // Hold the first callback while submitting more work to the same port.
    CHECK(task_queue_submit(q, TASK_PORT_WORK, 0, &state, [](void* context, bool canceled) {
        auto* s = (State*)context;
        SetEvent(s->entered);
        if (canceled || WaitForSingleObject(s->release, 10000) != WAIT_OBJECT_0)
            InterlockedIncrement(&s->errors);
        InterlockedExchange(&s->first_finished, 1);
    }) == S_OK);
    CHECK(WaitForSingleObject(state.entered, 5000) == WAIT_OBJECT_0);
    struct Item {
        State* state;
        LONG ordinal;
    } items[64];
    const bool serial = mode == TASK_DISPATCH_SERIALIZED_THREAD_POOL;
    for (LONG i = 0; i < 64; ++i) {
        items[i] = {&state, serial ? i + 1 : 0};
        CHECK(task_queue_submit(q, TASK_PORT_WORK, 0, &items[i], [](void* context, bool canceled) {
            auto* item = (Item*)context;
            State* s = item->state;
            LONG n = InterlockedIncrement(&s->calls);
            if (canceled || (item->ordinal && (!s->first_finished || n != item->ordinal)))
                InterlockedIncrement(&s->errors);
            if (n == 64)
                SetEvent(s->done);
        }) == S_OK);
    }
    // Concurrent work must make progress even while the first callback is blocked.
    if (serial)
        SetEvent(state.release);
    CHECK(WaitForSingleObject(state.done, 5000) == WAIT_OBJECT_0);
    SetEvent(state.release);
    CHECK(xtask_queue<Terminate>(22)(nullptr, q, true, nullptr, nullptr) == S_OK);
    CHECK(state.calls == 64 && state.first_finished && !state.errors);
    task_queue_release(q);
    CloseHandle(state.entered);
    CloseHandle(state.release);
    CloseHandle(state.done);
}

// Only one dispatch per worker per round. A fast worker cannot hide a missed
// notification or a stranded waiter by consuming the rest of the burst.
static void test_dispatch_contention() {
    constexpr DWORD count = 8, rounds = 64;
    TaskQueue* q = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &q) == S_OK);
    struct Worker {
        TaskQueue* queue;
        HANDLE start, done;
        DWORD dispatched;
    } workers[count] = {};
    HANDLE threads[count], done[count];
    auto run = [](void* context) -> DWORD {
        auto* w = (Worker*)context;
        auto dispatch = xtask_queue<FnQueueDispatch>(16);
        for (DWORD i = 0; i < rounds; ++i) {
            if (WaitForSingleObject(w->start, 5000) != WAIT_OBJECT_0)
                return 1;
            if (dispatch(nullptr, w->queue, TASK_PORT_WORK, 2000))
                ++w->dispatched;
            SetEvent(w->done);
        }
        return 0;
    };
    for (DWORD i = 0; i < count; ++i) {
        done[i] = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        workers[i] = {q, CreateEventW(nullptr, FALSE, FALSE, nullptr), done[i]};
        threads[i] = CreateThread(nullptr, 0, run, &workers[i], 0, nullptr);
        CHECK(threads[i] && workers[i].start && done[i]);
    }
    LONG calls = 0;
    for (DWORD round = 0; round < rounds; ++round) {
        for (auto& w : workers)
            SetEvent(w.start);
        for (DWORD i = 0; i < count; ++i)
            CHECK(task_queue_submit(q, TASK_PORT_WORK, 0, &calls, [](void* ctx, bool canceled) {
                if (!canceled)
                    InterlockedIncrement((LONG*)ctx);
            }) == S_OK);
        if (WaitForMultipleObjects(count, done, TRUE, 5000) != WAIT_OBJECT_0) {
            CHECK(false);
            break;
        }
        CHECK(calls == (LONG)((round + 1) * count));
    }
    for (DWORD i = 0; i < count; ++i) {
        WaitForSingleObject(threads[i], INFINITE);
        CHECK(workers[i].dispatched == rounds);
        CloseHandle(threads[i]);
        CloseHandle(workers[i].start);
        CloseHandle(done[i]);
    }
    CHECK(xtask_queue<Terminate>(22)(nullptr, q, true, nullptr, nullptr) == S_OK);
    task_queue_release(q);
}

static void test_terminate_during_submit() {
    struct State {
        TaskQueue* queue;
        HANDLE start, started;
        volatile LONG accepted, canceled, errors;
    };
    auto submit = [](void* context) -> DWORD {
        auto* s = (State*)context;
        WaitForSingleObject(s->start, INFINITE);
        for (int i = 0; i < 64; ++i) {
            HRESULT hr = task_queue_submit(s->queue, TASK_PORT_WORK, 3000, s, [](void* ctx, bool canceled) {
                auto* state = (State*)ctx;
                if (canceled)
                    InterlockedIncrement(&state->canceled);
                else
                    InterlockedIncrement(&state->errors);
            });
            if (hr == E_ABORT)
                break;
            if (hr != S_OK)
                InterlockedIncrement(&s->errors);
            InterlockedIncrement(&s->accepted);
            if (!i)
                SetEvent(s->started);
        }
        return 0;
    };
    for (int round = 0; round < 16; ++round) {
        State state = {};
        state.start = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        state.started = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL,
                                            &state.queue) == S_OK);
        HANDLE threads[4];
        for (HANDLE& thread : threads) {
            thread = CreateThread(nullptr, 0, submit, &state, 0, nullptr);
            CHECK(thread);
        }
        SetEvent(state.start);
        CHECK(WaitForSingleObject(state.started, 5000) == WAIT_OBJECT_0);
        // Terminate must cancel admitted timers, not wait for the 3 s due time.
        const u64 start = GetTickCount64();
        CHECK(xtask_queue<Terminate>(22)(nullptr, state.queue, true, nullptr, nullptr) == S_OK);
        const bool drained = GetTickCount64() - start < 2000;
        CHECK(drained);
        LONG at_termination = state.canceled;
        for (HANDLE thread : threads) {
            WaitForSingleObject(thread, INFINITE);
            CloseHandle(thread);
        }
        CHECK(at_termination == state.accepted && state.canceled == state.accepted && !state.errors);
        CHECK(task_queue_submit(state.queue, TASK_PORT_WORK, 0, &state, [](void*, bool) {
            CHECK(false);
        }) == E_ABORT);
        task_queue_release(state.queue);
        CloseHandle(state.start);
        CloseHandle(state.started);
        if (!drained)
            break;
    }
}

// Drop the final guest handle with one callback running, one pending and a
// termination request in flight. The drain and termination own their lifetimes.
static void test_close_during_termination() {
    TaskQueue* q = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_SERIALIZED_THREAD_POOL,
                                        TASK_DISPATCH_MANUAL, &q) == S_OK);
    struct State {
        HANDLE entered, release, done;
        bool finished;
    } state = {CreateEventW(nullptr, TRUE, FALSE, nullptr), CreateEventW(nullptr, TRUE, FALSE, nullptr),
               CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    CHECK(task_queue_submit(q, TASK_PORT_WORK, 0, &state, [](void* ctx, bool canceled) {
        auto* s = (State*)ctx;
        SetEvent(s->entered);
        s->finished = !canceled && WaitForSingleObject(s->release, 5000) == WAIT_OBJECT_0;
    }) == S_OK);
    CHECK(WaitForSingleObject(state.entered, 5000) == WAIT_OBJECT_0);
    WaitState pending = {q};
    CHECK(task_queue_submit(q, TASK_PORT_WORK, 0, &pending, on_signal) == S_OK);
    CHECK(xtask_queue<Terminate>(22)(nullptr, q, false, state.done, [](void* event) {
        SetEvent(event);
    }) == S_OK);
    task_queue_release(q);
    CHECK(pending.calls == 1 && pending.canceled);
    CHECK(WaitForSingleObject(state.done, 0) == WAIT_TIMEOUT);
    SetEvent(state.release);
    CHECK(WaitForSingleObject(state.done, 5000) == WAIT_OBJECT_0);
    CHECK(state.finished);
    CloseHandle(state.entered);
    CloseHandle(state.release);
    CloseHandle(state.done);
}

} // namespace

void test_task_queue() {
    test_dispatch_contention();
    test_terminate_during_submit();
    test_close_during_termination();
    test_dispatch_wait();
    test_pool_dispatch(TASK_DISPATCH_THREAD_POOL);
    test_pool_dispatch(TASK_DISPATCH_SERIALIZED_THREAD_POOL);
    test_shared_port_monitor();
    test_monitor_snapshot_unregister();
    TaskQueue* q = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &q) == S_OK);
    if (!q)
        return;
    auto add = xtask_queue<Register>(20);
    auto remove = xtask_queue<Unregister>(21);
    auto dispatch = xtask_queue<FnQueueDispatch>(16);
    HANDLE automatic = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE manual = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE ready = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    CHECK(automatic && manual && ready);
    WaitState a = {q}, b = {q};
    CHECK(add(nullptr, nullptr, 0, automatic, &a, on_signal, &a.token) == E_INVALIDARG);
    CHECK(add(nullptr, q, 2, automatic, &a, on_signal, &a.token) == E_INVALIDARG);
    CHECK(add(nullptr, q, 0, nullptr, &a, on_signal, &a.token) == E_INVALIDARG);
    CHECK(add(nullptr, q, 0, INVALID_HANDLE_VALUE, &a, on_signal, &a.token) == E_INVALIDARG);
    CHECK(add(nullptr, q, 0, automatic, &a, nullptr, &a.token) == E_INVALIDARG);
    CHECK(add(nullptr, q, 0, automatic, &a, on_signal, nullptr) == E_INVALIDARG);

    // No dispatch until the monitor confirms enqueue, including for cancellation below.
    u64 monitor = 0;
    CHECK(xtask_queue<Monitor>(23)(nullptr, q, ready, submitted, &monitor) == S_OK);
    CHECK(add(nullptr, q, TASK_PORT_WORK, automatic, &a, on_signal, &a.token) == S_OK);
    CHECK(add(nullptr, q, TASK_PORT_COMPLETION, manual, &b, on_signal, &b.token) == S_OK);
    for (int i = 1; i <= 2; ++i) {
        SetEvent(automatic);
        CHECK(WaitForSingleObject(ready, 2000) == WAIT_OBJECT_0);
        CHECK(!dispatch(nullptr, q, TASK_PORT_COMPLETION, 0));
        CHECK(dispatch(nullptr, q, TASK_PORT_WORK, 0));
        CHECK(a.calls == i && !a.canceled);
        CHECK(!dispatch(nullptr, q, TASK_PORT_WORK, 0));
    }

    // One signal stays set across two deliveries. Unregister from the second callback.
    SetEvent(manual);
    CHECK(WaitForSingleObject(ready, 2000) == WAIT_OBJECT_0);
    CHECK(dispatch(nullptr, q, TASK_PORT_COMPLETION, 0));
    CHECK(WaitForSingleObject(ready, 2000) == WAIT_OBJECT_0);
    b.unregister_self = true;
    CHECK(dispatch(nullptr, q, TASK_PORT_COMPLETION, 0));
    CHECK(b.calls == 2 && !b.canceled);
    CHECK(WaitForSingleObject(manual, 0) == WAIT_OBJECT_0);
    ResetEvent(manual);

    SetEvent(automatic);
    CHECK(WaitForSingleObject(ready, 2000) == WAIT_OBJECT_0);
    remove(nullptr, q, a.token);
    dispatch(nullptr, q, TASK_PORT_WORK, 0);
    CHECK(a.calls == 2); // a queued delivery cannot access the former guest context

    b.unregister_self = false;
    CHECK(add(nullptr, q, TASK_PORT_WORK, automatic, &a, on_signal, &a.token) == S_OK);
    CHECK(add(nullptr, q, TASK_PORT_COMPLETION, manual, &b, on_signal, &b.token) == S_OK);
    SetEvent(automatic);
    CHECK(WaitForSingleObject(ready, 2000) == WAIT_OBJECT_0);
    CHECK(xtask_queue<Terminate>(22)(nullptr, q, true, nullptr, nullptr) == S_OK);
    CHECK(a.calls == 3 && a.canceled);
    CHECK(b.calls == 2);
    CHECK(!dispatch(nullptr, q, TASK_PORT_WORK, 0));
    CHECK(add(nullptr, q, TASK_PORT_WORK, automatic, &a, on_signal, &a.token) == E_ABORT);
    xtask_queue<FnQueueClose>(17)(nullptr, q);

    // Immediate dispatch runs on the native wait thread itself. Self-unregister must not
    // join that thread, and the still-signaled event must not re-arm after the callback.
    TaskQueue* immediate = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_IMMEDIATE, TASK_DISPATCH_MANUAL,
                                         &immediate) == S_OK);
    WaitState direct = {immediate};
    direct.unregister_self = true;
    direct.finished = ready;
    CHECK(add(nullptr, immediate, TASK_PORT_WORK, manual, &direct, on_signal, &direct.token) == S_OK);
    SetEvent(manual);
    CHECK(WaitForSingleObject(ready, 2000) == WAIT_OBJECT_0);
    CHECK(direct.calls == 1 && !direct.canceled);
    xtask_queue<FnQueueClose>(17)(nullptr, immediate);
    CloseHandle(ready);
    CloseHandle(manual);
    CloseHandle(automatic);

    // Entry free-list pool reuse & overflow: submit > 256 items across waves and verify exact delivery.
    TaskQueue* pq = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &pq) == S_OK);
    LONG ran = 0;
    for (int wave = 0; wave < 2; wave++) {
        for (int i = 0; i < 320; i++) {
            CHECK(task_queue_submit(pq, TASK_PORT_WORK, 0, &ran, [](void* ctx, bool canceled) {
                if (!canceled)
                    InterlockedIncrement((LONG*)ctx);
            }) == S_OK);
        }
        int drained = 0;
        while (dispatch(nullptr, pq, TASK_PORT_WORK, 0))
            drained++;
        CHECK(drained == 320);
    }
    CHECK(ran == 640);
    CHECK(xtask_queue<Terminate>(22)(nullptr, pq, true, nullptr, nullptr) == S_OK);
    task_queue_release(pq);
}
