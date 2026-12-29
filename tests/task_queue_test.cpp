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

} // namespace

void test_task_queue() {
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
}
