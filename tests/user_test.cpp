// XUser for a session with no Xbox network identity (hle/xgameruntime/user): the local user is found
// by its id, the handle an async add hands out can be closed, and the account-only calls report their
// failure through the operation's queue rather than inventing a token or an entitlement. Everything
// goes through the runtime's ABI tables, on a manual task queue, so what runs is the production code.

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include "hle/input/gameinput.h"
#include "hle/xgameruntime/async.h"
#include "hle/xgameruntime/user.h"
#include "runtime_test.h"
#include "test.h"

extern const RuntimeApi g_runtime_api_XUser;
extern const RuntimeApi g_runtime_api_XUserGamertag;
extern const RuntimeApi g_runtime_api_XUserDevice;
extern const RuntimeApi g_runtime_api_XGameSave;
extern const RuntimeApi g_runtime_api_XNetworking;

#define E_GAMEUSER_USER_NOT_FOUND     ((HRESULT)0x89245104L)
#define E_GAMEUSER_FAILED_TO_GET_TOKEN ((HRESULT)0x89245111L)

#define UNKNOWN_XUID 0x0009000000000002ull

typedef HRESULT(WINAPI* FnAsyncStatus)(RuntimeSelf, XAsyncBlock*, bool);
typedef void(WINAPI* FnAsyncCancel)(RuntimeSelf, XAsyncBlock*);
typedef HRESULT(WINAPI* FnAsyncResultSize)(RuntimeSelf, XAsyncBlock*, usize*);
typedef void(WINAPI* FnCloseHandle)(RuntimeSelf, void*);
typedef HRESULT(WINAPI* FnGetId)(RuntimeSelf, void*, u64*);
typedef HRESULT(WINAPI* FnFindUserById)(RuntimeSelf, u64, void**);
typedef HRESULT(WINAPI* FnCheckPrivilege)(RuntimeSelf, void*, u32, u32, bool*, u32*);
typedef HRESULT(WINAPI* FnResolvePrivilege)(RuntimeSelf, void*, u32, u32, XAsyncBlock*);
typedef HRESULT(WINAPI* FnResolveResult)(RuntimeSelf, XAsyncBlock*);
typedef HRESULT(WINAPI* FnAddById)(RuntimeSelf, u64, XAsyncBlock*);
typedef HRESULT(WINAPI* FnAddByIdResult)(RuntimeSelf, XAsyncBlock*, void**);

template <typename Char> struct TokenHeader {
    const Char* name;
    const Char* value;
};

template <typename Char>
using FnTokenAsync = HRESULT(WINAPI*)(RuntimeSelf, void*, u32, const Char*, const Char*, usize,
                                      const TokenHeader<Char>*, usize, const void*, XAsyncBlock*);
template <typename Char>
using FnTokenResult = HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*, usize, void*, void**, usize*);

template <typename Fn> static Fn xuser(u16 slot) {
    return runtime_method<Fn>(g_runtime_api_XUser, slot);
}

static void run_port(TaskQueue* queue, TaskPortId port) {
    CHECK(xtask_queue<FnQueueDispatch>(16)(nullptr, queue, port, 0));
}

static int g_completions;
static void CALLBACK on_complete(XAsyncBlock*) {
    g_completions++;
}

// A provider can take a port from its block's queue even when the title named none, and what it
// completes is the title's block.
static HRESULT CALLBACK default_queue_provider(XAsyncOp op, const XAsyncProviderData* data) {
    if (op == XASYNC_OP_BEGIN) {
        void* port = nullptr;
        using GetPort = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, u32, void**);
        HRESULT hr = xtask_queue<GetPort>(14)(nullptr, data->async->queue, TASK_PORT_WORK, &port);
        return FAILED(hr) ? hr : XAsyncSchedule(nullptr, data->async, 0);
    }
    if (op == XASYNC_OP_DO_WORK)
        XAsyncComplete(nullptr, data->async, S_OK, 0);
    return S_OK;
}

// Cancelling leaves an operation whose work has started to its provider, which may still have a
// request in flight that uses its context.
static void test_cancel_started_work() {
    struct Started {
        XAsyncBlock* async;
        int cancels, cleanups;
    } started = {};
    auto provider = [](XAsyncOp op, const XAsyncProviderData* data) -> HRESULT {
        auto* s = (Started*)data->context;
        if (op == XASYNC_OP_BEGIN)
            return XAsyncSchedule(nullptr, data->async, 0);
        if (op == XASYNC_OP_DO_WORK) {
            s->async = data->async;
            return E_PENDING;
        }
        s->cancels += op == XASYNC_OP_CANCEL;
        s->cleanups += op == XASYNC_OP_CLEANUP;
        return S_OK;
    };
    TaskQueue* queue = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &queue) ==
          S_OK);
    XAsyncBlock block = {};
    block.queue = queue;
    CHECK(XAsyncBegin(nullptr, &block, &started, nullptr, "started work", provider) == S_OK);
    run_port(queue, TASK_PORT_WORK);
    XAsyncCancel(nullptr, &block);
    CHECK(started.cancels == 1 && started.cleanups == 0);
    CHECK(XAsyncGetStatus(nullptr, &block, false) == E_PENDING);
    XAsyncComplete(nullptr, started.async, E_ABORT, 0);
    CHECK(started.cleanups == 1 && XAsyncGetStatus(nullptr, &block, false) == E_ABORT);
    xtask_queue<FnQueueClose>(17)(nullptr, queue);
}

// A detached provider may finish while another thread is in Cancel. Its context
// must remain alive through that callback, even after the guest sees completion.
static void test_cancel_cleanup_race() {
    struct State {
        XAsyncBlock* provider_block;
        HANDLE entered, release;
        volatile LONG cleanups;
    } state = {nullptr, CreateEventW(nullptr, TRUE, FALSE, nullptr),
               CreateEventW(nullptr, TRUE, FALSE, nullptr), 0};
    auto provider = [](XAsyncOp op, const XAsyncProviderData* data) -> HRESULT {
        auto* s = (State*)data->context;
        if (op == XASYNC_OP_BEGIN)
            s->provider_block = data->async; // external work, like the dialog thread
        else if (op == XASYNC_OP_CANCEL) {
            SetEvent(s->entered);
            WaitForSingleObject(s->release, INFINITE);
        } else if (op == XASYNC_OP_CLEANUP)
            InterlockedIncrement(&s->cleanups);
        return S_OK;
    };
    XAsyncBlock block = {};
    CHECK(XAsyncBegin(nullptr, &block, &state, nullptr, "cancel cleanup race", provider) == S_OK);
    auto cancel = [](void* context) -> DWORD {
        XAsyncCancel(nullptr, (XAsyncBlock*)context);
        return 0;
    };
    HANDLE thread = CreateThread(nullptr, 0, cancel, &block, 0, nullptr);
    CHECK(thread && WaitForSingleObject(state.entered, 5000) == WAIT_OBJECT_0);
    XAsyncComplete(nullptr, state.provider_block, S_OK, 0);
    CHECK(XAsyncGetStatus(nullptr, &block, false) == S_OK && state.cleanups == 0);
    SetEvent(state.release);
    if (thread) {
        WaitForSingleObject(thread, INFINITE);
        CloseHandle(thread);
    }
    CHECK(state.cleanups == 1);
    CloseHandle(state.entered);
    CloseHandle(state.release);
}

static void test_duplicate_pending_work() {
    struct State {
        int calls;
        HRESULT duplicate;
    } state = {};
    auto provider = [](XAsyncOp op, const XAsyncProviderData* data) -> HRESULT {
        auto* s = (State*)data->context;
        if (op == XASYNC_OP_BEGIN) {
            HRESULT hr = XAsyncSchedule(nullptr, data->async, 0);
            s->duplicate = XAsyncSchedule(nullptr, data->async, 0);
            return hr;
        }
        if (op == XASYNC_OP_DO_WORK && ++s->calls == 1) {
            CHECK(XAsyncSchedule(nullptr, data->async, 0) == S_OK);
            return E_PENDING; // rescheduling from DoWork is allowed
        }
        return S_OK;
    };
    TaskQueue* queue = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &queue) ==
          S_OK);
    XAsyncBlock block = {};
    block.queue = queue;
    CHECK(XAsyncBegin(nullptr, &block, &state, nullptr, "duplicate work", provider) == S_OK);
    CHECK(state.duplicate == E_UNEXPECTED);
    run_port(queue, TASK_PORT_WORK);
    CHECK(XAsyncGetStatus(nullptr, &block, false) == E_PENDING && state.calls == 1);
    run_port(queue, TASK_PORT_WORK);
    CHECK(XAsyncGetStatus(nullptr, &block, false) == S_OK && state.calls == 2);
    CHECK(!xtask_queue<FnQueueDispatch>(16)(nullptr, queue, TASK_PORT_WORK, 0));
    xtask_queue<FnQueueClose>(17)(nullptr, queue);
}

// A provider can fail Begin after queuing work. The queued reference must be
// released without resurrecting the detached block or invoking guest code.
static void test_failed_begin_with_work() {
    struct State {
        XAsyncBlock* provider_block;
        bool start_worker;
        HANDLE entered, release, worker;
        volatile LONG calls, cleanups;
    };
    auto provider = [](XAsyncOp op, const XAsyncProviderData* data) -> HRESULT {
        auto* s = (State*)data->context;
        if (op == XASYNC_OP_BEGIN) {
            s->provider_block = data->async;
            CHECK(XAsyncSchedule(nullptr, data->async, 0) == S_OK);
            if (s->start_worker) {
                s->worker = CreateThread(
                    nullptr, 0,
                    [](void* context) -> DWORD {
                        auto* state = (State*)context;
                        auto dispatch = xtask_queue<FnQueueDispatch>(16);
                        dispatch(nullptr, state->provider_block->queue, TASK_PORT_WORK, 0);
                        return 0;
                    },
                    s, 0, nullptr);
                CHECK(s->worker && WaitForSingleObject(s->entered, 5000) == WAIT_OBJECT_0);
            }
            return E_FAIL;
        }
        if (op == XASYNC_OP_DO_WORK) {
            InterlockedIncrement(&s->calls);
            SetEvent(s->entered);
            if (s->start_worker)
                WaitForSingleObject(s->release, INFINITE);
        } else if (op == XASYNC_OP_CLEANUP) {
            InterlockedIncrement(&s->cleanups);
        }
        return S_OK;
    };
    TaskQueue* queue = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &queue) ==
          S_OK);
    for (int i = 0; i != 2; ++i) {
        bool started = i != 0;
        State state = {nullptr,
                       started,
                       CreateEventW(nullptr, TRUE, FALSE, nullptr),
                       CreateEventW(nullptr, TRUE, FALSE, nullptr),
                       nullptr,
                       0,
                       0};
        XAsyncBlock block = {};
        block.queue = queue;
        HRESULT hr = XAsyncBegin(nullptr, &block, &state, nullptr, "failed begin", provider);
        CHECK(hr == (started ? S_OK : E_FAIL));
        CHECK(XAsyncGetStatus(nullptr, &block, false) == E_FAIL);
        // With the manual work port still queued (or a worker blocked inside
        // DoWork), the provider block remains owned.
        if (!started || hr == S_OK)
            CHECK(XAsyncGetStatus(nullptr, state.provider_block, false) == E_FAIL);
        CHECK(state.cleanups == 0);
        SetEvent(state.release);
        if (state.worker) {
            WaitForSingleObject(state.worker, INFINITE);
            CloseHandle(state.worker);
        } else {
            run_port(queue, TASK_PORT_WORK);
        }
        CHECK(state.calls == (started ? 1 : 0) && state.cleanups == (started ? 1 : 0));
        CHECK(!xtask_queue<FnQueueDispatch>(16)(nullptr, queue, TASK_PORT_WORK, 0));
        CloseHandle(state.entered);
        CloseHandle(state.release);
    }
    xtask_queue<FnQueueClose>(17)(nullptr, queue);
}

static void test_default_queue_provider() {
    static HANDLE done;
    done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    static XAsyncBlock block;
    block = {};
    block.callback = [](XAsyncBlock* completed) {
        CHECK(completed == &block);
        SetEvent(done);
    };
    CHECK(XAsyncBegin(nullptr, &block, nullptr, nullptr, "default queue", default_queue_provider) == S_OK);
    CHECK(WaitForSingleObject(done, 5000) == WAIT_OBJECT_0);
    CHECK(XAsyncGetStatus(nullptr, &block, false) == S_OK);
    CloseHandle(done);
}

// The id the local user reports, and a handle to it that can be closed again.
static void test_find_user() {
    FnFindUserById find = xuser<FnFindUserById>(12);
    FnGetId get_id = xuser<FnGetId>(11);
    FnCloseHandle close = xuser<FnCloseHandle>(4);

    void* user = nullptr;
    CHECK(find(nullptr, LOCAL_USER_XUID, &user) == S_OK);
    CHECK(user != nullptr);
    u64 id = 0;
    CHECK(get_id(nullptr, user, &id) == S_OK);
    CHECK(id == LOCAL_USER_XUID);
    close(nullptr, user);

    // Another account is not signed in here: no handle is handed out for it.
    void* untouched = (void*)1;
    CHECK(find(nullptr, UNKNOWN_XUID, &untouched) == E_GAMEUSER_USER_NOT_FOUND);
    CHECK(!untouched);
    CHECK(find(nullptr, LOCAL_USER_XUID, nullptr) == E_INVALIDARG);
}

// Adding by id follows the invite: the local id yields a handle; any other id fails asynchronously.
static void test_add_by_id(TaskQueue* queue) {
    FnAddById start = xuser<FnAddById>(37);
    FnAddByIdResult result = xuser<FnAddByIdResult>(38);
    FnCloseHandle close = xuser<FnCloseHandle>(4);
    FnAsyncStatus status = xtask_queue<FnAsyncStatus>(3);

    XAsyncBlock block = {};
    block.queue = queue;

    CHECK(start(nullptr, LOCAL_USER_XUID, &block) == S_OK);
    CHECK(status(nullptr, &block, false) == E_PENDING);
    run_port(queue, TASK_PORT_WORK);
    CHECK(status(nullptr, &block, false) == S_OK);
    void* user = nullptr;
    CHECK(result(nullptr, &block, &user) == S_OK);
    CHECK(user != nullptr);
    close(nullptr, user);

    // Reusing the block for an unknown id: the operation starts, then reports the user is missing.
    CHECK(start(nullptr, UNKNOWN_XUID, &block) == S_OK);
    CHECK(status(nullptr, &block, false) == E_PENDING);
    run_port(queue, TASK_PORT_WORK);
    CHECK(status(nullptr, &block, false) == E_GAMEUSER_USER_NOT_FOUND);
    user = (void*)1;
    CHECK(result(nullptr, &block, &user) == E_GAMEUSER_USER_NOT_FOUND);
    CHECK(!user);
    CHECK(result(nullptr, &block, nullptr) == E_INVALIDARG);
}

// The offline profile holds every privilege on the local Xbox Live service, so there is nothing for the
// UI to resolve.
static void test_privileges(TaskQueue* queue) {
    FnFindUserById find = xuser<FnFindUserById>(12);
    FnCheckPrivilege check = xuser<FnCheckPrivilege>(20);
    FnResolvePrivilege resolve = xuser<FnResolvePrivilege>(21);
    FnResolveResult resolve_result = xuser<FnResolveResult>(22);
    FnCloseHandle close = xuser<FnCloseHandle>(4);
    FnAsyncStatus status = xtask_queue<FnAsyncStatus>(3);

    void* user = nullptr;
    CHECK(find(nullptr, LOCAL_USER_XUID, &user) == S_OK);

    bool has = false;
    u32 reason = 1;
    CHECK(check(nullptr, user, 0, 254, &has, &reason) == S_OK);
    CHECK(has);
    CHECK(reason == 0);                                                    // None
    CHECK(check(nullptr, nullptr, 0, 254, &has, &reason) == E_INVALIDARG); // needs a user or AllUsers

    XAsyncBlock block = {};
    block.queue = queue;
    CHECK(resolve(nullptr, user, 0, 254, &block) == S_OK);
    CHECK(status(nullptr, &block, false) == E_PENDING);
    run_port(queue, TASK_PORT_WORK);
    CHECK(status(nullptr, &block, false) == S_OK);
    CHECK(resolve_result(nullptr, &block) == S_OK);
    close(nullptr, user);
}

// A token request is validated before it starts, then fails through its queue: there is no network
// credential behind the local profile.
template <typename Char>
static void test_token(u16 async_slot, u16 size_slot, u16 result_slot, TaskQueue* queue,
                       const Char* method_name, const Char* url) {
    FnTokenAsync<Char> start = xuser<FnTokenAsync<Char>>(async_slot);
    FnAsyncResultSize result_size = xuser<FnAsyncResultSize>(size_slot);
    FnTokenResult<Char> get_result = xuser<FnTokenResult<Char>>(result_slot);
    FnAsyncStatus status = xtask_queue<FnAsyncStatus>(3);
    FnAsyncCancel cancel = xtask_queue<FnAsyncCancel>(5);

    FnFindUserById find = xuser<FnFindUserById>(12);
    FnCloseHandle close = xuser<FnCloseHandle>(4);
    void* user = nullptr;
    CHECK(find(nullptr, LOCAL_USER_XUID, &user) == S_OK);

    TokenHeader<Char> header = {method_name, url};
    XAsyncBlock block = {};
    block.queue = queue;
    block.callback = on_complete;

    using Picture = HRESULT(WINAPI*)(RuntimeSelf, void*, u32, XAsyncBlock*);
    using Resolve = HRESULT(WINAPI*)(RuntimeSelf, void*, const Char*, XAsyncBlock*);
    CHECK(xuser<Picture>(16)(nullptr, user, 4, &block) == E_INVALIDARG);
    CHECK(xuser<Picture>(16)(nullptr, user, 0, &block) == HRESULT_FROM_WIN32(ERROR_NOT_FOUND));
    CHECK(xuser<Resolve>(sizeof(Char) == 1 ? 29 : 31)(nullptr, user, url, &block) ==
          HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE));

    // Requests that can't be described are refused before the operation starts.
    CHECK(start(nullptr, user, 0, method_name, url, 1, nullptr, 0, nullptr, &block) == E_INVALIDARG);
    CHECK(start(nullptr, user, 0, method_name, url, 0, nullptr, 1, nullptr, &block) == E_INVALIDARG);

    g_completions = 0;
    CHECK(start(nullptr, user, 0, method_name, url, 1, &header, 0, nullptr, &block) == S_OK);
    CHECK(status(nullptr, &block, false) == E_PENDING);
    run_port(queue, TASK_PORT_WORK);
    CHECK(status(nullptr, &block, false) == E_GAMEUSER_FAILED_TO_GET_TOKEN);

    usize size = 123;
    CHECK(result_size(nullptr, &block, &size) == E_GAMEUSER_FAILED_TO_GET_TOKEN);
    CHECK(size == 0);
    u8 buffer[128];
    void* data = (void*)1;
    usize used = 123;
    CHECK(get_result(nullptr, &block, sizeof(buffer), buffer, &data, &used) ==
          E_GAMEUSER_FAILED_TO_GET_TOKEN);
    CHECK(!data);
    CHECK(used == 0);
    CHECK(g_completions == 0); // the completion waits on its port
    run_port(queue, TASK_PORT_COMPLETION);
    CHECK(g_completions == 1);

    // Canceled before its work runs, then the same block serves the next request.
    g_completions = 0;
    CHECK(start(nullptr, user, 0, method_name, url, 0, nullptr, 0, nullptr, &block) == S_OK);
    CHECK(status(nullptr, &block, false) == E_PENDING);
    cancel(nullptr, &block);
    CHECK(status(nullptr, &block, false) == E_ABORT);
    run_port(queue, TASK_PORT_WORK); // the queued work still runs and finds the operation complete
    CHECK(g_completions == 0);
    run_port(queue, TASK_PORT_COMPLETION);
    CHECK(g_completions == 1);

    CHECK(start(nullptr, user, 0, method_name, url, 0, nullptr, 0, nullptr, &block) == S_OK);
    run_port(queue, TASK_PORT_WORK);
    CHECK(status(nullptr, &block, false) == E_GAMEUSER_FAILED_TO_GET_TOKEN);
    run_port(queue, TASK_PORT_COMPLETION);
    CHECK(g_completions == 2);
    close(nullptr, user);
}

// The local token is not a credential, but both guest ABIs must receive a correctly typed,
// terminated result even when the caller's byte storage is not naturally aligned.
template <typename Char>
static void test_live_token(u16 async_slot, u16 size_slot, u16 result_slot, TaskQueue* queue,
                            const Char* method, const Char* url) {
    auto start = xuser<FnTokenAsync<Char>>(async_slot);
    auto size_of = xuser<FnAsyncResultSize>(size_slot);
    auto get = xuser<FnTokenResult<Char>>(result_slot);
    void* user = nullptr;
    CHECK(xuser<FnFindUserById>(12)(nullptr, LOCAL_USER_XUID, &user) == S_OK);
    if (!user)
        return;
    XAsyncBlock block = {};
    block.queue = queue;
    CHECK(start(nullptr, user, 0, method, url, 0, nullptr, 0, nullptr, &block) == S_OK);
    run_port(queue, TASK_PORT_WORK);
    usize size = 0, used = 0;
    CHECK(size_of(nullptr, &block, &size) == S_OK);
    struct Result { usize token, signature; const Char* value; const Char* empty; };
    static constexpr char expected[] = "XBL3.0 x=0;local";
    alignas(Result) u8 bytes[128] = {};
    CHECK(size >= sizeof(Result) + sizeof(expected) * sizeof(Char) && size < sizeof(bytes));
    if (size >= sizeof(Result) && size < sizeof(bytes)) {
        void* result = nullptr;
        CHECK(get(nullptr, &block, size - 1, bytes + 1, &result, &used) ==
              HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER));
        CHECK(!result);
        CHECK(get(nullptr, &block, size, bytes + 1, &result, &used) == S_OK && used <= size);
        CHECK(result && ((uptr)result % alignof(Result)) == 0);
        if (result) {
            const auto* token = (const Result*)result;
            CHECK(token->token == sizeof(expected) * sizeof(Char) && token->signature == 0);
            CHECK(token->value == (const Char*)(token + 1) &&
                  token->empty == token->value + sizeof(expected) - 1);
            if (token->value == (const Char*)(token + 1) &&
                token->empty == token->value + sizeof(expected) - 1)
                for (usize i = 0; i < sizeof(expected); ++i)
                    CHECK(token->value[i] == (Char)expected[i]);
        }
    }

    // Sign-out between admission and queued token issuance must not return success.
    CHECK(start(nullptr, user, 0, method, url, 0, nullptr, 0, nullptr, &block) == S_OK);
    InterlockedExchange(&g_account.state, 2);
    run_port(queue, TASK_PORT_WORK);
    CHECK(XAsyncGetStatus(nullptr, &block, false) == (HRESULT)0x89245101L);
    InterlockedExchange(&g_account.state, 0);
    xuser<FnCloseHandle>(4)(nullptr, user);
}

using Change = void CALLBACK(void*, u64, u32);
using Subscribe = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, void*, Change*, u64*);
using Unsubscribe = bool(WINAPI*)(RuntimeSelf, u64, bool);

struct Listener {
    u64 token;
    u32 received;
};

static void CALLBACK on_change(void* context, u64 local_id, u32 event) {
    auto* listener = (Listener*)context;
    CHECK(local_id == 0x100000002ull);
    listener->received = event;
    CHECK(!xuser<Unsubscribe>(34)(nullptr, listener->token, false));
}

static void test_user_events(TaskQueue* queue) {
    Listener first = {}, removed = {};
    auto subscribe = xuser<Subscribe>(33);
    auto unsubscribe = xuser<Unsubscribe>(34);
    CHECK(subscribe(nullptr, queue, &first, on_change, &first.token) == S_OK);
    CHECK(subscribe(nullptr, queue, &removed, on_change, &removed.token) == S_OK);
    xuser_notify_change(0x100000002ull, 3); // gamertag
    CHECK(!first.received && !removed.received);
    CHECK(unsubscribe(nullptr, removed.token, true));
    run_port(queue, TASK_PORT_COMPLETION);
    run_port(queue, TASK_PORT_COMPLETION);
    CHECK(first.received == 3 && !removed.received);
    CHECK(unsubscribe(nullptr, first.token, false));
    xuser_notify_change(42, 2);
    CHECK(!xtask_queue<FnQueueDispatch>(16)(nullptr, queue, TASK_PORT_COMPLETION, 0));
}

static void test_offline_fallback() {
    // Invalid IDs must fail before loading a provider. No sign-in UI in automated tests.
    const wchar_t* missing = L"Z:\\<invalid>\\missing";
    SignInStage stage = SignInStage::User;
    CHECK(xuser_sign_in(missing, "", 0, &stage) == E_INVALIDARG && stage == SignInStage::Guest);
    CHECK(xuser_sign_in(missing, "0") == E_INVALIDARG);
    CHECK(xuser_sign_in(missing, "1234junk") == E_INVALIDARG);
    CHECK(xuser_sign_in(missing, "100000000") == E_INVALIDARG);
    HRESULT hr = xuser_sign_in(missing, "0x1234ABCD", 0, &stage);
    CHECK(FAILED(hr) && hr != E_INVALIDARG && stage == SignInStage::Provider);
    SaveOwner owner;
    CHECK(xuser_save_owner(nullptr, &owner) == S_OK && !wcscmp(owner.folder, L"0009000000000001"));

    CHECK(valid_offline_gamertag(L"Chrona"));
    CHECK(valid_offline_gamertag(L"123456789012"));
    CHECK(valid_offline_gamertag(L"\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9a"));
    CHECK(valid_offline_gamertag(L"\U0001F600\U0001F600\U0001F600abc"));
    CHECK(!valid_offline_gamertag(L"1234567890123") && !valid_offline_gamertag(L"   "));
    CHECK(!valid_offline_gamertag(L"\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9"));
    CHECK(!valid_offline_gamertag(L"bad\n") && !valid_offline_gamertag(L"bad\x85"));
    constexpr wchar_t orphan[] = {0xd800, 0};
    CHECK(!valid_offline_gamertag(orphan));
    xuser_name_offline(L"Chrona");
    CHECK(!strcmp(g_account.tags[0], "Chrona") && !g_account.tags[2][0]);
    CHECK(g_account.local_xuid == LOCAL_USER_XUID);
    CHECK(xuser_save_owner(nullptr, &owner) == S_OK && !wcscmp(owner.folder, L"0009000000000001"));

    // The host user's name is cut to whole characters that fit both the modern and classic gamertag.
    xuser_name_offline(L"Jaiden");
    CHECK(!strcmp(g_account.tags[0], "Jaiden") && !strcmp(g_account.tags[3], "Jaiden") && !g_account.tags[2][0]);
    xuser_name_offline(L"AVeryLongWindowsName");
    CHECK(!strcmp(g_account.tags[1], "AVeryLongWin"));
    xuser_name_offline(L"\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9"); // two bytes each
    CHECK(!strcmp(g_account.tags[0], "\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9"));
    xuser_name_offline(L"");
    CHECK(g_account.tags[0][0]);
    xuser_name_offline(L"Player");
}

static void test_selection(TaskQueue* queue) {
    using Add = HRESULT(WINAPI*)(RuntimeSelf, u32, XAsyncBlock*);
    using Duplicate = HRESULT(WINAPI*)(RuntimeSelf, void*, void**);
    using Tag = HRESULT(WINAPI*)(RuntimeSelf, void*, u32, usize, char*, usize*);
    using SignOut = HRESULT(WINAPI*)(RuntimeSelf, void*, XAsyncBlock*);
    using Deferral = HRESULT(WINAPI*)(RuntimeSelf, void**);
    using State = HRESULT(WINAPI*)(RuntimeSelf, void*, u32*);
    auto tag = runtime_method<Tag>(g_runtime_api_XUserGamertag, 3);
    auto add = xuser<Add>(7);
    auto close = xuser<FnCloseHandle>(4);
    XAsyncBlock block = {};
    block.queue = queue;
    const u32 invalid[] = {3, 5, 7, 8};
    for (u32 options : invalid)
        CHECK(add(nullptr, options, &block) == E_INVALIDARG);
    const u32 valid[] = {0, 1, 2, 4, 6};
    for (u32 options : valid) {
        CHECK(add(nullptr, options, &block) == S_OK);
        run_port(queue, TASK_PORT_WORK);
        void *user = nullptr, *copy = nullptr, *found = nullptr;
        CHECK(xuser<FnAddByIdResult>(8)(nullptr, &block, &user) == S_OK);
        CHECK(xuser<Duplicate>(3)(nullptr, user, &copy) == S_OK);
        close(nullptr, user);
        u64 id = 0;
        CHECK(xuser<FnGetId>(9)(nullptr, copy, &id) == S_OK);
        CHECK(xuser<FnFindUserById>(10)(nullptr, id, &found) == S_OK);
        CHECK(xuser<FnGetId>(11)(nullptr, found, &id) == S_OK && id == LOCAL_USER_XUID);
        u32 state = ~0u;
        CHECK(xuser<State>(14)(nullptr, copy, &state) == S_OK && state == 0);
        char name[32] = {};
        usize used = 0;
        CHECK(tag(nullptr, copy, 1, 1, name, &used) == HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER));
        CHECK(tag(nullptr, copy, 1, sizeof(name), name, &used) == S_OK);
        CHECK(name[0] && used == strlen(name) + 1);
        CHECK(tag(nullptr, copy, 2, sizeof(name), name, &used) == S_OK && !name[0] && used == 1);
        CHECK(!xuser<bool(WINAPI*)(RuntimeSelf)>(47)(nullptr));
        CHECK(xuser<SignOut>(48)(nullptr, copy, &block) == E_NOTIMPL);
        close(nullptr, copy);
        close(nullptr, found);
    }
    void* hold = (void*)1;
    CHECK(xuser<Deferral>(35)(nullptr, &hold) == (HRESULT)0x89245103L && !hold);
    using Init = HRESULT(WINAPI*)(RuntimeSelf, void*, const char*, bool, void**);
    using InitAsync = HRESULT(WINAPI*)(RuntimeSelf, void*, const char*, bool, XAsyncBlock*);
    void* provider = (void*)1;
    CHECK(runtime_method<Init>(g_runtime_api_XGameSave, 3)(nullptr, (void*)1, "", false, &provider) ==
          E_INVALIDARG && !provider);
    CHECK(runtime_method<InitAsync>(g_runtime_api_XGameSave, 4)(nullptr, (void*)1, "", false, &block) ==
          E_INVALIDARG);
}

struct Association {
    u8 device[32];
    u64 old_id, new_id;
};
static void CALLBACK on_association(void* context, const Association* change) {
    *(Association*)context = *change;
}

static void test_association(TaskQueue* queue) {
    using Register = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, void*, decltype(&on_association), u64*);
    using Find = HRESULT(WINAPI*)(RuntimeSelf, const u8*, void**);
    Association change = {};
    u64 token;
    CHECK(runtime_method<Register>(g_runtime_api_XUserDevice, 4)(nullptr, queue, &change,
                                                                  on_association, &token) == S_OK);
    CHECK(!change.new_id);
    run_port(queue, TASK_PORT_COMPLETION);
    CHECK(!change.old_id && change.new_id);
    CHECK(!memcmp(change.device, gameinput_virtual_gamepad_id(), sizeof(change.device)));
    void* user = nullptr;
    auto find = runtime_method<Find>(g_runtime_api_XUserDevice, 3);
    CHECK(find(nullptr, change.device, &user) == S_OK);
    u64 id = 0;
    CHECK(xuser<FnGetId>(9)(nullptr, user, &id) == S_OK && id == change.new_id);
    xuser<FnCloseHandle>(4)(nullptr, user);
    change.device[0] ^= 1;
    CHECK(find(nullptr, change.device, &user) == E_GAMEUSER_USER_NOT_FOUND && !user);
    CHECK(runtime_method<Unsubscribe>(g_runtime_api_XUserDevice, 5)(nullptr, token, true));
}

static void test_local_players(TaskQueue* queue) {
    using Register = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, void*, decltype(&on_association), u64*);
    using Find = HRESULT(WINAPI*)(RuntimeSelf, const u8*, void**);
    using Reverse = HRESULT(WINAPI*)(RuntimeSelf, void*, XAsyncBlock*);
    using Result = HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*, u8*);
    using Guest = HRESULT(WINAPI*)(RuntimeSelf, void*, bool*);
    using Add = HRESULT(WINAPI*)(RuntimeSelf, u32, XAsyncBlock*);
    auto find = runtime_method<Find>(g_runtime_api_XUserDevice, 3);
    g_local_play.players = 4;
    Association change = {};
    u64 token;
    u8 pads[4][32] = {{1}, {2}, {3}, {4}};
    xuser_gamepad_changed(pads[0], true);
    CHECK(runtime_method<Register>(g_runtime_api_XUserDevice, 4)(nullptr, queue, &change,
                                                               on_association, &token) == S_OK);
    run_port(queue, TASK_PORT_COMPLETION);
    CHECK(change.new_id == 1);
    void* seats[3] = {};
    for (u32 i = 0; i < 3; ++i) {
        xuser_gamepad_changed(pads[i], true); // first event is already in the registration replay
        run_port(queue, TASK_PORT_COMPLETION);
        CHECK(!memcmp(change.device, pads[i], 32) && change.new_id == i+2 && !change.old_id);
        CHECK(find(nullptr, pads[i], &seats[i]) == S_OK && seats[i]);
        u64 id = 0;
        bool guest = false;
        CHECK(xuser<FnGetId>(9)(nullptr, seats[i], &id) == S_OK && id == i+2);
        CHECK(xuser<Guest>(13)(nullptr, seats[i], &guest) == S_OK && guest);
        CHECK(FAILED(xuser<FnGetId>(11)(nullptr, seats[i], &id)));
        SaveOwner save;
        CHECK(xuser_save_owner(seats[i], &save) == E_ACCESSDENIED);
        XAsyncBlock op = {};
        op.queue = queue;
        CHECK(runtime_method<Reverse>(g_runtime_api_XUserDevice, 9)(nullptr, seats[i], &op) == S_OK);
        run_port(queue, TASK_PORT_WORK);
        u8 returned[32] = {};
        CHECK(runtime_method<Result>(g_runtime_api_XUserDevice, 10)(nullptr, &op, returned) == S_OK);
        CHECK(!memcmp(returned, pads[i], 32));
    }
    void* user = nullptr;
    xuser_gamepad_changed(pads[3], true);
    CHECK(find(nullptr, pads[3], &user) == E_GAMEUSER_USER_NOT_FOUND);
    XAsyncBlock requests[2] = {};
    for (auto& op : requests) {
        op.queue = queue;
        CHECK(xuser<Add>(7)(nullptr, 2, &op) == S_OK);
        run_port(queue, TASK_PORT_WORK);
    }
    for (int i = 0; i < 2; ++i)
        CHECK(xuser<FnAddByIdResult>(8)(nullptr, &requests[i], &user) == S_OK && user == seats[i]);
    xuser_gamepad_changed(pads[1], false);
    xuser_gamepad_changed(pads[3], true);
    run_port(queue, TASK_PORT_COMPLETION);
    CHECK(change.old_id == 3 && !change.new_id && !memcmp(change.device, pads[1], 32));
    run_port(queue, TASK_PORT_COMPLETION);
    CHECK(!change.old_id && change.new_id == 3 && !memcmp(change.device, pads[3], 32));
    CHECK(find(nullptr, pads[1], &user) == E_GAMEUSER_USER_NOT_FOUND);
    CHECK(find(nullptr, pads[3], &user) == S_OK && user == seats[1]);
    CHECK(runtime_method<Unsubscribe>(g_runtime_api_XUserDevice, 5)(nullptr, token, true));
    for (auto& pad : pads)
        xuser_gamepad_changed(pad, false);
    g_local_play.players = 1;
}

// Separate process: exercise the actual launch transport and guest ABI without loading a title.
// No account values, including the save key, are printed.
static void CALLBACK track_signout(void* context, u64 id, u32 event) {
    CHECK(id == 1);
    auto* sequence = (u32*)context;
    *sequence = *sequence * 10 + event;
}

int test_account_fixture(bool wait_for_signout) {
    if (!xuser_read_profile(GetStdHandle(STD_INPUT_HANDLE)))
        return 2;
    TaskQueue* queue = nullptr;
    if (FAILED(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &queue)))
        return 3;
    using Add = HRESULT(WINAPI*)(RuntimeSelf, u32, XAsyncBlock*);
    using Tag = HRESULT(WINAPI*)(RuntimeSelf, void*, u32, usize, char*, usize*);
    using Picture = HRESULT(WINAPI*)(RuntimeSelf, void*, u32, XAsyncBlock*);
    using Result = HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*, usize, void*, usize*);
    XAsyncBlock block = {};
    block.queue = queue;
    CHECK(xuser<Add>(7)(nullptr, 1, &block) == S_OK);
    run_port(queue, TASK_PORT_WORK);
    void *user = nullptr, *found = nullptr;
    CHECK(xuser<FnAddByIdResult>(8)(nullptr, &block, &user) == S_OK && user);
    CHECK(xuser<FnFindUserById>(12)(nullptr, LOCAL_USER_XUID, &found) == E_GAMEUSER_USER_NOT_FOUND);
    test_association(queue);
    SaveOwner owner = {};
    CHECK(xuser_save_owner(user, &owner) == S_OK);
    CHECK(xuser_save_owner(nullptr, &owner) == E_INVALIDARG);
    u64 id = 0;
    HRESULT identity = xuser<FnGetId>(11)(nullptr, user, &id);
    auto tag = runtime_method<Tag>(g_runtime_api_XUserGamertag, 3);
    char text[101] = {};
    if (g_account.kind == AccountKind::Microsoft) {
        CHECK(FAILED(identity) && !id);
        CHECK(FAILED(tag(nullptr, user, 0, sizeof(text), text, nullptr)));
        CHECK(!wcsncmp(owner.folder, L"MSA-", 4) && wcslen(owner.folder) == 68);
    } else {
        CHECK(identity == S_OK && id && id != LOCAL_USER_XUID && id == g_account.local_xuid);
        CHECK(xuser<FnFindUserById>(12)(nullptr, id, &found) == S_OK && found == user);
        CHECK(_wcstoui64(owner.folder, nullptr, 16) == id);
        for (u32 i = 0; i < 4; ++i) {
            usize used = 0;
            CHECK(tag(nullptr, user, i, sizeof(text), text, &used) == S_OK);
            CHECK(!strcmp(text, g_account.tags[i]) && used == strlen(text) + 1);
            HRESULT hr = xuser<Picture>(16)(nullptr, user, i, &block);
            if (!g_account.pictures[i].size) {
                CHECK(hr == HRESULT_FROM_WIN32(ERROR_NOT_FOUND));
                continue;
            }
            CHECK(hr == S_OK);
            run_port(queue, TASK_PORT_WORK);
            usize n = 0;
            CHECK(xuser<FnAsyncResultSize>(17)(nullptr, &block, &n) == S_OK && n == g_account.pictures[i].size);
            void* buffer = malloc(n);
            CHECK(xuser<Result>(18)(nullptr, &block, n, buffer, &used) == S_OK && used == n);
            CHECK(n && !memcmp(buffer, g_account.pictures[i].png, n));
            free(buffer);
        }
    }
    bool has, served = g_account.kind == AccountKind::XboxProfile;
    CHECK(xuser<FnCheckPrivilege>(20)(nullptr, user, 0, 254, &has, nullptr) ==
              (served ? S_OK : HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)) &&
          has == served);
    CHECK(xuser<FnTokenAsync<char>>(23)(nullptr, user, 0, "GET", "https://example.invalid/", 0,
                                         nullptr, 0, nullptr, &block) == S_OK);
    run_port(queue, TASK_PORT_WORK);
    CHECK(xtask_queue<FnAsyncStatus>(3)(nullptr, &block, false) == E_GAMEUSER_FAILED_TO_GET_TOKEN);
    if (wait_for_signout) {
        u32 sequence = 0;
        u64 token = 0;
        CHECK(xuser<Subscribe>(33)(nullptr, queue, &sequence, track_signout, &token) == S_OK);
        puts("ready");
        fflush(stdout);
        for (int i = 0; i < 2; ++i)
            CHECK(xtask_queue<FnQueueDispatch>(16)(nullptr, queue, TASK_PORT_COMPLETION, 5000));
        CHECK(sequence == 12);
        CHECK(xuser<Unsubscribe>(34)(nullptr, token, true));
        using State = HRESULT(WINAPI*)(RuntimeSelf, void*, u32*);
        u32 state;
        CHECK(xuser<State>(14)(nullptr, user, &state) == S_OK && state == 2);
        CHECK(xuser_save_owner(user, &owner) == (HRESULT)0x89245101L);
        using Find = HRESULT(WINAPI*)(RuntimeSelf, const u8*, void**);
        CHECK(runtime_method<Find>(g_runtime_api_XUserDevice, 3)(nullptr, gameinput_virtual_gamepad_id(),
                                                                 &found) == E_GAMEUSER_USER_NOT_FOUND);
    }
    xuser<FnCloseHandle>(4)(nullptr, user);
    xtask_queue<FnQueueClose>(17)(nullptr, queue);
    return g_failures ? 1 : 0;
}

static void CALLBACK record_hint(void* context, const NetworkHint* hint) {
    *(NetworkHint*)context = *hint;
}

static void test_network_policy(TaskQueue* queue) {
    const auto& api = g_runtime_api_XNetworking;
    using SubscribeHint = HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, void*, NetworkChanged*, u64*);
    using Query = HRESULT(WINAPI*)(RuntimeSelf, const char*, XAsyncBlock*);
    using QueryWide = HRESULT(WINAPI*)(RuntimeSelf, const wchar_t*, XAsyncBlock*);
    using Verify = HRESULT(WINAPI*)(RuntimeSelf, void*, const void*);
    using GetHint = HRESULT(WINAPI*)(RuntimeSelf, NetworkHint*);
    auto subscribe = runtime_method<SubscribeHint>(api, 16);
    auto remove = runtime_method<Unsubscribe>(api, 17);
    NetworkHint hint = {};
    auto get = runtime_method<GetHint>(api, 15);
    CHECK(get(nullptr, nullptr) == E_INVALIDARG);
    CHECK(get(nullptr, &hint) == S_OK);
    const LocalNetwork* provider;
    HRESULT status = local_network(&provider);
    NetworkHint actual = host_connectivity();
    if (SUCCEEDED(status))
        CHECK(provider->connectivity(&actual) == S_OK);
    else
        CHECK(status == E_NOTIMPL);
    CHECK(hint.level == actual.level && hint.initialized == actual.initialized && hint.cost == actual.cost);
    NetworkHint delivered = {UINT32_MAX}, suppressed = {UINT32_MAX};
    u64 live = 0, canceled = 0;
    CHECK(subscribe(nullptr, queue, &delivered, record_hint, &live) == S_OK);
    CHECK(subscribe(nullptr, queue, &suppressed, record_hint, &canceled) == S_OK);
    CHECK(remove(nullptr, canceled, true));
    CHECK(delivered.level == UINT32_MAX);
    auto dispatch = xtask_queue<FnQueueDispatch>(16);
    CHECK(dispatch(nullptr, queue, TASK_PORT_COMPLETION, 3000));
    if (delivered.level == UINT32_MAX)
        CHECK(dispatch(nullptr, queue, TASK_PORT_COMPLETION, 3000));
    CHECK(remove(nullptr, live, true));
    while (dispatch(nullptr, queue, TASK_PORT_COMPLETION, 0)) {}
    CHECK(suppressed.level == UINT32_MAX && delivered.level == actual.level);
    CHECK(delivered.initialized == actual.initialized && delivered.interface_type == actual.interface_type);
    XAsyncBlock block = {};
    block.queue = queue;
    HRESULT offline = HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE);
    CHECK(runtime_method<Query>(api, 8)(nullptr, "", &block) == E_INVALIDARG);
    CHECK(runtime_method<Query>(api, 8)(nullptr, "https://example.invalid/", &block) == offline);
    CHECK(runtime_method<QueryWide>(api, 11)(nullptr, L"https://example.invalid/", &block) == offline);
    CHECK(runtime_method<Verify>(api, 14)(nullptr, nullptr, &hint) == E_INVALIDARG);
    CHECK(runtime_method<Verify>(api, 14)(nullptr, &block, &hint) == offline);
}

static void test_selector() {
    const u64 selectors[] = {0, LOCAL_USER_XUID, UNKNOWN_XUID};
    for (u64 id : selectors) {
        HANDLE read_end, write_end;
        if (!CreatePipe(&read_end, &write_end, nullptr, 0)) {
            CHECK(false);
            return;
        }
        u32 n = sizeof(id);
        DWORD written;
        CHECK(WriteFile(write_end, &n, sizeof(n), &written, nullptr));
        CHECK(WriteFile(write_end, &id, sizeof(id), &written, nullptr));
        CloseHandle(write_end);
        u64 selected = 0;
        CHECK(xuser_read_selector(read_end, &selected) == (id == UNKNOWN_XUID));
        CHECK(selected == (id == UNKNOWN_XUID ? id : 0));
        CloseHandle(read_end);
    }
}

// Explicit integration fixture: needs the optional Windows Gaming Runtime, not a signed-in user.
int test_network_fixture() {
    if (!local_play_configure(0, 0, false))
        return 2;
    const auto& api = g_runtime_api_XNetworking;
    auto query = runtime_method<HRESULT(WINAPI*)(RuntimeSelf, u16*)>(api, 3);
    auto begin = runtime_method<HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*)>(api, 4);
    auto result = runtime_method<HRESULT(WINAPI*)(RuntimeSelf, XAsyncBlock*, u16*)>(api, 5);
    auto watch = runtime_method<HRESULT(WINAPI*)(RuntimeSelf, TaskQueue*, void*, PortChanged*, u64*)>(api, 6);
    auto remove = runtime_method<Unsubscribe>(api, 7);
    auto config = runtime_method<HRESULT(WINAPI*)(RuntimeSelf, u32, u64*)>(api, 18);
    auto set = runtime_method<HRESULT(WINAPI*)(RuntimeSelf, u32, u64)>(api, 19);
    auto stats = runtime_method<HRESULT(WINAPI*)(RuntimeSelf, u32, void*)>(api, 20);
    u16 port = 0, received = 0;
    CHECK(query(nullptr, nullptr) == E_INVALIDARG);
    CHECK(query(nullptr, &port) == S_OK && port != 0);
    CHECK(!g_local_play.port || port == g_local_play.port);
    extern bool test_local_datagrams(u16 port);
    if (port)
        CHECK(test_local_datagrams(port));
    if (g_failures)
        return 1;
    TaskQueue* queue = nullptr;
    CHECK(xtask_queue<FnQueueCreate>(12)(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &queue) == S_OK);
    if (!queue)
        return 1;
    XAsyncBlock block = {};
    block.queue = queue;
    CHECK(begin(nullptr, &block) == S_OK);
    CHECK(result(nullptr, &block, &received) == E_PENDING);
    XAsyncCancel(nullptr, &block);
    CHECK(result(nullptr, &block, &received) == E_ABORT);
    CHECK(begin(nullptr, &block) == S_OK);
    run_port(queue, TASK_PORT_WORK);
    CHECK(result(nullptr, &block, &received) == E_PENDING);
    run_port(queue, TASK_PORT_WORK);
    CHECK(result(nullptr, &block, &received) == S_OK && received == port);
    u64 token = 0;
    received = 0;
    CHECK(watch(nullptr, queue, &received, [](void* p, u16 value) { *(u16*)p = value; }, &token) == S_OK);
    CHECK(!received);
    CHECK(xtask_queue<FnQueueDispatch>(16)(nullptr, queue, TASK_PORT_COMPLETION, 3000));
    CHECK(received == port);
    CHECK(remove(nullptr, token, true));
    u64 setting = 0, usage[5] = {};
    // Windows reports an unlimited queue but does not support configuring it. Do not
    // turn the host's E_NOTIMPL into success or treat the limit as a byte allocation.
    CHECK(config(nullptr, 0, &setting) == S_OK && setting == UINT64_MAX);
    CHECK(set(nullptr, 0, setting) == E_NOTIMPL);
    CHECK(stats(nullptr, 0, usage) == S_OK && usage[0] <= usage[1]);
    CHECK(config(nullptr, 3, &setting) == E_INVALIDARG && set(nullptr, 3, 0) == E_INVALIDARG);
    CHECK(stats(nullptr, 3, usage) == E_INVALIDARG && stats(nullptr, 0, nullptr) == E_INVALIDARG);
    CHECK(g_account.kind == AccountKind::Offline);
    test_network_policy(queue);
    test_token<char>(23, 24, 25, queue, "POST", "https://example.invalid/");
    xtask_queue<FnQueueClose>(17)(nullptr, queue);
    return g_failures ? 1 : 0;
}

void test_user() {
    FnQueueCreate create = xtask_queue<FnQueueCreate>(12);
    FnQueueClose close_queue = xtask_queue<FnQueueClose>(17);

    TaskQueue* queue = nullptr;
    CHECK(create(nullptr, TASK_DISPATCH_MANUAL, TASK_DISPATCH_MANUAL, &queue) == S_OK);
    if (!queue)
        return;

    test_offline_fallback();
    // Desktop settings override the CLI environment, including the automatic port.
    const LocalPlay previous = g_local_play;
    CHECK(local_play_configure(4, 65535, true));
    CHECK(g_local_play.players == 4 && g_local_play.port == 65535 && g_local_play.kbm);
    CHECK(!local_play_configure(5, 0, false));
    CHECK(!local_play_configure(1, 1023, false));
    CHECK(!local_play_configure(1, 65536, false));
    CHECK(local_play_configure(1, 0, false));
    CHECK(g_local_play.players == 1 && g_local_play.port == 0 && !g_local_play.kbm);
    g_local_play = previous;
    test_selector();
    test_network_policy(queue);
    test_user_events(queue);
    test_selection(queue);
    test_association(queue);
    test_local_players(queue);
    test_default_queue_provider();
    test_cancel_started_work();
    test_cancel_cleanup_race();
    test_duplicate_pending_work();
    test_failed_begin_with_work();
    test_find_user();
    test_add_by_id(queue);
    test_privileges(queue);
    test_token<char>(23, 24, 25, queue, "GET", "https://example.invalid/");
    test_token<wchar_t>(26, 27, 28, queue, L"GET", L"https://example.invalid/");
    test_live_token<char>(23, 24, 25, queue, "GET", "https://profile.xboxlive.com/users/me");
    test_live_token<wchar_t>(26, 27, 28, queue, L"GET", L"https://profile.xboxlive.com/users/me");

    close_queue(nullptr, queue);
}
