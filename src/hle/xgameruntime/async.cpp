// XAsync on top of task queues.
//
// The title owns the XAsyncBlock and may free or reuse it as soon as it sees the operation
// complete (by polling XAsyncGetStatus, or in its completion callback). So the block is never
// touched after its final status is published, except as a WakeByAddressAll key, which doesn't
// dereference it. Waiters in XAsyncGetStatus block on the status word inside the block, which
// they own.
//
// Per-operation state is heap allocated and reference counted: one reference for the operation
// itself (dropped at cleanup) and one per queued work or completion callback. Cleanup (the
// provider's XASYNC_OP_CLEANUP) happens at completion for operations without a result payload,
// otherwise when the title retrieves the result.

#include "hle/xgameruntime/async.h"

#include <stdlib.h>

#include "common/log.h"
#include "hle/xgameruntime/task_queue.h"
#include "hle/xgameruntime/user.h"

#define ASYNC_SIGNATURE 0x43535941u // "AYSC"

struct AsyncState;

// Our view of XAsyncBlock::internal.
struct AsyncInternal {
    AsyncState* state;    // nullptr once cleaned up
    volatile long status; // E_PENDING until the operation completes
    u32 signature;
    u64 reserved[2];
};
static_assert(sizeof(AsyncInternal) == sizeof(((XAsyncBlock*)nullptr)->internal), "internal size");

struct AsyncState {
    volatile long refs;
    volatile long completing;
    volatile long cleaned_up;
    volatile long work_waiting; // scheduled and not started; whoever clears it runs or aborts the work
    u16 scalar;
    XAsyncBlock* block;
    // What the provider sees as its block: the title's, with the queue in use even when the title
    // named none. Providers take ports from it to run nested operations.
    XAsyncBlock provider_block;
    XAsyncProvider* provider;
    void* context;
    const void* identity;
    const char* identity_name;
    TaskQueue* queue;
    XAsyncCompletionRoutine* completion; // captured at completion, before the status is published
    usize result_size;
    AccountOperation* account_op;
    volatile LONG account_phase;
};

// Guards AsyncInternal::state against concurrent cleanup in XAsyncCancel, the only API that may
// race with completion on another thread.
static SRWLOCK g_state_lock = SRWLOCK_INIT;

static AsyncInternal* internal_of(XAsyncBlock* block) {
    return (AsyncInternal*)block->internal;
}

static void state_add_ref(AsyncState* s) {
    InterlockedIncrement(&s->refs);
}

static void state_release(AsyncState* s) {
    if (InterlockedDecrement(&s->refs) == 0) {
        if (s->account_op)
            g_account.native.release(s->account_op);
        task_queue_release(s->queue);
        free(s);
    }
}

static void call_provider(AsyncState* s, XAsyncOp op, usize buffer_size, void* buffer, HRESULT* result) {
    XAsyncProviderData data;
    data.async = &s->provider_block;
    data.buffer_size = buffer_size;
    data.buffer = buffer;
    data.context = s->context;
    HRESULT hr = s->provider(op, &data);
    if (result)
        *result = hr;
}

// Runs the provider's cleanup and drops the operation's own reference. Called at most once.
static void cleanup(AsyncState* s) {
    if (InterlockedExchange(&s->cleaned_up, 1))
        return;
    call_provider(s, XASYNC_OP_CLEANUP, 0, nullptr, nullptr);
    AcquireSRWLockExclusive(&g_state_lock);
    internal_of(s->block)->state = nullptr;
    internal_of(&s->provider_block)->state = nullptr;
    ReleaseSRWLockExclusive(&g_state_lock);
    state_release(s);
}

static void CALLBACK completion_callback(void* context, bool) {
    AsyncState* s = (AsyncState*)context;
    s->completion(s->block);
    state_release(s);
}

static void complete(AsyncState* s, HRESULT result, usize required_size) {
    if (result == E_PENDING || InterlockedExchange(&s->completing, 1))
        return;
    state_add_ref(s);

    XAsyncBlock* block = s->block;
    AsyncInternal* in = internal_of(block);
    s->result_size = SUCCEEDED(result) ? required_size : 0;
    s->completion = block->callback;
    if (s->result_size == 0)
        cleanup(s);

    InterlockedExchange(&internal_of(&s->provider_block)->status, result);
    // Publishing the status hands the block back to the title.
    InterlockedExchange(&in->status, result);
    WakeByAddressAll((void*)&in->status);

    if (s->completion) {
        state_add_ref(s);
        if (FAILED(task_queue_submit(s->queue, TASK_PORT_COMPLETION, 0, s, completion_callback)))
            completion_callback(s, true); // queue terminated: the callback still has to run
    }
    state_release(s);
}

static void CALLBACK do_work_callback(void* context, bool canceled) {
    AsyncState* s = (AsyncState*)context;
    if (InterlockedExchange(&s->work_waiting, 0) && !s->completing) {
        if (canceled) {
            complete(s, E_ABORT, 0);
        } else {
            HRESULT hr;
            call_provider(s, XASYNC_OP_DO_WORK, 0, nullptr, &hr);
            if (hr != E_PENDING)
                complete(s, hr, 0);
        }
    }
    state_release(s);
}

// The state of a pending operation, or nullptr. Only for callers that own the block while the
// operation is pending (the provider, or the title before completion).
static AsyncState* pending_state(XAsyncBlock* block) {
    if (!block)
        return nullptr;
    AsyncInternal* in = internal_of(block);
    if (in->signature != ASYNC_SIGNATURE || in->status != E_PENDING)
        return nullptr;
    return in->state;
}

// --- API -----------------------------------------------------------------------------------------

HRESULT WINAPI XAsyncBegin(RuntimeSelf, XAsyncBlock* block, void* context, const void* identity,
                           const char* identity_name, XAsyncProvider* provider) {
    if (!block || !provider)
        return E_INVALIDARG;
    AsyncInternal* in = internal_of(block);
    if (in->signature == ASYNC_SIGNATURE && in->status == E_PENDING && in->state) {
        LOG_E("xgr", "XAsyncBegin(%s): async block %p is still in use", identity_name ? identity_name : "?",
              block);
        return E_INVALIDARG;
    }
    TaskQueue* queue = task_queue_acquire(block->queue);
    if (!queue)
        return E_INVALIDARG;

    AsyncState* s = (AsyncState*)calloc(1, sizeof(AsyncState));
    if (!s) {
        task_queue_release(queue);
        return E_OUTOFMEMORY;
    }
    s->refs = 1;
    s->block = block;
    s->provider = provider;
    s->context = context;
    s->identity = identity;
    s->identity_name = identity_name;
    s->queue = queue;

    AcquireSRWLockExclusive(&g_state_lock);
    in->state = s;
    in->status = E_PENDING;
    in->signature = ASYNC_SIGNATURE;
    s->provider_block = *block;
    s->provider_block.queue = queue;
    ReleaseSRWLockExclusive(&g_state_lock);

    HRESULT hr;
    call_provider(s, XASYNC_OP_BEGIN, 0, nullptr, &hr);
    if (FAILED(hr)) {
        // The operation never started: no cleanup, no completion callback.
        AcquireSRWLockExclusive(&g_state_lock);
        in->state = nullptr;
        in->status = hr;
        ReleaseSRWLockExclusive(&g_state_lock);
        state_release(s);
        return hr;
    }
    return S_OK;
}

// Pin the operation, not the guest block. After cancellation the title can reuse the block
// immediately; a late native completion must only observe the old state's completion gate.
static void account_completed(void* context, HRESULT status, usize bytes) {
    auto* s = (AsyncState*)context;
    complete(s, status, bytes);
    state_release(s);
}

enum : LONG { ACCOUNT_STARTING, ACCOUNT_STARTED, ACCOUNT_CANCEL_REQUESTED };

static void cancel_account(AsyncState* s) {
    if (!s->completing)
        g_account.native.cancel(s->account_op);
    complete(s, E_ABORT, 0);
}

// A queued query writes into the pinned operation, never into a block that cancellation
// may already have handed back to the guest. The completion gate discards late results.
static HRESULT CALLBACK scalar_provider(XAsyncOp op, const XAsyncProviderData* data) {
    if (op == XASYNC_OP_BEGIN) {
        AsyncState* s = pending_state(data->async);
        s->context = s;
        return XAsyncSchedule(nullptr, data->async, 0);
    }
    auto* s = (AsyncState*)data->context;
    if (op == XASYNC_OP_DO_WORK) {
        auto query = (HRESULT (*)(u16*))s->identity;
        complete(s, query(&s->scalar), sizeof(s->scalar));
    } else if (op == XASYNC_OP_GET_RESULT) {
        memcpy(data->buffer, &s->scalar, sizeof(s->scalar));
    }
    return S_OK;
}

HRESULT async_query_u16(XAsyncBlock* block, HRESULT (*query)(u16*)) {
    return XAsyncBegin(nullptr, block, nullptr, (void*)query, "UDP port query", scalar_provider);
}

static HRESULT CALLBACK account_provider(XAsyncOp op, const XAsyncProviderData* data) {
    if (op == XASYNC_OP_BEGIN) {
        auto* request = (const AccountRequest*)data->context;
        AsyncState* s = pending_state(data->async);
        s->context = s;
        state_add_ref(s); // submission: completion can run inline before start returns
        state_add_ref(s); // host completion
        HRESULT hr = g_account.native.start(*request, account_completed, s, &s->account_op);
        if (FAILED(hr))
            state_release(s); // no host callback
        else if (InterlockedCompareExchange(&s->account_phase, ACCOUNT_STARTED, ACCOUNT_STARTING) ==
                 ACCOUNT_CANCEL_REQUESTED)
            cancel_account(s);
        state_release(s);
        return hr;
    }
    auto* s = (AsyncState*)data->context;
    if (op == XASYNC_OP_GET_RESULT)
        return g_account.native.result(s->account_op, data->buffer_size, data->buffer, nullptr);
    return S_OK;
}

HRESULT async_begin_account(XAsyncBlock* block, const void* identity, const AccountRequest& request) {
    return XAsyncBegin(nullptr, block, (void*)&request, identity, "host account", account_provider);
}

HRESULT WINAPI XAsyncSchedule(RuntimeSelf, XAsyncBlock* block, u32 delay_ms) {
    AsyncState* s = pending_state(block);
    if (!s)
        return E_INVALIDARG;
    state_add_ref(s);
    s->work_waiting = 1;
    HRESULT hr = task_queue_submit(s->queue, TASK_PORT_WORK, delay_ms, s, do_work_callback);
    if (FAILED(hr))
        state_release(s);
    return hr;
}

void WINAPI XAsyncComplete(RuntimeSelf, XAsyncBlock* block, HRESULT result, usize required_size) {
    AsyncState* s = pending_state(block);
    if (s)
        complete(s, result, required_size);
}

HRESULT WINAPI XAsyncGetStatus(RuntimeSelf, XAsyncBlock* block, bool wait) {
    if (!block)
        return E_INVALIDARG;
    AsyncInternal* in = internal_of(block);
    if (in->signature != ASYNC_SIGNATURE)
        return E_INVALIDARG;
    long status = in->status;
    while (wait && status == E_PENDING) {
        WaitOnAddress(&in->status, &status, sizeof(status), INFINITE);
        status = in->status;
    }
    return status;
}

HRESULT WINAPI XAsyncGetResultSize(RuntimeSelf, XAsyncBlock* block, usize* size) {
    if (!block || !size)
        return E_INVALIDARG;
    AsyncInternal* in = internal_of(block);
    if (in->signature != ASYNC_SIGNATURE)
        return E_INVALIDARG;
    HRESULT status = in->status;
    *size = 0;
    if (SUCCEEDED(status)) {
        if (AsyncState* s = in->state)
            *size = s->result_size;
    }
    return status;
}

static HRESULT get_result(XAsyncBlock* block, const void* identity, usize buffer_size,
                          void* buffer, usize* used, void** payload) {
    if (used)
        *used = 0;
    if (!block)
        return E_INVALIDARG;
    AsyncInternal* in = internal_of(block);
    if (in->signature != ASYNC_SIGNATURE)
        return E_INVALIDARG;
    HRESULT status = in->status;
    if (status == E_PENDING || FAILED(status))
        return status;

    AsyncState* s = in->state;
    if (!s)
        return payload ? E_INVALIDARG : status; // no payload, or already retrieved
    if (identity && s->identity != identity) {
        LOG_E("xgr", "XAsyncGetResult: block %p belongs to %s", block,
              s->identity_name ? s->identity_name : "?");
        return E_INVALIDARG;
    }
    if (buffer_size < s->result_size)
        return HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER);

    HRESULT hr;
    if (payload) {
        if (s->provider != account_provider)
            return E_INVALIDARG;
        hr = g_account.native.result(s->account_op, buffer_size, buffer, payload);
    } else {
        call_provider(s, XASYNC_OP_GET_RESULT, buffer_size, buffer, &hr);
    }
    if (SUCCEEDED(hr) && used)
        *used = s->result_size;
    cleanup(s);
    return FAILED(hr) ? hr : status;
}

HRESULT WINAPI XAsyncGetResult(RuntimeSelf, XAsyncBlock* block, const void* identity, usize size,
                               void* buffer, usize* used) {
    return get_result(block, identity, size, buffer, used, nullptr);
}

// Token/signature and endpoint policy are pointer graphs inside caller storage. Preserve the
// exact base pointer returned by the host rather than assuming it equals the unaligned buffer.
HRESULT async_account_result(XAsyncBlock* block, const void* identity, usize size, void* buffer,
                             usize* used, void** payload) {
    if (!payload || (size && !buffer))
        return E_INVALIDARG;
    *payload = nullptr;
    return get_result(block, identity, size, buffer, used, payload);
}

void WINAPI XAsyncCancel(RuntimeSelf, XAsyncBlock* block) {
    if (!block)
        return;
    AsyncInternal* in = internal_of(block);
    AcquireSRWLockShared(&g_state_lock);
    AsyncState* s = (in->signature == ASYNC_SIGNATURE && in->status == E_PENDING) ? in->state : nullptr;
    if (s)
        state_add_ref(s);
    ReleaseSRWLockShared(&g_state_lock);
    if (!s)
        return;
    if (s->provider == account_provider) {
        // Never forward cancellation into an uninitialized or partially submitted native block.
        if (InterlockedExchange(&s->account_phase, ACCOUNT_CANCEL_REQUESTED) == ACCOUNT_STARTED)
            cancel_account(s);
        state_release(s);
        return;
    }
    if (!s->completing)
        call_provider(s, XASYNC_OP_CANCEL, 0, nullptr, nullptr);
    // Once the work has started only the provider knows what is still in flight and may use its context,
    // so it completes the operation itself.
    if (InterlockedExchange(&s->work_waiting, 0))
        complete(s, E_ABORT, 0); // no-op if the provider completed it already
    state_release(s);
}

static HRESULT CALLBACK run_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK:
        return ((XAsyncWork*)data->context)(data->async);
    default:
        return S_OK;
    }
}

HRESULT WINAPI XAsyncRun(RuntimeSelf, XAsyncBlock* block, XAsyncWork* work) {
    if (!work)
        return E_INVALIDARG;
    return XAsyncBegin(nullptr, block, (void*)work, (void*)&XAsyncRun, "XAsyncRun", run_provider);
}
