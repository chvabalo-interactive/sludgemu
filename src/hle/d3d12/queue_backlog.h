#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"
#include "gpu/presenter.h"

// Work a console queue holds back from its desktop queue.
//
// Console queues never block the thread that submits to them, and titles rely on it: GPU work may wait
// for work the same thread submits afterwards. Desktop D3D12 can't run a command list again before its
// last run finished, so a console list submitted again while it still runs is held back here, and so is
// everything submitted to the queue after it, to keep the queue's order. So is a fence wait nothing
// queued ends yet (gpu_fence_wait_covered): only the CPU or work submitted later can, and the desktop
// queue must not hold such waits. So is a deferred dispatch whose desktop pipeline is still being made
// (deferred_dispatch.h): the GPU work after it may need what it writes. The held-back work reaches the
// desktop queue, in order, as soon as what it waits for is there: on the next call into the queue or from
// a thread pool wait (a fence's or the pipeline's), whichever comes first. Texture uploads a held queue
// would take are taken when the backlog reaches them instead (BACKLOG_UPLOAD): taken earlier, their tile
// mappings would change ahead of the held work and other queues would find nothing left to upload while
// the upload list still waits.

enum BacklogKind : u8 {
    BACKLOG_EXECUTE,  // lists (or none: just counted), then the queue's submission count
    BACKLOG_SIGNAL,   // desktop fence signal
    BACKLOG_WAIT,     // desktop fence wait (held while not covered)
    BACKLOG_PRESENT,  // a console present
    BACKLOG_DEFERRED, // a deferred dispatch (held while its pipeline is being made), then the count
    BACKLOG_UPLOAD,   // the texture uploads waiting by then (texture_sync), then the count
};

struct DeferredDispatch;

#define BACKLOG_LISTS 64 // lists per execute (longer submissions are split, which keeps their order)

struct BacklogOp {
    BacklogKind kind;
    bool internal; // internal write_fence_value list: coherent memory only (no textures/tiles/page tables)
    u32 count; // EXECUTE: lists; PRESENT: planes
    // EXECUTE, DEFERRED: the work runs once submission `after` of queue slot `after_slot` finished
    // (GPU_NO_QUEUE: no such run); `after_generation` tells whether the slot still holds that queue.
    u32 after_slot;
    u32 after_generation;
    u64 after;
    u64 number; // EXECUTE, DEFERRED, UPLOAD, PRESENT: the queue submission reserved (gpu_queue_reserve)
    u64 upload_gen;     // texture_sync_release_gen() captured before full drain at submit (0 = force upload)
    ID3D12Fence* fence; // SIGNAL / WAIT: referenced
    u64 value;
    DeferredDispatch* deferred; // DEFERRED: referenced
    u64 held_since;             // DEFERRED: when it was held for its pipeline (shader_wait_now_us), or 0
    u64 token;                  // PRESENT: the console frame token
    ID3D12CommandList* lists[BACKLOG_LISTS]; // EXECUTE: referenced
    PresentPlane planes[PRESENT_MAX_PLANES]; // PRESENT: textures referenced
};

// Whether a held-back op may depend on texture uploads that did not already run before it was
// queued. The release-generation comparison is the fast hint (0 means unsynced: always upload);
// pending_fn is the ground truth behind it (dirty or removed textures, due unmaps) and is only
// called when the hint does not already decide, so callers can pass a lazy probe.
inline bool backlog_op_uploads_needed(const BacklogOp& op, bool copy_queue,
                                      bool device_writes_outstanding, u64 release_gen_now,
                                      bool (*pending_fn)(void*), void* pending_ctx) {
    if (copy_queue || op.internal)
        return false;
    if (!((op.kind == BACKLOG_EXECUTE && op.count > 0) || op.kind == BACKLOG_DEFERRED))
        return false;
    if (device_writes_outstanding)
        return true;
    if (op.upload_gen == 0 || release_gen_now != op.upload_gen)
        return true;
    return pending_fn != nullptr && pending_fn(pending_ctx);
}

struct QueueBacklog {
    BacklogOp* ops; // circular from `first`
    u32 first;
    u32 count;
    u32 capacity;
    HANDLE event;             // set once the run the first op waits for finished (made on first use)
    HANDLE wait;              // thread pool wait on `event`
    ID3D12Fence* armed_fence; // what `event` was last set to follow (nullptr: nothing)
    u64 armed_value;
};

// A new op at the end, zeroed; nullptr without memory.
BacklogOp* backlog_push(QueueBacklog* b);

inline BacklogOp* backlog_front(QueueBacklog* b) {
    return b->count ? &b->ops[b->first] : nullptr;
}

inline BacklogOp* backlog_peek(QueueBacklog* b, u32 offset) {
    return offset < b->count ? &b->ops[(b->first + offset) % b->capacity] : nullptr;
}

inline const BacklogOp* backlog_peek(const QueueBacklog* b, u32 offset) {
    return offset < b->count ? &b->ops[(b->first + offset) % b->capacity] : nullptr;
}

inline BacklogOp* backlog_back(QueueBacklog* b) {
    return b->count ? &b->ops[(b->first + b->count - 1) % b->capacity] : nullptr;
}

void backlog_pop(QueueBacklog* b);

// Counts consecutive ready BACKLOG_EXECUTE ops from the front of `b` that can be submitted in one
// desktop ExecuteCommandLists call (at most BACKLOG_LISTS combined lists, monotonic submission
// numbers, and no duplicate desktop command-list pointers). Returns 0 if the front is not a ready
// BACKLOG_EXECUTE op.
u32 backlog_coalesce_execute_count(const QueueBacklog* b, bool (*ready)(const BacklogOp& op, void* context),
                                   void* context);

// Runs the ops from the front, in order, while `ready` says the front one may go, and pops each after
// `run`; stops at the first that may not: everything after it waits too, ready or not (a later signal
// or present never passes held work). Returns the op it stopped at, or nullptr once the backlog is empty.
BacklogOp* backlog_run_ready(QueueBacklog* b, bool (*ready)(const BacklogOp& op, void* context),
                             void (*run)(BacklogOp& op, void* context), void* context);

// Like backlog_run_ready, but coalesces consecutive ready BACKLOG_EXECUTE ops through
// `run_execute_batch` and reports the popped op count to `on_pop` (if non-null) after popping.
BacklogOp* backlog_run_ready_batched(QueueBacklog* b, bool (*ready)(const BacklogOp& op, void* context),
                                     void (*run_execute_batch)(BacklogOp* const* ops, u32 op_count,
                                                               void* context),
                                     void (*run)(BacklogOp& op, void* context),
                                     void (*on_pop)(u32 count, void* context), void* context);

// Frees the op storage (the ops must have been run or released).
void backlog_free(QueueBacklog* b);
