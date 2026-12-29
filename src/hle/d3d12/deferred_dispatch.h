#pragma once

#include "hle/d3d12/command_list.h"

// Deferred dispatches: compute work recorded while its desktop pipeline is still being made.
//
// On a cold driver cache the driver takes up to seconds over each large compute pipeline, and a frame can
// need dozens it doesn't have. Dispatches can't be skipped (later GPU work reads what they write, see
// gpu/shader_schedule.h), but a thread waiting for each one in turn finds the next one missing only after
// the one before is made: a frame's pipelines get made one after another, and titles take the long stall
// of their recording threads for a hang. So the recording doesn't wait. The dispatch is captured as it
// would run (pipeline, heaps, user data, predication, arguments), its pipeline is made urgently, and the
// desktop list is split around it (LIST_SYNC_DEFERRED). The queue it is submitted to holds it, and
// everything submitted after it (later lists, fence and counter signals, presents), until the pipeline is
// made (queue_backlog.h); then it records the dispatch into a small list of its own and submits it in
// order. Fences and counters the title polls complete only once the work really did, and all of a frame's
// missing pipelines are made at once, in parallel. A pipeline that can't be made records nothing (logged),
// as a dispatch waiting for it would.
//
// Only compute dispatches and indirect dispatches on direct and compute lists are deferred. Bundles can't
// be split, nor can a list inside a query (its desktop list wouldn't close): dispatches there wait for
// their pipeline. Draws and mesh dispatches keep their wait budget (shader_schedule.h): what they skip is
// missing pixels for a frame, and capturing their state would mean capturing render targets by descriptor
// slots the title may reuse.

struct DeferredDispatch {
    volatile long refs;
    ConsolePipelineState* pso; // referenced: the pipeline `variant` belongs to
    PipelineVariant* variant;
    ConsoleDescriptorHeap* heaps[2]; // referenced (or nullptr): the bound views and samplers heaps
    UserData user_data;
    BindingSnapshot* bindings; // optional specialization, checked at each submission
    ID3D12Resource* predication; // referenced, or nullptr
    u64 predication_offset;
    D3D12_PREDICATION_OP predication_op;
    // A dispatch of `groups`, or (with `signature`) ExecuteIndirect of up to `max_count` records read from
    // `arguments` (its record count from `count`, if not nullptr). Desktop objects, referenced.
    u32 groups[3];
    ID3D12CommandSignature* signature;
    ID3D12Resource* arguments;
    u64 arguments_offset;
    ID3D12Resource* count;
    u64 count_offset;
    u32 max_count;
};

// The list's compute state captured for a dispatch with `request`'s variant (being made); nullptr without
// memory. The caller sets the work (deferred_dispatch_groups or deferred_dispatch_indirect).
DeferredDispatch* deferred_dispatch_capture(ConsoleCommandList* list, const PipelineRequest& request);
void deferred_dispatch_groups(DeferredDispatch* d, u32 x, u32 y, u32 z);
void deferred_dispatch_indirect(DeferredDispatch* d, ID3D12CommandSignature* signature, u32 max_count,
                                ID3D12Resource* arguments, u64 arguments_offset, ID3D12Resource* count,
                                u64 count_offset);

void deferred_dispatch_add_ref(DeferredDispatch* d);
// Releases a reference; the last lets go of what it references, desktop objects once queues are done with
// them (gpu_retire).
void deferred_dispatch_release(DeferredDispatch* d);

// Whether the pipeline is made, or failed: the dispatch can be recorded (or dropped) now.
bool deferred_dispatch_ready(const DeferredDispatch* d);
// Blocks until it is (for queues that must hand over all they hold: never from a title's submission
// paths otherwise).
void deferred_dispatch_wait(const DeferredDispatch* d);

// Records the dispatch on `list` (recording, of the queue's own). Binding choices stay in the guest
// batch; compiler waits between submissions get full barriers. False if its pipeline couldn't be made
// (logged once per pipeline).
bool deferred_dispatch_record(const DeferredDispatch* d, ID3D12GraphicsCommandList8* list);
