// Console ID3D12CommandQueue.
//
// Console queues never block the thread submitting to them, and titles rely on it: GPU work may wait
// (on a fence or a counter in memory) for work the same thread submits afterwards. So nothing here
// waits for the GPU. Our own lists come from pools that grow while the GPU is behind, and work that
// desktop D3D12 can't take yet (a list submitted again before its last run finished, a dispatch whose
// pipeline is still being made) is held back in the queue's backlog, together with everything after it
// (queue_backlog.h).

#include <stddef.h>

#include <stdio.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/cpu_compat.h"
#include "core/memory.h"
#include "gpu/address_directory.h"
#include "gpu/eager_units.h"
#include "gpu/frame_dump.h"
#include "gpu/gpu.h"
#include "gpu/page_tables.h"
#include "gpu/presenter.h"
#include "gpu/rt_structures.h"
#include "gpu/shader_programs.h"
#include "gpu/streamline.h"
#include "hle/d3d12/frame_pacing.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/d3d12_tables.h"
#include "hle/d3d12/deferred_dispatch.h"
#include "hle/d3d12/target_tiles.h"
#include "hle/d3d12/texture_sync.h"

static_assert(offsetof(ConsoleCommandQueue, type) == 0x10, "command queue layout");

static const GUID* const k_queue_iids[] = {&__uuidof(ID3D12Object), &__uuidof(ID3D12DeviceChild),
                                           &__uuidof(ID3D12Pageable), &__uuidof(ID3D12CommandQueue)};

static void queue_destroy(void* object);

static const ConsoleClass k_queue_class = {"ID3D12CommandQueue", k_queue_iids, ARRAY_COUNT(k_queue_iids),
                                           queue_destroy};

static void* const* g_queue_table = nullptr;

// Queues by slot, so a queued signal can wake the queues holding waits back.
static ConsoleCommandQueue* g_slot_queues[GPU_MAX_QUEUES];
static SRWLOCK g_slot_queues_lock = SRWLOCK_INIT;
// Total held-back ops across all queues: lets wake_backlogs skip g_slot_queues_lock when idle.
static volatile long g_total_backlog_ops = 0;

static void note_backlog_popped(u32 count, void*) {
    InterlockedAdd(&g_total_backlog_ops, -(LONG)count);
}

// Has the queues other than `except` that hold work back look again at what it waits for. A backlog read
// without its lock is only a hint: work held back meanwhile looks at what it waits for itself when it is.
static void wake_backlogs(const ConsoleCommandQueue* except) {
    if (InterlockedCompareExchange(&g_total_backlog_ops, 0, 0) <= 0)
        return;
    AcquireSRWLockShared(&g_slot_queues_lock);
    for (u32 s = 0; s < GPU_MAX_QUEUES; s++) {
        ConsoleCommandQueue* q = g_slot_queues[s];
        if (q && q != except && q->backlog.event && *(volatile u32*)&q->backlog.count)
            SetEvent(q->backlog.event);
    }
    ReleaseSRWLockShared(&g_slot_queues_lock);
}

// A signal reached the desktop queue of `self`: other queues may hold back a wait it covers (a wait held
// back meanwhile follows its fence instead, which the signal reaches without the CPU).
static void wake_held_waits(const ConsoleCommandQueue* self) {
    wake_backlogs(self);
}

// A pipeline was made: queues may hold back a deferred dispatch waiting for it (one held back meanwhile
// finds it made: holding back publishes the backlog's count before looking, see hold_deferred).
void console_queues_wake() {
    wake_backlogs(nullptr);
}

// --- the backlog -------------------------------------------------------------------------------------

// Records a deferred dispatch whose pipeline is made (or failed) into a list of the queue's own, closed:
// nullptr if there is nothing to run (the pipeline failed, logged; or no list). `*entry` is the list's
// for gpu_list_pool_submitted. Queue lock held.
static ID3D12CommandList* record_deferred(ConsoleCommandQueue* self, const DeferredDispatch* d, u32* entry) {
    ID3D12GraphicsCommandList8* list =
        gpu_list_pool_begin(&self->deferred_lists, gpu_queue_completed(self->slot), entry);
    if (!list)
        return nullptr;
    bool recorded = deferred_dispatch_record(d, list);
    HRESULT hr = list->Close();
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("d3d12", "cannot record a deferred dispatch (0x%08lx); it is lost", (unsigned long)hr);
        return nullptr;
    }
    return recorded ? list : nullptr; // one not submitted is taken again by the next begin
}

// Takes the texture uploads waiting (texture_sync) into a list of the queue's own and hands it to the
// desktop queue as submission `number`: one reserved already (an upload held back in the backlog, which
// runs even if nothing was recorded), or 0 to have texture_sync reserve one if there is anything to
// submit. Either way the number is taken before the uploads are recorded or texture_sync lets other
// threads go on, so a retire point they take meanwhile includes the uploads. Queue lock held, nothing
// held back before it.
static void run_uploads(ConsoleCommandQueue* self, u64 number) {
    u64 tu0 = (prof_enabled() && (texture_sync_pending() || number)) ? prof_now_qpc() : 0;
    TextureUploadSources sources;
    sources.count = 0;
    u32 entry = 0;
    ID3D12GraphicsCommandList8* list = nullptr;
    bool recorded = false;
    if (texture_sync_pending())
        list = gpu_list_pool_begin(&self->uploaders, gpu_queue_completed(self->slot), &entry);
    if (list) {
        self->scratch.slot = self->staging.slot = self->slot;
        self->staging.upload = true;
        // texture_sync_record closes the list under the sync lock (re-dirtying the uploads
        // if Close fails, and returning false then); an unsubmitted list is taken again by
        // the pool's next begin.
        recorded = texture_sync_record(self->slot, &number, list, &self->uploaders, entry, &sources,
                                       &self->scratch, &self->staging);
    }
    if (number) {
        ID3D12CommandList* lists[1] = {list};
        if (recorded) {
            target_tiles_submit();
            gpu_page_tables_submit(self->desktop); // uploads may read title memory through the page tables
            // The uploads read title memory through the page tables: hold the remap admission from the
            // final wait through the execute, so a frame-read heap pack can't move their tiles meanwhile.
            // The flush above did its polling and CPU reads outside the admission; the wait it performed
            // is repeated here, as a remap may have been submitted since.
            gpu_page_tables_read_begin();
            gpu_page_tables_wait_submitted(self->desktop);
            gpu_queue_execute_reserved(self->desktop, self->slot, number, 1, lists);
            gpu_page_tables_read_end();
        } else {
            // Nothing reads the page tables: no admission needed.
            gpu_queue_execute_reserved(self->desktop, self->slot, number, 0, lists);
        }
        if (recorded)
            gpu_list_pool_submitted(&self->uploaders, entry, number);
        // Ring regions taken for a list that didn't close are free once this number is passed too.
        gpu_ring_submitted(&self->scratch, number);
        gpu_ring_submitted(&self->staging, number);
    }
    // (texture_sync reserved a number whenever it kept anything here)
    if (sources.count) {
        IUnknown* objs[TEXTURE_UPLOAD_SOURCES];
        for (u32 i = 0; i < sources.count; i++)
            objs[i] = sources.resources[i];
        gpu_retire_batch(objs, sources.count);
    }
    if (tu0)
        prof_record(PROF_TEXTURE_UPLOAD, prof_qpc_to_us(prof_now_qpc() - tu0), sources.count, "d3d12",
                    "TextureUploadFallback");
}

// Texture uploads run on the tile queue (gpu_tile_queue), which waits for nothing and which every title
// queue follows (gpu_queue_follow_tiles): data a title streams into a texture reaches it before any title
// work submitted afterwards, on whatever queue, as on console, where the data is in memory once written.
// On the queue that happened to submit next, uploads waited behind its work (the GPU running frames late
// drew streamed textures from tiles still holding other data for seconds) and other queues didn't wait for
// them at all. One context of lists and rings for all title queues, under its lock.
static struct {
    SRWLOCK lock;
    GpuListPool lists;
    GpuRing scratch;
    GpuRing staging;
    volatile LONG64 req_gen;  // monotonic upload request sequence
    volatile LONG64 done_gen; // highest req_gen whose pending uploads were completely drained & submitted
} g_uploads = {SRWLOCK_INIT};

// Next due time (GetTickCount64) for an opportunistic idle trim of the uploads rings on the
// no-pending submit path: one shared atomic claim per look period, so no-pending submissions
// pay a plain aligned read most of the time and never touch ring members outside g_uploads.lock.
static volatile LONG64 g_uploads_trim_ms = 0;

// Uploads what texture_sync holds on the tile queue. False if there is no tile queue (the caller uploads on
// its own queue then). When `ran` is non-null, `*ran` is true if uploads were drained (or nothing was
// pending). When `all_drained_out` is non-null, `*all_drained_out` is true only if all pending uploads were
// completely drained (not waiting for device writes and not skipped due to `try_only` lock contention).
static bool run_uploads_on_tile_queue(bool try_only = false, bool* ran = nullptr,
                                      bool* all_drained_out = nullptr) {
    if (ran)
        *ran = false;
    if (all_drained_out)
        *all_drained_out = false;
    ID3D12CommandQueue* queue = gpu_tile_queue();
    u32 slot = gpu_tile_queue_slot();
    if (!queue || slot == GPU_NO_QUEUE)
        return false;
    if (!texture_sync_pending()) {
        // Opportunistic idle trim on this existing submit cadence (the trims after uploads only
        // run when uploads ran): due-gated by the shared throttle above (and each ring's own
        // look_at inside trim) and a non-blocking lock try, so a no-upload submission never
        // waits behind upload recording and pays nothing while no look is due.
        u64 now_ms = GetTickCount64();
        LONG64 due_ms = g_uploads_trim_ms;
        if ((LONG64)(now_ms - (u64)due_ms) >= 0 &&
            InterlockedCompareExchange64(&g_uploads_trim_ms,
                                         (LONG64)(now_ms + GPU_RING_LOOK_PERIOD_MS), due_ms) == due_ms) {
            if (TryAcquireSRWLockExclusive(&g_uploads.lock)) {
                gpu_ring_trim(&g_uploads.scratch);
                gpu_ring_trim(&g_uploads.staging);
                ReleaseSRWLockExclusive(&g_uploads.lock);
            }
        }
        if (ran)
            *ran = true;
        if (all_drained_out)
            *all_drained_out = true;
        return true;
    }
    u64 tu0 = prof_enabled() ? prof_now_qpc() : 0;
    // Textures made since the last submission get their tiles first, and pages the uploads read through
    // the page tables are current before them (the page tables' queue waits for nothing either).
    target_tiles_submit();
    LONG64 my_req = InterlockedIncrement64(&g_uploads.req_gen);
    u64 ul0 = tu0 ? prof_now_qpc() : 0;
    if (try_only) {
        if (!TryAcquireSRWLockExclusive(&g_uploads.lock))
            return true;
    } else {
        AcquireSRWLockExclusive(&g_uploads.lock);
    }
    u64 ul1 = tu0 ? prof_now_qpc() : 0;
    if (tu0 && !try_only)
        prof_record(PROF_UPLOADS_LOCK_WAIT, prof_qpc_to_us(ul1 - ul0), 0, "d3d12", "UploadsLockWait");
    // If a preceding thread started a complete drain strictly after our request was numbered (my_req),
    // every texture write that happened-before our submission is already uploaded on the tile queue.
    if (g_uploads.done_gen >= my_req) {
        ReleaseSRWLockExclusive(&g_uploads.lock);
        if (ran)
            *ran = true;
        if (all_drained_out)
            *all_drained_out = true;
        if (tu0)
            prof_record(PROF_TEXTURE_UPLOAD, prof_qpc_to_us(prof_now_qpc() - tu0), 0, "d3d12",
                        "TextureUpload");
        return true;
    }
    // Snapshot the highest request currently waiting BEFORE polling device writes / draining inboxes.
    LONG64 batch_req = InterlockedCompareExchange64(&g_uploads.req_gen, 0, 0);
    // A preceding thread may have drained all pending uploads while we waited for g_uploads.lock.
    if (!texture_sync_pending()) {
        if (batch_req > g_uploads.done_gen)
            g_uploads.done_gen = batch_req;
        ReleaseSRWLockExclusive(&g_uploads.lock);
        if (ran)
            *ran = true;
        if (all_drained_out)
            *all_drained_out = true;
        if (tu0)
            prof_record(PROF_TEXTURE_UPLOAD, prof_qpc_to_us(prof_now_qpc() - tu0), 0, "d3d12",
                        "TextureUpload");
        return true;
    }
    g_uploads.lists.type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    g_uploads.lists.name = "texture uploads";
    g_uploads.scratch.slot = g_uploads.staging.slot = slot;
    g_uploads.staging.upload = true;
    g_uploads.scratch.soft_cap = MiB(256);
    g_uploads.staging.soft_cap = MiB(256);
    // One list takes so many textures and bytes; the work submitted next may sample any of them, so as many
    // lists go as it takes.
    TextureUploadSources sources;
    u32 source_count = 0;
    bool all_drained = false;
    for (bool more = true; more;) {
        u64 number = 0;
        sources.count = 0;
        texture_sync_submit(queue, slot, &number, &g_uploads.lists, &sources, &g_uploads.scratch,
                            &g_uploads.staging, &all_drained, &more);
        if (number) {
            gpu_ring_submitted(&g_uploads.scratch, number);
            gpu_ring_submitted(&g_uploads.staging, number);
        }
        if (sources.count) {
            IUnknown* objs[TEXTURE_UPLOAD_SOURCES];
            for (u32 i = 0; i < sources.count; i++)
                objs[i] = sources.resources[i];
            gpu_retire_batch(objs, sources.count);
        }
        source_count += sources.count;
    }
    if (all_drained && batch_req > g_uploads.done_gen)
        g_uploads.done_gen = batch_req;
    if (all_drained_out)
        *all_drained_out = all_drained;
    if (tu0)
        prof_record(PROF_UPLOADS_SYNC_SUBMIT, prof_qpc_to_us(prof_now_qpc() - ul1), source_count, "d3d12",
                    "UploadsSyncSubmit");
    gpu_ring_trim(&g_uploads.scratch);
    gpu_ring_trim(&g_uploads.staging);
    ReleaseSRWLockExclusive(&g_uploads.lock);
    console_memory_check(); // textures made meanwhile, tiles mapped now
    if (ran)
        *ran = true;
    if (tu0)
        prof_record(PROF_TEXTURE_UPLOAD, prof_qpc_to_us(prof_now_qpc() - tu0), source_count, "d3d12",
                    "TextureUpload");
    return true;
}

// When a held deferred dispatch stopped waiting for its pipeline: when the pipeline was made, or now if
// it waited behind other held work since.
static u64 deferred_held_until(const DeferredDispatch* d) {
    u64 now = shader_wait_now_us();
    u64 done = d->variant->done_us;
    return done && done < now ? done : now;
}

struct BacklogRunCtx {
    ConsoleCommandQueue* queue;
    bool uploaded;
    bool pt_synced;
};

// Whether a held-back op may depend on texture uploads that didn't already run before it was queued.
static bool backlog_uploads_pending(void*) {
    return texture_sync_pending();
}

static bool backlog_op_needs_uploads(const ConsoleCommandQueue* self, const BacklogOp& op) {
    // The shared decision (queue_backlog.h): generation hint first, texture_sync_pending as
    // the ground truth behind it for watch/placed marks whose release edge bumped nothing.
    return backlog_op_uploads_needed(op, self->type == D3D12_COMMAND_LIST_TYPE_COPY,
                                     mem_device_writes_outstanding(), texture_sync_release_gen(),
                                     backlog_uploads_pending, nullptr);
}

// Wake drain: first pass unconditional, then repeat only while the wake-urgent remainder
// strictly shrinks. Termination is progress-bounded (no arbitrary pass cap); concurrent
// replenishment that outpaces a pass stops the loop instead of spinning this submission
// (new wakes are drained by their own submissions; leftovers stay urgent/front-inserted).
template <typename PassFn>
static void drain_wake_uploads(PassFn pass) {
    pass();
    for (u32 prev = texture_sync_wake_urgent_count(); prev;) {
        pass();
        u32 now = texture_sync_wake_urgent_count();
        if (now >= prev)
            break;
        prev = now;
    }
}

// The work submitted next reads the views written so far: those of textures still being filled show first.
// Queue lock held.
static void follow_fills(ID3D12CommandQueue* desktop) {
    if (console_descriptor_fills_waiting() && texture_sync_pending())
        run_uploads_on_tile_queue(); // textures other threads made since this submission's uploads
    console_descriptor_follow_fills(desktop);
}

// Publishes target tiles, page tables, and pending texture fills before non-internal lists run.
// Inside one queue_execute_command_lists() call (after hoisted descriptor mirroring) or one
// backlog_run() drain, the first gpu_page_tables_submit() already polled device writes and published
// prior CPU writes (and any mid-call CPU-to-GPU fence release flushes via gpu_page_tables_release()).
// Later flushes use gpu_page_tables_submit_pending(): pages a CPU fault gave back via on_taken()
// (g_pt.work) or other direct page-table work still flush immediately, while concurrent watch-end
// reports stay on the shared-lock fast path and only wait on the last page-table submission. Queue
// lock held.
static void submit_tiles_and_pt(ID3D12CommandQueue* desktop, bool* pt_synced = nullptr) {
    if (prof_enabled()) {
        u64 t0 = prof_now_qpc();
        target_tiles_submit(); // textures recorded into the lists get their tiles first
        prof_record(PROF_TARGET_TILES, prof_qpc_to_us(prof_now_qpc() - t0), 0, "d3d12", "TargetTilesSubmit");
    } else {
        target_tiles_submit(); // textures recorded into the lists get their tiles first
    }
    // First preparation in a drain publishes and polls, later ones skip that; the pending flush after
    // follow_fills is the GpuPtWriter's, so it need not be repeated here.
    if (!pt_synced || !*pt_synced) {
        gpu_page_tables_submit(desktop);
        if (pt_synced)
            *pt_synced = true;
    }
    follow_fills(desktop);
}

// Hands a coalesced run of consecutive ready BACKLOG_EXECUTE ops to the desktop queue in one
// ExecuteCommandLists + Signal call. Queue lock held.
static void run_execute_batch(BacklogOp* const* ops, u32 op_count, void* ctx_ptr) {
    BacklogRunCtx* ctx = (BacklogRunCtx*)ctx_ptr;
    ConsoleCommandQueue* self = ctx->queue;
    bool any_non_internal = false;
    bool need_uploads = false;
    ID3D12CommandList* merged[BACKLOG_LISTS];
    IUnknown* to_retire[BACKLOG_LISTS];
    u32 total_lists = 0;
    for (u32 i = 0; i < op_count; i++) {
        const BacklogOp& op = *ops[i];
        if (op.count && !op.internal)
            any_non_internal = true;
        if (!ctx->uploaded && backlog_op_needs_uploads(self, op))
            need_uploads = true;
        for (u32 j = 0; j < op.count; j++) {
            merged[total_lists] = op.lists[j];
            to_retire[total_lists] = op.lists[j];
            total_lists++;
        }
    }
    if (need_uploads) {
        bool ran = false;
        drain_wake_uploads([&] { ran = run_uploads_on_tile_queue(false); });
        ctx->uploaded = ran;
    } else if (texture_sync_wake_urgent_count()) {
        drain_wake_uploads([&] { run_uploads_on_tile_queue(false); });
    }
    u64 final_number = ops[op_count - 1]->number;
    if (any_non_internal)
        submit_tiles_and_pt(self->desktop, &ctx->pt_synced);
    {
        // Execute and signal only (retire/report below are outside). Internal fence-value lists write
        // through a window, not the page tables, so they take no admission.
        GpuPtWriter writer(any_non_internal ? self->desktop : nullptr);
        gpu_queue_execute_reserved(self->desktop, self->slot, final_number, total_lists, merged);
    }
    if (total_lists)
        gpu_retire_batch(to_retire, total_lists);
}

// Hands one held-back op to the desktop queue. Queue lock held.
static void run_op(BacklogOp& op, void* ctx_ptr) {
    if (op.kind == BACKLOG_EXECUTE) {
        BacklogOp* single = &op;
        run_execute_batch(&single, 1, ctx_ptr);
        return;
    }
    BacklogRunCtx* ctx = (BacklogRunCtx*)ctx_ptr;
    ConsoleCommandQueue* self = ctx->queue;
    // Held work may have waited for data a title streamed into textures meanwhile (released by a CPU
    // fence/counter signal or storage request): those uploads go first, on the tile queue, which the work
    // follows.
    if (!ctx->uploaded && backlog_op_needs_uploads(self, op)) {
        bool ran = false;
        drain_wake_uploads([&] { ran = run_uploads_on_tile_queue(false); });
        ctx->uploaded = ran;
    } else if (texture_sync_wake_urgent_count()) {
        // An earlier capped pass (or the wakeup try-pass) left wake-urgent entries:
        // ctx->uploaded only proves a pass ran, not that it drained. This op must not
        // execute ahead of them.
        drain_wake_uploads([&] { run_uploads_on_tile_queue(false); });
    }
    switch (op.kind) {
    case BACKLOG_EXECUTE:
        break;
    case BACKLOG_SIGNAL:
        gpu_queue_signal_on(self->desktop, op.fence, op.value);
        gpu_retire(op.fence);
        wake_held_waits(self);
        break;
    case BACKLOG_WAIT: {
        u64 comp = op.fence->GetCompletedValue();
        if (comp == UINT64_MAX || comp < op.value) {
            gpu_queue_wait_on(self->desktop, op.fence, op.value);
            gpu_retire(op.fence);
        } else {
            op.fence->Release();
        }
        break;
    }
    case BACKLOG_PRESENT: {
        u64 done = presenter_present(self->desktop, self->slot, op.number, op.planes, op.count);
        if (op.count)
            frame_on_present(op.token, done);
        IUnknown* planes_retire[PRESENT_MAX_PLANES];
        u32 retire_count = 0;
        for (u32 i = 0; i < op.count; i++) {
            if (op.planes[i].texture)
                planes_retire[retire_count++] = op.planes[i].texture;
        }
        if (retire_count)
            gpu_retire_batch(planes_retire, retire_count);
        break;
    }
    case BACKLOG_DEFERRED: {
        u32 entry;
        ID3D12CommandList* list = record_deferred(self, op.deferred, &entry);
        if (list)
            submit_tiles_and_pt(self->desktop, &ctx->pt_synced);
        {
            // Execute and signal only.
            GpuPtWriter writer(list ? self->desktop : nullptr);
            gpu_queue_execute_reserved(self->desktop, self->slot, op.number, list ? 1 : 0, &list);
        }
        if (list)
            gpu_list_pool_submitted(&self->deferred_lists, entry, op.number);
        if (op.held_since)
            console_pipeline_report_hold(op.deferred->pso, op.held_since, deferred_held_until(op.deferred));
        deferred_dispatch_release(op.deferred);
        break;
    }
    case BACKLOG_UPLOAD: // everything before it is on the desktop queue: its number is the next
        run_uploads(self, op.number);
        ctx->pt_synced = false;
        break;
    }
}

// Whether submission `number` of queue slot `slot` finished (or there is no such run: GPU_NO_QUEUE).
static bool reached(u32 slot, u32 generation, u64 number) {
    return slot == GPU_NO_QUEUE || gpu_queue_reached(slot, generation, number);
}

// Whether the run that execute and deferred ops wait for finished (or there is none).
static bool after_reached(const BacklogOp& op) {
    return reached(op.after_slot, op.after_generation, op.after);
}

static bool op_ready(const BacklogOp& op, void*) {
    switch (op.kind) {
    case BACKLOG_WAIT:
        return gpu_fence_wait_covered(op.fence, op.value);
    case BACKLOG_EXECUTE:
        return after_reached(op);
    case BACKLOG_DEFERRED:
        return after_reached(op) && deferred_dispatch_ready(op.deferred);
    default:
        return true;
    }
}

// Sets the backlog's event to follow what the first op waits for: the fence value of a wait, or the
// run lists wait for. A signal queued meanwhile also sets it (wake_held_waits), and so does a pipeline
// made for a deferred dispatch (console_queues_wake), which has no fence to follow. Returns true when a
// new registration was armed (the caller must re-check op_ready). Queue lock held.
static bool arm(ConsoleCommandQueue* self, const BacklogOp& op) {
    QueueBacklog& b = self->backlog;
    ID3D12Fence* fence;
    u64 value;
    if (op.kind == BACKLOG_WAIT) {
        fence = op.fence;
        value = op.value;
    } else if (!after_reached(op)) {
        fence = gpu_queue_fence(op.after_slot);
        value = op.after;
    } else {
        return false;
    }
    if (!b.event || (b.armed_fence == fence && b.armed_value == value))
        return false; // (without an event SetEventOnCompletion would block)
    HRESULT hr = fence ? fence->SetEventOnCompletion(value, b.event) : E_FAIL;
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("d3d12", "cannot follow a fence for held-back queue work (0x%08lx)", (unsigned long)hr);
        return false; // the next call into the queue tries again
    }
    fence->AddRef(); // (the op holding it may run and let it go before the registration fires)
    if (b.armed_fence)
        b.armed_fence->Release();
    b.armed_fence = fence;
    b.armed_value = value;
    return true;
}

// The registration arm() made fired: the next arm may register again. Wakeups by wake_held_waits leave
// a pending one in place, or every signal queued elsewhere would add a registration. Queue lock held.
static void disarm_if_fired(QueueBacklog& b) {
    if (b.armed_fence && b.armed_fence->GetCompletedValue() >= b.armed_value) {
        b.armed_fence->Release();
        b.armed_fence = nullptr;
    }
}

// Hands held-back work to the desktop queue, in order, as far as it can go without waiting. What the
// first op waits for can arrive between the look that found it missing and arm(), which then finds
// nothing left to follow (a run finished meanwhile): so it looks again once armed, and goes on if it came.
// Queue lock held.
static void backlog_run(ConsoleCommandQueue* self, bool uploads_done = false) {
    u32 before = self->backlog.count;
    u64 t0 = (prof_enabled() && before) ? prof_now_qpc() : 0;
    BacklogRunCtx ctx = {self, uploads_done, false};
    while (BacklogOp* waiting = backlog_run_ready_batched(&self->backlog, op_ready, run_execute_batch, run_op,
                                                          note_backlog_popped, &ctx)) {
        bool newly_armed = arm(self, *waiting);
        bool deferred_wait = waiting->kind == BACKLOG_DEFERRED && !deferred_dispatch_ready(waiting->deferred);
        if (deferred_wait)
            console_pipeline_front(waiting->deferred->pso, waiting->deferred->variant);
        if ((!newly_armed && !deferred_wait) || !op_ready(*waiting, self))
            break; // armed, or a pipeline's end wakes it (console_queues_wake)
    }
    if (t0)
        prof_record(PROF_BACKLOG_RUN, prof_qpc_to_us(prof_now_qpc() - t0), before, "d3d12", "BacklogRun");
}

// Checks under shared lock whether the queue's ready backlog prefix actually contains an execute/deferred
// op that requires texture uploads, avoiding speculative upload lock contention for unready or signal/wait
// ops.
static bool backlog_needs_uploads_shared(ConsoleCommandQueue* self) {
    if (self->type == D3D12_COMMAND_LIST_TYPE_COPY || *(volatile u32*)&self->backlog.count == 0)
        return false;
    bool need = false;
    AcquireSRWLockShared(&self->lock);
    const QueueBacklog& b = self->backlog;
    for (u32 i = 0; i < b.count; i++) {
        const BacklogOp& op = b.ops[(b.first + i) % b.capacity];
        if (!op_ready(op, self))
            break;
        if (backlog_op_needs_uploads(self, op)) {
            need = true;
            break;
        }
    }
    ReleaseSRWLockShared(&self->lock);
    return need;
}

// The run the first held-back op waits for finished (or an older one the event followed).
static void CALLBACK backlog_wakeup(void* context, BOOLEAN) {
    ConsoleCommandQueue* self = (ConsoleCommandQueue*)context;
    bool ran = false;
    if (backlog_needs_uploads_shared(self) && texture_sync_pending())
        run_uploads_on_tile_queue(true, &ran);
    AcquireSRWLockExclusive(&self->lock);
    disarm_if_fired(self->backlog);
    backlog_run(self, ran);
    ReleaseSRWLockExclusive(&self->lock);
}

// Hands all held-back work to the desktop queue, waiting for what it waits for: only when the queue
// goes away, or without memory to hold more back. Queue lock held.
static void backlog_drain(ConsoleCommandQueue* self) {
    while (BacklogOp* op = backlog_front(&self->backlog)) {
        if ((op->kind == BACKLOG_EXECUTE || op->kind == BACKLOG_DEFERRED) && !after_reached(*op))
            gpu_queue_wait(op->after_slot, op->after);
        if (op->kind == BACKLOG_DEFERRED)
            deferred_dispatch_wait(op->deferred); // workers never wait for queues: this ends
        BacklogRunCtx ctx = {self, false, false};
        run_op(*op, &ctx);
        backlog_pop(&self->backlog);
        InterlockedDecrement(&g_total_backlog_ops);
    }
}

// What the first held-back op of `self` waits for, for the log. Queue lock held.
static void describe_front(ConsoleCommandQueue* self, char* out, usize size) {
    const BacklogOp* op = backlog_front(&self->backlog);
    if (!op) {
        snprintf(out, size, "nothing");
        return;
    }
    static const char* const k_kinds[] = {"lists", "a fence signal", "a fence wait", "a present",
                                          "a deferred dispatch", "texture uploads"};
    const char* kind = op->kind < ARRAY_COUNT(k_kinds) ? k_kinds[op->kind] : "?";
    if (op->kind == BACKLOG_WAIT && op->fence) {
        snprintf(out, size, "%s for value %llu of a fence at %llu", kind, (unsigned long long)op->value,
                 (unsigned long long)op->fence->GetCompletedValue());
    } else if (op->kind == BACKLOG_DEFERRED && op->deferred) {
        const ConsolePipelineState* pso = op->deferred->pso;
        const PipelineVariant* v = op->deferred->variant;
        u64 held_ms = op->held_since ? (shader_wait_now_us() - op->held_since) / 1000 : 0;
        snprintf(out, size, "%s of program %016llx, its pipeline %s, held %llu ms", kind,
                 pso && pso->programs[0] ? (unsigned long long)pso->programs[0]->key : 0ull,
                 !v ? "unknown" : v->state == VARIANT_BUILDING ? "being made"
                                : v->state == VARIANT_READY    ? "made"
                                                               : "failed",
                 (unsigned long long)held_ms);
    } else if ((op->kind == BACKLOG_EXECUTE || op->kind == BACKLOG_DEFERRED) && op->after_slot != GPU_NO_QUEUE) {
        snprintf(out, size, "%s after submission %llu of queue slot %u, which is at %llu", kind,
                 (unsigned long long)op->after, op->after_slot,
                 (unsigned long long)gpu_queue_completed(op->after_slot));
    } else {
        snprintf(out, size, "%s", kind);
    }
}

void console_queues_dump() {
    bool slot_locked = TryAcquireSRWLockShared(&g_slot_queues_lock) != 0;
    LOG_I("d3d12", "---- console queues state%s ----", slot_locked ? "" : " (g_slot_queues_lock held)");
    for (u32 s = 0; s < GPU_MAX_QUEUES; s++) {
        ConsoleCommandQueue* q = g_slot_queues[s];
        if (!q)
            continue;
        bool q_locked = TryAcquireSRWLockShared(&q->lock) != 0;
        if (q_locked) {
            char front[200];
            describe_front(q, front, sizeof(front));
            LOG_I("d3d12", "  console queue slot=%u type=%d backlog=%u front=(%s)", s, (int)q->type,
                  q->backlog.count, front);
            ReleaseSRWLockShared(&q->lock);
        } else {
            LOG_I("d3d12", "  console queue slot=%u type=%d (queue->lock held, backlog=%u)", s, (int)q->type,
                  *(volatile u32*)&q->backlog.count);
        }
    }
    if (slot_locked)
        ReleaseSRWLockShared(&g_slot_queues_lock);
}

// A new held-back op at the end of the backlog, or nullptr if the work has to go straight to the queue
// (after draining the backlog: logged, out of memory). Queue lock held.
static BacklogOp* hold_back(ConsoleCommandQueue* self) {
    QueueBacklog& b = self->backlog;
    if (!b.event) {
        b.armed_fence = nullptr;
        b.event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (b.event && !RegisterWaitForSingleObject(&b.wait, b.event, backlog_wakeup, self, INFINITE,
                                                    WT_EXECUTEDEFAULT)) {
            CloseHandle(b.event);
            b.event = nullptr;
        }
        if (!b.event)
            LOG_E("d3d12",
                  "cannot make a thread pool wait for held-back queue work (%lu); it moves on with "
                  "later submissions only",
                  GetLastError());
    }
    BacklogOp* op = backlog_push(&b);
    if (!op) {
        LOG_E("d3d12", "out of memory holding back queue work; waiting for the GPU instead");
        backlog_drain(self);
    } else {
        InterlockedIncrement(&g_total_backlog_ops);
        if (b.count == 256) {
            char what[200];
            describe_front(self, what, sizeof(what));
            LOG_W("d3d12", "a queue holds back %u submissions: what the first waits for doesn't come (%s)",
                  b.count, what);
        }
    }
    return op;
}

// --- submissions -------------------------------------------------------------------------------------

// Hands `lists` (none: just a count) to the desktop queue, after the page table work they need, once
// submission `after` of queue slot `after_slot` finished (GPU_NO_QUEUE: no such wait). Held back while
// anything else is, or while that run isn't finished. Returns the queue submission it is (reserved when
// held back). Queue lock held.
static u64 submit(ConsoleCommandQueue* self, u32 count, ID3D12CommandList* const* lists, u32 after_slot,
                  u32 after_generation, u64 after, u64 upload_gen = 0, bool internal = false,
                  bool* pt_synced = nullptr) {
    bool ready = after_slot == GPU_NO_QUEUE || gpu_queue_reached(after_slot, after_generation, after);
    if (!self->backlog.count && ready) {
        if (count && !internal)
            submit_tiles_and_pt(self->desktop, pt_synced);
        GpuPtWriter writer(count && !internal ? self->desktop : nullptr);
        return gpu_queue_execute(self->desktop, self->slot, count, lists);
    }
    if (pt_synced)
        *pt_synced = false;
    BacklogOp* op = hold_back(self);
    if (!op) {
        if (!ready)
            gpu_queue_wait(after_slot, after);
        if (count && !internal)
            submit_tiles_and_pt(self->desktop, pt_synced);
        GpuPtWriter writer(count && !internal ? self->desktop : nullptr);
        return gpu_queue_execute(self->desktop, self->slot, count, lists);
    }
    op->kind = BACKLOG_EXECUTE;
    op->internal = internal;
    op->count = count;
    op->after_slot = ready ? GPU_NO_QUEUE : after_slot;
    op->after_generation = after_generation;
    op->after = after;
    op->upload_gen = upload_gen;
    for (u32 i = 0; i < count; i++) {
        lists[i]->AddRef();
        op->lists[i] = lists[i];
    }
    u64 number = gpu_queue_reserve(self->slot);
    op->number = number;
    if (self->backlog.count == 1)
        backlog_run(self); // runs what is ready by now (the op may be gone after) and arms the wait
    return number;
}

// A desktop fence signal or wait on the queue, in order with its submissions. A wait nothing queued
// ends yet is held back until something does. Queue lock held.
static void fence_op(ConsoleCommandQueue* self, BacklogKind kind, ID3D12Fence* fence, u64 value,
                     bool wait_covered = false) {
    if (kind == BACKLOG_WAIT) {
        u64 comp = fence->GetCompletedValue();
        if (comp != UINT64_MAX && comp >= value)
            return;
    } else {
        console_counter_note_gpu_signal(fence); // before anything can see the signal queued
    }
    bool hold = self->backlog.count ||
                (kind == BACKLOG_WAIT && !wait_covered && !gpu_fence_wait_covered(fence, value));
    BacklogOp* op = hold ? hold_back(self) : nullptr;
    if (!op) {
        if (kind == BACKLOG_SIGNAL) {
            gpu_queue_signal_on(self->desktop, fence, value);
            wake_held_waits(self);
        } else {
            gpu_queue_wait_on(self->desktop, fence, value);
        }
        return;
    }
    op->kind = kind;
    fence->AddRef();
    op->fence = fence;
    op->value = value;
    if (self->backlog.count == 1)
        backlog_run(self); // covered meanwhile, or the wait arms
}

static void queue_destroy(void* object) {
    ConsoleCommandQueue* queue = (ConsoleCommandQueue*)object;
    if (queue->slot != GPU_NO_QUEUE) {
        AcquireSRWLockExclusive(&g_slot_queues_lock);
        g_slot_queues[queue->slot] = nullptr;
        ReleaseSRWLockExclusive(&g_slot_queues_lock);
    }
    AcquireSRWLockExclusive(&queue->lock);
    backlog_drain(queue);
    ReleaseSRWLockExclusive(&queue->lock);
    if (queue->backlog.wait)
        UnregisterWaitEx(queue->backlog.wait, INVALID_HANDLE_VALUE); // waits for a running wakeup
    if (queue->backlog.event)
        CloseHandle(queue->backlog.event);
    if (queue->backlog.armed_fence)
        queue->backlog.armed_fence->Release();
    backlog_free(&queue->backlog);
    gpu_queue_unregister(queue->slot);
    gpu_list_pool_release(&queue->writers);
    gpu_list_pool_release(&queue->uploaders);
    gpu_list_pool_release(&queue->deferred_lists);
    gpu_ring_release(&queue->scratch);
    gpu_ring_release(&queue->staging);
}

// Texture contents waiting for upload from title memory go first, from a list of the queue's own. A
// queue holding work back takes them only when its backlog reaches them (BACKLOG_UPLOAD): taken now, the
// tile mappings would change ahead of the held work, and other queues, which the title doesn't sync with
// this one for CPU-written textures, would find nothing pending and sample textures the held list hasn't
// filled yet. Left pending, the next submission on a queue holding nothing takes them first. Queue lock
// held.
static void upload_textures(ConsoleCommandQueue* self) {
    if (self->type == D3D12_COMMAND_LIST_TYPE_COPY || !texture_sync_pending())
        return;
    // Not held back with the queue's work: the tile queue waits for none of it.
    if (run_uploads_on_tile_queue())
        return;
    if (self->backlog.count) {
        if (backlog_back(&self->backlog)->kind == BACKLOG_UPLOAD)
            return; // that one takes whatever is pending when it runs
        if (BacklogOp* op = hold_back(self)) {
            op->kind = BACKLOG_UPLOAD;
            op->number = gpu_queue_reserve(self->slot);
            return; // (the backlog's front isn't ready: queue_execute_command_lists ran it first)
        }
        // out of memory to hold it back: the backlog was handed over, so it goes now
    }
    run_uploads(self, 0); // nothing held back: its number, if it takes one, is the next
}

static HRESULT WINAPI queue_copy_page_mappings_x(ConsoleCommandQueue*, D3D12_GPU_VIRTUAL_ADDRESS destination,
                                                 UINT range_count, const ConsolePageRange* ranges,
                                                 D3D12_GPU_VIRTUAL_ADDRESS pool, UINT pool_pages,
                                                 UINT flags) {
    return console_copy_page_mappings(destination, range_count, ranges, pool, pool_pages, flags);
}

static HRESULT WINAPI queue_clear_page_mappings_x(ConsoleCommandQueue*, D3D12_GPU_VIRTUAL_ADDRESS destination,
                                                  UINT page_count, UINT flags) {
    ConsolePageRange r = {PAGE_RANGE_NULL, 0, page_count};
    return console_copy_page_mappings(destination, 1, &r, 0, 0, flags);
}

static HRESULT WINAPI queue_copy_page_mappings_batch_x(ConsoleCommandQueue*, UINT batch_count,
                                                       const ConsolePageBatch* batches,
                                                       D3D12_GPU_VIRTUAL_ADDRESS pool, UINT pool_pages,
                                                       UINT flags) {
    if (!batches && batch_count)
        return E_INVALIDARG;
    HRESULT result = S_OK;
    for (UINT i = 0; i < batch_count; i++) {
        HRESULT hr = console_copy_page_mappings(batches[i].destination, batches[i].range_count,
                                                batches[i].ranges, pool, pool_pages, flags);
        if (FAILED(hr))
            result = hr;
    }
    return result;
}

// Lists submitted per desktop call; longer submissions are split, which keeps their order.
#define SUBMIT_BATCH BACKLOG_LISTS

// The lists of the next desktop submission, and the run they wait for (after_slot GPU_NO_QUEUE: none).
struct SubmitBatch {
    ID3D12CommandList* lists[SUBMIT_BATCH];
    u32 count;
    u32 after_slot;
    u32 after_generation;
    u64 after;
    u64 upload_gen;
};

// Submits the batch. Returns the submission's number, or `last` if there was nothing. Queue lock held.
static u64 flush(ConsoleCommandQueue* self, SubmitBatch* b, u64 last, bool* pt_synced = nullptr) {
    if (!b->count)
        return last;
    u64 number = submit(self, b->count, b->lists, b->after_slot, b->after_generation, b->after, b->upload_gen,
                        false, pt_synced);
    b->count = 0;
    b->after_slot = GPU_NO_QUEUE;
    return number;
}

// A deferred dispatch to the desktop queue, in order with the submissions: recorded and submitted now if
// its pipeline is made (or failed) and nothing is held back, else held back until it is (and until the
// run `batch` waits for, which it takes over: what follows is behind it). Returns the queue submission
// it is, or `last` if nothing was submitted. Queue lock held.
static u64 submit_deferred(ConsoleCommandQueue* self, DeferredDispatch* d, SubmitBatch* batch, u64 last,
                           bool* pt_synced = nullptr) {
    u32 after_slot = batch->after_slot;
    batch->after_slot = GPU_NO_QUEUE;
    bool ready = reached(after_slot, batch->after_generation, batch->after) && deferred_dispatch_ready(d);
    BacklogOp* op = ready && !self->backlog.count ? nullptr : hold_back(self);
    if (op) {
        if (pt_synced)
            *pt_synced = false;
        op->kind = BACKLOG_DEFERRED;
        op->after_slot = after_slot;
        op->after_generation = batch->after_generation;
        op->after = batch->after;
        op->upload_gen = batch->upload_gen;
        deferred_dispatch_add_ref(d);
        op->deferred = d;
        op->held_since = deferred_dispatch_ready(d) ? 0 : shader_wait_now_us();
        u64 number = gpu_queue_reserve(self->slot);
        op->number = number;
        // The pipeline's end looks at the backlog's count after its state (finish_variant): with the
        // count published before the state is read here, one of the two sees the other.
        MemoryBarrier();
        if (self->backlog.count == 1)
            backlog_run(self); // runs what is ready by now (the op may be gone after)
        return number;
    }
    if (!ready) { // out of memory to hold it back (the backlog was handed over): waited for here
        if (!reached(after_slot, batch->after_generation, batch->after))
            gpu_queue_wait(after_slot, batch->after);
        deferred_dispatch_wait(d);
    }
    u32 entry;
    ID3D12CommandList* list = record_deferred(self, d, &entry);
    if (!list)
        return last;
    u64 number = submit(self, 1, &list, GPU_NO_QUEUE, 0, 0, 0, false, pt_synced);
    gpu_list_pool_submitted(&self->deferred_lists, entry, number);
    return number;
}

// Each console list runs its parts in order, with the fence signals and waits between them. A console
// list can be submitted again while it still runs; desktop lists can't, so that run is held back until
// the one before finished (the same list twice in one call is the same case).
static void WINAPI queue_execute_command_lists(ConsoleCommandQueue* self, UINT count,
                                               ConsoleCommandList* const* lists) {
    cpu_steer_render_thread();
    // Opportunistic frame-read heap packing requested under memory pressure (console_memory_counters):
    // tries the page-table locks, never waits, and does nothing when nothing is requested. Called here
    // with no lock held, before any of this submission's own locks.
    gpu_page_tables_pack();
    u64 exec_t0 = prof_enabled() ? prof_now_qpc() : 0;
    bool tile_uploads_done = false;
    if (exec_t0) {
        u64 dt0 = exec_t0;
        console_descriptor_tick(); // views no table used for a while go (no lock held: it releases textures)
        u64 dt1 = prof_now_qpc();
        prof_record(PROF_DESC_TICK, prof_qpc_to_us(dt1 - dt0), 0, "d3d12", "DescTick");
        if (self->type != D3D12_COMMAND_LIST_TYPE_COPY) {
            console_descriptor_sync_written();
            u64 dt2 = prof_now_qpc();
            prof_record(PROF_DESC_SYNC_WRITTEN, prof_qpc_to_us(dt2 - dt1), 0, "d3d12", "DescSyncWritten");
        }
    } else {
        console_descriptor_tick(); // views no table used for a while go (no lock held: it releases textures)
        if (self->type != D3D12_COMMAND_LIST_TYPE_COPY)
            console_descriptor_sync_written();
    }
    u64 upload_rel_gen = 0;
    bool tile_uploads_drained = false;
    if (self->type != D3D12_COMMAND_LIST_TYPE_COPY) {
        upload_rel_gen = texture_sync_release_gen();
        if (run_uploads_on_tile_queue(false, nullptr, &tile_uploads_drained)) {
            tile_uploads_done = true;
            // A pass uploads a budget's worth. What the title wrote before this submission is in memory
            // for its work on console, whatever the GPU reads it through (bindless reads included, which
            // no table mirror wakes): passes go on while they make progress. What is still being written
            // (device writes) or written meanwhile stays for later submissions.
            for (u32 prev = texture_sync_dirty_count(); !tile_uploads_drained && prev;) {
                run_uploads_on_tile_queue(false, nullptr, &tile_uploads_drained);
                u32 now = texture_sync_dirty_count();
                if (now >= prev)
                    break;
                prev = now;
            }
        }
    }
    // The preparation above (uploads, console_memory_check) may have requested a pack: run it now, still
    // with no lock held and outside any page-table admission.
    gpu_page_tables_pack();
    if (exec_t0) {
        u64 ql0 = prof_now_qpc();
        AcquireSRWLockExclusive(&self->lock);
        prof_record(PROF_QUEUE_LOCK, prof_qpc_to_us(prof_now_qpc() - ql0), 0, "d3d12", "QueueLock");
    } else {
        AcquireSRWLockExclusive(&self->lock);
    }
    backlog_run(self, tile_uploads_done && tile_uploads_drained); // what can go now goes first
    if (!tile_uploads_done)
        upload_textures(self);
    // Wake-urgent leftovers from capped passes above (or wakes pushed by recording threads
    // since): drain them before any list below flushes — lists without descriptor tables
    // get the same protection here that mirrored lists get after mirror_tables.
    if (texture_sync_wake_urgent_count())
        drain_wake_uploads([&] { upload_textures(self); });
    // What a burst of uploads grew the rings to goes back (their regions taken so far are submitted).
    gpu_ring_trim(&self->scratch);
    gpu_ring_trim(&self->staging);
    SubmitBatch b;
    b.count = 0;
    b.after_slot = GPU_NO_QUEUE;
    b.upload_gen = (tile_uploads_done && tile_uploads_drained) ? upload_rel_gen : 0;
    bool pt_synced = false;
    bool hoisted_mirror = gpu_tile_queue() != nullptr;
    if (hoisted_mirror) {
        u64 wake_gen = texture_sync_wake_gen();
        bool mirrored_any = false;
        for (UINT i = 0; i < count; i++) {
            ConsoleCommandList* list = lists[i];
            if (!list || !list->table_count)
                continue;
            bool dup = false;
            for (UINT k = 0; k < i; k++) {
                if (lists[k] == list) {
                    dup = true;
                    break;
                }
            }
            if (dup)
                continue;
            u64 dm0 = exec_t0 ? prof_now_qpc() : 0;
            console_descriptor_mirror_tables(list->tables, list->table_count);
            if (dm0)
                prof_record(PROF_DESC_MIRROR, prof_qpc_to_us(prof_now_qpc() - dm0), list->table_count,
                            "d3d12", "DescMirror");
            mirrored_any = true;
        }
        if (mirrored_any && (texture_sync_wake_urgent_count() || texture_sync_wake_gen() != wake_gen))
            drain_wake_uploads([&] { upload_textures(self); });
    }
    u64 last = 0; // the call's last submission
    for (UINT i = 0; i < count; i++) {
        ConsoleCommandList* list = lists[i];
        if (!list)
            continue;
        for (UINT k = 0; k < i; k++) {
            if (lists[k] != list)
                continue;
            last = flush(self, &b, last, &pt_synced);
            list->submitted_slot = self->slot;
            list->submitted_generation = self->generation;
            list->submitted_number = last;
            break;
        }
        if (list->submitted_slot != GPU_NO_QUEUE &&
            !gpu_queue_reached(list->submitted_slot, list->submitted_generation, list->submitted_number)) {
            last = flush(self, &b, last, &pt_synced); // the lists before don't wait for it
            b.after_slot = list->submitted_slot;
            b.after_generation = list->submitted_generation;
            b.after = list->submitted_number;
        }
        if (!hoisted_mirror && list->table_count) {
            u64 dm0 = exec_t0 ? prof_now_qpc() : 0;
            u64 wake_gen = texture_sync_wake_gen();
            console_descriptor_mirror_tables(list->tables, list->table_count);
            if (dm0)
                prof_record(PROF_DESC_MIRROR, prof_qpc_to_us(prof_now_qpc() - dm0), list->table_count,
                            "d3d12", "DescMirror");
            pt_synced = false;
            // Mirroring above runs after this submission's uploads and may resurrect dormant
            // textures (wake pushes). The immediate path never re-checks uploads, so drain them
            // now, before this list's segments flush below; held-back queues keep the backlog
            // path (upload_gen mismatch forces the same uploads in run_op), and upload_textures
            // itself defers own-queue work into the backlog when held. Drain wakes in strictly-decreasing
            // passes: past MAX_UPLOADS the rest stay urgent and
            // front-inserted for the next submit, never skipped permanently.
            if (texture_sync_wake_urgent_count() || texture_sync_wake_gen() != wake_gen)
                drain_wake_uploads([&] { upload_textures(self); });
        }
        // Bottom-level structures the list builds: instances name them from its submission on (the table is
        // uploaded before it runs). The list itself names top-level ones (see BuiltStructure). A structure
        // dropped since it was targeted was unmapped under the recording in flight: publishing nothing is
        // what its entry must keep saying (rt_structure_publish_bottom). Their leases stay held across
        // submissions and replays until the list is reset (see RtLease in rt_structures.h).
        for (u32 s = 0; s < list->built_structure_count; s++) {
            const ConsoleCommandList::BuiltStructure& bs = list->built_structures[s];
            if (!bs.top && rt_structure_publish_bottom(bs.address, bs.location, bs.nodes))
                pt_synced = false;
        }
        for (u32 s = 0; s < list->segment_count; s++) {
            const ListSegment& seg = list->segments[s];
            if (b.count == SUBMIT_BATCH)
                last = flush(self, &b, last, &pt_synced);
            if (seg.closed) // a part that didn't close would remove the device (logged at Close)
                b.lists[b.count++] = seg.list;
            if (s + 1 == list->segment_count)
                break;
            if (seg.sync == LIST_SYNC_WAIT) {
                u64 comp = seg.fence->GetCompletedValue();
                if (comp != UINT64_MAX && comp >= seg.value)
                    continue; // wait is already satisfied; keep coalescing SubmitBatch
            }
            last = flush(self, &b, last, &pt_synced);
            u64 qs0 = exec_t0 ? prof_now_qpc() : 0;
            switch (seg.sync) {
            case LIST_SYNC_SIGNAL:
                fence_op(self, BACKLOG_SIGNAL, seg.fence, seg.value);
                break;
            case LIST_SYNC_WAIT: {
                bool covered = gpu_fence_wait_covered(seg.fence, seg.value);
                if (seg.counter && !covered) {
                    if (console_counter_wait(seg.counter, seg.value, self->desktop))
                        pt_synced = true;
                }
                fence_op(self, BACKLOG_WAIT, seg.fence, seg.value, covered);
                break;
            }
            case LIST_SYNC_DEFERRED:
                last = submit_deferred(self, seg.deferred, &b, last, &pt_synced);
                break;
            }
            if (qs0)
                prof_record(PROF_QUEUE_SYNC, prof_qpc_to_us(prof_now_qpc() - qs0), (u64)seg.sync, "d3d12",
                            "QueueSync");
        }
    }
    last = flush(self, &b, last, &pt_synced);
    u64 submission = last ? last : submit(self, 0, nullptr, GPU_NO_QUEUE, 0, 0);
    bool held_back = self->backlog.count != 0;
    for (UINT i = 0; i < count; i++) {
        if (lists[i]) {
            // Views top-level entries named before the list changed them: free of work submitted until now.
            for (u32 s = 0; s < lists[i]->built_structure_count; s++) {
                ConsoleCommandList::BuiltStructure& bs = lists[i]->built_structures[s];
                gpu_directory_release_structure_view(bs.old_view);
                bs.old_view = 0; // a list run again changes the entries to what they are already
            }
            lists[i]->submitted_slot = self->slot;
            lists[i]->submitted_generation = self->generation;
            lists[i]->submitted_number = submission;
            if (held_back) {
                if (!lists[i]->held_back) {
                    lists[i]->held_back = true;
                    lists[i]->held_back_slot = self->slot;
                    lists[i]->held_back_generation = self->generation;
                    lists[i]->held_back_number = submission;
                } else if (lists[i]->held_back_slot == self->slot &&
                           lists[i]->held_back_generation == self->generation) {
                    if (submission > lists[i]->held_back_number)
                        lists[i]->held_back_number = submission;
                } else {
                    lists[i]->held_back_slot = GPU_NO_QUEUE; // held on multiple queues: conservative retire
                }
            }
        }
    }
    ReleaseSRWLockExclusive(&self->lock);
    // Structures the lists — or a mapping change since — dropped: after the work given now. Every
    // submission, built structures or not, so drops retire during trace-only stretches too instead of
    // stalling until the next build; a no-op atomic read when nothing is waiting.
    rt_structures_submitted();
    if (gpu_options().serialize)
        gpu_queue_wait(self->slot, submission); // diagnostics: the GPU runs one submission at a time
    if (exec_t0)
        prof_record(PROF_EXECUTE_LISTS, prof_qpc_to_us(prof_now_qpc() - exec_t0), count, "d3d12",
                    "ExecuteCommandLists");
}

// The frame token and flags tie the work to console frame pacing.
static void WINAPI queue_execute_command_lists_2x(ConsoleCommandQueue* self, UINT count,
                                                  ConsoleCommandList* const* lists, UINT64, UINT) {
    queue_execute_command_lists(self, count, lists);
}

// Title code polls fence values in memory, so a queue signal also writes the value there once the
// queue's earlier work is done, from a small list run just before the desktop signal. Low half
// first: a reader never sees a value ahead of its time. Queue lock held.
static void write_fence_value(ConsoleCommandQueue* self, ConsoleFence* fence, u64 value) {
    if (!fence->value_desktop &&
        !console_translate_coherent((u64)fence->value, sizeof(u64), &fence->value_desktop)) {
        LOG_W_ONCE("d3d12", "fence value memory is not GPU-visible; queue signals won't update it");
        return;
    }
    u32 entry;
    ID3D12GraphicsCommandList8* list =
        gpu_list_pool_begin(&self->writers, gpu_queue_completed(self->slot), &entry);
    if (!list)
        return;
    // What GPU work wrote in eager units reaches title memory before the title can see the work done
    // (gpu/eager_units.h). Copy queues run no translated programs: nothing to carry.
    if (self->type != D3D12_COMMAND_LIST_TYPE_COPY)
        gpu_eager_record_flush(list);
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[2] = {{fence->value_desktop, (u32)value},
                                                      {fence->value_desktop + 4, (u32)(value >> 32)}};
    D3D12_WRITEBUFFERIMMEDIATE_MODE modes[2] = {D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
                                                D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT};
    list->WriteBufferImmediate(2, params, modes);
    HRESULT hr = list->Close();
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("d3d12", "cannot write a fence value from the queue (0x%08lx)", (unsigned long)hr);
        return;
    }
    ID3D12CommandList* lists[] = {list};
    gpu_list_pool_submitted(&self->writers, entry, submit(self, 1, lists, GPU_NO_QUEUE, 0, 0, 0, true));
}

static HRESULT WINAPI queue_signal(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value) {
    if (!fence)
        return E_INVALIDARG;
    AcquireSRWLockExclusive(&self->lock);
    backlog_run(self);
    write_fence_value(self, fence, value);
    fence_op(self, BACKLOG_SIGNAL, fence->desktop, value);
    ReleaseSRWLockExclusive(&self->lock);
    return S_OK;
}

// The flush flags pick which console caches to write back first; desktop signals see all
// earlier writes.
static HRESULT WINAPI queue_signal_x(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value, UINT) {
    return queue_signal(self, fence, value);
}

static HRESULT WINAPI queue_wait(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value) {
    if (!fence)
        return E_INVALIDARG;
    u64 comp = fence->desktop->GetCompletedValue();
    if (comp != UINT64_MAX && comp >= value)
        return S_OK;
    AcquireSRWLockExclusive(&self->lock);
    backlog_run(self);
    fence_op(self, BACKLOG_WAIT, fence->desktop, value);
    ReleaseSRWLockExclusive(&self->lock);
    return S_OK;
}

// The sync parameters pick console caches to flush and pipeline points to wait at around the signal;
// a desktop signal comes after all earlier work and sees all its writes.
static HRESULT WINAPI queue_signal_2x(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value,
                                      const void*, const void*) {
    return queue_signal(self, fence, value);
}

// Likewise for the work after a wait: desktop waits hold back all of it.
static HRESULT WINAPI queue_wait_x(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value,
                                   const void*) {
    return queue_wait(self, fence, value);
}

// Markers only label work for graphics debuggers: while work is held back they are left out rather
// than held back too. An event's end goes where its begin went, so the desktop queue's events stay
// balanced when the backlog empties or fills between the two.
static void WINAPI queue_set_marker(ConsoleCommandQueue* self, UINT metadata, const void* data, UINT size) {
    AcquireSRWLockExclusive(&self->lock);
    if (!self->backlog.count)
        self->desktop->SetMarker(metadata, data, size);
    ReleaseSRWLockExclusive(&self->lock);
}

static void WINAPI queue_begin_event(ConsoleCommandQueue* self, UINT metadata, const void* data, UINT size) {
    AcquireSRWLockExclusive(&self->lock);
    bool send = !self->backlog.count;
    if (send)
        self->desktop->BeginEvent(metadata, data, size);
    if (self->event_depth < 64) {
        u64 bit = 1ull << self->event_depth;
        self->events_sent = send ? self->events_sent | bit : self->events_sent & ~bit;
    }
    self->event_depth++;
    ReleaseSRWLockExclusive(&self->lock);
}

static void WINAPI queue_end_event(ConsoleCommandQueue* self) {
    AcquireSRWLockExclusive(&self->lock);
    bool send;
    if (!self->event_depth) {
        send = !self->backlog.count; // an end without a begin: the title's own imbalance, passed on
    } else {
        self->event_depth--;
        send = self->event_depth < 64 ? (self->events_sent >> self->event_depth) & 1 : !self->backlog.count;
    }
    if (send)
        self->desktop->EndEvent();
    ReleaseSRWLockExclusive(&self->lock);
}

// --- presentation ------------------------------------------------------------------------------------

// One plane of a console present: the views' resources (one per view; stereo has two), the part of
// each to show and where it goes on the display (normalized).
struct ConsolePresentPlane {
    FrameToken token;
    u32 resource_count;
    ConsoleResource** resources;
    const D3D12_RECT* source_rects; // optional
    const f32 (*dest_rects)[4];     // optional: left, top, right, bottom
    DXGI_COLOR_SPACE_TYPE color_space;
    u32 scale_filter;
    u32 extended_count;
    const void* extended;
    u32 flags;
};
static_assert(sizeof(ConsolePresentPlane) == 72, "console present plane layout");

// Present intervals are binned to floored whole milliseconds: bins 0..999 hold floor(exact ms), and
// one overflow bin holds intervals of at least 1000 ms. Every printed value is a floor; the overflow
// bin, and any percentile landing in it, is reported as a lower bound.
static const u32 k_present_interval_overflow_ms = 1000;

// The bin holding the nearest-rank `percent` percentile. Bins hold floor(exact ms); the overflow
// bin means >= k_present_interval_overflow_ms.
static u32 present_interval_percentile_bin(const u32* bins, u32 samples, u32 percent) {
    u64 rank = ((u64)samples * percent + 99) / 100;
    u32 cumulative = 0;
    for (u32 ms = 0; ms < k_present_interval_overflow_ms; ms++) {
        cumulative += bins[ms];
        if (cumulative >= rank)
            return ms;
    }
    return k_present_interval_overflow_ms;
}

// Presents per second, the longest interval between two and present-interval p50/p95/p99, logged
// once a second (--frame-stats). Called from the presenting thread only.
static void count_frame() {
    static LARGE_INTEGER frequency, last, second;
    static u32 frames;
    static u64 longest;
    static u32 interval_bins[k_present_interval_overflow_ms + 1];
    static u32 interval_samples;
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    if (!frequency.QuadPart) {
        QueryPerformanceFrequency(&frequency);
        second = now;
    } else {
        u64 interval = (u64)(now.QuadPart - last.QuadPart);
        if (interval > longest)
            longest = interval;
        u64 ms = interval * 1000 / (u64)frequency.QuadPart;
        interval_bins[ms < k_present_interval_overflow_ms ? (u32)ms : k_present_interval_overflow_ms]++;
        interval_samples++;
    }
    last = now;
    frames++;
    if (now.QuadPart - second.QuadPart >= frequency.QuadPart) {
        // Each log follows at least one present since the second was set, so a sample exists.
        u32 p50 = present_interval_percentile_bin(interval_bins, interval_samples, 50);
        u32 p95 = present_interval_percentile_bin(interval_bins, interval_samples, 95);
        u32 p99 = present_interval_percentile_bin(interval_bins, interval_samples, 99);
        LOG_I("present",
              "%u presents/s, longest interval %.1f ms, present interval p50 %s%u ms p95 %s%u ms p99 %s%u ms",
              frames, (double)longest * 1000.0 / (double)frequency.QuadPart,
              p50 >= k_present_interval_overflow_ms ? ">=" : "", p50,
              p95 >= k_present_interval_overflow_ms ? ">=" : "", p95,
              p99 >= k_present_interval_overflow_ms ? ">=" : "", p99);
        frames = 0;
        longest = 0;
        memset(interval_bins, 0, sizeof(interval_bins));
        interval_samples = 0;
        second = now;
    }
}

static HRESULT WINAPI queue_present_x(ConsoleCommandQueue* self, UINT plane_count,
                                      const ConsolePresentPlane* planes, const void* parameters) {
    cpu_steer_render_thread();
    (void)parameters; // immediate flips, tearing and VRR preferences
    prof_frame_presented();
    if (gpu_options().frame_stats)
        count_frame();
    frame_dump_present();
    if (plane_count > PRESENT_MAX_PLANES || (plane_count && !planes))
        return E_INVALIDARG;
    PresentPlane out[PRESENT_MAX_PLANES] = {};
    for (UINT i = 0; i < plane_count; i++) {
        const ConsolePresentPlane& in = planes[i];
        if (!in.resource_count || !in.resources || !in.resources[0])
            continue;
        out[i].hdr = in.color_space == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        if (!out[i].hdr && in.color_space != DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709)
            LOG_W_ONCE("present", "plane color space %d is shown as SDR", in.color_space);
        u64 offset;
        out[i].texture = console_resource_desktop(in.resources[0], &offset, GPU_READ);
        if (in.source_rects)
            out[i].source = in.source_rects[0];
        static const f32 k_full[4] = {0.0f, 0.0f, 1.0f, 1.0f};
        const f32* dest = in.dest_rects ? in.dest_rects[0] : k_full;
        for (u32 c = 0; c < 4; c++)
            out[i].dest[c] = dest[c];
    }
    AcquireSRWLockExclusive(&self->lock);
    backlog_run(self);
    BacklogOp* op = self->backlog.count ? hold_back(self) : nullptr;
    if (op) { // after the held-back work
        op->kind = BACKLOG_PRESENT;
        op->number = gpu_queue_reserve(self->slot); // numbered in order with the held-back work
        op->count = plane_count;
        op->token = plane_count ? planes[0].token : 0;
        for (UINT i = 0; i < plane_count; i++) {
            op->planes[i] = out[i];
            if (out[i].texture)
                out[i].texture->AddRef();
        }
    } else {
        u64 pt0 = prof_enabled() ? prof_now_qpc() : 0;
        u64 done = presenter_present(self->desktop, self->slot, 0, out, plane_count);
        if (pt0)
            prof_record(PROF_PRESENT, prof_qpc_to_us(prof_now_qpc() - pt0), 0, "present", "PresentX");
        if (plane_count)
            frame_on_present(planes[0].token, done);
    }
    ReleaseSRWLockExclusive(&self->lock);
    return S_OK;
}

// Work is submitted as it arrives, so there is nothing to kick off.
static void WINAPI queue_kickoff_x(ConsoleCommandQueue*) {}

// Titles suspend their queues while the console suspends them; desktop processes keep running, and the
// queue simply has no work meanwhile.
static HRESULT WINAPI queue_suspend_x(ConsoleCommandQueue*, UINT) {
    return S_OK;
}

static HRESULT WINAPI queue_resume_x(ConsoleCommandQueue*) {
    return S_OK;
}

// Titles managing GPU page mappings themselves flush the GPU's address translation caches; desktop
// tile mappings take effect in queue order without that.
static void WINAPI queue_invalidate_graphics_tlb_x(ConsoleCommandQueue*) {}

// The display hardware's HDR tone mapping table. HDR planes are presented as they are, and Windows maps
// them to the display.
static HRESULT WINAPI queue_set_hdr_tone_mapper_x(ConsoleCommandQueue*, void* tone_mapper) {
    if (tone_mapper)
        LOG_W_ONCE("present", "SetHDRToneMapperX: the tone mapper is ignored");
    return S_OK;
}

// Markers for the console's own capture tools; desktop debuggers see the PIX events.
static void WINAPI queue_insert_gpu_marker(ConsoleCommandQueue*, UINT8, const void*, UINT) {}
static void WINAPI queue_insert_timing_marker(ConsoleCommandQueue*, UINT8) {}

// Captures the console's GPU capture tool takes on the title's request: desktop captures are taken with
// desktop tools (RenderDoc, PIX on Windows) instead.
static HRESULT WINAPI queue_pix_capture(ConsoleCommandQueue*, UINT, LPCWSTR) {
    LOG_W_ONCE("d3d12", "GPU captures requested by the title aren't supported; use a desktop capture tool");
    return E_NOTIMPL;
}

static HRESULT WINAPI queue_pix_end_capture(ConsoleCommandQueue*) {
    return E_NOTIMPL;
}

static HRESULT WINAPI queue_enable_live_debugging_x(ConsoleCommandQueue*, void*) {
    return S_OK;
}

// Tile mappings of reserved resources: titles can't create reserved resources here (CreateReservedResource
// fails), so there is nothing to map. Console titles map memory with page mappings (CopyPageMappingsX).
static void WINAPI queue_update_tile_mappings(ConsoleCommandQueue*, void*, UINT, const void*, const void*,
                                              void*, UINT, const void*, const void*, const void*, UINT) {
    LOG_W_ONCE("d3d12", "UpdateTileMappings: reserved resources aren't supported; ignored");
}

static void WINAPI queue_copy_tile_mappings(ConsoleCommandQueue*, void*, const void*, void*, const void*,
                                            const void*, UINT) {
    LOG_W_ONCE("d3d12", "CopyTileMappings: reserved resources aren't supported; ignored");
}

static HRESULT WINAPI queue_get_timestamp_frequency(ConsoleCommandQueue* self, UINT64* frequency) {
    return self->desktop->GetTimestampFrequency(frequency);
}

static HRESULT WINAPI queue_get_clock_calibration(ConsoleCommandQueue* self, UINT64* gpu, UINT64* cpu) {
    return self->desktop->GetClockCalibration(gpu, cpu);
}

static void WINAPI queue_get_desc(ConsoleCommandQueue* self, D3D12_COMMAND_QUEUE_DESC* desc) {
    *desc = self->desktop->GetDesc();
}

static const ConsoleEntry k_queue_impl[] = {
    CONSOLE_ENTRY(8, queue_update_tile_mappings),
    CONSOLE_ENTRY(9, queue_copy_tile_mappings),
    CONSOLE_ENTRY(10, queue_execute_command_lists),
    CONSOLE_ENTRY(14, queue_insert_gpu_marker),
    CONSOLE_ENTRY(15, queue_insert_timing_marker),
    CONSOLE_ENTRY(20, queue_pix_capture),
    CONSOLE_ENTRY(21, queue_pix_capture),
    CONSOLE_ENTRY(22, queue_pix_end_capture),
    CONSOLE_ENTRY(23, queue_suspend_x),
    CONSOLE_ENTRY(24, queue_resume_x),
    CONSOLE_ENTRY(26, queue_invalidate_graphics_tlb_x),
    CONSOLE_ENTRY(33, queue_set_hdr_tone_mapper_x),
    CONSOLE_ENTRY(34, queue_signal_2x),
    CONSOLE_ENTRY(36, queue_enable_live_debugging_x),
    CONSOLE_ENTRY(37, queue_wait_x),
    CONSOLE_ENTRY(11, queue_set_marker),
    CONSOLE_ENTRY(12, queue_begin_event),
    CONSOLE_ENTRY(13, queue_end_event),
    CONSOLE_ENTRY(16, queue_signal),
    CONSOLE_ENTRY(17, queue_wait),
    CONSOLE_ENTRY(25, queue_signal_x),
    CONSOLE_ENTRY(27, queue_kickoff_x),
    CONSOLE_ENTRY(18, queue_get_timestamp_frequency),
    CONSOLE_ENTRY(19, queue_get_clock_calibration),
    CONSOLE_ENTRY(28, queue_get_desc),
    CONSOLE_ENTRY(29, queue_copy_page_mappings_x),
    CONSOLE_ENTRY(30, queue_clear_page_mappings_x),
    CONSOLE_ENTRY(31, queue_copy_page_mappings_batch_x),
    CONSOLE_ENTRY(32, queue_present_x),
    CONSOLE_ENTRY(35, queue_execute_command_lists_2x),
};

void console_command_queue_init() {
    g_queue_table =
        console_build_table("ID3D12CommandQueue", k_command_queue_entries,
                            ARRAY_COUNT(k_command_queue_entries), k_queue_impl, ARRAY_COUNT(k_queue_impl));
}

HRESULT console_create_command_queue(ConsoleDevice* device, const D3D12_COMMAND_QUEUE_DESC* desc, REFIID iid,
                                     void** out) {
    if (!desc)
        return E_INVALIDARG;

    // Console-only queue flags have no desktop meaning.
    D3D12_COMMAND_QUEUE_DESC d = *desc;
    d.Flags &= D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
    ID3D12CommandQueue* desktop = nullptr;
    // Under Streamline the title's queues come from its device proxy (manual hooking: it sees the queues
    // the swap chain presents from).
    ID3D12Device* create_device = streamline_active() ? streamline_proxy_device() : device->desktop;
    HRESULT hr = create_device->CreateCommandQueue(&d, IID_PPV_ARGS(&desktop));
    LOG_I("d3d12", "CreateCommandQueue(type %d, priority %d, flags 0x%x) -> 0x%08lx", desc->Type,
          desc->Priority, desc->Flags, (unsigned long)hr);
    if (FAILED(hr))
        return hr;

    ConsoleCommandQueue* queue = (ConsoleCommandQueue*)console_alloc(sizeof(ConsoleCommandQueue),
                                                                     &k_queue_class, g_queue_table, desktop);
    queue->type = desc->Type;
    queue->desktop = desktop;
    queue->slot = gpu_queue_register(desktop);
    queue->generation = gpu_queue_generation(queue->slot);
    // Title work may use any reserved texture (uploads too, from lists of the queue's own): it runs after
    // the tile mapping changes made before it, wherever they were made.
    gpu_queue_follow_tiles(queue->slot);
    if (queue->slot != GPU_NO_QUEUE) {
        AcquireSRWLockExclusive(&g_slot_queues_lock);
        g_slot_queues[queue->slot] = queue;
        ReleaseSRWLockExclusive(&g_slot_queues_lock);
    }
    queue->writers.type = queue->uploaders.type = queue->deferred_lists.type = desc->Type;
    queue->writers.name = "fence value writes";
    queue->uploaders.name = "texture uploads";
    queue->deferred_lists.name = "deferred dispatches";
    return console_return(queue, iid, out);
}
