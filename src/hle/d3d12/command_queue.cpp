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
#include "hle/d3d12/submit_group.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/d3d12_tables.h"
#include "hle/d3d12/device.h"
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
    GpuListPool* pool = d->bindings ? &self->binding_lists : &self->deferred_lists;
    u64 completed = gpu_queue_completed(self->slot);
    if (completed == ~0ull) // removed device, not completion of staged lists
        return nullptr;
    ID3D12GraphicsCommandList8* list = gpu_list_pool_begin(pool, completed, entry);
    if (!list)
        return nullptr;
    bool recorded = deferred_dispatch_record(d, list);
    HRESULT hr = list->Close();
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("d3d12", "cannot record a deferred dispatch (0x%08lx); it is lost", (unsigned long)hr);
        gpu_list_pool_discard(pool, *entry);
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
    bool pending = texture_sync_pending();
    u64 tu0 = (prof_enabled() && (pending || number)) ? prof_now_qpc() : 0;
    TextureUploadSources sources;
    sources.count = 0;
    u32 entry = 0;
    ID3D12GraphicsCommandList8* list = nullptr;
    bool recorded = false;
    if (pending)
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
// its own queue then). When supplied, `*all_drained_out` is true only if all pending uploads were
// completely drained (not waiting for device writes and not skipped due to `try_only` lock contention).
// A caller that just polled can skip the initial probe, never the recheck under the lock.
static bool run_uploads_on_tile_queue(bool try_only = false, bool* all_drained_out = nullptr,
                                      bool pending = false, u32* retry_out = nullptr) {
    if (retry_out)
        *retry_out = 0;
    if (all_drained_out)
        *all_drained_out = false;
    ID3D12CommandQueue* queue = gpu_tile_queue();
    u32 slot = gpu_tile_queue_slot();
    if (!queue || slot == GPU_NO_QUEUE)
        return false;
    if (!pending && !texture_sync_pending()) {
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
        if (all_drained_out)
            *all_drained_out = true;
        if (tu0)
            prof_record(PROF_TEXTURE_UPLOAD, prof_qpc_to_us(prof_now_qpc() - tu0), 0, "d3d12",
                        "TextureUpload");
        return true;
    }
    g_uploads.lists.type = queue->GetDesc().Type;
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
        u32 retry = texture_sync_submit(queue, slot, &number, &g_uploads.lists, &sources, &g_uploads.scratch,
                                        &g_uploads.staging, &all_drained, &more);
        if (retry_out)
            *retry_out = retry;
        if (number) {
            gpu_ring_submitted(&g_uploads.scratch, number);
            gpu_ring_submitted(&g_uploads.staging, number);
        }
        if (sources.count)
            gpu_retire_upload_sources(sources.resources, sources.count, number);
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
static void follow_fills(ConsoleCommandQueue* self) {
    if (console_descriptor_fills_waiting() && texture_sync_pending())
        run_uploads_on_tile_queue(false, nullptr, true);
    // Hand off the heap and record references even in a copy-only stream.
    // Only queues that can consume shader-visible views need the publication fence.
    console_descriptor_follow_fills(self->type == D3D12_COMMAND_LIST_TYPE_COPY ? nullptr : self->desktop);
}

// Publishes target tiles, page tables, and pending texture fills before non-internal lists run.
// Inside one queue_execute_command_lists() call (after hoisted descriptor mirroring) or one
// backlog_run() drain, the first gpu_page_tables_submit() already polled device writes and published
// prior CPU writes (and any mid-call CPU-to-GPU fence release flushes via gpu_page_tables_release()).
// Later flushes use gpu_page_tables_submit_pending(): pages a CPU fault gave back via on_taken()
// (g_pt.work) or other direct page-table work still flush immediately, while concurrent watch-end
// reports stay on the shared-lock fast path and only wait on the last page-table submission. The first
// one is skipped too when a full flush begun after the work's ExecuteCommandLists call (`pt_epoch`, see
// gpu_page_tables_covers) was submitted already: the writes it needs went up with that flush, and the
// pending flush (GpuPtWriter) waits for it. Queue lock held.
static void submit_tiles_and_pt(ConsoleCommandQueue* self, bool* pt_synced, u64 pt_epoch) {
    ID3D12CommandQueue* desktop = self->desktop;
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
        // Covered work leaves the drain unsynced: what covers it need not cover the drain's later work.
        if (!gpu_page_tables_covers(pt_epoch)) {
            gpu_page_tables_submit(desktop);
            if (pt_synced)
                *pt_synced = true;
        }
    }
    follow_fills(self);
}

// A copy queue's fence list only writes the coherent fence. Other queues also
// flush eager pages, so keep them in the conservative class.
static GpuListAccess list_access(const ConsoleCommandQueue* self, bool internal) {
    return internal && self->type == D3D12_COMMAND_LIST_TYPE_COPY ? GpuListAccess::Independent
                                                                 : GpuListAccess::Title;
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
    // The newest epoch of the calls that held the lists: a flush begun after the newest call began after
    // all of them. 0 (a list held outside a call) stays 0: never covered.
    u64 pt_epoch = 0;
    bool pt_epoch_known = true;
    for (u32 i = 0; i < op_count; i++) {
        const BacklogOp& op = *ops[i];
        if (backlog_uses_title_resources(op)) {
            any_non_internal = true;
            if (!op.pt_epoch)
                pt_epoch_known = false;
            else if (op.pt_epoch > pt_epoch)
                pt_epoch = op.pt_epoch;
        }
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
    } else if (any_non_internal && texture_sync_wake_urgent_count()) {
        drain_wake_uploads([&] { run_uploads_on_tile_queue(false); });
    }
    u64 final_number = ops[op_count - 1]->number;
    if (any_non_internal)
        submit_tiles_and_pt(self, &ctx->pt_synced, pt_epoch_known ? pt_epoch : 0);
    {
        // Execute and signal only (retire/report below are outside). Internal fence-value lists write
        // through a window, not the page tables, so they take no admission.
        GpuPtWriter writer(any_non_internal ? self->desktop : nullptr);
        gpu_queue_execute_reserved(self->desktop, self->slot, final_number, total_lists, merged,
                                   list_access(self, !any_non_internal));
    }
    if (total_lists)
        gpu_retire_batch(to_retire, total_lists);
}

// The presenter draws only the front frame. If another queue registered the next frame with the
// pacer first, the pacer would wait for a draw that needs the front frame to flip. Publish both
// queues' entries in the same order, including presents drained from a backlog.
static void present_frame(ConsoleCommandQueue* self, u64 number, const PresentPlane* planes, u32 count,
                          FrameToken token) {
    static SRWLOCK order = SRWLOCK_INIT;
    AcquireSRWLockExclusive(&order);
    u64 pt0 = !number && prof_enabled() ? prof_now_qpc() : 0;
    u64 done = presenter_present(self->desktop, self->slot, number, planes, count);
    if (pt0)
        prof_record(PROF_PRESENT, prof_qpc_to_us(prof_now_qpc() - pt0), 0, "present", "PresentX");
    if (count)
        frame_on_present(token, done);
    ReleaseSRWLockExclusive(&order);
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
    } else if ((op.kind == BACKLOG_DEFERRED || op.kind == BACKLOG_PRESENT) &&
               texture_sync_wake_urgent_count()) {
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
        present_frame(self, op.number, op.planes, op.count, op.token);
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
            submit_tiles_and_pt(self, &ctx->pt_synced, op.pt_epoch);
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

// Only pre-drain for the ready head. Looking ahead to a later consumer can strand a signal
// needed by another queue behind unrelated streaming work. Recheck under the queue lock:
// another drain can replace the head while the speculative upload runs.
static bool backlog_needs_uploads_shared(ConsoleCommandQueue* self) {
    if (self->type == D3D12_COMMAND_LIST_TYPE_COPY || *(volatile u32*)&self->backlog.count == 0)
        return false;
    AcquireSRWLockShared(&self->lock);
    const BacklogOp* head = backlog_front(&self->backlog);
    bool need = head && op_ready(*head, self) && backlog_op_needs_uploads(self, *head);
    ReleaseSRWLockShared(&self->lock);
    return need;
}

// The run the first held-back op waits for finished (or an older one the event followed).
static void CALLBACK backlog_wakeup(void* context, BOOLEAN) {
    ConsoleCommandQueue* self = (ConsoleCommandQueue*)context;
    int own_priority = cpu_begin_work_for(self->submit_priority);
    if (backlog_needs_uploads_shared(self) && texture_sync_pending())
        run_uploads_on_tile_queue(true, nullptr, true);
    AcquireSRWLockExclusive(&self->lock);
    disarm_if_fired(self->backlog);
    backlog_run(self);
    ReleaseSRWLockExclusive(&self->lock);
    cpu_end_work_for(own_priority);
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
            submit_tiles_and_pt(self, pt_synced, self->pt_epoch);
        GpuPtWriter writer(count && !internal ? self->desktop : nullptr);
        return gpu_queue_execute(self->desktop, self->slot, count, lists, list_access(self, internal));
    }
    if (pt_synced)
        *pt_synced = false;
    BacklogOp* op = hold_back(self);
    if (!op) {
        if (!ready)
            gpu_queue_wait(after_slot, after);
        if (count && !internal)
            submit_tiles_and_pt(self, pt_synced, self->pt_epoch);
        GpuPtWriter writer(count && !internal ? self->desktop : nullptr);
        return gpu_queue_execute(self->desktop, self->slot, count, lists, list_access(self, internal));
    }
    op->kind = BACKLOG_EXECUTE;
    op->internal = internal;
    op->count = count;
    op->after_slot = ready ? GPU_NO_QUEUE : after_slot;
    op->after_generation = after_generation;
    op->after = after;
    op->upload_gen = upload_gen;
    op->pt_epoch = self->pt_epoch;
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
    gpu_list_pool_release(&queue->binding_lists);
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
    if (!texture_sync_pending())
        return;
    // Not held back with the queue's work: the tile queue waits for none of it.
    if (run_uploads_on_tile_queue(false, nullptr, true))
        return;
    if (self->type == D3D12_COMMAND_LIST_TYPE_COPY)
        return; // its lists can't detile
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

// Page mappings change for the work after them: held calls run first, with the mappings they were made with.
static HRESULT WINAPI queue_copy_page_mappings_x(ConsoleCommandQueue*, D3D12_GPU_VIRTUAL_ADDRESS destination,
                                                 UINT range_count, const ConsolePageRange* ranges,
                                                 D3D12_GPU_VIRTUAL_ADDRESS pool, UINT pool_pages,
                                                 UINT flags) {
    ConsolePageBatch batch = {destination, range_count, ranges};
    submit_group_finish();
    return console_copy_page_mappings(1, &batch, pool, pool_pages, flags);
}

static HRESULT WINAPI queue_clear_page_mappings_x(ConsoleCommandQueue*, D3D12_GPU_VIRTUAL_ADDRESS destination,
                                                  UINT page_count, UINT flags) {
    ConsolePageRange r = {PAGE_RANGE_NULL, 0, page_count};
    ConsolePageBatch batch = {destination, 1, &r};
    submit_group_finish();
    return console_copy_page_mappings(1, &batch, 0, 0, flags);
}

static HRESULT WINAPI queue_copy_page_mappings_batch_x(ConsoleCommandQueue*, UINT batch_count,
                                                       const ConsolePageBatch* batches,
                                                       D3D12_GPU_VIRTUAL_ADDRESS pool, UINT pool_pages,
                                                       UINT flags) {
    if (!batches && batch_count)
        return E_INVALIDARG;
    submit_group_finish();
    return console_copy_page_mappings(batch_count, batches, pool, pool_pages, flags);
}

// Lists submitted per desktop call; longer submissions are split, which keeps their order.
#define SUBMIT_BATCH BACKLOG_LISTS

// The lists of the next desktop submission, and the run they wait for (after_slot GPU_NO_QUEUE: none).
struct SubmitBatch {
    ID3D12CommandList* lists[SUBMIT_BATCH];
    ListRecording* owners[SUBMIT_BATCH];
    u32 binding_entries[SUBMIT_BATCH];
    u32 binding_count;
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
    if (b->binding_count) {
        gpu_list_pool_commit_batch(&self->binding_lists, b->binding_entries, b->binding_count, number);
        b->binding_count = 0;
    }
    // Replay waits for the last batch containing this recording, not unrelated lists after
    // a queue wait. A reserved batch counts too: its fence cannot pass until it is handed.
    for (u32 i = 0; i < b->count; i++) {
        ListRecording* owner = b->owners[i];
        owner->submitted_slot = self->slot;
        owner->submitted_generation = self->generation;
        owner->submitted_number = number;
    }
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
        op->pt_epoch = self->pt_epoch;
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

// What was brought up to date for a group of submissions at once (prepare_group).
struct GroupPreparation {
    u64 pt_epoch;         // the page tables' coverage epoch before it: the first flush covers the whole group
    u64 upload_gen;       // texture_sync_release_gen() before the uploads
    bool tables_mirrored; // the lists' descriptor tables
    bool uploads_done;    // on the tile queue (else each submission takes them itself)
    bool uploads_drained; // all there were
};

// Each console list runs its parts in order, with the fence signals and waits between them. A console
// list can be submitted again while it still runs; desktop lists can't, so that run is held back until
// the one before finished (the same list twice in one call is the same case).
static void execute_lists(ConsoleCommandQueue* self, UINT count, ListRecording* const* lists, int priority,
                          const GroupPreparation& group) {
    u64 exec_t0 = prof_enabled() ? prof_now_qpc() : 0;
    AcquireSRWLockExclusive(&self->lock);
    if (exec_t0)
        prof_record(PROF_QUEUE_LOCK, prof_qpc_to_us(prof_now_qpc() - exec_t0), 0, "d3d12", "QueueLock");
    self->pt_epoch = group.pt_epoch;
    if (priority != THREAD_PRIORITY_ERROR_RETURN)
        self->submit_priority = priority;
    bool uploads_drained = group.uploads_done && group.uploads_drained;
    backlog_run(self, uploads_drained); // what can go now goes first
    if (!group.uploads_done)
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
    b.binding_count = 0;
    b.after_slot = GPU_NO_QUEUE;
    b.upload_gen = uploads_drained ? group.upload_gen : 0;
    bool pt_synced = false;
    u64 last = 0; // the call's last submission
    for (UINT i = 0; i < count; i++) {
        ListRecording* list = lists[i];
        if (!list)
            continue;
        target_tiles_follow(list);
        // A repeated recording still in the open batch needs its own completion point.
        for (u32 k = 0; k < b.count; k++) {
            if (b.owners[k] == list) {
                last = flush(self, &b, last, &pt_synced);
                break;
            }
        }
        if (list->submitted_slot != GPU_NO_QUEUE &&
            !gpu_queue_reached(list->submitted_slot, list->submitted_generation, list->submitted_number)) {
            last = flush(self, &b, last, &pt_synced); // the lists before don't wait for it
            b.after_slot = list->submitted_slot;
            b.after_generation = list->submitted_generation;
            b.after = list->submitted_number;
        }
        if (!group.tables_mirrored && list->table_count) {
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
            const ListRecording::BuiltStructure& bs = list->built_structures[s];
            if (bs.top ? bs.location && rt_structure_top_submitted(bs.address, bs.nodes)
                       : rt_structure_publish_bottom(bs.address, bs.location, bs.nodes))
                pt_synced = false;
        }
        for (u32 s = 0; s < list->segment_count; s++) {
            const ListSegment& seg = list->segments[s];
            if (b.count == SUBMIT_BATCH)
                last = flush(self, &b, last, &pt_synced);
            // A part that didn't close would remove the device (logged at Close).
            if (seg.closed && !seg.empty) {
                b.owners[b.count] = list;
                b.lists[b.count++] = seg.list;
            }
            if (s + 1 == list->segment_count)
                break;
            // Both variants are ready. Resolve the volatile snapshot at submission, after
            // table mirroring, and append the selected work in the guest's original order.
            // Unlike a compiler wait this is not a synchronization point or a queue signal.
            if (seg.sync == LIST_SYNC_DEFERRED && seg.deferred->bindings) {
                if (b.count == SUBMIT_BATCH)
                    last = flush(self, &b, last, &pt_synced);
                u32 entry;
                if (ID3D12CommandList* dispatch = record_deferred(self, seg.deferred, &entry)) {
                    gpu_list_pool_stage(&self->binding_lists, entry);
                    b.binding_entries[b.binding_count++] = entry;
                    b.owners[b.count] = list;
                    b.lists[b.count++] = dispatch;
                }
                continue;
            }
            if (seg.sync == LIST_SYNC_WAIT) {
                u64 comp = seg.fence->GetCompletedValue();
                if (comp != UINT64_MAX && comp >= seg.value) {
                    // A storage fence can become satisfied after preparation skipped
                    // its still-being-written textures. No backlog replay or descriptor
                    // fill necessarily follows for a bindless read.
                    if (group.uploads_done && !group.uploads_drained)
                        upload_textures(self);
                    continue; // wait is already satisfied; keep coalescing SubmitBatch
                }
            }
            if (list->segments[s + 1].signal_only)
                continue; // signaled together with the next
            last = flush(self, &b, last, &pt_synced);
            u64 qs0 = exec_t0 ? prof_now_qpc() : 0;
            switch (seg.sync) {
            case LIST_SYNC_SIGNAL: {
                u32 first = s;
                while (list->segments[first].signal_only)
                    first--;
                for (; first <= s; first++)
                    fence_op(self, BACKLOG_SIGNAL, list->segments[first].fence, list->segments[first].value);
                break;
            }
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
                ListRecording::BuiltStructure& bs = lists[i]->built_structures[s];
                gpu_directory_release_structure_view(bs.old_view);
                bs.old_view = 0; // a list run again changes the entries to what they are already
            }
            // Reset/parking still covers the full call, including deferred work.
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
    self->pt_epoch = 0; // other entry points flush in full
    ReleaseSRWLockExclusive(&self->lock);
    // Structures the lists — or a mapping change since — dropped: after the work given now. Every
    // submission, built structures or not, so drops retire during trace-only stretches too instead of
    // stalling until the next build; a no-op atomic read when nothing is waiting.
    rt_structures_submitted();
    if (gpu_options().serialize)
        gpu_queue_wait(self->slot, submission); // diagnostics: the GPU runs one submission at a time
}

// Brings up to date what the group's lists read, once for all of them.
static GroupPreparation prepare_group(const QueueCall* calls, u32 count) {
    GroupPreparation group = {};
    for (u32 i = 0; i < count; i++) {
        for (u32 k = 0; calls[i].kind == QUEUE_CALL_EXECUTE && k < calls[i].count; k++)
            if (calls[i].lists[k])
                console_mirror_ahead_finish(calls[i].lists[k]);
    }
    // First: the CPU writes and translations the group's work needs were made before its calls.
    group.pt_epoch = gpu_page_tables_epoch();
    console_memory_relief(); // even a group with no texture uploads can change residency demand
    // Opportunistic frame-read heap packing requested under memory pressure:
    // tries the page-table locks, never waits, and does nothing when nothing is requested. Called here
    // with no lock held, before any of this submission's own locks.
    gpu_page_tables_pack();
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    console_descriptor_tick(); // views no table used for a while go (no lock held: it releases textures)
    if (t0)
        prof_record(PROF_DESC_TICK, prof_qpc_to_us(prof_now_qpc() - t0), 0, "d3d12", "DescTick");
    bool reads_descriptors = false; // copy queues' lists don't
    for (u32 i = 0; i < count; i++)
        reads_descriptors |=
            calls[i].kind == QUEUE_CALL_EXECUTE && calls[i].queue->type != D3D12_COMMAND_LIST_TYPE_COPY;
    if (reads_descriptors) {
        t0 = prof_enabled() ? prof_now_qpc() : 0;
        console_descriptor_sync_written();
        if (t0)
            prof_record(PROF_DESC_SYNC_WRITTEN, prof_qpc_to_us(prof_now_qpc() - t0), 0, "d3d12",
                        "DescSyncWritten");
        if (gpu_tile_queue()) {
            // Before the uploads: showing a table may wake textures, which go up with the others.
            for (u32 i = 0; i < count; i++) {
                for (u32 k = 0; calls[i].kind == QUEUE_CALL_EXECUTE && k < calls[i].count; k++) {
                    const ListRecording* list = calls[i].lists[k];
                    if (!list || !list->table_count)
                        continue;
                    t0 = prof_enabled() ? prof_now_qpc() : 0;
                    console_descriptor_mirror_tables(list->tables, list->table_count);
                    if (t0)
                        prof_record(PROF_DESC_MIRROR, prof_qpc_to_us(prof_now_qpc() - t0), list->table_count,
                                    "d3d12", "DescMirror");
                }
            }
            group.tables_mirrored = true;
        }
    }
    // Copy queues too: a load left waiting would run after their copies into its texture, and undo them.
    group.upload_gen = texture_sync_release_gen();
    // The tile-queue drain already submits every budget-limited list, including
    // bindless sources. Retry a failed recording or newly finished device writes
    // only while the remainder shrinks, not unchanged writes or compaction.
    u32 retry;
    group.uploads_done = run_uploads_on_tile_queue(false, &group.uploads_drained, false, &retry);
    while (retry) {
        u32 prev = retry;
        run_uploads_on_tile_queue(false, &group.uploads_drained, false, &retry);
        if (retry >= prev)
            break;
    }
    return group;
}

void WINAPI queue_execute_command_lists(ConsoleCommandQueue* self, UINT count,
                                        ConsoleCommandList* const* lists) {
    cpu_steer_render_thread();
    QueueCall call = {};
    call.kind = QUEUE_CALL_EXECUTE;
    call.priority = GetThreadPriority(GetCurrentThread());
    call.queue = self;
    UINT at = 0;
    do { // (a call without lists still counts as a submission)
        call.count = count - at < QUEUE_CALL_LISTS ? count - at : QUEUE_CALL_LISTS;
        for (u32 i = 0; i < call.count; i++) {
            call.lists[i] = lists[at + i] ? lists[at + i]->work : nullptr;
            if (call.lists[i])
                InterlockedIncrement(&call.lists[i]->refs);
        }
        console_try_add_ref(self);
        submit_group_hold(call);
        at += call.count;
    } while (at < count);
    if (gpu_options().serialize)
        submit_group_finish(); // diagnostics: the GPU runs one submission at a time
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

// Runs the calls of a group in the order they were made (see submit_group.h) and drops their references.
static void run_group(QueueCall* calls, u32 count) {
    cpu_steer_render_thread();
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    GroupPreparation group = {};
    bool prepared = false;
    u32 lists = 0;
    for (u32 i = 0; i < count; i++) {
        QueueCall& call = calls[i];
        ConsoleCommandQueue* q = call.queue;
        if (call.kind == QUEUE_CALL_EXECUTE) {
            if (!prepared)
                group = prepare_group(calls, count);
            prepared = true;
            execute_lists(q, call.count, call.lists, call.priority, group);
            lists += call.count;
            for (u32 k = 0; k < call.count; k++) {
                if (call.lists[k])
                    list_recording_release(call.lists[k]);
            }
        } else {
            AcquireSRWLockExclusive(&q->lock);
            backlog_run(q);
            if (call.kind == QUEUE_CALL_SIGNAL)
                write_fence_value(q, call.fence, call.value);
            fence_op(q, call.kind == QUEUE_CALL_SIGNAL ? BACKLOG_SIGNAL : BACKLOG_WAIT, call.fence->desktop,
                     call.value);
            ReleaseSRWLockExclusive(&q->lock);
            console_release(call.fence);
        }
        console_release(q);
    }
    if (t0)
        prof_record(PROF_EXECUTE_LISTS, prof_qpc_to_us(prof_now_qpc() - t0), lists, "d3d12",
                    "ExecuteCommandLists");
}

static void hold_fence_call(ConsoleCommandQueue* self, QueueCallKind kind, ConsoleFence* fence, u64 value) {
    QueueCall call = {};
    call.kind = kind;
    call.queue = self;
    call.fence = fence;
    call.value = value;
    console_try_add_ref(self);
    console_try_add_ref(fence);
    submit_group_hold(call);
}

HRESULT WINAPI queue_signal(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value) {
    if (!fence)
        return E_INVALIDARG;
    hold_fence_call(self, QUEUE_CALL_SIGNAL, fence, value);
    return S_OK;
}

// The flush flags pick which console caches to write back first; desktop signals see all
// earlier writes.
static HRESULT WINAPI queue_signal_x(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value, UINT) {
    return queue_signal(self, fence, value);
}

HRESULT WINAPI queue_wait(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value) {
    if (!fence)
        return E_INVALIDARG;
    u64 comp = fence->desktop->GetCompletedValue();
    if (comp != UINT64_MAX && comp >= value)
        return S_OK;
    hold_fence_call(self, QUEUE_CALL_WAIT, fence, value);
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
    submit_group_finish(); // it goes after the work before it
    AcquireSRWLockExclusive(&self->lock);
    if (!self->backlog.count)
        self->desktop->SetMarker(metadata, data, size);
    ReleaseSRWLockExclusive(&self->lock);
}

static void WINAPI queue_begin_event(ConsoleCommandQueue* self, UINT metadata, const void* data, UINT size) {
    submit_group_finish(); // it goes after the work before it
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
    submit_group_finish(); // it goes after the work before it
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

HRESULT WINAPI queue_present_x(ConsoleCommandQueue* self, UINT plane_count, const ConsolePresentPlane* planes,
                               const void* parameters) {
    cpu_steer_render_thread();
    submit_group_finish(); // the frame's work goes first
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
        // Classify the materialized backing, not the view. Keep the decision with the retained
        // desktop texture through backlog and presentation; the console wrapper may die meanwhile.
        const ConsoleResource* backing = console_resource_backing(in.resources[0]);
        out[i].independent = backing->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
                             !texture_sync_tracks(backing->desc) && !backing->target;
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
        present_frame(self, 0, out, plane_count, plane_count ? planes[0].token : 0);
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

// The device title queues are made on: under Streamline its device proxy (manual hooking: it sees the queues
// the swap chain presents from).
static ID3D12Device* title_queue_device() {
    return streamline_active() ? streamline_proxy_device() : gpu_device();
}

// The title's first graphics queue, made before any queue of our own and handed out when the title asks for
// it. NVIDIA's driver gives every graphics queue a GPU context, and compute queues, whoever makes them, share
// the first one's. The GPU switches contexts at ~90 us each way and runs one at a time: with a graphics queue
// of ours first, the title's compute queues ran in that queue's context and never beside its graphics.
static ID3D12CommandQueue* volatile g_first_graphics_queue = nullptr;

static void make_first_graphics_queue() {
    D3D12_COMMAND_QUEUE_DESC desc = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    ID3D12CommandQueue* queue = nullptr;
    HRESULT hr = title_queue_device()->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue));
    if (FAILED(hr)) {
        LOG_W("d3d12", "cannot make the title's graphics queue ahead (0x%08lx): it is made when asked for",
              (unsigned long)hr);
        return;
    }
    g_first_graphics_queue = queue;
}

// The queue made ahead if `desc` describes it and nobody took it yet, else nullptr.
static ID3D12CommandQueue* take_first_graphics_queue(const D3D12_COMMAND_QUEUE_DESC& desc) {
    if (desc.Type != D3D12_COMMAND_LIST_TYPE_DIRECT || desc.Priority || desc.Flags || desc.NodeMask > 1)
        return nullptr;
    return (ID3D12CommandQueue*)InterlockedExchangePointer((void* volatile*)&g_first_graphics_queue, nullptr);
}

void console_command_queue_init() {
    submit_group_init(run_group);
    make_first_graphics_queue();
    g_queue_table =
        console_build_table("ID3D12CommandQueue", k_command_queue_entries,
                            ARRAY_COUNT(k_command_queue_entries), k_queue_impl, ARRAY_COUNT(k_queue_impl));
}

HRESULT console_create_command_queue(ConsoleDevice*, const D3D12_COMMAND_QUEUE_DESC* desc, REFIID iid,
                                     void** out) {
    if (!desc)
        return E_INVALIDARG;

    // Console-only queue flags have no desktop meaning.
    D3D12_COMMAND_QUEUE_DESC d = *desc;
    d.Flags &= D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
    d.Type = console_desktop_list_type(desc->Type);
    ID3D12CommandQueue* desktop = take_first_graphics_queue(d);
    HRESULT hr = desktop ? S_OK : title_queue_device()->CreateCommandQueue(&d, IID_PPV_ARGS(&desktop));
    LOG_I("d3d12", "CreateCommandQueue(type %d, priority %d, flags 0x%x) -> 0x%08lx", desc->Type,
          desc->Priority, desc->Flags, (unsigned long)hr);
    if (FAILED(hr))
        return hr;

    ConsoleCommandQueue* queue = (ConsoleCommandQueue*)console_alloc(
        sizeof(ConsoleCommandQueue), &k_queue_class, g_queue_table, desktop);
    queue->type = d.Type;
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
    queue->writers.type = queue->uploaders.type = queue->deferred_lists.type = d.Type;
    queue->writers.name = "fence value writes";
    queue->uploaders.name = "texture uploads";
    queue->deferred_lists.name = "deferred dispatches";
    queue->binding_lists.type = d.Type;
    queue->binding_lists.name = "bound dispatches";
    return console_return(queue, iid, out);
}
