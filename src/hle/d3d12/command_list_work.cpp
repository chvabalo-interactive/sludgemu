// Console command list entries that do work: draws, dispatches, copies, clears, queries and memory
// writes.

#include <stdio.h>
#include <wchar.h>

#include "common/log.h"
#include "common/profile.h"
#include "gpu/eager_units.h"
#include "gpu/formats.h"
#include "gpu/gpu.h"
#include "gpu/gpu_window.h"
#include "gpu/page_tables.h"
#include "gpu/pix_events.h"
#include "gpu/indirect_check.h"
#include "gpu/shader_programs.h"
#include "gpu/timestamps.h"
#include "hle/d3d12/barriers.h"
#include "hle/d3d12/command_args.h"
#include "hle/d3d12/command_fixups.h"
#include "hle/d3d12/command_list.h"
#include "hle/d3d12/deferred_dispatch.h"
#include "hle/d3d12/placed_targets.h"
#include "hle/d3d12/target_tiles.h"
#include "hle/d3d12/texture_sync.h"
#include "hle/d3d12/views.h"

static D3D12_GPU_VIRTUAL_ADDRESS translate(ConsoleCommandList* self, u64 address, u64 size, GpuAccess access,
                                           GpuAddress* out, bool escape_window = false) {
    // Every caller bakes the returned VA into a recording (copies, fills, counters): allocator owns PT pins.
    // What they record reaches [address, address + size) and nothing more of its pages: bounded (see Reach
    // in gpu/page_tables.cpp).
    if (!list_translate_gpu(self, address, size ? size : 1, access, out, escape_window, false, true)) {
        LOG_W_ONCE("d3d12", "GPU address 0x%llx (+%llu) is outside GPU-visible memory", address, size);
        return 0;
    }
    return out->desktop_address;
}

// --- counters ----------------------------------------------------------------------------------------

static volatile long g_tainted_queries; // occlusion queries tainted by skipped draws

// The counters of the commands in this file (at most every 10 s, when something moved).
static void report_counts() {
    static volatile LONG64 s_next = 0;
    LONG64 now = (LONG64)GetTickCount64();
    LONG64 next = s_next;
    if (now < next || InterlockedCompareExchange64(&s_next, now + 10000, next) != next)
        return;
    long tainted = InterlockedExchange(&g_tainted_queries, 0);
    u32 gpu_stamps, system_stamps;
    gpu_timestamp_counts(&gpu_stamps, &system_stamps);
    if (tainted || gpu_stamps || system_stamps)
        LOG_I("d3d12",
              "last 10 s: %ld occlusion queries resolved as visible (draws skipped inside them), %u GPU and "
              "%u system timestamp writes",
              tainted, gpu_stamps, system_stamps);
}

// --- draws and dispatches ----------------------------------------------------------------------------

// Rows of SHADER_MESH_GROUP_ROW groups a split mesh dispatch launches at a time: desktop dispatches take
// at most 2^22 groups.
#define MESH_SPLIT_ROWS 64

// Work skipped: what it would have written stays as it was, so from here on indirect records are checked
// before they are read (gpu/indirect_check.h).
static void note_skipped(ConsoleCommandList* self) {
    self->skipped_draws++;
    gpu_indirect_check_arm();
}

// A draw skipped: the occlusion queries open around it would count fewer samples than on console, so
// they resolve as visible (see console_visible_query_result).
static void skip_draw(ConsoleCommandList* self) {
    note_skipped(self);
    for (u32 i = 0; i < self->open_occlusion_count; i++) {
        ConsoleCommandList::OpenOcclusion& q = self->open_occlusion[i];
        if (q.heap->tainted && !InterlockedBitTestAndSet(&q.heap->tainted[q.index / 32], q.index % 32))
            InterlockedIncrement(&g_tainted_queries);
    }
}

// Sets a desktop pipeline and its signature on the list for a draw or dispatch, then the user data.
// False when a descriptor table has no shader-visible place: the work is skipped.
static bool bind_pipeline(ConsoleCommandList* self, bool graphics, ID3D12PipelineState* desktop,
                          ID3D12RootSignature* signature) {
    ListState& s = self->state;
    if (!list_bind_table_heaps(self, graphics)) {
        if (graphics)
            skip_draw(self);
        else
            note_skipped(self);
        return false;
    }
    // Pipelines with inline samplers have a signature of their own; changing signatures drops the
    // root arguments, which then go again.
    u32 g = graphics ? 0 : 1;
    if (signature != s.bound_signature[g]) {
        graphics ? self->desktop->SetGraphicsRootSignature(signature)
                 : self->desktop->SetComputeRootSignature(signature);
        s.bound_signature[g] = signature;
        s.emitted_user_data[g].valid = false;
        s.root_dirty_mask[g] = ~0ull;
        s.user_data_dirty[g] = true;
    }
    if (desktop != s.bound) {
        self->desktop->SetPipelineState(desktop);
        s.bound = desktop;
    }
    list_flush_user_data(self, graphics);
    // Quad sample mask variants read the draw's quad mask, in user data no root parameter takes.
    if (graphics && s.resolved_quad_mask && s.emitted_user_data[0].valid) {
        u32* emitted = &s.emitted_user_data[0].image[SHADER_QUAD_MASK_SLOT];
        if (memcmp(emitted, &s.quad_sample_mask_x, 8) != 0) {
            memcpy(emitted, &s.quad_sample_mask_x, 8);
            self->desktop->SetGraphicsRoot32BitConstants(0, 2, emitted, SHADER_QUAD_MASK_SLOT);
        }
    }
    if (!self->table_unplaced)
        return true;
    if (graphics)
        skip_draw(self);
    else
        note_skipped(self);
    return false;
}

// The desktop pipeline and user data for a draw or dispatch, waiting for the pipeline to be made if
// it is not yet. Draws are skipped when it can't be made, or isn't made within the wait budget, and
// when the work doesn't fit the pipeline (`mesh`: a mesh dispatch, which needs a mesh pipeline; draws
// need a vertex pipeline).
static bool prepare(ConsoleCommandList* self, bool graphics, bool mesh = false) {
    list_flush_eager_marks(self);
    ListState& s = self->state;
    u32 g = graphics ? 0 : 1;
    if (s.pipeline && s.resolved_pipeline[g] == s.pipeline) {
        if (graphics && s.pipeline->mesh != mesh) {
            LOG_W_ONCE("d3d12", "%s with a %s pipeline skipped", mesh ? "DispatchMesh" : "a draw",
                       mesh ? "vertex" : "mesh");
            skip_draw(self);
            return false;
        }
        return bind_pipeline(self, graphics, s.resolved_desktop[g], s.resolved_signature[g]);
    }
    if (graphics && s.pipeline && s.pipeline->mesh != mesh) {
        LOG_W_ONCE("d3d12", "%s with a %s pipeline skipped", mesh ? "DispatchMesh" : "a draw",
                   mesh ? "vertex" : "mesh");
        skip_draw(self);
        return false;
    }
    ID3D12RootSignature* signature = nullptr;
    PipelineOutputs outputs = s.outputs;
    outputs.rect_list = s.topology == CONSOLE_TOPOLOGY_RECT_LIST;
    // A sample mask from OMSetSampleMaskX makes a variant only where it differs from the pipeline's
    // in the samples the targets have.
    outputs.sample_mask_override = 0;
    outputs.quad_mask = 0;
    outputs.sample_mask = 0;
    u16 mask;
    if (graphics && s.has_sample_mask_x && s.pipeline && s.pipeline->fixed &&
        console_sample_mask_override(s.sample_mask_x, s.pipeline->fixed->sample_mask, outputs.sample_count,
                                     &mask)) {
        outputs.sample_mask_override = 1;
        outputs.sample_mask = mask;
    }
    // Masks of their own for the pixels of each quad (dithered fades): the pixel program drops pixels.
    if (graphics && s.has_sample_mask_x &&
        console_quad_sample_mask_per_pixel(s.quad_sample_mask_x, outputs.sample_count) &&
        console_pipeline_quad_mask_usable(s.pipeline))
        outputs.quad_mask = 1;
    u64 pt0 = prof_enabled() ? prof_now_qpc() : 0;
    ID3D12PipelineState* desktop =
        console_pipeline_desktop(s.pipeline, graphics ? &outputs : nullptr, &signature);
    if (pt0) {
        self->prof_ticks[CL_PROF_PIPELINE] += prof_now_qpc() - pt0;
        self->prof_counts[CL_PROF_PIPELINE]++;
    }
    if (!desktop) {
        console_pipeline_report_skip(s.pipeline, graphics);
        if (graphics)
            skip_draw(self);
        else
            note_skipped(self);
        return false;
    }
    s.resolved_pipeline[g] = s.pipeline;
    s.resolved_desktop[g] = desktop;
    s.resolved_signature[g] = signature;
    if (graphics)
        s.resolved_quad_mask = outputs.quad_mask != 0;
    return bind_pipeline(self, graphics, desktop, signature);
}

// Whether a dispatch recorded now can be deferred (hle/d3d12/deferred_dispatch.h): the list is split
// around it, which bundles can't be, nor desktop lists inside a query.
static bool can_defer(const ConsoleCommandList* self) {
    return self->recording && !self->open_queries &&
           (self->type == D3D12_COMMAND_LIST_TYPE_DIRECT || self->type == D3D12_COMMAND_LIST_TYPE_COMPUTE);
}

enum DispatchPrepared {
    DISPATCH_SKIPPED,  // its pipeline can't be made (logged)
    DISPATCH_NOW,      // pipeline and user data are set: record it
    DISPATCH_DEFERRED, // its pipeline is being made: the caller sets its work and splits the list there
};

// What prepare() does for a dispatch, without waiting for the driver where the queue can hold the
// dispatch instead: when its pipeline isn't made yet, `*deferred` gets the dispatch's state.
static DispatchPrepared prepare_dispatch(ConsoleCommandList* self, DeferredDispatch** deferred) {
    *deferred = nullptr;
    list_flush_eager_marks(self);
    ListState& s = self->state;
    if (s.pipeline && s.resolved_pipeline[1] == s.pipeline) {
        return bind_pipeline(self, false, s.resolved_desktop[1], s.resolved_signature[1])
                   ? DISPATCH_NOW
                   : DISPATCH_SKIPPED;
    }
    if (!can_defer(self))
        return prepare(self, false) ? DISPATCH_NOW : DISPATCH_SKIPPED;
    PipelineRequest r;
    u64 pt0 = prof_enabled() ? prof_now_qpc() : 0;
    PipelineAvailability a = console_pipeline_request(self->state.pipeline, &r);
    if (pt0) {
        self->prof_ticks[CL_PROF_PIPELINE] += prof_now_qpc() - pt0;
        self->prof_counts[CL_PROF_PIPELINE]++;
    }
    if (a == PIPELINE_MADE) {
        s.resolved_pipeline[1] = s.pipeline;
        s.resolved_desktop[1] = r.desktop;
        s.resolved_signature[1] = r.signature;
        return bind_pipeline(self, false, r.desktop, r.signature) ? DISPATCH_NOW : DISPATCH_SKIPPED;
    }
    if (a == PIPELINE_BUILDING) {
        // Tables in two heaps of a type can't be judged before the programs say which they read:
        // waited for like an unheld dispatch, so a table the programs don't read never skips it.
        if (!list_bind_table_heaps(self, false))
            return prepare(self, false) ? DISPATCH_NOW : DISPATCH_SKIPPED;
        *deferred = deferred_dispatch_capture(self, r);
        if (*deferred && self->table_unplaced) {
            deferred_dispatch_release(*deferred);
            *deferred = nullptr;
            note_skipped(self);
            return DISPATCH_SKIPPED;
        }
        if (*deferred)
            return DISPATCH_DEFERRED;
        // Out of memory: waited for, as where the queue can't hold it.
        return prepare(self, false) ? DISPATCH_NOW : DISPATCH_SKIPPED;
    }
    console_pipeline_report_skip(self->state.pipeline, false);
    note_skipped(self);
    return DISPATCH_SKIPPED;
}

static bool dred_markers_on() {
    return gpu_markers();
}

static void emit_pipeline_marker(ConsoleCommandList* self, ID3D12GraphicsCommandList* l, const char* kind,
                                 const ConsolePipelineState* pso, u32 a, u32 b, u32 c, bool dims) {
    if (!dred_markers_on() || !l)
        return;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 k0 = pso && pso->programs[0] ? pso->programs[0]->key : 0ull;
    u64 k1 = pso && pso->programs[1] ? pso->programs[1]->key : 0ull;
    char buf[96];
    if (dims)
        snprintf(buf, sizeof(buf), "%s %016llx (%ux%ux%u)", kind, (unsigned long long)k0, a, b, c);
    else if (k1)
        snprintf(buf, sizeof(buf), "%s %016llx ps %016llx (%u)", kind, (unsigned long long)k0,
                 (unsigned long long)k1, a);
    else
        snprintf(buf, sizeof(buf), "%s %016llx (%u)", kind, (unsigned long long)k0, a);
    gpu_dred_record_marker(l, buf);
    if (t0) {
        self->prof_ticks[CL_PROF_DRED_MARKER] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_DRED_MARKER]++;
    }
}

// Identify translated passes even without title markers. Keep the keys binary until PIX displays them.
#define PIX_PASS(kind)                                                                                     \
    SLUDGE_PIX_GPU(self->desktop.list, "D3D12/" kind " %016llx PS %016llx",                                \
                   self->state.pipeline->programs[0] ? self->state.pipeline->programs[0]->key : 0ull,       \
                   self->state.pipeline->programs[1] ? self->state.pipeline->programs[1]->key : 0ull)

static void WINAPI list_draw_instanced(ConsoleCommandList* self, UINT vertices, UINT instances,
                                       UINT first_vertex, UINT first_instance) {
    if (prepare(self, true)) {
        emit_pipeline_marker(self, self->desktop, "GFX", self->state.pipeline, vertices, instances, 0, false);
        PIX_PASS("Draw");
        u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
        self->desktop->DrawInstanced(vertices, instances, first_vertex, first_instance);
        if (console_pipeline_writes_memory(self->state.pipeline, self->state.resolved_quad_mask) ||
            self->state.stream_output_mask)
            list_mark_eager_dirty(self);
        if (t0) {
            self->prof_ticks[CL_PROF_DRAW_CALL] += prof_now_qpc() - t0;
            self->prof_counts[CL_PROF_DRAW_CALL]++;
        }
    }
}

static void WINAPI list_draw_indexed_instanced(ConsoleCommandList* self, UINT indices, UINT instances,
                                               UINT first_index, INT base_vertex, UINT first_instance) {
    if (prepare(self, true)) {
        emit_pipeline_marker(self, self->desktop, "GFXI", self->state.pipeline, indices, instances, 0, false);
        PIX_PASS("Draw indexed");
        u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
        self->desktop->DrawIndexedInstanced(indices, instances, first_index, base_vertex, first_instance);
        if (console_pipeline_writes_memory(self->state.pipeline, self->state.resolved_quad_mask) ||
            self->state.stream_output_mask)
            list_mark_eager_dirty(self);
        if (t0) {
            self->prof_ticks[CL_PROF_DRAW_CALL] += prof_now_qpc() - t0;
            self->prof_counts[CL_PROF_DRAW_CALL]++;
        }
    }
}

// An indexed draw with its own index buffer.
static void WINAPI list_draw_indexed_x(ConsoleCommandList* self, UINT64 index_buffer, DXGI_FORMAT format,
                                       UINT indices, UINT first_index) {
    if (!prepare(self, true))
        return;
    u32 index_size = format == DXGI_FORMAT_R32_UINT ? 4 : 2;
    D3D12_INDEX_BUFFER_VIEW view;
    view.SizeInBytes = (first_index + indices) * index_size;
    view.BufferLocation = list_translate_address(self, index_buffer, view.SizeInBytes, GPU_READ);
    view.Format = format;
    self->desktop->IASetIndexBuffer(&view);
    emit_pipeline_marker(self, self->desktop, "GFXX", self->state.pipeline, indices, 1, 0, false);
    PIX_PASS("Draw indexed X");
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    self->desktop->DrawIndexedInstanced(indices, 1, first_index, 0, 0);
    if (console_pipeline_writes_memory(self->state.pipeline, self->state.resolved_quad_mask) ||
        self->state.stream_output_mask)
        list_mark_eager_dirty(self);
    if (t0) {
        self->prof_ticks[CL_PROF_DRAW_CALL] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_DRAW_CALL]++;
    }
    // DrawIndexedX leaves the bound index buffer undefined (titles set one again before other indexed
    // draws): the draw's stays bound, and the list state names it, so that a split list binds the same
    // one and the indexed indirect record check limits records to the buffer desktop reads.
    self->state.has_index_buffer = true;
    self->state.index_buffer = view;
}

static void WINAPI list_dispatch(ConsoleCommandList* self, UINT x, UINT y, UINT z) {
    DeferredDispatch* deferred;
    switch (prepare_dispatch(self, &deferred)) {
    case DISPATCH_NOW: {
        emit_pipeline_marker(self, self->desktop, "CS", self->state.pipeline, x, y, z, true);
        PIX_PASS("Compute");
        u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
        self->desktop->Dispatch(x, y, z);
        if (console_pipeline_writes_memory(self->state.pipeline, false))
            list_mark_eager_dirty(self);
        if (t0) {
            self->prof_ticks[CL_PROF_DRAW_CALL] += prof_now_qpc() - t0;
            self->prof_counts[CL_PROF_DRAW_CALL]++;
        }
        break;
    }
    case DISPATCH_DEFERRED:
        deferred_dispatch_groups(deferred, x, y, z);
        list_split_deferred(self, deferred);
        break;
    case DISPATCH_SKIPPED:
        break;
    }
}

// The flags tune console wave launch, except 0x20 (counts of threads, not groups) and 0x4 (groups start at
// 0), which aren't carried out yet: each set of flags is named once.
static void WINAPI list_dispatch_x(ConsoleCommandList* self, UINT x, UINT y, UINT z, UINT flags) {
    static volatile long logged = 0;
    if (flags && !(InterlockedOr(&logged, (long)flags) & (long)flags))
        LOG_W("d3d12", "DispatchX of %u x %u x %u with flags 0x%x (0x20: counts of threads, carried out as "
                       "groups; 0x4: groups start at 0; others tune wave launch)",
              x, y, z, flags);
    list_dispatch(self, x, y, z);
}

// Console mesh dispatches are a row of groups, as long as titles like; desktop ones take at most 65535
// groups along each axis and 2^22 in all. Longer rows go as dispatches of whole rows of 65535 groups
// (up to 64 rows at a time) and one of the rest, each telling the translated program where its groups
// start in user data slot 0 (see SHADER_MESH_GROUP_ROW). Unsplit dispatches find 0 there: the user data
// flush writes it, and splits put it back.
static void WINAPI list_dispatch_mesh(ConsoleCommandList* self, UINT x, UINT y, UINT z) {
    // The console's hardware takes X alone: Y and Z are whatever the caller left there.
    if (y != 1 || z != 1)
        LOG_W_ONCE("d3d12", "DispatchMesh of %u x %u x %u groups: launched as %u (console mesh dispatches are one row)",
                   x, y, z, x);
    if (!x)
        return;
    if (!prepare(self, true, true))
        return;
    ID3D12GraphicsCommandList8* l = self->desktop;
    emit_pipeline_marker(self, l, "MS", self->state.pipeline, x, 1, 1, false);
    PIX_PASS("Mesh");
    u64 dt0 = prof_enabled() ? prof_now_qpc() : 0;
    if (x <= SHADER_MESH_GROUP_ROW) {
        l->DispatchMesh(x, 1, 1);
        if (console_pipeline_writes_memory(self->state.pipeline, self->state.resolved_quad_mask) ||
            self->state.stream_output_mask)
            list_mark_eager_dirty(self);
        if (dt0) {
            self->prof_ticks[CL_PROF_DRAW_CALL] += prof_now_qpc() - dt0;
            self->prof_counts[CL_PROF_DRAW_CALL]++;
        }
        return;
    }
    u32 rows = x / SHADER_MESH_GROUP_ROW;
    u32 rest = x % SHADER_MESH_GROUP_ROW;
    u32 base = 0;
    while (rows) {
        u32 n = rows < MESH_SPLIT_ROWS ? rows : MESH_SPLIT_ROWS;
        l->SetGraphicsRoot32BitConstant(0, base, 0);
        l->DispatchMesh(SHADER_MESH_GROUP_ROW, n, 1);
        base += n * SHADER_MESH_GROUP_ROW;
        rows -= n;
    }
    if (rest) {
        l->SetGraphicsRoot32BitConstant(0, base, 0);
        l->DispatchMesh(rest, 1, 1);
    }
    l->SetGraphicsRoot32BitConstant(0, 0, 0);
    if (console_pipeline_writes_memory(self->state.pipeline, self->state.resolved_quad_mask) ||
        self->state.stream_output_mask)
        list_mark_eager_dirty(self);
    if (dt0) {
        self->prof_ticks[CL_PROF_DRAW_CALL] += prof_now_qpc() - dt0;
        self->prof_counts[CL_PROF_DRAW_CALL]++;
    }
}

// Indices the bound index buffer holds: indexed indirect records reaching past them are zeroed.
static u32 index_limit(const ListState& s) {
    if (!s.has_index_buffer || !s.index_buffer.BufferLocation)
        return 0;
    switch (s.index_buffer.Format) {
    case DXGI_FORMAT_R16_UINT:
        return s.index_buffer.SizeInBytes / 2;
    case DXGI_FORMAT_R32_UINT:
        return s.index_buffer.SizeInBytes / 4;
    default:
        return 0;
    }
}

enum CheckRecorded {
    CHECK_FAILED,  // nothing recorded: the work can't run
    CHECK_PASS,    // a check pass went on the desktop list (its own pipeline and root arguments)
    CHECK_BATCHED, // put in the open batch, whose pass is already on the desktop list
};

// The check of `c`'s records (gpu/indirect_check.h), batched where it can be.
//
// Batches: the pass checking a batch is recorded at its first ExecuteIndirect, so it runs before all of
// them, and reads the table of checks the later ones put while recording (the GPU reads it once the list
// runs). That is right as long as nothing between the pass and an ExecuteIndirect can change what its
// records hold. On console as on desktop, GPU work writing indirect records is ordered before the
// ExecuteIndirect reading them by a barrier (or a sync, flush or wait) between the two; so the list ends
// its batch at every title barrier, sync and wait, at every write that isn't a shader's (copies,
// resolves, fills, immediate writes, UAV clears, discards, query resolves), at predication changes (the
// pass must be skipped exactly when the batch's work is), at bundles and external work, and at every new
// desktop list part (what runs between parts may write anything: fence waits, deferred dispatches).
// Draws and dispatches between them don't end it: their writes reach indirect records only through a
// barrier. Bundles never get here; anything batching can't take (no batch pipeline, no upload memory)
// gets a pass of its own, as before batching.
static CheckRecorded check_indirect_records(ConsoleCommandList* self, const IndirectCheck& c) {
    IndirectCheckBatch& b = self->indirect_batch;
    u32 rows = gpu_indirect_check_batch_rows(c);
    u8* cpu;
    ID3D12Resource* table;
    u64 offset;
    // Rows follow the table in the same upload buffer: the batch's capacity is the room it had.
    if (gpu_indirect_check_batch_takes(b, c) &&
        console_allocator_upload(self->allocator, rows * INDIRECT_CHECK_BATCH_ROW, INDIRECT_CHECK_BATCH_ROW,
                                 &cpu, &table, &offset) &&
        cpu == b.table + INDIRECT_CHECK_BATCH_HEADER + (u64)b.rows * INDIRECT_CHECK_BATCH_ROW) {
        gpu_indirect_check_batch_put(&b, c, false);
        return CHECK_BATCHED;
    }
    list_end_indirect_batch(self);
    if (gpu_indirect_check_batching() && rows <= INDIRECT_CHECK_BATCH_MAX &&
        console_allocator_upload(self->allocator,
                                 INDIRECT_CHECK_BATCH_HEADER + rows * INDIRECT_CHECK_BATCH_ROW,
                                 INDIRECT_CHECK_BATCH_ROW, &cpu, &table, &offset)) {
        u32 capacity = rows + console_allocator_upload_room(self->allocator) / INDIRECT_CHECK_BATCH_ROW;
        if (capacity > INDIRECT_CHECK_BATCH_MAX)
            capacity = INDIRECT_CHECK_BATCH_MAX;
        // The first check goes in before the pass is recorded: the table is reused allocator memory, never
        // read with stale dispatch arguments.
        if (gpu_indirect_check_batch_begin(self->desktop, &b, cpu, table, offset, capacity, c)) {
            if (dred_markers_on()) {
                u64 mt0 = prof_enabled() ? prof_now_qpc() : 0;
                gpu_dred_record_marker(self->desktop, "INDIRECT_CHECK_BATCH");
                if (mt0) {
                    self->prof_ticks[CL_PROF_DRED_MARKER] += prof_now_qpc() - mt0;
                    self->prof_counts[CL_PROF_DRED_MARKER]++;
                }
            }
            return CHECK_PASS;
        }
    }
    if (dred_markers_on()) {
        u64 mt0 = prof_enabled() ? prof_now_qpc() : 0;
        gpu_dred_record_marker(self->desktop, "INDIRECT_CHECK");
        if (mt0) {
            self->prof_ticks[CL_PROF_DRED_MARKER] += prof_now_qpc() - mt0;
            self->prof_counts[CL_PROF_DRED_MARKER]++;
        }
    }
    return gpu_indirect_check(self->desktop, c) ? CHECK_PASS : CHECK_FAILED;
}

// Indirect work whose signature desktop D3D12 runs as it is (see ConsoleCommandSignature). Records of
// non-indexed draws are read where the title put them; the others are checked against desktop limits
// first (gpu/indirect_check.h), and ExecuteIndirect reads the checked copies: GPU work we skip leaves
// leftover data where titles expect it to write arguments, which desktop drivers run as it is (mesh
// dispatches of more than 65535 groups, which a direct DispatchMesh splits, are zeroed too).
static void WINAPI list_execute_indirect(ConsoleCommandList* self, void* signature, UINT max_count,
                                         void* arguments, UINT64 arguments_offset, void* count_buffer,
                                         UINT64 count_offset) {
    ConsoleCommandSignature* sig = (ConsoleCommandSignature*)signature;
    if (!sig || !sig->desktop) {
        LOG_W_ONCE("d3d12", "ExecuteIndirect with a signature desktop D3D12 has no equivalent for skipped");
        gpu_indirect_check_arm();
        return;
    }
    if (!max_count)
        return;
    u64 args_off = 0, count_off = 0, args_va = 0, count_va = 0;
    u64 args_bytes = (u64)max_count * sig->byte_stride;
    ID3D12Resource* args = list_buffer_range(self, arguments, arguments_offset, args_bytes ? args_bytes : 1,
                                             GPU_READ, &args_off, &args_va);
    ID3D12Resource* count =
        count_buffer ? list_buffer_range(self, count_buffer, count_offset, 4, GPU_READ, &count_off, &count_va)
                     : nullptr;
    if (!args || (count_buffer && !count)) {
        LOG_W_ONCE("d3d12", "ExecuteIndirect with arguments outside GPU-visible memory skipped");
        gpu_indirect_check_arm();
        return;
    }
    bool graphics = sig->work != INDIRECT_DISPATCH;
    bool mesh = sig->work == INDIRECT_DISPATCH_MESH;
    // Non-indexed draws in bundles can't take the check's barrier: they run unchecked where the desktop
    // signature (records packed at their own size) reads the title's records as they are.
    if (sig->work == INDIRECT_DRAW && self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE &&
        sig->byte_stride == gpu_indirect_check_record_bytes(INDIRECT_CHECK_DRAW)) {
        if (prepare(self, graphics)) {
            emit_pipeline_marker(self, self->desktop, "EI GFX", self->state.pipeline, max_count, 0, 0, false);
            PIX_PASS("Indirect draw");
            u64 dt0 = prof_enabled() ? prof_now_qpc() : 0;
            self->desktop->ExecuteIndirect(sig->desktop, max_count, args, args_off, count,
                                           count ? count_off : 0);
            if (!graphics ? console_pipeline_writes_memory(self->state.pipeline, false)
                          : (console_pipeline_writes_memory(self->state.pipeline,
                                                            self->state.resolved_quad_mask) ||
                             self->state.stream_output_mask))
                list_mark_eager_dirty(self);
            if (dt0) {
                self->prof_ticks[CL_PROF_DRAW_CALL] += prof_now_qpc() - dt0;
                self->prof_counts[CL_PROF_DRAW_CALL]++;
            }
        }
        return;
    }

    // Bundles can't hold the check's barrier.
    if (self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
        LOG_W_ONCE("d3d12", "ExecuteIndirect in a bundle (its records can't be checked there) skipped");
        gpu_indirect_check_arm();
        return;
    }
    IndirectCheckKind kind = sig->work == INDIRECT_DRAW_INDEXED ? INDIRECT_CHECK_DRAW_INDEXED
                             : sig->work == INDIRECT_DRAW       ? INDIRECT_CHECK_DRAW
                             : mesh                             ? INDIRECT_CHECK_DISPATCH_MESH
                                                                : INDIRECT_CHECK_DISPATCH;
    // While nothing was skipped, every record is one the title's own work wrote: ExecuteIndirect reads
    // them where they are, as long as the desktop signature reads records of the title's size and the
    // title fills the Y and Z of mesh records, which console hardware ignores (the check sets them to 1).
    const ConsolePipelineState* pso = self->state.pipeline;
    u64 mesh_program = mesh && pso && pso->programs[0] ? pso->programs[0]->key : 0;
    if (!gpu_indirect_check_armed() && sig->byte_stride == gpu_indirect_check_record_bytes(kind) &&
        (!mesh || gpu_indirect_check_mesh_as_is(mesh_program))) {
        if (graphics) {
            if (!prepare(self, true, mesh))
                return;
        } else {
            DeferredDispatch* deferred;
            DispatchPrepared prepared = prepare_dispatch(self, &deferred);
            if (prepared == DISPATCH_SKIPPED)
                return;
            if (prepared == DISPATCH_DEFERRED) {
                deferred_dispatch_indirect(deferred, sig->desktop, max_count, args, args_off, count,
                                           count ? count_off : 0);
                list_split_deferred(self, deferred);
                return;
            }
        }
        emit_pipeline_marker(self, self->desktop, !graphics ? "EI CS" : mesh ? "EI MS" : "EI GFX",
                             self->state.pipeline, max_count, 0, 0, false);
        PIX_PASS("Indirect");
        u64 dt0 = prof_enabled() ? prof_now_qpc() : 0;
        self->desktop->ExecuteIndirect(sig->desktop, max_count, args, args_off, count, count ? count_off : 0);
        if (!graphics ? console_pipeline_writes_memory(self->state.pipeline, false)
                      : (console_pipeline_writes_memory(self->state.pipeline,
                                                        self->state.resolved_quad_mask) ||
                         self->state.stream_output_mask))
            list_mark_eager_dirty(self);
        if (dt0) {
            self->prof_ticks[CL_PROF_DRAW_CALL] += prof_now_qpc() - dt0;
            self->prof_counts[CL_PROF_DRAW_CALL]++;
        }
        return;
    }
    if (max_count > INDIRECT_CHECK_MAX_RECORDS) {
        LOG_W_ONCE("d3d12", "ExecuteIndirect of up to %u records runs only the first %u", max_count,
                   INDIRECT_CHECK_MAX_RECORDS);
        max_count = INDIRECT_CHECK_MAX_RECORDS;
    }
    IndirectCheck c;
    c.kind = kind;
    c.records_buffer = args;
    c.records = args_va;
    c.stride = sig->byte_stride;
    c.max_count = max_count;
    c.count_buffer = count;
    c.count = count ? count_va : 0;
    c.index_limit = index_limit(self->state);
    c.mesh_program = mesh_program;
    CheckRecorded recorded = CHECK_FAILED;
    u64 it0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 dm_before = it0 ? self->prof_ticks[CL_PROF_DRED_MARKER] : 0;
    if (self->allocator &&
        console_allocator_scratch(self->allocator, gpu_indirect_check_bytes(c.kind, max_count),
                                  &c.destination, &c.offset))
        recorded = check_indirect_records(self, c);
    if (it0) {
        u64 elapsed = prof_now_qpc() - it0;
        u64 dm_delta = self->prof_ticks[CL_PROF_DRED_MARKER] - dm_before;
        self->prof_ticks[CL_PROF_INDIRECT] += elapsed > dm_delta ? elapsed - dm_delta : 0;
        self->prof_counts[CL_PROF_INDIRECT]++;
    }
    if (recorded == CHECK_FAILED) {
        LOG_W_ONCE("d3d12", "ExecuteIndirect whose records can't be checked skipped");
        gpu_indirect_check_arm();
        return;
    }
    // A check pass set a compute pipeline and signature of its own, which dropped the compute root
    // arguments: prepare() sets the title's pipeline, signature and arguments again. The check goes first
    // so that they are set once (when prepare() skips the work, the check was for nothing). A check put in
    // an open batch changed nothing on the desktop list. A deferred dispatch reads the checked records
    // later, from the allocator's memory: the title resets the allocator only once its work is done, which
    // waits for the deferred dispatch.
    ListState& s = self->state;
    if (recorded == CHECK_PASS) {
        s.bound = nullptr;
        s.bound_signature[1] = nullptr;
        s.emitted_user_data[1].valid = false;
        s.root_dirty_mask[1] = ~0ull;
        s.user_data_dirty[1] = true;
    }
    u64 count_at = c.offset + (u64)max_count * gpu_indirect_check_record_bytes(c.kind);
    ID3D12Resource* checked_count = count ? c.destination : nullptr;
    if (graphics) {
        if (!prepare(self, true, mesh))
            return;
    } else {
        DeferredDispatch* deferred;
        DispatchPrepared prepared = prepare_dispatch(self, &deferred);
        if (prepared == DISPATCH_SKIPPED)
            return;
        if (prepared == DISPATCH_DEFERRED) {
            deferred_dispatch_indirect(deferred, sig->desktop, max_count, c.destination, c.offset,
                                       checked_count, count ? count_at : 0);
            list_split_deferred(self, deferred);
            gpu_indirect_check_report(self->desktop, false);
            return;
        }
    }
    emit_pipeline_marker(self, self->desktop, !graphics ? "EI CS" : mesh ? "EI MS" : "EI GFX",
                         self->state.pipeline, max_count, 0, 0, false);
    PIX_PASS("Checked indirect");
    u64 dt0 = prof_enabled() ? prof_now_qpc() : 0;
    self->desktop->ExecuteIndirect(sig->desktop, max_count, c.destination, c.offset, checked_count,
                                   count ? count_at : 0);
    if (!graphics ? console_pipeline_writes_memory(self->state.pipeline, false)
                  : (console_pipeline_writes_memory(self->state.pipeline, self->state.resolved_quad_mask) ||
                     self->state.stream_output_mask))
        list_mark_eager_dirty(self);
    if (dt0) {
        self->prof_ticks[CL_PROF_DRAW_CALL] += prof_now_qpc() - dt0;
        self->prof_counts[CL_PROF_DRAW_CALL]++;
    }
    if (recorded == CHECK_PASS)
        gpu_indirect_check_report(self->desktop, false);
}

// --- copies ------------------------------------------------------------------------------------------

// Copies and resolves into a texture whose contents come from title memory (texture_sync_tracks) write its
// desktop texture only, where on console they write its memory: the texture is flagged, so title memory no
// longer refills it (texture_sync_host_written), and the textures of views of placed memory over the same
// memory get the same copy (console_placed_copy_targets), as on console they read what it wrote. Those are
// written with no title barrier around them, so the replay makes its own.

#define PLACED_COPY_TARGETS 8

enum PlacedCopyKind : u8 { PLACED_COPY_REGION, PLACED_COPY_RESOURCE, PLACED_RESOLVE, PLACED_RESOLVE_REGION };

// A copy into a texture as recorded on the desktop list: what its replays repeat.
struct PlacedCopy {
    PlacedCopyKind kind;
    u32 subresource; // of the destination (not for whole copies)
    UINT x, y, z;
    const D3D12_TEXTURE_COPY_LOCATION* src; // region copies: the desktop source
    const D3D12_BOX* box;
    ID3D12Resource* source; // whole copies and resolves: the desktop source
    u32 source_subresource;
    D3D12_RECT* rect;
    DXGI_FORMAT format; // resolves: the desktop format
    D3D12_RESOLVE_MODE mode;
};

static void placed_copy_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* texture, bool resolve,
                                bool before) {
    // Textures texture_sync keeps stay in the common layout (see texture_sync.h); resolves need their own.
    D3D12_BARRIER_SYNC sync = resolve ? D3D12_BARRIER_SYNC_RESOLVE : D3D12_BARRIER_SYNC_COPY;
    D3D12_BARRIER_ACCESS access =
        resolve ? D3D12_BARRIER_ACCESS_RESOLVE_DEST : D3D12_BARRIER_ACCESS_COPY_DEST;
    D3D12_BARRIER_LAYOUT layout = resolve ? D3D12_BARRIER_LAYOUT_RESOLVE_DEST : D3D12_BARRIER_LAYOUT_COMMON;
    D3D12_TEXTURE_BARRIER b = {};
    b.SyncBefore = before ? D3D12_BARRIER_SYNC_ALL : sync;
    b.SyncAfter = before ? sync : D3D12_BARRIER_SYNC_ALL;
    b.AccessBefore = before ? D3D12_BARRIER_ACCESS_COMMON : access;
    b.AccessAfter = before ? access : D3D12_BARRIER_ACCESS_COMMON;
    b.LayoutBefore = before ? D3D12_BARRIER_LAYOUT_COMMON : layout;
    b.LayoutAfter = before ? layout : D3D12_BARRIER_LAYOUT_COMMON;
    b.pResource = texture;
    b.Subresources.IndexOrFirstMipLevel = 0xFFFFFFFF; // all
    D3D12_BARRIER_GROUP g = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    g.pTextureBarriers = &b;
    list->Barrier(1, &g);
}

// After a copy or resolve into `dst` was recorded (`c`): flags it and replays the copy into the textures of
// views of placed memory over it. Nothing for anything but a texture texture_sync keeps.
static void copy_to_placed_views(ConsoleCommandList* self, void* dst, const PlacedCopy& c) {
    ConsoleResource* r = (ConsoleResource*)dst;
    if (!r || r->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER || !texture_sync_tracks(r->desc))
        return;
    r = console_resource_backing(r);
    texture_sync_host_written(r);
    if (!r->texture || r->first_mip) // (the title's textures hold every mip)
        return;
    ConsoleResource* views[PLACED_COPY_TARGETS];
    u32 count = console_placed_copy_targets(r, views, PLACED_COPY_TARGETS);
    if (!count)
        return;
    D3D12_RESOURCE_DESC written = r->texture->GetDesc();
    u32 mips = written.MipLevels;
    u32 slices = written.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : written.DepthOrArraySize;
    bool resolve = c.kind == PLACED_RESOLVE || c.kind == PLACED_RESOLVE_REGION;
    for (u32 i = 0; i < count; i++)
        placed_copy_barrier(self->desktop, views[i]->texture, resolve, true);
    for (u32 i = 0; i < count; i++) {
        ConsoleResource* v = views[i];
        texture_sync_host_written(v); // its memory never saw the copy either
        D3D12_RESOURCE_DESC vd = v->texture->GetDesc();
        u32 view_slices = vd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : vd.DepthOrArraySize;
        D3D12_TEXTURE_COPY_LOCATION to = {v->texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        if (c.kind == PLACED_COPY_RESOURCE) {
            for (u32 sub = 0; sub < mips * slices; sub++) {
                to.SubresourceIndex = placed_copy_subresource(sub, mips, slices, v->first_mip, vd.MipLevels,
                                                              view_slices);
                if (to.SubresourceIndex == ~0u)
                    continue;
                D3D12_TEXTURE_COPY_LOCATION from = {c.source, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                from.SubresourceIndex = sub;
                self->desktop->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            }
            continue;
        }
        to.SubresourceIndex =
            placed_copy_subresource(c.subresource, mips, slices, v->first_mip, vd.MipLevels, view_slices);
        if (to.SubresourceIndex == ~0u)
            continue; // a mip the view's texture doesn't hold
        if (c.kind == PLACED_COPY_REGION)
            self->desktop->CopyTextureRegion(&to, c.x, c.y, c.z, c.src, c.box);
        else if (c.kind == PLACED_RESOLVE)
            self->desktop->ResolveSubresource(v->texture, to.SubresourceIndex, c.source, c.source_subresource,
                                              c.format);
        else
            self->desktop->ResolveSubresourceRegion(v->texture, to.SubresourceIndex, c.x, c.y, c.source,
                                                    c.source_subresource, c.rect, c.format, c.mode);
    }
    for (u32 i = 0; i < count; i++) {
        placed_copy_barrier(self->desktop, views[i]->texture, resolve, false);
        console_release(views[i]);
    }
}

struct ClBucketScope {
    ConsoleCommandList* list;
    ClProfBucket bucket;
    u64 t0;
    ClBucketScope(ConsoleCommandList* l, ClProfBucket b)
        : list(l), bucket(b), t0(prof_enabled() ? prof_now_qpc() : 0) {}
    ~ClBucketScope() {
        if (t0) {
            list->prof_ticks[bucket] += prof_now_qpc() - t0;
            list->prof_counts[bucket]++;
        }
    }
};

static void WINAPI list_copy_buffer_region(ConsoleCommandList* self, void* dst, UINT64 dst_offset, void* src,
                                           UINT64 src_offset, UINT64 size) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    list_end_indirect_batch(self);
    if (!size)
        return;
    u64 dst_off, src_off;
    ID3D12Resource* d = list_buffer_range(self, dst, dst_offset, size, GPU_WRITE, &dst_off);
    ID3D12Resource* s = list_buffer_range(self, src, src_offset, size, GPU_READ, &src_off);
    if (!d || !s) {
        LOG_W_ONCE("d3d12", "CopyBufferRegion with a buffer outside GPU-visible memory skipped");
        return;
    }
    self->desktop->CopyBufferRegion(d, dst_off, s, src_off, size);
    list_note_written(self, dst, dst_offset, size);
}

// Bytes of memory a buffer footprint spans.
static u64 footprint_bytes(const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& p) {
    const D3D12_SUBRESOURCE_FOOTPRINT& f = p.Footprint;
    FormatInfo fi = format_info(f.Format);
    u32 bh = fi.block_height ? fi.block_height : 1;
    u64 rows = ((u64)f.Height + bh - 1) / bh;
    u64 bytes = (u64)f.RowPitch * rows * (f.Depth ? f.Depth : 1);
    return bytes ? bytes : 1;
}

// Buffer footprints move by where the console buffer starts in its desktop buffer.
static bool copy_location(ConsoleCommandList* self, const D3D12_TEXTURE_COPY_LOCATION* in,
                          D3D12_TEXTURE_COPY_LOCATION* out, GpuAccess access) {
    *out = *in;
    u64 base;
    if (in->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
        out->pResource = list_buffer_range(self, in->pResource, in->PlacedFootprint.Offset,
                                           footprint_bytes(in->PlacedFootprint), access, &base);
    } else {
        out->pResource = list_resource(in->pResource, &base, access);
    }
    if (!out->pResource)
        return false;
    if (in->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
        // Bytes in memory keep the console format's layout, which a stand-in format can't read.
        DXGI_FORMAT f = in->PlacedFootprint.Footprint.Format;
        if (format_has_stand_in(f) || format_desktop(f) == DXGI_FORMAT_UNKNOWN) {
            LOG_W_ONCE("d3d12",
                       "CopyTextureRegion through memory in format %d has no desktop equivalent; skipped", f);
            return false;
        }
        out->PlacedFootprint.Footprint.Format = format_desktop(f);
        out->PlacedFootprint.Offset = base;
    }
    return true;
}

void WINAPI list_copy_texture_region(ConsoleCommandList* self, const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x,
                                     UINT y, UINT z, const D3D12_TEXTURE_COPY_LOCATION* src,
                                     const D3D12_BOX* box) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    D3D12_TEXTURE_COPY_LOCATION d, s;
    list_end_indirect_batch(self);
    if (!copy_location(self, dst, &d, GPU_WRITE) || !copy_location(self, src, &s, GPU_READ)) {
        LOG_W_ONCE("d3d12", "CopyTextureRegion with a resource without desktop backing skipped");
        return;
    }
    if (dst->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX)
        target_tiles_touch((const ConsoleResource*)dst->pResource);
    if (src->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX)
        target_tiles_touch((const ConsoleResource*)src->pResource);
    self->desktop->CopyTextureRegion(&d, x, y, z, &s, box);
    if (dst->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) {
        PlacedCopy c = {PLACED_COPY_REGION, dst->SubresourceIndex, x, y, z, &s, box};
        copy_to_placed_views(self, dst->pResource, c);
    } else {
        list_note_written(self, dst->pResource, dst->PlacedFootprint.Offset, footprint_bytes(dst->PlacedFootprint));
    }
}

void list_update_texture(ConsoleCommandList* self, ConsoleResource* dst, u32 subresource,
                         const D3D12_BOX* box, const void* data, u32 row_pitch, u32 slice_pitch) {
    list_end_indirect_batch(self);
    const D3D12_RESOURCE_DESC1& r = dst->desc;
    bool volume = r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    u32 mip = subresource % r.MipLevels;
    auto mip_size = [mip](u64 size) { return size >> mip ? (u32)(size >> mip) : 1; };
    D3D12_BOX all = {
        0, 0, 0, mip_size(r.Width), mip_size(r.Height), volume ? mip_size(r.DepthOrArraySize) : 1};
    const D3D12_BOX& b = box ? *box : all;
    if (b.right <= b.left || b.bottom <= b.top || b.back <= b.front)
        return;
    u64 base;
    ID3D12Resource* texture = list_resource(dst, &base, GPU_WRITE);
    FormatInfo fi = format_info(r.Format);
    if (!texture || format_has_stand_in(r.Format) || fi.kind != FORMAT_KIND_COLOR) {
        LOG_W_ONCE("d3d12", "updating a texture of format %d isn't supported", r.Format);
        return;
    }
    u32 columns = (b.right - b.left + fi.block_width - 1) / fi.block_width;
    u32 rows = (b.bottom - b.top + fi.block_height - 1) / fi.block_height;
    u32 row_bytes = columns * fi.bytes_per_element;
    u32 pitch = ALIGN_UP(row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    u8* cpu;
    D3D12_TEXTURE_COPY_LOCATION from = {nullptr, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    if (!console_allocator_upload(self->allocator, pitch * rows * (b.back - b.front),
                                  D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &cpu, &from.pResource,
                                  &from.PlacedFootprint.Offset))
        return;
    for (u32 z = 0; z < b.back - b.front; z++)
        for (u32 y = 0; y < rows; y++, cpu += pitch)
            memcpy(cpu, (const u8*)data + (u64)z * slice_pitch + (u64)y * row_pitch, row_bytes);
    from.PlacedFootprint.Footprint = {format_desktop(r.Format), columns * fi.block_width,
                                      rows * fi.block_height, b.back - b.front, pitch};
    target_tiles_touch(dst);
    D3D12_TEXTURE_COPY_LOCATION to = {texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    to.SubresourceIndex = subresource;
    self->desktop->CopyTextureRegion(&to, b.left, b.top, b.front, &from, nullptr);
    copy_to_placed_views(self, dst,
                         {PLACED_COPY_REGION, subresource, b.left, b.top, b.front, &from, nullptr});
}

void WINAPI list_copy_resource(ConsoleCommandList* self, void* dst, void* src) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    list_end_indirect_batch(self);
    ConsoleResource* dr = (ConsoleResource*)dst;
    u64 dst_base, src_base;
    ID3D12Resource* d = list_resource(dst, &dst_base, GPU_WRITE);
    ID3D12Resource* s = list_resource(src, &src_base, GPU_READ);
    if (!d || !s) {
        LOG_W_ONCE("d3d12", "CopyResource with a resource without desktop backing skipped");
        return;
    }
    // Buffers share desktop buffers, so only their own bytes are copied.
    if (dr->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        self->desktop->CopyBufferRegion(d, dst_base, s, src_base, dr->desc.Width);
        list_mark_eager_dirty(self);
    } else {
        target_tiles_touch((const ConsoleResource*)src);
        target_tiles_touch((const ConsoleResource*)dst);
        self->desktop->CopyResource(d, s);
        PlacedCopy c = {PLACED_COPY_RESOURCE};
        c.source = s;
        copy_to_placed_views(self, dst, c);
    }
}

// The X copies add console copy flags. Most manage console compression metadata around the copy, which
// desktop drivers do on their own (CONSOLE_COPY_FLAGS_METADATA); copies of depth or stencil samples
// into color channels are copies between a depth and a color format, which desktop copies refuse
// (recording one would invalidate the list), so those are skipped.
static bool copy_flags_supported(u32 flags, const char* entry) {
    u32 unsupported = console_copy_flags_unsupported(flags);
    if (unsupported)
        LOG_W_ONCE("d3d12", "%s with copy flags 0x%x (0x%x have no desktop equivalent) skipped", entry, flags,
                   unsupported);
    return !unsupported;
}

static void WINAPI list_copy_texture_region_x(ConsoleCommandList* self,
                                              const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x, UINT y, UINT z,
                                              const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box,
                                              UINT flags) {
    if (copy_flags_supported(flags, "CopyTextureRegionX"))
        list_copy_texture_region(self, dst, x, y, z, src, box);
}

static void WINAPI list_copy_resource_x(ConsoleCommandList* self, void* dst, void* src, UINT flags) {
    if (copy_flags_supported(flags, "CopyResourceX"))
        list_copy_resource(self, dst, src);
}

void WINAPI list_resolve_subresource(ConsoleCommandList* self, void* dst, UINT dst_subresource, void* src,
                                     UINT src_subresource, DXGI_FORMAT format) {
    list_end_indirect_batch(self);
    u64 base;
    ID3D12Resource* d = list_resource(dst, &base, GPU_WRITE);
    ID3D12Resource* s = list_resource(src, &base, GPU_READ);
    if (d && s && format_desktop(format) != DXGI_FORMAT_UNKNOWN) {
        target_tiles_touch((const ConsoleResource*)src);
        target_tiles_touch((const ConsoleResource*)dst);
        bool tracked = ((const ConsoleResource*)dst)->sync_tracks;
        if (tracked)
            placed_copy_barrier(self->desktop, d, true, true);
        self->desktop->ResolveSubresource(d, dst_subresource, s, src_subresource, format_desktop(format));
        if (tracked)
            placed_copy_barrier(self->desktop, d, true, false);
        PlacedCopy c = {PLACED_RESOLVE, dst_subresource};
        c.source = s;
        c.source_subresource = src_subresource;
        c.format = format_desktop(format);
        copy_to_placed_views(self, dst, c);
    }
}

static void WINAPI list_resolve_subresource_region(ConsoleCommandList* self, void* dst, UINT dst_subresource,
                                                   UINT x, UINT y, void* src, UINT src_subresource,
                                                   D3D12_RECT* rect, DXGI_FORMAT format,
                                                   D3D12_RESOLVE_MODE mode) {
    list_end_indirect_batch(self);
    u64 base;
    ID3D12Resource* d = list_resource(dst, &base, GPU_WRITE);
    ID3D12Resource* s = list_resource(src, &base, GPU_READ);
    if (!d || !s || format_desktop(format) == DXGI_FORMAT_UNKNOWN) {
        LOG_W_ONCE("d3d12", "ResolveSubresourceRegion without desktop textures or format %d skipped", format);
        return;
    }
    target_tiles_touch((const ConsoleResource*)src);
    target_tiles_touch((const ConsoleResource*)dst);
    bool tracked = ((const ConsoleResource*)dst)->sync_tracks;
    if (tracked)
        placed_copy_barrier(self->desktop, d, true, true);
    self->desktop->ResolveSubresourceRegion(d, dst_subresource, x, y, s, src_subresource, rect,
                                            format_desktop(format), mode);
    if (tracked)
        placed_copy_barrier(self->desktop, d, true, false);
    PlacedCopy c = {PLACED_RESOLVE_REGION, dst_subresource, x, y};
    c.source = s;
    c.source_subresource = src_subresource;
    c.rect = rect;
    c.format = format_desktop(format);
    c.mode = mode;
    copy_to_placed_views(self, dst, c);
}

// Atomic copies name the resources whose writes they publish; buffers are ranges of desktop buffers,
// so their byte ranges move by where each buffer starts.
static void atomic_copy(ConsoleCommandList* self, bool wide, void* dst, u64 dst_offset, void* src,
                        u64 src_offset, UINT count, void* const* dependents,
                        const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) {
    ID3D12Resource* resources[16];
    list_end_indirect_batch(self);
    D3D12_SUBRESOURCE_RANGE_UINT64 moved[16];
    u64 dst_off, src_off;
    u64 elem = wide ? 8 : 4;
    ID3D12Resource* d = list_buffer_range(self, dst, dst_offset, elem, GPU_WRITE, &dst_off);
    ID3D12Resource* s = list_buffer_range(self, src, src_offset, elem, GPU_READ, &src_off);
    if (!d || !s || count > ARRAY_COUNT(resources)) {
        LOG_W_ONCE("d3d12", "AtomicCopyBuffer with %u dependent resources or unbacked buffers skipped",
                   count);
        return;
    }
    for (UINT i = 0; i < count; i++) {
        u64 base;
        resources[i] = list_resource(dependents[i], &base, GPU_READ);
        if (!resources[i]) {
            LOG_W_ONCE("d3d12", "AtomicCopyBuffer dependent resource without desktop backing; skipped");
            return;
        }
        moved[i] = ranges[i];
        moved[i].Range.Begin += base;
        moved[i].Range.End += base;
    }
    if (wide)
        self->desktop->AtomicCopyBufferUINT64(d, dst_off, s, src_off, count, resources, moved);
    else
        self->desktop->AtomicCopyBufferUINT(d, dst_off, s, src_off, count, resources, moved);
    list_note_written(self, dst, dst_offset, elem);
}

static void WINAPI list_atomic_copy_buffer_uint(ConsoleCommandList* self, void* dst, UINT64 dst_offset,
                                                void* src, UINT64 src_offset, UINT count,
                                                void* const* dependents,
                                                const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) {
    atomic_copy(self, false, dst, dst_offset, src, src_offset, count, dependents, ranges);
}

static void WINAPI list_atomic_copy_buffer_uint64(ConsoleCommandList* self, void* dst, UINT64 dst_offset,
                                                  void* src, UINT64 src_offset, UINT count,
                                                  void* const* dependents,
                                                  const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) {
    atomic_copy(self, true, dst, dst_offset, src, src_offset, count, dependents, ranges);
}

void WINAPI list_copy_memory_to_memory_x(ConsoleCommandList* self, UINT64 dst, UINT64 src, UINT64 size,
                                         UINT) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    list_end_indirect_batch(self);
    GpuAddress d, s;
    bool dok;
    {
        PtTrackedWrites tracked_writes; // noted below
        dok = translate(self, dst, size, GPU_WRITE, &d) != 0;
    }
    bool sok = dok && translate(self, src, size, GPU_READ, &s) != 0;
    if (dok && !sok && !d.permanent && d.buffer)
        d.buffer->Release();
    if (sok) {
        self->desktop->CopyBufferRegion(d.buffer, d.offset, s.buffer, s.offset, size);
        list_note_written_at(self, dst, size);
        // The current segment consumes both leases: the recorded copies stay backed until the segment's
        // references retire (fence-deferred), however long submission takes.
        if (self->work->segments && self->work->segment_count) {
            if (!d.permanent && d.buffer) {
                list_segment_note_ref(self, d.buffer);
                d.buffer->Release();
            }
            if (!s.permanent && s.buffer) {
                list_segment_note_ref(self, s.buffer);
                s.buffer->Release();
            }
        } else {
            if (!d.permanent && d.buffer)
                gpu_window_escape_buffer(d.buffer, dst, size);
            if (!s.permanent && s.buffer)
                gpu_window_escape_buffer(s.buffer, src, size);
        }
    }
}

// --- clears ------------------------------------------------------------------------------------------

void WINAPI list_clear_depth_stencil_view(ConsoleCommandList* self, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                          D3D12_CLEAR_FLAGS flags, FLOAT depth, UINT8 stencil, UINT count,
                                          const D3D12_RECT* rects) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    D3D12_CLEAR_FLAGS desktop_flags = console_clear_flags((u32)flags);
    if (!desktop_flags)
        return;
    D3D12_CPU_DESCRIPTOR_HANDLE d;
    if (list_cpu_descriptor(view.ptr, 1, &d)) {
        view_target_touch(view.ptr);
        self->desktop->ClearDepthStencilView(d, desktop_flags, depth, stencil, count, rects);
    }
}

void WINAPI list_clear_render_target_view(ConsoleCommandList* self, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                          const FLOAT color[4], UINT count, const D3D12_RECT* rects) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    D3D12_CPU_DESCRIPTOR_HANDLE d;
    if (list_cpu_descriptor(view.ptr, 1, &d)) {
        view_target_touch(view.ptr);
        self->desktop->ClearRenderTargetView(d, color, count, rects);
    }
}

// UAV clears name the view twice: in a bound shader-visible heap and in a CPU-only one.
static bool uav_clear_args(ConsoleCommandList* self, D3D12_GPU_DESCRIPTOR_HANDLE gpu,
                           D3D12_CPU_DESCRIPTOR_HANDLE cpu, void* resource,
                           D3D12_GPU_DESCRIPTOR_HANDLE* out_gpu, D3D12_CPU_DESCRIPTOR_HANDLE* out_cpu,
                           ID3D12Resource** out_resource) {
    u64 base;
    *out_resource = list_resource(resource, &base, GPU_WRITE);
    if (*out_resource && resource &&
        ((const ConsoleResource*)resource)->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
        target_tiles_touch((const ConsoleResource*)resource);
    // A depth texture's UAV views are its twin's (see depth_twins.h), so its clears are too.
    ID3D12Resource* twin = *out_resource ? console_depth_twin((ConsoleResource*)resource) : nullptr;
    if (twin)
        *out_resource = twin;
    return *out_resource && list_gpu_descriptor(self, gpu.ptr, out_gpu) &&
           list_cpu_descriptor(cpu.ptr, 1, out_cpu);
}

static void WINAPI list_clear_uav_uint(ConsoleCommandList* self, D3D12_GPU_DESCRIPTOR_HANDLE gpu,
                                       D3D12_CPU_DESCRIPTOR_HANDLE cpu, void* resource, const UINT values[4],
                                       UINT count, const D3D12_RECT* rects) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    list_end_indirect_batch(self);
    list_flush_eager_marks(self);
    D3D12_GPU_DESCRIPTOR_HANDLE g;
    D3D12_CPU_DESCRIPTOR_HANDLE c;
    ID3D12Resource* r;
    if (uav_clear_args(self, gpu, cpu, resource, &g, &c, &r)) {
        self->desktop->ClearUnorderedAccessViewUint(g, c, r, values, count, rects);
        if (resource && ((const ConsoleResource*)resource)->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            list_mark_eager_dirty(self);
    }
}

static void WINAPI list_clear_uav_float(ConsoleCommandList* self, D3D12_GPU_DESCRIPTOR_HANDLE gpu,
                                        D3D12_CPU_DESCRIPTOR_HANDLE cpu, void* resource,
                                        const FLOAT values[4], UINT count, const D3D12_RECT* rects) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    list_end_indirect_batch(self);
    list_flush_eager_marks(self);
    D3D12_GPU_DESCRIPTOR_HANDLE g;
    D3D12_CPU_DESCRIPTOR_HANDLE c;
    ID3D12Resource* r;
    if (uav_clear_args(self, gpu, cpu, resource, &g, &c, &r)) {
        self->desktop->ClearUnorderedAccessViewFloat(g, c, r, values, count, rects);
        if (resource && ((const ConsoleResource*)resource)->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            list_mark_eager_dirty(self);
    }
}

// Discarding is a hint. Buffers share desktop buffers, so only textures pass it on.
static void WINAPI list_discard_resource(ConsoleCommandList* self, void* resource,
                                         const D3D12_DISCARD_REGION* region) {
    list_end_indirect_batch(self);
    ConsoleResource* r = (ConsoleResource*)resource;
    if (!r || r->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
        return;
    u64 base;
    ID3D12Resource* d = list_resource(resource, &base, GPU_READ);
    if (d) {
        target_tiles_touch(r);
        self->desktop->DiscardResource(d, region);
    }
}

// --- memory writes -----------------------------------------------------------------------------------

// Small immediate writes: 32-bit values at title GPU addresses, ordered against earlier work. Routed
// like any GPU access first (gpu/page_tables.cpp): memory the CPU uses (fences, counters it polls) is
// served by a window, where one write covers both readers. The write's own window doesn't count as the
// CPU using the memory, or GPU-only buffers seeded this way (indirect counts) would be windowed for good
// next to tiled neighbours. Pages the page tables serve get the values in their tiles, translated for
// writing (taken from the CPU after the submission, copied back when it touches them), and in title
// memory through a window too: the CPU may get the page back before the GPU's write lands (the copy-back
// keeps such newer values, see merge_copied_back).
static void write_values(ConsoleCommandList* self, u64 address, const u32* values, u32 count,
                         D3D12_WRITEBUFFERIMMEDIATE_MODE mode) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    list_end_indirect_batch(self);
    list_flush_eager_marks(self);
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[128];
    D3D12_WRITEBUFFERIMMEDIATE_MODE modes[128];
    GpuAddress a;
    u64 coherent;
    u64 bytes = (u64)count * 4;
    if (count > ARRAY_COUNT(params) / 2) {
        LOG_W_ONCE("d3d12", "immediate write of %u values at 0x%llx is too large; dropped", count, address);
        return;
    }
    // Baked immediate-write VA: escaped disposition atomically with the exact window (see gpu_window.h).
    // The values go to title memory as well (below), so eager units need no note of them (an eager
    // unit's tile and title memory get the same values).
    bool translated;
    {
        PtTrackedWrites tracked_writes;
        translated = translate(self, address, bytes, GPU_WRITE, &a, true);
    }
    if (!translated) {
        LOG_W_ONCE("d3d12", "immediate write of %u values at 0x%llx isn't GPU-visible; dropped", count,
                   address);
        return;
    }
    // Without a window (frames mapped out of order; logged), the CPU sees the values once the page
    // tables copy the page back.
    bool windowed = console_translate_coherent(address, bytes, &coherent);
    if (!windowed)
        gpu_page_tables_note_untracked(address, bytes); // only the tile gets them
    bool both = windowed && coherent != a.desktop_address;
    u32 n = 0;
    for (u32 i = 0; i < count; i++) {
        params[n] = {a.desktop_address + i * 4, values[i]};
        modes[n++] = mode;
        if (both) {
            params[n] = {coherent + i * 4, values[i]};
            modes[n++] = mode;
        }
    }
    // WriteBufferImmediate writes directly to coherent window memory and does not dirty eager units.
    self->desktop->WriteBufferImmediate(n, params, modes);
    if (!a.permanent && a.buffer)
        a.buffer->Release(); // lease consumed; the escaped baseline keeps the window mapped
}

// A write once earlier work is done: how titles signal fences and counters from the GPU. The value
// goes to memory for title code polling it, and 64-bit writes also signal the desktop fence
// following the counter, for GPU waits on it: the list splits there and the queue signals in
// between. The low half is written first, so a reader never sees a counter ahead of its value.
// Our own compute passes set a pipeline and signature of their own: the title's are set again for its work.
static void forget_compute_bindings(ConsoleCommandList* self) {
    ListState& s = self->state;
    s.bound = nullptr;
    s.bound_signature[1] = nullptr;
    s.emitted_user_data[1].valid = false;
    s.root_dirty_mask[1] = ~0ull;
    s.user_data_dirty[1] = true;
}

// A copy or resolve just recorded wrote `bytes` at `at` in buffer `console_resource` (a range taken with
// list_buffer_range): the dwords go into eager units' bits as translated stores' do (gpu/eager_units.h),
// predicated as the write was.
void list_flush_eager_marks(ConsoleCommandList* self) {
    u32 count = self->pending_mark_count;
    if (!count)
        return;
    EagerMarkRange ranges[ARRAY_COUNT(self->pending_marks)];
    memcpy(ranges, self->pending_marks, count * sizeof(EagerMarkRange));
    D3D12_BARRIER_SYNC sync = self->pending_mark_sync;
    D3D12_BARRIER_ACCESS access = self->pending_mark_access;
    self->pending_mark_count = 0;
    self->pending_mark_sync = D3D12_BARRIER_SYNC_NONE;
    self->pending_mark_access = D3D12_BARRIER_ACCESS_COMMON;
    if (self->type == D3D12_COMMAND_LIST_TYPE_COMPUTE && sync != D3D12_BARRIER_SYNC_ALL) {
        const u32 compute_syncs = D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING |
                                  D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT |
                                  D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW |
                                  D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE |
                                  D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE |
                                  D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO;
        u32 masked = (u32)sync & compute_syncs;
        sync = masked ? (D3D12_BARRIER_SYNC)masked : D3D12_BARRIER_SYNC_ALL;
    }
    if (!gpu_eager_record_mark_batch(self->desktop, sync, access, ranges, count)) {
        for (u32 i = 0; i < count; i++)
            gpu_page_tables_note_untracked(ranges[i].address, ranges[i].bytes);
        return;
    }
    forget_compute_bindings(self);
    list_mark_eager_dirty(self);
}

void list_note_written_at_sync(ConsoleCommandList* self, u64 address, u64 bytes,
                               D3D12_BARRIER_SYNC producer_sync, D3D12_BARRIER_ACCESS producer_access) {
    if (!bytes)
        return;
    if (self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE || self->type == D3D12_COMMAND_LIST_TYPE_COPY ||
        !gpu_eager_available() || bytes > GPU_EAGER_MARK_MAX_BYTES || address > UINT64_MAX - bytes) {
        gpu_page_tables_note_untracked(address, bytes);
        return;
    }
    bool first = self->pending_mark_count == 0;
    if (!gpu_eager_coalesce_mark(self->pending_marks, &self->pending_mark_count,
                                 ARRAY_COUNT(self->pending_marks), address, bytes)) {
        list_flush_eager_marks(self);
        first = true;
        if (!gpu_eager_coalesce_mark(self->pending_marks, &self->pending_mark_count,
                                     ARRAY_COUNT(self->pending_marks), address, bytes)) {
            gpu_page_tables_note_untracked(address, bytes);
            return;
        }
    }
    if (first) {
        self->pending_mark_sync = producer_sync;
        self->pending_mark_access = producer_access;
    } else {
        if (self->pending_mark_sync == D3D12_BARRIER_SYNC_ALL || producer_sync == D3D12_BARRIER_SYNC_ALL)
            self->pending_mark_sync = D3D12_BARRIER_SYNC_ALL;
        else
            self->pending_mark_sync = (D3D12_BARRIER_SYNC)((u32)self->pending_mark_sync | (u32)producer_sync);
        if (self->pending_mark_access == D3D12_BARRIER_ACCESS_COMMON ||
            producer_access == D3D12_BARRIER_ACCESS_COMMON)
            self->pending_mark_access = D3D12_BARRIER_ACCESS_COMMON;
        else
            self->pending_mark_access =
                (D3D12_BARRIER_ACCESS)((u32)self->pending_mark_access | (u32)producer_access);
    }
    list_mark_eager_dirty(self);
}

void list_note_written_at(ConsoleCommandList* self, u64 address, u64 bytes) {
    list_note_written_at_sync(self, address, bytes, D3D12_BARRIER_SYNC_COPY,
                              D3D12_BARRIER_ACCESS_COPY_DEST);
}

void list_note_written_sync(ConsoleCommandList* self, void* console_resource, u64 at, u64 bytes,
                            D3D12_BARRIER_SYNC producer_sync, D3D12_BARRIER_ACCESS producer_access) {
    ConsoleResource* r = (ConsoleResource*)console_resource;
    if (!r || r->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || at >= r->desc.Width || !bytes)
        return;
    list_note_written_at_sync(self, r->gpu_address + at,
                              bytes < r->desc.Width - at ? bytes : r->desc.Width - at, producer_sync,
                              producer_access);
}

void list_note_written(ConsoleCommandList* self, void* console_resource, u64 at, u64 bytes) {
    list_note_written_sync(self, console_resource, at, bytes, D3D12_BARRIER_SYNC_COPY,
                           D3D12_BARRIER_ACCESS_COPY_DEST);
}

// What GPU work wrote in eager units reaches title memory before a bottom-of-pipe write lets the title
// see the work done (gpu/eager_units.h). Recorded whether or not units are eager now: a list may run
// (again) after some are made eager. The pass sets a descriptor heap, root signature and pipeline of its
// own; the list's state is set again for the title's work after it. It runs unpredicated.
static void flush_eager_units(ConsoleCommandList* self) {
    list_flush_eager_marks(self);
    if (self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE || self->type == D3D12_COMMAND_LIST_TYPE_COPY ||
        !gpu_eager_available())
        return;
    ListState& s = self->state;
    if (s.predication)
        self->desktop->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    bool recorded = gpu_eager_record_flush(self->desktop, self->type);
    if (s.predication)
        self->desktop->SetPredication(s.predication, s.predication_offset, s.predication_op);
    if (recorded) {
        list_restore_state(self);
        self->desktop.eager_dirty = false;
        self->eager_flushed_since_work = true;
    }
}

static void write_bottom_of_pipe(ConsoleCommandList* self, u64 dst, u64 value, u32 words) {
    list_end_indirect_batch(self);
    list_flush_eager_marks(self);
    // With nothing recorded since the last signal, what it flushed is all there is.
    bool signal_only = !self->desktop.used && self->work->segment_count > 1 &&
                       self->work->segments[self->work->segment_count - 2].sync == LIST_SYNC_SIGNAL;
    bool already_flushed = self->eager_flushed_since_work && !self->desktop.eager_dirty;
    if (!signal_only && !already_flushed)
        flush_eager_units(self);
    u32 halves[2] = {(u32)value, (u32)(value >> 32)};
    write_values(self, dst, halves, words, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT);
    ID3D12Fence* fence = words == 2 ? console_sync_fence(dst) : nullptr;
    if (fence && list_split(self, LIST_SYNC_SIGNAL, fence, value, 0))
        self->work->segments[self->work->segment_count - 2].signal_only = signal_only;
}

// Top-of-pipe writes have their own bits for clock values (bottom-of-pipe ones: WRITE_BOTTOM_*).
#define WRITE_TOP_GPU_TIMESTAMP       0x4u
#define WRITE_TOP_SYSTEM_TIMESTAMP    0x8u

// A 64-bit write of the GPU timestamp (`system`: the system clock) at `dst` (see gpu/timestamps.h),
// through the page tables and, as other value writes, through a window for the CPU. False (logged
// once) where it can't be recorded: the caller writes the immediate value instead.
static bool write_timestamp(ConsoleCommandList* self, u64 dst, bool system) {
    list_flush_eager_marks(self);
    if (self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
        LOG_W_ONCE("d3d12", "timestamp write in a bundle (desktop bundles have no queries); it writes 0");
        return false;
    }
    GpuAddress a, w;
    bool translated;
    {
        PtTrackedWrites tracked_writes; // title memory gets the value too, as with write_values
        translated = translate(self, dst, 8, GPU_WRITE, &a, true);
    }
    if (!translated)
        return false;
    bool w_ok = gpu_window_translate_escaped(dst, 8, true, &w);
    if (!w_ok)
        gpu_page_tables_note_untracked(dst, 8);
    bool both = w_ok && w.desktop_address != a.desktop_address;
    ID3D12Resource* scratch = nullptr;
    u64 scratch_offset = 0;
    if (system && (!self->allocator || !console_allocator_scratch(self->allocator, 8, &scratch, &scratch_offset)))
        scratch = nullptr; // refused below
    // The conversion is a dispatch, which predication would skip (query resolves aren't predicated): it
    // runs unpredicated, and the title's predication is set again after it.
    ListState& s = self->state;
    bool unpredicate = system && s.predication;
    if (unpredicate)
        self->desktop->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    bool lost;
    bool written = gpu_timestamp_write(self->desktop, self->type, system, a, both ? &w : nullptr, scratch,
                                       scratch_offset, &lost);
    if (!a.permanent && a.buffer)
        a.buffer->Release(); // leases consumed; escaped baselines keep the windows mapped
    if (w_ok && !w.permanent && w.buffer)
        w.buffer->Release();
    if (unpredicate)
        self->desktop->SetPredication(s.predication, s.predication_offset, s.predication_op);
    if (!written)
        return false;
    if (lost) {
        // The conversion set a compute pipeline and signature of its own: the title's are set again.
        s.bound = nullptr;
        s.bound_signature[1] = nullptr;
        s.emitted_user_data[1].valid = false;
        s.root_dirty_mask[1] = ~0ull;
        s.user_data_dirty[1] = true;
    }
    report_counts();
    return true;
}

void WINAPI list_write_32bit_bottom_of_pipe_x(ConsoleCommandList* self, UINT64 dst, UINT value, UINT,
                                              UINT) {
    write_bottom_of_pipe(self, dst, value, 1);
}

static void write_64bit_bottom_of_pipe(ConsoleCommandList* self, u64 dst, u64 value, u32 flags) {
    u32 stamp = flags & (WRITE_BOTTOM_GPU_TIMESTAMP | WRITE_BOTTOM_SYSTEM_TIMESTAMP);
    if (stamp && write_timestamp(self, dst, !(stamp & WRITE_BOTTOM_GPU_TIMESTAMP)))
        return;
    write_bottom_of_pipe(self, dst, value, 2);
}

void WINAPI list_write_64bit_bottom_of_pipe_x(ConsoleCommandList* self, UINT64 dst, UINT64 value, UINT,
                                              UINT flags) {
    write_64bit_bottom_of_pipe(self, dst, value, flags);
}

// The sync flags say which caches and stages to wait for: all of them, on desktop.
static void WINAPI list_write_32bit_bottom_of_pipe_2x(ConsoleCommandList* self, UINT64 dst, UINT value, UINT,
                                                      UINT, UINT) {
    write_bottom_of_pipe(self, dst, value, 1);
}

static void WINAPI list_write_64bit_bottom_of_pipe_2x(ConsoleCommandList* self, UINT64 dst, UINT64 value,
                                                      UINT, UINT, UINT flags) {
    write_64bit_bottom_of_pipe(self, dst, value, flags);
}

// A write once one shader stage of earlier work is done: once all of it is, a little later than the
// console but never early.
static void WINAPI list_write_32bit_bottom_of_shader_x(ConsoleCommandList* self, UINT64 dst, UINT value,
                                                       UINT) {
    write_bottom_of_pipe(self, dst, value, 1);
}

static void WINAPI list_write_32bit_top_of_pipe_x(ConsoleCommandList* self, UINT64 dst, UINT value, UINT) {
    write_values(self, dst, &value, 1, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN);
}

static void WINAPI list_write_64bit_top_of_pipe_x(ConsoleCommandList* self, UINT64 dst, UINT64 value,
                                                  UINT flags) {
    u32 stamp = flags & (WRITE_TOP_GPU_TIMESTAMP | WRITE_TOP_SYSTEM_TIMESTAMP);
    if (stamp && write_timestamp(self, dst, !(stamp & WRITE_TOP_GPU_TIMESTAMP)))
        return;
    u32 halves[2] = {(u32)value, (u32)(value >> 32)};
    write_values(self, dst, halves, 2, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN);
}

static void WINAPI list_write_buffer_immediate(ConsoleCommandList* self, UINT count,
                                               const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER* params,
                                               const D3D12_WRITEBUFFERIMMEDIATE_MODE* modes) {
    for (UINT i = 0; i < count; i++) {
        D3D12_WRITEBUFFERIMMEDIATE_MODE mode = modes ? modes[i] : D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT;
        write_values(self, params[i].Dest, &params[i].Value, 1, mode);
    }
}

// Fills of up to FILL_IMMEDIATE_BYTES are immediate writes, like other value writes. Larger ones write
// the pattern once and then double the filled part with copies inside the destination (each copy
// waits for the one before), so a fill of n bytes takes log2(n / FILL_IMMEDIATE_BYTES) copies.
#define FILL_IMMEDIATE_BYTES 256

static void fill(ConsoleCommandList* self, u64 dst, u64 size, const u32* pattern, u32 pattern_words) {
    list_end_indirect_batch(self);
    list_flush_eager_marks(self);
    u32 values[FILL_IMMEDIATE_BYTES / 4];
    if (size % 4 || dst % 4) {
        LOG_W_ONCE("d3d12", "memory fill of %llu bytes at 0x%llx isn't dword aligned; skipped", size, dst);
        return;
    }
    u64 words = size / 4;
    if (words <= ARRAY_COUNT(values)) {
        for (u64 i = 0; i < words; i++)
            values[i] = pattern[i % pattern_words];
        write_values(self, dst, values, (u32)words, D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT);
        return;
    }
    GpuAddress d;
    if (!translate(self, dst, size, GPU_WRITE, &d,
                   true)) // fill VA baked into recorded copies: escaped disposition
        return;
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[ARRAY_COUNT(values)];
    for (u32 i = 0; i < ARRAY_COUNT(values); i++)
        params[i] = {d.desktop_address + i * 4, pattern[i % pattern_words]};
    self->desktop->WriteBufferImmediate(ARRAY_COUNT(params), params, nullptr);
    // The filled part is always a whole number of patterns (FILL_IMMEDIATE_BYTES and its doublings are
    // multiples of 16 bytes), so each copy continues the pattern in phase.
    for (u64 filled = FILL_IMMEDIATE_BYTES; filled < size; filled *= 2) {
        D3D12_BUFFER_BARRIER dependency = console_fill_dependency(d.buffer, filled == FILL_IMMEDIATE_BYTES);
        D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_BUFFER, 1};
        group.pBufferBarriers = &dependency;
        self->desktop->Barrier(1, &group);
        u64 bytes = filled < size - filled ? filled : size - filled;
        self->desktop->CopyBufferRegion(d.buffer, d.offset + filled, d.buffer, d.offset, bytes);
    }
    if (!d.permanent && d.buffer)
        d.buffer->Release(); // lease consumed; the escaped baseline keeps the window mapped
}

void WINAPI list_fill_32bit_x(ConsoleCommandList* self, UINT64 dst, UINT64 size, UINT value, UINT) {
    fill(self, dst, size, &value, 1);
}

static void WINAPI list_fill_64bit_x(ConsoleCommandList* self, UINT64 dst, UINT64 size, UINT64 value, UINT) {
    u32 halves[2] = {(u32)value, (u32)(value >> 32)};
    fill(self, dst, size, halves, 2);
}

static void WINAPI list_fill_128bit_x(ConsoleCommandList* self, UINT64 dst, UINT64 size, UINT* value, UINT) {
    fill(self, dst, size, value, 4);
}

// --- queries and predication -------------------------------------------------------------------------

// Occlusion queries of a heap with taint bits (hle/d3d12/command_fixups.h).
static bool occlusion_query(const ConsoleQueryHeap* heap, D3D12_QUERY_TYPE type, UINT index) {
    return heap->tainted && index < heap->desc.Count &&
           (type == D3D12_QUERY_TYPE_OCCLUSION || type == D3D12_QUERY_TYPE_BINARY_OCCLUSION);
}

// Queries begun are counted until they end (timestamps only end): the list isn't split meanwhile for
// deferred dispatches. Occlusion queries start untainted and are kept while open, for skip_draw.
static void WINAPI list_begin_query(ConsoleCommandList* self, ConsoleQueryHeap* heap, D3D12_QUERY_TYPE type,
                                    UINT index) {
    if (!heap)
        return;
    self->desktop->BeginQuery(heap->desktop, type, index);
    self->open_queries++;
    if (occlusion_query(heap, type, index)) {
        InterlockedBitTestAndReset(&heap->tainted[index / 32], index % 32);
        if (self->open_occlusion_count < ARRAY_COUNT(self->open_occlusion))
            self->open_occlusion[self->open_occlusion_count++] = {heap, index};
        else
            LOG_W_ONCE("d3d12", "more than %u occlusion queries open at once; skipped draws don't taint the rest",
                       (u32)ARRAY_COUNT(self->open_occlusion));
    }
}

static void WINAPI list_end_query(ConsoleCommandList* self, ConsoleQueryHeap* heap, D3D12_QUERY_TYPE type,
                                  UINT index) {
    if (!heap)
        return;
    self->desktop->EndQuery(heap->desktop, type, index);
    if (type != D3D12_QUERY_TYPE_TIMESTAMP && self->open_queries)
        self->open_queries--;
    for (u32 i = 0; i < self->open_occlusion_count; i++) {
        if (self->open_occlusion[i].heap == heap && self->open_occlusion[i].index == index) {
            self->open_occlusion[i] = self->open_occlusion[--self->open_occlusion_count];
            break;
        }
    }
}

// Tainted occlusion queries resolve as visible (console_visible_query_result): runs of untainted queries
// are resolved, tainted ones written as immediate values (64 bits each), so no write overlaps another.
static void WINAPI list_resolve_query_data(ConsoleCommandList* self, ConsoleQueryHeap* heap,
                                           D3D12_QUERY_TYPE type, UINT start, UINT count, void* dst,
                                           UINT64 dst_offset) {
    ClBucketScope prof_scope(self, CL_PROF_OTHER_CMD);
    list_end_indirect_batch(self);
    u64 dst_off = 0;
    // Occlusion, binary occlusion and timestamp results are 8 bytes each; other kinds count to the end.
    bool eight = type == D3D12_QUERY_TYPE_OCCLUSION || type == D3D12_QUERY_TYPE_BINARY_OCCLUSION ||
                 type == D3D12_QUERY_TYPE_TIMESTAMP;
    u64 bytes = eight ? ((u64)count * 8 ? (u64)count * 8 : 1) : 0;
    ID3D12Resource* d = list_buffer_range(self, dst, dst_offset, bytes, GPU_WRITE, &dst_off);
    if (!heap || !d)
        return;
    if (!count || !occlusion_query(heap, type, start) || start + count > heap->desc.Count) {
        self->desktop->ResolveQueryData(heap->desktop, type, start, count, d, dst_off);
        if (bytes)
            list_note_written(self, dst, dst_offset, bytes);
        else if (count) // results of other sizes: their pages are left lazy
            gpu_page_tables_note_untracked(((ConsoleResource*)dst)->gpu_address + dst_offset, 1);
        return;
    }
    u64 visible = console_visible_query_result(type);
    u64 at = d->GetGPUVirtualAddress() + dst_off;
    for (u32 i = start, end = start + count; i < end;) {
        bool tainted;
        u32 run_end = console_query_run(heap->tainted, i, end, &tainted);
        u64 offset = (u64)(i - start) * 8;
        if (!tainted) {
            self->desktop->ResolveQueryData(heap->desktop, type, i, run_end - i, d, dst_off + offset);
        } else {
            // Batched: while pipelines build, most queries of a resolve can be tainted.
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[64];
            u32 n = 0;
            for (u32 q = i; q < run_end; q++) {
                u64 slot = at + offset + (u64)(q - i) * 8;
                params[n++] = {slot, (u32)visible};
                params[n++] = {slot + 4, (u32)(visible >> 32)};
                if (n == ARRAY_COUNT(params)) {
                    self->desktop->WriteBufferImmediate(n, params, nullptr);
                    n = 0;
                }
            }
            if (n)
                self->desktop->WriteBufferImmediate(n, params, nullptr);
        }
        i = run_end;
    }
    list_note_written_sync(
        self, dst, dst_offset, bytes, D3D12_BARRIER_SYNC_ALL,
        (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS));
    report_counts();
}

static void WINAPI list_set_predication(ConsoleCommandList* self, void* buffer, UINT64 offset,
                                        D3D12_PREDICATION_OP op) {
    list_end_indirect_batch(self);
    list_flush_eager_marks(self);
    ListState& st = self->state;
    u64 pred_off = 0;
    st.predication = list_buffer_range(self, buffer, offset, 8, GPU_READ, &pred_off);
    st.predication_offset = st.predication ? pred_off : 0;
    st.predication_op = op;
    self->desktop->SetPredication(st.predication, st.predication_offset, op);
}

const ConsoleEntry k_list_work_entries[] = {
    CONSOLE_ENTRY(12, list_draw_instanced),
    CONSOLE_ENTRY(13, list_draw_indexed_instanced),
    CONSOLE_ENTRY(14, list_dispatch),
    CONSOLE_ENTRY(15, list_copy_buffer_region),
    CONSOLE_ENTRY(16, list_copy_texture_region),
    CONSOLE_ENTRY(17, list_copy_resource),
    CONSOLE_ENTRY(19, list_resolve_subresource),
    CONSOLE_ENTRY(28, list_begin_query),
    CONSOLE_ENTRY(29, list_end_query),
    CONSOLE_ENTRY(30, list_resolve_query_data),
    CONSOLE_ENTRY(31, list_set_predication),
    CONSOLE_ENTRY(51, list_clear_depth_stencil_view),
    CONSOLE_ENTRY(52, list_clear_render_target_view),
    CONSOLE_ENTRY(53, list_clear_uav_uint),
    CONSOLE_ENTRY(54, list_clear_uav_float),
    CONSOLE_ENTRY(55, list_discard_resource),
    CONSOLE_ENTRY(61, list_execute_indirect),
    CONSOLE_ENTRY(62, list_copy_memory_to_memory_x),
    CONSOLE_ENTRY(63, list_fill_32bit_x),
    CONSOLE_ENTRY(64, list_fill_64bit_x),
    CONSOLE_ENTRY(65, list_fill_128bit_x),
    CONSOLE_ENTRY(71, list_write_32bit_bottom_of_pipe_x),
    CONSOLE_ENTRY(72, list_write_64bit_bottom_of_pipe_x),
    CONSOLE_ENTRY(80, list_dispatch_x),
    CONSOLE_ENTRY(83, list_draw_indexed_x),
    CONSOLE_ENTRY(85, list_copy_texture_region_x),
    CONSOLE_ENTRY(86, list_copy_resource_x),
    CONSOLE_ENTRY(90, list_write_32bit_top_of_pipe_x),
    CONSOLE_ENTRY(91, list_write_64bit_top_of_pipe_x),
    CONSOLE_ENTRY(92, list_write_32bit_bottom_of_shader_x),
    CONSOLE_ENTRY(107, list_atomic_copy_buffer_uint),
    CONSOLE_ENTRY(108, list_atomic_copy_buffer_uint64),
    CONSOLE_ENTRY(111, list_resolve_subresource_region),
    CONSOLE_ENTRY(113, list_write_buffer_immediate),
    CONSOLE_ENTRY(129, list_dispatch_mesh),
    CONSOLE_ENTRY(137, list_write_32bit_bottom_of_pipe_2x),
    CONSOLE_ENTRY(138, list_write_64bit_bottom_of_pipe_2x),
};

const u32 k_list_work_entry_count = ARRAY_COUNT(k_list_work_entries);
