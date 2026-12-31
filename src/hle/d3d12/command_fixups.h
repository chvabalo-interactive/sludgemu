#pragma once

#include <windows.h>
#include <d3d12.h>
#include <string.h>

#include "common/types.h"

// Console command arguments desktop D3D12 takes differently: the decisions alone, without console objects,
// so tests run them. command_list.cpp, command_list_work.cpp and views.cpp apply them.

// --- cache and pipeline syncs ------------------------------------------------------------------------

// Whether console sync flags (SyncTopOfPipeX / SyncBottomOfPipeX) ask for something a desktop barrier
// does. Pure shader partial flushes have a known producer; other waits retain full scope:
// - waits for earlier work (shader stage partial flushes, idle, colour/depth data and metadata flushes,
//   stream-out flushes) order it before later work;
// - write-backs and invalidations of data caches (shader caches at every level, render-backend
//   coherency) make earlier writes visible to later reads, which titles pair with a wait they did before;
// - command processor syncs (prefetch parser with micro engine, CP DMA) order front-end memory reads
//   (indirect arguments, predication) after earlier writes.
// Instruction cache invalidation changes nothing on desktop (translated programs never come from GPU
// writes), and the range/margin/volatile bits only narrow other cache operations.
bool console_sync_needs_barrier(u32 sync_flags);
// The same for FlushPipelineX's flush flags: there the instruction cache invalidation and the engine
// selectors (which command processor engine runs the flush) do nothing on desktop.
bool console_flush_needs_barrier(u32 flush_flags);
D3D12_BARRIER_SYNC console_partial_producers(u32 flags, bool flush, D3D12_COMMAND_LIST_TYPE type);

// Adjacent identical global barriers in one call have no work between them.
// A resource group breaks the run; split endpoints must always survive.
inline bool console_duplicate_global(const D3D12_GLOBAL_BARRIER& a, const D3D12_GLOBAL_BARRIER& b) {
    return !memcmp(&a, &b, sizeof(a)) && !((a.SyncBefore | a.SyncAfter) & D3D12_BARRIER_SYNC_SPLIT);
}

// Global-only streams can compact before batching. Mixed calls emit globals before
// resources in each batch, so even elided globals must occupy their original slots.
struct GlobalBarrierRun {
    const D3D12_GLOBAL_BARRIER* previous;
    u32 slots;

    enum Action { SKIP, APPEND, FLUSH_AND_APPEND };

    Action push(const D3D12_GLOBAL_BARRIER& current, bool globals_only, bool first, u32 capacity) {
        bool full = slots == capacity;
        if (!globals_only && (first || full))
            previous = nullptr;
        if (previous && console_duplicate_global(*previous, current)) {
            if (!globals_only)
                slots++;
            return SKIP;
        }
        previous = &current;
        slots = full ? 1 : slots + 1;
        return full ? FLUSH_AND_APPEND : APPEND;
    }
};

// Map a legacy or enhanced split onto a single desktop texture. False skips a begin
// whose transition must instead happen whole at the end.
bool console_texture_split(D3D12_TEXTURE_BARRIER* b, D3D12_RESOURCE_BARRIER_FLAGS flags,
                           bool translated_backing, D3D12_RESOURCE_FLAGS resource_flags);
D3D12_BUFFER_BARRIER console_fill_dependency(ID3D12Resource* buffer, bool immediate);

// Normalizes desktop sync masks after widening accesses for our translated commands. A deliberate
// NONE/NO_ACCESS pair, e.g. at a submission boundary, remains intact.
D3D12_BARRIER_SYNC console_barrier_sync(D3D12_BARRIER_SYNC sync, D3D12_BARRIER_ACCESS access);
// The sync of a texture transition. The state bits only a buffer can be in are dropped before the sync
// is derived: a texture transition that names one would wait for a stage no texture access can use
// (index input, indirect execution), which desktop refuses along with the whole command list. The
// access and layout sides are unaffected, as are buffer transitions and compute lists' sync masks.
D3D12_BARRIER_SYNC console_barrier_texture_state_sync(u32 state, D3D12_COMMAND_LIST_TYPE list_type);
// An injected texture read follows in this submission, so its preceding barrier can't promise NONE.
void console_barrier_before_injected_read(D3D12_TEXTURE_BARRIER* barrier);
// Layout- and queue-scoped sync and access for replacing NONE on a texture barrier without widening
// every layout to SYNC_ALL / ACCESS_COMMON. UNDEFINED and COMMON still widen to SYNC_ALL to preserve
// aliased-memory ordering.
void console_barrier_layout_scope(D3D12_BARRIER_LAYOUT layout, D3D12_COMMAND_LIST_TYPE list_type,
                                  bool allow_depth_stencil, D3D12_BARRIER_SYNC* sync,
                                  D3D12_BARRIER_ACCESS* access);
// Stage-accurate desktop barrier sync for a legacy console resource state on `list_type`.
D3D12_BARRIER_SYNC console_barrier_state_sync(u32 state, D3D12_COMMAND_LIST_TYPE list_type);
// Narrowed UAV barrier sync scope valid for `list_type`.
D3D12_BARRIER_SYNC console_barrier_uav_sync(D3D12_COMMAND_LIST_TYPE list_type);
// True when an enhanced barrier access mask names only non-empty read-only accesses (no writes,
// neither COMMON nor NO_ACCESS).
bool console_barrier_is_read_only_buffer(D3D12_BARRIER_ACCESS access);
bool console_barrier_is_read_only_texture(D3D12_BARRIER_ACCESS access);
// True when a barrier between these layouts ends a pass that wrote the texture and keeps what it wrote: it
// leaves a layout work writes in for one it doesn't (copies and resolves included: titles copy targets into
// textures the CPU reads). A texture only unordered access and the CPU reach never needs another layout, so
// with `cpu_reads` a barrier from the unordered access layout to itself ends a pass too.
bool console_barrier_ends_write(D3D12_BARRIER_LAYOUT before, D3D12_BARRIER_LAYOUT after, bool cpu_reads);

// --- depth-stencil clears ----------------------------------------------------------------------------

// The desktop flags of a console ClearDepthStencilView: depth and stencil; console-only bits above them
// tune how the console clears. 0: nothing to clear (desktop refuses a clear without flags).
D3D12_CLEAR_FLAGS console_clear_flags(u32 flags);

// --- samplers ----------------------------------------------------------------------------------------

// Makes a sampler description from a title valid for desktop D3D12, which removes the device for invalid
// ones where console hardware takes any bits:
// - anisotropic filters with point mip filtering only where the device has them (`aniso_point_mip`,
//   D3D12 OPTIONS19); elsewhere they filter mips linearly, the closest look;
// - filters without comparison get comparison function NEVER, whatever the title left there (console
//   samplers carry one for comparison instructions only; desktop validates it);
// - NaN LOD limits become the widest range, infinite ones the largest finite values, and the largest mip
//   is never below the smallest;
// - the mip LOD bias stays within desktop limits (NaN: none);
// - the anisotropy is 1 to 16.
void console_sanitize_sampler(D3D12_SAMPLER_DESC2* d, bool aniso_point_mip);

// --- occlusion queries around skipped draws ----------------------------------------------------------

// Occlusion queries open while the recording skipped a draw (its pipeline was still building or can't
// be made) count fewer samples than the console would: objects tested that way would vanish while
// pipelines build. Such queries are tainted, and resolve to this instead of their result: an occlusion
// query to more samples than any target has (visible), a binary one to 1.
u64 console_visible_query_result(D3D12_QUERY_TYPE type);

// Taint bits, a bit per query in words of 32. The end of the run of queries starting at `at` (before
// `end`) that are all tainted or all not, and which (`*tainted`).
u32 console_query_run(const volatile long* bits, u32 at, u32 end, bool* tainted);
