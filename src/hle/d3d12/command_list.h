#pragma once

#include "hle/d3d12/d3d12_objects.h"
#include <string.h>

// Shared by the command list sources: command_list.cpp (lifetime and state) and
// command_list_work.cpp (draws, dispatches, copies, clears, queries).

// Console-only primitive topology: three corners per rectangle.
#define CONSOLE_TOPOLOGY_RECT_LIST 17

// The desktop handle for a console GPU descriptor handle, whose heap is bound on the desktop list.
bool list_gpu_descriptor(ConsoleCommandList* self, u64 handle, D3D12_GPU_DESCRIPTOR_HANDLE* out);

// Before a draw (`graphics`) or dispatch: binds the heaps holding the tables its programs read. Console
// tables work whichever heaps are bound, desktop ones only in those. The title's own heaps stay for
// work without tables, which can index them. False when the tables are in more heaps than desktop lists
// can have bound: the work is skipped.
bool list_bind_table_heaps(ConsoleCommandList* self, bool graphics);

// The list's root arguments for draws (`graphics`) or dispatches, as they are now. Places and mirrors the
// tables they name, and notes them for mirroring again at submission.
void list_build_user_data(ConsoleCommandList* self, bool graphics, UserData* out);
// Sets `u` on `list`, for draws or dispatches.
void list_emit_user_data(ID3D12GraphicsCommandList8* list, bool graphics, const UserData& u);
// Root arguments to the desktop list as user data, if they changed.
void list_flush_user_data(ConsoleCommandList* self, bool graphics);
// Volatile descriptors require a choice on every submission, not just at recording time.
// Compare the exact marker (or native descriptor) including the bounds, not a hash.
struct BindingSnapshot {
    ConsolePipelineState* child; // owned transitively by the referenced generic PSO
    u32 bias[SHADER_ROOT_DWORDS / 8];
    PipelineVariant* variant;
    u32 generation;
    u64 mapping_epoch;
    u32 count;
    u64 values[SHADER_ROOT_DWORDS];
    struct Slot { const u8* location; u8 bytes[16]; };
    // Only the marker or native descriptor occupies these 16 bytes. The tail belongs to the title.
    Slot* slots;
};
bool list_resolve_bindings(ConsoleCommandList* self, ConsolePipelineState* child, BindingSnapshot* out,
                           bool can_defer);
inline bool bindings_match(const BindingSnapshot& b, u32 generation, u64 mapping_epoch) {
    if (b.generation != generation || (b.mapping_epoch && b.mapping_epoch != mapping_epoch))
        return false;
    for (u32 i = 0; i < b.count; i++) {
        const auto& slot = b.slots[i];
        if (memcmp(slot.location, slot.bytes, sizeof(slot.bytes)))
            return false;
    }
    return true;
}
bool list_bindings_current(const BindingSnapshot& snapshot);
void list_emit_bindings(ID3D12GraphicsCommandList8* list, const ConsolePipelineState* child,
                        const BindingSnapshot& snapshot);
// The desktop CPU-only handle for `count` console descriptors starting at `handle`.
bool list_cpu_descriptor(u64 handle, u32 count, D3D12_CPU_DESCRIPTOR_HANDLE* out);

// Translates a title GPU address range to a desktop GPU virtual address using the list's window span cache,
// for views the desktop bounds to exactly that range (index and vertex buffers).
u64 list_translate_address(ConsoleCommandList* list, u64 address, u64 size, GpuAccess access);

// Translates [address, address + size) for a command list recording, acquiring an allocator-owned
// page-table pin when served by page tables (falling back to sticky route_pin only without an allocator).
// `bounded`: the desktop work recorded with the result reaches that range and nothing more of its pages
// (see gpu_translate).
bool list_translate_gpu(ConsoleCommandList* self, u64 address, u64 size, GpuAccess access, GpuAddress* out,
                        bool escape_window, bool reads_window = false, bool bounded = false);
bool list_translate_gpu_address(ConsoleCommandList* self, u64 address, u64 size, GpuAccess access,
                                u64* desktop_address, bool bounded = false);

// The desktop resource behind a console resource and where the console resource starts in it.
ID3D12Resource* list_resource(void* console_resource, u64* offset, GpuAccess access);
// Translates [`at`, `at` + `size`) of a console buffer for `access`, setting `*out_offset` to the byte
// offset of `at` within the returned desktop buffer (`size == 0` translates through the end of the buffer).
// Non-buffer resources fall back to `list_resource`.
// Records a strong reference on the current segment (deduped); cowardly no-op without a live segment.
void list_segment_note_ref(ConsoleCommandList* self, IUnknown* object);

// A copy or resolve just recorded wrote `bytes` at `at` in buffer `console_resource`: noted for eager
// units (gpu/eager_units.h).
void list_note_written(ConsoleCommandList* self, void* console_resource, u64 at, u64 bytes);
// The same for `bytes` of title memory at title GPU address `address`, written by a pass of our own
// recorded just before. The list's compute bindings are set again for the title's next work.
void list_note_written_at(ConsoleCommandList* self, u64 address, u64 bytes);
// GPU writes through a buffer range: noted by the caller with list_note_written after recording them.
ID3D12Resource* list_buffer_range(ConsoleCommandList* self, void* console_resource, u64 at, u64 size,
                                  GpuAccess access, u64* out_offset, u64* out_gpu_va = nullptr);

// Ends the current desktop list and continues on a new one with the same state; `sync` happens
// between the two on the queue. False (and the sync is lost) if the list can't be split.
// `counter`: for waits on a title counter (see console_sync_fence), its address; otherwise 0.
bool list_split(ConsoleCommandList* list, ListSyncKind sync, ID3D12Fence* fence, u64 value, u64 counter);

// The same around a dispatch whose pipeline is still being made: the queue runs `work` between the two
// parts once it is (hle/d3d12/deferred_dispatch.h). Takes over the caller's reference to `work`, released
// if the list can't be split (false: the dispatch is lost, as a sync of list_split would be).
bool list_split_deferred(ConsoleCommandList* list, DeferredDispatch* work);

// Ends the list's open batch of indirect record checks (see list_execute_indirect): the next
// ExecuteIndirect starts a new one. Called before anything that could change what indirect records hold
// once it runs (title barriers, memory writes, predication, external work); a new desktop list part
// starts without one.
inline void list_end_indirect_batch(ConsoleCommandList* list) {
    if (list->indirect_batch.table) {
        if (list->indirect_batch.pending_count) {
            gpu_indirect_check_batch_note(list->indirect_batch.pending_count);
            list->indirect_batch.pending_count = 0;
        }
        list->indirect_batch.table = nullptr;
    }
}

// State of command_list_x.cpp (shading rates, sample positions, view instancing, stream output) on a
// fresh desktop list.
void list_apply_x_state(ConsoleCommandList* list);

// What the desktop GPU supports of command_list_x.cpp's state; once, with the list table.
void console_command_list_x_init();

// Reapplies the list's tracked desktop state after external work (e.g. FidelityFX) records directly
// to `list->desktop`.
void list_restore_state(ConsoleCommandList* list);

// Entries the Direct3D 11 layer (hle/d3d11) records with. Views are console descriptor handles.
void WINAPI list_clear_depth_stencil_view(ConsoleCommandList* self, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                          D3D12_CLEAR_FLAGS flags, FLOAT depth, UINT8 stencil, UINT count,
                                          const D3D12_RECT* rects);
void WINAPI list_clear_render_target_view(ConsoleCommandList* self, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                          const FLOAT color[4], UINT count, const D3D12_RECT* rects);
void WINAPI list_write_32bit_bottom_of_pipe_x(ConsoleCommandList* self, UINT64 dst, UINT value, UINT sync,
                                              UINT flags);
// Flags of 64-bit bottom-of-pipe writes asking for a clock value in place of the immediate one (which titles
// pass as 0).
#define WRITE_BOTTOM_GPU_TIMESTAMP    0x1u
#define WRITE_BOTTOM_SYSTEM_TIMESTAMP 0x2u
void WINAPI list_write_64bit_bottom_of_pipe_x(ConsoleCommandList* self, UINT64 dst, UINT64 value, UINT sync,
                                              UINT flags);
void WINAPI list_copy_memory_to_memory_x(ConsoleCommandList* self, UINT64 dst, UINT64 src, UINT64 size,
                                         UINT flags);
void WINAPI list_fill_32bit_x(ConsoleCommandList* self, UINT64 dst, UINT64 size, UINT value, UINT flags);
void WINAPI list_om_set_render_targets(ConsoleCommandList* self, UINT count,
                                       const D3D12_CPU_DESCRIPTOR_HANDLE* targets, BOOL single_range,
                                       const D3D12_CPU_DESCRIPTOR_HANDLE* depth);
void WINAPI list_copy_texture_region(ConsoleCommandList* self, const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x,
                                     UINT y, UINT z, const D3D12_TEXTURE_COPY_LOCATION* src,
                                     const D3D12_BOX* box);
// Copies `data` into a region of a texture's subresource (`box`: all of it if null) when the list gets there.
void list_update_texture(ConsoleCommandList* self, ConsoleResource* dst, u32 subresource,
                         const D3D12_BOX* box, const void* data, u32 row_pitch, u32 slice_pitch);
void WINAPI list_copy_resource(ConsoleCommandList* self, void* dst, void* src);
void WINAPI list_resolve_subresource(ConsoleCommandList* self, void* dst, UINT dst_subresource, void* src,
                                     UINT src_subresource, DXGI_FORMAT format);
// The desktop address of title memory at `address` for a view that states no size, such as root descriptors:
// it reaches as far as the title's memory goes, up to a constant buffer's largest size (`constants`) or
// ROOT_VIEW_REACH. 0 (logged) outside of GPU-visible memory.
#define ROOT_VIEW_REACH MiB(4)
u64 list_root_view_address(ConsoleCommandList* self, u64 address, GpuAccess access, bool constants = false);
// Views without a size may reach further into [address, address + size) than before.
void console_root_views_changed(u64 address, u64 size);

extern const ConsoleEntry k_list_work_entries[];
extern const u32 k_list_work_entry_count;
extern const ConsoleEntry k_list_x_entries[];
extern const u32 k_list_x_entry_count;
