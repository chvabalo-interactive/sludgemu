#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// Writes of render target and depth textures that share tiles (hle/d3d12/target_tiles.h, activation), as
// command lists note them while recording and queues act on them at submission (target_writes.cpp).

struct ConsoleCommandList;
struct ConsoleResource;
struct GpuListPool;

// Subresources of a target texture: mips [first_mip, first_mip + mip_count) of array slices
// [first_slice, first_slice + slice_count) (~0u counts: to the last).
struct TargetRange {
    u32 first_mip;
    u32 mip_count;
    u32 first_slice;
    u32 slice_count;
};

enum TargetWriteKind : u8 {
    TARGET_WRITE_RENDER_TARGET,
    TARGET_WRITE_DEPTH,
    TARGET_WRITE_COPY,
    TARGET_WRITE_RESOLVE,
};

// A write of a target texture a command list recorded.
struct TargetWrite {
    u32 target;  // the texture (target_tiles_id)
    u32 segment; // the part of the list it is in
    TargetRange range;
    D3D12_BARRIER_LAYOUT layout; // the texture is in when written
    TargetWriteKind kind;
    // The texture's first write of `range` in the list, at the start of `segment`: the queue activates the
    // texture before that part where another class owns its tiles.
    bool boundary;
};

// What a recording knows of a target texture range it wrote or set a layout on.
struct TargetSeen {
    u32 target;
    TargetRange range;
    bool writer;  // a render target or depth texture
    bool aliased; // shares tiles with another class (target_tiles_info)
    bool written; // written in the recording
    // Writes the list had noted (target_write_count) at this range's last write that wasn't checked
    // against them: writes noted since may have taken its tiles over.
    u32 mark;
};

// The layout a recording's barriers last left a target texture in.
struct TargetLayout {
    u32 target;
    D3D12_BARRIER_LAYOUT layout;
};

// --- recording ---------------------------------------------------------------------------------------

// A new recording (Reset) / the list goes away.
void list_targets_reset(ConsoleCommandList* list);
void list_targets_free(ConsoleCommandList* list);

// Before a draw: notes the writes of the bound render target and depth views (ListState::targets_pending
// says which haven't been noted since they were bound). May split the list: call before setting anything
// on the desktop list for the draw.
void list_targets_draw(ConsoleCommandList* list);

// Before a clear of the render target or depth view at a console handle.
void list_targets_clear(ConsoleCommandList* list, u64 console_handle, bool depth);

// Before a copy or resolve into `dst` (a console resource; anything but a target texture is ignored):
// subresource `subresource`, or all of them (~0u).
void list_targets_copy(ConsoleCommandList* list, void* dst, u32 subresource, TargetWriteKind kind);

// Before a copy the layer records itself into `dst` (anything but a target texture is ignored) while `dst` is in
// `layout`: subresources `range` (the twin copies of depth textures with UAV access, see depth_twins.h).
void list_targets_layer_copy(ConsoleCommandList* list, const ConsoleResource* dst, const TargetRange& range,
                             D3D12_BARRIER_LAYOUT layout);

// After barriers were recorded: the layouts they leave target textures in, for copies into them.
void list_targets_resource_barriers(ConsoleCommandList* list, u32 count,
                                    const D3D12_RESOURCE_BARRIER* barriers);
void list_targets_barrier_groups(ConsoleCommandList* list, u32 count, const D3D12_BARRIER_GROUP* groups);

// --- submission ------------------------------------------------------------------------------------

// Before part `segment` of `list` goes to the queue (`cursor`: the list's first write not handed on yet, 0
// before its first part): the activation its first writes there need, recorded into a list of `pool`
// (a direct one), closed; nullptr if none is needed. `*entry` is the list's for gpu_list_pool_submitted.
ID3D12CommandList* list_targets_prelude(ConsoleCommandList* list, u32 segment, u32 cursor, GpuListPool* pool,
                                        u64 completed, u32* entry);

// After part `segment` went to the queue (`ran`; false for a part left out, which wrote nothing): its writes
// own their tiles. Moves `*cursor` past them.
void list_targets_after(ConsoleCommandList* list, u32 segment, bool ran, u32* cursor);
