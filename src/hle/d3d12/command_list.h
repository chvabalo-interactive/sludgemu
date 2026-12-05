#pragma once

#include "hle/d3d12/d3d12_objects.h"

// Shared by the command list sources: command_list.cpp (lifetime and state) and
// command_list_work.cpp (draws, dispatches, copies, clears, queries).

// Console-only primitive topology: three corners per rectangle.
#define CONSOLE_TOPOLOGY_RECT_LIST 17

// The desktop handle for a console GPU descriptor handle in one of the list's bound heaps.
bool list_gpu_descriptor(const ConsoleCommandList* list, u64 handle, D3D12_GPU_DESCRIPTOR_HANDLE* out);

// The desktop CPU-only handle for `count` console descriptors starting at `handle`.
// A console shader-visible descriptor's index in the bound heaps (desktop and console heaps match).
bool list_descriptor_index(const ConsoleCommandList* list, u64 handle, u32* out);
// Root arguments as the desktop list gets them before a draw or dispatch: the user data image translated
// shaders read (root constants: root arguments where the console puts them in user SGPRs, descriptor
// tables as byte offsets into the desktop heaps) and root views (root descriptors, the descriptor
// shadow, the address directory and its miss record).
struct UserData {
    bool valid; // the root signature has a desktop one; nothing is set otherwise
    u8 image_dwords;
    u8 view_count;
    u32 image[64];
    struct View {
        u8 parameter; // desktop root parameter
        bool unordered;
        u64 address;
    } views[ROOT_MAX_PARAMETERS + 3];
};

// The list's root arguments for draws (`graphics`) or dispatches, as they are now. Places and mirrors the
// tables they name, and notes them for mirroring again at submission.
void list_build_user_data(ConsoleCommandList* self, bool graphics, UserData* out);
// Sets `u` on `list`, for draws or dispatches.
void list_emit_user_data(ID3D12GraphicsCommandList8* list, bool graphics, const UserData& u);
// Root arguments to the desktop list as user data, if they changed.
void list_flush_user_data(ConsoleCommandList* self, bool graphics);
bool list_cpu_descriptor(u64 handle, u32 count, D3D12_CPU_DESCRIPTOR_HANDLE* out);

// The desktop resource behind a console resource and where the console resource starts in it.
ID3D12Resource* list_resource(void* console_resource, u64* offset, GpuAccess access);

// Ends the current desktop list and continues on a new one with the same state; `sync` happens
// between the two on the queue. False (and the sync is lost) if the list can't be split.
// `counter`: for waits on a title counter (see console_sync_fence), its address; otherwise 0.
bool list_split(ConsoleCommandList* list, ListSyncKind sync, ID3D12Fence* fence, u64 value, u64 counter);

// Ends the current desktop list and continues on a new one with the same state, with nothing between the
// two on the queue but what the first writes of target textures in the new one need (target_writes.h).
// False if the list can't be split.
bool list_split_targets(ConsoleCommandList* list);

// The same around a dispatch whose pipeline is still being made: the queue runs `work` between the two
// parts once it is (hle/d3d12/deferred_dispatch.h). Takes over the caller's reference to `work`, released
// if the list can't be split (false: the dispatch is lost, as a sync of list_split would be).
bool list_split_deferred(ConsoleCommandList* list, DeferredDispatch* work);

// Ends the list's open batch of indirect record checks (see list_execute_indirect): the next
// ExecuteIndirect starts a new one. Called before anything that could change what indirect records hold
// once it runs (title barriers, memory writes, predication, external work); a new desktop list part
// starts without one.
inline void list_end_indirect_batch(ConsoleCommandList* list) {
    list->indirect_batch.table = nullptr;
}

// State of command_list_x.cpp (shading rates, sample positions, view instancing, stream output) on a
// fresh desktop list.
void list_apply_x_state(ConsoleCommandList* list);

// What the desktop GPU supports of command_list_x.cpp's state; once, with the list table.
void console_command_list_x_init();

// Reapplies the list's tracked desktop state after external work (e.g. FidelityFX) records directly
// to `list->desktop`.
void list_restore_state(ConsoleCommandList* list);

extern const ConsoleEntry k_list_work_entries[];
extern const u32 k_list_work_entry_count;
extern const ConsoleEntry k_list_x_entries[];
extern const u32 k_list_x_entry_count;
