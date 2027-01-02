// Console barriers on desktop enhanced barriers.

#include "hle/d3d12/barriers.h"

#include <intrin.h>

#include "hle/d3d12/depth_twins.h"
#include "hle/d3d12/texture_sync.h"

#include "common/log.h"
#include "gpu/console_layout.h"
#include "gpu/depth_plane_pass.h"
#include "gpu/formats.h"
#include "gpu/gpu.h"
#include "gpu/frame_dump.h"
#include "gpu/pix_events.h"
#include "hle/d3d12/target_readback.h"
#include "hle/d3d12/target_tiles.h"
#include "hle/d3d12/views.h"
#include "gpu/shader_programs.h"
#include "hle/d3d12/command_list.h"
#include "hle/d3d12/command_fixups.h"


// Console resource states that desktop D3D12 doesn't have.
#define CONSOLE_STATE_PRESENT       0x00100000u // desktop: COMMON
#define CONSOLE_STATE_PRESERVE_MASK 0x7e000000u // keep console compression metadata as is

// Barriers recorded per desktop Barrier call; longer lists are split.
// Sized to keep BarrierBatch and EnhancedBarrierBatch well below a 4 KiB stack page (zero __chkstk).
#define BARRIER_BATCH_GLOBAL  8
#define BARRIER_BATCH_BUFFER  24
#define BARRIER_BATCH_TEXTURE 32

// Accesses that apply to textures and to buffers.
static const u32 k_texture_access =
    D3D12_BARRIER_ACCESS_RENDER_TARGET | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS |
    D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ |
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_COPY_SOURCE |
    D3D12_BARRIER_ACCESS_RESOLVE_DEST | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE |
    D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE;
static const u32 k_buffer_access = D3D12_BARRIER_ACCESS_VERTEX_BUFFER | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER |
                                   D3D12_BARRIER_ACCESS_INDEX_BUFFER | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS |
                                   D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_STREAM_OUTPUT |
                                   D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT | D3D12_BARRIER_ACCESS_COPY_DEST |
                                   D3D12_BARRIER_ACCESS_COPY_SOURCE |
                                   D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ |
                                   D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE;
static const u32 k_buffer_write_access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS |
                                         D3D12_BARRIER_ACCESS_STREAM_OUTPUT | D3D12_BARRIER_ACCESS_COPY_DEST |
                                         D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE;

// The desktop part of a console state; the console's present state is desktop's common state.
static u32 desktop_state(u32 state) {
    state &= ~CONSOLE_STATE_PRESERVE_MASK;
    if (state & CONSOLE_STATE_PRESENT)
        return D3D12_RESOURCE_STATE_COMMON;
    return state;
}

#define CONSOLE_LAYOUT_PRESENT                                            31
#define CONSOLE_LAYOUT_DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE 32

D3D12_BARRIER_LAYOUT console_desktop_layout(u32 layout) {
    if (layout == CONSOLE_LAYOUT_PRESENT)
        return D3D12_BARRIER_LAYOUT_PRESENT;
    if (layout == CONSOLE_LAYOUT_DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE)
        return D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE;
    return (D3D12_BARRIER_LAYOUT)layout;
}

// Titles name the shader read layouts interchangeably: one list leaves a texture in the direct queue's generic
// read layout and the next names it as coming from the shader resource layout, within one submission. Console
// barriers take that; desktop ones must name the layout a texture is in. So all of them are one desktop layout
// allowing every access they do (shader reads, copies from, and depth reads of depth textures): the generic read
// layout, or for depth textures the direct queue's one, the only read layout with depth reads (which only
// direct queues do).
static bool shader_read_layout(D3D12_BARRIER_LAYOUT layout) {
    switch (layout) {
    case D3D12_BARRIER_LAYOUT_GENERIC_READ:
    case D3D12_BARRIER_LAYOUT_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE:
        return true;
    default:
        return false;
    }
}

D3D12_BARRIER_LAYOUT console_texture_layout(const ConsoleResource* r, D3D12_BARRIER_LAYOUT layout) {
    if (r->sync_tracks)
        return D3D12_BARRIER_LAYOUT_COMMON; // contents come from title memory (texture_sync.h)
    if (shader_read_layout(layout)) {
        bool depth = r->desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        return depth ? D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ : D3D12_BARRIER_LAYOUT_GENERIC_READ;
    }
    if (!r->loses_uav)
        return layout;
    switch (layout) {
    case D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS:
        return D3D12_BARRIER_LAYOUT_COMMON;
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS:
        return D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON;
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS:
        return D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON;
    default:
        return layout;
    }
}

// The accesses a texture's desktop counterpart can have.
static inline D3D12_BARRIER_ACCESS texture_access(const ConsoleResource* r, u32 access) {
    if (r->loses_uav)
        access &= ~(u32)D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    if (r->sync_tracks) // stays in the common layout: resolves into it change that themselves
        access &= ~(u32)(D3D12_BARRIER_ACCESS_RESOLVE_DEST | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE);
    return (D3D12_BARRIER_ACCESS)access;
}

static inline ID3D12Resource* texture_desktop(ConsoleResource* r) {
    ID3D12Resource* texture = *(ID3D12Resource* volatile*)&r->texture;
    _ReadBarrier();
    if (texture)
        return texture;
    u64 offset;
    return console_resource_desktop(r, &offset, GPU_READ);
}

D3D12_BARRIER_LAYOUT console_layout_from_state(u32 state) {
    const u32 shader_read =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    state = desktop_state(state);
    if (state == D3D12_RESOURCE_STATE_COMMON)
        return D3D12_BARRIER_LAYOUT_COMMON;
    // Writable states stand alone.
    if (state & D3D12_RESOURCE_STATE_RENDER_TARGET)
        return D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    if (state & D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
        return D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    if (state & D3D12_RESOURCE_STATE_DEPTH_WRITE)
        return D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE;
    if (state & D3D12_RESOURCE_STATE_COPY_DEST)
        return D3D12_BARRIER_LAYOUT_COPY_DEST;
    if (state & D3D12_RESOURCE_STATE_RESOLVE_DEST)
        return D3D12_BARRIER_LAYOUT_RESOLVE_DEST;
    // Read states can combine. Desktop's depth read layout allows no other access: with shader or copy reads
    // depth is read in the generic read layout.
    if (state == D3D12_RESOURCE_STATE_DEPTH_READ)
        return D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ;
    if (state == D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE)
        return D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE;
    if ((state & ~shader_read) == 0)
        return D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    if (state == D3D12_RESOURCE_STATE_COPY_SOURCE)
        return D3D12_BARRIER_LAYOUT_COPY_SOURCE;
    if (state == D3D12_RESOURCE_STATE_RESOLVE_SOURCE)
        return D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE;
    return D3D12_BARRIER_LAYOUT_GENERIC_READ;
}

// Every access a state allows, before narrowing to what a resource type can do.
static u32 access_from_state(u32 state) {
    if (!state)
        return 0;
    u32 access = 0;
    if (state & D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)
        access |= D3D12_BARRIER_ACCESS_VERTEX_BUFFER | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER;
    if (state & D3D12_RESOURCE_STATE_INDEX_BUFFER)
        access |= D3D12_BARRIER_ACCESS_INDEX_BUFFER;
    if (state & D3D12_RESOURCE_STATE_RENDER_TARGET)
        access |= D3D12_BARRIER_ACCESS_RENDER_TARGET;
    if (state & D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
        access |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    if (state & D3D12_RESOURCE_STATE_DEPTH_WRITE)
        access |= D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE;
    if (state & D3D12_RESOURCE_STATE_DEPTH_READ)
        access |= D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ;
    if (state & (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE))
        access |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    if (state & D3D12_RESOURCE_STATE_STREAM_OUT)
        access |= D3D12_BARRIER_ACCESS_STREAM_OUTPUT;
    if (state & D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)
        access |= D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT;
    if (state & D3D12_RESOURCE_STATE_COPY_DEST)
        access |= D3D12_BARRIER_ACCESS_COPY_DEST;
    if (state & D3D12_RESOURCE_STATE_COPY_SOURCE)
        access |= D3D12_BARRIER_ACCESS_COPY_SOURCE;
    if (state & D3D12_RESOURCE_STATE_RESOLVE_DEST)
        access |= D3D12_BARRIER_ACCESS_RESOLVE_DEST;
    if (state & D3D12_RESOURCE_STATE_RESOLVE_SOURCE)
        access |= D3D12_BARRIER_ACCESS_RESOLVE_SOURCE;
    if (state & D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)
        access |= D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ |
                  D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE;
    if (state & D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE)
        access |= D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE;
    return access;
}

// Common state (and anything with no access this resource type has) allows every compatible access. Copy
// lists can only name copies: what other queues do in the state is ordered with them by fences.
static D3D12_BARRIER_ACCESS narrowed_access(u32 state, u32 allowed, D3D12_COMMAND_LIST_TYPE list_type) {
    if (list_type == D3D12_COMMAND_LIST_TYPE_COPY)
        allowed &= D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_COPY_SOURCE;
    u32 access = access_from_state(desktop_state(state)) & allowed;
    return access ? (D3D12_BARRIER_ACCESS)access : D3D12_BARRIER_ACCESS_COMMON;
}

// Indirect arguments are read twice on desktop: by the record check's compute shader
// (gpu/indirect_check.h), then by ExecuteIndirect. Barriers handing memory to indirect argument reads hand
// it to the check as well. Barriers after the reads need nothing more: the check's own barrier orders it
// before ExecuteIndirect, which they wait for.
// Predication reads share both bits with indirect argument reads, so its barriers get the check's access
// too (unneeded, harmless). COMMON access (every access, 0) needs only the compute sync.
static void add_indirect_check_reads(D3D12_BARRIER_SYNC* sync, D3D12_BARRIER_ACCESS* access) {
    u32 a = (u32)*access, s = (u32)*sync;
    bool common = a == D3D12_BARRIER_ACCESS_COMMON;
    if ((!common && !(a & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT)) || (a & D3D12_BARRIER_ACCESS_NO_ACCESS))
        return;
    if (!(s & D3D12_BARRIER_SYNC_ALL)) {
        if (!(s & D3D12_BARRIER_SYNC_EXECUTE_INDIRECT))
            return;
        *sync = (D3D12_BARRIER_SYNC)(s | D3D12_BARRIER_SYNC_COMPUTE_SHADING);
    }
    if (!common)
        *access = (D3D12_BARRIER_ACCESS)(a | D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
}

// Translated programs read buffers through unordered access views, whatever view the title made (see
// BufferViewPlan in descriptor_shadow.h): barriers handing buffer memory to shader reads or constant
// buffer reads, or taking it from them, name unordered access as well. Buffers have no layouts, so this only
// adds the caches those reads use. Global barriers cover buffers too.
static D3D12_BARRIER_ACCESS with_buffer_view_reads(D3D12_BARRIER_ACCESS access) {
    u32 a = (u32)access;
    if ((a & (D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER)) &&
        !(a & D3D12_BARRIER_ACCESS_NO_ACCESS))
        a |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    return (D3D12_BARRIER_ACCESS)a;
}

// --- depth textures with UAV access ---------------------------------------------------------------------
//
// Their title barriers also keep their twins current (see depth_twins.h): a barrier leaving or entering an
// unordered access layout is recorded as barriers taking both sides to their copy layouts, the copy, and
// barriers taking both on to where the title's barrier leaves the texture. Keep each copy between its
// barriers, before translating the next title barrier. A depth-stencil texture's planes go
// through a buffer, and a depth plane no colour format copies to is drawn from its twin (depth_plane_pass.h).

struct TwinCopy {
    ConsoleResource* r;
    ID3D12Resource* depth;
    ID3D12Resource* twin;    // of the depth texture, or of its depth plane
    ID3D12Resource* stencil; // of its stencil plane, when the barrier takes it (nullptr: not)
    DepthTwinCopy copy;
    DepthTwinRange range;
    u32 mips;
    D3D12_TEXTURE_BARRIER after[3];
    u32 after_count;
};


// The desktop barriers recorded for a title barrier on texture `r` from console layout `before` to `after`
// (desktop values, as the title named them), as translated for its desktop texture (`mapped`): written to
// `out` (returns how many, 1 or 2), and the copy to record after them (copy->copy: NONE for none).
static u32 twin_barriers(ConsoleResource* r, D3D12_BARRIER_LAYOUT before, D3D12_BARRIER_LAYOUT after,
                         const D3D12_TEXTURE_BARRIER& mapped, D3D12_TEXTURE_BARRIER out[3], TwinCopy* copy) {
    copy->copy = DEPTH_TWIN_COPY_NONE;
    out[0] = mapped;
    if (!r->loses_uav)
        return 1;
    DepthTwinPlan plan = depth_twin_plan(before, after, (u32)mapped.Flags);
    if (!plan.from_uav && !plan.to_uav)
        return 1;
    // A twin made now holds nothing yet, so leaving UAV access copies only from one that exists; entering it
    // makes one, which gets the depth texture's contents (or none: undefined ones).
    ID3D12Resource* twin = plan.copy == DEPTH_TWIN_COPY_TO_DEPTH ? r->depth_twin : console_depth_twin(r);
    if (!twin)
        return 1;
    D3D12_RESOURCE_DESC d = twin->GetDesc();
    DepthTwinRange range;
    if (!depth_twin_range(mapped.Subresources, d.MipLevels, d.DepthOrArraySize, &range)) {
        if (r->stencil_twin)
            LOG_W_ONCE("d3d12", "a barrier takes the stencil plane alone of a depth-stencil texture with UAV "
                                "access into or out of UAV access: its twin isn't kept current");
        return 1;
    }
    ID3D12Resource* stencil = depth_twin_range_takes_stencil(mapped.Subresources) ? r->stencil_twin : nullptr;
    DepthTwinBarriers b;
    depth_twin_barriers(plan, mapped, twin, stencil, range, &b);
    for (u32 i = 0; i < b.before_count; i++)
        out[i] = b.before[i];
    if (plan.copy != DEPTH_TWIN_COPY_NONE) {
        copy->r = r;
        copy->depth = mapped.pResource;
        copy->twin = twin;
        copy->stencil = stencil;
        copy->copy = plan.copy;
        copy->range = range;
        copy->mips = d.MipLevels;
        copy->after_count = b.after_count;
        for (u32 i = 0; i < b.after_count; i++)
            copy->after[i] = b.after[i];
    }
    return b.before_count;
}

static void buffer_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* buffer, D3D12_BARRIER_SYNC sync_before,
                           D3D12_BARRIER_ACCESS access_before, D3D12_BARRIER_SYNC sync_after,
                           D3D12_BARRIER_ACCESS access_after) {
    D3D12_BUFFER_BARRIER b = {sync_before, sync_after, access_before, access_after, buffer, 0, UINT64_MAX};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_BUFFER, 1};
    group.pBufferBarriers = &b;
    list->Barrier(1, &group);
}

// The copy of item `t` of a depth-stencil texture (both sides in their copy layouts), through the twins'
// buffer: the stencil plane both ways, the depth plane by a copy where it copies as it is and else, into the
// texture, by the pass drawing it from the buffer (the texture taken to the depth write layout for it, and
// t->after starting from there); into the twin, by a dispatch converting it in the buffer between the copies.
// Each use of the buffer starts by waiting for the reads of the one before (a list may take the texture into
// and out of UAV access more than once).
static void record_depth_stencil_copy(ConsoleCommandList* self, TwinCopy* t) {
    ID3D12GraphicsCommandList8* list = self->desktop;
    D3D12_RESOURCE_DESC d = t->depth->GetDesc();
    DepthTwinThrough through;
    if (!depth_twin_through_layout(gpu_device(), d, t->twin->GetDesc(), &through))
        return; // (the twins were made for a layout that fits)
    ID3D12Resource* buffer = t->r->twin_through;
    bool to_depth = t->copy == DEPTH_TWIN_COPY_TO_DEPTH;
    bool plane_copies = depth_twin_plane_copies(d.Format);
    bool pass = to_depth && !plane_copies;
    bool take = !to_depth && !plane_copies;
    if (pass && self->type != D3D12_COMMAND_LIST_TYPE_DIRECT) {
        LOG_W_ONCE("d3d12", "a depth-stencil texture with UAV access leaves UAV access on a list that can't draw: "
                            "its depth plane keeps what it held");
        pass = false;
    }
    if (take && self->type == D3D12_COMMAND_LIST_TYPE_COPY) {
        LOG_W_ONCE("d3d12", "a depth-stencil texture enters UAV access on a list that can't dispatch: its depth "
                            "plane's twin keeps what UAVs last wrote");
        take = false;
    }
    const D3D12_BARRIER_SYNC copy = D3D12_BARRIER_SYNC_COPY;
    const D3D12_BARRIER_SYNC copy_or_pixel = (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_PIXEL_SHADING);
    const D3D12_BARRIER_ACCESS read = (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

    // Into the buffer.
    buffer_barrier(list, buffer, copy_or_pixel, read, copy,
                   D3D12_BARRIER_ACCESS_COPY_DEST);
    if (t->stencil) {
        if (to_depth)
            depth_twin_record_buffer_copy(list, t->stencil, 0, buffer, through.stencil, DXGI_FORMAT_R8_TYPELESS,
                                          t->range, t->mips, true);
        else
            depth_twin_record_buffer_copy(list, t->depth, through.count, buffer, through.stencil,
                                          DXGI_FORMAT_UNKNOWN, t->range, t->mips, true);
    }
    if (pass)
        depth_twin_record_buffer_copy(list, t->twin, 0, buffer, through.plane, DXGI_FORMAT_UNKNOWN, t->range,
                                      t->mips, true);
    D3D12_BARRIER_SYNC written = copy;
    D3D12_BARRIER_ACCESS written_access = D3D12_BARRIER_ACCESS_COPY_DEST;
    if (take) {
        // The depth plane copied in, converted to the twin's texels beside it, outside the title's
        // predication, then the title's state again.
        depth_twin_record_buffer_copy(list, t->depth, 0, buffer, through.depth, DXGI_FORMAT_UNKNOWN, t->range,
                                      t->mips, true);
        buffer_barrier(list, buffer, copy, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                       D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        if (self->state.predication)
            list->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        bool steps = t->twin->GetDesc().Format == DXGI_FORMAT_R16_TYPELESS;
        for (u32 slice = t->range.first_slice; slice < t->range.first_slice + t->range.slice_count; slice++) {
            for (u32 mip = t->range.first_mip; mip < t->range.first_mip + t->range.mip_count; mip++) {
                u32 i = mip + slice * t->mips;
                if (depth_plane_take_record(list, buffer, through.depth[i], through.plane[i], steps))
                    depth_twins_count(DEPTH_TWIN_PLANES_TAKEN);
            }
        }
        list_restore_state(self);
        written = (D3D12_BARRIER_SYNC)(copy | D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        written_access = (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    }

    // Out of it.
    buffer_barrier(list, buffer, written, written_access, copy_or_pixel, read);
    if (t->stencil) {
        if (to_depth)
            depth_twin_record_buffer_copy(list, t->depth, through.count, buffer, through.stencil,
                                          DXGI_FORMAT_UNKNOWN, t->range, t->mips, false);
        else
            depth_twin_record_buffer_copy(list, t->stencil, 0, buffer, through.stencil, DXGI_FORMAT_R8_TYPELESS,
                                          t->range, t->mips, false);
    }
    if (plane_copies) {
        depth_twin_record_copy(list, t->copy, t->depth, t->twin, t->range, t->mips);
    } else if (take) {
        depth_twin_record_buffer_copy(list, t->twin, 0, buffer, through.plane, DXGI_FORMAT_UNKNOWN, t->range,
                                      t->mips, false);
    } else if (!to_depth) {
        depth_twins_count(DEPTH_TWIN_PLANES_KEPT);
    } else if (pass) {
        // The depth plane drawn: the texture from its copy layout to the depth write layout, one draw per
        // subresource, outside the title's predication, then the title's state again.
        D3D12_TEXTURE_BARRIER w = {copy,
                                   D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                                   D3D12_BARRIER_ACCESS_COPY_DEST,
                                   D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                                   D3D12_BARRIER_LAYOUT_COPY_DEST,
                                   D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                                   t->depth,
                                   {0xffffffffu, 0, 0, 0, 0, 0},
                                   D3D12_TEXTURE_BARRIER_FLAG_NONE};
        for (u32 k = 0; k < t->after_count; k++)
            if (t->after[k].pResource == t->depth)
                w.Subresources = t->after[k].Subresources; // what the title's barrier took to the copy layout
        D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, 1};
        group.pTextureBarriers = &w;
        list->Barrier(1, &group);
        if (self->state.predication)
            list->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        bool steps = t->twin->GetDesc().Format == DXGI_FORMAT_R16_TYPELESS;
        u64 base = buffer->GetGPUVirtualAddress();
        for (u32 slice = t->range.first_slice; slice < t->range.first_slice + t->range.slice_count; slice++) {
            for (u32 mip = t->range.first_mip; mip < t->range.first_mip + t->range.mip_count; mip++) {
                const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& f = through.plane[mip + slice * t->mips];
                if (depth_plane_pass_record(list, t->depth, mip, slice, base + f.Offset, f.Footprint.RowPitch,
                                            steps))
                    depth_twins_count(DEPTH_TWIN_PLANE_PASSES);
            }
        }
        list_restore_state(self);
        for (u32 k = 0; k < t->after_count; k++) {
            D3D12_TEXTURE_BARRIER& a = t->after[k];
            if (a.pResource != t->depth)
                continue;
            a.SyncBefore = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
            a.AccessBefore = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE;
            a.LayoutBefore = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE;
        }
    }
}

// Records the copy immediately after its entry barriers, then restores its final layouts.
static void record_twin_copy(ConsoleCommandList* self, TwinCopy* t) {
    SLUDGE_PIX_GPU(self->desktop.list, "Depth/Copy %s", t->copy == DEPTH_TWIN_COPY_TO_DEPTH ? "to depth" : "to UAV");
    if (t->copy == DEPTH_TWIN_COPY_TO_DEPTH) {
        target_tiles_touch(t->r);
        depth_twins_count(DEPTH_TWIN_COPIES_TO_DEPTH);
    } else {
        depth_twins_count(DEPTH_TWIN_COPIES_TO_TWIN);
    }
    if (t->r->twin_through)
        record_depth_stencil_copy(self, t);
    else
        depth_twin_record_copy(self->desktop, t->copy, t->depth, t->twin, t->range, t->mips);
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, t->after_count};
    group.pTextureBarriers = t->after;
    self->desktop->Barrier(1, &group);
}

// --- frame dump snapshots ------------------------------------------------------------------------------
//
// Snapshot mip 0 at the end of its pass, before the next title barrier can move it again.

struct DumpCandidate {
    const ConsoleResource* r;
    ID3D12Resource* texture;    // desktop
    D3D12_BARRIER_LAYOUT layout; // the desktop texture's, after the barrier
    D3D12_BARRIER_LAYOUT title_before;
    D3D12_BARRIER_LAYOUT title_after;
};

static bool needs_snapshot(const ConsoleCommandList* self, ConsoleResource* r, D3D12_BARRIER_LAYOUT layout,
                           D3D12_BARRIER_LAYOUT before, D3D12_BARRIER_LAYOUT after,
                           const D3D12_BARRIER_SUBRESOURCE_RANGE& s) {
    if ((!frame_dump_armed() && !r->readback && !r->cpu_reads) ||
        self->type == D3D12_COMMAND_LIST_TYPE_COPY || self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE)
        return false;
    if (!console_barrier_ends_write(before, after, r->readback || r->cpu_reads) ||
        layout == D3D12_BARRIER_LAYOUT_UNDEFINED || layout == D3D12_BARRIER_LAYOUT_RENDER_TARGET ||
        layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE)
        return false;
    bool first = s.NumMipLevels == 0
                     ? s.IndexOrFirstMipLevel == 0 || s.IndexOrFirstMipLevel == 0xffffffffu
                     : s.IndexOrFirstMipLevel == 0 && s.FirstArraySlice == 0 && s.FirstPlane == 0;
    return first && (target_readback_due(r) || frame_dump_armed());
}

static_assert(ARRAY_COUNT(((ConsoleCommandList*)nullptr)->dump_reads) == FRAME_DUMP_MAX_READS,
              "a list keeps as many reads as a snapshot names");

static void record_snapshot(ConsoleCommandList* self, const DumpCandidate& d) {
    const ConsolePipelineState* pso = self->state.pipeline;
    FrameDumpSource source = {};
    source.address = d.r->gpu_address;
    source.console_format = (u32)d.r->desc.Format;
    source.desktop_format = format_desktop_shader_read(d.r->desc.Format);
    source.title_before = (u32)d.title_before;
    source.title_after = (u32)d.title_after;
    for (u32 k = 0; k < 2; k++)
        source.programs[k] = pso && pso->programs[k] ? pso->programs[k]->key : 0;
    source.list_type = self->type;
    u32 depth = self->dump_event_depth;
    u32 kept = depth < ARRAY_COUNT(self->dump_events) ? depth : ARRAY_COUNT(self->dump_events);
    source.label = kept ? self->dump_events[kept - 1] : "";
    source.reads = self->dump_reads;
    source.read_kinds = self->dump_read_kinds;
    source.read_count = self->dump_read_count;
    source.reads_more = self->dump_reads_more;
    if (frame_dump_snapshot(self->desktop, d.texture, d.layout, source))
        list_restore_state(self);
}

// The write-backs one title barrier call asks for: recorded together after its barriers, as one pass.
struct Writebacks {
    TargetWriteback items[TARGET_WRITEBACKS_MAX];
    u32 count;
};

static bool writes_back(const Writebacks& w, const ConsoleResource* r) {
    for (u32 i = 0; i < w.count; i++)
        if (w.items[i].r == r)
            return true;
    return false;
}

static void record_writebacks(ConsoleCommandList* self, Writebacks* w) {
    if (w->count && target_readback_record(self, w->items, w->count))
        list_restore_state(self);
    w->count = 0;
}

static void reset_snapshot_reads(ConsoleCommandList* self) {
    // Draws note their tables while flushing root arguments, so those go again.
    self->dump_read_count = 0;
    self->dump_reads_more = false;
    self->state.root_dirty_mask[0] = self->state.root_dirty_mask[1] = ~0ull;
    self->state.user_data_dirty[0] = self->state.user_data_dirty[1] = true;
}

// --- legacy barriers ---------------------------------------------------------------------------------

static D3D12_BARRIER_SYNC merge_barrier_sync(D3D12_BARRIER_SYNC a, D3D12_BARRIER_SYNC b) {
    if (a == D3D12_BARRIER_SYNC_ALL || b == D3D12_BARRIER_SYNC_ALL)
        return D3D12_BARRIER_SYNC_ALL;
    return (D3D12_BARRIER_SYNC)((u32)a | (u32)b);
}

static D3D12_BARRIER_ACCESS merge_barrier_access(D3D12_BARRIER_ACCESS a, D3D12_BARRIER_ACCESS b) {
    if (a == D3D12_BARRIER_ACCESS_NO_ACCESS)
        return b;
    if (b == D3D12_BARRIER_ACCESS_NO_ACCESS)
        return a;
    if (a == D3D12_BARRIER_ACCESS_COMMON || b == D3D12_BARRIER_ACCESS_COMMON)
        return D3D12_BARRIER_ACCESS_COMMON;
    return (D3D12_BARRIER_ACCESS)((u32)a | (u32)b);
}

struct BarrierBatch {
    ConsoleCommandList* self;
    D3D12_BUFFER_BARRIER buffers[BARRIER_BATCH_BUFFER];
    D3D12_TEXTURE_BARRIER textures[BARRIER_BATCH_TEXTURE];
    u32 buffer_count;
    u32 texture_count;
    bool global;     // an aliasing barrier: wait for and flush everything
    bool uav_global; // a null-resource or texture UAV barrier: UAV sync without graphics/copy drain
};

static void flush(BarrierBatch* b) {
    D3D12_BARRIER_SYNC uav_sync = console_barrier_uav_sync(b->self->type);
    D3D12_GLOBAL_BARRIER global =
        b->global ? D3D12_GLOBAL_BARRIER{D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_ALL,
                                         D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COMMON}
                  : D3D12_GLOBAL_BARRIER{uav_sync, uav_sync, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                         D3D12_BARRIER_ACCESS_UNORDERED_ACCESS};
    D3D12_BARRIER_GROUP groups[3];
    u32 n = 0;
    if (b->buffer_count) {
        groups[n].Type = D3D12_BARRIER_TYPE_BUFFER;
        groups[n].NumBarriers = b->buffer_count;
        groups[n++].pBufferBarriers = b->buffers;
    }
    if (b->texture_count) {
        groups[n].Type = D3D12_BARRIER_TYPE_TEXTURE;
        groups[n].NumBarriers = b->texture_count;
        groups[n++].pTextureBarriers = b->textures;
    }
    if (b->global || b->uav_global) {
        groups[n].Type = D3D12_BARRIER_TYPE_GLOBAL;
        groups[n].NumBarriers = 1;
        groups[n++].pGlobalBarriers = &global;
    }
    if (n)
        b->self->desktop->Barrier(n, groups);
    b->buffer_count = 0;
    b->texture_count = 0;
    b->global = false;
    b->uav_global = false;
}

static void add_batch_buffer_barrier(BarrierBatch* b, const D3D12_BUFFER_BARRIER& o) {
    for (u32 j = 0; j < b->buffer_count; j++) {
        if (b->buffers[j].pResource == o.pResource) {
            b->buffers[j].SyncBefore = merge_barrier_sync(b->buffers[j].SyncBefore, o.SyncBefore);
            b->buffers[j].SyncAfter = merge_barrier_sync(b->buffers[j].SyncAfter, o.SyncAfter);
            b->buffers[j].AccessBefore = merge_barrier_access(b->buffers[j].AccessBefore, o.AccessBefore);
            b->buffers[j].AccessAfter = merge_barrier_access(b->buffers[j].AccessAfter, o.AccessAfter);
            return;
        }
    }
    if (b->buffer_count == BARRIER_BATCH_BUFFER)
        flush(b);
    b->buffers[b->buffer_count++] = o;
}

static __declspec(noinline) void record_legacy_twin(BarrierBatch* b, ConsoleResource* r,
                                                    D3D12_BARRIER_LAYOUT before, D3D12_BARRIER_LAYOUT after,
                                                    const D3D12_TEXTURE_BARRIER& o) {
    if (b->texture_count + 3 > BARRIER_BATCH_TEXTURE)
        flush(b);
    TwinCopy copy;
    b->texture_count += twin_barriers(r, before, after, o, b->textures + b->texture_count, &copy);
    if (copy.copy != DEPTH_TWIN_COPY_NONE) {
        flush(b);
        record_twin_copy(b->self, &copy);
    }
}

// A depth texture's shader read layouts are the direct queue's (console_texture_layout), which other lists
// can't name.
static void check_depth_read_queue(const ConsoleCommandList* self, D3D12_BARRIER_LAYOUT before,
                                   D3D12_BARRIER_LAYOUT after) {
    if (self->type != D3D12_COMMAND_LIST_TYPE_DIRECT && (before == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ ||
                                                         after == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ))
        LOG_W_ONCE("d3d12", "a barrier on a list of type %d names a shader read layout of a depth texture, which "
                            "desktop keeps in the direct queue's read layout: the list is invalid",
                   (int)self->type);
}

static bool add_transition(BarrierBatch* b, Writebacks* w, const D3D12_RESOURCE_TRANSITION_BARRIER& t,
                           D3D12_RESOURCE_BARRIER_FLAGS flags) {
    ConsoleResource* r = (ConsoleResource*)t.pResource;
    if (!r) {
        LOG_W_ONCE("d3d12", "ResourceBarrier: transition of a resource without desktop backing skipped");
        return false;
    }
    if (r->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        // Other title buffers can access this same desktop window between halves.
        if (flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY)
            return false;
        D3D12_BARRIER_ACCESS buf_before = narrowed_access(t.StateBefore, k_buffer_access, b->self->type);
        D3D12_BARRIER_ACCESS buf_after = narrowed_access(t.StateAfter, k_buffer_access, b->self->type);
        if (console_barrier_is_read_only_buffer(buf_before) && console_barrier_is_read_only_buffer(buf_after))
            return false;
        bool reads_window = (((u32)buf_before | (u32)buf_after) & k_buffer_write_access) != 0;
        u64 offset;
        ID3D12Resource* desktop = console_resource_desktop(r, &offset, GPU_READ, reads_window);
        if (!desktop) {
            LOG_W_ONCE("d3d12", "ResourceBarrier: transition of a resource without desktop backing skipped");
            return false;
        }
        D3D12_BUFFER_BARRIER o;
        o.SyncBefore = console_barrier_state_sync(t.StateBefore, b->self->type);
        o.SyncAfter = console_barrier_state_sync(t.StateAfter, b->self->type);
        o.AccessBefore = with_buffer_view_reads(buf_before);
        o.AccessAfter = buf_after;
        add_indirect_check_reads(&o.SyncAfter, &o.AccessAfter);
        o.AccessAfter = with_buffer_view_reads(o.AccessAfter);
        o.SyncBefore = console_barrier_sync(o.SyncBefore, o.AccessBefore);
        o.SyncAfter = console_barrier_sync(o.SyncAfter, o.AccessAfter);
        o.pResource = desktop;
        o.Offset = 0; // buffer barriers always cover the whole buffer
        o.Size = UINT64_MAX;
        add_batch_buffer_barrier(b, o);
        return false;
    }
    ID3D12Resource* desktop = texture_desktop(r);
    if (!desktop) {
        LOG_W_ONCE("d3d12", "ResourceBarrier: transition of a resource without desktop backing skipped");
        return false;
    }
    D3D12_BARRIER_LAYOUT before = console_layout_from_state(t.StateBefore);
    D3D12_BARRIER_LAYOUT after = console_layout_from_state(t.StateAfter);
    D3D12_TEXTURE_BARRIER o;
    // A texture, not a buffer: the states only a buffer can be in don't belong in its sync.
    o.SyncBefore = console_barrier_texture_state_sync(t.StateBefore, b->self->type);
    o.SyncAfter = console_barrier_texture_state_sync(t.StateAfter, b->self->type);
    o.LayoutBefore = console_texture_layout(r, before);
    o.LayoutAfter = console_texture_layout(r, after);
    if (r->target)
        target_tiles_touch(r);
    check_depth_read_queue(b->self, o.LayoutBefore, o.LayoutAfter);
    o.AccessBefore = texture_access(r, narrowed_access(t.StateBefore, k_texture_access, b->self->type));
    o.AccessAfter = texture_access(r, narrowed_access(t.StateAfter, k_texture_access, b->self->type));
    o.pResource = desktop;
    // A subresource index, or all of them (0xffffffff), as legacy barriers name them.
    o.Subresources = {t.Subresource, 0, 0, 0, 0, 0};
    o.Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE;
    if (flags != D3D12_RESOURCE_BARRIER_FLAG_NONE &&
        !console_texture_split(&o, flags, r->loses_uav || r->sync_tracks ||
                                             t.Subresource != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                               r->desc.Flags))
        return false;
    bool snapshot = o.SyncAfter != D3D12_BARRIER_SYNC_SPLIT &&
                    (r->readback || r->cpu_reads || frame_dump_armed()) &&
                    needs_snapshot(b->self, r, o.LayoutAfter, before, after, o.Subresources);
    if (o.LayoutBefore == o.LayoutAfter && o.LayoutBefore != D3D12_BARRIER_LAYOUT_UNDEFINED &&
        !r->loses_uav && !snapshot && console_barrier_is_read_only_texture(o.AccessBefore) &&
        console_barrier_is_read_only_texture(o.AccessAfter))
        return false;
    if (!r->loses_uav) {
        if (b->texture_count == BARRIER_BATCH_TEXTURE)
            flush(b);
        b->textures[b->texture_count++] = o;
    } else {
        record_legacy_twin(b, r, before, after, o);
    }
    if (!snapshot)
        return false;
    if (frame_dump_armed()) {
        flush(b);
        record_snapshot(b->self, {r, desktop, o.LayoutAfter, before, after});
    }
    if (r->readback)
        w->items[w->count++] = {r, desktop, o.LayoutAfter};
    return true;
}

static void add_uav_barrier(BarrierBatch* b, const D3D12_RESOURCE_UAV_BARRIER& u) {
    ConsoleResource* r = (ConsoleResource*)u.pResource;
    if (r && r->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        u64 offset;
        ID3D12Resource* desktop = console_resource_desktop(r, &offset, GPU_READ, true);
        if (!desktop)
            return;
        D3D12_BARRIER_SYNC sync = console_barrier_uav_sync(b->self->type);
        D3D12_BUFFER_BARRIER o = {sync,
                                  sync,
                                  D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                  D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                  desktop,
                                  0,
                                  UINT64_MAX};
        add_batch_buffer_barrier(b, o);
        return;
    }
    if (r && r->target)
        target_tiles_touch(r);
    if (r && r->sync_tracks && !r->loses_uav) {
        ID3D12Resource* desktop = texture_desktop(r);
        if (desktop) {
            if (b->texture_count == BARRIER_BATCH_TEXTURE)
                flush(b);
            D3D12_BARRIER_SYNC sync = console_barrier_uav_sync(b->self->type);
            b->textures[b->texture_count++] = {sync,
                                               sync,
                                               D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                               D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                               D3D12_BARRIER_LAYOUT_COMMON,
                                               D3D12_BARRIER_LAYOUT_COMMON,
                                               desktop,
                                               {0xFFFFFFFFu, 0, 0, 0, 0, 0},
                                               D3D12_TEXTURE_BARRIER_FLAG_NONE};
            return;
        }
    }
    b->uav_global = true;
}

void console_record_resource_barriers(ConsoleCommandList* self, u32 count, const D3D12_RESOURCE_BARRIER* barriers) {
    list_flush_eager_marks(self);
    BarrierBatch b;
    b.self = self;
    b.buffer_count = 0;
    b.texture_count = 0;
    b.global = false;
    b.uav_global = false;
    Writebacks w;
    w.count = 0;
    bool snapped = false;
    for (u32 i = 0; i < count; i++) {
        const D3D12_RESOURCE_BARRIER& barrier = barriers[i];
        switch (barrier.Type) {
        case D3D12_RESOURCE_BARRIER_TYPE_TRANSITION:
            // A texture going on to another layout is written back while it is in the noted one.
            if (w.count == ARRAY_COUNT(w.items) ||
                writes_back(w, (const ConsoleResource*)barrier.Transition.pResource)) {
                flush(&b);
                record_writebacks(self, &w);
            }
            snapped |= add_transition(&b, &w, barrier.Transition, barrier.Flags);
            break;
        case D3D12_RESOURCE_BARRIER_TYPE_ALIASING:
            b.global = true;
            break;
        case D3D12_RESOURCE_BARRIER_TYPE_UAV:
            add_uav_barrier(&b, barrier.UAV);
            break;
        default:
            LOG_W_ONCE("d3d12", "ResourceBarrier: unknown barrier type %d skipped", barrier.Type);
            break;
        }
    }
    flush(&b);
    record_writebacks(self, &w);
    if (snapped)
        reset_snapshot_reads(self);
}

// --- enhanced barriers -------------------------------------------------------------------------------

struct EnhancedBarrierBatch {
    D3D12_GLOBAL_BARRIER globals[BARRIER_BATCH_GLOBAL];
    D3D12_BUFFER_BARRIER buffers[BARRIER_BATCH_BUFFER];
    D3D12_TEXTURE_BARRIER textures[BARRIER_BATCH_TEXTURE];
    const ConsoleResource* buf_console[BARRIER_BATCH_BUFFER];
    u32 buf_reads_win_mask;
    u32 gn;
    u32 bn;
    u32 tn;
};

static void flush_enhanced_batch(ConsoleCommandList* self, EnhancedBarrierBatch* eb) {
    D3D12_BARRIER_GROUP out_groups[3];
    u32 ng = 0;
    if (eb->gn) {
        out_groups[ng].Type = D3D12_BARRIER_TYPE_GLOBAL;
        out_groups[ng].NumBarriers = eb->gn;
        out_groups[ng].pGlobalBarriers = eb->globals;
        ng++;
    }
    if (eb->bn) {
        out_groups[ng].Type = D3D12_BARRIER_TYPE_BUFFER;
        out_groups[ng].NumBarriers = eb->bn;
        out_groups[ng].pBufferBarriers = eb->buffers;
        ng++;
    }
    if (eb->tn) {
        out_groups[ng].Type = D3D12_BARRIER_TYPE_TEXTURE;
        out_groups[ng].NumBarriers = eb->tn;
        out_groups[ng].pTextureBarriers = eb->textures;
        ng++;
    }
    if (!ng)
        return;
    self->desktop->Barrier(ng, out_groups);
    eb->gn = 0;
    eb->bn = 0;
    eb->tn = 0;
    eb->buf_reads_win_mask = 0;
}

static __declspec(noinline) void record_enhanced_twin(ConsoleCommandList* self, EnhancedBarrierBatch* eb,
                                                      ConsoleResource* r, D3D12_BARRIER_LAYOUT title_before,
                                                      D3D12_BARRIER_LAYOUT title_after,
                                                      const D3D12_TEXTURE_BARRIER& b) {
    if (eb->tn + 3 > BARRIER_BATCH_TEXTURE)
        flush_enhanced_batch(self, eb);
    TwinCopy copy;
    eb->tn += twin_barriers(r, title_before, title_after, b, eb->textures + eb->tn, &copy);
    if (copy.copy != DEPTH_TWIN_COPY_NONE) {
        flush_enhanced_batch(self, eb);
        record_twin_copy(self, &copy);
    }
}

static bool zeroing_discard(const D3D12_RESOURCE_DESC1& d, const D3D12_TEXTURE_BARRIER& b) {
    if (!console_discard_zeroes({(u32)d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels,
                                 d.Format, d.SampleDesc.Count, (u32)d.Layout, (u32)d.Flags}))
        return false;
    const auto desktop = b.pResource->GetDesc();
    u32 slices = desktop.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : desktop.DepthOrArraySize;
    return target_tiles_whole_range(b.Subresources, desktop.MipLevels, slices, 1);
}

// Takes the texture of `b`, which discards it, through a clear to zero (see console_discard_zeroes). `b` goes
// on from there.
static void record_zeroing_discard(ConsoleCommandList* self, EnhancedBarrierBatch* eb,
                                   const ConsoleResource* r, D3D12_TEXTURE_BARRIER* b) {
    if (eb->tn == BARRIER_BATCH_TEXTURE)
        flush_enhanced_batch(self, eb);
    D3D12_TEXTURE_BARRIER& discard = eb->textures[eb->tn++];
    discard = *b;
    discard.SyncAfter = b->SyncBefore = D3D12_BARRIER_SYNC_RENDER_TARGET;
    discard.AccessAfter = b->AccessBefore = D3D12_BARRIER_ACCESS_RENDER_TARGET;
    discard.LayoutAfter = b->LayoutBefore = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    b->Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE;
    flush_enhanced_batch(self, eb);
    record_zero_target(self, r, b->pResource);
}

void console_record_barrier_groups(ConsoleCommandList* self, u32 count, const D3D12_BARRIER_GROUP* groups) {
    list_flush_eager_marks(self);
    EnhancedBarrierBatch eb;
    eb.gn = eb.bn = eb.tn = 0;
    eb.buf_reads_win_mask = 0;
    Writebacks w;
    w.count = 0;
    bool snapped = false;
    bool direct = self->type == D3D12_COMMAND_LIST_TYPE_DIRECT;
    bool dump_armed = frame_dump_armed();
    // Only global-only calls may compact across group and batch boundaries.
    bool globals_only = true;
    for (u32 gi = 0; gi < count; gi++) {
        if (groups[gi].Type != D3D12_BARRIER_TYPE_GLOBAL) {
            globals_only = false;
            break;
        }
    }
    GlobalBarrierRun run = {};
    for (u32 gi = 0; gi < count; gi++) {
        const D3D12_BARRIER_GROUP& g = groups[gi];
        switch (g.Type) {
        case D3D12_BARRIER_TYPE_GLOBAL:
            if (!eb.gn)
                run = {}; // an intervening resource group may have flushed the batch
            for (u32 i = 0; i < g.NumBarriers; i++) {
                auto action = run.push(g.pGlobalBarriers[i], globals_only, i == 0, BARRIER_BATCH_GLOBAL);
                if (action == GlobalBarrierRun::SKIP)
                    continue;
                if (action == GlobalBarrierRun::FLUSH_AND_APPEND)
                    flush_enhanced_batch(self, &eb);
                D3D12_GLOBAL_BARRIER b = g.pGlobalBarriers[i];
                add_indirect_check_reads(&b.SyncAfter, &b.AccessAfter);
                b.AccessBefore = with_buffer_view_reads(b.AccessBefore);
                b.AccessAfter = with_buffer_view_reads(b.AccessAfter);
                b.SyncBefore = console_barrier_sync(b.SyncBefore, b.AccessBefore);
                b.SyncAfter = console_barrier_sync(b.SyncAfter, b.AccessAfter);
                eb.globals[eb.gn++] = b;
            }
            break;
        case D3D12_BARRIER_TYPE_BUFFER:
            for (u32 i = 0; i < g.NumBarriers; i++) {
                D3D12_BUFFER_BARRIER b = g.pBufferBarriers[i];
                // One desktop buffer (a page table segment or a memory window) stands for every title buffer
                // in its range. A title barrier syncing nothing before or after promises that its own buffer
                // isn't accessed on that side within the submission, which the other title buffers sharing
                // the desktop buffer break. Nothing before: nothing to wait for or write back, and buffers
                // have no layout, so the barrier does nothing. Nothing after: its writes are waited for and
                // made visible to all later work instead, which keeps memory handed from one title buffer to
                // the next in order.
                if (b.SyncBefore == D3D12_BARRIER_SYNC_NONE || b.SyncAfter == D3D12_BARRIER_SYNC_SPLIT)
                    continue;
                // Never merge a split marker into another view's sync mask.
                if (b.SyncBefore == D3D12_BARRIER_SYNC_SPLIT)
                    b.SyncBefore = D3D12_BARRIER_SYNC_ALL;
                if (b.SyncAfter != D3D12_BARRIER_SYNC_NONE &&
                    console_barrier_is_read_only_buffer(b.AccessBefore) &&
                    console_barrier_is_read_only_buffer(b.AccessAfter))
                    continue;
                bool reads_window = (((u32)b.AccessBefore | (u32)b.AccessAfter) & k_buffer_write_access) != 0;
                if (b.SyncAfter == D3D12_BARRIER_SYNC_NONE) {
                    b.SyncAfter = D3D12_BARRIER_SYNC_ALL;
                    b.AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
                }
                add_indirect_check_reads(&b.SyncAfter, &b.AccessAfter);
                b.AccessBefore = with_buffer_view_reads(b.AccessBefore);
                b.AccessAfter = with_buffer_view_reads(b.AccessAfter);
                b.SyncBefore = console_barrier_sync(b.SyncBefore, b.AccessBefore);
                b.SyncAfter = console_barrier_sync(b.SyncAfter, b.AccessAfter);
                ConsoleResource* cr = (ConsoleResource*)b.pResource;
                if (!cr) {
                    LOG_W_ONCE("d3d12", "Barrier: buffer without desktop backing skipped");
                    continue;
                }
                bool merged = false;
                for (u32 j = 0; j < eb.bn; j++) {
                    if (eb.buf_console[j] == cr &&
                        (!reads_window || (eb.buf_reads_win_mask & (1u << j)) != 0)) {
                        eb.buffers[j].SyncBefore = merge_barrier_sync(eb.buffers[j].SyncBefore, b.SyncBefore);
                        eb.buffers[j].SyncAfter = merge_barrier_sync(eb.buffers[j].SyncAfter, b.SyncAfter);
                        eb.buffers[j].AccessBefore =
                            merge_barrier_access(eb.buffers[j].AccessBefore, b.AccessBefore);
                        eb.buffers[j].AccessAfter =
                            merge_barrier_access(eb.buffers[j].AccessAfter, b.AccessAfter);
                        merged = true;
                        break;
                    }
                }
                if (merged)
                    continue;
                u64 offset;
                b.pResource = console_resource_desktop(cr, &offset, GPU_READ, reads_window);
                if (!b.pResource) {
                    LOG_W_ONCE("d3d12", "Barrier: buffer without desktop backing skipped");
                    continue;
                }
                b.Offset = 0;
                b.Size = UINT64_MAX;
                for (u32 j = 0; j < eb.bn; j++) {
                    if (eb.buffers[j].pResource == b.pResource) {
                        eb.buffers[j].SyncBefore = merge_barrier_sync(eb.buffers[j].SyncBefore, b.SyncBefore);
                        eb.buffers[j].SyncAfter = merge_barrier_sync(eb.buffers[j].SyncAfter, b.SyncAfter);
                        eb.buffers[j].AccessBefore =
                            merge_barrier_access(eb.buffers[j].AccessBefore, b.AccessBefore);
                        eb.buffers[j].AccessAfter =
                            merge_barrier_access(eb.buffers[j].AccessAfter, b.AccessAfter);
                        if (eb.buf_console[j] == cr && reads_window)
                            eb.buf_reads_win_mask |= 1u << j;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    if (eb.bn == BARRIER_BATCH_BUFFER)
                        flush_enhanced_batch(self, &eb);
                    u32 idx = eb.bn++;
                    eb.buffers[idx] = b;
                    eb.buf_console[idx] = cr;
                    if (reads_window)
                        eb.buf_reads_win_mask |= 1u << idx;
                }
            }
            break;
        case D3D12_BARRIER_TYPE_TEXTURE:
            for (u32 i = 0; i < g.NumBarriers; i++) {
                D3D12_TEXTURE_BARRIER b = g.pTextureBarriers[i];
                ConsoleResource* r = (ConsoleResource*)b.pResource;
                b.pResource = r ? texture_desktop(r) : nullptr;
                if (!b.pResource) {
                    LOG_W_ONCE("d3d12", "Barrier: texture without desktop backing skipped");
                    continue;
                }
                D3D12_BARRIER_LAYOUT title_before = console_desktop_layout(b.LayoutBefore);
                D3D12_BARRIER_LAYOUT title_after = console_desktop_layout(b.LayoutAfter);
                b.LayoutBefore = console_texture_layout(r, title_before);
                b.LayoutAfter = console_texture_layout(r, title_after);
                // shortcut: render target clears need a direct list and take whole textures; discards on
                // compute lists or of part of a texture leave its texels, until a title relies on those.
                bool zeroes = direct && (b.Flags & D3D12_TEXTURE_BARRIER_FLAG_DISCARD) && !r->sync_tracks &&
                              b.LayoutAfter != D3D12_BARRIER_LAYOUT_UNDEFINED &&
                              zeroing_discard(r->desc, b);
                if ((b.SyncBefore == D3D12_BARRIER_SYNC_SPLIT || b.SyncAfter == D3D12_BARRIER_SYNC_SPLIT) &&
                    !console_texture_split(&b, D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                           r->loses_uav || r->sync_tracks || zeroes, r->desc.Flags))
                    continue;
                // As for legacy transitions: written back before it goes on to another layout.
                if (w.count == ARRAY_COUNT(w.items) || writes_back(w, r)) {
                    flush_enhanced_batch(self, &eb);
                    record_writebacks(self, &w);
                }
                if (r->target) {
                    target_tiles_touch(r);
                    target_tiles_note(self->work, r, b);
                }
                if (!direct)
                    check_depth_read_queue(self, b.LayoutBefore, b.LayoutAfter);
                b.AccessBefore = texture_access(r, b.AccessBefore);
                b.AccessAfter = texture_access(r, b.AccessAfter);
                b.SyncBefore = console_barrier_sync(b.SyncBefore, b.AccessBefore);
                b.SyncAfter = console_barrier_sync(b.SyncAfter, b.AccessAfter);
                if (r->sync_tracks)
                    b.Flags &= ~D3D12_TEXTURE_BARRIER_FLAG_DISCARD; // their contents are kept
                bool snapshot =
                    b.SyncAfter != D3D12_BARRIER_SYNC_SPLIT && (r->readback || r->cpu_reads || dump_armed) &&
                    needs_snapshot(self, r, b.LayoutAfter, title_before, title_after, b.Subresources);
                if (b.SyncBefore != D3D12_BARRIER_SYNC_NONE && b.SyncAfter != D3D12_BARRIER_SYNC_NONE &&
                    b.LayoutBefore == b.LayoutAfter && b.LayoutBefore != D3D12_BARRIER_LAYOUT_UNDEFINED &&
                    !(b.Flags & D3D12_TEXTURE_BARRIER_FLAG_DISCARD) && !snapshot && !r->loses_uav &&
                    console_barrier_is_read_only_texture(b.AccessBefore) &&
                    console_barrier_is_read_only_texture(b.AccessAfter))
                    continue;
                if (snapshot)
                    console_barrier_before_injected_read(&b);
                // Barriers syncing nothing after or before promise the texture isn't accessed after or before
                // them within the submission, yet titles release a texture that way (to the undefined layout,
                // ending its use of aliased memory, or to the common one) and take it up again by a barrier
                // syncing nothing before in a later list of the same submission. Narrow the replacement
                // sync/access to the layout and list type (UNDEFINED and COMMON keep SYNC_ALL to preserve
                // aliased-memory order).
                if (b.SyncAfter == D3D12_BARRIER_SYNC_NONE) {
                    bool allow_ds = (r->desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
                    console_barrier_layout_scope(b.LayoutAfter, self->type, allow_ds, &b.SyncAfter,
                                                 &b.AccessAfter);
                    b.AccessAfter = texture_access(r, (u32)b.AccessAfter);
                }
                if (b.SyncBefore == D3D12_BARRIER_SYNC_NONE) {
                    b.SyncBefore = b.SyncAfter;
                    b.AccessBefore = b.LayoutBefore == D3D12_BARRIER_LAYOUT_UNDEFINED
                                         ? D3D12_BARRIER_ACCESS_NO_ACCESS
                                         : D3D12_BARRIER_ACCESS_COMMON;
                }
                if (zeroes)
                    record_zeroing_discard(self, &eb, r, &b);
                if (!r->loses_uav) {
                    if (eb.tn == BARRIER_BATCH_TEXTURE)
                        flush_enhanced_batch(self, &eb);
                    eb.textures[eb.tn++] = b;
                } else {
                    record_enhanced_twin(self, &eb, r, title_before, title_after, b);
                }
                if (snapshot) {
                    if (dump_armed) {
                        flush_enhanced_batch(self, &eb);
                        record_snapshot(self, {r, b.pResource, b.LayoutAfter, title_before, title_after});
                    }
                    if (r->readback)
                        w.items[w.count++] = {r, b.pResource, b.LayoutAfter};
                    snapped = true;
                }
            }
            break;
        default:
            LOG_W_ONCE("d3d12", "Barrier: unknown barrier group type %d skipped", g.Type);
            break;
        }
    }
    flush_enhanced_batch(self, &eb);
    record_writebacks(self, &w);
    if (snapped)
        reset_snapshot_reads(self);
}

void console_record_full_barrier(ID3D12GraphicsCommandList7* list) {
    D3D12_GLOBAL_BARRIER global = {D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_ALL,
                                   D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COMMON};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_GLOBAL, 1};
    group.pGlobalBarriers = &global;
    list->Barrier(1, &group);
}
