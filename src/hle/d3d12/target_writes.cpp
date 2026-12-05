// Writes of render target and depth textures that share tiles with textures of other descriptions (see
// target_tiles.h, activation): noted by command lists as they record, acted on by queues at submission.
//
// Recording notes, per command list, the writes of target textures in recording order: draws into bound
// render target and depth views, clears, and copies or resolves into them. Each texture range's first
// write in the list is noted; when the texture's tiles are shared with another class the list splits
// right before it, after the title's own barriers, so the queue can put an activation between the parts
// if another class turns out to own the tiles when the list is submitted. A range written again after a
// write of another class over its tiles in the same list is activated right there: the recording order
// says so. Writes of a range with no such write between them note nothing more.

#include "hle/d3d12/target_writes.h"

#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "gpu/list_pool.h"
#include "hle/d3d12/barriers.h"
#include "hle/d3d12/command_list.h"
#include "hle/d3d12/target_tiles.h"
#include "hle/d3d12/views.h"

// Activation barriers recorded per desktop Barrier call.
#define ACTIVATION_BATCH 32

// A write as a recording entry hands it in.
struct PendingWrite {
    u32 target;
    TargetRange range;
    TargetWriteKind kind;
    D3D12_BARRIER_LAYOUT layout;
};

// Room for one more element in a growable array of `size`-byte elements.
static bool make_room(void** array, u32 count, u32* capacity, usize size) {
    if (count < *capacity)
        return true;
    u32 grown_capacity = *capacity ? *capacity * 2 : 32;
    void* grown = realloc(*array, (usize)grown_capacity * size);
    if (!grown) {
        LOG_W_ONCE("d3d12", "out of memory noting render target writes; some textures aren't activated");
        return false;
    }
    *array = grown;
    *capacity = grown_capacity;
    return true;
}

static bool same_range(const TargetRange& a, const TargetRange& b) {
    return a.first_mip == b.first_mip && a.mip_count == b.mip_count && a.first_slice == b.first_slice &&
           a.slice_count == b.slice_count;
}

void list_targets_reset(ConsoleCommandList* self) {
    self->target_write_count = 0;
    self->target_seen_count = 0;
    self->target_layout_count = 0;
}

void list_targets_free(ConsoleCommandList* self) {
    free(self->target_writes);
    free(self->target_seen);
    free(self->target_layouts);
    self->target_writes = nullptr;
    self->target_seen = nullptr;
    self->target_layouts = nullptr;
    self->target_write_capacity = self->target_seen_capacity = self->target_layout_capacity = 0;
    list_targets_reset(self);
}

// What the recording knows of a texture range, looked up the first time; nullptr if the id names no live
// texture (or out of memory).
static TargetSeen* seen_entry(ConsoleCommandList* self, u32 target, const TargetRange& range) {
    for (u32 i = 0; i < self->target_seen_count; i++) {
        TargetSeen& e = self->target_seen[i];
        if (e.target == target && same_range(e.range, range))
            return &e;
    }
    TargetInfo info;
    if (!target_tiles_info(target, &info) || !make_room((void**)&self->target_seen, self->target_seen_count,
                                                        &self->target_seen_capacity, sizeof(TargetSeen)))
        return nullptr;
    TargetSeen& e = self->target_seen[self->target_seen_count++];
    e.target = target;
    e.range = range;
    e.writer = info.writer;
    e.aliased = info.aliased;
    e.written = false;
    e.mark = 0;
    return &e;
}

static TargetWrite* add_write(ConsoleCommandList* self, const PendingWrite& w, bool boundary) {
    if (!make_room((void**)&self->target_writes, self->target_write_count, &self->target_write_capacity,
                   sizeof(TargetWrite)))
        return nullptr;
    TargetWrite& e = self->target_writes[self->target_write_count++];
    e.target = w.target;
    e.segment = 0; // set once the list split (or didn't)
    e.range = w.range;
    e.layout = w.layout;
    e.kind = w.kind;
    e.boundary = boundary;
    return &e;
}

// Records the activation of write `w` into the desktop list now: of every subresource it writes, or
// (`foreign_only`) of those whose tiles another class owns so far in submission order.
static u32 record_activation(ConsoleCommandList* self, const TargetWrite& w, bool foreign_only) {
    D3D12_TEXTURE_BARRIER barriers[ACTIVATION_BATCH];
    u32 next = 0, n, total = 0;
    do {
        n = target_tiles_activation(w, foreign_only, &next, barriers, ACTIVATION_BATCH);
        if (n) {
            D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, n};
            group.pTextureBarriers = barriers;
            self->desktop->Barrier(1, &group);
        }
        total += n;
    } while (n == ACTIVATION_BATCH);
    return total;
}

// Notes `count` writes recorded next, all at the same point of the list (a draw's targets, a clear, a
// copy). `from_draw`: they are the bound targets' (which a draw noted, clearing ListState::targets_pending).
static void note_writes(ConsoleCommandList* self, const PendingWrite* writes, u32 count, bool from_draw) {
    if (self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE || !self->recording)
        return;
    // Render target and depth textures are activated by discards, which only direct lists record; other
    // lists' writes (copies) still note who owns the tiles after them. Lists split nowhere inside a query
    // (the desktop list wouldn't close): there, first writes are decided from the submissions so far.
    bool direct = self->type == D3D12_COMMAND_LIST_TYPE_DIRECT;
    bool can_split = direct && !self->open_queries;
    bool split = false;
    u32 first_new = self->target_write_count;
    // Writes activated in the list once it has split: their index, and whether only foreign-owned parts.
    u32 activate[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT + 1];
    bool activate_foreign[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT + 1];
    u32 activate_count = 0;
    for (u32 i = 0; i < count; i++) {
        const PendingWrite& w = writes[i];
        TargetSeen* seen = seen_entry(self, w.target, w.range);
        if (!seen || !seen->writer)
            continue;
        bool first = !seen->written;
        bool taken = false;
        if (!first) {
            // Written before in the list: a write of another class over its tiles since takes them over
            // (writes noted with this one happen at the same time: none comes first).
            for (u32 k = seen->mark; k < first_new && !taken; k++) {
                const TargetWrite& o = self->target_writes[k];
                taken = o.target != w.target && target_tiles_overlap(w.target, w.range, o.target, o.range);
            }
            seen->mark = self->target_write_count; // the writes since are checked
            if (!taken)
                continue; // its own class still owns the tiles: no note, contents kept
        }
        bool boundary = first && seen->aliased && can_split;
        u32 index = self->target_write_count;
        if (!add_write(self, w, boundary))
            continue;
        seen->written = true;
        seen->mark = self->target_write_count;
        split |= boundary;
        if (direct && activate_count < ARRAY_COUNT(activate) &&
            (taken || (first && seen->aliased && !can_split))) {
            activate[activate_count] = index;
            activate_foreign[activate_count++] = first;
        }
    }
    if (self->target_write_count == first_new)
        return;
    bool split_failed = split && !list_split_targets(self); // (the rest of the recording goes nowhere then)
    if (split && !split_failed)
        target_tiles_count(TARGET_COUNT_SPLITS, 1);
    u32 segment = self->segment_count - 1;
    for (u32 k = first_new; k < self->target_write_count; k++) {
        self->target_writes[k].segment = segment;
        self->target_writes[k].boundary &= !split_failed;
    }
    if (split_failed)
        return;
    for (u32 a = 0; a < activate_count; a++) {
        if (record_activation(self, self->target_writes[activate[a]], activate_foreign[a]))
            target_tiles_count(activate_foreign[a] ? TARGET_COUNT_AT_RECORDING : TARGET_COUNT_IN_LIST, 1);
    }
    // A write outside draws may take over tiles of the bound targets: the next draw looks again.
    if (!from_draw) {
        for (u32 i = 0; i < ARRAY_COUNT(self->state.bound_targets); i++)
            if (self->state.bound_targets[i])
                self->state.targets_pending |= (u16)(1u << i);
    }
}

void list_targets_draw(ConsoleCommandList* self) {
    ListState& s = self->state;
    PendingWrite writes[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT + 1];
    u32 n = 0;
    const u32 depth = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;
    for (u32 i = 0; i <= depth; i++) {
        if (!(s.targets_pending & (1u << i)) || !s.bound_targets[i])
            continue;
        PendingWrite& w = writes[n++];
        w.target = s.bound_targets[i];
        w.range = s.bound_target_ranges[i];
        w.kind = i == depth ? TARGET_WRITE_DEPTH : TARGET_WRITE_RENDER_TARGET;
        w.layout = i == depth ? D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE : D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    }
    s.targets_pending = 0;
    note_writes(self, writes, n, true);
}

void list_targets_clear(ConsoleCommandList* self, u64 console_handle, bool depth) {
    TargetViewInfo info;
    if (self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE || !view_target_info(console_handle, &info) ||
        !info.target)
        return;
    // A clear writes even through a read-only depth view.
    PendingWrite w;
    w.target = info.target;
    w.range = info.range;
    w.kind = depth ? TARGET_WRITE_DEPTH : TARGET_WRITE_RENDER_TARGET;
    w.layout = depth ? D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE : D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    note_writes(self, &w, 1, false);
}

// Mips of a console texture description (0: the full chain). Target textures start at the console's
// first mip, so their subresources number as the title's do.
static u32 description_mips(const D3D12_RESOURCE_DESC1& d) {
    if (d.MipLevels)
        return d.MipLevels;
    u64 largest = d.Width > d.Height ? d.Width : d.Height;
    if (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && d.DepthOrArraySize > largest)
        largest = d.DepthOrArraySize;
    u32 mips = 1;
    while (largest > 1) {
        largest >>= 1;
        mips++;
    }
    return mips;
}

void list_targets_copy(ConsoleCommandList* self, void* dst, u32 subresource, TargetWriteKind kind) {
    const ConsoleResource* r = (const ConsoleResource*)dst;
    if (!r || !r->target || self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE)
        return;
    PendingWrite w;
    w.target = target_tiles_id(r);
    if (subresource == ~0u) {
        w.range = {0, ~0u, 0, ~0u};
    } else {
        u32 mips = description_mips(r->desc);
        w.range = {subresource % mips, 1, subresource / mips, 1};
    }
    w.kind = kind;
    // Copies write textures in the copy or a common layout, whichever the title's barriers left them in;
    // resolves only in the resolve layout.
    w.layout =
        kind == TARGET_WRITE_RESOLVE ? D3D12_BARRIER_LAYOUT_RESOLVE_DEST : D3D12_BARRIER_LAYOUT_COPY_DEST;
    if (kind == TARGET_WRITE_COPY) {
        for (u32 i = 0; i < self->target_layout_count; i++) {
            const TargetLayout& l = self->target_layouts[i];
            if (l.target != w.target)
                continue;
            if (l.layout == D3D12_BARRIER_LAYOUT_COMMON ||
                l.layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON ||
                l.layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON ||
                l.layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST ||
                l.layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST)
                w.layout = l.layout;
            break;
        }
    }
    note_writes(self, &w, 1, false);
}

void list_targets_layer_copy(ConsoleCommandList* self, const ConsoleResource* r, const TargetRange& range,
                             D3D12_BARRIER_LAYOUT layout) {
    if (!r || !r->target || self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE)
        return;
    PendingWrite w;
    w.target = target_tiles_id(r);
    w.range = range;
    w.kind = TARGET_WRITE_COPY;
    w.layout = layout;
    note_writes(self, &w, 1, false);
}

// Notes the layout a barrier leaves a target texture in.
static void note_layout(ConsoleCommandList* self, const ConsoleResource* r, D3D12_BARRIER_LAYOUT layout) {
    u32 target = target_tiles_id(r);
    if (!target)
        return;
    for (u32 i = 0; i < self->target_layout_count; i++) {
        if (self->target_layouts[i].target == target) {
            self->target_layouts[i].layout = layout;
            return;
        }
    }
    if (make_room((void**)&self->target_layouts, self->target_layout_count, &self->target_layout_capacity,
                  sizeof(TargetLayout)))
        self->target_layouts[self->target_layout_count++] = {target, layout};
}

void list_targets_resource_barriers(ConsoleCommandList* self, u32 count,
                                    const D3D12_RESOURCE_BARRIER* barriers) {
    for (u32 i = 0; i < count; i++) {
        const D3D12_RESOURCE_BARRIER& b = barriers[i];
        if (b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION ||
            (b.Flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY))
            continue;
        const ConsoleResource* r = (const ConsoleResource*)b.Transition.pResource;
        if (r && r->target)
            note_layout(self, r,
                        console_texture_layout(r, console_layout_from_state(b.Transition.StateAfter)));
    }
}

void list_targets_barrier_groups(ConsoleCommandList* self, u32 count, const D3D12_BARRIER_GROUP* groups) {
    for (u32 g = 0; g < count; g++) {
        if (groups[g].Type != D3D12_BARRIER_TYPE_TEXTURE)
            continue;
        for (u32 i = 0; i < groups[g].NumBarriers; i++) {
            const D3D12_TEXTURE_BARRIER& b = groups[g].pTextureBarriers[i];
            const ConsoleResource* r = (const ConsoleResource*)b.pResource;
            if (r && r->target)
                note_layout(self, r, console_texture_layout(r, console_desktop_layout(b.LayoutAfter)));
        }
    }
}

// --- submission ------------------------------------------------------------------------------------

ID3D12CommandList* list_targets_prelude(ConsoleCommandList* list, u32 segment, u32 cursor, GpuListPool* pool,
                                        u64 completed, u32* entry) {
    ID3D12GraphicsCommandList8* l = nullptr;
    D3D12_TEXTURE_BARRIER barriers[ACTIVATION_BATCH];
    for (u32 i = cursor; i < list->target_write_count; i++) {
        const TargetWrite& w = list->target_writes[i];
        if (w.segment > segment)
            break;
        if (w.segment < segment || !w.boundary)
            continue;
        u32 next = 0, n, total = 0;
        do {
            n = target_tiles_activation(w, true, &next, barriers, ACTIVATION_BATCH);
            if (n && !l) {
                l = gpu_list_pool_begin(pool, completed, entry);
                if (!l)
                    return nullptr; // (the pool logged why)
            }
            if (n) {
                D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_TEXTURE, n};
                group.pTextureBarriers = barriers;
                l->Barrier(1, &group);
            }
            total += n;
        } while (n == ACTIVATION_BATCH);
        target_tiles_count(total ? TARGET_COUNT_PRELUDES : TARGET_COUNT_UNNEEDED, 1);
    }
    if (!l)
        return nullptr;
    HRESULT hr = l->Close();
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("d3d12", "cannot record render target activations (0x%08lx)", (unsigned long)hr);
        return nullptr; // one not submitted is taken again by the next begin
    }
    return l;
}

void list_targets_after(ConsoleCommandList* list, u32 segment, bool ran, u32* cursor) {
    u32 first = *cursor, end = first;
    while (end < list->target_write_count && list->target_writes[end].segment <= segment)
        end++;
    // (writes of earlier parts are behind the cursor already: it moves part by part)
    if (ran)
        target_tiles_written(list->target_writes + first, end - first);
    *cursor = end;
}
