// Console ID3D12GraphicsCommandList (direct, compute, copy and bundle lists share the class):
// lifetime, splitting, barriers and state.
//
// The console class can write command packets inline, straight into its command buffer, when the
// put buffer's limit pointers leave room. We keep every limit null, so the title's inlined methods
// always take their fallback path through the function table, and the whole recording arrives
// here at API level, where it's recorded onto a desktop command list as it comes.
//
// Console command lists can signal and wait on fences in GPU memory mid-list. Desktop queues only
// signal and wait between command lists, so a console list is a series of desktop lists (segments)
// with a fence operation between each two, run in order at submission. Every segment after the
// first starts with the state the list had set (ListState).

#include "hle/d3d12/command_list.h"
#include "hle/d3d12/views.h"

#include <intrin.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/cpu_compat.h"
#include "core/memory.h"
#include "gpu/address_directory.h"
#include "gpu/frame_dump.h"
#include "gpu/gpu.h"
#include "gpu/gpu_window.h"
#include "gpu/shader_programs.h"
#include "hle/d3d12/barriers.h"
#include "hle/d3d12/command_fixups.h"
#include "hle/d3d12/console_iids.h"
#include "hle/d3d12/d3d12_tables.h"
#include "hle/d3d12/deferred_dispatch.h"
#include "hle/d3d12/descriptor_shadow.h"

static_assert(offsetof(ConsoleCommandList, type) == 0x10, "command list layout");
static_assert(offsetof(ConsoleCommandList, putter) == 0x18, "command list layout");
static_assert(sizeof(ConsolePutBuffer) == 296, "put buffer layout");
static_assert(offsetof(ConsoleCommandList, cpu_state) == 0x140, "command list layout");
static_assert(offsetof(ConsoleCommandList, graphics_root_packet_header) == 0x144, "command list layout");
static_assert(offsetof(ConsoleCommandList, compute_root_packet_header) == 0x344, "command list layout");
static_assert(offsetof(ConsoleCommandList, graphics_pso_shadow) == 0x544, "command list layout");
static_assert(offsetof(ConsoleCommandList, desktop) == 0x568,
              "command list state follows the public members");

static const GUID* const k_list_iids[] = {
    &__uuidof(ID3D12Object),
    &__uuidof(ID3D12DeviceChild),
    &__uuidof(ID3D12CommandList),
    &__uuidof(ID3D12GraphicsCommandList),
    &__uuidof(ID3D12GraphicsCommandList1),
    &__uuidof(ID3D12GraphicsCommandList2),
    &__uuidof(ID3D12GraphicsCommandList3),
    &__uuidof(ID3D12GraphicsCommandList4),
    &IID_ConsoleGraphicsCommandList5,
    &IID_ConsoleGraphicsCommandList6,
    &__uuidof(ID3D12GraphicsCommandList7),
    &__uuidof(ID3D12GraphicsCommandList8),
};

static void list_destroy(void* object);

static const ConsoleClass k_list_class = {"ID3D12GraphicsCommandList", k_list_iids, ARRAY_COUNT(k_list_iids),
                                          list_destroy};

static void* const* g_list_table = nullptr;

// --- shared helpers ----------------------------------------------------------------------------------

bool list_gpu_descriptor(const ConsoleCommandList* list, u64 handle, D3D12_GPU_DESCRIPTOR_HANDLE* out) {
    for (u32 i = 0; i < ARRAY_COUNT(list->state.heaps); i++) {
        const ConsoleDescriptorHeap* heap = list->state.heaps[i];
        if (!heap || handle < (u64)heap->memory)
            continue;
        u64 index = (handle - (u64)heap->memory) / heap->stride;
        if (index < heap->identity_count) {
            out->ptr = heap->visible_gpu_start + index * heap->desktop_stride;
            return true;
        }
    }
    LOG_W_ONCE("d3d12", "descriptor table 0x%llx is not in a bound descriptor heap", handle);
    return false;
}

bool list_descriptor_index(const ConsoleCommandList* list, u64 handle, u32* out) {
    for (u32 i = 0; i < ARRAY_COUNT(list->state.heaps); i++) {
        const ConsoleDescriptorHeap* heap = list->state.heaps[i];
        if (!heap || handle < (u64)heap->memory)
            continue;
        u64 index = (handle - (u64)heap->memory) / heap->stride;
        if (index < heap->desc.NumDescriptors) {
            *out = (u32)index;
            return true;
        }
    }
    LOG_W_ONCE("d3d12", "descriptor table 0x%llx is not in a bound descriptor heap", handle);
    return false;
}

bool list_cpu_descriptor(u64 handle, u32 count, D3D12_CPU_DESCRIPTOR_HANDLE* out) {
    DescriptorSlot slot;
    if (!console_descriptor_slots(handle, count, &slot))
        return false;
    if (count == 1) {
        console_descriptor_cpu_handle(slot, out);
        return true;
    }
    *out = slot.cpu;
    return true;
}

ID3D12Resource* list_resource(void* console_resource, u64* offset, GpuAccess access) {
    *offset = 0;
    if (!console_resource)
        return nullptr;
    return console_resource_desktop((ConsoleResource*)console_resource, offset, access);
}

ID3D12Resource* list_buffer_range(ConsoleCommandList* self, void* console_resource, u64 at, u64 size,
                                  GpuAccess access, u64* out_offset) {
    *out_offset = 0;
    ConsoleResource* r = (ConsoleResource*)console_resource;
    if (!r)
        return nullptr;
    if (r->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
        return console_resource_desktop(r, out_offset, access);
    if (at >= r->desc.Width) {
        u64 base = 0;
        ID3D12Resource* d = console_resource_desktop(r, &base, access);
        if (d)
            *out_offset = base + at;
        return d;
    }
    u64 rem = r->desc.Width - at;
    u64 bytes = (!size || size > rem) ? rem : size;
    GpuAddress a;
    bool reads_window = (r->desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
    if (!gpu_translate(r->gpu_address + at, bytes, access, &a, nullptr, false, reads_window))
        return nullptr;
    *out_offset = a.offset;
    if (!a.permanent && a.buffer) {
        // Root/vertex-range VA: the current segment consumes the lease (recorded addresses stay backed
        // until the segment is reset/destroyed); with no live segment, fall back to escaped retention.
        if (self && self->segments && self->segment_count) {
            list_segment_note_ref(self, a.buffer);
            a.buffer->Release();
        } else {
            gpu_window_escape_buffer(a.buffer, r->gpu_address + at, bytes);
        }
    }
    return a.buffer;
}

// Records a strong reference on the current segment: the segment's baked desktop addresses stay
// backed until the segment is reset/destroyed (release_segment_refs), however often the segment
// (or a bundle it executed) is submitted or replayed in between. Deduped per segment.
void list_segment_note_ref(ConsoleCommandList* self, IUnknown* object) {
    if (!object || !self->segments || !self->segment_count)
        return;
    ListSegment& seg = self->segments[self->segment_count - 1];
    for (u32 i = 0; i < seg.ref_count; i++)
        if (seg.refs[i] == object)
            return;
    if (seg.ref_count == seg.ref_capacity) {
        u32 capacity = seg.ref_capacity ? seg.ref_capacity * 2 : 8;
        IUnknown** grown = (IUnknown**)realloc(seg.refs, capacity * sizeof(IUnknown*));
        if (!grown)
            FATAL("out of memory tracking segment references");
        seg.refs = grown;
        seg.ref_capacity = capacity;
    }
    object->AddRef();
    seg.refs[seg.ref_count++] = object;
}

static bool list_window_address(ConsoleCommandList* self, u64 address, u64 size, u64* out) {
    u64 need = size ? size : 1;
    if (!gpu_page_tables_is_window(address, need))
        return false;
    u32 wg = gpu_window_generation();
    for (u32 k = 0; k < self->win_cache_count; k++) {
        ConsoleCommandList::WindowSpan& e = self->win_cache[k];
        if (e.gen == wg && address >= e.base && address <= e.end && need <= e.end - address) {
            *out = e.desktop_base + (address - e.base);
            if (e.buffer)
                list_segment_note_ref(self, e.buffer); // cache holds a ref; segment takes its own now
            if (k > 0) {
                ConsoleCommandList::WindowSpan tmp = e;
                e = self->win_cache[0];
                self->win_cache[0] = tmp;
            }
            return true;
        }
    }
    GpuAddress w = {};
    u64 wbase = 0, wend = 0;
    if (!gpu_window_find_span(address, &w, &wbase, &wend))
        return false;
    ID3D12Resource* buffer = (!w.permanent && w.buffer) ? w.buffer : nullptr; // find_span's owned ref
    bool cached = false;
    if (gpu_window_generation() == wg && wend > wbase) {
        u32 slot = self->win_cache_count < ARRAY_COUNT(self->win_cache)
                       ? self->win_cache_count++
                       : (self->win_cache_evict++ & (ARRAY_COUNT(self->win_cache) - 1));
        if (self->win_cache[slot].buffer)
            gpu_retire(self->win_cache[slot].buffer); // evicted cache reference (deferred: may be in flight)
        ConsoleCommandList::WindowSpan ne = {wbase, wend, w.desktop_address - (address - wbase), wg, buffer};
        self->win_cache[slot] = ne;
        cached = buffer != nullptr;
        if (slot > 0) {
            ConsoleCommandList::WindowSpan tmp = self->win_cache[slot];
            self->win_cache[slot] = self->win_cache[0];
            self->win_cache[0] = tmp;
        }
    }
    if (need <= w.available) {
        *out = w.desktop_address;
        if (buffer)
            list_segment_note_ref(self, buffer);
        if (!cached && buffer)
            w.buffer->Release(); // find_span's ref, when the cache did not take it over
        return true;
    }
    if (!cached && buffer)
        w.buffer->Release();
    return false;
}

// Root descriptors and buffer views: title GPU addresses become desktop ones. Address 0 stays 0.
u64 list_translate_address(ConsoleCommandList* self, u64 address, u64 size, GpuAccess access) {
    if (!address)
        return 0;
    u64 out = 0;
    if (list_window_address(self, address, size, &out))
        return out;
    if (!console_translate_gpu_address(address, size ? size : 1, access, &out))
        LOG_W_ONCE("d3d12", "GPU address 0x%llx is outside GPU-visible memory", address);
    return out;
}

// Root descriptors carry no size: what the shader reaches past the address must be mapped as well, and
// desktop root views have no bounds either. A constant buffer reaches at most 64 KiB (4096 vectors).
// Raw and structured buffers reach as far as the title's data goes, which nothing states: up to the end
// of its memory range (gpu_translate_reach stops there, at the end of the segment, at windowed pages and
// at pages windows would serve), capped so a view at the start of a large pool doesn't route all of it.
// The cap is a few MiB: every page in reach gets a tile (and, for unordered views, is written back to the
// CPU when it touches the page), so a larger one waits for measured tile and copy-back counts.
#define ROOT_CBV_REACH  KiB(64)
#define ROOT_VIEW_REACH MiB(4)

// Root views resolved lately. Once resolved, pages stay served (the page tables resolve stale ones again
// at their next flush, writable ones staying writable), so binding a view again only needs its first
// page translated instead of a walk over the whole reach. An entry is one word: the view's page, the
// epoch it was resolved in and whether for writing; read and written without locks (a torn or lost
// entry only costs a full resolution). Any list reset starts a new epoch, so ranges released and
// allocated again meanwhile are resolved again soon.
#define ROOT_VIEW_CACHE_BITS 12
#define ROOT_VIEW_EPOCH_BITS 26
static_assert(ROOT_VIEW_EPOCH_BITS + 2 + 32 <= 64, "root view cache entry layout");
static volatile u64 g_root_views[1u << ROOT_VIEW_CACHE_BITS];
static volatile long g_root_view_epoch;
static volatile long g_root_view_listener_added;

static void on_root_view_mapping_changed(const u8*, u64) {
    InterlockedIncrement(&g_root_view_epoch);
}

static u64 root_address(ConsoleCommandList* self, u64 address, u64 reach, GpuAccess access) {
    GpuAddress a;
    if (!address)
        return 0;
    u64 desk = 0;
    if (list_window_address(self, address, 1, &desk))
        return desk;
    volatile u64* cached = nullptr;
    u64 base_key = 0;
    u64 need_flags = 0;
    u64 seen = 0;
    // Writes skip the cache: GPU-written pages are tracked by 4 KiB sub-page, and a view at another offset
    // in a cached page writes sub-pages the cached one didn't mark.
    if (reach > 1 && access != GPU_WRITE) {
        u64 epoch = (u64)g_root_view_epoch & ((1ull << ROOT_VIEW_EPOCH_BITS) - 1);
        base_key = ((address >> MEM_PAGE_SHIFT) << (ROOT_VIEW_EPOCH_BITS + 2)) | (epoch << 2);
        need_flags = (reach > ROOT_CBV_REACH ? 2ull : 0ull) | (access == GPU_WRITE ? 1ull : 0ull);
        u64 hash = (address >> MEM_PAGE_SHIFT) * 0x9E3779B97F4A7C15ull;
        cached = &g_root_views[hash >> (64 - ROOT_VIEW_CACHE_BITS)];
        seen = *cached;
        // Resolved for writing serves reading; full reach (4 MiB) serves CBV reach (64 KiB).
        if ((seen & ~3ull) == base_key && (seen & need_flags) == need_flags)
            reach = 1;
    }
    // Reach-served window VAs are not segment-registered (the reach may resolve a window this call
    // creates): take the escaped disposition atomically with the exact translation returned.
    if (!gpu_translate_reach(address, reach, access, &a, true)) {
        LOG_W_ONCE("d3d12", "GPU address 0x%llx is outside GPU-visible memory", address);
        return 0;
    }
    if (cached && reach > 1)
        *cached = ((seen & ~3ull) == base_key) ? (base_key | (seen & 3ull) | need_flags) : (base_key | need_flags);
    u64 result = a.desktop_address;
    if (!a.permanent && a.buffer)
        a.buffer->Release(); // lease consumed; the escaped baseline keeps the window mapped
    return result;
}

// --- state -------------------------------------------------------------------------------------------

// Console topologies desktop D3D12 lacks (the triangle fan only on some GPUs).
#define CONSOLE_TOPOLOGY_TRIANGLE_FAN 6
#define CONSOLE_TOPOLOGY_LINE_LOOP    18
#define CONSOLE_TOPOLOGY_QUAD_LIST    19
#define CONSOLE_TOPOLOGY_QUAD_STRIP   20

static bool g_triangle_fans; // the desktop GPU draws triangle fans

static bool is_desktop_topology(u32 t) {
    return t <= D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP ||
           (t >= D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ && t <= D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ) ||
           (t >= D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST &&
            t <= D3D_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST);
}

// The topology the desktop list gets. Drivers program the value as given, and the GPU faults on one
// it doesn't know as soon as the list runs, so console-only values never reach them. A quad strip
// covers what a triangle strip does. Rectangle lists, line loops, quad lists and unsupported fans
// have no desktop form; they stand in as the list or strip of the same primitive type, and draws
// with them need expanding (the list state keeps the console topology for that).
static D3D12_PRIMITIVE_TOPOLOGY desktop_topology(D3D12_PRIMITIVE_TOPOLOGY topology) {
    u32 t = (u32)topology;
    if (is_desktop_topology(t) || (t == CONSOLE_TOPOLOGY_TRIANGLE_FAN && g_triangle_fans))
        return topology;
    if (t == CONSOLE_TOPOLOGY_QUAD_STRIP)
        return D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
    D3D12_PRIMITIVE_TOPOLOGY stand_in;
    switch (t) {
    case CONSOLE_TOPOLOGY_TRIANGLE_FAN:
    case CONSOLE_TOPOLOGY_RECT_LIST:
    case CONSOLE_TOPOLOGY_QUAD_LIST:
        stand_in = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        break;
    case CONSOLE_TOPOLOGY_LINE_LOOP:
        stand_in = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
        break;
    default:
        LOG_W_ONCE("d3d12", "IASetPrimitiveTopology: unknown topology %u; left undefined", t);
        return D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    }
    LOG_W_ONCE("d3d12",
               "primitive topology %u has no desktop equivalent; recorded as %d until draws expand it", t,
               stand_in);
    return stand_in;
}

// Tables used by the recording, deduplicated per list and mirrored at submission. Returns true if newly
// added (or on hash-probe overflow), false if this exact table was already noted in the current recording.
static bool list_note_table(ConsoleCommandList* self, ConsoleDescriptorHeap* heap, u32 first, u32 count,
                            u32 desktop_first) {
    if (!self->table_seen_gen)
        self->table_seen_gen = 1;
    u64 h = ((u64)(uintptr_t)heap >> 4) ^ ((u64)first * 0x9E3779B97F4A7C15ull) ^
            (((u64)desktop_first << 16) | (u64)count);
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    u32 mask = LIST_TABLE_SEEN_CAP - 1;
    u32 slot = (u32)(h >> 32) & mask;
    u32 gen = self->table_seen_gen;
    for (u32 p = 0; p < 8; p++) {
        ConsoleCommandList::TableSeen& e = self->table_seen[(slot + p) & mask];
        if (e.gen != gen) {
            e = {heap, first, count, desktop_first, gen};
            break;
        }
        if (e.heap == heap && e.first == first && e.count == count && e.desktop_first == desktop_first)
            return false;
    }
    if (self->table_count == self->table_capacity) {
        u32 capacity = self->table_capacity ? self->table_capacity * 2 : 256;
        void* grown = realloc(self->tables, capacity * sizeof(*self->tables));
        if (!grown)
            return true;
        self->tables = (ConsoleCommandList::TableUse*)grown;
        self->table_capacity = capacity;
    }
    self->tables[self->table_count++] = {heap, first, count, desktop_first};
    return true;
}

// Where shaders find a table: its own index, or a relocation in ring space the recording's allocator
// owns, which the list reuses while it binds the same table again (draws often rebind tables between
// other root changes).
static u32 list_place_table(ConsoleCommandList* self, ConsoleDescriptorHeap* heap, u32 first, u32 count) {
    if (first + count <= heap->identity_count)
        return first;
    if (!self->relocation_gen)
        self->relocation_gen = 1;
    static_assert((ARRAY_COUNT(self->relocations) & (ARRAY_COUNT(self->relocations) - 1)) == 0,
                  "relocations size power of two");
    u32 mask = ARRAY_COUNT(self->relocations) - 1;
    u32 base = ((first * 0x9E3779B1u) >> 24) & mask;
    u32 gen = self->relocation_gen;
    u32 empty = ~0u;
    for (u32 p = 0; p < 4; p++) {
        u32 idx = (base + p) & mask;
        ConsoleCommandList::Relocation& r = self->relocations[idx];
        if (r.gen != gen) {
            if (empty == ~0u)
                empty = idx;
            continue;
        }
        if (r.heap == heap && r.first == first && r.count == count)
            return r.desktop_first;
    }
    u32 desktop_first = console_descriptor_place(heap, self->allocator, first, count);
    if (desktop_first != ~0u) {
        u32 dst = empty != ~0u ? empty : base;
        self->relocations[dst] = {heap, first, count, desktop_first, gen};
    }
    return desktop_first;
}

// The slots of table parameter `index` the pipeline's programs read: what they load from, when that
// reaches past the root signature's ranges (`declared`).
static u32 table_reach(const ConsolePipelineState* pso, u32 index, u32 declared) {
    u32 extent = declared;
    for (u32 i = 0; pso && i < 2 && index < SHADER_MAX_ROOT_PARAMETERS; i++) {
        const ShaderProgram* p = pso->programs[i];
        if (p && p->state == PROGRAM_READY && p->binary.table_reach[index] != TABLE_REACH_UNKNOWN &&
            p->binary.table_reach[index] > extent)
            extent = p->binary.table_reach[index];
    }
    return extent;
}

// While a dump records (gpu/frame_dump.h): notes a texture a draw or dispatch reads, for the list's next
// snapshot (only textures: dumps snapshot nothing else).
static void note_dump_read(ConsoleCommandList* self, u64 address, char kind) {
    if (kind != 't' && kind != 'u')
        return;
    for (u32 i = 0; i < self->dump_read_count; i++)
        if (self->dump_reads[i] == address)
            return;
    if (self->dump_read_count == ARRAY_COUNT(self->dump_reads)) {
        self->dump_reads_more = true;
        return;
    }
    self->dump_reads[self->dump_read_count] = address;
    self->dump_read_kinds[self->dump_read_count++] = kind;
}

// Tables reaching further are looked through only this far (bindless heaps): the rest is "more".
#define DUMP_TABLE_SLOTS 1024

static void note_dump_table(ConsoleCommandList* self, const ConsoleDescriptorHeap* heap, u32 first, u32 count) {
    if (count > DUMP_TABLE_SLOTS) {
        count = DUMP_TABLE_SLOTS;
        self->dump_reads_more = true;
    }
    for (u32 i = 0; i < count; i++) {
        u64 address;
        char kind;
        if (console_descriptor_target(heap, first + i, &address, &kind))
            note_dump_read(self, address, kind);
    }
}

static void add_view(UserData* u, s8 parameter, bool unordered, u64 address) {
    if (parameter >= 0 && u->view_count < ARRAY_COUNT(u->views))
        u->views[u->view_count++] = {(u8)parameter, unordered, address};
}

static u32 resolve_root_table(ConsoleCommandList* self, const ConsoleRootSignature* rs, u32 param, u64 v,
                              bool dump_notes) {
    const ConsoleRootParameter& p = rs->layout.parameters[param];
    ConsoleDescriptorHeap* heap = self->state.heaps[p.sampler_table ? 1 : 0];
    u32 extent = table_reach(self->state.pipeline, param, rs->table_extent[param]);
    u32 desktop_first = heap ? list_place_table(self, heap, (u32)v, extent) : ~0u;
    if (desktop_first != ~0u) {
        list_note_table(self, heap, (u32)v, extent, desktop_first);
        if (dump_notes && !p.sampler_table && frame_dump_armed())
            note_dump_table(self, heap, (u32)v, extent);
    } else {
        // The work using it is skipped (table_unplaced): any other slot gives its program descriptors
        // that aren't its own, which can hang the GPU.
        LOG_W_ONCE("d3d12", "descriptor table at slot %llu has no shader-visible place", v);
        self->table_unplaced = true;
        desktop_first = 0;
    }
    return desktop_first *
           (p.sampler_table ? CONSOLE_DESCRIPTOR_SIZE_SAMPLER : CONSOLE_DESCRIPTOR_SIZE_RESOURCE);
}

static void emit_root_view(ID3D12GraphicsCommandList8* l, bool graphics, u8 parameter, bool unordered,
                           u64 address) {
    if (graphics && unordered)
        l->SetGraphicsRootUnorderedAccessView(parameter, address);
    else if (graphics)
        l->SetGraphicsRootShaderResourceView(parameter, address);
    else if (unordered)
        l->SetComputeRootUnorderedAccessView(parameter, address);
    else
        l->SetComputeRootShaderResourceView(parameter, address);
}

void list_build_user_data(ConsoleCommandList* self, bool graphics, UserData* out) {
    const RootArgs& args = graphics ? self->state.graphics : self->state.compute;
    const ConsoleRootSignature* rs = args.signature;
    out->valid = rs && rs->desktop;
    self->table_unplaced = false;
    out->image_dwords = 0;
    out->view_count = 0;
    if (!out->valid)
        return;
    u32 dwords = rs->user_dwords <= ARRAY_COUNT(out->image) ? rs->user_dwords : (u32)ARRAY_COUNT(out->image);
    out->image_dwords = (u8)dwords;
    if (dwords)
        memset(out->image, 0, (usize)dwords * sizeof(u32));
    // Compute shaders find root parameters lower than graphics ones.
    u32 shift = graphics ? 0 : CONSOLE_FIRST_ROOT_SGPR_GRAPHICS - CONSOLE_FIRST_ROOT_SGPR_COMPUTE;
    const D3D12_ROOT_SIGNATURE_DESC1* desc = rs->desc;
    for (u32 i = 0; i < desc->NumParameters && i < ROOT_MAX_PARAMETERS; i++) {
        u32 sgpr = rs->user_sgpr[i] - shift;
        u64 v = args.value[i];
        switch (args.kind[i]) {
        case ROOT_ARG_NONE:
            break;
        case ROOT_ARG_TABLE: {
            u32 val = resolve_root_table(self, rs, i, v, true);
            if (sgpr < ARRAY_COUNT(out->image))
                out->image[sgpr] = val;
            break;
        }
        case ROOT_ARG_CONSTANTS: {
            u32 count = desc->pParameters[i].Constants.Num32BitValues;
            if (sgpr + count <= ARRAY_COUNT(out->image))
                memcpy(&out->image[sgpr], &args.constants[rs->constant_offset[i]], count * sizeof(u32));
            break;
        }
        case ROOT_ARG_CBV:
        case ROOT_ARG_SRV:
            add_view(out, rs->desktop_parameter[i], false, v);
            break;
        case ROOT_ARG_UAV:
            add_view(out, rs->desktop_parameter[i], true, v);
            break;
        }
    }
    // The shadow of the bound resource heap, which translated programs index like the heap.
    ConsoleDescriptorHeap* resources = self->state.heaps[0];
    if (resources && resources->shadow)
        add_view(out, rs->shadow_parameter, false, resources->shadow_gpu);
    // The address directory and its miss record (gpu/address_directory.h), the same for every heap.
    // (Root signatures declare them only while the directory exists.)
    add_view(out, rs->directory_parameter, false, gpu_directory_address());
    add_view(out, rs->misses_parameter, true, gpu_directory_misses_address());
}

void list_emit_user_data(ID3D12GraphicsCommandList8* l, bool graphics, const UserData& u) {
    if (!u.valid)
        return;
    for (u32 i = 0; i < u.view_count; i++) {
        const UserData::View& v = u.views[i];
        emit_root_view(l, graphics, v.parameter, v.unordered, v.address);
    }
    if (u.image_dwords)
        graphics ? l->SetGraphicsRoot32BitConstants(0, u.image_dwords, u.image, 0)
                 : l->SetComputeRoot32BitConstants(0, u.image_dwords, u.image, 0);
}

static u32 ctz64(u64 x) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (u32)idx;
}

void list_flush_user_data(ConsoleCommandList* self, bool graphics) {
    u32 g = graphics ? 0 : 1;
    ListState& s = self->state;
    const RootArgs& args = graphics ? s.graphics : s.compute;
    const ConsoleRootSignature* rs = args.signature;
    self->table_unplaced = false;
    if (!rs || !rs->desktop)
        return;
    UserData& emitted = s.emitted_user_data[g];
    bool check_pso_tables = emitted.valid && s.emitted_table_pso[g] != s.pipeline &&
                            rs->table_param_mask != 0 && !frame_dump_armed();
    if (!s.user_data_dirty[g] && !check_pso_tables)
        return;
    u64 dirty = s.user_data_dirty[g] ? s.root_dirty_mask[g] : 0ull;
    s.user_data_dirty[g] = false;
    s.root_dirty_mask[g] = 0;
    if (check_pso_tables && dirty != ~0ull) {
        u64 tm = rs->table_param_mask & ~dirty;
        while (tm) {
            u32 i = ctz64(tm);
            tm &= tm - 1;
            if (args.kind[i] == ROOT_ARG_TABLE &&
                table_reach(s.emitted_table_pso[g], i, rs->table_extent[i]) !=
                    table_reach(s.pipeline, i, rs->table_extent[i]))
                dirty |= 1ull << i;
        }
        s.emitted_table_pso[g] = s.pipeline;
        if (!dirty)
            return;
    }
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    if (emitted.valid && dirty != ~0ull && !frame_dump_armed()) {
        const D3D12_ROOT_SIGNATURE_DESC1* desc = rs->desc;
        u32 num_params =
            desc->NumParameters < ROOT_MAX_PARAMETERS ? desc->NumParameters : ROOT_MAX_PARAMETERS;
        u32 shift = graphics ? 0 : CONSOLE_FIRST_ROOT_SGPR_GRAPHICS - CONSOLE_FIRST_ROOT_SGPR_COMPUTE;
        u32 min_dirty = emitted.image_dwords, max_dirty = 0;
        while (dirty) {
            u32 i = ctz64(dirty);
            dirty &= dirty - 1;
            if (i >= num_params)
                break;
            u32 sgpr = rs->user_sgpr[i] - shift;
            u64 v = args.value[i];
            switch (args.kind[i]) {
            case ROOT_ARG_NONE:
                break;
            case ROOT_ARG_TABLE: {
                u32 val = resolve_root_table(self, rs, i, v, false);
                if (sgpr < emitted.image_dwords && emitted.image[sgpr] != val) {
                    emitted.image[sgpr] = val;
                    if (sgpr < min_dirty)
                        min_dirty = sgpr;
                    if (sgpr > max_dirty)
                        max_dirty = sgpr;
                }
                break;
            }
            case ROOT_ARG_CONSTANTS: {
                u32 count = desc->pParameters[i].Constants.Num32BitValues;
                if (sgpr + count <= emitted.image_dwords) {
                    const u32* src = &args.constants[rs->constant_offset[i]];
                    for (u32 c = 0; c < count; c++) {
                        u32 idx = sgpr + c;
                        if (emitted.image[idx] != src[c]) {
                            emitted.image[idx] = src[c];
                            if (idx < min_dirty)
                                min_dirty = idx;
                            if (idx > max_dirty)
                                max_dirty = idx;
                        }
                    }
                }
                break;
            }
            case ROOT_ARG_CBV:
            case ROOT_ARG_SRV:
            case ROOT_ARG_UAV: {
                s8 param = rs->desktop_parameter[i];
                if (param >= 0) {
                    bool unordered = args.kind[i] == ROOT_ARG_UAV;
                    bool same = false;
                    bool found = false;
                    for (u32 j = 0; j < emitted.view_count; j++) {
                        if (emitted.views[j].parameter == (u8)param) {
                            same = emitted.views[j].unordered == unordered && emitted.views[j].address == v;
                            emitted.views[j].unordered = unordered;
                            emitted.views[j].address = v;
                            found = true;
                            break;
                        }
                    }
                    if (!found && emitted.view_count < ARRAY_COUNT(emitted.views))
                        emitted.views[emitted.view_count++] = {(u8)param, unordered, v};
                    if (!same)
                        emit_root_view(self->desktop, graphics, (u8)param, unordered, v);
                }
                break;
            }
            }
        }
        if (min_dirty < emitted.image_dwords) {
            u32 count = max_dirty - min_dirty + 1;
            graphics
                ? self->desktop->SetGraphicsRoot32BitConstants(0, count, &emitted.image[min_dirty], min_dirty)
                : self->desktop->SetComputeRoot32BitConstants(0, count, &emitted.image[min_dirty], min_dirty);
        }
    } else {
        UserData u;
        list_build_user_data(self, graphics, &u);
        list_emit_user_data(self->desktop, graphics, u);
        if (u.valid) {
            emitted.valid = true;
            emitted.image_dwords = u.image_dwords;
            emitted.view_count = u.view_count;
            if (u.image_dwords)
                memcpy(emitted.image, u.image, (usize)u.image_dwords * sizeof(u32));
            if (u.view_count)
                memcpy(emitted.views, u.views, (usize)u.view_count * sizeof(UserData::View));
        }
        s.emitted_table_pso[g] = s.pipeline;
    }
    if (self->table_unplaced) { // placed again for the next work
        s.user_data_dirty[g] = true;
        s.root_dirty_mask[g] = ~0ull;
    }
    if (t0) {
        self->prof_ticks[CL_PROF_USER_DATA] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_USER_DATA]++;
    }
}

// Sets everything the list had set on a fresh desktop list.
static void apply_state(ConsoleCommandList* self) {
    ListState& s = self->state;
    ID3D12GraphicsCommandList8* l = self->desktop;
    if (self->type == D3D12_COMMAND_LIST_TYPE_COPY)
        return;
    ID3D12DescriptorHeap* heaps[2];
    u32 heap_count = 0;
    for (u32 i = 0; i < 2; i++)
        if (s.heaps[i])
            heaps[heap_count++] = s.heaps[i]->visible;
    if (heap_count)
        l->SetDescriptorHeaps(heap_count, heaps);
    if (s.bound)
        l->SetPipelineState(s.bound);
    // Signatures and root arguments reach the new list with the next draw or dispatch.
    s.bound_signature[0] = s.bound_signature[1] = nullptr;
    s.emitted_user_data[0].valid = s.emitted_user_data[1].valid = false;
    s.root_dirty_mask[0] = s.root_dirty_mask[1] = ~0ull;
    self->state.user_data_dirty[1] = true;
    if (s.predication)
        l->SetPredication(s.predication, s.predication_offset, s.predication_op);
    if (self->type != D3D12_COMMAND_LIST_TYPE_DIRECT)
        return;
    self->state.user_data_dirty[0] = true;
    if (s.topology != D3D_PRIMITIVE_TOPOLOGY_UNDEFINED)
        l->IASetPrimitiveTopology(desktop_topology(s.topology));
    for (u32 i = 0; i < D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT; i++)
        if (s.vertex_buffer_mask & (1u << i))
            l->IASetVertexBuffers(i, 1, &s.vertex_buffers[i]);
    if (s.has_index_buffer)
        l->IASetIndexBuffer(&s.index_buffer);
    if (s.viewport_count)
        l->RSSetViewports(s.viewport_count, s.viewports);
    if (s.scissor_count)
        l->RSSetScissorRects(s.scissor_count, s.scissors);
    if (s.has_targets)
        l->OMSetRenderTargets(s.render_target_count, s.render_target_count ? s.render_targets : nullptr,
                              FALSE, s.has_depth ? &s.depth : nullptr);
    if (s.has_blend_factor)
        l->OMSetBlendFactor(s.blend_factor);
    if (s.has_stencil_ref)
        l->OMSetFrontAndBackStencilRef(s.stencil_front, s.stencil_back);
    if (s.has_depth_bounds)
        l->OMSetDepthBounds(s.depth_min, s.depth_max);
    list_apply_x_state(self);
}

void list_restore_state(ConsoleCommandList* self) {
    list_end_indirect_batch(self); // the external work may have written anything
    apply_state(self);
}

// --- segments ----------------------------------------------------------------------------------------

// Starts recording segment `index` on the list's allocator: a new desktop list, or a closed one
// from an earlier recording reset onto the allocator.
static HRESULT begin_segment(ConsoleCommandList* self, u32 index) {
    // A batch's pass sits in the part before: what runs between the parts (fence waits, deferred
    // dispatches) may write the records. Ended first, so a part that fails to start leaves no batch
    // whose pass is in a closed list.
    list_end_indirect_batch(self);
    if (index == self->segment_capacity) {
        u32 capacity = self->segment_capacity ? self->segment_capacity * 2 : 2;
        ListSegment* grown = (ListSegment*)realloc(self->segments, capacity * sizeof(ListSegment));
        if (!grown)
            return E_OUTOFMEMORY;
        memset(grown + self->segment_capacity, 0, (capacity - self->segment_capacity) * sizeof(ListSegment));
        self->segments = grown;
        self->segment_capacity = capacity;
    }
    ID3D12CommandAllocator* desktop_alloc = console_allocator_desktop(self->allocator);
    if (!desktop_alloc)
        return E_OUTOFMEMORY;
    ListSegment& seg = self->segments[index];
    HRESULT hr;
    if (seg.list && self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE && seg.captured) {
        // A parent segment already executed this recording: its baked commands must not be reset
        // in place from under it. Retire this instance (parents hold their own refs) and record
        // the bundle's next recording on a fresh desktop list.
        gpu_retire(seg.list);
        seg.list = nullptr;
        seg.captured = false;
    }
    if (seg.list) {
        hr = seg.list->Reset(desktop_alloc, nullptr);
    } else {
        hr = self->device->CreateCommandList(0, self->type, desktop_alloc, nullptr, IID_PPV_ARGS(&seg.list));
        if (SUCCEEDED(hr))
            gpu_set_name(seg.list, "title list %p part %u", (void*)self, index);
    }
    if (SUCCEEDED(hr)) {
        gpu_dred_reset_list(seg.list);
    }
    if (FAILED(hr)) {
        LOG_E("d3d12", "cannot start part %u of a command list (0x%08lx)", index, (unsigned long)hr);
        return hr;
    }
    seg.fence = nullptr;
    seg.deferred = nullptr;
    seg.closed = false;
    self->desktop = seg.list;
    self->segment_count = index + 1;
    return S_OK;
}

// What the parts reference: their fences and deferred dispatches (queues holding them back keep their
// own references).
static void release_segment_refs(ConsoleCommandList* self, bool free_arrays = false) {
    for (u32 i = 0; i < self->segment_count; i++) {
        ListSegment& seg = self->segments[i];
        if (seg.fence)
            seg.fence->Release();
        if (seg.deferred)
            deferred_dispatch_release(seg.deferred);
        seg.fence = nullptr;
        seg.deferred = nullptr;
        // Baked-VA backing: window buffers and executed bundle lists, deferred so in-flight
        // executions of this recording finish first (fence delay covers flight, the segment
        // lifetime above covers future replay).
        if (seg.ref_count) {
            gpu_retire_batch(seg.refs, seg.ref_count);
            seg.ref_count = 0;
        }
        if (free_arrays) {
            free(seg.refs);
            seg.refs = nullptr;
            seg.ref_capacity = 0;
        }
    }
    if (free_arrays) {
        for (u32 i = self->segment_count; i < self->segment_capacity; i++) {
            free(self->segments[i].refs);
            self->segments[i].refs = nullptr;
            self->segments[i].ref_capacity = 0;
        }
    }
}

// Closes the part being recorded. A part that doesn't close holds an invalid command: it is left out of
// submissions (see ListSegment::closed), logged with what desktop D3D12 said.
static void close_segment(ConsoleCommandList* self) {
    ListSegment& seg = self->segments[self->segment_count - 1];
    if (self->type != D3D12_COMMAND_LIST_TYPE_COPY && self->type != D3D12_COMMAND_LIST_TYPE_BUNDLE)
        gpu_directory_report(self->desktop, false);
    gpu_dred_close_list(self->desktop);
    HRESULT hr = self->desktop->Close();
    seg.closed = SUCCEEDED(hr);
    if (FAILED(hr) && !gpu_device_lost(hr)) {
        static volatile long logged = 0;
        if (log_once_flag(&logged))
            LOG_E("d3d12",
                  "part %u of a command list doesn't close (0x%08lx): it recorded an invalid command; "
                  "parts like it are left out of submissions (run with --gpu-debug to see which command)",
                  self->segment_count - 1, (unsigned long)hr);
    }
}

// Closes the part being recorded with `between` (its sync and what that references, taken over) after
// it, and goes on recording a new part with the same state. Recording.
static bool split(ConsoleCommandList* self, const ListSegment& between) {
    close_segment(self);
    ListSegment& seg = self->segments[self->segment_count - 1];
    seg.sync = between.sync;
    seg.fence = between.fence;
    seg.value = between.value;
    seg.counter = between.counter;
    seg.deferred = between.deferred;
    if (FAILED(begin_segment(self, self->segment_count))) {
        // Keep recording somewhere: the rest of the list goes nowhere, as after a failed Reset.
        self->recording = false;
        return false;
    }
    apply_state(self);
    return true;
}

bool list_split(ConsoleCommandList* self, ListSyncKind sync, ID3D12Fence* fence, u64 value, u64 counter) {
    if (!self->recording)
        return false;
    fence->AddRef();
    ListSegment between = {};
    between.sync = sync;
    between.fence = fence;
    between.value = value;
    between.counter = counter;
    return split(self, between);
}

bool list_split_targets(ConsoleCommandList* self) {
    if (!self->recording)
        return false;
    ListSegment between = {};
    between.sync = LIST_SYNC_TARGETS;
    return split(self, between);
}

bool list_split_deferred(ConsoleCommandList* self, DeferredDispatch* work) {
    if (!self->recording) {
        deferred_dispatch_release(work);
        return false;
    }
    ListSegment between = {};
    between.sync = LIST_SYNC_DEFERRED;
    between.deferred = work;
    return split(self, between);
}

// --- lifetime ----------------------------------------------------------------------------------------

static void list_destroy(void* object) {
    ConsoleCommandList* self = (ConsoleCommandList*)object;
    for (u32 k = 0; k < self->win_cache_count; k++) {
        if (self->win_cache[k].buffer) {
            gpu_retire(self->win_cache[k].buffer);
            self->win_cache[k].buffer = nullptr;
        }
    }
    release_segment_refs(self, true);
    for (u32 i = 0; i < self->segment_capacity; i++)
        gpu_retire(self->segments[i].list);
    free(self->segments);
    free(self->tables);
    free(self->built_structures);
    list_targets_free(self);
}

static D3D12_COMMAND_LIST_TYPE WINAPI list_get_type(ConsoleCommandList* self) {
    return self->type;
}

static HRESULT WINAPI list_close(ConsoleCommandList* self) {
    if (!self->recording)
        return E_FAIL;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    self->recording = false;
    list_end_indirect_batch(self);
    close_segment(self);
    if (self->table_count)
        console_descriptor_mirror_relocated_tables(self->tables, self->table_count);
    if (t0) {
        static const ProfStat k_cl_stats[CL_PROF_COUNT] = {
            PROF_CL_DRED_MARKER, PROF_CL_USER_DATA, PROF_CL_PIPELINE,  PROF_CL_BARRIER,
            PROF_CL_INDIRECT,    PROF_CL_DRAW_CALL, PROF_CL_ROOT_ADDR, PROF_CL_OTHER_CMD,
        };
        for (u32 b = 0; b < CL_PROF_COUNT; b++) {
            if (self->prof_counts[b]) {
                prof_add_batch(k_cl_stats[b], self->prof_counts[b], prof_qpc_to_us(self->prof_ticks[b]));
                self->prof_ticks[b] = 0;
                self->prof_counts[b] = 0;
            }
        }
        u64 dur_us = prof_qpc_to_us(prof_now_qpc() - t0);
        prof_record(PROF_CL_CLOSE, dur_us, 0, dur_us >= 200 ? "d3d12" : nullptr,
                    dur_us >= 200 ? "CLClose" : nullptr);
    }
    return S_OK; // a part that didn't close is left out of submissions; the title's list stays usable
}

static HRESULT WINAPI list_reset_x(ConsoleCommandList* self, ConsoleCommandAllocator* allocator,
                                   void* initial_state, UINT flags) {
    if (!allocator)
        return E_INVALIDARG;
    cpu_steer_render_thread();
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    memset(self->prof_ticks, 0, sizeof(self->prof_ticks));
    memset(self->prof_counts, 0, sizeof(self->prof_counts));
    // Lists are created recording. Titles may reset one straight away, which desktop D3D12 only
    // allows once it's closed.
    if (self->recording)
        self->desktop->Close();
    release_segment_refs(self);
    // A queue may still hold the last recording back (it references the desktop lists itself); once that
    // submission has been handed to the desktop queue, resetting the old desktop lists in place is safe.
    if (self->held_back) {
        bool still_held =
            self->held_back_slot == GPU_NO_QUEUE ||
            !gpu_queue_executed(self->held_back_slot, self->held_back_generation, self->held_back_number);
        if (still_held) {
            IUnknown* to_retire[16];
            u32 n = 0;
            for (u32 i = 0; i < self->segment_capacity; i++) {
                if (self->segments[i].list) {
                    to_retire[n++] = self->segments[i].list;
                    self->segments[i].list = nullptr;
                    if (n == ARRAY_COUNT(to_retire)) {
                        gpu_retire_batch(to_retire, n);
                        n = 0;
                    }
                }
            }
            if (n)
                gpu_retire_batch(to_retire, n);
        }
        self->held_back = false;
        self->held_back_slot = GPU_NO_QUEUE;
    }
    // A new recording: desktop D3D12 lets it run while the last one still does.
    self->submitted_slot = GPU_NO_QUEUE;
    self->open_queries = 0;
    self->dump_event_depth = 0;
    self->dump_read_count = 0;
    self->dump_reads_more = false;
    self->open_occlusion_count = 0;
    if ((++self->reset_count & 1023u) == 0)
        InterlockedIncrement(&g_root_view_epoch); // periodic safety refresh (mapping changes also bump epoch)
    memset(&self->state, 0, sizeof(self->state));
    self->table_count = 0;
    self->built_structure_count = 0;
    if (++self->table_seen_gen == 0) {
        memset(self->table_seen, 0, sizeof(self->table_seen));
        self->table_seen_gen = 1;
    }
    if (++self->relocation_gen == 0) {
        memset(self->relocations, 0, sizeof(self->relocations));
        self->relocation_gen = 1;
    }
    list_targets_reset(self);
    list_end_indirect_batch(self); // its table was in the last recording's allocator memory
    self->allocator = allocator;
    HRESULT hr = begin_segment(self, 0);
    self->recording = SUCCEEDED(hr);
    if (self->recording)
        self->state.pipeline = (ConsolePipelineState*)initial_state;
    (void)flags; // sync and state-minimizing hints for the console command processor
    if (t0)
        prof_add_batch(PROF_CL_RESET, 1, prof_qpc_to_us(prof_now_qpc() - t0));
    return hr;
}

static HRESULT WINAPI list_reset(ConsoleCommandList* self, ConsoleCommandAllocator* allocator,
                                 void* initial_state) {
    return list_reset_x(self, allocator, initial_state, 0);
}

static void WINAPI list_clear_state(ConsoleCommandList* self, void* pso) {
    list_end_indirect_batch(self); // predication goes too
    self->desktop->ClearState(nullptr);
    memset(&self->state, 0, sizeof(self->state));
    self->state.pipeline = (ConsolePipelineState*)pso;
}

// --- barriers and synchronization --------------------------------------------------------------------

static void WINAPI list_resource_barrier(ConsoleCommandList* self, UINT count,
                                         const D3D12_RESOURCE_BARRIER* barriers) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    list_end_indirect_batch(self);
    console_record_resource_barriers(self, count, barriers);
    list_targets_resource_barriers(self, count, barriers);
    if (t0) {
        self->prof_ticks[CL_PROF_BARRIER] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_BARRIER]++;
    }
}

// The flags only control how the console splits the barrier into cache and pipeline operations.
static void WINAPI list_resource_barrier_x(ConsoleCommandList* self, UINT count,
                                           const D3D12_RESOURCE_BARRIER* barriers, UINT, void* actions) {
    if (actions)
        LOG_W_ONCE("d3d12", "ResourceBarrierX: summary actions are not reported");
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    list_end_indirect_batch(self);
    console_record_resource_barriers(self, count, barriers);
    list_targets_resource_barriers(self, count, barriers);
    if (t0) {
        self->prof_ticks[CL_PROF_BARRIER] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_BARRIER]++;
    }
}

static void WINAPI list_barrier(ConsoleCommandList* self, UINT count, const D3D12_BARRIER_GROUP* groups) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    list_end_indirect_batch(self);
    console_record_barrier_groups(self, count, groups);
    list_targets_barrier_groups(self, count, groups);
    if (t0) {
        self->prof_ticks[CL_PROF_BARRIER] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_BARRIER]++;
    }
}

// Console cache flushes and pipeline waits; on desktop, a barrier covering everything.
// Console cache flushes and pipeline waits; on desktop, a barrier covering everything, or nothing for
// flags desktop drivers handle themselves (see console_sync_needs_barrier): titles issue instruction
// cache invalidations on their own, which would otherwise drain the GPU for nothing.
static void WINAPI list_sync_x(ConsoleCommandList* self, UINT flags, UINT, UINT64, SIZE_T) {
    list_end_indirect_batch(self);
    if (console_sync_needs_barrier(flags))
        console_record_full_barrier(self->desktop);
}

static void WINAPI list_flush_pipeline_x(ConsoleCommandList* self, UINT flags, UINT64, SIZE_T) {
    list_end_indirect_batch(self);
    if (console_flush_needs_barrier(flags))
        console_record_full_barrier(self->desktop);
}

// The GPU waits until a value in memory compares as asked. Titles wait for counters (fences
// included) to reach a value, which is a wait on the desktop fence following the counter; other
// waits have no desktop equivalent.
static void wait_value(ConsoleCommandList* self, u64 address, D3D12_COMPARISON_FUNC func, u64 value,
                       u64 mask) {
    // Orders later work after earlier work on console even where it is skipped here: no batch of indirect
    // record checks spans it (see list_execute_indirect).
    list_end_indirect_batch(self);
    ID3D12Fence* fence = mask == UINT64_MAX ? console_sync_fence(address) : nullptr;
    if (!fence || (func != D3D12_COMPARISON_FUNC_GREATER_EQUAL && func != D3D12_COMPARISON_FUNC_GREATER)) {
        LOG_W_ONCE("d3d12", "GPU wait on 0x%llx (comparison %d, mask 0x%llx) is not supported; skipped",
                   address, func, mask);
        return;
    }
    list_split(self, LIST_SYNC_WAIT, fence, func == D3D12_COMPARISON_FUNC_GREATER ? value + 1 : value,
               address);
}

static void WINAPI list_wait_32bit_value_x(ConsoleCommandList* self, UINT64 address,
                                           D3D12_COMPARISON_FUNC func, UINT value, UINT mask, UINT) {
    wait_value(self, address, func, value, mask == UINT32_MAX ? UINT64_MAX : mask);
}

static void WINAPI list_wait_64bit_value_x(ConsoleCommandList* self, UINT64 address,
                                           D3D12_COMPARISON_FUNC func, UINT64 value, UINT) {
    wait_value(self, address, func, value, UINT64_MAX);
}

// --- pipeline state and root arguments ---------------------------------------------------------------

static void WINAPI list_set_pipeline_state(ConsoleCommandList* self, void* pso) {
    ConsolePipelineState* next = (ConsolePipelineState*)pso;
    if (self->state.pipeline != next || self->state.has_sample_mask_x) {
        self->state.resolved_pipeline[0] = nullptr;
        self->state.resolved_pipeline[1] = nullptr;
    }
    self->state.pipeline = next;           // the desktop one is found at the next draw
    self->state.has_sample_mask_x = false; // a new pipeline brings back its own sample mask
}

static void WINAPI list_set_descriptor_heaps(ConsoleCommandList* self, UINT count,
                                             ConsoleDescriptorHeap** heaps) {
    ConsoleDescriptorHeap* next[2] = {nullptr, nullptr};
    ID3D12DescriptorHeap* desktop[2];
    u32 n = 0;
    for (UINT i = 0; i < count && n < 2; i++) {
        ConsoleDescriptorHeap* heap = heaps[i];
        if (!heap || !heap->visible)
            continue;
        next[heap->desktop_type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER ? 1 : 0] = heap;
        desktop[n++] = heap->visible;
    }
    if (next[0] == self->state.heaps[0] && next[1] == self->state.heaps[1])
        return;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    self->state.heaps[0] = next[0];
    self->state.heaps[1] = next[1];
    self->desktop->SetDescriptorHeaps(n, desktop);
    // Re-bind root signatures after a heap change: AMD RDNA requires SetDescriptorHeaps before
    // Set*RootSignature for CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED root signatures (as apply_state does).
    self->state.bound_signature[0] = self->state.bound_signature[1] = nullptr;
    self->state.emitted_user_data[0].valid = self->state.emitted_user_data[1].valid = false;
    self->state.root_dirty_mask[0] = self->state.root_dirty_mask[1] = ~0ull;
    // Tables are placed in the bound heaps and the shadow is the resource heap's: both go again.
    self->state.user_data_dirty[0] = self->state.user_data_dirty[1] = true;
    if (t0) {
        self->prof_ticks[CL_PROF_OTHER_CMD] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_OTHER_CMD]++;
    }
}

// A new root signature drops the arguments set for the old one.
static void set_root_signature(ConsoleCommandList* self, bool graphics, ConsoleRootSignature* signature) {
    u32 g = graphics ? 0 : 1;
    RootArgs& args = graphics ? self->state.graphics : self->state.compute;
    if (args.signature != signature) {
        memset(args.kind, ROOT_ARG_NONE, sizeof(args.kind));
        args.signature = signature;
        self->state.emitted_user_data[g].valid = false;
        self->state.user_data_dirty[g] = true;
    } else if (!self->state.emitted_user_data[g].valid) {
        self->state.user_data_dirty[g] = true;
    }
}

static void WINAPI list_set_compute_root_signature(ConsoleCommandList* self,
                                                   ConsoleRootSignature* signature) {
    set_root_signature(self, false, signature);
}

static void WINAPI list_set_graphics_root_signature(ConsoleCommandList* self,
                                                    ConsoleRootSignature* signature) {
    set_root_signature(self, true, signature);
}

static bool record_root_arg(ConsoleCommandList* self, bool graphics, UINT index, RootArgKind kind,
                            u64 value) {
    RootArgs* args = graphics ? &self->state.graphics : &self->state.compute;
    if (index >= ROOT_MAX_PARAMETERS)
        return false;
    if (args->kind[index] == kind && args->value[index] == value &&
        (kind != ROOT_ARG_TABLE || !frame_dump_armed()))
        return true;
    args->kind[index] = kind;
    args->value[index] = value;
    u32 g = graphics ? 0 : 1;
    self->state.root_dirty_mask[g] |= 1ull << index;
    self->state.user_data_dirty[g] = true;
    return true;
}

// Root constants are kept at their parameter's place among all of the signature's constants.
static bool record_root_constants(ConsoleCommandList* self, bool graphics, UINT index, UINT count,
                                  const void* values, UINT offset) {
    RootArgs* args = graphics ? &self->state.graphics : &self->state.compute;
    if (!args->signature || index >= ROOT_MAX_PARAMETERS)
        return false;
    u32 start = args->signature->constant_offset[index] + offset;
    if (start + count > ARRAY_COUNT(args->constants))
        return false;
    if (args->kind[index] == ROOT_ARG_CONSTANTS &&
        memcmp(&args->constants[start], values, count * sizeof(u32)) == 0)
        return true;
    u32 g = graphics ? 0 : 1;
    self->state.root_dirty_mask[g] |= 1ull << index;
    self->state.user_data_dirty[g] = true;
    memcpy(&args->constants[start], values, count * sizeof(u32));
    args->kind[index] = ROOT_ARG_CONSTANTS;
    return true;
}

static void WINAPI list_set_compute_root_descriptor_table(ConsoleCommandList* self, UINT index,
                                                          D3D12_GPU_DESCRIPTOR_HANDLE table) {
    u32 slot;
    if (list_descriptor_index(self, table.ptr, &slot))
        record_root_arg(self, false, index, ROOT_ARG_TABLE, slot);
}

static void WINAPI list_set_graphics_root_descriptor_table(ConsoleCommandList* self, UINT index,
                                                           D3D12_GPU_DESCRIPTOR_HANDLE table) {
    u32 slot;
    if (list_descriptor_index(self, table.ptr, &slot))
        record_root_arg(self, true, index, ROOT_ARG_TABLE, slot);
}

static void WINAPI list_set_compute_root_32bit_constant(ConsoleCommandList* self, UINT index, UINT value,
                                                        UINT offset) {
    record_root_constants(self, false, index, 1, &value, offset);
}

static void WINAPI list_set_graphics_root_32bit_constant(ConsoleCommandList* self, UINT index, UINT value,
                                                         UINT offset) {
    record_root_constants(self, true, index, 1, &value, offset);
}

static void WINAPI list_set_compute_root_32bit_constants(ConsoleCommandList* self, UINT index, UINT count,
                                                         const void* values, UINT offset) {
    record_root_constants(self, false, index, count, values, offset);
}

static void WINAPI list_set_graphics_root_32bit_constants(ConsoleCommandList* self, UINT index, UINT count,
                                                          const void* values, UINT offset) {
    record_root_constants(self, true, index, count, values, offset);
}

static void WINAPI list_set_compute_root_cbv(ConsoleCommandList* self, UINT index, UINT64 address) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 a = root_address(self, address, ROOT_CBV_REACH, GPU_READ);
    record_root_arg(self, false, index, ROOT_ARG_CBV, a);
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_set_graphics_root_cbv(ConsoleCommandList* self, UINT index, UINT64 address) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 a = root_address(self, address, ROOT_CBV_REACH, GPU_READ);
    record_root_arg(self, true, index, ROOT_ARG_CBV, a);
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_set_compute_root_srv(ConsoleCommandList* self, UINT index, UINT64 address) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 a = root_address(self, address, ROOT_VIEW_REACH, GPU_READ);
    record_root_arg(self, false, index, ROOT_ARG_SRV, a);
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_set_graphics_root_srv(ConsoleCommandList* self, UINT index, UINT64 address) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 a = root_address(self, address, ROOT_VIEW_REACH, GPU_READ);
    record_root_arg(self, true, index, ROOT_ARG_SRV, a);
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_set_compute_root_uav(ConsoleCommandList* self, UINT index, UINT64 address) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 a = root_address(self, address, ROOT_VIEW_REACH, GPU_WRITE);
    record_root_arg(self, false, index, ROOT_ARG_UAV, a);
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_set_graphics_root_uav(ConsoleCommandList* self, UINT index, UINT64 address) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u64 a = root_address(self, address, ROOT_VIEW_REACH, GPU_WRITE);
    record_root_arg(self, true, index, ROOT_ARG_UAV, a);
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

// --- input assembly, rasterizer and output merger ----------------------------------------------------

static void WINAPI list_ia_set_primitive_topology(ConsoleCommandList* self,
                                                  D3D12_PRIMITIVE_TOPOLOGY topology) {
    if (self->state.topology == topology)
        return;
    if ((self->state.topology == CONSOLE_TOPOLOGY_RECT_LIST) != (topology == CONSOLE_TOPOLOGY_RECT_LIST))
        self->state.resolved_pipeline[0] = nullptr;
    self->state.topology = topology;
    self->desktop->IASetPrimitiveTopology(desktop_topology(topology));
}

static void WINAPI list_ia_set_index_buffer(ConsoleCommandList* self, const D3D12_INDEX_BUFFER_VIEW* view) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    ListState& s = self->state;
    s.has_index_buffer = view != nullptr;
    if (!view) {
        self->desktop->IASetIndexBuffer(nullptr);
    } else {
        s.index_buffer = *view;
        s.index_buffer.BufferLocation =
            list_translate_address(self, view->BufferLocation, view->SizeInBytes, GPU_READ);
        self->desktop->IASetIndexBuffer(&s.index_buffer);
    }
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_ia_set_vertex_buffers(ConsoleCommandList* self, UINT start, UINT count,
                                              const D3D12_VERTEX_BUFFER_VIEW* views) {
    ListState& s = self->state;
    if (start >= ARRAY_COUNT(s.vertex_buffers))
        return;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    if (count > ARRAY_COUNT(s.vertex_buffers) - start)
        count = ARRAY_COUNT(s.vertex_buffers) - start;
    for (UINT i = 0; i < count; i++) {
        D3D12_VERTEX_BUFFER_VIEW& v = s.vertex_buffers[start + i];
        if (views) {
            v = views[i];
            v.BufferLocation = list_translate_address(self, v.BufferLocation, v.SizeInBytes, GPU_READ);
            s.vertex_buffer_mask |= 1u << (start + i);
        } else {
            v = {};
            s.vertex_buffer_mask &= ~(1u << (start + i));
        }
    }
    self->desktop->IASetVertexBuffers(start, count, views ? &s.vertex_buffers[start] : nullptr);
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_rs_set_viewports(ConsoleCommandList* self, UINT count,
                                         const D3D12_VIEWPORT* viewports) {
    ListState& s = self->state;
    s.viewport_count = count < ARRAY_COUNT(s.viewports) ? count : ARRAY_COUNT(s.viewports);
    memcpy(s.viewports, viewports, s.viewport_count * sizeof(D3D12_VIEWPORT));
    self->desktop->RSSetViewports(s.viewport_count, s.viewports);
}

static void WINAPI list_rs_set_scissor_rects(ConsoleCommandList* self, UINT count, const D3D12_RECT* rects) {
    ListState& s = self->state;
    s.scissor_count = count < ARRAY_COUNT(s.scissors) ? count : ARRAY_COUNT(s.scissors);
    memcpy(s.scissors, rects, s.scissor_count * sizeof(D3D12_RECT));
    self->desktop->RSSetScissorRects(s.scissor_count, s.scissors);
}

static void WINAPI list_om_set_blend_factor(ConsoleCommandList* self, const FLOAT factor[4]) {
    ListState& s = self->state;
    static const f32 k_default[4] = {1.0f, 1.0f, 1.0f, 1.0f}; // what a null factor means
    memcpy(s.blend_factor, factor ? factor : k_default, sizeof(s.blend_factor));
    s.has_blend_factor = true;
    self->desktop->OMSetBlendFactor(s.blend_factor);
}

static void WINAPI list_om_set_front_and_back_stencil_ref(ConsoleCommandList* self, UINT front, UINT back) {
    ListState& s = self->state;
    s.stencil_front = front;
    s.stencil_back = back;
    s.has_stencil_ref = true;
    self->desktop->OMSetFrontAndBackStencilRef(front, back);
}

static void WINAPI list_om_set_stencil_ref(ConsoleCommandList* self, UINT ref) {
    list_om_set_front_and_back_stencil_ref(self, ref, ref);
}

static void WINAPI list_om_set_depth_bounds(ConsoleCommandList* self, FLOAT min, FLOAT max) {
    ListState& s = self->state;
    s.depth_min = min;
    s.depth_max = max;
    s.has_depth_bounds = true;
    self->desktop->OMSetDepthBounds(min, max);
}

static void WINAPI list_om_set_render_targets(ConsoleCommandList* self, UINT count,
                                              const D3D12_CPU_DESCRIPTOR_HANDLE* targets, BOOL single_range,
                                              const D3D12_CPU_DESCRIPTOR_HANDLE* depth) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    ListState& s = self->state;
    if (count > ARRAY_COUNT(s.render_targets))
        count = ARRAY_COUNT(s.render_targets);
    // Console descriptors are 1:1 with desktop ones, so a range stays a range; each target is
    // kept on its own for reapplying.
    D3D12_CPU_DESCRIPTOR_HANDLE first;
    if (count && single_range) {
        DescriptorSlot slot;
        if (!console_descriptor_slots(targets[0].ptr, count, &slot)) {
            if (t0) {
                self->prof_ticks[CL_PROF_OTHER_CMD] += prof_now_qpc() - t0;
                self->prof_counts[CL_PROF_OTHER_CMD]++;
            }
            return;
        }
        first = slot.cpu;
        for (UINT i = 0; i < count; i++)
            s.render_targets[i].ptr = first.ptr + i * slot.desktop_stride;
    } else {
        for (UINT i = 0; i < count; i++)
            if (!list_cpu_descriptor(targets[i].ptr, 1, &s.render_targets[i])) {
                if (t0) {
                    self->prof_ticks[CL_PROF_OTHER_CMD] += prof_now_qpc() - t0;
                    self->prof_counts[CL_PROF_OTHER_CMD]++;
                }
                return;
            }
    }
    s.has_depth = depth && list_cpu_descriptor(depth->ptr, 1, &s.depth);
    s.render_target_count = count;
    s.has_targets = true;
    s.resolved_pipeline[0] = nullptr;
    // Output formats for the desktop pipelines draws need, and the target textures draws write (noted
    // with the next draw).
    PipelineOutputs& o = s.outputs;
    memset(&o, 0, sizeof(o));
    o.render_target_count = (u8)count;
    o.sample_count = 1;
    memset(s.bound_targets, 0, sizeof(s.bound_targets));
    s.targets_pending = 0;
    for (UINT i = 0; i < count; i++) {
        u64 handle = single_range ? targets[0].ptr + i * CONSOLE_DESCRIPTOR_SIZE_RTV : targets[i].ptr;
        TargetViewInfo info;
        if (view_target_info(handle, &info)) {
            o.render_target_formats[i] = (u8)info.format;
            o.sample_count = (u8)info.samples;
            s.bound_targets[i] = info.target;
            s.bound_target_ranges[i] = info.range;
            s.targets_pending |= info.target ? (u16)(1u << i) : 0;
        }
    }
    if (s.has_depth) {
        TargetViewInfo info;
        if (view_target_info(depth->ptr, &info)) {
            o.depth_format = (u8)info.format;
            o.sample_count = (u8)info.samples;
            const u32 d = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;
            s.bound_targets[d] = info.read_only ? 0 : info.target;
            s.bound_target_ranges[d] = info.range;
            s.targets_pending |= s.bound_targets[d] ? (u16)(1u << d) : 0;
        }
    }
    self->desktop->OMSetRenderTargets(count, count ? s.render_targets : nullptr, FALSE,
                                      s.has_depth ? &s.depth : nullptr);
    if (t0) {
        self->prof_ticks[CL_PROF_OTHER_CMD] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_OTHER_CMD]++;
    }
}

// --- render passes -----------------------------------------------------------------------------------
//
// A render pass is render targets bound with what happens to their contents at its start and end.
// Recorded as the targets bound and cleared where the pass begins with clears: the same results, as
// keeping contents is always a valid outcome of discarding them. Desktop render passes would bring
// nothing for desktop GPUs, and they'd need the same descriptor translation anyway.

static void WINAPI list_begin_render_pass(ConsoleCommandList* self, UINT count,
                                          const D3D12_RENDER_PASS_RENDER_TARGET_DESC* targets,
                                          const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC* depth, UINT flags) {
    (void)flags; // UAV writes are always allowed outside passes; suspending and resuming splits nothing here
    D3D12_CPU_DESCRIPTOR_HANDLE handles[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT];
    if (count > ARRAY_COUNT(handles))
        count = ARRAY_COUNT(handles);
    for (UINT i = 0; i < count; i++)
        handles[i] = targets[i].cpuDescriptor;
    list_om_set_render_targets(self, count, handles, FALSE, depth ? &depth->cpuDescriptor : nullptr);
    self->state.in_render_pass = true;
    bool resolves = false;
    for (UINT i = 0; i < count; i++) {
        D3D12_CPU_DESCRIPTOR_HANDLE d;
        if (targets[i].BeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR &&
            list_cpu_descriptor(targets[i].cpuDescriptor.ptr, 1, &d)) {
            list_targets_clear(self, targets[i].cpuDescriptor.ptr, false);
            self->desktop->ClearRenderTargetView(d, targets[i].BeginningAccess.Clear.ClearValue.Color, 0,
                                                 nullptr);
        }
        resolves |= targets[i].EndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE;
    }
    if (depth) {
        u32 clear = 0;
        if (depth->DepthBeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR)
            clear |= D3D12_CLEAR_FLAG_DEPTH;
        if (depth->StencilBeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR)
            clear |= D3D12_CLEAR_FLAG_STENCIL;
        D3D12_CPU_DESCRIPTOR_HANDLE d;
        if (clear && list_cpu_descriptor(depth->cpuDescriptor.ptr, 1, &d)) {
            list_targets_clear(self, depth->cpuDescriptor.ptr, true);
            self->desktop->ClearDepthStencilView(
                d, (D3D12_CLEAR_FLAGS)clear, depth->DepthBeginningAccess.Clear.ClearValue.DepthStencil.Depth,
                depth->StencilBeginningAccess.Clear.ClearValue.DepthStencil.Stencil, 0, nullptr);
        }
        resolves |= depth->DepthEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE ||
                    depth->StencilEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE;
    }
    // A resolve needs its textures in resolve layouts, which the pass would change to and back; the
    // title's barriers keep them as render targets.
    if (resolves)
        LOG_W_ONCE("d3d12", "render passes ending in resolves aren't supported; the targets aren't resolved");
}

static void WINAPI list_end_render_pass(ConsoleCommandList* self) {
    self->state.in_render_pass = false;
}

// --- bundles -----------------------------------------------------------------------------------------

// A console bundle recorded onto a desktop bundle (one part: bundles neither signal nor wait). The
// desktop list leaves the bundle with the bundle's pipeline, root arguments and input state; the
// console list's own state goes on again so later commands see what the title set.
//
// Not D3D12's inheritance: the bundle's draws flush the root arguments the bundle itself recorded, not
// the caller's, and what the bundle sets doesn't carry over to the caller. Titles relying on either
// draw differently (warned once).
static void WINAPI list_execute_bundle(ConsoleCommandList* self, ConsoleCommandList* bundle) {
    if (!bundle || bundle->type != D3D12_COMMAND_LIST_TYPE_BUNDLE || bundle->segment_count != 1 ||
        !bundle->segments[0].closed || self->type != D3D12_COMMAND_LIST_TYPE_DIRECT) {
        LOG_W_ONCE("d3d12", "ExecuteBundle with an unclosed or unsplittable bundle skipped");
        return;
    }
    LOG_W_ONCE("d3d12", "ExecuteBundle: bundles don't inherit root arguments from the calling list, nor pass "
                        "their state back to it");
    list_end_indirect_batch(self); // its work may write memory
    // The parent segment retains the actual immutable bundle recording and every window backing
    // its baked addresses, across independent parents, backlog and later replay.
    bundle->segments[0].captured = true;
    list_segment_note_ref(self, bundle->segments[0].list);
    for (u32 r = 0; r < bundle->segments[0].ref_count; r++)
        list_segment_note_ref(self, bundle->segments[0].refs[r]);
    self->desktop->ExecuteBundle(bundle->segments[0].list);
    // Its descriptor tables are mirrored again when this list is submitted.
    for (u32 t = 0; t < bundle->table_count; t++) {
        const ConsoleCommandList::TableUse& use = bundle->tables[t];
        list_note_table(self, use.heap, use.first, use.count, use.desktop_first);
    }
    apply_state(self);
}

// --- debug markers -----------------------------------------------------------------------------------

// PIX event data passes through as is, so graphics debuggers show the title's own markers.
static void WINAPI list_set_marker(ConsoleCommandList* self, UINT metadata, const void* data, UINT size) {
    gpu_dred_record_marker(self->desktop, nullptr);
    self->desktop->SetMarker(metadata, data, size);
}

static void WINAPI list_begin_event(ConsoleCommandList* self, UINT metadata, const void* data, UINT size) {
    self->desktop->BeginEvent(metadata, data, size);
    if (frame_dump_enabled()) {
        if (self->dump_event_depth < ARRAY_COUNT(self->dump_events))
            frame_dump_event_name(metadata, data, size, self->dump_events[self->dump_event_depth],
                                  sizeof(self->dump_events[0]));
        self->dump_event_depth++;
    }
}

static void WINAPI list_end_event(ConsoleCommandList* self) {
    self->desktop->EndEvent();
    if (self->dump_event_depth)
        self->dump_event_depth--;
}

// --- memory from the allocator -------------------------------------------------------------------------

// GPU-visible memory living as long as the list's allocator recording (command_allocator.cpp).
static void* WINAPI list_allocate_from_command_allocator_x(ConsoleCommandList* self, UINT size,
                                                           UINT alignment) {
    return self->allocator ? console_allocator_allocate(self->allocator, size, alignment) : nullptr;
}

static const ConsoleEntry k_list_impl[] = {
    CONSOLE_ENTRY(8, list_get_type),
    CONSOLE_ENTRY(9, list_close),
    CONSOLE_ENTRY(10, list_reset),
    CONSOLE_ENTRY(11, list_clear_state),
    CONSOLE_ENTRY(20, list_ia_set_primitive_topology),
    CONSOLE_ENTRY(21, list_rs_set_viewports),
    CONSOLE_ENTRY(22, list_rs_set_scissor_rects),
    CONSOLE_ENTRY(23, list_om_set_blend_factor),
    CONSOLE_ENTRY(24, list_om_set_stencil_ref),
    CONSOLE_ENTRY(25, list_set_pipeline_state),
    CONSOLE_ENTRY(26, list_resource_barrier),
    CONSOLE_ENTRY(27, list_execute_bundle),
    CONSOLE_ENTRY(32, list_set_descriptor_heaps),
    CONSOLE_ENTRY(33, list_set_compute_root_signature),
    CONSOLE_ENTRY(34, list_set_graphics_root_signature),
    CONSOLE_ENTRY(35, list_set_compute_root_descriptor_table),
    CONSOLE_ENTRY(36, list_set_graphics_root_descriptor_table),
    CONSOLE_ENTRY(37, list_set_compute_root_32bit_constant),
    CONSOLE_ENTRY(38, list_set_graphics_root_32bit_constant),
    CONSOLE_ENTRY(39, list_set_compute_root_32bit_constants),
    CONSOLE_ENTRY(40, list_set_graphics_root_32bit_constants),
    CONSOLE_ENTRY(41, list_set_compute_root_cbv),
    CONSOLE_ENTRY(42, list_set_graphics_root_cbv),
    CONSOLE_ENTRY(43, list_set_compute_root_srv),
    CONSOLE_ENTRY(44, list_set_graphics_root_srv),
    CONSOLE_ENTRY(45, list_set_compute_root_uav),
    CONSOLE_ENTRY(46, list_set_graphics_root_uav),
    CONSOLE_ENTRY(47, list_ia_set_index_buffer),
    CONSOLE_ENTRY(48, list_ia_set_vertex_buffers),
    CONSOLE_ENTRY(50, list_om_set_render_targets),
    CONSOLE_ENTRY(56, list_set_marker),
    CONSOLE_ENTRY(57, list_begin_event),
    CONSOLE_ENTRY(58, list_end_event),
    CONSOLE_ENTRY(69, list_flush_pipeline_x),
    CONSOLE_ENTRY(70, list_om_set_depth_bounds),
    CONSOLE_ENTRY(73, list_wait_32bit_value_x),
    CONSOLE_ENTRY(74, list_wait_64bit_value_x),
    CONSOLE_ENTRY(109, list_om_set_depth_bounds),
    CONSOLE_ENTRY(115, list_begin_render_pass),
    CONSOLE_ENTRY(116, list_end_render_pass),
    CONSOLE_ENTRY(131, list_sync_x),
    CONSOLE_ENTRY(132, list_sync_x),
    CONSOLE_ENTRY(139, list_reset_x),
    CONSOLE_ENTRY(140, list_resource_barrier_x),
    CONSOLE_ENTRY(146, list_barrier),
    CONSOLE_ENTRY(147, list_om_set_front_and_back_stencil_ref),
    CONSOLE_ENTRY(148, list_allocate_from_command_allocator_x),
};

void console_command_list_init() {
    // All sources' entries in one table.
    static ConsoleEntry s_entries[ARRAY_COUNT(k_list_impl) + 128];
    u32 n = 0;
    for (u32 i = 0; i < ARRAY_COUNT(k_list_impl); i++)
        s_entries[n++] = k_list_impl[i];
    SLUDGE_ASSERT(n + k_list_work_entry_count + k_list_x_entry_count <= ARRAY_COUNT(s_entries));
    for (u32 i = 0; i < k_list_work_entry_count; i++)
        s_entries[n++] = k_list_work_entries[i];
    for (u32 i = 0; i < k_list_x_entry_count; i++)
        s_entries[n++] = k_list_x_entries[i];
    console_command_list_x_init();
    if (InterlockedCompareExchange(&g_root_view_listener_added, 1, 0) == 0)
        mem_add_mapping_listener(on_root_view_mapping_changed);
    g_list_table = console_build_table("ID3D12GraphicsCommandList", k_command_list_entries,
                                       ARRAY_COUNT(k_command_list_entries), s_entries, n);
    D3D12_FEATURE_DATA_D3D12_OPTIONS15 o15 = {};
    g_triangle_fans =
        SUCCEEDED(gpu_device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS15, &o15, sizeof(o15))) &&
        o15.TriangleFanSupported;
}

HRESULT console_create_closed_command_list(ConsoleDevice* device, D3D12_COMMAND_LIST_TYPE type, REFIID iid,
                                           void** out) {
    if (type > D3D12_COMMAND_LIST_TYPE_COPY) {
        LOG_E("d3d12", "CreateCommandList1: list type %d not supported yet", type);
        return E_NOTIMPL;
    }
    // No segment until the first Reset brings an allocator to record on.
    ConsoleCommandList* list =
        (ConsoleCommandList*)console_alloc(sizeof(ConsoleCommandList), &k_list_class, g_list_table, nullptr);
    list->type = type;
    list->device = device->desktop;
    list->submitted_slot = GPU_NO_QUEUE;
    list->held_back_slot = GPU_NO_QUEUE;
    return console_return(list, iid, out);
}

HRESULT console_create_command_list(ConsoleDevice* device, const ConsoleCommandListDesc* desc,
                                    ConsoleCommandAllocator* allocator, void* initial_state, REFIID iid,
                                    void** out) {
    if (!desc || !allocator)
        return E_INVALIDARG;
    if (desc->type > D3D12_COMMAND_LIST_TYPE_COPY) {
        LOG_E("d3d12", "CreateCommandListX: list type %d not supported yet", desc->type);
        return E_NOTIMPL;
    }
    // The segments own the desktop lists, so the object itself has no desktop counterpart.
    ConsoleCommandList* list =
        (ConsoleCommandList*)console_alloc(sizeof(ConsoleCommandList), &k_list_class, g_list_table, nullptr);
    list->type = desc->type;
    list->device = device->desktop;
    list->allocator = allocator;
    list->submitted_slot = GPU_NO_QUEUE;
    list->held_back_slot = GPU_NO_QUEUE;
    HRESULT hr = begin_segment(list, 0);
    LOG_D("d3d12", "CreateCommandListX(type %d, flags 0x%x, barrier batch %u) -> 0x%08lx", desc->type,
          desc->flags, desc->resource_barrier_batch_size, (unsigned long)hr);
    if (FAILED(hr)) {
        console_release(list);
        return hr;
    }
    list->recording = true;
    // Keep the guest PSO; the draw or dispatch resolves its desktop variant.
    list->state.pipeline = (ConsolePipelineState*)initial_state;
    return console_return(list, iid, out);
}
