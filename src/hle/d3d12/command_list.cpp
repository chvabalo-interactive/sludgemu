// Console ID3D12GraphicsCommandList (direct, compute, copy and bundle lists share the class):
// lifetime, splitting, barriers and state.
//
// The console class can write command packets inline, straight into its command buffer, when the
// put buffer's limit pointers leave room. We keep every limit null, so the title's inlined methods
// always take their fallback path through the function table, and the whole recording arrives
// here at API level, where it's recorded onto a desktop command list as it comes. Xbox One lists have a
// smaller put buffer whose limits lie elsewhere, but within the same zeroed public members.
//
// Console command lists can signal and wait on fences in GPU memory mid-list. Desktop queues only
// signal and wait between command lists, so a console list is a series of desktop lists (segments)
// with a fence operation between each two, run in order at submission. Every segment after the
// first starts with the state the list had set (ListState).

#include "hle/d3d12/command_list.h"
#include "hle/d3d12/device.h"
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
#include "gpu/rt_structures.h"
#include "gpu/shader_programs.h"
#include "hle/d3d12/barriers.h"
#include "hle/d3d12/command_fixups.h"
#include "hle/d3d12/console_iids.h"
#include "hle/d3d12/d3d12_tables.h"
#include "hle/d3d12/deferred_dispatch.h"
#include "hle/d3d12/depth_twins.h"
#include "hle/d3d12/descriptor_shadow.h"
#include "hle/d3d12/root_view_cache.h"
#include "hle/d3d12/target_tiles.h"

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

// Recorded by the same functions onto desktop copy lists, but with a smaller table.
static const GUID* const k_dma_list_iids[] = {&__uuidof(ID3D12Object), &__uuidof(ID3D12DeviceChild),
                                              &__uuidof(ID3D12CommandList), &IID_ConsoleDmaCommandList};
static const ConsoleClass k_dma_list_class = {"ID3D12XboxDmaCommandList", k_dma_list_iids,
                                              ARRAY_COUNT(k_dma_list_iids), list_destroy};

static void* const* g_list_table = nullptr;
static void* const* g_dma_list_table = nullptr;

// --- shared helpers ----------------------------------------------------------------------------------

static u32 ctz64(u64 x) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (u32)idx;
}

static u32 heap_kind(const ConsoleDescriptorHeap* heap) {
    return heap->desktop_type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER ? 1 : 0;
}

// The shader-visible heap holding a console GPU descriptor handle, and the slot there (desktop and
// console heaps match). Console handles are addresses, good whether or not their heap is bound.
static bool find_gpu_descriptor(const ConsoleCommandList* list, u64 handle, ConsoleDescriptorHeap** out_heap,
                                u32* out_slot) {
    ConsoleDescriptorHeap* heap = nullptr;
    for (ConsoleDescriptorHeap* h : list->state.heaps)
        if (h && handle >= (u64)h->memory && (handle - (u64)h->memory) / h->stride < h->desc.NumDescriptors)
            heap = h;
    if (!heap)
        heap = console_descriptor_heap(handle);
    if (!heap || !heap->visible) {
        LOG_W_ONCE("d3d12", "descriptor table 0x%llx is not in a shader-visible descriptor heap", handle);
        return false;
    }
    *out_heap = heap;
    *out_slot = (u32)((handle - (u64)heap->memory) / heap->stride);
    return true;
}

static void bind_heaps(ConsoleCommandList* self, ConsoleDescriptorHeap* const next[2]) {
    if (next[0] == self->state.heaps[0] && next[1] == self->state.heaps[1])
        return;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    ID3D12DescriptorHeap* desktop[2];
    u32 n = 0;
    for (u32 i = 0; i < 2; i++) {
        self->state.heaps[i] = next[i];
        if (next[i])
            desktop[n++] = next[i]->visible;
    }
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

bool list_gpu_descriptor(ConsoleCommandList* self, u64 handle, D3D12_GPU_DESCRIPTOR_HANDLE* out) {
    ConsoleDescriptorHeap* heap;
    u32 slot;
    if (!find_gpu_descriptor(self, handle, &heap, &slot))
        return false;
    if (slot >= heap->identity_count) {
        LOG_W_ONCE("d3d12", "descriptor 0x%llx is past its heap's shader-visible slots", handle);
        return false;
    }
    ConsoleDescriptorHeap* next[2] = {self->state.heaps[0], self->state.heaps[1]};
    next[heap_kind(heap)] = heap;
    bind_heaps(self, next);
    out->ptr = heap->visible_gpu_start + (u64)slot * heap->desktop_stride;
    return true;
}

// Whether a program of the pipeline may read table parameter `index`.
static bool table_read(const ConsolePipelineState* pso, u32 index) {
    for (u32 i = 0; pso && i < PIPELINE_PROGRAMS && index < SHADER_MAX_ROOT_PARAMETERS; i++) {
        const ShaderProgram* p = pso->programs[i];
        if (p && (p->state != PROGRAM_READY || p->binary.table_reach[index]))
            return true;
    }
    return false;
}

bool list_bind_table_heaps(ConsoleCommandList* self, bool graphics) {
    ListState& s = self->state;
    u32 g = graphics ? 0 : 1;
    const RootArgs& args = graphics ? s.graphics : s.compute;
    if (!args.signature || (!s.user_data_dirty[g] && s.emitted_table_pso[g] == s.pipeline))
        return true;
    ConsoleDescriptorHeap* tables[2] = {};
    for (u64 mask = args.signature->table_param_mask; mask; mask &= mask - 1) {
        u32 i = ctz64(mask);
        if (args.kind[i] != ROOT_ARG_TABLE || !table_read(s.pipeline, i))
            continue;
        ConsoleDescriptorHeap*& heap = tables[heap_kind(args.heap[i])];
        if (heap && heap != args.heap[i]) {
            LOG_W_ONCE("d3d12", "work with descriptor tables in two heaps of a type skipped");
            return false;
        }
        heap = args.heap[i];
    }
    for (u32 i = 0; i < 2; i++)
        if (!tables[i])
            tables[i] = s.title_heaps[i] ? s.title_heaps[i] : s.heaps[i];
    bind_heaps(self, tables);
    return true;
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

static void list_bundle_note_pt_pin(ConsoleCommandList* self, u64 page_base, u64 page_bytes);

ID3D12Resource* list_buffer_range(ConsoleCommandList* self, void* console_resource, u64 at, u64 size,
                                  GpuAccess access, u64* out_offset, u64* out_gpu_va) {
    *out_offset = 0;
    if (out_gpu_va)
        *out_gpu_va = 0;
    ConsoleResource* r = (ConsoleResource*)console_resource;
    if (!r)
        return nullptr;
    if (r->desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        ID3D12Resource* d = console_resource_desktop(r, out_offset, access);
        if (out_gpu_va && d)
            *out_gpu_va = d->GetGPUVirtualAddress() + *out_offset;
        return d;
    }
    // Past the end of the buffer the work reaches title memory the buffer doesn't hold: translated as it is,
    // with no cached translation of the buffer (that one is bounded to the buffer, see
    // console_resource_desktop).
    bool past_end = at >= r->desc.Width;
    u64 va = r->gpu_address + at;
    u64 rem = past_end ? 0 : r->desc.Width - at;
    u64 bytes = past_end ? (size ? size : 1) : (!size || size > rem) ? rem : size;
    if (access == GPU_READ && self && self->allocator && !past_end) {
        ID3D12Resource* cached_res = nullptr;
        u64 cached_off = 0, cached_va = 0;
        bool cached_pt = false;
        if (console_resource_buffer_cached(r, access, &cached_res, &cached_off, &cached_va, &cached_pt) &&
            (!cached_pt || console_allocator_has_pt_pin(self->allocator, va, bytes))) {
            if (cached_pt && self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
                u64 page_base = ALIGN_DOWN(va, MEM_PAGE_SIZE);
                u64 page_bytes = ALIGN_UP(va + bytes, MEM_PAGE_SIZE) - page_base;
                list_bundle_note_pt_pin(self, page_base, page_bytes);
            }
            *out_offset = cached_off + at;
            if (out_gpu_va)
                *out_gpu_va = cached_va + cached_off + at;
            return cached_res;
        }
    }
    GpuAddress a;
    bool reads_window = (r->desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
    // Writes here are copies and resolves, whose callers note what they wrote (list_note_written).
    PtTrackedWrites tracked_writes;
    // Baked into the recording: allocator owns any page-table pin for the lifetime of the recording. The work
    // recorded with it (copies, indirect arguments and counts, predication, query resolves) reaches the
    // range and nothing more of its pages: a bounded translation (see Reach in gpu/page_tables.cpp).
    if (!list_translate_gpu(self, va, bytes, access, &a, false, reads_window, true))
        return nullptr;
    if (past_end && access == GPU_WRITE)
        gpu_page_tables_note_untracked(va, bytes); // list_note_written notes nothing past the buffer
    *out_offset = a.offset;
    if (out_gpu_va)
        *out_gpu_va = a.desktop_address;
    if (!a.permanent && a.buffer) {
        // Root/vertex-range VA: the current segment consumes the lease (recorded addresses stay backed
        // until the segment is reset/destroyed); with no live segment, fall back to escaped retention.
        if (self && self->work->segments && self->work->segment_count) {
            list_segment_note_ref(self, a.buffer);
            a.buffer->Release();
        } else {
            gpu_window_escape_buffer(a.buffer, va, bytes);
        }
    }
    return a.buffer;
}

// Records a strong reference on the current segment: the segment's baked desktop addresses stay
// backed until the segment is reset/destroyed (release_segment_refs), however often the segment
// (or a bundle it executed) is submitted or replayed in between. Deduped per segment.
void list_segment_note_ref(ConsoleCommandList* self, IUnknown* object) {
    if (!object || !self->work->segments || !self->work->segment_count)
        return;
    ListSegment& seg = self->work->segments[self->work->segment_count - 1];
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

static void list_bundle_note_pt_pin(ConsoleCommandList* self, u64 page_base, u64 page_bytes) {
    if (!self || !page_bytes)
        return;
    for (u32 i = 0; i < self->bundle_pt_pin_count; i++) {
        if (pt_pin_span_contains(self->bundle_pt_pins[i], page_base, page_bytes))
            return;
    }
    if (self->bundle_pt_pin_count == self->bundle_pt_pin_capacity) {
        u32 capacity = self->bundle_pt_pin_capacity ? self->bundle_pt_pin_capacity * 2 : 16;
        PtPinSpan* grown = (PtPinSpan*)realloc(self->bundle_pt_pins, capacity * sizeof(PtPinSpan));
        if (!grown)
            FATAL("out of memory tracking bundle page-table pins");
        self->bundle_pt_pins = grown;
        self->bundle_pt_pin_capacity = capacity;
    }
    self->bundle_pt_pins[self->bundle_pt_pin_count++] = {page_base, page_bytes};
}

bool list_translate_gpu(ConsoleCommandList* self, u64 address, u64 size, GpuAccess access, GpuAddress* out,
                        bool escape_window, bool reads_window, bool bounded, bool* out_was_pt) {
    u64 need = size ? size : 1;
    ConsoleCommandAllocator* alloc = self ? self->allocator : nullptr;
    if (!alloc) {
        // Defensive fallback without an allocator: keep sticky route pin.
        return gpu_translate(address, need, access, out, out_was_pt, escape_window, reads_window, false,
                             nullptr, true, bounded);
    }
    bool already = console_allocator_has_pt_pin(alloc, address, need);
    bool was_pt = false;
    bool pt_pinned = false;
    if (!gpu_translate(address, need, access, out, &was_pt, escape_window, reads_window, !already, &pt_pinned,
                       false, bounded))
        return false;
    if (out_was_pt)
        *out_was_pt = was_pt;
    if (pt_pinned) {
        u64 page_base = ALIGN_DOWN(address, MEM_PAGE_SIZE);
        u64 page_bytes = ALIGN_UP(address + need, MEM_PAGE_SIZE) - page_base;
        console_allocator_add_pt_pin(alloc, page_base, page_bytes);
    }
    if (was_pt && self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
        u64 page_base = ALIGN_DOWN(address, MEM_PAGE_SIZE);
        u64 page_bytes = ALIGN_UP(address + need, MEM_PAGE_SIZE) - page_base;
        list_bundle_note_pt_pin(self, page_base, page_bytes);
    }
    return true;
}

bool list_translate_gpu_address(ConsoleCommandList* self, u64 address, u64 size, GpuAccess access,
                                u64* desktop_address, bool bounded) {
    GpuAddress a;
    if (!list_translate_gpu(self, address, size, access, &a, true, false, bounded))
        return false;
    *desktop_address = a.desktop_address;
    if (!a.permanent && a.buffer)
        a.buffer->Release();
    return true;
}

static RootViewEpochTable g_root_view_epochs;

static inline u32 root_page_slot(u64 page_idx) {
    return (u32)(((page_idx * 0x9E3779B1u) >> 28) &
                 (ARRAY_COUNT(((ConsoleCommandList*)nullptr)->root_page_cache) - 1));
}

// Entries hand out addresses in their pages without translating again (list_translate_address, root_address),
// so they hold only pages kept current whole: a page a bounded translation left partial must go through
// gpu_translate, which widens it for an unbounded access (gpu_page_tables_kept_whole).
static bool store_root_page_cache(ConsoleCommandList* self, u64 page_va, u64 desktop_page_va, u32 epoch,
                                  u32 pin_pages, u8 flags) {
    if (!self || !pin_pages || pin_pages > 0xFFFFu ||
        root_view_epoch_read(&g_root_view_epochs, page_va) != epoch ||
        !gpu_page_tables_kept_whole(page_va, (u64)pin_pages << MEM_PAGE_SHIFT))
        return false;
    if (!self->root_page_gen)
        self->root_page_gen = 1;
    ConsoleCommandList::RootPageEntry& e = self->root_page_cache[root_page_slot(page_va >> MEM_PAGE_SHIFT)];
    // Replaced whole, never merged: the pages an entry covers are the ones pinned for its own flags,
    // so flags of another view must not be added to a span pinned without them.
    e = {page_va, desktop_page_va, epoch, self->root_page_gen, (u16)pin_pages, flags, 0};
    return true;
}

u64 list_translate_address(ConsoleCommandList* self, u64 address, u64 size, GpuAccess access,
                           bool* out_cacheable) {
    if (out_cacheable)
        *out_cacheable = false;
    if (!address)
        return 0;
    u64 need = size ? size : 1;
    bool single_bucket = address + need >= address &&
                         (address >> ROOT_VIEW_EPOCH_SHIFT) == ((address + need - 1) >> ROOT_VIEW_EPOCH_SHIFT);
    u64 page_va = ALIGN_DOWN(address, MEM_PAGE_SIZE);
    u32 cur_epoch = 0;
    bool can_cache = single_bucket && access == GPU_READ && self && self->allocator;
    if (can_cache) {
        cur_epoch = root_view_epoch_read(&g_root_view_epochs, page_va);
        if (self->root_page_gen) {
            const ConsoleCommandList::RootPageEntry& re =
                self->root_page_cache[root_page_slot(page_va >> MEM_PAGE_SHIFT)];
            if (re.list_gen == self->root_page_gen && re.page_va == page_va && re.epoch == cur_epoch) {
                u64 off = address - page_va;
                u64 span = (u64)re.pin_pages << MEM_PAGE_SHIFT;
                if (need <= span - off) {
                    if (out_cacheable)
                        *out_cacheable = true;
                    return re.desktop_page_va + off;
                }
            }
        }
    }
    u64 out = 0;
    if (list_window_address(self, address, size, &out))
        return out;
    GpuAddress a;
    bool was_pt = false;
    if (!list_translate_gpu(self, address, need, access, &a, true, false, true, &was_pt)) {
        LOG_W_ONCE("d3d12", "GPU address 0x%llx is outside GPU-visible memory", address);
        return 0;
    }
    out = a.desktop_address;
    if (can_cache && was_pt) {
        u64 page_end = ALIGN_UP(address + need, MEM_PAGE_SIZE);
        u64 pin_pages = (page_end - page_va) >> MEM_PAGE_SHIFT;
        if (pin_pages && pin_pages <= 0xFFFFu &&
            store_root_page_cache(self, page_va, out - (address - page_va), cur_epoch, (u32)pin_pages, 0) &&
            out_cacheable && single_bucket)
            *out_cacheable = true;
    }
    if (!a.permanent && a.buffer)
        a.buffer->Release();
    return out;
}

// Root descriptors carry no size: what the shader reaches past the address must be mapped as well, and
// desktop root views have no bounds either. A constant buffer reaches at most 64 KiB (4096 vectors).
// Raw and structured buffers reach as far as the title's data goes, which nothing states: up to the end
// of its memory range (gpu_translate_reach stops there, at the end of the segment, at windowed pages and
// at pages windows would serve), capped so a view at the start of a large pool doesn't route all of it.
// The cap is a few MiB: every page in reach gets a tile (and, for unordered views, is written back to the
// CPU when it touches the page), so a larger one waits for measured tile and copy-back counts:
// ROOT_VIEW_REACH.
#define ROOT_CBV_REACH KiB(64)

// Root views resolved lately. Once resolved, pages stay served while pinned, so a later binding in the
// same bucket epoch avoids walking mem_query_range / prefers_window: the entry records the exact page count
// pinned for that reach, allowing the same allocator to reuse its pin or a new allocator to acquire one
// lock-free via gpu_page_tables_try_pin (falling back to full gpu_translate_reach on any change).
// Entry layout (64 bits, read and written without locks):
//   [63:39] page (25 bits: address >> MEM_PAGE_SHIFT)
//   [38:10] epoch (29 bits)
//   [ 9: 3] pin_pages (7 bits: 1..65 pages)
//   [ 2: 0] flags (bit 0: write, bit 1: wide > ROOT_CBV_REACH, bit 2: unaligned start offset)
#define ROOT_VIEW_CACHE_BITS 12
static_assert(ROOT_VIEW_FLAG_BITS + ROOT_VIEW_PAGES_BITS + ROOT_VIEW_EPOCH_BITS + ROOT_VIEW_PAGE_BITS == 64,
              "root view cache entry layout");
static_assert(((u64)(PT_MAX_SEGMENTS + 1) << (PT_SEGMENT_SHIFT - MEM_PAGE_SHIFT)) <=
                  (1ull << ROOT_VIEW_PAGE_BITS),
              "root view cache page bits");
static_assert((ROOT_VIEW_REACH >> MEM_PAGE_SHIFT) + 2 <= (1u << ROOT_VIEW_PAGES_BITS),
              "root view cache pin_pages bits");
static_assert(ROOT_VIEW_REACH == (1ull << ROOT_VIEW_EPOCH_SHIFT), "root view epoch bucket covers reach");
static volatile u64 g_root_views[1u << ROOT_VIEW_CACHE_BITS];
static volatile long g_root_view_listener_added;

static void on_root_view_mapping_changed(const MemChange* changes, u32 count) {
    for (u32 i = 0; i < count; i++)
        root_view_epoch_bump_range(&g_root_view_epochs, (u64)changes[i].base, changes[i].size);
}

void console_root_views_changed(u64 address, u64 size) {
    root_view_epoch_bump_range(&g_root_view_epochs, address, size);
}

static u64 root_address(ConsoleCommandList* self, u64 address, u64 reach, GpuAccess access,
                        bool* out_cacheable = nullptr) {
    if (out_cacheable)
        *out_cacheable = false;
    GpuAddress a;
    if (!address)
        return 0;
    ConsoleCommandAllocator* alloc = self ? self->allocator : nullptr;
    u64 page_va = ALIGN_DOWN(address, MEM_PAGE_SIZE);
    u64 page_idx = address >> MEM_PAGE_SHIFT;
    u32 cur_epoch = 0;
    u8 rp_flags = 0;
    volatile u64* cached = nullptr;
    u64 base_key = 0;
    u64 need_flags = 0;
    u64 seen = 0;
    const u64 key_mask = ~((1ull << (ROOT_VIEW_PAGES_BITS + ROOT_VIEW_FLAG_BITS)) - 1);
    const u32 pages_mask = (1u << ROOT_VIEW_PAGES_BITS) - 1;
    // Writes skip the cache: GPU-written pages are tracked by 4 KiB sub-page, and a view at another offset
    // in a cached page writes sub-pages the cached one didn't mark.
    if (reach > 1 && access != GPU_WRITE && alloc) {
        cur_epoch = root_view_epoch_read(&g_root_view_epochs, page_va);
        rp_flags = (u8)((reach > ROOT_CBV_REACH ? 1u : 0u) | ((address & (MEM_PAGE_SIZE - 1)) ? 2u : 0u));
        if (self->root_page_gen) {
            const ConsoleCommandList::RootPageEntry& re = self->root_page_cache[root_page_slot(page_idx)];
            if (re.list_gen == self->root_page_gen && re.page_va == page_va && re.epoch == cur_epoch &&
                (re.flags & rp_flags) == rp_flags) {
                if (out_cacheable)
                    *out_cacheable = true;
                return re.desktop_page_va + (address - page_va);
            }
        }
        if (page_idx < (1ull << ROOT_VIEW_PAGE_BITS)) {
            u64 epoch = (u64)cur_epoch & ((1ull << ROOT_VIEW_EPOCH_BITS) - 1);
            base_key = (page_idx << (ROOT_VIEW_EPOCH_BITS + ROOT_VIEW_PAGES_BITS + ROOT_VIEW_FLAG_BITS)) |
                       (epoch << (ROOT_VIEW_PAGES_BITS + ROOT_VIEW_FLAG_BITS));
            need_flags =
                (reach > ROOT_CBV_REACH ? 2ull : 0ull) | ((address & (MEM_PAGE_SIZE - 1)) ? 4ull : 0ull);
            u64 hash = page_idx * 0x9E3779B97F4A7C15ull;
            cached = &g_root_views[hash >> (64 - ROOT_VIEW_CACHE_BITS)];
            seen = *cached;
            if ((seen & key_mask) == base_key && (seen & need_flags) == need_flags) {
                u32 pin_pages = (u32)((seen >> ROOT_VIEW_FLAG_BITS) & pages_mask);
                if (pin_pages) {
                    u64 pin_bytes = (u64)pin_pages << MEM_PAGE_SHIFT;
                    if (console_allocator_has_pt_pin(alloc, page_va, pin_bytes)) {
                        bool was_pt = false;
                        if (gpu_translate(address, 1, access, &a, &was_pt, true, false, false, nullptr,
                                          false)) {
                            if (was_pt) {
                                if (self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE)
                                    list_bundle_note_pt_pin(self, page_va, pin_bytes);
                                if (store_root_page_cache(self, page_va, a.desktop_address - (address - page_va),
                                                          cur_epoch, pin_pages, rp_flags) &&
                                    out_cacheable)
                                    *out_cacheable = true;
                            }
                            u64 result = a.desktop_address;
                            if (!a.permanent && a.buffer)
                                a.buffer->Release();
                            return result;
                        }
                    } else if (gpu_page_tables_try_pin(page_va, pin_bytes, access, &a)) {
                        console_allocator_add_pt_pin(alloc, page_va, pin_bytes);
                        if (self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE)
                            list_bundle_note_pt_pin(self, page_va, pin_bytes);
                        if (store_root_page_cache(self, page_va, a.desktop_address, cur_epoch, pin_pages,
                                                  rp_flags) &&
                            out_cacheable)
                            *out_cacheable = true;
                        return a.desktop_address + (address - page_va);
                    }
                }
            }
        }
    }
    u64 desk = 0;
    if (list_window_address(self, address, 1, &desk))
        return desk;
    if (!alloc) {
        // Defensive fallback without an allocator: sticky route pin.
        if (!gpu_translate_reach(address, reach, access, &a, true, true, nullptr)) {
            LOG_W_ONCE("d3d12", "GPU address 0x%llx is outside GPU-visible memory", address);
            return 0;
        }
        u64 result = a.desktop_address;
        if (!a.permanent && a.buffer)
            a.buffer->Release();
        return result;
    }
    // Reach-served window VAs are not segment-registered (the reach may resolve a window this call
    // creates): take the escaped disposition atomically with the exact translation returned.
    // Page-table reaches acquire an allocator-owned view_refs pin over the exact translated span.
    bool was_pt = false;
    u64 pin_base = 0;
    u64 pin_bytes = 0;
    if (!gpu_translate_reach(address, reach, access, &a, true, false, &was_pt, true, &pin_base, &pin_bytes)) {
        LOG_W_ONCE("d3d12", "GPU address 0x%llx is outside GPU-visible memory", address);
        return 0;
    }
    if (pin_bytes) {
        console_allocator_add_pt_pin(alloc, pin_base, pin_bytes);
        if (self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE)
            list_bundle_note_pt_pin(self, pin_base, pin_bytes);
    }
    if (reach > 1 && access != GPU_WRITE && was_pt && pin_bytes && pin_base == page_va) {
        u64 pin_pages = pin_bytes >> MEM_PAGE_SHIFT;
        if (store_root_page_cache(self, page_va, a.desktop_address - (address - page_va), cur_epoch,
                                  (u32)pin_pages, rp_flags) &&
            out_cacheable)
            *out_cacheable = true;
        if (cached && pin_pages < (1ull << ROOT_VIEW_PAGES_BITS) &&
            gpu_page_tables_kept_whole(page_va, pin_bytes)) {
            u64 updated = 0;
            if (root_view_entry_merge(seen, base_key, pin_pages, need_flags, &updated))
                *cached = updated;
        }
    }
    u64 result = a.desktop_address;
    if (!a.permanent && a.buffer)
        a.buffer->Release(); // lease consumed; the escaped baseline keeps the window mapped
    return result;
}

u64 list_root_view_address(ConsoleCommandList* self, u64 address, GpuAccess access, bool constants) {
    return root_address(self, address, constants ? ROOT_CBV_REACH : ROOT_VIEW_REACH, access);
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
    if (self->work->table_count == self->work->table_capacity) {
        u32 capacity = self->work->table_capacity ? self->work->table_capacity * 2 : 256;
        void* grown = realloc(self->work->tables, capacity * sizeof(*self->work->tables));
        if (!grown)
            return true;
        self->work->tables = (ListRecording::TableUse*)grown;
        self->work->table_capacity = capacity;
    }
    self->work->tables[self->work->table_count++] = {heap, first, count, desktop_first};
    if (desktop_first != first)
        self->has_relocated_tables = true;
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
    for (u32 i = 0; pso && i < PIPELINE_PROGRAMS && index < SHADER_MAX_ROOT_PARAMETERS; i++) {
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

static u32 resolve_root_table(ConsoleCommandList* self, const ConsoleRootSignature* rs, u32 param,
                              const RootArgs& args, bool dump_notes) {
    const ConsoleRootParameter& p = rs->layout.parameters[param];
    ConsoleDescriptorHeap* heap = args.heap[param];
    if (heap != self->state.heaps[p.sampler_table ? 1 : 0])
        return 0; // no program reads it (list_bind_table_heaps)
    u64 v = args.value[param];
    u32 extent = table_reach(self->state.pipeline, param, rs->table_extent[param]);
    u32 desktop_first = list_place_table(self, heap, (u32)v, extent);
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

// Copies the image to upload memory for a root signature that takes it from there. Without memory, the user
// data isn't valid (logged).
static void place_user_image(ConsoleCommandList* self, const ConsoleRootSignature* rs, UserData* u) {
    u->image_address = 0;
    if (!rs->user_memory)
        return;
    u8* cpu;
    ID3D12Resource* buffer;
    u64 offset;
    u32 bytes = u->image_dwords * 4u;
    if (!console_allocator_upload(self->allocator, bytes, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT,
                                  &cpu, &buffer, &offset)) {
        LOG_E("d3d12", "no upload memory for a root signature's user data");
        u->valid = false;
        return;
    }
    memcpy(cpu, u->image, bytes);
    u->image_address = buffer->GetGPUVirtualAddress() + offset;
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
    u32 shift = graphics ? 0 : rs->compute_shift;
    const D3D12_ROOT_SIGNATURE_DESC1* desc = rs->desc;
    for (u32 i = 0; i < desc->NumParameters && i < ROOT_MAX_PARAMETERS; i++) {
        u32 sgpr = rs->user_sgpr[i] - shift;
        u64 v = args.value[i];
        switch (args.kind[i]) {
        case ROOT_ARG_NONE:
            break;
        case ROOT_ARG_TABLE: {
            u32 val = resolve_root_table(self, rs, i, args, true);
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
    place_user_image(self, rs, out);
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
    if (u.image_address)
        graphics ? l->SetGraphicsRootConstantBufferView(0, u.image_address)
                 : l->SetComputeRootConstantBufferView(0, u.image_address);
    else if (u.image_dwords)
        graphics ? l->SetGraphicsRoot32BitConstants(0, u.image_dwords, u.image, 0)
                 : l->SetComputeRoot32BitConstants(0, u.image_dwords, u.image, 0);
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
        u32 shift = graphics ? 0 : rs->compute_shift;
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
                u32 val = resolve_root_table(self, rs, i, args, false);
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
                    u32 p = (u32)param;
                    u8 slot = p < ARRAY_COUNT(s.emitted_view_slot[g]) ? s.emitted_view_slot[g][p] : 0xFFu;
                    if (slot != 0xFFu) {
                        UserData::View& ev = emitted.views[slot];
                        same = ev.unordered == unordered && ev.address == v;
                        ev.unordered = unordered;
                        ev.address = v;
                    } else if (emitted.view_count < ARRAY_COUNT(emitted.views)) {
                        u8 idx = emitted.view_count++;
                        emitted.views[idx] = {(u8)param, unordered, v};
                        if (p < ARRAY_COUNT(s.emitted_view_slot[g]))
                            s.emitted_view_slot[g][p] = idx;
                    }
                    if (!same)
                        emit_root_view(self->desktop, graphics, (u8)param, unordered, v);
                }
                break;
            }
            }
        }
        if (min_dirty < emitted.image_dwords && rs->user_memory) {
            place_user_image(self, rs, &emitted);
            if (emitted.valid)
                graphics ? self->desktop->SetGraphicsRootConstantBufferView(0, emitted.image_address)
                         : self->desktop->SetComputeRootConstantBufferView(0, emitted.image_address);
        } else if (min_dirty < emitted.image_dwords) {
            u32 count = max_dirty - min_dirty + 1;
            graphics
                ? self->desktop->SetGraphicsRoot32BitConstants(0, count, &emitted.image[min_dirty], min_dirty)
                : self->desktop->SetComputeRoot32BitConstants(0, count, &emitted.image[min_dirty], min_dirty);
        }
    } else {
        list_build_user_data(self, graphics, &emitted);
        list_emit_user_data(self->desktop, graphics, emitted);
        if (emitted.valid) {
            memset(s.emitted_view_slot[g], 0xFF, sizeof(s.emitted_view_slot[g]));
            for (u32 j = 0; j < emitted.view_count; j++) {
                u32 p = emitted.views[j].parameter;
                if (p < ARRAY_COUNT(s.emitted_view_slot[g]))
                    s.emitted_view_slot[g][p] = (u8)j;
            }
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

// --- pooled held-back desktop command lists ----------------------------------------------------------
//
// When a console command list resets while its previous recording is still held in a queue backlog,
// those closed desktop lists cannot be reset in place yet, but become resettable as soon as the queue
// hands them to desktop->ExecuteCommandLists() (gpu_queue_executed). Parking them in a bounded pool
// avoids steady-state CreateCommandList + retire churn without holding idle lists forever.

#define HELD_LIST_POOL_MAX     128u
#define HELD_LIST_POOL_IDLE_MS 30000u

struct PooledDesktopList {
    ID3D12GraphicsCommandList8* list;
    D3D12_COMMAND_LIST_TYPE type;
    u32 slot;
    u32 generation;
    u64 number;
    u64 parked_ms;
};

static SRWLOCK g_held_list_pool_lock = SRWLOCK_INIT;
static PooledDesktopList g_held_list_pool[HELD_LIST_POOL_MAX];
static u32 g_held_list_pool_count = 0;
static volatile long g_held_list_pool_approx = 0;

static u32 held_list_pool_trim_locked(u64 now, IUnknown** retire_out, u32 retire_cap) {
    u32 retire_n = 0;
    u32 kept = 0;
    for (u32 i = 0; i < g_held_list_pool_count; i++) {
        const PooledDesktopList& e = g_held_list_pool[i];
        if (retire_n < retire_cap && now >= e.parked_ms && now - e.parked_ms >= HELD_LIST_POOL_IDLE_MS &&
            gpu_queue_executed(e.slot, e.generation, e.number)) {
            retire_out[retire_n++] = e.list;
        } else {
            g_held_list_pool[kept++] = e;
        }
    }
    g_held_list_pool_count = kept;
    InterlockedExchange(&g_held_list_pool_approx, (long)kept);
    return retire_n;
}

static void held_list_pool_park(D3D12_COMMAND_LIST_TYPE type, u32 slot, u32 generation, u64 number,
                                ID3D12GraphicsCommandList8* const* lists, u32 count) {
    if (!count)
        return;
    u64 now = GetTickCount64();
    IUnknown* to_retire[HELD_LIST_POOL_MAX + 16];
    u32 retire_n = 0;
    AcquireSRWLockExclusive(&g_held_list_pool_lock);
    retire_n = held_list_pool_trim_locked(now, to_retire, HELD_LIST_POOL_MAX);
    for (u32 i = 0; i < count; i++) {
        if (g_held_list_pool_count < HELD_LIST_POOL_MAX) {
            g_held_list_pool[g_held_list_pool_count++] = {lists[i], type, slot, generation, number, now};
        } else if (retire_n < ARRAY_COUNT(to_retire)) {
            to_retire[retire_n++] = lists[i];
        } else {
            ReleaseSRWLockExclusive(&g_held_list_pool_lock);
            gpu_retire_batch(to_retire, retire_n);
            retire_n = 0;
            gpu_retire(lists[i]);
            AcquireSRWLockExclusive(&g_held_list_pool_lock);
        }
    }
    InterlockedExchange(&g_held_list_pool_approx, (long)g_held_list_pool_count);
    ReleaseSRWLockExclusive(&g_held_list_pool_lock);
    if (retire_n)
        gpu_retire_batch(to_retire, retire_n);
}

static ID3D12GraphicsCommandList8* held_list_pool_take(D3D12_COMMAND_LIST_TYPE type) {
    if (type == D3D12_COMMAND_LIST_TYPE_BUNDLE || *(const volatile long*)&g_held_list_pool_approx <= 0)
        return nullptr;
    u64 now = GetTickCount64();
    ID3D12GraphicsCommandList8* picked = nullptr;
    IUnknown* to_retire[HELD_LIST_POOL_MAX];
    u32 retire_n = 0;
    AcquireSRWLockExclusive(&g_held_list_pool_lock);
    for (u32 i = g_held_list_pool_count; i > 0; i--) {
        u32 idx = i - 1;
        const PooledDesktopList& e = g_held_list_pool[idx];
        if (e.type == type && gpu_queue_executed(e.slot, e.generation, e.number)) {
            picked = e.list;
            g_held_list_pool[idx] = g_held_list_pool[--g_held_list_pool_count];
            break;
        }
    }
    retire_n = held_list_pool_trim_locked(now, to_retire, ARRAY_COUNT(to_retire));
    ReleaseSRWLockExclusive(&g_held_list_pool_lock);
    if (retire_n)
        gpu_retire_batch(to_retire, retire_n);
    return picked;
}

// --- per-type ready tail desktop command-list pool ---------------------------------------------------
//
// Tail segments (segments[1..]) of non-held-back lists are already closed and executed when Reset()
// arrives, so they can be detached into a small per-type LIFO pool and immediately Reset onto another
// recording's allocator. Keeping only segment 0 private prevents hundreds of ConsoleCommandList objects
// from each pinning their peak split count of desktop command lists.

struct alignas(64) TailListBucket {
    SRWLOCK lock;
    volatile long count_approx;
    ReadyTailPoolState state;
};

static TailListBucket g_tail_list_pools[4] = {
    {SRWLOCK_INIT, 0, {}},
    {SRWLOCK_INIT, 0, {}},
    {SRWLOCK_INIT, 0, {}},
    {SRWLOCK_INIT, 0, {}},
};

static TailListBucket* tail_list_pool_bucket(D3D12_COMMAND_LIST_TYPE type) {
    if (type == D3D12_COMMAND_LIST_TYPE_BUNDLE || (u32)type >= ARRAY_COUNT(g_tail_list_pools))
        return nullptr;
    return &g_tail_list_pools[(u32)type];
}

static ID3D12GraphicsCommandList8* tail_list_pool_take(D3D12_COMMAND_LIST_TYPE type) {
    TailListBucket* b = tail_list_pool_bucket(type);
    if (!b || *(const volatile long*)&b->count_approx <= 0)
        return nullptr;
    void* to_retire[READY_TAIL_POOL_MAX];
    u32 retire_n = 0;
    AcquireSRWLockExclusive(&b->lock);
    void* picked =
        ready_tail_pool_pop(&b->state, GetTickCount64(), to_retire, ARRAY_COUNT(to_retire), &retire_n);
    InterlockedExchange(&b->count_approx, (long)b->state.count);
    ReleaseSRWLockExclusive(&b->lock);
    if (retire_n)
        gpu_retire_batch((IUnknown* const*)to_retire, retire_n);
    return (ID3D12GraphicsCommandList8*)picked;
}

static void tail_list_pool_return(D3D12_COMMAND_LIST_TYPE type, ID3D12GraphicsCommandList8* const* lists,
                                  u32 count) {
    if (!count)
        return;
    TailListBucket* b = tail_list_pool_bucket(type);
    if (!b) {
        gpu_retire_batch((IUnknown* const*)lists, count);
        return;
    }
    u64 now = GetTickCount64();
    u32 off = 0;
    while (off < count) {
        u32 chunk = count - off > 16u ? 16u : count - off;
        void* batch[16];
        for (u32 i = 0; i < chunk; i++)
            batch[i] = lists[off + i];
        void* to_retire[READY_TAIL_POOL_MAX + 16];
        AcquireSRWLockExclusive(&b->lock);
        u32 retire_n = ready_tail_pool_push(&b->state, batch, chunk, now, to_retire, ARRAY_COUNT(to_retire));
        InterlockedExchange(&b->count_approx, (long)b->state.count);
        ReleaseSRWLockExclusive(&b->lock);
        if (retire_n)
            gpu_retire_batch((IUnknown* const*)to_retire, retire_n);
        off += chunk;
    }
}

// Clears only the live control/mask/count/pointer fields of ListState (leaving ~7 KiB of payload
// arrays such as RootArgs::value/heap/constants, UserData::image/views, vertex_buffers, viewports,
// scissors and sample_positions untouched until their guards are set).
// Everything a recording set goes (ROOT_ARG_NONE and D3D_PRIMITIVE_TOPOLOGY_UNDEFINED are 0): a field
// left out of a selective reset would carry one recording's state into the next.
static void reset_list_state(ListState* s) {
    memset(s, 0, sizeof(*s));
}

// --- segments ----------------------------------------------------------------------------------------

// Starts recording segment `index` on the list's allocator: a new desktop list, or a closed one
// from an earlier recording reset onto the allocator.
static HRESULT begin_segment(ConsoleCommandList* self, u32 index) {
    // A batch's pass sits in the part before: what runs between the parts (fence waits, deferred
    // dispatches) may write the records. Ended first, so a part that fails to start leaves no batch
    // whose pass is in a closed list.
    list_end_indirect_batch(self);
    if (index == self->work->segment_capacity) {
        u32 capacity = self->work->segment_capacity ? self->work->segment_capacity * 2 : 2;
        ListSegment* grown = (ListSegment*)realloc(self->work->segments, capacity * sizeof(ListSegment));
        if (!grown)
            return E_OUTOFMEMORY;
        memset(grown + self->work->segment_capacity, 0,
               (capacity - self->work->segment_capacity) * sizeof(ListSegment));
        self->work->segments = grown;
        self->work->segment_capacity = capacity;
    }
    ID3D12CommandAllocator* desktop_alloc = console_allocator_next_segment(self->allocator);
    if (!desktop_alloc)
        return E_OUTOFMEMORY;
    ListSegment& seg = self->work->segments[index];
    HRESULT hr;
    if (seg.list && self->type == D3D12_COMMAND_LIST_TYPE_BUNDLE && seg.captured) {
        // A parent segment already executed this recording: its baked commands must not be reset
        // in place from under it. Retire this instance (parents hold their own refs) and record
        // the bundle's next recording on a fresh desktop list.
        gpu_retire(seg.list);
        seg.list = nullptr;
        seg.captured = false;
        if (index > 0 && self->work->live_tail_lists)
            self->work->live_tail_lists--;
    }
    if (!seg.list) {
        if (index > 0)
            seg.list = tail_list_pool_take(self->type);
        if (!seg.list)
            seg.list = held_list_pool_take(self->type);
        if (!seg.list && index == 0)
            seg.list = tail_list_pool_take(self->type);
        if (seg.list) {
            gpu_set_name(seg.list, "title list %p part %u", (void*)self, index); // not its last owner's
            if (index > 0)
                self->work->live_tail_lists++;
        }
    }
    if (seg.list) {
        hr = seg.list->Reset(desktop_alloc, nullptr);
    } else {
        hr = self->device->CreateCommandList(0, self->type, desktop_alloc, nullptr, IID_PPV_ARGS(&seg.list));
        if (SUCCEEDED(hr)) {
            gpu_set_name(seg.list, "title list %p part %u", (void*)self, index);
            if (index > 0)
                self->work->live_tail_lists++;
        }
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
    seg.signal_only = false;
    seg.eager_flushed = false;
    self->desktop = {seg.list, false, false};
    if (index == 0)
        self->eager_flushed_since_work = false;
    self->work->segment_count = index + 1;
    console_allocator_segment_recorded(self->allocator); // only successful segments count
    return S_OK;
}

// What the parts reference: their fences and deferred dispatches (queues holding them back keep their
// own references).
static void release_segment_refs(ListRecording* work, bool free_arrays = false) {
    for (u32 i = 0; i < work->segment_count; i++) {
        ListSegment& seg = work->segments[i];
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
        for (u32 i = work->segment_count; i < work->segment_capacity; i++) {
            free(work->segments[i].refs);
            work->segments[i].refs = nullptr;
            work->segments[i].ref_capacity = 0;
        }
    }
}

// Closes the part being recorded. A part that doesn't close holds an invalid command: it is left out of
// submissions (see ListSegment::closed), logged with what desktop D3D12 said.
static void close_segment(ConsoleCommandList* self) {
    list_flush_eager_marks(self);
    ListSegment& seg = self->work->segments[self->work->segment_count - 1];
    seg.empty = !self->desktop.used;
    seg.eager_written = self->desktop.eager_dirty;
    seg.eager_flushed = self->eager_flushed_since_work && !self->desktop.eager_dirty;
    if (!seg.empty && self->type != D3D12_COMMAND_LIST_TYPE_COPY &&
        self->type != D3D12_COMMAND_LIST_TYPE_BUNDLE)
        gpu_directory_report(self->desktop, false);
    gpu_dred_close_list(self->desktop);
    HRESULT hr = self->desktop->Close();
    seg.closed = SUCCEEDED(hr);
    if (!seg.closed)
        self->eager_flushed_since_work = false;
    if (FAILED(hr) && !gpu_device_lost(hr)) {
        static volatile long logged = 0;
        if (log_once_flag(&logged))
            LOG_E("d3d12",
                  "part %u of a command list doesn't close (0x%08lx): it recorded an invalid command; "
                  "parts like it are left out of submissions (run with --gpu-debug to see which command)",
                  self->work->segment_count - 1, (unsigned long)hr);
    }
}

// Closes the part being recorded with `between` (its sync and what that references, taken over) after
// it, and goes on recording a new part with the same state. Recording.
static bool split(ConsoleCommandList* self, const ListSegment& between) {
    close_segment(self);
    ListSegment& seg = self->work->segments[self->work->segment_count - 1];
    seg.sync = between.sync;
    seg.fence = between.fence;
    seg.value = between.value;
    seg.counter = between.counter;
    seg.deferred = between.deferred;
    if (FAILED(begin_segment(self, self->work->segment_count))) {
        // Keep recording somewhere: the rest of the list goes nowhere, as after a failed Reset.
        self->recording = false;
        return false;
    }
    apply_state(self);
    self->desktop.used = false; // state alone does nothing
    bool carry_flushed = seg.closed && seg.eager_flushed && between.sync != LIST_SYNC_DEFERRED;
    self->desktop.eager_dirty = false;
    self->eager_flushed_since_work = carry_flushed;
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

// Releases the pins the recording's built structures still hold (released ones are no-ops): a reset
// discards the recording, a destroy its list, so neither may leave ranges pinned by a recording that
// will never run.
static void release_built_leases(ListRecording* work) {
    for (u32 i = 0; i < work->built_structure_count; i++) {
        rt_lease_release(&work->built_structures[i].lease);
        rt_lease_release(&work->built_structures[i].source_lease);
    }
}

// Recordings whose list went on with another one while queue calls held them, by list type.
static struct {
    SRWLOCK lock;
    ListRecording* free[4];
} g_recordings = {SRWLOCK_INIT};
static_assert(D3D12_COMMAND_LIST_TYPE_COPY < ARRAY_COUNT(g_recordings.free), "a pool per list type");

// A recording for a list to start on: a free one, with its desktop lists, or a new one.
static ListRecording* take_recording(D3D12_COMMAND_LIST_TYPE type) {
    AcquireSRWLockExclusive(&g_recordings.lock);
    ListRecording* work = g_recordings.free[type];
    if (work)
        g_recordings.free[type] = work->next;
    ReleaseSRWLockExclusive(&g_recordings.lock);
    if (!work) {
        work = (ListRecording*)calloc(1, sizeof(ListRecording));
        if (!work)
            FATAL("out of memory for a command list");
        work->type = type;
        work->submitted_slot = GPU_NO_QUEUE;
        work->held_back_slot = GPU_NO_QUEUE;
    }
    work->next = nullptr;
    work->refs = 1;
    return work;
}

void list_recording_release(ListRecording* work) {
    if (InterlockedDecrement(&work->refs))
        return;
    release_built_leases(work);
    work->built_structure_count = 0;
    work->table_count = 0;
    work->target_use_count = 0;
    release_segment_refs(work);
    AcquireSRWLockExclusive(&g_recordings.lock);
    work->next = g_recordings.free[work->type];
    g_recordings.free[work->type] = work;
    ReleaseSRWLockExclusive(&g_recordings.lock);
}

static void list_destroy(void* object) {
    ConsoleCommandList* self = (ConsoleCommandList*)object;
    for (u32 k = 0; k < self->win_cache_count; k++) {
        if (self->win_cache[k].buffer) {
            gpu_retire(self->win_cache[k].buffer);
            self->win_cache[k].buffer = nullptr;
        }
    }
    free(self->bundle_pt_pins);
    self->build_scratch.release();
    ListRecording* work = self->work;
    if (InterlockedCompareExchange(&work->refs, 1, 1) != 1) {
        list_recording_release(work); // queue calls still hold it
        return;
    }
    release_built_leases(work);
    release_segment_refs(work, true);
    for (u32 i = 0; i < work->segment_capacity; i++)
        gpu_retire(work->segments[i].list);
    free(work->segments);
    free(work->tables);
    free(work->built_structures);
    free(work->target_uses);
    free(work);
}

static D3D12_COMMAND_LIST_TYPE WINAPI list_get_type(ConsoleCommandList* self) {
    return self->type;
}

static D3D12_COMMAND_LIST_TYPE WINAPI dma_list_get_type(ConsoleCommandList*) {
    return CONSOLE_COMMAND_LIST_TYPE_DMA;
}

HRESULT WINAPI list_close(ConsoleCommandList* self) {
    if (!self->recording)
        return E_FAIL;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    self->recording = false;
    list_end_indirect_batch(self);
    close_segment(self);
    if (self->has_relocated_tables)
        console_mirror_ahead(self);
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
        if (self->prof_draws) {
            prof_counter_add(PROF_CNT_DRAWS, self->prof_draws);
            self->prof_draws = 0;
        }
        if (self->prof_dispatches) {
            prof_counter_add(PROF_CNT_DISPATCHES, self->prof_dispatches);
            self->prof_dispatches = 0;
        }
        if (self->prof_barriers) {
            prof_counter_add(PROF_CNT_BARRIERS, self->prof_barriers);
            self->prof_barriers = 0;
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
    self->prof_draws = 0;
    self->prof_dispatches = 0;
    self->prof_barriers = 0;
    // Lists are created recording. Titles may reset one straight away, which desktop D3D12 only
    // allows once it's closed.
    if (self->recording)
        self->desktop->Close();
    // Queue calls that hold the last recording keep it: this one goes to another.
    if (InterlockedCompareExchange(&self->work->refs, 1, 1) != 1) {
        ListRecording* held = self->work;
        self->work = take_recording(self->type);
        list_recording_release(held);
    }
    release_segment_refs(self->work);
    // A queue may still hold the last recording back (it references the desktop lists itself); once that
    // submission has been handed to the desktop queue, resetting the old desktop lists in place is safe.
    if (self->work->held_back) {
        bool still_held = self->work->held_back_slot == GPU_NO_QUEUE ||
                          !gpu_queue_executed(self->work->held_back_slot, self->work->held_back_generation,
                                              self->work->held_back_number);
        if (still_held) {
            bool can_pool =
                self->type != D3D12_COMMAND_LIST_TYPE_BUNDLE && self->work->held_back_slot != GPU_NO_QUEUE;
            ID3D12GraphicsCommandList8* to_park[16];
            IUnknown* to_retire[16];
            u32 pn = 0, rn = 0;
            for (u32 i = 0; i < self->work->segment_capacity; i++) {
                if (self->work->segments[i].list) {
                    if (can_pool && self->work->segments[i].closed) {
                        to_park[pn++] = self->work->segments[i].list;
                        if (pn == ARRAY_COUNT(to_park)) {
                            held_list_pool_park(self->type, self->work->held_back_slot,
                                                self->work->held_back_generation,
                                                self->work->held_back_number, to_park, pn);
                            pn = 0;
                        }
                    } else {
                        to_retire[rn++] = self->work->segments[i].list;
                        if (rn == ARRAY_COUNT(to_retire)) {
                            gpu_retire_batch(to_retire, rn);
                            rn = 0;
                        }
                    }
                    self->work->segments[i].list = nullptr;
                    self->work->segments[i].captured = false;
                    self->work->segments[i].closed = false;
                }
            }
            if (pn)
                held_list_pool_park(self->type, self->work->held_back_slot, self->work->held_back_generation,
                                    self->work->held_back_number, to_park, pn);
            if (rn)
                gpu_retire_batch(to_retire, rn);
            self->work->live_tail_lists = 0;
            self->work->tail_trim = {};
        }
        self->work->held_back = false;
        self->work->held_back_slot = GPU_NO_QUEUE;
    }
    if (self->work->live_tail_lists) {
        if (self->type != D3D12_COMMAND_LIST_TYPE_BUNDLE) {
            ID3D12GraphicsCommandList8* to_pool[16];
            IUnknown* to_retire[16];
            u32 pn = 0, rn = 0;
            for (u32 i = 1; i < self->work->segment_capacity; i++) {
                if (self->work->segments[i].list) {
                    if (self->work->segments[i].closed) {
                        to_pool[pn++] = self->work->segments[i].list;
                        if (pn == ARRAY_COUNT(to_pool)) {
                            tail_list_pool_return(self->type, to_pool, pn);
                            pn = 0;
                        }
                    } else {
                        to_retire[rn++] = self->work->segments[i].list;
                        if (rn == ARRAY_COUNT(to_retire)) {
                            gpu_retire_batch(to_retire, rn);
                            rn = 0;
                        }
                    }
                    self->work->segments[i].list = nullptr;
                    self->work->segments[i].captured = false;
                    self->work->segments[i].closed = false;
                }
            }
            if (pn)
                tail_list_pool_return(self->type, to_pool, pn);
            if (rn)
                gpu_retire_batch(to_retire, rn);
            self->work->live_tail_lists = 0;
            self->work->tail_trim = {};
        } else {
            u32 keep = list_tail_trim_on_reset(&self->work->tail_trim, self->work->segment_count);
            if (keep && keep < self->work->segment_capacity) {
                IUnknown* to_retire[16];
                u32 n = 0;
                for (u32 i = keep; i < self->work->segment_capacity; i++) {
                    if (self->work->segments[i].list) {
                        to_retire[n++] = self->work->segments[i].list;
                        self->work->segments[i].list = nullptr;
                        self->work->segments[i].captured = false;
                        if (self->work->live_tail_lists)
                            self->work->live_tail_lists--;
                        if (n == ARRAY_COUNT(to_retire)) {
                            gpu_retire_batch(to_retire, n);
                            n = 0;
                        }
                    }
                }
                if (n)
                    gpu_retire_batch(to_retire, n);
            }
            if (!self->work->live_tail_lists)
                self->work->tail_trim = {};
        }
    }
    // A new recording: desktop D3D12 lets it run while the last one still does.
    self->work->submitted_slot = GPU_NO_QUEUE;
    self->open_queries = 0;
    self->dump_event_depth = 0;
    self->dump_read_count = 0;
    self->dump_reads_more = false;
    self->open_occlusion_count = 0;
    if ((++self->reset_count & 63u) == 0)
        depth_twins_report();
    if ((self->reset_count & 1023u) == 0)
        root_view_epoch_bump_all(
            &g_root_view_epochs); // periodic safety refresh (mapping changes bump buckets)
    reset_list_state(&self->state);
    self->work->table_count = 0;
    self->work->target_use_count = 0;
    self->has_relocated_tables = false;
    self->has_bundle_tables = false;
    release_built_leases(self->work);
    self->work->built_structure_count = 0;
    self->bundle_pt_pin_count = 0;
    if (++self->table_seen_gen == 0) {
        memset(self->table_seen, 0, sizeof(self->table_seen));
        self->table_seen_gen = 1;
    }
    if (++self->relocation_gen == 0) {
        memset(self->relocations, 0, sizeof(self->relocations));
        self->relocation_gen = 1;
    }
    if (++self->root_page_gen == 0) {
        memset(self->root_page_cache, 0, sizeof(self->root_page_cache));
        self->root_page_gen = 1;
    }
    list_end_indirect_batch(self); // its table was in the last recording's allocator memory
    self->build_scratch.clear();
    self->allocator = allocator;
    self->desktop.eager_dirty = false;
    self->eager_flushed_since_work = false;
    self->pending_mark_count = 0;
    self->pending_mark_sync = D3D12_BARRIER_SYNC_NONE;
    self->pending_mark_access = D3D12_BARRIER_ACCESS_COMMON;
    HRESULT hr = begin_segment(self, 0);
    self->recording = SUCCEEDED(hr);
    if (self->recording)
        self->state.pipeline = (ConsolePipelineState*)initial_state;
    (void)flags; // sync and state-minimizing hints for the console command processor
    if (t0)
        prof_add_batch(PROF_CL_RESET, 1, prof_qpc_to_us(prof_now_qpc() - t0));
    return hr;
}

HRESULT WINAPI list_reset(ConsoleCommandList* self, ConsoleCommandAllocator* allocator, void* initial_state) {
    return list_reset_x(self, allocator, initial_state, 0);
}

static void WINAPI list_clear_state(ConsoleCommandList* self, void* pso) {
    list_end_indirect_batch(self); // predication goes too
    list_flush_eager_marks(self);
    self->desktop->ClearState(nullptr);
    reset_list_state(&self->state);
    self->state.pipeline = (ConsolePipelineState*)pso;
}

// --- barriers and synchronization --------------------------------------------------------------------

static void WINAPI list_resource_barrier(ConsoleCommandList* self, UINT count,
                                         const D3D12_RESOURCE_BARRIER* barriers) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    list_end_indirect_batch(self);
    console_record_resource_barriers(self, count, barriers);
    if (t0) {
        self->prof_ticks[CL_PROF_BARRIER] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_BARRIER]++;
        self->prof_barriers += count;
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
    if (t0) {
        self->prof_ticks[CL_PROF_BARRIER] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_BARRIER]++;
        self->prof_barriers += count;
    }
}

static void WINAPI list_barrier(ConsoleCommandList* self, UINT count, const D3D12_BARRIER_GROUP* groups) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    list_end_indirect_batch(self);
    console_record_barrier_groups(self, count, groups);
    if (t0) {
        self->prof_ticks[CL_PROF_BARRIER] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_BARRIER]++;
        self->prof_barriers += count;
    }
}

// Only pure partial flushes identify the producer. Keep all later consumers:
// a following cache operation may rely on the wait even without naming its stages.
static void record_pipeline_wait(ConsoleCommandList* self, u32 flags, bool flush) {
    D3D12_GLOBAL_BARRIER barrier = {console_partial_producers(flags, flush, self->type), D3D12_BARRIER_SYNC_ALL,
                                    D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COMMON};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_GLOBAL, 1};
    group.pGlobalBarriers = &barrier;
    self->desktop->Barrier(1, &group);
}
static void WINAPI list_sync_x(ConsoleCommandList* self, UINT flags, UINT, UINT64, SIZE_T) {
    list_end_indirect_batch(self);
    if (console_sync_needs_barrier(flags))
        record_pipeline_wait(self, flags, false);
}

static void WINAPI list_flush_pipeline_x(ConsoleCommandList* self, UINT flags, UINT64, SIZE_T) {
    list_end_indirect_batch(self);
    if (console_flush_needs_barrier(flags))
        record_pipeline_wait(self, flags, true);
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
    for (UINT i = 0; i < count && i < 2; i++)
        if (heaps[i] && heaps[i]->visible)
            next[heap_kind(heaps[i])] = heaps[i];
    self->state.title_heaps[0] = next[0];
    self->state.title_heaps[1] = next[1];
    bind_heaps(self, next);
}

// A new root signature drops the arguments set for the old one.
static void set_root_signature(ConsoleCommandList* self, bool graphics, ConsoleRootSignature* signature) {
    u32 g = graphics ? 0 : 1;
    RootArgs& args = graphics ? self->state.graphics : self->state.compute;
    if (args.signature != signature) {
        memset(args.kind, ROOT_ARG_NONE, sizeof(args.kind));
        args.signature = signature;
        self->state.root_va_valid_mask[g] = 0;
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

static bool record_root_arg(ConsoleCommandList* self, bool graphics, UINT index, RootArgKind kind, u64 value,
                            ConsoleDescriptorHeap* heap = nullptr) {
    RootArgs* args = graphics ? &self->state.graphics : &self->state.compute;
    if (index >= ROOT_MAX_PARAMETERS)
        return false;
    if (args->kind[index] == kind && args->value[index] == value && args->heap[index] == heap &&
        (kind != ROOT_ARG_TABLE || !frame_dump_armed()))
        return true;
    args->kind[index] = kind;
    args->value[index] = value;
    args->heap[index] = heap;
    u32 g = graphics ? 0 : 1;
    self->state.root_va_valid_mask[g] &= ~(1ull << index);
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
    self->state.root_va_valid_mask[g] &= ~(1ull << index);
    self->state.root_dirty_mask[g] |= 1ull << index;
    self->state.user_data_dirty[g] = true;
    memcpy(&args->constants[start], values, count * sizeof(u32));
    args->kind[index] = ROOT_ARG_CONSTANTS;
    return true;
}

static void WINAPI list_set_compute_root_descriptor_table(ConsoleCommandList* self, UINT index,
                                                          D3D12_GPU_DESCRIPTOR_HANDLE table) {
    ConsoleDescriptorHeap* heap;
    u32 slot;
    if (find_gpu_descriptor(self, table.ptr, &heap, &slot))
        record_root_arg(self, false, index, ROOT_ARG_TABLE, slot, heap);
}

static void WINAPI list_set_graphics_root_descriptor_table(ConsoleCommandList* self, UINT index,
                                                           D3D12_GPU_DESCRIPTOR_HANDLE table) {
    ConsoleDescriptorHeap* heap;
    u32 slot;
    if (find_gpu_descriptor(self, table.ptr, &heap, &slot))
        record_root_arg(self, true, index, ROOT_ARG_TABLE, slot, heap);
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

static inline void set_root_va_read(ConsoleCommandList* self, bool graphics, UINT index, UINT64 address,
                                    RootArgKind kind, u64 reach) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u32 g = graphics ? 0 : 1;
    if (address && index < ROOT_MAX_PARAMETERS && self->allocator) {
        u32 epoch = root_view_epoch_read(&g_root_view_epochs, ALIGN_DOWN(address, MEM_PAGE_SIZE));
        u64 bit = 1ull << index;
        if ((self->state.root_va_valid_mask[g] & bit) && self->state.root_va_cache[g][index].va == address &&
            self->state.root_va_cache[g][index].epoch == epoch &&
            self->state.root_va_cache[g][index].kind == (u8)kind) {
            if (t0) {
                self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
                self->prof_counts[CL_PROF_ROOT_ADDR]++;
            }
            return;
        }
        bool cacheable = false;
        u64 a = root_address(self, address, reach, GPU_READ, &cacheable);
        record_root_arg(self, graphics, index, kind, a);
        if (a && cacheable &&
            ((address >> ROOT_VIEW_EPOCH_SHIFT) == ((address + reach - 1) >> ROOT_VIEW_EPOCH_SHIFT))) {
            self->state.root_va_cache[g][index] = {address, epoch, (u8)kind, {}};
            self->state.root_va_valid_mask[g] |= bit;
        }
        if (t0) {
            self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
            self->prof_counts[CL_PROF_ROOT_ADDR]++;
        }
        return;
    }
    u64 a = root_address(self, address, reach, GPU_READ);
    record_root_arg(self, graphics, index, kind, a);
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_set_compute_root_cbv(ConsoleCommandList* self, UINT index, UINT64 address) {
    set_root_va_read(self, false, index, address, ROOT_ARG_CBV, ROOT_CBV_REACH);
}

static void WINAPI list_set_graphics_root_cbv(ConsoleCommandList* self, UINT index, UINT64 address) {
    set_root_va_read(self, true, index, address, ROOT_ARG_CBV, ROOT_CBV_REACH);
}

static void WINAPI list_set_compute_root_srv(ConsoleCommandList* self, UINT index, UINT64 address) {
    set_root_va_read(self, false, index, address, ROOT_ARG_SRV, ROOT_VIEW_REACH);
}

static void WINAPI list_set_graphics_root_srv(ConsoleCommandList* self, UINT index, UINT64 address) {
    set_root_va_read(self, true, index, address, ROOT_ARG_SRV, ROOT_VIEW_REACH);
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

static bool index_view_equal(const D3D12_INDEX_BUFFER_VIEW& a, const D3D12_INDEX_BUFFER_VIEW& b) {
    return a.BufferLocation == b.BufferLocation && a.SizeInBytes == b.SizeInBytes && a.Format == b.Format;
}

static bool vertex_view_equal(const D3D12_VERTEX_BUFFER_VIEW& a, const D3D12_VERTEX_BUFFER_VIEW& b) {
    return a.BufferLocation == b.BufferLocation && a.SizeInBytes == b.SizeInBytes &&
           a.StrideInBytes == b.StrideInBytes;
}

static void WINAPI list_ia_set_index_buffer(ConsoleCommandList* self, const D3D12_INDEX_BUFFER_VIEW* view) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    ListState& s = self->state;
    if (!view) {
        s.has_ib_console = false;
        if (s.has_index_buffer) {
            s.has_index_buffer = false;
            self->desktop->IASetIndexBuffer(nullptr);
        }
    } else {
        u32 epoch = (view->BufferLocation && self->allocator)
                        ? root_view_epoch_read(&g_root_view_epochs,
                                               ALIGN_DOWN(view->BufferLocation, MEM_PAGE_SIZE))
                        : 0;
        if (s.has_ib_console && s.has_index_buffer && s.ib_console_va == view->BufferLocation &&
            s.ib_console_size == view->SizeInBytes && s.ib_console_format == view->Format &&
            s.ib_console_epoch == epoch) {
            if (t0) {
                self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
                self->prof_counts[CL_PROF_ROOT_ADDR]++;
            }
            return;
        }
        D3D12_INDEX_BUFFER_VIEW next = *view;
        bool cacheable = false;
        next.BufferLocation =
            list_translate_address(self, view->BufferLocation, view->SizeInBytes, GPU_READ, &cacheable);
        if (!s.has_index_buffer || !index_view_equal(s.index_buffer, next)) {
            s.has_index_buffer = true;
            s.index_buffer = next;
            self->desktop->IASetIndexBuffer(&s.index_buffer);
        }
        s.has_ib_console = cacheable;
        s.ib_console_va = view->BufferLocation;
        s.ib_console_size = view->SizeInBytes;
        s.ib_console_format = view->Format;
        s.ib_console_epoch = epoch;
    }
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_ia_set_vertex_buffers(ConsoleCommandList* self, UINT start, UINT count,
                                              const D3D12_VERTEX_BUFFER_VIEW* views) {
    ListState& s = self->state;
    if (start >= ARRAY_COUNT(s.vertex_buffers) || !count)
        return;
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    if (count > ARRAY_COUNT(s.vertex_buffers) - start)
        count = ARRAY_COUNT(s.vertex_buffers) - start;
    if (!views) {
        u32 mask = (count == 32 ? ~0u : ((1u << count) - 1u)) << start;
        s.vb_console_mask &= ~mask;
        if (s.vertex_buffer_mask & mask) {
            for (UINT i = 0; i < count; i++) {
                s.vertex_buffers[start + i] = {};
                s.vertex_buffer_mask &= ~(1u << (start + i));
            }
            self->desktop->IASetVertexBuffers(start, count, nullptr);
        }
    } else {
        UINT first_dirty = count, last_dirty = 0;
        for (UINT i = 0; i < count; i++) {
            const D3D12_VERTEX_BUFFER_VIEW& raw = views[i];
            u32 slot = start + i;
            u32 bit = 1u << slot;
            u32 epoch = (raw.BufferLocation && self->allocator)
                            ? root_view_epoch_read(&g_root_view_epochs,
                                                   ALIGN_DOWN(raw.BufferLocation, MEM_PAGE_SIZE))
                            : 0;
            if ((s.vb_console_mask & bit) && (s.vertex_buffer_mask & bit) &&
                s.vb_console[slot].va == raw.BufferLocation &&
                s.vb_console[slot].size == raw.SizeInBytes &&
                s.vb_console[slot].stride == raw.StrideInBytes && s.vb_console[slot].epoch == epoch)
                continue;
            D3D12_VERTEX_BUFFER_VIEW next = raw;
            bool cacheable = false;
            next.BufferLocation =
                list_translate_address(self, next.BufferLocation, next.SizeInBytes, GPU_READ, &cacheable);
            if (!(s.vertex_buffer_mask & bit) || !vertex_view_equal(s.vertex_buffers[slot], next)) {
                s.vertex_buffers[slot] = next;
                s.vertex_buffer_mask |= bit;
                if (i < first_dirty)
                    first_dirty = i;
                last_dirty = i;
            }
            if (cacheable) {
                s.vb_console[slot] = {raw.BufferLocation, raw.SizeInBytes, raw.StrideInBytes, epoch};
                s.vb_console_mask |= bit;
            } else {
                s.vb_console_mask &= ~bit;
            }
        }
        if (first_dirty < count)
            self->desktop->IASetVertexBuffers(start + first_dirty, last_dirty - first_dirty + 1,
                                              &s.vertex_buffers[start + first_dirty]);
    }
    if (t0) {
        self->prof_ticks[CL_PROF_ROOT_ADDR] += prof_now_qpc() - t0;
        self->prof_counts[CL_PROF_ROOT_ADDR]++;
    }
}

static void WINAPI list_rs_set_viewports(ConsoleCommandList* self, UINT count,
                                         const D3D12_VIEWPORT* viewports) {
    ListState& s = self->state;
    count = count < ARRAY_COUNT(s.viewports) ? count : ARRAY_COUNT(s.viewports);
    if (count && count == s.viewport_count && !memcmp(s.viewports, viewports, count * sizeof(*viewports)))
        return;
    s.viewport_count = count;
    if (count)
        memcpy(s.viewports, viewports, count * sizeof(*viewports));
    self->desktop->RSSetViewports(s.viewport_count, s.viewports);
}

static void WINAPI list_rs_set_scissor_rects(ConsoleCommandList* self, UINT count, const D3D12_RECT* rects) {
    ListState& s = self->state;
    count = count < ARRAY_COUNT(s.scissors) ? count : ARRAY_COUNT(s.scissors);
    if (count && count == s.scissor_count && !memcmp(s.scissors, rects, count * sizeof(*rects)))
        return;
    s.scissor_count = count;
    if (count)
        memcpy(s.scissors, rects, count * sizeof(*rects));
    self->desktop->RSSetScissorRects(s.scissor_count, s.scissors);
}

static void WINAPI list_om_set_blend_factor(ConsoleCommandList* self, const FLOAT factor[4]) {
    ListState& s = self->state;
    static const f32 k_default[4] = {1.0f, 1.0f, 1.0f, 1.0f}; // what a null factor means
    if (!factor)
        factor = k_default;
    if (s.has_blend_factor && !memcmp(s.blend_factor, factor, sizeof(s.blend_factor)))
        return;
    memcpy(s.blend_factor, factor, sizeof(s.blend_factor));
    s.has_blend_factor = true;
    self->desktop->OMSetBlendFactor(s.blend_factor);
}

static void WINAPI list_om_set_front_and_back_stencil_ref(ConsoleCommandList* self, UINT front, UINT back) {
    ListState& s = self->state;
    if (s.has_stencil_ref && s.stencil_front == front && s.stencil_back == back)
        return;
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
    if (s.has_depth_bounds && !memcmp(&s.depth_min, &min, sizeof(min)) &&
        !memcmp(&s.depth_max, &max, sizeof(max)))
        return;
    s.depth_min = min;
    s.depth_max = max;
    s.has_depth_bounds = true;
    self->desktop->OMSetDepthBounds(min, max);
}

void WINAPI list_om_set_render_targets(ConsoleCommandList* self, UINT count,
                                       const D3D12_CPU_DESCRIPTOR_HANDLE* targets, BOOL single_range,
                                       const D3D12_CPU_DESCRIPTOR_HANDLE* depth) {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    ListState& s = self->state;
    if (count > ARRAY_COUNT(s.render_targets))
        count = ARRAY_COUNT(s.render_targets);
    // Console descriptors are 1:1 with desktop ones, so a range stays a range; each target is
    // kept on its own for reapplying.
    D3D12_CPU_DESCRIPTOR_HANDLE next_rtvs[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT];
    PipelineOutputs next_outputs;
    memset(&next_outputs, 0, sizeof(next_outputs));
    next_outputs.render_target_count = (u8)count;
    next_outputs.sample_count = 1;
    if (count && single_range) {
        DescriptorSlot slot;
        if (!console_descriptor_slots(targets[0].ptr, count, &slot)) {
            if (t0) {
                self->prof_ticks[CL_PROF_OTHER_CMD] += prof_now_qpc() - t0;
                self->prof_counts[CL_PROF_OTHER_CMD]++;
            }
            return;
        }
        u32 console_stride = slot.heap->stride;
        for (UINT i = 0; i < count; i++) {
            next_rtvs[i].ptr = slot.cpu.ptr + i * slot.desktop_stride;
            DescriptorSlot ith = slot;
            ith.console = (u8*)slot.console + (usize)i * console_stride;
            TargetViewInfo info;
            if (view_target_info_from_slot(ith, &info)) {
                if (info.target)
                    target_tiles_touch_id(info.target);
                next_outputs.render_target_formats[i] = (u8)info.format;
                next_outputs.sample_count = (u8)info.samples;
            }
        }
    } else {
        for (UINT i = 0; i < count; i++) {
            DescriptorSlot slot;
            if (!console_descriptor_slots(targets[i].ptr, 1, &slot)) {
                if (t0) {
                    self->prof_ticks[CL_PROF_OTHER_CMD] += prof_now_qpc() - t0;
                    self->prof_counts[CL_PROF_OTHER_CMD]++;
                }
                return;
            }
            next_rtvs[i] = slot.cpu;
            TargetViewInfo info;
            if (view_target_info_from_slot(slot, &info)) {
                if (info.target)
                    target_tiles_touch_id(info.target);
                next_outputs.render_target_formats[i] = (u8)info.format;
                next_outputs.sample_count = (u8)info.samples;
            }
        }
    }
    D3D12_CPU_DESCRIPTOR_HANDLE next_depth = {};
    bool next_has_depth = false;
    if (depth) {
        DescriptorSlot dslot;
        if (console_descriptor_slots(depth->ptr, 1, &dslot)) {
            next_depth = dslot.cpu;
            next_has_depth = true;
            TargetViewInfo info;
            if (view_target_info_from_slot(dslot, &info)) {
                if (info.target)
                    target_tiles_touch_id(info.target);
                next_outputs.depth_format = (u8)info.format;
                next_outputs.sample_count = (u8)info.samples;
            }
        }
    }
    bool outputs_same = s.has_targets && memcmp(&s.outputs, &next_outputs, sizeof(PipelineOutputs)) == 0;
    bool handles_same =
        outputs_same && s.render_target_count == count && s.has_depth == next_has_depth &&
        (!count || memcmp(s.render_targets, next_rtvs, count * sizeof(next_rtvs[0])) == 0) &&
        (!next_has_depth || s.depth.ptr == next_depth.ptr);
    if (!outputs_same) {
        s.outputs = next_outputs;
        s.resolved_pipeline[0] = nullptr;
    }
    if (!handles_same) {
        if (count)
            memcpy(s.render_targets, next_rtvs, count * sizeof(next_rtvs[0]));
        s.depth = next_depth;
        s.has_depth = next_has_depth;
        s.render_target_count = count;
        s.has_targets = true;
        self->desktop->OMSetRenderTargets(count, count ? s.render_targets : nullptr, FALSE,
                                          s.has_depth ? &s.depth : nullptr);
    }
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
        DescriptorSlot slot;
        if (targets[i].BeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR &&
            console_descriptor_slots(targets[i].cpuDescriptor.ptr, 1, &slot)) {
            view_target_touch_slot(slot);
            self->desktop->ClearRenderTargetView(slot.cpu, targets[i].BeginningAccess.Clear.ClearValue.Color,
                                                 0, nullptr);
        }
        resolves |= targets[i].EndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE;
    }
    if (depth) {
        u32 clear = 0;
        if (depth->DepthBeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR)
            clear |= D3D12_CLEAR_FLAG_DEPTH;
        if (depth->StencilBeginningAccess.Type == D3D12_RENDER_PASS_BEGINNING_ACCESS_TYPE_CLEAR)
            clear |= D3D12_CLEAR_FLAG_STENCIL;
        DescriptorSlot slot;
        if (clear && console_descriptor_slots(depth->cpuDescriptor.ptr, 1, &slot)) {
            view_target_touch_slot(slot);
            self->desktop->ClearDepthStencilView(
                slot.cpu, (D3D12_CLEAR_FLAGS)clear,
                depth->DepthBeginningAccess.Clear.ClearValue.DepthStencil.Depth,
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
    if (!bundle || bundle->type != D3D12_COMMAND_LIST_TYPE_BUNDLE || bundle->work->segment_count != 1 ||
        !bundle->work->segments[0].closed || self->type != D3D12_COMMAND_LIST_TYPE_DIRECT) {
        LOG_W_ONCE("d3d12", "ExecuteBundle with an unclosed or unsplittable bundle skipped");
        return;
    }
    LOG_W_ONCE("d3d12", "ExecuteBundle: bundles don't inherit root arguments from the calling list, nor pass "
                        "their state back to it");
    list_end_indirect_batch(self); // its work may write memory
    list_flush_eager_marks(self);
    // The parent segment retains the actual immutable bundle recording and every window backing
    // its baked addresses, across independent parents, backlog and later replay.
    bundle->work->segments[0].captured = true;
    list_segment_note_ref(self, bundle->work->segments[0].list);
    for (u32 r = 0; r < bundle->work->segments[0].ref_count; r++)
        list_segment_note_ref(self, bundle->work->segments[0].refs[r]);
    if (self->allocator && bundle->bundle_pt_pin_count) {
        for (u32 p = 0; p < bundle->bundle_pt_pin_count; p++) {
            const PtPinSpan& pin = bundle->bundle_pt_pins[p];
            if (!console_allocator_has_pt_pin(self->allocator, pin.base, pin.bytes) &&
                gpu_page_tables_view_pin(pin.base, pin.bytes))
                console_allocator_add_pt_pin(self->allocator, pin.base, pin.bytes);
        }
    }
    // Desktop bundles that set heaps need the calling list to have the same ones.
    if (bundle->state.heaps[0] || bundle->state.heaps[1])
        bind_heaps(self, bundle->state.heaps);
    self->desktop->ExecuteBundle(bundle->work->segments[0].list);
    if (bundle->work->segments[0].eager_written)
        list_mark_eager_dirty(self);
    // Its descriptor tables are mirrored again when this list is submitted.
    self->has_bundle_tables |= bundle->work->table_count != 0;
    for (u32 t = 0; t < bundle->work->table_count; t++) {
        const ListRecording::TableUse& use = bundle->work->tables[t];
        list_note_table(self, use.heap, use.first, use.count, use.desktop_first);
    }
    // Its acceleration structures likewise: this parent takes its own references on their leases and
    // notes its own entries (their top-level views stay the bundle's: recorded on its desktop list),
    // so the ranges stay held while either list may replay the recording — the bundle's reset
    // releases only the bundle's references (and retires its captured segment instance into the
    // parents' refs above), never a parent's. The notes are indispensable (the bundle is recorded
    // naming the ranges), hence FATAL on OOM like Array growth itself.
    for (u32 b = 0; b < bundle->work->built_structure_count; b++) {
        const ListRecording::BuiltStructure& bs = bundle->work->built_structures[b];
        ListRecording::BuiltStructure copy = {bs.address, bs.location, bs.nodes,       0,
                                              bs.top,     bs.lease,    bs.source_lease};
        rt_lease_acquire(&copy.lease);
        rt_lease_acquire(&copy.source_lease);
        if (self->work->built_structure_count == self->work->built_structure_capacity) {
            u32 capacity =
                self->work->built_structure_capacity ? self->work->built_structure_capacity * 2 : 16;
            void* grown =
                realloc(self->work->built_structures, capacity * sizeof(*self->work->built_structures));
            if (!grown)
                FATAL("out of memory noting a bundle's acceleration structures");
            self->work->built_structures = (ListRecording::BuiltStructure*)grown;
            self->work->built_structure_capacity = capacity;
        }
        self->work->built_structures[self->work->built_structure_count++] = copy;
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
    // The DMA list's entries have the graphics list's names and parameters.
    ConsoleEntry dma[ARRAY_COUNT(k_dma_command_list_entries)];
    u32 dma_count = 0;
    for (u32 i = 0; i < n; i++)
        for (u32 d = 0; d < ARRAY_COUNT(k_dma_command_list_entries); d++)
            if (!strcmp(k_command_list_entries[s_entries[i].index], k_dma_command_list_entries[d]))
                dma[dma_count++] = {(u16)d, strcmp(k_dma_command_list_entries[d], "GetType")
                                                ? s_entries[i].fn
                                                : (void*)&dma_list_get_type};
    g_dma_list_table = console_build_table("ID3D12XboxDmaCommandList", k_dma_command_list_entries,
                                           ARRAY_COUNT(k_dma_command_list_entries), dma, dma_count);
    D3D12_FEATURE_DATA_D3D12_OPTIONS15 o15 = {};
    g_triangle_fans =
        SUCCEEDED(gpu_device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS15, &o15, sizeof(o15))) &&
        o15.TriangleFanSupported;
}

static ConsoleCommandList* alloc_list(ConsoleDevice* device, D3D12_COMMAND_LIST_TYPE type) {
    bool dma = type == CONSOLE_COMMAND_LIST_TYPE_DMA;
    ConsoleCommandList* list =
        (ConsoleCommandList*)console_alloc(sizeof(ConsoleCommandList), dma ? &k_dma_list_class : &k_list_class,
                                           dma ? g_dma_list_table : g_list_table, nullptr);
    list->type = console_desktop_list_type(type);
    list->device = device->desktop;
    list->work = take_recording(list->type);
    return list;
}

HRESULT console_create_closed_command_list(ConsoleDevice* device, D3D12_COMMAND_LIST_TYPE type, REFIID iid,
                                           void** out) {
    if (console_desktop_list_type(type) > D3D12_COMMAND_LIST_TYPE_COPY) {
        LOG_E("d3d12", "CreateCommandList1: list type %d not supported yet", type);
        return E_NOTIMPL;
    }
    // No segment until the first Reset brings an allocator to record on.
    ConsoleCommandList* list = alloc_list(device, type);
    return console_return(list, iid, out);
}

HRESULT console_create_command_list(ConsoleDevice* device, const ConsoleCommandListDesc* desc,
                                    ConsoleCommandAllocator* allocator, void* initial_state, REFIID iid,
                                    void** out) {
    if (!desc || !allocator)
        return E_INVALIDARG;
    if (console_desktop_list_type(desc->type) > D3D12_COMMAND_LIST_TYPE_COPY) {
        LOG_E("d3d12", "CreateCommandListX: list type %d not supported yet", desc->type);
        return E_NOTIMPL;
    }
    // The segments own the desktop lists, so the object itself has no desktop counterpart.
    ConsoleCommandList* list = alloc_list(device, desc->type);
    list->allocator = allocator;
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
