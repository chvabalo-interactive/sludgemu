// Descriptor writes: console view creation and descriptor copies, mirrored into desktop
// descriptors (see ConsoleDescriptorHeap).

#include <stddef.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "gpu/console_layout.h"
#include "gpu/formats.h"
#include "gpu/gpu_window.h"
#include "hle/d3d12/command_fixups.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/depth_twins.h"
#include "hle/d3d12/target_tiles.h"
#include "hle/d3d12/texture_sync.h"
#include "hle/d3d12/view_records.h"
#include "hle/d3d12/views.h"

struct ViewProfScope {
    bool is_copy;
    u64 t0;
    explicit ViewProfScope(bool copy) : is_copy(copy), t0(prof_enabled() ? prof_now_qpc() : 0) {}
    ~ViewProfScope() {
        if (t0)
            prof_add_view_sample(is_copy, prof_now_qpc() - t0);
    }
};

// Console slots get a marker naming the view they hold (their desktop descriptor, or a view record, see
// DESCRIPTOR_MARKER_MAGIC), which makes a title's own raw copies of descriptor memory recognizable.
struct SlotMarker {
    u32 magic;
    u32 type;
    u64 desktop_cpu;
};
#define SLOT_MARKER_MAGIC DESCRIPTOR_MARKER_MAGIC

// Render target and depth views also note the desktop format and sample count after the marker
// (their console slots are far larger), which desktop pipelines are made for, and the target texture they
// write (target_tiles_id, 0 for none), which binding or clearing them touches (see target_tiles.h). Title
// copies of the slot carry it along.
struct TargetMarker {
    SlotMarker slot;
    u32 format;
    u32 samples;
    u32 target;
};
static_assert(sizeof(TargetMarker) <= CONSOLE_DESCRIPTOR_SIZE_RTV, "target marker fits");

// Null views keep the title's view dimension, with a format of their kind and nothing else: their
// description must still be valid, and reads through them return zero whatever it says.
#define NULL_VIEW_FORMAT       DXGI_FORMAT_R8G8B8A8_UNORM
#define NULL_DEPTH_VIEW_FORMAT DXGI_FORMAT_D32_FLOAT

// A view made through its view record (see DESCRIPTOR_MARKER_RECORD), which the marker names (key.type_word
// is the marker's type word). The marker is all the slot holds of it: the record keeps the console
// descriptor for the descriptor shadow, and the rest of the slot is the title's (see DESCRIPTOR_MARKER_BYTES).
static void finish_record_write(const DescriptorSlot& slot, const ViewKey& key) {
    console_descriptor_write_record(slot, key);
}

// The key of a texture view (a resource heap's) of `texture`, whose desktop texture is `desktop` (nullptr:
// a null view, which keeps nothing), with console descriptor `bits` (`image`: an image descriptor; zeros
// for a view without a texture), in the slot's heap type. The description goes in separately; `format` is
// its desktop format, whose value type translated programs declare the view with (see
// DESCRIPTOR_MARKER_ELEMENT_SHIFT).
static void texture_view_key(const DescriptorSlot& slot, ShadowViewKind kind, u32 dimension,
                             DXGI_FORMAT format, ConsoleResource* texture, ID3D12Resource* desktop,
                             const u32 bits[8], bool image, ViewKey* key) {
    memset(key, 0, sizeof(*key));
    key->type_word = (u32)slot.type | (u32)kind << 8 | (image ? DESCRIPTOR_MARKER_IMAGE : 0u) |
                     DESCRIPTOR_MARKER_RECORD | dimension << DESCRIPTOR_MARKER_DIMENSION_SHIFT |
                     (u32)desktop_view_element(format) << DESCRIPTOR_MARKER_ELEMENT_SHIFT;
    key->keeper = desktop ? (u64)texture : 0;
    key->resource = (u64)desktop;
    memcpy(key->bits, bits, sizeof(key->bits));
}

bool view_key_is_buffer(const ViewKey& key) {
    if ((key.view & ~VIEW_KEY_FLAG_MASK) != VIEW_KEY_UAV)
        return false;
    D3D12_UNORDERED_ACCESS_VIEW_DESC d;
    memcpy(&d, key.desc, sizeof(d));
    return d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER;
}

void write_read_view(ID3D12Resource* buffer, const D3D12_UNORDERED_ACCESS_VIEW_DESC& uav,
                     D3D12_CPU_DESCRIPTOR_HANDLE read) {
    if (!read.ptr)
        return;
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = uav.Format;
    d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Buffer.FirstElement = uav.Buffer.FirstElement;
    d.Buffer.NumElements = uav.Buffer.NumElements;
    d.Buffer.Flags =
        uav.Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE;
    gpu_device()->CreateShaderResourceView(buffer, &d, read);
}

void write_record_view(const ViewKey& key, D3D12_CPU_DESCRIPTOR_HANDLE dest,
                       D3D12_CPU_DESCRIPTOR_HANDLE read) {
    ID3D12Device13* device = gpu_device();
    ID3D12Resource* resource = (ID3D12Resource*)key.resource;
    switch (key.view & ~VIEW_KEY_FLAG_MASK) {
    case VIEW_KEY_SRV: {
        D3D12_SHADER_RESOURCE_VIEW_DESC d;
        memcpy(&d, key.desc, sizeof(d));
        device->CreateShaderResourceView(resource, &d, dest);
        break;
    }
    case VIEW_KEY_UAV: {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d;
        memcpy(&d, key.desc, sizeof(d));
        device->CreateUnorderedAccessView(resource, nullptr, &d, dest);
        if (d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER)
            write_read_view(resource, d, read);
        break;
    }
    case VIEW_KEY_SAMPLER: {
        D3D12_SAMPLER_DESC d;
        memcpy(&d, key.desc, sizeof(d));
        device->CreateSampler(&d, dest);
        break;
    }
    case VIEW_KEY_SAMPLER2: {
        D3D12_SAMPLER_DESC2 d;
        memcpy(&d, key.desc, sizeof(d));
        device->CreateSampler2(&d, dest);
        break;
    }
    default:
        LOG_E_ONCE("d3d12", "view key of unknown kind %u", key.view);
        break;
    }
}

static void finish_target_write(const DescriptorSlot& slot, DXGI_FORMAT format, const ConsoleResource* r,
                                ID3D12Resource* desktop) {
    TargetMarker marker = {{SLOT_MARKER_MAGIC, (u32)slot.type, slot.cpu.ptr}, (u32)format, 1};
    if (desktop) {
        marker.samples = desktop->GetDesc().SampleDesc.Count;
        marker.target = target_tiles_id(r);
    } else {
        marker.format = DXGI_FORMAT_UNKNOWN;
    }
    console_descriptor_write_bytes(slot.heap, slot.console, &marker, sizeof(marker));
    console_descriptor_publish(slot, 1);
}

bool view_target_info_from_slot(const DescriptorSlot& slot, TargetViewInfo* out) {
    if (slot.type != D3D12_DESCRIPTOR_HEAP_TYPE_RTV && slot.type != D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
        return false;
    TargetMarker marker;
    memcpy(&marker, slot.console, sizeof(marker));
    if (marker.slot.magic != SLOT_MARKER_MAGIC)
        return false;
    out->format = marker.format;
    out->samples = marker.samples;
    out->target = marker.target;
    return true;
}

bool view_target_info(u64 console_handle, TargetViewInfo* out) {
    DescriptorSlot slot;
    if (!console_descriptor_slots(console_handle, 1, &slot))
        return false;
    return view_target_info_from_slot(slot, out);
}

void view_target_touch_slot(const DescriptorSlot& slot) {
    TargetViewInfo info;
    if (view_target_info_from_slot(slot, &info) && info.target)
        target_tiles_touch_id(info.target);
}

void view_target_touch(u64 console_handle) {
    TargetViewInfo info;
    if (view_target_info(console_handle, &info) && info.target)
        target_tiles_touch_id(info.target);
}


// Bytes per element of the formats typed buffer views use; 0 for others.
static u32 buffer_format_bytes(DXGI_FORMAT format) {
    switch (format) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32A32_SINT:
        return 16;
    case DXGI_FORMAT_R32G32B32_TYPELESS:
    case DXGI_FORMAT_R32G32B32_FLOAT:
    case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32_SINT:
        return 12;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM:
    case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32_SINT:
        return 8;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
    case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R11G11B10_FLOAT:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R8G8B8A8_SNORM:
    case DXGI_FORMAT_R8G8B8A8_SINT:
    case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT:
    case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R16G16_SNORM:
    case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
        return 4;
    case DXGI_FORMAT_R8G8_TYPELESS:
    case DXGI_FORMAT_R8G8_UNORM:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R8G8_SINT:
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_R16_FLOAT:
    case DXGI_FORMAT_R16_UNORM:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R16_SNORM:
    case DXGI_FORMAT_R16_SINT:
        return 2;
    case DXGI_FORMAT_R8_TYPELESS:
    case DXGI_FORMAT_R8_UNORM:
    case DXGI_FORMAT_R8_UINT:
    case DXGI_FORMAT_R8_SNORM:
    case DXGI_FORMAT_R8_SINT:
        return 1;
    default:
        return 0;
    }
}

static u32 buffer_element_bytes(DXGI_FORMAT format, u32 structure_stride, bool raw) {
    if (raw)
        return 4;
    if (structure_stride)
        return structure_stride;
    return buffer_format_bytes(format);
}

// The console buffer descriptor's dwords 0-3 for a buffer view of `buffer_address` as the title
// described it (before its desktop translation): the first element's address, the stride of
// structured and typed views, and records counting bytes in raw views and elements in the others.
// Views desktop can't make (null views) get no records, which programs testing the count see as empty.
// Typed views keep their format in the desktop view only (see shadow_buffer_descriptor).
static void buffer_descriptor_bits(u64 buffer_address, u64 first_element, u32 num_elements,
                                   DXGI_FORMAT format, u32 structure_stride, bool raw, bool viewed,
                                   u32 out[4]) {
    u32 element_bytes = buffer_element_bytes(format, structure_stride, raw);
    u64 records = raw ? (u64)num_elements * 4 : num_elements;
    if (!viewed)
        records = 0;
    else if (records > 0xFFFFFFFFu)
        records = 0xFFFFFFFFu;
    shadow_buffer_descriptor(buffer_address + first_element * element_bytes, raw ? 0 : element_bytes,
                             (u32)records, out);
}

// What a buffer view's slot marker adds: that raw and structured views are raw views on desktop (whose bias
// the shadow records, see DESCRIPTOR_MARKER_RAW_VIEW), and the actual desktop format of a live typed view.
// Typed views of 3-channel 32-bit floats are raw views too, of SHADOW_ELEMENT_FLOAT3 elements.
static u32 buffer_marker_bits(u32 structure_stride, bool raw, DXGI_FORMAT format, bool viewed,
                              ShadowViewKind kind) {
    if (raw || structure_stride)
        return DESCRIPTOR_MARKER_RAW_VIEW;
    if (format == DXGI_FORMAT_R32G32B32_FLOAT)
        return DESCRIPTOR_MARKER_RAW_VIEW | (viewed ? (u32)SHADOW_ELEMENT_FLOAT3 << DESCRIPTOR_MARKER_ELEMENT_SHIFT : 0u);
    return viewed ? typed_buffer_marker_format(kind, format) : 0u;
}

// The structure stride a typed buffer view's desktop view takes: 12 for 3-channel 32-bit floats, which no
// device loads through a typed read-write view (a raw view of their bytes, see SHADOW_ELEMENT_FLOAT3), else
// the view's own.
static u32 desktop_structure_stride(DXGI_FORMAT format, u32 structure_stride, bool raw) {
    return !raw && !structure_stride && format == DXGI_FORMAT_R32G32B32_FLOAT ? 12 : structure_stride;
}

static D3D12_SHADER_RESOURCE_VIEW_DESC null_srv(D3D12_SRV_DIMENSION dimension);
static D3D12_UNORDERED_ACCESS_VIEW_DESC null_uav(D3D12_UAV_DIMENSION dimension);

// A buffer view on desktop: where its bytes live (the window holding them) and how the view reads
// them. Typed views keep their format and start at their first element. Structured and raw views become
// raw views: translated shaders address all of them in bytes, with the console's own strides. A raw view
// starts at the base rounded down to 16 bytes (desktop raw views start 16-byte aligned), up to 12 bytes
// before it, and shaders add that bias to their offsets from the base (see SHADER_RAW_VIEW_BIAS_MASK).
// Every buffer a translation gives allows unordered access (page table segments and windows, see
// gpu/page_tables.h), so any view of title memory can be an unordered access view (see BufferViewPlan).
struct BufferView {
    ID3D12Resource* buffer; // nullptr (logged) if desktop can't show the view
    DXGI_FORMAT format;
    u64 first_element;
    u32 element_count;
    bool raw;       // set for views desktop can't show too: their null views are raw ones
    bool permanent; // backed by a permanent page-table segment or physical chunk window (no AddRef/Release
                    // needed)
    bool buffer_leased; // buffer_view() captured the caller's own reference on a private window buffer:
                        // released by write_buffer_view / after record registration (the record holds its
                        // own reference, see hold_payload)
    bool is_pt;         // backed by a page-table segment (out_page_table from gpu_translate)
    bool pt_pinned;     // buffer_view() acquired a temporary page-table view pin over [pt_base, pt_base+pt_bytes)
    u64 pt_base;
    u64 pt_bytes;
};

static bool fill_raw_buffer_view(u64 base, u64 offset, u64 bytes, BufferView* v) {
    // The view starts at the base rounded down to 16 bytes (raw_view_range): programs add the bias they
    // read from the base in the descriptor shadow. Translations keep addresses modulo a page (windows and
    // page table segments are page-granular), so the view's bias is the base's.
    RawViewFit fit = ((offset ^ base) & SHADER_RAW_VIEW_BIAS_MASK) != 0
                         ? RAW_VIEW_UNALIGNED
                         : raw_view_range(offset, bytes, &v->first_element, &v->element_count);
    if (fit == RAW_VIEW_UNALIGNED) {
        LOG_E_ONCE("d3d12", "buffer view of 0x%llx: no raw view at byte offset %llu of its window", base,
                   (unsigned long long)offset);
        return false;
    }
    if (fit == RAW_VIEW_CUT)
        LOG_E_ONCE("d3d12", "buffer view of 0x%llx: %llu bytes are more than a raw view holds", base,
                   (unsigned long long)bytes);
    v->format = DXGI_FORMAT_R32_TYPELESS;
    return true;
}

static BufferView buffer_view_from_address(u64 base, u64 bytes, u32 element_bytes, DXGI_FORMAT format,
                                           u32 num_elements, bool raw_view, const GpuAddress& a) {
    BufferView v = {};
    v.raw = raw_view;
    if (v.raw) {
        if (!fill_raw_buffer_view(base, a.offset, bytes, &v)) {
            if (!a.permanent && a.buffer)
                a.buffer->Release();
            return v;
        }
    } else {
        if (a.offset % element_bytes != 0) {
            LOG_E_ONCE("d3d12", "buffer view of 0x%llx: its window starts mid-element (%u-byte elements)",
                       base, element_bytes);
            if (!a.permanent && a.buffer)
                a.buffer->Release();
            return v;
        }
        v.format = format;
        v.first_element = a.offset / element_bytes;
        v.element_count = num_elements;
    }
    v.buffer = a.buffer;
    v.permanent = a.permanent;
    v.buffer_leased = !a.permanent && a.buffer != nullptr;
    return v;
}

static BufferView buffer_view(u64 buffer_address, u64 first_element, u32 num_elements, DXGI_FORMAT format,
                              u32 structure_stride, bool raw, GpuAccess access, bool reads_window = false,
                              bool pin_view = false) {
    u64 sub_t0 = prof_enabled() ? prof_now_qpc() : 0;
    BufferView v = {};
    v.raw = raw || structure_stride != 0;
    // A null view (no memory, address 0) and an empty view reach nothing; desktop D3D12 has no empty views
    // (and the driver removes the device for one).
    if (!buffer_address || !num_elements) {
        if (sub_t0)
            prof_add_view_sub(1, prof_now_qpc() - sub_t0);
        return v;
    }
    u32 element_bytes = buffer_element_bytes(format, structure_stride, raw);
    if (element_bytes == 0) {
        LOG_E_ONCE("d3d12", "buffer view of 0x%llx with an unsupported format", buffer_address);
        if (sub_t0)
            prof_add_view_sub(1, prof_now_qpc() - sub_t0);
        return v;
    }
    u64 base = buffer_address + first_element * element_bytes;
    u64 bytes = (u64)num_elements * element_bytes;
    // A raw view reaches no further than the most bytes a buffer view holds (raw_view_range cuts it there):
    // the rest isn't translated, so that a longer range (an unbounded one) still gets the part it can show.
    // The desktop view is bounded to what is translated: the page tables keep only that current.
    const u64 raw_reach = 4ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    u64 translate_bytes = v.raw && bytes > raw_reach ? raw_reach : bytes;
    GpuAddress a;
    bool is_pt = false;
    bool pt_pinned = false;
    if (!gpu_translate(base, translate_bytes, access, &a, &is_pt, false, reads_window, pin_view,
                       &pt_pinned, false, true)) {
        if (sub_t0)
            prof_add_view_sub(1, prof_now_qpc() - sub_t0);
        return v;
    }
    v = buffer_view_from_address(base, bytes, element_bytes, format, num_elements, v.raw, a);
    if (v.buffer)
        v.is_pt = is_pt;
    if (v.buffer && pt_pinned) {
        v.pt_pinned = true;
        v.pt_base = base;
        v.pt_bytes = translate_bytes;
    } else if (pt_pinned) {
        gpu_page_tables_view_unpin(base, translate_bytes);
    }
    if (sub_t0)
        prof_add_view_sub(1, prof_now_qpc() - sub_t0);
    return v;
}

// The desktop view of a title buffer view, of the kind its plan says (see BufferViewPlan), as a view key's
// description and resource (see write_record_view). A view desktop can't show is a null view of the same
// kind and shape (raw or typed), whose description must still be valid. Returns the buffer viewed, nullptr
// for a null view. No view has a desktop counter: desktop counters belong to structured views only, which
// are raw views here, and translated programs keep append and consume counters themselves.
static ID3D12Resource* buffer_view_key(const BufferView& v, ShadowViewKind kind, ViewKey* key) {
    memset(key, 0, sizeof(*key));
    DXGI_FORMAT format = v.buffer ? v.format : v.raw ? DXGI_FORMAT_R32_TYPELESS : NULL_VIEW_FORMAT;
    u64 first = v.buffer ? v.first_element : 0;
    u32 count = v.buffer ? v.element_count : 0;
    u32 perm_flag = (v.buffer && v.permanent) ? VIEW_KEY_PERMANENT_RES : 0u;
    u32 pt_flag = (v.buffer && v.pt_pinned) ? VIEW_KEY_PT_PINNED : 0u;
    key->resource = (u64)v.buffer;
    if (kind == SHADOW_VIEW_SRV) {
        static_assert(sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC) <= VIEW_KEY_DESC_BYTES,
                      "view key holds SRV desc");
        key->view = VIEW_KEY_SRV | perm_flag | pt_flag;
        D3D12_SHADER_RESOURCE_VIEW_DESC* d = (D3D12_SHADER_RESOURCE_VIEW_DESC*)key->desc;
        d->Format = format;
        d->ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d->Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d->Buffer.FirstElement = first;
        d->Buffer.NumElements = count;
        d->Buffer.Flags = v.raw ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE;
        return v.buffer;
    }
    static_assert(sizeof(D3D12_UNORDERED_ACCESS_VIEW_DESC) <= VIEW_KEY_DESC_BYTES, "view key holds UAV desc");
    key->view = VIEW_KEY_UAV | perm_flag | pt_flag;
    D3D12_UNORDERED_ACCESS_VIEW_DESC* d = (D3D12_UNORDERED_ACCESS_VIEW_DESC*)key->desc;
    d->Format = format;
    d->ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    d->Buffer.FirstElement = first;
    d->Buffer.NumElements = count;
    d->Buffer.Flags = v.raw ? D3D12_BUFFER_UAV_FLAG_RAW : D3D12_BUFFER_UAV_FLAG_NONE;
    return v.buffer;
}

// Writes the desktop view of a title buffer view at `dest` directly without a ViewKey roundtrip.
// Callers passing a pre-validated GpuAddress raw buffer (page-table segment or GPU window, guaranteed
// BUFFER + ALLOW_UNORDERED_ACCESS) set `skip_desc_check = true` to avoid a per-CBV ID3D12Resource::GetDesc().
static void write_buffer_view(const BufferView& v, ShadowViewKind kind, D3D12_CPU_DESCRIPTOR_HANDLE dest,
                              D3D12_CPU_DESCRIPTOR_HANDLE read, bool skip_desc_check = false) {
    ID3D12Resource* lease = v.buffer_leased ? v.buffer : nullptr; // released on every exit below
    ID3D12Resource* res = v.buffer;
    DXGI_FORMAT format = res ? v.format : v.raw ? DXGI_FORMAT_R32_TYPELESS : NULL_VIEW_FORMAT;
    u64 first = res ? v.first_element : 0;
    u32 count = res ? v.element_count : 0;
    if (res && !skip_desc_check) {
        D3D12_RESOURCE_DESC rdesc = res->GetDesc();
        bool ok = rdesc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && count > 0;
        if (kind == SHADOW_VIEW_UAV && !(rdesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            ok = false;
        if (ok) {
            if (v.raw) {
                const u64 max_raw = 1ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
                u64 total_dwords = rdesc.Width / 4;
                if (format != DXGI_FORMAT_R32_TYPELESS || count > max_raw || first > total_dwords ||
                    (u64)count > total_dwords - first)
                    ok = false;
            } else {
                u32 eb = format_info(format).bytes_per_element;
                if (!eb || first > rdesc.Width / eb || (u64)count > rdesc.Width / eb - first)
                    ok = false;
            }
        }
        if (!ok) {
            LOG_E_ONCE("d3d12",
                  "INVALID write_buffer_view: kind=%d raw=%d fmt=%u first=%llu count=%u res=%p dim=%d "
                  "width=%llu flags=0x%x; falling back to null",
                  (int)kind, (int)v.raw, (u32)format, (unsigned long long)first, count, (void*)res,
                  (int)rdesc.Dimension, (unsigned long long)rdesc.Width, (u32)rdesc.Flags);
            res = nullptr;
            format = v.raw ? DXGI_FORMAT_R32_TYPELESS : NULL_VIEW_FORMAT;
            first = 0;
            count = 0;
        }
    }
    if (kind == SHADOW_VIEW_SRV) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
        d.Format = format;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.FirstElement = first;
        d.Buffer.NumElements = count;
        d.Buffer.Flags = v.raw ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE;
        gpu_device()->CreateShaderResourceView(res, &d, dest);
        if (lease)
            lease->Release();
        return;
    }
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.Format = format;
    d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    d.Buffer.FirstElement = first;
    d.Buffer.NumElements = count;
    d.Buffer.Flags = v.raw ? D3D12_BUFFER_UAV_FLAG_RAW : D3D12_BUFFER_UAV_FLAG_NONE;
    gpu_device()->CreateUnorderedAccessView(res, nullptr, &d, dest);
    write_read_view(res, d, read);
    if (lease)
        lease->Release();
}

// The plan for a buffer view the title made as `made` (see BufferViewPlan): typed views are those neither
// raw nor structured.
static BufferViewPlan title_buffer_plan(ShadowViewKind made, DXGI_FORMAT format, u32 structure_stride,
                                        bool raw) {
    bool typed = !raw && !structure_stride && format != DXGI_FORMAT_R32G32B32_FLOAT; // see SHADOW_ELEMENT_FLOAT3
    return buffer_view_plan(made, typed, typed && gpu_typed_uav_load(format));
}

// A typed buffer view the device can't read through (BufferViewPlan::unreadable): a null view, logged once
// per format.
static BufferView unreadable_buffer_view(DXGI_FORMAT format) {
    static volatile LONG logged[8]; // a bit per DXGI format
    u32 f = (u32)format & 255;
    if (!(InterlockedOr(&logged[f / 32], (LONG)(1u << (f % 32))) & (LONG)(1u << (f % 32))))
        LOG_W("d3d12",
              "typed buffer views in DXGI format %u: the device can't load that format through unordered "
              "access views, which translated programs read buffers through; they read zeros",
              f);
    return BufferView{};
}

// --- texture views -----------------------------------------------------------------------------------
//
// Texture views go through their full description: desktop formats can differ from the console's
// (depth textures are typeless, console-only formats have stand-ins), so what a null description
// means is spelled out, and a view desktop can't make becomes a null view of the same kind rather
// than leaving the slot stale.

// The desktop format of a texture view the title made in console format `view` (UNKNOWN: the
// texture's own); false if desktop can't show the texture that way. Call once its desktop texture exists.
static bool texture_view_format(const ConsoleResource* r, DXGI_FORMAT view, bool shader_read,
                                DXGI_FORMAT* out) {
    if (!format_view_compatible(r->desc.Format, view)) {
        LOG_W_ONCE("d3d12",
                   "texture of format %d viewed as format %d: no desktop equivalent, writing null views",
                   r->desc.Format, view);
        return false;
    }
    DXGI_FORMAT f = view != DXGI_FORMAT_UNKNOWN ? view : r->desc.Format;
    DXGI_FORMAT target = format_desktop_target(r->desc.Format, r->desc.Flags);
    if (r->desc.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && target == DXGI_FORMAT_R16G16B16A16_FLOAT &&
        f == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) {
        *out = DXGI_FORMAT_R16G16B16A16_FLOAT;
        return true;
    }
    *out = shader_read ? format_desktop_shader_read(f) : format_desktop(f);
    // A texture created with castable formats takes views only in those (and its own): any other is invalid
    // on desktop, where an invalid view can remove the device.
    return *out != DXGI_FORMAT_UNKNOWN && console_texture_view_listed(r, *out);
}

// Planes of a desktop format (depth and stencil, or video luma and chroma), asked once per format.
u32 desktop_plane_count(ID3D12Device* device, DXGI_FORMAT format) {
    static volatile u8 s_planes[256]; // 0: not asked yet
    u32 f = (u32)format;
    if (f >= ARRAY_COUNT(s_planes))
        return 1;
    if (!s_planes[f]) {
        D3D12_FEATURE_DATA_FORMAT_INFO info = {format, 0};
        bool ok = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &info, sizeof(info)));
        s_planes[f] = (u8)(ok && info.PlaneCount ? info.PlaneCount : 1);
    }
    return s_planes[f];
}

// Desktop treats a view of a plane its texture doesn't have as fatal (it removes the device).
static bool texture_plane_ok(ID3D12Device* device, const ConsoleResource* r, ID3D12Resource* desktop,
                             u32 plane, DXGI_FORMAT view) {
    if (plane < desktop_plane_count(device, desktop->GetDesc().Format))
        return true;
    LOG_W_ONCE("d3d12",
               "view of plane %u of a texture of format %d (as format %d), which has no such plane; "
               "writing null views",
               plane, r->desc.Format, view);
    return false;
}

static u32 srv_plane(const D3D12_SHADER_RESOURCE_VIEW_DESC& d) {
    if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D)
        return d.Texture2D.PlaneSlice;
    return d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY ? d.Texture2DArray.PlaneSlice : 0;
}

static u32 uav_plane(const D3D12_UNORDERED_ACCESS_VIEW_DESC& d) {
    if (d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D)
        return d.Texture2D.PlaneSlice;
    return d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY ? d.Texture2DArray.PlaneSlice : 0;
}

static u32 rtv_plane(const D3D12_RENDER_TARGET_VIEW_DESC& d) {
    if (d.ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D)
        return d.Texture2D.PlaneSlice;
    return d.ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DARRAY ? d.Texture2DArray.PlaneSlice : 0;
}

// The texture's desktop counterpart; nullptr (the view becomes null) for a null resource or one with
// no desktop texture.
static ID3D12Resource* texture_view_target(const ConsoleResource* r) {
    u64 offset;
    return r ? console_resource_desktop((ConsoleResource*)r, &offset, GPU_READ) : nullptr;
}

static D3D12_SHADER_RESOURCE_VIEW_DESC null_srv(D3D12_SRV_DIMENSION dimension) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = NULL_VIEW_FORMAT;
    d.ViewDimension = dimension;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    switch (dimension) {
    case D3D12_SRV_DIMENSION_TEXTURE1DARRAY:
        d.Texture1DArray.ArraySize = 1;
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
        d.Texture2DArray.ArraySize = 1;
        break;
    case D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY:
        d.Texture2DMSArray.ArraySize = 1;
        break;
    case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY:
        d.TextureCubeArray.NumCubes = 1;
        break;
    case D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE:
        d.Format = DXGI_FORMAT_UNKNOWN; // acceleration structures have none; location 0 is null
        break;
    default:
        break;
    }
    // Every texture dimension with mips has the count second, after the most detailed mip.
    if (dimension != D3D12_SRV_DIMENSION_TEXTURE2DMS && dimension != D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY &&
        dimension != D3D12_SRV_DIMENSION_BUFFER &&
        dimension != D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE)
        d.Texture2D.MipLevels = 1;
    return d;
}

static D3D12_UNORDERED_ACCESS_VIEW_DESC null_uav(D3D12_UAV_DIMENSION dimension) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.Format = NULL_VIEW_FORMAT;
    d.ViewDimension = dimension;
    if (dimension == D3D12_UAV_DIMENSION_TEXTURE1DARRAY)
        d.Texture1DArray.ArraySize = 1;
    else if (dimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY)
        d.Texture2DArray.ArraySize = 1;
    else if (dimension == D3D12_UAV_DIMENSION_TEXTURE3D)
        d.Texture3D.WSize = 1;
    return d;
}

static D3D12_RENDER_TARGET_VIEW_DESC null_rtv(D3D12_RTV_DIMENSION dimension) {
    D3D12_RENDER_TARGET_VIEW_DESC d = {};
    d.Format = NULL_VIEW_FORMAT;
    d.ViewDimension = dimension;
    if (dimension == D3D12_RTV_DIMENSION_TEXTURE1DARRAY)
        d.Texture1DArray.ArraySize = 1;
    else if (dimension == D3D12_RTV_DIMENSION_TEXTURE2DARRAY)
        d.Texture2DArray.ArraySize = 1;
    else if (dimension == D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY)
        d.Texture2DMSArray.ArraySize = 1;
    else if (dimension == D3D12_RTV_DIMENSION_TEXTURE3D)
        d.Texture3D.WSize = 1;
    return d;
}

static D3D12_DEPTH_STENCIL_VIEW_DESC null_dsv(D3D12_DSV_DIMENSION dimension) {
    D3D12_DEPTH_STENCIL_VIEW_DESC d = {};
    d.Format = NULL_DEPTH_VIEW_FORMAT;
    d.ViewDimension = dimension;
    if (dimension == D3D12_DSV_DIMENSION_TEXTURE1DARRAY)
        d.Texture1DArray.ArraySize = 1;
    else if (dimension == D3D12_DSV_DIMENSION_TEXTURE2DARRAY)
        d.Texture2DArray.ArraySize = 1;
    else if (dimension == D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY)
        d.Texture2DMSArray.ArraySize = 1;
    return d;
}

// Null acceleration structure views need a device with raytracing; asked once.
static bool raytracing_supported() {
    static volatile long s_known = 0; // 1: no, 2: yes
    if (!s_known) {
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5 = {};
        bool yes =
            SUCCEEDED(gpu_device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof(o5))) &&
            o5.RaytracingTier != D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
        s_known = yes ? 2 : 1;
    }
    return s_known == 2;
}

void write_null_view(D3D12_DESCRIPTOR_HEAP_TYPE type, u32 kind, u32 dimension,
                     D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    ID3D12Device13* device = gpu_device();
    if (type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) {
        D3D12_SAMPLER_DESC d = {};
        d.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
        d.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        d.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        d.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        d.MaxAnisotropy = 1;
        d.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        d.MaxLOD = D3D12_FLOAT32_MAX;
        device->CreateSampler(&d, dest);
        return;
    }
    if (kind == SHADOW_VIEW_UAV) {
        // Multisampled unordered access views need a feature devices may lack.
        bool ok = dimension >= D3D12_UAV_DIMENSION_BUFFER && dimension <= D3D12_UAV_DIMENSION_TEXTURE3D &&
                  dimension != D3D12_UAV_DIMENSION_TEXTURE2DMS &&
                  dimension != D3D12_UAV_DIMENSION_TEXTURE2DMSARRAY;
        D3D12_UNORDERED_ACCESS_VIEW_DESC d =
            null_uav(ok ? (D3D12_UAV_DIMENSION)dimension : D3D12_UAV_DIMENSION_TEXTURE2D);
        device->CreateUnorderedAccessView(nullptr, nullptr, &d, dest);
        return;
    }
    bool ok = dimension >= D3D12_SRV_DIMENSION_BUFFER && dimension <= D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
    if (dimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE)
        ok = raytracing_supported();
    D3D12_SHADER_RESOURCE_VIEW_DESC d =
        null_srv(ok ? (D3D12_SRV_DIMENSION)dimension : D3D12_SRV_DIMENSION_TEXTURE2D);
    device->CreateShaderResourceView(nullptr, &d, dest);
}

static bool is_array(const D3D12_RESOURCE_DESC1& r) {
    return r.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D && r.DepthOrArraySize > 1;
}

// Whole-texture descriptions, in the texture's own format (UNKNOWN until texture_view_format).
D3D12_SHADER_RESOURCE_VIEW_DESC whole_texture_srv(const D3D12_RESOURCE_DESC1& r) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    const UINT all = (UINT)-1;
    if (r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) {
        d.ViewDimension = is_array(r) ? D3D12_SRV_DIMENSION_TEXTURE1DARRAY : D3D12_SRV_DIMENSION_TEXTURE1D;
        d.Texture1DArray.MipLevels = all;
        d.Texture1DArray.ArraySize = r.DepthOrArraySize;
    } else if (r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        d.Texture3D.MipLevels = all;
    } else if (r.SampleDesc.Count > 1) {
        d.ViewDimension =
            is_array(r) ? D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY : D3D12_SRV_DIMENSION_TEXTURE2DMS;
        d.Texture2DMSArray.ArraySize = r.DepthOrArraySize;
    } else {
        d.ViewDimension = is_array(r) ? D3D12_SRV_DIMENSION_TEXTURE2DARRAY : D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Texture2DArray.MipLevels = all;
        d.Texture2DArray.ArraySize = r.DepthOrArraySize;
    }
    return d;
}

D3D12_UNORDERED_ACCESS_VIEW_DESC whole_texture_uav(const D3D12_RESOURCE_DESC1& r) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    if (r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) {
        d.ViewDimension = is_array(r) ? D3D12_UAV_DIMENSION_TEXTURE1DARRAY : D3D12_UAV_DIMENSION_TEXTURE1D;
        d.Texture1DArray.ArraySize = r.DepthOrArraySize;
    } else if (r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
        d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
        d.Texture3D.WSize = (UINT)-1;
    } else {
        d.ViewDimension = is_array(r) ? D3D12_UAV_DIMENSION_TEXTURE2DARRAY : D3D12_UAV_DIMENSION_TEXTURE2D;
        d.Texture2DArray.ArraySize = r.DepthOrArraySize;
    }
    return d;
}

static D3D12_RENDER_TARGET_VIEW_DESC whole_texture_rtv(const D3D12_RESOURCE_DESC1& r) {
    D3D12_RENDER_TARGET_VIEW_DESC d = {};
    if (r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) {
        d.ViewDimension = is_array(r) ? D3D12_RTV_DIMENSION_TEXTURE1DARRAY : D3D12_RTV_DIMENSION_TEXTURE1D;
        d.Texture1DArray.ArraySize = r.DepthOrArraySize;
    } else if (r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
        d.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
        d.Texture3D.WSize = (UINT)-1;
    } else if (r.SampleDesc.Count > 1) {
        d.ViewDimension =
            is_array(r) ? D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY : D3D12_RTV_DIMENSION_TEXTURE2DMS;
        d.Texture2DMSArray.ArraySize = r.DepthOrArraySize;
    } else {
        d.ViewDimension = is_array(r) ? D3D12_RTV_DIMENSION_TEXTURE2DARRAY : D3D12_RTV_DIMENSION_TEXTURE2D;
        d.Texture2DArray.ArraySize = r.DepthOrArraySize;
    }
    return d;
}

static D3D12_DEPTH_STENCIL_VIEW_DESC whole_texture_dsv(const D3D12_RESOURCE_DESC1& r) {
    D3D12_DEPTH_STENCIL_VIEW_DESC d = {};
    if (r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) {
        d.ViewDimension = is_array(r) ? D3D12_DSV_DIMENSION_TEXTURE1DARRAY : D3D12_DSV_DIMENSION_TEXTURE1D;
        d.Texture1DArray.ArraySize = r.DepthOrArraySize;
    } else if (r.SampleDesc.Count > 1) {
        d.ViewDimension =
            is_array(r) ? D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY : D3D12_DSV_DIMENSION_TEXTURE2DMS;
        d.Texture2DMSArray.ArraySize = r.DepthOrArraySize;
    } else {
        d.ViewDimension = is_array(r) ? D3D12_DSV_DIMENSION_TEXTURE2DARRAY : D3D12_DSV_DIMENSION_TEXTURE2D;
        d.Texture2DArray.ArraySize = r.DepthOrArraySize;
    }
    return d;
}

// A buffer view's slot, whose desktop view `key` describes (buffer_view_key), made through a view record
// like every view: a console buffer descriptor is half a slot, and titles keep their own data in the other
// half, so the slot can't carry the view (see DESCRIPTOR_MARKER_BYTES). The marker keeps the view's plan
// (see BufferViewPlan) next to `marker_bits`.
static void finish_buffer_write(const DescriptorSlot& slot, const BufferViewPlan& plan, const u32 bits[4],
                                u32 marker_bits, ViewKey* key) {
    key->type_word = (u32)slot.type | buffer_marker_plan_bits(plan) | marker_bits | DESCRIPTOR_MARKER_RECORD |
                     (u32)D3D12_SRV_DIMENSION_BUFFER << DESCRIPTOR_MARKER_DIMENSION_SHIFT;
    memcpy(key->bits, bits, 4 * sizeof(u32));
    finish_record_write(slot, *key);
}

// Encodes eligible permanent raw and structured buffer views directly in the 16-byte console descriptor
// slot, bypassing ViewRecords entirely. Eagerly translates non-empty views so GPU_WRITE/reads_window routing
// happens at view-creation time (preventing read-only aliases from tiling writable pages first), and falls
// back to ViewRecords for private (growable) windows so replaced lazy windows retire cleanly instead of
// being escaped. When falling back due to a private window or failed translation, reports the result so the
// caller skips redundant gpu_translate().
static bool try_write_native_buffer(const DescriptorSlot& slot, u64 address, u64 first_element,
                                    u32 num_elements, u32 stride, bool raw, u32 kind, GpuAddress* out_private,
                                    bool* out_have_private, bool* out_translate_failed) {
    *out_have_private = false;
    *out_translate_failed = false;
    if (slot.type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        return false;
    if ((raw && stride != 0) || (!raw && !stride) || stride >= 0x4000u)
        return false;
    u32 eb = raw ? 4u : stride;
    u64 base = 0;
    if (address) {
        if (address > NATIVE_CBV_ADDRESS_MASK || first_element > (NATIVE_CBV_ADDRESS_MASK - address) / eb)
            return false;
        base = address + first_element * eb;
    }
    if ((base & ~NATIVE_CBV_ADDRESS_MASK) != 0 || (base & 3u) != 0)
        return false;
    u64 records = (!address || !num_elements) ? 0ull : (raw ? (u64)num_elements * 4ull : (u64)num_elements);
    if (records > 0xFFFFFFFFull)
        return false;
    u64 bytes = raw ? records : records * stride;
    const u64 raw_reach = 4ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    u64 translate_bytes = bytes > raw_reach ? raw_reach : bytes;
    GpuAccess access = kind == NATIVE_BUF_KIND_UAV ? GPU_WRITE : GPU_READ;
    bool reads_window = kind == NATIVE_BUF_KIND_SRV_WIN;
    GpuAddress translated = {};
    bool have_translated = false;
    bool pre_is_pt = false;
    u32 pre_gen = 0;
    if (base && translate_bytes) {
        if (slot.visible_cpu.ptr)
            pre_gen = gpu_window_generation();
        u64 sub_t0 = prof_enabled() ? prof_now_qpc() : 0;
        if (gpu_page_tables_classify_fast(base, translate_bytes, access, 0, &translated) ==
            GPU_PT_FAST_READY) {
            have_translated = true;
            pre_is_pt = true;
        } else {
            have_translated = gpu_translate(base, translate_bytes, access, &translated, &pre_is_pt, false,
                                            reads_window, false, nullptr, false, true); // a bounded view
        }
        if (sub_t0)
            prof_add_view_sub(1, prof_now_qpc() - sub_t0);
        if (!have_translated) {
            *out_translate_failed = true;
            return false;
        }
        if (!translated.permanent) {
            *out_private = translated;
            *out_have_private = true;
            return false;
        }
    }
    u32 encoded_stride = raw ? 0u : stride;
    u64 q0 = base | ((u64)encoded_stride << 48);
    u64 q1 = records | ((u64)native_buffer_make_tag(q0, (u32)records, kind) << 32);
    console_descriptor_write_native_buffer(slot, q0, q1, have_translated ? &translated : nullptr, pre_gen,
                                           pre_is_pt);
    return true;
}

// A shader resource view the title made of buffer memory at `address`.
static void write_title_buffer_srv(const DescriptorSlot& slot, u64 address,
                                   const D3D12_SHADER_RESOURCE_VIEW_DESC& d, bool reads_window = false) {
    bool raw = (d.Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0;
    u32 stride = d.Buffer.StructureByteStride;
    GpuAddress private_addr = {};
    bool have_private = false, translate_failed = false;
    if (try_write_native_buffer(slot, address, d.Buffer.FirstElement, d.Buffer.NumElements, stride, raw,
                                reads_window ? NATIVE_BUF_KIND_SRV_WIN : NATIVE_BUF_KIND_SRV, &private_addr,
                                &have_private, &translate_failed))
        return;
    BufferViewPlan plan = title_buffer_plan(SHADOW_VIEW_SRV, d.Format, stride, raw);
    BufferView v = {};
    if (plan.unreadable) {
        if (have_private && private_addr.buffer)
            private_addr.buffer->Release();
        v = unreadable_buffer_view(d.Format);
    } else if (have_private) {
        u32 eb = raw ? 4u : stride;
        u64 base = address + d.Buffer.FirstElement * eb;
        u64 bytes = (u64)d.Buffer.NumElements * eb;
        v = buffer_view_from_address(base, bytes, eb, d.Format, d.Buffer.NumElements, true, private_addr);
    } else if (translate_failed) {
        v.raw = raw || stride != 0;
    } else {
        v = buffer_view(address, d.Buffer.FirstElement, d.Buffer.NumElements, d.Format,
                        desktop_structure_stride(d.Format, stride, raw), raw, GPU_READ, reads_window, true);
    }
    ViewKey key;
    ID3D12Resource* desktop = buffer_view_key(v, plan.kind, &key);
    u32 bits[4];
    buffer_descriptor_bits(address, d.Buffer.FirstElement, d.Buffer.NumElements, d.Format, stride, raw,
                           desktop != nullptr, bits);
    u32 marker = buffer_marker_bits(stride, raw, d.Format == DXGI_FORMAT_R32G32B32_FLOAT ? d.Format : v.format,
                                    desktop != nullptr, plan.kind);
    finish_buffer_write(slot, plan, bits, marker, &key);
    if (v.buffer_leased && v.buffer)
        v.buffer->Release(); // the record holds its own reference (hold_payload)
    if (v.pt_pinned)
        gpu_page_tables_view_unpin(v.pt_base, v.pt_bytes); // the record holds its own pin (hold_payload)
}

// An unordered access view the title made of buffer memory at `address`, with its counter at
// `counter_address` (0: none), which gets no desktop counter (see write_buffer_view).
static void write_title_buffer_uav(const DescriptorSlot& slot, u64 address,
                                   const D3D12_UNORDERED_ACCESS_VIEW_DESC& d, u64 counter_address) {
    if (counter_address)
        LOG_W_ONCE("d3d12",
                   "buffer view counter at 0x%llx: desktop views get none (structured views are raw)",
                   counter_address);
    bool raw = (d.Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0;
    u32 stride = d.Buffer.StructureByteStride;
    GpuAddress private_addr = {};
    bool have_private = false, translate_failed = false;
    if (try_write_native_buffer(slot, address, d.Buffer.FirstElement, d.Buffer.NumElements, stride, raw,
                                NATIVE_BUF_KIND_UAV, &private_addr, &have_private, &translate_failed))
        return;
    BufferViewPlan plan = title_buffer_plan(SHADOW_VIEW_UAV, d.Format, stride, raw);
    BufferView v = {};
    if (have_private) {
        u32 eb = raw ? 4u : stride;
        u64 base = address + d.Buffer.FirstElement * eb;
        u64 bytes = (u64)d.Buffer.NumElements * eb;
        v = buffer_view_from_address(base, bytes, eb, d.Format, d.Buffer.NumElements, true, private_addr);
    } else if (translate_failed) {
        v.raw = raw || stride != 0;
    } else {
        v = buffer_view(address, d.Buffer.FirstElement, d.Buffer.NumElements, d.Format,
                        desktop_structure_stride(d.Format, stride, raw), raw, GPU_WRITE, false, true);
    }
    ViewKey key;
    ID3D12Resource* desktop = buffer_view_key(v, plan.kind, &key);
    u32 bits[4];
    buffer_descriptor_bits(address, d.Buffer.FirstElement, d.Buffer.NumElements, d.Format, stride, raw,
                           desktop != nullptr, bits);
    u32 marker = buffer_marker_bits(stride, raw, d.Format == DXGI_FORMAT_R32G32B32_FLOAT ? d.Format : v.format,
                                    desktop != nullptr, plan.kind);
    finish_buffer_write(slot, plan, bits, marker, &key);
    if (v.buffer_leased && v.buffer)
        v.buffer->Release(); // the record holds its own reference (hold_payload)
    if (v.pt_pinned)
        gpu_page_tables_view_unpin(v.pt_base, v.pt_bytes); // the record holds its own pin (hold_payload)
}

static bool is_buffer(void* resource) {
    return resource && ((ConsoleResource*)resource)->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
}

// Constant buffers become raw buffer views, unordered access views as every buffer view (see BufferViewPlan):
// translated shaders read them as such, which also spares them desktop's 256-byte alignment for constant
// buffer views. No buffer (address 0) reads as zeros.
void write_constant_buffer_view(u64 address, u64 size, D3D12_CPU_DESCRIPTOR_HANDLE dest,
                                D3D12_CPU_DESCRIPTOR_HANDLE read, bool pin_view, bool* out_is_pt) {
    if (out_is_pt)
        *out_is_pt = false;
    BufferView v = {};
    v.raw = true;
    bool is_pt = false;
    bool pt_pinned = false;
    u64 translate_bytes = 0;
    if (address && size >= 4 && size / 4 <= 0xFFFFFFFFu) {
        u64 rounded = (size / 4) * 4;
        const u64 raw_reach = 4ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
        translate_bytes = rounded > raw_reach ? raw_reach : rounded;
        GpuAddress a;
        u64 sub_t0 = prof_enabled() ? prof_now_qpc() : 0;
        bool ok = gpu_translate(address, translate_bytes, GPU_READ, &a, &is_pt, false, false, pin_view,
                                &pt_pinned, false, true); // a bounded view
        if (sub_t0)
            prof_add_view_sub(1, prof_now_qpc() - sub_t0);
        if (ok) {
            const u64 max_raw = 1ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
            if (fill_raw_buffer_view(address, a.offset, rounded, &v)) {
                u64 total_dwords = (a.offset + a.available) / 4;
                if (v.element_count > 0 && v.element_count <= max_raw && v.first_element <= total_dwords &&
                    (u64)v.element_count <= total_dwords - v.first_element) {
                    v.buffer = a.buffer;
                    v.permanent = a.permanent;
                    v.buffer_leased = !a.permanent && a.buffer != nullptr;
                }
            }
            if (!v.buffer && !a.permanent && a.buffer)
                a.buffer->Release();
        }
    }
    bool viewed = v.buffer != nullptr;
    if (!viewed && pt_pinned) {
        gpu_page_tables_view_unpin(address, translate_bytes);
        pt_pinned = false;
    }
    write_buffer_view(v, buffer_view_plan(SHADOW_VIEW_SRV, false, false).kind, dest, read, true);
    if (out_is_pt)
        *out_is_pt = viewed && is_pt;
}

bool raw_buffer_view_range(u64 address, u64 bytes, const GpuAddress& translated, u64* first_element,
                           u32* element_count, bool cbv) {
    BufferView v = {};
    v.raw = true;
    const u64 max_raw = 1ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    if (cbv) {
        if (!address || bytes < 4 || bytes / 4 > 0xFFFFFFFFu)
            return false;
        if (!fill_raw_buffer_view(address, translated.offset, (bytes / 4) * 4, &v))
            return false;
    } else {
        if (!address || !bytes)
            return false;
        if (!fill_raw_buffer_view(address, translated.offset, bytes, &v))
            return false;
    }
    u64 total_dwords = (translated.offset + translated.available) / 4;
    if (v.element_count > 0 && v.element_count <= max_raw && v.first_element <= total_dwords &&
        (u64)v.element_count <= total_dwords - v.first_element) {
        *first_element = v.first_element;
        *element_count = v.element_count;
        return true;
    }
    if (cbv)
        LOG_E_ONCE("d3d12", "constant buffer view of 0x%llx (%llu bytes) reaches past its memory: null view",
                   address, bytes);
    return false;
}

void write_raw_uav_descriptor(ID3D12Resource* buffer, u64 first_element, u32 element_count,
                              D3D12_CPU_DESCRIPTOR_HANDLE dest, D3D12_CPU_DESCRIPTOR_HANDLE read) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    d.Buffer.FirstElement = first_element;
    d.Buffer.NumElements = element_count;
    d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    gpu_device()->CreateUnorderedAccessView(buffer, nullptr, &d, dest);
    write_read_view(buffer, d, read);
}

bool write_constant_buffer_view_translated(u64 address, u64 size, const GpuAddress& translated,
                                           D3D12_CPU_DESCRIPTOR_HANDLE dest,
                                           D3D12_CPU_DESCRIPTOR_HANDLE read) {
    u64 first_el = 0;
    u32 num_el = 0;
    if (raw_buffer_view_range(address, size, translated, &first_el, &num_el, true)) {
        write_raw_uav_descriptor(translated.buffer, first_el, num_el, dest, read);
        return true;
    }
    BufferView v = {};
    v.raw = true;
    write_buffer_view(v, buffer_view_plan(SHADOW_VIEW_SRV, false, false).kind, dest, read, true);
    return false;
}

bool write_raw_buffer_view_translated(u64 address, u64 bytes, const GpuAddress& translated,
                                      D3D12_CPU_DESCRIPTOR_HANDLE dest, D3D12_CPU_DESCRIPTOR_HANDLE read) {
    u64 first_el = 0;
    u32 num_el = 0;
    if (raw_buffer_view_range(address, bytes, translated, &first_el, &num_el, false)) {
        write_raw_uav_descriptor(translated.buffer, first_el, num_el, dest, read);
        return true;
    }
    BufferView v = {};
    v.raw = true;
    write_buffer_view(v, SHADOW_VIEW_UAV, dest, read, true);
    return false;
}

bool write_raw_buffer_view(u64 address, u64 bytes, GpuAccess access, bool reads_window,
                           D3D12_CPU_DESCRIPTOR_HANDLE dest, D3D12_CPU_DESCRIPTOR_HANDLE read, bool pin_view,
                           bool* out_is_pt) {
    if (out_is_pt)
        *out_is_pt = false;
    BufferView v = {};
    v.raw = true;
    bool is_pt = false;
    bool pt_pinned = false;
    u64 translate_bytes = 0;
    if (address && bytes) {
        const u64 raw_reach = 4ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
        translate_bytes = bytes > raw_reach ? raw_reach : bytes;
        GpuAddress a;
        u64 sub_t0 = prof_enabled() ? prof_now_qpc() : 0;
        bool ok = gpu_translate(address, translate_bytes, access, &a, &is_pt, true, reads_window, pin_view,
                                &pt_pinned, false, true); // a bounded view
        if (sub_t0)
            prof_add_view_sub(1, prof_now_qpc() - sub_t0);
        if (ok) {
            const u64 max_raw = 1ull << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
            if (fill_raw_buffer_view(address, a.offset, bytes, &v)) {
                u64 total_dwords = (a.offset + a.available) / 4;
                if (v.element_count > 0 && v.element_count <= max_raw && v.first_element <= total_dwords &&
                    (u64)v.element_count <= total_dwords - v.first_element) {
                    v.buffer = a.buffer;
                    v.permanent = a.permanent;
                    v.buffer_leased = !a.permanent && a.buffer != nullptr;
                }
            }
            if (!v.buffer && !a.permanent && a.buffer)
                a.buffer->Release();
        }
    }
    bool viewed = v.buffer != nullptr;
    if (!viewed && pt_pinned) {
        gpu_page_tables_view_unpin(address, translate_bytes);
        pt_pinned = false;
    }
    write_buffer_view(v, SHADOW_VIEW_UAV, dest, read, true);
    if (out_is_pt)
        *out_is_pt = viewed && is_pt;
    return viewed;
}

void native_buffer_view_key(u64 q0, u64 q1, ViewKey* key, ID3D12Resource** leased_out, u64* pt_base_out,
                            u64* pt_bytes_out) {
    u64 base = q0 & NATIVE_CBV_ADDRESS_MASK;
    u32 stride = (u32)(q0 >> 48) & 0x3FFFu;
    u32 records = (u32)q1;
    u32 kind = native_buffer_kind(q0, q1);
    bool raw = stride == 0;
    u32 num_elems = raw ? (records / 4u) : records;
    bool is_uav = kind == NATIVE_BUF_KIND_UAV;
    if (is_uav)
        gpu_page_tables_tracked_writes(true);
    GpuAccess access = is_uav ? GPU_WRITE : GPU_READ;
    bool reads_window = kind == NATIVE_BUF_KIND_SRV_WIN;
    BufferViewPlan plan =
        title_buffer_plan(is_uav ? SHADOW_VIEW_UAV : SHADOW_VIEW_SRV, DXGI_FORMAT_UNKNOWN, stride, raw);
    BufferView v = buffer_view(base, 0, num_elems, DXGI_FORMAT_UNKNOWN, stride, raw, access, reads_window,
                               pt_base_out != nullptr && pt_bytes_out != nullptr);
    if (is_uav)
        gpu_page_tables_tracked_writes(false);
    ID3D12Resource* desktop = buffer_view_key(v, plan.kind, key);
    u32 bits[4];
    buffer_descriptor_bits(base, 0, num_elems, DXGI_FORMAT_UNKNOWN, stride, raw, desktop != nullptr, bits);
    key->type_word = (u32)D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | buffer_marker_plan_bits(plan) |
                     DESCRIPTOR_MARKER_RAW_VIEW | DESCRIPTOR_MARKER_RECORD |
                     ((u32)D3D12_SRV_DIMENSION_BUFFER << DESCRIPTOR_MARKER_DIMENSION_SHIFT);
    memcpy(key->bits, bits, 4 * sizeof(u32));
    *leased_out = (v.buffer_leased && v.buffer) ? v.buffer : nullptr;
    if (pt_base_out)
        *pt_base_out = v.pt_pinned ? v.pt_base : 0;
    if (pt_bytes_out)
        *pt_bytes_out = v.pt_pinned ? v.pt_bytes : 0;
}

// Titles copy descriptor memory to build tables, and a copy must keep the view as it was then, even
// once the source slot holds another view. So the console slot gets the view itself, in the console's
// format; mirroring a table makes desktop views of such descriptors (see console_descriptor_mirror).
void WINAPI device_create_constant_buffer_view(ConsoleDevice* self,
                                               const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc,
                                               D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    ViewProfScope prof_scope(false);
    DescriptorSlot slot;
    if (!console_descriptor_slots(dest.ptr, 1, &slot))
        return;
    u64 cbv_addr = desc ? desc->BufferLocation : 0;
    u64 cbv_size = desc ? desc->SizeInBytes : 0;
    u64 native_records = cbv_size ? (cbv_size + 15) / 16 : 1;
    u64 native_addr = cbv_addr ? cbv_addr : self->null_constant_buffer_address; // reads as zeros
    console_descriptor_write_cbv(slot, cbv_addr, cbv_size, native_addr, native_records);
}

// The console UAV description is the desktop one without its later union members, so it is shorter:
// copy only what the title passed.
#define CONSOLE_UAV_DESC_SIZE 40

static D3D12_UNORDERED_ACCESS_VIEW_DESC desktop_uav_desc(const void* console) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    memcpy(&d, console, CONSOLE_UAV_DESC_SIZE);
    return d;
}

// A buffer view without a description covers the whole buffer as raw 32-bit words.
static D3D12_SHADER_RESOURCE_VIEW_DESC whole_buffer_srv(const ConsoleResource* r) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Buffer.NumElements = (u32)(r->desc.Width / 4);
    d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    return d;
}

static D3D12_UNORDERED_ACCESS_VIEW_DESC whole_buffer_uav(const ConsoleResource* r) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    d.Buffer.NumElements = (u32)(r->desc.Width / 4);
    d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    return d;
}

// Failed views leave a null descriptor of the same kind rather than a stale one.
// The desktop texture a shader resource view of `r` reads, with the view's format made desktop's; or
// nullptr with `d` made a null view.
// Notes the most detailed mip a view of `r` reads (see ConsoleResource::view_first_mip). Views of 2D
// textures only (the common case).
static void note_view_mips(ConsoleResource* r, const D3D12_SHADER_RESOURCE_VIEW_DESC& d) {
    u32 mip = 0;
    if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D)
        mip = d.Texture2D.MostDetailedMip;
    else if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY)
        mip = d.Texture2DArray.MostDetailedMip;
    else if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURECUBEARRAY) // cube views too (srv_cube_as_array)
        mip = d.TextureCubeArray.MostDetailedMip;
    else
        return;
    // Views of one texture are made by one thread at a time in practice; a lost update only leaves a
    // larger mip without tiles until the next view.
    if (mip < r->view_first_mip) {
        bool viewed_before = r->view_first_mip != 0xFFFFFFFFu;
        r->view_first_mip = mip;
        if (viewed_before) // larger mips are loaded now: they get tiles and their contents
            texture_sync_mark_resource(r, TEX_MARK_MIPS, false);
    }
}

// Console shaders read cube and cube array views with the same cube instructions, so the translator
// declares every cube resource a TextureCubeArray: cube views become cube arrays of one cube. Applied
// where a description comes in, so null views written for it later have the array dimension too.
static void srv_cube_as_array(D3D12_SHADER_RESOURCE_VIEW_DESC* d) {
    if (d->ViewDimension != D3D12_SRV_DIMENSION_TEXTURECUBE)
        return;
    D3D12_TEXCUBE_SRV cube = d->TextureCube; // the union's fields differ from the third on
    d->ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
    d->TextureCubeArray.MostDetailedMip = cube.MostDetailedMip;
    d->TextureCubeArray.MipLevels = cube.MipLevels;
    d->TextureCubeArray.First2DArrayFace = 0;
    d->TextureCubeArray.NumCubes = 1;
    d->TextureCubeArray.ResourceMinLODClamp = cube.ResourceMinLODClamp;
}

// Desktop removes the device for a cube view its texture can't take: it must be a square 2D texture
// with the faces and mips the view names.
static bool cube_view_ok(const ConsoleResource* r, ID3D12Resource* desktop,
                         const D3D12_SHADER_RESOURCE_VIEW_DESC& d) {
    D3D12_RESOURCE_DESC t = desktop->GetDesc();
    const D3D12_TEXCUBE_ARRAY_SRV& v = d.TextureCubeArray;
    u64 faces = (u64)v.First2DArrayFace + 6ull * v.NumCubes;
    bool ok = t.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && t.SampleDesc.Count == 1 &&
              t.Width == t.Height && v.NumCubes != 0 && faces <= t.DepthOrArraySize &&
              v.MostDetailedMip < t.MipLevels &&
              (v.MipLevels == (UINT)-1 || (u64)v.MostDetailedMip + v.MipLevels <= t.MipLevels);
    if (!ok)
        LOG_W_ONCE("d3d12",
                   "cube view (faces %u + 6 x %u, mips %u + %u) of a texture of dimension %d, %llux%u, %u "
                   "slices, %u mips, %u samples (format %d): writing null views",
                   v.First2DArrayFace, v.NumCubes, v.MostDetailedMip, v.MipLevels, t.Dimension, t.Width,
                   t.Height, t.DepthOrArraySize, t.MipLevels, t.SampleDesc.Count, r->desc.Format);
    return ok;
}

static ID3D12Resource* texture_srv(ConsoleDevice* self, const ConsoleResource* r,
                                   D3D12_SHADER_RESOURCE_VIEW_DESC* d) {
    if (r && r->first_mip && d->ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D) {
        // The desktop texture starts at that console mip.
        d->Texture2D.MostDetailedMip -= r->first_mip;
        f32 clamp = d->Texture2D.ResourceMinLODClamp - (f32)r->first_mip;
        d->Texture2D.ResourceMinLODClamp = clamp > 0.0f ? clamp : 0.0f;
    }
    ID3D12Resource* desktop = texture_view_target(r);
    if (desktop && !texture_plane_ok(self->desktop, r, desktop, srv_plane(*d), d->Format))
        desktop = nullptr;
    if (desktop && d->ViewDimension == D3D12_SRV_DIMENSION_TEXTURECUBEARRAY && !cube_view_ok(r, desktop, *d))
        desktop = nullptr;
    if (!desktop || !texture_view_format(r, d->Format, true, &d->Format)) {
        *d = null_srv(d->ViewDimension);
        return nullptr;
    }
    return desktop;
}

void write_texture_srv(ConsoleDevice* self, ConsoleResource* resource,
                       const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, f32 min_lod,
                       D3D12_CPU_DESCRIPTOR_HANDLE dest, bool translated) {
    const ConsoleResource* r = console_resource_backing(resource);
    D3D12_SHADER_RESOURCE_VIEW_DESC d = desc ? *desc : whole_texture_srv(r->desc);
    if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D)
        d.Texture2D.ResourceMinLODClamp = min_lod;
    else if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY)
        d.Texture2DArray.ResourceMinLODClamp = min_lod;
    else if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE3D)
        d.Texture3D.ResourceMinLODClamp = min_lod;
    else if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURECUBE)
        d.TextureCube.ResourceMinLODClamp = min_lod;
    else if (d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURECUBEARRAY)
        d.TextureCubeArray.ResourceMinLODClamp = min_lod;
    bool cube = !translated && d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURECUBE;
    srv_cube_as_array(&d); // what cubes are checked as
    ID3D12Resource* desktop = texture_srv(self, r, &d);
    if (cube && desktop) {
        D3D12_TEXCUBE_ARRAY_SRV a = d.TextureCubeArray;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        d.TextureCube = {a.MostDetailedMip, a.MipLevels, a.ResourceMinLODClamp};
    } else if (cube) {
        d = null_srv(D3D12_SRV_DIMENSION_TEXTURECUBE);
    }
    self->desktop->CreateShaderResourceView(desktop, &d, dest);
}

// Texture views go through view records (see view_records.h). Console descriptors hold what they view by
// themselves: titles release a texture's resource object and keep using views of it (its memory is still
// theirs). The record keeps the texture, and with it the desktop texture, while slots or copies of them
// use it.

void WINAPI device_create_shader_resource_view(ConsoleDevice* self, void* resource,
                                               const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                                               D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    ViewProfScope prof_scope(false);
    DescriptorSlot slot;
    if (!console_descriptor_slots(dest.ptr, 1, &slot))
        return;
    if (is_buffer(resource)) {
        const ConsoleResource* r = (const ConsoleResource*)resource;
        bool reads_window = (r->desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
        write_title_buffer_srv(slot, r->gpu_address, desc ? *desc : whole_buffer_srv(r), reads_window);
        return;
    }
    ConsoleResource* r = (ConsoleResource*)resource;
    if (!r && !desc)
        return; // the console API requires one or the other
    if (!r && desc->ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
        // A null buffer view: zeros, through a view of the kind every buffer view is (see BufferViewPlan).
        write_title_buffer_srv(slot, 0, *desc);
        return;
    }
    if (r)
        r = console_resource_backing(r);
    D3D12_SHADER_RESOURCE_VIEW_DESC d = desc ? *desc : whole_texture_srv(r->desc);
    // A view without a texture is a null descriptor, zeros.
    u32 bits[8] = {};
    bool image = r != nullptr;
    if (image)
        shadow_texture_srv(r->desc, r->gpu_address, d, 0, bits);
    if (!r && d.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE) {
        // The structure's address, as the console's descriptor holds it: its low dword, then its high bits.
        // Programs take address >> 8 from it themselves (their lifted ray queries look the desktop structure
        // up by that, see gpu/rt_structures.h) and read the structure's memory from it.
        u64 at = d.RaytracingAccelerationStructure.Location;
        bits[0] = (u32)at;
        bits[1] = (u32)(at >> 32) & 0xFFFFu;
    }
    srv_cube_as_array(&d);
    ID3D12Resource* desktop = texture_srv(self, r, &d);
    ViewKey key;
    texture_view_key(slot, SHADOW_VIEW_SRV, d.ViewDimension, d.Format, r, desktop, bits, image, &key);
    view_key_srv(d, &key);
    finish_record_write(slot, key);
}

// Whether UAV view `d` names the stencil plane: plane 1, or a format reading stencil.
static bool uav_of_stencil(const D3D12_UNORDERED_ACCESS_VIEW_DESC& d) {
    return uav_plane(d) == 1 || d.Format == DXGI_FORMAT_X24_TYPELESS_G8_UINT ||
           d.Format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT || d.Format == CONSOLE_FORMAT_X16_TYPELESS_G8_UINT;
}

// The twin a UAV view `d` of depth texture `r` writes (see depth_twins.h), with the view's format made the
// twin's (and its plane the twin's one); nullptr (counted) where the texture has none or the twin can't take
// the view.
static ID3D12Resource* depth_twin_uav(ConsoleResource* r, D3D12_UNORDERED_ACCESS_VIEW_DESC* d) {
    ID3D12Resource* twin = console_depth_twin(r);
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    if (twin && r->stencil_twin && uav_of_stencil(*d)) {
        // The stencil plane's twin holds its 8-bit values.
        if (d->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D)
            d->Texture2D.PlaneSlice = 0;
        else if (d->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY)
            d->Texture2DArray.PlaneSlice = 0;
        d->Format = DXGI_FORMAT_R8_UINT;
        depth_twins_count(DEPTH_TWIN_VIEWS);
        return r->stencil_twin;
    }
    if (twin && uav_plane(*d) == 0) {
        format = depth_twin_view_format(twin->GetDesc().Format, d->Format);
        if (format == DXGI_FORMAT_UNKNOWN)
            LOG_W_ONCE("d3d12",
                       "UAV view of a depth texture (format %d) in format %d, which its twin can't take; writing "
                       "null views",
                       r->desc.Format, d->Format);
    }
    if (format == DXGI_FORMAT_UNKNOWN) {
        depth_twins_count(DEPTH_TWIN_VIEWS_NULL);
        return nullptr;
    }
    d->Format = format;
    depth_twins_count(DEPTH_TWIN_VIEWS);
    return twin;
}

// The desktop texture an unordered access view of `r` writes, with the view's format made desktop's; or
// nullptr with `d` made a null view.
static ID3D12Resource* texture_uav(ConsoleDevice* self, ConsoleResource* r,
                                   D3D12_UNORDERED_ACCESS_VIEW_DESC* d) {
    ID3D12Resource* desktop = texture_view_target(r);
    // Depth textures lose UAV access on desktop: their UAV views write their twins.
    bool twin = desktop && console_texture_loses_uav(r->desc);
    if (twin)
        desktop = depth_twin_uav(r, d);
    else if (desktop && (!(desktop->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
                         !texture_plane_ok(self->desktop, r, desktop, uav_plane(*d), d->Format)))
        desktop = nullptr;
    if (!desktop || (!twin && !texture_view_format(r, d->Format, false, &d->Format))) {
        *d = null_uav(d->ViewDimension);
        return nullptr;
    }
    if (!twin)
        d->Format = format_desktop_uav(d->Format); // sRGB textures with UAV access are typeless on desktop
    return desktop;
}

ID3D12Resource* write_texture_uav(ConsoleDevice* self, ConsoleResource* resource,
                                  const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                                  D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    ConsoleResource* r = console_resource_backing(resource);
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = desc ? *desc : whole_texture_uav(r->desc);
    ID3D12Resource* desktop = texture_uav(self, r, &d);
    self->desktop->CreateUnorderedAccessView(desktop, nullptr, &d, dest);
    return desktop;
}

void WINAPI device_create_unordered_access_view(ConsoleDevice* self, void* resource, void* counter,
                                                const void* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    PtTrackedWrites tracked_writes; // stores through the view note eager units (gpu/eager_units.h)
    ViewProfScope prof_scope(false);
    DescriptorSlot slot;
    if (!console_descriptor_slots(dest.ptr, 1, &slot))
        return;
    if (is_buffer(resource)) {
        const ConsoleResource* r = (const ConsoleResource*)resource;
        D3D12_UNORDERED_ACCESS_VIEW_DESC d = desc ? desktop_uav_desc(desc) : whole_buffer_uav(r);
        u64 counter_address =
            counter ? ((const ConsoleResource*)counter)->gpu_address + d.Buffer.CounterOffsetInBytes : 0;
        write_title_buffer_uav(slot, r->gpu_address, d, counter_address);
        return;
    }
    ConsoleResource* r = (ConsoleResource*)resource;
    if (!r && !desc)
        return;
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = desc ? desktop_uav_desc(desc) : whole_texture_uav(r->desc);
    if (!r && d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER) {
        write_title_buffer_uav(slot, 0, d, 0); // a null buffer view, raw or typed as the title made it
        return;
    }
    u32 bits[8] = {};
    bool image = r != nullptr;
    if (image)
        shadow_texture_uav(r->desc, r->gpu_address, d, bits);
    ID3D12Resource* desktop = texture_uav(self, r, &d);
    ViewKey key;
    texture_view_key(slot, SHADOW_VIEW_UAV, d.ViewDimension, d.Format, r, desktop, bits, image, &key);
    view_key_uav(d, &key);
    finish_record_write(slot, key);
}

void WINAPI device_create_render_target_view(ConsoleDevice* self, void* resource,
                                             const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                                             D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    ViewProfScope prof_scope(false);
    DescriptorSlot slot;
    if (!console_descriptor_slots(dest.ptr, 1, &slot))
        return;
    const ConsoleResource* r = (const ConsoleResource*)resource;
    if (!r && !desc)
        return;
    D3D12_RENDER_TARGET_VIEW_DESC d = desc ? *desc : whole_texture_rtv(r->desc);
    ID3D12Resource* desktop = texture_view_target(r);
    if (desktop && !texture_plane_ok(self->desktop, r, desktop, rtv_plane(d), d.Format))
        desktop = nullptr;
    if (!desktop || !texture_view_format(r, d.Format, false, &d.Format)) {
        desktop = nullptr;
        d = null_rtv(d.ViewDimension);
    }
    self->desktop->CreateRenderTargetView(desktop, &d, slot.cpu);
    finish_target_write(slot, d.Format, r, desktop);
}

void record_zero_target(ConsoleCommandList* list, const ConsoleResource* r, ID3D12Resource* desktop) {
    D3D12_RENDER_TARGET_VIEW_DESC d = whole_texture_rtv(r->desc);
    if (!texture_view_format(r, format_zero_rtv(r->desc.Format), false, &d.Format))
        return;
    // Clears read the view while they are recorded, so one slot serves them all.
    static SRWLOCK s_lock = SRWLOCK_INIT;
    static ID3D12DescriptorHeap* s_heap;
    AcquireSRWLockExclusive(&s_lock);
    D3D12_DESCRIPTOR_HEAP_DESC heap = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
    if (!s_heap && FAILED(gpu_device()->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&s_heap))))
        FATAL("cannot make the descriptor heap for clears of discarded render targets");
    D3D12_CPU_DESCRIPTOR_HANDLE view = s_heap->GetCPUDescriptorHandleForHeapStart();
    const FLOAT zero[4] = {};
    const ListState& s = list->state;
    if (s.predication)
        list->desktop->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    u32 mips = desktop->GetDesc().MipLevels;
    for (u32 mip = 0; mip < mips; mip++) {
        if (r->desc.SampleDesc.Count <= 1)
            d.Texture2D.MipSlice = mip; // the first member for every dimension with mips
        gpu_device()->CreateRenderTargetView(desktop, &d, view);
        list->desktop->ClearRenderTargetView(view, zero, 0, nullptr);
    }
    if (s.predication)
        list->desktop->SetPredication(s.predication, s.predication_offset, s.predication_op);
    ReleaseSRWLockExclusive(&s_lock);
}

void WINAPI device_create_depth_stencil_view(ConsoleDevice* self, void* resource,
                                             const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                                             D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    ViewProfScope prof_scope(false);
    DescriptorSlot slot;
    if (!console_descriptor_slots(dest.ptr, 1, &slot))
        return;
    const ConsoleResource* r = (const ConsoleResource*)resource;
    if (!r && !desc)
        return;
    D3D12_DEPTH_STENCIL_VIEW_DESC d = desc ? *desc : whole_texture_dsv(r->desc);
    ID3D12Resource* desktop = texture_view_target(r);
    if (!desktop || !texture_view_format(r, d.Format, false, &d.Format)) {
        desktop = nullptr;
        d = null_dsv(d.ViewDimension);
    }
    self->desktop->CreateDepthStencilView(desktop, &d, slot.cpu);
    finish_target_write(slot, d.Format, r, desktop);
}

void WINAPI device_create_sampler(ConsoleDevice* self, const D3D12_SAMPLER_DESC* desc,
                                  D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    ViewProfScope prof_scope(false);
    DescriptorSlot slot;
    if (!desc || !console_descriptor_slots(dest.ptr, 1, &slot))
        return;
    (void)self;
    // Made valid for desktop first (console_sanitize_sampler); the description shares its fields with the
    // newer one, which has flags too.
    D3D12_SAMPLER_DESC2 d2 = {};
    d2.Filter = desc->Filter;
    d2.AddressU = desc->AddressU;
    d2.AddressV = desc->AddressV;
    d2.AddressW = desc->AddressW;
    d2.MipLODBias = desc->MipLODBias;
    d2.MaxAnisotropy = desc->MaxAnisotropy;
    d2.ComparisonFunc = desc->ComparisonFunc;
    d2.MinLOD = desc->MinLOD;
    d2.MaxLOD = desc->MaxLOD;
    console_sanitize_sampler(&d2, gpu_aniso_point_mip());
    D3D12_SAMPLER_DESC d = *desc;
    d.Filter = d2.Filter;
    d.MipLODBias = d2.MipLODBias;
    d.MaxAnisotropy = d2.MaxAnisotropy;
    d.ComparisonFunc = d2.ComparisonFunc;
    d.MinLOD = d2.MinLOD;
    d.MaxLOD = d2.MaxLOD;
    // Samplers go through view records: a sampler slot is all marker, so copies can't carry the sampler.
    ViewKey key;
    memset(&key, 0, sizeof(key));
    key.type_word = (u32)slot.type | DESCRIPTOR_MARKER_RECORD;
    key.view = VIEW_KEY_SAMPLER;
    static_assert(sizeof(d) <= VIEW_KEY_DESC_BYTES, "view key holds the description");
    memcpy(key.desc, &d, sizeof(d));
    finish_record_write(slot, key);
}

// Copies `count` descriptors between two ranges, each inside one heap. Optional caller-cached heap hints
// (valid within a single CopyDescriptors call) skip repeated snapshot barriers and binary searches.
static void copy_range(ConsoleDevice* self, u64 dest, u64 src, u32 count, D3D12_DESCRIPTOR_HEAP_TYPE type,
                       ConsoleDescriptorHeap** dst_hint = nullptr,
                       ConsoleDescriptorHeap** src_hint = nullptr) {
    if (!console_descriptor_size(type))
        return;
    DescriptorSlot d, s;
    bool d_ok = dst_hint ? console_descriptor_slots_hint(dest, count, *dst_hint, &d)
                         : console_descriptor_slots(dest, count, &d);
    if (!d_ok)
        return;
    if (dst_hint)
        *dst_hint = d.heap;
    ConsoleDescriptorHeap* use_src_hint = (src_hint && *src_hint) ? *src_hint : d.heap;
    if (!console_descriptor_slots_hint(src, count, use_src_hint, &s))
        return;
    if (src_hint)
        *src_hint = s.heap;
    if (d.type != s.type) {
        LOG_E_ONCE("d3d12", "descriptor copy between heap types %d and %d", s.type, d.type);
        return;
    }
    if (count == 1 &&
        (d.type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || d.type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)) {
        console_descriptor_copy_single(d, s);
        return;
    }
    if (d.type == D3D12_DESCRIPTOR_HEAP_TYPE_RTV || d.type == D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
        self->desktop->CopyDescriptorsSimple(count, d.cpu, s.cpu, d.type);
    // The console slots and the records they name first: publishing writes the shadow records from them.
    console_descriptor_copy_bytes(d, s, count);
    console_descriptor_copy_records(d, s, count);
    console_descriptor_publish(d, count);
}

void WINAPI device_copy_descriptors_simple(ConsoleDevice* self, UINT count, D3D12_CPU_DESCRIPTOR_HANDLE dest,
                                           D3D12_CPU_DESCRIPTOR_HANDLE src, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    ViewProfScope prof_scope(true);
    if (count)
        copy_range(self, dest.ptr, src.ptr, count, type);
}

// Walks the destination and source range lists in step, copying the overlap of the current pair.
// A missing size array means ranges of one descriptor each.
void WINAPI device_copy_descriptors(ConsoleDevice* self, UINT dest_range_count,
                                    const D3D12_CPU_DESCRIPTOR_HANDLE* dest_starts, const UINT* dest_sizes,
                                    UINT src_range_count, const D3D12_CPU_DESCRIPTOR_HANDLE* src_starts,
                                    const UINT* src_sizes, D3D12_DESCRIPTOR_HEAP_TYPE type) {
    ViewProfScope prof_scope(true);
    u32 console_stride = console_descriptor_size(type);
    if (!console_stride)
        return;
    ConsoleDescriptorHeap* dst_hint = nullptr;
    ConsoleDescriptorHeap* src_hint = nullptr;
    u32 di = 0, si = 0, d_done = 0, s_done = 0;
    while (di < dest_range_count && si < src_range_count) {
        u32 d_size = dest_sizes ? dest_sizes[di] : 1;
        u32 s_size = src_sizes ? src_sizes[si] : 1;
        if (d_done == d_size) {
            di++, d_done = 0;
            continue;
        }
        if (s_done == s_size) {
            si++, s_done = 0;
            continue;
        }
        u32 n = d_size - d_done < s_size - s_done ? d_size - d_done : s_size - s_done;
        copy_range(self, dest_starts[di].ptr + (u64)d_done * console_stride,
                   src_starts[si].ptr + (u64)s_done * console_stride, n, type, &dst_hint, &src_hint);
        d_done += n;
        s_done += n;
    }
}

// --- views of memory without a resource object -------------------------------------------------------

// Console view descriptions that also carry the memory's GPU address.
struct ConsoleSrvDescX {
    D3D12_SHADER_RESOURCE_VIEW_DESC view;
    u64 location;
    u32 image_format; // Xbox One: a data format, the fields after it one further on
    u32 memory_type;  // Xbox One: a number format
    f32 warn_lod;
    s32 perf_modulation;
};
static_assert(offsetof(ConsoleSrvDescX, location) == 40, "console SRV description layout");

struct ConsoleUavDescX {
    u8 view[CONSOLE_UAV_DESC_SIZE];
    u64 location;
    u64 counter_location;
    u32 memory_type;
};

// The hardware image format the title names, as image descriptors hold it; 0 for none.
static u32 named_image_format(const ConsoleSrvDescX& d) {
    return console_tile_modes() ? d.image_format | d.memory_type << 6 : d.image_format;
}

static void unsupported_placed_texture_view(const char* kind) {
    static volatile long once = 0;
    if (log_once_flag(&once))
        LOG_W("d3d12",
              "%s views of placed textures without a resource are not supported yet; writing null views",
              kind);
}

u64 console_view_location_x(const void* desc, bool unordered_access) {
    return unordered_access ? ((const ConsoleUavDescX*)desc)->location
                            : ((const ConsoleSrvDescX*)desc)->location;
}

void WINAPI device_create_placed_raw_srv_x(ConsoleDevice* self, const D3D12_RESOURCE_DESC* resource_desc,
                                           const ConsoleSrvDescX* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    ViewProfScope prof_scope(false);
    DescriptorSlot slot;
    if (!resource_desc || !desc || !console_descriptor_slots(dest.ptr, 1, &slot))
        return;
    if (resource_desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER &&
        desc->view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
        bool reads_window = (resource_desc->Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
        write_title_buffer_srv(slot, desc->location, desc->view, reads_window);
        return;
    }
    D3D12_SHADER_RESOURCE_VIEW_DESC d = desc->view;
    srv_cube_as_array(&d);
    ID3D12Resource* desktop = nullptr;
    ConsoleResource* texture = nullptr;
    u32 bits[8] = {};
    bool image = false;
    if (resource_desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        if (desc->image_format)
            LOG_W_ONCE("d3d12",
                       "views of placed textures with a hardware format (%u) read the texture's own format",
                       desc->image_format);
        // The console descriptor is the title's description as it is, the hardware format it names too.
        D3D12_RESOURCE_DESC1 console = console_desc1_from_desc(*resource_desc);
        shadow_texture_srv(console, desc->location, desc->view, named_image_format(*desc), bits);
        image = true;
        u64 placed_t0 = prof_enabled() ? prof_now_qpc() : 0;
        // Its desktop texture holds the mips the view reads (titles stream textures in by mip).
        u32 first_mip = d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D ? d.Texture2D.MostDetailedMip : 0;
        DXGI_FORMAT view_format = d.Format != DXGI_FORMAT_UNKNOWN ? d.Format : console.Format;
        texture = console_placed_texture(desc->location, console, first_mip, view_format);
        if (texture && texture_sync_traced(texture->desc))
            LOG_I("d3d12",
                  "texture trace: %p view at 0x%llx: dimension %d, format %d, most detailed mip %u, mips %u, "
                  "min LOD %.2f, mapping 0x%x",
                  (void*)texture, desc->location, d.ViewDimension, d.Format, d.Texture2D.MostDetailedMip,
                  d.Texture2D.MipLevels, d.Texture2D.ResourceMinLODClamp, d.Shader4ComponentMapping);
        if (texture) {
            if (texture->placed_view)
                note_view_mips(texture, d);
            else // the title's own texture there: read in the view's format (a render target's may differ)
                d.Format = view_format;
            desktop = texture_srv(self, texture, &d);
        } else {
            d = null_srv(d.ViewDimension);
        }
        if (placed_t0)
            prof_add_view_sub(0, prof_now_qpc() - placed_t0);
    } else {
        d = null_srv(d.ViewDimension);
    }
    ViewKey key;
    texture_view_key(slot, SHADOW_VIEW_SRV, d.ViewDimension, d.Format, texture, desktop, bits, image, &key);
    view_key_srv(d, &key);
    finish_record_write(slot, key); // the record keeps the texture now
    if (texture)
        console_release(texture);
}

void WINAPI device_create_placed_raw_uav_x(ConsoleDevice* self, const D3D12_RESOURCE_DESC* resource_desc,
                                           const ConsoleUavDescX* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    PtTrackedWrites tracked_writes; // stores through the view note eager units (gpu/eager_units.h)
    ViewProfScope prof_scope(false);
    DescriptorSlot slot;
    if (!resource_desc || !desc || !console_descriptor_slots(dest.ptr, 1, &slot))
        return;
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = desktop_uav_desc(desc->view);
    if (resource_desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER &&
        d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER) {
        u64 counter = desc->counter_location ? desc->counter_location + d.Buffer.CounterOffsetInBytes : 0;
        write_title_buffer_uav(slot, desc->location, d, counter);
        return;
    }
    u32 bits[8] = {};
    bool image = resource_desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
    if (image) {
        // No desktop view yet, but programs reading the descriptor's bits see the title's texture.
        unsupported_placed_texture_view("unordered access");
        shadow_texture_uav(console_desc1_from_desc(*resource_desc), desc->location, d, bits);
    }
    d = null_uav(d.ViewDimension);
    ViewKey key;
    texture_view_key(slot, SHADOW_VIEW_UAV, d.ViewDimension, d.Format, nullptr, nullptr, bits, image, &key);
    view_key_uav(d, &key);
    finish_record_write(slot, key);
}

// --- console sampler descriptions --------------------------------------------------------------------

// The console sampler description sets each filter stage separately, as the hardware does.
struct ConsoleSamplerDescX {
    u32 flags;
    u32 filter_mag; // CONSOLE_XY_FILTER_*
    u32 filter_min;
    u32 filter_mip; // CONSOLE_MIP_FILTER_*
    u32 filter_z;
    u32 filter_mode; // CONSOLE_FILTER_MODE_*
    D3D12_TEXTURE_ADDRESS_MODE address_u;
    D3D12_TEXTURE_ADDRESS_MODE address_v;
    D3D12_TEXTURE_ADDRESS_MODE address_w;
    f32 min_lod;
    f32 max_lod;
    f32 mip_lod_bias;
    f32 mip_lod_bias_secondary;
    u32 max_anisotropy;
    f32 anisotropy_bias;
    u32 anisotropy_threshold;
    D3D12_COMPARISON_FUNC comparison_func;
    f32 border_color[4];
    u32 performance_mip;
    u32 performance_z;
    u32 min_mip_slope_u;
    u32 min_mip_offset_u;
    u32 min_mip_slope_v_or_w;
    u32 min_mip_offset_v_or_w;
};
static_assert(sizeof(ConsoleSamplerDescX) == 108, "console sampler description layout");

#define CONSOLE_SAMPLER_FLAG_UNNORMALIZED_COORDINATES 0x1
#define CONSOLE_XY_FILTER_BILINEAR                    1
#define CONSOLE_XY_FILTER_ANISO_POINT                 2
#define CONSOLE_XY_FILTER_ANISO_BILINEAR              3
#define CONSOLE_MIP_FILTER_NONE                       0
#define CONSOLE_MIP_FILTER_LINEAR                     2
#define CONSOLE_FILTER_MODE_MIN                       1
#define CONSOLE_FILTER_MODE_MAX                       2

static D3D12_SAMPLER_DESC2 desktop_sampler_desc(const ConsoleSamplerDescX& c) {
    D3D12_SAMPLER_DESC2 d = {};
    bool aniso =
        c.filter_min >= CONSOLE_XY_FILTER_ANISO_POINT || c.filter_mag >= CONSOLE_XY_FILTER_ANISO_POINT;
    bool min_linear =
        c.filter_min == CONSOLE_XY_FILTER_BILINEAR || c.filter_min == CONSOLE_XY_FILTER_ANISO_BILINEAR;
    bool mag_linear =
        c.filter_mag == CONSOLE_XY_FILTER_BILINEAR || c.filter_mag == CONSOLE_XY_FILTER_ANISO_BILINEAR;
    bool mip_linear = c.filter_mip == CONSOLE_MIP_FILTER_LINEAR;
    D3D12_FILTER_REDUCTION_TYPE reduction = D3D12_FILTER_REDUCTION_TYPE_STANDARD;
    if (c.filter_mode == CONSOLE_FILTER_MODE_MIN)
        reduction = D3D12_FILTER_REDUCTION_TYPE_MINIMUM;
    else if (c.filter_mode == CONSOLE_FILTER_MODE_MAX)
        reduction = D3D12_FILTER_REDUCTION_TYPE_MAXIMUM;
    else if (c.comparison_func > D3D12_COMPARISON_FUNC_NEVER)
        reduction = D3D12_FILTER_REDUCTION_TYPE_COMPARISON;
    if (aniso)
        d.Filter = mip_linear ? D3D12_ENCODE_ANISOTROPIC_FILTER(reduction)
                              : D3D12_ENCODE_MIN_MAG_ANISOTROPIC_MIP_POINT_FILTER(reduction);
    else
        d.Filter = D3D12_ENCODE_BASIC_FILTER(min_linear ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                             mag_linear ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                             mip_linear ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                             reduction);
    d.AddressU = c.address_u;
    d.AddressV = c.address_v;
    d.AddressW = c.address_w;
    d.MipLODBias = c.mip_lod_bias;
    d.MaxAnisotropy = c.max_anisotropy ? (c.max_anisotropy > 16 ? 16 : c.max_anisotropy) : 1;
    d.ComparisonFunc = c.comparison_func ? c.comparison_func : D3D12_COMPARISON_FUNC_NEVER;
    for (u32 i = 0; i < 4; i++)
        d.FloatBorderColor[i] = c.border_color[i];
    d.MinLOD = c.min_lod;
    d.MaxLOD =
        c.filter_mip == CONSOLE_MIP_FILTER_NONE ? c.min_lod : c.max_lod; // no mipmapping: stay at MinLOD
    if (c.flags & CONSOLE_SAMPLER_FLAG_UNNORMALIZED_COORDINATES)
        d.Flags = D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES;
    return d;
}

void WINAPI device_create_sampler_x(ConsoleDevice* self, const ConsoleSamplerDescX* desc,
                                    D3D12_CPU_DESCRIPTOR_HANDLE dest) {
    ViewProfScope prof_scope(false);
    DescriptorSlot slot;
    if (!desc || !console_descriptor_slots(dest.ptr, 1, &slot))
        return;
    (void)self;
    D3D12_SAMPLER_DESC2 d = desktop_sampler_desc(*desc);
    console_sanitize_sampler(&d, gpu_aniso_point_mip());
    ViewKey key;
    memset(&key, 0, sizeof(key));
    key.type_word = (u32)slot.type | DESCRIPTOR_MARKER_RECORD;
    key.view = VIEW_KEY_SAMPLER2;
    static_assert(sizeof(d) <= VIEW_KEY_DESC_BYTES, "view key holds the description");
    memcpy(key.desc, &d, sizeof(d));
    finish_record_write(slot, key);
}
