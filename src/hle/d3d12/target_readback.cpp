#include "hle/d3d12/target_readback.h"

#include <stdlib.h>

#include "common/log.h"
#include "gpu/console_layout.h"
#include "gpu/formats.h"
#include "gpu/gpu.h"
#include "gpu/page_tables.h"
#include "gpu/gpu_window.h"
#include "gpu/texture_untile.h"
#include "hle/d3d12/command_list.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/target_tiles.h"

// Textures registered at once: titles map few GPU-written textures (readback of small results).
#define READBACK_SLOTS 256

struct TargetReadback {
    u32 slot;
    RetileFormat format;
    u64 extent_end; // bytes from the texture's start in title memory that mip 0 of slice 0 reaches
    ConsoleSubresourceAddressing a;
};

static struct {
    SRWLOCK lock;
    bool init_tried;
    ID3D12DescriptorHeap* heap; // shader visible, READBACK_SLOTS views
    u32 descriptor_size;
    u32 handed_out; // slots never used yet start here
    // Slots of registrations that ended, each free once its point is reached.
    u32 freed[READBACK_SLOTS];
    GpuRetirePoint freed_after[READBACK_SLOTS];
    u32 freed_count;
} g_rb = {SRWLOCK_INIT};

// Under the lock.
static bool heap_ready() {
    if (g_rb.init_tried)
        return g_rb.heap != nullptr;
    g_rb.init_tried = true;
    ID3D12Device13* device = gpu_device();
    D3D12_DESCRIPTOR_HEAP_DESC h = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, READBACK_SLOTS,
                                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    if (!device || FAILED(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&g_rb.heap)))) {
        LOG_E("d3d12", "cannot make the descriptor heap of texture write-backs; CPU reads of GPU-written "
                       "textures see title memory as it was");
        g_rb.heap = nullptr;
        return false;
    }
    g_rb.descriptor_size = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    return true;
}

// A slot no queue can still read through, or ~0u. Under the lock.
static u32 take_slot() {
    for (u32 i = 0; i < g_rb.freed_count; i++) {
        if (!gpu_retire_point_reached(g_rb.freed_after[i]))
            continue;
        u32 slot = g_rb.freed[i];
        g_rb.freed_count--;
        g_rb.freed[i] = g_rb.freed[g_rb.freed_count];
        g_rb.freed_after[i] = g_rb.freed_after[g_rb.freed_count];
        return slot;
    }
    return g_rb.handed_out < READBACK_SLOTS ? g_rb.handed_out++ : ~0u;
}

// The view format a write-back reads a texture through and how it encodes the texels back into the
// format's bits, or UNKNOWN. Formats whose channels are in memory order and encode exactly: 32-bit
// channels move their bits, normalized and 16-bit float channels round-trip their values.
static DXGI_FORMAT readback_format(DXGI_FORMAT console, RetileFormat* out) {
    DXGI_FORMAT f = format_desktop_shader_read(console);
    RetileKind kind = RETILE_BITS;
    bool float_view = false;
    u8 channels = 0, bits = 0;
    switch (f) {
    case DXGI_FORMAT_R32_UINT: channels = 1, bits = 32; break;
    case DXGI_FORMAT_R32G32_UINT: channels = 2, bits = 32; break;
    case DXGI_FORMAT_R32G32B32A32_UINT: channels = 4, bits = 32; break;
    case DXGI_FORMAT_R32_FLOAT: channels = 1, bits = 32, float_view = true; break;
    case DXGI_FORMAT_R32G32_FLOAT: channels = 2, bits = 32, float_view = true; break;
    case DXGI_FORMAT_R32G32B32A32_FLOAT: channels = 4, bits = 32, float_view = true; break;
    case DXGI_FORMAT_R16_UINT: channels = 1, bits = 16; break;
    case DXGI_FORMAT_R16G16_UINT: channels = 2, bits = 16; break;
    case DXGI_FORMAT_R16G16B16A16_UINT: channels = 4, bits = 16; break;
    case DXGI_FORMAT_R8_UINT: channels = 1, bits = 8; break;
    case DXGI_FORMAT_R8G8_UINT: channels = 2, bits = 8; break;
    case DXGI_FORMAT_R8G8B8A8_UINT: channels = 4, bits = 8; break;
    case DXGI_FORMAT_R16_FLOAT: channels = 1, bits = 16, kind = RETILE_FLOAT16; break;
    case DXGI_FORMAT_R16G16_FLOAT: channels = 2, bits = 16, kind = RETILE_FLOAT16; break;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: channels = 4, bits = 16, kind = RETILE_FLOAT16; break;
    case DXGI_FORMAT_R16_UNORM: channels = 1, bits = 16, kind = RETILE_UNORM; break;
    case DXGI_FORMAT_R16G16_UNORM: channels = 2, bits = 16, kind = RETILE_UNORM; break;
    case DXGI_FORMAT_R16G16B16A16_UNORM: channels = 4, bits = 16, kind = RETILE_UNORM; break;
    case DXGI_FORMAT_R8_UNORM: channels = 1, bits = 8, kind = RETILE_UNORM; break;
    case DXGI_FORMAT_R8G8_UNORM: channels = 2, bits = 8, kind = RETILE_UNORM; break;
    case DXGI_FORMAT_R8G8B8A8_UNORM: channels = 4, bits = 8, kind = RETILE_UNORM; break;
    case DXGI_FORMAT_R16_SNORM: channels = 1, bits = 16, kind = RETILE_SNORM; break;
    case DXGI_FORMAT_R16G16_SNORM: channels = 2, bits = 16, kind = RETILE_SNORM; break;
    case DXGI_FORMAT_R16G16B16A16_SNORM: channels = 4, bits = 16, kind = RETILE_SNORM; break;
    case DXGI_FORMAT_R8_SNORM: channels = 1, bits = 8, kind = RETILE_SNORM; break;
    case DXGI_FORMAT_R8G8_SNORM: channels = 2, bits = 8, kind = RETILE_SNORM; break;
    case DXGI_FORMAT_R8G8B8A8_SNORM: channels = 4, bits = 8, kind = RETILE_SNORM; break;
    default: return DXGI_FORMAT_UNKNOWN;
    }
    out->float_view = float_view || kind != RETILE_BITS;
    out->kind = kind;
    out->channels = channels;
    out->channel_bits = bits;
    return f;
}


void target_readback_register(ConsoleResource* r) {
    if (r->readback || !r->texture || r->desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
        r->desc.SampleDesc.Count != 1)
        return;
    RetileFormat format = {};
    DXGI_FORMAT view = readback_format(r->desc.Format, &format);
    if (view == DXGI_FORMAT_UNKNOWN) {
        LOG_W_ONCE("d3d12",
                   "the CPU reads a GPU-written texture (%llux%u, format %u, at 0x%llx), which write-backs "
                   "don't carry: it reads title memory as it was",
                   (unsigned long long)r->desc.Width, r->desc.Height, (u32)r->desc.Format,
                   (unsigned long long)r->gpu_address);
        return;
    }
    ConsoleTextureDesc t = {};
    t.dimension = r->desc.Dimension;
    t.width = r->desc.Width;
    t.height = r->desc.Height;
    t.depth_or_array_size = r->desc.DepthOrArraySize;
    t.mip_levels = r->desc.MipLevels;
    t.format = r->desc.Format;
    t.sample_count = r->desc.SampleDesc.Count;
    t.layout = r->desc.Layout;
    t.flags = r->desc.Flags;
    ConsoleTextureLayout layout;
    TargetReadback* rb = (TargetReadback*)calloc(1, sizeof(TargetReadback));
    // Desktop mip 0 is the console's first_mip (textures may leave leading mips out).
    if (!rb || !console_texture_layout(t, &layout) ||
        !console_subresource_addressing(t, layout, 0, r->first_mip, 0, &rb->a, true) ||
        rb->a.bytes_per_element != (u32)format.channels * format.channel_bits / 8) {
        LOG_W_ONCE("d3d12", "a GPU-written texture the CPU reads has a layout write-backs can't address");
        free(rb);
        return;
    }
    u64 start = 0;
    console_subresource_extent(rb->a, &start, &rb->extent_end);
    rb->format = format;
    AcquireSRWLockExclusive(&g_rb.lock);
    u32 slot = heap_ready() && !r->readback ? take_slot() : ~0u;
    if (slot != ~0u) {
        target_tiles_touch_read(r);
        D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
        v.Format = view;
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Texture2DArray.MipLevels = 1;
        v.Texture2DArray.ArraySize = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = g_rb.heap->GetCPUDescriptorHandleForHeapStart();
        cpu.ptr += (u64)slot * g_rb.descriptor_size;
        gpu_device()->CreateShaderResourceView(r->texture, &v, cpu);
        rb->slot = slot;
        InterlockedExchangePointer((void* volatile*)&r->readback, rb); // published filled in
    }
    ReleaseSRWLockExclusive(&g_rb.lock);
    if (slot == ~0u) {
        if (!r->readback)
            LOG_W_ONCE("d3d12", "more than %u GPU-written textures the CPU reads: the rest read title memory "
                                "as it was", READBACK_SLOTS);
        free(rb);
        return;
    }
    LOG_I("d3d12", "the CPU reads a GPU-written texture (%llux%u, format %u, at 0x%llx): passes writing it "
                   "write it back to title memory",
          (unsigned long long)r->desc.Width, r->desc.Height, (u32)r->desc.Format,
          (unsigned long long)r->gpu_address);
}

void target_readback_forget(ConsoleResource* r) {
    TargetReadback* rb = (TargetReadback*)InterlockedExchangePointer((void* volatile*)&r->readback, nullptr);
    if (!rb)
        return;
    AcquireSRWLockExclusive(&g_rb.lock);
    // Lists recorded with its view may still run: the slot waits for every queue to finish them.
    g_rb.freed[g_rb.freed_count] = rb->slot;
    gpu_retire_point(&g_rb.freed_after[g_rb.freed_count]);
    g_rb.freed_count++;
    ReleaseSRWLockExclusive(&g_rb.lock);
    free(rb);
}

static bool shader_readable(D3D12_BARRIER_LAYOUT l) {
    switch (l) {
    case D3D12_BARRIER_LAYOUT_COMMON:
    case D3D12_BARRIER_LAYOUT_GENERIC_READ:
    case D3D12_BARRIER_LAYOUT_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE:
        return true;
    default:
        return false;
    }
}

static void texture_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* texture, D3D12_BARRIER_SYNC sync_before,
                            D3D12_BARRIER_ACCESS access_before, D3D12_BARRIER_LAYOUT layout_before,
                            D3D12_BARRIER_SYNC sync_after, D3D12_BARRIER_ACCESS access_after,
                            D3D12_BARRIER_LAYOUT layout_after) {
    D3D12_TEXTURE_BARRIER b = {};
    b.SyncBefore = sync_before;
    b.SyncAfter = sync_after;
    b.AccessBefore = access_before;
    b.AccessAfter = access_after;
    b.LayoutBefore = layout_before;
    b.LayoutAfter = layout_after;
    b.pResource = texture;
    b.Subresources = {0, 1, 0, 1, 0, 1}; // mip 0, slice 0, plane 0
    D3D12_BARRIER_GROUP g = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    g.pTextureBarriers = &b;
    list->Barrier(1, &g);
}

bool target_readback_record(ConsoleCommandList* list, const ConsoleResource* r, ID3D12Resource* texture,
                            D3D12_BARRIER_LAYOUT layout) {
    const TargetReadback* rb = r->readback;
    if (!rb || !list || !list->desktop || !texture || layout == D3D12_BARRIER_LAYOUT_UNDEFINED ||
        layout == D3D12_BARRIER_LAYOUT_RENDER_TARGET || layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE)
        return false;
    GpuAddress to;
    // Retile destination VA baked into the recording list: allocator owns any page-table pin,
    // windows keep escaped disposition. The pass's writes are noted for eager units below.
    bool translated;
    {
        PtTrackedWrites tracked_writes;
        translated = list_translate_gpu(list, r->gpu_address, rb->extent_end, GPU_WRITE, &to, true, false);
    }
    if (!translated) {
        LOG_W_ONCE("d3d12", "a texture write-back's title memory (0x%llx+0x%llx) isn't GPU memory",
                   (unsigned long long)r->gpu_address, (unsigned long long)rb->extent_end);
        return false;
    }
    ID3D12GraphicsCommandList7* desktop = list->desktop;
    D3D12_GPU_DESCRIPTOR_HANDLE view = g_rb.heap->GetGPUDescriptorHandleForHeapStart();
    view.ptr += (u64)rb->slot * g_rb.descriptor_size;
    // Into a layout shaders read (unless the texture is in one), the pass, and back: after the title's
    // barrier, so whatever wrote the texture is done, and before whatever the title records next.
    D3D12_BARRIER_LAYOUT read_layout = shader_readable(layout) ? layout : D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    texture_barrier(desktop, texture, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON, layout,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, read_layout);
    ID3D12DescriptorHeap* heaps[1] = {g_rb.heap};
    desktop->SetDescriptorHeaps(1, heaps);
    if (!gpu_retile(desktop, view, rb->format, rb->a, to.desktop_address))
        LOG_W_ONCE("d3d12", "a texture write-back couldn't be recorded (the retiling pipeline is missing)");
    texture_barrier(desktop, texture, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, read_layout, D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_COMMON, layout);
    // Title work after it that reads the memory (or writes it) comes after the pass's stores.
    D3D12_GLOBAL_BARRIER g = {D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_ALL,
                              D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COMMON};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_GLOBAL, 1};
    group.pGlobalBarriers = &g;
    desktop->Barrier(1, &group);
    list_note_written_at(list, r->gpu_address, rb->extent_end);
    if (!to.permanent && to.buffer)
        to.buffer->Release(); // lease consumed; the escaped baseline keeps the window mapped
    return true; // (the heaps were set either way)
}
