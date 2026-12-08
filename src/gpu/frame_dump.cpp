#include "gpu/frame_dump.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/str.h"
#include "gpu/gpu.h"
#include "platform/window.h"
#include "shaders/frame_dump_stats_cs.h"
#include "shaders/frame_dump_stats_int_cs.h"
#include "shaders/frame_dump_stats_volume_cs.h"
#include "shaders/frame_dump_thumb_cs.h"
#include "shaders/frame_dump_thumb_int_cs.h"
#include "shaders/frame_dump_thumb_volume_cs.h"

// Snapshots one dump holds, and the bytes of their thumbnails (four floats a texel).
#define MAX_ENTRIES  2048
#define THUMB_BYTES  (320ull << 20) // about 1000 snapshots of 16:9 targets
#define STATS_BYTES  64u // 4 channels of {min key, max key, NaN count, infinity count}
#define DUMP_KEY     VK_F9
// The writer waits this long at most for the GPU to run the recorded snapshots.
#define WRITE_WAIT_MS 20000

// Root parameters (shaders/frame_dump.hlsl).
enum { ROOT_PARAMS, ROOT_SOURCE, ROOT_DUMP };

enum DumpState : long { DUMP_IDLE, DUMP_ARMED, DUMP_WRITING };

struct ThumbParams {
    u32 width;
    u32 height;
    u32 thumb_width;
    u32 thumb_height;
    u32 thumb_offset;
    u32 stats_offset;
    u32 is_signed;
    u32 slice_width;
    u32 slice_height;
    u32 depth;
};

enum { VARIANT_FLOAT, VARIANT_INTEGER, VARIANT_VOLUME, VARIANT_COUNT };

struct Entry {
    volatile long ready; // the fields below are filled
    bool recorded;       // GPU work was recorded (else `skipped` says why)
    const char* skipped;
    u64 qpc;
    FrameDumpSource source;
    char label[48];
    DXGI_FORMAT view_format;
    u32 width;
    u32 height;
    u32 slices;
    u32 mips;
    u32 samples;
    u32 thumb_width;
    u32 thumb_height;
    u64 thumb_offset; // bytes into the thumbnail area
    u64 reads[FRAME_DUMP_MAX_READS];
    char read_kinds[FRAME_DUMP_MAX_READS];
};

static struct {
    bool enabled;
    wchar_t directory[MAX_PATH];
    bool init_tried;
    bool ready;
    ID3D12Device* device;
    ID3D12RootSignature* signature;
    ID3D12PipelineState* thumb[VARIANT_COUNT];
    ID3D12PipelineState* stats[VARIANT_COUNT];
    ID3D12DescriptorHeap* heap;
    u32 descriptor_size;
    // The dump buffer: statistics (MAX_ENTRIES * STATS_BYTES), then thumbnails. System memory the CPU reads
    // once the GPU is done.
    ID3D12Resource* buffer;
    u8* buffer_cpu;
    // A dword per entry, written after its snapshot ran (the generation of the dump).
    ID3D12Resource* done;
    volatile u32* done_cpu;
    volatile long state;
    u32 generation;
    volatile long count;          // entries handed out
    volatile long long thumb_used; // thumbnail bytes handed out
    Entry* entries;
    u32 presents; // since the dump was armed
    u64 armed_qpc;
    bool key_down;
    u64 scheduled_ms;      // GetTickCount64 time of a scheduled dump (0: none)
    u32 scheduled_seconds; // a scheduled dump's time after the first present, until that present
} g_fd;

bool frame_dump_enabled() {
    return g_fd.enabled;
}

void frame_dump_set_directory(const wchar_t* directory) {
    if (!directory || !directory[0])
        return;
    str_copy_w(g_fd.directory, MAX_PATH, directory);
    g_fd.enabled = true;
    char narrow[MAX_PATH];
    str_to_narrow(narrow, sizeof(narrow), directory);
    LOG_I("gpu", "frame dumps enabled: F9 in the title's window dumps the next frame into %s", narrow);
}

void frame_dump_schedule(u32 seconds) {
    g_fd.scheduled_seconds = seconds;
}

bool frame_dump_armed() {
    return g_fd.state == DUMP_ARMED;
}

// --- setup -------------------------------------------------------------------------------------------

static ID3D12Resource* make_buffer(ID3D12Device* device, u64 size, bool uav, D3D12_RESOURCE_STATES state) {
    // System memory the CPU reads directly (written back, coherent).
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                                  D3D12_MEMORY_POOL_L0, 0, 0};
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = size;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* r = nullptr;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

static ID3D12PipelineState* make_pipeline(ID3D12Device* device, const void* code, usize size) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = g_fd.signature;
    d.CS = {code, size};
    ID3D12PipelineState* p = nullptr;
    return SUCCEEDED(device->CreateComputePipelineState(&d, IID_PPV_ARGS(&p))) ? p : nullptr;
}

// Makes the pipelines, descriptors and buffers on first use; false (logged) if they can't be made.
static bool ensure_ready() {
    if (g_fd.init_tried)
        return g_fd.ready;
    g_fd.init_tried = true;
    ID3D12Device* device = gpu_device();
    if (!device)
        return false;
    g_fd.device = device;
    bool ok = SUCCEEDED(device->CreateRootSignature(0, k_frame_dump_thumb_cs, sizeof(k_frame_dump_thumb_cs),
                                                    IID_PPV_ARGS(&g_fd.signature)));
    if (ok) {
        g_fd.thumb[VARIANT_FLOAT] = make_pipeline(device, k_frame_dump_thumb_cs, sizeof(k_frame_dump_thumb_cs));
        g_fd.thumb[VARIANT_INTEGER] =
            make_pipeline(device, k_frame_dump_thumb_int_cs, sizeof(k_frame_dump_thumb_int_cs));
        g_fd.thumb[VARIANT_VOLUME] =
            make_pipeline(device, k_frame_dump_thumb_volume_cs, sizeof(k_frame_dump_thumb_volume_cs));
        g_fd.stats[VARIANT_FLOAT] = make_pipeline(device, k_frame_dump_stats_cs, sizeof(k_frame_dump_stats_cs));
        g_fd.stats[VARIANT_INTEGER] =
            make_pipeline(device, k_frame_dump_stats_int_cs, sizeof(k_frame_dump_stats_int_cs));
        g_fd.stats[VARIANT_VOLUME] =
            make_pipeline(device, k_frame_dump_stats_volume_cs, sizeof(k_frame_dump_stats_volume_cs));
        D3D12_DESCRIPTOR_HEAP_DESC h = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, MAX_ENTRIES,
                                        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        for (u32 i = 0; i < VARIANT_COUNT; i++)
            ok = ok && g_fd.thumb[i] && g_fd.stats[i];
        ok = ok && SUCCEEDED(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&g_fd.heap)));
    }
    void* mapped = nullptr;
    void* done = nullptr;
    if (ok) {
        g_fd.descriptor_size = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        g_fd.buffer = make_buffer(device, (u64)MAX_ENTRIES * STATS_BYTES + THUMB_BYTES, true,
                                  D3D12_RESOURCE_STATE_COMMON);
        // Written by WriteBufferImmediate, which wants copy destinations.
        g_fd.done = make_buffer(device, MAX_ENTRIES * 4, false, D3D12_RESOURCE_STATE_COPY_DEST);
        ok = g_fd.buffer && g_fd.done && SUCCEEDED(g_fd.buffer->Map(0, nullptr, &mapped)) &&
             SUCCEEDED(g_fd.done->Map(0, nullptr, &done));
    }
    g_fd.entries = ok ? (Entry*)calloc(MAX_ENTRIES, sizeof(Entry)) : nullptr;
    if (!g_fd.entries) {
        LOG_E("gpu", "cannot make what frame dumps need; F9 does nothing");
        return false;
    }
    g_fd.buffer_cpu = (u8*)mapped;
    g_fd.done_cpu = (volatile u32*)done;
    g_fd.ready = true;
    return true;
}

// --- formats -----------------------------------------------------------------------------------------

static bool is_typeless(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
    case DXGI_FORMAT_R32G32B32_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_R8G8_TYPELESS:
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_R8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_TYPELESS:
    case DXGI_FORMAT_UNKNOWN:
        return true;
    default:
        return false;
    }
}

// Depth textures whose desktop counterparts keep a typeless format read through their depth plane.
static DXGI_FORMAT depth_plane_format(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32G8X24_TYPELESS:
        return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_R24G8_TYPELESS:
        return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R32_TYPELESS:
        return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R16_TYPELESS:
        return DXGI_FORMAT_R16_UNORM;
    default:
        return f;
    }
}

// 0: a float (or normalized) format; 1: unsigned integers; 2: signed integers.
static u32 integer_kind(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R8_UINT:
        return 1;
    case DXGI_FORMAT_R32G32B32A32_SINT:
    case DXGI_FORMAT_R32G32B32_SINT:
    case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32G32_SINT:
    case DXGI_FORMAT_R8G8B8A8_SINT:
    case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R8G8_SINT:
    case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_R8_SINT:
        return 2;
    default:
        return 0;
    }
}

// Channels a view format holds (3 stands for colour formats, whose alpha the pictures leave out).
static u32 channels(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R16_FLOAT:
    case DXGI_FORMAT_R16_UNORM:
    case DXGI_FORMAT_R16_SNORM:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_R8_UNORM:
    case DXGI_FORMAT_R8_SNORM:
    case DXGI_FORMAT_R8_UINT:
    case DXGI_FORMAT_R8_SINT:
    case DXGI_FORMAT_A8_UNORM:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        return 1;
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32_SINT:
    case DXGI_FORMAT_R16G16_FLOAT:
    case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R16G16_SNORM:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R8G8_UNORM:
    case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R8G8_SINT:
        return 2;
    default:
        return 3;
    }
}

// --- arming ------------------------------------------------------------------------------------------

static DWORD WINAPI write_dump(void*);

static void arm() {
    g_fd.generation++;
    g_fd.count = 0;
    g_fd.thumb_used = 0;
    g_fd.presents = 0;
    // Statistics start empty: smallest keys at their largest, everything else zero.
    u32* stats = (u32*)g_fd.buffer_cpu;
    for (u32 i = 0; i < MAX_ENTRIES * (STATS_BYTES / 4); i += 4) {
        stats[i] = 0xffffffffu;
        stats[i + 1] = 0;
        stats[i + 2] = 0;
        stats[i + 3] = 0;
    }
    for (u32 i = 0; i < MAX_ENTRIES; i++) {
        g_fd.entries[i].ready = 0;
        g_fd.done_cpu[i] = 0;
    }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    g_fd.armed_qpc = (u64)now.QuadPart;
    MemoryBarrier();
    InterlockedExchange(&g_fd.state, DUMP_ARMED);
    LOG_I("gpu", "frame dump: recording snapshots of the next frame");
}

void frame_dump_present() {
    if (!g_fd.enabled)
        return;
    // Presents may be seconds apart: a press since the last poll counts too (the low bit), not only a key
    // held down now.
    SHORT key = GetAsyncKeyState(DUMP_KEY);
    bool down = (key & 0x8000) != 0;
    bool pressed = ((key & 1) || (down && !g_fd.key_down)) && GetForegroundWindow() == window_main();
    g_fd.key_down = down;
    // Counted from the first present: pipeline warm-up before the title starts takes varying time.
    if (g_fd.scheduled_seconds) {
        g_fd.scheduled_ms = GetTickCount64() + (u64)g_fd.scheduled_seconds * 1000;
        g_fd.scheduled_seconds = 0;
    }
    if (g_fd.scheduled_ms && GetTickCount64() >= g_fd.scheduled_ms) {
        g_fd.scheduled_ms = 0;
        pressed = true;
    }
    long state = g_fd.state;
    if (state == DUMP_IDLE && pressed && ensure_ready()) {
        arm();
    } else if (state == DUMP_ARMED && ++g_fd.presents >= 2) {
        InterlockedExchange(&g_fd.state, DUMP_WRITING);
        HANDLE t = CreateThread(nullptr, 0, write_dump, nullptr, 0, nullptr);
        if (t)
            CloseHandle(t);
        else
            InterlockedExchange(&g_fd.state, DUMP_IDLE);
    }
}

// --- snapshots ---------------------------------------------------------------------------------------

static bool shader_readable_layout(D3D12_BARRIER_LAYOUT l) {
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

static Entry* new_entry(u32* index) {
    long i = InterlockedIncrement(&g_fd.count) - 1;
    if (i >= MAX_ENTRIES) {
        LOG_W_ONCE("gpu", "frame dump: more than %u snapshots in a frame; the rest are left out", MAX_ENTRIES);
        return nullptr;
    }
    *index = (u32)i;
    return &g_fd.entries[i];
}

static void publish(Entry* e) {
    MemoryBarrier();
    InterlockedExchange(&e->ready, 1);
}

bool frame_dump_snapshot(ID3D12GraphicsCommandList7* list, ID3D12Resource* texture, D3D12_BARRIER_LAYOUT layout,
                         const FrameDumpSource& source) {
    if (g_fd.state != DUMP_ARMED || !texture)
        return false;
    u32 index;
    Entry* e = new_entry(&index);
    if (!e)
        return false;
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    e->qpc = (u64)now.QuadPart;
    e->source = source;
    str_copy(e->label, sizeof(e->label), source.label ? source.label : "");
    e->source.label = nullptr;
    u32 reads = source.read_count < FRAME_DUMP_MAX_READS ? source.read_count : FRAME_DUMP_MAX_READS;
    if (reads) {
        memcpy(e->reads, source.reads, reads * sizeof(u64));
        memcpy(e->read_kinds, source.read_kinds, reads);
    }
    e->source.read_count = reads;
    e->source.reads = nullptr;
    e->source.read_kinds = nullptr;
    e->recorded = false;
    e->skipped = nullptr;
    D3D12_RESOURCE_DESC d = texture->GetDesc();
    e->width = (u32)d.Width;
    e->height = d.Height;
    e->slices = d.DepthOrArraySize;
    e->mips = d.MipLevels;
    e->samples = d.SampleDesc.Count;
    e->view_format = is_typeless(d.Format) ? source.desktop_format : d.Format;
    if (is_typeless(e->view_format) && (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        e->view_format = depth_plane_format(e->view_format);
    e->thumb_width = e->thumb_height = 0;
    bool volume = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && !volume)
        e->skipped = "not a 2D or 3D texture";
    else if (volume && integer_kind(e->view_format))
        e->skipped = "a 3D texture of an integer format";
    else if (d.SampleDesc.Count > 1)
        e->skipped = "multisampled";
    else if (is_typeless(e->view_format))
        e->skipped = "no format to read it through";
    else if (layout == D3D12_BARRIER_LAYOUT_UNDEFINED || layout == D3D12_BARRIER_LAYOUT_RENDER_TARGET ||
             layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE)
        e->skipped = "left in a layout without contents to read";
    if (e->skipped) {
        publish(e);
        return false;
    }
    // A 3D texture is read as a grid of its depth slices, as square as it gets.
    u32 depth = volume ? d.DepthOrArraySize : 1;
    u32 columns = 1;
    while (columns * columns < depth)
        columns++;
    u32 rows = (depth + columns - 1) / columns;
    u32 w = e->width * columns, h = e->height * rows;
    // Thumbnails keep the aspect, at most FRAME_DUMP_THUMB_SIZE on a side and never larger than the image.
    u32 longest = w > h ? w : h;
    u32 tw = w, th = h;
    if (longest > FRAME_DUMP_THUMB_SIZE) {
        tw = (u32)((u64)w * FRAME_DUMP_THUMB_SIZE / longest);
        th = (u32)((u64)h * FRAME_DUMP_THUMB_SIZE / longest);
        tw = tw ? tw : 1;
        th = th ? th : 1;
    }
    u64 bytes = (u64)tw * th * 16;
    long long at = InterlockedAdd64(&g_fd.thumb_used, (long long)bytes) - (long long)bytes;
    if ((u64)at + bytes > THUMB_BYTES) {
        e->skipped = "the dump buffer is full";
        publish(e);
        return false;
    }
    e->thumb_width = tw;
    e->thumb_height = th;
    e->thumb_offset = (u64)at;

    D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
    v.Format = e->view_format;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (volume) {
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        v.Texture3D.MipLevels = 1;
    } else {
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Texture2DArray.MipLevels = 1;
        v.Texture2DArray.ArraySize = 1;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = g_fd.heap->GetCPUDescriptorHandleForHeapStart();
    cpu.ptr += (u64)index * g_fd.descriptor_size;
    g_fd.device->CreateShaderResourceView(texture, &v, cpu);
    D3D12_GPU_DESCRIPTOR_HANDLE gpu = g_fd.heap->GetGPUDescriptorHandleForHeapStart();
    gpu.ptr += (u64)index * g_fd.descriptor_size;

    // Into a layout shaders read (unless the texture is in one), the reads, and back: after the title's
    // barrier, so whatever wrote the texture is done, and before whatever the title records next.
    D3D12_BARRIER_LAYOUT read_layout =
        shader_readable_layout(layout) ? layout : D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    texture_barrier(list, texture, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON, layout,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, read_layout);
    u32 kind = integer_kind(e->view_format);
    u32 variant = volume ? VARIANT_VOLUME : kind ? VARIANT_INTEGER : VARIANT_FLOAT;
    ThumbParams p = {w, h, tw, th, (u32)(MAX_ENTRIES * STATS_BYTES + e->thumb_offset), index * STATS_BYTES,
                     kind == 2 ? 1u : 0u, e->width, e->height, depth};
    ID3D12DescriptorHeap* heaps[1] = {g_fd.heap};
    list->SetDescriptorHeaps(1, heaps);
    list->SetComputeRootSignature(g_fd.signature);
    list->SetComputeRoot32BitConstants(ROOT_PARAMS, sizeof(p) / 4, &p, 0);
    list->SetComputeRootDescriptorTable(ROOT_SOURCE, gpu);
    list->SetComputeRootUnorderedAccessView(ROOT_DUMP, g_fd.buffer->GetGPUVirtualAddress());
    list->SetPipelineState(g_fd.thumb[variant]);
    list->Dispatch((tw + 7) / 8, (th + 7) / 8, 1);
    list->SetPipelineState(g_fd.stats[variant]);
    list->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
    texture_barrier(list, texture, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    read_layout, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON, layout);
    // Written once the reads are done (a marker write waits for all earlier work).
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER done = {g_fd.done->GetGPUVirtualAddress() + (u64)index * 4,
                                                 g_fd.generation};
    D3D12_WRITEBUFFERIMMEDIATE_MODE mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
    list->WriteBufferImmediate(1, &done, &mode);
    e->recorded = true;
    publish(e);
    return true;
}

// --- debug event names ---------------------------------------------------------------------------------

void frame_dump_event_name(u32 metadata, const void* data, u32 size, char* out, u32 capacity) {
    out[0] = 0;
    if (!data || !size || capacity < 2)
        return;
    const u8* b = (const u8*)data;
    u32 n = 0;
    if (metadata == 0) { // UTF-16 text
        const u16* w = (const u16*)data;
        for (u32 i = 0; i < size / 2 && w[i] && n + 1 < capacity; i++)
            out[n++] = w[i] >= 0x20 && w[i] < 0x7f ? (char)w[i] : '?';
    } else if (metadata == 1) { // ANSI text
        for (u32 i = 0; i < size && b[i] && n + 1 < capacity; i++)
            out[n++] = b[i] >= 0x20 && b[i] < 0x7f ? (char)b[i] : '?';
    } else {
        // Encoded events: 64-bit header words, then the name as 8- or 16-bit characters. Takes the first run
        // of at least three printable characters past the header words (16-bit ones read through their
        // low bytes).
        u32 start = size > 16 ? 16 : 0;
        for (u32 i = start; i < size && n + 1 < capacity; i++) {
            u8 c = b[i];
            if (c >= 0x20 && c < 0x7f) {
                out[n++] = (char)c;
            } else if (c == 0 && n && i + 1 < size && b[i + 1] >= 0x20 && b[i + 1] < 0x7f && i > 0 &&
                       b[i - 1] >= 0x20) {
                continue; // between 16-bit characters
            } else if (n >= 3) {
                break;
            } else {
                n = 0;
            }
        }
    }
    out[n] = 0;
}

// --- writing -----------------------------------------------------------------------------------------

static f32 key_value(u32 key) {
    u32 u = (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key;
    f32 f;
    memcpy(&f, &u, 4);
    return f;
}

static u32 crc32_of(const u8* p, usize n, u32 crc) {
    static u32 table[256];
    static bool made;
    if (!made) {
        for (u32 i = 0; i < 256; i++) {
            u32 c = i;
            for (u32 k = 0; k < 8; k++)
                c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        made = true;
    }
    crc = ~crc;
    for (usize i = 0; i < n; i++)
        crc = table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
    return ~crc;
}

static void put_be32(u8* p, u32 v) {
    p[0] = (u8)(v >> 24);
    p[1] = (u8)(v >> 16);
    p[2] = (u8)(v >> 8);
    p[3] = (u8)v;
}

static void write_chunk(FILE* f, const char* type, const u8* data, u32 size) {
    u8 head[8];
    put_be32(head, size);
    memcpy(head + 4, type, 4);
    u32 crc = crc32_of(head + 4, 4, 0);
    crc = crc32_of(data, size, crc);
    u8 tail[4];
    put_be32(tail, crc);
    fwrite(head, 1, 8, f);
    fwrite(data, 1, size, f);
    fwrite(tail, 1, 4, f);
}

// Stores `size` bytes as a zlib stream of uncompressed deflate blocks into `out` (zlib_stored_bound bytes).
static usize zlib_stored_bound(usize size) {
    return 2 + (size / 65535 + 1) * 5 + size + 4;
}

static usize zlib_stored(const u8* in, usize size, u8* out) {
    usize n = 0;
    out[n++] = 0x78; // deflate, 32K window
    out[n++] = 0x01; // no preset dictionary, fastest (header check: 0x7801 % 31 == 0)
    usize at = 0;
    do {
        usize len = size - at < 65535 ? size - at : 65535;
        out[n++] = at + len == size ? 1 : 0; // final block flag, type 0 (stored)
        out[n++] = (u8)len;
        out[n++] = (u8)(len >> 8);
        out[n++] = (u8)~len;
        out[n++] = (u8)(~len >> 8);
        memcpy(out + n, in + at, len);
        n += len;
        at += len;
    } while (at < size);
    u32 a = 1, b = 0;
    for (usize i = 0; i < size; i++) {
        a = (a + in[i]) % 65521;
        b = (b + a) % 65521;
    }
    put_be32(out + n, (b << 16) | a);
    return n + 4;
}

// Writes `rgb` (w * h texels of 3 bytes) as a PNG.
static bool write_png(const wchar_t* path, const u8* rgb, u32 w, u32 h) {
    usize raw_size = (usize)(w * 3 + 1) * h;
    u8* raw = (u8*)malloc(raw_size);
    u8* packed = (u8*)malloc(zlib_stored_bound(raw_size));
    FILE* f = raw && packed ? _wfopen(path, L"wb") : nullptr;
    if (!f) {
        free(raw);
        free(packed);
        return false;
    }
    for (u32 y = 0; y < h; y++) {
        raw[(usize)y * (w * 3 + 1)] = 0; // no filter
        memcpy(raw + (usize)y * (w * 3 + 1) + 1, rgb + (usize)y * w * 3, (usize)w * 3);
    }
    usize packed_size = zlib_stored(raw, raw_size, packed);
    static const u8 signature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    fwrite(signature, 1, 8, f);
    u8 ihdr[13];
    put_be32(ihdr, w);
    put_be32(ihdr + 4, h);
    ihdr[8] = 8;  // bits per channel
    ihdr[9] = 2;  // RGB
    ihdr[10] = 0; // deflate
    ihdr[11] = 0; // adaptive filters
    ihdr[12] = 0; // not interlaced
    write_chunk(f, "IHDR", ihdr, 13);
    write_chunk(f, "IDAT", packed, (u32)packed_size);
    write_chunk(f, "IEND", nullptr, 0);
    fclose(f);
    free(raw);
    free(packed);
    return packed_size != 0;
}

// The picture of a finished snapshot: its channels scaled from the finite range of the thumbnail's values
// to 0-255; NaN texels magenta, infinite ones yellow.
// The resources a snapshot names as read, on a line of their own under it ("#>": readers taking only
// snapshot lines skip it).
static void write_reads(FILE* index, const Entry& e) {
    if (!e.source.read_count && !e.source.reads_more)
        return;
    fprintf(index, "#> reads");
    for (u32 i = 0; i < e.source.read_count; i++)
        fprintf(index, " %c:%011llx", e.read_kinds[i], (unsigned long long)e.reads[i]);
    fprintf(index, "%s\n", e.source.reads_more ? " more" : "");
}

static void make_picture(const Entry& e, const f32* texels, u8* rgb) {
    u32 n = e.thumb_width * e.thumb_height;
    u32 ch = channels(e.view_format);
    f32 lo = 0, hi = 0;
    bool any = false;
    for (u32 i = 0; i < n; i++)
        for (u32 c = 0; c < ch; c++) {
            f32 v = texels[i * 4 + c];
            if (v != v || v - v != 0)
                continue;
            if (!any || v < lo)
                lo = v;
            if (!any || v > hi)
                hi = v;
            any = true;
        }
    f32 scale = hi > lo ? 255.0f / (hi - lo) : 0.0f;
    for (u32 i = 0; i < n; i++) {
        u8* o = rgb + i * 3;
        bool nan = false, inf = false;
        for (u32 c = 0; c < ch; c++) {
            f32 v = texels[i * 4 + c];
            nan = nan || v != v;
            inf = inf || (v == v && v - v != 0);
        }
        if (nan) {
            o[0] = 255, o[1] = 0, o[2] = 255;
            continue;
        }
        if (inf) {
            o[0] = 255, o[1] = 255, o[2] = 0;
            continue;
        }
        for (u32 c = 0; c < 3; c++) {
            u32 from = ch == 1 ? 0 : c;
            f32 v = from < ch ? (texels[i * 4 + from] - lo) * scale : 0.0f;
            o[c] = (u8)(v < 0 ? 0 : v > 255 ? 255 : v + 0.5f);
        }
    }
}

static const char* list_type_name(D3D12_COMMAND_LIST_TYPE t) {
    return t == D3D12_COMMAND_LIST_TYPE_DIRECT ? "direct" : t == D3D12_COMMAND_LIST_TYPE_COMPUTE ? "compute" : "other";
}

static DWORD WINAPI write_dump(void*) {
    // Lists recorded while armed reach the GPU within a frame or two; give recording threads a moment to
    // finish the entries they took, then wait for the GPU to run them.
    Sleep(500);
    u32 count = (u32)g_fd.count;
    if (count > MAX_ENTRIES)
        count = MAX_ENTRIES;
    u32 generation = g_fd.generation;
    DWORD start = GetTickCount();
    for (;;) {
        u32 pending = 0;
        for (u32 i = 0; i < count; i++) {
            const Entry& e = g_fd.entries[i];
            if (!e.ready || (e.recorded && g_fd.done_cpu[i] != generation))
                pending++;
        }
        if (!pending || GetTickCount() - start > WRITE_WAIT_MS)
            break;
        Sleep(50);
    }
    MemoryBarrier();

    SYSTEMTIME t;
    GetLocalTime(&t);
    wchar_t dir[MAX_PATH];
    CreateDirectoryW(g_fd.directory, nullptr);
    swprintf(dir, MAX_PATH, L"%s\\frame_%04u%02u%02u_%02u%02u%02u", g_fd.directory, t.wYear, t.wMonth, t.wDay,
             t.wHour, t.wMinute, t.wSecond);
    CreateDirectoryW(dir, nullptr);
    wchar_t path[MAX_PATH];
    swprintf(path, MAX_PATH, L"%s\\index.txt", dir);
    FILE* index = _wfopen(path, L"w");
    swprintf(path, MAX_PATH, L"%s\\index.html", dir);
    FILE* html = _wfopen(path, L"w");
    swprintf(path, MAX_PATH, L"%s\\thumbs.bin", dir);
    FILE* raw = _wfopen(path, L"wb");
    u8* rgb = (u8*)malloc((usize)FRAME_DUMP_THUMB_SIZE * FRAME_DUMP_THUMB_SIZE * 3);
    if (!index || !html || !raw || !rgb) {
        LOG_E("gpu", "frame dump: cannot write into the dump directory");
    } else {
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        fprintf(index, "# snapshot  ms  list  event  programs  address  title-format  view-format  size  slices  mips  "
                       "title-layouts  thumb(w h offset)  per channel: min max nan inf  status\n");
        fprintf(html, "<!doctype html><meta charset=utf-8><title>frame dump</title><style>body{font:12px monospace;"
                      "background:#222;color:#ddd}div{display:inline-block;margin:4px;vertical-align:top;width:%upx}"
                      "img{width:%upx;image-rendering:pixelated;background:#000}</style>\n",
                FRAME_DUMP_THUMB_SIZE, FRAME_DUMP_THUMB_SIZE);
        u64 raw_at = 0;
        u32 written = 0, unfinished = 0, skipped = 0;
        for (u32 i = 0; i < count; i++) {
            const Entry& e = g_fd.entries[i];
            if (!e.ready) {
                unfinished++;
                continue;
            }
            f64 ms = (f64)(e.qpc - g_fd.armed_qpc) * 1000.0 / (f64)freq.QuadPart;
            bool finished = e.recorded && g_fd.done_cpu[i] == generation;
            const char* status = e.skipped ? e.skipped : finished ? "ok" : "not run in time";
            fprintf(index, "%4u %8.2f %-7s \"%s\" %016llx %016llx %011llx %3u %3u %ux%u %u %u %u>%u", i, ms,
                    list_type_name(e.source.list_type), e.label, (unsigned long long)e.source.programs[0],
                    (unsigned long long)e.source.programs[1], (unsigned long long)e.source.address,
                    e.source.console_format, (u32)e.view_format, e.width, e.height, e.slices, e.mips,
                    e.source.title_before, e.source.title_after);
            if (!finished) {
                fprintf(index, "  - %s\n", status);
                write_reads(index, e);
                if (e.skipped)
                    skipped++;
                else
                    unfinished++;
                continue;
            }
            const f32* texels = (const f32*)(g_fd.buffer_cpu + MAX_ENTRIES * STATS_BYTES + e.thumb_offset);
            u64 bytes = (u64)e.thumb_width * e.thumb_height * 16;
            fprintf(index, "  %u %u %llu", e.thumb_width, e.thumb_height, (unsigned long long)raw_at);
            fwrite(texels, 1, bytes, raw);
            raw_at += bytes;
            const u32* stats = (const u32*)(g_fd.buffer_cpu + i * STATS_BYTES);
            char line[512];
            usize n = 0;
            u32 ch = channels(e.view_format);
            for (u32 c = 0; c < (ch == 3 ? 4u : ch); c++) {
                const u32* s = stats + c * 4;
                if (s[0] == 0xffffffffu)
                    n += snprintf(line + n, sizeof(line) - n, "  [no finite values nan %u inf %u]", s[2], s[3]);
                else
                    n += snprintf(line + n, sizeof(line) - n, "  [%g %g nan %u inf %u]", key_value(s[0]),
                                  key_value(s[1]), s[2], s[3]);
            }
            fprintf(index, "%s  ok\n", line);
            write_reads(index, e);
            make_picture(e, texels, rgb);
            wchar_t name[64];
            swprintf(name, 64, L"s%04u.png", i);
            swprintf(path, MAX_PATH, L"%s\\%s", dir, name);
            write_png(path, rgb, e.thumb_width, e.thumb_height);
            fprintf(html, "<div><img src=\"s%04u.png\"><br>%u %.1f ms %s \"%s\"<br>%016llx %016llx<br>fmt %u/%u "
                          "%ux%u layouts %u&gt;%u<br>%s</div>\n",
                    i, i, ms, list_type_name(e.source.list_type), e.label, (unsigned long long)e.source.programs[0],
                    (unsigned long long)e.source.programs[1], e.source.console_format, (u32)e.view_format, e.width,
                    e.height, e.source.title_before, e.source.title_after, line);
            written++;
        }
        char narrow[MAX_PATH];
        str_to_narrow(narrow, sizeof(narrow), dir);
        LOG_I("gpu", "frame dump: %u snapshots written to %s (%u not run in time, %u not readable)", written, narrow,
              unfinished, skipped);
    }
    if (index)
        fclose(index);
    if (html)
        fclose(html);
    if (raw)
        fclose(raw);
    free(rgb);
    InterlockedExchange(&g_fd.state, DUMP_IDLE);
    return 0;
}
