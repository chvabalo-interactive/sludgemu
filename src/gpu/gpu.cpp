#include "gpu/gpu.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/title.h"
#include "gpu/driver_cache_pages.h"
#include "gpu/presenter.h"
#include "gpu/pix_capture.h"
#include "gpu/shader_cache.h"
#include "gpu/pipeline_store.h"
#include "gpu/shader_programs.h"
#include "gpu/shader_schedule.h"
#include "gpu/static_samplers.h"
#include "gpu/streamline.h"

static GpuOptions g_options;
// Objects get names (gpu_set_name) for the debug layer, or for a graphics debugger loaded into the
// process: captures name what they show.
static bool g_names;
static ID3D12Device13* g_device = nullptr;
static IDXGIFactory6* g_factory = nullptr;
static IDXGIAdapter3* g_adapter = nullptr; // for memory budgets
static INIT_ONCE g_init_once = INIT_ONCE_STATIC_INIT;
static bool g_int64_image_atomics = false;
static bool g_typed_uav_load[256]; // by DXGI format
static bool g_texture_view[256];   // by DXGI format
static bool g_relaxed_format_casting = false;
static bool g_aniso_point_mip = false;
static bool g_gpu_upload_heap = false;
static bool g_uma = false;
static bool g_discrete = false;
static bool g_read_views = false;

void gpu_set_options(const GpuOptions& options) {
    g_options = options;
    g_names = options.debug_layer || GetModuleHandleW(L"renderdoc.dll") || GetModuleHandleW(L"WinPixGpuCapturer.dll");
}

const GpuOptions& gpu_options() {
    return g_options;
}

// What the translation relies on. Console titles are written against RDNA2-class features:
// shader model 6.6+ (wave intrinsics, 64-bit atomics, dynamic resources), enhanced barriers and
// mesh shaders.
static bool check_features(ID3D12Device* device) {
    D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL_6_6};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) ||
        sm.HighestShaderModel < D3D_SHADER_MODEL_6_6) {
        LOG_E("gpu", "adapter lacks shader model 6.6");
        return false;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 o12 = {};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &o12, sizeof(o12))) ||
        !o12.EnhancedBarriersSupported) {
        LOG_E("gpu", "adapter lacks enhanced barriers");
        return false;
    }
    // Optional: castable formats across format families of the same element size (hle/d3d12/resource.cpp
    // gives them to textures whose memory is never compressed on console, and logs the outcome once).
    g_relaxed_format_casting = o12.RelaxedFormatCastingSupported != FALSE;
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 o7 = {};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &o7, sizeof(o7))) ||
        o7.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED) {
        LOG_E("gpu", "adapter lacks mesh shaders");
        return false;
    }
    // Optional: 64-bit atomics on typed views (console images of 64-bit texels), which translated
    // programs reach through the descriptor heap; programs using them fail to build without both.
    D3D12_FEATURE_DATA_D3D12_OPTIONS9 o9 = {};
    D3D12_FEATURE_DATA_D3D12_OPTIONS11 o11 = {};
    bool typed = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &o9, sizeof(o9))) &&
                 o9.AtomicInt64OnTypedResourceSupported;
    bool heap = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS11, &o11, sizeof(o11))) &&
                o11.AtomicInt64OnDescriptorHeapResourceSupported;
    g_int64_image_atomics = typed && heap;
    LOG_I("gpu", "64-bit atomics on typed views: %s, on descriptor heap views: %s", typed ? "yes" : "no",
          heap ? "yes" : "no");
    // Typed buffer views are unordered access views where the device loads their format through one.
    u32 loads = 0;
    for (u32 f = 1; f < ARRAY_COUNT(g_typed_uav_load); f++) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT s = {(DXGI_FORMAT)f};
        bool asked = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &s, sizeof(s)));
        g_texture_view[f] =
            asked && (s.Support1 & (D3D12_FORMAT_SUPPORT1_SHADER_LOAD | D3D12_FORMAT_SUPPORT1_RENDER_TARGET |
                                    D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW));
        g_typed_uav_load[f] = asked && (s.Support1 & D3D12_FORMAT_SUPPORT1_BUFFER) &&
                              (s.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) &&
                              (s.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD);
        loads += g_typed_uav_load[f];
    }
    LOG_I("gpu", "%u formats load through typed unordered access views", loads);
    // Optional: anisotropic filters with point mip filtering (console samplers have them; elsewhere such
    // samplers filter mips linearly, see console_sanitize_sampler).
    D3D12_FEATURE_DATA_D3D12_OPTIONS19 o19 = {};
    g_aniso_point_mip = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, &o19, sizeof(o19))) &&
                        o19.AnisoFilterWithPointMipSupported;
    // Optional: CPU-writable video memory (ReBAR) for write-only, GPU-read-hot buffers (descriptor shadow,
    // indirect-check batch tables). Never CPU-read from GPU_UPLOAD heaps.
    D3D12_FEATURE_DATA_D3D12_OPTIONS16 o16 = {};
    g_gpu_upload_heap =
        SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &o16, sizeof(o16))) &&
        o16.GPUUploadHeapSupported != FALSE;
    LOG_I("gpu", "GPU upload heap (ReBAR): %s", g_gpu_upload_heap ? "yes" : "no");
    D3D12_FEATURE_DATA_ARCHITECTURE1 arch = {};
    bool known = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch)));
    g_uma = known && arch.UMA;
    g_discrete = known && !arch.UMA;
    g_read_views = o19.MaxViewDescriptorHeapSize >= SHADER_READ_VIEW_HEAP_SIZE; // 0 without OPTIONS19
    D3D12_FEATURE_DATA_D3D12_OPTIONS options = {};
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options));
    LOG_I("gpu", "binding tier %u, MaxViewDescriptorHeapSize=%u, scalar buffer views: %s",
          (u32)options.ResourceBindingTier, o19.MaxViewDescriptorHeapSize,
          g_read_views ? "full mirror" : "sparse");
    return true;
}

bool gpu_int64_image_atomics() {
    return g_int64_image_atomics;
}

bool gpu_typed_uav_load(DXGI_FORMAT format) {
    return (u32)format < ARRAY_COUNT(g_typed_uav_load) && g_typed_uav_load[format];
}

bool gpu_format_texture_viewable(DXGI_FORMAT format) {
    return (u32)format < ARRAY_COUNT(g_texture_view) && g_texture_view[format];
}

bool gpu_relaxed_format_casting() {
    return g_relaxed_format_casting;
}

bool gpu_aniso_point_mip() {
    return g_aniso_point_mip;
}

bool gpu_upload_heap() {
    return g_gpu_upload_heap;
}

bool gpu_uma() {
    return g_uma;
}

bool gpu_discrete() {
    return g_discrete;
}

bool gpu_read_views() {
    return g_read_views;
}

// The wave sizes the device runs, for shader translation: compute programs run console waves lane for
// lane on desktop waves of 32 lanes (see shader/translate.h), so the device must be able to run those.
static ShaderTarget shader_target(ID3D12Device* device) {
    ShaderTarget target = {};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1 = {};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof(o1))) || !o1.WaveOps) {
        LOG_E("gpu", "adapter lacks wave operations: compute shaders cannot be translated");
        return target;
    }
    target.wave_min = (u8)(o1.WaveLaneCountMin < 255 ? o1.WaveLaneCountMin : 255);
    target.wave_max = (u8)(o1.WaveLaneCountMax < 255 ? o1.WaveLaneCountMax : 255);
    D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL_6_7};
    target.helper_lane_waves = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
                               sm.HighestShaderModel >= D3D_SHADER_MODEL_6_7;
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4 = {};
    target.native_16bit =
        SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof(o4))) &&
        o4.Native16BitShaderOpsSupported != FALSE;
    target.read_views = g_read_views;
    target.scalar_companions = !g_read_views;
    if (!target.helper_lane_waves)
        LOG_W("gpu", "adapter lacks shader model 6.7: helper lanes stay out of pixel shaders' wave operations, "
                     "which console helper lanes take part in");
    if (target.wave_min > 32 || target.wave_max < 32)
        LOG_E("gpu", "adapter runs waves of %u-%u lanes, not 32: compute shaders cannot be translated",
              target.wave_min, target.wave_max);
    else
        LOG_I("gpu", "waves of %u-%u lanes", target.wave_min, target.wave_max);
    return target;
}

static void CALLBACK on_debug_message(D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY severity,
                                      D3D12_MESSAGE_ID id, LPCSTR description, void*) {
    if (severity <= D3D12_MESSAGE_SEVERITY_ERROR)
        LOG_E("d3d12dbg", "[%d] %s", id, description);
    else if (severity == D3D12_MESSAGE_SEVERITY_WARNING)
        LOG_W("d3d12dbg", "[%d] %s", id, description);
    else
        LOG_D("d3d12dbg", "[%d] %s", id, description);
}

static DWORD g_debug_cookie = 0;

// Debug layer messages go to our log, next to what the title was doing.
static void route_debug_messages(ID3D12Device* device) {
    ID3D12InfoQueue1* queue = nullptr;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&queue)))) {
        LOG_W("gpu", "debug layer messages unavailable (no ID3D12InfoQueue1)");
        return;
    }
    // A deprecation advisory the runtime raises from inside its own calls (DXGI checks features on
    // every present), which would bury everything else.
    //
    // Legacy resource state checks: every resource we create uses enhanced barriers, so they can only
    // concern the buffers the runtime makes behind heaps opened over existing memory (our windows'
    // heaps). Commands that take GPU addresses (vertex and index buffers, immediate writes, root
    // descriptors) are checked against those buffers, with legacy state promotion across all the
    // lists of a submission, while synchronization names our windows: one list writing a counter
    // and another reading vertices elsewhere in the same heap reads as a state conflict.
    D3D12_MESSAGE_ID deny[] = {D3D12_MESSAGE_ID_DEPRECATED_API, D3D12_MESSAGE_ID_INVALID_SUBRESOURCE_STATE};
    D3D12_INFO_QUEUE_FILTER filter = {};
    filter.DenyList.NumIDs = ARRAY_COUNT(deny);
    filter.DenyList.pIDList = deny;
    queue->PushStorageFilter(&filter);
    DWORD cookie = 0;
    if (FAILED(queue->RegisterMessageCallback(on_debug_message, D3D12_MESSAGE_CALLBACK_FLAG_NONE, nullptr,
                                              &cookie)))
        LOG_W("gpu", "cannot register for debug layer messages");
    else
        g_debug_cookie = cookie;
    queue->Release();
}

// --- device removal ---------------------------------------------------------------------------------
//
// A removed device completes every fence with UINT64_MAX. Waiting for that on a fence of our own
// reports the removal once, from wherever it happened, with DRED's account of the GPU's last work
// with the debug layer.

static ID3D12Fence* g_removal_fence = nullptr;
static HANDLE g_removal_event = nullptr;
static HANDLE g_removal_wait = nullptr;

static const char* breadcrumb_op_name(D3D12_AUTO_BREADCRUMB_OP op) {
    switch (op) {
    case D3D12_AUTO_BREADCRUMB_OP_SETMARKER:
        return "SETMARKER";
    case D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT:
        return "BEGINEVENT";
    case D3D12_AUTO_BREADCRUMB_OP_ENDEVENT:
        return "ENDEVENT";
    case D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED:
        return "DRAWINSTANCED";
    case D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED:
        return "DRAWINDEXEDINSTANCED";
    case D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT:
        return "EXECUTEINDIRECT";
    case D3D12_AUTO_BREADCRUMB_OP_DISPATCH:
        return "DISPATCH";
    case D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION:
        return "COPYBUFFERREGION";
    case D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION:
        return "COPYTEXTUREREGION";
    case D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE:
        return "COPYRESOURCE";
    case D3D12_AUTO_BREADCRUMB_OP_COPYTILES:
        return "COPYTILES";
    case D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE:
        return "RESOLVESUBRESOURCE";
    case D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW:
        return "CLEARRENDERTARGETVIEW";
    case D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW:
        return "CLEARUNORDEREDACCESSVIEW";
    case D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW:
        return "CLEARDEPTHSTENCILVIEW";
    case D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER:
        return "RESOURCEBARRIER";
    case D3D12_AUTO_BREADCRUMB_OP_EXECUTEBUNDLE:
        return "EXECUTEBUNDLE";
    case D3D12_AUTO_BREADCRUMB_OP_PRESENT:
        return "PRESENT";
    case D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA:
        return "RESOLVEQUERYDATA";
    case D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE:
        return "WRITEBUFFERIMMEDIATE";
    case D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH:
        return "DISPATCHMESH";
    case D3D12_AUTO_BREADCRUMB_OP_BARRIER:
        return "BARRIER";
    case D3D12_AUTO_BREADCRUMB_OP_BEGIN_COMMAND_LIST:
        return "BEGIN_COMMAND_LIST";
    default:
        return "OP";
    }
}

#define DRED_OLD_RECORDINGS 3

struct DredListMarkers {
    ID3D12GraphicsCommandList* list;
    char (*entries)[96];
    u32 count;
    u32 capacity;
    // The list's earlier recordings, newest first: a list is often reset and recorded again while the GPU
    // still runs what it held, and a removal report must name the markers of the recording that stopped.
    char (*old_entries[DRED_OLD_RECORDINGS])[96];
    u32 old_count[DRED_OLD_RECORDINGS];
    u32 old_capacity[DRED_OLD_RECORDINGS];
    u32 bc_slot;
    u32 bc_gen;
    bool bc_active;
};

#define DRED_BC_SLOTS 16384u // power of two; 128 KiB readback ring (2 x u32 per compute list recording)

static SRWLOCK g_dred_markers_lock = SRWLOCK_INIT;
static DredListMarkers* g_dred_markers = nullptr;
static u32 g_dred_markers_count = 0;
static u32 g_dred_markers_cap = 0;
static ID3D12Resource* g_dred_bc_buf = nullptr;
static volatile u32* g_dred_bc_mapped = nullptr;
static u64 g_dred_bc_va = 0;
static volatile long g_dred_bc_seq = 0;

// Creates the readback breadcrumb ring once under g_dred_markers_lock (exclusive).
static void ensure_dred_bc_locked() {
    if (g_dred_bc_buf || !g_device)
        return;
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = (u64)DRED_BC_SLOTS * 8;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* buf = nullptr;
    if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                 D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                 IID_PPV_ARGS(&buf))))
        return;
    void* mapped = nullptr;
    if (FAILED(buf->Map(0, nullptr, &mapped))) {
        buf->Release();
        return;
    }
    memset(mapped, 0, (usize)DRED_BC_SLOTS * 8);
    g_dred_bc_buf = buf;
    g_dred_bc_mapped = (volatile u32*)mapped;
    g_dred_bc_va = buf->GetGPUVirtualAddress();
}

static void write_dred_bc(ID3D12GraphicsCommandList* list, u64 va, u32 value,
                          D3D12_WRITEBUFFERIMMEDIATE_MODE mode) {
    ID3D12GraphicsCommandList2* l2 = nullptr;
    if (SUCCEEDED(list->QueryInterface(IID_PPV_ARGS(&l2)))) {
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER param = {va, value};
        l2->WriteBufferImmediate(1, &param, &mode);
        l2->Release();
    }
}

static DredListMarkers* find_dred_list(ID3D12GraphicsCommandList* list, bool create) {
    for (u32 i = 0; i < g_dred_markers_count; i++)
        if (g_dred_markers[i].list == list)
            return &g_dred_markers[i];
    if (!create)
        return nullptr;
    if (g_dred_markers_count == g_dred_markers_cap) {
        u32 next = g_dred_markers_cap ? g_dred_markers_cap * 2 : 64;
        DredListMarkers* grown = (DredListMarkers*)realloc(g_dred_markers, next * sizeof(DredListMarkers));
        if (!grown)
            return nullptr;
        g_dred_markers = grown;
        g_dred_markers_cap = next;
    }
    DredListMarkers* dm = &g_dred_markers[g_dred_markers_count++];
    memset(dm, 0, sizeof(*dm));
    dm->list = list;
    return dm;
}

void gpu_dred_reset_list(ID3D12GraphicsCommandList* list) {
    if (!(g_options.dred || g_options.debug_layer) || !list)
        return;
    bool is_compute = list->GetType() == D3D12_COMMAND_LIST_TYPE_COMPUTE;
    u64 start_va = 0;
    u32 start_val = 0;
    AcquireSRWLockExclusive(&g_dred_markers_lock);
    DredListMarkers* dm = find_dred_list(list, is_compute);
    if (dm) {
        // The oldest recording's buffer becomes the new one's.
        char (*recycled)[96] = dm->old_entries[DRED_OLD_RECORDINGS - 1];
        u32 recycled_capacity = dm->old_capacity[DRED_OLD_RECORDINGS - 1];
        for (u32 k = DRED_OLD_RECORDINGS - 1; k > 0; k--) {
            dm->old_entries[k] = dm->old_entries[k - 1];
            dm->old_count[k] = dm->old_count[k - 1];
            dm->old_capacity[k] = dm->old_capacity[k - 1];
        }
        dm->old_entries[0] = dm->entries;
        dm->old_count[0] = dm->count;
        dm->old_capacity[0] = dm->capacity;
        dm->entries = recycled;
        dm->capacity = recycled_capacity;
        dm->count = 0;
        dm->bc_active = false;
        if (is_compute) {
            ensure_dred_bc_locked();
            if (g_dred_bc_va) {
                u32 seq = (u32)InterlockedIncrement(&g_dred_bc_seq);
                u32 slot = (seq - 1u) & (DRED_BC_SLOTS - 1u);
                u32 gen = seq & 0xFFFFu;
                if (!gen)
                    gen = 1;
                dm->bc_slot = slot;
                dm->bc_gen = gen;
                dm->bc_active = true;
                g_dred_bc_mapped[slot * 2] = 0;
                g_dred_bc_mapped[slot * 2 + 1] = 0;
                start_va = g_dred_bc_va + (u64)slot * 8;
                start_val = gen << 16;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_dred_markers_lock);
    if (start_va)
        write_dred_bc(list, start_va, start_val, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN);
}

bool gpu_markers() {
    return g_options.dred || g_options.debug_layer || g_names;
}

void gpu_dred_record_marker(ID3D12GraphicsCommandList* list, const char* text) {
    if (!list || !gpu_markers())
        return;
    u64 bc_va = 0;
    u32 bc_val = 0;
    bool tracked = g_options.dred || g_options.debug_layer;
    if (tracked)
        AcquireSRWLockExclusive(&g_dred_markers_lock);
    DredListMarkers* dm = tracked ? find_dred_list(list, true) : nullptr;
    if (dm) {
        if (dm->count == dm->capacity) {
            u32 next = dm->capacity ? dm->capacity * 2 : 64;
            char (*grown)[96] = (char (*)[96])realloc(dm->entries, next * sizeof(*dm->entries));
            if (grown) {
                dm->entries = grown;
                dm->capacity = next;
            }
        }
        if (dm->count < dm->capacity) {
            const char* src = text ? text : "(title marker)";
            snprintf(dm->entries[dm->count], sizeof(dm->entries[0]), "%s", src);
            dm->count++;
        }
        if (text && dm->bc_active && g_dred_bc_va) {
            u32 idx = dm->count < 0xFFFEu ? dm->count : 0xFFFEu;
            bc_va = g_dred_bc_va + (u64)dm->bc_slot * 8;
            bc_val = (dm->bc_gen << 16) | idx;
        }
    }
    if (tracked)
        ReleaseSRWLockExclusive(&g_dred_markers_lock);
    if (bc_va)
        write_dred_bc(list, bc_va, bc_val, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN);
    if (text) {
        // The text goes into the marker itself: DRED keeps it as the operation's context, which still names
        // it after the list was reset and recorded again (the entries above then describe the new recording).
        wchar_t mark[96];
        u32 n = 0;
        for (; text[n] && n + 1 < ARRAY_COUNT(mark); n++)
            mark[n] = (wchar_t)(u8)text[n];
        mark[n] = 0;
        list->SetMarker(0, mark, (n + 1) * sizeof(wchar_t));
    }
}

void gpu_dred_close_list(ID3D12GraphicsCommandList* list) {
    if (!(g_options.dred || g_options.debug_layer) || !list)
        return;
    if (list->GetType() != D3D12_COMMAND_LIST_TYPE_COMPUTE)
        return;
    u64 bc_va = 0;
    u32 bc_val = 0;
    AcquireSRWLockShared(&g_dred_markers_lock);
    const DredListMarkers* dm = find_dred_list(list, false);
    if (dm && dm->bc_active && g_dred_bc_va) {
        bc_va = g_dred_bc_va + (u64)dm->bc_slot * 8 + 4;
        bc_val = (dm->bc_gen << 16) | 0xFFFFu;
    }
    ReleaseSRWLockShared(&g_dred_markers_lock);
    if (bc_va)
        write_dred_bc(list, bc_va, bc_val, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT);
}

static const wchar_t* breadcrumb_context(const D3D12_AUTO_BREADCRUMB_NODE1* n, u32 index) {
    if (!n->pBreadcrumbContexts)
        return nullptr;
    for (u32 c = 0; c < n->BreadcrumbContextsCount; c++)
        if (n->pBreadcrumbContexts[c].BreadcrumbIndex == index)
            return n->pBreadcrumbContexts[c].pContextString;
    return nullptr;
}

// The GPU page fault and unfinished command lists (with the operations around where each stopped).
// Both query results and the fault address come before the breadcrumb history scan, so a report that
// stops early or has nothing to show still says which query answered and how.
static void log_dred(ID3D12Device* device) {
    ID3D12DeviceRemovedExtendedData1* dred = nullptr;
    HRESULT hr = device->QueryInterface(IID_PPV_ARGS(&dred));
    LOG_E("gpu", "  DRED: QueryInterface(DeviceRemovedExtendedData1) 0x%08lx%s", (unsigned long)hr,
          FAILED(hr) ? " (unavailable)" : "");
    if (FAILED(hr))
        return;
    D3D12_DRED_PAGE_FAULT_OUTPUT1 fault = {};
    hr = dred->GetPageFaultAllocationOutput1(&fault);
    if (FAILED(hr)) {
        LOG_E("gpu", "  DRED: GetPageFaultAllocationOutput1 failed (0x%08lx)", (unsigned long)hr);
    } else if (!fault.PageFaultVA) {
        LOG_E("gpu", "  DRED: GetPageFaultAllocationOutput1 ok, no fault address reported (PageFaultVA 0)");
    } else {
        LOG_E("gpu", "  page fault at GPU address 0x%llx", fault.PageFaultVA);
        for (const D3D12_DRED_ALLOCATION_NODE1* a = fault.pHeadExistingAllocationNode; a; a = a->pNext)
            LOG_E("gpu", "    allocation there: type %d %p (%ls)", (int)a->AllocationType, a->pObject,
                  a->ObjectNameW ? a->ObjectNameW : L"");
        for (const D3D12_DRED_ALLOCATION_NODE1* a = fault.pHeadRecentFreedAllocationNode; a; a = a->pNext)
            LOG_E("gpu", "    allocation freed there recently: type %d %p (%ls)", (int)a->AllocationType,
                  a->pObject, a->ObjectNameW ? a->ObjectNameW : L"");
    }
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 crumbs = {};
    hr = dred->GetAutoBreadcrumbsOutput1(&crumbs);
    u32 nodes = 0, unfinished = 0;
    for (const D3D12_AUTO_BREADCRUMB_NODE1* n = SUCCEEDED(hr) ? crumbs.pHeadAutoBreadcrumbNode : nullptr; n;
         n = n->pNext) {
        nodes++;
        u32 done = n->pLastBreadcrumbValue ? *n->pLastBreadcrumbValue : 0;
        if (done < n->BreadcrumbCount)
            unfinished++;
    }
    LOG_E("gpu", "  DRED: GetAutoBreadcrumbsOutput1 0x%08lx, %u node(s), %u unfinished",
          (unsigned long)hr, nodes, unfinished);
    if (SUCCEEDED(hr)) {
        for (const D3D12_AUTO_BREADCRUMB_NODE1* n = crumbs.pHeadAutoBreadcrumbNode; n; n = n->pNext) {
            u32 done = n->pLastBreadcrumbValue ? *n->pLastBreadcrumbValue : 0;
            if (done >= n->BreadcrumbCount)
                continue;
            LOG_E("gpu",
                  "  list %p (%ls) on queue %p (%ls) stopped after %u of %u operations:", n->pCommandList,
                  n->pCommandListDebugNameW ? n->pCommandListDebugNameW : L"", n->pCommandQueue,
                  n->pCommandQueueDebugNameW ? n->pCommandQueueDebugNameW : L"", done, n->BreadcrumbCount);
            u32 from = done > 12 ? done - 12 : 0;
            AcquireSRWLockShared(&g_dred_markers_lock);
            DredListMarkers* dm = find_dred_list(n->pCommandList, false);
            // The recording whose marker count matches the operations DRED kept (the newest that does).
            u32 markers = 0;
            for (u32 i = 0; i < n->BreadcrumbCount; i++)
                markers += n->pCommandHistory[i] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER ? 1u : 0u;
            char (*names)[96] = nullptr;
            u32 name_count = 0;
            if (dm && dm->count == markers) {
                names = dm->entries;
                name_count = dm->count;
            }
            for (u32 k = 0; dm && !names && k < DRED_OLD_RECORDINGS; k++)
                if (dm->old_entries[k] && dm->old_count[k] == markers) {
                    names = dm->old_entries[k];
                    name_count = dm->old_count[k];
                }
            u32 marker_idx = 0;
            const char* last_marker = nullptr;
            char last_marker_text[96];
            u32 last_marker_op = 0;
            for (u32 i = 0; i < n->BreadcrumbCount && i <= done + 4; i++) {
                D3D12_AUTO_BREADCRUMB_OP op = n->pCommandHistory[i];
                const char* tracked = nullptr;
                char from_context[96];
                if (op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER) {
                    // DRED's own copy of the marker text first: the list may have been recorded again since.
                    const wchar_t* ctx = breadcrumb_context(n, i);
                    if (ctx && !(ctx[0] == L'M' && !ctx[1])) {
                        u32 k = 0;
                        for (; ctx[k] && k + 1 < sizeof(from_context); k++)
                            from_context[k] = (char)ctx[k];
                        from_context[k] = 0;
                        tracked = from_context;
                    } else if (names && marker_idx < name_count) {
                        tracked = names[marker_idx];
                    }
                    marker_idx++;
                    if (i <= done && tracked) {
                        snprintf(last_marker_text, sizeof(last_marker_text), "%s", tracked);
                        last_marker = last_marker_text;
                        last_marker_op = i;
                    }
                }
                if (i == from && last_marker && last_marker_op < from)
                    LOG_E("gpu", "    last marker before stop (op %u): %s", last_marker_op, last_marker);
                if (i < from)
                    continue;
                if (tracked) {
                    LOG_E("gpu", "    %s operation %u: %s (%d) -- %s", i == done ? ">" : " ", i,
                          breadcrumb_op_name(op), (int)op, tracked);
                } else {
                    const wchar_t* ctx = breadcrumb_context(n, i);
                    if (ctx)
                        LOG_E("gpu", "    %s operation %u: %s (%d) -- %ls", i == done ? ">" : " ", i,
                              breadcrumb_op_name(op), (int)op, ctx);
                    else
                        LOG_E("gpu", "    %s operation %u: %s (%d)", i == done ? ">" : " ", i,
                              breadcrumb_op_name(op), (int)op);
                }
            }
            ReleaseSRWLockShared(&g_dred_markers_lock);
        }
    }
    dred->Release();
}

// Asking for the reason can block until the driver has finished recovering. One thread reports; `wait`
// returns only once that report is in the log.
static volatile long g_removal_report;  // 0: none, 1: being written, 2: written
static volatile long g_removal_reporter; // the thread writing it

static void report_removal(bool wait) {
    if (InterlockedCompareExchange(&g_removal_report, 1, 0)) {
        while (wait && g_removal_report != 2 && (DWORD)g_removal_reporter != GetCurrentThreadId())
            Sleep(10);
        return;
    }
    InterlockedExchange(&g_removal_reporter, (long)GetCurrentThreadId());
    LOG_E("gpu", "the D3D12 device was removed (reason 0x%08lx)",
          (unsigned long)g_device->GetDeviceRemovedReason());
    if (g_options.debug_layer || g_options.dred)
        log_dred(g_device);
    InterlockedExchange(&g_removal_report, 2);
}

// A fatal error that follows a device removal (a list that can't be begun, a wait that can't end) is
// that removal's consequence: the process ends only after the removal is reported.
static void finish_removal_report() {
    if (g_device && g_device->GetDeviceRemovedReason() != S_OK)
        report_removal(true);
}

static void CALLBACK on_device_removed(void*, BOOLEAN) {
    report_removal(false);
}

bool gpu_device_lost(HRESULT hr) {
    if (hr != DXGI_ERROR_DEVICE_REMOVED && hr != DXGI_ERROR_DEVICE_HUNG && hr != DXGI_ERROR_DEVICE_RESET &&
        hr != DXGI_ERROR_DRIVER_INTERNAL_ERROR)
        return false;
    report_removal(false);
    return true;
}

static void watch_for_removal(ID3D12Device* device) {
    log_set_fatal_hook(finish_removal_report);
    g_removal_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!g_removal_event ||
        FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_removal_fence))) ||
        FAILED(g_removal_fence->SetEventOnCompletion(UINT64_MAX, g_removal_event)) ||
        !RegisterWaitForSingleObject(&g_removal_wait, g_removal_event, on_device_removed, nullptr, INFINITE,
                                     WT_EXECUTEONLYONCE))
        LOG_W("gpu", "cannot watch for device removal");
}

// --- device ------------------------------------------------------------------------------------------

static u64 driver_fingerprint_locked();

static bool is_nvidia(IDXGIAdapter* adapter) {
    DXGI_ADAPTER_DESC desc;
    return SUCCEEDED(adapter->GetDesc(&desc)) && desc.VendorId == 0x10DE;
}

// A device on a hardware adapter.
static HRESULT make_device(IDXGIAdapter* adapter, ID3D12Device13** device) {
    if (is_nvidia(adapter)) // reads its cache in here
        driver_cache_pages_start();
    return D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(device));
}

static BOOL CALLBACK create_device(PINIT_ONCE, void*, void**) {
    if (g_options.debug_layer) {
        ID3D12Debug* debug = nullptr;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
            debug->EnableDebugLayer();
            debug->Release();
            LOG_I("gpu", "D3D12 debug layer enabled");
        } else {
            LOG_W("gpu", "D3D12 debug layer requested but unavailable");
        }
    }
    if (g_options.debug_layer || g_options.dred) {
        // Breadcrumbs and page fault reports, for explaining device removals.
        ID3D12DeviceRemovedExtendedDataSettings1* dred = nullptr;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dred)))) {
            dred->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred->SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred->Release();
            LOG_I("gpu", "device removal reports (DRED) enabled");
        } else {
            LOG_W("gpu", "device removal reports (DRED) requested but unavailable");
        }
    }

    UINT factory_flags = g_options.debug_layer ? DXGI_CREATE_FACTORY_DEBUG : 0;
    if (FAILED(CreateDXGIFactory2(factory_flags, IID_PPV_ARGS(&g_factory)))) {
        LOG_E("gpu", "CreateDXGIFactory2 failed");
        return TRUE;
    }

    IDXGIAdapter1* adapter = nullptr;
    if (g_options.warp) {
        // The software rasterizer: slow, but it tells driver problems from ours.
        ID3D12Device13* device = nullptr;
        if (SUCCEEDED(g_factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter))) &&
            SUCCEEDED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&device)))) {
            if (check_features(device)) {
                LOG_I("gpu", "adapter: WARP (software)");
                g_device = device;
                adapter->QueryInterface(IID_PPV_ARGS(&g_adapter));
            } else {
                device->Release();
            }
        }
        if (adapter)
            adapter->Release();
        if (!g_device)
            LOG_W("gpu", "WARP is unavailable or lacks required features; using the GPU");
    }
    for (UINT i = 0;
         !g_device && g_factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                            IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND;
         i++) {
        DXGI_ADAPTER_DESC1 desc;
        adapter->GetDesc1(&desc);
        ID3D12Device13* device = nullptr;
        if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && SUCCEEDED(make_device(adapter, &device))) {
            if (check_features(device)) {
                LOG_I("gpu", "adapter: %ls (%llu MiB VRAM)", desc.Description,
                      (u64)desc.DedicatedVideoMemory >> 20);
                g_device = device;
                adapter->QueryInterface(IID_PPV_ARGS(&g_adapter));
                adapter->Release();
                break;
            }
            LOG_W("gpu", "skipping adapter %ls: missing required features", desc.Description);
            device->Release();
        }
        adapter->Release();
    }
    if (!g_device) {
        LOG_E("gpu", "no suitable D3D12 adapter found");
        return TRUE;
    }
    if (g_options.device_only && !g_options.device_alone) {
        // Drivers may keep a file of their disk cache per process using it at once, and one was seen to
        // write nothing for a device that had to create its file while another process had the cache open:
        // what a warm-up helper made was lost. The second device finds the file there and keeps its work. A
        // helper alone needs none, and its file is the title's: gigabytes, read whole for each device.
        g_device->Release();
        g_device = nullptr;
        if (FAILED(make_device(g_adapter, &g_device))) {
            LOG_E("gpu", "cannot make the warm-up helper's device again");
            return TRUE;
        }
    }
    if (g_options.debug_layer)
        route_debug_messages(g_device);
    if (g_options.device_only)
        return TRUE;
    LOG_I("gpu", "D3D12 device ready (requested Agility SDK %u)", D3D12_SDK_VERSION);
    watch_for_removal(g_device);
    // Translated shaders are kept with the title's other data (%LOCALAPPDATA%\sludgemu\<title id>\).
    wchar_t cache_root[MAX_PATH];
    bool cache = title_data_dir(L"shader_cache", cache_root, MAX_PATH);
    if (!cache)
        LOG_W("gpu", "no folder for the shader cache; programs are translated on every run");
    shader_programs_init(g_device, shader_target(g_device), cache ? cache_root : nullptr);
    // Static samplers in the order earlier runs met them, the layer's own first, before anything creates a
    // root signature: pipelines then compile as they did in the warm-up's helpers (gpu/static_samplers.h).
    static_samplers_open(g_device, shader_cache_root(), true);
    pipeline_store_open(driver_fingerprint_locked());
    u32 writer_depth = shader_programs_schedule().background * 8u;
    if (writer_depth < 64u)
        writer_depth = 64u;
    pipeline_store_start_writer(writer_depth);
    usize present_size = 0;
    const void* present = presenter_root_signature(&present_size);
    static_samplers_note_signature(present, present_size);
    return TRUE;
}

static u64 driver_fingerprint_locked() {
    if (!g_adapter)
        return 0;
    DXGI_ADAPTER_DESC1 desc = {};
    g_adapter->GetDesc1(&desc);
    LARGE_INTEGER umd = {};
    // The user mode driver's version: asked through the DXGI device interface, the one way DXGI reports it.
    if (FAILED(g_adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd)))
        LOG_W("gpu",
              "the driver doesn't tell its version: driver updates go unnoticed by the pipeline warm-up");
    u32 model[4] = {desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision};
    u64 h = 0xcbf29ce484222325ull;
    const u8* bytes[2] = {(const u8*)model, (const u8*)&umd.QuadPart};
    usize sizes[2] = {sizeof(model), sizeof(umd.QuadPart)};
    for (u32 k = 0; k < 2; k++)
        for (usize i = 0; i < sizes[k]; i++)
            h = (h ^ bytes[k][i]) * 0x100000001b3ull;
    return h;
}

ID3D12Device13* gpu_device() {
    InitOnceExecuteOnce(&g_init_once, create_device, nullptr, nullptr);
    return g_device;
}

u64 gpu_driver_fingerprint() {
    InitOnceExecuteOnce(&g_init_once, create_device, nullptr, nullptr);
    return driver_fingerprint_locked();
}

IDXGIFactory6* gpu_factory() {
    InitOnceExecuteOnce(&g_init_once, create_device, nullptr, nullptr);
    return g_factory;
}

bool gpu_close_device() {
    if (!g_device || !g_adapter || g_options.device_only)
        return false;
    if (streamline_active()) {
        LOG_E("gpu", "cannot release the device under Streamline (its proxies hold the device)");
        return false;
    }
    if (g_removal_wait) {
        UnregisterWaitEx(g_removal_wait, INVALID_HANDLE_VALUE);
        g_removal_wait = nullptr;
    }
    if (g_removal_fence) {
        g_removal_fence->Release();
        g_removal_fence = nullptr;
    }
    if (g_removal_event) {
        CloseHandle(g_removal_event);
        g_removal_event = nullptr;
    }
    if (g_options.debug_layer && g_debug_cookie) {
        ID3D12InfoQueue1* queue = nullptr;
        if (SUCCEEDED(g_device->QueryInterface(IID_PPV_ARGS(&queue)))) {
            queue->UnregisterMessageCallback(g_debug_cookie);
            queue->Release();
        }
        g_debug_cookie = 0;
    }
    static_samplers_rebind(nullptr);
    AcquireSRWLockExclusive(&g_dred_markers_lock);
    if (g_dred_bc_buf) {
        g_dred_bc_buf->Release();
        g_dred_bc_buf = nullptr;
        g_dred_bc_mapped = nullptr;
        g_dred_bc_va = 0;
    }
    ReleaseSRWLockExclusive(&g_dred_markers_lock);
    ULONG rem = g_device->Release();
    g_device = nullptr;
    if (rem != 0)
        LOG_W("gpu", "%lu references remained on the D3D12 device released for the pipeline warm-up",
              (unsigned long)rem);
    return true;
}

bool gpu_reopen_device() {
    if (!g_adapter || g_options.device_only || (g_device && !gpu_close_device()))
        return false;
    ID3D12Device13* fresh = nullptr;
    HRESULT hr = make_device(g_adapter, &fresh);
    if (FAILED(hr) || !fresh) {
        LOG_E("gpu", "reopening D3D12 device after pipeline warm-up failed (0x%08lx)", (unsigned long)hr);
        return false;
    }
    g_device = fresh;
    if (g_options.debug_layer)
        route_debug_messages(g_device);
    watch_for_removal(g_device);
    static_samplers_rebind(g_device);
    LOG_I("gpu", "reopened D3D12 device after pipeline warm-up");
    return true;
}

static void stop_async_release_thread();

void gpu_shutdown_helper() {
    stop_async_release_thread();
    if (!g_options.device_only)
        return;
    if (g_device) {
        g_device->Release();
        g_device = nullptr;
    }
    if (g_adapter) {
        g_adapter->Release();
        g_adapter = nullptr;
    }
    if (g_factory) {
        g_factory->Release();
        g_factory = nullptr;
    }
}

void gpu_prioritize(ID3D12Pageable* object, D3D12_RESIDENCY_PRIORITY priority) {
    if (!gpu_discrete())
        return;
    HRESULT hr = gpu_device()->SetResidencyPriority(1, &object, &priority);
    if (FAILED(hr) && !gpu_device_lost(hr))
        LOG_W_ONCE("gpu", "residency priority unavailable (0x%08lx); keeping driver defaults", (unsigned long)hr);
}

bool gpu_video_memory(GpuVideoMemory* out) {
    DXGI_QUERY_VIDEO_MEMORY_INFO local, shared;
    if (!g_adapter || FAILED(g_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
        FAILED(g_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared)))
        return false;
    out->local_usage = local.CurrentUsage;
    out->local_budget = local.Budget;
    out->shared_usage = shared.CurrentUsage;
    out->shared_budget = shared.Budget;
    out->local_dedicated = 0;
    DXGI_ADAPTER_DESC1 desc = {};
    if (SUCCEEDED(g_adapter->GetDesc1(&desc)))
        out->local_dedicated = desc.DedicatedVideoMemory;
    return true;
}

// --- submission and deferred release ----------------------------------------------------------------
//
// Each queue that runs translated work counts its submissions on a fence. A retired object waits
// until every queue has finished what it had submitted when the object was retired.
//
// Locks: a slot's exec_lock keeps that queue's lists, signals and numbers in one order, and is held
// across the driver's ExecuteCommandLists, which takes tens of microseconds. g_submit_lock guards the
// slots' counters and the shared tables and is never held across ExecuteCommandLists: every thread
// asking about any queue (completion, retire points, fence coverage) used to wait behind whichever
// queue was submitting. Order: exec_lock, then g_submit_lock.

#define QUEUE_FENCE_HISTORY 128
#define QUEUE_EXEC_HISTORY  64

struct QueueFenceOp {
    u64 fence_ptr;
    u64 value;
    u64 after_exec;
    bool is_wait;
};

struct QueueExecOp {
    u64 number;
    u32 list_count;
    u64 tile_wait;
    u64 first_list; // raw pointer for g_dred_markers lookup ONLY; never dereference
    u64 last_list;
    u32 bc_slot;
    u32 bc_gen;
    bool bc_active;
};

struct GpuQueueSlot {
    ID3D12CommandQueue* queue; // nullptr: free slot
    ID3D12Fence* fence;
    u64 submitted;      // numbers handed out
    u64 executed;       // the last number signaled on the queue (its lists were handed to the driver)
    // The last number whose lists are being or have been handed to the driver: set before the driver
    // call, so work handed points (gpu_handed_point) include a submission still in ExecuteCommandLists.
    u64 handing;
    u64 pt_writer;      // last possible translated-page writer, published alongside handing
    u64 completed;      // cached monotonic GetCompletedValue() under g_submit_lock
    u32 generation;     // counts the queues that held the slot
    bool follows_tiles; // waits for the tile queue before running lists (gpu_queue_follow_tiles)
    u64 tiles_waited;   // the tile queue submission it last waited for
    ID3D12Fence* pt_fence; // monotonic page-table fence last waited for (identity check only)
    u64 pt_waited;         // highest value already waited for on `pt_fence`
    QueueFenceOp fence_hist[QUEUE_FENCE_HISTORY];
    u32 fence_hist_next;
    QueueExecOp exec_hist[QUEUE_EXEC_HISTORY];
    u32 exec_hist_next;
    SRWLOCK exec_lock; // see the locks above; zero is SRWLOCK_INIT
};

// References retired together share one all-queue snapshot. Keep the FIFO in small
// blocks so single-object retirements don't need a separate heap allocation either.
struct RetiredBlock {
    GpuRetirePoint point;
    IUnknown* objects[16];
    u32 first, end;
};

static SRWLOCK g_submit_lock = SRWLOCK_INIT;
static GpuQueueSlot g_queues[GPU_MAX_QUEUES];

// The highest signal still pending on a desktop queue for each fence, for gpu_fence_wait_covered: open
// addressing by fence, entries holding a fence reference. A signal is pending until its queue finished
// the submission after it (`before`); one that ran says no more than the fence itself (which titles may
// also set lower again), so it covers nothing and its entry goes when the table fills. Under
// g_submit_lock.
#define QUEUED_SIGNALS 4096 // power of two
struct QueuedSignal {
    ID3D12Fence* fence;
    u64 value;
    u32 slot;
    u32 generation; // of the slot, when the signal was queued
    u64 before;
};
static QueuedSignal g_queued_signals[QUEUED_SIGNALS];
static u32 g_queued_signal_count;
static RetiredBlock* g_retired = nullptr;
static u32 g_retired_blocks = 0;
static u32 g_retired_head = 0;
static u32 g_retired_count = 0;
static u32 g_retired_capacity = 0; // power of two
// Only append to a partial tail until the next number is issued on ANY queue.
// Leaving a slot drains it; a replacement can't have work without a new number.
static bool g_retired_tail_open = false;

static u64 next_submission_locked(GpuQueueSlot& q) {
    g_retired_tail_open = false;
    return ++q.submitted;
}

// Async background thread for releasing retired D3D12 COM objects whose GPU retire point is reached,
// keeping COM destruction stalls (20-163 ms) off critical submission threads.
static SRWLOCK g_async_rel_lock = SRWLOCK_INIT;
static IUnknown** g_async_rel_objs = nullptr;
static u32 g_async_rel_head = 0;
static u32 g_async_rel_count = 0;
static u32 g_async_rel_cap = 0; // power of two
static volatile long g_async_rel_stop = 0;
static HANDLE g_async_rel_event = nullptr;
static HANDLE g_async_rel_drained = nullptr;
static HANDLE g_async_rel_thread = nullptr;
static INIT_ONCE g_async_rel_once = INIT_ONCE_STATIC_INIT;

static DWORD WINAPI async_release_thread(void*) {
    for (;;) {
        IUnknown* batch[256];
        u32 n = 0;
        AcquireSRWLockExclusive(&g_async_rel_lock);
        if (g_async_rel_count) {
            ResetEvent(g_async_rel_drained);
            u32 mask = g_async_rel_cap - 1;
            while (g_async_rel_count && n < ARRAY_COUNT(batch)) {
                batch[n++] = g_async_rel_objs[g_async_rel_head];
                g_async_rel_head = (g_async_rel_head + 1) & mask;
                g_async_rel_count--;
            }
        } else {
            SetEvent(g_async_rel_drained);
        }
        bool stop = g_async_rel_stop != 0 && !g_async_rel_count;
        ReleaseSRWLockExclusive(&g_async_rel_lock);
        if (n) {
            for (u32 i = 0; i < n; i++)
                batch[i]->Release();
            continue;
        }
        if (stop)
            return 0;
        WaitForSingleObject(g_async_rel_event, INFINITE);
    }
}

static BOOL CALLBACK init_async_release(PINIT_ONCE, void*, void**) {
    g_async_rel_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g_async_rel_drained = CreateEventW(nullptr, TRUE, TRUE, nullptr);
    if (g_async_rel_event && g_async_rel_drained)
        g_async_rel_thread = CreateThread(nullptr, 0, async_release_thread, nullptr, 0, nullptr);
    if (!g_async_rel_thread) {
        if (g_async_rel_event) {
            CloseHandle(g_async_rel_event);
            g_async_rel_event = nullptr;
        }
        if (g_async_rel_drained) {
            CloseHandle(g_async_rel_drained);
            g_async_rel_drained = nullptr;
        }
    }
    return TRUE;
}

static void stop_async_release_thread() {
    if (!g_async_rel_thread)
        return;
    InterlockedExchange(&g_async_rel_stop, 1);
    SetEvent(g_async_rel_event);
    if (WaitForSingleObject(g_async_rel_thread, 5000) != WAIT_OBJECT_0) {
        // Still releasing: its events stay (it uses them), the process ends without it.
        LOG_W("gpu", "the release thread didn't finish within 5 s");
        return;
    }
    CloseHandle(g_async_rel_thread);
    CloseHandle(g_async_rel_event);
    CloseHandle(g_async_rel_drained);
    g_async_rel_thread = nullptr;
    g_async_rel_event = nullptr;
    g_async_rel_drained = nullptr;
}

void gpu_release_completed(IUnknown* const* objs, u32 count) {
    if (!count)
        return;
    InitOnceExecuteOnce(&g_async_rel_once, init_async_release, nullptr, nullptr);
    if (!g_async_rel_thread || g_async_rel_stop) {
        for (u32 i = 0; i < count; i++)
            objs[i]->Release();
        return;
    }
    AcquireSRWLockExclusive(&g_async_rel_lock);
    if (g_async_rel_count + count > g_async_rel_cap) {
        u32 new_cap = g_async_rel_cap ? g_async_rel_cap : 512;
        while (new_cap < g_async_rel_count + count)
            new_cap *= 2;
        IUnknown** grown = (IUnknown**)malloc((usize)new_cap * sizeof(IUnknown*));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_async_rel_lock);
            for (u32 i = 0; i < count; i++)
                objs[i]->Release();
            return;
        }
        if (g_async_rel_count) {
            u32 first = g_async_rel_cap - g_async_rel_head;
            if (first > g_async_rel_count)
                first = g_async_rel_count;
            memcpy(grown, g_async_rel_objs + g_async_rel_head, (usize)first * sizeof(IUnknown*));
            if (g_async_rel_count > first)
                memcpy(grown + first, g_async_rel_objs, (usize)(g_async_rel_count - first) * sizeof(IUnknown*));
        }
        free(g_async_rel_objs);
        g_async_rel_objs = grown;
        g_async_rel_head = 0;
        g_async_rel_cap = new_cap;
    }
    u32 mask = g_async_rel_cap - 1;
    for (u32 i = 0; i < count; i++) {
        g_async_rel_objs[(g_async_rel_head + g_async_rel_count) & mask] = objs[i];
        g_async_rel_count++;
    }
    ResetEvent(g_async_rel_drained);
    ReleaseSRWLockExclusive(&g_async_rel_lock);
    SetEvent(g_async_rel_event);
}

// The tile queue (see gpu_tile_queue): its slot and its last counted submission. Under g_submit_lock.
static ID3D12CommandQueue* g_tile_queue = nullptr;
static u32 g_tile_slot = GPU_NO_QUEUE;
static u64 g_tile_last = 0;
static INIT_ONCE g_tile_once = INIT_ONCE_STATIC_INIT;

// The setup queue (see gpu_setup_queue), written once.
static ID3D12CommandQueue* g_setup_queue = nullptr;
static u32 g_setup_slot = GPU_NO_QUEUE;
static INIT_ONCE g_setup_once = INIT_ONCE_STATIC_INIT;

// Capture the producer edge in the same critical section that counts the consumer for retirement.
// Otherwise an unmap and its retire point can both slip between sampling the fence and counting a
// new submission. The tile queue and its fence live for the device's lifetime.
struct TileDependency {
    ID3D12Fence* fence;
    u64 value;
};

static TileDependency tile_dependency_locked(const GpuQueueSlot& q, GpuListAccess access) {
    if (!q.follows_tiles || access == GpuListAccess::Independent || g_tile_last <= q.tiles_waited)
        return {};
    return {g_queues[g_tile_slot].fence, g_tile_last};
}

// Submission `number` was counted on `slot`. g_submit_lock held exclusively.
static void note_tile_submission_locked(u32 slot, u64 number) {
    if (slot == g_tile_slot && number > g_tile_last)
        g_tile_last = number;
}

// Ensures the FIFO ring can hold `extra` more blocks. Caller holds g_submit_lock exclusively.
static bool retired_ensure_locked(u32 extra) {
    if (g_retired_blocks + extra <= g_retired_capacity)
        return true;
    u32 new_cap = g_retired_capacity ? g_retired_capacity : 64;
    while (new_cap < g_retired_blocks + extra)
        new_cap *= 2;
    RetiredBlock* grown = (RetiredBlock*)malloc((usize)new_cap * sizeof(RetiredBlock));
    if (!grown)
        return false;
    if (g_retired_blocks) {
        u32 first = g_retired_capacity - g_retired_head;
        if (first > g_retired_blocks)
            first = g_retired_blocks;
        memcpy(grown, g_retired + g_retired_head, (usize)first * sizeof(RetiredBlock));
        if (g_retired_blocks > first)
            memcpy(grown + first, g_retired, (usize)(g_retired_blocks - first) * sizeof(RetiredBlock));
    }
    free(g_retired);
    g_retired = grown;
    g_retired_head = 0;
    g_retired_capacity = new_cap;
    return true;
}

// Upload-only holds have one consumer, the permanent tile queue. Keep them out of the
// all-queue FIFO: even its first entry can depend on a reserved, not yet runnable list.
struct UploadHold {
    ID3D12Resource* resource;
    u64 submission;
};
static struct {
    UploadHold* data;
    u32 count, capacity, first;
} g_upload_holds;
static u32 take_uploads_locked(IUnknown** out, u32 cap);

void gpu_retire_upload_sources(ID3D12Resource* const* sources, u32 count, u64 submission) {
    // The uploads lock orders batches. A single upload can bring more references
    // than a regular submission collects. Drain completed holds before growing so
    // steady streaming cannot outpace the collector even with no title submissions.
    AcquireSRWLockExclusive(&g_submit_lock);
    auto& holds = g_upload_holds;
    if (holds.count + count > holds.capacity) {
        IUnknown* released[256];
        while (u32 n = take_uploads_locked(released, ARRAY_COUNT(released))) {
            ReleaseSRWLockExclusive(&g_submit_lock);
            gpu_release_completed(released, n);
            AcquireSRWLockExclusive(&g_submit_lock);
        }
    }
    // Compact only when at least half the storage is dead.
    if (holds.count + count > holds.capacity && holds.first >= holds.capacity / 2 && holds.first) {
        holds.count -= holds.first;
        memmove(holds.data, holds.data + holds.first, holds.count * sizeof(UploadHold));
        holds.first = 0;
    }
    if (holds.count + count > holds.capacity) {
        u32 capacity = holds.capacity ? holds.capacity : 256;
        while (capacity < holds.count + count)
            capacity *= 2;
        auto* grown = (UploadHold*)realloc(holds.data, (usize)capacity * sizeof(UploadHold));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_submit_lock);
            // Never wait on a reserved title submission while holding the uploads lock.
            gpu_queue_wait(g_tile_slot, submission);
            if (gpu_queue_completed(g_tile_slot) < submission)
                FATAL("cannot prove completion of texture upload after retirement allocation failed");
            for (u32 i = 0; i < count; i++)
                sources[i]->Release();
            return;
        }
        holds.data = grown;
        holds.capacity = capacity;
    }
    for (u32 i = 0; i < count; i++)
        holds.data[holds.count++] = {sources[i], submission};
    ReleaseSRWLockExclusive(&g_submit_lock);
}

static u32 take_uploads_locked(IUnknown** out, u32 cap) {
    if (!g_upload_holds.count || !cap)
        return 0;
    u64 done = g_queues[g_tile_slot].fence->GetCompletedValue();
    if (done == UINT64_MAX)
        return 0; // removal isn't proof of upload completion
    u32 n = 0;
    auto& holds = g_upload_holds;
    while (n < cap && holds.first < holds.count && holds.data[holds.first].submission <= done)
        out[n++] = holds.data[holds.first++].resource;
    if (holds.first == holds.count)
        holds.first = holds.count = 0;
    return n;
}

#ifdef SLUDGE_ON_TAKEN_TEST
u32 on_taken_test_retired_objects() {
    AcquireSRWLockShared(&g_submit_lock);
    u32 count = g_retired_count;
    ReleaseSRWLockShared(&g_submit_lock);
    return count;
}

u32 on_taken_test_upload_holds() {
    AcquireSRWLockShared(&g_submit_lock);
    u32 count = g_upload_holds.count - g_upload_holds.first;
    ReleaseSRWLockShared(&g_submit_lock);
    return count;
}
#endif

// Pops up to `cap` retired objects from the strictly FIFO-monotonic g_retired ring whose GPU retire point
// is reached. Stops at the first unready entry (O(1) when nothing is ready). Caller holds g_submit_lock exclusively.
static u32 collect_take_locked(IUnknown** out, u32 cap) {
    // Give both FIFOs a turn even during sustained streaming. Fill spare capacity below
    // so gpu_wait_idle can still interpret a short batch as the end of the drain.
    if (!g_retired_count)
        return take_uploads_locked(out, cap);
    u32 uploads = take_uploads_locked(out, cap / 2);
    u32 taken = uploads;
    u32 mask = g_retired_capacity - 1;
    while (g_retired_count && taken < cap) {
        RetiredBlock& r = g_retired[g_retired_head];
        bool done = true;
        for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
            u64 need = r.point.after[q];
            if (!need || !g_queues[q].queue || g_queues[q].generation != r.point.generation[q])
                continue;
            if (need > g_queues[q].completed) {
                u64 comp = g_queues[q].fence->GetCompletedValue();
                // Never promote device removal to a permanent all-submissions watermark.
                if (comp != UINT64_MAX && comp > g_queues[q].completed)
                    g_queues[q].completed = comp;
                if (need > g_queues[q].completed) {
                    done = false;
                    break;
                }
            }
        }
        if (!done)
            break;
        u32 n = r.end - r.first;
        if (n > cap - taken)
            n = cap - taken;
        memcpy(out + taken, r.objects + r.first, n * sizeof(IUnknown*));
        taken += n;
        r.first += n;
        g_retired_count -= n;
        if (r.first == r.end) {
            g_retired_head = (g_retired_head + 1) & mask;
            g_retired_blocks--;
        }
    }
    if (uploads == cap / 2)
        taken += take_uploads_locked(out + taken, cap - taken);
    return taken;
}

u32 gpu_queue_register(ID3D12CommandQueue* queue) {
    ID3D12Fence* fence = nullptr;
    if (FAILED(gpu_device()->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) {
        LOG_E("gpu", "cannot create a submission fence");
        return GPU_NO_QUEUE;
    }
    AcquireSRWLockExclusive(&g_submit_lock);
    u32 slot = GPU_NO_QUEUE;
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        if (!g_queues[q].queue) {
            u32 generation = g_queues[q].generation + 1;
            memset(&g_queues[q], 0, offsetof(GpuQueueSlot, exec_lock)); // the lock word stays
            g_queues[q].queue = queue;
            g_queues[q].fence = fence;
            g_queues[q].generation = generation;
            slot = q;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_submit_lock);
    if (slot == GPU_NO_QUEUE) {
        LOG_E("gpu", "more than %u command queues", GPU_MAX_QUEUES);
        fence->Release();
    }
    return slot;
}

bool gpu_clock_calibration(u64* gpu, u64* gpu_frequency, u64* cpu) {
    // A graphics or compute queue: their timestamps are the ones titles get (copy queues may count at
    // another frequency). Held by a reference while asked, outside the lock: the kernel call takes a while.
    ID3D12CommandQueue* queue = nullptr;
    AcquireSRWLockShared(&g_submit_lock);
    for (u32 q = 0; q < GPU_MAX_QUEUES && !queue; q++) {
        ID3D12CommandQueue* candidate = g_queues[q].queue;
        if (candidate && candidate->GetDesc().Type != D3D12_COMMAND_LIST_TYPE_COPY) {
            queue = candidate;
            queue->AddRef();
        }
    }
    ReleaseSRWLockShared(&g_submit_lock);
    if (!queue)
        return false;
    bool ok = SUCCEEDED(queue->GetTimestampFrequency(gpu_frequency)) &&
              SUCCEEDED(queue->GetClockCalibration(gpu, cpu));
    queue->Release();
    return ok;
}

void gpu_queue_unregister(u32 slot) {
    if (slot >= GPU_MAX_QUEUES)
        return;
    // The slot's exec_lock first: nothing of the queue is in a driver call once it is held. The lock word
    // itself stays as it is while the slot is cleared.
    SRWLOCK* exec = &g_queues[slot].exec_lock;
    AcquireSRWLockExclusive(exec);
    AcquireSRWLockShared(&g_submit_lock);
    GpuQueueSlot& q = g_queues[slot];
    ID3D12Fence* fence = q.fence;
    u64 last = q.submitted;
    ReleaseSRWLockShared(&g_submit_lock);

    // Empty and reused slots mean complete to every retire point, including deferred tile unmaps.
    // Keep this generation visible until it drains. Other queues must be free to signal its waits.
    if (fence->GetCompletedValue() < last) {
#ifdef SLUDGE_ON_TAKEN_TEST
        extern void on_taken_test_queue_drain(u32 slot);
        on_taken_test_queue_drain(slot);
#endif
        HRESULT hr = fence->SetEventOnCompletion(last, nullptr);
        if (FAILED(hr) && fence->GetCompletedValue() < last) {
            LOG_E("gpu", "cannot drain queue slot %u (0x%08lx); unsafe to release its resources", slot,
                  (unsigned long)hr);
            abort();
        }
    }

    AcquireSRWLockExclusive(&g_submit_lock);
    u32 generation = q.generation;
    memset(&q, 0, offsetof(GpuQueueSlot, exec_lock));
    q.generation = generation;
    ReleaseSRWLockExclusive(&g_submit_lock);
    ReleaseSRWLockExclusive(exec);
    fence->Release();
}

u64 gpu_queue_submitted(u32 slot) {
    if (slot >= GPU_MAX_QUEUES)
        return 0;
    GpuQueueSlot& q = g_queues[slot];
    AcquireSRWLockExclusive(&q.exec_lock);
    AcquireSRWLockExclusive(&g_submit_lock);
    u64 number = next_submission_locked(q);
    q.handing = q.pt_writer = number; // externally submitted lists: unknown accesses
    q.queue->Signal(q.fence, number);
    q.executed = number;
    note_tile_submission_locked(slot, number);
    IUnknown* released[256];
    u32 rel_count = collect_take_locked(released, ARRAY_COUNT(released));
    ReleaseSRWLockExclusive(&g_submit_lock);
    ReleaseSRWLockExclusive(&q.exec_lock);
    if (rel_count)
        gpu_release_completed(released, rel_count);
    return number;
}

// Caller holds g_submit_lock exclusively.
static void record_exec_op_locked(GpuQueueSlot& q, u64 number, u32 count, ID3D12CommandList* const* lists) {
    u32 idx = q.exec_hist_next % QUEUE_EXEC_HISTORY;
    u64 first = (count && lists) ? (u64)(uintptr_t)lists[0] : 0;
    u64 last = (count && lists) ? (u64)(uintptr_t)lists[count - 1] : 0;
    u32 bc_slot = 0, bc_gen = 0;
    bool bc_active = false;
    if ((g_options.dred || g_options.debug_layer) && first) {
        AcquireSRWLockShared(&g_dred_markers_lock);
        const DredListMarkers* dm = find_dred_list((ID3D12GraphicsCommandList*)(uintptr_t)first, false);
        if (dm && dm->bc_active) {
            bc_slot = dm->bc_slot;
            bc_gen = dm->bc_gen;
            bc_active = true;
        }
        ReleaseSRWLockShared(&g_dred_markers_lock);
    }
    q.exec_hist[idx] = {number, count, q.tiles_waited, first, last, bc_slot, bc_gen, bc_active};
    q.exec_hist_next++;
}

// Both paths publish the writer horizon under the submission lock before handing
// work to the driver. Zero requests a new number; a reservation already owns one.
static u64 execute_submission(ID3D12CommandQueue* queue, u32 slot, u64 number, u32 count,
                              ID3D12CommandList* const* lists, GpuListAccess access) {
    if (slot >= GPU_MAX_QUEUES) {
        if (count)
            queue->ExecuteCommandLists(count, lists);
        return 0;
    }
    bool prof = prof_enabled();
    GpuQueueSlot& q = g_queues[slot];
    u64 t_lock0 = prof ? prof_now_qpc() : 0;
    AcquireSRWLockExclusive(&q.exec_lock);
    AcquireSRWLockExclusive(&g_submit_lock);
    TileDependency tiles = count ? tile_dependency_locked(q, access) : TileDependency{};
    if (!number)
        number = next_submission_locked(q);
    q.handing = number;
    if (count && access == GpuListAccess::Title)
        q.pt_writer = number;
    ReleaseSRWLockExclusive(&g_submit_lock);
    // exec_lock orders this wait with later lists on the same queue. Never hold the submission
    // lock across a driver call; the producer has already signaled this value.
    if (tiles.fence) {
        if (tiles.fence->GetCompletedValue() < tiles.value)
            q.queue->Wait(tiles.fence, tiles.value);
        q.tiles_waited = tiles.value;
    }
    u64 t_lock1 = prof ? prof_now_qpc() : 0;
    {
        PixDriverCall capture(g_pix_capture);
        if (count)
            q.queue->ExecuteCommandLists(count, lists);
        q.queue->Signal(q.fence, number);
    }
    u64 t_exec1 = prof ? prof_now_qpc() : 0;
    AcquireSRWLockExclusive(&g_submit_lock);
    q.executed = number;
    record_exec_op_locked(q, number, count, lists);
    note_tile_submission_locked(slot, number);
    u32 retired_before = g_retired_count;
    u64 t_col0 = (prof && retired_before) ? prof_now_qpc() : 0;
    IUnknown* released[256];
    u32 rel_count = collect_take_locked(released, ARRAY_COUNT(released));
    ReleaseSRWLockExclusive(&g_submit_lock);
    ReleaseSRWLockExclusive(&q.exec_lock);
    if (rel_count)
        gpu_release_completed(released, rel_count);
    u64 t_col1 = t_col0 ? prof_now_qpc() : 0;
    if (prof) {
        prof_record(PROF_SUBMIT_LOCK, prof_qpc_to_us(t_lock1 - t_lock0), 0, "gpu", "SubmitLock");
        prof_record(PROF_D3D_EXEC, prof_qpc_to_us(t_exec1 - t_lock1), count, "gpu", "D3D12Execute");
        if (t_col0)
            prof_record(PROF_GPU_COLLECT, prof_qpc_to_us(t_col1 - t_col0), retired_before, "gpu", "GpuCollect");
    }
    return number;
}

u64 gpu_queue_execute(ID3D12CommandQueue* queue, u32 slot, u32 count, ID3D12CommandList* const* lists,
                      GpuListAccess access) {
    return execute_submission(queue, slot, 0, count, lists, access);
}

u64 gpu_queue_reserve(u32 slot) {
    if (slot >= GPU_MAX_QUEUES)
        return 0;
    AcquireSRWLockExclusive(&g_submit_lock);
    u64 number = next_submission_locked(g_queues[slot]);
    ReleaseSRWLockExclusive(&g_submit_lock);
    return number;
}

void gpu_queue_execute_reserved(ID3D12CommandQueue* queue, u32 slot, u64 number, u32 count,
                                ID3D12CommandList* const* lists, GpuListAccess access) {
    execute_submission(queue, slot, number, count, lists, access);
}

u64 gpu_queue_completed(u32 slot) {
    if (slot >= GPU_MAX_QUEUES)
        return 0;
    AcquireSRWLockShared(&g_submit_lock);
    u64 completed = g_queues[slot].fence ? g_queues[slot].fence->GetCompletedValue() : 0;
    ReleaseSRWLockShared(&g_submit_lock);
    return completed;
}

u32 gpu_queue_generation(u32 slot) {
    if (slot >= GPU_MAX_QUEUES)
        return 0;
    AcquireSRWLockShared(&g_submit_lock);
    u32 generation = g_queues[slot].generation;
    ReleaseSRWLockShared(&g_submit_lock);
    return generation;
}

// A queue that left its slot drained its work first (gpu_queue_unregister).
bool gpu_queue_reached(u32 slot, u32 generation, u64 number) {
    if (slot >= GPU_MAX_QUEUES)
        return true;
    AcquireSRWLockShared(&g_submit_lock);
    const GpuQueueSlot& q = g_queues[slot];
    bool reached = !q.queue || q.generation != generation || q.fence->GetCompletedValue() >= number;
    ReleaseSRWLockShared(&g_submit_lock);
    return reached;
}

bool gpu_queue_executed(u32 slot, u32 generation, u64 number) {
    if (slot >= GPU_MAX_QUEUES)
        return true;
    AcquireSRWLockShared(&g_submit_lock);
    const GpuQueueSlot& q = g_queues[slot];
    bool done = !q.queue || q.generation != generation || q.executed >= number;
    ReleaseSRWLockShared(&g_submit_lock);
    return done;
}

void gpu_queue_wait(u32 slot, u64 number) {
    if (slot >= GPU_MAX_QUEUES)
        return;
    AcquireSRWLockShared(&g_submit_lock);
    ID3D12Fence* fence = g_queues[slot].fence;
    if (fence)
        fence->AddRef();
    ReleaseSRWLockShared(&g_submit_lock);
    if (!fence)
        return;
    if (fence->GetCompletedValue() < number)
        fence->SetEventOnCompletion(number, nullptr);
    fence->Release();
}

ID3D12Fence* gpu_queue_fence(u32 slot) {
    if (slot >= GPU_MAX_QUEUES)
        return nullptr;
    AcquireSRWLockShared(&g_submit_lock);
    ID3D12Fence* fence = g_queues[slot].fence;
    ReleaseSRWLockShared(&g_submit_lock);
    return fence;
}

static BOOL CALLBACK create_tile_queue(PINIT_ONCE, void*, void**) {
    ID3D12Device13* device = gpu_device();
    D3D12_COMMAND_QUEUE_DESC desc = {g_adapter && is_nvidia(g_adapter) ? D3D12_COMMAND_LIST_TYPE_COMPUTE
                                                                       : D3D12_COMMAND_LIST_TYPE_DIRECT};
    ID3D12CommandQueue* queue = nullptr;
    if (!device || FAILED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)))) {
        LOG_E("gpu", "cannot create the tile queue; textures can't have tiles of their own");
        return TRUE;
    }
    gpu_set_name(queue, "tile mappings");
    u32 slot = gpu_queue_register(queue);
    if (slot == GPU_NO_QUEUE) {
        // Without a submission fence other queues couldn't wait for the mappings.
        LOG_E("gpu", "no queue slot for the tile queue; textures can't have tiles of their own");
        queue->Release();
        return TRUE;
    }
    AcquireSRWLockExclusive(&g_submit_lock);
    g_tile_queue = queue;
    g_tile_slot = slot;
    ReleaseSRWLockExclusive(&g_submit_lock);
    return TRUE;
}

ID3D12CommandQueue* gpu_tile_queue() {
    InitOnceExecuteOnce(&g_tile_once, create_tile_queue, nullptr, nullptr);
    return g_tile_queue;
}

u32 gpu_tile_queue_slot() {
    InitOnceExecuteOnce(&g_tile_once, create_tile_queue, nullptr, nullptr);
    return g_tile_slot;
}

static BOOL CALLBACK create_setup_queue(PINIT_ONCE, void*, void**) {
    ID3D12Device13* device = gpu_device();
    D3D12_COMMAND_QUEUE_DESC desc = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    ID3D12CommandQueue* queue = nullptr;
    if (!device || FAILED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)))) {
        LOG_E("gpu", "cannot create the setup queue");
        return TRUE;
    }
    gpu_set_name(queue, "setup");
    u32 slot = gpu_queue_register(queue);
    if (slot == GPU_NO_QUEUE) {
        LOG_E("gpu", "no queue slot for the setup queue");
        queue->Release();
        return TRUE;
    }
    gpu_queue_follow_tiles(slot);
    g_setup_queue = queue;
    g_setup_slot = slot;
    return TRUE;
}

ID3D12CommandQueue* gpu_setup_queue() {
    InitOnceExecuteOnce(&g_setup_once, create_setup_queue, nullptr, nullptr);
    return g_setup_queue;
}

u32 gpu_setup_queue_slot() {
    InitOnceExecuteOnce(&g_setup_once, create_setup_queue, nullptr, nullptr);
    return g_setup_slot;
}

void gpu_queue_follow_tiles(u32 slot) {
    if (slot >= GPU_MAX_QUEUES)
        return;
    AcquireSRWLockExclusive(&g_submit_lock);
    g_queues[slot].follows_tiles = true;
    ReleaseSRWLockExclusive(&g_submit_lock);
}

// Caller holds g_submit_lock (any mode).
static u32 slot_of(ID3D12CommandQueue* queue) {
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        if (g_queues[q].queue == queue)
            return q;
    }
    return GPU_NO_QUEUE;
}

static u32 queued_signal_home(ID3D12Fence* fence) {
    return (u32)(((u64)(uintptr_t)fence >> 4) * 0x9E3779B97F4A7C15ull >> 52) & (QUEUED_SIGNALS - 1);
}

// The entry of `fence`, or the free one where it would go. g_submit_lock held.
static QueuedSignal* queued_signal_slot(ID3D12Fence* fence) {
    u32 i = queued_signal_home(fence);
    while (g_queued_signals[i].fence && g_queued_signals[i].fence != fence)
        i = (i + 1) & (QUEUED_SIGNALS - 1);
    return &g_queued_signals[i];
}

// Whether the signal may not have run yet. Conservative: it ran once its queue finished the submission
// after it, or once another queue took the slot. g_submit_lock held.
static bool signal_pending(const QueuedSignal& s) {
    const GpuQueueSlot& q = g_queues[s.slot];
    return q.queue && q.generation == s.generation && q.fence->GetCompletedValue() < s.before;
}

// Drops the entries of signals that ran. g_submit_lock held exclusively.
static void sweep_queued_signals() {
    static QueuedSignal kept[QUEUED_SIGNALS];
    u32 count = 0;
    for (u32 i = 0; i < QUEUED_SIGNALS; i++) {
        QueuedSignal& s = g_queued_signals[i];
        if (!s.fence)
            continue;
        if (!signal_pending(s))
            s.fence->Release();
        else
            kept[count++] = s;
        s = {};
    }
    for (u32 i = 0; i < count; i++)
        *queued_signal_slot(kept[i].fence) = kept[i];
    g_queued_signal_count = count;
}

// A signal queued on slot `slot` right before its submission `before`. g_submit_lock held exclusively.
static void note_queued_signal(ID3D12Fence* fence, u64 value, u32 slot, u64 before) {
    QueuedSignal entry = {fence, value, slot, g_queues[slot].generation, before};
    QueuedSignal* s = queued_signal_slot(fence);
    if (s->fence) {
        if (value >= s->value || !signal_pending(*s))
            *s = entry; // (keeps the reference it holds)
        return;
    }
    if (g_queued_signal_count >= QUEUED_SIGNALS * 3 / 4) {
        sweep_queued_signals();
        s = queued_signal_slot(fence);
        if (g_queued_signal_count >= QUEUED_SIGNALS * 3 / 4) {
            LOG_W_ONCE("gpu", "more than %u fences with queued signals; waits on others wait for the CPU",
                       QUEUED_SIGNALS * 3 / 4);
            return;
        }
    }
    fence->AddRef();
    *s = entry;
    g_queued_signal_count++;
}

bool gpu_fence_wait_covered(ID3D12Fence* fence, u64 value) {
    if (fence->GetCompletedValue() >= value)
        return true;
    AcquireSRWLockShared(&g_submit_lock);
    const QueuedSignal* s = queued_signal_slot(fence);
    bool queued = s->fence && s->value >= value && signal_pending(*s);
    ReleaseSRWLockShared(&g_submit_lock);
    return queued;
}

// Caller holds g_submit_lock exclusively.
static void record_fence_op_locked(u32 slot, ID3D12Fence* fence, u64 value, bool is_wait) {
    if (slot == GPU_NO_QUEUE)
        return;
    GpuQueueSlot& q = g_queues[slot];
    u32 idx = q.fence_hist_next % QUEUE_FENCE_HISTORY;
    q.fence_hist[idx] = {(u64)(uintptr_t)fence, value, q.executed, is_wait};
    q.fence_hist_next++;
}

void gpu_queue_wait_on(ID3D12CommandQueue* queue, ID3D12Fence* fence, u64 value) {
    queue->Wait(fence, value);
    AcquireSRWLockExclusive(&g_submit_lock);
    record_fence_op_locked(slot_of(queue), fence, value, true);
    ReleaseSRWLockExclusive(&g_submit_lock);
}

void gpu_queue_wait_pt(ID3D12CommandQueue* queue, ID3D12Fence* fence, u64 value) {
    if (!queue || !fence || !value)
        return;
    if (fence->GetCompletedValue() >= value)
        return;
    AcquireSRWLockShared(&g_submit_lock);
    u32 slot = slot_of(queue);
    bool covered =
        slot != GPU_NO_QUEUE && g_queues[slot].pt_fence == fence && value <= g_queues[slot].pt_waited;
    ReleaseSRWLockShared(&g_submit_lock);
    if (covered)
        return;
    queue->Wait(fence, value);
    AcquireSRWLockExclusive(&g_submit_lock);
    slot = slot_of(queue);
    if (slot != GPU_NO_QUEUE) {
        if (g_queues[slot].pt_fence != fence || value > g_queues[slot].pt_waited) {
            g_queues[slot].pt_fence = fence;
            g_queues[slot].pt_waited = value;
        }
    }
    record_fence_op_locked(slot, fence, value, true);
    ReleaseSRWLockExclusive(&g_submit_lock);
}

// Under the lock, so the signal's place among the queue's submissions is the one noted. Signals of
// queues without a slot cover nothing: waits on their fences wait for the fence itself.
void gpu_queue_signal_on(ID3D12CommandQueue* queue, ID3D12Fence* fence, u64 value) {
    // The queue's exec_lock too: its submissions' driver calls run outside g_submit_lock, and the signal
    // is noted as coming before the queue's next number.
    AcquireSRWLockShared(&g_submit_lock);
    u32 slot = slot_of(queue);
    ReleaseSRWLockShared(&g_submit_lock);
    SRWLOCK* exec = slot != GPU_NO_QUEUE ? &g_queues[slot].exec_lock : nullptr;
    if (exec)
        AcquireSRWLockExclusive(exec);
    AcquireSRWLockExclusive(&g_submit_lock);
    if (exec && g_queues[slot].queue != queue)
        slot = GPU_NO_QUEUE; // the slot changed hands meanwhile: the signal covers nothing
    u64 prev = fence->GetCompletedValue();
    if (prev != UINT64_MAX && value < prev)
        LOG_W("gpu", "queue slot=%u signaled fence 0x%llx backwards: %llu -> %llu", slot,
              (unsigned long long)(uintptr_t)fence, (unsigned long long)prev, (unsigned long long)value);
    queue->Signal(fence, value);
    if (slot != GPU_NO_QUEUE) {
        note_queued_signal(fence, value, slot, g_queues[slot].executed + 1);
        record_fence_op_locked(slot, fence, value, false);
    }
    ReleaseSRWLockExclusive(&g_submit_lock);
    if (exec)
        ReleaseSRWLockExclusive(exec);
}

void gpu_set_name(ID3D12Object* object, const char* format, ...) {
    if (!g_names || !object)
        return;
    char name[128];
    va_list args;
    va_start(args, format);
    vsnprintf(name, sizeof(name), format, args);
    va_end(args);
    wchar_t wide[128];
    u32 i = 0;
    for (; name[i] && i + 1 < ARRAY_COUNT(wide); i++)
        wide[i] = (wchar_t)(u8)name[i];
    wide[i] = 0;
    object->SetName(wide);
}

static void retire_point_locked(GpuRetirePoint* out) {
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        out->after[q] = g_queues[q].queue ? g_queues[q].submitted : 0;
        out->generation[q] = g_queues[q].generation;
    }
}

void gpu_retire_batch(IUnknown* const* objects, u32 count) {
    if (!objects || !count)
        return;
    u32 non_null = 0;
    for (u32 i = 0; i < count; i++)
        non_null += objects[i] != nullptr;
    if (!non_null)
        return;
    AcquireSRWLockExclusive(&g_submit_lock);
    constexpr u32 block_size = ARRAY_COUNT(RetiredBlock::objects);
    u32 spare = 0;
    if (g_retired_blocks && g_retired_tail_open) {
        const auto& tail = g_retired[(g_retired_head + g_retired_blocks - 1) & (g_retired_capacity - 1)];
        spare = block_size - tail.end;
    }
    if (non_null > spare && !retired_ensure_locked(1 + (non_null - spare - 1) / block_size)) {
        // Out of memory: wait for the GPU rather than release something it may be using.
        ReleaseSRWLockExclusive(&g_submit_lock);
        LOG_E("gpu", "retire list full; waiting for the GPU to go idle");
        gpu_wait_idle();
        for (u32 i = 0; i < count; i++)
            if (objects[i])
                objects[i]->Release();
        return;
    }
    // Growth may have moved the tail. Snapshot only once for all new blocks.
    GpuRetirePoint point;
    if (non_null > spare)
        retire_point_locked(&point);
    u32 mask = g_retired_capacity - 1;
    RetiredBlock* tail = spare ? &g_retired[(g_retired_head + g_retired_blocks - 1) & mask] : nullptr;
    for (u32 i = 0; i < count; i++) {
        if (!objects[i])
            continue;
        if (!tail || tail->end == block_size) {
            tail = &g_retired[(g_retired_head + g_retired_blocks++) & mask];
            tail->point = point;
            tail->first = tail->end = 0;
        }
        tail->objects[tail->end++] = objects[i];
    }
    g_retired_tail_open = true;
    g_retired_count += non_null;
    IUnknown* released[64];
    u32 rel_count = 0;
    if (g_retired_count >= 1024)
        rel_count = collect_take_locked(released, ARRAY_COUNT(released));
    ReleaseSRWLockExclusive(&g_submit_lock);
    if (rel_count)
        gpu_release_completed(released, rel_count);
}

void gpu_retire(IUnknown* object) {
    if (!object)
        return;
    gpu_retire_batch(&object, 1);
}

void gpu_retire_point(GpuRetirePoint* out) {
    AcquireSRWLockShared(&g_submit_lock);
    retire_point_locked(out);
    ReleaseSRWLockShared(&g_submit_lock);
}

// A queue that left its slot since drained its work first (gpu_queue_unregister).
bool gpu_retire_point_reached(const GpuRetirePoint& point) {
    AcquireSRWLockShared(&g_submit_lock);
    bool reached = true;
    for (u32 q = 0; q < GPU_MAX_QUEUES && reached; q++) {
        const GpuQueueSlot& slot = g_queues[q];
        if (!slot.queue || slot.generation != point.generation[q] || !point.after[q])
            continue;
        // As in gpu_retire_point_wait, removal is not proof that the work completed.
        u64 completed = slot.fence->GetCompletedValue();
        reached = completed != UINT64_MAX && point.after[q] <= completed;
    }
    ReleaseSRWLockShared(&g_submit_lock);
    return reached;
}

void gpu_handed_point(GpuRetirePoint* out) {
    AcquireSRWLockShared(&g_submit_lock);
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        out->after[q] = g_queues[q].queue ? g_queues[q].handing : 0;
        out->generation[q] = g_queues[q].generation;
    }
    ReleaseSRWLockShared(&g_submit_lock);
}

void gpu_pt_writer_point(GpuRetirePoint* out) {
    AcquireSRWLockShared(&g_submit_lock);
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        out->after[q] = g_queues[q].pt_writer;
        out->generation[q] = g_queues[q].generation;
    }
    ReleaseSRWLockShared(&g_submit_lock);
}

GpuWaitResult gpu_retire_point_wait(const GpuRetirePoint& point, u64 deadline_ms) {
    // Waits without the lock, as gpu_wait_idle does; fences are held so that a queue leaving meanwhile
    // can't free one (it drains its work first, so its fence ends the wait anyway).
    ID3D12Fence* fences[GPU_MAX_QUEUES] = {};
    bool removed = false;
    AcquireSRWLockShared(&g_submit_lock);
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        const GpuQueueSlot& slot = g_queues[q];
        if (!slot.queue || slot.generation != point.generation[q] || !point.after[q])
            continue; // no queue, a drained generation, or no work at the point
        u64 completed = slot.fence->GetCompletedValue();
        if (completed == UINT64_MAX) {
            removed = true; // a removed device completes every fence to UINT64_MAX
            continue;
        }
        if (point.after[q] <= completed)
            continue;
        fences[q] = slot.fence;
        fences[q]->AddRef();
    }
    ReleaseSRWLockShared(&g_submit_lock);
    if (removed) {
        for (u32 q = 0; q < GPU_MAX_QUEUES; q++)
            if (fences[q])
                fences[q]->Release();
        return GpuWaitResult::Removed;
    }
    GpuWaitResult result = GpuWaitResult::Complete;
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        if (!fences[q])
            continue;
        if (result == GpuWaitResult::Complete)
            result = gpu_fence_wait(fences[q], point.after[q], deadline_ms);
        fences[q]->Release();
    }
    return result;
}

void gpu_wait_idle() {
    // Waits without the lock: submissions held back in a queue backlog reach their queue (taking the
    // lock) while this waits for them.
    ID3D12Fence* fences[GPU_MAX_QUEUES];
    u64 values[GPU_MAX_QUEUES];
    AcquireSRWLockShared(&g_submit_lock);
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        fences[q] = g_queues[q].queue ? g_queues[q].fence : nullptr;
        values[q] = g_queues[q].submitted;
        if (fences[q])
            fences[q]->AddRef();
    }
    ReleaseSRWLockShared(&g_submit_lock);
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        if (!fences[q])
            continue;
        if (fences[q]->GetCompletedValue() < values[q])
            fences[q]->SetEventOnCompletion(values[q], nullptr);
        fences[q]->Release();
    }
    IUnknown* released[256];
    for (;;) {
        AcquireSRWLockExclusive(&g_submit_lock);
        u32 n = collect_take_locked(released, ARRAY_COUNT(released));
        ReleaseSRWLockExclusive(&g_submit_lock);
        for (u32 i = 0; i < n; i++)
            released[i]->Release();
        if (n < ARRAY_COUNT(released))
            break;
    }
    // Objects queued for the release thread go now, on this thread; then the batch it may be releasing
    // is waited for.
    for (;;) {
        AcquireSRWLockExclusive(&g_async_rel_lock);
        u32 n = 0;
        u32 mask = g_async_rel_cap ? g_async_rel_cap - 1 : 0;
        while (g_async_rel_count && n < ARRAY_COUNT(released)) {
            released[n++] = g_async_rel_objs[g_async_rel_head];
            g_async_rel_head = (g_async_rel_head + 1) & mask;
            g_async_rel_count--;
        }
        ReleaseSRWLockExclusive(&g_async_rel_lock);
        for (u32 i = 0; i < n; i++)
            released[i]->Release();
        if (n < ARRAY_COUNT(released))
            break;
    }
    if (g_async_rel_drained && WaitForSingleObject(g_async_rel_drained, 10000) != WAIT_OBJECT_0)
        LOG_W("gpu", "the release thread is still releasing after 10 s; going on");
}

void gpu_dump_queues() {
    bool locked = TryAcquireSRWLockShared(&g_submit_lock) != 0;
    HRESULT dev_rem = g_device ? g_device->GetDeviceRemovedReason() : S_OK;
    LOG_I("gpu", "---- GPU queue state%s: tile_slot=%u tile_last=%llu retired=%u dev_removed=0x%08lx ----",
          locked ? "" : " (g_submit_lock held)", g_tile_slot, (unsigned long long)g_tile_last,
          g_retired_count, (unsigned long)dev_rem);
    for (u32 q = 0; q < GPU_MAX_QUEUES; q++) {
        const GpuQueueSlot& s = g_queues[q];
        if (!s.queue)
            continue;
        u64 comp = s.fence ? s.fence->GetCompletedValue() : 0;
        LOG_I("gpu",
              "  slot=%u submitted=%llu executed=%llu completed=%llu follows_tiles=%d tiles_waited=%llu", q,
              (unsigned long long)s.submitted, (unsigned long long)s.executed, (unsigned long long)comp,
              (int)s.follows_tiles, (unsigned long long)s.tiles_waited);
        if (comp < s.executed) {
            if (s.exec_hist_next > 0) {
                u32 ecount = s.exec_hist_next < QUEUE_EXEC_HISTORY ? s.exec_hist_next : QUEUE_EXEC_HISTORY;
                u32 estart = s.exec_hist_next - ecount;
                for (u32 k = 0; k < ecount; k++) {
                    const QueueExecOp& op = s.exec_hist[(estart + k) % QUEUE_EXEC_HISTORY];
                    if (op.number < comp || op.number > comp + 4)
                        continue;
                    LOG_I("gpu", "    [E] exec=%llu lists=%u tile_wait=%llu first=0x%llx last=0x%llx",
                          (unsigned long long)op.number, op.list_count, (unsigned long long)op.tile_wait,
                          (unsigned long long)op.first_list, (unsigned long long)op.last_list);
                    if (op.number == comp + 1) {
                        u32 bc_in = 0, bc_out = 0;
                        bool has_bc = op.bc_active && g_dred_bc_mapped;
                        if (has_bc) {
                            bc_in = g_dred_bc_mapped[op.bc_slot * 2];
                            bc_out = g_dred_bc_mapped[op.bc_slot * 2 + 1];
                            LOG_I("gpu",
                                  "      GPU breadcrumb: slot=%u expected_gen=%u in=0x%08x (gen=%u idx=%u) "
                                  "out=0x%08x (gen=%u idx=%u)",
                                  op.bc_slot, op.bc_gen, bc_in, bc_in >> 16, bc_in & 0xFFFFu, bc_out,
                                  bc_out >> 16, bc_out & 0xFFFFu);
                        }
                        if (op.first_list && TryAcquireSRWLockShared(&g_dred_markers_lock)) {
                            const DredListMarkers* dm =
                                find_dred_list((ID3D12GraphicsCommandList*)(uintptr_t)op.first_list, false);
                            if (dm) {
                                u32 show = dm->count < 8 ? dm->count : 8;
                                LOG_I("gpu", "      first_list markers (total=%u, showing first %u):", dm->count,
                                      show);
                                for (u32 m = 0; m < show; m++)
                                    LOG_I("gpu", "        #%u: %s", m, dm->entries[m]);
                                if (has_bc && (bc_in >> 16) == op.bc_gen && (bc_in & 0xFFFFu) > 0) {
                                    u32 at = (bc_in & 0xFFFFu) - 1;
                                    u32 lo = at > 4 ? at - 4 : 0;
                                    u32 hi = at + 5 < dm->count ? at + 5 : dm->count;
                                    LOG_I("gpu", "      breadcrumb window around #%u:", at);
                                    for (u32 m = lo; m < hi; m++)
                                        LOG_I("gpu", "        #%u: %s%s", m, dm->entries[m],
                                              m == at ? " <<<" : "");
                                }
                                if (dm->count > show) {
                                    char seen[16][48];
                                    u32 seen_count = 0;
                                    for (u32 m = 0; m < dm->count && seen_count < ARRAY_COUNT(seen); m++) {
                                        const char* e = dm->entries[m];
                                        const char* paren = strstr(e, " (");
                                        usize len = paren ? (usize)(paren - e) : strlen(e);
                                        if (len >= sizeof(seen[0]))
                                            len = sizeof(seen[0]) - 1;
                                        bool dup = false;
                                        for (u32 j = 0; j < seen_count; j++) {
                                            if (strlen(seen[j]) == len && memcmp(seen[j], e, len) == 0) {
                                                dup = true;
                                                break;
                                            }
                                        }
                                        if (!dup) {
                                            memcpy(seen[seen_count], e, len);
                                            seen[seen_count][len] = 0;
                                            LOG_I("gpu", "        unique[%u] first@#%u: %s", seen_count, m, e);
                                            seen_count++;
                                        }
                                    }
                                    u32 tail_start = dm->count > 4 ? dm->count - 4 : show;
                                    if (tail_start < show)
                                        tail_start = show;
                                    for (u32 m = tail_start; m < dm->count; m++)
                                        LOG_I("gpu", "        tail #%u: %s", m, dm->entries[m]);
                                }
                            }
                            if (op.list_count > 1 && op.last_list && op.last_list != op.first_list) {
                                const DredListMarkers* dm_last =
                                    find_dred_list((ID3D12GraphicsCommandList*)(uintptr_t)op.last_list, false);
                                if (dm_last) {
                                    u32 lshow = dm_last->count < 4 ? dm_last->count : 4;
                                    LOG_I("gpu", "      last_list markers (total=%u, showing %u):", dm_last->count,
                                          lshow);
                                    for (u32 m = 0; m < lshow; m++)
                                        LOG_I("gpu", "        #%u: %s", m, dm_last->entries[m]);
                                }
                            }
                            ReleaseSRWLockShared(&g_dred_markers_lock);
                        }
                    }
                }
            }
            if (s.fence_hist_next > 0) {
                u32 count = s.fence_hist_next < QUEUE_FENCE_HISTORY ? s.fence_hist_next : QUEUE_FENCE_HISTORY;
                u32 start = s.fence_hist_next - count;
                for (u32 k = 0; k < count; k++) {
                    const QueueFenceOp& op = s.fence_hist[(start + k) % QUEUE_FENCE_HISTORY];
                    if (op.after_exec + 1 < comp)
                        continue;
                    LOG_I("gpu", "    [%c] fence=0x%llx val=%llu after_exec=%llu", op.is_wait ? 'W' : 'S',
                          (unsigned long long)op.fence_ptr, (unsigned long long)op.value,
                          (unsigned long long)op.after_exec);
                }
            }
        }
    }
    if (locked) {
        u32 interesting = 0;
        for (u32 i = 0; i < QUEUED_SIGNALS; i++) {
            const QueuedSignal& s = g_queued_signals[i];
            if (!s.fence)
                continue;
            bool pend = signal_pending(s);
            u64 fcomp = s.fence->GetCompletedValue();
            if (pend || fcomp < s.value) {
                LOG_I("gpu",
                      "  queued_sig fence=0x%llx val=%llu completed=%llu slot=%u before=%llu pending=%d",
                      (unsigned long long)(uintptr_t)s.fence, (unsigned long long)s.value,
                      (unsigned long long)fcomp, s.slot, (unsigned long long)s.before, (int)pend);
                interesting++;
            }
        }
        LOG_I("gpu", "  queued_signals total=%u interesting=%u", g_queued_signal_count, interesting);
        ReleaseSRWLockShared(&g_submit_lock);
    }
}
