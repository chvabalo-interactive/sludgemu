// The console's acceleration structure builder (XboxBvhBuilder.dll). Titles ship it, but it writes
// the console GPU's own BVH format, which desktop GPUs can't trace, so the class is replaced: the desktop
// driver's DXR sizes and builds the structures, each in desktop memory of its own (gpu/rt_structures.h)
// for the title address the title builds it at. Title shaders' ray queries are lifted onto desktop ones
// (shader/translate_rt.h), which find the desktop structures by title address through the address
// directory.
//
// Sizes reported to the title are the desktop driver's. Postbuild information reports a structure's
// largest size: compacted copies get as much title memory as the structure, and are clones on desktop.
//
// Title code reads what a hit names from console nodes the traversal left pointers to; builds write
// stand-ins for them (see SHADER_RT_NODE_BYTES in shader/translate.h): a top-level structure's into its
// title memory, which reported sizes make room for, a bottom-level structure's into memory of their own.
//
// The console builder takes geometry DXR doesn't: index buffers of R16_TYPELESS hold clustered triangles,
// vertex buffers of R32G32_FLOAT quantized positions after a header, and bit 15 of a vertex stride flips
// clustered triangles (the stride is its low 15 bits). The index and vertex passes decode them
// (gpu/shaders/rt_indices.hlsl, rt_vertices.hlsl) into what the desktop build reads.

#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "gpu/page_tables.h"
#include "gpu/address_directory.h"
#include "gpu/pix_events.h"
#include "gpu/rt_structures.h"
#include "hle/d3d12/allocator_scratch.h"
#include "hle/d3d12/command_list.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/hle.h"
#include "shader/translate.h"

// Build flags desktop DXR knows; the console adds one for dehydrated (serialized) structures.
#define DESKTOP_BUILD_FLAGS          0x3Fu
#define CONSOLE_BUILD_FLAG_DEHYDRATE 0x40000000u

#define INSTANCE_DESC_BYTES 64u

// The console builder's own geometry (see the top of the file).
#define CONSOLE_INDEX_CLUSTERS   DXGI_FORMAT_R16_TYPELESS
#define CONSOLE_VERTEX_QUANTIZED DXGI_FORMAT_R32G32_FLOAT
#define CONSOLE_STRIDE_MASK      0x7FFFu
#define CONSOLE_STRIDE_FLIP      0x8000u
#define QUANTIZED_HEADER_BYTES   32u
// Clustered index buffers: a 12-byte header, then at most a 16-byte cluster per triangle (each has one at
// least), a dword per triangle and three 16-bit indices per triangle at most.
#define CLUSTERED_BYTES(triangles) (12 + 26ull * (triangles))

// The title allocates the object (24 bytes) and runs our constructor on it; only we read it.
struct BvhBuilder {
    ID3D12Device13* device; // nullptr if the GPU has no DXR
    bool morton_64;         // a build quality hint for the console builder
};
static_assert(sizeof(BvhBuilder) <= 24, "XboxBvhBuilder objects are 24 bytes");

static BvhBuilder* bvh_construct(BvhBuilder* self, ConsoleDevice* device, bool) {
    self->device = nullptr;
    self->morton_64 = false;
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5 = {};
    if (device &&
        SUCCEEDED(device->desktop->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof(o5))) &&
        o5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1)
        self->device = device->desktop;
    else
        LOG_W("d3d12", "the GPU has no DXR 1.1; acceleration structures get placeholder sizes and rays miss");
    return self;
}

static void bvh_destruct(BvhBuilder*) {}

static void bvh_set_64bit_morton_codes(BvhBuilder* self, bool enable) {
    self->morton_64 = enable;
}

// Bytes a vertex of `format` takes (formats DXR takes for positions).
static u32 vertex_bytes(DXGI_FORMAT format) {
    switch (format) {
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R16G16B16A16_UNORM:
        return 8;
    case DXGI_FORMAT_R16G16_FLOAT:
    case DXGI_FORMAT_R16G16_SNORM:
    case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
    case DXGI_FORMAT_R8G8B8A8_SNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
        return 4;
    case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R8G8_UNORM:
        return 2;
    default:
        return 12;
    }
}

// Title memory a build reads, as the desktop address of `bytes` at `address`; false (logged once) if it
// isn't GPU-visible.
static bool input_address(ConsoleCommandList* list, u64* address, u64 bytes, u64* window = nullptr) {
    if (window)
        *window = 0;
    if (!*address || !bytes)
        return true;
    GpuAddress a;
    if (!list_translate_gpu(list, *address, bytes, GPU_READ, &a, true)) {
        LOG_W_ONCE("d3d12",
                   "acceleration structure build input at 0x%llx (%llu bytes) is not GPU-visible; the "
                   "structure is not built",
                   (unsigned long long)*address, (unsigned long long)bytes);
        return false;
    }
    *address = a.desktop_address;
    // A batch must fit the shader's 32-bit byte offsets within one resource. Never infer
    // common ownership from adjacent GPU addresses or extend any input's pinned range.
    if (window && a.permanent && a.buffer && bytes - 1 <= UINT32_MAX - (u32)a.offset)
        *window = a.desktop_address - (u32)a.offset;
    if (!a.permanent && a.buffer)
        a.buffer->Release();
    return true;
}

// Geometry `i` of console bottom-level build inputs.
static const D3D12_RAYTRACING_GEOMETRY_DESC&
console_geometry(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs, u32 i) {
    return inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY ? inputs.pGeometryDescs[i]
                                                             : *inputs.ppGeometryDescs[i];
}

// A conversion names its own geometry, an earlier shared conversion, or no copy.
static constexpr u32 DIRECT = UINT32_MAX;
struct GeometryPlan {
    u64 index_window, vertex_window;
    u32 vertex, index;
    u32 vertex_count; // longest prefix at the owner; never changes a geometry's own index bounds
    RtVertexKind kind;
    RtIndexKind indices;
    bool flip, batch_vertices;
};

// Desktop inputs of console build inputs, geometries in one array: clustered indices stand as the 32-bit
// ones the index pass makes of them, strides lose the console's flag bit; with `translate`, the geometries'
// title addresses made desktop ones (top-level inputs keep theirs: the instance pass reads them), quantized
// vertex buffers' covering their header. `out`'s geometries are malloc'd (free them). False if an address
// can't be translated or without memory.
static bool desktop_inputs(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS* inputs, bool translate,
                           ConsoleCommandList* list,
                           D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS* out,
                           D3D12_RAYTRACING_GEOMETRY_DESC** geometries) {
    *out = *inputs;
    *geometries = nullptr;
    out->Flags = (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS)(inputs->Flags & DESKTOP_BUILD_FLAGS);
    if (inputs->Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL || !inputs->NumDescs)
        return true;
    D3D12_RAYTRACING_GEOMETRY_DESC* g =
        (D3D12_RAYTRACING_GEOMETRY_DESC*)malloc(inputs->NumDescs *
                                                (sizeof(*g) + (translate ? sizeof(GeometryPlan) : 0)));
    if (!g)
        return false;
    bool ok = true;
    for (u32 i = 0; i < inputs->NumDescs && ok; i++) {
        D3D12_RAYTRACING_GEOMETRY_DESC& d = g[i];
        d = console_geometry(*inputs, i);
        if (d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) {
            D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC& t = d.Triangles;
            bool clusters = t.IndexFormat == CONSOLE_INDEX_CLUSTERS;
            if (clusters)
                t.IndexFormat = DXGI_FORMAT_R32_UINT;
            t.VertexBuffer.StrideInBytes &= CONSOLE_STRIDE_MASK;
            if (!translate)
                continue;
            u64 header = t.VertexFormat == CONSOLE_VERTEX_QUANTIZED ? QUANTIZED_HEADER_BYTES : 0;
            u64 vertices = t.VertexCount ? header + (u64)(t.VertexCount - 1) * t.VertexBuffer.StrideInBytes +
                                               vertex_bytes(t.VertexFormat)
                                         : 0;
            u64 indices = t.IndexFormat == DXGI_FORMAT_UNKNOWN ? 0
                          : clusters ? CLUSTERED_BYTES(t.IndexCount / 3)
                                     : (u64)t.IndexCount * (t.IndexFormat == DXGI_FORMAT_R16_UINT ? 2 : 4);
            if (vertices && t.VertexBuffer.StartAddress)
                t.VertexBuffer.StartAddress -= header;
            auto& p = ((GeometryPlan*)(g + inputs->NumDescs))[i];
            u64 transform_window = 0;
            ok = input_address(list, &t.VertexBuffer.StartAddress, vertices, &p.vertex_window) &&
                 input_address(list, &t.IndexBuffer, indices, &p.index_window) &&
                 input_address(list, &t.Transform3x4, 48, p.vertex_window ? &transform_window : nullptr);
            if (t.Transform3x4 && transform_window != p.vertex_window)
                p.vertex_window = 0;
            if (vertices && t.VertexBuffer.StartAddress)
                t.VertexBuffer.StartAddress += header;
        } else if (translate) {
            D3D12_RAYTRACING_GEOMETRY_AABBS_DESC& a = d.AABBs;
            u64 bytes = a.AABBCount
                            ? (u64)(a.AABBCount - 1) * a.AABBs.StrideInBytes + sizeof(D3D12_RAYTRACING_AABB)
                            : 0;
            ok = input_address(list, &a.AABBs.StartAddress, bytes);
        }
    }
    if (!ok) {
        free(g);
        return false;
    }
    out->DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    out->pGeometryDescs = g;
    *geometries = g;
    return true;
}

// Triangles of console triangle geometry `t`.
static u32 triangle_count(const D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC& t) {
    return (t.IndexFormat != DXGI_FORMAT_UNKNOWN ? t.IndexCount : t.VertexCount) / 3;
}

// The node index of a bottom-level structure's first triangle node: past the header node and the geometry
// table (a dword per geometry).
static u32 first_leaf_node(u32 geometries) {
    return 1 + (geometries * 4 + SHADER_RT_NODE_BYTES - 1) / SHADER_RT_NODE_BYTES;
}

// Title memory the stand-in nodes of a structure of console `inputs` take, rounded to the structure
// alignment.
static u64 node_bytes(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs) {
    u64 bytes;
    if (inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL) {
        bytes = ((u64)inputs.NumDescs + 1) * SHADER_RT_INSTANCE_NODE_BYTES; // the header, then the instances
    } else {
        u64 nodes = first_leaf_node(inputs.NumDescs);
        for (u32 g = 0; g < inputs.NumDescs; g++) {
            const D3D12_RAYTRACING_GEOMETRY_DESC& d = console_geometry(inputs, g);
            if (d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES)
                nodes += triangle_count(d.Triangles);
        }
        bytes = nodes * SHADER_RT_NODE_BYTES;
    }
    const u64 a = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT;
    return (bytes + a - 1) & ~(a - 1);
}

static void prebuild_info(const BvhBuilder* self,
                          const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS* inputs,
                          D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO* info) {
    if (inputs->Flags & CONSOLE_BUILD_FLAG_DEHYDRATE)
        LOG_W_ONCE("d3d12", "dehydrated acceleration structures are sized as ordinary ones");
    if (!self->device) {
        // Something the title can allocate; nothing will be built in it.
        *info = {D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT,
                 D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT,
                 D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT};
        return;
    }
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS d;
    D3D12_RAYTRACING_GEOMETRY_DESC* geometries;
    if (!desktop_inputs(inputs, false, nullptr, &d, &geometries)) {
        *info = {};
        return;
    }
    self->device->GetRaytracingAccelerationStructurePrebuildInfo(&d, info);
    free(geometries);
    // A top-level structure's title memory holds its stand-in nodes (bottom-level ones have memory of their
    // own).
    u64 nodes =
        inputs->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL ? node_bytes(*inputs) : 0;
    if (info->ResultDataMaxSizeInBytes < nodes)
        info->ResultDataMaxSizeInBytes = nodes;
}

static void bvh_get_prebuild_info(BvhBuilder* self,
                                  const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS* inputs,
                                  const void* extra_options,
                                  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO* info) {
    (void)extra_options; // console builder tuning
    if (!inputs || !info)
        return;
    prebuild_info(self, inputs, info);
}

// Translates the title memory a top-level structure's stand-in nodes are written to by our passes, which
// note what they write for eager units (list_note_written_at).
static bool translate_nodes(ConsoleCommandList* list, u64 address, u64 bytes, u64* desktop) {
    PtTrackedWrites tracked_writes;
    return list_translate_gpu_address(list, address, bytes, GPU_WRITE, desktop);
}

// Writes a 64-bit value to title GPU memory from the list, in order with its other work, as the list's
// own immediate writes do (command_list_work.cpp write_values): routed like any GPU access and translated
// for writing, then also written to title memory through a window, which the title's CPU reads.
static void write_u64(ConsoleCommandList* list, u64 address, u64 value) {
    list_end_indirect_batch(list); // a write like the list's own (see list_execute_indirect)
    u64 desktop, coherent = 0;
    bool translated;
    {
        PtTrackedWrites tracked_writes; // title memory gets the value too (eager units need no note)
        translated = list_translate_gpu_address(list, address, sizeof(u64), GPU_WRITE, &desktop, true);
    }
    if (!translated) {
        LOG_W_ONCE("d3d12", "acceleration structure postbuild info at 0x%llx is not GPU-visible; dropped",
                   address);
        return;
    }
    bool windowed = console_translate_coherent(address, sizeof(u64), &coherent);
    if (!windowed)
        gpu_page_tables_note_untracked(address, sizeof(u64));
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[4] = {{desktop, (u32)value},
                                                      {desktop + 4, (u32)(value >> 32)},
                                                      {coherent, (u32)value},
                                                      {coherent + 4, (u32)(value >> 32)}};
    list->desktop->WriteBufferImmediate(windowed && coherent != desktop ? 4 : 2, params, nullptr);
}

// The postbuild information a build would report. Without a build, the structure's size is its
// largest: compaction can't shrink it, and serializing it takes its whole size.
static void write_postbuild_info(ConsoleCommandList* list,
                                 const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC& d,
                                 u64 size) {
    switch (d.InfoType) {
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE:
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE:
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TOOLS_VISUALIZATION:
        write_u64(list, d.DestBuffer, size);
        break;
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION:
        write_u64(list, d.DestBuffer, size);
        write_u64(list, d.DestBuffer + 8, 0); // bottom-level structure pointers
        break;
    default:
        LOG_W_ONCE("d3d12", "acceleration structure postbuild info type %d not supported", d.InfoType);
        break;
    }
}

struct ConsoleBatchedBuildDesc {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc;
    u32 postbuild_count;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild;
    u64 extra_options_size;
    const void* extra_options;
};
static_assert(sizeof(ConsoleBatchedBuildDesc) == 80, "console batched build description layout");

// A desktop structure the recording builds, copies into or drops (see ListRecording::BuiltStructure).
// Takes over both leases. The note is indispensable — the build or copy is already recorded naming
// their ranges, so losing it cannot be shrugged off — hence FATAL on OOM, like Array growth itself.
static void note_structure(ConsoleCommandList* list, u64 address, u64 location, u64 nodes, bool top,
                           u32 old_view, RtLease lease, RtLease source_lease) {
    if (list->work->built_structure_count == list->work->built_structure_capacity) {
        u32 capacity = list->work->built_structure_capacity ? list->work->built_structure_capacity * 2 : 16;
        void* grown = realloc(list->work->built_structures, capacity * sizeof(*list->work->built_structures));
        if (!grown)
            FATAL("out of memory noting an acceleration structure build");
        list->work->built_structures = (ListRecording::BuiltStructure*)grown;
        list->work->built_structure_capacity = capacity;
    }
    list->work->built_structures[list->work->built_structure_count++] = {
        address, location, nodes, old_view, top, lease, source_lease};
}

// Top-level structures a target dropped from the directory's table (rt_structure_target).
static void note_dropped(ConsoleCommandList* list, const RtDroppedTops& dropped) {
    for (u32 i = 0; i < dropped.count; i++)
        note_structure(list, dropped.address[i], 0, 0, true, dropped.view[i], rt_lease_none(),
                       rt_lease_none());
}

// Top-level structure `address` traces the desktop structure at `location` from this point of the list on
// (after the work recorded before is done).
static void name_structure(ConsoleCommandList* list, u64 address, u64 location, u64 nodes, RtLease lease,
                           RtLease source_lease) {
    u32 old_view = gpu_directory_record_structure(list->desktop, address, location);
    note_structure(list, address, location, nodes, true, old_view, lease, source_lease);
}

static void global_barrier(ConsoleCommandList* list, D3D12_BARRIER_SYNC sync_before,
                           D3D12_BARRIER_SYNC sync_after, D3D12_BARRIER_ACCESS access_before,
                           D3D12_BARRIER_ACCESS access_after) {
    D3D12_GLOBAL_BARRIER g = {sync_before, sync_after, access_before, access_after};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_GLOBAL, 1};
    group.pGlobalBarriers = &g;
    list->desktop->Barrier(1, &group);
}

// Title work before a build or copy wrote what it reads (title barriers order title work, which desktop work
// of ours isn't part of), and earlier builds the structures it reads or writes.
static void barrier_before(ConsoleCommandList* list) {
    global_barrier(list, D3D12_BARRIER_SYNC_ALL,
                   D3D12_BARRIER_SYNC_COMPUTE_SHADING |
                       D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE |
                       D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                   D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST |
                       D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                   D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS |
                       D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ |
                       D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE);
}

// Later work (title shaders tracing rays, builds reading these structures) sees what the builds wrote, and
// title code the stand-in nodes.
static void barrier_after(ConsoleCommandList* list) {
    global_barrier(
        list,
        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE |
            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE |
            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ |
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE |
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
}

// `bytes` of the allocator's unordered access memory at `alignment` (a power of two): a desktop address.
static bool scratch(ConsoleCommandList* list, u64 bytes, u64 alignment, u64* address) {
    ID3D12Resource* buffer;
    u64 offset;
    // Allocator offsets and resource bases already meet the input passes' alignment.
    u64 padding = alignment > ALLOCATOR_SCRATCH_ALIGNMENT ? alignment - ALLOCATOR_SCRATCH_ALIGNMENT : 0;
    if (!console_allocator_scratch(list->allocator, bytes + padding, &buffer, &offset))
        return false;
    *address = (buffer->GetGPUVirtualAddress() + offset + alignment - 1) & ~(alignment - 1);
    return true;
}

// A build made ready for the desktop: its inputs translated, its destination and scratch memory ours.
struct PreparedBuild {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc;
    D3D12_RAYTRACING_GEOMETRY_DESC* geometries; // malloc'd
    u64 address;                                // the title structure
    u64 nodes;       // bottom-level: desktop address of its stand-in nodes (0: none)
    u64 nodes_title; // and their title GPU address
    u64 packed;      // common base of converted geometry, or 0 for separate allocations/direct inputs
    u64 reported;    // prebuild result for the title, before desktop-only conversions
    u32 ordinal;
    u32 leaf_groups;
    bool top;
    bool move;            // built to be moved into memory of its compacted size (RtMove)
    RtLease lease;        // pinned destination ranges, handed to the list's BuiltStructure at record time
    RtLease source_lease; // pinned update-source ranges (none: built afresh, or source is the destination)
};

static u64 copy_bytes(u32 count) {
    return ALIGN_UP((u64)count * 12, 16);
}

// Only a build's own inputs are immutable through all its conversions. Never retain a translated
// address or scratch copy across calls, lists or replays. A collision just costs another conversion.
static bool prepare_triangles(ConsoleCommandList* list,
                              const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& in,
                              PreparedBuild* out, bool* pass_ran, bool* changed) {
    auto* geometries = out->geometries;
    auto* plan = (GeometryPlan*)(geometries + in.NumDescs);
    u32 vertices[32] = {}, indices[32] = {};
    auto slot = [](u64 address) { return (u32)((address >> 2) * 0x9E3779B9u) >> 27; };
    u64 bytes = 0, last_window = 0;
    u32 index_groups = 0;
    bool batch_indices = false;
    u32 vertex_groups = 0, last_vertex = DIRECT;
    // Large conversions already amortize a standalone dispatch; don't expand them into upload rows.
    constexpr u32 max_batch_vertices = 256;
    bool packed = true;
    // Updates must keep the original DXR formats, even when alignment or transforms change.
    bool fixed = !(in.Flags & (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                               D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE));
    for (u32 i = 0; i < in.NumDescs; i++) {
        if (geometries[i].Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES)
            continue;
        auto& t = geometries[i].Triangles;
        GeometryPlan& p = plan[i];
        p.vertex = p.index = DIRECT;
        p.batch_vertices = false;
        if (t.VertexCount) {
            switch (t.VertexFormat) {
            case DXGI_FORMAT_R32G32B32_FLOAT: p.kind = RT_VERTEX_FLOAT3; break;
            case CONSOLE_VERTEX_QUANTIZED: p.kind = RT_VERTEX_QUANTIZED; break;
            case DXGI_FORMAT_R16G16B16A16_FLOAT: p.kind = RT_VERTEX_HALF4; break;
            case DXGI_FORMAT_R16G16_FLOAT: p.kind = RT_VERTEX_HALF2; break;
            case DXGI_FORMAT_R16G16B16A16_SNORM: p.kind = RT_VERTEX_SNORM4; break;
            case DXGI_FORMAT_R16G16_SNORM: p.kind = RT_VERTEX_SNORM2; break;
            default:
                LOG_W_ONCE("d3d12", "unsupported acceleration structure vertex format %d; geometry omitted",
                           t.VertexFormat);
                t.VertexCount = 0;
                *changed = true;
                break;
            }
        }
        if (!t.VertexCount) {
            if (t.IndexFormat != DXGI_FORMAT_UNKNOWN) {
                t.IndexBuffer = 0;
                t.IndexFormat = DXGI_FORMAT_UNKNOWN;
                t.IndexCount = 0;
                *changed = true;
            }
            continue;
        }
        const auto& v = t.VertexBuffer;
        // SNORM is finite by construction. The direct leaf reader takes tightly packed dwords.
        if (fixed && v.StartAddress && !t.Transform3x4 && !(v.StartAddress & 3) &&
            ((p.kind == RT_VERTEX_SNORM4 && v.StrideInBytes == 8) ||
             (p.kind == RT_VERTEX_SNORM2 && v.StrideInBytes == 4))) {
            packed = false;
        } else {
            u32& prev = vertices[slot(v.StartAddress)];
            p.vertex = i;
            if (prev) {
                const auto& a = geometries[prev - 1].Triangles;
                if (a.VertexBuffer.StartAddress == v.StartAddress &&
                    a.VertexBuffer.StrideInBytes == v.StrideInBytes && a.VertexFormat == t.VertexFormat &&
                    a.Transform3x4 == t.Transform3x4)
                    p.vertex = prev - 1;
            }
            // Conversion is pointwise. Share the longest independently translated span, including
            // its window proof, even when a shorter view came first. DXR still sees each original count.
            if (p.vertex == i) {
                prev = i + 1;
                p.vertex_count = t.VertexCount;
                bytes += copy_bytes(t.VertexCount);
            } else {
                auto& owner = plan[p.vertex];
                if (t.VertexCount > owner.vertex_count) {
                    bytes += copy_bytes(t.VertexCount) - copy_bytes(owner.vertex_count);
                    owner.vertex_count = t.VertexCount;
                    owner.vertex_window = p.vertex_window;
                }
            }
            *changed |= t.VertexFormat != DXGI_FORMAT_R32G32B32_FLOAT || v.StrideInBytes != 12 ||
                        t.Transform3x4 != 0 || !v.StartAddress;
        }
        u32 triangles = triangle_count(t);
        out->leaf_groups += (triangles + 63) / 64;
        if (!t.IndexBuffer || t.IndexFormat == DXGI_FORMAT_UNKNOWN)
            continue;
        const auto& c = console_geometry(in, i).Triangles;
        p.indices = c.IndexFormat == CONSOLE_INDEX_CLUSTERS ? RT_INDEX_CLUSTERS
                    : t.IndexFormat == DXGI_FORMAT_R32_UINT ? RT_INDEX_32 : RT_INDEX_16;
        p.flip = p.indices == RT_INDEX_CLUSTERS && (c.VertexBuffer.StrideInBytes & CONSOLE_STRIDE_FLIP);
        // Every possible 16-bit index is in range. Require whole dwords for the leaf reader.
        if (fixed && t.IndexFormat == DXGI_FORMAT_R16_UINT && t.VertexCount >= 65536 &&
            !(t.IndexBuffer & 3) && t.IndexCount && t.IndexCount % 6 == 0) {
            packed = false;
            continue;
        }
        u32& prev = indices[slot(t.IndexBuffer)];
        p.index = i;
        if (prev) {
            const auto& a = geometries[prev - 1].Triangles;
            if (a.IndexBuffer == t.IndexBuffer && a.IndexCount == t.IndexCount &&
                a.VertexCount == t.VertexCount && plan[prev - 1].indices == p.indices &&
                plan[prev - 1].flip == p.flip)
                p.index = prev - 1;
        }
        if (p.index == i) {
            prev = i + 1;
            bytes += copy_bytes(t.IndexCount / 3 ? t.IndexCount / 3 : 1);
            if (triangles) {
                batch_indices |= p.index_window && p.index_window == last_window;
                last_window = p.index_window;
                index_groups += (triangles + 63) / 64;
            }
        }
        *changed |= t.IndexFormat != DXGI_FORMAT_R32_UINT || t.IndexCount % 3 != 0;
    }

    // One reservation for the whole BLAS. Don't force dedicated oversized resources or require
    // contiguous room where the allocator could satisfy the individual requests instead.
    u64 next = 0;
    if (bytes && bytes <= ALLOCATOR_SCRATCH_BLOCK_BYTES && scratch(list, bytes, 16, &next))
        out->packed = packed ? next : 0;
    // Match the leaf pass's allocator lifetime: table and scratch survive every replay;
    // each dispatch reads the current index data, not a CPU copy of the input.
    RtIndexRow* rows = nullptr;
    u64 table = 0, index_dst = next;
    u32 row = 0;
    if (next && batch_indices && index_groups <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION) {
        ID3D12Resource* buffer;
        u64 offset;
        u8* cpu;
        if (console_allocator_upload(list->allocator, index_groups * sizeof(RtIndexRow), 16, &cpu, &buffer,
                                     &offset)) {
            rows = (RtIndexRow*)cpu;
            table = buffer->GetGPUVirtualAddress() + offset;
        }
    }
    auto reserve = [&](u32 n, u64* dst) {
        if (!next)
            return scratch(list, copy_bytes(n), 16, dst);
        *dst = next;
        next += copy_bytes(n);
        return true;
    };
    // A build may span multiple page-table segments. Close a run at a resource boundary,
    // keeping distinct upload rows for each dispatch even when the list is replayed.
    u64 window = 0;
    u32 first_row = 0;
    auto flush_indices = [&]() {
        if (first_row == row)
            return true;
        bool ok = rt_indices_batch(list->desktop, window, index_dst, table + first_row * sizeof(RtIndexRow),
                                   row - first_row);
        first_row = row;
        return ok;
    };
    for (u32 i = 0; i < in.NumDescs; i++) {
        if (geometries[i].Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES)
            continue;
        auto& p = plan[i];
        // The shared counts are final now. Only runs of at least two copies justify an upload.
        if (next && p.vertex == i) {
            if (p.vertex_window && p.vertex_count <= max_batch_vertices) {
                if (last_vertex != DIRECT && p.vertex_window == plan[last_vertex].vertex_window) {
                    auto& last = plan[last_vertex];
                    if (!last.batch_vertices) {
                        last.batch_vertices = true;
                        vertex_groups += (last.vertex_count + 63) / 64;
                    }
                    p.batch_vertices = true;
                    vertex_groups += (p.vertex_count + 63) / 64;
                }
                last_vertex = i;
            } else {
                last_vertex = DIRECT;
            }
        }
        if (p.index == DIRECT)
            continue;
        auto& t = geometries[i].Triangles;
        u32 triangles = t.IndexCount / 3;
        if (p.index == i) {
            u64 copy;
            if (!reserve(triangles ? triangles : 1, &copy))
                return false;
            if (rows && triangles && p.index_window != window) {
                if (!flush_indices())
                    return false;
                window = p.index_window;
            }
            if (rows && p.index_window) {
                for (u32 at = 0; at < triangles; at += 64)
                    rows[row++] = {triangles, t.VertexCount, p.indices, (u32)(t.IndexBuffer - window),
                                   p.flip, (u32)(copy - index_dst), at};
            } else if (!rt_indices_record(list->desktop, t.IndexBuffer, p.indices, p.flip, triangles,
                                          t.VertexCount, copy)) {
                return false;
            }
            t.IndexBuffer = copy;
            *pass_ran |= triangles != 0;
        } else {
            t.IndexBuffer = geometries[p.index].Triangles.IndexBuffer;
        }
        t.IndexFormat = DXGI_FORMAT_R32_UINT;
        t.IndexCount = triangles * 3;
    }
    if (!flush_indices())
        return false;

    RtVertexRow* vertex_rows = nullptr;
    u64 vertex_table = 0, vertex_dst = next;
    if (next && vertex_groups && vertex_groups <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION) {
        ID3D12Resource* buffer;
        u64 offset;
        u8* cpu;
        if (console_allocator_upload(list->allocator, vertex_groups * sizeof(RtVertexRow), 16, &cpu,
                                     &buffer, &offset)) {
            vertex_rows = (RtVertexRow*)cpu;
            vertex_table = buffer->GetGPUVirtualAddress() + offset;
        }
    }
    window = 0;
    first_row = row = 0;
    auto flush_vertices = [&]() {
        if (first_row == row)
            return true;
        bool ok = rt_vertices_batch(list->desktop, window, vertex_dst,
                                    vertex_table + first_row * sizeof(RtVertexRow), row - first_row);
        first_row = row;
        return ok;
    };
    for (u32 i = 0; i < in.NumDescs; i++) {
        if (geometries[i].Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES || plan[i].vertex == DIRECT)
            continue;
        auto& t = geometries[i].Triangles;
        const auto& p = plan[i];
        if (p.vertex == i) {
            u64 copy, src = t.VertexBuffer.StartAddress;
            if (p.kind == RT_VERTEX_QUANTIZED)
                src -= QUANTIZED_HEADER_BYTES;
            if (!reserve(p.vertex_count, &copy))
                return false;
            u32 stride = (u32)t.VertexBuffer.StrideInBytes;
            if (vertex_rows && p.batch_vertices) {
                if (p.vertex_window != window) {
                    if (!flush_vertices())
                        return false;
                    window = p.vertex_window;
                }
                u32 transform = t.Transform3x4 ? (u32)(t.Transform3x4 - window) : UINT32_MAX;
                for (u32 at = 0; at < p.vertex_count; at += 64)
                    vertex_rows[row++] = {p.vertex_count, stride, p.kind, (u32)(src - window), transform,
                                          (u32)(copy - vertex_dst), at};
            } else if (!flush_vertices() || !rt_vertices_record(list->desktop, src, stride, p.kind,
                                                               p.vertex_count, t.Transform3x4, copy)) {
                return false;
            }
            t.VertexBuffer.StartAddress = copy;
            *pass_ran = true;
        } else {
            t.VertexBuffer.StartAddress = geometries[p.vertex].Triangles.VertexBuffer.StartAddress;
        }
        t.VertexBuffer.StrideInBytes = 12;
        t.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        t.Transform3x4 = 0;
    }
    return flush_vertices();
}

// Prepares the build of title structure `b.DestAccelerationStructureData`; for a top-level one, records
// the copy of its instance descriptions (setting `*pass_ran`). A rehydration (`rehydrate`) builds into the
// console structure the title loaded there, of `console_bytes` (0 if unknown). False (logged once) if it
// can't be built.
static bool prepare_build(BvhBuilder* self, ConsoleCommandList* list,
                          const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& b, bool rehydrate,
                          u64 console_bytes, ConsoleCommandList::BuildScratch& slot, PreparedBuild* out,
                          bool* pass_ran) {
    const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& in = b.Inputs;
    bool top = in.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    if (top && in.NumDescs && in.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY) {
        LOG_W_ONCE("d3d12",
                   "top-level acceleration structures from arrays of instance pointers are not built");
        return false;
    }
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& d = out->desc;
    memset(&d, 0, sizeof(d));
    if (!desktop_inputs(&in, true, list, &d.Inputs, &out->geometries))
        return false;
    out->packed = 0;
    out->leaf_groups = 0;
    u64 nodes = 0, nodes_bytes = node_bytes(in);
    // Prebuild may inspect every CPU field, but GPU addresses only for nullness. Query the
    // translated, unconverted description once, before mutating it for the desktop build.
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info = {};
    if (!rehydrate)
        self->device->GetRaytracingAccelerationStructurePrebuildInfo(&d.Inputs, &info);
    out->reported = rehydrate ? console_bytes : info.ResultDataMaxSizeInBytes;
    if (!rehydrate && top && out->reported < nodes_bytes)
        out->reported = nodes_bytes;
    bool changed = false;
    if (!top && in.NumDescs && !prepare_triangles(list, in, out, pass_ran, &changed)) {
        free(out->geometries);
        return false;
    }
    bool update = (d.Inputs.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE) != 0;
    // An update must retain the source's compaction flag, even on its last update.
    out->move = !top && !update &&
                !(d.Inputs.Flags & (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION));
    if (out->move)
        d.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
    // DXR reports zero update scratch without ALLOW_UPDATE. A final update may drop that flag,
    // but still needs the scratch of the original updateable build. Keep the actual update flags.
    const bool final_update =
        update && !(d.Inputs.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE);
    if (final_update) {
        auto original = d.Inputs;
        original.Flags &= ~D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        original.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        self->device->GetRaytracingAccelerationStructurePrebuildInfo(&original, &info);
    } else if (rehydrate || changed || out->move) {
        self->device->GetRaytracingAccelerationStructurePrebuildInfo(&d.Inputs, &info);
    }
    // An update reads the structure it updates: the desktop one of its source (the destination itself where
    // there is none), as large as the build needs. Otherwise it is built afresh.
    u64 source_address = b.SourceAccelerationStructureData ? b.SourceAccelerationStructureData
                                                           : b.DestAccelerationStructureData;
    u64 source = 0, capacity = 0, source_bytes = 0;
    bool source_top = false;
    if (update &&
        (!rt_structure_find(source_address, &source, &capacity, &source_bytes, &source_top, nullptr,
                            nullptr) ||
         source_top != top || capacity < info.ResultDataMaxSizeInBytes))
        update = false;
    // The title memory the structure covers: what the title was told it takes (bvh_get_prebuild_info), from
    // its own inputs (the desktop build of the copied inputs may take more). A rehydrated structure is where
    // the title loaded the console's dehydrated one, of the size its header gives (smaller than the
    // desktop's); where that is unknown, only its start is certain.
    u64 title_bytes = out->reported ? out->reported : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT;
    if (top && nodes_bytes > title_bytes) {
        LOG_W_ONCE("d3d12",
                   "top-level acceleration structure 0x%llx (%llu bytes) can't hold the %llu bytes of hit "
                   "data title code reads; it finds none there",
                   (unsigned long long)b.DestAccelerationStructureData,
                   (unsigned long long)title_bytes, (unsigned long long)nodes_bytes);
    } else if (top && nodes_bytes &&
               !translate_nodes(list, b.DestAccelerationStructureData, nodes_bytes, &nodes)) {
        LOG_W_ONCE("d3d12",
                   "acceleration structure 0x%llx is not GPU-writable title memory; title code finds no "
                   "hit data in it",
                   (unsigned long long)b.DestAccelerationStructureData);
        nodes = 0;
    }
    u64 location;
    RtNodes leaves;
    RtDroppedTops dropped;
    RtLease lease;
    bool targeted = rt_structure_target(list->desktop, b.DestAccelerationStructureData,
                                        title_bytes, info.ResultDataMaxSizeInBytes, top,
                                        top ? 0 : nodes_bytes, &location, &leaves, &dropped, &lease);
    note_dropped(list, dropped);
    if (!targeted) {
        free(out->geometries);
        return false;
    }
    // The target may have taken the source's place (an update into memory over it): an update runs only
    // from the structure captured before it, still found at the source address afterwards — and for a
    // same-address update the target must have kept that very structure (location still the captured
    // source), not replaced it with a new, empty one; otherwise build afresh below. A source kept pins
    // its ranges for the recording.
    u64 still = 0;
    RtLease source_lease = rt_lease_none();
    if (update) {
        RtLease found_lease;
        if (!rt_structure_find(source_address, &still, &capacity, &source_bytes, &source_top, nullptr,
                               &found_lease) ||
            still != source || source_top != top ||
            (source_address == b.DestAccelerationStructureData && location != source)) {
            rt_lease_release(&found_lease);
            update = false;
        } else {
            source_lease = found_lease;
        }
    }
    if (!update) {
        d.Inputs.Flags &= ~D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        if (final_update) // rebuild with the same flags used for the desktop size query
            d.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    }
    d.DestAccelerationStructureData = location;
    d.SourceAccelerationStructureData = update ? source : 0;
    u64 scratch_bytes = update ? info.UpdateScratchDataSizeInBytes : info.ScratchDataSizeInBytes;
    // barrier_before orders previous batches' UAV scratch writes before these builds. Within a
    // batch builds may overlap, so each needs its own range. Scratch contents are never inputs.
    if (!slot.address || slot.bytes < scratch_bytes) {
        u64 address;
        if (!scratch(list, scratch_bytes ? scratch_bytes : 1,
                     D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT, &address)) {
            rt_lease_release(&lease);
            rt_lease_release(&source_lease);
            free(out->geometries);
            return false;
        }
        slot = {address, scratch_bytes};
    }
    d.ScratchAccelerationStructureData = slot.address;
    if (top && in.NumDescs) {
        u64 bytes = (u64)in.NumDescs * INSTANCE_DESC_BYTES;
        u64 src = in.InstanceDescs, copy, instance_nodes = nodes;
        if (!input_address(list, &src, bytes) ||
            !scratch(list, bytes, D3D12_RAYTRACING_INSTANCE_DESCS_BYTE_ALIGNMENT, &copy) ||
            (!instance_nodes && !scratch(list, nodes_bytes, 16, &instance_nodes)) ||
            !rt_instances_record(list->desktop, src, copy, instance_nodes, in.NumDescs)) {
            // Built without instances rather than left unbuilt: its memory holds a structure either way.
            d.Inputs.NumDescs = 0;
            d.Inputs.InstanceDescs = 0;
        } else {
            d.Inputs.InstanceDescs = copy;
            *pass_ran = true;
            if (instance_nodes == nodes)
                list_note_written_at_sync(
                    list, b.DestAccelerationStructureData, nodes_bytes,
                    (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY),
                    (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS |
                                            D3D12_BARRIER_ACCESS_COPY_DEST));
        }
    }
    out->address = b.DestAccelerationStructureData;
    out->nodes = leaves.desktop; // top-level nodes come with the instance pass
    out->nodes_title = leaves.title;
    out->top = top;
    out->lease = lease;
    out->source_lease = source_lease;
    return true;
}

// Records the leaf pass of prepared bottom-level build `b` (after the index and vertex passes, whose copies
// it reads): its header node, its geometries' table and triangle nodes, in geometry order.
static void record_leaves(ConsoleCommandList* list, const PreparedBuild& b) {
    const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& in = b.desc.Inputs;
    u32 first = first_leaf_node(in.NumDescs);
    bool header = true;
    // One row per thread group keeps the lookup constant-time even with disparate geometry sizes.
    // Upload and scratch have the same allocator lifetime, including command list replays.
    RtLeafRow* rows = nullptr;
    u64 table = 0;
    u32 row = 0;
    if (b.packed && in.NumDescs > 1 &&
        b.leaf_groups <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION) {
        ID3D12Resource* buffer;
        u64 offset;
        u8* cpu;
        if (console_allocator_upload(list->allocator, b.leaf_groups * sizeof(RtLeafRow), 16, &cpu, &buffer,
                                     &offset)) {
            rows = (RtLeafRow*)cpu;
            table = buffer->GetGPUVirtualAddress() + offset;
        }
    }
    for (u32 g = 0; g < in.NumDescs; g++) {
        const D3D12_RAYTRACING_GEOMETRY_DESC& d = b.geometries[g];
        if (d.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES)
            continue;
        const D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC& t = d.Triangles;
        u32 triangles = triangle_count(t);
        if (!triangles || !t.VertexCount)
            continue;
        u64 indices = t.IndexFormat != DXGI_FORMAT_UNKNOWN ? t.IndexBuffer : 0;
        RtLeafParams params = {triangles, first, (g << 8) | (u32)d.Flags,
                               (indices ? RT_LEAF_INDEXED : 0u) | (header ? RT_LEAF_HEADER : 0u)};
        if (rows) {
            for (u32 at = 0; at < triangles; at += 64)
                rows[row++] = {params, (u32)(t.VertexBuffer.StartAddress - b.packed),
                               indices ? (u32)(indices - b.packed) : 0, at};
        } else {
            if (t.IndexFormat == DXGI_FORMAT_R16_UINT && indices)
                params.options |= RT_LEAF_INDEX16;
            if (t.VertexFormat == DXGI_FORMAT_R16G16_SNORM)
                params.options |= RT_LEAF_SNORM2;
            if (t.VertexFormat == DXGI_FORMAT_R16G16B16A16_SNORM)
                params.options |= RT_LEAF_SNORM4;
            if (!rt_leaves_record(list->desktop, b.nodes, t.VertexBuffer.StartAddress, indices, params,
                                  (triangles + 63) / 64))
                return;
        }
        header = false;
        first += triangles;
    }
    if (rows)
        rt_leaves_record(list->desktop, b.nodes, b.packed, table, {0, 0, 0, RT_LEAF_BATCH}, row);
}

// The size of the console structure at `source` (CPU-readable), from its header; 0 if it can't be read.
static __declspec(noinline) u64 console_structure_bytes(const void* source) {
    u32 nodes = 0;
    __try {
        nodes = ((const u32*)source)[1]; // the header's size in 64-byte nodes
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        nodes = 0;
    }
    return nodes <= (1u << 22) ? (u64)nodes * 64 : 0; // a structure of more than 256 MiB isn't one
}

static void report_builds(BvhBuilder* self, ConsoleCommandList* list, u32 count,
                          const ConsoleBatchedBuildDesc* descs, const PreparedBuild* builds, u32 ready) {
    u32 next = 0;
    for (u32 i = 0; i < count; i++) {
        const auto& b = descs[i];
        const PreparedBuild* built = next < ready && builds[next].ordinal == i ? &builds[next++] : nullptr;
        if (!b.postbuild_count || !b.postbuild)
            continue;
        u64 bytes;
        if (built) {
            bytes = built->reported;
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info;
            prebuild_info(self, &b.desc.Inputs, &info);
            bytes = info.ResultDataMaxSizeInBytes;
        }
        for (u32 p = 0; p < b.postbuild_count; p++)
            write_postbuild_info(list, b.postbuild[p], bytes);
    }
}

// Records the builds of `count` descriptions (`stride` bytes apart from `descs`) on the list, in one batch.
// Rehydrations (`rehydrate`) build into the console structures the title loaded, at `sources` (CPU
// addresses, or nullptr: the descriptions' sources).
static void record_builds(BvhBuilder* self, ConsoleCommandList* list, u32 count, const u8* descs,
                          usize stride, bool rehydrate, const u64* sources) {
    if (!count)
        return;
    list_flush_eager_marks(list);
    bool can_build = self->device && list->recording && list->type != D3D12_COMMAND_LIST_TYPE_COPY;
    PreparedBuild* builds = can_build ? (PreparedBuild*)malloc(count * sizeof(PreparedBuild)) : nullptr;
    if (!builds) {
        if (can_build)
            LOG_E("d3d12", "out of memory recording acceleration structure builds");
        if (!rehydrate)
            report_builds(self, list, count, (const ConsoleBatchedBuildDesc*)descs, nullptr, 0);
        return;
    }
    list_end_indirect_batch(list); // work of ours on the list (see list_restore_state)
    barrier_before(list);
    if (count > list->build_scratch.count)
        list->build_scratch.resize_zeroed(count);
    bool pass_ran = false;
    u32 ready = 0;
    for (u32 i = 0; i < count; i++) {
        const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC& b =
            *(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC*)(descs + i * stride);
        u64 console_bytes = 0;
        if (rehydrate) {
            u64 source = sources ? sources[i] : b.SourceAccelerationStructureData;
            console_bytes = source ? console_structure_bytes((const void*)source) : 0;
        }
        if (prepare_build(self, list, b, rehydrate, console_bytes, list->build_scratch[ready],
                          &builds[ready], &pass_ran)) {
            builds[ready].ordinal = i;
            ready++;
        }
    }
    bool any_bottom = false, any_top = false, leaves = false;
    for (u32 i = 0; i < ready; i++) {
        any_bottom |= !builds[i].top;
        any_top |= builds[i].top;
        leaves |= builds[i].nodes && builds[i].leaf_groups;
    }
    if (pass_ran && ready) {
        auto consumers = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
        if (leaves)
            consumers |= D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        global_barrier(list, D3D12_BARRIER_SYNC_COMPUTE_SHADING, consumers,
                       D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    }
    if (leaves)
        for (u32 i = 0; i < ready; i++)
            if (builds[i].nodes && builds[i].leaf_groups)
                record_leaves(list, builds[i]);
    if (pass_ran || leaves)
        list_restore_state(list);
    // Only TLAS builds consume the BLAS results here. Leaf writes are independent, and are
    // published to title shaders along with all the structures at the end of the batch.
    if (any_top)
        rt_structures_move(list->desktop, list->allocator->moves);
    for (u32 n = 0; n < (any_bottom && any_top ? 2 * ready : ready); n++) {
        u32 i = n < ready ? n : n - ready;
        if (n == ready)
            global_barrier(list, D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                           D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                           D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                           D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ);
        if (builds[i].top != (!any_bottom || n >= ready))
            continue;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC size = {
            0, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE};
        if (builds[i].move)
            size.DestBuffer = rt_structure_size_target(
                builds[i].address, builds[i].desc.DestAccelerationStructureData, list->allocator->moves);
        {
            SLUDGE_PIX_GPU(list->desktop.list, "RT/Build %s", builds[i].top ? "TLAS" : "BLAS");
            list->desktop->BuildRaytracingAccelerationStructure(&builds[i].desc, size.DestBuffer ? 1 : 0,
                                                                size.DestBuffer ? &size : nullptr);
            list_mark_eager_dirty(list);
        }
        if (!builds[i].top)
            note_structure(list, builds[i].address, builds[i].desc.DestAccelerationStructureData,
                           builds[i].nodes_title, false, 0, builds[i].lease, builds[i].source_lease);
        free(builds[i].geometries);
    }
    barrier_after(list);
    for (u32 i = 0; i < ready; i++)
        if (builds[i].top)
            name_structure(list, builds[i].address, builds[i].desc.DestAccelerationStructureData,
                           builds[i].nodes_title, builds[i].lease, builds[i].source_lease);
    if (!rehydrate)
        report_builds(self, list, count, (const ConsoleBatchedBuildDesc*)descs, builds, ready);
    free(builds);
}

static void bvh_build_batched2(BvhBuilder* self, ConsoleCommandList* list, u32 count,
                               const ConsoleBatchedBuildDesc* descs) {
    if (!list || !list->recording || !descs)
        return;
    record_builds(self, list, count, (const u8*)descs, sizeof(ConsoleBatchedBuildDesc), false, nullptr);
}

static void bvh_copy(BvhBuilder* self, ConsoleCommandList* list, u64 dest, u64 source,
                     D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE mode) {
    if (!self->device || !list || !list->recording || list->type == D3D12_COMMAND_LIST_TYPE_COPY)
        return;
    if (mode != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE &&
        mode != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT) {
        LOG_W_ONCE("d3d12", "acceleration structure copies of mode %d are not recorded", mode);
        return;
    }
    u64 from, capacity, title_bytes, location;
    bool top;
    RtNodes source_nodes, nodes;
    RtLease source_lease;
    if (!rt_structure_find(source, &from, &capacity, &title_bytes, &top, &source_nodes, &source_lease)) {
        LOG_W_ONCE("d3d12", "copy of acceleration structure 0x%llx, which was never built; not recorded",
                   (unsigned long long)source);
        return;
    }
    // The title gave the copy as much memory as the source (the postbuild sizes reported say so).
    RtDroppedTops dropped;
    RtLease lease;
    bool targeted = rt_structure_target(list->desktop, dest, title_bytes, capacity, top, source_nodes.bytes,
                                        &location, &nodes, &dropped, &lease);
    note_dropped(list, dropped);
    if (!targeted) {
        rt_lease_release(&source_lease);
        return;
    }
    list_end_indirect_batch(list);
    list_flush_eager_marks(list);
    barrier_before(list);
    {
        SLUDGE_PIX_GPU(list->desktop.list, "RT/Copy %s", top ? "TLAS" : "BLAS");
        list->desktop->CopyRaytracingAccelerationStructure(location, from, mode);
        list_mark_eager_dirty(list);
    }
    // The stand-in nodes go along: a top-level structure's in the title memory both have, a bottom-level
    // one's from memory of their own to memory of their own.
    // (A destination kept from before may have room for more than the source holds.)
    u64 nodes_from = source_nodes.desktop, nodes_to = nodes.desktop;
    u64 nodes_bytes = source_nodes.bytes < nodes.bytes ? source_nodes.bytes : nodes.bytes;
    if (top) {
        nodes_bytes = title_bytes;
        if (!list_translate_gpu_address(list, source, title_bytes, GPU_READ, &nodes_from) ||
            !translate_nodes(list, dest, title_bytes, &nodes_to))
            nodes_bytes = 0;
    }
    if (nodes_bytes && rt_nodes_copy_record(list->desktop, nodes_from, nodes_to, nodes_bytes)) {
        if (top)
            list_note_written_at_sync(
                list, dest, nodes_bytes,
                (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY),
                (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS |
                                        D3D12_BARRIER_ACCESS_COPY_DEST));
        list_restore_state(list);
    }
    barrier_after(list);
    if (top)
        name_structure(list, dest, location, source, lease, source_lease);
    else
        note_structure(list, dest, location, nodes.title, false, 0, lease, source_lease);
}

// Rehydration builds structures the title serialized offline; their descriptions carry the inputs, so they
// are built from those. `dehydrated`: CPU addresses of the serialized structures (nullptr: the descriptions'
// sources).
static HRESULT bvh_rehydrate_batched2(BvhBuilder* self, ConsoleCommandList* list, u32 count,
                                      const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* descs,
                                      const u64* dehydrated) {
    LOG_W_ONCE("d3d12", "acceleration structure rehydration builds the structures from their inputs");
    if (list && list->recording && descs)
        record_builds(self, list, count, (const u8*)descs, sizeof(*descs), true, dehydrated);
    return S_OK;
}

static const HleExport k_exports[] = {
    HLE_EXPORT_AS(bvh_construct, "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z"),
    HLE_EXPORT_AS(bvh_destruct, "??1XboxBvhBuilder@@QEAA@XZ"),
    HLE_EXPORT_AS(bvh_set_64bit_morton_codes, "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z"),
    HLE_EXPORT_AS(bvh_get_prebuild_info,
                  "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_"
                  "RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_"
                  "RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z"),
    HLE_EXPORT_AS(
        bvh_build_batched2,
        "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@"
        "IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z"),
    HLE_EXPORT_AS(
        bvh_copy,
        "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_"
        "K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z"),
    HLE_EXPORT_AS(bvh_rehydrate_batched2, "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@"
                                          "@QEAAJPEAUID3D12GraphicsCommandList8@@"
                                          "IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z"),
};

extern const HleModule g_hle_module_xboxbvhbuilder = {"xboxbvhbuilder.dll", k_exports,
                                                      ARRAY_COUNT(k_exports)};
