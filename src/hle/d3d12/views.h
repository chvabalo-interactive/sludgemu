#pragma once

#include "common/types.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/target_tiles.h"

// The desktop format and sample count of the render target or depth view in a console slot, and what it
// writes: target texture `target` (target_tiles_id; 0: none that shares tiles), subresources `range`;
// nothing at all when `read_only` (a depth view with writes off).
struct TargetViewInfo {
    u32 format;
    u32 samples;
    u32 target;
    TargetRange range;
    bool read_only;
};
bool view_target_info(u64 console_handle, TargetViewInfo* out);

// Device entries that write descriptors (views.cpp). Resources arrive as console objects.

struct GpuAddress;

// Writes the desktop view of a console constant buffer at a desktop CPU handle (a raw unordered access view,
// see BufferViewPlan).
void write_constant_buffer_view(u64 address, u64 size, D3D12_CPU_DESCRIPTOR_HANDLE dest);
// Same as write_constant_buffer_view, using a live translated GpuAddress covering [address, address + size).
void write_constant_buffer_view_translated(u64 address, u64 size, const GpuAddress& translated,
                                           D3D12_CPU_DESCRIPTOR_HANDLE dest);
// Writes a raw unordered access view of [address, address + bytes) at `dest` using a live translated
// GpuAddress; returns true if a live (non-null) view was written.
bool write_raw_buffer_view_translated(u64 address, u64 bytes, const GpuAddress& translated,
                                      D3D12_CPU_DESCRIPTOR_HANDLE dest);
// Translates [address, address + bytes) for `access` (preferring windows if `reads_window`) and writes a
// raw unordered access view at `dest`; returns true if a live (non-null) view was written.
bool write_raw_buffer_view(u64 address, u64 bytes, GpuAccess access, bool reads_window,
                           D3D12_CPU_DESCRIPTOR_HANDLE dest);
// Builds a ViewKey for a native 16-byte buffer descriptor (q0, q1) so console_descriptor_cpu_handle can
// materialize a CPU-only ViewRecord on demand (e.g. for ClearUnorderedAccessView*). If `*leased_out` is
// non-null, the caller must Release() it after the ViewRecord takes its own reference.
void native_buffer_view_key(u64 q0, u64 q1, ViewKey* key, ID3D12Resource** leased_out);
// Writes the desktop view a view key describes (see view_records.h) at a desktop CPU handle.
void write_record_view(const ViewKey& key, D3D12_CPU_DESCRIPTOR_HANDLE dest);
// Writes a null view for a desktop heap of `type` at a desktop CPU handle: in resource heaps of `kind` (a
// ShadowViewKind: unordered access views, else shader resource views) and `dimension` (that kind's view
// dimension; one devices can't make null views of reads as a 2D texture's), in sampler heaps a default
// sampler.
void write_null_view(D3D12_DESCRIPTOR_HEAP_TYPE type, u32 kind, u32 dimension,
                     D3D12_CPU_DESCRIPTOR_HANDLE dest);

void WINAPI device_create_constant_buffer_view(ConsoleDevice* self,
                                               const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc,
                                               D3D12_CPU_DESCRIPTOR_HANDLE dest);
void WINAPI device_create_shader_resource_view(ConsoleDevice* self, void* resource,
                                               const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                                               D3D12_CPU_DESCRIPTOR_HANDLE dest);
// `desc` is a console UAV description, which is shorter than the desktop one.
void WINAPI device_create_unordered_access_view(ConsoleDevice* self, void* resource, void* counter,
                                                const void* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest);
void WINAPI device_create_render_target_view(ConsoleDevice* self, void* resource,
                                             const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                                             D3D12_CPU_DESCRIPTOR_HANDLE dest);
void WINAPI device_create_depth_stencil_view(ConsoleDevice* self, void* resource,
                                             const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                                             D3D12_CPU_DESCRIPTOR_HANDLE dest);
void WINAPI device_create_sampler(ConsoleDevice* self, const D3D12_SAMPLER_DESC* desc,
                                  D3D12_CPU_DESCRIPTOR_HANDLE dest);
void WINAPI device_copy_descriptors(ConsoleDevice* self, UINT dest_range_count,
                                    const D3D12_CPU_DESCRIPTOR_HANDLE* dest_starts, const UINT* dest_sizes,
                                    UINT src_range_count, const D3D12_CPU_DESCRIPTOR_HANDLE* src_starts,
                                    const UINT* src_sizes, D3D12_DESCRIPTOR_HEAP_TYPE type);
void WINAPI device_copy_descriptors_simple(ConsoleDevice* self, UINT count, D3D12_CPU_DESCRIPTOR_HANDLE dest,
                                           D3D12_CPU_DESCRIPTOR_HANDLE src, D3D12_DESCRIPTOR_HEAP_TYPE type);

struct ConsoleSrvDescX;
struct ConsoleUavDescX;
void WINAPI device_create_placed_raw_srv_x(ConsoleDevice* self, const D3D12_RESOURCE_DESC* resource_desc,
                                           const ConsoleSrvDescX* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest);
void WINAPI device_create_placed_raw_uav_x(ConsoleDevice* self, const D3D12_RESOURCE_DESC* resource_desc,
                                           const ConsoleUavDescX* desc, D3D12_CPU_DESCRIPTOR_HANDLE dest);

// The memory location a console placed view description (the SRV or UAV kind) names.
u64 console_view_location_x(const void* desc, bool unordered_access);

struct ConsoleSamplerDescX;
void WINAPI device_create_sampler_x(ConsoleDevice* self, const ConsoleSamplerDescX* desc,
                                    D3D12_CPU_DESCRIPTOR_HANDLE dest);
