#pragma once

#include "common/types.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/target_tiles.h"

u32 desktop_plane_count(ID3D12Device* device, DXGI_FORMAT format);

// The desktop format and sample count of the render target or depth view in a console slot, and its
// target texture `target` (target_tiles_id; 0: none that shares tiles).
struct TargetViewInfo {
    u32 format;
    u32 samples;
    u32 target;
};
bool view_target_info(u64 console_handle, TargetViewInfo* out);
bool view_target_info_from_slot(const DescriptorSlot& slot, TargetViewInfo* out);
// Before a clear of the render target or depth view in a console slot: its target texture is in use
// (target_tiles_touch).
void view_target_touch(u64 console_handle);
void view_target_touch_slot(const DescriptorSlot& slot);
// Records a clear of all of `desktop`, the texture of `r`, to zero. It is in the render target layout.
void record_zero_target(ConsoleCommandList* list, const ConsoleResource* r, ID3D12Resource* desktop);

// Device entries that write descriptors (views.cpp). Resources arrive as console objects.

struct GpuAddress;

// The functions below that write a buffer view at `dest` also write the read-only view of the same memory at
// `read` (SHADER_READ_VIEW_OFFSET; none if null).

// Writes the read-only view at `read` (if any) of what the buffer view `uav` of `buffer` shows.
void write_read_view(ID3D12Resource* buffer, const D3D12_UNORDERED_ACCESS_VIEW_DESC& uav,
                     D3D12_CPU_DESCRIPTOR_HANDLE read);
// Writes the desktop view of a console constant buffer at a desktop CPU handle (a raw unordered access view,
// see BufferViewPlan). When `pin_view` is true, pins the page-table range if backed by page tables; if
// `out_is_pt` is non-null, reports whether a live page-table view was written.
void write_constant_buffer_view(u64 address, u64 size, D3D12_CPU_DESCRIPTOR_HANDLE dest,
                                D3D12_CPU_DESCRIPTOR_HANDLE read, bool pin_view = false,
                                bool* out_is_pt = nullptr);
// Computes the desktop raw-UAV (FirstElement, NumElements) for [address, address + bytes) inside a live
// translated GpuAddress; returns false if unaligned or out of bounds. When `cbv` is true, enforces the
// 32-bit dword count limit and logs out-of-range CBVs once.
bool raw_buffer_view_range(u64 address, u64 bytes, const GpuAddress& translated, u64* first_element,
                           u32* element_count, bool cbv = false);
// Writes a raw R32_TYPELESS buffer UAV descriptor for `(buffer, first_element, element_count)` at `dest`.
void write_raw_uav_descriptor(ID3D12Resource* buffer, u64 first_element, u32 element_count,
                              D3D12_CPU_DESCRIPTOR_HANDLE dest, D3D12_CPU_DESCRIPTOR_HANDLE read);
// Same as write_constant_buffer_view, using a live translated GpuAddress covering [address, address + size);
// returns true if a live (non-null) view was written.
bool write_constant_buffer_view_translated(u64 address, u64 size, const GpuAddress& translated,
                                           D3D12_CPU_DESCRIPTOR_HANDLE dest,
                                           D3D12_CPU_DESCRIPTOR_HANDLE read);
// Writes a raw unordered access view of [address, address + bytes) at `dest` using a live translated
// GpuAddress; returns true if a live (non-null) view was written.
bool write_raw_buffer_view_translated(u64 address, u64 bytes, const GpuAddress& translated,
                                      D3D12_CPU_DESCRIPTOR_HANDLE dest, D3D12_CPU_DESCRIPTOR_HANDLE read);
// Translates [address, address + bytes) for `access` (preferring windows if `reads_window`) and writes a
// raw unordered access view at `dest`; returns true if a live (non-null) view was written.
// When `pin_view` is true, pins the page-table range if backed by page tables; if `out_is_pt` is non-null,
// reports whether a live page-table view was written.
bool write_raw_buffer_view(u64 address, u64 bytes, GpuAccess access, bool reads_window,
                           D3D12_CPU_DESCRIPTOR_HANDLE dest, D3D12_CPU_DESCRIPTOR_HANDLE read,
                           bool pin_view = false, bool* out_is_pt = nullptr);
// Builds a ViewKey for a native 16-byte buffer descriptor (q0, q1) so console_descriptor_cpu_handle can
// materialize a CPU-only ViewRecord on demand (e.g. for ClearUnorderedAccessView*). If `*leased_out` is
// non-null, the caller must Release() it after the ViewRecord takes its own reference. If `pt_base_out`
// and `pt_bytes_out` are non-null and non-zero on return, the caller must unpin them via
// gpu_page_tables_view_unpin() after the ViewRecord takes its own segment pin.
void native_buffer_view_key(u64 q0, u64 q1, ViewKey* key, ID3D12Resource** leased_out,
                            u64* pt_base_out = nullptr, u64* pt_bytes_out = nullptr);
// Writes the desktop view a view key describes (see view_records.h) at a desktop CPU handle.
void write_record_view(const ViewKey& key, D3D12_CPU_DESCRIPTOR_HANDLE dest,
                       D3D12_CPU_DESCRIPTOR_HANDLE read);
// Whether the view a key describes is a buffer view, which has a read-only one.
bool view_key_is_buffer(const ViewKey& key);
// Writes a null view for a desktop heap of `type` at a desktop CPU handle: in resource heaps of `kind` (a
// ShadowViewKind: unordered access views, else shader resource views) and `dimension` (that kind's view
// dimension; one devices can't make null views of reads as a 2D texture's), in sampler heaps a default
// sampler.
void write_null_view(D3D12_DESCRIPTOR_HEAP_TYPE type, u32 kind, u32 dimension,
                     D3D12_CPU_DESCRIPTOR_HANDLE dest);

// What a view without a description shows of a texture.
D3D12_SHADER_RESOURCE_VIEW_DESC whole_texture_srv(const D3D12_RESOURCE_DESC1& texture);
D3D12_UNORDERED_ACCESS_VIEW_DESC whole_texture_uav(const D3D12_RESOURCE_DESC1& texture);

// Write the desktop view of a console texture for shaders that aren't translated, whose view dimensions are
// the desktop's (cubes stay cubes, but with `translated`). A null view where the texture can't be viewed so.
// The second one returns the desktop texture it views. `min_lod` is the most detailed mip shaders read.
void write_texture_srv(ConsoleDevice* self, ConsoleResource* resource,
                       const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, f32 min_lod,
                       D3D12_CPU_DESCRIPTOR_HANDLE dest, bool translated = false);
ID3D12Resource* write_texture_uav(ConsoleDevice* self, ConsoleResource* resource,
                                  const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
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
