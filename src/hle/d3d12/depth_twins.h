#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// Depth textures that are also unordered access textures.
//
// Console depth textures can be written as UAVs (compute passes filling shadow maps or depth pyramids) and
// then used as depth or sampled; desktop D3D12 allows a texture one or the other. Such a texture keeps its
// depth texture, which depth views, shader resource views and copies use, and gets a colour twin of the same
// typeless format, size, slices and mips with unordered access, which its UAV views and UAV clears use.
//
// The title's own barriers on the texture keep both sides current. A barrier out of an unordered access
// layout follows UAV writes: the twin is copied into the depth texture, which then takes the barrier's
// layout. A barrier into an unordered access layout from a defined one may follow depth writes or a clear:
// the depth texture is copied into the twin first. Barriers within unordered access layouts synchronize the
// twin as the title asks. Desktop copies whole subresources between textures of one typeless format,
// whatever their flags (tests/depth_twins_test.cpp checks it under the debug layer).
//
// 16- and 32-bit depth get one twin of their format. Depth with stencil gets a twin per plane: the stencil
// plane's (R8), copied through a buffer (no colour format shares a family with a depth-stencil format, but
// copies take one plane between a texture and a buffer), and the depth plane's: R16 for the console's 16-bit
// depth with stencil (whose shaders write 16-bit steps), R32 otherwise. A 32-bit float depth plane copies to
// and from its twin as it is. No colour format holds a 24-bit depth plane (the desktop stand-in of the
// console's 16-bit one too), so its twin reaches the plane by a draw of ours (gpu/depth_plane_pass.h), read
// through the buffer, and the plane reaches the twin through the buffer too: copied there, converted there
// by a dispatch of ours, copied into the twin. Barriers taking part of a depth-stencil texture's planes
// move only the planes they take. Multisampled textures keep null UAV views (logged once per format).
//
// This file holds what doesn't need console objects (the decisions, barriers and copies), so tests run it;
// hle/d3d12/resource.cpp makes the twins, barriers.cpp, views.cpp and command_list_work.cpp use them.

// Copies a title barrier on a texture with a twin needs.
enum DepthTwinCopy : u8 {
    DEPTH_TWIN_COPY_NONE,
    DEPTH_TWIN_COPY_TO_DEPTH, // UAV writes end: the twin's contents go to the depth texture
    DEPTH_TWIN_COPY_TO_TWIN,  // UAV access begins on contents kept: the depth texture's go to the twin
};

struct DepthTwinPlan {
    DepthTwinCopy copy;
    // The barrier leaves / enters an unordered access layout: the twin takes part when either is set.
    bool from_uav;
    bool to_uav;
};

// What a title barrier from `before` to `after` (desktop layout values, as the title named them, before
// the depth texture's own translation) with texture barrier `flags` needs.
DepthTwinPlan depth_twin_plan(D3D12_BARRIER_LAYOUT before, D3D12_BARRIER_LAYOUT after, u32 flags);

// Subresources of a texture with `mips` mips and `slices` array slices, plane 0 (the only plane of both
// sides): mips [first_mip, first_mip + mip_count) of slices [first_slice, first_slice + slice_count).
struct DepthTwinRange {
    u32 first_mip;
    u32 mip_count;
    u32 first_slice;
    u32 slice_count;
    bool all; // every subresource
};

// Whether a barrier with subresources `s` also takes the stencil plane of the subresources depth_twin_range
// gives for it (every subresource, or planes from 0 on, at least two of them).
bool depth_twin_range_takes_stencil(const D3D12_BARRIER_SUBRESOURCE_RANGE& s);

// The plane-0 part of barrier subresources `s` (a subresource index or 0xffffffff when s.NumMipLevels is
// 0, as legacy barriers name them; ranges otherwise), clamped to the texture. False if it has none.
bool depth_twin_range(const D3D12_BARRIER_SUBRESOURCE_RANGE& s, u32 mips, u32 slices, DepthTwinRange* out);

// The desktop barriers recording a title barrier on a texture with a twin: `before` in place of the title's
// barrier, then the copy (if any), then `after`.
struct DepthTwinBarriers {
    D3D12_TEXTURE_BARRIER before[3];
    D3D12_TEXTURE_BARRIER after[3];
    u32 before_count;
    u32 after_count;
};

// Fills `out` for `plan`, from the title's barrier as translated for the depth texture (`depth`: its
// layouts, accesses and resource are the depth texture's), the twin, the stencil plane's twin taking part
// (nullptr: none) and the subresources (`range`).
void depth_twin_barriers(const DepthTwinPlan& plan, const D3D12_TEXTURE_BARRIER& depth, ID3D12Resource* twin,
                         ID3D12Resource* stencil, const DepthTwinRange& range, DepthTwinBarriers* out);

// Records the copy between the depth texture and its twin (`copy` gives the direction) of `range`, of a
// texture with `mips` mips; both sides in their copy layouts.
void depth_twin_record_copy(ID3D12GraphicsCommandList* list, DepthTwinCopy copy, ID3D12Resource* depth,
                            ID3D12Resource* twin, const DepthTwinRange& range, u32 mips);

// The desktop format of twins of depth textures of desktop format `depth` (typeless) that copy as they are,
// or UNKNOWN (24-bit depth with stencil: no colour format copies its depth plane as it is). A twin holds the
// depth plane only.
DXGI_FORMAT depth_twin_format(DXGI_FORMAT depth);

// The twins of depth textures of desktop format `depth` (typeless) made for a console format of 16-bit depth
// (`steps`) or not: the depth plane's twin format (UNKNOWN: none) and the stencil plane's (UNKNOWN: the format
// has no stencil plane).
void depth_twin_formats(DXGI_FORMAT depth, bool steps, DXGI_FORMAT* plane, DXGI_FORMAT* stencil);

// Whether the depth plane of desktop format `depth` (typeless) copies to and from its twin as it is (else the
// twin is drawn into it).
bool depth_twin_plane_copies(DXGI_FORMAT depth);

// The buffer a depth-stencil texture's planes are copied through: its stencil plane's subresources, then its
// depth plane twin's, then (where the depth plane doesn't copy to its twin as it is) its depth plane's, as
// copies lay them out (subresource i is mip + slice * mips). Textures of more subresources get no twins.
#define DEPTH_TWIN_THROUGH_MAX 64
struct DepthTwinThrough {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT stencil[DEPTH_TWIN_THROUGH_MAX];
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT plane[DEPTH_TWIN_THROUGH_MAX];
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT depth[DEPTH_TWIN_THROUGH_MAX]; // unset where the plane copies
    u32 count; // subresources of one plane
    u64 size;  // bytes
};

// The layout of the buffer of depth-stencil texture `depth` with depth plane twin `plane`. False if the
// texture has too many subresources.
bool depth_twin_through_layout(ID3D12Device* device, const D3D12_RESOURCE_DESC& depth,
                               const D3D12_RESOURCE_DESC& plane, DepthTwinThrough* out);

// Records the copies of subresources `range` between a plane of `texture` (its subresource index of mip 0,
// slice 0 is `first`) and their `footprints` in `buffer`, into the buffer (`to_buffer`) or out of it. Formats
// of the footprints are taken as given, or as `format` if that isn't UNKNOWN.
void depth_twin_record_buffer_copy(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, u32 first,
                                   ID3D12Resource* buffer, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT* footprints,
                                   DXGI_FORMAT format, const DepthTwinRange& range, u32 mips, bool to_buffer);

// The desktop format of a UAV view in console format `view` (UNKNOWN: the texture's own) of a twin of
// format `twin`; UNKNOWN if the view's format isn't of the twin's family.
DXGI_FORMAT depth_twin_view_format(DXGI_FORMAT twin, DXGI_FORMAT view);

// Counters for the periodic report.
enum DepthTwinCounter : u32 {
    DEPTH_TWIN_MADE,
    DEPTH_TWIN_COPIES_TO_DEPTH,
    DEPTH_TWIN_COPIES_TO_TWIN,
    DEPTH_TWIN_VIEWS,      // UAV views served by twins
    DEPTH_TWIN_VIEWS_NULL, // UAV views of them kept null (no twin: multisampled; or a view the twin can't
                           // take)
    DEPTH_TWIN_PLANE_PASSES, // depth plane subresources drawn from their twins
    DEPTH_TWIN_PLANES_TAKEN, // ... given to their twins by a dispatch (24-bit depth planes)
    DEPTH_TWIN_PLANES_KEPT,  // ... not given to them (a list that can't dispatch)
    DEPTH_TWIN_COUNTER_KINDS,
};
void depth_twins_count(DepthTwinCounter counter);

// Logs the counters of the last 10 s, at most every 10 s and only if any moved. Cheap when not due.
void depth_twins_report();
