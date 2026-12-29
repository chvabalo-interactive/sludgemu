// Depth textures that are also unordered access textures: decisions, barriers and copies (see
// depth_twins.h).

#include "hle/d3d12/depth_twins.h"

#include "common/log.h"
#include "gpu/formats.h"

// Stages that may access a texture through unordered access views.
static const u32 k_uav_syncs = D3D12_BARRIER_SYNC_ALL | D3D12_BARRIER_SYNC_DRAW |
                               D3D12_BARRIER_SYNC_VERTEX_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING |
                               D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING |
                               D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING |
                               D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW;

// Every stage that may access a twin outside the copies.
static const D3D12_BARRIER_SYNC k_twin_shading =
    (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW);

static bool unordered_layout(D3D12_BARRIER_LAYOUT l) {
    return l == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS ||
           l == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS ||
           l == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS;
}

DepthTwinPlan depth_twin_plan(D3D12_BARRIER_LAYOUT before, D3D12_BARRIER_LAYOUT after, u32 flags) {
    DepthTwinPlan p = {DEPTH_TWIN_COPY_NONE, unordered_layout(before), unordered_layout(after)};
    // Contents discarded, or never defined, need no copy.
    bool kept = !(flags & D3D12_TEXTURE_BARRIER_FLAG_DISCARD);
    if (p.from_uav && !p.to_uav && after != D3D12_BARRIER_LAYOUT_UNDEFINED && kept)
        p.copy = DEPTH_TWIN_COPY_TO_DEPTH;
    else if (p.to_uav && !p.from_uav && before != D3D12_BARRIER_LAYOUT_UNDEFINED && kept)
        p.copy = DEPTH_TWIN_COPY_TO_TWIN;
    return p;
}

bool depth_twin_range(const D3D12_BARRIER_SUBRESOURCE_RANGE& s, u32 mips, u32 slices, DepthTwinRange* out) {
    if (!mips || !slices)
        return false;
    if (s.NumMipLevels == 0) { // a subresource index, or all of them
        if (s.IndexOrFirstMipLevel == 0xffffffffu) {
            *out = {0, mips, 0, slices, true};
            return true;
        }
        u32 i = s.IndexOrFirstMipLevel;
        if (i >= mips * slices)
            return false; // a later plane, which neither side has
        *out = {i % mips, 1, i / mips, 1, mips == 1 && slices == 1};
        return true;
    }
    // Planes as given; a count of zero is taken as plane 0 (both sides have just that one).
    if (s.FirstPlane != 0 || s.IndexOrFirstMipLevel >= mips || s.FirstArraySlice >= slices)
        return false;
    out->first_mip = s.IndexOrFirstMipLevel;
    out->mip_count = s.NumMipLevels < mips - out->first_mip ? s.NumMipLevels : mips - out->first_mip;
    out->first_slice = s.FirstArraySlice;
    out->slice_count =
        s.NumArraySlices < slices - out->first_slice ? s.NumArraySlices : slices - out->first_slice;
    if (!out->slice_count)
        return false;
    out->all =
        out->first_mip == 0 && out->mip_count == mips && out->first_slice == 0 && out->slice_count == slices;
    return true;
}

bool depth_twin_range_takes_stencil(const D3D12_BARRIER_SUBRESOURCE_RANGE& s) {
    if (s.NumMipLevels == 0)
        return s.IndexOrFirstMipLevel == 0xffffffffu;
    return s.FirstPlane == 0 && s.NumPlanes >= 2;
}

// The twin's part of a barrier: plane 0 of `range`.
static D3D12_BARRIER_SUBRESOURCE_RANGE twin_subresources(const DepthTwinRange& range) {
    if (range.all)
        return {0xffffffffu, 0, 0, 0, 0, 0};
    return {range.first_mip, range.mip_count, range.first_slice, range.slice_count, 0, 1};
}

// The title's sync around unordered access, as far as UAV access goes with it.
static D3D12_BARRIER_SYNC twin_sync(D3D12_BARRIER_SYNC title) {
    u32 s = (u32)title & k_uav_syncs;
    return s ? (D3D12_BARRIER_SYNC)s : k_twin_shading;
}

static D3D12_TEXTURE_BARRIER twin_barrier(ID3D12Resource* twin, const DepthTwinRange& range,
                                          D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_ACCESS access_before,
                                          D3D12_BARRIER_LAYOUT layout_before, D3D12_BARRIER_SYNC sync_after,
                                          D3D12_BARRIER_ACCESS access_after,
                                          D3D12_BARRIER_LAYOUT layout_after) {
    D3D12_TEXTURE_BARRIER b;
    b.SyncBefore = sync_before;
    b.SyncAfter = sync_after;
    b.AccessBefore = access_before;
    b.AccessAfter = access_after;
    b.LayoutBefore = layout_before;
    b.LayoutAfter = layout_after;
    b.pResource = twin;
    b.Subresources = twin_subresources(range);
    b.Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE;
    return b;
}

// The depth texture's half of the title barrier, from its copy layout on: what follows the copy waits for
// it. A title barrier syncing nothing after leaves the next barrier to wait, which doesn't know of the copy,
// so this one waits for it in every later stage instead.
static D3D12_TEXTURE_BARRIER depth_after_copy(const D3D12_TEXTURE_BARRIER& depth,
                                              D3D12_BARRIER_ACCESS copy_access,
                                              D3D12_BARRIER_LAYOUT copy_layout) {
    D3D12_TEXTURE_BARRIER b = depth;
    b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
    b.AccessBefore = copy_access;
    b.LayoutBefore = copy_layout;
    if (b.SyncAfter == D3D12_BARRIER_SYNC_NONE) {
        b.SyncAfter = D3D12_BARRIER_SYNC_ALL;
        if (b.AccessAfter == D3D12_BARRIER_ACCESS_NO_ACCESS)
            b.AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
    }
    b.Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE; // the copy defined its contents
    return b;
}

// ... and up to its copy layout, from where the title's barrier starts.
static D3D12_TEXTURE_BARRIER depth_before_copy(const D3D12_TEXTURE_BARRIER& depth,
                                               D3D12_BARRIER_ACCESS copy_access,
                                               D3D12_BARRIER_LAYOUT copy_layout) {
    D3D12_TEXTURE_BARRIER b = depth;
    b.SyncAfter = D3D12_BARRIER_SYNC_COPY;
    b.AccessAfter = copy_access;
    b.LayoutAfter = copy_layout;
    b.Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE;
    return b;
}

// The twin stays in the unordered access layout outside copies. Its accesses are UAV ones in the stages the
// title's barriers name, and the copies here. The depth texture isn't accessed in the title's unordered
// access layouts (UAV views write the twin) but by the copies: its half of a barrier names the copies on
// that side (the copy into the twin before, the copy back after), not the UAV access it can't have, which
// would become every access of its layout, and that doesn't go with every UAV stage (UAV clears). Naming
// the copies also orders the copy back after the copy in, whatever ran in between.
void depth_twin_barriers(const DepthTwinPlan& plan, const D3D12_TEXTURE_BARRIER& depth, ID3D12Resource* twin,
                         ID3D12Resource* stencil, const DepthTwinRange& range, DepthTwinBarriers* out) {
    const D3D12_BARRIER_LAYOUT ua = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    const D3D12_BARRIER_ACCESS ua_access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    D3D12_TEXTURE_BARRIER d = depth;
    if (plan.from_uav) {
        d.SyncBefore = D3D12_BARRIER_SYNC_COPY;
        d.AccessBefore = D3D12_BARRIER_ACCESS_COPY_SOURCE;
    }
    if (plan.to_uav) {
        d.SyncAfter = D3D12_BARRIER_SYNC_COPY;
        d.AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST;
    }
    out->before_count = out->after_count = 0;
    switch (plan.copy) {
    case DEPTH_TWIN_COPY_TO_DEPTH:
        // UAV writes the title's barrier waits for (in the stages it names), then the copy into the depth
        // texture, then the depth texture goes on to the title's layout.
        out->before[out->before_count++] =
            depth_before_copy(d, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST);
        out->before[out->before_count++] =
            twin_barrier(twin, range, twin_sync(depth.SyncBefore), ua_access, ua, D3D12_BARRIER_SYNC_COPY,
                         D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
        out->after[out->after_count++] =
            depth_after_copy(d, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST);
        out->after[out->after_count++] =
            twin_barrier(twin, range, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                         D3D12_BARRIER_LAYOUT_COPY_SOURCE, k_twin_shading, ua_access, ua);
        break;
    case DEPTH_TWIN_COPY_TO_TWIN:
        // Depth writes (or a clear) the title's barrier waits for, then the copy into the twin, before the
        // UAV accesses the title's barrier lets through. The twin's last use may be UAV access or a copy (a
        // copy back at the end of its last unordered access, which nothing else orders this copy after):
        // waited for in every stage, which is the only scope going with UAV access and copies alike.
        out->before[out->before_count++] =
            depth_before_copy(d, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
        out->before[out->before_count++] =
            twin_barrier(twin, range, D3D12_BARRIER_SYNC_ALL, ua_access, ua, D3D12_BARRIER_SYNC_COPY,
                         D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST);
        out->after[out->after_count++] =
            depth_after_copy(d, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
        out->after[out->after_count++] =
            twin_barrier(twin, range, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                         D3D12_BARRIER_LAYOUT_COPY_DEST, twin_sync(depth.SyncAfter), ua_access, ua);
        break;
    default: {
        // No copy: the title's barrier on the depth texture (none within unordered access layouts, where the
        // depth texture is idle), and the twin synchronized as the title asks. Where a side isn't unordered
        // access, the twin's accesses there aren't the title's: every shading stage that may use the twin
        // (before: a copy back at the end of its last unordered access already made those wait for it).
        if (!(plan.from_uav && plan.to_uav))
            out->before[out->before_count++] = d;
        if (!plan.from_uav && !plan.to_uav)
            break;
        D3D12_BARRIER_SYNC before = plan.from_uav ? twin_sync(depth.SyncBefore) : k_twin_shading;
        D3D12_BARRIER_SYNC after = plan.to_uav ? twin_sync(depth.SyncAfter) : k_twin_shading;
        out->before[out->before_count++] =
            twin_barrier(twin, range, before, ua_access, ua, after, ua_access, ua);
        break;
    }
    }
    // The stencil plane's twin goes along with the depth plane's.
    if (stencil) {
        for (u32 i = 0, n = out->before_count; i < n; i++)
            if (out->before[i].pResource == twin) {
                out->before[out->before_count] = out->before[i];
                out->before[out->before_count++].pResource = stencil;
            }
        for (u32 i = 0, n = out->after_count; i < n; i++)
            if (out->after[i].pResource == twin) {
                out->after[out->after_count] = out->after[i];
                out->after[out->after_count++].pResource = stencil;
            }
    }
}

void depth_twin_record_copy(ID3D12GraphicsCommandList* list, DepthTwinCopy copy, ID3D12Resource* depth,
                            ID3D12Resource* twin, const DepthTwinRange& range, u32 mips) {
    if (copy == DEPTH_TWIN_COPY_NONE)
        return;
    ID3D12Resource* dst = copy == DEPTH_TWIN_COPY_TO_DEPTH ? depth : twin;
    ID3D12Resource* src = copy == DEPTH_TWIN_COPY_TO_DEPTH ? twin : depth;
    // A depth-stencil texture has a stencil plane after the depth one, which the twin hasn't: its depth
    // plane's subresources go one by one (they come first, numbered as the twin's).
    if (range.all && depth->GetDesc().Format != DXGI_FORMAT_R32G8X24_TYPELESS) {
        list->CopyResource(dst, src);
        return;
    }
    // Depth textures copy whole subresources only (no box).
    for (u32 slice = range.first_slice; slice < range.first_slice + range.slice_count; slice++) {
        for (u32 mip = range.first_mip; mip < range.first_mip + range.mip_count; mip++) {
            D3D12_TEXTURE_COPY_LOCATION d = {dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
            D3D12_TEXTURE_COPY_LOCATION s = {src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
            d.SubresourceIndex = s.SubresourceIndex = mip + slice * mips;
            list->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
        }
    }
}

DXGI_FORMAT depth_twin_format(DXGI_FORMAT depth) {
    if (depth == DXGI_FORMAT_R16_TYPELESS || depth == DXGI_FORMAT_R32_TYPELESS)
        return depth;
    // 32-bit float depth with stencil: its depth plane copies to and from R32 textures as it is.
    if (depth == DXGI_FORMAT_R32G8X24_TYPELESS)
        return DXGI_FORMAT_R32_TYPELESS;
    return DXGI_FORMAT_UNKNOWN;
}

void depth_twin_formats(DXGI_FORMAT depth, bool steps, DXGI_FORMAT* plane, DXGI_FORMAT* stencil) {
    *stencil = DXGI_FORMAT_UNKNOWN;
    *plane = depth_twin_format(depth);
    if (depth == DXGI_FORMAT_R24G8_TYPELESS || depth == DXGI_FORMAT_R32G8X24_TYPELESS) {
        *stencil = DXGI_FORMAT_R8_TYPELESS;
        if (depth == DXGI_FORMAT_R24G8_TYPELESS)
            *plane = steps ? DXGI_FORMAT_R16_TYPELESS : DXGI_FORMAT_R32_TYPELESS;
    }
}

bool depth_twin_plane_copies(DXGI_FORMAT depth) {
    return depth != DXGI_FORMAT_R24G8_TYPELESS;
}

bool depth_twin_through_layout(ID3D12Device* device, const D3D12_RESOURCE_DESC& depth,
                               const D3D12_RESOURCE_DESC& plane, DepthTwinThrough* out) {
    u32 count = (u32)depth.MipLevels * depth.DepthOrArraySize;
    if (!count || count > DEPTH_TWIN_THROUGH_MAX)
        return false;
    u64 stencil_bytes = 0;
    // The stencil plane's subresources follow the depth plane's.
    device->GetCopyableFootprints(&depth, count, count, 0, out->stencil, nullptr, nullptr, &stencil_bytes);
    if (stencil_bytes == UINT64_MAX)
        return false;
    // D32S8 copies depth directly between textures. Only stencil uses the buffer.
    u64 size = stencil_bytes;
    if (!depth_twin_plane_copies(depth.Format)) {
        constexpr u64 alignment = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        u64 plane_bytes = 0;
        u64 base = ALIGN_UP(size, alignment);
        device->GetCopyableFootprints(&plane, 0, count, base, out->plane, nullptr, nullptr, &plane_bytes);
        if (plane_bytes == UINT64_MAX)
            return false;
        size = base + plane_bytes;
        u64 depth_bytes = 0;
        base = ALIGN_UP(size, alignment);
        device->GetCopyableFootprints(&depth, 0, count, base, out->depth, nullptr, nullptr, &depth_bytes);
        if (depth_bytes == UINT64_MAX)
            return false;
        size = base + depth_bytes;
    }
    out->count = count;
    out->size = size;
    return true;
}

void depth_twin_record_buffer_copy(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, u32 first,
                                   ID3D12Resource* buffer, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT* footprints,
                                   DXGI_FORMAT format, const DepthTwinRange& range, u32 mips, bool to_buffer) {
    for (u32 slice = range.first_slice; slice < range.first_slice + range.slice_count; slice++) {
        for (u32 mip = range.first_mip; mip < range.first_mip + range.mip_count; mip++) {
            u32 i = mip + slice * mips;
            D3D12_TEXTURE_COPY_LOCATION t = {texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
            t.SubresourceIndex = first + i;
            D3D12_TEXTURE_COPY_LOCATION b = {buffer, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
            b.PlacedFootprint = footprints[i];
            if (format != DXGI_FORMAT_UNKNOWN)
                b.PlacedFootprint.Footprint.Format = format;
            if (to_buffer)
                list->CopyTextureRegion(&b, 0, 0, 0, &t, nullptr);
            else
                list->CopyTextureRegion(&t, 0, 0, 0, &b, nullptr);
        }
    }
}

DXGI_FORMAT depth_twin_view_format(DXGI_FORMAT twin, DXGI_FORMAT view) {
    DXGI_FORMAT plain = twin == DXGI_FORMAT_R16_TYPELESS ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R32_FLOAT;
    if (view == DXGI_FORMAT_UNKNOWN)
        return plain;
    DXGI_FORMAT f = format_desktop_shader_read(view); // depth formats read as their colour equivalents
    if (f == twin)
        return plain; // views can't be typeless
    // The depth plane of 32-bit depth with stencil, which is what the twin holds.
    if (twin == DXGI_FORMAT_R32_TYPELESS &&
        (f == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS || f == DXGI_FORMAT_R32G8X24_TYPELESS))
        return DXGI_FORMAT_R32_FLOAT;
    return f != DXGI_FORMAT_UNKNOWN && format_cast_family(f) == twin ? f : DXGI_FORMAT_UNKNOWN;
}

// --- report ------------------------------------------------------------------------------------------

static volatile long g_counters[DEPTH_TWIN_COUNTER_KINDS];
static volatile long g_any_twin_activity = 0;

void depth_twins_count(DepthTwinCounter counter) {
    if (counter < DEPTH_TWIN_COUNTER_KINDS) {
        InterlockedIncrement(&g_counters[counter]);
        if (!g_any_twin_activity)
            InterlockedExchange(&g_any_twin_activity, 1);
    }
}

void depth_twins_report() {
    if (!g_any_twin_activity)
        return;
    static volatile LONG64 s_next = 0;
    LONG64 now = (LONG64)GetTickCount64();
    LONG64 next = s_next;
    if (now < next || InterlockedCompareExchange64(&s_next, now + 10000, next) != next)
        return;
    long c[DEPTH_TWIN_COUNTER_KINDS];
    long any = 0;
    for (u32 i = 0; i < DEPTH_TWIN_COUNTER_KINDS; i++) {
        c[i] = InterlockedExchange(&g_counters[i], 0);
        any |= c[i];
    }
    if (any)
        LOG_I("d3d12",
              "depth textures with UAV access (last 10 s): %ld twins made, %ld copies twin to depth, %ld "
              "depth to twin, %ld UAV views on twins, %ld UAV views kept null (multisampled, or a view the "
              "twin can't take); %ld depth planes drawn from their twins, %ld given to them (%ld not)",
              c[DEPTH_TWIN_MADE], c[DEPTH_TWIN_COPIES_TO_DEPTH], c[DEPTH_TWIN_COPIES_TO_TWIN],
              c[DEPTH_TWIN_VIEWS], c[DEPTH_TWIN_VIEWS_NULL], c[DEPTH_TWIN_PLANE_PASSES],
              c[DEPTH_TWIN_PLANES_TAKEN], c[DEPTH_TWIN_PLANES_KEPT]);
}
