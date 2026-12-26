#include "hle/d3d12/command_fixups.h"

#include <math.h>

// Sync flag bits with no desktop effect: instruction cache invalidation (bits 0-1, with its range and
// margin forms), the GL1 range/margin modifiers (bits 2-3) and the GL2 volatile/range/margin modifiers
// (bits 11-12).
#define SYNC_NO_DESKTOP_EFFECT 0x0000180Fu

// Flush flag bits with no desktop effect: instruction cache invalidation (bit 29) and the engine
// selectors (bits 31 and 19).
#define FLUSH_NO_DESKTOP_EFFECT 0xA0080000u

bool console_sync_needs_barrier(u32 sync_flags) {
    return (sync_flags & ~SYNC_NO_DESKTOP_EFFECT) != 0;
}

bool console_flush_needs_barrier(u32 flush_flags) {
    return (flush_flags & ~FLUSH_NO_DESKTOP_EFFECT) != 0;
}

D3D12_BARRIER_SYNC console_partial_producers(u32 flags, bool flush, D3D12_COMMAND_LIST_TYPE type) {
    // FlushPipelineX and Sync*OfPipeX encode the same three waits differently.
    const u32 cs = flush ? 0x00020000u : 0x00100000u;
    const u32 vs = flush ? 0x00100000u : 0x00200000u;
    const u32 ps = flush ? 0x01000000u : 0x00400000u;
    flags &= ~(flush ? FLUSH_NO_DESKTOP_EFFECT : SYNC_NO_DESKTOP_EFFECT);
    if (!flags || (flags & ~(cs | vs | ps)) ||
        (type != D3D12_COMMAND_LIST_TYPE_DIRECT && !(type == D3D12_COMMAND_LIST_TYPE_COMPUTE && flags == cs)))
        return D3D12_BARRIER_SYNC_ALL;
    u32 stages = 0;
    if (flags & cs)
        stages |= D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    if (flags & vs)
        stages |= D3D12_BARRIER_SYNC_VERTEX_SHADING;
    if (flags & ps)
        stages |= D3D12_BARRIER_SYNC_PIXEL_SHADING;
    return (D3D12_BARRIER_SYNC)stages;
}

bool console_texture_split(D3D12_TEXTURE_BARRIER* b, D3D12_RESOURCE_BARRIER_FLAGS flags,
                           bool translated_backing, D3D12_RESOURCE_FLAGS resource_flags) {
    // Console-only modifiers such as PREVENT_PIPELINE_FLUSH can accompany either half.
    bool begin = (flags & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY) || b->SyncAfter == D3D12_BARRIER_SYNC_SPLIT;
    bool end = (flags & D3D12_RESOURCE_BARRIER_FLAG_END_ONLY) || b->SyncBefore == D3D12_BARRIER_SYNC_SPLIT;
    if (!begin && !end)
        return true;
    // Decide from fields invariant across the pair, never transient readback/dump state.
    // Tile ownership changes, common-layout mirrors and twin copies cannot be left pending.
    if (translated_backing || (resource_flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS) ||
        b->LayoutBefore == b->LayoutAfter || b->LayoutBefore == D3D12_BARRIER_LAYOUT_UNDEFINED ||
        b->LayoutAfter == D3D12_BARRIER_LAYOUT_UNDEFINED ||
        b->AccessBefore == D3D12_BARRIER_ACCESS_NO_ACCESS || b->AccessAfter == D3D12_BARRIER_ACCESS_NO_ACCESS) {
        if (begin)
            return false;
        // A legacy end still names the producer. An enhanced end does not.
        if (b->SyncBefore == D3D12_BARRIER_SYNC_SPLIT)
            b->SyncBefore = D3D12_BARRIER_SYNC_ALL;
        return true;
    }
    if (begin)
        b->SyncAfter = D3D12_BARRIER_SYNC_SPLIT;
    else
        b->SyncBefore = D3D12_BARRIER_SYNC_SPLIT;
    return true;
}

D3D12_BUFFER_BARRIER console_fill_dependency(ID3D12Resource* buffer, bool immediate) {
    // Only the just-written prefix becomes a source. Desktop buffer barriers
    // cover the entire backing window, not unrelated resources.
    return {immediate ? D3D12_BARRIER_SYNC_ALL : D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE, buffer, 0, UINT64_MAX};
}

D3D12_BARRIER_SYNC console_barrier_sync(D3D12_BARRIER_SYNC sync, D3D12_BARRIER_ACCESS access) {
    if ((sync & D3D12_BARRIER_SYNC_ALL) ||
        (sync == D3D12_BARRIER_SYNC_NONE && access != D3D12_BARRIER_ACCESS_NO_ACCESS))
        return D3D12_BARRIER_SYNC_ALL;
    return sync;
}

// The console states only a buffer can be in. A texture transition that names one of them would ask
// desktop to wait for a stage no texture access can use: index input reads an index buffer, and
// indirect arguments live in a buffer too. Those two are dropped when a texture's sync is derived;
// the vertex/constant buffer and stream output states map to shading stages, which a texture read
// legitimately waits for, so they stay.
static const u32 k_buffer_only_texture_states =
    D3D12_RESOURCE_STATE_INDEX_BUFFER | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;

D3D12_BARRIER_SYNC console_barrier_texture_state_sync(u32 state, D3D12_COMMAND_LIST_TYPE list_type) {
    return console_barrier_state_sync(state & ~k_buffer_only_texture_states, list_type);
}

void console_barrier_before_injected_read(D3D12_TEXTURE_BARRIER* barrier) {
    if (barrier->SyncAfter == D3D12_BARRIER_SYNC_NONE) {
        barrier->SyncAfter = D3D12_BARRIER_SYNC_ALL;
        barrier->AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
    }
}

static const u32 k_compute_valid_syncs =
    D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_RAYTRACING |
    D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT |
    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE |
    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE;

static const u32 k_console_state_present = 0x00100000u;
static const u32 k_console_state_preserve_mask = 0x7e000000u;

void console_barrier_layout_scope(D3D12_BARRIER_LAYOUT layout, D3D12_COMMAND_LIST_TYPE list_type,
                                  bool allow_depth_stencil, D3D12_BARRIER_SYNC* sync,
                                  D3D12_BARRIER_ACCESS* access) {
    if (list_type == D3D12_COMMAND_LIST_TYPE_COPY) {
        *sync = D3D12_BARRIER_SYNC_COPY;
        switch (layout) {
        case D3D12_BARRIER_LAYOUT_COPY_DEST:
            *access = D3D12_BARRIER_ACCESS_COPY_DEST;
            return;
        case D3D12_BARRIER_LAYOUT_COPY_SOURCE:
            *access = D3D12_BARRIER_ACCESS_COPY_SOURCE;
            return;
        case D3D12_BARRIER_LAYOUT_UNDEFINED:
            *access = D3D12_BARRIER_ACCESS_NO_ACCESS;
            return;
        default:
            *access = D3D12_BARRIER_ACCESS_COMMON;
            return;
        }
    }
    const bool direct = list_type == D3D12_COMMAND_LIST_TYPE_DIRECT;
    const u32 shading = list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE
                            ? (D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING)
                            : D3D12_BARRIER_SYNC_ALL_SHADING;
    switch (layout) {
    case D3D12_BARRIER_LAYOUT_UNDEFINED:
        *sync = D3D12_BARRIER_SYNC_ALL;
        *access = D3D12_BARRIER_ACCESS_NO_ACCESS;
        return;
    case D3D12_BARRIER_LAYOUT_GENERIC_READ:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ:
        *sync = (D3D12_BARRIER_SYNC)(shading | D3D12_BARRIER_SYNC_COPY);
        *access =
            (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_SOURCE);
        return;
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ:
        if (direct) {
            u32 s = shading | D3D12_BARRIER_SYNC_COPY;
            u32 a = D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_SOURCE;
            if (allow_depth_stencil) {
                s |= D3D12_BARRIER_SYNC_DEPTH_STENCIL;
                a |= D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ;
            }
            *sync = (D3D12_BARRIER_SYNC)s;
            *access = (D3D12_BARRIER_ACCESS)a;
            return;
        }
        break;
    case D3D12_BARRIER_LAYOUT_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE:
        *sync = (D3D12_BARRIER_SYNC)shading;
        *access = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        return;
    case D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS:
        *sync = (D3D12_BARRIER_SYNC)(shading | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW);
        *access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        return;
    case D3D12_BARRIER_LAYOUT_RENDER_TARGET:
        if (direct) {
            *sync = D3D12_BARRIER_SYNC_RENDER_TARGET;
            *access = D3D12_BARRIER_ACCESS_RENDER_TARGET;
            return;
        }
        break;
    case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE:
        if (direct) {
            *sync = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
            *access = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE;
            return;
        }
        break;
    case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ:
        if (direct) {
            *sync = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
            *access = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ;
            return;
        }
        break;
    case D3D12_BARRIER_LAYOUT_COPY_DEST:
        *sync = D3D12_BARRIER_SYNC_COPY;
        *access = D3D12_BARRIER_ACCESS_COPY_DEST;
        return;
    case D3D12_BARRIER_LAYOUT_COPY_SOURCE:
        *sync = D3D12_BARRIER_SYNC_COPY;
        *access = D3D12_BARRIER_ACCESS_COPY_SOURCE;
        return;
    case D3D12_BARRIER_LAYOUT_RESOLVE_DEST:
        if (direct) {
            *sync = D3D12_BARRIER_SYNC_RESOLVE;
            *access = D3D12_BARRIER_ACCESS_RESOLVE_DEST;
            return;
        }
        break;
    case D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE:
        if (direct) {
            *sync = D3D12_BARRIER_SYNC_RESOLVE;
            *access = D3D12_BARRIER_ACCESS_RESOLVE_SOURCE;
            return;
        }
        break;
    case D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE:
        if (direct) {
            *sync = D3D12_BARRIER_SYNC_PIXEL_SHADING;
            *access = D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE;
            return;
        }
        break;
    default:
        break;
    }
    *sync = D3D12_BARRIER_SYNC_ALL;
    *access = D3D12_BARRIER_ACCESS_COMMON;
}

D3D12_BARRIER_SYNC console_barrier_state_sync(u32 state, D3D12_COMMAND_LIST_TYPE list_type) {
    state &= ~k_console_state_preserve_mask;
    if (list_type == D3D12_COMMAND_LIST_TYPE_COPY)
        return D3D12_BARRIER_SYNC_COPY;
    if (state == D3D12_RESOURCE_STATE_COMMON || (state & k_console_state_present))
        return D3D12_BARRIER_SYNC_ALL;
    const bool compute = list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE;
    const u32 shading = compute ? (D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING)
                                : D3D12_BARRIER_SYNC_ALL_SHADING;
    u32 sync = 0;
    if (state & D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)
        sync |= shading;
    if (state & D3D12_RESOURCE_STATE_INDEX_BUFFER)
        sync |= D3D12_BARRIER_SYNC_INDEX_INPUT;
    if (state & D3D12_RESOURCE_STATE_RENDER_TARGET)
        sync |= D3D12_BARRIER_SYNC_RENDER_TARGET;
    if (state & D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
        sync |= shading | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW;
    if (state & (D3D12_RESOURCE_STATE_DEPTH_WRITE | D3D12_RESOURCE_STATE_DEPTH_READ))
        sync |= D3D12_BARRIER_SYNC_DEPTH_STENCIL;
    if (state & D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
        sync |= D3D12_BARRIER_SYNC_PIXEL_SHADING;
    if (state & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
        sync |= compute ? (D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING)
                        : D3D12_BARRIER_SYNC_NON_PIXEL_SHADING;
    if (state & D3D12_RESOURCE_STATE_STREAM_OUT)
        sync |= D3D12_BARRIER_SYNC_VERTEX_SHADING;
    if (state & D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)
        sync |= D3D12_BARRIER_SYNC_EXECUTE_INDIRECT;
    if (state & (D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_COPY_SOURCE))
        sync |= D3D12_BARRIER_SYNC_COPY;
    if (state & (D3D12_RESOURCE_STATE_RESOLVE_DEST | D3D12_RESOURCE_STATE_RESOLVE_SOURCE))
        sync |= D3D12_BARRIER_SYNC_RESOLVE;
    if (state & D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)
        sync |= D3D12_BARRIER_SYNC_RAYTRACING | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE |
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE;
    if (state & D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE)
        sync |= D3D12_BARRIER_SYNC_PIXEL_SHADING;
    if (compute)
        sync &= k_compute_valid_syncs;
    return sync ? (D3D12_BARRIER_SYNC)sync : D3D12_BARRIER_SYNC_ALL;
}

D3D12_BARRIER_SYNC console_barrier_uav_sync(D3D12_COMMAND_LIST_TYPE list_type) {
    if (list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE)
        return (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING |
                                    D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW);
    if (list_type == D3D12_COMMAND_LIST_TYPE_DIRECT)
        return (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_ALL_SHADING |
                                    D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW);
    return D3D12_BARRIER_SYNC_ALL;
}

bool console_barrier_is_read_only_buffer(D3D12_BARRIER_ACCESS access) {
    const u32 writes = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_STREAM_OUTPUT |
                       D3D12_BARRIER_ACCESS_COPY_DEST |
                       D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE;
    return access != D3D12_BARRIER_ACCESS_COMMON && access != D3D12_BARRIER_ACCESS_NO_ACCESS &&
           ((u32)access & writes) == 0;
}

bool console_barrier_is_read_only_texture(D3D12_BARRIER_ACCESS access) {
    const u32 writes = D3D12_BARRIER_ACCESS_RENDER_TARGET | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS |
                       D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE | D3D12_BARRIER_ACCESS_COPY_DEST |
                       D3D12_BARRIER_ACCESS_RESOLVE_DEST;
    return access != D3D12_BARRIER_ACCESS_COMMON && access != D3D12_BARRIER_ACCESS_NO_ACCESS &&
           ((u32)access & writes) == 0;
}

static bool unordered_access(D3D12_BARRIER_LAYOUT l) {
    return l == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS ||
           l == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS ||
           l == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS;
}

static bool writes_texture(D3D12_BARRIER_LAYOUT l) {
    return l == D3D12_BARRIER_LAYOUT_RENDER_TARGET || l == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE ||
           l == D3D12_BARRIER_LAYOUT_COPY_DEST || l == D3D12_BARRIER_LAYOUT_RESOLVE_DEST ||
           unordered_access(l);
}

bool console_barrier_ends_write(D3D12_BARRIER_LAYOUT before, D3D12_BARRIER_LAYOUT after, bool cpu_reads) {
    if (!writes_texture(before) || after == D3D12_BARRIER_LAYOUT_UNDEFINED)
        return false;
    return !writes_texture(after) || (cpu_reads && unordered_access(before) && unordered_access(after));
}

D3D12_CLEAR_FLAGS console_clear_flags(u32 flags) {
    return (D3D12_CLEAR_FLAGS)(flags & (D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL));
}

// `v` within [lo, hi]; NaN becomes `nan`.
static f32 clamp_lod(f32 v, f32 lo, f32 hi, f32 nan) {
    if (isnan(v))
        return nan;
    return v < lo ? lo : v > hi ? hi : v;
}

void console_sanitize_sampler(D3D12_SAMPLER_DESC2* d, bool aniso_point_mip) {
    u32 filter = (u32)d->Filter;
    bool aniso = (filter & D3D12_ANISOTROPIC_FILTERING_BIT) != 0;
    if (aniso && D3D12_DECODE_MIP_FILTER(filter) == D3D12_FILTER_TYPE_POINT && !aniso_point_mip)
        filter |= (u32)D3D12_FILTER_TYPE_LINEAR << D3D12_MIP_FILTER_SHIFT;
    d->Filter = (D3D12_FILTER)filter;
    // The comparison function stays the title's whatever the filter: on console the instruction decides
    // whether a sample compares (image_sample_c), with the sampler's function, so programs compare through
    // samplers made without a comparison filter too.
    bool comparison = D3D12_DECODE_FILTER_REDUCTION(filter) == D3D12_FILTER_REDUCTION_TYPE_COMPARISON;
    if (d->ComparisonFunc < D3D12_COMPARISON_FUNC_NEVER || d->ComparisonFunc > D3D12_COMPARISON_FUNC_ALWAYS)
        d->ComparisonFunc = comparison ? D3D12_COMPARISON_FUNC_LESS_EQUAL : D3D12_COMPARISON_FUNC_NEVER;
    d->MinLOD = clamp_lod(d->MinLOD, -D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX, 0.0f);
    d->MaxLOD = clamp_lod(d->MaxLOD, -D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX);
    if (d->MaxLOD < d->MinLOD)
        d->MaxLOD = d->MinLOD;
    d->MipLODBias = clamp_lod(d->MipLODBias, D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX, 0.0f);
    if (d->MaxAnisotropy < 1)
        d->MaxAnisotropy = 1;
    else if (d->MaxAnisotropy > D3D12_MAX_MAXANISOTROPY)
        d->MaxAnisotropy = D3D12_MAX_MAXANISOTROPY;
}

// More samples than any render target has (16K x 16K at 16 samples is 2^32), so tests against any
// threshold pass.
#define VISIBLE_SAMPLES (1ull << 40)

u64 console_visible_query_result(D3D12_QUERY_TYPE type) {
    return type == D3D12_QUERY_TYPE_BINARY_OCCLUSION ? 1 : VISIBLE_SAMPLES;
}

static bool query_bit(const volatile long* bits, u32 i) {
    return ((u32)bits[i / 32] >> (i % 32)) & 1;
}

u32 console_query_run(const volatile long* bits, u32 at, u32 end, bool* tainted) {
    bool t = query_bit(bits, at);
    u32 i = at + 1;
    while (i < end && query_bit(bits, i) == t)
        i++;
    *tainted = t;
    return i;
}
