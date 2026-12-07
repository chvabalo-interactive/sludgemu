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

// Same scope invariants as LARP's enhanced-barrier normalization (vanya890, fb2674c, GPL-3.0-or-later).
D3D12_BARRIER_SYNC console_barrier_sync(D3D12_BARRIER_SYNC sync, D3D12_BARRIER_ACCESS access) {
    if ((sync & D3D12_BARRIER_SYNC_ALL) ||
        (sync == D3D12_BARRIER_SYNC_NONE && access != D3D12_BARRIER_ACCESS_NO_ACCESS))
        return D3D12_BARRIER_SYNC_ALL;
    return sync;
}

void console_barrier_before_injected_read(D3D12_TEXTURE_BARRIER* barrier) {
    if (barrier->SyncAfter == D3D12_BARRIER_SYNC_NONE) {
        barrier->SyncAfter = D3D12_BARRIER_SYNC_ALL;
        barrier->AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
    }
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
