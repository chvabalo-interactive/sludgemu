// Console command arguments made right for desktop D3D12 (hle/d3d12/command_fixups.h) and the GPU
// timestamp conversion to the system clock (gpu/timestamps.h).

#include <math.h>
#include <string.h>

#include "gpu/timestamps.h"
#include "hle/d3d12/allocator_spill.h"
#include "hle/d3d12/command_fixups.h"
#include "test.h"

static void test_syncs() {
    const auto cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    const auto uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    const D3D12_GLOBAL_BARRIER a = {cs, cs, uav, uav};
    CHECK(console_duplicate_global(a, a));
    CHECK(!console_duplicate_global(a, {D3D12_BARRIER_SYNC_ALL, cs, uav, uav}));
    CHECK(!console_duplicate_global(a, {cs, D3D12_BARRIER_SYNC_ALL, uav, uav}));
    CHECK(!console_duplicate_global(a, {cs, cs, D3D12_BARRIER_ACCESS_COMMON, uav}));
    CHECK(!console_duplicate_global(a, {cs, cs, uav, D3D12_BARRIER_ACCESS_COMMON}));
    const D3D12_GLOBAL_BARRIER begin = {cs, D3D12_BARRIER_SYNC_SPLIT, uav, uav};
    const D3D12_GLOBAL_BARRIER end = {D3D12_BARRIER_SYNC_SPLIT, cs, uav, uav};
    CHECK(!console_duplicate_global(begin, begin));
    CHECK(!console_duplicate_global(end, end));

    // Sixteen globals, a texture transition, then a different dependency: the
    // latter belongs after the batch containing the transition, never before it.
    GlobalBarrierRun mixed = {};
    for (u32 i = 0; i < 16; ++i) {
        auto action = mixed.push(a, false, i == 0, 8);
        CHECK(action == (i == 0 ? GlobalBarrierRun::APPEND
                                : i == 8 ? GlobalBarrierRun::FLUSH_AND_APPEND : GlobalBarrierRun::SKIP));
    }
    const D3D12_GLOBAL_BARRIER other = {D3D12_BARRIER_SYNC_ALL, cs, uav, uav};
    CHECK(mixed.push(other, false, true, 8) == GlobalBarrierRun::FLUSH_AND_APPEND);
    CHECK(mixed.push(other, false, true, 8) == GlobalBarrierRun::APPEND);

    GlobalBarrierRun stream = {};
    CHECK(stream.push(a, true, true, 8) == GlobalBarrierRun::APPEND);
    for (u32 i = 0; i < 32; ++i)
        CHECK(stream.push(a, true, true, 8) == GlobalBarrierRun::SKIP);
    CHECK(stream.push(begin, true, true, 8) == GlobalBarrierRun::APPEND);
    CHECK(stream.push(begin, true, false, 8) == GlobalBarrierRun::APPEND);
    CHECK(stream.push(end, true, false, 8) == GlobalBarrierRun::APPEND);
    CHECK(stream.push(end, true, true, 8) == GlobalBarrierRun::APPEND);

    CHECK(!console_sync_needs_barrier(0));
    CHECK(!console_sync_needs_barrier(0x1));             // instruction cache invalidation
    CHECK(!console_sync_needs_barrier(0x3));             // ... over a margin
    CHECK(!console_sync_needs_barrier(0x180F));          // ... with modifiers only
    CHECK(console_sync_needs_barrier(0x00100000));       // compute partial flush
    CHECK(console_sync_needs_barrier(0x00004000 | 0x1)); // GL2 invalidation next to the instruction cache's
    CHECK(console_sync_needs_barrier(0x00000040));       // prefetch parser waits for the micro engine
    CHECK(console_sync_needs_barrier(0x80000000));       // idle
    CHECK(!console_flush_needs_barrier(0));
    CHECK(!console_flush_needs_barrier(0x20000000));              // instruction cache invalidation
    CHECK(!console_flush_needs_barrier(0x80000000 | 0x20000000)); // ... at the prefetch parser
    CHECK(console_flush_needs_barrier(0x00020000));               // compute partial flush
    CHECK(console_flush_needs_barrier(0x00200000));               // idle
}

static void test_split_and_fill() {
    const auto direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
    const auto compute = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    const auto all = D3D12_BARRIER_SYNC_ALL;
    const auto cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    const auto ps = D3D12_BARRIER_SYNC_PIXEL_SHADING;
    const auto split = D3D12_BARRIER_SYNC_SPLIT;
    CHECK(console_partial_producers(0x00100001, false, compute) == cs);
    CHECK(console_partial_producers(0x00020000, true, compute) == cs);
    CHECK(console_partial_producers(0x00500000, false, direct) == (cs | ps));
    CHECK(console_partial_producers(0x00100000, true, direct) == D3D12_BARRIER_SYNC_VERTEX_SHADING);
    CHECK(console_partial_producers(0x00104000, false, direct) == all);
    CHECK(console_partial_producers(0x01000000, true, compute) == all);
    CHECK(console_partial_producers(0x00020000, true, D3D12_COMMAND_LIST_TYPE_COPY) == all);

    const auto none = D3D12_RESOURCE_FLAG_NONE;
    const auto enhanced = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    D3D12_TEXTURE_BARRIER a = {cs, ps, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                               D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                               D3D12_BARRIER_LAYOUT_GENERIC_READ};
    a.Subresources.IndexOrFirstMipLevel = UINT32_MAX;
    D3D12_TEXTURE_BARRIER b = a;
    const auto prevent_flush = (D3D12_RESOURCE_BARRIER_FLAGS)0x10000;
    CHECK(console_texture_split(&a, prevent_flush | D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY, false, none));
    CHECK(console_texture_split(&b, prevent_flush | D3D12_RESOURCE_BARRIER_FLAG_END_ONLY, false, none));
    CHECK(a.SyncBefore == cs && a.SyncAfter == split && b.SyncBefore == split && b.SyncAfter == ps);
    CHECK(a.AccessBefore == b.AccessBefore && a.AccessAfter == b.AccessAfter &&
          a.LayoutBefore == b.LayoutBefore && a.LayoutAfter == b.LayoutAfter &&
          a.Subresources.IndexOrFirstMipLevel == b.Subresources.IndexOrFirstMipLevel);
    CHECK(console_texture_split(&a, enhanced, false, none) && a.SyncAfter == split);
    CHECK(console_texture_split(&b, enhanced, false, none) && b.SyncBefore == split);
    CHECK(!console_texture_split(&a, enhanced, true, none));
    CHECK(!console_texture_split(&a, enhanced, false, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS));
    CHECK(console_texture_split(&b, enhanced, true, none) && b.SyncBefore == all && b.SyncAfter == ps);
    a.LayoutBefore = D3D12_BARRIER_LAYOUT_UNDEFINED;
    CHECK(!console_texture_split(&a, enhanced, false, none));

    ID3D12Resource* window = (ID3D12Resource*)(uintptr_t)1;
    auto first = console_fill_dependency(window, true);
    auto next = console_fill_dependency(window, false);
    CHECK(first.pResource == window && first.SyncBefore == all && first.SyncAfter == D3D12_BARRIER_SYNC_COPY);
    CHECK(next.pResource == window && next.Offset == 0 && next.Size == UINT64_MAX);
    CHECK(next.SyncBefore == D3D12_BARRIER_SYNC_COPY && next.SyncAfter == D3D12_BARRIER_SYNC_COPY);
    CHECK(next.AccessBefore == D3D12_BARRIER_ACCESS_COPY_DEST && next.AccessAfter == D3D12_BARRIER_ACCESS_COPY_SOURCE);
}

static void test_barrier_texture_state_sync() {
    const D3D12_COMMAND_LIST_TYPE direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
    const D3D12_BARRIER_SYNC copy = D3D12_BARRIER_SYNC_COPY;

    // The demonstrated failure: a texture transition whose state named the index buffer bit derived
    // INDEX_INPUT, which no texture access can use, and desktop refused the whole command list. The
    // buffer-only stage goes; the state's other stages stay.
    const u32 read_state = D3D12_RESOURCE_STATE_INDEX_BUFFER | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                           D3D12_RESOURCE_STATE_COPY_SOURCE;
    const D3D12_BARRIER_SYNC s = console_barrier_texture_state_sync(read_state, direct);
    CHECK((s & D3D12_BARRIER_SYNC_INDEX_INPUT) == 0);
    CHECK(s == (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_PIXEL_SHADING | copy));

    // The buffer counterpart keeps INDEX_INPUT: it is still a valid wait for a buffer transition.
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_INDEX_BUFFER | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                     direct) ==
          (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_INDEX_INPUT | D3D12_BARRIER_SYNC_PIXEL_SHADING));

    // Indirect arguments are buffer-only too: EXECUTE_INDIRECT goes, the shading stage stays.
    const D3D12_BARRIER_SYNC ind = console_barrier_texture_state_sync(
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, direct);
    CHECK((ind & D3D12_BARRIER_SYNC_EXECUTE_INDIRECT) == 0);
    CHECK(ind == D3D12_BARRIER_SYNC_NON_PIXEL_SHADING);

    // Nothing else changes: states a texture legitimately names derive exactly what they always did,
    // including GENERIC_READ, which carries both buffer-only bits and still keeps its read stages.
    const u32 texture_states[] = {
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        D3D12_RESOURCE_STATE_STREAM_OUT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        D3D12_RESOURCE_STATE_DEPTH_READ,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE};
    for (u32 i = 0; i < ARRAY_COUNT(texture_states); i++) {
        const u32 state = texture_states[i];
        const u32 buffer_only = D3D12_RESOURCE_STATE_INDEX_BUFFER | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        CHECK(console_barrier_texture_state_sync(state, direct) ==
              console_barrier_state_sync(state & ~buffer_only, direct));
    }
    // GENERIC_READ keeps waiting for the shading stages and the copy that its read states name.
    const D3D12_BARRIER_SYNC generic = console_barrier_texture_state_sync(D3D12_RESOURCE_STATE_GENERIC_READ, direct);
    CHECK((generic & D3D12_BARRIER_SYNC_PIXEL_SHADING) != 0);
    CHECK((generic & D3D12_BARRIER_SYNC_NON_PIXEL_SHADING) != 0);
    CHECK((generic & copy) != 0);
    // Compute lists keep their narrowed stage set.
    CHECK(console_barrier_texture_state_sync(D3D12_RESOURCE_STATE_GENERIC_READ,
                                             D3D12_COMMAND_LIST_TYPE_COMPUTE) ==
          console_barrier_state_sync(D3D12_RESOURCE_STATE_GENERIC_READ & ~(D3D12_RESOURCE_STATE_INDEX_BUFFER |
                                                                          D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
                                     D3D12_COMMAND_LIST_TYPE_COMPUTE));
    // Copy lists still map to the copy stage alone.
    CHECK(console_barrier_texture_state_sync(D3D12_RESOURCE_STATE_GENERIC_READ,
                                             D3D12_COMMAND_LIST_TYPE_COPY) == D3D12_BARRIER_SYNC_COPY);

    // A texture's state derivation never invents a split marker, and the split a title puts on its own
    // barrier is not widened or dropped on the way to desktop.
    CHECK((console_barrier_texture_state_sync(D3D12_RESOURCE_STATE_COPY_DEST, direct) &
           D3D12_BARRIER_SYNC_SPLIT) == 0);
    const D3D12_BARRIER_SYNC split =
        (D3D12_BARRIER_SYNC)(D3D12_BARRIER_SYNC_SPLIT | D3D12_BARRIER_SYNC_COPY);
    CHECK(console_barrier_sync(split, D3D12_BARRIER_ACCESS_COPY_SOURCE) == split);
    const D3D12_GLOBAL_BARRIER combined = {split, D3D12_BARRIER_SYNC_COPY,
                                           D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE};
    CHECK(!console_duplicate_global(combined, combined));
}

static void test_clear_flags() {
    CHECK(console_clear_flags(0) == 0);
    CHECK(console_clear_flags(0x4) == 0); // console-only bits alone: nothing to clear
    CHECK(console_clear_flags(0x5) == D3D12_CLEAR_FLAG_DEPTH);
    CHECK(console_clear_flags(0xFFFFFFFF) == (D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL));
}

static D3D12_SAMPLER_DESC2 sampler(D3D12_FILTER filter) {
    D3D12_SAMPLER_DESC2 d;
    memset(&d, 0, sizeof(d));
    d.Filter = filter;
    d.AddressU = d.AddressV = d.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    d.MaxAnisotropy = 8;
    d.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    d.MaxLOD = 13.0f;
    return d;
}

static void test_samplers() {
    // Anisotropic with point mips: kept where the device has it, linear mips elsewhere.
    D3D12_SAMPLER_DESC2 d = sampler(D3D12_FILTER_MIN_MAG_ANISOTROPIC_MIP_POINT);
    console_sanitize_sampler(&d, true);
    CHECK(d.Filter == D3D12_FILTER_MIN_MAG_ANISOTROPIC_MIP_POINT);
    console_sanitize_sampler(&d, false);
    CHECK(d.Filter == D3D12_FILTER_ANISOTROPIC);
    d = sampler(D3D12_FILTER_COMPARISON_MIN_MAG_ANISOTROPIC_MIP_POINT);
    d.ComparisonFunc = D3D12_COMPARISON_FUNC_LESS;
    console_sanitize_sampler(&d, false);
    CHECK(d.Filter == D3D12_FILTER_COMPARISON_ANISOTROPIC);
    CHECK(d.ComparisonFunc == D3D12_COMPARISON_FUNC_LESS);
    // Point mips without anisotropy stay.
    d = sampler(D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT);
    console_sanitize_sampler(&d, false);
    CHECK(d.Filter == D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT);

    // Comparison functions stay the title's without a comparison filter too (console programs compare by
    // instruction); invalid ones become valid.
    d = sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR);
    d.ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    console_sanitize_sampler(&d, true);
    CHECK(d.ComparisonFunc == D3D12_COMPARISON_FUNC_LESS_EQUAL);
    d = sampler(D3D12_FILTER_MAXIMUM_MIN_MAG_MIP_LINEAR);
    d.ComparisonFunc = (D3D12_COMPARISON_FUNC)0;
    console_sanitize_sampler(&d, true);
    CHECK(d.ComparisonFunc == D3D12_COMPARISON_FUNC_NEVER);
    d = sampler(D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR);
    d.ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    console_sanitize_sampler(&d, true);
    CHECK(d.ComparisonFunc == D3D12_COMPARISON_FUNC_ALWAYS);
    d.ComparisonFunc = (D3D12_COMPARISON_FUNC)0;
    console_sanitize_sampler(&d, true);
    CHECK(d.ComparisonFunc == D3D12_COMPARISON_FUNC_LESS_EQUAL);
    d.ComparisonFunc = (D3D12_COMPARISON_FUNC)9;
    console_sanitize_sampler(&d, true);
    CHECK(d.ComparisonFunc == D3D12_COMPARISON_FUNC_LESS_EQUAL);

    // LODs.
    d = sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR);
    d.MinLOD = NAN;
    d.MaxLOD = NAN;
    d.MipLODBias = NAN;
    console_sanitize_sampler(&d, true);
    CHECK(d.MinLOD == 0.0f && d.MaxLOD == D3D12_FLOAT32_MAX && d.MipLODBias == 0.0f);
    d.MinLOD = -INFINITY;
    d.MaxLOD = INFINITY;
    d.MipLODBias = 100.0f;
    console_sanitize_sampler(&d, true);
    CHECK(d.MinLOD == -D3D12_FLOAT32_MAX && d.MaxLOD == D3D12_FLOAT32_MAX);
    CHECK(d.MipLODBias == D3D12_MIP_LOD_BIAS_MAX);
    d.MipLODBias = -INFINITY;
    d.MinLOD = 4.0f;
    d.MaxLOD = 2.0f;
    console_sanitize_sampler(&d, true);
    CHECK(d.MipLODBias == D3D12_MIP_LOD_BIAS_MIN);
    CHECK(d.MinLOD == 4.0f && d.MaxLOD == 4.0f);
    d.MipLODBias = -0.5f;
    d.MinLOD = -1.0f;
    d.MaxLOD = 9.0f;
    console_sanitize_sampler(&d, true);
    CHECK(d.MipLODBias == -0.5f && d.MinLOD == -1.0f && d.MaxLOD == 9.0f); // valid values stay

    // Anisotropy.
    d.MaxAnisotropy = 0;
    console_sanitize_sampler(&d, true);
    CHECK(d.MaxAnisotropy == 1);
    d.MaxAnisotropy = 64;
    console_sanitize_sampler(&d, true);
    CHECK(d.MaxAnisotropy == 16);
}

static void test_query_runs() {
    CHECK(console_visible_query_result(D3D12_QUERY_TYPE_BINARY_OCCLUSION) == 1);
    CHECK(console_visible_query_result(D3D12_QUERY_TYPE_OCCLUSION) >= (1ull << 32));
    volatile long bits[3] = {0, 0, 0};
    bits[0] = (long)0x80000006u; // queries 1, 2 and 31
    bits[1] = 0x1;               // 32
    bool tainted;
    CHECK(console_query_run(bits, 0, 64, &tainted) == 1 && !tainted);
    CHECK(console_query_run(bits, 1, 64, &tainted) == 3 && tainted);
    CHECK(console_query_run(bits, 3, 64, &tainted) == 31 && !tainted);
    CHECK(console_query_run(bits, 31, 64, &tainted) == 33 && tainted); // across words
    CHECK(console_query_run(bits, 33, 64, &tainted) == 64 && !tainted);
    CHECK(console_query_run(bits, 1, 2, &tainted) == 2 && tainted); // stops at the end
}

static void test_timestamps() {
    CHECK(timestamp_mul_shift32(0, 12345) == 0);
    CHECK(timestamp_mul_shift32(1ull << 32, 7) == 7);
    CHECK(timestamp_mul_shift32(0xffffffffffffffffull, 1ull << 32) == 0xffffffffffffffffull);
    // Against the product split another way: a * b = hi * 2^16 + lo, for a, b below 2^40.
    u64 a = 0x00000089abcdef12ull, b = 0x000000fedcba9876ull;
    u64 lo = (a & 0xffff) * b, hi = (a >> 16) * b;
    CHECK(timestamp_mul_shift32(a, b) == (hi >> 16) + ((((hi & 0xffff) << 16) + lo) >> 32));

    TimestampConversion c;
    CHECK(!timestamp_conversion(0, 0, 0, 10000000, &c));
    CHECK(!timestamp_conversion(0, 1000000000, 0, 1ull << 32, &c));
    // A 1 GHz GPU clock and a 10 MHz system clock.
    CHECK(timestamp_conversion(5000000000ull, 1000000000, 777000000ull, 10000000, &c));
    CHECK(timestamp_to_system(c, 5000000000ull) == 777000000ull);
    u64 later = timestamp_to_system(c, 5000000000ull + 3000000000ull); // 3 s later
    CHECK(later >= 777000000ull + 30000000 - 1 && later <= 777000000ull + 30000000);
    u64 earlier = timestamp_to_system(c, 5000000000ull - 1000000000ull); // 1 s before
    CHECK(earlier >= 777000000ull - 10000000 && earlier <= 777000000ull - 10000000 + 1);
    // The same frequency: one tick each.
    CHECK(timestamp_conversion(100, 10000000, 200, 10000000, &c));
    CHECK(c.ratio == 1ull << 32);
    CHECK(timestamp_to_system(c, 123456789) == 123456789 + 100);
}

static void test_barrier_scopes() {
    const auto none = D3D12_BARRIER_SYNC_NONE;
    const auto all = D3D12_BARRIER_SYNC_ALL;
    const auto copy = D3D12_BARRIER_SYNC_COPY;
    const auto no_access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    const auto common = D3D12_BARRIER_ACCESS_COMMON;
    const auto srv = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    CHECK(console_barrier_sync(none, no_access) == none);
    CHECK(console_barrier_sync(none, common) == all);
    CHECK(console_barrier_sync(none, srv) == all);
    CHECK(console_barrier_sync(all | copy, srv) == all);
    CHECK(console_barrier_sync(copy, common) == copy);

    D3D12_TEXTURE_BARRIER b = {copy, none, D3D12_BARRIER_ACCESS_COPY_DEST, no_access,
                               D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE};
    console_barrier_before_injected_read(&b);
    CHECK(b.SyncAfter == all && b.AccessAfter == common);
    CHECK(b.SyncBefore == copy && b.AccessBefore == D3D12_BARRIER_ACCESS_COPY_DEST);
    CHECK(b.LayoutAfter == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    b.SyncAfter = D3D12_BARRIER_SYNC_PIXEL_SHADING;
    b.AccessAfter = srv;
    console_barrier_before_injected_read(&b);
    CHECK(b.SyncAfter == D3D12_BARRIER_SYNC_PIXEL_SHADING && b.AccessAfter == srv);

    // Layout- and queue-scoped narrowing: zero graphics-only sync bits on COMPUTE or COPY lists.
    const u32 gfx_only_syncs = D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_VERTEX_SHADING |
                               D3D12_BARRIER_SYNC_PIXEL_SHADING | D3D12_BARRIER_SYNC_RENDER_TARGET |
                               D3D12_BARRIER_SYNC_DEPTH_STENCIL | D3D12_BARRIER_SYNC_RESOLVE |
                               D3D12_BARRIER_SYNC_INDEX_INPUT | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING;
    D3D12_BARRIER_SYNC s = none;
    D3D12_BARRIER_ACCESS a = no_access;

    console_barrier_layout_scope(D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT, false, &s,
                                 &a);
    CHECK(s == all && a == no_access);
    console_barrier_layout_scope(D3D12_BARRIER_LAYOUT_COMMON, D3D12_COMMAND_LIST_TYPE_DIRECT, false, &s, &a);
    CHECK(s == all && a == common);
    console_barrier_layout_scope(D3D12_BARRIER_LAYOUT_GENERIC_READ, D3D12_COMMAND_LIST_TYPE_DIRECT, false, &s,
                                 &a);
    CHECK(s == (D3D12_BARRIER_SYNC_ALL_SHADING | copy) && a == (srv | D3D12_BARRIER_ACCESS_COPY_SOURCE));
    console_barrier_layout_scope(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
                                 D3D12_COMMAND_LIST_TYPE_DIRECT, true, &s, &a);
    CHECK(s == (D3D12_BARRIER_SYNC_ALL_SHADING | copy | D3D12_BARRIER_SYNC_DEPTH_STENCIL) &&
          a == (srv | D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ));
    console_barrier_layout_scope(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
                                 D3D12_COMMAND_LIST_TYPE_DIRECT, false, &s, &a);
    CHECK(s == (D3D12_BARRIER_SYNC_ALL_SHADING | copy) && a == (srv | D3D12_BARRIER_ACCESS_COPY_SOURCE));
    console_barrier_layout_scope(D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_COMMAND_LIST_TYPE_DIRECT, false,
                                 &s, &a);
    CHECK(s == D3D12_BARRIER_SYNC_RENDER_TARGET && a == D3D12_BARRIER_ACCESS_RENDER_TARGET);
    console_barrier_layout_scope(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                 true, &s, &a);
    CHECK(s == D3D12_BARRIER_SYNC_DEPTH_STENCIL && a == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE);
    console_barrier_layout_scope(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_COMMAND_LIST_TYPE_DIRECT, false,
                                 &s, &a);
    CHECK(s == (D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW) &&
          a == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    console_barrier_layout_scope(D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_COMMAND_LIST_TYPE_DIRECT, false, &s,
                                 &a);
    CHECK(s == copy && a == D3D12_BARRIER_ACCESS_COPY_DEST);

    // Compute list never gets graphics-only sync bits.
    const D3D12_BARRIER_LAYOUT check_layouts[] = {
        D3D12_BARRIER_LAYOUT_UNDEFINED,       D3D12_BARRIER_LAYOUT_COMMON,
        D3D12_BARRIER_LAYOUT_GENERIC_READ,    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_RENDER_TARGET,   D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        D3D12_BARRIER_LAYOUT_COPY_DEST,       D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    };
    for (u32 i = 0; i < ARRAY_COUNT(check_layouts); i++) {
        console_barrier_layout_scope(check_layouts[i], D3D12_COMMAND_LIST_TYPE_COMPUTE, true, &s, &a);
        CHECK(((u32)s & gfx_only_syncs) == 0);
        console_barrier_layout_scope(check_layouts[i], D3D12_COMMAND_LIST_TYPE_COPY, true, &s, &a);
        CHECK(s == copy);
    }

    // Legacy state -> sync mapping across DIRECT, COMPUTE, and COPY.
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_COMMON, D3D12_COMMAND_LIST_TYPE_DIRECT) == all);
    CHECK(console_barrier_state_sync(0x00100000u, D3D12_COMMAND_LIST_TYPE_DIRECT) == all); // console PRESENT
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_COMMAND_LIST_TYPE_DIRECT) ==
          D3D12_BARRIER_SYNC_RENDER_TARGET);
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_COMMAND_LIST_TYPE_DIRECT) ==
          D3D12_BARRIER_SYNC_DEPTH_STENCIL);
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                     D3D12_COMMAND_LIST_TYPE_DIRECT) == D3D12_BARRIER_SYNC_PIXEL_SHADING);
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                     D3D12_COMMAND_LIST_TYPE_DIRECT) == D3D12_BARRIER_SYNC_NON_PIXEL_SHADING);
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                     D3D12_COMMAND_LIST_TYPE_COMPUTE) ==
          (D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING));
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                                     D3D12_COMMAND_LIST_TYPE_DIRECT) == D3D12_BARRIER_SYNC_ALL_SHADING);
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_INDEX_BUFFER, D3D12_COMMAND_LIST_TYPE_DIRECT) ==
          D3D12_BARRIER_SYNC_INDEX_INPUT);
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                                     D3D12_COMMAND_LIST_TYPE_DIRECT) == D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_COMMAND_LIST_TYPE_DIRECT) == copy);
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                                     D3D12_COMMAND_LIST_TYPE_COMPUTE) ==
          (D3D12_BARRIER_SYNC_RAYTRACING | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE |
           D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE));
    CHECK(console_barrier_state_sync(D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_COMMAND_LIST_TYPE_COPY) ==
          copy);
    CHECK(
        ((u32)console_barrier_state_sync(D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_COMMAND_LIST_TYPE_COMPUTE) &
         gfx_only_syncs) == 0);

    // Narrowed UAV syncs.
    CHECK(console_barrier_uav_sync(D3D12_COMMAND_LIST_TYPE_DIRECT) ==
          (D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW));
    CHECK(console_barrier_uav_sync(D3D12_COMMAND_LIST_TYPE_COMPUTE) ==
          (D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING |
           D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW));
    CHECK(((u32)console_barrier_uav_sync(D3D12_COMMAND_LIST_TYPE_COMPUTE) & gfx_only_syncs) == 0);

    // Read-only classification for buffer and texture no-op elimination.
    CHECK(console_barrier_is_read_only_buffer(srv));
    CHECK(console_barrier_is_read_only_buffer(
        (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_VERTEX_BUFFER | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER |
                               D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT | D3D12_BARRIER_ACCESS_COPY_SOURCE)));
    CHECK(!console_barrier_is_read_only_buffer(common));
    CHECK(!console_barrier_is_read_only_buffer(no_access));
    CHECK(!console_barrier_is_read_only_buffer(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS));
    CHECK(!console_barrier_is_read_only_buffer((D3D12_BARRIER_ACCESS)(srv | D3D12_BARRIER_ACCESS_COPY_DEST)));
    CHECK(!console_barrier_is_read_only_buffer(D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE));

    CHECK(console_barrier_is_read_only_texture(srv));
    CHECK(console_barrier_is_read_only_texture(
        (D3D12_BARRIER_ACCESS)(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ | D3D12_BARRIER_ACCESS_COPY_SOURCE)));
    CHECK(!console_barrier_is_read_only_texture(common));
    CHECK(!console_barrier_is_read_only_texture(no_access));
    CHECK(!console_barrier_is_read_only_texture(D3D12_BARRIER_ACCESS_RENDER_TARGET));
    CHECK(!console_barrier_is_read_only_texture(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS));
    CHECK(!console_barrier_is_read_only_texture(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE));
    CHECK(!console_barrier_is_read_only_texture(D3D12_BARRIER_ACCESS_COPY_DEST));
    CHECK(!console_barrier_is_read_only_texture(D3D12_BARRIER_ACCESS_RESOLVE_DEST));

    // The end of a pass writing a texture: leaving its layout, or, for one the CPU reads, staying in the
    // unordered access one.
    const D3D12_BARRIER_LAYOUT target = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    const D3D12_BARRIER_LAYOUT uav = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    const D3D12_BARRIER_LAYOUT read = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    const bool either[2] = {false, true};
    for (bool cpu_reads : either) {
        CHECK(console_barrier_ends_write(target, read, cpu_reads));
        CHECK(console_barrier_ends_write(uav, read, cpu_reads));
        CHECK(console_barrier_ends_write(D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_COMMON,
                                         cpu_reads));
        CHECK(!console_barrier_ends_write(read, uav, cpu_reads));
        CHECK(!console_barrier_ends_write(read, read, cpu_reads));
        CHECK(!console_barrier_ends_write(target, uav, cpu_reads));
        CHECK(!console_barrier_ends_write(uav, D3D12_BARRIER_LAYOUT_UNDEFINED, cpu_reads));
        CHECK(console_barrier_ends_write(uav, uav, cpu_reads) == cpu_reads);
    }
}

static void test_ready_tail_pool() {
    ReadyTailPoolState p = {};
    void* retired[READY_TAIL_POOL_MAX + 16];
    u32 ret_n = 0;

    // LIFO pop order and empty behavior.
    void* a = (void*)(uintptr_t)0x1001;
    void* b = (void*)(uintptr_t)0x1002;
    void* c = (void*)(uintptr_t)0x1003;
    void* batch3[3] = {a, b, c};
    CHECK(ready_tail_pool_push(&p, batch3, 3, 1000, retired, ARRAY_COUNT(retired)) == 0);
    CHECK(p.count == 3);
    CHECK(ready_tail_pool_pop(&p, 1000, retired, ARRAY_COUNT(retired), &ret_n) == c && ret_n == 0);
    CHECK(ready_tail_pool_pop(&p, 1000, retired, ARRAY_COUNT(retired), &ret_n) == b && ret_n == 0);
    CHECK(ready_tail_pool_pop(&p, 1000, retired, ARRAY_COUNT(retired), &ret_n) == a && ret_n == 0);
    CHECK(ready_tail_pool_pop(&p, 1000, retired, ARRAY_COUNT(retired), &ret_n) == nullptr && ret_n == 0);

    // Overflow beyond READY_TAIL_POOL_MAX returns excess items for lock-free retirement.
    void* many[READY_TAIL_POOL_MAX + 8];
    for (u32 i = 0; i < ARRAY_COUNT(many); i++)
        many[i] = (void*)(uintptr_t)(0x2000 + i);
    ret_n = ready_tail_pool_push(&p, many, ARRAY_COUNT(many), 2000, retired, ARRAY_COUNT(retired));
    CHECK(p.count == READY_TAIL_POOL_MAX);
    CHECK(ret_n == 8);
    for (u32 i = 0; i < 8; i++)
        CHECK(retired[i] == many[READY_TAIL_POOL_MAX + i]);

    // Idle expiry after READY_TAIL_POOL_IDLE_MS + throttled trim step + LIFO order preservation.
    p = {};
    void* old1[2] = {a, b};
    CHECK(ready_tail_pool_push(&p, old1, 2, 1000, retired, ARRAY_COUNT(retired)) == 0);
    void* fresh1[1] = {c};
    CHECK(ready_tail_pool_push(&p, fresh1, 1, 10000, retired, ARRAY_COUNT(retired)) == 0);
    // Clock skew (now < parked_ms) never expires entries.
    CHECK(ready_tail_pool_trim(&p, 500, retired, ARRAY_COUNT(retired)) == 0);
    CHECK(p.count == 3);
    // At t = 16000 (5000+ ms after last_trim_ms=10000, and 15000 ms after parked_ms=1000): a & b expire, c
    // survives.
    ret_n = ready_tail_pool_trim(&p, 16000, retired, ARRAY_COUNT(retired));
    CHECK(ret_n == 2 && retired[0] == a && retired[1] == b);
    CHECK(p.count == 1 && p.entries[0].list == c);
    // Within READY_TAIL_POOL_TRIM_STEP_MS of last_trim_ms (16000): trim is skipped even if an entry is old.
    void* d = (void*)(uintptr_t)0x1004;
    void* d_arr[1] = {d};
    CHECK(ready_tail_pool_push(&p, d_arr, 1, 16000, retired, ARRAY_COUNT(retired)) == 0);
    p.entries[0].parked_ms = 1000; // simulate c aged past idle
    CHECK(ready_tail_pool_trim(&p, 18000, retired, ARRAY_COUNT(retired)) == 0);
    CHECK(p.count == 2);
    // Once READY_TAIL_POOL_TRIM_STEP_MS elapses (16000 + 5000 = 21000), aged c is retired and fresh d stays.
    ret_n = ready_tail_pool_trim(&p, 21000, retired, ARRAY_COUNT(retired));
    CHECK(ret_n == 1 && retired[0] == c);
    CHECK(p.count == 1 && ready_tail_pool_pop(&p, 21000, retired, ARRAY_COUNT(retired), &ret_n) == d);
}

void test_command_fixups() {
    test_syncs();
    test_split_and_fill();
    test_barrier_scopes();
    test_barrier_texture_state_sync();
    test_clear_flags();
    test_samplers();
    test_query_runs();
    test_timestamps();
    test_ready_tail_pool();
}
