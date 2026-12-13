// Console command arguments made right for desktop D3D12 (hle/d3d12/command_fixups.h) and the GPU
// timestamp conversion to the system clock (gpu/timestamps.h).

#include <math.h>
#include <string.h>

#include "gpu/timestamps.h"
#include "hle/d3d12/command_fixups.h"
#include "test.h"

static void test_syncs() {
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
}

void test_command_fixups() {
    test_syncs();
    test_barrier_scopes();
    test_clear_flags();
    test_samplers();
    test_query_runs();
    test_timestamps();
}
