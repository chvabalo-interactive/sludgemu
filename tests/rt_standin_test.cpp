// GPU regression tests for raytracing stand-in node passes (rt_instances, rt_vertices, rt_nodes/cs_leaves):
// verifies the console WorldToObject inverse transform layout at instance node bytes 64-111 and Transform3x4
// baking into bottom-level vertices and stand-in triangle leaf nodes.

#include <math.h>
#include <string.h>

#include "dxil_test_gpu.h"
#include "gpu/rt_structures.h"
#include "shaders/rt_indices_cs.h"
#include "shaders/rt_instances_cs.h"
#include "shaders/rt_leaves_cs.h"
#include "shaders/rt_vertices_cs.h"
#include "test.h"

static void rt_release(IUnknown* object) {
    if (object)
        object->Release();
}

static ID3D12Resource* rt_buffer(ID3D12Device* device, D3D12_HEAP_TYPE type, D3D12_RESOURCE_FLAGS flags,
                                 D3D12_RESOURCE_STATES state, u64 bytes) {
    D3D12_HEAP_PROPERTIES heap = {type};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ID3D12Resource* r = nullptr;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

static void rt_buffer_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* r,
                              D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_ACCESS access_before,
                              D3D12_BARRIER_SYNC sync_after, D3D12_BARRIER_ACCESS access_after) {
    D3D12_BUFFER_BARRIER b = {sync_before, sync_after, access_before, access_after, r, 0, UINT64_MAX};
    D3D12_BARRIER_GROUP group = {D3D12_BARRIER_TYPE_BUFFER, 1};
    group.pBufferBarriers = &b;
    list->Barrier(1, &group);
}

struct RtComputePass {
    ID3D12RootSignature* signature;
    ID3D12PipelineState* pipeline;
};

static bool rt_make_pass(ID3D12Device* device, const void* code, usize bytes, RtComputePass& out) {
    out = {};
    if (FAILED(device->CreateRootSignature(0, code, bytes, IID_PPV_ARGS(&out.signature))))
        return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = out.signature;
    d.CS = {code, bytes};
    if (FAILED(device->CreateComputePipelineState(&d, IID_PPV_ARGS(&out.pipeline)))) {
        rt_release(out.signature);
        out.signature = nullptr;
        return false;
    }
    return true;
}

static void rt_free_pass(RtComputePass& p) {
    rt_release(p.pipeline);
    rt_release(p.signature);
    p = {};
}

static bool rt_submit_and_wait(Gpu& g, ID3D12GraphicsCommandList7* list) {
    if (FAILED(list->Close()))
        return false;
    ID3D12CommandList* lists[] = {list};
    g.queue->ExecuteCommandLists(1, lists);
    g.queue->Signal(g.fence, ++g.fence_value);
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!done)
        return false;
    g.fence->SetEventOnCompletion(g.fence_value, done);
    WaitForSingleObject(done, 10000);
    CloseHandle(done);
    return g.fence->GetCompletedValue() >= g.fence_value;
}

static bool near_f32(f32 a, f32 b, f32 eps = 1e-4f) {
    return fabsf(a - b) <= eps;
}

static void mul3x4(const f32 m[12], const f32 p[3], f32 out[3]) {
    out[0] = m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3];
    out[1] = m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7];
    out[2] = m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11];
}

static void cross3(const f32 a[3], const f32 b[3], f32 out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

// Verifies rt_instances.hlsl writes the header root pointer (0x15 at +48), ObjectToWorld at +0..+47,
// metadata + nodes_key at +48..+63, instance index and parent (the root) at +112, and WorldToObject packed as
// (t.xyz, inv[0..2].xyz) across bytes +64..+111 matching the console BVH instance node layout.
static void test_rt_instances_layout(Gpu& g, ID3D12GraphicsCommandList7* list, const RtComputePass& pass) {
    const u32 dir_bits = 4;
    const u32 dir_entries = 1u << dir_bits;
    const u32 dir_probes = 4;
    const u32 dir_hash = 0x9E3779B1u;
    const u32 dir_bytes = dir_entries * 32;
    const u32 instance_count = 2;
    const u32 src_bytes = instance_count * 64;
    const u32 nodes_bytes = (instance_count + 1) * 128;

    ID3D12Resource* dir_up = rt_buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                       D3D12_RESOURCE_STATE_GENERIC_READ, dir_bytes);
    ID3D12Resource* src_up = rt_buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                       D3D12_RESOURCE_STATE_GENERIC_READ, src_bytes);
    ID3D12Resource* dst_uav =
        rt_buffer(g.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                  D3D12_RESOURCE_STATE_COMMON, src_bytes);
    ID3D12Resource* nodes_uav =
        rt_buffer(g.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                  D3D12_RESOURCE_STATE_COMMON, nodes_bytes);
    ID3D12Resource* rb = rt_buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST, src_bytes + nodes_bytes);
    CHECK(dir_up && src_up && dst_uav && nodes_uav && rb);
    if (!dir_up || !src_up || !dst_uav || !nodes_uav || !rb) {
        rt_release(rb);
        rt_release(nodes_uav);
        rt_release(dst_uav);
        rt_release(src_up);
        rt_release(dir_up);
        return;
    }

    const u64 title_as[2] = {0x0000001000012300ull, 0x00000010000ABC00ull};
    const u64 desktop_as[2] = {0x0000002000045600ull, 0x00000020000DEF00ull};
    const u64 leaves_as[2] = {0x000000FF00078900ull, 0x000000FF00123400ull};

    u8* dir_ptr = nullptr;
    u8* src_ptr = nullptr;
    CHECK(SUCCEEDED(dir_up->Map(0, nullptr, (void**)&dir_ptr)));
    CHECK(SUCCEEDED(src_up->Map(0, nullptr, (void**)&src_ptr)));
    memset(dir_ptr, 0, dir_bytes);
    memset(src_ptr, 0, src_bytes);

    for (u32 i = 0; i < 2; i++) {
        u32 key = (u32)(title_as[i] >> 8);
        u32 slot = (key * dir_hash) >> (32 - dir_bits);
        while (((u64*)(dir_ptr + slot * 32))[0] != 0)
            slot = (slot + 1) & (dir_entries - 1);
        u64* e = (u64*)(dir_ptr + slot * 32);
        e[0] = title_as[i];
        e[1] = desktop_as[i];
        e[2] = leaves_as[i];
        e[3] = 0;
    }

    const f32 xforms[2][12] = {
        {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f},
        {1.6f, -0.3f, 1.8f, 10.5f, 1.2f, 0.4f, -2.4f, -4.25f, 0.0f, 0.5f, 0.6f, 7.75f},
    };
    const u32 d3_x[2] = {(0x60u << 24) | 0x012345u, (0x04u << 24) | 0x06789Au};
    const u32 d3_y[2] = {(0x05u << 24) | 0x000007u, (0x03u << 24) | 0x000011u};

    for (u32 i = 0; i < 2; i++) {
        u8* dst = src_ptr + i * 64;
        memcpy(dst, xforms[i], 48);
        u32 meta[4] = {d3_x[i], d3_y[i], (u32)title_as[i], (u32)(title_as[i] >> 32)};
        memcpy(dst + 48, meta, 16);
    }
    dir_up->Unmap(0, nullptr);
    src_up->Unmap(0, nullptr);

    g.allocator->Reset();
    list->Reset(g.allocator, nullptr);
    u32 params[5] = {instance_count, 0, dir_bits, dir_probes, dir_hash};
    list->SetComputeRootSignature(pass.signature);
    list->SetPipelineState(pass.pipeline);
    list->SetComputeRoot32BitConstants(0, 5, params, 0);
    list->SetComputeRootShaderResourceView(1, dir_up->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(2, src_up->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(3, dst_uav->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(4, nodes_uav->GetGPUVirtualAddress());
    list->Dispatch(1, 1, 1);
    rt_buffer_barrier(list, dst_uav, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                      D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COPY,
                      D3D12_BARRIER_ACCESS_COPY_SOURCE);
    rt_buffer_barrier(list, nodes_uav, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                      D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COPY,
                      D3D12_BARRIER_ACCESS_COPY_SOURCE);
    list->CopyBufferRegion(rb, 0, dst_uav, 0, src_bytes);
    list->CopyBufferRegion(rb, src_bytes, nodes_uav, 0, nodes_bytes);
    CHECK(rt_submit_and_wait(g, list));

    const u8* out = nullptr;
    CHECK(SUCCEEDED(rb->Map(0, nullptr, (void**)&out)));
    if (out) {
        const u8* nodes = out + src_bytes;
        // Header node: zero except root pointer 0x15 at +48.
        for (u32 b = 0; b < 128; b += 4) {
            u32 w = *(const u32*)(nodes + b);
            CHECK(w == (b == 48 ? 0x15u : 0u));
        }
        const f32 o_w[3] = {3.25f, -8.5f, 14.0f};
        const f32 d_w[3] = {-0.6f, 0.7f, -0.3872983f};
        for (u32 i = 0; i < 2; i++) {
            const u8* node = nodes + (i + 1) * 128;
            // ObjectToWorld at +0..+47.
            const f32* o2w = (const f32*)node;
            for (u32 k = 0; k < 12; k++)
                CHECK(near_f32(o2w[k], xforms[i][k], 1e-6f));
            // Metadata + nodes_key at +48..+63, instance index and parent at +112..+127.
            const u32* meta = (const u32*)(node + 48);
            u32 expected_key = (u32)(leaves_as[i] >> 8);
            CHECK(meta[0] == d3_x[i]);
            CHECK(meta[1] == d3_y[i]);
            CHECK(meta[2] == 0u);
            CHECK(meta[3] == expected_key);
            const u32* tail = (const u32*)(node + 112);
            CHECK(tail[0] == i && tail[1] == 0x15u && tail[2] == 0u && tail[3] == 0u);

            // Inverse transform at +64..+111 read in console layout: (t.xyz, inv[0..2].xyz).
            const f32* inv = (const f32*)(node + 64);
            const f32 t[3] = {inv[0], inv[1], inv[2]};
            const f32 r0[3] = {inv[3], inv[4], inv[5]};
            const f32 r1[3] = {inv[6], inv[7], inv[8]};
            const f32 r2[3] = {inv[9], inv[10], inv[11]};
            f32 o_obj[3] = {
                r0[0] * o_w[0] + r0[1] * o_w[1] + r0[2] * o_w[2] + t[0],
                r1[0] * o_w[0] + r1[1] * o_w[1] + r1[2] * o_w[2] + t[1],
                r2[0] * o_w[0] + r2[1] * o_w[1] + r2[2] * o_w[2] + t[2],
            };
            f32 d_obj[3] = {
                r0[0] * d_w[0] + r0[1] * d_w[1] + r0[2] * d_w[2],
                r1[0] * d_w[0] + r1[1] * d_w[1] + r1[2] * d_w[2],
                r2[0] * d_w[0] + r2[1] * d_w[1] + r2[2] * d_w[2],
            };
            const f32 dists[2] = {0.0f, 2.75f};
            for (u32 di = 0; di < 2; di++) {
                f32 p_obj[3] = {o_obj[0] + dists[di] * d_obj[0], o_obj[1] + dists[di] * d_obj[1],
                                o_obj[2] + dists[di] * d_obj[2]};
                f32 p_w[3];
                mul3x4(xforms[i], p_obj, p_w);
                CHECK(near_f32(p_w[0], o_w[0] + dists[di] * d_w[0]));
                CHECK(near_f32(p_w[1], o_w[1] + dists[di] * d_w[1]));
                CHECK(near_f32(p_w[2], o_w[2] + dists[di] * d_w[2]));
            }
        }
        rb->Unmap(0, nullptr);
    }

    rt_release(rb);
    rt_release(nodes_uav);
    rt_release(dst_uav);
    rt_release(src_up);
    rt_release(dir_up);
}

// Verifies rt_vertices.hlsl bakes Transform3x4 for both KIND_FLOAT3 and KIND_QUANTIZED, rejects pre- and
// post-transform non-finite/out-of-range coordinates with NaN in .x, and feeds transformed positions into
// rt_nodes.hlsl (cs_leaves) so stand-in leaf nodes carry exact transformed vertices and normals.
static void test_rt_vertices_and_leaves(Gpu& g, ID3D12GraphicsCommandList7* list, const RtComputePass& vpass,
                                        const RtComputePass& lpass, const RtComputePass& indices) {
    const u32 upload_bytes = 4096;
    const u32 dst_bytes = 256;
    const u32 nodes_bytes = 80 * 64;

    ID3D12Resource* up = rt_buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_GENERIC_READ, upload_bytes);
    ID3D12Resource* verts_uav =
        rt_buffer(g.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                  D3D12_RESOURCE_STATE_COMMON, dst_bytes);
    ID3D12Resource* nodes_uav =
        rt_buffer(g.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                  D3D12_RESOURCE_STATE_COMMON, nodes_bytes);
    ID3D12Resource* rb = rt_buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST, dst_bytes + nodes_bytes);
    CHECK(up && verts_uav && nodes_uav && rb);
    if (!up || !verts_uav || !nodes_uav || !rb) {
        rt_release(rb);
        rt_release(nodes_uav);
        rt_release(verts_uav);
        rt_release(up);
        return;
    }

    // Upload layout:
    // +0:    4 KIND_FLOAT3 vertices (3 finite triangle corners + 1 +Inf corner)
    // +256:  non-trivial 3x4 transform (rotation + non-uniform scale + translation)
    // +512:  overflowing 3x4 transform (translation = 1e20f > MAX_COORDINATE)
    // +768:  KIND_QUANTIZED header (32B) + 3 quantized vertices (24B)
    const f32 f3_in[4][3] = {
        {1.0f, 2.0f, -0.5f},
        {3.5f, 2.0f, -0.5f},
        {1.0f, 5.0f, 1.5f},
        {0.0f, 0.0f, 0.0f}, // patched to +Inf in .y below
    };
    const f32 xform[12] = {
        0.0f,  -2.0f, 0.5f,  12.25f, //
        1.5f,  0.0f,  -1.0f, -6.5f,  //
        0.25f, 0.75f, 2.0f,  3.75f,  //
    };
    const f32 overflow_xform[12] = {
        1.0f, 0.0f, 0.0f, 1e20f, //
        0.0f, 1.0f, 0.0f, 0.0f,  //
        0.0f, 0.0f, 1.0f, 0.0f,  //
    };
    // Quantized header (order=0 -> (C, B, A)): offset_abc, order, scale_abc, pad.
    const f32 q_off[3] = {-10.0f, 4.0f, 2.0f};
    const f32 q_scale[3] = {0.25f, 0.5f, 1.0f};
    const u32 q_abc[3][3] = {
        {10, 20, 30},
        {50, 20, 30},
        {10, 60, 45},
    };
    f32 q_decoded[3][3];
    for (u32 i = 0; i < 3; i++) {
        f32 a = q_off[0] + q_scale[0] * (f32)q_abc[i][0];
        f32 b = q_off[1] + q_scale[1] * (f32)q_abc[i][1];
        f32 c = q_off[2] + q_scale[2] * (f32)q_abc[i][2];
        // order == 0 -> (C, B, A)
        q_decoded[i][0] = c;
        q_decoded[i][1] = b;
        q_decoded[i][2] = a;
    }

    u8* up_ptr = nullptr;
    CHECK(SUCCEEDED(up->Map(0, nullptr, (void**)&up_ptr)));
    memset(up_ptr, 0, upload_bytes);
    memcpy(up_ptr, f3_in, sizeof(f3_in));
    u32 pos_inf = 0x7F800000u;
    memcpy(up_ptr + 3 * 12 + 4, &pos_inf, 4);
    memcpy(up_ptr + 256, xform, sizeof(xform));
    memcpy(up_ptr + 512, overflow_xform, sizeof(overflow_xform));
    // Quantized header at +768.
    memcpy(up_ptr + 768 + 0, q_off, 12);
    u32 q_order = 0;
    memcpy(up_ptr + 768 + 12, &q_order, 4);
    memcpy(up_ptr + 768 + 16, q_scale, 12);
    for (u32 i = 0; i < 3; i++) {
        u32 a = q_abc[i][0], b = q_abc[i][1], c = q_abc[i][2];
        u32 q0 = (a << 8) | (b & 0xFFu);
        u32 q1 = ((b >> 8) & 0xFFFFu) | (c << 16);
        u32 pair[2] = {q0, q1};
        memcpy(up_ptr + 768 + 32 + i * 8, pair, 8);
    }
    const u16 snorm4[][4] = {{0x8000, 0, 32767, 123}, {0, 32767, 0, 456}, {32767, 0, 0x8001, 789}};
    const u16 snorm2[][2] = {{0x8000, 0}, {0, 32767}, {32767, 0}};
    const u16 order[] = {2, 1, 0, 1, 0, 2};
    memcpy(up_ptr + 1024, snorm4, sizeof(snorm4));
    memcpy(up_ptr + 1088, snorm2, sizeof(snorm2));
    memcpy(up_ptr + 1152, order, sizeof(order));
    // Two geometries share indices. Only lane zero of the second group is live.
    const RtLeafRow rows[] = {
        {{65, 2, 1, RT_LEAF_HEADER | RT_LEAF_INDEXED}, 1280, 1536, 0},
        {{65, 2, 1, RT_LEAF_HEADER | RT_LEAF_INDEXED}, 1280, 1536, 64},
        {{1, 67, 0x201, RT_LEAF_INDEXED}, 1344, 1536, 0},
    };
    memcpy(up_ptr + 1280, f3_in, 36);
    memcpy(up_ptr + 1344, q_decoded, 36);
    for (u32 i = 0; i < 65 * 3; i++)
        ((u32*)(up_ptr + 1536))[i] = 2 - i % 3;
    memcpy(up_ptr + 2560, rows, sizeof(rows));
    // Mixed index formats, with an unaligned halfword, a partial second group, a
    // flipped cluster and an invalid vertex. Offsets refer to the same input buffer.
    const u32 cluster[] = {1, 1, 3, 0, 0, 0, 0, (1 << 7) | (2 << 14), 1 << 16, 2};
    const RtIndexRow index_rows[] = {
        {65, 3, RT_INDEX_32, 1536, 0, 0, 0},
        {65, 3, RT_INDEX_32, 1536, 0, 0, 64},
        {1, 3, RT_INDEX_16, 1154, 0, 800, 0},
        {1, 3, RT_INDEX_CLUSTERS, 2816, 1, 816, 0},
        {1, 2, RT_INDEX_32, 1536, 0, 832, 0},
    };
    memcpy(up_ptr + 2816, cluster, sizeof(cluster));
    memcpy(up_ptr + 3072, index_rows, sizeof(index_rows));
    up->Unmap(0, nullptr);

    const u64 up_va = up->GetGPUVirtualAddress();
    const u64 verts_va = verts_uav->GetGPUVirtualAddress();
    const u64 nodes_va = nodes_uav->GetGPUVirtualAddress();

    auto run_case = [&](u64 src_va, u32 stride, u32 kind, u32 count, u64 xform_va, u32 triangles,
                        u32 geom_word) -> bool {
        g.allocator->Reset();
        list->Reset(g.allocator, nullptr);
        u32 vparams[5] = {count, stride, kind, 0, xform_va ? 1u : 0u};
        list->SetComputeRootSignature(vpass.signature);
        list->SetPipelineState(vpass.pipeline);
        list->SetComputeRoot32BitConstants(0, 5, vparams, 0);
        list->SetComputeRootShaderResourceView(1, src_va);
        list->SetComputeRootShaderResourceView(2, xform_va ? xform_va : src_va);
        list->SetComputeRootUnorderedAccessView(3, verts_va);
        list->Dispatch(1, 1, 1);

        rt_buffer_barrier(list, verts_uav, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                          D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                          D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY,
                          D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_SOURCE);
        if (triangles) {
            u32 lparams[4] = {triangles, 2u, geom_word, 2u}; // no indices, write header
            list->SetComputeRootSignature(lpass.signature);
            list->SetPipelineState(lpass.pipeline);
            list->SetComputeRoot32BitConstants(0, 4, lparams, 0);
            list->SetComputeRootShaderResourceView(1, verts_va);
            list->SetComputeRootShaderResourceView(2, verts_va);
            list->SetComputeRootUnorderedAccessView(3, nodes_va);
            list->Dispatch(1, 1, 1);
            rt_buffer_barrier(list, nodes_uav, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                              D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COPY,
                              D3D12_BARRIER_ACCESS_COPY_SOURCE);
            list->CopyBufferRegion(rb, dst_bytes, nodes_uav, 0, nodes_bytes);
        }
        list->CopyBufferRegion(rb, 0, verts_uav, 0, dst_bytes);
        return rt_submit_and_wait(g, list);
    };

    const u8* out = nullptr;
    CHECK(SUCCEEDED(rb->Map(0, nullptr, (void**)&out)));
    if (out) {
        // Case 1: KIND_FLOAT3 without transform.
        CHECK(run_case(up_va, 12, 0, 4, 0, 0, 0));
        const f32* v = (const f32*)out;
        for (u32 i = 0; i < 3; i++)
            for (u32 c = 0; c < 3; c++)
                CHECK(near_f32(v[i * 3 + c], f3_in[i][c], 1e-6f));
        CHECK(((const u32*)out)[3 * 3] == 0x7FC00000u);

        // Case 2: KIND_FLOAT3 with non-trivial Transform3x4 + cs_leaves verification.
        CHECK(run_case(up_va, 12, 0, 4, up_va + 256, 1, 0x00000001u));
        f32 expected[3][3];
        for (u32 i = 0; i < 3; i++) {
            mul3x4(xform, f3_in[i], expected[i]);
            for (u32 c = 0; c < 3; c++)
                CHECK(near_f32(v[i * 3 + c], expected[i][c]));
        }
        CHECK(((const u32*)out)[3 * 3] == 0x7FC00000u);
        const u8* leaf = out + dst_bytes + 2 * 64;
        const f32* lv = (const f32*)leaf;
        for (u32 i = 0; i < 3; i++)
            for (u32 c = 0; c < 3; c++)
                CHECK(near_f32(lv[i * 3 + c], expected[i][c]));
        for (u32 c = 0; c < 3; c++)
            CHECK(near_f32(lv[9 + c], expected[2][c]));
        const u32* lmeta = (const u32*)(leaf + 48);
        CHECK(lmeta[0] == 0x00000001u && lmeta[1] == 0u && lmeta[2] == 0u && lmeta[3] == 1u);
        f32 e1_exp[3] = {expected[1][0] - expected[0][0], expected[1][1] - expected[0][1],
                         expected[1][2] - expected[0][2]};
        f32 e2_exp[3] = {expected[2][0] - expected[0][0], expected[2][1] - expected[0][1],
                         expected[2][2] - expected[0][2]};
        f32 e1_got[3] = {lv[3] - lv[0], lv[4] - lv[1], lv[5] - lv[2]};
        f32 e2_got[3] = {lv[6] - lv[0], lv[7] - lv[1], lv[8] - lv[2]};
        f32 n_exp[3], n_got[3];
        cross3(e1_exp, e2_exp, n_exp);
        cross3(e1_got, e2_got, n_got);
        CHECK(near_f32(n_got[0], n_exp[0], 1e-3f) && near_f32(n_got[1], n_exp[1], 1e-3f) &&
              near_f32(n_got[2], n_exp[2], 1e-3f));

        // Case 3: KIND_QUANTIZED with Transform3x4 + cs_leaves verification.
        CHECK(run_case(up_va + 768, 8, 1, 3, up_va + 256, 1, 0x00000101u));
        for (u32 i = 0; i < 3; i++) {
            mul3x4(xform, q_decoded[i], expected[i]);
            for (u32 c = 0; c < 3; c++) {
                CHECK(near_f32(v[i * 3 + c], expected[i][c]));
                CHECK(near_f32(lv[i * 3 + c], expected[i][c]));
            }
        }
        CHECK(lmeta[0] == 0x00000101u && lmeta[1] == 0u && lmeta[2] == 0u && lmeta[3] == 1u);

        // Case 4: finite input pushed past MAX_COORDINATE by Transform3x4 -> NaN in .x.
        CHECK(run_case(up_va, 12, 0, 3, up_va + 512, 0, 0));
        for (u32 i = 0; i < 3; i++)
            CHECK(((const u32*)out)[i * 3] == 0x7FC00000u);

        auto leaves = [&](u32 src, u32 second, RtLeafParams params, u32 groups) {
            g.allocator->Reset();
            list->Reset(g.allocator, nullptr);
            list->SetComputeRootSignature(lpass.signature);
            list->SetPipelineState(lpass.pipeline);
            list->SetComputeRoot32BitConstants(0, 4, &params, 0);
            list->SetComputeRootShaderResourceView(1, up_va + src);
            list->SetComputeRootShaderResourceView(2, up_va + second);
            list->SetComputeRootUnorderedAccessView(3, nodes_va);
            list->Dispatch(groups, 1, 1);
            rt_buffer_barrier(list, nodes_uav, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                              D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COPY,
                              D3D12_BARRIER_ACCESS_COPY_SOURCE);
            list->CopyBufferRegion(rb, dst_bytes, nodes_uav, 0, nodes_bytes);
            return rt_submit_and_wait(g, list);
        };
        for (u32 dim = 2; dim <= 3; dim++) {
            u32 flags = RT_LEAF_INDEXED | RT_LEAF_HEADER | RT_LEAF_INDEX16 |
                        (dim == 2 ? RT_LEAF_SNORM2 : RT_LEAF_SNORM4);
            CHECK(leaves(dim == 2 ? 1088 : 1024, 1152, {2, 2, 1, flags}, 1));
            const f32 positions[][3] = {{-1, 0, 1}, {0, 1, 0}, {1, 0, -1}};
            for (u32 i = 0; i < 6; i++)
                for (u32 c = 0; c < 3; c++)
                    CHECK(lv[(i / 3) * 16 + (i % 3) * 3 + c] ==
                          (c < dim ? positions[order[i]][c] : 0));
        }
        CHECK(leaves(0, 2560, {0, 0, 0, RT_LEAF_BATCH}, 3));
        const u32* table = (const u32*)(out + dst_bytes + 64);
        CHECK(table[0] == 2 && table[2] == 67);
        CHECK(lmeta[64 * 16 + 1] == 64 && lmeta[65 * 16] == 0x201 && lmeta[65 * 16 + 1] == 0);
        for (u32 i = 0; i < 3; i++) {
            CHECK(!memcmp(lv + 64 * 16 + i * 3, f3_in[2 - i], 12));
            CHECK(!memcmp(lv + 65 * 16 + i * 3, q_decoded[2 - i], 12));
        }
        auto convert = [&](u32 count, u32 groups) {
            g.allocator->Reset();
            list->Reset(g.allocator, indices.pipeline);
            list->SetComputeRootSignature(indices.signature);
            const u32 args[] = {count, 3, RT_INDEX_16, 1154, 0};
            list->SetComputeRoot32BitConstants(0, 5, args, 0);
            list->SetComputeRootShaderResourceView(1, up_va);
            list->SetComputeRootUnorderedAccessView(2, nodes_va);
            list->SetComputeRootShaderResourceView(3, up_va + 3072);
            list->Dispatch(groups, 1, 1);
            rt_buffer_barrier(list, nodes_uav, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                              D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COPY,
                              D3D12_BARRIER_ACCESS_COPY_SOURCE);
            list->CopyBufferRegion(rb, dst_bytes, nodes_uav, 0, nodes_bytes);
            return rt_submit_and_wait(g, list);
        };
        const u32* result = (const u32*)(out + dst_bytes);
        CHECK(convert(1, 1));
        CHECK(result[0] == 1 && result[1] == 0 && result[2] == 1);
        CHECK(convert(0, ARRAY_COUNT(index_rows)));
        for (u32 j = 0; j < 65 * 3; j++)
            CHECK(result[j] == 2 - j % 3);
        CHECK(result[200] == 1 && result[201] == 0 && result[202] == 1);
        CHECK(result[204] == 2 && result[205] == 1 && result[206] == 0);
        CHECK(!result[208] && !result[209] && !result[210]);
        rb->Unmap(0, nullptr);
    }

    rt_release(rb);
    rt_release(nodes_uav);
    rt_release(verts_uav);
    rt_release(up);
}

// Compare one mixed dispatch with standalone dispatches of the same geometries. Start with canaries to
// detect writes by the unused lanes of partial groups, not just differences in converted positions.
static void test_rt_vertex_batch(Gpu& g, ID3D12GraphicsCommandList7* list, const RtComputePass& pass) {
    constexpr u32 none = UINT32_MAX;
    constexpr u32 table_offset = 1536, canary_offset = 2048, output_bytes = 1536;
    const RtVertexRow rows[] = {
        {65, 14, RT_VERTEX_FLOAT3, 98, 0, 32, 0},
        {65, 14, RT_VERTEX_FLOAT3, 98, 0, 32, 64},
        {3, 10, RT_VERTEX_QUANTIZED, 1026, 0, 848, 0},
        {3, 10, RT_VERTEX_QUANTIZED, 1122, none, 912, 0},
        {7, 6, RT_VERTEX_HALF4, 1218, none, 976, 0},
        {5, 6, RT_VERTEX_HALF2, 1282, none, 1088, 0},
        {4, 8, RT_VERTEX_SNORM4, 1346, 0, 1168, 0},
        {5, 6, RT_VERTEX_SNORM2, 1410, 48, 1248, 0},
    };
    ID3D12Resource* up = rt_buffer(g.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_GENERIC_READ, canary_offset + 2 * output_bytes);
    ID3D12Resource* dst = rt_buffer(g.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                    D3D12_RESOURCE_STATE_COMMON, 2 * output_bytes);
    ID3D12Resource* rb = rt_buffer(g.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST, 2 * output_bytes);
    CHECK(up && dst && rb);
    u8* cpu = nullptr;
    if (up && dst && rb) {
        CHECK(SUCCEEDED(up->Map(0, nullptr, (void**)&cpu)));
    }
    if (cpu) {
        memset(cpu, 0, canary_offset);
        memset(cpu + canary_offset, 0xCD, 2 * output_bytes);
        const f32 transforms[2][12] = {
            {0, 2, 0, 9, -1, 0, 0, 4, 0, 0, -1, 8},
            {1, 0, 0, 1e20f, 0, 1, 0, 0, 0, 0, 1, 0},
        };
        memcpy(cpu, transforms, sizeof(transforms));
        for (const auto& r : rows) {
            if (r.first)
                continue;
            u8* src = cpu + r.bias;
            if (r.kind == RT_VERTEX_QUANTIZED) {
                const f32 offset[] = {-2, 1, 3}, scale[] = {0.5f, 0.25f, 2};
                const u32 order = r.transform == none ? 1 : 0;
                memcpy(src, offset, sizeof(offset));
                memcpy(src + 12, &order, sizeof(order));
                memcpy(src + 16, scale, sizeof(scale));
                src += 32;
            }
            for (u32 i = 0; i < r.count; i++, src += r.stride) {
                if (r.kind == RT_VERTEX_FLOAT3) {
                    const f32 v[] = {(f32)i, -2, 1};
                    memcpy(src, v, sizeof(v));
                    if (i == 1) {
                        const u32 inf = 0x7F800000u;
                        memcpy(src + 4, &inf, sizeof(inf));
                    }
                } else if (r.kind == RT_VERTEX_QUANTIZED) {
                    const u32 q[] = {0x202, 0x40001}; // A=2, B=258, C=4
                    memcpy(src, q, sizeof(q));
                } else {
                    const u16 half[] = {0x3C00, 0xC000, 0x3800}; // 1, -2, 0.5
                    const u16 snorm[] = {32767, 0x8000, 32767};
                    const u16* v = r.kind == RT_VERTEX_HALF4 || r.kind == RT_VERTEX_HALF2 ? half : snorm;
                    memcpy(src, v, r.kind == RT_VERTEX_HALF2 || r.kind == RT_VERTEX_SNORM2 ? 4 : 6);
                }
            }
        }
        memcpy(cpu + table_offset, rows, sizeof(rows));
        up->Unmap(0, nullptr);

        const u64 up_va = up->GetGPUVirtualAddress(), dst_va = dst->GetGPUVirtualAddress();
        g.allocator->Reset();
        list->Reset(g.allocator, pass.pipeline);
        list->CopyBufferRegion(dst, 0, up, canary_offset, 2 * output_bytes);
        rt_buffer_barrier(list, dst, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                          D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        list->SetComputeRootSignature(pass.signature);
        for (const auto& r : rows) {
            if (r.first)
                continue;
            const u64 src = up_va + (r.bias & ~3u);
            const u32 params[] = {r.count, r.stride, r.kind, r.bias & 3u, r.transform != none ? 1u : 0u};
            list->SetComputeRoot32BitConstants(0, 5, params, 0);
            list->SetComputeRootShaderResourceView(1, src);
            list->SetComputeRootShaderResourceView(2, r.transform == none ? src : up_va + r.transform);
            list->SetComputeRootUnorderedAccessView(3, dst_va + r.output);
            list->Dispatch((r.count + 63) / 64, 1, 1);
            rt_buffer_barrier(list, dst, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                              D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                              D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        }
        const u32 batch[5] = {};
        list->SetComputeRoot32BitConstants(0, 5, batch, 0);
        list->SetComputeRootShaderResourceView(1, up_va);
        list->SetComputeRootShaderResourceView(2, up_va + table_offset);
        list->SetComputeRootUnorderedAccessView(3, dst_va + output_bytes);
        list->Dispatch(ARRAY_COUNT(rows), 1, 1);
        rt_buffer_barrier(list, dst, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                          D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE);
        list->CopyBufferRegion(rb, 0, dst, 0, 2 * output_bytes);
        bool ran = rt_submit_and_wait(g, list);
        CHECK(ran);
        const u8* out = nullptr;
        if (ran) {
            CHECK(SUCCEEDED(rb->Map(0, nullptr, (void**)&out)));
        }
        if (out) {
            const u8* batched = out + output_bytes;
            CHECK(!memcmp(out, batched, output_bytes));
            for (const auto& r : rows) {
                if (!r.first) {
                    CHECK(*(const u32*)(batched + r.output) != 0xCDCDCDCDu);
                    CHECK(*(const u32*)(batched + r.output + r.count * 12) == 0xCDCDCDCDu);
                }
            }
            const f32 last[] = {5, -60, 7};
            const f32 quantized[][3] = {{140, -7, 9}, {65.5f, 11, -1}};
            CHECK(!memcmp(batched + rows[0].output + 64 * 12, last, sizeof(last)));
            CHECK(!memcmp(batched + rows[2].output, quantized[0], sizeof(quantized[0])));
            CHECK(!memcmp(batched + rows[3].output, quantized[1], sizeof(quantized[1])));
            CHECK(*(const u32*)(batched + rows[0].output + 12) == 0x7FC00000u);
            CHECK(*(const u32*)(batched + rows[7].output) == 0x7FC00000u);
            rb->Unmap(0, nullptr);
        }
    }
    rt_release(rb);
    rt_release(dst);
    rt_release(up);
}

void test_rt_standin() {
    Gpu g = {};
    const char* why = nullptr;
    if (!gpu_init(g, &why)) {
        printf("rt standin: skipped (%s)\n", why ? why : "no GPU");
        return;
    }
    ID3D12GraphicsCommandList7* list = nullptr;
    RtComputePass ipass = {}, vpass = {}, lpass = {}, indices = {};
    if (SUCCEEDED(g.list->QueryInterface(IID_PPV_ARGS(&list))) &&
        rt_make_pass(g.device, k_rt_instances_cs, sizeof(k_rt_instances_cs), ipass) &&
        rt_make_pass(g.device, k_rt_vertices_cs, sizeof(k_rt_vertices_cs), vpass) &&
        rt_make_pass(g.device, k_rt_leaves_cs, sizeof(k_rt_leaves_cs), lpass) &&
        rt_make_pass(g.device, k_rt_indices_cs, sizeof(k_rt_indices_cs), indices)) {
        test_rt_instances_layout(g, list, ipass);
        test_rt_vertices_and_leaves(g, list, vpass, lpass, indices);
        test_rt_vertex_batch(g, list, vpass);
        printf("rt standin: instance inverse layout and standalone/batched vertex conversion match\n");
    } else {
        CHECK(false);
    }
    rt_free_pass(indices);
    rt_free_pass(lpass);
    rt_free_pass(vpass);
    rt_free_pass(ipass);
    rt_release(list);
    gpu_release(g);
}
