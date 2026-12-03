// The IR front end (shader/translate_ir.h) on small console compute programs (assembled from the RDNA 2
// source in the comments): what the module looks like after ir_optimize where the model promises folding
// (vector writes under a full EXEC are plain, SCC results nobody reads cost no wave operation) and where
// memory accesses promise their shape (one load per access, one branch on a descriptor's view kind for a
// run of reads, guards only around side effects and faulting reads where lanes may be off), the shader
// description, and the failures that send a program to the HLSL path. Whether the modules compute the
// right thing is for the GPU tests once they are lowered to DXIL; shader_lanes_test checks every program
// it runs through the front end for structure.

#include <string.h>

#include "shader/rdna.h"
#include "shader/text.h"
#include "shader/translate_ir.h"
#include "test.h"

// One console wave of 64 lanes (two per desktop thread), user data s[0:1] a root UAV.
static ShaderInfo wave64_info() {
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_COMPUTE;
    info.user_sgprs = 2;
    info.parameter_count = 1;
    info.parameters[0].kind = USER_DATA_ROOT_UAV;
    info.parameters[0].sgpr = 0;
    info.parameters[0].dwords = 2;
    info.resource_heap_sgpr = NO_HEAP_SGPR;
    info.sampler_heap_sgpr = NO_HEAP_SGPR;
    info.threads[0] = 64;
    info.threads[1] = info.threads[2] = 1;
    info.thread_id_count = 1;
    info.wave_size = 64;
    return info;
}

// One console wave of `wave` lanes; user data s[0:1] a root UAV, s2 a resource table, s3 a sampler table.
static ShaderInfo memory_info(u8 wave) {
    ShaderInfo info = wave64_info();
    info.user_sgprs = 4;
    info.parameter_count = 3;
    info.parameters[1].kind = USER_DATA_RESOURCE_TABLE;
    info.parameters[1].sgpr = 2;
    info.parameters[1].dwords = 1;
    info.parameters[1].range_count = 1;
    info.parameters[1].ranges[0] = {RANGE_SRV, 0, ~0u};
    info.parameters[2].kind = USER_DATA_SAMPLER_TABLE;
    info.parameters[2].sgpr = 3;
    info.parameters[2].dwords = 1;
    info.threads[0] = wave;
    info.wave_size = wave;
    info.lds_bytes = 256;
    return info;
}

#define STORE_V4  0xe0701000, 0x80000402 // buffer_store_dword v4, v2, s[0:3], 0 offen
#define END       0xbf810000             // s_endpgm
#define ADD_V4_V0 0x4a0800ff, 0x000003e8 // v_add_nc_u32_e32 v4, 0x3e8, v0

// A vector write while EXEC is the starting one is a plain value: no select survives.
static const u32 k_full_exec[] = {ADD_V4_V0, STORE_V4, END};

// Under a partial EXEC whose other lanes are read later (the store after EXEC is all set again), the write
// keeps the other lanes: a select.
static const u32 k_partial_exec[] = {
    0xbefe0391, // s_mov_b32 exec_lo, 17
    ADD_V4_V0,  // v_add_nc_u32_e32 v4, 0x3e8, v0
    0xbefe04c1, // s_mov_b64 exec, -1
    STORE_V4,   END,
};

// A bitwise operation on masks writes SCC = any lane set (a wave operation). Nothing reads it here...
static const u32 k_dead_scc[] = {
    0x7d8800a8,             // v_cmp_gt_u32_e32 vcc, 40, v0
    0x878a7e6a,             // s_and_b64 s[10:11], vcc, exec
    0xd5010004, 0x00290280, // v_cndmask_b32_e64 v4, 0, 1, s[10:11]
    STORE_V4,   END,
};

// ... and here a branch does.
static const u32 k_live_scc[] = {
    0x7d880094,             // v_cmp_gt_u32_e32 vcc, 20, v0 (decided in neither half: lanes 0-31, 32-63)
    0x878a7e6a,             // s_and_b64 s[10:11], vcc, exec
    0xbf850001,             // s_cbranch_scc1 1 (over the v_mov)
    0x7e080280,             // v_mov_b32_e32 v4, 0
    0xd5010004, 0x00290280, // v_cndmask_b32_e64 v4, 0, 1, s[10:11]
    STORE_V4,   END,
};

// Two scalar reads through a buffer descriptor from the table that nothing writes or samples through: read
// through its read-write view, as every buffer view is an unordered access view on desktop.
static const u32 k_scalar_run[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xf4280508, 0xfa000000, // s_buffer_load_dwordx4 s[20:23], s[16:19], 0x0
    0xf4200608, 0xfa000010, // s_buffer_load_dword s24, s[16:19], 0x10
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0x7e020214,             // v_mov_b32_e32 v1, s20
    0x4a020218,             // v_add_nc_u32_e32 v1, s24, v1
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
    END,
};

// Reads through one descriptor with a store between them: no branch either.
static const u32 k_scalar_split[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xf4200508, 0xfa000000, // s_buffer_load_dword s20, s[16:19], 0x0
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0x7e020214,             // v_mov_b32_e32 v1, s20
    0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
    0xf4200548, 0xfa000004, // s_buffer_load_dword s21, s[16:19], 0x4
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0x7e020215,             // v_mov_b32_e32 v1, s21
    0xe0701004, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen offset:4
    END,
};

// A root buffer read of four dwords: one load, its components extracted; every lane runs (no guard).
static const u32 k_root_load[] = {
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xe0381000, 0x80000402, // buffer_load_dwordx4 v[4:7], v2, s[0:3], 0 offen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x4a080f04,             // v_add_nc_u32_e32 v4, v4, v7
    0xe0701000, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen
    END,
};

// Sampling through slot 0 with the sampler table's slot 0; slot 1 written, so read through its read-write
// view (a typed read-write texture load).
static const u32 k_images[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xbe8e0303,             // s_mov_b32 s14, s3
    0xbe8f0380,             // s_mov_b32 s15, 0
    0xf40c0406, 0xfa000000, // s_load_dwordx8 s[16:23], s[12:13], 0x0
    0xf40c0606, 0xfa000020, // s_load_dwordx8 s[24:31], s[12:13], 0x20
    0xf4080807, 0xfa000000, // s_load_dwordx4 s[32:35], s[14:15], 0x0
    0x7e020d00,             // v_cvt_f32_u32_e32 v1, v0
    0x7e040301,             // v_mov_b32_e32 v2, v1
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xf09c0f08, 0x01040401, // image_sample_lz v[4:7], v[1:2], s[16:23], s[32:35] dmask:0xf dim:2D
    0x7e020280,             // v_mov_b32_e32 v1, 0
    0xf0001f08, 0x00060800, // image_load v[8:11], v[0:1], s[24:31] dmask:0xf dim:2D unorm
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x06081104,             // v_add_f32_e32 v4, v4, v8
    0xf0201f08, 0x00060400, // image_store v[4:7], v[0:1], s[24:31] dmask:0xf dim:2D unorm
    END,
};

static const u32 k_lds[] = {
    0x34020082,             // v_lshlrev_b32_e32 v1, 2, v0
    0xd8340000, 0x00000001, // ds_write_b32 v1, v0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xbf8a0000,             // s_barrier
    0xd8800004, 0x02000001, // ds_add_rtn_u32 v2, v1, v0 offset:4
    0xd8dc0100, 0x04000001, // ds_read2_b32 v[4:5], v1 offset1:1
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0x4a080b04,             // v_add_nc_u32_e32 v4, v4, v5
    0x4a080504,             // v_add_nc_u32_e32 v4, v4, v2
    0xe0701000, 0x80000401, // buffer_store_dword v4, v1, s[0:3], 0 offen
    END,
};

// An increment no atomic does: a compare-exchange loop from the loaded value.
static const u32 k_atomic_inc[] = {
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0x7e020287,             // v_mov_b32_e32 v1, 7
    0xe0f05000, 0x80000102, // buffer_atomic_inc v1, v2, s[0:3], 0 offen glc
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0xe0701100, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen offset:256
    END,
};

// Two lanes per thread: a vector read through a heap buffer descriptor, both halves through its read-write
// view.
static const u32 k_halves[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0301000, 0x80040102, // buffer_load_dword v1, v2, s[16:19], 0 offen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
    END,
};

// A load past the near caches (glc) through a heap buffer descriptor, then a store to the root UAV.
static const u32 k_coherent[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0305000, 0x80040102, // buffer_load_dword v1, v2, s[16:19], 0 offen glc
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
    END,
};

// Two reads through one heap buffer descriptor, the second in a block the first dominates: both add the
// view's bias (from the shadow's kind dword of the descriptor's slot), read once.
static const u32 k_bias_dominated[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0301000, 0x80040102, // buffer_load_dword v1, v2, s[16:19], 0 offen
    0xbf068003,             // s_cmp_eq_u32 s3, 0
    0xbf850004,             // s_cbranch_scc1 skip
    0xe0301004, 0x80040302, // buffer_load_dword v3, v2, s[16:19], 0 offen offset:4
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x4a020701,             // v_add_nc_u32_e32 v1, v1, v3
    0xbf8c3f70,             // skip: s_waitcnt vmcnt(0)
    0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
    END,
};

// Indexed reads through one heap buffer descriptor: the stride (dword 1) and the bias (the kind dword) from
// the shadow, each read once.
static const u32 k_bias_indexed[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0302000, 0x80040100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
    0xe0302004, 0x80040300, // buffer_load_dword v3, v0, s[16:19], 0 idxen offset:4
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x4a020701,             // v_add_nc_u32_e32 v1, v1, v3
    0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
    END,
};

// Two lanes per thread: formatted loads through a descriptor the shadow decides (its typed view may be a
// shader resource view), both halves of both loads under one branch.
static const u32 k_halves_by_kind[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0x7e040300,             // v_mov_b32_e32 v2, v0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe00c2000, 0x80040402, // buffer_load_format_xyzw v[4:7], v2, s[16:19], 0 idxen
    0xe0002000, 0x80040802, // buffer_load_format_x v8, v2, s[16:19], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x34020082,             // v_lshlrev_b32_e32 v1, 2, v0
    0x4a080904,             // v_add_nc_u32_e32 v4, v4, v4
    0xe0701000, 0x80000401, // buffer_store_dword v4, v1, s[0:3], 0 offen
    0xe0701100, 0x80000801, // buffer_store_dword v8, v1, s[0:3], 0 offen offset:256
    END,
};

// A unified buffer format (8_8_8_8 unorm) read and written through the root UAV: one dword each way.
static const u32 k_formats[] = {
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xe9c31000, 0x80000402, // tbuffer_load_format_xyzw v[4:7], v2, s[0:3], 0 format:56 offen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0xe9c71400, 0x80000402, // tbuffer_store_format_xyzw v[4:7], v2, s[0:3], 0 format:56 offen offset:1024
    END,
};

// A gather from a mip it picks with a constant sampler (point taps through a copy of it), a returning image
// atomic on a written slot, and the wave counter.
static const u32 k_gather_atomic_append[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf40c0406, 0xfa000000, // s_load_dwordx8 s[16:23], s[12:13], 0x0
    0xf40c0606, 0xfa000020, // s_load_dwordx8 s[24:31], s[12:13], 0x20
    0xb0200092,             // s_movk_i32 s32, 0x92
    0x92219682,             // s_bfm_b32 s33, 2, 22
    0xbea203ff, 0x14500000, // s_mov_b32 s34, 0x14500000
    0xbea30380,             // s_mov_b32 s35, 0
    0x7e020d00,             // v_cvt_f32_u32_e32 v1, v0
    0x7e040301,             // v_mov_b32_e32 v2, v1
    0x7e0602f2,             // v_mov_b32_e32 v3, 1.0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xf1100108, 0x01040401, // image_gather4_l v[4:7], v[1:3], s[16:23], s[32:35] dmask:0x1 dim:2D
    0x7e100280,             // v_mov_b32_e32 v8, 0
    0x7e120281,             // v_mov_b32_e32 v9, 1
    0xf0443108, 0x00060908, // image_atomic_add v9, v[8:9], s[24:31] dmask:0x1 dim:2D unorm glc
    0xbefc0380,             // s_mov_b32 m0, 0
    0xd8f80000, 0x0a000000, // ds_append v10
    0xbf8c0070,             // s_waitcnt vmcnt(0) lgkmcnt(0)
    0x4a081304,             // v_add_nc_u32_e32 v4, v4, v9
    0x4a081504,             // v_add_nc_u32_e32 v4, v4, v10
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xe0701000, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen
    END,
};

// The resource table's address parked in a spill VGPR (v20) that is reused after the reloads for an
// ordinary value whose last lane is read (a reduction's result): the reloaded address keeps its meaning,
// so the image loaded from it at a run-time offset is a heap descriptor sampled with a constant sampler.
static const u32 k_spill_reuse_image[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xd7610014, 0x0201040c, // v_writelane_b32 v20, s12, 2
    0xd7610014, 0x0201060d, // v_writelane_b32 v20, s13, 3
    0xbe8c0380,             // s_mov_b32 s12, 0
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xd760000e, 0x02010514, // v_readlane_b32 s14, v20, 2
    0xd760000f, 0x02010714, // v_readlane_b32 s15, v20, 3
    0xbe8503a0,             // s_mov_b32 s5, 32
    0xf40c0407, 0x0a000000, // s_load_dwordx8 s[16:23], s[14:15], s5
    0x7e280300,             // v_mov_b32_e32 v20, v0
    0xd7600018, 0x02013f14, // v_readlane_b32 s24, v20, 31
    0xb0200092,             // s_movk_i32 s32, 0x92
    0x92219682,             // s_bfm_b32 s33, 2, 22
    0xbea203ff, 0x14500000, // s_mov_b32 s34, 0x14500000
    0xbea30380,             // s_mov_b32 s35, 0
    0x7e020d00,             // v_cvt_f32_u32_e32 v1, v0
    0x7e040301,             // v_mov_b32_e32 v2, v1
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xf09c0f08, 0x01040401, // image_sample_lz v[4:7], v[1:2], s[16:23], s[32:35] dmask:0xf dim:2D
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x4a080818,             // v_add_nc_u32_e32 v4, s24, v4
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    STORE_V4,   END,
};

// A 16-bit LDS store (a compare-exchange loop) and read, a global load through the root descriptor.
static const u32 k_lds16_global[] = {
    0x34020081,             // v_lshlrev_b32_e32 v1, 1, v0
    0xd87c0000, 0x00000001, // ds_write_b16 v1, v0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xda9c0000, 0x04000001, // ds_read_u16_d16_hi v4, v1
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xdc308040, 0x05000002, // global_load_dword v5, v2, s[0:1] offset:64
    0xbf8c0070,             // s_waitcnt vmcnt(0) lgkmcnt(0)
    0x4a080b04,             // v_add_nc_u32_e32 v4, v4, v5
    0xe0701000, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen
    END,
};

// A signed LDS minimum: a signed atomic (the HLSL, whose LDS array is uint, loops on a compare-exchange).
static const u32 k_signed_lds_atomic[] = {
    0x34020082, // v_lshlrev_b32_e32 v1, 2, v0
    0xd8140000,
    0x00000001, // ds_min_i32 v1, v0
    END,
};

// Ray tracing through a structure no descriptor names (the descriptor is in no register written): refused
// as the HLSL refuses it, for the same reason.
static const u32 k_ray_tracing[] = {
    0xf1989f01,
    0x00000408, // image_bvh_intersect_ray v[4:7], v[8:18], s[0:3]
    END,
};

// A root read under a partial EXEC: guarded (root views aren't bounds-checked), the old value elsewhere.
static const u32 k_guarded_root_load[] = {
    0xbefe03ff, 0x000003ff, // s_mov_b32 exec_lo, 0x3ff
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xe0301000, 0x80000102, // buffer_load_dword v1, v2, s[0:3], 0 offen
    0xbefe03c1,             // s_mov_b32 exec_lo, -1
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
    END,
};

// Cross-lane instructions. v1 = v0 * 4 (the lane's byte address) for the permutes, M0 = 0 for the counters.
#define LANE_ADDRESS 0x34020082 // v_lshlrev_b32_e32 v1, 2, v0
#define M0_ZERO      0xbefc0380 // s_mov_b32 m0, 0

// ds_bpermute_b32: a lane read whose half (two lanes per thread) depends on the address.
static const u32 k_bpermute[] = {
    LANE_ADDRESS, 0xdacc0004, 0x04000001, // ds_bpermute_b32 v4, v1, v0 offset:4
    STORE_V4,     END,
};

// ds_append under the starting EXEC (all 64 lanes): the count and the first lane fold, one atomic add of
// 64 at dword (0 + 8) / 4 by lane 0; ds_consume subtracts.
static const u32 k_append[] = {
    M0_ZERO,  0xd8f80008, 0x04000000, // ds_append v4 offset:8
    STORE_V4, END,
};
static const u32 k_consume[] = {
    M0_ZERO,  0xd8f40000, 0x04000000, // ds_consume v4
    STORE_V4, END,
};

// Not translated (as in the HLSL front end): ds_swizzle_b32, and the counters in GDS.
static const u32 k_swizzle[] = {
    0xd8d4041f,
    0x04000000, // ds_swizzle_b32 v4, v0 offset:swizzle(SWAP,1)
    STORE_V4,
    END,
};
static const u32 k_gds_append[] = {
    M0_ZERO,  0xd8fa0000, 0x04000000, // ds_append v4 gds
    STORE_V4, END,
};

// Two DPP reads of the same register with the same pattern, without FI: the source lanes' EXEC test is
// known (every lane runs) and the second read is the first one's.
static const u32 k_dpp_twice[] = {
    0x4a0800fa, 0xff00b100, // v_add_nc_u32_dpp v4, v0, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    0x4a0a00fa, 0xff00b100, // v_add_nc_u32_dpp v5, v0, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    0x4a080b04,             // v_add_nc_u32_e32 v4, v4, v5
    STORE_V4,   END,
};

// Counting the active lanes under the starting EXEC folds to 64.
static const u32 k_count_exec[] = {
    0xbe84107e, // s_bcnt1_i32_b64 s4, exec
    0x7e080204, // v_mov_b32_e32 v4, s4
    STORE_V4,
    END,
};

// A product with a zero factor: fast math folds it to 0, precise math keeps it (-0 for a negative v0).
static const u32 k_mul_zero[] = {
    0x10080080, // v_mul_f32_e32 v4, 0, v0
    STORE_V4,
    END,
};

static bool translate_with(IrModule* ir, const u32* code, u32 size, const ShaderInfo& info, bool stub_memory,
                           IrShaderDesc* desc, TranslatedShader* out, Text* dump, bool precise = false) {
    IrTranslateOptions options = {};
    options.stub_memory = stub_memory;
    options.precise = precise;
    bool ok = shader_translate_ir(code, size, info, {32, 32}, ir, desc, out, &options);
    if (!ok)
        return false;
    char error[256];
    if (!ir_verify(ir, error, sizeof(error))) {
        printf("FAIL shader IR front end: ir_verify: %s\n", error);
        g_failures++;
    }
    dump->clear();
    ir_dump(ir, dump);
    return true;
}

static bool translate(IrModule* ir, const u32* code, u32 size, bool stub_memory, IrShaderDesc* desc,
                      TranslatedShader* out, Text* dump) {
    return translate_with(ir, code, size, wave64_info(), stub_memory, desc, out, dump);
}

static u32 count(const Text& text, const char* what) {
    u32 n = 0;
    for (const char* p = text.data ? strstr(text.data, what) : nullptr; p; p = strstr(p + 1, what))
        n++;
    return n;
}

static bool declares(const IrShaderDesc& desc, DxilResourceClass resource_class, u32 space) {
    for (u32 i = 0; i < desc.desc.resource_count; i++)
        if (desc.desc.resources[i].resource_class == resource_class && desc.desc.resources[i].space == space)
            return true;
    return false;
}

static void test_memory(IrModule* ir, IrShaderDesc& desc, TranslatedShader& out, Text& dump) {
    ShaderInfo wave32 = memory_info(32);
    TranslatedShader hlsl = {};

    // No branch on the kind: one read-write heap handle, each access read once, the shadow read once for the
    // view's bias (the slot's kind dword).
    CHECK(translate_with(ir, k_scalar_run, sizeof(k_scalar_run), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "br i1") == 0);
    CHECK(count(dump, "createHandleFromHeap") == 1);
    CHECK(count(dump, "rawBufferLoad") == 3);
    CHECK(count(dump, "and i32") == 1);
    // Raw read-write views: the root UAV and the heap view; the shadow, a raw read-only one.
    CHECK(count(dump, "ResourceProperties { i32 4107, i32 0 }") == 2);
    CHECK(count(dump, "ResourceProperties { i32 11, i32 0 }") == 1);
    CHECK((desc.desc.flags & DXIL_FLAG_RESOURCE_HEAP) != 0);
    CHECK(declares(desc, DXIL_CLASS_SRV, SHADER_DESCRIPTOR_SHADOW_SPACE) &&
          declares(desc, DXIL_CLASS_UAV, 100));
    CHECK(out.table_reach[1] == 1);
    CHECK(count(dump, "i32 0xF3240") >= 1); // the slot bounded to the null slot (995904)
    CHECK(translate_with(ir, k_scalar_split, sizeof(k_scalar_split), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "br i1") == 0 && count(dump, "rawBufferLoad") == 3);

    // The bias is read once per descriptor where its uses are dominated: a shadow read and an AND for both
    // reads, no branch but the program's.
    CHECK(translate_with(ir, k_bias_dominated, sizeof(k_bias_dominated), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "rawBufferLoad") == 3 && count(dump, "and i32") == 1);
    CHECK(count(dump, "i32 0x80000000)") == 2); // each offset clamped before the bias is added
    CHECK(count(dump, "br i1") == 1);
    // Indexed: the stride, the bias, the record count and OOB_SELECT (for the console's bounds), four shadow
    // reads for both accesses; out of range is a select, not a branch.
    CHECK(translate_with(ir, k_bias_indexed, sizeof(k_bias_indexed), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "rawBufferLoad") == 6 && count(dump, "br i1") == 0);

    // A root read of four dwords: one load with all four components, no guard under the full EXEC.
    CHECK(translate_with(ir, k_root_load, sizeof(k_root_load), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "rawBufferLoad") == 1 && count(dump, "i8 15, i32 4") == 1);
    CHECK(count(dump, "br i1") == 0);

    CHECK(translate_with(ir, k_images, sizeof(k_images), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "sampleLevel") == 1 && count(dump, "textureLoad") == 1 &&
          count(dump, "textureStore") == 1);
    CHECK(count(dump, "ResourceProperties { i32 4098, i32 1033 }") >= 1); // read-write 2D float4 texture
    CHECK(count(dump, "br i1") == 0);
    u64 image_flags = DXIL_FLAG_TYPED_UAV_LOAD_FORMATS | DXIL_FLAG_SAMPLER_HEAP | DXIL_FLAG_RESOURCE_HEAP;
    CHECK((desc.desc.flags & image_flags) == image_flags);

    CHECK(translate_with(ir, k_lds, sizeof(k_lds), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "groupshared") == 1 && count(dump, "atomicrmw add") == 1);
    CHECK(count(dump, "barrier") == 1 && count(dump, "load i32") >= 2);
    // The program stores to memory: its barrier also fences unordered access memory, at group scope (sync,
    // group-scope UAV fence, groupshared fence). Every LDS access is provably in range (thread ids below 32,
    // 64 dwords of LDS), so no bounds guard remains.
    CHECK(count(dump, "@dx.op.barrier(i32 80, i32 13)") == 1);
    CHECK(count(dump, "br i1") == 0);
    // With 16 dwords of LDS the same accesses can fall outside it: the writes run under a bounds guard.
    ShaderInfo small_lds = wave32;
    small_lds.lds_bytes = 64;
    CHECK(translate_with(ir, k_lds, sizeof(k_lds), small_lds, false, &desc, &out, &dump));
    CHECK(count(dump, "br i1") >= 1);

    // A glc load makes the program's read-write views globally coherent: the heap view and the root UAV.
    CHECK(translate_with(ir, k_coherent, sizeof(k_coherent), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "ResourceProperties { i32 20491, i32 0 }") == 2);
    CHECK(count(dump, "ResourceProperties { i32 4107, i32 0 }") == 0);
    bool coherent_root = false;
    for (u32 i = 0; i < desc.desc.resource_count; i++)
        if (desc.desc.resources[i].resource_class == DXIL_CLASS_UAV && desc.desc.resources[i].space == 100)
            coherent_root = desc.desc.resources[i].globally_coherent;
    CHECK(coherent_root);

    CHECK(translate_with(ir, k_atomic_inc, sizeof(k_atomic_inc), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "atomicCompareExchange") == 1 && count(dump, "phi") >= 1);

    // Both halves of a wave64 read through the read-write view, no branch.
    CHECK(translate_with(ir, k_halves, sizeof(k_halves), memory_info(64), false, &desc, &out, &dump));
    CHECK(count(dump, "br i1") == 0 && count(dump, "createHandleFromHeap") == 1);
    CHECK(count(dump, "rawBufferLoad") == 3); // both halves, and the bias once

    // Both halves of both formatted loads under one branch on the descriptor's kind (read once): each arm
    // loads each half's element once through its typed view (the two loads read the same element).
    CHECK(translate_with(ir, k_halves_by_kind, sizeof(k_halves_by_kind), memory_info(64), false, &desc, &out,
                         &dump));
    CHECK(count(dump, "br i1") == 1 && count(dump, "createHandleFromHeap") == 1);
    CHECK(count(dump, "rawBufferLoad") == 1 && count(dump, "dx.op.bufferLoad") == 4);
    CHECK(declares(desc, DXIL_CLASS_SRV, SHADER_DESCRIPTOR_SHADOW_SPACE));

    CHECK(translate_with(ir, k_guarded_root_load, sizeof(k_guarded_root_load), wave32, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "br i1") == 1 && count(dump, "phi") >= 1);

    CHECK(translate_with(ir, k_formats, sizeof(k_formats), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "rawBufferLoad") == 1 && count(dump, "rawBufferStore") == 1 &&
          count(dump, "i8 1, i32 4") == 2);
    CHECK(count(dump, "fdiv") == 4 &&
          count(dump, "unary.f32(i32 26,") == 4); // unorm: x / 255, round(x * 255)

    CHECK(translate_with(ir, k_gather_atomic_append, sizeof(k_gather_atomic_append), wave32, false, &desc,
                         &out, &dump));
    // The taps whose results are read (v4: one) and the two size queries that place them.
    CHECK(count(dump, "sampleLevel") == 1 && count(dump, "getDimensions") == 2 &&
          count(dump, "atomicBinOp") == 1);
    CHECK(out.sampler_count == 1 && out.samplers[0].filter == 0); // the taps' point copy
    CHECK(count(dump, "atomicrmw add") == 1 && count(dump, "waveReadLaneAt") == 1);

    CHECK(translate_with(ir, k_spill_reuse_image, sizeof(k_spill_reuse_image), wave32, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "sampleLevel") == 1 && count(dump, "waveReadLaneAt") == 1);
    CHECK(shader_translate(k_spill_reuse_image, sizeof(k_spill_reuse_image), wave32, {32, 32}, &hlsl));

    CHECK(translate_with(ir, k_lds16_global, sizeof(k_lds16_global), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "cmpxchg") == 1 && count(dump, "rawBufferLoad") == 1);

    CHECK(translate_with(ir, k_signed_lds_atomic, sizeof(k_signed_lds_atomic), wave32, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "atomicrmw min") == 1);
    CHECK(shader_translate(k_signed_lds_atomic, sizeof(k_signed_lds_atomic), wave32, {32, 32}, &hlsl));
    CHECK(hlsl.hlsl.data &&
          strstr(hlsl.hlsl.data, "InterlockedCompareExchange(g_lds[lds_at(a_)]") != nullptr);

    // What the HLSL refuses fails here with the same reason.
    CHECK(!translate_with(ir, k_ray_tracing, sizeof(k_ray_tracing), wave32, false, &desc, &out, &dump));
    CHECK(!shader_translate(k_ray_tracing, sizeof(k_ray_tracing), wave32, {32, 32}, &hlsl));
    CHECK(strcmp(out.error, hlsl.error) == 0 && strstr(out.error, "cannot trace to a descriptor") != nullptr);
    hlsl.hlsl.release();
}

static void test_cross_lane(IrModule* ir, IrShaderDesc* desc, TranslatedShader* out, Text* dump) {
    // ds_bpermute_b32 with two lanes per thread: each half reads its own register at the lane it names within
    // its own 32 lanes (lane 31 of each half names lane 0 of that half here, as a wave64 permutes as two
    // waves of 32), and its own EXEC dword, which folds: every lane runs.
    CHECK(translate(ir, k_bpermute, sizeof(k_bpermute), true, desc, out, dump));
    CHECK(count(*dump, "waveReadLaneAt") == 2);
    // Waves of 32: one read; the EXEC test reads a constant (every lane runs) and folds.
    ShaderInfo info32 = wave64_info();
    info32.wave_size = 32;
    info32.threads[0] = 32;
    CHECK(translate_with(ir, k_bpermute, sizeof(k_bpermute), info32, true, desc, out, dump));
    CHECK(count(*dump, "waveReadLaneAt") == 1);

    ShaderInfo lds = wave64_info();
    lds.lds_bytes = 64;
    CHECK(translate_with(ir, k_append, sizeof(k_append), lds, true, desc, out, dump));
    CHECK(strstr(dump->data, "atomicrmw add @lds0[2], i32 64") != nullptr);
    CHECK(count(*dump, "waveReadLaneAt") == 1);
    CHECK(strstr(dump->data, "waveActiveBallot") == nullptr);
    CHECK(translate_with(ir, k_consume, sizeof(k_consume), lds, true, desc, out, dump));
    CHECK(strstr(dump->data, "atomicrmw add @lds0[0], i32 -64") != nullptr);
    // With the memory instructions: the same counter update, the store to the root UAV (one per half).
    CHECK(translate_with(ir, k_append, sizeof(k_append), lds, false, desc, out, dump));
    CHECK(count(*dump, "atomicrmw add") == 1 && count(*dump, "rawBufferStore") == 2);

    CHECK(!translate_with(ir, k_swizzle, sizeof(k_swizzle), lds, true, desc, out, dump));
    CHECK(strstr(out->error, "unsupported ds_swizzle_b32") != nullptr);
    CHECK(!translate_with(ir, k_gds_append, sizeof(k_gds_append), lds, true, desc, out, dump));
    CHECK(strstr(out->error, "GDS access") != nullptr);

    // One read per half (two lanes per thread): the EXEC tests fold, the second instruction reuses them.
    CHECK(translate(ir, k_dpp_twice, sizeof(k_dpp_twice), true, desc, out, dump));
    CHECK(count(*dump, "waveReadLaneAt") == 2);

    CHECK(translate(ir, k_count_exec, sizeof(k_count_exec), true, desc, out, dump));
    CHECK(strstr(dump->data, "store i32 64") != nullptr);
    CHECK(strstr(dump->data, "unaryBits") == nullptr);
}

// A loop nothing leaves, entered where some lane has v0 < 20 (a console wave there would never end), whose
// work nobody outside the wave sees: the wave ends where it enters the loop.
static const u32 k_endless_unseen[] = {
    0x7d880094, // v_cmp_gt_u32_e32 vcc, 20, v0
    0xbf860001, // s_cbranch_vccz 1 (over the loop)
    0xbf82ffff, // s_branch -1 (itself)
    ADD_V4_V0,  STORE_V4, END,
};

// The same loop storing: what it does is seen, so it stays (and is refused).
static const u32 k_endless_seen[] = {
    0x7d880094, // v_cmp_gt_u32_e32 vcc, 20, v0
    0xbf860003, // s_cbranch_vccz 3 (over the loop)
    STORE_V4,   // buffer_store_dword v4, v2, s[0:3], 0 offen
    0xbf82fffd, // s_branch -3 (to the store)
    ADD_V4_V0,  STORE_V4, END,
};

// The unseen endless loop as one arm inside an outer loop that ends: the outer loop stays.
static const u32 k_endless_in_loop[] = {
    0xbe840380, // s_mov_b32 s4, 0
    0x7d880094, // v_cmp_gt_u32_e32 vcc, 20, v0
    0xbf860001, // s_cbranch_vccz 1 (over the endless loop)
    0xbf82ffff, // s_branch -1 (itself)
    0x80048104, // s_add_u32 s4, s4, 1
    0xbf0a8404, // s_cmp_lt_u32 s4, 4
    0xbf85fffa, // s_cbranch_scc1 -6 (to the v_cmp)
    ADD_V4_V0,  STORE_V4, END,
};

static void test_endless_paths(IrModule* ir, IrShaderDesc* desc, TranslatedShader* out, Text* dump) {
    CHECK(translate(ir, k_endless_unseen, sizeof(k_endless_unseen), false, desc, out, dump));
    CHECK(count(*dump, "rawBufferStore") == 2); // one per half
    TranslatedShader hlsl = {};
    CHECK(shader_translate(k_endless_unseen, sizeof(k_endless_unseen), wave64_info(), {32, 32}, &hlsl));
    CHECK(hlsl.hlsl.data && strstr(hlsl.hlsl.data, "blocks dispatched") == nullptr);
    hlsl.hlsl.release();

    CHECK(!translate(ir, k_endless_seen, sizeof(k_endless_seen), false, desc, out, dump));
    CHECK(strstr(out->error, "a loop with no way out") != nullptr);

    CHECK(translate(ir, k_endless_in_loop, sizeof(k_endless_in_loop), false, desc, out, dump));
    CHECK(count(*dump, "rawBufferStore") == 2 && count(*dump, "phi") >= 1);

    // A pixel shader's end exports what the console never would: refused.
    static const u32 k_endless_pixel[] = {
        0x7d880094,             // v_cmp_gt_u32_e32 vcc, 20, v0
        0xbf860001,             // s_cbranch_vccz 1 (over the loop)
        0xbf82ffff,             // s_branch -1 (itself)
        0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
        END,
    };
    ShaderInfo pixel = {};
    pixel.stage = SHADER_PIXEL;
    pixel.wave_size = 32;
    pixel.ps_input_addr = 1u << 1; // persp center
    pixel.resource_heap_sgpr = pixel.sampler_heap_sgpr = NO_HEAP_SGPR;
    CHECK(!translate_with(ir, k_endless_pixel, sizeof(k_endless_pixel), pixel, false, desc, out, dump));
    CHECK(strstr(out->error, "a loop with no way out") != nullptr);
}

void test_shader_translate_ir() {
    rdna_init();
    IrModule* ir = ir_create();
    IrShaderDesc desc;
    TranslatedShader out = {};
    Text dump = {};

    CHECK(translate(ir, k_full_exec, sizeof(k_full_exec), true, &desc, &out, &dump));
    CHECK(strstr(dump.data, "add i32") != nullptr);
    CHECK(strstr(dump.data, "select") == nullptr);
    // A wave64 program's console wave is one desktop wave of 32 threads.
    CHECK(desc.desc.kind == DXIL_SHADER_COMPUTE && desc.desc.wave_size == 32);
    CHECK(desc.desc.numthreads[0] == 32 && desc.desc.numthreads[1] == 1 && desc.desc.numthreads[2] == 1);
    CHECK(desc.insts_final <= desc.insts_built);

    CHECK(translate(ir, k_partial_exec, sizeof(k_partial_exec), true, &desc, &out, &dump));
    CHECK(strstr(dump.data, "select") != nullptr);

    CHECK(translate(ir, k_dead_scc, sizeof(k_dead_scc), true, &desc, &out, &dump));
    CHECK(strstr(dump.data, "waveAnyTrue") == nullptr);
    CHECK(translate(ir, k_live_scc, sizeof(k_live_scc), true, &desc, &out, &dump));
    CHECK(strstr(dump.data, "waveAnyTrue") != nullptr);
    CHECK((desc.desc.flags & DXIL_FLAG_WAVE_OPS) != 0);

    // The same programs with their memory instructions: the store to the root UAV under the full EXEC.
    CHECK(translate(ir, k_full_exec, sizeof(k_full_exec), false, &desc, &out, &dump));
    CHECK(strstr(dump.data, "rawBufferStore") != nullptr && strstr(dump.data, "br i1") == nullptr);
    CHECK(declares(desc, DXIL_CLASS_UAV, 100));
    test_memory(ir, desc, out, dump);
    test_cross_lane(ir, &desc, &out, &dump);
    test_endless_paths(ir, &desc, &out, &dump);

    CHECK(translate(ir, k_mul_zero, sizeof(k_mul_zero), true, &desc, &out, &dump));
    CHECK(strstr(dump.data, "fmul") == nullptr);
    CHECK(translate_with(ir, k_mul_zero, sizeof(k_mul_zero), wave64_info(), true, &desc, &out, &dump, true));
    CHECK(strstr(dump.data, "fmul") != nullptr);

    // Graphics programs have no exact lanes: s_flbit_i32_b32 of a mask finds the wave's last lane whose
    // mask is set (the HLSL's wave_last, a ballot), not the first set bit of the lane's broadcast mask.
    static const u32 k_flbit_mask[] = {
        0xd7650001, 0x020100c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x7d880285,             // v_cmp_gt_u32_e32 vcc_lo, 5, v1
        0xbe80156a,             // s_flbit_i32_b32 s0, vcc_lo
        0x7e040a00,             // v_cvt_f32_i32_e32 v2, s0
        0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
        END,
    };
    ShaderInfo pixel = {};
    pixel.stage = SHADER_PIXEL;
    pixel.wave_size = 32;
    pixel.ps_input_addr = 1u << 1; // persp center
    pixel.resource_heap_sgpr = pixel.sampler_heap_sgpr = NO_HEAP_SGPR;
    CHECK(translate_with(ir, k_flbit_mask, sizeof(k_flbit_mask), pixel, false, &desc, &out, &dump));
    CHECK(count(dump, "waveActiveBallot") == 1);

    // Compute, vertex and pixel programs so far: mesh programs take the HLSL path.
    ShaderInfo info = wave64_info();
    info.stage = SHADER_MESH;
    CHECK(!shader_translate_ir(k_full_exec, sizeof(k_full_exec), info, {32, 32}, ir, &desc, &out));

    dump.release();
    out.hlsl.release();
    ir_destroy(ir);
}
