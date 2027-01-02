// The IR front end (shader/translate_ir.h) on small console compute programs (assembled from the RDNA 2
// source in the comments): what the module looks like after ir_optimize where the model promises folding
// (vector writes under a full EXEC are plain, SCC results nobody reads cost no wave operation) and where
// memory accesses promise their shape (one load per access, one branch on a descriptor's view kind for a
// run of reads, guards only around side effects and faulting reads where lanes may be off), the shader
// description, and the failures that send a program to the HLSL path. Whether the modules compute the
// right thing is for the GPU tests once they are lowered to DXIL; shader_lanes_test checks every program
// it runs through the front end for structure.

#include <string.h>

#include "dxil_test_gpu.h"
#include "shader/dxil/dxil_from_ir.h"
#include "shader/dxil_ops.h"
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

// Each lane reads through the descriptor it picks, a pass of the loop for every one of them.
static const u32 k_descriptor_loop[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0x34020085,             // v_lshlrev_b32_e32 v1, 5, v0
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xbe94037e,             // s_mov_b32 s20, exec_lo
    0x7e2a0501,             // v_readfirstlane_b32 s21, v1
    0x7da40215,             // v_cmpx_eq_u32 s21, v1
    0xf4080406, 0x2a000000, // s_load_dwordx4 s[16:19], s[12:13], s21
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0301000, 0x80040402, // buffer_load_dword v4, v2, s[16:19], 0 offen
    0xbe944714,             // s_andn2_wrexec_b32 s20, s20
    0xbf89fff7,             // s_cbranch_execnz -9
    0xbefe03c1,             // s_mov_b32 exec_lo, -1
    0x4a080880,             // v_add_nc_u32_e32 v4, 0, v4
    STORE_V4,   END,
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

// Stores through a written slot whose view's value type the shadow decides (SHADER_SHADOW_ELEMENT_SHIFT):
// 1000 from v4, then v0's halves as 16-bit data.
static const u32 k_image_store_types[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf40c0606, 0xfa000000, // s_load_dwordx8 s[24:31], s[12:13], 0x0
    0x7e020280,             // v_mov_b32_e32 v1, 0
    0x7e0802ff, 0x000003e8, // v_mov_b32_e32 v4, 0x3e8
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xf0201108, 0x00060400, // image_store v4, v[0:1], s[24:31] dmask:0x1 dim:2D unorm
    0xf0201308, 0x80060000, // image_store v0, v[0:1], s[24:31] dmask:0x3 dim:2D unorm d16
    END,
};

// Loads of the same kind, one component and two as 16-bit data, stored to the root UAV.
static const u32 k_image_load_types[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf40c0606, 0xfa000000, // s_load_dwordx8 s[24:31], s[12:13], 0x0
    0x7e020280,             // v_mov_b32_e32 v1, 0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xf0001108, 0x00060500, // image_load v5, v[0:1], s[24:31] dmask:0x1 dim:2D unorm
    0xf0001308, 0x80060600, // image_load v6, v[0:1], s[24:31] dmask:0x3 dim:2D unorm d16
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0xe0701000, 0x80000502, // buffer_store_dword v5, v2, s[0:3], 0 offen
    0xe0701100, 0x80000602, // buffer_store_dword v6, v2, s[0:3], 0 offen offset:256
    END,
};

// A gather from mip 0 of the green channel through slot 0 with the sampler table's slot 0, two of its
// texels stored to the root UAV.
static const u32 k_image_gather_types[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xbe8e0303,             // s_mov_b32 s14, s3
    0xbe8f0380,             // s_mov_b32 s15, 0
    0xf40c0406, 0xfa000000, // s_load_dwordx8 s[16:23], s[12:13], 0x0
    0xf4080807, 0xfa000000, // s_load_dwordx4 s[32:35], s[14:15], 0x0
    0x7e020d00,             // v_cvt_f32_u32_e32 v1, v0
    0x7e040301,             // v_mov_b32_e32 v2, v1
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xf11c0208, 0x01040401, // image_gather4_lz v[4:7], v[1:2], s[16:23], s[32:35] dmask:0x2 dim:2D
    0x34060082,             // v_lshlrev_b32_e32 v3, 2, v0
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0xe0701000, 0x80000403, // buffer_store_dword v4, v3, s[0:3], 0 offen
    0xe0701100, 0x80000703, // buffer_store_dword v7, v3, s[0:3], 0 offen offset:256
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

// A formatted load through a descriptor loaded on one path only (taken where the load reads it), while EXEC
// is not constant, into a register whose lanes outside EXEC are read later.
static const u32 k_format_after_skip[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0x7da80090,             // v_cmpx_gt_u32_e32 16, v0
    0x7d840080,             // v_cmp_eq_u32_e32 vcc_lo, 0, v0
    0xbea83c6a,             // s_and_saveexec_b32 s40, vcc_lo
    0xbf880003,             // s_cbranch_execz skip
    0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xbefe0328,             // skip: s_mov_b32 exec_lo, s40
    0xe0002000, 0x80040800, // buffer_load_format_x v8, v0, s[16:19], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x34020082,             // v_lshlrev_b32_e32 v1, 2, v0
    0xe0701000, 0x80000801, // buffer_store_dword v8, v1, s[0:3], 0 offen
    0xbefe03c1,             // s_mov_b32 exec_lo, -1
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

// Swizzle uses no LDS memory. GDS counters are still unsupported.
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

// A product with a zero factor: kept, as the console computes it (NaN for an infinite v0, -0 for a negative one).
static const u32 k_mul_zero[] = {
    0x10080080, // v_mul_f32_e32 v4, 0, v0
    STORE_V4,
    END,
};

// GFX7 programs. Root data past s15 is in memory at s[0:1]: here a constant (root dword 16, at 0) and a root
// UAV.
static const u32 k_gfx7_spill[] = {
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xc0040100,             // s_load_dword s8, s[0:1], 0x0
    0xc0420101,             // s_load_dwordx2 s[4:5], s[0:1], 0x1
    0x4a080008,             // v_add_i32_e32 v4, vcc, s8, v0
    0xe0701000, 0x80010402, // buffer_store_dword v4, v2, s[4:7], 0 offen
    END,
};
static const u32 k_gfx7_past_spill[] = {
    0xc0040113, // s_load_dword s8, s[0:1], 0x13
    END,
};
// An image read, whose dimension only the list behind the code tells: s3 a resource table, s[6:7] a root UAV.
static const u32 k_gfx7_image[] = {
    0xbe840303,             // s_mov_b32 s4, s3
    0xbe850380,             // s_mov_b32 s5, 0
    0xc0c40500,             // s_load_dwordx8 s[8:15], s[4:5], 0x0
    0xbe900306,             // s_mov_b32 s16, s6
    0xbe910307,             // s_mov_b32 s17, s7
    0xf0000f00, 0x00020400, // image_load v[4:7], v[0:3], s[8:15] dmask:0xf
    0xe0701000, 0x80040400, // buffer_store_dword v4, v0, s[16:19], 0 offen
    END,
};

// A packed table at s[0:1] with the descriptor of a buffer, which is written and read.
static const u32 k_gfx7_byte_order[] = {
    0xc0820100,             // s_load_dwordx4 s[4:7], s[0:1], 0x0
    0xe0702000, 0x80010000, // buffer_store_dword v0, v0, s[4:7], 0 idxen
    0xe0302000, 0x80010100, // buffer_load_dword v1, v0, s[4:7], 0 idxen
    0xe0702004, 0x80010100, // buffer_store_dword v1, v0, s[4:7], 0 idxen offset:4
    END,
};

// The offset of a sample, written in the whole quads of the EXEC it runs with (s[40:41]).
static const u32 k_offset_in_quads[] = {
    0xbe8c0302,             // s_mov_b32 s12, s2
    0xbe8d0380,             // s_mov_b32 s13, 0
    0xf40c0406, 0xfa000000, // s_load_dwordx8 s[16:23], s[12:13], 0x0
    0xb0200092,             // s_movk_i32 s32, 0x92
    0x92219682,             // s_bfm_b32 s33, 2, 22
    0xbea203ff, 0x14500000, // s_mov_b32 s34, 0x14500000
    0xbea30380,             // s_mov_b32 s35, 0
    0x7e020d00,             // v_cvt_f32_u32_e32 v1, v0
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xbefe0391,             // s_mov_b32 exec_lo, 17
    0xbea8047e,             // s_mov_b64 s[40:41], exec
    0xbefe0a28,             // s_wqm_b64 exec, s[40:41]
    0x7e0a0283,             // v_mov_b32_e32 v5, 3
    0x7e0c0301,             // v_mov_b32_e32 v6, v1
    0x7e0e0301,             // v_mov_b32_e32 v7, v1
    0xbefe0428,             // s_mov_b64 exec, s[40:41]
    0xf0dc0f08, 0x01040405, // image_sample_lz_o v[4:7], v[5:7], s[16:23], s[32:35] dmask:0xf dim:2D
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    STORE_V4,   END,
};

static bool translate_with(IrModule* ir, const u32* code, u32 size, const ShaderInfo& info, bool stub_memory,
                           IrShaderDesc* desc, TranslatedShader* out, Text* dump, bool precise = false,
                           ShaderTarget target = {32, 32}) {
    IrTranslateOptions options = {};
    options.stub_memory = stub_memory;
    options.precise = precise;
    bool ok = shader_translate_ir(code, size, info, target, ir, desc, out, &options);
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

// Whether a block holding dx.op `want_op` is a conditional-branch successor of a (different) block
// holding dx.op `from_op`: `want_op` then runs only behind that branch. Read off the IR blocks, so
// dump text formatting cannot make the check brittle.
static bool dxop_behind_branch(IrModule* ir, u32 from_op, u32 want_op) {
    auto has_dxop = [&](IrBlock b, u32 op) {
        for (u32 i = 0; i != ir_inst_count(ir, b); i++) {
            IrInstView in = ir_inst(ir, b, i);
            if (in.opcode == IR_OP_DXOP && in.aux == op)
                return true;
        }
        return false;
    };
    for (u32 b = 0; b != ir_block_count(ir); b++) {
        if (!has_dxop(b, from_op))
            continue;
        IrInstView term = ir_inst(ir, b, ir_inst_count(ir, b) - 1);
        if (term.opcode != IR_OP_CBR)
            continue;
        for (u32 s = 0; s != term.block_count; s++)
            if (term.blocks[s] != b && has_dxop(term.blocks[s], want_op))
                return true;
    }
    return false;
}

static bool declares(const IrShaderDesc& desc, DxilResourceClass resource_class, u32 space) {
    for (u32 i = 0; i < desc.desc.resource_count; i++)
        if (desc.desc.resources[i].resource_class == resource_class && desc.desc.resources[i].space == space)
            return true;
    return false;
}

static void test_gfx7(IrModule* ir, IrShaderDesc& desc, TranslatedShader& out, Text& dump) {
    ShaderInfo info = wave64_info();
    info.gfx7 = 1;
    info.user_sgprs = 16;
    info.parameter_count = 2;
    info.parameters[0].kind = USER_DATA_CONSTANTS;
    info.parameters[0].sgpr = 3;
    info.parameters[0].dwords = 14;
    info.parameters[1].kind = USER_DATA_ROOT_UAV;
    info.parameters[1].sgpr = 17;
    info.parameters[1].dwords = 2;
    CHECK(translate_with(ir, k_gfx7_spill, sizeof(k_gfx7_spill), info, false, &desc, &out, &dump));
    CHECK(count(dump, "cbufferLoadLegacy") == 1 && count(dump, "rawBufferStore") == 2);
    // What is behind the root data is the driver's.
    CHECK(!translate_with(ir, k_gfx7_past_spill, sizeof(k_gfx7_past_spill), info, false, &desc, &out, &dump));

    info.parameters[0].kind = USER_DATA_RESOURCE_TABLE;
    info.parameters[0].dwords = 1;
    info.parameters[0].range_count = 1;
    info.parameters[0].ranges[0] = {RANGE_SRV, 0, ~0u};
    info.parameters[1].sgpr = 6;
    info.gfx7_images = 1;
    struct {
        u32 code[ARRAY_COUNT(k_gfx7_image)];
        Gfx7Image image;
    } program;
    memcpy(program.code, k_gfx7_image, sizeof(k_gfx7_image));
    program.image = {0, DIM_2D, 0};
    CHECK(translate_with(ir, program.code, sizeof(program), info, false, &desc, &out, &dump));
    CHECK(count(dump, "ResourceProperties { i32 2, ") >= 1 &&
          count(dump, "ResourceProperties { i32 4, ") == 0);
    program.image.dim = DIM_3D;
    CHECK(translate_with(ir, program.code, sizeof(program), info, false, &desc, &out, &dump));
    CHECK(count(dump, "ResourceProperties { i32 4, ") >= 1 &&
          count(dump, "ResourceProperties { i32 2, ") == 0);
    // An image the list doesn't have.
    program.image.index = 1;
    CHECK(!translate_with(ir, program.code, sizeof(program), info, false, &desc, &out, &dump));

    // Loads and stores turn the bytes around as the descriptor asks.
    info = wave64_info();
    info.gfx7 = info.gfx7_uses = 1;
    info.user_sgprs = 2;
    info.parameter_count = 1;
    info.parameters[0].kind = USER_DATA_RESOURCE_TABLE;
    info.parameters[0].dwords = 2;
    struct {
        u32 code[ARRAY_COUNT(k_gfx7_byte_order)];
        Gfx7Use use;
    } packed;
    memcpy(packed.code, k_gfx7_byte_order, sizeof(k_gfx7_byte_order));
    packed.use = {0, 4, 0, 0};
    CHECK(translate_with(ir, packed.code, sizeof(packed), info, false, &desc, &out, &dump));
    // v0 is a logical lane ID (0..63), so each half's first store needs no
    // byte masks. The two unrestricted loaded dwords and their two stores
    // retain both 00ff00ff masks; all four original stores must survive.
    CHECK(count(dump, "0xFF00FF") == 8 && count(dump, "rawBufferStore") == 4);
}

static void test_offset_in_quads(IrModule* ir, IrShaderDesc& desc, TranslatedShader& out, Text& dump) {
    u32 code[ARRAY_COUNT(k_offset_in_quads)];
    memcpy(code, k_offset_in_quads, sizeof(code));
    CHECK(translate_with(ir, code, sizeof(code), memory_info(64), false, &desc, &out, &dump));
    CHECK(count(dump, "i32 3, i32 0, i32 undef") == 2); // both halves of the wave
    // Lanes of another EXEC may have another offset.
    for (u32& dword : code)
        if (dword == 0xbefe0428)
            dword = 0xbefe04c1; // s_mov_b64 exec, -1
    CHECK(!translate_with(ir, code, sizeof(code), memory_info(64), false, &desc, &out, &dump));
}

static void test_memory(IrModule* ir, IrShaderDesc& desc, TranslatedShader& out, Text& dump) {
    ShaderInfo wave32 = memory_info(32);
    TranslatedShader hlsl = {};

    // No branch on the kind: one read-write heap handle, each access read once, the shadow read once for the
    // view's bias (the slot's kind dword).
    CHECK(translate_with(ir, k_scalar_run, sizeof(k_scalar_run), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "br i1") == 0);
    CHECK(count(dump, "createHandleFromHeap") == 1);
    // Loads: the slot's kind dword (the bias) and the two scalar data loads; unmodified heap descriptors
    // rely on the desktop raw view's exact hardware bounds instead of extra shadow loads + per-dword selects.
    CHECK(count(dump, "rawBufferLoad") == 3);
    CHECK(count(dump, "and i32") == 1);
    CHECK(count(dump, "select") == 0);
    // Raw read-write views: the root UAV and the heap view; the shadow, a raw read-only one.
    CHECK(count(dump, "ResourceProperties { i32 4107, i32 0 }") == 2);
    CHECK(count(dump, "ResourceProperties { i32 11, i32 0 }") == 1);
    CHECK((desc.desc.flags & DXIL_FLAG_RESOURCE_HEAP) != 0);
    CHECK(declares(desc, DXIL_CLASS_SRV, SHADER_DESCRIPTOR_SHADOW_SPACE) &&
          declares(desc, DXIL_CLASS_UAV, 100));
    CHECK(out.table_reach[1] == 1);
    CHECK(count(dump, "i32 0xF3240") >= 1); // the slot bounded to the null slot (995904)
    // Where slots have read-only views, scalar loads read through those: the heap view is a raw read-only
    // one.
    const ShaderTarget read_views = {32, 32, false, false, true};
    CHECK(translate_with(ir, k_scalar_run, sizeof(k_scalar_run), wave32, false, &desc, &out, &dump, false,
                         read_views));
    CHECK(count(dump, "createHandleFromHeap") == 1 && count(dump, ", 0xF4240") == 1); // 1000000 slots on
    CHECK(count(dump, "ResourceProperties { i32 4107, i32 0 }") == 1);
    CHECK(count(dump, "ResourceProperties { i32 11, i32 0 }") == 2);
    // Not in programs that invalidate the scalar cache, to see what is stored while they run.
    u32 invalidating[ARRAY_COUNT(k_scalar_run) + 2] = {0xf4800000, 0xfa000000}; // s_dcache_inv
    memcpy(invalidating + 2, k_scalar_run, sizeof(k_scalar_run));
    CHECK(translate_with(ir, invalidating, sizeof(invalidating), wave32, false, &desc, &out, &dump, false,
                         read_views));
    CHECK(count(dump, "createHandleFromHeap") == 1 && count(dump, ", 0xF4240") == 0);
    const ShaderTarget sparse = {32, 32, false, false, false, true};
    CHECK(translate_with(ir, k_scalar_run, sizeof(k_scalar_run), wave32, false, &desc, &out, &dump, false,
                         sparse));
    CHECK(count(dump, "br i1") == 1 && count(dump, "icmp sge") == 1);
    ShaderInfo constants = wave32;
    constants.parameters[1].ranges[0].kind = RANGE_CBV;
    CHECK(translate_with(ir, k_scalar_run, sizeof(k_scalar_run), constants, false, &desc, &out, &dump, false,
                         sparse));
    CHECK(count(dump, "ResourceProperties { i32 13, i32 65536 }") == 1);
    CHECK(count(dump, "br i1") == 1);
    CHECK(translate_with(ir, invalidating, sizeof(invalidating), wave32, false, &desc, &out, &dump, false,
                         sparse));
    CHECK(count(dump, "br i1") == 0 && count(dump, "createHandleFromHeap") == 1);
    CHECK(translate_with(ir, k_scalar_split, sizeof(k_scalar_split), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "br i1") == 0 && count(dump, "rawBufferLoad") == 3 && count(dump, "select") == 0);

    // Modifying num_records (dword 2) in registers after loading the descriptor keeps the software bounds
    // check.
    static const u32 k_scalar_mod_bounds[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xbe920384,             // s_mov_b32 s18, 4 (clamps records in-register)
        0xf4280508, 0xfa000000, // s_buffer_load_dwordx4 s[20:23], s[16:19], 0x0
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0x7e020214,             // v_mov_b32_e32 v1, s20
        0x4a020217,             // v_add_nc_u32_e32 v1, s23, v1
        0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
        0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
        END,
    };
    CHECK(translate_with(ir, k_scalar_mod_bounds, sizeof(k_scalar_mod_bounds), wave32, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "select") >= 1 && count(dump, "icmp") >= 1);

    // The bias is read once per descriptor where its uses are dominated: a shadow read and an AND for both
    // reads, no branch but the program's. v2 = lane << 2 ([0..124]) and +4 ([4..128]) are provably below
    // 0x80000000, so UMin range subsumption drops both redundant offset clamps; unbounded offsets keep them.
    CHECK(translate_with(ir, k_bias_dominated, sizeof(k_bias_dominated), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "rawBufferLoad") == 3 && count(dump, "and i32") == 1);
    CHECK(count(dump, "i32 0x80000000)") == 0);
    CHECK(count(dump, "br i1") == 1);
    static const u32 k_bias_unbounded[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0x7e040203,             // v_mov_b32_e32 v2, s3 (unbounded offset)
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xe0301000, 0x80040102, // buffer_load_dword v1, v2, s[16:19], 0 offen
        0xbf8c3f70,             // s_waitcnt vmcnt(0)
        0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
        END,
    };
    CHECK(translate_with(ir, k_bias_unbounded, sizeof(k_bias_unbounded), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "i32 0x80000000)") == 1);
    // Both indexed accesses use one header for the bias, stride and count.
    CHECK(translate_with(ir, k_bias_indexed, sizeof(k_bias_indexed), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "rawBufferLoad") == 3 && count(dump, "i8 15, i32 4") == 1);
    CHECK(count(dump, "br i1") == 0);

    // A root read of four dwords: one load with all four components, no guard under the full EXEC.
    CHECK(translate_with(ir, k_root_load, sizeof(k_root_load), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "rawBufferLoad") == 1 && count(dump, "i8 15, i32 4") == 1);
    CHECK(count(dump, "br i1") == 0);

    // Updating the stride in a root CBV must still read the bound buffer, not
    // look up the synthetic descriptor words as a GPU virtual address.
    ShaderInfo cbv = wave32;
    cbv.user_sgprs = 8;
    cbv.parameter_count = 2;
    cbv.parameters[1] = {USER_DATA_ROOT_CBV, 4, 2, 1};
    const u32 stride_ops[] = {0xbe851d94u, 0xbe851b94u};
    for (u32 bitset : stride_ops) {
        const u32 code[] = {
            bitset,                 // s_bitset{1,0}_b32 s5, 20
            0xf4200202, 0xfa000000, // s_buffer_load_dword s8, s[4:7], null
            0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
            0x7e080208,             // v_mov_b32_e32 v4, s8
            0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
            STORE_V4, END,
        };
        CHECK(translate_with(ir, code, sizeof(code), cbv, false, &desc, &out, &dump));
        CHECK(count(dump, "rawBufferLoad") == 1 && count(dump, "rawBufferStore") == 1);
        CHECK(count(dump, "createHandleFromHeap") == 0);
    }

    // Sampling goes through a float view; the load and the store through a float view or a uint one, as the
    // slot's holds float or integer values: a uniform branch on the shadow's element type (read once).
    CHECK(translate_with(ir, k_images, sizeof(k_images), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "sampleLevel") == 1 && count(dump, "textureLoad") == 2 &&
          count(dump, "textureStore") == 2);
    CHECK(count(dump, "ResourceProperties { i32 4098, i32 1033 }") >= 1); // read-write 2D float4 texture
    CHECK(count(dump, "ResourceProperties { i32 4098, i32 1029 }") >= 1); // uint4
    CHECK(count(dump, "br i1") == 2 && count(dump, "rawBufferLoad") == 1);
    u64 image_flags = DXIL_FLAG_TYPED_UAV_LOAD_FORMATS | DXIL_FLAG_SAMPLER_HEAP | DXIL_FLAG_RESOURCE_HEAP;
    CHECK((desc.desc.flags & image_flags) == image_flags);
    // Integer views store the registers' bits as they are (an R32_UINT texel gets 1000, where a float view
    // would flush the denormal its bits make), float views their float values; 16-bit data are integer
    // halves, sign-extended for signed views (a select on the element type), or half floats.
    CHECK(translate_with(ir, k_image_store_types, sizeof(k_image_store_types), wave32, false, &desc, &out,
                         &dump));
    // Both stores go through one descriptor in a row: one branch for the run.
    CHECK(count(dump, "br i1") == 1);
    CHECK(count(dump, "textureStore.i32") == 2 && count(dump, "textureStore.f32") == 2);
    CHECK(count(dump, "i32 undef, i32 1000, i32 0, i32 0, i32 0, i8 15)") == 1);
    CHECK(count(dump, "ashr i32") == 2 && count(dump, "legacyF16ToF32") == 1);
    CHECK(count(dump, "fptoui") == 0 && count(dump, "fptosi") == 0);
    // Loads from integer views give the texels' bits; only the float views' convert (to bits, to halves).
    // Nothing writes through the slot, so the run of loads switches across the 4 (view kind x element type)
    // arms with one join, each loading the texel both loads read once.
    CHECK(translate_with(ir, k_image_load_types, sizeof(k_image_load_types), wave32, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "br i1") == 3);
    CHECK(count(dump, "textureLoad.i32") == 2 && count(dump, "textureLoad.f32") == 2);
    // 16-bit texture loads pack float channels via hardware legacyF32ToF16 (matching the HLSL front end).
    CHECK(count(dump, "legacyF32ToF16") == 4 && count(dump, ", i32 113)") == 0);
    CHECK(count(dump, "fptoui") == 0 && count(dump, "fptosi") == 0);
    // The HLSL front end makes the same choice.
    CHECK(shader_translate(k_image_store_types, sizeof(k_image_store_types), wave32, {32, 32}, &hlsl));
    CHECK(hlsl.hlsl.data && strstr(hlsl.hlsl.data, "RWTexture2D<uint4> tex_") &&
          strstr(hlsl.hlsl.data, "= uint4(v4, 0u, 0u, 0u);") &&
          strstr(hlsl.hlsl.data, "= float4(asfloat(v4), 0.0f, 0.0f, 0.0f);") &&
          strstr(hlsl.hlsl.data, "(e_ == 2u ? asuint(asint((v0 << 16)) >> 16) : (v0 & 0xffffu))"));
    CHECK(shader_translate(k_image_load_types, sizeof(k_image_load_types), wave32, {32, 32}, &hlsl));
    CHECK(hlsl.hlsl.data && strstr(hlsl.hlsl.data, "uint4 q_ = tex_[") &&
          strstr(hlsl.hlsl.data, "uint4 q_ = asuint(tex_[") && strstr(hlsl.hlsl.data, "(q_.x & 0xffffu)"));
    // Gathers from mip 0 read integer views' texels unfiltered: through a uint view for them (the i32
    // overload, whose results are the bits), a float view otherwise, under one branch on the element type.
    CHECK(translate_with(ir, k_image_gather_types, sizeof(k_image_gather_types), wave32, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "br i1") == 1 && count(dump, "rawBufferLoad") == 1);
    CHECK(count(dump, "textureGather.i32") == 1 && count(dump, "textureGather.f32") == 1);
    CHECK(count(dump, "ResourceProperties { i32 2, i32 1029 }") >= 1); // 2D uint4 texture
    CHECK(count(dump, "ResourceProperties { i32 2, i32 1033 }") >= 1); // 2D float4 texture
    CHECK(shader_translate(k_image_gather_types, sizeof(k_image_gather_types), wave32, {32, 32}, &hlsl));
    CHECK(hlsl.hlsl.data && strstr(hlsl.hlsl.data, "Texture2D<uint4> tex_") &&
          strstr(hlsl.hlsl.data, "uint4 r_ = tex_.GatherGreen(smp_, ") &&
          strstr(hlsl.hlsl.data, "uint4 r_ = asuint(tex_.GatherGreen(smp_, "));

    CHECK(translate_with(ir, k_lds, sizeof(k_lds), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "groupshared") == 1 && count(dump, "atomicrmw add") == 1);
    // Two barriers: the program's, and an LDS fence between the atomic and the read of what neighbouring
    // lanes' atomics wrote (no barrier between them; a group of one wave syncs too).
    CHECK(count(dump, "barrier") == 2 && count(dump, "load i32") >= 2);
    CHECK(count(dump, "@dx.op.barrier(i32 80, i32 9)") == 1);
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

    // A DS_READ2/WRITE2 pair may share its bounds guard only when the even first
    // dword and its odd companion cannot wrap or straddle the LDS allocation.
    ShaderInfo pair_info = wave64_info();
    pair_info.threads[0] = pair_info.wave_size = 32;
    pair_info.group_id_mask = 1;
    pair_info.lds_bytes = 128;
    u32 pair_code[] = {
        0x34020081, 0x4a020202, 0x34020283, // v1 = (2 * v0 + group_id.x) << 3
        0x7e0c0300, 0x7e0e0202,             // v6 = v0; v7 = group_id.x
        0x7da80090,                         // v_cmpx_gt_u32 16, v0
        0xd8380100, 0x00070601,             // ds_write2_b32 v1, v6, v7, offsets 0,1
        0xbefe03c1, 0xbf8cc07f, 0xbf8a0000, // restore EXEC, wait, barrier
        0xd8dc0100, 0x04000001,             // ds_read2_b32 v[4:5], v1, offsets 0,1
        0xbf8cc07f, 0x34040083, 0xe0741000, 0x80000402, END,
    };
    CHECK(translate_with(ir, pair_code, sizeof(pair_code), pair_info, false, &desc, &out, &dump));
    CHECK(count(dump, "br i1") == 1 && count(dump, "icmp ule") == 1 && count(dump, "load i32 @lds") == 2);
    // Unknown alignment, odd first offset, nonadjacent offsets, and an odd-sized
    // allocation all need independent bounds checks. Do not elide them.
    for (u32 mode = 0; mode < 4; ++mode) {
        pair_code[0] = mode == 0 ? 0x34020084 : 0x34020081;
        pair_code[2] = mode == 0 ? 0xbf800000 : 0x34020283;
        u32 offsets = mode == 1 ? 0x0201 : mode == 2 ? 0x0300 : 0x0100;
        pair_code[6] = 0xd8380000 | offsets;
        pair_code[11] = 0xd8dc0000 | offsets;
        pair_info.lds_bytes = mode == 3 ? 124 : 128;
        CHECK(translate_with(ir, pair_code, sizeof(pair_code), pair_info, false, &desc, &out, &dump));
        CHECK(count(dump, "br i1") == 2 && count(dump, "icmp ule") == 2 && count(dump, "load i32 @lds") == 2);
    }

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

    // Both halves of both formatted loads under one switch on the element type the slot's view holds (the
    // kind dword read once): every buffer view is a read-write view, so there is no kind to test. The float
    // and integer arms load each half's element once through their typed view (the two loads read the same
    // element); the arm for 3-channel floats reads each half's three dwords through the raw view.
    CHECK(translate_with(ir, k_halves_by_kind, sizeof(k_halves_by_kind), memory_info(64), false, &desc, &out,
                         &dump));
    CHECK(count(dump, "switch i32") == 1 && count(dump, "br i1") == 0 &&
          count(dump, "createHandleFromHeap") == 1);
    CHECK(count(dump, "dx.op.bufferLoad") == 4 && count(dump, "rawBufferLoad") == 3);
    CHECK(declares(desc, DXIL_CLASS_SRV, SHADER_DESCRIPTOR_SHADOW_SPACE));

    // Its own switch on the element type (translate_with verifies the IR): each arm's value meets the
    // others' in a phi at the join, before the write under EXEC.
    CHECK(translate_with(ir, k_format_after_skip, sizeof(k_format_after_skip), wave32, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "switch i32") == 1 && count(dump, "dx.op.bufferLoad") == 2);

    CHECK(translate_with(ir, k_guarded_root_load, sizeof(k_guarded_root_load), wave32, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "br i1") == 1 && count(dump, "phi") >= 1);

    CHECK(translate_with(ir, k_formats, sizeof(k_formats), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "rawBufferLoad") == 1 && count(dump, "rawBufferStore") == 1 &&
          count(dump, "i8 1, i32 4") == 2);
    // unorm: decoded bit-exactly via split hi/lo fmad(cf, lo, fmul(cf, hi)) with zero 64-bit ops or division,
    // stored as round(x * 255).
    CHECK(count(dump, "fdiv") == 0 && count(dump, "unary.f32(i32 26,") == 4);
    CHECK(count(dump, "(i32 33,") == 0 && count(dump, "tertiary.f32(i32 46,") == 4);

    CHECK(translate_with(ir, k_gather_atomic_append, sizeof(k_gather_atomic_append), wave32, false, &desc,
                         &out, &dump));
    // The taps whose results are read (v4: one) and the two size queries that place them.
    CHECK(count(dump, "sampleLevel") == 1 && count(dump, "getDimensions") == 2 &&
          count(dump, "atomicBinOp") == 1);
    CHECK(out.sampler_count == 1 && out.samplers[0].filter == 0); // the taps' point copy
    CHECK(count(dump, "atomicrmw add") == 1 && count(dump, "waveReadLaneAt") == 1);

    CHECK(translate_with(ir, k_spill_reuse_image, sizeof(k_spill_reuse_image), wave32, false, &desc, &out,
                         &dump));
    // Reading the initial lane ID from lane 31 gives 31, not a lane-varying
    // value. Its add into the sampled dword and the final store still execute.
    CHECK(count(dump, "sampleLevel") == 1 && count(dump, "waveReadLaneAt") == 0 &&
          count(dump, ", 31\n") == 1 && count(dump, "rawBufferStore") == 1);
    CHECK(shader_translate(k_spill_reuse_image, sizeof(k_spill_reuse_image), wave32, {32, 32}, &hlsl));

    CHECK(translate_with(ir, k_lds16_global, sizeof(k_lds16_global), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "cmpxchg") == 1 && count(dump, "rawBufferLoad") == 1);

    CHECK(translate_with(ir, k_signed_lds_atomic, sizeof(k_signed_lds_atomic), wave32, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "atomicrmw min") == 1);
    CHECK(shader_translate(k_signed_lds_atomic, sizeof(k_signed_lds_atomic), wave32, {32, 32}, &hlsl));
    CHECK(hlsl.hlsl.data &&
          strstr(hlsl.hlsl.data, "InterlockedCompareExchange(g_lds[lds_at(a_)]") != nullptr);

    // A descriptor for each lane: one read through a view that differs by lane, and no loop.
    CHECK(
        translate_with(ir, k_descriptor_loop, sizeof(k_descriptor_loop), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "phi") == 0 && count(dump, "waveActive") == 0);
    CHECK(count(dump, "createHandleFromHeap") == 1 && count(dump, "i1 false, i1 true)") == 1);
    // The loop stays where the last pass' scalar is read after it, and where it starts with other lanes
    // than EXEC's.
    u32 kept[ARRAY_COUNT(k_descriptor_loop)];
    memcpy(kept, k_descriptor_loop, sizeof(kept));
    kept[15] = 0x4a080815; // v_add_nc_u32_e32 v4, s21, v4
    CHECK(translate_with(ir, kept, sizeof(kept), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "phi") != 0 && count(dump, "i1 false, i1 true)") == 0);
    memcpy(kept, k_descriptor_loop, sizeof(kept));
    kept[4] = 0xbe940391; // s_mov_b32 s20, 17
    CHECK(translate_with(ir, kept, sizeof(kept), wave32, false, &desc, &out, &dump));
    CHECK(count(dump, "phi") != 0 && count(dump, "i1 false, i1 true)") == 0);

    // Even an ordinary add can observe the per-pass masks as data.
    memcpy(kept, k_descriptor_loop, sizeof(kept));
    const u32 mask_adds[] = {0x4a040414u, 0x4a04047eu}; // v_add_nc_u32 v2, s20/exec_lo, v2
    for (u32 add : mask_adds) {
        kept[9] = add;
        CHECK(translate_with(ir, kept, sizeof(kept), wave32, false, &desc, &out, &dump));
        CHECK(count(dump, "phi") != 0 && count(dump, "i1 false, i1 true)") == 0);
    }
    // With partial EXEC the inactive lanes must share a valid texture with the first active lane.
    memcpy(kept, k_descriptor_loop, sizeof(kept));
    kept[3] = 0xbefe0391;  // s_mov_b32 exec_lo, 17
    kept[7] = 0xf40c0606;  // s_load_dwordx8 s[24:31], s[12:13], s21
    kept[10] = 0xf0001108; // image_load v4, v[0:1], s[24:31] dmask:0x1 dim:2D unorm
    kept[11] = 0x00060400;
    CHECK(translate_with(ir, kept, sizeof(kept), wave32, false, &desc, &out, &dump));
    // The dynamic format branches join with a phi; every arm needs a non-uniform handle.
    CHECK(count(dump, "waveActiveBit") == 1 && count(dump, "textureLoad") != 0);
    CHECK(count(dump, "createHandleFromHeap") == count(dump, "i1 false, i1 true)"));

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

    // A lane read like ds_bpermute_b32's, its lane from the pattern: one per half (the EXEC reads fold under
    // the known EXEC).
    CHECK(translate(ir, k_swizzle, sizeof(k_swizzle), true, desc, out, dump));
    CHECK(count(*dump, "waveReadLaneAt") == 2);
    TranslatedShader hlsl = {};
    CHECK(shader_translate(k_swizzle, sizeof(k_swizzle), wave64_info(), {32, 32}, &hlsl));
    CHECK(strstr(hlsl.hlsl.data, "g_lds[") == nullptr);
    u32 masked[] = {0xd8d4c021, 0x04000000, STORE_V4, END};
    CHECK(translate(ir, masked, sizeof(masked), true, desc, out, dump));
    CHECK(count(*dump, "waveReadLaneAt") == 2);
    CHECK(shader_translate(masked, sizeof(masked), wave64_info(), {32, 32}, &hlsl));
    hlsl.hlsl.release();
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

// --- loop caps (SHADER_LOOP_CAP_PIXEL ...) -------------------------------------------------------------

// A loop whose trip count comes from data (each lane loops until v4 reaches its v0): counted and capped.
static const u32 k_loop_data[] = {
    0x7e080280, // v_mov_b32_e32 v4, 0
    0x34040082, // v_lshlrev_b32_e32 v2, 2, v0
    0x4a080881, // loop: v_add_nc_u32_e32 v4, 1, v4
    0x7d820104, // v_cmp_lt_u32_e32 vcc, v4, v0
    0xbf87fffd, // s_cbranch_vccnz loop
    STORE_V4,   END,
};

// A loop the program runs 10 times itself (s4 from 0, step 1, while below 10): no counter of ours.
static const u32 k_loop_fixed[] = {
    0xbe840380, // s_mov_b32 s4, 0
    0x7e080280, // v_mov_b32_e32 v4, 0
    0x34040082, // v_lshlrev_b32_e32 v2, 2, v0
    0x4a080883, // loop: v_add_nc_u32_e32 v4, 3, v4
    0x80048104, // s_add_u32 s4, s4, 1
    0xbf0a8a04, // s_cmp_lt_u32 s4, 10
    0xbf85fffc, // s_cbranch_scc1 loop
    STORE_V4,   END,
};

// The fixed loop unrolled by two, as compilers emit counted loops: two steps of the counter per test, 5 runs.
static const u32 k_loop_fixed_unrolled[] = {
    0xbe840380, // s_mov_b32 s4, 0
    0x7e080280, // v_mov_b32_e32 v4, 0
    0x34040082, // v_lshlrev_b32_e32 v2, 2, v0
    0x4a080883, // loop: v_add_nc_u32_e32 v4, 3, v4
    0x80048104, // s_add_u32 s4, s4, 1
    0x4a080883, // v_add_nc_u32_e32 v4, 3, v4
    0x80048104, // s_add_u32 s4, s4, 1
    0xbf0a8a04, // s_cmp_lt_u32 s4, 10
    0xbf85fffa, // s_cbranch_scc1 loop
    STORE_V4,   END,
};

// A fixed loop tested at its top, stepped after the test, of 100000 runs: past SHADER_LOOP_CAP_FIXED, which
// caps it.
static const u32 k_loop_fixed_long[] = {
    0xbe850380,             // s_mov_b32 s5, 0
    0x7e080280,             // v_mov_b32_e32 v4, 0
    0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
    0xbf09ff05, 0x000186a0, // loop: s_cmp_ge_u32 s5, 0x186a0
    0xbf850003,             // s_cbranch_scc1 done
    0x4a080881,             // v_add_nc_u32_e32 v4, 1, v4
    0x80058105,             // s_add_u32 s5, s5, 1
    0xbf82fffa,             // s_branch loop
    STORE_V4,               // done:
    END,
};

// A pixel shader's data-dependent loop (wave32), then an export carrying the valid mask.
static const u32 k_loop_pixel[] = {
    0x7e080280,             // v_mov_b32_e32 v4, 0
    0x4a080881,             // loop: v_add_nc_u32_e32 v4, 1, v4
    0x7d820104,             // v_cmp_lt_u32_e32 vcc_lo, v4, v0
    0xbf87fffd,             // s_cbranch_vccnz loop
    0xf800180f, 0x04040404, // exp mrt0, v4, v4, v4, v4 done vm
    END,
};

// A mesh shader's data-dependent loop (wave32, 48 threads per group), then a position and a line.
static const u32 k_loop_mesh[] = {
    0xbefc03ff, 0x00030030, // s_mov_b32 m0, 0x30030
    0xbf900009,             // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
    0xd7650000, 0x020100c1, // v_mbcnt_lo_u32_b32 v0, -1, 0
    0x7e020280,             // v_mov_b32_e32 v1, 0
    0x4a020281,             // loop: v_add_nc_u32_e32 v1, 1, v1
    0x7d820101,             // v_cmp_lt_u32_e32 vcc_lo, v1, v0
    0xbf87fffd,             // s_cbranch_vccnz loop
    0x7e020d01,             // v_cvt_f32_u32_e32 v1, v1
    0x7e040280,             // v_mov_b32_e32 v2, 0
    0x7e060280,             // v_mov_b32_e32 v3, 0
    0x7e0802f2,             // v_mov_b32_e32 v4, 1.0
    0xf80008cf, 0x04030201, // exp pos0, v1, v2, v3, v4 done
    0xf8000941, 0x00000000, // exp prim, v0, off, off, off done
    END,
};

static void test_loop_caps(IrModule* ir, IrShaderDesc* desc, TranslatedShader* out, Text* dump) {
    // The data-dependent loop: a counter stepped on the edge back (add, compare with the compute cap,
    // branch), and one block every latch leaves by, where the wave's first lane notes the program (the
    // claim, the hits, the loop's code offset + 1, its stage and cap) and the wave goes to the end.
    CHECK(translate(ir, k_loop_data, sizeof(k_loop_data), false, desc, out, dump));
    CHECK(count(*dump, "icmp ult i32") == 3 && count(*dump, ", 0x10000\n") == 1);
    CHECK(count(*dump, "waveIsFirstLane") == 0 && count(*dump, "atomicCompareExchange") == 3 &&
          count(*dump, "atomicBinOp") == 1);
    CHECK(count(*dump, "i32 9)") == 1 && count(*dump, "i32 0x3010000)") == 1);
    CHECK(out->uses_miss_record && declares(*desc, DXIL_CLASS_UAV, SHADER_DIRECTORY_SPACE));
    CHECK(count(*dump, "ret void") == 2); // the program's end and the capped wave's
    // Native wave64: the same cap note, its election by one prefix count across all 64 lanes.
    CHECK(translate_with(ir, k_loop_data, sizeof(k_loop_data), wave64_info(), false, desc, out, dump, false,
                         {32, 64}));
    CHECK(count(*dump, "waveIsFirstLane") == 0 && count(*dump, "wavePrefixOp") == 1 &&
          count(*dump, "atomicCompareExchange") == 3 && count(*dump, "atomicBinOp") == 1);
    CHECK(count(*dump, ", 0x10000\n") == 1 && count(*dump, "ret void") == 2 && out->uses_miss_record);
    // The fixed loop runs its 10 times as the program says: no counter, no note, no miss record.
    CHECK(translate(ir, k_loop_fixed, sizeof(k_loop_fixed), false, desc, out, dump));
    // The guest computes v4 = 10*3 before its store. Constant evaluation
    // removes the backedge, but both halves still store exactly 30.
    CHECK(count(*dump, "icmp ult i32") == 0 && count(*dump, "br ") == 0 &&
          count(*dump, "waveIsFirstLane") == 0 && count(*dump, "atomic") == 0 &&
          count(*dump, "rawBufferStore") == 2 && count(*dump, "i32 undef, i32 30, i32 undef") == 2);
    CHECK(!out->uses_miss_record && !declares(*desc, DXIL_CLASS_UAV, SHADER_DIRECTORY_SPACE));
    // Unrolled, it is as fixed: the steps between two tests add up.
    CHECK(translate(ir, k_loop_fixed_unrolled, sizeof(k_loop_fixed_unrolled), false, desc, out, dump));
    CHECK(count(*dump, "waveIsFirstLane") == 0 && count(*dump, "atomic") == 0 && !out->uses_miss_record);
    // 100000 runs pass the ceiling: capped there (the counter is stepped on the unconditional jump back).
    CHECK(translate(ir, k_loop_fixed_long, sizeof(k_loop_fixed_long), false, desc, out, dump));
    CHECK(count(*dump, ", 0x10000\n") == 1 && count(*dump, "i32 0x3010000)") == 1);
    // Its way out is decided by a scalar compare: the capped wave notes its operands and offset too.
    CHECK(count(*dump, "atomicCompareExchange") == 6);

    // A pixel shader at the cap discards every lane, then stores its outputs as they are at the end.
    ShaderInfo pixel = {};
    pixel.stage = SHADER_PIXEL;
    pixel.wave_size = 32;
    pixel.ps_input_addr = 1u << 1; // persp center
    pixel.resource_heap_sgpr = pixel.sampler_heap_sgpr = NO_HEAP_SGPR;
    CHECK(translate_with(ir, k_loop_pixel, sizeof(k_loop_pixel), pixel, false, desc, out, dump));
    CHECK(count(*dump, ", 256\n") == 1 && count(*dump, "atomicBinOp") == 1);
    // The export's discard of lanes without EXEC, and the capped wave's.
    CHECK(count(*dump, "@dx.op.discard") == 2 && count(*dump, "@dx.op.discard(i32 82, i1 true)") == 1);
    CHECK(count(*dump, "storeOutput") == 4 && count(*dump, "ret void") == 1);

    // A mesh shader at the cap leaves the loop for the program's one end: no return inside the loop, and
    // the stores after the loop skipped.
    ShaderInfo mesh = {};
    mesh.stage = SHADER_MESH;
    mesh.user_sgpr_first = 8;
    mesh.user_sgprs = 8;
    mesh.mesh_root_end = 16;
    mesh.wave_size = 32;
    mesh.mesh_topology = 2; // lines
    mesh.mesh_threads = mesh.mesh_max_vertices = mesh.mesh_max_primitives = 48;
    mesh.resource_heap_sgpr = mesh.sampler_heap_sgpr = NO_HEAP_SGPR;
    CHECK(translate_with(ir, k_loop_mesh, sizeof(k_loop_mesh), mesh, false, desc, out, dump));
    CHECK(count(*dump, ", 512\n") == 1 && count(*dump, "atomicBinOp") == 1);
    CHECK(count(*dump, "i32 0x4000200)") == 1 && count(*dump, "ret void") == 1);
    CHECK(count(*dump, "storeVertexOutput") == 4);

    // The HLSL front end caps the same loops the same way (mesh shaders aside, see emit_control_flow).
    TranslatedShader hlsl = {};
    CHECK(shader_translate(k_loop_data, sizeof(k_loop_data), wave64_info(), {32, 32}, &hlsl));
    CHECK(hlsl.uses_miss_record && hlsl.hlsl.data &&
          strstr(hlsl.hlsl.data, "if (++loop_1 > 65536u) { note_loop_cap(8u, 50397184u); return; }"));
    CHECK(shader_translate(k_loop_fixed, sizeof(k_loop_fixed), wave64_info(), {32, 32}, &hlsl));
    CHECK(!hlsl.uses_miss_record && hlsl.hlsl.data && !strstr(hlsl.hlsl.data, "note_loop_cap"));
    CHECK(shader_translate(k_loop_pixel, sizeof(k_loop_pixel), pixel, {32, 32}, &hlsl));
    CHECK(hlsl.hlsl.data &&
          strstr(hlsl.hlsl.data, "> 256u) { note_loop_cap(4u, 33554688u); discard; return output; }"));

    // Multi-wave compute groups with s_barrier break out of capped loops instead of returning early so
    // waves still converge at s_barrier.
    static const u32 k_loop_barrier[] = {
        0xd4c40008, 0x000200c0, // v_cmp_gt_u32 s[8:9], 64, v0
        0xbefe0408,             // s_mov_b64 exec, s[8:9]
        0xbf880006,             // s_cbranch_execz +6
        0x4a0800ff, 0x00002710, // v_add_nc_u32 v4, 10000, v0
        0x7e140504,             // v_readfirstlane_b32 s10, v4
        0x800ac10a,             // s_add_u32 s10, s10, -1
        0xbf01800a,             // s_cmp_lg_i32 s10, 0
        0xbf85fffd,             // s_cbranch_scc1 -3
        0xbefe04c1,             // s_mov_b64 exec, -1
        0xbf8a0000,             // s_barrier
        0x34040082,             // v_lshlrev_b32 v2, 2, v0
        STORE_V4,   END,
    };
    ShaderInfo two_waves = wave64_info();
    two_waves.threads[0] = 128;
    CHECK(translate_with(ir, k_loop_barrier, sizeof(k_loop_barrier), two_waves, false, desc, out, dump));
    CHECK(out->uses_miss_record && count(*dump, ", 0x10000\n") == 1 && count(*dump, "ret void") == 1);
    CHECK(count(*dump, "@dx.op.barrier(i32 80, i32 13)") == 1);
    CHECK(shader_translate(k_loop_barrier, sizeof(k_loop_barrier), two_waves, {32, 32}, &hlsl));
    CHECK(hlsl.uses_miss_record && hlsl.hlsl.data && strstr(hlsl.hlsl.data, "bool capped_ = false;") &&
          strstr(hlsl.hlsl.data, "capped_ = true; note_loop_cap(") &&
          strstr(hlsl.hlsl.data, "} break; }"));
    hlsl.hlsl.release();
}

// The exact UNORM decode translated formatted loads use (exact_unorm in translate_ir_memory.cpp), step for
// step on the CPU: c's bits repeated to 64 places, normalized, rounded to 24 bits, scaled by a power of two.
// Every code of every width matches the correctly rounded quotient (a double quotient rounded to float: the
// quotient is never close enough to a float tie for the double's own rounding to matter).
static f32 unorm_like_translation(u32 c, u32 w) {
    if (!c)
        return 0.0f;
    u64 bits = 0;
    for (s32 at = 64 - (s32)w; at > -(s32)w; at -= (s32)w)
        bits |= at >= 0 ? (u64)c << at : (u64)c >> -at;
    u32 lz = 0;
    while (!(c & (1u << (w - 1 - lz))))
        lz++;
    u64 top = bits << lz;
    u32 q = (u32)(top >> 40) + (u32)((top >> 39) & 1);
    u32 scale_bits = (127u - 24u - lz) << 23;
    f32 scale;
    memcpy(&scale, &scale_bits, 4);
    return (f32)q * scale;
}

static void test_exact_unorm() {
    u32 wrong = 0;
    for (u32 w = 1; w <= 16; w++) {
        u32 most = (1u << w) - 1u;
        for (u32 c = 0; c <= most; c++)
            wrong += unorm_like_translation(c, w) != (f32)((f64)c / (f64)most);
    }
    CHECK(wrong == 0);
    CHECK(unorm_like_translation(255, 8) == 1.0f && unorm_like_translation(65535, 16) == 1.0f);
}

static void test_pack_f16(IrModule* ir, IrShaderDesc* desc, TranslatedShader* out, Text* dump) {
    u32 code[] = {
        0x7e0802ff, 0x7d233c00, // v_mov_b32 v4, 0x7d233c00 (high: signaling NaN)
        0x7e0a02ff, 0x80014000, // v_mov_b32 v5, 0x80014000 (high: negative denormal)
        0xd7111904, 0x22020b04, // v_pack_b32_f16 v4, -|v4|, v5 op_sel:[1,1,0]
        STORE_V4,   END,
    };
    CHECK(translate(ir, code, sizeof(code), true, desc, out, dump));
    CHECK(count(*dump, "store i32 0x8001FD23") == 2); // one store per half, no quieting or flushing
    code[5] |= 1u << 27; // Raw OMOD bits decode, but cannot scale the B32 result.
    CHECK(translate(ir, code, sizeof(code), true, desc, out, dump));
    CHECK(count(*dump, "store i32 0x8001FD23") == 2);
    code[5] &= ~(1u << 27);

    TranslatedShader hlsl = {};
    const u32 pack = code[4];
    const u32 modifiers[] = {0x8000u, 0x4000u}; // CLAMP, destination OPSEL
    for (u32 modifier : modifiers) {
        code[4] = pack | modifier;
        CHECK(!translate(ir, code, sizeof(code), true, desc, out, dump));
        CHECK(strstr(out->error, "v_pack_b32_f16 with CLAMP or destination OPSEL") != nullptr);
        CHECK(!shader_translate(code, sizeof(code), wave64_info(), {32, 32}, &hlsl));
        CHECK(strstr(hlsl.error, "v_pack_b32_f16 with CLAMP or destination OPSEL") != nullptr);
    }
    hlsl.hlsl.release();
}

static void test_native_wave64(IrModule* ir, IrShaderDesc* desc, TranslatedShader* out, Text* dump) {
    static const ShaderTarget k_rdna = {32, 64};
    DxilLowering* lowering = dxil_lowering_create();
    CHECK(lowering != nullptr);
    IDxcValidator* validator = nullptr;
    if (DxcCreateInstanceProc create = dxc_entry(L"dxil.dll"))
        create(CLSID_DxcValidator, IID_PPV_ARGS(&validator));

    auto check_case = [&](const char* name, const u32* code, u32 size, const ShaderInfo& info,
                          u32 expect_threads) {
        IrTranslateOptions opts = {};
        if (!shader_translate_ir(code, size, info, k_rdna, ir, desc, out, &opts)) {
            printf("FAIL native wave64 %s: %s\n", name, out->error);
            g_failures++;
            return;
        }
        char err[256] = {};
        if (!ir_verify(ir, err, sizeof(err))) {
            printf("FAIL native wave64 %s: ir_verify: %s\n", name, err);
            g_failures++;
        }
        CHECK(desc->desc.kind == DXIL_SHADER_COMPUTE && desc->desc.wave_size == 64);
        CHECK(desc->desc.numthreads[0] == expect_threads && desc->desc.numthreads[1] == 1 &&
              desc->desc.numthreads[2] == 1);
        DxilBytes bytes = {};
        if (!dxil_from_ir(lowering, ir, desc->desc, DXIL_HASH_BYPASS, &bytes, err, sizeof(err))) {
            printf("FAIL native wave64 %s: dxil_from_ir: %s\n", name, err);
            g_failures++;
        } else if (validator && !dxil_validate(validator, name, bytes)) {
            g_failures++;
        }
        bytes.release();

        TranslatedShader hlsl = {};
        CHECK(shader_translate(code, size, info, k_rdna, &hlsl));
        CHECK(hlsl.hlsl.data && strstr(hlsl.hlsl.data, "[WaveSize(64)]") != nullptr);
        hlsl.hlsl.release();

        dump->clear();
        ir_dump(ir, dump);
    };

    // 1. Simple Wave64 compute: [WaveSize(64)], numthreads=64, single store (not doubled), no select.
    check_case("w64_full_exec", k_full_exec, sizeof(k_full_exec), wave64_info(), 64);
    CHECK(count(*dump, "rawBufferStore") == 1 && strstr(dump->data, "select") == nullptr);

    static const u32 lane_id[] = {
        0xd7650004, 0x020100c1, // v_mbcnt_lo_u32_b32 v4, -1, 0
        0xd7660004, 0x020208c1, // v_mbcnt_hi_u32_b32 v4, -1, v4
        STORE_V4, END,
    };
    check_case("w64_lane_id", lane_id, sizeof(lane_id), wave64_info(), 64);
    CHECK(count(*dump, "waveGetLaneIndex") == 1 && count(*dump, "select i1") == 0);
    static const u32 biased_lane[] = {
        0xd7650004, 0x020102c1, // v_mbcnt_lo_u32_b32 v4, -1, 1
        0xd7660004, 0x020208c1, // v_mbcnt_hi_u32_b32 v4, -1, v4
        STORE_V4, END,
    };
    check_case("w64_biased_lane", biased_lane, sizeof(biased_lane), wave64_info(), 64);
    CHECK(count(*dump, "add i32") != 0);

    // 2. Partial threadgroup (80 threads = 2 waves of 64 -> numthreads=128).
    ShaderInfo partial = wave64_info();
    partial.threads[0] = 80;
    check_case("w64_partial_group", k_full_exec, sizeof(k_full_exec), partial, 128);
    CHECK(strstr(dump->data, "icmp ult") != nullptr);

    // 3. Partial EXEC writes (exec_lo & exec_hi), s_mov_b32 reading exec_hi, s_and_b32 on exec_lo,
    //    s_and_saveexec_b64, s_andn2_b64, v_cmp, v_cndmask, v_mbcnt_lo/hi, v_readfirstlane/readlane/writelane.
    static const u32 k_w64_masks_and_lanes[] = {
        0x7d880094,             // v_cmp_gt_u32_e32 vcc, 20, v0
        0xbe8a246a,             // s_and_saveexec_b64 s[10:11], vcc
        0xbe8c037f,             // s_mov_b32 s12, exec_hi (read high half as 32-bit data)
        0x870d0c7e,             // s_and_b32 s13, exec_lo, s12
        0xbefe03ff, 0x0000ffff, // s_mov_b32 exec_lo, 0xffff
        0xbeff03ff, 0x0000ff00, // s_mov_b32 exec_hi, 0xff00
        0x878e817e,             // s_and_b64 s[14:15], exec, 1 (asymmetric inline constant 1)
        0xd7650004, 0x0201007e, // v_mbcnt_lo_u32_b32 v4, exec_lo, 0
        0xd7660004, 0x0202087f, // v_mbcnt_hi_u32_b32 v4, exec_hi, v4
        0xd7610004, 0x0201500d, // v_writelane_b32 v4, s13, 40
        0xd7600008, 0x02015104, // v_readlane_b32 s8, v4, 40
        0xd7600009, 0x02001104, // v_readlane_b32 s9, v4, s8
        0x7e1c0504,             // v_readfirstlane_b32 s14, v4
        0xd5010004, 0x00290280, // v_cndmask_b32_e64 v4, 0, 1, s[10:11]
        0x4a08080e,             // v_add_nc_u32_e32 v4, s14, v4
        0x8afe7e0a,             // s_andn2_b64 exec, s[10:11], exec
        0xbefe04c1,             // s_mov_b64 exec, -1
        STORE_V4,   END,
    };
    check_case("w64_masks_and_lanes", k_w64_masks_and_lanes, sizeof(k_w64_masks_and_lanes), wave64_info(), 64);

    // 4. Live SCC branch, ds_bpermute, ds_swizzle, ds_append, DPP: each runs ONCE (not doubled!).
    check_case("w64_live_scc", k_live_scc, sizeof(k_live_scc), wave64_info(), 64);
    CHECK(strstr(dump->data, "waveAnyTrue") != nullptr);

    check_case("w64_bpermute", k_bpermute, sizeof(k_bpermute), wave64_info(), 64);
    CHECK(count(*dump, "waveReadLaneAt") == 1);

    check_case("w64_swizzle", k_swizzle, sizeof(k_swizzle), wave64_info(), 64);
    CHECK(count(*dump, "waveReadLaneAt") == 1);

    ShaderInfo lds = wave64_info();
    lds.lds_bytes = 64;
    check_case("w64_append", k_append, sizeof(k_append), lds, 64);
    CHECK(count(*dump, "atomicrmw add") == 1 && count(*dump, "rawBufferStore") == 1);

    check_case("w64_dpp_twice", k_dpp_twice, sizeof(k_dpp_twice), wave64_info(), 64);
    CHECK(count(*dump, "waveReadLaneAt") == 1);

    check_case("w64_count_exec", k_count_exec, sizeof(k_count_exec), wave64_info(), 64);

    // Integer choice chains narrow EXEC and save intermediate masks before
    // a shared restoration. An empty wave can fall through the remaining
    // masked writes, but only if no scalar result of the skipped path is live.
    static const u32 empty_exec_choice[] = {
        0x34040082,             // v_lshlrev_b32 v2, 2, v0
        0x7e080291,             // v_mov_b32 v4, 17
        0xbe86047e,             // s_mov_b64 s[6:7], exec
        0x7daa0080,             // v_cmpx_ne_u32 0, v0
        0xbf880005,             // s_cbranch_execz join
        0x7e080281,             // v_mov_b32 v4, 1
        0xbe88047e,             // s_mov_b64 s[8:9], exec
        0x7daa0081,             // v_cmpx_ne_u32 1, v0
        0xbf880001,             // s_cbranch_execz join
        0x7e080282,             // v_mov_b32 v4, 2
        0xbefe0406,             // join: s_mov_b64 exec, s[6:7]
        STORE_V4, END,
    };
    check_case("w64_empty_exec_choice", empty_exec_choice, sizeof(empty_exec_choice), wave64_info(), 64);
    CHECK(count(*dump, "waveAnyTrue") == 0 && count(*dump, "rawBufferStore") == 1);
    CHECK(count(*dump, "select i1") >= 1); // guest EXEC masks still apply to VGPR writes

    // The mask saved in the skipped path must not be clobbered if the join
    // reads it. Only the later EXECZ can disappear.
    static const u32 live_saved_mask[] = {
        0x34040082, 0x7e080291,
        0xbe88047e,             // s_mov_b64 s[8:9], exec (old value)
        0xbe86047e, 0x7daa0080, 0xbf880005,
        0x7e080281, 0xbe88047e, 0x7daa0081, 0xbf880001, 0x7e080282,
        0xbefe0406,
        0xd5010004, 0x00210a83, // v_cndmask_b32 v4, 3, 5, s[8:9]
        STORE_V4, END,
    };
    check_case("w64_empty_exec_live_save", live_saved_mask, sizeof(live_saved_mask), wave64_info(), 64);
    CHECK(count(*dump, "waveAnyTrue") >= 1);

    // A skip over a lane revival is not a skip over an empty wave: EXEC may
    // be nonempty halfway through the skipped code. Preserve the branch.
    static const u32 revive_exec[] = {
        0x34040082, 0x7e080291, 0xbe86047e, 0x7daa0080,
        0xbf880002,             // s_cbranch_execz join
        0xbefe04c1,             // s_mov_b64 exec, -1
        0x7e080287,             // v_mov_b32 v4, 7
        0xbefe0406, STORE_V4, END,
    };
    check_case("w64_empty_exec_revive", revive_exec, sizeof(revive_exec), wave64_info(), 64);
    CHECK(count(*dump, "waveAnyTrue") != 0);

    // Do not move into a memory-side-effect region or touch Wave32 emulation.
    static const u32 skipped_store[] = {
        0x34040082, 0x7e080291, 0xbe86047e, 0x7daa0080,
        0xbf880002, STORE_V4, 0xbefe0406, STORE_V4, END,
    };
    check_case("w64_empty_exec_store", skipped_store, sizeof(skipped_store), wave64_info(), 64);
    CHECK(count(*dump, "waveAnyTrue") != 0);
    CHECK(translate(ir, empty_exec_choice, sizeof(empty_exec_choice), false, desc, out, dump));
    CHECK(desc->desc.wave_size == 32);

    // 5. Verify {32, 32} target still emits wave_size == 32, numthreads == 32.
    CHECK(translate(ir, k_full_exec, sizeof(k_full_exec), true, desc, out, dump));
    CHECK(desc->desc.wave_size == 32 && desc->desc.numthreads[0] == 32);

    if (validator)
        validator->Release();
    dxil_lowering_destroy(lowering);
}

static void test_heap_buffer_atomics(IrModule* ir, IrShaderDesc& desc, TranslatedShader& out, Text& dump) {
    // A partial EXEC, a heap slot, indexed addressing plus immediate and SGPR offsets. Export the old
    // value through a separate root UAV after restoring EXEC, so the inactive VGPR values matter too.
    u32 code[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
        0x7e060287,             // v_mov_b32_e32 v3, 7 (new value)
        0x7e080283,             // v_mov_b32_e32 v4, 3 (compare value)
        0xbefe0391,             // s_mov_b32 exec_lo, 17
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xe0006004, 0x03040300, // buffer_atomic_* v3, v0, s[16:19], s3 idxen glc offset:4
        0xbf8c3f70,             // s_waitcnt vmcnt(0)
        0xbefe03c1,             // s_mov_b32 exec_lo, -1
        0xe0701000, 0x80000302, // buffer_store_dword v3, v2, s[0:3], 0 offen
        END,
    };
    ShaderInfo info = memory_info(32);
    info.parameter_count = 2;
    DxilLowering* lowering = dxil_lowering_create();
    IDxcValidator* validator = nullptr;
    if (DxcCreateInstanceProc create = dxc_entry(L"dxil.dll"))
        create(CLSID_DxcValidator, IID_PPV_ARGS(&validator));
    IDxcCompiler3* compiler = nullptr;
    if (DxcCreateInstanceProc create = dxc_entry(L"dxcompiler.dll"))
        create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler));
    const struct {
        u32 op, binops, exchanges; // excludes the write-miss record's 1 ADD and 3 CAS, and mark_eager's 3 ORs
        const char* update;       // comparison/update used by a CAS loop (if any)
    } cases[] = {{50, 3, 0, nullptr}, // add
                 {49, 0, 3, nullptr}, // cmpswap
                 {53, 2, 1, "@dx.op.binary.i32(i32 38,"}, // smin on R32_UINT
                 {56, 2, 1, "@dx.op.binary.i32(i32 39,"}, // umax on R32_SINT
                 {60, 0, 3, "icmp uge"},                 // inc
                 {61, 0, 3, "icmp ugt"}};                // dec
    CHECK(lowering != nullptr);
    for (const auto& c : cases) {
        code[9] = 0xe0006004 | c.op << 18;
        if (!translate_with(ir, code, sizeof(code), info, false, &desc, &out, &dump)) {
            printf("FAIL heap buffer atomic %u: %s\n", c.op, out.error);
            g_failures++;
            continue;
        }
        CHECK(count(dump, "ResourceProperties { i32 4106, i32 261 }") == 1); // RWBuffer<uint>
        CHECK(count(dump, "ResourceProperties { i32 4106, i32 260 }") == 1); // RWBuffer<int>
        CHECK(count(dump, "ResourceProperties { i32 4107, i32 0 }") >= 2);  // heap raw and root UAVs
        CHECK(count(dump, "createHandleFromHeap") == 1 && count(dump, "switch i32") == 1);
        CHECK(count(dump, "getDimensions") == 2 && count(dump, "lshr i32") >= 1);
        CHECK(count(dump, "atomicBinOp") == c.binops + 4);
        CHECK(count(dump, "atomicCompareExchange") == c.exchanges + 3);
        CHECK(!c.update || count(dump, c.update) >= 1);
        CHECK(count(dump, "phi i32") >= 1 && count(dump, "rawBufferStore") == 1 && out.uses_miss_record);

        DxilBytes bytes = {};
        char err[256] = {};
        if (lowering && !dxil_from_ir(lowering, ir, desc.desc, DXIL_HASH_BYPASS, &bytes, err, sizeof(err))) {
            printf("FAIL heap buffer atomic %u: %s\n", c.op, err);
            g_failures++;
        } else if (validator && bytes.size) {
            CHECK(dxil_validate(validator, "heap buffer atomic", bytes));
        }
        bytes.release();

        TranslatedShader hlsl = {};
        CHECK(shader_translate(code, sizeof(code), info, {32, 32}, &hlsl));
        if (compiler && hlsl.hlsl.data) {
            const wchar_t* args[] = {L"-E", L"main", L"-T", L"cs_6_6", L"-O3", L"-HV", L"2021"};
            DxcBuffer source = {hlsl.hlsl.data, hlsl.hlsl.length, DXC_CP_UTF8};
            IDxcResult* result = nullptr;
            HRESULT status = E_FAIL;
            if (SUCCEEDED(compiler->Compile(&source, args, ARRAY_COUNT(args), nullptr, IID_PPV_ARGS(&result))))
                result->GetStatus(&status);
            if (FAILED(status)) {
                IDxcBlobUtf8* errors = nullptr;
                if (result)
                    result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
                printf("FAIL heap buffer atomic %u HLSL: %s\n", c.op, errors ? errors->GetStringPointer() : "DXC failed");
                if (errors)
                    errors->Release();
                g_failures++;
            }
            if (result)
                result->Release();
        }
        hlsl.hlsl.release();
    }
    if (compiler)
        compiler->Release();
    if (validator)
        validator->Release();
    dxil_lowering_destroy(lowering);
}

static void test_write_miss_hoist_and_dedup(IrModule* ir, IrShaderDesc& desc, TranslatedShader& out,
                                            Text& dump) {
    ShaderInfo w32 = memory_info(32);
    ShaderInfo w64 = memory_info(64);
    DxilLowering* lowering = dxil_lowering_create();
    IDxcValidator* validator = nullptr;
    if (DxcCreateInstanceProc create = dxc_entry(L"dxil.dll"))
        create(CLSID_DxcValidator, IID_PPV_ARGS(&validator));
    CHECK(lowering != nullptr);

    auto check_dxil = [&](const char* what) {
        DxilBytes bytes = {};
        char err[256] = {};
        if (lowering && !dxil_from_ir(lowering, ir, desc.desc, DXIL_HASH_BYPASS, &bytes, err, sizeof(err))) {
            printf("FAIL %s: %s\n", what, err);
            g_failures++;
        } else if (validator && bytes.size) {
            CHECK(dxil_validate(validator, what, bytes));
        }
        bytes.release();
    };

    // Every heap buffer write also gets mark_eager's 3 ORs (not deduplicated: each write marks its own
    // dwords), once per element arm and per wave64 half it is emitted in.
    // 1. Multiple untyped heap buffer stores in one block deduplicate repeated (descriptor, active) checks:
    // two stores through s[16:19] + one through s[20:23] emit 2 write-miss checks (6 CAS + 2 ADD).
    static const u32 k_multi_raw_stores[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0xf4080506, 0xfa000020, // s_load_dwordx4 s[20:23], s[12:13], 0x20
        0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xe0701000, 0x80040402, // buffer_store_dword v4, v2, s[16:19], 0 offen
        0xe0701004, 0x80040402, // buffer_store_dword v4, v2, s[16:19], 0 offen offset:4
        0xe0701000, 0x80050402, // buffer_store_dword v4, v2, s[20:23], 0 offen
        END,
    };
    CHECK(translate_with(ir, k_multi_raw_stores, sizeof(k_multi_raw_stores), w32, false, &desc, &out, &dump));
    CHECK(count(dump, "atomicCompareExchange") == 6 && count(dump, "atomicBinOp") == 2 + 3 * 3 &&
          count(dump, "waveIsFirstLane") == 0 && out.uses_miss_record);
    CHECK(count(dump, "i8 15, i32 4") == 2); // one kind/base header per write destination
    check_dxil("write_miss_multi_raw");

    // 2. Typed heap buffer store run inside emit_element_run's 3-way switch hoists write-miss noting out
    // of all three arms and collapses consecutive stores to 1 check (3 CAS + 1 ADD instead of 18 + 6).
    static const u32 k_typed_store_run[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0x7e040200,             // v_mov_b32_e32 v2, v0
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xe01c2000, 0x80040402, // buffer_store_format_xyzw v[4:7], v2, s[16:19], 0 idxen
        0xe01c2000, 0x80040402, // buffer_store_format_xyzw v[4:7], v2, s[16:19], 0 idxen
        END,
    };
    CHECK(translate_with(ir, k_typed_store_run, sizeof(k_typed_store_run), w32, false, &desc, &out, &dump));
    CHECK(count(dump, "switch i32") == 1 && count(dump, "atomicCompareExchange") == 3 &&
          count(dump, "atomicBinOp") == 1 + 2 * 3 * 3 && count(dump, "waveIsFirstLane") == 0 &&
          out.uses_miss_record);
    CHECK(count(dump, "i8 15, i32 4") == 1); // the same base and stride for every format arm
    check_dxil("write_miss_typed_run");

    // One typed store, unlike the two-store run, can share its immediately following
    // bookkeeping tail: all three arms still perform their store but only the executed
    // arm's address/width/EXEC reaches the original three dirty ORs at the join.
    u32 single_typed[ARRAY_COUNT(k_typed_store_run) - 2];
    memcpy(single_typed, k_typed_store_run, sizeof(single_typed) - sizeof(u32));
    single_typed[ARRAY_COUNT(single_typed) - 1] = END;
    CHECK(translate_with(ir, single_typed, sizeof(single_typed), w32, false, &desc, &out, &dump));
    CHECK(count(dump, "switch i32") == 1 && count(dump, "atomicCompareExchange") == 3 &&
          count(dump, "atomicBinOp") == 1 + 3 && out.uses_miss_record);
    check_dxil("single_typed_shared_eager_tail");

    // 3. Wave64 2-half (two lanes per thread) with a typed store through s[16:19] and raw store through
    // s[20:23]: whole-wave hoist + full-EXEC dedup emit 2 checks (6 CAS + 2 ADD instead of 24 + 8).
    static const u32 k_wave64_mixed_stores[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0xf4080506, 0xfa000020, // s_load_dwordx4 s[20:23], s[12:13], 0x20
        0x7e040200,             // v_mov_b32_e32 v2, v0
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xe01c2000, 0x80040402, // buffer_store_format_xyzw v[4:7], v2, s[16:19], 0 idxen
        0xe0701000, 0x80050402, // buffer_store_dword v4, v2, s[20:23], 0 offen
        END,
    };
    CHECK(translate_with(ir, k_wave64_mixed_stores, sizeof(k_wave64_mixed_stores), w64, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "atomicCompareExchange") == 6 && count(dump, "atomicBinOp") == 2 + (3 + 1) * 2 * 3 &&
          count(dump, "waveIsFirstLane") == 0 && out.uses_miss_record);
    check_dxil("write_miss_wave64_mixed");

    // 4. Dead EXEC (all lanes off) skips write-miss recording completely (no miss-record resource used).
    static const u32 k_dead_exec_store[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xbefe0380,             // s_mov_b32 exec_lo, 0
        0xe0701000, 0x80040402, // buffer_store_dword v4, v2, s[16:19], 0 offen
        END,
    };
    CHECK(translate_with(ir, k_dead_exec_store, sizeof(k_dead_exec_store), w32, false, &desc, &out, &dump));
    CHECK(count(dump, "atomicCompareExchange") == 0 && count(dump, "atomicBinOp") == 0 &&
          !out.uses_miss_record);

    // 5. EXEC changes between stores of one descriptor in one block defeat the dedup (the active
    // SSA changes, and ti_emit_one flushes the cache on EXEC writes): three stores, three checks.
    static const u32 k_exec_change_stores[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xe0701000, 0x80040402, // buffer_store_dword v4, v2, s[16:19], 0 offen
        0xbefe0380,             // s_mov_b32 exec_lo, 0
        0xe0701000, 0x80040402, // buffer_store_dword v4, v2, s[16:19], 0 offen
        0xbefe04c1,             // s_mov_b64 exec, -1
        0xe0701000, 0x80040402, // buffer_store_dword v4, v2, s[16:19], 0 offen
        END,
    };
    CHECK(translate_with(ir, k_exec_change_stores, sizeof(k_exec_change_stores), w64, false, &desc, &out,
                         &dump));
    CHECK(count(dump, "atomicCompareExchange") == 9 && count(dump, "atomicBinOp") == 3 + 5 * 3 &&
          count(dump, "waveIsFirstLane") == 0 && out.uses_miss_record);
    check_dxil("write_miss_exec_change");

    // 6. Constant EXEC_LO=0 in wave64: the low half writes nothing, the high half still notes
    // (a const EXEC_LO must not prune the whole wave's note).
    static const u32 k_exec_lo_zero[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0xd7650001, 0x020100c1, // v_mbcnt_lo_u32_b32 v1, -1, 0 (reads exec_lo: a wave64 program)
        0xd7660001, 0x020202c1, // v_mbcnt_hi_u32_b32 v1, -1, v1 (reads exec_hi)
        0x34040282,             // v_lshlrev_b32_e32 v2, 2, v1
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xbefe04c1,             // s_mov_b64 exec, -1 (a 64-bit EXEC operand: proves wave64)
        0xbefe0380,             // s_mov_b32 exec_lo, 0
        0xe0701000, 0x80040402, // buffer_store_dword v4, v2, s[16:19], 0 offen
        END,
    };
    CHECK(translate_with(ir, k_exec_lo_zero, sizeof(k_exec_lo_zero), w64, false, &desc, &out, &dump));
    CHECK(count(dump, "atomicCompareExchange") == 3 && count(dump, "atomicBinOp") == 1 + 3 &&
          out.uses_miss_record);
    check_dxil("write_miss_exec_lo_zero");

    // Native-only variant of k_exec_lo_zero with a second store through the same descriptor (case 7
    // below): exact 2-lane mode keeps split per-half checks for such a pair, native dedup shares one.
    static const u32 k_exec_lo_zero_two_stores[] = {
        0xbe8c0302,             // s_mov_b32 s12, s2
        0xbe8d0380,             // s_mov_b32 s13, 0
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
        0xd7650001, 0x020100c1, // v_mbcnt_lo_u32_b32 v1, -1, 0 (reads exec_lo: a wave64 program)
        0xd7660001, 0x020202c1, // v_mbcnt_hi_u32_b32 v1, -1, v1 (reads exec_hi)
        0x34040282,             // v_lshlrev_b32_e32 v2, 2, v1
        0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
        0xbefe04c1,             // s_mov_b64 exec, -1 (a 64-bit EXEC operand: proves wave64)
        0xbefe0380,             // s_mov_b32 exec_lo, 0
        0xe0701000, 0x80040402, // buffer_store_dword v4, v2, s[16:19], 0 offen
        0xe0701004, 0x80040402, // buffer_store_dword v4, v2, s[16:19], 0 offen offset:4
        END,
    };

    // 7. Native wave64 ({32, 64}) with constant EXEC_LO=0 elects via WavePrefixBitCount rather than
    // splitting a two-half ballot (which aliases lane 0/32 and triggers an RDNA 4 SCC miscompile).
    // The two stores share one check (3 CAS + 1 ADD, not 6 + 2): native dedup keys on the EXEC
    // values, so the first store's EXEC guard (which rebuilds the active predicate in a new block)
    // cannot defeat it. Prefix counts are not asserted (the mbcnt instructions may add their own);
    // placement behind the wave-any branch is checked structurally below.
    ShaderTarget w64_target = {32, 64};
    CHECK(translate_with(ir, k_exec_lo_zero_two_stores, sizeof(k_exec_lo_zero_two_stores), w64, false,
                         &desc, &out, &dump, false, w64_target));
    CHECK(count(dump, "atomicCompareExchange") == 3 && count(dump, "atomicBinOp") == 1 + 2 * 3 &&
          count(dump, "waveIsFirstLane") == 0 && out.uses_miss_record);
    // The prefix election sits behind the wave-any branch (the cold hit block), not on the entry
    // path every read-write store pays for.
    CHECK(dxop_behind_branch(ir, DXOP_WaveAnyTrue, DXOP_WavePrefixBitCount));
    check_dxil("write_miss_exec_lo_zero_native_w64");

    if (validator)
        validator->Release();
    dxil_lowering_destroy(lowering);
}

// A pixel shader exporting an integer's bits as one 32-bit value (EXPORT_32_R): to a float target the output
// is a float holding those bits, to an unsigned integer target (the pipeline's target formats, see
// ShaderInfo::ps_integer_targets) a U32 output storing them unchanged.
static const u32 k_export_32_r[] = {
    0x7e040285,             // v_mov_b32_e32 v2, 5
    0xf8001801, 0x00000002, // exp mrt0, v2, off, off, off done vm
    END,
};

static void test_lane_analysis(IrModule* ir, IrShaderDesc* desc, TranslatedShader* out, Text* dump) {
    ShaderInfo w32 = wave64_info();
    w32.threads[0] = 32;
    w32.wave_size = 32;

    // The first-lane read with empty EXEC observes the old v4, not the
    // skipped write. The scalar result is broadcast once EXEC is restored.
    static const u32 empty_first[] = {
        0x7e080281, // v_mov_b32 v4, 1
        0xbefe0380, // s_mov_b32 exec_lo, 0
        0x7e080282, // v_mov_b32 v4, 2
        0x7e140504, // v_readfirstlane_b32 s10, v4
        0xbefe03c1, // s_mov_b32 exec_lo, -1
        0x7e08020a, // v_mov_b32 v4, s10
        0x34040082, STORE_V4, END,
    };
    CHECK(translate_with(ir, empty_first, sizeof(empty_first), w32, false, desc, out, dump));
    CHECK(count(*dump, "i32 undef, i32 1, i32 undef") == 1);

    // 1. s_wqm_b32 exec_lo, exec_lo on a whole-wave compute shader preserves ALL_VERSION (no EXEC select).
    static const u32 k_wqm_all[] = {
        0xbefe097e, // s_wqm_b32 exec_lo, exec_lo
        0x4a080081, // v_add_nc_u32 v4, 1, v0
        STORE_V4,
        END,
    };
    CHECK(translate_with(ir, k_wqm_all, sizeof(k_wqm_all), w32, true, desc, out, dump));
    CHECK(strstr(dump->data, "select") == nullptr);

    // 2. 32-bit full-overwrite ops with "mix"/"16" in name (v_fma_mix_f32, v_cvt_f32_f16) are WRITE_REPLACE:
    // the pre-branch value (0x12345) dies completely instead of staying live through a WRITE_KEEP read.
    static const u32 k_mix_cvt[] = {
        0x7e0802ff, 0x00012345, // v_mov_b32 v4, 0x12345
        0xbe8a037e,             // s_mov_b32 s10, exec_lo
        0x7da80090,             // v_cmpx_gt_u32 16, v0
        0xcc200004, 0x02020100, // v_fma_mix_f32 v4, v0, v0, 0
        0x7e081704,             // v_cvt_f32_f16 v4, v4
        STORE_V4,
        0xbefe030a, // s_mov_b32 exec_lo, s10
        END,
    };
    CHECK(translate_with(ir, k_mix_cvt, sizeof(k_mix_cvt), w32, true, desc, out, dump));
    CHECK(strstr(dump->data, "0x12345") == nullptr && strstr(dump->data, "74565") == nullptr);
    CHECK(strstr(dump->data, "select") == nullptr);

    // 3. Nested scalar loop inside an EXEC-narrowing outer loop: RPO + natural-loop reset keeps the outer
    // loop's JOIN version intact across the inner loop so s_mov exec_lo, s12 restores JOIN cleanly and v4's
    // pre-loop value (0x12345) dies (no loop-carried PHI / EXEC select on v4).
    static const u32 k_nested_loop[] = {
        0x7e0802ff, 0x00012345, // v_mov_b32 v4, 0x12345
        0xbe8203c1,             // s_mov_b32 s2, -1
        0xbe830380,             // s_mov_b32 s3, 0
        0x34040082,             // v_lshlrev_b32 v2, 2, v0
        0xbe8a037e,             // s_mov_b32 s10, exec_lo
        0xbe8b037e,             // s_mov_b32 s11, exec_lo
        0xbe8e0380,             // s_mov_b32 s14, 0
        0xbf820001,             // s_branch +1 (loop header)
        0x877e0b01,             // s_and_b32 exec_lo, s1, s11 (backedge)
        0x4a080081,             // v_add_nc_u32 v4, 1, v0
        0xbe8c037e,             // s_mov_b32 s12, exec_lo
        0x7da80090,             // v_cmpx_gt_u32 16, v0
        0xbf880004,             // s_cbranch_execz +4 (skip inner loop)
        0xbe8d0380,             // s_mov_b32 s13, 0
        0x810d810d,             // s_add_i32 s13, s13, 1
        0xbf0a840d,             // s_cmp_lt_u32 s13, 4
        0xbf85fffd,             // s_cbranch_scc1 -3
        0xbefe030c,             // s_mov_b32 exec_lo, s12
        STORE_V4,
        0x810e810e, // s_add_i32 s14, s14, 1
        0x7d8c000e, // v_cmp_ge_u32 vcc_lo, s14, v0
        0xbe813c6a, // s_and_saveexec_b32 s1, vcc_lo
        0x8a0b7e0b, // s_andn2_b32 s11, s11, exec_lo
        0xbf85ffef, // s_cbranch_scc1 -17 (to backedge)
        0xbefe030a, // s_mov_b32 exec_lo, s10
        END,
    };
    CHECK(translate_with(ir, k_nested_loop, sizeof(k_nested_loop), w32, true, desc, out, dump));
    CHECK(strstr(dump->data, "0x12345") == nullptr && strstr(dump->data, "74565") == nullptr);

    // 4. Deep (>16) chained v_cmpx narrowings must not evict the outer saved EXEC version (CHAIN_MAX >= 64).
    u32 deep[32];
    u32 n = 0;
    deep[n++] = 0xbe8a037e; // s_mov_b32 s10, exec_lo
    for (u32 k = 0; k < 20; k++)
        deep[n++] = 0x7dac0080u + k; // v_cmpx_ne_u32 k, v0
    deep[n++] = 0xbefe030a;          // s_mov_b32 exec_lo, s10
    deep[n++] = 0x4a080081;          // v_add_nc_u32 v4, 1, v0
    deep[n++] = 0xe0701000;          // buffer_store_dword v4, v2, s[0:3], 0 offen
    deep[n++] = 0x80000402;
    deep[n++] = END;
    CHECK(translate_with(ir, deep, n * sizeof(u32), w32, true, desc, out, dump));
    CHECK(strstr(dump->data, "select") == nullptr);
}

static void test_integer_targets(IrModule* ir, IrShaderDesc& desc, TranslatedShader& out, Text& dump) {
    ShaderInfo pixel = {};
    pixel.stage = SHADER_PIXEL;
    pixel.wave_size = 64;
    pixel.ps_color_format = 1; // EXPORT_32_R to target 0
    pixel.resource_heap_sgpr = pixel.sampler_heap_sgpr = NO_HEAP_SGPR;
    CHECK(translate_with(ir, k_export_32_r, sizeof(k_export_32_r), pixel, false, &desc, &out, &dump));
    CHECK(desc.desc.outputs.count >= 1 && desc.desc.outputs.elements[0].component_type == DXIL_COMP_F32);
    CHECK(count(dump, "storeOutput.f32(i32 5, i32 0, i32 0, i8 0, float %") == 1);
    pixel.ps_integer_targets = 1; // target 0 unsigned
    CHECK(translate_with(ir, k_export_32_r, sizeof(k_export_32_r), pixel, false, &desc, &out, &dump));
    CHECK(desc.desc.outputs.count >= 1 && desc.desc.outputs.elements[0].component_type == DXIL_COMP_U32);
    // Its bits as they are: no conversion by value.
    CHECK(count(dump, "storeOutput.i32(i32 5, i32 0, i32 0, i8 0, i32 %") == 1 && count(dump, "fpto") == 0);
    // The components the export leaves out read (0, 0, 0, 1) as integers.
    CHECK(count(dump, "storeOutput.i32(i32 5, i32 0, i32 0, i8 3, i32 1)") == 1);
    // The HLSL front end declares and writes it the same way.
    TranslatedShader hlsl = {};
    CHECK(shader_translate(k_export_32_r, sizeof(k_export_32_r), pixel, {32, 32}, &hlsl));
    CHECK(hlsl.hlsl.data && strstr(hlsl.hlsl.data, "uint4 t0 : SV_Target0;") &&
          strstr(hlsl.hlsl.data, "output.t0 = uint4("));
}

// Compute programs are built flat (see emit_flat) where their branches would cost the driver more than the
// limit, and keep them otherwise; programs of other stages never are. A scalar branch over a vector write:
static const u32 k_scalar_skip[] = {
    0xbf068000,             // s_cmp_eq_u32 s0, 0
    0xbf850002,             // s_cbranch_scc1 (over the add)
    ADD_V4_V0,              // v_add_nc_u32_e32 v4, 0x3e8, v0
    0x4a0808ff, 0x00000007, // v_add_nc_u32_e32 v4, 7, v4
    STORE_V4,   END,
};

static bool translate_flat(IrModule* ir, const u32* code, u32 size, const ShaderInfo& info, IrFlatChoice flat,
                           u64 limit, IrShaderDesc* desc, TranslatedShader* out, Text* dump) {
    IrTranslateOptions options = {};
    options.flat = flat;
    options.branchy_max_cost = limit;
    if (!shader_translate_ir(code, size, info, {32, 32}, ir, desc, out, &options))
        return false;
    char error[256];
    if (!ir_verify(ir, error, sizeof(error))) {
        printf("FAIL flat choice: ir_verify: %s\n", error);
        g_failures++;
    }
    dump->clear();
    ir_dump(ir, dump);
    return true;
}

static bool same_text(const Text& a, const Text& b) {
    return a.length == b.length && (!a.length || memcmp(a.data, b.data, a.length) == 0);
}

static void test_flat_choice(IrModule* ir, IrShaderDesc* desc, TranslatedShader* out) {
    // RDNA VOP3 CMPX encodes zero in the ignored destination field. It narrows
    // EXEC, not s0:s1: the following root UAV access still needs its descriptor.
    static const u32 cmpx[] = {0xd4d40000, 0x00020090};
    RdnaInst cmp{};
    CHECK(rdna_decode(cmpx, ARRAY_COUNT(cmpx), 0, &cmp));
    CHECK(cmp.op == OP_V_CMPX_GT_U32 && cmp.dst[0].kind == OPND_SPECIAL && cmp.dst[0].reg == SRC_EXEC_LO);
    ShaderInfo info = wave64_info();
    Text branchy = {}, flat = {}, chosen = {};
    CHECK(translate_flat(ir, k_scalar_skip, sizeof(k_scalar_skip), info, IR_FLAT_NEVER, 0, desc, out,
                         &branchy));
    CHECK(
        translate_flat(ir, k_scalar_skip, sizeof(k_scalar_skip), info, IR_FLAT_ALWAYS, 0, desc, out, &flat));
    // The branchy build jumps over the add and merges its values; the flat one runs the add in line,
    // its values selected on whether control reached it.
    CHECK(count(branchy, "phi i32") >= 1 && count(branchy, "select") == 0);
    CHECK(count(flat, "phi i32") == 0 && count(flat, "select") >= 1);
    // Far under the limit: the branches stay.
    CHECK(translate_flat(ir, k_scalar_skip, sizeof(k_scalar_skip), info, IR_FLAT_BY_COST, 0, desc, out,
                         &chosen));
    CHECK(same_text(chosen, branchy));
    // Over a limit of one: built again, flat.
    CHECK(translate_flat(ir, k_scalar_skip, sizeof(k_scalar_skip), info, IR_FLAT_BY_COST, 1, desc, out,
                         &chosen));
    CHECK(same_text(chosen, flat));
    // Mutually exclusive indexed reads through the same heap slot: one set of
    // typed/raw alternatives. A dependent read in the join needs another set.
    static const u32 table_walk[] = {
        0xbe8c0302, 0xbe8d0380, // s[12:13] = table base
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0
        0xbf068000, 0xbf850004, // s_cmp_eq_u32 s0, 0; s_cbranch_scc1 right
        0x7e100281,             // v8 = 1
        0xe0002000, 0x80040808, // v8 = table[v8]
        0xbf820003,             // s_branch join
        0x7e100282,             // right: v8 = 2
        0xe0002000, 0x80040808, // v8 = table[v8]
        0xe0002000, 0x80040408, // join: v4 = table[v8]
        0x34040082, STORE_V4, END,
    };
    CHECK(translate_flat(ir, table_walk, sizeof(table_walk), memory_info(32), IR_FLAT_ALWAYS, 0, desc, out,
                         &chosen));
    CHECK(count(chosen, "bufferLoad.f32") == 2 && count(chosen, "bufferLoad.i32") == 2);
    // Inactive arms need compatible float, uint and raw null UAVs, not the
    // directory's null raw SRV.
    CHECK(count(chosen, "i32 0xF3241") && count(chosen, "i32 0xF3242") && count(chosen, "i32 0xF3243"));
    // The branch can also pick different bounded heap slots. Select the slot
    // and index together: the second load uses a different format, null view
    // and raw bias if its descriptor says so. The join is still dependent.
    static const u32 two_slots[] = {
        0xbe8c0302, 0xbe8d0380,
        0xf4080406, 0xfa000000, // s[16:19] = descriptor at table offset 0
        0xf4080506, 0xfa000020, // s[20:23] = descriptor at table offset 32
        0xbf068000, 0xbf850004,
        0x7e100281, 0xe0002000, 0x80040808, 0xbf820003, // left: slot A, index 1
        0x7e100282, 0xe0002000, 0x80050808,             // right: slot B, index 2
        0xe0002000, 0x80040408,                        // dependent join: slot A, index v8
        0x34040082, STORE_V4, END,
    };
    CHECK(translate_flat(ir, two_slots, sizeof(two_slots), memory_info(32), IR_FLAT_ALWAYS, 0, desc, out,
                         &chosen));
    CHECK(count(chosen, "bufferLoad.f32") == 2 && count(chosen, "bufferLoad.i32") == 2);
    CHECK(count(chosen, "i32 0xF3241") && count(chosen, "i32 0xF3242") && count(chosen, "i32 0xF3243"));
    // A real branchy-to-flat retry must retain the exact descriptor tags,
    // then rebuild its own lane annotations and joins. Force the cost limit
    // with an actual mixed-slot formatted-load graph, not just a scalar skip.
    Text retry_flat = {};
    CHECK(translate_flat(ir, two_slots, sizeof(two_slots), memory_info(32), IR_FLAT_BY_COST, 1, desc, out,
                         &retry_flat));
    CHECK(same_text(chosen, retry_flat));
    retry_flat.release();
    // A real memory guard in each mutually exclusive sibling's tail opens
    // separate IR blocks. The selected typed load must be numbered before
    // either tail, or both sibling loads use the *real* view under the union
    // PC predicate, even though only one guest path ran.
    static const u32 table_walk_guarded_tail[] = {
        0xbe8c0302, 0xbe8d0380, // s[12:13] = table base
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0
        0x34040082,             // v_lshlrev_b32 v2, 2, v0
        0x7e120280,             // v9 = 0
        0xbf068000, 0xbf850008, // s_cmp_eq_u32 s0, 0; s_cbranch_scc1 right
        0x7e100281,             // v8 = 1
        0xe0002000, 0x80040808, // v8 = table[v8]
        0xbefe0381,             // exec_lo = 1
        0xe0301000, 0x80000902, // buffer_load_dword v9, v2, s[0:3], 0 offen
        0xbefe03c1,             // exec_lo = -1
        0xbf820007,             // s_branch join
        0x7e100282,             // right: v8 = 2
        0xe0002000, 0x80040808, // v8 = table[v8]
        0xbefe0382,             // exec_lo = 2
        0xe0301000, 0x80000902, // buffer_load_dword v9, v2, s[0:3], 0 offen
        0xbefe03c1,             // exec_lo = -1
        0x4a081308,             // join: v_add_nc_u32 v4, v8, v9
        STORE_V4, END,
    };
    CHECK(translate_flat(ir, table_walk_guarded_tail, sizeof(table_walk_guarded_tail), memory_info(32),
                         IR_FLAT_ALWAYS, 0, desc, out, &chosen));
    CHECK(count(chosen, "bufferLoad.f32") == 1 && count(chosen, "bufferLoad.i32") == 1);
    CHECK(count(chosen, "rawBufferLoad.i32") == 4); // shadow, float3 view and both guarded root loads
    CHECK(count(chosen, "br i1") >= 2); // the tail guards are retained
    // Distinct bounded slots also share the guarded-tail lookup phase.
    static const u32 two_slots_guarded_tail[] = {
        0xbe8c0302, 0xbe8d0380, // s[12:13] = table base
        0xf4080406, 0xfa000000, // s_load_dwordx4 s[16:19], s[12:13], 0
        0xf4080506, 0xfa000020, // s[20:23] = descriptor at table offset 32
        0x34040082,             // v_lshlrev_b32 v2, 2, v0
        0x7e120280,             // v9 = 0
        0xbf068000, 0xbf850008, // s_cmp_eq_u32 s0, 0; s_cbranch_scc1 right
        0x7e100281,             // v8 = 1
        0xe0002000, 0x80040808, // v8 = table[v8]
        0xbefe0381,             // exec_lo = 1
        0xe0301000, 0x80000902, // buffer_load_dword v9, v2, s[0:3], 0 offen
        0xbefe03c1,             // exec_lo = -1
        0xbf820007,             // s_branch join
        0x7e100282,             // right: v8 = 2
        0xe0002000, 0x80050808, // v8 = other table[v8]
        0xbefe0382,             // exec_lo = 2
        0xe0301000, 0x80000902, // buffer_load_dword v9, v2, s[0:3], 0 offen
        0xbefe03c1,             // exec_lo = -1
        0x4a081308,             // join: v_add_nc_u32 v4, v8, v9
        STORE_V4, END,
    };
    CHECK(translate_flat(ir, two_slots_guarded_tail, sizeof(two_slots_guarded_tail), memory_info(32),
                         IR_FLAT_ALWAYS, 0, desc, out, &chosen));
    CHECK(count(chosen, "bufferLoad.f32") == 1 && count(chosen, "bufferLoad.i32") == 1);
    CHECK(count(chosen, "rawBufferLoad.i32") == 4); // shadow, float3 view and both guarded root loads
    CHECK(count(chosen, "br i1") >= 2); // the tail guards are retained
    // A program the flat order can't take keeps its branches whatever they cost: here waves of a group
    // that wait for each other at a barrier, which leave capped loops by a way the flat order doesn't have.
    static const u32 k_barrier_skip[] = {
        0xbf068000, // s_cmp_eq_u32 s0, 0
        0xbf850002, // s_cbranch_scc1 (over the add)
        ADD_V4_V0,  // v_add_nc_u32_e32 v4, 0x3e8, v0
        0xbf8a0000, // s_barrier
        STORE_V4,   END,
    };
    ShaderInfo group = info;
    group.threads[0] = 256;
    Text group_branchy = {};
    CHECK(translate_flat(ir, k_barrier_skip, sizeof(k_barrier_skip), group, IR_FLAT_NEVER, 0, desc, out,
                         &group_branchy));
    CHECK(translate_flat(ir, k_barrier_skip, sizeof(k_barrier_skip), group, IR_FLAT_BY_COST, 1, desc, out,
                         &chosen));
    CHECK(same_text(chosen, group_branchy));
    CHECK(translate_flat(ir, k_barrier_skip, sizeof(k_barrier_skip), group, IR_FLAT_ALWAYS, 0, desc, out,
                         &chosen));
    CHECK(same_text(chosen, group_branchy));
    group_branchy.release();
    branchy.release();
    flat.release();
    chosen.release();
}

// Strict legacy multiply: inspect def-use edges, not just opcode counts. Accepts either
// `or(fcmp oeq a, +0, fcmp oeq b, +0)` or its single-compare compacted form
// `fcmp oeq FMin(FAbs(a), FAbs(b)), +0` (never unordered `fcmp ueq`) selecting literal +0 over `fmul(a, b)`.
static bool has_exact_zero_wins_mul(const IrModule* m) {
    auto def = [&](IrVal v, IrInstView* out) {
        if (v == IR_NONE)
            return false;
        for (u32 b = 0; b < ir_block_count(m); ++b) {
            for (u32 i = 0; i < ir_inst_count(m, b); ++i) {
                IrInstView x = ir_inst(m, b, i);
                if (x.value == v) {
                    *out = x;
                    return true;
                }
            }
        }
        return false;
    };
    auto positive_zero = [&](IrVal x) {
        u64 bits = ~u64(0);
        return ir_type(m, x) == IR_F32 && ir_const_value(m, x, &bits) && bits == 0;
    };
    auto match_pair = [](IrVal x0, IrVal x1, const IrInstView& mul) {
        return x0 != IR_NONE && x1 != IR_NONE &&
               ((x0 == mul.args[0] && x1 == mul.args[1]) || (x0 == mul.args[1] && x1 == mul.args[0]));
    };
    for (u32 b = 0; b < ir_block_count(m); ++b) {
        for (u32 i = 0; i < ir_inst_count(m, b); ++i) {
            IrInstView s = ir_inst(m, b, i), pred{}, mul{}, c[2]{};
            if (s.opcode != IR_OP_SELECT || s.type != IR_F32 || s.arg_count != 3 ||
                !positive_zero(s.args[1]) || !def(s.args[0], &pred) || !def(s.args[2], &mul) ||
                mul.opcode != IR_OP_BINOP || mul.sub != IR_FMUL || mul.arg_count != 2)
                continue;
            if (pred.opcode == IR_OP_BINOP && pred.sub == IR_OR && pred.type == IR_I1 &&
                pred.arg_count == 2) {
                IrVal inputs[2] = {};
                for (u32 n = 0; n < 2; ++n) {
                    if (!def(pred.args[n], &c[n]) || c[n].opcode != IR_OP_FCMP ||
                        c[n].sub != IR_FCMP_OEQ || c[n].arg_count != 2)
                        break;
                    if (positive_zero(c[n].args[1]))
                        inputs[n] = c[n].args[0];
                    else if (positive_zero(c[n].args[0]))
                        inputs[n] = c[n].args[1];
                }
                if (match_pair(inputs[0], inputs[1], mul))
                    return true;
            } else if (pred.opcode == IR_OP_FCMP && pred.sub == IR_FCMP_OEQ && pred.arg_count == 2) {
                IrVal lhs = positive_zero(pred.args[1])   ? pred.args[0]
                            : positive_zero(pred.args[0]) ? pred.args[1]
                                                          : IR_NONE;
                IrInstView fmin{}, a0{}, a1{};
                if (lhs != IR_NONE && def(lhs, &fmin) && fmin.opcode == IR_OP_DXOP &&
                    fmin.aux == DXOP_FMin && fmin.arg_count == 3 && def(fmin.args[1], &a0) &&
                    def(fmin.args[2], &a1) && a0.opcode == IR_OP_DXOP && a0.aux == DXOP_FAbs &&
                    a1.opcode == IR_OP_DXOP && a1.aux == DXOP_FAbs && a0.arg_count == 2 &&
                    a1.arg_count == 2 && match_pair(a0.args[1], a1.args[1], mul))
                    return true;
            }
        }
    }
    return false;
}

void test_shader_translate_ir() {
    test_exact_unorm();
    rdna_init();
    IrModule* ir = ir_create();
    IrShaderDesc desc;
    TranslatedShader out = {};
    Text dump = {};

    test_integer_targets(ir, desc, out, dump);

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
    const u32 with_ds_nop[] = {0xd8500000, 0x04030201, ADD_V4_V0, STORE_V4, END};
    RdnaInst nop = {};
    CHECK(rdna_decode(with_ds_nop, ARRAY_COUNT(with_ds_nop), 0, &nop));
    CHECK(nop.op == OP_DS_NOP && nop.dwords == 2 && nop.num_src == 0 && nop.dst[0].kind == OPND_NONE);
    CHECK(translate(ir, with_ds_nop, sizeof(with_ds_nop), false, &desc, &out, &dump));
    CHECK(count(dump, "rawBufferStore") == 2 && count(dump, "@lds") == 0);
    test_gfx7(ir, desc, out, dump);
    test_offset_in_quads(ir, desc, out, dump);
    test_memory(ir, desc, out, dump);
    test_heap_buffer_atomics(ir, desc, out, dump);
    test_write_miss_hoist_and_dedup(ir, desc, out, dump);
    test_flat_choice(ir, &desc, &out);
    test_cross_lane(ir, &desc, &out, &dump);
    test_endless_paths(ir, &desc, &out, &dump);
    test_loop_caps(ir, &desc, &out, &dump);
    test_pack_f16(ir, &desc, &out, &dump);
    test_native_wave64(ir, &desc, &out, &dump);
    test_lane_analysis(ir, &desc, &out, &dump);
    const u32 relative[] = {0x7e088705, STORE_V4, END}; // v_movrels_b32 v4, v5
    CHECK(!translate(ir, relative, sizeof(relative), true, &desc, &out, &dump));
    CHECK(strstr(out.error, "VGPR allocation is unknown or unsupported") != nullptr);
    TranslatedShader hlsl = {};
    CHECK(!shader_translate(relative, sizeof(relative), wave64_info(), {32, 32}, &hlsl));
    CHECK(strstr(hlsl.error, "VGPR allocation is unknown or unsupported") != nullptr);
    hlsl.hlsl.release();

    CHECK(translate(ir, k_mul_zero, sizeof(k_mul_zero), true, &desc, &out, &dump));
    CHECK(strstr(dump.data, "fmul") != nullptr);
    CHECK(translate_with(ir, k_mul_zero, sizeof(k_mul_zero), wave64_info(), true, &desc, &out, &dump, true));
    CHECK(strstr(dump.data, "fmul") != nullptr);

    // Bit-exact float ALU simplifications, tested in wave32 (single wave, no 2x32 split):
    ShaderInfo w32 = wave64_info();
    w32.wave_size = 32;
    w32.threads[0] = 32;
    // 1. v_mul_legacy_f32 v4, v0, v0 (square): bit-exact fmul with zero select/fcmp.
    static const u32 k_mul_legacy_sq[] = {
        0x0e080100, // v_mul_legacy_f32_e32 v4, v0, v0
        STORE_V4,
        END,
    };
    CHECK(translate_with(ir, k_mul_legacy_sq, sizeof(k_mul_legacy_sq), w32, true, &desc, &out, &dump));
    CHECK(count(dump, "fmul") == 1 && count(dump, "select") == 0 && count(dump, "fcmp") == 0);

    // 2. v_mul_legacy_f32 v4, 2.0, v0 (|k| >= 1.0f): bit-exact fadd(fmul(2.0, v0), +0.0) with zero
    // fcmp/select; while 0.5 (|k| < 1.0f) keeps single fcmp + select to preserve subnormal -0.0 underflow.
    static const u32 k_mul_legacy_const[] = {
        0x0e0800f4, // v_mul_legacy_f32_e32 v4, 2.0, v0
        STORE_V4,
        END,
    };
    CHECK(translate_with(ir, k_mul_legacy_const, sizeof(k_mul_legacy_const), w32, true, &desc, &out, &dump));
    CHECK(count(dump, "fmul") == 1 && count(dump, "fadd") == 1 && count(dump, "fcmp") == 0 &&
          count(dump, "select") == 0);

    static const u32 k_mul_legacy_half[] = {
        0x0e0800f0, // v_mul_legacy_f32_e32 v4, 0.5, v0
        STORE_V4,
        END,
    };
    CHECK(translate_with(ir, k_mul_legacy_half, sizeof(k_mul_legacy_half), w32, true, &desc, &out, &dump));
    CHECK(count(dump, "fmul") == 1 && count(dump, "fcmp") == 1 && count(dump, "select") == 1);

    // Verify exact_unorm (w=2..16) and exact_snorm (w=2..17) split-constant fmad math is bit-exact across
    // all 8-bit codes and all boundary codes for every bit width.
    for (u32 w = 2; w <= 16; w++) {
        u32 d = (1u << w) - 1u;
        double recip = 1.0 / (double)d;
        f32 rf = (f32)recip;
        u32 bits;
        memcpy(&bits, &rf, 4);
        bits &= 0xFFFE0000u;
        f32 hi;
        memcpy(&hi, &bits, 4);
        f32 lo = (f32)(recip - (double)hi);
        u32 step = w <= 8 ? 1u : (d / 64u);
        for (u32 c = 0; c <= d; c += step) {
            f32 cf = (f32)c;
            f32 got = (cf * hi) + (cf * lo);
            f32 ref = (f32)((double)c / (double)d);
            u32 gb, rb;
            memcpy(&gb, &got, 4);
            memcpy(&rb, &ref, 4);
            CHECK(gb == rb);
        }
        f32 max_got = ((f32)d * hi) + ((f32)d * lo);
        CHECK(max_got == 1.0f);
    }

    // 3. v_mad_legacy_f32 v4, v0, 2.0, 1.0: c=1.0 is never -0.0, so fadd(fmul(v0, 2.0), 1.0) is bit-exact!
    static const u32 k_mad_legacy_const[] = {
        0xd5400004,
        0x03c9e900, // v_mad_legacy_f32 v4, v0(0x100), 2.0(0xf4), 1.0(0xf2)
        STORE_V4,
        END,
    };
    CHECK(translate_with(ir, k_mad_legacy_const, sizeof(k_mad_legacy_const), w32, true, &desc, &out, &dump));
    CHECK(count(dump, "fmul") == 1 && count(dump, "fadd") == 1 && count(dump, "select") == 0 &&
          count(dump, "fcmp") == 0);

    // 4. v_min_f32 v4, 1.0, v0: non-zero constant skips the 6-op -0/+0 sign guard.
    static const u32 k_min_const[] = {
        0x1e0800f2, // v_min_f32_e32 v4, 1.0, v0
        STORE_V4,
        END,
    };
    CHECK(translate_with(ir, k_min_const, sizeof(k_min_const), w32, true, &desc, &out, &dump));
    CHECK(count(dump, "select") == 0);

    // 5. v_med3_f32 v4, v0, 0.0, 1.0: collapses to FMin(1.0, FMax(v0, 0.0)) with zero is_nan/select.
    static const u32 k_med3_clamp[] = {
        0xd5570004,
        0x03c90100, // v_med3_f32 v4, v0(0x100), 0(0x80), 1.0(0xf2)
        STORE_V4,
        END,
    };
    CHECK(translate_with(ir, k_med3_clamp, sizeof(k_med3_clamp), w32, true, &desc, &out, &dump));
    CHECK(count(dump, "select") == 0 && count(dump, "icmp") == 0);

    // 6. Two unknown VGPRs: either signed zero forces +0, even against NaN.
    ShaderInfo w32_2 = w32;
    w32_2.threads[0] = 16;
    w32_2.threads[1] = 2;
    w32_2.thread_id_count = 2;
    static const u32 k_mul_legacy_two[] = {
        0x0e080300, // v_mul_legacy_f32_e32 v4, v0, v1
        STORE_V4,
        END,
    };
    CHECK(translate_with(ir, k_mul_legacy_two, sizeof(k_mul_legacy_two), w32_2, true, &desc, &out, &dump));
    CHECK(count(dump, "fmul") == 1 && count(dump, "fcmp oeq") == 1 && count(dump, "select") == 1 &&
          count(dump, "or i1") == 0 && has_exact_zero_wins_mul(ir));

    // 7. uitofp(v0) * 0.5 retains NEVER_INF | NONNEG, so multiplying by uitofp(v1) collapses to plain fmul.
    static const u32 k_mul_legacy_scaled_u32[] = {
        0x7e040d00, // v_cvt_f32_u32_e32 v2, v0
        0x7e060d01, // v_cvt_f32_u32_e32 v3, v1
        0x0e0404f0, // v_mul_legacy_f32_e32 v2, 0.5, v2
        0x0e080702, // v_mul_legacy_f32_e32 v4, v2, v3
        STORE_V4,   END,
    };
    CHECK(translate_with(ir, k_mul_legacy_scaled_u32, sizeof(k_mul_legacy_scaled_u32), w32_2, true, &desc,
                         &out, &dump));
    CHECK(count(dump, "fmul") == 2 && count(dump, "fcmp") == 0 && count(dump, "select") == 0);

    // 8. Native SM 6.2 FP16 ALU emits native half ops without widening to f32 or software RNE rounding;
    // without native_16bit, it falls back to f32 + software RNE.
    {
        static const u32 k_add_f16[] = {
            0x64080300, // v_add_f16_e32 v4, v0, v1
            STORE_V4,
            END,
        };
        IrTranslateOptions opts = {};
        char err[256];
        for (int n = 0; n < 2; n++) {
            bool native16 = n == 0;
            ShaderTarget target = {32, 32, false, native16};
            CHECK(shader_translate_ir(k_add_f16, sizeof(k_add_f16), w32, target, ir, &desc, &out, &opts));
            CHECK(ir_verify(ir, err, sizeof(err)));
            dump.clear();
            ir_dump(ir, &dump);
            // The fallback rounds with a second addition.
            CHECK(count(dump, "fadd half") == (native16 ? 1 : 0) &&
                  count(dump, "fadd float") == (native16 ? 0 : 2));
        }
    }

    // Explicit RNE conversion: both sides of midpoint ties with even/odd low bits, the
    // subnormal/normal boundary, overflow, signed zero, and signed NaN payload preservation.
    {
        static constexpr u32 cases[][2] = {
            {0x00000000, 0x0000}, {0x80000000, 0x8000}, {0x807fffff, 0x8000},
            {0x32ffffff, 0x0000}, {0x33000000, 0x0000}, {0x33000001, 0x0001},
            {0x33bfffff, 0x0001}, {0x33c00000, 0x0002}, {0x387fdfff, 0x03ff},
            {0x387fe000, 0x0400}, {0x38800000, 0x0400}, {0x3f800fff, 0x3c00},
            {0x3f801000, 0x3c00}, {0x3f801001, 0x3c01}, {0x3f803000, 0x3c02},
            {0x477fefff, 0x7bff}, {0x477ff000, 0x7c00}, {0xff800000, 0xfc00},
            {0x7f800001, 0x7e00}, {0xffa12000, 0xff09}, {0x7fffffff, 0x7fff},
        };
        for (const auto& c : cases) {
            u32 guest[] = {
                0x7e0802ff, 0xa5a50000, // v_mov_b32 v4, literal: high half must survive
                0x7e0814ff, c[0],       // v_cvt_f16_f32 v4, literal
                STORE_V4, END,
            };
            CHECK(translate_with(ir, guest, sizeof(guest), w32, true, &desc, &out, &dump));
            bool stored = false;
            for (u32 b = 0; b < ir_block_count(ir); ++b) {
                for (u32 j = 0; j < ir_inst_count(ir, b); ++j) {
                    const IrInstView op = ir_inst(ir, b, j);
                    u64 bits;
                    if (op.opcode == IR_OP_STORE && ir_const_value(ir, op.args[1], &bits))
                        stored |= bits == (0xa5a50000u | c[1]);
                }
            }
            CHECK(stored);
        }
    }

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

    // Pixel entry-time WQM fold: every launched host quad has at least one non-helper lane at entry, so
    // s_wqm_b64 exec, exec (and s_wqm_b32 exec_lo, exec_lo) on the unmodified prologue mask folds to all
    // lanes on (no quadOp/isHelperLane) regardless of helper_lane_waves; a masked s_wqm must still emit
    // quadOp.
    ShaderInfo pixel64 = pixel;
    pixel64.wave_size = 64;
    static const u32 k_ps_entry_wqm64[] = {
        0xbefe0a7e,             // s_wqm_b64 exec, exec
        0x4a040081,             // v_add_nc_u32 v2, 1, v0
        0x7e040b02,             // v_cvt_f32_i32 v2, v2
        0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
        END,
    };
    static const u32 k_ps_entry_wqm32[] = {
        0xbefe097e,             // s_wqm_b32 exec_lo, exec_lo
        0x4a040081,             // v_add_nc_u32 v2, 1, v0
        0x7e040b02,             // v_cvt_f32_i32 v2, v2
        0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
        END,
    };
    for (int helpers = 0; helpers < 2; helpers++) {
        ShaderTarget tgt = {32, 32};
        tgt.helper_lane_waves = helpers != 0;
        CHECK(translate_with(ir, k_ps_entry_wqm64, sizeof(k_ps_entry_wqm64), pixel64, false, &desc, &out,
                             &dump, false, tgt));
        // Entry-live WQM folding is sound only with SM 6.7 helper_lane_waves; on SM 6.6, folding
        // strips the QuadOp WQM trigger and breaks helper-lane DPP/WaveReadLaneAt checks.
        CHECK(helpers ? count(dump, "quadOp") == 0 : count(dump, "quadOp") >= 1);
        CHECK(helpers ? count(dump, "isHelperLane") == 0 : count(dump, "isHelperLane") >= 1);
        CHECK(translate_with(ir, k_ps_entry_wqm32, sizeof(k_ps_entry_wqm32), pixel, false, &desc, &out,
                             &dump, false, tgt));
        CHECK(helpers ? count(dump, "quadOp") == 0 : count(dump, "quadOp") >= 1);
        CHECK(helpers ? count(dump, "isHelperLane") == 0 : count(dump, "isHelperLane") >= 1);
    }
    // Pixel lane analysis soundness: pixel shaders have wave_threads == 0, so whole_waves must be
    // false (START_VERSION, never ALL_VERSION), keeping helper-lane values before s_wqm intact.
    {
        static const u32 k_ps_helper_write_before_wqm[] = {
            0x7e040281,             // v_mov_b32_e32 v2, 1  (under initial pixel EXEC: active lanes only)
            0xbefe0a7e,             // s_wqm_b64 exec, exec
            0x7e040b02,             // v_cvt_f32_i32 v2, v2 (helper lanes must see pre-entry v2, not 1)
            0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
            END,
        };
        ShaderTarget tgt = {32, 32};
        CHECK(translate_with(ir, k_ps_helper_write_before_wqm, sizeof(k_ps_helper_write_before_wqm),
                             pixel64, false, &desc, &out, &dump, false, tgt));
        CHECK(count(dump, "isHelperLane") >= 1);
    }
    static const u32 k_ps_cmp_wqm[] = {
        0x7d880485,             // v_cmp_gt_u32_e32 vcc_lo, 5, v2
        0xbefe0a6a,             // s_wqm_b64 exec, vcc
        0x7e040b02,             // v_cvt_f32_i32 v2, v2
        0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
        END,
    };
    CHECK(translate_with(ir, k_ps_cmp_wqm, sizeof(k_ps_cmp_wqm), pixel64, false, &desc, &out, &dump));
    CHECK(count(dump, "quadOp") >= 2);

    // Interleaved read-only image loads from two heap descriptors coalesce into 2 view regions (not 4),
    // while RAW hazards, stores, and EXEC writes block reordering across them.
    {
        ShaderInfo wave32 = memory_info(32);
        static const u32 k_interleaved_loads[] = {
            0xbe8c0302,             // s_mov_b32 s12, s2
            0xbe8d0380,             // s_mov_b32 s13, 0
            0xf40c0606, 0xfa000000, // s_load_dwordx8 s[24:31], s[12:13], 0x0  (desc A)
            0xf40c0406, 0xfa000020, // s_load_dwordx8 s[16:23], s[12:13], 0x20 (desc B)
            0x7e020280,             // v_mov_b32_e32 v1, 0
            0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
            0xf0001108, 0x00060500, // image_load v5, v[0:1], s[24:31] dmask:0x1 dim:2D unorm (A)
            0xf0001108, 0x00040600, // image_load v6, v[0:1], s[16:23] dmask:0x1 dim:2D unorm (B)
            0xf0001108, 0x00060700, // image_load v7, v[0:1], s[24:31] dmask:0x1 dim:2D unorm (A)
            0xf0001108, 0x00040800, // image_load v8, v[0:1], s[16:23] dmask:0x1 dim:2D unorm (B)
            0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
            0xbf8c3f70,             // s_waitcnt vmcnt(0)
            0xe0701000, 0x80000502, // buffer_store_dword v5, v2, s[0:3], 0 offen
            0xe0701100, 0x80000602, // buffer_store_dword v6, v2, s[0:3], 0 offen offset:256
            0xe0701200, 0x80000702, // buffer_store_dword v7, v2, s[0:3], 0 offen offset:512
            0xe0701300, 0x80000802, // buffer_store_dword v8, v2, s[0:3], 0 offen offset:768
            END,
        };
        CHECK(translate_with(ir, k_interleaved_loads, sizeof(k_interleaved_loads), wave32, false, &desc,
                             &out, &dump));
        // Each coalesced 4-way view region emits 3 conditional branches and 1 {4098, 1033} RW float4 arm.
        CHECK(count(dump, "br i1") == 6 &&
              count(dump, "ResourceProperties { i32 4098, i32 1033 }") == 2);

        // RAW hazard on coord v1 stops coalescing v7 into the first desc-A region (so 3 regions => 9 br i1).
        static const u32 k_raw_hazard_loads[] = {
            0xbe8c0302,             // s_mov_b32 s12, s2
            0xbe8d0380,             // s_mov_b32 s13, 0
            0xf40c0606, 0xfa000000, // s_load_dwordx8 s[24:31], s[12:13], 0x0  (desc A)
            0xf40c0406, 0xfa000020, // s_load_dwordx8 s[16:23], s[12:13], 0x20 (desc B)
            0x7e020280,             // v_mov_b32_e32 v1, 0
            0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
            0xf0001108, 0x00060500, // image_load v5, v[0:1], s[24:31] dmask:0x1 dim:2D unorm (A)
            0xf0001108, 0x00040600, // image_load v6, v[0:1], s[16:23] dmask:0x1 dim:2D unorm (B)
            0x4a020081,             // v_add_nc_u32_e32 v1, 1, v0 (overwrites coord v1!)
            0xf0001108, 0x00060700, // image_load v7, v[0:1], s[24:31] dmask:0x1 dim:2D unorm (A, after v1!)
            0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
            0xbf8c3f70,             // s_waitcnt vmcnt(0)
            0xe0701000, 0x80000502, // buffer_store_dword v5, v2, s[0:3], 0 offen
            0xe0701100, 0x80000602, // buffer_store_dword v6, v2, s[0:3], 0 offen offset:256
            0xe0701200, 0x80000702, // buffer_store_dword v7, v2, s[0:3], 0 offen offset:512
            END,
        };
        CHECK(translate_with(ir, k_raw_hazard_loads, sizeof(k_raw_hazard_loads), wave32, false, &desc,
                             &out, &dump));
        CHECK(count(dump, "br i1") == 9 &&
              count(dump, "ResourceProperties { i32 4098, i32 1033 }") == 3);

        // Intervening store is a hard barrier: v7 cannot be pulled across it into the first region.
        static const u32 k_store_barrier_loads[] = {
            0xbe8c0302,             // s_mov_b32 s12, s2
            0xbe8d0380,             // s_mov_b32 s13, 0
            0xf40c0606, 0xfa000000, // s_load_dwordx8 s[24:31], s[12:13], 0x0  (desc A)
            0x7e020280,             // v_mov_b32_e32 v1, 0
            0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
            0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
            0xf0001108, 0x00060500, // image_load v5, v[0:1], s[24:31] dmask:0x1 dim:2D unorm (A)
            0xe0701000, 0x80000502, // buffer_store_dword v5, v2, s[0:3], 0 offen (barrier!)
            0xf0001108, 0x00060700, // image_load v7, v[0:1], s[24:31] dmask:0x1 dim:2D unorm (A)
            0xbf8c3f70,             // s_waitcnt vmcnt(0)
            0xe0701100, 0x80000702, // buffer_store_dword v7, v2, s[0:3], 0 offen offset:256
            END,
        };
        CHECK(translate_with(ir, k_store_barrier_loads, sizeof(k_store_barrier_loads), wave32, false, &desc,
                             &out, &dump));
        CHECK(count(dump, "br i1") == 6 &&
              count(dump, "ResourceProperties { i32 4098, i32 1033 }") == 2);

        // Intervening EXEC write is a hard barrier: v7 cannot be pulled across it.
        static const u32 k_exec_barrier_loads[] = {
            0xbe8c0302,             // s_mov_b32 s12, s2
            0xbe8d0380,             // s_mov_b32 s13, 0
            0xf40c0606, 0xfa000000, // s_load_dwordx8 s[24:31], s[12:13], 0x0  (desc A)
            0x7e020280,             // v_mov_b32_e32 v1, 0
            0x34040082,             // v_lshlrev_b32_e32 v2, 2, v0
            0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
            0xf0001108, 0x00060500, // image_load v5, v[0:1], s[24:31] dmask:0x1 dim:2D unorm (A)
            0xbefe0391,             // s_mov_b32 exec_lo, 17 (barrier!)
            0xf0001108, 0x00060700, // image_load v7, v[0:1], s[24:31] dmask:0x1 dim:2D unorm (A)
            0xbefe04c1,             // s_mov_b64 exec, -1
            0xbf8c3f70,             // s_waitcnt vmcnt(0)
            0xe0701000, 0x80000502, // buffer_store_dword v5, v2, s[0:3], 0 offen
            0xe0701100, 0x80000702, // buffer_store_dword v7, v2, s[0:3], 0 offen offset:256
            END,
        };
        CHECK(translate_with(ir, k_exec_barrier_loads, sizeof(k_exec_barrier_loads), wave32, false, &desc,
                             &out, &dump));
        CHECK(count(dump, "br i1") >= 6 &&
              count(dump, "ResourceProperties { i32 4098, i32 1033 }") == 2);
    }

    // Compute, vertex and pixel programs so far: mesh programs take the HLSL path.
    ShaderInfo info = wave64_info();
    info.stage = SHADER_MESH;
    CHECK(!shader_translate_ir(k_full_exec, sizeof(k_full_exec), info, {32, 32}, ir, &desc, &out));

    dump.release();
    out.hlsl.release();
    ir_destroy(ir);
}
