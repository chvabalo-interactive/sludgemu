// Vertex and pixel shader translation on the GPU: console programs (assembled from the RDNA 2 source in the
// comments) go through both translations, HLSL compiled by DXC and the IR front end lowered to DXIL
// (validated by dxil.dll), and are drawn with every pairing of the two: both stages from one path, and a
// stage from each (as pipelines are while programs fall back to the HLSL path one by one). Desktop stages
// link by register as well as by semantic, so the IR front end's signatures must be DXC's for the same
// declarations: the ISG1/OSG1 parts are compared byte for byte, and the runtime must accept each pairing.
// Every draw's render targets (and depth) are compared with the HLSL pair's.
//
// Covers: vertex fetches of each kind (formatted float and unorm, raw dwords) from two buffers, the vertex
// and instance indices, user data; position, parameter and clip/cull distance exports; attributes read
// interpolated, flat, and both (declared flat, interpolated with the barycentrics), linear and centroid,
// linked to other exports with placeholders, as 16-bit halves (both halves, clamp, the high half of the
// destination); the pixel position and facing; discards by the valid mask, depth export, compressed
// exports; helper lanes under WQM, derivatives through DPP quad permutes, whole-mask branches, mbcnt, wave64
// reductions read from lanes of both halves; the
// driver's fetch subroutine, flat_remap, sample interpolation, coverage, the fixed-point position, a pixel
// shader without outputs; a geometry shader compiled by DXC between the stages (rectangle lists); and a
// geometry pipeline (IR front end only), checked against the values its programs work out.
//
// Skipped without a device that runs shader model 6.6 with barycentrics.

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

#include <d3d12.h>
#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "dxil_test_gpu.h"
#include "shader/dxil/dxil_container.h"
#include "shader/dxil/dxil_from_ir.h"
#include "shader/rdna.h"
#include "shader/translate.h"
#include "shader/translate_ir.h"
#include "test.h"

// --- programs ----------------------------------------------------------------------------------------

// VS1: elements e0 (slot 0: float3 position), e1 (slot 0 at 12: unorm8 color), e2 (slot 1: a raw dword);
// param0 = color, param1 = (dword, vertex index, instance index, user data s8 as bits).
static const u32 k_vs1[] = {
    0xf4080100, 0xfa000000, // s_load_dwordx4 s[4:7], s[0:1], 0x0
    0xf4080300, 0xfa000010, // s_load_dwordx4 s[12:15], s[0:1], 0x10
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0082000, 0x80010400, // buffer_load_format_xyz v[4:6], v0, s[4:7], 0 idxen
    0xe00c200c, 0x80010700, // buffer_load_format_xyzw v[7:10], v0, s[4:7], 0 idxen offset:12
    0xe0302000, 0x80030b00, // buffer_load_dword v11, v0, s[12:15], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x7e1802f2,             // v_mov_b32_e32 v12, 1.0
    0x7e1a0d0b,             // v_cvt_f32_u32_e32 v13, v11
    0x7e1c0d00,             // v_cvt_f32_u32_e32 v14, v0
    0x7e1e0d03,             // v_cvt_f32_u32_e32 v15, v3
    0x7e200208,             // v_mov_b32_e32 v16, s8
    0xf800020f, 0x0a090807, // exp param0, v7, v8, v9, v10
    0xf800021f, 0x100f0e0d, // exp param1, v13, v14, v15, v16
    0xf80008cf, 0x0c060504, // exp pos0, v4, v5, v6, v12 done
    0xbf810000,             // s_endpgm
};

// PS1 (persp center, position x/y, front face): attr0.xy interpolated, attr1.y and .w flat and attr1.x
// interpolated (so attr1 is declared flat and interpolated with the barycentrics).
static const u32 k_ps1[] = {
    0xbefc0302,             // s_mov_b32 m0, s2
    0xc8140000,             // v_interp_p1_f32_e32 v5, v0, attr0.x
    0xc8150001,             // v_interp_p2_f32_e32 v5, v1, attr0.x
    0xc8180100,             // v_interp_p1_f32_e32 v6, v0, attr0.y
    0xc8190101,             // v_interp_p2_f32_e32 v6, v1, attr0.y
    0xc81e0502,             // v_interp_mov_f32_e32 v7, p0, attr1.y
    0xc8200400,             // v_interp_p1_f32_e32 v8, v0, attr1.x
    0xc8210401,             // v_interp_p2_f32_e32 v8, v1, attr1.x
    0xc8260702,             // v_interp_mov_f32_e32 v9, p0, attr1.w
    0xf800000f, 0x08070605, // exp mrt0, v5, v6, v7, v8
    0xf800181f, 0x09040302, // exp mrt1, v2, v3, v4, v9 done vm
    0xbf810000,             // s_endpgm
};

// VS1X8: VS1 with both vertex buffer descriptors from one load (slot 0 in s[12:15], slot 1 in s[16:19]).
static const u32 k_vs1x8[] = {
    0xf40c0300, 0xfa000000, // s_load_dwordx8 s[12:19], s[0:1], 0x0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0082000, 0x80030400, // buffer_load_format_xyz v[4:6], v0, s[12:15], 0 idxen
    0xe00c200c, 0x80030700, // buffer_load_format_xyzw v[7:10], v0, s[12:15], 0 idxen offset:12
    0xe0302000, 0x80040b00, // buffer_load_dword v11, v0, s[16:19], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x7e1802f2,             // v_mov_b32_e32 v12, 1.0
    0x7e1a0d0b,             // v_cvt_f32_u32_e32 v13, v11
    0x7e1c0d00,             // v_cvt_f32_u32_e32 v14, v0
    0x7e1e0d03,             // v_cvt_f32_u32_e32 v15, v3
    0x7e200208,             // v_mov_b32_e32 v16, s8
    0xf800020f, 0x0a090807, // exp param0, v7, v8, v9, v10
    0xf800021f, 0x100f0e0d, // exp param1, v13, v14, v15, v16
    0xf80008cf, 0x0c060504, // exp pos0, v4, v5, v6, v12 done
    0xbf810000,             // s_endpgm
};

// VS1RAW: VS1's elements fetched raw, one fetch reading e0's last dword and e1 (the color, unpacked here):
// e0 is read as four dwords, over e1's bytes.
static const u32 k_vs1raw[] = {
    0xf4080100, 0xfa000000, // s_load_dwordx4 s[4:7], s[0:1], 0x0
    0xf4080300, 0xfa000010, // s_load_dwordx4 s[12:15], s[0:1], 0x10
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0342000, 0x80010400, // buffer_load_dwordx2 v[4:5], v0, s[4:7], 0 idxen
    0xe0342008, 0x80010600, // buffer_load_dwordx2 v[6:7], v0, s[4:7], 0 idxen offset:8
    0xe0302000, 0x80030b00, // buffer_load_dword v11, v0, s[12:15], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x7e102307,             // v_cvt_f32_ubyte0_e32 v8, v7
    0x7e122507,             // v_cvt_f32_ubyte1_e32 v9, v7
    0x7e142707,             // v_cvt_f32_ubyte2_e32 v10, v7
    0x7e222907,             // v_cvt_f32_ubyte3_e32 v17, v7
    0x7e1802f2,             // v_mov_b32_e32 v12, 1.0
    0x7e1a0d0b,             // v_cvt_f32_u32_e32 v13, v11
    0x7e1c0d00,             // v_cvt_f32_u32_e32 v14, v0
    0x7e1e0d03,             // v_cvt_f32_u32_e32 v15, v3
    0x7e200208,             // v_mov_b32_e32 v16, s8
    0xf800020f, 0x110a0908, // exp param0, v8, v9, v10, v17
    0xf800021f, 0x100f0e0d, // exp param1, v13, v14, v15, v16
    0xf80008cf, 0x0c060504, // exp pos0, v4, v5, v6, v12 done
    0xbf810000,             // s_endpgm
};

// VS1SPAN: raw fetches placed a dword at a time over e0 (float3 position), e1 (color, fetched formatted) and
// e2 (one float, then padding): the second fetch widens e0 over e1's bytes, then goes on past e0's four
// dwords in e2 and its padding.
static const u32 k_vs1span[] = {
    0xf4080100, 0xfa000000, // s_load_dwordx4 s[4:7], s[0:1], 0x0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0342000, 0x80010400, // buffer_load_dwordx2 v[4:5], v0, s[4:7], 0 idxen
    0xe0382008, 0x80010800, // buffer_load_dwordx4 v[8:11], v0, s[4:7], 0 idxen offset:8
    0xe00c200c, 0x80010c00, // buffer_load_format_xyzw v[12:15], v0, s[4:7], 0 idxen offset:12
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x7e0c0308,             // v_mov_b32_e32 v6, v8
    0x7e0e02f2,             // v_mov_b32_e32 v7, 1.0
    0xf800020f, 0x0f0e0d0c, // exp param0, v12, v13, v14, v15
    0xf800021f, 0x07070b0a, // exp param1, v10, v11, v7, v7
    0xf80008cf, 0x07060504, // exp pos0, v4, v5, v6, v7 done
    0xbf810000,             // s_endpgm
};

// VS2: e0 (float2 position); pos1 holds distances 0-3 (0 and 1 clip, 2 culls, 3 is unused); params 2 and
// 3 only.
static const u32 k_vs2[] = {
    0xf4080100, 0xfa000000, // s_load_dwordx4 s[4:7], s[0:1], 0x0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0042000, 0x80010400, // buffer_load_format_xy v[4:5], v0, s[4:7], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x7e0c02f0,             // v_mov_b32_e32 v6, 0.5
    0x7e0e02f2,             // v_mov_b32_e32 v7, 1.0
    0x061008f0,             // v_add_f32_e32 v8, 0.5, v4
    0x08120af0,             // v_sub_f32_e32 v9, 0.5, v5
    0x06140af2,             // v_add_f32_e32 v10, 1.0, v5
    0x10160b04,             // v_mul_f32_e32 v11, v4, v5
    0x7e180d00,             // v_cvt_f32_u32_e32 v12, v0
    0xf80000cf, 0x07060504, // exp pos0, v4, v5, v6, v7
    0xf80008df, 0x0b0a0908, // exp pos1, v8, v9, v10, v11 done
    0xf800022f, 0x070c0504, // exp param2, v4, v5, v12, v7
    0xf800023f, 0x0a09080b, // exp param3, v11, v8, v9, v10
    0xbf810000,             // s_endpgm
};
#define VS2_OUT_CNTL (0x3u | 0x400u | (1u << 22)) // clip 0-1, cull 2, distances 0-3 in pos1

// VS2B: VS2's values without the distances, exported to params 0-3.
static const u32 k_vs2b[] = {
    0xf4080100, 0xfa000000, // s_load_dwordx4 s[4:7], s[0:1], 0x0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0042000, 0x80010400, // buffer_load_format_xy v[4:5], v0, s[4:7], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x7e0c02f0,             // v_mov_b32_e32 v6, 0.5
    0x7e0e02f2,             // v_mov_b32_e32 v7, 1.0
    0x061008f0,             // v_add_f32_e32 v8, 0.5, v4
    0x08120af0,             // v_sub_f32_e32 v9, 0.5, v5
    0x06140af2,             // v_add_f32_e32 v10, 1.0, v5
    0x10160b04,             // v_mul_f32_e32 v11, v4, v5
    0x7e180d00,             // v_cvt_f32_u32_e32 v12, v0
    0xf80008cf, 0x07060504, // exp pos0, v4, v5, v6, v7 done
    0xf800020f, 0x07070707, // exp param0, v7, v7, v7, v7
    0xf800021f, 0x06060606, // exp param1, v6, v6, v6, v6
    0xf800022f, 0x070c0504, // exp param2, v4, v5, v12, v7
    0xf800023f, 0x0a09080b, // exp param3, v11, v8, v9, v10
    0xbf810000,             // s_endpgm
};

// VS2C: VS2B with pos1 clip/cull distances, verifying P0..P3 stay at rows 1..4 so PS2 links cleanly.
static const u32 k_vs2c[] = {
    0xf4080100, 0xfa000000, // s_load_dwordx4 s[4:7], s[0:1], 0x0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0042000, 0x80010400, // buffer_load_format_xy v[4:5], v0, s[4:7], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x7e0c02f0,             // v_mov_b32_e32 v6, 0.5
    0x7e0e02f2,             // v_mov_b32_e32 v7, 1.0
    0x061008f0,             // v_add_f32_e32 v8, 0.5, v4
    0x08120af0,             // v_sub_f32_e32 v9, 0.5, v5
    0x06140af2,             // v_add_f32_e32 v10, 1.0, v5
    0x10160b04,             // v_mul_f32_e32 v11, v4, v5
    0x7e180d00,             // v_cvt_f32_u32_e32 v12, v0
    0xf80000cf, 0x07060504, // exp pos0, v4, v5, v6, v7
    0xf80008df, 0x0b0a0908, // exp pos1, v8, v9, v10, v11 done
    0xf800020f, 0x07070707, // exp param0, v7, v7, v7, v7
    0xf800021f, 0x06060606, // exp param1, v6, v6, v6, v6
    0xf800022f, 0x070c0504, // exp param2, v4, v5, v12, v7
    0xf800023f, 0x0a09080b, // exp param3, v11, v8, v9, v10
    0xbf810000,             // s_endpgm
};

// PS2 (persp centroid, linear center): attribute 0 (export 2) linear, attribute 1 (export 3) centroid;
// lanes where attr0.x <= -0.5 are killed by the valid mask; depth = attr1.z / 2.
static const u32 k_ps2[] = {
    0xc8100002,             // v_interp_p1_f32_e32 v4, v2, attr0.x
    0xc8110003,             // v_interp_p2_f32_e32 v4, v3, attr0.x
    0xc8140102,             // v_interp_p1_f32_e32 v5, v2, attr0.y
    0xc8150103,             // v_interp_p2_f32_e32 v5, v3, attr0.y
    0xc8180600,             // v_interp_p1_f32_e32 v6, v0, attr1.z
    0xc8190601,             // v_interp_p2_f32_e32 v6, v1, attr1.z
    0xc81c0700,             // v_interp_p1_f32_e32 v7, v0, attr1.w
    0xc81d0701,             // v_interp_p2_f32_e32 v7, v1, attr1.w
    0x10100cf0,             // v_mul_f32_e32 v8, 0.5, v6
    0x7c2208f1,             // v_cmpx_lt_f32_e32 -0.5, v4
    0xf800100f, 0x07060504, // exp mrt0, v4, v5, v6, v7 vm
    0xf8001881, 0x00000008, // exp mrtz, v8, off, off, off done vm
    0xbf810000,             // s_endpgm
};

// VS3: param0 = (half2(4x, 2y), half2(2y, x), 4x, 2y).
static const u32 k_vs3[] = {
    0xf4080100, 0xfa000000, // s_load_dwordx4 s[4:7], s[0:1], 0x0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0042000, 0x80010400, // buffer_load_format_xy v[4:5], v0, s[4:7], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x7e0c02f0,             // v_mov_b32_e32 v6, 0.5
    0x7e0e02f2,             // v_mov_b32_e32 v7, 1.0
    0x101008f6,             // v_mul_f32_e32 v8, 4.0, v4
    0x10120af4,             // v_mul_f32_e32 v9, 2.0, v5
    0x5e141308,             // v_cvt_pkrtz_f16_f32_e32 v10, v8, v9
    0x5e160909,             // v_cvt_pkrtz_f16_f32_e32 v11, v9, v4
    0xf80008cf, 0x07060504, // exp pos0, v4, v5, v6, v7 done
    0xf800020f, 0x09080b0a, // exp param0, v10, v11, v8, v9
    0xbf810000,             // s_endpgm
};

// PS5 (position x, y, z, w): the position, nothing else.
static const u32 k_ps5[] = {
    0xf800180f,
    0x03020100, // exp mrt0, v0, v1, v2, v3 done vm
    0xbf810000, // s_endpgm
};

// PS3 (persp center): 16-bit interpolation of both halves of attr0.x (the high one into the destination's
// high half: op_sel bit 3, set by hand) and of attr0.y's high half with clamp; attr0.z as a float (attr0
// is declared flat and interpolated here); a compressed export.
static const u32 k_ps3[] = {
    0x7e040280,             // v_mov_b32_e32 v2, 0
    0xd7420002, 0x02020000, // v_interp_p1ll_f16 v2, v0, attr0.x
    0xd75a0002, 0x040a0200, // v_interp_p2_f16 v2, v1, attr0.x, v2
    0xd7420003, 0x02020100, // v_interp_p1ll_f16 v3, v0, attr0.x high
    0xd75a4002, 0x040e0300, // v_interp_p2_f16 v2, v1, attr0.x, v3 high op_sel:[0,0,0,1]
    0xd7420004, 0x02020140, // v_interp_p1ll_f16 v4, v0, attr0.y high
    0xd75a8004, 0x04120340, // v_interp_p2_f16 v4, v1, attr0.y, v4 high clamp
    0x7e0a1702,             // v_cvt_f32_f16_e32 v5, v2
    0x2c0c0490,             // v_lshrrev_b32_e32 v6, 16, v2
    0x7e0c1706,             // v_cvt_f32_f16_e32 v6, v6
    0x7e0e1704,             // v_cvt_f32_f16_e32 v7, v4
    0xc8200200,             // v_interp_p1_f32_e32 v8, v0, attr0.z
    0xc8210201,             // v_interp_p2_f32_e32 v8, v1, attr0.z
    0x5e120d05,             // v_cvt_pkrtz_f16_f32_e32 v9, v5, v6
    0x5e141107,             // v_cvt_pkrtz_f16_f32_e32 v10, v7, v8
    0xf800000f, 0x08070605, // exp mrt0, v5, v6, v7, v8
    0xf8001c1f, 0x00000a09, // exp mrt1, v9, v9, v10, v10 done compr vm
    0xbf810000,             // s_endpgm
};

// PS4 (wave64, persp center): helper lanes on (WQM), x and y derivatives of attr0.xy through DPP quad
// permutes, a select on a compare, back to the real lanes, a branch on an empty EXEC, the lane's place in
// its quad (mbcnt).
static const u32 k_ps4[] = {
    0xbe8a047e,             // s_mov_b64 s[10:11], exec
    0xbefe0a7e,             // s_wqm_b64 exec, exec
    0xc8080000,             // v_interp_p1_f32_e32 v2, v0, attr0.x
    0xc8090001,             // v_interp_p2_f32_e32 v2, v1, attr0.x
    0xc80c0100,             // v_interp_p1_f32_e32 v3, v0, attr0.y
    0xc80d0101,             // v_interp_p2_f32_e32 v3, v1, attr0.y
    0x7e0802fa, 0xff00f502, // v_mov_b32_dpp v4, v2 quad_perm:[1,1,3,3] row_mask:0xf bank_mask:0xf
    0x7e0a02fa, 0xff00a002, // v_mov_b32_dpp v5, v2 quad_perm:[0,0,2,2] row_mask:0xf bank_mask:0xf
    0x08080b04,             // v_sub_f32_e32 v4, v4, v5
    0x7e0c02fa, 0xff00ee03, // v_mov_b32_dpp v6, v3 quad_perm:[2,3,2,3] row_mask:0xf bank_mask:0xf
    0x080c06fa, 0xff004406, // v_sub_f32_dpp v6, v6, v3 quad_perm:[0,1,0,1] row_mask:0xf bank_mask:0xf
    0x7c020480,             // v_cmp_lt_f32_e32 vcc, 0, v2
    0xd5010007, 0x01a9e8f2, // v_cndmask_b32_e64 v7, 1.0, 2.0, vcc
    0x87fe0a7e,             // s_and_b64 exec, exec, s[10:11]
    0xbf880001,             // s_cbranch_execz 1
    0x060e0907,             // v_add_f32_e32 v7, v7, v4
    0xd7650008, 0x020100c1, // v_mbcnt_lo_u32_b32 v8, -1, 0
    0xd7660008, 0x020210c1, // v_mbcnt_hi_u32_b32 v8, -1, v8
    0x36101083,             // v_and_b32_e32 v8, 3, v8
    0x7e100d08,             // v_cvt_f32_u32_e32 v8, v8
    0xf800180f, 0x08070604, // exp mrt0, v4, v6, v7, v8 done vm
    0xbf810000,             // s_endpgm
};

// VS4: the driver's fetch subroutine loads e0 (float2 position, 4 components) into v4-v7 and e1 (BGRA unorm8)
// into v8-v11; param0 (also param1: flat_remap) = e1, param2 = (x / 2, vertex index, x, e1.y).
static const u32 k_vs4[] = {
    0xbe8403ff, 0x00001000, // s_mov_b32 s4, 0x1000
    0xbe850380,             // s_mov_b32 s5, 0
    0xbe862104,             // s_swappc_b64 s[6:7], s[4:5]
    0x101808f0,             // v_mul_f32_e32 v12, 0.5, v4
    0x7e1a0d00,             // v_cvt_f32_u32_e32 v13, v0
    0xf80008cf, 0x07060504, // exp pos0, v4, v5, v6, v7 done
    0xf800020f, 0x0b0a0908, // exp param0, v8, v9, v10, v11
    0xf800022f, 0x09040d0c, // exp param2, v12, v13, v4, v9
    0xbf810000,             // s_endpgm
};

// PS6 (persp sample, persp center, coverage, fixed-point position): attr0.x interpolated, attr0.y flat (read
// from attribute 1: flat_remap), attr2.z at the sample, the coverage and the pixel's integer position.
static const u32 k_ps6[] = {
    0xc8180002,             // v_interp_p1_f32_e32 v6, v2, attr0.x
    0xc8190003,             // v_interp_p2_f32_e32 v6, v3, attr0.x
    0xc81e0102,             // v_interp_mov_f32_e32 v7, p0, attr0.y
    0xc8200a00,             // v_interp_p1_f32_e32 v8, v0, attr2.z
    0xc8210a01,             // v_interp_p2_f32_e32 v8, v1, attr2.z
    0x7e120d04,             // v_cvt_f32_u32_e32 v9, v4
    0x36140aff, 0x0000ffff, // v_and_b32_e32 v10, 0xffff, v5
    0x2c160a90,             // v_lshrrev_b32_e32 v11, 16, v5
    0x7e140d0a,             // v_cvt_f32_u32_e32 v10, v10
    0x7e160d0b,             // v_cvt_f32_u32_e32 v11, v11
    0xf800000f, 0x09080706, // exp mrt0, v6, v7, v8, v9
    0xf800181f, 0x06060b0a, // exp mrt1, v10, v11, v6, v6 done vm
    0xbf810000,             // s_endpgm
};

// PS7 (position x): no export at all (a depth-only pass: main returns nothing).
static const u32 k_ps7[] = {
    0x7e020300, // v_mov_b32_e32 v1, v0
    0xbf810000, // s_endpgm
};

// PS8 (wave64, persp center, position x/y): whole-wave reductions as compilers emit them (WaveActiveMin of
// the pixel's x, WaveActiveMax of its y), read from an upper lane; the low half's minimum read from lane 0.
static const u32 k_ps8[] = {
    0x7e080f02,             // v_cvt_u32_f32_e32 v4, v2
    0x7e0a0f03,             // v_cvt_u32_f32_e32 v5, v3
    0xbe8a25c1,             // s_or_saveexec_b64 s[10:11], -1
    0xd5010006, 0x002a08c1, // v_cndmask_b32_e64 v6, -1, v4, s[10:11]
    0x260c0cfa, 0xff04b106, // v_min_u32_dpp v6, v6, v6 quad_perm:[1,0,3,2] fi:1
    0x260c0cfa, 0xff044e06, // v_min_u32_dpp v6, v6, v6 quad_perm:[2,3,0,1] fi:1
    0x260c0cfa, 0xff054106, // v_min_u32_dpp v6, v6, v6 row_half_mirror fi:1
    0x260c0cfa, 0xff054006, // v_min_u32_dpp v6, v6, v6 row_mirror fi:1
    0xd7780007, 0x02010106, // v_permlanex16_b32 v7, v6, 0, 0
    0x260c0f06,             // v_min_u32_e32 v6, v6, v7
    0xd760000c, 0x02010106, // v_readlane_b32 s12, v6, 0
    0x260c0c0c,             // v_min_u32_e32 v6, s12, v6
    0xbefe040a,             // s_mov_b64 exec, s[10:11]
    0xd760000d, 0x02017f06, // v_readlane_b32 s13, v6, 63
    0xbe8a25c1,             // s_or_saveexec_b64 s[10:11], -1
    0xd5010008, 0x002a0a80, // v_cndmask_b32_e64 v8, 0, v5, s[10:11]
    0x281010fa, 0xff04b108, // v_max_u32_dpp v8, v8, v8 quad_perm:[1,0,3,2] fi:1
    0x281010fa, 0xff044e08, // v_max_u32_dpp v8, v8, v8 quad_perm:[2,3,0,1] fi:1
    0x281010fa, 0xff054108, // v_max_u32_dpp v8, v8, v8 row_half_mirror fi:1
    0x281010fa, 0xff054008, // v_max_u32_dpp v8, v8, v8 row_mirror fi:1
    0xd7780009, 0x02010108, // v_permlanex16_b32 v9, v8, 0, 0
    0x28101308,             // v_max_u32_e32 v8, v8, v9
    0xd760000e, 0x02010108, // v_readlane_b32 s14, v8, 0
    0x2810100e,             // v_max_u32_e32 v8, s14, v8
    0xbefe040a,             // s_mov_b64 exec, s[10:11]
    0xd760000f, 0x02014108, // v_readlane_b32 s15, v8, 32
    0x7e140c0d,             // v_cvt_f32_u32_e32 v10, s13
    0x7e160c0f,             // v_cvt_f32_u32_e32 v11, s15
    0x7e180c0c,             // v_cvt_f32_u32_e32 v12, s12
    0x7e1a0d04,             // v_cvt_f32_u32_e32 v13, v4
    0xf800180f, 0x0d0c0b0a, // exp mrt0, v10, v11, v12, v13 done vm
    0xbf810000,             // s_endpgm
};

// PS10 (wave32, persp center, position x/y): whole-wave reductions as compilers emit them, read from lane 0:
// 1 where the lanes' bits ORed together hold the pixel's own, where the least x is no greater than its x, and
// where the greatest y is no less than its y (every pixel, whichever lanes share its console wave).
static const u32 k_ps10[] = {
    0x7e080f02,             // v_cvt_u32_f32_e32 v4, v2
    0x7e0a0f03,             // v_cvt_u32_f32_e32 v5, v3
    0x36100887,             // v_and_b32_e32 v8, 7, v4
    0x36120a87,             // v_and_b32_e32 v9, 7, v5
    0x4a121288,             // v_add_nc_u32_e32 v9, 8, v9
    0x7e140281,             // v_mov_b32_e32 v10, 1
    0x34101508,             // v_lshlrev_b32_e32 v8, v8, v10
    0x34121509,             // v_lshlrev_b32_e32 v9, v9, v10
    0x38101308,             // v_or_b32_e32 v8, v8, v9
    0xbe8a3dc1,             // s_or_saveexec_b32 s10, -1
    0xd5010006, 0x002a1080, // v_cndmask_b32_e64 v6, 0, v8, s10
    0x380c0ce9, 0xde54c106, // v_or_b32_dpp v6, v6, v6 dpp8:[1,0,3,2,5,4,7,6]
    0x380c0ce9, 0x93601206, // v_or_b32_dpp v6, v6, v6 dpp8:[2,2,0,0,6,6,4,4]
    0x380c0ce9, 0x00092406, // v_or_b32_dpp v6, v6, v6 dpp8:[4,4,4,4,0,0,0,0]
    0x380c0cfa, 0xff094006, // v_or_b32_dpp v6, v6, v6 row_mirror bound_ctrl:0
    0xd7780007, 0x02010106, // v_permlanex16_b32 v7, v6, 0, 0
    0x380c0d07,             // v_or_b32_e32 v6, v7, v6
    0xd760000c, 0x02010106, // v_readlane_b32 s12, v6, 0
    0xbefe030a,             // s_mov_b32 exec_lo, s10
    0xbe8a3dc1,             // s_or_saveexec_b32 s10, -1
    0xd5010006, 0x002a08c1, // v_cndmask_b32_e64 v6, -1, v4, s10
    0x260c0ce9, 0xde54c106, // v_min_u32_dpp v6, v6, v6 dpp8:[1,0,3,2,5,4,7,6]
    0x260c0ce9, 0x93601206, // v_min_u32_dpp v6, v6, v6 dpp8:[2,2,0,0,6,6,4,4]
    0x260c0ce9, 0x00092406, // v_min_u32_dpp v6, v6, v6 dpp8:[4,4,4,4,0,0,0,0]
    0x260c0cfa, 0xff094006, // v_min_u32_dpp v6, v6, v6 row_mirror bound_ctrl:0
    0xd7780007, 0x02010106, // v_permlanex16_b32 v7, v6, 0, 0
    0x260c0d07,             // v_min_u32_e32 v6, v7, v6
    0xd760000d, 0x02010106, // v_readlane_b32 s13, v6, 0
    0xbefe030a,             // s_mov_b32 exec_lo, s10
    0xbe8a3dc1,             // s_or_saveexec_b32 s10, -1
    0xd5010006, 0x002a0a80, // v_cndmask_b32_e64 v6, 0, v5, s10
    0x280c0ce9, 0xde54c106, // v_max_u32_dpp v6, v6, v6 dpp8:[1,0,3,2,5,4,7,6]
    0x280c0ce9, 0x93601206, // v_max_u32_dpp v6, v6, v6 dpp8:[2,2,0,0,6,6,4,4]
    0x280c0ce9, 0x00092406, // v_max_u32_dpp v6, v6, v6 dpp8:[4,4,4,4,0,0,0,0]
    0x280c0cfa, 0xff094006, // v_max_u32_dpp v6, v6, v6 row_mirror bound_ctrl:0
    0xd7780007, 0x02010106, // v_permlanex16_b32 v7, v6, 0, 0
    0x280c0d07,             // v_max_u32_e32 v6, v7, v6
    0xd760000e, 0x02010106, // v_readlane_b32 s14, v6, 0
    0xbefe030a,             // s_mov_b32 exec_lo, s10
    0x3616100c,             // v_and_b32_e32 v11, s12, v8
    0x7e1402f2,             // v_mov_b32_e32 v10, 1.0
    0x7d84110b,             // v_cmp_eq_u32_e32 vcc_lo, v11, v8
    0x02181480,             // v_cndmask_b32_e32 v12, 0, v10, vcc_lo
    0x7d86080d,             // v_cmp_le_u32_e32 vcc_lo, s13, v4
    0x021a1480,             // v_cndmask_b32_e32 v13, 0, v10, vcc_lo
    0x7d8c0a0e,             // v_cmp_ge_u32_e32 vcc_lo, s14, v5
    0x021c1480,             // v_cndmask_b32_e32 v14, 0, v10, vcc_lo
    0xf800180f, 0x0a0e0d0c, // exp mrt0, v12, v13, v14, v10 done vm
    0xbf810000,             // s_endpgm
};

// ES1 (8-dword items): a triangle over the target from the vertex index (v5) in register 0, and (vertex
// index, instance index (v8), user data s16, 0) in register 1.
static const u32 k_es1[] = {
    0x9420ff03, 0x00080000,             // s_bfe_i32 s32, s3, 0x80000
    0x92fe8020,                         // s_bfm_b64 exec, s32, 0
    0xbf06c020,                         // s_cmp_eq_u32 s32, 64
    0x85fe7ec1,                         // s_cselect_b64 exec, -1, exec
    0x9386ff03, 0x00040018,             // s_bfe_u32 s6, s3, 0x40018
    0xd7650012, 0x000100c1,             // v_mbcnt_lo_u32_b32 v18, -1, 0
    0xd7660012, 0x000224c1,             // v_mbcnt_hi_u32_b32 v18, -1, v18
    0xd50b0007, 0x00000cff, 0x00000800, // v_mul_u32_u24 v7, 0x800, s6
    0xd5430007, 0x041d4112,             // v_mad_u32_u24 v7, v18, 32, v7
    0x36120a81,                         // v_and_b32 v9, 1, v5
    0x2c140a81,                         // v_lshrrev_b32 v10, 1, v5
    0x7e120d09,                         // v_cvt_f32_u32 v9, v9
    0x7e140d0a,                         // v_cvt_f32_u32 v10, v10
    0xd54b0009, 0x03cded09,             // v_fma_f32 v9, v9, 4.0, -1.0
    0xd54b000a, 0x03cded0a,             // v_fma_f32 v10, v10, 4.0, -1.0
    0x7e1602f0,                         // v_mov_b32 v11, 0.5
    0x7e1802f2,                         // v_mov_b32 v12, 1.0
    0x7e1a0d05,                         // v_cvt_f32_u32 v13, v5
    0x7e1c0d08,                         // v_cvt_f32_u32 v14, v8
    0x7e1e0210,                         // v_mov_b32 v15, s16
    0x7e200280,                         // v_mov_b32 v16, 0
    0xd9380100, 0x000b0907,             // ds_write2_b64 v7, v[9:10], v[11:12] offset1:1
    0xd9380302, 0x000f0d07,             // ds_write2_b64 v7, v[13:14], v[15:16] offset0:2 offset1:3
    0xbf8a0000,                         // s_barrier
    0xbe802020,                         // s_setpc_b64 s[32:33]
};

// GS1: passes a triangle on (registers 0 and 1), with the target's slice (0) in register 2. The ring's
// start comes from the driver's table (s[8:9]) and s2.
static const u32 k_gs1[] = {
    0x9400ff03, 0x00080008,             // s_bfe_i32 s0, s3, 0x80008
    0x92fe8000,                         // s_bfm_b64 exec, s0, 0
    0xbf06c000,                         // s_cmp_eq_u32 s0, 64
    0x85fe7ec1,                         // s_cselect_b64 exec, -1, exec
    0x8701ff09, 0x000000ff,             // s_and_b32 s1, s9, 0xff
    0xbe800308,                         // s_mov_b32 s0, s8
    0xf4000000, 0xfa0000b8,             // s_load_dword s0, s[0:1], 0xb8
    0xbf8cc07f,                         // s_waitcnt lgkmcnt(0)
    0x8f018800,                         // s_lshl_b32 s1, s0, 8
    0x81010201,                         // s_add_i32 s1, s1, s2
    0xd7650014, 0x000100c1,             // v_mbcnt_lo_u32_b32 v20, -1, 0
    0xd7660014, 0x000228c1,             // v_mbcnt_hi_u32_b32 v20, -1, v20
    0xd5430012, 0x000628ff, 0x00000090, // v_mad_u32_u24 v18, 0x90, v20, s1
    0x34060082,                         // v_lshlrev_b32 v3, 2, v0
    0x360c06ff, 0x0003fffc,             // v_and_b32 v6, 0x3fffc, v3
    0x7e0e0282,                         // v_mov_b32 v7, 2
    0x341800f9, 0x05060607,             // v_lshlrev_b32_sdwa v12, v7, v0 src1_sel:WORD_1
    0x34020282,                         // v_lshlrev_b32 v1, 2, v1
    0x362002ff, 0x0003fffc,             // v_and_b32 v16, 0x3fffc, v1
    0xd9dc0100, 0x18000006,             // ds_read2_b64 v[24:27], v6 offset1:1
    0xd9dc0302, 0x1c000006,             // ds_read2_b64 v[28:31], v6 offset0:2 offset1:3
    0xd9dc0100, 0x2000000c,             // ds_read2_b64 v[32:35], v12 offset1:1
    0xd9dc0302, 0x2400000c,             // ds_read2_b64 v[36:39], v12 offset0:2 offset1:3
    0xd9dc0100, 0x28000010,             // ds_read2_b64 v[40:43], v16 offset1:1
    0xd9dc0302, 0x2c000010,             // ds_read2_b64 v[44:47], v16 offset0:2 offset1:3
    0xbf8cc07f,                         // s_waitcnt lgkmcnt(0)
    0xd9380100, 0x001a1812,             // ds_write2_b64 v18, v[24:25], v[26:27] offset1:1
    0xd9380302, 0x001e1c12,             // ds_write2_b64 v18, v[28:29], v[30:31] offset0:2 offset1:3
    0xd8340020, 0x00001f12,             // ds_write_b32 v18, v31 offset:32
    0xbf900022,                         // s_sendmsg GS emit
    0xd9380706, 0x00222012,             // ds_write2_b64 v18, v[32:33], v[34:35] offset0:6 offset1:7
    0xd9380908, 0x00262412,             // ds_write2_b64 v18, v[36:37], v[38:39] offset0:8 offset1:9
    0xd8340050, 0x00002712,             // ds_write_b32 v18, v39 offset:80
    0xbf900022,                         // s_sendmsg GS emit
    0xd9380d0c, 0x002a2812,             // ds_write2_b64 v18, v[40:41], v[42:43] offset0:12 offset1:13
    0xd9380f0e, 0x002e2c12,             // ds_write2_b64 v18, v[44:45], v[46:47] offset0:14 offset1:15
    0xd8340080, 0x00002f12,             // ds_write_b32 v18, v47 offset:128
    0xbf900022,                         // s_sendmsg GS emit
    0xbf900003,                         // s_sendmsg GS done
    0xbf810000,                         // s_endpgm
};

// PS9 (persp center, ancillary): attr0.xyz interpolated, and the slice drawn to.
static const u32 k_ps9[] = {
    0xbefc0302,             // s_mov_b32 m0, s2
    0xd5480004, 0x02352102, // v_bfe_u32 v4, v2, 16, 13
    0x7e080d04,             // v_cvt_f32_u32 v4, v4
    0xc8140000, 0xc8150001, // v_interp_p1_f32, v_interp_p2_f32 v5, attr0.x
    0xc8180100, 0xc8190101, // v_interp_p1_f32, v_interp_p2_f32 v6, attr0.y
    0xc81c0200, 0xc81d0201, // v_interp_p1_f32, v_interp_p2_f32 v7, attr0.z
    0xf800180f, 0x04070605, // exp mrt0, v5, v6, v7, v4 done vm
    0xbf810000,             // s_endpgm
};

// The rectangle list geometry shader the emulator compiles for exports P0 and P1 (shader_rect_list_gs).
static const char k_rect_gs[] =
    "struct V {\n    float4 position : SV_Position;\n    float4 p0 : P0;\n    float4 p1 : P1;\n};\n"
    "[maxvertexcount(4)]\n"
    "void main(triangle V v[3], inout TriangleStream<V> stream) {\n"
    "    float2 a = v[0].position.xy / v[0].position.w;\n"
    "    float2 b = v[1].position.xy / v[1].position.w;\n"
    "    float2 c = v[2].position.xy / v[2].position.w;\n"
    "    float da = dot(b - c, b - c), db = dot(a - c, a - c), dc = dot(a - b, a - b);\n"
    "    uint k = da >= db && da >= dc ? 0 : (db >= dc ? 1 : 2);\n"
    "    V corner = v[k], p = v[(k + 1) % 3], q = v[(k + 2) % 3], r;\n"
    "    r.position = p.position + q.position - corner.position;\n"
    "    r.p0 = p.p0 + q.p0 - corner.p0;\n    r.p1 = p.p1 + q.p1 - corner.p1;\n"
    "    stream.Append(corner);\n    stream.Append(p);\n    stream.Append(q);\n    stream.Append(r);\n}\n";

// --- the two paths -----------------------------------------------------------------------------------

struct Paths {
    Gpu gpu;
    IDxcCompiler3* compiler;
    IDxcValidator* validator;
    IrModule* ir;
    DxilLowering* lowering;
    ShaderTarget target;
};

// A program through both translations: DXC's container (`dxc`) and ours (`ir`), and what each told the
// pipeline.
struct Built {
    IDxcBlob* dxc;
    DxilBytes ir;
    TranslatedShader hlsl_out, ir_out;
};

static void release_com(IUnknown* object) {
    if (object)
        object->Release();
}

static void built_release(Built& b) {
    release_com(b.dxc);
    b.dxc = nullptr;
    b.ir.release();
    b.hlsl_out.hlsl.release();
    b.ir_out.hlsl.release();
}

static IDxcBlob* dxc_compile(Paths& p, const char* what, const char* source, usize length,
                             const wchar_t* profile) {
    DxcBuffer buffer = {source, length, DXC_CP_UTF8};
    const wchar_t* args[] = {L"-E", L"main", L"-T", profile, L"-O3", L"-HV", L"2021"};
    IDxcResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(p.compiler->Compile(&buffer, args, ARRAY_COUNT(args), nullptr, IID_PPV_ARGS(&result))))
        result->GetStatus(&status);
    IDxcBlob* object = nullptr;
    if (SUCCEEDED(status))
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr);
    if (!object) {
        IDxcBlobUtf8* errors = nullptr;
        if (result)
            result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        printf("FAIL shader graphics: %s: DXC: %.400s\n%s\n", what, errors ? errors->GetStringPointer() : "?",
               source);
        release_com(errors);
    }
    release_com(result);
    return object;
}

// The IR front end's translation of a program, lowered and validated; false (reported) if it fails.
static bool build_ours(Paths& p, const char* what, const u32* code, u32 size, const ShaderInfo& info,
                       Built* b) {
    static IrShaderDesc desc; // desc.desc points into it
    if (!shader_translate_ir(code, size, info, p.target, p.ir, &desc, &b->ir_out)) {
        printf("FAIL shader graphics: %s: IR front end: %s\n", what, b->ir_out.error);
        return false;
    }
    char error[256] = {};
    if (!ir_verify(p.ir, error, sizeof(error))) {
        printf("FAIL shader graphics: %s: the IR does not verify: %s\n", what, error);
        return false;
    }
    if (!dxil_from_ir(p.lowering, p.ir, desc.desc, p.gpu.bypass ? DXIL_HASH_BYPASS : DXIL_HASH_RETAIL, &b->ir,
                      error, sizeof(error))) {
        printf("FAIL shader graphics: %s: lowering: %s\n", what, error);
        return false;
    }
    dxil_dump(what, b->ir);
    // dxil.dll validates (it ignores the hash: a bypass hash validates as well).
    return dxil_validate(p.validator, what, b->ir);
}

// Both translations of a program; false (reported) if either fails.
static bool build(Paths& p, const char* what, const u32* code, u32 size, const ShaderInfo& info, Built* b) {
    memset(b, 0, sizeof(*b));
    if (!shader_translate(code, size, info, p.target, &b->hlsl_out)) {
        printf("FAIL shader graphics: %s: HLSL translation: %s\n", what, b->hlsl_out.error);
        return false;
    }
    const wchar_t* pixel_profile = p.target.helper_lane_waves ? L"ps_6_7" : L"ps_6_6";
    b->dxc = dxc_compile(p, what, b->hlsl_out.hlsl.data, b->hlsl_out.hlsl.length,
                         info.stage == SHADER_VERTEX ? L"vs_6_6" : pixel_profile);
    if (!b->dxc)
        return false;
    if (!build_ours(p, what, code, size, info, b))
        return false;
    // What the pipeline is told must not depend on the path.
    const TranslatedShader &h = b->hlsl_out, &r = b->ir_out;
    bool same = h.vertex_element_mask == r.vertex_element_mask && h.vs_param_mask == r.vs_param_mask &&
                h.ps_attribute_mask == r.ps_attribute_mask && h.ps_mixed_mask == r.ps_mixed_mask &&
                h.ps_target_mask == r.ps_target_mask && h.ps_writes_depth == r.ps_writes_depth &&
                h.ps_discards == r.ps_discards &&
                memcmp(h.element_format, r.element_format, sizeof(h.element_format)) == 0;
    if (!same) {
        printf("FAIL shader graphics: %s: the translations tell the pipeline different things\n", what);
        return false;
    }
    return true;
}

// The signature parts of our container and DXC's, byte for byte.
static bool same_signatures(const char* what, const Built& b) {
    static const char* const k_parts[2] = {"ISG1", "OSG1"};
    bool ok = true;
    for (u32 i = 0; i < 2; i++) {
        const u8 *ours = nullptr, *theirs = nullptr;
        u32 ours_size = 0, theirs_size = 0;
        bool a = dxil_container_part(b.ir.data, b.ir.size, k_parts[i], &ours, &ours_size);
        bool c = dxil_container_part((const u8*)b.dxc->GetBufferPointer(), (u32)b.dxc->GetBufferSize(),
                                     k_parts[i], &theirs, &theirs_size);
        if (a != c || ours_size != theirs_size || (a && memcmp(ours, theirs, ours_size) != 0)) {
            printf("FAIL shader graphics: %s: %s differs from DXC's\n", what, k_parts[i]);
            ok = false;
        }
    }
    return ok;
}

static D3D12_SHADER_BYTECODE bytecode(const Built& b, bool ours) {
    if (ours)
        return {b.ir.data, b.ir.size};
    return {b.dxc->GetBufferPointer(), b.dxc->GetBufferSize()};
}

// The desktop input layout the translations ask for: e<i> : E<i> in the format of each element read.
static u32 input_layout(const ShaderInfo& vs, const TranslatedShader& t, D3D12_INPUT_ELEMENT_DESC* out) {
    u32 n = 0;
    for (u32 i = 0; i < vs.element_count; i++) {
        if (!(t.vertex_element_mask & (1u << i)))
            continue;
        out[n++] = {"E",
                    i,
                    (DXGI_FORMAT)t.element_format[i],
                    vs.elements[i].slot,
                    vs.elements[i].offset,
                    D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                    0};
    }
    return n;
}

#define DRAW_FLOATS (DRAW_MAX_TARGETS * DRAW_TARGET_SIZE * DRAW_TARGET_SIZE * 4)

// Draws a VS/PS pair in every pairing of the paths and compares each with the HLSL pair's result. The
// floats must agree to 1e-6 relative (both translations compute the same operations; DXC may reassociate
// fast-math expressions). With `every_drawn`, every value of the HLSL pair must be that or the clear value.
static void draw_pairs(Paths& p, const char* what, const ShaderInfo& vs_info, const Built& vs,
                       const Built& ps, DrawSetup setup, const f32* every_drawn = nullptr) {
    D3D12_INPUT_ELEMENT_DESC elements[SHADER_MAX_VERTEX_ELEMENTS];
    setup.element_count = input_layout(vs_info, vs.hlsl_out, elements);
    setup.elements = elements;
    static f32 reference[DRAW_FLOATS], result[DRAW_FLOATS];
    static f32 reference_depth[DRAW_TARGET_SIZE * DRAW_TARGET_SIZE],
        result_depth[DRAW_TARGET_SIZE * DRAW_TARGET_SIZE];
    static const char* const k_pairs[4] = {"DXC VS + DXC PS", "our VS + our PS", "our VS + DXC PS",
                                           "DXC VS + our PS"};
    static const bool k_ours[4][2] = {{false, false}, {true, true}, {true, false}, {false, true}};
    for (u32 k = 0; k < 4; k++) {
        char name[160];
        snprintf(name, sizeof(name), "%s: %s", what, k_pairs[k]);
        f32* pixels = k ? result : reference;
        f32* depth = k ? result_depth : reference_depth;
        memset(pixels, 0, sizeof(reference));
        memset(depth, 0, sizeof(reference_depth));
        if (!run_draw(p.gpu, name, setup, bytecode(vs, k_ours[k][0]), bytecode(ps, k_ours[k][1]), pixels,
                      depth)) {
            g_failures++;
            if (!k)
                return;
            continue;
        }
        if (!k)
            continue;
        u32 floats = setup.targets * DRAW_TARGET_SIZE * DRAW_TARGET_SIZE * 4;
        u32 wrong = 0;
        for (u32 i = 0; i < floats + (setup.depth ? DRAW_TARGET_SIZE * DRAW_TARGET_SIZE : 0); i++) {
            bool in_depth = i >= floats;
            f32 a = in_depth ? reference_depth[i - floats] : reference[i];
            f32 b = in_depth ? result_depth[i - floats] : result[i];
            if (a == b || fabsf(a - b) <= 1e-6f * fmaxf(1.0f, fabsf(a)))
                continue;
            if (wrong++ < 4) {
                u32 at = in_depth ? i - floats : i;
                u32 pixel = at / (in_depth ? 1 : 4) % (DRAW_TARGET_SIZE * DRAW_TARGET_SIZE);
                printf("FAIL shader graphics: %s: %s %u pixel (%u, %u)%s%c: %g, the HLSL pair %g\n", name,
                       in_depth ? "depth" : "target",
                       in_depth ? 0 : at / (DRAW_TARGET_SIZE * DRAW_TARGET_SIZE * 4),
                       pixel % DRAW_TARGET_SIZE, pixel / DRAW_TARGET_SIZE, in_depth ? "" : " .",
                       in_depth ? ' ' : "xyzw"[at % 4], b, a);
            }
        }
        if (wrong)
            g_failures++;
    }
    // The HLSL pair must draw something (a draw that writes nothing would agree anyway).
    u32 drawn = 0;
    for (u32 i = 0; i < setup.targets * DRAW_TARGET_SIZE * DRAW_TARGET_SIZE * 4; i++)
        drawn += reference[i] != DRAW_CLEAR;
    u32 unexpected = 0;
    for (u32 i = 0; every_drawn && i < setup.targets * DRAW_TARGET_SIZE * DRAW_TARGET_SIZE * 4; i++)
        unexpected += reference[i] != DRAW_CLEAR && reference[i] != *every_drawn;
    if (unexpected) {
        printf("FAIL shader graphics: %s: %u values aren't %g\n", what, unexpected, *every_drawn);
        g_failures++;
    }
    for (u32 i = 0; setup.depth && i < DRAW_TARGET_SIZE * DRAW_TARGET_SIZE; i++)
        drawn += reference_depth[i] != 1.0f;
    CHECK(drawn > 0);
}

// --- the cases ---------------------------------------------------------------------------------------

static ShaderInfo vertex_info(u32 user_sgprs) {
    ShaderInfo info = {};
    info.stage = SHADER_VERTEX;
    info.wave_size = 32;
    info.user_sgprs = (u8)user_sgprs;
    info.resource_heap_sgpr = info.sampler_heap_sgpr = NO_HEAP_SGPR;
    return info;
}

static ShaderInfo pixel_info(u32 input_addr, u32 wave_size) {
    ShaderInfo info = {};
    info.stage = SHADER_PIXEL;
    info.wave_size = (u8)wave_size;
    info.ps_input_addr = input_addr;
    info.resource_heap_sgpr = info.sampler_heap_sgpr = NO_HEAP_SGPR;
    return info;
}

#define PS_IN_PERSP_CENTER   (1u << 1)
#define PS_IN_PERSP_CENTROID (1u << 2)
#define PS_IN_LINEAR_CENTER  (1u << 5)
#define PS_IN_POS_X          (1u << 8)
#define PS_IN_POS_Y          (1u << 9)
#define PS_IN_FRONT_FACE     (1u << 12)
#define PS_IN_ANCILLARY      (1u << 13)

struct Vertex1 {
    f32 position[3];
    u32 color; // R8G8B8A8_UNORM
};

// Two triangles over the target, one facing away, with distinct values per vertex.
static const Vertex1 k_vertices1[6] = {
    {{-1.0f, -1.0f, 0.25f}, 0xff2040ffu}, {{1.0f, -1.0f, 0.5f}, 0x80ff1020u},
    {{-1.0f, 1.0f, 0.75f}, 0x4010ff80u},  {{1.0f, -1.0f, 0.5f}, 0x10204080u},
    {{-1.0f, 1.0f, 0.75f}, 0xc0a08060u},  {{1.0f, 1.0f, 0.3f}, 0x30c0e0f0u},
};
static const u32 k_dwords1[6] = {7, 1000, 123456, 3, 99, 65536};

struct VertexSpan {
    f32 position[3];
    u32 color;   // R8G8B8A8_UNORM
    f32 value;   // R32_FLOAT
    f32 padding; // in no element
};

static const VertexSpan k_vertices_span[6] = {
    {{-1.0f, -1.0f, 0.25f}, 0xff2040ffu, 0.5f, 3.0f}, {{1.0f, -1.0f, 0.5f}, 0x80ff1020u, -2.0f, 4.0f},
    {{-1.0f, 1.0f, 0.75f}, 0x4010ff80u, 8.0f, 5.0f},  {{1.0f, -1.0f, 0.5f}, 0x10204080u, 0.25f, 6.0f},
    {{-1.0f, 1.0f, 0.75f}, 0xc0a08060u, 1.5f, 7.0f},  {{1.0f, 1.0f, 0.3f}, 0x30c0e0f0u, -0.75f, 9.0f},
};

static const f32 k_positions2[6][2] = {
    {-1.0f, -1.0f}, {1.0f, -1.0f}, {-1.0f, 1.0f}, {1.0f, -1.0f}, {-1.0f, 1.0f}, {0.6f, 0.9f},
};

// Three corners of a rectangle (the rectangle list case: the geometry shader adds the fourth).
static const Vertex1 k_rect[3] = {
    {{-0.75f, -0.5f, 0.5f}, 0xff0000ffu},
    {{0.5f, -0.5f, 0.5f}, 0x00ff00ffu},
    {{-0.75f, 0.75f, 0.5f}, 0x0000ffffu},
};

static void test_pair1(Paths& p, Built& vs1) {
    Built ps1;
    ShaderInfo info = pixel_info(PS_IN_PERSP_CENTER | PS_IN_POS_X | PS_IN_POS_Y | PS_IN_FRONT_FACE, 64);
    bool ok = build(p, "ps1", k_ps1, sizeof(k_ps1), info, &ps1);
    CHECK(ok);
    if (ok) {
        CHECK(same_signatures("ps1", ps1));
        ShaderInfo vs_info = vertex_info(12);
        vs_info.element_count = 3;
        vs_info.elements[0] = {0, 0, DXGI_FORMAT_R32G32B32_FLOAT};
        vs_info.elements[1] = {0, 12, DXGI_FORMAT_R8G8B8A8_UNORM};
        vs_info.elements[2] = {1, 0, DXGI_FORMAT_R32_UINT};
        static const u32 k_user[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0x3f400000u /* 0.75 */, 0, 0, 0};
        DrawSetup d = {};
        d.vertices[0] = k_vertices1;
        d.vertex_bytes[0] = sizeof(k_vertices1);
        d.strides[0] = sizeof(Vertex1);
        d.vertices[1] = k_dwords1;
        d.vertex_bytes[1] = sizeof(k_dwords1);
        d.strides[1] = 4;
        d.vertex_count = 6;
        d.instance_count = 2;
        d.constants = k_user;
        d.constant_count = 12;
        d.targets = 2;
        draw_pairs(p, "vs1 + ps1", vs_info, vs1, ps1, d);

        // The descriptors from one load: each fetch reads its own slot's element (the raw dword from
        // slot 1, not slot 0's position).
        Built vs1x8;
        bool loaded = build(p, "vs1x8", k_vs1x8, sizeof(k_vs1x8), vs_info, &vs1x8);
        CHECK(loaded);
        if (loaded) {
            CHECK(same_signatures("vs1x8", vs1x8));
            for (u32 k = 0; k < 2; k++) {
                const TranslatedShader& o = k ? vs1x8.ir_out : vs1x8.hlsl_out;
                CHECK(o.vertex_element_mask == 7 && o.element_format[0] == DXGI_FORMAT_R32G32B32_FLOAT &&
                      o.element_format[1] == DXGI_FORMAT_R8G8B8A8_UNORM &&
                      o.element_format[2] == DXGI_FORMAT_R32_UINT);
            }
            draw_pairs(p, "vs1x8 + ps1", vs_info, vs1x8, ps1, d);
            built_release(vs1x8);
        }
        // A raw fetch across two elements: the element holding its first dword is read as four dwords,
        // the next element's bytes included (the input assembler reads them as they are).
        Built vs1raw;
        bool raw = build(p, "vs1raw", k_vs1raw, sizeof(k_vs1raw), vs_info, &vs1raw);
        CHECK(raw);
        if (raw) {
            CHECK(same_signatures("vs1raw", vs1raw));
            for (u32 k = 0; k < 2; k++) {
                const TranslatedShader& o = k ? vs1raw.ir_out : vs1raw.hlsl_out;
                CHECK(o.vertex_element_mask == 5 && o.element_format[0] == DXGI_FORMAT_R32G32B32A32_UINT &&
                      o.element_format[2] == DXGI_FORMAT_R32_UINT);
            }
            draw_pairs(p, "vs1raw + ps1", vs_info, vs1raw, ps1, d);
            built_release(vs1raw);
        }
        // Raw fetches that widen an element over one fetched formatted and over padding, and one that goes
        // on past its first element's four dwords into the next.
        ShaderInfo span_info = vertex_info(12);
        span_info.element_count = 3;
        span_info.elements[0] = {0, 0, DXGI_FORMAT_R32G32B32_FLOAT};
        span_info.elements[1] = {0, 12, DXGI_FORMAT_R8G8B8A8_UNORM};
        span_info.elements[2] = {0, 16, DXGI_FORMAT_R32_FLOAT};
        Built vs1span;
        bool placed = build(p, "vs1span", k_vs1span, sizeof(k_vs1span), span_info, &vs1span);
        CHECK(placed);
        if (placed) {
            CHECK(same_signatures("vs1span", vs1span));
            for (u32 k = 0; k < 2; k++) {
                const TranslatedShader& o = k ? vs1span.ir_out : vs1span.hlsl_out;
                CHECK(o.vertex_element_mask == 7 && o.element_format[0] == DXGI_FORMAT_R32G32B32A32_UINT &&
                      o.element_format[1] == DXGI_FORMAT_R8G8B8A8_UNORM &&
                      o.element_format[2] == DXGI_FORMAT_R32G32_UINT);
            }
            DrawSetup ds = d;
            ds.vertices[0] = k_vertices_span;
            ds.vertex_bytes[0] = sizeof(k_vertices_span);
            ds.strides[0] = sizeof(VertexSpan);
            draw_pairs(p, "vs1span + ps1", span_info, vs1span, ps1, ds);
            built_release(vs1span);
        }

        // A rectangle list: our VS or DXC's into the geometry shader DXC compiles for them.
        IDxcBlob* gs = dxc_compile(p, "rect gs", k_rect_gs, sizeof(k_rect_gs) - 1, L"gs_6_6");
        CHECK(gs != nullptr);
        if (gs) {
            d.gs = {gs->GetBufferPointer(), gs->GetBufferSize()};
            d.vertices[0] = k_rect;
            d.vertex_bytes[0] = sizeof(k_rect);
            d.vertex_count = 3;
            d.instance_count = 1;
            draw_pairs(p, "vs1 + rect gs + ps1", vs_info, vs1, ps1, d);
        }
        release_com(gs);
    }
    built_release(ps1);
}

// Linked attributes with placeholders (VS2B, PS2), and clip and cull distances (VS2 with a pixel shader that
// reads no attribute: a pixel shader's inputs don't declare the distances, so a vertex shader that packs
// them before its parameters doesn't link with one that reads parameters, on either path).
static void test_pair2(Paths& p) {
    ShaderInfo vs_info = vertex_info(0);
    vs_info.element_count = 1;
    vs_info.elements[0] = {0, 0, DXGI_FORMAT_R32G32_FLOAT};
    ShaderInfo ps_info = pixel_info(PS_IN_PERSP_CENTROID | PS_IN_LINEAR_CENTER, 64);
    ps_info.ps_input_param[0] = 3; // attribute 0 reads export 2
    ps_info.ps_input_param[1] = 4; // attribute 1 reads export 3
    DrawSetup d = {};
    d.vertices[0] = k_positions2;
    d.vertex_bytes[0] = sizeof(k_positions2);
    d.strides[0] = 8;
    d.vertex_count = 6;
    d.targets = 1;
    d.depth = true;
    Built vs2, vs2b, ps2, ps5;
    bool ok = build(p, "vs2b", k_vs2b, sizeof(k_vs2b), vs_info, &vs2b) &&
              build(p, "ps2", k_ps2, sizeof(k_ps2), ps_info, &ps2);
    CHECK(ok);
    if (ok) {
        CHECK(same_signatures("vs2b", vs2b));
        CHECK(same_signatures("ps2", ps2));
        draw_pairs(p, "vs2b + ps2", vs_info, vs2b, ps2, d);
    }
    vs_info.vs_out_cntl = VS2_OUT_CNTL;
    ok = build(p, "vs2", k_vs2, sizeof(k_vs2), vs_info, &vs2) &&
         build(p, "ps5", k_ps5, sizeof(k_ps5),
               pixel_info(PS_IN_POS_X | PS_IN_POS_Y | (1u << 10) | (1u << 11), 32), &ps5);
    CHECK(ok);
    if (ok) {
        CHECK(same_signatures("vs2", vs2));
        CHECK(same_signatures("ps5", ps5));
        d.depth = false;
        draw_pairs(p, "vs2 + ps5", vs_info, vs2, ps5, d);
    }
    Built vs2c;
    bool ok2c = ok && build(p, "vs2c", k_vs2c, sizeof(k_vs2c), vs_info, &vs2c);
    CHECK(ok2c || !ok);
    if (ok2c) {
        CHECK(same_signatures("vs2c", vs2c));
        // P0..P3 precede SV_ClipDistance/SV_CullDistance, so VS2C links with PS2 (which reads P2/P3).
        d.depth = true;
        draw_pairs(p, "vs2c + ps2", vs_info, vs2c, ps2, d);
        d.depth = false;
        built_release(vs2c);
    }
    // VS2 where PA_CL_VS_OUT_CNTL enables nothing: pos1 is dropped on both paths, nothing clips.
    Built vs2u;
    vs_info.vs_out_cntl = 0;
    bool unplaced = ok && build(p, "vs2 unplaced", k_vs2, sizeof(k_vs2), vs_info, &vs2u);
    CHECK(unplaced || !ok);
    if (unplaced) {
        CHECK(same_signatures("vs2 unplaced", vs2u));
        CHECK(vs2u.hlsl_out.hlsl.data && !strstr(vs2u.hlsl_out.hlsl.data, "SV_ClipDistance"));
        draw_pairs(p, "vs2 unplaced + ps5", vs_info, vs2u, ps5, d);
        built_release(vs2u);
    }
    built_release(vs2);
    built_release(vs2b);
    built_release(ps2);
    built_release(ps5);
}

static void test_pair3(Paths& p, Built& vs1) {
    ShaderInfo vs_info = vertex_info(0);
    vs_info.element_count = 1;
    vs_info.elements[0] = {0, 0, DXGI_FORMAT_R32G32_FLOAT};
    Built vs3, ps3, ps4, ps8, ps10;
    bool ok = build(p, "vs3", k_vs3, sizeof(k_vs3), vs_info, &vs3) &&
              build(p, "ps3", k_ps3, sizeof(k_ps3), pixel_info(PS_IN_PERSP_CENTER, 64), &ps3);
    CHECK(ok);
    if (ok) {
        CHECK(same_signatures("vs3", vs3));
        CHECK(same_signatures("ps3", ps3));
        DrawSetup d = {};
        d.vertices[0] = k_positions2;
        d.vertex_bytes[0] = sizeof(k_positions2);
        d.strides[0] = 8;
        d.vertex_count = 6;
        d.targets = 2;
        draw_pairs(p, "vs3 + ps3", vs_info, vs3, ps3, d);
    }
    ok = build(p, "ps4", k_ps4, sizeof(k_ps4), pixel_info(PS_IN_PERSP_CENTER, 64), &ps4);
    CHECK(ok);
    if (ok) {
        CHECK(same_signatures("ps4", ps4));
        ShaderInfo vs1_info = vertex_info(12);
        vs1_info.element_count = 3;
        vs1_info.elements[0] = {0, 0, DXGI_FORMAT_R32G32B32_FLOAT};
        vs1_info.elements[1] = {0, 12, DXGI_FORMAT_R8G8B8A8_UNORM};
        vs1_info.elements[2] = {1, 0, DXGI_FORMAT_R32_UINT};
        DrawSetup d = {};
        d.vertices[0] = k_vertices1;
        d.vertex_bytes[0] = sizeof(k_vertices1);
        d.strides[0] = sizeof(Vertex1);
        d.vertices[1] = k_dwords1;
        d.vertex_bytes[1] = sizeof(k_dwords1);
        d.strides[1] = 4;
        d.vertex_count = 6;
        static const u32 k_user[12] = {};
        d.constants = k_user;
        d.constant_count = 12;
        d.targets = 1;
        draw_pairs(p, "vs1 + ps4", vs1_info, vs1, ps4, d);
        // Compare the two-step WQM reduction with the HLSL expansion including helper lanes.
        D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL_6_7};
        if (SUCCEEDED(p.gpu.device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
            sm.HighestShaderModel >= D3D_SHADER_MODEL_6_7) {
            Built helpers{};
            p.target.helper_lane_waves = true;
            bool built = build(p, "ps4_helpers", k_ps4, sizeof(k_ps4), pixel_info(PS_IN_PERSP_CENTER, 64),
                               &helpers);
            CHECK(built);
            if (built)
                draw_pairs(p, "vs1 + ps4 helpers", vs1_info, vs1, helpers, d);
            built_release(helpers);
            p.target.helper_lane_waves = false;
        }
    }
    ok = build(p, "ps8", k_ps8, sizeof(k_ps8), pixel_info(PS_IN_PERSP_CENTER | PS_IN_POS_X | PS_IN_POS_Y, 64),
               &ps8) &&
         build(p, "ps10", k_ps10, sizeof(k_ps10),
               pixel_info(PS_IN_PERSP_CENTER | PS_IN_POS_X | PS_IN_POS_Y, 32), &ps10);
    CHECK(ok);
    if (ok) {
        CHECK(same_signatures("ps8", ps8));
        ShaderInfo vs1_info = vertex_info(12);
        vs1_info.element_count = 3;
        vs1_info.elements[0] = {0, 0, DXGI_FORMAT_R32G32B32_FLOAT};
        vs1_info.elements[1] = {0, 12, DXGI_FORMAT_R8G8B8A8_UNORM};
        vs1_info.elements[2] = {1, 0, DXGI_FORMAT_R32_UINT};
        DrawSetup d = {};
        d.vertices[0] = k_vertices1;
        d.vertex_bytes[0] = sizeof(k_vertices1);
        d.strides[0] = sizeof(Vertex1);
        d.vertices[1] = k_dwords1;
        d.vertex_bytes[1] = sizeof(k_dwords1);
        d.strides[1] = 4;
        d.vertex_count = 6;
        static const u32 k_user[12] = {};
        d.constants = k_user;
        d.constant_count = 12;
        d.targets = 1;
        draw_pairs(p, "vs1 + ps8", vs1_info, vs1, ps8, d);
        static const f32 k_one = 1.0f;
        draw_pairs(p, "vs1 + ps10", vs1_info, vs1, ps10, d, &k_one);
    }
    built_release(vs3);
    built_release(ps3);
    built_release(ps4);
    built_release(ps8);
    built_release(ps10);
}

struct Vertex4 {
    f32 position[2];
    u32 color; // B8G8R8A8_UNORM
};

static const Vertex4 k_vertices4[6] = {
    {{-1.0f, -1.0f}, 0xff2040ffu}, {{1.0f, -1.0f}, 0x80ff1020u}, {{-1.0f, 1.0f}, 0x4010ff80u},
    {{1.0f, -1.0f}, 0x10204080u},  {{-1.0f, 1.0f}, 0xc0a08060u}, {{0.8f, 1.0f}, 0x30c0e0f0u},
};

// The fetch subroutine, flat_remap on both sides, sample interpolation, coverage, the fixed-point position;
// and a pixel shader without outputs over a depth target.
static void test_pair4(Paths& p) {
    ShaderInfo vs_info = vertex_info(0);
    vs_info.element_count = 2;
    vs_info.elements[0] = {0, 0, DXGI_FORMAT_R32G32_FLOAT};
    vs_info.elements[1] = {0, 8, DXGI_FORMAT_B8G8R8A8_UNORM};
    vs_info.fetch_vgpr[0] = 4;
    vs_info.fetch_components[0] = 4;
    vs_info.fetch_vgpr[1] = 8;
    vs_info.fetch_components[1] = 4;
    vs_info.flat_remap[0] = 2; // export 0 also as export 1
    ShaderInfo ps_info = pixel_info(1u << 0 | PS_IN_PERSP_CENTER | 1u << 14 | 1u << 15, 64);
    ps_info.flat_remap[0] = 2; // flat reads of attribute 0 read attribute 1
    DrawSetup d = {};
    d.vertices[0] = k_vertices4;
    d.vertex_bytes[0] = sizeof(k_vertices4);
    d.strides[0] = sizeof(Vertex4);
    d.vertex_count = 6;
    d.targets = 2;
    Built vs4, ps6, ps7;
    bool ok = build(p, "vs4", k_vs4, sizeof(k_vs4), vs_info, &vs4) &&
              build(p, "ps6", k_ps6, sizeof(k_ps6), ps_info, &ps6);
    CHECK(ok);
    if (ok) {
        CHECK(same_signatures("vs4", vs4));
        CHECK(same_signatures("ps6", ps6));
        draw_pairs(p, "vs4 + ps6", vs_info, vs4, ps6, d);
    }
    // Two PS attribute slots mapped to the same VS export (ps_input_param) must deduplicate into one P0
    // signature element (using mixed barycentric interpolation) instead of emitting duplicate P0 semantics.
    ShaderInfo ps_dup_info = ps_info;
    ps_dup_info.ps_input_param[0] = 1;
    ps_dup_info.ps_input_param[1] = 1;
    ps_dup_info.ps_input_param[2] = 3;
    Built ps6_dup;
    if (ok && build(p, "ps6 dup param", k_ps6, sizeof(k_ps6), ps_dup_info, &ps6_dup)) {
        CHECK(same_signatures("ps6 dup param", ps6_dup));
        draw_pairs(p, "vs4 + ps6 dup param", vs_info, vs4, ps6_dup, d);
        built_release(ps6_dup);
    } else if (ok) {
        CHECK(false);
    }
    ok = ok && build(p, "ps7", k_ps7, sizeof(k_ps7), pixel_info(PS_IN_POS_X, 32), &ps7);
    CHECK(ok);
    if (ok) {
        CHECK(same_signatures("ps7", ps7));
        d.targets = 0;
        d.depth = true;
        draw_pairs(p, "vs4 + ps7", vs_info, vs4, ps7, d);
    }
    built_release(vs4);
    built_release(ps6);
    built_release(ps7);
}

static void test_numeric_mbcnt(Paths& p, const ShaderInfo& vs_info, const Built& vs) {
    // Export both the lane index and the numeric-mask result. Counting prior *active* lanes is
    // incorrect here: mask 1 has just one set bit, independent of which fragments are active.
    const u32 code[] = {
        0xd7650008, 0x020100c1, // v_mbcnt_lo_u32_b32 v8, -1, 0
        0xd7660008, 0x020210c1, // v_mbcnt_hi_u32_b32 v8, -1, v8
        0xd7650009, 0x02010081, // v_mbcnt_lo_u32_b32 v9, 1, 0
        0xd766000a, 0x02010081, // v_mbcnt_hi_u32_b32 v10, 1, 0
        0x7e100d08, 0x7e120d09, 0x7e140d0a, // v_cvt_f32_u32
        0xf800180f, 0x0a0a0908, // exp mrt0, v8, v9, v10, v10 done vm
        0xbf810000,
    };
    Built ps;
    if (build(p, "numeric mbcnt", code, sizeof(code), pixel_info(0, 64), &ps)) {
        D3D12_INPUT_ELEMENT_DESC elements[SHADER_MAX_VERTEX_ELEMENTS];
        DrawSetup d = {};
        d.element_count = input_layout(vs_info, vs.hlsl_out, elements);
        d.elements = elements;
        d.vertices[0] = k_vertices1;
        d.vertex_bytes[0] = sizeof(k_vertices1);
        d.strides[0] = sizeof(Vertex1);
        d.vertices[1] = k_dwords1;
        d.vertex_bytes[1] = sizeof(k_dwords1);
        d.strides[1] = 4;
        d.vertex_count = 6;
        d.targets = 1;
        static const u32 user[12] = {};
        d.constants = user;
        d.constant_count = ARRAY_COUNT(user);
        for (u32 ir = 0; ir < 2; ir++) {
            f32 pixels[DRAW_TARGET_SIZE * DRAW_TARGET_SIZE * 4];
            bool ran = run_draw(p.gpu, "numeric mbcnt", d, bytecode(vs, false), bytecode(ps, ir), pixels,
                                nullptr);
            CHECK(ran);
            u32 seen = 0, wrong = 0;
            for (u32 i = 0; ran && i < ARRAY_COUNT(pixels); i += 4) {
                f32 lane = pixels[i];
                if (lane == DRAW_CLEAR)
                    continue;
                seen += lane >= 2.0f;
                wrong += pixels[i + 1] != (lane > 0.0f ? 1.0f : 0.0f) ||
                         pixels[i + 2] != (lane > 32.0f ? 1.0f : 0.0f);
            }
            if (wrong)
                printf("numeric mbcnt: %s gave %u fragments the wrong count\n", ir ? "IR" : "HLSL", wrong);
            CHECK(seen > 0 && wrong == 0);
        }
    } else {
        CHECK(false);
    }
    built_release(ps);
}

// A geometry pipeline: the ES's items reach the geometry shader, its ring the pixel shader.
static void test_geometry(Paths& p) {
    ShaderInfo es_info = vertex_info(12);
    es_info.wave_size = 64;
    es_info.user_sgpr_first = 8;
    es_info.es_item_dwords = 8;
    ShaderInfo gs_info = es_info;
    gs_info.stage = SHADER_GEOMETRY;
    gs_info.gs_input_vertices = 3;
    gs_info.gs_output_topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    gs_info.gs_vertex_dwords = 12;
    gs_info.gs_max_vertices = 3;
    gs_info.gs_lane_dwords = 36;
    gs_info.gs_position_reg = 1;
    gs_info.gs_param_reg[0] = 2;
    gs_info.gs_param_reg[1] = gs_info.gs_layer_reg = 3;
    ShaderInfo ps_info = pixel_info(PS_IN_PERSP_CENTER | PS_IN_ANCILLARY, 64);
    ps_info.ps_layer_param = 2;
    Built es = {}, gs = {}, ps = {};
    bool ok = build_ours(p, "es1", k_es1, sizeof(k_es1), es_info, &es) &&
              build_ours(p, "gs1", k_gs1, sizeof(k_gs1), gs_info, &gs) &&
              build_ours(p, "ps9", k_ps9, sizeof(k_ps9), ps_info, &ps);
    CHECK(ok);
    if (ok) {
        // The user data image starts at s8: s16 is its dword 8.
        static const u32 k_user[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0x3f400000u /* 0.75 */, 0, 0, 0};
        DrawSetup d = {};
        d.vertex_count = 3;
        d.instance_count = 2;
        d.constants = k_user;
        d.constant_count = 12;
        d.targets = 1;
        d.gs = bytecode(gs, true);
        static f32 pixels[DRAW_FLOATS];
        ok = run_draw(p.gpu, "es1 + gs1 + ps9", d, bytecode(es, true), bytecode(ps, true), pixels, nullptr);
        CHECK(ok);
        u32 wrong = 0;
        for (u32 i = 0; ok && i < DRAW_TARGET_SIZE * DRAW_TARGET_SIZE; i++) {
            // Vertices 1 and 2 are two targets away from vertex 0 (bottom left), right and up.
            f32 right = (i % DRAW_TARGET_SIZE + 0.5f) / DRAW_TARGET_SIZE;
            f32 up = 1.0f - (i / DRAW_TARGET_SIZE + 0.5f) / DRAW_TARGET_SIZE;
            f32 expected[4] = {right / 2 + up, 1.0f, 0.75f, 0.0f}; // the last instance's
            for (u32 c = 0; c < 4; c++)
                wrong += !(fabsf(pixels[i * 4 + c] - expected[c]) <= 1e-3f);
        }
        if (wrong)
            printf(
                "FAIL shader graphics: geometry pipeline: %u values wrong; the first pixel is %g %g %g %g\n",
                wrong, pixels[0], pixels[1], pixels[2], pixels[3]);
        CHECK(wrong == 0);
    }
    built_release(es);
    built_release(gs);
    built_release(ps);
}

void test_shader_graphics() {
    Paths p = {};
    p.target = {32, 32};
    const char* why = nullptr;
    if (!gpu_init(p.gpu, &why)) {
        printf("skip shader graphics: %s\n", why);
        gpu_release(p.gpu);
        return;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 o3 = {};
    if (FAILED(p.gpu.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &o3, sizeof(o3))) ||
        !o3.BarycentricsSupported) {
        printf("skip shader graphics: no barycentrics\n");
        gpu_release(p.gpu);
        return;
    }
    p.target.native_16bit = p.gpu.native16;
    DxcCreateInstanceProc create_compiler = dxc_entry(L"dxcompiler.dll");
    DxcCreateInstanceProc create_validator = dxc_entry(L"dxil.dll");
    if (!create_compiler || !create_validator ||
        FAILED(create_compiler(CLSID_DxcCompiler, IID_PPV_ARGS(&p.compiler))) ||
        FAILED(create_validator(CLSID_DxcValidator, IID_PPV_ARGS(&p.validator)))) {
        printf("skip shader graphics: dxcompiler.dll or dxil.dll missing\n");
        release_com(p.compiler);
        release_com(p.validator);
        gpu_release(p.gpu);
        return;
    }
    rdna_init();
    p.ir = ir_create();
    p.lowering = dxil_lowering_create();
    int before = g_failures;

    ShaderInfo vs_info = vertex_info(12);
    vs_info.element_count = 3;
    vs_info.elements[0] = {0, 0, DXGI_FORMAT_R32G32B32_FLOAT};
    vs_info.elements[1] = {0, 12, DXGI_FORMAT_R8G8B8A8_UNORM};
    vs_info.elements[2] = {1, 0, DXGI_FORMAT_R32_UINT};
    Built vs1;
    bool ok = build(p, "vs1", k_vs1, sizeof(k_vs1), vs_info, &vs1);
    CHECK(ok);
    if (ok) {
        CHECK(same_signatures("vs1", vs1));
        test_pair1(p, vs1);
        test_pair3(p, vs1);
        test_numeric_mbcnt(p, vs_info, vs1);
    }
    built_release(vs1);
    test_pair2(p);
    test_pair4(p);
    test_geometry(p);

    printf("shader graphics: %s\n", g_failures == before ? "every pairing draws as the HLSL pair" : "FAILED");
    dxil_lowering_destroy(p.lowering);
    ir_destroy(p.ir);
    release_com(p.validator);
    release_com(p.compiler);
    gpu_release(p.gpu);
}
