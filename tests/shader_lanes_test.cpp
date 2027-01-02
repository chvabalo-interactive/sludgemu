// Shader translation on the GPU: console wave64 compute programs (assembled from the RDNA 2 source in
// the comments) are translated, compiled and run on the desktop device, and what they store is checked
// against what the console computes. Covers the lane mapping of wave64 programs onto desktop waves
// (see shader/translate.h): cross-lane reads and writes across the halves, whole-mask queries, masks
// written as data, DPP row masks, LDS append and atomics, 16-bit three-operand minimum, maximum and
// median, spill VGPRs reused for ordinary values, console wave numbering in groups of several waves,
// 64-bit bit reverses, three-XOR swaps of masks with data, a descriptor dword copied where a loop ends. And
// control flow as the translator structures it: EXEC skip-overs, if/else on EXEC, scalar loops,
// waterfall loops, loops lanes leave one by one, jumps out of several loops, and the dispatcher that
// takes the graphs it can't structure; random graphs of scalar jumps against a walk on the CPU. And the
// lanes outside EXEC: which writes keep them (a later read sees them) and which write every lane. And
// random ALU code of every encoding, where the two translations check each other. And ray tracing, which
// runs against an empty acceleration structure.
//
// Every program runs through both translations: HLSL compiled by DXC, and the IR front end lowered to
// DXIL directly (validated by dxil.dll); see run_program. Skipped without a D3D12 device that runs waves
// of 32 lanes.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include <d3d12.h>
#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "dxil_test_gpu.h"
#include "hle/d3d12/descriptor_shadow.h"
#include "shader/dxil/dxil_from_ir.h"
#include "shader/rdna.h"
#include "shader/translate.h"
#include "shader/translate_ir.h"
#include "test.h"

// Program A: one console wave of 64 lanes. Stores 16 regions of 64 dwords (one per lane, at lane * 4
// plus 256 * region) through a root UAV whose address is in s[0:1].
static const u32 k_lanes_program[] = {
    0xbe8203c1,             // s_mov_b32 s2, -1
    0xbe830380,             // s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // v_lshlrev_b32_e32 v2, 2, v1
    0x16060283,             // v_mul_u32_u24_e32 v3, 3, v1
    0xe0701000, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen
    0xd7600004, 0x02017f03, // v_readlane_b32 s4, v3, 63
    0xd7600005, 0x02014103, // v_readlane_b32 s5, v3, 32
    0x7e080204,             // v_mov_b32_e32 v4, s4
    0xe0701100, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:256
    0x7e080205,             // v_mov_b32_e32 v4, s5
    0xe0701200, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:512
    0xbe880481,             // s_mov_b64 s[8:9], 1
    0xbe8a2408,             // s_and_saveexec_b64 s[10:11], s[8:9]
    0xd7600007, 0x02017f03, // v_readlane_b32 s7, v3, 63
    0xbefe040a,             // s_mov_b64 exec, s[10:11]
    0x7e080207,             // v_mov_b32_e32 v4, s7
    0xe0701300, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:768
    0x7d8802a8,             // v_cmp_gt_u32_e32 vcc, 40, v1
    0xbe8c106a,             // s_bcnt1_i32_b64 s12, vcc
    0x7d8202a4,             // v_cmp_lt_u32_e32 vcc, 36, v1
    0xbe8d146a,             // s_ff1_i32_b64 s13, vcc
    0x7e08020c,             // v_mov_b32_e32 v4, s12
    0xe0701400, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:1024
    0x7e08020d,             // v_mov_b32_e32 v4, s13
    0xe0701500, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:1280
    0x4a0802ff, 0x000003e8, // v_add_nc_u32_e32 v4, 0x3e8, v1
    0x92fe80a0,             // s_bfm_b64 exec, 32, 0
    0xe0701600, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:1536
    0xbefe04c1,             // s_mov_b64 exec, -1
    0xbefe0391,             // s_mov_b32 exec_lo, 17
    0xbeff0391,             // s_mov_b32 exec_hi, 17
    0xe0701700, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen offset:1792
    0xbefe04c1,             // s_mov_b64 exec, -1
    0x7e0a0280,             // v_mov_b32_e32 v5, 0
    0xbefe0480,             // s_mov_b64 exec, 0
    0xd7610005, 0x02015004, // v_writelane_b32 v5, s4, 40
    0xbefe04c1,             // s_mov_b64 exec, -1
    0xe0701800, 0x80000502, // buffer_store_dword v5, v2, s[0:3], 0 offen offset:2048
    0x92fea188,             // s_bfm_b64 exec, 8, 33
    0x7e1c0503,             // v_readfirstlane_b32 s14, v3
    0xbefe04c1,             // s_mov_b64 exec, -1
    0x7e08020e,             // v_mov_b32_e32 v4, s14
    0xe0701900, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:2304
    0x7e0c0301,             // v_mov_b32_e32 v6, v1
    0x4a0c02fa, 0xcf011101, // v_add_nc_u32_dpp v6, v1, v1 row_shr:1 row_mask:0xc bank_mask:0xf
    0xe0701a00, 0x80000602, // buffer_store_dword v6, v2, s[0:3], 0 offen offset:2560
    0x4c1002bf,             // v_sub_nc_u32_e32 v8, 63, v1
    0x34101082,             // v_lshlrev_b32_e32 v8, 2, v8
    0xdacc0000, 0x09000308, // ds_bpermute_b32 v9, v8, v3
    0xe0701b00, 0x80000902, // buffer_store_dword v9, v2, s[0:3], 0 offen offset:2816
    0xbefe03ff, 0x0000ffff, // s_mov_b32 exec_lo, 0xffff
    0xbeff03ff, 0x0000ff00, // s_mov_b32 exec_hi, 0xff00
    0xd765000a, 0x0201007e, // v_mbcnt_lo_u32_b32 v10, exec_lo, 0
    0xd766000a, 0x0202147f, // v_mbcnt_hi_u32_b32 v10, exec_hi, v10
    0xe0701c00, 0x80000a02, // buffer_store_dword v10, v2, s[0:3], 0 offen offset:3072
    0xbefe04c1,             // s_mov_b64 exec, -1
    0xb06a0060,             // s_movk_i32 vcc_lo, 0x60
    0xbeeb0387,             // s_mov_b32 vcc_hi, 7
    0x800f6b6a,             // s_add_u32 s15, vcc_lo, vcc_hi
    0x7e08020f,             // v_mov_b32_e32 v4, s15
    0xe0701d00, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:3328
    0xbefc0380,             // s_mov_b32 m0, 0
    0x7e1602ff, 0x00000064, // v_mov_b32_e32 v11, 0x64
    0x7e1a0280,             // v_mov_b32_e32 v13, 0
    0xd8340000, 0x00000b0d, // ds_write_b32 v13, v11
    0xbefe03ff, 0x000003ff, // s_mov_b32 exec_lo, 0x3ff
    0xbeff03ff, 0x0ffc0000, // s_mov_b32 exec_hi, 0xffc0000
    0xd8f80000, 0x0c000000, // ds_append v12
    0xe0701e00, 0x80000c02, // buffer_store_dword v12, v2, s[0:3], 0 offen offset:3584
    0xbefe04c1,             // s_mov_b64 exec, -1
    0xb010002d,             // s_movk_i32 s16, 0x2d
    0xd7600011, 0x02002103, // v_readlane_b32 s17, v3, s16
    0x7e080211,             // v_mov_b32_e32 v4, s17
    0xe0701f00, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:3840
    0xbf810000,             // s_endpgm
};
// Program B: stores thread ID + 1000 * (lane 0's thread ID) at thread ID * 4. Run in groups that hold
// more than one console wave.
static const u32 k_waves_program[] = {
    0xbe8203c1,                         // s_mov_b32 s2, -1
    0xbe830380,                         // s_mov_b32 s3, 0
    0x34040082,                         // v_lshlrev_b32_e32 v2, 2, v0
    0xd7600004, 0x02010100,             // v_readlane_b32 s4, v0, 0
    0xd50b0003, 0x0201fe04, 0x000003e8, // v_mul_u32_u24_e64 v3, s4, 0x3e8
    0x4a060103,                         // v_add_nc_u32_e32 v3, v3, v0
    0xe0701000, 0x80000302,             // buffer_store_dword v3, v2, s[0:3], 0 offen
    0xbf810000,                         // s_endpgm
};

// Program C: one console wave of 64 lanes, regions as in program A. Masks read as data by scalar
// instructions that name them as their destination, data written to EXEC by a 64-bit shift (and its
// SCC), a uniform boolean changed by s_addk and used as a mask, a mask joined with data and kept by a
// conditional move.
static const u32 k_forms_program[] = {
    0xbe8203c1,             // s_mov_b32 s2, -1
    0xbe830380,             // s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // v_lshlrev_b32_e32 v2, 2, v1
    0xd4c4000a, 0x02020284, // v_cmp_gt_u32_e64 s[10:11], 4, v1
    0xb48a000f,             // s_cmpk_eq_u32 s10, 0xf
    0x850c8987,             // s_cselect_b32 s12, 7, 9
    0xd5010004, 0x00290280, // v_cndmask_b32_e64 v4, 0, 1, s[10:11]
    0xe0701000, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen
    0x7e08020c,             // v_mov_b32_e32 v4, s12
    0xe0701100, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:256
    0xbf068080,             // s_cmp_eq_u32 0, 0
    0x859480c1,             // s_cselect_b64 s[20:21], -1, 0
    0xb7940006,             // s_addk_i32 s20, 0x6
    0xbe962414,             // s_and_saveexec_b64 s[22:23], s[20:21]
    0xe0701200, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen offset:512
    0xbefe04c1,             // s_mov_b64 exec, -1
    0xbe9803a1,             // s_mov_b32 s24, 33
    0x8ffe1883,             // s_lshl_b64 exec, 3, s24
    0x85198d8b,             // s_cselect_b32 s25, 11, 13
    0xe0701300, 0x80000102, // buffer_store_dword v1, v2, s[0:3], 0 offen offset:768
    0xbefe04c1,             // s_mov_b64 exec, -1
    0x7e080219,             // v_mov_b32_e32 v4, s25
    0xe0701400, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:1024
    0xbe9e0381,             // s_mov_b32 s30, 1
    0xbf06801e,             // s_cmp_eq_u32 s30, 0
    0xbf850003,             // s_cbranch_scc1 3 (to the s_movk)
    0xd4c4001a, 0x02020284, // v_cmp_gt_u32_e64 s[26:27], 4, v1
    0xbf820002,             // s_branch 2 (past the s_movk)
    0xb01a0055,             // s_movk_i32 s26, 0x55
    0xb01b0000,             // s_movk_i32 s27, 0x0
    0xbf06821e,             // s_cmp_eq_u32 s30, 2
    0xbe9a051e,             // s_cmov_b32 s26, s30
    0x7e08021a,             // v_mov_b32_e32 v4, s26
    0xe0701500, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:1280
    0xbf810000,             // s_endpgm
};

// Program D: control flow, one console wave of 64 lanes, regions as in program A (see flow_expected).
static const u32 k_flow_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32 v2, 2, v1
    0xd7600017, 0x02010b01, // 0x1c: v_readlane_b32 s23, v1, 5
    0x7e080287,             // 0x24: v_mov_b32 v4, 7
    0x7d880294,             // 0x28: v_cmp_gt_u32 vcc, 20, v1
    0xbe8a246a,             // 0x2c: s_and_saveexec_b64 s[10:11], vcc
    0xbf880002,             // 0x30: s_cbranch_execz (to 0x3c)
    0x4a0802ff, 0x00000064, // 0x34: v_add_nc_u32 v4, 0x64, v1
    0x88fe0a7e,             // 0x3c: s_or_b64 exec, exec, s[10:11]
    0xe0701000, 0x80000402, // 0x40: buffer_store_dword v4, v2, s[0:3], 0 offen
    0xbe94038b,             // 0x48: s_mov_b32 s20, 11
    0x7d880280,             // 0x4c: v_cmp_gt_u32 vcc, 0, v1
    0xbe8a246a,             // 0x50: s_and_saveexec_b64 s[10:11], vcc
    0xbf880001,             // 0x54: s_cbranch_execz (to 0x5c)
    0xbe9403b7,             // 0x58: s_mov_b32 s20, 55
    0x88fe0a7e,             // 0x5c: s_or_b64 exec, exec, s[10:11]
    0x7e080214,             // 0x60: v_mov_b32 v4, s20
    0xe0701100, 0x80000402, // 0x64: buffer_store_dword v4, v2, s[0:3], 0 offen offset:256
    0x7e080280,             // 0x6c: v_mov_b32 v4, 0
    0x7d8802a8,             // 0x70: v_cmp_gt_u32 vcc, 40, v1
    0xbe8a246a,             // 0x74: s_and_saveexec_b64 s[10:11], vcc
    0x898a0a7e,             // 0x78: s_xor_b64 s[10:11], exec, s[10:11]
    0xbf880001,             // 0x7c: s_cbranch_execz (to 0x84)
    0x7e080281,             // 0x80: v_mov_b32 v4, 1
    0xbe8a250a,             // 0x84: s_or_saveexec_b64 s[10:11], s[10:11]
    0x89fe0a7e,             // 0x88: s_xor_b64 exec, exec, s[10:11]
    0xbf880001,             // 0x8c: s_cbranch_execz (to 0x94)
    0x7e080282,             // 0x90: v_mov_b32 v4, 2
    0x88fe0a7e,             // 0x94: s_or_b64 exec, exec, s[10:11]
    0xe0701200, 0x80000402, // 0x98: buffer_store_dword v4, v2, s[0:3], 0 offen offset:512
    0xbe940380,             // 0xa0: s_mov_b32 s20, 0
    0xbe950380,             // 0xa4: s_mov_b32 s21, 0
    0x80151415,             // 0xa8: s_add_u32 s21, s21, s20
    0x80148114,             // 0xac: s_add_u32 s20, s20, 1
    0xbf0a8a14,             // 0xb0: s_cmp_lt_u32 s20, 10
    0xbf85fffc,             // 0xb4: s_cbranch_scc1 (to 0xa8)
    0x7e080215,             // 0xb8: v_mov_b32 v4, s21
    0xe0701300, 0x80000402, // 0xbc: buffer_store_dword v4, v2, s[0:3], 0 offen offset:768
    0x360a0283,             // 0xc4: v_and_b32 v5, 3, v1
    0x7e080280,             // 0xc8: v_mov_b32 v4, 0
    0xbe960380,             // 0xcc: s_mov_b32 s22, 0
    0xbe8c047e,             // 0xd0: s_mov_b64 s[12:13], exec
    0x7e280505,             // 0xd4: v_readfirstlane_b32 s20, v5
    0x7d840a14,             // 0xd8: v_cmp_eq_u32 vcc, s20, v5
    0xbe8e246a,             // 0xdc: s_and_saveexec_b64 s[14:15], vcc
    0x93158a14,             // 0xe0: s_mul_i32 s21, s20, 10
    0xd5250004, 0x02010215, // 0xe4: v_add_nc_u32 v4, s21, 1
    0x80168116,             // 0xec: s_add_u32 s22, s22, 1
    0x89fe0e7e,             // 0xf0: s_xor_b64 exec, exec, s[14:15]
    0xbf89fff7,             // 0xf4: s_cbranch_execnz (to 0xd4)
    0xbefe040c,             // 0xf8: s_mov_b64 exec, s[12:13]
    0xe0701400, 0x80000402, // 0xfc: buffer_store_dword v4, v2, s[0:3], 0 offen offset:1024
    0x7e080216,             // 0x104: v_mov_b32 v4, s22
    0xe0701500, 0x80000402, // 0x108: buffer_store_dword v4, v2, s[0:3], 0 offen offset:1280
    0xbe940380,             // 0x110: s_mov_b32 s20, 0
    0xbe9803ff, 0x000003e8, // 0x114: s_mov_b32 s24, 0x3e8
    0x80148114,             // 0x11c: s_add_u32 s20, s20, 1
    0xbf061714,             // 0x120: s_cmp_eq_u32 s20, s23
    0xbf850004,             // 0x124: s_cbranch_scc1 (to 0x138)
    0xbf0aff14, 0x00000064, // 0x128: s_cmp_lt_u32 s20, 0x64
    0xbf85fffa,             // 0x130: s_cbranch_scc1 (to 0x11c)
    0xbe980382,             // 0x134: s_mov_b32 s24, 2
    0x80181418,             // 0x138: s_add_u32 s24, s24, s20
    0x7e080218,             // 0x13c: v_mov_b32 v4, s24
    0xe0701600, 0x80000402, // 0x140: buffer_store_dword v4, v2, s[0:3], 0 offen offset:1536
    0xbe940380,             // 0x148: s_mov_b32 s20, 0
    0xbe990380,             // 0x14c: s_mov_b32 s25, 0
    0xbf098414,             // 0x150: s_cmp_ge_u32 s20, 4
    0xbf850007,             // 0x154: s_cbranch_scc1 (to 0x174)
    0x80148114,             // 0x158: s_add_u32 s20, s20, 1
    0xbe950380,             // 0x15c: s_mov_b32 s21, 0
    0x80158115,             // 0x160: s_add_u32 s21, s21, 1
    0x80198119,             // 0x164: s_add_u32 s25, s25, 1
    0xbf061415,             // 0x168: s_cmp_eq_u32 s21, s20
    0xbf85fff8,             // 0x16c: s_cbranch_scc1 (to 0x150)
    0xbf82fffb,             // 0x170: s_branch (to 0x160)
    0x7e080219,             // 0x174: v_mov_b32 v4, s25
    0xe0701700, 0x80000402, // 0x178: buffer_store_dword v4, v2, s[0:3], 0 offen offset:1792
    0x7e0c0280,             // 0x180: v_mov_b32 v6, 0
    0xbe900480,             // 0x184: s_mov_b64 s[16:17], 0
    0x4a0c0c81,             // 0x188: v_add_nc_u32 v6, 1, v6
    0x7d8c0306,             // 0x18c: v_cmp_ge_u32 vcc, v6, v1
    0x8890106a,             // 0x190: s_or_b64 s[16:17], vcc, s[16:17]
    0x8afe107e,             // 0x194: s_andn2_b64 exec, exec, s[16:17]
    0xbf89fffb,             // 0x198: s_cbranch_execnz (to 0x188)
    0x88fe107e,             // 0x19c: s_or_b64 exec, exec, s[16:17]
    0xe0701800, 0x80000602, // 0x1a0: buffer_store_dword v6, v2, s[0:3], 0 offen offset:2048
    0xbf810000,             // 0x1a8: s_endpgm
};
// Program D for wave32: the same with 32-bit masks, its if/else splitting at lane 12.
static const u32 k_flow32_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0x34040282,             // 0x10: v_lshlrev_b32 v2, 2, v1
    0xd7600017, 0x02010b01, // 0x14: v_readlane_b32 s23, v1, 5
    0x7e080287,             // 0x1c: v_mov_b32 v4, 7
    0x7d880294,             // 0x20: v_cmp_gt_u32 vcc_lo, 20, v1
    0xbe8a3c6a,             // 0x24: s_and_saveexec_b32 s10, vcc_lo
    0xbf880002,             // 0x28: s_cbranch_execz (to 0x34)
    0x4a0802ff, 0x00000064, // 0x2c: v_add_nc_u32 v4, 0x64, v1
    0x887e0a7e,             // 0x34: s_or_b32 exec_lo, exec_lo, s10
    0xe0701000, 0x80000402, // 0x38: buffer_store_dword v4, v2, s[0:3], 0 offen
    0xbe94038b,             // 0x40: s_mov_b32 s20, 11
    0x7d880280,             // 0x44: v_cmp_gt_u32 vcc_lo, 0, v1
    0xbe8a3c6a,             // 0x48: s_and_saveexec_b32 s10, vcc_lo
    0xbf880001,             // 0x4c: s_cbranch_execz (to 0x54)
    0xbe9403b7,             // 0x50: s_mov_b32 s20, 55
    0x887e0a7e,             // 0x54: s_or_b32 exec_lo, exec_lo, s10
    0x7e080214,             // 0x58: v_mov_b32 v4, s20
    0xe0701100, 0x80000402, // 0x5c: buffer_store_dword v4, v2, s[0:3], 0 offen offset:256
    0x7e080280,             // 0x64: v_mov_b32 v4, 0
    0x7d88028c,             // 0x68: v_cmp_gt_u32 vcc_lo, 12, v1
    0xbe8a3c6a,             // 0x6c: s_and_saveexec_b32 s10, vcc_lo
    0x890a0a7e,             // 0x70: s_xor_b32 s10, exec_lo, s10
    0xbf880001,             // 0x74: s_cbranch_execz (to 0x7c)
    0x7e080281,             // 0x78: v_mov_b32 v4, 1
    0xbe8a3d0a,             // 0x7c: s_or_saveexec_b32 s10, s10
    0x897e0a7e,             // 0x80: s_xor_b32 exec_lo, exec_lo, s10
    0xbf880001,             // 0x84: s_cbranch_execz (to 0x8c)
    0x7e080282,             // 0x88: v_mov_b32 v4, 2
    0x887e0a7e,             // 0x8c: s_or_b32 exec_lo, exec_lo, s10
    0xe0701200, 0x80000402, // 0x90: buffer_store_dword v4, v2, s[0:3], 0 offen offset:512
    0xbe940380,             // 0x98: s_mov_b32 s20, 0
    0xbe950380,             // 0x9c: s_mov_b32 s21, 0
    0x80151415,             // 0xa0: s_add_u32 s21, s21, s20
    0x80148114,             // 0xa4: s_add_u32 s20, s20, 1
    0xbf0a8a14,             // 0xa8: s_cmp_lt_u32 s20, 10
    0xbf85fffc,             // 0xac: s_cbranch_scc1 (to 0xa0)
    0x7e080215,             // 0xb0: v_mov_b32 v4, s21
    0xe0701300, 0x80000402, // 0xb4: buffer_store_dword v4, v2, s[0:3], 0 offen offset:768
    0x360a0283,             // 0xbc: v_and_b32 v5, 3, v1
    0x7e080280,             // 0xc0: v_mov_b32 v4, 0
    0xbe960380,             // 0xc4: s_mov_b32 s22, 0
    0xbe8c037e,             // 0xc8: s_mov_b32 s12, exec_lo
    0x7e280505,             // 0xcc: v_readfirstlane_b32 s20, v5
    0x7d840a14,             // 0xd0: v_cmp_eq_u32 vcc_lo, s20, v5
    0xbe8e3c6a,             // 0xd4: s_and_saveexec_b32 s14, vcc_lo
    0x93158a14,             // 0xd8: s_mul_i32 s21, s20, 10
    0xd5250004, 0x02010215, // 0xdc: v_add_nc_u32 v4, s21, 1
    0x80168116,             // 0xe4: s_add_u32 s22, s22, 1
    0x897e0e7e,             // 0xe8: s_xor_b32 exec_lo, exec_lo, s14
    0xbf89fff7,             // 0xec: s_cbranch_execnz (to 0xcc)
    0xbefe030c,             // 0xf0: s_mov_b32 exec_lo, s12
    0xe0701400, 0x80000402, // 0xf4: buffer_store_dword v4, v2, s[0:3], 0 offen offset:1024
    0x7e080216,             // 0xfc: v_mov_b32 v4, s22
    0xe0701500, 0x80000402, // 0x100: buffer_store_dword v4, v2, s[0:3], 0 offen offset:1280
    0xbe940380,             // 0x108: s_mov_b32 s20, 0
    0xbe9803ff, 0x000003e8, // 0x10c: s_mov_b32 s24, 0x3e8
    0x80148114,             // 0x114: s_add_u32 s20, s20, 1
    0xbf061714,             // 0x118: s_cmp_eq_u32 s20, s23
    0xbf850004,             // 0x11c: s_cbranch_scc1 (to 0x130)
    0xbf0aff14, 0x00000064, // 0x120: s_cmp_lt_u32 s20, 0x64
    0xbf85fffa,             // 0x128: s_cbranch_scc1 (to 0x114)
    0xbe980382,             // 0x12c: s_mov_b32 s24, 2
    0x80181418,             // 0x130: s_add_u32 s24, s24, s20
    0x7e080218,             // 0x134: v_mov_b32 v4, s24
    0xe0701600, 0x80000402, // 0x138: buffer_store_dword v4, v2, s[0:3], 0 offen offset:1536
    0xbe940380,             // 0x140: s_mov_b32 s20, 0
    0xbe990380,             // 0x144: s_mov_b32 s25, 0
    0xbf098414,             // 0x148: s_cmp_ge_u32 s20, 4
    0xbf850007,             // 0x14c: s_cbranch_scc1 (to 0x16c)
    0x80148114,             // 0x150: s_add_u32 s20, s20, 1
    0xbe950380,             // 0x154: s_mov_b32 s21, 0
    0x80158115,             // 0x158: s_add_u32 s21, s21, 1
    0x80198119,             // 0x15c: s_add_u32 s25, s25, 1
    0xbf061415,             // 0x160: s_cmp_eq_u32 s21, s20
    0xbf85fff8,             // 0x164: s_cbranch_scc1 (to 0x148)
    0xbf82fffb,             // 0x168: s_branch (to 0x158)
    0x7e080219,             // 0x16c: v_mov_b32 v4, s25
    0xe0701700, 0x80000402, // 0x170: buffer_store_dword v4, v2, s[0:3], 0 offen offset:1792
    0x7e0c0280,             // 0x178: v_mov_b32 v6, 0
    0xbe900380,             // 0x17c: s_mov_b32 s16, 0
    0x4a0c0c81,             // 0x180: v_add_nc_u32 v6, 1, v6
    0x7d8c0306,             // 0x184: v_cmp_ge_u32 vcc_lo, v6, v1
    0x8810106a,             // 0x188: s_or_b32 s16, vcc_lo, s16
    0x8a7e107e,             // 0x18c: s_andn2_b32 exec_lo, exec_lo, s16
    0xbf89fffb,             // 0x190: s_cbranch_execnz (to 0x180)
    0x887e107e,             // 0x194: s_or_b32 exec_lo, exec_lo, s16
    0xe0701800, 0x80000602, // 0x198: buffer_store_dword v6, v2, s[0:3], 0 offen offset:2048
    0xbf810000,             // 0x1a0: s_endpgm
};
// Program E: a loop entered at two blocks, which only the dispatcher takes.
static const u32 k_irreducible_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32 v2, 2, v1
    0xd7600017, 0x02010b01, // 0x1c: v_readlane_b32 s23, v1, 5
    0xbe9a0380,             // 0x24: s_mov_b32 s26, 0
    0xbf068517,             // 0x28: s_cmp_eq_u32 s23, 5
    0xbf850001,             // 0x2c: s_cbranch_scc1 (to 0x34)
    0x801a8a1a,             // 0x30: s_add_u32 s26, s26, 10
    0x801a811a,             // 0x34: s_add_u32 s26, s26, 1
    0xbf0a9e1a,             // 0x38: s_cmp_lt_u32 s26, 30
    0xbf85fffc,             // 0x3c: s_cbranch_scc1 (to 0x30)
    0x7e08021a,             // 0x40: v_mov_b32 v4, s26
    0xe0701000, 0x80000402, // 0x44: buffer_store_dword v4, v2, s[0:3], 0 offen
    0xbf810000,             // 0x4c: s_endpgm
};

// Program G: writes under EXEC that skip lanes later reads see, and ones whose skipped lanes nothing reads
// (temporaries, translated to write every lane; see shader/translate_lanes.cpp). Regions as in program A.
static const u32 k_lane_writes_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32 v2, 2, v1
    0x4a0802ff, 0x00000064, // 0x1c: v_add_nc_u32 v4, 0x64, v1
    0x7d880294,             // 0x24: v_cmp_gt_u32 vcc, 20, v1
    0xbe8a246a,             // 0x28: s_and_saveexec_b64 s[10:11], vcc
    0x7e080287,             // 0x2c: v_mov_b32 v4, 7 (the else lanes read the old value)
    0x7e0a0283,             // 0x30: v_mov_b32 v5, 3 (temporaries)
    0x4a0c0b05,             // 0x34: v_add_nc_u32 v6, v5, v5
    0x4a080d04,             // 0x38: v_add_nc_u32 v4, v4, v6
    0x8afe7e0a,             // 0x3c: s_andn2_b64 exec, s[10:11], exec
    0x4a080881,             // 0x40: v_add_nc_u32 v4, 1, v4
    0xbefe040a,             // 0x44: s_mov_b64 exec, s[10:11]
    0xe0701000, 0x80000402, // 0x48: buffer_store_dword v4, v2, s[0:3], 0 offen
    0x340e0281,             // 0x50: v_lshlrev_b32 v7, 1, v1
    0xbefe0481,             // 0x54: s_mov_b64 exec, 1
    0x7e0e02b7,             // 0x58: v_mov_b32 v7, 55 (lane 1 is read below)
    0xbefe04c1,             // 0x5c: s_mov_b64 exec, -1
    0xd7600005, 0x02010307, // 0x60: v_readlane_b32 s5, v7, 1
    0xd7600006, 0x02010107, // 0x68: v_readlane_b32 s6, v7, 0
    0x80050605,             // 0x70: s_add_u32 s5, s5, s6
    0x7e100205,             // 0x74: v_mov_b32 v8, s5
    0xe0701100, 0x80000802, // 0x78: buffer_store_dword v8, v2, s[0:3], 0 offen offset:256
    0x4a1202ff, 0x000001f4, // 0x80: v_add_nc_u32 v9, 0x1f4, v1
    0xbefc03c1,             // 0x88: s_mov_b32 m0, -1
    0x7e140280,             // 0x8c: v_mov_b32 v10, 0
    0x7e1602ff, 0x0000004d, // 0x90: v_mov_b32 v11, 0x4d
    0xd8340000, 0x00000b0a, // 0x98: ds_write_b32 v10, v11
    0xd8500000, 0x04030201, // ds_nop between an LDS write and a later read
    0x7d88028a,             // 0xa0: v_cmp_gt_u32 vcc, 10, v1
    0xbe8c246a,             // 0xa4: s_and_saveexec_b64 s[12:13], vcc
    0xd8d80000, 0x0900000a, // 0xa8: ds_read_b32 v9, v10 (the other lanes are read below)
    0x88fe0c7e,             // 0xb0: s_or_b64 exec, exec, s[12:13]
    0xe0701200, 0x80000902, // 0xb4: buffer_store_dword v9, v2, s[0:3], 0 offen offset:512
    0x7e180281,             // 0xbc: v_mov_b32 v12, 1
    0x7d8802a0,             // 0xc0: v_cmp_gt_u32 vcc, 32, v1
    0xbe8e246a,             // 0xc4: s_and_saveexec_b64 s[14:15], vcc
    0x7e180282,             // 0xc8: v_mov_b32 v12, 2 (whole-wave code reads lane 40)
    0xbe9025c1,             // 0xcc: s_or_saveexec_b64 s[16:17], -1
    0xd7600007, 0x0201510c, // 0xd0: v_readlane_b32 s7, v12, 40
    0xd7600008, 0x0201070c, // 0xd8: v_readlane_b32 s8, v12, 3
    0xbefe0410,             // 0xe0: s_mov_b64 exec, s[16:17]
    0x88fe0e7e,             // 0xe4: s_or_b64 exec, exec, s[14:15]
    0x8f078407,             // 0xe8: s_lshl_b32 s7, s7, 4
    0x80070807,             // 0xec: s_add_u32 s7, s7, s8
    0x7e1a0207,             // 0xf0: v_mov_b32 v13, s7
    0xe0701300, 0x80000d02, // 0xf4: buffer_store_dword v13, v2, s[0:3], 0 offen offset:768
    0x361c0283,             // 0xfc: v_and_b32 v14, 3, v1
    0x7e1e0280,             // 0x100: v_mov_b32 v15, 0
    0xbe92047e,             // 0x104: s_mov_b64 s[18:19], exec
    0xbf820001,             // 0x108: s_branch (to 0x110)
    0xbefe0416,             // 0x10c: s_mov_b64 exec, s[22:23]
    0x7e28050e,             // 0x110: v_readfirstlane_b32 s20, v14
    0x7d841c14,             // 0x114: v_cmp_eq_u32 vcc, s20, v14
    0xbe96246a,             // 0x118: s_and_saveexec_b64 s[22:23], vcc
    0x16200283,             // 0x11c: v_mul_u32_u24 v16, 3, v1 (a temporary)
    0x4a1e2014,             // 0x120: v_add_nc_u32 v15, s20, v16 (each pass writes some lanes)
    0x8a967e16,             // 0x124: s_andn2_b64 s[22:23], s[22:23], exec
    0xbf85fff8,             // 0x128: s_cbranch_scc1 (to 0x10c)
    0xbefe0412,             // 0x12c: s_mov_b64 exec, s[18:19]
    0xe0701400, 0x80000f02, // 0x130: buffer_store_dword v15, v2, s[0:3], 0 offen offset:1024
    0xbf810000,             // 0x138: s_endpgm
};

// Program I: one console wave of 64 lanes, regions as in program A. Three-operand 16-bit minimum,
// maximum and median (floats, signed and unsigned, a high half source and destination with op_sel) and
// LDS atomics: subtraction with and without the old value, compare-and-store with and without it
// (DATA0 compared, DATA1 stored).
static const u32 k_alu16_lds_program[] = {
    0xbe8203c1,                         // 0x0: s_mov_b32 s2, -1
    0xbe830380,                         // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1,             // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1,             // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,                         // 0x18: v_lshlrev_b32 v2, 2, v1
    0x7e06a101,                         // 0x1c: v_cvt_f16_u16 v3, v1
    0x360606ff, 0x0000ffff,             // 0x20: v_and_b32 v3, 0xffff, v3
    0x4c0802bf,                         // 0x28: v_sub_nc_u32 v4, 63, v1
    0x7e08a104,                         // 0x2c: v_cvt_f16_u16 v4, v4
    0x360808ff, 0x0000ffff,             // 0x30: v_and_b32 v4, 0xffff, v4
    0x7e0a02ff, 0x00005000,             // 0x38: v_mov_b32 v5, 0x5000 (32.0)
    0xd7570006, 0x04160903,             // 0x40: v_med3_f16 v6, v3, v4, v5
    0xe0701000, 0x80000602,             // 0x48: buffer_store_dword v6, v2, s[0:3], 0 offen
    0xd7510007, 0x04160903,             // 0x50: v_min3_f16 v7, v3, v4, v5
    0xe0701100, 0x80000702,             // 0x58: buffer_store_dword v7, v2, s[0:3], 0 offen offset:256
    0xd7540008, 0x04160903,             // 0x60: v_max3_f16 v8, v3, v4, v5
    0xe0701200, 0x80000802,             // 0x68: buffer_store_dword v8, v2, s[0:3], 0 offen offset:512
    0xd76f0009, 0x04152103,             // 0x70: v_lshl_or_b32 v9, v3, 16, v5
    0x7e1402ff, 0x00001234,             // 0x78: v_mov_b32 v10, 0x1234
    0xd757480a, 0x04160909,             // 0x80: v_med3_f16 v10, v9, v4, v5 op_sel:[1,0,0,1]
    0xe0701300, 0x80000a02,             // 0x88: buffer_store_dword v10, v2, s[0:3], 0 offen offset:768
    0x4e1602a0,                         // 0x90: v_subrev_nc_u32 v11, 32, v1
    0x7e1802ff, 0xabcd0000,             // 0x94: v_mov_b32 v12, 0xabcd0000
    0xd758000c, 0x021d8b0b,             // 0x9c: v_med3_i16 v12, v11, -5, 7
    0xe0701400, 0x80000c02,             // 0xa4: buffer_store_dword v12, v2, s[0:3], 0 offen offset:1024
    0x7e1a0280,                         // 0xac: v_mov_b32 v13, 0
    0xd753000d, 0x04115101,             // 0xb0: v_min3_u16 v13, v1, 40, v4
    0xe0701500, 0x80000d02,             // 0xb8: buffer_store_dword v13, v2, s[0:3], 0 offen offset:1280
    0x7e1c02ff, 0x77770000,             // 0xc0: v_mov_b32 v14, 0x77770000
    0xd755000e, 0x0215ff0b, 0xffffffec, // 0xc8: v_max3_i16 v14, v11, -20, 5
    0xe0701600, 0x80000e02,             // 0xd4: buffer_store_dword v14, v2, s[0:3], 0 offen offset:1536
    0xbefc03c1,                         // 0xdc: s_mov_b32 m0, -1
    0x4a1e02ff, 0x000003e8,             // 0xe0: v_add_nc_u32 v15, 0x3e8, v1
    0xd8340100, 0x00000f02,             // 0xe8: ds_write_b32 v2, v15 offset:256
    0x7e320280,                         // 0xf0: v_mov_b32 v25, 0
    0x7e3402ff, 0x00000064,             // 0xf4: v_mov_b32 v26, 0x64
    0xd8340000, 0x00001a19,             // 0xfc: ds_write_b32 v25, v26
    0x36280281,                         // 0x104: v_and_b32 v20, 1, v1
    0x7d842881,                         // 0x108: v_cmp_eq_u32 vcc, 1, v20
    0x022402ff, 0x00000063,             // 0x10c: v_cndmask_b32 v18, 0x63, v1, vcc (odd lanes: v1)
    0x4a2602ff, 0x000001f4,             // 0x114: v_add_nc_u32 v19, 0x1f4, v1
    0xd8340200, 0x00000102,             // 0x11c: ds_write_b32 v2, v1 offset:512
    0xbf8cc07f,                         // 0x124: s_waitcnt lgkmcnt(0)
    0xbf8a0000,                         // 0x128: s_barrier
    0xd8840100, 0x10000102,             // 0x12c: ds_sub_rtn_u32 v16, v2, v1 offset:256
    0x7e360281,                         // 0x134: v_mov_b32 v27, 1
    0xd8040000, 0x00001b19,             // 0x138: ds_sub_u32 v25, v27
    0xd8c00200, 0x11131202,             // 0x140: ds_cmpst_rtn_b32 v17, v2, v18, v19 offset:512
    0xbf8cc07f,                         // 0x148: s_waitcnt lgkmcnt(0)
    0xbf8a0000,                         // 0x14c: s_barrier
    0xd8d80100, 0x15000002,             // 0x150: ds_read_b32 v21, v2 offset:256
    0xd8d80000, 0x16000019,             // 0x158: ds_read_b32 v22, v25
    0xd8d80200, 0x17000002,             // 0x160: ds_read_b32 v23, v2 offset:512
    0xbf8cc07f,                         // 0x168: s_waitcnt lgkmcnt(0)
    0xe0701700, 0x80001002,             // 0x16c: buffer_store_dword v16, v2, s[0:3], 0 offen offset:1792
    0xe0701800, 0x80001502,             // 0x174: buffer_store_dword v21, v2, s[0:3], 0 offen offset:2048
    0xe0701900, 0x80001602,             // 0x17c: buffer_store_dword v22, v2, s[0:3], 0 offen offset:2304
    0xe0701a00, 0x80001102,             // 0x184: buffer_store_dword v17, v2, s[0:3], 0 offen offset:2560
    0xe0701b00, 0x80001702,             // 0x18c: buffer_store_dword v23, v2, s[0:3], 0 offen offset:2816
    0x7e380287,                         // 0x194: v_mov_b32 v28, 7
    0xd8400200, 0x001c1302,             // 0x198: ds_cmpst_b32 v2, v19, v28 offset:512
    0xbf8cc07f,                         // 0x1a0: s_waitcnt lgkmcnt(0)
    0xd8d80200, 0x18000002,             // 0x1a4: ds_read_b32 v24, v2 offset:512
    0xbf8cc07f,                         // 0x1ac: s_waitcnt lgkmcnt(0)
    0xe0701c00, 0x80001802,             // 0x1b0: buffer_store_dword v24, v2, s[0:3], 0 offen offset:3072
    0xbf810000,                         // 0x1b8: s_endpgm
};

// Program J: one console wave of 64 lanes, regions as in program A. A spill VGPR (v10) that holds an
// ordinary value before the spills and others after the reloads, as register allocators reuse them:
// SGPRs parked in a lane of each half come back, and the ordinary values (one of them DPP) stay whole,
// lanes of the last one read with v_readlane_b32 (as a wave reduction's result is read).
static const u32 k_spill_reuse_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32 v2, 2, v1
    0x4a1402ff, 0x00000064, // 0x1c: v_add_nc_u32 v10, 0x64, v1
    0xe0701000, 0x80000a02, // 0x24: buffer_store_dword v10, v2, s[0:3], 0 offen
    0xb0041111,             // 0x2c: s_movk_i32 s4, 0x1111
    0xb0052222,             // 0x30: s_movk_i32 s5, 0x2222
    0xd761000a, 0x02010a04, // 0x34: v_writelane_b32 v10, s4, 5
    0xd761000a, 0x02015005, // 0x3c: v_writelane_b32 v10, s5, 40
    0xbe840380,             // 0x44: s_mov_b32 s4, 0
    0xbe850380,             // 0x48: s_mov_b32 s5, 0
    0xd7600006, 0x02010b0a, // 0x4c: v_readlane_b32 s6, v10, 5
    0xd7600007, 0x0201510a, // 0x54: v_readlane_b32 s7, v10, 40
    0x7e140206,             // 0x5c: v_mov_b32 v10, s6
    0x4a141407,             // 0x60: v_add_nc_u32 v10, s7, v10
    0x4a14030a,             // 0x64: v_add_nc_u32 v10, v10, v1
    0xe0701100, 0x80000a02, // 0x68: buffer_store_dword v10, v2, s[0:3], 0 offen offset:256
    0x7e1402fa, 0xff091101, // 0x70: v_mov_b32_dpp v10, v1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    0xe0701200, 0x80000a02, // 0x78: buffer_store_dword v10, v2, s[0:3], 0 offen offset:512
    0xd7600008, 0x02017f0a, // 0x80: v_readlane_b32 s8, v10, 63
    0xd7600009, 0x0201230a, // 0x88: v_readlane_b32 s9, v10, 17
    0x80080908,             // 0x90: s_add_u32 s8, s8, s9
    0x7e140208,             // 0x94: v_mov_b32 v10, s8
    0xe0701300, 0x80000a02, // 0x98: buffer_store_dword v10, v2, s[0:3], 0 offen offset:768
    0xbf810000,             // 0xa0: s_endpgm
};

// Program L: one console wave of 64 lanes, regions as in program A. v_rndne_f32 of constants (ties at
// -0.5, 2.5, -1.5, 0.5) and of per-lane values (lane - 32) / 2, ties every other lane. Then v_cvt_f16_f32 of
// values from half the least subnormal half to past the greatest half, ties among them.
static const u32 k_round_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32 v2, 2, v1
    0x7e0846f1,             // 0x1c: v_rndne_f32 v4, -0.5
    0xe0701000, 0x80000402, // 0x20: buffer_store_dword v4, v2, s[0:3], 0 offen
    0x7e0846ff, 0x40200000, // 0x28: v_rndne_f32 v4, 2.5
    0xe0701100, 0x80000402, // 0x30: buffer_store_dword v4, v2, s[0:3], 0 offen offset:256
    0x7e0846ff, 0xbfc00000, // 0x38: v_rndne_f32 v4, -1.5
    0xe0701200, 0x80000402, // 0x40: buffer_store_dword v4, v2, s[0:3], 0 offen offset:512
    0x7e0846f0,             // 0x48: v_rndne_f32 v4, 0.5
    0xe0701300, 0x80000402, // 0x4c: buffer_store_dword v4, v2, s[0:3], 0 offen offset:768
    0x4e0a02a0,             // 0x54: v_subrev_nc_u32 v5, 32, v1
    0x7e0a0b05,             // 0x58: v_cvt_f32_i32 v5, v5
    0x100a0af0,             // 0x5c: v_mul_f32 v5, 0.5, v5
    0x7e0c4705,             // 0x60: v_rndne_f32 v6, v5
    0xe0701400, 0x80000602, // 0x64: buffer_store_dword v6, v2, s[0:3], 0 offen offset:1024
    0x7e0e4105,             // 0x6c: v_fract_f32 v7, v5
    0x7e104707,             // 0x70: v_rndne_f32 v8, v7
    0xe0701500, 0x80000802, // 0x74: buffer_store_dword v8, v2, s[0:3], 0 offen offset:1280
    0xd5690005, 0x0001ff01, // 0x7c: v_mul_lo_u32 v5, v1, 0x535000
    0x00535000,             //
    0x4a0a0aff, 0x33000000, // 0x88: v_add_nc_u32 v5, 0x33000000, v5
    0x7e0802ff, 0xa5a50000, // 0x90: v_mov_b32 v4, 0xa5a50000
    0x7e081505,             // 0x98: v_cvt_f16_f32 v4, v5
    0xe0701600, 0x80000402, // 0x9c: buffer_store_dword v4, v2, s[0:3], 0 offen offset:1536
    0xbf810000,             // 0xa4: s_endpgm
};

// v_mul_legacy_f32 of operands that vary by lane, so no compare folds: a zero gives +0 whatever the other
// operand (infinity, NaN), else the product. Region 0: even lanes -0 * inf, odd lanes NaN * -0. Region 1:
// even lanes 2 * -3, odd lanes -0 * NaN.
static const u32 k_mul_legacy_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32 v2, 2, v1
    0x7e0a02ff, 0x80000000, // 0x1c: v_mov_b32 v5, -0
    0x7e0c02ff, 0x7fc00000, // 0x24: v_mov_b32 v6, NaN
    0x7e0e02ff, 0x7f800000, // 0x2c: v_mov_b32 v7, +inf
    0x7e1002ff, 0x40000000, // 0x34: v_mov_b32 v8, 2.0
    0x7e1402ff, 0xc0400000, // 0x3c: v_mov_b32 v10, -3.0
    0x36060281,             // 0x44: v_and_b32 v3, 1, v1
    0x7d8a0680,             // 0x48: v_cmp_ne_u32 vcc, 0, v3
    0x02120d05,             // 0x4c: v_cndmask_b32 v9, v5, v6, vcc
    0x02160b07,             // 0x50: v_cndmask_b32 v11, v7, v5, vcc
    0x0e081709,             // 0x54: v_mul_legacy_f32 v4, v9, v11
    0xe0701000, 0x80000402, // 0x58: buffer_store_dword v4, v2, s[0:3], 0 offen
    0x02180b08,             // 0x60: v_cndmask_b32 v12, v8, v5, vcc
    0x021a0d0a,             // 0x64: v_cndmask_b32 v13, v10, v6, vcc
    0x0e081b0c,             // 0x68: v_mul_legacy_f32 v4, v12, v13
    0xe0701100, 0x80000402, // 0x6c: buffer_store_dword v4, v2, s[0:3], 0 offen offset:256
    0xbf810000,             // 0x74: s_endpgm
};

static const u32 k_movrel_program[] = {
    0x80048202,             // s_add_u32 s4, s2 (group_id.x), 2
    0xbe8203c1, 0xbe830380,
    0x34040082,             // v2 = 4 * thread ID (v0)
    0x4a0e00ff, 100,        // v7 = v0 + 100
    0xbefc0382,             // m0 = 2
    0x7e088705,             // v_movrels_b32 v4, v5: read the last allocated VGPR
    0xe0701000, 0x80000402,
    0x7e088706,             // v_movrels_b32 v4, v6: read v0 (base + index == allocation)
    0xe0701100, 0x80000402,
    0x7e0c8489,             // v_movreld_b32 v6, 9: out-of-range write
    0xe0701200, 0x80000702,
    0x92fe9c88,             // partial EXEC across the wave64 halves (lanes 28-35)
    0x7e0a8906,             // v_movrelsd_b32 v5, v6: write v7 from v0 (out-of-range source)
    0xbefe04c1,
    0xe0701300, 0x80000702,
    0xbefc03ff, 0x00010402, // split indices: source 2 (ignore bit 10), destination 1
    0x7e0a9105,             // v_movrelsd_2_b32 v5, v5: copy v7 to v6
    0xe0701400, 0x80000602,
    0x7e088706,             // v_movrels_b32 v4, v6: full M0 is out of range, not a split index
    0xe0701500, 0x80000402,
    0xbefc0304,             // runtime m0 = group_id.x + 2; v6 + m0 is out of range
    0x7e088706,
    0xe0701600, 0x80000402,
    0x7e0a84a1,             // v_movreld_b32 v5, 33: runtime write to v7
    0xe0701700, 0x80000702,
    0xbf810000,
};

static const u32 k_narrow_f64_program[] = {
    0x80048102,             // s_add_u32 s4, s2 (group_id.x), 1
    0xbe8203c1, 0xbe830380,
    0xd7650001, 0x020100c1,
    0xd7660001, 0x020202c1,
    0x34040282,             // v2 = 4 * lane
    0x380602ff, 0x10000000, // v3 = the f32 midpoint's low dword plus the lane
    0x7e0802ff, 0x3ff00000, // v4:v3 = 1 + 2^-24 + lane * 2^-52
    0x7e0a1f03,             // v_cvt_f32_f64 v5, v[3:4]
    0xe0701000, 0x80000502,
    0xbfa40001,             // fp32 round up; fp16/fp64 mode unchanged
    0x7e0a1f03,
    0xe0701100, 0x80000502,
    0xbfa40003,             // fp32 toward zero
    0x7e0a1f03,
    0xe0701200, 0x80000502,
    0x7e0a1eff, 0x48000000, // literal 2^129: finite overflow toward zero
    0xe0701300, 0x80000502,
    0xbfa40002,             // fp32 round down
    0xd58f0105, 0x22000103, // v_cvt_f32_f64 v5, -|v[3:4]|
    0xe0701400, 0x80000502,
    0x7e0a1eff, 0x36a00000, // 2^-149: output denormals preserved at launch
    0xe0701500, 0x80000502,
    0xba800141, 0,          // s_setreg_imm32_b32 hwreg(MODE, 5, 1), 0: flush FP32 output
    0x7e0a1eff, 0x36a00000,
    0xe0701600, 0x80000502,
    0xbfa5000e,             // preserve f32 outputs and f64 inputs
    0x7e0a1eff, 0x80000001, // tiny negative FP64 subnormal rounds down to -2^-149
    0xe0701700, 0x80000502,
    0xbfa50002,             // flush f64 inputs, still preserve f32 output denormals
    0x7e0a1eff, 0x80000001,
    0xe0701800, 0x80000502,
    0x7e0a1eff, 0x7ff00001, // signaling NaN payload fits in f32 after quieting
    0xe0701900, 0x80000502,
    0x7e0a1ef0,             // inline 0.5
    0xe0701a00, 0x80000502,
    0xb9840801,             // s_setreg_b32 hwreg(MODE, 0, 2), s4: runtime FP32 round up
    0x7e0a1f03,
    0xe0701b00, 0x80000502,
    0xbf810000,
};

static const u32 k_norm_f16_program[] = {
    0xbe8203c1, 0xbe830380, // s2 = -1, s3 = 0
    0xd7650001, 0x020100c1, // lane index, low half
    0xd7660001, 0x020202c1, // lane index, high half
    0x34040282,             // v2 = 4 * lane
    0x380602ff, 0x00003800, // v3 = 0x3800 | lane (varies across both halves)
    0x7e08c903,             // v_cvt_norm_u16_f16 v4, v3
    0xe0701000, 0x80000402,
    0xbfa40004,             // s_round_mode: half +inf
    0x7e08c903,
    0xe0701100, 0x80000402,
    0xbfa40008,             // s_round_mode: half -inf
    0x7e08c6f9, 0x00140c03, // SDWA neg, word0 source and destination, sign-extend result
    0xe0701200, 0x80000402,
    0x7e08c6ff, 0x000003ff, // largest positive f16 subnormal; mode -inf
    0xe0701300, 0x80000402,
    0xbfa40000,             // nearest-even again
    0x7e08c6ff, 0x000003ff,
    0xe0701400, 0x80000402,
    0xbfa50000,             // flush input f16 denormals
    0x7e08c6ff, 0x000003ff,
    0xe0701500, 0x80000402,
    0x7e08c6ff, 0x0000fc00, // -inf saturates, zero-extended result
    0xe0701600, 0x80000402,
    0x7e08c8ff, 0x00007d00, // NaN gives zero
    0xe0701700, 0x80000402,
    0xbfa4000c,             // half round toward zero
    0xbf800000,             // s_nop 0: must not reset rounding to nearest
    0x7e08c8ff, 0x00003800, // 0.5 * 65535 = 32767.5
    0xe0701800, 0x80000402,
    0xbf8cc070,             // s_waitcnt vmcnt(0) lgkmcnt(0): MODE is still unchanged
    0x7e08c8ff, 0x00003800,
    0xe0701900, 0x80000402,
    0xbfa40000,             // only an explicit rounding instruction restores nearest-even
    0x7e08c8ff, 0x00003800,
    0xe0701a00, 0x80000402,
    0xbf810000,
};

static const u32 k_bitcmp64_program[] = {
    0xbe8203c1, 0xbe830380, // s2 = -1, s3 = 0
    0x34040082,             // v2 = 4 * v0
    0xd8500000, 0x04030201, // ds_nop: unused register fields must not affect translation or output
    0xbe860380,             // s6 = 0
    0xbe8703ff, 0x80000001, // s7 = 0x80000001
    0xd7600004, 0x02017f00, // v_readlane_b32 s4, v0, 63
    0xbf0f0406,             // s_bitcmp1_b64 s[6:7], s4 (bit 63, set)
    0x85058180,             // s_cselect_b32 s5, 0, 1 (the first source when SCC is set)
    0x7e080205,             // v_mov_b32 v4, s5
    0xe0701000, 0x80000402,
    0xbf0e0406,             // s_bitcmp0_b64 s[6:7], s4 (bit 63, not clear)
    0x85058180,
    0x7e080205,
    0xe0701100, 0x80000402,
    0xbf0fa006,             // s_bitcmp1_b64 s[6:7], 32 (first bit of high dword)
    0x85058180,
    0x7e080205,
    0xe0701200, 0x80000402,
    0xbf0fc006,             // s_bitcmp1_b64 s[6:7], 64 (wraps to bit 0, clear)
    0x85058180,
    0x7e080205,
    0xe0701300, 0x80000402,
    0xbf810000,
};

static const u32 k_bfe_i64_program[] = {
    0xbe8203c1, 0xbe830380, // s2 = -1, s3 = 0
    0x34040082,             // v2 = 4 * v0
    0xbe8603ff, 0x80000000, // s6 = bit 31
    0xbe870381,             // s7 = 1
    0x9508ff06, 0x0002001f, // s_bfe_i64 s[8:9], s[6:7], width 2 offset 31 => -1
    0x850a8081,             // s_cselect_b32 s10, 1, 0
    0x7e080208, 0xe0701000, 0x80000402,
    0x7e080209, 0xe0701100, 0x80000402,
    0x7e08020a, 0xe0701200, 0x80000402,
    0x9508ff06, 0x0000001f, // width 0 => 0
    0x850a8081,
    0x7e080208, 0xe0701300, 0x80000402,
    0x7e080209, 0xe0701400, 0x80000402,
    0x7e08020a, 0xe0701500, 0x80000402,
    0xbe860380,             // 0x00000001_00000000: only the high dword sets SCC
    0x9508ff06, 0x00400000, // width 64 offset 0
    0x850a8081,
    0x7e080208, 0xe0701600, 0x80000402,
    0x7e080209, 0xe0701700, 0x80000402,
    0x7e08020a, 0xe0701800, 0x80000402,
    0xbe8703ff, 0x80000000,
    0x9508ff06, 0x0040003f, // width 64 at offset 63 uses the sign bit => -1
    0x7e080208, 0xe0701900, 0x80000402,
    0x7e080209, 0xe0701a00, 0x80000402,
    0xbf810000,
};

// Both sources vary by lane. Pack a signaling NaN and a denormal, then overwrite only the lanes
// in EXEC with a different pack that selects a high half and uses both sign modifiers.
static const u32 k_pack_f16_program[] = {
    0xbe8203c1,             // s_mov_b32 s2, -1
    0xbe830380,             // s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // v_lshlrev_b32 v2, 2, v1
    0x380602ff, 0x3c00fc40, // v_or_b32 v3, 0x3c00fc40, v1
    0x380a02ff, 0x80008040, // v_or_b32 v5, 0x80008040, v1
    0xd7110004, 0x02020b03, // v_pack_b32_f16 v4, v3, v5
    0xe0701000, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen
    0x92fe9c88,             // s_bfm_b64 exec, 8, 28 (lanes 28-35)
    0xd7110b04, 0x22020705, // v_pack_b32_f16 v4, -|v5|, |v3| op_sel:[1,0,0]
    0xbefe04c1,             // s_mov_b64 exec, -1
    0xe0701100, 0x80000402, // buffer_store_dword v4, v2, s[0:3], 0 offen offset:256
    0xbf810000,             // s_endpgm
};

// No LDS allocation. In-place swizzle under a partial EXEC, then full-wave quad, rotate and FFT.
static const u32 k_swizzle_program[] = {
    0xbe8203c1,             // s_mov_b32 s2, -1
    0xbe830380,             // s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // v_lshlrev_b32 v2, 2, v1
    0x4a080281,             // v_add_nc_u32 v4, 1, v1
    0x92fe9d86,             // s_bfm_b64 exec, 6, 29 (lanes 29-34)
    0xd8d4041f, 0x04000004, // ds_swizzle_b32 v4, v4, SWAP 1
    0xbefe04c1,             // s_mov_b64 exec, -1
    0xe0701000, 0x80000402, // store region 0
    0xd8d4801b, 0x05000001, // ds_swizzle_b32 v5, v1, quad [3,2,1,0]
    0xe0701100, 0x80000502, // store region 1
    0xd8d4c020, 0x05000001, // ds_swizzle_b32 v5, v1, rotate left one
    0xe0701200, 0x80000502, // store region 2
    0xd8d4c420, 0x05000001, // ds_swizzle_b32 v5, v1, rotate right one
    0xe0701300, 0x80000502, // store region 3
    0xd8d4ffe0, 0x05000001, // ds_swizzle_b32 v5, v1, FFT 0
    0xe0701400, 0x80000502, // store region 4
    0xd8d4ffff, 0x05000001, // ds_swizzle_b32 v5, v1, FFT 31
    0xe0701500, 0x80000502, // store region 5
    0xd8d4c021, 0x05000001, // rotate left one, preserve bit 0
    0xe0701600, 0x80000502,
    0xd8d4c421, 0x05000001, // rotate right one, preserve bit 0
    0xe0701700, 0x80000502,
    0xd8d4c023, 0x05000001, // rotate left one, preserve bits 0 and 1
    0xe0701800, 0x80000502,
    0xd8d4d821, 0x05000001, // same as 0xc021 (ignored bits 11 and 12)
    0xe0701900, 0x80000502,
    0x4a080281,             // v4 = lane + 1, before the in-place masked rotation
    0x92fe9d86,             // lanes 29-34
    0xd8d4c021, 0x04000004,
    0xbefe04c1,
    0xe0701a00, 0x80000402,
    0xbf810000,
};

// The wave32 program uses only the low lane count and 32-bit writes to EXEC.
static const u32 k_swizzle32_program[] = {
    0xbe8203c1, 0xbe830380,
    0xd7650001, 0x020100c1, // v_mbcnt_lo: v1 = lane
    0x34040282,             // v2 = byte address
    0xd8d4c021, 0x05000001, 0xe0701600, 0x80000502,
    0xd8d4c421, 0x05000001, 0xe0701700, 0x80000502,
    0xd8d4c023, 0x05000001, 0xe0701800, 0x80000502,
    0xd8d4d821, 0x05000001, 0xe0701900, 0x80000502,
    0x4a080281,             // v4 = lane + 1
    0xbefe03ff, 0xe0000000, // s_mov_b32 exec_lo, lanes 29-31
    0xd8d4c021, 0x04000004, // in-place, with an EXEC-off source for lane 31
    0xbefe03c1,             // s_mov_b32 exec_lo, -1
    0xe0701a00, 0x80000402,
    0xbf810000,
};

// Program M: one console wave of 64 lanes, regions as in program A. Signed integer instructions whose
// results wrap at 32 bits: v_mul_i32_i24, v_mad_i32_i24 and v_mad_i32_i16 of per-lane values, and
// s_absdiff_i32 of a difference that overflows. The HLSL path computes them with signed arithmetic DXC
// may assume doesn't overflow (its output must stay as it is while it is the oracle), so only the DXIL
// path has to get them right here.
static const u32 k_wrap_program[] = {
    0xbe8203c1,                         // 0x0: s_mov_b32 s2, -1
    0xbe830380,                         // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1,             // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1,             // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,                         // 0x18: v_lshlrev_b32 v2, 2, v1
    0xd5690004, 0x0201ff01, 0x00abcdef, // 0x1c: v_mul_lo_u32 v4, v1, 0xabcdef
    0x4a0808ff, 0x007ffff0,             // 0x28: v_add_nc_u32 v4, 0x7ffff0, v4
    0xd5690005, 0x0201ff01, 0x00013579, // 0x30: v_mul_lo_u32 v5, v1, 0x13579
    0x4a0a0aff, 0x00700000,             // 0x3c: v_add_nc_u32 v5, 0x700000, v5
    0x4a0e02ff, 0x80000010,             // 0x44: v_add_nc_u32 v7, 0x80000010, v1
    0x120c0b04,                         // 0x4c: v_mul_i32_i24 v6, v4, v5
    0xe0701000, 0x80000602,             // 0x50: buffer_store_dword v6, v2, s[0:3], 0 offen
    0xd5420006, 0x041e0b04,             // 0x58: v_mad_i32_i24 v6, v4, v5, v7
    0xe0701100, 0x80000602,             // 0x60: buffer_store_dword v6, v2, s[0:3], 0 offen offset:256
    0xd7750006, 0x041e0b04,             // 0x68: v_mad_i32_i16 v6, v4, v5, v7
    0xe0701200, 0x80000602,             // 0x70: buffer_store_dword v6, v2, s[0:3], 0 offen offset:512
    0xbe8403ff, 0x7ffffff0,             // 0x78: s_mov_b32 s4, 0x7ffffff0
    0xd7600005, 0x02010107,             // 0x80: v_readlane_b32 s5, v7, 0
    0x96060504,                         // 0x88: s_absdiff_i32 s6, s4, s5
    0x7e100206,                         // 0x8c: v_mov_b32 v8, s6
    0xe0701300, 0x80000802,             // 0x90: buffer_store_dword v8, v2, s[0:3], 0 offen offset:768
    0xbf810000,                         // 0x98: s_endpgm
};

// Program N: one console wave of 64 lanes, regions as in program A. Signed LDS minimum and maximum, with
// and without the old value: every lane's i - 32 into one dword holding 5 (minimum) and one holding -100
// (maximum), where unsigned comparisons would pick other values, and into a dword per lane holding 16 - i
// (both signs on either side).
static const u32 k_lds_signed_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32 v2, 2, v1
    0xbefc03c1,             // 0x1c: s_mov_b32 m0, -1
    0x4e0602a0,             // 0x20: v_subrev_nc_u32 v3, 32, v1
    0x4c080290,             // 0x24: v_sub_nc_u32 v4, 16, v1
    0x7e0a0280,             // 0x28: v_mov_b32 v5, 0
    0x7e0c0285,             // 0x2c: v_mov_b32 v6, 5
    0x7e0e02ff, 0xffffff9c, // 0x30: v_mov_b32 v7, 0xffffff9c (-100)
    0xd8340000, 0x00000605, // 0x38: ds_write_b32 v5, v6
    0xd8340004, 0x00000705, // 0x40: ds_write_b32 v5, v7 offset:4
    0xd8340100, 0x00000402, // 0x48: ds_write_b32 v2, v4 offset:256
    0xd8340200, 0x00000402, // 0x50: ds_write_b32 v2, v4 offset:512
    0xbf8cc07f,             // 0x58: s_waitcnt lgkmcnt(0)
    0xbf8a0000,             // 0x5c: s_barrier
    0xd8140000, 0x00000305, // 0x60: ds_min_i32 v5, v3
    0xd8180004, 0x00000305, // 0x68: ds_max_i32 v5, v3 offset:4
    0xd8940100, 0x08000302, // 0x70: ds_min_rtn_i32 v8, v2, v3 offset:256
    0xd8980200, 0x09000302, // 0x78: ds_max_rtn_i32 v9, v2, v3 offset:512
    0xbf8cc07f,             // 0x80: s_waitcnt lgkmcnt(0)
    0xbf8a0000,             // 0x84: s_barrier
    0xd8d80000, 0x0a000005, // 0x88: ds_read_b32 v10, v5
    0xd8d80004, 0x0b000005, // 0x90: ds_read_b32 v11, v5 offset:4
    0xd8d80100, 0x0c000002, // 0x98: ds_read_b32 v12, v2 offset:256
    0xd8d80200, 0x0d000002, // 0xa0: ds_read_b32 v13, v2 offset:512
    0xbf8cc07f,             // 0xa8: s_waitcnt lgkmcnt(0)
    0xe0701000, 0x80000a02, // 0xac: buffer_store_dword v10, v2, s[0:3], 0 offen
    0xe0701100, 0x80000b02, // 0xb4: buffer_store_dword v11, v2, s[0:3], 0 offen offset:256
    0xe0701200, 0x80000802, // 0xbc: buffer_store_dword v8, v2, s[0:3], 0 offen offset:512
    0xe0701300, 0x80000c02, // 0xc4: buffer_store_dword v12, v2, s[0:3], 0 offen offset:768
    0xe0701400, 0x80000902, // 0xcc: buffer_store_dword v9, v2, s[0:3], 0 offen offset:1024
    0xe0701500, 0x80000d02, // 0xd4: buffer_store_dword v13, v2, s[0:3], 0 offen offset:1280
    0xbf810000,             // 0xdc: s_endpgm
};

// Program O: one console wave of 64 lanes, regions as in program A, ray tracing against an empty
// acceleration structure. The structure's descriptor comes from the heap (s2: the heap's base, slot 1);
// its header is read as programs read it (the base rounded down to 256 bytes, plus 48: the root node
// pointer), and so is a node through a 64-bit address. Intersections of both forms get each lane's index
// as the node pointer, whose low three bits are the node's type: 0-3 triangles, 4 and 5 boxes, 6 and 7
// nothing the hardware tests. Stores both intersections' four results, the root pointer and a node's first
// and last dwords.
static const u32 k_ray_tracing_program[] = {
    0xbe880400,             // 0x0: s_mov_b64 s[8:9], s[0:1]
    0xbe8a03c1,             // 0x4: s_mov_b32 s10, -1
    0xbe8b0380,             // 0x8: s_mov_b32 s11, 0
    0xbe830380,             // 0xc: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x10: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x18: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x20: v_lshlrev_b32 v2, 2, v1
    0xf4080301, 0xfa000020, // 0x24: s_load_dwordx4 s[12:15], s[2:3], 0x20
    0xbf8cc07f,             // 0x2c: s_waitcnt lgkmcnt(0)
    0x9094880c,             // 0x30: s_lshr_b64 s[20:21], s[12:13], 8
    0x8f908814,             // 0x34: s_lshl_b64 s[16:17], s[20:21], 8
    0x8810b010,             // 0x38: s_or_b32 s16, s16, 48
    0xf4000488, 0xfa000000, // 0x3c: s_load_dword s18, s[16:17], 0x0
    0x7e060301,             // 0x44: v_mov_b32 v3, v1
    0x7e0802ff, 0x7f800000, // 0x48: v_mov_b32 v4, 0x7f800000
    0x7e0a0280,             // 0x50: v_mov_b32 v5, 0
    0x7e0c0280,             // 0x54: v_mov_b32 v6, 0
    0x7e0e0280,             // 0x58: v_mov_b32 v7, 0
    0x7e1002f2,             // 0x5c: v_mov_b32 v8, 1.0
    0x7e120280,             // 0x60: v_mov_b32 v9, 0
    0x7e140280,             // 0x64: v_mov_b32 v10, 0
    0x7e1602f2,             // 0x68: v_mov_b32 v11, 1.0
    0x7e1802ff, 0x7f800000, // 0x6c: v_mov_b32 v12, 0x7f800000
    0x7e1a02ff, 0x7f800000, // 0x74: v_mov_b32 v13, 0x7f800000
    0xbe950b81,             // 0x7c: s_brev_b32 s21, 1
    0xbe9603c1,             // 0x80: s_mov_b32 s22, -1
    0xbe9703ff, 0x890003ff, // 0x84: s_mov_b32 s23, 0x890003ff
    0xf1989f01, 0x00051803, // 0x8c: image_bvh_intersect_ray v[24:27], v[3:13], s[20:23]
    0x4a400210,             // 0x94: v_add_nc_u32 v32, s16, v1
    0x7e420211,             // 0x98: v_mov_b32 v33, s17
    0x7e4402ff, 0x7f800000, // 0x9c: v_mov_b32 v34, 0x7f800000
    0x7e460280,             // 0xa4: v_mov_b32 v35, 0
    0x7e480280,             // 0xa8: v_mov_b32 v36, 0
    0x7e4a0280,             // 0xac: v_mov_b32 v37, 0
    0x7e4c0280,             // 0xb0: v_mov_b32 v38, 0
    0x7e4e0280,             // 0xb4: v_mov_b32 v39, 0
    0x7e5002f2,             // 0xb8: v_mov_b32 v40, 1.0
    0x7e5202ff, 0x7f800000, // 0xbc: v_mov_b32 v41, 0x7f800000
    0x7e5402ff, 0x7f800000, // 0xc4: v_mov_b32 v42, 0x7f800000
    0x7e5602f2,             // 0xcc: v_mov_b32 v43, 1.0
    0xbeac0380,             // 0xd0: s_mov_b32 s44, 0
    0xbead0b81,             // 0xd4: s_brev_b32 s45, 1
    0xbeae03c1,             // 0xd8: s_mov_b32 s46, -1
    0xbeaf03ff, 0x890003ff, // 0xdc: s_mov_b32 s47, 0x890003ff
    0xf19c9f01, 0x000b1c20, // 0xe4: image_bvh64_intersect_ray v[28:31], v[32:43], s[44:47]
    0x7e280210,             // 0xec: v_mov_b32 v20, s16
    0x7e2a0211,             // 0xf0: v_mov_b32 v21, s17
    0xdc388010, 0x2c7d0014, // 0xf4: global_load_dwordx4 v[44:47], v[20:21], off offset:16
    0xbf8c0070,             // 0xfc: s_waitcnt vmcnt(0) lgkmcnt(0)
    0x7e600212,             // 0x100: v_mov_b32 v48, s18
    0xe0701000, 0x80021802, // 0x104: buffer_store_dword v24, v2, s[8:11], 0 offen
    0xe0701100, 0x80021902, // 0x10c: buffer_store_dword v25, v2, s[8:11], 0 offen offset:256
    0xe0701200, 0x80021a02, // 0x114: buffer_store_dword v26, v2, s[8:11], 0 offen offset:512
    0xe0701300, 0x80021b02, // 0x11c: buffer_store_dword v27, v2, s[8:11], 0 offen offset:768
    0xe0701400, 0x80021c02, // 0x124: buffer_store_dword v28, v2, s[8:11], 0 offen offset:1024
    0xe0701500, 0x80021d02, // 0x12c: buffer_store_dword v29, v2, s[8:11], 0 offen offset:1280
    0xe0701600, 0x80021e02, // 0x134: buffer_store_dword v30, v2, s[8:11], 0 offen offset:1536
    0xe0701700, 0x80021f02, // 0x13c: buffer_store_dword v31, v2, s[8:11], 0 offen offset:1792
    0xe0701800, 0x80023002, // 0x144: buffer_store_dword v48, v2, s[8:11], 0 offen offset:2048
    0xe0701900, 0x80022c02, // 0x14c: buffer_store_dword v44, v2, s[8:11], 0 offen offset:2304
    0xe0701a00, 0x80022f02, // 0x154: buffer_store_dword v47, v2, s[8:11], 0 offen offset:2560
    0xbf810000,             // 0x15c: s_endpgm
};

// Program P: one console wave of 64 lanes, regions as in program A. Title GPU memory read through the
// address directory (see shader/translate.h), which the bench fills (bench_init): in granule 3, the page
// at 0x1_8001_0000 is the second 64 KiB of the bench's memory buffer and the page after it the first, the
// page after that has no entry. Region 0: a global load at 0x1_8001_0000 + lane * 4. Regions 1 and 2: a
// global dwordx2 at 0x1_8001_fff0 + lane * 4 (lane 3 straddles the two pages, lanes past it read the second
// page). Region 3: a global load from the page without an entry (even lanes) and from past the directory's
// granules (odd lanes): zeros. Region 4: an indexed buffer load (stride 8, offset 4) through a descriptor
// put together at run time (its base from a VGPR) whose 40 records end before the last lanes' indices
// (OOB_SELECT 1, index checked): zeros past them. Regions 5 and 6: a raw buffer dwordx2 (OOB_SELECT 3) at
// 0x1_8001_fff8 + lane * 4 through a descriptor of 256 bytes: lane 1 straddles the pages, dwords from byte
// 256 on read 0. Regions 7-10: four dwords crossing the same page boundary at three different splits.
// Regions 11-14: four dwords from descriptor slots 32-40, skipping the shadow's kind at each slot end.
static const u32 k_directory_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32 v2, 2, v1
    0x4a0804ff, 0x80010000, // 0x1c: v_add_nc_u32 v4, 0x80010000, v2
    0x7e0a0281,             // 0x24: v_mov_b32 v5, 1
    0xdc308000, 0x067d0004, // 0x28: global_load_dword v6, v[4:5], off
    0x4a1004ff, 0x8001fff0, // 0x30: v_add_nc_u32 v8, 0x8001fff0, v2
    0x7e120281,             // 0x38: v_mov_b32 v9, 1
    0xdc348000, 0x0a7d0008, // 0x3c: global_load_dwordx2 v[10:11], v[8:9], off
    0x4a1804ff, 0x80030000, // 0x44: v_add_nc_u32 v12, 0x80030000, v2
    0x361a0281,             // 0x4c: v_and_b32 v13, 1, v1
    0x341a1a89,             // 0x50: v_lshlrev_b32 v13, 9, v13
    0x381a1a81,             // 0x54: v_or_b32 v13, 1, v13
    0xdc308000, 0x0e7d000c, // 0x58: global_load_dword v14, v[12:13], off
    0x7e2802ff, 0x80010000, // 0x60: v_mov_b32 v20, 0x80010000
    0x7e180514,             // 0x68: v_readfirstlane_b32 s12, v20
    0xbe8d03ff, 0x00080001, // 0x6c: s_mov_b32 s13, 0x80001
    0xbe8e03a8,             // 0x74: s_mov_b32 s14, 40
    0xbe8f03ff, 0x10000000, // 0x78: s_mov_b32 s15, 0x10000000
    0xe0302004, 0x80030f01, // 0x80: buffer_load_dword v15, v1, s[12:15], 0 idxen offset:4
    0xbe9003ff, 0x8001fff8, // 0x88: s_mov_b32 s16, 0x8001fff8
    0xbe910381,             // 0x90: s_mov_b32 s17, 1
    0xbe9203ff, 0x00000100, // 0x94: s_mov_b32 s18, 0x100
    0xbe9303ff, 0x30000000, // 0x9c: s_mov_b32 s19, 0x30000000
    0xe0341000, 0x80041002, // 0xa4: buffer_load_dwordx2 v[16:17], v2, s[16:19], 0 offen
    0xdc388000, 0x167d0008, // global_load_dwordx4 v[22:25], v[8:9], off
    0x4a3404ff, 0x80040400, // v_add_nc_u32 v26, 0x80040400, v2
    0x7e360281,             // v_mov_b32 v27, 1
    0xdc388000, 0x1c7d001a, // global_load_dwordx4 v[28:31], v[26:27], off
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0xe0701000, 0x80000602, // buffer_store_dword v6, v2, s[0:3], 0 offen
    0xe0701100, 0x80000a02, // buffer_store_dword v10, v2, s[0:3], 0 offen offset:256
    0xe0701200, 0x80000b02, // buffer_store_dword v11, v2, s[0:3], 0 offen offset:512
    0xe0701300, 0x80000e02, // buffer_store_dword v14, v2, s[0:3], 0 offen offset:768
    0xe0701400, 0x80000f02, // buffer_store_dword v15, v2, s[0:3], 0 offen offset:1024
    0xe0701500, 0x80001002, // buffer_store_dword v16, v2, s[0:3], 0 offen offset:1280
    0xe0701600, 0x80001102, // buffer_store_dword v17, v2, s[0:3], 0 offen offset:1536
    0xe0701700, 0x80001602, // buffer_store_dword v22, v2, s[0:3], 0 offen offset:1792
    0xe0701800, 0x80001702, // buffer_store_dword v23, v2, s[0:3], 0 offen offset:2048
    0xe0701900, 0x80001802, // buffer_store_dword v24, v2, s[0:3], 0 offen offset:2304
    0xe0701a00, 0x80001902, // buffer_store_dword v25, v2, s[0:3], 0 offen offset:2560
    0xe0701b00, 0x80001c02, // buffer_store_dword v28, v2, s[0:3], 0 offen offset:2816
    0xe0701c00, 0x80001d02, // buffer_store_dword v29, v2, s[0:3], 0 offen offset:3072
    0xe0701d00, 0x80001e02, // buffer_store_dword v30, v2, s[0:3], 0 offen offset:3328
    0xe0701e00, 0x80001f02, // buffer_store_dword v31, v2, s[0:3], 0 offen offset:3584
    0xbf810000,             // s_endpgm
};

// Program Q: one console wave of 64 lanes, regions as in program A. Constant data in the code at code
// addresses known only at run time. Region 0: a global load at a table's code address (s_getpc_b64 plus an
// offset) plus (lane & 7) * 4. Regions 1 and 2: scalar buffer loads through a descriptor whose base is one
// of two tables' code addresses, picked by a branch the translator can't decide (s6 is lane 0's index, 0,
// at run time: the second table), at (3 & 7) * 4 (the fourth dword) and at 16, the descriptor's size
// (zero).
static const u32 k_code_data_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32 v2, 2, v1
    0x36060287,             // 0x1c: v_and_b32 v3, 7, v1
    0x34060682,             // 0x20: v_lshlrev_b32 v3, 2, v3
    0xbe841f00,             // 0x24: s_getpc_b64 s[4:5]
    0x8004ff04, 0x000000a0, // 0x28: s_add_u32 s4, s4, 0xa0 (table)
    0x82058005,             // 0x30: s_addc_u32 s5, s5, 0
    0xd70f6a06, 0x02000903, // 0x34: v_add_co_u32 v6, vcc_lo, v3, s4
    0xd5286a07, 0x01a80a80, // 0x3c: v_add_co_ci_u32 v7, vcc_lo, 0, s5, vcc_lo
    0xdc308000, 0x087d0006, // 0x44: global_load_dword v8, v[6:7], off
    0x7e0c0501,             // 0x4c: v_readfirstlane_b32 s6, v1
    0x4a160283,             // 0x50: v_add_nc_u32 v11, 3, v1
    0x7e0e050b,             // 0x54: v_readfirstlane_b32 s7, v11
    0xbf068006,             // 0x58: s_cmp_eq_u32 s6, 0
    0xbf850004,             // 0x5c: s_cbranch_scc1 0x70
    0xbe881f00,             // 0x60: s_getpc_b64 s[8:9]
    0x8008ff08, 0x00000064, // 0x64: s_add_u32 s8, s8, 0x64 (table)
    0xbf820003,             // 0x6c: s_branch 0x7c
    0xbe881f00,             // 0x70: s_getpc_b64 s[8:9]
    0x8008ff08, 0x00000074, // 0x74: s_add_u32 s8, s8, 0x74 (table 2)
    0xbe890380,             // 0x7c: s_mov_b32 s9, 0
    0xbe8a0390,             // 0x80: s_mov_b32 s10, 16
    0xbe8b0380,             // 0x84: s_mov_b32 s11, 0
    0x870c8707,             // 0x88: s_and_b32 s12, s7, 7
    0x8f0c820c,             // 0x8c: s_lshl_b32 s12, s12, 2
    0xf4200344, 0x18000000, // 0x90: s_buffer_load_dword s13, s[8:11], s12
    0xf4200384, 0xfa000010, // 0x98: s_buffer_load_dword s14, s[8:11], 0x10
    0xbf8c0070,             // 0xa0: s_waitcnt vmcnt(0) lgkmcnt(0)
    0x7e12020d,             // 0xa4: v_mov_b32 v9, s13
    0x7e14020e,             // 0xa8: v_mov_b32 v10, s14
    0xe0701000, 0x80000802, // 0xac: buffer_store_dword v8, v2, s[0:3], 0 offen
    0xe0701100, 0x80000902, // 0xb4: buffer_store_dword v9, v2, s[0:3], 0 offen offset:256
    0xe0701200, 0x80000a02, // 0xbc: buffer_store_dword v10, v2, s[0:3], 0 offen offset:512
    0xbf810000,             // 0xc4: s_endpgm
    0x11111111, 0x22222222, 0x33333333, 0x44444444, // 0xc8: table
    0x55555555, 0x66666666, 0x77777777, 0x88888888,
    0xa1a1a1a1, 0xa2a2a2a2, 0xa3a3a3a3, 0xa4a4a4a4, // 0xe8: table 2
    0xa5a5a5a5, 0xa6a6a6a6, 0xa7a7a7a7, 0xa8a8a8a8,
};

// Program S: one console wave of 64 lanes, regions as in program A. 64-bit bit reverses of constants (one a
// literal, its high dword 0) and of lanes 5 and 40's indices, read into the registers it writes.
static const u32 k_brev64_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x10: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x18: v_lshlrev_b32_e32 v2, 2, v1
    0xbe8403ff, 0x12345678, // 0x1c: s_mov_b32 s4, 0x12345678
    0xbe8503ff, 0x9abcdef0, // 0x24: s_mov_b32 s5, 0x9abcdef0
    0xbe860c04,             // 0x2c: s_brev_b64 s[6:7], s[4:5]
    0x7e060206,             // 0x30: v_mov_b32_e32 v3, s6
    0xe0701000, 0x80000302, // 0x34: buffer_store_dword v3, v2, s[0:3], 0 offen
    0x7e060207,             // 0x3c: v_mov_b32_e32 v3, s7
    0xe0701100, 0x80000302, // 0x40: buffer_store_dword v3, v2, s[0:3], 0 offen offset:256
    0xbe880cff, 0x50ebc4bc, // 0x48: s_brev_b64 s[8:9], 0x50ebc4bc
    0x7e060208,             // 0x50: v_mov_b32_e32 v3, s8
    0xe0701200, 0x80000302, // 0x54: buffer_store_dword v3, v2, s[0:3], 0 offen offset:512
    0x7e060209,             // 0x5c: v_mov_b32_e32 v3, s9
    0xe0701300, 0x80000302, // 0x60: buffer_store_dword v3, v2, s[0:3], 0 offen offset:768
    0xd760000a, 0x02010b01, // 0x68: v_readlane_b32 s10, v1, 5
    0xd760000b, 0x02015101, // 0x70: v_readlane_b32 s11, v1, 40
    0xbe8a0c0a,             // 0x78: s_brev_b64 s[10:11], s[10:11]
    0x7e06020a,             // 0x7c: v_mov_b32_e32 v3, s10
    0xe0701400, 0x80000302, // 0x80: buffer_store_dword v3, v2, s[0:3], 0 offen offset:1024
    0x7e06020b,             // 0x88: v_mov_b32_e32 v3, s11
    0xe0701500, 0x80000302, // 0x8c: buffer_store_dword v3, v2, s[0:3], 0 offen offset:1280
    0xbf810000,             // 0x94: s_endpgm
};

// Program T: one console wave of 32 lanes, regions as in program A. Three-XOR swaps of a lane mask with data:
// of single dwords, of two (the mask's high dword data), with a read of the second register between the
// first two XORs, and with a compare in between whose wave32 mask result names a register pair reaching
// into the swap's registers. And SCC after the third XOR, which tests the result in its own form: zero data
// that was swapped with a mask, and a mask of no lanes that was swapped with data.
static const u32 k_mask_swaps_program[] = {
    0xbe8203c1,             // 0x0: s_mov_b32 s2, -1
    0xbe830380,             // 0x4: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x8: v_mbcnt_lo_u32_b32 v1, -1, 0
    0x34040282,             // 0x10: v_lshlrev_b32_e32 v2, 2, v1
    0xd4c40004, 0x0202028a, // 0x14: v_cmp_gt_u32_e64 s4, 10, v1
    0xbe8503ff, 0x12345678, // 0x1c: s_mov_b32 s5, 0x12345678
    0x89040504,             // 0x24: s_xor_b32 s4, s4, s5
    0x89050504,             // 0x28: s_xor_b32 s5, s4, s5
    0x89040504,             // 0x2c: s_xor_b32 s4, s4, s5
    0x7e060204,             // 0x30: v_mov_b32_e32 v3, s4
    0xe0701000, 0x80000302, // 0x34: buffer_store_dword v3, v2, s[0:3], 0 offen
    0xd5010003, 0x00150280, // 0x3c: v_cndmask_b32_e64 v3, 0, 1, s5
    0xe0701100, 0x80000302, // 0x44: buffer_store_dword v3, v2, s[0:3], 0 offen offset:256
    0xd4c10006, 0x02020294, // 0x4c: v_cmp_lt_u32_e64 s6, 20, v1
    0xbe8703ff, 0x0000abcd, // 0x54: s_mov_b32 s7, 0xabcd
    0xbe8803ff, 0x11111111, // 0x5c: s_mov_b32 s8, 0x11111111
    0xbe8903ff, 0x00002222, // 0x64: s_mov_b32 s9, 0x2222
    0x89860806,             // 0x6c: s_xor_b64 s[6:7], s[6:7], s[8:9]
    0x89880806,             // 0x70: s_xor_b64 s[8:9], s[6:7], s[8:9]
    0x89860806,             // 0x74: s_xor_b64 s[6:7], s[6:7], s[8:9]
    0x7e060206,             // 0x78: v_mov_b32_e32 v3, s6
    0xe0701200, 0x80000302, // 0x7c: buffer_store_dword v3, v2, s[0:3], 0 offen offset:512
    0x7e060207,             // 0x84: v_mov_b32_e32 v3, s7
    0xe0701300, 0x80000302, // 0x88: buffer_store_dword v3, v2, s[0:3], 0 offen offset:768
    0xd5010003, 0x00210280, // 0x90: v_cndmask_b32_e64 v3, 0, 1, s8
    0xe0701400, 0x80000302, // 0x98: buffer_store_dword v3, v2, s[0:3], 0 offen offset:1024
    0x7e060209,             // 0xa0: v_mov_b32_e32 v3, s9
    0xe0701500, 0x80000302, // 0xa4: buffer_store_dword v3, v2, s[0:3], 0 offen offset:1280
    0xd4c4000a, 0x02020285, // 0xac: v_cmp_gt_u32_e64 s10, 5, v1
    0xbe8b03ff, 0x0000600d, // 0xb4: s_mov_b32 s11, 0x600d
    0x890a0b0a,             // 0xbc: s_xor_b32 s10, s10, s11
    0xbe8c030b,             // 0xc0: s_mov_b32 s12, s11
    0x890b0b0a,             // 0xc4: s_xor_b32 s11, s10, s11
    0x890a0b0a,             // 0xc8: s_xor_b32 s10, s10, s11
    0x7e06020a,             // 0xcc: v_mov_b32_e32 v3, s10
    0xe0701600, 0x80000302, // 0xd0: buffer_store_dword v3, v2, s[0:3], 0 offen offset:1536
    0xd5010003, 0x002d0280, // 0xd8: v_cndmask_b32_e64 v3, 0, 1, s11
    0xe0701700, 0x80000302, // 0xe0: buffer_store_dword v3, v2, s[0:3], 0 offen offset:1792
    0x7e06020c,             // 0xe8: v_mov_b32_e32 v3, s12
    0xe0701800, 0x80000302, // 0xec: buffer_store_dword v3, v2, s[0:3], 0 offen offset:2048
    0xbe9003ff, 0x00007777, // 0xf4: s_mov_b32 s16, 0x7777
    0xd4c40011, 0x02020287, // 0xfc: v_cmp_gt_u32_e64 s17, 7, v1
    0x89101110,             // 0x104: s_xor_b32 s16, s16, s17
    0xd4c4000f, 0x02020283, // 0x108: v_cmp_gt_u32_e64 s15, 3, v1
    0x89111110,             // 0x110: s_xor_b32 s17, s16, s17
    0x89101110,             // 0x114: s_xor_b32 s16, s16, s17
    0xd5010003, 0x00410280, // 0x118: v_cndmask_b32_e64 v3, 0, 1, s16
    0xe0701900, 0x80000302, // 0x120: buffer_store_dword v3, v2, s[0:3], 0 offen offset:2304
    0x7e060211,             // 0x128: v_mov_b32_e32 v3, s17
    0xe0701a00, 0x80000302, // 0x12c: buffer_store_dword v3, v2, s[0:3], 0 offen offset:2560
    0xd5010003, 0x003d0280, // 0x134: v_cndmask_b32_e64 v3, 0, 1, s15
    0xe0701b00, 0x80000302, // 0x13c: buffer_store_dword v3, v2, s[0:3], 0 offen offset:2816
    0xd4c40012, 0x02020289, // 0x144: v_cmp_gt_u32_e64 s18, 9, v1
    0xbe930380,             // 0x14c: s_mov_b32 s19, 0
    0x89121312,             // 0x150: s_xor_b32 s18, s18, s19
    0x89131312,             // 0x154: s_xor_b32 s19, s18, s19
    0x89121312,             // 0x158: s_xor_b32 s18, s18, s19
    0x85148281,             // 0x15c: s_cselect_b32 s20, 1, 2
    0x7e060214,             // 0x160: v_mov_b32_e32 v3, s20
    0xe0701c00, 0x80000302, // 0x164: buffer_store_dword v3, v2, s[0:3], 0 offen offset:3072
    0xd5010003, 0x004d0280, // 0x16c: v_cndmask_b32_e64 v3, 0, 1, s19
    0xe0701d00, 0x80000302, // 0x174: buffer_store_dword v3, v2, s[0:3], 0 offen offset:3328
    0xbe9503ff, 0x00007777, // 0x17c: s_mov_b32 s21, 0x7777
    0xd4c10016, 0x020202bf, // 0x184: v_cmp_lt_u32_e64 s22, 63, v1
    0x89151615,             // 0x18c: s_xor_b32 s21, s21, s22
    0x89161615,             // 0x190: s_xor_b32 s22, s21, s22
    0x89151615,             // 0x194: s_xor_b32 s21, s21, s22
    0x85148281,             // 0x198: s_cselect_b32 s20, 1, 2
    0x7e060214,             // 0x19c: v_mov_b32_e32 v3, s20
    0xe0701e00, 0x80000302, // 0x1a0: buffer_store_dword v3, v2, s[0:3], 0 offen offset:3584
    0x7e060216,             // 0x1a8: v_mov_b32_e32 v3, s22
    0xe0701f00, 0x80000302, // 0x1ac: buffer_store_dword v3, v2, s[0:3], 0 offen offset:3840
    0xbf810000,             // 0x1b4: s_endpgm
};

// Program U: one console wave of 64 lanes, regions as in program A. Three loops whose counter takes the
// first dword of a descriptor loaded from the heap (s2: the heap's base), and whose second dword they
// change: when the loop ends, v3 copies it, a descriptor dword if the loop never ran; when it is left
// early, a value. v3 + 7 is stored. The loops run 0 times, 3 times, and 3 times left in the second.
static const u32 k_loop_descriptor_program[] = {
    0xbe880400,             // 0x0: s_mov_b64 s[8:9], s[0:1]
    0xbe8a03c1,             // 0x4: s_mov_b32 s10, -1
    0xbe8b0380,             // 0x8: s_mov_b32 s11, 0
    0xbe830380,             // 0xc: s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // 0x10: v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // 0x18: v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // 0x20: v_lshlrev_b32_e32 v2, 2, v1
    0xf4080301, 0xfa000000, // 0x24: s_load_dwordx4 s[12:15], s[2:3], 0x0
    0xbf8cc07f,             // 0x2c: s_waitcnt lgkmcnt(0)
    0xb0100000,             // 0x30: s_movk_i32 s16, 0x0
    0xb0110063,             // 0x34: s_movk_i32 s17, 0x63
    0xbe8c0380,             // 0x38: s_mov_b32 s12, 0
    0xbf820001,             // 0x3c: s_branch head0
    0x800c810c,             // 0x40: s_add_u32 s12, s12, 1
    0xbf09100c,             // 0x44: s_cmp_ge_u32 s12, s16
    0xbf840002,             // 0x48: s_cbranch_scc0 body0
    0x7e06020d,             // 0x4c: v_mov_b32_e32 v3, s13
    0xbf820005,             // 0x50: s_branch exit0
    0x800dff0c, 0x00000064, // 0x54: s_add_u32 s13, s12, 0x64
    0xbf06110c,             // 0x5c: s_cmp_eq_u32 s12, s17
    0xbf84fff7,             // 0x60: s_cbranch_scc0 back0
    0x7e06020d,             // 0x64: v_mov_b32_e32 v3, s13
    0x4a080687,             // 0x68: v_add_nc_u32_e32 v4, 7, v3
    0xe0701000, 0x80020402, // 0x6c: buffer_store_dword v4, v2, s[8:11], 0 offen
    0xf4080301, 0xfa000000, // 0x74: s_load_dwordx4 s[12:15], s[2:3], 0x0
    0xbf8cc07f,             // 0x7c: s_waitcnt lgkmcnt(0)
    0xb0100003,             // 0x80: s_movk_i32 s16, 0x3
    0xb0110063,             // 0x84: s_movk_i32 s17, 0x63
    0xbe8c0380,             // 0x88: s_mov_b32 s12, 0
    0xbf820001,             // 0x8c: s_branch head1
    0x800c810c,             // 0x90: s_add_u32 s12, s12, 1
    0xbf09100c,             // 0x94: s_cmp_ge_u32 s12, s16
    0xbf840002,             // 0x98: s_cbranch_scc0 body1
    0x7e06020d,             // 0x9c: v_mov_b32_e32 v3, s13
    0xbf820005,             // 0xa0: s_branch exit1
    0x800dff0c, 0x00000064, // 0xa4: s_add_u32 s13, s12, 0x64
    0xbf06110c,             // 0xac: s_cmp_eq_u32 s12, s17
    0xbf84fff7,             // 0xb0: s_cbranch_scc0 back1
    0x7e06020d,             // 0xb4: v_mov_b32_e32 v3, s13
    0x4a080687,             // 0xb8: v_add_nc_u32_e32 v4, 7, v3
    0xe0701100, 0x80020402, // 0xbc: buffer_store_dword v4, v2, s[8:11], 0 offen offset:256
    0xf4080301, 0xfa000000, // 0xc4: s_load_dwordx4 s[12:15], s[2:3], 0x0
    0xbf8cc07f,             // 0xcc: s_waitcnt lgkmcnt(0)
    0xb0100003,             // 0xd0: s_movk_i32 s16, 0x3
    0xb0110001,             // 0xd4: s_movk_i32 s17, 0x1
    0xbe8c0380,             // 0xd8: s_mov_b32 s12, 0
    0xbf820001,             // 0xdc: s_branch head2
    0x800c810c,             // 0xe0: s_add_u32 s12, s12, 1
    0xbf09100c,             // 0xe4: s_cmp_ge_u32 s12, s16
    0xbf840002,             // 0xe8: s_cbranch_scc0 body2
    0x7e06020d,             // 0xec: v_mov_b32_e32 v3, s13
    0xbf820005,             // 0xf0: s_branch exit2
    0x800dff0c, 0x00000064, // 0xf4: s_add_u32 s13, s12, 0x64
    0xbf06110c,             // 0xfc: s_cmp_eq_u32 s12, s17
    0xbf84fff7,             // 0x100: s_cbranch_scc0 back2
    0x7e06020d,             // 0x104: v_mov_b32_e32 v3, s13
    0x4a080687,             // 0x108: v_add_nc_u32_e32 v4, 7, v3
    0xe0701200, 0x80020402, // 0x10c: buffer_store_dword v4, v2, s[8:11], 0 offen offset:512
    0xbf810000,             // 0x114: s_endpgm
};

// Program V: one console wave of 64 lanes; the heap's base in s2. Reads and writes through a heap buffer
// descriptor (slot BIAS_VIEW_SLOT) whose base is 8 bytes past a 16-byte boundary: its desktop raw view
// starts at the boundary, and the program reaches the base through the bias it reads from the shadow (see
// SHADER_SHADOW_BIAS_SHIFT). The view covers region 15 of the output, which starts with BIAS_PATTERN + n
// in dword n; the descriptor has 16 bytes of records and a stride of 4. Loads, each stored in a region of
// its own: offsets 0, 4, 12, 16 (past the end), -4 (before the base), a dwordx2 at 4, index 1, and scalar
// loads at 0, 16 and -4 (a negative soffset). Then 0x77 is stored at offsets 0, 16 and -4: only the first
// lands. Region 7 adds a second indexed read with the count replaced by slot dword 4 (zero).
// The fields still name the same slot but aren't adjacent: reusing the original count would add data.
static const u32 k_raw_view_bias_program[] = {
    0xbe880400,             // s_mov_b64 s[8:9], s[0:1]
    0xbe8a03c1,             // s_mov_b32 s10, -1
    0xbe8b0380,             // s_mov_b32 s11, 0
    0xbe830380,             // s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // v_lshlrev_b32_e32 v2, 2, v1
    0xf4080301, 0xfa0000c0, // s_load_dwordx4 s[12:15], s[2:3], 0xc0
    0x7e060280,             // v_mov_b32_e32 v3, 0
    0x7e1002c4,             // v_mov_b32_e32 v8, -4
    0x7e180281,             // v_mov_b32_e32 v12, 1
    0xbe9203c4,             // s_mov_b32 s18, -4
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0301000, 0x80030403, // buffer_load_dword v4, v3, s[12:15], 0 offen
    0xe0301004, 0x80030503, // buffer_load_dword v5, v3, s[12:15], 0 offen offset:4
    0xe030100c, 0x80030603, // buffer_load_dword v6, v3, s[12:15], 0 offen offset:12
    0xe0301010, 0x80030703, // buffer_load_dword v7, v3, s[12:15], 0 offen offset:16
    0xe0301000, 0x80030908, // buffer_load_dword v9, v8, s[12:15], 0 offen
    0xe0341004, 0x80030a03, // buffer_load_dwordx2 v[10:11], v3, s[12:15], 0 offen offset:4
    0xe0302000, 0x80030d0c, // buffer_load_dword v13, v12, s[12:15], 0 idxen
    0xf4200406, 0xfa000000, // s_buffer_load_dword s16, s[12:15], 0x0
    0xf4200446, 0xfa000010, // s_buffer_load_dword s17, s[12:15], 0x10
    0xf42004c6, 0x24000000, // s_buffer_load_dword s19, s[12:15], s18
    0xf4280506, 0xfa000008, // s_buffer_load_dwordx4 s[20:23], s[12:15], 0x8 (straddles 16-byte end)
    0xbf8c0070,             // s_waitcnt vmcnt(0) lgkmcnt(0)
    0xf4000381, 0xfa0000d0, // s_load_dword s14, s[2:3], 0xd0
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xe0302000, 0x8003100c, // buffer_load_dword v16, v12, s[12:15], 0 idxen
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0x4a1a210d,             // v_add_nc_u32 v13, v13, v16
    0xe0701000, 0x80020402, // buffer_store_dword v4, v2, s[8:11], 0 offen
    0xe0701100, 0x80020502, // buffer_store_dword v5, v2, s[8:11], 0 offen offset:256
    0xe0701200, 0x80020602, // buffer_store_dword v6, v2, s[8:11], 0 offen offset:512
    0xe0701300, 0x80020702, // buffer_store_dword v7, v2, s[8:11], 0 offen offset:768
    0xe0701400, 0x80020902, // buffer_store_dword v9, v2, s[8:11], 0 offen offset:1024
    0xe0701500, 0x80020a02, // buffer_store_dword v10, v2, s[8:11], 0 offen offset:1280
    0xe0701600, 0x80020b02, // buffer_store_dword v11, v2, s[8:11], 0 offen offset:1536
    0xe0701700, 0x80020d02, // buffer_store_dword v13, v2, s[8:11], 0 offen offset:1792
    0x7e1c0210,             // v_mov_b32_e32 v14, s16
    0xe0701800, 0x80020e02, // buffer_store_dword v14, v2, s[8:11], 0 offen offset:2048
    0x7e1c0211,             // v_mov_b32_e32 v14, s17
    0xe0701900, 0x80020e02, // buffer_store_dword v14, v2, s[8:11], 0 offen offset:2304
    0x7e1c0213,             // v_mov_b32_e32 v14, s19
    0xe0701a00, 0x80020e02, // buffer_store_dword v14, v2, s[8:11], 0 offen offset:2560
    0x7e1c0214,             // v_mov_b32_e32 v14, s20
    0xe0701b00, 0x80020e02, // buffer_store_dword v14, v2, s[8:11], 0 offen offset:2816
    0x7e1c0215,             // v_mov_b32_e32 v14, s21
    0xe0701c00, 0x80020e02, // buffer_store_dword v14, v2, s[8:11], 0 offen offset:3072
    0x7e1c0216,             // v_mov_b32_e32 v14, s22
    0xe0701d00, 0x80020e02, // buffer_store_dword v14, v2, s[8:11], 0 offen offset:3328
    0x7e1c0217,             // v_mov_b32_e32 v14, s23
    0xe0701e00, 0x80020e02, // buffer_store_dword v14, v2, s[8:11], 0 offen offset:3584
    0x7e1e02ff, 0x00000077, // v_mov_b32_e32 v15, 0x77
    0xe0701000, 0x80030f03, // buffer_store_dword v15, v3, s[12:15], 0 offen
    0xe0701010, 0x80030f03, // buffer_store_dword v15, v3, s[12:15], 0 offen offset:16
    0xe0701000, 0x80030f08, // buffer_store_dword v15, v8, s[12:15], 0 offen
    0xbf810000,             // s_endpgm
};

// Program W: one console wave of 64 lanes; the heap's base in s2. Image stores, then loads, through heap
// image descriptors (slots IMAGE_VIEW_SLOT and the two after) of read-write views of 64x1 textures in
// R32_UINT, R32_FLOAT and R16_SINT, whose shadow records give each view's element type (see
// SHADER_SHADOW_ELEMENT_SHIFT): 0x3E8 + lane (bits a float view would flush as a denormal), lane + 0.5 and
// ~lane as 16-bit data (a negative 16-bit integer, sign-extended for the signed view). Each lane reads its
// texel back: regions 0-2.
static const u32 k_image_elements_program[] = {
    0xbe880400,             // s_mov_b64 s[8:9], s[0:1]
    0xbe8a03c1,             // s_mov_b32 s10, -1
    0xbe8b0380,             // s_mov_b32 s11, 0
    0xbe830380,             // s_mov_b32 s3, 0
    0xd7650001, 0x020100c1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0xd7660001, 0x020202c1, // v_mbcnt_hi_u32_b32 v1, -1, v1
    0x34040282,             // v_lshlrev_b32_e32 v2, 2, v1
    0xf40c0301, 0xfa0000e0, // s_load_dwordx8 s[12:19], s[2:3], 0xe0
    0xf40c0501, 0xfa000100, // s_load_dwordx8 s[20:27], s[2:3], 0x100
    0xf40c0701, 0xfa000120, // s_load_dwordx8 s[28:35], s[2:3], 0x120
    0x7e0a0301,             // v_mov_b32_e32 v5, v1
    0x7e0c0280,             // v_mov_b32_e32 v6, 0
    0x4a0602ff, 0x000003e8, // v_add_nc_u32_e32 v3, 0x3e8, v1
    0x7e080d01,             // v_cvt_f32_u32_e32 v4, v1
    0x060808f0,             // v_add_f32_e32 v4, 0.5, v4
    0x7e0e6f01,             // v_not_b32_e32 v7, v1
    0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
    0xf0201108, 0x00030305, // image_store v3, v[5:6], s[12:19] dmask:0x1 dim:2D unorm
    0xf0201108, 0x00050405, // image_store v4, v[5:6], s[20:27] dmask:0x1 dim:2D unorm
    0xf0201108, 0x80070705, // image_store v7, v[5:6], s[28:35] dmask:0x1 dim:2D unorm d16
    0xbbfd0000,             // s_waitcnt_vscnt null, 0x0
    0xf0001108, 0x00030805, // image_load v8, v[5:6], s[12:19] dmask:0x1 dim:2D unorm
    0xf0001108, 0x00050905, // image_load v9, v[5:6], s[20:27] dmask:0x1 dim:2D unorm
    0xf0001108, 0x80070a05, // image_load v10, v[5:6], s[28:35] dmask:0x1 dim:2D unorm d16
    0xbf8c3f70,             // s_waitcnt vmcnt(0)
    0xe0701000, 0x80020802, // buffer_store_dword v8, v2, s[8:11], 0 offen
    0xe0701100, 0x80020902, // buffer_store_dword v9, v2, s[8:11], 0 offen offset:256
    0xe0701200, 0x80020a02, // buffer_store_dword v10, v2, s[8:11], 0 offen offset:512
    0xbf810000,             // s_endpgm
};

// Program X: two console waves (128 threads, 2 desktop wave32s) with an LDS write followed by an LDS read
// inside a wave-divergent branch (wave 0 only -> emits dx.op.barrier(80, 8) without sync), followed by
// s_barrier where both waves converge and read LDS.
static const u32 k_divergent_lds_program[] = {
    0xbe8203c1,             // 0x00: s_mov_b32 s2, -1
    0xbe830380,             // 0x04: s_mov_b32 s3, 0
    0xd4c40008, 0x000200c0, // 0x08: v_cmp_gt_u32 s[8:9], 64, v0
    0xbefe0408,             // 0x10: s_mov_b64 exec, s[8:9]
    0xbf88000c,             // 0x14: s_cbranch_execz +12 (to 0x48)
    0x34020082,             // 0x18: v_lshlrev_b32 v1, 2, v0
    0x4a0400ff, 0x00000100, // 0x1c: v_add_nc_u32 v2, 0x100, v0
    0xd8340000, 0x00000201, // 0x24: ds_write_b32 v1, v2
    0xbf8cc07f,             // 0x2c: s_waitcnt lgkmcnt(0)
    0xd8d80000, 0x03000001, // 0x30: ds_read_b32 v3, v1
    0xbf8cc07f,             // 0x38: s_waitcnt lgkmcnt(0)
    0x4a060681,             // 0x3c: v_add_nc_u32 v3, 1, v3
    0xd8340000, 0x00000301, // 0x40: ds_write_b32 v1, v3
    0xbefe04c1,             // 0x48: s_mov_b64 exec, -1
    0xbf8a0000,             // 0x4c: s_barrier
    0x360800bf,             // 0x50: v_and_b32 v4, 63, v0
    0x34080882,             // 0x54: v_lshlrev_b32 v4, 2, v4
    0xd8d80000, 0x05000004, // 0x58: ds_read_b32 v5, v4
    0xbf8cc07f,             // 0x60: s_waitcnt lgkmcnt(0)
    0x34020082,             // 0x64: v_lshlrev_b32 v1, 2, v0
    0xe0701000, 0x80000501, // 0x68: buffer_store_dword v5, v1, s[0:3], 0 offen
    0xbf810000,             // 0x70: s_endpgm
};

// Program Y: two console waves (128 threads, 2 desktop wave32s) where wave 0 runs a loop past the compute
// cap (10000 > 8192 iterations) before s_barrier while wave 1 reaches s_barrier immediately. Both paths
// must break out of the loop rather than returning early so wave 1 does not deadlock at s_barrier.
static const u32 k_capped_barrier_program[] = {
    0xbe8203c1,             // 0x00: s_mov_b32 s2, -1
    0xbe830380,             // 0x04: s_mov_b32 s3, 0
    0xd4c40008, 0x000200c0, // 0x08: v_cmp_gt_u32 s[8:9], 64, v0
    0xbefe0408,             // 0x10: s_mov_b64 exec, s[8:9]
    0xbf880008,             // 0x14: s_cbranch_execz +8 (to 0x38)
    0x4a0800ff, 0x00002710, // 0x18: v_add_nc_u32 v4, 10000, v0
    0x7e140504,             // 0x20: v_readfirstlane_b32 s10, v4
    0x800ac10a,             // 0x24: s_add_u32 s10, s10, -1
    0xbf01800a,             // 0x28: s_cmp_lg_i32 s10, 0
    0xbf85fffd,             // 0x2c: s_cbranch_scc1 -3 (to 0x24)
    0x7e060281,             // 0x30: v_mov_b32 v3, 1
    0xbf800000,             // 0x34: s_nop 0
    0xbefe04c1,             // 0x38: s_mov_b64 exec, -1
    0xbf8a0000,             // 0x3c: s_barrier
    0x34020082,             // 0x40: v_lshlrev_b32 v1, 2, v0
    0x4a0400ff, 0x00000042, // 0x44: v_add_nc_u32 v2, 0x42, v0
    0xe0701000, 0x80000201, // 0x4c: buffer_store_dword v2, v1, s[0:3], 0 offen
    0xbf810000,             // 0x54: s_endpgm
};

#define UNWRITTEN    0xDEADBEEFu // what the output buffer starts with
#define OUTPUT_BYTES 4096

// The memory program P reads through the address directory: two pages (DIRECTORY_MEMORY_BYTES), the dword
// at byte m holding directory_memory(m). Title page 0x1_8001_0000 is its second page, the page after its
// first; heap slots DIRECTORY_VIEW_BASE (the null view) and the one after (the memory) are the views.
#define DIRECTORY_MEMORY_BYTES 0x20000u
#define DIRECTORY_VIEW_BASE    4u
#define DIRECTORY_FIRST_PAGE   0x180010000ull

// Program V's heap buffer descriptor: slot BIAS_VIEW_SLOT, a raw view of the output from region 15 (16-byte
// aligned), its base BIAS_VIEW_BIAS bytes further, BIAS_VIEW_RECORDS bytes of records.
#define BIAS_VIEW_SLOT    (DIRECTORY_VIEW_BASE + 2)
#define BIAS_VIEW_REGION  15u
#define BIAS_VIEW_BIAS    8u
#define BIAS_VIEW_RECORDS 16u
#define BIAS_PATTERN      0x5A000000u

// Program W's image views: heap slots IMAGE_VIEW_SLOT (its descriptor loads read slots 7-9) and on, one per
// format, read-write views of IMAGE_WIDTH x 1 textures.
#define IMAGE_VIEW_SLOT (BIAS_VIEW_SLOT + 1)
#define IMAGE_VIEWS     3u
#define IMAGE_WIDTH     64u
static const DXGI_FORMAT k_image_formats[IMAGE_VIEWS] = {DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_FLOAT,
                                                         DXGI_FORMAT_R16_SINT};

#define ATOMIC_VIEW_SLOT   (IMAGE_VIEW_SLOT + IMAGE_VIEWS)
#define ATOMIC_VIEW_REGION 14u
static const DXGI_FORMAT k_atomic_formats[] = {DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_SINT,
                                               DXGI_FORMAT_R32_TYPELESS};

// Write-miss test views (see test_write_miss_gpu): desktop views like program V's raw view and
// the first atomic view, but registered read-only in the shadow (DESCRIPTOR_MARKER_READ_ONLY).
#define WRITE_MISS_RAW_SLOT (ATOMIC_VIEW_SLOT + ARRAY_COUNT(k_atomic_formats))
#define WRITE_MISS_FMT_SLOT (WRITE_MISS_RAW_SLOT + 1)
#define SCALAR_SLOT (WRITE_MISS_FMT_SLOT + 1)

static u32 directory_memory(u64 m) {
    return 0x40000000u + (u32)(m / 4);
}

// What a read of title GPU address `a` gives.
static u32 directory_read(u64 a) {
    u64 page = a >> 16;
    if (page == DIRECTORY_FIRST_PAGE >> 16)
        return directory_memory(0x10000 + (a & 0xFFFF));
    if (page == (DIRECTORY_FIRST_PAGE >> 16) + 1)
        return directory_memory(a & 0xFFFF);
    return 0;
}

static u32 directory_expected(u32 r, u32 i) {
    switch (r) {
    case 0:
        return directory_read(DIRECTORY_FIRST_PAGE + 4 * i);
    case 1:
    case 2:
        return directory_read(DIRECTORY_FIRST_PAGE + 0xFFF0 + 4 * i + 4 * (r - 1));
    case 3:
        return 0;
    case 4:
        return i < 40 ? directory_read(DIRECTORY_FIRST_PAGE + 8 * i + 4) : 0;
    case 5:
    case 6: {
        u32 k = r - 5;
        return 4 * i + 4 * k + 4 <= 0x100 ? directory_read(DIRECTORY_FIRST_PAGE + 0xFFF8 + 4 * i + 4 * k) : 0;
    }
    case 7:
    case 8:
    case 9:
    case 10:
        return directory_read(DIRECTORY_FIRST_PAGE + 0xFFF0 + 4 * (i + r - 7));
    case 11:
    case 12:
    case 13:
    case 14:
        return 0x51000000u + i + r - 11;
    default:
        return UNWRITTEN;
    }
}

static u32 code_data_expected(u32 r, u32 i) {
    static const u32 k_table[8] = {0x11111111, 0x22222222, 0x33333333, 0x44444444,
                                   0x55555555, 0x66666666, 0x77777777, 0x88888888};
    switch (r) {
    case 0:
        return k_table[i & 7];
    case 1:
        return 0xa4a4a4a4u;
    case 2:
        return 0;
    default:
        return UNWRITTEN;
    }
}

// What program A stores in region `r` for lane `i`.
static u32 lanes_expected(u32 r, u32 i) {
    switch (r) {
    case 0: // v_mbcnt_lo/hi with -1: the lane
        return i;
    case 1: // v_readlane 63
        return 63 * 3;
    case 2: // v_readlane 32
        return 32 * 3;
    case 3: // v_readlane 63 while EXEC holds lane 0 only
        return 63 * 3;
    case 4: // s_bcnt1_i32_b64 of a compare true in lanes 0-39
        return 40;
    case 5: // s_ff1_i32_b64 of a compare true in lanes 37-63
        return 37;
    case 6: // EXEC = s_bfm_b64 32, 0: lanes 0-31
        return i < 32 ? 1000 + i : UNWRITTEN;
    case 7: // exec_lo = exec_hi = 17: lanes 0, 4, 32, 36
        return (i & 31) == 0 || (i & 31) == 4 ? i : UNWRITTEN;
    case 8: // v_writelane lane 40 with EXEC empty
        return i == 40 ? 63 * 3 : 0;
    case 9: // v_readfirstlane with EXEC = lanes 33-40
        return 33 * 3;
    case 10: // DPP row_shr:1 with row_mask 0xc: rows 2 and 3 only, the first lane of a row unwritten
        return i < 32 || (i & 15) == 0 ? i : i + (i - 1);
    case 11: // ds_bpermute naming lane 63 - i: a wave64 permutes as two waves of 32, each half reading lane
             // (63 - i) & 31 of its own half
        return ((i & 32) + ((63 - i) & 31)) * 3;
    case 12: // v_mbcnt_lo/hi of EXEC = lanes 0-15 and 40-47
        return i < 16 ? i : i >= 40 && i < 48 ? 16 + (i - 40) : UNWRITTEN;
    case 13: // VCC as data: vcc_lo = 0x60, vcc_hi = 7, added
        return 0x67;
    case 14: // ds_append in lanes 0-9 and 50-59 on a counter at 100: the old value, in every lane
        return i < 10 || (i >= 50 && i < 60) ? 100 : UNWRITTEN;
    case 15: // v_readlane with the lane in an SGPR (45)
        return 45 * 3;
    default:
        return UNWRITTEN;
    }
}

// What program D stores in region `r` for lane `i` of a wave of `lanes`, its if/else taking the lanes
// below `then_lanes`.
static u32 flow_expected(u32 r, u32 i, u32 lanes, u32 then_lanes) {
    if (i >= lanes)
        return UNWRITTEN;
    switch (r) {
    case 0: // an EXEC skip-over: lanes 0-19 add 100
        return i < 20 ? i + 100 : 7;
    case 1: // a skip-over no lane takes: its scalar write doesn't happen
        return 11;
    case 2: // if/else on EXEC
        return i < then_lanes ? 1 : 2;
    case 3: // a counted scalar loop: 0 + 1 + ... + 9
        return 45;
    case 4: // a waterfall loop over lane & 3
        return (i & 3) * 10 + 1;
    case 5: // its trip count
        return 4;
    case 6: // a loop leaving straight to the join at s20 = 5 (not through the block setting 2)
        return 1005;
    case 7: // the inner loop going on with the outer one: 1 + 2 + 3 + 4
        return 10;
    case 8: // lanes leaving a loop one by one
        return i > 1 ? i : 1;
    default:
        return UNWRITTEN;
    }
}

// What program C stores in region `r` for lane `i`.
static u32 forms_expected(u32 r, u32 i) {
    switch (r) {
    case 0: // the compare (lanes 0-3) is still a mask after s_cmpk read it
        return i < 4 ? 1 : 0;
    case 1: // s_cmpk compared the compare's bits (0xf): the same SCC in every lane
        return 7;
    case 2: // EXEC = -1 + 6 in the low dword (lanes 0 and 2), all set in the high one
        return i == 0 || i == 2 || i >= 32 ? i : UNWRITTEN;
    case 3: // EXEC = 3 << 33: lanes 33 and 34
        return i == 33 || i == 34 ? i : UNWRITTEN;
    case 4: // that shift's SCC (nonzero) in every lane
        return 11;
    case 5: // the compare's bits, joined with data and not moved over
        return 0xF;
    default:
        return UNWRITTEN;
    }
}

// What program G stores in region `r` for lane `i`.
static u32 lane_writes_expected(u32 r, u32 i) {
    switch (r) {
    case 0: // then (lanes 0-19) 7 + 6, else the value from before plus 1
        return i < 20 ? 13 : 101 + i;
    case 1: // lane 1 keeps 2 * 1 while lane 0 gets 55
        return 57;
    case 2: // the LDS value in lanes 0-9, the others keep theirs
        return i < 10 ? 0x4d : 500 + i;
    case 3: // whole-wave reads: lane 40 kept 1, lane 3 got 2
        return 18;
    case 4: // a waterfall loop over lane & 3, each pass writing its lanes
        return (i & 3) + 3 * i;
    default:
        return UNWRITTEN;
    }
}

// The half float bits of a whole number below 2048 (all exact).
static u32 half_of(u32 n) {
    if (n == 0)
        return 0;
    u32 e = 0;
    while ((n >> (e + 1)) != 0)
        e++;
    return (e + 15) << 10 | ((n << (10 - e)) & 0x3FF);
}

static s32 med3(s32 a, s32 b, s32 c) {
    s32 lo = a < b ? a : b, hi = a < b ? b : a;
    return c < lo ? lo : c > hi ? hi : c;
}

// What program I stores in region `r` for lane `i`.
static u32 alu16_lds_expected(u32 r, u32 i) {
    s32 a = (s32)i, b = 63 - (s32)i, s = (s32)i - 32;
    switch (r) {
    case 0: // v_med3_f16 of i, 63 - i, 32
        return half_of((u32)med3(a, b, 32));
    case 1: // v_min3_f16
        return half_of((u32)(a < b ? a : b));
    case 2: // v_max3_f16
        return half_of((u32)(a > b ? a : b));
    case 3: // the median from a high half into the high half, the low half kept
        return half_of((u32)med3(a, b, 32)) << 16 | 0x1234;
    case 4: // v_med3_i16 of i - 32, -5, 7; the high half kept
        return 0xABCD0000u | ((u32)med3(s, -5, 7) & 0xFFFF);
    case 5: { // v_min3_u16 of i, 40 and the half float bits of 63 - i
        u32 m = i < 40 ? i : 40;
        return m < half_of((u32)b) ? m : half_of((u32)b);
    }
    case 6: { // v_max3_i16 of i - 32, -20, 5
        s32 m = s > 5 ? s : 5;
        return 0x77770000u | ((u32)m & 0xFFFF);
    }
    case 7: // ds_sub_rtn_u32: the old value
        return 1000 + i;
    case 8: // and what it left
        return 1000;
    case 9: // 64 lanes' ds_sub_u32 of 1 from 100
        return 36;
    case 10: // ds_cmpst_rtn_b32: the old value
        return i;
    case 11: // odd lanes compared equal and stored 500 + i
        return (i & 1) ? 500 + i : i;
    case 12: // ds_cmpst_b32 comparing with 500 + i: the odd lanes store 7
        return (i & 1) ? 7 : i;
    default:
        return UNWRITTEN;
    }
}

// What program L stores in region `r` for lane `i`.
static u32 round_expected(u32 r, u32 i) {
    switch (r) {
    case 0: // -0.5 to -0
        return 0x80000000u;
    case 1: // 2.5 to 2
        return 0x40000000u;
    case 2: // -1.5 to -2
        return 0xC0000000u;
    case 3: // 0.5 to 0
        return 0;
    case 4: { // (i - 32) / 2: a tie when i is odd, to the even neighbour (-0.5 to -0)
        f32 f = rintf((f32)((s32)i - 32) * 0.5f); // the C runtime rounds to nearest even
        u32 bits;
        memcpy(&bits, &f, 4);
        return bits;
    }
    case 5: // the fraction of that (0 or 0.5), rounded: 0
        return 0;
    case 6: { // the half nearest the value, in steps of its last bit; the high half kept
        u32 bits = 0x33000000u + i * 0x535000u;
        f32 f;
        memcpy(&f, &bits, 4);
        int e = ilogbf(f) < -14 ? -14 : ilogbf(f);
        u32 half = (u32)rintf(ldexpf(f, 10 - e)) + ((u32)(e + 14) << 10);
        return 0xa5a50000u | (half < 0x7C00u ? half : 0x7C00u);
    }
    default:
        return UNWRITTEN;
    }
}

// What program M stores in region `r` for lane `i`: every result wraps at 32 bits.
static u32 wrap_expected(u32 r, u32 i) {
    u32 a = i * 0xABCDEFu + 0x7FFFF0u, b = i * 0x13579u + 0x700000u, c = 0x80000010u + i;
    s64 a24 = (s32)(a << 8) >> 8, b24 = (s32)(b << 8) >> 8;
    s64 a16 = (s16)(a & 0xFFFF), b16 = (s16)(b & 0xFFFF);
    switch (r) {
    case 0: // v_mul_i32_i24: the low 32 bits of the 48-bit product
        return (u32)(a24 * b24);
    case 1: // v_mad_i32_i24
        return (u32)(a24 * b24) + c;
    case 2: // v_mad_i32_i16
        return (u32)(a16 * b16) + c;
    case 3: { // s_absdiff_i32: 0x7ffffff0 - 0x80000010 wraps to -32
        s32 d = (s32)(0x7FFFFFF0u - 0x80000010u);
        return (u32)(d < 0 ? -d : d);
    }
    default:
        return UNWRITTEN;
    }
}

// What program N stores in region `r` for lane `i`.
static u32 lds_signed_expected(u32 r, u32 i) {
    s32 d = (s32)i - 32, x = 16 - (s32)i;
    switch (r) {
    case 0: // the minimum of 5 and every lane's i - 32
        return (u32)-32;
    case 1: // the maximum of -100 and every lane's i - 32
        return 31;
    case 2: // ds_min_rtn_i32: the old value
    case 4: // ds_max_rtn_i32
        return (u32)x;
    case 3: // what the minimum left
        return (u32)(d < x ? d : x);
    case 5: // and the maximum
        return (u32)(d > x ? d : x);
    default:
        return UNWRITTEN;
    }
}

static u32 reverse_bits(u32 v) {
    u32 r = 0;
    for (u32 i = 0; i < 32; i++)
        r |= ((v >> i) & 1u) << (31 - i);
    return r;
}

// What program S stores in region `r` (every lane): each 64-bit reverse's low dword, then its high one.
static u32 brev64_expected(u32 r) {
    static const u32 k_reversed[6] = {0x9abcdef0u, 0x12345678u, 0, 0x50ebc4bcu, 40, 5};
    return r < 6 ? reverse_bits(k_reversed[r]) : UNWRITTEN;
}

// What program T stores in region `r` for lane `i` (32 lanes): data as it was, masks as their lanes.
static u32 mask_swaps_expected(u32 r, u32 i) {
    if (i >= 32)
        return UNWRITTEN;
    switch (r) {
    case 0:
        return 0x12345678u;
    case 1:
        return i < 10 ? 1 : 0;
    case 2:
        return 0x11111111u;
    case 3:
        return 0x2222u;
    case 4:
        return i > 20 ? 1 : 0;
    case 5:
        return 0xabcdu;
    case 6:
    case 8:
        return 0x600du;
    case 7:
        return i < 5 ? 1 : 0;
    case 9:
        return i < 7 ? 1 : 0;
    case 10:
        return 0x7777u;
    case 11:
        return i < 3 ? 1 : 0;
    case 12: // SCC of zero data
    case 14: // SCC of a mask of no lanes
        return 2;
    case 13:
        return i < 9 ? 1 : 0;
    case 15:
        return 0x7777u;
    default:
        return UNWRITTEN;
    }
}

// What program U stores in region `r`: the descriptor dword (as the descriptor shadow holds it: UNWRITTEN
// in the bench's, see make_shadow), then what the loops last wrote, each + 7.
static u32 loop_descriptor_expected(u32 r) {
    static const u32 k_copied[3] = {UNWRITTEN, 100 + 2, 100 + 1};
    return r < 3 ? k_copied[r] + 7 : UNWRITTEN;
}

// What program V stores in region `r` for lane `i`: the dword at console offset o of its view is region
// 15's dword (BIAS_VIEW_BIAS + o) / 4; accesses past the records or before the base read 0 and write
// nothing.
static u32 raw_view_bias_expected(u32 r, u32 i) {
    // The base's dword in region 15, and per region the dword after it read (-1: none, a zero).
    const u32 at = BIAS_VIEW_BIAS / 4;
    static const s8 k_dword[15] = {0, 1, 3, -1, -1, 1, 2, 1, 0, -1, -1, 2, 3, -1, -1};
    if (r < 15)
        return k_dword[r] < 0 ? 0 : BIAS_PATTERN + at + (u32)k_dword[r];
    if (r == BIAS_VIEW_REGION)
        return i == at ? 0x77u : BIAS_PATTERN + i;
    return UNWRITTEN;
}

// What program W reads back in region `r` for lane `i`: the integer's bits, the float's bits, and the
// 16-bit integer the signed view kept (its low 16 bits: a d16 load fills the register's low half).
static u32 image_elements_expected(u32 r, u32 i) {
    if (r == 0)
        return 0x3E8u + i;
    if (r == 1) {
        f32 value = (f32)i + 0.5f;
        u32 bits;
        memcpy(&bits, &value, 4);
        return bits;
    }
    if (r == 2)
        return ~i & 0xFFFFu;
    return UNWRITTEN;
}

// What program O stores in region `r` for lane `i`: what an empty acceleration structure gives.
static u32 ray_tracing_expected(u32 r, u32 i) {
    // A triangle: a miss (t = +inf / 1.0, barycentrics 0); a box or anything else: no children.
    static const u32 k_triangle[4] = {0x7F800000u, 0x3F800000u, 0u, 0u};
    bool triangle = (i & 7) < 4;
    if (r < 8) // the 32-bit intersection, then the 64-bit one
        return triangle ? k_triangle[r % 4] : 0xFFFFFFFFu;
    if (r < 11) // the root node pointer and the node's dwords: the structure's memory reads 0
        return 0;
    return UNWRITTEN;
}

// What program J stores in region `r` for lane `i`.
static u32 spill_reuse_expected(u32 r, u32 i) {
    switch (r) {
    case 0: // the ordinary value before the spills
        return 100 + i;
    case 1: // the two parked SGPRs, 0x1111 + 0x2222, plus the lane
        return 0x3333 + i;
    case 2: // row_shr:1 with bound_ctrl: the first lane of each row of 16 reads 0
        return (i & 15) ? i - 1 : 0;
    case 3: // lanes 63 and 17 of that: 62 + 16
        return 78;
    default:
        return UNWRITTEN;
    }
}

// Program B, in groups of 100 threads (two console waves, the second with 36 lanes): thread t stores
// t + 1000 * (thread ID of lane 0 of its wave).
static u32 waves_expected(u32 t) {
    return t < 100 ? t + 1000 * (t & ~63u) : UNWRITTEN;
}

struct GpuBench {
    ID3D12Device* device;
    ID3D12CommandQueue* queue;
    ID3D12CommandAllocator* allocator;
    ID3D12GraphicsCommandList* list;
    ID3D12Fence* fence;
    u64 fence_value;
    ID3D12RootSignature* root;
    ID3D12Resource* output;   // UAV
    ID3D12Resource* upload;   // the initial contents
    ID3D12Resource* readback; // what the program stored
    ID3D12Resource* shadow;   // the descriptor shadow (see make_shadow)
    // The address directory (see program P): the directory, its miss record, the memory it maps and the
    // heap holding the views.
    ID3D12Resource* directory;
    ID3D12Resource* misses;
    ID3D12Resource* memory;
    ID3D12DescriptorHeap* heap;
    ID3D12Resource* images[IMAGE_VIEWS]; // program W's textures (see k_image_formats)
    IDxcCompiler3* compiler;
    ShaderTarget target;
};

static void release(IUnknown* object) {
    if (object)
        object->Release();
}

static ID3D12Resource* make_buffer(ID3D12Device* device, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                                   D3D12_RESOURCE_STATES state, u64 bytes = OUTPUT_BYTES) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = heap;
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
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

// The address directory program P reads (see there): block 1 for granule 3, its pages 1 and 2 mapped to
// the memory's second and first page through view 1, the views from heap slot DIRECTORY_VIEW_BASE.
static bool make_directory(GpuBench& b) {
    u64 bytes = SHADER_DIRECTORY_BLOCKS_OFFSET + 2 * (u64)SHADER_DIRECTORY_BLOCK_BYTES;
    b.directory = make_buffer(b.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                              D3D12_RESOURCE_STATE_GENERIC_READ, bytes);
    b.memory = make_buffer(b.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_GENERIC_READ, DIRECTORY_MEMORY_BYTES);
    b.misses = make_buffer(b.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_COMMON, SHADER_MISS_BUFFER_BYTES);
    D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, SHADER_NULL_RAW_UAV + 1,
                                     D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    u32* d = nullptr;
    u32* m = nullptr;
    if (!b.directory || !b.memory || !b.misses ||
        FAILED(b.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&b.heap))) ||
        FAILED(b.directory->Map(0, nullptr, (void**)&d)) || FAILED(b.memory->Map(0, nullptr, (void**)&m)))
        return false;
    memset(d, 0, bytes);
    d[0] = DIRECTORY_VIEW_BASE;
    u64 granule = DIRECTORY_FIRST_PAGE >> SHADER_DIRECTORY_GRANULE_SHIFT;
    d[SHADER_DIRECTORY_GRANULES_OFFSET / 4 + granule] = 1;
    u32* block = d + (SHADER_DIRECTORY_BLOCKS_OFFSET + SHADER_DIRECTORY_BLOCK_BYTES) / 4;
    u32 page =
        (u32)(DIRECTORY_FIRST_PAGE >> SHADER_DIRECTORY_PAGE_SHIFT) % (SHADER_DIRECTORY_BLOCK_BYTES / 4);
    block[page] = 1u << 16 | 1u;
    block[page + 1] = 1u << 16 | 0u;
    block[page + 3] = SHADER_DIRECTORY_DESCRIPTORS << 16;
    b.directory->Unmap(0, nullptr);
    for (u32 i = 0; i < DIRECTORY_MEMORY_BYTES / 4; i++)
        m[i] = directory_memory(4ull * i);
    b.memory->Unmap(0, nullptr);
    u32 stride = b.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE at = b.heap->GetCPUDescriptorHandleForHeapStart();
    at.ptr += (u64)DIRECTORY_VIEW_BASE * stride;
    D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
    v.Format = DXGI_FORMAT_R32_TYPELESS;
    v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    v.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    b.device->CreateShaderResourceView(nullptr, &v, at);
    v.Buffer.NumElements = DIRECTORY_MEMORY_BYTES / 4;
    at.ptr += stride;
    b.device->CreateShaderResourceView(b.memory, &v, at);
    // Program V's view, as the runtime makes it: from its base rounded down to 16 bytes to the end of its
    // records.
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = DXGI_FORMAT_R32_TYPELESS;
    u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    if (raw_view_range(BIAS_VIEW_REGION * 256 + BIAS_VIEW_BIAS, BIAS_VIEW_RECORDS, &u.Buffer.FirstElement,
                       &u.Buffer.NumElements) != RAW_VIEW_FITS)
        return false;
    at.ptr += stride;
    b.device->CreateUnorderedAccessView(b.output, nullptr, &u, at);
    // Program W's textures, each with a read-write view in its format.
    for (u32 i = 0; i < IMAGE_VIEWS; i++) {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC td = {};
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        td.Width = IMAGE_WIDTH;
        td.Height = 1;
        td.DepthOrArraySize = 1;
        td.MipLevels = 1;
        td.Format = k_image_formats[i];
        td.SampleDesc.Count = 1;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (FAILED(b.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td,
                                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                     IID_PPV_ARGS(&b.images[i]))))
            return false;
        D3D12_UNORDERED_ACCESS_VIEW_DESC iv = {};
        iv.Format = k_image_formats[i];
        iv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        at.ptr += stride;
        b.device->CreateUnorderedAccessView(b.images[i], nullptr, &iv, at);
    }
    for (DXGI_FORMAT format : k_atomic_formats) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC view = {};
        view.Format = format;
        view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        view.Buffer.FirstElement = ATOMIC_VIEW_REGION * 64;
        view.Buffer.NumElements = 4;
        if (format == DXGI_FORMAT_R32_TYPELESS)
            view.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        at.ptr += stride;
        b.device->CreateUnorderedAccessView(b.output, nullptr, &view, at);
    }
    // Write-miss views: the raw view like program V's (`u` above), then a typed R32_UINT view
    // like the first atomic view. Their shadow records say read-only (see make_shadow).
    at.ptr += stride;
    b.device->CreateUnorderedAccessView(b.output, nullptr, &u, at);
    at.ptr += stride;
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC view = {};
        view.Format = DXGI_FORMAT_R32_UINT;
        view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        view.Buffer.FirstElement = ATOMIC_VIEW_REGION * 64;
        view.Buffer.NumElements = 4;
        b.device->CreateUnorderedAccessView(b.output, nullptr, &view, at);
    }
    u.Buffer.FirstElement = BIAS_VIEW_REGION * 64;
    u.Buffer.NumElements = 64;
    for (u32 i = 0; i < 3; i++) {
        at.ptr += stride;
        b.device->CreateUnorderedAccessView(b.output, nullptr, &u, at);
    }
    at = b.heap->GetCPUDescriptorHandleForHeapStart();
    for (u32 slot = SHADER_NULL_FLOAT_UAV; slot <= SHADER_NULL_RAW_UAV; ++slot) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC null_view = {};
        null_view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        null_view.Buffer.NumElements = 1;
        null_view.Format = slot == SHADER_NULL_FLOAT_UAV ? DXGI_FORMAT_R32G32B32A32_FLOAT
                           : slot == SHADER_NULL_UINT_UAV ? DXGI_FORMAT_R32G32B32A32_UINT : DXGI_FORMAT_R32_TYPELESS;
        if (slot == SHADER_NULL_RAW_UAV)
            null_view.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        b.device->CreateUnorderedAccessView(nullptr, nullptr, &null_view, {at.ptr + (u64)slot * stride});
    }
    at.ptr += (SHADER_HEAP_NULL_SLOT - 1) * stride;
    D3D12_CONSTANT_BUFFER_VIEW_DESC cb = {b.memory->GetGPUVirtualAddress(), 65536};
    b.device->CreateConstantBufferView(&cb, at);
    at.ptr -= stride;
    v.Buffer.NumElements = DIRECTORY_MEMORY_BYTES / 4;
    b.device->CreateShaderResourceView(b.memory, &v, at);
    return true;
}

// The descriptor shadow: UNWRITTEN (what programs reading descriptor dwords as values see), but program
// V's record, as the runtime writes it for a raw unordered access view: its base BIAS_VIEW_BIAS bytes past a
// 16-byte boundary, a stride of 4, its records, and the view's bias next to its kind.
static bool make_shadow(GpuBench& b) {
    b.shadow = make_buffer(b.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_GENERIC_READ);
    u32* p = nullptr;
    if (!b.shadow || FAILED(b.shadow->Map(0, nullptr, (void**)&p)))
        return false;
    for (u32 i = 0; i < OUTPUT_BYTES / 4; i++)
        p[i] = UNWRITTEN;
    u8 slot[32] = {};
    u64 marker = DESCRIPTOR_MARKER_MAGIC | (u64)(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | SHADOW_VIEW_UAV << 8 |
                                                 DESCRIPTOR_MARKER_RAW_VIEW | DESCRIPTOR_MARKER_RECORD)
                                               << 32;
    memcpy(slot, &marker, sizeof(marker));
    u32 bits[4];
    shadow_buffer_descriptor(0x123F00u | BIAS_VIEW_BIAS, 4, BIAS_VIEW_RECORDS, bits);
    u32 record[SHADER_SHADOW_RECORD_BYTES / 4];
    shadow_record(slot, bits, record);
    memcpy(p + BIAS_VIEW_SLOT * SHADER_SHADOW_RECORD_BYTES / 4, record, sizeof(record));
    // Program W's image views, as the runtime marks them: read-write image views with their desktop
    // format's element type (the console descriptor bits are not read).
    for (u32 i = 0; i < IMAGE_VIEWS; i++) {
        u32 type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | SHADOW_VIEW_UAV << 8 | DESCRIPTOR_MARKER_IMAGE |
                   DESCRIPTOR_MARKER_RECORD |
                   (u32)desktop_view_element(k_image_formats[i]) << DESCRIPTOR_MARKER_ELEMENT_SHIFT;
        u64 image_marker = DESCRIPTOR_MARKER_MAGIC | (u64)type << 32;
        memset(slot, 0, sizeof(slot));
        memcpy(slot, &image_marker, sizeof(image_marker));
        u32 image_bits[8] = {};
        shadow_record(slot, image_bits, record);
        memcpy(p + (IMAGE_VIEW_SLOT + i) * SHADER_SHADOW_RECORD_BYTES / 4, record, sizeof(record));
    }
    for (u32 i = 0; i < ARRAY_COUNT(k_atomic_formats); i++) {
        DXGI_FORMAT format = k_atomic_formats[i];
        u32 flags = format == DXGI_FORMAT_R32_TYPELESS
                        ? DESCRIPTOR_MARKER_RAW_VIEW
                        : DESCRIPTOR_MARKER_BUFFER_R32 |
                              (u32)desktop_view_element(format) << DESCRIPTOR_MARKER_ELEMENT_SHIFT;
        u64 header = DESCRIPTOR_MARKER_MAGIC |
                     (u64)(SHADOW_VIEW_UAV << 8 | DESCRIPTOR_MARKER_RECORD | flags) << 32;
        memcpy(slot, &header, sizeof(header));
        shadow_buffer_descriptor(ATOMIC_VIEW_REGION * 256, 4, 4, bits);
        shadow_record(slot, bits, record);
        memcpy(p + (ATOMIC_VIEW_SLOT + i) * SHADER_SHADOW_RECORD_BYTES / 4, record, sizeof(record));
    }
    // Write-miss views: the same records as program V's raw view and the first atomic view, but
    // registered read-only, so stores through them are noted in the miss record.
    {
        u64 type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | (SHADOW_VIEW_UAV * 256u) |
                   DESCRIPTOR_MARKER_RAW_VIEW | DESCRIPTOR_MARKER_RECORD |
                   DESCRIPTOR_MARKER_READ_ONLY;
        u64 marker = DESCRIPTOR_MARKER_MAGIC | type * 4294967296ull;
        memset(slot, 0, sizeof(slot));
        memcpy(slot, &marker, sizeof(marker));
        shadow_buffer_descriptor(0x123F00u | BIAS_VIEW_BIAS, 4, BIAS_VIEW_RECORDS, bits);
        shadow_record(slot, bits, record);
        memcpy(p + WRITE_MISS_RAW_SLOT * SHADER_SHADOW_RECORD_BYTES / 4, record, sizeof(record));
        u64 header_type = (SHADOW_VIEW_UAV * 256u) | DESCRIPTOR_MARKER_RECORD |
                          DESCRIPTOR_MARKER_READ_ONLY | DESCRIPTOR_MARKER_BUFFER_R32 |
                          (u32)desktop_view_element(DXGI_FORMAT_R32_UINT) * 1048576u; // element type at DESCRIPTOR_MARKER_ELEMENT_SHIFT (20)
        u64 header = DESCRIPTOR_MARKER_MAGIC | header_type * 4294967296ull;
        memset(slot, 0, sizeof(slot));
        memcpy(slot, &header, sizeof(header));
        shadow_buffer_descriptor(ATOMIC_VIEW_REGION * 256, 4, 4, bits);
        shadow_record(slot, bits, record);
        memcpy(p + WRITE_MISS_FMT_SLOT * SHADER_SHADOW_RECORD_BYTES / 4, record, sizeof(record));
    }
    for (u32 i = 0; i < 3; i++) {
        u32* r = p + (SCALAR_SLOT + i) * SHADER_SHADOW_RECORD_BYTES / 4;
        u32 bias = i == 1 ? 8 : 0;
        shadow_buffer_descriptor(0x20000000 + bias, 0, 256 - bias, r + SHADER_SHADOW_DATA_OFFSET / 4);
        r[SHADER_SHADOW_KIND_OFFSET / 4] = SHADOW_VIEW_UAV | (bias << SHADER_SHADOW_BIAS_SHIFT);
        if (i < 2)
            r[SHADER_SHADOW_KIND_OFFSET / 4] |= (i == 0 ? SHADER_SCALAR_CBV : 0) |
                ((8u - i) << SHADER_SCALAR_REACH_SHIFT) | ((i + 1) << 16);
    }
    for (u32 i = 0; i < 67; i++)
        p[(32 + i / 8) * (SHADER_SHADOW_RECORD_BYTES / 4) + SHADER_SHADOW_DATA_OFFSET / 4 + i % 8] =
            0x51000000u + i;
    b.shadow->Unmap(0, nullptr);
    return true;
}

// Region `region` of the output's initial contents: BIAS_PATTERN + n in dword n, or UNWRITTEN again.
static bool set_initial_pattern(GpuBench& b, u32 region, bool pattern) {
    u32* p = nullptr;
    if (FAILED(b.upload->Map(0, nullptr, (void**)&p)))
        return false;
    for (u32 i = 0; i < 64; i++)
        p[region * 64 + i] = pattern ? BIAS_PATTERN + i : UNWRITTEN;
    b.upload->Unmap(0, nullptr);
    return true;
}

// The device and what every run needs. False (and a reason) to skip.
static bool bench_init(GpuBench& b, const char** why) {
    memset(&b, 0, sizeof(b));
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&b.device)))) {
        *why = "no D3D12 device";
        return false;
    }
    D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL_6_6};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1 = {};
    if (FAILED(b.device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) ||
        sm.HighestShaderModel < D3D_SHADER_MODEL_6_6 ||
        FAILED(b.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof(o1))) || !o1.WaveOps) {
        *why = "no shader model 6.6 with wave operations";
        return false;
    }
    b.target.wave_min = (u8)(o1.WaveLaneCountMin < 255 ? o1.WaveLaneCountMin : 255);
    b.target.wave_max = (u8)(o1.WaveLaneCountMax < 255 ? o1.WaveLaneCountMax : 255);
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4 = {};
    b.target.native_16bit =
        SUCCEEDED(b.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof(o4))) &&
        o4.Native16BitShaderOpsSupported != FALSE;
    if (b.target.wave_min > 32 || b.target.wave_max < 32) {
        *why = "no waves of 32 lanes";
        return false;
    }
    HMODULE dxc = LoadLibraryW(L"dxcompiler.dll");
    DxcCreateInstanceProc create =
        dxc ? (DxcCreateInstanceProc)GetProcAddress(dxc, "DxcCreateInstance") : nullptr;
    if (!create || FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&b.compiler)))) {
        *why = "no dxcompiler.dll";
        return false;
    }
    // The translated programs' root signature: user data (root constants b0) and the root UAV u0, both
    // in space 100, the descriptor shadow t0 space 101 (see shader/translate.h and make_shadow), and the
    // address directory with its miss
    // record (t0 and u0 of their space); the resource heap is indexed directly.
    D3D12_ROOT_PARAMETER1 params[5] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.RegisterSpace = 100;
    params[0].Constants.Num32BitValues = 4;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[1].Descriptor.ShaderRegister = 0;
    params[1].Descriptor.RegisterSpace = 100;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[2].Descriptor.ShaderRegister = 0;
    params[2].Descriptor.RegisterSpace = SHADER_DESCRIPTOR_SHADOW_SPACE;
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[3].Descriptor.ShaderRegister = 0;
    params[3].Descriptor.RegisterSpace = SHADER_DIRECTORY_SPACE;
    params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[4].Descriptor.ShaderRegister = 0;
    params[4].Descriptor.RegisterSpace = SHADER_DIRECTORY_SPACE;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rs = {};
    rs.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    rs.Desc_1_1.NumParameters = 5;
    rs.Desc_1_1.pParameters = params;
    rs.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
    ID3DBlob* blob = nullptr;
    if (FAILED(D3D12SerializeVersionedRootSignature(&rs, &blob, nullptr)) ||
        FAILED(b.device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                             IID_PPV_ARGS(&b.root)))) {
        release(blob);
        *why = "cannot create the root signature";
        return false;
    }
    release(blob);
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    b.output = make_buffer(b.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_COMMON);
    b.upload = make_buffer(b.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_GENERIC_READ);
    b.readback = make_buffer(b.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                             D3D12_RESOURCE_STATE_COPY_DEST);
    if (!b.output || !b.upload || !b.readback ||
        FAILED(b.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&b.queue))) ||
        FAILED(
            b.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&b.allocator))) ||
        FAILED(b.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, b.allocator, nullptr,
                                           IID_PPV_ARGS(&b.list))) ||
        FAILED(b.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&b.fence)))) {
        *why = "cannot create D3D12 objects";
        return false;
    }
    b.list->Close();
    u32* p = nullptr;
    if (FAILED(b.upload->Map(0, nullptr, (void**)&p))) {
        *why = "cannot map the upload buffer";
        return false;
    }
    for (u32 i = 0; i < OUTPUT_BYTES / 4; i++)
        p[i] = UNWRITTEN;
    b.upload->Unmap(0, nullptr);
    if (!make_directory(b) || !make_shadow(b)) {
        *why = "cannot create the address directory or the descriptor shadow";
        return false;
    }
    return true;
}

static void bench_release(GpuBench& b) {
    for (u32 i = 0; i < IMAGE_VIEWS; i++)
        release(b.images[i]);
    release(b.shadow);
    release(b.heap);
    release(b.memory);
    release(b.misses);
    release(b.directory);
    release(b.compiler);
    release(b.readback);
    release(b.upload);
    release(b.output);
    release(b.fence);
    release(b.list);
    release(b.allocator);
    release(b.queue);
    release(b.root);
    release(b.device);
}

static void barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* r, D3D12_RESOURCE_STATES before,
                    D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER rb = {};
    rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    rb.Transition.pResource = r;
    rb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    rb.Transition.StateBefore = before;
    rb.Transition.StateAfter = after;
    list->ResourceBarrier(1, &rb);
}

// Every program runs twice: through the HLSL front end and DXC, and through the IR front end, the IR
// optimizer and the DXIL lowering (validated by dxil.dll). Both outputs are checked against what the
// console computes, and against each other dword by dword. The IR front end refuses only the graphs the
// HLSL path dispatches (irreducible, a loop with no way out); anything else it refuses is a failure.

// The expected output dword at `index` (UNWRITTEN where the program stores nothing). Null for programs
// that have no model on the CPU: the paths are only compared with each other.
typedef u32 (*Expected)(const void* context, u32 index);

// Reasons the DXIL path gave for programs it did not run, with counts.
#define DXIL_REASONS 16
struct DxilReason {
    char text[120];
    u32 count;
};

struct DxilTally {
    u32 programs; // run through the HLSL path
    u32 ran;      // run through the DXIL path too
    u32 matched;  // ... both right and identical
    u32 differed; // ... wrong (against the expectation or the HLSL output)
    u32 refused;  // the IR front end refused (dispatched graphs)
    u32 failed;   // translation, lowering, validation or the pipeline failed
    u32 reports;  // programs whose failures were printed in full
    DxilReason reasons[DXIL_REASONS];
    u32 reason_count;
};
static DxilTally g_tally;
static IrModule* g_ir;
static DxilLowering* g_lowering;
static IDxcValidator* g_validator;

#define DETAILED_REPORTS 12 // programs whose mismatches are printed in full

static void tally_reason(const char* what, const char* reason) {
    char text[120];
    snprintf(text, sizeof(text), "%s: %s", what, reason);
    for (char* c = text; *c; c++) // grouped by the reason's first line
        if (*c == '\n') {
            *c = 0;
            break;
        }
    for (u32 i = 0; i < g_tally.reason_count; i++)
        if (!strcmp(g_tally.reasons[i].text, text)) {
            g_tally.reasons[i].count++;
            return;
        }
    if (g_tally.reason_count < DXIL_REASONS) {
        DxilReason& r = g_tally.reasons[g_tally.reason_count++];
        memcpy(r.text, text, sizeof(r.text));
        r.count = 1;
    }
}

static bool execute_recording(GpuBench& b, const char* name, const char* path, u32* out);

// Keep the PSO alive for callers that replay the closed list after changing shadow data.
static bool dispatch(GpuBench& b, const char* name, const char* path, const void* bytecode, size_t size,
                     u32* out, ID3D12PipelineState** replay = nullptr) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = b.root;
    pd.CS.pShaderBytecode = bytecode;
    pd.CS.BytecodeLength = size;
    ID3D12PipelineState* pso = nullptr;
    HRESULT hr = b.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso));
    if (FAILED(hr)) {
        printf("FAIL shader lanes: %s (%s): pipeline creation failed (0x%08lx)\n", name, path,
               (unsigned long)hr);
        return false;
    }
    b.allocator->Reset();
    b.list->Reset(b.allocator, pso);
    barrier(b.list, b.output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    b.list->CopyResource(b.output, b.upload);
    barrier(b.list, b.output, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    b.list->SetDescriptorHeaps(1, &b.heap);
    b.list->SetComputeRootSignature(b.root);
    u32 user[4] = {}; // s[0:1]: the root UAV, at offset 0 without a stride; s2: the heap's base
    b.list->SetComputeRoot32BitConstants(0, 4, user, 0);
    b.list->SetComputeRootUnorderedAccessView(1, b.output->GetGPUVirtualAddress());
    b.list->SetComputeRootShaderResourceView(2, b.shadow->GetGPUVirtualAddress());
    b.list->SetComputeRootShaderResourceView(3, b.directory->GetGPUVirtualAddress());
    b.list->SetComputeRootUnorderedAccessView(4, b.misses->GetGPUVirtualAddress());
    b.list->Dispatch(1, 1, 1);
    barrier(b.list, b.output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    b.list->CopyResource(b.readback, b.output);
    barrier(b.list, b.output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    b.list->Close();
    bool ok = execute_recording(b, name, path, out);
    if (replay && ok)
        *replay = pso;
    else
        release(pso);
    return ok;
}

static bool execute_recording(GpuBench& b, const char* name, const char* path, u32* out) {
    ID3D12CommandList* lists[] = {b.list};
    b.queue->ExecuteCommandLists(1, lists);
    b.queue->Signal(b.fence, ++b.fence_value);
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    b.fence->SetEventOnCompletion(b.fence_value, done);
    WaitForSingleObject(done, 10000);
    CloseHandle(done);
    u64 completed = b.fence->GetCompletedValue();
    if (completed == UINT64_MAX || completed < b.fence_value) {
        HRESULT reason = b.device->GetDeviceRemovedReason();
        printf("FAIL shader lanes: %s (%s): the GPU did not finish (completed 0x%llx, reason 0x%08lx)\n",
               name, path, (unsigned long long)completed, (unsigned long)reason);
        return false;
    }
    u32* p = nullptr;
    D3D12_RANGE range = {0, OUTPUT_BYTES};
    if (FAILED(b.readback->Map(0, &range, (void**)&p))) {
        printf("FAIL shader lanes: %s (%s): cannot map the readback buffer\n", name, path);
        return false;
    }
    memcpy(out, p, OUTPUT_BYTES);
    D3D12_RANGE none = {0, 0};
    b.readback->Unmap(0, &none);
    return true;
}

// The miss record after program P (its only user), whose both paths read the page without an entry and
// past the granules: each noted once, in its slot (see shader/translate.h), the other slots empty.
static u32 miss_slot(u32 page) {
    return (page * SHADER_DIRECTORY_MISS_HASH) >> (32 - SHADER_DIRECTORY_MISS_SLOT_BITS);
}

static bool check_directory_misses(GpuBench& b) {
    b.allocator->Reset();
    b.list->Reset(b.allocator, nullptr);
    b.list->CopyBufferRegion(b.readback, 0, b.misses, 0, SHADER_DIRECTORY_MISS_BYTES);
    b.list->Close();
    ID3D12CommandList* lists[] = {b.list};
    b.queue->ExecuteCommandLists(1, lists);
    b.queue->Signal(b.fence, ++b.fence_value);
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    b.fence->SetEventOnCompletion(b.fence_value, done);
    WaitForSingleObject(done, 10000);
    CloseHandle(done);
    u32* p = nullptr;
    D3D12_RANGE range = {0, SHADER_DIRECTORY_MISS_BYTES};
    if (b.fence->GetCompletedValue() < b.fence_value || FAILED(b.readback->Map(0, &range, (void**)&p))) {
        printf("FAIL shader lanes: the address directory's miss record could not be read\n");
        return false;
    }
    u32 missing = (u32)((DIRECTORY_FIRST_PAGE >> SHADER_DIRECTORY_PAGE_SHIFT) + 2);
    bool ok = true;
    for (u32 i = 0; i < SHADER_DIRECTORY_MISS_SLOTS; i++) {
        u32 expected = i == miss_slot(missing) ? missing : i == miss_slot(0xFFFFFFFFu) ? 0xFFFFFFFFu : 0;
        if (p[i] != expected) {
            printf("FAIL shader lanes: miss record slot %u holds 0x%x, expected 0x%x\n", i, p[i], expected);
            ok = false;
        }
    }
    D3D12_RANGE none = {0, 0};
    b.readback->Unmap(0, &none);
    return ok;
}

static int run_dxil(GpuBench& b, const char* name, const u32* code, u32 size, const ShaderInfo& info,
                    bool dispatched, bool precise, u32* out, ID3D12PipelineState** replay = nullptr);

// Write-miss noting on the GPU (see test_write_miss_gpu below): the bench's misses buffer,
// zeroed and read back around IR-path dispatches through the read-only-registered views.
static bool bench_finish(GpuBench& b) {
    b.list->Close();
    ID3D12CommandList* lists[] = {b.list};
    b.queue->ExecuteCommandLists(1, lists);
    b.queue->Signal(b.fence, ++b.fence_value);
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    b.fence->SetEventOnCompletion(b.fence_value, done);
    WaitForSingleObject(done, 10000);
    CloseHandle(done);
    return b.fence->GetCompletedValue() >= b.fence_value;
}

static bool zero_write_misses(GpuBench& b) {
    u32* p = nullptr;
    if (FAILED(b.readback->Map(0, nullptr, (void**)&p)))
        return false;
    memset(p, 0, SHADER_MISS_RECORD_BYTES);
    D3D12_RANGE none = {0, 0};
    b.readback->Unmap(0, &none);
    b.allocator->Reset();
    b.list->Reset(b.allocator, nullptr);
    b.list->CopyBufferRegion(b.misses, 0, b.readback, 0, SHADER_MISS_RECORD_BYTES);
    return bench_finish(b);
}

// The single nonzero write-miss entry in the record (the test's programs are its only writers
// while it runs), or none. Returns false on a bench failure.
static bool read_write_miss(GpuBench& b, u32 entry_out[4], u32* nonzero) {
    b.allocator->Reset();
    b.list->Reset(b.allocator, nullptr);
    b.list->CopyBufferRegion(b.readback, 0, b.misses, SHADER_WRITE_MISS_OFFSET,
                             SHADER_WRITE_MISS_ENTRIES * SHADER_WRITE_MISS_ENTRY_BYTES);
    if (!bench_finish(b))
        return false;
    u32* p = nullptr;
    D3D12_RANGE range = {0, SHADER_WRITE_MISS_ENTRIES * SHADER_WRITE_MISS_ENTRY_BYTES};
    if (FAILED(b.readback->Map(0, &range, (void**)&p)))
        return false;
    *nonzero = 0;
    memset(entry_out, 0, 4 * sizeof(u32));
    for (u32 i = 0; i != SHADER_WRITE_MISS_ENTRIES; i++) {
        if (!p[i * 4])
            continue;
        (*nonzero)++;
        memcpy(entry_out, p + i * 4, 4 * sizeof(u32));
    }
    D3D12_RANGE none = {0, 0};
    b.readback->Unmap(0, &none);
    return true;
}

static bool write_miss_case(GpuBench& b, const char* name, const u32* code, u32 size,
                            const ShaderInfo& info, u32 expect_slot, u32 expect_notes,
                            u32 expect_site) {
    static u32 out[OUTPUT_BYTES / 4];
    if (!zero_write_misses(b) || run_dxil(b, name, code, size, info, false, false, out) != 1)
        return false;
    u32 entry[4] = {}, nonzero = 0;
    if (!read_write_miss(b, entry, &nonzero))
        return false;
    bool ok = expect_notes == 0 ? nonzero == 0
                                : nonzero == 1 && entry[0] != 0 && entry[1] == expect_slot + 1 &&
                                      entry[2] == expect_notes && entry[3] == expect_site + 1;
    if (!ok)
        printf("FAIL shader lanes: %s: write-miss entry tag 0x%x slot %u notes %u site 0x%x "
               "(entries %u), expected slot %u notes %u site 0x%x\n",
               name, entry[0], entry[1] ? entry[1] - 1 : 0, entry[2], entry[3] ? entry[3] - 1 : 0,
               nonzero, expect_slot, expect_notes, expect_site);
    return ok;
}

// Real GPU behavior of the write-miss note (the IR tests only count ops): repeated stores note
// once per wave, lane 0 runs nothing (the elected lane is the first ACTIVE one, never lane 0
// itself), a half with no active lanes notes nothing, EXEC changes mid-block note again, typed
// runs and atomics share the wave's one note, loops note per iteration. IR path only: the HLSL
// twin notes per store site, so its counts differ by design (see translate_emit.cpp).
static bool test_write_miss_gpu(GpuBench& b, ShaderInfo info) {
    static const u32 k_raw3[] = {
        0xbe830380,                   // 0x00 s_mov_b32 s3, 0
        0xf4080301, 0xfa000000u | (WRITE_MISS_RAW_SLOT * 32u), // 0x04 s_load_dwordx4 s[12:15], s[2:3], slot
        0xd7650001, 0x020100c1,       // 0x0c v_mbcnt_lo v1
        0xd7660001, 0x020202c1,       // 0x14 v_mbcnt_hi
        0x34040282,                   // 0x1c v_lshlrev v2, 2, v1
        0x7e080201,                   // 0x20 v_mov_b32 v4, v1
        0xbf8cc07f,                   // 0x24 s_waitcnt lgkmcnt(0)
        0xe0701000, 0x80030402,       // 0x28 buffer_store_dword v4, v2, s[12:15], 0 offen
        0xe0701004, 0x80030402,       // 0x30 ... offset:4
        0xe0701008, 0x80030402,       // 0x38 ... offset:8
        0xbf810000,                   // 0x40 s_endpgm
    };
    bool ok = true;
    ok &= write_miss_case(b, "write miss raw x3", k_raw3, sizeof(k_raw3), info, WRITE_MISS_RAW_SLOT,
                          1, 0x28);
    ShaderInfo info128 = info;
    info128.threads[0] = 128;
    // Two console waves. They run split (see waves_split), so four desktop waves note, but where the GPU has
    // waves of 64.
    bool native = b.target.wave_min <= 64 && b.target.wave_max >= 64;
    ok &= write_miss_case(b, "write miss raw x3 two waves", k_raw3, sizeof(k_raw3), info128,
                          WRITE_MISS_RAW_SLOT, native ? 2 : 4, 0x28);
    static const u32 k_lane0_off[] = {
        0xbe830380,                   // 0x00 s_mov_b32 s3, 0
        0xf4080301, 0xfa000000u | (WRITE_MISS_RAW_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e080201,
        0xbf8cc07f,
        0xbefe03ff, 0xfffffffe,       // 0x28 s_mov_b32 exec_lo, 0xfffffffe (lane 0 off)
        0xe0701000, 0x80030402,       // 0x30 buffer_store_dword
        0xbf810000,
    };
    // The imm32 EXEC write unpacks the wave64 program to 64 threads (2 warps), and each warp
    // notes once: 2 notes for the one dispatched workgroup.
    ok &= write_miss_case(b, "write miss lane0 off", k_lane0_off, sizeof(k_lane0_off), info,
                          WRITE_MISS_RAW_SLOT, 2, 0x30);
    static const u32 k_half_lo_off[] = {
        0xbe830380, 0xf4080301, 0xfa000000u | (WRITE_MISS_RAW_SLOT * 32u),
        0xd7650001, 0x020100c1, 0xd7660001,
        0x020202c1, 0x34040282, 0x7e080201,
        0xbf8cc07f,
        0x7d8202a8,             // 0x28 v_cmp_lt_u32 vcc, 40, v1 (runtime mask: lanes 41+ only)
        0xbe8a246a,             // 0x2c s_and_saveexec_b64 s[10:11], vcc
        0xe0701000, 0x80030402, // 0x30 buffer_store_dword
        0xbf810000,
    };
    ok &= write_miss_case(b, "write miss half0 off", k_half_lo_off, sizeof(k_half_lo_off), info,
                          WRITE_MISS_RAW_SLOT, 1, 0x30);
    static const u32 k_half_lo_zero[] = {
        0xbe830380,
        0xf4080301, 0xfa000000u | (WRITE_MISS_RAW_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e080201,
        0xbf8cc07f,
        0xbefe04c1,                   // 0x28 s_mov_b64 exec, -1 (a 64-bit EXEC operand: proves wave64)
        0xbefe0380,                   // 0x2c s_mov_b32 exec_lo, 0 (constant: half1 still notes)
        0xe0701000, 0x80030402,       // 0x30 buffer_store_dword
        0xbf810000,
    };
    ok &= write_miss_case(b, "write miss half0 zero const", k_half_lo_zero, sizeof(k_half_lo_zero),
                          info, WRITE_MISS_RAW_SLOT, 1, 0x30);
    static const u32 k_half_hi_off[] = {
        0xbe830380,
        0xf4080301, 0xfa000000u | (WRITE_MISS_RAW_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e080201,
        0xbf8cc07f,
        0xbeff0380,                   // 0x28 s_mov_b32 exec_hi, 0
        0xe0701000, 0x80030402,       // 0x2c buffer_store_dword
        0xbf810000,
    };
    ok &= write_miss_case(b, "write miss half1 off", k_half_hi_off, sizeof(k_half_hi_off), info,
                          WRITE_MISS_RAW_SLOT, 1, 0x2c);
    static const u32 k_exec_change[] = {
        0xbe830380,
        0xf4080301, 0xfa000000u | (WRITE_MISS_RAW_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e080201,
        0xbf8cc07f,
        0xe0701000, 0x80030402,       // 0x28 buffer_store_dword
        0xbefe0380,                   // 0x30 s_mov_b32 exec_lo, 0
        0xe0701000, 0x80030402,       // 0x34 buffer_store_dword
        0xbefe04c1,                   // 0x38 s_mov_b64 exec, -1
        0xe0701000, 0x80030402,       // 0x3c buffer_store_dword
        0xbf810000,
    };
    ok &= write_miss_case(b, "write miss exec change", k_exec_change, sizeof(k_exec_change), info,
                          WRITE_MISS_RAW_SLOT, 3, 0x28);
    static const u32 k_all_off[] = {
        0xbe830380,
        0xf4080301, 0xfa000000u | (WRITE_MISS_RAW_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e080201,
        0xbf8cc07f,
        0xbefe0380,                   // 0x28 s_mov_b32 exec_lo, 0
        0xbeff0380,                   // 0x2c s_mov_b32 exec_hi, 0
        0xe0701000, 0x80030402,       // 0x30 buffer_store_dword
        0xbf810000,
    };
    ok &= write_miss_case(b, "write miss all off", k_all_off, sizeof(k_all_off), info,
                          WRITE_MISS_RAW_SLOT, 0, 0x30);
    static const u32 k_typed2[] = {
        0xbe830380,
        0xf4080301, 0xfa000000u | (WRITE_MISS_FMT_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e080201,
        0xbf8cc07f,
        0xe0102000, 0x80030402,       // 0x28 buffer_store_format_x v4, v2, s[12:15], 0 idxen
        0xe0102000, 0x80030402,       // 0x30 ... (format stores take no mem offset)
        0xbf810000,
    };
    ok &= write_miss_case(b, "write miss typed x2", k_typed2, sizeof(k_typed2), info,
                          WRITE_MISS_FMT_SLOT, 1, 0x28);
    static const u32 k_atomic2[] = {
        0xbe830380,
        0xf4080301, 0xfa000000u | (WRITE_MISS_FMT_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e060287,                   // 0x1c v_mov_b32 v3, 7
        0xbf8cc07f,
        0xe0c86000, 0x80030300,       // 0x28 buffer_atomic_add v3, v0, s[12:15], 0 idxen glc
        0xe0c86000, 0x80030300,       // 0x30 buffer_atomic_add ...
        0xbf8c3f70,                   // 0x38 s_waitcnt vmcnt(0)
        0xbf810000,
    };
    ok &= write_miss_case(b, "write miss atomic x2", k_atomic2, sizeof(k_atomic2), info,
                          WRITE_MISS_FMT_SLOT, 1, 0x28);
    static const u32 k_typed_atomic[] = {
        0xbe830380,
        0xf4080301, 0xfa000000u | (WRITE_MISS_FMT_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e080201,
        0xbf8cc07f,
        0xe0102000, 0x80030402,       // 0x28 buffer_store_format_x
        0x7e060287,                   // 0x30 v_mov_b32 v3, 7
        0xe0c86000, 0x80030300,       // 0x34 buffer_atomic_add
        0xbf8c3f70,
        0xbf810000,
    };
    ok &= write_miss_case(b, "write miss typed+atomic", k_typed_atomic, sizeof(k_typed_atomic),
                          info, WRITE_MISS_FMT_SLOT, 1, 0x28);
    static const u32 k_two_slots[] = {
        0xbe830380,
        0xf4080301, 0xfa000000u | (WRITE_MISS_RAW_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e080201,
        0xbf8cc07f,
        0xe0701000, 0x80030402,       // 0x28 buffer_store_dword via the raw slot
        0xf4080301, 0xfa000000u | (WRITE_MISS_FMT_SLOT * 32u), // 0x30 reload s[12:15] via the typed slot
        0xe0102000, 0x80030402,       // 0x38 buffer_store_format_x
        0xbf810000,
    };
    ok &= write_miss_case(b, "write miss two slots", k_two_slots, sizeof(k_two_slots), info,
                          WRITE_MISS_RAW_SLOT, 2, 0x28);
    static const u32 k_loop3[] = {
        0xbe830380,
        0xf4080301, 0xfa000000u | (WRITE_MISS_RAW_SLOT * 32u),
        0xd7650001, 0x020100c1,
        0xd7660001, 0x020202c1,
        0x34040282,
        0x7e080201,
        0xbf8cc07f,
        0xbe940380,                   // 0x28 s_mov_b32 s20, 0
        0xe0701000, 0x80030402,       // 0x2c buffer_store_dword (loop body)
        0x80148114,                   // 0x34 s_add_u32 s20, s20, 1
        0xbf0a8314,                   // 0x38 s_cmp_lt_u32 s20, 3
        0xbf85fffb,                   // 0x3c s_cbranch_scc1 (to 0x2c)
        0xbf810000,
    };
    // In 2-lane-per-thread wave64 (wave32 desktop) the loop body is emitted per half (2 * 3 = 6 notes);
    // in native wave64 (1 lane per desktop thread) the single body notes once per iteration (3 notes).
    bool native_w64 = 64 >= b.target.wave_min && b.target.wave_max >= 64;
    ok &= write_miss_case(b, "write miss loop x3", k_loop3, sizeof(k_loop3), info, WRITE_MISS_RAW_SLOT,
                          native_w64 ? 3u : 6u, 0x2c);
    return ok;
}

// HLSL path: translation, the expected texts, DXC, the run. `dispatched`: the translation dispatches
// blocks it can't structure. False if a step failed (reported).
static bool run_hlsl(GpuBench& b, const char* name, const u32* code, u32 size, const ShaderInfo& info,
                     const char* const* expect, bool precise, u32* out, bool* dispatched) {
    TranslatedShader t = {};
    if (!shader_translate(code, size, info, b.target, &t)) {
        printf("FAIL shader lanes: %s: translation failed: %s\n", name, t.error);
        t.hlsl.release();
        return false;
    }
    *dispatched = strstr(t.hlsl.data, "blocks dispatched: a loop with several entries") != nullptr ||
                  strstr(t.hlsl.data, "blocks dispatched: a loop with no way out") != nullptr;
    for (u32 e = 0; expect && expect[e]; e++) {
        bool absent = expect[e][0] == '!';
        const char* text = absent ? expect[e] + 1 : expect[e];
        if ((strstr(t.hlsl.data, text) != nullptr) == absent) {
            printf("FAIL shader lanes: %s: the translation %s \"%s\"\n%s\n", name, absent ? "has" : "lacks",
                   text, t.hlsl.data);
            t.hlsl.release();
            return false;
        }
    }
    DxcBuffer source = {t.hlsl.data, t.hlsl.length, DXC_CP_UTF8};
    const wchar_t* args[] = {L"-E", L"main", L"-T", L"cs_6_6", L"-O3", L"-HV", L"2021", L"-Gis"};
    u32 arg_count = ARRAY_COUNT(args) - (precise ? 0 : 1);
    IDxcResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(b.compiler->Compile(&source, args, arg_count, nullptr, IID_PPV_ARGS(&result))))
        result->GetStatus(&status);
    IDxcBlob* object = nullptr;
    if (SUCCEEDED(status))
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr);
    if (!object) {
        IDxcBlobUtf8* errors = nullptr;
        if (result)
            result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        printf("FAIL shader lanes: %s: compiling failed: %.400s\n%s\n", name,
               errors ? errors->GetStringPointer() : "?", t.hlsl.data);
        release(errors);
        release(result);
        t.hlsl.release();
        return false;
    }
    t.hlsl.release();
    bool ran = dispatch(b, name, "HLSL", object->GetBufferPointer(), object->GetBufferSize(), out);
    release(object);
    release(result);
    return ran;
}

// DXIL path: IR front end (which optimizes), ir_verify, lowering, dxil.dll, the run. 1 if it ran (`out`
// filled), 0 if the IR front end refused a dispatched graph, -1 on a failure (reported).
static int run_dxil(GpuBench& b, const char* name, const u32* code, u32 size, const ShaderInfo& info,
                    bool dispatched, bool precise, u32* out, ID3D12PipelineState** replay) {
    static IrShaderDesc desc; // desc.desc.resources points into it
    TranslatedShader t = {};
    IrTranslateOptions options = {};
    options.precise = precise; // the IR folds as the precise lowering computes
    if (!shader_translate_ir(code, size, info, b.target, g_ir, &desc, &t, &options)) {
        if (dispatched && strstr(t.error, "IR: control flow") != nullptr) {
            g_tally.refused++;
            tally_reason("refused", t.error);
            return 0;
        }
        printf("FAIL shader lanes: %s: IR front end: %s\n", name, t.error);
        tally_reason("IR front end", t.error);
        return -1;
    }
    char error[256] = {};
    if (!ir_verify(g_ir, error, sizeof(error))) {
        printf("FAIL shader lanes: %s: the IR does not verify: %s\n", name, error);
        tally_reason("ir_verify", error);
        return -1;
    }
    DxilBytes bytes;
    dxil_lowering_set_precise(g_lowering, precise);
    if (!dxil_from_ir(g_lowering, g_ir, desc.desc, DXIL_HASH_RETAIL, &bytes, error, sizeof(error))) {
        printf("FAIL shader lanes: %s: lowering: %s\n", name, error);
        tally_reason("lowering", error);
        return -1;
    }
    dxil_dump(name, bytes);
    if (g_validator && !dxil_validate(g_validator, name, bytes)) {
        tally_reason("dxil.dll", "does not validate");
        bytes.release();
        return -1;
    }
    bool ran = dispatch(b, name, "DXIL", bytes.data, bytes.size, out, replay);
    bytes.release();
    if (!ran) {
        tally_reason("D3D12", "pipeline creation or the run failed");
        return -1;
    }
    return 1;
}

// Checks `out` against the expectation, printing the first mismatches with `report` (as `verdict`).
// False if any.
static bool check_output(const char* name, const char* path, const u32* out, Expected expected,
                         const void* context, bool report, const char* verdict = "FAIL") {
    if (!expected)
        return true;
    u32 wrong = 0;
    for (u32 n = 0; n < OUTPUT_BYTES / 4; n++) {
        u32 want = expected(context, n);
        if (out[n] == want)
            continue;
        if (report && wrong < 4)
            printf("%s shader lanes: %s (%s) region %u lane %u: 0x%x, expected 0x%x\n", verdict, name, path,
                   n / 64, n % 64, out[n], want);
        wrong++;
    }
    if (report && wrong > 4)
        printf("%s shader lanes: %s (%s): %u dwords wrong in all\n", verdict, name, path, wrong);
    return wrong == 0;
}

// How run_program runs and compares a program.
struct RunOptions {
    // Both paths without fast math (DXC -Gis, the lowering's precise mode), for programs whose floats
    // must match to the bit (fast math lets either side fold x * 0 to 0, dropping the sign of zero).
    bool precise;
    // The HLSL path is known to compute this program wrong (see its users): its output is checked and
    // compared but reported as a note, not a failure. The DXIL path is checked as always.
    bool hlsl_known_wrong;
    // Regions (bit per region) whose dwords compare +0 and -0 as equal between the paths: DXIL's FMin and
    // FMax may return either for a pair of zeros, and the paths order and fold them differently.
    u16 zero_sign_regions;
};

// Whether HLSL's and DXIL's dword `n` count as equal under `o`.
static bool same_dword(const RunOptions& o, u32 n, u32 hlsl, u32 dxil) {
    if (hlsl == dxil)
        return true;
    return (o.zero_sign_regions >> (n / 64) & 1) && (hlsl | dxil) == 0x80000000u;
}

// Runs `code` with `info` through both paths and checks both outputs against `expected` and each other.
// With `expect` (a list ending in nullptr), the HLSL must hold each text (with a leading '!': must not).
// False if anything failed (reported in full for the first DETAILED_REPORTS failing programs).
static bool run_program(GpuBench& b, const char* name, const u32* code, u32 size, const ShaderInfo& info,
                        Expected expected, const void* context, const char* const* expect = nullptr,
                        const RunOptions& options = RunOptions{}) {
    static u32 out[2][OUTPUT_BYTES / 4];
    bool report = g_tally.reports < DETAILED_REPORTS;
    bool dispatched = false;
    g_tally.programs++;
    bool hlsl_ran = run_hlsl(b, name, code, size, info, expect, options.precise, out[0], &dispatched);
    bool hlsl_ok = hlsl_ran && check_output(name, "HLSL", out[0], expected, context, report,
                                            options.hlsl_known_wrong ? "NOTE" : "FAIL");
    int dxil = run_dxil(b, name, code, size, info, dispatched, options.precise, out[1]);
    bool dxil_ok = dxil == 0;
    if (dxil < 0)
        g_tally.failed++;
    if (dxil > 0) {
        g_tally.ran++;
        dxil_ok = check_output(name, "DXIL", out[1], expected, context, report);
        u32 differ = 0, first = 0;
        for (u32 n = 0; hlsl_ran && n < OUTPUT_BYTES / 4; n++) // out[0] is stale if HLSL did not run
            if (!same_dword(options, n, out[0][n], out[1][n]) && differ++ == 0)
                first = n;
        if (differ && report)
            printf("%s shader lanes: %s: DXIL differs from HLSL in %u dwords, first region %u lane %u: "
                   "0x%x, HLSL 0x%x\n",
                   options.hlsl_known_wrong ? "NOTE" : "FAIL", name, differ, first / 64, first % 64,
                   out[1][first], out[0][first]);
        if (!options.hlsl_known_wrong)
            dxil_ok = dxil_ok && differ == 0;
        if (dxil_ok)
            g_tally.matched++;
        else
            g_tally.differed++;
    }
    if (options.hlsl_known_wrong && hlsl_ran && !hlsl_ok) {
        printf("NOTE shader lanes: %s: the HLSL path computes it wrong, as known\n", name);
        hlsl_ok = true;
    }
    if (!hlsl_ok || !dxil_ok)
        g_tally.reports++;
    return hlsl_ok && dxil_ok;
}

// The fixed programs' expectations as callbacks: index = region * 64 + lane.
static u32 lanes_at(const void*, u32 n) {
    return lanes_expected(n / 64, n % 64);
}
static u32 waves_at(const void*, u32 n) {
    return waves_expected(n);
}
static u32 forms_at(const void*, u32 n) {
    return forms_expected(n / 64, n % 64);
}
static u32 flow64_at(const void*, u32 n) {
    return flow_expected(n / 64, n % 64, 64, 40);
}
static u32 flow32_at(const void*, u32 n) {
    return flow_expected(n / 64, n % 64, 32, 12);
}
static u32 irreducible_at(const void*, u32 n) {
    return n < 64 ? 34 : UNWRITTEN;
}
static u32 lane_writes_at(const void*, u32 n) {
    return lane_writes_expected(n / 64, n % 64);
}
static u32 alu16_lds_at(const void*, u32 n) {
    return alu16_lds_expected(n / 64, n % 64);
}
static u32 spill_reuse_at(const void*, u32 n) {
    return spill_reuse_expected(n / 64, n % 64);
}
static u32 round_at(const void*, u32 n) {
    return round_expected(n / 64, n % 64);
}
static u32 mul_legacy_at(const void*, u32 n) {
    switch (n / 64) {
    case 0:
        return 0;
    case 1:
        return n % 2 ? 0 : 0xC0C00000u; // -6.0
    default:
        return UNWRITTEN;
    }
}
static u32 movrel_at(const void*, u32 n) {
    u32 lane = n % 64;
    switch (n / 64) {
    case 0:
    case 2:
        return lane + 100;
    case 1:
    case 5:
        return lane;
    case 3:
    case 4:
        return lane + (lane >= 28 && lane < 36 ? 0u : 100u);
    case 6:
        return lane;
    case 7:
        return 33;
    default:
        return UNWRITTEN;
    }
}
static u32 narrow_f64_at(const void*, u32 n) {
    static const u32 k_expected[] = {0x3f800000u, 0x3f800001u, 0x3f800000u, 0x7f7fffffu,
                                     0xbf800001u, 1, 0, 0x80000001u, 0x80000000u, 0x7fc00008u,
                                     0x3f000000u, 0x3f800001u};
    u32 region = n / 64;
    if (region == 0)
        return k_expected[0] + (n != 0);
    return region < ARRAY_COUNT(k_expected) ? k_expected[region] : UNWRITTEN;
}
static u32 norm_f16_at(const void*, u32 n) {
    u32 lane = n % 64, sig = 0x400 + lane;
    switch (n / 64) {
    case 0: // below the nearest half-integer, even when f32 would round the scaled product onto it
        return sig * 32u - (lane != 0);
    case 1:
        return sig * 32u;
    case 2:
        return 0u - sig * 16u;
    case 3:
        return 1;
    case 4:
        return 2;
    case 5:
        return 0;
    case 6:
        return 0x8001u;
    case 7:
        return 0;
    case 8:
    case 9:
        return 32767;
    case 10:
        return 32768;
    default:
        return UNWRITTEN;
    }
}
static u32 bitcmp64_at(const void*, u32 n) {
    return n / 64 < 4 ? (n / 64 & 1u) : UNWRITTEN;
}
static u32 bfe_i64_at(const void*, u32 n) {
    static const u32 expected[] = {~0u, ~0u, 1, 0, 0, 0, 0, 1, 1, ~0u, ~0u};
    return n / 64 < ARRAY_COUNT(expected) ? expected[n / 64] : UNWRITTEN;
}
static u32 pack_f16_at(const void*, u32 n) {
    u32 lane = n % 64;
    if (n >= 128)
        return UNWRITTEN;
    if (n >= 64 && lane >= 28 && lane < 36)
        return 0x7C408000u | (lane << 16);
    return 0x8040FC40u | (lane << 16) | lane;
}
static u32 swizzle_at(const void*, u32 n) {
    u32 lane = n % 64, half = lane & 32u;
    switch (n / 64) {
    case 0:
        if (lane < 29 || lane > 34)
            return lane + 1;
        return lane == 29 || lane == 34 ? 0 : (lane ^ 1u) + 1;
    case 1:
        return lane ^ 3u;
    case 2:
        return half | ((lane + 1) % 32);
    case 3:
        return half | ((lane + 31) % 32);
    case 4: {
        // AMD ISA §12.13.1 FFT 0 example, converted to zero-based lane numbers.
        static const u8 k_fft[] = {0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30,
                                   1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31};
        return half | k_fft[lane % 32];
    }
    case 5:
        return lane;
    case 6:
    case 9:
        return lane & 1u ? half | ((lane + 2) % 32) : lane;
    case 7:
        return lane & 1u ? lane : half | ((lane + 30) % 32);
    case 8:
        return (lane & 3u) == 3u ? half | ((lane + 4) % 32) : lane;
    case 10: {
        static const u8 k_partial[] = {32, 31, 0, 33, 0, 35}; // lanes 29..34
        return lane < 29 || lane > 34 ? lane + 1 : k_partial[lane - 29];
    }
    default:
        return UNWRITTEN;
    }
}
static u32 swizzle32_at(const void* context, u32 n) {
    return n / 64 >= 6 && n % 64 < 32 ? swizzle_at(context, n) : UNWRITTEN;
}
static u32 wrap_at(const void*, u32 n) {
    return wrap_expected(n / 64, n % 64);
}
static u32 ray_tracing_at(const void*, u32 n) {
    return ray_tracing_expected(n / 64, n % 64);
}
static u32 lds_signed_at(const void*, u32 n) {
    return lds_signed_expected(n / 64, n % 64);
}
static u32 directory_at(const void*, u32 n) {
    return directory_expected(n / 64, n % 64);
}
static u32 code_data_at(const void*, u32 n) {
    return code_data_expected(n / 64, n % 64);
}
static u32 brev64_at(const void*, u32 n) {
    return brev64_expected(n / 64);
}
static u32 mask_swaps_at(const void*, u32 n) {
    return mask_swaps_expected(n / 64, n % 64);
}
static u32 loop_descriptor_at(const void*, u32 n) {
    return loop_descriptor_expected(n / 64);
}
static u32 image_elements_at(const void*, u32 n) {
    return image_elements_expected(n / 64, n % 64);
}

static u32 raw_view_bias_at(const void*, u32 n) {
    return raw_view_bias_expected(n / 64, n % 64);
}
static u32 divergent_lds_at(const void*, u32 n) {
    return n < 128 ? (n & 63) + 257 : UNWRITTEN;
}
static u32 capped_barrier_at(const void*, u32 n) {
    return n < 128 ? n + 0x42 : UNWRITTEN;
}

// Programs F: random control flow graphs, run on the GPU and walked on the CPU. Each block mixes its
// number into a path hash (s12 = s12 * 31 + block + 1), steps a random sequence (s11) and sets SCC from
// one of its bits, then ends in a jump (unconditional, on SCC clear or set, to any block before or after
// it, or to the end), the end of the program, or falls through. The program stores both registers at its
// end: any block reached out of order changes the hash. Graphs come reducible or not, with loops nested
// and left in all ways, so they reach every placement the structured emission has (and the dispatcher).
#define GRAPH_MAX_BLOCKS  40
#define GRAPH_BLOCK_WORDS 12   // fixed, so that jump offsets follow from block numbers
#define GRAPH_MAX_STEPS   3000 // blocks the CPU walk takes before it gives a graph up as endless
#define GRAPH_PROGRAMS    200

enum GraphEnd : u8 { END_BRANCH, END_SCC0, END_SCC1, END_PROGRAM, END_FALL };

struct RandomGraph {
    u32 blocks;
    u32 seed; // s11 at the start
    GraphEnd end[GRAPH_MAX_BLOCKS];
    u32 target[GRAPH_MAX_BLOCKS]; // jumps: the block, or `blocks` for the program's end
};

static u32 g_graph_random = 0x2545F491u;

static u32 graph_random(u32 range) {
    g_graph_random = g_graph_random * 1103515245u + 12345u;
    return (g_graph_random >> 8) % range;
}

static void make_graph(RandomGraph& g) {
    g.blocks = 2 + graph_random(GRAPH_MAX_BLOCKS - 1);
    g.seed = graph_random(0x7FFFFFFF) | 1;
    u32 back = graph_random(5); // in 8: how often a jump goes back
    for (u32 b = 0; b < g.blocks; b++) {
        static const GraphEnd k_ends[10] = {END_BRANCH, END_BRANCH, END_SCC0, END_SCC0,    END_SCC0,
                                            END_SCC1,   END_SCC1,   END_SCC1, END_PROGRAM, END_FALL};
        g.end[b] = k_ends[graph_random(10)];
        if (b + 1 == g.blocks && g.end[b] == END_FALL)
            g.end[b] = END_PROGRAM;
        g.target[b] = graph_random(8) < back ? graph_random(b + 1) : b + 1 + graph_random(g.blocks - b);
    }
}

// The bit of s11 block b sets SCC from.
static u32 graph_bit(u32 b) {
    return 16 + b % 8;
}

// What the program stores: false if it doesn't end within GRAPH_MAX_STEPS blocks.
static bool walk_graph(const RandomGraph& g, u32* hash, u32* sequence) {
    u32 h = 0, s = g.seed, b = 0;
    for (u32 step = 0; step < GRAPH_MAX_STEPS; step++) {
        h = h * 31 + b + 1;
        s = s * 1103515245u + 12345u;
        bool scc = ((s >> graph_bit(b)) & 1) != 0;
        u32 next = b + 1;
        switch (g.end[b]) {
        case END_BRANCH:
            next = g.target[b];
            break;
        case END_SCC0:
            next = scc ? b + 1 : g.target[b];
            break;
        case END_SCC1:
            next = scc ? g.target[b] : b + 1;
            break;
        case END_PROGRAM:
            next = g.blocks;
            break;
        case END_FALL:
            break;
        }
        if (next >= g.blocks) {
            *hash = h;
            *sequence = s;
            return true;
        }
        b = next;
    }
    return false;
}

// Assembles the graph; returns the size in bytes.
static u32 assemble_graph(const RandomGraph& g, u32* code) {
    u32 n = 0;
    code[n++] = 0xbe8203c1; // s_mov_b32 s2, -1
    code[n++] = 0xbe830380; // s_mov_b32 s3, 0
    code[n++] = 0xd7650001; // v_mbcnt_lo_u32_b32 v1, -1, 0
    code[n++] = 0x020100c1;
    code[n++] = 0xd7660001; // v_mbcnt_hi_u32_b32 v1, -1, v1
    code[n++] = 0x020202c1;
    code[n++] = 0x34040282; // v_lshlrev_b32 v2, 2, v1
    code[n++] = 0xbe8b03ff; // s_mov_b32 s11, seed
    code[n++] = g.seed;
    code[n++] = 0xbe8c0380; // s_mov_b32 s12, 0
    u32 first = n;
    u32 end = first + g.blocks * GRAPH_BLOCK_WORDS; // the store at the end
    for (u32 b = 0; b < g.blocks; b++) {
        code[n++] = 0x930cff0c; // s_mul_i32 s12, s12, 31
        code[n++] = 31;
        code[n++] = 0x800cff0c; // s_add_u32 s12, s12, b + 1
        code[n++] = b + 1;
        code[n++] = 0x930bff0b; // s_mul_i32 s11, s11, 1103515245
        code[n++] = 1103515245u;
        code[n++] = 0x800bff0b; // s_add_u32 s11, s11, 12345
        code[n++] = 12345;
        code[n++] = 0x900d000b | (128 + graph_bit(b)) << 8; // s_lshr_b32 s13, s11, bit
        code[n++] = 0x870d810d;                             // s_and_b32 s13, s13, 1
        code[n++] = 0xbf06810d;                             // s_cmp_eq_u32 s13, 1
        u32 to = g.end[b] == END_PROGRAM || g.target[b] >= g.blocks ? end
                                                                    : first + g.target[b] * GRAPH_BLOCK_WORDS;
        u32 offset = (u32)((s32)to - (s32)(n + 1)) & 0xFFFF; // in dwords from the next instruction
        switch (g.end[b]) {
        case END_BRANCH:
        case END_PROGRAM:
            code[n++] = 0xbf820000 | offset; // s_branch
            break;
        case END_SCC0:
            code[n++] = 0xbf840000 | offset; // s_cbranch_scc0
            break;
        case END_SCC1:
            code[n++] = 0xbf850000 | offset; // s_cbranch_scc1
            break;
        case END_FALL:
            code[n++] = 0xbf800000; // s_nop 0
            break;
        }
    }
    code[n++] = 0x7e08020c; // v_mov_b32 v4, s12
    code[n++] = 0xe0701000; // buffer_store_dword v4, v2, s[0:3], 0 offen
    code[n++] = 0x80000402;
    code[n++] = 0x7e08020b; // v_mov_b32 v4, s11
    code[n++] = 0xe0701100; // buffer_store_dword v4, v2, s[0:3], 0 offen offset:256
    code[n++] = 0x80000402;
    code[n++] = 0xbf810000; // s_endpgm
    return n * 4;
}

// Programs H: random masking code, run on the GPU and simulated on the CPU. Vector ALU writes to v4-v11
// under nested ifs (s_and_saveexec, a skip-over branch or not, an else side or not, the end restoring the
// saved mask with s_or or s_mov), v_cmpx narrowing, loops lanes leave one by one, whole-wave code and
// plain lane reads; the saved masks are used where s_and_saveexec put them, or copied, swapped with three
// XORs or parked in spill lanes first. Every lane of v4-v13 is stored at the end, so a write that skips
// its EXEC guard while some later read sees the lanes outside EXEC changes the stores (see
// shader/translate_lanes.cpp). Skip-over branches jump over code that does nothing with EXEC empty (but
// for whole-wave writes, left out there), so the CPU runs every instruction in order.
#define MASKING_PROGRAMS  150 // of each wave size
#define MASKING_MAX_WORDS 1024
#define MASKING_DEPTH     4
#define MASKING_REGIONS   10 // v4-v13
#define MASKING_EXEC      126
#define MASKING_VCC       106
#define MASKING_SPILL     30 // the spill VGPR

enum MaskHome : u8 { HOME_SAVED, HOME_COPY, HOME_SPILL };

struct MaskFrame {
    u64 saved;     // EXEC before the if
    MaskHome home; // where the saved mask is now
    bool else_done;
    u32 skip;     // the skip-over branch still to point at the next else or end, or ~0u
    bool skipped; // that branch jumps (EXEC is empty there)
};

struct MaskingProgram {
    bool wave64;
    u32 lanes;
    u32 code[MASKING_MAX_WORDS];
    u32 n;
    u64 exec;
    u32 v[16][64]; // the CPU's vector registers
    MaskFrame frames[MASKING_DEPTH];
    u32 depth;
};

// A vector ALU instruction: v_mov_b32 dst, k, or v_add_nc_u32 / v_xor_b32 / v_and_b32 dst, a or k, b.
struct MaskAlu {
    u32 op; // VOP2 opcode, or 0 for the move
    u32 dst, a, b;
    bool literal;
    u32 k;
};

static void mask_put(MaskingProgram& m, u32 word) {
    if (m.n < MASKING_MAX_WORDS)
        m.code[m.n++] = word;
}

static u32 mask_sop1(const MaskingProgram& m, u32 op64, u32 op32, u32 dst, u32 src) {
    return 0xBE800000u | dst << 16 | (m.wave64 ? op64 : op32) << 8 | src;
}

static u32 mask_sop2(const MaskingProgram& m, u32 op64, u32 op32, u32 dst, u32 a, u32 b) {
    return 0x80000000u | (m.wave64 ? op64 : op32) << 23 | dst << 16 | b << 8 | a;
}

static u64 mask_all(const MaskingProgram& m) {
    return m.wave64 ? ~0ull : 0xFFFFFFFFull;
}

static bool mask_on(u64 mask, u32 lane) {
    return ((mask >> lane) & 1) != 0;
}

// SGPRs of nesting level d: where s_and_saveexec saves, and where the saved mask is copied or swapped.
static u32 mask_save_reg(u32 d) {
    return 20 + 2 * d;
}

static u32 mask_copy_reg(u32 d) {
    return 40 + 2 * d;
}

// A vector register sources read: the lane number (v1) or v4-v13.
static u32 mask_source() {
    u32 r = graph_random(11);
    return r == 0 ? 1 : 3 + r;
}

static MaskAlu mask_alu_random() {
    static const u32 k_ops[4] = {0, 37, 29, 27}; // move, v_add_nc_u32, v_xor_b32, v_and_b32
    MaskAlu a;
    a.op = k_ops[graph_random(4)];
    a.dst = 4 + graph_random(8);
    a.a = mask_source();
    a.b = mask_source();
    a.literal = a.op == 0 || graph_random(2) == 0;
    a.k = graph_random(0x7FFFFFFF);
    return a;
}

static void mask_alu_emit(MaskingProgram& m, const MaskAlu& a) {
    if (a.op == 0)
        mask_put(m, 0x7E000000u | a.dst << 17 | 1u << 9 | 0xFF); // v_mov_b32 dst, k
    else
        mask_put(m, a.op << 25 | a.dst << 17 | a.b << 9 | (a.literal ? 0xFF : 256 + a.a));
    if (a.literal)
        mask_put(m, a.k);
}

static void mask_alu_run(MaskingProgram& m, const MaskAlu& a) {
    for (u32 l = 0; l < m.lanes; l++) {
        if (!mask_on(m.exec, l))
            continue;
        u32 x = a.literal ? a.k : m.v[a.a][l], y = m.v[a.b][l];
        m.v[a.dst][l] = a.op == 0 ? a.k : a.op == 37 ? x + y : a.op == 29 ? x ^ y : x & y;
    }
}

static void mask_alu(MaskingProgram& m) {
    MaskAlu a = mask_alu_random();
    mask_alu_emit(m, a);
    mask_alu_run(m, a);
}

// v_readlane_b32 sdst, vsrc, lane; v_writelane_b32 vdst, ssrc, lane.
static void mask_readlane(MaskingProgram& m, u32 sdst, u32 vsrc, u32 lane) {
    mask_put(m, 0xD7600000u | sdst);
    mask_put(m, (256 + vsrc) | (128 + lane) << 9 | 0x80u << 18);
}

static void mask_writelane(MaskingProgram& m, u32 vdst, u32 ssrc, u32 lane) {
    mask_put(m, 0xD7610000u | vdst);
    mask_put(m, ssrc | (128 + lane) << 9 | 0x80u << 18);
}

// v_add_nc_u32 dst, s50, dst after s50 = lane `lane` of `src`: a lane read's value used by the lanes in EXEC.
static void mask_add_lane(MaskingProgram& m, u32 src, u32 lane) {
    u32 dst = 4 + graph_random(8);
    u32 value = m.v[src][lane];
    mask_readlane(m, 50, src, lane);
    mask_put(m, 37u << 25 | dst << 17 | dst << 9 | 50);
    for (u32 l = 0; l < m.lanes; l++)
        if (mask_on(m.exec, l))
            m.v[dst][l] += value;
}

// A compare into VCC (clear outside EXEC): on the lane number, or on a bit of a register.
static u64 mask_condition(MaskingProgram& m, u32 gt_op, u32 lt_op) {
    u64 result = 0;
    if (graph_random(3) != 0) {
        u32 k = graph_random(m.lanes + 1);
        bool gt = graph_random(2) == 0;
        mask_put(m, 0x7C000000u | (gt ? gt_op : lt_op) << 17 | 1u << 9 | (128 + k));
        for (u32 l = 0; l < m.lanes; l++)
            if (mask_on(m.exec, l) && (gt ? k > l : k < l))
                result |= 1ull << l;
        return result;
    }
    u32 src = mask_source();
    u32 bit = 1u << graph_random(6);
    mask_put(m, 27u << 25 | 14u << 17 | src << 9 | (128 + bit)); // v_and_b32 v14, bit, src
    for (u32 l = 0; l < m.lanes; l++)
        if (mask_on(m.exec, l))
            m.v[14][l] = m.v[src][l] & bit;
    mask_put(m, 0x7C000000u | lt_op << 17 | 14u << 9 | 128); // 0 < v14
    for (u32 l = 0; l < m.lanes; l++)
        if (mask_on(m.exec, l) && m.v[14][l] != 0)
            result |= 1ull << l;
    return result;
}

static void mask_skip_over(MaskingProgram& m, MaskFrame& f) {
    if (graph_random(2) == 0)
        return;
    f.skip = m.n;
    f.skipped = m.exec == 0;
    mask_put(m, 0xBF880000u); // s_cbranch_execz, pointed later
}

static void mask_skip_here(MaskingProgram& m, MaskFrame& f) {
    if (f.skip != ~0u)
        m.code[f.skip] |= (u32)(m.n - (f.skip + 1)) & 0xFFFF;
    f.skip = ~0u;
    f.skipped = false;
}

static void mask_if(MaskingProgram& m) {
    u32 d = m.depth++;
    MaskFrame& f = m.frames[d];
    u64 vcc = mask_condition(m, 0xc4, 0xc1); // v_cmp_gt_u32, v_cmp_lt_u32
    f.saved = m.exec;
    f.home = HOME_SAVED;
    f.else_done = false;
    f.skip = ~0u;
    f.skipped = false;
    u32 save = mask_save_reg(d), copy = mask_copy_reg(d);
    mask_put(m, mask_sop1(m, 36, 60, save, MASKING_VCC)); // s_and_saveexec
    m.exec &= vcc;
    switch (graph_random(5)) {
    case 0: // s_mov to another register
        mask_put(m, mask_sop1(m, 4, 3, copy, save));
        f.home = HOME_COPY;
        break;
    case 1: // swapped with another register by three XORs
        mask_put(m, mask_sop2(m, 19, 18, save, save, copy));
        mask_put(m, mask_sop2(m, 19, 18, copy, copy, save));
        mask_put(m, mask_sop2(m, 19, 18, save, save, copy));
        f.home = HOME_COPY;
        break;
    case 2: // parked in spill lanes, the register then cleared
        mask_writelane(m, MASKING_SPILL, save, 2 * d);
        if (m.wave64)
            mask_writelane(m, MASKING_SPILL, save + 1, 2 * d + 1);
        mask_put(m, mask_sop1(m, 4, 3, save, 128));
        f.home = HOME_SPILL;
        break;
    default:
        break;
    }
    mask_skip_over(m, f);
}

// The register holding level d's saved mask, reloaded from its spill lanes if parked there.
static u32 mask_saved(MaskingProgram& m, MaskFrame& f, u32 d) {
    if (f.home == HOME_COPY)
        return mask_copy_reg(d);
    if (f.home == HOME_SPILL) {
        mask_readlane(m, mask_save_reg(d), MASKING_SPILL, 2 * d);
        if (m.wave64)
            mask_readlane(m, mask_save_reg(d) + 1, MASKING_SPILL, 2 * d + 1);
        f.home = HOME_SAVED;
    }
    return mask_save_reg(d);
}

static void mask_else(MaskingProgram& m) {
    u32 d = m.depth - 1;
    MaskFrame& f = m.frames[d];
    mask_skip_here(m, f);
    u32 saved = mask_saved(m, f, d);
    mask_put(m, mask_sop2(m, 21, 20, MASKING_EXEC, saved, MASKING_EXEC)); // s_andn2 exec, saved, exec
    m.exec = f.saved & ~m.exec;
    f.else_done = true;
    mask_skip_over(m, f);
}

static void mask_end_if(MaskingProgram& m) {
    u32 d = m.depth - 1;
    MaskFrame& f = m.frames[d];
    mask_skip_here(m, f);
    u32 saved = mask_saved(m, f, d);
    if (graph_random(2) == 0)
        mask_put(m, mask_sop2(m, 17, 16, MASKING_EXEC, MASKING_EXEC, saved)); // s_or exec, exec, saved
    else
        mask_put(m, mask_sop1(m, 4, 3, MASKING_EXEC, saved)); // s_mov exec, saved
    m.exec = f.saved;
    m.depth--;
}

// Whole-wave code: s_or_saveexec -1, maybe a write of every lane, a lane read, EXEC back. The write only
// where no skip-over branch jumps past it (the only code here that does something with EXEC empty).
static void mask_whole_wave(MaskingProgram& m) {
    bool skipped = false;
    for (u32 d = 0; d < m.depth; d++)
        skipped = skipped || m.frames[d].skipped;
    u64 saved = m.exec;
    mask_put(m, mask_sop1(m, 37, 61, 30, 193));
    m.exec = mask_all(m);
    if (!skipped && graph_random(2) == 0)
        mask_alu(m);
    u32 src = mask_source(), lane = graph_random(m.lanes);
    u32 value = m.v[src][lane];
    mask_readlane(m, 50, src, lane);
    mask_put(m, mask_sop1(m, 4, 3, MASKING_EXEC, 30));
    m.exec = saved;
    u32 dst = 4 + graph_random(8);
    mask_put(m, 37u << 25 | dst << 17 | dst << 9 | 50); // v_add_nc_u32 dst, s50, dst
    for (u32 l = 0; l < m.lanes; l++)
        if (mask_on(m.exec, l))
            m.v[dst][l] += value;
}

// A loop lanes leave one by one: v12 counts the passes, a lane leaves once it passes v13 = lane & k.
static void mask_loop(MaskingProgram& m) {
    u64 saved = m.exec;
    u32 k = 1 + graph_random(7);
    mask_put(m, mask_sop1(m, 4, 3, 60, MASKING_EXEC));
    mask_put(m, 0x7E000000u | 12u << 17 | 1u << 9 | 128);     // v_mov_b32 v12, 0
    mask_put(m, 27u << 25 | 13u << 17 | 1u << 9 | (128 + k)); // v_and_b32 v13, k, v1
    for (u32 l = 0; l < m.lanes; l++)
        if (mask_on(m.exec, l)) {
            m.v[12][l] = 0;
            m.v[13][l] = l & k;
        }
    u32 top = m.n;
    MaskAlu body[3];
    u32 count = 1 + graph_random(3);
    for (u32 i = 0; i < count; i++) {
        body[i] = mask_alu_random();
        mask_alu_emit(m, body[i]);
    }
    mask_put(m, 37u << 25 | 12u << 17 | 12u << 9 | 129);                        // v_add_nc_u32 v12, 1, v12
    mask_put(m, 0x7C000000u | 0xc4u << 17 | 13u << 9 | (256 + 12));             // v_cmp_gt_u32 vcc, v12, v13
    mask_put(m, mask_sop2(m, 21, 20, MASKING_EXEC, MASKING_EXEC, MASKING_VCC)); // s_andn2 exec, exec, vcc
    mask_put(m, 0xBF890000u | ((u32)(top - (m.n + 1)) & 0xFFFF));               // s_cbranch_execnz top
    mask_put(m, mask_sop1(m, 4, 3, MASKING_EXEC, 60));
    do {
        for (u32 i = 0; i < count; i++)
            mask_alu_run(m, body[i]);
        u64 leave = 0;
        for (u32 l = 0; l < m.lanes; l++)
            if (mask_on(m.exec, l) && ++m.v[12][l] > m.v[13][l])
                leave |= 1ull << l;
        m.exec &= ~leave;
    } while (m.exec != 0);
    m.exec = saved;
}

static void make_masking(MaskingProgram& m, bool wave64) {
    m.wave64 = wave64;
    m.lanes = wave64 ? 64 : 32;
    m.n = 0;
    m.depth = 0;
    m.exec = mask_all(m);
    mask_put(m, 0xbe8203c1); // s_mov_b32 s2, -1
    mask_put(m, 0xbe830380); // s_mov_b32 s3, 0
    mask_put(m, 0xd7650001); // v_mbcnt_lo_u32_b32 v1, -1, 0
    mask_put(m, 0x020100c1);
    if (wave64) {
        mask_put(m, 0xd7660001); // v_mbcnt_hi_u32_b32 v1, -1, v1
        mask_put(m, 0x020202c1);
    }
    mask_put(m, 0x34040282); // v_lshlrev_b32 v2, 2, v1
    for (u32 l = 0; l < m.lanes; l++)
        m.v[1][l] = l;
    for (u32 r = 4; r <= 14; r++) {
        u32 k = graph_random(0x7FFFFFFF);
        mask_put(m, 37u << 25 | r << 17 | 1u << 9 | 0xFF); // v_add_nc_u32 vr, k, v1
        mask_put(m, k);
        for (u32 l = 0; l < m.lanes; l++)
            m.v[r][l] = k + l;
    }
    u32 steps = 20 + graph_random(50);
    for (u32 s = 0; s < steps && m.n + 64 < MASKING_MAX_WORDS; s++) {
        u32 pick = graph_random(16);
        if (pick < 6 || (pick >= 9 && pick < 13 && m.depth == 0))
            mask_alu(m);
        else if (pick < 9)
            m.depth < MASKING_DEPTH ? mask_if(m) : mask_alu(m);
        else if (pick == 9)
            m.frames[m.depth - 1].else_done ? mask_end_if(m) : mask_else(m);
        else if (pick < 12)
            mask_end_if(m);
        else if (pick == 12)
            m.exec &= mask_condition(m, 0xd4, 0xd1); // v_cmpx_gt_u32, v_cmpx_lt_u32 (inside an if)
        else if (pick == 13)
            mask_whole_wave(m);
        else if (pick == 14)
            mask_add_lane(m, mask_source(), graph_random(m.lanes));
        else
            mask_loop(m);
    }
    while (m.depth)
        mask_end_if(m);
    for (u32 r = 0; r < MASKING_REGIONS; r++) {
        mask_put(m, 0xE0701000u | r * 256); // buffer_store_dword v(4 + r), v2, s[0:3], 0 offen offset:256r
        mask_put(m, 0x80000002u | (4 + r) << 8);
    }
    mask_put(m, 0xbf810000); // s_endpgm
}

// Programs K: random ALU code, run through both paths and compared with each other (there is no CPU model:
// the HLSL path is the oracle). Integer, float and scalar instructions of every encoding (VOP1, VOP2,
// VOP3 with modifiers and three sources, VOPC into VCC or an SGPR pair, SOP1, SOP2, SOPC), with sources
// from the lanes (values differ per lane), from constants (which both paths fold), from uniform values
// that aren't constants (lane reads), inline constants and literals; carries and masks through VCC, SCC
// and SGPR pairs. Floats mostly stay away from NaN and denormals (their bits may differ legitimately): the
// float registers start from small whole numbers or halves and take additions, products, roundings and
// conversions from integers (which round alike on both paths in precise mode), never divisions or
// transcendentals; long chains of products can still reach infinity.
// At the end every register is stored: v4-v13 (integers) in regions 0-9, v14-v17 (floats) in 10-13,
// the scalars, SCC and the masks in lanes of region 14, VCC per lane in region 15.
#define ALU_PROGRAMS    150 // of each wave size
#define ALU_MAX_WORDS   1024
#define ALU_INT_FIRST   4 // v4-v13
#define ALU_INT_COUNT   10
#define ALU_FLT_FIRST   14 // v14-v17
#define ALU_FLT_COUNT   4
#define ALU_SGPR_FIRST  20 // s20-s29
#define ALU_SGPR_COUNT  10
#define ALU_MASK        30 // s30 (s[30:31] in wave64): compares of VOP3 write a mask there
#define ALU_SRC_VCC_LO  106
#define ALU_SRC_VCC_HI  107
#define ALU_SRC_LITERAL 255
#define ALU_SRC_VGPR    256

#define ALU_MAX_STEPS 80

struct AluProgram {
    bool wave64;
    u32 lanes;
    u32 code[ALU_MAX_WORDS];
    u32 n;
    u32 steps;
    u32 step_at[ALU_MAX_STEPS + 1]; // where each random instruction starts; [steps]: the stores
    bool float_min_max;             // has float minimum, maximum or median instructions
};

static void alu_put(AluProgram& g, u32 word) {
    if (g.n < ALU_MAX_WORDS)
        g.code[g.n++] = word;
}

// Operand encodings (9-bit source fields).
static u32 alu_int_vgpr() {
    u32 r = graph_random(ALU_INT_COUNT + 1);
    return ALU_SRC_VGPR + (r == ALU_INT_COUNT ? 1 : ALU_INT_FIRST + r); // or v1, the lane
}
static u32 alu_flt_vgpr() {
    return ALU_SRC_VGPR + ALU_FLT_FIRST + graph_random(ALU_FLT_COUNT);
}
static u32 alu_sgpr() {
    return ALU_SGPR_FIRST + graph_random(ALU_SGPR_COUNT);
}
static u32 alu_int_inline() {
    return 128 + graph_random(81); // 0..64, -1..-16
}
static u32 alu_flt_inline() {
    return graph_random(4) == 0 ? 128 : 240 + graph_random(8); // 0, +-0.5, +-1, +-2, +-4
}

// Any 32 bits.
static u32 alu_random_dword() {
    u32 high = graph_random(0x10000);
    return high << 16 | graph_random(0x10000);
}

// The bits of a random float that is a whole number of small magnitude (or a half).
static u32 alu_flt_literal() {
    s32 whole = (s32)graph_random(4001) - 2000;
    f32 f = (f32)whole * (graph_random(4) == 0 ? 0.5f : 1.0f);
    u32 bits;
    memcpy(&bits, &f, 4);
    return bits;
}

// A source of an integer instruction: mostly the integer registers, else an SGPR, an inline constant or
// (where `literal` is given and none is taken yet) a literal.
static u32 alu_int_source(u32* literal, bool* has_literal) {
    u32 pick = graph_random(10);
    if (pick < 5)
        return alu_int_vgpr();
    if (pick < 7)
        return alu_sgpr();
    if (pick < 9 || !literal || *has_literal)
        return alu_int_inline();
    *has_literal = true;
    *literal = graph_random(2) ? alu_random_dword() : graph_random(64);
    return ALU_SRC_LITERAL;
}

// A source of a scalar instruction: an SGPR, an inline constant or (as above) a literal.
static u32 alu_scalar_source(u32* literal, bool* has_literal) {
    u32 source = alu_int_source(literal, has_literal);
    return source >= ALU_SRC_VGPR ? alu_sgpr() : source;
}

static u32 alu_flt_source(u32* literal, bool* has_literal) {
    u32 pick = graph_random(10);
    if (pick < 7)
        return alu_flt_vgpr();
    if (pick < 9 || !literal || *has_literal)
        return alu_flt_inline();
    *has_literal = true;
    *literal = alu_flt_literal();
    return ALU_SRC_LITERAL;
}

static void alu_vop1(AluProgram& g, u32 op, u32 dst, u32 src, u32 literal, bool has_literal) {
    alu_put(g, 0x7E000000u | dst << 17 | op << 9 | src);
    if (has_literal)
        alu_put(g, literal);
}
static void alu_vop2(AluProgram& g, u32 op, u32 dst, u32 src0, u32 vsrc1, u32 literal, bool has_literal) {
    alu_put(g, op << 25 | dst << 17 | (vsrc1 - ALU_SRC_VGPR) << 9 | src0);
    if (has_literal)
        alu_put(g, literal);
}
static void alu_vopc(AluProgram& g, u32 op, u32 src0, u32 vsrc1, u32 literal, bool has_literal) {
    alu_put(g, 0x7C000000u | op << 17 | (vsrc1 - ALU_SRC_VGPR) << 9 | src0);
    if (has_literal)
        alu_put(g, literal);
}
static void alu_vop3(AluProgram& g, u32 op, u32 dst, u32 s0, u32 s1, u32 s2, u32 abs, u32 neg, u32 literal,
                     bool has_literal) {
    alu_put(g, 0xD4000000u | op << 16 | abs << 8 | dst);
    alu_put(g, s0 | s1 << 9 | s2 << 18 | neg << 29);
    if (has_literal)
        alu_put(g, literal);
}
static void alu_sop2(AluProgram& g, u32 op, u32 dst, u32 a, u32 b, u32 literal, bool has_literal) {
    alu_put(g, 0x80000000u | op << 23 | dst << 16 | b << 8 | a);
    if (has_literal)
        alu_put(g, literal);
}
static void alu_sop1(AluProgram& g, u32 op, u32 dst, u32 a, u32 literal, bool has_literal) {
    alu_put(g, 0xBE800000u | dst << 16 | op << 8 | a);
    if (has_literal)
        alu_put(g, literal);
}
static void alu_sopc(AluProgram& g, u32 op, u32 a, u32 b, u32 literal, bool has_literal) {
    alu_put(g, 0xBF000000u | op << 16 | b << 8 | a);
    if (has_literal)
        alu_put(g, literal);
}

static u32 alu_int_dst() {
    return ALU_INT_FIRST + graph_random(ALU_INT_COUNT);
}
static u32 alu_flt_dst() {
    return ALU_FLT_FIRST + graph_random(ALU_FLT_COUNT);
}
static u32 alu_sgpr_dst() {
    return ALU_SGPR_FIRST + graph_random(ALU_SGPR_COUNT);
}

// One random instruction.
static void alu_step(AluProgram& g) {
    // Not here: what neither front end translates yet (v_mul_hi_i32_i24, v_sad_u32); what the HLSL path
    // computes with signed arithmetic DXC assumes doesn't overflow, so that it goes wrong where it does
    // (v_mul_i32_i24, v_mad_i32_i24, v_mad_i32_i16, s_absdiff_i32: program M checks the DXIL path on
    // them); v_fma_f32, whose only DXIL form (FMad) may be fused or not, and which the paths fold or
    // leave to the driver differently.
    // Integer VOP2 (v_add/sub/subrev_nc_u32, min/max i32/u32, shifts, logic, 24-bit unsigned multiplies),
    // the carry forms through VCC (v_add/sub/subrev_co_ci_u32) and v_cndmask_b32 on VCC.
    static const u8 k_int_vop2[] = {37, 38, 39, 17, 18, 19, 20, 22, 24, 26,
                                    27, 28, 29, 30, 11, 12, 40, 41, 42, 1};
    // Integer VOP1: v_mov, v_not, v_bfrev, v_ffbh_u32, v_ffbl_b32, v_ffbh_i32.
    static const u8 k_int_vop1[] = {1, 55, 56, 57, 58, 59};
    // VOP3 only, three sources: bfe u/i, bfi, alignbit, alignbyte, min3/max3/med3 i/u, xor3, perm, xad,
    // lshl_add, add_lshl, add3, lshl_or, and_or, or3, mad_u32_u24, mad_u32_u16.
    static const u16 k_int_vop3[] = {0x148, 0x149, 0x14a, 0x14e, 0x14f, 0x152, 0x153, 0x155,
                                     0x156, 0x158, 0x159, 0x178, 0x344, 0x345, 0x346, 0x347,
                                     0x36d, 0x36f, 0x371, 0x372, 0x143, 0x373};
    // Two sources: mul_lo/hi u32, mul_hi_i32, bfm, bcnt, add/sub_nc_i32, cvt_pk_u16_u32 / i16_i32.
    static const u16 k_int_vop3_two[] = {0x169, 0x16a, 0x16c, 0x363, 0x364, 0x376, 0x37f, 0x36a, 0x36b};
    // Integer compares (lt/eq/le/gt/ne/ge, signed and unsigned).
    static const u8 k_int_cmp[] = {0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6};
    // Float VOP2 (add, sub, subrev, mul, min, max), VOP1 (fract, trunc, ceil, rndne, floor), compares.
    static const u8 k_flt_vop2[] = {3, 4, 5, 8, 15, 16};
    static const u8 k_flt_vop1[] = {32, 33, 34, 35, 36};
    static const u8 k_flt_cmp[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x0b, 0x0d, 0x0e};
    // Float VOP3: min3/max3/med3.
    static const u16 k_flt_vop3[] = {0x151, 0x154, 0x157};
    // Conversions: integer to float (cvt_f32_i32/u32, ubyte0-3), float to integer (u32, i32, rpi, flr).
    static const u8 k_to_flt[] = {5, 6, 17, 18, 19, 20};
    static const u8 k_to_int[] = {7, 8, 12, 13};
    // SOP2: add/sub u/i, addc/subb, min/max, cselect, logic b32, shifts b32, bfm, mul, bfe u/i, lshlN_add,
    // packs, mul_hi u/i.
    static const u8 k_sop2[] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 14, 16, 18, 20, 22, 24, 26,
                                28, 30, 32, 34, 36, 38, 39, 40, 46, 47, 48, 49, 50, 51, 52, 53, 54};
    // SOP1: mov, cmov, not, brev, bcnt0/1, ff0/ff1, flbit b32/i32, sext i8/i16, bitset0/1, abs.
    static const u8 k_sop1[] = {3, 5, 7, 11, 13, 15, 17, 19, 21, 23, 25, 26, 27, 29, 52};
    // Every choice is made in its own statement, in order: the sequence of random numbers (and with it
    // each program) must not depend on the order a compiler evaluates arguments in.
    u32 literal = 0;
    bool lit = false;
    switch (graph_random(16)) {
    case 0:
    case 1:
    case 2: { // integer VOP2
        u32 op = k_int_vop2[graph_random(sizeof(k_int_vop2))];
        u32 dst = alu_int_dst();
        u32 src0 = alu_int_source(&literal, &lit);
        u32 src1 = alu_int_vgpr();
        alu_vop2(g, op, dst, src0, src1, literal, lit);
        break;
    }
    case 3: { // integer VOP1, or v_readfirstlane into an SGPR
        u32 op = k_int_vop1[graph_random(sizeof(k_int_vop1))];
        if (graph_random(6) == 0) {
            u32 dst = alu_sgpr_dst();
            alu_vop1(g, 2, dst, alu_int_vgpr(), 0, false);
        } else {
            u32 dst = alu_int_dst();
            u32 src = alu_int_source(&literal, &lit);
            alu_vop1(g, op, dst, src, literal, lit);
        }
        break;
    }
    case 4:
    case 5:
    case 6: { // integer VOP3: at most two scalar operands (the constant bus), one of them maybe a literal
        bool two = graph_random(4) == 0;
        u32 op = two ? k_int_vop3_two[graph_random(ARRAY_COUNT(k_int_vop3_two))]
                     : k_int_vop3[graph_random(ARRAY_COUNT(k_int_vop3))];
        u32 dst = alu_int_dst();
        u32 src[3] = {128, 128, 128}; // an unused third field holds inline 0
        u32 scalars = 0;
        for (u32 i = 0; i < (two ? 2u : 3u); i++) {
            src[i] = scalars < 2 ? alu_int_source(&literal, &lit) : alu_int_vgpr();
            scalars += src[i] < 128 || src[i] == ALU_SRC_LITERAL; // SGPRs and the literal
        }
        alu_vop3(g, op, dst, src[0], src[1], src[2], 0, 0, literal, lit);
        break;
    }
    case 7: { // integer compare into VCC, or (VOP3) into the SGPR mask
        u32 op = k_int_cmp[graph_random(sizeof(k_int_cmp))];
        if (graph_random(2)) {
            u32 src0 = alu_int_source(&literal, &lit);
            u32 src1 = alu_int_vgpr();
            alu_vopc(g, op, src0, src1, literal, lit);
        } else {
            u32 src0 = alu_int_source(nullptr, nullptr);
            u32 src1 = alu_int_source(nullptr, nullptr);
            alu_vop3(g, op, ALU_MASK, src0, src1, 128, 0, 0, 0, false);
        }
        break;
    }
    case 8: { // v_cndmask_b32 on the SGPR mask (VOP3), integers or floats
        bool flt = graph_random(3) == 0;
        u32 dst = flt ? alu_flt_dst() : alu_int_dst();
        u32 a = flt ? alu_flt_vgpr() : alu_int_vgpr();
        u32 b = flt ? alu_flt_vgpr() : alu_int_vgpr();
        alu_vop3(g, 0x101, dst, a, b, ALU_MASK, 0, 0, 0, false);
        break;
    }
    case 9:
    case 10: { // float VOP1, VOP2, VOP3 with abs and neg
        u32 pick = graph_random(4);
        u32 dst = alu_flt_dst();
        u32 src0 = alu_flt_source(&literal, &lit);
        u32 src1 = alu_flt_vgpr();
        u32 src2 = alu_flt_vgpr();
        u32 abs = graph_random(8);
        u32 neg = graph_random(8);
        if (pick == 0) {
            alu_vop1(g, k_flt_vop1[graph_random(sizeof(k_flt_vop1))], dst, src0, literal, lit);
        } else if (pick == 1) {
            u32 op = k_flt_vop3[graph_random(ARRAY_COUNT(k_flt_vop3))];
            alu_vop3(g, op, dst, src0, src1, src2, abs, neg, literal, lit);
            g.float_min_max = true;
        } else if (pick == 2) { // a VOP2 one as VOP3, with modifiers on its two sources
            u32 op = k_flt_vop2[graph_random(sizeof(k_flt_vop2))];
            alu_vop3(g, 0x100 + op, dst, src0, src1, 128, abs & 3, neg & 3, literal, lit);
            g.float_min_max = g.float_min_max || op == 15 || op == 16;
        } else {
            u32 op = k_flt_vop2[graph_random(sizeof(k_flt_vop2))];
            alu_vop2(g, op, dst, src0, src1, literal, lit);
            g.float_min_max = g.float_min_max || op == 15 || op == 16;
        }
        break;
    }
    case 11: { // float compare into VCC, or (VOP3, with modifiers) into the mask
        u32 op = k_flt_cmp[graph_random(sizeof(k_flt_cmp))];
        if (graph_random(2)) {
            u32 src0 = alu_flt_source(&literal, &lit);
            u32 src1 = alu_flt_vgpr();
            alu_vopc(g, op, src0, src1, literal, lit);
        } else {
            u32 src0 = alu_flt_source(nullptr, nullptr);
            u32 src1 = alu_flt_vgpr();
            u32 abs = graph_random(4);
            u32 neg = graph_random(4);
            alu_vop3(g, op, ALU_MASK, src0, src1, 128, abs, neg, 0, false);
        }
        break;
    }
    case 12: // conversions
        if (graph_random(2)) {
            u32 op = k_to_flt[graph_random(sizeof(k_to_flt))];
            u32 dst = alu_flt_dst();
            u32 src = alu_int_source(&literal, &lit);
            alu_vop1(g, op, dst, src, literal, lit);
        } else {
            u32 op = k_to_int[graph_random(sizeof(k_to_int))];
            u32 dst = alu_int_dst();
            u32 src = alu_flt_source(&literal, &lit);
            alu_vop1(g, op, dst, src, literal, lit);
        }
        break;
    case 13:
    case 14: { // SOP2
        u32 op = k_sop2[graph_random(sizeof(k_sop2))];
        u32 dst = alu_sgpr_dst();
        u32 a = graph_random(3) ? alu_sgpr() : alu_scalar_source(&literal, &lit);
        u32 b = graph_random(3) ? alu_sgpr() : alu_int_inline();
        alu_sop2(g, op, dst, a, b, literal, lit);
        break;
    }
    default: { // SOP1, SOPC, v_readlane
        u32 pick = graph_random(3);
        if (pick == 0) {
            u32 op = k_sop1[graph_random(sizeof(k_sop1))];
            u32 dst = alu_sgpr_dst();
            u32 a = graph_random(3) ? alu_sgpr() : alu_scalar_source(&literal, &lit);
            alu_sop1(g, op, dst, a, literal, lit);
        } else if (pick == 1) {
            u32 op = graph_random(14);
            u32 a = graph_random(3) ? alu_sgpr() : alu_scalar_source(&literal, &lit);
            u32 b = alu_sgpr();
            alu_sopc(g, op, a, b, literal, lit);
        } else {
            u32 dst = alu_sgpr_dst();
            u32 src = alu_int_vgpr();
            u32 lane = graph_random(g.lanes);
            alu_vop3(g, 0x360, dst, src, 128 + lane, 128, 0, 0, 0, false);
        }
        break;
    }
    }
}

static void alu_stores(AluProgram& g);

static void make_alu(AluProgram& g, bool wave64) {
    g.wave64 = wave64;
    g.lanes = wave64 ? 64 : 32;
    g.n = 0;
    g.float_min_max = false;
    alu_put(g, 0xbe8203c1); // s_mov_b32 s2, -1
    alu_put(g, 0xbe830380); // s_mov_b32 s3, 0
    alu_put(g, 0xd7650001); // v_mbcnt_lo_u32_b32 v1, -1, 0
    alu_put(g, 0x020100c1);
    if (wave64) {
        alu_put(g, 0xd7660001); // v_mbcnt_hi_u32_b32 v1, -1, v1
        alu_put(g, 0x020202c1);
    }
    alu_put(g, 0x34040282); // v_lshlrev_b32 v2, 2, v1
    // Integers: k + lane * m, or a constant (uniform: both paths fold what reads only those).
    for (u32 r = 0; r < ALU_INT_COUNT; r++) {
        u32 dst = ALU_INT_FIRST + r;
        if (graph_random(3) == 0) {
            alu_vop1(g, 1, dst, ALU_SRC_LITERAL, alu_random_dword(), true);
        } else {
            u32 m = alu_random_dword() | 1;
            u32 k = alu_random_dword();
            alu_vop3(g, 0x169, dst, ALU_SRC_VGPR + 1, ALU_SRC_LITERAL, 128, 0, 0, m, true); // v_mul_lo_u32
            alu_vop2(g, 37, dst, ALU_SRC_LITERAL, ALU_SRC_VGPR + dst, k, true);             // v_add_nc_u32
        }
    }
    // Floats: (lane - 32) * small or a whole constant, converted.
    for (u32 r = 0; r < ALU_FLT_COUNT; r++) {
        u32 dst = ALU_FLT_FIRST + r;
        if (graph_random(3) == 0) {
            alu_vop1(g, 1, dst, ALU_SRC_LITERAL, alu_flt_literal(), true);
        } else {
            alu_vop2(g, 39, dst, 128 + 32, ALU_SRC_VGPR + 1, 0, false); // v_subrev_nc_u32 dst, 32, v1
            u32 scale = 128 + 1 + graph_random(40);
            alu_vop2(g, 9, dst, scale, ALU_SRC_VGPR + dst, 0, false); // v_mul_i32_i24
            alu_vop1(g, 5, dst, ALU_SRC_VGPR + dst, 0, false);        // v_cvt_f32_i32
        }
    }
    // Scalars: constants, or a lane of an integer register (uniform, not constant).
    for (u32 r = 0; r < ALU_SGPR_COUNT; r++) {
        u32 dst = ALU_SGPR_FIRST + r;
        if (graph_random(2)) {
            alu_sop1(g, 3, dst, ALU_SRC_LITERAL, alu_random_dword(), true);
        } else {
            u32 src = ALU_SRC_VGPR + ALU_INT_FIRST + graph_random(ALU_INT_COUNT);
            u32 lane = graph_random(g.lanes);
            alu_vop3(g, 0x360, dst, src, 128 + lane, 128, 0, 0, 0, false); // v_readlane_b32
        }
    }
    // SCC, VCC and the mask get values before anything reads them.
    u32 first[6];
    for (u32 i = 0; i < 6; i++)
        first[i] = i < 2 ? alu_sgpr() : alu_int_vgpr();
    alu_sopc(g, 10, first[0], first[1], 0, false);                        // s_cmp_lt_u32
    alu_vopc(g, 0xc1, first[2], first[3], 0, false);                      // v_cmp_lt_u32 vcc
    alu_vop3(g, 0xc4, ALU_MASK, first[4], first[5], 128, 0, 0, 0, false); // v_cmp_gt_u32 mask
    u32 steps = 20 + graph_random(ALU_MAX_STEPS - 20);
    g.steps = 0;
    for (u32 s = 0; s < steps && g.n + 64 < ALU_MAX_WORDS; s++) {
        g.step_at[g.steps++] = g.n;
        alu_step(g);
    }
    g.step_at[g.steps] = g.n;
    alu_stores(g);
}

// The end of every ALU program: all registers stored. Region 14: the scalars in lanes 0-9, SCC in 10,
// VCC in 11-12 and the mask in 13-14 (the high halves in wave64 only), 0 elsewhere. Region 15: VCC per
// lane.
static void alu_stores(AluProgram& g) {
    alu_vop1(g, 1, 24, 128, 0, false); // v_mov_b32 v24, 0
    for (u32 r = 0; r < ALU_SGPR_COUNT; r++)
        alu_vop3(g, 0x361, 24, ALU_SGPR_FIRST + r, 128 + r, 128, 0, 0, 0, false); // v_writelane_b32
    alu_sop2(g, 10, 32, 129, 128, 0, false);                                      // s_cselect_b32 s32, 1, 0
    alu_vop3(g, 0x361, 24, 32, 128 + 10, 128, 0, 0, 0, false);
    alu_vop3(g, 0x361, 24, ALU_SRC_VCC_LO, 128 + 11, 128, 0, 0, 0, false);
    alu_vop3(g, 0x361, 24, ALU_MASK, 128 + 13, 128, 0, 0, 0, false);
    if (g.wave64) {
        alu_vop3(g, 0x361, 24, ALU_SRC_VCC_HI, 128 + 12, 128, 0, 0, 0, false);
        alu_vop3(g, 0x361, 24, ALU_MASK + 1, 128 + 14, 128, 0, 0, 0, false);
    }
    alu_vop1(g, 1, 26, 129, 0, false);                    // v_mov_b32 v26, 1
    alu_vop2(g, 1, 25, 128, ALU_SRC_VGPR + 26, 0, false); // v_cndmask_b32 v25, 0, v26, vcc
    for (u32 r = 0; r < 16; r++) {
        u32 v = r < 14 ? ALU_INT_FIRST + r : 24 + (r - 14); // v4-v17, then v24, v25
        alu_put(g, 0xE0701000u | r * 256); // buffer_store_dword v, v2, s[0:3], 0 offen offset:256r
        alu_put(g, 0x80000002u | v << 8);
    }
    alu_put(g, 0xbf810000); // s_endpgm
}

// Where the two paths part on a failing ALU program: runs it cut after each random instruction (with the
// stores) until the outputs differ, and prints that instruction and the first dword that differs.
static void alu_bisect(GpuBench& b, const AluProgram& g, const ShaderInfo& info) {
    static AluProgram cut;
    static u32 out[2][OUTPUT_BYTES / 4];
    for (u32 k = 1; k <= g.steps; k++) {
        cut = g;
        cut.n = g.step_at[k];
        alu_stores(cut);
        bool dispatched = false;
        if (!run_hlsl(b, "ALU bisection", cut.code, cut.n * 4, info, nullptr, true, out[0], &dispatched) ||
            run_dxil(b, "ALU bisection", cut.code, cut.n * 4, info, false, true, out[1]) <= 0)
            return;
        u32 n = 0;
        while (n < OUTPUT_BYTES / 4 && out[0][n] == out[1][n])
            n++;
        if (n == OUTPUT_BYTES / 4)
            continue;
        for (u32 at = g.step_at[k - 1]; at < g.step_at[k];) {
            RdnaInst in;
            char text[160];
            if (!rdna_decode(g.code, g.n, at * 4, &in))
                break;
            rdna_disassemble(in, text, sizeof(text));
            printf("  the paths part at 0x%x: %s (region %u lane %u: HLSL 0x%x, DXIL 0x%x)\n", at * 4, text,
                   n / 64, n % 64, out[0][n], out[1][n]);
            at += in.dwords;
        }
        return;
    }
}

static ShaderInfo compute_info(u16 threads, u32 lds_bytes) {
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_COMPUTE;
    info.user_sgprs = 2;
    info.parameter_count = 1;
    info.parameters[0].kind = USER_DATA_ROOT_UAV;
    info.parameters[0].sgpr = 0;
    info.parameters[0].dwords = 2;
    info.parameters[0].root_register = 0;
    info.resource_heap_sgpr = NO_HEAP_SGPR;
    info.sampler_heap_sgpr = NO_HEAP_SGPR;
    info.threads[0] = threads;
    info.threads[1] = 1;
    info.threads[2] = 1;
    info.thread_id_count = 1;
    info.lds_bytes = lds_bytes;
    info.wave_size = 64;
    return info;
}

// Exercise marking by translated heap stores. Only the last store can dirty the second 4 KiB
// part: a correct spill bitmap alone cannot make that part flush.
static bool test_eager_store_gpu(GpuBench& b, bool mapped) {
    constexpr u32 view_slot = SCALAR_SLOT + 3;
    constexpr u32 eager_slot = SHADER_EAGER_SLOTS - 2;
    constexpr u64 page = ((u64)SHADER_DIRECTORY_GRANULES << SHADER_DIRECTORY_GRANULE_SHIFT) -
                         (1u << SHADER_DIRECTORY_PAGE_SHIFT);
    constexpr u32 base = 0xef00;
    static constexpr u32 offsets[] = {0x20, 0x40, 0x7c, 0xfc};
    static const u32 code[] = {
        0xbe830380,                                 // s_mov_b32 s3, 0
        0xf4080301, 0xfa000000u | (view_slot * 32u), // s_load_dwordx4 s[12:15], s[2:3], slot
        0x34040082,                                 // v_lshlrev_b32 v2, 2, v0 (thread ID)
        0x7e080281, 0x7e0a0282, 0x7e0c0283, 0x7e0e0284, // v[4:7] = {1, 2, 3, 4}
        0xbf8cc07f,                                 // s_waitcnt lgkmcnt(0)
        0xbefe0381,                                 // s_mov_b32 exec_lo, 1
        0xe0781000u | offsets[0], 0x80030402,       // buffer_store_dwordx4 v[4:7], v2, s[12:15], 0 offen
        0xe0782000u | offsets[1], 0x80030402,       // idxen: reuse the bounds header for the eager address
        0xe0781000u | offsets[2], 0x80030402,       // spills to the next bitmap word in the same part
        0xe0781000u | offsets[3], 0x80030402,       // spills into the next part
        0xbf810000,                                 // s_endpgm
    };

    D3D12_CPU_DESCRIPTOR_HANDLE at = b.heap->GetCPUDescriptorHandleForHeapStart();
    u32 stride = b.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    at.ptr += (u64)view_slot * stride;
    D3D12_UNORDERED_ACCESS_VIEW_DESC view = {};
    view.Format = DXGI_FORMAT_R32_TYPELESS;
    view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    view.Buffer.NumElements = OUTPUT_BYTES / 4;
    view.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    b.device->CreateUnorderedAccessView(b.output, nullptr, &view, at);
    u32* p = nullptr;
    D3D12_RANGE none = {0, 0};
    if (FAILED(b.shadow->Map(0, &none, (void**)&p)))
        return false;
    u32* record = p + view_slot * (SHADER_SHADOW_RECORD_BYTES / 4);
    memset(record, 0, SHADER_SHADOW_RECORD_BYTES);
    shadow_buffer_descriptor(page + base, 0, OUTPUT_BYTES, record + SHADER_SHADOW_DATA_OFFSET / 4);
    record[SHADER_SHADOW_KIND_OFFSET / 4] = SHADOW_VIEW_UAV;
    b.shadow->Unmap(0, nullptr);

    // Seed the last entry of the last table block; block 0 and the out-of-range granule stay zero.
    ID3D12Resource* seed = make_buffer(b.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                      D3D12_RESOURCE_STATE_GENERIC_READ, SHADER_MISS_BUFFER_BYTES);
    if (!seed || FAILED(seed->Map(0, &none, (void**)&p))) {
        release(seed);
        return false;
    }
    memset(p, 0, SHADER_MISS_BUFFER_BYTES);
    if (mapped)
        p[SHADER_EAGER_GRANULES_OFFSET / 4 + (page >> SHADER_DIRECTORY_GRANULE_SHIFT)] = SHADER_EAGER_BLOCKS - 1;
    p[SHADER_EAGER_SUMMARY_OFFSET / 4 - 1] = eager_slot + 1;
    seed->Unmap(0, nullptr);
    b.allocator->Reset();
    b.list->Reset(b.allocator, nullptr);
    b.list->CopyResource(b.misses, seed);
    bool seeded = bench_finish(b);
    release(seed);
    if (!seeded)
        return false;

    ShaderInfo info = compute_info(32, 0);
    info.wave_size = 32;
    info.user_sgprs = 3;
    info.resource_heap_sgpr = 2;
    u32 out[OUTPUT_BYTES / 4];
    if (run_dxil(b, "eager store", code, sizeof(code), info, false, false, out) != 1)
        return false;
    auto expected = [](const void*, u32 n) -> u32 {
        for (u32 offset : offsets)
            if (n >= offset / 4 && n < offset / 4 + 4)
                return n - offset / 4 + 1;
        return UNWRITTEN;
    };
    bool ok = check_output("eager store", "DXIL", out, expected, nullptr, true);

    constexpr u32 summary = SHADER_EAGER_SUMMARY_OFFSET + eager_slot * 4;
    constexpr u32 bits = SHADER_EAGER_BITS_OFFSET + eager_slot * SHADER_EAGER_SLOT_BITS_BYTES;
    constexpr u32 summary_bytes = 3 * sizeof(u32);
    constexpr u32 bits_bytes = SHADER_EAGER_SLOT_BITS_BYTES + 2 * sizeof(u32);
    static_assert(summary_bytes + bits_bytes <= OUTPUT_BYTES);
    b.allocator->Reset();
    b.list->Reset(b.allocator, nullptr);
    b.list->CopyBufferRegion(b.readback, 0, b.misses, summary - 4, summary_bytes);
    b.list->CopyBufferRegion(b.readback, summary_bytes, b.misses, bits - 4, bits_bytes);
    D3D12_RANGE range = {0, summary_bytes + bits_bytes};
    if (!bench_finish(b) || FAILED(b.readback->Map(0, &range, (void**)&p)))
        return false;

    const u32 expected_summary = mapped ? (1u << 14) | (1u << 15) : 0;
    if (p[0] || p[1] != expected_summary || p[2]) {
        printf("FAIL shader lanes: eager summaries {0x%x, 0x%x, 0x%x}, expected {0, 0x%x, 0}\n",
               p[0], p[1], p[2], expected_summary);
        ok = false;
    }
    u32 bitmap[bits_bytes / 4] = {}; // previous slot's last word and next slot's first included
    for (u32 offset : offsets) {
        if (!mapped)
            break;
        for (u32 i = 0; i < 4; ++i) {
            u32 dword = (base + offset) / 4 + i;
            bitmap[1 + dword / 32] |= 1u << (dword % 32);
        }
    }
    for (u32 i = 0; i < ARRAY_COUNT(bitmap); ++i) {
        u32 got = p[summary_bytes / 4 + i];
        if (got != bitmap[i]) {
            printf("FAIL shader lanes: eager bitmap readback word %u: 0x%x, expected 0x%x\n", i, got, bitmap[i]);
            ok = false;
            break;
        }
    }
    b.readback->Unmap(0, &none);
    return ok;
}

// Audit regression: deferred directory-miss tracking must not let an OOB (>= 1 TiB) miss starve
// subsequent valid in-bounds misses, and must record both pages of a straddling access via CAS.
static constexpr u32 dir_miss_slot_of(u32 page) {
    return (u32)((page * SHADER_DIRECTORY_MISS_HASH) >> (32 - SHADER_DIRECTORY_MISS_SLOT_BITS));
}

static bool test_deferred_directory_miss_gpu(GpuBench& b) {
    constexpr u32 page_a = 0x10123u;
    constexpr u32 page_b = 0x10124u;
    constexpr u32 page_oob = 0xFFFFFFFFu;
    static_assert(dir_miss_slot_of(page_a) != dir_miss_slot_of(page_b) &&
                      dir_miss_slot_of(page_a) != dir_miss_slot_of(page_oob) &&
                      dir_miss_slot_of(page_b) != dir_miss_slot_of(page_oob),
                  "test pages must map to distinct miss-record slots");
    static const u32 code[] = {
        0xbefe0381,                              // s_mov_b32 exec_lo, 1
        0x7e080280,                              // v_mov_b32 v4, 0
        0x7e0a02ff, 0x00000200,                  // v_mov_b32 v5, 0x200 (2 TiB, OOB)
        0xdc308000, 0x067d0004,                  // global_load_dword v6, v[4:5], off
        0x7e1002ff, ((page_a & 0xFFFFu) << 16) | 0xFFFCu, // v_mov_b32 v8, straddling page_a..page_b
        0x7e120281,                              // v_mov_b32 v9, 1 (0x1_0123_FFFC)
        0xdc348000, 0x0a7d0008,                  // global_load_dwordx2 v[10:11], v[8:9], off
        0xbf8c3f70,                              // s_waitcnt vmcnt(0)
        0xbf810000,                              // s_endpgm
    };
    D3D12_RANGE none = {0, 0};
    u32* p = nullptr;
    ID3D12Resource* seed = make_buffer(b.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                       D3D12_RESOURCE_STATE_GENERIC_READ, SHADER_MISS_BUFFER_BYTES);
    if (!seed || FAILED(seed->Map(0, &none, (void**)&p))) {
        release(seed);
        return false;
    }
    memset(p, 0, SHADER_MISS_BUFFER_BYTES);
    seed->Unmap(0, nullptr);
    b.allocator->Reset();
    b.list->Reset(b.allocator, nullptr);
    b.list->CopyResource(b.misses, seed);
    bool seeded = bench_finish(b);
    release(seed);
    if (!seeded)
        return false;

    ShaderInfo info = compute_info(32, 0);
    info.wave_size = 32;
    u32 out[OUTPUT_BYTES / 4];
    if (run_dxil(b, "deferred dir miss", code, sizeof(code), info, false, false, out) != 1)
        return false;

    constexpr u32 miss_bytes = SHADER_DIRECTORY_MISS_SLOTS * sizeof(u32);
    static_assert(miss_bytes <= OUTPUT_BYTES);
    b.allocator->Reset();
    b.list->Reset(b.allocator, nullptr);
    b.list->CopyBufferRegion(b.readback, 0, b.misses, 0, miss_bytes);
    D3D12_RANGE range = {0, miss_bytes};
    if (!bench_finish(b) || FAILED(b.readback->Map(0, &range, (void**)&p)))
        return false;
    u32 got_a = p[dir_miss_slot_of(page_a)];
    u32 got_b = p[dir_miss_slot_of(page_b)];
    u32 got_oob = p[dir_miss_slot_of(page_oob)];
    b.readback->Unmap(0, nullptr);
    bool ok = (got_a == page_a && got_b == page_b && got_oob == page_oob);
    if (!ok)
        printf("FAIL shader lanes: deferred dir miss got a=0x%x (exp 0x%x) b=0x%x (exp 0x%x) "
               "oob=0x%x (exp 0x%x)\n",
               got_a, page_a, got_b, page_b, got_oob, page_oob);
    return ok;
}

// Each four-lane group converts the same value into all four bytes of a distinct packed source.
static const struct {
    u32 bits;
    u8 rounded[4]; // nearest even, +inf, -inf, zero (input denormals kept)
} k_cvt_pk_u8_cases[] = {
    {0x3f000000, {0, 1, 0, 0}},             // 0.5
    {0x3fc00000, {2, 2, 1, 1}},             // 1.5
    {0x40200000, {2, 3, 2, 2}},             // 2.5
    {0x40700000, {4, 4, 3, 3}},             // 3.75
    {0x437e8000, {254, 255, 254, 254}},     // 254.5
    {0x43800000, {255, 255, 255, 255}},     // 256
    {0x501502f9, {255, 255, 255, 255}},     // 1e10
    {0xc2100000, {0, 0, 0, 0}},             // -36
    {0x7f800000, {255, 255, 255, 255}},     // +inf
    {0xff800000, {0, 0, 0, 0}},             // -inf
    {0x7fc00000, {0, 0, 0, 0}},             // quiet NaN
    {0x7f800001, {0, 0, 0, 0}},             // signaling NaN
    {0x00000001, {0, 1, 0, 0}},             // smallest positive subnormal
    {0x007fffff, {0, 1, 0, 0}},             // largest positive subnormal
    {0x80000001, {0, 0, 0, 0}},             // negative subnormal
    {0x00800000, {0, 1, 0, 0}},             // smallest positive normal
};
static const u32 k_cvt_pk_u8_rounds[] = {0, 1, 2, 3, 1, 1, 1};
static const u32 k_cvt_pk_u8_base = 0xaabbccdd;

static u32 cvt_pk_u8_at(const void*, u32 n) {
    u32 region = n / 64, lane = n % 64;
    if (region >= ARRAY_COUNT(k_cvt_pk_u8_rounds))
        return UNWRITTEN;
    const auto& input = k_cvt_pk_u8_cases[lane / 4];
    u32 value = input.rounded[k_cvt_pk_u8_rounds[region]];
    if ((region == 4 || region == 6) && input.bits < 0x00800000u)
        value = 0; // FP32 input flush, irrespective of the output denormal bit
    u32 shift = (lane & 3u) * 8u;
    return (k_cvt_pk_u8_base & ~(0xffu << shift)) | (value << shift);
}

static bool test_cvt_pk_u8_gpu(GpuBench& b) {
    u32 code[4 * ARRAY_COUNT(k_cvt_pk_u8_cases) + 64] = {
        0x80048102,             // s4 = group_id.x + 1 (runtime round-up mode below)
        0xbe8203c1, 0xbe830380, // s2 = -1, s3 = 0
        0x2c020082,             // v1 = v0 >> 2 (case index)
        0x34040082,             // v2 = 4 * v0 (UAV byte offset)
        0x7e0802ff, k_cvt_pk_u8_base, // v4 = packed source, distinct from v5
        0x7e0602ff, k_cvt_pk_u8_cases[0].bits,
    };
    u32 n = 9;
    for (u32 i = 1; i < ARRAY_COUNT(k_cvt_pk_u8_cases); ++i) {
        code[n++] = 0x7d8a0280u | i; // v_cmp_ne_u32 vcc, i, v1
        code[n++] = 0x020606ff;      // v_cndmask_b32 v3, literal, v3, vcc
        code[n++] = k_cvt_pk_u8_cases[i].bits;
    }
    for (u32 region = 0; region < ARRAY_COUNT(k_cvt_pk_u8_rounds); ++region) {
        if (region == 4)
            code[n++] = 0xbfa5000e; // FP32 mode 2: flush input, keep output
        else if (region == 5) {
            code[n++] = 0xbfa5000f; // FP32 mode 3: keep both
            code[n++] = 0xbfa40000; // nearest even before the dynamic write
            code[n++] = 0xb9840801; // s_setreg_b32 hwreg(MODE, 0, 2), s4
        } else if (region == 6)
            code[n++] = 0xbfa5000c; // FP32 mode 0: flush both
        if (region != 0 && region <= 4)
            code[n++] = 0xbfa40000u | k_cvt_pk_u8_rounds[region];
        code[n++] = 0xd55e0005; // v_cvt_pk_u8_f32 v5, v3, v0, v4
        code[n++] = 0x04120103;
        code[n++] = 0xe0701000u | region << 8; // buffer_store_dword v5, v2, s[0:3], 0 offen
        code[n++] = 0x80000502;
    }
    code[n++] = 0xbf810000;
    ShaderInfo info = compute_info(64, 0);
    info.group_id_mask = 1;
    info.has_initial_float_mode = true;
    info.initial_float_mode = 0xd0; // FP32 mode 1: keep input, flush output; nearest even
    return run_program(b, "v_cvt_pk_u8_f32", code, n * sizeof(u32), info, cvt_pk_u8_at, nullptr);
}

// What a random graph stores: its path hash in region 0, the sequence in region 1 (every lane).
struct GraphResult {
    u32 hash, sequence;
};

static u32 graph_at(const void* context, u32 n) {
    const GraphResult& g = *(const GraphResult*)context;
    return n < 64 ? g.hash : n < 128 ? g.sequence : UNWRITTEN;
}

// What a masking program stores: v4-v13 of each lane of its wave, a region each.
static u32 masking_at(const void* context, u32 n) {
    const MaskingProgram& m = *(const MaskingProgram*)context;
    u32 r = n / 64, l = n % 64;
    return r < MASKING_REGIONS && l < m.lanes ? m.v[4 + r][l] : UNWRITTEN;
}

// Lanes 4..7 run on the typed views but are outside the view; inactive lanes keep their VGPRs.
struct AtomicResult {
    u32 active, updated;
};

static u32 heap_atomic_at(const void* context, u32 n) {
    const AtomicResult& r = *(const AtomicResult*)context;
    if (n < 32)
        return n < 4 ? UNWRITTEN : n < r.active ? 0u : 7u;
    if (n >= ATOMIC_VIEW_REGION * 64 && n < ATOMIC_VIEW_REGION * 64 + 4)
        return r.updated;
    return UNWRITTEN;
}

static bool test_scalar_views(GpuBench& b, ShaderInfo info) {
    info.wave_size = info.threads[0] = 32;
    u32 code[] = {
        0xbe830380, 0xf4080401, 0xfa000000, 0xbf8cc07f, // table descriptor into s[16:19]
        0x7e060280, 0xbefe0381, 0x7e060287, // v3 = 0; EXEC = 1; pending v3 = 7
        0xf4280508, 0xfa00000c, // cross a CBV row, s20..23
        0xd8500000, 0x04030201, // ds_nop
        0xf4280608, 0xfa0000fc, // cross the end, s24..27
        0xbf8cc07f, 0xbefe03c1, 0x7e020214, // restore EXEC; v1 = s20
        0x4a020215, 0x4a020218, 0x4a020219, // + s21 + s24 + s25
        0x34040082, 0xe0701000, 0x80000102, 0xe0701100, 0x80000302, 0xbf810000,
    };
    auto expected = [](const void* ctx, u32 n) -> u32 {
        if (n < 32)
            return *(const u32*)ctx;
        if (n >= 64 && n < 96)
            return n == 64 ? 7 : 0;
        if (n / 64 == BIAS_VIEW_REGION)
            return directory_memory((n % 64) * 4);
        return UNWRITTEN;
    };
    u32* p = nullptr;
    if (FAILED(b.upload->Map(0, nullptr, (void**)&p)))
        return false;
    for (u32 i = 0; i < 64; i++)
        p[BIAS_VIEW_REGION * 64 + i] = directory_memory(i * 4);
    b.upload->Unmap(0, nullptr);
    b.target.scalar_companions = true;
    bool ok = true;
    const char* names[] = {"scalar CBV", "biased scalar SRV", "scalar UAV fallback"};
    for (u32 i = 0; i < 3; i++) {
        info.parameters[1].ranges[0].kind = i == 0 ? RANGE_CBV : RANGE_SRV;
        code[2] = 0xfa000000 | ((SCALAR_SLOT + i) * 32);
        u32 sum = i == 1 ? directory_memory(20) + directory_memory(24)
                         : directory_memory(12) + directory_memory(16) + directory_memory(252);
        ok &= run_program(b, names[i], code, sizeof(code), info, expected, &sum);
    }
    // Shorten the run's reach to fit the shared window. Poison only the
    // primary: selecting it instead of the promoted arm must now fail.
    code[12] = 0xfa000070;
    if (!set_initial_pattern(b, BIAS_VIEW_REGION, true))
        return false;
    for (u32 i = 0; i < 2; i++) {
        code[2] = 0xfa000000 | ((SCALAR_SLOT + i) * 32);
        u32 out[OUTPUT_BYTES / 4];
        u32 bias = i ? 8 : 0;
        u32 sum = directory_memory(bias + 12) + directory_memory(bias + 16) +
                  directory_memory(bias + 112) + directory_memory(bias + 116);
        info.parameters[1].ranges[0].kind = i ? RANGE_SRV : RANGE_CBV;
        ID3D12PipelineState* replay = nullptr;
        if (run_dxil(b, names[i], code, sizeof(code), info, false, false, out, &replay) != 1)
            return false;
        ok &= out[0] == sum;
        // Repoint the same logical descriptor into the shared view. Then revoke
        // promotion, as when a mutable view replaces it. Do not re-record the list.
        u32 primary = 4 * (BIAS_PATTERN + bias / 4) + 3 + 4 + 28 + 29;
        for (u32 step = 0; step < 3; step++) {
            if (FAILED(b.shadow->Map(0, nullptr, (void**)&p))) {
                release(replay);
                return false;
            }
            u32* r = p + (SCALAR_SLOT + i) * SHADER_SHADOW_RECORD_BYTES / 4;
            r[SHADER_SHADOW_DATA_OFFSET / 4] = 0x20000000 + bias + (step == 0 ? 256 : 0);
            r[SHADER_SHADOW_KIND_OFFSET / 4] = SHADOW_VIEW_UAV | (bias << SHADER_SHADOW_BIAS_SHIFT);
            if (step != 1)
                r[SHADER_SHADOW_KIND_OFFSET / 4] |= (i ? 0 : SHADER_SCALAR_CBV) |
                    ((8u - i) << SHADER_SCALAR_REACH_SHIFT) | ((i + 1) << 16);
            b.shadow->Unmap(0, nullptr);
            u32 expected_sum = step == 1 ? primary : sum + (step == 0 ? 256 : 0);
            ok &= execute_recording(b, names[i], "replay", out) && out[0] == expected_sum;
        }
        release(replay);
        info.parameters[1].ranges[0].kind = i ? RANGE_CBV : RANGE_SRV;
        ok &= run_dxil(b, names[i], code, sizeof(code), info, false, false, out) == 1 && out[0] == primary;
    }
    b.target.scalar_companions = false;
    return set_initial_pattern(b, BIAS_VIEW_REGION, false) && ok;
}

static bool test_heap_atomics_gpu(GpuBench& b, ShaderInfo info) {
    info.wave_size = info.threads[0] = 32;
    u32 code[] = {
        0xbe830380,             // s_mov_b32 s3, 0 (high dword of the heap base)
        0xf4080401, 0xfa000000, // s_load_dwordx4 s[16:19], s[2:3], slot * 32
        0x34040082,             // v2 = 4 * v0 (readback offset)
        0x7e060287,             // v3 = 7
        0xbefe03ff, 0xff,       // s_mov_b32 exec_lo, 0xff
        0xbf8cc07f,             // wait for descriptor
        0xe0006000, 0x80040300, // buffer_atomic_* v3, v0, s[16:19], 0 idxen glc
        0xbf8c3f70,             // wait for return
        0xbefe03c1,             // restore EXEC
        0xe0701000, 0x80000302, // store v3 at v2 through root UAV
        0xbf810000,
    };
    const struct { const char* name; u32 view, op, active, updated; } cases[] = {
        {"heap atomic add R32_UINT", 0, 50, 8, UNWRITTEN + 7},
        {"heap atomic smin R32_UINT", 0, 53, 8, UNWRITTEN},
        {"heap atomic umin R32_SINT", 1, 54, 8, 7},
        {"heap atomic inc R32_SINT", 1, 60, 8, 0},
        {"heap atomic add raw", 2, 50, 4, UNWRITTEN + 7},
    };
    bool ok = true;
    for (const auto& c : cases) {
        code[2] = 0xfa000000 | (ATOMIC_VIEW_SLOT + c.view) * 32;
        code[6] = (1u << c.active) - 1;
        code[8] = 0xe0006000 | c.op << 18;
        AtomicResult r = {c.active, c.updated};
        ok &= run_program(b, c.name, code, sizeof(code), info, heap_atomic_at, &r);
    }
    return ok;
}

void test_shader_lanes() {
    rdna_init();
    GpuBench b;
    const char* why = nullptr;
    if (!bench_init(b, &why)) {
        printf("skipped shader lane tests: %s\n", why);
        bench_release(b);
        return;
    }
    memset(&g_tally, 0, sizeof(g_tally));
    g_ir = ir_create();
    g_lowering = dxil_lowering_create();
    DxcCreateInstanceProc create_validator = dxc_entry(L"dxil.dll");
    if (!create_validator || FAILED(create_validator(CLSID_DxcValidator, IID_PPV_ARGS(&g_validator)))) {
        printf("shader lanes: no dxil.dll, the DXIL path runs unvalidated\n");
        g_validator = nullptr;
    }

    struct Fixed {
        const char* name;
        const u32* code;
        u32 size;
        ShaderInfo info;
        Expected expected;
        const char* const* expect;
        bool hlsl_known_wrong;
    };
    // Program D: structured, with jumps out of several statements (go_; the dispatcher has none).
    static const char* const k_go[] = {"go_ = ", nullptr};
    static const char* const k_dispatched[] = {"blocks dispatched", nullptr};
    // Program G: which writes keep the lanes outside EXEC (a select) and which write every lane (both
    // halves are emitted alike; the first is checked). Native Wave64 GPUs emit single-lane names.
    static const char* const k_guards[] = {
        "v4_0 = select(EXEC0, 0x00000007u, v4_0);", // the else lanes read the old value
        "v5_0 = 0x00000003u;",                      // temporaries of the then side
        "!v5_0 = select(",
        "!if (EXEC0) v5_0",
        "!v6_0 = select(",
        "!if (EXEC0) v6_0",
        "v7_0 = select(EXEC0, 0x00000037u, v7_0);",   // v_readlane reads a lane outside EXEC
        "v9_0 = select(EXEC0, g_lds[",                // a load whose other lanes are read after the join
        "v12_0 = select(EXEC0, 0x00000002u, v12_0);", // whole-wave code reads the other lanes
        "v15_0 = select(EXEC0, ",                     // waterfall passes each write their lanes
        "!v16_0 = select(",                           // a temporary of the passes
        "!if (EXEC0) v16_0",
        nullptr,
    };
    static const char* const k_guards_w64[] = {
        "[WaveSize(64)]",
        "v4 = select(EXEC, 0x00000007u, v4);",
        "v5 = 0x00000003u;",
        "!v5 = select(",
        "!if (EXEC) v5",
        "!v6 = select(",
        "!if (EXEC) v6",
        "v7 = select(EXEC, 0x00000037u, v7);",
        "v9 = select(EXEC, g_lds[",
        "v12 = select(EXEC, 0x00000002u, v12);",
        "v15 = select(EXEC, ",
        "!v16 = select(",
        "!if (EXEC) v16",
        nullptr,
    };
    const char* const* guards = (b.target.wave_min <= 64 && b.target.wave_max >= 64) ? k_guards_w64 : k_guards;
    static const char* const k_atomics[] = {"InterlockedCompareExchange(", "InterlockedCompareStore(",
                                            nullptr};
    // The spill lanes keep variables of their own: v10 stays an ordinary register.
    static const char* const k_spill_lanes[] = {"spill0_5 = ", "spill0_40 = ", nullptr};
    ShaderInfo flow64 = compute_info(64, 0), flow32 = compute_info(32, 0);
    flow32.wave_size = 32;
    // Keep real backedges and guarded stores, but use the virtual CFG for
    // forward branches. The oracle checks skipped writes and reconvergence.
    ShaderInfo flat32 = flow32, flat64 = flow64;
    flat32.cs_flat = flat64.cs_flat = 1;
    // Only lane 3 is enabled. WQM must enable its diagonal (lane 0) as
    // well as lanes 1 and 2, and leave every other quad untouched.
    static const u32 diagonal[] = {
        0xbe8203c1, 0xbe830380, // s[2:3] = {-1, 0}
        0x34040082,             // v_lshlrev_b32 v2, 2, v0
        0xbefe0488,             // s_mov_b64 exec, 8
        0xbefe0a7e,             // s_wqm_b64 exec, exec
        0xe0701000, 0x80000002, // buffer_store_dword v0, v2, s[0:3], 0 offen
        0xbf810000,
    };
    auto quad_expected = [](const void*, u32 i) -> u32 { return i < 4 ? i : UNWRITTEN; };
    CHECK(run_program(b, "WQM diagonal", diagonal, sizeof(diagonal), flow64, quad_expected, nullptr));
    // Program O: the heap's base in s2.
    ShaderInfo traced = compute_info(64, 0);
    traced.user_sgprs = 3;
    traced.resource_heap_sgpr = 2;
    static const char* const k_empty_structure[] = {"bool tri_ = ", nullptr};
    // Program P: the straddling dwordx2 looks up the second page only where it straddles.
    static const char* const k_directory[] = {"e1_ = directory_entry(bl_, bh_);", nullptr};
    ShaderInfo swaps32 = compute_info(32, 0);
    swaps32.wave_size = 32;
    ShaderInfo movrel = compute_info(64, 0);
    movrel.vgpr_blocks = 2;
    movrel.group_id_mask = 1;
    ShaderInfo narrow = compute_info(64, 0);
    narrow.group_id_mask = 1;
    narrow.has_initial_float_mode = true;
    narrow.initial_float_mode = 0xE0;
    // Program U's descriptor dword is read from the shadow where the loop is entered, not where v3 is.
    static const char* const k_loop_descriptor[] = {"s13 = g_descriptor_info.Load(shadow_at(s13));", nullptr};
    const Fixed fixed[] = {
        {"program A", k_lanes_program, sizeof(k_lanes_program), compute_info(64, 1024), lanes_at, nullptr},
        {"program B", k_waves_program, sizeof(k_waves_program), compute_info(100, 0), waves_at, nullptr},
        {"program C", k_forms_program, sizeof(k_forms_program), compute_info(64, 0), forms_at, nullptr},
        {"program D (wave64)", k_flow_program, sizeof(k_flow_program), flow64, flow64_at, k_go},
        {"program D (wave32)", k_flow32_program, sizeof(k_flow32_program), flow32, flow32_at, k_go},
        {"flat flow (wave32)", k_flow32_program, sizeof(k_flow32_program), flat32, flow32_at, k_go},
        {"flat flow (wave64)", k_flow_program, sizeof(k_flow_program), flat64, flow64_at, k_go},
        {"program E", k_irreducible_program, sizeof(k_irreducible_program), compute_info(64, 0),
         irreducible_at, k_dispatched},
        {"program G", k_lane_writes_program, sizeof(k_lane_writes_program), compute_info(64, 64),
         lane_writes_at, guards},
        {"program I", k_alu16_lds_program, sizeof(k_alu16_lds_program), compute_info(64, 1024), alu16_lds_at,
         k_atomics},
        {"program J", k_spill_reuse_program, sizeof(k_spill_reuse_program), compute_info(64, 0),
         spill_reuse_at, k_spill_lanes},
        {"program L", k_round_program, sizeof(k_round_program), compute_info(64, 0), round_at, nullptr},
        {"v_mul_legacy_f32", k_mul_legacy_program, sizeof(k_mul_legacy_program), compute_info(64, 0),
         mul_legacy_at, nullptr},
        {"M0-relative VGPR moves", k_movrel_program, sizeof(k_movrel_program), movrel, movrel_at, nullptr},
        {"v_cvt_f32_f64", k_narrow_f64_program, sizeof(k_narrow_f64_program), narrow, narrow_f64_at, nullptr},
        {"v_cvt_norm_i16_f16 / u16", k_norm_f16_program, sizeof(k_norm_f16_program), compute_info(64, 0),
         norm_f16_at, nullptr},
        {"s_bitcmp0_b64 / s_bitcmp1_b64", k_bitcmp64_program, sizeof(k_bitcmp64_program),
         compute_info(64, 0), bitcmp64_at, nullptr},
        {"s_bfe_i64", k_bfe_i64_program, sizeof(k_bfe_i64_program), compute_info(64, 0), bfe_i64_at,
         nullptr},
        {"v_pack_b32_f16", k_pack_f16_program, sizeof(k_pack_f16_program), compute_info(64, 0), pack_f16_at,
         nullptr},
        {"ds_swizzle_b32", k_swizzle_program, sizeof(k_swizzle_program), compute_info(64, 0), swizzle_at,
         nullptr},
        {"ds_swizzle_b32 wave32", k_swizzle32_program, sizeof(k_swizzle32_program), flow32,
         swizzle32_at, nullptr},
        {"program M", k_wrap_program, sizeof(k_wrap_program), compute_info(64, 0), wrap_at, nullptr, true},
        {"program N", k_lds_signed_program, sizeof(k_lds_signed_program), compute_info(64, 1024),
         lds_signed_at, nullptr},
        {"program O", k_ray_tracing_program, sizeof(k_ray_tracing_program), traced, ray_tracing_at,
         k_empty_structure},
        {"program P", k_directory_program, sizeof(k_directory_program), compute_info(64, 0), directory_at,
         k_directory},
        {"program Q", k_code_data_program, sizeof(k_code_data_program), compute_info(64, 0), code_data_at,
         nullptr},
        {"program S", k_brev64_program, sizeof(k_brev64_program), compute_info(64, 0), brev64_at, nullptr},
        {"program T", k_mask_swaps_program, sizeof(k_mask_swaps_program), swaps32, mask_swaps_at, nullptr},
        {"program U", k_loop_descriptor_program, sizeof(k_loop_descriptor_program), traced,
         loop_descriptor_at, k_loop_descriptor},
    };
    for (u32 i = 0; i < ARRAY_COUNT(fixed); i++) {
        const Fixed& f = fixed[i];
        RunOptions options = {};
        options.hlsl_known_wrong = f.hlsl_known_wrong;
        if (!run_program(b, f.name, f.code, f.size, f.info, f.expected, nullptr, f.expect, options))
            g_failures++;
    }
    CHECK(test_cvt_pk_u8_gpu(b));
    if (!check_directory_misses(b))
        g_failures++;
    // Program V reads region 15 as it starts: a pattern there for it alone.
    ShaderInfo table = compute_info(64, 0);
    table.user_sgprs = 3;
    table.parameter_count = 2;
    table.parameters[1].kind = USER_DATA_RESOURCE_TABLE;
    table.parameters[1].sgpr = 2;
    table.parameters[1].dwords = 1;
    table.parameters[1].range_count = 1;
    table.parameters[1].ranges[0] = {RANGE_UAV, 0, ~0u};
    bool patterned = set_initial_pattern(b, BIAS_VIEW_REGION, true);
    if (!patterned || !run_program(b, "program V", k_raw_view_bias_program, sizeof(k_raw_view_bias_program),
                                   table, raw_view_bias_at, nullptr))
        g_failures++;
    if (!set_initial_pattern(b, BIAS_VIEW_REGION, false))
        g_failures++;
    if (!run_program(b, "program W", k_image_elements_program, sizeof(k_image_elements_program), traced,
                     image_elements_at, nullptr))
        g_failures++;
    CHECK(test_scalar_views(b, table));
    CHECK(test_heap_atomics_gpu(b, traced));
    CHECK(test_write_miss_gpu(b, traced));
    if (!run_program(b, "program X", k_divergent_lds_program, sizeof(k_divergent_lds_program),
                     compute_info(128, 256), divergent_lds_at, nullptr))
        g_failures++;
    if (!run_program(b, "program Y", k_capped_barrier_program, sizeof(k_capped_barrier_program),
                     compute_info(128, 0), capped_barrier_at, nullptr))
        g_failures++;

    // Programs F: the first GRAPH_PROGRAMS random graphs that end.
    static u32 code[16 + GRAPH_MAX_BLOCKS * GRAPH_BLOCK_WORDS + 8];
    u32 graphs = 0;
    while (graphs < GRAPH_PROGRAMS) {
        RandomGraph g;
        make_graph(g);
        GraphResult result;
        if (!walk_graph(g, &result.hash, &result.sequence))
            continue;
        char name[64];
        snprintf(name, sizeof(name), "random graph %u (%u blocks, seed 0x%x)", graphs, g.blocks, g.seed);
        graphs++;
        if (!run_program(b, name, code, assemble_graph(g, code), compute_info(64, 0), graph_at, &result))
            g_failures++;
    }
    // Programs H: random masking code of both wave sizes against the CPU.
    static MaskingProgram masking;
    for (u32 i = 0; i < 2 * MASKING_PROGRAMS; i++) {
        bool wave64 = i < MASKING_PROGRAMS;
        make_masking(masking, wave64);
        ShaderInfo info = compute_info(wave64 ? 64 : 32, 0);
        info.wave_size = wave64 ? 64 : 32;
        char name[64];
        snprintf(name, sizeof(name), "masking program %u (wave%u)", i, masking.lanes);
        if (!run_program(b, name, masking.code, masking.n * 4, info, masking_at, &masking))
            g_failures++;
    }

    // Programs K: random ALU code of both wave sizes, the two paths against each other.
    static AluProgram alu;
    u32 bisected = 0;
    for (u32 i = 0; i < 2 * ALU_PROGRAMS; i++) {
        bool wave64 = i < ALU_PROGRAMS;
        make_alu(alu, wave64);
        ShaderInfo info = compute_info(wave64 ? 64 : 32, 0);
        info.wave_size = wave64 ? 64 : 32;
        char name[64];
        snprintf(name, sizeof(name), "ALU program %u (wave%u)", i, alu.lanes);
        RunOptions options = {};
        options.precise = true;
        options.zero_sign_regions = alu.float_min_max ? 0xF << 10 : 0; // the float registers
        if (!run_program(b, name, alu.code, alu.n * 4, info, nullptr, nullptr, nullptr, options)) {
            g_failures++;
            if (bisected++ < DETAILED_REPORTS)
                alu_bisect(b, alu, info);
        }
    }

    // The eager fixture seeds the miss buffer and a private heap view. Run it last.
    CHECK(test_eager_store_gpu(b, false));
    CHECK(test_eager_store_gpu(b, true));
    CHECK(test_deferred_directory_miss_gpu(b));

    const DxilTally& t = g_tally;
    printf("shader lanes: %u programs run on the GPU (waves of %u-%u lanes); DXIL path: %u run, %u match, "
           "%u wrong, %u refused, %u failed\n",
           t.programs, b.target.wave_min, b.target.wave_max, t.ran, t.matched, t.differed, t.refused,
           t.failed);
    for (u32 i = 0; i < t.reason_count; i++)
        printf("shader lanes:   %4u x %s\n", t.reasons[i].count, t.reasons[i].text);
    release(g_validator);
    g_validator = nullptr;
    dxil_lowering_destroy(g_lowering);
    g_lowering = nullptr;
    ir_destroy(g_ir);
    g_ir = nullptr;
    bench_release(b);
}
