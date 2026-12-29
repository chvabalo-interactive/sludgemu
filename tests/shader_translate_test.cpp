// Shader translation: hand-assembled RDNA 2 programs through shader_translate(), checking what the
// static analysis makes of them (samplers built from constants, descriptors moved through register
// swaps) and that what it can't place fails instead of translating wrong.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/console_layout.h"
#include "hle/d3d12/descriptor_shadow.h"
#include "shader/rdna.h"
#include "shader/translate.h"
#include "test.h"

// --- a small assembler ---------------------------------------------------------------------------------

// Operand encodings of the scalar source fields.
enum : u32 {
    VCC = 106,
    VCC_HI = 107,
    NUL = 125,
    EXEC_LO = 126,
    ZERO = 128, // inline integers: 128 + n for 0..64
    MINUS_ONE = 193,
    LIT = 255, // a literal follows
    V0 = 256,  // VALU sources: VGPRs from 256
};

struct Asm {
    u32 w[256];
    u32 n;

    void put(u32 word) {
        if (n < 256)
            w[n++] = word;
    }
    void sop1(u32 op, u32 sdst, u32 s0, u32 literal = 0) {
        put(0xBE800000u | sdst << 16 | op << 8 | s0);
        if (s0 == LIT)
            put(literal);
    }
    void sop2(u32 op, u32 sdst, u32 s0, u32 s1, u32 literal = 0) {
        put(0x80000000u | op << 23 | sdst << 16 | s1 << 8 | s0);
        if (s0 == LIT || s1 == LIT)
            put(literal);
    }
    void sopk(u32 op, u32 sdst, u32 imm) { put(0xB0000000u | op << 23 | sdst << 16 | (imm & 0xFFFF)); }
    void sopp(u32 op, u32 imm) { put(0xBF800000u | op << 16 | (imm & 0xFFFF)); }
    void smem(u32 op, u32 sdata, u32 sbase, u32 offset) {
        put(0xF4000000u | op << 18 | sdata << 6 | sbase / 2);
        put(NUL << 25 | offset);
    }
    // Sampling and loads: 2D, `dmask` components.
    void mimg(u32 op, u32 vdata, u32 vaddr, u32 srsrc, u32 ssamp, u32 dmask) {
        put(0xF0000000u | (op & 0x7F) << 18 | dmask << 8 | 1u << 3 | (op >> 7));
        put((ssamp / 4) << 21 | (srsrc / 4) << 16 | vdata << 8 | vaddr);
    }
    // Any MIMG access of dimension `dim`, with the glc bit.
    void mimg_full(u32 op, u32 vdata, u32 vaddr, u32 srsrc, u32 ssamp, u32 dmask, u32 dim, bool glc) {
        put(0xF0000000u | (op & 0x7F) << 18 | (glc ? 1u : 0u) << 13 | dmask << 8 | dim << 3 | (op >> 7));
        put((ssamp / 4) << 21 | (srsrc / 4) << 16 | vdata << 8 | vaddr);
    }
    void vop3(u32 op, u32 vdst, u32 s0, u32 s1, u32 s2 = 0) {
        put(0xD4000000u | op << 16 | vdst);
        put(s2 << 18 | s1 << 9 | s0);
    }
    void vopc(u32 op, u32 s0, u32 vsrc1) { put(0x7C000000u | op << 17 | vsrc1 << 9 | s0); }
    void sopc(u32 op, u32 s0, u32 s1) { put(0xBF000000u | op << 16 | s1 << 8 | s0); }
    // Untyped buffer access with a byte offset in a VGPR.
    void mubuf_offen(u32 op, u32 vdata, u32 vaddr, u32 srsrc) {
        put(0xE0000000u | op << 18 | 1u << 12);
        put(ZERO << 24 | (srsrc / 4) << 16 | vdata << 8 | vaddr);
    }
    // An indexed buffer access (the index in `vaddr`), returning the old value for atomics.
    void mubuf_idxen(u32 op, u32 vdata, u32 vaddr, u32 srsrc) {
        put(0xE0000000u | op << 18 | 1u << 14 | 1u << 13);
        put(ZERO << 24 | (srsrc / 4) << 16 | vdata << 8 | vaddr);
    }
    // A global load from the 64-bit address in v[vaddr:vaddr+1].
    void global_load(u32 op, u32 vdst, u32 vaddr, u32 offset) {
        put(0xDC000000u | op << 18 | 2u << 14 | (offset & 0xFFF));
        put(vdst << 24 | NUL << 16 | vaddr);
    }
    void vop1(u32 op, u32 vdst, u32 s0) { put(0x7E000000u | vdst << 17 | op << 9 | s0); }
    void vop2(u32 op, u32 vdst, u32 s0, u32 vsrc1) { put(op << 25 | vdst << 17 | vsrc1 << 9 | s0); }
    void end() { sopp(1, 0); }
};

// Opcodes (rdna_ops.inc).
enum : u32 {
    SOP2_ADD_U32 = 0,
    SOP2_AND_B32 = 14,
    SOP2_LSHL_B32 = 30,
    SOP2_OR_B32 = 16,
    SOP2_XOR_B32 = 18,
    SOP2_XOR_B64 = 19,
    SOP2_BFM_B32 = 36,
    SOP2_BFM_B64 = 37,
    SOP2_BFE_U32 = 39,
    SOP1_MOV_B32 = 3,
    SOP1_MOV_B64 = 4,
    SOP1_CMOV_B64 = 6,
    SOP1_MOVRELD_B32 = 48,
    SOPK_MOVK_I32 = 0,
    SOPK_CMPK_LG_U32 = 10,
    SOPK_ADDK_I32 = 15,
    SMEM_LOAD_DWORD = 0,
    SMEM_LOAD_DWORDX4 = 2,
    SMEM_LOAD_DWORDX8 = 3,
    SMEM_LOAD_DWORDX16 = 4,
    SMEM_BUFFER_LOAD_DWORD = 8,
    SMEM_DCACHE_INV = 32,
    MIMG_SAMPLE_LZ = 39,
    MIMG_SAMPLE_C_LZ = 47,
    VOPC_CMP_EQ_U32 = 0xC2,
    SOPC_CMP_EQ_U32 = 6,
    SOPP_NOP = 0,
    SOPP_BRANCH = 2,
    SOPP_CBRANCH_SCC0 = 4,
    SOPP_CBRANCH_SCC1 = 5,
    SOPP_CBRANCH_EXECNZ = 9,
    SOP2_SUB_U32 = 1,
    SOP2_ADDC_U32 = 4,
    SOP2_SUBB_U32 = 5,
    SOP2_CSELECT_B32 = 10,
    SOP2_CSELECT_B64 = 11,
    MIMG_LOAD = 0,
    MIMG_LOAD_PCK = 2,
    SOP1_GETPC_B64 = 31,
    SOP1_SETPC_B64 = 32,
    SMEM_LOAD_DWORDX2 = 1,
    MIMG_ATOMIC_CMPSWAP = 16,
    MIMG_ATOMIC_ADD = 17,
    MIMG_ATOMIC_SUB = 18,
    MIMG_ATOMIC_SMIN = 20,
    MIMG_ATOMIC_UMAX = 23,
    MIMG_ATOMIC_INC = 27,
    MIMG_GATHER4_L = 68,
    MIMG_GATHER4_B = 69,
    MIMG_GATHER4_LZ = 71,
    MIMG_GATHER4_C_L = 76,
    MIMG_GATHER4_L_O = 84,
    MUBUF_LOAD_FORMAT_X = 0,
    MUBUF_LOAD_DWORD = 12,
    MUBUF_STORE_DWORD = 28,
    MUBUF_ATOMIC_ADD = 50,
    MIMG_STORE = 8,
    GLOBAL_LOAD_DWORD = 12,
    GLOBAL_LOAD_DWORDX2 = 13,
    VOP1_MOV_B32 = 1,
    VOP2_LSHLREV_B32 = 26,
    VOP2_ADD_NC_U32 = 37,
    VOP3_READLANE = 0x360,
    VOP3_CMP_GT_U32 = 0xC4,
    VOP3_WRITELANE = 0x361,
};

// A compute program with a resource table in s0 (all SRVs) and a sampler table in s1. Launched as wave32
// (these programs don't tell): one console lane per desktop thread, one variable per register. Wave64
// lane mapping has tests of its own (test_wave64_emission, shader_lanes_test.cpp).
static ShaderInfo compute_info() {
    ShaderInfo info = {};
    info.stage = SHADER_COMPUTE;
    info.user_sgprs = 2;
    info.parameter_count = 2;
    info.parameters[0].kind = USER_DATA_RESOURCE_TABLE;
    info.parameters[0].sgpr = 0;
    info.parameters[0].dwords = 1;
    info.parameters[0].range_count = 1;
    static constexpr TableRange ranges[] = {{RANGE_SRV, 0, ~0u}};
    info.ranges = ranges;
    info.range_count = 1;
    info.parameters[1].kind = USER_DATA_SAMPLER_TABLE;
    info.parameters[1].sgpr = 1;
    info.parameters[1].dwords = 1;
    info.resource_heap_sgpr = NO_HEAP_SGPR;
    info.sampler_heap_sgpr = NO_HEAP_SGPR;
    info.threads[0] = 64;
    info.threads[1] = 1;
    info.threads[2] = 1;
    info.thread_id_count = 1;
    info.wave_size = 32;
    return info;
}

// Loads the texture descriptor from slot 0 of the resource table into s[8:15], and with `sampler` the
// sampler descriptor from slot 0 of the sampler table into s[16:19].
static void load_descriptors(Asm& a, bool sampler) {
    a.sop1(SOP1_MOV_B32, 2, 0);
    a.sop1(SOP1_MOV_B32, 3, ZERO);
    a.smem(SMEM_LOAD_DWORDX8, 8, 2, 0);
    if (sampler) {
        a.sop1(SOP1_MOV_B32, 4, 1);
        a.sop1(SOP1_MOV_B32, 5, ZERO);
        a.smem(SMEM_LOAD_DWORDX4, 16, 4, 0);
    }
}

// A constant sampler descriptor in s[104:107] the way compilers build it, the upper half in VCC:
// clamp, bilinear, point mips, LOD 0..12.
static void constant_sampler_in_vcc(Asm& a) {
    a.sopk(SOPK_MOVK_I32, 104, 0x92);
    a.sop2(SOP2_BFM_B32, 105, ZERO + 2, ZERO + 22);
    a.sop1(SOP1_MOV_B64, VCC, LIT, 0x14500000);
}

static void sample(Asm& a, u32 ssamp) {
    a.mimg(MIMG_SAMPLE_LZ, 0, 0, 8, ssamp, 0xF);
}

static TranslatedShader g_out;
// A desktop device running waves of 32 lanes, which compute translation needs.
static const ShaderTarget k_target = {32, 32};

// With SLUDGE_TEST_HLSL=<dir>, each translation's HLSL is also written there (<n>_cs.hlsl), to check
// that the desktop compiler takes it.
static bool translate(const Asm& a, const ShaderInfo& info, const ShaderTarget& target = k_target) {
    static u32 count = 0;
    bool ok = shader_translate(a.w, a.n * 4, info, target, &g_out);
    const char* dir = getenv("SLUDGE_TEST_HLSL");
    if (ok && dir) {
        char path[300];
        snprintf(path, sizeof(path), "%s\\test%03u_%s.hlsl", dir, count++,
                 info.stage == SHADER_PIXEL    ? "ps"
                 : info.stage == SHADER_VERTEX ? "vs"
                 : info.stage == SHADER_MESH   ? "ms"
                                               : "cs");
        FILE* f = fopen(path, "w");
        if (f) {
            fputs(g_out.hlsl.data, f);
            fclose(f);
        }
    }
    return ok;
}

static bool error_has(const char* text) {
    bool found = strstr(g_out.error, text) != nullptr;
    if (!found)
        printf("  the error was: %s\n", g_out.error);
    return found;
}

static bool hlsl_has(const char* text) {
    return g_out.hlsl.data && strstr(g_out.hlsl.data, text) != nullptr;
}

// Whether the HLSL has `first`, and `second` after it.
static bool hlsl_before(const char* first, const char* second) {
    const char* at = g_out.hlsl.data ? strstr(g_out.hlsl.data, first) : nullptr;
    return at && strstr(at + strlen(first), second) != nullptr;
}

// --- constant samplers ---------------------------------------------------------------------------------

static void test_constant_sampler_in_vcc() {
    ShaderInfo info = compute_info();
    Asm a = {};
    load_descriptors(a, false);
    constant_sampler_in_vcc(a);
    sample(a, 104);
    a.end();
    CHECK(translate(a, info));
    CHECK(g_out.sampler_count == 1);
    const InlineSampler& s = g_out.samplers[0];
    CHECK(s.filter == 0x14); // linear min/mag, point mips
    CHECK(s.address[0] == 3 && s.address[1] == 3 && s.address[2] == 3);
    CHECK(s.min_lod == 0.0f && s.max_lod == 12.0f);
    CHECK(s.comparison == 1 && s.border_color == 0 && !s.unnormalized);
    CHECK(hlsl_has("SamplerState g_sampler0 : register(s0, space103);"));
    CHECK(hlsl_has("SamplerState smp_ = g_sampler0;"));
}

static void test_constant_sampler_bfm64_border() {
    ShaderInfo info = compute_info();
    Asm a = {};
    load_descriptors(a, false);
    a.sop2(SOP2_BFM_B64, 104, ZERO + 2, ZERO + 54); // s105 = 0x00C00000 (LOD up to 12), s104 = 0
    a.sop1(SOP1_MOV_B32, 104, LIT, 0x1B6);          // border addressing everywhere
    a.sop1(SOP1_MOV_B64, VCC, LIT, 0x14500000);
    sample(a, 104);
    a.end();
    CHECK(translate(a, info));
    CHECK(g_out.sampler_count == 1);
    const InlineSampler& s = g_out.samplers[0];
    CHECK(s.address[0] == 4 && s.address[1] == 4 && s.address[2] == 4);
    CHECK(s.border_color == 0); // transparent black
    CHECK(s.max_lod == 12.0f);
}

// Values a constant must not outlive: a compare writing VCC, a non-foldable XOR into VCC's high half.
static void test_stale_vcc_constants() {
    ShaderInfo info = compute_info();
    {
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler_in_vcc(a);
        a.vopc(VOPC_CMP_EQ_U32, V0 + 0, 1);
        sample(a, 104);
        a.end();
        CHECK(!translate(a, info));
    }
    {
        // s_addk keeps a constant a constant: the bias field picks up the 1.
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler_in_vcc(a);
        a.sopk(SOPK_ADDK_I32, VCC, 1);
        sample(a, 104);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 1 && g_out.samplers[0].mip_bias == 1.0f / 256.0f);
    }
    {
        Asm a = {};
        a.sop1(SOP1_MOV_B32, EXEC_LO, MINUS_ONE); // wave32
        load_descriptors(a, false);
        constant_sampler_in_vcc(a);
        a.sop2(SOP2_XOR_B32, VCC_HI, 0, VCC_HI); // s0 isn't known
        sample(a, 104);
        a.end();
        CHECK(!translate(a, info));
    }
}

static void constant_sampler(Asm& a, u32 reg, const u32 w[4]) {
    for (u32 i = 0; i < 4; i++)
        a.sop1(SOP1_MOV_B32, reg + i, LIT, w[i]);
}

static void test_sampler_decoding() {
    ShaderInfo info = compute_info();
    // Point everything, wrap, comparison function NEVER (0), LOD 0..1.
    u32 never[4] = {0x0, 0x100000, 0x04000000, 0};
    {
        // A comparing sample honours NEVER; without comparison the function is ignored.
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler(a, 20, never);
        a.mimg(MIMG_SAMPLE_C_LZ, 0, 0, 8, 20, 0x1);
        a.mimg(MIMG_SAMPLE_LZ, 4, 0, 8, 20, 0xF);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 2);
        CHECK(g_out.samplers[0].filter == 0x80 && g_out.samplers[0].comparison == 1);
        CHECK(g_out.samplers[1].filter == 0x00 && g_out.samplers[1].comparison == 1);
        CHECK(hlsl_has("SamplerComparisonState g_sampler0"));
        CHECK(hlsl_has("SamplerState g_sampler1"));
    }
    {
        // A comparison function on a sampler used without comparison doesn't make a comparison filter.
        u32 less[4] = {1u << 12, 0x100000, 0x04000000, 0};
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler(a, 20, less);
        a.mimg(MIMG_SAMPLE_LZ, 4, 0, 8, 20, 0xF);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 1 && g_out.samplers[0].filter == 0x00);
    }
    {
        // Comparison together with a min reduction has no D3D12 form.
        u32 min_reduction[4] = {1u << 29, 0x100000, 0x04000000, 0};
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler(a, 20, min_reduction);
        a.mimg(MIMG_SAMPLE_C_LZ, 0, 0, 8, 20, 0x1);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("min/max reduction"));
    }
    {
        // Min and max reductions without comparison.
        u32 max_reduction[4] = {2u << 29, 0x100000, 0x04000000, 0};
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler(a, 20, max_reduction);
        sample(a, 20);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 1 && g_out.samplers[0].filter == 0x180);
    }
    {
        // No mip filter: the first level only.
        u32 no_mips[4] = {0x0, 0xC00000, 0x00500000, 0};
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler(a, 20, no_mips);
        sample(a, 20);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 1 && g_out.samplers[0].filter == 0x14);
        CHECK(g_out.samplers[0].min_lod == 0.0f && g_out.samplers[0].max_lod == 0.0f);
    }
    {
        // Anisotropic with point mips.
        u32 aniso_point[4] = {4u << 9, 0xC00000, 0x04F00000, 0};
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler(a, 20, aniso_point);
        sample(a, 20);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 1 && g_out.samplers[0].filter == 0x54);
        CHECK(g_out.samplers[0].max_anisotropy == 16);
    }
    {
        // Unnormalized coordinates: clamped and without mips is fine, wrapping isn't.
        // Linear mips and a bias change nothing with the level held at 0: point mips, no bias.
        u32 clamped[4] = {0x92 | 1u << 15, 0, 0x08500010, 0};
        u32 wrapped[4] = {1u << 15, 0, 0x00500000, 0};
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler(a, 20, clamped);
        sample(a, 20);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 1 && g_out.samplers[0].unnormalized);
        CHECK(g_out.samplers[0].filter == 0x14 && g_out.samplers[0].mip_bias == 0.0f);
        Asm b = {};
        load_descriptors(b, false);
        constant_sampler(b, 20, wrapped);
        sample(b, 20);
        b.end();
        CHECK(!translate(b, info));
        CHECK(error_has("unnormalized"));
    }
}

// --- heap samplers through register swaps ----------------------------------------------------------------

// Copies the loaded sampler s[16:19] to s[20:23] except its first dword, which comes through a
// three-XOR swap of s16 with s20 (s20 holding something else first).
static void test_swapped_heap_sampler() {
    ShaderInfo info = compute_info();
    for (u32 commuted = 0; commuted < 2; commuted++) {
        Asm a = {};
        load_descriptors(a, true);
        a.sop1(SOP1_MOV_B32, 21, 17);
        a.sop1(SOP1_MOV_B32, 22, 18);
        a.sop1(SOP1_MOV_B32, 23, 19);
        a.sop1(SOP1_MOV_B32, 20, ZERO + 5);
        if (commuted)
            a.sop2(SOP2_XOR_B32, 16, 20, 16);
        else
            a.sop2(SOP2_XOR_B32, 16, 16, 20);
        a.sop1(SOP1_MOV_B32, 30, ZERO + 1); // unrelated work in between
        a.sop2(SOP2_XOR_B32, 20, 16, 20);
        a.sop1(SOP1_MOV_B32, 31, ZERO + 2);
        a.sop2(SOP2_XOR_B32, 16, 16, 20);
        sample(a, 20);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 0);
        CHECK(hlsl_has("SamplerDescriptorHeap[s20 >> 4]"));
    }
    {
        // 64 bits wide, with VCC: the sampler's upper half moves into VCC.
        Asm a = {};
        load_descriptors(a, true);
        a.sop1(SOP1_MOV_B64, 104, 16);
        a.sop1(SOP1_MOV_B64, VCC, ZERO);
        a.sop2(SOP2_XOR_B64, VCC, VCC, 18);
        a.sop2(SOP2_XOR_B64, 18, VCC, 18);
        a.sop2(SOP2_XOR_B64, VCC, VCC, 18);
        sample(a, 104);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 0);
        CHECK(hlsl_has("SamplerDescriptorHeap[s104 >> 4]"));
    }
    {
        // A read of the second register between the first two XORs: it still holds its own value, and the
        // second XOR exchanges the tags.
        Asm a = {};
        load_descriptors(a, true);
        a.sop1(SOP1_MOV_B32, 21, 17);
        a.sop1(SOP1_MOV_B32, 22, 18);
        a.sop1(SOP1_MOV_B32, 23, 19);
        a.sop1(SOP1_MOV_B32, 20, ZERO + 5);
        a.sop2(SOP2_XOR_B32, 16, 16, 20);
        a.sop1(SOP1_MOV_B32, 30, 20);
        a.sop2(SOP2_XOR_B32, 20, 16, 20);
        a.sop2(SOP2_XOR_B32, 16, 16, 20);
        sample(a, 20);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 0);
        CHECK(hlsl_has("SamplerDescriptorHeap[s20 >> 4]"));
    }
    {
        // A wave32 compare between the steps writes one register, whatever pair its operand names (s[19:20]).
        Asm a = {};
        load_descriptors(a, true);
        a.sop1(SOP1_MOV_B32, 21, 17);
        a.sop1(SOP1_MOV_B32, 22, 18);
        a.sop1(SOP1_MOV_B32, 23, 19);
        a.sop1(SOP1_MOV_B32, 20, ZERO + 5);
        a.sop2(SOP2_XOR_B32, 16, 16, 20);
        a.vop3(VOP3_CMP_GT_U32, 19, ZERO + 10, V0);
        a.sop2(SOP2_XOR_B32, 20, 16, 20);
        a.sop2(SOP2_XOR_B32, 16, 16, 20);
        sample(a, 20);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 0);
        CHECK(hlsl_has("SamplerDescriptorHeap[s20 >> 4]"));
    }
    {
        // Another write to one of the registers between the steps: not a swap.
        Asm a = {};
        load_descriptors(a, true);
        a.sop1(SOP1_MOV_B32, 21, 17);
        a.sop1(SOP1_MOV_B32, 22, 18);
        a.sop1(SOP1_MOV_B32, 23, 19);
        a.sop1(SOP1_MOV_B32, 20, ZERO + 5);
        a.sop2(SOP2_XOR_B32, 16, 16, 20);
        a.sop1(SOP1_MOV_B32, 20, ZERO + 7);
        a.sop2(SOP2_XOR_B32, 20, 16, 20);
        a.sop2(SOP2_XOR_B32, 16, 16, 20);
        sample(a, 20);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("sampler"));
    }
    {
        // Registers picked at run time anywhere in the program: no swap is certain.
        Asm a = {};
        load_descriptors(a, true);
        a.sop1(SOP1_MOV_B32, 21, 17);
        a.sop1(SOP1_MOV_B32, 22, 18);
        a.sop1(SOP1_MOV_B32, 23, 19);
        a.sop1(SOP1_MOV_B32, 20, ZERO + 5);
        a.sop2(SOP2_XOR_B32, 16, 16, 20);
        a.sop2(SOP2_XOR_B32, 20, 16, 20);
        a.sop2(SOP2_XOR_B32, 16, 16, 20);
        sample(a, 20);
        a.sop1(SOP1_MOVRELD_B32, 40, 41);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("sampler"));
    }
}

// --- descriptors changed after loading ------------------------------------------------------------------

// Translated code keeps a loaded descriptor's heap address only, so what changes a descriptor (or puts
// one together) must fail rather than read the unchanged one. Reading a dword the descriptor shadow
// doesn't hold (samplers') as a value fails where it is read.
static void test_changed_descriptors() {
    ShaderInfo info = compute_info();
    {
        Asm a = {};
        load_descriptors(a, true);
        a.sop2(SOP2_AND_B32, 18, 18, LIT, 0xFFFFF000u); // a LOD bias override
        sample(a, 16);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("sampler descriptor dword read as a value"));
    }
    {
        Asm a = {};
        load_descriptors(a, true);
        a.sop2(SOP2_LSHL_B32, 18, 0, ZERO + 1); // a value from elsewhere
        sample(a, 16);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("sampler changed after loading"));
    }
    {
        Asm a = {};
        load_descriptors(a, true);
        a.sop1(SOP1_MOV_B32, 19, ZERO);
        sample(a, 16);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("sampler partly made of constants"));
    }
    {
        // Changed on one path only.
        Asm a = {};
        load_descriptors(a, true);
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);
        a.sopp(SOPP_CBRANCH_SCC0, 1);
        a.sop2(SOP2_LSHL_B32, 18, 0, ZERO + 1);
        sample(a, 16);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("sampler changed after loading"));
    }
    {
        // Loaded on one path, other data in all of its dwords on the other (as waterfall loops leave it on
        // paths skipping the access): the loaded sampler.
        Asm a = {};
        load_descriptors(a, true);
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);
        a.sopp(SOPP_CBRANCH_SCC0, 4);
        for (u32 i = 0; i < 4; i++)
            a.sop2(SOP2_LSHL_B32, 16 + i, 0, ZERO + 1);
        sample(a, 16);
        a.end();
        CHECK(translate(a, info));
    }
    // An image descriptor loaded on one path only keeps its heap address where the paths join, for the
    // sample to take. One of its dwords read as a value there comes from the shadow.
    for (u32 value = 0; value < 2; value++) {
        Asm a = {};
        load_descriptors(a, true);
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);
        a.sopp(SOPP_CBRANCH_SCC0, 8);
        for (u32 i = 0; i < 8; i++)
            a.sop2(SOP2_LSHL_B32, 8 + i, 0, ZERO + 1);
        if (value)
            a.sop2(SOP2_LSHL_B32, 30, 9, ZERO + 1);
        else
            sample(a, 16);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("s9 = g_descriptor_info.Load(shadow_at(s9))") == (value != 0));
        CHECK(!hlsl_has("s8 = g_descriptor_info.Load(shadow_at(s8))"));
    }
    {
        Asm a = {};
        load_descriptors(a, true);
        a.sop2(SOP2_OR_B32, 13, 13, LIT, 0x1000u); // read from the shadow, then a value
        sample(a, 16);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("image descriptor changed after loading"));
    }
    {
        Asm a = {};
        load_descriptors(a, true);
        a.sop2(SOP2_LSHL_B32, 13, 0, ZERO + 1);
        sample(a, 16);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("image descriptor changed after loading"));
    }
    {
        // The sampler's upper half parked in VCC and moved back keeps its origin.
        Asm a = {};
        load_descriptors(a, false);
        a.sop1(SOP1_MOV_B32, 4, 1);
        a.sop1(SOP1_MOV_B32, 5, ZERO);
        a.smem(SMEM_LOAD_DWORDX4, 104, 4, 0);
        a.sop1(SOP1_MOV_B64, 82, VCC);
        a.sop1(SOP1_MOV_B64, 80, 104);
        sample(a, 80);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("SamplerDescriptorHeap[s80 >> 4]"));
    }
    // A conditional move leaves either value: a constant sampler replaced by a heap one on some runs is
    // neither, the same heap sampler moved over itself stays one.
    for (u32 same = 0; same < 2; same++) {
        u32 clamp[4] = {0x92, 0x00C00000, 0x14500000, 0};
        Asm a = {};
        load_descriptors(a, true);
        a.sop1(SOP1_MOV_B64, 24, 16);
        a.sop1(SOP1_MOV_B64, 26, 18);
        if (!same)
            constant_sampler(a, 16, clamp);
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);
        a.sop1(SOP1_CMOV_B64, 16, 24);
        a.sop1(SOP1_CMOV_B64, 18, 26);
        sample(a, 16);
        a.end();
        CHECK(translate(a, info) == (same != 0));
        CHECK(same ? hlsl_has("SamplerDescriptorHeap[s16 >> 4]")
                   : error_has("sampler loaded on some paths only"));
    }
    // Buffers: a raw view ignores a new record count; a moved base address is read through the address
    // directory (the descriptor's dwords at run time).
    for (u32 moved = 0; moved < 2; moved++) {
        Asm a = {};
        a.sop1(SOP1_MOV_B32, 2, 0);
        a.sop1(SOP1_MOV_B32, 3, ZERO);
        a.smem(SMEM_LOAD_DWORDX4, 8, 2, 0);
        if (moved)
            a.sop2(SOP2_ADD_U32, 8, 8, ZERO + 16);
        else
            a.sop2(SOP2_AND_B32, 10, 10, LIT, 0xFFFFu);
        a.mubuf_offen(MUBUF_LOAD_DWORD, 4, 0, 8);
        a.end();
        CHECK(translate(a, info));
        CHECK(moved ? hlsl_has("uint dv0_ = (") && hlsl_has("directory_read(e0_, al_ + 0u)")
                    : hlsl_has("ByteAddressBuffer b_ = ResourceDescriptorHeap"));
    }
    {
        // A scalar load through the address in a descriptor reads the memory behind it.
        Asm a = {};
        a.sop1(SOP1_MOV_B32, 2, 0);
        a.sop1(SOP1_MOV_B32, 3, ZERO);
        a.smem(SMEM_LOAD_DWORDX4, 8, 2, 0);
        a.smem(SMEM_LOAD_DWORD, 20, 8, 0);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("through a descriptor's address"));
    }
}

// --- view kinds by use ---------------------------------------------------------------------------------

// Loads the buffer descriptor at slot `slot` of the resource table into s[8:11].
static void load_buffer_descriptor(Asm& a, u32 slot) {
    a.sop1(SOP1_MOV_B32, 2, 0);
    a.sop1(SOP1_MOV_B32, 3, ZERO);
    a.smem(SMEM_LOAD_DWORDX4, 8, 2, slot * 32);
}

static const char k_shadow_kind_branch[] =
    "if ((g_descriptor_info.Load(shadow_at(s8 & ~31u) - 4u) & 0xffu) == 2u) {";

// Root signature ranges don't decide what a slot holds: what the program does through it does, and a
// slot it only reads takes the kind the descriptor shadow records. Every buffer view is an unordered access
// view on desktop, so buffer accesses go through read-write views but for formatted loads, whose typed
// views may be shader resource views.
static void test_view_kinds() {
    ShaderInfo info = compute_info();
    static constexpr TableRange constants[] = {{RANGE_CBV, 0, ~0u}};
    info.ranges = constants; // labels that don't fit the use
    {
        // An atomic through a slot labeled as a constant buffer: an unordered access view, indexed with
        // the stride the descriptor holds.
        Asm a = {};
        load_buffer_descriptor(a, 10);
        a.mubuf_idxen(MUBUF_ATOMIC_ADD, 6, 5, 8);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("RWByteAddressBuffer b_ = ResourceDescriptorHeap[min(s8 >> 5, 995904u)];"));
        // Indexed: the console's bounds checked (records and OOB_SELECT from the shadow too).
        CHECK(hlsl_has(
            "uint a_ = min(indexed_offset(v5, ((g_descriptor_info.Load(shadow_at(s9)) >> 16) & 0x3fffu)"));
        CHECK(hlsl_has("g_descriptor_info.Load(shadow_at(s10)), g_descriptor_info.Load(shadow_at(s11)))"));
        CHECK(hlsl_has("uint indexed_offset(uint i, uint s, uint o, uint records, uint d3) {"));
        CHECK(hlsl_has("InterlockedAdd(a_, v6, o_)"));
        CHECK(hlsl_has("ByteAddressBuffer g_descriptor_info : register(t0, space101);"));
        CHECK(hlsl_has("uint shadow_at(uint a) { a = min(a, 31868928u); return a + (a / 32u + 1u) * 4u; }"));
        CHECK(!hlsl_has(k_shadow_kind_branch));
    }
    {
        // Read and written: read through the same unordered access view.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.mubuf_offen(MUBUF_LOAD_DWORD, 4, 0, 8);
        a.mubuf_offen(MUBUF_STORE_DWORD, 4, 0, 8);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("RWByteAddressBuffer b_"));
        CHECK(!hlsl_has("    ByteAddressBuffer b_"));
        CHECK(!hlsl_has(k_shadow_kind_branch));
    }
    {
        // Without companion views both loads use the UAV. With them only the scalar load switches.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.mubuf_offen(MUBUF_LOAD_DWORD, 4, 0, 8);
        a.smem(SMEM_BUFFER_LOAD_DWORD, 20, 8, 16);
        a.end();
        CHECK(translate(a, info));
        CHECK(!hlsl_has(k_shadow_kind_branch));
        CHECK(hlsl_has("RWByteAddressBuffer b_"));
        CHECK(!hlsl_has("    ByteAddressBuffer b_"));
        ShaderTarget target = k_target;
        target.read_views = true;
        CHECK(translate(a, info, target));
        CHECK(hlsl_has("RWByteAddressBuffer b_ = ResourceDescriptorHeap[min(s8 >> 5, 995904u)];"));
        CHECK(hlsl_has("    ByteAddressBuffer b_ = ResourceDescriptorHeap[min(s8 >> 5, 995904u) + 1000000u];"));

        Asm invalidating = {};
        invalidating.smem(SMEM_DCACHE_INV, 0, 0, 0);
        load_buffer_descriptor(invalidating, 0);
        invalidating.smem(SMEM_BUFFER_LOAD_DWORD, 20, 8, 16);
        invalidating.end();
        CHECK(translate(invalidating, info, target));
        CHECK(hlsl_has("RWByteAddressBuffer b_ = ResourceDescriptorHeap[min(s8 >> 5, 995904u)];"));
    }
    {
        // A formatted load from a slot only read: through the read-write typed view, as every buffer read.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.mubuf_idxen(MUBUF_LOAD_FORMAT_X, 4, 0, 8);
        a.end();
        CHECK(translate(a, info));
        CHECK(!hlsl_has(k_shadow_kind_branch));
        CHECK(hlsl_has("RWBuffer<float4> b_"));
        CHECK(!hlsl_has("    Buffer<float4> b_"));
    }
    {
        // Another slot written: still no kind to test.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.sop1(SOP1_MOV_B32, 4, 0);
        a.sop1(SOP1_MOV_B32, 5, ZERO);
        a.smem(SMEM_LOAD_DWORDX4, 12, 4, 32);
        a.mubuf_offen(MUBUF_STORE_DWORD, 4, 0, 12);
        a.mubuf_idxen(MUBUF_LOAD_FORMAT_X, 4, 0, 8);
        a.end();
        CHECK(translate(a, info));
        CHECK(!hlsl_has(k_shadow_kind_branch));
    }
    {
        // Sampled through and written: no desktop view does both.
        Asm a = {};
        load_descriptors(a, true);
        sample(a, 16);
        a.mimg(MIMG_STORE, 0, 0, 8, 0, 0xF);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("both writes and samples"));
    }
}

// --- descriptor bits as values -------------------------------------------------------------------------

// Translated code holds the heap addresses of loaded descriptor dwords; reading one as a value reads the
// descriptor shadow there, and what is computed from it is a plain value.
static void test_descriptor_values() {
    ShaderInfo info = compute_info();
    {
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.sop2(SOP2_AND_B32, 20, 10, LIT, 0x1FFFFu); // the record count
        a.sop2(SOP2_ADD_U32, 21, 20, ZERO + 1);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("(g_descriptor_info.Load(shadow_at(s10)) & 0x0001ffffu)"));
        CHECK(!hlsl_has("shadow_at(s20)")); // s20 holds the value itself
    }
    {
        // An image descriptor's size fields, the way compilers compute a texture's size: the width
        // (dwords 1 and 2), the base level (dword 3) and the depth (dword 4), all from the shadow.
        Asm a = {};
        load_descriptors(a, false);
        a.sop2(SOP2_BFE_U32, 20, 9, LIT, 0x2001Eu);
        a.sop2(SOP2_AND_B32, 21, 10, LIT, 0x3FFFu);
        a.sop2(SOP2_BFE_U32, 22, 11, LIT, 0x4000Cu);
        a.sop2(SOP2_AND_B32, 23, 12, LIT, 0x1FFFu);
        a.mimg(MIMG_LOAD, 4, 0, 8, 0, 0x1);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("g_descriptor_info.Load(shadow_at(s9))"));
        CHECK(hlsl_has("(g_descriptor_info.Load(shadow_at(s10)) & 0x00003fffu)"));
        CHECK(hlsl_has("g_descriptor_info.Load(shadow_at(s11))"));
        CHECK(hlsl_has("(g_descriptor_info.Load(shadow_at(s12)) & 0x00001fffu)"));
        // The descriptor itself is unchanged.
        CHECK(hlsl_has("ResourceDescriptorHeap[min(s8 >> 5, 995904u)]"));
    }
    {
        // Two neighbouring image descriptors loaded at once, as compilers do with s_load_dwordx16: the
        // second one's dwords are the next slot's, which the shadow keeps after the first one's record
        // (heap byte 40, dword 2 of slot 1, is shadow byte 36 + 8), and its kind is that slot's.
        Asm a = {};
        a.sop1(SOP1_MOV_B32, 2, 0);
        a.sop1(SOP1_MOV_B32, 3, ZERO);
        a.smem(SMEM_LOAD_DWORDX16, 8, 2, 0);
        a.sop2(SOP2_AND_B32, 30, 18, LIT, 0x3FFFu);
        a.sop2(SOP2_BFE_U32, 31, 11, LIT, 0x4000Cu);
        a.mimg(MIMG_LOAD, 4, 0, 8, 0, 0x1);
        a.mimg(MIMG_LOAD, 5, 0, 16, 0, 0x1);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("s18 = a_ + 40u;"));
        CHECK(hlsl_has("(g_descriptor_info.Load(shadow_at(s18)) & 0x00003fffu)"));
        CHECK(hlsl_has("g_descriptor_info.Load(shadow_at(s11))"));
        CHECK(hlsl_has("ResourceDescriptorHeap[min(s8 >> 5, 995904u)]"));
        CHECK(hlsl_has("ResourceDescriptorHeap[min(s16 >> 5, 995904u)]"));
        u32 a40 = 40;
        CHECK(a40 + (a40 / SHADER_SHADOW_DESCRIPTOR_BYTES + 1) * 4 ==
              SHADER_SHADOW_RECORD_BYTES + SHADER_SHADOW_DATA_OFFSET + 8);
    }
    {
        // A descriptor picked per lane: the address is the table's plus a scaled index, with a high
        // dword of zero (heaps are below 4 GiB), read from the shadow lane by lane. The write may take
        // every lane, so lanes outside EXEC read the first record (the shadow has no bounds).
        Asm a = {};
        a.vop2(VOP2_LSHLREV_B32, 2, ZERO + 5, 0);
        a.vop1(VOP1_MOV_B32, 3, ZERO);
        a.vop2(VOP2_ADD_NC_U32, 2, 0, 2);
        a.global_load(GLOBAL_LOAD_DWORD, 4, 2, 8);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("v4 = g_descriptor_info.Load(shadow_at(EXEC ? v2 + 0x8u : 0u));"));
    }
    {
        // The second half of a slot: an image descriptor's dwords 4-7.
        Asm a = {};
        a.vop2(VOP2_LSHLREV_B32, 2, ZERO + 5, 0);
        a.vop1(VOP1_MOV_B32, 3, ZERO);
        a.vop2(VOP2_ADD_NC_U32, 2, 0, 2);
        a.global_load(GLOBAL_LOAD_DWORD, 4, 2, 20);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("v4 = g_descriptor_info.Load(shadow_at(EXEC ? v2 + 0x14u : 0u));"));
    }
    {
        // Dwords of two slots at once: the shadow keeps the next slot's after this one's record.
        Asm a = {};
        a.vop2(VOP2_LSHLREV_B32, 2, ZERO + 5, 0);
        a.vop1(VOP1_MOV_B32, 3, ZERO);
        a.vop2(VOP2_ADD_NC_U32, 2, 0, 2);
        a.global_load(GLOBAL_LOAD_DWORDX2, 4, 2, 28);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("reads across two descriptor slots"));
    }
    {
        // A dword loaded on one path and a value on the other, read after they join: the path holding
        // the address reads the dword before it jumps.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);
        a.sopp(SOPP_CBRANCH_SCC0, 1);
        a.sop1(SOP1_MOV_B32, 10, ZERO + 7);
        a.sop2(SOP2_AND_B32, 20, 10, LIT, 0x1FFFFu);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("s10 = g_descriptor_info.Load(shadow_at(s10));"));
        CHECK(hlsl_has("(s10 & 0x0001ffffu)"));
    }
    {
        // A compare with an inline constant reads its register (decoded as the destination) and
        // leaves it a loaded dword.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.sopk(SOPK_CMPK_LG_U32, 10, 0);
        a.sop2(SOP2_AND_B32, 20, 10, LIT, 0x1FFFFu);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("scc = g_descriptor_info.Load(shadow_at(s10)) != 0x00000000u;"));
        CHECK(hlsl_has("(g_descriptor_info.Load(shadow_at(s10)) & 0x0001ffffu)"));
    }
    {
        // A dword of a slot the program samples through, loaded on its own: an image descriptor's.
        Asm a = {};
        load_descriptors(a, true);
        a.smem(SMEM_LOAD_DWORD, 20, 2, 4);
        sample(a, 16);
        a.sop2(SOP2_AND_B32, 21, 20, LIT, 0x3FFFu);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("(g_descriptor_info.Load(shadow_at(s20)) & 0x00003fffu)"));
    }
    {
        // A loaded dword in a vector register, read as a value: lanes outside EXEC read the first record.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.vop1(VOP1_MOV_B32, 6, 10);
        a.vop2(VOP2_ADD_NC_U32, 7, V0 + 6, 0);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("g_descriptor_info.Load(shadow_at(EXEC ? v6 : 0u))"));
    }
    {
        // Stored as it is, it would reach memory as its heap address.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.vop1(VOP1_MOV_B32, 6, 10);
        a.mubuf_offen(MUBUF_STORE_DWORD, 6, 0, 8);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("stores a descriptor dword"));
    }
    {
        // Two dwords of descriptors picked per lane into the address registers: the address is taken
        // before the first is written.
        Asm a = {};
        a.vop2(VOP2_LSHLREV_B32, 2, ZERO + 5, 0);
        a.vop1(VOP1_MOV_B32, 3, ZERO);
        a.vop2(VOP2_ADD_NC_U32, 2, 0, 2);
        a.global_load(GLOBAL_LOAD_DWORDX2, 2, 2, 4);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("{ uint a_ = shadow_at(EXEC ? v2 + 0x4u : 0u);"));
        CHECK(hlsl_has("v3 = g_descriptor_info.Load2(a_).y;"));
    }
    {
        // A slot loaded four dwords at a time on one path and eight on the other is still the table's
        // slot after the join: a store through it there decides the view of a read elsewhere.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);
        a.sopp(SOPP_CBRANCH_SCC0, 2);
        a.smem(SMEM_LOAD_DWORDX8, 8, 2, 0);
        a.mubuf_offen(MUBUF_STORE_DWORD, 6, 0, 8);
        a.smem(SMEM_LOAD_DWORDX4, 16, 2, 0);
        a.mubuf_idxen(MUBUF_LOAD_FORMAT_X, 7, 0, 16);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("RWBuffer<float4> b_ = ResourceDescriptorHeap[min(s16 >> 5, 995904u)];"));
        CHECK(!hlsl_has("if ((g_descriptor_info.Load(shadow_at(s16 & ~31u) - 4u) & 0xffu) == 2u) {"));
    }
}

// --- long branches -------------------------------------------------------------------------------------

// s_getpc_b64 s[reg:reg+1]; s_add_u32 / s_sub_u32 with `delta`; s_addc_u32 / s_subb_u32; s_setpc_b64:
// a jump to the s_getpc_b64's offset + 4 + delta (negative: backwards).
static void long_branch(Asm& a, u32 reg, s32 delta) {
    a.sop1(SOP1_GETPC_B64, reg, 0);
    if (delta >= 0) {
        a.sop2(SOP2_ADD_U32, reg, reg, LIT, (u32)delta);
        a.sop2(SOP2_ADDC_U32, reg + 1, reg + 1, ZERO);
    } else {
        a.sop2(SOP2_SUB_U32, reg, reg, LIT, (u32)-delta);
        a.sop2(SOP2_SUBB_U32, reg + 1, reg + 1, ZERO);
    }
    a.sop1(SOP1_SETPC_B64, 0, reg);
}

static void test_long_branches() {
    ShaderInfo info = compute_info();
    {
        // Over a long branch to a trampoline after the last s_endpgm, which comes back with an s_branch
        // around padding nothing reaches.
        Asm a = {};
        a.sopp(SOPP_CBRANCH_EXECNZ, 5);    // 0x00 -> 0x18
        long_branch(a, 20, 0x18);          // 0x04..0x14 -> 0x20
        a.vop1(VOP1_MOV_B32, 1, ZERO + 1); // 0x18
        a.end();                           // 0x1C
        a.vop1(VOP1_MOV_B32, 1, ZERO + 2); // 0x20: the trampoline
        a.sopp(SOPP_BRANCH, 1);            // 0x24 -> 0x2C
        a.vop1(VOP1_MOV_B32, 1, ZERO + 3); // 0x28: the padding
        a.end();                           // 0x2C
        a.put(0xFFFFFFFFu);                // data, never decoded
        CHECK(translate(a, info));
        // The long branch and the trampoline in line in the else arm, the padding left out.
        CHECK(hlsl_has("if (wave_any(s126)) {"));
        CHECK(hlsl_before("v1 = 0x00000001u;", "} else {"));
        CHECK(hlsl_before("} else {", "v1 = 0x00000002u;"));
        CHECK(!hlsl_has("0x00000003u"));
        CHECK(!hlsl_has("switch (pc)"));
    }
    {
        // A trampoline jumping back into the program with s_sub_u32 / s_subb_u32, data right after it.
        Asm a = {};
        a.sopp(SOPP_CBRANCH_EXECNZ, 5);    // 0x00 -> 0x18
        long_branch(a, 20, 0x18);          // 0x04..0x14 -> 0x20
        a.vop1(VOP1_MOV_B32, 1, ZERO + 1); // 0x18
        a.end();                           // 0x1C
        a.vop1(VOP1_MOV_B32, 1, ZERO + 2); // 0x20
        long_branch(a, 22, -0x10);         // 0x24..0x34 -> 0x18
        a.put(0xFFFFFFFFu);                // 0x38: data
        a.put(0xFFFFFFFFu);
        CHECK(translate(a, info));
        // The long branches and the trampoline skipped over, the join after them.
        CHECK(hlsl_has("if (!wave_any(s126)) {"));
        CHECK(hlsl_before("v1 = 0x00000002u;", "v1 = 0x00000001u;"));
    }
    {
        // A jump to an address loaded from memory isn't a long branch.
        Asm a = {};
        a.sop1(SOP1_MOV_B32, 2, 0);
        a.sop1(SOP1_MOV_B32, 3, ZERO);
        a.smem(SMEM_LOAD_DWORDX2, 20, 2, 0);
        a.sop1(SOP1_SETPC_B64, 0, 20);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("s_setpc_b64 at 0x10 to a computed address"));
    }
    {
        // A path joining in the middle of the sequence with other register values: the jump goes
        // somewhere else on that path, so the registers must hold the target, not only the code.
        Asm a = {};
        a.sop1(SOP1_MOV_B32, 20, ZERO + 64); // 0x00
        a.sop1(SOP1_MOV_B32, 21, ZERO);      // 0x04
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);    // 0x08
        a.sopp(SOPP_CBRANCH_SCC0, 1);        // 0x0C -> 0x14
        long_branch(a, 20, 0x10);            // 0x10..0x20 -> 0x24
        a.end();                             // 0x24
        CHECK(!translate(a, info));
        CHECK(error_has("registers don't hold its target"));
    }
    {
        // A long branch's s_getpc_b64 targets code, not constant data: code_data_base must ignore it so
        // the code pool holds only the trailing data table (not the instructions in between).
        Asm a = {};
        a.sopp(SOPP_CBRANCH_EXECNZ, 5);           // 0x00 -> 0x18
        long_branch(a, 20, 0x18);                 // 0x04..0x14 -> 0x20 (code target, must be ignored)
        a.vop1(VOP1_MOV_B32, 1, ZERO + 1);        // 0x18
        a.sopp(SOPP_BRANCH, 1);                   // 0x1C -> 0x24
        a.vop1(VOP1_MOV_B32, 1, ZERO + 2);        // 0x20
        a.sop1(SOP1_GETPC_B64, 24, 0);            // 0x24 (next pc = 0x28)
        a.sop2(SOP2_ADD_U32, 24, 24, LIT, 0x18u); // 0x28..0x2C -> 0x40 (data table)
        a.sop2(SOP2_ADDC_U32, 25, 25, ZERO);      // 0x30
        a.smem(SMEM_LOAD_DWORD, 10, 24, 0);       // 0x34..0x38
        a.end();                                  // 0x3C
        a.put(0x11223344u);                       // 0x40: data[0]
        a.put(0x55667788u);                       // 0x44: data[1]
        CHECK(translate(a, info));
        CHECK(hlsl_has("static const uint g_pc_0_end = 2u;"));
        CHECK(hlsl_has("0x11223344u, 0x55667788u"));
    }
}

// --- control flow --------------------------------------------------------------------------------------

// The shapes the structured emission writes (what the programs compute is checked on the GPU, see
// shader_lanes_test.cpp).
static void test_control_flow() {
    ShaderInfo info = compute_info();
    {
        // A skip-over: the code skipped nests in an if, the join follows.
        Asm a = {};
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);  // 0x00
        a.sopp(SOPP_CBRANCH_SCC1, 1);      // 0x04 -> 0x0C
        a.vop1(VOP1_MOV_B32, 1, ZERO + 1); // 0x08
        a.vop1(VOP1_MOV_B32, 2, ZERO + 2); // 0x0C
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_before("if (!scc) {", "v1 = 0x00000001u;"));
        CHECK(hlsl_before("}", "v2 = 0x00000002u;"));
        CHECK(!hlsl_has("switch") && !hlsl_has("for (;;)"));
    }
    {
        // A counted loop: falling off the body goes on, the way out breaks.
        Asm a = {};
        a.sopk(SOPK_MOVK_I32, 20, 0);       // 0x00
        a.sopk(SOPK_ADDK_I32, 20, 1);       // 0x04
        a.sopk(SOPK_CMPK_LG_U32, 20, 10);   // 0x08
        a.sopp(SOPP_CBRANCH_SCC1, (u32)-3); // 0x0C -> 0x04
        a.vop1(VOP1_MOV_B32, 1, 20);        // 0x10
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_before("[loop] for (;;) {", "if (!scc) break;"));
        CHECK(hlsl_before("if (!scc) break;", "v1 = s20;"));
        CHECK(!hlsl_has("continue"));
    }
    {
        // Two joins of one block, the later one reached from inside the code before the earlier one: a
        // label to break to.
        Asm a = {};
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);  // 0x00
        a.sopp(SOPP_CBRANCH_SCC0, 3);      // 0x04 -> 0x14
        a.sopc(SOPC_CMP_EQ_U32, 1, ZERO);  // 0x08
        a.sopp(SOPP_CBRANCH_SCC1, 2);      // 0x0C -> 0x18
        a.vop1(VOP1_MOV_B32, 1, ZERO + 1); // 0x10
        a.vop1(VOP1_MOV_B32, 1, ZERO + 2); // 0x14: the earlier join
        a.vop1(VOP1_MOV_B32, 1, ZERO + 3); // 0x18: the later one
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_before("switch (0u) { default: // break: to 0x18", "if (scc) break;"));
        CHECK(hlsl_before("if (scc) break;", "v1 = 0x00000001u;"));
        CHECK(!hlsl_has("go_"));
    }
    {
        // A loop leaving to one place two ways, one through a block of its own: the other way leaves the
        // loop and that block's label at once, through go_.
        Asm a = {};
        a.sopk(SOPK_MOVK_I32, 20, 0);       // 0x00
        a.sopk(SOPK_ADDK_I32, 20, 1);       // 0x04
        a.sopc(SOPC_CMP_EQ_U32, 20, 0);     // 0x08
        a.sopp(SOPP_CBRANCH_SCC1, 3);       // 0x0C -> 0x1C
        a.sopk(SOPK_CMPK_LG_U32, 20, 100);  // 0x10
        a.sopp(SOPP_CBRANCH_SCC1, (u32)-5); // 0x14 -> 0x04
        a.vop1(VOP1_MOV_B32, 1, ZERO + 2);  // 0x18
        a.vop1(VOP1_MOV_B32, 2, 20);        // 0x1C
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("uint go_ = 0u;"));
        CHECK(hlsl_before("if (scc) { go_ = ", "if (go_ == "));
        CHECK(hlsl_before("if (go_ == ", "v1 = 0x00000002u;"));
    }
    {
        // A loop entered at two blocks: the dispatcher.
        Asm a = {};
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);   // 0x00
        a.sopp(SOPP_CBRANCH_SCC1, 1);       // 0x04 -> 0x0C
        a.sopk(SOPK_ADDK_I32, 20, 10);      // 0x08
        a.sopk(SOPK_ADDK_I32, 20, 1);       // 0x0C
        a.sopk(SOPK_CMPK_LG_U32, 20, 30);   // 0x10
        a.sopp(SOPP_CBRANCH_SCC1, (u32)-4); // 0x14 -> 0x08
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("// blocks dispatched: a loop with several entries"));
        CHECK(hlsl_has("switch (pc) {"));
    }
    {
        // A loop nothing leaves, on a path the program may not take, doing nothing anyone outside the
        // wave sees: the wave ends where it would enter it (end_endless_paths), no dispatcher.
        Asm a = {};
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO);  // 0x00
        a.sopp(SOPP_CBRANCH_SCC1, 2);      // 0x04 -> 0x10
        a.sopk(SOPK_ADDK_I32, 20, 1);      // 0x08
        a.sopp(SOPP_BRANCH, (u32)-2);      // 0x0C -> 0x08
        a.vop1(VOP1_MOV_B32, 1, ZERO + 1); // 0x10
        a.end();
        CHECK(translate(a, info));
        CHECK(!hlsl_has("blocks dispatched"));
        CHECK(!hlsl_has("for (;;)"));
    }
    {
        // The same loop writing LDS: the desktop compiler rejects a `for (;;)` without a break, so the
        // dispatcher.
        Asm a = {};
        a.sopc(SOPC_CMP_EQ_U32, 0, ZERO); // 0x00
        a.sopp(SOPP_CBRANCH_SCC1, 3);     // 0x04 -> 0x14
        a.put(0xd8340000);                // 0x08: ds_write_b32 v1, v0
        a.put(0x00000001);
        a.sopp(SOPP_BRANCH, (u32)-3);      // 0x10 -> 0x08
        a.vop1(VOP1_MOV_B32, 1, ZERO + 1); // 0x14
        a.end();
        ShaderInfo lds = info;
        lds.lds_bytes = 256;
        CHECK(translate(a, lds));
        CHECK(hlsl_has("// blocks dispatched: a loop with no way out"));
        CHECK(!hlsl_has("for (;;)"));
    }
}

// --- image atomics -------------------------------------------------------------------------------------

static void test_image_atomics() {
    ShaderInfo info = compute_info();
    {
        // 32-bit, no old value wanted.
        Asm a = {};
        load_descriptors(a, false);
        a.mimg_full(MIMG_ATOMIC_UMAX, 4, 0, 8, 0, 0x1, 1, false);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("{ RWTexture2D<uint> tex_ = ResourceDescriptorHeap[min(s8 >> 5, 995904u)];"));
        CHECK(hlsl_has("uint2 at_ = uint2(v0, v1);"));
        CHECK(hlsl_has("if (EXEC) InterlockedMax(tex_[at_], v4);"));
        CHECK(!hlsl_has("if (EXEC) v4 = ") && !hlsl_has("v4 = select("));
        CHECK(!g_out.uses_int64_atomics);
    }
    {
        // 64-bit with the old value back (two registers each).
        Asm a = {};
        load_descriptors(a, false);
        a.mimg_full(MIMG_ATOMIC_UMAX, 4, 0, 8, 0, 0x3, 1, true);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("RWTexture2D<uint64_t> tex_"));
        CHECK(hlsl_has("if (EXEC) InterlockedMax(tex_[at_], ((uint64_t)v5 << 32 | v4), o_);"));
        CHECK(hlsl_has("v4 = select(EXEC, (uint)o_, v4);"));
        CHECK(hlsl_has("v5 = select(EXEC, (uint)((uint64_t)o_ >> 32), v5);"));
        CHECK(g_out.uses_int64_atomics);
    }
    {
        // Compare-swap: the value, then what the texel is compared with.
        Asm a = {};
        load_descriptors(a, false);
        a.mimg_full(MIMG_ATOMIC_CMPSWAP, 4, 0, 8, 0, 0x3, 1, true);
        a.mimg_full(MIMG_ATOMIC_CMPSWAP, 8, 0, 8, 0, 0xF, 1, false);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("if (EXEC) InterlockedCompareExchange(tex_[at_], v5, v4, o_);"));
        CHECK(hlsl_has("v4 = select(EXEC, (uint)o_, v4);"));
        CHECK(!hlsl_has("if (EXEC) v5 = ") && !hlsl_has("v5 = select("));
        CHECK(hlsl_has("if (EXEC) InterlockedCompareStore(tex_[at_], ((uint64_t)v11 << 32 | v10), "
                       "((uint64_t)v9 << 32 | v8));"));
    }
    {
        // Signed minimum through a view of signed texels; subtraction as an add of the negation.
        Asm a = {};
        load_descriptors(a, false);
        a.mimg_full(MIMG_ATOMIC_SMIN, 4, 0, 8, 0, 0x1, 1, false);
        a.mimg_full(MIMG_ATOMIC_SUB, 5, 0, 8, 0, 0x1, 1, false);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("RWTexture2D<int> tex_"));
        CHECK(hlsl_has("InterlockedMin(tex_[at_], (int)v4);"));
        CHECK(hlsl_has("InterlockedAdd(tex_[at_], (uint)0 - v5);"));
    }
    {
        // Increment: a compare-exchange loop starting from a guess.
        Asm a = {};
        load_descriptors(a, false);
        a.mimg_full(MIMG_ATOMIC_INC, 4, 0, 8, 0, 0x1, 1, true);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("InterlockedCompareExchange(tex_[at_], c_, c_ >= v4 ? 0u : c_ + 1u, p_);"));
        CHECK(hlsl_has("v4 = select(EXEC, (uint)o_, v4);"));
    }
    {
        // Three dwords are no texel width.
        Asm a = {};
        load_descriptors(a, false);
        a.mimg_full(MIMG_ATOMIC_ADD, 4, 0, 8, 0, 0x7, 1, false);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("with dmask 0x7"));
    }
}

// --- gathers from a picked mip -------------------------------------------------------------------------

static void test_gathers_at_a_mip() {
    ShaderInfo info = compute_info();
    // Border addressing, linear filters and mips, LOD bias +1, LOD 0.5..4.
    const u32 biased[4] = {0x1B6, 0x00400080, 0x08500100, 0};
    {
        // An explicit LOD through a constant sampler: its bias and clamps pick the mip here, the taps go
        // through a point-filtered copy without them.
        Asm a = {};
        load_descriptors(a, false);
        constant_sampler(a, 20, biased);
        a.mimg_full(MIMG_GATHER4_L, 4, 0, 8, 20, 0x2, 1, false);
        a.end();
        CHECK(translate(a, info));
        CHECK(g_out.sampler_count == 1);
        const InlineSampler& s = g_out.samplers[0];
        CHECK(s.filter == 0 && s.max_anisotropy == 1 && s.mip_bias == 0.0f && s.min_lod == 0.0f);
        CHECK(s.max_lod > 1e38f && s.address[0] == 4 && s.address[1] == 4 && !s.unnormalized);
        CHECK(hlsl_has("float l_ = clamp(asfloat(v2) + 1.0f, 0.5f, 4.0f);"));
        CHECK(hlsl_has("tex_.GetDimensions(m_, w_, h_, n_);"));
        CHECK(hlsl_has(
            "float2 b_ = floor(float2(asfloat(v0), asfloat(v1)) * sz_ - 0.5f) + float2(0.5f, 0.5f);"));
        CHECK(hlsl_has("float4 t0_ = tex_.SampleLevel(smp_, ((b_ + float2(0, 1)) / sz_), (float)m_);"));
        CHECK(hlsl_has("float4 t3_ = tex_.SampleLevel(smp_, ((b_ + float2(0, 0)) / sz_), (float)m_);"));
        CHECK(hlsl_has("float4 r_ = float4(t0_.y, t1_.y, t2_.y, t3_.y);"));
        CHECK(!hlsl_has("Gather"));
    }
    {
        // Offsets in the whole console range, from a heap sampler, in an array.
        Asm a = {};
        load_descriptors(a, true);
        a.vop1(VOP1_MOV_B32, 0, LIT);
        a.put(0x2C | 0x05 << 8); // x -20, y +5
        a.mimg_full(MIMG_GATHER4_L_O, 4, 0, 8, 16, 0x1, 5, false);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("SamplerState smp_ = SamplerDescriptorHeap[s16 >> 4];"));
        CHECK(hlsl_has("float l_ = asfloat(v4);"));
        CHECK(hlsl_has("tex_.GetDimensions(0u, w_, h_, e_, n_);"));
        CHECK(hlsl_has("+ float2(-19.5f, 5.5f);"));
        CHECK(hlsl_has("tex_.SampleLevel(smp_, float3((b_ + float2(1, 1)) / sz_, asfloat(v3)), (float)m_);"));
    }
    {
        // An implicit LOD comes from the coordinates' derivatives, plus the bias.
        Asm a = {};
        load_descriptors(a, true);
        a.mimg_full(MIMG_GATHER4_B, 4, 0, 8, 16, 0x1, 1, false);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("float l_ = tex_.CalculateLevelOfDetailUnclamped(smp_, float2(asfloat(v1), "
                       "asfloat(v2))) + asfloat(v0);"));
    }
    {
        // Gathers from the first mip stay desktop gathers, through a uint view where the slot's view holds
        // integers (their texels' bits, as console hardware returns them).
        Asm a = {};
        load_descriptors(a, true);
        a.mimg_full(MIMG_GATHER4_LZ, 4, 0, 8, 16, 0x1, 1, false);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("tex_.GatherRed(smp_, float2(asfloat(v0), asfloat(v1)))"));
        CHECK(hlsl_has("Texture2D<uint4> tex_ = ") && hlsl_has("uint4 r_ = tex_.GatherRed(") &&
              hlsl_has("uint4 r_ = asuint(tex_.GatherRed("));
    }
    {
        // Comparing at a picked mip has no desktop form here yet.
        Asm a = {};
        load_descriptors(a, true);
        a.mimg_full(MIMG_GATHER4_C_L, 4, 0, 8, 16, 0x1, 1, false);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("comparing gather"));
    }
    {
        // Packed loads move texel data unconverted, which typed desktop views can't: they fail, saying so.
        Asm a = {};
        load_descriptors(a, false);
        a.mimg(MIMG_LOAD_PCK, 4, 0, 8, 0, 0x1);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("without format conversion"));
    }
}

// --- descriptors on several paths ----------------------------------------------------------------------

// Every table indexes the same desktop heap, so where descriptors from different tables meet, they are
// still descriptors of the heap; what can't be placed says where its tag went.
static void test_descriptors_on_paths() {
    ShaderInfo info = compute_info();
    info.parameters[1].kind = USER_DATA_RESOURCE_TABLE; // a second resource table in s1
    info.parameters[1].range_count = 1;
    info.parameters[1].range_start = info.parameters[0].range_start;
    {
        // The table address comes from either table; the descriptor is loaded after the join.
        Asm a = {};
        a.sop1(SOP1_MOV_B32, 2, 0); // 0x00
        a.sop1(SOP1_MOV_B32, 3, ZERO);
        a.sopc(SOPC_CMP_EQ_U32, 4, ZERO);
        a.sopp(SOPP_CBRANCH_SCC0, 1); // 0x0C -> 0x14
        a.sop1(SOP1_MOV_B32, 2, 1);   // 0x10
        a.smem(SMEM_LOAD_DWORDX8, 8, 2, 64);
        a.mimg(MIMG_LOAD, 4, 0, 8, 0, 0x1);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("Texture2D<float4> tex_ = ResourceDescriptorHeap[min(s8 >> 5, 995904u)];"));
        CHECK(hlsl_has("if ((g_descriptor_info.Load(shadow_at(s8 & ~31u) - 4u) & 0xffu) == 2u) {"));
    }
    {
        // A table address and a sampler table's are of different heaps: nothing to place.
        ShaderInfo mixed = compute_info();
        Asm a = {};
        a.sop1(SOP1_MOV_B32, 2, 0);
        a.sop1(SOP1_MOV_B32, 3, ZERO);
        a.sopc(SOPC_CMP_EQ_U32, 4, ZERO);
        a.sopp(SOPP_CBRANCH_SCC0, 1);
        a.sop1(SOP1_MOV_B32, 2, 1);
        a.smem(SMEM_LOAD_DWORDX8, 8, 2, 64); // 0x14
        a.mimg(MIMG_LOAD, 4, 0, 8, 0, 0x1);
        a.end();
        CHECK(!translate(a, mixed));
        CHECK(error_has(
            "s_load_dwordx8 at 0x14 from an address the translator cannot place (joining at 0x14: a "
            "table address at 0xc, a table address at 0x10)"));
    }
    {
        // s_cselect picking one of two descriptors keeps their heap addresses as they are.
        Asm a = {};
        a.sop1(SOP1_MOV_B32, 2, 0);
        a.sop1(SOP1_MOV_B32, 3, ZERO);
        a.smem(SMEM_LOAD_DWORDX8, 8, 2, 0);
        a.smem(SMEM_LOAD_DWORDX8, 16, 2, 32);
        a.sopc(SOPC_CMP_EQ_U32, 4, ZERO);
        for (u32 i = 0; i < 8; i += 2)
            a.sop2(SOP2_CSELECT_B64, 24 + i, 8 + i, 16 + i);
        a.mimg(MIMG_LOAD, 4, 0, 24, 0, 0x1);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("uint r0_ = scc ? s8 : s16;"));
        CHECK(hlsl_has("ResourceDescriptorHeap[min(s24 >> 5, 995904u)]"));
    }
    {
        // Between a buffer descriptor's dword and a constant it selects a value: the dword's.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.sopc(SOPC_CMP_EQ_U32, 4, ZERO);
        a.sop2(SOP2_CSELECT_B32, 20, 10, ZERO);
        a.sop2(SOP2_ADD_U32, 21, 20, ZERO + 1);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("uint r0_ = scc ? g_descriptor_info.Load(shadow_at(s10)) : 0x00000000u;"));
    }
    {
        // An image descriptor selected against constants reads its dwords as values: no descriptor.
        Asm a = {};
        load_descriptors(a, false);
        a.sopc(SOPC_CMP_EQ_U32, 4, ZERO);
        for (u32 i = 0; i < 8; i += 2)
            a.sop2(SOP2_CSELECT_B64, 24 + i, 8 + i, ZERO);
        a.mimg(MIMG_LOAD, 4, 0, 24, 0, 0x1);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("resource not from a descriptor table (written at 0x14 by s_cselect_b64)"));
    }
    {
        // A descriptor on one path only says where it went.
        Asm a = {};
        load_descriptors(a, false);         // 0x00..0x08
        a.sopc(SOPC_CMP_EQ_U32, 4, ZERO);   // 0x10
        a.sopp(SOPP_CBRANCH_SCC0, 1);       // 0x14 -> 0x1C
        a.sop1(SOP1_MOV_B32, 8, ZERO);      // 0x18
        a.mimg(MIMG_LOAD, 4, 0, 8, 0, 0x1); // 0x1C
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has(
            "with an image descriptor changed after loading (joining at 0x1c: a descriptor at 0x14, "
            "a value at 0x18)"));
    }
    {
        // A compare that names its register as the destination doesn't write it.
        Asm a = {};
        a.sop1(SOP1_MOV_B32, 8, ZERO);      // 0x00
        a.sopk(SOPK_CMPK_LG_U32, 8, 0);     // 0x04
        a.mimg(MIMG_LOAD, 4, 0, 8, 0, 0x1); // 0x08
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("not from a descriptor table (written at 0x0 by s_mov_b32)"));
    }
    {
        // The first block is entered at the start and again by a loop.
        Asm a = {};
        a.mimg(MIMG_LOAD, 4, 0, 8, 0, 0x1); // 0x00
        a.sop1(SOP1_MOV_B32, 8, ZERO);      // 0x08
        a.sopp(SOPP_CBRANCH_SCC0, 0xFFFC);  // 0x0C -> 0x00
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("(joining at 0x0: the program's start, a value at 0xc)"));
    }
}

// --- descriptor shadow records -------------------------------------------------------------------------

#define RECORD_DWORDS (SHADER_SHADOW_RECORD_BYTES / 4)
#define KIND_DWORD    (SHADER_SHADOW_KIND_OFFSET / 4)

// What the runtime writes into the shadow for a slot, read back the way translated programs read it.
static void test_descriptor_shadow_records() {
    u8 slot[32];
    u32 storage[RECORD_DWORDS];
    u32* record = storage + SHADER_SHADOW_DATA_OFFSET / 4;
    // Console byte a follows the headers of all preceding slots and its own: dword j
    // of slot i's record.
    bool mapped = true;
    for (u32 i = 0; i < 3; i++)
        for (u32 j = 0; j < 8; j++) {
            u32 a = i * 32 + j * 4;
            mapped &= a + (a / 32 + 1) * 4 == i * SHADER_SHADOW_RECORD_BYTES + SHADER_SHADOW_DATA_OFFSET + j * 4;
        }
    CHECK(mapped);
    {
        // A raw view of 0x1234 bytes at 0x2_8000_0100, made through a view record: no stride, records count
        // bytes. The marker hides dwords 0-3, which come from the record; the title's own bytes after the
        // buffer descriptor stay as they are.
        u32 bits[8] = {};
        shadow_buffer_descriptor(0x280000100ull, 0, 0x1234, bits);
        u64 marker[2] = {DESCRIPTOR_MARKER_MAGIC | (u64)(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV |
                                                         SHADOW_VIEW_UAV << 8 | DESCRIPTOR_MARKER_RAW_VIEW |
                                                         DESCRIPTOR_MARKER_RECORD)
                                                       << 32,
                         0x1000};
        memcpy(slot, marker, 16);
        u32 title[4] = {0x45200000u, 0x44B40000u, 3, 4}; // 2560.0, 1440.0: data the title keeps there
        memcpy(slot + 16, title, 16);
        shadow_record(slot, bits, storage);
        u64 base = record[0] | (u64)(record[1] & 0xFFFF) << 32;
        CHECK(base == 0x280000100ull);
        CHECK(((record[1] >> 16) & 0x3FFF) == 0);
        CHECK(record[2] == 0x1234 && (record[2] & ~15u) != 0);
        CHECK(memcmp(record + 4, title, 16) == 0);
        CHECK(storage[KIND_DWORD] == SHADOW_VIEW_UAV);
        // The record gone: a null view's dwords 0-3, the title's bytes still after them.
        shadow_record(slot, nullptr, storage);
        CHECK(record[0] == 0 && record[1] == 0 && record[2] == 0 && record[3] == 0);
        CHECK(memcmp(record + 4, title, 16) == 0);
        CHECK(storage[KIND_DWORD] == SHADOW_VIEW_UAV);
    }
    {
        // A structured view of 100 elements of 24 bytes, rewritten the way compilers make a raw
        // descriptor of it: records times the stride, the stride cleared, the base kept.
        u32 bits[4];
        shadow_buffer_descriptor(0x7C9600040ull, 24, 100, bits);
        u32 stride = (bits[1] >> 16) & 0x3FFF;
        CHECK(stride == 24);
        CHECK(bits[2] * (stride > 1 ? stride : 1) == 2400);
        CHECK((bits[1] & 0xC000FFFFu) == 0x7);
        CHECK(bits[0] == 0xC9600040u);
    }
    {
        // A constant buffer view the title wrote: the descriptor is its own record, the title's bytes after
        // it too.
        u64 native[2] = {0x80B3FF00ull | NATIVE_CBV_STRIDE_BITS << 48, 64 | NATIVE_CBV_FORMAT_BITS << 32};
        memcpy(slot, native, 16);
        memset(slot + 16, 0xEE, 16);
        shadow_record(slot, nullptr, storage);
        CHECK(record[0] == 0x80B3FF00u && record[1] == 0x00100000u);
        CHECK(((record[1] >> 16) & 0x3FFF) == 16 && record[2] == 64);
        CHECK(record[4] == 0xEEEEEEEEu && record[7] == 0xEEEEEEEEu);
        // As every buffer view, and registered for GPU reads only (the mirror makes it reading).
        CHECK(storage[KIND_DWORD] == (SHADOW_VIEW_UAV | SHADER_SHADOW_READ_ONLY));
    }
    {
        // Direct native 16-byte raw and structured buffer views (bypassing ViewRecords): shadow_record
        // restores NATIVE_CBV_FORMAT_BITS in dword 3, preserves title tail bytes, computes bias, and sets
        // SHADER_SHADOW_READ_ONLY for SRVs (both tiled and window-routed) while leaving UAVs writable.
        u32 tail[4] = {0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u};
        memcpy(slot + 16, tail, 16);
        // Raw SRV (stride=0, bias=8)
        u64 raw_srv_q0 = 0x280000108ull;
        u64 raw_srv[2] = {raw_srv_q0,
                          0x1000ull |
                              ((u64)native_buffer_make_tag(raw_srv_q0, 0x1000u, NATIVE_BUF_KIND_SRV) << 32)};
        memcpy(slot, raw_srv, 16);
        shadow_record(slot, nullptr, storage);
        CHECK(record[0] == 0x80000108u && record[1] == 0x2u && record[2] == 0x1000u &&
              record[3] == (u32)NATIVE_CBV_FORMAT_BITS);
        CHECK(memcmp(record + 4, tail, 16) == 0);
        CHECK(storage[KIND_DWORD] ==
              (SHADOW_VIEW_UAV | (8u << SHADER_SHADOW_BIAS_SHIFT) | SHADER_SHADOW_READ_ONLY));
        // Structured SRV with reads_window (stride=24, bias=0)
        u64 struct_srv_q0 = 0x7C9600040ull | (24ull << 48);
        u64 struct_srv[2] = {
            struct_srv_q0,
            100ull | ((u64)native_buffer_make_tag(struct_srv_q0, 100u, NATIVE_BUF_KIND_SRV_WIN) << 32)};
        memcpy(slot, struct_srv, 16);
        shadow_record(slot, nullptr, storage);
        CHECK(record[0] == 0xC9600040u && ((record[1] >> 16) & 0x3FFFu) == 24u && record[2] == 100u &&
              record[3] == (u32)NATIVE_CBV_FORMAT_BITS);
        CHECK(memcmp(record + 4, tail, 16) == 0);
        CHECK(storage[KIND_DWORD] == (SHADOW_VIEW_UAV | SHADER_SHADOW_READ_ONLY));
        // Structured UAV (stride=16, bias=4, writable -> no SHADER_SHADOW_READ_ONLY)
        u64 struct_uav_q0 = 0x80B3FF04ull | (16ull << 48);
        u64 struct_uav[2] = {
            struct_uav_q0,
            32ull | ((u64)native_buffer_make_tag(struct_uav_q0, 32u, NATIVE_BUF_KIND_UAV) << 32)};
        memcpy(slot, struct_uav, 16);
        shadow_record(slot, nullptr, storage);
        CHECK(record[0] == 0x80B3FF04u && ((record[1] >> 16) & 0x3FFFu) == 16u && record[2] == 32u &&
              record[3] == (u32)NATIVE_CBV_FORMAT_BITS);
        CHECK(memcmp(record + 4, tail, 16) == 0);
        CHECK(storage[KIND_DWORD] == (SHADOW_VIEW_UAV | (4u << SHADER_SHADOW_BIAS_SHIFT)));
        // Negative integrity checks: partial overwrites of dwords 0..2 (e.g. title free-list nodes)
        // leaving word 3 intact must fail native_buffer_kind and pass through as raw data.
        u64 odd_q0 = 0x100007f1full | (16ull << 48);
        CHECK(native_buffer_kind(odd_q0, struct_uav[1]) == 0);
        u64 aligned_mut_q0 = 0x100007f18ull | (16ull << 48);
        CHECK(native_buffer_kind(aligned_mut_q0, struct_uav[1]) == 0);
        u64 mut_slot[2] = {aligned_mut_q0, struct_uav[1]};
        memcpy(slot, mut_slot, 16);
        shadow_record(slot, nullptr, storage);
        CHECK(record[0] == (u32)aligned_mut_q0 && record[1] == (u32)(aligned_mut_q0 >> 32) &&
              record[2] == (u32)struct_uav[1] && record[3] == (u32)(struct_uav[1] >> 32));
        CHECK(storage[KIND_DWORD] == SHADOW_VIEW_UAV);
        // Mutating records (word 2) while leaving word 3 intact must fail validation.
        u64 mut_recs_q1 = (struct_uav[1] & 0xFFFFFFFF00000000ull) | 64ull;
        CHECK(native_buffer_kind(struct_uav_q0, mut_recs_q1) == 0);
        // The kind is bound into the check hash: flipping only the kind bits (SRV -> UAV, SRV ->
        // SRV_WIN, UAV -> SRV) with q0 and records untouched must fail validation, not retag the view.
        CHECK(native_buffer_kind(raw_srv_q0, raw_srv[1]) == NATIVE_BUF_KIND_SRV);
        CHECK(native_buffer_kind(struct_srv_q0, struct_srv[1]) == NATIVE_BUF_KIND_SRV_WIN);
        CHECK(native_buffer_kind(struct_uav_q0, struct_uav[1]) == NATIVE_BUF_KIND_UAV);
        u32 tag_srv = native_buffer_make_tag(raw_srv_q0, 0x1000u, NATIVE_BUF_KIND_SRV);
        u32 tag_win = native_buffer_make_tag(raw_srv_q0, 0x1000u, NATIVE_BUF_KIND_SRV_WIN);
        u32 tag_uav = native_buffer_make_tag(raw_srv_q0, 0x1000u, NATIVE_BUF_KIND_UAV);
        CHECK(tag_srv != tag_win && tag_win != tag_uav && tag_srv != tag_uav);
        // Kind bits live at q1 bits 60..61. SRV(1) -> UAV(3) flips bit 61; SRV(1) -> SRV_WIN(2) and
        // UAV(3) -> SRV(1) flip both or bit 61 respectively; UAV(3) -> SRV_WIN(2) flips bit 60.
        u64 klo = 0x1000000000000000ull;
        u64 khi = 0x2000000000000000ull;
        CHECK(native_buffer_kind(raw_srv_q0, raw_srv[1] ^ khi) == 0);
        CHECK(native_buffer_kind(raw_srv_q0, raw_srv[1] ^ (klo | khi)) == 0);
        CHECK(native_buffer_kind(struct_uav_q0, struct_uav[1] ^ khi) == 0);
        CHECK(native_buffer_kind(struct_uav_q0, struct_uav[1] ^ klo) == 0);
        CHECK(native_buffer_kind(struct_srv_q0, struct_srv[1] ^ klo) == 0);
        u64 hi_bit = 0x100000000ull;
        for (u32 bit = 0; bit != 32u; bit++) {
            CHECK(native_buffer_kind(struct_uav_q0, struct_uav[1] ^ hi_bit) == 0);
            hi_bit *= 2;
        }


        u64 flipped_srv[2] = {raw_srv_q0, raw_srv[1] ^ khi};
        memcpy(slot, flipped_srv, 16);
        shadow_record(slot, nullptr, storage);
        CHECK(record[3] != (u32)NATIVE_CBV_FORMAT_BITS);
        // Non-zero bits 62..63 in q0 must fail validation even with a freshly computed tag.
        u64 bad_hi_q0 = raw_srv_q0 | (1ull << 62);
        u64 bad_hi_q1 =
            0x1000ull | ((u64)native_buffer_make_tag(bad_hi_q0, 0x1000u, NATIVE_BUF_KIND_SRV) << 32);
        CHECK(native_buffer_kind(bad_hi_q0, bad_hi_q1) == 0);
    }
    {
        // Memory never written as a descriptor (title data): its bytes as they are, with the kind of the
        // null raw view the mirror gives the slot.
        memset(slot, 0x5A, sizeof(slot));
        shadow_record(slot, nullptr, storage);
        bool verbatim = true;
        for (u32 i = 0; i < 8; i++)
            verbatim &= record[i] == 0x5A5A5A5Au;
        CHECK(verbatim);
        CHECK(storage[KIND_DWORD] == SHADOW_VIEW_UAV);
        // A marker of another heap type isn't one of this heap's views: data too.
        u64 sampler_marker[2] = {
            DESCRIPTOR_MARKER_MAGIC | (u64)(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER | DESCRIPTOR_MARKER_RECORD) << 32,
            0x1000};
        memcpy(slot, sampler_marker, 16);
        shadow_record(slot, nullptr, storage);
        CHECK(memcmp(record, slot, 32) == 0 && storage[KIND_DWORD] == SHADOW_VIEW_UAV);
    }
    {
        // An image view's slot: all eight dwords from its view record, whatever the slot holds after the
        // marker.
        u32 bits[8] = {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17};
        u64 marker[2] = {DESCRIPTOR_MARKER_MAGIC | (u64)(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV |
                                                         SHADOW_VIEW_SRV << 8 | DESCRIPTOR_MARKER_IMAGE |
                                                         DESCRIPTOR_MARKER_RECORD)
                                                       << 32,
                         0x1000};
        memcpy(slot, marker, 16);
        memset(slot + 16, 0xEE, 16);
        shadow_record(slot, bits, storage);
        CHECK(memcmp(record, bits, sizeof(bits)) == 0);
        CHECK(storage[KIND_DWORD] == SHADOW_VIEW_SRV);
        // The record gone: a null view's eight dwords.
        shadow_record(slot, nullptr, storage);
        bool zero = true;
        for (u32 i = 0; i < 8; i++)
            zero &= record[i] == 0;
        CHECK(zero && storage[KIND_DWORD] == SHADOW_VIEW_SRV);
    }
    {
        // An image view whose desktop format holds unsigned integers: the kind dword says so, so translated
        // loads and stores declare the view uint and move its texels' bits as they are. The record gone,
        // the null view is of a float format.
        u32 bits[8] = {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17};
        u32 type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | SHADOW_VIEW_UAV << 8 | DESCRIPTOR_MARKER_IMAGE |
                   DESCRIPTOR_MARKER_RECORD |
                   (u32)desktop_view_element(DXGI_FORMAT_R32_UINT) << DESCRIPTOR_MARKER_ELEMENT_SHIFT;
        u64 marker[2] = {DESCRIPTOR_MARKER_MAGIC | (u64)type << 32, 0x1000};
        memcpy(slot, marker, 16);
        shadow_record(slot, bits, storage);
        CHECK(storage[KIND_DWORD] == (SHADOW_VIEW_UAV | SHADOW_ELEMENT_UINT << SHADER_SHADOW_ELEMENT_SHIFT));
        shadow_record(slot, nullptr, storage);
        CHECK(storage[KIND_DWORD] == SHADOW_VIEW_UAV);
    }
    // The value types of desktop view formats: stencil planes are unsigned, packed and normalized formats
    // float.
    CHECK(desktop_view_element(DXGI_FORMAT_R32_UINT) == SHADOW_ELEMENT_UINT);
    CHECK(desktop_view_element(DXGI_FORMAT_R8G8B8A8_UINT) == SHADOW_ELEMENT_UINT);
    CHECK(desktop_view_element(DXGI_FORMAT_X24_TYPELESS_G8_UINT) == SHADOW_ELEMENT_UINT);
    CHECK(desktop_view_element(DXGI_FORMAT_R16_SINT) == SHADOW_ELEMENT_SINT);
    CHECK(desktop_view_element(DXGI_FORMAT_R32G32B32A32_SINT) == SHADOW_ELEMENT_SINT);
    CHECK(desktop_view_element(DXGI_FORMAT_R9G9B9E5_SHAREDEXP) == SHADOW_ELEMENT_FLOAT);
    CHECK(desktop_view_element(DXGI_FORMAT_R8G8B8A8_UNORM) == SHADOW_ELEMENT_FLOAT);
    CHECK(desktop_view_element(DXGI_FORMAT_R32_FLOAT) == SHADOW_ELEMENT_FLOAT);
}

// Desktop raw views start at the console descriptor's base rounded down to 16 bytes: a view covers the
// base's low bits first, and translated code adds them, which the shadow records next to the view's kind, to
// every offset into a heap buffer (SHADER_SHADOW_BIAS_SHIFT). Typed views start at their first element: no
// bias.
static void test_raw_view_bias() {
    u64 first = 0;
    u32 count = 0;
    // 100 bytes at a window offset 8 bytes past a 16-byte boundary: the view starts at the boundary and
    // ends where the bytes do.
    CHECK(raw_view_range(0x0E9AEE88ull, 100, &first, &count) == RAW_VIEW_FITS);
    CHECK(first == 0x0E9AEE80ull / 4 && count == (8 + 100) / 4);
    // Aligned: the bytes themselves.
    CHECK(raw_view_range(0x1000, 64, &first, &count) == RAW_VIEW_FITS && first == 0x400 && count == 16);
    // A tail short of a dword is a dword.
    CHECK(raw_view_range(0x1004, 6, &first, &count) == RAW_VIEW_FITS && first == 0x400 && count == 3);
    // Desktop views are of whole dwords.
    CHECK(raw_view_range(0x1002, 4, &first, &count) == RAW_VIEW_UNALIGNED);
    // The most dwords a view holds, and a range that needs more once its bias is added: cut there.
    CHECK(raw_view_range(0x10, 1ull << 29, &first, &count) == RAW_VIEW_FITS && count == 1u << 27);
    CHECK(raw_view_range(0x1C, (1ull << 29) - 8, &first, &count) == RAW_VIEW_CUT && first == 4 &&
          count == 1u << 27);

    // The record's bias: the base's low bits for raw views, ours and the constant buffer views the title
    // writes; none for typed views; the kind unchanged below it.
    u32 bits[4];
    u8 slot[32];
    u32 storage[RECORD_DWORDS];
    u32* record = storage + SHADER_SHADOW_DATA_OFFSET / 4;
    shadow_buffer_descriptor(0x8B1EF384ull, 0, 64, bits);
    u64 raw_marker[2] = {DESCRIPTOR_MARKER_MAGIC | (u64)(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV |
                                                         SHADOW_VIEW_UAV << 8 | DESCRIPTOR_MARKER_RAW_VIEW |
                                                         DESCRIPTOR_MARKER_RECORD)
                                                       << 32,
                         0x1000};
    memcpy(slot, raw_marker, 16);
    shadow_record(slot, bits, storage);
    CHECK(record[0] == 0x8B1EF384u);
    CHECK(storage[KIND_DWORD] == (SHADOW_VIEW_UAV | 4u << SHADER_SHADOW_BIAS_SHIFT));
    // Identical 4-byte strides and a non-16-byte-aligned base. Only the exact R32 integer UAVs take the
    // typed atomic path, and neither typed format has the raw view's 4-byte bias.
    shadow_buffer_descriptor(0x8B1EF384ull, 4, 16, bits);
    const struct {
        DXGI_FORMAT format;
        ShadowViewKind kind;
        ShadowElement element;
        bool r32;
    } cases[] = {{DXGI_FORMAT_R32_UINT, SHADOW_VIEW_UAV, SHADOW_ELEMENT_UINT, true},
                 {DXGI_FORMAT_R32_SINT, SHADOW_VIEW_UAV, SHADOW_ELEMENT_SINT, true},
                 {DXGI_FORMAT_R16G16_UINT, SHADOW_VIEW_UAV, SHADOW_ELEMENT_UINT, false},
                 {DXGI_FORMAT_R16G16_SINT, SHADOW_VIEW_UAV, SHADOW_ELEMENT_SINT, false},
                 {DXGI_FORMAT_R32_FLOAT, SHADOW_VIEW_UAV, SHADOW_ELEMENT_FLOAT, false},
                 {DXGI_FORMAT_R32_UINT, SHADOW_VIEW_SRV, SHADOW_ELEMENT_UINT, false}};
    for (const auto& c : cases) {
        u32 format = typed_buffer_marker_format(c.kind, c.format);
        CHECK(((format & DESCRIPTOR_MARKER_BUFFER_R32) != 0) == c.r32);
        u32 type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | c.kind << 8 | DESCRIPTOR_MARKER_RECORD | format;
        u64 typed_marker[2] = {DESCRIPTOR_MARKER_MAGIC | (u64)type << 32, 0x1000};
        memcpy(slot, typed_marker, 16);
        shadow_record(slot, bits, storage);
        CHECK(record[0] == 0x8B1EF384u);
        CHECK(storage[KIND_DWORD] == (c.kind | (u32)c.element << SHADER_SHADOW_ELEMENT_SHIFT |
                                     (c.r32 ? SHADER_SHADOW_BUFFER_R32 : 0u)));
        shadow_record(slot, nullptr, storage);
        CHECK(storage[KIND_DWORD] == (u32)c.kind); // copied marker whose record is gone
    }
    u64 native[2] = {0x80B3FF28ull | NATIVE_CBV_STRIDE_BITS << 48, 4 | NATIVE_CBV_FORMAT_BITS << 32};
    memcpy(slot, native, 16);
    memset(slot + 16, 0, 16);
    shadow_record(slot, nullptr, storage);
    CHECK(record[0] == 0x80B3FF28u);
    CHECK(storage[KIND_DWORD] ==
          (SHADOW_VIEW_UAV | 8u << SHADER_SHADOW_BIAS_SHIFT | SHADER_SHADOW_READ_ONLY));

    // Both front ends' heap buffer accesses (vector and scalar): the console offset clamped, the bias added.
    ShaderInfo info = compute_info();
    Asm a = {};
    load_buffer_descriptor(a, 0);
    a.mubuf_offen(MUBUF_LOAD_DWORD, 4, 0, 8);
    a.smem(SMEM_BUFFER_LOAD_DWORD, 20, 8, 16);
    a.end();
    CHECK(translate(a, info));
    CHECK(hlsl_has("uint a_ = min(0u * 0u + (v0 + 0x0u + 0x00000000u), 0x80000000u) + "
                   "((g_descriptor_info.Load(shadow_at(s8 & ~31u) - 4u) >> 8u) & 0xfu);"));
    CHECK(hlsl_has("uint o_ = (0x10u + 0u) & ~3u;"));
    CHECK(hlsl_has("uint n_ = d2_ * max(st_, 1u);"));
    CHECK(hlsl_has("uint a_ = min(o_, 0x80000000u) + "
                   "((g_descriptor_info.Load(shadow_at(s8 & ~31u) - 4u) >> 8u) & 0xfu);"));
    CHECK(hlsl_has("uint v0_ = o_ + 0u < n_ ? b_.Load(a_ + 0u) : 0u;"));
}

// Every kind of buffer view the title makes is an unordered access view on desktop; typed views made to read
// in formats the device can't load through one are unreadable (null views). The kind the title made still
// says whether GPU work writes the memory. Copies of a slot remake the view from the plan its marker keeps.
static void test_buffer_view_plans() {
    struct Case {
        ShadowViewKind made;
        bool typed, typed_uav_load;
        ShadowViewKind kind;
        bool gpu_writes;
    };
    static const Case k_cases[] = {
        {SHADOW_VIEW_SRV, false, false, SHADOW_VIEW_UAV, false}, // raw or structured, constant buffers
        {SHADOW_VIEW_UAV, false, false, SHADOW_VIEW_UAV, true},
        {SHADOW_VIEW_SRV, true, true, SHADOW_VIEW_UAV, false},  // typed, format loads through UAVs
        {SHADOW_VIEW_SRV, true, false, SHADOW_VIEW_UAV, false}, // typed, it doesn't: unreadable (a null view)
        {SHADOW_VIEW_UAV, true, false, SHADOW_VIEW_UAV, true},  // made to write: a UAV all the same
        {SHADOW_VIEW_UAV, true, true, SHADOW_VIEW_UAV, true},
    };
    for (u32 i = 0; i < ARRAY_COUNT(k_cases); i++) {
        const Case& c = k_cases[i];
        BufferViewPlan plan = buffer_view_plan(c.made, c.typed, c.typed_uav_load);
        CHECK(plan.kind == c.kind && plan.gpu_writes == c.gpu_writes);
        CHECK(plan.unreadable == (c.typed && !c.typed_uav_load && c.made == SHADOW_VIEW_SRV));
        // Through a slot marker's type word, with the other marker bits around it, and into the shadow.
        u32 other = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | DESCRIPTOR_MARKER_RECORD |
                    1u << DESCRIPTOR_MARKER_DIMENSION_SHIFT;
        u32 type_word = other | buffer_marker_plan_bits(plan);
        BufferViewPlan back = buffer_marker_plan(type_word);
        CHECK(back.kind == plan.kind && back.gpu_writes == plan.gpu_writes);
        CHECK((type_word & ~(0xFF00u | DESCRIPTOR_MARKER_READ_ONLY)) == other);
        u8 slot[32] = {};
        u64 marker[2] = {DESCRIPTOR_MARKER_MAGIC | (u64)type_word << 32, 0x1000};
        memcpy(slot, marker, 16);
        u32 storage[RECORD_DWORDS];
        shadow_record(slot, nullptr, storage);
        CHECK(storage[KIND_DWORD] == (u32)c.kind); // the record gone: a null view, nothing written through
        // With its record alive, views made to read are registered for GPU reads only.
        u32 bits[8] = {};
        shadow_buffer_descriptor(0x1000, 0, 64, bits);
        shadow_record(slot, bits, storage);
        CHECK(storage[KIND_DWORD] == ((u32)c.kind | (c.gpu_writes ? 0u : SHADER_SHADOW_READ_ONLY)));
    }
}

// An image descriptor's fields, read the way compiled programs compute a texture's size from them.
struct ImageFields {
    u64 address;
    u32 format, width, height, depth, base_level, last_level, type, first_slice, array_pitch, max_mip;
    u32 select[4];
    u32 swizzle_mode, border_swizzle;
    bool null; // programs take a descriptor whose dword 1 is zero for a null view
};

static ImageFields image_fields(const u32 d[8]) {
    ImageFields f;
    f.address = ((u64)d[0] | (u64)(d[1] & 0xFF) << 32) << 8;
    f.format = (d[1] >> 20) & 0x1FF;
    f.width = ((d[2] & 0x3FFF) << 2 | d[1] >> 30) + 1;
    f.height = ((d[2] >> 14) & 0xFFFF) + 1;
    for (u32 c = 0; c < 4; c++)
        f.select[c] = (d[3] >> (3 * c)) & 7;
    f.base_level = (d[3] >> 12) & 15;
    f.last_level = (d[3] >> 16) & 15;
    f.swizzle_mode = (d[3] >> 20) & 31;
    f.border_swizzle = (d[3] >> 25) & 7;
    f.type = d[3] >> 28;
    f.depth = (d[4] & 0x1FFF) + 1;
    f.first_slice = (d[4] >> 16) & 0x3FFF;
    f.array_pitch = d[5] & 15;
    f.max_mip = (d[5] >> 4) & 15;
    f.null = d[1] == 0;
    return f;
}

static D3D12_RESOURCE_DESC1 texture_desc(D3D12_RESOURCE_DIMENSION dimension, u64 width, u32 height, u32 depth,
                                         u32 mips, DXGI_FORMAT format) {
    D3D12_RESOURCE_DESC1 r = {};
    r.Dimension = dimension;
    r.Width = width;
    r.Height = height;
    r.DepthOrArraySize = (UINT16)depth;
    r.MipLevels = (UINT16)mips;
    r.Format = format;
    r.SampleDesc.Count = 1;
    return r;
}

// Image descriptors of texture views, as the console runtime makes them.
static void test_image_descriptors() {
    u32 d[8];
    {
        // A sampled 2D texture viewed from its third mip on: sizes of mip 0, the mips viewed, the
        // format's hardware number, the console's swizzle for sampled textures (4 KiB standard).
        D3D12_RESOURCE_DESC1 r = texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1920, 1080, 1, 11,
                                              DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
        D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
        v.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Texture2D.MostDetailedMip = 2;
        v.Texture2D.MipLevels = (UINT)-1;
        v.Texture2D.ResourceMinLODClamp = 1.5f;
        shadow_texture_srv(r, 0x345678900ull, v, 0, d);
        ImageFields f = image_fields(d);
        CHECK(f.address == 0x345678900ull && !f.null);
        CHECK(f.format == 0x82);
        CHECK(f.width == 1920 && f.height == 1080);
        CHECK(f.width >> f.base_level == 480);
        CHECK(f.base_level == 2 && f.last_level == 10 && f.max_mip == 10);
        CHECK(f.type == 9 && f.depth == 1 && f.first_slice == 0 && f.array_pitch == 0);
        CHECK(f.select[0] == 4 && f.select[1] == 5 && f.select[2] == 6 && f.select[3] == 7);
        CHECK(f.swizzle_mode == 5 && f.border_swizzle == 0);
        CHECK(((d[1] >> 8) & 0xFFF) == 0x180); // the minimum LOD, 4.8 fixed point
        CHECK((d[2] >> 31) == 1 && d[6] == 0 && d[7] == 0);
    }
    {
        // Blue in the low bits takes the channels swizzled; a view's own mapping picks among them.
        D3D12_RESOURCE_DESC1 r =
            texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 1, 1, DXGI_FORMAT_B8G8R8A8_UNORM);
        D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Texture2D.MipLevels = 1;
        shadow_texture_srv(r, 0x100000, v, 0, d);
        ImageFields f = image_fields(d);
        CHECK(f.format == 56);
        CHECK(f.select[0] == 6 && f.select[1] == 5 && f.select[2] == 4 && f.select[3] == 7);
        CHECK(f.border_swizzle == 4);
        v.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        v.Shader4ComponentMapping =
            D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_2,
                                                    D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0,
                                                    D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_0,
                                                    D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1);
        shadow_texture_srv(r, 0x100000, v, 0, d);
        f = image_fields(d);
        CHECK(f.select[0] == 4 && f.select[1] == 0 && f.select[2] == 6 && f.select[3] == 1);
    }
    {
        // A 1x1 texture still reads as a view (its format is in dword 1); a format without a hardware
        // number the title names itself is taken as it is.
        D3D12_RESOURCE_DESC1 r =
            texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1, 1, 1, 1, DXGI_FORMAT_R8_UNORM);
        D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Texture2D.MipLevels = 1;
        shadow_texture_srv(r, 0, v, 0, d);
        CHECK(!image_fields(d).null && image_fields(d).format == 1 && image_fields(d).width == 1);
        CHECK(image_fields(d).select[1] == 0 && image_fields(d).select[3] == 1);
        shadow_texture_srv(r, 0, v, 0x1C0, d);
        CHECK(image_fields(d).format == 0x1C0);
    }
    {
        // A 3D texture sampled whole: depth of mip 0, scaled by the base level where programs need it.
        D3D12_RESOURCE_DESC1 r =
            texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 64, 64, 32, 0, DXGI_FORMAT_R16G16B16A16_FLOAT);
        D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Texture3D.MostDetailedMip = 1;
        v.Texture3D.MipLevels = (UINT)-1;
        shadow_texture_srv(r, 0x200000, v, 0, d);
        ImageFields f = image_fields(d);
        CHECK(f.type == 10 && f.format == 71);
        CHECK(f.depth == 32 && f.array_pitch == 0 && f.first_slice == 0);
        CHECK(f.base_level == 1 && f.last_level == 6 && f.max_mip == 6); // a full chain of 64: 7 mips
    }
    {
        // A 3D unordered access view of one mip's slices from the fifth: the slice range, which
        // programs size as depth - first slice.
        D3D12_RESOURCE_DESC1 r =
            texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 64, 64, 32, 3, DXGI_FORMAT_R32_FLOAT);
        r.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        D3D12_UNORDERED_ACCESS_VIEW_DESC v = {};
        v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
        v.Texture3D.MipSlice = 1;
        v.Texture3D.FirstWSlice = 4;
        v.Texture3D.WSize = (UINT)-1;
        shadow_texture_uav(r, 0x200000, v, d);
        ImageFields f = image_fields(d);
        CHECK(f.type == 10 && f.format == 22);
        CHECK(f.array_pitch == 1 && f.first_slice == 4 && f.depth - f.first_slice == 12);
        CHECK(f.base_level == 1 && f.last_level == 1 && f.max_mip == 2);
        // A mip deeper than the volume halves: one slice, not a range running past the end.
        r.MipLevels = 7;
        v.Texture3D.MipSlice = 6;
        v.Texture3D.FirstWSlice = 0;
        shadow_texture_uav(r, 0x200000, v, d);
        f = image_fields(d);
        CHECK(f.first_slice == 0 && f.depth == 1);
        CHECK(f.base_level == 6 && f.last_level == 6 && f.max_mip == 6);
    }
    {
        // Arrays and cubes: the slices viewed, the last one in the depth field.
        D3D12_RESOURCE_DESC1 r =
            texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 128, 128, 24, 1, DXGI_FORMAT_BC7_UNORM);
        D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.TextureCubeArray.MipLevels = 1;
        v.TextureCubeArray.First2DArrayFace = 6;
        v.TextureCubeArray.NumCubes = 2;
        shadow_texture_srv(r, 0x200000, v, 0, d);
        ImageFields f = image_fields(d);
        CHECK(f.type == 11 && f.format == 0xB5);
        CHECK(f.first_slice == 6 && f.depth == 18); // faces 6..17
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Texture2DArray.MostDetailedMip = 0;
        v.Texture2DArray.MipLevels = 1;
        v.Texture2DArray.FirstArraySlice = 3;
        v.Texture2DArray.ArraySize = (UINT)-1;
        shadow_texture_srv(r, 0x200000, v, 0, d);
        f = image_fields(d);
        CHECK(f.type == 13 && f.first_slice == 3 && f.depth == 24 && f.depth - f.first_slice == 21);
    }
    {
        // Multisampled: log2 of the sample count where mips would be; render targets' swizzle.
        D3D12_RESOURCE_DESC1 r =
            texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 3840, 2160, 1, 1, DXGI_FORMAT_R11G11B10_FLOAT);
        r.SampleDesc.Count = 4;
        r.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        shadow_texture_srv(r, 0x200000, v, 0, d);
        ImageFields f = image_fields(d);
        CHECK(f.type == 14 && f.format == 36);
        CHECK(f.base_level == 0 && f.last_level == 2 && f.max_mip == 2);
        CHECK(f.swizzle_mode == 27); // 64 KiB render target, XOR
        CHECK(f.select[3] == 1);     // no alpha: one
    }
    {
        // Xbox One's image descriptors: the console library's own for whole textures, but for the bank
        // arrangement (dword 4, bits 27-31).
        CHECK(console_layout_init(CONSOLE_ONE_X));
        D3D12_RESOURCE_DESC1 r =
            texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 300, 200, 6, 0, DXGI_FORMAT_BC7_UNORM);
        D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Texture2DArray.MipLevels = v.Texture2DArray.ArraySize = (UINT)-1;
        const u32 array[8] = {0, 0x02900000, 0x4031c12b, 0xdad80fac, 0x003fe005, 0x0000a000};
        shadow_texture_srv(r, 0, v, 0, d);
        CHECK(memcmp(d, array, sizeof(d)) == 0);
        r = texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 100, 60, 33, 3, DXGI_FORMAT_R16G16B16A16_FLOAT);
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        v.Texture3D = {0, (UINT)-1, 0.0f};
        const u32 volume[8] = {0, 0x1cc00000, 0x400ec063, 0xaad20fac, 0x000fe020};
        shadow_texture_srv(r, 0, v, 0, d);
        CHECK(memcmp(d, volume, sizeof(d)) == 0);
        // Depth starts after its metadata.
        r = texture_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1920, 1080, 1, 1, DXGI_FORMAT_D32_FLOAT);
        r.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        v.Texture2D = {0, 1, 0, 0.0f};
        shadow_texture_srv(r, 0, v, 0, d);
        CHECK(d[0] == 0x280 && d[1] == 0x1c400000 && d[2] == 0x010dc77f && (d[4] & 0x07ffffff) == 0x00ffe000);
        CHECK(console_layout_init(CONSOLE_SERIES_X));
    }
}

// --- wave64 programs ------------------------------------------------------------------------------------

// Whether the HLSL tests EXEC as one lane per thread does. Wave64 compute programs have no EXEC: a test
// per half (EXEC0, EXEC1), so that an emission site written for one lane fails to compile.
static bool hlsl_tests_one_exec() {
    return hlsl_has("(EXEC)") || hlsl_has("(EXEC ") || hlsl_has("(EXEC &&");
}

// Two console lanes per desktop thread: every per-lane emission names each half's registers and tests its
// half's EXEC, including shadow reads, image atomics and gathers at a mip.
static void test_wave64_emission() {
    ShaderInfo info = compute_info();
    info.wave_size = 64;
    {
        // A loaded descriptor dword in a vector register read as a value.
        Asm a = {};
        load_buffer_descriptor(a, 0);
        a.vop1(VOP1_MOV_B32, 6, 10);
        a.vop2(VOP2_ADD_NC_U32, 7, V0 + 6, 0);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("g_descriptor_info.Load(shadow_at(EXEC0 ? v6_0 : 0u))"));
        CHECK(hlsl_has("g_descriptor_info.Load(shadow_at(EXEC1 ? v6_1 : 0u))"));
        CHECK(!hlsl_tests_one_exec());
    }
    {
        // An image atomic with the old value back.
        Asm a = {};
        load_descriptors(a, false);
        a.mimg_full(MIMG_ATOMIC_UMAX, 4, 0, 8, 0, 0x1, 1, true);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("uint2 at_ = uint2(v0_0, v1_0);"));
        CHECK(hlsl_has("uint2 at_ = uint2(v0_1, v1_1);"));
        CHECK(hlsl_has("if (EXEC0) InterlockedMax(tex_[at_], v4_0, o_);"));
        CHECK(hlsl_has("v4_1 = select(EXEC1, (uint)o_, v4_1);"));
        CHECK(!hlsl_tests_one_exec());
    }
    {
        // A gather at an explicit LOD from a heap sampler.
        Asm a = {};
        load_descriptors(a, true);
        a.mimg_full(MIMG_GATHER4_L, 4, 0, 8, 16, 0x1, 1, false);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("float l_ = asfloat(v2_0);"));
        CHECK(hlsl_has("float l_ = asfloat(v2_1);"));
        CHECK(hlsl_has("float2 b_ = floor(float2(asfloat(v0_1), asfloat(v1_1)) * sz_ - 0.5f)"));
        CHECK(!hlsl_tests_one_exec());
    }
}

// --- 16-bit interpolation ------------------------------------------------------------------------------

// A pixel shader with perspective center barycentrics (v0 = I, v1 = J).
static ShaderInfo pixel_info() {
    ShaderInfo info = {};
    info.stage = SHADER_PIXEL;
    info.resource_heap_sgpr = NO_HEAP_SGPR;
    info.sampler_heap_sgpr = NO_HEAP_SGPR;
    info.ps_input_addr = 1u << 1;
    return info;
}

static void put_words(Asm& a, const u32* w, u32 count) {
    for (u32 i = 0; i < count; i++)
        a.put(w[i]);
}

// v_readlane_b32 in a wave64 pixel shader (no exact lanes): a low lane is the desktop lane; an upper one
// only a reduction's result (shader_graphics_test draws one), a lane chosen at run time neither, unless it
// was found in a mask: then it is read by a reduction (see ti_read_uniform_lane).
static void test_wave64_lane_reads() {
    ShaderInfo info = pixel_info();
    {
        Asm a = {};
        a.vop3(VOP3_READLANE, 4, V0 + 2, ZERO + 3);
        a.vop1(VOP1_MOV_B32, 3, 4);
        a.end();
        CHECK(translate(a, info));
        CHECK(hlsl_has("WaveReadLaneAt(v2, 3u)"));
    }
    {
        Asm a = {};
        a.vop3(VOP3_READLANE, 4, V0 + 2, ZERO + 40);
        a.vop1(VOP1_MOV_B32, 3, 4);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("v_readlane_b32 of lane 40 in a wave64 program at 0x0: not a reduction's result"));
    }
    {
        Asm a = {};
        a.vop3(VOP3_READLANE, 4, V0 + 2, 5);
        a.vop1(VOP1_MOV_B32, 3, 4);
        a.end();
        CHECK(!translate(a, info));
        CHECK(error_has("v_readlane_b32 of a lane chosen at run time in a wave64 program at 0x0"));
    }
    {
        static const u32 k_program[] = {
            0x7d8a0480,             // v_cmp_ne_u32 vcc, 0, v2
            0xbe84146a,             // s_ff1_i32_b64 s4, vcc
            0xd7600004, 0x00000902, // v_readlane_b32 s4, v2, s4
            0x7e060204,             // v_mov_b32 v3, s4
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_program, ARRAY_COUNT(k_program));
        CHECK(translate(a, info));
        CHECK(hlsl_has("WaveActiveBitOr(WaveGetLaneIndex() == (s4 & (WaveGetLaneCount() - 1u)) ? v2 : 0u)"));
        CHECK(!hlsl_has("WaveReadLaneAt"));
    }
}

// A copy of J interpolates as J where it is the copy that reaches the interpolation, though lanes that
// skip it (the if before an else) reuse its register on the way there; not where only other values do.
static void test_copied_barycentrics() {
    ShaderInfo info = pixel_info();
    {
        static const u32 k_program[] = {
            0x7e0e0301,             // v_mov_b32 v7, v1
            0xbf880001,             // s_cbranch_execz 1
            0x200e0801,             // v_max_f32 v7, s1, v4
            0xc8080700,             // v_interp_p1_f32 v2, v0, attr1.w
            0xc8090707,             // v_interp_p2_f32 v2, v7, attr1.w
            0xf800180f, 0x07070202, // exp mrt0, v2, v2, v7, v7 done vm
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_program, ARRAY_COUNT(k_program));
        CHECK(translate(a, info));
        CHECK(g_out.ps_attribute_mask == 1u << 1);
    }
    {
        static const u32 k_program[] = {
            0x7e0e0301,             // v_mov_b32 v7, v1
            0x200e0801,             // v_max_f32 v7, s1, v4
            0xc8080700,             // v_interp_p1_f32 v2, v0, attr1.w
            0xc8090707,             // v_interp_p2_f32 v2, v7, attr1.w
            0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_program, ARRAY_COUNT(k_program));
        CHECK(!translate(a, info));
        CHECK(error_has("interpolation with unknown barycentrics v7"));
    }
}

// Attributes holding two 16-bit values per dword: each half is interpolated from the vertices' values
// (the attribute is declared flat), next to an attribute interpolated as 32-bit floats as declared.
static void test_half_interpolation() {
    static const u32 k_program[] = {
        0xd7420002, 0x02020043, // v_interp_p1ll_f16 v2, v0, attr3.y
        0xd75a0002, 0x040a0243, // v_interp_p2_f16 v2, v1, attr3.y, v2
        0xd7420003, 0x02020143, // v_interp_p1ll_f16 v3, v0, attr3.y high
        0xd75a8003, 0x040e0343, // v_interp_p2_f16 v3, v1, attr3.y, v3 high clamp
        0xc8101000,             // v_interp_p1_f32 v4, v0, attr4.x
        0xc8111001,             // v_interp_p2_f32 v4, v1, attr4.x
        0xf800180f, 0x04040302, // exp mrt0, v2, v3, v4, v4 done vm
        0xbf810000,             // s_endpgm
    };
    ShaderInfo info = pixel_info();
    {
        Asm a = {};
        put_words(a, k_program, ARRAY_COUNT(k_program));
        CHECK(translate(a, info));
        CHECK(g_out.ps_attribute_mask == ((1u << 3) | (1u << 4)));
        CHECK(g_out.ps_mixed_mask == 1u << 3);
        CHECK(hlsl_has("    nointerpolation float4 p3 : P3;"));
        CHECK(hlsl_has("    float4 p4 : P4;"));
        CHECK(hlsl_has("    float3 barycentrics : SV_Barycentrics;"));
        CHECK(
            hlsl_has("#define attr3_center_half(c, s) ("
                     "f16tof32(asuint(GetAttributeAtVertex(input.p3, 0).c) >> s) * input.barycentrics.x + "));
        CHECK(hlsl_has("#define attr4_center input.p4"));
        // The low half written, the high half kept; the clamp saturates.
        CHECK(hlsl_has("((v2 & 0xffff0000u) | f16_rne(attr3_center_half(y, 0)))"));
        CHECK(hlsl_has("((v3 & 0xffff0000u) | f16_rne(saturate(attr3_center_half(y, 16))))"));
        CHECK(hlsl_has("asuint(attr4_center.x)"));
    }
    {
        // The decoder takes the attribute from the src0 field.
        RdnaInst in;
        CHECK(rdna_decode(k_program, ARRAY_COUNT(k_program), 0x18, &in));
        CHECK(in.op == OP_V_INTERP_P2_F16 && in.attr == 3 && in.attr_chan == 1 && in.attr_high && in.clamp);
        CHECK(in.num_src == 2 && in.src[0].kind == OPND_VGPR && in.src[0].reg == 1 && in.src[1].reg == 3);
        char text[128];
        rdna_disassemble(in, text, sizeof(text));
        CHECK(strstr(text, "v3, v1, attr3.y, v3 high clamp") != nullptr);
    }
    {
        // P0 from a VGPR (16-bank LDS) is not folded into the second step.
        static const u32 k_p1lv[] = {
            0xd7430002, 0x04160043, // v_interp_p1lv_f16 v2, v0, attr3.y, v5
            0xd75a0002, 0x040a0243, // v_interp_p2_f16 v2, v1, attr3.y, v2
            0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_p1lv, ARRAY_COUNT(k_p1lv));
        CHECK(!translate(a, info));
        CHECK(error_has("v_interp_p1lv_f16"));
    }
    {
        // A negated J changes the arithmetic the desktop interpolation does.
        static const u32 k_negated[] = {
            0xd7420002, 0x02020043, // v_interp_p1ll_f16 v2, v0, attr3.y
            0xd75a0002, 0x440a0243, // v_interp_p2_f16 v2, -v1, attr3.y, v2
            0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_negated, ARRAY_COUNT(k_negated));
        CHECK(!translate(a, info));
        CHECK(error_has("source modifiers"));
    }
    {
        // The second step's output modifier and clamp apply before rounding to 16 bits; op_sel bit 3
        // writes the high half and keeps the low one; op_sel bits 0-2 select nothing (no 16-bit sources).
        static const u32 k_modified[] = {
            0xd7420002, 0x02020043, // v_interp_p1ll_f16 v2, v0, attr3.y
            0xd75a4002, 0x0c0a0243, // v_interp_p2_f16 v2, v1, attr3.y, v2 op_sel:[0,0,0,1] mul:2
            0xd7420003, 0x02020143, // v_interp_p1ll_f16 v3, v0, attr3.y high
            0xd75af803, 0x1c0e0343, // v_interp_p2_f16 v3, v1, attr3.y, v3 high op_sel:[1,1,1,1] clamp div:2
            0xf800180f, 0x03030202, // exp mrt0, v2, v2, v3, v3 done vm
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_modified, ARRAY_COUNT(k_modified));
        CHECK(translate(a, info));
        CHECK(hlsl_has("((v2 & 0xffffu) | (f16_rne((attr3_center_half(y, 0) * 2.0f)) << 16))"));
        CHECK(hlsl_has("((v3 & 0xffffu) | (f16_rne(saturate((attr3_center_half(y, 16) * 0.5f))) << 16))"));
        RdnaInst in;
        char text[128];
        CHECK(rdna_decode(k_modified, ARRAY_COUNT(k_modified), 0x08, &in));
        CHECK(in.op == OP_V_INTERP_P2_F16 && in.op_sel == 8 && in.omod == 1 && !in.clamp);
        rdna_disassemble(in, text, sizeof(text));
        CHECK(strstr(text, "v2, v1, attr3.y, v2 op_sel:[0,0,0,1] mul:2") != nullptr);
        CHECK(rdna_decode(k_modified, ARRAY_COUNT(k_modified), 0x18, &in));
        CHECK(in.op_sel == 15 && in.omod == 3 && in.clamp && in.attr_high);
        CHECK(in.src[0].reg == 1 && in.src[1].reg == 3 && !in.src[0].neg && !in.src[1].neg);
        rdna_disassemble(in, text, sizeof(text));
        CHECK(strstr(text, "v3, v1, attr3.y, v3 high op_sel:[1,1,1,1] clamp div:2") != nullptr);
    }
    {
        // The first step's f32 result is folded into the second: an output modifier on it still fails.
        static const u32 k_p1_omod[] = {
            0xd7420002, 0x0a020043, // v_interp_p1ll_f16 v2, v0, attr3.y mul:2
            0xd75a0002, 0x040a0243, // v_interp_p2_f16 v2, v1, attr3.y, v2
            0xf800180f, 0x02020202, // exp mrt0, v2, v2, v2, v2 done vm
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_p1_omod, ARRAY_COUNT(k_p1_omod));
        CHECK(!translate(a, info));
        CHECK(error_has("v_interp_p1ll_f16 with an output modifier"));
    }
}

// --- spill VGPRs with other uses ---------------------------------------------------------------------

// A wave64 pixel shader (lanes are not exact: lane writes and reads must be spills) whose spill VGPRs
// also hold ordinary values before the first spill (v2) or after the last reload (v4).
static void test_spills_apart() {
    ShaderInfo info = pixel_info();
    {
        static const u32 k_program[] = {
            0xbe8403f2,             // s_mov_b32 s4, 1.0
            0xc8080000,             // v_interp_p1_f32 v2, v0, attr0.x
            0xc8090001,             // v_interp_p2_f32 v2, v1, attr0.x
            0x7e060302,             // v_mov_b32 v3, v2
            0xd7610002, 0x02010a04, // v_writelane_b32 v2, s4, 5
            0xd7610004, 0x02010e04, // v_writelane_b32 v4, s4, 7
            0xd7600005, 0x02010b02, // v_readlane_b32 s5, v2, 5
            0xd7600006, 0x02010f04, // v_readlane_b32 s6, v4, 7
            0x7e080205,             // v_mov_b32 v4, s5
            0x060a0806,             // v_add_f32 v5, s6, v4
            0xf800180f, 0x05050403, // exp mrt0, v3, v4, v5, v5 done vm
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_program, ARRAY_COUNT(k_program));
        CHECK(translate(a, info));
        CHECK(hlsl_has("spill0_5 = s4;"));
        CHECK(hlsl_has("spill1_7 = s4;"));
        CHECK(hlsl_has("s5 = spill0_5;"));
        CHECK(hlsl_has("s6 = spill1_7;"));
        CHECK(hlsl_has("v3 = v2;"));
    }
    {
        // Lanes a v_writelane_b32 wrote read as an ordinary value: not a spill.
        static const u32 k_program[] = {
            0xbe8403f2,             // s_mov_b32 s4, 1.0
            0xd7610006, 0x02010604, // v_writelane_b32 v6, s4, 3
            0x7e0e0306,             // v_mov_b32 v7, v6
            0xf800180f, 0x07070707, // exp mrt0, v7, v7, v7, v7 done vm
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_program, ARRAY_COUNT(k_program));
        CHECK(!translate(a, info));
        CHECK(error_has("v_writelane_b32 in a wave64 program"));
    }
    {
        // Sixteen registers (all slots) only lane accesses touch, and v10, a lower one with an ordinary
        // value before its spill: the sixteen keep the slots (v35 the last), v10 goes without.
        Asm a = {};
        a.put(0xbe840387); // s_mov_b32 s4, 7
        a.put(0x7e140300); // v_mov_b32 v10, v0
        a.put(0x7e16030a); // v_mov_b32 v11, v10
        a.put(0xd761000a); // v_writelane_b32 v10, s4, 3
        a.put(0x02010604);
        for (u32 r = 20; r < 36; r++) {
            a.put(0xd7610000 | r); // v_writelane_b32 v<r>, s4, 3
            a.put(0x02010604);
        }
        a.put(0xd7600005); // v_readlane_b32 s5, v10, 3
        a.put(0x0201070a);
        for (u32 r = 20; r < 36; r++) {
            a.put(0xd7600005); // v_readlane_b32 s5, v<r>, 3
            a.put(0x02010700 | r);
        }
        a.put(0x7e180205); // v_mov_b32 v12, s5
        a.put(0xbf810000); // s_endpgm
        ShaderInfo cs = compute_info();
        cs.wave_size = 64;
        CHECK(translate(a, cs));
        CHECK(hlsl_has("spill15_3 = s4;"));
        CHECK(hlsl_has("s5 = spill15_3;"));
        CHECK(hlsl_has("s5 = WaveReadLaneAt(v10_0, 3u);")); // compute: an exact lane read instead
        CHECK(!hlsl_has("WaveReadLaneAt(v35_0"));
    }
    {
        // A spill VGPR reused after its reloads for an ordinary value whose last lane a v_readlane_b32
        // reads (as a wave reduction's result is read): the register keeps its slot, the reload reads the
        // spill's variable and the lane read the value.
        static const u32 k_program[] = {
            0xbe840387,             // s_mov_b32 s4, 7
            0xd7610002, 0x02010a04, // v_writelane_b32 v2, s4, 5
            0xd7600005, 0x02010b02, // v_readlane_b32 s5, v2, 5
            0x7e040300,             // v_mov_b32 v2, v0
            0xd7600006, 0x02013f02, // v_readlane_b32 s6, v2, 31 (lane 63 in wave64)
            0x7e060205,             // v_mov_b32 v3, s5
            0x7e080206,             // v_mov_b32 v4, s6
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_program, ARRAY_COUNT(k_program));
        ShaderInfo cs = compute_info();
        cs.wave_size = 32;
        CHECK(translate(a, cs));
        CHECK(hlsl_has("spill0_5 = s4;"));
        CHECK(hlsl_has("s5 = spill0_5;"));
        CHECK(hlsl_has("s6 = WaveReadLaneAt(v2"));
        CHECK(!hlsl_has("spill0_31"));
        // Wave64: lane 31 of the second half.
        Asm b = {};
        put_words(b, k_program, ARRAY_COUNT(k_program));
        b.w[7] = 0x02017f02; // v_readlane_b32 s6, v2, 63
        cs.wave_size = 64;
        CHECK(translate(b, cs));
        CHECK(hlsl_has("s5 = spill0_5;"));
        CHECK(hlsl_has("s6 = WaveReadLaneAt(v2_1, 31u);"));
        CHECK(!hlsl_has("spill0_63"));
    }
    {
        // A reload that the spill reaches on one path and an ordinary write on the other: the uses mix,
        // the register gets no slot (lane accesses read and write the register itself).
        static const u32 k_program[] = {
            0xbe840387,             // s_mov_b32 s4, 7
            0xd7610002, 0x02010a04, // v_writelane_b32 v2, s4, 5
            0xbf068000,             // s_cmp_eq_u32 s0, 0
            0xbf850001,             // s_cbranch_scc1 1 (over the v_mov)
            0x7e040300,             // v_mov_b32 v2, v0
            0xd7600005, 0x02010b02, // v_readlane_b32 s5, v2, 5
            0x7e060205,             // v_mov_b32 v3, s5
            0xbf810000,             // s_endpgm
        };
        Asm a = {};
        put_words(a, k_program, ARRAY_COUNT(k_program));
        ShaderInfo cs = compute_info();
        cs.wave_size = 32;
        CHECK(translate(a, cs));
        CHECK(!hlsl_has("spill0_5"));
        CHECK(hlsl_has("s5 = WaveReadLaneAt(v2"));
    }
}

// --- LDS ---------------------------------------------------------------------------------------------

// Console groups may allocate up to 64 KiB of LDS, desktop ones 32 KiB.
static void test_lds_size() {
    static const u32 k_program[] = {
        0x7e020280, // v_mov_b32 v1, 0
        0xd8340000,
        0x00000001, // ds_write_b32 v1, v0
        0xbf810000, // s_endpgm
    };
    ShaderInfo info = compute_info();
    Asm a = {};
    put_words(a, k_program, ARRAY_COUNT(k_program));
    info.lds_bytes = 32768;
    CHECK(translate(a, info));
    CHECK(hlsl_has("groupshared uint g_lds[8192];"));
    info.lds_bytes = 65536;
    CHECK(!translate(a, info));
    CHECK(error_has("65536 bytes of LDS"));
    {
        // Permutes alone use no LDS memory: a program that allocates none (the size 0 the default
        // stands in for) translates, and its waves count themselves in a variable of their own.
        static const u32 k_permute[] = {
            0x34020082,             // v_lshlrev_b32 v1, 2, v0
            0xdacc0000, 0x02000001, // ds_bpermute_b32 v2, v1, v0
            0xbf8cc07f,             // s_waitcnt lgkmcnt(0)
            0x7e060302,             // v_mov_b32 v3, v2
            0xbf810000,             // s_endpgm
        };
        ShaderInfo permute = compute_info();
        permute.threads[0] = 128;
        Asm b = {};
        put_words(b, k_permute, ARRAY_COUNT(k_permute));
        CHECK(translate(b, permute));
        CHECK(!hlsl_has("g_lds"));
        CHECK(hlsl_has("groupshared uint g_wave_counter;"));
    }
}

// --- vertex outputs and system SGPRs -----------------------------------------------------------------

// A vertex shader exporting a position made of s8 (user data), pos1 with one component from s0 (a
// console system SGPR) and a parameter.
static const u32 k_clip_vs[] = {
    0x7e020200,             // v_mov_b32 v1, s0
    0x7e040208,             // v_mov_b32 v2, s8
    0xf80000cf, 0x02020202, // exp pos0, v2, v2, v2, v2
    0xf80008d1, 0x00000001, // exp pos1, v1, off, off, off done
    0xf800020f, 0x02020202, // exp param0, v2, v2, v2, v2
    0xbf810000,             // s_endpgm
};

static ShaderInfo vertex_info(u32 vs_out_cntl) {
    ShaderInfo info = {};
    info.stage = SHADER_VERTEX;
    info.user_sgprs = 9;
    info.resource_heap_sgpr = NO_HEAP_SGPR;
    info.sampler_heap_sgpr = NO_HEAP_SGPR;
    info.vs_out_cntl = vs_out_cntl;
    return info;
}

// Writes v1 to every component of pos1 and pos2.
static const u32 k_two_distance_vectors_vs[] = {
    0x7e020200,             // v_mov_b32 v1, s0
    0x7e040208,             // v_mov_b32 v2, s8
    0xf80000cf, 0x02020202, // exp pos0, v2, v2, v2, v2
    0xf80000df, 0x01010101, // exp pos1, v1, v1, v1, v1
    0xf80008ef, 0x01010101, // exp pos2, v1, v1, v1, v1 done
    0xf800020f, 0x02020202, // exp param0, v2, v2, v2, v2
    0xbf810000,             // s_endpgm
};

static bool translate_two_vectors_vs(u32 vs_out_cntl) {
    Asm a = {};
    put_words(a, k_two_distance_vectors_vs, ARRAY_COUNT(k_two_distance_vectors_vs));
    return translate(a, vertex_info(vs_out_cntl));
}

static bool translate_clip_vs(u32 vs_out_cntl) {
    Asm a = {};
    put_words(a, k_clip_vs, ARRAY_COUNT(k_clip_vs));
    return translate(a, vertex_info(vs_out_cntl));
}

// PA_CL_VS_OUT_CNTL decides what position exports after pos0 hold: clip distances, cull distances,
// the misc vector, or nothing.
static void test_clip_distances() {
    // Distances 0 and 1 clip; the export writes distance 0 only, distance 1 is written as 0 (unused
    // outputs aren't zero everywhere).
    CHECK(translate_clip_vs(0x01400303));
    CHECK(hlsl_has("    float2 clip0 : SV_ClipDistance0;\n"));
    CHECK(hlsl_has("output.clip0.x = asfloat(v1);"));
    CHECK(hlsl_has("output.clip0.y = 0.0f;"));
    CHECK(!hlsl_has("SV_CullDistance"));
    // Graphics system SGPRs read as 0; user data from the root constants.
    CHECK(hlsl_has("    uint s0 = 0u;\n"));
    CHECK(hlsl_has("    uint s8 = g_user[2].x;\n"));
    // One clip distance.
    CHECK(translate_clip_vs(0x01400101));
    CHECK(g_out.dropped_position_exports == 0);
    CHECK(hlsl_has("    float clip0 : SV_ClipDistance0;\n"));
    CHECK(hlsl_has("output.clip0.x = asfloat(v1);"));
    CHECK(!hlsl_has("output.clip0.y"));
    // Distance 0 clips, distance 1 only culls: the cull array starts at distance 1.
    CHECK(translate_clip_vs(0x00400201));
    CHECK(hlsl_has("    float clip0 : SV_ClipDistance0;\n"));
    CHECK(hlsl_has("    float cull0 : SV_CullDistance0;\n"));
    CHECK(hlsl_has("output.cull0.x = 0.0f;"));
    CHECK(!hlsl_has("output.cull0.y"));
    // Only distances 4-7 enabled: pos1 holds them, and the clip array starts at distance 4.
    CHECK(translate_clip_vs(0x00800010));
    CHECK(hlsl_has("    float clip0 : SV_ClipDistance0;\n"));
    CHECK(!hlsl_has("clip1"));
    CHECK(hlsl_has("output.clip0.x = asfloat(v1);"));
    // With the misc vector enabled, pos1 is that vector (point size, layer, viewport).
    CHECK(!translate_clip_vs(0x00600101));
    CHECK(error_has("misc vector"));
    // Nothing enabled: the primitive assembler doesn't read pos1, which is dropped (no distances). The
    // drop is reported: the console compiler never pairs such a register with the program.
    CHECK(translate_clip_vs(0));
    CHECK(!hlsl_has("SV_ClipDistance") && !hlsl_has("SV_CullDistance") && !hlsl_has("output.clip"));
    CHECK(g_out.dropped_position_exports == 1u << 1);
    // pos1 holds distances 0-3 (all clip), pos2 has no place: only pos1's values are written.
    CHECK(translate_two_vectors_vs(0x00400F0F));
    CHECK(hlsl_has("    float4 clip0 : SV_ClipDistance0;\n"));
    CHECK(hlsl_has("output.clip0.w = asfloat(v1);"));
    CHECK(!hlsl_has("clip1") && !hlsl_has("SV_CullDistance"));
    CHECK(g_out.dropped_position_exports == 1u << 2);
    // Clip and cull distances share the eight hardware distances; each desktop array starts at its
    // first distance. 4 clip (0-3) + 1 cull (4).
    CHECK(translate_two_vectors_vs(0x00C01F0F));
    CHECK(hlsl_has("    float4 clip0 : SV_ClipDistance0;\n"));
    CHECK(hlsl_has("    float cull0 : SV_CullDistance0;\n"));
    CHECK(hlsl_has("output.clip0.w = asfloat(v1);"));
    CHECK(hlsl_has("output.cull0.x = asfloat(v1);"));
    CHECK(!hlsl_has("clip1") && !hlsl_has("cull1") && !hlsl_has("output.cull0.y"));
    // 3 clip (0-2) + 3 cull (3-5).
    CHECK(translate_two_vectors_vs(0x00C03F07));
    CHECK(hlsl_has("    float3 clip0 : SV_ClipDistance0;\n"));
    CHECK(hlsl_has("    float3 cull0 : SV_CullDistance0;\n"));
    CHECK(hlsl_has("output.cull0.x = asfloat(v1);"));
    CHECK(hlsl_has("output.cull0.z = asfloat(v1);"));
    CHECK(!hlsl_has("output.clip0.w") && !hlsl_has("output.cull0.w"));
    // Cull distances first: 4 cull (0-3) + 4 clip (4-7) use all eight.
    CHECK(translate_two_vectors_vs(0x00C00FF0));
    CHECK(hlsl_has("    float4 clip0 : SV_ClipDistance0;\n"));
    CHECK(hlsl_has("    float4 cull0 : SV_CullDistance0;\n"));
    CHECK(hlsl_has("output.clip0.x = asfloat(v1);"));
    CHECK(hlsl_has("output.cull0.w = asfloat(v1);"));
    // A hole between distances of one kind keeps its place: clip 0 and 2, cull 4.
    CHECK(translate_two_vectors_vs(0x00C01505));
    CHECK(hlsl_has("    float3 clip0 : SV_ClipDistance0;\n"));
    CHECK(hlsl_has("output.clip0.y = 0.0f;"));
    CHECK(hlsl_has("    float cull0 : SV_CullDistance0;\n"));
}

// A mesh program the way console compilers lay them out: the group's index from the first thread's
// vertex index, the group's counts sent, then each thread exports its vertex and its primitive.
static const u32 k_mesh_program[] = {
    0x2c0a0a87,             // v_lshrrev_b32 v5, 7, v5 (128 threads per group)
    0xbf900009,             // s_sendmsg 9 (GS_ALLOC_REQ)
    0xbefe04c1,             // s_mov_b64 exec, -1
    0xd7650000, 0x000100c1, // v_mbcnt_lo_u32_b32 v0, -1, 0
    0xd7660000, 0x000200c1, // v_mbcnt_hi_u32_b32 v0, -1, v0
    0x7e020d00,             // v_cvt_f32_u32 v1, v0
    0xf80008cf, 0x01010101, // exp pos0, v1, v1, v1, v1 done
    0xf800020f, 0x01010101, // exp param0, v1, v1, v1, v1
    0xf8000941, 0x80808000, // exp prim, v0, off, off, off done
    0xbf810000,             // s_endpgm
};

static ShaderInfo mesh_info() {
    ShaderInfo info = {};
    info.stage = SHADER_MESH;
    info.user_sgpr_first = 8;
    info.user_sgprs = 8; // s8..s15, the console driver's; no root parameters
    info.mesh_root_end = 16;
    info.wave_size = 64;
    info.mesh_topology = 3;
    info.mesh_threads = 128;
    info.mesh_max_vertices = 128;
    info.mesh_max_primitives = 128;
    info.resource_heap_sgpr = NO_HEAP_SGPR;
    info.sampler_heap_sgpr = NO_HEAP_SGPR;
    return info;
}

static bool translate_mesh(const ShaderInfo& info, u32 patch_at = ~0u, u32 patch = 0) {
    Asm a = {};
    put_words(a, k_mesh_program, ARRAY_COUNT(k_mesh_program));
    if (patch_at != ~0u)
        a.w[patch_at] = patch;
    return translate(a, info);
}

// Mesh shaders: console lanes exactly on desktop lanes, two per thread; outputs in the slot of the
// exporting thread.
static void test_mesh_shaders() {
    CHECK(translate_mesh(mesh_info()));
    CHECK(hlsl_has("[outputtopology(\"triangle\")]\n[numthreads(64, 1, 1)]\n"));
    CHECK(hlsl_has("out vertices Output verts[128], out indices uint3 prims[128]"));
    CHECK(hlsl_has("SetMeshOutputCounts(128u, 128u);"));
    // Every primitive slot is degenerate until its thread exports it.
    CHECK(hlsl_before("if (thread1 < 128u) prims[thread1] = uint3(0u, 0u, 0u);", "mesh_triangle(v0_1)"));
    CHECK(hlsl_has("uint v5_0 = mesh_group * 128u + thread0;"));
    CHECK(hlsl_has("uint v5_1 = mesh_group * 128u + thread1;"));
    CHECK(hlsl_has("verts[thread1].position = float4("));
    CHECK(hlsl_has("verts[thread0].p0 = float4("));
    CHECK(hlsl_has("if (EXEC1 && thread1 < 128u) prims[thread1] = mesh_triangle(v0_1);"));
    CHECK(!hlsl_has("return output;"));

    // The prologue's shift says how many threads a group has; the pipeline must agree.
    ShaderInfo info = mesh_info();
    info.mesh_threads = 64;
    CHECK(!translate_mesh(info));
    CHECK(error_has("assumes 128 threads per group, its pipeline launches 64"));
    // Primitive exports with more than the indices (layer, viewport, shading rate) aren't translated.
    CHECK(!translate_mesh(mesh_info(), 12, 0xf8000943));
    CHECK(error_has("primitive export with layer"));
    // Other messages than the group's counts aren't either.
    CHECK(!translate_mesh(mesh_info(), 1, 0xbf900002));
    CHECK(error_has("s_sendmsg 0x2"));
    // Mesh shaders start with no VGPR but v5: a program reading v0 is a vertex program.
    CHECK(!translate_mesh(mesh_info(), 4, 0x000200c1)); // v_mbcnt_lo_u32_b32 v0, -1, v0
    CHECK(error_has("reads v0"));
    // Root data past the user SGPRs (a driver value the layout doesn't know) is refused by name.
    info = mesh_info();
    info.mesh_root_end = 17;
    CHECK(!translate_mesh(info));
    CHECK(error_has("root data ends at s17, but its user SGPRs at s16"));
    // Devices whose waves may fall outside 32 and 64 lanes check the lane count at run time; 32-64 run in
    // subwaves without a bailout.
    static const ShaderTarget k_any = {16, 64};
    static const ShaderTarget k_rdna = {32, 64};
    info = mesh_info();
    Asm a = {};
    put_words(a, k_mesh_program, ARRAY_COUNT(k_mesh_program));
    CHECK(shader_translate(a.w, a.n * 4, info, k_any, &g_out));
    CHECK(hlsl_has("if (WaveGetLaneCount() != 32u && WaveGetLaneCount() != 64u) {"));
    CHECK(shader_translate(a.w, a.n * 4, info, k_rdna, &g_out));
    CHECK(!hlsl_has("WaveGetLaneCount()"));
}

void test_shader_translate() {
    rdna_init();
    test_constant_sampler_in_vcc();
    test_constant_sampler_bfm64_border();
    test_stale_vcc_constants();
    test_sampler_decoding();
    test_swapped_heap_sampler();
    test_wave64_lane_reads();
    test_changed_descriptors();
    test_view_kinds();
    test_descriptor_values();
    test_long_branches();
    test_control_flow();
    test_image_atomics();
    test_gathers_at_a_mip();
    test_descriptors_on_paths();
    test_descriptor_shadow_records();
    test_buffer_view_plans();
    test_raw_view_bias();
    test_image_descriptors();
    test_wave64_emission();
    test_copied_barycentrics();
    test_half_interpolation();
    test_spills_apart();
    test_lds_size();
    test_clip_distances();
    test_mesh_shaders();
    g_out.hlsl.release();
}
