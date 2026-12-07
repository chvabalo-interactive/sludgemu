#include <string.h>

#include "hle/d3d12/pixel_link.h"
#include "shader/rdna.h"
#include "test.h"

struct CodeBuf {
    u32 words[256];
    u32 count;
};

static void emit_exp_param(CodeBuf* b, u32 param, u8 enable) {
    u32 target = (u32)(EXP_PARAM0 + param);
    b->words[b->count++] = (0x3Eu << 26) | ((target & 0x3Fu) << 4) | (enable & 0xFu);
    b->words[b->count++] = 0x03020100u;
}

static void emit_interp_f32(CodeBuf* b, u32 attr, u32 chan) {
    b->words[b->count++] = (0x32u << 26) | ((attr & 0x3Fu) << 10) | ((chan & 3u) << 8);
}

static void emit_interp_f16(CodeBuf* b, u32 attr, u32 chan, bool high) {
    b->words[b->count++] = (0x35u << 26) | (0x342u << 16);
    b->words[b->count++] = (attr & 63u) | ((chan & 3u) << 6) | ((high ? 1u : 0u) << 8) | (256u << 9);
}

static void emit_endpgm(CodeBuf* b) {
    b->words[b->count++] = 0xBF810000u;
}

// Case 1: Unpacked 32-bit VS+PS semantic remap (PS attr0 reads TEXCOORD1 from VS param1).
static void test_unpacked_remap() {
    CodeBuf vs_code = {};
    emit_exp_param(&vs_code, 0, 0xFu);
    emit_exp_param(&vs_code, 1, 0xFu);
    emit_endpgm(&vs_code);

    CodeBuf ps_code = {};
    emit_interp_f32(&ps_code, 0, 0);
    emit_interp_f32(&ps_code, 0, 1);
    emit_endpgm(&ps_code);

    ConsoleContainerShader vs = {};
    vs.code = (u8*)vs_code.words;
    vs.code_size = vs_code.count * 4;
    vs.output_count = 2;
    vs.outputs[0] = {"TEXCOORD", 0, 0, 0xF, 0x0};
    vs.outputs[1] = {"TEXCOORD", 1, 1, 0xF, 0x0};

    ConsoleContainerShader ps = {};
    ps.code = (u8*)ps_code.words;
    ps.code_size = ps_code.count * 4;
    ps.input_count = 1;
    ps.inputs[0] = {"TEXCOORD", 1, 0, 0x3, 0x3};

    ShaderInfo info = {};
    console_link_pixel_inputs(vs, ps, &info);
    CHECK(info.ps_input_param[0] == 2);
    CHECK(info.ps_input_param[1] == 0);
}

// Case 2: Unwritten OSG1 output (used == mask) is skipped in hardware export rank.
static void test_unwritten_osg_skipped() {
    CodeBuf vs_code = {};
    emit_exp_param(&vs_code, 0, 0xFu);
    emit_exp_param(&vs_code, 1, 0xFu);
    emit_endpgm(&vs_code);

    CodeBuf ps_code = {};
    emit_interp_f32(&ps_code, 0, 0);
    emit_interp_f32(&ps_code, 0, 1);
    emit_interp_f32(&ps_code, 0, 2);
    emit_endpgm(&ps_code);

    ConsoleContainerShader vs = {};
    vs.code = (u8*)vs_code.words;
    vs.code_size = vs_code.count * 4;
    vs.output_count = 3;
    vs.outputs[0] = {"TEXCOORD", 0, 0, 0xF, 0x0}; // param0
    vs.outputs[1] = {"TEXCOORD", 1, 1, 0xF, 0xF}; // never written (no export)
    vs.outputs[2] = {"TEXCOORD", 2, 2, 0xF, 0x0}; // param1

    ConsoleContainerShader ps = {};
    ps.code = (u8*)ps_code.words;
    ps.code_size = ps_code.count * 4;
    ps.input_count = 1;
    ps.inputs[0] = {"TEXCOORD", 2, 0, 0x7, 0x7};

    ShaderInfo info = {};
    console_link_pixel_inputs(vs, ps, &info);
    CHECK(info.ps_input_param[0] == 2);
}

// Case 3: 16-bit packed identity regression (14 OSG1 / 13 ISG1 logical regs packed into param0..9 /
// attr0..9 with attr_high=true). Must stay identity (all 0) instead of emitting out-of-range P10.
static void test_packed_f16_identity() {
    CodeBuf ms_code = {};
    for (u32 p = 0; p < 10; p++)
        emit_exp_param(&ms_code, p, 0xFu);
    emit_endpgm(&ms_code);

    CodeBuf ps_code = {};
    for (u32 a = 0; a < 10; a++) {
        emit_interp_f16(&ps_code, a, 0, false);
        emit_interp_f16(&ps_code, a, 1, true);
    }
    emit_endpgm(&ps_code);

    ConsoleContainerShader ms = {};
    ms.code = (u8*)ms_code.words;
    ms.code_size = ms_code.count * 4;
    ms.output_count = 14;
    for (u32 i = 0; i < 14; i++)
        ms.outputs[i] = {"TEXCOORD", i, (u8)i, 0xF, 0x0};

    ConsoleContainerShader ps = {};
    ps.code = (u8*)ps_code.words;
    ps.code_size = ps_code.count * 4;
    ps.input_count = 13;
    // Skip TEXCOORD0 so naive register_rank would map attr9 -> param10 (out of range!).
    for (u32 i = 0; i < 13; i++)
        ps.inputs[i] = {"TEXCOORD", i + 1, (u8)i, 0xF, 0xF};

    ShaderInfo info = {};
    console_link_pixel_inputs(ms, ps, &info);
    for (u32 i = 0; i < 32; i++)
        CHECK(info.ps_input_param[i] == 0);
}

// Case 4: 4f01dba498e26dfb regression: OSG1 packed into param0..6 where param5 exports only xy (0x3)
// and param6 exports xyzw (0xF); PS reads attr0..4 (with f16_high) and attr5 channels xyw (0xB).
// Must map attr0..4 -> param0..4 and attr5 -> param6 ({1, 2, 3, 4, 5, 7}).
static void test_packed_4f01_skip_narrow_param() {
    CodeBuf ms_code = {};
    for (u32 p = 0; p < 5; p++)
        emit_exp_param(&ms_code, p, 0xFu);
    emit_exp_param(&ms_code, 5, 0x3u); // xy only
    emit_exp_param(&ms_code, 6, 0xFu); // xyzw
    emit_endpgm(&ms_code);

    CodeBuf ps_code = {};
    for (u32 a = 0; a < 5; a++) {
        emit_interp_f16(&ps_code, a, 0, false);
        emit_interp_f16(&ps_code, a, 1, true);
    }
    emit_interp_f32(&ps_code, 5, 0); // x
    emit_interp_f32(&ps_code, 5, 1); // y
    emit_interp_f32(&ps_code, 5, 3); // w (0xB -> incompatible with param5 0x3!)
    emit_endpgm(&ps_code);

    ConsoleContainerShader ms = {};
    ms.code = (u8*)ms_code.words;
    ms.code_size = ms_code.count * 4;
    ms.output_count = 8;
    for (u32 i = 0; i < 8; i++)
        ms.outputs[i] = {"TEXCOORD", i, (u8)i, 0xF, 0x0};

    ConsoleContainerShader ps = {};
    ps.code = (u8*)ps_code.words;
    ps.code_size = ps_code.count * 4;
    ps.input_count = 7;
    for (u32 i = 0; i < 7; i++)
        ps.inputs[i] = {"TEXCOORD", i, (u8)i, 0xF, 0xF};

    ShaderInfo info = {};
    console_link_pixel_inputs(ms, ps, &info);
    CHECK(info.ps_input_param[0] == 1);
    CHECK(info.ps_input_param[1] == 2);
    CHECK(info.ps_input_param[2] == 3);
    CHECK(info.ps_input_param[3] == 4);
    CHECK(info.ps_input_param[4] == 5);
    CHECK(info.ps_input_param[5] == 7);
    CHECK(info.ps_input_param[6] == 0);
}

// Case 5: Holey identity fallback (163edfa5 regression): VS exports param0..10 (12 OSG1 regs so
// packed fallback engages), PS reads attr 3, 4, 5, 6, 7, 10 with f16_high on attr 7. Must emit
// explicit ps_input_param entries so linked_end == 11 generates placeholders P0..P2 and P8..P9.
static void test_holey_identity_emits_explicit_link() {
    CodeBuf vs_code = {};
    for (u32 p = 0; p <= 10; p++)
        emit_exp_param(&vs_code, p, 0xFu);
    emit_endpgm(&vs_code);

    CodeBuf ps_code = {};
    emit_interp_f32(&ps_code, 3, 0);
    emit_interp_f32(&ps_code, 4, 0);
    emit_interp_f32(&ps_code, 5, 1);
    emit_interp_f32(&ps_code, 6, 0);
    emit_interp_f16(&ps_code, 7, 0, true);
    emit_interp_f32(&ps_code, 10, 0);
    emit_endpgm(&ps_code);

    ConsoleContainerShader vs = {};
    vs.code = (u8*)vs_code.words;
    vs.code_size = vs_code.count * 4;
    vs.output_count = 12;
    for (u32 i = 0; i < 12; i++)
        vs.outputs[i] = {"TEXCOORD", i, (u8)i, 0xF, 0x0};

    ConsoleContainerShader ps = {};
    ps.code = (u8*)ps_code.words;
    ps.code_size = ps_code.count * 4;
    ps.input_count = 6;
    const u32 idx[6] = {3, 4, 5, 6, 7, 10};
    for (u32 i = 0; i < 6; i++)
        ps.inputs[i] = {"TEXCOORD", idx[i], (u8)i, 0xF, 0xF};

    ShaderInfo info = {};
    console_link_pixel_inputs(vs, ps, &info);
    CHECK(info.ps_input_param[0] == 0);
    CHECK(info.ps_input_param[1] == 0);
    CHECK(info.ps_input_param[2] == 0);
    CHECK(info.ps_input_param[3] == 4);
    CHECK(info.ps_input_param[4] == 5);
    CHECK(info.ps_input_param[5] == 6);
    CHECK(info.ps_input_param[6] == 7);
    CHECK(info.ps_input_param[7] == 8);
    CHECK(info.ps_input_param[8] == 0);
    CHECK(info.ps_input_param[9] == 0);
    CHECK(info.ps_input_param[10] == 11);
}

// Case 6: Unpacked VS+PS with f16_high=true and osg_live == popcount(exported) must preserve the
// semantic sig_link untouched (avoiding unnecessary shader cache misses on normal VS+PS pairs).
static void test_f16_unpacked_preserves_sig_link() {
    CodeBuf vs_code = {};
    emit_exp_param(&vs_code, 0, 0xFu);
    emit_exp_param(&vs_code, 1, 0xFu);
    emit_endpgm(&vs_code);

    CodeBuf ps_code = {};
    emit_interp_f16(&ps_code, 0, 0, false);
    emit_interp_f16(&ps_code, 0, 1, true);
    emit_endpgm(&ps_code);

    ConsoleContainerShader vs = {};
    vs.code = (u8*)vs_code.words;
    vs.code_size = vs_code.count * 4;
    vs.output_count = 2;
    vs.outputs[0] = {"TEXCOORD", 0, 0, 0xF, 0x0};
    vs.outputs[1] = {"TEXCOORD", 1, 1, 0xF, 0x0};

    ConsoleContainerShader ps = {};
    ps.code = (u8*)ps_code.words;
    ps.code_size = ps_code.count * 4;
    ps.input_count = 1;
    ps.inputs[0] = {"TEXCOORD", 1, 0, 0x3, 0x3};

    ShaderInfo info = {};
    console_link_pixel_inputs(vs, ps, &info);
    CHECK(info.ps_input_param[0] == 2);
    CHECK(info.ps_input_param[1] == 0);
}

void test_pixel_link() {
    rdna_init();
    test_unpacked_remap();
    test_unwritten_osg_skipped();
    test_packed_f16_identity();
    test_packed_4f01_skip_narrow_param();
    test_holey_identity_emits_explicit_link();
    test_f16_unpacked_preserves_sig_link();
}
