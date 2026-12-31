// Mesh programs through both translations, drawn on the GPU: console mesh programs (assembled from the
// RDNA 2 source in the comments) are translated by the HLSL front end (compiled by DXC) and by the IR front
// end (lowered to DXIL directly, validated by dxil.dll), and each is drawn with the same pixel shaders into
// a render target; the targets must match to the bit. The pixel shaders come from both sides too, DXC's
// and one our DXIL writer builds, so every pairing of a mesh shader from one path with a pixel shader from
// the other is a pipeline the runtime must accept and draw identically (desktop stages link by register as
// well as by semantic: the IR front end's output signature must be DXC's for the HLSL declarations; since
// a runtime or driver may accept a pairing whose registers differ, the signatures are also compared with
// DXC's row for row).
//
// Covered: exact lanes with two console lanes per thread (wave64) and one (wave32), console wave numbering
// in groups of several waves (s3) with LDS and a barrier between the waves, the vertex index VGPR (v5),
// user data from s16, the split-dispatch base in user data slot 0, outputs by thread index, degenerate
// primitives for slots nothing exports, triangle and line indices, a clip distance, groups whose last
// console wave is partial, and the run-time lane count check of devices whose waves aren't fixed at 32.
// Also, without a GPU: the IR front end refuses what the HLSL one refuses, for the same reasons.

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

#include <d3d12.h>
#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "dxil_test_gpu.h"
#include "shader/dxil/dxil_from_ir.h"
#include "shader/dxil_ops.h"
#include "shader/ir.h"
#include "shader/rdna.h"
#include "shader/translate.h"
#include "shader/translate_ir.h"
#include "test.h"

// Program G (wave64, 128 threads per group: two console waves): a grid of 16 x 8 vertices per group, the
// groups stacked vertically (group g's rows at y = 8g..8g+7 of 16), one triangle per cell but the last row
// and column (the other primitive slots stay degenerate). Each thread stores 3 * t + s16 in LDS, and after a
// barrier reads the one of thread t ^ 64 (the other wave). param0 = (t, that value, group, 1).
static const u32 k_grid_program[] = {
    0x2c0a0a87,                         // v_lshrrev_b32_e32 v5, 7, v5
    0xbefc03ff, 0x00070080,             // s_mov_b32 m0, 0x70080
    0xbf900009,                         // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
    0xbefe04c1,                         // s_mov_b64 exec, -1
    0xd7650000, 0x020100c1,             // v_mbcnt_lo_u32_b32 v0, -1, 0
    0xd7660000, 0x020200c1,             // v_mbcnt_hi_u32_b32 v0, -1, v0
    0x9380ff03, 0x00040018,             // s_bfe_u32 s0, s3, 0x40018
    0x8f008600,                         // s_lshl_b32 s0, s0, 6
    0x4a000000,                         // v_add_nc_u32_e32 v0, s0, v0
    0x340c0082,                         // v_lshlrev_b32_e32 v6, 2, v0
    0x160e0083,                         // v_mul_u32_u24_e32 v7, 3, v0
    0x4a0e0e10,                         // v_add_nc_u32_e32 v7, s16, v7
    0xd8340000, 0x00000706,             // ds_write_b32 v6, v7
    0xbf8cc07f,                         // s_waitcnt lgkmcnt(0)
    0xbf8a0000,                         // s_barrier
    0x3a1000c0,                         // v_xor_b32_e32 v8, 64, v0
    0x34101082,                         // v_lshlrev_b32_e32 v8, 2, v8
    0xd8d80000, 0x09000008,             // ds_read_b32 v9, v8
    0xbf8cc07f,                         // s_waitcnt lgkmcnt(0)
    0x3620008f,                         // v_and_b32_e32 v16, 15, v0
    0x2c220084,                         // v_lshrrev_b32_e32 v17, 4, v0
    0x7e020d10,                         // v_cvt_f32_u32_e32 v1, v16
    0x7e040d11,                         // v_cvt_f32_u32_e32 v2, v17
    0x34140a83,                         // v_lshlrev_b32_e32 v10, 3, v5
    0x7e140d0a,                         // v_cvt_f32_u32_e32 v10, v10
    0x06041502,                         // v_add_f32_e32 v2, v2, v10
    0xd54b0001, 0x03cdff01, 0x3e088889, // v_fma_f32 v1, v1, 0x3e088889, -1.0
    0xd54b0002, 0x03cdff02, 0x3e088889, // v_fma_f32 v2, v2, 0x3e088889, -1.0
    0x7e060280,                         // v_mov_b32_e32 v3, 0
    0x7e0802f2,                         // v_mov_b32_e32 v4, 1.0
    0xf80008cf, 0x04030201,             // exp pos0, v1, v2, v3, v4 done
    0x7e160d00,                         // v_cvt_f32_u32_e32 v11, v0
    0x7e180d09,                         // v_cvt_f32_u32_e32 v12, v9
    0x7e1a0d05,                         // v_cvt_f32_u32_e32 v13, v5
    0xf800020f, 0x040d0c0b,             // exp param0, v11, v12, v13, v4
    0x7d88208f,                         // v_cmp_gt_u32_e32 vcc, 15, v16
    0xd4c40006, 0x02022287,             // v_cmp_gt_u32_e64 s[6:7], 7, v17
    0x87ea066a,                         // s_and_b64 vcc, vcc, s[6:7]
    0xbe84246a,                         // s_and_saveexec_b64 s[4:5], vcc
    0x4a1c0081,                         // v_add_nc_u32_e32 v14, 1, v0
    0x4a1e0090,                         // v_add_nc_u32_e32 v15, 16, v0
    0x341c1c8a,                         // v_lshlrev_b32_e32 v14, 10, v14
    0x341e1e94,                         // v_lshlrev_b32_e32 v15, 20, v15
    0xd772000e, 0x043e1d00,             // v_or3_b32 v14, v0, v14, v15
    0xf8000941, 0x0000000e,             // exp prim, v14, off, off, off done
    0xbf810000,                         // s_endpgm
};

// Program L (wave32, 48 threads per group: the second console wave is partial): a zigzag of lines across
// the target, x from -1 to 1 by thread, y from the thread's low 3 bits; clip distance 0 = x + 0.5 (the left
// quarter is clipped). param0 = (t, v5, 0, 1). Threads 0..46 export line (t, t + 1).
static const u32 k_lines_program[] = {
    0xbefc03ff, 0x00030030,             // s_mov_b32 m0, 0x30030
    0xbf900009,                         // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
    0xd7650000, 0x020100c1,             // v_mbcnt_lo_u32_b32 v0, -1, 0
    0x9380ff03, 0x00040018,             // s_bfe_u32 s0, s3, 0x40018
    0x8f008500,                         // s_lshl_b32 s0, s0, 5
    0x4a000000,                         // v_add_nc_u32_e32 v0, s0, v0
    0x7e020d00,                         // v_cvt_f32_u32_e32 v1, v0
    0xd54b0001, 0x03cdff01, 0x3d2e4c41, // v_fma_f32 v1, v1, 0x3d2e4c41, -1.0
    0x36040087,                         // v_and_b32_e32 v2, 7, v0
    0x7e040d02,                         // v_cvt_f32_u32_e32 v2, v2
    0x100404ff, 0x3e800000,             // v_mul_f32_e32 v2, 0x3e800000, v2
    0x060404ff, 0xbf600000,             // v_add_f32_e32 v2, 0xbf600000, v2
    0x7e060280,                         // v_mov_b32_e32 v3, 0
    0x7e0802f2,                         // v_mov_b32_e32 v4, 1.0
    0xf80000cf, 0x04030201,             // exp pos0, v1, v2, v3, v4
    0x060c02f0,                         // v_add_f32_e32 v6, 0.5, v1
    0xf80008d1, 0x00000006,             // exp pos1, v6, off, off, off done
    0x7e0e0d05,                         // v_cvt_f32_u32_e32 v7, v5
    0x7e120d00,                         // v_cvt_f32_u32_e32 v9, v0
    0xf800020f, 0x04030709,             // exp param0, v9, v7, v3, v4
    0x7d8800af,                         // v_cmp_gt_u32_e32 vcc_lo, 47, v0
    0xbe843c6a,                         // s_and_saveexec_b32 s4, vcc_lo
    0x4a100081,                         // v_add_nc_u32_e32 v8, 1, v0
    0xd76f0008, 0x04011508,             // v_lshl_or_b32 v8, v8, 10, v0
    0xf8000941, 0x00000008,             // exp prim, v8, off, off, off done
    0xbf810000,                         // s_endpgm
};

// Program G exporting param1..8 as well (param0's values): 40 vertex components.
static u32 g_wide_program[ARRAY_COUNT(k_grid_program) + 16];

static void build_wide_program() {
    u32 n = 0;
    for (u32 i = 0; i < ARRAY_COUNT(k_grid_program); i++) {
        g_wide_program[n++] = k_grid_program[i];
        if (k_grid_program[i] == 0xf800020f) { // exp param0, v11, v12, v13, v4
            g_wide_program[n++] = k_grid_program[++i];
            for (u32 p = 1; p < 9; p++) {
                g_wide_program[n++] = 0xf800000f | ((32u + p) << 4); // exp param<p>, v11, v12, v13, v4
                g_wide_program[n++] = k_grid_program[i];
            }
        }
    }
    CHECK(n == ARRAY_COUNT(g_wide_program));
}

// A console pixel shader reading attribute 0's x and y flat (v_interp_mov_f32 from P0): mrt0 = (x, y, 0, 1).
static const u32 k_flat_pixel_program[] = {
    0xc8020002,             // v_interp_mov_f32 v0, p0, attr0.x
    0xc8060102,             // v_interp_mov_f32 v1, p0, attr0.y
    0x7e040280,             // v_mov_b32_e32 v2, 0
    0x7e0602f2,             // v_mov_b32_e32 v3, 1.0
    0xf800180f, 0x03020100, // exp mrt0, v0, v1, v2, v3 done vm
    0xbf810000,             // s_endpgm
};

static ShaderInfo flat_pixel_info() {
    ShaderInfo info = {};
    info.stage = SHADER_PIXEL;
    info.wave_size = 64;
    info.ps_input_addr = 1u << 1; // persp center (the hardware needs one interpolation input)
    info.ps_color_format = 9;     // 32_ABGR to target 0
    info.resource_heap_sgpr = info.sampler_heap_sgpr = NO_HEAP_SGPR;
    return info;
}

// ShaderInfo::mesh_param_link of a pixel shader reading `components` of P0 and, if `p5`, P5.x.
static void link_params(ShaderInfo* info, u32 components, bool p5) {
    memset(info->mesh_param_link, 1, sizeof(info->mesh_param_link));
    info->mesh_param_link[0] = (u8)(components + 1);
    if (p5)
        info->mesh_param_link[5] = 2;
}

#define GRID_USER_VALUE 1000 // s16 in program G
#define TARGET_SIZE     32
#define USER_DWORDS     12 // user data image: s8..s16 (9 dwords, read as uint4s)

static ShaderInfo grid_info() {
    ShaderInfo info = {};
    info.stage = SHADER_MESH;
    info.user_sgpr_first = 8;
    info.user_sgprs = 9; // s8..s15 (the console driver's), then one root constant at s16
    info.mesh_root_end = 17;
    info.parameter_count = 1;
    info.parameters[0].kind = USER_DATA_CONSTANTS;
    info.parameters[0].sgpr = 16;
    info.parameters[0].dwords = 1;
    info.wave_size = 64;
    info.mesh_topology = 3; // triangles
    info.mesh_threads = 128;
    info.mesh_max_vertices = 128;
    info.mesh_max_primitives = 128;
    info.lds_bytes = 512;
    info.resource_heap_sgpr = NO_HEAP_SGPR;
    info.sampler_heap_sgpr = NO_HEAP_SGPR;
    return info;
}

static ShaderInfo lines_info() {
    ShaderInfo info = grid_info();
    info.user_sgprs = 8;
    info.mesh_root_end = 16;
    info.parameter_count = 0;
    info.wave_size = 32;
    info.mesh_topology = 2; // lines
    info.mesh_threads = 48;
    info.mesh_max_vertices = 48;
    info.mesh_max_primitives = 48;
    info.lds_bytes = 0;
    info.vs_out_cntl = 0x400001; // pos1 holds distances 0-3; distance 0 clips
    return info;
}

// --- building ----------------------------------------------------------------------------------------

struct MeshBench {
    Gpu g;
    IDxcCompiler3* compiler;
    IDxcValidator* validator;
    IrModule* ir;
    DxilLowering* lowering;
};

template <typename T> static void release_com(T*& object) {
    if (object)
        object->Release();
    object = nullptr;
}

// A shader compiled by DXC (-O3, as the emulator compiles), or null (reported).
static IDxcBlob* dxc_compile(MeshBench& b, const char* what, const char* source, usize length,
                             const wchar_t* profile) {
    DxcBuffer buffer = {source, length, DXC_CP_UTF8};
    const wchar_t* args[] = {L"-E", L"main", L"-T", profile, L"-O3", L"-HV", L"2021"};
    IDxcResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(b.compiler->Compile(&buffer, args, ARRAY_COUNT(args), nullptr, IID_PPV_ARGS(&result))))
        result->GetStatus(&status);
    IDxcBlob* object = nullptr;
    if (SUCCEEDED(status))
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr);
    if (!object) {
        IDxcBlobUtf8* errors = nullptr;
        if (result)
            result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        printf("FAIL shader mesh: %s: DXC: %.400s\n%.*s\n", what, errors ? errors->GetStringPointer() : "?",
               (int)length, source);
        release_com(errors);
    }
    release_com(result);
    return object;
}

// The HLSL path: translation, then DXC.
static IDxcBlob* build_hlsl(MeshBench& b, const char* what, const u32* code, u32 size, const ShaderInfo& info,
                            const ShaderTarget& target) {
    TranslatedShader t = {};
    IDxcBlob* object = nullptr;
    if (!shader_translate(code, size, info, target, &t))
        printf("FAIL shader mesh: %s: HLSL translation: %s\n", what, t.error);
    else
        object = dxc_compile(b, what, t.hlsl.data, t.hlsl.length, L"ms_6_6");
    t.hlsl.release();
    return object;
}

// The DXIL path: the IR front end, ir_verify, the lowering, dxil.dll.
static bool build_dxil(MeshBench& b, const char* what, const u32* code, u32 size, const ShaderInfo& info,
                       const ShaderTarget& target, DxilBytes* out, bool whole_waves = false) {
    static IrShaderDesc desc; // desc.desc points into it
    TranslatedShader t = {};
    char error[256] = {};
    IrTranslateOptions options = {};
    options.whole_waves = whole_waves;
    if (!shader_translate_ir(code, size, info, target, b.ir, &desc, &t, whole_waves ? &options : nullptr)) {
        printf("FAIL shader mesh: %s: IR front end: %s\n", what, t.error);
        return false;
    }
    if (whole_waves)
        CHECK(desc.desc.numthreads[0] == 64);
    if (!ir_verify(b.ir, error, sizeof(error))) {
        printf("FAIL shader mesh: %s: the IR does not verify: %s\n", what, error);
        return false;
    }
    if (!dxil_from_ir(b.lowering, b.ir, desc.desc, DXIL_HASH_RETAIL, out, error, sizeof(error))) {
        printf("FAIL shader mesh: %s: lowering: %s\n", what, error);
        return false;
    }
    dxil_dump(what, *out);
    return !b.validator || dxil_validate(b.validator, what, *out);
}

// The pixel shader the emulator's pixel shaders look like to linkage: SV_Position, then P0 (no clip or cull
// distances, whatever the mesh shader writes): SV_Target0 = P0.
static const char k_pixel_hlsl[] =
    "struct Input {\n    float4 position : SV_Position;\n    float4 p0 : P0;\n};\n"
    "float4 main(Input input) : SV_Target0 { return input.p0; }\n";

// (SV_Position is declared, never read: as DXC declares it for k_pixel_hlsl.)
static const DxilSigElement k_pixel_inputs[] = {
    {"SV_Position", 0, DXIL_SEM_POSITION, DXIL_COMP_F32, DXIL_INTERP_LINEAR_NOPERSPECTIVE, 1, 4, 0, 0,
     DXIL_SIG_USED_NONE},
    {"P", 0, DXIL_SEM_ARBITRARY, DXIL_COMP_F32, DXIL_INTERP_LINEAR, 1, 4, 1, 0, 0},
};
static const DxilSigElement k_pixel_outputs[] = {
    {"SV_Target", 0, DXIL_SEM_TARGET, DXIL_COMP_F32, DXIL_INTERP_UNDEFINED, 1, 4, 0, 0, 0},
};

// The same pixel shader built by our DXIL writer from IR.
static bool build_pixel_ir(MeshBench& b, DxilBytes* out) {
    IrModule* m = b.ir;
    ir_reset(m);
    IrBlock entry = ir_block(m);
    ir_set_block(m, entry);
    ir_seal(m, entry);
    IrVal undef = ir_undef(m, IR_I32);
    for (u32 c = 0; c < 4; c++) {
        IrVal in_args[4] = {ir_const_i32(m, 1), ir_const_i32(m, 0), ir_const_i32(m, c), undef};
        IrVal value = ir_dxop(m, DXOP_LoadInput, IR_F32, in_args, 4);
        IrVal out_args[4] = {ir_const_i32(m, 0), ir_const_i32(m, 0), ir_const_i32(m, c), value};
        ir_dxop(m, DXOP_StoreOutput, IR_F32, out_args, 4);
    }
    ir_ret(m);
    ir_optimize(m);
    DxilShaderDesc d = {};
    d.kind = DXIL_SHADER_PIXEL;
    d.sm_minor = 6;
    d.inputs = {k_pixel_inputs, ARRAY_COUNT(k_pixel_inputs)};
    d.outputs = {k_pixel_outputs, ARRAY_COUNT(k_pixel_outputs)};
    char error[256] = {};
    if (!dxil_from_ir(b.lowering, m, d, DXIL_HASH_RETAIL, out, error, sizeof(error))) {
        printf("FAIL shader mesh: pixel shader: lowering: %s\n", error);
        return false;
    }
    return !b.validator || dxil_validate(b.validator, "mesh test pixel shader", *out);
}

// --- drawing -----------------------------------------------------------------------------------------

static f32 g_pixels[5][TARGET_SIZE * TARGET_SIZE * 4];

// Draws program `name` built by both paths with both pixel shaders (four pipelines), all from `groups`
// groups with user data `user`; g_pixels[0] gets the all-DXC draw, [1..3] the others. True if all four
// drew the same target, bit for bit.
static bool draw_both_ways(MeshBench& b, const char* name, IDxcBlob* ms_hlsl, const DxilBytes& ms_dxil,
                           IDxcBlob* ps_dxc, const DxilBytes& ps_ir, u32 groups, const u32* user) {
    struct Pairing {
        const char* what;
        bool ours_ms, ours_ps;
    };
    static const Pairing k_pairings[4] = {
        {"DXC mesh shader + DXC pixel shader", false, false},
        {"our mesh shader + DXC pixel shader", true, false},
        {"DXC mesh shader + our pixel shader", false, true},
        {"our mesh shader + our pixel shader", true, true},
    };
    bool ok = true;
    for (u32 i = 0; i < 4; i++) {
        const Pairing& p = k_pairings[i];
        MeshDraw d = {};
        d.ms = p.ours_ms ? (const void*)ms_dxil.data : ms_hlsl->GetBufferPointer();
        d.ms_size = p.ours_ms ? ms_dxil.size : ms_hlsl->GetBufferSize();
        d.ps = p.ours_ps ? (const void*)ps_ir.data : ps_dxc->GetBufferPointer();
        d.ps_size = p.ours_ps ? ps_ir.size : ps_dxc->GetBufferSize();
        d.user = user;
        d.user_dwords = USER_DWORDS;
        d.groups = groups;
        d.size = TARGET_SIZE;
        char what[160];
        snprintf(what, sizeof(what), "%s: %s", name, p.what);
        if (!draw_mesh(b.g, what, d, g_pixels[i])) {
            ok = false;
            continue;
        }
        if (i == 0)
            continue;
        u32 differ = 0, first = 0;
        for (u32 n = 0; n < TARGET_SIZE * TARGET_SIZE * 4; n++)
            if (memcmp(&g_pixels[i][n], &g_pixels[0][n], 4) != 0 && differ++ == 0)
                first = n;
        if (differ) {
            printf(
                "FAIL shader mesh: %s: %u components differ from the all-DXC draw, first at pixel (%u, %u) "
                "component %u: %g, DXC %g\n",
                what, differ, first / 4 % TARGET_SIZE, first / 4 / TARGET_SIZE, first % 4, g_pixels[i][first],
                g_pixels[0][first]);
            ok = false;
        }
    }
    return ok;
}

static const f32* pixel(const f32* pixels, u32 x, u32 y) {
    return pixels + (y * TARGET_SIZE + x) * 4;
}

// Program G's picture: group g covers the half of the target its rows are in (group 1 the top half: NDC y
// points up), and each covered pixel holds its group in z. Returns the covered pixels, -1 if one is wrong.
static s32 check_grid(const f32* pixels, u32 base, u32 groups) {
    s32 covered = 0;
    for (u32 y = 0; y < TARGET_SIZE; y++)
        for (u32 x = 0; x < TARGET_SIZE; x++) {
            const f32* p = pixel(pixels, x, y);
            if (p[3] == 0.0f)
                continue;
            f32 group = y < TARGET_SIZE / 2 ? 1.0f : 0.0f;
            if (p[2] != group || group < (f32)base || group >= (f32)(base + groups)) {
                printf("FAIL shader mesh: program G: pixel (%u, %u) = (%g, %g, %g, %g): wrong group\n", x, y,
                       p[0], p[1], p[2], p[3]);
                return -1;
            }
            covered++;
        }
    return covered;
}

// Program L's picture: nothing left of the clip plane (x = -0.5: the left quarter of the target), and each
// covered pixel holds t and v5 = 48 * group + t, so y - x = 48 * group (one group, `group`).
static s32 check_lines(const f32* pixels, u32 group) {
    s32 covered = 0;
    for (u32 y = 0; y < TARGET_SIZE; y++)
        for (u32 x = 0; x < TARGET_SIZE; x++) {
            const f32* p = pixel(pixels, x, y);
            if (p[3] == 0.0f)
                continue;
            bool clipped = x < TARGET_SIZE / 4;
            if (clipped || fabsf(p[1] - p[0] - 48.0f * (f32)group) > 0.01f) {
                printf("FAIL shader mesh: program L: pixel (%u, %u) = (%g, %g, %g, %g)%s\n", x, y, p[0], p[1],
                       p[2], p[3], clipped ? ": left of the clip plane" : ": v5 is not 48 * group + t");
                return -1;
            }
            covered++;
        }
    return covered;
}

// --- the IR front end refuses what the HLSL one does -----------------------------------------------------

static void check_refusals() {
    IrModule* ir = ir_create();
    static IrShaderDesc desc;
    static const ShaderTarget k_target = {32, 32};
    u32 code[ARRAY_COUNT(k_grid_program)];
    struct Case {
        u32 at, word;     // a word patched into program G (~0u: none)
        u32 threads;      // ShaderInfo::mesh_threads (0: G's)
        u32 root_end;     // ShaderInfo::mesh_root_end (0: G's)
        const char* text; // in both front ends' error
    };
    static const Case k_cases[] = {
        // The prologue's shift says how many threads a group has; the pipeline must agree.
        {~0u, 0, 64, 0, "assumes 128 threads per group, its pipeline launches 64"},
        // Primitive exports with more than the indices (layer, viewport, shading rate).
        {ARRAY_COUNT(k_grid_program) - 3, 0xf8000943, 0, 0, "primitive export with layer"},
        // Other messages than the group's counts.
        {3, 0xbf900002, 0, 0, "s_sendmsg 0x2"},
        // Mesh shaders start with no VGPR but v5 (v_mbcnt_lo_u32_b32 v0, -1, v0 reads v0).
        {6, 0x020200c1, 0, 0, "reads v0"},
        // Root data past the user SGPRs (a driver value the layout doesn't know).
        {~0u, 0, 0, 18, "root data ends at s18, but its user SGPRs at s17"},
    };
    for (u32 i = 0; i < ARRAY_COUNT(k_cases); i++) {
        const Case& c = k_cases[i];
        memcpy(code, k_grid_program, sizeof(code));
        if (c.at != ~0u)
            code[c.at] = c.word;
        ShaderInfo info = grid_info();
        if (c.threads)
            info.mesh_threads = (u16)c.threads;
        if (c.root_end)
            info.mesh_root_end = (u8)c.root_end;
        TranslatedShader hlsl = {}, t = {};
        bool hlsl_ok = shader_translate(code, sizeof(code), info, k_target, &hlsl);
        bool ir_ok = shader_translate_ir(code, sizeof(code), info, k_target, ir, &desc, &t);
        if (hlsl_ok || ir_ok || !strstr(hlsl.error, c.text) || !strstr(t.error, c.text)) {
            printf("FAIL shader mesh: refusal \"%s\": HLSL %s (%s), IR %s (%s)\n", c.text,
                   hlsl_ok ? "translates" : "refuses", hlsl.error, ir_ok ? "translates" : "refuses", t.error);
            g_failures++;
        }
        hlsl.hlsl.release();
    }
    // The vertex outputs the IR front end declares for program L: SV_Position, the clip distance and P0, in
    // the rows DXC gives the HLSL declaration (checked against DXC's containers in the GPU part as well).
    ShaderInfo info = lines_info();
    TranslatedShader t = {};
    if (!shader_translate_ir(k_lines_program, sizeof(k_lines_program), info, k_target, ir, &desc, &t)) {
        printf("FAIL shader mesh: program L: IR front end: %s\n", t.error);
        g_failures++;
    } else {
        const DxilSignature& s = desc.desc.outputs;
        CHECK(s.count == 3);
        CHECK(s.count == 3 && !strcmp(s.elements[1].name, "P") && s.elements[1].start_row == 1 &&
              !strcmp(s.elements[2].name, "SV_ClipDistance") && s.elements[2].cols == 1 &&
              s.elements[2].start_row == 2);
        CHECK(desc.desc.kind == DXIL_SHADER_MESH && desc.desc.mesh_topology == 1 &&
              desc.desc.numthreads[0] == 64 && desc.desc.max_vertices == 48);
        CHECK(t.vs_param_mask == 1);
    }
    // The desktop output budget counts vertices in multiples of 32 (DXIL validation's
    // SmMeshShaderOutputSize): program G with param0..8 (40 components) and 200 vertices takes 160 x 224 =
    // 35840 bytes, over 32 KiB though 160 x 200 is not. The HLSL front end refuses it before DXC; the IR
    // front end keeps emitting it whole (with a warning), its outputs declared as before.
    build_wide_program();
    const u32* wide = g_wide_program;
    {
        ShaderInfo wide_info = grid_info();
        wide_info.mesh_max_vertices = 200;
        TranslatedShader hlsl = {}, ir_out = {};
        bool hlsl_ok = shader_translate(wide, sizeof(g_wide_program), wide_info, k_target, &hlsl);
        CHECK(!hlsl_ok && strstr(hlsl.error, "40 components x 200 vertices (35840 bytes per group)"));
        hlsl.hlsl.release();
        bool ir_ok =
            shader_translate_ir(wide, sizeof(g_wide_program), wide_info, k_target, ir, &desc, &ir_out);
        CHECK(ir_ok && ir_out.vs_param_mask == 0x1FF && desc.desc.outputs.count == 10 &&
              desc.desc.max_vertices == 200);
        // In a mesh pipeline whose pixel shader reads P0.xy and P5.x (ShaderInfo::mesh_param_link), it
        // declares those alone, each in a row of its own: 3 components after SV_Position, within the budget.
        // The HLSL front end leaves linked programs to the IR one.
        link_params(&wide_info, 2, true);
        hlsl = {};
        hlsl_ok = shader_translate(wide, sizeof(g_wide_program), wide_info, k_target, &hlsl);
        CHECK(!hlsl_ok && strstr(hlsl.error, "linked parameters"));
        hlsl.hlsl.release();
        ir_ok = shader_translate_ir(wide, sizeof(g_wide_program), wide_info, k_target, ir, &desc, &ir_out);
        const DxilSignature& s = desc.desc.outputs;
        CHECK(ir_ok && s.count == 3);
        CHECK(ir_ok && s.count == 3 && !strcmp(s.elements[1].name, "P") &&
              s.elements[1].semantic_index == 0 && s.elements[1].cols == 2 && s.elements[1].start_row == 1 &&
              s.elements[1].start_col == 0 && !strcmp(s.elements[2].name, "P") &&
              s.elements[2].semantic_index == 5 && s.elements[2].cols == 1 && s.elements[2].start_row == 2 &&
              s.elements[2].start_col == 0);
        CHECK(ir_out.vs_param_mask == 0x1FF);

        // Only the flat copy consumes P0. Its width, not the dead original's, controls the reads.
        ShaderInfo flat = grid_info();
        link_params(&flat, 0, true);
        flat.flat_remap[0] = 6;
        flat.mesh_param_link[5] = 4;
        CHECK(shader_translate_ir(k_grid_program, sizeof(k_grid_program), flat, k_target, ir, &desc, &ir_out));
        CHECK(ir_out.vs_param_mask == 0x21 && s.count == 2 && s.elements[1].semantic_index == 5 &&
              s.elements[1].cols == 3 && s.elements[1].used_mask == 7);
        flat.mesh_param_link[5] = 0;
        CHECK(!shader_translate_ir(k_grid_program, sizeof(k_grid_program), flat, k_target, ir, &desc, &ir_out));
    }
    ir_destroy(ir);
}

// --- the test ----------------------------------------------------------------------------------------

void test_shader_mesh() {
    check_refusals();

    MeshBench b = {};
    const char* why = nullptr;
    if (!gpu_init(b.g, &why)) {
        printf("skip shader mesh draws: %s\n", why);
        return;
    }
    if (!b.g.mesh || !b.g.wave32) {
        printf("skip shader mesh draws: %s\n", b.g.mesh ? "no waves of 32 lanes" : "no mesh shaders");
        gpu_release(b.g);
        return;
    }
    DxcCreateInstanceProc compiler = dxc_entry(L"dxcompiler.dll");
    DxcCreateInstanceProc validator = dxc_entry(L"dxil.dll");
    if (!compiler || FAILED(compiler(CLSID_DxcCompiler, IID_PPV_ARGS(&b.compiler)))) {
        printf("skip shader mesh draws: no dxcompiler.dll\n");
        gpu_release(b.g);
        return;
    }
    if (validator)
        validator(CLSID_DxcValidator, IID_PPV_ARGS(&b.validator));
    b.ir = ir_create();
    b.lowering = dxil_lowering_create();

    IDxcBlob* ps_dxc = dxc_compile(b, "pixel shader", k_pixel_hlsl, sizeof(k_pixel_hlsl) - 1, L"ps_6_6");
    DxilBytes ps_ir;
    bool ps_ok = ps_dxc && build_pixel_ir(b, &ps_ir);
    if (ps_ok) {
        static char ours[1024], theirs[1024];
        signature_text(ps_ir.data, ps_ir.size, "ISG1", ours, sizeof(ours));
        signature_text(ps_dxc->GetBufferPointer(), ps_dxc->GetBufferSize(), "ISG1", theirs, sizeof(theirs));
        if (!ours[0] || strcmp(ours, theirs) != 0) {
            printf("FAIL shader mesh: pixel shader input signature\n%sDXC's:\n%s", ours, theirs);
            g_failures++;
        }
    } else {
        g_failures++;
    }

    struct Case {
        const char* name;
        const u32* code;
        u32 size;
        ShaderInfo info;
        ShaderTarget target;
        u32 groups;
        u32 base; // user data slot 0
        bool whole_waves = false;
    };
    // Keep the grid's nonzero indices but set the null primitive flag from a runtime constant.
    u32 culled[ARRAY_COUNT(k_grid_program) + 1];
    constexpr u32 prim = ARRAY_COUNT(k_grid_program) - 3;
    memcpy(culled, k_grid_program, prim * sizeof(u32));
    culled[prim] = 0x381c1c10; // v_or_b32 v14, s16, v14
    memcpy(culled + prim + 1, k_grid_program + prim, 3 * sizeof(u32));
    const ShaderTarget device_target = {b.g.wave_min, b.g.wave_max, false, b.g.native16};
    const ShaderTarget k_any = {16, 64, false,
                                b.g.native16}; // a run-time lane count check (it passes on this device)
    ShaderInfo short_grid = grid_info();
    short_grid.mesh_max_primitives = 96; // last wave's first half fits, its second does not
    ShaderInfo partial = short_grid;
    partial.mesh_max_primitives = 94; // cut a live triangle, not just the degenerate last column
    const Case cases[] = {
        {"program G", k_grid_program, sizeof(k_grid_program), grid_info(), device_target, 2, 0},
        {"program G, half-wave primitive array", k_grid_program, sizeof(k_grid_program), short_grid,
         device_target, 2, 0, true},
        {"program G, partial primitive array", k_grid_program, sizeof(k_grid_program), partial,
         device_target, 2, 0, true},
        {"program G, null primitives", culled, sizeof(culled), grid_info(), device_target, 2, 0},
        {"program G, group 1 by the base", k_grid_program, sizeof(k_grid_program), grid_info(), device_target,
         1, 1},
        {"program G, lane count checked", k_grid_program, sizeof(k_grid_program), grid_info(), k_any, 2, 0},
        {"program L", k_lines_program, sizeof(k_lines_program), lines_info(), device_target, 1, 0},
        {"program L, group 2 by the base", k_lines_program, sizeof(k_lines_program), lines_info(),
         device_target, 1, 2},
    };
    u32 drawn = 0;
    for (u32 i = 0; i < ARRAY_COUNT(cases) && ps_ok; i++) {
        const Case& c = cases[i];
        IDxcBlob* ms_hlsl = build_hlsl(b, c.name, c.code, c.size, c.info, c.target);
        DxilBytes ms_dxil;
        bool built = build_dxil(b, c.name, c.code, c.size, c.info, c.target, &ms_dxil, c.whole_waves);
        if (!ms_hlsl || !built) {
            g_failures++;
            release_com(ms_hlsl);
            continue;
        }
        // The output signature DXC gives the HLSL declarations, row for row.
        static char ours[2048], theirs[2048];
        signature_text(ms_dxil.data, ms_dxil.size, "OSG1", ours, sizeof(ours));
        signature_text(ms_hlsl->GetBufferPointer(), ms_hlsl->GetBufferSize(), "OSG1", theirs, sizeof(theirs));
        if (!ours[0] || strcmp(ours, theirs) != 0) {
            printf("FAIL shader mesh: %s: output signature\n%sDXC's:\n%s", c.name, ours, theirs);
            g_failures++;
        }
        u32 user[USER_DWORDS] = {};
        user[0] = c.base;
        user[8] = c.code == culled ? 0x80000000u : GRID_USER_VALUE; // s16
        if (!draw_both_ways(b, c.name, ms_hlsl, ms_dxil, ps_dxc, ps_ir, c.groups, user))
            g_failures++;
        bool lines = c.code == k_lines_program;
        s32 covered = lines ? check_lines(g_pixels[0], c.base) : check_grid(g_pixels[0], c.base, c.groups);
        // The grid covers about half of each group's half; lines a pixel-wide zigzag.
        s32 least = lines ? TARGET_SIZE : (s32)(TARGET_SIZE * TARGET_SIZE / 8 * c.groups);
        if (c.code == culled ? covered != 0 : covered < least) {
            printf("FAIL shader mesh: %s: unexpected coverage of %d pixels\n", c.name, covered);
            g_failures++;
        }
        drawn++;
        ms_dxil.release();
        release_com(ms_hlsl);
    }
    printf("shader mesh: %u mesh programs drawn through both paths, each with DXC's and our pixel shader\n",
           drawn);

    // The wide program with a console pixel shader reading P0.xy, both from the IR front end, unlinked and
    // linked as a mesh pipeline links them (ShaderInfo::mesh_param_link): the linked pair declares P0.xy
    // alone on both sides, and the runtime must take it and draw what the unlinked pair does.
    {
        ShaderInfo ms_info = grid_info(), ps_info = flat_pixel_info();
        DxilBytes ms[2], ps[2];
        bool built = true;
        for (u32 linked = 0; linked < 2; linked++) {
            if (linked) {
                link_params(&ms_info, 2, false);
                link_params(&ps_info, 2, false);
            }
            const char* what = linked ? "wide program, linked" : "wide program";
            built = built &&
                    build_dxil(b, what, g_wide_program, sizeof(g_wide_program), ms_info, device_target,
                               &ms[linked]) &&
                    build_dxil(b, what, k_flat_pixel_program, sizeof(k_flat_pixel_program), ps_info,
                               device_target, &ps[linked]);
        }
        u32 user[USER_DWORDS] = {};
        user[8] = GRID_USER_VALUE; // s16
        bool drew = built;
        for (u32 linked = 0; linked < 2 && drew; linked++) {
            MeshDraw d = {};
            d.ms = ms[linked].data;
            d.ms_size = ms[linked].size;
            d.ps = ps[linked].data;
            d.ps_size = ps[linked].size;
            d.user = user;
            d.user_dwords = USER_DWORDS;
            d.groups = 2;
            d.size = TARGET_SIZE;
            drew = draw_mesh(b.g, linked ? "wide program, linked" : "wide program", d, g_pixels[linked]);
        }
        u32 covered = 0;
        for (u32 i = 0; i < TARGET_SIZE * TARGET_SIZE; i++)
            covered += g_pixels[0][i * 4 + 3] != 0.0f;
        if (!drew || memcmp(g_pixels[0], g_pixels[1], sizeof(g_pixels[0])) != 0 ||
            covered < TARGET_SIZE * TARGET_SIZE / 8 * 2) {
            printf("FAIL shader mesh: the linked wide program and pixel shader don't draw as unlinked\n");
            g_failures++;
        }
        for (u32 i = 0; i < 2; i++) {
            ms[i].release();
            ps[i].release();
        }
    }
    ps_ir.release();
    release_com(ps_dxc);
    dxil_lowering_destroy(b.lowering);
    ir_destroy(b.ir);
    release_com(b.validator);
    release_com(b.compiler);
    gpu_release(b.g);
}
