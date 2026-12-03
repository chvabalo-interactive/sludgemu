// Console ID3D12PipelineState.
//
// Console pipeline states carry console GPU code, translated by gpu/shader_programs, and
// fixed-function state as hardware registers, decoded here into desktop descriptions. Desktop
// pipelines also depend on the formats drawn to, which console pipelines leave to the bound
// targets: they are made on a worker thread when a draw first uses a set of formats, and the draw
// waits for them (and for the programs). A console never skips a draw, and one pass of a multi-pass
// effect left out looks broken where a late frame only looks late. Waits for draws are bounded, though
// (by the budget in gpu/shader_schedule.h: titles take a long stall for a hang); a draw whose pipeline
// isn't made by the end of its wait is skipped, and the pipeline made urgently, for the next frames.
// Dispatches wait until their pipeline is made: GPU work reading what a skipped one didn't write hangs
// or faults the GPU.
//
// So that draws seldom wait, the formats each pipeline was drawn with are remembered, in memory and in
// the shader cache's record log, by the pipeline's identity (its programs and fixed-function state).
// A pipeline created with an identity drawn with before, in this run or an earlier one, gets those
// desktop pipelines made in the background once its programs are built; compute pipelines, which have
// one desktop pipeline, always get it made then. A pipeline equal to one still alive (created again, or
// derived without changes) uses that one's desktop pipelines.
//
// (The formats aren't predicted from the console pipeline itself: its packet holds them only in
// hardware encodings, which don't tell the desktop format of the view bound (sRGB or not, the stand-in
// formats), and titles create tens of thousands of pipelines they never draw with; desktop pipelines
// for all of them would cost minutes of driver compilation and gigabytes of memory.)
//
// Desktop pipelines themselves aren't kept on disk here: drivers keep compiled pipelines in disk
// caches of their own, keyed by the same inputs, so remaking one drawn in an earlier run is quick. A
// pipeline library (ID3D12PipelineLibrary) would duplicate that as one blob, written whole and thrown
// away whenever the driver changes. What it takes to make each desktop compute pipeline again without
// the title (its program, its desktop root signature) goes to the pipeline book, with the time the
// driver took over it: with a cold driver cache they are made before the title starts
// (gpu/pipeline_warmup.h).

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "gpu/formats.h"
#include "gpu/gpu.h"
#include "gpu/pipeline_book.h"
#include "gpu/shader_programs.h"
#include "gpu/shader_schedule.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/d3d12_tables.h"
#include "shader/console_container.h"

static_assert(offsetof(ConsolePipelineState, packet) == 0x10, "pipeline state layout");
static_assert(offsetof(ConsolePipelineState, root_signature) == 0x30,
              "pipeline state state follows the public members");

static const GUID* const k_pipeline_state_iids[] = {&__uuidof(ID3D12Object), &__uuidof(ID3D12DeviceChild),
                                                    &__uuidof(ID3D12Pageable),
                                                    &__uuidof(ID3D12PipelineState)};

static void pipeline_state_destroy(void* object);

static const ConsoleClass k_pipeline_state_class = {
    "ID3D12PipelineState", k_pipeline_state_iids, ARRAY_COUNT(k_pipeline_state_iids), pipeline_state_destroy};

static void* const* g_pipeline_state_table = nullptr;
static ID3D12Device* g_device = nullptr;
static ID3D12Device2* g_device2 = nullptr; // pipeline state streams (mesh pipelines)
static bool g_logic_ops = false;            // the device has output merger logic operations
static bool g_alpha_blend_factor = false;   // the blend constant's alpha can be a color factor

static void unlist_pipeline(ConsolePipelineState* pso);

static void pipeline_state_destroy(void* object) {
    ConsolePipelineState* pso = (ConsolePipelineState*)object;
    unlist_pipeline(pso);
    if (pso->twin)
        console_release(pso->twin);
    for (u32 i = 0; i < (u32)pso->variant_count; i++)
        gpu_retire(pso->variants[i].desktop);
    if (pso->root_signature)
        console_release(pso->root_signature);
}

static void load_known_variants();

// --- entries -----------------------------------------------------------------------------------------
//
// Pipelines are console shader programs translated into desktop pipelines made per draw formats, so
// there is no one desktop pipeline to describe or cache, and the console programs stay as the title
// gave them. These entries report that they can't, which titles treat as for any optional feature.

// Cached blobs serve the driver that made them: a desktop pipeline's would be no use to a console title.
static HRESULT WINAPI pipeline_get_cached_blob(ConsolePipelineState*, void** blob) {
    if (blob)
        *blob = nullptr;
    LOG_W_ONCE("d3d12", "GetCachedBlob: pipeline caching is done by sludgemu's shader cache; no blob");
    return DXGI_ERROR_UNSUPPORTED;
}

// The descriptions the pipeline was made from aren't kept (only what translation needs).
static HRESULT WINAPI pipeline_get_graphics_desc(ConsolePipelineState*, void*, void*, UINT, void*, void*) {
    LOG_W_ONCE("d3d12", "GetGraphicsDesc: pipeline descriptions aren't kept; refused");
    return E_NOTIMPL;
}

static HRESULT WINAPI pipeline_get_compute_desc(ConsolePipelineState*, void*, void*, UINT) {
    LOG_W_ONCE("d3d12", "GetComputeDesc: pipeline descriptions aren't kept; refused");
    return E_NOTIMPL;
}

// Console compiler and hardware details of the pipeline (register use, packets).
static HRESULT WINAPI pipeline_get_information_x(ConsolePipelineState*, UINT, UINT64, void** blob) {
    if (blob)
        *blob = nullptr;
    LOG_W_ONCE("d3d12", "GetInformationX: console pipeline details don't exist for translated pipelines");
    return E_NOTIMPL;
}

static HRESULT WINAPI pipeline_set_option_x(ConsolePipelineState*, UINT type, UINT64, UINT, const void*) {
    LOG_W_ONCE("d3d12", "SetOptionX(%u): console pipeline options aren't supported; ignored", type);
    return E_NOTIMPL;
}

// Replacing a pipeline's shader code would need its programs translated again; draws keep the code
// the pipeline was made with.
static HRESULT WINAPI pipeline_patch_shaders_x(ConsolePipelineState*, const void*, const void*, const void*,
                                               const void*, const void*, const void*, const void*,
                                               const void*) {
    LOG_W_ONCE("d3d12", "PatchShadersX: patched shader code isn't translated; the pipeline keeps its code");
    return E_NOTIMPL;
}

static const ConsoleEntry k_pipeline_state_impl[] = {
    CONSOLE_ENTRY(8, pipeline_get_cached_blob),   CONSOLE_ENTRY(9, pipeline_get_graphics_desc),
    CONSOLE_ENTRY(10, pipeline_get_compute_desc), CONSOLE_ENTRY(11, pipeline_get_information_x),
    CONSOLE_ENTRY(12, pipeline_set_option_x),     CONSOLE_ENTRY(13, pipeline_patch_shaders_x),
};

void console_pipeline_state_init() {
    g_pipeline_state_table = console_build_table("ID3D12PipelineState", k_pipeline_state_entries,
                                                 ARRAY_COUNT(k_pipeline_state_entries), k_pipeline_state_impl,
                                                 ARRAY_COUNT(k_pipeline_state_impl));
    g_device = gpu_device(); // opens the shader cache, which holds the variants drawn before
    if (FAILED(g_device->QueryInterface(IID_PPV_ARGS(&g_device2))))
        g_device2 = nullptr;
    D3D12_FEATURE_DATA_D3D12_OPTIONS o0 = {};
    g_logic_ops = SUCCEEDED(g_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o0, sizeof(o0))) &&
                  o0.OutputMergerLogicOp;
    D3D12_FEATURE_DATA_D3D12_OPTIONS13 o13 = {};
    g_alpha_blend_factor =
        SUCCEEDED(g_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13, &o13, sizeof(o13))) &&
        o13.AlphaBlendFactorSupported;
    load_known_variants();
}

static ConsolePipelineState* new_pipeline_state(bool compute, void* root_signature, const void* packet,
                                                usize packet_size) {
    ConsolePipelineState* pso = (ConsolePipelineState*)console_alloc(
        sizeof(ConsolePipelineState), &k_pipeline_state_class, g_pipeline_state_table, nullptr);
    if (packet)
        memcpy(pso->packet, packet, packet_size < sizeof(pso->packet) ? packet_size : sizeof(pso->packet));
    pso->compute = compute;
    InitializeSRWLock(&pso->lock);
    if (root_signature && console_try_add_ref(root_signature))
        pso->root_signature = (ConsoleRootSignature*)root_signature;
    return pso;
}

// --- fixed-function state from registers -------------------------------------------------------------

// Hardware stencil operations by D3D12_STENCIL_OP (from 1), and blend combine functions by
// D3D12_BLEND_OP (from 1).
static const u8 k_stencil_ops[8] = {0, 1, 3, 5, 6, 7, 8, 9};
static const u8 k_blend_ops[5] = {0, 1, 4, 2, 3};

static D3D12_STENCIL_OP stencil_op(u32 hw) {
    for (u32 i = 0; i < ARRAY_COUNT(k_stencil_ops); i++)
        if (k_stencil_ops[i] == hw)
            return (D3D12_STENCIL_OP)(i + 1);
    LOG_W_ONCE("d3d12", "stencil operation %u has no desktop equivalent; kept as KEEP", hw);
    return D3D12_STENCIL_OP_KEEP;
}

static D3D12_BLEND_OP blend_op(u32 hw) {
    for (u32 i = 0; i < ARRAY_COUNT(k_blend_ops); i++)
        if (k_blend_ops[i] == hw)
            return (D3D12_BLEND_OP)(i + 1);
    return D3D12_BLEND_OP_ADD;
}

// The logic operation by the ROP3 code (the console names copy as 0xCC).
static D3D12_LOGIC_OP logic_op(u32 rop3) {
    switch (rop3) {
    case 0x00:
        return D3D12_LOGIC_OP_CLEAR;
    case 0x11:
        return D3D12_LOGIC_OP_NOR;
    case 0x22:
        return D3D12_LOGIC_OP_AND_INVERTED;
    case 0x33:
        return D3D12_LOGIC_OP_COPY_INVERTED;
    case 0x44:
        return D3D12_LOGIC_OP_AND_REVERSE;
    case 0x55:
        return D3D12_LOGIC_OP_INVERT;
    case 0x66:
        return D3D12_LOGIC_OP_XOR;
    case 0x77:
        return D3D12_LOGIC_OP_NAND;
    case 0x88:
        return D3D12_LOGIC_OP_AND;
    case 0x99:
        return D3D12_LOGIC_OP_EQUIV;
    case 0xAA:
        return D3D12_LOGIC_OP_NOOP;
    case 0xBB:
        return D3D12_LOGIC_OP_OR_INVERTED;
    case 0xDD:
        return D3D12_LOGIC_OP_OR_REVERSE;
    case 0xEE:
        return D3D12_LOGIC_OP_OR;
    case 0xFF:
        return D3D12_LOGIC_OP_SET;
    default:
        return D3D12_LOGIC_OP_COPY;
    }
}

static u32 reg(const u8* context, u32 offset) {
    u32 v;
    memcpy(&v, context + offset, 4);
    return v;
}

static f32 reg_f32(const u8* context, u32 offset) {
    f32 v;
    memcpy(&v, context + offset, 4);
    return v;
}

// Context register block offsets.
#define CTX_COLOR_CONTROL   36 // CB_COLOR_CONTROL (ROP3 in bits 16..23)
#define CTX_CLIP_CONTROL    68 // PA_CL_CLIP_CNTL
#define CTX_MODE_CONTROL    72 // PA_SU_SC_MODE_CNTL
#define CTX_BIAS_CLAMP      84 // polygon offset clamp, scale (x16), offset
#define CTX_BIAS_SLOPE      88
#define CTX_BIAS_OFFSET     92
#define CTX_DEPTH_CONTROL   96  // DB_DEPTH_CONTROL
#define CTX_STENCIL_CONTROL 100 // DB_STENCIL_CONTROL
#define CTX_STENCIL_MASKS   104 // front ref, read mask, write mask, op value; then back
#define CTX_ALPHA_TO_MASK   112
#define CTX_TARGET_MASK     116 // CB_TARGET_MASK: 4 bits per target
#define CTX_BLEND_CONTROL   120 // CB_BLEND0_CONTROL..CB_BLEND7_CONTROL
#define CTX_SIZE            156

static void decode_fixed_state(const u8* ctx, const u8* metadata, PipelineFixedState* f) {
    D3D12_DEPTH_STENCIL_DESC& ds = f->depth_stencil;
    u32 depth = reg(ctx, CTX_DEPTH_CONTROL);
    u32 stencil = reg(ctx, CTX_STENCIL_CONTROL);
    ds.StencilEnable = depth & 1;
    ds.DepthEnable = (depth >> 1) & 1;
    ds.DepthWriteMask = (depth >> 2) & 1 ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    ds.DepthFunc = (D3D12_COMPARISON_FUNC)(((depth >> 4) & 7) + 1);
    ds.StencilReadMask = ctx[CTX_STENCIL_MASKS + 1];
    ds.StencilWriteMask = ctx[CTX_STENCIL_MASKS + 2];
    ds.FrontFace.StencilFailOp = stencil_op(stencil & 0xF);
    ds.FrontFace.StencilPassOp = stencil_op((stencil >> 4) & 0xF);
    ds.FrontFace.StencilDepthFailOp = stencil_op((stencil >> 8) & 0xF);
    ds.FrontFace.StencilFunc = (D3D12_COMPARISON_FUNC)(((depth >> 8) & 7) + 1);
    // Back faces have their own stencil state only when enabled for them (bit 7); otherwise the
    // front state applies to both (vector fills draw both windings with culling off).
    if ((depth >> 7) & 1) {
        ds.BackFace.StencilFailOp = stencil_op((stencil >> 12) & 0xF);
        ds.BackFace.StencilPassOp = stencil_op((stencil >> 16) & 0xF);
        ds.BackFace.StencilDepthFailOp = stencil_op((stencil >> 20) & 0xF);
        ds.BackFace.StencilFunc = (D3D12_COMPARISON_FUNC)(((depth >> 20) & 7) + 1);
    } else {
        ds.BackFace = ds.FrontFace;
    }

    D3D12_RASTERIZER_DESC& rs = f->rasterizer;
    u32 mode = reg(ctx, CTX_MODE_CONTROL);
    rs.FillMode = (D3D12_FILL_MODE)(((mode >> 8) & 7) + 1);
    if (rs.FillMode != D3D12_FILL_MODE_WIREFRAME && rs.FillMode != D3D12_FILL_MODE_SOLID)
        rs.FillMode = D3D12_FILL_MODE_SOLID;
    rs.CullMode = (mode & 3) == 0 ? D3D12_CULL_MODE_NONE
                  : (mode & 1)    ? D3D12_CULL_MODE_FRONT
                                  : D3D12_CULL_MODE_BACK;
    rs.FrontCounterClockwise = ((mode >> 2) & 1) == 0;
    rs.DepthBias = (INT)reg_f32(ctx, CTX_BIAS_OFFSET);
    rs.DepthBiasClamp = reg_f32(ctx, CTX_BIAS_CLAMP);
    rs.SlopeScaledDepthBias = reg_f32(ctx, CTX_BIAS_SLOPE) * 0.0625f;
    rs.DepthClipEnable = ((reg(ctx, CTX_CLIP_CONTROL) >> 26) & 1) == 0;
    u8 flags = metadata[44];
    rs.MultisampleEnable = (flags >> 1) & 1;
    rs.AntialiasedLineEnable = (flags >> 2) & 1;
    rs.ForcedSampleCount = metadata[42] & 0xF;
    rs.ConservativeRaster = (flags >> 3) & 1 ? D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON
                                             : D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;

    D3D12_BLEND_DESC& b = f->blend;
    b.AlphaToCoverageEnable = reg(ctx, CTX_ALPHA_TO_MASK) & 1;
    b.IndependentBlendEnable = TRUE;
    D3D12_LOGIC_OP logic = logic_op(ctx[CTX_COLOR_CONTROL + 2]);
    u32 target_mask = reg(ctx, CTX_TARGET_MASK);
    for (u32 i = 0; i < 8; i++) {
        D3D12_RENDER_TARGET_BLEND_DESC& t = b.RenderTarget[i];
        u32 c = reg(ctx, CTX_BLEND_CONTROL + 4 * i);
        t.BlendEnable = (c >> 30) & 1;
        t.SrcBlend = (D3D12_BLEND)((c & 0x1F) + 1);
        t.BlendOp = blend_op((c >> 5) & 7);
        t.DestBlend = (D3D12_BLEND)(((c >> 8) & 0x1F) + 1);
        t.SrcBlendAlpha = (D3D12_BLEND)(((c >> 16) & 0x1F) + 1);
        t.BlendOpAlpha = blend_op((c >> 21) & 7);
        t.DestBlendAlpha = (D3D12_BLEND)(((c >> 24) & 0x1F) + 1);
        // Without separate alpha factors the color ones apply to alpha as well.
        if (!((c >> 29) & 1)) {
            t.SrcBlendAlpha = t.SrcBlend;
            t.DestBlendAlpha = t.DestBlend;
            t.BlendOpAlpha = t.BlendOp;
        }
        t.LogicOpEnable = !((c >> 31) & 1) && logic != D3D12_LOGIC_OP_COPY;
        t.LogicOp = logic;
        t.RenderTargetWriteMask = (UINT8)((target_mask >> (4 * i)) & 0xF);
        if (t.LogicOpEnable)
            t.BlendEnable = FALSE;
    }
    // This is the console state as the hardware holds it, per target. The desktop rules (formats
    // that can't blend, dual-source and logic operations shared by all targets) are applied when a
    // variant is made for the formats drawn to: desktop_blend.
}

// --- creation ----------------------------------------------------------------------------------------

static void pipeline_created(ConsolePipelineState* pso);

// The pixel shader of a vertex or mesh pipeline, if it has one.
static void request_pixel_program(ConsolePipelineState* pso, const ConsoleSerializedPipeline* s,
                                  const ConsoleGraphicsShaders& g) {
    const ConsoleSerializedShader& ps = s->stages[HW_STAGE_PS];
    if (!ps.code || !ps.code_size)
        return;
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_PIXEL;
    console_user_data_layout(pso->root_signature->layout, CONSOLE_FIRST_ROOT_SGPR_GRAPHICS, &info);
    info.user_sgprs = g.ps_user_sgprs;
    info.ps_input_addr = g.ps_input_ena;
    info.ps_color_format = g.ps_color_format;
    pso->programs[1] = shader_program_get(ps.code, (u32)ps.code_size, info);
}

static void request_graphics_programs(ConsolePipelineState* pso, const ConsoleSerializedPipeline* s,
                                      const ConsoleGraphicsShaders& g) {
    const ConsoleRootSignature* rs = pso->root_signature;
    const ConsoleSerializedShader& vs = s->stages[HW_STAGE_VS];
    if (!rs || !vs.code || !vs.code_size)
        return;
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_VERTEX;
    console_user_data_layout(rs->layout, CONSOLE_FIRST_ROOT_SGPR_GRAPHICS, &info);
    info.user_sgprs = g.vs_user_sgprs;
    info.element_count = g.element_count;
    memcpy(info.elements, g.elements, sizeof(info.elements));
    info.vs_out_cntl = g.vs_out_cntl;
    pso->programs[0] = shader_program_get(vs.code, (u32)vs.code_size, info);
    request_pixel_program(pso, s, g);
    pso->translated = pso->programs[0] != nullptr;
}

// --- mesh pipelines ----------------------------------------------------------------------------------

// Mesh pipelines run the mesh shader in the geometry stage. Its user SGPRs start at s8 (s0..s7 hold
// console launch state) and root parameters at s16 (s8..s15 are the console driver's), so the root
// signature's user data has to end where the packet's user SGPR count does: a driver value past it
// would make the translated program expect root constants the desktop signature doesn't give. The
// translator refuses such programs (ShaderInfo::mesh_root_end), but they and the pixel program are still
// requested so that SLUDGE_SHADER_DUMP keeps them: their code shows what the extra SGPRs are.
static void request_mesh_programs(ConsolePipelineState* pso, const ConsoleSerializedPipeline* s,
                                  const ConsoleGraphicsShaders& g) {
    const ConsoleRootSignature* rs = pso->root_signature;
    const ConsoleSerializedShader& ms = s->stages[HW_STAGE_GS];
    pso->mesh = true;
    if (!rs) { // the user data layout is unknown without one
        LOG_W_ONCE("d3d12", "a mesh pipeline without a root signature; draws with it are skipped");
        return;
    }
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_MESH;
    u32 root_end = console_user_data_layout(rs->layout, CONSOLE_MESH_FIRST_ROOT_SGPR, &info);
    if (root_end != CONSOLE_MESH_FIRST_USER_SGPR + g.gs_user_sgprs)
        LOG_W_ONCE(
            "d3d12",
            "a mesh pipeline's root data ends at s%u, but its user SGPRs at s%u: its mesh shader isn't "
            "translated",
            root_end, CONSOLE_MESH_FIRST_USER_SGPR + g.gs_user_sgprs);
    info.mesh_root_end = (u8)root_end;
    info.user_sgpr_first = CONSOLE_MESH_FIRST_USER_SGPR;
    info.user_sgprs = g.gs_user_sgprs;
    info.wave_size = 64;
    info.lds_bytes = g.mesh_lds_bytes;
    info.mesh_topology = g.primitive_topology_type;
    info.mesh_threads = g.mesh_threads;
    info.mesh_max_vertices = g.mesh_max_vertices;
    info.mesh_max_primitives = g.mesh_max_primitives;
    info.vs_out_cntl = g.vs_out_cntl;
    pso->programs[0] = shader_program_get(ms.code, (u32)ms.code_size, info);
    request_pixel_program(pso, s, g);
    pso->translated = pso->programs[0] != nullptr;
}

// Whether any stage but the pixel and geometry stages has code.
static bool other_stages(const ConsoleSerializedPipeline* s) {
    for (u32 i = 0; i < HW_STAGE_COUNT; i++)
        if (i != HW_STAGE_PS && i != HW_STAGE_GS && s->stages[i].code && s->stages[i].code_size)
            return true;
    return false;
}

static u32 stage_mask(const ConsoleSerializedPipeline* s) {
    u32 mask = 0;
    for (u32 i = 0; i < HW_STAGE_COUNT; i++)
        if (s->stages[i].code && s->stages[i].code_size)
            mask |= 1u << i;
    return mask;
}

HRESULT console_deserialize_pipeline_state(ConsoleDevice*, bool compute, const ConsoleSerializedPipeline* s,
                                           REFIID iid, void** out) {
    if (!s || !s->packet)
        return E_INVALIDARG;
    if (!out)
        return E_POINTER;
    ConsolePipelineState* pso = new_pipeline_state(compute, s->root_signature, s->packet, s->packet_size);
    if (compute) {
        ConsoleComputeShader c;
        const ConsoleSerializedShader& cs = s->stages[0];
        if (pso->root_signature && cs.code && console_parse_compute(s->packet, s->packet_size, &c)) {
            ShaderInfo info;
            memset(&info, 0, sizeof(info));
            info.stage = SHADER_COMPUTE;
            console_user_data_layout(pso->root_signature->layout, CONSOLE_FIRST_ROOT_SGPR_COMPUTE, &info);
            info.user_sgprs = c.user_sgprs;
            memcpy(info.threads, c.threads, sizeof(info.threads));
            info.group_id_mask = c.group_id_mask;
            info.thread_id_count = c.thread_id_count;
            info.lds_bytes = c.lds_bytes;
            info.wave_size = c.wave32 ? 32 : 64;
            pso->programs[0] = shader_program_get(cs.code, (u32)cs.code_size, info);
            pso->translated = pso->programs[0] != nullptr;
            pipeline_created(pso);
        } else {
            LOG_W_ONCE("d3d12",
                       "compute pipeline in an unknown serialized form; dispatches with it are skipped");
        }
        return console_return(pso, iid, out);
    }
    ConsoleGraphicsShaders g;
    usize context = console_graphics_context_offset(s->packet, s->packet_size);
    if (!s->metadata ||
        !console_parse_graphics(s->packet, s->packet_size, s->metadata, s->metadata_size, &g) ||
        context + CTX_SIZE > s->packet_size) {
        LOG_W_ONCE("d3d12", "graphics pipeline in an unknown serialized form (%s); draws with it are skipped",
                   !s->metadata ? "no metadata"
                   : g.error    ? g.error
                                : "packet shorter than its context registers");
        return console_return(pso, iid, out);
    }
    PipelineFixedState& f = pso->fixed;
    decode_fixed_state((const u8*)s->packet + context, (const u8*)s->metadata, &f);
    f.sample_mask = g.sample_mask;
    f.topology_type = (D3D12_PRIMITIVE_TOPOLOGY_TYPE)g.primitive_topology_type;
    if (f.topology_type >= D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH) { // no tessellation stages here
        LOG_W_ONCE("d3d12", "pipeline with console primitive topology type %u; drawn as triangles",
                   f.topology_type);
        f.topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    }
    f.strip_cut = (D3D12_INDEX_BUFFER_STRIP_CUT_VALUE)(((const u8*)s->metadata)[39] & 3);
    f.element_count = g.element_count;
    memcpy(f.elements, g.elements, sizeof(f.elements));
    memcpy(f.element_per_instance, g.element_per_instance, sizeof(f.element_per_instance));
    memcpy(f.element_step_rate, g.element_step_rate, sizeof(f.element_step_rate));
    const ConsoleSerializedShader& gs = s->stages[HW_STAGE_GS];
    if (console_mesh_pipeline(g, gs.code && gs.code_size, other_stages(s))) {
        request_mesh_programs(pso, s, g);
    } else if (g.geometry) {
        LOG_W_ONCE(
            "d3d12",
            "geometry-stage pipeline (stages 0x%x, %u input elements) not translated; draws with it are "
            "skipped",
            stage_mask(s), g.element_count);
    } else {
        request_graphics_programs(pso, s, g);
    }
    pipeline_created(pso);
    return console_return(pso, iid, out);
}

// --- pipeline state streams --------------------------------------------------------------------------

// Stream subobjects: a type, then its description at its natural alignment; each subobject starts
// pointer-aligned. Types through the mesh shader are desktop's (same descriptions); the console adds
// its own after them, skipped by size.
enum StreamSubobject : u32 {
    STREAM_ROOT_SIGNATURE = 0,
    STREAM_VS = 1,
    STREAM_PS = 2,
    STREAM_DS = 3,
    STREAM_HS = 4,
    STREAM_GS = 5,
    STREAM_CS = 6,
    STREAM_BLEND = 8,
    STREAM_SAMPLE_MASK = 9,
    STREAM_RASTERIZER = 10,
    STREAM_DEPTH_STENCIL = 11,
    STREAM_INPUT_LAYOUT = 12,
    STREAM_STRIP_CUT = 13,
    STREAM_TOPOLOGY_TYPE = 14,
    STREAM_DEPTH_STENCIL1 = 21,
    STREAM_AS = 23,
    STREAM_MS = 24,
};

static const u16 k_subobject_size[30] = {8,  16, 16, 16, 16, 16, 16, 32, 328, 4,  44, 52, 16, 4,  4,
                                         36, 4,  8,  4,  16, 4,  56, 24, 16,  16, 32, 24, 60, 12, 24};
static const u8 k_subobject_align[30] = {8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 8, 4, 4,
                                         4, 4, 4, 4, 8, 4, 4, 8, 8, 8, 4, 4, 4, 4, 4};

struct StreamPipeline {
    ConsoleRootSignature* root_signature;
    D3D12_SHADER_BYTECODE vs, ps;
    D3D12_INPUT_LAYOUT_DESC layout; // the title's, valid while the pipeline is made
    PipelineFixedState fixed;
};

// D3D12's defaults for what a stream leaves out.
static void default_fixed_state(PipelineFixedState* f) {
    memset(f, 0, sizeof(*f));
    for (u32 i = 0; i < 8; i++) {
        D3D12_RENDER_TARGET_BLEND_DESC& rt = f->blend.RenderTarget[i];
        rt.SrcBlend = rt.SrcBlendAlpha = D3D12_BLEND_ONE;
        rt.DestBlend = rt.DestBlendAlpha = D3D12_BLEND_ZERO;
        rt.BlendOp = rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }
    f->rasterizer.FillMode = D3D12_FILL_MODE_SOLID;
    f->rasterizer.CullMode = D3D12_CULL_MODE_BACK;
    f->rasterizer.DepthClipEnable = TRUE;
    f->depth_stencil.DepthEnable = TRUE;
    f->depth_stencil.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    f->depth_stencil.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    f->depth_stencil.StencilReadMask = f->depth_stencil.StencilWriteMask = 0xFF;
    D3D12_DEPTH_STENCILOP_DESC op = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
                                     D3D12_COMPARISON_FUNC_ALWAYS};
    f->depth_stencil.FrontFace = f->depth_stencil.BackFace = op;
    f->sample_mask = UINT_MAX;
    f->topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
}

static void input_layout(const D3D12_INPUT_LAYOUT_DESC& layout, PipelineFixedState* f) {
    u32 next[D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT] = {};
    for (u32 i = 0; i < layout.NumElements && f->element_count < SHADER_MAX_VERTEX_ELEMENTS; i++) {
        const D3D12_INPUT_ELEMENT_DESC& e = layout.pInputElementDescs[i];
        u32 slot = e.InputSlot % D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT;
        u32 offset = e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT ? next[slot] : e.AlignedByteOffset;
        next[slot] = offset + format_info(e.Format).bytes_per_element;
        u32 n = f->element_count++;
        f->elements[n] = {(u8)slot, offset, (u32)e.Format};
        f->element_per_instance[n] = e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        f->element_step_rate[n] = e.InstanceDataStepRate;
    }
}

// Reads the stream; false (with the reason) for what isn't translated.
static bool read_stream(const D3D12_PIPELINE_STATE_STREAM_DESC* desc, StreamPipeline* out, const char** why) {
    memset(out, 0, sizeof(*out));
    default_fixed_state(&out->fixed);
    const u8* base = (const u8*)desc->pPipelineStateSubobjectStream;
    usize at = 0;
    while (at + 4 <= desc->SizeInBytes) {
        u32 type;
        memcpy(&type, base + at, 4);
        if (type >= ARRAY_COUNT(k_subobject_size)) {
            *why = "a subobject of an unknown type";
            return false;
        }
        usize inner = ALIGN_UP(at + 4, (usize)k_subobject_align[type]);
        if (inner + k_subobject_size[type] > desc->SizeInBytes) {
            *why = "a truncated subobject";
            return false;
        }
        const void* p = base + inner;
        switch (type) {
        case STREAM_ROOT_SIGNATURE:
            memcpy(&out->root_signature, p, sizeof(void*));
            break;
        case STREAM_VS:
            memcpy(&out->vs, p, sizeof(out->vs));
            break;
        case STREAM_PS:
            memcpy(&out->ps, p, sizeof(out->ps));
            break;
        case STREAM_DS:
        case STREAM_HS:
        case STREAM_GS:
        case STREAM_CS:
        case STREAM_AS:
        case STREAM_MS: {
            D3D12_SHADER_BYTECODE b;
            memcpy(&b, p, sizeof(b));
            if (b.BytecodeLength) {
                *why = "tessellation, geometry, mesh or compute stages";
                return false;
            }
            break;
        }
        case STREAM_BLEND:
            memcpy(&out->fixed.blend, p, sizeof(out->fixed.blend));
            break;
        case STREAM_SAMPLE_MASK:
            memcpy(&out->fixed.sample_mask, p, 4);
            break;
        case STREAM_RASTERIZER:
            memcpy(&out->fixed.rasterizer, p, sizeof(out->fixed.rasterizer));
            break;
        case STREAM_DEPTH_STENCIL:
            memcpy(&out->fixed.depth_stencil, p, sizeof(out->fixed.depth_stencil));
            break;
        case STREAM_DEPTH_STENCIL1: // the same description with depth bounds after it
            memcpy(&out->fixed.depth_stencil, p, sizeof(out->fixed.depth_stencil));
            break;
        case STREAM_INPUT_LAYOUT: {
            D3D12_INPUT_LAYOUT_DESC layout;
            memcpy(&layout, p, sizeof(layout));
            input_layout(layout, &out->fixed);
            out->layout = layout;
            break;
        }
        case STREAM_STRIP_CUT:
            memcpy(&out->fixed.strip_cut, p, 4);
            break;
        case STREAM_TOPOLOGY_TYPE:
            memcpy(&out->fixed.topology_type, p, 4);
            break;
        default:
            break; // formats, sample description, flags and console extensions: not needed here
        }
        at = ALIGN_UP(inner + k_subobject_size[type], (usize)8);
    }
    if (!out->vs.pShaderBytecode || !out->vs.BytecodeLength) {
        *why = "no vertex shader";
        return false;
    }
    return true;
}

// Container vertex shaders leave loading their inputs to the driver's fetch subroutine, which loads
// each input layout element the shader has an input for (matched by semantic) into that input's
// registers.
static void fetch_layout(const D3D12_INPUT_LAYOUT_DESC& layout, const ConsoleContainerShader& vs,
                         ShaderInfo* info) {
    for (u32 i = 0; i < layout.NumElements && i < SHADER_MAX_VERTEX_ELEMENTS; i++) {
        const D3D12_INPUT_ELEMENT_DESC& e = layout.pInputElementDescs[i];
        for (u32 k = 0; e.SemanticName && k < vs.input_count; k++) {
            const ContainerInput& in = vs.inputs[k];
            if (in.semantic_index != e.SemanticIndex || _stricmp(in.semantic, e.SemanticName) != 0)
                continue;
            u32 vgpr = CONTAINER_FETCH_FIRST_VGPR + 4u * in.reg;
            if (in.mask && vgpr + 4 <= 256) {
                info->fetch_vgpr[i] = (u8)vgpr;
                info->fetch_components[i] = in.mask & 8 ? 4 : in.mask & 4 ? 3 : in.mask & 2 ? 2 : 1;
            }
            break;
        }
    }
}

// Parameter exports and pixel shader attributes are numbered by register, system values left out; pixel
// shader inputs the code never reads (`used_only`) get no attribute.
static u32 register_rank(const ContainerInput* list, u32 count, u8 reg, bool used_only) {
    bool below[256] = {};
    u32 rank = 0;
    for (u32 i = 0; i < count; i++)
        if (list[i].reg < reg && !below[list[i].reg] && (!used_only || list[i].used)) {
            below[list[i].reg] = true;
            rank++;
        }
    return rank;
}

// The console runtime links container pipelines by semantic: a pixel shader input reads the export of the
// vertex shader output with its semantic. Links translation can't express (a semantic the vertex shader
// doesn't output, values at other components, two attributes from one export) leave attribute i reading
// export i.
static void link_pixel_inputs(const ConsoleContainerShader& vs, const ConsoleContainerShader& ps,
                              ShaderInfo* info) {
    u8 link[32] = {};
    u32 used = 0;
    bool moved = false;
    for (u32 k = 0; k < ps.input_count; k++) {
        const ContainerInput& in = ps.inputs[k];
        if (!in.used)
            continue;
        const ContainerInput* out = nullptr;
        for (u32 j = 0; j < vs.output_count && !out; j++)
            if (vs.outputs[j].semantic_index == in.semantic_index &&
                _stricmp(vs.outputs[j].semantic, in.semantic) == 0)
                out = &vs.outputs[j];
        if (!out || (in.mask & (0u - in.mask)) != (out->mask & (0u - out->mask)))
            return;
        u32 attr = register_rank(ps.inputs, ps.input_count, in.reg, true);
        u32 param = register_rank(vs.outputs, vs.output_count, out->reg, false);
        if (attr >= 32 || param >= 32 || (link[attr] ? link[attr] != param + 1 : (used >> param) & 1))
            return;
        used |= 1u << param;
        link[attr] = (u8)(param + 1);
        moved |= attr != param;
    }
    if (moved)
        memcpy(info->ps_input_param, link, sizeof(link));
}

// Programs from the stream's shader containers.
static bool request_stream_programs(ConsolePipelineState* pso, const StreamPipeline& sp, const char** why) {
    const ConsoleRootSignature* rs = pso->root_signature;
    if (!rs) {
        *why = "no root signature";
        return false;
    }
    ConsoleContainerShader vs, ps;
    if (!console_container_open(sp.vs.pShaderBytecode, sp.vs.BytecodeLength, SHADER_VERTEX, &vs, why))
        return false;
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_VERTEX;
    console_user_data_layout(rs->layout, CONSOLE_FIRST_ROOT_SGPR_GRAPHICS, &info);
    info.user_sgprs = vs.user_sgprs;
    info.vs_out_cntl = vs.vs_out_cntl;
    info.element_count = pso->fixed.element_count;
    memcpy(info.elements, pso->fixed.elements, sizeof(info.elements));
    fetch_layout(sp.layout, vs, &info);
    pso->programs[0] = shader_program_get(vs.code, vs.code_size, info);
    if (sp.ps.pShaderBytecode && sp.ps.BytecodeLength) {
        if (!console_container_open(sp.ps.pShaderBytecode, sp.ps.BytecodeLength, SHADER_PIXEL, &ps, why)) {
            console_container_close(&vs);
            return false;
        }
        memset(&info, 0, sizeof(info));
        info.stage = SHADER_PIXEL;
        console_user_data_layout(rs->layout, CONSOLE_FIRST_ROOT_SGPR_GRAPHICS, &info);
        info.user_sgprs = ps.user_sgprs;
        info.ps_input_addr = ps.ps_input_addr;
        info.ps_color_format = ps.ps_color_format;
        link_pixel_inputs(vs, ps, &info);
        pso->programs[1] = shader_program_get(ps.code, ps.code_size, info);
        console_container_close(&ps);
    }
    console_container_close(&vs);
    return pso->programs[0] != nullptr;
}

// A graphics pipeline from shader containers and fixed state, read from a stream or a description.
static HRESULT create_stream_pipeline(const StreamPipeline& sp, bool readable, const char* why, REFIID iid,
                                      void** out) {
    ConsolePipelineState* pso = new_pipeline_state(false, readable ? sp.root_signature : nullptr, nullptr, 0);
    if (readable) {
        pso->fixed = sp.fixed;
        if (pso->fixed.topology_type >= D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH ||
            pso->fixed.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED)
            pso->fixed.topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pso->translated = request_stream_programs(pso, sp, &why);
        pipeline_created(pso);
    }
    if (!pso->translated)
        LOG_W("d3d12",
              "pipeline state %p from a state stream is not translated (%s); draws with it are skipped",
              (void*)pso, why ? why : "unknown");
    return console_return(pso, iid, out);
}

HRESULT console_create_pipeline_state(ConsoleDevice*, const D3D12_PIPELINE_STATE_STREAM_DESC* desc,
                                      REFIID iid, void** out) {
    if (!desc || !desc->pPipelineStateSubobjectStream)
        return E_INVALIDARG;
    if (!out)
        return E_POINTER;
    StreamPipeline sp;
    const char* why = nullptr;
    bool readable = read_stream(desc, &sp, &why);
    return create_stream_pipeline(sp, readable, why, iid, out);
}

// The description holds what a stream would: the same translation.
HRESULT console_create_graphics_pipeline_state(ConsoleDevice*, const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc,
                                               REFIID iid, void** out) {
    if (!desc)
        return E_INVALIDARG;
    if (!out)
        return E_POINTER;
    StreamPipeline sp;
    memset(&sp, 0, sizeof(sp));
    sp.root_signature = (ConsoleRootSignature*)desc->pRootSignature;
    sp.vs = desc->VS;
    sp.ps = desc->PS;
    sp.layout = desc->InputLayout;
    default_fixed_state(&sp.fixed);
    sp.fixed.blend = desc->BlendState;
    sp.fixed.sample_mask = desc->SampleMask;
    sp.fixed.rasterizer = desc->RasterizerState;
    sp.fixed.depth_stencil = desc->DepthStencilState;
    input_layout(desc->InputLayout, &sp.fixed);
    sp.fixed.strip_cut = desc->IBStripCutValue;
    sp.fixed.topology_type = desc->PrimitiveTopologyType;
    const char* why = nullptr;
    bool readable = true;
    if (desc->GS.BytecodeLength || desc->HS.BytecodeLength || desc->DS.BytecodeLength) {
        why = "tessellation or geometry stages";
        readable = false;
    } else if (!desc->VS.pShaderBytecode || !desc->VS.BytecodeLength) {
        why = "no vertex shader";
        readable = false;
    }
    return create_stream_pipeline(sp, readable, why, iid, out);
}

HRESULT console_create_compute_pipeline_state(ConsoleDevice*, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                              REFIID iid, void** out) {
    if (!desc)
        return E_INVALIDARG;
    if (!out)
        return E_POINTER;
    LOG_W_ONCE("d3d12",
               "compute pipeline states from shader containers are not translated yet; dispatches with "
               "them are skipped");
    return console_return(new_pipeline_state(true, desc->pRootSignature, nullptr, 0), iid, out);
}

// Console derived state descriptions: a type, then the description it replaces.
enum DerivedStateType : u32 {
    DERIVED_DEPTH_STENCIL,
    DERIVED_RASTERIZER,
    DERIVED_BLEND,
    DERIVED_SAMPLE_MASK,
    DERIVED_PIXEL_SHADER_OPTIONS,
    DERIVED_DEPTH_STENCIL_OPTIONS,
    DERIVED_SHADER_LIMITS,
    DERIVED_TESSELLATION_PARAMETERS,
};

struct DerivedState {
    DerivedStateType type;
    union {
        D3D12_DEPTH_STENCIL_DESC depth_stencil;
        D3D12_RASTERIZER_DESC rasterizer;
        D3D12_BLEND_DESC blend;
        UINT sample_mask;
    };
};

HRESULT console_derive_pipeline_state(ConsoleDevice*, void* source, u32 count, const void* descs, REFIID iid,
                                      void** out) {
    const ConsolePipelineState* src = (const ConsolePipelineState*)source;
    if (!src || (count && !descs))
        return E_INVALIDARG;
    if (!out)
        return E_POINTER;
    ConsolePipelineState* pso =
        new_pipeline_state(src->compute, src->root_signature, src->packet, sizeof(src->packet));
    pso->translated = src->translated;
    pso->mesh = src->mesh;
    pso->programs[0] = src->programs[0];
    pso->programs[1] = src->programs[1];
    pso->fixed = src->fixed;
    if (!src->compute) {
        const DerivedState* d = (const DerivedState*)descs;
        for (u32 i = 0; i < count; i++) {
            switch (d[i].type) {
            case DERIVED_DEPTH_STENCIL:
                pso->fixed.depth_stencil = d[i].depth_stencil;
                break;
            case DERIVED_RASTERIZER:
                pso->fixed.rasterizer = d[i].rasterizer;
                break;
            case DERIVED_BLEND:
                pso->fixed.blend = d[i].blend;
                break;
            case DERIVED_SAMPLE_MASK:
                pso->fixed.sample_mask = d[i].sample_mask;
                break;
            default:
                break; // console options and limits: nothing on the desktop
            }
        }
    }
    pipeline_created(pso);
    return console_return(pso, iid, out);
}

// --- desktop pipelines -------------------------------------------------------------------------------

static bool programs_ready(const ConsolePipelineState* pso) {
    for (u32 i = 0; i < 2; i++)
        if (pso->programs[i] && pso->programs[i]->state != PROGRAM_READY)
            return false;
    return true;
}

static bool programs_failed(const ConsolePipelineState* pso) {
    for (u32 i = 0; i < 2; i++)
        if (pso->programs[i] && pso->programs[i]->state == PROGRAM_FAILED)
            return true;
    return false;
}

static bool desktop_signature_exists(const ConsolePipelineState* pso) {
    return pso->translated && pso->root_signature && pso->root_signature->desktop;
}

void console_pipeline_report_skip(ConsolePipelineState* pso, bool graphics) {
    const char* what = graphics ? "draws" : "dispatches";
    if (!pso) {
        LOG_W_ONCE("d3d12", "%s without a pipeline state skipped", what);
        return;
    }
    if (pso->skip_reported)
        return;
    char reason[160];
    if (!pso->translated) {
        snprintf(reason, sizeof(reason), "it is not translated (see the creation warning)");
    } else if (!pso->root_signature || !pso->root_signature->desktop) {
        snprintf(reason, sizeof(reason), "its root signature has no desktop signature");
    } else if (programs_failed(pso)) {
        const ShaderProgram* a = pso->programs[0];
        const ShaderProgram* b = pso->programs[1];
        snprintf(reason, sizeof(reason), "a program failed: %016llx %s, %016llx %s",
                 a ? (unsigned long long)a->key : 0ull, a && a->state == PROGRAM_FAILED ? "failed" : "ok",
                 b ? (unsigned long long)b->key : 0ull, b && b->state == PROGRAM_FAILED ? "failed" : "ok");
    } else {
        snprintf(reason, sizeof(reason), "its desktop pipeline could not be made (see above)");
    }
    if (InterlockedExchange(&pso->skip_reported, 1) == 0)
        LOG_W("d3d12", "%s with pipeline %p skipped: %s", what, (void*)pso, reason);
}

// --- blend state for the formats drawn to ------------------------------------------------------------

static bool factor_reads_src1(D3D12_BLEND f) {
    return f >= D3D12_BLEND_SRC1_COLOR && f <= D3D12_BLEND_INV_SRC1_ALPHA;
}

static bool target_reads_src1(const D3D12_RENDER_TARGET_BLEND_DESC& t) {
    return t.BlendEnable && (factor_reads_src1(t.SrcBlend) || factor_reads_src1(t.DestBlend) ||
                             factor_reads_src1(t.SrcBlendAlpha) || factor_reads_src1(t.DestBlendAlpha));
}

// Field by field: descriptions copied from titles carry their padding as it was.
static bool same_target_state(const D3D12_RENDER_TARGET_BLEND_DESC& a,
                              const D3D12_RENDER_TARGET_BLEND_DESC& b) {
    return a.BlendEnable == b.BlendEnable && a.LogicOpEnable == b.LogicOpEnable &&
           a.SrcBlend == b.SrcBlend && a.DestBlend == b.DestBlend && a.BlendOp == b.BlendOp &&
           a.SrcBlendAlpha == b.SrcBlendAlpha && a.DestBlendAlpha == b.DestBlendAlpha &&
           a.BlendOpAlpha == b.BlendOpAlpha && a.LogicOp == b.LogicOp &&
           a.RenderTargetWriteMask == b.RenderTargetWriteMask;
}

// A factor desktop accepts at all (the hardware's two legacy "both" factors and values past the last
// one have no desktop name).
static bool factor_known(D3D12_BLEND f) {
    return (f >= D3D12_BLEND_ZERO && f <= D3D12_BLEND_SRC_ALPHA_SAT) ||
           (f >= D3D12_BLEND_BLEND_FACTOR && f <= D3D12_BLEND_INV_ALPHA_FACTOR);
}

// The factor for an alpha slot. The hardware reads the alpha channel of whatever a factor names
// there, so a color factor means its alpha twin; desktop accepts only the alpha names in these slots.
// The blend constant's alpha needs no extra device support in an alpha slot either.
static D3D12_BLEND alpha_slot_factor(D3D12_BLEND f) {
    switch (f) {
    case D3D12_BLEND_SRC_COLOR:
        return D3D12_BLEND_SRC_ALPHA;
    case D3D12_BLEND_INV_SRC_COLOR:
        return D3D12_BLEND_INV_SRC_ALPHA;
    case D3D12_BLEND_DEST_COLOR:
        return D3D12_BLEND_DEST_ALPHA;
    case D3D12_BLEND_INV_DEST_COLOR:
        return D3D12_BLEND_INV_DEST_ALPHA;
    case D3D12_BLEND_SRC1_COLOR:
        return D3D12_BLEND_SRC1_ALPHA;
    case D3D12_BLEND_INV_SRC1_COLOR:
        return D3D12_BLEND_INV_SRC1_ALPHA;
    case D3D12_BLEND_ALPHA_FACTOR:
        return g_alpha_blend_factor ? f : D3D12_BLEND_BLEND_FACTOR;
    case D3D12_BLEND_INV_ALPHA_FACTOR:
        return g_alpha_blend_factor ? f : D3D12_BLEND_INV_BLEND_FACTOR;
    default:
        return f;
    }
}

static void check_color_factor(D3D12_BLEND f) {
    if (!factor_known(f))
        LOG_W_ONCE("d3d12", "blend factor %u has no desktop equivalent; pipelines using it fail", (u32)f);
    else if ((f == D3D12_BLEND_ALPHA_FACTOR || f == D3D12_BLEND_INV_ALPHA_FACTOR) && !g_alpha_blend_factor)
        LOG_W_ONCE("d3d12", "the blend constant's alpha as a color factor isn't supported by this device; "
                            "pipelines using it fail");
}

// What the bound format allows on desktop. The runtime refuses pipelines whose targets can't do
// what their blend state asks.
static void target_format_support(DXGI_FORMAT format, bool* blendable, bool* logic_op) {
    D3D12_FEATURE_DATA_FORMAT_SUPPORT s = {format, D3D12_FORMAT_SUPPORT1_NONE, D3D12_FORMAT_SUPPORT2_NONE};
    if (FAILED(g_device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &s, sizeof(s)))) {
        *blendable = false;
        *logic_op = false;
        return;
    }
    *blendable = (s.Support1 & D3D12_FORMAT_SUPPORT1_BLENDABLE) != 0;
    *logic_op = g_logic_ops && (s.Support2 & D3D12_FORMAT_SUPPORT2_OUTPUT_MERGER_LOGIC_OP) != 0;
}

// The desktop blend description for a pipeline drawn to `o`'s formats. Console hardware takes blend
// states the desktop runtime refuses (the whole pipeline then fails and its draws are skipped), so
// each is rewritten to what the console hardware does with it. Runs once per variant, never per draw.
// A description that needs nothing is returned as it came, so desktop pipelines (and the driver's
// cache of them) stay the same for every state that was already valid.
static D3D12_BLEND_DESC desktop_blend(const D3D12_BLEND_DESC& console, const PipelineOutputs& o) {
    D3D12_BLEND_DESC b = console;
    // Work per target: a shared description is the first target's state on every target.
    if (!b.IndependentBlendEnable)
        for (u32 i = 1; i < 8; i++)
            b.RenderTarget[i] = b.RenderTarget[0];
    b.IndependentBlendEnable = TRUE;

    bool changed = false;
    bool bound[8];
    bool any_logic_op = false;
    for (u32 i = 0; i < 8; i++) {
        D3D12_RENDER_TARGET_BLEND_DESC& t = b.RenderTarget[i];
        DXGI_FORMAT format =
            i < o.render_target_count ? (DXGI_FORMAT)o.render_target_formats[i] : DXGI_FORMAT_UNKNOWN;
        bound[i] = format != DXGI_FORMAT_UNKNOWN;
        if (!bound[i]) {
            // Nothing is written through this slot. A logic operation here would still make desktop
            // ask for one state on all targets (below), so it goes.
            if (t.LogicOpEnable) {
                t.LogicOpEnable = FALSE;
                changed = true;
            }
        } else {
            bool blendable, logic_op;
            target_format_support(format, &blendable, &logic_op);
            if (t.BlendEnable && !blendable) {
                // The color block can't blend integer data: it writes the shader's value as is,
                // which is what blending off means.
                t.BlendEnable = FALSE;
                changed = true;
                LOG_W_ONCE("d3d12", "blending on render target format %u (not blendable) turned off, as the "
                                    "console hardware bypasses it",
                           (u32)format);
            }
            if (t.LogicOpEnable && !logic_op) {
                t.LogicOpEnable = FALSE;
                changed = true;
                LOG_W_ONCE("d3d12", "logic operation %u on render target format %u has no desktop support; "
                                    "drawn as a copy",
                           (u32)t.LogicOp, (u32)format);
            }
        }
        // Factors are validated even while blending is off: alpha slots must use alpha names.
        D3D12_BLEND src_alpha = alpha_slot_factor(t.SrcBlendAlpha);
        D3D12_BLEND dst_alpha = alpha_slot_factor(t.DestBlendAlpha);
        if (src_alpha != t.SrcBlendAlpha || dst_alpha != t.DestBlendAlpha) {
            if (t.BlendEnable)
                LOG_W_ONCE("d3d12", "a color blend factor in an alpha slot (%u, %u) is read as its alpha "
                                    "factor",
                           (u32)t.SrcBlendAlpha, (u32)t.DestBlendAlpha);
            t.SrcBlendAlpha = src_alpha;
            t.DestBlendAlpha = dst_alpha;
            changed = true;
        }
        if (t.BlendEnable) {
            check_color_factor(t.SrcBlend);
            check_color_factor(t.DestBlend);
            if (!factor_known(src_alpha) || !factor_known(dst_alpha))
                LOG_W_ONCE("d3d12", "alpha blend factor %u/%u has no desktop equivalent; pipelines using it "
                                    "fail",
                           (u32)src_alpha, (u32)dst_alpha);
        } else if (!factor_known(t.SrcBlend) || !factor_known(t.DestBlend) || !factor_known(src_alpha) ||
                   !factor_known(dst_alpha)) {
            // Unused, but still validated: the neutral factors.
            t.SrcBlend = t.SrcBlendAlpha = D3D12_BLEND_ONE;
            t.DestBlend = t.DestBlendAlpha = D3D12_BLEND_ZERO;
            changed = true;
        }
        any_logic_op |= t.LogicOpEnable != FALSE;
    }

    // Desktop logic operations are one state for all targets: the first target's, with independent
    // blending off. That holds the console state only when every bound target has the same one.
    if (any_logic_op) {
        u32 first = 8;
        bool shared = true;
        for (u32 i = 0; i < 8; i++) {
            if (!bound[i])
                continue;
            if (first == 8)
                first = i;
            else if (!same_target_state(b.RenderTarget[i], b.RenderTarget[first]))
                shared = false;
        }
        if (shared) {
            b.RenderTarget[0] = b.RenderTarget[first];
            if (!console.IndependentBlendEnable &&
                same_target_state(b.RenderTarget[0], console.RenderTarget[0]))
                return console;
            b.IndependentBlendEnable = FALSE;
            return b;
        }
        LOG_W_ONCE("d3d12", "a logic operation that differs between render targets has no desktop "
                            "equivalent; drawn as a copy");
        for (u32 i = 0; i < 8; i++)
            b.RenderTarget[i].LogicOpEnable = FALSE;
        changed = true;
    }

    // Dual-source blending reads the shader's second output for the first target; desktop allows it
    // with independent blending off only, which gives every target the first target's state.
    if (target_reads_src1(b.RenderTarget[0])) {
        for (u32 i = 1; i < 8; i++)
            if (bound[i] && !same_target_state(b.RenderTarget[i], b.RenderTarget[0]))
                LOG_W_ONCE("d3d12", "dual-source blending with more render targets: the first target's "
                                    "blend state applies to all");
        if (!console.IndependentBlendEnable &&
            same_target_state(b.RenderTarget[0], console.RenderTarget[0]))
            return console;
        b.IndependentBlendEnable = FALSE;
        return b;
    }
    for (u32 i = 1; i < 8; i++)
        if (target_reads_src1(b.RenderTarget[i]))
            LOG_W_ONCE("d3d12", "dual-source blending on render target %u has no desktop equivalent; "
                                "pipelines using it fail",
                       i);
    return changed ? b : console;
}

static ID3D12PipelineState* create_graphics(const ConsolePipelineState* pso, const PipelineOutputs& o,
                                            ID3D12RootSignature* signature) {
    const PipelineFixedState& f = pso->fixed;
    const ShaderBinary& vs = pso->programs[0]->binary;
    const ShaderBinary* ps = pso->programs[1] ? &pso->programs[1]->binary : nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = signature;
    d.VS = {vs.dxil, vs.dxil_size};
    if (ps)
        d.PS = {ps->dxil, ps->dxil_size};
    if (o.rect_list) {
        const D3D12_SHADER_BYTECODE* gs = shader_rect_list_gs(vs.vs_param_mask);
        if (!gs)
            return nullptr;
        d.GS = *gs;
    }
    d.BlendState = desktop_blend(f.blend, o);
    d.SampleMask = o.sample_mask_override ? o.sample_mask : f.sample_mask; // OMSetSampleMaskX replaces it
    d.RasterizerState = f.rasterizer;
    d.DepthStencilState = f.depth_stencil;
    if (o.depth_format == DXGI_FORMAT_UNKNOWN) {
        d.DepthStencilState.DepthEnable = FALSE;
        d.DepthStencilState.StencilEnable = FALSE;
    }
    // Input elements the vertex shader reads, by element index; raw fetches read dwords.
    D3D12_INPUT_ELEMENT_DESC elements[SHADER_MAX_VERTEX_ELEMENTS];
    u32 element_count = 0;
    for (u32 i = 0; i < f.element_count; i++) {
        if (!(vs.vertex_element_mask & (1u << i)))
            continue;
        D3D12_INPUT_ELEMENT_DESC& e = elements[element_count++];
        e.SemanticName = "E";
        e.SemanticIndex = i;
        e.Format = (DXGI_FORMAT)vs.element_format[i];
        e.InputSlot = f.elements[i].slot;
        e.AlignedByteOffset = f.elements[i].offset;
        e.InputSlotClass = f.element_per_instance[i] ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                                                     : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
        e.InstanceDataStepRate = f.element_per_instance[i] ? f.element_step_rate[i] : 0;
    }
    d.InputLayout = {elements, element_count};
    d.IBStripCutValue = f.strip_cut;
    d.PrimitiveTopologyType = f.topology_type ? f.topology_type : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = o.render_target_count;
    for (u32 i = 0; i < 8; i++)
        d.RTVFormats[i] = (DXGI_FORMAT)o.render_target_formats[i];
    d.DSVFormat = (DXGI_FORMAT)o.depth_format;
    d.SampleDesc.Count = o.sample_count ? o.sample_count : 1;
    ID3D12PipelineState* desktop = nullptr;
    HRESULT hr = g_device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&desktop));
    if (FAILED(hr))
        LOG_W("d3d12", "creating a translated graphics pipeline failed (0x%08lx): vs %016llx ps %016llx",
              (unsigned long)hr, (unsigned long long)pso->programs[0]->key,
              pso->programs[1] ? (unsigned long long)pso->programs[1]->key : 0ull);
    return desktop;
}

// A pipeline state stream subobject: its type, then its description, the next one pointer aligned.
template <D3D12_PIPELINE_STATE_SUBOBJECT_TYPE Type, typename T> struct alignas(void*) StreamPart {
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
    T value;
    StreamPart() : type(Type), value() {}
};

// Mesh pipelines take no input layout or topology type: the mesh shader says what it outputs.
struct MeshPipelineStream {
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, ID3D12RootSignature*> signature;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, D3D12_SHADER_BYTECODE> ms;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, D3D12_SHADER_BYTECODE> ps;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, D3D12_BLEND_DESC> blend;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, UINT> sample_mask;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC> rasterizer;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, D3D12_DEPTH_STENCIL_DESC> depth_stencil;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, D3D12_RT_FORMAT_ARRAY> targets;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, DXGI_FORMAT> depth_format;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, DXGI_SAMPLE_DESC> samples;
};

static ID3D12PipelineState* create_mesh(const ConsolePipelineState* pso, const PipelineOutputs& o,
                                        ID3D12RootSignature* signature) {
    const PipelineFixedState& f = pso->fixed;
    const ShaderBinary& ms = pso->programs[0]->binary;
    const ShaderBinary* ps = pso->programs[1] ? &pso->programs[1]->binary : nullptr;
    MeshPipelineStream d;
    d.signature.value = signature;
    d.ms.value = {ms.dxil, ms.dxil_size};
    if (ps)
        d.ps.value = {ps->dxil, ps->dxil_size};
    d.blend.value = desktop_blend(f.blend, o);
    d.sample_mask.value = o.sample_mask_override ? o.sample_mask : f.sample_mask;
    d.rasterizer.value = f.rasterizer;
    d.depth_stencil.value = f.depth_stencil;
    if (o.depth_format == DXGI_FORMAT_UNKNOWN) {
        d.depth_stencil.value.DepthEnable = FALSE;
        d.depth_stencil.value.StencilEnable = FALSE;
    }
    d.targets.value.NumRenderTargets = o.render_target_count;
    for (u32 i = 0; i < 8; i++)
        d.targets.value.RTFormats[i] = (DXGI_FORMAT)o.render_target_formats[i];
    d.depth_format.value = (DXGI_FORMAT)o.depth_format;
    d.samples.value.Count = o.sample_count ? o.sample_count : 1;
    D3D12_PIPELINE_STATE_STREAM_DESC stream = {sizeof(d), &d};
    ID3D12PipelineState* desktop = nullptr;
    HRESULT hr = g_device2 ? g_device2->CreatePipelineState(&stream, IID_PPV_ARGS(&desktop)) : E_NOINTERFACE;
    if (FAILED(hr))
        LOG_W("d3d12", "creating a translated mesh pipeline failed (0x%08lx): ms %016llx ps %016llx",
              (unsigned long)hr, (unsigned long long)pso->programs[0]->key,
              pso->programs[1] ? (unsigned long long)pso->programs[1]->key : 0ull);
    return desktop;
}

static ID3D12PipelineState* create_compute(const ConsolePipelineState* pso, ID3D12RootSignature* signature) {
    const ShaderBinary& cs = pso->programs[0]->binary;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = signature;
    d.CS = {cs.dxil, cs.dxil_size};
    ID3D12PipelineState* desktop = nullptr;
    HRESULT hr = g_device->CreateComputePipelineState(&d, IID_PPV_ARGS(&desktop));
    if (FAILED(hr))
        LOG_W("d3d12", "creating a translated compute pipeline failed (0x%08lx): cs %016llx",
              (unsigned long)hr, (unsigned long long)pso->programs[0]->key);
    return desktop;
}

// What a variant is keyed by: the formats drawn to. A pipeline that neither tests nor writes depth or
// stencil works with any depth target bound; desktop wants no depth format in it then (and its
// variants don't differ by depth target). Programs must be ready.
static PipelineOutputs variant_key(const ConsolePipelineState* pso, const PipelineOutputs* outputs) {
    PipelineOutputs key;
    memset(&key, 0, sizeof(key));
    if (!pso->compute && outputs)
        key = *outputs;
    if (pso->mesh)
        key.rect_list = 0; // the mesh shader decides what it draws
    const ShaderProgram* ps = pso->programs[1];
    if (!pso->fixed.depth_stencil.DepthEnable && !pso->fixed.depth_stencil.StencilEnable &&
        !(ps && ps->binary.ps_writes_depth))
        key.depth_format = DXGI_FORMAT_UNKNOWN;
    return key;
}

static PipelineVariant* find_variant(ConsolePipelineState* pso, const PipelineOutputs& key) {
    long count = pso->variant_count;
    for (long i = 0; i < count; i++)
        if (memcmp(&pso->variants[i].outputs, &key, sizeof(key)) == 0)
            return &pso->variants[i];
    return nullptr;
}

// The variant for `key`: an existing one, or a new one being built (`*added`: the caller builds it,
// `builder` being the background job that does, or 0). nullptr (logged once) when the pipeline has
// no room for more.
static PipelineVariant* add_variant(ConsolePipelineState* pso, const PipelineOutputs& key, u32 builder,
                                    bool* added) {
    *added = false;
    AcquireSRWLockExclusive(&pso->lock);
    PipelineVariant* v = find_variant(pso, key);
    if (!v && pso->variant_count < PIPELINE_MAX_VARIANTS) {
        v = &pso->variants[pso->variant_count];
        v->outputs = key;
        v->state = VARIANT_BUILDING;
        v->builder = builder;
        v->wait_ran_out = false;
        v->held = 0;
        v->done_us = 0;
        v->desktop = nullptr;
        v->signature = nullptr;
        InterlockedIncrement(&pso->variant_count); // publishes it, filled in
        *added = true;
    }
    ReleaseSRWLockExclusive(&pso->lock);
    if (!v)
        LOG_W_ONCE("d3d12", "a pipeline is drawn with more than %d sets of formats; draws skipped",
                   PIPELINE_MAX_VARIANTS);
    return v;
}

static void note_compute_pipeline(ConsolePipelineState* pso, ID3DBlob* signature, u32 driver_ms);

static void finish_variant(PipelineVariant* v, ID3D12PipelineState* desktop, ID3D12RootSignature* signature) {
    v->signature = signature;
    v->desktop = desktop;
    v->done_us = shader_wait_now_us();
    InterlockedExchange((volatile LONG*)&v->state, desktop ? VARIANT_READY : VARIANT_FAILED);
    WakeByAddressAll((void*)&v->state);
    // Queues holding dispatches back for it take them on (after the state, which they look at).
    if (InterlockedExchange(&v->held, 0)) {
        shader_hold_end();
        console_queues_wake();
    }
}

// Builds an added variant. Runs on worker threads; the programs are ready.
static void build_variant(ConsolePipelineState* pso, PipelineVariant* v) {
    // The programs' inline samplers go to the root signature, each stage's for that stage.
    SamplerSet sets[2];
    u32 set_count = 0;
    for (u32 i = 0; i < 2; i++) {
        const ShaderProgram* p = pso->programs[i];
        if (p && p->binary.sampler_count)
            sets[set_count++] = {p->binary.samplers, p->binary.sampler_count,
                                 pso->compute ? D3D12_SHADER_VISIBILITY_ALL
                                 : i == 1     ? D3D12_SHADER_VISIBILITY_PIXEL
                                 : pso->mesh  ? D3D12_SHADER_VISIBILITY_MESH
                                              : D3D12_SHADER_VISIBILITY_VERTEX};
    }
    ID3DBlob* serialized = nullptr;
    ID3D12RootSignature* signature =
        console_root_signature_desktop(pso->root_signature, sets, set_count, &serialized);
    ID3D12PipelineState* desktop = nullptr;
    if (signature && pso->compute) {
        // Timed for the pipeline book: the longest of these decide what is made before titles start.
        LARGE_INTEGER start, end, frequency;
        QueryPerformanceCounter(&start);
        desktop = create_compute(pso, signature);
        QueryPerformanceCounter(&end);
        QueryPerformanceFrequency(&frequency);
        if (desktop && serialized)
            note_compute_pipeline(pso, serialized,
                                  (u32)((end.QuadPart - start.QuadPart) * 1000 / frequency.QuadPart));
    } else if (signature) {
        desktop =
            pso->mesh ? create_mesh(pso, v->outputs, signature) : create_graphics(pso, v->outputs, signature);
    }
    finish_variant(v, desktop, signature);
}

struct VariantJob {
    ConsolePipelineState* pso; // referenced for the job
    PipelineVariant* variant;
};

static void remember_variant(const ConsolePipelineState* pso, const PipelineOutputs& key,
                             bool stalled = false);

static void variant_job(void* context) {
    VariantJob* job = (VariantJob*)context;
    build_variant(job->pso, job->variant);
    // Only what could be made is built ahead next time: a failure would only fail again.
    if (job->variant->state == VARIANT_READY)
        remember_variant(job->pso, job->variant->outputs);
    console_release(job->pso);
    free(job);
}

// Waits until the variant is made or `deadline_us` passes; false if it isn't made by then.
static bool wait_variant(PipelineVariant* v, u64 deadline_us) {
    for (;;) {
        u32 state = v->state;
        if (state != VARIANT_BUILDING)
            return true;
        u32 ms = shader_wait_ms_left(deadline_us);
        if (!ms) {
            if (deadline_us)
                v->wait_ran_out = true;
            return false;
        }
        WaitOnAddress(&v->state, &state, sizeof(state), ms);
    }
}

// How long the driver is expected to take over a compute pipeline, in milliseconds: the longest it took
// before (the pipeline book), else a guess from the code size (the driver's time grows with the program:
// about 10 bytes of console code per millisecond for the largest).
static u64 variant_estimate(const ConsolePipelineState* pso) {
    if (!pso->compute)
        return 0;
    u32 ms = pipeline_book_driver_ms(pso->identity);
    if (ms)
        return ms;
    return pso->programs[0] ? pso->programs[0]->code_size / 10 : 0;
}

// A new variant a draw needs, built on a worker ahead of other work.
static PipelineVariant* request_variant(ConsolePipelineState* pso, const PipelineOutputs& key) {
    bool added;
    PipelineVariant* v = add_variant(pso, key, 0, &added);
    if (!added)
        return v;
    VariantJob* job = (VariantJob*)malloc(sizeof(VariantJob));
    if (!job || !console_try_add_ref(pso)) {
        free(job);
        finish_variant(v, nullptr, nullptr);
        return v;
    }
    job->pso = pso;
    job->variant = v;
    if (!gpu_job_queue(variant_job, job, !pso->compute, variant_estimate(pso))) {
        console_release(pso);
        free(job);
        finish_variant(v, nullptr, nullptr);
    }
    return v;
}

// Waits worth knowing about are logged, each once: a pipeline waits at most once per set of formats.
static void report_wait(const ConsolePipelineState* pso, u64 waited_us) {
    const ShaderProgram* a = pso->programs[0];
    const ShaderProgram* b = pso->programs[1];
    if (waited_us >= 50000) {
        // How long it had to be built ahead before the wait began.
        u64 now = shader_wait_now_us();
        u64 ahead = now - waited_us > pso->created_us ? now - waited_us - pso->created_us : 0;
        LOG_I("d3d12",
              "a %s waited %llu ms for pipeline %p (programs %016llx %016llx) to be made, created %llu ms "
              "before the wait",
              pso->compute ? "dispatch" : "draw", (unsigned long long)(waited_us / 1000), (const void*)pso,
              a ? (unsigned long long)a->key : 0ull, b ? (unsigned long long)b->key : 0ull,
              (unsigned long long)(ahead / 1000));
    } else {
        LOG_D("d3d12", "a %s waited %.1f ms for pipeline %p to be made", pso->compute ? "dispatch" : "draw",
              (f64)waited_us / 1000.0, (const void*)pso);
    }
}

// Draws skipped while their pipeline is made are logged once per pipeline, apart from failures.
static void report_late(ConsolePipelineState* pso, u64 waited_us) {
    if (pso->late_reported || InterlockedExchange(&pso->late_reported, 1))
        return;
    const ShaderProgram* a = pso->programs[0];
    const ShaderProgram* b = pso->programs[1];
    LOG_I("d3d12",
          "%s with pipeline %p (programs %016llx %016llx) skipped while it is made (waited %llu ms; "
          "waits for shaders are budgeted)",
          pso->compute ? "dispatches" : "draws", (void*)pso, a ? (unsigned long long)a->key : 0ull,
          b ? (unsigned long long)b->key : 0ull, (unsigned long long)(waited_us / 1000));
}

// One wait per draw, for its programs and variant together, begun only when something must be waited
// for: what failed, or is known to take long (a wait for it ran out before), draws no budget.
static void begin_wait(ShaderWait* wait, bool* begun, bool dispatch) {
    if (!*begun)
        shader_wait_begin(wait, dispatch);
    *begun = true;
}

// Waits for the programs, within the wait. Both are asked for before waiting for either: they build at
// once, on two workers.
static ShaderWaitResult wait_programs(ConsolePipelineState* pso, ShaderWait* wait, bool* begun) {
    for (u32 i = 0; i < 2; i++)
        if (pso->programs[i])
            shader_program_hurry(pso->programs[i]);
    for (u32 i = 0; i < 2; i++) {
        ShaderProgram* p = pso->programs[i];
        if (!p || p->state == PROGRAM_READY)
            continue;
        if (p->state == PROGRAM_FAILED)
            return SHADER_WAIT_FAILED;
        if (p->wait_ran_out && !pso->compute) // dispatches wait for good (see shader_schedule.h)
            return SHADER_WAIT_LATE;
        begin_wait(wait, begun, pso->compute);
        ShaderWaitResult r = shader_program_wait(p, wait->deadline_us);
        if (r != SHADER_WAIT_READY)
            return r;
    }
    return SHADER_WAIT_READY;
}

// What isn't made yet is waited for, within the budget: the draw is late rather than left out, unless
// the title would be stalled for too long.
static ID3D12PipelineState* wait_for_pipeline(ConsolePipelineState* pso, const PipelineOutputs* outputs,
                                              ID3D12RootSignature** signature, bool* building) {
    ShaderWait wait = {};
    bool begun = false;
    ShaderWaitResult r = wait_programs(pso, &wait, &begun);
    PipelineVariant* v = nullptr;
    if (r == SHADER_WAIT_READY) {
        PipelineOutputs key = variant_key(pso, outputs);
        v = find_variant(pso, key);
        if (!v)
            v = request_variant(pso, key);
        if (!v) {
            r = SHADER_WAIT_FAILED;
        } else if (v->state == VARIANT_BUILDING) {
            // A dispatch's pipeline is known from now on, as in console_pipeline_request.
            if (pso->compute)
                remember_variant(pso, key, true);
            // One built ahead is made at background speed (urgent jobs run at full speed already).
            if (v->builder)
                gpu_job_hurry(v->builder);
            if (v->wait_ran_out && !pso->compute) {
                r = SHADER_WAIT_LATE;
            } else {
                begin_wait(&wait, &begun, pso->compute);
                if (!wait_variant(v, wait.deadline_us))
                    r = SHADER_WAIT_LATE;
            }
        }
    }
    u64 waited_us = 0;
    if (begun) {
        shader_wait_end(&wait);
        waited_us = shader_wait_now_us() - wait.start_us;
    }
    if (r == SHADER_WAIT_LATE) {
        *building = true;
        report_late(pso, waited_us);
        return nullptr;
    }
    if (begun)
        report_wait(pso, waited_us);
    if (r != SHADER_WAIT_READY || v->state != VARIANT_READY)
        return nullptr;
    *signature = v->signature;
    return v->desktop;
}

static void note_dispatched(const ConsolePipelineState* pso);

// Compute pipelines are built ahead as soon as they are created, not for their first dispatch, so the
// first dispatch remembers them (once per pipeline): later runs build them before the others, and make
// them first before titles start.
static void remember_dispatched(ConsolePipelineState* pso, const PipelineVariant* v) {
    if (!pso->compute || !v || pso->dispatch_remembered || InterlockedExchange(&pso->dispatch_remembered, 1))
        return;
    remember_variant(pso, v->outputs);
    note_dispatched(pso);
}

ID3D12PipelineState* console_pipeline_desktop(ConsolePipelineState* pso, const PipelineOutputs* outputs,
                                              ID3D12RootSignature** signature, bool* building) {
    if (pso && pso->twin)
        pso = pso->twin;
    if (!pso || !desktop_signature_exists(pso))
        return nullptr;
    // Made already: found without locks or clocks, as nearly every draw is.
    if (programs_ready(pso)) {
        PipelineVariant* v = find_variant(pso, variant_key(pso, outputs));
        if (v && v->state == VARIANT_READY) {
            remember_dispatched(pso, v);
            *signature = v->signature;
            return v->desktop;
        }
    }
    ID3D12PipelineState* desktop = wait_for_pipeline(pso, outputs, signature, building);
    if (desktop)
        remember_dispatched(pso, find_variant(pso, variant_key(pso, outputs)));
    return desktop;
}

// --- deferred dispatches -----------------------------------------------------------------------------

// GPU work waits for `v` from now on: counted once as a stall of the title until it is made. The count is
// taken before the flag that says it was, so finish_variant (which clears the flag after publishing the
// state) never ends a hold not begun. A variant made meanwhile may have found the flag clear: the hold
// ends here then, and so does finish_variant's wake, which queues may need: other threads saw the flag
// set and deferred their dispatches without holding the variant themselves.
static void hold_variant(PipelineVariant* v) {
    if (v->held)
        return;
    shader_hold_begin();
    if (InterlockedExchange(&v->held, 1) != 0) {
        shader_hold_end(); // held by another thread meanwhile
        return;
    }
    if (v->state != VARIANT_BUILDING && InterlockedExchange(&v->held, 0) != 0) {
        shader_hold_end();
        console_queues_wake();
    }
}

PipelineAvailability console_pipeline_request(ConsolePipelineState* pso, PipelineRequest* out) {
    if (pso && pso->twin)
        pso = pso->twin;
    out->pso = pso;
    out->variant = nullptr;
    out->desktop = nullptr;
    out->signature = nullptr;
    if (!pso || !desktop_signature_exists(pso))
        return PIPELINE_UNAVAILABLE;
    // The programs first, as console_pipeline_desktop waits for them (dispatches wait for good).
    ShaderWait wait = {};
    bool begun = false;
    ShaderWaitResult r = programs_ready(pso) ? SHADER_WAIT_READY : wait_programs(pso, &wait, &begun);
    if (begun) {
        shader_wait_end(&wait);
        report_wait(pso, shader_wait_now_us() - wait.start_us);
    }
    if (r != SHADER_WAIT_READY)
        return PIPELINE_UNAVAILABLE;
    PipelineOutputs key = variant_key(pso, nullptr);
    PipelineVariant* v = find_variant(pso, key);
    if (!v)
        v = request_variant(pso, key); // queued as urgent work
    if (!v)
        return PIPELINE_UNAVAILABLE;
    out->variant = v;
    if (v->state == VARIANT_BUILDING) {
        // Known from now on, not once made: a run that ends before the driver is done (the title's
        // watchdog, a lost device) would otherwise leave it at the back of the next run's queue again.
        remember_variant(pso, key, true);
        // One built ahead is made at background speed (urgent jobs run at full speed already).
        if (v->builder)
            gpu_job_hurry(v->builder);
        hold_variant(v);
        if (v->state == VARIANT_BUILDING)
            return PIPELINE_BUILDING;
    }
    if (v->state != VARIANT_READY)
        return PIPELINE_UNAVAILABLE;
    remember_dispatched(pso, v);
    out->desktop = v->desktop;
    out->signature = v->signature;
    return PIPELINE_MADE;
}

void console_pipeline_dispatched(ConsolePipelineState* pso, const PipelineVariant* variant) {
    remember_dispatched(pso, variant);
}

void console_pipeline_report_hold(const ConsolePipelineState* pso, u64 since_us, u64 until_us) {
    if (until_us < since_us + 50000)
        return;
    const ShaderProgram* cs = pso->programs[0];
    u64 ahead = since_us > pso->created_us ? since_us - pso->created_us : 0;
    LOG_I("d3d12",
          "a queue held a dispatch %llu ms for pipeline %p (program %016llx) to be made, created %llu ms "
          "before the hold",
          (unsigned long long)((until_us - since_us) / 1000), (const void*)pso,
          cs ? (unsigned long long)cs->key : 0ull, (unsigned long long)(ahead / 1000));
}

// --- desktop pipelines drawn before ------------------------------------------------------------------

// Every variant a draw adds is remembered by its pipeline's identity (in memory and in the shader
// cache's record log); a pipeline created later with that identity gets the variant built ahead.
#define KNOWN_CAPACITY     65536 // power of two; filled to half at most
#define KNOWN_PER_PIPELINE 4     // built ahead at most (the rest of the variant slots stay for draws)

static_assert(sizeof(PipelineOutputs) <= CACHE_RECORD_DATA_BYTES, "variants fit cache records");

struct KnownVariant {
    u64 identity; // 0: free
    PipelineOutputs outputs;
};

static KnownVariant* g_known;
static u32 g_known_count;
static SRWLOCK g_known_lock = SRWLOCK_INIT;

static u64 hash_u64(u64 h, u64 v) {
    for (u32 i = 0; i < 8; i++) {
        h ^= (v >> (8 * i)) & 0xFF;
        h *= 0x100000001b3ull;
    }
    return h;
}

// Under g_known_lock. False if known already or the table is full.
static bool known_add(u64 identity, const PipelineOutputs& outputs) {
    if (!g_known)
        return false;
    u32 slot = (u32)identity & (KNOWN_CAPACITY - 1);
    for (; g_known[slot].identity; slot = (slot + 1) & (KNOWN_CAPACITY - 1))
        if (g_known[slot].identity == identity &&
            memcmp(&g_known[slot].outputs, &outputs, sizeof(outputs)) == 0)
            return false;
    if (g_known_count >= KNOWN_CAPACITY / 2) {
        LOG_W_ONCE("d3d12", "more than %d desktop pipelines drawn; more aren't remembered",
                   KNOWN_CAPACITY / 2);
        return false;
    }
    g_known[slot].identity = identity;
    g_known[slot].outputs = outputs;
    g_known_count++;
    return true;
}

static u32 known_find(u64 identity, PipelineOutputs* out) {
    u32 count = 0;
    AcquireSRWLockShared(&g_known_lock);
    if (g_known) {
        u32 slot = (u32)identity & (KNOWN_CAPACITY - 1);
        for (; g_known[slot].identity && count < KNOWN_PER_PIPELINE; slot = (slot + 1) & (KNOWN_CAPACITY - 1))
            if (g_known[slot].identity == identity)
                out[count++] = g_known[slot].outputs;
    }
    ReleaseSRWLockShared(&g_known_lock);
    return count;
}

static void load_known_variants() {
    g_known = (KnownVariant*)calloc(KNOWN_CAPACITY, sizeof(KnownVariant));
    CacheRecord* records = (CacheRecord*)malloc(KNOWN_CAPACITY / 2 * sizeof(CacheRecord));
    if (!g_known || !records) {
        free(records);
        return;
    }
    u32 count = shader_cache_read_records(records, KNOWN_CAPACITY / 2);
    u32 known = 0;
    AcquireSRWLockExclusive(&g_known_lock);
    for (u32 i = 0; i < count; i++) {
        PipelineOutputs outputs;
        memcpy(&outputs, records[i].data, sizeof(outputs));
        known += records[i].id && known_add(records[i].id, outputs);
    }
    ReleaseSRWLockExclusive(&g_known_lock);
    free(records);
    if (known)
        LOG_I("d3d12", "%u desktop pipelines drawn in earlier runs are built ahead when titles create them",
              known);
}

static void append_record_job(void* context) {
    CacheRecord* record = (CacheRecord*)context;
    shader_cache_append_record(*record);
    free(record);
}

// A variant made for a draw (on the worker that made it), or one the title is stalled on (`stalled`).
static void remember_variant(const ConsolePipelineState* pso, const PipelineOutputs& key, bool stalled) {
    if (!pso->identity)
        return;
    AcquireSRWLockExclusive(&g_known_lock);
    bool added = known_add(pso->identity, key);
    ReleaseSRWLockExclusive(&g_known_lock);
    if (!added)
        return;
    // To the log on a worker: the write may block (titles stream from disk all the time), and this
    // worker's next urgent job may be what a draw waits for. Background work doesn't start while the
    // title is stalled, which may last until the run ends (its watchdog): the record of a variant
    // stalled on goes in the urgent lane, as the quickest of its jobs.
    CacheRecord* record = (CacheRecord*)calloc(1, sizeof(CacheRecord));
    if (!record)
        return;
    record->id = pso->identity;
    memcpy(record->data, &key, sizeof(key));
    bool queued = stalled ? gpu_job_queue(append_record_job, record)
                          : gpu_job_queue_background(append_record_job, record);
    if (!queued)
        free(record);
}

// --- the pipeline book -------------------------------------------------------------------------------

struct BookJob {
    BookPipeline entry;
    u32 blob_size; // the root signature, if the book doesn't have it, follows
};

static void book_job(void* context) {
    BookJob* job = (BookJob*)context;
    pipeline_book_note(job->entry, job->blob_size ? job + 1 : nullptr, job->blob_size);
    if (job->entry.program)
        pipeline_warm_note(book_entry_id(job->entry)); // made here: cached by the driver
    free(job);
}

// Queues a note for the book (and, for a pipeline made, the warm log), which writes the files: in the
// background (the write may block, and this may be a title thread or a worker whose next job a draw
// waits for).
static void queue_book_note(const BookPipeline& entry, const void* blob, u32 blob_size) {
    // A signature the book lacks is noted even when the entry is known (an earlier note of it was lost).
    bool new_signature = blob && pipeline_book_needs_signature(entry.signature, blob_size);
    if (!new_signature && !pipeline_book_would_change(entry) &&
        (!entry.program || pipeline_warm_has(book_entry_id(entry))))
        return; // nearly always, past the first run: nothing to allocate or write
    if (!new_signature)
        blob = nullptr;
    BookJob* job = (BookJob*)malloc(sizeof(BookJob) + (blob ? blob_size : 0));
    if (!job)
        return;
    job->entry = entry;
    job->blob_size = blob ? blob_size : 0;
    if (job->blob_size)
        memcpy(job + 1, blob, blob_size);
    if (!gpu_job_queue_background(book_job, job))
        free(job);
}

// A desktop compute pipeline was made, the driver taking `driver_ms`. Runs on the worker that made it,
// before the variant is published (dispatches read book_signature after that).
static void note_compute_pipeline(ConsolePipelineState* pso, ID3DBlob* signature, u32 driver_ms) {
    const ShaderProgram* cs = pso->programs[0];
    if (!pso->identity || !cs)
        return;
    BookPipeline entry = {};
    entry.identity = pso->identity;
    entry.signature = book_hash(signature->GetBufferPointer(), signature->GetBufferSize());
    entry.program = cs->key;
    entry.code_size = cs->code_size;
    entry.driver_ms = driver_ms;
    pso->book_signature = entry.signature;
    queue_book_note(entry, signature->GetBufferPointer(), (u32)signature->GetBufferSize());
}

// The pipeline's first dispatch (once per pipeline; its desktop pipeline is made).
static void note_dispatched(const ConsolePipelineState* pso) {
    if (!pso->identity || !pso->book_signature)
        return;
    BookPipeline entry = {};
    entry.identity = pso->identity;
    entry.signature = pso->book_signature;
    entry.flags = BOOK_DISPATCHED;
    queue_book_note(entry, nullptr, 0);
}

// Field by field: the descriptions have padding, which titles leave as it was on their side.
static u64 hash_fixed_state(const PipelineFixedState& f, u64 h) {
    const D3D12_BLEND_DESC& b = f.blend;
    h = hash_u64(h, b.AlphaToCoverageEnable);
    h = hash_u64(h, b.IndependentBlendEnable);
    for (u32 i = 0; i < 8; i++) {
        const D3D12_RENDER_TARGET_BLEND_DESC& t = b.RenderTarget[i];
        h = hash_u64(h, t.BlendEnable | (u64)t.LogicOpEnable << 1 | (u64)t.RenderTargetWriteMask << 2);
        h = hash_u64(h, t.SrcBlend | (u64)t.DestBlend << 8 | (u64)t.BlendOp << 16 |
                            (u64)t.SrcBlendAlpha << 24 | (u64)t.DestBlendAlpha << 32 |
                            (u64)t.BlendOpAlpha << 40 | (u64)t.LogicOp << 48);
    }
    const D3D12_RASTERIZER_DESC& r = f.rasterizer;
    h = hash_u64(h, r.FillMode | (u64)r.CullMode << 8 | (u64)r.FrontCounterClockwise << 16 |
                        (u64)r.DepthClipEnable << 17 | (u64)r.MultisampleEnable << 18 |
                        (u64)r.AntialiasedLineEnable << 19 | (u64)r.ConservativeRaster << 20 |
                        (u64)r.ForcedSampleCount << 32);
    u32 bits;
    h = hash_u64(h, (u32)r.DepthBias);
    memcpy(&bits, &r.DepthBiasClamp, 4);
    h = hash_u64(h, bits);
    memcpy(&bits, &r.SlopeScaledDepthBias, 4);
    h = hash_u64(h, bits);
    const D3D12_DEPTH_STENCIL_DESC& d = f.depth_stencil;
    h = hash_u64(h, d.DepthEnable | (u64)d.DepthWriteMask << 1 | (u64)d.DepthFunc << 8 |
                        (u64)d.StencilEnable << 16 | (u64)d.StencilReadMask << 24 |
                        (u64)d.StencilWriteMask << 32);
    const D3D12_DEPTH_STENCILOP_DESC* faces[2] = {&d.FrontFace, &d.BackFace};
    for (const D3D12_DEPTH_STENCILOP_DESC* s : faces)
        h = hash_u64(h, s->StencilFailOp | (u64)s->StencilDepthFailOp << 8 | (u64)s->StencilPassOp << 16 |
                            (u64)s->StencilFunc << 24);
    h = hash_u64(h, f.sample_mask);
    h = hash_u64(h, f.topology_type | (u64)f.strip_cut << 8 | (u64)f.element_count << 16);
    for (u32 i = 0; i < f.element_count && i < SHADER_MAX_VERTEX_ELEMENTS; i++) {
        const VertexElement& e = f.elements[i];
        h = hash_u64(h, e.slot | (u64)f.element_per_instance[i] << 8 | (u64)e.format << 16);
        h = hash_u64(h, e.offset | (u64)f.element_step_rate[i] << 32);
    }
    return h;
}

static u64 pipeline_identity(const ConsolePipelineState* pso) {
    u64 h = hash_u64(0xcbf29ce484222325ull, pso->compute);
    for (u32 i = 0; i < 2; i++)
        h = hash_u64(h, pso->programs[i] ? pso->programs[i]->key : 0);
    if (!pso->compute)
        h = hash_fixed_state(pso->fixed, h);
    return h ? h : 1;
}

struct PrepareJob {
    ConsolePipelineState* pso; // referenced for the job
    u64 cost;                  // its place in the background queue (prepare_cost)
    u32 count;
    PipelineOutputs outputs[KNOWN_PER_PIPELINE];
};

// Compute pipelines are built ahead of every graphics one: a dispatch waits until its pipeline is made,
// draws only within their budget (gpu/shader_schedule.h), and a loading screen creates thousands of
// graphics pipelines that would otherwise come first. Titles create far more compute pipelines than a
// load dispatches (the driver takes seconds over each of the largest), so those dispatched in earlier
// runs (`known`) come first, the smallest first; the others after them. Those the driver took a second
// or more over before (the pipeline book) are slow jobs, which take only some of the workers.
static u64 prepare_cost(const ConsolePipelineState* pso, bool known) {
    if (!pso->compute)
        return SHADER_GRAPHICS_COST_CLASS;
    u64 span = SHADER_GRAPHICS_COST_CLASS / 2;
    u64 size = pso->programs[0] ? pso->programs[0]->code_size : 0;
    if (size >= span)
        size = span - 1;
    u64 cost = known ? size : span + size;
    if (pipeline_book_driver_ms(pso->identity) >= SHADER_SLOW_JOB_MS)
        cost |= SHADER_COST_SLOW;
    return cost;
}

// Compute pipelines queued to be built ahead and not built yet, and how many were built since there were
// none: the moment they are all built is logged, as the title's loads stall on any that aren't.
static volatile long g_compute_ahead;
static volatile long g_compute_ahead_built;

static void compute_ahead_done(const ConsolePipelineState* pso) {
    if (!pso->compute)
        return;
    long built = InterlockedIncrement(&g_compute_ahead_built);
    if (InterlockedDecrement(&g_compute_ahead) == 0) {
        InterlockedExchange(&g_compute_ahead_built, 0);
        LOG_I("d3d12",
              "compute pipelines built ahead: all the title created so far are made (%ld since the last "
              "report)",
              built);
    }
}

static void prepare_job(void* context) {
    PrepareJob* job = (PrepareJob*)context;
    ConsolePipelineState* pso = job->pso;
    // Runs again once a program not built yet is (its build may wait for memory, or come last as one of
    // the costliest).
    for (u32 i = 0; i < 2; i++)
        if (pso->programs[i] && shader_program_then(pso->programs[i], prepare_job, job, job->cost))
            return;
    if (programs_ready(pso) && desktop_signature_exists(pso)) {
        u32 worker = gpu_job_worker();
        for (u32 i = 0; i < job->count; i++) {
            bool added;
            PipelineVariant* v = add_variant(pso, job->outputs[i], worker, &added);
            if (added)
                build_variant(pso, v);
        }
    }
    compute_ahead_done(pso);
    console_release(pso);
    free(job);
}

// Titles create the same pipeline several times over (deserialized again, derived without changes). A
// pipeline equal to a live one uses that one's desktop pipelines: one set to make, and what a draw
// with one waited for is ready for draws with the others.
#define LISTED_BUCKETS 16384 // power of two

static ConsolePipelineState* g_listed[LISTED_BUCKETS];
static SRWLOCK g_listed_lock = SRWLOCK_INIT;

// The live pipeline equal to `pso`, referenced; or nullptr, and `pso` is listed for later ones.
static ConsolePipelineState* find_twin_or_list(ConsolePipelineState* pso) {
    ConsolePipelineState** bucket = &g_listed[pso->identity & (LISTED_BUCKETS - 1)];
    AcquireSRWLockExclusive(&g_listed_lock);
    for (ConsolePipelineState* p = *bucket; p; p = p->next_listed) {
        // The root signatures are the same object, kept alive by both. A pipeline being destroyed
        // (no references left) is still listed until its destruction takes the lock.
        if (p->identity == pso->identity && p->root_signature == pso->root_signature &&
            p->compute == pso->compute && console_try_add_ref(p)) {
            ReleaseSRWLockExclusive(&g_listed_lock);
            return p;
        }
    }
    pso->next_listed = *bucket;
    pso->listed = true;
    *bucket = pso;
    ReleaseSRWLockExclusive(&g_listed_lock);
    return nullptr;
}

static void unlist_pipeline(ConsolePipelineState* pso) {
    if (!pso->listed)
        return;
    AcquireSRWLockExclusive(&g_listed_lock);
    ConsolePipelineState** link = &g_listed[pso->identity & (LISTED_BUCKETS - 1)];
    while (*link && *link != pso)
        link = &(*link)->next_listed;
    if (*link)
        *link = pso->next_listed;
    ReleaseSRWLockExclusive(&g_listed_lock);
}

// A new pipeline: its identity, then the twin it uses, or the variants drawn with that identity
// before, queued for building behind its programs.
static void pipeline_created(ConsolePipelineState* pso) {
    if (!pso->translated)
        return;
    pso->created_us = shader_wait_now_us();
    pso->identity = pipeline_identity(pso);
    pso->twin = find_twin_or_list(pso);
    if (pso->twin)
        return;
    PrepareJob found;
    found.count = known_find(pso->identity, found.outputs);
    found.cost = prepare_cost(pso, found.count != 0);
    // Compute pipelines have one variant (no outputs): built as soon as the program is, so the first
    // dispatch, which waits until its pipeline is made, doesn't also wait for the driver's compile.
    if (!found.count && pso->compute) {
        found.outputs[0] = variant_key(pso, nullptr);
        found.count = 1;
    }
    if (!found.count)
        return;
    PrepareJob* job = (PrepareJob*)malloc(sizeof(PrepareJob));
    if (!job || !console_try_add_ref(pso)) {
        free(job);
        return;
    }
    *job = found;
    job->pso = pso;
    if (pso->compute)
        InterlockedIncrement(&g_compute_ahead);
    if (!gpu_job_queue_background(prepare_job, job, job->cost)) {
        compute_ahead_done(pso);
        console_release(pso);
        free(job);
    }
}
