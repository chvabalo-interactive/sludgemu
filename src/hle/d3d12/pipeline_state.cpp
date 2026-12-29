// Console ID3D12PipelineState.
//
// Console pipeline states carry console GPU code, translated by gpu/shader_programs, and
// fixed-function state as hardware registers, decoded here into desktop descriptions. Desktop
// pipelines also depend on the formats drawn to, which console pipelines leave to the bound
// targets: they are made on a worker thread when a draw first uses a set of formats, and the draw
// waits for them (and for the programs). A console never skips a draw, and one pass of a multi-pass
// effect left out looks broken where a late frame only looks late. The draw budget determines when a
// delayed variant gets queue-front priority, not whether the draw is recorded.
//
// So that draws seldom wait, the formats each pipeline was drawn with are remembered, in memory and in
// the shader cache's record log, by the pipeline's identity (its programs and fixed-function state).
// A pipeline created with an identity drawn with before, in this run or an earlier one, gets those
// desktop pipelines made in the background once its programs are built; compute pipelines, which have
// one desktop pipeline, can also be built ahead. A pipeline equal to one still alive (created again, or
// derived without changes) uses that one's desktop pipelines.
//
// (The formats aren't predicted from the console pipeline itself: its packet holds them only in
// hardware encodings, which don't tell the desktop format of the view bound (sRGB or not, the stand-in
// formats), and titles create tens of thousands of pipelines they never draw with; desktop pipelines
// for all of them would cost minutes of driver compilation and gigabytes of memory.)
//
// The pipeline store keeps driver blobs. What it takes to remake them without the title
// (a compute pipeline's program and desktop root signature; a graphics pipeline's recipe: programs,
// fixed-function state, formats drawn to, desktop root signature) goes to the pipeline book, with the
// time the driver took over it: with a cold driver cache they are made before the title starts
// (gpu/pipeline_warmup.h), graphics pipelines described as here (gpu/graphics_pipeline.h). The book's
// recipes also tell which formats a pipeline was drawn with after a translator change, when the record
// log starts empty.

#include <intrin.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "gpu/compiler_prime.h"
#include "gpu/formats.h"
#include "gpu/gpu.h"
#include "gpu/pipeline_admission.h"
#include "gpu/pipeline_book.h"
#include "gpu/pipeline_store.h"
#include "gpu/pipeline_warmup.h"
#include "gpu/shader_cache.h"
#include "gpu/shader_programs.h"
#include "gpu/shader_schedule.h"
#include "gpu/static_samplers.h"
#include "gpu/warm_pool.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/d3d12_tables.h"
#include "hle/d3d12/descriptor_shadow.h"
#include "hle/d3d12/pixel_link.h"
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

static void unlist_pipeline(ConsolePipelineState* pso);

static void retire_variant_desktop(void* desktop) {
    gpu_retire((ID3D12PipelineState*)desktop);
}

static void pipeline_state_destroy(void* object) {
    ConsolePipelineState* pso = (ConsolePipelineState*)object;
    unlist_pipeline(pso);
    if (pso->promoted)
        console_release(pso->promoted);
    if (pso->twin)
        console_release(pso->twin);
    pipeline_variant_store_destroy(&pso->variant_store, retire_variant_desktop);
    pipeline_fixed_release(pso->fixed);
    if (pso->root_signature)
        console_release(pso->root_signature);
}

static void load_known_variants();
static void cold_compile_init();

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
    if (shader_cache_folder()[0]) {
        u64 what[2] = {shader_cache_generation(), gpu_driver_fingerprint()};
        warm_log_load_bad(shader_cache_folder(), book_hash(what, sizeof(what)));
    }
    graphics_pipeline_init(g_device);
    compiler_prime(g_device);
    load_known_variants();
    cold_compile_init();
}

static ConsolePipelineState* new_pipeline_state(bool compute, void* root_signature, const void* packet,
                                                usize packet_size) {
    // A compute pipeline's single variant slot rides in the same allocation as the object (zeroed
    // by console_alloc), so asking for it at the first dispatch cannot fail for storage.
    ConsolePipelineState* pso = (ConsolePipelineState*)console_alloc(
        sizeof(ConsolePipelineState) + (compute ? sizeof(PipelineVariant) : 0), &k_pipeline_state_class,
        g_pipeline_state_table, nullptr);
    if (packet)
        memcpy(pso->packet, packet, packet_size < sizeof(pso->packet) ? packet_size : sizeof(pso->packet));
    pso->compute = compute;
    InitializeSRWLock(&pso->lock);
    pipeline_variant_store_init(&pso->variant_store, compute ? 1 : PIPELINE_MAX_VARIANTS);
    if (compute)
        pso->variant_store.slots = (PipelineVariant*)(pso + 1);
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

// Keep the generic program available for mutable tables, aliases and unrepresentable views.
static u64 pipeline_identity(const ConsolePipelineState* pso);

// Use the ordinary pipeline book and store. The program key includes all view masks;
// the store also hashes the serialized signature, including the appended root parameters.
static ConsolePipelineState* binding_pipeline(ConsoleRootSignature* rs, ShaderProgram* program) {
    ConsolePipelineState* child = new_pipeline_state(true, rs, nullptr, 0);
    child->programs[0] = program;
    child->identity = pipeline_identity(child);
    child->translated = true;
    child->created_us = shader_wait_now_us();
    return child;
}

static ShaderProgram* compute_program(ConsolePipelineState* pso, const void* code, u32 size, ShaderInfo& info) {
    ShaderProgram* generic = shader_program_get(code, size, info);
    ConsoleRootSignature* rs = pso->root_signature;
    if (generic && rs && rs->binding_dwords && !info.gfx7 && info.parameter_count &&
        (info.native_used_count || info.range_count)) {
        info.binding_dwords = rs->binding_dwords;
        ShaderProgram* specialized = shader_program_get(code, size, info);
        if (specialized)
            pso->promoted = binding_pipeline(rs, specialized);
    }
    return generic;
}
// One observed refinement per program layout. Never compile a Cartesian product of view
// shapes: a later incompatible binding uses the ordinary shader. A racing dispatch never waits.
ConsolePipelineState* console_pipeline_views(ConsolePipelineState* pso, u64 integers, u64 bounded, u64 generic) {
    if (!pso->views_requested && !InterlockedExchange(&pso->views_requested, 1)) {
        ShaderProgram* program = shader_program_views(pso->programs[0], integers, bounded, generic);
        if (program) {
            ConsolePipelineState* child = binding_pipeline(pso->root_signature, program);
            child->excluded_bindings = generic;
            InterlockedExchangePointer((void* volatile*)&pso->promoted, child);
        }
    }
    auto* child = (ConsolePipelineState*)InterlockedCompareExchangePointer((void* volatile*)&pso->promoted, nullptr, nullptr);
    return child && child->excluded_bindings == generic ? child : nullptr;
}

struct StreamPipeline;
static void record_undrawn(ConsolePipelineState* pso);
static PipelineOutputs stream_outputs(const StreamPipeline& sp);

// ShaderInfo::ps_db_shader_control for a pipeline: alpha to coverage takes pixels away after the program, which
// the register's kill bit stands for.
u32 console_pixel_depth_control(u32 db_shader_control, const D3D12_BLEND_DESC& blend) {
    const u32 kill_enable = 1u << 6;
    return blend.AlphaToCoverageEnable ? db_shader_control | kill_enable : db_shader_control;
}

// The pixel shader of a vertex or mesh pipeline, if it has one (`mesh_link`: the mesh pipeline's
// ShaderInfo::mesh_param_link, nullptr for vertex pipelines).
static void request_pixel_program(ConsolePipelineState* pso, const ConsoleSerializedPipeline* s,
                                  const ConsoleGraphicsShaders& g, const u8* mesh_link) {
    const ConsoleSerializedShader& ps = s->stages[HW_STAGE_PS];
    if (!ps.code || !ps.code_size)
        return;
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_PIXEL;
    console_shader_launch(g.ps_rsrc1, g.ps_shared_vgprs, &info);
    console_user_data_layout(pso->root_signature->layout, CONSOLE_FIRST_ROOT_SGPR_GRAPHICS, &info);
    info.user_sgprs = g.ps_user_sgprs;
    info.ps_input_addr = g.ps_input_ena;
    info.ps_color_format = g.ps_color_format;
    info.ps_db_shader_control = console_pixel_depth_control(g.db_shader_control, pso->fixed->blend);
    if (mesh_link)
        memcpy(info.mesh_param_link, mesh_link, sizeof(info.mesh_param_link));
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
    console_shader_launch(g.vs_rsrc1, false, &info);
    console_user_data_layout(rs->layout, CONSOLE_FIRST_ROOT_SGPR_GRAPHICS, &info);
    info.user_sgprs = g.vs_user_sgprs;
    info.element_count = g.element_count;
    memcpy(info.elements, g.elements, sizeof(info.elements));
    info.vs_out_cntl = g.vs_out_cntl;
    pso->programs[0] = shader_program_get(vs.code, (u32)vs.code_size, info);
    request_pixel_program(pso, s, g, nullptr);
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
    console_shader_launch(g.gs_rsrc1, g.gs_shared_vgprs, &info);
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
    const ConsoleSerializedShader& ps = s->stages[HW_STAGE_PS];
    console_link_mesh_params((const u8*)ps.code, (u32)ps.code_size, nullptr, info.mesh_param_link);
    pso->programs[0] = shader_program_get(ms.code, (u32)ms.code_size, info);
    request_pixel_program(pso, s, g, info.mesh_param_link);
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
            console_shader_launch(c.rsrc1, false, &info);
            console_user_data_layout(pso->root_signature->layout, CONSOLE_FIRST_ROOT_SGPR_COMPUTE, &info);
            info.user_sgprs = c.user_sgprs;
            memcpy(info.threads, c.threads, sizeof(info.threads));
            info.group_id_mask = c.group_id_mask;
            info.thread_id_count = c.thread_id_count;
            info.lds_bytes = c.lds_bytes;
            info.wave_size = c.wave32 ? 32 : 64;
            pso->programs[0] = compute_program(pso, cs.code, (u32)cs.code_size, info);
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
    PipelineFixedState f;
    memset(&f, 0, sizeof(f));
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
    pso->fixed = pipeline_fixed_intern(f);
    if (!pso->fixed) {
        LOG_W("d3d12", "graphics pipeline: out of memory interning its fixed state; not created");
        console_release(pso);
        if (out)
            *out = nullptr;
        return E_OUTOFMEMORY;
    }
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
    STREAM_RENDER_TARGET_FORMATS = 15,
    STREAM_DEPTH_FORMAT = 16,
    STREAM_SAMPLE_DESC = 17,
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
    D3D12_SHADER_BYTECODE vs, gs, ps, ms, cs;
    D3D12_INPUT_LAYOUT_DESC layout; // the title's, valid while the pipeline is made
    PipelineFixedState fixed;
    D3D12_RT_FORMAT_ARRAY targets; // the render target formats the pipeline is made for (console formats)
    DXGI_FORMAT depth_format;      // the same for depth
    u32 sample_count;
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

void console_input_elements(const D3D12_INPUT_LAYOUT_DESC& layout, PipelineFixedState* f) {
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
        case STREAM_MS:
            memcpy(&out->ms, p, sizeof(out->ms));
            break;
        case STREAM_CS:
            memcpy(&out->cs, p, sizeof(out->cs));
            break;
        case STREAM_GS:
            memcpy(&out->gs, p, sizeof(out->gs));
            break;
        case STREAM_DS:
        case STREAM_HS:
        case STREAM_AS: {
            D3D12_SHADER_BYTECODE b;
            memcpy(&b, p, sizeof(b));
            if (b.BytecodeLength) {
                *why = "tessellation or amplification stages";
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
            console_input_elements(layout, &out->fixed);
            out->layout = layout;
            break;
        }
        case STREAM_STRIP_CUT:
            memcpy(&out->fixed.strip_cut, p, 4);
            break;
        case STREAM_TOPOLOGY_TYPE:
            memcpy(&out->fixed.topology_type, p, 4);
            break;
        case STREAM_RENDER_TARGET_FORMATS:
            memcpy(&out->targets, p, sizeof(out->targets));
            break;
        case STREAM_DEPTH_FORMAT:
            memcpy(&out->depth_format, p, 4);
            break;
        case STREAM_SAMPLE_DESC:
            memcpy(&out->sample_count, p, 4);
            break;
        default:
            break; // flags and console extensions: not needed here
        }
        at = ALIGN_UP(inner + k_subobject_size[type], (usize)8);
    }
    bool vs = out->vs.pShaderBytecode && out->vs.BytecodeLength;
    bool ms = out->ms.pShaderBytecode && out->ms.BytecodeLength;
    bool cs = out->cs.pShaderBytecode && out->cs.BytecodeLength;
    if ((u32)vs + (u32)ms + (u32)cs != 1) {
        *why = vs || ms || cs ? "a vertex, mesh or compute shader with another of them"
                              : "no vertex, mesh or compute shader";
        return false;
    }
    return true;
}

// Container vertex shaders leave loading their inputs to the driver's fetch subroutine, which loads
// each input layout element the shader reads (matched by semantic) into four registers: inputs the code
// never reads get none, so the ones it reads are packed in register order.
void console_fetch_layout(const D3D12_INPUT_LAYOUT_DESC& layout, const ConsoleContainerShader& vs,
                          ShaderInfo* info) {
    for (u32 i = 0; i < layout.NumElements && i < SHADER_MAX_VERTEX_ELEMENTS; i++) {
        const D3D12_INPUT_ELEMENT_DESC& e = layout.pInputElementDescs[i];
        for (u32 k = 0; e.SemanticName && k < vs.input_count; k++) {
            const ContainerInput& in = vs.inputs[k];
            if (in.semantic_index != e.SemanticIndex || _stricmp(in.semantic, e.SemanticName) != 0)
                continue;
            u32 rank = 0;
            for (u32 j = 0; j < vs.input_count; j++)
                rank += vs.inputs[j].used && vs.inputs[j].reg < in.reg;
            u32 vgpr =
                (vs.es_item_dwords ? CONTAINER_ES_FETCH_FIRST_VGPR : CONTAINER_FETCH_FIRST_VGPR) + 4u * rank;
            if (in.used && vgpr + 4 <= 256) {
                info->fetch_vgpr[i] = (u8)vgpr;
                info->fetch_components[i] = in.mask & 8 ? 4 : in.mask & 4 ? 3 : in.mask & 2 ? 2 : 1;
            }
            break;
        }
    }
}

// The number type of each render target of `targets` (ShaderInfo::ps_integer_targets).
u16 console_integer_targets(const D3D12_RT_FORMAT_ARRAY& targets) {
    u16 mask = 0;
    u32 count = targets.NumRenderTargets < 8 ? targets.NumRenderTargets : 8;
    for (u32 i = 0; i < count; i++) {
        ShadowElement element = desktop_view_element(format_desktop(targets.RTFormats[i]));
        mask |= (u16)((element == SHADOW_ELEMENT_UINT ? 1u : element == SHADOW_ELEMENT_SINT ? 2u : 0u) << (i * 2));
    }
    return mask;
}

// What a container says of its program's user data: a root parameter's first user SGPR is `first_sgpr`, but
// in Xbox One programs.
static void container_user_data(const ConsolePipelineState* pso, const ConsoleContainerShader& shader,
                                u32 first_sgpr, ShaderInfo* info) {
    info->gfx7 = shader.gfx7;
    info->gfx7_images = shader.gfx7_images;
    info->native_layout = shader.native_layout;
    info->native_layout_count = shader.native_layout_count;
    info->native_used = shader.native_used;
    info->native_used_count = shader.native_used_count;
    console_user_data_layout(pso->root_signature->layout,
                             shader.gfx7 ? CONSOLE_GFX7_FIRST_ROOT_SGPR : first_sgpr, info);
    info->user_sgprs = shader.user_sgprs;
}

// The pixel program of a stream pipeline, its inputs linked to the outputs of `exporter` (the vertex or mesh
// shader's container). Mesh pipelines (`mesh_link` not nullptr) get their ShaderInfo::mesh_param_link there.
static bool request_stream_pixel(ConsolePipelineState* pso, const StreamPipeline& sp,
                                 const ConsoleContainerShader& exporter, u8* mesh_link, const char** why) {
    if (!sp.ps.pShaderBytecode || !sp.ps.BytecodeLength) {
        if (mesh_link)
            console_link_mesh_params(nullptr, 0, nullptr, mesh_link);
        return true;
    }
    ConsoleContainerShader ps;
    u64 ct0 = prof_enabled() ? prof_now_qpc() : 0;
    bool opened = console_container_open(sp.ps.pShaderBytecode, sp.ps.BytecodeLength, SHADER_PIXEL, &ps, why);
    if (ct0)
        prof_record(PROF_CONTAINER_PARSE, prof_qpc_to_us(prof_now_qpc() - ct0), 0, "shader", "container_ps");
    if (!opened)
        return false;
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_PIXEL;
    info.vgpr_count = ps.vgpr_count;
    info.initial_float_mode = ps.float_mode;
    info.has_initial_float_mode = true;
    container_user_data(pso, ps, CONSOLE_FIRST_ROOT_SGPR_GRAPHICS, &info);
    info.ps_input_addr = ps.ps_input_addr;
    info.ps_color_format = ps.ps_color_format;
    info.ps_db_shader_control = console_pixel_depth_control(ps.db_shader_control, sp.fixed.blend);
    info.ps_integer_targets = console_integer_targets(sp.targets);
    pso->ps_integer_targets = info.ps_integer_targets;
    console_link_pixel_inputs(exporter, ps, &info);
    if (mesh_link) {
        console_link_mesh_params(ps.code, ps.code_size, info.ps_input_param, info.mesh_param_link);
        memcpy(mesh_link, info.mesh_param_link, sizeof(info.mesh_param_link));
    }
    pso->programs[1] = shader_program_get(ps.code, ps.code_size, info);
    console_container_close(&ps);
    return true;
}

// The user SGPRs of a geometry pipeline's vertex and geometry shaders: placed as a mesh shader's.
static void geometry_user_data(const ConsolePipelineState* pso, ShaderInfo* info) {
    u32 root_end = console_user_data_layout(pso->root_signature->layout, CONSOLE_MESH_FIRST_ROOT_SGPR, info);
    info->user_sgpr_first = CONSOLE_MESH_FIRST_USER_SGPR;
    info->user_sgprs = (u8)(root_end - CONSOLE_MESH_FIRST_USER_SGPR);
}

// The geometry program of a stream pipeline whose vertex shader is `vs`, and the pixel program, its inputs
// linked to the geometry shader's outputs.
static bool request_stream_geometry(ConsolePipelineState* pso, const StreamPipeline& sp,
                                    const ConsoleContainerShader& vs, const char** why) {
    ConsoleContainerShader gs;
    if (!console_container_open(sp.gs.pShaderBytecode, sp.gs.BytecodeLength, SHADER_GEOMETRY, &gs, why))
        return false;
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_GEOMETRY;
    info.vgpr_count = gs.vgpr_count;
    info.initial_float_mode = gs.float_mode;
    info.has_initial_float_mode = true;
    geometry_user_data(pso, &info);
    info.wave_size = gs.wave32 ? 32 : 64;
    info.vs_out_cntl = gs.vs_out_cntl;
    info.es_item_dwords = vs.es_item_dwords;
    info.gs_input_vertices = gs.gs_input_vertices;
    info.gs_output_topology = gs.gs_output_topology;
    info.gs_vertex_dwords = gs.gs_vertex_dwords;
    info.gs_max_vertices = gs.gs_max_vertices;
    info.gs_lane_dwords = gs.gs_lane_dwords;
    info.gs_position_reg = gs.gs_position_reg;
    info.gs_layer_reg = gs.gs_layer_reg;
    info.gs_viewport_reg = gs.gs_viewport_reg;
    for (u32 i = 0; i < gs.slot_count; i++)
        info.gs_param_reg[gs.slots[i].slot] = (u8)(gs.slots[i].row + 1);
    pso->programs[2] = shader_program_get(gs.code, gs.code_size, info);
    bool pixel = request_stream_pixel(pso, sp, gs, nullptr, why);
    console_container_close(&gs);
    return pixel && pso->programs[2] != nullptr;
}

// Programs from the stream's vertex, geometry and pixel shader containers.
static bool request_stream_programs(ConsolePipelineState* pso, const StreamPipeline& sp,
                                    const PipelineFixedState& fixed, const char** why) {
    ConsoleContainerShader vs;
    u64 ct0 = prof_enabled() ? prof_now_qpc() : 0;
    bool opened = console_container_open(sp.vs.pShaderBytecode, sp.vs.BytecodeLength, SHADER_VERTEX, &vs, why);
    if (ct0)
        prof_record(PROF_CONTAINER_PARSE, prof_qpc_to_us(prof_now_qpc() - ct0), 0, "shader", "container_vs");
    if (!opened)
        return false;
    bool geometry = sp.gs.pShaderBytecode && sp.gs.BytecodeLength;
    if (geometry != (vs.es_item_dwords != 0)) {
        *why = geometry ? "a geometry shader after a vertex shader not compiled to feed one"
                        : "a vertex shader compiled to feed a geometry shader without one";
        console_container_close(&vs);
        return false;
    }
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_VERTEX;
    info.vgpr_count = vs.vgpr_count;
    info.initial_float_mode = vs.float_mode;
    info.has_initial_float_mode = true;
    if (vs.es_item_dwords) {
        geometry_user_data(pso, &info);
        info.wave_size = vs.wave32 ? 32 : 64;
        info.es_item_dwords = vs.es_item_dwords;
    } else {
        container_user_data(pso, vs, CONSOLE_FIRST_ROOT_SGPR_GRAPHICS, &info);
    }
    info.vs_out_cntl = vs.vs_out_cntl;
    info.element_count = fixed.element_count;
    memcpy(info.elements, fixed.elements, sizeof(info.elements));
    console_fetch_layout(sp.layout, vs, &info);
    pso->programs[0] = shader_program_get(vs.code, vs.code_size, info);
    bool rest = geometry ? request_stream_geometry(pso, sp, vs, why)
                         : request_stream_pixel(pso, sp, vs, nullptr, why);
    console_container_close(&vs);
    return rest && pso->programs[0] != nullptr;
}

// Programs from the stream's mesh and pixel shader containers. The mesh shader runs in the geometry stage,
// user SGPRs and root parameters placed as in request_mesh_programs.
static bool request_stream_mesh_programs(ConsolePipelineState* pso, const StreamPipeline& sp,
                                         PipelineFixedState* fixed, const char** why) {
    pso->mesh = true;
    ConsoleContainerShader ms;
    u64 ct0 = prof_enabled() ? prof_now_qpc() : 0;
    bool opened = console_container_open(sp.ms.pShaderBytecode, sp.ms.BytecodeLength, SHADER_MESH, &ms, why);
    if (ct0)
        prof_record(PROF_CONTAINER_PARSE, prof_qpc_to_us(prof_now_qpc() - ct0), 0, "shader", "container_ms");
    if (!opened)
        return false;
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_MESH;
    info.vgpr_count = ms.vgpr_count;
    info.initial_float_mode = ms.float_mode;
    info.has_initial_float_mode = true;
    u32 root_end = console_user_data_layout(pso->root_signature->layout, CONSOLE_MESH_FIRST_ROOT_SGPR, &info);
    if (root_end != CONSOLE_MESH_FIRST_USER_SGPR + ms.user_sgprs)
        LOG_W_ONCE("d3d12",
                   "a mesh pipeline's root data ends at s%u, but its user SGPRs at s%u: its mesh shader isn't "
                   "translated",
                   root_end, CONSOLE_MESH_FIRST_USER_SGPR + ms.user_sgprs);
    info.mesh_root_end = (u8)root_end;
    info.user_sgpr_first = CONSOLE_MESH_FIRST_USER_SGPR;
    info.user_sgprs = ms.user_sgprs;
    info.wave_size = ms.wave32 ? 32 : 64;
    info.lds_bytes = ms.lds_bytes;
    info.mesh_topology = ms.mesh_lines ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    info.mesh_threads = ms.mesh_threads;
    info.mesh_max_vertices = ms.mesh_max_vertices;
    info.mesh_max_primitives = ms.mesh_max_primitives;
    info.vs_out_cntl = ms.vs_out_cntl;
    fixed->topology_type = (D3D12_PRIMITIVE_TOPOLOGY_TYPE)info.mesh_topology;
    bool pixel = request_stream_pixel(pso, sp, ms, info.mesh_param_link, why);
    if (pixel)
        pso->programs[0] = shader_program_get(ms.code, ms.code_size, info);
    console_container_close(&ms);
    return pixel && pso->programs[0] != nullptr;
}

void console_compute_launch(const ConsoleContainerShader& c, ShaderInfo* info) {
    u32 rsrc2 = c.compute_rsrc2;
    for (u32 i = 0; i < 3; i++)
        info->threads[i] = c.threads[i];
    info->group_id_mask =
        (u8)((rsrc2 >> 7) & 7) | (u8)(((rsrc2 >> 10) & 1) << 3); // TGID_X/Y/Z_EN, TG_SIZE_EN
    info->thread_id_count = (u8)(((rsrc2 >> 11) & 3) + 1);
    info->lds_bytes = ((rsrc2 >> 15) & 0x1FF) * 512;
    info->wave_size = c.wave32 ? 32 : 64;
}

// The program of a compute pipeline from its shader container.
static bool request_compute_program(ConsolePipelineState* pso, const D3D12_SHADER_BYTECODE& cs, const char** why) {
    ConsoleContainerShader c;
    u64 ct0 = prof_enabled() ? prof_now_qpc() : 0;
    bool opened = console_container_open(cs.pShaderBytecode, cs.BytecodeLength, SHADER_COMPUTE, &c, why);
    if (ct0)
        prof_record(PROF_CONTAINER_PARSE, prof_qpc_to_us(prof_now_qpc() - ct0), 0, "shader", "container_cs");
    if (!opened)
        return false;
    ShaderInfo info;
    memset(&info, 0, sizeof(info));
    info.stage = SHADER_COMPUTE;
    info.vgpr_count = c.vgpr_count;
    info.initial_float_mode = c.float_mode;
    info.has_initial_float_mode = true;
    container_user_data(pso, c, CONSOLE_FIRST_ROOT_SGPR_COMPUTE, &info);
    console_compute_launch(c, &info);
    pso->programs[0] = compute_program(pso, c.code, c.code_size, info);
    console_container_close(&c);
    return pso->programs[0] != nullptr;
}

// A graphics pipeline from shader containers and fixed state, read from a stream or a description.
static HRESULT create_stream_pipeline(const StreamPipeline& sp, bool readable, const char* why, REFIID iid,
                                      void** out) {
    bool compute = readable && sp.cs.pShaderBytecode && sp.cs.BytecodeLength;
    bool fixed_oom = false;
    ConsolePipelineState* pso = new_pipeline_state(compute, readable ? sp.root_signature : nullptr, nullptr, 0);
    if (readable && !pso->root_signature) {
        why = "no root signature";
        readable = false;
    }
    if (readable) {
        if (compute) {
            pso->translated = request_compute_program(pso, sp.cs, &why);
        } else {
            PipelineFixedState fixed = sp.fixed;
            if (fixed.topology_type >= D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH ||
                fixed.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED)
                fixed.topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            if (sp.ms.pShaderBytecode && sp.ms.BytecodeLength)
                pso->translated = request_stream_mesh_programs(pso, sp, &fixed, &why);
            else
                pso->translated = request_stream_programs(pso, sp, fixed, &why);
            if (pso->translated) {
                pso->fixed = pipeline_fixed_intern(fixed);
                if (!pso->fixed) {
                    pso->translated = false;
                    why = "out of memory interning fixed state";
                    fixed_oom = true;
                }
            }
        }
        if (!compute)
            pso->created_for = stream_outputs(sp);
        pipeline_created(pso);
        if (pso->translated && !compute)
            record_undrawn(pso);
    }
    if (fixed_oom) {
        LOG_W("d3d12", "pipeline state %p from a stream: out of memory interning its fixed state; not created", pso);
        console_release(pso);
        if (out)
            *out = nullptr;
        return E_OUTOFMEMORY;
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
    sp.gs = desc->GS;
    sp.ps = desc->PS;
    sp.layout = desc->InputLayout;
    default_fixed_state(&sp.fixed);
    sp.fixed.blend = desc->BlendState;
    sp.fixed.sample_mask = desc->SampleMask;
    sp.fixed.rasterizer = desc->RasterizerState;
    sp.fixed.depth_stencil = desc->DepthStencilState;
    console_input_elements(desc->InputLayout, &sp.fixed);
    sp.fixed.strip_cut = desc->IBStripCutValue;
    sp.fixed.topology_type = desc->PrimitiveTopologyType;
    const char* why = nullptr;
    bool readable = true;
    if (desc->HS.BytecodeLength || desc->DS.BytecodeLength) {
        why = "tessellation stages";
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
    StreamPipeline sp;
    memset(&sp, 0, sizeof(sp));
    sp.root_signature = (ConsoleRootSignature*)desc->pRootSignature;
    sp.cs = desc->CS;
    bool readable = sp.cs.pShaderBytecode && sp.cs.BytecodeLength;
    return create_stream_pipeline(sp, readable, readable ? nullptr : "no compute shader", iid, out);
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
    pso->created_for = src->created_for;
    memcpy(pso->programs, src->programs, sizeof(pso->programs));
    if (!src->compute && src->fixed) {
        PipelineFixedState fixed = *src->fixed;
        const DerivedState* d = (const DerivedState*)descs;
        for (u32 i = 0; i < count; i++) {
            switch (d[i].type) {
            case DERIVED_DEPTH_STENCIL:
                fixed.depth_stencil = d[i].depth_stencil;
                break;
            case DERIVED_RASTERIZER:
                fixed.rasterizer = d[i].rasterizer;
                break;
            case DERIVED_BLEND:
                fixed.blend = d[i].blend;
                break;
            case DERIVED_SAMPLE_MASK:
                fixed.sample_mask = d[i].sample_mask;
                break;
            default:
                break; // console options and limits: nothing on the desktop
            }
        }
        pso->fixed = pipeline_fixed_intern(fixed);
        if (!pso->fixed) {
            LOG_W("d3d12", "derived pipeline: out of memory interning its fixed state; not created");
            console_release(pso);
            if (out)
                *out = nullptr;
            return E_OUTOFMEMORY;
        }
    }
    pipeline_created(pso);
    return console_return(pso, iid, out);
}

// --- desktop pipelines -------------------------------------------------------------------------------

static bool programs_ready(const ConsolePipelineState* pso) {
    for (u32 i = 0; i < PIPELINE_PROGRAMS; i++)
        if (pso->programs[i] && pso->programs[i]->state != PROGRAM_READY)
            return false;
    return true;
}

static bool programs_failed(const ConsolePipelineState* pso) {
    for (u32 i = 0; i < PIPELINE_PROGRAMS; i++)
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
        const ShaderProgram* c = pso->programs[2];
        snprintf(reason, sizeof(reason), "a program failed: %016llx %s, %016llx %s, %016llx %s",
                 a ? (unsigned long long)a->key : 0ull, a && a->state == PROGRAM_FAILED ? "failed" : "ok",
                 b ? (unsigned long long)b->key : 0ull, b && b->state == PROGRAM_FAILED ? "failed" : "ok",
                 c ? (unsigned long long)c->key : 0ull, c && c->state == PROGRAM_FAILED ? "failed" : "ok");
    } else {
        snprintf(reason, sizeof(reason), "its desktop pipeline could not be made (see above)");
    }
    if (InterlockedExchange(&pso->skip_reported, 1) == 0)
        LOG_W("d3d12", "%s with pipeline %p skipped: %s", what, (void*)pso, reason);
}

// The desktop pipeline of a vertex or mesh pipeline drawn to `o`, described as the warm-up's helpers
// describe it (gpu/graphics_pipeline.h): drivers take kept blobs (gpu/pipeline_store.h) only for identical
// descriptions.
static void dump_failed_pso_blob(u64 pso_key, const char* stage, u64 prog_key, const void* dxil,
                                 usize dxil_size) {
    if (!dxil || !dxil_size)
        return;
    const wchar_t* folder = shader_cache_folder();
    if (!folder || !folder[0])
        return;
    wchar_t dir[MAX_PATH], path[MAX_PATH];
    _snwprintf(dir, MAX_PATH, L"%sfailed_psos", folder);
    dir[MAX_PATH - 1] = 0;
    CreateDirectoryW(dir, nullptr);
    _snwprintf(path, MAX_PATH, L"%s\\%016llx_%S_%016llx.dxil", dir, (unsigned long long)pso_key, stage,
               (unsigned long long)prog_key);
    path[MAX_PATH - 1] = 0;
    if (GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES)
        return;
    HANDLE f = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        WriteFile(f, dxil, (DWORD)dxil_size, &written, nullptr);
        CloseHandle(f);
    }
}

static ID3D12PipelineState* make_graphics(const ConsolePipelineState* pso, const PipelineOutputs& o,
                                          ID3D12RootSignature* signature, u64 key, HRESULT* result,
                                          PipelineOrigin* origin, PipelineStoreWrite* write, bool live_only = false) {
    // Quad sample mask variants draw with the pixel program translated for them (ready before they're built).
    ShaderProgram* psprog = o.quad_mask ? pso->quad_program : pso->programs[1];
    if (o.quad_mask && (!psprog || psprog->state != PROGRAM_READY)) {
        LOG_W("d3d12", "a quad sample mask variant of pipeline %p is built before its pixel program (%s)",
              (const void*)pso, psprog ? "not ready" : "none");
        *result = E_FAIL;
        return nullptr;
    }
    const ShaderBinary* firstp = shader_program_binary_lock(pso->programs[0]);
    const ShaderBinary* psp = psprog ? shader_program_binary_lock(psprog) : nullptr;
    ShaderProgram* gsprog = pso->programs[2];
    const ShaderBinary* gsp = gsprog ? shader_program_binary_lock(gsprog) : nullptr;
    auto unlock = [&] {
        if (gsprog)
            shader_program_binary_unlock(gsprog);
        if (psprog)
            shader_program_binary_unlock(psprog);
        shader_program_binary_unlock(pso->programs[0]);
    };
    if (!firstp || (psprog && !psp) || (gsprog && !gsp)) {
        // binary_lock returns with the lock held even on failure: release all unconditionally.
        unlock();
        *result = E_FAIL; // its DXIL is gone (logged)
        return nullptr;
    }
    const ShaderBinary& first = *firstp;
    const ShaderBinary* ps = psp;
    const D3D12_SHADER_BYTECODE* gs = nullptr;
    D3D12_SHADER_BYTECODE geometry;
    if (gsp) {
        geometry = {gsp->dxil, gsp->dxil_size};
        gs = &geometry;
    } else if (o.rect_list && !pso->mesh) {
        gs = shader_rect_list_gs(first.vs_param_mask);
        if (!gs) {
            unlock();
            *result = E_FAIL;
            return nullptr;
        }
    }
    if (!pso->fixed) {
        unlock();
        *result = E_FAIL;
        return nullptr;
    }
    GraphicsPipelineDesc d;
    graphics_pipeline_describe(*pso->fixed, o, pso->mesh, signature, first, ps, gs, &d);
    ID3D12PipelineState* desktop = nullptr;
    if (live_only) {
        PipelineDigest digest;
        graphics_pipeline_digest(d, &digest);
        desktop = pipeline_store_live(digest);
        unlock();
        return desktop;
    }
    HRESULT hr = graphics_pipeline_create(d, key, &desktop, origin, write);
    if (hr == PIPELINE_E_DRIVER_CRASH) {
        LOG_W("d3d12", "driver crashed compiling %s pipeline (%s %016llx ps %016llx); retrying via HLSL/DXC",
              pso->mesh ? "mesh" : "graphics", pso->mesh ? "ms" : "vs",
              (unsigned long long)pso->programs[0]->key,
              psprog ? (unsigned long long)psprog->key : 0ull);
        ShaderBinary fb_first = {}, fb_ps = {};
        bool got_first = shader_program_compile_hlsl(pso->programs[0], &fb_first);
        bool got_ps = psprog && shader_program_compile_hlsl(psprog, &fb_ps);
        if (got_first || got_ps) {
            const ShaderBinary& use_first = got_first ? fb_first : first;
            const ShaderBinary* use_ps = got_ps ? &fb_ps : ps;
            graphics_pipeline_describe(*pso->fixed, o, pso->mesh, signature, use_first, use_ps, gs, &d);
            hr = graphics_pipeline_create(d, key, &desktop, origin, write);
            shader_binary_free(&fb_first);
            shader_binary_free(&fb_ps);
        }
    }
    *result = hr;
    if (FAILED(hr) && hr != E_OUTOFMEMORY) { // out of memory: build_variant tries again
        LOG_W("d3d12",
              "creating a translated %s pipeline failed (0x%08lx): key %016llx %s %016llx (%zu B) ps %016llx (%zu B)",
              pso->mesh ? "mesh" : "graphics", (unsigned long)hr, (unsigned long long)key,
              pso->mesh ? "ms" : "vs", (unsigned long long)pso->programs[0]->key, first.dxil_size,
              psprog ? (unsigned long long)psprog->key : 0ull, ps ? ps->dxil_size : 0);
        dump_failed_pso_blob(key, pso->mesh ? "ms" : "vs", pso->programs[0]->key, first.dxil, first.dxil_size);
        if (gsp)
            dump_failed_pso_blob(key, "gs", gsprog->key, gsp->dxil, gsp->dxil_size);
        if (ps && psprog)
            dump_failed_pso_blob(key, "ps", psprog->key, ps->dxil, ps->dxil_size);
    }
    unlock();
    return desktop;
}

static ID3D12PipelineState* create_compute(const ConsolePipelineState* pso, ID3D12RootSignature* signature,
                                           u64 key, HRESULT* result, PipelineOrigin* origin, bool cached_only,
                                           PipelineStoreWrite* write) {
    ShaderProgram* program = pso->programs[0];
    const ShaderBinary* csp = shader_program_binary_lock(program);
    if (!csp) {
        shader_program_binary_unlock(program);
        *result = E_FAIL; // its DXIL is gone (logged)
        return nullptr;
    }
    const ShaderBinary& cs = *csp;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = signature;
    d.CS = {cs.dxil, cs.dxil_size};
    ID3D12PipelineState* desktop = nullptr;
    HRESULT hr = pipeline_store_make_compute(g_device, d, key, &desktop, origin, cached_only, write);
    if (hr == PIPELINE_E_DRIVER_CRASH && !cached_only) {
        LOG_W("d3d12", "driver crashed compiling compute pipeline (cs %016llx); retrying via HLSL/DXC",
              (unsigned long long)program->key);
        ShaderBinary fallback = {};
        if (shader_program_compile_hlsl(program, &fallback)) {
            d.CS = {fallback.dxil, fallback.dxil_size};
            hr = pipeline_store_make_compute(g_device, d, key, &desktop, origin, false, write);
            shader_binary_free(&fallback);
        }
    }
    *result = hr;
    if (FAILED(hr) && hr != E_OUTOFMEMORY && hr != PIPELINE_E_CACHE_MISS) {
        LOG_W("d3d12", "creating a translated compute pipeline failed (0x%08lx): key %016llx cs %016llx (%zu B)",
              (unsigned long)hr, (unsigned long long)key, (unsigned long long)program->key, cs.dxil_size);
        dump_failed_pso_blob(key, "cs", program->key, cs.dxil, cs.dxil_size);
    }
    shader_program_binary_unlock(program);
    return desktop;
}

// What a variant is keyed by: the formats drawn to. A pipeline that neither tests nor writes depth or
// stencil works with any depth target bound; desktop wants no depth format in it then (and its
// variants don't differ by depth target). Programs must be ready.
static u8 variant_key_flags(const ConsolePipelineState* pso) {
    u8 flags = 0;
    if (pso->mesh || pso->programs[2])
        flags |= VARIANT_KEY_IGNORE_RECT; // the mesh or geometry shader decides what it draws
    const ShaderProgram* ps = pso->programs[1];
    if (!ps)
        flags |= VARIANT_KEY_IGNORE_QUAD;
    if ((!pso->fixed ||
         (!pso->fixed->depth_stencil.DepthEnable && !pso->fixed->depth_stencil.StencilEnable)) &&
        !(ps && ps->binary.ps_writes_depth))
        flags |= VARIANT_KEY_IGNORE_DEPTH;
    return flags;
}

static PipelineOutputs variant_key(const ConsolePipelineState* pso, const PipelineOutputs* outputs) {
    return pipeline_outputs_mask(pso->compute ? nullptr : outputs,
                                 pso->compute ? 0u : variant_key_flags(pso));
}

static PipelineVariant* find_variant(ConsolePipelineState* pso, const PipelineOutputs& key) {
    return pipeline_variant_find_inline(&pso->variant_store, key);
}

// The variant for `key`: an existing one, or a new one being built (`*added`: the caller builds it,
// `builder` being the background job that does, or 0). nullptr (logged once) when the pipeline has
// no room for more, or with `*oom` set when the variant storage could not be allocated (nothing
// published then; the next add retries it).
static PipelineVariant* add_variant(ConsolePipelineState* pso, const PipelineOutputs& key, u32 builder,
                                    bool* added, bool* oom = nullptr) {
    bool alloc_oom = false;
    u8 key_flags = pso->compute ? 0u : variant_key_flags(pso);
    PipelineVariant* v =
        pipeline_variant_add(&pso->variant_store, key, builder, added, &alloc_oom, key_flags);
    if (oom)
        *oom = alloc_oom;
    if (!v) {
        if (alloc_oom)
            LOG_W_ONCE("d3d12", "a pipeline's variant storage could not be allocated (out of memory); "
                                "draws and dispatches with it ask for it again");
        else
            LOG_W_ONCE("d3d12", "a pipeline is drawn with more than %d sets of formats; draws skipped",
                       PIPELINE_MAX_VARIANTS);
    }
    // The pixel program declares each output as the number type of the target its pipeline was made for;
    // a target of another type bound in its place takes the output converted by value.
    if (*added) {
        if (!pso->compute) {
            for (u32 i = 0; i != key.render_target_count; i++) {
                if (i == 8)
                    break;
                ShadowElement bound = desktop_view_element((DXGI_FORMAT)key.render_target_formats[i]);
                if (key.render_target_formats[i]) {
                    if ((u32)bound != ((pso->ps_integer_targets >> (i * 2)) & 3u))
                        LOG_W_ONCE("d3d12",
                                   "render target %u of format %u is drawn with a pixel program made for a target of "
                                   "another number type (made for 0x%x); its output is converted by value",
                                   i, key.render_target_formats[i], pso->ps_integer_targets);
                }
            }
        }
    }
    return v;
}

static void note_compute_pipeline(ConsolePipelineState* pso, ID3DBlob* signature, u32 driver_ms,
                                  u32 flags = 0);
static void note_compute_pipeline_now(ConsolePipelineState* pso, u32 flags);
static void count_pipeline(bool compute, PipelineOrigin origin, u32 driver_ms);
static u64 store_key(const ConsolePipelineState* pso, const PipelineOutputs& outputs, ID3DBlob* serialized);
static void note_graphics_pipeline(const ConsolePipelineState* pso, const PipelineOutputs& outputs,
                                   ID3DBlob* signature, u32 driver_ms, u32 flags = 0);
static void cold_compile_wake();

static void variant_arm_stall(PipelineVariant* v) {
    if (v->state == VARIANT_BUILDING && InterlockedCompareExchange(&v->stall_counted, 1, 0) == 0) {
        shader_urgent_pso_begin();
        if (v->state != VARIANT_BUILDING && InterlockedExchange(&v->stall_counted, 0) == 1) {
            shader_urgent_pso_end();
            cold_compile_wake();
        }
    }
}

static void finish_variant(PipelineVariant* v, ID3D12PipelineState* desktop, ID3D12RootSignature* signature,
                           bool abandoned = false) {
    // A guess no draw came for yet: the pipeline store and the driver keep what it took to make, not this
    // process its memory (most are never drawn with).
    // A speculative failure must not permanently fail a later real draw either.
    // A draw can clear guessed while a nonblocking admission is being refused.
    // Publish LET_GO even then: the waiting draw retries through take_guess.
    bool let_go = abandoned || v->guessed;
    if (let_go && desktop) {
        desktop->Release();
        desktop = nullptr;
    }
    v->signature = signature;
    v->desktop = desktop;
    v->done_us = shader_wait_now_us();
    shader_compile_progress();
    InterlockedExchange((volatile LONG*)&v->state, let_go    ? VARIANT_LET_GO
                                                   : desktop ? VARIANT_READY
                                                             : VARIANT_FAILED);
    WakeByAddressAll((void*)&v->state);
    bool stall_cleared = false;
    if (InterlockedExchange(&v->stall_counted, 0) == 1) {
        shader_urgent_pso_end();
        stall_cleared = true;
    }
    // Queues holding dispatches back for it take them on (after the state, which they look at).
    if (InterlockedExchange(&v->held, 0)) {
        shader_hold_end();
        console_queues_wake();
        stall_cleared = true;
    }
    if (stall_cleared)
        cold_compile_wake();
}

struct CompileWant {
    const PipelineVariant* variant;
    bool urgent;
};

// How much the variant is waited for now (CompilePriority): a queue holds work back for it, or a draw or
// dispatch asked for it (an urgent job), or one came to wait for it while it was being built ahead.
static u32 compile_priority(void* context, u64* rank) {
    const CompileWant* w = (const CompileWant*)context;
    // A queue's front goes first; others by when their holds began (held but not ranked yet for a moment:
    // ranked by its next look).
    if (w->variant->front) {
        *rank = 0;
        return COMPILE_HELD;
    }
    if (w->variant->held && w->variant->hold_rank) {
        *rank = w->variant->hold_rank;
        return COMPILE_HELD;
    }
    return w->urgent || w->variant->wanted ? COMPILE_WANTED : COMPILE_AHEAD;
}

static u64 programs_dxil_bytes(const ConsolePipelineState* pso, const PipelineVariant* v) {
    const ShaderProgram* pixel = v->outputs.quad_mask ? pso->quad_program : pso->programs[1];
    return (pso->programs[0] ? (u64)pso->programs[0]->binary.dxil_size : 0) +
           (pixel ? pixel->binary.dxil_size : 0) +
           (pso->programs[2] ? pso->programs[2]->binary.dxil_size : 0);
}

static bool is_small_urgent_graphics(const ConsolePipelineState* pso, const PipelineVariant* v) {
    return !pso->compute && programs_dxil_bytes(pso, v) <= 64u * 1024u;
}

static volatile long g_store_slow_streak = 0;
static volatile long g_store_slow_warnings = 0;

static bool store_loads_fast() {
    return g_store_slow_streak < 3;
}

// Compiling a compute program this large can commit gigabytes inside the driver's compiler.
#define LARGE_COMPUTE_DXIL_MIN          (128u * 1024u)
#define ISOLATED_COMPUTE_DXIL_MIN       (640u * 1024u)
#define ISOLATED_COMPUTE_HARD_MAX       (1024u * 1024u)
#define ISOLATED_COMPUTE_COMMIT_LIMIT   GiB(3)
#define ISOLATED_COMPUTE_SILENCE_MS     (150u * 1000u)
#define ISOLATED_COMPUTE_MAX_CONCURRENT 2u

static SRWLOCK g_isolated_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_isolated_cv = CONDITION_VARIABLE_INIT;
static u32 g_isolated_active = 0;
static volatile long g_isolated_seq = 0;

struct IsolatedResult {
    bool got;
    bool unflushed;
    WarmStatus status;
    u32 ms;
};

static void isolated_done_cb(void* context, u32, WarmStatus status, u32 ms) {
    IsolatedResult* r = (IsolatedResult*)context;
    r->got = true;
    r->status = status;
    r->ms = ms;
}

static void isolated_unflushed_cb(void* context, u32) {
    IsolatedResult* r = (IsolatedResult*)context;
    r->unflushed = true;
}

static const char* isolated_status_text(WarmStatus s) {
    switch (s) {
    case WARM_TOO_MUCH_MEMORY:
        return "exceeded 3 GiB commit cap";
    case WARM_HUNG:
        return "hung (>150 s)";
    case WARM_LOST:
        return "crashed helper";
    case WARM_FAILED:
        return "failed driver compile";
    case WARM_BAD_SIGNATURE:
        return "rejected root signature";
    case WARM_LATER:
        return "hit transient OOM or device removal";
    case WARM_NO_PROGRAM:
        return "could not read program from shader cache";
    default:
        return "ended unexpectedly";
    }
}

// Compiles one large uncached compute pipeline in a commit-capped, timeout-bounded helper process so
// runaway driver compiles cannot OOM or permanently hang the title's process on a cold cache.
static bool compile_compute_isolated(ConsolePipelineState* pso, u64 key, ID3DBlob* serialized,
                                     WarmStatus* out_status, u32* out_ms) {
    *out_status = WARM_NO_PROGRAM;
    *out_ms = 0;
    if (!pso->programs[0] || !serialized)
        return false;
    wchar_t exe_path[MAX_PATH];
    DWORD exe_len = GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
    if (!exe_len || exe_len >= MAX_PATH)
        return false;
    static_samplers_note_signature(serialized->GetBufferPointer(), serialized->GetBufferSize());
    WarmListEntry e = {};
    e.key = key;
    e.program = pso->programs[0]->key;
    e.code_size = pso->programs[0]->code_size;
    e.signature = serialized->GetBufferPointer();
    e.signature_size = (u32)serialized->GetBufferSize();

    wchar_t list_path[MAX_PATH];
    long seq = InterlockedIncrement(&g_isolated_seq);
    _snwprintf(list_path, MAX_PATH, L"%swarm.live.%lu.%ld.list", shader_cache_folder(), GetCurrentProcessId(),
               seq);
    list_path[MAX_PATH - 1] = 0;
    if (!warm_list_write(list_path, shader_cache_root(), shader_cache_generation(), g_device->GetAdapterLuid(),
                         &e, 1))
        return false;

    AcquireSRWLockExclusive(&g_isolated_lock);
    while (g_isolated_active >= ISOLATED_COMPUTE_MAX_CONCURRENT)
        SleepConditionVariableSRW(&g_isolated_cv, &g_isolated_lock, INFINITE, 0);
    g_isolated_active++;
    ReleaseSRWLockExclusive(&g_isolated_lock);

    IsolatedResult res = {};
    WarmPool pool = {};
    pool.exe = exe_path;
    pool.list = list_path;
    pool.count = 1;
    pool.processes = 1;
    pool.batch = 1;
    pool.silence_ms = ISOLATED_COMPUTE_SILENCE_MS;
    pool.commit_headroom = GiB(2);
    pool.compile_commit_limit = ISOLATED_COMPUTE_COMMIT_LIMIT;
    pool.done = isolated_done_cb;
    pool.unflushed = isolated_unflushed_cb;
    pool.context = &res;
    pool.dred = gpu_options().dred;
    bool ran = warm_pool_run(pool);

    AcquireSRWLockExclusive(&g_isolated_lock);
    g_isolated_active--;
    ReleaseSRWLockExclusive(&g_isolated_lock);
    WakeConditionVariable(&g_isolated_cv);

    DeleteFileW(list_path);
    if (res.unflushed && res.status == WARM_MADE) {
        pipeline_store_drop_if_small(key, 4096u);
        res.status = WARM_LATER;
    }
    if (!ran || !res.got)
        return false;
    *out_status = res.status;
    *out_ms = res.ms;
    return true;
}

// Whether the pipeline store holds the variant `key` names, so that making it compiles nothing. Large
// compute programs are looked up by what they are made from: one kept from other DXIL (an earlier
// translator's, or the program built flat) is compiled again, and must be admitted and isolated for it.
static bool pipeline_kept(const ConsolePipelineState* pso, ID3D12RootSignature* signature, u64 key) {
    ShaderProgram* program = pso->programs[0];
    if (!pso->compute || !program || program->binary.dxil_size < LARGE_COMPUTE_DXIL_MIN)
        return pipeline_store_has(key);
    const ShaderBinary* cs = shader_program_binary_lock(program);
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = signature;
    if (cs)
        d.CS = {cs->dxil, cs->dxil_size};
    bool kept = cs && pipeline_store_has_compute(d, key);
    shader_program_binary_unlock(program);
    return kept;
}

// Makes the desktop pipeline of an added variant with `signature`, admitted by memory
// (gpu/pipeline_admission.h). The driver's refusals for want of memory are tried again a few times, the
// variant still building meanwhile; a lost device is final.
static ID3D12PipelineState* compile_variant(ConsolePipelineState* pso, PipelineVariant* v,
                                            ID3D12RootSignature* signature, ID3DBlob* serialized,
                                            bool urgent, bool* abandoned, PipelineStoreWrite* write) {
    // A program recorded flat after this pipeline was created with its branches: the pipeline store may
    // hold the pipeline made from the flat one, under the same key.
    if (pso->compute && pso->programs[0] && warm_log_is_flat(pso->programs[0]->key)) {
        ShaderProgram* flat = shader_program_flat(pso->programs[0]);
        // Workers don't wait for programs (shader_program_then); compiles run on them only when the
        // store holds the pipeline, and so the program is built.
        u64 deadline = gpu_job_worker() ? 0 : SHADER_WAIT_NO_DEADLINE;
        if (!flat || shader_program_wait(flat, deadline) != SHADER_WAIT_READY)
            return nullptr;
        InterlockedExchangePointer((void* volatile*)&pso->programs[0], flat);
    }
    CompileWant want = {v, urgent};
    u64 key = store_key(pso, v->outputs, serialized);
    u64 reserve = pipeline_compile_reserve(pso->compute, programs_dxil_bytes(pso, v));
    bool kept = pipeline_kept(pso, signature, key);
    bool large_compute = pso->compute && pso->programs[0] &&
                         pso->programs[0]->binary.dxil_size >= LARGE_COMPUTE_DXIL_MIN;
    bool helper_made = false;
    for (u32 attempt = 0;;) {
        // A mesh blob may omit its shader. Admit mesh builds even on a hit, since the
        // driver may reject it and compile inline. Small actively-drawn graphics pipelines (e.g.
        // UI/2D shaders) likewise take little compiler memory and should not wait behind long background
        // compute compiles on low free RAM; if the driver still refuses with E_OUTOFMEMORY, retries go
        // through normal admission.
        bool small_urgent_graphics = attempt == 0 && urgent && is_small_urgent_graphics(pso, v);
        bool admitted = attempt > 0 ||
                        ((!kept || !store_loads_fast() || pso->mesh) && !small_urgent_graphics);
        // Guesses never take the progress slot or queue behind memory admission.
        // Charge even a stored guess: the driver can recompile a cached mesh shader.
        if (v->guessed && !v->wanted) {
            if (!pipeline_compile_try_background(reserve)) {
                *abandoned = true;
                return nullptr;
            }
            admitted = true;
        } else if (admitted) {
            u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
            ProfActivityGuard act("PipelineAdmission", key);
            pipeline_compile_begin(reserve, compile_priority, &want);
            if (t0)
                prof_record(PROF_PSO_ADMISSION, prof_qpc_to_us(prof_now_qpc() - t0), key, "wait",
                            "PipelineAdmission");
        }
        if (admitted && (v->held || v->front))
            variant_arm_stall(v);

        u32 isolated_made_ms = 0;
        if (attempt == 0 && pso->compute && key && serialized && !kept && pso->programs[0] &&
            pso->programs[0]->binary.dxil_size >= ISOLATED_COMPUTE_DXIL_MIN && !gpu_options().warp &&
            shader_cache_root()[0] && shader_cache_folder()[0]) {
            WarmStatus iso_status = WARM_NO_PROGRAM;
            u32 iso_ms = 0;
            bool ran = false;
            {
                u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
                ProfActivityGuard act("IsolatedComputePipelineState", key);
                ran = compile_compute_isolated(pso, key, serialized, &iso_status, &iso_ms);
                if (t0) {
                    // This includes waiting for a helper slot, process startup, and result handoff.
                    prof_record(PROF_PSO_ISOLATED_WALL, prof_qpc_to_us(prof_now_qpc() - t0), key, "pso",
                                "IsolatedComputeWall");
                    if (ran && (iso_status == WARM_MADE || iso_ms))
                        prof_record(PROF_PSO_ISOLATED_DRIVER, (u64)iso_ms * 1000, key);
                }
            }
            if (ran && iso_status == WARM_MADE) {
                pipeline_store_note(key);
                helper_made = true;
                isolated_made_ms = iso_ms;
                LOG_I("d3d12",
                      "isolated compile made compute pipeline %016llx (program %016llx, %u KiB DXIL) in %u ms",
                      (unsigned long long)key, (unsigned long long)pso->programs[0]->key,
                      (unsigned)(pso->programs[0]->binary.dxil_size >> 10), iso_ms);
            } else if (ran && (iso_status == WARM_TOO_MUCH_MEMORY || iso_status == WARM_HUNG ||
                               iso_status == WARM_LOST || iso_status == WARM_FAILED ||
                               iso_status == WARM_BAD_SIGNATURE)) {
                if (admitted)
                    pipeline_compile_end(reserve);
                u64 what[2] = {shader_cache_generation(), gpu_driver_fingerprint()};
                u64 fingerprint = book_hash(what, sizeof(what));
                // Past the cap with its branches: built flat, as the warm-up does (flat_entry).
                const ShaderProgram* branchy = pso->programs[0];
                if (iso_status == WARM_TOO_MUCH_MEMORY && shader_program_flat(branchy) &&
                    warm_log_mark(shader_cache_folder(), fingerprint, branchy->key, WARM_OUTCOME_FLAT)) {
                    LOG_I("d3d12", "compute program %016llx (%u KiB DXIL) %s; built flat for this driver",
                          (unsigned long long)branchy->key, (unsigned)(branchy->binary.dxil_size >> 10),
                          isolated_status_text(iso_status));
                    return compile_variant(pso, v, signature, serialized, urgent, abandoned, write);
                }
                // A refusal (an error from the driver) is left for the next run to try again: only what
                // crashes, hangs or runs away with memory is never tried again.
                bool bad = iso_status != WARM_FAILED && iso_status != WARM_BAD_SIGNATURE;
                LOG_W("d3d12",
                      "isolated compile of compute pipeline %016llx (program %016llx, %u KiB DXIL) %s after "
                      "%u ms; %s",
                      (unsigned long long)key, (unsigned long long)pso->programs[0]->key,
                      (unsigned)(pso->programs[0]->binary.dxil_size >> 10), isolated_status_text(iso_status),
                      iso_ms, bad ? "marking bad for this driver" : "skipped for this run");
                {
                    const ShaderBinary* db = shader_program_binary_lock(pso->programs[0]);
                    if (db && db->dxil)
                        dump_failed_pso_blob(key, "cs", pso->programs[0]->key, db->dxil, db->dxil_size);
                    shader_program_binary_unlock(pso->programs[0]); // held even when db is nullptr
                }
                if (bad)
                    warm_log_mark(shader_cache_folder(), fingerprint, key, WARM_OUTCOME_BAD);
                return nullptr;
            } else if (ran && iso_status == WARM_LATER) {
                if (admitted)
                    pipeline_compile_end(reserve);
                LOG_W("d3d12",
                      "isolated compile of compute pipeline %016llx (program %016llx, %u KiB DXIL) %s; "
                      "skipping for now",
                      (unsigned long long)key, (unsigned long long)pso->programs[0]->key,
                      (unsigned)(pso->programs[0]->binary.dxil_size >> 10), isolated_status_text(iso_status));
                return nullptr;
            } else if (pso->programs[0]->binary.dxil_size >= ISOLATED_COMPUTE_HARD_MAX) {
                if (admitted)
                    pipeline_compile_end(reserve);
                LOG_W("d3d12",
                      "refusing in-process compile of %u KiB compute pipeline %016llx (program %016llx): "
                      "isolated helper %s",
                      (unsigned)(pso->programs[0]->binary.dxil_size >> 10), (unsigned long long)key,
                      (unsigned long long)pso->programs[0]->key,
                      ran ? isolated_status_text(iso_status) : "could not start");
                return nullptr;
            }
        }

        const char* scope_name = pso->compute ? "CreateComputePipelineState"
                                 : pso->mesh  ? "CreateMeshPipelineState"
                                              : "CreateGraphicsPipelineState";
        HRESULT hr = S_OK;
        ID3D12PipelineState* desktop = nullptr;
        // Timed for the pipeline book: the longest of these decide what is made before titles start.
        LARGE_INTEGER start, end, frequency;
        QueryPerformanceCounter(&start);
        PipelineOrigin origin = PIPELINE_COMPILED;
        {
            ProfActivityGuard act(scope_name, key);
            if (pso->compute)
                desktop = create_compute(pso, signature, key, &hr, &origin,
                                         (large_compute && kept) || helper_made, write);
            else
                desktop = make_graphics(pso, v->outputs, signature, key, &hr, &origin, write);
        }
        if (hr == PIPELINE_E_CACHE_MISS) {
            if (admitted)
                pipeline_compile_end(reserve);
            // The digest was only a hint: the file may have changed, failed its checksum, or been
            // refused by the driver. Take the cold path once, with admission and isolation.
            if (helper_made) {
                LOG_W("d3d12", "no usable blob after isolated compute compile %016llx; skipping",
                      (unsigned long long)key);
                return nullptr;
            }
            kept = false;
            attempt = 0;
            continue;
        }
        QueryPerformanceCounter(&end);
        QueryPerformanceFrequency(&frequency);
        u64 dur_us = frequency.QuadPart
                         ? ((u64)(end.QuadPart - start.QuadPart) * 1000000ull / (u64)frequency.QuadPart)
                         : 0;
        u32 driver_ms = (u32)(dur_us / 1000);
        ProfStat pstat = pso->compute ? (origin == PIPELINE_FROM_STORE ? PROF_PSO_COMPUTE_STORE : PROF_PSO_COMPUTE_COLD)
                         : pso->mesh  ? (origin == PIPELINE_FROM_STORE ? PROF_PSO_MESH_STORE : PROF_PSO_MESH_COLD)
                                      : (origin == PIPELINE_FROM_STORE ? PROF_PSO_GRAPHICS_STORE : PROF_PSO_GRAPHICS_COLD);
        prof_record(pstat, dur_us, key, "pso", scope_name);
        if (desktop)
            count_pipeline(pso->compute, origin, driver_ms);
        if (desktop && origin == PIPELINE_FROM_STORE) {
            if (driver_ms >= PIPELINE_SLOW_MS) {
                long streak = InterlockedIncrement(&g_store_slow_streak);
                if (streak > 64)
                    InterlockedExchange(&g_store_slow_streak, 64);
                if (InterlockedIncrement(&g_store_slow_warnings) <= 8)
                    LOG_W("d3d12",
                          "pipeline store: kept %s pipeline %016llx (programs %016llx %016llx) took %u ms "
                          "(possible driver cache miss/recompile)",
                          pso->compute ? "compute" : pso->mesh ? "mesh" : "graphics",
                          (unsigned long long)key,
                          pso->programs[0] ? (unsigned long long)pso->programs[0]->key : 0ull,
                          pso->programs[1] ? (unsigned long long)pso->programs[1]->key : 0ull, driver_ms);
            } else if (driver_ms < 250) {
                InterlockedExchange(&g_store_slow_streak, 0);
            }
        } else if (desktop && admitted && driver_ms >= 5000) {
            LOG_I("d3d12", "slow cold %s pipeline compile: %u ms (key %016llx, programs %016llx %016llx)",
                  pso->compute ? "compute" : pso->mesh ? "mesh" : "graphics", driver_ms,
                  (unsigned long long)key,
                  pso->programs[0] ? (unsigned long long)pso->programs[0]->key : 0ull,
                  pso->programs[1] ? (unsigned long long)pso->programs[1]->key : 0ull);
        }
        // Record costly accepted blobs too, but not I/O or time spent joining another builder.
        if (origin == PIPELINE_FROM_STORE) {
            driver_ms = isolated_made_ms;
            if (write->cached_ms >= PIPELINE_SLOW_MS && write->cached_ms > driver_ms)
                driver_ms = write->cached_ms;
        }
        if (desktop && serialized && pso->compute)
            note_compute_pipeline(pso, serialized, driver_ms);
        else if (desktop && serialized && !v->guessed)
            note_graphics_pipeline(pso, v->outputs, serialized, driver_ms);
        if (admitted)
            pipeline_compile_end(reserve);
        if (desktop || hr != E_OUTOFMEMORY || FAILED(g_device->GetDeviceRemovedReason()))
            return desktop;
        if (v->guessed && !v->wanted) {
            *abandoned = true;
            LOG_W_ONCE("d3d12", "driver ran out of memory guessing a graphics pipeline; retry on demand");
            return nullptr;
        }
        bool final = attempt == PIPELINE_COMPILE_OOM_RETRIES;
        pipeline_compile_out_of_memory(final);
        const char* kind = pso->compute ? "compute" : pso->mesh ? "mesh" : "graphics";
        unsigned long long a = pso->programs[0] ? pso->programs[0]->key : 0;
        unsigned long long b = pso->programs[1] ? pso->programs[1]->key : 0;
        if (final)
            LOG_W("d3d12",
                  "the driver ran out of memory making the %s pipeline of %016llx %016llx %u times; failed",
                  kind, a, b, attempt + 1);
        else if (InterlockedExchange(&pso->oom_reported, 1) == 0)
            LOG_W("d3d12",
                  "the driver ran out of memory making the %s pipeline of %016llx %016llx; tried again once "
                  "memory frees up (at most %d times)",
                  kind, a, b, PIPELINE_COMPILE_OOM_RETRIES);
        if (final)
            return nullptr;
        pipeline_compile_wait_after_oom();
        attempt++;
    }
}

static void remember_variant(const ConsolePipelineState* pso, const PipelineOutputs& key,
                             bool stalled = false);
static void compute_ahead_done(const ConsolePipelineState* pso);

// --- cold driver pipeline compiles -------------------------------------------------------------------
//
// Cold desktop pipeline compiles (not in the pipeline store) can take seconds in the driver and block in
// pipeline_compile_begin waiting for memory. Running them directly on shader_programs workers ties up every
// worker when memory is tight, starving fast shader translations and cached pipeline loads in g_requested
// (including dispatches waiting in shader_program_wait). They run on a dedicated pool instead, keeping two
// threads reserved for urgent compiles so background builds never starve draws or dispatches either.
//
// Ahead builds are ranked by when the pipeline book first recorded their recipe: the graphics pipelines
// the title drew with first are built first. Exact draw records precede nearby recipes, then
// the rest of the book, all subject to the same speculative cap. FIFO within each lane. Compute
// ahead builds stay FIFO and alternate with the ranked ones, so neither kind waits for the other to drain.
#define RECORDING_BANDS 8
#define AHEAD_BANDS (2 + RECORDING_BANDS)

// A pipeline created next to one a draw waited for (guess_next). Made only while a draw waits; older guesses
// make room for later ones, unmade.
#define GUESSES_KEPT 32

struct ColdGuess {
    ConsolePipelineState* pso; // referenced
    u8 rect_list;              // the waiting draw's topology, not known at creation
};

struct ColdCompileJob {
    ColdCompileJob* next;
    ConsolePipelineState* pso; // referenced for the job
    PipelineVariant* variant;
    ID3D12RootSignature* signature;
    ID3DBlob* serialized;
    u32 recipe; // one-based recording order, zero for compute and unknown recipes
    bool urgent;
    bool remember;
    bool count_ahead;
};

static struct {
    SRWLOCK lock;
    CONDITION_VARIABLE ready;
    ColdCompileJob* held_head;
    ColdCompileJob* held_tail;
    ColdCompileJob* urgent_head;
    ColdCompileJob* urgent_tail;
    ColdCompileJob* pass_head; // recorded successors of a draw that blocked
    ColdCompileJob* pass_tail;
    ColdCompileJob* ahead_head; // the FIFO lane
    ColdCompileJob* ahead_tail;
    ColdCompileJob* ahead_band_head[AHEAD_BANDS]; // the ranked graphics lanes, in band order
    ColdCompileJob* ahead_band_tail[AHEAD_BANDS];
    bool ahead_ranked_next; // ranked turn: ranked and FIFO lanes alternate when both are pending
    u32 ahead_active;
    u32 max_ahead;
    u32 replay_next, replay_count;
    u64 replay_after;
    bool replay_active;
    ColdGuess guesses[GUESSES_KEPT]; // the latest last
    u32 guess_count;
    volatile long draws_waiting;
    bool started;
} g_cold = {SRWLOCK_INIT, CONDITION_VARIABLE_INIT};

static void cold_push(ColdCompileJob** head, ColdCompileJob** tail, ColdCompileJob* job) {
    job->next = nullptr;
    if (*tail)
        (*tail)->next = job;
    else
        *head = job;
    *tail = job;
}

static ColdCompileJob* cold_pop(ColdCompileJob** head, ColdCompileJob** tail) {
    ColdCompileJob* job = *head;
    if (!job)
        return nullptr;
    *head = job->next;
    if (!*head)
        *tail = nullptr;
    job->next = nullptr;
    return job;
}

static ColdCompileJob* cold_unlink_variant(ColdCompileJob** head, ColdCompileJob** tail,
                                           const PipelineVariant* v) {
    ColdCompileJob* prev = nullptr;
    for (ColdCompileJob* cur = *head; cur; prev = cur, cur = cur->next) {
        if (cur->variant != v)
            continue;
        if (prev)
            prev->next = cur->next;
        else
            *head = cur->next;
        if (*tail == cur)
            *tail = prev;
        cur->next = nullptr;
        return cur;
    }
    return nullptr;
}

// A blocked draw suspends ordinary speculation, which otherwise serializes a whole pass behind
// its first miss. Pull one worker-width of recorded successors already in the graphics queues.
// No new variants, references or admission privileges. The book is append-only while running.
static void cold_follow_draw(u32 recipe) {
    if (!recipe || g_cold.pass_head)
        return;
    ColdCompileJob* next[SHADER_MAX_WORKERS] = {};
    for (u32 band = 0; band < AHEAD_BANDS; band++) {
        ColdCompileJob* prev = nullptr;
        ColdCompileJob* cur = g_cold.ahead_band_head[band];
        while (cur) {
            ColdCompileJob* after = cur->next;
            u32 distance = cur->recipe - recipe;
            if (distance && distance <= g_cold.max_ahead && !next[distance - 1]) {
                next[distance - 1] = cur;
                if (prev)
                    prev->next = after;
                else
                    g_cold.ahead_band_head[band] = after;
                if (!after)
                    g_cold.ahead_band_tail[band] = prev;
            } else {
                prev = cur;
            }
            cur = after;
        }
    }
    for (u32 i = 0; i < g_cold.max_ahead; i++)
        if (next[i])
            cold_push(&g_cold.pass_head, &g_cold.pass_tail, next[i]);
}

// Whether an ahead build is queued (the caller holds the lock).
static bool cold_ahead_pending() {
    if (g_cold.pass_head || g_cold.ahead_head)
        return true;
    for (u32 i = 0; i < AHEAD_BANDS; i++)
        if (g_cold.ahead_band_head[i])
            return true;
    return false;
}

static bool cold_ahead_ready() {
    return g_cold.ahead_active < g_cold.max_ahead &&
           (g_cold.pass_head || (cold_ahead_pending() && !shader_translation_stall_active()));
}

// After the bounded pass, alternate ranked graphics with FIFO compute as before.
static ColdCompileJob* cold_ahead_pop() {
    if (g_cold.pass_head)
        return cold_pop(&g_cold.pass_head, &g_cold.pass_tail);
    u32 band = 0;
    while (band < AHEAD_BANDS && !g_cold.ahead_band_head[band])
        band++;
    bool ranked = band < AHEAD_BANDS;
    if (ranked && g_cold.ahead_head)
        ranked = g_cold.ahead_ranked_next; // both lanes pending: alternate
    if (ranked) {
        g_cold.ahead_ranked_next = false;
        return cold_pop(&g_cold.ahead_band_head[band], &g_cold.ahead_band_tail[band]);
    }
    if (g_cold.ahead_head) {
        g_cold.ahead_ranked_next = true;
        return cold_pop(&g_cold.ahead_head, &g_cold.ahead_tail);
    }
    return nullptr;
}

// Unlinks a variant's ahead build from wherever it is queued (the caller holds the lock).
static ColdCompileJob* cold_unlink_ahead(const PipelineVariant* v) {
    ColdCompileJob* cur = cold_unlink_variant(&g_cold.pass_head, &g_cold.pass_tail, v);
    if (!cur)
        cur = cold_unlink_variant(&g_cold.ahead_head, &g_cold.ahead_tail, v);
    for (u32 i = 0; i < AHEAD_BANDS && !cur; i++)
        cur = cold_unlink_variant(&g_cold.ahead_band_head[i], &g_cold.ahead_band_tail[i], v);
    return cur;
}

// Publish and wake waiters before GetCachedBlob and atomic file replacement.
// The store takes its own reference if the bounded writer has room.
static void compile_and_publish(ConsolePipelineState* pso, PipelineVariant* v, ID3D12RootSignature* signature,
                                ID3DBlob* serialized, bool urgent) {
    PipelineStoreWrite write;
    bool abandoned = false;
    ID3D12PipelineState* desktop = compile_variant(pso, v, signature, serialized, urgent, &abandoned, &write);
    finish_variant(v, desktop, signature, abandoned);
}

static void run_cold_job_claimed(ColdCompileJob* job) {
    compile_and_publish(job->pso, job->variant, job->signature, job->serialized, job->urgent);
    if (job->remember && job->variant->state == VARIANT_READY)
        remember_variant(job->pso, job->variant->outputs);
    if (job->count_ahead)
        compute_ahead_done(job->pso);
    console_release(job->pso);
    free(job);
}

// Runs the job unless another one for its variant took it on already (see console_pipeline_front).
static void run_cold_job(void* context) {
    ColdCompileJob* job = (ColdCompileJob*)context;
    if (!InterlockedExchange(&job->variant->build_claimed, 1)) {
        run_cold_job_claimed(job);
        return;
    }
    if (job->count_ahead)
        compute_ahead_done(job->pso);
    console_release(job->pso);
    free(job);
}

static void thread_opt_out_eco_qos() {
    THREAD_POWER_THROTTLING_STATE throttle = {THREAD_POWER_THROTTLING_CURRENT_VERSION,
                                              THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &throttle, sizeof(throttle));
}

static void CALLBACK cold_front_cb(PTP_CALLBACK_INSTANCE, void* context) {
    thread_opt_out_eco_qos();
    run_cold_job_claimed((ColdCompileJob*)context);
}

static void cold_compile_wake() {
    if (g_cold.started)
        WakeAllConditionVariable(&g_cold.ready);
}

// Do not let neighbors occupy the workers reserved for the draw or queue
// that is actually waiting. The memory gate separately rejects excess work.
static bool cold_guess_ready() {
    return g_cold.guess_count && g_cold.draws_waiting && g_cold.ahead_active < g_cold.max_ahead &&
           !g_cold.held_head && !g_cold.urgent_head && !g_cold.pass_head;
}

static void build_guess(const ColdGuess& guess);

static DWORD WINAPI cold_worker_main(void*) {
    thread_opt_out_eco_qos();
    for (;;) {
        ColdCompileJob* job = nullptr;
        ColdGuess guess = {};
        u32 recipe = 0;
        bool is_ahead = false;
        AcquireSRWLockExclusive(&g_cold.lock);
        for (;;) {
            if (cold_guess_ready()) {
                guess = g_cold.guesses[--g_cold.guess_count];
                g_cold.ahead_active++;
                is_ahead = true;
                break;
            }
            if (g_cold.held_head) {
                job = cold_pop(&g_cold.held_head, &g_cold.held_tail);
                is_ahead = false;
                break;
            }
            if (g_cold.urgent_head) {
                job = cold_pop(&g_cold.urgent_head, &g_cold.urgent_tail);
                is_ahead = false;
                break;
            }
            // A burst of title-created jobs used to starve replay until the
            // first draw. Share one existing background slot, never a demand
            // slot, and don't fan speculative creates out behind a cache flush.
            bool replay = !g_cold.replay_active && g_cold.replay_next < g_cold.replay_count;
            if (replay && g_cold.ahead_active < g_cold.max_ahead && !g_cold.pass_head &&
                (g_cold.max_ahead > 1 || !cold_ahead_pending()) && !shader_translation_stall_active() &&
                GetTickCount64() >= g_cold.replay_after) {
                recipe = g_cold.replay_next + 1;
                g_cold.replay_active = true;
                g_cold.ahead_active++;
                is_ahead = true;
                break;
            }
            if (cold_ahead_ready()) {
                job = cold_ahead_pop();
                g_cold.ahead_active++;
                is_ahead = true;
                break;
            }
            bool pending = replay || cold_ahead_pending();
            DWORD wait_ms = (pending && g_cold.ahead_active < g_cold.max_ahead) ? 250 : INFINITE;
            SleepConditionVariableSRW(&g_cold.ready, &g_cold.lock, wait_ms, 0);
        }
        bool more = g_cold.held_head || g_cold.urgent_head || cold_ahead_ready() || cold_guess_ready();
        ReleaseSRWLockExclusive(&g_cold.lock);
        if (more)
            WakeConditionVariable(&g_cold.ready);

        ReplayResult result = ReplayResult::Unavailable;
        if (job)
            run_cold_job(job);
        else if (recipe)
            result = pipeline_replay_next(recipe - 1);
        else
            build_guess(guess);

        if (is_ahead) {
            AcquireSRWLockExclusive(&g_cold.lock);
            g_cold.ahead_active--;
            if (recipe) {
                // The deferred item moved to the tail. Yield until the next memory recheck.
                if (result == ReplayResult::Deferred)
                    g_cold.replay_after = GetTickCount64() + 250;
                else
                    g_cold.replay_next++;
                g_cold.replay_active = false;
            }
            bool wake = cold_ahead_ready() || cold_guess_ready();
            ReleaseSRWLockExclusive(&g_cold.lock);
            if (wake)
                WakeConditionVariable(&g_cold.ready);
        }
    }
}

static void cold_compile_init() {
    if (g_cold.started)
        return;
    // Limit only the speculative lane; memory admission still applies independently.
    ShaderSchedule schedule = shader_programs_schedule();
    u32 threads = schedule.workers < 4 ? 4 : schedule.workers;
    g_cold.max_ahead = schedule.background;
    g_cold.replay_count = pipeline_replay_remaining();
    u32 made = 0;
    for (u32 i = 0; i < threads; i++) {
        DWORD tid = 0;
        HANDLE t = CreateThread(nullptr, 1 << 20, cold_worker_main, nullptr, CREATE_SUSPENDED, &tid);
        if (!t)
            continue;
        SetThreadPriority(t, THREAD_PRIORITY_BELOW_NORMAL);
        SetThreadDescription(t, L"sludgemu pipeline compiler");
        prof_set_thread_name(tid, "sludgemu pipeline compiler");
        ResumeThread(t);
        CloseHandle(t);
        made++;
    }
    if (made) {
        g_cold.started = true;
        LOG_I("d3d12", "cold pipeline compilers: %u threads (at most %u for background builds)", made,
              g_cold.max_ahead);
    }
}

// Moves a queued cold compile to the held lane (if a queue holds dispatches back for it) or urgent lane
// (if a draw waits for it) so blocking compute pipelines never sit behind non-blocking draws. Small graphics
// pipelines go to the shader workers instead, as when a draw is the first to ask for them (build_variant):
// behind the urgent lane's large compiles, which wait for memory, they took minutes to start.
static void cold_compile_promote(const ConsolePipelineState* pso, const PipelineVariant* v) {
    if (!g_cold.started || !v)
        return;
    bool promoted = false;
    bool is_held = v->held != 0 || v->front != 0;
    AcquireSRWLockExclusive(&g_cold.lock);
    if (is_held) {
        ColdCompileJob* cur = cold_unlink_variant(&g_cold.urgent_head, &g_cold.urgent_tail, v);
        if (!cur)
            cur = cold_unlink_ahead(v);
        if (cur) {
            cur->urgent = true;
            cold_push(&g_cold.held_head, &g_cold.held_tail, cur);
            promoted = true;
        }
    } else {
        ColdCompileJob* cur = cold_unlink_ahead(v);
        if (cur) {
            cold_follow_draw(cur->recipe);
            promoted = g_cold.pass_head != nullptr;
            cur->urgent = true;
            if (!is_small_urgent_graphics(pso, v) || !gpu_job_queue(run_cold_job, cur)) {
                cold_push(&g_cold.urgent_head, &g_cold.urgent_tail, cur);
                promoted = true;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_cold.lock);
    if (promoted)
        WakeConditionVariable(&g_cold.ready);
}

static bool near_recorded_draw(const PipelineBook* book, u32 index);

// Rank graphics only. Unknown recipes go last; the separate FIFO is for compute alone.
// Don't nest the book and driver queue locks or keep a recipe pointer past the shared hold.
static u32 cold_ahead_band(u64 identity, u64 key, bool drawn_before, u32* recipe) {
    const PipelineBook* book = pipeline_book_hold();
    const BookRecipe* r = book_find_recipe(book, identity, key);
    u32 band = AHEAD_BANDS - 1;
    if (r) {
        u32 index = (u32)(r - book->recipes.data);
        *recipe = index + 1;
        if (!drawn_before)
            band = near_recorded_draw(book, index) ? 1 : 2 + index * RECORDING_BANDS / book->recipes.count;
    }
    pipeline_book_release();
    return drawn_before ? 0 : band;
}

// The inline samplers of the pipeline's programs, each stage's for that stage, with `pixel` as the pixel
// program. Returns how many programs have any.
static u32 program_samplers(const ConsolePipelineState* pso, const ShaderProgram* pixel,
                            SamplerSet sets[PIPELINE_PROGRAMS]) {
    const D3D12_SHADER_VISIBILITY stages[PIPELINE_PROGRAMS] = {pso->compute ? D3D12_SHADER_VISIBILITY_ALL
                                                               : pso->mesh  ? D3D12_SHADER_VISIBILITY_MESH
                                                                            : D3D12_SHADER_VISIBILITY_VERTEX,
                                                               D3D12_SHADER_VISIBILITY_PIXEL,
                                                               D3D12_SHADER_VISIBILITY_GEOMETRY};
    u32 count = 0;
    for (u32 i = 0; i < PIPELINE_PROGRAMS; i++) {
        const ShaderProgram* p = i == 1 ? pixel : pso->programs[i];
        if (p && p->binary.sampler_count)
            sets[count++] = {p->binary.samplers, p->binary.sampler_count, stages[i]};
    }
    return count;
}

// Builds an added variant. Runs on worker threads; the programs are ready. `urgent`: a draw or dispatch
// asked for it (it isn't being built ahead). Even a stored blob can trigger seconds of driver work.
// Keep speculative loads on the bounded driver pool so they can't occupy all translation workers
// before the first slow load completes. Demand can still promote the queued variant.
static void build_variant(ConsolePipelineState* pso, PipelineVariant* v, bool urgent, bool remember,
                          bool count_ahead, bool allow_defer, bool drawn_before = false) {
    // The programs' inline samplers go to the root signature, each stage's for that stage (a quad sample
    // mask variant's pixel program is the one translated for it).
    SamplerSet sets[PIPELINE_PROGRAMS];
    u32 set_count = program_samplers(pso, v->outputs.quad_mask ? pso->quad_program : pso->programs[1], sets);
    ID3DBlob* serialized = nullptr;
    ID3D12RootSignature* signature =
        console_root_signature_desktop(pso->root_signature, sets, set_count, &serialized,
                                       pso->compute ? pso->programs[0]->binary.bindings : nullptr);
    if (signature && serialized && pso->compute && pso->identity)
        note_compute_pipeline(pso, serialized, 0);
    if (!signature) {
        if (v->outputs.quad_mask) // the base signature failing is reported where pipelines are created
            LOG_W("d3d12", "pipeline %p: no root signature for its quad sample mask variant", (const void*)pso);
        finish_variant(v, nullptr, nullptr);
        if (count_ahead)
            compute_ahead_done(pso);
        return;
    }
    u64 key = store_key(pso, v->outputs, serialized);
    if (key && warm_log_is_bad(key)) {
        LOG_W("d3d12",
              "skipping %s pipeline %016llx (programs %016llx %016llx): failed/hung driver compiler during warm-up",
              pso->compute ? "compute" : pso->mesh ? "mesh" : "graphics", (unsigned long long)key,
              pso->programs[0] ? (unsigned long long)pso->programs[0]->key : 0ull,
              pso->programs[1] ? (unsigned long long)pso->programs[1]->key : 0ull);
        finish_variant(v, nullptr, nullptr);
        if (count_ahead)
            compute_ahead_done(pso);
        return;
    }
    // Live objects need neither compiler admission nor a turn in the cold queue. Leave
    // flat-program substitution to compile_variant before comparing its actual DXIL.
    if (key && pipeline_store_live_candidate(key)) {
        ID3D12PipelineState* live = nullptr;
        if (!pso->compute) {
            HRESULT hr;
            live = make_graphics(pso, v->outputs, signature, key, &hr, nullptr, nullptr, true);
        } else if (!warm_log_is_flat(pso->programs[0]->key)) {
            ShaderProgram* program = pso->programs[0];
            if (const ShaderBinary* cs = shader_program_binary_lock(program)) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
                desc.pRootSignature = signature;
                desc.CS = {cs->dxil, cs->dxil_size};
                live = pipeline_store_live_compute(desc);
            }
            shader_program_binary_unlock(program);
        }
        if (live) {
            count_pipeline(pso->compute, PIPELINE_FROM_STORE, 0);
            if (!pso->compute && !v->guessed)
                note_graphics_pipeline(pso, v->outputs, serialized, 0);
            finish_variant(v, live, signature);
            if (remember && v->state == VARIANT_READY)
                remember_variant(pso, v->outputs);
            if (count_ahead)
                compute_ahead_done(pso);
            return;
        }
    }
    urgent = urgent || v->wanted; // a draw may have asked for it since it was queued to be built ahead
    bool fast = urgent && (is_small_urgent_graphics(pso, v) ||
                           (key && !pso->mesh && store_loads_fast() && pipeline_kept(pso, signature, key)));
    if (allow_defer && !fast && g_cold.started) {
        ColdCompileJob* cjob = (ColdCompileJob*)malloc(sizeof(ColdCompileJob));
        if (cjob && console_try_add_ref(pso)) {
            cjob->next = nullptr;
            cjob->pso = pso;
            cjob->variant = v;
            cjob->signature = signature;
            cjob->serialized = serialized;
            cjob->urgent = urgent || v->held || v->front;
            cjob->remember = remember;
            cjob->count_ahead = count_ahead;
            // Release the claim while queued so console_pipeline_front can claim and run it on a thread
            // pool thread if a queue stalls on it; check v->front right after in case it raced us.
            InterlockedExchange(&v->build_claimed, 0);
            if (v->front && !InterlockedExchange(&v->build_claimed, 1)) {
                cjob->urgent = true;
                if (!TrySubmitThreadpoolCallback(cold_front_cb, cjob, nullptr))
                    run_cold_job_claimed(cjob);
                return;
            }
            cjob->recipe = 0;
            u32 band = drawn_before ? 0 : AHEAD_BANDS - 1;
            if (!pso->compute && key && !cjob->urgent && !v->wanted)
                band = cold_ahead_band(pso->identity, key, drawn_before, &cjob->recipe);
            AcquireSRWLockExclusive(&g_cold.lock);
            if (v->held || v->front) {
                cjob->urgent = true;
                cold_push(&g_cold.held_head, &g_cold.held_tail, cjob);
            } else if (cjob->urgent || v->wanted) {
                cjob->urgent = true;
                cold_push(&g_cold.urgent_head, &g_cold.urgent_tail, cjob);
            } else if (!pso->compute) {
                cold_push(&g_cold.ahead_band_head[band], &g_cold.ahead_band_tail[band], cjob);
            } else {
                cold_push(&g_cold.ahead_head, &g_cold.ahead_tail, cjob);
            }
            ReleaseSRWLockExclusive(&g_cold.lock);
            WakeConditionVariable(&g_cold.ready);
            return;
        }
        free(cjob);
    }
    compile_and_publish(pso, v, signature, serialized, urgent);
    if (remember && v->state == VARIANT_READY)
        remember_variant(pso, v->outputs);
    if (count_ahead)
        compute_ahead_done(pso);
}

struct VariantJob {
    ConsolePipelineState* pso; // referenced for the job
    PipelineVariant* variant;
};

// A variant may have two jobs (see console_pipeline_front): the first to run builds it.
static void variant_job(void* context) {
    VariantJob* job = (VariantJob*)context;
    if (!InterlockedExchange(&job->variant->build_claimed, 1))
        build_variant(job->pso, job->variant, true, true, false, true);
    console_release(job->pso);
    free(job);
}

// --- the fronts of queues ----------------------------------------------------------------------------
//
// A deferred dispatch at the front of a queue's held-back work keeps all of it back, and the title stands
// still behind it (its watchdog ends the run after tens of seconds). Its variant's job may wait in the
// urgent lane behind the longest compiles, with every worker busy compiling or waiting for memory to start
// a compile, for longer than that. So the variant at a queue's front gets a compile of its own on a thread
// pool thread, unless a job took it on already, and goes before every other compile (rank 0 in
// gpu/pipeline_admission.h). So does a draw still waiting after its ordinary priority budget runs out.

static void CALLBACK front_build(PTP_CALLBACK_INSTANCE, void* context) {
    VariantJob* job = (VariantJob*)context;
    if (!InterlockedExchange(&job->variant->build_claimed, 1))
        build_variant(job->pso, job->variant, true, true, false, false);
    console_release(job->pso);
    free(job);
}

void console_pipeline_front(ConsolePipelineState* pso, PipelineVariant* v) {
    if (v->state != VARIANT_BUILDING || v->front || InterlockedExchange(&v->front, 1))
        return;
    variant_arm_stall(v);
    if (v->build_claimed)
        return; // a worker builds it: its compile goes first from its next look at admission
    VariantJob* job = (VariantJob*)malloc(sizeof(VariantJob));
    if (!job || !console_try_add_ref(pso)) {
        free(job);
        return; // its job builds it
    }
    job->pso = pso;
    job->variant = v;
    if (!TrySubmitThreadpoolCallback(front_build, job, nullptr)) {
        LOG_W_ONCE("d3d12", "cannot hand a pipeline a queue waits for to a thread of its own (%lu); it waits for "
                            "a worker", GetLastError());
        console_release(pso);
        free(job);
    }
}

// Promote once after the ordinary wait budget. A racing completion is safe: console_pipeline_front
// rechecks the state and the build claim, and WaitOnAddress checks the observed state before sleeping.
static void wait_variant(ConsolePipelineState* pso, PipelineVariant* v, u64 deadline_us) {
    for (;;) {
        u32 state = v->state;
        if (state != VARIANT_BUILDING)
            return;
        u32 ms = shader_wait_ms_left(deadline_us);
        if (!ms) {
            console_pipeline_front(pso, v);
            deadline_us = SHADER_WAIT_NO_DEADLINE;
            continue;
        }
        WaitOnAddress(&v->state, &state, sizeof(state), ms);
    }
}

// A new variant a draw needs, built on a worker ahead of other work.
static void queue_variant(ConsolePipelineState* pso, PipelineVariant* v) {
    VariantJob* job = (VariantJob*)malloc(sizeof(VariantJob));
    if (!job || !console_try_add_ref(pso)) {
        free(job);
        finish_variant(v, nullptr, nullptr);
        return;
    }
    job->pso = pso;
    job->variant = v;
    if (!gpu_job_queue(variant_job, job)) {
        console_release(pso);
        free(job);
        finish_variant(v, nullptr, nullptr);
    }
}

static PipelineVariant* request_variant(ConsolePipelineState* pso, const PipelineOutputs& key) {
    bool added;
    PipelineVariant* v = add_variant(pso, key, 0, &added);
    if (added)
        queue_variant(pso, v);
    return v;
}

// A draw uses a variant made as a guess: made again if it was let go, from the pipeline store.
static void take_guess(ConsolePipelineState* pso, PipelineVariant* v) {
    v->guessed = false;
    if (InterlockedCompareExchange((volatile LONG*)&v->state, VARIANT_BUILDING, VARIANT_LET_GO) !=
        VARIANT_LET_GO)
        return;
    InterlockedExchange(&v->build_claimed, 0);
    queue_variant(pso, v);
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

// Start accounting only when the recording thread actually has to wait.
static void begin_wait(ShaderWait* wait, bool* begun, bool dispatch) {
    if (!*begun)
        shader_wait_begin(wait, dispatch);
    *begun = true;
}

// Both stages are requested before waiting for either. The variant cannot be made before they finish.
static ShaderWaitResult wait_program(const ConsolePipelineState* pso, ShaderProgram* p, ShaderWait* wait,
                                     bool* begun) {
    if (!p || p->state == PROGRAM_READY)
        return SHADER_WAIT_READY;
    if (p->state == PROGRAM_FAILED)
        return SHADER_WAIT_FAILED;
    begin_wait(wait, begun, pso->compute);
    ProfActivityGuard act("wait_program", p->key);
    u64 wt0 = prof_now_qpc();
    ShaderWaitResult r = shader_program_wait(p, SHADER_WAIT_NO_DEADLINE);
    prof_record(PROF_WAIT_PROGRAM, prof_qpc_to_us(prof_now_qpc() - wt0), p->key, "wait", "wait_program");
    return r;
}

static ShaderWaitResult wait_programs(ConsolePipelineState* pso, ShaderWait* wait, bool* begun) {
    for (u32 i = 0; i < PIPELINE_PROGRAMS; i++)
        if (pso->programs[i])
            shader_program_hurry(pso->programs[i]);
    for (u32 i = 0; i < PIPELINE_PROGRAMS; i++) {
        ShaderWaitResult r = wait_program(pso, pso->programs[i], wait, begun);
        if (r != SHADER_WAIT_READY)
            return r;
    }
    return SHADER_WAIT_READY;
}

// The pixel program of quad sample mask variants (ShaderInfo::ps_quad_mask): the pixel program's code
// translated for them. A speculative input miss must not preclude a later draw's request.
static ShaderProgram* quad_program(ConsolePipelineState* pso, bool speculative = false) {
    if (pso->quad_asked)
        return pso->quad_program;
    AcquireSRWLockExclusive(&pso->lock);
    if (!pso->quad_asked) {
        ShaderProgram* ps = pso->programs[1];
        if (ps)
            pso->quad_program = shader_program_with_quad_mask(ps);
        if (pso->quad_program || !speculative) {
            MemoryBarrier();
            pso->quad_asked = 1;
        }
    }
    ShaderProgram* result = pso->quad_program;
    ReleaseSRWLockExclusive(&pso->lock);
    return result;
}

bool console_pipeline_quad_mask_usable(ConsolePipelineState* pso) {
    if (pso && pso->twin)
        pso = pso->twin;
    if (!pso || pso->compute || !pso->programs[1])
        return false;
    ShaderProgram* q = quad_program(pso);
    if (q && q->state != PROGRAM_FAILED)
        return true;
    LOG_W_ONCE("d3d12", "a pixel program can't be translated for per-pixel quad sample masks; draws under them "
                        "keep every pixel any mask keeps");
    return false;
}

static void guess_next(ConsolePipelineState* pso, u8 rect_list);

static ID3D12PipelineState* wait_for_pipeline(ConsolePipelineState* pso, const PipelineOutputs* outputs,
                                              ID3D12RootSignature** signature) {
    ShaderWait wait = {};
    bool begun = false;
    ShaderWaitResult r = wait_programs(pso, &wait, &begun);
    if (r == SHADER_WAIT_READY && outputs && outputs->quad_mask && pso->programs[1]) {
        ShaderProgram* q = quad_program(pso);
        if (q)
            shader_program_hurry(q);
        r = q ? wait_program(pso, q, &wait, &begun) : SHADER_WAIT_FAILED;
    }
    PipelineVariant* v = nullptr;
    if (r == SHADER_WAIT_READY) {
        PipelineOutputs key = variant_key(pso, outputs);
        v = find_variant(pso, key);
        if (!v)
            v = request_variant(pso, key);
        // Decide from one observation. A guess can publish LET_GO between a failed
        // claim and a second state read; either observation must enter the wait path.
        u32 state = v ? v->state : VARIANT_FAILED;
        if (!v) {
            r = SHADER_WAIT_FAILED;
        } else if (state == VARIANT_BUILDING || state == VARIANT_LET_GO) {
            if (!pso->compute)
                take_guess(pso, v);
            // A dispatch's pipeline is known from now on, as in console_pipeline_request.
            if (pso->compute) {
                remember_variant(pso, key, true);
                if (!pso->dispatch_book_noted && !InterlockedExchange(&pso->dispatch_book_noted, 1))
                    note_compute_pipeline_now(pso, BOOK_DISPATCHED);
            }
            // One built ahead may be waiting for memory behind those something waits for.
            v->wanted = true;
            cold_compile_promote(pso, v);
            begin_wait(&wait, &begun, pso->compute);
            if (!pso->compute) {
                InterlockedIncrement(&g_cold.draws_waiting);
                guess_next(pso, key.rect_list);
            }
            u64 pkey = pso->programs[0] ? pso->programs[0]->key : 0;
            ProfActivityGuard act("wait_pipeline", pkey);
            u64 wt0 = prof_now_qpc();
            wait_variant(pso, v, wait.deadline_us);
            if (!pso->compute) {
                take_guess(pso, v); // let go just as this draw, or another that waits, came
                wait_variant(pso, v, wait.deadline_us);
                InterlockedDecrement(&g_cold.draws_waiting);
            }
            prof_record(PROF_WAIT_PIPELINE, prof_qpc_to_us(prof_now_qpc() - wt0), pkey, "wait", "wait_pipeline");
            // Build-ahead completions don't append draw records. Learn the exact formats that
            // actually blocked recording, even when the variant already existed in the book.
            if (!pso->compute && v->state == VARIANT_READY)
                remember_variant(pso, key);
        }
    }
    if (begun) {
        shader_wait_end(&wait);
        report_wait(pso, shader_wait_now_us() - wait.start_us);
    }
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
                                              ID3D12RootSignature** signature) {
    if (pso && pso->twin)
        pso = pso->twin;
    if (!pso)
        return nullptr;
    // Made already: found from the variant store without chasing root_signature, programs or fixed state.
    // A VARIANT_READY slot is only published after desktop_signature_exists, programs_ready and
    // variant_store.key_flags are permanently finalized.
    if (pso->compute) {
        PipelineVariant* v = (PipelineVariant*)(pso + 1);
        if (v->state == VARIANT_READY) {
            _ReadBarrier();
            if (!pso->dispatch_remembered)
                remember_dispatched(pso, v);
            *signature = v->signature;
            return v->desktop;
        }
    } else {
        long count = pso->variant_store.count;
        if (count > 0) {
            _ReadBarrier();
            PipelineOutputs key = pipeline_outputs_mask(outputs, pso->variant_store.key_flags);
            PipelineVariant* slots = pso->variant_store.slots;
            for (long i = 0; i != count; i++) {
                if (pipeline_outputs_equal(slots[i].outputs, key)) {
                    if (slots[i].state == VARIANT_READY) {
                        _ReadBarrier();
                        *signature = slots[i].signature;
                        return slots[i].desktop;
                    }
                    break;
                }
            }
        }
    }
    if (!desktop_signature_exists(pso))
        return nullptr;
    ID3D12PipelineState* desktop = wait_for_pipeline(pso, outputs, signature);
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
    static volatile LONG64 s_holds; // the ranks
    if (v->held)
        return;
    shader_hold_begin();
    if (InterlockedExchange(&v->held, 1) != 0) {
        shader_hold_end(); // held by another thread meanwhile
        return;
    }
    v->hold_rank = (u64)InterlockedIncrement64(&s_holds);
    if (v->state != VARIANT_BUILDING && InterlockedExchange(&v->held, 0) != 0) {
        shader_hold_end();
        console_queues_wake();
    }
}

PipelineAvailability console_pipeline_request(ConsolePipelineState* pso, PipelineRequest* out) {
    if (pso && pso->twin)
        pso = pso->twin;
    if (pso && pso->compute) {
        PipelineVariant* v = (PipelineVariant*)(pso + 1);
        if (v->state == VARIANT_READY) {
            _ReadBarrier();
            if (!pso->dispatch_remembered)
                remember_dispatched(pso, v);
            out->pso = pso;
            out->variant = v;
            out->desktop = v->desktop;
            out->signature = v->signature;
            return PIPELINE_MADE;
        }
    }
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
        if (!pso->dispatch_book_noted && !InterlockedExchange(&pso->dispatch_book_noted, 1))
            note_compute_pipeline_now(pso, BOOK_DISPATCHED);
        v->wanted = true;
        hold_variant(v);
        cold_compile_promote(pso, v);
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

// A speculative variant never makes dispatch wait. Cold, failed and unsupported translations
// continue through the ordinary variant, including deferred and replayed dispatches.
bool console_pipeline_promoted(ConsolePipelineState* child, PipelineRequest* out) {
    PipelineOutputs key = variant_key(child, nullptr);
    PipelineVariant* v = find_variant(child, key);
    if (!v)
        v = request_variant(child, key);
    if (!v || v->state != VARIANT_READY)
        return false;
    _ReadBarrier();
    out->pso = child;
    out->variant = v;
    out->desktop = v->desktop;
    out->signature = v->signature;
    return true;
}

void console_pipeline_dispatched(ConsolePipelineState* pso, const PipelineVariant* variant) {
    remember_dispatched(pso, variant);
}

void console_pipeline_report_hold(const ConsolePipelineState* pso, u64 since_us, u64 until_us) {
    u64 hold_us = until_us > since_us ? until_us - since_us : 0;
    const ShaderProgram* cs = pso->programs[0];
    if (hold_us)
        prof_record(PROF_QUEUE_HOLD, hold_us, cs ? cs->key : 0, "wait", "queue_hold");
    if (until_us < since_us + 50000)
        return;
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

// A draw that stalled last run often has neighbors from the same pass that stall next run.
// Four recipes either side covered 26 of 51 matched waits while promoting only 77 of 1652
// additional recipes in the replay. Only rank existing predictions; never invent formats.
// Caller holds the book shared. Known-variant writers release their lock before recording I/O.
static bool near_recorded_draw(const PipelineBook* book, u32 index) {
    if (!g_known)
        return false;
    constexpr u32 radius = 4;
    bool found = false;
    AcquireSRWLockShared(&g_known_lock);
    for (u32 i = index > radius ? index - radius : 0;
         !found && i <= index + radius && i < book->recipes.count; i++) {
        const BookRecipe& r = book->recipes[i];
        u32 slot = (u32)r.identity & (KNOWN_CAPACITY - 1);
        for (; g_known[slot].identity; slot = (slot + 1) & (KNOWN_CAPACITY - 1)) {
            if (g_known[slot].identity == r.identity &&
                !memcmp(&g_known[slot].outputs, &r.outputs, sizeof(r.outputs))) {
                found = true;
                break;
            }
        }
    }
    ReleaseSRWLockShared(&g_known_lock);
    return found;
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
    free(job);
}

static void CALLBACK book_job_tp(PTP_CALLBACK_INSTANCE, void* context) {
    book_job(context);
}

// Queues a note for the book, which writes its file: off title and shader worker threads so tiny appends
// never block the title and never starve behind long background pipeline compiles.
static void queue_book_note(const BookPipeline& entry, const void* blob, u32 blob_size) {
    // A signature the book lacks is noted even when the entry is known (an earlier note of it was lost).
    bool new_signature = blob && pipeline_book_needs_signature(entry.signature, blob_size);
    if (!new_signature && !pipeline_book_would_change(entry))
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
    if (!TrySubmitThreadpoolCallback(book_job_tp, job, nullptr) && !gpu_job_queue(book_job, job))
        free(job);
}

// A desktop compute pipeline (created, dispatched, or made with `driver_ms`).
static void note_compute_pipeline(ConsolePipelineState* pso, ID3DBlob* signature, u32 driver_ms,
                                  u32 flags) {
    const ShaderProgram* cs = pso->programs[0];
    if (!pso->identity || !cs)
        return;
    BookPipeline entry = {};
    entry.identity = pso->identity;
    entry.signature = book_hash(signature->GetBufferPointer(), signature->GetBufferSize());
    entry.program = cs->key;
    entry.code_size = cs->code_size;
    entry.flags = flags;
    entry.driver_ms = driver_ms;
    pso->book_signature = entry.signature;
    queue_book_note(entry, signature->GetBufferPointer(), (u32)signature->GetBufferSize());
}

// Records a compute pipeline in the book once its program is ready, without waiting for driver compilation.
static void note_compute_pipeline_now(ConsolePipelineState* pso, u32 flags) {
    if (!pso->compute || !pso->identity || !programs_ready(pso) || !desktop_signature_exists(pso))
        return;
    SamplerSet sets[1];
    u32 set_count = 0;
    const ShaderProgram* p = pso->programs[0];
    if (p && p->binary.sampler_count)
        sets[set_count++] = {p->binary.samplers, p->binary.sampler_count, D3D12_SHADER_VISIBILITY_ALL};
    ID3DBlob* serialized = nullptr;
    console_root_signature_desktop(pso->root_signature, sets, set_count, &serialized,
                                   p ? p->binary.bindings : nullptr);
    if (serialized)
        note_compute_pipeline(pso, serialized, 0, flags);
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

// Pipelines made, by kind and origin (gpu/pipeline_store.h), reported every PIPELINE_REPORT_EVERY: those
// compiled are what the warm-up hadn't made (new to the book, or not reached in its time).
#define PIPELINE_REPORT_EVERY 256

static volatile long g_pipelines_made;
static volatile long g_pipeline_counts[2][3]; // [graphics, compute][PipelineOrigin]
static volatile LONG64 g_pipeline_ms[2];      // [from the store, compiled]: driver time

static void count_pipeline(bool compute, PipelineOrigin origin, u32 driver_ms) {
    InterlockedIncrement(&g_pipeline_counts[compute ? 1 : 0][origin]);
    InterlockedAdd64(&g_pipeline_ms[origin == PIPELINE_FROM_STORE ? 0 : 1], driver_ms);
    if (InterlockedIncrement(&g_pipelines_made) % PIPELINE_REPORT_EVERY != 0)
        return;
    const volatile long* g = g_pipeline_counts[0];
    const volatile long* c = g_pipeline_counts[1];
    LOG_I(
        "d3d12",
        "pipelines made: compute %ld from the pipeline store, %ld compiled (%ld of them refused from it); "
        "graphics %ld from the store, %ld compiled (%ld refused); driver time %.1f s from the store, %.1f s "
        "compiling",
        c[PIPELINE_FROM_STORE], c[PIPELINE_COMPILED] + c[PIPELINE_REFUSED], c[PIPELINE_REFUSED],
        g[PIPELINE_FROM_STORE], g[PIPELINE_COMPILED] + g[PIPELINE_REFUSED], g[PIPELINE_REFUSED],
        g_pipeline_ms[0] / 1000.0, g_pipeline_ms[1] / 1000.0);
}

// The pipeline store's key of a variant (gpu/pipeline_store.h): its book entry or recipe ID, as the
// warm-up's helpers key what they make. 0 (made, not kept) for pipelines the book can't name.
static u64 store_key(const ConsolePipelineState* pso, const PipelineOutputs& outputs, ID3DBlob* serialized) {
    if (!pso->identity || !serialized || !pso->programs[0])
        return 0;
    u64 signature = book_hash(serialized->GetBufferPointer(), serialized->GetBufferSize());
    if (pso->compute) {
        BookPipeline entry = {};
        entry.identity = pso->identity;
        entry.signature = signature;
        return book_entry_id(entry);
    }
    BookRecipe r;
    memset(&r, 0, sizeof(r));
    r.identity = pso->identity;
    r.signature = signature;
    r.outputs = outputs;
    r.flags = pso->mesh ? RECIPE_MESH : 0;
    return book_recipe_id(r);
}

struct RecipeJob {
    BookRecipe recipe;
    u32 blob_size; // the root signature, if the book doesn't have it, follows
};

static void recipe_job(void* context) {
    RecipeJob* job = (RecipeJob*)context;
    pipeline_book_note_recipe(job->recipe, job->blob_size ? job + 1 : nullptr, job->blob_size);
    free(job);
}

static void CALLBACK recipe_job_tp(PTP_CALLBACK_INSTANCE, void* context) {
    recipe_job(context);
}

// A desktop graphics pipeline was made for a draw (or ahead of one, for formats drawn with before), the
// driver taking `driver_ms`: its recipe goes to the pipeline book, so that the warm-up can make it again
// before the title starts, and it is counted. Runs on the worker that made it. `flags`: RECIPE_UNDRAWN for
// one only created (record_undrawn_job).
static void note_graphics_pipeline(const ConsolePipelineState* pso, const PipelineOutputs& outputs,
                                   ID3DBlob* signature, u32 driver_ms, u32 flags) {
    // (Recipes hold no geometry shader: those pipelines are made when drawn, or ahead by their identity.)
    if (!pso->identity || !pso->programs[0] || !pso->fixed || pso->programs[2])
        return;
    BookRecipe r;
    memset(&r, 0, sizeof(r));
    r.identity = pso->identity;
    r.signature = book_hash(signature->GetBufferPointer(), signature->GetBufferSize());
    for (u32 i = 0; i < 2; i++) {
        const ShaderProgram* p = i == 1 && outputs.quad_mask ? pso->quad_program : pso->programs[i];
        r.programs[i] = p ? p->key : 0;
        r.code_sizes[i] = p ? p->code_size : 0;
    }
    r.flags = flags | (pso->mesh ? RECIPE_MESH : 0);
    r.driver_ms = driver_ms;
    r.outputs = outputs;
    r.fixed = *pso->fixed;
    const void* blob = signature->GetBufferPointer();
    u32 blob_size = (u32)signature->GetBufferSize();
    bool new_signature = pipeline_book_needs_signature(r.signature, blob_size);
    if (!new_signature && !pipeline_book_recipe_would_change(r))
        return; // nearly always, once recorded: nothing to allocate or write
    RecipeJob* job = (RecipeJob*)malloc(sizeof(RecipeJob) + (new_signature ? blob_size : 0));
    if (!job)
        return;
    job->recipe = r;
    job->blob_size = new_signature ? blob_size : 0;
    if (job->blob_size)
        memcpy(job + 1, blob, blob_size);
    if (!TrySubmitThreadpoolCallback(recipe_job_tp, job, nullptr) && !gpu_job_queue(recipe_job, job))
        free(job);
}

// Programs of less DXIL than this compile in a tenth of a second or two: not worth a recipe of their own.
#define UNDRAWN_DXIL_MIN (12u << 10)

struct UndrawnJob {
    ConsolePipelineState* pso; // referenced for the job
    PipelineOutputs outputs;
};

// Records a created pipeline that has a large program no recorded one has with its root signature
// (RECIPE_UNDRAWN), once its programs are translated: their inline samplers are part of the signature.
static void record_undrawn_job(void* context) {
    UndrawnJob* job = (UndrawnJob*)context;
    ConsolePipelineState* pso = job->pso;
    for (u32 i = 0; i < 2; i++)
        if (pso->programs[i] && shader_program_then(pso->programs[i], record_undrawn_job, job))
            return;
    if (programs_ready(pso) && desktop_signature_exists(pso)) {
        SamplerSet sets[PIPELINE_PROGRAMS];
        u32 set_count = program_samplers(pso, pso->programs[1], sets);
        ID3DBlob* serialized = nullptr;
        console_root_signature_desktop(pso->root_signature, sets, set_count, &serialized);
        u64 signature =
            serialized ? book_hash(serialized->GetBufferPointer(), serialized->GetBufferSize()) : 0;
        bool wanted = false;
        for (u32 i = 0; i < 2 && serialized && !wanted; i++) {
            const ShaderProgram* p = pso->programs[i];
            wanted =
                p && p->binary.dxil_size >= UNDRAWN_DXIL_MIN && !pipeline_book_has_stage(p->key, signature);
        }
        if (wanted)
            note_graphics_pipeline(pso, variant_key(pso, &job->outputs), serialized, 0, RECIPE_UNDRAWN);
    }
    console_release(pso);
    free(job);
}

static PipelineOutputs stream_outputs(const StreamPipeline& sp) {
    PipelineOutputs o = {};
    o.render_target_count = (u8)(sp.targets.NumRenderTargets < 8 ? sp.targets.NumRenderTargets : 8);
    for (u32 i = 0; i < o.render_target_count; i++)
        o.render_target_formats[i] = (u8)format_desktop(sp.targets.RTFormats[i]);
    o.depth_format = (u8)format_desktop(sp.depth_format);
    o.sample_count = (u8)(sp.sample_count ? sp.sample_count : 1);
    return o;
}

static void record_undrawn(ConsolePipelineState* pso) {
    if (pso->twin || pso->programs[2]) // the same as one seen before, or none a recipe can hold
        return;
    UndrawnJob* job = (UndrawnJob*)calloc(1, sizeof(UndrawnJob));
    if (!job || !console_try_add_ref(pso)) {
        free(job);
        return;
    }
    job->pso = pso;
    job->outputs = pso->created_for;
    if (!gpu_job_queue_background(record_undrawn_job, job)) {
        console_release(pso);
        free(job);
    }
}

static u64 pipeline_identity(const ConsolePipelineState* pso) {
    u64 h = hash_u64(0xcbf29ce484222325ull, pso->compute);
    for (u32 i = 0; i < PIPELINE_PROGRAMS; i++)
        h = hash_u64(h, pso->programs[i] ? pso->programs[i]->key : 0);
    if (!pso->compute && pso->fixed)
        h = pipeline_fixed_hash(*pso->fixed, h);
    return h ? h : 1;
}

struct PrepareJob {
    ConsolePipelineState* pso; // referenced for the job
    u32 count;
    u32 drawn; // prefix from this generation's draw records, before book-only predictions
    PipelineOutputs outputs[KNOWN_PER_PIPELINE];
};

static void record_compute_job(void* context) {
    ConsolePipelineState* pso = (ConsolePipelineState*)context;
    note_compute_pipeline_now(pso, 0);
    console_release(pso);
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

static volatile long g_deferred_large_compute;

static void prepare_job(void* context) {
    PrepareJob* job = (PrepareJob*)context;
    ConsolePipelineState* pso = job->pso;
    // Runs again once a program not built yet is (its build may wait for memory, or come last as one of
    // the costliest).
    for (u32 i = 0; i < PIPELINE_PROGRAMS; i++)
        if (pso->programs[i] && shader_program_then(pso->programs[i], prepare_job, job))
            return;
    // Each batch uses one signature. A quad translation must never hold up the base batch.
    bool quad = job->outputs[0].quad_mask != 0;
    ShaderProgram* pixel = quad ? quad_program(pso, true) : pso->programs[1];
    if (quad && pixel && shader_program_then(pixel, prepare_job, job))
        return;
    bool delegated_ahead = false;
    if (programs_ready(pso) && desktop_signature_exists(pso) &&
        (!quad || (pixel && pixel->state == PROGRAM_READY))) {
        SamplerSet sets[PIPELINE_PROGRAMS];
        u32 set_count = program_samplers(pso, pixel, sets);
        ID3DBlob* serialized = nullptr;
        ID3D12RootSignature* signature =
            console_root_signature_desktop(pso->root_signature, sets, set_count, &serialized);
        u32 worker = gpu_job_worker();
        for (u32 i = 0; i < job->count; i++) {
            u64 key = store_key(pso, job->outputs[i], serialized);
            if (key && warm_log_is_bad(key)) {
                LOG_W("d3d12",
                      "skipping speculative compile of %s pipeline %016llx (programs %016llx %016llx): "
                      "marked bad by pipeline warm-up",
                      pso->compute ? "compute" : pso->mesh ? "mesh" : "graphics", (unsigned long long)key,
                      pso->programs[0] ? (unsigned long long)pso->programs[0]->key : 0ull,
                      pso->programs[1] ? (unsigned long long)pso->programs[1]->key : 0ull);
                continue;
            }
            // Large uncached compute shaders (>= 128 KiB DXIL) can commit gigabytes inside the driver
            // compiler and stall background lanes: record them in the pipeline book for isolated
            // out-of-process warm-up (with its per-helper commit cap and clean process teardown), and
            // only compile them in-process if a dispatch actually uses them.
            if (pso->compute && pso->programs[0] &&
                pso->programs[0]->binary.dxil_size >= LARGE_COMPUTE_DXIL_MIN &&
                (!key || !pipeline_kept(pso, signature, key))) {
                if (serialized)
                    note_compute_pipeline(pso, serialized, 0);
                long deferred = InterlockedIncrement(&g_deferred_large_compute);
                if (deferred <= 8)
                    LOG_I("d3d12",
                          "deferring speculative compile of large compute pipeline %016llx (program %016llx, "
                          "%u KiB DXIL) until warm-up or first dispatch",
                          (unsigned long long)key, (unsigned long long)pso->programs[0]->key,
                          (unsigned)(pso->programs[0]->binary.dxil_size >> 10));
                else if ((deferred % 256) == 0)
                    LOG_I("d3d12",
                          "deferred %ld speculative uncached compute pipeline compiles (>= 128 KiB DXIL) for "
                          "warm-up or first dispatch",
                          deferred);
                continue;
            }
            bool added;
            PipelineVariant* v = add_variant(pso, job->outputs[i], worker, &added);
            if (added) {
                bool count_ahead = pso->compute && i == 0;
                if (count_ahead)
                    delegated_ahead = true;
                build_variant(pso, v, false, false, count_ahead, true, i < job->drawn);
            }
        }
    }
    if (!delegated_ahead)
        compute_ahead_done(pso);
    console_release(pso);
    free(job);
}

// The formats the pipeline book's recipes of `identity` were drawn with, after the `count` in `outputs`
// (KNOWN_PER_PIPELINE at most, none twice). The book carries over to new translator builds, where the
// shader cache's record log of variants drawn starts empty. Returns the new count.
static u32 add_book_outputs(u64 identity, PipelineOutputs* outputs, u32 count) {
    PipelineOutputs book[KNOWN_PER_PIPELINE];
    u32 found = pipeline_book_recipe_outputs(identity, book, KNOWN_PER_PIPELINE);
    for (u32 i = 0; i < found && count < KNOWN_PER_PIPELINE; i++) {
        bool seen = false;
        for (u32 k = 0; k < count && !seen; k++)
            seen = memcmp(&outputs[k], &book[i], sizeof(book[i])) == 0;
        if (!seen)
            outputs[count++] = book[i];
    }
    return count;
}

// Titles create the same pipeline several times over (deserialized again, derived without changes). A
// pipeline equal to a live one uses that one's desktop pipelines: one set to make, and what a draw
// with one waited for is ready for draws with the others.
#define LISTED_BUCKETS 16384 // power of two

static ConsolePipelineState* g_listed[LISTED_BUCKETS];
static ConsolePipelineState* g_last_created; // the graphics ones, linked in creation order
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
    if (!pso->compute) {
        pso->created_before = g_last_created;
        if (g_last_created)
            g_last_created->created_after = pso;
        g_last_created = pso;
    }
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
    if (pso->created_before)
        pso->created_before->created_after = pso->created_after;
    if (pso->created_after)
        pso->created_after->created_before = pso->created_before;
    else if (g_last_created == pso)
        g_last_created = pso->created_before;
    ReleaseSRWLockExclusive(&g_listed_lock);
}

static void queue_prepare(ConsolePipelineState* pso, const PrepareJob& found) {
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
    if (!gpu_job_queue_background(prepare_job, job)) {
        compute_ahead_done(pso);
        console_release(pso);
        free(job);
    }
}

// A draw waits for a pipeline no earlier run drew with. Titles create a pass's pipelines together, so the
// draws after it mostly use those created just before and after it, with its root signature. A recording
// thread finds them missing one at a time, each only once the one before is made: they are made meanwhile,
// side by side, the nearest first. Titles create far more pipelines than they draw with (on a title's first
// start, 250 of 35,000 in its first frame), so not before a draw waits.
#define GUESSES_EITHER_SIDE (GUESSES_KEPT / 2)

static void guess_next(ConsolePipelineState* pso, u8 rect_list) {
    ColdGuess guesses[GUESSES_KEPT]; // the nearest first, then the latest others there is room for
    u32 near_count = 0;
    auto add = [&](ConsolePipelineState* p) {
        // (Serialized pipelines give no formats.)
        if (p && p->root_signature == pso->root_signature && !p->variant_store.count &&
            p->created_for.sample_count && console_try_add_ref(p))
            guesses[near_count++] = {p, rect_list};
    };
    AcquireSRWLockShared(&g_listed_lock);
    ConsolePipelineState* before = pso->created_before;
    ConsolePipelineState* after = pso->created_after;
    for (u32 i = 0; i < GUESSES_EITHER_SIDE; i++) {
        add(after);
        add(before);
        after = after ? after->created_after : nullptr;
        before = before ? before->created_before : nullptr;
    }
    ReleaseSRWLockShared(&g_listed_lock);

    ConsolePipelineState* dropped[GUESSES_KEPT]; // released outside the lock: it may destroy them
    u32 count = near_count, dropped_count = 0;
    AcquireSRWLockExclusive(&g_cold.lock);
    while (g_cold.guess_count) {
        const ColdGuess& g = g_cold.guesses[--g_cold.guess_count];
        bool again = false;
        for (u32 i = 0; i < near_count && !again; i++)
            again = guesses[i].pso == g.pso;
        if (again || count == GUESSES_KEPT)
            dropped[dropped_count++] = g.pso;
        else
            guesses[count++] = g;
    }
    while (count)
        g_cold.guesses[g_cold.guess_count++] = guesses[--count];
    ReleaseSRWLockExclusive(&g_cold.lock);
    cold_compile_wake();
    for (u32 i = 0; i < dropped_count; i++)
        console_release(dropped[i]);
}

static void build_guess(const ColdGuess& guess) {
    ConsolePipelineState* pso = guess.pso;
    if (programs_ready(pso) && desktop_signature_exists(pso)) {
        PipelineOutputs outputs = pso->created_for;
        outputs.rect_list = guess.rect_list;
        bool added;
        PipelineVariant* v = add_variant(pso, variant_key(pso, &outputs), 0, &added);
        if (added && !InterlockedExchange(&v->build_claimed, 1)) {
            v->guessed = !v->wanted;
            build_variant(pso, v, false, false, false, false);
        }
    }
    console_release(pso);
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
    // Record new compute pipelines in the book as soon as their program is ready (not after driver
    // compilation), so the warm-up learns about large uncompiled compute pipelines even if this run ends
    // before background workers reach them.
    if (pso->compute && !pipeline_book_has_identity(pso->identity)) {
        if (programs_ready(pso)) {
            note_compute_pipeline_now(pso, 0);
        } else if (pso->programs[0] && console_try_add_ref(pso)) {
            if (!shader_program_then(pso->programs[0], record_compute_job, pso)) {
                note_compute_pipeline_now(pso, 0);
                console_release(pso);
            }
        }
    }
    PrepareJob found = {};
    found.count = known_find(pso->identity, found.outputs);
    found.drawn = found.count;
    if (!pso->compute && found.count < KNOWN_PER_PIPELINE)
        found.count = add_book_outputs(pso->identity, found.outputs, found.count);
    // Compute pipelines have one variant (no outputs): queued at creation,
    // so the first dispatch, which waits until its pipeline is made, doesn't also wait for the driver's
    // compile. A dispatch asking for one requests it (request_variant), and one a queue holds back for
    // gets a compile of its own (console_pipeline_front). Not those the book knows no dispatch of: titles
    // create far more compute pipelines than they use (well over half never run), and each desktop
    // pipeline holds the driver's compiled code in memory (most of a MiB). One no run
    // dispatched is made at its first dispatch, from the pipeline store when the warm-up or an earlier run
    // kept it there.
    if (!found.count && pso->compute && !pipeline_book_never_dispatched(pso->identity)) {
        found.outputs[0] = variant_key(pso, nullptr);
        found.count = 1;
    }
    // Partition the same bounded prediction set, preserving draw-record order in each batch.
    PrepareJob quad = {};
    u32 base = 0;
    for (u32 i = 0; i < found.count; i++) {
        if (found.outputs[i].quad_mask) {
            quad.outputs[quad.count++] = found.outputs[i];
            quad.drawn += i < found.drawn;
        } else {
            found.outputs[base++] = found.outputs[i];
        }
    }
    found.count = base;
    found.drawn -= quad.drawn;
    queue_prepare(pso, found);
    queue_prepare(pso, quad);
}
