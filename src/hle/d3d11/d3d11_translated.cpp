#include "hle/d3d11/d3d11_translated.h"

#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "gpu/address_directory.h"
#include "gpu/gpu.h"
#include "gpu/graphics_pipeline.h"
#include "gpu/pipeline_store.h"
#include "gpu/shader_programs.h"
#include "gpu/shader_schedule.h"
#include "hle/d3d12/pixel_link.h"

static ID3D12RootSignature* make_signature(bool compute) {
    D3D12_ROOT_PARAMETER1 p[5] = {};
    p[TRANSLATED_USER_DATA].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[TRANSLATED_USER_DATA].Constants = {0, ROOT_USER_DATA_SPACE, TRANSLATED_USER_DWORDS};
    p[TRANSLATED_PIXEL_USER_DATA] = p[TRANSLATED_USER_DATA];
    p[TRANSLATED_PIXEL_USER_DATA].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    if (!compute)
        p[TRANSLATED_USER_DATA].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
    const D3D12_ROOT_DESCRIPTOR_FLAGS changes = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
    p[TRANSLATED_SHADOW].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    p[TRANSLATED_SHADOW].Descriptor = {0, SHADER_DESCRIPTOR_SHADOW_SPACE, changes};
    p[TRANSLATED_MISSES].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    p[TRANSLATED_MISSES].Descriptor = {0, SHADER_DIRECTORY_SPACE, changes};
    p[TRANSLATED_DIRECTORY].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    p[TRANSLATED_DIRECTORY].Descriptor = {0, SHADER_DIRECTORY_SPACE, changes};
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC d = {};
    d.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    d.Desc_1_1 = {compute ? (u32)TRANSLATED_PIXEL_USER_DATA : (u32)ARRAY_COUNT(p), p, 0, nullptr,
                  D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT |
                      D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED |
                      D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED};
    ID3DBlob* blob;
    ID3D12RootSignature* signature;
    if (!gpu_directory_address() || FAILED(D3D12SerializeVersionedRootSignature(&d, &blob, nullptr)) ||
        FAILED(gpu_device()->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                 IID_PPV_ARGS(&signature)))) {
        LOG_W("d3d11", "no root signature for translated shaders");
        return nullptr;
    }
    pipeline_note_signature(signature, blob->GetBufferPointer(), blob->GetBufferSize());
    blob->Release();
    return signature;
}

ID3D12RootSignature* d3d11_translated_signature(bool compute) {
    static INIT_ONCE s_once = INIT_ONCE_STATIC_INIT; // several threads record their first draws at once
    static ID3D12RootSignature* s_signatures[2];
    InitOnceExecuteOnce(
        &s_once,
        [](PINIT_ONCE, void*, void**) -> BOOL {
            s_signatures[0] = make_signature(false);
            s_signatures[1] = make_signature(true);
            return TRUE;
        },
        nullptr, nullptr);
    return s_signatures[compute];
}

const ConsoleContainerShader* d3d11_machine_code(D3d11Shader* shader, ShaderStage stage) {
    static SRWLOCK s_lock = SRWLOCK_INIT;
    AcquireSRWLockExclusive(&s_lock);
    if (!shader->machine_code) {
        ConsoleContainerShader* c = (ConsoleContainerShader*)malloc(sizeof(ConsoleContainerShader));
        if (!c)
            FATAL("out of memory translating a shader");
        const char* why;
        u32 table = stage == SHADER_VERTEX ? TRANSLATED_VERTEX_TABLE : TRANSLATED_TABLE;
        if (!console_container_open(shader->code, shader->size, stage, c, &why)) {
            LOG_W("d3d11", "a shader isn't translated: %s", why);
            free(c);
            c = nullptr;
        } else if (!c->gfx7 || (c->gfx7_uses && c->table_sgpr != table) ||
                   c->user_sgprs > TRANSLATED_SAMPLERS) {
            LOG_W("d3d11", "a shader isn't translated: its table is in s%u, of %u user registers",
                  c->table_sgpr, c->user_sgprs);
            console_container_close(c);
            free(c);
            c = nullptr;
        }
        shader->machine_code = c;
    }
    ReleaseSRWLockExclusive(&s_lock);
    return shader->machine_code;
}

static ShaderInfo shader_info(const ConsoleContainerShader& c, ShaderStage stage) {
    ShaderInfo info;
    memset(&info, 0, sizeof(info)); // programs are kept by all of its bytes
    info.stage = stage;
    info.vgpr_count = c.vgpr_count;
    info.initial_float_mode = c.float_mode;
    info.has_initial_float_mode = true;
    info.gfx7 = c.gfx7;
    info.gfx7_images = c.gfx7_images;
    info.gfx7_uses = c.gfx7_uses;
    info.user_sgprs = c.user_sgprs;
    info.resource_heap_sgpr = info.sampler_heap_sgpr = NO_HEAP_SGPR;
    if (!c.gfx7_uses)
        return info;
    info.parameters[0].kind = USER_DATA_RESOURCE_TABLE;
    info.parameters[0].sgpr = stage == SHADER_VERTEX ? TRANSLATED_VERTEX_TABLE : TRANSLATED_TABLE;
    info.parameters[0].dwords = 2;
    info.parameter_count = 1;
    for (u32 i = 0; i < c.gfx7_uses; i++) {
        if (c.uses[i].kind != CONTAINER_SAMPLER)
            continue;
        UserDataParameter& p = info.parameters[info.parameter_count];
        p.kind = USER_DATA_SAMPLER_TABLE;
        p.sgpr = (u8)(TRANSLATED_SAMPLERS + info.parameter_count - 1);
        p.dwords = 1;
        info.parameter_count++;
    }
    return info;
}

// The program, built; nullptr if it can't be.
static ShaderProgram* build(const ConsoleContainerShader& c, const ShaderInfo& info) {
    ShaderProgram* p = shader_program_get(c.code, c.code_size, info);
    if (!p || p->state == PROGRAM_READY)
        return p;
    p->demand.request();
    ShaderWait wait;
    shader_wait_begin(&wait, false);
    ShaderWaitResult r = shader_program_wait(p, SHADER_WAIT_NO_DEADLINE);
    shader_wait_end(&wait);
    if (r != SHADER_WAIT_READY)
        LOG_W("d3d11", "work with shader program %016llx, which can't be translated, is skipped",
              (unsigned long long)p->key);
    return r == SHADER_WAIT_READY ? p : nullptr;
}

ID3D12PipelineState* d3d11_translated_graphics(const ConsoleContainerShader& vs,
                                               const ConsoleContainerShader* ps,
                                               const D3d11InputLayout* layout, PipelineFixedState* fixed,
                                               const PipelineOutputs& outputs) {
    ShaderInfo info = shader_info(vs, SHADER_VERTEX);
    info.vs_out_cntl = vs.vs_out_cntl;
    if (layout) {
        D3D12_INPUT_LAYOUT_DESC elements = {layout->elements, layout->count};
        console_input_elements(elements, fixed);
        console_fetch_layout(elements, vs, &info);
    }
    info.element_count = fixed->element_count;
    memcpy(info.elements, fixed->elements, sizeof(info.elements));
    ShaderProgram* vertex = build(vs, info);
    ShaderProgram* pixel = nullptr;
    if (ps) {
        info = shader_info(*ps, SHADER_PIXEL);
        info.ps_input_addr = ps->ps_input_addr;
        info.ps_color_format = ps->ps_color_format;
        info.ps_db_shader_control = console_pixel_depth_control(ps->db_shader_control, fixed->blend);
        D3D12_RT_FORMAT_ARRAY targets = {};
        targets.NumRenderTargets = outputs.render_target_count;
        for (u32 i = 0; i < outputs.render_target_count; i++)
            targets.RTFormats[i] = (DXGI_FORMAT)outputs.render_target_formats[i];
        info.ps_integer_targets = console_integer_targets(targets);
        console_link_pixel_inputs(vs, *ps, &info);
        pixel = build(*ps, info);
    }
    if (!vertex || (ps && !pixel))
        return nullptr;

    const ShaderBinary* v = shader_program_binary_lock(vertex);
    const ShaderBinary* p = pixel ? shader_program_binary_lock(pixel) : nullptr;
    ID3D12PipelineState* pipeline = nullptr;
    HRESULT hr = E_FAIL;
    if (v && (p || !pixel) && !v->sampler_count && !(p && p->sampler_count)) {
        PipelineDemandScope demand;
        GraphicsPipelineDesc d;
        if (graphics_pipeline_describe(*fixed, outputs, false, d3d11_translated_signature(false), *v, p,
                                       outputs.rect_list ? shader_rect_list_gs(v->vs_param_mask) : nullptr,
                                       &d)) {
            PipelineDigest digest;
            graphics_pipeline_digest(d, &digest);
            PipelineOrigin origin;
            hr = graphics_pipeline_create(d, pipeline_digest_hash(digest.parts, sizeof(digest.parts)),
                                          &pipeline, &origin);
        }
    }
    if (pixel)
        shader_program_binary_unlock(pixel);
    shader_program_binary_unlock(vertex);
    if (FAILED(hr))
        LOG_W("d3d11", "a translated graphics pipeline can't be made (0x%08lx): vs %016llx ps %016llx",
              (unsigned long)hr, (unsigned long long)vertex->key,
              pixel ? (unsigned long long)pixel->key : 0ull);
    return pipeline;
}

ID3D12PipelineState* d3d11_translated_compute(const ConsoleContainerShader& cs) {
    ShaderInfo info = shader_info(cs, SHADER_COMPUTE);
    console_compute_launch(cs, &info);
    ShaderProgram* program = build(cs, info);
    if (!program)
        return nullptr;
    const ShaderBinary* c = shader_program_binary_lock(program);
    ID3D12PipelineState* pipeline = nullptr;
    HRESULT hr = E_FAIL;
    if (c && !c->sampler_count) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
        d.pRootSignature = d3d11_translated_signature(true);
        d.CS = {c->dxil, c->dxil_size};
        PipelineOrigin origin;
        PipelineDemandScope demand;
        hr = pipeline_store_make_compute(gpu_device(), d, pipeline_digest_hash(c->dxil, c->dxil_size),
                                         &pipeline, &origin);
    }
    shader_program_binary_unlock(program);
    if (FAILED(hr))
        LOG_W("d3d11", "a translated compute pipeline can't be made (0x%08lx): cs %016llx", (unsigned long)hr,
              (unsigned long long)program->key);
    return pipeline;
}
