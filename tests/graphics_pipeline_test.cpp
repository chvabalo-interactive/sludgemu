// Graphics pipeline descriptions: the warm-up's helpers must describe a pipeline exactly as the title's
// process does, or the driver's cache misses. A pipeline is described the title's way (its fixed state
// as titles leave it, padding and all) and the helpers' way (its recipe through the pipeline book's
// records, then a warm list written and read back), and the two descriptions compared byte for byte:
// vertex pipelines (rectangle lists included) and mesh pipelines, on a device when there is one.

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include <d3d12.h>

#include "gpu/graphics_pipeline.h"
#include "gpu/pipeline_book.h"
#include "gpu/warm_pool.h"
#include "test.h"

// A fixed state as a title's pipeline holds it: padding and unused elements hold garbage.
static void title_fixed_state(PipelineFixedState* f) {
    memset(f, 0xA5, sizeof(*f));
    D3D12_BLEND_DESC& b = f->blend;
    b.AlphaToCoverageEnable = FALSE;
    b.IndependentBlendEnable = TRUE;
    for (u32 i = 0; i < 8; i++) {
        D3D12_RENDER_TARGET_BLEND_DESC& t = b.RenderTarget[i];
        t.BlendEnable = i < 2;
        t.LogicOpEnable = FALSE;
        t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
        t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        t.BlendOp = D3D12_BLEND_OP_ADD;
        t.SrcBlendAlpha = D3D12_BLEND_SRC_COLOR; // a color factor in an alpha slot: rewritten
        t.DestBlendAlpha = D3D12_BLEND_ZERO;
        t.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        t.LogicOp = D3D12_LOGIC_OP_NOOP;
        t.RenderTargetWriteMask = 0xF;
    }
    D3D12_RASTERIZER_DESC& r = f->rasterizer;
    r.FillMode = D3D12_FILL_MODE_SOLID;
    r.CullMode = D3D12_CULL_MODE_BACK;
    r.FrontCounterClockwise = TRUE;
    r.DepthBias = 4;
    r.DepthBiasClamp = 0.5f;
    r.SlopeScaledDepthBias = 1.25f;
    r.DepthClipEnable = TRUE;
    r.MultisampleEnable = FALSE;
    r.AntialiasedLineEnable = FALSE;
    r.ForcedSampleCount = 0;
    r.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
    D3D12_DEPTH_STENCIL_DESC& d = f->depth_stencil;
    d.DepthEnable = TRUE;
    d.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    d.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
    d.StencilEnable = TRUE;
    d.StencilReadMask = 0xF0;
    d.StencilWriteMask = 0x0F;
    d.FrontFace = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_INCR, D3D12_STENCIL_OP_REPLACE,
                   D3D12_COMPARISON_FUNC_ALWAYS};
    d.BackFace = d.FrontFace;
    f->sample_mask = 0xFFFFFFFFu;
    f->topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    f->strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF;
    f->element_count = 3;
    for (u32 i = 0; i < 3; i++) {
        f->elements[i].slot = (u8)(i & 1);
        f->elements[i].offset = 12 * i;
        f->elements[i].format = DXGI_FORMAT_R32G32B32_FLOAT;
        f->element_per_instance[i] = i == 1;
        f->element_step_rate[i] = i == 1 ? 1 : 0;
    }
}

static PipelineOutputs outputs(bool rect_list) {
    PipelineOutputs o;
    memset(&o, 0, sizeof(o));
    o.render_target_count = 2;
    o.render_target_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    o.render_target_formats[1] = DXGI_FORMAT_R32_UINT; // can't blend: blending turned off for it
    o.depth_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    o.sample_count = 1;
    o.rect_list = rect_list;
    return o;
}

// The two descriptions, with what may differ (the input layout's place, the geometry shader's place)
// compared apart and left out; the rest byte for byte.
static bool same_description(const GraphicsPipelineDesc& a, const GraphicsPipelineDesc& b) {
    GraphicsPipelineDesc* x = (GraphicsPipelineDesc*)malloc(sizeof(GraphicsPipelineDesc));
    GraphicsPipelineDesc* y = (GraphicsPipelineDesc*)malloc(sizeof(GraphicsPipelineDesc));
    memcpy(x, &a, sizeof(a));
    memcpy(y, &b, sizeof(b));
    bool same =
        a.mesh == b.mesh &&
        (a.mesh || (a.vertex.InputLayout.pInputElementDescs == a.elements &&
                    b.vertex.InputLayout.pInputElementDescs == b.elements)) &&
        a.vertex.GS.BytecodeLength == b.vertex.GS.BytecodeLength &&
        (!a.vertex.GS.BytecodeLength ||
         memcmp(a.vertex.GS.pShaderBytecode, b.vertex.GS.pShaderBytecode, a.vertex.GS.BytecodeLength) == 0);
    x->vertex.InputLayout.pInputElementDescs = y->vertex.InputLayout.pInputElementDescs = nullptr;
    x->vertex.GS.pShaderBytecode = y->vertex.GS.pShaderBytecode = nullptr;
    same &= memcmp(x, y, sizeof(*x)) == 0;
    free(x);
    free(y);
    return same;
}

// The helpers' way: the recipe the title's process records, through book records and a warm list.
static bool helper_description(const wchar_t* list_path, const PipelineFixedState& title_fixed,
                               const PipelineOutputs& o, bool mesh, ID3D12RootSignature* signature,
                               const ShaderBinary& first, const ShaderBinary& pixel, const u8* gs,
                               u32 gs_size, GraphicsPipelineDesc* out, WarmList* list) {
    BookRecipe r;
    memset(&r, 0, sizeof(r));
    r.identity = 0x1D;
    r.signature = 0x516;
    r.programs[0] = 0xA1;
    r.programs[1] = 0xB2;
    r.code_sizes[0] = r.code_sizes[1] = 64;
    r.flags = mesh ? RECIPE_MESH : 0;
    r.outputs = o;
    pipeline_fixed_normalize(title_fixed, &r.fixed);
    const u64 gen = 0x9E9;
    u8* record = (u8*)malloc(BOOK_RECIPE_RECORD_BYTES);
    PipelineBook book;
    book_init(&book);
    bool ok = book_decode(&book, record, book_encode_recipe(r, gen, record), gen) == BOOK_RECIPE_RECORD_BYTES;
    const BookRecipe* back = book_find_recipe(&book, r.identity, book_recipe_id(r));
    ok &= back != nullptr;
    u8 blob[16] = {1};
    WarmListEntry e = {};
    if (back) {
        e.program = back->programs[0];
        e.code_size = back->code_sizes[0];
        e.signature = blob;
        e.signature_size = sizeof(blob);
        e.fixed = &back->fixed;
        e.outputs = back->outputs;
        e.mesh = (back->flags & RECIPE_MESH) != 0;
        e.pixel_program = back->programs[1];
        e.pixel_code_size = back->code_sizes[1];
        e.geometry = gs;
        e.geometry_size = gs_size;
    }
    // Another entry first: the graphics one doesn't start where the list does.
    WarmListEntry entries[2] = {{0x66, 0x77, 8, blob, 13}, e};
    LUID adapter = {1, 2};
    ok &= back && warm_list_write(list_path, L"C:\\cache\\", gen, adapter, entries, 2);
    book_free(&book);
    free(record);
    if (!ok || !warm_list_read(list_path, list))
        return false;
    WarmListEntry read;
    warm_list_entry(*list, 1, &read);
    ok = read.fixed && read.program == 0xA1 && read.pixel_program == 0xB2 && read.mesh == mesh &&
         read.signature_size == sizeof(blob) && memcmp(read.signature, blob, sizeof(blob)) == 0;
    D3D12_SHADER_BYTECODE geometry = {read.geometry, read.geometry_size};
    ok &= ok && graphics_pipeline_describe(*read.fixed, read.outputs, read.mesh, signature, first,
                                           read.pixel_program ? &pixel : nullptr,
                                           read.geometry_size ? &geometry : nullptr, out);
    DeleteFileW(list_path);
    return ok;
}

void test_graphics_pipeline() {
    // The description asks the device what formats allow: with one, as both processes have.
    ID3D12Device* device = nullptr;
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
        device = nullptr;
    graphics_pipeline_init(device);

    wchar_t temp[MAX_PATH], list_path[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(list_path, MAX_PATH, L"%ssludgemu_graphics_desc_%lu.list", temp, GetCurrentProcessId());
    static const u8 vs_code[64] = {1, 2, 3}, ps_code[48] = {4, 5, 6}, gs_code[40] = {7, 8, 9};
    ShaderBinary vs = {};
    vs.dxil = (void*)vs_code;
    vs.dxil_size = sizeof(vs_code);
    vs.vertex_element_mask = 0x5; // elements 0 and 2
    vs.element_format[0] = DXGI_FORMAT_R32G32B32_FLOAT;
    vs.element_format[2] = DXGI_FORMAT_R32_UINT;
    ShaderBinary ps = {};
    ps.dxil = (void*)ps_code;
    ps.dxil_size = sizeof(ps_code);
    ID3D12RootSignature* signature = (ID3D12RootSignature*)(uintptr_t)0x5160;
    PipelineFixedState fixed;
    title_fixed_state(&fixed);

    GraphicsPipelineDesc* title = (GraphicsPipelineDesc*)malloc(sizeof(GraphicsPipelineDesc));
    GraphicsPipelineDesc* helper = (GraphicsPipelineDesc*)malloc(sizeof(GraphicsPipelineDesc));
    // A vertex pipeline, then one drawn as rectangle lists, then a mesh pipeline.
    for (u32 kind = 0; kind < 3; kind++) {
        bool rect = kind == 1, mesh = kind == 2;
        PipelineOutputs o = outputs(rect);
        D3D12_SHADER_BYTECODE gs = {gs_code, sizeof(gs_code)};
        memset(title, 0xCC, sizeof(*title)); // whatever the stack held
        CHECK(graphics_pipeline_describe(fixed, o, mesh, signature, vs, &ps, rect ? &gs : nullptr, title));
        memset(helper, 0x33, sizeof(*helper));
        WarmList list = {};
        bool described = helper_description(list_path, fixed, o, mesh, signature, vs, ps,
                                            rect ? gs_code : nullptr, rect ? (u32)sizeof(gs_code) : 0,
                                            helper, &list);
        CHECK(described);
        if (described)
            CHECK(same_description(*title, *helper));
        warm_list_free(&list);
        if (!mesh) {
            CHECK(title->vertex.InputLayout.NumElements == 2 && title->elements[1].SemanticIndex == 2 &&
                  title->elements[1].InstanceDataStepRate == 0 &&
                  title->vertex.VS.pShaderBytecode == vs_code);
            CHECK((title->vertex.GS.BytecodeLength != 0) == rect);
            // The fixed state is read field by field: the garbage in its padding doesn't reach the
            // description, nor do color factors in alpha slots.
            CHECK(title->vertex.BlendState.RenderTarget[0].SrcBlendAlpha == D3D12_BLEND_SRC_ALPHA);
            const u8* mask_end =
                (const u8*)&title->vertex.BlendState.RenderTarget[0].RenderTargetWriteMask + 1;
            CHECK(mask_end[0] == 0 && mask_end[1] == 0 && mask_end[2] == 0);
        } else {
            CHECK(title->stream.ms.type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS &&
                  title->stream.ms.value.pShaderBytecode == vs_code &&
                  title->stream.samples.type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC);
        }
    }
    // A rectangle list pipeline without its geometry shader can't be described.
    CHECK(!graphics_pipeline_describe(fixed, outputs(true), false, signature, vs, &ps, nullptr, title));

    // Ignored D3D12 fixed-state fields must canonicalize identically to avoid duplicate PSO permutations.
    {
        PipelineFixedState a = fixed, b = fixed;
        a.blend.IndependentBlendEnable = FALSE;
        b.blend.IndependentBlendEnable = FALSE;
        a.blend.RenderTarget[0].BlendEnable = FALSE;
        b.blend.RenderTarget[0].BlendEnable = FALSE;
        a.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_COLOR;
        b.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_DEST_ALPHA;
        a.blend.RenderTarget[0].LogicOpEnable = FALSE;
        b.blend.RenderTarget[0].LogicOpEnable = FALSE;
        a.blend.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_XOR;
        b.blend.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_NAND;
        a.blend.RenderTarget[3].RenderTargetWriteMask = 0x1;
        b.blend.RenderTarget[3].RenderTargetWriteMask = 0xE;
        a.depth_stencil.DepthEnable = FALSE;
        b.depth_stencil.DepthEnable = FALSE;
        a.depth_stencil.DepthFunc = D3D12_COMPARISON_FUNC_GREATER;
        b.depth_stencil.DepthFunc = D3D12_COMPARISON_FUNC_NEVER;
        a.depth_stencil.StencilEnable = FALSE;
        b.depth_stencil.StencilEnable = FALSE;
        a.depth_stencil.StencilReadMask = 0x12;
        b.depth_stencil.StencilReadMask = 0xEE;
        PipelineFixedState na, nb;
        pipeline_fixed_normalize(a, &na);
        pipeline_fixed_normalize(b, &nb);
        CHECK(memcmp(&na, &nb, sizeof(na)) == 0);
        CHECK(pipeline_fixed_hash(na, 0xcbf29ce484222325ull) ==
              pipeline_fixed_hash(nb, 0xcbf29ce484222325ull));
    }

    free(title);
    free(helper);
    graphics_pipeline_init(nullptr);
    if (device)
        device->Release();
    printf("graphics pipeline: the warm-up's descriptions are the title's, byte for byte%s\n",
           device ? "" : " (no device: format support not asked)");
}
