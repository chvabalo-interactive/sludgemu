// Desktop graphics pipeline descriptions: how a translated console graphics pipeline (its programs, its
// fixed-function state, the formats a draw renders to) becomes the description of a desktop pipeline.
//
// Two processes make these pipelines: the title's (hle/d3d12/pipeline_state.cpp, when draws need them) and
// the warm-up's helpers (gpu/warm_pool.h, before the title starts, to fill the pipeline store). Drivers
// take a kept pipeline (gpu/pipeline_store.h) only for a description that is the same, so both build it
// here, from the same inputs: the fixed state is read field by field into zeroed structures (titles'
// descriptions carry their padding as it was), and the desktop rules applied per set of formats
// (desktop_blend) ask the device the same questions in either process.

#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"
#include "gpu/pipeline_store.h"
#include "gpu/shader_cache.h"
#include "shader/translate.h"

// The output formats a draw renders to: desktop pipelines are made per set.
struct PipelineOutputs {
    u8 render_target_formats[8];
    u8 render_target_count;
    u8 depth_format;
    u8 sample_count;
    u8 rect_list; // drawn as console rectangle lists (geometry shader expansion)
    // OMSetSampleMaskX replaces the pipeline's sample mask with `sample_mask`. Set only where the two
    // differ in the targets' samples, so the default (0) stays the pipeline's own mask.
    u8 sample_mask_override;
    u8 unused; // 0: keys are compared byte by byte
    u16 sample_mask;
};

// Fixed-function state of a graphics pipeline, decoded from its registers or set by deriving.
struct PipelineFixedState {
    D3D12_BLEND_DESC blend;
    D3D12_RASTERIZER_DESC rasterizer;
    D3D12_DEPTH_STENCIL_DESC depth_stencil;
    u32 sample_mask;
    D3D12_PRIMITIVE_TOPOLOGY_TYPE topology_type;
    D3D12_INDEX_BUFFER_STRIP_CUT_VALUE strip_cut;
    u8 element_count;
    VertexElement elements[SHADER_MAX_VERTEX_ELEMENTS];
    bool element_per_instance[SHADER_MAX_VERTEX_ELEMENTS];
    u32 element_step_rate[SHADER_MAX_VERTEX_ELEMENTS];
};

// A pipeline state stream subobject: its type, then its description, the next one pointer aligned.
template <D3D12_PIPELINE_STATE_SUBOBJECT_TYPE Type, typename T> struct alignas(void*) StreamPart {
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
    T value;
};

// Mesh pipelines take no input layout. The mesh shader says what it outputs, but the topology type is
// stated anyway: the runtime fills it in from the shader at creation and compares cached blobs (pipeline
// store) with the description as given, so without it every mesh pipeline's blob "doesn't match".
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
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE> topology;
};

// A desktop graphics pipeline's description: a vertex pipeline's, or a mesh pipeline's stream. Holds
// pointers into itself (the input layout) and to what it was described from (programs, root signature):
// used in place while those live, never copied.
struct GraphicsPipelineDesc {
    bool mesh;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC vertex;
    D3D12_INPUT_ELEMENT_DESC elements[SHADER_MAX_VERTEX_ELEMENTS];
    MeshPipelineStream stream;
};

// Asks `device` what descriptions depend on (logic operations, the blend constant's alpha as a factor,
// what each render target format allows), and keeps it for making mesh pipelines. Once per process,
// before anything else here.
void graphics_pipeline_init(ID3D12Device* device);

// `in` field by field, everything else zero: what descriptions and the pipeline book are made from.
void pipeline_fixed_normalize(const PipelineFixedState& in, PipelineFixedState* out);

// Describes the desktop pipeline of a console graphics pipeline drawn to `outputs`: `first` the vertex
// (or, `mesh`, the mesh) program, `pixel` the pixel program (nullptr: none), `rect_gs` the rectangle list
// geometry shader for its vertex program (shader_rect_list_gs; needed when `outputs.rect_list` is set on
// a vertex pipeline, else ignored). False only when that geometry shader is missing.
bool graphics_pipeline_describe(const PipelineFixedState& fixed, const PipelineOutputs& outputs, bool mesh,
                                ID3D12RootSignature* signature, const ShaderBinary& first,
                                const ShaderBinary* pixel, const D3D12_SHADER_BYTECODE* rect_gs,
                                GraphicsPipelineDesc* out);

// Makes the described pipeline on the device given to graphics_pipeline_init, through the pipeline store
// (gpu/pipeline_store.h) under `key` (book_recipe_id; 0: compiled, not kept). `origin` says how.
HRESULT graphics_pipeline_create(const GraphicsPipelineDesc& desc, u64 key, ID3D12PipelineState** out,
                                 PipelineOrigin* origin);

// False once the current device's driver refuses a mesh pipeline's cached blob with E_INVALIDARG.
bool graphics_pipeline_mesh_cached();
