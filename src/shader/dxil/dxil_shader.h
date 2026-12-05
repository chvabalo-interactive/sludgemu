// What a DXIL shader declares about itself, in one description.
//
// The runtime and the validator cross-check several encodings of the same facts: the module's shader
// flags and the SFI0 part, the dx.resources metadata and the PSV0 bind list (which the release runtime
// checks against the root signature), the signature metadata and the ISG1/OSG1/PSG1 parts and the PSV0
// signature tables. A mismatch is undefined behaviour in release builds (nothing checks), so all of them
// are generated from one DxilShaderDesc: dxil_shader_metadata writes the module side, dxil_container.h
// the container side.
//
// Numbering follows DXIL (DxilConstants.h / DXIL.rst in the DirectXShaderCompiler repository).

#pragma once

#include "common/types.h"
#include "shader/dxil/dxil_module.h"

enum DxilShaderKind : u8 {
    DXIL_SHADER_PIXEL = 0,
    DXIL_SHADER_VERTEX = 1,
    DXIL_SHADER_GEOMETRY = 2,
    DXIL_SHADER_HULL = 3,
    DXIL_SHADER_DOMAIN = 4,
    DXIL_SHADER_COMPUTE = 5,
    DXIL_SHADER_MESH = 13,
    DXIL_SHADER_AMPLIFICATION = 14,
};

enum DxilResourceClass : u8 {
    DXIL_CLASS_SRV = 0,
    DXIL_CLASS_UAV = 1,
    DXIL_CLASS_CBV = 2,
    DXIL_CLASS_SAMPLER = 3,
};

enum DxilResourceKind : u8 {
    DXIL_KIND_INVALID = 0,
    DXIL_KIND_TEXTURE1D = 1,
    DXIL_KIND_TEXTURE2D = 2,
    DXIL_KIND_TEXTURE2DMS = 3,
    DXIL_KIND_TEXTURE3D = 4,
    DXIL_KIND_TEXTURECUBE = 5,
    DXIL_KIND_TEXTURE1DARRAY = 6,
    DXIL_KIND_TEXTURE2DARRAY = 7,
    DXIL_KIND_TEXTURE2DMSARRAY = 8,
    DXIL_KIND_TEXTURECUBEARRAY = 9,
    DXIL_KIND_TYPED_BUFFER = 10,
    DXIL_KIND_RAW_BUFFER = 11,
    DXIL_KIND_STRUCTURED_BUFFER = 12,
    DXIL_KIND_CBUFFER = 13,
    DXIL_KIND_SAMPLER = 14,
    DXIL_KIND_TBUFFER = 15,
    DXIL_KIND_RT_ACCELERATION_STRUCTURE = 16,
};

// Component types of typed resources and signature elements.
enum DxilComponentType : u8 {
    DXIL_COMP_INVALID = 0,
    DXIL_COMP_I1 = 1,
    DXIL_COMP_I16 = 2,
    DXIL_COMP_U16 = 3,
    DXIL_COMP_I32 = 4,
    DXIL_COMP_U32 = 5,
    DXIL_COMP_I64 = 6,
    DXIL_COMP_U64 = 7,
    DXIL_COMP_F16 = 8,
    DXIL_COMP_F32 = 9,
    DXIL_COMP_F64 = 10,
    DXIL_COMP_SNORM_F16 = 11,
    DXIL_COMP_UNORM_F16 = 12,
    DXIL_COMP_SNORM_F32 = 13,
    DXIL_COMP_UNORM_F32 = 14,
    DXIL_COMP_SNORM_F64 = 15,
    DXIL_COMP_UNORM_F64 = 16,
};

// Signature element semantics (system values); ARBITRARY for user semantics.
enum DxilSemanticKind : u8 {
    DXIL_SEM_ARBITRARY = 0,
    DXIL_SEM_VERTEX_ID = 1,
    DXIL_SEM_INSTANCE_ID = 2,
    DXIL_SEM_POSITION = 3,
    DXIL_SEM_RENDER_TARGET_ARRAY_INDEX = 4,
    DXIL_SEM_VIEWPORT_ARRAY_INDEX = 5,
    DXIL_SEM_CLIP_DISTANCE = 6,
    DXIL_SEM_CULL_DISTANCE = 7,
    DXIL_SEM_PRIMITIVE_ID = 10,
    DXIL_SEM_SAMPLE_INDEX = 12,
    DXIL_SEM_IS_FRONT_FACE = 13,
    DXIL_SEM_COVERAGE = 14,
    DXIL_SEM_INNER_COVERAGE = 15,
    DXIL_SEM_TARGET = 16,
    DXIL_SEM_DEPTH = 17,
    DXIL_SEM_DEPTH_LESS_EQUAL = 18,
    DXIL_SEM_DEPTH_GREATER_EQUAL = 19,
    DXIL_SEM_STENCIL_REF = 20,
    DXIL_SEM_VIEW_ID = 27,
    DXIL_SEM_BARYCENTRICS = 28,
    DXIL_SEM_SHADING_RATE = 29,
    DXIL_SEM_CULL_PRIMITIVE = 30,
};

enum DxilInterpolation : u8 {
    DXIL_INTERP_UNDEFINED = 0, // vertex inputs, outputs of non-rasterized data, pixel outputs
    DXIL_INTERP_CONSTANT = 1,
    DXIL_INTERP_LINEAR = 2,
    DXIL_INTERP_LINEAR_CENTROID = 3,
    DXIL_INTERP_LINEAR_NOPERSPECTIVE = 4, // what SV_Position always uses
    DXIL_INTERP_LINEAR_NOPERSPECTIVE_CENTROID = 5,
    DXIL_INTERP_LINEAR_SAMPLE = 6,
    DXIL_INTERP_LINEAR_NOPERSPECTIVE_SAMPLE = 7,
};

// Module shader flags (the i64 under tag 0 of the entry point's properties; DXIL.rst "Shader Flags").
// They must be exactly what the module uses; the validator recomputes them.
#define DXIL_FLAG_DISABLE_OPTIMIZATIONS   (1ull << 0)
#define DXIL_FLAG_DOUBLES                 (1ull << 2)
#define DXIL_FLAG_EARLY_DEPTH_STENCIL     (1ull << 3)
#define DXIL_FLAG_RAW_STRUCTURED_BUFFERS  (1ull << 4) // a raw/structured buffer in dx.resources
#define DXIL_FLAG_LOW_PRECISION           (1ull << 5)
#define DXIL_FLAG_DOUBLE_EXTENSIONS       (1ull << 6)
#define DXIL_FLAG_SHADER_EXTENSIONS_11_1  (1ull << 7)
#define DXIL_FLAG_VIEWPORT_RT_INDEX       (1ull << 9)
#define DXIL_FLAG_INNER_COVERAGE          (1ull << 10)
#define DXIL_FLAG_STENCIL_REF             (1ull << 11)
#define DXIL_FLAG_TILED_RESOURCES         (1ull << 12)
#define DXIL_FLAG_TYPED_UAV_LOAD_FORMATS  (1ull << 13)
#define DXIL_FLAG_64_UAVS                 (1ull << 15)
#define DXIL_FLAG_UAVS_EVERY_STAGE        (1ull << 16)
#define DXIL_FLAG_CS4_RAW_STRUCTURED      (1ull << 17)
#define DXIL_FLAG_ROVS                    (1ull << 18)
#define DXIL_FLAG_WAVE_OPS                (1ull << 19)
#define DXIL_FLAG_INT64                   (1ull << 20)
#define DXIL_FLAG_VIEW_ID                 (1ull << 21)
#define DXIL_FLAG_BARYCENTRICS            (1ull << 22)
#define DXIL_FLAG_NATIVE_LOW_PRECISION    (1ull << 23)
#define DXIL_FLAG_SHADING_RATE            (1ull << 24)
#define DXIL_FLAG_RAYTRACING_1_1          (1ull << 25)
#define DXIL_FLAG_SAMPLER_FEEDBACK        (1ull << 26)
#define DXIL_FLAG_ATOMIC64_TYPED          (1ull << 27)
#define DXIL_FLAG_ATOMIC64_GROUPSHARED    (1ull << 28)
#define DXIL_FLAG_DERIVATIVES_IN_MESH     (1ull << 29)
#define DXIL_FLAG_RESOURCE_HEAP           (1ull << 30) // createHandleFromHeap on the resource heap
#define DXIL_FLAG_SAMPLER_HEAP            (1ull << 31) // createHandleFromHeap on the sampler heap
#define DXIL_FLAG_ATOMIC64_HEAP           (1ull << 32)
#define DXIL_FLAG_ADVANCED_TEXTURE_OPS    (1ull << 34)
#define DXIL_FLAG_WRITEABLE_MSAA          (1ull << 35)
#define DXIL_FLAG_SAMPLECMP_GRADIENT_BIAS (1ull << 37)
#define DXIL_FLAG_EXTENDED_COMMAND_INFO   (1ull << 38)

// A resource: a root-bound one (declared in dx.resources and PSV0) or the shape of a heap view (for
// its annotateHandle properties only).
struct DxilResource {
    DxilResourceClass resource_class;
    DxilResourceKind kind;
    DxilComponentType component_type; // typed buffers and textures
    u8 component_count;               // typed: 1-4 (annotation only)
    u8 sample_count;                  // multisampled textures
    bool globally_coherent;           // UAVs
    bool has_counter;                 // structured UAVs
    bool rasterizer_ordered;          // UAVs
    bool comparison;                  // samplers
    u32 space;
    u32 lower_bound;
    u32 count; // registers in the range; 0xFFFFFFFF = unbounded
    u32 size;  // CBV: bytes; structured buffers: element stride
};

// start_row of an element that is in the signature but takes no register: DXIL's "not packed" and
// "shadow" system values (pixel shader SV_Depth*, SV_StencilRef and SV_Coverage outputs, SV_SampleIndex
// and SV_Barycentrics inputs, the mesh SV_CullPrimitive output). Its start_col must be 0. System values
// DXIL keeps out of signatures entirely (SV_Coverage/SV_InnerCoverage inputs, SV_ViewID, thread ids)
// are not elements at all: their dx.ops read them.
#define DXIL_SIG_UNALLOCATED 0xFF

struct DxilSigElement {
    const char* name;   // "SV_Position", "TEXCOORD", ...
    u32 semantic_index; // of the first row; further rows count up
    DxilSemanticKind kind;
    DxilComponentType component_type;
    DxilInterpolation interpolation;
    u8 rows;
    u8 cols;
    u8 start_row; // or DXIL_SIG_UNALLOCATED
    u8 start_col;
    u8 used_mask; // components (bit 0 = first column) read (inputs) or written (outputs); 0 = all,
                  // DXIL_SIG_USED_NONE = none
};

// DxilSigElement::used_mask of an element no component of which is used (an input the program never reads,
// declared to keep its place): DXC leaves out its usage mask property then.
#define DXIL_SIG_USED_NONE 0x10

struct DxilSignature {
    const DxilSigElement* elements;
    u32 count;
};

struct DxilShaderDesc {
    DxilShaderKind kind;
    u32 sm_minor;           // shader model 6.x (6 for the SM 6.6 features the translator needs)
    u64 flags;              // DXIL_FLAG_*
    const char* entry_name; // nullptr = "main"
    // Compute, mesh, amplification.
    u32 numthreads[3];
    u32 wave_size;                 // compute only: [WaveSize(n)], 0 = none
    bool wave_ops_include_helper_lanes; // pixel only, shader model 6.7 on: [WaveOpsIncludeHelperLanes]
    const DxilResource* resources; // root-bound resources, any order (ids count per class in this order)
    u32 resource_count;
    DxilSignature inputs;
    DxilSignature outputs;
    DxilSignature primitives; // mesh per-primitive outputs (PSG1)
    // Mesh.
    u32 max_vertices;
    u32 max_primitives;
    u32 mesh_topology; // 1 = lines, 2 = triangles
    u32 payload_bytes;
};

// The SFI0 feature bits (D3D_SHADER_REQUIRES_*) implied by module shader flags.
u64 dxil_feature_info(u64 flags);

// Writes dx.version, dx.valver, dx.shaderModel, dx.resources and dx.entryPoints for `entry` (the
// function definition). Call once per module (dxil_build_shader does), before or after building the
// function. False with dxil_module_error on an inconsistent description.
bool dxil_shader_metadata(DxilModule* m, DxilValue entry, const DxilShaderDesc& desc);

// Constants for handle creation: %dx.types.ResBind {lower, upper, space, class} of a root-bound
// resource (createHandleFromBinding), and %dx.types.ResourceProperties of any resource
// (annotateHandle, also for heap handles).
DxilValue dxil_resource_bind(DxilModule* m, const DxilResource& r);
DxilValue dxil_resource_properties(DxilModule* m, const DxilResource& r);
// The same constants as raw field values, for builders that make them elsewhere (the IR's
// ir_const_struct): ResBind {lower, upper, space, class}, ResourceProperties {dword 0, dword 1}.
void dxil_resource_bind_fields(const DxilResource& r, u32 fields[4]);
void dxil_resource_properties_fields(const DxilResource& r, u32 fields[2]);

// The validator version our modules declare (dx.valver). It selects the rules the validator applies and
// the PSV0 version (3 for 1.8); dx.version and the program header follow the shader model (1.x for 6.x).
#define DXIL_VALIDATOR_MAJOR 1
#define DXIL_VALIDATOR_MINOR 8
