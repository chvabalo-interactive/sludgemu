#include "shader/dxil/dxil_shader.h"

#include <stdio.h>

// Entry point property tags (DxilConstants.h kDxil*Tag).
enum PropertyTag : u32 {
    TAG_SHADER_FLAGS = 0,
    TAG_NUM_THREADS = 4,
    TAG_MS_STATE = 9,
    TAG_AS_STATE = 10,
    TAG_WAVE_SIZE = 11,
};

// Signature element / resource extra property tags.
#define TAG_USAGE_MASK         3 // kDxilSignatureElementUsageCompMaskTag
#define TAG_TYPED_ELEMENT_TYPE 0 // kDxilTypedBufferElementTypeTag
#define TAG_STRUCTURED_STRIDE  1 // kDxilStructuredBufferElementStrideTag

u64 dxil_feature_info(u64 flags) {
    // Shader flag bit -> SFI0 bit, as DXC projects them (ShaderFlags::GetFeatureInfo).
    static const struct {
        u64 flag, feature;
    } k_map[] = {
        {DXIL_FLAG_DOUBLES, 0x1},
        {DXIL_FLAG_CS4_RAW_STRUCTURED, 0x2},
        {DXIL_FLAG_UAVS_EVERY_STAGE, 0x4},
        {DXIL_FLAG_64_UAVS, 0x8},
        {DXIL_FLAG_DOUBLE_EXTENSIONS, 0x20},
        {DXIL_FLAG_SHADER_EXTENSIONS_11_1, 0x40},
        {DXIL_FLAG_TILED_RESOURCES, 0x100},
        {DXIL_FLAG_STENCIL_REF, 0x200},
        {DXIL_FLAG_INNER_COVERAGE, 0x400},
        {DXIL_FLAG_TYPED_UAV_LOAD_FORMATS, 0x800},
        {DXIL_FLAG_ROVS, 0x1000},
        {DXIL_FLAG_VIEWPORT_RT_INDEX, 0x2000},
        {DXIL_FLAG_WAVE_OPS, 0x4000},
        {DXIL_FLAG_INT64, 0x8000},
        {DXIL_FLAG_VIEW_ID, 0x10000},
        {DXIL_FLAG_BARYCENTRICS, 0x20000},
        {DXIL_FLAG_SHADING_RATE, 0x80000},
        {DXIL_FLAG_RAYTRACING_1_1, 0x100000},
        {DXIL_FLAG_SAMPLER_FEEDBACK, 0x200000},
        {DXIL_FLAG_ATOMIC64_TYPED, 0x400000},
        {DXIL_FLAG_ATOMIC64_GROUPSHARED, 0x800000},
        {DXIL_FLAG_DERIVATIVES_IN_MESH, 0x1000000},
        {DXIL_FLAG_RESOURCE_HEAP, 0x2000000},
        {DXIL_FLAG_SAMPLER_HEAP, 0x4000000},
        {DXIL_FLAG_ATOMIC64_HEAP, 0x10000000},
        {DXIL_FLAG_ADVANCED_TEXTURE_OPS, 0x20000000},
        {DXIL_FLAG_WRITEABLE_MSAA, 0x40000000},
        {DXIL_FLAG_SAMPLECMP_GRADIENT_BIAS, 0x80000000ull},
        {DXIL_FLAG_EXTENDED_COMMAND_INFO, 0x100000000ull},
    };
    u64 features = 0;
    for (u32 i = 0; i < ARRAY_COUNT(k_map); i++)
        if (flags & k_map[i].flag)
            features |= k_map[i].feature;
    // Low precision means native 16-bit types when enabled, minimum precision otherwise.
    if (flags & DXIL_FLAG_LOW_PRECISION)
        features |= (flags & DXIL_FLAG_NATIVE_LOW_PRECISION) ? 0x40000 : 0x10;
    return features;
}

static u32 range_upper(const DxilResource& r) {
    return r.count == 0xFFFFFFFFu ? 0xFFFFFFFFu : r.lower_bound + r.count - 1;
}

void dxil_resource_bind_fields(const DxilResource& r, u32 fields[4]) {
    fields[0] = r.lower_bound;
    fields[1] = range_upper(r);
    fields[2] = r.space;
    fields[3] = r.resource_class;
}

void dxil_resource_properties_fields(const DxilResource& r, u32 fields[2]) {
    // Dword 0: kind (byte 0), then BaseAlignLog2:4 (0 = unknown), IsUAV, IsROV, IsGloballyCoherent,
    // SamplerCmpOrHasCounter. Dword 1: typed {comp type, comp count, samples}, stride or cbuffer size.
    u32 d0 = r.kind;
    if (r.resource_class == DXIL_CLASS_UAV)
        d0 |= 1u << 12;
    if (r.rasterizer_ordered)
        d0 |= 1u << 13;
    if (r.globally_coherent)
        d0 |= 1u << 14;
    if ((r.kind == DXIL_KIND_SAMPLER && r.comparison) ||
        (r.kind == DXIL_KIND_STRUCTURED_BUFFER && r.has_counter))
        d0 |= 1u << 15;
    u32 d1 = 0;
    switch (r.kind) {
    case DXIL_KIND_STRUCTURED_BUFFER:
    case DXIL_KIND_CBUFFER:
        d1 = r.size;
        break;
    case DXIL_KIND_RAW_BUFFER:
    case DXIL_KIND_SAMPLER:
    case DXIL_KIND_RT_ACCELERATION_STRUCTURE:
    case DXIL_KIND_INVALID:
        break;
    default: // typed buffers and textures
        d1 = r.component_type | (u32)r.component_count << 8 | (u32)r.sample_count << 16;
        break;
    }
    fields[0] = d0;
    fields[1] = d1;
}

DxilValue dxil_resource_bind(DxilModule* m, const DxilResource& r) {
    u32 f[4];
    dxil_resource_bind_fields(r, f);
    DxilValue fields[4] = {dxil_const_i32(m, f[0]), dxil_const_i32(m, f[1]), dxil_const_i32(m, f[2]),
                           dxil_const_i8(m, (u8)f[3])};
    return dxil_const_aggregate(m, dxil_type_named(m, DXIL_TYPE_RESBIND), fields, 4);
}

DxilValue dxil_resource_properties(DxilModule* m, const DxilResource& r) {
    u32 f[2];
    dxil_resource_properties_fields(r, f);
    DxilValue fields[2] = {dxil_const_i32(m, f[0]), dxil_const_i32(m, f[1])};
    return dxil_const_aggregate(m, dxil_type_named(m, DXIL_TYPE_RESPROPS), fields, 2);
}

// The `%T* undef` every dx.resources record names as its global symbol. Only its type matters; these
// follow DXC's names where they are plain structs.
static DxilValue resource_symbol(DxilModule* m, const DxilResource& r) {
    DxilType i32 = dxil_type_int(m, 32);
    DxilType member = i32;
    char name[64];
    bool uav = r.resource_class == DXIL_CLASS_UAV;
    switch (r.kind) {
    case DXIL_KIND_RAW_BUFFER:
        snprintf(name, sizeof(name), uav ? "struct.RWByteAddressBuffer" : "struct.ByteAddressBuffer");
        break;
    case DXIL_KIND_STRUCTURED_BUFFER:
        member = dxil_type_array(m, i32, r.size / 4 ? r.size / 4 : 1);
        snprintf(name, sizeof(name), "struct.%sStructuredBuffer.%u", uav ? "RW" : "", r.size);
        break;
    case DXIL_KIND_CBUFFER:
        member = dxil_type_array(m, i32, r.size / 4 ? r.size / 4 : 1);
        snprintf(name, sizeof(name), "dx.types.cbuffer.%u", r.size);
        break;
    case DXIL_KIND_SAMPLER:
        snprintf(name, sizeof(name), r.comparison ? "struct.SamplerComparisonState" : "struct.SamplerState");
        break;
    case DXIL_KIND_RT_ACCELERATION_STRUCTURE:
        snprintf(name, sizeof(name), "struct.RaytracingAccelerationStructure");
        break;
    default: { // typed: one element of the component type
        bool is_float = r.component_type >= DXIL_COMP_F16;
        bool wide = r.component_type == DXIL_COMP_F64 || r.component_type == DXIL_COMP_I64 ||
                    r.component_type == DXIL_COMP_U64;
        member = is_float ? dxil_type_float(m, wide ? 64 : 32) : dxil_type_int(m, wide ? 64 : 32);
        snprintf(name, sizeof(name), "struct.%s.%u.%u", uav ? "RWTyped" : "Typed", r.kind, r.component_type);
        break;
    }
    }
    DxilType t = dxil_type_struct(m, name, &member, 1);
    return dxil_const_undef(m, dxil_type_pointer(m, t, 0));
}

static DxilMd resource_record(DxilModule* m, const DxilResource& r, u32 id) {
    DxilMd ops[11];
    u32 n = 0;
    ops[n++] = dxil_md_i32(m, id);
    ops[n++] = dxil_md_value(m, resource_symbol(m, r));
    ops[n++] = dxil_md_string(m, "");
    ops[n++] = dxil_md_i32(m, r.space);
    ops[n++] = dxil_md_i32(m, r.lower_bound);
    ops[n++] = dxil_md_i32(m, r.count);
    DxilMd extra = DXIL_MD_NULL;
    bool typed = r.kind != DXIL_KIND_RAW_BUFFER && r.kind != DXIL_KIND_STRUCTURED_BUFFER &&
                 r.kind != DXIL_KIND_RT_ACCELERATION_STRUCTURE;
    if (r.kind == DXIL_KIND_STRUCTURED_BUFFER) {
        DxilMd e[2] = {dxil_md_i32(m, TAG_STRUCTURED_STRIDE), dxil_md_i32(m, r.size)};
        extra = dxil_md_node(m, e, 2);
    } else if (typed && r.component_type != DXIL_COMP_INVALID) {
        DxilMd e[2] = {dxil_md_i32(m, TAG_TYPED_ELEMENT_TYPE), dxil_md_i32(m, r.component_type)};
        extra = dxil_md_node(m, e, 2);
    }
    switch (r.resource_class) {
    case DXIL_CLASS_SRV:
        ops[n++] = dxil_md_i32(m, r.kind);
        ops[n++] = dxil_md_i32(m, r.sample_count);
        ops[n++] = extra;
        break;
    case DXIL_CLASS_UAV:
        ops[n++] = dxil_md_i32(m, r.kind);
        ops[n++] = dxil_md_i1(m, r.globally_coherent);
        ops[n++] = dxil_md_i1(m, r.has_counter);
        ops[n++] = dxil_md_i1(m, r.rasterizer_ordered);
        ops[n++] = extra;
        break;
    case DXIL_CLASS_CBV:
        ops[n++] = dxil_md_i32(m, r.size);
        ops[n++] = DXIL_MD_NULL;
        break;
    case DXIL_CLASS_SAMPLER:
        ops[n++] = dxil_md_i32(m, r.comparison ? 1 : 0);
        ops[n++] = DXIL_MD_NULL;
        break;
    }
    return dxil_md_node(m, ops, n);
}

// !{srvs, uavs, cbvs, samplers}, or null without root-bound resources.
static DxilMd resources_node(DxilModule* m, const DxilShaderDesc& d) {
    if (d.resource_count == 0)
        return DXIL_MD_NULL;
    DxilMd lists[4] = {};
    for (u32 c = 0; c < 4; c++) {
        DxilMd records[64];
        u32 n = 0;
        for (u32 i = 0; i < d.resource_count; i++) {
            if (d.resources[i].resource_class != c)
                continue;
            if (n == ARRAY_COUNT(records)) {
                dxil_module_fail(m, "more than %u root-bound resources of class %u", n, c);
                return DXIL_MD_NULL;
            }
            records[n] = resource_record(m, d.resources[i], n);
            n++;
        }
        if (n)
            lists[c] = dxil_md_node(m, records, n);
    }
    return dxil_md_node(m, lists, 4);
}

static DxilMd signature_node(DxilModule* m, const DxilSignature& s) {
    if (s.count == 0)
        return DXIL_MD_NULL;
    DxilMd elements[64]; // dxil_shader_metadata checks the count
    for (u32 i = 0; i < s.count; i++) {
        const DxilSigElement& e = s.elements[i];
        DxilMd indices[32];
        u32 rows = e.rows ? e.rows : 1;
        bool allocated = e.start_row != DXIL_SIG_UNALLOCATED;
        if (rows > ARRAY_COUNT(indices) || e.cols == 0 || e.cols > 4 || (!allocated && e.start_col != 0)) {
            dxil_module_fail(m, "signature element %s: %u rows, %u columns, start column %u", e.name, rows,
                             e.cols, e.start_col);
            return DXIL_MD_NULL;
        }
        for (u32 r = 0; r < rows; r++)
            indices[r] = dxil_md_i32(m, e.semantic_index + r);
        u8 full = (u8)((1u << e.cols) - 1);
        u8 used = e.used_mask ? e.used_mask : full;
        DxilMd usage[2] = {dxil_md_i32(m, TAG_USAGE_MASK), dxil_md_i32(m, used)};
        // No usage mask property at all for an element nothing uses (as DXC writes it).
        DxilMd properties = e.used_mask == DXIL_SIG_USED_NONE ? DXIL_MD_NULL : dxil_md_node(m, usage, 2);
        // Unallocated elements have start row and column -1.
        u32 start_row = allocated ? e.start_row : 0xFFFFFFFFu;
        u8 start_col = allocated ? e.start_col : 0xFF;
        DxilMd ops[11] = {
            dxil_md_i32(m, i),
            dxil_md_string(m, e.name),
            dxil_md_i8(m, e.component_type),
            dxil_md_i8(m, e.kind),
            dxil_md_node(m, indices, rows),
            dxil_md_i8(m, e.interpolation),
            dxil_md_i32(m, rows),
            dxil_md_i8(m, e.cols),
            dxil_md_i32(m, start_row),
            dxil_md_i8(m, start_col),
            properties,
        };
        elements[i] = dxil_md_node(m, ops, 11);
    }
    return dxil_md_node(m, elements, s.count);
}

static DxilMd threads_node(DxilModule* m, const DxilShaderDesc& d) {
    DxilMd t[3] = {dxil_md_i32(m, d.numthreads[0]), dxil_md_i32(m, d.numthreads[1]),
                   dxil_md_i32(m, d.numthreads[2])};
    return dxil_md_node(m, t, 3);
}

bool dxil_shader_metadata(DxilModule* m, DxilValue entry, const DxilShaderDesc& d) {
    static const char* const k_stage_names[] = {"ps", "vs", "gs", "hs", "ds", "cs", "",  "",
                                                "",   "",   "",   "",   "",   "ms", "as"};
    if (d.kind >= ARRAY_COUNT(k_stage_names) || !k_stage_names[d.kind][0]) {
        dxil_module_fail(m, "unsupported shader kind %u", d.kind);
        return false;
    }
    if (d.inputs.count > 64 || d.outputs.count > 64 || d.primitives.count > 64) {
        dxil_module_fail(m, "more than 64 signature elements");
        return false;
    }
    dxil_module_set_native_16bit(m, (d.flags & DXIL_FLAG_NATIVE_LOW_PRECISION) != 0);
    // Emit !llvm.ident as DXC does: AMD's D3D12 shader compiler (amdxc64.dll) looks up
    // "llvm.ident" without checking for null when testing for dxbc2dxil shaders.
    DxilMd ident_str = dxil_md_string(m, "sludgemu");
    DxilMd ident = dxil_md_node(m, &ident_str, 1);
    dxil_md_named(m, "llvm.ident", &ident, 1);
    DxilMd version[2] = {dxil_md_i32(m, 1), dxil_md_i32(m, d.sm_minor)};
    DxilMd v = dxil_md_node(m, version, 2);
    dxil_md_named(m, "dx.version", &v, 1);
    DxilMd valver[2] = {dxil_md_i32(m, DXIL_VALIDATOR_MAJOR), dxil_md_i32(m, DXIL_VALIDATOR_MINOR)};
    DxilMd vv = dxil_md_node(m, valver, 2);
    dxil_md_named(m, "dx.valver", &vv, 1);
    DxilMd model[3] = {dxil_md_string(m, k_stage_names[d.kind]), dxil_md_i32(m, 6),
                       dxil_md_i32(m, d.sm_minor)};
    DxilMd sm = dxil_md_node(m, model, 3);
    dxil_md_named(m, "dx.shaderModel", &sm, 1);

    DxilMd resources = resources_node(m, d);
    if (resources != DXIL_MD_NULL)
        dxil_md_named(m, "dx.resources", &resources, 1);

    DxilMd signatures = DXIL_MD_NULL;
    if (d.inputs.count || d.outputs.count || d.primitives.count) {
        DxilMd sigs[3] = {signature_node(m, d.inputs), signature_node(m, d.outputs),
                          signature_node(m, d.primitives)};
        signatures = dxil_md_node(m, sigs, 3);
    }

    DxilMd props[8];
    u32 n = 0;
    if (d.flags) {
        props[n++] = dxil_md_i32(m, TAG_SHADER_FLAGS);
        props[n++] = dxil_md_i64(m, d.flags);
    }
    if (d.kind == DXIL_SHADER_COMPUTE) {
        props[n++] = dxil_md_i32(m, TAG_NUM_THREADS);
        props[n++] = threads_node(m, d);
        if (d.wave_size) {
            DxilMd w = dxil_md_i32(m, d.wave_size);
            props[n++] = dxil_md_i32(m, TAG_WAVE_SIZE);
            props[n++] = dxil_md_node(m, &w, 1);
        }
    } else if (d.kind == DXIL_SHADER_MESH) {
        DxilMd state[5] = {threads_node(m, d), dxil_md_i32(m, d.max_vertices),
                           dxil_md_i32(m, d.max_primitives), dxil_md_i32(m, d.mesh_topology),
                           dxil_md_i32(m, d.payload_bytes)};
        props[n++] = dxil_md_i32(m, TAG_MS_STATE);
        props[n++] = dxil_md_node(m, state, 5);
    } else if (d.kind == DXIL_SHADER_AMPLIFICATION) {
        DxilMd state[2] = {threads_node(m, d), dxil_md_i32(m, d.payload_bytes)};
        props[n++] = dxil_md_i32(m, TAG_AS_STATE);
        props[n++] = dxil_md_node(m, state, 2);
    }
    DxilMd properties = n ? dxil_md_node(m, props, n) : DXIL_MD_NULL;

    DxilMd ep[5] = {dxil_md_value(m, entry), dxil_md_string(m, d.entry_name ? d.entry_name : "main"),
                    signatures, resources, properties};
    DxilMd entry_point = dxil_md_node(m, ep, 5);
    dxil_md_named(m, "dx.entryPoints", &entry_point, 1);
    return dxil_module_error(m) == nullptr;
}
