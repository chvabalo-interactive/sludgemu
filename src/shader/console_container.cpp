#include "shader/console_container.h"

#include <stdlib.h>
#include <string.h>

#include <libdeflate.h>

// The shader object, after decompression: "FSSM", version 0x101, payload size (u64), then the payload.
// The payload starts with a slot count, then the offset (u64, from the payload) of each hardware stage's
// record: LS HS ES GS VS PS at +0x08..+0x30, the mesh stage's at +0x48 and compute's at +0x60 (stages the
// object doesn't hold have STAGE_ABSENT). A record holds the code's offset and size (u64s, from the
// payload) and at +0x14 flags (bit 5: wave32), +0x4C the LDS bytes; the stage's data follows the
// record, which is RECORD_SIZE long. From the end of the record:
//   vertex:  +0x194 SPI_SHADER_PGM_RSRC2 of the hardware vertex stage, +0x1A0 PA_CL_VS_OUT_CNTL
//   pixel:   +0x128 SPI_SHADER_PGM_RSRC2, +0x134 SPI_PS_INPUT_ADDR, +0x138 DB_SHADER_CONTROL,
//            +0x13C CB_SHADER_MASK, +0x148 export patch size (dwords), +0x14C the export patches: per
//            render target, the patch's code offset (dwords, ~0: none), then one variant per export format
//            (SPI_SHADER_COL_FORMAT order), each EXPORT_VARIANT_DWORDS long
//   compute: +0x24 COMPUTE_PGM_RSRC2, +0x28 the thread group size (3 u32s)
//   mesh:    +0x194 PA_CL_VS_OUT_CNTL, +0x448 the thread group size in
//            lanes, maximum vertices, maximum primitives (u16s), user SGPRs (u8), output topology (u8: 1
//            lines, 2 triangles)
#define OBJECT_MAGIC          0x4D535346u // "FSSM"
#define OBJECT_VERSION        0x101u
#define OBJECT_PAYLOAD        0x10
#define STAGE_ABSENT          0xDEADBEEFDEADBEEFull
#define RECORD_SIZE           0x54
#define RECORD_FLAGS          0x14
#define RECORD_FLOAT_MODE     0x44
#define RECORD_VGPRS          0x50
#define RECORD_FLAG_WAVE32    (1u << 5)
#define RECORD_LDS            0x4C
#define VS_RSRC2              0x194
#define VS_OUT_CNTL           0x1A0
#define PS_RSRC2              0x128
#define PS_INPUT_ADDR         0x134
#define PS_DB_SHADER_CONTROL  0x138
#define PS_TARGET_MASK        0x13C
#define PS_PATCH_DWORDS       0x148
#define PS_PATCHES            0x14C
#define CS_RSRC2              0x24
#define CS_THREADS            0x28
#define MS_OUT_CNTL           0x194
#define MS_INFO               0x448
#define EXPORT_FORMATS        10
#define EXPORT_VARIANT_DWORDS 10
#define EXPORT_32_ABGR        9

static u32 read_u32(const u8* p) {
    u32 v;
    memcpy(&v, p, 4);
    return v;
}

static u64 read_u64(const u8* p) {
    u64 v;
    memcpy(&v, p, 8);
    return v;
}

// Where a stage's record offset sits in the payload.
static u32 stage_slot(ShaderStage stage) {
    switch (stage) {
    case SHADER_VERTEX:
        return 0x28;
    case SHADER_PIXEL:
        return 0x30;
    case SHADER_MESH:
        return 0x48;
    case SHADER_COMPUTE:
        return 0x60;
    default:
        return 0;
    }
}

#define PART_DXIL 0x4C495844u // "DXIL"
#define PART_ISG1 0x31475349u // "ISG1": input signature
#define PART_OSG1 0x3147534Fu // "OSG1": output signature

// A part of a DXBC container, or nullptr.
static const u8* container_part(const u8* b, usize size, u32 fourcc, u32* part_size) {
    if (size < 32 || read_u32(b) != 0x43425844u) // "DXBC"
        return nullptr;
    u32 count = read_u32(b + 28);
    if (count > 64 || 32 + (usize)count * 4 > size)
        return nullptr;
    for (u32 i = 0; i < count; i++) {
        u32 at = read_u32(b + 32 + i * 4);
        if ((usize)at + 8 > size)
            return nullptr;
        u32 n = read_u32(b + at + 4);
        if ((usize)at + 8 + n > size)
            return nullptr;
        if (read_u32(b + at) == fourcc) {
            *part_size = n;
            return b + at + 8;
        }
    }
    return nullptr;
}

// A signature: element count, offset of the elements, then 32-byte elements (stream, semantic name
// offset, semantic index, system value, component type, register, mask byte, read mask byte, minimum
// precision); names are NUL terminated, at offsets from the part's start.
#define SIGNATURE_ELEMENT_SIZE 32

static bool read_signature(const u8* isg, u32 size, ContainerInput* list, u8* list_count) {
    if (size < 8)
        return false;
    u32 count = read_u32(isg), at = read_u32(isg + 4);
    if (at > size || count > (size - at) / SIGNATURE_ELEMENT_SIZE)
        return false;
    for (u32 i = 0; i < count; i++) {
        const u8* e = isg + at + i * SIGNATURE_ELEMENT_SIZE;
        u32 name = read_u32(e + 4);
        if (name >= size || !memchr(isg + name, 0, size - name))
            return false;
        if (read_u32(e + 12) != 0) // system values don't come from the input layout or parameter exports
            continue;
        if (*list_count == CONTAINER_MAX_INPUTS || read_u32(e + 20) > 255)
            return false;
        ContainerInput& in = list[(*list_count)++];
        in.semantic = (const char*)isg + name;
        in.semantic_index = read_u32(e + 8);
        in.reg = (u8)read_u32(e + 20);
        in.mask = e[24] & 0xF;
        in.used = e[25] & 0xF;
    }
    return true;
}

// The compressed shader object inside the DXIL part: "XBCH", version, compressed size, 0,
// decompressed size, 0, then zlib data.
static const u8* find_object(const u8* dxil, u32 size, u32* compressed, u32* decompressed) {
    for (u32 i = 0; i + 24 <= size; i += 4) {
        if (read_u32(dxil + i) != 0x48434258u) // "XBCH"
            continue;
        *compressed = read_u32(dxil + i + 8);
        *decompressed = read_u32(dxil + i + 16);
        if ((u64)i + 24 + *compressed > size)
            return nullptr;
        return dxil + i + 24;
    }
    return nullptr;
}

bool console_container_open(const void* bytecode, usize size, ShaderStage stage, ConsoleContainerShader* out,
                            const char** error) {
    memset(out, 0, sizeof(*out));
    u32 dxil_size = 0;
    const u8* dxil = bytecode ? container_part((const u8*)bytecode, size, PART_DXIL, &dxil_size) : nullptr;
    if (!dxil) {
        *error = "not a shader container with a DXIL part";
        return false;
    }
    u32 compressed = 0, decompressed = 0;
    const u8* packed = find_object(dxil, dxil_size, &compressed, &decompressed);
    if (!packed || decompressed < OBJECT_PAYLOAD + 0x68 || decompressed > (64u << 20)) {
        *error = "no console shader object in the container";
        return false;
    }
    u8* object = (u8*)malloc(decompressed);
    libdeflate_decompressor* d = libdeflate_alloc_decompressor();
    size_t actual = 0;
    bool inflated = object && d &&
                    libdeflate_zlib_decompress(d, packed, compressed, object, decompressed, &actual) ==
                        LIBDEFLATE_SUCCESS &&
                    actual == decompressed;
    if (d)
        libdeflate_free_decompressor(d);
    if (!inflated) {
        free(object);
        *error = "the console shader object does not decompress";
        return false;
    }
    out->object = object;
    out->object_size = decompressed;
    if (read_u32(object) != OBJECT_MAGIC || read_u32(object + 4) != OBJECT_VERSION) {
        *error = "console shader object of an unknown version";
        console_container_close(out);
        return false;
    }
    // The stage's record, its code and the stage data after it, all inside the payload.
    const u8* payload = object + OBJECT_PAYLOAD;
    u64 payload_size = decompressed - OBJECT_PAYLOAD;
    u32 slot = stage_slot(stage);
    u64 record_at = slot ? read_u64(payload + slot) : STAGE_ABSENT;
    if (!slot || record_at == STAGE_ABSENT || record_at > payload_size || payload_size - record_at < RECORD_SIZE) {
        *error = "no record of the stage in the console shader object";
        console_container_close(out);
        return false;
    }
    const u8* record = payload + record_at;
    u64 code_at = read_u64(record), code_size = read_u64(record + 8);
    if (code_at > payload_size || code_size > payload_size - code_at || code_size % 4) {
        *error = "console shader object with code out of bounds";
        console_container_close(out);
        return false;
    }
    out->code = (u8*)payload + code_at;
    out->code_size = (u32)code_size;
    out->wave32 = (read_u32(record + RECORD_FLAGS) & RECORD_FLAG_WAVE32) != 0;
    out->lds_bytes = read_u32(record + RECORD_LDS);
    // LARP's FSSM layout records VGPR usage. Round to the programmed RSRC1 allocation,
    // not the larger physical allocation unit of the SIMD.
    u32 used_vgprs = read_u32(record + RECORD_VGPRS) & 0x3FFu;
    u32 granule = out->wave32 ? 8u : 4u;
    if (used_vgprs && used_vgprs <= 256)
        out->vgpr_count = (u16)((used_vgprs + granule - 1) & ~(granule - 1));
    out->float_mode = (u8)read_u32(record + RECORD_FLOAT_MODE);
    // Stage data reads stay inside the object: the largest offset read is checked once.
    const u8* data = record + RECORD_SIZE;
    u64 data_size = payload_size - record_at - RECORD_SIZE;
    const u64 data_needed[] = {VS_OUT_CNTL + 4, PS_PATCHES, MS_INFO + 8, CS_THREADS + 12};
    u64 needed = stage == SHADER_VERTEX ? data_needed[0]
                 : stage == SHADER_PIXEL ? data_needed[1]
                 : stage == SHADER_MESH  ? data_needed[2]
                                         : data_needed[3];
    if (data_size < needed) {
        *error = "console shader object with its stage data cut short";
        console_container_close(out);
        return false;
    }

    if (stage == SHADER_VERTEX || stage == SHADER_MESH) {
        // Vertex shaders: the hardware stage's RSRC2; mesh shaders: the count in the mesh information.
        out->user_sgprs = stage == SHADER_VERTEX ? (u8)((read_u32(data + VS_RSRC2) >> 1) & 31) : data[MS_INFO + 6];
        out->vs_out_cntl = read_u32(data + (stage == SHADER_VERTEX ? VS_OUT_CNTL : MS_OUT_CNTL));
        if (stage == SHADER_VERTEX) {
            u32 isg_size = 0;
            const u8* isg = container_part((const u8*)bytecode, size, PART_ISG1, &isg_size);
            if (!isg || !read_signature(isg, isg_size, out->inputs, &out->input_count)) {
                *error = "vertex shader container without a readable input signature";
                console_container_close(out);
                return false;
            }
        } else {
            out->mesh_threads = (u16)read_u32(data + MS_INFO);
            out->mesh_max_vertices = (u16)(read_u32(data + MS_INFO) >> 16);
            out->mesh_max_primitives = (u16)read_u32(data + MS_INFO + 4);
            out->mesh_lines = data[MS_INFO + 7] == 1; // 1: lines, 2: triangles
        }
        u32 osg_size = 0;
        const u8* osg = container_part((const u8*)bytecode, size, PART_OSG1, &osg_size);
        if (!osg || !read_signature(osg, osg_size, out->outputs, &out->output_count))
            out->output_count = 0; // pixel inputs then read the exports of their own number
        return true;
    }
    if (stage == SHADER_COMPUTE) {
        out->compute_rsrc2 = read_u32(data + CS_RSRC2);
        out->user_sgprs = (u8)((out->compute_rsrc2 >> 1) & 31);
        for (u32 i = 0; i < 3; i++)
            out->threads[i] = read_u32(data + CS_THREADS + 4 * i);
        if (!out->threads[0] || !out->threads[1] || !out->threads[2]) {
            *error = "compute shader container with an empty thread group";
            console_container_close(out);
            return false;
        }
        return true;
    }
    if (stage != SHADER_PIXEL) {
        *error = "containers are read for vertex, pixel, mesh and compute shaders only";
        console_container_close(out);
        return false;
    }
    out->user_sgprs = (u8)((read_u32(data + PS_RSRC2) >> 1) & 31);
    out->ps_input_addr = read_u32(data + PS_INPUT_ADDR);
    out->db_shader_control = read_u32(data + PS_DB_SHADER_CONTROL);
    u32 isg_size = 0;
    const u8* isg = container_part((const u8*)bytecode, size, PART_ISG1, &isg_size);
    if (!isg || !read_signature(isg, isg_size, out->inputs, &out->input_count))
        out->input_count = 0; // read as the exports of their own number
    u32 target_mask = read_u32(data + PS_TARGET_MASK);
    u32 patch_dwords = read_u32(data + PS_PATCH_DWORDS);
    if (patch_dwords > EXPORT_VARIANT_DWORDS) {
        *error = "export patches longer than their variants";
        console_container_close(out);
        return false;
    }
    // A patch slot per render target, in target order: the code offset of its export (in dwords, ~0: none),
    // then its variant for each export format. Each target written gets the 32-bit RGBA variant, so exports
    // carry the shader's values unconverted; a target without a patch keeps its export as compiled.
    const u32 patch_bytes = 4 + EXPORT_FORMATS * EXPORT_VARIANT_DWORDS * 4;
    for (u32 target = 0; target < 8; target++) {
        u64 at = PS_PATCHES + (u64)target * patch_bytes;
        if (!((target_mask >> (target * 4)) & 0xF))
            continue;
        if (at + patch_bytes > data_size) {
            *error = "export patches out of bounds";
            console_container_close(out);
            return false;
        }
        out->ps_color_format |= (u32)EXPORT_32_ABGR << (target * 4);
        u32 patch_at = read_u32(data + at);
        if (patch_at == ~0u)
            continue;
        u64 offset = (u64)patch_at * 4;
        if (offset > code_size || patch_dwords * 4ull > code_size - offset) {
            *error = "export patch outside the code";
            console_container_close(out);
            return false;
        }
        const u8* variant = data + at + 4 + EXPORT_32_ABGR * EXPORT_VARIANT_DWORDS * 4;
        memcpy(out->code + offset, variant, patch_dwords * 4);
    }
    return true;
}

void console_container_close(ConsoleContainerShader* shader) {
    free(shader->object);
    memset(shader, 0, sizeof(*shader));
}
