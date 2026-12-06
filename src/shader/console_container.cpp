#include "shader/console_container.h"

#include <stdlib.h>
#include <string.h>

#include <libdeflate.h>

// The shader object, after decompression. Version 0x101 lays out:
//   +0x00 "FSSM", +0x04 version, +0x08 size
//   +0xC0 code offset (from +0x10), +0xC8 code size
//   vertex shaders: +0x2A8 SPI_SHADER_PGM_RSRC2 of the hardware vertex stage, +0x2B4 PA_CL_VS_OUT_CNTL
//   pixel shaders:  +0x23C SPI_SHADER_PGM_RSRC2, +0x248 SPI_PS_INPUT_ADDR, +0x250 CB_SHADER_MASK,
//                   +0x25C export patch size (dwords), +0x260 the export patches: per exported
//                   render target, the patch's code offset (dwords), then one variant per export
//                   format (SPI_SHADER_COL_FORMAT order), each EXPORT_VARIANT_DWORDS long.
#define OBJECT_MAGIC          0x4D535346u // "FSSM"
#define OBJECT_VERSION        0x101u
#define OBJECT_CODE_OFFSET    0xC0
#define OBJECT_CODE_SIZE      0xC8
#define OBJECT_CODE_BASE      0x10
#define VS_RSRC2              0x2A8
#define VS_OUT_CNTL           0x2B4
#define PS_RSRC2              0x23C
#define PS_INPUT_ADDR         0x248
#define PS_DB_SHADER_CONTROL  0x24C
#define PS_TARGET_MASK        0x250
#define PS_PATCH_DWORDS       0x25C
#define PS_PATCHES            0x260
#define EXPORT_FORMATS        10
#define EXPORT_VARIANT_DWORDS 10
#define EXPORT_32_ABGR        9

static u32 read_u32(const u8* p) {
    u32 v;
    memcpy(&v, p, 4);
    return v;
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
    if (!packed || decompressed < 0x308 || decompressed > (64u << 20)) {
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
    u32 code_at = read_u32(object + OBJECT_CODE_OFFSET) + OBJECT_CODE_BASE;
    u32 code_size = read_u32(object + OBJECT_CODE_SIZE);
    if (code_at > decompressed || code_size > decompressed - code_at || code_size % 4) {
        *error = "console shader object with code out of bounds";
        console_container_close(out);
        return false;
    }
    out->code = object + code_at;
    out->code_size = code_size;

    if (stage == SHADER_VERTEX) {
        out->user_sgprs = (u8)((read_u32(object + VS_RSRC2) >> 1) & 31);
        out->vs_out_cntl = read_u32(object + VS_OUT_CNTL);
        u32 isg_size = 0;
        const u8* isg = container_part((const u8*)bytecode, size, PART_ISG1, &isg_size);
        if (!isg || !read_signature(isg, isg_size, out->inputs, &out->input_count)) {
            *error = "vertex shader container without a readable input signature";
            console_container_close(out);
            return false;
        }
        u32 osg_size = 0;
        const u8* osg = container_part((const u8*)bytecode, size, PART_OSG1, &osg_size);
        if (!osg || !read_signature(osg, osg_size, out->outputs, &out->output_count))
            out->output_count = 0; // pixel inputs then read the exports of their own number
        return true;
    }
    if (stage != SHADER_PIXEL) {
        *error = "containers are read for vertex and pixel shaders only";
        console_container_close(out);
        return false;
    }
    out->user_sgprs = (u8)((read_u32(object + PS_RSRC2) >> 1) & 31);
    out->ps_input_addr = read_u32(object + PS_INPUT_ADDR);
    out->db_shader_control = read_u32(object + PS_DB_SHADER_CONTROL);
    u32 isg_size = 0;
    const u8* isg = container_part((const u8*)bytecode, size, PART_ISG1, &isg_size);
    if (!isg || !read_signature(isg, isg_size, out->inputs, &out->input_count))
        out->input_count = 0; // read as the exports of their own number
    u32 target_mask = read_u32(object + PS_TARGET_MASK);
    u32 patch_dwords = read_u32(object + PS_PATCH_DWORDS);
    if (patch_dwords > EXPORT_VARIANT_DWORDS) {
        *error = "export patches longer than their variants";
        console_container_close(out);
        return false;
    }
    // A patch slot per render target, in target order: the code offset of its export (in dwords, ~0: none),
    // then its variant for each export format. Each target written gets the 32-bit RGBA variant.
    const u32 patch_bytes = 4 + EXPORT_FORMATS * EXPORT_VARIANT_DWORDS * 4;
    for (u32 target = 0; target < 8; target++) {
        u32 at = PS_PATCHES + target * patch_bytes;
        if (!((target_mask >> (target * 4)) & 0xF))
            continue;
        if ((u64)at + patch_bytes > decompressed) {
            *error = "export patches out of bounds";
            console_container_close(out);
            return false;
        }
        u32 slot = read_u32(object + at);
        if (slot == ~0u) {
            // Nothing to patch: the export stays as compiled, in a format the container doesn't say.
            *error = "a render target written without an export patch";
            console_container_close(out);
            return false;
        }
        u32 offset = slot * 4;
        if (offset > code_size || patch_dwords * 4 > code_size - offset) {
            *error = "export patch outside the code";
            console_container_close(out);
            return false;
        }
        const u8* variant = object + at + 4 + EXPORT_32_ABGR * EXPORT_VARIANT_DWORDS * 4;
        memcpy(out->code + offset, variant, patch_dwords * 4);
        out->ps_color_format |= (u32)EXPORT_32_ABGR << (target * 4);
    }
    return true;
}

void console_container_close(ConsoleContainerShader* shader) {
    free(shader->object);
    memset(shader, 0, sizeof(*shader));
}
