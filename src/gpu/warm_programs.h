// Dependencies of one warm-up phase. Build in first-use order, then let readers fill one
// result per distinct (program key, code size). The index is immutable while readers run.
#pragma once

#include "common/array.h"
#include "gpu/pipeline_book.h"

struct ShaderProgram;

struct WarmProgram {
    u64 key;
    u32 code_size;
    u32 next; // previous entry in this bucket, plus one
    ShaderProgram* program; // requested from the code store on a cache miss
    u64 digest;
    u32 dxil_size; // zero until a validated read
};

// Only graphics phases need the metadata for rectangle expansion and input layout digests.
struct WarmLayout {
    u32 vs_param_mask, vertex_element_mask;
    u32 element_format[SHADER_MAX_VERTEX_ELEMENTS];
};

struct WarmPrograms {
    Array<WarmProgram> items;
    Array<u32> buckets;
    Array<WarmLayout> layouts;

    void init(u32 pipelines) { buckets.resize_zeroed(pipelines); }

    u32 bucket(u64 key) const { return (u32)(key ^ (key >> 32)) % buckets.count; }

    const WarmProgram* find(u64 key, u32 code_size) const {
        for (u32 i = buckets[bucket(key)]; i; i = items[i - 1].next) {
            const WarmProgram& item = items[i - 1];
            if (item.key == key && item.code_size == code_size)
                return &item;
        }
        return nullptr;
    }

    void add(u64 key, u32 code_size) {
        if (find(key, code_size))
            return;
        u32& head = buckets[bucket(key)];
        items.push({key, code_size, head});
        head = items.count;
    }

    // Keep only what the filter needs. No borrowed DXIL survives a read, and a damaged
    // record is a miss even if its key and size were in the pack index.
    bool read(u32 i) {
        WarmProgram& item = items[i];
        ShaderBinary bin = {};
        if (!shader_cache_load(item.key, item.code_size, &bin))
            return false;
        item.dxil_size = (u32)bin.dxil_size;
        if (layouts.count) {
            item.digest = pipeline_digest_bytes(bin.dxil, bin.dxil_size, 1);
            WarmLayout& layout = layouts[i];
            layout.vs_param_mask = bin.vs_param_mask;
            layout.vertex_element_mask = bin.vertex_element_mask;
            memcpy(layout.element_format, bin.element_format, sizeof(layout.element_format));
        } else {
            item.digest = pipeline_digest_hash(bin.dxil, bin.dxil_size);
        }
        shader_binary_free(&bin);
        return true;
    }

    const WarmLayout& layout(const WarmProgram& item) const {
        return layouts[(u32)(&item - items.data)];
    }

    // Describe the normalized state exactly as at draw time, without retaining shader bytes.
    bool recipe_digest(const BookRecipe& r, const D3D12_SHADER_BYTECODE* gs, u64 signature,
                       PipelineDigest* digest, u64* bytes) const {
        const WarmProgram& first = *find(r.programs[0], r.code_sizes[0]);
        const WarmProgram* pixel = r.programs[1] ? find(r.programs[1], r.code_sizes[1]) : nullptr;
        *bytes = (u64)first.dxil_size + (pixel ? pixel->dxil_size : 0);
        ShaderBinary vertex = {};
        const WarmLayout& input = layout(first);
        vertex.vertex_element_mask = input.vertex_element_mask;
        memcpy(vertex.element_format, input.element_format, sizeof(vertex.element_format));
        GraphicsPipelineDesc desc;
        if (!graphics_pipeline_describe(r.fixed, r.outputs, (r.flags & RECIPE_MESH) != 0, nullptr,
                                        vertex, nullptr, gs, &desc))
            return false;
        graphics_pipeline_digest(desc, digest);
        digest->parts[0] = first.digest;
        digest->parts[1] = pixel ? pixel->digest : 0;
        digest->parts[PIPELINE_DIGEST_SIGNATURE] = signature;
        return true;
    }

    void release() {
        layouts.release();
        buckets.release();
        items.release();
    }
};
