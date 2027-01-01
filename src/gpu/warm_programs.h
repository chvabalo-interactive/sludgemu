// Dependencies of one warm-up phase. Build in first-use order, then let readers fill one
// result per distinct (program key, code size). The index is immutable while readers run.
#pragma once

#include <stdlib.h>
#include "gpu/pipeline_book.h"

struct ShaderProgram;

struct WarmProgram {
    u64 key;
    u32 code_size;
    u32 next; // previous entry in this bucket, plus one
    ShaderProgram* program; // requested from the code store on a cache miss
    u64 digest;
    u32 dxil_size; // zero until a validated read
    bool metadata_hint; // must be checked against the unchanged pack after each read batch
};

// Only graphics phases need the metadata for rectangle expansion and input layout digests.
struct WarmLayout {
    u32 vs_param_mask, vertex_element_mask;
    u32 element_format[SHADER_MAX_VERTEX_ELEMENTS];
};

struct WarmPrograms {
    WarmProgram* items;
    u32* buckets;
    WarmLayout* layouts;
    u32 count, bucket_count;

    // At most two stages per recipe. Warm-up is optional: on allocation failure leave
    // this phase to demand compilation rather than failing the process.
    bool init(u32 pipelines, bool graphics) {
        if (!pipelines || (graphics && pipelines > ~0u / 2))
            return false;
        bucket_count = pipelines;
        buckets = (u32*)calloc(pipelines, sizeof(u32));
        items = (WarmProgram*)malloc((usize)pipelines * (graphics ? 2 : 1) * sizeof(WarmProgram));
        return buckets && items;
    }

    bool allocate_layouts() {
        layouts = (WarmLayout*)malloc((usize)count * sizeof(WarmLayout));
        return layouts != nullptr;
    }

    u32 bucket(u64 key) const { return (u32)(key ^ (key >> 32)) % bucket_count; }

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
        items[count++] = {key, code_size, head};
        head = count;
    }

    // Keep only what the filter needs. No borrowed DXIL survives a read, and a damaged
    // record is a miss even if its key and size were in the pack index.
    bool read(u32 i, bool allow_hint = true) {
        WarmProgram& item = items[i];
        ShaderWarmMetadata meta = {};
        item.dxil_size = 0;
        item.metadata_hint = false;
        if (!shader_cache_warm_load(item.key, item.code_size, layouts != nullptr, &meta,
                                    allow_hint, &item.metadata_hint))
            return false;
        item.dxil_size = meta.dxil_size;
        item.digest = meta.digest;
        if (layouts) {
            WarmLayout& layout = layouts[i];
            layout.vs_param_mask = meta.vs_param_mask;
            layout.vertex_element_mask = meta.vertex_element_mask;
            memcpy(layout.element_format, meta.element_format, sizeof(layout.element_format));
        }
        return true;
    }

    const WarmLayout& layout(const WarmProgram& item) const {
        return layouts[&item - items];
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
        free(layouts);
        free(buckets);
        free(items);
        *this = {};
    }
};
