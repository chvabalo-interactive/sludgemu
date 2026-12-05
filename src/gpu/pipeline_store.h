#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// The pipeline store: compiled desktop pipelines kept by us, per driver, so that a pipeline is compiled
// once per driver and loaded in milliseconds afterwards.
//
// Drivers keep compiled pipelines in disk caches of their own, but those are theirs to manage: they are
// capped in size and evict as they please (translated pipelines are large and many: a title's fill the
// cap, and runs then compile again what earlier runs and the warm-up made), and what they key by isn't
// ours to know. D3D12 hands out a pipeline's compiled form (GetCachedBlob) and takes it back when the
// same pipeline is created again (CachedPSO); the driver checks that it fits (the description, the
// device, the driver version) and refuses it otherwise. So every pipeline made through here is kept as a
// file of the open shader cache generation's folder, under pipelines\<driver>\<key>.pso, and made from
// it the next time. A blob the driver refuses is deleted and the pipeline compiled (and kept) again.
//
// Keys are the pipeline book's entry IDs (book_entry_id, book_recipe_id): the same in the title's process
// and in the warm-up's helpers, which fill the store before the title starts. The driver's static sampler
// table goes into compiled pipelines too (gpu/static_samplers.h): every process creates the listed
// samplers in the same order before any pipeline, and the list only grows, so a sampler keeps its place.
//
// Files are written whole under a temporary name and renamed: readers see a whole blob or none. Thread
// safe.

// Opens the store of the open shader cache generation for the driver `driver` (gpu_driver_fingerprint).
// Stores of other drivers in the generation are deleted (a driver update throws compiled pipelines away).
// Without a shader cache folder the store stays closed: pipelines are made as without it.
void pipeline_store_open(u64 driver);
// Closes it: pipelines are made without it afterwards (tests; processes leave it open).
void pipeline_store_close();

// Whether the store holds a pipeline (false while closed).
bool pipeline_store_has(u64 key);

// How a pipeline was made through the store.
enum PipelineOrigin : u8 {
    PIPELINE_COMPILED,   // compiled (no blob kept, or the store is closed)
    PIPELINE_FROM_STORE, // made from its kept blob
    PIPELINE_REFUSED,    // the driver refused its kept blob (deleted); compiled
};

// Makes a pipeline with `create(context, cached)`, which creates it from its description with `cached`
// as its cached blob (empty: compile): first from the blob kept for `key` (0: none), then without, keeping
// the blob of a pipeline compiled. Returns what the last create returned.
HRESULT pipeline_store_make(u64 key,
                            HRESULT (*create)(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                                              ID3D12PipelineState** out),
                            void* context, ID3D12PipelineState** out, PipelineOrigin* origin);

// A compute pipeline made through the store (`desc.CachedPSO` is set by this).
HRESULT pipeline_store_make_compute(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc,
                                    u64 key, ID3D12PipelineState** out, PipelineOrigin* origin);

// Pipelines kept, and their bytes, since the store was opened (for reports).
void pipeline_store_usage(u32* count, u64* bytes);
