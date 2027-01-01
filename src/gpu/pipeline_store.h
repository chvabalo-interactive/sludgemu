#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// The pipeline store: compiled desktop pipelines kept by us, per driver, so that a pipeline is compiled
// once per driver when possible. Even an accepted blob may take seconds to instantiate.
//
// Drivers keep compiled pipelines in disk caches of their own, but those are theirs to manage: they are
// capped in size and evict as they please (translated pipelines are large and many: a title's fill the
// cap, and runs then compile again what earlier runs and the warm-up made), and what they key by isn't
// ours to know. D3D12 hands out a pipeline's compiled form (GetCachedBlob) and takes it back when the
// same pipeline is created again (CachedPSO); the driver checks that it fits (the description, the
// device, the driver version) and refuses it otherwise. So every pipeline made through here is kept as a
// file under <shader_cache_root>\pipelines\<driver>\<key>.pso, and made from it the next time. A blob the
// driver refuses is deleted and the pipeline compiled (and kept) again.
//
// Keys are the pipeline book's entry IDs (book_entry_id, book_recipe_id): the same in the title's process
// and in the warm-up's helpers, which fill the store before the title starts. The driver's static sampler
// table goes into compiled pipelines too (gpu/static_samplers.h): every process creates the listed
// samplers in the same order before any pipeline, and the list only grows, so a sampler keeps its place.
//
// Files are written whole under a temporary name and renamed: readers see a whole blob or none. Thread
// safe.

// Opens the shared, generation-independent store under <shader_cache_root>\pipelines\<driver>\ for
// `driver` (gpu_driver_fingerprint). Stores of other drivers are deleted (a driver update throws
// compiled pipelines away). Legacy per-generation <generation>\pipelines\<driver>\ blobs are migrated
// automatically on open. Without a shader cache root the store stays closed: pipelines are made as without
// it.
void pipeline_store_open(u64 driver);
// Runtime only. At most one background batch of PSO references, including
// the active write. Warm-up helpers must finish writing before reporting success.
void pipeline_store_start_writer(u32 background);
#ifdef SLUDGE_PIPELINE_STORE_TEST
void pipeline_store_test_gate(HANDLE entered, HANDLE resume);
#endif
// Closes it: pipelines are made without it afterwards (tests; processes leave it open).
void pipeline_store_close();

#define PIPELINE_DIGEST_PARTS     7
#define PIPELINE_DIGEST_SIGNATURE (PIPELINE_DIGEST_PARTS - 1) // the root signature's part, in every digest

// Whether the store holds a pipeline (false while closed).
bool pipeline_store_has(u64 key);
// Reads the stored PipelineDigest::parts of a kept pipeline (header + digest parts only, without reading
// the full PSO blob). Returns false if absent, closed, damaged, or written without digest parts.
bool pipeline_store_read_digest(u64 key, u64 out_parts[PIPELINE_DIGEST_PARTS]);

// During uninterrupted warm-up filter phases (workers joined before end), remember validated
// prefixes using a watched directory snapshot and persisted exact file-identity stamps. Begin
// retains an unchanged snapshot; end before helper writes/device closure, and before the title.
// A miss always takes the ordinary header path. Demand/prefetch must use the ordinary APIs.
void pipeline_store_warm_prefix_begin();
// A completed directory notification invalidates all earlier filter hits; rerun the filter ordinarily.
bool pipeline_store_warm_prefix_retry_needed();
void pipeline_store_warm_prefix_end();
bool pipeline_store_warm_read_digest(u64 key, u64 out_parts[PIPELINE_DIGEST_PARTS]);
struct PipelineDigest;
bool pipeline_store_warm_has_digest(const PipelineDigest& digest);
#ifdef SLUDGE_PIPELINE_STORE_TEST
bool pipeline_store_warm_prefix_test_active();
u32 pipeline_store_warm_prefix_test_hits();
bool pipeline_store_warm_prefix_test_changed(u32 timeout_ms);
#endif

// Notes a pipeline kept by another process (e.g. a warm-up helper) so this process finds it in the store.
void pipeline_store_note(u64 key);
// Deletes a kept pipeline from the store (no-op while closed or absent).
void pipeline_store_drop(u64 key);
// Deletes a kept pipeline from the store only when its file on disk is at most `max_bytes` bytes
// (used to drop small driver cache-key stubs written by a helper that ended before flushing its
// driver disk cache, without discarding self-contained compiled blobs). Returns true if dropped.
bool pipeline_store_drop_if_small(u64 key, u32 max_bytes);

// What a pipeline was described from, part by part (hashes; unused parts 0), kept with its blob: a kept
// pipeline whose description differs isn't handed to the driver (which would refuse it), and the parts
// that differ are named (a key that covers less than the description does).
struct PipelineDigest {
    u64 parts[PIPELINE_DIGEST_PARTS];
    const char* const* names; // of the parts, for reports
};

// Whether some kept pipeline holds exactly this description (warm-up only): the digest index names a
// candidate key, whose stored digest is read back and compared exactly. A stale index entry (its file
// dropped or replaced) doesn't count.
bool pipeline_store_has_digest(const PipelineDigest& digest);
// Whether the store holds the compute pipeline of `desc`, under `key` or another. A key alone doesn't say so:
// it names the console's pipeline, whose DXIL changes with the translator and with how it is built.
bool pipeline_store_has_compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc, u64 key);

// A hash of bytes, for digests.
u64 pipeline_digest_bytes(const void* data, usize size, u64 h);
// Convenience FNV-1a hash seeded with HASH_BASIS (used for compute DXIL and root signatures).
u64 pipeline_digest_hash(const void* data, usize size);

// Notes on desktop root signature `signature` what it was made from (its serialized form), for the digests
// of pipelines made with it (pipeline_digest_signature). Every root signature pipelines are made with goes
// through here once it is created.
void pipeline_note_signature(ID3D12RootSignature* signature, const void* serialized, usize size);
// What pipeline_note_signature noted on `signature` (0: nothing).
u64 pipeline_digest_signature(ID3D12RootSignature* signature);

// How a pipeline was made through the store.
enum PipelineOrigin : u8 {
    PIPELINE_COMPILED,   // compiled (no blob kept, or the store is closed)
    PIPELINE_FROM_STORE, // made from its kept blob
    PIPELINE_REFUSED,    // its kept blob was made from another description, or the driver refused it
                         // (deleted); compiled
};

// Returned when the GPU driver raises an access violation while compiling a pipeline (caught by SEH
// around Create*PipelineState so callers can fall back to compiling through HLSL/DXC).
#define PIPELINE_E_DRIVER_CRASH ((HRESULT)0xE0534C44L)

// One worker-local write. Keep the driver object alive independently of a draw
// (or a guess releasing it), never retain borrowed shader or signature bytes.
// Destroy after publishing the variant, before leaving the store's lifetime.
struct PipelineStoreWrite {
    PipelineStoreWrite() = default;
    PipelineStoreWrite(const PipelineStoreWrite&) = delete;
    PipelineStoreWrite& operator=(const PipelineStoreWrite&) = delete;
    ~PipelineStoreWrite();

    ID3D12PipelineState* pso = nullptr;
    u64 key = 0;
    u32 cached_ms = 0; // actual driver time, excluding I/O, live hits and waiting for another creator
    PipelineDigest digest;
};

// A hint only: avoid loading shader code just to probe an absent key. Always check
// the digest before returning an object; different keys may share the same digest.
bool pipeline_store_live_candidate(u64 key);
ID3D12PipelineState* pipeline_store_live_compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc);
// A caller-owned reference on an exact hit. Never waits for a build or enters the driver.
ID3D12PipelineState* pipeline_store_live(const PipelineDigest& digest);

// Makes a pipeline with `create(context, cached)`, which creates it from its description (`digest`) with
// `cached` as its cached blob (empty: compile): first from the blob kept for `key` (0: none), then without,
// keeping the blob of a pipeline compiled. Returns what the last create returned.
// With a fresh `write`, hand off persistence at the end of its scope, after publication.
HRESULT pipeline_store_make(u64 key, const PipelineDigest& digest,
                            HRESULT (*create)(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                                              ID3D12PipelineState** out),
                            void* context, ID3D12PipelineState** out, PipelineOrigin* origin,
                            PipelineStoreWrite* write = nullptr);

// The same slow-create threshold for recording, replay selection and retention.
#define PIPELINE_SLOW_MS 500u
bool pipeline_live_has_room();
// Restrict future admissions if startup reached the process growth budget first.
void pipeline_store_bound_live(u32 slots);
// Called by the idle shader sweep, with no shader or submission locks held.
void pipeline_store_trim_live();
enum class ReplayResult { Ready, Deferred, OutOfMemory, Unavailable };

// Prepare a previously drawn description before the title creates it. Only a verified
// matching blob may enter the driver; failure never poisons a later demand build.
// An existing builder is not waited on. The owner callback may decline admission
// with S_FALSE and no object; only S_OK publishes a new pipeline.
ReplayResult pipeline_store_prefetch(u64 key, const PipelineDigest& digest,
                                     HRESULT (*create)(void*, const D3D12_CACHED_PIPELINE_STATE&, ID3D12PipelineState**),
                                     void* context, u32 driver_ms = 0);
ReplayResult pipeline_store_prefetch_compute(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc,
                                             u64 key, u32 driver_ms);

// A compute pipeline made through the store (`desc.CachedPSO` is set by this). A cached-only request
// returns PIPELINE_E_CACHE_MISS rather than entering the driver without a blob.
#define PIPELINE_E_CACHE_MISS ((HRESULT)0xE0534C45L)
HRESULT pipeline_store_make_compute(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc,
                                    u64 key, ID3D12PipelineState** out, PipelineOrigin* origin,
                                    bool cached_only = false, PipelineStoreWrite* write = nullptr);

// Pipelines kept, and their bytes, since the store was opened (for reports).
void pipeline_store_usage(u32* count, u64* bytes);
