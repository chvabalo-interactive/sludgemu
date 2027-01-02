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

#include <intrin.h>
#include <stddef.h>
#include <string.h>
#include <windows.h>
#include <d3d12.h>

#include "common/types.h"
#include "gpu/pipeline_store.h"
#include "gpu/shader_cache.h"
#include "gpu/shader_notice.h"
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
    // OMSetSampleMaskX gives the pixels of each 2x2 quad masks of their own: the pixel program is the one
    // dropping pixels per the draw's quad mask (ShaderInfo::ps_quad_mask), given in the user data.
    u8 quad_mask;
    u16 sample_mask;
};

static_assert(sizeof(PipelineOutputs) == 16, "PipelineOutputs is 16 bytes with no padding");
static_assert(offsetof(PipelineOutputs, depth_format) == 9, "depth_format byte offset");
static_assert(offsetof(PipelineOutputs, rect_list) == 11, "rect_list byte offset");
static_assert(offsetof(PipelineOutputs, quad_mask) == 13, "quad_mask byte offset");

enum PipelineVariantKeyFlags : u8 {
    VARIANT_KEY_IGNORE_DEPTH = 1u << 0,
    VARIANT_KEY_IGNORE_RECT = 1u << 1,
    VARIANT_KEY_IGNORE_QUAD = 1u << 2,
};

inline constexpr u64 k_pipeline_outputs_hi_mask[8] = {
    ~0ull,
    ~(0xFFull << 8),
    ~(0xFFull << 24),
    ~((0xFFull << 8) | (0xFFull << 24)),
    ~(0xFFull << 40),
    ~((0xFFull << 8) | (0xFFull << 40)),
    ~((0xFFull << 24) | (0xFFull << 40)),
    ~((0xFFull << 8) | (0xFFull << 24) | (0xFFull << 40)),
};

inline bool pipeline_outputs_equal(const PipelineOutputs& a, const PipelineOutputs& b) {
    u64 a0, a1, b0, b1;
    memcpy(&a0, (const u8*)&a, 8);
    memcpy(&a1, (const u8*)&a + 8, 8);
    memcpy(&b0, (const u8*)&b, 8);
    memcpy(&b1, (const u8*)&b + 8, 8);
    return a0 == b0 && a1 == b1;
}

inline PipelineOutputs pipeline_outputs_mask(const PipelineOutputs* outputs, u8 key_flags) {
    if (!outputs)
        return PipelineOutputs{};
    u64 lo, hi;
    memcpy(&lo, (const u8*)outputs, 8);
    memcpy(&hi, (const u8*)outputs + 8, 8);
    hi &= k_pipeline_outputs_hi_mask[key_flags & 7u];
    PipelineOutputs key;
    memcpy((u8*)&key, &lo, 8);
    memcpy((u8*)&key + 8, &hi, 8);
    return key;
}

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

// Desktop pipeline variants of one console pipeline state, made per set of output formats
// (hle/d3d12/pipeline_state.cpp; the store here so the publication rules are testable without a
// device). Variants are only added (under the store lock), each filled in before the count that
// publishes it: draws find theirs without locking (pipeline_variant_find). The slots array is
// allocated lazily on the first add and never moves, so a variant pointer stays valid until the
// store is destroyed, which happens only when every job and deferred dispatch holding the owning
// pipeline state has released it.
enum PipelineVariantState : u32 {
    VARIANT_BUILDING,
    VARIANT_READY,
    VARIANT_FAILED,
    VARIANT_LET_GO, // a guess, made and released: a draw makes it again from the pipeline store
};

#define PIPELINE_MAX_VARIANTS 8

struct PipelineVariant {
    PipelineOutputs outputs;
    volatile u32 state; // PipelineVariantState; builders wake waiters (WaitOnAddress) when it's final
    u32 builder;        // the background job building it ahead (gpu_job_worker), or 0
    ID3D12PipelineState* desktop;
    ID3D12RootSignature* signature; // the desktop signature it was made with (owned by the signature)
    // Deferred dispatches wait for it (counted once in shader_hold_begin): its end wakes the queues.
    volatile long held;
    u64 hold_rank; // when the hold/block began (a running count from 1, set via CAS): older go first
    u64 hold_begin_us; // QPC us when hold began (for PROF_PIPELINE_HOLD)
    // Title threads currently blocked waiting on this variant in wait_for_pipeline.
    volatile long blocked_threads;
    // A job took on building it (the first of those queued for it; see variant_job).
    volatile long build_claimed;
    // A deferred dispatch at the front of a queue, or a draw past its budget, waits for it
    // (console_pipeline_front).
    volatile long front;
    // Counted once in shader_urgent_pso_begin() while compiling for a held/front queue stall.
    volatile long stall_counted;
    // Something came to wait for it while it was built ahead: its compile goes before those made ahead
    // when memory is short (gpu/pipeline_admission.h).
    volatile bool wanted;
    volatile bool guessed; // made as a draw waited for a pipeline created next to it; no draw used it yet
    ShaderDemand demand;
    u64 done_us; // shader_wait_now_us() when it was made or failed (set before `state`)
};

struct PipelineVariantStore {
    SRWLOCK lock; // serializes adds and destroy; find is lock-free on the published count
    volatile long count;
    PipelineVariant* volatile slots; // allocated on the first add, published before `count`
    bool own_slots;                  // the slots came from that allocation (false for a tail slot in the owner)
    u8 key_flags;                    // PipelineVariantKeyFlags published before count leaves 0
    u32 max_slots;
};

static_assert(sizeof(PipelineVariantStore) == 32, "PipelineVariantStore size unchanged");

void pipeline_variant_store_init(PipelineVariantStore* store, u32 max_slots);
inline PipelineVariant* pipeline_variant_find_inline(const PipelineVariantStore* store,
                                                     const PipelineOutputs& key) {
    long count = store->count; // volatile load, published after slots and key_flags
    if (!count)
        return nullptr;
    _ReadBarrier();
    PipelineVariant* slots = store->slots;
    for (long i = 0; i != count; i++)
        if (pipeline_outputs_equal(slots[i].outputs, key))
            return &slots[i];
    return nullptr;
}
// The variant for `key`, or nullptr when none was added yet (the slots may not be allocated).
PipelineVariant* pipeline_variant_find(PipelineVariantStore* store, const PipelineOutputs& key);
// The variant for `key`, adding it being built (`*added`, `builder` building what it adds or 0):
// nullptr when the store is full (logged by the caller) or, with `*oom` set, when the lazy slots
// allocation failed: nothing is published then, and the next add retries it.
PipelineVariant* pipeline_variant_add(PipelineVariantStore* store, const PipelineOutputs& key, u32 builder,
                                      bool* added, bool* oom = nullptr, u8 key_flags = 0);
// Retires each made variant's desktop pipeline through `retire` (skipped when nullptr) and frees
// the slots. The store may be re-initialized afterwards.
void pipeline_variant_store_destroy(PipelineVariantStore* store, void (*retire)(void*));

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

// Field by field (the descriptions have padding, which titles leave as it was): what pipeline
// identities, the pipeline book and the fixed-state intern table are keyed by.
u64 pipeline_fixed_hash(const PipelineFixedState& f, u64 h);

// Interns the normalized form of `raw`: titles create tens of thousands of graphics pipelines
// sharing a few hundred distinct fixed-function states, so equal states share one immutable copy
// (fixed bucket heads with chained, individually allocated nodes; no growth allocation, no
// tombstones on release). Returns it with one reference held (nullptr on out of memory, nothing
// held then): release each reference with pipeline_fixed_release.
const PipelineFixedState* pipeline_fixed_intern(const PipelineFixedState& raw);
// Drops one reference from pipeline_fixed_intern (nullptr: nothing), freeing the state when the
// last reference goes.
void pipeline_fixed_release(const PipelineFixedState* state);

// Describes the desktop pipeline of a console graphics pipeline drawn to `outputs`: `first` the vertex
// (or, `mesh`, the mesh) program, `pixel` the pixel program (nullptr: none), `gs` the geometry shader of a
// vertex pipeline (nullptr: none): its own, or the rectangle list one for its vertex program
// (shader_rect_list_gs) when `outputs.rect_list` is set. False only when the latter is missing.
bool graphics_pipeline_describe(const PipelineFixedState& fixed, const PipelineOutputs& outputs, bool mesh,
                                ID3D12RootSignature* signature, const ShaderBinary& first,
                                const ShaderBinary* pixel, const D3D12_SHADER_BYTECODE* gs,
                                GraphicsPipelineDesc* out);

// What a description says, part by part, without its pointers (gpu/pipeline_store.h): the digest the
// pipeline store is keyed by, so a warm-up can ask whether a description is already kept.
void graphics_pipeline_digest(const GraphicsPipelineDesc& desc, PipelineDigest* out);

// Makes the described pipeline on the device given to graphics_pipeline_init, through the pipeline store
// (gpu/pipeline_store.h) under `key` (book_recipe_id; 0: compiled, not kept). `origin` says how.
HRESULT graphics_pipeline_create(const GraphicsPipelineDesc& desc, u64 key, ID3D12PipelineState** out,
                                 PipelineOrigin* origin, PipelineStoreWrite* write = nullptr);
// Warm helper: if the exact blob is already kept, compile without it to populate the driver's
// own shader cache; otherwise create through the store. Hash the immutable description only once.
// driver_start is sampled immediately before the compile/store call, excluding the prefix check.
HRESULT graphics_pipeline_create_for_warmup(const GraphicsPipelineDesc& desc, u64 key,
                                             ID3D12PipelineState** out, LARGE_INTEGER* driver_start);
// Stage a previous draw's verified driver blob for the first matching description.
ReplayResult graphics_pipeline_prefetch(const GraphicsPipelineDesc& desc, u64 key, u32 driver_ms);
// The same without the pipeline store: nothing kept is used, nor is what it makes kept.
HRESULT graphics_pipeline_compile(const GraphicsPipelineDesc& desc, ID3D12PipelineState** out);
