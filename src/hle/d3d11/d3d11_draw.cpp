// Direct3D 11 state, draws, dispatches and copies. The shaders' containers hold the standard bytecode beside
// the hardware's, so the desktop driver takes them as they are: pipelines, root signatures and descriptors
// are the desktop's own, recorded on the desktop list of the context's console list. Those that hold the
// hardware's alone are translated (d3d11_translated.h). The title binds resources by the hardware's
// descriptors, which are read when a draw or dispatch needs them.

#include "hle/d3d11/d3d11_objects.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/array.h"
#include "common/log.h"
#include "core/memory.h"
#include "gpu/address_directory.h"
#include "gpu/formats.h"
#include "gpu/gpu.h"
#include "gpu/graphics_pipeline.h"
#include "gpu/page_tables.h"
#include "gpu/pipeline_book.h"
#include "gpu/pix_events.h"
#include "gpu/shader_notice.h"
#include "hle/d3d11/d3d11_translated.h"
#include "hle/d3d12/barriers.h"
#include "hle/d3d12/views.h"
#include "shaders/mip_ps.h"
#include "shaders/float_10_pack_ps.h"
#include "shaders/float_10_pack_samples_ps.h"
#include "shaders/float_10_unpack_ps.h"
#include "shaders/float_10_unpack_samples_ps.h"
#include "shaders/sample_count_cs.h"
#include "shaders/mip_vs.h"

// The numbers fast resource setters name stages by.
enum { STAGE_VERTEX, STAGE_HULL, STAGE_DOMAIN, STAGE_GEOMETRY, STAGE_PIXEL, STAGE_COMPUTE, STAGE_COUNT };
#define GRAPHICS_STAGES 5
#define VERTEX_BUFFERS  6 // the same setter's number for vertex buffers

#define CONSTANT_BUFFERS 20
#define VIEWS            D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT
#define SAMPLERS         D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT
#define UNORDERED_VIEWS  D3D11_1_UAV_SLOT_COUNT

// Everything bound by descriptor.
struct Registers {
    struct {
        u64 constant_buffers[CONSTANT_BUFFERS][2];
        u64 views[VIEWS][4];
        u64 samplers[SAMPLERS][2];
        u64 unordered_views[UNORDERED_VIEWS][4];
    } stages[STAGE_COUNT];
    u64 vertex_buffers[D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT][2];
};

enum ParameterKind : u8 {
    PARAMETER_CONSTANTS, // root constant buffer view
    PARAMETER_READ,      // root view of a raw or structured buffer; these take any address, unlike tables
    PARAMETER_WRITE,
    PARAMETER_SAMPLER, // a table of one: a sampler has one place in the sampler heap for good
    PARAMETER_VIEWS,   // a table of the stage's other views
};
struct Parameter {
    ParameterKind kind;
    u8 stage;
    u8 slot;
    bool comparison;
    u32 value; // constant buffers: bytes; tables: the first of the program's views; samplers of translated
               // programs: the user data dword with its place
};

struct ProgramView {
    u8 stage;
    u8 slot;
    u8 dimension; // 0: a structured buffer with a counter
    bool unordered;
    u32 stride;
    // Of translated programs, whose tables hold everything but samplers:
    bool constants;
    bool typed;
    bool address; // is read for the memory it points to alone
    bool image;   // has two slots (d3d11_translated_view)
    u16 place;    // the slot, in the tables of all stages
};

// Shaders used together, and their root signature.
struct Program {
    ID3D12RootSignature* signature; // null: draws and dispatches with it are skipped
    ID3D12PipelineState* compute;
    bool translated;
    u32 first_slot[2]; // translated: of the tables of the first stage and the pixel shader
    u32 slot_count;
    u32 id;
    bool writes; // through unordered access views
    u32 parameter_count;
    u32 view_count;
    Parameter parameters[64];
    ProgramView views[256];
};

struct ProgramKey {
    u32 shaders[STAGE_COUNT]; // their numbers
};

struct PipelineKey {
    u32 program;
    u32 layout;
    u32 blend;
    u32 rasterizer;
    u32 depth_stencil;
    u32 sample_mask;
    u32 topology_type;
    u32 strip_cut;
    PipelineOutputs outputs;
};

// What this code last set on the desktop list, all of which is gone when other work is recorded on it.
struct Bound {
    ID3D12GraphicsCommandList8* list; // null: nothing is set
    ID3D12DescriptorHeap* heap;
    const Program* program[2]; // graphics, compute
    bool views[2];             // the tables of `program` hold the registers' views
    u64 roots[2][64];          // root views' addresses and samplers' places
    ID3D12PipelineState* pipeline;
    bool targets;
    bool fixed; // viewports and other state of the list's own
    D3D12_CPU_DESCRIPTOR_HANDLE depth;
    u32 topology;
    u32 vertex_buffer_mask;
    D3D12_VERTEX_BUFFER_VIEW vertex_buffers[D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT];
    D3D12_INDEX_BUFFER_VIEW index_buffer;
    u32 index_swap; // `index_buffer`'s, like the next one
    u32 reset_index;
    // Of translated programs, for graphics and compute; tables also hold constant buffers:
    u64 constants[2][2 * CONSTANT_BUFFERS][2];
    u32 user_data[2][2][TRANSLATED_USER_DWORDS]; // of the first stage and the pixel shader
};

#define PACKET_WORDS 4096

// A twin that has its texture's contents (see D3d11Float10).
struct Float10Use {
    D3d11Resource* twin; // its texture is referenced
    bool written;
};

struct D3d11DrawState {
    Registers saved; // see store_constant_ram
    u32 packets[PACKET_WORDS];
    // Contexts that record draw bundles:
    D3d11Bundle* bundle;
    u32* recorded; // the state words the bundle has set

    // From here to `index_format`: state draw bundles inherit (see bundle_word).
    Registers registers;
    D3d11Shader* shaders[STAGE_COUNT]; // the vertex and pixel shaders are in the context's public members
    D3d11State* blend;
    D3d11State* rasterizer;
    D3d11State* depth_stencil;
    D3d11View* targets[D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT];
    D3d11View* depth;
    // References end here.
    u32 target_count;
    f32 blend_factor[4];
    u64 sample_mask; // 16 bits for each pixel of a quad
    u32 stencil_ref;
    f32 depth_bounds[2];
    u32 viewport_count;
    u32 scissor_count;
    D3D12_VIEWPORT viewports[D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE];
    D3D12_RECT scissors[D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE];
    u64 indices;
    u32 index_swap; // INDEX_SWAP_*
    u32 reset_index;
    u32 no_index_reset;        // strips have none
    u32 integer_pixel_centers; // instead of ones in the middle
    bool window_offset_used;   // moves what the viewports give
    s16 window_offset[2];
    DXGI_FORMAT index_format;
    // State bundles inherit ends here.
    bool writes_pending;          // shaders wrote something no barrier followed
    bool title_orders_dispatches; // no barriers between dispatches but the title's own
    Float10Use float_10[16];
    u32 float_10_count;
    bool counting; // a query of g_count_heap is open:
    u32 count_slot;
    PipelineKey key;              // of `pipeline`
    ID3D12PipelineState* pipeline;
    Bound bound;
};

template <typename T> static T min(T a, T b) {
    return a < b ? a : b;
}

// --- caches ------------------------------------------------------------------------------------------

// Things made once for each key and kept as long as the process.
struct Cache {
    SRWLOCK lock;
    u32 key_size;
    Array<u8> keys;
    Array<void*> values;
    Array<u32> table; // open addressing: the entry's number plus one
};
static Cache g_programs = {SRWLOCK_INIT, sizeof(ProgramKey)};
static Cache g_pipelines = {SRWLOCK_INIT, sizeof(PipelineKey)};

// The place in the table of `key`, or of where it goes.
static u32* cache_place(Cache* c, const void* key) {
    for (u32 i = (u32)book_hash(key, c->key_size);; i++) {
        u32* place = &c->table[i & (c->table.count - 1)];
        if (!*place || memcmp(&c->keys[(*place - 1) * c->key_size], key, c->key_size) == 0)
            return place;
    }
}

static bool cache_find(Cache* c, const void* key, void** out) {
    AcquireSRWLockShared(&c->lock);
    u32 entry = c->table.count ? *cache_place(c, key) : 0;
    if (entry)
        *out = c->values[entry - 1];
    ReleaseSRWLockShared(&c->lock);
    return entry != 0;
}

// Adds `value` unless another thread was faster. Returns the value kept.
static void* cache_add(Cache* c, const void* key, void* value) {
    AcquireSRWLockExclusive(&c->lock);
    if (c->values.count * 2 >= c->table.count) {
        u32 size = c->table.count ? c->table.count * 2 : 1024;
        c->table.clear();
        c->table.resize_zeroed(size);
        for (u32 i = 0; i < c->values.count; i++)
            *cache_place(c, &c->keys[i * c->key_size]) = i + 1;
    }
    u32* place = cache_place(c, key);
    if (*place) {
        value = c->values[*place - 1];
    } else {
        memcpy(c->keys.grow(c->key_size), key, c->key_size);
        c->values.push(value);
        *place = c->values.count;
    }
    ReleaseSRWLockExclusive(&c->lock);
    return value;
}

// --- descriptors -------------------------------------------------------------------------------------

#define DESCRIPTOR_BLOCK       1024
#define DESCRIPTOR_HEAP_BLOCKS 256

static SRWLOCK g_descriptor_lock = SRWLOCK_INIT; // guards the free blocks
static D3d11DescriptorBlock* g_free_blocks[2];   // of heaps for translated programs in the second
static u32 g_view_stride, g_sampler_stride;

// Translated programs find the address directory's views at the end of the heap.
static void new_descriptor_heap(bool translated) {
    u32 count = translated ? SHADER_HEAP_NULL_SLOT / DESCRIPTOR_BLOCK : DESCRIPTOR_HEAP_BLOCKS;
    D3D12_DESCRIPTOR_HEAP_DESC d = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                    translated ? gpu_directory_heap_size() : DESCRIPTOR_BLOCK * count,
                                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    ID3D12DescriptorHeap* heap;
    u8* shadow = nullptr;
    u64 shadow_address = 0;
    D3d11DescriptorBlock* blocks = (D3d11DescriptorBlock*)calloc(count, sizeof(D3d11DescriptorBlock));
    if (!blocks || FAILED(gpu_device()->CreateDescriptorHeap(&d, IID_PPV_ARGS(&heap))) ||
        (translated && !console_create_shadow(SHADER_HEAP_NULL_SLOT, &shadow, &shadow_address)))
        FATAL("no descriptor heap for Direct3D 11 draws");
    if (translated)
        gpu_directory_add_heap(heap);
    for (u32 i = 0; i < count; i++) {
        blocks[i] = {g_free_blocks[translated], heap, i * DESCRIPTOR_BLOCK, 0, shadow, shadow_address};
        g_free_blocks[translated] = &blocks[i];
    }
}

void d3d11_give_descriptors(D3d11DescriptorBlock* first) {
    if (!first)
        return;
    AcquireSRWLockExclusive(&g_descriptor_lock);
    while (D3d11DescriptorBlock* b = first) {
        first = b->next;
        D3d11DescriptorBlock** free_blocks = &g_free_blocks[b->shadow != nullptr];
        b->next = *free_blocks;
        *free_blocks = b;
    }
    ReleaseSRWLockExclusive(&g_descriptor_lock);
}

struct Descriptors {
    ID3D12DescriptorHeap* heap;
    D3D12_CPU_DESCRIPTOR_HANDLE cpu;
    D3D12_GPU_DESCRIPTOR_HANDLE gpu;
    u32 first;  // the slot in the heap
    u8* shadow; // for translated programs: the first one's record, and the address of the heap's
    u64 shadow_address;
};

// `count` consecutive shader-visible descriptors for what the context is recording.
static Descriptors take_descriptors(D3d11Context* c, u32 count, bool translated = false) {
    D3d11DescriptorBlock** blocks = d3d11_batch_descriptors(c);
    D3d11DescriptorBlock* b = *blocks;
    while (b && (b->shadow != nullptr) != translated)
        b = b->next;
    if (!b || b->used + count > DESCRIPTOR_BLOCK) {
        AcquireSRWLockExclusive(&g_descriptor_lock);
        if (!g_free_blocks[translated])
            new_descriptor_heap(translated);
        b = g_free_blocks[translated];
        g_free_blocks[translated] = b->next;
        ReleaseSRWLockExclusive(&g_descriptor_lock);
        b->next = *blocks;
        b->used = 0;
        *blocks = b;
    }
    u32 first = b->first + b->used;
    u64 at = (u64)first * g_view_stride;
    b->used += count;
    return {b->heap,
            {b->heap->GetCPUDescriptorHandleForHeapStart().ptr + at},
            {b->heap->GetGPUDescriptorHandleForHeapStart().ptr + at},
            first,
            translated ? b->shadow + (u64)first * SHADER_SHADOW_RECORD_BYTES : nullptr,
            b->shadow_address};
}

// Null views, by kind and dimension.
#define NULL_VIEW_DIMENSIONS 16
static ID3D12DescriptorHeap* g_null_views;

static D3D12_CPU_DESCRIPTOR_HANDLE null_view(bool unordered, u32 dimension) {
    u32 index = (unordered ? NULL_VIEW_DIMENSIONS : 0) + dimension;
    return {g_null_views->GetCPUDescriptorHandleForHeapStart().ptr + (usize)index * g_view_stride};
}

// The sampler heap: each different sampler has one place in it for good.
static ID3D12DescriptorHeap* g_sampler_heap;
static SRWLOCK g_sampler_lock = SRWLOCK_INIT;
static u64 g_samplers[D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE][3];
static volatile u32 g_sampler_count;

// The desktop sampler for a hardware sampler descriptor (SQ_IMG_SAMP).
static D3D12_SAMPLER_DESC desktop_sampler(const u64 h[2], bool comparison) {
    static const D3D12_TEXTURE_ADDRESS_MODE k_clamps[8] = {
        D3D12_TEXTURE_ADDRESS_MODE_WRAP,   D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,  D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,  D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
        D3D12_TEXTURE_ADDRESS_MODE_BORDER, D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE};
    u32 mag = (u32)(h[1] >> 20) & 3, minify = (u32)(h[1] >> 22) & 3, mip = (u32)(h[1] >> 26) & 3;
    u32 mode = (u32)(h[0] >> 29) & 3; // blend, minimum, maximum
    D3D12_FILTER_REDUCTION_TYPE reduction = comparison  ? D3D12_FILTER_REDUCTION_TYPE_COMPARISON
                                            : mode == 1 ? D3D12_FILTER_REDUCTION_TYPE_MINIMUM
                                            : mode == 2 ? D3D12_FILTER_REDUCTION_TYPE_MAXIMUM
                                                        : D3D12_FILTER_REDUCTION_TYPE_STANDARD;
    D3D12_SAMPLER_DESC d = {};
    if (minify >= 2) { // anisotropic
        d.Filter = D3D12_ENCODE_ANISOTROPIC_FILTER(reduction);
        d.MaxAnisotropy = 1u << min((u32)(h[0] >> 9) & 7, 4u);
    } else {
        d.Filter = D3D12_ENCODE_BASIC_FILTER(minify & 1, mag & 1, mip == 2, reduction);
        d.MaxAnisotropy = 1;
    }
    d.AddressU = k_clamps[h[0] & 7];
    d.AddressV = k_clamps[h[0] >> 3 & 7];
    d.AddressW = k_clamps[h[0] >> 6 & 7];
    d.ComparisonFunc = (D3D12_COMPARISON_FUNC)((h[0] >> 12 & 7) + 1);
    s32 bias = (s32)((u32)h[1] << 18) >> 18; // 14 bits, 8 of them fraction
    d.MipLODBias = bias / 256.0f;
    d.MinLOD = (h[0] >> 32 & 0xFFF) / 256.0f;
    // Without a mip filter only the most detailed mip is read.
    d.MaxLOD = mip ? (h[0] >> 44 & 0xFFF) / 256.0f : d.MinLOD;
    u32 border = (u32)(h[1] >> 62);
    d.BorderColor[3] = border ? 1.0f : 0.0f;
    d.BorderColor[0] = d.BorderColor[1] = d.BorderColor[2] = border == 2 ? 1.0f : 0.0f;
    return d;
}

static u32 sampler_index(const u64 h[2], bool comparison) {
    u32 count = g_sampler_count;
    for (u32 pass = 0;; pass++) {
        for (u32 i = 0; i < count; i++)
            if (g_samplers[i][0] == h[0] && g_samplers[i][1] == h[1] && g_samplers[i][2] == (u64)comparison)
                return i;
        if (pass)
            return 0; // the heap is full
        AcquireSRWLockExclusive(&g_sampler_lock);
        for (u32 i = count; i < g_sampler_count; i++)
            if (g_samplers[i][0] == h[0] && g_samplers[i][1] == h[1] && g_samplers[i][2] == (u64)comparison) {
                ReleaseSRWLockExclusive(&g_sampler_lock);
                return i;
            }
        count = g_sampler_count;
        if (count < ARRAY_COUNT(g_samplers)) {
            D3D12_SAMPLER_DESC d = desktop_sampler(h, comparison);
            gpu_device()->CreateSampler(&d, {g_sampler_heap->GetCPUDescriptorHandleForHeapStart().ptr +
                                             (usize)count * g_sampler_stride});
            g_samplers[count][0] = h[0];
            g_samplers[count][1] = h[1];
            g_samplers[count][2] = comparison;
            MemoryBarrier();
            g_sampler_count = ++count;
        } else {
            LOG_W_ONCE("d3d11", "more than %u different samplers", count);
        }
        ReleaseSRWLockExclusive(&g_sampler_lock);
    }
}

// --- buffers of our own ------------------------------------------------------------------------------

#define ZERO_BYTES KiB(64) // what root views of nothing read; the desktop has no null ones
static ID3D12Resource* g_zeros;
static ID3D12Resource* g_discard;  // what they write to
static ID3D12Resource* g_counters; // append counters, at the alignment the desktop asks for
#define COUNTER_STRIDE D3D12_UAV_COUNTER_PLACEMENT_ALIGNMENT

static ID3D12Resource* new_buffer(u64 size, D3D12_HEAP_TYPE type, const char* name) {
    D3D12_HEAP_PROPERTIES heap = {type};
    D3D12_RESOURCE_DESC1 d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = size;
    d.Height = d.DepthOrArraySize = d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (type == D3D12_HEAP_TYPE_DEFAULT)
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* r;
    if (FAILED(gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &d,
                                                      D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                      nullptr, IID_PPV_ARGS(&r))))
        FATAL("no memory for the %s", name);
    gpu_set_name(r, "%s", name);
    return r;
}

// The number of the counter the view with this descriptor has (0: none).
static u32 descriptor_counter(const u64 h[4]) {
    return h[2] ? 0 : (u32)(h[3] >> D3D11_DESCRIPTOR_COUNTER_SHIFT);
}

// --- programs ----------------------------------------------------------------------------------------

static void add_range(D3D12_ROOT_PARAMETER* p, Array<D3D12_DESCRIPTOR_RANGE>* ranges,
                      D3D12_DESCRIPTOR_RANGE_TYPE type, u32 slot) {
    // Pointers are set once all ranges are known; until then the first one's number is.
    if (!p->DescriptorTable.NumDescriptorRanges)
        p->DescriptorTable.pDescriptorRanges = (const D3D12_DESCRIPTOR_RANGE*)(usize)ranges->count;
    p->DescriptorTable.NumDescriptorRanges++;
    ranges->push({type, 1, slot, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND});
}

static const D3D12_SHADER_VISIBILITY k_visibility[STAGE_COUNT] = {
    D3D12_SHADER_VISIBILITY_VERTEX,   D3D12_SHADER_VISIBILITY_HULL,  D3D12_SHADER_VISIBILITY_DOMAIN,
    D3D12_SHADER_VISIBILITY_GEOMETRY, D3D12_SHADER_VISIBILITY_PIXEL, D3D12_SHADER_VISIBILITY_ALL};

// Lays out the root signature for the registers the shaders declare.
static void make_signature(Program* p, D3d11Shader* const* shaders) {
    D3D12_ROOT_PARAMETER roots[ARRAY_COUNT(p->parameters)] = {};
    Array<D3D12_DESCRIPTOR_RANGE> ranges = {};
    u32 cost = 0; // in dwords, of the 64 there are
    bool fits = true;
    for (u32 stage = 0; stage < STAGE_COUNT; stage++) {
        u32 table = ~0u; // the parameter of the stage's views
        for (u32 i = 0; shaders[stage] && i < shaders[stage]->slot_count && fits; i++) {
            const D3d11ShaderSlot& s = shaders[stage]->slots[i];
            bool unordered = s.kind == D3D11_SLOT_UNORDERED_VIEW;
            p->writes |= unordered;
            bool in_table = (s.kind == D3D11_SLOT_VIEW || unordered) && (s.dimension || s.counter);
            if (p->parameter_count == ARRAY_COUNT(roots) || p->view_count == ARRAY_COUNT(p->views)) {
                fits = false;
                break;
            }
            if (in_table && table != ~0u) {
                add_range(&roots[table], &ranges,
                          unordered ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                          s.index);
                p->views[p->view_count++] = {(u8)stage, s.index, s.dimension, unordered, s.size};
                continue;
            }
            u32 index = p->parameter_count++;
            D3D12_ROOT_PARAMETER& r = roots[index];
            Parameter& q = p->parameters[index];
            r.ShaderVisibility = k_visibility[stage];
            q = {PARAMETER_CONSTANTS, (u8)stage, s.index, s.comparison, s.size};
            if (in_table) {
                table = index;
                q.kind = PARAMETER_VIEWS;
                q.value = p->view_count;
                add_range(&r, &ranges,
                          unordered ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                          s.index);
                p->views[p->view_count++] = {(u8)stage, s.index, s.dimension, unordered, s.size};
                cost++;
            } else if (s.kind == D3D11_SLOT_SAMPLER) {
                q.kind = PARAMETER_SAMPLER;
                add_range(&r, &ranges, D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, s.index);
                cost++;
            } else {
                q.kind = unordered                   ? PARAMETER_WRITE
                         : s.kind == D3D11_SLOT_VIEW ? PARAMETER_READ
                                                     : PARAMETER_CONSTANTS;
                r.ParameterType = unordered                   ? D3D12_ROOT_PARAMETER_TYPE_UAV
                                  : s.kind == D3D11_SLOT_VIEW ? D3D12_ROOT_PARAMETER_TYPE_SRV
                                                              : D3D12_ROOT_PARAMETER_TYPE_CBV;
                r.Descriptor = {s.index, 0};
                cost += 2;
            }
        }
    }
    if (!fits || cost > D3D12_MAX_ROOT_COST) {
        LOG_W("d3d11",
              "shaders with more registers than a root signature holds (%u of %u dwords) aren't drawn", cost,
              D3D12_MAX_ROOT_COST);
        ranges.release();
        return;
    }
    for (u32 i = 0; i < p->parameter_count; i++)
        if (roots[i].ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
            roots[i].DescriptorTable.pDescriptorRanges =
                ranges.data + (usize)roots[i].DescriptorTable.pDescriptorRanges;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC d = {};
    d.Version = D3D_ROOT_SIGNATURE_VERSION_1_0;
    d.Desc_1_0 = {p->parameter_count, roots, 0, nullptr,
                  D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    ID3DBlob* blob = nullptr;
    HRESULT hr = D3D12SerializeVersionedRootSignature(&d, &blob, nullptr);
    if (SUCCEEDED(hr))
        hr = gpu_device()->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                               IID_PPV_ARGS(&p->signature));
    if (FAILED(hr))
        LOG_W("d3d11", "no root signature for a set of shaders (0x%08lx)", (unsigned long)hr);
    if (blob)
        blob->Release();
    ranges.release();
}

// Lists what translated shaders read, in the order of their tables. False if they can't be translated.
static bool list_uses(Program* p, D3d11Shader* const* shaders) {
    // The dimensions of images (RdnaImageDim), as shader resource views'.
    static const u8 k_dimensions[] = {
        D3D12_SRV_DIMENSION_TEXTURE1D,      D3D12_SRV_DIMENSION_TEXTURE2D,
        D3D12_SRV_DIMENSION_TEXTURE3D,      D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        D3D12_SRV_DIMENSION_TEXTURE2DMS,    D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY};
    p->translated = true;
    for (u32 stage = 0; stage < STAGE_COUNT; stage++) {
        if (!shaders[stage])
            continue;
        bool vertex = stage == STAGE_VERTEX;
        if (!vertex && stage != STAGE_PIXEL && stage != STAGE_COMPUTE) {
            LOG_W_ONCE("d3d11", "geometry and tessellation shaders of machine code alone aren't supported");
            return false;
        }
        const ConsoleContainerShader* code =
            d3d11_machine_code(shaders[stage], vertex                 ? SHADER_VERTEX
                                               : stage == STAGE_PIXEL ? SHADER_PIXEL
                                                                      : SHADER_COMPUTE);
        if (!code)
            return false;
        u32 sampler = TRANSLATED_SAMPLERS;
        p->first_slot[stage == STAGE_PIXEL] = p->slot_count;
        for (u32 i = 0; i < code->gfx7_uses; i++) {
            const ContainerUse& u = code->uses[i];
            if (u.kind == CONTAINER_SAMPLER) {
                bool comparison = false;
                for (u32 k = 0; k < shaders[stage]->slot_count; k++) {
                    const D3d11ShaderSlot& s = shaders[stage]->slots[k];
                    comparison |= s.kind == D3D11_SLOT_SAMPLER && s.index == u.reg && s.comparison;
                }
                p->parameters[p->parameter_count++] = {PARAMETER_SAMPLER, (u8)stage, u.reg, comparison,
                                                       sampler++};
                continue;
            }
            ProgramView& v = p->views[p->view_count++];
            v.stage = (u8)stage;
            v.slot = u.reg;
            v.unordered = u.kind == CONTAINER_UNORDERED_VIEW;
            v.constants = u.kind == CONTAINER_CONSTANTS;
            v.typed = u.typed;
            v.address = u.address;
            v.image = u.image;
            v.dimension = u.image ? k_dimensions[u.dim] : (u8)D3D12_SRV_DIMENSION_BUFFER;
            if (v.unordered && v.dimension == D3D12_SRV_DIMENSION_TEXTURECUBEARRAY)
                v.dimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            v.place = (u16)p->slot_count;
            p->writes |= v.unordered;
            p->slot_count += u.two_slots ? 2 : 1;
        }
    }
    return true;
}

static const Program* find_program(D3d11Shader* const* shaders) {
    ProgramKey key;
    for (u32 i = 0; i < STAGE_COUNT; i++)
        key.shaders[i] = shaders[i] ? shaders[i]->id : 0;
    Program* p;
    if (cache_find(&g_programs, &key, (void**)&p))
        return p;
    p = (Program*)calloc(1, sizeof(Program));
    if (!p)
        FATAL("out of memory making a pipeline");
    static volatile long s_last_id;
    p->id = (u32)InterlockedIncrement(&s_last_id);
    bool translated = false;
    for (u32 i = 0; i < STAGE_COUNT; i++)
        translated |= shaders[i] && shaders[i]->machine_code_only;
    if (!translated)
        make_signature(p, shaders);
    else if (list_uses(p, shaders))
        p->signature = d3d11_translated_signature(shaders[STAGE_COMPUTE] != nullptr);
    if (const D3d11Shader* cs = shaders[STAGE_COMPUTE]; cs && p->signature && p->translated) {
        p->compute = d3d11_translated_compute(*cs->machine_code);
    } else if (cs && p->signature) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
        d.pRootSignature = p->signature;
        d.CS = {cs->code, cs->size};
        PipelineDemandScope demand;
        ShaderCompileScope compiling;
        HRESULT hr = gpu_device()->CreateComputePipelineState(&d, IID_PPV_ARGS(&p->compute));
        if (FAILED(hr))
            LOG_W("d3d11", "a compute pipeline can't be made (0x%08lx)", (unsigned long)hr);
    }
    return (const Program*)cache_add(&g_programs, &key, p); // one made twice is lost
}

// --- pipelines ---------------------------------------------------------------------------------------

struct PipelineStream {
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, ID3D12RootSignature*> signature;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, D3D12_SHADER_BYTECODE> vs;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, D3D12_SHADER_BYTECODE> hs;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, D3D12_SHADER_BYTECODE> ds;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, D3D12_SHADER_BYTECODE> gs;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, D3D12_SHADER_BYTECODE> ps;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, D3D12_BLEND_DESC> blend;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, UINT> sample_mask;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC> rasterizer;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, D3D12_DEPTH_STENCIL_DESC1> depth_stencil;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, D3D12_INPUT_LAYOUT_DESC> layout;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>
        strip_cut;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE>
        topology;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, D3D12_RT_FORMAT_ARRAY> targets;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, DXGI_FORMAT> depth_format;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, DXGI_SAMPLE_DESC> samples;
};

static D3D12_BLEND_DESC desktop_blend(const D3d11State* state) {
    D3D12_BLEND_DESC d = {};
    for (u32 i = 0; i < ARRAY_COUNT(d.RenderTarget); i++) {
        d.RenderTarget[i] = {FALSE,
                             FALSE,
                             D3D12_BLEND_ONE,
                             D3D12_BLEND_ZERO,
                             D3D12_BLEND_OP_ADD,
                             D3D12_BLEND_ONE,
                             D3D12_BLEND_ZERO,
                             D3D12_BLEND_OP_ADD,
                             D3D12_LOGIC_OP_NOOP,
                             D3D12_COLOR_WRITE_ENABLE_ALL};
        if (!state)
            continue;
        const D3D11_RENDER_TARGET_BLEND_DESC1& s =
            state->blend.RenderTarget[state->blend.IndependentBlendEnable ? i : 0];
        D3D12_RENDER_TARGET_BLEND_DESC& t = d.RenderTarget[i];
        t.RenderTargetWriteMask = s.RenderTargetWriteMask;
        t.LogicOpEnable = s.LogicOpEnable;
        if (s.LogicOpEnable)
            t.LogicOp = (D3D12_LOGIC_OP)s.LogicOp;
        if (!s.BlendEnable)
            continue;
        t.BlendEnable = TRUE;
        t.SrcBlend = (D3D12_BLEND)s.SrcBlend;
        t.DestBlend = (D3D12_BLEND)s.DestBlend;
        t.BlendOp = (D3D12_BLEND_OP)s.BlendOp;
        t.SrcBlendAlpha = (D3D12_BLEND)s.SrcBlendAlpha;
        t.DestBlendAlpha = (D3D12_BLEND)s.DestBlendAlpha;
        t.BlendOpAlpha = (D3D12_BLEND_OP)s.BlendOpAlpha;
    }
    if (state) {
        d.AlphaToCoverageEnable = state->blend.AlphaToCoverageEnable;
        d.IndependentBlendEnable = state->blend.IndependentBlendEnable;
    }
    return d;
}

static D3D12_RASTERIZER_DESC desktop_rasterizer(const D3d11State* state) {
    D3D12_RASTERIZER_DESC d = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_BACK};
    d.DepthClipEnable = TRUE;
    if (state) {
        const D3D11_RASTERIZER_DESC1& s = state->rasterizer;
        d.FillMode = (D3D12_FILL_MODE)s.FillMode;
        d.CullMode = (D3D12_CULL_MODE)s.CullMode;
        d.FrontCounterClockwise = s.FrontCounterClockwise;
        d.DepthBias = s.DepthBias;
        d.DepthBiasClamp = s.DepthBiasClamp;
        d.SlopeScaledDepthBias = s.SlopeScaledDepthBias;
        d.DepthClipEnable = s.DepthClipEnable;
        d.MultisampleEnable = s.MultisampleEnable;
        d.AntialiasedLineEnable = s.AntialiasedLineEnable;
    }
    return d;
}

static D3D12_DEPTH_STENCIL_DESC1 desktop_depth_stencil(const D3d11State* state, DXGI_FORMAT format) {
    D3D12_DEPTH_STENCIL_DESC1 d = {};
    d.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    d.FrontFace = d.BackFace = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
                                D3D12_COMPARISON_FUNC_ALWAYS};
    d.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    d.DepthEnable = TRUE;
    if (state) {
        const D3D11_DEPTH_STENCIL_DESC& s = state->depth_stencil.desktop;
        d.DepthEnable = s.DepthEnable;
        d.DepthWriteMask = (D3D12_DEPTH_WRITE_MASK)s.DepthWriteMask;
        d.DepthBoundsTestEnable = state->depth_stencil.depth_bounds_enable;
        if (s.DepthEnable)
            d.DepthFunc = (D3D12_COMPARISON_FUNC)s.DepthFunc;
        if (s.StencilEnable) {
            auto face = [](const D3D11_DEPTH_STENCILOP_DESC& f) {
                return D3D12_DEPTH_STENCILOP_DESC{
                    (D3D12_STENCIL_OP)f.StencilFailOp, (D3D12_STENCIL_OP)f.StencilDepthFailOp,
                    (D3D12_STENCIL_OP)f.StencilPassOp, (D3D12_COMPARISON_FUNC)f.StencilFunc};
            };
            d.StencilEnable = TRUE;
            d.StencilReadMask = s.StencilReadMask;
            d.StencilWriteMask = s.StencilWriteMask;
            d.FrontFace = face(s.FrontFace);
            d.BackFace = state->depth_stencil.backface_enable ? face(s.BackFace) : d.FrontFace;
        }
        if (state->depth_stencil.color_writes_on_depth_fail_enable ||
            state->depth_stencil.color_writes_on_depth_pass_disable)
            LOG_W_ONCE("d3d11", "color writes that depend on the depth test aren't supported");
    }
    if (!format)
        d.DepthEnable = d.StencilEnable = d.DepthBoundsTestEnable = FALSE;
    else if (format_info(format).kind != FORMAT_KIND_DEPTH_STENCIL)
        d.StencilEnable = FALSE;
    return d;
}

static ID3D12PipelineState* make_pipeline(const D3d11DrawState* s, const Program* p,
                                          D3d11Shader* const* shaders, const D3d11InputLayout* layout,
                                          const PipelineKey& key) {
    if (p->translated) {
        PipelineFixedState f = {};
        f.blend = desktop_blend(s->blend);
        f.rasterizer = desktop_rasterizer(s->rasterizer);
        D3D12_DEPTH_STENCIL_DESC1 d =
            desktop_depth_stencil(s->depth_stencil, (DXGI_FORMAT)key.outputs.depth_format);
        memcpy(&f.depth_stencil, &d, sizeof(f.depth_stencil)); // the same but for the bounds after it
        if (d.DepthBoundsTestEnable)
            LOG_W_ONCE("d3d11", "translated shaders are drawn without the depth bounds test");
        f.sample_mask = key.sample_mask;
        f.topology_type = (D3D12_PRIMITIVE_TOPOLOGY_TYPE)key.topology_type;
        f.strip_cut = (D3D12_INDEX_BUFFER_STRIP_CUT_VALUE)key.strip_cut;
        const D3d11Shader* ps = shaders[STAGE_PIXEL];
        return d3d11_translated_graphics(*shaders[STAGE_VERTEX]->machine_code,
                                         ps ? ps->machine_code : nullptr, layout, &f, key.outputs);
    }
    PipelineStream d = {};
    auto code = [&](u32 stage) {
        const D3d11Shader* shader = shaders[stage];
        return shader ? D3D12_SHADER_BYTECODE{shader->code, shader->size} : D3D12_SHADER_BYTECODE{};
    };
#define PART(member, id, v)                                                                                  \
    d.member.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_##id;                                                \
    d.member.value = v
    PART(signature, ROOT_SIGNATURE, p->signature);
    PART(vs, VS, code(STAGE_VERTEX));
    PART(hs, HS, code(STAGE_HULL));
    PART(ds, DS, code(STAGE_DOMAIN));
    PART(gs, GS, code(STAGE_GEOMETRY));
    PART(ps, PS, code(STAGE_PIXEL));
    PART(blend, BLEND, desktop_blend(s->blend));
    PART(sample_mask, SAMPLE_MASK, key.sample_mask);
    PART(rasterizer, RASTERIZER, desktop_rasterizer(s->rasterizer));
    DXGI_FORMAT depth = (DXGI_FORMAT)key.outputs.depth_format;
    PART(depth_stencil, DEPTH_STENCIL1, desktop_depth_stencil(s->depth_stencil, depth));
    PART(layout, INPUT_LAYOUT,
         (D3D12_INPUT_LAYOUT_DESC{layout ? layout->elements : nullptr, layout ? layout->count : 0}));
    PART(strip_cut, IB_STRIP_CUT_VALUE, (D3D12_INDEX_BUFFER_STRIP_CUT_VALUE)key.strip_cut);
    PART(topology, PRIMITIVE_TOPOLOGY, (D3D12_PRIMITIVE_TOPOLOGY_TYPE)key.topology_type);
    d.targets.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS;
    d.targets.value.NumRenderTargets = key.outputs.render_target_count;
    for (u32 i = 0; i < key.outputs.render_target_count; i++)
        d.targets.value.RTFormats[i] = (DXGI_FORMAT)key.outputs.render_target_formats[i];
    PART(depth_format, DEPTH_STENCIL_FORMAT, depth);
    PART(samples, SAMPLE_DESC, (DXGI_SAMPLE_DESC{key.outputs.sample_count, 0}));
#undef PART
    D3D12_PIPELINE_STATE_STREAM_DESC stream = {sizeof(d), &d};
    ID3D12PipelineState* pipeline = nullptr;
    PipelineDemandScope demand;
    ShaderCompileScope compiling;
    HRESULT hr = gpu_device()->CreatePipelineState(&stream, IID_PPV_ARGS(&pipeline));
    if (FAILED(hr))
        LOG_W("d3d11",
              "a graphics pipeline can't be made (0x%08lx): %u targets of formats %u %u %u %u, depth %u, "
              "%u samples, topology type %u, %u input elements",
              (unsigned long)hr, key.outputs.render_target_count, key.outputs.render_target_formats[0],
              key.outputs.render_target_formats[1], key.outputs.render_target_formats[2],
              key.outputs.render_target_formats[3], depth, key.outputs.sample_count, key.topology_type,
              layout ? layout->count : 0);
    return pipeline;
}

// --- draw bundles ------------------------------------------------------------------------------------
//
// Lists of a context for draw bundles inherit all state they don't set, when they execute, from the context
// that executes them. Desktop lists can't, so a bundle keeps what it sets and its draws, which are done
// again on the executing context.

// What a word of a bundle's state holds until it is set: part of no address, descriptor or usual float.
#define UNSET         0xFDFDFDFDu
#define UNSET_POINTER ((void*)0xFDFDFDFDFDFDFDFDull)

enum BundleOp : u32 {
    BUNDLE_SET,     // state words: the first's index, their count, the words
    BUNDLE_INHERIT, // the same, from the index of the first in the executing context's state
    BUNDLE_DRAW,    // and the others: BUNDLE_ARGUMENTS words
    BUNDLE_DRAW_INDEXED,
    BUNDLE_DRAW_INDIRECT,
    BUNDLE_DRAW_INDEXED_INDIRECT,
    BUNDLE_DISPATCH,
    BUNDLE_DISPATCH_INDIRECT,
};
#define BUNDLE_ARGUMENTS 5

struct D3d11Bundle {
    Array<u32> words;
    Array<void*> objects; // referenced
};

// The state is counted in words: those of the context's public members, then those of the draw state.
#define PUBLIC_WORDS ((u32)(4 * sizeof(u64) / sizeof(u32)))
#define DRAW_WORDS                                                                                           \
    ((u32)((offsetof(D3d11DrawState, index_format) + sizeof(DXGI_FORMAT) -                                   \
            offsetof(D3d11DrawState, registers)) /                                                           \
           sizeof(u32)))
#define STATE_WORDS (PUBLIC_WORDS + DRAW_WORDS)
static_assert(offsetof(D3d11Context, pixel_shader) - offsetof(D3d11Context, topology) == 3 * sizeof(u64),
              "the public state is together");

static u32* bundle_word(D3d11Context* c, u32 index) {
    return index < PUBLIC_WORDS ? (u32*)&c->topology + index
                                : (u32*)&c->draw->registers + index - PUBLIC_WORDS;
}

static u32 bundle_index(const D3d11DrawState* s, const void* member) {
    return PUBLIC_WORDS + (u32)((const u32*)member - (const u32*)&s->registers);
}

template <typename T> static void hold(T** slot, T* object) {
    if (*slot == object)
        return;
    if (object)
        d3d11_add_ref(object);
    if (*slot != UNSET_POINTER)
        d3d11_release(*slot);
    *slot = object;
}

// An object of the state for the title: null if a bundle hasn't set it.
template <typename T> static T* known(T* object) {
    return object == UNSET_POINTER ? nullptr : object;
}

// Keeps the objects among the words a bundle sets.
static void bundle_keep_objects(D3d11Context* c, D3d11Bundle* b, u32 index, u32 count) {
    const u32 ranges[][2] = {
        {2, PUBLIC_WORDS}, // after the topology
        {bundle_index(c->draw, c->draw->shaders), bundle_index(c->draw, &c->draw->depth + 1)}};
    for (const u32* range : ranges)
        for (u32 i = range[0]; i < range[1]; i += 2) {
            void* object = *(void**)bundle_word(c, i);
            if (i + 2 <= index || i >= index + count || !object || object == UNSET_POINTER)
                continue;
            d3d11_add_ref(object);
            b->objects.push(object);
        }
}

static void apply_packets(D3d11Context* c);

// Records what changed in the words from `first` to `end`, which are together in memory.
static void bundle_record_state(D3d11Context* c, u32 first, u32 end) {
    D3d11Bundle* b = c->draw->bundle;
    const u32* now = bundle_word(c, first);
    u32* recorded = c->draw->recorded + first;
    u32 count = end - first;
    for (u32 i = 0; i < count;) {
        if (i + 16 <= count && memcmp(now + i, recorded + i, 16 * sizeof(u32)) == 0) {
            i += 16;
            continue;
        }
        u32 from = i;
        while (i < count && now[i] != recorded[i])
            i++;
        if (u32 run = i - from) {
            u32* out = b->words.grow(3 + run);
            out[0] = BUNDLE_SET;
            out[1] = first + from;
            out[2] = run;
            memcpy(out + 3, now + from, run * sizeof(u32));
            memcpy(recorded + from, now + from, run * sizeof(u32));
            bundle_keep_objects(c, b, first + from, run);
        } else {
            i++;
        }
    }
}

// False if the context doesn't record bundles: then the work is to be done.
static bool bundle_record(D3d11Context* c, BundleOp op, u32 a0 = 0, u32 a1 = 0, u32 a2 = 0, u32 a3 = 0,
                          u32 a4 = 0) {
    if (!c->draw->bundle)
        return false;
    apply_packets(c);
    bundle_record_state(c, 0, PUBLIC_WORDS);
    bundle_record_state(c, PUBLIC_WORDS, STATE_WORDS);
    const u32 words[] = {op, a0, a1, a2, a3, a4};
    memcpy(c->draw->bundle->words.grow(ARRAY_COUNT(words)), words, sizeof(words));
    return true;
}

// --- recording ---------------------------------------------------------------------------------------

#define READ_STATE                                                                                           \
    (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)

static void views_changed(D3d11DrawState* s, u32 stage) {
    s->bound.views[stage == STAGE_COMPUTE] = false;
}

// --- packets title code writes -----------------------------------------------------------------------

// Where the registers are in the constant engine's memory, which packets write: each stage has its constant
// buffers, views and samplers together, like Registers, and its unordered access views elsewhere.
#define PACKET_VERTEX_BUFFERS 0x7D70
#define PACKET_PIXEL_WRITES   0x7F70
#define PACKET_COMPUTE_WRITES 0x1370
static const u16 k_packet_stages[STAGE_COUNT] = {0x1C40, 0x2FB0, 0x4320, 0x5690, 0x6A00, 0};

static bool in_part(u32 offset, u32 part, usize size) {
    return offset - part < size;
}

// A register's 16 bytes at `offset`, or nullptr. A view's first half clears its second one, which buffers'
// descriptors don't write.
static u64* packet_target(D3d11DrawState* s, u32 offset) {
    Registers& r = s->registers;
    if (in_part(offset, PACKET_VERTEX_BUFFERS, sizeof(r.vertex_buffers)))
        return (u64*)((u8*)r.vertex_buffers + offset - PACKET_VERTEX_BUFFERS);
    u64* view = nullptr;
    for (u32 stage = 0; stage < STAGE_COUNT && !view; stage++) {
        auto& t = r.stages[stage];
        u32 at = offset - k_packet_stages[stage];
        u32 writes = stage == STAGE_COMPUTE ? PACKET_COMPUTE_WRITES : PACKET_PIXEL_WRITES;
        if (stage >= STAGE_PIXEL && in_part(offset, writes, sizeof(t.unordered_views)))
            view = (u64*)((u8*)t.unordered_views + offset - writes);
        else if (in_part(at, offsetof(Registers, stages[0].views), sizeof(t.views)))
            view = (u64*)((u8*)&t + at);
        else if (at < offsetof(Registers, stages[0].unordered_views))
            return (u64*)((u8*)&t + at);
        if (view)
            views_changed(s, stage);
    }
    if (view && !((usize)((u8*)view - (u8*)r.stages[0].views) % sizeof(r.stages[0].views[0])))
        view[2] = view[3] = 0;
    return view;
}

// Puts what title code wrote since the last time into the registers.
static void apply_packets(D3d11Context* c) {
    D3d11DrawState* s = c->draw;
    const u32 *at = s->packets, *end = c->packets_at;
    if (!end || at == end)
        return;
    while (at < end) {
        u32 h = *at++;
        u32 offset = h & 0xFFFF, words = (h >> 16) + 1;
        for (u32 i = 0; i < words && at < end; i += 4, at += 4) {
            u64* target = packet_target(s, offset + i * 4);
            if (target)
                memcpy(target, at, 16);
            else
                LOG_W_ONCE("d3d11", "a packet writes to an unknown register (0x%08x)", h);
        }
    }
    c->packets_at = s->packets;
}

// Titles that write descriptors straight into the command buffer ask for room with this when they find none.
static u32* WINAPI context_make_ce_space(D3d11Context* self) {
    apply_packets(self);
    self->packets_at = self->draw->packets;
    self->packets_end = self->packets_at + PACKET_WORDS;
    self->packets_low = self->packets_end - 70; // the room titles count on having below it
    return self->packets_at;
}

static Registers& registers(D3d11Context* c) {
    apply_packets(c);
    return c->draw->registers;
}

void d3d11_draw_state_unbound(D3d11Context* c) {
    c->draw->bound.list = nullptr;
}

static const u64* program_view(const D3d11DrawState* s, const ProgramView& v) {
    const auto& stage = s->registers.stages[v.stage];
    return v.constants   ? stage.constant_buffers[v.slot]
           : v.unordered ? stage.unordered_views[v.slot]
                         : stage.views[v.slot];
}

// --- running sample counts ---------------------------------------------------------------------------
//
// Desktop queries count what is drawn while they are open, and lists can't leave one open: each adds its
// result to the total that titles get.
// shortcut: with work between that waits for the GPU at each count, to gather once titles write so many that
// it costs frame time.

#define COUNT_SLOTS 16384 // reused in turn, long after the GPU is done with them
static ID3D12QueryHeap* g_count_heap;
static ID3D12Resource* g_slot_counts;
static ID3D12Resource* g_total_count; // see sample_count.hlsl
static ID3D12RootSignature* g_count_signature;
static ID3D12PipelineState* g_count_pipeline;
static volatile long g_count_slot;

static bool make_sample_counting() {
    ID3D12Device13* device = gpu_device();
    D3D12_QUERY_HEAP_DESC heap = {D3D12_QUERY_HEAP_TYPE_OCCLUSION, COUNT_SLOTS};
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.CS = {k_sample_count_cs, sizeof(k_sample_count_cs)};
    if (FAILED(device->CreateQueryHeap(&heap, IID_PPV_ARGS(&g_count_heap))) ||
        FAILED(device->CreateRootSignature(0, d.CS.pShaderBytecode, d.CS.BytecodeLength,
                                           IID_PPV_ARGS(&g_count_signature))) ||
        (d.pRootSignature = g_count_signature,
         FAILED(device->CreateComputePipelineState(&d, IID_PPV_ARGS(&g_count_pipeline)))))
        FATAL("cannot count samples for a title");
    g_slot_counts = new_buffer(COUNT_SLOTS * 8, D3D12_HEAP_TYPE_DEFAULT, "D3D11 sample counts");
    g_total_count = new_buffer(16, D3D12_HEAP_TYPE_DEFAULT, "D3D11 total sample count");
    return true;
}

static void count_samples(D3d11Context* c) {
    D3d11DrawState* s = c->draw;
    if (s->counting || !g_total_count)
        return;
    s->counting = true;
    s->count_slot = (u32)InterlockedIncrement(&g_count_slot) % COUNT_SLOTS;
    c->list->desktop->BeginQuery(g_count_heap, D3D12_QUERY_TYPE_OCCLUSION, s->count_slot);
    c->list->open_queries++; // the list isn't split meanwhile
}

void d3d11_pause_sample_count(D3d11Context* c) {
    D3d11DrawState* s = c->draw;
    if (!s->counting)
        return;
    s->counting = false;
    ID3D12GraphicsCommandList8* l = c->list->desktop;
    l->EndQuery(g_count_heap, D3D12_QUERY_TYPE_OCCLUSION, s->count_slot);
    c->list->open_queries--;
    l->ResolveQueryData(g_count_heap, D3D12_QUERY_TYPE_OCCLUSION, s->count_slot, 1, g_slot_counts,
                        (u64)s->count_slot * 8);
    d3d11_full_barrier(c);
    l->SetComputeRootSignature(g_count_signature);
    l->SetPipelineState(g_count_pipeline);
    l->SetComputeRootShaderResourceView(0, g_slot_counts->GetGPUVirtualAddress() + (u64)s->count_slot * 8);
    l->SetComputeRootUnorderedAccessView(1, g_total_count->GetGPUVirtualAddress());
    SLUDGE_PIX_GPU(l, "D3D11/Sample count");
    l->Dispatch(1, 1, 1);
    d3d11_full_barrier(c);
    d3d11_draw_state_unbound(c);
}

void d3d11_write_sample_counts(D3d11Context* c, u64 address, u32 stride, u32 units) {
    static INIT_ONCE s_once = INIT_ONCE_STATIC_INIT;
    InitOnceExecuteOnce(
        &s_once, [](PINIT_ONCE, void*, void**) -> BOOL { return make_sample_counting(); }, nullptr, nullptr);
    count_samples(c); // with nothing drawn since the last count there may be no total yet
    d3d11_pause_sample_count(c);
    for (u32 i = 0; units >> i; i++) {
        GpuAddress a;
        if (!(units >> i & 1) ||
            !list_translate_gpu(c->list, address + (u64)i * stride, 8, GPU_WRITE, &a, true))
            continue;
        c->list->desktop->CopyBufferRegion(a.buffer, a.offset, g_total_count, i ? 8 : 0, 8);
        if (!a.permanent)
            a.buffer->Release();
        list_note_written_at(c->list, address + (u64)i * stride, 8);
    }
    c->draw->writes_pending = true;
}

// --- render targets in 10-bit floats -----------------------------------------------------------------

static SRWLOCK g_float_10_lock = SRWLOCK_INIT;
static ID3D12RootSignature* g_float_10_signature;
static ID3D12PipelineState* g_float_10_pipelines[2][4]; // unpacking and packing, by log2 of the sample count

static ID3D12PipelineState* float_10_pipeline(bool pack, u32 samples) {
    u32 log2_samples = 0;
    while (samples >> (log2_samples + 1))
        log2_samples++;
    AcquireSRWLockExclusive(&g_float_10_lock);
    ID3D12PipelineState** pipeline = &g_float_10_pipelines[pack][log2_samples];
    if (!*pipeline) {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
        d.VS = {k_mip_vs, sizeof(k_mip_vs)};
        if (pack)
            d.PS = samples > 1
                       ? D3D12_SHADER_BYTECODE{k_float_10_pack_samples_ps, sizeof(k_float_10_pack_samples_ps)}
                       : D3D12_SHADER_BYTECODE{k_float_10_pack_ps, sizeof(k_float_10_pack_ps)};
        else
            d.PS = samples > 1 ? D3D12_SHADER_BYTECODE{k_float_10_unpack_samples_ps,
                                                       sizeof(k_float_10_unpack_samples_ps)}
                               : D3D12_SHADER_BYTECODE{k_float_10_unpack_ps, sizeof(k_float_10_unpack_ps)};
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = pack ? DXGI_FORMAT_R10G10B10A2_UINT : DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.SampleDesc.Count = samples;
        HRESULT hr = S_OK;
        if (!g_float_10_signature)
            hr = gpu_device()->CreateRootSignature(0, k_float_10_pack_ps, sizeof(k_float_10_pack_ps),
                                                   IID_PPV_ARGS(&g_float_10_signature));
        d.pRootSignature = g_float_10_signature;
        if (SUCCEEDED(hr))
            hr = gpu_device()->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(pipeline));
        if (FAILED(hr))
            FATAL("cannot make the pipeline for targets in 10-bit floats (0x%08lx)", (unsigned long)hr);
    }
    ReleaseSRWLockExclusive(&g_float_10_lock);
    return *pipeline;
}

// Draws a twin's contents into its texture, or the other way around.
// shortcut: occlusion queries the title has open count these pixels, suspend them if one relies on it.
static void convert_float_10(D3d11Context* c, D3d11Resource* twin, bool pack) {
    d3d11_pause_sample_count(c);
    const D3d11Float10* f = twin->twin_of;
    const D3D11_TEXTURE2D_DESC& t = twin->texture2d.desktop;
    D3d11Resource* from = pack ? twin : f->texture;
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {pack ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R10G10B10A2_UINT,
                                         D3D12_SRV_DIMENSION_TEXTURE2D,
                                         D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
    d.Texture2D.MipLevels = 1;
    if (t.SampleDesc.Count > 1)
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
    Descriptors table = take_descriptors(c, 1);
    write_texture_srv(g_d3d11_device->d3d12, from->d3d12, &d, 0, table.cpu);
    d3d11_use(c, from, READ_STATE);
    d3d11_use(c, pack ? f->texture : twin, D3D12_RESOURCE_STATE_RENDER_TARGET);
    list_om_set_render_targets(c->list, 1, pack ? &f->packed : &f->target, FALSE, nullptr);
    D3D12_VIEWPORT viewport = {0, 0, (f32)t.Width, (f32)t.Height, 0, 1};
    D3D12_RECT scissor = {0, 0, (LONG)t.Width, (LONG)t.Height};
    ID3D12PipelineState* pipeline = float_10_pipeline(pack, t.SampleDesc.Count);
    ID3D12GraphicsCommandList8* l = c->list->desktop;
    l->SetDescriptorHeaps(1, &table.heap);
    SLUDGE_PIX_GPU(l, "D3D11/Float10 conversion");
    l->SetGraphicsRootSignature(g_float_10_signature);
    l->SetGraphicsRootDescriptorTable(0, table.gpu);
    l->SetPipelineState(pipeline);
    l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    l->RSSetViewports(1, &viewport);
    l->RSSetScissorRects(1, &scissor);
    l->DrawInstanced(3, 1, 0, 0);
    list_om_set_render_targets(c->list, 0, nullptr, FALSE, nullptr);
    d3d11_draw_state_unbound(c);
}

void d3d11_float_10_use(D3d11Context* c, D3d11Resource* twin, bool writes, bool replaces) {
    D3d11DrawState* s = c->draw;
    for (u32 i = 0; i < s->float_10_count; i++)
        if (s->float_10[i].twin == twin) {
            s->float_10[i].written |= writes;
            return;
        }
    if (s->float_10_count == ARRAY_COUNT(s->float_10))
        d3d11_float_10_finish(c);
    if (!replaces) {
        if (s->writes_pending) // maybe to the texture's memory
            d3d11_full_barrier(c);
        s->writes_pending = false;
        convert_float_10(c, twin, false);
    }
    d3d11_add_ref(twin->twin_of->texture);
    s->float_10[s->float_10_count++] = {twin, writes};
}

void d3d11_float_10_finish(D3d11Context* c) {
    D3d11DrawState* s = c->draw;
    for (u32 i = 0; i < s->float_10_count; i++) {
        D3d11Resource* twin = s->float_10[i].twin;
        if (s->float_10[i].written) {
            convert_float_10(c, twin, true);
            s->writes_pending = true;
        }
        d3d11_release(twin->twin_of->texture);
    }
    s->float_10_count = 0;
}

// Before draws to other targets than the last ones: the twins that aren't among them are finished with.
static void finish_unbound_float_10(D3d11Context* c) {
    D3d11DrawState* s = c->draw;
    if (s->bound.targets && s->bound.list)
        return;
    for (u32 i = 0; i < s->float_10_count; i++) {
        bool bound = false;
        for (u32 k = 0; k < s->target_count; k++)
            bound |= s->targets[k] && s->targets[k]->resource == s->float_10[i].twin;
        if (!bound) {
            d3d11_float_10_finish(c);
            return;
        }
    }
}

static bool reads_texture(const Program* p, const ProgramView& v) {
    return !p->translated || v.image;
}

// Has the bound targets' textures in the states the draw needs. Returns the depth target.
static D3D12_CPU_DESCRIPTOR_HANDLE use_targets(D3d11Context* c, const Program* p) {
    D3d11DrawState* s = c->draw;
    finish_unbound_float_10(c);
    for (u32 i = 0; i < s->target_count; i++)
        if (s->targets[i] && s->targets[i]->resource->twin_of)
            d3d11_float_10_use(c, s->targets[i]->resource, true, false);
    for (u32 i = 0; i < s->target_count; i++)
        if (s->targets[i])
            d3d11_use(c, s->targets[i]->resource, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE depth = {};
    if (s->depth) {
        // The console tests against depth its shaders read; the desktop only through read-only views.
        bool read = s->depth->read_only;
        for (u32 i = 0; i < p->view_count && !read; i++) {
            D3d11TextureView v;
            read = !p->views[i].unordered && reads_texture(p, p->views[i]) &&
                   d3d11_texture_view(program_view(s, p->views[i]), &v) && v.resource == s->depth->resource;
        }
        depth = read ? s->depth->read_only_target : s->depth->target;
        d3d11_use(c, s->depth->resource,
                  read ? READ_STATE | D3D12_RESOURCE_STATE_DEPTH_READ : D3D12_RESOURCE_STATE_DEPTH_WRITE);
    }
    return depth;
}

static void bind_targets(D3d11Context* c, D3D12_CPU_DESCRIPTOR_HANDLE depth) {
    D3d11DrawState* s = c->draw;
    if (s->bound.targets && s->bound.depth.ptr == depth.ptr)
        return;
    D3D12_CPU_DESCRIPTOR_HANDLE targets[ARRAY_COUNT(s->targets)];
    for (u32 i = 0; i < s->target_count; i++)
        targets[i] = s->targets[i] ? s->targets[i]->target : d3d11_null_target();
    list_om_set_render_targets(c->list, s->target_count, targets, FALSE, depth.ptr ? &depth : nullptr);
    s->bound.targets = true;
    s->bound.depth = depth;
}

static bool is_target(const D3d11DrawState* s, const D3d11Resource* r) {
    for (u32 i = 0; i < s->target_count; i++)
        if (s->targets[i] && s->targets[i]->resource == r)
            return true;
    return s->depth && s->depth->resource == r;
}

static void use_views(D3d11Context* c, const Program* p, bool compute) {
    D3d11DrawState* s = c->draw;
    for (u32 i = 0; i < p->view_count; i++) {
        const u64* h = program_view(s, p->views[i]);
        bool unordered = p->views[i].unordered;
        D3d11TextureView v;
        if (!reads_texture(p, p->views[i]) || !d3d11_texture_view(h, &v))
            continue;
        target_tiles_touch(v.resource->d3d12);
        if (!compute && is_target(s, v.resource)) {
            if (!s->depth || v.resource != s->depth->resource)
                LOG_W_ONCE("d3d11", "a texture is read while it is a render target");
            continue;
        }
        if (v.resource->twin_of)
            d3d11_float_10_use(c, v.resource, false, false);
        d3d11_use(c, v.resource, unordered ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : READ_STATE);
        if (!unordered)
            d3d11_follow_gpu_writes(c, v.resource);
    }
    for (u32 i = 0; p->writes && i < p->view_count; i++) {
        const u64* h = program_view(s, p->views[i]);
        u32 stride = (u32)(h[0] >> 48) & 0x3FFF;
        if (p->views[i].unordered && h[2] != D3D11_TEXTURE_DESCRIPTOR)
            d3d11_note_gpu_write(c, h[0] & D3D11_DESCRIPTOR_ADDRESS_MASK,
                                 (u64)(u32)h[1] * (stride ? stride : 1));
    }
}

// Writes the desktop view of a buffer that needs a descriptor: typed ones, and those with a counter.
static void write_buffer_view(D3d11Context* c, const u64 h[4], const ProgramView& v,
                              D3D12_CPU_DESCRIPTOR_HANDLE out) {
    u64 address = h[0] & D3D11_DESCRIPTOR_ADDRESS_MASK;
    DXGI_FORMAT format = v.dimension ? (DXGI_FORMAT)(u32)h[3] : DXGI_FORMAT_UNKNOWN;
    if (v.dimension && !format) // composed
        format = d3d11_hardware_format((u32)(h[1] >> 47) & 0xF, (u32)(h[1] >> 44) & 7);
    u32 stride = v.dimension ? format_info(format).bytes_per_element : v.stride;
    u32 records = (u32)h[1];
    GpuAddress a;
    MemRange range;
    if (address && stride && mem_query_range((void*)address, &range)) {
        u64 room = (u64)range.base + range.size - address;
        records = (u32)min((u64)records, room / stride);
        if (records && list_translate_gpu(c->list, address, (u64)records * stride,
                                          v.unordered ? GPU_WRITE : GPU_READ, &a, true)) {
            if (a.offset % stride) {
                LOG_W_ONCE("d3d11", "a view of a buffer that isn't aligned to its %u byte elements", stride);
            } else if (v.unordered) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC d = {format, D3D12_UAV_DIMENSION_BUFFER};
                u32 counter = v.dimension ? 0 : descriptor_counter(h);
                d.Buffer = {a.offset / stride, records, v.dimension ? 0 : stride,
                            (u64)counter * COUNTER_STRIDE};
                gpu_device()->CreateUnorderedAccessView(a.buffer, v.dimension ? nullptr : g_counters, &d,
                                                        out);
            } else {
                D3D12_SHADER_RESOURCE_VIEW_DESC d = {format, D3D12_SRV_DIMENSION_BUFFER,
                                                     D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
                d.Buffer = {a.offset / stride, records};
                gpu_device()->CreateShaderResourceView(a.buffer, &d, out);
            }
            bool viewed = a.offset % stride == 0;
            if (!a.permanent && a.buffer)
                a.buffer->Release();
            if (viewed)
                return;
        }
    }
    gpu_device()->CopyDescriptorsSimple(
        1, out, null_view(v.unordered, v.dimension ? v.dimension : (u32)D3D12_UAV_DIMENSION_BUFFER),
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

static u64 descriptor_bytes(const u64* h) {
    u32 stride = (u32)(h[0] >> 48) & 0x3FFF;
    return (u64)(u32)h[1] * (stride ? stride : 1);
}

// The desktop address of the buffer a descriptor shows, for bindings that state no size. They reach
// ROOT_VIEW_REACH: larger buffers are translated whole, as far as their memory goes.
static u64 buffer_address(D3d11Context* c, const u64* h, GpuAccess access) {
    u64 address = h[0] & D3D11_DESCRIPTOR_ADDRESS_MASK;
    u64 size = descriptor_bytes(h);
    MemRange range;
    if (!address)
        return 0;
    if (size <= ROOT_VIEW_REACH || !mem_query_range((void*)address, &range))
        return list_root_view_address(c->list, address, access);
    return list_translate_address(c->list, address, min(size, (u64)range.base + range.size - address),
                                  access);
}

// The desktop address constants at `address` are read from: `size` bytes, as many as the shader declares.
static u64 constants_address(D3d11Context* c, u64 address, u32 size) {
    if (address % D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT == 0)
        return list_root_view_address(c->list, address, GPU_READ, true);
    // The console reads constants at any multiple of 16 bytes, which only the CPU places so.
    u8* copy;
    ID3D12Resource* buffer;
    u64 offset;
    if (!mem_is_mapped((void*)address, size) ||
        !console_allocator_upload(c->list->allocator, size, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT,
                                  &copy, &buffer, &offset))
        return 0;
    memcpy(copy, (void*)address, size);
    return buffer->GetGPUVirtualAddress() + offset;
}

// The root signature, heaps and arguments of the program.
static void bind_program(D3d11Context* c, ID3D12GraphicsCommandList8* l, const Program* p, bool compute) {
    D3d11DrawState* s = c->draw;
    Bound& b = s->bound;
    Descriptors table = {};
    if (p->view_count && (!b.views[compute] || b.program[compute] != p))
        table = take_descriptors(c, p->view_count);
    ID3D12DescriptorHeap* heap = table.heap ? table.heap : b.heap ? b.heap : take_descriptors(c, 0).heap;
    if (b.heap != heap) {
        ID3D12DescriptorHeap* heaps[] = {heap, g_sampler_heap};
        l->SetDescriptorHeaps(2, heaps);
        b.heap = heap;
        b.views[!compute] = false;
        memset(b.roots, 0xFF, sizeof(b.roots)); // sampler tables among them
    }
    if (b.program[compute] != p) {
        compute ? l->SetComputeRootSignature(p->signature) : l->SetGraphicsRootSignature(p->signature);
        b.program[compute] = p;
        memset(b.roots[compute], 0xFF, sizeof(b.roots[compute]));
    }
    for (u32 i = 0; i < p->parameter_count; i++) {
        const Parameter& q = p->parameters[i];
        const auto& stage = s->registers.stages[q.stage];
        u64& root = b.roots[compute][i];
        switch (q.kind) {
        case PARAMETER_CONSTANTS: {
            u64 address = stage.constant_buffers[q.slot][0] & D3D11_DESCRIPTOR_ADDRESS_MASK;
            if (root == address)
                break;
            root = address;
            u64 at = address ? constants_address(c, address, q.value) : 0;
            at = at ? at : g_zeros->GetGPUVirtualAddress();
            compute ? l->SetComputeRootConstantBufferView(i, at)
                    : l->SetGraphicsRootConstantBufferView(i, at);
            break;
        }
        case PARAMETER_READ:
        case PARAMETER_WRITE: {
            bool write = q.kind == PARAMETER_WRITE;
            const u64* h = (write ? stage.unordered_views : stage.views)[q.slot];
            // Another view of the same address may reach further.
            u64 pages = min(ALIGN_UP(descriptor_bytes(h), MEM_PAGE_SIZE) >> MEM_PAGE_SHIFT, (u64)0xFFFF);
            u64 key = (h[0] & D3D11_DESCRIPTOR_ADDRESS_MASK) | pages << 48;
            if (root == key)
                break;
            root = key;
            u64 at = buffer_address(c, h, write ? GPU_WRITE : GPU_READ);
            if (write) {
                at = at ? at : g_discard->GetGPUVirtualAddress();
                compute ? l->SetComputeRootUnorderedAccessView(i, at)
                        : l->SetGraphicsRootUnorderedAccessView(i, at);
            } else {
                at = at ? at : g_zeros->GetGPUVirtualAddress();
                compute ? l->SetComputeRootShaderResourceView(i, at)
                        : l->SetGraphicsRootShaderResourceView(i, at);
            }
            break;
        }
        case PARAMETER_SAMPLER: {
            u64 index = sampler_index(stage.samplers[q.slot], q.comparison);
            if (root == index)
                break;
            root = index;
            D3D12_GPU_DESCRIPTOR_HANDLE at = {g_sampler_heap->GetGPUDescriptorHandleForHeapStart().ptr +
                                              index * g_sampler_stride};
            compute ? l->SetComputeRootDescriptorTable(i, at) : l->SetGraphicsRootDescriptorTable(i, at);
            break;
        }
        case PARAMETER_VIEWS:
            if (table.heap) {
                D3D12_GPU_DESCRIPTOR_HANDLE at = {table.gpu.ptr + (u64)q.value * g_view_stride};
                compute ? l->SetComputeRootDescriptorTable(i, at) : l->SetGraphicsRootDescriptorTable(i, at);
            }
            break;
        }
    }
    if (!table.heap)
        return;
    for (u32 i = 0; i < p->view_count; i++) {
        const ProgramView& v = p->views[i];
        const u64* h = program_view(s, v);
        D3D12_CPU_DESCRIPTOR_HANDLE out = {table.cpu.ptr + (usize)i * g_view_stride};
        D3d11TextureView texture;
        if (!v.dimension || v.dimension == D3D12_SRV_DIMENSION_BUFFER)
            write_buffer_view(c, h, v, out);
        else
            gpu_device()->CopyDescriptorsSimple(
                1, out,
                d3d11_texture_view(h, &texture) ? texture.desktop : null_view(v.unordered, v.dimension),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    b.views[compute] = true;
}

// Where the read-only view of a slot of a heap for translated programs goes (SHADER_READ_VIEW_OFFSET); null
// where slots have none.
static D3D12_CPU_DESCRIPTOR_HANDLE read_view(D3D12_CPU_DESCRIPTOR_HANDLE slot) {
    if (!gpu_read_views())
        return {};
    return {slot.ptr + (usize)SHADER_READ_VIEW_OFFSET * g_view_stride};
}

// Copies `view`, which shows no buffer, to a slot of such a heap.
static void copy_translated_view(D3D12_CPU_DESCRIPTOR_HANDLE slot, D3D12_CPU_DESCRIPTOR_HANDLE view) {
    gpu_device()->CopyDescriptorsSimple(1, slot, view, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    if (D3D12_CPU_DESCRIPTOR_HANDLE read = read_view(slot); read.ptr)
        gpu_device()->CopyDescriptorsSimple(1, read, null_view(false, D3D12_SRV_DIMENSION_BUFFER),
                                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

// Writes the view of a buffer for translated programs, and the first four dwords of the descriptor its shadow
// record holds. Returns the record's last dword.
static u32 write_translated_buffer(D3d11Context* c, const u64* h, const ProgramView& v,
                                   D3D12_CPU_DESCRIPTOR_HANDLE out, u32 record[4]) {
    u64 address = h[0] & D3D11_DESCRIPTOR_ADDRESS_MASK;
    u32 stride = (u32)(h[0] >> 48) & 0x3FFF, records = (u32)h[1], element = SHADOW_ELEMENT_FLOAT;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    if (v.typed) {
        format = (DXGI_FORMAT)(u32)h[3];
        if (!format) // composed
            format = d3d11_hardware_format((u32)(h[1] >> 47) & 0xF, (u32)(h[1] >> 44) & 7);
        element = format == DXGI_FORMAT_R32G32B32_FLOAT ? (u32)SHADOW_ELEMENT_FLOAT3
                                                        : (u32)desktop_view_element(format);
        stride = format ? format_info(format).bytes_per_element : 0;
        records = format ? records : 0; // the hardware reads zeros without one
    }
    shadow_buffer_descriptor(address, stride, records, record);
    // The programs that load through it turn the bytes around.
    u32 swap = (u32)(h[0] >> (32 + GFX7_BUFFER_SWAP_SHIFT)) & 3;
    if (!v.typed)
        record[1] |= swap << GFX7_BUFFER_SWAP_SHIFT;
    else if (swap && address)
        LOG_W_ONCE("d3d11", "a typed buffer in byte order %u is accessed as it is", swap);
    u32 kind = SHADOW_VIEW_UAV | element << SHADER_SHADOW_ELEMENT_SHIFT;
    if (!v.unordered)
        kind |= SHADER_SHADOW_READ_ONLY;
    bool raw = !v.typed || element == SHADOW_ELEMENT_FLOAT3;
    MemRange range;
    GpuAddress a;
    if (address && records && mem_query_range((void*)address, &range)) {
        u64 bytes = min((u64)records * (stride ? stride : 1), (u64)range.base + range.size - address);
        if (list_translate_gpu(c->list, address, bytes, v.unordered ? GPU_WRITE : GPU_READ, &a, true)) {
            u64 first;
            u32 count;
            bool viewed = true;
            if (raw) {
                viewed = raw_view_range(a.offset, bytes, &first, &count) != RAW_VIEW_UNALIGNED;
                if (viewed)
                    write_raw_uav_descriptor(a.buffer, first, count, out, read_view(out));
                kind |= (u32)(a.offset & SHADER_RAW_VIEW_BIAS_MASK) << SHADER_SHADOW_BIAS_SHIFT;
            } else if (stride && a.offset % stride == 0) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC d = {format_desktop_uav(format), D3D12_UAV_DIMENSION_BUFFER};
                d.Buffer = {a.offset / stride, (u32)(bytes / stride)};
                gpu_device()->CreateUnorderedAccessView(a.buffer, nullptr, &d, out);
                write_read_view(a.buffer, d, read_view(out));
                if (format == DXGI_FORMAT_R32_UINT || format == DXGI_FORMAT_R32_SINT)
                    kind |= SHADER_SHADOW_BUFFER_R32;
            } else {
                viewed = false;
            }
            if (!a.permanent && a.buffer)
                a.buffer->Release();
            if (viewed)
                return kind;
            LOG_W_ONCE("d3d11", "a view of a buffer that isn't aligned to its elements (%u bytes)", stride);
        }
    }
    record[2] = 0; // no elements
    if (raw)
        write_raw_uav_descriptor(nullptr, 0, 1, out, read_view(out));
    else
        copy_translated_view(out, null_view(true, D3D12_UAV_DIMENSION_BUFFER));
    return kind;
}

static void write_translated_tables(D3d11Context* c, const Program* p, const Descriptors& table) {
    for (u32 i = 0; i < p->view_count; i++) {
        const ProgramView& v = p->views[i];
        const u64* h = program_view(c->draw, v);
        D3D12_CPU_DESCRIPTOR_HANDLE out = {table.cpu.ptr + (usize)v.place * g_view_stride};
        u32 record[2][SHADER_SHADOW_RECORD_BYTES / sizeof(u32)] = {};
        u32* data = record[0] + SHADER_SHADOW_DATA_OFFSET / 4;
        if (v.address) {
            // The program makes a descriptor of its own from it, for less memory than a page has.
            gpu_page_tables_route((h[0] & IMAGE_ADDRESS_MASK) << 8);
            memcpy(data, h, sizeof(h[0]));
            write_raw_uav_descriptor(nullptr, 0, 1, out, read_view(out));
        } else if (!v.image) {
            record[0][SHADER_SHADOW_KIND_OFFSET / 4] = write_translated_buffer(c, h, v, out, data);
        } else {
            D3d11TranslatedView view;
            if (d3d11_translated_view(h, &view)) {
                memcpy(data, view.descriptor, SHADER_SHADOW_DESCRIPTOR_BYTES);
                record[0][SHADER_SHADOW_KIND_OFFSET / 4] = view.kind;
                memcpy(record[1], record[0], sizeof(record[0]));
            } else {
                view.desktop[0] = view.desktop[1] = null_view(v.unordered, v.dimension);
            }
            for (u32 k = 0; k < 2; k++)
                copy_translated_view({out.ptr + (usize)k * g_view_stride}, view.desktop[k]);
        }
        memcpy(table.shadow + v.place * SHADER_SHADOW_RECORD_BYTES, record,
               (v.image ? 2 : 1) * SHADER_SHADOW_RECORD_BYTES);
    }
}

// The same as bind_program for translated ones.
static void bind_translated(D3d11Context* c, ID3D12GraphicsCommandList8* l, const Program* p, bool compute,
                            u32 base_vertex = 0, u32 first_instance = 0) {
    D3d11DrawState* s = c->draw;
    Bound& b = s->bound;
    bool same = b.program[compute] == p && b.views[compute];
    for (u32 i = 0, n = 0; i < p->view_count; i++) {
        if (!p->views[i].constants)
            continue;
        const u64* h = program_view(s, p->views[i]);
        u64* bound = b.constants[compute][n++];
        same &= bound[0] == h[0] && bound[1] == h[1];
        memcpy(bound, h, sizeof(b.constants[0][0]));
    }
    u32 user_data[2][TRANSLATED_USER_DWORDS];
    memcpy(user_data, b.user_data[compute], sizeof(user_data));
    bool bound = b.program[compute] && b.program[compute]->translated;
    if (!same) {
        Descriptors table = take_descriptors(c, p->slot_count, true);
        write_translated_tables(c, p, table);
        user_data[0][compute ? TRANSLATED_TABLE : TRANSLATED_VERTEX_TABLE] =
            (table.first + p->first_slot[0]) * TRANSLATED_RESOURCE_BYTES;
        user_data[1][TRANSLATED_TABLE] = (table.first + p->first_slot[1]) * TRANSLATED_RESOURCE_BYTES;
        // Signatures of programs that index the heaps are set after these.
        if (b.heap != table.heap) {
            ID3D12DescriptorHeap* heaps[] = {table.heap, g_sampler_heap};
            l->SetDescriptorHeaps(2, heaps);
            b.heap = table.heap;
            b.program[!compute] = nullptr;
            bound = false;
        }
        if (!bound) {
            compute ? l->SetComputeRootSignature(p->signature) : l->SetGraphicsRootSignature(p->signature);
            u64 misses = gpu_directory_misses_address(), directory = gpu_directory_address();
            if (compute) {
                l->SetComputeRootShaderResourceView(TRANSLATED_SHADOW, table.shadow_address);
                l->SetComputeRootUnorderedAccessView(TRANSLATED_MISSES, misses);
                l->SetComputeRootShaderResourceView(TRANSLATED_DIRECTORY, directory);
            } else {
                l->SetGraphicsRootShaderResourceView(TRANSLATED_SHADOW, table.shadow_address);
                l->SetGraphicsRootUnorderedAccessView(TRANSLATED_MISSES, misses);
                l->SetGraphicsRootShaderResourceView(TRANSLATED_DIRECTORY, directory);
            }
        }
        b.program[compute] = p;
        b.views[compute] = true;
    }
    if (!compute) {
        user_data[0][TRANSLATED_BASE_VERTEX] = base_vertex;
        user_data[0][TRANSLATED_FIRST_INSTANCE] = first_instance;
    }
    for (u32 i = 0; i < p->parameter_count; i++) {
        const Parameter& q = p->parameters[i];
        user_data[q.stage == STAGE_PIXEL][q.value] =
            sampler_index(s->registers.stages[q.stage].samplers[q.slot], q.comparison) *
            TRANSLATED_SAMPLER_BYTES;
    }
    for (u32 i = 0; i < (compute ? 1u : 2u); i++) {
        if (bound && memcmp(user_data[i], b.user_data[compute][i], sizeof(user_data[i])) == 0)
            continue;
        memcpy(b.user_data[compute][i], user_data[i], sizeof(user_data[i]));
        u32 parameter = i ? TRANSLATED_PIXEL_USER_DATA : TRANSLATED_USER_DATA;
        compute ? l->SetComputeRoot32BitConstants(parameter, TRANSLATED_USER_DWORDS, user_data[i], 0)
                : l->SetGraphicsRoot32BitConstants(parameter, TRANSLATED_USER_DWORDS, user_data[i], 0);
    }
}

// What draws and dispatches have in common: barriers, and what is bound known to be on the list.
static ID3D12GraphicsCommandList8* prepare(D3d11Context* c, const Program* p, bool compute) {
    D3d11DrawState* s = c->draw;
    D3D12_CPU_DESCRIPTOR_HANDLE depth = {};
    if (!compute)
        depth = use_targets(c, p);
    else
        d3d11_float_10_finish(c);
    use_views(c, p, compute);
    if (s->writes_pending && !(compute && s->title_orders_dispatches)) {
        console_record_full_barrier(c->list->desktop);
        s->writes_pending = false;
    }
    s->writes_pending |= p->writes;
    if (s->bound.list != c->list->desktop.list) {
        memset(&s->bound, 0, sizeof(s->bound));
        s->bound.list = c->list->desktop;
    }
    if (!compute) {
        bind_targets(c, depth);
        count_samples(c);
    }
    return s->bound.list;
}

#define HARDWARE_PRIMITIVE_TYPE(topology) ((u32)((topology) >> 41) & 0x3F)
#define HARDWARE_TRIANGLE_FAN             5
#define HARDWARE_RECTANGLE_LIST           0x11
#define HARDWARE_QUAD_LIST                0x13

// The topology in the hardware's number for it (VGT_PRIMITIVE_TYPE, with a patch's control points).
// D3D_PRIMITIVE_TOPOLOGY_UNDEFINED for those the desktop doesn't have.
static u32 desktop_topology(u64 hardware) {
    u32 type = HARDWARE_PRIMITIVE_TYPE(hardware);
    switch (type) {
    case 1: // points
    case 2: // line lists
    case 3: // line strips
    case 4: // triangle lists
    case 0xA:
    case 0xB:
    case 0xC:
    case 0xD: // the same with adjacency
        return type;
    case 6:
        return D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
    case HARDWARE_TRIANGLE_FAN: // see draw_expanded
    case HARDWARE_QUAD_LIST:
    case HARDWARE_RECTANGLE_LIST: // a geometry shader makes them of triangles
        return D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    case 9:
        return D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST - 1 + ((u32)(hardware >> 52) & 0x3F);
    default:
        return D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    }
}

static D3D12_PRIMITIVE_TOPOLOGY_TYPE topology_type(u32 topology) {
    if (topology >= D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST)
        return D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    switch (topology) {
    case D3D_PRIMITIVE_TOPOLOGY_POINTLIST:
        return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
    case D3D_PRIMITIVE_TOPOLOGY_LINELIST:
    case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP:
    case D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ:
    case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ:
        return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
    default:
        return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    }
}

static void bind_vertex_buffers(D3d11Context* c, ID3D12GraphicsCommandList8* l, u32 mask) {
    D3d11DrawState* s = c->draw;
    for (u32 left = mask; left; left &= left - 1) {
        unsigned long i;
        _BitScanForward(&i, left);
        const u64* h = s->registers.vertex_buffers[i];
        u64 address = h[0] & D3D11_DESCRIPTOR_ADDRESS_MASK;
        u32 stride = (u32)(h[0] >> 48) & 0x3FFF;
        u64 bytes = min(descriptor_bytes(h), (u64)0xFFFFFFFF);
        D3D12_VERTEX_BUFFER_VIEW v = {address, (u32)bytes, stride};
        D3D12_VERTEX_BUFFER_VIEW& bound = s->bound.vertex_buffers[i];
        if (s->bound.vertex_buffer_mask & 1u << i && memcmp(&v, &bound, sizeof(v)) == 0)
            continue;
        bound = v;
        s->bound.vertex_buffer_mask |= 1u << i;
        v.BufferLocation = buffer_address(c, h, GPU_READ);
        if (!v.BufferLocation)
            v = {};
        l->IASetVertexBuffers(i, 1, &v);
    }
}

// Draws record on what this returns, or not at all if it is null.
static ID3D12GraphicsCommandList8* prepare_draw(D3d11Context* c, bool indexed, u32 base_vertex = 0,
                                                u32 first_instance = 0) {
    apply_packets(c);
    D3d11DrawState* s = c->draw;
    s->shaders[STAGE_VERTEX] = (D3d11Shader*)c->vertex_shader;
    s->shaders[STAGE_PIXEL] = (D3d11Shader*)c->pixel_shader;
    const D3d11InputLayout* layout = (const D3d11InputLayout*)c->input_layout;
    u32 topology = desktop_topology(c->topology);
    if (!s->shaders[STAGE_VERTEX])
        return nullptr;
    if (!topology) {
        LOG_W_ONCE("d3d11", "draws with primitives of hardware type %u aren't supported",
                   HARDWARE_PRIMITIVE_TYPE(c->topology));
        return nullptr;
    }
    D3d11Shader* shaders[STAGE_COUNT] = {};
    memcpy(shaders, s->shaders, GRAPHICS_STAGES * sizeof(*shaders));
    const Program* p = find_program(shaders);
    if (!p->signature)
        return nullptr;
    ID3D12GraphicsCommandList8* l = prepare(c, p, false);
    Bound& b = s->bound;

    PipelineKey key = {};
    key.program = p->id;
    key.layout = layout ? layout->id : 0;
    key.blend = s->blend ? s->blend->id : 0;
    key.rasterizer = s->rasterizer ? s->rasterizer->id : 0;
    key.depth_stencil = s->depth_stencil ? s->depth_stencil->id : 0;
    key.outputs = c->list->state.outputs;
    key.outputs.rect_list = HARDWARE_PRIMITIVE_TYPE(c->topology) == HARDWARE_RECTANGLE_LIST;
    if (key.outputs.rect_list && !p->translated) {
        LOG_W_ONCE("d3d11", "rectangles are drawn with translated shaders only");
        return nullptr;
    }
    if (!key.outputs.sample_count)
        key.outputs.sample_count = 1;
    if (s->sample_mask != (s->sample_mask & 0xFFFF) * 0x0001000100010001ull)
        LOG_W_ONCE("d3d11", "sample masks that differ between a quad's pixels aren't supported");
    key.sample_mask = (u32)s->sample_mask & ((1u << key.outputs.sample_count) - 1);
    key.topology_type = topology_type(topology);
    if (indexed && !s->no_index_reset &&
        (topology == D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP || topology == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP))
        key.strip_cut = s->index_format == DXGI_FORMAT_R16_UINT
                            ? D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF
                            : D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF;
    if (memcmp(&key, &s->key, sizeof(key)) != 0) {
        if (!cache_find(&g_pipelines, &key, (void**)&s->pipeline))
            s->pipeline = (ID3D12PipelineState*)cache_add(&g_pipelines, &key,
                                                          make_pipeline(s, p, shaders, layout, key));
        s->key = key;
    }
    if (!s->pipeline)
        return nullptr;
    if (b.pipeline != s->pipeline) {
        l->SetPipelineState(s->pipeline);
        b.pipeline = s->pipeline;
    }
    p->translated ? bind_translated(c, l, p, false, base_vertex, first_instance)
                  : bind_program(c, l, p, false);
    if (b.topology != topology) {
        l->IASetPrimitiveTopology((D3D12_PRIMITIVE_TOPOLOGY)topology);
        b.topology = topology;
    }
    if (layout)
        bind_vertex_buffers(c, l, layout->buffer_mask);
    if (!b.fixed) {
        D3D12_RECT scissors[ARRAY_COUNT(s->scissors)] = {};
        bool scissor = s->rasterizer && s->rasterizer->rasterizer.ScissorEnable;
        for (u32 i = 0; i < s->viewport_count; i++)
            if (!scissor)
                scissors[i] = {0, 0, D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION,
                               D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION};
            else if (i < s->scissor_count)
                scissors[i] = s->scissors[i];
        D3D12_VIEWPORT viewports[ARRAY_COUNT(s->viewports)];
        for (u32 i = 0; i < s->viewport_count; i++) {
            viewports[i] = s->viewports[i];
            if (s->integer_pixel_centers) {
                viewports[i].TopLeftX += 0.5f;
                viewports[i].TopLeftY += 0.5f;
            }
            if (s->window_offset_used) {
                viewports[i].TopLeftX += s->window_offset[0];
                viewports[i].TopLeftY += s->window_offset[1];
            }
        }
        l->RSSetViewports(s->viewport_count, viewports);
        l->RSSetScissorRects(s->viewport_count, scissors);
        l->OMSetBlendFactor(s->blend_factor);
        l->OMSetStencilRef(s->stencil_ref);
        l->OMSetDepthBounds(s->depth_bounds[0], s->depth_bounds[1]);
        b.fixed = true;
    }
    return l;
}

// Which of a dword's bytes the hardware fetches for each of an index's, as an exclusive or.
#define INDEX_SWAP_COUNT 4
static const u8 k_index_swaps[INDEX_SWAP_COUNT] = {0, 1, 3, 2}; // none, in 16 bits, in 32 bits, halves

// The i-th of the indices at `indices` in the desktop's byte order.
template <typename T> static T fetch_index(const T* indices, u32 i, u32 swap) {
    // Bytes that change places in a 16-bit unit turn an index around, larger moves are between indices too.
    T v = *(const T*)((u64)(indices + i) ^ swap / sizeof(T) * sizeof(T));
    u32 byte_move = swap % sizeof(T);
    if (sizeof(T) == 2)
        return byte_move ? (T)_byteswap_ushort((u16)v) : v;
    return (T)(byte_move == 3   ? _byteswap_ulong(v)
               : byte_move == 2 ? _rotl(v, 16)
               : byte_move == 1 ? _rotl(_byteswap_ulong(v), 16)
                                : v);
}

// A copy of `count` indices at `address` in the desktop's byte order, with the desktop's reset index. Returns
// its address, 0 without memory for it.
template <typename T>
static u64 convert_indices(D3d11Context* c, u64 address, u32 count, u32 swap, bool resets, T reset_index) {
    u32 size = count * sizeof(T);
    u8* copy;
    ID3D12Resource* buffer;
    u64 offset;
    if (!mem_is_mapped((void*)address, size) ||
        !console_allocator_upload(c->list->allocator, size, sizeof(u32), &copy, &buffer, &offset))
        return 0;
    for (u32 i = 0; i < count; i++) {
        T v = fetch_index((const T*)address, i, swap);
        ((T*)copy)[i] = resets && v == reset_index ? (T)~0u : v;
    }
    return buffer->GetGPUVirtualAddress() + offset;
}

// The bound indices from `first` on, `count` of them. False without any.
static bool bind_indices(D3d11Context* c, ID3D12GraphicsCommandList8* l, u32 first, u32 count) {
    D3d11DrawState* s = c->draw;
    u32 size = s->index_format == DXGI_FORMAT_R16_UINT ? 2 : 4;
    D3D12_INDEX_BUFFER_VIEW v = {s->indices + (u64)first * size, count * size, s->index_format};
    if (memcmp(&v, &s->bound.index_buffer, sizeof(v)) == 0 && s->index_swap == s->bound.index_swap &&
        s->reset_index == s->bound.reset_index)
        return true;
    s->bound.index_buffer = v;
    s->bound.index_swap = s->index_swap;
    s->bound.reset_index = s->reset_index;
    bool other_reset = !s->no_index_reset && (size == 2 ? (u16)~s->reset_index : ~s->reset_index);
    if (!s->indices)
        v.BufferLocation = 0;
    else if (!s->index_swap && !other_reset)
        v.BufferLocation = list_translate_address(c->list, v.BufferLocation, v.SizeInBytes, GPU_READ);
    else if (size == 2)
        v.BufferLocation = convert_indices<u16>(c, v.BufferLocation, count, k_index_swaps[s->index_swap],
                                                other_reset, (u16)s->reset_index);
    else
        v.BufferLocation = convert_indices<u32>(c, v.BufferLocation, count, k_index_swaps[s->index_swap],
                                                other_reset, s->reset_index);
    if (!v.BufferLocation) {
        s->bound.index_buffer = {};
        return false;
    }
    l->IASetIndexBuffer(&v);
    return true;
}

// --- draws -------------------------------------------------------------------------------------------

// Draws triangle fans and quad lists as the triangles they are made of. `index(i)` gives the i-th index, ~0
// where a new fan starts.
template <typename Index>
static void draw_expanded(D3d11Context* c, ID3D12GraphicsCommandList8* l, u32 count, u32 instances, s32 base,
                          u32 first_instance, const Index& index) {
    static const u8 k_quad[6] = {0, 1, 2, 0, 2, 3};
    bool fan = HARDWARE_PRIMITIVE_TYPE(c->topology) == HARDWARE_TRIANGLE_FAN;
    u32 capacity = fan ? (count > 2 ? count - 2 : 0) * 3 : count / 4 * 6;
    u8* copy;
    ID3D12Resource* buffer;
    u64 offset;
    if (!capacity || !console_allocator_upload(c->list->allocator, capacity * sizeof(u32), sizeof(u32), &copy,
                                               &buffer, &offset))
        return;
    u32* out = (u32*)copy;
    u32 n = 0;
    if (fan) {
        u32 corner[2];
        u32 have = 0;
        for (u32 i = 0; i < count; i++) {
            u32 v = index(i);
            if (v == ~0u) {
                have = 0;
            } else if (have < 2) {
                corner[have++] = v;
            } else {
                out[n++] = corner[0];
                out[n++] = corner[1];
                out[n++] = v;
                corner[1] = v;
            }
        }
    } else {
        for (; n < capacity; n++)
            out[n] = index(n / 6 * 4 + k_quad[n % 6]);
    }
    D3D12_INDEX_BUFFER_VIEW v = {buffer->GetGPUVirtualAddress() + offset, n * (u32)sizeof(u32),
                                 DXGI_FORMAT_R32_UINT};
    l->IASetIndexBuffer(&v);
    memset(&c->draw->bound.index_buffer, 0, sizeof(c->draw->bound.index_buffer));
    SLUDGE_PIX_GPU(l, "D3D11/Expanded draw");
    l->DrawIndexedInstanced(n, instances, 0, base, first_instance);
}

static bool needs_expanding(const D3d11Context* c) {
    u32 type = HARDWARE_PRIMITIVE_TYPE(c->topology);
    return type == HARDWARE_TRIANGLE_FAN || type == HARDWARE_QUAD_LIST;
}

static void draw(D3d11Context* c, u32 count, u32 instances, u32 first, u32 first_instance) {
    if (!count || !instances || bundle_record(c, BUNDLE_DRAW, count, instances, first, first_instance))
        return;
    ID3D12GraphicsCommandList8* l = prepare_draw(c, false, first, first_instance);
    if (l && needs_expanding(c))
        draw_expanded(c, l, count, instances, (s32)first, first_instance, [](u32 i) { return i; });
    else if (l) {
        SLUDGE_PIX_GPU(l, "D3D11/Draw");
        l->DrawInstanced(count, instances, first, first_instance);
    }
}

static void draw_indexed(D3d11Context* c, u64 indices, u64 base, u32 instances) {
    u32 count = (u32)(indices >> 32);
    if (!count || !instances ||
        bundle_record(c, BUNDLE_DRAW_INDEXED, (u32)indices, count, (u32)base, (u32)(base >> 32), instances))
        return;
    ID3D12GraphicsCommandList8* l = prepare_draw(c, true, (u32)base, (u32)(base >> 32));
    if (l && needs_expanding(c)) {
        const D3d11DrawState* s = c->draw;
        u32 size = s->index_format == DXGI_FORMAT_R16_UINT ? 2 : 4;
        u64 address = s->indices + indices % (1ull << 32) * size;
        u32 reset = size == 2 ? (u16)s->reset_index : s->reset_index;
        u32 swap = k_index_swaps[s->index_swap];
        if (s->indices && mem_is_mapped((void*)address, (usize)count * size))
            draw_expanded(c, l, count, instances, (s32)(u32)base, (u32)(base >> 32), [&](u32 i) {
                u32 v = size == 2 ? fetch_index((const u16*)address, i, swap)
                                  : fetch_index((const u32*)address, i, swap);
                return !s->no_index_reset && v == reset ? ~0u : v;
            });
    } else if (l && bind_indices(c, l, (u32)indices, count)) {
        SLUDGE_PIX_GPU(l, "D3D11/Draw indexed");
        l->DrawIndexedInstanced(count, instances, 0, (s32)(u32)base, (u32)(base >> 32));
    }
}

static void WINAPI context_draw(D3d11Context* self, UINT count, UINT first) {
    draw(self, count, 1, first, 0);
}

static void WINAPI context_draw_instanced(D3d11Context* self, UINT count, UINT64 first, UINT instances) {
    draw(self, count, instances, (u32)first, (u32)(first >> 32));
}

static void WINAPI context_draw_indexed(D3d11Context* self, UINT64 indices, UINT64 base) {
    draw_indexed(self, indices, base, 1);
}

static void WINAPI context_draw_indexed_instanced(D3d11Context* self, UINT64 indices, UINT64 base,
                                                  UINT instances) {
    draw_indexed(self, indices, base, instances);
}

// The commands indirect work reads its arguments as, which both Direct3D versions lay out the same.
static ID3D12CommandSignature* g_draw_signature;
static ID3D12CommandSignature* g_draw_indexed_signature;
static ID3D12CommandSignature* g_dispatch_signature;

static ID3D12CommandSignature* new_command_signature(D3D12_INDIRECT_ARGUMENT_TYPE type, u32 stride) {
    D3D12_INDIRECT_ARGUMENT_DESC a = {type};
    D3D12_COMMAND_SIGNATURE_DESC d = {stride, 1, &a};
    ID3D12CommandSignature* s;
    if (FAILED(gpu_device()->CreateCommandSignature(&d, nullptr, IID_PPV_ARGS(&s))))
        FATAL("no command signature for indirect draws");
    return s;
}

// shortcut: translated vertex shaders see a base vertex and first instance of 0; to do with the arguments
// copied to a signature that sets them once a title draws so with others.
static void execute_indirect(D3d11Context* c, ID3D12GraphicsCommandList8* l,
                             ID3D12CommandSignature* signature, u64 arguments) {
    GpuAddress a;
    if (!list_translate_gpu(c->list, arguments, sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), GPU_READ, &a, true,
                            false, true))
        return;
    SLUDGE_PIX_GPU(l, "D3D11/Indirect");
    l->ExecuteIndirect(signature, 1, a.buffer, a.offset, nullptr, 0);
    if (!a.permanent && a.buffer)
        a.buffer->Release();
}

static void draw_indirect(D3d11Context* c, u64 arguments) {
    if (bundle_record(c, BUNDLE_DRAW_INDIRECT, (u32)arguments, (u32)(arguments >> 32)))
        return;
    if (ID3D12GraphicsCommandList8* l = prepare_draw(c, false))
        execute_indirect(c, l, g_draw_signature, arguments);
}

static void draw_indexed_indirect(D3d11Context* c, u64 arguments) {
    if (bundle_record(c, BUNDLE_DRAW_INDEXED_INDIRECT, (u32)arguments, (u32)(arguments >> 32)))
        return;
    D3d11DrawState* s = c->draw;
    ID3D12GraphicsCommandList8* l = prepare_draw(c, true);
    MemRange range;
    if (!l || !s->indices || !mem_query_range((void*)s->indices, &range))
        return;
    u64 bytes = min((u64)range.base + range.size - s->indices, (u64)MiB(4)); // how many it reads isn't known
    if (bind_indices(c, l, 0, (u32)(bytes / (s->index_format == DXGI_FORMAT_R16_UINT ? 2 : 4))))
        execute_indirect(c, l, g_draw_indexed_signature, arguments);
}

static void WINAPI context_draw_instanced_indirect(D3d11Context* self, D3d11Resource* arguments,
                                                   UINT offset) {
    if (arguments)
        draw_indirect(self, d3d11_buffer_address(self, arguments) + offset);
}

static void WINAPI context_draw_indexed_instanced_indirect(D3d11Context* self, D3d11Resource* arguments,
                                                           UINT offset) {
    if (arguments)
        draw_indexed_indirect(self, d3d11_buffer_address(self, arguments) + offset);
}

static ID3D12GraphicsCommandList8* prepare_dispatch(D3d11Context* c) {
    apply_packets(c);
    D3d11Shader* shaders[STAGE_COUNT] = {};
    shaders[STAGE_COMPUTE] = c->draw->shaders[STAGE_COMPUTE];
    if (!shaders[STAGE_COMPUTE])
        return nullptr;
    const Program* p = find_program(shaders);
    if (!p->compute)
        return nullptr;
    ID3D12GraphicsCommandList8* l = prepare(c, p, true);
    if (c->draw->bound.pipeline != p->compute) {
        l->SetPipelineState(p->compute);
        c->draw->bound.pipeline = p->compute;
    }
    p->translated ? bind_translated(c, l, p, true) : bind_program(c, l, p, true);
    return l;
}

static void WINAPI context_dispatch(D3d11Context* self, UINT x, UINT y, UINT z) {
    if (!x || !y || !z || bundle_record(self, BUNDLE_DISPATCH, x, y, z))
        return;
    if (ID3D12GraphicsCommandList8* l = prepare_dispatch(self)) {
        SLUDGE_PIX_GPU(l, "D3D11/Compute");
        l->Dispatch(x, y, z);
    }
}

static void dispatch_indirect(D3d11Context* c, u64 arguments) {
    if (bundle_record(c, BUNDLE_DISPATCH_INDIRECT, (u32)arguments, (u32)(arguments >> 32)))
        return;
    if (ID3D12GraphicsCommandList8* l = prepare_dispatch(c))
        execute_indirect(c, l, g_dispatch_signature, arguments);
}

static void WINAPI context_dispatch_indirect(D3d11Context* self, D3d11Resource* arguments, UINT offset) {
    if (arguments)
        dispatch_indirect(self, d3d11_buffer_address(self, arguments) + offset);
}

static void WINAPI context_enable_automatic_flush(D3d11Context* self, BOOL enable) {
    self->draw->title_orders_dispatches = !enable;
}

// Waits for shaders of one stage and flushes of one cache, which title code orders its dispatches with.
static void WINAPI context_send_event(D3d11Context* self, UINT f) {
    d3d11_full_barrier(self);
}

// --- binding by descriptor ---------------------------------------------------------------------------

// How far a view's buffer is from where the view's descriptor has it.
static u64 view_moved(const D3d11Context* c, const D3d11View* view) {
    const D3d11Resource* r = view->resource;
    return r->block ? d3d11_buffer_address(c, r) - r->first_memory : 0;
}

void d3d11_buffer_moved(D3d11Context* c, const D3d11Resource* buffer, u64 from) {
    D3d11DrawState* s = c->draw;
    u32 size = buffer->buffer.desktop.ByteWidth, uses = buffer->buffer.desktop.BindFlags;
    u64 by = d3d11_buffer_address(c, buffer) - from;
    auto move = [&](u64* slot) {
        bool bound = (*slot & D3D11_DESCRIPTOR_ADDRESS_MASK) - from < size;
        *slot += bound ? by : 0; // the bits above an address stay
        return bound;
    };
    for (u32 stage = 0; stage < STAGE_COUNT; stage++) {
        auto& r = registers(c).stages[stage];
        for (u32 i = 0; uses & D3D11_BIND_CONSTANT_BUFFER && i < CONSTANT_BUFFERS; i++)
            move(r.constant_buffers[i]);
        for (u32 i = 0; uses & D3D11_BIND_SHADER_RESOURCE && i < VIEWS; i++)
            if (move(r.views[i]))
                views_changed(s, stage);
    }
    for (u32 i = 0; uses & D3D11_BIND_VERTEX_BUFFER && i < ARRAY_COUNT(Registers::vertex_buffers); i++)
        move(registers(c).vertex_buffers[i]);
    if (uses & D3D11_BIND_INDEX_BUFFER)
        move(&s->indices);
}

static void set_buffer(const D3d11Context* c, u64 slot[2], const D3d11Resource* buffer) {
    slot[0] = buffer
                  ? (buffer->descriptor[0] & ~D3D11_DESCRIPTOR_ADDRESS_MASK) | d3d11_buffer_address(c, buffer)
                  : 0;
    slot[1] = buffer ? buffer->descriptor[1] : 0;
}

template <u32 Stage>
static void WINAPI context_set_constant_buffers(D3d11Context* self, UINT start, UINT count,
                                                D3d11Resource* const* buffers) {
    for (UINT i = 0; i < count && start + i < CONSTANT_BUFFERS; i++)
        set_buffer(self, registers(self).stages[Stage].constant_buffers[start + i],
                   buffers ? buffers[i] : nullptr);
}

// Parts of buffers, from a constant (of 16 bytes) on. How far shaders read is up to them.
template <u32 Stage>
static void WINAPI context_set_constant_buffers1(D3d11Context* self, UINT start, UINT count,
                                                 D3d11Resource* const* buffers, const UINT* first,
                                                 const UINT*) {
    context_set_constant_buffers<Stage>(self, start, count, buffers);
    for (UINT i = 0; buffers && first && i < count && start + i < CONSTANT_BUFFERS; i++)
        if (buffers[i])
            registers(self).stages[Stage].constant_buffers[start + i][0] += first[i] * 16ull;
}

template <u32 Stage>
static void WINAPI context_set_fast_constant_buffer(D3d11Context* self, UINT slot, D3d11Resource* buffer) {
    context_set_constant_buffers<Stage>(self, slot, 1, &buffer);
}

// Placement buffers are bound at an address of the title's choice, not at the one they were made with.
template <u32 Stage>
static void WINAPI context_set_placement_constant_buffer(D3d11Context* self, UINT slot, D3d11Resource* buffer,
                                                         void* base) {
    context_set_constant_buffers<Stage>(self, slot, 1, &buffer);
    if (buffer && slot < CONSTANT_BUFFERS)
        registers(self).stages[Stage].constant_buffers[slot][0] = (u64)base;
}

template <u32 Stage>
static void set_shader_resources(D3d11Context* self, UINT start, UINT count, D3d11View* const* views) {
    D3d11DrawState* s = self->draw;
    for (UINT i = 0; i < count && start + i < VIEWS; i++) {
        u64* slot = registers(self).stages[Stage].views[start + i];
        if (views && views[i]) {
            memcpy(slot, views[i]->descriptor, sizeof(views[i]->descriptor));
            slot[0] += view_moved(self, views[i]);
        } else
            memset(slot, 0, sizeof(views[i]->descriptor));
    }
    views_changed(s, Stage);
}

// The arguments are the first slot, the count and the views; in version 2 the views, the first slot and the
// header of a packet with their descriptors, whose upper half is the size of those in dwords, less one.
template <u32 Stage>
static void WINAPI context_set_shader_resources(D3d11Context* self, u64 a, u64 b, u64 c) {
    if (d3d11_version() >> 16 == 2)
        set_shader_resources<Stage>(self, (UINT)b,
                                    (u16)(((u32)c >> 16) + 1) / (sizeof(D3d11View::descriptor) / 4),
                                    (D3d11View* const*)a);
    else
        set_shader_resources<Stage>(self, (UINT)a, (UINT)b, (D3d11View* const*)c);
}

template <u32 Stage>
static void WINAPI context_set_fast_shader_resource(D3d11Context* self, UINT slot, D3d11View* view) {
    set_shader_resources<Stage>(self, slot, 1, &view);
}

template <u32 Stage>
static void WINAPI context_set_samplers(D3d11Context* self, UINT start, UINT count,
                                        D3d11State* const* samplers) {
    for (UINT i = 0; i < count && start + i < SAMPLERS; i++) {
        u64* slot = registers(self).stages[Stage].samplers[start + i];
        const D3d11State* sampler = samplers ? samplers[i] : nullptr;
        slot[0] = sampler ? sampler->descriptor[0] : 0;
        slot[1] = sampler ? sampler->descriptor[1] : 0;
    }
}

template <u32 Stage>
static void WINAPI context_set_fast_sampler(D3d11Context* self, UINT slot, D3d11State* sampler) {
    context_set_samplers<Stage>(self, slot, 1, &sampler);
}

static void set_unordered_views(D3d11Context* c, u32 stage, u32 start, u32 count, D3d11View* const* views,
                                const UINT* counts) {
    D3d11DrawState* s = c->draw;
    for (u32 i = 0; i < count && start + i < UNORDERED_VIEWS; i++) {
        u64* slot = registers(c).stages[stage].unordered_views[start + i];
        if (!views || !views[i]) {
            memset(slot, 0, 4 * sizeof(u64));
            continue;
        }
        memcpy(slot, views[i]->descriptor, sizeof(views[i]->descriptor));
        u32 counter = descriptor_counter(slot);
        if (!counter || !counts || counts[i] == ~0u)
            continue;
        if (c->bundles) {
            LOG_W_ONCE("d3d11", "draw bundles that set append counters aren't supported");
            continue;
        }
        d3d11_full_barrier(c);
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER p = {
            g_counters->GetGPUVirtualAddress() + (u64)counter * COUNTER_STRIDE, counts[i]};
        c->list->desktop->WriteBufferImmediate(1, &p, nullptr);
        s->writes_pending = true;
    }
    views_changed(s, stage);
}

static void WINAPI context_cs_set_unordered_access_views(D3d11Context* self, UINT start, UINT count,
                                                         D3d11View* const* views, const UINT* counts) {
    set_unordered_views(self, STAGE_COMPUTE, start, count, views, counts);
}

// Runs of descriptors to put into slots, each after a header, as title code queues them.
#define FAST_COUNT(h)    ((h) & 0xFF)
#define FAST_SLOT(h)     ((h) >> 8 & 0xFF)
#define FAST_STAGE(h)    ((h) >> 16 & 0x7)
#define FAST_BUFFER_VIEW 0x00400000u // a buffer's descriptor in a view's slot: half as large
#define FAST_ADD_OFFSET  0x01000000u // the values are added to the descriptors' addresses
#define FAST_UNORDERED   0x08000000u
#define FAST_TYPE(h)     ((h) >> 28 & 0x7)
#define FAST_FROM_OBJECT 0x80000000u // from the object with the descriptor, not from the descriptor's address
enum { FAST_VIEW, FAST_BUFFER, FAST_SAMPLER };

static void WINAPI context_set_fast_resources(D3d11Context* self, const u32* at, const u32* end) {
    D3d11DrawState* s = self->draw;
    while (at < end) {
        u32 h = *at++;
        u32 stage = FAST_STAGE(h), type = FAST_TYPE(h);
        for (u32 i = 0; i < FAST_COUNT(h); i++, at += 4) {
            u32 index = FAST_SLOT(h) + i;
            const u8* from;
            u64 offset;
            memcpy(&from, at, sizeof(from)); // these aren't aligned
            memcpy(&offset, at + 2, sizeof(offset));
            u64* slot = nullptr;
            u32 words = 2;
            if (stage == VERTEX_BUFFERS) {
                slot = index < ARRAY_COUNT(Registers::vertex_buffers) ? registers(self).vertex_buffers[index]
                                                                      : nullptr;
            } else if (stage < STAGE_COUNT) {
                auto& r = registers(self).stages[stage];
                if (type == FAST_BUFFER && index < CONSTANT_BUFFERS)
                    slot = r.constant_buffers[index];
                else if (type == FAST_SAMPLER && index < SAMPLERS)
                    slot = r.samplers[index];
                else if (type == FAST_VIEW && h & FAST_UNORDERED && index < UNORDERED_VIEWS)
                    slot = r.unordered_views[index];
                else if (type == FAST_VIEW && !(h & FAST_UNORDERED) && index < VIEWS)
                    slot = r.views[index];
            }
            if (!slot) {
                LOG_W_ONCE("d3d11", "fast resources of an unknown kind (0x%08x)", h);
                continue;
            }
            if (type == FAST_VIEW && stage != VERTEX_BUFFERS) {
                words = h & FAST_BUFFER_VIEW ? 2 : 4;
                views_changed(s, stage);
                memset(slot, 0, 4 * sizeof(u64));
            }
            u64 moved = 0;
            if (from && h & FAST_FROM_OBJECT) {
                if (type == FAST_VIEW)
                    moved = view_moved(self, (const D3d11View*)from);
                else if (type == FAST_BUFFER)
                    moved = d3d11_buffer_address(self, (const D3d11Resource*)from) -
                            (u64)((const D3d11Resource*)from)->memory;
                from +=
                    type == FAST_VIEW ? offsetof(D3d11View, descriptor) : offsetof(D3d11Resource, descriptor);
            }
            if (from)
                memcpy(slot, from, words * sizeof(u64));
            else
                memset(slot, 0, words * sizeof(u64));
            slot[0] += moved;
            if (!(h & FAST_ADD_OFFSET))
                continue;
            if (words == 4 && slot[2] == D3D11_TEXTURE_DESCRIPTOR) {
                if (offset)
                    LOG_W_ONCE("d3d11", "texture views moved to other memory aren't supported");
                continue;
            }
            slot[0] += offset;
        }
    }
}
static_assert(offsetof(D3d11State, descriptor) == offsetof(D3d11Resource, descriptor), "descriptor places");

// Titles save the registers at the end of a deferred context's list and load them at the start of its next
// one, for state to outlive it. The hardware does so when the lists run, one after the other; they are
// recorded side by side, so each context keeps what it saves. shortcut: saves everything whatever range and
// buffer are named, until a title saves less than all of it.
static void WINAPI context_store_constant_ram(D3d11Context* self, UINT, D3d11Resource*, UINT, UINT, UINT) {
    self->draw->saved = registers(self);
}

static void WINAPI context_load_constant_ram(D3d11Context* self, UINT, D3d11Resource*, UINT, UINT, UINT) {
    D3d11DrawState* s = self->draw;
    registers(self) = s->saved;
    s->bound.views[0] = s->bound.views[1] = false;
}

// --- other state -------------------------------------------------------------------------------------

template <u32 Stage>
static void WINAPI context_set_shader(D3d11Context* self, D3d11Shader* shader, void*, UINT) {
    hold(&self->draw->shaders[Stage], shader);
}

static void WINAPI context_vs_set_shader(D3d11Context* self, void* shader, void*, UINT) {
    self->vertex_shader = shader;
}

static void WINAPI context_ps_set_shader(D3d11Context* self, void* shader, void*, UINT) {
    self->pixel_shader = shader;
}

static void WINAPI context_set_input_layout(D3d11Context* self, void* layout) {
    self->input_layout = layout;
}

static void WINAPI context_set_vertex_buffers(D3d11Context* self, UINT start, UINT count,
                                              D3d11Resource* const* buffers, const UINT* strides,
                                              const UINT* offsets) {
    for (UINT i = 0; i < count && start + i < D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT; i++) {
        u64* slot = registers(self).vertex_buffers[start + i];
        const D3d11Resource* b = buffers ? buffers[i] : nullptr;
        u32 stride = b && strides ? strides[i] : 0;
        u32 offset = b && offsets ? offsets[i] : 0;
        u32 bytes = b && offset < b->buffer.desktop.ByteWidth ? b->buffer.desktop.ByteWidth - offset : 0;
        slot[0] = b ? (d3d11_buffer_address(self, b) + offset) | (u64)stride << 48 : 0;
        slot[1] = bytes / (stride ? stride : 1);
    }
}

#define HARDWARE_INDEX_16 0

void d3d11_set_index_buffer(D3d11Context* c, u32 format, u32 swap, u64 address) {
    c->draw->indices = address;
    c->draw->index_swap = swap % INDEX_SWAP_COUNT;
    c->draw->index_format = format == HARDWARE_INDEX_16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
}

static void WINAPI context_set_placement_index_buffer(D3d11Context* self, UINT format, D3d11Resource* buffer,
                                                      void* base) {
    d3d11_set_index_buffer(self, format, 0, buffer ? (u64)base : 0);
}

static void WINAPI context_set_primitive_reset_index(D3d11Context* self, UINT index) {
    self->draw->reset_index = index;
}

static void WINAPI context_set_index_buffer(D3d11Context* self, UINT format, D3d11Resource* buffer,
                                            UINT offset) {
    context_set_placement_index_buffer(
        self, format, buffer, buffer ? (void*)(d3d11_buffer_address(self, buffer) + offset) : nullptr);
}

// Bundles draw to the targets of the context that executes them, always. Titles set some in them all the
// same, often of one pixel: their formats are all the console takes from those, and here it needs no telling.
static void set_targets(D3d11DrawState* s, u32 count, D3d11View* const* targets, D3d11View* depth) {
    if (s->bundle)
        return;
    count = min(count, (u32)ARRAY_COUNT(s->targets));
    s->target_count = 0;
    for (u32 i = 0; i < ARRAY_COUNT(s->targets); i++) {
        D3d11View* t = i < count && targets ? targets[i] : nullptr;
        hold(&s->targets[i], t);
        if (t)
            s->target_count = i + 1;
    }
    hold(&s->depth, depth);
    s->bound.targets = false;
}

static void WINAPI context_om_set_render_targets(D3d11Context* self, UINT count, D3d11View* const* targets,
                                                 D3d11View* depth) {
    set_targets(self->draw, count, targets, depth);
    set_unordered_views(self, STAGE_PIXEL, 0, UNORDERED_VIEWS, nullptr, nullptr);
}

static void WINAPI context_om_get_render_targets(D3d11Context* self, UINT count, D3d11View** targets,
                                                 D3d11View** depth) {
    for (UINT i = 0; targets && i < count; i++) {
        targets[i] = i < ARRAY_COUNT(self->draw->targets) ? known(self->draw->targets[i]) : nullptr;
        if (targets[i])
            d3d11_add_ref(targets[i]);
    }
    if (!depth)
        return;
    *depth = known(self->draw->depth);
    if (*depth)
        d3d11_add_ref(*depth);
}

static void WINAPI context_om_set_render_targets_and_uavs(D3d11Context* self, UINT count,
                                                          D3d11View* const* targets, D3d11View* depth,
                                                          UINT first, UINT view_count,
                                                          D3d11View* const* views, const UINT* counts) {
    if (count != D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL)
        set_targets(self->draw, count, targets, depth);
    if (view_count != D3D11_KEEP_UNORDERED_ACCESS_VIEWS) {
        set_unordered_views(self, STAGE_PIXEL, 0, UNORDERED_VIEWS, nullptr, nullptr);
        set_unordered_views(self, STAGE_PIXEL, first, view_count, views, counts);
    }
}

static void WINAPI context_om_set_blend_state(D3d11Context* self, D3d11State* state, const FLOAT factor[4],
                                              UINT sample_mask) {
    static const f32 k_ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    D3d11DrawState* s = self->draw;
    hold(&s->blend, state);
    memcpy(s->blend_factor, factor ? factor : k_ones, sizeof(s->blend_factor));
    s->sample_mask = (sample_mask & 0xFFFF) * 0x0001000100010001ull;
    s->bound.fixed = false;
}

static void get_state(D3d11State* state, D3d11State** out) {
    if (!out)
        return;
    *out = known(state);
    if (*out)
        d3d11_add_ref(*out);
}

static void WINAPI context_om_get_blend_state(D3d11Context* self, D3d11State** state, FLOAT factor[4],
                                              UINT* sample_mask) {
    const D3d11DrawState* s = self->draw;
    get_state(s->blend, state);
    if (factor)
        memcpy(factor, s->blend_factor, sizeof(s->blend_factor));
    if (sample_mask)
        *sample_mask = (UINT)(s->sample_mask & 0xFFFF);
}

static void WINAPI context_om_set_sample_mask(D3d11Context* self, UINT64 mask) {
    self->draw->sample_mask = mask;
}

static void WINAPI context_om_set_depth_stencil_state(D3d11Context* self, D3d11State* state, UINT ref) {
    hold(&self->draw->depth_stencil, state);
    self->draw->stencil_ref = ref;
    self->draw->bound.fixed = false;
}

static void WINAPI context_om_get_depth_stencil_state(D3d11Context* self, D3d11State** state, UINT* ref) {
    get_state(self->draw->depth_stencil, state);
    if (ref)
        *ref = self->draw->stencil_ref;
}

static void WINAPI context_om_set_depth_bounds(D3d11Context* self, FLOAT low, FLOAT high) {
    self->draw->depth_bounds[0] = low;
    self->draw->depth_bounds[1] = high;
    self->draw->bound.fixed = false;
}

void d3d11_set_rasterizer(D3d11Context* c, D3d11State* state) {
    hold(&c->draw->rasterizer, state);
    c->draw->bound.fixed = false; // whether there are scissors
}

void d3d11_use_window_offset(D3d11Context* c, bool use) {
    c->draw->window_offset_used = use;
    c->draw->bound.fixed = false;
}

static void WINAPI context_rs_set_state(D3d11Context* self, D3d11State* state) {
    d3d11_set_rasterizer(self, state);
}

// Registers by their places in dwords.
#define PA_SC_WINDOW_OFFSET        0xA080
#define PA_SC_GENERIC_SCISSOR_TL   0xA090
#define PA_SC_GENERIC_SCISSOR_BR   0xA091
#define PA_CL_NANINF_CNTL          0xA208
#define VGT_MULTI_PRIM_IB_RESET_EN 0xA2A5
#define PA_SU_VTX_CNTL             0xA2F9
#define PA_SU_VTX_CNTL_PIX_CENTER  0x1
#define PA_CL_GB_VERT_CLIP_ADJ     0xA2FA
#define PA_CL_GB_HORZ_DISC_ADJ     0xA2FD

void d3d11_set_register(D3d11Context* c, u32 number, u32 value) {
    D3d11DrawState* s = c->draw;
    if (number >= PA_CL_GB_VERT_CLIP_ADJ && number <= PA_CL_GB_HORZ_DISC_ADJ)
        return; // how far outside the viewport the hardware starts to clip
    switch (number) {
    case PA_SC_WINDOW_OFFSET:
        s->window_offset[0] = (s16)value;
        s->window_offset[1] = (s16)(value >> 16);
        s->bound.fixed = false;
        break;
    case PA_SC_GENERIC_SCISSOR_TL: // titles open it all the way
    case PA_SC_GENERIC_SCISSOR_BR:
    case PA_CL_NANINF_CNTL: // which positions that aren't numbers are kept, up to the desktop
        break;
    case VGT_MULTI_PRIM_IB_RESET_EN:
        s->no_index_reset = !value;
        break;
    case PA_SU_VTX_CNTL:
        s->integer_pixel_centers = !(value & PA_SU_VTX_CNTL_PIX_CENTER);
        s->bound.fixed = false;
        break;
    default:
        LOG_W_ONCE("d3d11", "a title sets unknown hardware register 0x%x to 0x%x", number, value);
    }
}

// shortcut: samples stay where the desktop has them, to do with SetSamplePositions once edges look wrong.
static void WINAPI context_rs_set_msaa_settings(D3d11Context*, const void*) {}
static void WINAPI context_rs_set_sample_positions(D3d11Context*, const void*, const void*) {}

static void WINAPI context_rs_get_state(D3d11Context* self, D3d11State** state) {
    get_state(self->draw->rasterizer, state);
}

static void WINAPI context_rs_set_viewports(D3d11Context* self, UINT count, const D3D11_VIEWPORT* viewports) {
    D3d11DrawState* s = self->draw;
    s->viewport_count = min(count, (UINT)ARRAY_COUNT(s->viewports));
    static_assert(sizeof(D3D11_VIEWPORT) == sizeof(D3D12_VIEWPORT), "viewports are the same");
    if (s->viewport_count)
        memcpy(s->viewports, viewports, s->viewport_count * sizeof(*viewports));
    s->bound.fixed = false;
}

static void WINAPI context_rs_get_viewports(D3d11Context* self, UINT* count, D3D11_VIEWPORT* viewports) {
    const D3d11DrawState* s = self->draw;
    if (viewports) { // the rest of the title's are zeroed
        memset(viewports, 0, *count * sizeof(*viewports));
        memcpy(viewports, s->viewports, min(*count, s->viewport_count) * sizeof(*viewports));
    }
    *count = s->viewport_count;
}

static void WINAPI context_rs_set_scissor_rects(D3d11Context* self, UINT count, const D3D11_RECT* rects) {
    D3d11DrawState* s = self->draw;
    s->scissor_count = min(count, (UINT)ARRAY_COUNT(s->scissors));
    if (s->scissor_count)
        memcpy(s->scissors, rects, s->scissor_count * sizeof(*rects));
    s->bound.fixed = false;
}

void d3d11_draw_state_clear(D3d11Context* c) {
    d3d11_float_10_finish(c);
    d3d11_pause_sample_count(c);
    apply_packets(c);
    D3d11DrawState* s = c->draw;
    c->topology = 0;
    c->input_layout = c->vertex_shader = c->pixel_shader = nullptr;
    s->shaders[STAGE_VERTEX] = s->shaders[STAGE_PIXEL] = nullptr; // copies of those
    for (D3d11Shader*& shader : s->shaders)
        hold(&shader, (D3d11Shader*)nullptr);
    hold(&s->blend, (D3d11State*)nullptr);
    hold(&s->rasterizer, (D3d11State*)nullptr);
    hold(&s->depth_stencil, (D3d11State*)nullptr);
    set_targets(s, 0, nullptr, nullptr);
    memset(&s->registers, 0, sizeof(s->registers));
    usize rest = offsetof(D3d11DrawState, target_count);
    memset((u8*)s + rest, 0, sizeof(*s) - rest);
    for (f32& f : s->blend_factor)
        f = 1.0f;
    s->sample_mask = ~0ull;
    s->reset_index = ~0u;
    s->depth_bounds[1] = 1.0f;
}

D3d11DrawState* d3d11_draw_state_new() {
    D3d11DrawState* s = (D3d11DrawState*)calloc(1, sizeof(D3d11DrawState));
    if (!s)
        FATAL("out of memory creating a Direct3D 11 context");
    return s;
}

// Titles raise it for mips they haven't loaded yet, and lower it as those arrive.
static void WINAPI context_set_view_min_lod(D3d11Context* self, D3d11View* view, FLOAT min_lod) {
    if (!view)
        return;
    d3d11_set_view_min_lod(view, min_lod);
    for (u32 stage = 0; stage < STAGE_COUNT; stage++)
        views_changed(self->draw, stage); // it may be bound
}

// --- draw bundles: lists -------------------------------------------------------------------------------

// Starts a bundle, which inherits everything, or with `keep` only what the last one did.
D3d11Bundle* d3d11_bundle_start(D3d11Context* c, bool keep) {
    D3d11DrawState* s = c->draw;
    if (!s->recorded) {
        s->recorded = (u32*)malloc(STATE_WORDS * sizeof(u32));
        if (!s->recorded)
            FATAL("out of memory creating a Direct3D 11 context");
    } else if (!keep) {
        d3d11_draw_state_clear(c); // lets go of the objects
    }
    memset(s->recorded, UNSET & 0xFF, STATE_WORDS * sizeof(u32));
    if (!keep) {
        memset(bundle_word(c, 0), UNSET & 0xFF, PUBLIC_WORDS * sizeof(u32));
        memset(bundle_word(c, PUBLIC_WORDS), UNSET & 0xFF, DRAW_WORDS * sizeof(u32));
    }
    s->bundle = (D3d11Bundle*)calloc(1, sizeof(D3d11Bundle));
    if (!s->bundle)
        FATAL("out of memory recording a command list");
    return s->bundle;
}

void d3d11_bundle_free(D3d11Bundle* b) {
    for (u32 i = 0; i < b->objects.count; i++)
        d3d11_release(b->objects[i]);
    b->objects.release();
    b->words.release();
    free(b);
}

// Makes slots of a bundle's state inherit from others than themselves, as if they were never set.
static void bundle_inherit(D3d11Context* c, const u64* slot, const u64* from, u32 size) {
    D3d11DrawState* s = c->draw;
    if (!s->bundle)
        return;
    u32 index = bundle_index(s, slot), count = size / sizeof(u32);
    const u32 words[] = {BUNDLE_INHERIT, index, count, bundle_index(s, from)};
    memcpy(s->bundle->words.grow(ARRAY_COUNT(words)), words, sizeof(words));
    memset(bundle_word(c, index), UNSET & 0xFF, size);
    memset(s->recorded + index, UNSET & 0xFF, size);
}

static void WINAPI context_remap_constant_buffer(D3d11Context* self, UINT stage, UINT slot, UINT from_stage,
                                                 UINT from) {
    const auto& r = registers(self).stages;
    if (stage < STAGE_COUNT && from_stage < STAGE_COUNT && slot < CONSTANT_BUFFERS && from < CONSTANT_BUFFERS)
        bundle_inherit(self, r[stage].constant_buffers[slot], r[from_stage].constant_buffers[from],
                       sizeof(r[stage].constant_buffers[slot]));
}

static void WINAPI context_remap_shader_resource(D3d11Context* self, UINT stage, UINT slot, UINT from_stage,
                                                 UINT from) {
    const auto& r = registers(self).stages;
    if (stage < STAGE_COUNT && from_stage < STAGE_COUNT && slot < VIEWS && from < VIEWS)
        bundle_inherit(self, r[stage].views[slot], r[from_stage].views[from], sizeof(r[stage].views[slot]));
}

static void WINAPI context_remap_sampler(D3d11Context* self, UINT stage, UINT slot, UINT from_stage,
                                         UINT from) {
    const auto& r = registers(self).stages;
    if (stage < STAGE_COUNT && from_stage < STAGE_COUNT && slot < SAMPLERS && from < SAMPLERS)
        bundle_inherit(self, r[stage].samplers[slot], r[from_stage].samplers[from],
                       sizeof(r[stage].samplers[slot]));
}

static void WINAPI context_remap_vertex_buffer(D3d11Context* self, UINT slot, UINT from) {
    const auto& v = registers(self).vertex_buffers;
    if (slot < ARRAY_COUNT(v) && from < ARRAY_COUNT(v))
        bundle_inherit(self, v[slot], v[from], sizeof(v[slot]));
}

// Sets words of the state, without references: the bundle has them, and the state gets its own back after it.
static void bundle_apply(D3d11Context* c, u32 index, u32 count, const u32* words) {
    memcpy(bundle_word(c, index), words, count * sizeof(u32));
    if (index < PUBLIC_WORDS)
        return;
    D3d11DrawState* s = c->draw;
    usize at = (index - PUBLIC_WORDS) * sizeof(u32), end = at + count * sizeof(u32);
    usize stage_size = sizeof(s->registers.stages[0]);
    if (at < offsetof(Registers, vertex_buffers)) {
        // Constants and vertex buffers are compared with what is bound; tables of views aren't.
        usize views = sizeof(s->registers.stages[0].constant_buffers);
        for (usize stage = at / stage_size; stage < STAGE_COUNT && stage * stage_size < end; stage++)
            if (end > stage * stage_size + views)
                views_changed(s, (u32)stage);
    }
    if (end > sizeof(Registers))
        s->bound.fixed = s->bound.targets = false;
}

void d3d11_bundle_run(D3d11Context* c, const D3d11Bundle* b) {
    apply_packets(c);
    Array<u32> before = {}; // runs of the words the bundle sets: the words, their index and their count
    auto set = [&](u32 index, u32 count, const u32* words) {
        u32* old = before.grow(count + 2);
        memcpy(old, bundle_word(c, index), count * sizeof(u32));
        old[count] = index;
        old[count + 1] = count;
        bundle_apply(c, index, count, words);
    };
    for (const u32 *w = b->words.data, *end = w + b->words.count; w < end;) {
        const u32* a = w + 1;
        u64 arguments = a[0] | (u64)a[1] << 32;
        w += 1 + BUNDLE_ARGUMENTS;
        switch ((BundleOp)a[-1]) {
        case BUNDLE_SET:
            set(a[0], a[1], a + 2);
            w = a + 2 + a[1];
            break;
        case BUNDLE_INHERIT:
            set(a[0], a[1], bundle_word(c, a[2]));
            w = a + 3;
            break;
        case BUNDLE_DRAW:
            draw(c, a[0], a[1], a[2], a[3]);
            break;
        case BUNDLE_DRAW_INDEXED:
            draw_indexed(c, a[0] | (u64)a[1] << 32, a[2] | (u64)a[3] << 32, a[4]);
            break;
        case BUNDLE_DRAW_INDIRECT:
            draw_indirect(c, arguments);
            break;
        case BUNDLE_DRAW_INDEXED_INDIRECT:
            draw_indexed_indirect(c, arguments);
            break;
        case BUNDLE_DISPATCH:
            context_dispatch(c, a[0], a[1], a[2]);
            break;
        case BUNDLE_DISPATCH_INDIRECT:
            dispatch_indirect(c, arguments);
            break;
        }
    }
    while (before.count) {
        const u32* end = before.data + before.count;
        u32 count = end[-1], index = end[-2];
        bundle_apply(c, index, count, end - 2 - count);
        before.count -= count + 2;
    }
    before.release();
}

// --- copies and clears -------------------------------------------------------------------------------

// Around work other than draws and dispatches: it sees what shaders wrote before, and they what it wrote.
static void begin_other_work(D3d11Context* c) {
    d3d11_float_10_finish(c);
    d3d11_pause_sample_count(c);
    if (c->draw->writes_pending)
        d3d11_full_barrier(c);
}

static void end_other_work(D3d11Context* c) {
    c->draw->writes_pending = true;
    d3d11_draw_state_unbound(c);
}

// Where a copy finds a buffer, which maps wait for the copy with.
static u64 use_buffer(const D3d11Context* c, D3d11Resource* r) {
    r->submission = c->deferred ? D3D11_SUBMISSION_UNKNOWN : c->submitted + 1;
    return d3d11_buffer_address(c, r);
}

static void WINAPI context_copy_resource(D3d11Context* self, D3d11Resource* dst, D3d11Resource* src) {
    if (!dst || !src || dst == src)
        return;
    begin_other_work(self);
    if (dst->dimension == D3D11_RESOURCE_DIMENSION_BUFFER) {
        list_copy_memory_to_memory_x(self->list, use_buffer(self, dst), use_buffer(self, src),
                                     min(dst->buffer.desktop.ByteWidth, src->buffer.desktop.ByteWidth), 0);
    } else {
        d3d11_use(self, dst, D3D12_RESOURCE_STATE_COPY_DEST);
        d3d11_use(self, src, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list_copy_resource(self->list, dst->d3d12, src->d3d12);
    }
    end_other_work(self);
}

static void WINAPI context_copy_subresource_region(D3d11Context* self, D3d11Resource* dst, UINT dst_index,
                                                   UINT x, UINT y, UINT z, D3d11Resource* src, UINT src_index,
                                                   const D3D11_BOX* box) {
    if (!dst || !src)
        return;
    begin_other_work(self);
    if (dst->dimension == D3D11_RESOURCE_DIMENSION_BUFFER) {
        u32 from = box ? box->left : 0;
        u32 to = box ? box->right : src->buffer.desktop.ByteWidth;
        if (to > from)
            list_copy_memory_to_memory_x(self->list, use_buffer(self, dst) + x, use_buffer(self, src) + from,
                                         to - from, 0);
    } else if (dst == src) {
        LOG_W_ONCE("d3d11", "copies within one texture aren't supported");
    } else {
        d3d11_use(self, dst, D3D12_RESOURCE_STATE_COPY_DEST);
        d3d11_use(self, src, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION d = {(ID3D12Resource*)dst->d3d12,
                                         D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        D3D12_TEXTURE_COPY_LOCATION s = {(ID3D12Resource*)src->d3d12,
                                         D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        d.SubresourceIndex = dst_index;
        s.SubresourceIndex = src_index;
        list_copy_texture_region(self->list, &d, x, y, z, &s, (const D3D12_BOX*)box);
    }
    end_other_work(self);
}

static void WINAPI context_update_subresource(D3d11Context* self, D3d11Resource* dst, UINT subresource,
                                              const D3D11_BOX* box, const void* data, UINT row_pitch,
                                              UINT slice_pitch) {
    if (!dst || !data)
        return;
    begin_other_work(self);
    if (dst->dimension != D3D11_RESOURCE_DIMENSION_BUFFER) {
        d3d11_use(self, dst, D3D12_RESOURCE_STATE_COPY_DEST);
        list_update_texture(self->list, dst->d3d12, subresource, (const D3D12_BOX*)box, data, row_pitch,
                            slice_pitch);
        end_other_work(self);
        return;
    }
    u32 size = dst->buffer.desktop.ByteWidth;
    u32 from = box ? box->left : 0;
    u32 to = box ? min(box->right, size) : size;
    u64 address = use_buffer(self, dst) + from;
    u8* copy;
    ID3D12Resource* upload;
    u64 offset;
    GpuAddress a;
    if (to > from &&
        console_allocator_upload(self->list->allocator, to - from, 16, &copy, &upload, &offset) &&
        list_translate_gpu(self->list, address, to - from, GPU_WRITE, &a, true, false, true)) {
        memcpy(copy, data, to - from);
        self->list->desktop->CopyBufferRegion(a.buffer, a.offset, upload, offset, to - from);
        if (!a.permanent && a.buffer)
            a.buffer->Release();
        list_note_written_at(self->list, address, to - from);
    }
    end_other_work(self);
}

void d3d11_update_texture(D3d11Context* c, D3d11Resource* texture, u32 subresource, const void* data,
                          u32 row_pitch, u32 slice_pitch) {
    context_update_subresource(c, texture, subresource, nullptr, data, row_pitch, slice_pitch);
}

static void WINAPI context_resolve_subresource(D3d11Context* self, D3d11Resource* dst, UINT dst_index,
                                               D3d11Resource* src, UINT src_index, DXGI_FORMAT format) {
    if (!dst || !src)
        return;
    if (src->texture2d.desktop.SampleDesc.Count <= 1) {
        context_copy_subresource_region(self, dst, dst_index, 0, 0, 0, src, src_index, nullptr);
        return;
    }
    begin_other_work(self);
    d3d11_use(self, dst, D3D12_RESOURCE_STATE_RESOLVE_DEST);
    d3d11_use(self, src, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
    list_resolve_subresource(self->list, dst->d3d12, dst_index, src->d3d12, src_index, format);
    end_other_work(self);
}

static void WINAPI context_copy_structure_count(D3d11Context* self, D3d11Resource* dst, UINT offset,
                                                D3d11View* view) {
    u32 counter = view ? descriptor_counter(view->descriptor) : 0;
    GpuAddress a;
    if (!dst || !counter ||
        !list_translate_gpu(self->list, use_buffer(self, dst) + offset, 4, GPU_WRITE, &a, true, false, true))
        return;
    d3d11_full_barrier(self);
    self->list->desktop->CopyBufferRegion(a.buffer, a.offset, g_counters, (u64)counter * COUNTER_STRIDE, 4);
    if (!a.permanent && a.buffer)
        a.buffer->Release();
    list_note_written_at(self->list, d3d11_buffer_address(self, dst) + offset, 4);
    end_other_work(self);
}

static void clear_unordered_view(D3d11Context* c, D3d11View* view, const UINT* uints, const FLOAT* floats) {
    if (!view)
        return;
    begin_other_work(c);
    D3d11TextureView v;
    if (d3d11_texture_view(view->descriptor, &v)) {
        if (!v.written)
            return;
        d3d11_use(c, v.resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        target_tiles_touch(v.resource->d3d12);
        Descriptors t = take_descriptors(c, 1);
        gpu_device()->CopyDescriptorsSimple(1, t.cpu, v.desktop, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        ID3D12GraphicsCommandList8* l = c->list->desktop;
        l->SetDescriptorHeaps(1, &t.heap);
        if (uints)
            l->ClearUnorderedAccessViewUint(t.gpu, v.desktop, v.written, uints, 0, nullptr);
        else
            l->ClearUnorderedAccessViewFloat(t.gpu, v.desktop, v.written, floats, 0, nullptr);
    } else if (view->resource->dimension == D3D11_RESOURCE_DIMENSION_BUFFER) {
        // Raw and structured buffers are filled with the first value.
        const u64* h = view->descriptor;
        u32 stride = (u32)(h[0] >> 48) & 0x3FFF;
        u32 value;
        memcpy(&value, uints ? (const void*)uints : floats, sizeof(value));
        list_fill_32bit_x(c->list, h[0] & D3D11_DESCRIPTOR_ADDRESS_MASK,
                          (u64)(u32)h[1] * (stride ? stride : 1), value, 0);
    }
    end_other_work(c);
}

static void WINAPI context_clear_uav_uint(D3d11Context* self, D3d11View* view, const UINT values[4]) {
    clear_unordered_view(self, view, values, nullptr);
}

static void WINAPI context_clear_uav_float(D3d11Context* self, D3d11View* view, const FLOAT values[4]) {
    clear_unordered_view(self, view, nullptr, values);
}

// Pipelines drawing mips, per target format; made on first use.
static SRWLOCK g_mip_lock = SRWLOCK_INIT;
static ID3D12RootSignature* g_mip_signature;
static ID3D12PipelineState* g_mip_pipelines[256];

static ID3D12PipelineState* mip_pipeline(DXGI_FORMAT format) {
    AcquireSRWLockExclusive(&g_mip_lock);
    ID3D12PipelineState** pipeline = &g_mip_pipelines[(u8)format];
    if (!g_mip_signature && FAILED(gpu_device()->CreateRootSignature(0, k_mip_vs, sizeof(k_mip_vs),
                                                                     IID_PPV_ARGS(&g_mip_signature))))
        FATAL("no root signature to make mips with");
    if (!*pipeline) {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
        d.pRootSignature = g_mip_signature;
        d.VS = {k_mip_vs, sizeof(k_mip_vs)};
        d.PS = {k_mip_ps, sizeof(k_mip_ps)};
        d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        d.SampleMask = UINT_MAX;
        d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        d.NumRenderTargets = 1;
        d.RTVFormats[0] = format;
        d.SampleDesc.Count = 1;
        HRESULT hr = gpu_device()->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(pipeline));
        if (FAILED(hr))
            LOG_W("d3d11", "mips of format %u can't be made (0x%08lx)", format, (unsigned long)hr);
    }
    ReleaseSRWLockExclusive(&g_mip_lock);
    return *pipeline;
}

static void mip_barrier(D3d11Context* c, const D3d11Resource* r, u32 subresource, bool read) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = (ID3D12Resource*)r->d3d12;
    b.Transition.Subresource = subresource;
    b.Transition.StateBefore = read ? D3D12_RESOURCE_STATE_RENDER_TARGET : READ_STATE;
    b.Transition.StateAfter = read ? READ_STATE : D3D12_RESOURCE_STATE_RENDER_TARGET;
    console_record_resource_barriers(c->list, 1, &b);
}

static void WINAPI context_generate_mips(D3d11Context* self, D3d11View* view) {
    if (!view || !view->slot)
        return;
    D3d11Resource* r = view->resource;
    const D3D11_TEXTURE2D_DESC& t = r->texture2d.desktop;
    if (r->dimension != D3D11_RESOURCE_DIMENSION_TEXTURE2D || !(t.BindFlags & D3D11_BIND_RENDER_TARGET)) {
        LOG_W_ONCE("d3d11", "mips are only made for 2D render targets");
        return;
    }
    ID3D12PipelineState* pipeline = mip_pipeline(view->format);
    if (!pipeline)
        return;
    begin_other_work(self);
    d3d11_use(self, r, D3D12_RESOURCE_STATE_RENDER_TARGET);
    for (u32 slice = 0; slice < t.ArraySize; slice++) {
        for (u32 mip = 1; mip < t.MipLevels; mip++) {
            u32 source = slice * t.MipLevels + mip - 1;
            D3D11_RENDER_TARGET_VIEW_DESC td = {view->format, D3D11_RTV_DIMENSION_TEXTURE2DARRAY};
            td.Texture2DArray = {mip, slice, 1};
            D3d11View* target;
            if (FAILED(d3d11_create_render_target_view(g_d3d11_device, r, &td, &target)))
                break;
            D3D12_SHADER_RESOURCE_VIEW_DESC sd = {view->format, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                                                  D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            sd.Texture2DArray = {mip - 1, 1, slice, 1};
            Descriptors table = take_descriptors(self, 1);
            write_texture_srv(g_d3d11_device->d3d12, r->d3d12, &sd, 0, table.cpu);

            mip_barrier(self, r, source, true);
            list_om_set_render_targets(self->list, 1, &target->target, FALSE, nullptr);
            u32 width = t.Width >> mip ? t.Width >> mip : 1, height = t.Height >> mip ? t.Height >> mip : 1;
            D3D12_VIEWPORT viewport = {0, 0, (f32)width, (f32)height, 0, 1};
            D3D12_RECT scissor = {0, 0, (LONG)width, (LONG)height};
            ID3D12GraphicsCommandList8* l = self->list->desktop;
            l->SetDescriptorHeaps(1, &table.heap);
            SLUDGE_PIX_GPU(l, "D3D11/Generate mip");
            l->SetGraphicsRootSignature(g_mip_signature);
            l->SetGraphicsRootDescriptorTable(0, table.gpu);
            l->SetPipelineState(pipeline);
            l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l->RSSetViewports(1, &viewport);
            l->RSSetScissorRects(1, &scissor);
            l->DrawInstanced(3, 1, 0, 0);
            mip_barrier(self, r, source, false);
            d3d11_release(target);
        }
    }
    list_om_set_render_targets(self->list, 0, nullptr, FALSE, nullptr);
    end_other_work(self);
}

// --- queries -----------------------------------------------------------------------------------------

#define QUERIES 4096
static ID3D12QueryHeap* g_query_heap;
static ID3D12Resource* g_query_results; // the CPU reads them, by the query's index
static const u64* g_query_data;
static SRWLOCK g_query_lock = SRWLOCK_INIT;
static u32 g_free_queries[QUERIES];
static u32 g_free_query_count;

bool d3d11_query_take(u32* index) {
    AcquireSRWLockExclusive(&g_query_lock);
    bool any = g_free_query_count != 0;
    if (any)
        *index = g_free_queries[--g_free_query_count];
    ReleaseSRWLockExclusive(&g_query_lock);
    return any;
}

void d3d11_query_give(u32 index) {
    AcquireSRWLockExclusive(&g_query_lock);
    g_free_queries[g_free_query_count++] = index;
    ReleaseSRWLockExclusive(&g_query_lock);
}

static bool counts_samples(const D3d11Query* q) {
    return q->desc.Query == D3D11_QUERY_OCCLUSION || q->desc.Query == D3D11_QUERY_OCCLUSION_PREDICATE;
}

static void WINAPI context_begin(D3d11Context* self, D3d11Query* query) {
    if (!query || !counts_samples(query))
        return;
    self->list->desktop->BeginQuery(g_query_heap, D3D12_QUERY_TYPE_OCCLUSION, query->index);
    self->list->open_queries++; // the list isn't split meanwhile
}

static void WINAPI context_end(D3d11Context* self, D3d11Query* query) {
    if (!query)
        return;
    if (counts_samples(query)) {
        ID3D12GraphicsCommandList8* l = self->list->desktop;
        l->EndQuery(g_query_heap, D3D12_QUERY_TYPE_OCCLUSION, query->index);
        l->ResolveQueryData(g_query_heap, D3D12_QUERY_TYPE_OCCLUSION, query->index, 1, g_query_results,
                            (u64)query->index * 8);
        self->list->open_queries--;
    }
    query->submission = 0;
    d3d11_batch_end_query(self, query);
}

static HRESULT WINAPI context_get_data(D3d11Context* self, D3d11Query* query, void* data, UINT size,
                                       UINT flags) {
    if (!query)
        return E_INVALIDARG;
    if (!query->submission && !(flags & D3D11_ASYNC_GETDATA_DONOTFLUSH) && !self->deferred)
        d3d11_submit(self);
    if (!query->submission || !d3d11_submission_done(query->submission))
        return S_FALSE;
    if (!data)
        return S_OK;
    u64 samples = counts_samples(query) ? g_query_data[query->index] : 0;
    if (query->desc.Query == D3D11_QUERY_OCCLUSION && size >= sizeof(u64))
        memcpy(data, &samples, sizeof(samples));
    else if (size >= sizeof(BOOL))
        *(BOOL*)data = query->desc.Query == D3D11_QUERY_EVENT || samples != 0;
    return S_OK;
}

// Work under a predicate may be done whatever its result.
static void WINAPI context_set_predication(D3d11Context*, D3d11Query*, BOOL) {}

// --- entries -----------------------------------------------------------------------------------------

// The setters of a stage, whose table entries are all over the table.
#define STAGE_ENTRIES(stage, constants, constants1, views, samplers, fast, placement)                        \
    CONSOLE_ENTRY(constants, context_set_constant_buffers<stage>),                                           \
        CONSOLE_ENTRY(constants1, context_set_constant_buffers1<stage>),                                     \
        CONSOLE_ENTRY(views, context_set_shader_resources<stage>),                                           \
        CONSOLE_ENTRY(samplers, context_set_samplers<stage>),                                                \
        CONSOLE_ENTRY(fast, context_set_fast_constant_buffer<stage>),                                        \
        CONSOLE_ENTRY(fast + 1, context_set_fast_shader_resource<stage>),                                    \
        CONSOLE_ENTRY(fast + 2, context_set_fast_sampler<stage>),                                            \
        CONSOLE_ENTRY(placement, context_set_placement_constant_buffer<stage>)

const ConsoleEntry k_d3d11_draw_entries[] = {
    STAGE_ENTRIES(STAGE_VERTEX, 8, 119, 25, 26, 163, 182),
    STAGE_ENTRIES(STAGE_PIXEL, 17, 123, 9, 11, 160, 180),
    STAGE_ENTRIES(STAGE_GEOMETRY, 23, 122, 31, 32, 166, 184),
    STAGE_ENTRIES(STAGE_COMPUTE, 71, 124, 67, 70, 169, 186),
    STAGE_ENTRIES(STAGE_HULL, 62, 120, 59, 61, 172, 188),
    STAGE_ENTRIES(STAGE_DOMAIN, 66, 121, 63, 65, 175, 190),
    CONSOLE_ENTRY(10, context_ps_set_shader),
    CONSOLE_ENTRY(12, context_vs_set_shader),
    CONSOLE_ENTRY(13, context_draw_indexed),
    CONSOLE_ENTRY(14, context_draw),
    CONSOLE_ENTRY(18, context_set_input_layout),
    CONSOLE_ENTRY(19, context_set_vertex_buffers),
    CONSOLE_ENTRY(20, context_set_index_buffer),
    CONSOLE_ENTRY(21, context_draw_indexed_instanced),
    CONSOLE_ENTRY(22, context_draw_instanced),
    CONSOLE_ENTRY(24, context_set_shader<STAGE_GEOMETRY>),
    CONSOLE_ENTRY(27, context_begin),
    CONSOLE_ENTRY(28, context_end),
    CONSOLE_ENTRY(29, context_get_data),
    CONSOLE_ENTRY(30, context_set_predication),
    CONSOLE_ENTRY(33, context_om_set_render_targets),
    CONSOLE_ENTRY(34, context_om_set_render_targets_and_uavs),
    CONSOLE_ENTRY(35, context_om_set_blend_state),
    CONSOLE_ENTRY(36, context_om_set_depth_stencil_state),
    CONSOLE_ENTRY(39, context_draw_indexed_instanced_indirect),
    CONSOLE_ENTRY(40, context_draw_instanced_indirect),
    CONSOLE_ENTRY(41, context_dispatch),
    CONSOLE_ENTRY(42, context_dispatch_indirect),
    CONSOLE_ENTRY(43, context_rs_set_state),
    CONSOLE_ENTRY(44, context_rs_set_viewports),
    CONSOLE_ENTRY(45, context_rs_set_scissor_rects),
    CONSOLE_ENTRY(46, context_copy_subresource_region),
    CONSOLE_ENTRY(47, context_copy_resource),
    CONSOLE_ENTRY(48, context_update_subresource),
    CONSOLE_ENTRY(49, context_copy_structure_count),
    CONSOLE_ENTRY(51, context_clear_uav_uint),
    CONSOLE_ENTRY(52, context_clear_uav_float),
    CONSOLE_ENTRY(54, context_generate_mips),
    CONSOLE_ENTRY(57, context_resolve_subresource),
    CONSOLE_ENTRY(60, context_set_shader<STAGE_HULL>),
    CONSOLE_ENTRY(64, context_set_shader<STAGE_DOMAIN>),
    CONSOLE_ENTRY(68, context_cs_set_unordered_access_views),
    CONSOLE_ENTRY(69, context_set_shader<STAGE_COMPUTE>),
    CONSOLE_ENTRY(89, context_om_get_render_targets),
    CONSOLE_ENTRY(91, context_om_get_blend_state),
    CONSOLE_ENTRY(92, context_om_get_depth_stencil_state),
    CONSOLE_ENTRY(94, context_rs_get_state),
    CONSOLE_ENTRY(95, context_rs_get_viewports),
    CONSOLE_ENTRY(110, d3d11_draw_state_clear),
    CONSOLE_ENTRY(156, context_remap_constant_buffer),
    CONSOLE_ENTRY(157, context_remap_shader_resource),
    CONSOLE_ENTRY(158, context_remap_sampler),
    CONSOLE_ENTRY(159, context_remap_vertex_buffer),
    CONSOLE_ENTRY(193, context_set_placement_index_buffer),
    CONSOLE_ENTRY(196, context_enable_automatic_flush),
    CONSOLE_ENTRY(197, context_send_event),
    CONSOLE_ENTRY(205, context_om_set_depth_bounds),
    CONSOLE_ENTRY(207, context_om_set_sample_mask),
    CONSOLE_ENTRY(208, context_make_ce_space),
    CONSOLE_ENTRY(209, context_set_fast_resources),
    CONSOLE_ENTRY(222, context_set_primitive_reset_index),
    CONSOLE_ENTRY(223, context_set_view_min_lod),
    CONSOLE_ENTRY(237, context_rs_set_msaa_settings), // the scan converter's
    CONSOLE_ENTRY(238, context_rs_set_msaa_settings), // coverage's
    CONSOLE_ENTRY(239, context_rs_set_sample_positions),
    CONSOLE_ENTRY(254, context_store_constant_ram),
    CONSOLE_ENTRY(255, context_load_constant_ram),
};
const u32 k_d3d11_draw_entry_count = ARRAY_COUNT(k_d3d11_draw_entries);

void d3d11_draw_init() {
    ID3D12Device* device = gpu_device();
    g_view_stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    g_sampler_stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    D3D12_DESCRIPTOR_HEAP_DESC nulls = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2 * NULL_VIEW_DIMENSIONS};
    D3D12_DESCRIPTOR_HEAP_DESC samplers = {D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, ARRAY_COUNT(g_samplers),
                                           D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    D3D12_QUERY_HEAP_DESC queries = {D3D12_QUERY_HEAP_TYPE_OCCLUSION, QUERIES};
    if (FAILED(device->CreateDescriptorHeap(&nulls, IID_PPV_ARGS(&g_null_views))) ||
        FAILED(device->CreateDescriptorHeap(&samplers, IID_PPV_ARGS(&g_sampler_heap))) ||
        FAILED(device->CreateQueryHeap(&queries, IID_PPV_ARGS(&g_query_heap))))
        FATAL("no descriptor or query heaps for Direct3D 11");
    for (u32 i = 0; i < NULL_VIEW_DIMENSIONS; i++) {
        write_null_view(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 0, i, null_view(false, i));
        write_null_view(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, SHADOW_VIEW_UAV, i, null_view(true, i));
    }
    g_zeros = new_buffer(ZERO_BYTES, D3D12_HEAP_TYPE_DEFAULT, "D3D11 zeros");
    g_discard = new_buffer(ZERO_BYTES, D3D12_HEAP_TYPE_DEFAULT, "D3D11 discarded writes");
    g_counters = new_buffer(64 * COUNTER_STRIDE, D3D12_HEAP_TYPE_DEFAULT, "D3D11 append counters");
    g_query_results = new_buffer(QUERIES * 8, D3D12_HEAP_TYPE_READBACK, "D3D11 query results");
    g_query_results->Map(0, nullptr, (void**)&g_query_data);
    for (u32 i = 0; i < QUERIES; i++)
        g_free_queries[g_free_query_count++] = i;
    g_draw_signature = new_command_signature(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, sizeof(D3D12_DRAW_ARGUMENTS));
    g_draw_indexed_signature = new_command_signature(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
                                                     sizeof(D3D12_DRAW_INDEXED_ARGUMENTS));
    g_dispatch_signature =
        new_command_signature(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, sizeof(D3D12_DISPATCH_ARGUMENTS));
}
