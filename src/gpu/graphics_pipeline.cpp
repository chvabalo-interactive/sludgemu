#include "gpu/graphics_pipeline.h"
#include "gpu/pipeline_admission.h"
#include "gpu/shader_notice.h"

#include <string.h>

#include <stdlib.h>
#include "common/log.h"

static ID3D12Device* g_device = nullptr;
static ID3D12Device2* g_device2 = nullptr; // pipeline state streams (mesh pipelines)
static bool g_logic_ops = false;           // the device has output merger logic operations
static bool g_alpha_blend_factor = false;  // the blend constant's alpha can be a color factor

void graphics_pipeline_init(ID3D12Device* device) {
    g_device = device;
    if (g_device2)
        g_device2->Release();
    g_device2 = nullptr;
    g_logic_ops = false;
    g_alpha_blend_factor = false;
    if (!device)
        return;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&g_device2))))
        g_device2 = nullptr;
    D3D12_FEATURE_DATA_D3D12_OPTIONS o0 = {};
    g_logic_ops = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o0, sizeof(o0))) &&
                  o0.OutputMergerLogicOp;
    D3D12_FEATURE_DATA_D3D12_OPTIONS13 o13 = {};
    g_alpha_blend_factor =
        SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13, &o13, sizeof(o13))) &&
        o13.AlphaBlendFactorSupported;
}

// --- fixed state, field by field ---------------------------------------------------------------------

static void copy_target(const D3D12_RENDER_TARGET_BLEND_DESC& in, D3D12_RENDER_TARGET_BLEND_DESC* out) {
    out->BlendEnable = in.BlendEnable != FALSE;
    out->LogicOpEnable = in.LogicOpEnable != FALSE;
    if (out->BlendEnable) {
        out->SrcBlend = in.SrcBlend;
        out->DestBlend = in.DestBlend;
        out->BlendOp = in.BlendOp;
        out->SrcBlendAlpha = in.SrcBlendAlpha;
        out->DestBlendAlpha = in.DestBlendAlpha;
        out->BlendOpAlpha = in.BlendOpAlpha;
    } else {
        // Canonical neutral factors (ignored by D3D12 when BlendEnable is FALSE, and always valid).
        out->SrcBlend = D3D12_BLEND_ONE;
        out->DestBlend = D3D12_BLEND_ZERO;
        out->BlendOp = D3D12_BLEND_OP_ADD;
        out->SrcBlendAlpha = D3D12_BLEND_ONE;
        out->DestBlendAlpha = D3D12_BLEND_ZERO;
        out->BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    out->LogicOp = out->LogicOpEnable ? in.LogicOp : D3D12_LOGIC_OP_NOOP;
    out->RenderTargetWriteMask = in.RenderTargetWriteMask;
}

static void copy_stencil_face(const D3D12_DEPTH_STENCILOP_DESC& in, D3D12_DEPTH_STENCILOP_DESC* out) {
    out->StencilFailOp = in.StencilFailOp;
    out->StencilDepthFailOp = in.StencilDepthFailOp;
    out->StencilPassOp = in.StencilPassOp;
    out->StencilFunc = in.StencilFunc;
}

void pipeline_fixed_normalize(const PipelineFixedState& in, PipelineFixedState* out) {
    memset(out, 0, sizeof(*out));
    out->blend.AlphaToCoverageEnable = in.blend.AlphaToCoverageEnable != FALSE;
    out->blend.IndependentBlendEnable = in.blend.IndependentBlendEnable != FALSE;
    u32 rt_count = out->blend.IndependentBlendEnable ? 8u : 1u;
    for (u32 i = 0; i < rt_count; i++)
        copy_target(in.blend.RenderTarget[i], &out->blend.RenderTarget[i]);
    if (!out->blend.IndependentBlendEnable) {
        // Ignored by D3D12 when IndependentBlendEnable is FALSE; keep valid neutral state
        // (do not propagate LogicOpEnable=TRUE from RenderTarget[0] onto RT1..7).
        const D3D12_RENDER_TARGET_BLEND_DESC neutral = {
            FALSE,
            FALSE,
            D3D12_BLEND_ONE,
            D3D12_BLEND_ZERO,
            D3D12_BLEND_OP_ADD,
            D3D12_BLEND_ONE,
            D3D12_BLEND_ZERO,
            D3D12_BLEND_OP_ADD,
            D3D12_LOGIC_OP_NOOP,
            D3D12_COLOR_WRITE_ENABLE_ALL,
        };
        for (u32 i = 1; i < 8; i++)
            out->blend.RenderTarget[i] = neutral;
    }
    const D3D12_RASTERIZER_DESC& r = in.rasterizer;
    D3D12_RASTERIZER_DESC& ro = out->rasterizer;
    ro.FillMode = r.FillMode;
    ro.CullMode = r.CullMode;
    ro.FrontCounterClockwise = r.FrontCounterClockwise != FALSE;
    ro.DepthBias = r.DepthBias;
    ro.DepthBiasClamp = r.DepthBiasClamp;
    ro.SlopeScaledDepthBias = r.SlopeScaledDepthBias;
    ro.DepthClipEnable = r.DepthClipEnable != FALSE;
    ro.MultisampleEnable = r.MultisampleEnable != FALSE;
    ro.AntialiasedLineEnable = r.AntialiasedLineEnable != FALSE;
    ro.ForcedSampleCount = r.ForcedSampleCount;
    ro.ConservativeRaster = r.ConservativeRaster;
    const D3D12_DEPTH_STENCIL_DESC& d = in.depth_stencil;
    D3D12_DEPTH_STENCIL_DESC& dout = out->depth_stencil;
    dout.DepthEnable = d.DepthEnable != FALSE;
    if (dout.DepthEnable) {
        dout.DepthWriteMask = d.DepthWriteMask;
        dout.DepthFunc = d.DepthFunc;
    } else {
        dout.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        dout.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    }
    dout.StencilEnable = d.StencilEnable != FALSE;
    if (dout.StencilEnable) {
        dout.StencilReadMask = d.StencilReadMask;
        dout.StencilWriteMask = d.StencilWriteMask;
        copy_stencil_face(d.FrontFace, &dout.FrontFace);
        copy_stencil_face(d.BackFace, &dout.BackFace);
    } else {
        dout.StencilReadMask = 0;
        dout.StencilWriteMask = 0;
        dout.FrontFace = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
                          D3D12_COMPARISON_FUNC_ALWAYS};
        dout.BackFace = dout.FrontFace;
    }
    out->sample_mask = in.sample_mask;
    out->topology_type = in.topology_type;
    out->strip_cut = in.strip_cut;
    u32 count = in.element_count < SHADER_MAX_VERTEX_ELEMENTS ? in.element_count : SHADER_MAX_VERTEX_ELEMENTS;
    out->element_count = (u8)count;
    // Elements past the count are never read: left zero, so that equal states are equal bytes.
    for (u32 i = 0; i < count; i++) {
        out->elements[i].slot = in.elements[i].slot;
        out->elements[i].offset = in.elements[i].offset;
        out->elements[i].format = in.elements[i].format;
        out->element_per_instance[i] = in.element_per_instance[i];
        out->element_step_rate[i] = in.element_step_rate[i];
    }
}

static u64 fixed_hash_u64(u64 h, u64 v) {
    for (u32 i = 0; i < 8; i++) {
        h ^= (v >> (8 * i)) & 0xFF;
        h *= 0x100000001b3ull;
    }
    return h;
}

// Field by field: the descriptions have padding, which titles leave as it was on their side.
u64 pipeline_fixed_hash(const PipelineFixedState& f, u64 h) {
    const D3D12_BLEND_DESC& b = f.blend;
    h = fixed_hash_u64(h, b.AlphaToCoverageEnable);
    h = fixed_hash_u64(h, b.IndependentBlendEnable);
    for (u32 i = 0; i < 8; i++) {
        const D3D12_RENDER_TARGET_BLEND_DESC& t = b.RenderTarget[i];
        h = fixed_hash_u64(h, t.BlendEnable | (u64)t.LogicOpEnable << 1 | (u64)t.RenderTargetWriteMask << 2);
        h = fixed_hash_u64(h, t.SrcBlend | (u64)t.DestBlend << 8 | (u64)t.BlendOp << 16 |
                            (u64)t.SrcBlendAlpha << 24 | (u64)t.DestBlendAlpha << 32 |
                            (u64)t.BlendOpAlpha << 40 | (u64)t.LogicOp << 48);
    }
    const D3D12_RASTERIZER_DESC& r = f.rasterizer;
    h = fixed_hash_u64(h, r.FillMode | (u64)r.CullMode << 8 | (u64)r.FrontCounterClockwise << 16 |
                        (u64)r.DepthClipEnable << 17 | (u64)r.MultisampleEnable << 18 |
                        (u64)r.AntialiasedLineEnable << 19 | (u64)r.ConservativeRaster << 20 |
                        (u64)r.ForcedSampleCount << 32);
    u32 bits;
    h = fixed_hash_u64(h, (u32)r.DepthBias);
    memcpy(&bits, &r.DepthBiasClamp, 4);
    h = fixed_hash_u64(h, bits);
    memcpy(&bits, &r.SlopeScaledDepthBias, 4);
    h = fixed_hash_u64(h, bits);
    const D3D12_DEPTH_STENCIL_DESC& d = f.depth_stencil;
    h = fixed_hash_u64(h, d.DepthEnable | (u64)d.DepthWriteMask << 1 | (u64)d.DepthFunc << 8 |
                        (u64)d.StencilEnable << 16 | (u64)d.StencilReadMask << 24 |
                        (u64)d.StencilWriteMask << 32);
    const D3D12_DEPTH_STENCILOP_DESC* faces[2] = {&d.FrontFace, &d.BackFace};
    for (const D3D12_DEPTH_STENCILOP_DESC* s : faces)
        h = fixed_hash_u64(h, s->StencilFailOp | (u64)s->StencilDepthFailOp << 8 | (u64)s->StencilPassOp << 16 |
                            (u64)s->StencilFunc << 24);
    h = fixed_hash_u64(h, f.sample_mask);
    h = fixed_hash_u64(h, f.topology_type | (u64)f.strip_cut << 8 | (u64)f.element_count << 16);
    for (u32 i = 0; i < f.element_count && i < SHADER_MAX_VERTEX_ELEMENTS; i++) {
        const VertexElement& e = f.elements[i];
        h = fixed_hash_u64(h, e.slot | (u64)f.element_per_instance[i] << 8 | (u64)e.format << 16);
        h = fixed_hash_u64(h, e.offset | (u64)f.element_step_rate[i] << 32);
    }
    return h;
}

// --- fixed-state interning and variant storage ----------------------------------------------------
//
// Interned normalized fixed states: fixed bucket heads with chained, individually allocated
// nodes, every reference change under the one lock. No growth allocation and no tombstones:
// releasing the last reference unlinks its node from its bucket chain directly. A node's address
// never moves, so an interned pointer stays valid while any reference is held. The bucket hash
// is pipeline_fixed_hash (equality is bytewise on the normalized state), the same field-by-field
// hash pipeline identities are keyed by.
#define FIXED_BUCKETS 2048u

struct FixedNode {
    PipelineFixedState state; // first: interned pointers point here
    u64 hash;
    long refs;
    FixedNode* next;
};

static SRWLOCK g_fixed_lock = SRWLOCK_INIT;
static FixedNode* g_fixed_buckets[FIXED_BUCKETS];

const PipelineFixedState* pipeline_fixed_intern(const PipelineFixedState& raw) {
    PipelineFixedState norm;
    pipeline_fixed_normalize(raw, &norm);
    u64 h = pipeline_fixed_hash(norm, 0xcbf29ce484222325ull);
    u32 bucket = (u32)(h % FIXED_BUCKETS);
    AcquireSRWLockExclusive(&g_fixed_lock);
    for (FixedNode* n = g_fixed_buckets[bucket]; n; n = n->next) {
        if (n->hash == h) {
            if (memcmp(&n->state, &norm, sizeof(norm)) == 0) {
                n->refs += 1;
                const PipelineFixedState* found = &n->state;
                ReleaseSRWLockExclusive(&g_fixed_lock);
                return found;
            }
        }
    }
    FixedNode* node = (FixedNode*)malloc(sizeof(FixedNode));
    if (!node) {
        ReleaseSRWLockExclusive(&g_fixed_lock);
        return nullptr;
    }
    memcpy(&node->state, &norm, sizeof(norm)); // whole normalized state, padding included
    node->hash = h;
    node->refs = 1;
    node->next = g_fixed_buckets[bucket];
    g_fixed_buckets[bucket] = node;
    ReleaseSRWLockExclusive(&g_fixed_lock);
    return &node->state;
}

void pipeline_fixed_release(const PipelineFixedState* state) {
    if (!state)
        return;
    FixedNode* node = (FixedNode*)state;
    AcquireSRWLockExclusive(&g_fixed_lock);
    if (--node->refs > 0) {
        ReleaseSRWLockExclusive(&g_fixed_lock);
        return;
    }
    u32 bucket = (u32)node->hash % FIXED_BUCKETS;
    FixedNode** link = &g_fixed_buckets[bucket];
    while (*link != node)
        link = &(*link)->next;
    *link = node->next;
    ReleaseSRWLockExclusive(&g_fixed_lock);
    free(node);
}

// --- desktop pipeline variants (see PipelineVariantStore in the header) ----------------------------

void pipeline_variant_store_init(PipelineVariantStore* store, u32 max_slots) {
    InitializeSRWLock(&store->lock);
    store->count = 0;
    store->slots = nullptr;
    store->own_slots = false;
    store->key_flags = 0;
    store->max_slots = max_slots;
}

PipelineVariant* pipeline_variant_find(PipelineVariantStore* store, const PipelineOutputs& key) {
    return pipeline_variant_find_inline(store, key);
}

PipelineVariant* pipeline_variant_add(PipelineVariantStore* store, const PipelineOutputs& key, u32 builder,
                                      bool* added, bool* oom, u8 key_flags) {
    *added = false;
    if (oom)
        *oom = false;
    AcquireSRWLockExclusive(&store->lock);
    PipelineVariant* v = pipeline_variant_find_inline(store, key);
    if (!v) {
        if (store->count != (long)store->max_slots) {
            PipelineVariant* slots = store->slots;
            if (!slots) {
                slots = (PipelineVariant*)calloc((usize)store->max_slots, sizeof(PipelineVariant));
                if (!slots) {
                    if (oom)
                        *oom = true;
                } else {
                    store->own_slots = true;
                    InterlockedExchangePointer((void* volatile*)&store->slots, slots);
                }
            }
            if (slots) {
                v = &slots[store->count];
                v->outputs = key;
                v->state = VARIANT_BUILDING;
                v->builder = builder;
                v->build_claimed = builder ? 1 : 0; // a builder builds what it adds; the rest is zero from the calloc
                if (store->count == 0)
                    store->key_flags = key_flags;
                InterlockedIncrement(&store->count); // publishes it, filled in
                *added = true;
            }
        }
    }
    ReleaseSRWLockExclusive(&store->lock);
    return v;
}

void pipeline_variant_store_destroy(PipelineVariantStore* store, void (*retire)(void*)) {
    PipelineVariant* slots = store->slots;
    if (!slots)
        return;
    long count = store->count; // quiescent: every holder of the owning object has released it
    if (retire) {
        for (long i = 0; i != count; i++)
            retire(slots[i].desktop);
    }
    if (store->own_slots)
        free(slots); // a tail slot belongs to the owning object and dies with it
    store->slots = nullptr;
    store->own_slots = false;
    store->key_flags = 0;
    store->count = 0;
}

// --- blend state for the formats drawn to ------------------------------------------------------------

static bool factor_reads_src1(D3D12_BLEND f) {
    return f >= D3D12_BLEND_SRC1_COLOR && f <= D3D12_BLEND_INV_SRC1_ALPHA;
}

static bool target_reads_src1(const D3D12_RENDER_TARGET_BLEND_DESC& t) {
    return t.BlendEnable && (factor_reads_src1(t.SrcBlend) || factor_reads_src1(t.DestBlend) ||
                             factor_reads_src1(t.SrcBlendAlpha) || factor_reads_src1(t.DestBlendAlpha));
}

// Field by field: descriptions copied from titles carry their padding as it was.
static bool same_target_state(const D3D12_RENDER_TARGET_BLEND_DESC& a,
                              const D3D12_RENDER_TARGET_BLEND_DESC& b) {
    return a.BlendEnable == b.BlendEnable && a.LogicOpEnable == b.LogicOpEnable && a.SrcBlend == b.SrcBlend &&
           a.DestBlend == b.DestBlend && a.BlendOp == b.BlendOp && a.SrcBlendAlpha == b.SrcBlendAlpha &&
           a.DestBlendAlpha == b.DestBlendAlpha && a.BlendOpAlpha == b.BlendOpAlpha &&
           a.LogicOp == b.LogicOp && a.RenderTargetWriteMask == b.RenderTargetWriteMask;
}

// A factor desktop accepts at all (the hardware's two legacy "both" factors and values past the last
// one have no desktop name).
static bool factor_known(D3D12_BLEND f) {
    return (f >= D3D12_BLEND_ZERO && f <= D3D12_BLEND_SRC_ALPHA_SAT) ||
           (f >= D3D12_BLEND_BLEND_FACTOR && f <= D3D12_BLEND_INV_ALPHA_FACTOR);
}

// The factor for an alpha slot. The hardware reads the alpha channel of whatever a factor names
// there, so a color factor means its alpha twin; desktop accepts only the alpha names in these slots.
// The blend constant's alpha needs no extra device support in an alpha slot either.
static D3D12_BLEND alpha_slot_factor(D3D12_BLEND f) {
    switch (f) {
    case D3D12_BLEND_SRC_COLOR:
        return D3D12_BLEND_SRC_ALPHA;
    case D3D12_BLEND_INV_SRC_COLOR:
        return D3D12_BLEND_INV_SRC_ALPHA;
    case D3D12_BLEND_DEST_COLOR:
        return D3D12_BLEND_DEST_ALPHA;
    case D3D12_BLEND_INV_DEST_COLOR:
        return D3D12_BLEND_INV_DEST_ALPHA;
    case D3D12_BLEND_SRC1_COLOR:
        return D3D12_BLEND_SRC1_ALPHA;
    case D3D12_BLEND_INV_SRC1_COLOR:
        return D3D12_BLEND_INV_SRC1_ALPHA;
    case D3D12_BLEND_ALPHA_FACTOR:
        return g_alpha_blend_factor ? f : D3D12_BLEND_BLEND_FACTOR;
    case D3D12_BLEND_INV_ALPHA_FACTOR:
        return g_alpha_blend_factor ? f : D3D12_BLEND_INV_BLEND_FACTOR;
    default:
        return f;
    }
}

static void check_color_factor(D3D12_BLEND f) {
    if (!factor_known(f))
        LOG_W_ONCE("d3d12", "blend factor %u has no desktop equivalent; pipelines using it fail", (u32)f);
    else if ((f == D3D12_BLEND_ALPHA_FACTOR || f == D3D12_BLEND_INV_ALPHA_FACTOR) && !g_alpha_blend_factor)
        LOG_W_ONCE("d3d12", "the blend constant's alpha as a color factor isn't supported by this device; "
                            "pipelines using it fail");
}

// What the bound format allows on desktop. The runtime refuses pipelines whose targets can't do
// what their blend state asks.
static void target_format_support(DXGI_FORMAT format, bool* blendable, bool* logic_op) {
    D3D12_FEATURE_DATA_FORMAT_SUPPORT s = {format, D3D12_FORMAT_SUPPORT1_NONE, D3D12_FORMAT_SUPPORT2_NONE};
    if (!g_device || FAILED(g_device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &s, sizeof(s)))) {
        *blendable = false;
        *logic_op = false;
        return;
    }
    *blendable = (s.Support1 & D3D12_FORMAT_SUPPORT1_BLENDABLE) != 0;
    *logic_op = g_logic_ops && (s.Support2 & D3D12_FORMAT_SUPPORT2_OUTPUT_MERGER_LOGIC_OP) != 0;
}

// The desktop blend description for a pipeline drawn to `o`'s formats. Console hardware takes blend
// states the desktop runtime refuses (the whole pipeline then fails and its draws are skipped), so
// each is rewritten to what the console hardware does with it. Runs once per variant, never per draw.
// A description that needs nothing is returned as it came, so desktop pipelines (and the driver's
// cache of them) stay the same for every state that was already valid.
static D3D12_BLEND_DESC desktop_blend(const D3D12_BLEND_DESC& console, const PipelineOutputs& o) {
    D3D12_BLEND_DESC b = console;
    // Work per target: a shared description is the first target's state on every target.
    if (!b.IndependentBlendEnable)
        for (u32 i = 1; i < 8; i++)
            b.RenderTarget[i] = b.RenderTarget[0];
    b.IndependentBlendEnable = TRUE;

    bool changed = false;
    bool bound[8];
    bool any_logic_op = false;
    for (u32 i = 0; i < 8; i++) {
        D3D12_RENDER_TARGET_BLEND_DESC& t = b.RenderTarget[i];
        DXGI_FORMAT format =
            i < o.render_target_count ? (DXGI_FORMAT)o.render_target_formats[i] : DXGI_FORMAT_UNKNOWN;
        bound[i] = format != DXGI_FORMAT_UNKNOWN;
        if (!bound[i]) {
            // Nothing is written through this slot. A logic operation here would still make desktop
            // ask for one state on all targets (below), so it goes.
            if (t.LogicOpEnable) {
                t.LogicOpEnable = FALSE;
                changed = true;
            }
        } else {
            bool blendable, logic_op;
            target_format_support(format, &blendable, &logic_op);
            if (t.BlendEnable && !blendable) {
                // The color block can't blend integer data: it writes the shader's value as is,
                // which is what blending off means.
                t.BlendEnable = FALSE;
                changed = true;
                LOG_W_ONCE("d3d12",
                           "blending on render target format %u (not blendable) turned off, as the "
                           "console hardware bypasses it",
                           (u32)format);
            }
            if (t.LogicOpEnable && !logic_op) {
                t.LogicOpEnable = FALSE;
                changed = true;
                LOG_W_ONCE("d3d12",
                           "logic operation %u on render target format %u has no desktop support; "
                           "drawn as a copy",
                           (u32)t.LogicOp, (u32)format);
            }
        }
        // Factors are validated even while blending is off: alpha slots must use alpha names.
        D3D12_BLEND src_alpha = alpha_slot_factor(t.SrcBlendAlpha);
        D3D12_BLEND dst_alpha = alpha_slot_factor(t.DestBlendAlpha);
        if (src_alpha != t.SrcBlendAlpha || dst_alpha != t.DestBlendAlpha) {
            if (t.BlendEnable)
                LOG_W_ONCE("d3d12",
                           "a color blend factor in an alpha slot (%u, %u) is read as its alpha "
                           "factor",
                           (u32)t.SrcBlendAlpha, (u32)t.DestBlendAlpha);
            t.SrcBlendAlpha = src_alpha;
            t.DestBlendAlpha = dst_alpha;
            changed = true;
        }
        if (t.BlendEnable) {
            check_color_factor(t.SrcBlend);
            check_color_factor(t.DestBlend);
            if (!factor_known(src_alpha) || !factor_known(dst_alpha))
                LOG_W_ONCE("d3d12",
                           "alpha blend factor %u/%u has no desktop equivalent; pipelines using it "
                           "fail",
                           (u32)src_alpha, (u32)dst_alpha);
        } else if (!factor_known(t.SrcBlend) || !factor_known(t.DestBlend) || !factor_known(src_alpha) ||
                   !factor_known(dst_alpha)) {
            // Unused, but still validated: the neutral factors.
            t.SrcBlend = t.SrcBlendAlpha = D3D12_BLEND_ONE;
            t.DestBlend = t.DestBlendAlpha = D3D12_BLEND_ZERO;
            changed = true;
        }
        any_logic_op |= t.LogicOpEnable != FALSE;
    }

    // Desktop logic operations are one state for all targets: the first target's, with independent
    // blending off. That holds the console state only when every bound target has the same one.
    if (any_logic_op) {
        u32 first = 8;
        bool shared = true;
        for (u32 i = 0; i < 8; i++) {
            if (!bound[i])
                continue;
            if (first == 8)
                first = i;
            else if (!same_target_state(b.RenderTarget[i], b.RenderTarget[first]))
                shared = false;
        }
        if (shared) {
            b.RenderTarget[0] = b.RenderTarget[first];
            if (!console.IndependentBlendEnable &&
                same_target_state(b.RenderTarget[0], console.RenderTarget[0]))
                return console;
            b.IndependentBlendEnable = FALSE;
            return b;
        }
        LOG_W_ONCE("d3d12", "a logic operation that differs between render targets has no desktop "
                            "equivalent; drawn as a copy");
        for (u32 i = 0; i < 8; i++)
            b.RenderTarget[i].LogicOpEnable = FALSE;
        changed = true;
    }

    // Dual-source blending reads the shader's second output for the first target; desktop allows it
    // with independent blending off only, which gives every target the first target's state.
    if (target_reads_src1(b.RenderTarget[0])) {
        for (u32 i = 1; i < 8; i++)
            if (bound[i] && !same_target_state(b.RenderTarget[i], b.RenderTarget[0]))
                LOG_W_ONCE("d3d12", "dual-source blending with more render targets: the first target's "
                                    "blend state applies to all");
        if (!console.IndependentBlendEnable && same_target_state(b.RenderTarget[0], console.RenderTarget[0]))
            return console;
        b.IndependentBlendEnable = FALSE;
        return b;
    }
    for (u32 i = 1; i < 8; i++)
        if (target_reads_src1(b.RenderTarget[i]))
            LOG_W_ONCE("d3d12",
                       "dual-source blending on render target %u has no desktop equivalent; "
                       "pipelines using it fail",
                       i);
    return changed ? b : console;
}

// --- descriptions ------------------------------------------------------------------------------------

bool graphics_pipeline_describe(const PipelineFixedState& fixed, const PipelineOutputs& o, bool mesh,
                                ID3D12RootSignature* signature, const ShaderBinary& first,
                                const ShaderBinary* pixel, const D3D12_SHADER_BYTECODE* gs,
                                GraphicsPipelineDesc* out) {
    // Everything zero first, padding included: the warm-up's description must be the title's byte for
    // byte, whatever the stack held.
    memset(out, 0, sizeof(*out));
    out->mesh = mesh;
    PipelineFixedState f;
    pipeline_fixed_normalize(fixed, &f);
    D3D12_BLEND_DESC blend = desktop_blend(f.blend, o);
    UINT sample_mask = o.sample_mask_override ? o.sample_mask : f.sample_mask; // OMSetSampleMaskX replaces it
    D3D12_DEPTH_STENCIL_DESC depth_stencil = f.depth_stencil;
    if (o.depth_format == DXGI_FORMAT_UNKNOWN) {
        depth_stencil.DepthEnable = FALSE;
        depth_stencil.StencilEnable = FALSE;
    }
    UINT samples = o.sample_count ? o.sample_count : 1;
    D3D12_SHADER_BYTECODE ps = {};
    if (pixel)
        ps = {pixel->dxil, pixel->dxil_size};

    if (mesh) {
        MeshPipelineStream& s = out->stream;
        s.signature.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE;
        s.signature.value = signature;
        s.ms.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS;
        s.ms.value = {first.dxil, first.dxil_size};
        s.ps.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS;
        s.ps.value = ps;
        s.blend.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND;
        s.blend.value = blend;
        s.sample_mask.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK;
        s.sample_mask.value = sample_mask;
        s.rasterizer.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER;
        s.rasterizer.value = f.rasterizer;
        s.depth_stencil.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL;
        s.depth_stencil.value = depth_stencil;
        s.targets.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS;
        s.targets.value.NumRenderTargets = o.render_target_count;
        for (u32 i = 0; i < 8; i++)
            s.targets.value.RTFormats[i] = (DXGI_FORMAT)o.render_target_formats[i];
        s.depth_format.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT;
        s.depth_format.value = (DXGI_FORMAT)o.depth_format;
        s.samples.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC;
        s.samples.value.Count = samples;
        // What the translated mesh shader outputs: lines where the pipeline says so, else triangles.
        s.topology.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY;
        s.topology.value = f.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
                                                                                : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        return true;
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC& d = out->vertex;
    d.pRootSignature = signature;
    d.VS = {first.dxil, first.dxil_size};
    d.PS = ps;
    if (o.rect_list && !gs)
        return false;
    if (gs)
        d.GS = *gs;
    d.BlendState = blend;
    d.SampleMask = sample_mask;
    d.RasterizerState = f.rasterizer;
    d.DepthStencilState = depth_stencil;
    // Input elements the vertex shader reads, by element index; raw fetches read dwords.
    u32 element_count = 0;
    for (u32 i = 0; i < f.element_count; i++) {
        if (!(first.vertex_element_mask & (1u << i)))
            continue;
        D3D12_INPUT_ELEMENT_DESC& e = out->elements[element_count++];
        e.SemanticName = "E";
        e.SemanticIndex = i;
        e.Format = (DXGI_FORMAT)first.element_format[i];
        e.InputSlot = f.elements[i].slot;
        e.AlignedByteOffset = f.elements[i].offset;
        e.InputSlotClass = f.element_per_instance[i] ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                                                     : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
        e.InstanceDataStepRate = f.element_per_instance[i] ? f.element_step_rate[i] : 0;
    }
    // Field by field: assigning a braced temporary copies its padding (4 bytes after NumElements) from
    // wherever the compiler built it, which unoptimized builds do on the stack.
    d.InputLayout.pInputElementDescs = out->elements;
    d.InputLayout.NumElements = element_count;
    d.IBStripCutValue = f.strip_cut;
    d.PrimitiveTopologyType = f.topology_type ? f.topology_type : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = o.render_target_count;
    for (u32 i = 0; i < 8; i++)
        d.RTVFormats[i] = (DXGI_FORMAT)o.render_target_formats[i];
    d.DSVFormat = (DXGI_FORMAT)o.depth_format;
    d.SampleDesc.Count = samples;
    return true;
}

// A mesh pipeline's stream with its cached blob after it.
struct CachedMeshStream {
    MeshPipelineStream stream;
    StreamPart<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, D3D12_CACHED_PIPELINE_STATE> cached;
};

static HRESULT call_create_stream(ID3D12Device2* device2, const D3D12_PIPELINE_STATE_STREAM_DESC* stream,
                                  ID3D12PipelineState** out) {
    __try {
        return device2->CreatePipelineState(stream, IID_PPV_ARGS(out));
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        *out = nullptr;
        return PIPELINE_E_DRIVER_CRASH;
    }
}

static HRESULT call_create_graphics(ID3D12Device* device, const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc,
                                    ID3D12PipelineState** out) {
    __try {
        return device->CreateGraphicsPipelineState(desc, IID_PPV_ARGS(out));
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        *out = nullptr;
        return PIPELINE_E_DRIVER_CRASH;
    }
}

static HRESULT create_described(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                                ID3D12PipelineState** out) {
    const auto& desc = *(const GraphicsPipelineDesc*)context;
    ShaderCompileScope compiling(!cached.CachedBlobSizeInBytes);
    if (desc.mesh) {
        CachedMeshStream s = {};
        s.stream = desc.stream;
        s.cached.type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO;
        s.cached.value = cached;
        D3D12_PIPELINE_STATE_STREAM_DESC stream = {
            cached.CachedBlobSizeInBytes ? sizeof(s) : sizeof(s.stream), &s};
        // E_INVALIDARG rejects this blob/description pair, not every mesh pipeline on the device.
        return call_create_stream(g_device2, &stream, out);
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = desc.vertex;
    d.CachedPSO = cached;
    return call_create_graphics(g_device, &d, out);
}

// Only the owner of a verified, non-live description needs compiler memory.
// A refusal leaves demand free to try the same blob and its normal fallback.
static HRESULT create_prefetched(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                                 ID3D12PipelineState** out) {
    const auto& d = *(const GraphicsPipelineDesc*)context;
    u64 bytes = d.mesh ? d.stream.ms.value.BytecodeLength + d.stream.ps.value.BytecodeLength
                       : d.vertex.VS.BytecodeLength + d.vertex.PS.BytecodeLength + d.vertex.GS.BytecodeLength;
    u64 reserve = pipeline_compile_reserve(false, bytes);
    if (!pipeline_compile_try_background(reserve))
        return S_FALSE;
    HRESULT hr = create_described(context, cached, out);
    pipeline_compile_end(reserve);
    return hr;
}

static u64 digest_shader(const D3D12_SHADER_BYTECODE& code) {
    return code.BytecodeLength ? pipeline_digest_bytes(code.pShaderBytecode, code.BytecodeLength, 1) : 0;
}

template <typename T> static u64 digest_value(const T& value, u64 h) {
    return pipeline_digest_bytes(&value, sizeof(value), h);
}

// What a description says, part by part, without its pointers (gpu/pipeline_store.h).
void graphics_pipeline_digest(const GraphicsPipelineDesc& desc, PipelineDigest* out) {
    static const char* const k_names[PIPELINE_DIGEST_PARTS] = {
        "vertex or mesh shader", "pixel shader", "geometry shader", "input layout",
        "fixed state",           "outputs",      "root signature"};
    memset(out, 0, sizeof(*out));
    out->names = k_names;
    if (desc.mesh) {
        const MeshPipelineStream& s = desc.stream;
        out->parts[PIPELINE_DIGEST_SIGNATURE] = pipeline_digest_signature(s.signature.value);
        out->parts[0] = digest_shader(s.ms.value);
        out->parts[1] = digest_shader(s.ps.value);
        u64 h = digest_value(s.blend.value, 2);
        h = digest_value(s.sample_mask.value, h);
        h = digest_value(s.rasterizer.value, h);
        out->parts[4] = digest_value(s.depth_stencil.value, h);
        h = digest_value(s.targets.value, 3);
        h = digest_value(s.depth_format.value, h);
        h = digest_value(s.samples.value, h);
        out->parts[5] = digest_value(s.topology.value, h);
        return;
    }
    const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d = desc.vertex;
    out->parts[PIPELINE_DIGEST_SIGNATURE] = pipeline_digest_signature(d.pRootSignature);
    out->parts[0] = digest_shader(d.VS);
    out->parts[1] = digest_shader(d.PS);
    out->parts[2] = digest_shader(d.GS);
    u64 h = 4;
    for (u32 i = 0; i < d.InputLayout.NumElements; i++) {
        const D3D12_INPUT_ELEMENT_DESC& e = d.InputLayout.pInputElementDescs[i];
        u32 fields[6] = {e.SemanticIndex,     (u32)e.Format,         e.InputSlot,
                         e.AlignedByteOffset, (u32)e.InputSlotClass, e.InstanceDataStepRate};
        h = digest_value(fields, h);
        h = pipeline_digest_bytes(e.SemanticName, strlen(e.SemanticName) + 1, h);
    }
    out->parts[3] = h;
    h = digest_value(d.BlendState, 5);
    h = digest_value(d.SampleMask, h);
    h = digest_value(d.RasterizerState, h);
    h = digest_value(d.DepthStencilState, h);
    h = digest_value(d.IBStripCutValue, h);
    out->parts[4] = digest_value(d.PrimitiveTopologyType, h);
    h = digest_value(d.NumRenderTargets, 6);
    h = digest_value(d.RTVFormats, h);
    h = digest_value(d.DSVFormat, h);
    out->parts[5] = digest_value(d.SampleDesc, h);
}

static HRESULT graphics_pipeline_create_impl(const GraphicsPipelineDesc& desc, u64 key,
                                             ID3D12PipelineState** out, PipelineOrigin* origin,
                                             PipelineStoreWrite* write, const PipelineDigest* prepared) {
    *out = nullptr;
    *origin = PIPELINE_COMPILED;
    if (desc.mesh ? !g_device2 : !g_device)
        return E_NOINTERFACE;
    PipelineDigest digest;
    if (!prepared) {
        graphics_pipeline_digest(desc, &digest);
        prepared = &digest;
    }
    return pipeline_store_make(key, *prepared, create_described, (void*)&desc, out, origin, write);
}

HRESULT graphics_pipeline_create(const GraphicsPipelineDesc& desc, u64 key, ID3D12PipelineState** out,
                                 PipelineOrigin* origin, PipelineStoreWrite* write) {
    return graphics_pipeline_create_impl(desc, key, out, origin, write, nullptr);
}

HRESULT graphics_pipeline_create_for_warmup(const GraphicsPipelineDesc& desc, u64 key,
                                             ID3D12PipelineState** out, LARGE_INTEGER* driver_start) {
    PipelineDigest digest;
    graphics_pipeline_digest(desc, &digest);
    u64 stored[PIPELINE_DIGEST_PARTS];
    bool kept = pipeline_store_read_digest(key, stored) && !memcmp(stored, digest.parts, sizeof(stored));
    QueryPerformanceCounter(driver_start);
    if (kept) // populate the driver's shader cache, not just load the stored pipeline blob
        return graphics_pipeline_compile(desc, out);
    PipelineOrigin origin;
    // Same exact description and digest used above; no second pass over its shader bytecode.
    return graphics_pipeline_create_impl(desc, key, out, &origin, nullptr, &digest);
}

ReplayResult graphics_pipeline_prefetch(const GraphicsPipelineDesc& desc, u64 key, u32 driver_ms) {
    if (desc.mesh ? !g_device2 : !g_device)
        return ReplayResult::Unavailable;
    PipelineDigest digest;
    graphics_pipeline_digest(desc, &digest);
    return pipeline_store_prefetch(key, digest, create_prefetched, (void*)&desc, driver_ms);
}

HRESULT graphics_pipeline_compile(const GraphicsPipelineDesc& desc, ID3D12PipelineState** out) {
    *out = nullptr;
    if (desc.mesh ? !g_device2 : !g_device)
        return E_NOINTERFACE;
    return create_described((void*)&desc, {}, out);
}
