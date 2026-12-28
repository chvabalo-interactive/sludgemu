// Console resource descriptor slots as we write them, and the descriptor shadow records made from them
// (the shadow is described in shader/translate.h). Plain data, no device: unit tested.

#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"
#include "shader/translate.h"

// Constant buffer views in the console's own descriptor format: the buffer address with a 16-byte
// stride in the top bits of the first quadword, the size in 16-byte records with a fixed format word
// on top of the second. Titles write these themselves (the console runtime inlines their creation),
// and we write them too, so copies of descriptor memory carry the view itself.
#define NATIVE_CBV_STRIDE_BITS  0x0010ull     // top 16 bits of the first quadword
#define NATIVE_CBV_FORMAT_BITS  0x0002403Cull // top 32 bits of the second quadword
#define NATIVE_CBV_ADDRESS_MASK 0x0000FFFFFFFFFFFFull

// Raw and structured buffer views encoded directly in the 16-byte console descriptor slot (like native CBVs):
// q0 holds base (48-bit, 4-byte aligned) | (stride & 0x3FFF) << 48 (bits 62..63 are 0);
// q1 holds records | (tag << 32), where tag has prefix 0xC0000000 (impossible in RDNA2 buffer descriptors
// and distinct from NATIVE_CBV_FORMAT_BITS), a 2-bit non-zero kind in bits 28..29, and a 28-bit integrity
// hash of (q0, records, kind) in bits 0..27 so partial overwrites of dwords 0..2 (e.g. title free-list
// nodes), torn reads, and kind-bit flips are rejected cleanly (kind is bound into the check value: flipping
// the kind bits alone changes the expected check value, so an SRV cannot be turned into a UAV).
#define NATIVE_BUF_KIND_SRV     1u // raw/structured buffer SRV (GPU_READ)
#define NATIVE_BUF_KIND_SRV_WIN 2u // raw/structured buffer SRV with reads_window (GPU_READ)
#define NATIVE_BUF_KIND_UAV     3u // raw/structured buffer UAV (GPU_WRITE)
#define NATIVE_BUF_TAG_PREFIX   0xC0000000u
#define NATIVE_BUF_KIND_SHIFT   28u
#define NATIVE_BUF_KIND_MASK    0x3u
#define NATIVE_BUF_CHECK_MASK   0x0FFFFFFFu

inline u32 native_buffer_make_tag(u64 q0, u32 records, u32 kind) {
    // The kind is bound into the final check value by XORing a per-kind salt that is distinct
    // for every kind: with q0 and records fixed, two kinds can never produce the same check
    // (the base hash is identical, the salts differ), so a kind-bit flip alone always fails
    // validation instead of silently retagging an SRV slot as a UAV (or SRV_WIN).
    static const u32 k_kind_salts[4] = {0u, 0x07F3A5C9u, 0x0B94D2E7u, 0x03E6B8D1u};
    u64 h = (q0 ^ ((u64)records * 0x9E3779B97F4A7C15ull)) * 0xBF58476D1CE4E5B9ull;
    u32 check = (u32)(h ^ (h >> 32));
    check = (check & NATIVE_BUF_CHECK_MASK) ^ k_kind_salts[kind & NATIVE_BUF_KIND_MASK];
    return NATIVE_BUF_TAG_PREFIX | ((kind & NATIVE_BUF_KIND_MASK) << NATIVE_BUF_KIND_SHIFT) | check;
}

inline u32 native_buffer_kind(u64 q0, u64 q1) {
    u32 hi1 = (u32)(q1 >> 32);
    if ((hi1 & NATIVE_BUF_TAG_PREFIX) != NATIVE_BUF_TAG_PREFIX)
        return 0;
    u32 kind = (hi1 >> NATIVE_BUF_KIND_SHIFT) & NATIVE_BUF_KIND_MASK;
    if (kind == 0 || (q0 & 3u) != 0 || (q0 >> 62) != 0)
        return 0;
    return native_buffer_make_tag(q0, (u32)q1, kind) == hi1 ? kind : 0;
}

// Console descriptor slots written by us start with this marker, then the slot's descriptor type
// (the desktop heap type, with the view's ShadowViewKind in bits 8-15 and DESCRIPTOR_MARKER_IMAGE for
// image descriptors) and a quadword naming the view: the slot's own desktop CPU-only descriptor, or with
// DESCRIPTOR_MARKER_RECORD the id of a view record.
#define DESCRIPTOR_MARKER_MAGIC 0x47444C53u // "SLDG"
// The marker is all of a slot we rely on: a console buffer descriptor (and the constant buffer views titles
// write) is the first half of a resource slot, and titles keep their own data in the second half.
#define DESCRIPTOR_MARKER_BYTES 16
// An image descriptor: its dwords 4-7 come with the view record's.
#define DESCRIPTOR_MARKER_IMAGE 0x10000u // in the type word
// Copies of a slot must keep its view whatever the title makes in the slot later. Views are made into a view
// record that never changes while it lives (see hle/d3d12/view_records.h), which the marker names: copies
// take its view. The type word keeps the view's dimension, for the null view a copy gets when its record is
// gone.
#define DESCRIPTOR_MARKER_RECORD          0x20000u
#define DESCRIPTOR_MARKER_DIMENSION_SHIFT 24
// A buffer view the title made to read (a shader resource or constant buffer view), whatever kind of
// desktop view it is (see BufferViewPlan): GPU work doesn't write its memory through it. Its shadow record
// says so (SHADER_SHADOW_READ_ONLY), so translated programs storing through it anyway get reported.
#define DESCRIPTOR_MARKER_READ_ONLY 0x40000u
// A buffer view whose desktop view is a raw view (raw, structured and constant buffer views; not typed
// ones): it starts at the base rounded down to 16 bytes, so the shadow record gives it the base's low bits
// as its bias (see SHADER_SHADOW_BIAS_SHIFT). Copies of the slot carry it with the view.
#define DESCRIPTOR_MARKER_RAW_VIEW 0x80000u
// An image or typed buffer view: the type of the values its desktop view's format holds (ShadowElement, from
// this bit on), which its shadow record gives translated programs (see SHADER_SHADOW_ELEMENT_SHIFT).
#define DESCRIPTOR_MARKER_ELEMENT_SHIFT 20
// A live typed buffer UAV with exactly R32_UINT or R32_SINT as its desktop format.
#define DESCRIPTOR_MARKER_BUFFER_R32 0x400000u

// Desktop views of title buffer views. A console buffer descriptor is the same whatever kind of view the
// title made (shader resource, constant buffer or unordered access): programs may read through any of them.
// So every buffer view is an unordered access view of the same memory on desktop, and translated programs
// read buffers through read-write handles (their scalar loads through a read-only view of the same memory
// beside it, see SHADER_READ_VIEW_OFFSET) without testing what a slot holds: a test would put every
// formatted load under a branch, which costs the driver's compiler far more than the load. A typed view
// the title made to read, of a format the device can't load through unordered access views (`unreadable`),
// is a null view, logged: devices that run translated programs load the common formats that way. The kind
// of view the title made still says whether GPU work may write the memory, which decides how the page
// tables keep it (GpuAccess): views made to read leave its pages read-only to the GPU.
struct BufferViewPlan {
    ShadowViewKind kind; // always SHADOW_VIEW_UAV
    bool gpu_writes;     // the title made an unordered access view
    bool unreadable;     // a typed view made to read, in a format the device can't load through a UAV
};

// `made`: the kind of view the title made (SHADOW_VIEW_SRV for constant buffer views too); `typed`: a typed
// view (raw, structured and constant buffer views aren't); `typed_uav_load`: the device loads the typed
// view's format through unordered access views.
BufferViewPlan buffer_view_plan(ShadowViewKind made, bool typed, bool typed_uav_load);
// The plan in a buffer view slot's marker type word (the kind in bits 8-15, DESCRIPTOR_MARKER_READ_ONLY),
// and back.
u32 buffer_marker_plan_bits(const BufferViewPlan& plan);
BufferViewPlan buffer_marker_plan(u32 type_word);

// A console buffer descriptor's dwords 0-3 in the hardware layout: the base address (48 bits) with the
// stride in the high half of dword 1, the record count, then the format word. Untyped buffers carry
// the word console constant buffers do.
void shadow_buffer_descriptor(u64 base, u32 stride, u32 records, u32 out[4]);

// The dwords of a desktop raw view of `bytes` bytes at byte `offset` of a buffer: desktop raw views start
// 16-byte aligned, so the view starts at the offset rounded down to 16 and covers the offset's low bits
// first (the bias translated programs add, see SHADER_RAW_VIEW_BIAS_MASK); it ends where the bytes do,
// rounded up to a dword. A view can't hold more dwords than a buffer view may have (an invalid view
// description removes the device): a longer one is cut there, its bytes past the cut read as zeros.
enum RawViewFit : u8 {
    RAW_VIEW_FITS,
    RAW_VIEW_CUT,       // the range is longer than a view can be
    RAW_VIEW_UNALIGNED, // the offset isn't a whole dword: no view (the range is left alone)
};
RawViewFit raw_view_range(u64 offset, u64 bytes, u64* first_dword, u32* dword_count);

enum : u32 {
    IMAGE_TYPE_1D = 8,
    IMAGE_TYPE_2D = 9,
    IMAGE_TYPE_3D = 10,
    IMAGE_TYPE_CUBE = 11,
    IMAGE_TYPE_1D_ARRAY = 12,
    IMAGE_TYPE_2D_ARRAY = 13,
    IMAGE_TYPE_2D_MSAA = 14,
    IMAGE_TYPE_2D_MSAA_ARRAY = 15,
};

// A console image descriptor (8 dwords, the hardware layout) of a view of a texture, as the console
// runtime makes it from the texture's console description, its address and the view's description (in
// console format numbering): format, size, mip and slice range, type, component selects, swizzle mode.
// `image_format`: a hardware image format the title named itself (0: the view's format). Left zero: the
// compression metadata fields (which take the texture's metadata plane) and the bank rotation of
// swizzled layouts.
void shadow_texture_srv(const D3D12_RESOURCE_DESC1& texture, u64 address,
                        const D3D12_SHADER_RESOURCE_VIEW_DESC& view, u32 image_format, u32 out[8]);
void shadow_texture_uav(const D3D12_RESOURCE_DESC1& texture, u64 address,
                        const D3D12_UNORDERED_ACCESS_VIEW_DESC& view, u32 out[8]);

// The type of the values a shader reads and writes through a desktop view in `format` (a desktop format):
// unsigned for UINT formats (stencil planes too), signed for SINT ones, float for every other.
ShadowElement desktop_view_element(DXGI_FORMAT format);
// Format bits for the marker of a live typed buffer view (not an image, raw view or null view).
u32 typed_buffer_marker_format(ShadowViewKind kind, DXGI_FORMAT format);

// The shadow record (SHADER_SHADOW_RECORD_BYTES) of a console resource slot: its desktop kind followed
// by its 32 bytes as the console GPU would read them. `slot` is the console slot itself;
// `view` the console descriptor (8 dwords) of the view record a marker in the slot names (see
// DESCRIPTOR_MARKER_RECORD), nullptr where the record is gone, unused for other slots. The layout is in
// descriptor_shadow.cpp.
void shadow_record(const u8* slot, const u32* view, u32 record[SHADER_SHADOW_RECORD_BYTES / 4]);

// Pre-decoded inline builders matching shadow_record() bit-for-bit when the caller already classified the
// console descriptor slot (avoiding cross-TU calls and redundant native_buffer_kind() tag hashing).
inline void shadow_record_cbv(const u8* slot, u32 record[SHADER_SHADOW_RECORD_BYTES / 4]) {
    u32* data = record + SHADER_SHADOW_DATA_OFFSET / 4;
    memcpy(data, slot, SHADER_SHADOW_DESCRIPTOR_BYTES);
    u32 bias = data[0] & SHADER_RAW_VIEW_BIAS_MASK;
    record[SHADER_SHADOW_KIND_OFFSET / 4] = SHADOW_VIEW_UAV | (bias << SHADER_SHADOW_BIAS_SHIFT) |
                                            SHADER_SHADOW_READ_ONLY |
                                            ((u32)SHADOW_ELEMENT_FLOAT << SHADER_SHADOW_ELEMENT_SHIFT);
}

inline void shadow_record_native_buf(const u8* slot, u32 buf_kind, bool zero_records,
                                     u32 record[SHADER_SHADOW_RECORD_BYTES / 4]) {
    u32* data = record + SHADER_SHADOW_DATA_OFFSET / 4;
    memcpy(data, slot, SHADER_SHADOW_DESCRIPTOR_BYTES);
    if (zero_records)
        data[2] = 0;
    data[3] = (u32)NATIVE_CBV_FORMAT_BITS;
    u32 bias = data[0] & SHADER_RAW_VIEW_BIAS_MASK;
    u32 read_only = buf_kind != NATIVE_BUF_KIND_UAV ? SHADER_SHADOW_READ_ONLY : 0u;
    record[SHADER_SHADOW_KIND_OFFSET / 4] = SHADOW_VIEW_UAV | (bias << SHADER_SHADOW_BIAS_SHIFT) | read_only |
                                            ((u32)SHADOW_ELEMENT_FLOAT << SHADER_SHADOW_ELEMENT_SHIFT);
}

inline void shadow_record_view(const u8* slot, u32 type_word, const u32* view,
                               u32 record[SHADER_SHADOW_RECORD_BYTES / 4]) {
    u32* data = record + SHADER_SHADOW_DATA_OFFSET / 4;
    memcpy(data, slot, SHADER_SHADOW_DESCRIPTOR_BYTES);
    u32 hidden = (type_word & DESCRIPTOR_MARKER_IMAGE ? 8u : 4u) * sizeof(u32);
    if (view)
        memcpy(data, view, hidden);
    else
        memset(data, 0, hidden);
    u32 kind = (type_word >> 8) & 0xFFu;
    u32 bias = 0;
    u32 read_only = 0;
    u32 element = SHADOW_ELEMENT_FLOAT;
    u32 buffer_r32 = 0;
    if (view) {
        if (type_word & DESCRIPTOR_MARKER_RAW_VIEW)
            bias = data[0] & SHADER_RAW_VIEW_BIAS_MASK;
        if (!(type_word & DESCRIPTOR_MARKER_IMAGE) && (type_word & DESCRIPTOR_MARKER_READ_ONLY))
            read_only = SHADER_SHADOW_READ_ONLY;
        element = (type_word >> DESCRIPTOR_MARKER_ELEMENT_SHIFT) & SHADER_SHADOW_ELEMENT_MASK;
        if (kind == SHADOW_VIEW_UAV &&
            !(type_word & (DESCRIPTOR_MARKER_IMAGE | DESCRIPTOR_MARKER_RAW_VIEW)) &&
            (type_word & DESCRIPTOR_MARKER_BUFFER_R32))
            buffer_r32 = SHADER_SHADOW_BUFFER_R32;
    }
    record[SHADER_SHADOW_KIND_OFFSET / 4] = kind | (bias << SHADER_SHADOW_BIAS_SHIFT) | read_only |
                                            (element << SHADER_SHADOW_ELEMENT_SHIFT) | buffer_r32;
}

inline void shadow_record_data(const u8* slot, u32 record[SHADER_SHADOW_RECORD_BYTES / 4]) {
    u32* data = record + SHADER_SHADOW_DATA_OFFSET / 4;
    memcpy(data, slot, SHADER_SHADOW_DESCRIPTOR_BYTES);
    record[SHADER_SHADOW_KIND_OFFSET / 4] =
        SHADOW_VIEW_UAV | ((u32)SHADOW_ELEMENT_FLOAT << SHADER_SHADOW_ELEMENT_SHIFT);
}
