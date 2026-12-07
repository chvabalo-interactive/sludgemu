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
// read buffers through read-write handles without testing what a slot holds. The one exception is a typed
// view of a format the device can't load through unordered access views: it stays a shader resource view,
// and translated programs test the kind of the slots they make formatted loads from (see ShadowViewKind).
// The kind of view the title made still says whether GPU work may write the memory, which decides how the
// page tables keep it (GpuAccess): views made to read leave its pages read-only to the GPU.
struct BufferViewPlan {
    ShadowViewKind kind; // SHADOW_VIEW_UAV, or SHADOW_VIEW_SRV for the exception
    bool gpu_writes;     // the title made an unordered access view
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

// The shadow record (SHADER_SHADOW_RECORD_BYTES) of a console resource slot: its 32 bytes as the console
// GPU would read them, then the kind of the desktop view the slot gets. `slot` is the console slot itself;
// `view` the console descriptor (8 dwords) of the view record a marker in the slot names (see
// DESCRIPTOR_MARKER_RECORD), nullptr where the record is gone, unused for other slots. The layout is in
// descriptor_shadow.cpp.
void shadow_record(const u8* slot, const u32* view, u32 record[SHADER_SHADOW_RECORD_BYTES / 4]);
