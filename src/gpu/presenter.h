#pragma once

#include <d3d12.h>

#include "common/types.h"

// Shows console presents in the title's window.
//
// A console present hands over up to two planes: the scene and, on top of it, a HUD with
// premultiplied alpha, each placed in a normalized rectangle of the 16:9 display. The presenter
// draws them, scaled, into a flip-model swap chain on the window, letterboxed to keep the aspect
// ratio whatever the window's size.

struct PresentPlane {
    ID3D12Resource* texture; // desktop texture, in a layout shaders can read (common)
    D3D12_RECT source;       // texels to show; empty for the whole texture
    f32 dest[4];             // left, top, right, bottom, normalized to the display
    bool hdr;                // HDR10 (BT.2020 primaries, ST 2084) instead of SDR
    bool independent;        // whole GPU target: neither tile mappings nor streaming uploads
};

#define PRESENT_MAX_PLANES 2

// Where SDR white goes in HDR output (BT.2408's reference white).
#define PRESENT_SDR_WHITE_NITS 203.0f

// Startup or presenter thread only (settings menu). Zero follows the client area;
// otherwise fit the current aspect into a 16:9 box of the requested height.
void presenter_set_output_height(u32 height);
void presenter_set_vsync(bool enabled);
bool presenter_tearing_supported();
// The title draws every frame into the same buffer: its queue waits after a present until that is drawn.
void presenter_set_single_buffer();

// Whether the display the window is on shows HDR now, and then its luminance range in nits.
struct DisplayLuminance {
    f32 min, max, max_full_frame;
};
bool presenter_display_hdr(DisplayLuminance* out);

// Whether the display refreshes as frames arrive (variable refresh rate), as seen over the last presents.
bool presenter_display_vrr();

// Queues a frame of `count` planes (bottom first), complete once the earlier work of `queue` is, for
// presenter_flip to show; without vsync it shows at once. It is drawn on the presenter's own queue, one frame
// ahead of the display, so that showing it waits for nothing. The planes' textures are kept until then, and
// their contents are the title's to keep: like on console, titles leave a presented buffer alone until its
// frame has flipped. `number`: the submission number of queue slot `slot` (gpu/gpu.h) reserved for the
// present (one held back, gpu_queue_reserve), which every path signals, or 0. Returns the value
// presenter_completed() reaches once the frame is drawn, 0 if frames can't be shown.
u64 presenter_present(ID3D12CommandQueue* queue, u32 slot, u64 number, const PresentPlane* planes, u32 count);

// Puts the frame whose presenter_present returned `value` on the display, and any before it still queued.
void presenter_flip(u64 value);

// How far the GPU has got through drawing frames (see presenter_present); UINT64_MAX before the first.
u64 presenter_completed();
// Sets `event` once presenter_completed() reaches `value`, a value presenter_present returned.
void presenter_signal_completed(u64 value, HANDLE event);
// The swap chain's frame count. The overlay's backend ring is sized from this (its slot reuse
// safety rests on the presenter's per-frame fence gate, see gpu/overlay.cpp).
u32 presenter_frame_count();

// The presenter's root signature (part of its vertex shader), whose static samplers are registered with the
// layer's own (gpu/static_samplers.h) before any root signature is created.
const void* presenter_root_signature(usize* size);
