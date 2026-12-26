#pragma once

#include "common/types.h"
#include "gpu/user_settings.h"

// NVIDIA Streamline (optional, disabled with --upscaler=fsr): DLSS Super Resolution for title upscales.
// The runtime (sl.interposer.dll and its plugins) is not part of the build: it is loaded from next to
// the native host when present and NVIDIA-signed. Streamline runs with manual hooking: the queues and the
// swap chain are made through its proxies (gpu/presenter.cpp, hle/d3d12/command_queue.cpp), everything
// else talks to the native objects.

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

#define DLSS_MAX_VIEWPORTS 4 // upscale contexts at once (one Streamline viewport each)

// What a title's upscale call gives, in Streamline's terms (gpu/dlss_params.h converts the scale).
// TODO(capture-verify): jitter sign and Y orientation, motion-vector scale and depth_inverted are the
// title's FidelityFX values passed through unchanged; verify against a frame capture.
struct DlssUpscale {
    ID3D12GraphicsCommandList* list;
    ID3D12Resource* color;
    ID3D12Resource* depth;
    ID3D12Resource* motion;
    ID3D12Resource* exposure; // nullptr: none given
    ID3D12Resource* output;
    u32 viewport; // < DLSS_MAX_VIEWPORTS, one per upscale context
    u32 render_width, render_height, output_width, output_height;
    f32 jitter_x, jitter_y;
    f32 mvec_scale_x, mvec_scale_y;
    f32 pre_exposure;
    f32 camera_near, camera_far, camera_fov; // 0: not given
    bool reset, depth_inverted, hdr, auto_exposure, mvec_jittered;
};

// Starts a Streamline session on `device` before the title runs (before any queue or swap chain of the
// title exists). False: no session (no NVIDIA adapter, no signed runtime, or Streamline refused); the
// reason is logged and everything stays native.
bool streamline_start(ID3D12Device* device);
// Whether a session is up. Set once by streamline_start, before the title's threads exist.
bool streamline_active();
// The session's proxy device (queues are made from it), or nullptr without a session.
ID3D12Device* streamline_proxy_device();
// Replaces `*object` (a DXGI factory) by its Streamline proxy; the proxy holds its own native reference.
bool streamline_upgrade_interface(void** object);
// The native object behind proxy `proxy`, with a reference the caller releases.
bool streamline_native_interface(void* proxy, void** native);

// Whether upscales can go to DLSS: a session whose device supports it and no evaluation failed yet.
bool streamline_dlss_ready();
// Empty while usable. The caller handles WARP, which skips Streamline entirely.
const char* streamline_dlss_unavailable_reason();
// Selection for subsequent dispatches. Switching leaves both providers' GPU resources alive.
bool streamline_dlss_enabled();
void streamline_set_dlss_enabled(bool enabled);
// The mode to ask DLSS for. An explicit mode is used whenever DLSS takes the title's render size; when
// it doesn't (the title fixes that size), the automatic Quality-first choice applies. Automatic asks
// for that choice directly. Live: the next evaluation re-picks, and a different applied mode resets
// the plugin's temporal history.
void streamline_set_dlss_mode(UpscaleMode mode);
// The mode the most recent successful evaluation applied, for honest UI feedback: Automatic when there
// was none, or when DLSS applied a mode no preference names (Ultra Quality, DLAA).
UpscaleMode streamline_last_dlss_mode();
// Records a DLSS evaluation into `u.list`, whose textures the caller handed over in COMMON. False: nothing
// was recorded (the caller upscales another way); a failed evaluation turns DLSS off for the session.
bool streamline_dlss_upscale(const DlssUpscale& u);
// The upscale context of `viewport` is gone: frees what DLSS holds for it. The GPU must be idle.
void streamline_dlss_release(u32 viewport);
