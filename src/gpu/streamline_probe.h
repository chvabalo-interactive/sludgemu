#pragma once

#include "common/types.h"

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

// What a title's upscale call gives, in Streamline's terms (see gpu/dlss_params.h for the scale). Every value
// comes from the call or from the context's create flags; matrices are left to Streamline unset.
// TODO(capture-verify): jitter sign and Y orientation, motion-vector units/scale and direction, and
// depth_inverted below are taken from the title's FidelityFX call unchanged; verify their semantics
// against a frame capture before trusting DLSS output. Nothing here adjusts them on purpose.
struct DlssUpscale {
    ID3D12GraphicsCommandList* list;
    ID3D12Resource* color;
    ID3D12Resource* depth;
    ID3D12Resource* motion;
    ID3D12Resource* exposure; // nullptr: none given
    ID3D12Resource* output;
    u32 viewport; // 0..DLSS_MAX_VIEWPORTS-1, one per upscale context
    u32 render_width, render_height, output_width, output_height;
    f32 jitter_x, jitter_y;
    f32 mvec_scale_x, mvec_scale_y;
    f32 pre_exposure;
    f32 camera_near, camera_far, camera_fov; // 0: not given
    bool reset, depth_inverted, hdr, auto_exposure, mvec_jittered;
};
#define DLSS_MAX_VIEWPORTS 4 // the 2.14.16 DLSS plugin's limit
// Whether upscales can go to DLSS: a session with the device proxy, DLSS support re-queried after
// slSetD3DDevice, and no earlier evaluation failure.
bool streamline_dlss_ready();
// The post-device slIsFeatureSupported result for the session device (false without a session).
bool streamline_dlss_supported();
// Records a DLSS evaluation into `u.list`, whose textures the caller handed over in COMMON. False: nothing
// was recorded (the caller upscales another way); a failed evaluation also turns DLSS off for the session.
bool streamline_dlss_upscale(const DlssUpscale& u);
// The context of `viewport` is gone: frees what DLSS holds for it. The GPU must be idle.
void streamline_dlss_release(u32 viewport);
// Borrowed proxy device. The caller must prevent shutdown until it finishes using the pointer.
ID3D12Device* streamline_proxy_device();

// Diagnostic capability query only; does not enable a DLSS rendering backend.
void streamline_probe(ID3D12Device* device);
// Manual-hooking interface upgrade. The caller owns the incoming reference and its replacement.
bool streamline_active();
bool streamline_initialized();
bool streamline_upgrade_interface(void** interface_ptr);
bool streamline_get_native_interface(void* proxy, void** native);
// Stop session users and drain all GPU work, release their Streamline proxy references, and
// keep the native D3D objects alive before calling. False leaves the interposer loaded and
// forbids unhooked rendering or device recreation. A failed shutdown cannot be retried.
bool streamline_shutdown();
// Exit teardown for the loader/window exit paths: quiesce; only when the queues are idle, release the
// presenter and shut the session down. Producers are not stopped on these paths, so a non-idle result
// leaves the session for process exit rather than tearing it down under running title threads.
void streamline_shutdown_for_exit(const char* why);
