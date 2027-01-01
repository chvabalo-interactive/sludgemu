#pragma once

#include <dxgi.h>
#include <windows.h>

#include "common/types.h"

// Native in-game overlay (Dear ImGui via the official D3D12 backend, ImPlot for the frametime
// graph), drawn by the presenter on top of the title's planes, inside the presenter's own
// command list, queue slot and fence.
//
// Two independent surfaces, one context:
// - the compact performance HUD (window_overlay_key_name, default Insert), and
// - the settings panel (window_settings_key_name, default Home).
// Each key toggles only its own surface: closing the HUD leaves the panel open and vice versa.
// While only the HUD is shown, no input is polled and no window messages are taken from the
// title; while only the panel is open, no telemetry is polled or recorded (a hidden HUD never
// counts presents nobody is looking at).
//
// Preferences are the shared gpu/user_settings.h record, read on first activation and written
// back by the panel (debounced until the control settles), so HUD layout, fullscreen and the
// launch-time options persist across titles and launches. Command-line flags still win for the
// session and are never persisted.
//
// Laziness: until a surface or notification first needs drawing, no ImGui context, font,
// heap, queue or device object exists. Costly telemetry is polled on the
// present thread at most every OVERLAY_POLL_INTERVAL_US (see gpu/overlay_telemetry.h), only
// while the HUD is visible.

struct ID3D12CommandQueue;
struct ID3D12GraphicsCommandList;

// Samples shader activity on the presenter and reports whether any surface needs drawing.
bool overlay_active();
// The presenter reports only successful native presents, under its lock.
void overlay_presented(u64 now_us);

// Consumes pending hotkey presses (platform/window.cpp) and the SLUDGE_OVERLAY=1 activation.
// Called once per presenter_present under the presenter lock. While nothing is visible this is
// the toggle-counter reads only: no timestamp or delta processing happens until the HUD is
// shown, and showing it clears any frametime history gathered before (see overlay.cpp).
void overlay_poll_toggles();

// Whether the settings panel is open and taking the mouse. The window procedure consults this
// (volatile reads, no lock) to route mouse messages into overlay_window_message instead of the
// title; when false every message goes to the title.
bool overlay_panel_open();

// Bounded mouse-event handoff, called from the window procedure on the window's own thread.
// This thread never touches ImGui (the present thread owns the context and drains the ring):
// translation needs no Win32 calls and takes no lock that frame building shares. Returns true
// when the message was an input message the panel consumed.
bool overlay_window_message(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp);

// Build once before drawing title planes so the presenter can soften just the pixels behind
// the panel. Bounds are in output pixels; radius zero leaves the image untouched.
struct OverlayBackdrop {
    f32 radius, left, top, right, bottom;
};
bool overlay_prepare(ID3D12CommandQueue* queue, DXGI_FORMAT rtv_format, bool hdr, u32 width, u32 height,
                     u64 now_us, OverlayBackdrop& backdrop);
// Record the prepared draw data after the title planes, on the same list and queue.
void overlay_draw(ID3D12GraphicsCommandList* list);
