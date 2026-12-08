#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

// Frame dumps: what every pass of a frame wrote, for finding where a picture goes wrong.
//
// With a dump directory given (--frame-dump), F9 in the title's window dumps the next frame. Each time a
// title barrier ends a pass on a texture (leaves a render target, depth write or unordered access layout
// for another), a snapshot of the texture's mip 0, slice 0 (every depth slice of a 3D texture, laid out
// in a grid) is recorded right after it in the same list: a thumbnail (point samples, four floats a texel, at most FRAME_DUMP_THUMB_SIZE on a side) and statistics
// of every texel (per channel the smallest and largest finite value, how many are NaN or infinite). The
// shader programs of the pipeline last set on the list, the title's innermost debug event name and the
// resources the list's draws and dispatches read since its previous snapshot go with it. Snapshots are recorded while the title records the lists of one frame (from one present to the next
// but one); once the GPU has run them, a thread writes a directory with an index (index.txt, index.html),
// a picture per snapshot (scaled to the finite range of its values; NaN magenta, infinity yellow) and the
// raw thumbnails (thumbs.bin, offsets in the index).
//
// The dump is a developer tool: it costs nothing until F9 is pressed (a key poll per present), and its
// buffers, made on first use, stay for the process's life, since lists recorded with snapshots may run
// again later.

#define FRAME_DUMP_THUMB_SIZE 192
// Resources a snapshot names as read by the passes before it (see FrameDumpSource::reads).
#define FRAME_DUMP_MAX_READS 32

// Whether dumps are enabled (a directory was given); fixed after frame_dump_set_directory.
bool frame_dump_enabled();
void frame_dump_set_directory(const wchar_t* directory);
// Also dumps the frame presented `seconds` after the title's first present (once; F9 still works).
void frame_dump_schedule(u32 seconds);

// Per title present (queue PresentX, on the presenting thread): starts and ends dumps.
void frame_dump_present();

// Whether lists being recorded now get snapshots. Cheap.
bool frame_dump_armed();

// What a snapshot names besides the texture.
struct FrameDumpSource {
    u64 address;                 // the texture's title GPU address
    u32 console_format;          // the title's format for it
    DXGI_FORMAT desktop_format;  // the desktop texture's format when it is typeless or a stand-in: the format
                                 // shaders read it through (format_desktop_shader_read of the title's)
    u32 title_before;            // the title's barrier: layouts as it named them (desktop values)
    u32 title_after;
    u64 programs[2];             // of the pipeline last set on the list (0: none)
    D3D12_COMMAND_LIST_TYPE list_type;
    const char* label;           // the title's innermost debug event (may be empty)
    // The textures the draws and dispatches recorded on the list since its last snapshot read through
    // descriptor tables: title GPU addresses with a kind letter each ('t' sampled, 'u' unordered access).
    // `reads_more`: more than these (or a table too large to look through).
    const u64* reads;
    const char* read_kinds;
    u32 read_count;
    bool reads_more;
};

// Records a snapshot of mip 0, slice 0 (a 3D texture's every depth slice) of desktop texture `texture`, which a title barrier just left in
// desktop layout `layout`, into `list` (a direct or compute list). The texture is taken to a shader
// resource layout and back, and the list's descriptor heaps, root signature and pipeline change: the
// caller sets the list's own again when this returns true. False when nothing was recorded (the dump
// is full, or the texture can't be read: it is still listed, with the reason).
bool frame_dump_snapshot(ID3D12GraphicsCommandList7* list, ID3D12Resource* texture, D3D12_BARRIER_LAYOUT layout,
                         const FrameDumpSource& source);

// The innermost debug event name of a PIX event payload (`metadata`, `data`, `size`), as printable ASCII,
// into `out` (`capacity` bytes, terminated): best effort, empty if none is found.
void frame_dump_event_name(u32 metadata, const void* data, u32 size, char* out, u32 capacity);
