#pragma once

#include "gpu/gpu_ring.h"
#include "hle/d3d12/d3d12_objects.h"

// Textures whose contents come from title memory.
//
// Console textures live in title memory; desktop textures are separate GPU resources. A texture the
// GPU only reads (no render target, depth or unordered access use) gets its contents from title memory
// whenever that memory gets new contents: when the texture is created (titles create textures over
// data they loaded), when pages are mapped into it (physical page mappings, GPU page mapping copies),
// when the CPU writes it (glyph caches, video frames), and when a device finishes writing it
// (DirectStorage requests, see mem_expect_device_writes; memory being written waits for that). Loading
// a texture arms a write watch on its memory (see mem_watch_writes): the first write after that marks
// it again, so the next submission loads what the CPU wrote before it, as the console's GPU would read
// it. Loading is GPU work at the start of a submission: the GPU detiles the texture from title memory
// (see gpu_untile), or copies a linear one straight from it.
//
// On desktop such textures stay in the common layout: title barriers keep their synchronization but
// change no layouts, so uploads can run between any two submissions.
//
// Titles map memory into textures page by page as they stream them in, and views only reach the mips
// streamed in so far. Desktop textures of such memory are reserved resources: their tiles get VRAM
// (gpu/tile_pool.h) while the title memory their texels come from is mapped, and give it back when the
// title unmaps it, so they take what the console's take. Linear textures (written by the CPU, copied
// whole) are ordinary ones. Their tiles are mapped on the tile queue (gpu_tile_queue), which every title
// queue waits for, as uploads on one queue and uses on another must both see the mappings.

void texture_sync_init();

// Diagnostics: SLUDGE_TRACE_TEXTURES=<width>x<height> logs the life of textures of that size (creation,
// layout, views, marks, loads and what title memory held then); with SLUDGE_TRACE_TEXTURES_DUMP=<dir>
// each load also writes the memory it read there. Whether a texture of this description is traced.
bool texture_sync_traced(const D3D12_RESOURCE_DESC1& desc);
// Whether a traced texture overlaps [address, address + size); false at once when nothing is traced.
bool texture_sync_trace_overlaps(u64 address, u64 size);

// Whether a texture with this console description is kept in sync with its title memory.
bool texture_sync_tracks(const D3D12_RESOURCE_DESC1& desc);
// Whether such a texture's desktop texture should be reserved, its tiles following the title's mappings
// (where desktop D3D12 allows reserved textures of its kind; see ConsoleResource::reserved).
bool texture_sync_tiles(const D3D12_RESOURCE_DESC1& desc);

struct ReservedTexKey;

void texture_sync_add(ConsoleResource* r);
// Removes `r` from texture sync. When `recycle_key` is non-null (an eligible placed_view reserved texture
// in COMMON layout), returns true if texture_sync took ownership of `r->texture` to recycle it once all
// tiles are unmapped and GPU work completes; returns false if the caller must still retire `r->texture`.
bool texture_sync_remove(ConsoleResource* r, const ReservedTexKey* recycle_key = nullptr);

enum TextureMarkReason : u8 {
    TEX_MARK_OTHER = 0,
    TEX_MARK_ADD = 1,
    TEX_MARK_MAP = 2,
    TEX_MARK_DEV = 3,
    TEX_MARK_WATCH = 4,
    TEX_MARK_PLACED = 5,
    TEX_MARK_MIPS = 6,
    TEX_MARK_CPU = 7,
    TEX_MARK_REASON_COUNT = 8,
};

// Title memory [address, address + size) has new contents. Mapping changes call this themselves.
void texture_sync_mark(u64 address, u64 size, TextureMarkReason reason = TEX_MARK_OTHER);

// Marks a single tracked texture dirty without affecting overlapping neighbors. With
// `only_if_gpu_written`, skips re-marking an already-loaded texture when no GPU shader/window
// could have written its memory behind texture_sync's back (CPU/device/remap changes already mark it).
void texture_sync_mark_resource(ConsoleResource* r, TextureMarkReason reason,
                                bool only_if_gpu_written = false);

// A copy or resolve into `r` (a texture this keeps, texture_sync_tracks) was recorded. On console the copy
// writes the texture's memory; here it writes the desktop texture only, so from then on nothing refills the
// texture from title memory, which still holds what was there before the copy: marks of its memory (CPU
// writes nearby, mapping changes, device writes, views asking for more mips) are refused and counted, and its
// tiles stay as they are. A CPU write to its memory after that (its write watch ending) would reach the
// texture on console, but desktop can't merge it into what the GPU wrote: it is logged once, and the GPU's
// contents stay. A load waiting already still runs (before the copy, at the submission that carries it).
// A texture never filled from memory (nothing was mapped when it loaded) that isn't reserved is loaded once
// more, unmapped memory as zeros, so what the copy doesn't write holds zeros rather than what its place in
// the tile pool held before. Cheap once the texture is flagged (ConsoleResource::host_written).
void texture_sync_host_written(ConsoleResource* r);

// The title's texture at `address` that GPU copies wrote (texture_sync_host_written), as a view of placed
// memory described as `desc` and read in console format `view_format` shows it as it is (the same shape and
// a format it is viewed in without casts, see placed_target_match), with a reference for the caller; nullptr
// if none. A texture the title makes over its memory later holds that memory instead: the copied one isn't
// shown from then on. Cheap while no texture was copied into.
ConsoleResource* texture_sync_host_written_at(u64 address, const D3D12_RESOURCE_DESC1& desc,
                                              DXGI_FORMAT view_format);

// The title made a texture over [start, end), which holds that memory now: textures there that GPU copies
// wrote are no longer shown by views of placed memory (texture_sync_host_written_at). Cheap while no texture
// was copied into.
void texture_sync_supersede(u64 start, u64 end);

// Whether uploads are waiting; cheap.
bool texture_sync_pending();
// Whether any dirty texture is ready to upload (not blocked on active device writes).
bool texture_sync_has_dirty();
// Monotonic generation incremented whenever a CPU->GPU release edge (fence/counter signal, device
// write completion, mapping change, texture add or tile removal) may publish texture updates to
// already-submitted held-back queue work. Never 0 (0 means unsynced / force upload).
u64 texture_sync_release_gen();
void texture_sync_note_release();

// What recorded uploads use: the textures they write, the title memory windows they read and the
// scratch ring, each with a reference to retire (gpu_retire) once the list is submitted. Textures and
// windows can be retired by other threads (a texture's last view rewritten, a mapping change) before
// the list is submitted; the references here keep them until the GPU is done.
#define TEXTURE_UPLOAD_SOURCES 1024
struct TextureUploadSources {
    ID3D12Resource* resources[TEXTURE_UPLOAD_SOURCES];
    u32 count; // 0 before texture_sync_record
};

// Records the waiting uploads into `list` (a direct or compute list of the queue counted in `slot`),
// detiled on the GPU into the queue's `scratch` ring; textures whose memory isn't one block for the GPU
// are copied into its `staging` ring (an upload ring) first. Both rings get gpu_ring_submitted once the
// list is submitted. Returns whether anything was recorded.
//
// `*number` is the queue submission the list will be: one reserved already (gpu_queue_reserve), or 0, in
// which case one is reserved here if the list or `sources` hold anything, before other threads can let go
// of the textures, so the retire points they take cover the uploads. The caller executes that number
// (gpu_queue_execute_reserved) with the list, or with nothing if nothing was recorded, and then retires
// `sources`.
//
// Tile mappings of reserved textures change on the tile queue (gpu_tile_queue) and are counted there
// before this returns: the list's submission, and any other title submission counted after, waits for
// them (gpu_queue_follow_tiles). Tiles unmapped there go back to the pool once that work finished.
bool texture_sync_record(u32 slot, u64* number, ID3D12GraphicsCommandList8* list,
                         TextureUploadSources* sources, GpuRing* scratch, GpuRing* staging);

// As texture_sync_record, for uploads on a queue of their own that waits for nothing (the tile queue,
// gpu_tile_queue, which title queues follow): records the uploads into `list`, closes it and executes it on
// `queue` (slot `slot`) before other threads go on, so that textures let go of meanwhile are retired after
// it. `*number` is the submission (0 if nothing was submitted); the caller gives the rings
// gpu_ring_submitted and retires `sources`. Returns whether anything was recorded.
bool texture_sync_submit(ID3D12CommandQueue* queue, u32 slot, u64* number, ID3D12GraphicsCommandList8* list,
                         TextureUploadSources* sources, GpuRing* scratch, GpuRing* staging,
                         bool* all_drained = nullptr);
