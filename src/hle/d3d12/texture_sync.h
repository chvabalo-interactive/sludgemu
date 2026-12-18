#pragma once

#include "gpu/gpu_ring.h"
#include "gpu/tile_pool.h"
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

void texture_sync_add(ConsoleResource* r);

// What happened to a removed texture's tiles (see texture_sync_remove):
enum TextureTilesRetire : u8 {
    TEX_TILES_NONE = 0,   // nothing was mapped (tiles freed here): safe to hand over at once
    TEX_TILES_QUEUED = 1, // unmapping queued on g_sync.removed, which owns a texture reference
    TEX_TILES_LOST = 2,   // out of memory queueing: tiles stay mapped on the dying texture, never reuse it
};
struct TextureRemoveResult {
    TextureTilesRetire tiles;
    // Recycle snapshot taken under g_sync.lock (reserved placed view never written by GPU copies,
    // no cast views, no target twin). For TEX_TILES_NONE it already includes the pending-unmap and
    // compaction clear checks; for TEX_TILES_QUEUED submit_tile_changes re-checks them at handoff.
    bool recycle;
};
// Removes `r` from texture sync.
TextureRemoveResult texture_sync_remove(ConsoleResource* r);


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

// Wakes a placed_view texture parked dormant while its ViewRecord had zero slot references,
// queueing a full upload before any submission that mirrors the resurrected view. Cheap no-op
// when not dormant.
void texture_sync_wake_resource(ConsoleResource* r);
u64 texture_sync_wake_gen();         // bumped only by successful wake pushes (real resurrections)
u32 texture_sync_wake_urgent_count(); // dirty entries resurrected from dormant, awaiting upload
u32 texture_sync_dirty_count();       // textures with new contents not uploaded yet

// In-place wake priority for a dirty list: move the `marked` prefix entries (new wakes in
// inbox order, each present in list exactly once) to the front, keeping all other entries'
// relative order. `is_new` tests and consumes each entry's new-wake marker. No allocation:
// non-new entries compact to the tail in one reverse pass, then the prefix is laid over the
// front segment the compaction vacated.
template <typename T, typename PrefixFn, typename IsNewFn>
inline void texture_sync_wake_compact(T* list, u32 count, u32 marked, PrefixFn prefix_at,
                                      IsNewFn is_new) {
    u32 write = count;
    for (u32 i = count; i-- > 0;)
        if (!is_new(list[i]))
            list[--write] = list[i];
    for (u32 i = marked; i-- > 0;)
        list[i] = prefix_at(i);
}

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

// The tile queue's submission after which `r` holds what its memory held when last marked: UINT64_MAX while
// an upload of it isn't submitted, 0 without a tile queue (work using it follows its uploads then). Cheap.
u64 texture_sync_fill_point(const ConsoleResource* r);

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
// list is submitted. The list is closed here, under the sync lock, before returning: if Close fails
// the recorded uploads are marked dirty again for the next submission (they never ran), its entry in
// `lists` (the pool `list` was begun from, at `entry`) is discarded, and false is returned, like
// texture_sync_submit. Returns whether anything was recorded (and closed).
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
bool texture_sync_record(u32 slot, u64* number, ID3D12GraphicsCommandList8* list, GpuListPool* lists,
                         u32 entry, TextureUploadSources* sources, GpuRing* scratch, GpuRing* staging);

// As texture_sync_record, for uploads on a queue of their own that waits for nothing (the tile queue,
// gpu_tile_queue, which title queues follow): acquires a command list from `lists` lazily only when uploads
// are recorded, closes it (on Close failure discarding from `lists` and re-dirtying the recorded uploads
// for the next submission), executes it on `queue` (slot `slot`),
// and calls gpu_list_pool_submitted before other threads go on, so that textures let go of meanwhile are
// retired after it. `*number` is the submission (0 if nothing was submitted); the caller gives the rings
// gpu_ring_submitted, retires `sources`, and runs console_memory_check after releasing its lock. `*more` is
// whether textures past what one list takes still wait for another call. Returns whether anything was
// recorded.
bool texture_sync_submit(ID3D12CommandQueue* queue, u32 slot, u64* number, GpuListPool* lists,
                         TextureUploadSources* sources, GpuRing* scratch, GpuRing* staging,
                         bool* all_drained, bool* more);

// One coherent sample of the tiles this keeps: `pool` as gpu_tiles_pool_stats reports it, taken while the
// sync lock is held so the tiles counted below are the ones that sample has in `used`. `*deferred_bytes`
// is the tile memory whose title mapping went away but whose unmapping still waits for earlier GPU work
// (a pending unmap not yet cancelled or issued): inside `used`, held by nobody. Tiles the tile queue
// already unmapped and that are on their way to the pool (g_sync.freed) are inside `used` too and counted
// as pending, not twice, so `used - pending_free - deferred_bytes` is what live owners hold.
// Returns false when the pending free count can't be moved into the sample (bad pending count); `pool`
// then holds the unadjusted snapshot and must be treated as unavailable by the caller.
bool texture_sync_tile_usage(GpuTilePoolStats* pool, u64* deferred_bytes);
