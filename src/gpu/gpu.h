#pragma once

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include "common/types.h"
#include "gpu/fence_wait.h"

// The desktop D3D12 device everything is translated to (Agility SDK runtime).

struct GpuOptions {
    bool debug_layer; // D3D12 debug layer + GPU-based validation off (too slow for a title)
    bool dred;        // DRED auto-breadcrumbs and page fault reporting (also implied by debug_layer)
    bool warp;        // use the software rasterizer instead of the GPU
    bool serialize;   // every title submission waits for the GPU to finish it (diagnostics)
    bool frame_stats; // log presents per second and the longest frame interval (diagnostics)
    bool device_only; // the device alone: no shader workers or cache, no removal watch (warm-up helpers)
    bool device_alone; // with device_only: no other process of ours has a device meanwhile
};

void gpu_set_options(const GpuOptions& options);
const GpuOptions& gpu_options();

// Creates the desktop device on first use. Returns nullptr (and logs why) if no suitable
// adapter exists.
ID3D12Device13* gpu_device();
IDXGIFactory6* gpu_factory();
// Releases the desktop D3D12 device while the pipeline warm-up's helpers work (before any queue or title
// D3D12 object exists): a driver may give each process with a device a disk cache file of its own, and
// this one's must be free for a helper to fill. gpu_device() is nullptr until gpu_reopen_device.
bool gpu_close_device();
// Creates the device again (releasing it first if it is open), so that the driver's disk cache picks up
// what the helpers wrote.
bool gpu_reopen_device();
// Releases the D3D12 device and DXGI objects created with GpuOptions::device_only so user-mode drivers
// flush their shader disk cache cleanly before a warm-up helper process exits.
void gpu_shutdown_helper();
// Whether the device does 64-bit atomics on typed views in the descriptor heap (after gpu_device()).
bool gpu_int64_image_atomics();
// Whether the device loads `format` through typed unordered access views (after gpu_device()): typed buffer
// views of other formats stay shader resource views (see BufferViewPlan in hle/d3d12/descriptor_shadow.h).
bool gpu_typed_uav_load(DXGI_FORMAT format);
// Whether the device views textures of `format` at all: shaders load them, render to them or write them
// as typed unordered access views (after gpu_device()).
bool gpu_format_texture_viewable(DXGI_FORMAT format);
// Whether the device takes castable formats of other format families with the same element size
// (D3D12 relaxed format casting; after gpu_device()).
bool gpu_relaxed_format_casting();
// Whether the device has anisotropic filters with point mip filtering (D3D12 OPTIONS19; after gpu_device()).
bool gpu_aniso_point_mip();
// Whether the device supports CPU-writable video memory (D3D12_HEAP_TYPE_GPU_UPLOAD / ReBAR,
// D3D12 OPTIONS16; after gpu_device()).
bool gpu_upload_heap();
// Both false if the device's memory architecture could not be queried.
bool gpu_uma();
bool gpu_discrete();
// Whether shader-visible resource heaps have room for the read-only views of buffers scalar loads read
// (SHADER_READ_VIEW_OFFSET).
bool gpu_read_views();

// The device's driver: a hash of the adapter's model (vendor, device, subsystem, revision) and the user
// mode driver's version, which changes with every driver update (after gpu_device(); 0 without one).
// Drivers throw their pipeline caches away when they change. Not the adapter's LUID: Windows assigns it
// anew at every boot, while driver caches last.
u64 gpu_driver_fingerprint();

// The adapter's memory as the OS accounts it to this process. `local` is the local segment: the
// GPU's own memory on a discrete adapter, system memory on UMA. `shared` is the non-local segment;
// UMA adapters that fold shared memory into local report 0. Budgets are what the OS lets the process
// keep resident, not capacity. `local_dedicated` is DedicatedVideoMemory (what Task Manager calls
// dedicated); on UMA that is a driver advertisement, not a separate chip.
struct GpuVideoMemory {
    u64 local_usage;
    u64 local_budget;
    u64 shared_usage;
    u64 shared_budget;
    u64 local_dedicated;
};
bool gpu_video_memory(GpuVideoMemory* out);

// A hint for exceptional committed buffers only. No change to ownership or residency counts.
void gpu_prioritize(ID3D12Pageable* object, D3D12_RESIDENCY_PRIORITY priority);

// True if `hr` says the device is lost. The first time, logs why (DRED details with the debug
// layer). The removal is also reported on its own once the runtime notices it.
bool gpu_device_lost(HRESULT hr);

// DRED marker tracking (no-op unless --gpu-dred or --gpu-debug is enabled).
// Call gpu_dred_reset_list after resetting a desktop command list, and gpu_dred_record_marker
// for every SetMarker recorded on it (text != nullptr emits a desktop SetMarker too;
// text == nullptr only advances the index for a title-emitted SetMarker). Under a graphics debugger
// the markers are recorded too (without the tracking), so captures name the work they show:
// gpu_markers tells whether markers are worth making.
bool gpu_markers();
void gpu_dred_reset_list(ID3D12GraphicsCommandList* list);
void gpu_dred_record_marker(ID3D12GraphicsCommandList* list, const char* text);
void gpu_dred_close_list(ID3D12GraphicsCommandList* list);

// Command queues running translated work. Registering gives a queue a slot whose fence counts its
// submissions; call gpu_queue_submitted after every ExecuteCommandLists. Unregistering waits for
// the queue to finish its work.
#define GPU_NO_QUEUE 0xffffffffu
u32 gpu_queue_register(ID3D12CommandQueue* queue);
void gpu_queue_unregister(u32 slot);
// A GPU timestamp of a registered graphics or compute queue, the frequency it counts at and the
// performance counter at the same time (GetClockCalibration). False without such a queue.
bool gpu_clock_calibration(u64* gpu, u64* gpu_frequency, u64* cpu);
u64 gpu_queue_submitted(u32 slot); // returns the submission's number
// Unknown, mixed and translated-page reads retain the full handoff dependency.
// Texture work follows tile mappings and uploads but doesn't write translated pages.
// Independent work (coherent fence writes, whole display targets) consumes neither.
enum class GpuListAccess { Title, Texture, Independent };
// Executes `lists` (none: a submission of nothing) on `queue`, registered in `slot`, and counts the
// submission before the driver call, so a retire point or handed point taken meanwhile includes it.
// Returns the submission's number (0 for a queue without a slot, whose work runs uncounted).
u64 gpu_queue_execute(ID3D12CommandQueue* queue, u32 slot, u32 count, ID3D12CommandList* const* lists,
                      GpuListAccess access = GpuListAccess::Title);

// Work held back from its queue (see the console queue backlog) is numbered when it is held back:
// gpu_queue_reserve hands out the slot's next number without submitting, and gpu_queue_execute_reserved
// later executes the lists (none: nothing but the count) and signals that number. Reserved numbers must
// reach the queue in order, and nothing else may be counted on the slot meanwhile: a later number
// signaled first would complete the reserved ones.
u64 gpu_queue_reserve(u32 slot);
void gpu_queue_execute_reserved(ID3D12CommandQueue* queue, u32 slot, u64 number, u32 count,
                                ID3D12CommandList* const* lists, GpuListAccess access = GpuListAccess::Title);

// The number of the last submission the queue finished.
u64 gpu_queue_completed(u32 slot);

// Which queue holds the slot: counts the queues that held it.
u32 gpu_queue_generation(u32 slot);

// Whether the queue that held the slot as `generation` finished submission `number` (or left the slot,
// which drains its work). Doesn't wait.
bool gpu_queue_reached(u32 slot, u32 generation, u64 number);
// Whether the queue that held the slot as `generation` has handed submission `number` to desktop
// ExecuteCommandLists (or left the slot). Doesn't wait for GPU completion.
bool gpu_queue_executed(u32 slot, u32 generation, u64 number);

// Blocks until the queue finished submission `number`. Never from a title's submission paths: GPU work
// may wait for work that thread submits later.
void gpu_queue_wait(u32 slot, u64 number);

// The fence counting the queue's submissions, for other queues to wait on (alive as long as the slot).
ID3D12Fence* gpu_queue_fence(u32 slot);

// Reserved resources (textures whose tiles follow title memory, see gpu/tile_pool.h) change their tile
// mappings on one queue of ours, the tile queue, which waits for no title work: made on first use, nullptr
// (logged) if it can't be. UpdateTileMappings is ordered only on the queue that calls it, so work on other
// queues must wait for it: count each batch of mapping changes with gpu_queue_execute on the tile queue's
// slot, and every potential texture user on a queue marked with gpu_queue_follow_tiles first waits for the
// tile queue's submissions counted before it. That is decided under the submission lock, so the order is
// exact: work is either counted before a tile queue submission (and so in every retire point taken after
// it), or waits for it. A tile freed after the submission unmapping it (gpu_tiles_free) is then reused only
// once the work counted before finished, and work counted later can't reach it through the old mapping.
// On NVIDIA the tile queue is a compute queue: those run in the GPU context of the title's graphics, a direct
// queue in one of its own, which the GPU stops the title's work to switch to. Elsewhere it is a direct queue:
// on AMD, frames measured longer with it a compute queue. Its lists are of the type its description gives.
ID3D12CommandQueue* gpu_tile_queue();
u32 gpu_tile_queue_slot();
void gpu_queue_follow_tiles(u32 slot);

// A direct queue for the rare work of ours only a direct queue takes (discards of render target and depth
// textures). It follows the tile queue and waits for nothing else: the tile queue may wait for it. Made on
// first use, nullptr (logged) if it can't be.
ID3D12CommandQueue* gpu_setup_queue();
u32 gpu_setup_queue_slot();

// Fence waits and signals on a queue, in order with its submissions.
void gpu_queue_wait_on(ID3D12CommandQueue* queue, ID3D12Fence* fence, u64 value);
// Monotonic fence wait for the page tables' queue: skips the Wait if the fence already passed `value`
// or if this desktop queue already queued a Wait for >= `value` on `fence`.
void gpu_queue_wait_pt(ID3D12CommandQueue* queue, ID3D12Fence* fence, u64 value);
void gpu_queue_signal_on(ID3D12CommandQueue* queue, ID3D12Fence* fence, u64 value);

// Whether a wait for `fence` to reach `value` ends without work not submitted yet: the fence is there,
// or a signal handed to a desktop queue takes it there. Waits that aren't covered must not reach a
// desktop queue: the video memory manager may wait for queued work (making memory resident, for one)
// on the very thread that would submit what ends the wait.
bool gpu_fence_wait_covered(ID3D12Fence* fence, u64 value);

// Names a desktop object for the debug layer's messages (printf-style); nothing without the layer.
void gpu_set_name(ID3D12Object* object, const char* format, ...);

// Releases a desktop object once no queue can still be using it: after every queue finished what
// it had been given when the object was retired.
void gpu_retire(IUnknown* object);
void gpu_retire_batch(IUnknown* const* objects, u32 count);
// Drops only the extra references held by a tile-queue upload, in submission order.
// The resources' owners still retire their own references against all their consumers.
void gpu_retire_upload_sources(ID3D12Resource* const* sources, u32 count, u64 submission);
// Releases objects the caller has proven no queue can still be using (e.g. a pool entry whose last
// submission completed): queued for the async release thread, with no retire ring and no GPU waits,
// so it is safe under queue locks. Every object must be non-null.
void gpu_release_completed(IUnknown* const* objects, u32 count);

// The same point for memory of our own (tiles, see gpu/tile_pool.h): taken when something stops being
// used, reached once every queue finished what it had been given by then.
#define GPU_MAX_QUEUES 16
struct GpuRetirePoint {
    u64 after[GPU_MAX_QUEUES];      // per queue slot: the submission that must complete first
    u32 generation[GPU_MAX_QUEUES]; // which queue held the slot (a queue leaving drains its work)
};
void gpu_retire_point(GpuRetirePoint* out);
bool gpu_retire_point_reached(const GpuRetirePoint& point);
// The point of the work handed to the queues so far, a submission still in the driver's ExecuteCommandLists
// included: unlike gpu_retire_point, numbers reserved for work held back (see the console queue backlog)
// aren't in it. Handed work only waits for other handed work (see
// gpu_fence_wait_covered), so a thread may wait for this point without waiting for anything it would do.
void gpu_handed_point(GpuRetirePoint* out);
// Only handed work that may write page-table tiles. Never use for retirement or remapping.
void gpu_pt_writer_point(GpuRetirePoint* out);
// Waits until `point` is reached, at most until the absolute GetTickCount64 deadline `deadline_ms`
// (0: check without blocking).
GpuWaitResult gpu_retire_point_wait(const GpuRetirePoint& point, u64 deadline_ms);

// Waits until every queue finished all submitted work.
void gpu_wait_idle();

// Non-blocking diagnostic dump of all registered GPU queues and fence progress (for fatal crash logs).
void gpu_dump_queues();
