#pragma once

#include "shader/console_pipeline.h"
#include <windows.h>
#include <d3d12.h>

#include "gpu/eager_units.h"
#include "gpu/gpu_ring.h"
#include "gpu/graphics_pipeline.h"
#include "gpu/gpu_window.h"
#include "gpu/indirect_check.h"
#include "gpu/list_pool.h"
#include "gpu/page_entries.h"
#include "gpu/rt_structures.h"
#include "gpu/tile_pool.h"
#include "hle/d3d12/allocator_spill.h"
#include "hle/d3d12/console_object.h"
#include "hle/d3d12/descriptor_shadow.h"
#include "hle/d3d12/frame_pacing.h"
#include "hle/d3d12/queue_backlog.h"

// Console D3D12 object types and their creation functions (one source file per type).

// Console descriptor sizes (raw hardware descriptors, fixed per heap type).
#define CONSOLE_DESCRIPTOR_SIZE_RESOURCE 32 // CBV / SRV / UAV
#define CONSOLE_DESCRIPTOR_SIZE_SAMPLER  16
#define CONSOLE_DESCRIPTOR_SIZE_RTV      112
#define CONSOLE_DESCRIPTOR_SIZE_DSV      128

// XMemAlloc object types the console runtime uses for GPU memory: resources (descriptor heaps
// included) and displayable surfaces.
#define XMEM_D3D_OBJECT_RESOURCE    4
#define XMEM_D3D_OBJECT_PRESENTABLE 19

// Console heap type 4: a sampler heap without the usual size limit (with fewer border colors).
#define CONSOLE_DESCRIPTOR_HEAP_TYPE_SAMPLER_UNBOUNDED 4

// Size of one console descriptor of a heap type, 0 for an unknown type.
u32 console_descriptor_size(u32 heap_type);
u64 console_descriptor_records_bytes(u64* live, u64* highwater); // diagnostic: view-record retention
void console_command_allocator_usage(u32* count, u32* desktop_count, u64* scratch_bytes, u64* upload_bytes);

struct ConsoleDevice {
    ConsoleObjectHeader header;
    u64 null_constant_buffer_address; // GPU address of a zero-filled constant buffer
    u8 out_of_line_flags[64];         // non-zero: titles route inlinable descriptor writes through the table

    ID3D12Device13* desktop;
};

struct ConsoleCommandQueue {
    ConsoleObjectHeader header;
    D3D12_COMMAND_LIST_TYPE type;

    ID3D12CommandQueue* desktop;
    u32 slot;       // submission tracking (gpu_queue_register)
    u32 generation; // of the slot (gpu_queue_generation)
    // Guards everything below and keeps the queue's work in order: titles may submit to a queue from
    // several threads, and held-back work reaches the desktop queue from a thread pool thread.
    SRWLOCK lock;
    // Our own lists: fence value writes run when the queue signals a fence, texture uploads
    // (texture_sync.h) before a submission, deferred dispatches (deferred_dispatch.h) once their pipeline
    // is made. Taken from pools that grow rather than wait for the GPU.
    GpuListPool writers;
    GpuListPool uploaders;
    GpuListPool deferred_lists;
    GpuRing scratch; // detiled texture data on its way into textures
    GpuRing staging; // an upload ring
    QueueBacklog backlog;
    // Priority of the thread that last submitted lists to the queue. Titles submit from a thread that goes
    // before most others; held-back work runs at it, as that thread may be waiting for the lock.
    volatile int submit_priority;
    // The page tables' coverage epoch (gpu_page_tables_epoch) of the ExecuteCommandLists call holding the
    // lock, 0 outside one: its submissions skip the full page-table flush once a flush begun after the call
    // began is submitted, and work it holds back carries it.
    u64 pt_epoch;
    // Debug events begun and not ended yet, and which of the innermost 64 reached the desktop queue (bit
    // per depth): events begun while work is held back are left out, and so must their ends be.
    u32 event_depth;
    u64 events_sent;
    // GPU work submitted on this queue since the last eager-unit flush; skipped when false.
    bool eager_dirty;
};

// Console fences also have a GPU address holding their value, which command lists write to signal
// them and wait on. Command lists turn such writes and waits into desktop fence signals and waits
// between the parts of a split list (see ConsoleCommandList).
struct ConsoleFence {
    ConsoleObjectHeader header;

    ID3D12Fence1* desktop;
    volatile u64* value; // GPU-visible title memory
    u64 value_desktop;   // its desktop GPU address, once known
};

// The fence whose value lives at `address`, or nullptr.
ConsoleFence* console_fence_at(u64 address);
// Sets a fence's value from the CPU, as its Signal entry does.
HRESULT console_fence_signal_cpu(ConsoleFence* fence, u64 value);

// The desktop fence that follows the 64-bit counter at title GPU address `address`: a console
// fence's own, or one made on first use for memory the title writes and waits on from the GPU.
// Borrowed; nullptr if the address isn't GPU-visible.
ID3D12Fence* console_sync_fence(u64 address);
// A queue reaches GPU work waiting for the counter at `address` to reach `value` (see fence.cpp).
// `desktop`: the queue the work goes to, or nullptr. Returns whether the page tables were synced for
// that queue (on its timeline) rather than on the CPU.
bool console_counter_wait(u64 address, u64 value, ID3D12CommandQueue* desktop);
// A queue signals `fence` (before the signal is queued or held back): if it follows a title counter, CPU
// releases of that counter can't assume they are its only release (console_counter_wait).
void console_counter_note_gpu_signal(ID3D12Fence* fence);
// Non-blocking diagnostic dump of console fences and title counters (for fatal crash logs).
void console_fences_dump();

// The allocation callback lets titles supply console command buffer memory. Recording goes to
// desktop command lists instead, so it is kept but never called.
typedef void* (*ConsoleAllocatorCallback)(void* allocator, void* list, u32 xmem_type, usize size,
                                          u32 alignment, u32 flags, u64 context);

// Memory handed out by AllocateFromCommandAllocatorX: GPU-visible chunks used front to back, rewound
// when the allocator is reset (the title has waited for the GPU then, as for the command memory).
struct AllocatorChunk {
    u8* memory;
    u32 size;
};

// GPU memory of our own for work recordings add (checked indirect records, acceleration structure builds): a
// piece of a desktop-only buffer allowing unordered access, used front to back and given back when the
// allocator is reset.
struct AllocatorScratch {
    ID3D12Resource* buffer; // the block's (command_allocator.cpp owns it)
    u32 block;              // which block
    u32 base;               // where in it the chunk starts
    u32 size;
    u32 used;
};

// Upload memory of our own for work recordings add (tables of batched indirect record checks): written by
// the CPU while recording, read by the GPU once the lists run; used front to back and rewound when the
// allocator is reset. Mapped for good.
struct AllocatorUpload {
    ID3D12Resource* buffer;
    u8* cpu;
    u32 size;
};

struct ConsoleDescriptorHeap;

struct ConsoleCommandAllocator {
    ConsoleObjectHeader header;
    volatile long mirrors_ahead; // recordings into it queued for mirroring (mirror_ahead.cpp)

    D3D12_COMMAND_LIST_TYPE type;
    ID3D12CommandAllocator* desktop;
    ConsoleAllocatorCallback callback;
    u64 callback_context;
    AllocatorChunk* chunks;
    u32 chunk_count;
    u32 current_chunk; // the chunk allocations come from
    u32 chunk_used;    // bytes of it handed out
    AllocatorScratch* scratch;
    u32 scratch_count;
    Array<RtMove> moves; // compaction of acceleration structures its recordings do (gpu/rt_structures.h)
    AllocatorUpload* upload;
    u32 upload_count;
    u32 upload_current; // as current_chunk / chunk_used, for `upload`
    u32 upload_used;
    // Relocation ring space the allocator's recordings place descriptor tables in (see
    // console_descriptor_place), owned until the allocator is reset: runs of whole ring blocks, each
    // filled front to back. A run holds a reference to its heap.
    struct RelocationRun {
        ConsoleDescriptorHeap* heap;
        u32 first; // shader-visible desktop slot
        u32 count;
        u32 used;
    }* relocation_runs;
    u32 relocation_run_count;
    u32 relocation_run_capacity;
    ID3D12CommandAllocator* spills[ALLOCATOR_SPILL_TIERS];
    bool spill_failed; // spill creation hit OOM: record on the primary until the next successful Reset
    u32 segments_recorded;
    // Page-table spans pinned for recordings on this allocator, released on Reset/Destroy.
    PtPinSpan* pt_pins;
    u32 pt_pin_count;
    u32 pt_pin_capacity;
    u32 pt_pin_hash[PT_PIN_HASH_SLOTS];
};

// Returns the allocator's desktop ID3D12CommandAllocator, creating it lazily on first recording use.
ID3D12CommandAllocator* console_allocator_desktop(ConsoleCommandAllocator* allocator);
// Returns the desktop allocator for the next segment to record on `allocator` (peeked by the count
// of successful segments so far, not incremented), spilling past ALLOCATOR_PRIMARY_MAX_SEGMENTS onto
// a shared LIFO pool so burst recordings don't bloat primaries. When spill creation fails with
// E_OUTOFMEMORY the primary is used instead (logged once, sticky until the next allocator Reset, so
// a failing allocator is not retried per segment); any other failure returns nullptr for the caller
// to fail explicitly. The caller counts each successful segment with
// console_allocator_segment_recorded.
ID3D12CommandAllocator* console_allocator_next_segment(ConsoleCommandAllocator* allocator);
void console_allocator_segment_recorded(ConsoleCommandAllocator* allocator);

// `size` bytes at `alignment` (a power of two, at most 64 KiB) from the allocator's memory, valid until
// it is reset; nullptr when out of memory.
void* console_allocator_allocate(ConsoleCommandAllocator* allocator, u32 size, u32 alignment);

// `size` bytes (16-byte aligned) of desktop GPU memory for unordered access, valid until the allocator is
// reset: `offset` into `buffer` (borrowed). False (logged) without memory.
bool console_allocator_scratch(ConsoleCommandAllocator* allocator, u64 size, ID3D12Resource** buffer,
                               u64* offset);

// `size` bytes at `alignment` (a power of two, at most 64 KiB) of upload memory, valid until the allocator
// is reset: `*cpu` to write, `offset` into `buffer` (borrowed) for the GPU. False (logged) without memory.
bool console_allocator_upload(ConsoleCommandAllocator* allocator, u32 size, u32 alignment, u8** cpu,
                              ID3D12Resource** buffer, u64* offset);
// Bytes of upload memory left right after the last console_allocator_upload, in the same buffer: as many
// further allocations at that size's alignment come out contiguous.
u32 console_allocator_upload_room(const ConsoleCommandAllocator* allocator);

// Lifetime-scoped page-table pins owned by `allocator` until Reset or Destroy.
bool console_allocator_has_pt_pin(const ConsoleCommandAllocator* allocator, u64 address, u64 size);
void console_allocator_add_pt_pin(ConsoleCommandAllocator* allocator, u64 page_base, u64 page_bytes);
void console_allocator_release_pt_pins(ConsoleCommandAllocator* allocator);

// The command buffer write cursor of a console command list. Inlined title code writes packets only
// while current < limit_draw / limit_api; we keep them null.
struct ConsolePutBuffer {
    u32* current;
    u32* limit;
    u32* limit_draw;
    u32* limit_api;
    u32* unbiased_limit_api;
    u32 reserved[64];
};

struct ConsoleDescriptorHeap;
struct ConsoleRootSignature;
struct ConsoleContainerShader;
struct ViewKey;
struct ConsoleFence;
struct ConsolePipelineState;
struct ConsoleQueryHeap;

// PipelineOutputs (the output formats a draw renders to) and PipelineFixedState: gpu/graphics_pipeline.h.

// Root arguments: tables as desktop heap indices, root descriptors as desktop GPU addresses. They
// reach the desktop list before each draw or dispatch, as the user data translated shaders read.
enum RootArgKind : u8 {
    ROOT_ARG_NONE,
    ROOT_ARG_TABLE,
    ROOT_ARG_CONSTANTS,
    ROOT_ARG_CBV,
    ROOT_ARG_SRV,
    ROOT_ARG_UAV,
};

// Root signatures have at most 64 DWORDs of arguments, so at most 64 parameters.
#define ROOT_MAX_PARAMETERS 64

struct RootArgs {
    ConsoleRootSignature* signature;
    RootArgKind kind[ROOT_MAX_PARAMETERS];
    u64 value[ROOT_MAX_PARAMETERS];                   // table's slot in `heap`, or GPU address
    ConsoleDescriptorHeap* heap[ROOT_MAX_PARAMETERS]; // tables: the heap holding them
    u32 constants[ROOT_MAX_PARAMETERS];               // root constants, at each parameter's constant_offset
};

// Root arguments as the desktop list gets them before a draw or dispatch: the user data image translated
// shaders read (root constants: root arguments where the console puts them in user SGPRs, descriptor
// tables as byte offsets into the desktop heaps) and root views (root descriptors, the descriptor
// shadow, the address directory and its miss record).
struct UserData {
    bool valid; // the root signature has a desktop one; nothing is set otherwise
    u8 image_dwords;
    u8 view_count;
    u32 image[68];     // the most root data, after the system's SGPRs
    u64 image_address; // the image in the allocator's upload memory (ConsoleRootSignature::user_memory), or 0
    struct View {
        u8 parameter; // desktop root parameter
        bool unordered;
        u64 address;
    } views[ROOT_MAX_PARAMETERS + 3];
};

// Everything a command list has set that later commands depend on. When a list is split, the new
// desktop list starts from scratch and gets this state again.
struct ListState {
    ConsoleDescriptorHeap* heaps[2];       // shader-visible heaps on the desktop list: views, samplers
    ConsoleDescriptorHeap* title_heaps[2]; // the ones the title bound (see list_bind_table_heaps)
    RootArgs graphics;
    RootArgs compute;
    bool user_data_dirty[2];       // graphics, compute: root arguments changed since the last flush
    UserData emitted_user_data[2]; // graphics, compute: last user data emitted on desktop list
    u8 emitted_view_slot[2][ROOT_MAX_PARAMETERS +
                            8]; // desktop root parameter -> index in emitted_user_data.views (0xFF: absent)
    u64 root_dirty_mask[2];        // bit i = root param i dirty; ~0ull = full rebuild
    const ConsolePipelineState*
        emitted_table_pso[2]; // pipeline whose table_reach was used in emitted_user_data
    const ConsolePipelineState* resolved_pipeline[2]; // 0: graphics, 1: compute: cached ready desktop PSO
    ID3D12PipelineState* resolved_desktop[2];
    ID3D12RootSignature* resolved_signature[2];
    bool resolved_writes_memory[2]; // cached console_pipeline_writes_memory for resolved_pipeline
    ConsolePipelineState* pipeline;          // set by the title (not referenced: the title keeps it alive)
    ID3D12PipelineState* bound;              // the desktop pipeline set on the desktop list
    ID3D12RootSignature* bound_signature[2]; // graphics, compute: set on the desktop list
    PipelineOutputs outputs;                 // formats of the bound targets
    D3D12_PRIMITIVE_TOPOLOGY topology;
    u32 vertex_buffer_mask;
    D3D12_VERTEX_BUFFER_VIEW vertex_buffers[D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT];
    struct VbConsoleCache {
        u64 va;
        u32 size;
        u32 stride;
        u32 epoch;
    } vb_console[D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT];
    u32 vb_console_mask;
    bool has_index_buffer;
    D3D12_INDEX_BUFFER_VIEW index_buffer;
    u64 ib_console_va;
    u32 ib_console_size;
    u32 ib_console_epoch;
    DXGI_FORMAT ib_console_format;
    bool has_ib_console;
    struct RootVaCache {
        u64 va;
        u32 epoch;
        u8 kind;
        u8 pad[3];
    } root_va_cache[2][ROOT_MAX_PARAMETERS];
    u64 root_va_valid_mask[2];
    u32 viewport_count;
    D3D12_VIEWPORT viewports[D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE];
    u32 scissor_count;
    D3D12_RECT scissors[D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE];
    bool has_targets;
    u32 render_target_count;
    D3D12_CPU_DESCRIPTOR_HANDLE render_targets[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT];
    bool has_depth;
    D3D12_CPU_DESCRIPTOR_HANDLE depth;
    bool has_blend_factor;
    f32 blend_factor[4];
    bool has_stencil_ref;
    u32 stencil_front;
    u32 stencil_back;
    bool has_depth_bounds;
    f32 depth_min;
    f32 depth_max;
    ID3D12Resource* predication;
    u64 predication_offset;
    D3D12_PREDICATION_OP predication_op;
    // OMSetSampleMaskX: the mask draws use instead of the pipeline's, until the next SetPipelineState
    // (which goes back to the pipeline's, as on console).
    bool has_sample_mask_x;
    u16 sample_mask_x;
    u64 quad_sample_mask_x;  // as OMSetSampleMaskX gave it: 16 bits per pixel of a 2x2 quad
    bool resolved_quad_mask; // the resolved graphics pipeline reads quad_sample_mask_x (user data)
    // Variable rate shading: the base rate and combiners (1x1, passthrough when never set), the
    // shading rate image (borrowed: the title keeps it alive while lists use it).
    bool has_shading_rate;
    D3D12_SHADING_RATE shading_rate;
    D3D12_SHADING_RATE_COMBINER shading_rate_combiners[2];
    ID3D12Resource* shading_rate_image;
    bool has_view_instance_mask;
    u32 view_instance_mask;
    // Programmable sample positions: per_pixel * pixels of them; none set when per_pixel is 0.
    u8 sample_positions_per_pixel;
    u8 sample_position_pixels;
    D3D12_SAMPLE_POSITION sample_positions[64];
    u32 stream_output_mask; // stream output targets set
    D3D12_STREAM_OUTPUT_BUFFER_VIEW stream_output[D3D12_SO_BUFFER_SLOT_COUNT];
    // Between BeginRenderPass and EndRenderPass: the resolves the pass ends with (see
    // command_list.cpp, render passes).
    bool in_render_pass;
};

// What happens on the queue between two parts of a split list.
enum ListSyncKind : u8 {
    LIST_SYNC_SIGNAL,   // after the part before: signal the fence
    LIST_SYNC_WAIT,     // before the part after: wait for the fence
    LIST_SYNC_DEFERRED, // a dispatch whose pipeline is being made, held by the queue until it is
};

struct DeferredDispatch;

// The desktop list being recorded. Any use of it counts as work recorded, so what is unused is surely empty.
struct RecordingList {
    ID3D12GraphicsCommandList8* list;
    bool used;
    bool eager_dirty; // any command recorded since the last flush_eager_units

    operator ID3D12GraphicsCommandList8*() {
        used = true;
        return list;
    }
    ID3D12GraphicsCommandList8* operator->() { return *this; }
};

struct ListSegment {
    ID3D12GraphicsCommandList8* list;
    ListSyncKind sync;  // between this part and the next (none after the last)
    ID3D12Fence* fence; // referenced
    u64 value;
    u64 counter;                // waits: the title counter the fence follows, or 0
    DeferredDispatch* deferred; // LIST_SYNC_DEFERRED: the dispatch (referenced)
    // Closed successfully: executing a list whose Close failed removes the device.
    bool closed;
    bool empty;         // nothing but state recorded: left out of submissions
    bool signal_only;   // follows a signal and only writes the value of its own: both go after one submission
    bool eager_written; // recorded GPU work that may write buffer/eager memory
    bool eager_flushed; // ended with an eager flush and no subsequent GPU work in this segment
    // Strong references keeping baked desktop addresses valid until this segment's recording is
    // reset/destroyed: private window buffers whose VAs were encoded into the segment (root
    // descriptors, inherited bundle segments), and executed bundle desktop lists themselves.
    // Released through gpu_retire by release_segment_refs.
    IUnknown** refs;
    u32 ref_count;
    u32 ref_capacity;
    bool captured; // bundles: a parent segment executed this recording; Reset must not reuse `list`
};

enum ClProfBucket : u32 {
    CL_PROF_DRED_MARKER,
    CL_PROF_USER_DATA,
    CL_PROF_PIPELINE,
    CL_PROF_BARRIER,
    CL_PROF_INDIRECT,
    CL_PROF_DRAW_CALL,
    CL_PROF_ROOT_ADDR,
    CL_PROF_OTHER_CMD,
    CL_PROF_COUNT,
};

#define LIST_TABLE_SEEN_CAP 256 // power of two; per-list O(1) dedup of noted descriptor tables

// What a submission reads of a command list. A list and the queue calls holding it (see submit_group.h) share
// it by reference: a list reset while calls still hold its recording goes on with another one.
struct ListRecording {
    volatile long refs;  // the list's, and one per queue call holding it
    ListRecording* next; // free ones
    volatile long mirror_ahead; // MirrorAheadState (mirror_ahead.cpp)
    D3D12_COMMAND_LIST_TYPE type;
    ListSegment* segments; // segment_capacity desktop lists, reused across resets
    u32 segment_count;
    u32 segment_capacity;
    // The queue submission that last ran this recording (submitted_slot GPU_NO_QUEUE: none, cleared by
    // Reset): console lists may run again while still running, desktop lists can't.
    u32 submitted_slot;
    u32 submitted_generation; // of the slot
    u64 submitted_number;
    // A queue holds the desktop lists back (queue_backlog.h): a Reset records into new ones while the
    // held-back submission has not yet been handed to the desktop queue.
    bool held_back;
    u32 held_back_slot;
    u32 held_back_generation;
    u64 held_back_number;
    ListTailTrimState tail_trim;
    u32 live_tail_lists;

    // Descriptor tables the recording uses, mirrored again when the list is submitted: titles may
    // fill tables after recording the draws that use them (the GPU reads them only when it runs).
    struct TableUse {
        ConsoleDescriptorHeap* heap;
        u32 first;
        u32 count;
        u32 desktop_first;
    }* tables;
    u32 table_count;
    u32 table_capacity;
    // Acceleration structures the recording builds, copies into or drops (bvh_builder.cpp). The address
    // directory's bottom-level table names them when the list is submitted, not before (instances of a
    // structure not built yet would name whatever its memory holds); the list itself changes top-level
    // entries (gpu_directory_record_structure), whose old views are released when it is first submitted.
    // `lease`/`source_lease` lease the desktop ranges the recording names (destination, and copy/update
    // source) from recording until this list is reset or destroyed, so an unrelated retire cannot hand
    // the memory to a newer structure while this recording may still run or replay (gpu/rt_structures.h);
    // a parent executing a bundle holds its own references on the bundle's leases.
    // Reused across resets.
    struct BuiltStructure {
        u64 address;  // the title's
        u64 location; // the desktop structure (0: dropped)
        u64 nodes;    // bottom-level: its stand-in nodes' title GPU address (0: none); top-level: the title
                      // address it is a copy of (0: built)
        u32 old_view; // top-level: the view its entry named before (0: none, or released)
        bool top;
        RtLease lease;        // destination ranges (none: dropped top)
        RtLease source_lease; // copy/update source ranges (none: build afresh)
    }* built_structures;
    u32 built_structure_count;
    u32 built_structure_capacity;
    // Where the title's barriers start target textures' contents anew or end their use, in order (see
    // target_tiles_follow). Reused across resets.
    struct TargetUse {
        u32 id;
        bool starts; // false: ends
        bool whole;  // of all subresources (ends always are)
    }* target_uses;
    u32 target_use_count;
    u32 target_use_capacity;
};

// Drops a reference. The last one (a list's that went on with another recording, or the queue call's that
// ran it since) gives up what it references and keeps it for a later recording.
void list_recording_release(ListRecording* recording);

struct ConsoleCommandList {
    ConsoleObjectHeader header;
    D3D12_COMMAND_LIST_TYPE type;
    ConsolePutBuffer putter;
    u8 cpu_state[4];                      // shmem dirty, wave32 PSO, last draw indexed, predication used
    u32 graphics_root_packet_header[128]; // per root parameter, set with the root signature
    u32 compute_root_packet_header[128];
    u32 graphics_pso_shadow[8]; // copy of the bound pipeline state's packet

    // The desktop list recording goes to: the last segment's. Console lists split where the GPU
    // signals or waits on a fence in memory, which desktop D3D12 only does between lists.
    RecordingList desktop;
    ListRecording* work;                // never nullptr
    ConsoleCommandAllocator* allocator; // the allocator of the current recording
    ID3D12Device13* device;
    bool recording;
    bool eager_flushed_since_work; // flush_eager_units ran with no dirty work recorded since
    // Coalesced cs_mark ranges pending emission before the next barrier, shader work, or close.
    EagerMarkRange pending_marks[16];
    u32 pending_mark_count;
    D3D12_BARRIER_SYNC pending_mark_sync;
    D3D12_BARRIER_ACCESS pending_mark_access;
    u32 skipped_draws; // draws and dispatches skipped: their pipeline can't be made, or wasn't in time
    // Queries begun and not ended: a desktop list can't be split inside one (it wouldn't close), so
    // dispatches wait for their pipeline there rather than be deferred.
    u32 open_queries;
    // Occlusion queries begun and not ended (the first few): draws skipped meanwhile taint them.
    struct OpenOcclusion {
        ConsoleQueryHeap* heap;
        u32 index;
    } open_occlusion[8];
    u32 open_occlusion_count;
    // The open batch of indirect record checks (list_execute_indirect, gpu/indirect_check.h): its table is in
    // the allocator's upload memory. Ended wherever later work could change what indirect records hold
    // (list_end_indirect_batch).
    IndirectCheckBatch indirect_batch;
    // Allocator-owned DXR scratch, by position within a build batch. Never shared by recordings.
    struct BuildScratch {
        u64 address;
        u64 bytes;
    };
    Array<BuildScratch> build_scratch;
    // With frame dumps enabled (gpu/frame_dump.h): the names of the title's open debug events (of the four
    // outermost levels) and how deep they nest; snapshots are labelled with the innermost name kept.
    char dump_events[4][48];
    u32 dump_event_depth;
    // While a dump records: what draws and dispatches read since the list's last snapshot
    // (FrameDumpSource::reads; as many as FRAME_DUMP_MAX_READS).
    u64 dump_reads[32];
    char dump_read_kinds[32];
    u32 dump_read_count;
    bool dump_reads_more;
    ListState state;

    // Relocated tables of this recording, by console slot (see console_descriptor_place): a table bound
    // again takes the same place (the newest of the tables sharing an entry).
    struct Relocation {
        ConsoleDescriptorHeap* heap;
        u32 first;
        u32 count;
        u32 desktop_first;
        u32 gen;
    } relocations[256];

    u64 prof_ticks[CL_PROF_COUNT];
    u32 prof_counts[CL_PROF_COUNT];
    u32 prof_draws;
    u32 prof_dispatches;
    u32 prof_barriers;
    struct TableSeen {
        ConsoleDescriptorHeap* heap;
        u32 first;
        u32 count;
        u32 desktop_first;
        u32 gen;
    } table_seen[LIST_TABLE_SEEN_CAP];
    u32 table_seen_gen;
    u32 relocation_gen;
    // Per-list GPU window span cache keyed by gpu_window_generation(): avoids g_windows.lock + binary search
    // on repeated windowed root descriptors, vertex/index buffers, and DrawIndexedX calls.
    struct WindowSpan {
        u64 base;
        u64 end;
        u64 desktop_base;
        u32 gen;
        ID3D12Resource* buffer; // cache-held reference for private windows (nullptr when permanent)
    } win_cache[8];
    u32 win_cache_count;
    u32 win_cache_evict;
    // The last user data built has a table with no shader-visible place: the work using it is skipped.
    bool table_unplaced;
    u32 reset_count;
    // Bundles only: non-owning record of page-table spans pinned on the bundle's allocator so parent
    // direct lists executing the bundle can acquire their own independent pins.
    PtPinSpan* bundle_pt_pins;
    u32 bundle_pt_pin_count;
    u32 bundle_pt_pin_capacity;
    // True once any table noted during the current recording was relocated (desktop_first != first).
    bool has_relocated_tables;
    bool has_bundle_tables; // some tables are from bundles it runs
    // Per-list direct-mapped cache of pinned read-only page-table root/vertex/index translations for the
    // current recording (invalidated by root_page_gen on Reset and by g_root_view_epoch on mapping changes).
    struct RootPageEntry {
        u64 page_va;
        u64 desktop_page_va;
        u32 epoch;
        u32 list_gen;
        u16 pin_pages;
        u8 flags; // bit 0: wide (> ROOT_CBV_REACH), bit 1: unaligned start offset covered
        u8 pad;
    } root_page_cache[16];
    u32 root_page_gen;
};

struct ConsoleCommandListDesc {
    D3D12_COMMAND_LIST_TYPE type;
    u32 flags;
    u32 node_mask;
    u32 resource_barrier_batch_size;
};

// Console extended queue description (CreateCommandQueueX).
struct ConsoleQueueDescX {
    D3D12_COMMAND_LIST_TYPE type;
    u32 flags; // desktop queue flags | console priority in bits 24-27
    u32 engine_or_pipe_index;
    u32 queue_index;
};

// Builds each type's function table; called once when the device is created.
void console_dxgi_init(ConsoleDevice* device);
void console_command_queue_init();
void console_fence_init();
void console_command_allocator_init();
void console_command_list_init();

// QueryInterface on the device, which answers for its DXGI device too (dxgi.cpp).
HRESULT console_device_query(ConsoleDevice* device, REFIID iid, void** out);

HRESULT console_create_command_queue(ConsoleDevice* device, const D3D12_COMMAND_QUEUE_DESC* desc, REFIID iid,
                                     void** out);
HRESULT console_create_command_allocator(ConsoleDevice* device, D3D12_COMMAND_LIST_TYPE type, REFIID iid,
                                         void** out);
HRESULT console_create_command_list(ConsoleDevice* device, const ConsoleCommandListDesc* desc,
                                    ConsoleCommandAllocator* allocator, void* initial_state, REFIID iid,
                                    void** out);
HRESULT console_create_fence(ConsoleDevice* device, UINT64 initial_value, D3D12_FENCE_FLAGS flags, REFIID iid,
                             void** out);

// Entries of these objects the Direct3D 11 layer (hle/d3d11) records and submits with.
HRESULT WINAPI allocator_reset(ConsoleCommandAllocator* self);
HRESULT WINAPI list_close(ConsoleCommandList* self);
HRESULT WINAPI list_reset(ConsoleCommandList* self, ConsoleCommandAllocator* allocator, void* initial_state);
void WINAPI queue_execute_command_lists(ConsoleCommandQueue* self, UINT count,
                                        ConsoleCommandList* const* lists);
HRESULT WINAPI queue_signal(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value);
HRESULT WINAPI queue_wait(ConsoleCommandQueue* self, ConsoleFence* fence, UINT64 value);

struct ConsoleResource;
// One plane of a console present: the views' resources (one per view; stereo has two), the part of
// each to show and where it goes on the display (normalized).
struct ConsolePresentPlane {
    FrameToken token;
    u32 resource_count;
    ConsoleResource** resources;
    const D3D12_RECT* source_rects; // optional
    const f32 (*dest_rects)[4];     // optional: left, top, right, bottom
    DXGI_COLOR_SPACE_TYPE color_space;
    u32 scale_filter;
    u32 extended_count;
    const void* extended;
    u32 flags;
};
static_assert(sizeof(ConsolePresentPlane) == 72, "console present plane layout");
HRESULT WINAPI queue_present_x(ConsoleCommandQueue* self, UINT plane_count, const ConsolePresentPlane* planes,
                               const void* parameters);

// A resource at a title-chosen GPU address. Title memory is shared by CPU and GPU on console, so
// the GPU address is also the CPU address of the resource's memory. Buffers are the title memory
// itself, seen through GPU windows (gpu/gpu_window.h); textures get a desktop texture on first use,
// since desktop texture layouts differ from console ones.
struct ConsoleResource {
    ConsoleObjectHeader header;

    D3D12_RESOURCE_DESC1 desc;
    u64 gpu_address;
    D3D12_HEAP_PROPERTIES heap_properties;
    D3D12_HEAP_FLAGS heap_flags;
    D3D12_BARRIER_LAYOUT initial_layout;
    bool has_clear_value;
    D3D12_CLEAR_VALUE clear_value;

    void* owned_memory; // committed resources: memory the runtime allocated (XMemAlloc)
    u64 owned_attributes;

    SRWLOCK lock;            // guards creating the desktop texture
    ID3D12Resource* texture; // textures only
    bool reserved;           // the desktop texture is reserved, its tiles mapped by texture_sync
    // Render target, depth and UAV textures: the desktop texture is reserved, its tiles shared with
    // textures over the same title memory (hle/d3d12/target_tiles.h).
    struct TargetTexture* target;
    struct TargetTexture* twin_target; // depth_twin's, shared with other twins over the same title memory
    GpuSlots slots; // the desktop texture is small, placed in these slots of the tile pool
    u32 run_first;  // the desktop texture is placed in run_count tiles of the tile pool from this one on
    u32 run_count;  // (0: it isn't)
    // Depth textures with UAV access: the colour twin their UAV views and clears use (see
    // hle/d3d12/depth_twins.h), made on first need and published once made; retired with the resource.
    // depth_twin_failed: the texture gets none (its format or sample count, or creation failed). A
    // depth-stencil texture's depth_twin is its depth plane's; stencil_twin is its stencil plane's, and
    // twin_through the buffer both planes are copied through. Both are set before depth_twin is published.
    ID3D12Resource* volatile depth_twin;
    ID3D12Resource* stencil_twin;
    ID3D12Resource* twin_through;
    bool depth_twin_failed;
    // The desktop texture was created castable to its list (texture_casts in resource.cpp), so it takes
    // views in each of them (and only in them besides its own). Set before the texture is published.
    bool cast_views;
    // The console mip the desktop texture's first mip is (textures of placed memory only): titles
    // streaming textures view only the mips they have loaded, and the desktop texture holds just those.
    u32 first_mip;
    // The desktop texture in the memory accounting (console_memory_report).
    bool texture_counted;
    u32 texture_index;
    u64 desktop_bytes;
    u64 console_bytes;
    u32 origin_time; // textures': from page_origins_add_texture

    bool placed_view; // made for views of placed memory, never seen by the title (console_placed_texture)
    // A texture whose contents come from title memory (texture_sync_tracks) that GPU copies or resolves wrote
    // since: its desktop texture holds what title memory doesn't, so it is no longer refilled from there (see
    // texture_sync_host_written). Set while recording the first such copy, never cleared.
    volatile bool host_written;
    // The most detailed mip its shader resource views have asked for. Titles streaming textures view only
    // the mips they have loaded: the memory of those before (larger mips, last in console layouts) belongs
    // to other textures, so it takes no tiles (texture_sync).
    volatile u32 view_first_mip; // 0xFFFFFFFF until a view (0 for textures the title made itself)
    u32 validation_flags;        // what the console debug layer checks for it: kept, nothing checks
    // A texture the GPU writes and the CPU reads: its write-backs (hle/d3d12/target_readback.h), or nullptr.
    struct TargetReadback* volatile readback;
    volatile long cpu_reads; // CpuReads: whether the CPU reads it at its own address, without a Map
    // Mirrored texture_sync state for lock-free placed-texture fast path (texture_sync.cpp).
    u64 sync_size;
    volatile long sync_state;
    volatile u64 fill_pass; // the upload pass that last took it (see texture_sync_fill_point)
    // Live descriptor-slot references across all ViewRecords keeping this placed_view resource.
    // Zero while the resource lingers only in ViewRecord grace periods (texture_sync.cpp).
    volatile long view_slot_refs;
    u32 swizzle;                  // cached placed_target_swizzle(desc) for non-buffer resources
    bool sync_tracks;             // cached texture_sync_tracks(desc), immutable after creation
    bool loses_uav;               // cached console_texture_loses_uav(desc), immutable after creation
    struct SyncEntry* sync_entry; // owned under g_sync.lock (texture_sync.cpp)
    ConsoleResource* placed_next; // intrusive hash chain under g_placed.lock (resource.cpp)
    bool placed_listed;           // in that table: textures of placed views, and the title's sampled textures
    // Canonical title-owned texture whose desktop resource, texture_sync entry and ViewRecords this
    // identical placed read-only resource shares (holding one COM reference; nullptr if canonical).
    ConsoleResource* shared_backing;
    // Lock-free seqlock cache for buffer desktop translations (console_resource_desktop).
    volatile u32 buf_cache_seq; // odd while writing, even (non-zero) when published
    ID3D12Resource* buf_cache_res;
    u64 buf_cache_offset;
    u64 buf_cache_gpu_va; // buf_cache_res->GetGPUVirtualAddress()
    u32 buf_cache_map_epoch;
    u32 buf_cache_win_gen;
    u32 buf_cache_demote_gen;
    bool buf_cache_writable;
    bool buf_cache_page_table;
    bool buf_cache_leased; // buf_cache_res is a private window buffer whose lease the cache owns
    bool pt_pinned;        // buffer holds one view_refs pin over [gpu_address, desc.Width) until destroy
};

inline ConsoleResource* console_resource_backing(ConsoleResource* r) {
    return r && r->shared_backing ? r->shared_backing : r;
}

inline const ConsoleResource* console_resource_backing(const ConsoleResource* r) {
    return r && r->shared_backing ? r->shared_backing : r;
}

void console_resource_init();
// Acquires a retired, unmapped reserved desktop texture matching `desc` (in D3D12_BARRIER_LAYOUT_COMMON)
// from the recycle pool, or nullptr if none is ready. Lock order: g_sync.lock, then pool drain gate, then
// pool lock.
ID3D12Resource* console_reserved_texture_acquire(const D3D12_RESOURCE_DESC& desc);
// Hands an unmapped texture_sync or compaction-clone reserved desktop texture to the recycle pool (takes
// ownership of one reference; `point` gates reuse and must cover the tile unmaps and every numbered
// submission that referenced the texture). Lock order: g_sync.lock, then pool drain gate, then pool lock.
void console_reserved_texture_retire(ID3D12Resource* texture, const GpuRetirePoint& point);

// CPU access to a texture's memory in the console layout (resource_cpu.cpp): the WriteToSubresource and
// ReadFromSubresource entries.
HRESULT WINAPI console_resource_write_to_subresource(ConsoleResource* self, UINT subresource,
                                                     const D3D12_BOX* box, const void* data, UINT row_pitch,
                                                     UINT depth_pitch);
HRESULT WINAPI console_resource_read_from_subresource(ConsoleResource* self, void* data, UINT row_pitch,
                                                      UINT depth_pitch, UINT subresource,
                                                      const D3D12_BOX* box);

HRESULT console_create_placed_resource(ConsoleDevice* device, u64 gpu_address,
                                       const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT initial_layout,
                                       const D3D12_CLEAR_VALUE* clear, REFIID iid, void** out);

D3D12_RESOURCE_DESC1 console_desc1_from_desc(const D3D12_RESOURCE_DESC& desc);

// Memory a resource takes when the title places it.
D3D12_RESOURCE_ALLOCATION_INFO console_resource_allocation_info(const D3D12_RESOURCE_DESC1& desc);

// A committed resource: the runtime allocates its memory, like the console runtime, through
// XMemAlloc.
HRESULT console_create_committed_resource(ConsoleDevice* device, const D3D12_HEAP_PROPERTIES* heap,
                                          D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC1* desc,
                                          D3D12_BARRIER_LAYOUT initial_layout, const D3D12_CLEAR_VALUE* clear,
                                          REFIID iid, void** out);

// The version-0 description of a resource (the console API hands out both).
D3D12_RESOURCE_DESC console_desc0_from_desc1(const D3D12_RESOURCE_DESC1& desc);

// A heap: title memory the runtime allocates for placed resources (heap.cpp).
struct ConsoleHeap {
    ConsoleObjectHeader header;

    D3D12_HEAP_DESC desc; // size and alignment as allocated
    void* memory;
    u64 attributes; // of the allocation (xmem)
};

void console_heap_init();
HRESULT console_create_heap(ConsoleDevice* device, const D3D12_HEAP_DESC* desc, REFIID iid, void** out);
// A resource placed in a heap: a resource at the heap's address plus `offset`.
HRESULT console_create_heap_resource(ConsoleDevice* device, ConsoleHeap* heap, u64 offset,
                                     const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT layout,
                                     const D3D12_CLEAR_VALUE* clear, REFIID iid, void** out);

// A command list created closed, without an allocator: the title's first Reset gives it one.
HRESULT console_create_closed_command_list(ConsoleDevice* device, D3D12_COMMAND_LIST_TYPE type, REFIID iid,
                                           void** out);

// Titles also describe textures by a description and an address alone, in views of placed memory
// (the console runtime only writes the hardware descriptor). Such a texture gets a resource of ours,
// shared by every view of the same memory and description, which the descriptor slots holding those
// views keep alive (console_descriptor_keep). Returns it with a reference for the caller; its
// contents are uploaded from the memory again, as a view is made once the memory holds them.
// A view that describes a live render target, depth or UAV texture of the title's at that address, read
// in console format `view_format`, gets that texture instead (see placed_targets.h): its contents are
// what the GPU wrote, and its layouts follow the title's barriers on it. So does a view that describes a
// texture of the title's there that GPU copies wrote (texture_sync_host_written_at). Tell them apart by
// placed_view.
ConsoleResource* console_placed_texture(u64 gpu_address, const D3D12_RESOURCE_DESC1& desc, u32 first_mip,
                                        DXGI_FORMAT view_format);

// Textures of placed memory at the address of `written`, a texture of the title's whose contents come from
// title memory, that a copy into `written` can be replayed into (placed_copy_compatible), their desktop
// textures created: at most `capacity` of them into `out`, each with a reference for the caller. Returns how
// many.
u32 console_placed_copy_targets(const ConsoleResource* written, ConsoleResource** out, u32 capacity);

// Whether the desktop texture of `resource` takes a view in desktop format `view`: always unless it was
// created with castable formats (cast_views), whose list then bounds its views. A refused view is counted
// and logged once (console_memory_report); call after its desktop texture exists.
bool console_texture_view_listed(const ConsoleResource* resource, DXGI_FORMAT view);

// The desktop resource backing `resource` (created on first use) and the offset of the title
// resource's first byte in it; `access` says whether the GPU work at hand may write a buffer. nullptr
// if it can't be created. A buffer's translation is bounded to the buffer (see gpu_translate): work
// recorded with the result reaches its bytes only, never title memory past them.
ID3D12Resource* console_resource_desktop(ConsoleResource* resource, u64* offset, GpuAccess access,
                                         bool reads_window = false);
// Lock-free seqlock lookup of a permanent (non-private-window) cached desktop buffer backing `resource`.
// Returns false on cache miss, private-window lease, stale epoch/generation, or insufficient access.
bool console_resource_buffer_cached(const ConsoleResource* resource, GpuAccess access,
                                    ID3D12Resource** out_res, u64* out_offset, u64* out_gpu_va,
                                    bool* out_page_table);

// Logs the memory desktop textures take, by what they back, next to the adapter's memory budget and
// the title's memory. console_memory_check logs it when what they take (with reserved textures' tiles)
// reaches each new 256 MiB high, or after one couldn't be created for lack of memory. Both take the
// texture and texture sync locks: call them with neither held.
void console_memory_report(const char* why);
void console_memory_check();
// Throttled DXGI sample before submission, outside queue and page-table locks.
void console_memory_relief();

// The texture can't keep UAV access on desktop (depth textures that are also UAVs on the console).
bool console_texture_loses_uav(const D3D12_RESOURCE_DESC1& desc);

// The colour twin of a depth texture with UAV access (hle/d3d12/depth_twins.h), made on the first call;
// nullptr for every other texture, and for depth textures that get none (depth-stencil and multisampled
// ones, logged once per format). Call while the title holds the resource or a view of it.
ID3D12Resource* console_depth_twin(ConsoleResource* resource);

// Translates title GPU addresses [address, address + size) to the desktop GPU address of the same
// memory (see gpu_translate).
bool console_translate_gpu_address(u64 address, u64 size, GpuAccess access, u64* desktop_address,
                                   bool route_pin = false);

// The same through a window over title memory: GPU writes there are seen by the CPU right away (see
// gpu_window_translate). For values the CPU polls.
bool console_translate_coherent(u64 address, u64 size, u64* desktop_address);

struct HeapSlotLock;

// A descriptor heap. Console descriptors live in title memory and handles are plain addresses into
// it (CPU and GPU handles alike), which title code steps through with the console descriptor sizes.
// RTV/DSV heaps keep a CPU-only desktop heap (`cpu`); CBV_SRV_UAV and SAMPLER heaps back their views in
// shared view-record tables and mirror directly into `visible` (and `shadow` for resource heaps).
struct ConsoleDescriptorHeap {
    ConsoleObjectHeader header;

    D3D12_DESCRIPTOR_HEAP_DESC desc;
    u8* memory;
    u32 stride;
    // Shader-visible heaps are capped on desktop: when the console heap is larger, its first
    // `identity_count` slots keep their index in the shader-visible heap, and tables past them are
    // copied into a ring above them when used.
    u32 visible_count; // shader-visible desktop slots
    u32 identity_count;
    u32 scalar_count;
    volatile LONG64* scalar_windows; // immutable PT window keys, published after descriptor creation
    u32 relocation_first; // the ring: [relocation_first, relocation_first + relocation_count)
    u32 relocation_count;
    // The ring goes to command allocators in blocks of RELOCATION_BLOCK slots, which they own until they
    // are reset (see console_descriptor_place): a bit per block, set while owned.
    SRWLOCK relocation_lock;
    u64* relocation_owned;
    u32 relocation_blocks;
    u32 relocation_next; // where searches for free blocks start (they go round the ring)
    u32 relocation_owned_count;
    u32 relocation_high; // the most blocks owned at once
    D3D12_DESCRIPTOR_HEAP_TYPE desktop_type;
    ID3D12DescriptorHeap* cpu;     // CPU-only descriptors (RTV/DSV heaps; nullptr for CBV_SRV_UAV/SAMPLER)
    ID3D12DescriptorHeap* visible; // shader-visible descriptors, or nullptr
    u32 desktop_stride;
    u64 cpu_start;
    u64 visible_cpu_start;
    u64 visible_gpu_start;
    // Shader-visible heaps: per shader-visible slot, what a mirror last wrote there (a constant buffer
    // descriptor the title wrote itself, a buffer view, a view record's view, or the null view of a slot
    // holding no descriptor we know: records SEEN_DATA, address a fingerprint of its bytes), so mirroring
    // the slot again with the same view does nothing (see console_descriptor_mirror).
    struct NativeView {
        u64 address;
        u64 records;
        u64 tail[2];    // cached console slot bytes [16..31]; avoids redundant WC shadow_cpu writes
        u32 generation; // gpu_window_generation() for native CBV, 1 for record/data, 0 if invalidated
        u32 epoch;      // ViewRecords::epoch when view_records_use() last touched this record
    }* native;
    // Per slot, the view record (see console_view_record) the slot holds a reference to: the view made
    // in it or copied into it through the API, 0 for none. Allocated with the first one.
    volatile u64* records;
    // Per shader-visible slot, the view record whose view the desktop slot shows, holding a reference: 0
    // for none. Programs reach slots without tables (bindless), so a view a slot shows must outlive every
    // copy that named it, as console descriptors keep their memory reachable for as long as they sit in a
    // heap. Allocated with the first one.
    volatile u64* shown;
    // Striped locks serializing shader-visible slot updates (visible, shown, native, shadow_cpu) per
    // 512-slot desktop stripe. Non-null whenever `visible != nullptr`.
    HeapSlotLock* slot_locks;
    // Shader-visible resource heaps: the descriptor shadow translated shaders read descriptor bits
    // and view kinds from (see translate.h), a record per shader-visible slot, written with the slot.
    // In system memory (an upload heap, persistently mapped): reads are few and cached.
    ID3D12Resource* shadow;
    u8* shadow_cpu;
    u64 shadow_gpu;
    // Shader-visible resource heaps: programs reach slots without tables too (indices from their data),
    // and titles write slots by plain memory as well as through the API. The same-index part is
    // write-watched in chunks (see console_descriptor_sync_written): a bit per chunk the title wrote since
    // its last mirror.
    volatile s64* written;
    volatile u32* stripe_gen; // gpu_window_generation() when each 512-slot identity stripe was last fully
                              // mirrored (0: dirty)
    u32 watch_chunks;
    u32 stripe_count;
    volatile long written_pending;
    // Writable host-alias page cache for watched identity slots (see console_descriptor_write_bytes):
    // avoids triggering HEAP_WATCH_CLIENT write-watch VEH faults when views.cpp writes console slots
    // that it immediately publishes, while keeping title-direct writes to `memory` watched.
    u64 writable_page_base;
    u8* volatile* writable_pages;
    u32 writable_page_count;
    volatile long writable_generation; // counts mapping changes over the heap: a page resolved across
                                       // one isn't kept
};

// Where a console descriptor handle points.
struct DescriptorSlot {
    D3D12_DESCRIPTOR_HEAP_TYPE type; // desktop heap type
    u32 desktop_stride;
    D3D12_CPU_DESCRIPTOR_HANDLE cpu;         // CPU-only descriptor (RTV/DSV heaps; 0 for CBV_SRV_UAV/SAMPLER)
    D3D12_CPU_DESCRIPTOR_HANDLE visible_cpu; // shader-visible copy at the same index, 0 if none
    D3D12_GPU_DESCRIPTOR_HANDLE visible_gpu;
    u8* console; // the console slot
    ConsoleDescriptorHeap* heap;
    u32 index;
};

void console_descriptor_heap_init();

// Mirrors again the chunks of shader-visible slots the title wrote by memory since the last call (see
// ConsoleDescriptorHeap::written): before each submission, as programs read the heap when they run.
void console_descriptor_sync_written();

// On console a texture's contents are there once written, so titles switch a descriptor to a new texture
// while the GPU still runs work reading that slot: it finds the old view or the new one, both good. Here the
// new one is good only once the texture's upload ran, so until then the slot keeps showing the old view. Work
// submitted since needs the new one: this has `queue` wait until the views of the uploads submitted so far
// show. A null queue publishes the batch without waiting (copy-only submission).
void console_descriptor_follow_fills(ID3D12CommandQueue* queue);
// Whether views wait for textures since the last console_descriptor_follow_fills.
bool console_descriptor_fills_waiting();

// Brings console slots [first, first + count), which the title may have written or copied itself,
// to shader-visible desktop slots from `desktop_first`: the same index or a relocation.
void console_descriptor_mirror(ConsoleDescriptorHeap* heap, u32 first, u32 count, u32 desktop_first);

// Mirrors a command list's noted descriptor tables together, sharing copy/show/window batches per heap.
void console_descriptor_mirror_tables(const ListRecording::TableUse* tables, u32 count);
// Pre-mirrors the relocated tables (desktop_first != first) of a closed list (see mirror_ahead.cpp);
// submission still runs console_descriptor_mirror_tables to pick up any post-Close descriptor writes.
void console_descriptor_mirror_relocated_tables(const ListRecording::TableUse* tables, u32 count);

// Mirroring closed lists' relocated tables on workers (mirror_ahead.cpp).
void console_mirror_ahead_init();
// The list was closed: its relocated tables are mirrored, on a worker if possible.
void console_mirror_ahead(ConsoleCommandList* list);
// Before a submission mirrors the recording's tables: no worker mirrors them from here on.
void console_mirror_ahead_finish(ListRecording* work);
// Waits until no worker needs the allocator's relocated tables any more.
void console_mirror_ahead_wait_allocator(ConsoleCommandAllocator* allocator);

// Where a table of `count` console slots from `first` is visible to shaders: the same index if the
// heap shows it there, else room in the relocation ring (to be mirrored into) that `allocator`, the
// recording's, owns until it is reset. ~0u if neither.
u32 console_descriptor_place(ConsoleDescriptorHeap* heap, ConsoleCommandAllocator* allocator, u32 first,
                             u32 count);
// Gives back the relocation ring space an allocator owns (it is being reset or destroyed).
void console_allocator_release_relocations(ConsoleCommandAllocator* allocator);

// The descriptor shadow (shader/translate.h) of a desktop resource heap with `visible_count` slots: its
// buffer, where its records are for good and their GPU address. Null (logged) without memory.
ID3D12Resource* console_create_shadow(u32 visible_count, u8** mapped, u64* gpu);

HRESULT console_create_descriptor_heap(ConsoleDevice* device, const D3D12_DESCRIPTOR_HEAP_DESC* desc,
                                       REFIID iid, void** out);

// What console slot `slot` of resource heap `heap` views, for diagnostics (frame dumps): the title GPU
// address of the viewed resource or buffer range, and a letter for the view's kind ('t' texture, 'u'
// unordered access texture, 'b' buffer view, 'w' unordered access buffer view, 'c' constant buffer the title
// wrote). False for empty slots, null views, samplers and slots holding data.
bool console_descriptor_target(const ConsoleDescriptorHeap* heap, u32 slot, u64* address, char* kind);

// The live heap holding a console CPU or GPU handle, or nullptr.
ConsoleDescriptorHeap* console_descriptor_heap(u64 handle);

// Finds where `count` descriptors starting at a console CPU or GPU handle live. False (logged) if
// they are not all inside one live heap and within what its desktop mirror holds.
bool console_descriptor_slots(u64 handle, u32 count, DescriptorSlot* out);
// Same as console_descriptor_slots, checking a caller-cached live `hint` heap first (valid within one
// API call such as CopyDescriptors) to avoid repeated snapshot atomic barriers and binary searches.
bool console_descriptor_slots_hint(u64 handle, u32 count, ConsoleDescriptorHeap* hint, DescriptorSlot* out);

// Resolves a CPU-only desktop descriptor handle for a single slot: RTV/DSV use slot.cpu; CBV_SRV_UAV and
// SAMPLER resolve their live view record's CPU descriptor (for ClearUnorderedAccessView* without keeping
// redundant copies in heap->cpu).
void console_descriptor_cpu_handle(const DescriptorSlot& slot, D3D12_CPU_DESCRIPTOR_HANDLE* out);

// After copying `count` descriptors (console bytes and view records updated), updates the shader-visible
// copy and the descriptor shadow from view records / native CBV bytes without mirroring through slot.cpu.
void console_descriptor_publish(const DescriptorSlot& slot, u32 count);

// Writes `bytes` from `src` to `console_dest` inside `heap`, routing watched identity slots through
// their unwatched writable host alias so API descriptor writes do not trip HEAP write watches.
void console_descriptor_write_bytes(ConsoleDescriptorHeap* heap, u8* console_dest, const void* src,
                                    usize bytes);

// Overlap-safe copy of `count` console descriptors from `src` to `dest` without tripping HEAP write watches.
void console_descriptor_copy_bytes(const DescriptorSlot& dest, const DescriptorSlot& src, u32 count);

// Unified record-backed view write (SRV/UAV/Sampler): reuses the slot's existing record lock-free on key
// match or acquires/creates the view record, writes the console marker via writable alias, updates
// heap->records, and updates slot.visible_cpu/shadow/native without mirroring into slot.cpu.
void console_descriptor_write_record(const DescriptorSlot& slot, const ViewKey& key);

// Unified CBV write: writes the native console CBV via writable alias, drops any prior record, and updates
// slot.visible_cpu/shadow/native directly without mirroring into slot.cpu or double-translating.
void console_descriptor_write_cbv(const DescriptorSlot& slot, u64 cbv_addr, u64 cbv_size,
                                  u64 native_addr, u64 native_records);

// Unified raw/structured buffer view write: writes the native 16-byte buffer descriptor via writable alias,
// drops any prior record, and updates slot.visible_cpu/shadow/native directly without using ViewRecords.
void console_descriptor_write_native_buffer(const DescriptorSlot& slot, u64 q0, u64 q1,
                                            const GpuAddress* pretranslated = nullptr,
                                            u32 pretranslated_gen = 0,
                                            bool pretranslated_is_pt = false);

// Before publishing `count` descriptors copied from `src` to `dest` (console slots already copied): the
// copies take references to the records their markers name (skipping refcount churn on same-record slots),
// without copying into dest.cpu.
void console_descriptor_copy_records(const DescriptorSlot& dest, const DescriptorSlot& src, u32 count);

// Fused single-slot descriptor copy (CBV_SRV_UAV / SAMPLER): copies console bytes (skipping identical
// writes), updates heap->records, and publishes to shader-visible/shadow/native in one pass without
// re-reading or re-decoding the slot.
void console_descriptor_copy_single(const DescriptorSlot& dest, const DescriptorSlot& src);

// Ages view records (frees those nothing used for a while); cheap when there is nothing to do. Called
// with each submission, with no lock held.
void console_descriptor_tick();

struct ConsoleQueryHeap {
    ConsoleObjectHeader header;

    D3D12_QUERY_HEAP_DESC desc; // as the title asked for it
    ID3D12QueryHeap* desktop;
    // Occlusion heaps: a bit per query, set while a skipped draw tainted it (console_visible_query_result).
    // Begin clears it, resolves read it. Set from any recording thread (interlocked).
    volatile long* tainted;
};

// A command signature: the layout of indirect arguments. Console layouts can include arguments
// desktop D3D12 has no equivalent for (descriptor tables, pipeline states, padding), so the
// description is kept and turned into desktop commands when indirect work is translated.
enum IndirectWork : u8 {
    INDIRECT_NONE, // no desktop equivalent: skipped
    INDIRECT_DRAW,
    INDIRECT_DRAW_INDEXED,
    INDIRECT_DISPATCH,
    INDIRECT_DISPATCH_MESH,
};

struct ConsoleCommandSignature {
    ConsoleObjectHeader header;

    u32 byte_stride;
    u32 argument_count;
    D3D12_INDIRECT_ARGUMENT_DESC* arguments;
    void* root_signature; // console root signature (referenced), or nullptr
    // Signatures of one draw, dispatch or mesh dispatch, whose records desktop D3D12 reads as they are:
    // the desktop signature (else nullptr) and the work it does. Records are checked first
    // (gpu/indirect_check.h): the desktop signature reads the checked copies, records packed at their own
    // size, rather than the title's stride.
    ID3D12CommandSignature* desktop;
    IndirectWork work;
};

void console_query_heap_init();
void console_command_signature_init();

HRESULT console_create_query_heap(ConsoleDevice* device, const D3D12_QUERY_HEAP_DESC* desc, REFIID iid,
                                  void** out);
HRESULT console_create_command_signature(ConsoleDevice* device, const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                         void* root_signature, REFIID iid, void** out);

// A root signature. Translated shaders read the console's user data (the root arguments as they lie
// in user SGPRs) from root constants, and root descriptors from root SRVs/UAVs; the desktop
// signature has that layout (see shader/translate.h).
#define ROOT_USER_DATA_SPACE      100 // root constants (b0) and root descriptors (t<n>/u<n>, n = parameter)
#define ROOT_STATIC_SAMPLER_SPACE 102
#define ROOT_MAX_SAMPLER_SETS     3 // stages with inline samplers in one pipeline

struct ConsoleRootSignature {
    ConsoleObjectHeader header;

    const D3D12_ROOT_SIGNATURE_DESC1* desc; // owned by `deserializer`
    ID3D12VersionedRootSignatureDeserializer* deserializer;
    ID3D12RootSignature* desktop;
    ID3DBlob* desktop_blob; // `desktop` serialized, for the pipeline book (gpu/pipeline_book.h)
    u8 constant_offset[ROOT_MAX_PARAMETERS]; // root constants: where each parameter's values start

    ConsoleRootLayout layout;                  // for shader translation
    u8 user_dwords;                            // user data dwords in the desktop root constants
    bool user_memory;                          // they are in memory instead, bound as a root CBV
    u8 user_sgpr[ROOT_MAX_PARAMETERS];         // each parameter's first user SGPR, for graphics
    u8 compute_shift;                          // how many SGPRs lower it is for compute
    s8 desktop_parameter[ROOT_MAX_PARAMETERS]; // root descriptors: their desktop root parameter
    u32 table_extent[ROOT_MAX_PARAMETERS];     // declared descriptor count for each table parameter
    u64 table_param_mask;                      // bit i set if parameter i is a descriptor table
    s8 shadow_parameter;                       // the descriptor shadow's root SRV, or -1 (no room)
    s8 directory_parameter;                    // the address directory's root SRV, or -1
    s8 misses_parameter;                       // the directory's miss record's root UAV, or -1

    // Desktop signatures that also carry pipelines' inline samplers: one per distinct set of sampler
    // sets, found by hash and told apart by the sets themselves (kept flattened, see
    // console_root_signature_desktop). Grows as pipelines bring new sets.
    SRWLOCK variant_lock;
    u32 variant_count;
    u32 variant_capacity;
    struct SignatureVariant {
        u64 key;
        u8* sets;
        u32 sets_size;
        ID3D12RootSignature* desktop;
        ID3DBlob* blob; // serialized
    }* variants;
};

// Programs' inline samplers, for the stage that sees them.
struct SamplerSet {
    const InlineSampler* samplers;
    u32 count;
    D3D12_SHADER_VISIBILITY visibility;
};

// The desktop signature for pipelines whose programs have these inline samplers: the translated signature
// itself without any. Nullptr (logged) if it can't be made. `serialized`, if given, gets its serialized form
// (owned by `rs`).
ID3D12RootSignature* console_root_signature_desktop(ConsoleRootSignature* rs, const SamplerSet* sets,
                                                    u32 set_count, ID3DBlob** serialized = nullptr);

void console_root_signature_init();

HRESULT console_create_root_signature(ConsoleDevice* device, const void* blob, usize size, REFIID iid,
                                      void** out);

// Serialized console pipelines as titles hand them to DeserializeGraphicsPipelineStateX and
// DeserializeComputePipelineStateX: the root signature, the packet (registers), pipeline metadata,
// then per stage the GPU code and its (debugging) metadata. Graphics pipelines list the hardware
// stages pixel, vertex, geometry, export, hull, local and fetch; compute pipelines only compute.
struct ConsoleSerializedShader {
    const void* code;
    usize code_size;
    const void* metadata;
    usize metadata_size;
};

enum ConsoleHardwareStage : u32 {
    HW_STAGE_PS,
    HW_STAGE_VS,
    HW_STAGE_GS,
    HW_STAGE_ES,
    HW_STAGE_HS,
    HW_STAGE_LS,
    HW_STAGE_FS,
    HW_STAGE_COUNT,
};

struct ConsoleSerializedPipeline {
    void* root_signature;
    const void* packet;
    usize packet_size;
    const void* metadata;
    usize metadata_size;
    ConsoleSerializedShader stages[HW_STAGE_COUNT]; // compute: stages[0] is the compute shader
};

struct ShaderProgram;

// PipelineVariant and its store are in gpu/graphics_pipeline.h (included above).

#define PIPELINE_PROGRAMS 3

// A pipeline state: the console's packet for it (public; title code copies it into command lists)
// and its translation: shader programs, fixed-function state and desktop pipelines, made when a
// draw first uses a set of output formats (draws wait for them), or ahead of it where the formats
// were drawn with before.
struct ConsolePipelineState {
    ConsoleObjectHeader header;
    u32 packet[8];

    ConsoleRootSignature* root_signature; // referenced, or nullptr
    bool compute;
    bool mesh;                  // graphics: a mesh pipeline (programs: mesh, pixel); drawn by DispatchMesh
    bool translated;            // programs were requested (otherwise draws with it are skipped)
    // Graphics: vertex, pixel (may be null), geometry (null without one); compute: compute.
    ShaderProgram* programs[PIPELINE_PROGRAMS];
    // Graphics pipelines: normalized fixed-function state interned (pipeline_fixed_intern), one
    // reference held here and released when this pipeline state is destroyed; nullptr for compute
    // or untranslated pipelines.
    const PipelineFixedState* fixed;
    u16 ps_integer_targets; // the pixel program's target number types (ShaderInfo::ps_integer_targets)
    // The pixel program translated for per-pixel quad sample masks (ShaderInfo::ps_quad_mask), asked for
    // by a recorded variant or the first draw: published before quad_asked.
    ShaderProgram* quad_program;
    volatile long quad_asked;

    // Pipelines with the same programs and fixed-function state share it: what desktop pipelines
    // drawn with are remembered by (0: not translated).
    u64 identity;
    // An equal pipeline (same identity and root signature) created earlier and still alive, whose
    // desktop pipelines this one uses (referenced); or nullptr, and this one is listed for later ones.
    ConsolePipelineState* twin;
    ConsolePipelineState* next_listed; // in the list of pipelines later ones can be twins of
    bool listed;
    // Graphics pipelines without a twin, in creation order, and the formats each was created for.
    ConsolePipelineState* created_before;
    ConsolePipelineState* created_after;
    PipelineOutputs created_for;
    u64 created_us;                    // shader_wait_now_us() at creation, for the log of long waits
    volatile long dispatch_remembered; // compute: dispatched, and remembered for later runs
    volatile long dispatch_book_noted; // compute: BOOK_DISPATCHED noted in the pipeline book
    u64 book_signature; // compute: its desktop root signature in the pipeline book (set before READY)

    SRWLOCK lock; // first quad_program ask (quad_asked); variant adds are serialized by the store
    // Variants are allocated lazily on the first add (1 slot for compute, PIPELINE_MAX_VARIANTS for
    // graphics) and published before the store count increments: draws find theirs without locking.
    PipelineVariantStore variant_store;
    volatile long skip_reported; // why its draws are skipped was logged
    volatile long oom_reported; // the driver ran out of memory making one of its variants (logged once)
};

void console_pipeline_state_init();

// Parts of a translated program's ShaderInfo, and the fixed state's vertex elements, from what a pipeline is
// described with.
void console_input_elements(const D3D12_INPUT_LAYOUT_DESC& layout, PipelineFixedState* fixed);
void console_fetch_layout(const D3D12_INPUT_LAYOUT_DESC& layout, const ConsoleContainerShader& vs,
                          ShaderInfo* info);
u16 console_integer_targets(const D3D12_RT_FORMAT_ARRAY& targets);
void console_compute_launch(const ConsoleContainerShader& cs, ShaderInfo* info);
u32 console_pixel_depth_control(u32 db_shader_control, const D3D12_BLEND_DESC& blend);

HRESULT console_create_graphics_pipeline_state(ConsoleDevice* device,
                                               const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc, REFIID iid,
                                               void** out);
HRESULT console_create_pipeline_state(ConsoleDevice* device, const D3D12_PIPELINE_STATE_STREAM_DESC* desc,
                                      REFIID iid, void** out);
HRESULT console_create_compute_pipeline_state(ConsoleDevice* device,
                                              const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID iid,
                                              void** out);
// Derived pipelines: a copy of `source` with some fixed-function state changed by `descs` (the
// console's derived state descriptions, `count` of them).
HRESULT console_derive_pipeline_state(ConsoleDevice* device, void* source, u32 count, const void* descs,
                                      REFIID iid, void** out);
HRESULT console_deserialize_pipeline_state(ConsoleDevice* device, bool compute,
                                           const ConsoleSerializedPipeline* serialized, REFIID iid,
                                           void** out);

// Whether draws with `pso` under a per-pixel quad sample mask can have its quad mask variant
// (PipelineOutputs::quad_mask): it has a pixel program, which can be translated for them (asked for here,
// once). False (logged once) otherwise: such draws keep every pixel any of the quad's masks keeps.
bool console_pipeline_quad_mask_usable(ConsolePipelineState* pso);

// Recording threads wait for the exact programs and output variant. Null means unavailable, not pending.
ID3D12PipelineState* console_pipeline_desktop(ConsolePipelineState* pso, const PipelineOutputs* outputs,
                                              ID3D12RootSignature** signature);
// Whether any program of `pso` (for `quad_mask` when drawing) may write GPU memory.
// Returns true conservatively if the pipeline is untranslated or any program is not yet ready.
bool console_pipeline_writes_memory(const ConsolePipelineState* pso, bool quad_mask);
// Logs, once per pipeline, why draws with it are skipped.
void console_pipeline_report_skip(ConsolePipelineState* pso, bool graphics);

// For compute dispatches a queue can hold back until their pipeline is made (deferred_dispatch.h): the
// desktop pipeline if it is made, else the variant being made, urgently, without waiting for the driver
// (the programs are waited for: their translation is short, and what the dispatch's user data covers
// depends on them). The workers count the variant as a stall of the title until it is made, and its end
// wakes the queues (console_queues_wake).
enum PipelineAvailability : u32 {
    PIPELINE_MADE,        // `desktop` and `signature` are set
    PIPELINE_BUILDING,    // `variant` is being made
    PIPELINE_UNAVAILABLE, // it can't be made (console_pipeline_report_skip says why)
};
struct PipelineRequest {
    ConsolePipelineState* pso; // the pipeline `variant` belongs to: the one asked for, or its twin
    PipelineVariant* variant;
    ID3D12PipelineState* desktop;
    ID3D12RootSignature* signature;
};
PipelineAvailability console_pipeline_request(ConsolePipelineState* pso, PipelineRequest* out);
// A deferred dispatch of `pso` waiting for variant `v` is at the front of a queue's held-back work: its
// compile goes before all others, on a thread of its own if no job took it on yet.
void console_pipeline_front(ConsolePipelineState* pso, PipelineVariant* v);
// A dispatch held back for `variant` of `pso` was recorded with it: remembered for later runs like a
// dispatch that found it made.
void console_pipeline_dispatched(ConsolePipelineState* pso, const PipelineVariant* variant);
// A queue held work back for `pso`'s pipeline to be made from `since_us` until `until_us`
// (shader_wait_now_us): logged if that is worth knowing.
void console_pipeline_report_hold(const ConsolePipelineState* pso, u64 since_us, u64 until_us);

// Queues holding work back look again at what it waits for (command_queue.cpp): a pipeline it waits for
// is made.
void console_queues_wake();
// Non-blocking diagnostic dump of console command queue backlogs (for fatal crash logs).
void console_queues_dump();

// Page pools (page_pool.cpp): title memory registered as a source of GPU page mapping copies.
HRESULT console_register_page_pool(u64 address, u32 page_count, u32 flags, HANDLE* handle);
HRESULT console_unregister_page_pool(HANDLE handle);

// GPU page mapping copies: destination ranges get frames of a page pool (by page index), one page
// repeated, no pages, or are skipped. Pages are 64 KiB, or 2 MiB with PAGE_MAPPING_FLAG_2MB_PAGES.
enum ConsolePageRangeType : u32 {
    PAGE_RANGE_INCREMENTING = 0,
    PAGE_RANGE_CONSTANT = 1,
    PAGE_RANGE_NULL = 2,
    PAGE_RANGE_SKIP = 3,
};
struct ConsolePageRange {
    ConsolePageRangeType type;
    u32 first_page; // in the pool
    u32 page_count;
};
struct ConsolePageBatch {
    u64 destination;
    u32 range_count;
    const ConsolePageRange* ranges;
};
#define PAGE_MAPPING_FLAG_2MB_PAGES 0x2
HRESULT console_copy_page_mappings(u32 batch_count, const ConsolePageBatch* batches, u64 pool, u32 pool_pages,
                                   u32 flags);
