#pragma once

#include "gpu/gpu.h"
#include "gpu/gpu_ring.h"

// Eager units: pages of title memory the CPU keeps reaching while GPU work writes them (layout of what
// translated programs see in shader/translate.h, SHADER_EAGER_OFFSET).
//
// The page tables serve memory GPU work writes from video memory tiles, and give the CPU a written page
// back by copying its tile back when the CPU reaches it (taking it first: see gpu/page_tables.cpp). Most
// such pages the CPU never touches; a few it reaches all the time, and each of those copies back waits for
// the work that may have written the page. Those become eager: never taken from the CPU, their tiles are
// kept in step both ways on the GPU's timeline instead.
// - GPU writes: translated stores and atomics note the dwords they write in the unit's slot (a bit per
//   dword); before every signal of a queue (which is how the title learns work is done, see
//   hle/d3d12/command_queue.cpp), a flush pass on that queue copies the noted dwords from the tile to title
//   memory, through a window over it, and clears them.
// - CPU writes: watched as for any page with a tile; at the next submission, the page tables' queue syncs
//   the tile and title memory (gpu/shaders/eager.hlsl cs_sync): against a snapshot of what both last
//   agreed on, dwords title memory changed go to the tile and dwords the tile changed to title memory.
// Only memory whose GPU writes all come from translated stores through descriptors can be eager: root views,
// copies, clears and other writes the GPU makes on our behalf note nothing (the page tables keep such pages
// lazy, see gpu_page_tables_tracked_writes).

// Eager units at most at a time: gpu_eager_add hands out slots 1..GPU_EAGER_SLOTS.
#define GPU_EAGER_SLOTS 1536u
// Slots kept free by making idle pages lazy again, so that a page to be made eager finds one at once.
#define GPU_EAGER_SPARE 32u

// Makes the slot table and the passes; once, after gpu_directory_init. Logged and left without on failure
// (no unit is ever made eager then).
void gpu_eager_init();

// Whether units can be made eager.
bool gpu_eager_available();

// No unit is made eager from now on (gpu_eager_add refuses). Returns the title addresses of the pages
// eager now (at most `max`, into `pages`), which the caller makes lazy again; flushes go on for what work
// submitted until then writes.
u32 gpu_eager_stop(u64* pages, u32 max);

// For the page tables, under their lock. Makes the page at title address `page` (64 KiB aligned) eager,
// with its tile at byte `tile_offset` of `tile` and title memory at byte `window_offset` of `window` (both
// buffers allow unordered access; `hold`, if not null, a reference on the window, released once the slot
// is retired). `contents`: what
// title memory holds now (64 KiB, the tile as copied back). `reach`: the 4 KiB parts of the page (a bit
// each) its tile is kept current for; the rest of the tile is stale and never goes to title memory. Work
// already handed to the queues may still write the tile without noting it: once it is done, the page's
// reach is synced. Returns the slot + 1, or 0 when there is none free (the reference is released then).
u32 gpu_eager_add(u64 page, ID3D12Resource* tile, u64 tile_offset, ID3D12Resource* window, u64 window_offset,
                  ID3D12Resource* hold, const void* contents, u16 reach);
// The unit in `slot` is kept current for `reach` from now on (it only grows): syncs the slot asks for on
// its own cover that.
void gpu_eager_reach(u32 slot, u16 reach);
// The unit is lazy again: its entry goes at the next gpu_eager_record, and its slot keeps carrying what work
// submitted until then writes, until that work is done.
void gpu_eager_remove(u32 slot);
// The CPU wrote the 4 KiB parts `parts` of the unit in `slot` since the last flush of the page tables (or
// they joined its reach): they are synced with the next gpu_eager_record (instead of an upload).
void gpu_eager_merge(u32 slot, u16 parts = 0xFFFFu);
// Where fewer than GPU_EAGER_SPARE slots are free: the page of the slot whose last merge (or its taking) is
// the longest ago, at least `idle_ms`, for the caller to make lazy again. 0 where enough slots are free or
// none is idle that long.
u64 gpu_eager_idle_page(u32 idle_ms);

// For the page tables' flush: whether gpu_eager_record has anything to record.
bool gpu_eager_pending();
// Records on the page tables' list (a compute list) what changed in the tables and the merges asked for,
// staged in `staging`. Returns whether it recorded anything.
bool gpu_eager_record(ID3D12GraphicsCommandList* list, GpuRing* staging);

// Records the flush pass on `list` (a direct or compute list, unpredicated, with nothing bound that the
// caller needs afterwards: the pass sets its own descriptor heap, root signature and pipeline): every noted
// dword of every eager unit, from its tile to title memory. Slots made eager after recording (including
// while earlier GPU work on this queue is still in flight) are flushed too: the pass reads the live high
// watermark on the GPU and exits early when idle. Returns whether it recorded anything.
D3D12_BARRIER_SYNC gpu_eager_flush_pre_sync(D3D12_COMMAND_LIST_TYPE list_type);
bool gpu_eager_record_flush(ID3D12GraphicsCommandList7* list,
                            D3D12_COMMAND_LIST_TYPE list_type = D3D12_COMMAND_LIST_TYPE_DIRECT);

// Coalesced byte range queued for cs_mark.
struct EagerMarkRange {
    u64 address;
    u64 bytes;
};

// Maximum byte span of a single cs_mark dispatch.
#define GPU_EAGER_MARK_MAX_BYTES ((u64)65535 * 1024)

// Inserts [address, address + bytes) into `ranges[0..*count-1]`, coalescing overlapping or adjacent
// ranges (including bridging multiple existing ranges) up to GPU_EAGER_MARK_MAX_BYTES. Returns false
// when the range cannot fit without overflowing `capacity` (caller should flush first).
bool gpu_eager_coalesce_mark(EagerMarkRange* ranges, u32* count, u32 capacity, u64 address, u64 bytes);

// Records a batch of cs_mark dispatches behind a single barrier and pipeline bind.
bool gpu_eager_record_mark_batch(ID3D12GraphicsCommandList7* list, D3D12_BARRIER_SYNC producer_sync,
                                 D3D12_BARRIER_ACCESS producer_access, const EagerMarkRange* ranges,
                                 u32 count);

// Records on `list` (direct or compute, unpredicated, nothing bound the caller needs afterwards) a pass
// noting the dwords of [address, address + bytes) of title memory, written by the work recorded just
// before (a copy, a resolve: GPU writes no translated program notes), where they are in eager units.
// False where it recorded nothing: too large a write, which the caller treats as untracked
// (gpu_page_tables_note_untracked).
bool gpu_eager_record_mark(ID3D12GraphicsCommandList7* list, u64 address, u64 bytes);

// Counts for the periodic report.
struct EagerStats {
    u32 live;     // eager units
    u32 added;    // made eager since the last call
    u32 removed;  // made lazy again since the last call
    u32 merges;   // merges recorded since the last call
    u32 flushes;  // flush passes recorded since the last call
};
void gpu_eager_stats(EagerStats* out);
