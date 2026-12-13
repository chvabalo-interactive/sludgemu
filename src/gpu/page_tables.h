#pragma once

#include "gpu/gpu.h"

// GPU page tables over title memory (see docs/GPU_MEMORY.md).
//
// Title GPU addresses translate to segments: reserved buffers of 4 GiB starting every 2 GiB of title
// address space, whose pages are mapped to tiles of video memory. A tile belongs to the frame of
// physical memory behind the page (every address showing the frame shares it), or to the page itself in
// other graphics memory. Pages get tiles when a translation first reaches them, with the contents of
// title memory; CPU writes to them are uploaded before the next submission; pages GPU work may write are
// taken from the CPU after each submission and copied back when the CPU next touches them (once the work
// handed to the GPU since is done), and from then on uploads of them send only the dwords the CPU changed.
// Pages the title made GPU read-only are never taken: GPU work can't write them. A tile lasts
// while a segment page maps it: once the title maps its frame nowhere the page tables reach, it goes back
// to the pool, its contents first copied back to title memory if GPU work may have written them.

struct GpuAddress {
    // The segment (or window, for coherent access). Both allow unordered access: every view of title
    // buffer memory is an unordered access view (see BufferViewPlan in hle/d3d12/descriptor_shadow.h).
    ID3D12Resource* buffer;
    u64 offset;          // of the translated address within `buffer`
    u64 desktop_address; // desktop GPU address of the same memory
    u64 available;       // bytes from there the same translation reaches (at least the size asked for)
    bool permanent; // true if `buffer` lives for the process (page-table segment or physical chunk window)
};

enum GpuAccess {
    GPU_READ,  // the GPU only reads the memory
    GPU_WRITE, // GPU work may write it
};

void gpu_page_tables_init();

// Translates title GPU addresses [address, address + size). Fails (logged) if the range isn't graphics
// memory or reaches past a segment (accesses of up to 2 GiB always fit). Pages of the range not mapped
// in the title read as zero, as for the console's GPU.
// Ownership: a windowed route's private window carries the caller's own reference (see
// gpu_window.h); Release it if !permanent once consumed. Page-table segment results are permanent.
// `escape_window`: unaudited/raw VA publications (persistent state that cannot hold a window
// reference): the windowed route additionally marks the window escaped atomically (retained until
// mapping change). Tracked root/bundle paths leave it false and consume the lease into the segment.
// `reads_window`: on a GPU_READ translation, CPU-accessible memory that prefers windows is routed to a
// coherent GPU window (as for GPU_WRITE) without marking non-windowable page-table tiles writable.
bool gpu_translate(u64 address, u64 size, GpuAccess access, GpuAddress* out, bool* out_page_table = nullptr,
                   bool escape_window = false, bool reads_window = false);

// Translates an address whose access has no stated size (root descriptors): windows reach the rest of
// their block anyway; through the page tables, the pages up to `reach` bytes on are mapped too, as far as
// the title's range goes.
bool gpu_translate_reach(u64 address, u64 reach, GpuAccess access, GpuAddress* out,
                         bool escape_window = false);

// Before a title submission on `queue`: maps pages translated since the last one and uploads what the
// CPU wrote, on the page tables' own queue, which `queue` then waits for, and takes from the CPU the
// pages GPU work may write. Call right before submitting the title's work.
void gpu_page_tables_submit(ID3D12CommandQueue* queue);
// Same as gpu_page_tables_submit, for callers that already called mem_poll_device_writes() before taking a lock.
void gpu_page_tables_submit_polled(ID3D12CommandQueue* queue);

// The CPU is about to release GPU work waiting on it (a counter store, a fence signal). Titles fill data
// after submitting the work that reads it, so what the CPU wrote before the release reaches the GPU's
// copies first: returns once it has. Call right before signalling the desktop fence.
void gpu_page_tables_release();

// Where the GPU reads [address, address + size) as it is now: through the page tables if they hold any
// of it (GPU work may have written their copy), else through a window over title memory if it is one
// block of it, nothing in it is pending (mem_any_pending) and, for physical memory, its chunk's window
// is already open. False otherwise (the caller reads title memory itself). When `allow_ro_pt` is false,
// read-only (never GPU-written) page-table tiles are skipped in favour of open windows or caller staging.
// For texture uploads.
bool gpu_translate_current(u64 address, u64 size, GpuAddress* out, bool* out_page_table = nullptr,
                           bool allow_ro_pt = true);

// Whether any page of [address, address + size) could have been written by GPU work via page tables
// (PT_ENTRY_WRITABLE / UNIT_WRITABLE) or a GPU window (on this address or an alias of its frames).
bool gpu_page_tables_any_gpu_written(u64 address, u64 size);

// Read-only check whether any page of [address, address + size) has a writable or taken page-table tile
// (without mutating page tables or counting PT_ENTRY_WINDOW).
bool gpu_page_tables_any_writable_tile(u64 address, u64 size);

// Lock-free check whether every page of [address, address + size) is already routed to PT_ENTRY_WINDOW.
bool gpu_page_tables_is_window(u64 address, u64 size);

// Monotonic generation incremented whenever a windowed page range is demoted into page-table tiles.
u32 gpu_page_tables_demote_generation();

// Routes title page `address` (window or tiles, as for any access) so that the address directory has it
// from the next submission on: for pages only translated programs reach (gpu/address_directory.h). False if
// it isn't graphics memory.
bool gpu_page_tables_route(u64 address);

// Hints that unrouted pages of [address, address + size) belong to a GPU-writable buffer so that a read
// view created before the first write view routes CPU-accessible memory to a coherent GPU window instead
// of trapping later writes on VRAM tiles. Allocates no tiles and opens no windows.
void gpu_page_tables_prefer_window(u64 address, u64 size);

// Memory reports.
struct PageTableUsage {
    u64 tiles;       // bytes of tiles the page tables hold
    u64 frame_tiles; // of those, tiles of frames of physical memory
    u64 other_tiles; // and of pages of other graphics memory
    u64 unmapped;    // bytes of tiles nothing maps (going back to title memory; GPU-only memory between maps)
    u64 downloads;   // tiles copied back so far because the CPU touched a page GPU work may have written
    u64 returned;    // tiles copied back so far because nothing mapped them any more
};
void gpu_page_tables_usage(PageTableUsage* out);

// Non-blocking diagnostic dump of GPU page-table submission and fence state (for fatal crash logs).
void gpu_page_tables_dump();
