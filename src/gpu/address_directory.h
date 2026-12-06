#pragma once

#include "gpu/gpu.h"
#include "gpu/gpu_ring.h"

// The GPU address directory: how translated programs read title GPU memory at addresses they compute, or
// through buffer descriptors they only have the dwords of at run time (layout in shader/translate.h).
//
// The page tables (gpu/page_tables.h) decide where the GPU reads each page of title memory: a segment
// mapped to video memory tiles, or a window over title memory. The directory mirrors those decisions page
// by page, as entries naming a raw buffer view of the segment or window and the page's place in it. The
// views sit at the top of every shader-visible resource heap (GPU_DIRECTORY_VIEW_BASE on), the same slots
// in each, so one directory serves every heap.
//
// The page tables hand changes over as they make them and the entries go up on their queue, after the
// mappings and uploads of the same flush, which every title submission waits for. There is one copy of the
// directory: work already running may see an entry change, as console work sees the title remap pages
// under it. That is safe because both copies of a page hold the same contents by then (a page moving from a
// window to a tile is uploaded first), and a changed mapping is the title's to order, as on console. Views
// of buffers no entry names any more are dropped once the GPU is done with the work submitted until then.
//
// A page the directory knows nothing of reads as zeros and is noted in the miss record; the report hands
// the noted pages to the page tables, which route them for later work (so pages only translated programs
// reach are served from their second use on), and logs pages nothing is mapped at.

// The directory's views: the last slots below the desktop limit of a shader-visible resource heap (one
// million slots: tier 3's minimum and every tier's maximum). View 0 is a null view.
#define GPU_DIRECTORY_VIEWS     4096u
#define GPU_DIRECTORY_HEAP_SIZE 1000000u
#define GPU_DIRECTORY_VIEW_BASE (GPU_DIRECTORY_HEAP_SIZE - GPU_DIRECTORY_VIEWS)

// Makes the directory and its miss record; once, with the device. Logged and left without on failure
// (translated programs then read zeros through null views).
void gpu_directory_init();

// Desktop GPU addresses of the directory (root SRV) and the miss record (root UAV), 0 without them.
u64 gpu_directory_address();
u64 gpu_directory_misses_address();

// A shader-visible resource heap of at least GPU_DIRECTORY_HEAP_SIZE slots joins (gets every view written)
// or leaves.
void gpu_directory_add_heap(ID3D12DescriptorHeap* heap);
void gpu_directory_remove_heap(ID3D12DescriptorHeap* heap);

// For the page tables, under their lock. Title page `address` (64 KiB aligned) is read through `buffer` at
// byte `offset` (the page's start, 64 KiB aligned), or nowhere (`buffer` null): the entry changes at the
// next gpu_directory_record. Pages of descriptor heap memory (gpu_directory_add_descriptors) keep theirs.
void gpu_directory_set(u64 address, ID3D12Resource* buffer, u64 offset);

// The `bytes` bytes of a shader-visible resource heap's memory from `address` (64 KiB aligned) whose slots
// keep their index on desktop (so the descriptor shadow holds their console descriptors): translated
// programs read descriptors there from the shadow (SHADER_DIRECTORY_DESCRIPTORS), not the slot markers the
// memory holds. Removed with the heap; its pages then read nothing until the page tables route them again.
void gpu_directory_add_descriptors(u64 address, u64 bytes);
void gpu_directory_remove_descriptors(u64 address);
// Records the upload of the entries changed since the last call on `list`, a list of the page tables'
// queue, staged in `staging`; true if it recorded any.
bool gpu_directory_record(ID3D12GraphicsCommandList* list, GpuRing* staging);
bool gpu_directory_pending();

// Every few seconds (or now, with `force`): records a copy of the miss record on `list` for the CPU to read
// later without waiting, and hands pages noted since the last look to the page tables to route
// (gpu_page_tables_route).
void gpu_directory_report(ID3D12GraphicsCommandList7* list, bool force);
