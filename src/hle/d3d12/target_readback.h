#pragma once

#include <windows.h>
#include <d3d12.h>

#include "common/types.h"

struct ConsoleResource;

// CPU reads of textures the GPU writes.
//
// On console a texture's memory is the title's: what a pass renders or stores through unordered access is
// there for the CPU to read once the GPU is done (titles read small results back that way, through Map,
// without waiting: last frame's value is good enough). Here GPU writes go to the desktop texture, and title
// memory keeps what it held. A texture the title maps is registered (target_readback_register); from then
// on, every title barrier that ends a pass writing its mip 0 (it leaves a render target, depth write or
// unordered access layout for one that doesn't) is followed, in the same list, by a pass writing the
// texture's elements back into title memory where the console layout puts them (gpu_retile). The CPU then
// reads them there, as on console, through the page tables' copy-back of GPU-written memory.
//
// Formats with 32-bit channels (R32, R32G32, R32G32B32A32 as floats or unsigned integers) are written back:
// their bits move as they are. Others are named once and left as they are. Each registration holds one
// descriptor in a heap of our own until the resource goes (target_readback_forget), and its slot is handed
// out again only once no queue can still read it.

// Registers `r` (a texture whose flags allow GPU writes) for write-backs. Once per resource; called by Map.
void target_readback_register(ConsoleResource* r);
// The resource is going: its registration ends.
void target_readback_forget(ConsoleResource* r);

// Records the write-back of `r` into `list` if it is registered, its desktop texture `texture` being in
// `layout` (after the title's barrier, which stays its layout). True if recorded: the list's root
// signature, pipeline and descriptor heaps were changed, and the caller sets its own again.
bool target_readback_record(ID3D12GraphicsCommandList7* list, const ConsoleResource* r, ID3D12Resource* texture,
                            D3D12_BARRIER_LAYOUT layout);
