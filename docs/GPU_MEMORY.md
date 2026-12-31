# GPU memory: windows and page tables

Console titles share one memory between CPU and GPU, and the GPU reaches it through page tables:
an address is a page of 64 KiB anywhere in physical memory, the same frame can sit at several
addresses (titles alias render target memory, move texture pages around, map pools twice), and
memory can be GPU-only. Desktop GPUs have video memory of their own, reached through resources.

This layer gives the GPU two ways to title memory, chosen page by page:

- **Windows** (`gpu/gpu_window.h`): desktop buffers over heaps opened on the title's own pages. The
  GPU reads and writes the CPU's memory in place, coherent with the CPU's caches line by line, as on
  console. Nothing is copied, but a window covers one block of memory: pages that follow each other
  for the title must follow each other in RAM.
- **Page tables** (`gpu/page_tables.h`): reserved buffers whose pages map to tiles of video memory.
  Any layout of frames works (aliases, pools mapped out of order), and the memory needs no RAM, but
  where the CPU uses it too, copies keep the two in step.

## Which pages go where

Memory both CPU and GPU use is windowed: the title's own graphics allocations (one block each),
write-combined memory (what the CPU writes for the GPU to read once) and physical memory something
has written. Memory the CPU can't reach, and physical memory nothing has written yet (render target
memory, buffers the GPU fills), goes to the page tables, as do accesses a window can't serve (frames
mapped out of order). An access is windowed only if all of it is of the first kind. A page keeps its
way once chosen, so every view of it sees the same memory; when the title maps other frames there, it
is chosen again. Lazily committed virtual sections (dynamic sub-allocator pools) are windowed for
reads as well as writes: small read-only views and UAVs share their 64 KiB pages, so tiling the
reads first would trap later writes into copy-backs. Write-combined GPU-local sections the CPU
can access are windowed the same way, backed or not: absence of backing does not prove a page
GPU-only (views share pages, and the CPU may write the section later), so only memory the CPU
cannot reach (and reserve-only GPU-local sections) goes to tiles from the start. A new window
over a lazily-committed GPU-local section covers one shared commit granule (1 MiB; 8 MiB for
coherent lazy sections, 64 MiB otherwise), and opening it verifies the whole extent is committed
after preparing it, falling back to tiles if that commit failed. When such a window over
CPU-accessible memory merges with an existing private window, it widens instead of leaving a
chain of 1 MiB heaps behind: it first absorbs adjacent already-committed slices (stepped a
commit granule at a time, by the same rule for fully committed ranges, at most one 64 MiB
window granule past the merged span, and committing no new pages), then grows geometrically
past the replaced window (doubling up to 64 MiB, then in 16 MiB steps). Neither widening
crosses a page the page tables serve from a tile — the tile may hold GPU-written data newer
than title memory, so the stale host copy must not become the window's answer — and the
geometric widening, the only part that commits new pages, is skipped when the system has no
commit charge to spare for them, where the committed span alone still serves the access.
Unmerged windows stay one granule. A window still requires one contiguous
backing block for the whole access; an access crossing into another memory range is rejected by
the page tables rather than windowed in part.

Frames nothing has written yet have no system memory. A window attempt gives them some only where
the window is wanted whatever they hold: write-combined memory, the small values the CPU polls (see
Coherence), and accesses reaching pages already windowed (one window keeps every earlier view of
those pages coherent). Otherwise an access over such frames is left to the page tables, without
system memory.

## Page tables

Title GPU address space is covered by **segments**: reserved buffers of 4 GiB starting every 2 GiB
(segment *k* covers `[k * 2 GiB, k * 2 GiB + 4 GiB)`). Desktop buffer views can't reach more than
4 GiB into their resource, so a single buffer can't cover a large range; with overlapping segments,
any access of up to 2 GiB starting in granule *k* lies inside segment *k*. Segments are created when
the GPU first reaches their granule, or eagerly when an unordered-access buffer over the granule is
created (the prefer-window hint; the segment is a reserved resource, tiles still allocate on use).

A page the page tables serve is backed by a **tile** of video memory (`gpu/tile_pool.h`) mapped into
the segments that reach it. The tile belongs to what backs the page, not to the address: in physical
memory the **frame** mapped there (every address showing it shares the tile, as on console), in other
graphics memory the page itself. Mapping happens on the page tables' own copy queue, which every title
submission waits for.

A tile lasts while a segment page maps it. The page tables count, per tile, the segment entries
mapping it (`gpu/page_entries.h`): a frame can show at several addresses, and every address lies in
two segments. When the title unmaps or remaps pages, they are resolved again at the next flush (the
frame now mapped there gets a tile of its own); a tile whose count is then 0 (its frame shows nowhere
the page tables reach any more) goes back to the pool, once the GPU is done with the work submitted
until then. If GPU work may have written it (its page is taken, see below), its contents are copied
back into the frame first, on the page tables' queue once that work is done: the frame outlives its
 mappings, as on console. Memory only the GPU reaches keeps its tiles until it is released.

Unmapped pages that no live buffer view references (`PT_ENTRY_EMPTY`, no tile) normally stay armed
that way, so memory mapped there later is re-resolved at the next flush. Pages only descriptor
views ever reached are instead reclaimed back to unrouted (`0`) once their last view pin goes and
the title unmaps them, so recycled streaming addresses are not re-tiled for data nothing reads.
Pages a non-descriptor consumer baked a desktop address for (root/copy/vertex/indirect/resource
translations, raw shader pointers) keep the armed behaviour permanently: they carry
`PT_ENTRY_ROUTE_PIN`, set at first translation, whatever descriptor views later say.

## Coherence

A tiled page the CPU can reach (through any address showing its frame) has two copies:

- **CPU writes** go to title memory. Tiled pages are write-watched (`mem_watch_writes`); the first
  write after an upload marks the page, and the next submission, or the next CPU release of GPU work
  (a counter store or fence signal), uploads it first. Device writes (file reads, DirectStorage) are
  reported and uploaded the same way.
- **GPU writes** go to the tile. Pages GPU work may write (unordered access views, copy destinations,
  query resolves) are taken from the CPU at each submission (no access, `mem_take_pages`); the first
  CPU access waits for the work handed to the GPU since the page was taken (never for work held back
  until the CPU signals something, which could wait for that very thread) and copies the tile back.
  From then on the page keeps a snapshot of what its tile holds, and its next upload sends only the
  dwords the CPU changed: GPU work still in flight may write the rest of the tile. Shared memory is
  windowed, so this is rare. Desktop buffer slots have unordered access views. Where the heap has
  room, scalar loads can use companion read-only views unless the program invalidates or bypasses
  the scalar cache. Views the title made to read (shader resource and constant buffer views)
  leave their pages read-only to the GPU, and so do pages the title gave a
  read-only graphics protection (GPU writes there would fault on console), whatever views reach them.
- **Small values the CPU polls** (fence values, counters written at the end of work) are written to
  title memory through a window as well as to the page tables.

Texture uploads (`hle/d3d12/texture_sync`) read whichever copy is current. A linear texture
can cross from a window into a GPU-written tile even in the middle of a row. Where the copy
alignment permits, the GPU copies the two parts directly, without allocating tiles for the
window pages. A texel or compressed block is never split.

## Textures

Desktop textures lay texels out their own way, so they are resources of their own. Textures the GPU
only reads are reserved textures whose tiles hold the desktop layout and are mapped where the title
mapped memory; their contents come from title memory.

Unmapped reserved textures can be reused once every queue has finished with them. A request
checks matching shapes first even when many unrelated textures are waiting on the GPU. Only
the empty resource is reused, never the previous owner's contents.

Sparse texture-tile heaps are compacted live (`texture_sync`, `gpu/tile_pool`): a heap of 64 MiB
holding only a few live tiles is marked draining, and paced batches copy its tiles into a temporary
reserved clone on the tile queue and remap the textures onto dense heaps group by group, so a heap
is released with nothing evicted and no window of zeros. A batch runs once work handed to any queue
before it was selected has finished (polled, as deferred unmaps are: the tile queue itself waits for
nothing); a texture a title copy wrote or an upload marked since selection aborts its batch instead.
Render target, depth and UAV textures never take part: the textures that compact are read-only ones,
whose only writers are those uploads and copies.

Views of placed memory that is all mapped when their texture is made get one placed in a run of tiles
instead (up to 8 MiB) while there is room in the local video-memory budget. Creating one costs the
driver far less than mapping and unmapping a reserved texture's tiles. It keeps its tiles until the
title drops the views.

On discrete GPUs, submissions check DXGI's local budget once a second. Below one eighth of the
budget in headroom (at most 512 MiB), new views use reserved textures and empty tile heaps get a
second for reuse. Placement resumes with an extra quarter of that margin to avoid switching back
and forth. Within the last quarter of the margin, even recently emptied tile heaps and fully free
acceleration-structure blocks can go. Sustained pressure allows packing one frame-read heap per
sample when the queues are idle. Missing budget information disables optional placement and trimming.

On these GPUs acceleration-structure buffers and the shader address directory get higher residency
priority than their defaults. These are hints, not pins; the driver still controls residency.
Unified memory keeps driver priorities and trims only after sustained over-budget readings.

Render target, depth and UAV textures (`hle/d3d12/target_tiles.h`) are reserved textures too, and
their tiles belong to the title memory under them (`gpu/shared_tiles.h`): tile *i* of such a texture
is the tile of the frame (or, outside physical memory, the page) *i* × 64 KiB into its memory. Titles
place the transient targets of different passes on the same memory; textures of the same description
there share every tile and so their texels. Different descriptions can share tiles once barriers
establish that their previous contents are no longer needed. Overlapping uses stay separate.
Tiles past the memory's last whole page, and tiles of pages the title
hasn't mapped, are the texture's own. A mapping change under such a texture remaps its tiles before
the next title submission, on a queue of their own that submissions wait for. These tiles are separate
from the page tables' tiles of the same frames: GPU writes to a render target don't reach buffers over
its memory (they hold different layouts anyway).

Texture uploads read frames nothing has written yet as zeros without backing them (`mem_any_pending`),
so memory only the GPU writes, seen through views of placed memory, stays without system memory.

## Address directory

Translated programs reach most memory through descriptors and root descriptors, which the layer
translates before the GPU runs. Some console programs compute addresses themselves (a 64-bit
address in registers) or put buffer descriptors together at run time; for those, the **address
directory** (`gpu/address_directory.h`) maps title GPU addresses to desktop memory on the GPU: a
two-level table, an entry per 64 KiB page naming a raw buffer view (of a segment or a window) and
the page's place in it. The views sit at the top of every shader-visible resource heap. Entries
follow the page tables' choices (each change of a page's way marks it) and go up on the page tables'
queue after that flush's mappings and uploads, so title submissions see them. There is one copy:
work already running may see an entry change, as console work sees the title remap pages under it.

A page the directory has no entry for reads as zeros and is noted in a miss record on the GPU; the
CPU looks at it every second, routes the pages noted (as any access would), and logs the first.

## Open points

- Pages only translated programs reach (by computed addresses) read zeros the first time, until the
  miss record has them routed.

- Page mapping changes a title orders on a queue (`CopyPageMappings` on a command queue) are applied
  when called and reach the page tables at the next submission, not after the work queued before them.
- Root descriptors carry no size; through the page tables they reach 64 KiB (a constant buffer's
  maximum). Raw buffers read further through a root descriptor would need the reach of the program.
- A small value written by the GPU through both ways (fence values, counters) can be overwritten in the
  tile by an upload of the same page made before the write ran.

## System memory

Title memory grows commit on demand. Before committing more, the system's remaining commit is checked
(`mem_commit_available`): commit is shared with every process and with video memory allocations, and
title memory that takes the last of it makes the whole system fail, so the title stops first.
