#pragma once

#include <string.h>

#include "common/array.h"
#include "gpu/gpu.h"

// Desktop acceleration structures for the title's (hle/d3d12/bvh_builder.cpp). The console builder writes
// structures into title memory, in the console GPU's format; desktop GPUs build their own, which must live in
// buffers of their own (made for acceleration structures). So each title structure address has a desktop
// structure here, kept while the title builds or copies into that address again, and dropped when a build
// or copy writes over its title memory (title structures can't overlap while both are in use).
//
// Title shaders find the desktop structures through the address directory (gpu/address_directory.h): lifted
// ray queries look top-level ones up by title address, and the instance pass below bottom-level ones.
//
// A bottom-level structure is also dropped when the memory mapping its title memory changes under it (see
// rt_structures_init): the instance pass names bottom-level structures from the directory's bottom table,
// which is uploaded before the submission that runs it, so a top-level build submitted afterwards leaves
// its instances out instead of reading the old location. Top-level
// structures are not dropped that way: their table entries change only in queue order on the lists that
// build them (gpu_directory_record_structure), and a top-level build bakes the desktop locations and node
// addresses of the bottom-level structures it instances. Already-submitted work naming a dropped bottom
// through a live top still reads its old memory safely — that memory is reused only once the GPU is done
// with the work submitted until the drop was retired (rt_structures_submitted) — and, as on console (where
// tracing resolves a bottom-level structure by its title address at trace time), the title traces a
// top-level structure only while the title memory of the bottom-level ones it instances is still mapped.
//
// Desktop structures are suballocated from large buffers of video memory; memory a dropped structure held
// is reused once the GPU is done with the work submitted until it was dropped.

// Registers the memory-mapping listener that drops bottom-level structures whose title memory is unmapped
// or remapped. Called at device creation, before any structure can be targeted (structures are only made
// through lists of that device): registering there, rather than lazily on first use, keeps publication of
// the listener ahead of every insert it must not miss. Safe to call more than once.
void rt_structures_init();

// The end of [address, address + bytes), saturated: an overflowing range ends at the top of the address
// space instead of wrapping below its start.
inline u64 rt_structure_end(u64 address, u64 bytes) {
    u64 end = address + bytes;
    return end < address ? ~0ull : end;
}

// Whether [address, address + bytes) overlaps [lo, hi). Adjacent ranges (one's end the other's start) and
// empty ranges on either side overlap nothing, even strictly inside the other range.
inline bool rt_structure_overlaps_range(u64 address, u64 bytes, u64 lo, u64 hi) {
    return bytes && lo < hi && address < hi && lo < rt_structure_end(address, bytes);
}

// Number of empty RT blocks kept warm per heap before releasing additional empty blocks.
#define RT_EMPTY_BLOCK_SPARES 1u
#define RT_BLOCK_BYTES        (16ull << 20)
#define RT_OWN_BUFFER_FROM    (4ull << 20)
#define RT_MEDIUM_CLASS_FROM  (256ull << 10)

// Segregates small (< 256 KiB) and medium (256 KiB .. < 4 MiB) suballocations into separate blocks so
// long-lived small structures do not pin large holes left by medium structures.
inline u8 rt_block_size_class(u64 bytes) {
    return bytes >= RT_MEDIUM_CLASS_FROM ? 1u : 0u;
}

// A free range in a sorted, non-adjacent free list (block suballocation and owned-node arena).
struct RtRange {
    u64 offset;
    u64 bytes;
};

// Returns [offset, offset + bytes) to a sorted, non-adjacent free list, coalescing with neighbours.
inline void rt_range_free(Array<RtRange>& free_list, u64 offset, u64 bytes) {
    u32 i = 0;
    while (i < free_list.count && free_list[i].offset < offset)
        i++;
    bool joins_before = i > 0 && free_list[i - 1].offset + free_list[i - 1].bytes == offset;
    bool joins_after = i < free_list.count && offset + bytes == free_list[i].offset;
    if (joins_before && joins_after) {
        free_list[i - 1].bytes += bytes + free_list[i].bytes;
        memmove(&free_list[i], &free_list[i + 1], (free_list.count - i - 1) * sizeof(RtRange));
        free_list.count--;
    } else if (joins_before) {
        free_list[i - 1].bytes += bytes;
    } else if (joins_after) {
        free_list[i].offset = offset;
        free_list[i].bytes += bytes;
    } else {
        free_list.grow(1);
        memmove(&free_list[i + 1], &free_list[i], (free_list.count - 1 - i) * sizeof(RtRange));
        free_list[i] = {offset, bytes};
    }
}

// Allocates `bytes` from the tightest-fitting range in `free_list` (breaking early on an exact fit).
inline bool rt_range_alloc_best_fit(Array<RtRange>& free_list, u64 bytes, u64* offset) {
    u32 best = ~0u;
    u64 best_bytes = ~0ull;
    for (u32 i = 0; i < free_list.count; i++) {
        u64 rb = free_list[i].bytes;
        if (rb >= bytes && rb < best_bytes) {
            best = i;
            best_bytes = rb;
            if (rb == bytes)
                break;
        }
    }
    if (best == ~0u)
        return false;
    RtRange& r = free_list[best];
    *offset = r.offset;
    r.offset += bytes;
    r.bytes -= bytes;
    if (!r.bytes) {
        memmove(&free_list[best], &free_list[best + 1], (free_list.count - best - 1) * sizeof(RtRange));
        free_list.count--;
    }
    return true;
}

// Whether a block's free list covers the entire block (no live, dropped, or retiring suballocations).
inline bool rt_block_is_empty(u32 free_count, u64 free0_offset, u64 free0_bytes, u64 block_bytes) {
    return free_count == 1 && free0_offset == 0 && free0_bytes == block_bytes;
}

// Decides whether a block at scan index (ascending) should be reclaimed, keeping `max_spares` lowest-index
// live empty blocks warm. Updates `*spares_kept`.
inline bool rt_block_should_reclaim(bool live, bool empty, u32* spares_kept, u32 max_spares) {
    if (!live || !empty)
        return false;
    if (*spares_kept < max_spares) {
        (*spares_kept)++;
        return false;
    }
    return true;
}

// A recorded list's hold on one structure's desktop memory (destination from rt_structure_target, copy/
// update source from rt_structure_find): a token naming the structure's slot in a stable pool inside
// rt_structures.cpp, with the generation that slot's current occupant was allocated at. The pool entry
// carries one refcount shared by the structure's ranges (desktop and stand-in nodes) and by every list
// that recorded a reference to it: while the count is nonzero the ranges are not retired or reused,
// however the structure was dropped meanwhile — a mapping change on another thread, or an unrelated
// submission draining drops, must not hand the memory to a newer structure while a recording that named
// its old desktop address may still run. Releasing at submission would not suffice: a replay then
// re-pins a range that may already have been recycled. So a lease is taken at target/find time, kept in
// the recording's BuiltStructure across submissions and replays, and released only when the recording
// is reset or destroyed; the drain after that release takes its retire point then, which covers any
// backlog reservation the recording's submissions already made. A parent list executing a bundle takes
// its own additional references on the bundle's leases (rt_lease_acquire) and releases them at its own
// reset, so the ranges stay held while either may replay. Generations start at 1 and only rise, so the
// zero-token value {} is invalid by construction alongside rt_lease_none().
struct RtLease {
    u32 index;
    u32 gen;
};

inline RtLease rt_lease_none() {
    return {~0u, 0};
}
inline bool rt_lease_valid(RtLease lease) {
    return lease.index != ~0u && lease.gen != 0;
}

// Adds a reference for a copied lease (a bundle-inheriting parent's copy), if it still names the
// occupant it was taken on. rt_lease_release drops one reference and clears the token to
// rt_lease_none(); releasing a stale or empty token does nothing. A lease is moved by copying it and
// not releasing the copy.
void rt_lease_acquire(RtLease* lease);
void rt_lease_release(RtLease* lease);

// The lease pool's entries and transitions (rt_structures.cpp owns the arrays and the lock; these are
// the operations it and the tests share): a slot is live while its structure is in the table, dropped
// once removed, retired once its ranges drained, and recycled (generation bumped, free-listed) only
// once retired with no references left, so a stale token never matches a newer occupant.
enum RtLeaseState : u8 { RT_LEASE_FREE, RT_LEASE_LIVE, RT_LEASE_DROPPED, RT_LEASE_RETIRED };
struct RtLeaseEntry {
    volatile long refs; // recorded lists' references (destinations and copy/update sources)
    u32 gen;
    RtLeaseState state;
};

inline RtLeaseEntry* rt_lease_pool_entry(Array<RtLeaseEntry>& pool, RtLease lease) {
    if (!rt_lease_valid(lease) || lease.index >= pool.count)
        return nullptr;
    RtLeaseEntry& e = pool[lease.index];
    return e.state != RT_LEASE_FREE && e.gen == lease.gen ? &e : nullptr;
}

// Recycles slot `index`: generation bumped first, so no outstanding token matches it again.
inline void rt_lease_pool_free_slot(Array<RtLeaseEntry>& pool, Array<u32>& free_slots, u32 index) {
    RtLeaseEntry& e = pool[index];
    e.state = RT_LEASE_FREE;
    e.refs = 0;
    e.gen++;
    free_slots.push(index);
}

inline void rt_lease_pool_maybe_free(Array<RtLeaseEntry>& pool, Array<u32>& free_slots, u32 index) {
    RtLeaseEntry& e = pool[index];
    if (e.state == RT_LEASE_RETIRED && !e.refs)
        rt_lease_pool_free_slot(pool, free_slots, index);
}

// A slot for a new structure, live and unreferenced; generations start at 1 (fresh slots) and rise.
inline u32 rt_lease_pool_alloc(Array<RtLeaseEntry>& pool, Array<u32>& free_slots) {
    u32 index;
    RtLeaseEntry* e;
    if (free_slots.count) {
        index = free_slots.pop();
        e = &pool[index];
    } else {
        index = pool.count;
        e = pool.grow(1);
        memset(e, 0, sizeof(*e));
        e->gen++;
    }
    e->refs = 0;
    e->state = RT_LEASE_LIVE;
    return index;
}

// Issues a token for slot `index` with one more reference (atomic: find issues under the shared lock).
inline RtLease rt_lease_pool_issue(Array<RtLeaseEntry>& pool, u32 index) {
    RtLeaseEntry& e = pool[index];
    InterlockedIncrement(&e.refs);
    return {index, e.gen};
}

// One more reference on the token's entry, if it is still the occupant it names.
inline void rt_lease_pool_acquire(Array<RtLeaseEntry>& pool, RtLease lease) {
    if (RtLeaseEntry* e = rt_lease_pool_entry(pool, lease))
        InterlockedIncrement(&e->refs);
}

// Drops one reference and clears the token; frees the slot at zero once retired. False if stale.
inline bool rt_lease_pool_release(Array<RtLeaseEntry>& pool, Array<u32>& free_slots, RtLease* lease) {
    RtLeaseEntry* e = rt_lease_pool_entry(pool, *lease);
    *lease = rt_lease_none();
    if (!e)
        return false;
    if (e->refs > 0)
        InterlockedDecrement(&e->refs);
    rt_lease_pool_maybe_free(pool, free_slots, (u32)(e - pool.data));
    return true;
}

// Its structure was removed from the table: ranges now defer to the refcount at drain time.
inline void rt_lease_pool_drop(Array<RtLeaseEntry>& pool, RtLease lease) {
    if (RtLeaseEntry* e = rt_lease_pool_entry(pool, lease))
        e->state = RT_LEASE_DROPPED;
}

// Its ranges drained into retiring: recyclable as soon as the refcount reaches zero.
inline void rt_lease_pool_retire(Array<RtLeaseEntry>& pool, Array<u32>& free_slots, RtLease lease) {
    if (RtLeaseEntry* e = rt_lease_pool_entry(pool, lease)) {
        e->state = RT_LEASE_RETIRED;
        rt_lease_pool_maybe_free(pool, free_slots, (u32)(e - pool.data));
    }
}

// Whether any recording still references the token's structure.
inline bool rt_lease_pool_pinned(const Array<RtLeaseEntry>& pool, RtLease lease) {
    return lease.index != ~0u && lease.gen && lease.index < pool.count &&
           pool[lease.index].gen == lease.gen && pool[lease.index].refs > 0;
}

// A bottom-level structure's stand-in nodes (SHADER_RT_NODE_BYTES in shader/translate.h): memory of their
// own, which passes write at `desktop` and title code reads at title GPU address `title`.
struct RtNodes {
    u64 title;
    u64 desktop;
    u64 bytes; // 0: none
};

// Top-level structures a build or copy on a list dropped from the directory's table (see
// gpu_directory_record_structure): the views their entries named, for the list to release once submitted.
#define RT_MAX_DROPPED_TOPS 4
struct RtDroppedTops {
    u64 address[RT_MAX_DROPPED_TOPS];
    u32 view[RT_MAX_DROPPED_TOPS];
    u32 count;
};

// The desktop structure title structure `address` gets for a build or copy recorded on `list` that writes
// `title_bytes` there (what the title gave it) and needs `capacity` bytes on desktop, with `node_bytes` of
// stand-in nodes (bottom-level structures): the one it has if it holds as much and of the same level
// (`top`), else a new one, every structure over its title memory dropped: out of the directory's tables,
// the top-level one's in `list`'s queue order (into `*dropped`; a top-level structure the new one replaces
// at the same address keeps its entry until the build or copy names the new one there). The new one is in
// no table yet (see gpu_directory_record_structure, gpu_directory_set_bottom). `*nodes` gets none (logged)
// if there is no room for them. `*lease` (may be null) gets the new or kept structure's ranges, leased:
// the caller keeps it with the recording until it is reset or destroyed (see RtLease). False (logged)
// without memory, leaving `*lease` empty (rt_lease_none()).
bool rt_structure_target(ID3D12GraphicsCommandList2* list, u64 address, u64 title_bytes, u64 capacity,
                         bool top, u64 node_bytes, u64* location, RtNodes* nodes, RtDroppedTops* dropped,
                         RtLease* lease);

// Publishes the bottom-level structure `address` at `location` with its stand-in nodes at title address
// `nodes` in the directory's bottom table (gpu_directory_set_bottom), under the structures lock: false
// (publishing nothing) if that structure was dropped since it was targeted — its title memory unmapped or
// remapped under the recording in flight, or replaced by a newer build. Without the check, a list recorded
// before the drop would re-publish a dead location at submission, naming memory already on its way to
// reuse. Lock order is the structures lock before the directory lock, as everywhere else here.
bool rt_structure_publish_bottom(u64 address, u64 location, u64 nodes);

// Compaction. A desktop build takes the memory its largest result could need, mostly over twice what it
// used. Structures the title keeps as built (no update or compaction of its own) are moved into memory of
// the size the build reports:
// - rt_structure_size_target, as the build is recorded, gives its postbuild info a destination.
// - Once the build ran, the next recording of top-level builds copies the structure (rt_structures_move).
// - Once the copy ran, top-level structures name it from the next build of each on. Those built before still
//   trace the old one, whose memory waits until all of them were built again or dropped.
// The allocator a build or copy was recorded into holds it (RtMove) until it is reset: the GPU is done with
// it then, and no list runs it again.
struct RtMove {
    u64 address;  // the title structure
    u32 slot;     // where the GPU writes: the build its compacted size, the copy a mark that it ran
    u64 location; // the copy (0: a build), of `bytes`: in a buffer of its own, or in block `block` at
                  // `offset`
    u64 bytes;
    ID3D12Resource* own;
    u32 block;
    u64 offset;
    RtLease source; // the structure it reads
};

// A top-level structure given to the queues: its instances name structures as they were after `move` moves.
struct RtSubmittedTop {
    u64 address;
    u64 move;
};

// The moves every one of `tops` was built after, of `moves` so far: nothing traces what those left.
inline u64 rt_moves_settled(const Array<RtSubmittedTop>& tops, u64 moves) {
    for (u32 i = 0; i < tops.count; i++)
        moves = tops[i].move < moves ? tops[i].move : moves;
    return moves;
}

// Where the build just targeted at `address` (desktop structure `location`) writes its compacted size, for
// its postbuild info; noted in `moves`. 0 if there is no place for it: the structure stays as built.
u64 rt_structure_size_target(u64 address, u64 location, Array<RtMove>& moves);

// Records the copies of the structures whose compacted size is known, noted in `moves`. The caller orders
// them with the builds before and after.
void rt_structures_move(ID3D12GraphicsCommandList4* list, Array<RtMove>& moves);

// The GPU is done with what `moves` notes (its allocator is reset or destroyed): takes the sizes builds
// wrote, and the copies in place of what they copied.
void rt_structures_moved(Array<RtMove>& moves);

// A list that builds top-level structure `address`, or copies it from `source`, is about to be submitted.
// True if structures moved since its last build: the directory must be uploaded first.
bool rt_structure_top_submitted(u64 address, u64 source);

// The queues were given the recordings that dropped structures so far: their memory is reused once the GPU
// is done with it. Called after every queue submission, built structures or not, so structures a mapping
// change dropped while only traces were submitted still retire (and empty blocks are still reclaimed)
// instead of stalling until the next build; cheap (one atomic read) while nothing dropped or retiring is
// pending. Ranges a recording still leases (RtLease) stay in `dropped` until it is reset or destroyed.
void rt_structures_submitted();

// Give back fully free spare blocks under critical local pressure, without waiting for builds.
void rt_structures_trim_empty();

// The desktop structure of title structure `address`: its location, capacity, title memory, level and
// (`nodes` may be null) stand-in nodes; false if it has none. `*lease` (may be null) gets its ranges,
// pinned as in rt_structure_target — a copy or update recorded from the returned location reads them.
bool rt_structure_find(u64 address, u64* location, u64* capacity, u64* title_bytes, bool* top, RtNodes* nodes,
                       RtLease* lease);

// Records the copy of `count` instance descriptions at desktop address `src` (title memory) to `dst` (16-byte
// aligned unordered access memory), bottom-level structures named by desktop address, and their stand-in
// nodes to `nodes` (the title structure's memory, SHADER_RT_INSTANCE_NODE_BYTES per instance; see
// shaders/rt_instances.hlsl), on `list`: sets its compute pipeline and root signature, which the caller
// restores. The caller orders the copy with its reads. False (logged once) if the pass can't run.
bool rt_instances_record(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 nodes, u32 count);

// rt_nodes.hlsl: a leaf dispatch takes one geometry in root constants, or one row per group
// in upload memory. In a batch both inputs are byte offsets from the same scratch reservation.
enum : u32 {
    RT_LEAF_INDEXED = 1,
    RT_LEAF_HEADER = 2,
    RT_LEAF_INDEX16 = 4,
    RT_LEAF_SNORM2 = 8,
    RT_LEAF_SNORM4 = 16,
    RT_LEAF_BATCH = 32,
};
struct RtLeafParams {
    u32 count, first, geometry, options;
};
struct RtLeafRow {
    RtLeafParams params;
    u32 vertex_offset, index_offset, triangle;
};
static_assert(sizeof(RtLeafRow) == 28);

// Sets compute state (caller restores). `second` is the index buffer, or the row table in batch mode.
bool rt_leaves_record(ID3D12GraphicsCommandList* list, u64 nodes, u64 vertices, u64 second,
                      const RtLeafParams& params, u32 groups);

// Records the copy of a structure's `bytes` of title memory at desktop address `src` to `dst` (both 16-byte
// aligned; the stand-in nodes of a structure copy), on `list`: sets its compute pipeline and root signature,
// which the caller restores. False (logged once) if the pass can't run.
bool rt_nodes_copy_record(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 bytes);

// Index buffer formats the index pass decodes (shaders/rt_indices.hlsl).
enum RtIndexKind : u32 {
    RT_INDEX_16,
    RT_INDEX_32,
    RT_INDEX_CLUSTERS, // the console builder's clustered triangles (see the pass)
};
// One row per 64 triangles. Both offsets are relative to the batch's root descriptors.
struct RtIndexRow {
    u32 triangles, vertices, kind, bias, flip, output, first;
};
static_assert(sizeof(RtIndexRow) == 28);
bool rt_indices_batch(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 table, u32 groups);

// Records the copy of a bottom-level build's index buffer of `kind` at desktop address `src` (title memory)
// to `dst` (4-byte aligned unordered access memory, 12 bytes per triangle) as 32-bit indices, triangles with
// an index at or past `vertices` made degenerate and, with `flip`, clustered triangles' first and last
// corners swapped (see shaders/rt_indices.hlsl), on `list`: sets its compute pipeline and root signature,
// which the caller restores. False (logged once) if the pass can't run.
bool rt_indices_record(ID3D12GraphicsCommandList* list, u64 src, RtIndexKind kind, bool flip, u32 triangles,
                       u32 vertices, u64 dst);

// Vertex position formats the vertex pass decodes (shaders/rt_vertices.hlsl).
enum RtVertexKind : u32 {
    RT_VERTEX_FLOAT3,
    RT_VERTEX_QUANTIZED, // the console builder's quantized positions, `src` at their header (see the pass)
    RT_VERTEX_HALF4,
    RT_VERTEX_HALF2,
    RT_VERTEX_SNORM4,
    RT_VERTEX_SNORM2,
};
// One row per 64 vertices. `bias` (to the quantized header if present) and `transform` are byte
// offsets from `src`; UINT32_MAX means no transform. `output` is a byte offset from `dst`,
// and `first` is the geometry's first vertex index in this group.
struct RtVertexRow {
    u32 count, stride, kind, bias, transform, output, first;
};
static_assert(sizeof(RtVertexRow) == 28);
bool rt_vertices_batch(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 table, u32 groups);

// Records the copy of `count` vertex positions of `kind`, `stride` bytes apart from desktop address `src`
// (title memory, 2-byte aligned), to `dst` (4-byte aligned unordered access memory) as packed float3,
// baking the row-major 3x4 affine transform at desktop address `transform` (0 for none) so both the desktop
// build and stand-in leaf nodes see transformed positions, on `list`: sets its compute pipeline and root
// signature, which the caller restores. False (logged once) if the pass can't run.
bool rt_vertices_record(ID3D12GraphicsCommandList* list, u64 src, u32 stride, RtVertexKind kind, u32 count,
                        u64 transform, u64 dst);

// Bytes of video memory held for desktop structures (memory reports).
u64 rt_structures_bytes();
