#include "gpu/rt_structures.h"
#include "gpu/pix_events.h"

#include <string.h>

#include "common/array.h"
#include "common/log.h"
#include "core/memory.h"
#include "gpu/address_directory.h"
#include "shader/translate.h"
#include "shaders/rt_indices_cs.h"
#include "shaders/rt_instances_cs.h"
#include "shaders/rt_leaves_cs.h"
#include "shaders/rt_node_copy_cs.h"
#include "shaders/rt_vertices_cs.h"

// Structures are suballocated from buffers of RT_BLOCK_BYTES; larger ones get a buffer of their own.
#define ALIGNMENT D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT

// Bottom-level structures' stand-in nodes (SHADER_RT_NODE_BYTES in shader/translate.h) are suballocated
// from buffers of RT_BLOCK_BYTES (lower NODE_POOL_BLOCKS slots) or given exact 64 KiB-aligned buffers of
// their own (upper NODE_OWN_BYTES slice), mapped in the address directory below 1 TiB. The range is
// reserved in the process so nothing else lands there.
#define NODE_ARENA_BASE  0xFF00000000ull // below the directory's 1 TiB
#define NODE_ARENA_BYTES (4ull << 30)
#define NODE_POOL_BLOCKS 224u
#define NODE_OWN_BASE    (NODE_ARENA_BASE + (u64)NODE_POOL_BLOCKS * RT_BLOCK_BYTES)
#define NODE_OWN_BYTES   (NODE_ARENA_BYTES - (u64)NODE_POOL_BLOCKS * RT_BLOCK_BYTES)

static_assert(RT_OWN_BUFFER_FROM <= RT_BLOCK_BYTES, "RT_OWN_BUFFER_FROM must fit in a block");
static_assert((NODE_ARENA_BYTES % RT_BLOCK_BYTES) == 0,
              "NODE_ARENA_BYTES must be a multiple of RT_BLOCK_BYTES");
static_assert((u64)NODE_POOL_BLOCKS * RT_BLOCK_BYTES < NODE_ARENA_BYTES,
              "NODE_POOL_BLOCKS must leave room for NODE_OWN_BYTES");
static_assert((NODE_OWN_BYTES % (1ull << SHADER_DIRECTORY_PAGE_SHIFT)) == 0,
              "NODE_OWN_BYTES must be directory-page aligned");

enum HeapKind : u8 { HEAP_STRUCTURES, HEAP_NODES };

struct Block {
    ID3D12Resource* buffer;
    u64 address;         // desktop GPU address
    u64 title;           // node blocks: their title GPU address
    Array<RtRange> free; // by offset, none adjacent
    u8 size_class;       // 0: small (< RT_MEDIUM_CLASS_FROM), 1: medium
};

struct RetiringNodeOwn {
    ID3D12Resource* buffer;
    u64 offset;
    u64 bytes;
    GpuRetirePoint point;
};

// Memory a dropped structure held, free once the GPU passes `point`. Dropped structures wait in `dropped`
// until the recording that dropped them is submitted (rt_structures_submitted): until then, work the queues
// haven't been given (that recording's own) may still use them, which a retire point taken earlier misses.
struct Retiring {
    HeapKind heap;
    u32 block;
    u64 offset;
    u64 bytes;
    GpuRetirePoint point;
};
// Both ranges of one dropped structure packed together (desktop, then stand-in nodes if any: node_bytes
// 0 for none), so the drain retires or defers them together under their one lease slot.
struct Dropped {
    HeapKind heap;
    u32 block;
    u64 offset;
    u64 bytes;
    ID3D12Resource* own;
    u32 node_block;
    u64 node_offset;
    u64 node_bytes;
    ID3D12Resource* node_own;
    u64 node_own_offset;
    u64 node_own_bytes;
    u32 lease_index; // pool slot of the dropped structure (its ranges defer to its refcount)
    u32 lease_gen;
};

struct Structure {
    u64 address;         // the title's
    u64 title_bytes;     // title memory it covers
    u64 location;        // the desktop structure's address
    u64 capacity;        // its bytes
    ID3D12Resource* own; // its own buffer, or null: in block `block` at `offset`
    u32 block;
    u64 offset;
    RtNodes
        nodes; // bottom-level: its stand-in nodes (none: 0 bytes), in node block `node_block` or `node_own`
    u32 node_block;
    ID3D12Resource* node_own;
    u64 node_own_offset;
    u64 node_own_bytes;
    bool top;
    u32 lease_index; // its slot in the lease pool (RtLeaseEntry in rt_structures.h)
    u32 move_slot;   // 1 + the slot its last build writes its compacted size to, or its copy its mark; or 0
};

// Slots the GPU writes for compaction, 64 KiB in all: the builds and copies of the recordings in flight.
#define MOVE_SLOTS 8192u
// Memory structures moved out of that may wait for top-level structures to be built again. A title that
// keeps one without building it again holds that much, and the rest of its structures stay as built.
#define MOVED_WAITING_MAX (64ull << 20)

// The desktop memory a structure moved out of, which top-level structures built before may still trace.
struct MovedOut {
    Dropped memory;
    u64 move; // `g_rt.moves` as of the move
};

// Lease pool entries, transitions and recycling live in rt_structures.h (shared with the unit tests);
// here they are only the arrays and the structures lock that guards them: every check is O(1) under
// that one lock — no second lock, no scans. A slot recycles (generation bumped) only once its
// structure has drained and the count reaches zero, so a stale token never releases a newer occupant.

static struct {
    SRWLOCK lock;
    Array<Block> blocks[2]; // by HeapKind
    bool arena_reserved;    // NODE_ARENA_BASE's range, once
    Array<RtRange> node_own_free;
    Array<RetiringNodeOwn> retiring_node_own;
    Array<Retiring> retiring;
    Array<Dropped> dropped;
    Array<Structure> structures; // by title address, none overlapping
    Array<RtLeaseEntry> lease_pool;
    Array<u32> lease_free; // free pool slots, structures lock held
    // Compaction (RtMove in rt_structures.h).
    volatile u64* slots; // system memory the GPU writes and the CPU reads, 0 until written
    u64 slots_address;
    Array<u32> slots_free;
    Array<RtMove> to_move; // builds that ran: the structure, the size it needs
    Array<MovedOut> moved_out;
    u64 moved_out_bytes;
    Array<RtSubmittedTop> tops;
    u64 moves; // so far
    u64 bytes;
} g_rt = {SRWLOCK_INIT};

// Entries in `g_rt.dropped` plus `g_rt.retiring` not yet freed (incremented in finish_drop under the
// exclusive lock, re-derived in rt_structures_submitted under it after draining and collecting): lets
// every submission ask cheaply whether anything is waiting, and keeps polling while only retiring
// entries remain — clearing the count at drain time, before their retire points are reached, would
// strand them (and the empty blocks they hold up) until the next drop.
static volatile long g_rt_pending_count = 0;
static volatile long g_rt_listener_registered = 0;

// The passes preparing build inputs (shaders/rt_instances.hlsl, shaders/rt_indices.hlsl), made at first use.
struct Pass {
    const void* code;
    usize bytes;
    const char* what;    // for the log: what goes without it
    volatile long state; // 0: not made yet, 1: ready, 2: failed
    ID3D12RootSignature* signature;
    ID3D12PipelineState* pipeline;
};
static Pass g_instance_pass = {k_rt_instances_cs, sizeof(k_rt_instances_cs),
                               "top-level structures are built empty"};
static Pass g_vertex_pass = {k_rt_vertices_cs, sizeof(k_rt_vertices_cs),
                             "bottom-level structures of such vertices are not built"};
static Pass g_index_pass = {k_rt_indices_cs, sizeof(k_rt_indices_cs),
                            "bottom-level structures with index buffers are not built"};
static Pass g_leaf_pass = {k_rt_leaves_cs, sizeof(k_rt_leaves_cs),
                           "title code finds no triangle data for hits"};
static Pass g_node_copy_pass = {k_rt_node_copy_cs, sizeof(k_rt_node_copy_cs),
                                "title code finds no hit data in structure copies"};

static ID3D12Resource* create_structure_buffer(u64 bytes) {
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags =
        D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* buffer = nullptr;
    HRESULT hr = gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                        D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                        nullptr, IID_PPV_ARGS(&buffer));
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("gpu", "cannot make %llu MiB for acceleration structures (0x%08lx)",
                  (unsigned long long)(bytes >> 20), (unsigned long)hr);
        return nullptr;
    }
    // Traversal follows dependent reads through these buffers. UAVs already default to HIGH;
    // distinguish the actual structures from scratch, build inputs and auxiliary hit data.
    gpu_prioritize(buffer, D3D12_RESIDENCY_PRIORITY_MAXIMUM);
    gpu_set_name(buffer, "acceleration structures");
    return buffer;
}

static bool ensure_node_arena_locked() {
    if (g_rt.arena_reserved)
        return true;
    if (!VirtualAlloc((void*)NODE_ARENA_BASE, NODE_ARENA_BYTES, MEM_RESERVE, PAGE_NOACCESS)) {
        LOG_W_ONCE("gpu",
                   "the address range for acceleration structure hit data is taken (%lu); title code "
                   "finds none",
                   GetLastError());
        return false;
    }
    g_rt.arena_reserved = true;
    g_rt.node_own_free.push({0, NODE_OWN_BYTES});
    return true;
}

static ID3D12Resource* create_node_buffer(u64 bytes) {
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* buffer = nullptr;
    HRESULT hr = gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                        D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                        nullptr, IID_PPV_ARGS(&buffer));
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("gpu", "cannot make %llu MiB for acceleration structure hit data (0x%08lx)",
                  (unsigned long long)(bytes >> 20), (unsigned long)hr);
        return nullptr;
    }
    gpu_set_name(buffer, "acceleration structure hit data");
    return buffer;
}

// A node block (the `index`th): a buffer of RT_BLOCK_BYTES that passes write and title code reads, mapped in
// the address directory at its title address. Null (logged) without memory or the arena's range. Lock held.
static ID3D12Resource* create_node_block(u32 index, u64* title) {
    if (index >= NODE_POOL_BLOCKS) {
        LOG_W_ONCE("gpu",
                   "acceleration structure hit data takes all of its %llu MiB; title code finds none for "
                   "further structures",
                   (unsigned long long)((u64)NODE_POOL_BLOCKS * (RT_BLOCK_BYTES >> 20)));
        return nullptr;
    }
    if (!ensure_node_arena_locked())
        return nullptr;
    ID3D12Resource* buffer = create_node_buffer(RT_BLOCK_BYTES);
    if (!buffer)
        return nullptr;
    *title = NODE_ARENA_BASE + (u64)index * RT_BLOCK_BYTES;
    for (u64 page = 0; page < RT_BLOCK_BYTES; page += 1ull << SHADER_DIRECTORY_PAGE_SHIFT)
        gpu_directory_set(*title + page, buffer, page);
    return buffer;
}

// --- block memory ------------------------------------------------------------------------------------

// Releases empty RT_BLOCK_BYTES blocks of `heap` beyond the lowest-index spares. Slot
// indices stay stable (vacated slots have `buffer == nullptr`) so existing block indices remain valid. Lock
// held.
static void reclaim_empty_blocks(HeapKind heap, u32 spares = RT_EMPTY_BLOCK_SPARES) {
    Array<Block>& blocks = g_rt.blocks[heap];
    u32 spares_kept = 0;
    for (u32 bi = 0; bi < blocks.count; bi++) {
        Block& b = blocks[bi];
        bool live = b.buffer != nullptr;
        bool empty = live && rt_block_is_empty(b.free.count, b.free.count ? b.free[0].offset : 0,
                                               b.free.count ? b.free[0].bytes : 0, RT_BLOCK_BYTES);
        if (!rt_block_should_reclaim(live, empty, &spares_kept, spares))
            continue;
        if (heap == HEAP_NODES) {
            for (u64 page = 0; page < RT_BLOCK_BYTES; page += 1ull << SHADER_DIRECTORY_PAGE_SHIFT)
                gpu_directory_set(b.title + page, nullptr, 0);
        }
        gpu_retire(b.buffer);
        b.buffer = nullptr;
        b.address = 0;
        b.title = 0;
        b.free.clear();
        g_rt.bytes -= RT_BLOCK_BYTES;
    }
}

void rt_structures_trim_empty() {
    // Don't wait behind a build or change how ranges become free (recording leases, then fences).
    if (!TryAcquireSRWLockExclusive(&g_rt.lock))
        return;
    reclaim_empty_blocks(HEAP_STRUCTURES, 0);
    reclaim_empty_blocks(HEAP_NODES, 0);
    ReleaseSRWLockExclusive(&g_rt.lock);
}

// Ranges the GPU is done with go back to their blocks / pools. Lock held.
static void collect_retired() {
    u32 kept = 0;
    bool freed[2] = {false, false};
    for (u32 i = 0; i < g_rt.retiring.count; i++) {
        Retiring& r = g_rt.retiring[i];
        if (gpu_retire_point_reached(r.point)) {
            rt_range_free(g_rt.blocks[r.heap][r.block].free, r.offset, r.bytes);
            freed[r.heap] = true;
        } else {
            g_rt.retiring[kept++] = r;
        }
    }
    g_rt.retiring.count = kept;
    if (freed[HEAP_STRUCTURES])
        reclaim_empty_blocks(HEAP_STRUCTURES);
    if (freed[HEAP_NODES])
        reclaim_empty_blocks(HEAP_NODES);

    u32 kept_no = 0;
    for (u32 i = 0; i < g_rt.retiring_node_own.count; i++) {
        RetiringNodeOwn& rn = g_rt.retiring_node_own[i];
        if (gpu_retire_point_reached(rn.point)) {
            for (u64 page = 0; page < rn.bytes; page += 1ull << SHADER_DIRECTORY_PAGE_SHIFT)
                gpu_directory_set(NODE_OWN_BASE + rn.offset + page, nullptr, 0);
            gpu_retire(rn.buffer);
            g_rt.bytes -= rn.bytes;
            rt_range_free(g_rt.node_own_free, rn.offset, rn.bytes);
        } else {
            g_rt.retiring_node_own[kept_no++] = rn;
        }
    }
    g_rt.retiring_node_own.count = kept_no;
}

static bool create_own_node_buffer(u64 node_bytes, ID3D12Resource** out_buf, u64* out_off, u64* out_bytes,
                                   RtNodes* out_nodes) {
    if (!node_bytes || node_bytes > NODE_OWN_BYTES)
        return false;
    if (!ensure_node_arena_locked())
        return false;
    collect_retired();
    const u64 page_size = 1ull << SHADER_DIRECTORY_PAGE_SHIFT;
    u64 page_bytes = (node_bytes + page_size - 1) & ~(page_size - 1);
    u64 off = 0;
    if (!rt_range_alloc_best_fit(g_rt.node_own_free, page_bytes, &off))
        return false;
    ID3D12Resource* buffer = create_node_buffer(page_bytes);
    if (!buffer) {
        rt_range_free(g_rt.node_own_free, off, page_bytes);
        return false;
    }
    u64 title = NODE_OWN_BASE + off;
    for (u64 page = 0; page < page_bytes; page += page_size)
        gpu_directory_set(title + page, buffer, page);
    g_rt.bytes += page_bytes;
    *out_buf = buffer;
    *out_off = off;
    *out_bytes = page_bytes;
    *out_nodes = {title, buffer->GetGPUVirtualAddress(), node_bytes};
    return true;
}

// `bytes` (aligned) from a block of `heap`, segregating small and medium classes and packing low-index
// blocks tightly so higher-index blocks drain empty and reclaim. Lock held.
static bool block_alloc(HeapKind heap, u64 bytes, u32* block, u64* offset) {
    collect_retired();
    u8 cls = rt_block_size_class(bytes);
    Array<Block>& blocks = g_rt.blocks[heap];
    for (u32 pass = 0; pass < 2; pass++) {
        // First pass over blocks: non-empty blocks of the same size class, ascending index, tightest fit.
        for (u32 bi = 0; bi < blocks.count; bi++) {
            Block& b = blocks[bi];
            if (!b.buffer || b.size_class != cls)
                continue;
            bool empty = rt_block_is_empty(b.free.count, b.free.count ? b.free[0].offset : 0,
                                           b.free.count ? b.free[0].bytes : 0, RT_BLOCK_BYTES);
            if (empty)
                continue;
            if (rt_range_alloc_best_fit(b.free, bytes, offset)) {
                *block = bi;
                return true;
            }
        }
        // Second: adopt an existing empty spare block (any class) before allocating a new one.
        for (u32 bi = 0; bi < blocks.count; bi++) {
            Block& b = blocks[bi];
            if (!b.buffer)
                continue;
            bool empty = rt_block_is_empty(b.free.count, b.free.count ? b.free[0].offset : 0,
                                           b.free.count ? b.free[0].bytes : 0, RT_BLOCK_BYTES);
            if (!empty)
                continue;
            b.size_class = cls;
            if (rt_range_alloc_best_fit(b.free, bytes, offset)) {
                *block = bi;
                return true;
            }
        }
        if (pass)
            break;
        u32 slot = blocks.count;
        for (u32 bi = 0; bi < blocks.count; bi++) {
            if (!blocks[bi].buffer) {
                slot = bi;
                break;
            }
        }
        u64 title = 0;
        ID3D12Resource* buffer =
            heap == HEAP_NODES ? create_node_block(slot, &title) : create_structure_buffer(RT_BLOCK_BYTES);
        if (!buffer)
            return false;
        Block* b = nullptr;
        if (slot < blocks.count) {
            b = &blocks[slot];
            b->free.clear(); // preserve b->free's heap buffer when reusing a vacated slot
        } else {
            b = blocks.grow(1);
            memset(b, 0, sizeof(*b));
        }
        b->buffer = buffer;
        b->address = buffer->GetGPUVirtualAddress();
        b->title = title;
        b->size_class = cls;
        b->free.push({0, RT_BLOCK_BYTES});
        g_rt.bytes += RT_BLOCK_BYTES;
    }
    return false;
}

// --- structures --------------------------------------------------------------------------------------

// The first structure at or after title address `address`. Lock held.
static u32 lower_bound(u64 address) {
    u32 lo = 0, hi = g_rt.structures.count;
    while (lo < hi) {
        u32 mid = (lo + hi) / 2;
        if (g_rt.structures[mid].address < address)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

void rt_lease_acquire(RtLease* lease) {
    if (!lease || !rt_lease_valid(*lease))
        return;
    AcquireSRWLockShared(&g_rt.lock);
    rt_lease_pool_acquire(g_rt.lease_pool, *lease);
    ReleaseSRWLockShared(&g_rt.lock);
}

// Drops one recorded reference. Called at list reset/destroy and on abandoned recordings, with no
// structures lock held: the count and the slot check are taken under it here (exclusive, so the
// check-then-free is atomic against target/find). That lock order — reset/destroy/abandon, then the
// structures lock — cannot cycle: nothing holding the structures lock resets or destroys lists, and
// the drain that retires the ranges takes its point only after this release, covering any backlog
// reservation the recording's submissions already made.
void rt_lease_release(RtLease* lease) {
    if (!lease)
        return;
    AcquireSRWLockExclusive(&g_rt.lock);
    rt_lease_pool_release(g_rt.lease_pool, g_rt.lease_free, lease);
    ReleaseSRWLockExclusive(&g_rt.lock);
}

// Whether dropped structure `d` still has recorded references. Structures lock held.
static bool range_pinned(const Dropped& d) {
    return rt_lease_pool_pinned(g_rt.lease_pool, {d.lease_index, d.lease_gen});
}

// Memory for `bytes` (aligned) of a structure: a buffer of its own or a block's. Lock held.
static bool structure_alloc(u64 bytes, ID3D12Resource** own, u32* block, u64* offset, u64* location) {
    if (bytes >= RT_OWN_BUFFER_FROM) {
        *own = create_structure_buffer(bytes);
        if (!*own)
            return false;
        *location = (*own)->GetGPUVirtualAddress();
        g_rt.bytes += bytes;
        return true;
    }
    if (!block_alloc(HEAP_STRUCTURES, bytes, block, offset))
        return false;
    *location = g_rt.blocks[HEAP_STRUCTURES][*block].address + *offset;
    return true;
}

// Retires structure `i`'s desktop and stand-in node memory and removes it from `g_rt.structures`. Lock held.
static void finish_drop(u32 i) {
    const Structure& s = g_rt.structures[i];
    RtLeaseEntry& leased = g_rt.lease_pool[s.lease_index];
    RtLease token = {s.lease_index, leased.gen};
    rt_lease_pool_drop(g_rt.lease_pool, token);
    Dropped d = {};
    d.heap = HEAP_STRUCTURES;
    d.block = s.block;
    d.offset = s.offset;
    d.bytes = s.capacity;
    d.own = s.own;
    if (s.node_own) {
        d.node_own = s.node_own;
        d.node_own_offset = s.node_own_offset;
        d.node_own_bytes = s.node_own_bytes;
    } else if (s.nodes.bytes) {
        d.node_block = s.node_block;
        d.node_offset = s.nodes.desktop - g_rt.blocks[HEAP_NODES][s.node_block].address;
        d.node_bytes = s.nodes.bytes;
    }
    d.lease_index = s.lease_index;
    d.lease_gen = leased.gen;
    g_rt.dropped.push(d);
    InterlockedIncrement(&g_rt_pending_count);
    memmove(&g_rt.structures[i], &g_rt.structures[i + 1],
            (g_rt.structures.count - i - 1) * sizeof(Structure));
    g_rt.structures.count--;
}

// Drops structure `i` for a build or copy on `list` into `address`, of a top-level structure if `top`: out of
// the directory's tables (see rt_structure_target), its memory retired. Lock held.
static void drop(u32 i, u64 address, bool top, ID3D12GraphicsCommandList2* list, RtDroppedTops* dropped) {
    Structure& s = g_rt.structures[i];
    if (!s.top) {
        gpu_directory_set_bottom(s.address, 0, 0);
    } else if (s.address != address || !top) {
        u32 view = gpu_directory_record_structure(list, s.address, 0);
        if (dropped->count < RT_MAX_DROPPED_TOPS) {
            dropped->address[dropped->count] = s.address;
            dropped->view[dropped->count++] = view;
        } else if (view) {
            LOG_W_ONCE("gpu",
                       "a build dropped more than %u top-level acceleration structures; the views of "
                       "further ones are never reused",
                       RT_MAX_DROPPED_TOPS);
        }
    }
    finish_drop(i);
}

// Drops bottom-level structures whose title memory was unmapped or remapped. Top-level structures are kept
// for queue-ordered directory updates (their table entries are changed on command lists).
//
// The memory layer reports only spans whose frames actually changed — a no-op remap (the same frames
// mapped again) notifies nothing, and an alias (a frame also mapped at another address) notifies only that
// address — so every notification here is a real change under the structures overlapping it. Decommit is
// not one: it notifies no listener (placeholder and section ranges ignore it outright in
// hk_VirtualFree; plain ranges decommit without a mapping change), and a structure rebuilt over recommitted
// memory goes through rt_structure_target as usual.
static void drop_structures_in(const u8* base, u64 size) {
    if (!size)
        return;
    u64 lo = (u64)(uintptr_t)base;
    u64 hi = rt_structure_end(lo, size);
    // Shared-lock probe so non-RT remaps do not contend for exclusive access. (No lockless shortcut: an
    // insert in flight has not published anything a lockless read could trust, and the probe below would
    // take the shared lock either way.)
    AcquireSRWLockShared(&g_rt.lock);
    u32 i = lower_bound(lo);
    if (i > 0 && rt_structure_overlaps_range(g_rt.structures[i - 1].address,
                                             g_rt.structures[i - 1].title_bytes, lo, hi))
        i--;
    bool hit = false;
    while (i < g_rt.structures.count && g_rt.structures[i].address < hi) {
        if (!g_rt.structures[i].top) {
            hit = true;
            break;
        }
        i++;
    }
    ReleaseSRWLockShared(&g_rt.lock);
    if (!hit)
        return;

    AcquireSRWLockExclusive(&g_rt.lock);
    i = lower_bound(lo);
    if (i > 0 && rt_structure_overlaps_range(g_rt.structures[i - 1].address,
                                             g_rt.structures[i - 1].title_bytes, lo, hi))
        i--;
    while (i < g_rt.structures.count && g_rt.structures[i].address < hi) {
        if (g_rt.structures[i].top) {
            i++;
            continue;
        }
        gpu_directory_set_bottom(g_rt.structures[i].address, 0, 0);
        finish_drop(i);
    }
    ReleaseSRWLockExclusive(&g_rt.lock);
}

static void on_mapping_changed(const MemChange* changes, u32 count) {
    for (u32 i = 0; i < count; i++)
        drop_structures_in(changes[i].base, changes[i].size);
}

// Registration is claimed before it is published, which is safe only because this runs at device creation
// (rt_structures.h): no structure can be targeted until the device exists, so no insert can fall in the
// window before the listener is in the memory layer's list — the window a lazy first-use registration
// would open. Called from that one thread, as mem_add_mapping_listener requires.
void rt_structures_init() {
    if (InterlockedCompareExchange(&g_rt_listener_registered, 1, 0) == 0)
        mem_add_mapping_listener(on_mapping_changed);
}

bool rt_structure_target(ID3D12GraphicsCommandList2* list, u64 address, u64 title_bytes, u64 capacity,
                         bool top, u64 node_bytes, u64* location, RtNodes* nodes, RtDroppedTops* dropped,
                         RtLease* lease) {
    // No lazy listener registration here: rt_structures_init runs at device creation, before any list of
    // the device can target a structure (see rt_structures.h).
    capacity = (capacity + ALIGNMENT - 1) & ~(u64)(ALIGNMENT - 1);
    if (!capacity)
        capacity = ALIGNMENT;
    if (title_bytes < ALIGNMENT)
        title_bytes = ALIGNMENT;
    node_bytes = (node_bytes + ALIGNMENT - 1) & ~(u64)(ALIGNMENT - 1);
    *nodes = {};
    dropped->count = 0;
    if (lease)
        *lease = rt_lease_none();
    AcquireSRWLockExclusive(&g_rt.lock);
    u32 i = lower_bound(address);
    bool replaced_top = false; // a top-level structure at `address` dropped, whose entry still names it
    if (i < g_rt.structures.count) {
        Structure& s = g_rt.structures[i];
        // Reuse resizes the kept structure in place, which is sound only while the resized range reaches
        // no neighbour: title_bytes grown over the next structure would break the sorted, non-overlapping
        // order both this scan and the mapping listener rely on. Growing into a neighbour instead falls
        // through: the drops below take this structure and every one it covers, as for a new structure.
        bool grows_over_next =
            i + 1 < g_rt.structures.count &&
            rt_structure_overlaps_range(g_rt.structures[i + 1].address, g_rt.structures[i + 1].title_bytes,
                                        address, rt_structure_end(address, title_bytes));
        if (s.address == address && s.capacity >= capacity && s.top == top && s.nodes.bytes >= node_bytes &&
            !grows_over_next) {
            s.title_bytes = title_bytes;
            s.move_slot = 0;
            *location = s.location;
            *nodes = s.nodes;
            if (lease)
                *lease = rt_lease_pool_issue(g_rt.lease_pool, s.lease_index);
            ReleaseSRWLockExclusive(&g_rt.lock);
            return true;
        }
        replaced_top = s.address == address && s.top && top;
    }
    // Structures over the title memory the new one takes.
    if (i > 0 &&
        rt_structure_overlaps_range(g_rt.structures[i - 1].address, g_rt.structures[i - 1].title_bytes,
                                    address, rt_structure_end(address, title_bytes)))
        drop(--i, address, top, list, dropped);
    while (i < g_rt.structures.count && g_rt.structures[i].address < rt_structure_end(address, title_bytes))
        drop(i, address, top, list, dropped);
    Structure s = {};
    s.address = address;
    s.title_bytes = title_bytes;
    s.capacity = capacity;
    s.top = top;
    bool ok = structure_alloc(capacity, &s.own, &s.block, &s.offset, &s.location);
    // Its nodes: none (logged) where there is no room, which leaves its instances out of top-level builds.
    u64 node_offset;
    if (ok && node_bytes >= RT_OWN_BUFFER_FROM) {
        if (!create_own_node_buffer(node_bytes, &s.node_own, &s.node_own_offset, &s.node_own_bytes,
                                    &s.nodes)) {
            LOG_W_ONCE("gpu",
                       "no hit data for acceleration structure 0x%llx (%llu bytes); its instances are left "
                       "out",
                       (unsigned long long)address, (unsigned long long)node_bytes);
        }
    } else if (ok && node_bytes && block_alloc(HEAP_NODES, node_bytes, &s.node_block, &node_offset)) {
        const Block& b = g_rt.blocks[HEAP_NODES][s.node_block];
        s.nodes = {b.title + node_offset, b.address + node_offset, node_bytes};
    } else if (ok && node_bytes) {
        LOG_W_ONCE("gpu",
                   "no hit data for acceleration structure 0x%llx (%llu bytes); its instances are left out",
                   (unsigned long long)address, (unsigned long long)node_bytes);
    }
    if (ok) {
        g_rt.structures.grow(1);
        memmove(&g_rt.structures[i + 1], &g_rt.structures[i],
                (g_rt.structures.count - 1 - i) * sizeof(Structure));
        s.lease_index = rt_lease_pool_alloc(g_rt.lease_pool, g_rt.lease_free);
        if (lease)
            *lease = rt_lease_pool_issue(g_rt.lease_pool, s.lease_index);
        g_rt.structures[i] = s;
        *location = s.location;
        *nodes = s.nodes;
    } else if (replaced_top && dropped->count < RT_MAX_DROPPED_TOPS) {
        // No new one to name in the entry of the one it replaces: out of the table now.
        dropped->address[dropped->count] = address;
        dropped->view[dropped->count++] = gpu_directory_record_structure(list, address, 0);
    }
    ReleaseSRWLockExclusive(&g_rt.lock);
    return ok;
}

bool rt_structure_find(u64 address, u64* location, u64* capacity, u64* title_bytes, bool* top, RtNodes* nodes,
                       RtLease* lease) {
    if (lease)
        *lease = rt_lease_none();
    AcquireSRWLockShared(&g_rt.lock);
    u32 i = lower_bound(address);
    bool found = i < g_rt.structures.count && g_rt.structures[i].address == address;
    if (found) {
        *location = g_rt.structures[i].location;
        *capacity = g_rt.structures[i].capacity;
        *title_bytes = g_rt.structures[i].title_bytes;
        *top = g_rt.structures[i].top;
        if (nodes)
            *nodes = g_rt.structures[i].nodes;
        if (lease)
            *lease = rt_lease_pool_issue(g_rt.lease_pool, g_rt.structures[i].lease_index);
    }
    ReleaseSRWLockShared(&g_rt.lock);
    return found;
}

static Structure* structure_at(u64 address) {
    u32 i = lower_bound(address);
    return i < g_rt.structures.count && g_rt.structures[i].address == address ? &g_rt.structures[i] : nullptr;
}

static bool create_slots() {
    if (g_rt.slots)
        return true;
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                                  D3D12_MEMORY_POOL_L0};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = MOVE_SLOTS * sizeof(u64);
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* buffer = nullptr;
    void* mapped = nullptr;
    HRESULT hr = gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                        D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                        nullptr, IID_PPV_ARGS(&buffer));
    if (SUCCEEDED(hr))
        hr = buffer->Map(0, nullptr, &mapped);
    if (FAILED(hr)) {
        if (buffer)
            buffer->Release();
        LOG_W_ONCE("gpu", "no memory for acceleration structure sizes (0x%08lx); structures stay as built",
                   (unsigned long)hr);
        return false;
    }
    gpu_set_name(buffer, "acceleration structure sizes");
    g_rt.slots_address = buffer->GetGPUVirtualAddress();
    g_rt.slots = (volatile u64*)mapped;
    for (u32 i = 0; i < MOVE_SLOTS; i++)
        g_rt.slots_free.push(i);
    return true;
}

u64 rt_structure_size_target(u64 address, u64 location, Array<RtMove>& moves) {
    u64 target = 0;
    AcquireSRWLockExclusive(&g_rt.lock);
    Structure* s = structure_at(address);
    if (s && s->location == location && create_slots() && g_rt.slots_free.count) {
        u32 slot = g_rt.slots_free.pop();
        g_rt.slots[slot] = 0;
        s->move_slot = slot + 1;
        target = g_rt.slots_address + slot * sizeof(u64);
        RtMove move = {address, slot};
        move.source = rt_lease_none();
        moves.push(move);
    }
    ReleaseSRWLockExclusive(&g_rt.lock);
    return target;
}

void rt_structures_move(ID3D12GraphicsCommandList4* list, Array<RtMove>& moves) {
    AcquireSRWLockExclusive(&g_rt.lock);
    while (g_rt.to_move.count && g_rt.slots_free.count && g_rt.moved_out_bytes < MOVED_WAITING_MAX) {
        RtMove move = g_rt.to_move.pop();
        Structure* s = structure_at(move.address);
        // (Still the build that wrote the size: its slot stays the structure's until it is built again.)
        if (!s || s->move_slot != move.slot + 1 || move.bytes >= s->capacity) {
            g_rt.slots_free.push(move.slot);
            continue;
        }
        if (!structure_alloc(move.bytes, &move.own, &move.block, &move.offset, &move.location)) {
            g_rt.slots_free.push(move.slot);
            s->move_slot = 0;
            break;
        }
        g_rt.slots[move.slot] = 0;
        move.source = rt_lease_pool_issue(g_rt.lease_pool, s->lease_index);
        SLUDGE_PIX_GPU(list, "RT/Move BLAS");
        list->CopyRaytracingAccelerationStructure(move.location, s->location,
                                                  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER mark = {g_rt.slots_address + move.slot * sizeof(u64), 1};
        D3D12_WRITEBUFFERIMMEDIATE_MODE after = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
        list->WriteBufferImmediate(1, &mark, &after);
        moves.push(move);
    }
    ReleaseSRWLockExclusive(&g_rt.lock);
}

void rt_structures_moved(Array<RtMove>& moves) {
    if (!moves.count)
        return;
    AcquireSRWLockExclusive(&g_rt.lock);
    for (u32 i = 0; i < moves.count; i++) {
        RtMove& move = moves[i];
        u64 written = g_rt.slots[move.slot];
        Structure* s = structure_at(move.address);
        if (s && s->move_slot != move.slot + 1)
            s = nullptr; // built again since
        if (!move.location && s && written) {
            move.bytes = (written + ALIGNMENT - 1) & ~(u64)(ALIGNMENT - 1);
            g_rt.to_move.push(move); // the slot goes along
            continue;
        }
        g_rt.slots_free.push(move.slot);
        if (s)
            s->move_slot = 0;
        if (!move.location)
            continue;
        Dropped out = {};
        out.heap = HEAP_STRUCTURES;
        if (s && written) { // the copy ran
            out.block = s->block;
            out.offset = s->offset;
            out.bytes = s->capacity;
            out.own = s->own;
            out.lease_index = s->lease_index;
            out.lease_gen = g_rt.lease_pool[s->lease_index].gen;
            rt_lease_pool_drop(g_rt.lease_pool, {out.lease_index, out.lease_gen});
            g_rt.moved_out.push({out, ++g_rt.moves});
            g_rt.moved_out_bytes += out.bytes;
            s->block = move.block;
            s->offset = move.offset;
            s->capacity = move.bytes;
            s->own = move.own;
            s->location = move.location;
            s->lease_index = rt_lease_pool_alloc(g_rt.lease_pool, g_rt.lease_free);
            gpu_directory_set_bottom(s->address, s->location, s->nodes.title);
        } else { // the structure went, or the recording never ran: so does the copy
            out.block = move.block;
            out.offset = move.offset;
            out.bytes = move.bytes;
            out.own = move.own;
            out.lease_index = ~0u;
            g_rt.dropped.push(out);
        }
        InterlockedIncrement(&g_rt_pending_count);
        rt_lease_pool_release(g_rt.lease_pool, g_rt.lease_free, &move.source);
    }
    moves.clear();
    ReleaseSRWLockExclusive(&g_rt.lock);
}

bool rt_structure_top_submitted(u64 address, u64 source) {
    AcquireSRWLockExclusive(&g_rt.lock);
    u64 move = g_rt.moves;
    RtSubmittedTop* top = nullptr;
    for (u32 i = 0; i < g_rt.tops.count; i++) {
        RtSubmittedTop& t = g_rt.tops[i];
        if (source && t.address == source)
            move = t.move;
        if (t.address == address)
            top = &t;
    }
    bool moved = !top || top->move != move;
    if (top)
        top->move = move;
    else if (structure_at(address))
        g_rt.tops.push({address, move});
    ReleaseSRWLockExclusive(&g_rt.lock);
    return moved;
}

// Drops the memory structures moved out of that no top-level structure traces any more. Lock held.
static void drop_moved_out() {
    for (u32 i = 0; i < g_rt.tops.count; i++)
        if (!structure_at(g_rt.tops[i].address))
            g_rt.tops[i--] = g_rt.tops[--g_rt.tops.count];
    u64 settled = rt_moves_settled(g_rt.tops, g_rt.moves);
    u32 kept = 0;
    for (u32 i = 0; i < g_rt.moved_out.count; i++) {
        MovedOut m = g_rt.moved_out[i];
        if (m.move > settled) {
            g_rt.moved_out[kept++] = m;
            continue;
        }
        g_rt.moved_out_bytes -= m.memory.bytes;
        g_rt.dropped.push(m.memory);
    }
    g_rt.moved_out.count = kept;
}

bool rt_structure_publish_bottom(u64 address, u64 location, u64 nodes) {
    // The shared lock keeps the mapping listener (exclusive) from dropping the structure between the
    // check and the publication; anything dropped before it is not published, and anything dropped after
    // it clears the entry again under the exclusive lock. The directory lock is taken under the structures
    // lock, as in rt_structure_target and the listener.
    AcquireSRWLockShared(&g_rt.lock);
    u32 i = lower_bound(address);
    bool live = i < g_rt.structures.count && !g_rt.structures[i].top &&
                g_rt.structures[i].address == address && g_rt.structures[i].location == location &&
                g_rt.structures[i].nodes.title == nodes;
    if (live)
        gpu_directory_set_bottom(address, location, nodes);
    ReleaseSRWLockShared(&g_rt.lock);
    return live;
}

void rt_structures_submitted() {
    // A drop in flight (finish_drop under the exclusive lock, count not yet published) is missed here and
    // drained by the next submission: only its retirement waits, never its safety — nothing is reused
    // before the retire point taken here covers the work that submitted until now. The pending count
    // covers retiring entries too and is only re-derived here, after draining and collecting, so
    // submissions keep polling (and empty blocks keep being reclaimed) while retire points are still
    // outstanding, with no new drop needed to restart them.
    if (InterlockedCompareExchange(&g_rt_pending_count, 0, 0) == 0)
        return;
    AcquireSRWLockExclusive(&g_rt.lock);
    drop_moved_out();
    u32 kept = 0;
    for (u32 i = 0; i < g_rt.dropped.count; i++) {
        const Dropped& d = g_rt.dropped[i];
        // A recording that named these ranges still holds its lease (released at its list's reset or
        // destroy, never at submission — a replay must find the ranges unrecycled): retiring them now
        // would take a point the recording's later submission misses, and their desktop addresses could
        // be handed to newer structures before the recording runs. They wait here; the drain that
        // finally moves them takes its point after the release, covering every submission (backlog
        // reservations included) the recording ever made.
        if (range_pinned(d)) {
            g_rt.dropped[kept++] = d;
            continue;
        }
        if (d.own) {
            gpu_retire(d.own);
            g_rt.bytes -= d.bytes;
        } else {
            Retiring* r = g_rt.retiring.grow(1);
            r->heap = d.heap;
            r->block = d.block;
            r->offset = d.offset;
            r->bytes = d.bytes;
            gpu_retire_point(&r->point); // work submitted until now may still use it
        }
        if (d.node_own) {
            RetiringNodeOwn* rn = g_rt.retiring_node_own.grow(1);
            rn->buffer = d.node_own;
            rn->offset = d.node_own_offset;
            rn->bytes = d.node_own_bytes;
            gpu_retire_point(&rn->point);
        } else if (d.node_bytes) {
            Retiring* r = g_rt.retiring.grow(1);
            r->heap = HEAP_NODES;
            r->block = d.node_block;
            r->offset = d.node_offset;
            r->bytes = d.node_bytes;
            gpu_retire_point(&r->point);
        }
        // Both packed ranges moved: the slot recycles here if no recording references it any more.
        rt_lease_pool_retire(g_rt.lease_pool, g_rt.lease_free, {d.lease_index, d.lease_gen});
    }
    g_rt.dropped.count = kept;
    collect_retired();
    InterlockedExchange(&g_rt_pending_count, (long)(g_rt.dropped.count + g_rt.retiring.count +
                                                    g_rt.retiring_node_own.count + g_rt.moved_out.count));
    ReleaseSRWLockExclusive(&g_rt.lock);
}

u64 rt_structures_bytes() {
    return g_rt.bytes;
}

// --- the instance pass -------------------------------------------------------------------------------

static bool pass_ready(Pass& pass) {
    if (pass.state)
        return pass.state == 1;
    AcquireSRWLockExclusive(&g_rt.lock);
    if (!pass.state) {
        ID3D12Device13* device = gpu_device();
        HRESULT hr = device->CreateRootSignature(0, pass.code, pass.bytes, IID_PPV_ARGS(&pass.signature));
        if (SUCCEEDED(hr)) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
            d.pRootSignature = pass.signature;
            d.CS = {pass.code, pass.bytes};
            hr = device->CreateComputePipelineState(&d, IID_PPV_ARGS(&pass.pipeline));
        }
        if (FAILED(hr) && !gpu_device_lost(hr))
            LOG_E("gpu", "cannot make an acceleration structure input pipeline (0x%08lx); %s",
                  (unsigned long)hr, pass.what);
        InterlockedExchange(&pass.state, SUCCEEDED(hr) ? 1 : 2);
    }
    ReleaseSRWLockExclusive(&g_rt.lock);
    return pass.state == 1;
}

bool rt_instances_record(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 nodes, u32 count) {
    u64 directory = gpu_directory_address();
    if (!directory) {
        LOG_W_ONCE("gpu", "no address directory: top-level acceleration structures are built empty");
        return false;
    }
    if (!pass_ready(g_instance_pass))
        return false;
    u32 params[5] = {count, (u32)gpu_directory_bottom_offset(), GPU_DIRECTORY_BOTTOM_BITS,
                     GPU_DIRECTORY_BOTTOM_PROBES, SHADER_DIRECTORY_MISS_HASH};
    SLUDGE_PIX_GPU(list, "RT/Translate instances");
    list->SetComputeRootSignature(g_instance_pass.signature);
    list->SetPipelineState(g_instance_pass.pipeline);
    list->SetComputeRoot32BitConstants(0, 5, params, 0);
    list->SetComputeRootShaderResourceView(1, directory);
    list->SetComputeRootShaderResourceView(2, src);
    list->SetComputeRootUnorderedAccessView(3, dst);
    list->SetComputeRootUnorderedAccessView(4, nodes);
    list->Dispatch((count + 63) / 64, 1, 1);
    return true;
}

bool rt_leaves_record(ID3D12GraphicsCommandList* list, u64 nodes, u64 vertices, u64 second,
                      const RtLeafParams& params, u32 groups) {
    if (!pass_ready(g_leaf_pass))
        return false;
    SLUDGE_PIX_GPU(list, "RT/Build hit nodes");
    list->SetComputeRootSignature(g_leaf_pass.signature);
    list->SetPipelineState(g_leaf_pass.pipeline);
    list->SetComputeRoot32BitConstants(0, 4, &params, 0);
    list->SetComputeRootShaderResourceView(1, vertices);
    list->SetComputeRootShaderResourceView(2, second ? second : vertices);
    list->SetComputeRootUnorderedAccessView(3, nodes);
    list->Dispatch(groups, 1, 1);
    return true;
}

bool rt_nodes_copy_record(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 bytes) {
    if (!bytes)
        return true;
    if (!pass_ready(g_node_copy_pass))
        return false;
    SLUDGE_PIX_GPU(list, "RT/Copy nodes");
    list->SetComputeRootSignature(g_node_copy_pass.signature);
    list->SetPipelineState(g_node_copy_pass.pipeline);
    list->SetComputeRootShaderResourceView(1, src);
    list->SetComputeRootShaderResourceView(2, src);
    list->SetComputeRootUnorderedAccessView(3, dst);
    // 16 bytes a thread, at most 65535 groups a dispatch.
    const u64 per_dispatch = 65535ull * 64;
    u64 units = bytes / 16;
    for (u64 at = 0; at < units; at += per_dispatch) {
        u64 n = units - at < per_dispatch ? units - at : per_dispatch;
        u32 params[4] = {(u32)n, (u32)at, 0, 0};
        list->SetComputeRoot32BitConstants(0, 4, params, 0);
        list->Dispatch((u32)((n + 63) / 64), 1, 1);
    }
    return true;
}

static bool record_vertices(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 transform_or_table,
                            u32 groups, const u32 (&params)[5]) {
    if (!pass_ready(g_vertex_pass))
        return false;
    SLUDGE_PIX_GPU(list, "RT/Sanitize vertices");
    list->SetComputeRootSignature(g_vertex_pass.signature);
    list->SetPipelineState(g_vertex_pass.pipeline);
    list->SetComputeRoot32BitConstants(0, 5, params, 0);
    list->SetComputeRootShaderResourceView(1, src);
    list->SetComputeRootShaderResourceView(2, transform_or_table);
    list->SetComputeRootUnorderedAccessView(3, dst);
    list->Dispatch(groups, 1, 1);
    return true;
}

bool rt_vertices_batch(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 table, u32 groups) {
    return record_vertices(list, src, dst, table, groups, {});
}

bool rt_vertices_record(ID3D12GraphicsCommandList* list, u64 src, u32 stride, RtVertexKind kind, u32 count,
                        u64 transform, u64 dst) {
    if (!count)
        return true;
    u32 params[5] = {count, stride, (u32)kind, (u32)(src & 3), transform ? 1u : 0u};
    src &= ~3ull;
    return record_vertices(list, src, dst, transform ? transform : src, (count + 63) / 64, params);
}

static bool record_indices(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 table, u32 groups,
                           const u32 (&params)[5]) {
    if (!pass_ready(g_index_pass))
        return false;
    SLUDGE_PIX_GPU(list, "RT/Sanitize indices");
    list->SetComputeRootSignature(g_index_pass.signature);
    list->SetPipelineState(g_index_pass.pipeline);
    list->SetComputeRoot32BitConstants(0, 5, params, 0);
    list->SetComputeRootShaderResourceView(1, src);
    list->SetComputeRootUnorderedAccessView(2, dst);
    list->SetComputeRootShaderResourceView(3, table);
    list->Dispatch(groups, 1, 1);
    return true;
}

bool rt_indices_batch(ID3D12GraphicsCommandList* list, u64 src, u64 dst, u64 table, u32 groups) {
    return record_indices(list, src, dst, table, groups, {});
}

bool rt_indices_record(ID3D12GraphicsCommandList* list, u64 src, RtIndexKind kind, bool flip, u32 triangles,
                       u32 vertices, u64 dst) {
    if (!triangles)
        return true;
    u32 params[5] = {triangles, vertices, (u32)kind, (u32)(src & 3), flip ? 1u : 0u};
    return record_indices(list, src & ~3ull, dst, src & ~3ull, (triangles + 63) / 64, params);
}
