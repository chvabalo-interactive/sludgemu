// Console ID3D12CommandAllocator.

#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "gpu/gpu.h"
#include "gpu/page_tables.h"
#include "gpu/upload_attempt.h"
#include "hle/d3d12/allocator_scratch.h"
#include "hle/d3d12/d3d12_objects.h"
#include "hle/d3d12/d3d12_tables.h"
#include "hle/xmem/xmem.h"

static const GUID* const k_allocator_iids[] = {&__uuidof(ID3D12Object), &__uuidof(ID3D12DeviceChild),
                                               &__uuidof(ID3D12Pageable), &__uuidof(ID3D12CommandAllocator)};

static void allocator_destroy(void* object);

static const ConsoleClass k_allocator_class = {"ID3D12CommandAllocator", k_allocator_iids,
                                               ARRAY_COUNT(k_allocator_iids), allocator_destroy};

static void* const* g_allocator_table = nullptr;
static volatile long g_allocator_live = 0;
static volatile long g_allocator_desktop_live = 0;
static SRWLOCK g_allocator_desktop_lock = SRWLOCK_INIT;
static volatile LONG64 g_allocator_scratch_bytes = 0;
static volatile LONG64 g_allocator_upload_bytes = 0;

void console_command_allocator_usage(u32* count, u32* desktop_count, u64* scratch_bytes, u64* upload_bytes) {
    long c = *(const volatile long*)&g_allocator_live;
    long d = *(const volatile long*)&g_allocator_desktop_live;
    LONG64 s = *(const volatile LONG64*)&g_allocator_scratch_bytes;
    LONG64 u = *(const volatile LONG64*)&g_allocator_upload_bytes;
    *count = c > 0 ? (u32)c : 0;
    *desktop_count = d > 0 ? (u32)d : 0;
    *scratch_bytes = s > 0 ? (u64)s : 0;
    *upload_bytes = u > 0 ? (u64)u : 0;
}

ID3D12CommandAllocator* console_allocator_desktop(ConsoleCommandAllocator* self) {
    if (!self)
        return nullptr;
    ID3D12CommandAllocator* desktop = *(ID3D12CommandAllocator* volatile*)&self->desktop;
    if (desktop)
        return desktop;
    AcquireSRWLockExclusive(&g_allocator_desktop_lock);
    desktop = self->desktop;
    if (!desktop) {
        HRESULT hr = gpu_device()->CreateCommandAllocator(self->type, IID_PPV_ARGS(&desktop));
        if (FAILED(hr)) {
            if (!gpu_device_lost(hr))
                LOG_E("d3d12", "CreateCommandAllocator(type %d) failed (0x%08lx)", self->type,
                      (unsigned long)hr);
            desktop = nullptr;
        } else {
            // The console object owns it (released with the object) and forwards names and private data.
            console_private(self)->desktop = desktop;
            InterlockedExchangePointer((void* volatile*)&self->desktop, desktop);
            InterlockedIncrement(&g_allocator_desktop_live);
        }
    }
    ReleaseSRWLockExclusive(&g_allocator_desktop_lock);
    return desktop;
}

// --- pooled spill desktop command allocators ----------------------------------------------------------
//
// Segments beyond ALLOCATOR_PRIMARY_MAX_SEGMENTS route to tiered LIFO spill allocators that are reset
// and returned to this bounded pool on allocator_reset(). Keeping burst recordings off primary
// allocators prevents FIFO-rotated allocators from each retaining multi-MiB driver chunks forever.

#define SPILL_POOL_MAX          128u
#define SPILL_POOL_IDLE_MS      30000u
#define SPILL_POOL_TRIM_STEP_MS 5000u

struct PooledSpill {
    ID3D12CommandAllocator* allocator;
    D3D12_COMMAND_LIST_TYPE type;
    u8 tier;
    u64 parked_ms;
};

static SRWLOCK g_spill_pool_lock = SRWLOCK_INIT;
static PooledSpill g_spill_pool[SPILL_POOL_MAX];
static u32 g_spill_pool_count = 0;
static volatile long g_spill_pool_count_approx = 0;
static volatile LONG64 g_spill_pool_trim_ms = 0;

static u32 spill_pool_collect_idle_locked(u64 now, IUnknown** retire_out, u32 retire_cap) {
    u32 retire_n = 0;
    u32 kept = 0;
    for (u32 i = 0; i < g_spill_pool_count; i++) {
        const PooledSpill& e = g_spill_pool[i];
        if (retire_n < retire_cap && now >= e.parked_ms && now - e.parked_ms >= SPILL_POOL_IDLE_MS) {
            InterlockedDecrement(&g_allocator_desktop_live);
            retire_out[retire_n++] = e.allocator;
        } else {
            g_spill_pool[kept++] = e;
        }
    }
    g_spill_pool_count = kept;
    InterlockedExchange(&g_spill_pool_count_approx, (long)kept);
    return retire_n;
}

static ID3D12CommandAllocator* spill_pool_take(D3D12_COMMAND_LIST_TYPE type, u32 tier, HRESULT* out_hr) {
    *out_hr = S_OK;
    ID3D12CommandAllocator* picked = nullptr;
    if (g_spill_pool_count_approx > 0) {
        u64 now = GetTickCount64();
        IUnknown* to_retire[SPILL_POOL_MAX];
        u32 retire_n = 0;
        AcquireSRWLockExclusive(&g_spill_pool_lock);
        for (u32 i = g_spill_pool_count; i > 0; i--) {
            u32 idx = i - 1;
            if (g_spill_pool[idx].type == type && g_spill_pool[idx].tier == (u8)tier) {
                picked = g_spill_pool[idx].allocator;
                u32 tail = g_spill_pool_count - 1 - idx;
                if (tail)
                    memmove(&g_spill_pool[idx], &g_spill_pool[idx + 1], tail * sizeof(PooledSpill));
                g_spill_pool_count--;
                InterlockedExchange(&g_spill_pool_count_approx, (long)g_spill_pool_count);
                break;
            }
        }
        retire_n = spill_pool_collect_idle_locked(now, to_retire, ARRAY_COUNT(to_retire));
        ReleaseSRWLockExclusive(&g_spill_pool_lock);
        if (retire_n)
            gpu_retire_batch(to_retire, retire_n);
        if (picked)
            return picked;
    }
    HRESULT hr = gpu_device()->CreateCommandAllocator(type, IID_PPV_ARGS(&picked));
    if (FAILED(hr)) {
        *out_hr = hr;
        // OOM is logged once, as the degradation warning in console_allocator_next_segment.
        if (!gpu_device_lost(hr) && !allocator_spill_may_degrade(hr))
            LOG_E("d3d12", "CreateCommandAllocator(spill type %d tier %u) failed (0x%08lx)", type, tier,
                  (unsigned long)hr);
        return nullptr;
    }
    InterlockedIncrement(&g_allocator_desktop_live);
    return picked;
}

// Parks an already-reset spill allocator in the bounded pool (allocator_reset Resets first and only
// parks when every Reset succeeded); overflow and idle entries are retired outside the lock.
static void spill_pool_park(D3D12_COMMAND_LIST_TYPE type, u32 tier, ID3D12CommandAllocator* alloc) {
    u64 now = GetTickCount64();
    IUnknown* to_retire[SPILL_POOL_MAX];
    u32 retire_n = 0;
    bool overflow = false;
    AcquireSRWLockExclusive(&g_spill_pool_lock);
    retire_n = spill_pool_collect_idle_locked(now, to_retire, ARRAY_COUNT(to_retire));
    if (g_spill_pool_count < SPILL_POOL_MAX) {
        g_spill_pool[g_spill_pool_count++] = {alloc, type, (u8)tier, now};
        InterlockedExchange(&g_spill_pool_count_approx, (long)g_spill_pool_count);
    } else {
        InterlockedDecrement(&g_allocator_desktop_live);
        overflow = true;
    }
    ReleaseSRWLockExclusive(&g_spill_pool_lock);
    if (retire_n)
        gpu_retire_batch(to_retire, retire_n);
    if (overflow)
        gpu_retire(alloc);
}

static void spill_pool_trim_if_due() {
    if (g_spill_pool_count_approx <= 0)
        return;
    u64 now = GetTickCount64();
    LONG64 last = g_spill_pool_trim_ms;
    if (now - (u64)last < SPILL_POOL_TRIM_STEP_MS ||
        InterlockedCompareExchange64(&g_spill_pool_trim_ms, (LONG64)now, last) != last)
        return;
    IUnknown* to_retire[SPILL_POOL_MAX];
    AcquireSRWLockExclusive(&g_spill_pool_lock);
    u32 retire_n = spill_pool_collect_idle_locked(now, to_retire, ARRAY_COUNT(to_retire));
    ReleaseSRWLockExclusive(&g_spill_pool_lock);
    if (retire_n)
        gpu_retire_batch(to_retire, retire_n);
}

ID3D12CommandAllocator* console_allocator_next_segment(ConsoleCommandAllocator* self) {
    if (!self)
        return nullptr;
    s32 tier = allocator_segment_tier(self->segments_recorded, self->spill_failed);
    if (tier < 0)
        return console_allocator_desktop(self); // primary range, or degraded (sticky until Reset)
    if (!self->spills[tier]) {
        HRESULT hr = S_OK;
        self->spills[tier] = spill_pool_take(self->type, (u32)tier, &hr);
        if (!self->spills[tier] && allocator_spill_may_degrade(hr)) {
            // Optional spill unavailable for plain OOM: carry this allocator's remaining segments
            // on its primary (logged degradation) and stick to that until the next successful
            // Reset, so the failing creation is not retried per segment. Other failures stay
            // explicit (nullptr) below.
            self->spill_failed = true;
            LOG_W("d3d12",
                  "spill command allocator tier %u unavailable (0x%08lx); recording segments of this "
                  "allocator on its primary until its next reset",
                  (u32)tier, (unsigned long)hr);
            return console_allocator_desktop(self);
        }
    }
    return self->spills[tier];
}

void console_allocator_segment_recorded(ConsoleCommandAllocator* self) {
    self->segments_recorded++;
}

// --- memory for AllocateFromCommandAllocatorX ------------------------------------------------------
//
// Titles write constants and small buffers there with the CPU for the GPU to read, as into command
// memory: write-combined GPU memory, chunks of CHUNK_BYTES (or one allocation's size, if larger).

#define CHUNK_BYTES     MiB(1)
#define CHUNK_ALIGNMENT KiB(64)

static u64 chunk_attributes(u32 size) {
    return xmem_d3d_attributes(XMEM_D3D_OBJECT_RESOURCE, XMEM_TYPE_GRAPHICS_WRITECOMBINE, size,
                               CHUNK_ALIGNMENT, false);
}

static void scratch_give_back(ConsoleCommandAllocator* self);

static void allocator_destroy(void* object) {
    ConsoleCommandAllocator* self = (ConsoleCommandAllocator*)object;
    // Titles release allocators once the GPU is done with their recordings, as with the command memory.
    for (u32 i = 0; i < self->chunk_count; i++)
        xmem_free(self->chunks[i].memory, chunk_attributes(self->chunks[i].size));
    free(self->chunks);
    scratch_give_back(self);
    free(self->scratch);
    rt_structures_moved(self->moves);
    self->moves.release();
    for (u32 i = 0; i < self->upload_count; i++) {
        InterlockedAdd64(&g_allocator_upload_bytes, -(LONG64)self->upload[i].size);
        gpu_retire(self->upload[i].buffer); // unmapped with the release
    }
    free(self->upload);
    console_allocator_release_relocations(self);
    free(self->relocation_runs);
    console_allocator_release_pt_pins(self);
    free(self->pt_pins);
    self->pt_pins = nullptr;
    self->pt_pin_capacity = 0;
    for (u32 t = 0; t < ALLOCATOR_SPILL_TIERS; t++) {
        if (self->spills[t]) {
            InterlockedDecrement(&g_allocator_desktop_live);
            gpu_retire(self->spills[t]);
            self->spills[t] = nullptr;
        }
    }
    if (self->desktop) { // retired with the console object
        InterlockedDecrement(&g_allocator_desktop_live);
        self->desktop = nullptr;
    }
    InterlockedDecrement(&g_allocator_live);
}

void* console_allocator_allocate(ConsoleCommandAllocator* self, u32 size, u32 alignment) {
    if (!alignment)
        alignment = 1;
    if ((alignment & (alignment - 1)) || alignment > CHUNK_ALIGNMENT || size > UINT32_MAX - CHUNK_ALIGNMENT) {
        LOG_W("d3d12", "AllocateFromCommandAllocatorX(%u bytes, alignment %u): invalid request", size,
              alignment);
        return nullptr;
    }
    // The current chunk, then the next ones (kept from earlier recordings), then a new one.
    for (;;) {
        if (self->current_chunk < self->chunk_count) {
            AllocatorChunk& c = self->chunks[self->current_chunk];
            u32 at = (u32)ALIGN_UP((u64)self->chunk_used, alignment);
            if ((u64)at + size <= c.size) {
                self->chunk_used = at + size;
                return c.memory + at;
            }
            self->current_chunk++;
            self->chunk_used = 0;
            continue;
        }
        u32 chunk_size = size > CHUNK_BYTES ? (u32)ALIGN_UP((u64)size, CHUNK_ALIGNMENT) : CHUNK_BYTES;
        AllocatorChunk* grown =
            (AllocatorChunk*)realloc(self->chunks, (self->chunk_count + 1) * sizeof(AllocatorChunk));
        if (!grown)
            return nullptr;
        self->chunks = grown;
        u8* memory = (u8*)xmem_alloc(chunk_size, chunk_attributes(chunk_size));
        if (!memory) {
            LOG_E("d3d12", "AllocateFromCommandAllocatorX: no memory for a chunk of %u KiB",
                  chunk_size >> 10);
            return nullptr;
        }
        self->chunks[self->chunk_count++] = {memory, chunk_size};
        // current_chunk == the new chunk's index: the loop allocates from it
    }
}

// --- scratch memory for our own work -------------------------------------------------------------------
//
// Allocators take chunks of whole slots from blocks they all share (hle/d3d12/allocator_scratch.h) and give
// them back when they are reset, so allocators at rest hold none. Requests larger than a block get one of
// their own, which later ones of about that size take over.

struct ScratchBlock {
    ID3D12Resource* buffer; // nullptr: no block here
    u32 size;
    ScratchSlots slots; // blocks larger than usual: the first slot stands for all of it
    u64 emptied_ms;     // when its last chunk came back
};

#define SCRATCH_MAX_BLOCKS 256u

static SRWLOCK g_scratch_lock = SRWLOCK_INIT;
static SRWLOCK g_scratch_grow_lock = SRWLOCK_INIT; // held while making a block; taken before g_scratch_lock
static ScratchBlock g_scratch_blocks[SCRATCH_MAX_BLOCKS];
static u32 g_scratch_block_count; // entries looked at: the last one in use, and those before
static volatile LONG64 g_scratch_trim_ms;

static ID3D12Resource* scratch_buffer(u64 size) {
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* buffer = nullptr;
    HRESULT hr = gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, &desc,
                                                        D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                        nullptr, IID_PPV_ARGS(&buffer));
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E("d3d12", "cannot create %llu KiB of command allocator scratch memory (0x%08lx)", size >> 10,
                  (unsigned long)hr);
        return nullptr;
    }
    gpu_set_name(buffer, "command allocator scratch (%llu KiB)", size >> 10);
    return buffer;
}

// Takes a chunk of `size` bytes (whole slots) from the blocks there are: the first with room, so that later
// ones empty and go.
static bool scratch_take(u32 size, AllocatorScratch* out) {
    bool whole = size > ALLOCATOR_SCRATCH_BLOCK_BYTES;
    u32 slots = whole ? 1 : size / ALLOCATOR_SCRATCH_SLOT_BYTES;
    bool found = false;
    AcquireSRWLockExclusive(&g_scratch_lock);
    for (u32 i = 0; i < g_scratch_block_count && !found; i++) {
        ScratchBlock& b = g_scratch_blocks[i];
        if (!b.buffer || whole != (b.size > ALLOCATOR_SCRATCH_BLOCK_BYTES))
            continue;
        u32 first = 0;
        if (whole)
            found = scratch_slots_empty(b.slots) && b.size >= size && b.size / 2 <= size;
        else
            found = (first = scratch_slots_find(b.slots, slots)) < ALLOCATOR_SCRATCH_BLOCK_SLOTS;
        if (found) {
            scratch_slots_set(&b.slots, first, slots, true);
            *out = {b.buffer, i, (u32)(first * ALLOCATOR_SCRATCH_SLOT_BYTES), whole ? b.size : size, 0};
        }
    }
    ReleaseSRWLockExclusive(&g_scratch_lock);
    return found;
}

// The same, making a block if none has room.
static bool scratch_take_or_grow(u32 size, AllocatorScratch* out) {
    if (scratch_take(size, out))
        return true;
    AcquireSRWLockExclusive(&g_scratch_grow_lock);
    bool ok = scratch_take(size, out); // of a block another thread made meanwhile
    if (!ok) {
        u32 bytes = size > ALLOCATOR_SCRATCH_BLOCK_BYTES ? size : ALLOCATOR_SCRATCH_BLOCK_BYTES;
        ID3D12Resource* buffer = scratch_buffer(bytes);
        if (buffer) {
            AcquireSRWLockExclusive(&g_scratch_lock);
            u32 at = 0;
            while (at < SCRATCH_MAX_BLOCKS && g_scratch_blocks[at].buffer)
                at++;
            if (at < SCRATCH_MAX_BLOCKS) {
                g_scratch_blocks[at] = {buffer, bytes, {}, 0};
                u32 slots = bytes > ALLOCATOR_SCRATCH_BLOCK_BYTES ? 1 : size / ALLOCATOR_SCRATCH_SLOT_BYTES;
                scratch_slots_set(&g_scratch_blocks[at].slots, 0, slots, true);
                if (at >= g_scratch_block_count)
                    g_scratch_block_count = at + 1;
                *out = {buffer, at, 0, size, 0};
                ok = true;
            }
            ReleaseSRWLockExclusive(&g_scratch_lock);
            if (ok) {
                InterlockedAdd64(&g_allocator_scratch_bytes, (LONG64)bytes);
            } else {
                LOG_E_ONCE("d3d12", "too many blocks of command allocator scratch memory");
                buffer->Release();
            }
        }
    }
    ReleaseSRWLockExclusive(&g_scratch_grow_lock);
    return ok;
}

// Lets go of blocks nothing has used for a while; looks about once a second.
static void scratch_trim_if_due() {
    u64 now = GetTickCount64();
    LONG64 last = g_scratch_trim_ms;
    if (now - (u64)last < 1000 || InterlockedCompareExchange64(&g_scratch_trim_ms, (LONG64)now, last) != last)
        return;
    IUnknown* idle[SCRATCH_MAX_BLOCKS];
    u32 idle_count = 0;
    AcquireSRWLockExclusive(&g_scratch_lock);
    u32 used_end = 0;
    for (u32 i = 0; i < g_scratch_block_count; i++) {
        ScratchBlock& b = g_scratch_blocks[i];
        if (b.buffer && scratch_slots_empty(b.slots) && now > b.emptied_ms + ALLOCATOR_SCRATCH_IDLE_MS) {
            InterlockedAdd64(&g_allocator_scratch_bytes, -(LONG64)b.size);
            idle[idle_count++] = b.buffer;
            b.buffer = nullptr;
        }
        if (b.buffer)
            used_end = i + 1;
    }
    g_scratch_block_count = used_end;
    ReleaseSRWLockExclusive(&g_scratch_lock);
    if (idle_count)
        gpu_retire_batch(idle, idle_count);
}

// Gives back all of an allocator's chunks: the GPU is done with its recordings.
static void scratch_give_back(ConsoleCommandAllocator* self) {
    if (!self->scratch_count)
        return;
    u64 now = GetTickCount64();
    AcquireSRWLockExclusive(&g_scratch_lock);
    for (u32 i = 0; i < self->scratch_count; i++) {
        const AllocatorScratch& c = self->scratch[i];
        ScratchBlock& b = g_scratch_blocks[c.block];
        u32 slots = b.size > ALLOCATOR_SCRATCH_BLOCK_BYTES ? 1 : c.size / ALLOCATOR_SCRATCH_SLOT_BYTES;
        scratch_slots_set(&b.slots, c.base / ALLOCATOR_SCRATCH_SLOT_BYTES, slots, false);
        b.emptied_ms = now;
    }
    ReleaseSRWLockExclusive(&g_scratch_lock);
    self->scratch_count = 0;
}

bool console_allocator_scratch(ConsoleCommandAllocator* self, u64 size, ID3D12Resource** buffer,
                               u64* offset) {
    if (size > UINT32_MAX - ALLOCATOR_SCRATCH_SLOT_BYTES)
        return false;
    // The chunk with the least room that is enough: large requests don't strand the rest of earlier chunks.
    AllocatorScratch* best = nullptr;
    u32 best_room = UINT32_MAX;
    for (u32 i = 0; i < self->scratch_count; i++) {
        AllocatorScratch& c = self->scratch[i];
        u64 end = ALIGN_UP((u64)c.used, ALLOCATOR_SCRATCH_ALIGNMENT) + size;
        if (end <= c.size && c.size - (u32)end < best_room) {
            best = &c;
            best_room = c.size - (u32)end;
        }
    }
    if (!best) {
        AllocatorScratch* grown =
            (AllocatorScratch*)realloc(self->scratch, (self->scratch_count + 1) * sizeof(AllocatorScratch));
        if (!grown)
            return false;
        self->scratch = grown;
        best = &grown[self->scratch_count];
        if (!scratch_take_or_grow((u32)ALIGN_UP(size ? size : 1, ALLOCATOR_SCRATCH_SLOT_BYTES), best))
            return false;
        self->scratch_count++;
    }
    u32 at = (u32)ALIGN_UP((u64)best->used, ALLOCATOR_SCRATCH_ALIGNMENT);
    best->used = at + (u32)size;
    *buffer = best->buffer;
    *offset = (u64)best->base + at;
    return true;
}

// --- upload memory for our own work --------------------------------------------------------------------
//
// Small too: 64 bytes per batched indirect record check, made only once a recording needs it.

#define UPLOAD_BYTES KiB(64)

static ID3D12Resource* upload_buffer(u32 size, u8** cpu) {
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    void* mapped = nullptr;
    // Shared attempt policy (gpu/upload_attempt.h): GPU_UPLOAD when supported, then upload heap.
    UploadHeapAttemptSpec specs[3];
    u32 spec_count = upload_heap_attempt_specs(true, false, gpu_upload_heap(), false, specs);
    UploadHeapDeviceCtx ctx = {gpu_device(), &desc, &mapped, true};
    UploadHeapOps ops = {upload_heap_device_create, upload_heap_device_map, upload_heap_device_release,
                         gpu_device_lost, &ctx};
    void* resource = nullptr;
    HRESULT hr = run_upload_heap_attempts(specs, spec_count, ops, &resource, nullptr);
    ID3D12Resource* buffer = (ID3D12Resource*)resource;
    if (FAILED(hr)) {
        if (!gpu_device_lost(hr))
            LOG_E_ONCE("d3d12", "cannot create %u KiB of command allocator upload memory (0x%08lx)",
                       size >> 10, (unsigned long)hr); // retried per ExecuteIndirect: logged once
        return nullptr;
    }
    gpu_set_name(buffer, "command allocator upload (%u KiB)", size >> 10);
    *cpu = (u8*)mapped;
    return buffer;
}

bool console_allocator_upload(ConsoleCommandAllocator* self, u32 size, u32 alignment, u8** cpu,
                              ID3D12Resource** buffer, u64* offset) {
    if (!alignment || (alignment & (alignment - 1)) || alignment > UPLOAD_BYTES ||
        size > UINT32_MAX - UPLOAD_BYTES)
        return false;
    for (;;) {
        if (self->upload_current < self->upload_count) {
            AllocatorUpload& c = self->upload[self->upload_current];
            u64 at = ALIGN_UP((u64)self->upload_used, alignment);
            if (at + size <= c.size) {
                self->upload_used = (u32)(at + size);
                *cpu = c.cpu + at;
                *buffer = c.buffer;
                *offset = at;
                return true;
            }
            self->upload_current++;
            self->upload_used = 0;
            continue;
        }
        u32 chunk_size = size > UPLOAD_BYTES ? (u32)ALIGN_UP((u64)size, UPLOAD_BYTES) : UPLOAD_BYTES;
        AllocatorUpload* grown =
            (AllocatorUpload*)realloc(self->upload, (self->upload_count + 1) * sizeof(AllocatorUpload));
        if (!grown)
            return false;
        self->upload = grown;
        u8* mapped = nullptr;
        ID3D12Resource* b = upload_buffer(chunk_size, &mapped);
        if (!b)
            return false;
        self->upload[self->upload_count++] = {b, mapped, chunk_size};
        InterlockedAdd64(&g_allocator_upload_bytes, (LONG64)chunk_size);
        // upload_current == the new chunk's index: the loop allocates from it
    }
}

u32 console_allocator_upload_room(const ConsoleCommandAllocator* self) {
    if (self->upload_current >= self->upload_count)
        return 0;
    return self->upload[self->upload_current].size - self->upload_used;
}

bool console_allocator_has_pt_pin(const ConsoleCommandAllocator* allocator, u64 address, u64 size) {
    if (!allocator || !allocator->pt_pin_count)
        return false;
    return pt_pin_cache_contains(allocator->pt_pins, allocator->pt_pin_count, allocator->pt_pin_hash, address,
                                 size);
}

void console_allocator_add_pt_pin(ConsoleCommandAllocator* allocator, u64 page_base, u64 page_bytes) {
    if (!allocator || !page_bytes)
        return;
    if (pt_pin_cache_contains(allocator->pt_pins, allocator->pt_pin_count, allocator->pt_pin_hash, page_base,
                              page_bytes)) {
        gpu_page_tables_view_unpin(page_base, page_bytes);
        return;
    }
    if (allocator->pt_pin_count == allocator->pt_pin_capacity) {
        u32 capacity = allocator->pt_pin_capacity ? allocator->pt_pin_capacity * 2 : 32;
        PtPinSpan* grown = (PtPinSpan*)realloc(allocator->pt_pins, capacity * sizeof(PtPinSpan));
        if (!grown)
            FATAL("out of memory tracking allocator page-table pins");
        allocator->pt_pins = grown;
        allocator->pt_pin_capacity = capacity;
    }
    allocator->pt_pins[allocator->pt_pin_count++] = {page_base, page_bytes};
    pt_pin_cache_insert_span(allocator->pt_pin_hash, page_base, page_bytes, allocator->pt_pin_count);
}

void console_allocator_release_pt_pins(ConsoleCommandAllocator* allocator) {
    if (!allocator || !allocator->pt_pin_count)
        return;
    for (u32 i = 0; i < allocator->pt_pin_count; i++)
        gpu_page_tables_view_unpin(allocator->pt_pins[i].base, allocator->pt_pins[i].bytes);
    allocator->pt_pin_count = 0;
    memset(allocator->pt_pin_hash, 0, sizeof(allocator->pt_pin_hash));
}

// --- entries -----------------------------------------------------------------------------------------

HRESULT WINAPI allocator_reset(ConsoleCommandAllocator* self) {
    // Title contract (ID3D12CommandAllocator::Reset): reset only with no recording in progress on
    // this allocator and the GPU (and any parent bundle execution) finished with its recordings --
    // after the fence of its last submission. Nothing internal resets a title allocator: queue
    // backlog and bundle paths record on pool lists or retire per-instance, never Reset this
    // allocator, and their work is covered by that same fence. Driver success is not treated as
    // completion proof beyond this contract.
    //
    // Reset order: normally spill tiers descending (the highest tier present holds the last-used
    // segments, where an active recording shows), then primary (the only one when no spill was
    // used). While spill degradation is sticky the recording ran on the primary, so it resets
    // first instead. Any failure returns its HRESULT with all state held for a retry; only when
    // every Reset succeeds is anything cleared or parked.
    auto reset_spills = [&]() -> HRESULT {
        for (s32 t = (s32)ALLOCATOR_SPILL_TIERS - 1; t >= 0; t--) {
            if (!self->spills[t])
                continue;
            HRESULT shr = self->spills[t]->Reset();
            if (FAILED(shr)) {
                if (!gpu_device_lost(shr))
                    LOG_W_ONCE("d3d12",
                               "spill command allocator tier %u reset failed (0x%08lx); allocator reset aborted",
                               (u32)t, (unsigned long)shr);
                return shr;
            }
        }
        return S_OK;
    };
    HRESULT hr = S_OK;
    if (self->spill_failed)
        hr = self->desktop ? self->desktop->Reset() : S_OK;
    if (SUCCEEDED(hr))
        hr = reset_spills();
    if (!self->spill_failed && SUCCEEDED(hr))
        hr = self->desktop ? self->desktop->Reset() : S_OK;
    if (FAILED(hr))
        return hr;

    // Every Reset succeeded: now clear the allocator memory state and park the (reset) spills.
    self->current_chunk = 0;
    self->chunk_used = 0;
    scratch_give_back(self);
    scratch_trim_if_due();
    rt_structures_moved(self->moves);
    self->upload_current = 0;
    self->upload_used = 0;
    console_allocator_release_relocations(self); // the GPU is done with the tables placed there too
    console_allocator_release_pt_pins(self);
    self->segments_recorded = 0;
    self->spill_failed = false;
    bool parked = false;
    for (u32 t = 0; t < ALLOCATOR_SPILL_TIERS; t++) {
        if (self->spills[t]) {
            ID3D12CommandAllocator* spill = self->spills[t];
            self->spills[t] = nullptr;
            spill_pool_park(self->type, t, spill);
            parked = true;
        }
    }
    if (!parked)
        spill_pool_trim_if_due();
    return hr;
}

static void WINAPI allocator_set_callback_x(ConsoleCommandAllocator* self, ConsoleAllocatorCallback callback,
                                            UINT64 context) {
    self->callback = callback;
    self->callback_context = context;
}

static const ConsoleEntry k_allocator_impl[] = {
    CONSOLE_ENTRY(8, allocator_reset),
    CONSOLE_ENTRY(9, allocator_set_callback_x),
};

void console_command_allocator_init() {
    g_allocator_table = console_build_table("ID3D12CommandAllocator", k_command_allocator_entries,
                                            ARRAY_COUNT(k_command_allocator_entries), k_allocator_impl,
                                            ARRAY_COUNT(k_allocator_impl));
}

HRESULT console_create_command_allocator(ConsoleDevice* device, D3D12_COMMAND_LIST_TYPE type, REFIID iid,
                                         void** out) {
    (void)device;
    ConsoleCommandAllocator* allocator = (ConsoleCommandAllocator*)console_alloc(
        sizeof(ConsoleCommandAllocator), &k_allocator_class, g_allocator_table, nullptr);
    allocator->type = console_desktop_list_type(type);
    allocator->desktop = nullptr;
    for (u32 t = 0; t < ALLOCATOR_SPILL_TIERS; t++)
        allocator->spills[t] = nullptr;
    allocator->spill_failed = false;
    allocator->segments_recorded = 0;
    InterlockedIncrement(&g_allocator_live);
    return console_return(allocator, iid, out);
}
