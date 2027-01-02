#include "gpu/address_directory.h"
#include "gpu/pix_events.h"

#include <intrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "common/profile.h"
#include "core/memory.h"
#include "gpu/page_tables.h"
#include "gpu/shader_programs.h"
#include "shader/translate.h"

// --- layout ------------------------------------------------------------------------------------------

#define BLOCK_ENTRIES (SHADER_DIRECTORY_BLOCK_BYTES / 4)
#define MAX_BLOCKS    64 // block 0 (zeros) and a block per granule in use: 126 GiB of graphics address space
#define CHUNK_ENTRIES 1024 // entries uploaded together (4 KiB)
#define BLOCK_CHUNKS  (BLOCK_ENTRIES / CHUNK_ENTRIES)
#define HEADER_DWORDS (SHADER_DIRECTORY_BLOCKS_OFFSET / 4)
#define GRANULE_DWORD (SHADER_DIRECTORY_GRANULES_OFFSET / 4)
#define BOTTOM_OFFSET ((u64)SHADER_DIRECTORY_BLOCKS_OFFSET + (u64)MAX_BLOCKS * SHADER_DIRECTORY_BLOCK_BYTES)
#define BOTTOM_DWORDS (GPU_DIRECTORY_BOTTOM_ENTRIES * GPU_DIRECTORY_BOTTOM_ENTRY_DWORDS)
#define BOTTOM_CHUNKS 64 // uploaded in 64 parts
#define BOTTOM_CHUNK_DWORDS (BOTTOM_DWORDS / BOTTOM_CHUNKS)
#define DIRECTORY_BYTES     (BOTTOM_OFFSET + (u64)BOTTOM_DWORDS * 4)

static_assert(BOTTOM_CHUNKS <= 64, "the bottom-level table's dirty chunks are bits of a u64");
static_assert(BOTTOM_DWORDS % BOTTOM_CHUNKS == 0, "the bottom-level table's chunks are equal");

static_assert(BLOCK_CHUNKS <= 32, "a block's dirty chunks are bits of a u32");
static_assert(GRANULE_DWORD + SHADER_DIRECTORY_GRANULES + 1 <= HEADER_DWORDS, "the granule table fits");

// Views are raw views of at most 2^27 dwords (the desktop's buffer view limit): a buffer is seen through a
// view per 512 MiB part, and a page's index in its view takes 13 bits of the entry's 16.
#define VIEW_PART_SHIFT 29

// The miss record's copies for the CPU (see gpu_directory_report).
#define REPORT_SLOTS       4
#define REPORT_SLOT_BYTES  1024
#define REPORT_INTERVAL_MS 1000
#define REPORT_BURST_MS    50

static_assert(SHADER_MISS_RECORD_BYTES <= REPORT_SLOT_BYTES, "a copy of the miss record fits a slot");
static_assert(SHADER_MISS_RECORD_BYTES <= SHADER_EAGER_OFFSET, "the miss record ends before the eager units' part");
// Translated programs bound heap slots to view 0 of the directory, the null view (SHADER_HEAP_NULL_SLOT).
static_assert(GPU_DIRECTORY_VIEW_BASE == SHADER_HEAP_NULL_SLOT, "the heap's null slot is directory view 0");
static constexpr u32 KNOWN_UNMAPPED_VIEW = SHADER_NULL_RAW_UAV + 1 - GPU_DIRECTORY_VIEW_BASE;
static constexpr u32 FIRST_BUFFER_VIEW = KNOWN_UNMAPPED_VIEW + 1;
static_assert(FIRST_BUFFER_VIEW < GPU_DIRECTORY_FIRST_STRUCTURE_VIEW);
static_assert(GPU_DIRECTORY_VIEWS <= SHADER_DIRECTORY_DESCRIPTORS,
              "the descriptor shadow's entry names no view");

// Programs already reported for stores through views registered read-only (see report_write_misses).
#define MAX_REPORTED_PROGRAMS 256

struct View {
    ID3D12Resource* buffer; // a reference of ours, null for a free slot
    u32 part;               // which 512 MiB of it
    u32 users;              // entries naming it
    GpuRetirePoint freed;   // free slots: when the GPU is done with work that may still read the view
    bool used;              // ever held a view (else free right away)
};

// A view of a desktop acceleration structure (GPU_DIRECTORY_FIRST_STRUCTURE_VIEW on).
struct StructureView {
    u64 address;          // the title structure it is for, 0 for a free view
    u64 location;         // the desktop structure it views
    GpuRetirePoint freed; // free views: when the GPU is done with work that may still trace it
    bool used;            // ever held a view
};

static_assert(GPU_DIRECTORY_FIRST_STRUCTURE_VIEW > 0 && SHADER_RT_EMPTY_VIEW == GPU_DIRECTORY_VIEWS - 1,
              "structure views are the directory's last");
static_assert(SHADER_RT_TABLE_OFFSET >= (SHADER_DIRECTORY_GRANULES_OFFSET + 4 * (SHADER_DIRECTORY_GRANULES + 1)) &&
                  SHADER_RT_TABLE_OFFSET + SHADER_RT_TABLE_ENTRIES * 8 <= SHADER_DIRECTORY_BLOCKS_OFFSET,
              "the structure table is in the header, after the granule table");

#define MAX_HEAPS 16

// Descriptor heap memory read from the shadow (gpu_directory_add_descriptors): title pages [first, end).
struct DescriptorPages {
    u64 first;
    u64 end;
};
#define MAX_DESCRIPTOR_RANGES MAX_HEAPS

static struct {
    SRWLOCK lock;
    ID3D12Resource* directory;
    ID3D12Resource* misses;
    u64 directory_va;
    u64 misses_va;
    ID3D12Resource* misses_zeros; // what clears the miss record
    ID3D12Resource* readback;
    u32* copies;                      // the readback's slots, mapped
    ID3D12DescriptorHeap* views_heap; // CPU-only: each view as written into the shader-visible heaps
    u64 views_cpu;
    u32 stride;
    View views[GPU_DIRECTORY_VIEWS];
    StructureView structures[GPU_DIRECTORY_STRUCTURE_VIEWS];
    bool structure_views; // the device traces rays: the structure views hold views
    u32 views_high; // slots below it have been used
    u32 last_view;  // the view the last change named (changes come in runs over one buffer)
    ID3D12DescriptorHeap* heaps[MAX_HEAPS];
    u32 heap_count;
    DescriptorPages descriptors[MAX_DESCRIPTOR_RANGES];
    u32 descriptor_count;
    // The CPU's copy: the header (view base, granule table) and the blocks, with what changed since the
    // last upload.
    u32 header[HEADER_DWORDS];
    bool header_dirty;
    // The top-level structure table went up with the header once; since, lists change its entries
    // themselves, in queue order (gpu_directory_record_structure), and uploads leave it out.
    bool structure_table_uploaded;
    u32* blocks[MAX_BLOCKS];
    u32 block_count;
    u32 dirty[MAX_BLOCKS]; // per block, a bit per chunk
    u32* bottom;           // the bottom-level structure table (BOTTOM_DWORDS)
    u64 bottom_dirty;      // a bit per chunk
    bool pending;
    // Reports.
    volatile s64 next_report;
    volatile long next_slot;
    volatile long reported_tags[MAX_REPORTED_PROGRAMS]; // code tags, 0 where free
    volatile long known_unmapped_count;
    volatile LONG64 mapping_gen;
} g_dir = {SRWLOCK_INIT};

static void on_mapping_changed(const MemChange* changes, u32 count);

static ID3D12Resource* create_buffer(D3D12_HEAP_TYPE type, u64 size, D3D12_RESOURCE_FLAGS flags,
                                     const char* name) {
    D3D12_HEAP_PROPERTIES heap = {type};
    D3D12_RESOURCE_DESC1 desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ID3D12Resource* buffer = nullptr;
    if (FAILED(gpu_device()->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                      D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0,
                                                      nullptr, IID_PPV_ARGS(&buffer))))
        return nullptr;
    gpu_set_name(buffer, "%s", name);
    return buffer;
}

void gpu_directory_init() {
    ID3D12Device13* device = gpu_device();
    if (!device || g_dir.directory)
        return;
    D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, GPU_DIRECTORY_VIEWS,
                                     D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ID3D12Resource* directory = create_buffer(D3D12_HEAP_TYPE_DEFAULT, DIRECTORY_BYTES,
                                              D3D12_RESOURCE_FLAG_NONE, "address directory");
    g_dir.misses = create_buffer(D3D12_HEAP_TYPE_DEFAULT, SHADER_MISS_BUFFER_BYTES,
                                 D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, "address directory misses");
    g_dir.misses_zeros = create_buffer(D3D12_HEAP_TYPE_UPLOAD, REPORT_SLOT_BYTES, D3D12_RESOURCE_FLAG_NONE,
                                       "address directory miss record zeros");
    g_dir.readback = create_buffer(D3D12_HEAP_TYPE_READBACK, REPORT_SLOTS * REPORT_SLOT_BYTES,
                                   D3D12_RESOURCE_FLAG_NONE, "address directory miss copies");
    void* copies = nullptr;
    void* zeros = nullptr;
    g_dir.bottom = (u32*)calloc(BOTTOM_DWORDS, sizeof(u32));
    if (!directory || !g_dir.bottom || !g_dir.misses || !g_dir.misses_zeros || !g_dir.readback ||
        FAILED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_dir.views_heap))) ||
        FAILED(g_dir.readback->Map(0, nullptr, &copies)) ||
        FAILED(g_dir.misses_zeros->Map(0, nullptr, &zeros))) {
        LOG_E("gpu", "cannot create the address directory; translated programs reading memory at computed "
                     "addresses read zeros");
        if (directory)
            directory->Release();
        return;
    }
    // Computed shader addresses and ray queries share this lookup, not the diagnostic copies.
    gpu_prioritize(directory, D3D12_RESIDENCY_PRIORITY_HIGH);
    memset(copies, 0, REPORT_SLOTS * REPORT_SLOT_BYTES);
    memset(zeros, 0, REPORT_SLOT_BYTES);
    g_dir.copies = (u32*)copies;
    // Process-lifetime CPU mappings (see page_tables.cpp): registered, never unregistered.
    mem_audit_register_range(copies, REPORT_SLOTS * REPORT_SLOT_BYTES, MEM_AUDIT_STAGING_RING);
    mem_audit_register_range(zeros, REPORT_SLOT_BYTES, MEM_AUDIT_STAGING_RING);
    g_dir.views_cpu = g_dir.views_heap->GetCPUDescriptorHandleForHeapStart().ptr;
    g_dir.stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    // View 0, the null view, and KNOWN_UNMAPPED_VIEW (a permanent null raw SRV for pages confirmed
    // unmapped so they stop re-missing and starving valid unrouted pages): reads through both return zeros.
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    device->CreateShaderResourceView(nullptr, &d, {g_dir.views_cpu});
    device->CreateShaderResourceView(nullptr, &d, {g_dir.views_cpu + (u64)KNOWN_UNMAPPED_VIEW * g_dir.stride});
    // The null structure, and the structure views until they hold one: rays through them miss. Devices
    // without ray tracing can't make such views; no program traces rays there.
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5 = {};
    g_dir.structure_views =
        SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof(o5))) &&
        o5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1;
    for (u32 v = GPU_DIRECTORY_FIRST_STRUCTURE_VIEW; v <= SHADER_RT_EMPTY_VIEW && g_dir.structure_views; v++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC n = {};
        n.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
        n.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        device->CreateShaderResourceView(nullptr, &n, {g_dir.views_cpu + (u64)v * g_dir.stride});
    }
    // Free structure table entries name the empty structure: a key matching one (0, from a null descriptor)
    // traces the null structure rather than view 0, which isn't one.
    for (u32 e = 0; e < SHADER_RT_TABLE_ENTRIES; e++)
        g_dir.header[SHADER_RT_TABLE_OFFSET / 4 + e * 2 + 1] = SHADER_RT_EMPTY_VIEW;
    g_dir.views[0].used = true;
    g_dir.views[KNOWN_UNMAPPED_VIEW].used = true;
    g_dir.views_high = FIRST_BUFFER_VIEW;
    g_dir.block_count = 1; // block 0: zeros
    g_dir.header[0] = GPU_DIRECTORY_VIEW_BASE;
    g_dir.header_dirty = true;
    g_dir.bottom_dirty = ~0ull >> (64 - BOTTOM_CHUNKS); // the buffer starts out undefined
    g_dir.pending = true;
    g_dir.directory_va = directory->GetGPUVirtualAddress();
    g_dir.misses_va = g_dir.misses->GetGPUVirtualAddress();
    g_dir.directory = directory; // published last
    mem_add_mapping_listener(on_mapping_changed);
}

u64 gpu_directory_address() {
    return g_dir.directory ? g_dir.directory_va : 0;
}

ID3D12Resource* gpu_directory_misses_buffer() {
    return g_dir.directory ? g_dir.misses : nullptr;
}

u64 gpu_directory_misses_address() {
    return g_dir.directory ? g_dir.misses_va : 0;
}

// Writes view `slot` into heap `heap`. Directory lock held.
static void copy_view(ID3D12DescriptorHeap* heap, u32 slot) {
    u64 at =
        heap->GetCPUDescriptorHandleForHeapStart().ptr + (u64)(GPU_DIRECTORY_VIEW_BASE + slot) * g_dir.stride;
    gpu_device()->CopyDescriptorsSimple(1, {at}, {g_dir.views_cpu + (u64)slot * g_dir.stride},
                                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

// A null raw view at `slot` of `heap`.
static void write_null_view(ID3D12DescriptorHeap* heap, u32 slot) {
    u32 stride = gpu_device()->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    u64 at = heap->GetCPUDescriptorHandleForHeapStart().ptr + (u64)slot * stride;
    gpu_device()->CreateShaderResourceView(nullptr, &d, {at});
}

u32 gpu_directory_heap_size() {
    return gpu_read_views() ? SHADER_READ_VIEW_HEAP_SIZE : GPU_DIRECTORY_HEAP_SIZE;
}

void gpu_directory_add_heap(ID3D12DescriptorHeap* heap) {
    u32 stride = gpu_device()->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    u64 base = heap->GetCPUDescriptorHandleForHeapStart().ptr;
    auto null_uav = [&](u32 slot, DXGI_FORMAT format) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC view = {};
        view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        view.Format = format;
        view.Buffer.NumElements = 1;
        if (format == DXGI_FORMAT_R32_TYPELESS)
            view.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        gpu_device()->CreateUnorderedAccessView(nullptr, nullptr, &view, {base + (u64)slot * stride});
    };
    null_uav(SHADER_NULL_FLOAT_UAV, DXGI_FORMAT_R32G32B32A32_FLOAT);
    null_uav(SHADER_NULL_UINT_UAV, DXGI_FORMAT_R32G32B32A32_UINT);
    null_uav(SHADER_NULL_RAW_UAV, DXGI_FORMAT_R32_TYPELESS);
    if (gpu_read_views())
        write_null_view(heap, SHADER_READ_VIEW_OFFSET + SHADER_HEAP_NULL_SLOT);
    if (!g_dir.directory) {
        // View 0 is where translated programs send heap slots past the title's: it must hold a view even
        // when the directory failed to start.
        write_null_view(heap, SHADER_HEAP_NULL_SLOT);
        return;
    }
    AcquireSRWLockExclusive(&g_dir.lock);
    if (g_dir.heap_count < MAX_HEAPS) {
        g_dir.heaps[g_dir.heap_count++] = heap;
        // Every slot ever used: free slots keep their last view, which work submitted before may still read.
        copy_view(heap, 0);
        copy_view(heap, KNOWN_UNMAPPED_VIEW);
        for (u32 i = FIRST_BUFFER_VIEW; i < g_dir.views_high; i++)
            copy_view(heap, i);
        for (u32 v = GPU_DIRECTORY_FIRST_STRUCTURE_VIEW; v <= SHADER_RT_EMPTY_VIEW && g_dir.structure_views; v++)
            copy_view(heap, v);
    } else {
        // Its view slots get null views: an unwritten descriptor isn't safe to read through.
        u64 at = heap->GetCPUDescriptorHandleForHeapStart().ptr + (u64)GPU_DIRECTORY_VIEW_BASE * g_dir.stride;
        copy_view(heap, 0);
        for (u32 i = KNOWN_UNMAPPED_VIEW; i < GPU_DIRECTORY_VIEWS; i++)
            gpu_device()->CopyDescriptorsSimple(1, {at + (u64)i * g_dir.stride}, {g_dir.views_cpu},
                                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        LOG_E("gpu",
              "more than %u shader-visible resource heaps: translated programs bound to the others read "
              "memory at computed addresses as zeros",
              MAX_HEAPS);
    }
    ReleaseSRWLockExclusive(&g_dir.lock);
}

void gpu_directory_remove_heap(ID3D12DescriptorHeap* heap) {
    AcquireSRWLockExclusive(&g_dir.lock);
    for (u32 i = 0; i < g_dir.heap_count; i++)
        if (g_dir.heaps[i] == heap) {
            g_dir.heaps[i] = g_dir.heaps[--g_dir.heap_count];
            break;
        }
    ReleaseSRWLockExclusive(&g_dir.lock);
}

// The view of part `part` of `buffer`, made if there is none; 0 if no slot is free. Directory lock held.
static u32 view_of(ID3D12Resource* buffer, u32 part) {
    const View& last = g_dir.views[g_dir.last_view];
    if (last.buffer == buffer && last.part == part)
        return g_dir.last_view;
    u32 free_slot = 0;
    for (u32 i = FIRST_BUFFER_VIEW; i < g_dir.views_high; i++) {
        const View& v = g_dir.views[i];
        if (v.buffer == buffer && v.part == part)
            return g_dir.last_view = i;
        if (!v.buffer && !free_slot && gpu_retire_point_reached(v.freed))
            free_slot = i;
    }
    if (!free_slot && g_dir.views_high < GPU_DIRECTORY_FIRST_STRUCTURE_VIEW)
        free_slot = g_dir.views_high++;
    if (!free_slot) {
        LOG_W_ONCE("gpu", "the address directory is out of views; pages of further buffers read as zeros");
        return 0;
    }
    u64 width = buffer->GetDesc().Width;
    u64 first = (u64)part << VIEW_PART_SHIFT;
    u64 bytes = width - first < (1ull << VIEW_PART_SHIFT) ? width - first : (1ull << VIEW_PART_SHIFT);
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Buffer.FirstElement = first / 4;
    d.Buffer.NumElements = (u32)(bytes / 4);
    d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    gpu_device()->CreateShaderResourceView(buffer, &d, {g_dir.views_cpu + (u64)free_slot * g_dir.stride});
    // The slot is free of earlier work (its retire point passed): the heaps' copies can change now.
    for (u32 h = 0; h < g_dir.heap_count; h++)
        copy_view(g_dir.heaps[h], free_slot);
    buffer->AddRef(); // views name the buffer as long as entries do
    View& v = g_dir.views[free_slot];
    v.buffer = buffer;
    v.part = part;
    v.users = 0;
    v.used = true;
    return g_dir.last_view = free_slot;
}

// An entry stops naming view `slot`. Directory lock held.
static void release_view(u32 slot) {
    if (slot == 0 || slot == KNOWN_UNMAPPED_VIEW || slot >= GPU_DIRECTORY_VIEWS) // null views, descriptor shadow
        return;
    View& v = g_dir.views[slot];
    if (!v.buffer || --v.users)
        return;
    gpu_retire_point(&v.freed); // work submitted until now may still read through the view
    gpu_retire(v.buffer);
    v.buffer = nullptr;
    if (g_dir.last_view == slot)
        g_dir.last_view = 0;
}

static bool descriptor_page(u64 page) {
    for (u32 i = 0; i < g_dir.descriptor_count; i++)
        if (page >= g_dir.descriptors[i].first && page < g_dir.descriptors[i].end)
            return true;
    return false;
}

// Sets the entry of title page `page` (its granule below SHADER_DIRECTORY_GRANULES) to `entry`, which names
// view `view` (0: none) and takes a user of it. Directory lock held.
static void put_entry(u64 page, u32 entry, u32 view) {
    u64 granule = page >> (SHADER_DIRECTORY_GRANULE_SHIFT - SHADER_DIRECTORY_PAGE_SHIFT);
    u32& block = g_dir.header[GRANULE_DWORD + granule];
    if (!block && entry) {
        u32* entries = g_dir.block_count < MAX_BLOCKS ? (u32*)calloc(BLOCK_ENTRIES, sizeof(u32)) : nullptr;
        if (entries) {
            g_dir.blocks[g_dir.block_count] = entries;
            block = g_dir.block_count++;
            g_dir.header_dirty = true;
            g_dir.pending = true;
        } else {
            LOG_W_ONCE("gpu",
                       "the address directory has no room for granule 0x%llx; translated programs read "
                       "its pages as zeros",
                       granule << SHADER_DIRECTORY_GRANULE_SHIFT);
        }
    }
    if (block) {
        u32 at = (u32)(page % BLOCK_ENTRIES);
        u32& e = g_dir.blocks[block][at];
        if (e != entry) {
            constexpr u32 k_unmapped_entry = KNOWN_UNMAPPED_VIEW << 16;
            if (e == k_unmapped_entry)
                InterlockedDecrement(&g_dir.known_unmapped_count);
            if (entry == k_unmapped_entry)
                InterlockedIncrement(&g_dir.known_unmapped_count);
            if (view)
                g_dir.views[view].users++;
            release_view(e >> 16);
            e = entry;
            g_dir.dirty[block] |= 1u << (at / CHUNK_ENTRIES);
            g_dir.pending = true;
        }
    }
    // A view made for an entry that didn't keep it (no block) has no users: dropped again.
    if (view && !g_dir.views[view].users) {
        g_dir.views[view].users = 1;
        release_view(view);
    }
}

void gpu_directory_add_descriptors(u64 address, u64 bytes) {
    u64 first = address >> SHADER_DIRECTORY_PAGE_SHIFT;
    u64 end = (address + bytes) >> SHADER_DIRECTORY_PAGE_SHIFT; // whole pages only: slots past `bytes` aren't
    if (!g_dir.directory || end <= first)                       // the shadow's
        return;
    if ((address & 0xFFFF) || end - first > 0xFFFF ||
        (end - 1) >> (SHADER_DIRECTORY_GRANULE_SHIFT - SHADER_DIRECTORY_PAGE_SHIFT) >=
            SHADER_DIRECTORY_GRANULES) {
        LOG_W("gpu",
              "descriptor heap memory at 0x%llx (%llu bytes) can't be read from the descriptor shadow; "
              "translated programs reading descriptors there by address read its bytes",
              address, bytes);
        return;
    }
    AcquireSRWLockExclusive(&g_dir.lock);
    if (g_dir.descriptor_count < MAX_DESCRIPTOR_RANGES) {
        g_dir.descriptors[g_dir.descriptor_count++] = {first, end};
        // Translated programs read the shadow of the heap they are bound to.
        if (g_dir.descriptor_count == 2)
            LOG_W_ONCE("gpu", "more than one shader-visible resource heap: descriptors read by address in a "
                              "heap other than the bound one read the bound one's");
        for (u64 p = first; p < end; p++)
            put_entry(p, SHADER_DIRECTORY_DESCRIPTORS << 16 | (u32)(p - first), 0);
    }
    ReleaseSRWLockExclusive(&g_dir.lock);
}

void gpu_directory_remove_descriptors(u64 address) {
    u64 first = address >> SHADER_DIRECTORY_PAGE_SHIFT;
    AcquireSRWLockExclusive(&g_dir.lock);
    for (u32 i = 0; i < g_dir.descriptor_count; i++) {
        if (g_dir.descriptors[i].first != first)
            continue;
        for (u64 p = first; p < g_dir.descriptors[i].end; p++)
            put_entry(p, 0, 0);
        g_dir.descriptors[i] = g_dir.descriptors[--g_dir.descriptor_count];
        break;
    }
    ReleaseSRWLockExclusive(&g_dir.lock);
}

void gpu_directory_set(u64 address, ID3D12Resource* buffer, u64 offset) {
    if (!g_dir.directory)
        return;
    u64 page = address >> SHADER_DIRECTORY_PAGE_SHIFT;
    u64 granule = address >> SHADER_DIRECTORY_GRANULE_SHIFT;
    if (granule >= SHADER_DIRECTORY_GRANULES)
        return; // nothing is read there (translated programs read past the granules as zeros)
    AcquireSRWLockExclusive(&g_dir.lock);
    if (descriptor_page(page)) {
        ReleaseSRWLockExclusive(&g_dir.lock);
        return;
    }
    u32 entry = 0, view = 0;
    if (buffer && (offset & 0xFFFF)) {
        LOG_W_ONCE("gpu",
                   "title page 0x%llx sits at 0x%llx in its buffer, off a page boundary: translated "
                   "programs read it as zeros",
                   address, offset);
    } else if (buffer) {
        view = view_of(buffer, (u32)(offset >> VIEW_PART_SHIFT));
        if (view)
            entry = view << 16 | (u32)((offset & ((1ull << VIEW_PART_SHIFT) - 1)) >> 16);
    }
    put_entry(page, entry, view);
    ReleaseSRWLockExclusive(&g_dir.lock);
}

bool gpu_directory_pending() {
    return g_dir.directory && g_dir.pending;
}

// --- acceleration structures --------------------------------------------------------------------------

// The table entry of title structure key `key` (address >> 8): the matching one of the probed entries,
// else (with `free_ok`) the first free one, else ~0u. Directory lock held.
static u32 structure_entry(u32 key, bool free_ok) {
    u32 start = (key * SHADER_DIRECTORY_MISS_HASH) >> (32 - SHADER_RT_TABLE_BITS);
    u32 free_entry = ~0u;
    for (u32 p = 0; p < SHADER_RT_PROBES; p++) {
        u32 e = (start + p) & (SHADER_RT_TABLE_ENTRIES - 1);
        u32 at = SHADER_RT_TABLE_OFFSET / 4 + e * 2;
        if (g_dir.header[at] == key)
            return e;
        if (!g_dir.header[at] && free_entry == ~0u)
            free_entry = e;
    }
    return free_ok ? free_entry : ~0u;
}

// A view of the structure at `location` for title structure `address`; 0 if none is free. Directory lock
// held.
static u32 structure_view(u64 address, u64 location) {
    for (u32 i = 0; i < GPU_DIRECTORY_STRUCTURE_VIEWS; i++) {
        StructureView& s = g_dir.structures[i];
        if (s.address || (s.used && !gpu_retire_point_reached(s.freed)))
            continue;
        u32 view = GPU_DIRECTORY_FIRST_STRUCTURE_VIEW + i;
        D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
        d.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.RaytracingAccelerationStructure.Location = location;
        gpu_device()->CreateShaderResourceView(nullptr, &d, {g_dir.views_cpu + (u64)view * g_dir.stride});
        // The view is free of earlier work (its retire point passed): the heaps' copies can change now.
        for (u32 h = 0; h < g_dir.heap_count; h++)
            copy_view(g_dir.heaps[h], view);
        s.address = address;
        s.location = location;
        s.used = true;
        return view;
    }
    return 0;
}

void gpu_directory_release_structure_view(u32 view) {
    if (view < GPU_DIRECTORY_FIRST_STRUCTURE_VIEW || view >= SHADER_RT_EMPTY_VIEW)
        return;
    AcquireSRWLockExclusive(&g_dir.lock);
    StructureView& s = g_dir.structures[view - GPU_DIRECTORY_FIRST_STRUCTURE_VIEW];
    s.address = 0;
    gpu_retire_point(&s.freed); // work submitted until now may still trace through it
    ReleaseSRWLockExclusive(&g_dir.lock);
}

u32 gpu_directory_record_structure(ID3D12GraphicsCommandList2* list, u64 address, u64 location) {
    if (!g_dir.directory || !g_dir.structure_views)
        return 0;
    u32 key = (u32)(address >> 8);
    if (!key)
        return 0;
    AcquireSRWLockExclusive(&g_dir.lock);
    u32 e = structure_entry(key, location != 0);
    if (e == ~0u) {
        ReleaseSRWLockExclusive(&g_dir.lock);
        if (location)
            LOG_W_ONCE("gpu",
                       "no room for more top-level acceleration structures; rays through further ones miss");
        return 0;
    }
    u32 at = SHADER_RT_TABLE_OFFSET / 4 + e * 2;
    u32 old = g_dir.header[at] == key ? g_dir.header[at + 1] : 0;
    bool kept = old >= GPU_DIRECTORY_FIRST_STRUCTURE_VIEW && old < SHADER_RT_EMPTY_VIEW && location &&
                g_dir.structures[old - GPU_DIRECTORY_FIRST_STRUCTURE_VIEW].location == location;
    u32 view = kept ? old : location ? structure_view(address, location) : 0;
    g_dir.header[at] = view ? key : 0;
    g_dir.header[at + 1] = view ? view : SHADER_RT_EMPTY_VIEW;
    // Written by the list after its work so far is done: rays of work before trace what the entry named,
    // those after the structure built. (Entries the list keeps are written again: the list may run after
    // another that changed them.)
    u64 entry = g_dir.directory->GetGPUVirtualAddress() + SHADER_RT_TABLE_OFFSET + (u64)e * 8;
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER params[2] = {{entry, g_dir.header[at]},
                                                      {entry + 4, g_dir.header[at + 1]}};
    D3D12_WRITEBUFFERIMMEDIATE_MODE modes[2] = {D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
                                                D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT};
    list->WriteBufferImmediate(2, params, modes);
    ReleaseSRWLockExclusive(&g_dir.lock);
    if (location && !view)
        LOG_W_ONCE("gpu", "no room for more top-level acceleration structures; rays through further ones miss");
    return kept ? 0 : old >= GPU_DIRECTORY_FIRST_STRUCTURE_VIEW && old < SHADER_RT_EMPTY_VIEW ? old : 0;
}

u64 gpu_directory_bottom_offset() {
    return BOTTOM_OFFSET;
}

bool gpu_directory_set_bottom(u64 address, u64 location, u64 nodes) {
    if (!g_dir.directory)
        return false;
    u32 key = (u32)(address >> 8);
    u32 lo = (u32)address, hi = (u32)(address >> 32);
    AcquireSRWLockExclusive(&g_dir.lock);
    u32 start = (key * SHADER_DIRECTORY_MISS_HASH) >> (32 - GPU_DIRECTORY_BOTTOM_BITS);
    u32 found = ~0u, free_entry = ~0u;
    for (u32 p = 0; p < GPU_DIRECTORY_BOTTOM_PROBES; p++) {
        u32 e = (start + p) & (GPU_DIRECTORY_BOTTOM_ENTRIES - 1);
        const u32* entry = &g_dir.bottom[e * GPU_DIRECTORY_BOTTOM_ENTRY_DWORDS];
        if (entry[0] == lo && entry[1] == hi) {
            found = e;
            break;
        }
        if (free_entry == ~0u && (entry[0] == GPU_DIRECTORY_BOTTOM_FREED || (!entry[0] && !entry[1])))
            free_entry = e;
        if (!entry[0] && !entry[1])
            break; // lookups stop at an entry never used: the address is in none past it
    }
    u32 e = found != ~0u ? found : location ? free_entry : ~0u;
    if (e != ~0u) {
        u32* entry = &g_dir.bottom[e * GPU_DIRECTORY_BOTTOM_ENTRY_DWORDS];
        entry[0] = location ? lo : GPU_DIRECTORY_BOTTOM_FREED;
        entry[1] = location ? hi : 0;
        entry[2] = (u32)location;
        entry[3] = (u32)(location >> 32);
        entry[4] = location ? (u32)nodes : 0;
        entry[5] = location ? (u32)(nodes >> 32) : 0;
        g_dir.bottom_dirty |= 1ull << (e * GPU_DIRECTORY_BOTTOM_ENTRY_DWORDS / BOTTOM_CHUNK_DWORDS);
        g_dir.pending = true;
    }
    ReleaseSRWLockExclusive(&g_dir.lock);
    bool ok = e != ~0u || !location;
    if (!ok)
        LOG_W_ONCE("gpu", "the bottom-level acceleration structure table is full; instances of further "
                          "structures are left out of top-level builds");
    return ok;
}

bool gpu_directory_record(ID3D12GraphicsCommandList* list, GpuRing* staging) {
    if (!g_dir.directory)
        return false;
    AcquireSRWLockExclusive(&g_dir.lock);
    u64 bytes = g_dir.header_dirty ? SHADER_DIRECTORY_BLOCKS_OFFSET : 0;
    for (u32 b = 1; b < g_dir.block_count; b++) {
        u32 dm = g_dir.dirty[b];
        if (dm)
            bytes += (u64)__popcnt(dm) * (CHUNK_ENTRIES * 4);
    }
    if (g_dir.bottom_dirty)
        bytes += (u64)__popcnt64(g_dir.bottom_dirty) * (BOTTOM_CHUNK_DWORDS * 4);
    u64 at = 0;
    bool recorded = bytes && gpu_ring_alloc(staging, bytes, 256, &at);
    if (recorded) {
        SLUDGE_PIX_GPU(list, "Coherence/Upload address directory");
        if (g_dir.header_dirty) {
            memcpy(staging->mapped + at, g_dir.header, SHADER_DIRECTORY_BLOCKS_OFFSET);
            if (g_dir.structure_table_uploaded) {
                // Around the structure table: the copy's entries may be ahead of the queues' (see
                // gpu_directory_record_structure).
                const u64 table_end = SHADER_RT_TABLE_OFFSET + SHADER_RT_TABLE_ENTRIES * 8;
                list->CopyBufferRegion(g_dir.directory, 0, staging->buffer, at, SHADER_RT_TABLE_OFFSET);
                list->CopyBufferRegion(g_dir.directory, table_end, staging->buffer, at + table_end,
                                       SHADER_DIRECTORY_BLOCKS_OFFSET - table_end);
            } else {
                list->CopyBufferRegion(g_dir.directory, 0, staging->buffer, at,
                                       SHADER_DIRECTORY_BLOCKS_OFFSET);
                g_dir.structure_table_uploaded = true;
            }
            at += SHADER_DIRECTORY_BLOCKS_OFFSET;
        }
        for (u32 b = 1; b < g_dir.block_count; b++) {
            u32 dm = g_dir.dirty[b];
            if (!dm)
                continue;
            while (dm) {
                unsigned long c = 0;
                _BitScanForward(&c, dm);
                dm &= dm - 1;
                memcpy(staging->mapped + at, &g_dir.blocks[b][c * CHUNK_ENTRIES], CHUNK_ENTRIES * 4);
                list->CopyBufferRegion(g_dir.directory,
                                       SHADER_DIRECTORY_BLOCKS_OFFSET +
                                           (u64)b * SHADER_DIRECTORY_BLOCK_BYTES + (u64)c * CHUNK_ENTRIES * 4,
                                       staging->buffer, at, CHUNK_ENTRIES * 4);
                at += CHUNK_ENTRIES * 4;
            }
            g_dir.dirty[b] = 0;
        }
        u64 bdm = g_dir.bottom_dirty;
        while (bdm) {
            unsigned long c = 0;
            _BitScanForward64(&c, bdm);
            bdm &= bdm - 1;
            memcpy(staging->mapped + at, &g_dir.bottom[c * BOTTOM_CHUNK_DWORDS], BOTTOM_CHUNK_DWORDS * 4);
            list->CopyBufferRegion(g_dir.directory, BOTTOM_OFFSET + (u64)c * BOTTOM_CHUNK_DWORDS * 4,
                                   staging->buffer, at, BOTTOM_CHUNK_DWORDS * 4);
            at += BOTTOM_CHUNK_DWORDS * 4;
        }
        g_dir.bottom_dirty = 0;
        g_dir.header_dirty = false;
        g_dir.pending = false;
    } else if (!bytes) {
        g_dir.pending = false;
    }
    ReleaseSRWLockExclusive(&g_dir.lock);
    return recorded;
}

// --- misses ------------------------------------------------------------------------------------------

static void buffer_barrier(ID3D12GraphicsCommandList7* list, ID3D12Resource* buffer,
                           D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_ACCESS access_before,
                           D3D12_BARRIER_SYNC sync_after, D3D12_BARRIER_ACCESS access_after) {
    D3D12_BUFFER_BARRIER b = {sync_before, sync_after, access_before, access_after, buffer, 0, UINT64_MAX};
    D3D12_BARRIER_GROUP group = {};
    group.Type = D3D12_BARRIER_TYPE_BUFFER;
    group.NumBarriers = 1;
    group.pBufferBarriers = &b;
    list->Barrier(1, &group);
}

// Hands the pages the copies of the miss record noted to the page tables, and clears the copies. Each copy
// holds the pages noted between two clears of the record; one the GPU hasn't made yet holds nothing new
// (cleared after the last look), and a page lost to a copy landing while it is read misses again later.
static void on_mapping_changed(const MemChange* changes, u32 count) {
    InterlockedIncrement64(&g_dir.mapping_gen);
    if (!g_dir.directory || !g_dir.known_unmapped_count)
        return;
    constexpr u32 k_unmapped_entry = KNOWN_UNMAPPED_VIEW << 16;
    AcquireSRWLockExclusive(&g_dir.lock);
    for (u32 i = 0; i < count && g_dir.known_unmapped_count; i++) {
        u64 start = (u64)changes[i].base;
        u64 end = start + changes[i].size;
        if (end < start)
            end = ~0ull;
        u64 first_page = start >> SHADER_DIRECTORY_PAGE_SHIFT;
        u64 last_page = (end + ((1ull << SHADER_DIRECTORY_PAGE_SHIFT) - 1)) >> SHADER_DIRECTORY_PAGE_SHIFT;
        for (u64 page = first_page; page < last_page;) {
            u64 granule = page >> (SHADER_DIRECTORY_GRANULE_SHIFT - SHADER_DIRECTORY_PAGE_SHIFT);
            if (granule >= SHADER_DIRECTORY_GRANULES)
                break;
            u32 block = g_dir.header[GRANULE_DWORD + granule];
            u64 granule_end = (granule + 1) << (SHADER_DIRECTORY_GRANULE_SHIFT - SHADER_DIRECTORY_PAGE_SHIFT);
            u64 stop = last_page < granule_end ? last_page : granule_end;
            if (block) {
                for (u64 p = page; p < stop; p++) {
                    u32 at = (u32)(p % BLOCK_ENTRIES);
                    if (g_dir.blocks[block][at] == k_unmapped_entry)
                        put_entry(p, 0, 0);
                }
            }
            page = stop;
        }
    }
    ReleaseSRWLockExclusive(&g_dir.lock);
}

static bool route_misses() {
    u64 t0 = prof_enabled() ? prof_now_qpc() : 0;
    u32 pages = 0;
    u32 routed = 0;
    for (u32 s = 0; s < REPORT_SLOTS; s++) {
        volatile u32* copy = g_dir.copies + s * (REPORT_SLOT_BYTES / 4);
        for (u32 i = 0; i < SHADER_DIRECTORY_MISS_SLOTS; i++) {
            u32 page = copy[i];
            if (!page)
                continue;
            copy[i] = 0;
            pages++;
            if (page == 0xFFFFFFFFu) {
                LOG_W_ONCE("gpu", "translated programs read title GPU memory past 1 TiB: it reads as zeros");
                continue;
            }
            u64 address = (u64)page << SHADER_DIRECTORY_PAGE_SHIFT;
            LOG_W_ONCE(
                "gpu",
                "translated programs read title memory the address directory had no entry for (first at "
                "0x%llx): zeros this time, routed for later work",
                address);
            LONG64 gen = InterlockedCompareExchange64(&g_dir.mapping_gen, 0, 0);
            if (!gpu_page_tables_route(address)) {
                u64 granule = page >> (SHADER_DIRECTORY_GRANULE_SHIFT - SHADER_DIRECTORY_PAGE_SHIFT);
                if (granule < SHADER_DIRECTORY_GRANULES) {
                    AcquireSRWLockExclusive(&g_dir.lock);
                    u32 block = g_dir.header[GRANULE_DWORD + granule];
                    u32 at = (u32)(page % BLOCK_ENTRIES);
                    if (!descriptor_page(page) &&
                        (block ? g_dir.blocks[block][at] == 0 : g_dir.block_count < MAX_BLOCKS / 2)) {
                        put_entry(page, KNOWN_UNMAPPED_VIEW << 16, 0);
                        // Dekker check: if a remap raced with route_misses, clear immediately so
                        // the newly mapped page is not stranded behind KNOWN_UNMAPPED_VIEW.
                        if (InterlockedCompareExchange64(&g_dir.mapping_gen, 0, 0) != gen)
                            put_entry(page, 0, 0);
                    }
                    ReleaseSRWLockExclusive(&g_dir.lock);
                }
                LOG_W_ONCE(
                    "gpu",
                    "translated programs read title GPU memory nothing is mapped at (0x%llx): it reads "
                    "as zeros",
                    address);
            } else {
                routed++;
            }
        }
    }
    if (pages)
        LOG_D("gpu", "address directory: %u pages missed since the last look", pages);
    if (t0 && pages) {
        prof_record(PROF_DIR_ROUTE, prof_qpc_to_us(prof_now_qpc() - t0), pages);
        prof_counter_add(PROF_CNT_DIR_MISSES, pages);
        prof_counter_add(PROF_CNT_DIR_ROUTED, routed);
    }
    return pages > 0;
}

// Whether program tag `tag` is reported for the first time (noted, if there is room to remember it).
static bool first_report(u32 tag) {
    for (u32 i = 0; i < MAX_REPORTED_PROGRAMS; i++) {
        long seen = g_dir.reported_tags[i];
        if (!seen)
            seen = InterlockedCompareExchange(&g_dir.reported_tags[i], (long)tag, 0);
        if (!seen)
            return true;
        if ((u32)seen == tag)
            return false;
    }
    LOG_W_ONCE("gpu",
               "more than %u programs store through buffer views registered read-only; further ones "
               "are not reported",
               MAX_REPORTED_PROGRAMS);
    return false;
}

// Logs, once per program, the stores and atomics the copies of the miss record noted through buffer views
// whose memory is registered for GPU reads only (see SHADER_SHADOW_READ_ONLY), and clears them. The page
// tables may keep such memory read-only to the GPU: what the program writes there can be lost, or
// overwritten from the CPU's copy. The program is named by its key (gpu/shader_programs.h), which every
// other shader log line uses.
static void report_write_misses() {
    for (u32 s = 0; s < REPORT_SLOTS; s++) {
        volatile u32* copy = g_dir.copies + s * (REPORT_SLOT_BYTES / 4) + SHADER_WRITE_MISS_OFFSET / 4;
        for (u32 e = 0; e < SHADER_WRITE_MISS_ENTRIES; e++) {
            volatile u32* entry = copy + e * (SHADER_WRITE_MISS_ENTRY_BYTES / 4);
            u32 tag = entry[0], slot = entry[1], notes = entry[2], site = entry[3];
            if (!tag)
                continue;
            for (u32 i = 0; i < SHADER_WRITE_MISS_ENTRY_BYTES / 4; i++)
                entry[i] = 0;
            if (!first_report(tag))
                continue;
            u64 key = 0;
            u32 programs = shader_programs_of_code_tag(tag, &key);
            // Slot and offset are noted after the tag: a copy taken in between has them still at 0.
            char where[48] = "slot and code offset not noted yet";
            if (slot && site)
                snprintf(where, sizeof(where), "heap slot %u, code offset 0x%x", slot - 1, site - 1);
            LOG_W(
                "gpu",
                "shader %016llx (code tag %08x, %u program(s) with this code): stores through a buffer view "
                "registered for GPU reads only (%s, %u notes since the last look); what it writes there may "
                "be lost",
                (unsigned long long)key, tag, programs, where, notes);
        }
    }
}

// Logs, once per program per look, the waves the copies of the miss record noted leaving a loop at its
// iteration cap (see SHADER_LOOP_CAP_PIXEL), and clears them. Such a wave skipped the rest of its work: a
// loop ran away, most likely on data that is wrong on the desktop side (a bound read stale, zero or
// garbage). The program is named by its key, as every other shader log line names it.
static void report_loop_caps() {
    struct Hit {
        u32 tag, waves, site, info, compare[3];
    };
    Hit hits[REPORT_SLOTS * SHADER_LOOP_CAP_ENTRIES];
    u32 count = 0;
    for (u32 s = 0; s < REPORT_SLOTS; s++) {
        volatile u32* copy = g_dir.copies + s * (REPORT_SLOT_BYTES / 4) + SHADER_LOOP_CAP_OFFSET / 4;
        for (u32 e = 0; e < SHADER_LOOP_CAP_ENTRIES; e++) {
            volatile u32* entry = copy + e * (SHADER_LOOP_CAP_ENTRY_BYTES / 4);
            Hit h = {entry[0], entry[1], entry[2], entry[3], {entry[4], entry[5], entry[6]}};
            if (!h.tag)
                continue;
            for (u32 i = 0; i < SHADER_LOOP_CAP_ENTRY_BYTES / 4; i++)
                entry[i] = 0;
            // Copies of several intervals may be in: one line per program.
            u32 i = 0;
            while (i < count && hits[i].tag != h.tag)
                i++;
            if (i == count) {
                hits[count++] = h;
                continue;
            }
            hits[i].waves += h.waves;
            if (!hits[i].site) {
                hits[i].site = h.site;
                hits[i].info = h.info;
                memcpy(hits[i].compare, h.compare, sizeof(h.compare));
            }
        }
    }
    static const char* const k_stages[4] = {"vertex", "pixel", "compute", "mesh"};
    for (u32 i = 0; i < count; i++) {
        const Hit& h = hits[i];
        u64 key = 0;
        u32 programs = shader_programs_of_code_tag(h.tag, &key);
        // The loop is noted after the tag: a copy taken in between has it still at 0.
        char loop[192] = "loop not noted yet";
        u32 stage = (h.info >> 24) - 1;
        if (h.site && h.info) {
            int n =
                snprintf(loop, sizeof(loop), "%s program, loop at code offset 0x%x, cap %u runs of its body",
                         stage < 4 ? k_stages[stage] : "?", h.site - 1, h.info & 0xFFFFFFu);
            if (h.compare[2] && n > 0 && (usize)n < sizeof(loop))
                snprintf(loop + n, sizeof(loop) - n, "; its compare at 0x%x was of 0x%x and 0x%x then",
                         h.compare[2] - 1, h.compare[0], h.compare[1]);
        }
        LOG_W("gpu",
              "shader %016llx (code tag %08x, %u program(s) with this code): %u waves left a loop at its "
              "iteration cap since the last look and skipped the rest of their work (%s)",
              (unsigned long long)key, h.tag, programs, h.waves, loop);
    }
}

void gpu_directory_report(ID3D12GraphicsCommandList7* list, bool force) {
    if (!g_dir.directory)
        return;
    s64 now = (s64)GetTickCount64();
    s64 due = g_dir.next_report;
    if (!force &&
        (now < due || InterlockedCompareExchange64(&g_dir.next_report, now + REPORT_INTERVAL_MS, due) != due))
        return;
    if (route_misses()) { // from copies recorded before: burst poll while pages are actively missing
        s64 burst_due = now + REPORT_BURST_MS;
        for (;;) {
            s64 cur = g_dir.next_report;
            if (cur <= burst_due || InterlockedCompareExchange64(&g_dir.next_report, burst_due, cur) == cur)
                break;
        }
    }
    report_write_misses();
    report_loop_caps();
    u32 slot = (u32)InterlockedIncrement(&g_dir.next_slot) % REPORT_SLOTS;
    buffer_barrier(list, g_dir.misses, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                   D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE);
    list->CopyBufferRegion(g_dir.readback, (u64)slot * REPORT_SLOT_BYTES, g_dir.misses, 0,
                           SHADER_MISS_RECORD_BYTES);
    // Cleared for the pages missed from now on. Lanes on other queues noting a page meanwhile may lose it:
    // it misses again later.
    buffer_barrier(list, g_dir.misses, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                   D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST);
    list->CopyBufferRegion(g_dir.misses, 0, g_dir.misses_zeros, 0, SHADER_MISS_RECORD_BYTES);
    buffer_barrier(list, g_dir.misses, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST,
                   D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
}
