// xmem.dll: title memory management (virtual ranges, physical pages, default allocator).

#include <windows.h>
#include <stdlib.h>

#include "common/log.h"
#include "core/console_profile.h"
#include "core/memory.h"
#include "core/title.h"
#include "hle/hle.h"
#include "hle/xmem/xmem.h"
#include "hle/xmem/xmem_defs.h"
#include "loader/loader.h"

// Title-visible memory budget. Matches a typical console title partition; the backing section is
// sized a bit larger so we can hand out everything we report.

static volatile u64 g_peak_used = 0;

// ---------------------------------------------------------------------------------------------
// Helpers shared with the VirtualAlloc override

static u32 cpu_protect_from_console(u32 protect) {
    u32 prot = protect & ~XMEM_PROT_GRAPHICS_MASK;
    // Write-combined / uncached CPU mappings only matter for the console memory controller.
    prot &= ~(PAGE_WRITECOMBINE | PAGE_NOCACHE);
    if ((prot & 0xFF) == 0) {
        // Graphics-only protection: derive the CPU side.
        if (protect & (PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE | PAGE_GRAPHICS_COHERENT))
            prot |= PAGE_READWRITE;
        else if (protect & (PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ))
            prot |= PAGE_READONLY;
        else
            prot |= PAGE_NOACCESS;
    }
    return prot;
}

// What a protection says about GPU writes (see mem_set_gpu_protection). Read-only: graphics read access
// without a graphics write bit (the coherent and uncached modifiers don't change that). Writable: a
// graphics write bit, or no graphics access bit at all, where nothing says the GPU can't write (the safe
// side: writable memory only costs copies back to the CPU). Graphics no-access is ignored: the GPU must not
// reach such pages at all, so it says nothing about their writes once they're given other access.
enum GpuProtection { GPU_PROTECTION_KEEP, GPU_PROTECTION_READ_ONLY, GPU_PROTECTION_WRITABLE };

static GpuProtection gpu_protection_from_console(u32 protect) {
    if (protect & (PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE))
        return GPU_PROTECTION_WRITABLE;
    if (protect & (PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ))
        return GPU_PROTECTION_READ_ONLY;
    if (protect & PAGE_GRAPHICS_NOACCESS)
        return GPU_PROTECTION_KEEP;
    return GPU_PROTECTION_WRITABLE;
}

static MemAddressLimits limits_from_flags(u64 xflags, u32 alloc_type) {
    MemAddressLimits l = {};
    bool gpu = (xflags & XMEMF_GPU) != 0;
    if (gpu)
        mem_gpu_window(&l.lowest, &l.highest);
    u64 bits_code = (xflags & XMEMF_ADDRESS_BITS_MASK) >> 12;
    if (bits_code) {
        u64 bits = 47 - bits_code; // 1 -> 46 bits ... 7 -> 40 bits
        u64 hi = (1ull << bits) - 1;
        if (!l.highest || hi < l.highest)
            l.highest = hi;
    }
    if (xflags & XMEMF_GPU_32BIT) {
        l.highest = 0xFFFFFFFFull;
    } else if (gpu && l.lowest < GiB(4)) {
        // The graphics window's part below 4 GiB is small; keep it for allocations that need
        // 32-bit GPU addresses instead of filling it with ones that don't.
        l.lowest = GiB(4);
    }
    if ((alloc_type & XMEM_TYPE_2MB_PAGES) || (xflags & XMEMF_2MB_ALIGN))
        l.alignment = MiB(2);
    return l;
}

// Commits 64 KiB pages inside a reservation of them: each page without a frame gets a fresh one.
static void* commit_64k_pages(void* base, usize size) {
    MemRange r;
    if (!mem_query_range(base, &r) || !(r.flags & MEM_RANGE_PLACEHOLDER))
        return nullptr;
    if (!(r.flags & MEM_RANGE_OWNS_PAGES)) {
        if (mem_any_mapped(r.base, r.size))
            return nullptr; // the title's own pages: committing would mix them with the range's
        mem_set_range_owns_pages(base);
    }
    u8* lo = (u8*)ALIGN_DOWN((uptr)base, MEM_PAGE_SIZE);
    u8* hi = (u8*)ALIGN_UP((uptr)base + size, MEM_PAGE_SIZE);
    u64* pfns = (u64*)malloc(((u64)(hi - lo) >> MEM_PAGE_SHIFT) * sizeof(u64));
    if (!pfns)
        return nullptr;
    bool ok = true;
    for (u8* page = lo; ok && page < hi;) {
        if (mem_is_mapped(page, MEM_PAGE_SIZE)) {
            page += MEM_PAGE_SIZE;
            continue;
        }
        u8* run_end = page + MEM_PAGE_SIZE;
        while (run_end < hi && !mem_is_mapped(run_end, MEM_PAGE_SIZE))
            run_end += MEM_PAGE_SIZE;
        u64 count = (u64)(run_end - page) >> MEM_PAGE_SHIFT;
        ok = mem_physical_alloc(count, pfns);
        if (ok && !mem_map_physical(page, count, pfns)) {
            mem_physical_free(count, pfns); // a failed map changes nothing
            ok = false;
        }
        page = run_end;
    }
    free(pfns);
    return ok ? base : nullptr;
}

void* xmem_virtual_alloc(void* base, usize size, u32 alloc_type, u64 xflags, u32 protect) {
    u32 cpu_prot = cpu_protect_from_console(protect);
    bool gpu = (xflags & XMEMF_GPU) || (protect & XMEM_PROT_GRAPHICS_MASK);
    u32 range_flags =
        (gpu ? MEM_RANGE_GPU : 0) | ((cpu_prot & 0xFF) != PAGE_NOACCESS ? MEM_RANGE_CPU_ACCESS : 0);
    // Graphics memory the CPU never reads back (MEM_RANGE_GPU_LOCAL): write-combined memory the GPU
    // doesn't keep coherent, which the CPU only fills (its reads there are uncached and slow on the
    // console too). Memory the GPU must not cache (fence writebacks, command buffers:
    // PAGE_GRAPHICS_NOCACHE), CPU-uncached memory, coherent memory and CPU-cached memory are all read
    // by the CPU after GPU writes: served from video memory, each such read would copy the page back.
    // Memory without CPU access needs no flag: the page tables never give it a window anyway.
    const u32 cpu_reads = PAGE_GRAPHICS_COHERENT | PAGE_GRAPHICS_NOCACHE | PAGE_NOCACHE;
    bool gpu_local =
        (protect & PAGE_WRITECOMBINE) && (protect & XMEM_PROT_GRAPHICS_MASK) && !(protect & cpu_reads);
    if (gpu_local)
        range_flags |= MEM_RANGE_GPU_LOCAL;
    MemAddressLimits limits = limits_from_flags(gpu ? (xflags | XMEMF_GPU) : xflags, alloc_type);

    void* p = nullptr;
    if ((alloc_type & MEM_REPLACE_PLACEHOLDER) && base) {
        // Titles carve placeholders up themselves: reserve one, split it with VirtualFree
        // (MEM_PRESERVE_PLACEHOLDER), then turn each piece into a mapping range. Our placeholder
        // ranges split per page on demand, so a piece only needs its protection recorded.
        MemRange r;
        if (mem_query_range(base, &r) && (r.flags & MEM_RANGE_PLACEHOLDER)) {
            // Pieces share the range's flags, routing included: a piece the CPU reads inside a range
            // served from video memory copies pages back after GPU writes.
            if (gpu_local != ((r.flags & MEM_RANGE_GPU_LOCAL) != 0))
                LOG_W_ONCE("xmem", "placeholder piece at %p: protection 0x%x would route it %s video memory, "
                                   "but pieces are routed as their range is",
                           base, protect, gpu_local ? "to" : "away from");
            if ((cpu_prot & 0xFF) != PAGE_NOACCESS)
                mem_set_range_protect(base, cpu_prot);
            p = base;
        } else {
            LOG_E("xmem", "MEM_REPLACE_PLACEHOLDER at %p outside a placeholder range", base);
        }
    } else if (alloc_type & MEM_RESERVE_PLACEHOLDER) {
        p = mem_reserve_placeholder(size, limits, range_flags, cpu_prot, xflags);
    } else if (alloc_type & XMEM_TYPE_PHYSICAL) {
        // As with plain VirtualAlloc, MEM_COMMIT without a base address implies MEM_RESERVE.
        bool pages_64k = (alloc_type & XMEM_TYPE_64K_PAGES) == XMEM_TYPE_64K_PAGES;
        if (base) // a new range goes exactly there
            limits = {(u64)base, (u64)base + ALIGN_UP(size, MEM_PAGE_SIZE) - 1, 0};
        if (base && (alloc_type & MEM_COMMIT) && pages_64k) {
            p = commit_64k_pages(base, size);
        } else if (!(alloc_type & (base ? MEM_RESERVE : MEM_RESERVE | MEM_COMMIT))) {
            LOG_E("xmem", "unsupported physical allocation (base=%p type=0x%x xflags=0x%llx prot=0x%x)", base,
                  alloc_type, xflags, protect);
            SetLastError(ERROR_INVALID_PARAMETER);
            return nullptr;
        } else if (alloc_type & MEM_COMMIT) {
            p = mem_alloc_physical_backed(size, limits, range_flags, cpu_prot, xflags);
        } else {
            // Unless the title maps its own pages there, a reservation of 64 KiB pages gets them by
            // committing, so it owns them.
            if (pages_64k && !(xflags & XMEMF_MAPPABLE))
                range_flags |= MEM_RANGE_OWNS_PAGES;
            p = mem_reserve_placeholder(size, limits, range_flags, cpu_prot, xflags);
        }
    } else {
        u32 type = alloc_type & (MEM_RESERVE | MEM_COMMIT | MEM_TOP_DOWN | MEM_RESET | MEM_RESET_UNDO);
        p = mem_alloc_virtual(base, size, type, cpu_prot, limits, range_flags, xflags);
    }
    // Each piece (a placeholder piece, a commit, a new range) records its own GPU protection: the page
    // tables never treat GPU read-only pages as written by GPU work (no copies back, no CPU faults). Resets
    // keep the protection pages have (Win32 ignores the one passed with them).
    GpuProtection gpu_protection = gpu_protection_from_console(protect);
    if (p && gpu && gpu_protection != GPU_PROTECTION_KEEP && !(alloc_type & (MEM_RESET | MEM_RESET_UNDO)))
        mem_set_gpu_protection(p, size, gpu_protection == GPU_PROTECTION_READ_ONLY);
    LogLevel lvl = p ? LOG_LEVEL_DEBUG : LOG_LEVEL_WARN;
    log_printf(lvl, "xmem", "VirtualAlloc(base=%p size=0x%llx type=0x%x xflags=0x%llx prot=0x%x) -> %p", base,
               (u64)size, alloc_type, xflags, protect, p);
    if (!p)
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
    return p;
}

// ---------------------------------------------------------------------------------------------
// Exports

static PVOID WINAPI XMemVirtualAlloc(PVOID base, SIZE_T size, DWORD alloc_type, ULONGLONG xflags,
                                     DWORD protect) {
    return xmem_virtual_alloc(base, size, alloc_type, xflags, protect);
}

static BOOL WINAPI XMemAllocatePhysicalPages(ULONGLONG xflags, PULONG_PTR count, PULONG_PTR pages) {
    static_assert(sizeof(ULONG_PTR) == sizeof(u64), "pfn array element size");
    u64 n = *count;
    if (!mem_physical_alloc(n, (u64*)pages)) {
        *count = 0;
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return FALSE;
    }
    u64 used = mem_physical_used_pages() << MEM_PAGE_SHIFT;
    if (used > g_peak_used)
        g_peak_used = used;
    LOG_D("xmem", "AllocatePhysicalPages(xflags=0x%llx, %llu pages) -> first pfn 0x%llx, %llu MiB in use",
          xflags, n, n ? (u64)pages[0] : 0ull, used >> 20);
    return TRUE;
}

static BOOL WINAPI XMemFreePhysicalPages(ULONG_PTR count, PULONG_PTR pages) {
    mem_physical_free(count, (const u64*)pages);
    LOG_D("xmem", "FreePhysicalPages(%llu pages)", (u64)count);
    return TRUE;
}

static PVOID WINAPI XMemMapPhysicalPages(PVOID va, ULONG_PTR count, PULONG_PTR pages) {
    if (!mem_map_physical(va, count, (const u64*)pages)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    LOG_T("xmem", "MapPhysicalPages(%p, %llu pages, %s)", va, (u64)count, pages ? "map" : "unmap");
    return va;
}

static BOOL WINAPI XMemMapPhysicalPagesScatter(PVOID* vas, ULONG_PTR count, PULONG_PTR pages) {
    if (!mem_map_physical_scatter(vas, count, (const u64*)pages)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    LOG_T("xmem", "MapPhysicalPagesScatter(%llu pages, %s)", (u64)count, pages ? "map" : "unmap");
    return TRUE;
}

static BOOL WINAPI XMemGetWorkingSetStatistics(DWORD flags, XMemWorkingSetStats* stats) {
    memset(stats, 0, sizeof(*stats));
    u64 phys_used = mem_physical_used_pages() << MEM_PAGE_SHIFT;
    stats->game_limit = console_title_memory();
    stats->game_used = phys_used;
    stats->game_physical_pages = (u32)mem_physical_used_pages();
    stats->gpu_optimal_limit = stats->game_limit < GiB(10) ? stats->game_limit : GiB(10);
    stats->gpu_optimal_used = phys_used < stats->gpu_optimal_limit ? phys_used : stats->gpu_optimal_limit;
    stats->game_used_peak = g_peak_used;
    LOG_D("xmem", "GetWorkingSetStatistics(0x%lx): %llu MiB used", flags, phys_used >> 20);
    return TRUE;
}

static BOOL WINAPI XMemIsToolsMemAvailable() {
    return FALSE;
}

static BOOL WINAPI XMemTransferMemory(DWORD type, SIZE_T size) {
    LOG_I("xmem", "TransferMemory(type=%lu, %llu MiB): accepted, no-op", type, (u64)size >> 20);
    return TRUE;
}

// --- default allocator -------------------------------------------------------------------------
//
// Heap memory goes to the process heap with an alignment header. Graphics memory gets GPU-visible ranges of
// its own, except smaller blocks of titles of the first Xbox One system layer, which share slabs: they make
// thousands (a buffer of a few vertices each, the textures and meshes of a scene). Other titles have
// allocators of their own over large ranges, and a range per block keeps what root views reach to the block.

struct HeapBlockHeader {
    void* raw;
};

#define SLAB_BLOCK_MIN  256u
#define SLAB_BLOCKS_MAX 4096u
#define SLAB_LARGE_MAX  KiB(512) // larger blocks get ranges of their own

// A range cut into blocks of one size.
struct Slab {
    Slab* next;      // all-slabs list (or empty cache list when unused)
    Slab* pnext;     // partial-slabs list for (block_size, gpu_32bit)
    Slab* pprev;
    u8* memory;
    u32 block_size;
    u32 block_count;
    u32 free_count;
    bool gpu_32bit;
    bool in_partial;
    bool in_cache;
    u64 used[SLAB_BLOCKS_MAX / 64];  // a bit per block
    u64 dirty[SLAB_BLOCKS_MAX / 64]; // and for those used before: new memory is zero, as ranges are
};

struct SlabBucket {
    u32 block_size;
    bool gpu_32bit;
    Slab* partial;
};

#define SLAB_MAX_BUCKETS 64u
#define SLAB_EMPTY_CACHE_MAX 4u

static SRWLOCK g_slab_lock = SRWLOCK_INIT;
static Slab* g_slabs;
static Slab* g_last_free_slab;
static SlabBucket g_slab_buckets[SLAB_MAX_BUCKETS];
static u32 g_slab_bucket_count;
static Slab* g_empty_slabs;
static u32 g_empty_slab_count;

// The size of the block for an allocation, 0 if it gets a range of its own. Blocks smaller than a page have
// a power of two, so each is aligned to it; the others are as many pages as the range would have.
static u32 slab_block_size(u64 size, u64 align) {
    if (align > MEM_PAGE_SIZE || size > SLAB_LARGE_MAX)
        return 0;
    if (size > MEM_PAGE_SIZE / 2)
        return (u32)ALIGN_UP(size, (u64)MEM_PAGE_SIZE);
    u32 block = SLAB_BLOCK_MIN;
    while (block < size || block < align)
        block *= 2;
    return block;
}

static u32 slab_size(u32 block_size) {
    return block_size < MEM_PAGE_SIZE ? MiB(1) : MiB(4);
}

static SlabBucket* slab_bucket_locked(u32 block_size, bool gpu_32bit, bool create) {
    for (u32 i = 0; i < g_slab_bucket_count; i++) {
        if (g_slab_buckets[i].block_size == block_size && g_slab_buckets[i].gpu_32bit == gpu_32bit)
            return &g_slab_buckets[i];
    }
    if (!create || g_slab_bucket_count >= SLAB_MAX_BUCKETS)
        return nullptr;
    SlabBucket* b = &g_slab_buckets[g_slab_bucket_count++];
    b->block_size = block_size;
    b->gpu_32bit = gpu_32bit;
    b->partial = nullptr;
    return b;
}

static void slab_link_partial_locked(SlabBucket* b, Slab* s) {
    if (!b || s->in_partial)
        return;
    s->pprev = nullptr;
    s->pnext = b->partial;
    if (b->partial)
        b->partial->pprev = s;
    b->partial = s;
    s->in_partial = true;
}

static void slab_unlink_partial_locked(SlabBucket* b, Slab* s) {
    if (!b || !s->in_partial)
        return;
    if (s->pprev)
        s->pprev->pnext = s->pnext;
    else if (b->partial == s)
        b->partial = s->pnext;
    if (s->pnext)
        s->pnext->pprev = s->pprev;
    s->pprev = s->pnext = nullptr;
    s->in_partial = false;
}

// Lock held exclusively.
static Slab* new_slab(u32 block_size, bool gpu_32bit) {
    // Check small empty-slab cache first (reuses backing without Win32 section create/release churn).
    Slab** ep = &g_empty_slabs;
    while (*ep && ((*ep)->block_size != block_size || (*ep)->gpu_32bit != gpu_32bit))
        ep = &(*ep)->next;
    if (Slab* cached = *ep) {
        *ep = cached->next;
        g_empty_slab_count--;
        cached->in_cache = false;
        cached->next = g_slabs;
        g_slabs = cached;
        return cached;
    }
    u64 xflags = XMEMF_CPU | XMEMF_GPU | (gpu_32bit ? XMEMF_GPU_32BIT : 0);
    void* memory =
        xmem_virtual_alloc(nullptr, slab_size(block_size), MEM_RESERVE | MEM_COMMIT, xflags, PAGE_READWRITE);
    if (!memory)
        return nullptr;
    Slab* s = (Slab*)calloc(1, sizeof(Slab));
    if (!s)
        FATAL("out of memory tracking graphics memory");
    u32 count = slab_size(block_size) / block_size;
    s->next = g_slabs;
    s->memory = (u8*)memory;
    s->block_size = block_size;
    s->block_count = count;
    s->free_count = count;
    s->gpu_32bit = gpu_32bit;
    return g_slabs = s;
}

static void* slab_alloc(u32 block_size, bool gpu_32bit) {
    void* p = nullptr;
    bool dirty = false;
    AcquireSRWLockExclusive(&g_slab_lock);
    SlabBucket* b = slab_bucket_locked(block_size, gpu_32bit, true);
    Slab* s = b ? b->partial : nullptr;
    if (!s) {
        for (s = g_slabs; s && (!s->free_count || s->block_size != block_size || s->gpu_32bit != gpu_32bit);)
            s = s->next;
        if (!s)
            s = new_slab(block_size, gpu_32bit);
        if (s && b)
            slab_link_partial_locked(b, s);
    }
    if (s) {
        u32 word = 0;
        unsigned long bit;
        while (!_BitScanForward64(&bit, ~s->used[word])) // a free one is there, below the block count
            word++;
        s->used[word] |= 1ull << bit;
        dirty = s->dirty[word] >> bit & 1;
        s->dirty[word] |= 1ull << bit;
        s->free_count--;
        if (s->free_count == 0 && b)
            slab_unlink_partial_locked(b, s);
        p = s->memory + (usize)(word * 64 + bit) * s->block_size;
    }
    ReleaseSRWLockExclusive(&g_slab_lock);
    if (dirty)
        memset(p, 0, block_size);
    return p;
}

// False if `p` isn't in a slab.
static bool slab_free(void* p) {
    void* unused = nullptr;
    AcquireSRWLockExclusive(&g_slab_lock);
    Slab* s = g_last_free_slab;
    Slab** link = nullptr;
    if (!s || (usize)((u8*)p - s->memory) >= slab_size(s->block_size)) {
        link = &g_slabs;
        while (*link && (usize)((u8*)p - (*link)->memory) >= slab_size((*link)->block_size))
            link = &(*link)->next;
        s = *link;
    }
    if (s) {
        g_last_free_slab = s;
        u32 block = (u32)((usize)((u8*)p - s->memory) / s->block_size);
        u64 bit = 1ull << (block & 63);
        bool was_full = s->free_count == 0;
        s->free_count += (s->used[block / 64] & bit) != 0;
        s->used[block / 64] &= ~bit;
        SlabBucket* b = slab_bucket_locked(s->block_size, s->gpu_32bit, false);
        if (was_full && s->free_count > 0 && b)
            slab_link_partial_locked(b, s);
        if (s->free_count == s->block_count) {
            if (!link) {
                link = &g_slabs;
                while (*link && *link != s)
                    link = &(*link)->next;
            }
            if (*link == s) {
                *link = s->next;
                if (b)
                    slab_unlink_partial_locked(b, s);
                if (g_last_free_slab == s)
                    g_last_free_slab = nullptr;
                if (g_empty_slab_count < SLAB_EMPTY_CACHE_MAX) {
                    s->next = g_empty_slabs;
                    s->in_cache = true;
                    g_empty_slabs = s;
                    g_empty_slab_count++;
                } else {
                    unused = s->memory;
                    free(s);
                }
            }
        }
    }
    ReleaseSRWLockExclusive(&g_slab_lock);
    if (unused)
        mem_release(unused);
    return s != nullptr;
}

static void* WINAPI XMemAllocDefault(SIZE_T size, ULONGLONG attributes) {
    u32 type = xalloc_memory_type(attributes);
    u32 align_log2 = xalloc_alignment_log2(attributes);
    u64 align = align_log2 >= 2 ? (1ull << align_log2) : 16;

    if (type == XALLOC_TYPE_HEAP) {
        if (align < 16)
            align = 16;
        u8* raw = (u8*)HeapAlloc(GetProcessHeap(), 0, size + align + sizeof(HeapBlockHeader));
        if (!raw)
            return nullptr;
        u8* p = (u8*)ALIGN_UP((uptr)(raw + sizeof(HeapBlockHeader)), align);
        ((HeapBlockHeader*)p)[-1].raw = raw;
        return p;
    }

    bool slabs = g_title.kernelx && xalloc_page_size_code(attributes) != XALLOC_PAGE_2M;
    u32 block_size = slabs ? slab_block_size(size, align) : 0;
    if (block_size)
        return slab_alloc(block_size, xalloc_32bit_gpu(attributes));

    u64 xflags = XMEMF_CPU | XMEMF_GPU | (xalloc_32bit_gpu(attributes) ? XMEMF_GPU_32BIT : 0);
    u32 alloc_type = MEM_RESERVE | MEM_COMMIT;
    if (xalloc_page_size_code(attributes) == XALLOC_PAGE_2M || align > MEM_PAGE_SIZE)
        xflags |= XMEMF_2MB_ALIGN;
    void* p = xmem_virtual_alloc(nullptr, ALIGN_UP(size, MEM_PAGE_SIZE), alloc_type, xflags, PAGE_READWRITE);
    LOG_D("xmem", "AllocDefault(0x%llx, attr=0x%llx type=%u) -> %p", (u64)size, attributes, type, p);
    return p;
}

static void WINAPI XMemFreeDefault(PVOID p, ULONGLONG attributes) {
    if (!p)
        return;
    if (xalloc_memory_type(attributes) == XALLOC_TYPE_HEAP) {
        HeapFree(GetProcessHeap(), 0, ((HeapBlockHeader*)p)[-1].raw);
        return;
    }
    if (!slab_free(p) && !mem_release(p))
        LOG_W("xmem", "FreeDefault(%p): not a range we allocated", p);
}

static XMemAllocationHooks g_set_hooks;

static const XMemAllocationHooks* title_hooks() {
    if (g_set_hooks.alloc)
        return &g_set_hooks;
    static const XMemAllocationHooks* s_hooks = nullptr;
    static bool s_looked = false;
    if (!s_looked) {
        PeImage* main = g_loader.main_image();
        s_hooks = main ? (const XMemAllocationHooks*)main->find_export("__XMemAllocationHooks__") : nullptr;
        s_looked = true;
        LOG_I("xmem", "title allocation hooks: %s", s_hooks ? "present" : "none (using default allocator)");
    }
    return s_hooks;
}

static void* WINAPI XMemAlloc(SIZE_T size, ULONGLONG attributes) {
    const XMemAllocationHooks* h = title_hooks();
    if (h && h->alloc)
        return h->alloc(size, attributes);
    return XMemAllocDefault(size, attributes);
}

static void WINAPI XMemFree(PVOID p, ULONGLONG attributes) {
    const XMemAllocationHooks* h = title_hooks();
    if (h && h->free) {
        h->free(p, attributes);
        return;
    }
    XMemFreeDefault(p, attributes);
}

void* xmem_alloc(usize size, u64 attributes) {
    return XMemAlloc(size, attributes);
}

void xmem_free(void* p, u64 attributes) {
    XMemFree(p, attributes);
}

void* __stdcall xmem_alloc_default(usize size, u64 attributes) {
    return XMemAllocDefault(size, attributes);
}

void __stdcall xmem_free_default(void* p, u64 attributes) {
    XMemFreeDefault(p, attributes);
}

void __stdcall xmem_set_allocation_hooks(XMemAllocHookFn alloc, XMemFreeHookFn free) {
    g_set_hooks = {alloc, free};
}

u64 xmem_d3d_attributes(u32 object_type, u32 memory_type, u64 size, u64 alignment, bool gpu_32bit) {
    u32 alignment_log2 = 0;
    while ((1ull << alignment_log2) < alignment)
        alignment_log2++;
    u32 page_size = size >= MiB(2) ? XALLOC_PAGE_2M : XALLOC_PAGE_64K;
    return xalloc_make(object_type, page_size, XALLOC_ALLOCATOR_D3D, alignment_log2, memory_type, gpu_32bit);
}

void xmem_init() {
    if (!mem_init(console_profile().physical_memory))
        FATAL("memory subsystem initialization failed");
}

static const HleExport k_exports[] = {
    HLE_EXPORT(XMemVirtualAlloc),
    HLE_EXPORT(XMemAllocatePhysicalPages),
    HLE_EXPORT(XMemFreePhysicalPages),
    HLE_EXPORT(XMemMapPhysicalPages),
    HLE_EXPORT(XMemMapPhysicalPagesScatter),
    HLE_EXPORT(XMemGetWorkingSetStatistics),
    HLE_EXPORT(XMemIsToolsMemAvailable),
    HLE_EXPORT(XMemTransferMemory),
    HLE_EXPORT(XMemAllocDefault),
    HLE_EXPORT(XMemFreeDefault),
    HLE_EXPORT(XMemAlloc),
    HLE_EXPORT(XMemFree),
};

extern const HleModule g_hle_module_xmem = {"xmem.dll", k_exports, ARRAY_COUNT(k_exports)};
