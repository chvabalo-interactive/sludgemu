// kernelx.dll: the system DLL of Xbox One titles built on the console's first operating system. Most of
// it is the Win32 base API, which comes from the host (HleModule::host); here is what the console adds or
// does differently.

#include <windows.h>

#include "common/log.h"
#include "core/console_profile.h"
#include "core/memory.h"
#include "hle/hle.h"
#include "hle/kernel/overrides.h"
#include "hle/xmem/xmem.h"
#include "hle/xmem/xmem_defs.h"

// The console build this system layer reports: titles refuse to run on one older than their SDK.
#define CONSOLE_OS_MAJOR 10
#define CONSOLE_OS_BUILD 19041

// This console's allocation types. Both page sizes are made of 64 KiB frames here.
#define KERNELX_MEM_GRAPHICS  0x10000000u
#define KERNELX_MEM_64K_PAGES 0x20000000u
#define KERNELX_MEM_TITLE     0x40000000u // at an address of the part kept for titles: any is fine here
#define KERNELX_MEM_4M_PAGES  0x80000000u
#define KERNELX_MEM_MASK                                                                                     \
    (KERNELX_MEM_GRAPHICS | KERNELX_MEM_64K_PAGES | KERNELX_MEM_TITLE | KERNELX_MEM_4M_PAGES)

static LPVOID WINAPI kx_VirtualAlloc(LPVOID base, SIZE_T size, DWORD type, DWORD protect) {
    DWORD win32_type = type & ~KERNELX_MEM_MASK;
    if (!(type & KERNELX_MEM_GRAPHICS))
        return VirtualAlloc(base, size, win32_type, protect & ~KERNELX_PROT_GPU_MASK);
    u64 xflags = XMEMF_CPU | XMEMF_GPU;
    // The title maps its own pages into address space it only reserves (MapTitlePhysicalPages).
    if (!(type & MEM_COMMIT))
        xflags |= XMEMF_MAPPABLE;
    if (type & KERNELX_MEM_4M_PAGES)
        xflags |= XMEMF_2MB_ALIGN;
    return xmem_virtual_alloc(base, size, win32_type | XMEM_TYPE_64K_PAGES, xflags,
                              kernelx_console_protect(protect));
}

static BOOL WINAPI kx_VirtualFree(LPVOID base, SIZE_T size, DWORD type) {
    MemRange r;
    // Decommitting pages the title mapped itself unmaps them: the frames stay the title's.
    if ((type & MEM_DECOMMIT) && mem_query_range(base, &r) && (r.flags & MEM_RANGE_PLACEHOLDER) &&
        !(r.flags & MEM_RANGE_OWNS_PAGES)) {
        if (mem_map_physical(base, ALIGN_UP(size, MEM_PAGE_SIZE) >> MEM_PAGE_SHIFT, nullptr))
            return TRUE;
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    typedef BOOL(WINAPI * Fn)(LPVOID, SIZE_T, DWORD);
    static void* volatile s_vf = nullptr;
    Fn fn = (Fn)s_vf;
    if (!fn) {
        fn = (Fn)hle_find_host_override("VirtualFree");
        InterlockedCompareExchangePointer(&s_vf, (void*)fn, nullptr);
    }
    return fn(base, size, type);
}

static BOOL WINAPI AllocateTitlePhysicalPages(HANDLE process, DWORD type, PULONG_PTR count,
                                              PULONG_PTR pages) {
    u64 n = *count;
    if (type != KERNELX_MEM_64K_PAGES && type != KERNELX_MEM_4M_PAGES) {
        LOG_E("kernel", "AllocateTitlePhysicalPages: page type 0x%lx isn't supported", type);
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    bool ok = mem_physical_alloc(n, (u64*)pages);
    LOG_D("kernel", "AllocateTitlePhysicalPages(%llu pages) -> %d", n, ok);
    if (!ok) {
        *count = 0;
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
    }
    return ok;
}

static PVOID WINAPI MapTitlePhysicalPages(PVOID va, ULONG_PTR count, DWORD type, DWORD protect,
                                          PULONG_PTR pages) {
    if (!va)
        va = kx_VirtualAlloc(nullptr, count << MEM_PAGE_SHIFT, MEM_RESERVE | type, protect);
    if (!va || !mem_map_physical(va, count, (const u64*)pages)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    // CPU protection belongs to the range the title reserved; pages it maps read-only stay writable.
    mem_set_gpu_protection(va, count << MEM_PAGE_SHIFT, (protect & KERNELX_PROT_GPU_READ_ONLY) != 0);
    LOG_T("kernel", "MapTitlePhysicalPages(%p, %llu pages, type=0x%lx prot=0x%lx)", va, (u64)count, type,
          protect);
    return va;
}

struct TitleMemoryStatusInfo {
    DWORD length;
    DWORD reserved;
    u64 total;
    u64 available;
    u64 legacy_used; // 4 KiB pages, which come from the host here
    u64 legacy_peak;
    u64 legacy_available;
    u64 title_used; // 64 KiB and 4 MiB pages
    u64 title_available;
};
static_assert(sizeof(TitleMemoryStatusInfo) == 0x40, "TITLEMEMORYSTATUS layout");

static BOOL WINAPI kx_TitleMemoryStatus(TitleMemoryStatusInfo* status) {
    if (!status || status->length != sizeof(*status)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    *status = {sizeof(*status)};
    status->total = console_title_memory();
    status->title_used = mem_physical_used_pages() << MEM_PAGE_SHIFT;
    status->title_available = status->title_used < status->total ? status->total - status->title_used : 0;
    status->available = status->title_available;
    return TRUE;
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static BOOL WINAPI kx_GetVersionExW(LPOSVERSIONINFOW info) {
    if (!GetVersionExW(info)) // checks the size, and fills in what the console shares with the host
        return FALSE;
    info->dwMajorVersion = CONSOLE_OS_MAJOR;
    info->dwMinorVersion = 0;
    info->dwBuildNumber = CONSOLE_OS_BUILD;
    return TRUE;
}
#pragma clang diagnostic pop

#define CONSOLE_TYPE_ONE   1 // also what the console reports where it doesn't know the hardware
#define CONSOLE_TYPE_ONE_X 3
static u32 WINAPI GetConsoleType() {
    return console_profile().model == CONSOLE_ONE_X ? CONSOLE_TYPE_ONE_X : CONSOLE_TYPE_ONE;
}

static const HleExport k_exports[] = {
    HLE_EXPORT_AS(kx_VirtualAlloc, "VirtualAlloc"),
    HLE_EXPORT_AS(kx_VirtualFree, "VirtualFree"),
    HLE_EXPORT(AllocateTitlePhysicalPages),
    HLE_EXPORT(MapTitlePhysicalPages),
    HLE_EXPORT_AS(kx_TitleMemoryStatus, "TitleMemoryStatus"),
    HLE_EXPORT_AS(kx_GetVersionExW, "GetVersionExW"),
    HLE_EXPORT(GetConsoleType),
    HLE_EXPORT_AS(xmem_set_allocation_hooks, "XMemSetAllocationHooks"),
    HLE_EXPORT_AS(xmem_alloc, "XMemAlloc"),
    HLE_EXPORT_AS(xmem_free, "XMemFree"),
    HLE_EXPORT_AS(xmem_alloc_default, "XMemAllocDefault"),
    HLE_EXPORT_AS(xmem_free_default, "XMemFreeDefault"),
};

// The network store service, which a title may run in its own process: the host already runs its own, so it
// is ready at once.
static void WINAPI ServiceMain(HANDLE ready) {
    SetEvent(ready);
}

static const HleExport k_nsisvc_exports[] = {
    HLE_EXPORT(ServiceMain),
};
extern const HleModule g_hle_module_nsisvc = {"nsisvc.dll", k_nsisvc_exports, ARRAY_COUNT(k_nsisvc_exports)};

extern const HleModule g_hle_module_kernelx = {"kernelx.dll", k_exports, ARRAY_COUNT(k_exports),
                                               L"kernel32.dll"};

// Process snapshots and minidumps.
extern const HleModule g_hle_module_toolhelpx = {"toolhelpx.dll", nullptr, 0, L"dbghelp.dll"};
