#pragma once

#include <windows.h>

#include "common/types.h"
#include "loader/pe_image.h"
#include "loader/tls_donor_pool.h"

struct HleModule;

enum ModuleKind {
    MODULE_MISSING,
    MODULE_HLE,   // Xbox system DLL implemented by us
    MODULE_TITLE, // DLL shipped in the title package, mapped by us
    MODULE_HOST,  // regular Windows DLL loaded by the native loader
};

struct ModuleRef {
    ModuleKind kind = MODULE_MISSING;
    const HleModule* hle = nullptr;
    PeImage* image = nullptr;
    HMODULE host = nullptr;
};

// Host runtime DLLs whose IATs get the interoperability shims (see k_host_runtime_dlls in
// loader.cpp). Their count sizes the loader's record of what has already been redirected.
inline constexpr u32 k_host_runtime_dll_count = 14;

// Maps the title executable and its package DLLs by hand and binds their imports.
//
// Import resolution order for a DLL name:
//   1. HLE module claiming the name (xmem.dll, d3d12_xs.dll, ...)
//   2. title-local DLL from the package directory. If it imports nothing console-specific it is
//      loaded by the native loader (which then handles its TLS, unwind data and loader
//      bookkeeping); otherwise it is mapped by us and its imports resolved recursively.
//   3. host DLL (System32 / API sets); individual functions may be replaced by host overrides
// Anything unresolved becomes a logging stub.
class Loader {
public:
    void init(const wchar_t* title_dir);

    PeImage* load_main(const wchar_t* exe_path);

    // Runs TLS callbacks and the title entry point on the calling thread. Does not return.
    [[noreturn]] void run_main();

    // Opens (loading if needed) a module by DLL name, using the resolution order above.
    ModuleRef open_module(const char* dll_name);

    // Looks up an export in an opened module. Unresolved exports return a logging stub when
    // stub_missing is set, otherwise nullptr.
    void* resolve(const ModuleRef& module, const char* dll_name, const char* fn_name, u16 ordinal,
                  bool stub_missing);

    PeImage* find_by_name(const char* dll_name);
    PeImage* find_by_handle(HMODULE handle);
    PeImage* find_containing(const void* addr); // lock-free; safe from exception handlers

    // Name of a host module we opened (nullptr if unknown). Never takes the loader lock, so it is
    // safe on paths the title calls while holding its own locks.
    const char* host_module_name(HMODULE handle);

    // Drops the record that this module's IAT already carries the interoperability shims, for a
    // module the title unloaded: the loader may hand the same base to the next load.
    void forget_host_runtime_module(HMODULE handle);

    PeImage* main_image() const { return m_main; }
    const wchar_t* title_dir() const { return m_title_dir; }

    // Title-visible command line ("<exe path>" args...). Also patched into the PEB.
    void set_command_line(const wchar_t* args);
    const wchar_t* command_line_w() const { return m_cmdline_w; }
    const char* command_line_a() const { return m_cmdline_a; }

private:
    PeImage* load_image(const wchar_t* path, bool is_main);
    bool bind_imports(PeImage* image);
    bool setup_image_tls(PeImage* image);
    bool setup_dll_tls(PeImage* image, IMAGE_TLS_DIRECTORY64* tls, const u8* tmpl, u32 tmpl_size,
                       u32 zero_fill);
    void init_thread_tls();
    void call_tls_callbacks(PeImage* image, DWORD reason);
    void notify_thread(DWORD reason);
    bool title_local_path(const char* dll_name, wchar_t* out, usize cap) const;

    static void thread_callback(u32 reason);

    void remember_host_module(HMODULE handle, const char* name);

    struct HostModuleName {
        HMODULE handle;
        char name[64];
    };
    static const u32 k_max_host_modules = 512;
    HostModuleName m_host_modules[k_max_host_modules];
    volatile u32 m_host_module_count = 0;

    static const u32 k_max_images = 64;
    PeImage m_images[k_max_images];
    volatile u32 m_count = 0;
    PeImage* m_main = nullptr;
    wchar_t m_title_dir[MAX_PATH] = {};
    CRITICAL_SECTION m_lock;

    bool can_load_natively(const wchar_t* path) const;
    u32 apply_host_overrides(HMODULE module);
    u32 apply_host_runtime_overrides(HMODULE module);
    u32 patch_host_runtime_modules();

    // The module each host runtime DLL was redirected at, by family index (k_host_runtime_dlls in
    // loader.cpp). Zero until that name is in the process; a different handle later means the
    // module was unloaded and loaded again, and its fresh IAT needs the shims. Written with
    // InterlockedExchangePointer, read plainly (volatile).
    HMODULE volatile m_host_runtime_patched[k_host_runtime_dll_count] = {};

    // Implicit TLS of the title exe, in the host's reserved slot 0 (see loader/tls_reserve.h).
    PeImage* m_tls_image = nullptr;
    const u8* m_tls_template = nullptr;
    u32 m_tls_template_size = 0;
    u32 m_tls_zero_fill = 0;

    // Implicit TLS of hand-mapped title DLLs: each template lives in its own native donor slot.
    struct DllTls {
        const u8* tmpl;
        u32 tmpl_size;
        u32 zero_fill;
        u32 slot;
        u32 capacity;
    };
    static constexpr u32 k_max_dll_tls = TlsDonorPool::k_max_slots;
    DllTls m_dll_tls[k_max_dll_tls];
    // Read by thread attach on other threads, written under m_lock by the DLL's load: published with
    // InterlockedExchange after the entry it names is complete, read plainly (volatile).
    volatile long m_dll_tls_count = 0;
    TlsDonorPool m_tls_donors;

    wchar_t* m_cmdline_w = nullptr;
    char* m_cmdline_a = nullptr;
};

extern Loader g_loader;
