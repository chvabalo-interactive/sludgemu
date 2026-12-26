#include "loader/loader.h"

#include <winternl.h>
#include <stdio.h>

#include "common/log.h"
#include "common/str.h"
#include "common/thread_slot.h"
#include "core/title.h"
#include "core/vfs.h"
#include "hle/hle.h"
#include "loader/crash.h"
#include "loader/stubs.h"
#include "loader/tls_reserve.h"

Loader g_loader;

typedef LONG(NTAPI* NtQueryInformationThreadFn)(HANDLE, ULONG, PVOID, ULONG, PULONG);

static NtQueryInformationThreadFn g_nt_query_information_thread = nullptr;
static ThreadSlot g_title_thread; // nonzero on threads the title created

// The title package ships Xbox builds of the VC++ runtime. The host's builds are ABI compatible
// and actually work on desktop, so these always come from System32.
static const char* const k_host_runtime_dlls[] = {
    "vcruntime140.dll",         "vcruntime140_1.dll", "msvcp140.dll",
    "msvcp140_1.dll",           "msvcp140_2.dll",     "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll", "concrt140.dll",      "vcomp140.dll",
    "vccorlib140.dll",          "ucrtbase.dll",       "msvcr110.dll",
    "msvcp110.dll",             "vccorlib110.dll",
};

static_assert(ARRAY_COUNT(k_host_runtime_dlls) == k_host_runtime_dll_count,
              "keep k_host_runtime_dll_count in step with k_host_runtime_dlls");

static bool is_host_runtime_dll(const char* name) {
    for (u32 i = 0; i < ARRAY_COUNT(k_host_runtime_dlls); i++)
        if (str_ieq(name, k_host_runtime_dlls[i]))
            return true;
    return false;
}

void Loader::init(const wchar_t* title_dir) {
    InitializeCriticalSection(&m_lock);
    str_copy_w(m_title_dir, MAX_PATH, title_dir);

    // The staged TLS donor copies live beside the native host, resolved here before any title code
    // runs. They are ordinary DLLs and loading one takes the loader lock, which must not happen
    // under m_lock (a thread attaching meanwhile would re-enter this loader).
    wchar_t self[MAX_PATH];
    if (GetModuleFileNameW(nullptr, self, ARRAY_COUNT(self))) {
        wchar_t exe_dir[MAX_PATH];
        path_dir_w(exe_dir, ARRAY_COUNT(exe_dir), self);
        m_tls_donors.init(exe_dir, g_title.kernelx);
    } else {
        LOG_E("loader", "cannot locate the executable directory for the TLS donors (error %lu)", GetLastError());
    }
    g_title_thread.init();
    g_nt_query_information_thread = (NtQueryInformationThreadFn)GetProcAddress(GetModuleHandleW(L"ntdll.dll"),
                                                                               "NtQueryInformationThread");
    if (!tls_reserve_init(&Loader::thread_callback))
        FATAL("TLS slot 0 is not available for the title (see log)");
}

void Loader::set_command_line(const wchar_t* args) {
    SLUDGE_ASSERT(m_main);
    usize cap = wcslen(m_main->path) + (args ? wcslen(args) : 0) + 8;
    m_cmdline_w = (wchar_t*)HeapAlloc(GetProcessHeap(), 0, cap * sizeof(wchar_t));
    _snwprintf(m_cmdline_w, cap, L"\"%s\"%s%s", m_main->path, (args && *args) ? L" " : L"",
               args ? args : L"");
    m_cmdline_w[cap - 1] = 0;

    int acap = WideCharToMultiByte(CP_ACP, 0, m_cmdline_w, -1, nullptr, 0, nullptr, nullptr);
    m_cmdline_a = (char*)HeapAlloc(GetProcessHeap(), 0, (usize)acap);
    WideCharToMultiByte(CP_ACP, 0, m_cmdline_w, -1, m_cmdline_a, acap, nullptr, nullptr);

    // Host DLLs (ucrtbase builds argv from this) read the command line from the PEB.
    PEB* peb = (PEB*)__readgsqword(0x60);
    UNICODE_STRING& cl = peb->ProcessParameters->CommandLine;
    cl.Buffer = m_cmdline_w;
    cl.Length = (USHORT)(wcslen(m_cmdline_w) * sizeof(wchar_t));
    cl.MaximumLength = (USHORT)(cl.Length + sizeof(wchar_t));
    LOG_I("loader", "title command line: %s", m_cmdline_a);
}

static bool is_file(const wchar_t* path) {
    DWORD attr = GetFileAttributesW(path);
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

// The host path of a DLL in the title's package. A name with a directory is a path the title built itself,
// e.g. to a DLL in a package subfolder: relative to the package, or on one of the console's drives. A path
// that leads out of the package (a system DLL named in full), or to no file, counts as the name alone.
bool Loader::title_local_path(const char* dll_name, wchar_t* out, usize cap) const {
    const char* name = path_file_name(dll_name);
    wchar_t wname[MAX_PATH];
    if (name != dll_name) {
        wchar_t path[MAX_PATH], full[MAX_PATH];
        str_to_wide(wname, MAX_PATH, dll_name);
        bool rooted = wname[0] == L'\\' || wname[0] == L'/' || wname[1] == L':';
        bool fits = rooted ? vfs_translate(wname, path, MAX_PATH)
                           : _snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%s\\%s", m_title_dir, wname) >= 0;
        DWORD length = fits ? GetFullPathNameW(path, MAX_PATH, full, nullptr) : 0;
        usize dir = wcslen(m_title_dir);
        if (length && length < MAX_PATH && length < cap && !_wcsnicmp(full, m_title_dir, dir) &&
            full[dir] == L'\\' && is_file(full)) {
            str_copy_w(out, cap, full);
            return true;
        }
    }
    str_to_wide(wname, MAX_PATH, name);
    _snwprintf(out, cap, L"%s\\%s", m_title_dir, wname);
    out[cap - 1] = 0;
    return is_file(out);
}

PeImage* Loader::find_by_name(const char* dll_name) {
    u32 n = m_count;
    for (u32 i = 0; i < n; i++)
        if (str_ieq(m_images[i].name, dll_name))
            return &m_images[i];
    return nullptr;
}

PeImage* Loader::find_by_handle(HMODULE handle) {
    u32 n = m_count;
    for (u32 i = 0; i < n; i++)
        if (m_images[i].base == (u8*)handle)
            return &m_images[i];
    return nullptr;
}

PeImage* Loader::find_containing(const void* addr) {
    u32 n = m_count;
    for (u32 i = 0; i < n; i++)
        if (m_images[i].contains(addr))
            return &m_images[i];
    return nullptr;
}

void Loader::remember_host_module(HMODULE handle, const char* name) {
    EnterCriticalSection(&m_lock);
    u32 n = m_host_module_count;
    bool known = false;
    for (u32 i = 0; i < n; i++)
        if (m_host_modules[i].handle == handle)
            known = true;
    if (!known && n < k_max_host_modules) {
        m_host_modules[n].handle = handle;
        str_copy(m_host_modules[n].name, sizeof(m_host_modules[n].name), name);
        m_host_module_count = n + 1; // publish after the entry is complete
    }
    LeaveCriticalSection(&m_lock);
}

const char* Loader::host_module_name(HMODULE handle) {
    u32 n = m_host_module_count;
    for (u32 i = 0; i < n; i++)
        if (m_host_modules[i].handle == handle)
            return m_host_modules[i].name;
    return nullptr;
}

ModuleRef Loader::open_module(const char* dll_name) {
    ModuleRef ref;
    const char* name = path_file_name(dll_name);

    ref.hle = hle_find_module(name);
    if (ref.hle) {
        ref.kind = MODULE_HLE;
        return ref;
    }

    wchar_t native_path[MAX_PATH] = {};
    EnterCriticalSection(&m_lock);
    ref.image = find_by_name(name);
    if (!ref.image && !is_host_runtime_dll(name)) {
        wchar_t path[MAX_PATH];
        if (title_local_path(dll_name, path, MAX_PATH)) {
            if (can_load_natively(path))
                str_copy_w(native_path, MAX_PATH, path);
            else
                ref.image = load_image(path, false);
        }
    }
    LeaveCriticalSection(&m_lock);
    if (ref.image) {
        ref.kind = MODULE_TITLE;
        return ref;
    }

    if (native_path[0]) {
        // Outside m_lock: the native loader takes the loader lock, and code running under the
        // loader lock (thread attach) may call back into us. Dependencies are searched in
        // System32 only, so the package's console builds of the VC++ runtime are never picked up.
        ref.host = LoadLibraryExW(native_path, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (ref.host) {
            ref.kind = MODULE_HOST;
            if (!host_module_name(ref.host)) {
                u32 patched = apply_host_overrides(ref.host);
                LOG_I("loader", "%s: no console imports, loaded natively at %p (%u imports overridden)", name,
                      (void*)ref.host, patched);
            }
            remember_host_module(ref.host, name);
            // A native load may have pulled in host runtime DLLs as dependencies.
            if (u32 runtime_patched = patch_host_runtime_modules())
                LOG_I("loader", "host runtime: %u interoperability imports redirected", runtime_patched);
            return ref;
        }
        LOG_E("loader", "%s: native load failed (%lu)", name, GetLastError());
        return ref;
    }

    ref.host = LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (ref.host) {
        ref.kind = MODULE_HOST;
        remember_host_module(ref.host, name);
        // Any host load may have pulled runtime DLLs in as dependencies.
        if (u32 runtime_patched = patch_host_runtime_modules())
            LOG_I("loader", "host runtime: %u interoperability imports redirected", runtime_patched);
        return ref;
    }
    LOG_E("loader", "module %s not found anywhere (error %lu)", name, GetLastError());
    return ref;
}

void* Loader::resolve(const ModuleRef& module, const char* dll_name, const char* fn_name, u16 ordinal,
                      bool stub_missing) {
    void* fn = nullptr;
    HMODULE host = module.host;
    switch (module.kind) {
    case MODULE_HLE:
        fn = hle_find_export(module.hle, fn_name, ordinal);
        if (fn || !module.hle->host || !fn_name)
            break;
        host = GetModuleHandleW(module.hle->host);
        [[fallthrough]];
    case MODULE_HOST:
        fn = hle_find_host_override(fn_name);
        if (!fn)
            fn = (void*)GetProcAddress(host, fn_name ? fn_name : (LPCSTR)(uptr)ordinal);
        break;
    case MODULE_TITLE:
        fn = fn_name ? module.image->find_export(fn_name) : module.image->find_export_ordinal(ordinal);
        break;
    case MODULE_MISSING:
        break;
    }
    if (!fn && stub_missing)
        fn = stub_create(path_file_name(dll_name), fn_name, ordinal);
    return fn;
}

bool Loader::bind_imports(PeImage* image) {
    const IMAGE_DATA_DIRECTORY& d = image->dir(IMAGE_DIRECTORY_ENTRY_IMPORT);
    if (!d.Size)
        return true;
    u32 total = 0, total_stubbed = 0;
    for (IMAGE_IMPORT_DESCRIPTOR* desc = image->at_rva<IMAGE_IMPORT_DESCRIPTOR>(d.VirtualAddress); desc->Name;
         desc++) {
        const char* dll = image->at_rva<const char>(desc->Name);
        ModuleRef module = open_module(dll);

        u32 lookup_rva = desc->OriginalFirstThunk ? desc->OriginalFirstThunk : desc->FirstThunk;
        IMAGE_THUNK_DATA64* lookup = image->at_rva<IMAGE_THUNK_DATA64>(lookup_rva);
        IMAGE_THUNK_DATA64* iat = image->at_rva<IMAGE_THUNK_DATA64>(desc->FirstThunk);
        u32 count = 0, stubbed = 0;
        for (; lookup->u1.AddressOfData; lookup++, iat++, count++) {
            const char* fn_name = nullptr;
            u16 ordinal = 0;
            if (IMAGE_SNAP_BY_ORDINAL64(lookup->u1.Ordinal))
                ordinal = (u16)IMAGE_ORDINAL64(lookup->u1.Ordinal);
            else
                fn_name =
                    (const char*)image->at_rva<IMAGE_IMPORT_BY_NAME>((u32)lookup->u1.AddressOfData)->Name;

            void* fn = resolve(module, dll, fn_name, ordinal, false);
            if (!fn) {
                fn = stub_create(dll, fn_name, ordinal);
                stubbed++;
            }
            iat->u1.Function = (u64)fn;
        }
        static const char* const k_kind_names[] = {"MISSING", "hle", "title", "host"};
        if (stubbed)
            LOG_I("loader", "%s: %-48s -> %-7s %3u imports, %u stubbed", image->name, dll,
                  k_kind_names[module.kind], count, stubbed);
        else
            LOG_D("loader", "%s: %-48s -> %-7s %3u imports", image->name, dll, k_kind_names[module.kind],
                  count);
        total += count;
        total_stubbed += stubbed;
    }
    LOG_I("loader", "%s: bound %u imports, %u stubbed", image->name, total, total_stubbed);
    return true;
}

// Title code must see the console environment whichever loader mapped it, so a natively loaded
// title DLL gets the same host-function overrides as hand-mapped images: its IAT entries for
// overridden functions are redirected after the native loader has bound them. (Its DllMain has
// run by then; the overrides that matter, such as LoadLibrary for runtime DLLs, are used later.)
static u32 patch_imports(HMODULE module, void* (*find_override)(const char*)) {
    u8* base = (u8*)module;
    IMAGE_NT_HEADERS64* nt = (IMAGE_NT_HEADERS64*)(base + ((IMAGE_DOS_HEADER*)base)->e_lfanew);
    const IMAGE_DATA_DIRECTORY& d = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!d.Size)
        return 0;
    u32 patched = 0;
    for (IMAGE_IMPORT_DESCRIPTOR* desc = (IMAGE_IMPORT_DESCRIPTOR*)(base + d.VirtualAddress); desc->Name;
         desc++) {
        if (!desc->OriginalFirstThunk)
            continue; // no name table to tell what was imported
        IMAGE_THUNK_DATA64* lookup = (IMAGE_THUNK_DATA64*)(base + desc->OriginalFirstThunk);
        IMAGE_THUNK_DATA64* iat = (IMAGE_THUNK_DATA64*)(base + desc->FirstThunk);
        for (; lookup->u1.AddressOfData; lookup++, iat++) {
            if (IMAGE_SNAP_BY_ORDINAL64(lookup->u1.Ordinal))
                continue;
            const char* fn_name =
                (const char*)((IMAGE_IMPORT_BY_NAME*)(base + lookup->u1.AddressOfData))->Name;
            void* fn = find_override(fn_name);
            if (!fn)
                continue;
            DWORD old_protect;
            VirtualProtect(&iat->u1.Function, sizeof(u64), PAGE_READWRITE, &old_protect);
            iat->u1.Function = (u64)fn;
            VirtualProtect(&iat->u1.Function, sizeof(u64), old_protect, &old_protect);
            patched++;
        }
    }
    return patched;
}

// A hand-mapped title DLL's implicit TLS goes into its own copy of the native donor DLL: the
// Windows loader gave that copy a static slot and allocates its per-thread block for us. The DLL's
// TLS index is pointed at that slot and its template copied into the block.
bool Loader::setup_dll_tls(PeImage* image, IMAGE_TLS_DIRECTORY64* tls, const u8* tmpl, u32 tmpl_size,
                           u32 zero_fill) {
    u32 n = (u32)m_dll_tls_count;
    if (n >= k_max_dll_tls) {
        LOG_E("loader", "too many title DLLs with implicit TLS (max %u)", k_max_dll_tls);
        return false;
    }
    u32 slot = 0, capacity = 0;
    if (!m_tls_donors.acquire(tmpl_size, zero_fill, &slot, &capacity)) {
        LOG_E("loader", "%s needs 0x%x+0x%x bytes of TLS, which no staged TLS donor slot left holds",
              image->name, tmpl_size, zero_fill);
        return false;
    }
    // The DLL's TLS code reads its slot from AddressOfIndex, so point it at the donor's slot and
    // fill this thread's block where the native loader would have put the template.
    *(u32*)tls->AddressOfIndex = slot;
    if (!TlsDonorPool::copy_template(slot, capacity, tmpl, tmpl_size, zero_fill)) {
        LOG_E("loader", "%s: TLS donor slot %u has no block on this thread", image->name, slot);
        return false;
    }
    DllTls& entry = m_dll_tls[n];
    entry.tmpl = tmpl;
    entry.tmpl_size = tmpl_size;
    entry.zero_fill = zero_fill;
    entry.slot = slot;
    entry.capacity = capacity;
    InterlockedExchange(&m_dll_tls_count, (long)(n + 1)); // publish after the entry is complete
    LOG_I("loader", "%s: TLS template 0x%x bytes (+0x%x zero fill) in donor slot %u", image->name, tmpl_size,
          zero_fill, slot);
    return true;
}

u32 Loader::apply_host_overrides(HMODULE module) { return patch_imports(module, hle_find_host_override); }

// The host runtime DLLs are host code acting on title objects (the CRT copying a title exception,
// for one), so only the interoperability shims go into their IATs: those forward anything they
// don't handle to the native function.
u32 Loader::apply_host_runtime_overrides(HMODULE module) {
    return patch_imports(module, hle_find_host_runtime_override);
}

// The runtime DLLs import each other, so the native loader can pull some of them in as
// dependencies before any goes through open_module. Pick up the family members that are in the
// process and not redirected yet, not just the module the title asked for.
//
// A member is redirected once: its IAT belongs to the module the loader mapped, so a handle
// already recorded needs no second walk. Two threads that both miss the record write the same
// entries, which is harmless.
u32 Loader::patch_host_runtime_modules() {
    u32 patched = 0;
    for (u32 i = 0; i < ARRAY_COUNT(k_host_runtime_dlls); i++) {
        wchar_t wname[64];
        str_to_wide(wname, ARRAY_COUNT(wname), k_host_runtime_dlls[i]);
        HMODULE h = GetModuleHandleW(wname);
        if (!h)
            continue;
        if (m_host_runtime_patched[i] == h)
            continue;
        remember_host_module(h, k_host_runtime_dlls[i]);
        patched += apply_host_runtime_overrides(h);
        InterlockedExchangePointer((void* volatile*)&m_host_runtime_patched[i], h);
    }
    return patched;
}

void Loader::forget_host_runtime_module(HMODULE handle) {
    for (u32 i = 0; i < ARRAY_COUNT(k_host_runtime_dlls); i++)
        if (m_host_runtime_patched[i] == handle)
            InterlockedExchangePointer((void* volatile*)&m_host_runtime_patched[i], nullptr);
}

// The title exe's implicit TLS lives in slot 0, which the native host reserves for it (see
// loader/tls_reserve.h), exactly where a native launch would put it. Hand-mapped title DLLs get a
// native donor slot (see setup_dll_tls and loader/tls_donor.cpp); title DLLs that don't import
// console modules are loaded natively and get TLS from the OS directly.
bool Loader::setup_image_tls(PeImage* image) {
    const IMAGE_DATA_DIRECTORY& d = image->dir(IMAGE_DIRECTORY_ENTRY_TLS);
    if (!d.Size)
        return true;
    IMAGE_TLS_DIRECTORY64* tls = image->at_rva<IMAGE_TLS_DIRECTORY64>(d.VirtualAddress);
    const u8* tmpl = (const u8*)tls->StartAddressOfRawData;
    u32 tmpl_size = (u32)(tls->EndAddressOfRawData - tls->StartAddressOfRawData);
    u32 zero_fill = tls->SizeOfZeroFill;
    if (image->is_dll)
        return setup_dll_tls(image, tls, tmpl, tmpl_size, zero_fill);
    if (!tls_template_fits(tmpl_size, zero_fill, tls_reserve_capacity())) {
        LOG_E("loader", "%s needs 0x%x+0x%x bytes of TLS, only 0x%x reserved", image->name, tmpl_size, zero_fill,
              tls_reserve_capacity());
        return false;
    }
    *(u32*)tls->AddressOfIndex = tls_reserve_index();
    m_tls_template = tmpl;
    m_tls_template_size = tmpl_size;
    m_tls_zero_fill = zero_fill;
    m_tls_image = image; // publish for thread attach
    init_thread_tls();   // the calling thread already exists
    LOG_I("loader", "%s: TLS template 0x%x bytes (+0x%x zero fill) in slot %u", image->name, tmpl_size,
          zero_fill, tls_reserve_index());
    return true;
}

void Loader::init_thread_tls() {
    if (m_tls_image) {
        u8* block = (u8*)tls_reserve_block();
        memcpy(block, m_tls_template, m_tls_template_size);
        memset(block + m_tls_template_size, 0, m_tls_zero_fill);
    }
    u32 n = (u32)m_dll_tls_count;
    for (u32 i = 0; i < n; i++) {
        const DllTls& t = m_dll_tls[i];
        // A new thread's donor block holds the donor's own (empty) template, so the title template
        // has to be copied in here, as it was on the thread that loaded the DLL.
        TlsDonorPool::copy_template(t.slot, t.capacity, t.tmpl, t.tmpl_size, t.zero_fill);
    }
}

// A title DLL can go through the native loader when everything it imports is a plain host DLL:
// nothing we implement (HLE) and no other title DLL.
bool Loader::can_load_natively(const wchar_t* path) const {
    char names[128][64];
    u32 count = 0;
    if (!pe_file_import_names(path, names, ARRAY_COUNT(names), &count))
        return false;
    for (u32 i = 0; i < count; i++) {
        if (hle_find_module(names[i]))
            return false;
        wchar_t local[MAX_PATH];
        if (!is_host_runtime_dll(names[i]) && title_local_path(names[i], local, MAX_PATH))
            return false;
    }
    return true;
}

void Loader::call_tls_callbacks(PeImage* image, DWORD reason) {
    const IMAGE_DATA_DIRECTORY& d = image->dir(IMAGE_DIRECTORY_ENTRY_TLS);
    if (!d.Size)
        return;
    IMAGE_TLS_DIRECTORY64* tls = image->at_rva<IMAGE_TLS_DIRECTORY64>(d.VirtualAddress);
    PIMAGE_TLS_CALLBACK* cb = (PIMAGE_TLS_CALLBACK*)tls->AddressOfCallBacks;
    for (; cb && *cb; cb++)
        (*cb)(image->base, reason, nullptr);
}

typedef BOOL(WINAPI* DllEntryFn)(HINSTANCE, DWORD, LPVOID);

// Win32 start address of the calling thread (what was passed to CreateThread).
static void* current_thread_start_address() {
    void* start = nullptr;
    const ULONG k_thread_query_set_win32_start_address = 9;
    if (g_nt_query_information_thread)
        g_nt_query_information_thread(GetCurrentThread(), k_thread_query_set_win32_start_address, &start,
                                      sizeof(start), nullptr);
    return start;
}

void Loader::notify_thread(DWORD reason) {
    if (!m_main)
        return;
    if (reason == DLL_THREAD_ATTACH) {
        // Every thread gets the title images' TLS templates: it's a plain copy and gives correct
        // initial values for any title code that ends up running there.
        init_thread_tls();
        crash_watch_current_thread();
        // Title TLS callbacks / DLL thread notifications only run for threads the title created.
        // Running them on our helper threads or host thread-pool workers executes title CRT code
        // under the loader lock at arbitrary points (e.g. while the title CRT is still starting)
        // and deadlocks. Thread-local objects with dynamic init are still initialized lazily on
        // first access thanks to MSVC's TLS guards.
        bool title_thread = find_containing(current_thread_start_address()) != nullptr;
        g_title_thread.set(title_thread);
        if (!title_thread)
            return;
        call_tls_callbacks(m_main, reason);
    } else if (!g_title_thread.get()) {
        return;
    }
    u32 n = m_count;
    for (u32 i = 0; i < n; i++) {
        PeImage* img = &m_images[i];
        if (img == m_main || !img->initialized)
            continue;
        if (reason == DLL_THREAD_ATTACH)
            call_tls_callbacks(img, reason);
        DllEntryFn entry = (DllEntryFn)img->entry_point();
        if (entry)
            entry((HINSTANCE)img->base, reason, nullptr);
        if (reason == DLL_THREAD_DETACH)
            call_tls_callbacks(img, reason);
    }
    if (reason == DLL_THREAD_DETACH)
        call_tls_callbacks(m_main, reason);
}

void Loader::thread_callback(u32 reason) {
    g_loader.notify_thread(reason);
}

PeImage* Loader::load_image(const wchar_t* path, bool is_main) {
    if (m_count >= k_max_images) {
        LOG_E("loader", "too many images");
        return nullptr;
    }
    PeImage* image = &m_images[m_count];
    if (!image->map_from_file(path))
        return nullptr;
    // Publish before binding imports so import cycles and find_containing() see it.
    m_count = m_count + 1;
    if (is_main)
        m_main = image;

    image->register_unwind_info();
    if (!setup_image_tls(image))
        return nullptr;

    if (!bind_imports(image))
        return nullptr;
    image->protect_sections();

    if (!is_main) {
        call_tls_callbacks(image, DLL_PROCESS_ATTACH); // native order: TLS callbacks, then DllMain
        DllEntryFn entry = (DllEntryFn)image->entry_point();
        if (entry) {
            LOG_D("loader", "%s: DllMain(PROCESS_ATTACH)", image->name);
            if (!entry((HINSTANCE)image->base, DLL_PROCESS_ATTACH, nullptr)) {
                LOG_E("loader", "%s: DllMain(PROCESS_ATTACH) failed", image->name);
                return nullptr;
            }
        }
        image->initialized = true;
    }
    return image;
}

PeImage* Loader::load_main(const wchar_t* exe_path) {
    EnterCriticalSection(&m_lock);
    PeImage* image = load_image(exe_path, true);
    LeaveCriticalSection(&m_lock);
    return image;
}

void Loader::run_main() {
    SLUDGE_ASSERT(m_main);
    LOG_I("loader", "%s: running TLS callbacks", m_main->name);
    call_tls_callbacks(m_main, DLL_PROCESS_ATTACH);
    m_main->initialized = true;

    void* entry = m_main->entry_point();
    char where[64];
    snprintf(where, sizeof(where), "0x%llx", (unsigned long long)m_main->ida_address(entry));
    LOG_I("loader", "%s: jumping to entry point %s", m_main->name, where);
    log_flush();

    // CRT entry points take no meaningful arguments; the native loader passes the PEB.
    typedef int(__cdecl * ExeEntryFn)(void* peb);
    int rc = ((ExeEntryFn)entry)((void*)__readgsqword(0x60));
    LOG_I("loader", "title entry point returned %d", rc);
    log_shutdown();
    ExitProcess((UINT)rc);
}
