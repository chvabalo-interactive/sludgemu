// File-system functions as seen by the title: console paths are translated to host paths (see
// core/vfs.h). Opens are logged at debug level and failures at info, so missing files show up.

#include <windows.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/utime.h>

#include "common/log.h"
#include "common/str.h"
#include "core/memory.h"
#include "core/title.h"
#include "core/vfs.h"
#include "hle/kernel/overrides.h"

#define PATH_CAP (MAX_PATH * 2)

// Translates `path` into `buf`; returns the path to hand to the host.
static const wchar_t* host_path(const wchar_t* path, wchar_t* buf) {
    if (!path)
        return nullptr;
    if (!vfs_translate(path, buf, PATH_CAP)) {
        LOG_W("file", "path too long: %ls", path);
        // Never fall back to a real host drive after failing a guest-path translation.
        SetLastError(ERROR_FILENAME_EXCED_RANGE);
        return L"";
    }
    return buf;
}

// Logs an access without disturbing the error the title is about to read.
static void log_access(const char* fn, const wchar_t* path, bool ok) {
    if (!log_enabled(ok ? LOG_LEVEL_DEBUG : LOG_LEVEL_INFO))
        return;
    DWORD error = GetLastError();
    if (ok)
        LOG_D("file", "%s(%ls)", fn, path);
    else
        LOG_I("file", "%s(%ls) failed (%lu)", fn, path, error);
    SetLastError(error);
}

static bool in_package(const wchar_t* path) {
    if (!path || !*path)
        return false;
    static volatile long s_dir_seq = 0;
    static wchar_t s_cached_dir[PATH_CAP];
    static usize s_cached_dir_len = 0;
    usize dir = 0;
    // Fast check against cached trimmed g_title.dir length (safe if tests mutate g_title.dir).
    long seq1 = s_dir_seq;
    if (!(seq1 & 1)) {
        usize clen = s_cached_dir_len;
        if (clen && g_title.dir[0] == s_cached_dir[0] &&
            memcmp(g_title.dir, s_cached_dir, clen * sizeof(wchar_t)) == 0 &&
            (g_title.dir[clen] == 0 || g_title.dir[clen] == L'\\' || g_title.dir[clen] == L'/')) {
            usize tail = clen;
            while (g_title.dir[tail] == L'\\' || g_title.dir[tail] == L'/')
                tail++;
            if (g_title.dir[tail] == 0) {
                _ReadWriteBarrier();
                if (s_dir_seq == seq1)
                    dir = clen;
            }
        }
    }
    if (!dir) {
        usize raw = wcslen(g_title.dir);
        while (raw && (g_title.dir[raw - 1] == L'\\' || g_title.dir[raw - 1] == L'/'))
            raw--;
        if (!raw)
            return false;
        dir = raw;
        if (raw < PATH_CAP && !(seq1 & 1) && InterlockedCompareExchange(&s_dir_seq, seq1 + 1, seq1) == seq1) {
            memcpy(s_cached_dir, g_title.dir, raw * sizeof(wchar_t));
            s_cached_dir[raw] = 0;
            s_cached_dir_len = raw;
            InterlockedIncrement(&s_dir_seq);
        }
    }
    wchar_t full[PATH_CAP];
    DWORD length = GetFullPathNameW(path, PATH_CAP, full, nullptr);
    return length >= dir && length < PATH_CAP && _wcsnicmp(full, g_title.dir, dir) == 0 &&
           (full[dir] == L'\\' || full[dir] == 0);
}

// Whether `path` would be changed or made in the package, which is mounted read-only on the console: the
// caller then fails with the error set here.
static bool refuse_package_write(const wchar_t* path) {
    if (!in_package(path))
        return false;
    LOG_I("file", "refused a write into the package: %ls", path);
    SetLastError(ERROR_WRITE_PROTECT);
    return true;
}

static bool opens_for_writing(DWORD access, DWORD disposition, const wchar_t* path) {
    const DWORD k_write =
        GENERIC_WRITE | GENERIC_ALL | FILE_WRITE_DATA | FILE_APPEND_DATA | DELETE | WRITE_DAC | WRITE_OWNER;
    return (access & k_write) || disposition == CREATE_ALWAYS || disposition == TRUNCATE_EXISTING ||
           (disposition != OPEN_EXISTING && GetFileAttributesW(path) == INVALID_FILE_ATTRIBUTES);
}

// Refuses opens that would change the package. Those to read a file and change its attributes work on a
// read-only volume, where only the change fails: they get no right to it.
static bool refuse_package_open(const wchar_t* path, DWORD* access, DWORD disposition) {
    if (path && opens_for_writing(*access, disposition, path))
        return refuse_package_write(path);
    if ((*access & (FILE_WRITE_ATTRIBUTES | FILE_WRITE_EA)) && in_package(path))
        *access &= ~(DWORD)(FILE_WRITE_ATTRIBUTES | FILE_WRITE_EA);
    return false;
}

static HANDLE WINAPI hk_CreateFileW(LPCWSTR path, DWORD access, DWORD share, LPSECURITY_ATTRIBUTES sa,
                                    DWORD disposition, DWORD flags, HANDLE template_file) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    if (refuse_package_open(p, &access, disposition))
        return INVALID_HANDLE_VALUE;
    HANDLE h = CreateFileW(p, access, share, sa, disposition, flags, template_file);
    log_access("CreateFileW", p, h != INVALID_HANDLE_VALUE);
    return h;
}

// Titles' narrow paths are UTF-8, as on the console, or came from Windows in the system's code page.
static void widen_path(wchar_t (&wide)[PATH_CAP], const char* path) {
    if (!path || (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, PATH_CAP) &&
                  !MultiByteToWideChar(CP_ACP, 0, path, -1, wide, PATH_CAP)))
        wide[0] = 0;
}

static HANDLE WINAPI hk_CreateFileA(LPCSTR path, DWORD access, DWORD share, LPSECURITY_ATTRIBUTES sa,
                                    DWORD disposition, DWORD flags, HANDLE template_file) {
    wchar_t wide[PATH_CAP];
    widen_path(wide, path);
    return hk_CreateFileW(wide, access, share, sa, disposition, flags, template_file);
}

static HANDLE WINAPI hk_CreateFile2(LPCWSTR path, DWORD access, DWORD share, DWORD disposition,
                                    LPCREATEFILE2_EXTENDED_PARAMETERS params) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    if (refuse_package_open(p, &access, disposition))
        return INVALID_HANDLE_VALUE;
    HANDLE h = CreateFile2(p, access, share, disposition, params);
    log_access("CreateFile2", p, h != INVALID_HANDLE_VALUE);
    return h;
}

static DWORD WINAPI hk_GetFileAttributesW(LPCWSTR path) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    DWORD attributes = GetFileAttributesW(p);
    log_access("GetFileAttributesW", p, attributes != INVALID_FILE_ATTRIBUTES);
    return attributes;
}

static DWORD WINAPI hk_GetFileAttributesA(LPCSTR path) {
    if (!path)
        return GetFileAttributesA(path);
    wchar_t wide[PATH_CAP];
    widen_path(wide, path);
    return hk_GetFileAttributesW(wide);
}

static BOOL WINAPI hk_GetFileAttributesExW(LPCWSTR path, GET_FILEEX_INFO_LEVELS level, LPVOID info) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    BOOL ok = GetFileAttributesExW(p, level, info);
    log_access("GetFileAttributesExW", p, ok != FALSE);
    return ok;
}

static BOOL WINAPI hk_GetFileAttributesExA(LPCSTR path, GET_FILEEX_INFO_LEVELS level, LPVOID info) {
    wchar_t wide[PATH_CAP];
    widen_path(wide, path);
    return hk_GetFileAttributesExW(wide, level, info);
}

static HANDLE WINAPI hk_FindFirstFileW(LPCWSTR pattern, LPWIN32_FIND_DATAW data) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(pattern, buf);
    HANDLE h = FindFirstFileW(p, data);
    log_access("FindFirstFileW", p, h != INVALID_HANDLE_VALUE);
    return h;
}

static HANDLE WINAPI hk_FindFirstFileA(LPCSTR pattern, LPWIN32_FIND_DATAA data) {
    wchar_t wide[PATH_CAP];
    widen_path(wide, pattern);
    WIN32_FIND_DATAW found;
    HANDLE h = hk_FindFirstFileW(wide, &found);
    if (h == INVALID_HANDLE_VALUE)
        return h;
    memcpy(data, &found, offsetof(WIN32_FIND_DATAA, cFileName)); // the same up to the names
    WideCharToMultiByte(CP_ACP, 0, found.cFileName, -1, data->cFileName, sizeof(data->cFileName), nullptr,
                        nullptr);
    WideCharToMultiByte(CP_ACP, 0, found.cAlternateFileName, -1, data->cAlternateFileName,
                        sizeof(data->cAlternateFileName), nullptr, nullptr);
    return h;
}

static HANDLE WINAPI hk_FindFirstFileExW(LPCWSTR pattern, FINDEX_INFO_LEVELS level, LPVOID data,
                                         FINDEX_SEARCH_OPS op, LPVOID filter, DWORD flags) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(pattern, buf);
    HANDLE h = FindFirstFileExW(p, level, data, op, filter, flags);
    log_access("FindFirstFileExW", p, h != INVALID_HANDLE_VALUE);
    return h;
}

static BOOL WINAPI hk_GetDiskFreeSpaceExW(LPCWSTR path, PULARGE_INTEGER available, PULARGE_INTEGER total,
                                          PULARGE_INTEGER free_bytes) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    BOOL ok = GetDiskFreeSpaceExW(p, available, total, free_bytes);
    log_access("GetDiskFreeSpaceExW", p, ok != FALSE);
    return ok;
}

static BOOL WINAPI hk_GetDiskFreeSpaceW(LPCWSTR path, LPDWORD sectors, LPDWORD bytes, LPDWORD free_clusters,
                                        LPDWORD clusters) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    // Unlike GetDiskFreeSpaceExW it takes no folder, only the root of the volume.
    wchar_t root[PATH_CAP];
    BOOL ok = GetDiskFreeSpaceW(p && GetVolumePathNameW(p, root, PATH_CAP) ? root : p, sectors, bytes,
                                free_clusters, clusters);
    log_access("GetDiskFreeSpaceW", p, ok != FALSE);
    return ok;
}

// The title's C runtime is the host's ucrtbase.dll, while sludgemu links its own: files are opened
// through the title's, so the FILE handed back is one its other stdio functions know.
// Sentinel for resolved-missing exports so failed GetProcAddress calls are never retried.
static void* const k_missing_fn = (void*)(uintptr_t)1;
static void* volatile g_ucrt_mod = nullptr;

static HMODULE ucrt_module() {
    void* m = g_ucrt_mod;
    if (!m) {
        HMODULE h = GetModuleHandleW(L"ucrtbase.dll");
        if (!h)
            return nullptr; // do not cache negative result before ucrtbase loads
        m = (void*)h;
        InterlockedCompareExchangePointer(&g_ucrt_mod, m, nullptr);
    }
    return (HMODULE)m;
}

static void* ucrt_cached(void* volatile* slot, const char* name) {
    void* p = *slot;
    if (!p) {
        HMODULE ucrt = ucrt_module();
        if (!ucrt)
            return nullptr;
        void* fn = (void*)GetProcAddress(ucrt, name);
        p = fn ? fn : k_missing_fn;
        InterlockedCompareExchangePointer(slot, p, nullptr);
    }
    return p == k_missing_fn ? nullptr : p;
}

static int* ucrt_errno() {
    static void* volatile s_errno = nullptr;
    auto fn = (int*(__cdecl*)())ucrt_cached(&s_errno, "_errno");
    return fn ? fn() : nullptr;
}

#define UCRT_FN(name)                                                                                        \
    ([]() -> void* {                                                                                         \
        static void* volatile s_fn = nullptr;                                                                \
        return ucrt_cached(&s_fn, name);                                                                     \
    }())

static FILE* __cdecl hk_wfsopen(const wchar_t* path, const wchar_t* mode, int share) {
    typedef FILE*(__cdecl * Fn)(const wchar_t*, const wchar_t*, int);
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    if (wcspbrk(mode, L"wa+") && refuse_package_write(p)) {
        if (int* e = ucrt_errno())
            *e = EROFS;
        return nullptr;
    }
    FILE* f = ((Fn)UCRT_FN("_wfsopen"))(p, mode, share);
    log_access("_wfsopen", p, f != nullptr);
    return f;
}

static FILE* __cdecl hk_wfopen(const wchar_t* path, const wchar_t* mode) {
    typedef FILE*(__cdecl * Fn)(const wchar_t*, const wchar_t*);
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    if (wcspbrk(mode, L"wa+") && refuse_package_write(p)) {
        if (int* e = ucrt_errno())
            *e = EROFS;
        return nullptr;
    }
    FILE* f = ((Fn)UCRT_FN("_wfopen"))(p, mode);
    log_access("_wfopen", p, f != nullptr);
    return f;
}

static FILE* __cdecl hk_fopen(const char* path, const char* mode) {
    wchar_t wide[PATH_CAP], wide_mode[32];
    widen_path(wide, path);
    str_to_wide(wide_mode, ARRAY_COUNT(wide_mode), mode);
    return hk_wfopen(wide, wide_mode);
}

static errno_t __cdecl hk_wfopen_s(FILE** file, const wchar_t* path, const wchar_t* mode) {
    typedef errno_t(__cdecl * Fn)(FILE**, const wchar_t*, const wchar_t*);
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    if (wcspbrk(mode, L"wa+") && refuse_package_write(p)) {
        *file = nullptr;
        return EROFS;
    }
    errno_t e = ((Fn)UCRT_FN("_wfopen_s"))(file, p, mode);
    log_access("_wfopen_s", p, e == 0);
    return e;
}

static errno_t __cdecl hk_fopen_s(FILE** file, const char* path, const char* mode) {
    wchar_t wide[PATH_CAP], wide_mode[32];
    widen_path(wide, path);
    str_to_wide(wide_mode, ARRAY_COUNT(wide_mode), mode);
    return hk_wfopen_s(file, wide, wide_mode);
}

// What C++ file streams open their files with: std::_Fiopen of the title's C++ runtime.
#define FIOPEN_NARROW "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z"
#define FIOPEN_WIDE   "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z"
static void* volatile g_fiopen_wide_fn = nullptr;

static FILE* __cdecl hk_Fiopen_wide(const wchar_t* path, int mode, int share) {
    typedef FILE*(__cdecl * Fn)(const wchar_t*, int, int);
    void* fn = g_fiopen_wide_fn;
    if (!fn) {
        HMODULE runtime = GetModuleHandleW(L"msvcp110.dll"); // only titles bring this one
        if (!runtime)
            runtime = GetModuleHandleW(L"msvcp140.dll");
        void* resolved = runtime ? (void*)GetProcAddress(runtime, FIOPEN_WIDE) : nullptr;
        if (resolved) {
            InterlockedCompareExchangePointer(&g_fiopen_wide_fn, resolved, nullptr);
            fn = resolved;
        }
    }
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    const int k_write = 0x02 | 0x08 | 0x10; // std::ios_base's out, app and trunc
    if ((mode & k_write) && refuse_package_write(p))
        return nullptr;
    FILE* f = fn ? ((Fn)fn)(p, mode, share) : nullptr;
    log_access("_Fiopen", p, f != nullptr);
    return f;
}

static FILE* __cdecl hk_Fiopen_narrow(const char* path, int mode, int share) {
    wchar_t wide[PATH_CAP];
    widen_path(wide, path);
    return hk_Fiopen_wide(wide, mode, share);
}

static int __cdecl hk_wstat64(const wchar_t* path, struct _stat64* st) {
    typedef int(__cdecl * Fn)(const wchar_t*, struct _stat64*);
    wchar_t buf[PATH_CAP];
    return ((Fn)UCRT_FN("_wstat64"))(host_path(path, buf), st);
}

static int __cdecl hk_stat64i32(const char* path, struct _stat64i32* st) {
    typedef int(__cdecl * Fn)(const wchar_t*, struct _stat64i32*);
    wchar_t wide[PATH_CAP], buf[PATH_CAP];
    widen_path(wide, path);
    return ((Fn)UCRT_FN("_wstat64i32"))(host_path(wide, buf), st);
}

static int __cdecl hk_wchmod(const wchar_t* path, int mode) {
    typedef int(__cdecl * Fn)(const wchar_t*, int);
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    if (refuse_package_write(p)) {
        if (int* e = ucrt_errno())
            *e = EROFS;
        return -1;
    }
    return ((Fn)UCRT_FN("_wchmod"))(p, mode);
}

static int __cdecl hk_wutime64(const wchar_t* path, struct __utimbuf64* times) {
    typedef int(__cdecl * Fn)(const wchar_t*, struct __utimbuf64*);
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    if (refuse_package_write(p)) {
        if (int* e = ucrt_errno())
            *e = EROFS;
        return -1;
    }
    return ((Fn)UCRT_FN("_wutime64"))(p, times);
}

static BOOL WINAPI hk_CreateDirectoryW(LPCWSTR path, LPSECURITY_ATTRIBUTES sa) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    if (p && GetFileAttributesW(p) == INVALID_FILE_ATTRIBUTES && refuse_package_write(p))
        return FALSE;
    return CreateDirectoryW(p, sa);
}

static BOOL WINAPI hk_RemoveDirectoryW(LPCWSTR path) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    return !refuse_package_write(p) && RemoveDirectoryW(p);
}

static BOOL WINAPI hk_DeleteFileW(LPCWSTR path) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    return !refuse_package_write(p) && DeleteFileW(p);
}

static int __cdecl hk_remove(const char* path) {
    typedef int(__cdecl * Fn)(const wchar_t*);
    wchar_t wide[PATH_CAP];
    wchar_t buf[PATH_CAP];
    widen_path(wide, path);
    const wchar_t* p = host_path(wide, buf);
    if (refuse_package_write(p)) {
        if (int* e = ucrt_errno())
            *e = EROFS;
        return -1;
    }
    return ((Fn)UCRT_FN("_wremove"))(p);
}

static BOOL WINAPI hk_SetFileAttributesW(LPCWSTR path, DWORD attributes) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    return !refuse_package_write(p) && SetFileAttributesW(p, attributes);
}

static BOOL WINAPI hk_MoveFileExW(LPCWSTR from, LPCWSTR to, DWORD flags) {
    wchar_t from_buf[PATH_CAP];
    wchar_t to_buf[PATH_CAP];
    const wchar_t* p_from = host_path(from, from_buf);
    const wchar_t* p_to = host_path(to, to_buf);
    return !refuse_package_write(p_from) && !refuse_package_write(p_to) && MoveFileExW(p_from, p_to, flags);
}

// Save files are commonly published by renaming/replacing a temporary file. Both names must
// use the same guest-path mapping and package write protection as opens.
static int __cdecl hk_wrename(const wchar_t* from, const wchar_t* to) {
    typedef int(__cdecl * Fn)(const wchar_t*, const wchar_t*);
    wchar_t from_buf[PATH_CAP], to_buf[PATH_CAP];
    const wchar_t* p_from = host_path(from, from_buf);
    const wchar_t* p_to = host_path(to, to_buf);
    if (refuse_package_write(p_from) || refuse_package_write(p_to)) {
        if (int* e = ucrt_errno())
            *e = EROFS;
        return -1;
    }
    return ((Fn)UCRT_FN("_wrename"))(p_from, p_to);
}

static int __cdecl hk_rename(const char* from, const char* to) {
    wchar_t wide_from[PATH_CAP], wide_to[PATH_CAP];
    widen_path(wide_from, from);
    widen_path(wide_to, to);
    return hk_wrename(wide_from, wide_to);
}

static BOOL WINAPI hk_MoveFileW(LPCWSTR from, LPCWSTR to) {
    return hk_MoveFileExW(from, to, MOVEFILE_COPY_ALLOWED);
}

static BOOL WINAPI hk_MoveFileA(LPCSTR from, LPCSTR to) {
    wchar_t wide_from[PATH_CAP], wide_to[PATH_CAP];
    widen_path(wide_from, from);
    widen_path(wide_to, to);
    return hk_MoveFileW(wide_from, wide_to);
}

static BOOL WINAPI hk_MoveFileExA(LPCSTR from, LPCSTR to, DWORD flags) {
    wchar_t wide_from[PATH_CAP], wide_to[PATH_CAP];
    widen_path(wide_from, from);
    widen_path(wide_to, to);
    return hk_MoveFileExW(wide_from, to ? wide_to : nullptr, flags);
}

static BOOL WINAPI hk_ReplaceFileW(LPCWSTR replaced, LPCWSTR replacement, LPCWSTR backup, DWORD flags,
                                    LPVOID exclude, LPVOID reserved) {
    wchar_t old_buf[PATH_CAP], new_buf[PATH_CAP], backup_buf[PATH_CAP];
    const wchar_t* old_path = host_path(replaced, old_buf);
    const wchar_t* new_path = host_path(replacement, new_buf);
    const wchar_t* backup_path = host_path(backup, backup_buf);
    if (refuse_package_write(old_path) || refuse_package_write(new_path) || refuse_package_write(backup_path))
        return FALSE;
    return ReplaceFileW(old_path, new_path, backup_path, flags, exclude, reserved);
}

static BOOL WINAPI hk_ReplaceFileA(LPCSTR replaced, LPCSTR replacement, LPCSTR backup, DWORD flags,
                                    LPVOID exclude, LPVOID reserved) {
    wchar_t old_wide[PATH_CAP], new_wide[PATH_CAP], backup_wide[PATH_CAP];
    widen_path(old_wide, replaced);
    widen_path(new_wide, replacement);
    widen_path(backup_wide, backup);
    return hk_ReplaceFileW(old_wide, new_wide, backup ? backup_wide : nullptr, flags, exclude, reserved);
}

static BOOL WINAPI hk_CreateDirectoryA(LPCSTR path, LPSECURITY_ATTRIBUTES sa) {
    wchar_t wide[PATH_CAP];
    widen_path(wide, path);
    return hk_CreateDirectoryW(wide, sa);
}

static BOOL WINAPI hk_RemoveDirectoryA(LPCSTR path) {
    wchar_t wide[PATH_CAP];
    widen_path(wide, path);
    return hk_RemoveDirectoryW(wide);
}

static BOOL WINAPI hk_DeleteFileA(LPCSTR path) {
    wchar_t wide[PATH_CAP];
    widen_path(wide, path);
    return hk_DeleteFileW(wide);
}

static BOOL WINAPI hk_SetFileAttributesA(LPCSTR path, DWORD attributes) {
    wchar_t wide[PATH_CAP];
    widen_path(wide, path);
    return hk_SetFileAttributesW(wide, attributes);
}

struct FileIoStatus {
    LONG_PTR status;
    ULONG_PTR information;
};

typedef LONG(WINAPI* NtQueryInformationFileFn)(HANDLE, FileIoStatus*, void*, ULONG, int);

static void* volatile g_nt_query_info_file = nullptr;
static volatile long g_read_bounced_logged = 0;
static volatile long g_read_fail_logged = 0;

static const ULONG k_file_no_intermediate_buffering = 0x00000008;
static const ULONG k_file_synchronous_io = 0x00000010 | 0x00000020; // ALERT | NONALERT

// Returns NtQueryInformationFile(FileModeInformation) flags for `file`, or 0 on failure.
static ULONG file_mode_flags(HANDLE file) {
    const int FILE_MODE_INFORMATION_CLASS = 16;
    NtQueryInformationFileFn query = (NtQueryInformationFileFn)g_nt_query_info_file;
    if (!query) {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        void* fn = ntdll ? (void*)GetProcAddress(ntdll, "NtQueryInformationFile") : nullptr;
        if (fn) {
            InterlockedCompareExchangePointer(&g_nt_query_info_file, fn, nullptr);
            query = (NtQueryInformationFileFn)fn;
        }
    }
    FileIoStatus io = {};
    ULONG mode = 0;
    if (!query || query(file, &io, &mode, sizeof(mode), FILE_MODE_INFORMATION_CLASS) < 0)
        return 0;
    return mode;
}

// The kernel reads and writes title buffers without faulting them in, so their pages are backed
// first (see mem_prepare). Title memory may also be write-protected (write watches, store traps),
// which the kernel's writes fail on rather than fault: reads that complete right away go through a
// buffer of ours and are copied in, faulting as usual. Asynchronous reads complete later, so their
// memory is unprotected instead.
// Lock-free tiered page-aligned bounce pool for synchronous reads into write-watched title buffers
// or unaligned unbuffered retries (avoids VirtualAlloc/VirtualFree kernel churn per read).
struct BounceTier {
    usize slot_bytes;
    u32 count;
    alignas(64) volatile long in_use;
    void* volatile slots[4];
};
static BounceTier g_bounce_tiers[3] = {
    {64u << 10, 4, 0, {}},
    {256u << 10, 2, 0, {}},
    {1u << 20, 2, 0, {}},
};

struct BounceBuf {
    void* ptr;
    s8 tier; // -1 if individually VirtualAlloc'd
    u8 slot;
};

static BounceBuf bounce_alloc(usize bytes) {
    for (u32 t = 0; t < ARRAY_COUNT(g_bounce_tiers); t++) {
        BounceTier& tier = g_bounce_tiers[t];
        if (bytes > tier.slot_bytes)
            continue;
        for (u32 s = 0; s < tier.count; s++) {
            if (!InterlockedBitTestAndSet(&tier.in_use, (LONG)s)) {
                void* p = tier.slots[s];
                if (!p) {
                    void* mem = VirtualAlloc(nullptr, tier.slot_bytes, MEM_RESERVE | MEM_COMMIT,
                                             PAGE_READWRITE);
                    if (!mem) {
                        InterlockedBitTestAndReset(&tier.in_use, (LONG)s);
                        break;
                    }
                    p = mem;
                    InterlockedExchangePointer(&tier.slots[s], p);
                }
                return {p, (s8)t, (u8)s};
            }
        }
    }
    return {VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE), -1, 0};
}

static void bounce_free(BounceBuf b) {
    if (!b.ptr)
        return;
    if (b.tier >= 0) {
        InterlockedBitTestAndReset(&g_bounce_tiers[b.tier].in_use, (LONG)b.slot);
        return;
    }
    VirtualFree(b.ptr, 0, MEM_RELEASE);
}

static BOOL WINAPI hk_ReadFile(HANDLE file, LPVOID buffer, DWORD size, LPDWORD read,
                               LPOVERLAPPED overlapped) {
    // Fast bypass for untracked host buffers and zero-byte reads: skip NtQueryInformationFile entirely.
    // Check both start and end addresses (with wraparound guard) so buffers starting just below tracked
    // memory don't slip past.
    u64 end_addr = (u64)buffer + size;
    if (!size || (!mem_is_tracked(buffer) && (end_addr <= (u64)buffer || !mem_is_tracked((const void*)(end_addr - 1))))) {
        BOOL ok = ReadFile(file, buffer, size, read, overlapped);
        DWORD error = GetLastError();
        if (!ok && error != ERROR_IO_PENDING && error != ERROR_HANDLE_EOF) {
            if (InterlockedIncrement(&g_read_fail_logged) <= 16) {
                ULONG mode = file_mode_flags(file);
                wchar_t path_buf[PATH_CAP] = {};
                DWORD path_len = GetFinalPathNameByHandleW(file, path_buf, PATH_CAP, FILE_NAME_NORMALIZED);
                if (!path_len || path_len >= PATH_CAP)
                    path_buf[0] = 0;
                u64 off = overlapped ? (((u64)overlapped->OffsetHigh << 32) | overlapped->Offset) : 0;
                LOG_W("file", "ReadFile(%p, %u bytes into %p%s, off=0x%llx, mode=0x%lx, path=%ls) failed (%lu)",
                      file, size, buffer, overlapped ? ", overlapped" : "", off, mode, path_buf, error);
            }
            SetLastError(error);
        }
        return ok;
    }

    ULONG mode = 0;
    bool mode_known = false;
    bool is_sync = !overlapped;
    if (overlapped) {
        mode = file_mode_flags(file);
        mode_known = true;
        is_sync = (mode & k_file_synchronous_io) != 0;
    }
    BOOL ok = FALSE;
    DWORD error = ERROR_SUCCESS;
    bool done = false;
    // Fast direct synchronous read only for disk files when no watch/trap/hold protects [buffer, buffer + size).
    if (is_sync && !overlapped && GetFileType(file) == FILE_TYPE_DISK &&
        !mem_any_protection_active(buffer, size)) {
        mem_prepare(buffer, size);
        ok = ReadFile(file, buffer, size, read, nullptr);
        error = GetLastError();
        if (ok || (error != ERROR_NOACCESS && error != ERROR_INVALID_USER_BUFFER))
            done = true;
    }
    if (!done && is_sync) {
        // Page aligned, as unbuffered reads need sector-aligned buffers.
        BounceBuf bounce = bounce_alloc(size);
        if (bounce.ptr) {
            DWORD got = 0;
            ok = ReadFile(file, bounce.ptr, size, &got, overlapped); // the offset, if any, comes along
            error = GetLastError();
            if (got)
                memcpy(buffer, bounce.ptr, got);
            bounce_free(bounce);
            if (read)
                *read = got;
            SetLastError(error);
            done = true;
        }
    }
    if (!done) {
        mem_end_write_watches(buffer, size);
        mem_prepare(buffer, size);
        ok = ReadFile(file, buffer, size, read, overlapped);
        error = GetLastError();
    }
    if (!ok && error == ERROR_INVALID_PARAMETER && size <= (64u << 20) && is_sync) {
        if (!mode_known) {
            mode = file_mode_flags(file);
            mode_known = true;
        }
        if (mode & k_file_no_intermediate_buffering) {
            u64 offset = 0;
            bool have_offset = false;
            if (overlapped) {
                offset = ((u64)overlapped->OffsetHigh << 32) | overlapped->Offset;
                have_offset = true;
            } else {
                LARGE_INTEGER zero = {};
                LARGE_INTEGER cur = {};
                if (SetFilePointerEx(file, zero, &cur, FILE_CURRENT)) {
                    offset = (u64)cur.QuadPart;
                    have_offset = true;
                }
            }
            if (have_offset) {
                u64 aligned_offset = offset & ~4095ull;
                u32 lead = (u32)(offset - aligned_offset);
                usize aligned_size = ((usize)lead + size + 4095u) & ~4095u;
                BounceBuf bounce = bounce_alloc(aligned_size);
                if (bounce.ptr) {
                    OVERLAPPED ov = {};
                    ov.Offset = (DWORD)aligned_offset;
                    ov.OffsetHigh = (DWORD)(aligned_offset >> 32);
                    DWORD got = 0;
                    BOOL rok = ReadFile(file, bounce.ptr, (DWORD)aligned_size, &got, &ov);
                    DWORD rerr = GetLastError();
                    if (rok || (rerr == ERROR_HANDLE_EOF && got > lead)) {
                        DWORD copied = got > lead ? (got - lead < size ? got - lead : size) : 0;
                        memcpy(buffer, (const u8*)bounce.ptr + lead, copied);
                        if (!overlapped) {
                            LARGE_INTEGER next = {};
                            next.QuadPart = (LONGLONG)(offset + copied);
                            SetFilePointerEx(file, next, nullptr, FILE_BEGIN);
                        } else {
                            overlapped->Internal = 0;
                            overlapped->InternalHigh = copied;
                            if (overlapped->hEvent)
                                SetEvent(overlapped->hEvent);
                        }
                        if (read)
                            *read = copied;
                        ok = TRUE;
                        error = ERROR_SUCCESS;
                        if (InterlockedIncrement(&g_read_bounced_logged) <= 8)
                            LOG_I("file",
                                  "ReadFile(%p, %u bytes at 0x%llx into %p): bounced unaligned unbuffered "
                                  "read (%u bytes)",
                                  file, size, offset, buffer, copied);
                    } else {
                        error = rerr;
                    }
                    bounce_free(bounce);
                    SetLastError(error);
                }
            }
        }
    }
    if (!ok && error != ERROR_IO_PENDING && error != ERROR_HANDLE_EOF) {
        if (InterlockedIncrement(&g_read_fail_logged) <= 16) {
            if (!mode_known)
                mode = file_mode_flags(file);
            wchar_t path_buf[PATH_CAP] = {};
            DWORD path_len = GetFinalPathNameByHandleW(file, path_buf, PATH_CAP, FILE_NAME_NORMALIZED);
            if (!path_len || path_len >= PATH_CAP)
                path_buf[0] = 0;
            u64 off = overlapped ? (((u64)overlapped->OffsetHigh << 32) | overlapped->Offset) : 0;
            LOG_W("file", "ReadFile(%p, %u bytes into %p%s, off=0x%llx, mode=0x%lx, path=%ls) failed (%lu)",
                  file, size, buffer, overlapped ? ", overlapped" : "", off, mode, path_buf, error);
        }
        SetLastError(error);
    }
    return ok;
}

static BOOL WINAPI hk_WriteFile(HANDLE file, LPCVOID buffer, DWORD size, LPDWORD written,
                                LPOVERLAPPED overlapped) {
    mem_prepare(buffer, size);
    return WriteFile(file, buffer, size, written, overlapped);
}

const HleExport g_file_overrides[] = {
    HLE_EXPORT_AS(hk_ReadFile, "ReadFile"),
    HLE_EXPORT_AS(hk_WriteFile, "WriteFile"),
    HLE_EXPORT_AS(hk_CreateFileW, "CreateFileW"),
    HLE_EXPORT_AS(hk_CreateFile2, "CreateFile2"),
    HLE_EXPORT_AS(hk_GetFileAttributesW, "GetFileAttributesW"),
    HLE_EXPORT_AS(hk_GetFileAttributesA, "GetFileAttributesA"),
    HLE_EXPORT_AS(hk_GetFileAttributesExW, "GetFileAttributesExW"),
    HLE_EXPORT_AS(hk_FindFirstFileW, "FindFirstFileW"),
    HLE_EXPORT_AS(hk_FindFirstFileExW, "FindFirstFileExW"),
    HLE_EXPORT_AS(hk_GetDiskFreeSpaceExW, "GetDiskFreeSpaceExW"),
    HLE_EXPORT_AS(hk_GetDiskFreeSpaceW, "GetDiskFreeSpaceW"),
    HLE_EXPORT_AS(hk_wfsopen, "_wfsopen"),
    HLE_EXPORT_AS(hk_wfopen, "_wfopen"),
    HLE_EXPORT_AS(hk_wfopen_s, "_wfopen_s"),
    HLE_EXPORT_AS(hk_fopen, "fopen"),
    HLE_EXPORT_AS(hk_fopen_s, "fopen_s"),
    HLE_EXPORT_AS(hk_remove, "remove"),
    HLE_EXPORT_AS(hk_rename, "rename"),
    HLE_EXPORT_AS(hk_wrename, "_wrename"),
    HLE_EXPORT_AS(hk_Fiopen_wide, FIOPEN_WIDE),
    HLE_EXPORT_AS(hk_Fiopen_narrow, FIOPEN_NARROW),
    HLE_EXPORT_AS(hk_wstat64, "_wstat64"),
    HLE_EXPORT_AS(hk_stat64i32, "_stat64i32"),
    HLE_EXPORT_AS(hk_wchmod, "_wchmod"),
    HLE_EXPORT_AS(hk_wutime64, "_wutime64"),
    HLE_EXPORT_AS(hk_CreateDirectoryW, "CreateDirectoryW"),
    HLE_EXPORT_AS(hk_RemoveDirectoryW, "RemoveDirectoryW"),
    HLE_EXPORT_AS(hk_DeleteFileW, "DeleteFileW"),
    HLE_EXPORT_AS(hk_SetFileAttributesW, "SetFileAttributesW"),
    HLE_EXPORT_AS(hk_MoveFileExW, "MoveFileExW"),
    HLE_EXPORT_AS(hk_MoveFileExA, "MoveFileExA"),
    HLE_EXPORT_AS(hk_MoveFileW, "MoveFileW"),
    HLE_EXPORT_AS(hk_MoveFileA, "MoveFileA"),
    HLE_EXPORT_AS(hk_ReplaceFileW, "ReplaceFileW"),
    HLE_EXPORT_AS(hk_ReplaceFileA, "ReplaceFileA"),
    HLE_EXPORT_AS(hk_CreateFileA, "CreateFileA"),
    HLE_EXPORT_AS(hk_GetFileAttributesExA, "GetFileAttributesExA"),
    HLE_EXPORT_AS(hk_FindFirstFileA, "FindFirstFileA"),
    HLE_EXPORT_AS(hk_CreateDirectoryA, "CreateDirectoryA"),
    HLE_EXPORT_AS(hk_RemoveDirectoryA, "RemoveDirectoryA"),
    HLE_EXPORT_AS(hk_DeleteFileA, "DeleteFileA"),
    HLE_EXPORT_AS(hk_SetFileAttributesA, "SetFileAttributesA"),
};
const u32 g_file_override_count = ARRAY_COUNT(g_file_overrides);
