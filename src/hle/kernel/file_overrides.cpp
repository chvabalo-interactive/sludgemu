// File-system functions as seen by the title: console paths are translated to host paths (see
// core/vfs.h). Opens are logged at debug level and failures at info, so missing files show up.

#include <windows.h>
#include <string.h>

#include "common/log.h"
#include "common/str.h"
#include "core/memory.h"
#include "core/vfs.h"
#include "hle/kernel/overrides.h"

#define PATH_CAP (MAX_PATH * 2)

// Translates `path` into `buf`; returns the path to hand to the host.
static const wchar_t* host_path(const wchar_t* path, wchar_t* buf) {
    if (!path)
        return nullptr;
    if (!vfs_translate(path, buf, PATH_CAP)) {
        LOG_W("file", "path too long: %ls", path);
        return path;
    }
    return buf;
}

// Logs an access without disturbing the error the title is about to read.
static void log_access(const char* fn, const wchar_t* path, bool ok) {
    DWORD error = GetLastError();
    if (ok)
        LOG_D("file", "%s(%ls)", fn, path);
    else
        LOG_I("file", "%s(%ls) failed (%lu)", fn, path, error);
    SetLastError(error);
}

static HANDLE WINAPI hk_CreateFileW(LPCWSTR path, DWORD access, DWORD share, LPSECURITY_ATTRIBUTES sa,
                                    DWORD disposition, DWORD flags, HANDLE template_file) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    HANDLE h = CreateFileW(p, access, share, sa, disposition, flags, template_file);
    log_access("CreateFileW", p, h != INVALID_HANDLE_VALUE);
    return h;
}

static HANDLE WINAPI hk_CreateFile2(LPCWSTR path, DWORD access, DWORD share, DWORD disposition,
                                    LPCREATEFILE2_EXTENDED_PARAMETERS params) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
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
    str_to_wide(wide, PATH_CAP, path);
    return hk_GetFileAttributesW(wide);
}

static BOOL WINAPI hk_GetFileAttributesExW(LPCWSTR path, GET_FILEEX_INFO_LEVELS level, LPVOID info) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(path, buf);
    BOOL ok = GetFileAttributesExW(p, level, info);
    log_access("GetFileAttributesExW", p, ok != FALSE);
    return ok;
}

static HANDLE WINAPI hk_FindFirstFileW(LPCWSTR pattern, LPWIN32_FIND_DATAW data) {
    wchar_t buf[PATH_CAP];
    const wchar_t* p = host_path(pattern, buf);
    HANDLE h = FindFirstFileW(p, data);
    log_access("FindFirstFileW", p, h != INVALID_HANDLE_VALUE);
    return h;
}

static BOOL WINAPI hk_CreateDirectoryW(LPCWSTR path, LPSECURITY_ATTRIBUTES sa) {
    wchar_t buf[PATH_CAP];
    return CreateDirectoryW(host_path(path, buf), sa);
}

static BOOL WINAPI hk_RemoveDirectoryW(LPCWSTR path) {
    wchar_t buf[PATH_CAP];
    return RemoveDirectoryW(host_path(path, buf));
}

static BOOL WINAPI hk_DeleteFileW(LPCWSTR path) {
    wchar_t buf[PATH_CAP];
    return DeleteFileW(host_path(path, buf));
}

static BOOL WINAPI hk_SetFileAttributesW(LPCWSTR path, DWORD attributes) {
    wchar_t buf[PATH_CAP];
    return SetFileAttributesW(host_path(path, buf), attributes);
}

static BOOL WINAPI hk_MoveFileExW(LPCWSTR from, LPCWSTR to, DWORD flags) {
    wchar_t from_buf[PATH_CAP];
    wchar_t to_buf[PATH_CAP];
    return MoveFileExW(host_path(from, from_buf), host_path(to, to_buf), flags);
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
static BOOL WINAPI hk_ReadFile(HANDLE file, LPVOID buffer, DWORD size, LPDWORD read,
                               LPOVERLAPPED overlapped) {
    ULONG mode = file_mode_flags(file);
    bool is_sync = !overlapped || (mode & k_file_synchronous_io) != 0;
    BOOL ok = FALSE;
    bool done = false;
    if (size && mem_is_tracked(buffer) && is_sync) {
        // Page aligned, as unbuffered reads need sector-aligned buffers.
        void* bounce = VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (bounce) {
            DWORD got = 0;
            ok = ReadFile(file, bounce, size, &got, overlapped); // the offset, if any, comes along
            DWORD error = GetLastError();
            memcpy(buffer, bounce, got);
            VirtualFree(bounce, 0, MEM_RELEASE);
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
    }
    DWORD error = GetLastError();
    if (!ok && error == ERROR_INVALID_PARAMETER && size && size <= (64u << 20) &&
        (mode & k_file_no_intermediate_buffering) && is_sync) {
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
            void* bounce = VirtualAlloc(nullptr, aligned_size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (bounce) {
                OVERLAPPED ov = {};
                ov.Offset = (DWORD)aligned_offset;
                ov.OffsetHigh = (DWORD)(aligned_offset >> 32);
                DWORD got = 0;
                BOOL rok = ReadFile(file, bounce, (DWORD)aligned_size, &got, &ov);
                DWORD rerr = GetLastError();
                if (rok || (rerr == ERROR_HANDLE_EOF && got > lead)) {
                    DWORD copied = got > lead ? (got - lead < size ? got - lead : size) : 0;
                    memcpy(buffer, (const u8*)bounce + lead, copied);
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
                              "ReadFile(%p, %u bytes at 0x%llx into %p): bounced unaligned unbuffered read "
                              "(%u bytes)",
                              file, size, offset, buffer, copied);
                } else {
                    error = rerr;
                }
                VirtualFree(bounce, 0, MEM_RELEASE);
                SetLastError(error);
            }
        }
    }
    if (!ok && error != ERROR_IO_PENDING && error != ERROR_HANDLE_EOF) {
        if (InterlockedIncrement(&g_read_fail_logged) <= 16) {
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
    HLE_EXPORT_AS(hk_CreateDirectoryW, "CreateDirectoryW"),
    HLE_EXPORT_AS(hk_RemoveDirectoryW, "RemoveDirectoryW"),
    HLE_EXPORT_AS(hk_DeleteFileW, "DeleteFileW"),
    HLE_EXPORT_AS(hk_SetFileAttributesW, "SetFileAttributesW"),
    HLE_EXPORT_AS(hk_MoveFileExW, "MoveFileExW"),
};
const u32 g_file_override_count = ARRAY_COUNT(g_file_overrides);
