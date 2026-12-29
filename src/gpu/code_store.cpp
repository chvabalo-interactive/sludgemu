#include "gpu/code_store.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>

#include "common/array.h"

#define CODE_MAGIC  0x43434c53u // "SLCC"
#define CODE_FORMAT 2u
static constexpr u32 INFO_PREFIX = offsetof(ShaderInfo, ranges);
// Bump when a ShaderInfo field changes meaning without changing the layout (see code_store.h).
#define CODE_INFO_VERSION 1u

// Entries in use get their last write time refreshed when older than this (pruning goes by it): once a
// day at most, rather than a write per program and run.
#define TOUCH_AFTER_SECONDS (24ull * 3600)
#define FILETIME_SECOND     10000000ull

struct CodeHeader {
    u32 magic;
    u32 format;
    u64 key;
    u64 info_layout;
    u32 info_size;
    u32 code_size;
    u64 checksum; // of the info and code bytes, seeded with the key
};

static_assert(sizeof(CodeHeader) == CODE_STORE_HEADER_BYTES, "code store header layout");

static u64 hash_bytes(const void* data, usize size, u64 h) {
    const u8* p = (const u8*)data;
    for (usize i = 0; i < size; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

#define HASH_BASIS 0xcbf29ce484222325ull

// The offset and size of a field.
#define INFO_FIELD(type, field) (u32) offsetof(type, field), (u32)sizeof(((type*)nullptr)->field)

u64 code_store_info_layout() {
    static const u32 layout[] = {
        CODE_INFO_VERSION,
        INFO_PREFIX,
        INFO_FIELD(ShaderInfo, gfx7_uses),
        INFO_FIELD(ShaderInfo, integer_views),
        INFO_FIELD(ShaderInfo, bounded_views),
        INFO_FIELD(ShaderInfo, generic_views),
        INFO_FIELD(ShaderInfo, binding_dwords),
        INFO_FIELD(ShaderInfo, range_count),
        INFO_FIELD(ShaderInfo, native_layout_count),
        INFO_FIELD(ShaderInfo, native_used_count),
        INFO_FIELD(ShaderInfo, stage),
        INFO_FIELD(ShaderInfo, user_sgprs),
        INFO_FIELD(ShaderInfo, parameter_count),
        INFO_FIELD(ShaderInfo, wave_size),
        INFO_FIELD(ShaderInfo, parameters),
        INFO_FIELD(ShaderInfo, resource_heap_sgpr),
        INFO_FIELD(ShaderInfo, sampler_heap_sgpr),
        INFO_FIELD(ShaderInfo, element_count),
        INFO_FIELD(ShaderInfo, elements),
        INFO_FIELD(ShaderInfo, fetch_vgpr),
        INFO_FIELD(ShaderInfo, fetch_components),
        INFO_FIELD(ShaderInfo, ps_input_addr),
        INFO_FIELD(ShaderInfo, ps_color_format),
        INFO_FIELD(ShaderInfo, threads),
        INFO_FIELD(ShaderInfo, group_id_mask),
        INFO_FIELD(ShaderInfo, thread_id_count),
        INFO_FIELD(ShaderInfo, lds_bytes),
        INFO_FIELD(ShaderInfo, flat_remap),
        INFO_FIELD(ShaderInfo, user_sgpr_first),
        INFO_FIELD(ShaderInfo, mesh_topology),
        INFO_FIELD(ShaderInfo, mesh_threads),
        INFO_FIELD(ShaderInfo, mesh_max_vertices),
        INFO_FIELD(ShaderInfo, mesh_max_primitives),
        INFO_FIELD(ShaderInfo, vs_out_cntl),
        INFO_FIELD(ShaderInfo, mesh_root_end),
        INFO_FIELD(ShaderInfo, ps_input_param),
        INFO_FIELD(ShaderInfo, ps_db_shader_control),
        INFO_FIELD(ShaderInfo, ps_integer_targets),
        INFO_FIELD(ShaderInfo, mesh_param_link),
        INFO_FIELD(ShaderInfo, es_item_dwords),
        INFO_FIELD(ShaderInfo, gs_input_vertices),
        INFO_FIELD(ShaderInfo, gs_output_topology),
        INFO_FIELD(ShaderInfo, gs_vertex_dwords),
        INFO_FIELD(ShaderInfo, gs_max_vertices),
        INFO_FIELD(ShaderInfo, gs_lane_dwords),
        INFO_FIELD(ShaderInfo, gs_position_reg),
        INFO_FIELD(ShaderInfo, gs_layer_reg),
        INFO_FIELD(ShaderInfo, gs_viewport_reg),
        INFO_FIELD(ShaderInfo, gs_param_reg),
        INFO_FIELD(ShaderInfo, ps_layer_param),
        (u32)sizeof(UserDataParameter),
        INFO_FIELD(UserDataParameter, kind),
        INFO_FIELD(UserDataParameter, sgpr),
        INFO_FIELD(UserDataParameter, dwords),
        INFO_FIELD(UserDataParameter, root_register),
        INFO_FIELD(UserDataParameter, range_count),
        INFO_FIELD(UserDataParameter, range_start),
        (u32)sizeof(TableRange),
        INFO_FIELD(TableRange, kind),
        INFO_FIELD(TableRange, offset),
        INFO_FIELD(TableRange, count),
        (u32)sizeof(VertexElement),
        INFO_FIELD(VertexElement, slot),
        INFO_FIELD(VertexElement, offset),
        INFO_FIELD(VertexElement, format),
    };
    return hash_bytes(layout, sizeof(layout), HASH_BASIS);
}

u64 code_store_tag() {
    u64 h = hash_bytes("code", 4, HASH_BASIS);
    u32 format = CODE_FORMAT;
    h = hash_bytes(&format, sizeof(format), h);
    u64 layout = code_store_info_layout();
    return hash_bytes(&layout, sizeof(layout), h);
}

// 16 hex digits at `s`, or false.
static bool parse_hex16(const wchar_t* s, u64* value) {
    u64 v = 0;
    for (u32 i = 0; i < 16; i++) {
        wchar_t c = s[i];
        u32 digit = c >= L'0' && c <= L'9'   ? (u32)(c - L'0')
                    : c >= L'a' && c <= L'f' ? (u32)(c - L'a' + 10)
                    : c >= L'A' && c <= L'F' ? (u32)(c - L'A' + 10)
                                             : 16u;
        if (digit == 16)
            return false;
        v = v << 4 | digit;
    }
    *value = v;
    return true;
}

bool code_entry_parse_name(const wchar_t* name, u64* key, u64* tag) {
    return wcslen(name) == 16 + 1 + 16 + 5 && parse_hex16(name, key) && name[16] == L'.' &&
           parse_hex16(name + 17, tag) && _wcsicmp(name + 33, L".code") == 0;
}

#define FILETIME_DAY (24ull * 3600 * 10000000ull) // FILETIME counts 100 ns

u64 code_store_cutoff(u64 newest, u32 max_age_days) {
    u64 age = (u64)max_age_days * FILETIME_DAY;
    return newest > age ? newest - age : 0;
}

// --- entries -----------------------------------------------------------------------------------------

usize shader_info_tail_bytes(const ShaderInfo& info) {
    return sizeof(TableRange) * info.range_count + 20ull * ((usize)info.native_layout_count + info.native_used_count);
}

usize shader_info_bytes(const ShaderInfo& info) {
    return INFO_PREFIX + shader_info_tail_bytes(info);
}

static void bind_tail(ShaderInfo* info, const u8* data) {
    info->ranges = info->range_count ? (const TableRange*)data : nullptr;
    data += sizeof(TableRange) * info->range_count;
    info->native_layout = info->native_layout_count ? data : nullptr;
    data += 20ull * info->native_layout_count;
    info->native_used = info->native_used_count ? data : nullptr;
}

void shader_info_copy_tail(ShaderInfo* info, u8* out) {
    u8* p = out;
    if (info->range_count) {
        usize n = sizeof(TableRange) * info->range_count;
        memcpy(p, info->ranges, n);
        p += n;
    }
    if (info->native_layout_count) {
        usize n = 20ull * info->native_layout_count;
        memcpy(p, info->native_layout, n);
        p += n;
    }
    if (info->native_used_count)
        memcpy(p, info->native_used, 20ull * info->native_used_count);
    bind_tail(info, out);
}

void shader_info_encode(const ShaderInfo& info, u8* out) {
    memcpy(out, &info, INFO_PREFIX);
    ShaderInfo copy = info;
    shader_info_copy_tail(&copy, out + INFO_PREFIX);
}

bool shader_info_decode(const u8* data, usize size, ShaderInfo* info) {
    if (size < INFO_PREFIX || (uintptr_t)data % alignof(TableRange))
        return false;
    ShaderInfo decoded = {};
    memcpy(&decoded, data, INFO_PREFIX);
    if (shader_info_bytes(decoded) != size || decoded.parameter_count > SHADER_MAX_ROOT_PARAMETERS ||
        decoded.element_count > SHADER_MAX_VERTEX_ELEMENTS || decoded.binding_dwords > SHADER_ROOT_DWORDS)
        return false;
    for (u32 i = 0; i < decoded.parameter_count; i++) {
        const UserDataParameter& p = decoded.parameters[i];
        if (p.range_start > decoded.range_count || p.range_count > decoded.range_count - p.range_start)
            return false;
    }
    bind_tail(&decoded, data + INFO_PREFIX);
    *info = decoded;
    return true;
}

usize code_entry_bytes(const ShaderInfo& info, u32 code_size) {
    return sizeof(CodeHeader) + shader_info_bytes(info) + code_size;
}

// Whether `h` heads an entry of program `key` this build reads, `size` bytes in all.
static bool header_valid(const CodeHeader& h, u64 key, u64 size) {
    return h.magic == CODE_MAGIC && h.format == CODE_FORMAT && h.key == key &&
           h.info_layout == code_store_info_layout() && h.info_size >= INFO_PREFIX &&
           h.code_size && h.code_size <= CODE_STORE_MAX_CODE &&
           size == sizeof(CodeHeader) + (u64)h.info_size + h.code_size;
}

static u64 payload_checksum(u64 key, const u8* payload, usize size) {
    return hash_bytes(payload, size, HASH_BASIS ^ key);
}

usize code_entry_encode(u64 key, const void* code, u32 code_size, const ShaderInfo& info, u8* out) {
    u8* payload = out + sizeof(CodeHeader);
    if (code_entry_bytes(info, code_size) > MAXDWORD)
        return 0;
    u32 info_size = (u32)shader_info_bytes(info);
    shader_info_encode(info, payload);
    memcpy(payload + info_size, code, code_size);
    usize payload_size = info_size + (usize)code_size;
    CodeHeader h = {CODE_MAGIC,
                    CODE_FORMAT,
                    key,
                    code_store_info_layout(),
                    info_size,
                    code_size,
                    payload_checksum(key, payload, payload_size)};
    memcpy(out, &h, sizeof(h));
    return sizeof(h) + payload_size;
}

bool code_entry_decode(const u8* data, usize size, u64 key, const u8** code, u32* code_size,
                       ShaderInfo* info) {
    if (size < sizeof(CodeHeader))
        return false;
    CodeHeader h;
    memcpy(&h, data, sizeof(h));
    if (!header_valid(h, key, size))
        return false;
    const u8* payload = data + sizeof(h);
    if (h.checksum != payload_checksum(key, payload, size - sizeof(h)))
        return false;
    if (!shader_info_decode(payload, h.info_size, info))
        return false;
    *code = payload + h.info_size;
    *code_size = h.code_size;
    return true;
}

// --- files -------------------------------------------------------------------------------------------

struct KnownEntry {
    u64 key;
    u32 stale; // due a refresh of its last write time
    u32 unused;
};

static struct {
    bool open;
    wchar_t folder[MAX_PATH]; // root + "code\", with a trailing backslash
    u64 tag;                  // code_store_tag()
    Array<KnownEntry> known;  // the entries listed at open, by key; not changed until closed
} g_store;

#define FOLDER_NAME L"code\\"

static u64 filetime_u64(const FILETIME& t) {
    return ((u64)t.dwHighDateTime << 32) | t.dwLowDateTime;
}

static u64 now_filetime() {
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    return filetime_u64(now);
}

static int compare_known(const void* a, const void* b) {
    u64 x = ((const KnownEntry*)a)->key, y = ((const KnownEntry*)b)->key;
    return x < y ? -1 : x > y;
}

// The store's most recent use: the latest last write time of any entry (any layout), 0 for none.
static u64 newest_entry(const wchar_t* pattern) {
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return 0;
    u64 newest = 0, key, tag;
    do {
        u64 written = filetime_u64(fd.ftLastWriteTime);
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
            code_entry_parse_name(fd.cFileName, &key, &tag) && written > newest)
            newest = written;
    } while (FindNextFileW(find, &fd));
    FindClose(find);
    return newest;
}

// Lists this build's entries not past `max_age_days` into g_store.known.
static bool list_entries(u32 max_age_days) {
    wchar_t pattern[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s*.code", g_store.folder);
    pattern[MAX_PATH - 1] = 0;
    u64 cutoff = code_store_cutoff(newest_entry(pattern), max_age_days);
    u64 refresh_before = now_filetime() - TOUCH_AFTER_SECONDS * FILETIME_SECOND;
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return GetLastError() == ERROR_FILE_NOT_FOUND; // an empty store
    u64 key, tag;
    do {
        u64 written = filetime_u64(fd.ftLastWriteTime);
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
            !code_entry_parse_name(fd.cFileName, &key, &tag) || tag != g_store.tag || written < cutoff)
            continue; // past its age: left to the prune job (any layout)
        g_store.known.push({key, written < refresh_before ? 1u : 0u, 0});
    } while (FindNextFileW(find, &fd));
    DWORD error = GetLastError();
    FindClose(find);
    if (error != ERROR_NO_MORE_FILES)
        return false;
    if (g_store.known.count)
        qsort(g_store.known.data, g_store.known.count, sizeof(KnownEntry), compare_known);
    return true;
}

bool code_store_open(const wchar_t* root, u32 max_age_days) {
    code_store_close();
    usize n = wcslen(root);
    // Room for the folder and a file name in it (key, tag, process, thread and the temporary suffix).
    if (!n || n + 80 >= MAX_PATH || (root[n - 1] != L'\\' && root[n - 1] != L'/'))
        return false;
    _snwprintf(g_store.folder, MAX_PATH, L"%s%s", root, FOLDER_NAME);
    g_store.folder[MAX_PATH - 1] = 0;
    g_store.tag = code_store_tag();
    if ((!CreateDirectoryW(g_store.folder, nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) ||
        !list_entries(max_age_days)) {
        code_store_close();
        return false;
    }
    g_store.open = true;
    return true;
}

void code_store_close() {
    g_store.open = false;
    g_store.folder[0] = 0;
    g_store.known.release();
}

CodeStoreKnown code_store_known(u64 key) {
    if (!g_store.open)
        return CODE_UNKNOWN;
    u32 lo = 0, hi = g_store.known.count;
    while (lo < hi) {
        u32 mid = lo + (hi - lo) / 2;
        u64 k = g_store.known[mid].key;
        if (k == key)
            return g_store.known[mid].stale ? CODE_KNOWN_STALE : CODE_KNOWN;
        if (k < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return CODE_UNKNOWN;
}

bool code_store_has(u64 key) {
    return code_store_known(key) != CODE_UNKNOWN;
}

static void entry_path(wchar_t* out, u64 key, const wchar_t* suffix) {
    _snwprintf(out, MAX_PATH, L"%s%016llx.%016llx%s", g_store.folder, (unsigned long long)key,
               (unsigned long long)g_store.tag, suffix);
    out[MAX_PATH - 1] = 0;
}

// Whether `path` holds an entry of program `key` of this format and layout, with `code_size` bytes of
// code (0: any), by its header: reading the whole entry to check it costs more than writing it again
// would save, and readers check it anyway, removing damaged ones. Marks the entry as used now when due:
// pruning goes by its last write time.
static bool present(const wchar_t* path, u64 key, u32 code_size) {
    HANDLE f = CreateFileW(path, GENERIC_READ | FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    CodeHeader h;
    DWORD read = 0;
    BY_HANDLE_FILE_INFORMATION info;
    bool found = GetFileInformationByHandle(f, &info) && ReadFile(f, &h, sizeof(h), &read, nullptr) &&
                 read == sizeof(h) &&
                 header_valid(h, key, ((u64)info.nFileSizeHigh << 32) | info.nFileSizeLow) &&
                 (!code_size || h.code_size == code_size);
    if (found) {
        FILETIME stamp;
        GetSystemTimeAsFileTime(&stamp);
        u64 now = filetime_u64(stamp), written = filetime_u64(info.ftLastWriteTime);
        // Failing only shortens the entry's life.
        if (now > written && now - written > TOUCH_AFTER_SECONDS * FILETIME_SECOND)
            SetFileTime(f, nullptr, nullptr, &stamp);
    }
    CloseHandle(f);
    return found;
}

CodeStorePut code_store_put(u64 key, const void* code, u32 code_size, const ShaderInfo& info) {
    if (!g_store.open || !code_size || code_size > CODE_STORE_MAX_CODE) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return CODE_PUT_FAILED;
    }
    wchar_t path[MAX_PATH], temp[MAX_PATH], suffix[48];
    entry_path(path, key, L".code");
    usize bytes = code_entry_bytes(info, code_size);
    if (bytes > MAXDWORD) {
        SetLastError(ERROR_FILE_TOO_LARGE);
        return CODE_PUT_FAILED;
    }
    if (present(path, key, code_size))
        return CODE_PUT_PRESENT;
    u8* file = (u8*)malloc(bytes);
    if (!file) {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return CODE_PUT_FAILED;
    }
    code_entry_encode(key, code, code_size, info, file);
    // Written whole under a name of this thread's (and process's), then renamed over whatever is there (a
    // damaged entry, or one another process renamed into place meanwhile, which holds the same bytes):
    // readers see a whole entry or none.
    _snwprintf(suffix, ARRAY_COUNT(suffix), L".%lu.%lu.tmp", GetCurrentProcessId(), GetCurrentThreadId());
    entry_path(temp, key, suffix);
    HANDLE f = CreateFileW(temp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    bool written = f != INVALID_HANDLE_VALUE;
    DWORD error = written ? ERROR_SUCCESS : GetLastError();
    if (written) {
        DWORD n = 0;
        written = WriteFile(f, file, (DWORD)bytes, &n, nullptr) && n == bytes;
        if (!written)
            error = GetLastError() ? GetLastError() : ERROR_WRITE_FAULT;
        // A close that fails can mean the data never reached the disk (a full disk, delayed writes).
        if (!CloseHandle(f) && written) {
            written = false;
            error = GetLastError();
        }
        if (written && !MoveFileExW(temp, path, MOVEFILE_REPLACE_EXISTING)) {
            written = false;
            error = GetLastError();
        }
    }
    free(file);
    if (written)
        return CODE_PUT_WRITTEN;
    DeleteFileW(temp);
    if (present(path, key, code_size))
        return CODE_PUT_PRESENT; // another process put it there first
    SetLastError(error);
    return CODE_PUT_FAILED;
}

bool code_store_touch(u64 key) {
    if (!g_store.open)
        return false;
    wchar_t path[MAX_PATH];
    entry_path(path, key, L".code");
    return present(path, key, 0);
}

bool code_store_get(u64 key, u8** code, u32* code_size, ShaderInfo* info) {
    *code = nullptr;
    *code_size = 0;
    if (!g_store.open)
        return false;
    wchar_t path[MAX_PATH];
    entry_path(path, key, L".code");
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    LARGE_INTEGER size;
    u8* file = nullptr;
    DWORD read = 0;
    constexpr LONGLONG least = sizeof(CodeHeader) + INFO_PREFIX + 1;
    constexpr LONGLONG most = MAXDWORD; // ReadFile/WriteFile's byte count
    bool whole = GetFileSizeEx(f, &size) && size.QuadPart >= least && size.QuadPart <= most &&
                 (file = (u8*)malloc((usize)size.QuadPart)) != nullptr &&
                 ReadFile(f, file, (DWORD)size.QuadPart, &read, nullptr) && read == (DWORD)size.QuadPart;
    CloseHandle(f);
    const u8* stored = nullptr;
    u32 stored_size = 0;
    bool valid = whole && code_entry_decode(file, (usize)size.QuadPart, key, &stored, &stored_size, info);
    // The name holds the format and layout: a whole file of this name that doesn't check out is damaged.
    // Removed, so that the program is kept again when a title next creates it.
    if (whole && !valid)
        DeleteFileW(path);
    usize stride = ALIGN_UP((usize)stored_size, 4);
    u8* copy = valid ? (u8*)malloc(stride + shader_info_tail_bytes(*info)) : nullptr;
    if (copy) {
        memcpy(copy, stored, stored_size);
        shader_info_copy_tail(info, copy + stride);
    }
    free(file);
    if (!copy)
        return false;
    *code = copy;
    *code_size = stored_size;
    return true;
}

static bool ends_with(const wchar_t* name, const wchar_t* suffix) {
    usize n = wcslen(name), s = wcslen(suffix);
    return n > s && _wcsicmp(name + n - s, suffix) == 0;
}

u32 code_store_prune(u32 max_age_days) {
    if (!g_store.open)
        return 0;
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s*.code", g_store.folder);
    pattern[MAX_PATH - 1] = 0;
    u64 entries_before = code_store_cutoff(newest_entry(pattern), max_age_days);
    _snwprintf(pattern, MAX_PATH, L"%s*", g_store.folder);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find == INVALID_HANDLE_VALUE)
        return 0;
    // A temporary file this old belongs to no write still running.
    u64 temps_before = now_filetime() - TOUCH_AFTER_SECONDS * FILETIME_SECOND;
    u32 removed = 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
            continue;
        u64 written = filetime_u64(fd.ftLastWriteTime);
        // Any entry, of any layout (or a name of no build's: removed when it is as old).
        bool entry = ends_with(fd.cFileName, L".code");
        bool temp = ends_with(fd.cFileName, L".tmp");
        if ((entry && written < entries_before) || (temp && written < temps_before)) {
            _snwprintf(path, MAX_PATH, L"%s%s", g_store.folder, fd.cFileName);
            path[MAX_PATH - 1] = 0;
            if (DeleteFileW(path) && entry)
                removed++;
        }
    } while (FindNextFileW(find, &fd));
    FindClose(find);
    return removed;
}
