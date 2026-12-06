// Game saves on disk; see game_save_store.h. The layout and the recovery rules are those of larp's
// XGameSave (GPL-3.0-or-later), which takes the recovery rule from VIctory.

#include "hle/xgameruntime/game_save_store.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"

#define READABLE_MAX 100 // characters of a container folder's readable part
#define MANIFEST     L"manifest"

// --- strings and paths -------------------------------------------------------------------------------

static char* dup_string(const char* s, usize n) {
    char* out = (char*)malloc(n + 1);
    if (!out)
        FATAL("out of memory copying a %zu byte name", n);
    memcpy(out, s, n);
    out[n] = 0;
    return out;
}

static u64 fnv1a64(const char* s) {
    u64 h = 0xcbf29ce484222325ull;
    for (; *s; s++)
        h = (h ^ (u8)*s) * 0x100000001b3ull;
    return h;
}

static bool safe_byte(u8 b) {
    return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9') || b == '-' || b == '_';
}

// `name` as a file name, at most `max` characters: safe bytes stay, every other byte becomes %XX (so
// the result never holds a dot). Returns the length.
static usize encode_name(const char* name, wchar_t* out, usize cap, usize max) {
    static const char hex[] = "0123456789ABCDEF";
    usize n = 0;
    for (const u8* p = (const u8*)name; *p; p++) {
        if (safe_byte(*p)) {
            if (n + 1 > max || n + 2 > cap)
                break;
            out[n++] = (wchar_t)*p;
        } else {
            // The cut may fall inside an escape, as larp's does: the hash keeps folders apart.
            for (u32 i = 0; i < 3; i++) {
                if (n + 1 > max || n + 2 > cap)
                    break;
                wchar_t c = i == 0 ? L'%' : (wchar_t)hex[i == 1 ? *p >> 4 : *p & 15];
                out[n++] = c;
            }
        }
    }
    out[n] = 0;
    return n;
}

static int hex_value(wchar_t c) {
    if (c >= L'0' && c <= L'9')
        return c - L'0';
    if (c >= L'A' && c <= L'F')
        return c - L'A' + 10;
    if (c >= L'a' && c <= L'f')
        return c - L'a' + 10;
    return -1;
}

// The name behind a file name from encode_name (malloc'd), or null for other files.
static char* decode_name(const wchar_t* file) {
    usize len = wcslen(file);
    char* out = (char*)malloc(len + 1);
    if (!out)
        FATAL("out of memory decoding a file name");
    usize n = 0;
    for (usize i = 0; i < len; i++) {
        wchar_t c = file[i];
        if (c == L'.' || c > 0x7F)
            goto bad;
        if (c == L'%') {
            int hi = i + 2 < len ? hex_value(file[i + 1]) : -1;
            int lo = hi >= 0 ? hex_value(file[i + 2]) : -1;
            if (lo < 0)
                goto bad;
            out[n++] = (char)(hi << 4 | lo);
            i += 2;
        } else {
            out[n++] = (char)c;
        }
    }
    out[n] = 0;
    return out;
bad:
    free(out);
    return nullptr;
}

// `out` = `dir` + '\' + `leaf` (no separator doubled).
static void join(wchar_t* out, usize cap, const wchar_t* dir, const wchar_t* leaf) {
    usize n = wcslen(dir);
    bool sep = n && dir[n - 1] == L'\\';
    _snwprintf(out, cap, sep ? L"%s%s" : L"%s\\%s", dir, leaf);
    out[cap - 1] = 0;
}

static const wchar_t* leaf_of(const wchar_t* path) {
    const wchar_t* slash = wcsrchr(path, L'\\');
    return slash ? slash + 1 : path;
}

static void blob_path(const wchar_t* version, u32 index, wchar_t* out, usize cap) {
    wchar_t leaf[16];
    _snwprintf(leaf, 16, L"%u", index);
    join(out, cap, version, leaf);
}

static bool is_directory(const WIN32_FIND_DATAW& fd) {
    return (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

static bool is_dot(const wchar_t* name) {
    return wcscmp(name, L".") == 0 || wcscmp(name, L"..") == 0;
}

// Removes a folder and everything in it (best effort).
static void remove_tree(const wchar_t* dir) {
    wchar_t pattern[SAVE_PATH_MAX];
    join(pattern, SAVE_PATH_MAX, dir, L"*");
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pattern, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (is_dot(fd.cFileName))
                continue;
            wchar_t path[SAVE_PATH_MAX];
            join(path, SAVE_PATH_MAX, dir, fd.cFileName);
            if (is_directory(fd))
                remove_tree(path);
            else
                DeleteFileW(path);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryW(dir);
}

static HRESULT io_error(const char* what, const wchar_t* path) {
    DWORD error = GetLastError();
    char narrow[SAVE_PATH_MAX];
    WideCharToMultiByte(CP_UTF8, 0, path, -1, narrow, sizeof(narrow), nullptr, nullptr);
    LOG_W("xgr", "game save: %s %s failed (error %lu)", what, narrow, error);
    if (error == ERROR_DISK_FULL || error == ERROR_HANDLE_DISK_FULL)
        return E_SAVE_OUT_OF_LOCAL_STORAGE;
    return E_SAVE_NO_ACCESS;
}

static bool write_file(const wchar_t* path, const void* data, usize size) {
    HANDLE f = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    const u8* p = (const u8*)data;
    bool ok = true;
    while (ok && size) {
        DWORD chunk = size > (1u << 30) ? (1u << 30) : (DWORD)size;
        DWORD written = 0;
        ok = WriteFile(f, p, chunk, &written, nullptr) && written == chunk;
        p += chunk;
        size -= chunk;
    }
    ok = ok && FlushFileBuffers(f);
    DWORD error = GetLastError();
    CloseHandle(f);
    SetLastError(error);
    return ok;
}

// Reads a whole file. ERROR_FILE_NOT_FOUND / ERROR_PATH_NOT_FOUND are left in GetLastError.
static bool read_file(const wchar_t* path, Array<u8>* out) {
    out->clear();
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    LARGE_INTEGER size;
    bool ok = GetFileSizeEx(f, &size) && size.QuadPart < (1ll << 31);
    if (ok) {
        u8* p = out->grow((u32)size.QuadPart);
        DWORD read = 0;
        ok = size.QuadPart == 0 ||
             (ReadFile(f, p, (DWORD)size.QuadPart, &read, nullptr) && read == size.QuadPart);
    }
    DWORD error = GetLastError();
    CloseHandle(f);
    SetLastError(error);
    return ok;
}

static bool missing(DWORD error) {
    return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
}

// 'v' then a number without leading zeros.
static bool version_number(const wchar_t* name, u64* out) {
    if (name[0] != L'v' || name[1] < L'1' || name[1] > L'9')
        return false;
    u64 n = 0;
    for (const wchar_t* p = name + 1; *p; p++) {
        if (*p < L'0' || *p > L'9' || n > (~0ull - 9) / 10)
            return false;
        n = n * 10 + (u64)(*p - L'0');
    }
    *out = n;
    return true;
}

static bool ends_with(const wchar_t* s, const wchar_t* suffix) {
    usize a = wcslen(s), b = wcslen(suffix);
    return a >= b && wcscmp(s + a - b, suffix) == 0;
}

static s64 unix_time(const FILETIME& t) {
    u64 ticks = (u64)t.dwHighDateTime << 32 | t.dwLowDateTime;
    return (s64)(ticks / 10000000ull) - 11644473600ll;
}

// --- names ---------------------------------------------------------------------------------------------

bool save_valid_container_name(const char* name) {
    usize len = strlen(name);
    if (len == 0 || len > 256)
        return false;
    const char* file = strrchr(name, '/');
    file = file ? file + 1 : name;
    for (const char* p = name; p < file; p++) {
        u8 b = (u8)*p;
        if (!(safe_byte(b) && b != '-') && b != '/')
            return false;
    }
    usize file_len = strlen(file);
    if (file_len == 0 || file[file_len - 1] == '.' || strstr(file, ".."))
        return false;
    for (const char* p = file; *p; p++) {
        if (!safe_byte((u8)*p) && *p != '.')
            return false;
    }
    return true;
}

static void container_leaf(const char* name, wchar_t* out, usize cap) {
    wchar_t readable[READABLE_MAX + 1];
    encode_name(name, readable, ARRAY_COUNT(readable), READABLE_MAX);
    _snwprintf(out, cap, L"%s~%016llx", readable, fnv1a64(name));
    out[cap - 1] = 0;
}

void save_container_dir(const wchar_t* root, const char* name, wchar_t* out, usize cap) {
    wchar_t leaf[READABLE_MAX + 32];
    container_leaf(name, leaf, ARRAY_COUNT(leaf));
    join(out, cap, root, leaf);
}

// --- versions ------------------------------------------------------------------------------------------

void save_container_free(SaveContainer* c) {
    free(c->name);
    free(c->display);
    for (u32 i = 0; i < c->blobs.count; i++)
        free(c->blobs[i].name);
    c->blobs.release();
    c->name = nullptr;
    c->display = nullptr;
}

// Splits a manifest into its strings: u32 LE length, then the bytes (no terminator).
static bool parse_manifest(const Array<u8>& bytes, SaveContainer* out) {
    u32 at = 0, index = 0;
    while (at < bytes.count) {
        if (bytes.count - at < 4)
            return false;
        u32 len;
        memcpy(&len, bytes.data + at, 4);
        at += 4;
        if (len > bytes.count - at || memchr(bytes.data + at, 0, len))
            return false;
        char* s = dup_string((const char*)bytes.data + at, len);
        at += len;
        if (index == 0) {
            out->name = s;
        } else if (index == 1) {
            out->display = s;
        } else {
            SaveBlob b = {s, 0};
            out->blobs.push(b);
        }
        index++;
    }
    return index >= 2;
}

static int compare_desc(const void* a, const void* b) {
    u64 x = *(const u64*)a, y = *(const u64*)b;
    return x < y ? 1 : x > y ? -1 : 0;
}

// The highest complete version in `dir`, whatever its name. Removes unfinished versions, and the
// committed versions older than the one returned. S_FALSE: no container (no folder, or no version).
// A broken newer version keeps its number (`highest`), not its place.
static HRESULT read_current(const wchar_t* dir, SaveContainer* out) {
    memset(out, 0, sizeof(*out));
    wchar_t pattern[SAVE_PATH_MAX];
    join(pattern, SAVE_PATH_MAX, dir, L"*");
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE)
        return missing(GetLastError()) ? S_FALSE : io_error("listing", dir);
    Array<u64> committed = {};
    u64 highest = 0;
    do {
        u64 n;
        if (version_number(fd.cFileName, &n)) {
            highest = n > highest ? n : highest;
            if (is_directory(fd))
                committed.push(n);
        } else if (ends_with(fd.cFileName, L".new")) {
            wchar_t base[MAX_PATH];
            wcsncpy(base, fd.cFileName, MAX_PATH - 1);
            base[MAX_PATH - 1] = 0;
            base[wcslen(base) - 4] = 0;
            if (version_number(base, &n)) {
                wchar_t path[SAVE_PATH_MAX];
                join(path, SAVE_PATH_MAX, dir, fd.cFileName);
                remove_tree(path);
            }
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    if (committed.count)
        qsort(committed.data, committed.count, sizeof(u64), compare_desc);

    HRESULT hr = highest ? E_SAVE_NO_ACCESS : S_FALSE;
    Array<u8> bytes = {};
    for (u32 i = 0; i < committed.count; i++) {
        wchar_t leaf[32], version[SAVE_PATH_MAX], manifest[SAVE_PATH_MAX];
        _snwprintf(leaf, 32, L"v%llu", committed[i]);
        join(version, SAVE_PATH_MAX, dir, leaf);
        join(manifest, SAVE_PATH_MAX, version, MANIFEST);
        if (!read_file(manifest, &bytes)) {
            if (missing(GetLastError()))
                continue;
            hr = io_error("reading", manifest);
            break;
        }
        SaveContainer c = {};
        bool good = parse_manifest(bytes, &c);
        if (good) {
            // A folder holds the container its name says it does.
            wchar_t expected[READABLE_MAX + 32];
            container_leaf(c.name, expected, ARRAY_COUNT(expected));
            good = _wcsicmp(expected, leaf_of(dir)) == 0;
        }
        for (u32 b = 0; good && b < c.blobs.count; b++) {
            wchar_t path[SAVE_PATH_MAX];
            blob_path(version, b, path, SAVE_PATH_MAX);
            WIN32_FILE_ATTRIBUTE_DATA a;
            good = GetFileAttributesExW(path, GetFileExInfoStandard, &a) &&
                   !(a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY);
            if (good)
                c.blobs[b].size = (u64)a.nFileSizeHigh << 32 | a.nFileSizeLow;
        }
        if (!good) {
            save_container_free(&c);
            continue;
        }
        WIN32_FILE_ATTRIBUTE_DATA a;
        c.modified =
            GetFileAttributesExW(manifest, GetFileExInfoStandard, &a) ? unix_time(a.ftLastWriteTime) : 0;
        c.highest = highest;
        wcsncpy(c.version, version, SAVE_PATH_MAX - 1);
        c.version[SAVE_PATH_MAX - 1] = 0;
        for (u32 old = i + 1; old < committed.count; old++) {
            wchar_t path[SAVE_PATH_MAX];
            _snwprintf(leaf, 32, L"v%llu", committed[old]);
            join(path, SAVE_PATH_MAX, dir, leaf);
            remove_tree(path);
        }
        *out = c;
        hr = S_OK;
        break;
    }
    if (hr == E_SAVE_NO_ACCESS && committed.count)
        LOG_W("xgr", "game save: a container has no complete version");
    bytes.release();
    committed.release();
    return hr;
}

HRESULT save_container_read(const wchar_t* dir, const char* name, SaveContainer* out) {
    HRESULT hr = read_current(dir, out);
    if (hr == S_OK && strcmp(out->name, name) != 0) {
        save_container_free(out);
        return S_FALSE;
    }
    return hr;
}

// A blob of a new version: new data, or the previous version's file (`kept`).
struct BlobSource {
    const char* name;
    const u8* data;
    usize size;
    wchar_t kept[SAVE_PATH_MAX]; // empty: `data`
};

static int compare_source(const void* a, const void* b) {
    return strcmp(((const BlobSource*)a)->name, ((const BlobSource*)b)->name);
}

// Writes version `number` of the container in `dir` and commits it.
static HRESULT commit(const wchar_t* dir, u64 number, const char* name, const char* display,
                      const BlobSource* blobs, u32 count) {
    wchar_t leaf[32], staged[SAVE_PATH_MAX], final_dir[SAVE_PATH_MAX];
    _snwprintf(leaf, 32, L"v%llu.new", number);
    join(staged, SAVE_PATH_MAX, dir, leaf);
    _snwprintf(leaf, 32, L"v%llu", number);
    join(final_dir, SAVE_PATH_MAX, dir, leaf);
    remove_tree(staged);
    if (!CreateDirectoryW(dir, nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
        return io_error("creating", dir);
    if (!CreateDirectoryW(staged, nullptr))
        return io_error("creating", staged);

    Array<u8> manifest = {};
    const char* strings[2] = {name, display};
    for (u32 i = 0; i < count + 2; i++) {
        const char* s = i < 2 ? strings[i] : blobs[i - 2].name;
        u32 len = (u32)strlen(s);
        memcpy(manifest.grow(4), &len, 4);
        memcpy(manifest.grow(len), s, len);
    }
    HRESULT hr = S_OK;
    for (u32 i = 0; i < count && hr == S_OK; i++) {
        wchar_t path[SAVE_PATH_MAX];
        blob_path(staged, i, path, SAVE_PATH_MAX);
        if (blobs[i].kept[0]) {
            // Files are never changed in place, so versions may share one.
            if (!CreateHardLinkW(path, blobs[i].kept, nullptr) && !CopyFileW(blobs[i].kept, path, TRUE))
                hr = io_error("keeping", path);
        } else if (!write_file(path, blobs[i].data, blobs[i].size)) {
            hr = io_error("writing", path);
        }
    }
    wchar_t path[SAVE_PATH_MAX];
    join(path, SAVE_PATH_MAX, staged, MANIFEST);
    if (hr == S_OK && !write_file(path, manifest.data, manifest.count))
        hr = io_error("writing", path);
    if (hr == S_OK && !MoveFileExW(staged, final_dir, 0))
        hr = io_error("committing", final_dir);
    if (hr != S_OK)
        remove_tree(staged);
    manifest.release();
    return hr;
}

// --- containers ------------------------------------------------------------------------------------

static int compare_container(const void* a, const void* b) {
    return strcmp(((const SaveContainer*)a)->name, ((const SaveContainer*)b)->name);
}

void save_list(const wchar_t* root, Array<SaveContainer>* out) {
    out->clear();
    wchar_t pattern[SAVE_PATH_MAX];
    join(pattern, SAVE_PATH_MAX, root, L"*");
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE)
        return;
    do {
        if (!is_directory(fd) || is_dot(fd.cFileName))
            continue;
        wchar_t path[SAVE_PATH_MAX];
        join(path, SAVE_PATH_MAX, root, fd.cFileName);
        if (ends_with(fd.cFileName, L".gone")) {
            remove_tree(path);
        } else if (wcschr(fd.cFileName, L'~')) {
            SaveContainer c;
            if (read_current(path, &c) == S_OK)
                out->push(c);
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    if (out->count)
        qsort(out->data, out->count, sizeof(SaveContainer), compare_container);
}

void save_list_free(Array<SaveContainer>* list) {
    for (u32 i = 0; i < list->count; i++)
        save_container_free(&(*list)[i]);
    list->release();
}

static u64 used_bytes(const wchar_t* root) {
    Array<SaveContainer> list = {};
    save_list(root, &list);
    u64 used = 0;
    for (u32 i = 0; i < list.count; i++) {
        for (u32 b = 0; b < list[i].blobs.count; b++)
            used += list[i].blobs[b].size;
    }
    save_list_free(&list);
    return used;
}

static u64 disk_free(const wchar_t* root) {
    ULARGE_INTEGER available;
    return GetDiskFreeSpaceExW(root, &available, nullptr, nullptr) ? available.QuadPart : 0;
}

u64 save_remaining(const wchar_t* root) {
    u64 used = used_bytes(root);
    u64 left = used < SAVE_QUOTA ? SAVE_QUOTA - used : 0;
    u64 free_bytes = disk_free(root);
    return left < free_bytes ? left : free_bytes;
}

// The provider folder that holds container folder `dir`.
static void parent_of(const wchar_t* dir, wchar_t* out, usize cap) {
    wcsncpy(out, dir, cap - 1);
    out[cap - 1] = 0;
    wchar_t* slash = wcsrchr(out, L'\\');
    if (slash)
        slash[1] = 0;
}

HRESULT save_submit(const wchar_t* dir, const char* name, const char* display, const SaveChange* changes,
                    u32 count) {
    SaveContainer current;
    HRESULT hr = read_current(dir, &current);
    if (FAILED(hr))
        return hr;
    bool exists = hr == S_OK;
    if (exists && strcmp(current.name, name) != 0) {
        // Another container's name hashes alike: never mix the two.
        save_container_free(&current);
        return E_SAVE_NO_ACCESS;
    }

    // The blobs after the update: the kept ones, then the changes in order.
    Array<BlobSource> blobs = {};
    u64 replaced = 0;
    for (u32 i = 0; exists && i < current.blobs.count; i++) {
        BlobSource* s = blobs.grow(1);
        s->name = current.blobs[i].name;
        s->data = nullptr;
        s->size = 0;
        blob_path(current.version, i, s->kept, SAVE_PATH_MAX);
        for (u32 c = 0; c < count; c++) {
            if (strcmp(changes[c].name, s->name) == 0) {
                replaced += current.blobs[i].size;
                break;
            }
        }
    }
    for (u32 c = 0; c < count; c++) {
        for (u32 i = 0; i < blobs.count; i++) {
            if (strcmp(blobs[i].name, changes[c].name) == 0) {
                blobs[i] = blobs[--blobs.count];
                break;
            }
        }
        if (changes[c].erase)
            continue;
        BlobSource* s = blobs.grow(1);
        s->name = changes[c].name;
        s->data = changes[c].data;
        s->size = changes[c].size;
        s->kept[0] = 0;
    }
    if (blobs.count)
        qsort(blobs.data, blobs.count, sizeof(BlobSource), compare_source);

    u64 written = 0;
    for (u32 i = 0; i < blobs.count; i++)
        written += blobs[i].kept[0] ? 0 : blobs[i].size;
    wchar_t root[SAVE_PATH_MAX];
    parent_of(dir, root, SAVE_PATH_MAX);
    u64 used = used_bytes(root);
    u64 left = used < SAVE_QUOTA ? SAVE_QUOTA - used : 0;
    if (written > SAVE_UPDATE_MAX) {
        hr = E_SAVE_UPDATE_TOO_BIG;
    } else if (written > left + replaced) {
        hr = E_SAVE_QUOTA_EXCEEDED;
    } else if (written > disk_free(root)) {
        // The new version is written before the old one goes: nothing replaced counts here.
        hr = E_SAVE_OUT_OF_LOCAL_STORAGE;
    } else {
        const char* shown = display ? display : exists ? current.display : "";
        u64 number = exists ? current.highest + 1 : 1;
        hr = commit(dir, number, name, shown, blobs.data, blobs.count);
        // The old version is garbage now; after a crash here it is removed when next read.
        if (hr == S_OK && exists)
            remove_tree(current.version);
    }
    blobs.release();
    if (exists)
        save_container_free(&current);
    return hr;
}

HRESULT save_delete(const wchar_t* root, const char* name) {
    wchar_t dir[SAVE_PATH_MAX];
    save_container_dir(root, name, dir, SAVE_PATH_MAX);
    SaveContainer c;
    HRESULT hr = save_container_read(dir, name, &c);
    if (hr != S_OK)
        return FAILED(hr) ? hr : S_OK;
    save_container_free(&c);
    wchar_t gone[SAVE_PATH_MAX];
    _snwprintf(gone, SAVE_PATH_MAX, L"%s.gone", dir);
    gone[SAVE_PATH_MAX - 1] = 0;
    remove_tree(gone);
    if (!MoveFileExW(dir, gone, 0))
        return io_error("deleting", dir);
    remove_tree(gone);
    return S_OK;
}

HRESULT save_read_blob(const SaveContainer* c, u32 index, u8* out) {
    wchar_t path[SAVE_PATH_MAX];
    blob_path(c->version, index, path, SAVE_PATH_MAX);
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return io_error("reading", path);
    u64 left = c->blobs[index].size;
    bool ok = true;
    while (ok && left) {
        DWORD chunk = left > (1u << 30) ? (1u << 30) : (DWORD)left;
        DWORD read = 0;
        ok = ReadFile(f, out, chunk, &read, nullptr) && read == chunk;
        out += chunk;
        left -= chunk;
    }
    HRESULT hr = ok ? S_OK : io_error("reading", path);
    CloseHandle(f);
    return hr;
}

// --- providers -------------------------------------------------------------------------------------

static int compare_change(const void* a, const void* b) {
    return strcmp(((const SaveChange*)a)->name, ((const SaveChange*)b)->name);
}

// Converts a container of the older layout (folder `old`) into a committed version, then removes it.
static void migrate(const wchar_t* root, const char* name, const wchar_t* old) {
    wchar_t dir[SAVE_PATH_MAX];
    save_container_dir(root, name, dir, SAVE_PATH_MAX);
    SaveContainer done;
    HRESULT hr = save_container_read(dir, name, &done);
    if (FAILED(hr))
        return;
    if (hr == S_OK) {
        save_container_free(&done); // converted before a crash; only the removal is left
    } else {
        Array<u8> display = {};
        wchar_t path[SAVE_PATH_MAX];
        join(path, SAVE_PATH_MAX, old, L".display");
        read_file(path, &display);
        display.push(0);

        Array<SaveChange> blobs = {};
        wchar_t pattern[SAVE_PATH_MAX];
        join(pattern, SAVE_PATH_MAX, old, L"*");
        WIN32_FIND_DATAW fd;
        HANDLE h = FindFirstFileW(pattern, &fd);
        bool ok = h != INVALID_HANDLE_VALUE;
        if (ok) {
            do {
                char* blob = is_directory(fd) ? nullptr : decode_name(fd.cFileName);
                if (!blob)
                    continue;
                Array<u8> data = {};
                join(path, SAVE_PATH_MAX, old, fd.cFileName);
                if (!read_file(path, &data)) {
                    free(blob);
                    data.release();
                    ok = false;
                    break;
                }
                SaveChange c = {blob, data.data, data.count, false};
                blobs.push(c);
            } while (FindNextFileW(h, &fd));
            FindClose(h);
        }
        if (ok) {
            if (blobs.count)
                qsort(blobs.data, blobs.count, sizeof(SaveChange), compare_change);
            hr = save_submit(dir, name, (const char*)display.data, blobs.data, blobs.count);
            ok = hr == S_OK;
        }
        for (u32 i = 0; i < blobs.count; i++) {
            free(blobs[i].name);
            free(blobs[i].data);
        }
        blobs.release();
        display.release();
        if (!ok)
            return;
    }
    remove_tree(old);
    LOG_I("xgr", "game save: container %s moved to the versioned layout", name);
}

bool save_open_provider(const wchar_t* saves, u64 xuid, const char* config, wchar_t* root, usize cap) {
    wchar_t user[24], folder[SAVE_PATH_MAX];
    _snwprintf(user, 24, L"%016llX", xuid);
    // An empty id names no configuration: as a folder it would be the user's folder itself.
    encode_name(config && config[0] ? config : "default", folder, SAVE_PATH_MAX, SAVE_PATH_MAX);
    wchar_t path[SAVE_PATH_MAX];
    join(path, SAVE_PATH_MAX, saves, user);
    if (!CreateDirectoryW(path, nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
        return false;
    join(root, cap, path, folder);
    if (!CreateDirectoryW(root, nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
        return false;
    usize n = wcslen(root);
    if (n + 2 > cap)
        return false;
    root[n] = L'\\';
    root[n + 1] = 0;

    // Containers of the older layout: folders without a hash whose names decode.
    wchar_t pattern[SAVE_PATH_MAX];
    join(pattern, SAVE_PATH_MAX, root, L"*");
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE)
        return true;
    struct OldContainer {
        char* name;
        wchar_t folder[SAVE_PATH_MAX];
    };
    Array<OldContainer> found = {};
    do {
        if (!is_directory(fd) || is_dot(fd.cFileName) || wcschr(fd.cFileName, L'~'))
            continue;
        if (char* name = decode_name(fd.cFileName)) {
            OldContainer* c = found.grow(1);
            c->name = name;
            join(c->folder, SAVE_PATH_MAX, root, fd.cFileName);
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    for (u32 i = 0; i < found.count; i++) {
        migrate(root, found[i].name, found[i].folder);
        free(found[i].name);
    }
    found.release();
    return true;
}
