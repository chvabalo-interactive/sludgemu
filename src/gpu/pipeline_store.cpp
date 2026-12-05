#include "gpu/pipeline_store.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "common/log.h"
#include "gpu/shader_cache.h"

#define STORE_MAGIC  0x50534c53u // "SLSP"
#define STORE_FORMAT 1u
// No compiled pipeline comes near this; a larger file is damaged.
#define STORE_MAX_FILE (256u << 20)

struct StoreHeader {
    u32 magic;
    u32 format;
    u64 driver;
    u64 key;
    u32 blob_size;
    u32 unused;
    u64 checksum; // of the blob
};

static_assert(sizeof(StoreHeader) == 40, "pipeline store header layout");

static struct {
    bool open;
    u64 driver;
    wchar_t folder[MAX_PATH]; // with a trailing backslash
    SRWLOCK lock;
    // The keys held: open addressing, 0 for free slots (keys are never 0).
    u64* keys;
    u32 key_slots; // a power of two, at least twice the keys
    u32 key_count;
    u64 bytes; // of the files held
    volatile long refused;
} g_store = {false, 0, {}, SRWLOCK_INIT, nullptr, 0, 0, 0, 0};

static u64 hash_bytes(const void* data, usize size) {
    const u8* p = (const u8*)data;
    u64 h = 0xcbf29ce484222325ull;
    for (usize i = 0; i < size; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

// --- the key set (under g_store.lock) ------------------------------------------------------------------

static u32 slot_of(u64 key, u32 slots) {
    return (u32)((key * 0x9e3779b97f4a7c15ull) >> 32) & (slots - 1);
}

static bool keys_has(u64 key) {
    if (!g_store.key_slots)
        return false;
    for (u32 s = slot_of(key, g_store.key_slots);; s = (s + 1) & (g_store.key_slots - 1)) {
        if (g_store.keys[s] == key)
            return true;
        if (!g_store.keys[s])
            return false;
    }
}

static void keys_insert(u64* keys, u32 slots, u64 key) {
    u32 s = slot_of(key, slots);
    while (keys[s] && keys[s] != key)
        s = (s + 1) & (slots - 1);
    keys[s] = key;
}

static void keys_add(u64 key) {
    if (!key || keys_has(key))
        return;
    if ((g_store.key_count + 1) * 2 > g_store.key_slots) {
        u32 slots = g_store.key_slots ? g_store.key_slots * 2 : 1024;
        u64* keys = (u64*)calloc(slots, sizeof(u64));
        if (!keys)
            return; // only lookups miss: the pipeline is made from its file all the same
        for (u32 i = 0; i < g_store.key_slots; i++)
            if (g_store.keys[i])
                keys_insert(keys, slots, g_store.keys[i]);
        free(g_store.keys);
        g_store.keys = keys;
        g_store.key_slots = slots;
    }
    keys_insert(g_store.keys, g_store.key_slots, key);
    g_store.key_count++;
}

// Removing from open addressing: the key's slot is emptied and the run after it put back.
static void keys_remove(u64 key) {
    if (!keys_has(key))
        return;
    u32 mask = g_store.key_slots - 1;
    u32 s = slot_of(key, g_store.key_slots);
    while (g_store.keys[s] != key)
        s = (s + 1) & mask;
    g_store.keys[s] = 0;
    g_store.key_count--;
    for (u32 n = (s + 1) & mask; g_store.keys[n]; n = (n + 1) & mask) {
        u64 k = g_store.keys[n];
        g_store.keys[n] = 0;
        keys_insert(g_store.keys, g_store.key_slots, k);
    }
}

// --- files ---------------------------------------------------------------------------------------------

static void blob_path(wchar_t* out, u64 key, const wchar_t* suffix) {
    _snwprintf(out, MAX_PATH, L"%s%016llx%s", g_store.folder, (unsigned long long)key, suffix);
    out[MAX_PATH - 1] = 0;
}

static void delete_tree(const wchar_t* folder) {
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s\\*", folder);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW f;
    HANDLE h = FindFirstFileW(pattern, &f);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!wcscmp(f.cFileName, L".") || !wcscmp(f.cFileName, L".."))
                continue;
            _snwprintf(path, MAX_PATH, L"%s\\%s", folder, f.cFileName);
            path[MAX_PATH - 1] = 0;
            if (f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                delete_tree(path);
            else
                DeleteFileW(path);
        } while (FindNextFileW(h, &f));
        FindClose(h);
    }
    RemoveDirectoryW(folder);
}

void pipeline_store_open(u64 driver) {
    const wchar_t* generation = shader_cache_folder();
    if (g_store.open || !generation || !generation[0] || !driver)
        return;
    wchar_t root[MAX_PATH];
    _snwprintf(root, MAX_PATH, L"%spipelines", generation);
    root[MAX_PATH - 1] = 0;
    CreateDirectoryW(root, nullptr);
    // Stores of other drivers: their blobs fit no driver this machine runs any more.
    wchar_t pattern[MAX_PATH], name[32];
    _snwprintf(name, ARRAY_COUNT(name), L"%016llx", (unsigned long long)driver);
    _snwprintf(pattern, MAX_PATH, L"%s\\*", root);
    pattern[MAX_PATH - 1] = 0;
    WIN32_FIND_DATAW f;
    HANDLE h = FindFirstFileW(pattern, &f);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!(f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !wcscmp(f.cFileName, L".") ||
                !wcscmp(f.cFileName, L"..") || !wcscmp(f.cFileName, name))
                continue;
            wchar_t old[MAX_PATH];
            _snwprintf(old, MAX_PATH, L"%s\\%s", root, f.cFileName);
            old[MAX_PATH - 1] = 0;
            delete_tree(old);
            LOG_I("gpu", "pipeline store: removed the pipelines of an earlier driver");
        } while (FindNextFileW(h, &f));
        FindClose(h);
    }
    _snwprintf(g_store.folder, MAX_PATH, L"%s\\%s\\", root, name);
    g_store.folder[MAX_PATH - 1] = 0;
    if (!CreateDirectoryW(g_store.folder, nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) {
        LOG_W("gpu", "pipeline store: cannot make its folder (error %lu); pipelines are compiled every run",
              GetLastError());
        return;
    }
    // The keys held, from the file names; files left half written by a process that died are removed.
    _snwprintf(pattern, MAX_PATH, L"%s*", g_store.folder);
    pattern[MAX_PATH - 1] = 0;
    AcquireSRWLockExclusive(&g_store.lock);
    g_store.driver = driver;
    h = FindFirstFileW(pattern, &f);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                continue;
            wchar_t* end = nullptr;
            u64 key = wcstoull(f.cFileName, &end, 16);
            if (end == f.cFileName + 16 && !wcscmp(end, L".pso") && key) {
                keys_add(key);
                g_store.bytes += ((u64)f.nFileSizeHigh << 32) | f.nFileSizeLow;
            } else if (wcsstr(f.cFileName, L".tmp")) {
                wchar_t path[MAX_PATH];
                _snwprintf(path, MAX_PATH, L"%s%s", g_store.folder, f.cFileName);
                path[MAX_PATH - 1] = 0;
                DeleteFileW(path);
            }
        } while (FindNextFileW(h, &f));
        FindClose(h);
    }
    g_store.open = true;
    u32 count = g_store.key_count;
    u64 bytes = g_store.bytes;
    ReleaseSRWLockExclusive(&g_store.lock);
    LOG_I("gpu", "pipeline store: %u compiled pipelines kept for this driver (%llu MiB)", count,
          (unsigned long long)(bytes >> 20));
}

void pipeline_store_close() {
    AcquireSRWLockExclusive(&g_store.lock);
    g_store.open = false;
    free(g_store.keys);
    g_store.keys = nullptr;
    g_store.key_slots = 0;
    g_store.key_count = 0;
    g_store.bytes = 0;
    ReleaseSRWLockExclusive(&g_store.lock);
}

bool pipeline_store_has(u64 key) {
    AcquireSRWLockShared(&g_store.lock);
    bool has = g_store.open && keys_has(key);
    ReleaseSRWLockShared(&g_store.lock);
    return has;
}

void pipeline_store_usage(u32* count, u64* bytes) {
    AcquireSRWLockShared(&g_store.lock);
    *count = g_store.key_count;
    *bytes = g_store.bytes;
    ReleaseSRWLockShared(&g_store.lock);
}

// The blob kept for `key` (malloc'ed; nullptr if none or damaged, which is then deleted).
static u8* load(u64 key, u32* size) {
    wchar_t path[MAX_PATH];
    blob_path(path, key, L".pso");
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return nullptr;
    LARGE_INTEGER file_size;
    u8* file = nullptr;
    DWORD read = 0;
    bool whole =
        GetFileSizeEx(f, &file_size) && file_size.QuadPart > (LONGLONG)sizeof(StoreHeader) &&
        file_size.QuadPart <= STORE_MAX_FILE && (file = (u8*)malloc((usize)file_size.QuadPart)) != nullptr &&
        ReadFile(f, file, (DWORD)file_size.QuadPart, &read, nullptr) && read == (DWORD)file_size.QuadPart;
    CloseHandle(f);
    StoreHeader h = {};
    if (whole)
        memcpy(&h, file, sizeof(h));
    u32 blob = whole ? (u32)(file_size.QuadPart - sizeof(h)) : 0;
    if (!whole || h.magic != STORE_MAGIC || h.format != STORE_FORMAT || h.driver != g_store.driver ||
        h.key != key || h.blob_size != blob || h.checksum != hash_bytes(file + sizeof(h), blob)) {
        free(file);
        if (whole) {
            DeleteFileW(path);
            AcquireSRWLockExclusive(&g_store.lock);
            keys_remove(key);
            ReleaseSRWLockExclusive(&g_store.lock);
        }
        return nullptr;
    }
    memmove(file, file + sizeof(h), blob);
    *size = blob;
    return file;
}

static void drop(u64 key) {
    wchar_t path[MAX_PATH];
    blob_path(path, key, L".pso");
    WIN32_FILE_ATTRIBUTE_DATA a;
    u64 size = GetFileAttributesExW(path, GetFileExInfoStandard, &a)
                   ? ((u64)a.nFileSizeHigh << 32) | a.nFileSizeLow
                   : 0;
    bool deleted = DeleteFileW(path) != 0;
    AcquireSRWLockExclusive(&g_store.lock);
    keys_remove(key);
    if (deleted && g_store.bytes >= size)
        g_store.bytes -= size;
    ReleaseSRWLockExclusive(&g_store.lock);
}

static void keep(u64 key, ID3D12PipelineState* pso) {
    ID3DBlob* blob = nullptr;
    if (FAILED(pso->GetCachedBlob(&blob)) || !blob)
        return;
    usize blob_size = blob->GetBufferSize();
    if (!blob_size || blob_size + sizeof(StoreHeader) > STORE_MAX_FILE) {
        blob->Release();
        return;
    }
    StoreHeader h = {STORE_MAGIC,
                     STORE_FORMAT,
                     g_store.driver,
                     key,
                     (u32)blob_size,
                     0,
                     hash_bytes(blob->GetBufferPointer(), blob_size)};
    // Written whole under a name of this thread's, then renamed: readers (other processes too) see the
    // old file or the new one, never a part.
    wchar_t temp[MAX_PATH], path[MAX_PATH], suffix[40];
    _snwprintf(suffix, ARRAY_COUNT(suffix), L".%lu.%lu.tmp", GetCurrentProcessId(), GetCurrentThreadId());
    blob_path(temp, key, suffix);
    blob_path(path, key, L".pso");
    bool ok = false;
    HANDLE f = CreateFileW(temp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        DWORD written = 0, more = 0;
        ok = WriteFile(f, &h, sizeof(h), &written, nullptr) && written == sizeof(h) &&
             WriteFile(f, blob->GetBufferPointer(), (DWORD)blob_size, &more, nullptr) && more == blob_size;
        CloseHandle(f);
        ok = ok && MoveFileExW(temp, path, MOVEFILE_REPLACE_EXISTING);
        if (!ok)
            DeleteFileW(temp);
    }
    blob->Release();
    if (!ok) {
        LOG_W_ONCE("gpu",
                   "pipeline store: cannot write a pipeline (error %lu); it is compiled again next run",
                   GetLastError());
        return;
    }
    AcquireSRWLockExclusive(&g_store.lock);
    if (!keys_has(key))
        g_store.bytes += sizeof(h) + blob_size;
    keys_add(key);
    ReleaseSRWLockExclusive(&g_store.lock);
}

HRESULT pipeline_store_make(u64 key,
                            HRESULT (*create)(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                                              ID3D12PipelineState** out),
                            void* context, ID3D12PipelineState** out, PipelineOrigin* origin) {
    *out = nullptr;
    *origin = PIPELINE_COMPILED;
    bool use = key && pipeline_store_has(key);
    if (use) {
        u32 size = 0;
        u8* blob = load(key, &size);
        if (blob) {
            D3D12_CACHED_PIPELINE_STATE cached = {blob, size};
            HRESULT hr = create(context, cached, out);
            free(blob);
            if (SUCCEEDED(hr)) {
                *origin = PIPELINE_FROM_STORE;
                return hr;
            }
            // Out of memory says nothing about the blob; the caller tries again later.
            if (hr == E_OUTOFMEMORY)
                return hr;
            // The driver changed in a way its fingerprint missed, or the description doesn't match what
            // the blob was made from: compiled again, and kept anew.
            drop(key);
            *origin = PIPELINE_REFUSED;
            // Named (a few): a key whose descriptions differ between processes is refused every run.
            if (InterlockedIncrement(&g_store.refused) <= 8)
                LOG_W("gpu",
                      "pipeline store: the driver refused kept pipeline %016llx (0x%08lx); it is compiled "
                      "again",
                      (unsigned long long)key, (unsigned long)hr);
        }
    }
    D3D12_CACHED_PIPELINE_STATE none = {};
    HRESULT hr = create(context, none, out);
    if (SUCCEEDED(hr) && key && g_store.open)
        keep(key, *out);
    return hr;
}

struct ComputeMake {
    ID3D12Device* device;
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc;
};

static HRESULT create_compute(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                              ID3D12PipelineState** out) {
    ComputeMake* m = (ComputeMake*)context;
    m->desc.CachedPSO = cached;
    return m->device->CreateComputePipelineState(&m->desc, IID_PPV_ARGS(out));
}

HRESULT pipeline_store_make_compute(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc,
                                    u64 key, ID3D12PipelineState** out, PipelineOrigin* origin) {
    ComputeMake m = {device, desc};
    return pipeline_store_make(key, create_compute, &m, out, origin);
}
