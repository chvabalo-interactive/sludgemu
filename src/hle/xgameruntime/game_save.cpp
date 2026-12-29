// XGameSave: title save containers, kept on disk by game_save_store.cpp under the title's data folder
// (saves\). Offline there is no cloud copy, so nothing ever needs a sync.
//
// Asynchronous calls do their file work on the title's task queue (XAsync work port) and complete
// there; the blocking calls do the same work on the calling thread. One lock serializes every call
// that touches the disk, so none sees another's half-made version. Callbacks run outside it (they
// may call back in).

#include "hle/xgameruntime/runtime_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/log.h"
#include "core/title.h"
#include "hle/xgameruntime/async.h"
#include "hle/xgameruntime/game_save_store.h"
#include "hle/xgameruntime/user.h"

static SRWLOCK g_saves_lock = SRWLOCK_INIT;

// Shared with launcher cloud import, including a CLI launch or another launcher process.
// A handle with no sharing is released automatically if its process exits.
struct SavesLock {
    HANDLE file = INVALID_HANDLE_VALUE;
    SavesLock() {
        AcquireSRWLockExclusive(&g_saves_lock);
        wchar_t root[MAX_PATH], path[MAX_PATH + 16];
        if (!title_data_dir(L"saves", root, MAX_PATH))
            return;
        swprintf_s(path, L"%s.import.lock", root);
        const u64 until = GetTickCount64() + 15000;
        do {
            file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file != INVALID_HANDLE_VALUE || GetLastError() != ERROR_SHARING_VIOLATION)
                break;
            Sleep(20);
        } while (GetTickCount64() < until);
    }
    ~SavesLock() {
        if (file != INVALID_HANDLE_VALUE)
            CloseHandle(file);
        ReleaseSRWLockExclusive(&g_saves_lock);
    }
    explicit operator bool() const { return file != INVALID_HANDLE_VALUE; }
};

static char* copy_string(const char* s) {
    usize n = strlen(s);
    char* out = (char*)malloc(n + 1);
    if (!out)
        FATAL("out of memory copying a %zu byte string", n);
    memcpy(out, s, n + 1);
    return out;
}

// --- handles ---------------------------------------------------------------------------------------

struct SaveProvider {
    wchar_t root[SAVE_PATH_MAX]; // trailing backslash
};

struct SaveContainerHandle {
    char* name;
    wchar_t dir[SAVE_PATH_MAX];
};

struct SaveUpdate {
    char* name;
    wchar_t dir[SAVE_PATH_MAX];
    char* display; // nullptr: keep the container's
    Array<SaveChange> changes;
};

// The API's records.
struct SaveContainerInfo {
    const char* name;
    const char* display_name;
    u32 blob_count;
    u64 total_size;
    s64 last_modified; // Unix time
    bool needs_sync;
};

struct SaveBlobInfo {
    const char* name;
    u32 size;
};

// What blob reads fill in: an array of these, then the names and data they point to.
struct SaveBlobData {
    SaveBlobInfo info;
    u8* data;
};
static_assert(sizeof(SaveBlobData) == 24, "blob record");

typedef bool CALLBACK ContainerInfoCallback(const SaveContainerInfo* info, void* context);
typedef bool CALLBACK BlobInfoCallback(const SaveBlobInfo* info, void* context);

static void free_update(SaveUpdate* u) {
    for (u32 i = 0; i < u->changes.count; i++) {
        free(u->changes[i].name);
        free(u->changes[i].data);
    }
    u->changes.release();
    free(u->name);
    free(u->display);
    free(u);
}

// --- the work behind each call -----------------------------------------------------------------------

static HRESULT open_provider(const SaveOwner& owner, const char* config, SaveProvider** out) {
    wchar_t saves[MAX_PATH];
    if (!title_data_dir(L"saves", saves, MAX_PATH))
        return E_SAVE_NO_ACCESS;
    wchar_t prefixed[SAVE_PATH_MAX];
    _snwprintf(prefixed, SAVE_PATH_MAX, L"\\\\?\\%s", saves); // no MAX_PATH limit below
    prefixed[SAVE_PATH_MAX - 1] = 0;
    SaveProvider* p = (SaveProvider*)calloc(1, sizeof(SaveProvider));
    if (!p)
        return E_OUTOFMEMORY;
    SavesLock lock;
    if (!lock || !save_open_provider(prefixed, owner.folder, config, p->root, SAVE_PATH_MAX)) {
        free(p);
        return E_SAVE_NO_ACCESS;
    }
    *out = p;
    return S_OK;
}

static HRESULT remaining_quota(const SaveProvider* p, s64* quota) {
    SavesLock lock;
    if (!lock)
        return E_SAVE_NO_ACCESS;
    *quota = (s64)save_remaining(p->root);
    return S_OK;
}

static HRESULT delete_container(const SaveProvider* p, const char* name) {
    if (!save_valid_container_name(name))
        return E_SAVE_INVALID_CONTAINER_NAME;
    SavesLock lock;
    if (!lock)
        return E_SAVE_NO_ACCESS;
    return save_delete(p->root, name);
}

static HRESULT submit_update(const SaveUpdate* u) {
    SavesLock lock;
    if (!lock)
        return E_SAVE_NO_ACCESS;
    return save_submit(u->dir, u->name, u->display, u->changes.data, u->changes.count);
}

// Reads the `name_count` blobs `names` (`all`: every blob) into `out`, laid out as the title gets them
// with pointers relative to `base`. Returns the blob count in `count`.
static HRESULT read_blobs(const SaveContainerHandle* c, bool all, const char* const* names, u32 name_count,
                          Array<u8>* out, u32* count, usize base) {
    out->clear();
    *count = 0;
    SavesLock lock;
    if (!lock)
        return E_SAVE_NO_ACCESS;
    SaveContainer saved;
    HRESULT hr = save_container_read(c->dir, c->name, &saved);
    if (hr != S_OK)
        return FAILED(hr) ? hr : E_SAVE_BLOB_NOT_FOUND;

    u32 wanted = all ? saved.blobs.count : name_count;
    Array<u32> picked = {};
    for (u32 i = 0; i < wanted && hr == S_OK; i++) {
        u32 index = i;
        if (!all) {
            for (index = 0; index < saved.blobs.count; index++) {
                if (names[i] && strcmp(saved.blobs[index].name, names[i]) == 0)
                    break;
            }
            if (index == saved.blobs.count)
                hr = E_SAVE_BLOB_NOT_FOUND;
        }
        if (hr == S_OK && saved.blobs[index].size > 0xFFFFFFFFull)
            hr = E_SAVE_NO_ACCESS;
        picked.push(index);
    }
    if (hr == S_OK) {
        out->resize_zeroed(picked.count * (u32)sizeof(SaveBlobData));
        for (u32 i = 0; i < picked.count && hr == S_OK; i++) {
            const SaveBlob& blob = saved.blobs[picked[i]];
            u32 name_len = (u32)strlen(blob.name) + 1;
            u32 name_at = out->count;
            memcpy(out->grow(name_len), blob.name, name_len);
            u32 data_at = out->count;
            hr = save_read_blob(&saved, picked[i], out->grow((u32)blob.size));
            SaveBlobData record;
            record.info.name = (const char*)(base + name_at);
            record.info.size = (u32)blob.size;
            record.data = (u8*)(base + data_at);
            memcpy(out->data + i * sizeof(SaveBlobData), &record, sizeof(record));
        }
        *count = picked.count;
    }
    picked.release();
    save_container_free(&saved);
    return hr;
}

// Calls `callback` for each container under `p` whose name starts with `prefix` (or equals `exact`)
// until it returns false.
static HRESULT report_containers(const SaveProvider* p, const char* prefix, const char* exact, void* context,
                              ContainerInfoCallback* callback) {
    Array<SaveContainer> list = {};
    {
        SavesLock lock;
        if (!lock)
            return E_SAVE_NO_ACCESS;
        save_list(p->root, &list);
    }
    usize prefix_len = prefix ? strlen(prefix) : 0;
    for (u32 i = 0; i < list.count; i++) {
        const SaveContainer& c = list[i];
        if (exact ? strcmp(c.name, exact) != 0 : strncmp(c.name, prefix ? prefix : "", prefix_len) != 0)
            continue;
        SaveContainerInfo info = {};
        info.name = c.name;
        info.display_name = c.display;
        info.blob_count = c.blobs.count;
        for (u32 b = 0; b < c.blobs.count; b++)
            info.total_size += c.blobs[b].size;
        info.last_modified = c.modified;
        info.needs_sync = false;
        if (!callback(&info, context))
            break;
    }
    save_list_free(&list);
    return S_OK;
}

static HRESULT report_blobs(const SaveContainerHandle* c, const char* prefix, void* context,
                         BlobInfoCallback* callback) {
    SaveContainer saved;
    HRESULT hr;
    {
        SavesLock lock;
        if (!lock)
            return E_SAVE_NO_ACCESS;
        hr = save_container_read(c->dir, c->name, &saved);
    }
    if (hr != S_OK)
        return FAILED(hr) ? hr : S_OK;
    usize prefix_len = prefix ? strlen(prefix) : 0;
    for (u32 i = 0; i < saved.blobs.count; i++) {
        if (prefix && strncmp(saved.blobs[i].name, prefix, prefix_len) != 0)
            continue;
        SaveBlobInfo info = {saved.blobs[i].name, (u32)saved.blobs[i].size};
        if (!callback(&info, context))
            break;
    }
    save_container_free(&saved);
    return S_OK;
}

// --- asynchronous calls --------------------------------------------------------------------------------

enum SaveOpKind : u32 { OP_INITIALIZE, OP_QUOTA, OP_DELETE, OP_READ, OP_SUBMIT };

// One identity per kind, so a result is only taken by its own call's Result function.
static const char* const k_op_names[] = {
    "XGameSaveInitializeProviderAsync", "XGameSaveGetRemainingQuotaAsync", "XGameSaveDeleteContainerAsync",
    "XGameSaveReadBlobDataAsync",       "XGameSaveSubmitUpdateAsync",
};

struct SaveOp {
    SaveOpKind kind;
    SaveOwner owner; // Captured before the handle can close or selection can change.
    const SaveProvider* provider;
    const SaveContainerHandle* container;
    const SaveUpdate* update;
    char* text;              // initialize: configuration id; delete: container name
    Array<char*> blob_names; // read
    bool all_blobs;          // read: every blob
    // Results.
    SaveProvider* made;
    s64 quota;
    Array<u8> blobs; // read: the layout, pointers relative to 0
};

static void free_op(SaveOp* op) {
    free(op->text);
    for (u32 i = 0; i < op->blob_names.count; i++)
        free(op->blob_names[i]);
    op->blob_names.release();
    op->blobs.release();
    free(op->made);
    free(op);
}

static HRESULT run_op(SaveOp* op, usize* result_size) {
    HRESULT hr = S_OK;
    *result_size = 0;
    switch (op->kind) {
    case OP_INITIALIZE:
        hr = open_provider(op->owner, op->text, &op->made);
        *result_size = sizeof(SaveProvider*);
        break;
    case OP_QUOTA:
        hr = remaining_quota(op->provider, &op->quota);
        *result_size = sizeof(s64);
        break;
    case OP_DELETE:
        hr = delete_container(op->provider, op->text);
        break;
    case OP_READ: {
        u32 count;
        hr = read_blobs(op->container, op->all_blobs, op->blob_names.data, op->blob_names.count, &op->blobs,
                        &count, 0);
        *result_size = op->blobs.count;
        break;
    }
    case OP_SUBMIT:
        hr = submit_update(op->update);
        break;
    }
    return hr;
}

static HRESULT CALLBACK save_op_provider(XAsyncOp step, const XAsyncProviderData* data) {
    SaveOp* op = (SaveOp*)data->context;
    switch (step) {
    case XASYNC_OP_BEGIN:
        return XAsyncSchedule(nullptr, data->async, 0);
    case XASYNC_OP_DO_WORK: {
        usize size;
        HRESULT hr = run_op(op, &size);
        XAsyncComplete(nullptr, data->async, hr, SUCCEEDED(hr) ? size : 0);
        return S_OK;
    }
    case XASYNC_OP_GET_RESULT:
        switch (op->kind) {
        case OP_INITIALIZE:
            *(SaveProvider**)data->buffer = op->made;
            op->made = nullptr; // the title's now
            break;
        case OP_QUOTA:
            *(s64*)data->buffer = op->quota;
            break;
        case OP_READ: {
            // The layout's pointers become the title buffer's.
            u8* out = (u8*)data->buffer;
            memcpy(out, op->blobs.data, op->blobs.count);
            usize count = op->blobs.count ? (usize)((SaveBlobData*)out)->info.name / sizeof(SaveBlobData) : 0;
            for (usize i = 0; i < count; i++) {
                SaveBlobData* record = (SaveBlobData*)out + i;
                record->info.name = (const char*)(out + (usize)record->info.name);
                record->data = out + (usize)record->data;
            }
            break;
        }
        default:
            break;
        }
        return S_OK;
    case XASYNC_OP_CLEANUP:
        free_op(op);
        return S_OK;
    default:
        return S_OK;
    }
}

static SaveOp* new_op(SaveOpKind kind) {
    SaveOp* op = (SaveOp*)calloc(1, sizeof(SaveOp));
    if (!op)
        FATAL("out of memory starting a game save call");
    op->kind = kind;
    return op;
}

static HRESULT begin_op(SaveOp* op, XAsyncBlock* async) {
    HRESULT hr =
        XAsyncBegin(nullptr, async, op, &k_op_names[op->kind], k_op_names[op->kind], save_op_provider);
    if (FAILED(hr))
        free_op(op); // never started: no cleanup comes
    return hr;
}

static HRESULT op_result(SaveOpKind kind, XAsyncBlock* async, usize size, void* out, usize* used) {
    return XAsyncGetResult(nullptr, async, &k_op_names[kind], size, out, used);
}

// --- API -----------------------------------------------------------------------------------------------

static HRESULT WINAPI XGameSaveInitializeProvider(RuntimeSelf, void* user, const char* config,
                                                  bool sync_on_demand, SaveProvider** provider) {
    if (!provider)
        return E_INVALIDARG;
    *provider = nullptr;
    SaveOwner owner = {};
    HRESULT hr = xuser_save_owner(user, &owner);
    return FAILED(hr) ? hr : open_provider(owner, config, provider);
}

static HRESULT WINAPI XGameSaveInitializeProviderAsync(RuntimeSelf, void* user, const char* config,
                                                       bool sync_on_demand, XAsyncBlock* async) {
    SaveOwner owner = {};
    HRESULT hr = xuser_save_owner(user, &owner);
    if (FAILED(hr))
        return hr;
    SaveOp* op = new_op(OP_INITIALIZE);
    op->owner = owner;
    op->text = config ? copy_string(config) : nullptr;
    return begin_op(op, async);
}

static HRESULT WINAPI XGameSaveInitializeProviderResult(RuntimeSelf, XAsyncBlock* async,
                                                        SaveProvider** provider) {
    if (!provider)
        return E_INVALIDARG;
    *provider = nullptr;
    return op_result(OP_INITIALIZE, async, sizeof(*provider), provider, nullptr);
}

static void WINAPI XGameSaveCloseProvider(RuntimeSelf, SaveProvider* provider) {
    free(provider);
}

static HRESULT WINAPI XGameSaveGetRemainingQuota(RuntimeSelf, SaveProvider* provider, s64* quota) {
    if (!provider || !quota)
        return E_INVALIDARG;
    return remaining_quota(provider, quota);
}

static HRESULT WINAPI XGameSaveGetRemainingQuotaAsync(RuntimeSelf, SaveProvider* provider,
                                                      XAsyncBlock* async) {
    if (!provider)
        return E_INVALIDARG;
    SaveOp* op = new_op(OP_QUOTA);
    op->provider = provider;
    return begin_op(op, async);
}

static HRESULT WINAPI XGameSaveGetRemainingQuotaResult(RuntimeSelf, XAsyncBlock* async, s64* quota) {
    if (!quota)
        return E_INVALIDARG;
    return op_result(OP_QUOTA, async, sizeof(*quota), quota, nullptr);
}

static HRESULT WINAPI XGameSaveDeleteContainer(RuntimeSelf, SaveProvider* provider, const char* name) {
    if (!provider || !name)
        return E_INVALIDARG;
    return delete_container(provider, name);
}

static HRESULT WINAPI XGameSaveDeleteContainerAsync(RuntimeSelf, SaveProvider* provider, const char* name,
                                                    XAsyncBlock* async) {
    if (!provider || !name)
        return E_INVALIDARG;
    SaveOp* op = new_op(OP_DELETE);
    op->provider = provider;
    op->text = copy_string(name);
    return begin_op(op, async);
}

static HRESULT WINAPI XGameSaveDeleteContainerResult(RuntimeSelf, XAsyncBlock* async) {
    return op_result(OP_DELETE, async, 0, nullptr, nullptr);
}

// A missing container is no error: the callback just doesn't run.
static HRESULT WINAPI XGameSaveGetContainerInfo(RuntimeSelf, SaveProvider* provider, const char* name,
                                                void* context, ContainerInfoCallback* callback) {
    if (!provider || !name || !callback)
        return E_INVALIDARG;
    if (!save_valid_container_name(name))
        return E_SAVE_INVALID_CONTAINER_NAME;
    return report_containers(provider, nullptr, name, context, callback);
}

static HRESULT WINAPI XGameSaveEnumerateContainerInfo(RuntimeSelf, SaveProvider* provider, void* context,
                                                      ContainerInfoCallback* callback) {
    if (!provider || !callback)
        return E_INVALIDARG;
    return report_containers(provider, nullptr, nullptr, context, callback);
}

static HRESULT WINAPI XGameSaveEnumerateContainerInfoByName(RuntimeSelf, SaveProvider* provider,
                                                            const char* prefix, void* context,
                                                            ContainerInfoCallback* callback) {
    if (!provider || !callback)
        return E_INVALIDARG;
    return report_containers(provider, prefix, nullptr, context, callback);
}

// The container exists once an update to it is submitted.
static HRESULT WINAPI XGameSaveCreateContainer(RuntimeSelf, SaveProvider* provider, const char* name,
                                               SaveContainerHandle** container) {
    if (!container)
        return E_INVALIDARG;
    *container = nullptr;
    if (!provider || !name)
        return E_INVALIDARG;
    if (!save_valid_container_name(name))
        return E_SAVE_INVALID_CONTAINER_NAME;
    SaveContainerHandle* c = (SaveContainerHandle*)calloc(1, sizeof(SaveContainerHandle));
    if (!c)
        return E_OUTOFMEMORY;
    c->name = copy_string(name);
    save_container_dir(provider->root, name, c->dir, SAVE_PATH_MAX);
    *container = c;
    return S_OK;
}

static void WINAPI XGameSaveCloseContainer(RuntimeSelf, SaveContainerHandle* container) {
    if (!container)
        return;
    free(container->name);
    free(container);
}

static HRESULT WINAPI XGameSaveEnumerateBlobInfo(RuntimeSelf, SaveContainerHandle* container, void* context,
                                                 BlobInfoCallback* callback) {
    if (!container || !callback)
        return E_INVALIDARG;
    return report_blobs(container, nullptr, context, callback);
}

static HRESULT WINAPI XGameSaveEnumerateBlobInfoByName(RuntimeSelf, SaveContainerHandle* container,
                                                       const char* prefix, void* context,
                                                       BlobInfoCallback* callback) {
    if (!container || !callback)
        return E_INVALIDARG;
    return report_blobs(container, prefix, context, callback);
}

static HRESULT WINAPI XGameSaveReadBlobData(RuntimeSelf, SaveContainerHandle* container, const char** names,
                                            u32* count, usize size, SaveBlobData* blobs) {
    if (!container || !count)
        return E_INVALIDARG;
    Array<u8> layout = {};
    u32 read = 0;
    HRESULT hr = read_blobs(container, names == nullptr, names, *count, &layout, &read, (usize)blobs);
    if (SUCCEEDED(hr)) {
        if (!blobs || size < layout.count) {
            hr = E_SAVE_BUFFER_TOO_SMALL;
        } else {
            memcpy(blobs, layout.data, layout.count);
            *count = read;
        }
    }
    layout.release();
    return hr;
}

static HRESULT WINAPI XGameSaveReadBlobDataAsync(RuntimeSelf, SaveContainerHandle* container,
                                                 const char** names, u32 count, XAsyncBlock* async) {
    if (!container)
        return E_INVALIDARG;
    SaveOp* op = new_op(OP_READ);
    op->container = container;
    op->all_blobs = names == nullptr;
    for (u32 i = 0; names && i < count; i++)
        op->blob_names.push(copy_string(names[i] ? names[i] : ""));
    return begin_op(op, async);
}

static HRESULT WINAPI XGameSaveReadBlobDataResult(RuntimeSelf, XAsyncBlock* async, usize size,
                                                  SaveBlobData* blobs, u32* count) {
    if (!count)
        return E_INVALIDARG;
    *count = 0;
    usize used = 0;
    HRESULT hr = op_result(OP_READ, async, size, blobs, &used);
    // The documented error for a small buffer; the result stays for a retry with a larger one.
    if (hr == HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER))
        return E_SAVE_BUFFER_TOO_SMALL;
    if (SUCCEEDED(hr) && used)
        *count = (u32)((usize)blobs[0].info.name - (usize)blobs) / (u32)sizeof(SaveBlobData);
    return hr;
}

static HRESULT WINAPI XGameSaveCreateUpdate(RuntimeSelf, SaveContainerHandle* container, const char* display,
                                            SaveUpdate** update) {
    if (!update)
        return E_INVALIDARG;
    *update = nullptr;
    if (!container)
        return E_INVALIDARG;
    SaveUpdate* u = (SaveUpdate*)calloc(1, sizeof(SaveUpdate));
    if (!u)
        return E_OUTOFMEMORY;
    u->name = copy_string(container->name);
    memcpy(u->dir, container->dir, sizeof(u->dir));
    u->display = display ? copy_string(display) : nullptr;
    *update = u;
    return S_OK;
}

static void WINAPI XGameSaveCloseUpdate(RuntimeSelf, SaveUpdate* update) {
    if (update)
        free_update(update);
}

static HRESULT WINAPI XGameSaveSubmitBlobWrite(RuntimeSelf, SaveUpdate* update, const char* name,
                                               const u8* data, usize size) {
    if (!update || !name || !name[0] || (!data && size))
        return E_INVALIDARG;
    if (size > SAVE_UPDATE_MAX)
        return E_SAVE_UPDATE_TOO_BIG;
    SaveChange change = {};
    change.name = copy_string(name);
    change.size = size;
    change.data = (u8*)malloc(size ? size : 1);
    if (!change.data)
        return E_OUTOFMEMORY;
    if (size)
        memcpy(change.data, data, size);
    update->changes.push(change);
    return S_OK;
}

static HRESULT WINAPI XGameSaveSubmitBlobDelete(RuntimeSelf, SaveUpdate* update, const char* name) {
    if (!update || !name || !name[0])
        return E_INVALIDARG;
    SaveChange change = {};
    change.name = copy_string(name);
    change.erase = true;
    update->changes.push(change);
    return S_OK;
}

static HRESULT WINAPI XGameSaveSubmitUpdate(RuntimeSelf, SaveUpdate* update) {
    if (!update)
        return E_INVALIDARG;
    return submit_update(update);
}

static HRESULT WINAPI XGameSaveSubmitUpdateAsync(RuntimeSelf, SaveUpdate* update, XAsyncBlock* async) {
    if (!update)
        return E_INVALIDARG;
    SaveOp* op = new_op(OP_SUBMIT);
    op->update = update;
    return begin_op(op, async);
}

static HRESULT WINAPI XGameSaveSubmitUpdateResult(RuntimeSelf, XAsyncBlock* async) {
    return op_result(OP_SUBMIT, async, 0, nullptr, nullptr);
}

// --- interface tables ----------------------------------------------------------------------------

static const GUID k_XGameSave_provider = {
    0x704c3f58, 0xe629, 0x4cc2, {0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2}};
static const GUID k_XGameSave_iids[] = {
    {0x704c3f58, 0xe629, 0x4cc2, {0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6e, 0xe2}}, // older thunk libraries
    {0x1bfff3af, 0xf14a, 0x40a3, {0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9}},
    {0xab4ae4fb, 0x6508, 0x4950, {0xa0, 0x32, 0x45, 0xfd, 0x4b, 0xf8, 0xc4, 0x3b}},
};
static const RuntimeMethod k_XGameSave_methods[] = {
    {3, "XGameSaveInitializeProvider", (void*)&XGameSaveInitializeProvider},
    {4, "XGameSaveInitializeProviderAsync", (void*)&XGameSaveInitializeProviderAsync},
    {5, "XGameSaveInitializeProviderResult", (void*)&XGameSaveInitializeProviderResult},
    {6, "XGameSaveCloseProvider", (void*)&XGameSaveCloseProvider},
    {7, "XGameSaveGetRemainingQuota", (void*)&XGameSaveGetRemainingQuota},
    {8, "XGameSaveGetRemainingQuotaAsync", (void*)&XGameSaveGetRemainingQuotaAsync},
    {9, "XGameSaveGetRemainingQuotaResult", (void*)&XGameSaveGetRemainingQuotaResult},
    {10, "XGameSaveDeleteContainer", (void*)&XGameSaveDeleteContainer},
    {11, "XGameSaveDeleteContainerAsync", (void*)&XGameSaveDeleteContainerAsync},
    {12, "XGameSaveDeleteContainerResult", (void*)&XGameSaveDeleteContainerResult},
    {13, "XGameSaveGetContainerInfo", (void*)&XGameSaveGetContainerInfo},
    {14, "XGameSaveEnumerateContainerInfo", (void*)&XGameSaveEnumerateContainerInfo},
    {15, "XGameSaveEnumerateContainerInfoByName", (void*)&XGameSaveEnumerateContainerInfoByName},
    {16, "XGameSaveCreateContainer", (void*)&XGameSaveCreateContainer},
    {17, "XGameSaveCloseContainer", (void*)&XGameSaveCloseContainer},
    {18, "XGameSaveEnumerateBlobInfo", (void*)&XGameSaveEnumerateBlobInfo},
    {19, "XGameSaveEnumerateBlobInfoByName", (void*)&XGameSaveEnumerateBlobInfoByName},
    {20, "XGameSaveReadBlobData", (void*)&XGameSaveReadBlobData},
    {21, "XGameSaveReadBlobDataAsync", (void*)&XGameSaveReadBlobDataAsync},
    {22, "XGameSaveReadBlobDataResult", (void*)&XGameSaveReadBlobDataResult},
    {23, "XGameSaveCreateUpdate", (void*)&XGameSaveCreateUpdate},
    {24, "XGameSaveCloseUpdate", (void*)&XGameSaveCloseUpdate},
    {25, "XGameSaveSubmitBlobWrite", (void*)&XGameSaveSubmitBlobWrite},
    {26, "XGameSaveSubmitBlobDelete", (void*)&XGameSaveSubmitBlobDelete},
    {27, "XGameSaveSubmitUpdate", (void*)&XGameSaveSubmitUpdate},
    {28, "XGameSaveSubmitUpdateAsync", (void*)&XGameSaveSubmitUpdateAsync},
    {29, "XGameSaveSubmitUpdateResult", (void*)&XGameSaveSubmitUpdateResult},
};
extern const RuntimeApi g_runtime_api_XGameSave =
    RUNTIME_API("XGameSave", &k_XGameSave_provider, k_XGameSave_iids, k_XGameSave_methods);
