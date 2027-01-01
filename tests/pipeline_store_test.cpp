// The pipeline store on the machine's GPU: a compute pipeline is compiled and kept, then made from its
// kept blob; a blob kept under the key of another pipeline (made from another description) isn't handed to
// the driver: deleted, and the pipeline compiled again; a damaged file is never handed to the driver; stores
// of other drivers are removed when the store opens. Concurrent makers of one description under different
// keys share a single driver creation, each holding a reference it releases on its own, and a creation that
// fails is retried; a waiter of higher priority lends it to the creating thread until the creation is done.
// Skipped without a D3D12 device.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include <d3d12.h>
#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "dxil_test_gpu.h"
#include "gpu/graphics_pipeline.h"
#include "gpu/pipeline_store.h"
#include "gpu/warm_prefix_certificate.h"
#include "gpu/shader_cache.h"
#include "gpu/shader_notice.h"
#include "test.h"

static IDxcBlob* compile_shader(const char* source, const wchar_t* profile) {
    DxcCreateInstanceProc create = dxc_entry(L"dxcompiler.dll");
    IDxcCompiler3* compiler = nullptr;
    if (!create || FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))))
        return nullptr;
    DxcBuffer buffer = {source, strlen(source), DXC_CP_UTF8};
    const wchar_t* args[] = {L"-E", L"main", L"-T", profile};
    IDxcResult* result = nullptr;
    HRESULT status = E_FAIL;
    if (SUCCEEDED(compiler->Compile(&buffer, args, ARRAY_COUNT(args), nullptr, IID_PPV_ARGS(&result))))
        result->GetStatus(&status);
    IDxcBlob* object = nullptr;
    if (SUCCEEDED(status))
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr);
    if (result)
        result->Release();
    compiler->Release();
    return object;
}

static IDxcBlob* compile_cs(const char* source) {
    return compile_shader(source, L"cs_6_0");
}

static ID3D12RootSignature* uav_signature(ID3D12Device* device) {
    D3D12_ROOT_PARAMETER1 param = {};
    param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC d = {};
    d.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    d.Desc_1_1.NumParameters = 1;
    d.Desc_1_1.pParameters = &param;
    ID3DBlob* blob = nullptr;
    ID3DBlob* error = nullptr;
    D3D12SerializeVersionedRootSignature(&d, &blob, &error);
    if (error)
        error->Release();
    ID3D12RootSignature* signature = nullptr;
    if (blob) {
        if (SUCCEEDED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                  IID_PPV_ARGS(&signature))))
            pipeline_note_signature(signature, blob->GetBufferPointer(), blob->GetBufferSize());
        blob->Release();
    }
    return signature;
}

static void remove_tree(const wchar_t* dir) {
    wchar_t pattern[MAX_PATH], path[MAX_PATH];
    _snwprintf(pattern, MAX_PATH, L"%s\\*", dir);
    WIN32_FIND_DATAW fd;
    HANDLE find = FindFirstFileW(pattern, &fd);
    if (find != INVALID_HANDLE_VALUE) {
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L".."))
                continue;
            _snwprintf(path, MAX_PATH, L"%s\\%s", dir, fd.cFileName);
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
                remove_tree(path);
            else
                DeleteFileW(path);
        } while (FindNextFileW(find, &fd));
        FindClose(find);
    }
    RemoveDirectoryW(dir);
}

static bool make(ID3D12Device* device, D3D12_COMPUTE_PIPELINE_STATE_DESC& d, u64 key,
                 PipelineOrigin* origin) {
    ID3D12PipelineState* pso = nullptr;
    HRESULT hr = pipeline_store_make_compute(device, d, key, &pso, origin);
    if (pso)
        pso->Release();
    return SUCCEEDED(hr) && pso;
}

// Exercise the live cache without disk hits. All makers retain their references until the join.
struct ConcurrentMake {
    ID3D12Device* device;
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc;
    PipelineDigest digest;
    HANDLE start;
    volatile LONG calls;
    bool fail_first;
};

static HRESULT create_counted(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                              ID3D12PipelineState** out) {
    auto* m = (ConcurrentMake*)context;
    if (InterlockedIncrement(&m->calls) == 1 && m->fail_first)
        return E_FAIL;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = m->desc;
    d.CachedPSO = cached;
    return m->device->CreateComputePipelineState(&d, IID_PPV_ARGS(out));
}

struct ConcurrentWorker {
    ConcurrentMake* make;
    u64 key;
    ID3D12PipelineState* pso;
    PipelineOrigin origin;
    HRESULT hr;
};

static DWORD WINAPI concurrent_make_worker(void* p) {
    auto* w = (ConcurrentWorker*)p;
    WaitForSingleObject(w->make->start, INFINITE);
    w->hr = pipeline_store_make(w->key, w->make->digest, create_counted, w->make, &w->pso, &w->origin);
    return 0;
}

static void concurrent_make_round(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc,
                                  bool fail_first) {
    ConcurrentMake m = {device, desc, {}, CreateEventW(nullptr, TRUE, FALSE, nullptr), 0, fail_first};
    CHECK(m.start);
    if (!m.start)
        return;
    m.digest.parts[0] = pipeline_digest_hash(desc.CS.pShaderBytecode, desc.CS.BytecodeLength);
    m.digest.parts[PIPELINE_DIGEST_SIGNATURE] = pipeline_digest_signature(desc.pRootSignature);
    ConcurrentWorker workers[8] = {};
    HANDLE threads[ARRAY_COUNT(workers)];
    for (u32 i = 0; i < ARRAY_COUNT(workers); i++) {
        workers[i].make = &m;
        workers[i].key = 1 + i;
        threads[i] = CreateThread(nullptr, 0, concurrent_make_worker, &workers[i], 0, nullptr);
        CHECK(threads[i]);
    }
    SetEvent(m.start);
    for (HANDLE thread : threads) {
        if (!thread)
            continue;
        // Never tear down the device or borrowed DXIL underneath a stuck worker.
        if (WaitForSingleObject(thread, 30000) != WAIT_OBJECT_0)
            abort();
        CloseHandle(thread);
    }
    CloseHandle(m.start);
    CHECK(m.calls == 1 + fail_first);
    ID3D12PipelineState* shared = nullptr;
    u32 failed = 0, compiled = 0;
    for (const auto& w : workers) {
        if (FAILED(w.hr)) {
            CHECK(w.hr == E_FAIL && !w.pso);
            failed++;
        } else {
            CHECK(w.pso && (!shared || shared == w.pso));
            compiled += w.origin == PIPELINE_COMPILED;
            if (!shared)
                shared = w.pso;
            else if (w.pso)
                w.pso->Release();
        }
    }
    CHECK(failed == (u32)fail_first && compiled == 1);
    if (shared) {
        ID3DBlob* blob = nullptr;
        CHECK(SUCCEEDED(shared->GetCachedBlob(&blob)) && blob);
        if (blob)
            blob->Release();
        shared->Release();
    }
}

// A waiter of higher priority than the thread creating the same description lends it that priority while
// it waits (it would otherwise wait behind a starved below-normal worker), and the owner gets its own back.
struct LendMake {
    ID3D12Device* device;
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc;
    PipelineDigest digest;
    HANDLE entered; // the owner is inside its creation
    HANDLE release; // the owner may finish it
    volatile LONG calls;
};

static HRESULT create_blocking(void* context, const D3D12_CACHED_PIPELINE_STATE& cached,
                               ID3D12PipelineState** out) {
    auto* m = (LendMake*)context;
    InterlockedIncrement(&m->calls);
    SetEvent(m->entered);
    WaitForSingleObject(m->release, 30000);
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = m->desc;
    d.CachedPSO = cached;
    return m->device->CreateComputePipelineState(&d, IID_PPV_ARGS(out));
}

struct LendWorker {
    LendMake* make;
    u64 key;
    ID3D12PipelineState* pso;
    PipelineOrigin origin;
    HRESULT hr;
    int priority_after; // the thread's priority once the make returned
};

static DWORD WINAPI lend_make_worker(void* p) {
    auto* w = (LendWorker*)p;
    w->hr = pipeline_store_make(w->key, w->make->digest, create_blocking, w->make, &w->pso, &w->origin);
    w->priority_after = GetThreadPriority(GetCurrentThread());
    return 0;
}

static void priority_lend_round(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc) {
    LendMake m = {device, desc, {}, CreateEventW(nullptr, TRUE, FALSE, nullptr),
                  CreateEventW(nullptr, TRUE, FALSE, nullptr), 0};
    CHECK(m.entered && m.release);
    m.digest.parts[0] = pipeline_digest_hash(desc.CS.pShaderBytecode, desc.CS.BytecodeLength);
    m.digest.parts[1] = 0x1e4d; // a description the live cache can't hold from the rounds before
    m.digest.parts[PIPELINE_DIGEST_SIGNATURE] = pipeline_digest_signature(desc.pRootSignature);
    LendWorker owner = {&m, 101}, waiter = {&m, 102};
    HANDLE owner_thread = CreateThread(nullptr, 0, lend_make_worker, &owner, CREATE_SUSPENDED, nullptr);
    CHECK(owner_thread);
    if (!owner_thread || !m.entered || !m.release)
        abort();
    SetThreadPriority(owner_thread, THREAD_PRIORITY_BELOW_NORMAL);
    ResumeThread(owner_thread);
    CHECK(WaitForSingleObject(m.entered, 30000) == WAIT_OBJECT_0);
    HANDLE waiter_thread = CreateThread(nullptr, 0, lend_make_worker, &waiter, CREATE_SUSPENDED, nullptr);
    CHECK(waiter_thread);
    if (!waiter_thread)
        abort();
    SetThreadPriority(waiter_thread, THREAD_PRIORITY_ABOVE_NORMAL);
    ResumeThread(waiter_thread);
    // The waiter lends its priority once it found the owner; poll for it (no other signal exists).
    bool lent = false;
    for (u32 i = 0; i < 3000 && !lent; i++) {
        lent = GetThreadPriority(owner_thread) == THREAD_PRIORITY_ABOVE_NORMAL;
        if (!lent)
            Sleep(10);
    }
    CHECK(lent);
    SetEvent(m.release);
    // Never tear down the device or borrowed DXIL underneath a stuck worker.
    if (WaitForSingleObject(owner_thread, 30000) != WAIT_OBJECT_0 ||
        WaitForSingleObject(waiter_thread, 30000) != WAIT_OBJECT_0)
        abort();
    CloseHandle(owner_thread);
    CloseHandle(waiter_thread);
    CloseHandle(m.entered);
    CloseHandle(m.release);
    CHECK(m.calls == 1);
    CHECK(SUCCEEDED(owner.hr) && owner.pso && owner.origin == PIPELINE_COMPILED);
    CHECK(owner.priority_after == THREAD_PRIORITY_BELOW_NORMAL);
    CHECK(SUCCEEDED(waiter.hr) && waiter.pso == owner.pso && waiter.origin == PIPELINE_FROM_STORE);
    CHECK(waiter.priority_after == THREAD_PRIORITY_ABOVE_NORMAL);
    if (owner.pso)
        owner.pso->Release();
    if (waiter.pso)
        waiter.pso->Release();
}

// These exact certificate comparisons run even on a machine without D3D12.
static void test_warm_prefix_certificate() {
    const u64 driver = 9, key = 10;
    WarmPrefixStamp stamp = {1, 2, 3, 104, 4, 5, 6};
    WarmPrefixRecord record = {};
    record.key = key;
    record.stamp = stamp;
    for (u32 i = 0; i < WARM_PREFIX_PARTS; ++i)
        record.parts[i] = 101 + i;
    record.check = warm_prefix_checksum(record, driver);
    CHECK(warm_prefix_record_matches(record, driver, key, stamp));
    CHECK(!warm_prefix_record_matches(record, driver + 1, key, stamp));
    CHECK(!warm_prefix_record_matches(record, driver, key + 1, stamp));
    // Same-size replacement, same-ID rewrite, restored LastWriteTime but changed ChangeTime.
    for (u32 i = 0; i < 7; ++i) {
        WarmPrefixStamp changed = stamp;
        u64 field = 0;
        memcpy(&field, (u8*)&changed + i * sizeof(u64), sizeof(field));
        field ^= 1;
        memcpy((u8*)&changed + i * sizeof(u64), &field, sizeof(field));
        CHECK(!warm_prefix_record_matches(record, driver, key, changed));
    }
    WarmPrefixStamp unsupported = stamp;
    unsupported.id_lo = unsupported.id_hi = 0;
    CHECK(!warm_prefix_stamp_valid(unsupported));
    CHECK(!warm_prefix_record_matches(record, driver, key, unsupported));
    unsupported = stamp;
    unsupported.changed = 0;
    CHECK(!warm_prefix_stamp_valid(unsupported));
    for (u32 i = 0; i < WARM_PREFIX_PARTS; ++i) {
        WarmPrefixRecord corrupt = record;
        corrupt.parts[i] ^= 1;
        CHECK(!warm_prefix_record_matches(corrupt, driver, key, stamp));
    }
    ++record.check;
    CHECK(!warm_prefix_record_matches(record, driver, key, stamp));
}

struct WarmPrefixFixtureFile {
    u32 magic, format;
    u64 driver, key;
    u32 blob_size, part_count;
    u64 checksum, parts[PIPELINE_DIGEST_PARTS], payload;
};
static_assert(sizeof(WarmPrefixFixtureFile) == 104);

static bool write_warm_prefix_fixture(const wchar_t* file, u64 driver, u64 key, u64 first,
                                      bool valid_header = true, bool flush = false) {
    WarmPrefixFixtureFile data = {0x50534c53u, valid_header ? 1u : 0u, driver, key, 8,
                                  PIPELINE_DIGEST_PARTS, 0, {}, 0};
    data.parts[0] = first;
    HANDLE f = CreateFileW(file, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return false;
    DWORD written = 0;
    bool ok = WriteFile(f, &data, sizeof(data), &written, nullptr) && written == sizeof(data) &&
              (!flush || FlushFileBuffers(f));
    CloseHandle(f);
    return ok;
}

// A real file-system fixture, not a D3D compiler test. It exercises the warm-only
// store path with a valid header and digest and disposable dummy payload. The ordinary
// driver loader is never invoked and requires its own independent full checksum.
static void test_warm_prefix_files() {
    wchar_t temp[MAX_PATH], root[MAX_PATH], path[MAX_PATH], replacement[MAX_PATH], manifest[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_warm_prefix_test_%lu", temp, GetCurrentProcessId());
    remove_tree(root);
    constexpr u64 generation = 0x73570ull, driver = 0x7771ull, key = 0xA721ull;
    if (!shader_cache_open(root, generation)) {
        CHECK(false);
        return;
    }
    pipeline_store_open(driver);
    _snwprintf(path, MAX_PATH, L"%spipelines\\%016llx\\%016llx.pso", shader_cache_root(),
               (unsigned long long)driver, (unsigned long long)key);
    _snwprintf(replacement, MAX_PATH, L"%spipelines\\%016llx\\replacement.tmp", shader_cache_root(),
               (unsigned long long)driver);
    _snwprintf(manifest, MAX_PATH, L"%spipelines\\%016llx\\warm-prefixes.v1.idx", shader_cache_root(),
               (unsigned long long)driver);
    auto write = [=](const wchar_t* file, u64 first, bool valid_header = true) {
        return write_warm_prefix_fixture(file, driver, key, first, valid_header, true);
    };
    CHECK(write(path, 101));
    pipeline_store_close();
    pipeline_store_open(driver);
    u64 digest[PIPELINE_DIGEST_PARTS] = {};
    pipeline_store_warm_prefix_begin();
    bool active = pipeline_store_warm_prefix_test_active();
    CHECK(pipeline_store_warm_read_digest(key, digest) && digest[0] == 101);
    CHECK(pipeline_store_warm_prefix_test_hits() == 0);
    pipeline_store_warm_prefix_end();
    pipeline_store_warm_prefix_begin();
    active = active && pipeline_store_warm_prefix_test_active();
    CHECK(pipeline_store_warm_read_digest(key, digest) && digest[0] == 101);
    if (active) {
        CHECK(GetFileAttributesW(manifest) != INVALID_FILE_ATTRIBUTES);
        CHECK(pipeline_store_warm_prefix_test_hits() == 1);
    } else
        printf("warm prefix: identity/watch unsupported; fallback paths tested\n");
    // Replacement while workers could still be active must invalidate the watch.
    CHECK(write(replacement, 102));
    CHECK(MoveFileExW(replacement, path, MOVEFILE_REPLACE_EXISTING));
    if (active)
        CHECK(pipeline_store_warm_prefix_test_changed(2000));
    CHECK(pipeline_store_warm_read_digest(key, digest) && digest[0] == 102);
    pipeline_store_warm_prefix_end();
    // Persisted stale identity: same size and same key, but not the same file.
    pipeline_store_warm_prefix_begin();
    CHECK(pipeline_store_warm_read_digest(key, digest) && digest[0] == 102);
    CHECK(pipeline_store_warm_prefix_test_hits() == 0);
    pipeline_store_warm_prefix_end();
    pipeline_store_warm_prefix_begin();
    CHECK(pipeline_store_warm_read_digest(key, digest) && digest[0] == 102);
    if (active && pipeline_store_warm_prefix_test_active())
        CHECK(pipeline_store_warm_prefix_test_hits() == 1);
    pipeline_store_warm_prefix_end();
    // A corrupted/replaced prefix must not be hidden by a stale certificate.
    CHECK(write(replacement, 103, false));
    CHECK(MoveFileExW(replacement, path, MOVEFILE_REPLACE_EXISTING));
    pipeline_store_warm_prefix_begin();
    CHECK(!pipeline_store_warm_read_digest(key, digest));
    CHECK(pipeline_store_warm_prefix_test_hits() == 0);
    pipeline_store_warm_prefix_end();
    pipeline_store_close();
    shader_cache_close();
    remove_tree(root);
}

// Opt-in benchmark using the actual captured phase cardinalities and two misses. This exercises the
// real Win32 production prefix read/manifest paths without any GPU, game, or captured PSO contents.
// Creation of the disposable 104-byte fixture files and store opening are outside the measured interval.
static void benchmark_warm_prefix_files() {
    wchar_t gate[2];
    if (!GetEnvironmentVariableW(L"SLUDGE_WARM_PREFIX_BENCH", gate, ARRAY_COUNT(gate)))
        return;
    constexpr u32 phases[] = {1348, 2976, 1389, 6212};
    constexpr u32 total = 11925;
    constexpr u64 generation = 0x73571ull, driver = 0x7772ull;
    wchar_t temp[MAX_PATH], root[MAX_PATH], path[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_warm_prefix_bench_%lu", temp, GetCurrentProcessId());
    remove_tree(root);
    if (!shader_cache_open(root, generation)) {
        CHECK(false);
        return;
    }
    pipeline_store_open(driver);
    bool ready = true;
    for (u64 key = 1; key <= total - 2 && ready; ++key) {
        _snwprintf(path, MAX_PATH, L"%spipelines\\%016llx\\%016llx.pso", shader_cache_root(),
                   (unsigned long long)driver, (unsigned long long)key);
        ready = write_warm_prefix_fixture(path, driver, key, key + 1);
    }
    CHECK(ready);
    pipeline_store_close();
    pipeline_store_open(driver);
    if (ready) {
        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        auto run = [&](const char* label, bool warm) {
            LARGE_INTEGER start, end;
            u32 hits = 0, misses = 0, correct = 0, key = 1;
            QueryPerformanceCounter(&start);
            for (u32 count : phases) {
                if (warm)
                    pipeline_store_warm_prefix_begin();
                for (u32 i = 0; i < count; ++i, ++key) {
                    u64 parts[PIPELINE_DIGEST_PARTS] = {};
                    bool ok = warm ? pipeline_store_warm_read_digest(key, parts)
                                   : pipeline_store_read_digest(key, parts);
                    hits += ok;
                    misses += !ok;
                    correct += key <= total - 2 ? ok && parts[0] == key + 1 : !ok;
                }
            }
            u32 certs = warm ? pipeline_store_warm_prefix_test_hits() : 0;
            if (warm)
                pipeline_store_warm_prefix_end();
            QueryPerformanceCounter(&end);
            printf("warm prefix bench: %s %.3f ms, %u hits / %u misses, %u certified\n", label,
                   1000.0 * (end.QuadPart - start.QuadPart) / frequency.QuadPart, hits, misses, certs);
            CHECK(correct == total && hits == total - 2 && misses == 2);
        };
        run("ordinary-1", false);
        run("first-manifest", true);
        run("repeat-1", true);
        run("ordinary-2", false);
        run("repeat-2", true);
        run("ordinary-3", false);
        run("repeat-3", true);
    }
    pipeline_store_close();
    shader_cache_close();
    remove_tree(root);
}

void test_warm_prefix_cache() {
    test_warm_prefix_certificate();
    test_warm_prefix_files();
    benchmark_warm_prefix_files();
}

void test_pipeline_store() {
    Gpu g = {};
    const char* why = nullptr;
    if (!gpu_init(g, &why)) {
        printf("pipeline store: skipped (%s)\n", why);
        return;
    }
    IDxcBlob* a =
        compile_cs("RWByteAddressBuffer o : register(u0);\n"
                   "[numthreads(64, 1, 1)] void main(uint i : SV_DispatchThreadID) { o.Store(i * 4, i); }\n");
    IDxcBlob* b = compile_cs(
        "RWByteAddressBuffer o : register(u0);\n"
        "[numthreads(32, 1, 1)] void main(uint i : SV_DispatchThreadID) { o.Store(i * 8, i * 5); }\n");
    ID3D12RootSignature* signature = uav_signature(g.device);
    CHECK(a && b && signature);
    if (!a || !b || !signature) {
        gpu_release(g);
        return;
    }
    wchar_t temp[MAX_PATH], root[MAX_PATH], stale[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    _snwprintf(root, MAX_PATH, L"%ssludgemu_store_test_%lu", temp, GetCurrentProcessId());
    remove_tree(root);
    const u64 generation = 0x5107E5107E5107E5ull, driver = 0xD71BE7ull;
    CHECK(shader_cache_open(root, generation));
    // The store of an earlier driver under the shared cache root: removed on open.
    _snwprintf(stale, MAX_PATH, L"%spipelines", shader_cache_root());
    CreateDirectoryW(stale, nullptr);
    _snwprintf(stale, MAX_PATH, L"%spipelines\\00000000000000aa", shader_cache_root());
    CreateDirectoryW(stale, nullptr);
    pipeline_store_open(driver);
    CHECK(GetFileAttributesW(stale) == INVALID_FILE_ATTRIBUTES);

    D3D12_COMPUTE_PIPELINE_STATE_DESC da = {};
    da.pRootSignature = signature;
    da.CS = {a->GetBufferPointer(), a->GetBufferSize()};
    D3D12_COMPUTE_PIPELINE_STATE_DESC db = da;
    db.CS = {b->GetBufferPointer(), b->GetBufferSize()};
    const u64 key_a = 0xA11A, key_b = 0xB22B;
    // Precede the real index entry with a valid record for a missing key and a broken
    // record for key_b (which will later hold a different description). Neither may
    // hide the real alias after reopening the store.
    wchar_t index_path[MAX_PATH];
    _snwprintf(index_path, MAX_PATH, L"%spipelines\\%016llx\\digests.idx", shader_cache_root(),
               (unsigned long long)driver);
    struct IndexRecord {
        u64 key;
        u64 parts[PIPELINE_DIGEST_PARTS];
        u64 check;
    };
    IndexRecord stale_record = {0xBAD};
    stale_record.parts[0] = pipeline_digest_hash(da.CS.pShaderBytecode, da.CS.BytecodeLength);
    stale_record.parts[PIPELINE_DIGEST_SIGNATURE] = pipeline_digest_signature(signature);
    constexpr usize checked_size = sizeof(IndexRecord) - sizeof(u64);
    stale_record.check = pipeline_digest_hash(&stale_record, checked_size);
    IndexRecord damaged_record = stale_record;
    damaged_record.key = key_b;
    damaged_record.check = pipeline_digest_hash(&damaged_record, checked_size) ^ 1;
    HANDLE index = CreateFileW(index_path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
    CHECK(index != INVALID_HANDLE_VALUE);
    if (index != INVALID_HANDLE_VALUE) {
        const IndexRecord records[] = {stale_record, damaged_record};
        DWORD written = 0;
        CHECK(WriteFile(index, records, sizeof(records), &written, nullptr) && written == sizeof(records));
        CloseHandle(index);
    }
    PipelineOrigin origin;
    CHECK(!pipeline_store_has(key_a));
    // Stop the real writer before blob extraction. A compiler must return,
    // a saturated queue must not fall back to caller I/O, and close drains
    // the retained object before the store can be reopened.
    HANDLE entered = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE resume = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!entered || !resume)
        abort();
    pipeline_store_test_gate(entered, resume);
    pipeline_store_start_writer(1);
    {
        PipelineStoreWrite write;
        ID3D12PipelineState* first = nullptr;
        const u32 before = shader_activity.completed.load();
        CHECK(SUCCEEDED(pipeline_store_make_compute(g.device, da, key_a, &first, &origin, false, &write)));
        CHECK(first && origin == PIPELINE_COMPILED && !pipeline_store_has(key_a));
        CHECK(shader_activity.active == 0 && shader_activity.completed == before);
        // A draw can obtain the exact live object before its owner persists
        // anything. Both callers can then release it before the write runs.
        ID3D12PipelineState* second = nullptr;
        CHECK(SUCCEEDED(pipeline_store_make_compute(g.device, da, key_a, &second, &origin, true)));
        CHECK(second && second == first && origin == PIPELINE_FROM_STORE && !pipeline_store_has(key_a));
        CHECK(shader_activity.completed == before);
        if (second)
            second->Release();
        if (first)
            first->Release();
    }
    CHECK(WaitForSingleObject(entered, 5000) == WAIT_OBJECT_0);
    CHECK(!pipeline_store_has(key_a));
    CHECK(make(g.device, db, key_b, &origin) && origin == PIPELINE_COMPILED);
    CHECK(!pipeline_store_has(key_b));
    SetEvent(resume);
    pipeline_store_close();
    pipeline_store_test_gate(nullptr, nullptr);
    CloseHandle(entered);
    CloseHandle(resume);
    pipeline_store_open(driver);
    CHECK(!pipeline_store_has(key_b));
    CHECK(pipeline_store_has(key_a));
    {
        PipelineDemandScope draw;
        const u32 before_blob = shader_activity.completed.load();
        CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_FROM_STORE);
        CHECK(shader_activity.completed == before_blob);
        // Key 0: made for this draw, not kept.
        CHECK(make(g.device, db, 0, &origin) && origin == PIPELINE_COMPILED);
        CHECK(shader_activity.active == 0 && shader_activity.completed == before_blob + 1);
    }
    u32 count = 0;
    u64 bytes = 0;
    pipeline_store_usage(&count, &bytes);
    CHECK(count == 1 && bytes > 0);

    // Another pipeline's blob under b's key (a copy of a's file): its digest names another description, so
    // b is compiled and kept, and made from its own blob next time.
    wchar_t path_a[MAX_PATH], path_b[MAX_PATH];
    _snwprintf(path_a, MAX_PATH, L"%spipelines\\%016llx\\%016llx.pso", shader_cache_root(),
               (unsigned long long)driver, (unsigned long long)key_a);
    _snwprintf(path_b, MAX_PATH, L"%spipelines\\%016llx\\%016llx.pso", shader_cache_root(),
               (unsigned long long)driver, (unsigned long long)key_b);
    CHECK(GetFileAttributesW(path_a) != INVALID_FILE_ATTRIBUTES);
    u64 digest_a[PIPELINE_DIGEST_PARTS] = {};
    CHECK(pipeline_store_read_digest(key_a, digest_a));
    CHECK(digest_a[0] == pipeline_digest_hash(da.CS.pShaderBytecode, da.CS.BytecodeLength));
    CHECK(digest_a[PIPELINE_DIGEST_SIGNATURE] == pipeline_digest_signature(signature));
    CHECK(!pipeline_store_read_digest(0xDEADull, digest_a));
    // Start with no live objects. A mismatched replay must not reach the driver.
    // The exact one survives unrelated inserts until demand uses it.
    pipeline_store_close();
    ConcurrentMake replay = {};
    replay.device = g.device;
    replay.desc = da;
    memcpy(replay.digest.parts, digest_a, sizeof(digest_a));
    CHECK(pipeline_store_prefetch(key_a, replay.digest, create_counted, &replay) == ReplayResult::Unavailable);
    CHECK(replay.calls == 0);
    pipeline_store_open(driver);
    replay.digest.parts[0] ^= 1;
    CHECK(pipeline_store_prefetch(key_a, replay.digest, create_counted, &replay) == ReplayResult::Unavailable);
    CHECK(replay.calls == 0);
    replay.digest.parts[0] ^= 1;
    // A speculative admission refusal releases the claim, not the stored blob.
    auto decline = [](void*, const D3D12_CACHED_PIPELINE_STATE&, ID3D12PipelineState**) -> HRESULT {
        return S_FALSE;
    };
    CHECK(pipeline_store_prefetch(key_a, replay.digest, decline, nullptr) == ReplayResult::Deferred);
    auto pressure = [](void*, const D3D12_CACHED_PIPELINE_STATE&, ID3D12PipelineState**) -> HRESULT {
        return E_OUTOFMEMORY;
    };
    CHECK(pipeline_store_prefetch(key_a, replay.digest, pressure, nullptr) == ReplayResult::OutOfMemory);
    CHECK(pipeline_store_has(key_a));
    replay.fail_first = true;
    CHECK(pipeline_store_prefetch(key_a, replay.digest, create_counted, &replay) == ReplayResult::Unavailable);
    CHECK(replay.calls == 1);
    // Demand retries after a speculative failure. While the owner is inside
    // creation, a second prefetch must return without waiting or compiling.
    LendMake pending = {g.device, da, replay.digest, CreateEventW(nullptr, TRUE, FALSE, nullptr),
                        CreateEventW(nullptr, TRUE, FALSE, nullptr), 0};
    LendWorker demand = {&pending, key_a};
    HANDLE thread = CreateThread(nullptr, 0, lend_make_worker, &demand, 0, nullptr);
    if (!thread || !pending.entered || !pending.release || WaitForSingleObject(pending.entered, 30000) != WAIT_OBJECT_0)
        abort();
    CHECK(pipeline_store_prefetch(key_a, replay.digest, create_counted, &replay) == ReplayResult::Deferred);
    CHECK(replay.calls == 1);
    SetEvent(pending.release);
    if (WaitForSingleObject(thread, 30000) != WAIT_OBJECT_0)
        abort();
    CHECK(pending.calls == 1 && demand.hr == S_OK && demand.pso && demand.origin == PIPELINE_FROM_STORE);
    if (demand.pso)
        demand.pso->Release();
    CloseHandle(thread);
    CloseHandle(pending.entered);
    CloseHandle(pending.release);
    pipeline_store_close();
    pipeline_store_open(driver);
    // A verified alias is usable even when the requested identity has no file.
    CHECK(pipeline_store_prefetch(0xdead, replay.digest, create_counted, &replay, 5000) == ReplayResult::Ready);
    CHECK(pipeline_store_live_candidate(0xdead));
    // A second alias can use the live object even if the backing file is temporarily gone.
    // Speculation must not consume the pending object or try to recreate it.
    wchar_t saved_a[MAX_PATH];
    _snwprintf(saved_a, MAX_PATH, L"%s.saved", path_a);
    CHECK(MoveFileExW(path_a, saved_a, 0));
    CHECK(!pipeline_store_has_digest(replay.digest));
    CHECK(pipeline_store_prefetch(0xdeae, replay.digest, create_counted, &replay) == ReplayResult::Ready);
    CHECK(MoveFileExW(saved_a, path_a, 0));
    CHECK(!pipeline_store_live_compute(db)); // same root, different shader
    pipeline_store_bound_live(1); // only one slot: an unrelated cheap build must not evict this one
    CHECK(!pipeline_live_has_room());
    CHECK(replay.calls == 2);
    CHECK(make(g.device, db, key_b, &origin) && origin == PIPELINE_COMPILED);
    ID3D12PipelineState* consumed = nullptr;
    CHECK(SUCCEEDED(pipeline_store_make(key_a, replay.digest, create_counted, &replay, &consumed, &origin)));
    ID3D12PipelineState* exact = pipeline_store_live_compute(da);
    CHECK(consumed && exact == consumed && replay.calls == 2);
    CHECK(pipeline_live_has_room()); // the next preparation can reuse this consumed slot
    if (exact)
        exact->Release();
    if (consumed)
        consumed->Release();
    // Consuming a costly replay must not turn the next insertion into an eviction.
    D3D12_COMPUTE_PIPELINE_STATE_DESC other = da;
    PipelineDigest distinct = replay.digest;
    distinct.parts[1] = 77;
    ID3D12PipelineState* extra = nullptr;
    ConcurrentMake insert = {g.device, other, distinct};
    CHECK(SUCCEEDED(pipeline_store_make(0x777, distinct, create_counted, &insert, &extra, &origin)));
    if (extra)
        extra->Release();
    consumed = nullptr;
    CHECK(SUCCEEDED(pipeline_store_make(key_a, replay.digest, create_counted, &replay, &consumed, &origin)));
    CHECK(consumed && replay.calls == 2);
    if (consumed)
        consumed->Release();
    pipeline_store_drop(0x777);
    pipeline_store_drop(key_b);
    pipeline_store_close();
    pipeline_store_open(driver);
    // The header names its key: patched to b's.
    HANDLE f = CreateFileW(path_a, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    DWORD size = GetFileSize(f, nullptr), read = 0;
    u8* file = (u8*)malloc(size);
    CHECK(ReadFile(f, file, size, &read, nullptr) && read == size);
    CloseHandle(f);
    memcpy(file + 16, &key_b, sizeof(key_b)); // StoreHeader.key
    f = CreateFileW(path_b, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    DWORD written = 0;
    CHECK(WriteFile(f, file, size, &written, nullptr) && written == size);
    CloseHandle(f);
    // Reopened: the store lists what is on disk.
    pipeline_store_close();
    pipeline_store_open(driver);
    CHECK(pipeline_store_has(key_a) && pipeline_store_has(key_b));
    CHECK(pipeline_store_has_compute(da, key_b) && !pipeline_store_has_compute(db, key_b));
    CHECK(make(g.device, db, key_b, &origin) && origin == PIPELINE_REFUSED);
    CHECK(pipeline_store_has_compute(db, key_b));
    CHECK(make(g.device, db, key_b, &origin) && origin == PIPELINE_FROM_STORE);

    // A damaged file (one byte of the blob flipped): deleted unread by the driver, compiled again.
    f = CreateFileW(path_a, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    SetFilePointer(f, (LONG)size - 1, nullptr, FILE_BEGIN);
    u8 last = file[size - 1] ^ 0xFF;
    CHECK(WriteFile(f, &last, 1, &written, nullptr) && written == 1);
    CloseHandle(f);
    // The digest still matches, but a cold compile must wait for the caller's memory admission.
    CHECK(pipeline_store_has_compute(da, key_a));
    ID3D12PipelineState* cached = nullptr;
    const u32 before_miss = shader_activity.completed.load();
    CHECK(pipeline_store_make_compute(g.device, da, key_a, &cached, &origin, true) == PIPELINE_E_CACHE_MISS);
    CHECK(shader_activity.completed == before_miss);
    CHECK(!cached && !pipeline_store_has(key_a));
    CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_COMPILED);
    CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_FROM_STORE);

    // A pipeline written by another process (e.g. a warm-up helper) while this store is open: noting it
    // registers the file so this process loads it from disk without reopening the store.
    const u64 key_c = 0xC44C;
    wchar_t path_c[MAX_PATH];
    _snwprintf(path_c, MAX_PATH, L"%spipelines\\%016llx\\%016llx.pso", shader_cache_root(),
               (unsigned long long)driver, (unsigned long long)key_c);
    memcpy(file + 16, &key_c, sizeof(key_c)); // StoreHeader.key
    f = CreateFileW(path_c, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    CHECK(f != INVALID_HANDLE_VALUE && WriteFile(f, file, size, &written, nullptr) && written == size);
    if (f != INVALID_HANDLE_VALUE)
        CloseHandle(f);
    u32 before_count = 0, after_count = 0, again_count = 0;
    u64 before_bytes = 0, after_bytes = 0, again_bytes = 0;
    pipeline_store_usage(&before_count, &before_bytes);
    CHECK(!pipeline_store_has(key_c));
    pipeline_store_note(0xDEADull);
    CHECK(!pipeline_store_has(0xDEADull));
    pipeline_store_note(key_c);
    CHECK(pipeline_store_has(key_c));
    pipeline_store_usage(&after_count, &after_bytes);
    CHECK(after_count == before_count + 1 && after_bytes == before_bytes + size);
    pipeline_store_note(key_c);
    pipeline_store_usage(&again_count, &again_bytes);
    CHECK(again_count == after_count && again_bytes == after_bytes);
    CHECK(make(g.device, da, key_c, &origin) && origin == PIPELINE_FROM_STORE);
    // Size-gated drop: keeps files larger than the limit and removes those at or below it.
    CHECK(!pipeline_store_drop_if_small(key_c, size - 1));
    CHECK(pipeline_store_has(key_c));
    CHECK(GetFileAttributesW(path_c) != INVALID_FILE_ATTRIBUTES);
    CHECK(pipeline_store_drop_if_small(key_c, size));
    CHECK(!pipeline_store_has(key_c));
    CHECK(GetFileAttributesW(path_c) == INVALID_FILE_ATTRIBUTES);
    u32 dropped_count = 0;
    u64 dropped_bytes = 0;
    pipeline_store_usage(&dropped_count, &dropped_bytes);
    CHECK(dropped_count == before_count && dropped_bytes == before_bytes);

    // Direct hits still hand the driver the exact blob from a pre-digest file (its payload
    // starts immediately after the header, not after the current header and digest prefix).
    constexpr DWORD header_size = 40, prefix_size = header_size + sizeof(digest_a);
    u32 no_parts = 0;
    u64 legacy_checksum = pipeline_digest_hash(file + prefix_size, size - prefix_size);
    memcpy(file + 28, &no_parts, sizeof(no_parts)); // StoreHeader.part_count
    memcpy(file + 32, &legacy_checksum, sizeof(legacy_checksum)); // StoreHeader.checksum
    f = CreateFileW(path_c, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    CHECK(f != INVALID_HANDLE_VALUE);
    if (f != INVALID_HANDLE_VALUE) {
        CHECK(WriteFile(f, file, header_size, &written, nullptr) && written == header_size);
        DWORD legacy_blob_size = size - prefix_size;
        CHECK(WriteFile(f, file + prefix_size, legacy_blob_size, &written, nullptr) &&
              written == legacy_blob_size);
        CloseHandle(f);
    }
    free(file);
    pipeline_store_close();
    pipeline_store_open(driver);
    CHECK(pipeline_store_has(key_c) && !pipeline_store_read_digest(key_c, digest_a));
    cached = nullptr;
    CHECK(SUCCEEDED(pipeline_store_make_compute(g.device, da, key_c, &cached, &origin, true)) &&
          cached && origin == PIPELINE_FROM_STORE && pipeline_store_has(key_c));
    if (cached)
        cached->Release();
    pipeline_store_drop(key_c);

    // Mesh pipeline round-trip through the pipeline store (when the GPU supports mesh shaders).
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 o7 = {};
    if (SUCCEEDED(g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &o7, sizeof(o7))) &&
        o7.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED) {
        IDxcBlob* ms = compile_shader(
            "struct V { float4 pos : SV_Position; };\n"
            "[outputtopology(\"triangle\")] [numthreads(1, 1, 1)]\n"
            "void main(out vertices V verts[3], out indices uint3 tris[1]) {\n"
            "    SetMeshOutputCounts(3, 1);\n"
            "    verts[0].pos = float4(0, 0.5, 0, 1);\n"
            "    verts[1].pos = float4(0.5, -0.5, 0, 1);\n"
            "    verts[2].pos = float4(-0.5, -0.5, 0, 1);\n"
            "    tris[0] = uint3(0, 1, 2);\n"
            "}\n",
            L"ms_6_6");
        IDxcBlob* ps = compile_shader("float4 main() : SV_Target { return float4(1, 0, 0, 1); }\n", L"ps_6_6");
        CHECK(ms && ps);
        if (ms && ps) {
            graphics_pipeline_init(g.device);
            PipelineFixedState fixed = {};
            fixed.blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
            fixed.rasterizer.FillMode = D3D12_FILL_MODE_SOLID;
            fixed.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
            fixed.rasterizer.DepthClipEnable = TRUE;
            fixed.sample_mask = UINT_MAX;
            fixed.topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            PipelineOutputs outputs = {};
            outputs.render_target_count = 1;
            outputs.render_target_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            outputs.sample_count = 1;
            ShaderBinary ms_bin = {}, ps_bin = {};
            ms_bin.dxil = ms->GetBufferPointer();
            ms_bin.dxil_size = ms->GetBufferSize();
            ps_bin.dxil = ps->GetBufferPointer();
            ps_bin.dxil_size = ps->GetBufferSize();
            GraphicsPipelineDesc* mesh_desc = (GraphicsPipelineDesc*)malloc(sizeof(GraphicsPipelineDesc));
            CHECK(mesh_desc && graphics_pipeline_describe(fixed, outputs, true, signature, ms_bin, &ps_bin,
                                                          nullptr, mesh_desc));
            if (mesh_desc) {
                const u64 key_m = 0xC33C;
                ID3D12PipelineState *pso1 = nullptr, *pso2 = nullptr, *pso3 = nullptr;
                PipelineOrigin o1 = PIPELINE_COMPILED, o2 = PIPELINE_COMPILED, o3 = PIPELINE_COMPILED;
                HRESULT hr1 = graphics_pipeline_create(*mesh_desc, key_m, &pso1, &o1);
                pipeline_store_close();
                pipeline_store_open(driver); // exercise the actual mesh blob, not a live hit
                HRESULT hr2 = graphics_pipeline_create(*mesh_desc, key_m, &pso2, &o2);
                CHECK(SUCCEEDED(hr1) && pso1 && o1 == PIPELINE_COMPILED);
                CHECK(SUCCEEDED(hr2) && pso2);
                HRESULT hr3 = graphics_pipeline_create(*mesh_desc, key_m, &pso3, &o3);
                CHECK(SUCCEEDED(hr3) && pso3);
                CHECK(o2 == PIPELINE_FROM_STORE || o2 == PIPELINE_REFUSED);
                CHECK(o3 == PIPELINE_FROM_STORE && pso3 == pso2 && pipeline_store_has(key_m));
                // The helper deliberately recompiles an exact kept pipeline without its stored
                // blob. Its digest must be identical, and a mismatched description must instead
                // follow ordinary store creation and publish its new exact digest.
                PipelineDigest desired;
                graphics_pipeline_digest(*mesh_desc, &desired);
                u64 kept[PIPELINE_DIGEST_PARTS] = {};
                CHECK(pipeline_store_read_digest(key_m, kept) && !memcmp(kept, desired.parts, sizeof(kept)));
                LARGE_INTEGER start = {};
                ID3D12PipelineState* warm = nullptr;
                CHECK(SUCCEEDED(graphics_pipeline_create_for_warmup(*mesh_desc, key_m, &warm, &start)) && warm);
                CHECK(start.QuadPart && pipeline_store_read_digest(key_m, kept) &&
                      !memcmp(kept, desired.parts, sizeof(kept)));
                if (warm)
                    warm->Release();
                // A distinct, valid sample mask changes the digest, independently of shader bytes.
                mesh_desc->stream.sample_mask.value = 1;
                graphics_pipeline_digest(*mesh_desc, &desired);
                CHECK(memcmp(kept, desired.parts, sizeof(kept)) != 0);
                warm = nullptr;
                CHECK(SUCCEEDED(graphics_pipeline_create_for_warmup(*mesh_desc, key_m, &warm, &start)) && warm);
                CHECK(pipeline_store_read_digest(key_m, kept) && !memcmp(kept, desired.parts, sizeof(kept)));
                if (warm)
                    warm->Release();
                // Missing direct key: no prefix match, but ordinary exact-content reuse is allowed.
                warm = nullptr;
                const u64 absent = 0xC44Cull;
                CHECK(!pipeline_store_has(absent));
                CHECK(SUCCEEDED(graphics_pipeline_create_for_warmup(*mesh_desc, absent, &warm, &start)) && warm);
                if (warm)
                    warm->Release();
                if (pso1)
                    pso1->Release();
                if (pso2)
                    pso2->Release();
                if (pso3)
                    pso3->Release();
                free(mesh_desc);
            }
            graphics_pipeline_init(nullptr);
        }
        if (ms)
            ms->Release();
        if (ps)
            ps->Release();
    }

    // Cross-generation content-addressed reuse: switch to generation G2 under the same cache root.
    // key_a (unchanged DXIL) is reused directly from the shared store; key_b holds db's blob, so da is
    // refused by digest check under key_b but the identical description is reused from key_a's blob.
    const u64 generation2 = 0x6207E6207E6207E6ull;
    pipeline_store_close();
    shader_cache_close();
    CHECK(shader_cache_open(root, generation2));
    pipeline_store_open(driver);
    CHECK(pipeline_store_has(key_a) && pipeline_store_has(key_b));
    // Description lookup by digest: matches across keys after reopen; another description doesn't.
    PipelineDigest digest_da = {}, digest_db = {};
    digest_da.parts[0] = pipeline_digest_hash(da.CS.pShaderBytecode, da.CS.BytecodeLength);
    digest_da.parts[PIPELINE_DIGEST_SIGNATURE] = pipeline_digest_signature(signature);
    digest_db = digest_da;
    digest_db.parts[0] = pipeline_digest_hash(db.CS.pShaderBytecode, db.CS.BytecodeLength);
    PipelineDigest digest_other = digest_db;
    digest_other.parts[1] = 0x1234; // no kept pipeline was made from this description
    CHECK(pipeline_store_has_digest(digest_da));
    CHECK(pipeline_store_has_digest(digest_db));
    CHECK(!pipeline_store_has_digest(digest_other));
    CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_FROM_STORE);
    CHECK(make(g.device, da, key_b, &origin) && origin == PIPELINE_FROM_STORE); // digest reuse across keys
    CHECK(make(g.device, da, key_b, &origin) && origin == PIPELINE_FROM_STORE);
    // A stale index entry (its blob gone) doesn't count: the candidate header is revalidated.
    CHECK(DeleteFileW(path_b));
    CHECK(!pipeline_store_has_digest(digest_db));
    CHECK(pipeline_store_has_digest(digest_da));

    // Legacy per-generation migration: place a kept .pso under <generation3>\pipelines\<driver>\ and
    // verify opening the shared store moves it into <root>\pipelines\<driver>\ automatically.
    const u64 generation3 = 0x7307E7307E7307E7ull;
    const u64 key_mig = 0xD55D;
    wchar_t shared_mig[MAX_PATH], legacy_root[MAX_PATH], legacy_drv[MAX_PATH], legacy_mig[MAX_PATH];
    _snwprintf(shared_mig, MAX_PATH, L"%spipelines\\%016llx\\%016llx.pso", shader_cache_root(),
               (unsigned long long)driver, (unsigned long long)key_mig);
    IDxcBlob* c =
        compile_cs("RWByteAddressBuffer o : register(u0);\n"
                   "[numthreads(16, 1, 1)] void main(uint i : SV_DispatchThreadID) { o.Store(i * 2, i + 7); }\n");
    CHECK(c);
    D3D12_COMPUTE_PIPELINE_STATE_DESC dc = da;
    dc.CS = {c->GetBufferPointer(), c->GetBufferSize()};
    CHECK(make(g.device, dc, key_mig, &origin) && origin == PIPELINE_COMPILED);
    pipeline_store_close();
    shader_cache_close();
    CHECK(shader_cache_open(root, generation3));
    _snwprintf(legacy_root, MAX_PATH, L"%spipelines", shader_cache_folder());
    CreateDirectoryW(legacy_root, nullptr);
    _snwprintf(legacy_drv, MAX_PATH, L"%s\\%016llx", legacy_root, (unsigned long long)driver);
    CreateDirectoryW(legacy_drv, nullptr);
    _snwprintf(legacy_mig, MAX_PATH, L"%s\\%016llx.pso", legacy_drv, (unsigned long long)key_mig);
    CHECK(MoveFileExW(shared_mig, legacy_mig, MOVEFILE_REPLACE_EXISTING));
    CHECK(GetFileAttributesW(shared_mig) == INVALID_FILE_ATTRIBUTES);
    pipeline_store_open(driver);
    CHECK(pipeline_store_has(key_mig));
    CHECK(GetFileAttributesW(shared_mig) != INVALID_FILE_ATTRIBUTES);
    CHECK(make(g.device, da, key_mig, &origin) && origin == PIPELINE_FROM_STORE);

    pipeline_store_close();
    CHECK(!pipeline_store_has(key_a));
    CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_COMPILED); // closed: compiled
    pipeline_store_close();
    concurrent_make_round(g.device, da, false);
    concurrent_make_round(g.device, db, true);
    priority_lend_round(g.device, da);
    pipeline_store_close();
    shader_cache_close();
    remove_tree(root);
    signature->Release();
    a->Release();
    if (c)
        c->Release();
    b->Release();
    gpu_release(g);
}
