// The pipeline store on the machine's GPU: a compute pipeline is compiled and kept, then made from its
// kept blob; a blob kept under the key of another pipeline is refused by the driver, deleted and the
// pipeline compiled again; a damaged file is never handed to the driver; stores of other drivers are
// removed when the store opens. Skipped without a D3D12 device.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include <d3d12.h>
#include <ole2.h> // dxcapi.h needs COM types the lean Windows headers leave out
#include <dxcapi.h>

#include "dxil_test_gpu.h"
#include "gpu/pipeline_store.h"
#include "gpu/shader_cache.h"
#include "test.h"

static IDxcBlob* compile_cs(const char* source) {
    DxcCreateInstanceProc create = dxc_entry(L"dxcompiler.dll");
    IDxcCompiler3* compiler = nullptr;
    if (!create || FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))))
        return nullptr;
    DxcBuffer buffer = {source, strlen(source), DXC_CP_UTF8};
    const wchar_t* args[] = {L"-E", L"main", L"-T", L"cs_6_0"};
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
        device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                    IID_PPV_ARGS(&signature));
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
    // The store of an earlier driver: removed on open.
    _snwprintf(stale, MAX_PATH, L"%spipelines", shader_cache_folder());
    CreateDirectoryW(stale, nullptr);
    _snwprintf(stale, MAX_PATH, L"%spipelines\\00000000000000aa", shader_cache_folder());
    CreateDirectoryW(stale, nullptr);
    pipeline_store_open(driver);
    CHECK(GetFileAttributesW(stale) == INVALID_FILE_ATTRIBUTES);

    D3D12_COMPUTE_PIPELINE_STATE_DESC da = {};
    da.pRootSignature = signature;
    da.CS = {a->GetBufferPointer(), a->GetBufferSize()};
    D3D12_COMPUTE_PIPELINE_STATE_DESC db = da;
    db.CS = {b->GetBufferPointer(), b->GetBufferSize()};
    const u64 key_a = 0xA11A, key_b = 0xB22B;
    PipelineOrigin origin;
    CHECK(!pipeline_store_has(key_a));
    CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_COMPILED);
    CHECK(pipeline_store_has(key_a));
    CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_FROM_STORE);
    // Key 0: made, not kept.
    CHECK(make(g.device, db, 0, &origin) && origin == PIPELINE_COMPILED);
    u32 count = 0;
    u64 bytes = 0;
    pipeline_store_usage(&count, &bytes);
    CHECK(count == 1 && bytes > 0);

    // Another pipeline's blob under b's key (a copy of a's file): the driver refuses it, b is compiled
    // and kept, and made from its own blob next time.
    wchar_t path_a[MAX_PATH], path_b[MAX_PATH];
    _snwprintf(path_a, MAX_PATH, L"%spipelines\\%016llx\\%016llx.pso", shader_cache_folder(),
               (unsigned long long)driver, (unsigned long long)key_a);
    _snwprintf(path_b, MAX_PATH, L"%spipelines\\%016llx\\%016llx.pso", shader_cache_folder(),
               (unsigned long long)driver, (unsigned long long)key_b);
    CHECK(GetFileAttributesW(path_a) != INVALID_FILE_ATTRIBUTES);
    // The header names its key: patched to b's, so only the driver can tell.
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
    CHECK(make(g.device, db, key_b, &origin));
    // Some drivers take any blob that names the same shader stage; then it is "from the store".
    printf("pipeline store: a foreign blob was %s\n", origin == PIPELINE_REFUSED ? "refused" : "taken");
    CHECK(origin == PIPELINE_REFUSED || origin == PIPELINE_FROM_STORE);
    if (origin == PIPELINE_REFUSED)
        CHECK(make(g.device, db, key_b, &origin) && origin == PIPELINE_FROM_STORE);

    // A damaged file (one byte of the blob flipped): deleted unread by the driver, compiled again.
    f = CreateFileW(path_a, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    SetFilePointer(f, (LONG)size - 1, nullptr, FILE_BEGIN);
    u8 last = file[size - 1] ^ 0xFF;
    CHECK(WriteFile(f, &last, 1, &written, nullptr) && written == 1);
    CloseHandle(f);
    CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_COMPILED);
    CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_FROM_STORE);
    free(file);

    pipeline_store_close();
    CHECK(!pipeline_store_has(key_a));
    CHECK(make(g.device, da, key_a, &origin) && origin == PIPELINE_COMPILED); // closed: compiled
    shader_cache_close();
    remove_tree(root);
    signature->Release();
    a->Release();
    b->Release();
    gpu_release(g);
}
