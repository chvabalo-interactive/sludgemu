// LARP's root.rs identified the need to read host-serialized blobs from d3d12_xs.
// Keep the GDKX IGraphicsUnknown header and IID even though the getter slots match desktop COM.
#include "hle/d3d12/root_signature.h"

#include "hle/d3d12/console_iids.h"

struct ConsoleRootDeserializer {
    ConsoleObjectHeader header;
    IUnknown* desktop;
};

static void destroy_deserializer(void* self) {
    ((ConsoleRootDeserializer*)self)->desktop->Release();
}

static const GUID* const k_legacy_iids[] = {&IID_GraphicsUnknown, &__uuidof(ID3D12RootSignatureDeserializer)};
static const GUID* const k_versioned_iids[] = {&IID_GraphicsUnknown,
                                             &__uuidof(ID3D12VersionedRootSignatureDeserializer)};
static const ConsoleClass k_legacy_class = {"ID3D12RootSignatureDeserializer", k_legacy_iids,
                                           ARRAY_COUNT(k_legacy_iids), destroy_deserializer};
static const ConsoleClass k_versioned_class = {"ID3D12VersionedRootSignatureDeserializer", k_versioned_iids,
                                              ARRAY_COUNT(k_versioned_iids), destroy_deserializer};

static const D3D12_ROOT_SIGNATURE_DESC* WINAPI get_desc(ConsoleRootDeserializer* self) {
    return ((ID3D12RootSignatureDeserializer*)self->desktop)->GetRootSignatureDesc();
}

static bool console_version(D3D_ROOT_SIGNATURE_VERSION version) {
    return version == D3D_ROOT_SIGNATURE_VERSION_1_0 || version == D3D_ROOT_SIGNATURE_VERSION_1_1;
}

static HRESULT WINAPI get_desc_at_version(ConsoleRootDeserializer* self, D3D_ROOT_SIGNATURE_VERSION version,
                                           const D3D12_VERSIONED_ROOT_SIGNATURE_DESC** desc) {
    if (!desc)
        return E_INVALIDARG;
    *desc = nullptr;
    if (!console_version(version))
        return E_INVALIDARG;
    return ((ID3D12VersionedRootSignatureDeserializer*)self->desktop)->GetRootSignatureDescAtVersion(version,
                                                                                                    desc);
}

static const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* WINAPI get_unconverted_desc(ConsoleRootDeserializer* self) {
    return ((ID3D12VersionedRootSignatureDeserializer*)self->desktop)->GetUnconvertedRootSignatureDesc();
}

static INIT_ONCE g_tables_once = INIT_ONCE_STATIC_INIT;
static void* const* g_legacy_table;
static void* const* g_versioned_table;

static BOOL CALLBACK init_tables(PINIT_ONCE, void*, void**) {
    static const char* const k_legacy_names[] = {"QueryInterface", "AddRef", "Release", "GetRootSignatureDesc"};
    static const char* const k_versioned_names[] = {"QueryInterface", "AddRef", "Release",
                                                   "GetRootSignatureDescAtVersion", "GetUnconvertedRootSignatureDesc"};
    static const ConsoleEntry k_legacy_entries[] = {CONSOLE_ENTRY(3, get_desc)};
    static const ConsoleEntry k_versioned_entries[] = {CONSOLE_ENTRY(3, get_desc_at_version),
                                                       CONSOLE_ENTRY(4, get_unconverted_desc)};
    g_legacy_table = console_build_table(k_legacy_class.name, k_legacy_names, ARRAY_COUNT(k_legacy_names),
                                         k_legacy_entries, ARRAY_COUNT(k_legacy_entries));
    g_versioned_table = console_build_table(k_versioned_class.name, k_versioned_names,
                                            ARRAY_COUNT(k_versioned_names), k_versioned_entries,
                                            ARRAY_COUNT(k_versioned_entries));
    return TRUE;
}

HRESULT WINAPI console_create_root_deserializer(const void* blob, SIZE_T size, REFIID iid, void** out) {
    if (!out)
        return E_INVALIDARG;
    *out = nullptr;
    if (!blob || !size)
        return E_INVALIDARG;
    ID3D12RootSignatureDeserializer* desktop = nullptr;
    HRESULT hr = D3D12CreateRootSignatureDeserializer(blob, size, IID_PPV_ARGS(&desktop));
    if (FAILED(hr))
        return hr;
    InitOnceExecuteOnce(&g_tables_once, init_tables, nullptr, nullptr);
    auto* self = (ConsoleRootDeserializer*)console_alloc(sizeof(ConsoleRootDeserializer), &k_legacy_class,
                                                          g_legacy_table, nullptr);
    self->desktop = desktop;
    return console_return(self, iid, out);
}

HRESULT WINAPI console_create_versioned_root_deserializer(const void* blob, SIZE_T size, REFIID iid,
                                                           void** out) {
    if (!out)
        return E_INVALIDARG;
    *out = nullptr;
    if (!blob || !size)
        return E_INVALIDARG;
    ID3D12VersionedRootSignatureDeserializer* desktop = nullptr;
    HRESULT hr = D3D12CreateVersionedRootSignatureDeserializer(blob, size, IID_PPV_ARGS(&desktop));
    if (FAILED(hr))
        return hr;
    // Desktop 1.2 descriptors have a different static sampler layout from any GDKX version here.
    if (!console_version(desktop->GetUnconvertedRootSignatureDesc()->Version)) {
        desktop->Release();
        return E_INVALIDARG;
    }
    InitOnceExecuteOnce(&g_tables_once, init_tables, nullptr, nullptr);
    auto* self = (ConsoleRootDeserializer*)console_alloc(sizeof(ConsoleRootDeserializer), &k_versioned_class,
                                                          g_versioned_table, nullptr);
    self->desktop = desktop;
    return console_return(self, iid, out);
}
