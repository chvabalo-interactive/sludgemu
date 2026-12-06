#include "hle/d3d12/console_iids.h"
#include "hle/d3d12/root_signature.h"
#include "test.h"

// Deserializers need neither GPU retirement nor generated stubs. The test target links the
// real console object implementation but not the GPU or title loader.
void gpu_retire(IUnknown* object) {
    CHECK(object == nullptr);
}

void* stub_create_ex(const char*, const char*, u16, u64) {
    CHECK(false);
    return nullptr;
}

void test_root_deserializer() {
    const D3D12_ROOT_PARAMETER parameter = {
        .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        .Constants = {3, 2, 4},
        .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
    };
    const D3D12_ROOT_SIGNATURE_DESC signature = {1, &parameter};
    ID3DBlob* blob = nullptr;
    CHECK(SUCCEEDED(D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, nullptr)));
    if (!blob)
        return;
    const void* bytes = blob->GetBufferPointer();
    SIZE_T size = blob->GetBufferSize();

    ID3D12RootSignatureDeserializer* legacy = nullptr;
    CHECK(SUCCEEDED(console_create_root_deserializer(bytes, size, IID_PPV_ARGS(&legacy))));
    if (legacy) {
        auto* header = reinterpret_cast<const ConsoleObjectHeader*>(legacy);
        CHECK(header->ref_count == 1);
        IUnknown* unknown = nullptr;
        CHECK(legacy->QueryInterface(IID_GraphicsUnknown, (void**)&unknown) == S_OK);
        CHECK(unknown == legacy && header->ref_count == 2);
        if (unknown)
            CHECK(unknown->Release() == 1);
        const auto* desc = legacy->GetRootSignatureDesc();
        CHECK(desc && desc->NumParameters == 1 && desc->pParameters[0].Constants.Num32BitValues == 4);
        CHECK(legacy->Release() == 0);
    }

    ID3D12VersionedRootSignatureDeserializer* versioned = nullptr;
    CHECK(SUCCEEDED(console_create_versioned_root_deserializer(bytes, size, IID_PPV_ARGS(&versioned))));
    blob->Release(); // The deserializer owns the description, not the caller's blob.
    if (versioned) {
        const auto* original = versioned->GetUnconvertedRootSignatureDesc();
        CHECK(original && original->Version == D3D_ROOT_SIGNATURE_VERSION_1_0);
        const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* converted = nullptr;
        CHECK(versioned->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &converted) == S_OK);
        CHECK(converted && converted->Version == D3D_ROOT_SIGNATURE_VERSION_1_1 &&
              converted->Desc_1_1.NumParameters == 1 && converted->Desc_1_1.pParameters[0].Constants.RegisterSpace == 2);
        CHECK(versioned->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_2, &converted) == E_INVALIDARG);
        CHECK(converted == nullptr);
        CHECK(versioned->Release() == 0);
    }

    void* out = &blob;
    CHECK(console_create_root_deserializer(nullptr, 0, __uuidof(ID3D12RootSignatureDeserializer), &out) == E_INVALIDARG);
    CHECK(out == nullptr);
    const u32 invalid_blob = 0;
    out = &blob;
    CHECK(FAILED(console_create_versioned_root_deserializer(&invalid_blob, sizeof(invalid_blob),
                                                           __uuidof(ID3D12VersionedRootSignatureDeserializer), &out)));
    CHECK(out == nullptr);
}
